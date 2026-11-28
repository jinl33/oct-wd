import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import downstream as ds
from oct_wd import baselines as bl
from oct_wd import cohort as co
from oct_wd import evaluate as ev
from oct_wd.volumes import load_volume

INPUTS = {
    "retfound": "each B-scan resized to 256 px on the short side, centre crop 224, grey copied to 3 channels, ImageNet normalisation; mean of patch tokens after the last block, layer norm",
    "mirage": "each B-scan resized to 512 x 512, scaled to 0-1; mean of patch tokens after the last block",
    "octcube": "whole scan resampled to 48 x 256 x 256 (trilinear), scaled to 0-1; mean of patch tokens after the last block",
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=bl.MODELS)
    ap.add_argument("--weights", required=True, help="the public model's weight file (.pth or .safetensors)")
    ap.add_argument("--split-run", required=True, help="one of our pretraining run folders: its split.json and config.json give the train, validation and test scans and the B-scans kept")
    ap.add_argument("--root", default=None)
    ap.add_argument("--task", default="righteye")
    ap.add_argument("--kind", default="binary", choices=("binary", "regression"))
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--subsets", type=int, default=5, help="random training subsets per label fraction below 1, as in jobs/lab_label_fraction.sh")
    ap.add_argument("--random-init", action="store_true", help="same architecture without the public weights, as a control")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=24, help="B-scans per forward pass")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="results folder, by default baselines/MODEL next to the split run")
    return ap.parse_args()


class RawVolumes(torch.utils.data.Dataset):
    def __init__(self, scans, keep):
        self.scans = scans
        self.keep = keep

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, i):
        s = self.scans[i]
        try:
            return torch.from_numpy(load_volume(s["folder"], s["n"], self.keep))
        except Exception as e:
            raise RuntimeError("volume index %d failed: %s" % (i, type(e).__name__)) from None


def cache_key(args, scans, keep):
    h = hashlib.sha256()
    for part in (args.model, os.path.basename(args.weights), str(os.path.getsize(args.weights)), str(args.random_init), str(keep)):
        h.update(part.encode() + b"\n")
    for s in scans:
        h.update(s["folder"].encode() + b"\n")
    return h.hexdigest()


def extract(model, scans, keep, device, args):
    loader = torch.utils.data.DataLoader(RawVolumes(scans, keep), batch_size=1, shuffle=False, num_workers=args.workers)
    out = []
    for vol in loader:
        out.append(bl.scan_features(model, vol[0], device, args.chunk, device.type == "cuda").numpy())
    return np.stack(out).astype(np.float32)


def main():
    args = parse()
    if any(not 0 < f <= 1 for f in args.fractions):
        raise SystemExit("--fractions must be above 0 and at most 1")
    if not os.path.isfile(args.weights):
        raise SystemExit("weights file %s not found" % os.path.basename(args.weights))
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(args.split_run, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(args.split_run, "split.json")) as f:
        split = json.load(f)
    if "test" not in split:
        raise SystemExit("the split run has no test split")
    keep = int(config.get("keep_slices") or 0)
    out = args.out or os.path.join(os.path.dirname(os.path.normpath(args.split_run)), "baselines", args.model)
    os.makedirs(out, exist_ok=True)
    stem = os.path.basename(os.path.normpath(out)) + ("_random" if args.random_init else "")

    model, info = bl.load(args.model, args.weights, args.random_init)
    model = model.to(device)
    print("baseline %s, %s, %d blocks, feature size %d, device %s" % (args.model, "random init (control)" if args.random_init else "weights %s" % info["weights"], info["depth"], info["feature_size"], device))
    print("encoder tensors: %d, all found in the weights file (%d tensors in the file)" % (info["tensors"], info["file_tensors"]))
    print("input: %s; B-scans per scan %s, as in %s" % (INPUTS[args.model], keep or config["n_slices"], os.path.basename(os.path.normpath(args.split_run))))

    scans, _ = co.list_scans(args.root or co.default_root(), config["n_slices"])
    parts, labels = {}, {}
    for part in ("train", "val", "test"):
        members = set(split[part])
        parts[part], labels[part], missing = ds.labelled([s for s in scans if s["patient"] in members], args.task, args.kind)
        print("%-5s scans with a label: %d  missing label: %d%s" % (part, len(parts[part]), missing, "  positives: %d" % labels[part].sum() if args.kind == "binary" else ""))
        if not parts[part]:
            raise SystemExit("no labelled scans in %s" % part)

    chosen = parts["train"] + parts["val"] + parts["test"]
    key = cache_key(args, chosen, keep)
    cache = os.path.join(out, "features%s.npz" % ("_random" if args.random_init else ""))
    feats = None
    if os.path.exists(cache):
        with np.load(cache) as z:
            if str(z["key"]) == key:
                feats = z["features"]
    started = time.time()
    if feats is None:
        feats = extract(model, chosen, keep, device, args)
        np.savez(cache, features=feats, key=np.array(key))
        print("features for %d scans in %.0f s, shape %s, saved in %s" % (len(chosen), time.time() - started, "x".join(map(str, feats.shape[1:])), os.path.basename(cache)))
    else:
        print("features for %d scans from %s" % (len(chosen), os.path.basename(cache)))
    del model
    index = {id(s): i for i, s in enumerate(chosen)}
    variants = {"mean": feats.mean(1), "middle": feats[:, feats.shape[1] // 2]} if feats.ndim == 3 else {"volume": feats}

    mean, std = (0.0, 1.0) if args.kind == "binary" else (float(labels["train"].mean()), float(labels["train"].std() or 1.0))

    def back(p):
        return p if args.kind == "binary" else p * std + mean

    metric = ev.MAIN[args.kind]
    summary = defaultdict(list)
    skipped = 0
    for variant, allx in variants.items():
        name = "%s_%s" % (stem, variant)
        x = {p: allx[[index[id(s)] for s in parts[p]]] for p in parts}
        for fraction in args.fractions:
            for subset in (range(args.subsets) if fraction < 1 else [0]):
                tr, ytr = parts["train"], labels["train"]
                xtr = x["train"]
                if fraction < 1:
                    tr, ytr, kept, total = ds.label_subset(parts["train"], labels["train"], fraction, subset)
                    xtr = allx[[index[id(s)] for s in tr]]
                if args.kind == "binary" and len(set(ytr.tolist())) < 2:
                    print("%s fraction %g subset %d: training subset has one class only, skipped" % (name, fraction, subset))
                    skipped += 1
                    continue
                mu, sd = xtr.mean(axis=0), xtr.std(axis=0) + 1e-6
                z = {"train": (xtr - mu) / sd, "val": (x["val"] - mu) / sd, "test": (x["test"] - mu) / sd}
                z = {p: v.astype(np.float32) for p, v in z.items()}
                val_value, wd, head = ds.fit_probe(args.kind, z["train"], ((ytr - mean) / std).astype(np.float32), z["val"], labels["val"], args.seed, back)
                with torch.no_grad():
                    test_pred = back(head(torch.from_numpy(z["test"]))[:, 0].numpy())
                test = ev.scores(args.kind, labels["test"], test_pred)
                low, high = ev.bootstrap(args.kind, labels["test"], test_pred, args.n_boot, args.seed)
                splits = {p: {"n": len(v), "missing_label": 0} for p, v in (("train", tr), ("val", parts["val"]), ("test", parts["test"]))}
                if args.kind == "binary":
                    for p, y in (("train", ytr), ("val", labels["val"]), ("test", labels["test"])):
                        splits[p]["positives"] = int(y.sum())
                result = dict(task=args.task, kind=args.kind, mode="probe", random_init=args.random_init, t=0, label_fraction=fraction, subset_seed=subset, slo_features=False, joint_pool="both",
                              baseline=args.model, weights=info["weights"], variant=variant, feature_size=int(allx.shape[1]), split_run=os.path.basename(os.path.normpath(args.split_run)), keep_slices=keep,
                              splits=splits, chosen_weight_decay=wd, val=val_value, test=test, test_ci95=[low, high], seed=args.seed, n_boot=args.n_boot)
                folder = os.path.join(out, name, "downstream", "%s_probe_t0%s" % (args.task, "_f%g_s%d" % (fraction, subset) if fraction < 1 else ""))
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "results.json"), "w") as f:
                    json.dump(result, f, indent=1)
                summary[(variant, fraction)].append((test[metric], val_value, len(tr)))
                print("%s fraction %g subset %d: %d training scans  validation %s %.4f  test %s %.4f (95%% CI %.4f to %.4f)" % (name, fraction, subset, len(tr), metric, val_value, metric, test[metric], low, high))
    print("== %s on %s, test %s, mean (min to max) over subsets" % (stem, args.task, metric))
    print("  %-8s %-9s %-7s %-6s %-22s %s" % ("pooling", "fraction", "scans", "runs", "test", "val mean"))
    for (variant, fraction) in sorted(summary, key=lambda k: (k[0], -k[1])):
        rows = summary[(variant, fraction)]
        t = np.array([r[0] for r in rows])
        print("  %-8s %-9g %-7d %-6d %.3f (%.3f to %.3f)    %.3f" % (variant, fraction, int(np.mean([r[2] for r in rows])), len(rows), t.mean(), t.min(), t.max(), np.mean([r[1] for r in rows])))
    print("baseline %s finished, results in %s, skipped subsets: %d" % (stem, os.path.basename(os.path.normpath(out)), skipped))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        print("stopped early:", type(e).__name__)
        sys.exit(1)
