# OCT wavelet diffusion: handover

Status as of 2026-11-10. Written so that someone else (Hayagreev, or whoever picks this up) can run every step without asking.

## The data rule

The OCT scans are patient data under IRB, and use is audited.

- Scans, QC images, NIfTI files, generated images and checkpoints stay on Michigan systems: Armis2 and the HITS-cleared lab computers. Never Great Lakes, never a personal laptop, never an external AI service.
- Image viewers in VS Code (PNG preview, NiiVue) draw the image on the machine running the VS Code window. Open images only from the Michigan Medicine virtual machine.
- Logs print counts, losses and metrics only. Read a log before sharing it.
- GitHub holds code only. Armis2 and the lab computers only pull from it.

## Machines

| Machine | GPU | How jobs run | Notes |
|---|---|---|---|
| Armis2 | Titan V class, 12 GB | `sbatch jobs/*.sbatch`, account `wilms0`, partition `gpu` | `w1z1` does not fit here |
| Lab computer 10.156.33.27 | RTX 5090, 32 GB | `bash jobs/lab_run.sh` | Ubuntu, no SLURM. Reach it by SSH from the Michigan Medicine VM |
| Lab computer 10.156.33.24 | RTX 6000, 96 GB | `bash jobs/lab_run.sh` | Hayagreev's until the MIDL deadline; ask first |

The same commands run on both lab computers. `jobs/lab_run.sh NAME scripts/X.py ...` activates `~/oct-env`, reads `~/.oct_paths`, writes the GPU state and all output to `~/oct-logs/NAME-<time>.log`, and keeps running after you log out. Check `nvidia-smi` first so you don't share a GPU with someone else's run.

### Setup on a lab computer

    git clone https://github.com/jinl33/oct-wd ~/oct-wd
    cd ~/oct-wd
    python3 -m venv ~/oct-env && source ~/oct-env/bin/activate
    pip install -r requirements.txt
    echo 'export OCT_ROOT=/path/to/OCT-AI' > ~/.oct_paths
    python tests/test_pipeline.py

The test uses invented data only and must end with `ALL TESTS PASSED`. If the repository becomes private, copy it from Armis2 with `scp` run on the lab computer, rather than signing in to GitHub there. `OCT_ROOT` can point at the Turbo mount, or at a local copy on the lab computer, which is cleared to hold the data and may train faster.

### Data on a lab computer

The scans live on the sensitive Turbo volume `umms-wilms2`. Armis2 mounts it at `/nfs/turbo/umms-wilms2`. On the RTX 5090 (RDLU0080), `/nfs/turbo` is an automount whose map (`/etc/auto.turbo`) HITS manages with Ansible, and `umms-wilms2` is not in it. Don't edit that file; HITS overwrites it.

Mount the volume over SMB instead. This is Hayagreev's method, using the SMB name pattern in ARC's Turbo documentation. The file and folder modes keep the mounted data readable only by you on this shared machine. The mount asks for your UMICH password and lasts until reboot.

    sudo apt install cifs-utils
    sudo mkdir -p /mnt/umms-wilms2
    sudo mount -t cifs -o username=UNIQNAME,domain=UMROOT,sec=ntlmssp,uid=$(id -u),gid=$(id -g),file_mode=0600,dir_mode=0700,vers=3.0 //umms-wilms2-win.turbo.storage.umich.edu/umms-wilms2 /mnt/umms-wilms2
    echo 'export OCT_ROOT=/mnt/umms-wilms2/OCT_AI' > ~/.oct_paths

The home disk on the 5090 is nearly full. Put the environment, runs and logs on the large hard disk at `/data`, which is root-owned, so create your own private folder there:

    sudo mkdir -p /data/UNIQNAME && sudo chown $(id -u):$(id -g) /data/UNIQNAME && chmod 700 /data/UNIQNAME
    mkdir -p /data/UNIQNAME/oct-runs /data/UNIQNAME/oct-logs /data/UNIQNAME/tmp
    ln -sfn /data/UNIQNAME/oct-logs ~/oct-logs

A reboot drops the mount and stops running jobs. Mount again with the command above, then start each unfinished run with its original command; `--auto-resume` continues from the last epoch. Don't store your UMICH password on the machine to make the mount permanent: everyone with sudo there could read it. The permanent fix is for HITS to add `umms-wilms2` to the automount; ask through Hayagreev.

Keep the scans on the Turbo mount rather than copying them. That leaves one copy to account for, and Hayagreev found `/data` slow.

## What the pipeline does

1. **Select.** Match cohort rows to scan folders and keep scans with exactly 25 B-scans named b1 to b25 (531 of 538 in the pilot).
2. **Stack** B-scans by number. No registration within or between scans.
3. **Scale** each scan's 1st to 99th percentile to -1 … 1.
4. **Pad** with -1 to 32 × 512 × 512.
5. **Wavelet.** `w2z1` is 2 Haar levels inside each B-scan and 1 across slices, giving 32 channels on a 16 × 128 × 128 grid. `w1z1` is 1 level on every axis, giving 8 channels on 16 × 256 × 256.
6. **Diffusion U-Net**, the brain recipe: 1000-step linear DDPM, predicts the clean coefficients, MSE, AdamW 1e-5, mixed precision.
7. **Optional SLO conditioner** (`--slo-size 256`). A small 2D CNN turns the SLO into 64 tokens. The U-Net reads them by cross-attention in its two deepest levels. 20% of training steps get learned "no SLO" tokens instead, so the model also works without an SLO. Validation reports the loss with the scan's own SLO, with another scan's SLO, and with no SLO. If own and other are equal, the model ignores the SLO.
   - `--slo-tokens 16` pools the SLO to 256 tokens instead of 64, and `--slo-dim` sets their size.
   - `--slo-xattn 0 1 2` adds a cross-attention to the SLO tokens after those U-Net encoder levels, on top of the built-in one at levels 3 and 4. Each starts at zero, so a new run starts as the plain SLO model.
   - `--slo-adapter` adds SLO feature maps sampled along each scan line (run plan step 8).
8. **Optional joint OCT + SLO volume** (`--slo-slice raster`, no `--slo-size`). The SLO is resampled onto the scan raster: 512 rows along the slow axis, 512 columns along each B-scan, so column j of the SLO lies under A-scan j. It is appended twice after the B-scans, so the across-slice wavelet keeps it in a wavelet slice of its own. The model then learns OCT and SLO together (the joint distribution) instead of OCT given SLO. `--slo-slice full` uses the whole SLO instead of the scan area. It needs an even number of B-scans (`--keep-slices 24`) and two free slices in `--target` (32 × 512 × 512). Validation also reports the loss on the OCT part with the scan's own SLO slice and with another scan's.
   - `--slo-own-step` gives the SLO slice its own noise step (UniDiffuser-style). Per training scan the SLO is left clean (`--slo-clean`, 25%), gets the OCT's step (`--slo-same`, 25%), or gets an independent step (the rest). The noise level of every voxel goes in as one extra input channel, and the SLO's step also enters the time embedding through a second embedding that starts at zero. A clean SLO is left out of the loss. The model then learns the joint distribution and also the OCT given a clean SLO. Validation adds the OCT loss given a clean SLO (own and another scan's) and with the SLO slice all noise. `sample.py` adds the same three in the denoising table and generates OCTs from validation scans' real SLOs (`given_*.png`, `--n-given`, default 8).
8b. **Optional OCT + SLO alignment** (`--slo-size 256 --slo-align WEIGHT`, 2026-11-25). The denoiser is the plain OCT model and never sees the SLO, so sampling is unchanged. A separate SLO encoder is trained with it by a contrastive loss (InfoNCE, temperature 0.1) between the OCT encoder's features of the clean scan and the SLO encoder's features, in two ways at once:
   - **Same place:** the OCT feature map after the second downsampling (12 × 32 cells for 24 B-scans, each 2 B-scans × 16 A-scans, averaged over depth) against SLO features (third stage, 32 × 32 at 256 px) sampled along each B-scan's line from `metadata.csv` and averaged over the same cells. Every other cell in the batch is a negative.
   - **Whole scan:** the pooled OCT features (560 numbers) against the pooled SLO features, so SLO content outside the scan area (optic disc) also counts.
   Both go through a linear projection to 128 numbers. The total loss is the diffusion MSE plus WEIGHT times the mean of the two contrastive terms. The SLO encoder and the projections learn from the contrastive term alone, so with Adam their speed does not depend on WEIGHT; WEIGHT sets how much the contrastive term reshapes the OCT encoder against the denoising loss. Validation reports, besides the diffusion loss, the cosine at the same place with the scan's own SLO and with another scan's, the whole-scan cosine with its own SLO and with the others, and how many validation scans rank their own SLO first among all of them (chance: 1). For downstream, `--slo-features` adds the SLO encoder's pooled features to the OCT features (720 numbers).
   - `--slo-align-loss jepa` swaps the contrastive loss for JEPA-style latent prediction (Matthias's JEPA question from 2026-11-04, here across modalities). The same features are used, but there are no negatives. A small predictor per direction (OCT to SLO, SLO to OCT, at the same place and over the whole scan) predicts the other modality's projected features, taken from slowly updated copies of both encoders (EMA, momentum 0.996, updated after each optimizer step, no gradient), as in I-JEPA and BYOL. The loss is 2 - 2 x cosine. The diffusion loss still trains the denoiser on the OCT. The EMA copies are kept in the checkpoint; the heads use the trained encoders. In validation, the cosines and the ranking compare the OCT's prediction with the SLO target.
   - `--slo-sigreg LAMBDA` (with `jepa`, 2026-11-27) adds SIGReg from LeJEPA (Balestriero and LeCun, arXiv 2511.08544) against the collapse seen in `w2z1_align_jepa`. SIGReg tests whether the embeddings look like samples from a standard Gaussian: it projects them onto 256 random directions, drawn new each step, and compares each projection's empirical characteristic function with the Gaussian one at 17 points from -5 to 5 (the Epps-Pulley statistic, times the number of samples, averaged over directions). The alignment term becomes (1 - LAMBDA) x the prediction loss + LAMBDA x SIGReg; LeJEPA's default LAMBDA is 0.05. Differences from LeJEPA: the EMA targets and predictors stay, so the only change from `w2z1_align_jepa` is the added term; SIGReg is applied to the same-place features of both modalities (all valid cells of the batch, about 1,500 per step), not to the whole-scan features (4 per batch is too few); and because the projections are unit length, they are scaled by the square root of 128 first (unit vectors scaled this way pass as Gaussian, measured 1.0 against 0.9 for a true Gaussian and 1,800 for a collapsed set, on random data). Two limits, measured on random data: the OCT place features come from 40 channels, so they cannot fill 128 dimensions and their SIGReg bottoms out near 10 rather than 1 (the logged value, the mean over both modalities, cannot go much below about 5); and a code that depends on the place but is the same in every scan scores only about 4, so SIGReg stops full collapse but not that one. The retrieval's turned-place control would show it.
9. **Downstream.** `scripts/downstream.py` keeps the input layer, encoder and bottleneck, drops the decoder, and pools each level into a 560-number feature vector. Then either:
   - `probe`: frozen encoder plus a linear head. Weight decay is chosen on validation.
   - `finetune`: encoder plus head trained together. The epoch is chosen on validation.

   Both score the test split once, with a bootstrap 95% CI. `--random-init` runs the same thing without pretrained weights, as the control. Features from both modalities:
   - SLO models: `--slo-features` adds the SLO encoder's pooled features (160 numbers).
   - Joint models: the OCT part and the SLO slice are pooled separately and both are used (1,120 numbers). `--joint-pool oct` or `slo` keeps one.

   Any numeric cohort column works with `--kind regression`, so retinal age needs only the column once the data pull brings it (`--task age --kind regression`; the column name is not yet known).
The split is by patient: 70% train, 10% validation, 20% test (seed 42). It is saved in each run's `split.json`. Pretraining never reads the test part, and a run refuses to continue if the split changes.

## Run plan agreed on 2026-11-09

Run these on the RTX 5090, one at a time unless `nvidia-smi` shows room for two.

1. Check memory for each design:

       bash jobs/lab_run.sh probe scripts/probe_memory.py --designs w2z1 w1z1
       bash jobs/lab_run.sh probe_slo scripts/probe_memory.py --designs w2z1 w1z1 --slo-size 256

2. Pretrain the three variants for 200 epochs. For `w1z1`, set `--batch-size` to the largest batch the probe allowed, and `--accum` so that batch × accum = 4.

       bash jobs/lab_run.sh w2z1 scripts/train.py --out ~/oct-runs/w2z1_slo0 --design w2z1 --batch-size 4 --epochs 200 --auto-resume
       bash jobs/lab_run.sh w1z1 scripts/train.py --out ~/oct-runs/w1z1_slo0 --design w1z1 --batch-size 1 --accum 4 --epochs 200 --auto-resume
       bash jobs/lab_run.sh w2z1_slo scripts/train.py --out ~/oct-runs/w2z1_slo256 --design w2z1 --slo-size 256 --batch-size 4 --epochs 200 --auto-resume

   If a run stops, start the same command again; `--auto-resume` continues from the last epoch.

3. For finished runs, sample and test the heads. One command does it all in order: for each run, sampling, then for `male` and `righteye` a probe and a finetune head, each pretrained and with random init (9 steps per run). The log ends with the number of failed steps.

       bash jobs/lab_run.sh eval jobs/lab_evaluate.sh ~/oct-runs/w2z1_slo0 ~/oct-runs/w2z1_slo256

On the RTX 5090, write runs to `/data/UNIQNAME/oct-runs` rather than `~/oct-runs`, because the home disk is nearly full.

4. Label fractions: what pretraining buys with few labels. Heads are trained on 10%, 25%, 50% and 100% of the training patients, five random subsets per fraction, pretrained and random init. Validation and test stay whole. Use the eye task on runs without the SLO, because the SLO shows the eye directly. The default is probes only, about an hour per run (estimated). Finetuning (`MODES="probe finetune"`) scales the epochs up as the labels shrink, so every fraction gets about the same number of training steps; each finetune takes about as long as one on all labels.

       bash jobs/lab_run.sh frac jobs/lab_label_fraction.sh ~/oct-runs/w2z1_slo0 ~/oct-runs/w1z1_slo0

   The log ends with a table per run. Print it again at any time with `python scripts/summarize_downstream.py --run RUN`.

5. Texture fix (decided 2026-11-11): retrain `w2z1` with `--band-scale`. Before training, the run measures each wavelet band's root mean square on the training scans and divides the band by it, so every band reaches the noise at the same size. The sizes are stored in the checkpoint; sampling multiplies them back and the heads divide by them too, so nothing else changes. Then evaluate it the same way as `w2z1`:

       bash jobs/lab_run.sh w2z1_band scripts/train.py --out /data/UNIQNAME/oct-runs/w2z1_band --design w2z1 --batch-size 4 --epochs 200 --auto-resume --band-scale
       bash jobs/lab_run.sh eval_band jobs/lab_evaluate.sh /data/UNIQNAME/oct-runs/w2z1_band
       bash jobs/lab_run.sh frac_band jobs/lab_label_fraction.sh /data/UNIQNAME/oct-runs/w2z1_band

   Compare with `w2z1` on the band table, the smoothness numbers, the eye probe and the label-fraction table. Do not compare its validation loss or denoising ratio with `w2z1`: they are in band-scaled units. Its random-init control also sees band-scaled input, so compare the gap between pretrained and random init, not the random-init numbers across runs.

   Done 2026-11-11. At full strength the scaling overcorrects: too much fine detail, a weaker coarse image and a worse eye probe (Results, "Band scaling").

6. Milder band scaling (decided 2026-11-11): `--band-scale 0.5` divides each band by the square root of its root mean square. On the training-scan sizes, the fine bands enter at 0.13 to 0.24 instead of 0.018 to 0.06 (`w2z1`) or 1 (`w2z1_band`), and the coarse band keeps about half of the power instead of 95% or 3%. Run and evaluate it one job at a time:

       bash jobs/lab_run.sh w2z1_sqrt scripts/train.py --out /data/UNIQNAME/oct-runs/w2z1_sqrt --design w2z1 --batch-size 4 --epochs 200 --auto-resume --band-scale 0.5
       bash jobs/lab_run.sh eval_sqrt jobs/lab_evaluate.sh /data/UNIQNAME/oct-runs/w2z1_sqrt
       bash jobs/lab_run.sh frac_sqrt jobs/lab_label_fraction.sh /data/UNIQNAME/oct-runs/w2z1_sqrt

   It works if the coarse row of the band table stays near 1, the fine rows land between `w2z1` and `w2z1_band` (ideally near 1), black share and median brightness come back towards real, and the eye probe at 37 to 93 labels is close to `w2z1`'s. Its loss is in its own units, so it cannot be compared with either run.

   Done 2026-11-12. It meets these checks on the numbers (Results, "Milder band scaling"); the images are still to be viewed.

   The same scaling on `w1z1` (`w1z1_sqrt`, started 2026-11-13, batch 2 × accum 2 as for `w1z1`), run one job at a time:

       bash jobs/lab_run.sh w1z1_sqrt scripts/train.py --out /data/oct_data/oct-runs/w1z1_sqrt --design w1z1 --batch-size 2 --accum 2 --epochs 200 --auto-resume --band-scale 0.5
       bash jobs/lab_run.sh eval_w1sqrt jobs/lab_evaluate.sh /data/oct_data/oct-runs/w1z1_sqrt
       bash jobs/lab_run.sh frac_w1sqrt jobs/lab_label_fraction.sh /data/oct_data/oct-runs/w1z1_sqrt

   Done 2026-11-18. Texture comes back, but the eye probe falls below `w1z1` at every label count and below `w2z1_sqrt` with few labels (Results, "Milder band scaling on `w1z1`").

7. Scan report (asked for 2026-11-17, for Lubomir): cohort counts and reconstruction quality per scan, as plots. Each validation and test scan is noised to steps 50, 200 and 500 and restored in one model call. PSNR and SSIM compare the restored scan with the original; SSIM is computed per B-scan and averaged. The noisy input's PSNR shows how hard each step is. The plots group scans by `male` and `righteye` for now; once the data pull adds age or a diagnosis, pass that column with `--group`. Plots need matplotlib (`pip install matplotlib` in `oct-env`); without it, the numbers and the table are still written.

       bash jobs/lab_run.sh report_w2sqrt scripts/scan_report.py --run /data/oct_data/oct-runs/w2z1_sqrt

   Output goes to `RUN/scan_report`: `cohort.png`, `reconstruction.png`, one `reconstruction_COLUMN.png` per group, `scans.csv` (one row per scan, no IDs) and `worst_*.png` (noisy input, restored and original middle B-scan of the lowest-PSNR scans). View the images on the VM. Noise is added in each run's own wavelet units, so compare groups within a run, not runs with each other. PSNR is the error on a log scale, 10·log10(4 / MSE) on the -1 to 1 scale. Generated scans have no real counterpart, so PSNR does not apply to them.

   Done 2026-11-18 for `w2z1_sqrt` (Results, "Scan report").

8. SLO adapter (proposed to Matthias 2026-11-17, built 2026-11-18): cross-attention reaches only the two deepest levels, and own SLO beat another scan's by about 1%. `--slo-adapter` also feeds the SLO encoder's feature maps from its second stage on into the U-Net encoder at every level. Each map is sampled along every B-scan's line on the SLO (from `metadata.csv`), averaged over each U-Net cell, repeated along depth and added through a 1×1 convolution that starts at zero. From the second stage on, each feature covers more than the gap between two scan lines (receptive field 19, 43 and 91 px at 256, against about 7 px between lines). A pooled SLO vector goes into the time embedding, so SLO content outside the scan area also counts. Padded slices get no SLO features, and dropped-SLO steps (`--slo-drop`) get none either. A new run starts out identical to the cross-attention model.

   First check that every scan has one metadata line per B-scan. `check_cohort.py` prints `row count differs from B-scans: N`, which should be 0. A scan with a mismatch stops the run with `volume index N failed: ValueError`. Then check memory, and train on `w2z1` with square-root band scaling:

       bash jobs/lab_run.sh cohort scripts/check_cohort.py
       bash jobs/lab_run.sh probe_adapter scripts/probe_memory.py --designs w2z1 --slo-size 256 --slo-adapter --max-batch 8
       bash jobs/lab_run.sh w2z1_adapter scripts/train.py --out /data/oct_data/oct-runs/w2z1_adapter --design w2z1 --slo-size 256 --slo-adapter --band-scale 0.5 --batch-size 4 --epochs 200 --auto-resume

   The test is in the training log: `val mse X (own SLO)  other SLO Y  no SLO Z`. Own SLO should now be clearly below another scan's (the cross-attention model: about 1%). Then run `lab_evaluate.sh` on it for the denoising ratios with own, other and no SLO. The eye task does not test the OCT features of an SLO model, because the SLO shows the optic disc.

9. 24 slices (Matthias asked 2026-11-17 whether dropping one slice helps; agreed to try it after the SLO change): `--keep-slices 24` keeps B-scans 1 to 24, and `--z-down 0 0 1 1` halves the slice axis only at the last two of the four U-Net downsamplings. With `--target 24 512 512` that gives 12 wavelet slices, then 6 and 3 at the two deepest levels, and padding falls from 24% to 3% of the volume. Halving late keeps the slice axis, already the coarsest (0.25 mm between B-scans), whole while the in-plane cells are still small. By my count it needs about 10% less activation memory than the current 32-slice setup; the probe measures it.

       bash jobs/lab_run.sh probe_24 scripts/probe_memory.py --designs w2z1 --target 24 512 512 --z-down 0 0 1 1 --max-batch 8
       bash jobs/lab_run.sh w2z1_sqrt24 scripts/train.py --out /data/oct_data/oct-runs/w2z1_sqrt24 --design w2z1 --band-scale 0.5 --batch-size 4 --epochs 200 --auto-resume --keep-slices 24 --target 24 512 512 --z-down 0 0 1 1

   Steps 8 and 9 run back to back with `bash jobs/lab_run.sh next_runs jobs/lab_next_runs.sh /data/oct_data/oct-runs` (started 2026-11-18). A failed step does not stop the next; the log ends with `next runs finished, failed steps: N`.

   Compare with `w2z1_sqrt` on the band table, the intensity numbers, the eye probe at label fractions and the scan report, not on loss: padding is easy to predict, so less of it raises the loss per voxel. The two options combine (`--slo-adapter` with the 24-slice flags).

10. Second pretraining seed (planned 2026-11-19): `w2z1_sqrt24` beat `w2z1_sqrt` on the eye probe by 0.06 to 0.08, and there is one pretraining run per design. Until 2026-11-19 `--seed` also set the train, validation and test split, so a new seed meant a new test set. `--split-seed` now sets the split on its own (it defaults to `--seed`, so earlier runs are unchanged); pass `--split-seed 42` to keep the split of every earlier run. Pull the code first. The two runs fit side by side (about 19 GB).

        bash jobs/lab_run.sh sqrt24_s1 scripts/train.py --out /data/oct_data/oct-runs/w2z1_sqrt24_s1 --design w2z1 --band-scale 0.5 --batch-size 4 --epochs 200 --auto-resume --keep-slices 24 --target 24 512 512 --z-down 0 0 1 1 --seed 1 --split-seed 42
        bash jobs/lab_run.sh sqrt_s1 scripts/train.py --out /data/oct_data/oct-runs/w2z1_sqrt_s1 --design w2z1 --band-scale 0.5 --batch-size 4 --epochs 200 --auto-resume --seed 1 --split-seed 42

   Once both have started, check that their split matches the earlier runs; this prints only `same split` or `DIFFERENT split`:

        python -c "import json,sys; s=[json.load(open(p)) for p in sys.argv[1:]]; print('same split' if all(x==s[0] for x in s) else 'DIFFERENT split')" /data/oct_data/oct-runs/w2z1_sqrt/split.json /data/oct_data/oct-runs/w2z1_sqrt24/split.json /data/oct_data/oct-runs/w2z1_sqrt24_s1/split.json /data/oct_data/oct-runs/w2z1_sqrt_s1/split.json

   Then run `lab_label_fraction.sh` on both. If the gap between the two designs holds at both seeds, it is not the seed.

11. SLO through cross-attention at more levels, with more tokens (Matthias, 2026-11-23: "stick with the cross-attention first and make the feature vector larger, use it at different levels"). The cross-attention model reached only the two deepest levels with 64 tokens, and own SLO beat another scan's by about 1%; the adapter did not help at any noise level. This run gives the SLO 256 tokens and an extra cross-attention after encoder levels 0, 1 and 2, on the `w2z1_sqrt24` setup (the best `w2z1` run so far).
12. SLO as its own slice, a joint model of OCT and SLO (Matthias's next step if step 11 still shows no signal). Pipeline step 8 describes the layout. It needs no SLO encoder, and its features cover both modalities by construction.

    Steps 11 and 12 run back to back, with a memory probe before each (pull the code first):

        bash jobs/lab_run.sh slo_runs jobs/lab_slo_runs.sh /data/oct_data/oct-runs

    `SLO_RUNS=xattn` or `SLO_RUNS=joint` runs one of them. The log ends with `SLO runs finished, failed steps: N`. Then evaluate with the SLO features going to the heads, and sample:

        DOWN_ARGS=--slo-features bash jobs/lab_run.sh eval_xattn jobs/lab_evaluate.sh /data/oct_data/oct-runs/w2z1_xattn
        bash jobs/lab_run.sh eval_joint jobs/lab_evaluate.sh /data/oct_data/oct-runs/w2z1_joint

    What to read:
    - `w2z1_xattn`, training log: `val mse X (own SLO)  other SLO Y  no SLO Z`. The SLO helps if X is clearly below Y and Z (the cross-attention model: about 1%; the adapter: 0.25%). In `sample.py`, the denoising ratios at steps 800 and 950 with own vs another scan's SLO.
    - `w2z1_joint`, training log: `OCT with own SLO slice A  with another scan's B`. B clearly above A means the model uses the SLO to denoise the OCT. In `sample.py`, the line `OCT en-face view against the SLO`: real scans score about 0.2 with their own SLO and about 0 with another scan's (alignment check, 2026-11-06). Generated pairs that score near the real value mean the model learned how the two modalities fit together. The images `sample_*_slo.png` are generated SLOs.
    - Both: the band table and intensity numbers as for `w2z1_sqrt24`, the eye probe (the SLO shows the optic disc, so for SLO models it does not test the OCT features), and the generated scans on the VM. Matthias asked to see the generated OCTs once the SLO is in.

    Compare with `w2z1_sqrt24` on the heads, the band table and the images, not on loss: the SLO slice and the different padding change what the loss averages over.

13. Joint model with an own noise step for the SLO (2026-11-24, after steps 11 and 12 showed no SLO signal in training). Tests the inferred reason that the joint model ignores the SLO because both parts always share one noise step. Same setup as `w2z1_joint` plus `--slo-own-step` (pipeline step 8). Pull the code first:

        SLO_RUNS=joint_step bash jobs/lab_run.sh slo_step jobs/lab_slo_runs.sh /data/oct_data/oct-runs

    Then evaluate (no `--slo-features`; the joint model has no SLO encoder):

        bash jobs/lab_run.sh eval_step jobs/lab_evaluate.sh /data/oct_data/oct-runs/w2z1_joint_step

    What to read:
    - Training log, `OCT given a clean SLO: own A  another scan's B  SLO all noise C`. The SLO is used if A is clearly below B and C. The shared-step numbers on the same line should stay close to `w2z1_joint`'s.
    - `sample.py`, denoising table: own SLO clean against another scan's and against all noise, at steps 800 and 950, where the OCT is mostly noise.
    - `sample.py`, `OCT generated from a given real SLO`: the `from SLO` line, own against another scan's. Unlike the generated pairs of `w2z1_joint`, the SLOs here are real, so a pattern shared by all generated scans cannot raise own and other together; the `similarity between different scans` lines show whether generated scans share one. Real scans score about 0.2 against their own SLO and about 0 against another scan's. A value near the real one means the model draws the OCT to match the SLO it was given. View `given_*.png` next to `real_*.png` and `real_*_slo.png` on the VM.

14. Multimodal by alignment (2026-11-25, after Matthias asked to use the SLO in any way that makes the model multimodal, and steps 8 and 11 to 13 showed that the denoiser does not use the SLO). Pipeline step 8b. Two weights on the `w2z1_sqrt24` setup, back to back:

        SLO_RUNS="align align_strong" bash jobs/lab_run.sh slo_align jobs/lab_slo_runs.sh /data/oct_data/oct-runs

    `align` is `w2z1_align` with weight 0.01 (OCT encoder mostly shaped by denoising), `align_strong` is `w2z1_align_strong` with 0.1, and `align_jepa` is `w2z1_align_jepa`, the JEPA-style loss at weight 0.01. All three in one go (about 3 to 4 h each, inferred): `SLO_RUNS="align align_jepa align_strong"`. Then evaluate each with the SLO features going to the heads:

        DOWN_ARGS=--slo-features bash jobs/lab_run.sh eval_align jobs/lab_evaluate.sh /data/oct_data/oct-runs/w2z1_align

    What to read:
    - Training log: `same place: own SLO A  another scan's B` (A clearly above B means OCT and SLO features match at each place), `own SLO ranked first N of 53` (chance 1), and the val mse against `w2z1_sqrt24` (same units; a rise means the alignment costs denoising).
    - `sample.py`: band table, intensity and images as for `w2z1_sqrt24` (the denoiser is OCT-only).
    - Heads: OCT and SLO features together. The eye task is easy from the SLO alone, so it checks the pipeline only; sex is the placeholder until retinal age arrives with the data pull.
15. Second pretraining seed for the alignment result (2026-11-27). The retrieval (94 of 106) and the eye probe (0.97 from 37 labels, against 0.80) come from one pretraining run each. `jobs/lab_seed_runs.sh` trains `w2z1_align_s1` (weight 0.01) and `w2z1_sqrt24_s1` (the plain model, the run planned in step 10) with `--seed 1 --split-seed 42`, checks that both have `w2z1_sqrt24`'s split, then runs the eye probe at label fractions on both and the retrieval on `w2z1_align_s1`. If the split differs it stops before the heads. About 7 h in all (estimated: 2.6 h and 2.2 h of training, about 1 h of probes per run); `SEED=2` gives a third seed.

        bash jobs/lab_run.sh seed1 jobs/lab_seed_runs.sh /data/oct_data/oct-runs

    It replicates if `w2z1_align_s1` ranks most test scans' own SLO first place by place and its eye probe stays above `w2z1_sqrt24_s1`'s at every label count. The two seed-1 runs also give the seed-to-seed spread of the plain model, which step 10 asked for.

    Done 2026-11-27, 0 failed steps: both results replicate (under the alignment runs). `w2z1_sqrt24_s1` already had 200 epochs from step 10, so the job loaded it and did not retrain it. Third seed (`SEED=2`) done 2026-11-28, 0 failed steps: both results hold again.
16. JEPA with SIGReg against collapse (2026-11-27; Matthias's JEPA question from 2026-11-04). `w2z1_align_jepa` collapsed by epoch 5, so it could not answer whether prediction without negatives aligns OCT and SLO. `jobs/lab_jepa_sigreg.sh` trains `w2z1_align_jepa_sigreg`, the same run with `--slo-sigreg 0.05` (pipeline step 8b), checks its split against `w2z1_sqrt24`'s, then runs the eye probe at label fractions and the retrieval. About 4 h (estimated: 3 h of training at about 53 s per epoch, as `w2z1_align_jepa`, plus the probes). Done 2026-11-28, 0 failed steps (results under the alignment runs): no full collapse at each place, but a weak match and a lower eye probe than the plain model. Pull the code first:

        bash jobs/lab_run.sh sigreg jobs/lab_jepa_sigreg.sh /data/oct_data/oct-runs

    What to read:
    - Training log: `align loss A (SIGReg S)` and `same place: own SLO X  another scan's Y`. Collapse shows as X and Y both near 1, as in `w2z1_align_jepa` (0.998 and 0.998). S in the single digits or low tens means the place features are spread out (about 5 is the floor on random data); S in the hundreds or more means they are bunched together.
    - Retrieval: whether own SLO is ranked first place by place (`w2z1_align` 94 of 106, the collapsed run 1), and the turned-place control: if the own SLO at the turned place scores as high as at the right place, the features code the place, not the scan.
    - Eye probe at label fractions against `w2z1_align` (0.97 from 37 labels), `w2z1_align_jepa` (0.84) and `w2z1_sqrt24` (0.80).

    A third pretraining seed (step 15 with `SEED=2`, about 7 h, estimated) can be queued to start when this job ends:

        cd ~/oct-wd
        SEED=2 bash jobs/lab_after.sh lab_jepa_sigreg.sh seed2 jobs/lab_seed_runs.sh /data/oct_data/oct-runs

`male` and `righteye` are the only labels the pilot has. They check that the heads run end to end. They are not research results. Matthias (2026-11-23): retinal age would be the next target, but the pilot has no ages, so sex stays the placeholder task until the data pull; the pilot is for setting up the pipeline, and the model is retrained once the 5,000 to 10,000 scans from the pull arrive.

17. Public OCT foundation models as baselines (2026-11-28; the user, 2026-11-25; literature review step 2). Frozen features from MIRAGE (Base and Large), RETFound-OCT and OCTCube on the same 372 / 53 / 106 split, the same 24 B-scans per scan and the same label subsets as our eye probe, with the same linear probe (`downstream.py`'s, weight decay chosen on validation). For the 2D models (MIRAGE, RETFound) every B-scan gets a feature vector; the probe sees the mean over the 24 B-scans and, separately, the middle B-scan. OCTCube sees the whole scan.

    | Model | Weights (Hugging Face) | Licence | Access | Input as used here | Feature |
    |---|---|---|---|---|---|
    | MIRAGE-Base / -Large (Morano et al., npj Digit Med 2025; trained on Spectralis OCT and SLO) | `j-morano/MIRAGE-Base`, `j-morano/MIRAGE-Large`, `model.safetensors` (348 MB / about 1.2 GB) | CC BY-NC 4.0 | public | B-scan resized to 512 x 512, 0 to 1 | mean of 256 patch tokens, 768 / 1024 |
    | RETFound-OCT (Zhou et al., Nature 2023) | `YukunZhou/RETFound_mae_natureOCT`, `RETFound_mae_natureOCT.pth` (3.95 GB) | CC BY-NC 4.0 | gated: accept the terms on the model page (granted at once) | B-scan resized to 256 on the short side, centre crop 224, 3 channels, ImageNet normalisation | mean of patch tokens, layer norm, 1024 |
    | OCTCube (Liu et al., OCTCube-M; Nat Biomed Eng 2026) | `zucksliu/OCTCubeM`, `OCTCube.pth` (3.98 GB) | BSD 2-Clause | gated: accept the terms (granted at once) | whole scan resampled to 48 x 256 x 256 (trilinear), 0 to 1 | mean of patch tokens, 1024 |

    How the encoders were checked (2026-11-28, Great Lakes, no OCT data): the encoders in `oct_wd/baselines.py` are plain PyTorch, so the lab environment needs neither flash-attn (which OCTCube's own code imports) nor a pinned timm. MIRAGE-Base with its real weights gives the same tokens as the authors' `mirage_hf.py` (largest difference 0). The RETFound encoder matches timm's ViT with mean pooling and layer norm on random weights (difference 0). The OCTCube encoder matches the authors' `models_vit_st.py` on random weights (largest difference 6e-5 of 1.5, from the attention kernel), with and without q, k, v bias; checkpoints with fused (flash-attn) or separate q, k, v weights load to the same encoder, and 60-frame weights are resampled to 48. The real RETFound and OCTCube weights are gated, so they were not loaded here: `baseline_probe.py` refuses any file that lacks an encoder tensor and names the missing ones, so a layout we did not expect stops the run at the start instead of giving wrong features.

    Getting the weights onto the lab computer (about 10 GB in all; nothing leaves the machine). MIRAGE needs no account:

        df -h /data
        HF=https://huggingface.co
        mkdir -p /data/oct_data/public-weights/MIRAGE-Base
        cd /data/oct_data/public-weights/MIRAGE-Base
        curl -fL -O $HF/j-morano/MIRAGE-Base/resolve/main/model.safetensors
        mkdir -p ../MIRAGE-Large
        cd ../MIRAGE-Large
        curl -fL -O $HF/j-morano/MIRAGE-Large/resolve/main/model.safetensors

    RETFound-OCT and OCTCube: accept the terms on both model pages with a Hugging Face account, make a read token in the account settings, then type the token when `read -s` waits (it is not shown, not stored and not kept in the shell history). `-f` makes curl stop with an error instead of saving an error page if access was not granted:

        cd /data/oct_data/public-weights
        HF=https://huggingface.co
        read -s HF_TOKEN
        H="Authorization: Bearer $HF_TOKEN"
        R=YukunZhou/RETFound_mae_natureOCT
        curl -fL -H "$H" -O $HF/$R/resolve/main/RETFound_mae_natureOCT.pth
        curl -fL -H "$H" -O $HF/zucksliu/OCTCubeM/resolve/main/OCTCube.pth
        unset HF_TOKEN H

    Then pull the code and run all four (about 30 min, estimated; each model's features once, then 32 probes per pooling):

        cd ~/oct-wd
        git pull
        bash jobs/lab_run.sh baselines jobs/lab_baselines.sh /data/oct_data/oct-runs

    What to read: for each model, the table at the end (`pooling`, `fraction`, test AUROC mean and range over the five subsets) against our eye probe at the same label counts (`w2z1_align` three seeds: 0.961 / 0.971 / 0.971 / 0.969; `w2z1_sqrt24` three seeds: 0.788 / 0.855 / 0.879 / 0.892). Each model's first lines say how many encoder tensors were found; a missing-tensor message names the tensors and can be typed back as is. Caveats: the eye task is a pipeline check, not a research result; the three public models were trained on far more scans (MIRAGE about 261k samples, OCTCube about 26k volumes) and on other devices except MIRAGE (Spectralis, like ours); RETFound and MIRAGE are 2D and see one B-scan at a time; OCTCube was trained on volumes with many more B-scans than our 24, so resampling 24 to 48 frames is a shift from its training data.

18. Probes at a noise step above 0 (2026-11-30, while the data pull waits). Every probe so far reads the encoder at step 0. Diffusion features are often more useful at a light noise step, which is why the brain pipeline distils with CleanDIFT, so the missing sex signal may be a read-out problem rather than absent features. `jobs/lab_label_fraction.sh` now takes `STEPS` (default 0); each step gets its own result folders (`_t50`, `_t200`), so the step-0 results stay. One fixed noise draw per scan (`--seed`). About 8 h (estimated from step 15's 1 h per model, task and step):

        cd ~/oct-wd
        git pull
        R=/data/oct_data/oct-runs
        TASKS="male righteye" STEPS="50 200" \
          bash jobs/lab_run.sh steps jobs/lab_label_fraction.sh \
          $R/w2z1_sqrt24 $R/w2z1_align

    What to read: the summary tables, rows with `t` 50 and 200 against the step-0 rows (sex: `w2z1_align` 0.581 / 0.573 / 0.598 / 0.626, `w2z1_sqrt24` 0.530 / 0.544 / 0.525 / 0.492; eye: the three-seed means under step 17). If a step above 0 lifts sex or the plain model's eye probe, OCT distillation (open item) is worth porting; if not, the step-0 read-out stands.

### Reading the logs

| Line | Meaning |
|---|---|
| `epoch N: train mse … val mse …` | Diffusion loss. Lower is better. Compare runs of the same design only. The wavelet scaling differs between `w2z1` and `w1z1`, so their losses are on different scales |
| `val mse X (own SLO)  other SLO Y  no SLO Z` | The SLO test. X clearly below Y means the model uses the SLO |
| `val mse X (OCT A, SLO B)  OCT with own SLO slice C  with another scan's D` | Joint model. A and B are the loss on each part. D clearly above C means the model uses the SLO to denoise the OCT |
| Denoising table in `sample.py` | Ratio of model error to the error of guessing the average scan. Below 1 is better than the average. Compare within a design only: `wavelet.forward` scales coefficient power to 1/32 of the pixels' in `w2z1` and 1/8 in `w1z1`, while the added noise has the same size, so the same noise step hides more of the scan in `w2z1`. Compare designs on the heads and the generated-scan numbers |
| `test auroc …` in `downstream.py` | The head on held-out patients. Compare pretrained against `--random-init` |
| Band table in `sample.py` | Size of the wavelet coefficients, grouped by how many axes are detail (high-pass), for real and generated scans, and the noise added near the end of sampling. A generated / real ratio well below 1 for the detail groups means the model leaves out fine detail |

## Decisions in force

| Date | Decision | From |
|---|---|---|
| 2026-11-04 | OCT runs only on Armis2 and the lab computers; adapt the brain pipeline | Matthias |
| 2026-11-06 | No registration for now; check the stacks by slicing through them | Matthias, Hayagreev |
| 2026-11-06 | Use the 25-slice scans; set the 7 longer scans aside | Hayagreev |
| 2026-11-09 | The two 512-slice scans look smooth across slices, so the scanner corrects motion and registration stays out | Dense check, Matthias's rule |
| 2026-11-09 | Split 70 / 10 / 20 into train, validation and test | Lubomir |
| 2026-11-09 | Try one wavelet level (8 channels) | Matthias |
| 2026-11-09 | Prepare global classification and regression heads; drop the decoder at downstream time | Matthias |
| 2026-11-09 | Add the SLO as a conditioner through an encoder | Matthias |
| 2026-11-09 | Make runs work the same on both lab computers | Lubomir |
| 2026-11-09 | Use the pilot for setup and pretraining only; disease sets come separately from Peter | Matthias, Lubomir |
| 2026-11-23 | The pipeline and its spacing choices stand; no further changes needed there | Matthias |
| 2026-11-23 | The model must be multimodal: features from both OCT and SLO for the downstream tasks | Matthias |
| 2026-11-23 | SLO: first cross-attention with a larger SLO representation at several levels; if that still shows no signal, the SLO as an extra slice after the wavelet step (joint model) | Matthias |
| 2026-11-23 | Downstream target: retinal age when ages exist; until then sex prediction as the placeholder task, only to have the fine-tuning pipeline ready | Matthias |
| 2026-11-23 | Organize the scripts so Hayagreev can take over: pretraining, distillation and fine-tuning on a new data folder | Matthias |
| 2026-11-23 | Next meeting with Peter on 2026-12-07; Hayagreev to have the MRN lists ready by then | Matthias |

## Results so far (pilot, aggregates only)

**Cohort.** 538 scans: 531 with 25 B-scans, 5 with 97, 2 with 512. B-scans are 512 wide × 496 deep, with slices about 0.25 mm apart (0.20 to 0.33 mm). The SLO is 768 × 768, 30°; the scan area is a square 20° raster. Two spacing columns in the cohort CSV are swapped: `bscanPixelspacingWidth` holds the axial 3.87 µm.

**QC.**
- **OCT matches its SLO.** Median correlation 0.197 with its own SLO vs 0.000 with another scan's; its own SLO is the best match in 527 of 531 scans.
- **Slice jumps.** 431 of 531 scans have no sudden jump between neighbouring slices of 5 px (about 19 µm) or more; 25 have one of 20 px or more.
- **Dense scans.** The two 512-slice scans show a smooth outer retina across slices and sharp vessels from above.

**First baseline** (Armis2, `w2z1`, batch 4, 50 epochs, older 80/20 split with no test part):
- Validation loss 0.00708 at epoch 1, 0.00197 at epoch 50; training loss 0.00172.
- Samples show a dark area above the retina, a bright band at its base and layered stripes, but are very blurry.
- The run was continued to 200 epochs on 2026-11-09 under the same older split. Keep it for reference only. It cannot be used for downstream tests, because its training scans include patients that are in the new test split.

**Corrected split on the RTX 5090** (2026-11-10). Split 70/10/20, so 372 training, 53 validation and 106 test scans. 200 epochs, effective batch 4, one seed. Numbers typed back from the logs.

Validation diffusion loss. Compare rows of the same design only.

| Run | Epoch 50 | 100 | 150 | 200 |
|---|---|---|---|---|
| `w2z1` | 0.001562 | 0.001479 | 0.001467 | 0.001399 |
| `w2z1` + SLO, own SLO | 0.001569 | 0.001512 | 0.001431 | 0.001401 |
| `w2z1` + SLO, another scan's SLO | 0.001572 | 0.001555 | 0.001465 | 0.001417 |
| `w2z1` + SLO, no SLO | 0.001573 | 0.001520 | 0.001430 | 0.001412 |
| `w1z1` (batch 2 × accum 2, peak 20.1 GB) | 0.005062 | 0.004604 | 0.004586 | 0.004486 |

`w2z1` with `--band-scale` (2026-11-11, `w2z1_band`, batch 4, 43 s per epoch, peak 9.30 GiB, as for `w2z1`):
- **Band sizes measured on the 372 training scans:** root mean square 0.8245, 0.0592, 0.0291, 0.0228, 0.0191 and 0.0178 for 0 to 5 detail axes. The smallest single band is 0.0118. The four validation scans in the band table are smoother: 0.0103 to 0.0186 for 2 to 5 axes.
- **Validation loss, in band-scaled units:** 0.788 at epoch 1, then 0.573, 0.544, 0.532 and 0.526 at epochs 50, 100, 150 and 200. Predicting zero would give about 1. This cannot be compared with the table above.

`w2z1` with `--band-scale 0.5` (2026-11-12, `w2z1_sqrt`, batch 4, 42 to 44 s per epoch, peak 9.30 GiB):
- **Band sizes:** the same as `w2z1_band` (same split), now divided by their square roots.
- **Validation loss, in its own units:** 0.0318 at epoch 1, then 0.0201, 0.0197, 0.0195 and 0.0193 at epochs 50, 100, 150 and 200. Predicting zero would give at most about 0.055. Not comparable with `w2z1` or `w2z1_band`.

`w1z1` with `--band-scale 0.5` (2026-11-13, `w1z1_sqrt`, batch 2 × accum 2, 125 s per epoch, peak 20.08 GiB, as for `w1z1`):
- **Band sizes measured on the 372 training scans:** root mean square 0.8276, 0.0839, 0.0451 and 0.0297 for 0 to 3 detail axes, divided by their square roots.
- **Validation loss, in its own units:** 0.0788 at epoch 1, then 0.0333, 0.0324, 0.0320 and 0.0319 at epochs 50, 100, 150 and 200 (lowest 0.0318 at epoch 196). Predicting zero would give about 0.16. Not comparable with any other run.

`w2z1` with the SLO adapter and `--band-scale 0.5` (2026-11-18 to 19, `w2z1_adapter`, batch 4, 45 to 48 s per epoch, peak 9.63 GiB, 23,971,680 parameters; memory probe 9.25 GiB at batch 4, 17.60 GiB at batch 8):
- **Band sizes:** identical to `w2z1_band` and `w2z1_sqrt`, so its loss is in the same units as `w2z1_sqrt`.
- **Validation loss, own SLO:** 0.0315 at epoch 1, then 0.0201, 0.0198, 0.0194 and 0.0192 at epochs 50, 100, 150 and 200 (lowest 0.019189 at epoch 197). `w2z1_sqrt` without any SLO: 0.0201, 0.0197, 0.0195, 0.0193.
- **SLO test:** at epoch 200, another scan's SLO 0.019316 (+0.44%) and no SLO 0.019261 (+0.16%) against own 0.019231. Over epochs 151 to 200 another scan's SLO is worse than own in all 50 epochs, by about 0.25% on average; no SLO is worse in 43 of 50, by about 0.15%. The gap was near zero in the first 10 epochs.
- **What the training log says:** the model uses the SLO consistently but it barely lowers the loss, and with no SLO it matches `w2z1_sqrt`. The cross-attention model's 1% was in unscaled units, where the coarse bands that an SLO can inform weigh more, so the two percentages are not like for like (inferred). The loss averages over all noise levels; an SLO can only help where the OCT is mostly noise, so the per-step denoising numbers from `sample.py` (own, other, no SLO) are the better test.
- **Denoising on 20 validation scans** (2026-11-19; ratio to the average scan, lower is better), own / another scan's / no SLO:

  | Noise step | Own SLO | Another scan's SLO | No SLO |
  |---|---|---|---|
  | 50 | 0.413 | 0.413 | 0.413 |
  | 200 | 0.761 | 0.760 | 0.758 |
  | 500 | 0.895 | 0.896 | 0.894 |
  | 800 | 0.973 | 0.977 | 0.972 |
  | 950 | 1.056 | 1.060 | 1.051 |

  No SLO is as good as the scan's own SLO at every step, including 800 and 950, where the OCT is almost all noise and the SLO should help most. Another scan's SLO costs about 0.4% at 800 and 950. The ratios are in the same units as `w2z1_sqrt`'s, but only its step-950 ratio (1.04) is recorded here.
- **Generated scans** (4, each from the SLO of a validation scan): less fine texture than `w2z1_sqrt`. Generated / real is 1.080 for the coarse band, 1.332 for one detail axis, then 0.751, 0.537, 0.482 and 0.440 (band table above; `w2z1_sqrt` 1.25 to 1.98). Intensity on the same 4 real scans:

  | | Real | `w2z1_sqrt` | `w2z1_adapter` |
  |---|---|---|---|
  | Mean | -0.665 | -0.579 | -0.669 |
  | Median | -0.908 | -0.827 | -0.994 |
  | Black share | 0.346 | 0.176 | 0.568 |
  | Within-slice change | 0.084 | 0.110 | 0.027 |
  | Slice-to-slice change | 0.123 | 0.172 | 0.069 |

  Smoother and with more pure background than real scans. The cause is not known, and 4 scans is few; the 8 images are for viewing on the VM.
- **Heads** (heads table above): the eye probe scores 0.948, the highest of any run. The adapter feeds the SLO, which shows the optic disc, into every encoder level, so this does not test the OCT features. Sex is at chance. In sex finetuning the training loss falls to 0.0001 from pretrained weights and from random init while validation stays between 0.43 and 0.64: the SLO is memorised as a per-person fingerprint, as with the cross-attention model, now completely (`w2z1` about 0.68).
- **What this says.** The adapter does not help the denoiser at any noise level. It costs 4.2 million parameters and about 10% more time per epoch, and its generated scans have less texture. On this evidence it should not go forward into pretraining; whether the SLO enters later as a separate input to a diagnosis head is a decision for the lab.

`w2z1` with 24 slices and `--band-scale 0.5` (2026-11-19, `w2z1_sqrt24`, `--keep-slices 24 --target 24 512 512 --z-down 0 0 1 1`, batch 4, 36 to 42 s per epoch, peak 9.38 GiB, 19,731,792 parameters as for `w2z1`; memory probe 9.10 GiB at batch 4, 17.47 GiB at batch 8):
- **Memory did not fall:** peak 9.38 GiB against 9.30 for `w2z1_sqrt`, not the 10% saving I estimated. Keeping 12 slices to the third level makes the two attention levels hold 3 times as many positions (6 × 16 × 16 and 3 × 8 × 8), and attention cost grows with their square (inferred). Epochs are about 13% faster (37 against 42 to 44 s).
- **Band sizes:** 0.7728, 0.0548, 0.0329, 0.0259, 0.0217, 0.0202 for 0 to 5 detail axes. With less -1 padding the coarse band is smaller and the in-plane detail bands larger than with 32 slices.
- **Validation loss, in its own units:** 0.0325 at epoch 1, then 0.0225, 0.0219, 0.0215 and 0.0213 at epochs 50, 100, 150 and 200 (lowest 0.021251 at epoch 196). Not comparable with `w2z1_sqrt`: different band sizes and less padding.
- **Eye probe at label fractions** (2026-11-19, same five subsets as the other runs), test AUROC mean (min to max):

  | Training scans with labels | `w2z1_sqrt24` pretrained | `w2z1_sqrt24` random init | `w2z1_sqrt` pretrained | `w1z1` pretrained |
  |---|---|---|---|---|
  | 37 (10%) | 0.803 (0.703–0.885) | 0.491 (0.392–0.559) | 0.745 (0.665–0.843) | 0.801 (0.740–0.830) |
  | 93 (25%) | 0.869 (0.848–0.922) | 0.501 (0.410–0.589) | 0.805 (0.773–0.824) | 0.849 (0.794–0.878) |
  | 186 (50%) | 0.880 (0.857–0.901) | 0.500 (0.477–0.542) | 0.816 (0.804–0.843) | 0.868 (0.810–0.901) |
  | 372 (100%) | 0.897 (CI 0.826–0.952) | 0.465 | 0.821 (CI 0.728–0.900) | 0.891 |

  - **Above `w2z1_sqrt` at every label count,** by 0.06 to 0.08. With 93 and 186 labels its lowest subset is above `w2z1_sqrt`'s highest; with 37 the ranges overlap, and with all labels the CIs overlap.
  - **Level with `w1z1`,** the best probe so far, at 9.4 GB and 37 s per epoch against 20 GB and 125 s.
  - **Cause not known.** Three things changed at once: B-scan 25 is dropped, padding falls from 24% to 3%, and the slice axis stays whole for two more levels. The probe averages each level's features over the whole volume, padding included, but padding is the same for every scan, and the standardised linear probe should absorb a constant shift (inferred). There is one pretraining run per design, so a gap of this size could partly be the pretraining seed (not measured).
  - The random-init probe is at chance and sees band-scaled input, so it is not compared across runs.
- **Scan report** (2026-11-19, all 159 validation and test scans, 399 s). PSNR is computed on the scan's own slices with padding removed: 24 B-scans here, 25 for `w2z1_sqrt`. The noisy input PSNR is within 0.07 dB of `w2z1_sqrt` at every step, so the steps are about equally hard in both runs and the restored PSNR can be compared roughly. Median (25th to 75th percentile):

  | Noise step | PSNR, dB | Noisy input PSNR, dB | SSIM | Gain over noisy input, `w2z1_sqrt24` / `w2z1_sqrt` | SSIM, `w2z1_sqrt` |
  |---|---|---|---|---|---|
  | 50 | 24.28 (22.13–25.71) | 20.23 (20.07–20.38) | 0.632 (0.609–0.662) | 4.05 / 4.41 dB | 0.653 |
  | 200 | 21.81 (19.27–23.47) | 9.94 (9.93–9.95) | 0.402 (0.339–0.493) | 11.87 / 11.84 dB | 0.402 |
  | 500 | 20.31 (18.21–21.74) | 5.86 (5.74–6.02) | 0.335 (0.237–0.446) | 14.45 / 14.30 dB | 0.331 |

  - **Level with `w2z1_sqrt` at steps 200 and 500, slightly worse at step 50** (0.4 dB, SSIM 0.02 lower). Cause not known.
  - **Same group pattern as `w2z1_sqrt`:** no difference by eye (p 0.32 to 0.86); `male` 0 restores slightly better, SSIM p 0.020 and 0.028 at steps 200 and 500, PSNR p 0.07 to 0.11. None passes the Bonferroni threshold of 0.004. Both runs score the same scans, so the repeat points to the scans rather than to one model (inferred).
  - **Lowest PSNR at step 200:** 14.68, 15.10, 15.34 and 15.63 dB, the same range as `w2z1_sqrt`; whether they are the same scans was not checked.
- **What this says.** On the eye probe, `w2z1_sqrt24` is the best `w2z1` run so far, at the same memory and 13% less time per epoch, and it restores as well as `w2z1_sqrt` except at the lightest noise. Still to come: the band table, intensity numbers and finetune heads (`eval_next`), the images on the VM, and a second pretraining seed to size the seed effect.

`w2z1_xattn`, SLO through cross-attention at levels 0, 1 and 2 with 256 tokens of 160 (2026-11-24, run plan step 11, on the `w2z1_sqrt24` setup, batch 4, 43 to 48 s per epoch with a few slower ones, peak 10.52 GiB, 24,044,840 parameters; memory probe 10.23 GiB at batch 4, 19.69 GiB at batch 8, 0 failed steps):
- **Band sizes:** identical to `w2z1_sqrt24`, so the two losses are in the same units.
- **Validation loss, own SLO:** 0.0324 at epoch 1, then 0.0226, 0.0218, 0.0214 and 0.0213 at epochs 50, 100, 150 and 200 (lowest 0.021246 at epoch 192). `w2z1_sqrt24` without any SLO: 0.0225, 0.0219, 0.0215 and 0.0213 (lowest 0.021251). The SLO does not lower the loss.
- **SLO test:** at epoch 200, another scan's SLO 0.021369 (+0.32%) and no SLO 0.021321 (+0.09%) against own 0.021301. Over epochs 151 to 200, another scan's SLO is worse than own in all 50 epochs, by about 0.18% on average; no SLO is worse in 41 of 50 (2 ties), by about 0.07%. The adapter gave 0.25% and 0.15%, so more tokens and more cross-attention levels did not strengthen the SLO's effect.
- **Denoising on 20 validation scans** (2026-11-25; ratio to the average scan), own / another scan's / no SLO: 0.413 / 0.413 / 0.413 at step 50, 0.751 / 0.751 / 0.751 at 200, 0.886 / 0.887 / 0.887 at 500, 0.972 / 0.975 / 0.973 at 800 and 1.040 / 1.045 / 1.040 at 950. As with the adapter, no SLO is as good as the scan's own SLO at every step, and another scan's costs about 0.3 to 0.5% at 800 and 950.
- **Generated scans** (4, each from the SLO of a validation scan): generated / real by detail axes 1.005, 0.939, 0.760, 0.672, 0.595 and 0.462, so less fine texture than real. Intensity against the same 4 real scans: mean -0.653 (real -0.666), median -0.930 (-0.908), p99 0.846 (1.000), black share 0.201 (0.347), within-slice change 0.039 (0.084), slice-to-slice change 0.086 (0.123). The en-face check against the SLO each scan was generated from was not in this version of `sample.py`; it is added for the next run (rerun `sample.py` alone to get it).
- **Heads** (heads table, with `--slo-features`): the eye probe scores 0.983 pretrained and 0.946 from random init, because the SLO features show the optic disc even from an untrained SLO encoder. Sex is at chance (probe 0.517, finetune 0.593). In sex finetuning the training loss falls to 0.0016 while validation stays near 0.5, so the SLO is again memorised as a per-person fingerprint.
- **What this says.** 256 tokens and cross-attention at five levels give the same result as the adapter: the model reads the SLO a little, but its own SLO does not help it denoise at any noise level. This closes run plan step 11 with no SLO signal.

`w2z1_joint`, OCT and SLO in one volume (2026-11-24, run plan step 12, `--slo-slice raster`, 24 B-scans and the SLO pair in a 32 × 512 × 512 target, `--band-scale 0.5`, batch 4, 47 to 58 s per epoch with a few slower ones, peak 13.00 GiB, 19,731,792 parameters; memory probe 12.63 GiB at batch 4, 24.39 GiB at batch 8, 0 failed steps):
- **Band sizes:** 0.8056, 0.0481, 0.0286, 0.0224, 0.0188 and 0.0175 for 0 to 5 detail axes (smallest band 0.0115). They are measured with the SLO slice and 6 padded slices, so this loss is not comparable with the other runs.
- **Validation loss:** whole volume 0.0306 at epoch 1, then 0.0204, 0.0200, 0.0198 and 0.0196 at epochs 50, 100, 150 and 200 (lowest 0.019541 at epoch 192). OCT part 0.1386 at epoch 1 and 0.0986 at epoch 200; SLO part 0.0674 and 0.0335.
- **SLO test:** the OCT part scores 0.099462 with the scan's own SLO slice and 0.099472 with another scan's at epoch 200 (+0.01%). Over epochs 151 to 200, another scan's slice is worse in 36 of 50 epochs, by about 0.006% on average, about 30 times less than in `w2z1_xattn`. The model learns to generate the SLO slice (its loss halves) but does not use it to denoise the OCT. The `OCT` and `OCT with own SLO slice` numbers differ because the last validation batch holds one scan (53 = 13 × 4 + 1), which has no partner for the swap; the paired numbers leave it out.
- **Possible reasons (inferred, not tested):** both parts share one noise step, so wherever the OCT is noisy enough for the SLO to help, the SLO slice is just as noisy. The SLO's slow axis also lies along depth inside its slice, so B-scan k has to be matched to SLO row k across the volume rather than through nearby voxels. A separate noise step for each part, with the SLO sometimes left clean (as in UniDiffuser), would test the first reason and would also give an OCT-given-SLO model. Not built.
- **Denoising on 20 validation scans** (2026-11-25, whole volume including the SLO slice): 0.390, 0.743, 0.894, 0.977 and 1.048 at steps 50, 200, 500, 800 and 950.
- **Generated OCT** (4 scans, B-scans only): generated / real by detail axes 0.999, 0.992, 1.117, 1.064, 0.958 and 0.723 (same real scans and real sizes as `w2z1_xattn`). Intensity: mean -0.671 (real -0.666), median -0.909 (-0.908), p99 0.672 (1.000), black share 0.269 (0.347), within-slice change 0.067 (0.084), slice-to-slice change 0.112 (0.123). On these numbers it is the closest to real of any run so far, on 4 samples and one seed; the images have not been viewed yet. Its 4 samples may be much alike, as in `w2z1_joint_step` (similarity not measured in this version of `sample.py`).
- **Generated SLO slice:** too bright, mean 0.368 against -0.020 real (std 0.427 against 0.443).
- **OCT en-face view against the SLO:** real scans 0.147 with their own SLO (0.120 to 0.162 on these 4 scans) and -0.001 with another scan's. Generated pairs 0.353 with their own generated SLO and 0.341 with another sample's. Own and other are almost equal, so the generated OCT does not match its own SLO more than any other generated SLO: the model did not learn which SLO goes with which OCT. The high level of both means the generated samples share a pattern that real scans do not (fewer differences between samples, or an artefact at fixed positions). `sample.py` now prints the similarity between different scans; in `w2z1_joint_step` the generated SLOs are nearly identical (0.709 against 0.001 real), which explains this pattern there. View the 8 images on the VM side by side.
- **Heads** (heads table): eye probe 0.866 pretrained against 0.679 from random init (random features of the SLO slice already show the optic disc); finetune 0.984 against 0.955. In eye finetuning from pretrained weights, validation AUROC reaches 0.99 at epoch 4; from random init it stays between 0.54 and 0.61 for 8 epochs and reaches 1.0 at epoch 12. Sex is at chance (probe 0.436, finetune 0.541), and unlike the SLO-encoder models the training loss stays near 0.67, so the joint model does not memorise sex in 20 epochs.
- **What this says.** The joint model generates OCTs with the most realistic texture and intensity so far and keeps the OCT features (eye probe 0.866), but it does not tie the OCT to the SLO. The own-step test is run plan step 13 (`w2z1_joint_step`).

`w2z1_joint_step`, joint model with an own noise step for the SLO (2026-11-25, run plan step 13, as `w2z1_joint` plus `--slo-own-step`, 19,765,192 parameters, 0 failed steps):
- **Denoising on 20 validation scans** (B-scans only; ratio to the average scan), same step / own SLO clean / another scan's SLO clean / SLO all noise: 0.402 / 0.400 / 0.400 / 0.427 at step 50, 0.752 / 0.751 / 0.751 / 0.754 at 200, 0.900 for all four at 500, 0.973 / 0.972 / 0.973 / 0.973 at 800 and 1.033 / 1.030 / 1.031 / 1.033 at 950. A clean SLO of the scan itself is no better than a clean SLO of another scan at any step. An all-noise SLO slice costs 7% at step 50, so the model reacts to the slice's noise level but not to its content.
- **OCT generated from a given real SLO** (8 validation scans): en-face view against that SLO -0.004 (-0.031 to 0.018), against another scan's -0.003. Real scans: 0.157 (0.075 to 0.234) and 0.009. The generated OCT does not follow the SLO it is given. Similarity between different scans: generated 0.718, real 0.372.
- **Jointly generated pairs** (4): en-face against own generated SLO 0.608, against another sample's 0.601. Similarity between different samples: en-face views 0.702 (real 0.377), SLOs 0.709 (real 0.001). The generated SLOs are nearly the same image, so own against other says nothing here; the same holds for `w2z1_joint`'s 0.353 against 0.341. Real en-face views share 0.37 between scans, probably the fovea at the centre of every scan (inferred).
- **Generated scans are worse than `w2z1_joint`'s:** joint samples mean -0.402 (real -0.666), median -0.615 (-0.908), black share 0.001 (0.347), slice-to-slice 0.101 (0.123), within-slice 0.060 (0.084); generated / real by detail axes 0.751, 0.852, 0.749, 0.677, 0.595 and 0.467. Scans from a given SLO: mean -0.480 (real -0.600 on those 8), black share 0.008 (0.330). Generated SLO slice mean 0.488 (real -0.020). Cause not known; the one-step denoising ratios are in line with `w2z1_joint`, so the problem appears only over the full sampling chain.
- **Heads** (heads table): eye probe 0.898 pretrained against 0.649 from random init (level with `w2z1_sqrt24`'s 0.897, above `w2z1_joint`'s 0.866); finetune 0.994 against 0.981, with pretrained weights reaching validation 0.99 at epoch 3 against epoch 8 from random init. Sex at chance (probe 0.573, finetune 0.585). Encoder 7,923,440 parameters.
- **What this says.** The shared noise step was not the reason the joint model ignores the SLO: given its own clean SLO, the model still neither denoises better nor generates an OCT that matches it. The other inferred reason, the SLO's slow axis along depth, is also unlikely to be the whole story, because the adapter (step 8) fed SLO features aligned with each scan line at every level and did not help either. Across the five designs (cross-attention with 64 and 256 tokens, adapter, joint, joint with an own step) the denoiser never gains from the SLO. A likely reason (inferred): the real OCT en-face view correlates with its SLO at only about 0.15 to 0.2 after high-pass, so the SLO carries a few percent of the fine en-face detail and almost none of the whole-volume error the loss measures. Suggested for the lab: stop feeding the SLO into the denoiser; for multimodal downstream features, combine OCT features from the OCT model with features from a separate SLO encoder in the head, or align the two with a contrastive loss as OCTCube-M does. The pilot cannot test either (its labels are sex, at chance, and the eye, which the SLO shows directly); retinal age after the data pull would.

Alignment runs, run plan step 14 (2026-11-26, typed back, 200 epochs each, 0 failed steps; all on the `w2z1_sqrt24` setup with the same band sizes, so val mse is in `w2z1_sqrt24`'s units). Means over epochs 191 to 200:

| Run | Weight, loss | Same place: own SLO / another scan's | Whole scan: own / others | Own SLO ranked first, of 53 (chance 1) | Val mse (`w2z1_sqrt24` 0.0213) | Peak, time per epoch, parameters |
|---|---|---|---|---|---|---|
| `w2z1_align` | 0.01, contrastive | 0.514 / 0.146 | 0.136 / -0.018 | 4.4 | 0.02165 (+1.6%) | 11.41 GiB, 47 s, 20,595,216 |
| `w2z1_align_strong` | 0.1, contrastive | 0.515 / 0.126 | about 0.16 / -0.01 | 5.0 | 0.02218 (+4%) | 11.41 GiB, 47 s, 20,595,216 |
| `w2z1_align_jepa` | 0.01, JEPA-style | 0.998 / 0.998 | 1.000 / 1.000 | about 1 | 0.02136 (same) | 12.02 GiB, 53 s, 41,454,112 (with the EMA copies) |
| `w2z1_align_s1` (seed 1, step 15) | 0.01, contrastive | 0.489 / 0.133 | 0.165 / -0.007 | 3.3 | 0.02163 (+1.5%) | 11.41 GiB, 47 s, 20,595,216 |
| `w2z1_align_s2` (seed 2, step 15) | 0.01, contrastive | 0.503 / 0.136 | 0.166 / -0.012 | 1.6 | 0.02162 (+1.4% against `w2z1_sqrt24_s2`'s 0.02132) | 11.41 GiB, 48 s, 20,595,216 |
| `w2z1_align_jepa_sigreg` (step 16) | 0.01, JEPA-style with SIGReg 0.05 | 0.071 / 0.039 | 1.000 / 1.000 | 1.0 | 0.02158 (+1.3%) | 12.02 GiB, 53 s, 41,454,112 (with the EMA copies); SIGReg 7.0 |

- **Contrastive alignment works at each place along the scan lines.** The cosine with the scan's own SLO rose steadily from 0 to about 0.51, against about 0.15 for another scan's SLO at the same place (the 0.15 is anatomy all scans share, as the 0.37 en-face similarity between real scans). The gap was still growing at epoch 200 (align loss 4.34 to 1.99). This is the first SLO design in which the OCT features carry scan-specific information that matches the SLO.
- **Whole-scan matching is weak**, as expected from the literature (Sükei et al., about 0.1 top-1 at 153k pairs): own SLO ranked first for 2 to 9 of 53 validation scans (chance 1).
- **The weight:** 0.1 gives the same alignment as 0.01 but costs 4% instead of 1.6% in denoising loss. 0.01 is the better setting.
- **JEPA collapsed:** from epoch 5 the prediction matches every scan's SLO target equally (cosine 0.998 own and other), the loss went to about 0.002 and ranking is at chance. The EMA target and predictor did not prevent collapse at this data size. Fix to try: LeJEPA's SIGReg (or a variance term) on the embeddings, or JEPA together with the contrastive term.
- **Evaluations** (2026-11-26, typed back, `eval_align` with `--slo-features`, 0 failed steps). Denoising on 20 validation scans, ratio to the average scan at steps 50, 200, 500, 800 and 950:

  | Run | 50 | 200 | 500 | 800 | 950 |
  |---|---|---|---|---|---|
  | `w2z1_align` | 0.448 | 0.769 | 0.892 | 0.970 | 1.048 |
  | `w2z1_align_strong` | 0.492 | 0.790 | 0.902 | 0.985 | 1.056 |
  | `w2z1_align_jepa` | 0.408 | 0.751 | 0.888 | 0.967 | 1.033 |
  | `w2z1_xattn`, no SLO (same setup and loss as `w2z1_sqrt24`, whose own ratios are not recorded) | 0.413 | 0.751 | 0.887 | 0.973 | 1.040 |

- **Alignment costs denoising at light noise:** 8% at step 50 and 2% at step 200 with weight 0.01, 19% and 5% with 0.1, nothing from step 500 on. The contrastive term works on the OCT encoder's features of the clean scan, so it pulls hardest where the input is nearly clean (inferred). JEPA denoises like the OCT-only model, as expected once its loss had collapsed.
- **Generated scans** (4 per run, against the same 4 real scans as `w2z1_xattn`). Generated / real by 0 to 5 detail axes, then black share (real 0.347) and within-slice change (real 0.084):
  - `w2z1_align`: 1.131, 0.718, 0.371, 0.291, 0.246, 0.272; 0.655; 0.016 (median -0.997, real -0.908)
  - `w2z1_align_strong`: 1.067, 0.682, 0.384, 0.265, 0.255, 0.250; 0.386; 0.019
  - `w2z1_align_jepa`: 1.019, 0.754, 0.466, 0.368, 0.322, 0.308; 0.161; 0.027
  - `w2z1_xattn`: 1.005, 0.939, 0.760, 0.672, 0.595, 0.462; 0.201; 0.039

  All three are smoother than `w2z1_xattn`'s samples, JEPA included, although its one-step denoising is the same. `w2z1_align`'s samples are too dark (two thirds of voxels at the black floor). Black share does not follow the weight (0.655 at 0.01, 0.386 at 0.1), so with 4 samples and one seed part of the spread is sample to sample (inferred). Images not viewed yet.
- **Heads** (heads table). With SLO features the eye task is solved by the SLO alone: the random-init probe scores 0.939, as with `w2z1_xattn` (0.946), against about 0.47 to 0.54 for OCT features from random init. The pretrained probes (0.985, 0.991, 0.997) are level with `w2z1_xattn`'s 0.983, and the collapsed JEPA run scores highest, so the eye task cannot show whether alignment helps. Sex stays at chance: probe 0.588, 0.617 and 0.554, finetune 0.605, 0.605 and 0.569. The 0.617 (CI 0.502 to 0.719) is one of about 40 sex results across the runs so far, all between 0.43 and 0.62. Sex finetuning again drives the training loss towards 0 with validation near 0.5, except for JEPA (0.66 at epoch 20). The random-init probe numbers are identical in the three runs (0.512 sex, 0.939 eye): same seed and same encoder.
- **OCT encoder alone on the eye probe** (2026-11-26, typed back, no SLO features, feature size 560, all 372 labels; logs `eye_align` and `eye_strong`): `w2z1_align` 0.961 (0.915–0.995), `w2z1_align_strong` 0.967 (0.929–0.992), against `w2z1_sqrt24`'s 0.897 (0.826–0.952). The SLO is not an input here, so the higher score comes from what the OCT encoder learned during pretraining. This is the first sign that the SLO changed the OCT features. Caveats: one pretraining seed per run, the gap (0.06 to 0.07) is the size of the gap between `w2z1_sqrt` and `w2z1_sqrt24`, and the two CIs overlap. Checks: the label-fraction probe on `w2z1_align`, and the same on `w2z1_align_jepa` as a control (same SLO encoder, data loading and training, but its alignment loss collapsed, so its OCT encoder is shaped by denoising alone):

      bash jobs/lab_run.sh frac_align jobs/lab_label_fraction.sh /data/oct_data/oct-runs/w2z1_align /data/oct_data/oct-runs/w2z1_align_jepa

- **Eye probe at label fractions, OCT features only** (2026-11-26, typed back, `frac_align`; same five subsets as the other runs). Test AUROC mean (min to max):

  | Training scans with labels | `w2z1_align` pretrained | `w2z1_align_jepa` pretrained (control) | `w2z1_sqrt24` pretrained | Random init (all three) |
  |---|---|---|---|---|
  | 37 (10%) | 0.974 (0.958–0.983) | 0.839 (0.765–0.903) | 0.803 (0.703–0.885) | 0.491 (0.392–0.559) |
  | 93 (25%) | 0.977 (0.961–0.986) | 0.875 (0.850–0.909) | 0.869 (0.848–0.922) | 0.501 (0.410–0.589) |
  | 186 (50%) | 0.971 (0.957–0.983) | 0.878 (0.865–0.893) | 0.880 (0.857–0.901) | 0.500 (0.477–0.542) |
  | 372 (100%) | 0.961 (CI 0.915–0.995) | 0.887 (CI 0.814–0.942) | 0.897 (CI 0.826–0.952) | 0.465 |

  - **The gain holds at every label count.** At 37, 93 and 186 labels the lowest `w2z1_align` subset is above the highest `w2z1_sqrt24` subset. With 37 labels the aligned encoder is already at its best; more labels do not raise it.
  - **Same split and subsets:** the random-init numbers are identical to `w2z1_sqrt24`'s, digit for digit, so the test set and subsets are the same.
  - **Control:** the collapsed JEPA run, with the same SLO encoder, data loading and training length, is level with `w2z1_sqrt24` at every label count (0.839, 0.875, 0.878 and 0.887 against 0.803, 0.869, 0.880 and 0.897, ranges overlapping) and below every `w2z1_align` subset. So the whole gain comes from the contrastive alignment, not from the rest of the aligned setup.
  - **What it does and does not show:** the SLO is not an input at test time, so the OCT encoder learned this from being matched to the SLO along the scan lines. Eye side is what the SLO shows most directly (the optic disc), so this task favours alignment. It shows that SLO information reached the OCT features, not that they are better for age or disease.
  - `summarize_downstream.py` pooled results with and without `--slo-features` in one row (its 372-label rows read 0.973 and 0.702, the means of 0.961 and 0.985, and of 0.465 and 0.939). Fixed 2026-11-26: rows are now split by an `inputs` column (OCT, OCT+SLO, and the joint pool). Rerun it on any run that has both kinds of result. The fixed version produced the `w2z1_align_jepa` summary of `frac_align` (pulled while the job ran), with OCT and OCT+SLO rows apart.

- **What this says.** Contrastive alignment gives OCT features that match the SLO at each place (training log) and, on three pretraining seeds, an OCT-only eye probe at 0.95 to 0.98 from 37 labels on, against 0.77 to 0.90 for the plain model (and 0.84 to 0.89 for the collapsed JEPA control, one seed), at the cost of 8% in denoising at step 50 and smoother samples. With SLO features the pilot labels cannot show a gain: the SLO shows the eye directly, and sex is at chance for every encoder. JEPA with SIGReg against collapse (run plan step 16) no longer collapses at each place but matches weakly and lowers the eye probe to 0.71, so contrastive alignment stays the method.
- **OCT-to-SLO retrieval** (`scripts/retrieval.py`, built and run 2026-11-27). For each test scan, the same-place cosine between its OCT features and every scan's SLO features, averaged over the places both have, gives a 106 × 106 table; the whole-scan cosine gives a second one. Reported both ways (OCT finds its SLO, SLO finds its OCT): how many scans rank their own partner first and in the top 5 (chance: 1 and 5), the median and mean rank (chance 53.5), and a one-sided p-value for the mean rank from 10,000 random pairings. It also prints the same-place cosine with the scan's own SLO at the place turned 180 degrees: if that is as high as at the right place, the link is to the scan as a whole rather than to each place. Numbers only, saved to `retrieval/retrieval_test.json` in each run folder. All three aligned runs, a few minutes in all (estimated):

      bash jobs/lab_run.sh retrieval scripts/retrieval.py --run /data/oct_data/oct-runs/w2z1_align /data/oct_data/oct-runs/w2z1_align_strong /data/oct_data/oct-runs/w2z1_align_jepa

  `w2z1_align` on the 106 test scans (2026-11-27, typed back; 384 places per scan):

  | Measure | Direction | Ranked first | In top 5 | Median rank | Mean rank | p |
  |---|---|---|---|---|---|---|
  | Same place | OCT finds its SLO | 94 | 100 | 1 | 2.4 | 0.0001 |
  | Same place | SLO finds its OCT | 101 | 104 | 1 | 1.7 | 0.0001 |
  | Whole scan | OCT finds its SLO | 6 | 28 | 16 | 24.1 | 0.0001 |
  | Whole scan | SLO finds its OCT | 7 | 22 | 21.5 | 26.1 | 0.0001 |

  Chance: 1 ranked first, 5 in the top 5, median rank 53.5. A p of 0.0001 is the smallest the 10,000 pairings can give. Same-place cosine: own SLO 0.542, own SLO at the place turned 180 degrees 0.053, another scan's SLO at the same place 0.125. Whole-scan cosine: own 0.135, others -0.058.
  - **Place by place, the OCT encoder identifies its own SLO** in 94 of 106 scans it never saw in training, and the SLO finds its OCT in 101. Matthias's multimodal criterion is met in this sense: features computed from the OCT alone carry what the SLO shows at each place.
  - **The link is to each place, not to the scan as a whole.** The scan's own SLO at the wrong place (0.053) scores below another scan's SLO at the right place (0.125). Anything global (brightness, eye side, the session's settings) would survive the 180-degree turn, so it does not explain the match. The likely shared content is the vessel pattern, which shows in the OCT as vessel shadows (inferred).
  - **Whole-scan matching stays weak** (6 of 106 first, mean rank 24 against 53.5), as in training and in the literature.
  - **Not comparable with published retrieval numbers** (OCTCube-M OCT-to-IR top-1 0.64, Sükei about 0.1): the same-place measure uses the scanner's record of where each B-scan lies on the SLO, which whole-image retrieval does not have, and the pool here is 106 scans. Every Spectralis scan comes with that record, so the measure is fair for our data.
  - Replicated on a second pretraining seed (below).

  `w2z1_align_strong` and the `w2z1_align_jepa` control on the same 106 test scans (2026-11-27, typed back). Ranked first / in top 5 / mean rank:

  | Run | Same place, OCT finds SLO | Same place, SLO finds OCT | Whole scan, OCT finds SLO | Whole scan, SLO finds OCT | Same-place cosine: own / own turned 180 degrees / other scans |
  |---|---|---|---|---|---|
  | `w2z1_align` (0.01) | 94 / 100 / 2.4 | 101 / 104 / 1.7 | 6 / 28 / 24.1 | 7 / 22 / 26.1 | 0.542 / 0.053 / 0.125 |
  | `w2z1_align_strong` (0.1) | 94 / 98 / 2.2 | 98 / 105 / 1.4 | 7 / 25 / 22.3 | 6 / 30 / 23.0 | 0.536 / 0.039 / 0.116 |
  | `w2z1_align_jepa` (collapsed) | 1 / 8 / 48.1 | 5 / 19 / 36.7 | 1 / 10 / 47.3 | 2 / 11 / 42.4 | 0.997 / 0.995 / 0.997 |

  - **Weight 0.1 gives the same place-by-place retrieval as 0.01** and slightly better whole-scan matching (whole-scan cosine 0.237 against 0.135), at 2.5 times the denoising cost. 0.01 stays the setting.
  - **The JEPA control is close to chance but not at it:** 1 to 5 of 106 ranked first, mean ranks 37 to 48 against 53.5 (p 0.0001 to 0.0002). Its cosines are 0.995 to 1.000 for every pair, so the ranking picks up the small variation left after collapse. That remainder may come from the epochs before collapse or from whole-scan factors such as brightness (inferred). The rotated-place control rules such factors out as the cause of the contrastive runs' 94 of 106.
  - **Checked: nothing in the evaluation favours a scan's own pair.** The SLO encoder and the U-Net use GroupNorm, which normalises each scan on its own, so scans in the same batch do not share statistics; the OCT and the SLO are only compared after both are embedded.

  Second pretraining seed (run plan step 15, 2026-11-27, typed back, log `seed1`, 0 failed steps). `w2z1_align_s1` trained 200 epochs from the start with `--seed 1 --split-seed 42`. `w2z1_sqrt24_s1` already had 200 epochs from run plan step 10, so the job loaded it (`resumed after epoch 200`) and did not retrain it; its `config.json` shows seed 1, split seed 42, 200 epochs and 24 slices kept (typed back 2026-11-27; the resume check compares the design and flags but not the seed). Both have `w2z1_sqrt24`'s split, and the random-init probe numbers are the seed-42 ones digit for digit, so the test set and subsets are the same.

  Eye probe, OCT features only, test AUROC mean (min to max) over the same five subsets:

  | Training scans with labels | `w2z1_align_s1` | `w2z1_sqrt24_s1` | Gap, seed 1 | Gap, seed 42 |
  |---|---|---|---|---|
  | 37 (10%) | 0.947 (0.920–0.967) | 0.774 (0.717–0.813) | 0.173 | 0.171 |
  | 93 (25%) | 0.962 (0.956–0.973) | 0.854 (0.825–0.876) | 0.108 | 0.108 |
  | 186 (50%) | 0.961 (0.952–0.967) | 0.886 (0.861–0.901) | 0.076 | 0.091 |
  | 372 (100%) | 0.966 (CI 0.930–0.991) | 0.890 (CI 0.815–0.949) | 0.076 | 0.064 |

  - **The eye-probe gain replicates.** Every `w2z1_align_s1` subset (lowest 0.920) is above every `w2z1_sqrt24_s1` subset at any label count (highest 0.901). On each of the 15 subsets both runs share, the aligned encoder is ahead by 0.06 to 0.23. The gap at each label count is within 0.015 of seed 42's.
  - **Seed-to-seed spread** (step 10's question): between seeds the plain model moves by 0.006 to 0.029 and the aligned one by 0.005 to 0.027, both lowest at 37 labels on seed 1. The gap between the two (0.06 to 0.17) is several times that.

  Retrieval on the 106 test scans, ranked first / in top 5 / mean rank (all p 0.0001, the floor):

  | Run | Same place, OCT finds SLO | Same place, SLO finds OCT | Whole scan, OCT finds SLO | Whole scan, SLO finds OCT | Same-place cosine: own / own turned 180 degrees / other scans | Whole-scan cosine: own / others |
  |---|---|---|---|---|---|---|
  | `w2z1_align` (seed 42) | 94 / 100 / 2.4 | 101 / 104 / 1.7 | 6 / 28 / 24.1 | 7 / 22 / 26.1 | 0.542 / 0.053 / 0.125 | 0.135 / -0.058 |
  | `w2z1_align_s1` | 89 / 95 / 3.2 | 100 / 102 / 2.7 | 6 / 28 / 24.6 | 5 / 21 / 25.2 | 0.503 / 0.040 / 0.111 | 0.174 / -0.029 |

  - **Retrieval replicates:** place by place, 89 of 106 OCTs rank their own SLO first (seed 42: 94) and 100 of 106 SLOs their own OCT (101). The scan's own SLO at the turned place again scores below another scan's SLO at the right place (0.040 against 0.111), so the link is again to each place.
  - **Seed 1 is a little less aligned place by place:** align loss 2.15 at epoch 200 (seed 42: 1.99), same-place cosine 0.503 (0.542), 89 against 94 ranked first, eye probe 0.947 against 0.974 at 37 labels. Whole-scan matching is level (6 first in both; whole-scan cosine 0.174 against 0.135). In both seeds the alignment was still rising at epoch 200, so the smaller numbers fit an alignment that got less far in the same 200 epochs rather than a different result (inferred).
  - **Same denoising cost:** val mse 0.02163 over epochs 191 to 200 (seed 42: 0.02165; `w2z1_sqrt24`: 0.0213).
  - The JEPA control and `w2z1_align_strong` are one seed each.

  Third pretraining seed (`SEED=2`, 2026-11-28, typed back, log `seed2`, 0 failed steps). Both runs trained 200 epochs from the start with `--seed 2 --split-seed 42` (`w2z1_sqrt24_s2` at 40 s per epoch and 9.38 GiB). Same split as `w2z1_sqrt24`, and the random-init probe numbers are again the seed-42 ones digit for digit.

  Eye probe, OCT features only, test AUROC mean (min to max), and the three seeds together (mean of the three seed means, lowest to highest seed mean):

  | Training scans with labels | `w2z1_align_s2` | `w2z1_sqrt24_s2` | Aligned, 3 seeds | Plain, 3 seeds | Gap at seeds 42 / 1 / 2 |
  |---|---|---|---|---|---|
  | 37 (10%) | 0.963 (0.942–0.977) | 0.788 (0.701–0.829) | 0.961 (0.947–0.974) | 0.788 (0.774–0.803) | 0.171 / 0.173 / 0.175 |
  | 93 (25%) | 0.973 (0.962–0.988) | 0.841 (0.807–0.889) | 0.971 (0.962–0.977) | 0.855 (0.841–0.869) | 0.108 / 0.108 / 0.132 |
  | 186 (50%) | 0.980 (0.966–0.990) | 0.872 (0.826–0.894) | 0.971 (0.961–0.980) | 0.879 (0.872–0.886) | 0.091 / 0.076 / 0.108 |
  | 372 (100%) | 0.979 (CI 0.953–0.998) | 0.889 (CI 0.818–0.945) | 0.969 (0.961–0.979) | 0.892 (0.889–0.897) | 0.064 / 0.076 / 0.090 |

  Retrieval, `w2z1_align_s2` on the 106 test scans: place by place, OCT finds its SLO 93 / 97 / 3.4 (ranked first / in top 5 / mean rank) and SLO finds its OCT 96 / 103 / 1.9; whole scan 7 / 20 / 24.7 and 4 / 16 / 24.8; all p 0.0001. Same-place cosine own 0.515, own at the turned place 0.025, other scans 0.125; whole-scan cosine own 0.204, others 0.003.

  - **Both results hold on all three seeds.** Every `w2z1_align_s2` subset (lowest 0.942) is again above every `w2z1_sqrt24_s2` subset (highest 0.895), and ahead on each of the 15 shared subsets by 0.08 to 0.26. The gap at 37 labels is 0.17 in every seed. Place by place, 89 to 94 of 106 OCTs rank their own SLO first and 96 to 101 SLOs their own OCT, and the turned-place control (0.025 to 0.053) stays below another scan's SLO at the right place (0.111 to 0.125) in every seed.
  - **Spread of the plain model across three seeds:** 0.774 to 0.803 at 37 labels, 0.889 to 0.897 at 372. The aligned model: 0.947 to 0.974 and 0.961 to 0.979.
  - **Denoising cost again about 1.5%:** val mse over epochs 191 to 200 is 0.02162 for `w2z1_align_s2` against 0.02132 for `w2z1_sqrt24_s2`.

  JEPA with SIGReg (run plan step 16, `w2z1_align_jepa_sigreg`, 2026-11-28, typed back, log `sigreg`, 0 failed steps; one seed, 42, as the collapsed `w2z1_align_jepa`):

  | Measure | `w2z1_align_jepa_sigreg` | `w2z1_align_jepa` (collapsed) | `w2z1_align` (contrastive, seed 42) |
  |---|---|---|---|
  | Same place, OCT finds SLO (first / top 5 / mean rank) | 17 / 41 / 22.5 | 1 / 8 / 48.1 | 94 / 100 / 2.4 |
  | Same place, SLO finds OCT | 75 / 96 / 4.2 | 5 / 19 / 36.7 | 101 / 104 / 1.7 |
  | Whole scan, OCT finds SLO / SLO finds OCT (first) | 0 / 4 | 1 / 2 | 6 / 7 |
  | Same-place cosine: own / own turned 180 degrees / other scans | 0.074 / -0.006 / 0.044 | 0.997 / 0.995 / 0.997 | 0.542 / 0.053 / 0.125 |
  | Whole-scan cosine: own / others | 1.000 / 1.000 | 1.000 / 1.000 | 0.135 / -0.058 |
  | Eye probe, OCT only, 37 / 93 / 186 / 372 labels | 0.707 / 0.757 / 0.785 / 0.836 | 0.839 / 0.875 / 0.878 / 0.887 | 0.974 / 0.977 / 0.971 / 0.961 |
  | Val mse, epochs 191 to 200 | 0.02158 | 0.02136 | 0.02165 |

  Eye probe ranges for the SIGReg run: 0.642–0.758, 0.691–0.815, 0.763–0.800; 372 labels CI 0.755–0.914.

  - **SIGReg stopped the full collapse of the place features.** SIGReg fell from 609 at epoch 1 to 7.0 over epochs 191 to 200, near the floor of about 5 measured on random data, and the same-place cosines no longer sit at 0.998. The whole-scan features, which SIGReg does not cover, collapsed as before (1.000 own and other).
  - **It learned a weak match at each place.** 75 of 106 SLOs rank their own OCT first, but only 17 of 106 OCTs rank their own SLO first; contrastive gets 89 to 101 both ways. The turned-place control (-0.006) is below another scan's SLO at the right place (0.044), so the match is again to each place, not to the scan as a whole. The one-sided result fits a few SLOs that score high against every OCT's prediction: when an SLO picks among OCTs, such an SLO is high for all of them and still ranks its own first, but when an OCT picks among SLOs, those SLOs come first for many OCTs (inferred).
  - **The OCT features got worse for the eye probe:** 0.71 from 37 labels, below the plain model (0.77 to 0.80 across three seeds) and the collapsed JEPA run (0.84). At 186 labels every SIGReg subset (highest 0.800) is below every plain subset of all three seeds (lowest 0.826). A likely reason (inferred): in the first epochs the SIGReg term dominated the loss (alignment term 31.9 x 0.01 = 0.32 against a denoising loss of 0.046 at epoch 1; the contrastive run's was 0.043), so it reshaped the OCT encoder towards spread-out features before the prediction task had any signal. One seed.
  - **What it says for Matthias's JEPA question:** at this data size, JEPA-style prediction is behind contrastive alignment on every measure, collapsed or not. Contrastive alignment stays the method. Variants that could still be tried (SIGReg on the whole-scan features with a queue of past scans, a smaller LAMBDA or a warm-up, LeJEPA without the EMA targets) are not worth GPU time before the data pull, in my view: LeJEPA was shown with large batches and datasets, not 4 scans per step and 372 scans (inferred).


  Public OCT foundation models (run plan step 17, 2026-11-29, typed back, log `baselines`, RTX 5090; 0 failed steps, 0 skipped). Every encoder tensor was found in each weights file (MIRAGE-Base 148, MIRAGE-Large 292, RETFound 292, OCTCube 294). Features for the 531 scans took 60 to 67 s per model. Same 372 / 53 / 106 split, same 24 B-scans and same five label subsets as our eye probe. Test AUROC on the eye task, mean (min to max) over the five subsets; with all 372 labels one run and its 95% CI. Our two columns are the means over three pretraining seeds, with the range of the seed means:

  | Labels | `w2z1_align` (3 seeds) | `w2z1_sqrt24` (3 seeds) | MIRAGE-Large | MIRAGE-Base | OCTCube | RETFound-OCT |
  |---|---|---|---|---|---|---|
  | 37 (10%) | 0.961 (0.947–0.974) | 0.788 (0.774–0.803) | 0.862 (0.847–0.872) | 0.753 (0.696–0.788) | 0.805 (0.749–0.884) | 0.753 (0.727–0.783) |
  | 93 (25%) | 0.971 (0.962–0.977) | 0.855 (0.841–0.869) | 0.968 (0.948–0.976) | 0.915 (0.889–0.938) | 0.938 (0.908–0.966) | 0.832 (0.781–0.859) |
  | 186 (50%) | 0.971 (0.961–0.980) | 0.879 (0.872–0.886) | 0.983 (0.974–0.990) | 0.982 (0.971–0.995) | 0.973 (0.966–0.979) | 0.922 (0.918–0.932) |
  | 372 (100%) | 0.969 (0.961–0.979) | 0.892 (0.889–0.897) | 0.994 (CI 0.977–1.000) | 0.998 (CI 0.994–1.000) | 0.980 (CI 0.937–1.000) | 0.971 (CI 0.942–0.991) |

  The 2D models' column is the mean over the 24 B-scans. The middle B-scan alone was lower for all three at every label count: MIRAGE-Large 0.780 / 0.877 / 0.930 / 0.971, MIRAGE-Base 0.719 / 0.873 / 0.937 / 0.981, RETFound 0.721 / 0.805 / 0.833 / 0.877. OCTCube sees the whole scan.

  - **With 37 labels the aligned model is ahead of all four.** Its lowest seed mean (0.947) is above the best subset of every public model (MIRAGE-Large 0.872, OCTCube 0.884). With 93 labels it is level with MIRAGE-Large (0.971 against 0.968) and ahead of the other three.
  - **From 186 labels on the public models catch up and pass it.** The aligned model stays at about 0.97 from 37 labels on, while MIRAGE-Base and -Large rise to 0.98 at 186 and 0.994 to 0.998 at 372. With 106 test scans and one run per model at 372 labels, these differences of 0.01 to 0.03 are within the CIs.
  - **The plain diffusion model is below every public model from 186 labels on.** With 93 labels only RETFound is lower (0.832 against 0.855), and with 37 labels it lies between RETFound / MIRAGE-Base (0.753) and OCTCube (0.805). Pretraining on 372 pilot scans does not match models pretrained on far more data, on this task.
  - **The SLO may explain part of the low-label lead (inferred).** The SLO shows which eye it is (an SLO probe with random init reaches 0.939), and the aligned OCT features were trained to match the SLO place by place, so the eye side may come along. MIRAGE, the strongest public model with few labels, was also pretrained on Spectralis OCT together with SLO. The eye task may therefore favour models that learned from the SLO, and the lead need not carry over to a diagnosis.
  - **What it says:** on the pilot's one usable label, contrastive alignment makes our small model competitive with public OCT foundation models when labels are few, and only then. A comparison that means something needs a diagnosis task from the data pull, with the same baselines. A cheap check before that: the same baselines on the sex task, which the SLO does not give away (our probes are at chance there, 0.49 to 0.53). The features are cached, so only the probes run.

  Sex task, same baselines (2026-11-29, typed back, log `baselines_male`, `BASELINE_ARGS="--task male"`; features reused from the cache, 0 failed steps). Men are 159 of 372 training, 21 of 53 validation and 43 of 106 test scans. Test AUROC, mean (min to max) over the five subsets; with all 372 labels one run and its 95% CI:

  | Labels | OCTCube | MIRAGE-Base | MIRAGE-Large | RETFound-OCT |
  |---|---|---|---|---|
  | 37 (10%) | 0.626 (0.576–0.735) | 0.559 (0.488–0.682) | 0.581 (0.523–0.692) | 0.510 (0.441–0.572) |
  | 93 (25%) | 0.688 (0.629–0.739) | 0.629 (0.578–0.712) | 0.589 (0.515–0.684) | 0.553 (0.494–0.628) |
  | 186 (50%) | 0.749 (0.722–0.770) | 0.659 (0.593–0.726) | 0.623 (0.583–0.640) | 0.589 (0.540–0.626) |
  | 372 (100%) | 0.810 (CI 0.714–0.890) | 0.695 (CI 0.591–0.804) | 0.662 (CI 0.545–0.781) | 0.629 (CI 0.516–0.734) |

  Mean over the 24 B-scans for the 2D models. The middle B-scan alone was about the same on sex (MIRAGE-Base 0.579 / 0.654 / 0.677 / 0.689, MIRAGE-Large 0.593 / 0.614 / 0.621 / 0.626, RETFound 0.539 / 0.591 / 0.590 / 0.638), unlike the eye task, where the mean was clearly better.

  Our sex probes so far are single runs with all 372 labels: `w2z1` 0.486 (CI 0.372–0.595), `w2z1_sqrt` 0.440 (0.327–0.550), `w1z1` 0.532, `w2z1_align` with SLO features 0.588 (0.478–0.694). `w2z1_sqrt24` and `w2z1_align` with OCT features only were run on 2026-11-29 (below).

  - **Sex can be read from frozen OCT features with 372 labels.** OCTCube reaches 0.810, and its CI (0.714 to 0.890) lies above chance and above the CIs of most of our probes. It rises with every step in labels, as the eye task did. Our earlier note that sex is at chance "as expected with 372 training scans" was wrong about the data size. Our features lack the signal that OCTCube's carry.
  - **The 3D model does best.** OCTCube, which sees the whole scan, is ahead of the three 2D models at every label count. Among the 2D models MIRAGE-Base is ahead of MIRAGE-Large here, the reverse of the eye task.
  - **This fits the SLO explanation for our eye lead (inferred).** On the eye task our aligned model led with few labels, and the SLO shows which eye it is. On sex, which the SLO does not give away, the public models are ahead of every probe of ours that has been run.
  - **Caveat on the absolute values:** each `anon_id` has one scan, and if a person's two eyes have different IDs they can fall on both sides of the split. A model whose features recognise a person could then score above its true sex accuracy. The comparison between models on the same split stands, but 0.81 may be high (inferred; see Open questions).
  - **Next:** the same label fractions on sex for `w2z1_sqrt24` and `w2z1_align` (OCT features), for a direct table against the baselines. `jobs/lab_label_fraction.sh` takes `TASKS=male`. Sex is a better placeholder than the eye for comparing OCT encoders until ages arrive, because the SLO does not give it away.

  Our models on sex at the same label fractions (2026-11-29, typed back, log `frac_male`, `TASKS=male`, OCT features only, 0 failed steps). Same subsets and test scans as the baselines; one pretraining seed per model. The random-init numbers are identical for both models, because both build the OCT encoder with the same seed (as noted for the aligned runs above). Test AUROC, mean (min to max) over the five subsets; with all 372 labels one run and its 95% CI. Baselines from the table above, means only:

  | Labels | `w2z1_align` | `w2z1_sqrt24` | Random init | OCTCube | MIRAGE-Base | MIRAGE-Large | RETFound-OCT |
  |---|---|---|---|---|---|---|---|
  | 37 (10%) | 0.581 (0.560–0.640) | 0.530 (0.463–0.642) | 0.574 (0.412–0.648) | 0.626 | 0.559 | 0.581 | 0.510 |
  | 93 (25%) | 0.573 (0.474–0.614) | 0.544 (0.469–0.619) | 0.577 (0.511–0.635) | 0.688 | 0.629 | 0.589 | 0.553 |
  | 186 (50%) | 0.598 (0.527–0.684) | 0.525 (0.445–0.594) | 0.549 (0.496–0.599) | 0.749 | 0.659 | 0.623 | 0.589 |
  | 372 (100%) | 0.626 (CI 0.513–0.731) | 0.492 (CI 0.381–0.609) | 0.541 (CI 0.424–0.651) | 0.810 | 0.695 | 0.662 | 0.629 |

  Earlier full-label runs on the same split: finetune `w2z1_sqrt24` 0.568 (random init 0.599), `w2z1_align` with SLO 0.605 (random init 0.560); probe `w2z1_align` with SLO features 0.588.

  - **The plain model carries no sex signal.** `w2z1_sqrt24` is below its random init at every label count (by 0.02 to 0.05 on average) and does not rise with labels.
  - **Alignment adds a little, from 186 labels on.** `w2z1_align` is above random init by 0.05 on average at 186 labels (4 of 5 subsets) and by 0.085 at 372, where its CI lies above 0.5. With 37 and 93 labels it is level with random init. With all labels it ties RETFound (0.626 against 0.629), is below MIRAGE-Base (0.695) and well below OCTCube (0.810; the two CIs overlap only from 0.714 to 0.731).
  - **With 37 labels only OCTCube is above random features.** Untrained OCT features reach 0.574 there, above MIRAGE-Base and RETFound, so the low-label sex results do not rank the encoders.
  - **The eye lead did not carry over (inferred).** On the eye task the aligned model led all four public models with 37 labels; on sex it is level with untrained features at 37 labels and with the weakest public model at 372. The eye lead most likely came from the eye side that the SLO alignment carries, and does not show better OCT features in general. The gap to OCTCube may come from pretraining data (372 pilot scans against far more for the public models), which the data pull can test.
  - **Statistics:** one pretraining seed and one run at 372 labels per model, 106 test scans. A paired test against OCTCube needs per-scan test scores; `scripts/downstream.py` and `scripts/baseline_probe.py` save only the AUROC and its CI.

Heads on the 106 test scans: AUROC with 95% CI.

| Encoder | Task | Probe, pretrained | Probe, random init | Finetune, pretrained | Finetune, random init |
|---|---|---|---|---|---|
| `w2z1` | right eye | 0.845 (0.758–0.915) | 0.541 (0.422–0.646) | 0.993 (0.978–1.000) | 0.988 (0.963–1.000) |
| `w2z1` | male | 0.486 (0.372–0.595) | 0.524 (0.409–0.651) | 0.591 (0.489–0.704) | 0.528 (0.418–0.651) |
| `w2z1` + SLO | right eye | 0.883 (0.818–0.941) | 0.530 (0.418–0.638) | 0.992 (0.981–0.999) | 0.993 (0.981–1.000) |
| `w2z1` + SLO | male | 0.503 (0.384–0.615) | 0.493 (0.378–0.602) | 0.566 (0.452–0.679) | 0.580 (0.474–0.686) |
| `w1z1` | right eye | 0.891 | 0.763 | 0.993 | 0.963 |
| `w1z1` | male | 0.532 | 0.506 | 0.548 | 0.543 |
| `w2z1_band` | right eye | 0.748 | 0.518 | 0.961 | 0.970 |
| `w2z1_band` | male | 0.546 | 0.433 | 0.474 | 0.481 |
| `w2z1_sqrt` | right eye | 0.821 (0.728–0.900) | 0.404 (0.299–0.516) | 0.988 (0.959–1.000) | 0.980 (0.946–0.999) |
| `w2z1_sqrt` | male | 0.440 (0.327–0.550) | 0.455 (0.339–0.577) | 0.581 (0.476–0.689) | 0.602 (0.490–0.712) |
| `w1z1_sqrt` | right eye | 0.841 (0.754–0.910) | 0.610 (0.506–0.713) | 0.988 (0.968–1.000) | 0.983 (0.962–0.996) |
| `w1z1_sqrt` | male | 0.525 (0.409–0.632) | 0.559 (0.435–0.669) | 0.555 (0.450–0.668) | 0.593 (0.482–0.696) |
| `w2z1_adapter` | right eye | 0.948 (0.907–0.982) | 0.410 (0.308–0.519) | pending | pending |
| `w2z1_adapter` | male | 0.533 (0.422–0.646) | 0.542 (0.430–0.664) | 0.578 (0.462–0.684) | 0.581 (0.474–0.686) |
| `w2z1_xattn`, SLO features | right eye | 0.983 (0.955–0.998) | 0.946 (0.901–0.981) | 0.999 (0.997–1.000) | 0.995 (0.983–1.000) |
| `w2z1_xattn`, SLO features | male | 0.517 (0.405–0.635) | 0.593 (0.469–0.702) | 0.593 (0.484–0.701) | 0.560 (0.456–0.666) |
| `w2z1_joint` | right eye | 0.866 (0.784–0.928) | 0.679 (0.565–0.777) | 0.984 (0.954–1.000) | 0.955 (0.920–0.985) |
| `w2z1_joint` | male | 0.436 (0.332–0.540) | 0.539 (0.419–0.643) | 0.541 (0.434–0.649) | 0.610 (0.504–0.720) |
| `w2z1_joint_step` | right eye | 0.898 (0.829–0.949) | 0.649 (0.532–0.752) | 0.994 (0.983–1.000) | 0.981 (0.950–0.999) |
| `w2z1_joint_step` | male | 0.573 (0.465–0.682) | 0.492 (0.385–0.606) | 0.585 (0.476–0.691) | 0.540 (0.431–0.649) |
| `w2z1_align`, SLO features | right eye | 0.985 (0.952–1.000) | 0.939 (0.892–0.978) | 0.996 (0.989–1.000) | 1.000 (0.998–1.000) |
| `w2z1_align`, SLO features | male | 0.588 (0.478–0.694) | 0.512 (0.394–0.620) | 0.605 (0.492–0.721) | 0.560 (0.453–0.667) |
| `w2z1_align_strong`, SLO features | right eye | 0.991 (0.976–1.000) | 0.939 (0.892–0.978) | 0.993 (0.980–1.000) | 0.999 (0.996–1.000) |
| `w2z1_align_strong`, SLO features | male | 0.617 (0.502–0.719) | 0.512 (0.394–0.620) | 0.605 (0.501–0.709) | 0.546 (0.436–0.658) |
| `w2z1_align_jepa`, SLO features | right eye | 0.997 (0.988–1.000) | 0.939 (0.892–0.978) | 0.999 (0.995–1.000) | 0.999 (0.994–1.000) |
| `w2z1_align_jepa`, SLO features | male | 0.554 (0.442–0.666) | 0.512 (0.394–0.620) | 0.569 (0.463–0.675) | 0.531 (0.419–0.647) |

The `w1z1` and `w2z1_band` rows come from the summary table, which has no CIs; they are in each `results.json`. The random-init controls of `w2z1_band`, `w2z1_sqrt` and `w1z1_sqrt` see band-scaled input, so their random-init numbers are not comparable with the other rows.

`w2z1_sqrt` eye finetune curves (2026-11-12, one seed): from pretrained weights, validation AUROC 0.94 at epoch 3 and 0.996 at epoch 5; from random init, 0.61 at epoch 5, 0.95 at epoch 9 and 0.98 at epoch 11. Pretraining speeds up finetuning here as it does for `w2z1`.

`w1z1_sqrt` eye finetune curves (2026-11-18, one seed): from pretrained weights, validation AUROC stays between 0.45 and 0.61 for 8 epochs, then 0.81 at epoch 9, 0.94 at epoch 10 and 0.99 at epoch 11; from random init, 0.92 at epoch 12, 0.96 at epoch 15 and 0.99 at epoch 16. Pretraining is about 5 epochs ahead, but starts later than for `w2z1_sqrt`. The curve for plain `w1z1` was not recorded.

Sampling (denoising on 20 validation scans; 4 generated scans):
- **Denoising ratio, `w2z1`:** 0.256, 0.291, 0.365, 0.615 and 0.980 at noise steps 50, 200, 500, 800 and 950.
- **SLO model:** within 0.02 of these with any SLO. Own SLO beats another scan's only at step 800 (0.627 vs 0.631) and step 950 (0.982 vs 0.987).
- **Smoothness:** generated scans are much smoother than real ones. Mean change between neighbouring pixels within a B-scan is 0.003 against 0.084 real; between slices it is about 0.03 against 0.12.
- **Background:** real scans are 35% black background; generated scans 26% (`w2z1`) and 16% (SLO model).

What this shows:
- **Pretraining learned features a head can use.** Frozen pretrained features predict the eye (AUROC 0.85 to 0.88), where frozen random features do not (0.53 to 0.54). Finetuning learns the eye just as well from scratch, so that task cannot separate pretrained from random. Sex is at chance everywhere, as expected with 372 training scans. (Not borne out: on 2026-11-29 frozen OCTCube features reached 0.81 on sex with these 372 scans, see the step 17 results.)
- **The SLO model makes little use of the SLO.**
  - Own SLO is about 1% better than another scan's at epoch 200, and the model is no better than `w2z1` without an SLO.
  - A wrong SLO is slightly worse than none from epoch 100 on, so the SLO is not ignored entirely.
  - The SLO model's eye probe may draw partly on the SLO itself, which shows the optic disc.
  - In the random-init control the SLO has no effect at all, because MONAI starts the cross-attention output at zero.
- **Finetuning curves** (from the full evaluation log, one seed):
  - **Faster with pretraining.** For the eye, `w2z1` finetuning from pretrained weights reaches validation AUROC 0.94 at epoch 5 and 0.99 at epoch 6. From random init it is 0.75 and 0.81 at those epochs, and 0.97 only at epoch 9. Both end at about 0.99.
  - **The SLO shows the eye directly.** The SLO model learns the eye within 1 to 2 epochs even from random init (0.98 at epoch 2). For SLO models, the eye task does not test the OCT features.
  - **The SLO model memorises sex.** Its training loss for sex falls to 0.09 (pretrained) and 0.46 (random init), against about 0.68 for `w2z1`, while validation stays near chance. The SLO seems to act as an easy per-person fingerprint.
  - **Epoch choice by validation AUROC is noise for tasks near chance.** For sex, validation AUROC jumps between 0.39 and 0.71 from epoch to epoch on 53 scans.
- **Generated scans lack fine texture,** as in the first baseline. The band table (4 generated scans per run, 2026-11-10) shows where:

  | Detail axes | Real size (`w2z1`) | Generated / real: `w2z1` | SLO model | `w1z1` | `w2z1_band` | `w2z1_sqrt` | `w1z1_sqrt` | `w2z1_adapter` |
  |---|---|---|---|---|---|---|---|---|
  | 0 (coarse image) | 0.863 | 1.013 | 1.028 | 1.016 | 0.749 | 0.955 | 1.027 | 1.080 |
  | 1 | 0.048 | 0.799 | 0.840 | 0.770 | 1.191 | 1.366 | 1.138 | 1.332 |
  | 2 | 0.019 | 0.204 | 0.189 | 0.136 | 2.268 | 1.979 | 0.930 | 0.751 |
  | 3 | 0.014 | 0.046 | 0.042 | 0.044 | 2.515 | 1.942 | 0.770 | 0.537 |
  | 4 | 0.011 | 0.018 | 0.014 | none | 2.567 | 1.723 | none | 0.482 |
  | 5 | 0.010 | 0.013 | 0.011 | none | 2.239 | 1.253 | none | 0.440 |

  Coarse content and one-axis detail are reproduced; bands with three or more detail axes, mostly speckle and fine texture, come out at 1 to 5% of their real size. The real fine bands (0.010 to 0.019; 0.017 to 0.027 in `w1z1`) are about the size of the noise added at the last step (0.010) and well below that at step 10 (0.047). This fits the idea that the scaling in `wavelet.forward` hides fine detail under the noise for all but the last few steps and leaves it almost no weight in the loss.
- **Label fractions** (eye probe, 2026-11-10). Heads trained on part of the training scans, five random subsets per fraction; validation and test stay whole. Test AUROC, mean (min to max):

  | Training scans with labels | `w2z1` pretrained | `w2z1` random init | `w1z1` pretrained | `w1z1` random init |
  |---|---|---|---|---|
  | 37 (10%) | 0.760 (0.701–0.807) | 0.547 (0.434–0.662) | 0.801 (0.740–0.830) | 0.567 (0.508–0.652) |
  | 93 (25%) | 0.808 (0.785–0.831) | 0.545 (0.481–0.646) | 0.849 (0.794–0.878) | 0.627 (0.545–0.679) |
  | 186 (50%) | 0.840 (0.798–0.870) | 0.556 (0.513–0.619) | 0.868 (0.810–0.901) | 0.707 (0.676–0.735) |
  | 372 (100%) | 0.845 | 0.541 | 0.891 | 0.763 |

  - **Pretraining is what makes the probe work.** On pretrained features, a linear head learns the eye from 37 scans (0.76 to 0.80). On `w2z1`'s frozen random features it fails even with all 372 (0.54).
  - **`w1z1` scores higher at every fraction,** by 0.03 to 0.05.
  - **Part of that is the design itself.** `w1z1`'s random features improve with more labels (0.57 to 0.76), because its finer grid keeps more spatial detail even untrained. So pretraining adds 0.13 to 0.23 for `w1z1` and 0.21 to 0.30 for `w2z1`.
  - **These are small differences.** There is one easy task and one test set of 106 scans, and the gaps are smaller than a single CI.
  - **`w1z1` costs more:** 20 GB and about 125 s per epoch, against 9.3 GB and 44 s for `w2z1`.

  Training from scratch with all labels still does better than any probe (finetune from random init, 0.988).
- **Finetuning at label fractions** (`w2z1`, eye, subsets 0 to 2, finished 2026-11-11). Training steps are matched across fractions. Test AUROC, mean (min to max); the probe column is the mean over subsets 0 to 4 from the table above:

  | Training scans with labels | Probe, pretrained | Finetune, pretrained | Finetune, random init |
  |---|---|---|---|
  | 37 (10%) | 0.760 | 0.716 (0.627–0.789) | 0.798 (0.616–0.928) |
  | 93 (25%) | 0.808 | 0.844 (0.814–0.902) | 0.922 (0.918–0.926) |
  | 186 (50%) | 0.840 | 0.971 (0.957–0.985) | 0.969 (0.947–0.984) |
  | 372 (100%) | 0.845 | 0.993 | 0.988 |

  - **From 186 labelled scans up, the start does not matter.** Both reach 0.97 to 0.99.
  - **Below that, random init scores higher on test.**
    - At 25% the test ranges still do not overlap (0.918–0.926 against 0.814–0.902), but each run's 95% CI is wide (subset 2 pretrained: 0.902, CI 0.836 to 0.956).
    - Validation agrees on average (0.942 against 0.879) but not subset by subset. On subset 0, the pretrained run scored higher on validation (best 0.912 against 0.894) but lower on test (about 0.815 against about 0.92).
    - At 10% the test means are 0.80 against 0.72, but the ranges overlap widely.
  - **Finetuning the pretrained encoder on few labels gains little over its frozen probe** (0.72 against 0.76 at 10%, 0.84 against 0.81 at 25%).
  - **Training curves, 25%.**
    - Subset 0: the pretrained run learns the eye sooner, validation 0.88 at epoch 12 against 0.53 from random init. Subset 2, pretrained: slower, 0.63 at epoch 12 and 0.84 at epoch 16.
    - Both subset 0 runs fit the 93 training scans completely by epoch 32 (training loss 0.001), and validation then stays flat (0.91 and 0.89). Subset 2 pretrained does the same by epoch 28.
    - So the idea that pretrained features let the head memorise before the encoder learns does not fit. Random init memorises just as completely, only later.
  - **What this says.** On the eye task, pretraining clearly helps the frozen probe and speeds up finetuning. With 53 validation and 106 test scans, which start gives the better final finetune at small fractions cannot be told: the two sets rank them differently. The eye is a coarse cue that a network learns from scratch. A diagnosis task is the real test.
  - **One run failed the first time:** 25% pretrained, subset 2, stopped with a `RuntimeError` while `eval_w1z1` shared the GPU. The script prints only the error type. Rerun alone on 2026-11-11, it finished: test 0.902, validation 0.927, best epoch 64 of 80. A GPU out-of-memory error would have printed `OutOfMemoryError`. `RuntimeError` is what the loader raises when a scan fails to read, or when a loader worker dies, so a read hiccup on the mount is the more likely cause (not confirmed). Running finetunes one at a time on the 5090 is still safer.
- **Band scaling** (`w2z1_band`, evaluated 2026-11-11; generated images not yet viewed). The run is the same as `w2z1` apart from `--band-scale`, and the band table uses the same 4 validation scans (the real column matches the earlier one).
  - **Texture is back, but overshoots.** Bands with 2 to 5 detail axes come out at 2.2 to 2.6 times their real size (`w2z1`: 0.01 to 0.20). Within-slice change is 0.142 against 0.084 real (`w2z1`: 0.003); slice-to-slice 0.192 against 0.123. Part of the excess comes from the comparison scans: those 4 are smoother than the training average. Against the band sizes measured on the 372 training scans, the generated fine bands are 1.0 to 1.5 times as large.
  - **The coarse image got worse.** Generated / real for the zero-axes band is 0.749 (`w2z1`: 1.013). Generated scans are too bright: mean -0.267 against -0.665 real, median -0.355 against -0.908, black share 0.081 against 0.346. Added fine detail alone cannot lift the median that far, so the coarse image itself is off (inferred). This is the risk noted under Open items: the coarse band went from about 95% of the loss to 1 of 32 equal bands.
  - **The eye probe got worse at every label count.** Test AUROC, mean over subsets:

    | Training scans with labels | `w2z1` pretrained | `w2z1` random init | `w2z1_band` pretrained | `w2z1_band` random init |
    |---|---|---|---|---|
    | 37 (10%) | 0.760 | 0.547 | 0.542 (0.454–0.616) | 0.504 (0.390–0.606) |
    | 93 (25%) | 0.808 | 0.545 | 0.556 (0.514–0.612) | 0.483 (0.379–0.567) |
    | 186 (50%) | 0.840 | 0.556 | 0.630 (0.598–0.657) | 0.482 (0.439–0.545) |
    | 372 (100%) | 0.845 | 0.541 | 0.748 | 0.518 |

    What pretraining adds over random init falls from 0.21–0.30 to 0.04–0.23, and the loss is largest with few labels. The eye signal is still in the features (0.75 with all labels), but a linear head needs many more scans to find it.
  - **Finetuning and sex are not informative here.** Eye finetune: 0.961 pretrained and 0.970 random init, one seed each. Sex is at chance everywhere (0.43 to 0.55).
  - **The denoising ratio of 1.05 at step 950 is expected,** not a fault: the "average scan" is the mean of the same 20 scans, which gives it a head start of 1/(1 − 1/20) = 1.053 over a model that has learned the average of all scans.
  - **What this says.** Full-strength band scaling trades the coarse anatomy for speckle. The eye is a coarse cue, so this task favours `w2z1`; whether texture helps a diagnosis task is still open. `w2z1` stays the main model for now.
- **Milder band scaling** (`w2z1_sqrt`, `--band-scale 0.5`, evaluated 2026-11-12; generated images not yet viewed). Same 4 validation scans in the band table as the other runs.
  - **Coarse image kept, texture back at about the right size.** Generated / real is 0.955 for the coarse band and 1.25 to 1.98 for 1 to 5 detail axes. Against the band sizes measured on the 372 training scans, which are larger than those of the 4 comparison scans, the fine bands come out at 0.73 to 1.27 times.
  - **Intensity:**

    | | Real | `w2z1` | `w2z1_band` | `w2z1_sqrt` |
    |---|---|---|---|---|
    | Mean | -0.665 | | -0.267 | -0.579 |
    | Median | -0.908 | | -0.355 | -0.827 |
    | 99th percentile | 1.000 | | 1.000 | 0.886 |
    | Black share | 0.346 | 0.258 | 0.081 | 0.176 |
    | Within-slice change | 0.084 | 0.003 | 0.142 | 0.110 |
    | Slice-to-slice change | 0.123 | about 0.03 | 0.192 | 0.172 |

    Brightness is close to real. The lower black share is expected once there is texture: real background is clipped to exactly -1, and any fine detail on top of it lifts about half of those pixels above the -0.99 cut-off (inferred). The brightest parts are a little dimmer than real. Generated scans change somewhat more between neighbouring pixels and slices than these 4 scans, which are smoother than the average training scan.
  - **The denoising ratio of 1.04 at step 950** is the same head start for the in-sample average as for `w2z1_band`; its other ratios are in this run's own units and are not compared.
  - Eye probe at label fractions, pretrained, test AUROC mean (min to max) over five subsets:

  | Training scans with labels | `w2z1` | `w2z1_band` | `w2z1_sqrt` |
  |---|---|---|---|
  | 37 (10%) | 0.760 (0.701–0.807) | 0.542 (0.454–0.616) | 0.745 (0.665–0.843) |
  | 93 (25%) | 0.808 (0.785–0.831) | 0.556 (0.514–0.612) | 0.805 (0.773–0.824) |
  | 186 (50%) | 0.840 (0.798–0.870) | 0.630 (0.598–0.657) | 0.816 (0.804–0.843) |
  | 372 (100%) | 0.845 | 0.748 | 0.821 |

  - The milder scaling keeps the frozen features about as useful as `w2z1`'s: level with it at 37 and 93 labels, about 0.02 lower from 186 up, inside the spread over subsets.
  - Its random-init probe is at chance (0.40 to 0.50) and sees band-scaled input, so it is not compared across runs.
  - **What this says.** Square-root scaling keeps the coarse image and the probe of `w2z1` and brings fine detail to about its real size. It is the main candidate for the `w2z1` design, pending a look at the images on the VM (layer order and shape, background). The default of `--band-scale` stays off until the lab agrees.
- The evaluation ran beside `w1z1` without trouble; the GPU showed 24.6 GB in use before it started. With the SLO, the encoder has 10,287,288 parameters.
- **Milder band scaling on `w1z1`** (`w1z1_sqrt`, `--band-scale 0.5`, typed back 2026-11-18; generated images not yet viewed). Same 4 validation scans in the band table as the other runs.
  - **Texture is back, the finest detail still short.** Generated / real is 1.027 for the coarse band and 1.138, 0.930 and 0.770 for 1, 2 and 3 detail axes (`w1z1`: 0.770, 0.136 and 0.044). Against the band sizes measured on the 372 training scans, the 1 to 3 axis bands come out at 0.86, 0.56 and 0.43 times (`w2z1_sqrt`: 0.73 to 1.27).
  - **Intensity:**

    | | Real | `w1z1` | `w1z1_sqrt` |
    |---|---|---|---|
    | Mean | -0.665 | -0.678 | -0.681 |
    | Median | -0.908 | -0.953 | -0.983 |
    | 99th percentile | 1.000 | 0.840 | 0.906 |
    | Black share | 0.346 | 0.164 | 0.461 |
    | Within-slice change | 0.084 | 0.006 | 0.052 |
    | Slice-to-slice change | 0.123 | 0.046 | 0.097 |

    Mean brightness is close to real. Black share moves the other way from `w2z1_sqrt` (0.176): these 4 generated scans have more pure background than real ones, and a darker median. Whether that is a thinner or shifted retina, or chance in 4 scans, needs the images (not known).
  - **Denoising ratio:** 0.201, 0.554, 0.764, 0.858 and 0.947 at steps 50, 200, 500, 800 and 950, in this run's own units; not compared.
  - Eye probe at label fractions, test AUROC mean (min to max) over five subsets. A subset is the same patients in every run (same split and seeds in `label_subset`):

  | Training scans with labels | `w1z1` pretrained | `w1z1_sqrt` pretrained | `w1z1_sqrt` random init | `w2z1_sqrt` pretrained |
  |---|---|---|---|---|
  | 37 (10%) | 0.801 (0.740–0.830) | 0.660 (0.631–0.717) | 0.502 (0.423–0.571) | 0.745 (0.665–0.843) |
  | 93 (25%) | 0.849 (0.794–0.878) | 0.754 (0.745–0.770) | 0.587 (0.523–0.655) | 0.805 (0.773–0.824) |
  | 186 (50%) | 0.868 (0.810–0.901) | 0.805 (0.781–0.828) | 0.591 (0.567–0.611) | 0.816 (0.804–0.843) |
  | 372 (100%) | 0.891 | 0.841 | 0.610 | 0.821 |

  - **The frozen features got worse for the eye.** `w1z1_sqrt` is below `w1z1` at every label count, by 0.05 (all labels) to 0.14 (37 labels). At 37 labels it is lower on each of the 5 subsets, by 0.10 to 0.19, and the ranges do not overlap at 37 or 93 labels. On `w2z1` the same scaling cost 0.00 to 0.02.
  - **Against `w2z1_sqrt`,** it is lower with 37 and 93 labels (0.66 and 0.75 against 0.75 and 0.81) and level from 186 up.
  - Its random-init probe (0.50 to 0.61) sees band-scaled input, so it is not compared across runs. Pretraining adds 0.16 to 0.23 over it.
  - **Finetuning and sex:** eye finetune 0.988 pretrained and 0.983 random init, one seed each. Sex is at chance everywhere (0.52 to 0.59).
  - **One pretraining run per design.** The fixed subsets rule out which patients carry labels as the cause, but how far a second pretraining seed would move these numbers is not measured.
  - **What this says.** On `w1z1`, square-root scaling brings texture back (within-slice change 0.006 to 0.052) but costs the eye probe most where labels are few, and the finest bands stay short of the training-scan sizes. `w2z1_sqrt` keeps its probe, has fine detail at least as close to real, and costs 9.3 GB and 44 s per epoch against 20 GB and 125 s. It stays the main candidate; `w1z1_sqrt` does not earn its cost on this evidence. The eye is a coarse cue, so a diagnosis task could still rank them differently.
- **Scan report** (`w2z1_sqrt`, 2026-11-18; plots viewed on the VM 2026-11-19: PSNR histograms have a left tail at every step; SSIM is symmetric at step 50, right-tailed at 200, wider and lower at 500; in `worst_003.png` the original middle B-scan, and so the reconstruction, is dark in its top third, while the other three worst views look normal). All 159 validation and test scans read, 321 s. The counts per `male` and `righteye` value match the heads' logs. Median (25th to 75th percentile):

  | Noise step | PSNR, dB | Noisy input PSNR, dB | SSIM |
  |---|---|---|---|
  | 50 | 24.71 (22.51–26.11) | 20.30 (20.13–20.44) | 0.653 (0.633–0.674) |
  | 200 | 21.83 (19.54–23.42) | 9.99 (9.98–10.00) | 0.402 (0.348–0.491) |
  | 500 | 20.18 (18.08–21.50) | 5.88 (5.75–6.04) | 0.331 (0.238–0.443) |

  - **The model removes most of the added noise:** 4.4, 11.8 and 14.3 dB above the noisy input. 21.8 dB is a root mean square pixel error of about 0.16 on the -1 to 1 scale.
  - **SSIM falls faster than PSNR.** A one-step restoration is the model's average guess, so it is smooth: speckle hidden under the noise cannot be guessed back, and SSIM penalises missing texture more than PSNR does (inferred).
  - **No difference by eye** (p 0.33 to 0.87).
  - **`male` 0 scans restore slightly better than `male` 1:** PSNR 0.4 to 0.9 dB higher (p 0.07 to 0.16), SSIM p 0.026 and 0.032 at steps 200 and 500. None of the 12 comparisons passes a Bonferroni threshold (0.05 / 12 = 0.004), and the pilot has no age or quality score to check for confounding.
  - **Lowest PSNR at step 200:** 14.7 to 15.7 dB, about 6 dB below the median, in `worst_*.png`.
  - These PSNR values belong to this test (one step, this run's noise units). They cannot be compared with PSNR values in papers.

## Full pull from Peter (plan from 2026-11-09)

1. **Disease lists (Hayagreev).** For each condition in the grant, the DataDirect MRNs with that diagnosis and an OCT billing code, capped near 1,000 per condition.
2. **All-OCT list (Hayagreev).** Every MRN with an OCT billing code.
3. **Pretraining list.** The all-OCT list minus every disease-list MRN, by set arithmetic. Disease patients never enter pretraining.
4. **Controls.** Try DataDirect exclusion (NOT) queries, or the same set arithmetic. If the remaining list is long, also exclude ICD codes that affect the eye, such as vascular and ocular conditions.
5. **Peter** receives only MRN lists. He doesn't need to know the diseases.
6. **Pseudo-IDs.** How MRNs become IDs that stay the same across visits will be agreed with Peter in a short call. Matthias is away the week of 2026-11-09, so the call is likely the following Wednesday.

Status from the lab Slack (typed back 2026-11-28; message from about 2026-11-19, aggregates only). The MRN lists are curated per condition from the DataDirect exports, which include diagnoses and scan dates. Patients per condition: Alzheimer's 1,155; diabetes (type I and II) 23,263; stroke 7,237 (written 7.237); CKD 4,249; COPD 7,266; DR 11,683; DME 1,489; glaucoma 8,850; cataract 40,554; AMD 3,721 (the message says 9 diseases but lists 10 conditions). Two options were raised: sample 1,489 patients per condition (the smallest count) without regard to comorbidity and send the merged MRN list to Peter now, or first build Lubomir's master table, one row per pseudo-ID with scans and diagnoses in date order, and draw the lists from it. Matthias: postpone both until after the MIDL deadline; Peter needs only MRNs and is not waiting, and the MRNs can wait until the next meeting with him. Points for that meeting, from the plan above: the pretraining list (all OCT minus every disease patient) is separate from the disease lists; overlap between conditions (diabetes and cataract are common) means per-condition samples share patients; and scan dates relative to diagnosis dates decide which scans can serve a prediction task, which the master table would give.

Update from Hayagreev (lab Slack, pasted 2026-11-30). The per-condition MRN lists are downloaded. Each export has the MRNs with demographic fields, every OCT scan per patient with its date, and every diagnosis per patient with its date. Planned steps before anything goes to Peter: (a) collect all diagnoses per patient, (b) drop patients diagnosed with any other condition of the inclusion set, leaving N_i patients for condition i, (c) draw 1,500 at random from N_i, (d) send the union of the lists to Peter. Matthias still has to confirm random sampling per condition. Peter asked that patients under the category "long term use of plaquenil" supply the normal and pretraining scans, since most of them have normal OCTs; this replaces "all OCT minus disease patients" in step 3 above. Hayagreev thinks Lubomir's single master table would be too large to manage by hand. Work waits on the MIDL deadline; Hayagreev offered to move the exports to `umms-wilms2` and share the spreadsheet password with the user.

Points to settle before (b) and (c) (inferred, not checked against the exports):
- DR and DME patients nearly all carry a diabetes diagnosis, and cataract is common at older ages, so (b) as written could remove most DR, DME, AMD and Alzheimer's patients. A table of N_i after exclusion and of the pairwise overlap counts would show this before the rule is fixed.
- Where N_i is below 1,500 (Alzheimer's starts at 1,155, DME at 1,489), take all. Fix and record the random seed.
- Plaquenil patients with any condition of the inclusion set should leave the normal pool.
- Two long tables built by script (patient and diagnosis with date; patient and scan with date, keyed by the pseudo-ID) give Lubomir's overview without a hand-kept sheet, and (a) to (d) become filters on them.
- Up to 15,000 disease patients plus the plaquenil pool, each with several visits, is likely more than the 5,000 to 10,000 scans planned for the first retraining; ask Peter what he can pull.

Raw exports (Hayagreev, lab Slack 2026-12-01): `umms-wilms2/OCT_AI_data/rawExports`, all `.xlsx`, password-protected. Scans run from 2014-01-01, the range in which PACS is known to hold Heidelberg OCTs; diagnoses go back to 2000. A missing diagnosis date means the diagnosis was made outside Michigan Medicine, and the last column, `recordAdded`, is the fallback date. Agreed with Hayagreev: count the overlaps between the original sets first, and exclude comorbid patients only if each condition keeps at least the minimum; otherwise more data must be pulled. Hayagreev can help after 2026-12-07.

Step A, counts from the exports (2026-12-01). `scripts/export_counts.py` reads the workbooks in place on the SMB mount (they hold MRNs and demographics, so they are not copied to `/data`), decrypts them in memory, and prints only file, sheet and column names, row and patient counts, year ranges and the overlap tables; `--out` gets the same counts as CSV and no identifiers. Groups are the top-level folders, or the file names when the workbooks sit directly in `rawExports`; a group whose name matches `--normal` (default `plaquenil|hydroxychloroquine`) is the normal pool. Run it in the terminal, not with `lab_run.sh`, because it asks for the Excel password:

        cd ~/oct-wd
        git pull
        source ~/oct-env/bin/activate
        pip install openpyxl msoffcrypto-tool
        python -u scripts/export_counts.py \
          --root /mnt/umms-wilms2/OCT_AI_data/rawExports \
          | tee ~/oct-logs/export_counts.log

    What to read: per group, patients and "only this group" against the 1,500 target; the overlap table; the table of patients whose only other group is one specific group (for example DR with diabetes only); the plaquenil pool outside every diagnosis group. The column names and year ranges per sheet set up step B (scans per patient from 2014, diagnosis dates with the `recordAdded` fallback).

Step B, cohorts from the exports (2026-12-01). The step A log (typed back 2026-12-01, first three files shown) gives the layout: one workbook per condition, `<condition>_rawExport.xlsx`, 11 in all: AD, AMD, DR, cataract, ckd, copd, diabetes, glaucoma, ischemic_stroke, myopia and plaquenilUse_normal. The condition listed as DME in the 2026-11-28 Slack counts is myopia (1,489 patients). Each has the sheets `Query Specifications`, `DiagnosisPSL` (PatientID, EncounterID, ProblemObservationDate, ProblemNotedDate, ProblemStoppedDate, DiagnosisICDCodeMapped), `ProceduresComplete` (PatientID, EncounterID, Date, a single procedure code), `PatientInfo` (PatientID, MRN, DOB) and `DemographicInfo` (PatientID, GenderCode, race, death dates, SexAssignedAtBirth). Findings from those counts:
- Only `PatientInfo` holds the MRN, so step A's group sets came from it alone. Its per-group patient counts and list overlaps are still valid.
- `DiagnosisPSL` is the whole problem list (7,462 distinct codes in the AD export), so comorbidity has to come from ICD codes, not only from the export lists.
- The AD and AMD exports have no `recordAdded` column. ProblemNotedDate is empty on 11% of AD and 5% of AMD problem rows.
- AD has 1,158 patients in all, below 1,500 before any exclusion.
- AMD has 3,721 patients but only 2,467 with a procedure row; in AD all 1,158 have one. To ask Hayagreev.
- Procedure dates start in 2011 (AD 663 rows and AMD 569 rows before 2014).
- DR, cataract, ckd, copd, diabetes and ischemic_stroke split DiagnosisPSL over two to four sheets ("part 2" and on).

Patients per export (first `export_cohorts.py` run, 2026-12-01), and how many appear in no other condition's export list (no codes used yet, so code-based comorbidity can only lower these): AD 1,158 / 98; AMD 3,721 / 591; DR 11,683 / 457; cataract 40,554 / 15,857; ckd 4,255 / 320; copd 7,272 / 873; diabetes 23,269 / 3,430; glaucoma 8,850 / 1,193; ischemic_stroke 7,243 / 967; myopia 1,489 / 427; plaquenil 5,794 / 2,731 in no condition list. 58,330 distinct patients in all. Under the strict rule (b) only cataract and diabetes keep 1,500. That run predates the PatientID link below, so it read no scans, diagnoses or sex.

`scripts/export_cohorts.py` links each sheet's PatientID to the MRN through `PatientInfo` of the same workbook, finds the columns by name (it prints the ones it used; `--col ROLE=COLUMN`, `--col FILE:ROLE=COLUMN` and `--ignore COLUMN` correct them) and maps ICD codes to conditions with the `DX_MAP` table at the top of the script (`--dx-map FILE` replaces it with a JSON file, `--no-dx-map` turns it off). Since 2026-12-01 the map follows each export's query codes (see the query definitions below), widened only where a query left out codes of the same condition: DR also takes type 1 and the macular-edema codes, diabetes every complication code, and CKD every stage. DR codes are a subset of diabetes codes. A patient belongs to a condition through its export list or one of its codes. The diagnosis date for a condition is the earliest, over that condition's codes, of the noted date or, where it is missing, the code's earliest ProblemObservationDate; this stands in for `recordAdded` and needs Hayagreev's confirmation. The script prints scans from 2014, diagnosis dates, sex and age, the overlap tables, and the cohorts (only this condition, then a scan from 2014, then a scan on or after diagnosis) against 1,500. `--allow` lets chosen conditions coexist, for example DR with diabetes or any condition with cataract. It writes no MRNs and selects no patients; `dx_codes.csv` lists the matched codes with patient counts and stays on the 5090.

        cd ~/oct-wd
        git pull
        source ~/oct-env/bin/activate
        python -u scripts/export_cohorts.py \
          --root /mnt/umms-wilms2/OCT_AI_data/rawExports \
          --group-regex '^(.*)_rawExport' \
          | tee ~/oct-logs/export_cohorts.log

Step B results (typed back 2026-12-01; all PatientIDs linked, all columns found). 58,330 patients, 58,175 with an OCT from 2014, 340,720 scan days from 2014. Cohorts per export, as eligible (no other condition and a scan from 2014) then post-dx (also a scan on or after the first diagnosis date), strict and then with DR allowed to have diabetes and every condition allowed to have cataract:

| export | patients | strict eligible | strict post-dx | allowed eligible | allowed post-dx | own code on problem list |
|---|---:|---:|---:|---:|---:|---:|
| AD | 1,158 | 71 | 18 | 266 | 64 | 48% |
| AMD | 3,721 | 360 | 333 | 1,315 | 1,243 | 99% |
| DR | 11,683 | 362 | 0 | 5,245 | 1,570 | 39% |
| cataract | 40,554 | 13,732 | 3,550 | 13,732 | 3,550 | 38% |
| ckd | 4,255 | 272 | 230 | 605 | 503 | 100% |
| copd | 7,272 | 703 | 217 | 1,983 | 706 | 48% |
| diabetes | 23,269 | 2,783 | 1,144 | 6,340 | 2,946 | 69% |
| glaucoma | 8,850 | 959 | 336 | 3,160 | 1,369 | 53% |
| ischemic_stroke | 7,243 | 780 | 194 | 1,790 | 489 | 47% |
| myopia | 1,489 | 386 | 126 | 806 | 286 | 40% |

Plaquenil: 2,731 of 5,794 in no condition, with 7,731 scan days from 2014; 83% female, median age 52.8 at first scan. Reading the numbers:
- Strict DR post-dx is 0 by construction: every DR code is also a diabetes code.
- Post-dx needs the condition's code on the problem list, which holds it for only 38% to 69% of most exports (AMD and ckd excepted). The exports were probably defined on encounter diagnoses (to check in each Query Specifications sheet with `scripts/export_queries.py`, which prints those sheets on the 5090 only). Code-based comorbidity misses the same gap.
- The map is broader than some exports: patients outside the export who carry the condition's code number 3,625 for ckd (export 4,255), 2,526 for myopia (export 1,489; the map counts any myopia, H52.1) and 1,904 for AMD.
- The plaquenil export's DiagnosisPSL has only 3,924 rows for 5,794 patients, against about 150 rows per patient elsewhere, so the normal pool can be screened by the other export lists but hardly by codes.
- 136 AMD patients have no procedure row in any export; the AMD export's own procedure sheet covers 2,467 of 3,721.
- AD (1,158) and myopia (1,489) are below 1,500 before any exclusion.

Query definitions (Query Specifications sheets, typed back 2026-12-01). Every export requires CPT 92134 (OCT of the posterior segment, professional) between 2014-01-01 and 2026-09-30; DR stops at 2025-09-30. Most queries match the condition's codes at patient level in five diagnosis sources: facility, professional, problem list, medical history and visit diagnoses. The exports hold only the problem list, which is why the own-code coverage is 38% to 69%. AMD (active problem-list entries at the OCT encounter) and CKD (problem list in any status) search the problem list alone, hence 99% and 100%. Because every export shares the OCT criterion, the export lists already catch each condition as its query defines it; the problem list adds only the widened codes, and diagnosis dates exist only where the condition is on the problem list, so post-dx is a lower bound. Points in the definitions:
- AD also takes frontotemporal dementia (G31.0, 331.1) and all of G31 and G32, which includes mild cognitive impairment (G31.84) and Lewy body dementia.
- DR takes only type 2 codes, and of the macular-edema codes only E11.311; type 1 DR and E11.3x1 codes with macular edema are left out, as are E11.352 to E11.355.
- Diabetes takes the codes without complications plus E11.3 (ophthalmic complications).
- Ischemic stroke also takes hemorrhagic stroke (I60, I61), occlusion without infarction (I66) and sequelae (I69).
- CKD lists N18, N18.1, N18.2, N18.6 and N18.9 ("CKD diagnosis (I+II)"); whether N18 brings in stages 3 to 5 depends on how DataDirect expands parent codes. 3,625 patients in other exports carry an N18 code without being in the CKD export, which suggests it does not.
- Glaucoma includes glaucoma suspects (H40.0). Myopia is degenerative myopia (H44.2, 360.21). COPD is J44 plus chronic obstructive asthma (493.2), without emphysema (J43).
- Plaquenil is the Epic diagnosis 923515, "long-term use of Plaquenil", in any source.

What the pipeline then needs:
- In `oct_wd/cohort.py`, the patient field must switch from `anon_id` to the agreed pseudo-ID, so the split is truly by patient.
- The returned table needs the scan date and the scan pattern or slice count.
- The MRN key never enters the image tree.

## Open items

- Matthias and Hayagreev count 498 pilot scans; the folders give 531 with 25 B-scans.
- Which downstream tasks come first, and how controls are defined.
- `w1z1` against `w2z1`: compare on the heads and the generated-scan numbers once `w1z1` is evaluated, not on loss or denoising ratio.
- Generated scans lack texture: measured on 2026-11-10 (band table under Results). If the lost detail is mostly speckle, the features may still serve classification, but small lesions also live at fine scales. Fix tried 2026-11-11: `--band-scale` (run plan step 5). As feared, the coarse image, which held about 95% of the coefficient power on the training scans, got worse once it became 1 of 32 equal bands; fine detail overshoots and the eye probe dropped (Results, "Band scaling"). `--band-scale 0.5` (run plan step 6, 2026-11-12) keeps the coarse image and the eye probe and brings fine detail to about its real size (Results, "Milder band scaling"). The same scaling on `w1z1` (`w1z1_sqrt`, 2026-11-13) brings texture back but lowers the eye probe by 0.05 to 0.14 (Results, "Milder band scaling on `w1z1`"). Still to do: view the `w2z1_sqrt`, `w2z1_band` and `w1z1_sqrt` images on the VM, and decide with the lab whether `w2z1_sqrt` replaces `w2z1` as the main model.
- A stronger SLO test than the loss: correlate each generated scan's en-face image with its own SLO and with another scan's, using the same measure as the QC (real scans: 0.197 own vs 0.000 other). Built for the joint model (`sample.py`, 2026-11-23); for the cross-attention models the generated SLO is the input, so the same measure applies to their samples against the SLO they were made from (not yet added).
- **No distillation step for OCT yet.** Matthias listed distillation among the steps Hayagreev should be able to run. The heads read the pretrained diffusion encoder at noise step 0 directly. The brain pipeline's CleanDIFT distillation (`src/train_cleandift_multilayer.py` in the brain repo) could be ported. In the brain journal work, fine-tuning the undistilled 19.8M model scored like the distilled student on the image-level tasks (2026-11-22), so its value for OCT is open.
- **Does `anon_id` identify a person?** In the pilot each `anon_id` has exactly one scan: the label-fraction runs report 372 training "patients" for 372 training scans. If one person's two eyes, or two visits, carry different `anon_id`s, they can fall on both sides of the split. That cannot leak the eye label, but it would leak person-level labels such as sex or a diagnosis. Ask Hayagreev whether a person-level ID exists for the pilot. For the full pull, the agreed pseudo-ID must be per person. Bootstrap CIs should then resample persons.
- Label fractions on the eye task are done for `w2z1` (probe and finetune) and `w1z1` (probe). Pretrained finetuning scored lower than random init on test at 10% and 25%, but validation disagrees on at least one subset. The training loss rules out early memorisation by the head. The eye task is too easy and the evaluation sets too small to settle this. Repeat the fractions on a diagnosis task once one is chosen.
- With 53 validation scans, choose finetune epochs in a steadier way: a fixed number of epochs set in advance, the validation loss, or cross-validation on train plus validation.
- Next modelling idea: a latent-feature loss alongside the diffusion loss (REPA-style), possibly aligned to SLO features at the matching retinal location. Built 2026-11-25 as `--slo-align` (contrastive or JEPA-style; run plan step 14).
- **Baselines from public OCT foundation models (built 2026-11-28, run 2026-11-29 on the eye task: see Results; run plan step 17; the user, 2026-11-25).** Frozen features from OCTCube or OCTCube-M, RETFound-OCT and MIRAGE on the same heads, splits and label fractions as our runs, so any result can be placed against them. Before building: check each licence for use on Michigan Medicine data, download the weights onto the lab computer (the OCT data never leaves it), and adapt our 24 × 496 × 512 volumes to each model's input (OCTCube takes 3D crops resized to 60 × 256 × 256; RETFound-OCT takes 2D B-scans; MIRAGE takes OCT and SLO images, input format not yet checked). See `docs/literature_review_20261125.md`.
