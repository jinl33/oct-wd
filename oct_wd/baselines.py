import json
import os
import re
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODELS = ("retfound", "octcube", "mirage")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
OCTCUBE_FRAMES = 48
OCTCUBE_SIZE = 256
RETFOUND_RESIZE = 256
RETFOUND_CROP = 224
MIRAGE_SIZE = 512
HEAD_DIM = 64


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, max(1, dim // HEAD_DIM))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, hidden)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.proj = conv


def blocks(dim, depth, hidden):
    return nn.ModuleList(Block(dim, hidden) for _ in range(depth))


class RetFound(nn.Module):
    kind = "bscan"

    def __init__(self, dim, depth, hidden, patch, tokens):
        super().__init__()
        self.patch_embed = PatchEmbed(nn.Conv2d(3, dim, patch, patch))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens + 1, dim))
        self.blocks = blocks(dim, depth, hidden)
        self.dim = dim

    def forward(self, x):
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
        for b in self.blocks:
            x = b(x)
        return F.layer_norm(x[:, 1:].mean(1), (self.dim,), eps=1e-6)

    def prepare(self, vol):
        x = vol.float()[:, None] / 255
        h, w = x.shape[-2:]
        size = (RETFOUND_RESIZE, int(w * RETFOUND_RESIZE / h)) if h <= w else (int(h * RETFOUND_RESIZE / w), RETFOUND_RESIZE)
        x = F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        top, left = (size[0] - RETFOUND_CROP) // 2, (size[1] - RETFOUND_CROP) // 2
        x = x[..., top:top + RETFOUND_CROP, left:left + RETFOUND_CROP].expand(-1, 3, -1, -1)
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std


class OctCube(nn.Module):
    kind = "volume"

    def __init__(self, dim, depth, hidden, patch, t_patch, grid, t_tokens, cls):
        super().__init__()
        self.patch_embed = PatchEmbed(nn.Conv3d(1, dim, (t_patch, patch, patch), (t_patch, patch, patch)))
        self.cls = cls
        if cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos_embed_class = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed_spatial = nn.Parameter(torch.zeros(1, grid * grid, dim))
        self.pos_embed_temporal = nn.Parameter(torch.zeros(1, t_tokens, dim))
        self.blocks = blocks(dim, depth, hidden)
        self.frames = t_tokens * t_patch
        self.size = grid * patch

    def forward(self, x):
        x = self.patch_embed.proj(x)
        b, d, t, h, w = x.shape
        x = x.flatten(3).permute(0, 2, 3, 1).reshape(b, t * h * w, d)
        x = x + self.pos_embed_spatial.repeat(1, t, 1) + self.pos_embed_temporal.repeat_interleave(h * w, dim=1)
        if self.cls:
            x = torch.cat([(self.cls_token + self.pos_embed_class).expand(b, -1, -1), x], 1)
        for blk in self.blocks:
            x = blk(x)
        return x[:, 1:].mean(1) if self.cls else x.mean(1)

    def prepare(self, vol):
        x = vol.float()[None, None]
        return F.interpolate(x, size=(self.frames, self.size, self.size), mode="trilinear", align_corners=False) / 255


class Mirage(nn.Module):
    kind = "bscan"

    def __init__(self, dim, depth, hidden, patch, grid):
        super().__init__()
        self.proj = nn.Conv2d(1, dim, patch, patch)
        self.pos_emb = nn.Parameter(torch.zeros(1, dim, grid, grid))
        self.global_tokens = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = blocks(dim, depth, hidden)

    def forward(self, x):
        x = self.proj(x)
        pos = self.pos_emb if self.pos_emb.shape[-2:] == x.shape[-2:] else F.interpolate(self.pos_emb, size=x.shape[-2:], mode="bicubic", align_corners=False)
        x = torch.cat([(x + pos).flatten(2).transpose(1, 2), self.global_tokens.expand(len(x), -1, -1)], 1)
        for b in self.blocks:
            x = b(x)
        return x[:, :-1].mean(1)

    def prepare(self, vol):
        x = vol.float()[:, None] / 255
        return F.interpolate(x, size=(MIRAGE_SIZE, MIRAGE_SIZE), mode="bilinear", align_corners=False).clamp(0, 1)


def read_safetensors(path):
    try:
        from safetensors.torch import load_file
        return load_file(path)
    except ImportError:
        pass
    types = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        if meta["dtype"] == "BF16":
            raw = np.frombuffer(data[a:b], dtype=np.uint16).astype(np.uint32) << 16
            out[name] = torch.from_numpy(raw.view(np.float32).reshape(meta["shape"]).copy())
        else:
            out[name] = torch.from_numpy(np.frombuffer(data[a:b], dtype=types[meta["dtype"]]).reshape(meta["shape"]).copy())
    return out


def read_weights(path):
    if path.endswith(".safetensors"):
        sd = read_safetensors(path)
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt
        for key in ("model", "state_dict", "module"):
            if isinstance(sd, dict) and isinstance(sd.get(key), dict) and any(torch.is_tensor(v) for v in sd[key].values()):
                sd = sd[key]
                break
    if not isinstance(sd, dict):
        raise ValueError("no state dict in %s" % os.path.basename(path))
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    for prefix in ("module.", "backbone."):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def depth_of(sd, prefix):
    found = [int(m.group(1)) for k in sd for m in [re.match(re.escape(prefix) + r"(\d+)\.", k)] if m]
    if not found:
        raise ValueError("no transformer blocks under %s" % prefix.rstrip("."))
    return max(found) + 1


def block_tensors(sd, src, dst):
    out = {}
    for k, v in sd.items():
        if not k.startswith(src):
            continue
        rest = k[len(src):]
        i, name = rest.split(".", 1)
        name = name.replace("mixer.Wqkv.", "attn.qkv.").replace("mixer.out_proj.", "attn.proj.")
        out["%s%s.%s" % (dst, i, name)] = v
    for key in [k for k in out if ".attn.q." in k]:
        stem, tail = key.split(".attn.q.")
        parts = [out.pop("%s.attn.%s.%s" % (stem, p, tail), None) for p in "qkv"]
        if any(p is None for p in parts):
            raise ValueError("block %s has separate q, k, v but not all three" % stem)
        out["%s.attn.qkv.%s" % (stem, tail)] = torch.cat(parts, 0)
    for key in [k for k in out if k.endswith(".attn.qkv.weight")]:
        bias = key[:-len("weight")] + "bias"
        if bias not in out:
            out[bias] = torch.zeros(out[key].shape[0])
    return out


def resize_tokens(pos, grid):
    n, d = pos.shape[1], pos.shape[2]
    side = int(round(n ** 0.5))
    if side * side != n:
        raise ValueError("position embedding with %d tokens is not a square grid" % n)
    if side == grid:
        return pos
    x = pos.reshape(1, side, side, d).permute(0, 3, 1, 2)
    return F.interpolate(x.float(), size=(grid, grid), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, grid * grid, d)


def build_retfound(sd):
    w = sd["patch_embed.proj.weight"]
    dim, patch = w.shape[0], w.shape[-1]
    grid = RETFOUND_CROP // patch
    state = {"patch_embed.proj.weight": w, "patch_embed.proj.bias": sd["patch_embed.proj.bias"], "cls_token": sd["cls_token"]}
    pos = sd["pos_embed"]
    state["pos_embed"] = torch.cat([pos[:, :1], resize_tokens(pos[:, 1:], grid)], 1)
    state.update(block_tensors(sd, "blocks.", "blocks."))
    hidden = state["blocks.0.mlp.fc1.weight"].shape[0]
    return RetFound(dim, depth_of(sd, "blocks."), hidden, patch, grid * grid), state


def build_octcube(sd):
    if "pos_embed_spatial" not in sd or "pos_embed_temporal" not in sd:
        raise ValueError("expected separate spatial and temporal position embeddings (pos_embed_spatial, pos_embed_temporal)")
    w = sd["patch_embed.proj.weight"]
    dim, t_patch, patch = w.shape[0], w.shape[2], w.shape[-1]
    grid, t_tokens = OCTCUBE_SIZE // patch, OCTCUBE_FRAMES // t_patch
    cls = "cls_token" in sd
    state = {"patch_embed.proj.weight": w, "patch_embed.proj.bias": sd["patch_embed.proj.bias"], "pos_embed_spatial": resize_tokens(sd["pos_embed_spatial"], grid)}
    temporal = sd["pos_embed_temporal"]
    if temporal.shape[1] != t_tokens:
        temporal = F.interpolate(temporal.float().transpose(1, 2), size=t_tokens, mode="linear", align_corners=False).transpose(1, 2)
    state["pos_embed_temporal"] = temporal
    if cls:
        state["cls_token"] = sd["cls_token"]
        state["pos_embed_class"] = sd.get("pos_embed_class", torch.zeros_like(sd["cls_token"]))
    state.update(block_tensors(sd, "blocks.", "blocks."))
    hidden = state["blocks.0.mlp.fc1.weight"].shape[0]
    return OctCube(dim, depth_of(sd, "blocks."), hidden, patch, t_patch, grid, t_tokens, cls), state


def build_mirage(sd):
    if sd and all(k.startswith("model.") for k in sd):
        sd = {k[len("model."):]: v for k, v in sd.items()}
    w = sd["input_adapters.bscan.proj.weight"]
    dim, patch = w.shape[0], w.shape[-1]
    state = {"proj.weight": w, "proj.bias": sd["input_adapters.bscan.proj.bias"], "pos_emb": sd["input_adapters.bscan.pos_emb"], "global_tokens": sd["global_tokens"]}
    state.update(block_tensors(sd, "encoder.", "blocks."))
    hidden = state["blocks.0.mlp.fc1.weight"].shape[0]
    return Mirage(dim, depth_of(sd, "encoder."), hidden, patch, sd["input_adapters.bscan.pos_emb"].shape[-1]), state


BUILDERS = {"retfound": build_retfound, "octcube": build_octcube, "mirage": build_mirage}


def load(name, path, random_init=False):
    sd = read_weights(path)
    try:
        model, state = BUILDERS[name](sd)
    except KeyError as e:
        raise SystemExit("%s does not look like %s weights: tensor %s not found (%d tensors in the file)" % (os.path.basename(path), name, e, len(sd)))
    except ValueError as e:
        raise SystemExit("%s does not look like %s weights: %s" % (os.path.basename(path), name, e))
    expected = model.state_dict()
    missing = sorted(k for k in expected if k not in state)
    wrong = sorted(k for k in expected if k in state and tuple(state[k].shape) != tuple(expected[k].shape))
    if missing or wrong:
        raise SystemExit("%s: %d of %d encoder tensors missing (for example %s), %d with another shape (for example %s)" % (
            os.path.basename(path), len(missing), len(expected), ", ".join(missing[:3]) or "none", len(wrong), ", ".join(wrong[:3]) or "none"))
    if not random_init:
        model.load_state_dict({k: state[k].float() for k in expected})
    info = dict(model=name, weights=os.path.basename(path), random_init=random_init, tensors=len(expected), file_tensors=len(sd),
                feature_size=model.blocks[0].norm1.normalized_shape[0], depth=len(model.blocks), input=model.kind)
    return model.eval(), info


@torch.no_grad()
def scan_features(model, vol, device, chunk=24, use_amp=False):
    x = model.prepare(vol.to(device))
    out = []
    for i in range(0, len(x), chunk):
        with torch.amp.autocast("cuda", enabled=use_amp):
            out.append(model(x[i:i + chunk]).float())
    f = torch.cat(out).cpu()
    return f if model.kind == "bscan" else f[0]
