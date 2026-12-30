#!/usr/bin/env python3
"""TechCore trainer: local CPU smoke and Kaggle T4 / T4 x2 (DDP).

Architecture is 1:1 with verify_math.py and techcore-engine:
  RMSNorm (eps inside sqrt) -> GQA attention with half-split RoPE
  (theta=100000) -> SwiGLU FFN (w1 gate, w3 up, w2 down) -> tied LM head.

Configs:
  micro: d_model=128,  n_layers=2,  n_heads=4,  n_kv_heads=2, d_ff=256
  50m:   d_model=512,  n_layers=8,  n_heads=8,  n_kv_heads=2, d_ff=1408
  600m:  d_model=1536, n_layers=22, n_heads=24, n_kv_heads=4, d_ff=4096

Examples:
  python trainer/train.py --mode pretrain --config micro --seq-len 64 \\
      --batch-size 2 --max-steps 5 --out out_smoke
  torchrun --nproc_per_node=2 trainer/train.py --mode pretrain --config 600m \\
      --seq-len 2048 --batch-size 1 --grad-accum 8 --max-steps 20000 \\
      --grad-checkpoint --out out_600m
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIGS = {
    "micro": {"d_model": 128, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
              "d_ff": 256, "max_seq_len": 1024},
    "50m": {"d_model": 512, "n_layers": 8, "n_heads": 8, "n_kv_heads": 2,
            "d_ff": 1408, "max_seq_len": 2048},
    "600m": {"d_model": 1536, "n_layers": 22, "n_heads": 24, "n_kv_heads": 4,
             "d_ff": 4096, "max_seq_len": 4096},
}

VOCAB_SIZE = 32768
ROPE_THETA = 100000.0
EPS = 1e-5

# Checkpoint/resume contract.
# checkpoint.pt is the single source of truth. model.safetensors/config.json are
# exported from it only after the final optimizer step is saved.
CHECKPOINT_FORMAT_VERSION = 2
RESUME_MUST_MATCH_ARGS = (
    "mode", "config", "seq_len", "batch_size", "grad_accum", "max_steps",
    "lr", "min_lr_ratio", "weight_decay", "seed", "grad_checkpoint",
)
RESUME_ALLOWED_CHANGE_ARGS = (
    "resume", "init_from", "out", "device", "threads", "log_every",
    "save_every", "eval_every", "allow_legacy_resume", "data_dir",
    "train_bin", "sft_tokens_bin", "sft_mask_bin",
    "val_train_bin", "val_sft_tokens_bin", "val_sft_mask_bin",
    "v3_manifest", "v3_root",
)


# ---------------------------------------------------------------------------
# Model (must match techcore-engine / verify_math.py exactly)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # eps is INSIDE the sqrt, same as kernels::rmsnorm
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x, cos, sin):
    """Half-split RoPE: x [B, T, H, hd], cos/sin [1, T, 1, hd/2]."""
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d_model"]
        d_ff = cfg["d_ff"]
        kv_dim = cfg["n_kv_heads"] * (d // cfg["n_heads"])
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_kv_heads"]
        self.head_dim = d // cfg["n_heads"]
        self.n_groups = cfg["n_heads"] // cfg["n_kv_heads"]

        self.ln1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

        self.ln2 = RMSNorm(d)
        self.w1 = nn.Linear(d, d_ff, bias=False)   # gate
        self.w3 = nn.Linear(d, d_ff, bias=False)   # up
        self.w2 = nn.Linear(d_ff, d, bias=False)   # down

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(h).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # GQA: every KV head is shared by n_groups query heads
        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=2)
            v = v.repeat_interleave(self.n_groups, dim=2)

        # [B, T, H, hd] -> [B, H, T, hd]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(ctx)

        h = self.ln2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class TechCoreLM(nn.Module):
    def __init__(self, cfg, grad_checkpoint=False):
        super().__init__()
        self.cfg = dict(cfg)
        self.grad_checkpoint = grad_checkpoint
        d = cfg["d_model"]
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, d)
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg["n_layers"])])
        self.ln_final = RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)
        # tied embeddings: same Parameter object in embed_tokens and lm_head
        self.lm_head.weight = self.embed_tokens.weight
        self._init_weights()

        head_dim = d // cfg["n_heads"]
        inv_freq = ROPE_THETA ** (-2.0 * torch.arange(head_dim // 2, dtype=torch.float32) / head_dim)
        positions = torch.arange(cfg["max_seq_len"], dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)          # [max_seq, head_dim/2]
        self.register_buffer("rope_cos", freqs.cos()[None, :, None, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, :, None, :], persistent=False)

    def _init_weights(self):
        n_layers = self.cfg["n_layers"]
        for name, p in self.named_parameters():
            if p.ndim == 1:
                nn.init.ones_(p)
            elif name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2.0 * n_layers))
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def forward(self, tokens):
        B, T = tokens.shape
        x = self.embed_tokens(tokens)
        cos = self.rope_cos[:, :T]
        sin = self.rope_sin[:, :T]
        use_ckpt = self.grad_checkpoint and self.training
        for layer in self.layers:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)
        x = self.ln_final(x)
        return self.lm_head(x)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class PretrainBatcher:
    """Random seq_len windows from train.bin (uint16)."""

    def __init__(self, path, seq_len, batch_size, seed):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        assert len(self.data) > seq_len + 1, f"{path} is too short: {len(self.data)} tokens"
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.data) - seq_len - 1

    def next_batch(self):
        starts = self.rng.integers(0, self.max_start + 1, size=self.batch_size)
        x = np.stack([self.data[s:s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1:s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)

    def state_dict(self):
        return {"rng_state": json.dumps(self.rng.bit_generator.state, sort_keys=True)}

    def load_state_dict(self, state):
        raw = state.get("rng_state") if isinstance(state, dict) else None
        if raw is None:
            raise RuntimeError("pretrain batcher state is missing rng_state")
        self.rng.bit_generator.state = json.loads(raw) if isinstance(raw, str) else raw


class SftBatcher:
    """Random windows from sft_tokens.bin + sft_mask.bin.

    Mask == 1 means the target token belongs to the assistant answer
    (including trailing <|eos|>); everything else becomes ignore_index (-100).
    """

    def __init__(self, tokens_path, mask_path, seq_len, batch_size, seed):
        self.tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
        assert len(self.tokens) == len(self.mask), "tokens/mask length mismatch"
        assert len(self.tokens) > seq_len + 1, "SFT bins are too short"
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.tokens) - seq_len - 1
        self.ignore_index = -100

    def next_batch(self):
        xs, ys = [], []
        for _ in range(self.batch_size):
            for _attempt in range(32):
                s = int(self.rng.integers(0, self.max_start + 1))
                m = self.mask[s + 1:s + 1 + self.seq_len]
                if m.any():
                    break
            else:
                # extremely unlikely: find a window with at least one label
                s = 0
                while s < self.max_start and not self.mask[s + 1:s + 1 + self.seq_len].any():
                    s += 1
            x = self.tokens[s:s + self.seq_len].astype(np.int64)
            y = self.tokens[s + 1:s + 1 + self.seq_len].astype(np.int64)
            m = self.mask[s + 1:s + 1 + self.seq_len]
            y = np.where(m == 1, y, self.ignore_index)
            xs.append(x)
            ys.append(y)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))

    def state_dict(self):
        # JSON string avoids pickle restrictions for arbitrary-size Python ints
        # in numpy BitGenerator state when loaded with weights_only=True.
        return {"rng_state": json.dumps(self.rng.bit_generator.state, sort_keys=True)}

    def load_state_dict(self, state):
        raw = state.get("rng_state") if isinstance(state, dict) else None
        if raw is None:
            raise RuntimeError("SFT batcher state is missing rng_state")
        self.rng.bit_generator.state = json.loads(raw) if isinstance(raw, str) else raw


class SequentialWindowBatcher:
    """Deterministic non-overlapping windows for validation (no RNG)."""

    def __init__(self, tokens_path, seq_len, batch_size, mask_path=None,
                 ignore_index=-100):
        self.tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
        self.mask = (np.memmap(mask_path, dtype=np.uint8, mode="r")
                     if mask_path else None)
        if self.mask is not None:
            assert len(self.tokens) == len(self.mask), "tokens/mask length mismatch"
        assert len(self.tokens) > seq_len + 1, "validation bin is too short"
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.ignore_index = ignore_index
        self.cursor = 0
        self.max_start = len(self.tokens) - seq_len - 1

    def next_batch(self):
        starts = []
        while len(starts) < self.batch_size and self.cursor <= self.max_start:
            starts.append(self.cursor)
            self.cursor += self.seq_len
        if not starts:
            return None
        xs, ys = [], []
        for s in starts:
            x = self.tokens[s:s + self.seq_len].astype(np.int64)
            y = self.tokens[s + 1:s + 1 + self.seq_len].astype(np.int64)
            if self.mask is not None:
                m = self.mask[s + 1:s + 1 + self.seq_len]
                y = np.where(m == 1, y, self.ignore_index)
            xs.append(x)
            ys.append(y)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


# ---------------------------------------------------------------------------
# AMP / DDP helpers
# ---------------------------------------------------------------------------

def make_scaler(use_amp):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_ctx(use_amp):
    if not use_amp:
        import contextlib
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def setup_dist():
    env_rank = int(os.environ.get("RANK", "-1"))
    if env_rank < 0:
        return False, 0, 1, 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend=backend)
    return True, torch.distributed.get_rank(), torch.distributed.get_world_size(), local_rank


def unwrap(model):
    return model.module if hasattr(model, "module") else model


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def dedup_state_dict_from_sd(sd, log=False):
    """State dict without shared/storage-duplicated tensors.

    `embed_tokens.weight` and `lm_head.weight` are the same Parameter (tied
    embeddings); `safetensors` refuses shared storage, and the engine expects
    the tied matrix only once as `embed_tokens.weight`.
    """
    keys = sorted(sd.keys(), key=lambda k: (0 if k == "embed_tokens.weight" else 1, k))
    out = {}
    seen_ptrs = set()
    seen_storages = set()
    for k in keys:
        t = sd[k]
        ptr = t.data_ptr()
        try:
            storage_ptr = t.untyped_storage().data_ptr()
        except Exception:
            storage_ptr = t.storage().data_ptr()
        if ptr in seen_ptrs or storage_ptr in seen_storages:
            if log:
                print(f"[save] skipping shared tensor {k} (same storage as an earlier tensor)", flush=True)
            continue
        seen_ptrs.add(ptr)
        seen_storages.add(storage_ptr)
        out[k] = t.detach().cpu().contiguous()
    return out


def dedup_state_dict(model):
    return dedup_state_dict_from_sd(unwrap(model).state_dict())


def _fsync_file(path):
    try:
        fd = os.open(path, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _temp_path_for(path):
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    base = os.path.basename(path)
    tmp = os.path.join(directory, f".{base}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
    return directory, tmp


def atomic_replace_file(path, write_fn):
    """Write a file into a same-directory temp path, fsync, then os.replace."""
    directory, tmp = _temp_path_for(path)
    try:
        write_fn(tmp)
        _fsync_file(tmp)
        os.replace(tmp, path)
        _fsync_dir(directory)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


def checkpoint_backup_path(path):
    directory = os.path.dirname(os.path.abspath(path)) or "."
    base = os.path.basename(path)
    if base == "checkpoint.pt":
        return os.path.join(directory, "checkpoint.prev.pt")
    return os.path.join(directory, base + ".prev")


def load_checkpoint_file(path, map_location="cpu"):
    # Safe deserialization: the checkpoint contains only tensors and simple
    # Python primitives. Never fall back to unrestricted pickle loading.
    return torch.load(path, map_location=map_location, weights_only=True)


def load_checkpoint_with_fallback(path):
    """Load checkpoint.pt, falling back to checkpoint.prev.pt if needed."""
    primary = path
    if os.path.isdir(primary):
        primary = os.path.join(primary, "checkpoint.pt")
    candidates = [primary]
    prev = checkpoint_backup_path(primary)
    if os.path.isfile(prev):
        candidates.append(prev)
    errors = []
    for i, cand in enumerate(candidates):
        if not os.path.isfile(cand):
            errors.append(f"{cand}: missing")
            continue
        try:
            ckpt = load_checkpoint_file(cand)
            if not isinstance(ckpt, dict):
                raise RuntimeError("checkpoint root is not a dict")
        except Exception as e:
            errors.append(f"{cand}: {type(e).__name__}: {e}")
            continue
        if i > 0:
            print(f"[resume] WARNING: using backup checkpoint {cand} after primary failure", flush=True)
        return ckpt, cand
    raise RuntimeError("unable to load checkpoint: " + " | ".join(errors))


def capture_rng_state(use_cuda):
    py_version, py_internal, py_gauss = random.getstate()
    np_state = np.random.get_state()
    state = {
        "python": {
            "version": int(py_version),
            "state": [int(x) for x in py_internal],
            "gauss": py_gauss,
        },
        "numpy": {
            "name": str(np_state[0]),
            "keys": [int(x) for x in np_state[1]],
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": ([t.detach().cpu().to(torch.uint8)
                        for t in torch.cuda.get_rng_state_all()]
                       if use_cuda and torch.cuda.is_available() else []),
    }
    return state


def restore_rng_state(state, use_cuda):
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint rng state is not a dict")
    py = state.get("python")
    if not isinstance(py, dict):
        raise RuntimeError("checkpoint python RNG state is missing")
    random.setstate((int(py["version"]), tuple(int(x) for x in py["state"]), py.get("gauss")))
    npst = state.get("numpy")
    if not isinstance(npst, dict):
        raise RuntimeError("checkpoint numpy RNG state is missing")
    np.random.set_state((
        str(npst["name"]),
        np.asarray(npst["keys"], dtype=np.uint32),
        int(npst["pos"]),
        int(npst["has_gauss"]),
        float(npst["cached_gaussian"]),
    ))
    torch.set_rng_state(state["torch_cpu"].detach().cpu().to(torch.uint8))
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint requires CUDA RNG restore but CUDA is unavailable")
        cuda_states = state.get("torch_cuda") or []
        if not cuda_states:
            raise RuntimeError("checkpoint CUDA RNG state is missing")
        torch.cuda.set_rng_state_all(
            [t.detach().cpu().to(torch.uint8) for t in cuda_states]
        )


def archive_existing_exports(out_dir):
    """Move root-level model/config out of the way before a run progresses.

    Exports are derived from the final checkpoint only; keeping stale exports
    next to a moving checkpoint could make them appear to belong to another step.
    """
    names = ("model.safetensors", "config.json")
    present = [os.path.join(out_dir, n) for n in names
               if os.path.exists(os.path.join(out_dir, n))]
    if not present:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    dest = os.path.join(out_dir, "archive", "exports_" + stamp)
    os.makedirs(dest, exist_ok=True)
    for p in present:
        os.replace(p, os.path.join(dest, os.path.basename(p)))
    print(f"[save] archived previous exports to {dest}", flush=True)
    return dest


def save_artifacts_from_state_dict(sd, config, out_dir, step):
    os.makedirs(out_dir, exist_ok=True)
    dedup = dedup_state_dict_from_sd(sd, log=False)
    from safetensors.torch import save_file
    st_path = os.path.join(out_dir, "model.safetensors")

    def _write_st(tmp):
        save_file(dedup, tmp, metadata={"format": "pt", "step": str(step)})

    atomic_replace_file(st_path, _write_st)
    cfg_path = os.path.join(out_dir, "config.json")

    def _write_cfg(tmp):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

    atomic_replace_file(cfg_path, _write_cfg)
    print(
        f"[save] {st_path} ({len(dedup)} tensors, {os.path.getsize(st_path) / 1e6:.2f} MB, "
        f"step {step}) + {cfg_path}",
        flush=True,
    )


def save_artifacts(model, config, out_dir, step):
    save_artifacts_from_state_dict(unwrap(model).state_dict(), config, out_dir, step)


def export_artifacts_from_checkpoint(ckpt_path, out_dir):
    """Export model/config from checkpoint.pt only (single source of truth)."""
    ckpt = load_checkpoint_file(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"invalid checkpoint for export: {ckpt_path}")
    for key in ("model", "config", "step"):
        if key not in ckpt:
            raise RuntimeError(f"checkpoint {ckpt_path} is missing {key!r} for export")
    step = int(ckpt["step"])
    if ckpt.get("format_version") == CHECKPOINT_FORMAT_VERSION and not isinstance(ckpt["model"], dict):
        raise RuntimeError(f"checkpoint {ckpt_path} model state is invalid")
    save_artifacts_from_state_dict(ckpt["model"], ckpt["config"], out_dir, step)
    return step


def save_checkpoint(path, model, optimizer, step, config, args, *,
                    scaler=None, batcher=None, use_cuda=False, use_amp=False,
                    warmup=0, data_meta=None):
    """Atomically save checkpoint at a completed optimizer-step boundary.

    The previous checkpoint is rotated to checkpoint.prev.pt (not deleted).
    """
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "mode": args.mode,
        "model": unwrap(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": int(step),
        "config": config,
        "args": vars(args),
        "warmup": int(warmup),
        "use_cuda": bool(use_cuda),
        "use_amp": bool(use_amp),
        "rng": capture_rng_state(use_cuda),
        "sampler": batcher.state_dict() if batcher is not None else None,
        "data": data_meta,
    }
    directory, tmp = _temp_path_for(path)
    try:
        torch.save(payload, tmp)
        _fsync_file(tmp)
        verified = load_checkpoint_file(tmp, map_location="cpu")
        if not isinstance(verified, dict) or int(verified.get("step", -1)) != int(step):
            raise RuntimeError(f"checkpoint verification failed for {path} at step {step}")
        del verified
        prev = checkpoint_backup_path(path)
        if os.path.exists(path):
            os.replace(path, prev)
        os.replace(tmp, path)
        _fsync_dir(directory)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise
    print(f"[ckpt] {path} (step {step}; backup {checkpoint_backup_path(path)})", flush=True)


def validate_checkpoint(ckpt, args, model_config, warmup, use_cuda, use_amp,
                        allow_legacy=False):
    """Validate checkpoint metadata against current run. Returns 'v2' or 'legacy'."""
    if not isinstance(ckpt, dict):
        raise RuntimeError("checkpoint root must be a dict")
    legacy = "format_version" not in ckpt
    if not legacy:
        if int(ckpt.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
            raise RuntimeError(
                f"unsupported checkpoint format_version={ckpt.get('format_version')!r}; "
                f"expected {CHECKPOINT_FORMAT_VERSION}"
            )
        required = ("mode", "model", "optimizer", "scaler", "step", "config",
                    "args", "warmup", "use_cuda", "use_amp", "rng", "sampler", "data")
        missing = [k for k in required if k not in ckpt]
        if missing:
            raise RuntimeError(f"checkpoint is missing required fields: {missing}")
        if ckpt.get("mode") != args.mode:
            raise RuntimeError(
                f"checkpoint mode mismatch: checkpoint={ckpt.get('mode')!r}, current={args.mode!r}"
            )
        if ckpt.get("config") != model_config:
            diff = sorted({
                k for k in set(ckpt.get("config", {})) | set(model_config)
                if ckpt.get("config", {}).get(k) != model_config.get(k)
            })
            raise RuntimeError(f"checkpoint model config mismatch at keys: {diff}")
        if bool(ckpt.get("use_cuda")) != bool(use_cuda):
            raise RuntimeError(
                f"checkpoint device kind mismatch: checkpoint use_cuda={ckpt.get('use_cuda')}, "
                f"current use_cuda={use_cuda}"
            )
        if bool(ckpt.get("use_amp")) != bool(use_amp):
            raise RuntimeError(
                f"checkpoint AMP mismatch: checkpoint={ckpt.get('use_amp')}, current={use_amp}"
            )
        if int(ckpt.get("warmup", -1)) != int(warmup):
            raise RuntimeError(
                f"checkpoint warmup mismatch: checkpoint={ckpt.get('warmup')}, current={warmup}"
            )
    else:
        if not allow_legacy:
            raise RuntimeError(
                "legacy checkpoint has no format_version/RNG/scaler/sampler; exact resume is "
                "impossible. Pass --allow-legacy-resume to accept degraded resume explicitly."
            )
        for key in ("model", "optimizer", "step"):
            if key not in ckpt:
                raise RuntimeError(f"legacy checkpoint is missing {key!r}")
        print("[resume] WARNING: legacy checkpoint: RNG/scaler/sampler cannot be restored",
              flush=True)

    saved_args = ckpt.get("args")
    if isinstance(saved_args, dict):
        mismatches = []
        for name in RESUME_MUST_MATCH_ARGS:
            if name not in saved_args:
                if legacy:
                    continue
                mismatches.append(f"{name}: missing in checkpoint")
                continue
            current = getattr(args, name, None)
            if saved_args.get(name) != current:
                mismatches.append(
                    f"{name}: checkpoint={saved_args.get(name)!r}, current={current!r}"
                )
        if mismatches:
            raise RuntimeError("checkpoint incompatible with resume args: " + "; ".join(mismatches))
        if not legacy:
            changed_allowed = [
                name for name in RESUME_ALLOWED_CHANGE_ARGS
                if name in saved_args and saved_args.get(name) != getattr(args, name, None)
            ]
            if changed_allowed:
                print(f"[resume] allowed args changed: {', '.join(changed_allowed)}", flush=True)
    elif not legacy:
        raise RuntimeError("checkpoint args must be a dict")

    if "config" in ckpt and ckpt["config"] != model_config:
        diff = sorted({
            k for k in set(ckpt.get("config", {})) | set(model_config)
            if ckpt.get("config", {}).get(k) != model_config.get(k)
        })
        raise RuntimeError(f"checkpoint model config mismatch at keys: {diff}")
    return "legacy" if legacy else "v2"


def validate_checkpoint_data(ckpt, data_meta, legacy=False):
    if legacy:
        return
    saved = ckpt.get("data")
    if saved != data_meta:
        raise RuntimeError(
            f"checkpoint data metadata mismatch: checkpoint={saved!r}, current={data_meta!r}"
        )


def data_meta_for(batcher, mode):
    meta_fn = getattr(batcher, "meta", None)
    if callable(meta_fn):
        return meta_fn()
    if mode == "pretrain":
        return {"kind": "pretrain", "tokens": int(len(batcher.data))}
    return {
        "kind": "sft",
        "tokens": int(len(batcher.tokens)),
        "mask": int(len(batcher.mask)),
    }


def evaluate_validation(model, args, device, step=None, v3_split=None):
    """Deterministic token-weighted validation loss; returns None if no val data."""
    if args.mode == "pretrain":
        if v3_split is not None:
            if int(v3_split["stats"]["pretrain"]["val"]["tokens"]) <= args.seq_len + 1:
                return None
            vb = SequentialWindowBatcher(
                v3_split["paths"]["pretrain_val_bin"], args.seq_len, args.batch_size,
            )
        else:
            if not args.val_train_bin:
                return None
            vb = SequentialWindowBatcher(args.val_train_bin, args.seq_len, args.batch_size)
    else:
        if v3_split is not None:
            val_windows = int(v3_split["stats"]["sft_windows"]["val"])
            if val_windows < 1:
                return None
            from v3.sft_batcher_v3 import SftWindowBatcher
            vb = SftWindowBatcher(
                v3_split["paths"]["sft_val_tokens_bin"],
                v3_split["paths"]["sft_val_mask_bin"],
                args.seq_len, args.batch_size, 0,
                n_windows=val_windows, shuffle=False, ignore_index=-100,
            )
        else:
            if not args.val_sft_tokens_bin and not args.val_sft_mask_bin:
                return None
            if not args.val_sft_tokens_bin or not args.val_sft_mask_bin:
                raise RuntimeError("SFT validation requires both --val-sft-tokens-bin and --val-sft-mask-bin")
            vb = SequentialWindowBatcher(
                args.val_sft_tokens_bin, args.seq_len, args.batch_size,
                mask_path=args.val_sft_mask_bin, ignore_index=-100,
            )
    total_nll = 0.0
    total_tokens = 0
    windows = 0
    eval_model = unwrap(model)
    was_training = eval_model.training
    eval_model.eval()
    try:
        with torch.no_grad():
            while True:
                batch = vb.next_batch()
                if batch is None:
                    break
                xb, yb = batch
                xb = xb.to(device)
                yb = yb.to(device)
                logits = eval_model(xb)
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    yb.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(loss_sum.item())
                total_tokens += int((yb.reshape(-1) != -100).sum().item())
                windows += 1
    finally:
        if was_training:
            eval_model.train()
    if total_tokens == 0:
        raise RuntimeError("validation produced zero target tokens")
    avg = total_nll / total_tokens
    ppl = math.exp(avg) if avg < 700 else float("inf")
    rec = {
        "step": int(step) if step is not None else None,
        "mode": args.mode,
        "val_loss": avg,
        "val_ppl": ppl,
        "bits_per_token": avg / math.log(2.0),
        "target_tokens": total_tokens,
        "windows": windows,
        "val_bin_tokens": int(len(vb.tokens)),
        "seq_len": int(args.seq_len),
    }
    if v3_split is not None:
        rec["window_aligned"] = (args.mode == "sft")
        rec["manifest_id"] = v3_split["manifest_id"]
        rec["manifest_sha256"] = v3_split["manifest_sha256"]
        rec["manifest_core_sha256"] = v3_split["manifest_core_sha256"]
    return rec


def append_val_metrics(out_dir, record):
    path = os.path.join(out_dir, "val_metrics.jsonl")
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def load_init_weights(model, init_from):
    """Load weights ONLY from a pretrain `model.safetensors` (no optimizer/step).

    `lm_head.weight` is normally absent from the file because it is tied to
    `embed_tokens.weight`; it is reconstructed from `embed_tokens.weight`.
    Every other tensor must be present with the exact shape (strict load).
    """
    path = init_from
    if os.path.isdir(path):
        path = os.path.join(path, "model.safetensors")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--init-from: {path} not found")
    from safetensors.torch import load_file
    sd = load_file(path, device="cpu")
    target = unwrap(model)
    model_sd = target.state_dict()
    tied_key = "lm_head.weight"
    expected_non_tied = [k for k in model_sd if k != tied_key]
    missing = [k for k in expected_non_tied if k not in sd]
    unexpected = [k for k in sd if k not in model_sd]
    if missing:
        raise RuntimeError(
            f"--init-from {path}: missing tensors ({len(missing)}): {missing[:8]}"
        )
    if unexpected:
        raise RuntimeError(
            f"--init-from {path}: unexpected tensors ({len(unexpected)}): {unexpected[:8]}"
        )
    for k in expected_non_tied:
        if tuple(sd[k].shape) != tuple(model_sd[k].shape):
            raise RuntimeError(
                f"--init-from {path}: shape mismatch for {k}: "
                f"file {tuple(sd[k].shape)} vs model {tuple(model_sd[k].shape)}"
            )
    if tied_key in sd and not torch.equal(sd[tied_key], sd["embed_tokens.weight"]):
        raise RuntimeError(
            f"--init-from {path}: {tied_key} is present but differs from embed_tokens.weight"
        )
    full = {k: sd[k] for k in expected_non_tied}
    if tied_key in model_sd:
        full[tied_key] = sd["embed_tokens.weight"]
    target.load_state_dict(full, strict=True)
    print(
        f"initialized weights from {path} ({len(expected_non_tied)} tensors, strict; "
        f"tied lm_head.weight <- embed_tokens.weight) | step=0, fresh optimizer",
        flush=True,
    )


def lr_for_step(step, max_steps, base_lr, warmup, min_lr_ratio):
    min_lr = base_lr * min_lr_ratio
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if max_steps <= warmup:
        return min_lr
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pretrain", "sft"])
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS.keys()))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    init_group = ap.add_mutually_exclusive_group()
    init_group.add_argument(
        "--resume", default=None,
        help="checkpoint.pt (or directory containing it) to resume full training state "
             "(weights + optimizer + step)",
    )
    init_group.add_argument(
        "--init-from", default=None,
        help="pretrain output dir (with model.safetensors) or path to model.safetensors; "
             "loads weights only, step=0, fresh optimizer (for SFT)",
    )
    ap.add_argument("--out", default="out", help="output directory for checkpoints/artifacts")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "processed"),
                    help="directory with train.bin/sft_tokens.bin/sft_mask.bin "
                         "(individual paths can be overridden)")
    ap.add_argument("--train-bin", default=None,
                    help="explicit path to train.bin (default: <data-dir>/train.bin)")
    ap.add_argument("--sft-tokens-bin", default=None,
                    help="explicit path to sft_tokens.bin (default: <data-dir>/sft_tokens.bin)")
    ap.add_argument("--sft-mask-bin", default=None,
                    help="explicit path to sft_mask.bin (default: <data-dir>/sft_mask.bin)")
    ap.add_argument("--val-train-bin", default=None,
                    help="optional validation tokens bin (pretrain)")
    ap.add_argument("--val-sft-tokens-bin", default=None,
                    help="optional validation SFT tokens bin (SFT)")
    ap.add_argument("--val-sft-mask-bin", default=None,
                    help="optional validation SFT mask bin (SFT)")
    ap.add_argument("--v3-manifest", default=None,
                    help="opt-in: path to a V3 split manifest.json produced by "
                         "v3/build_dataset_v3.py; trains on the verified V3 outputs "
                         "(legacy data paths are ignored and rejected if passed)")
    ap.add_argument("--v3-root", default=None,
                    help="project root containing the V3 manifest/outputs (default: repo root)")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="evaluate optional validation split every N steps (0 = off)")
    ap.add_argument("--allow-legacy-resume", action="store_true",
                    help="explicitly accept legacy checkpoint without RNG/scaler/sampler")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=250,
                    help="checkpoint every N steps (0 = save only at the end)")
    ap.add_argument("--warmup", type=int, default=0, help="0 = auto (3%% of max-steps)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=0, help="0 = torch default")
    return ap.parse_args()


def main():
    args = parse_args()
    legacy_bin_flags = (
        "train_bin", "sft_tokens_bin", "sft_mask_bin",
        "val_train_bin", "val_sft_tokens_bin", "val_sft_mask_bin",
    )
    if args.v3_manifest:
        conflicts = [n for n in legacy_bin_flags if getattr(args, n, None)]
        if conflicts:
            raise RuntimeError(
                "--v3-manifest cannot be combined with explicit legacy bin flags: "
                + ", ".join("--" + n.replace("_", "-") for n in conflicts)
            )
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    distributed, rank, world_size, local_rank = setup_dist()
    if args.device == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = args.device == "cuda"
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    use_amp = use_cuda  # fp16 autocast + GradScaler on GPU, pure f32 on CPU

    cfg = dict(CONFIGS[args.config])
    max_seq_len = max(cfg["max_seq_len"], args.seq_len)
    model_config = {
        "vocab_size": VOCAB_SIZE,
        "d_model": cfg["d_model"],
        "n_layers": cfg["n_layers"],
        "n_heads": cfg["n_heads"],
        "n_kv_heads": cfg["n_kv_heads"],
        "d_ff": cfg["d_ff"],
        "max_seq_len": max_seq_len,
        "rope_theta": ROPE_THETA,
        "tie_word_embeddings": True,
        "eps": EPS,
    }
    cfg["max_seq_len"] = max_seq_len

    if rank == 0:
        n_params = None
        print(f"=== TechCore train: mode={args.mode} config={args.config} ===", flush=True)
        print(
            f"device={device} amp={use_amp} ddp={distributed} world_size={world_size} "
            f"grad_checkpoint={args.grad_checkpoint}",
            flush=True,
        )
        print(
            f"model: d_model={cfg['d_model']} n_layers={cfg['n_layers']} "
            f"n_heads={cfg['n_heads']} n_kv_heads={cfg['n_kv_heads']} d_ff={cfg['d_ff']} "
            f"vocab={VOCAB_SIZE} max_seq_len={max_seq_len}",
            flush=True,
        )

    model = TechCoreLM(cfg, grad_checkpoint=args.grad_checkpoint).to(device)
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"parameters: {n_params:,} ({n_params / 1e6:.2f} M)", flush=True)

    if args.init_from:
        load_init_weights(model, args.init_from)

    # optimizer: no weight decay on norms / embeddings, decay on weight matrices
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    scaler = make_scaler(use_amp)
    warmup = args.warmup if args.warmup > 0 else max(1, min(100, int(0.03 * args.max_steps)))

    # data
    v3_split = None
    if args.v3_manifest:
        from v3.sft_batcher_v3 import SftWindowBatcher, V3ManifestError, load_v3_split
        try:
            v3_split = load_v3_split(
                args.v3_manifest,
                root=args.v3_root or ROOT,
                mode=args.mode,
                seq_len=args.seq_len,
            )
        except V3ManifestError as exc:
            raise RuntimeError(f"V3 manifest rejected: {exc}") from exc
    if args.mode == "pretrain":
        if v3_split is not None:
            train_path = v3_split["paths"]["pretrain_train_bin"]
            batcher = PretrainBatcher(
                train_path, args.seq_len, args.batch_size, seed=args.seed + rank
            )
            data_meta = v3_split["data_meta"]
            if rank == 0:
                print(
                    f"data: v3 manifest {v3_split['manifest_path']} "
                    f"(manifest_id={v3_split['manifest_id']}) "
                    f"{train_path} ({len(batcher.data):,} tokens), pretrain windows",
                    flush=True,
                )
        else:
            train_path = args.train_bin or os.path.join(args.data_dir, "train.bin")
            batcher = PretrainBatcher(
                train_path, args.seq_len, args.batch_size, seed=args.seed + rank
            )
            data_meta = data_meta_for(batcher, args.mode)
            if rank == 0:
                print(f"data: {train_path} ({len(batcher.data):,} tokens), pretrain windows", flush=True)
    else:
        if v3_split is not None:
            tok_path = v3_split["paths"]["sft_train_tokens_bin"]
            mask_path = v3_split["paths"]["sft_train_mask_bin"]
            batcher = SftWindowBatcher(
                tok_path, mask_path, args.seq_len, args.batch_size, seed=args.seed,
                rank=rank, world_size=world_size, ignore_index=-100,
                meta=v3_split["data_meta"],
            )
            data_meta = data_meta_for(batcher, args.mode)
            if rank == 0:
                print(
                    f"data: v3 manifest {v3_split['manifest_path']} "
                    f"(manifest_id={v3_split['manifest_id']}) {tok_path} + {mask_path}, "
                    f"fixed windows={batcher.num_windows} windows/rank/epoch="
                    f"{batcher.windows_per_epoch} ignore_index=-100",
                    flush=True,
                )
        else:
            tok_path = args.sft_tokens_bin or os.path.join(args.data_dir, "sft_tokens.bin")
            mask_path = args.sft_mask_bin or os.path.join(args.data_dir, "sft_mask.bin")
            batcher = SftBatcher(
                tok_path, mask_path, args.seq_len, args.batch_size, seed=args.seed + rank
            )
            data_meta = data_meta_for(batcher, args.mode)
            if rank == 0:
                print(
                    f"data: {tok_path} ({len(batcher.tokens):,} tokens) + {mask_path}, "
                    f"sft ignore_index=-100",
                    flush=True,
                )

    start_step = 0
    if args.resume:
        ckpt, ckpt_path = load_checkpoint_with_fallback(args.resume)
        ckpt_kind = validate_checkpoint(
            ckpt, args, model_config, warmup, use_cuda, use_amp,
            allow_legacy=args.allow_legacy_resume,
        )
        validate_checkpoint_data(ckpt, data_meta, legacy=(ckpt_kind == "legacy"))
        unwrap(model).load_state_dict(ckpt["model"])
        if "optimizer" in ckpt and ckpt["optimizer"] is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt_kind == "v2":
            if ckpt.get("scaler") is not None:
                scaler.load_state_dict(ckpt["scaler"])
            batcher.load_state_dict(ckpt["sampler"])
            restore_rng_state(ckpt["rng"], use_cuda)
        start_step = int(ckpt.get("step", 0))
        del ckpt
        if rank == 0:
            print(f"resumed from {ckpt_path} ({ckpt_kind}) at step {start_step}", flush=True)

    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if use_cuda else None
        )

    os.makedirs(args.out, exist_ok=True)
    if rank == 0:
        archive_existing_exports(args.out)
    tokens_per_step = args.seq_len * args.batch_size * args.grad_accum * world_size
    if rank == 0:
        print(
            f"train: steps={args.max_steps} seq_len={args.seq_len} batch={args.batch_size} "
            f"grad_accum={args.grad_accum} tokens/step={tokens_per_step} lr={args.lr} "
            f"warmup={warmup} max_steps={args.max_steps}",
            flush=True,
        )

    model.train()
    step = start_step
    t_start = time.time()
    last_loss = float("nan")
    if v3_split is not None:
        if args.mode == "pretrain":
            v3_val_available = int(v3_split["stats"]["pretrain"]["val"]["tokens"]) > args.seq_len + 1
        else:
            v3_val_available = int(v3_split["stats"]["sft_windows"]["val"]) > 0
        do_validate = bool(rank == 0 and args.eval_every > 0 and v3_val_available)
    else:
        do_validate = bool(
            rank == 0 and args.eval_every > 0 and (
                args.val_train_bin if args.mode == "pretrain"
                else (args.val_sft_tokens_bin and args.val_sft_mask_bin)
            )
        )
    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            xb, yb = batcher.next_batch()
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            with autocast_ctx(use_amp):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    yb.reshape(-1),
                    ignore_index=-100,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step + 1}: {loss.item()}")
            scaler.scale(loss / args.grad_accum).backward()
            loss_sum += loss.item() / args.grad_accum

        lr = lr_for_step(step, args.max_steps, args.lr, warmup, args.min_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr
        scaler.step(optimizer)
        scaler.update()
        step += 1
        last_loss = loss_sum

        if rank == 0 and (step % args.log_every == 0 or step == args.max_steps):
            elapsed = time.time() - t_start
            done_tokens = step * tokens_per_step
            print(
                f"step {step}/{args.max_steps} | loss {loss_sum:.4f} | lr {lr:.3e} | "
                f"{done_tokens / max(elapsed, 1e-9):.0f} tok/s | {elapsed:.1f}s",
                flush=True,
            )
        if do_validate and (step % args.eval_every == 0 or step == args.max_steps):
            val_rec = evaluate_validation(model, args, device, step=step, v3_split=v3_split)
            if val_rec is not None:
                append_val_metrics(args.out, val_rec)
                print(
                    f"[val] step {step}: loss {val_rec['val_loss']:.4f} "
                    f"ppl {val_rec['val_ppl']:.2f} bpt {val_rec['bits_per_token']:.4f} "
                    f"tokens {val_rec['target_tokens']}",
                    flush=True,
                )
        if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps and rank == 0:
            save_checkpoint(
                os.path.join(args.out, "checkpoint.pt"), model, optimizer, step,
                model_config, args, scaler=scaler, batcher=batcher,
                use_cuda=use_cuda, use_amp=use_amp, warmup=warmup,
                data_meta=data_meta,
            )

    if rank == 0:
        ckpt_path = os.path.join(args.out, "checkpoint.pt")
        save_checkpoint(
            ckpt_path, model, optimizer, step,
            model_config, args, scaler=scaler, batcher=batcher,
            use_cuda=use_cuda, use_amp=use_amp, warmup=warmup,
            data_meta=data_meta,
        )
        export_artifacts_from_checkpoint(ckpt_path, args.out)
        print(
            f"done: steps {start_step}->{step}, last loss {last_loss:.4f}, "
            f"total {time.time() - t_start:.1f}s",
            flush=True,
        )
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
