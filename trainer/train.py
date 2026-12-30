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
import contextlib
import functools
import inspect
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
DEFAULT_LM_CHUNK_SIZE = 512


def _detect_sdpa_gqa():
    """torch >= 2.5 supports native GQA in SDPA without expanded K/V."""
    try:
        if "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters:
            return True
    except (ValueError, TypeError):
        pass
    try:
        q = torch.zeros(1, 2, 2, 2)
        k = torch.zeros(1, 1, 2, 2)
        v = torch.zeros(1, 1, 2, 2)
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_gqa()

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
    "v3_manifest", "v3_root", "lm_chunk_size", "native_gqa",
    "fsdp", "fsdp_sharding", "fsdp_cpu_offload",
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
    def __init__(self, cfg, native_gqa=False):
        super().__init__()
        d = cfg["d_model"]
        d_ff = cfg["d_ff"]
        kv_dim = cfg["n_kv_heads"] * (d // cfg["n_heads"])
        self.n_heads = cfg["n_heads"]
        self.n_kv_heads = cfg["n_kv_heads"]
        self.head_dim = d // cfg["n_heads"]
        self.n_groups = cfg["n_heads"] // cfg["n_kv_heads"]
        self.native_gqa = bool(
            native_gqa and _SDPA_SUPPORTS_GQA and self.n_groups > 1
        )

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

        if self.native_gqa:
            # [B, T, H, hd] -> [B, H, T, hd]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            # Native SDPA GQA keeps K/V at n_kv_heads instead of materialising
            # the repeat_interleave expansion for backward.
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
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
    def __init__(self, cfg, grad_checkpoint=False, native_gqa=False):
        super().__init__()
        self.cfg = dict(cfg)
        self.grad_checkpoint = grad_checkpoint
        d = cfg["d_model"]
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, d)
        self.layers = nn.ModuleList(
            [Layer(cfg, native_gqa=native_gqa) for _ in range(cfg["n_layers"])]
        )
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

    def forward_hidden(self, tokens):
        """Final RMSNorm hidden states [B, T, d_model] (before tied lm_head)."""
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
        return self.ln_final(x)

    def forward(self, tokens, targets=None, lm_chunk_size=0, ignore_index=-100,
                use_amp=False, reduction="mean"):
        """Logits path when `targets is None`, otherwise the training loss.

        The targets path computes the full model + chunked tied-LM-head CE
        *inside* this forward so that DDP/FSDP wrappers see a normal forward
        call (required for grad sync, `no_sync()` and FSDP param all-gathers).
        """
        if targets is None:
            return self.lm_head(self.forward_hidden(tokens))
        with autocast_ctx(use_amp):
            hidden = self.forward_hidden(tokens)
        if reduction == "sum":
            return chunked_lm_head_ce_sum(
                self, hidden, targets, lm_chunk_size, ignore_index, use_amp
            )
        return chunked_lm_head_ce(
            self, hidden, targets, lm_chunk_size, ignore_index, use_amp
        )


def _lm_head_ce_chunk(h_chunk, y_chunk, weight, ignore_index, use_amp):
    """One chunk of tied LM head + cross-entropy (sum of token NLLs)."""
    with autocast_ctx(use_amp):
        logits = F.linear(h_chunk, weight)
    return F.cross_entropy(
        logits, y_chunk, ignore_index=ignore_index, reduction="sum"
    )


def chunked_lm_head_ce_sum(model, hidden, targets, chunk_size, ignore_index=-100,
                           use_amp=False):
    """Sum of token NLLs through the tied LM head without full [B*T, V] logits.

    Full-logits path allocates `[B*T, V]` logits plus a same-sized softmax/
    backward buffer (for seq=2048, V=32768, fp32 that is ~268 MB x 2-3).
    With `chunk_size > 0`, the flatten(B*T) dimension is split into chunks and
    each chunk's LM-head + CE is checkpointed: on backward only one chunk of
    logits is materialised at a time, so peak memory is O(chunk_size * V)
    instead of O(B*T*V).  `chunk_size <= 0` selects the legacy full-logits path.
    """
    B, T, D = hidden.shape
    h = hidden.reshape(-1, D)
    y = targets.reshape(-1)
    weight = unwrap(model).lm_head.weight
    if chunk_size <= 0 or h.shape[0] <= chunk_size:
        return _lm_head_ce_chunk(h, y, weight, ignore_index, use_amp)
    total = None
    for start in range(0, h.shape[0], chunk_size):
        loss_c = torch.utils.checkpoint.checkpoint(
            _lm_head_ce_chunk,
            h[start:start + chunk_size],
            y[start:start + chunk_size],
            weight,
            ignore_index,
            use_amp,
            use_reentrant=False,
        )
        total = loss_c if total is None else total + loss_c
    return total


def chunked_lm_head_ce(model, hidden, targets, chunk_size, ignore_index=-100,
                       use_amp=False):
    """Mean cross-entropy over non-ignored tokens (matches F.cross_entropy)."""
    loss_sum = chunked_lm_head_ce_sum(
        model, hidden, targets, chunk_size, ignore_index, use_amp
    )
    n_valid = int((targets.reshape(-1) != ignore_index).sum().item())
    return loss_sum / max(n_valid, 1)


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


# ---------------------------------------------------------------------------
# FSDP (ZeRO-3 style sharding) -- required for 1.5B/9B: DDP replicates
# weights+grads+AdamW state on every rank (~16 B/param/rank => 22.5 GB per GPU
# at 1.5B, 137-142 GB at 9B, which does not fit any single accelerator).
# FSDP shards all three across ranks; per-rank steady state is
# ~16 B/param/world_size, and rank-local CPU RAM offload is available.
# ---------------------------------------------------------------------------

FSDP_SHARDING_STRATEGIES = {
    "full": "FULL_SHARD",          # ZeRO-3: shard params, grads, optimizer state
    "grad_op": "SHARD_GRAD_OP",    # ZeRO-2: shard grads+optimizer, replicate params
    "hybrid": "HYBRID_SHARD",      # shard within a node, replicate across nodes
}
FSDP_SHARD_DIR = "fsdp_shards"
FSDP_FORMAT = "fsdp"


def _fsdp_imports():
    try:
        import torch.distributed.fsdp as _fsdp
        from torch.distributed.fsdp import (
            BackwardPrefetch,
            CPUOffload,
            FullyShardedDataParallel,
            MixedPrecision,
            ShardingStrategy,
        )
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        import torch.distributed.checkpoint as _dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_state_dict,
            set_state_dict,
        )
    except ImportError as exc:  # pragma: no cover - torch build without FSDP
        raise RuntimeError(
            f"--fsdp requires a torch build with FSDP support: {exc}"
        ) from exc
    strategies = {
        "full": _fsdp.ShardingStrategy.FULL_SHARD,
        "grad_op": _fsdp.ShardingStrategy.SHARD_GRAD_OP,
        "hybrid": _fsdp.ShardingStrategy.HYBRID_SHARD,
    }
    return {
        "fsdp": FullyShardedDataParallel,
        "strategies": strategies,
        "auto_wrap": transformer_auto_wrap_policy,
        "cpu_offload": CPUOffload,
        "mixed_precision": MixedPrecision,
        "backward_prefetch": BackwardPrefetch,
        "dcp": _dcp,
        "state_dict_options": StateDictOptions,
        "get_model_state_dict": get_model_state_dict,
        "get_state_dict": get_state_dict,
        "set_state_dict": set_state_dict,
    }


def build_fsdp_model(model, args, device, use_cuda, use_amp):
    """Wrap TechCoreLM with FSDP; each transformer Layer becomes a shard unit."""
    if not use_cuda:
        raise RuntimeError("--fsdp requires CUDA GPUs (torch FSDP has no CPU path)")
    api = _fsdp_imports()
    wrap_policy = functools.partial(
        api["auto_wrap"], transformer_layer_cls={Layer}
    )
    kwargs = dict(
        auto_wrap_policy=wrap_policy,
        sharding_strategy=api["strategies"][args.fsdp_sharding],
        use_orig_params=True,
        sync_module_states=True,
        limit_all_gathers=True,
        backward_prefetch=api["backward_prefetch"].BACKWARD_PRE,
    )
    if use_cuda:
        kwargs["device_id"] = torch.device(device)
    if args.fsdp_cpu_offload:
        kwargs["cpu_offload"] = api["cpu_offload"](offload_params=True)
    if use_amp:
        # fp16 compute on sharded params; fp32 gradient reduction for the scaler.
        kwargs["mixed_precision"] = api["mixed_precision"](
            param_dtype=torch.float16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float16,
        )
    return api["fsdp"](model, **kwargs)


def validate_fsdp_checkpoint_meta(meta, args, model_config, warmup, use_cuda,
                                  use_amp):
    """Validate FSDP checkpoint.pt metadata (weights live in fsdp_shards/)."""
    if not isinstance(meta, dict):
        raise RuntimeError("checkpoint root must be a dict")
    if int(meta.get("format_version", -1)) != CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError(
            f"unsupported checkpoint format_version={meta.get('format_version')!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}"
        )
    if meta.get("format") != FSDP_FORMAT:
        raise RuntimeError(
            f"checkpoint format={meta.get('format')!r} is not an FSDP checkpoint "
            f"({FSDP_FORMAT!r}); use a non-FSDP run to resume a single-file checkpoint"
        )
    required = ("mode", "step", "config", "args", "warmup", "use_cuda",
                "use_amp", "rng", "sampler", "data")
    missing = [k for k in required if k not in meta]
    if missing:
        raise RuntimeError(f"checkpoint is missing required fields: {missing}")
    if meta.get("mode") != args.mode:
        raise RuntimeError(
            f"checkpoint mode mismatch: checkpoint={meta.get('mode')!r}, "
            f"current={args.mode!r}"
        )
    if meta.get("config") != model_config:
        raise RuntimeError("checkpoint model config mismatch")
    if bool(meta.get("use_cuda")) != bool(use_cuda):
        raise RuntimeError(
            f"checkpoint device kind mismatch: use_cuda={meta.get('use_cuda')}"
        )
    if bool(meta.get("use_amp")) != bool(use_amp):
        raise RuntimeError(f"checkpoint AMP mismatch: {meta.get('use_amp')}")
    if int(meta.get("warmup", -1)) != int(warmup):
        raise RuntimeError(f"checkpoint warmup mismatch: {meta.get('warmup')}")
    saved_args = meta.get("args")
    if not isinstance(saved_args, dict):
        raise RuntimeError("checkpoint args must be a dict")
    mismatches = []
    for name in RESUME_MUST_MATCH_ARGS:
        if name not in saved_args:
            mismatches.append(f"{name}: missing in checkpoint")
            continue
        current = getattr(args, name, None)
        if saved_args.get(name) != current:
            mismatches.append(
                f"{name}: checkpoint={saved_args.get(name)!r}, current={current!r}"
            )
    if mismatches:
        raise RuntimeError("checkpoint incompatible with resume args: " + "; ".join(mismatches))
    changed_allowed = [
        name for name in RESUME_ALLOWED_CHANGE_ARGS
        if name in saved_args and saved_args.get(name) != getattr(args, name, None)
    ]
    if changed_allowed:
        print(f"[resume] allowed args changed: {', '.join(changed_allowed)}", flush=True)


def save_fsdp_checkpoint(out_dir, model, optimizer, step, config, args, *,
                         scaler=None, batcher=None, use_cuda=False, use_amp=False,
                         warmup=0, data_meta=None):
    """Sharded checkpoint: weights/optimizer via DCP (all ranks) + small meta.

    Nothing is gathered to rank 0: a 9B fp32 state is ~110-150 GB and must
    never be materialized on one GPU. The layout is out_dir/fsdp_shards/ (DCP
    files, written to a tmp dir then atomically swapped) plus a small
    checkpoint.pt with args/config/RNG/sampler/scaler for exact resume.
    """
    api = _fsdp_imports()
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    shards_tmp = os.path.join(out_dir, FSDP_SHARD_DIR + ".tmp")
    shards_final = os.path.join(out_dir, FSDP_SHARD_DIR)
    if rank == 0:
        if os.path.exists(shards_tmp):
            shutil.rmtree(shards_tmp)
        if os.path.exists(shards_final):
            prev = shards_final + ".prev"
            if os.path.exists(prev):
                shutil.rmtree(prev)
            os.replace(shards_final, prev)
    torch.distributed.barrier()
    os.makedirs(out_dir, exist_ok=True)
    msd, osd_ = api["get_state_dict"](model, optimizers=optimizer)
    api["dcp"].save(
        {"model": msd, "optim": osd_}, checkpoint_id=shards_tmp,
    )
    torch.distributed.barrier()
    if rank == 0:
        os.replace(shards_tmp, shards_final)
        meta = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "format": FSDP_FORMAT,
            "world_size": world,
            "mode": args.mode,
            "model": None,
            "optimizer": None,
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
        path = os.path.join(out_dir, "checkpoint.pt")
        directory, tmp = _temp_path_for(path)
        try:
            torch.save(meta, tmp)
            _fsync_file(tmp)
            if os.path.exists(path):
                os.replace(path, checkpoint_backup_path(path))
            os.replace(tmp, path)
            _fsync_dir(directory)
        except BaseException:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise
        print(f"[ckpt] {shards_final} + {path} (step {step}; FSDP sharded)", flush=True)
    torch.distributed.barrier()


def load_fsdp_checkpoint(out_dir, model, optimizer):
    """Load a sharded FSDP checkpoint into model+optimizer on every rank."""
    api = _fsdp_imports()
    shards = os.path.join(out_dir, FSDP_SHARD_DIR)
    if not os.path.isdir(shards):
        raise RuntimeError(
            f"FSDP resume requires {shards} (DCP shard files); got no such directory"
        )
    msd, osd_ = api["get_state_dict"](model, optimizers=optimizer)
    state = {"model": msd, "optim": osd_}
    api["dcp"].load(state, checkpoint_id=shards)
    api["set_state_dict"](
        model, optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optim"],
    )


def export_fsdp_full_state_dict(model):
    """All-rank gather of the full model state dict; rank 0 returns it, others None."""
    api = _fsdp_imports()
    rank = torch.distributed.get_rank()
    options = api["state_dict_options"](
        full_state_dict=True, cpu_offload=True, broadcast_from_rank0=False,
    )
    sd = api["get_model_state_dict"](model, options=options)
    return sd if rank == 0 else None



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
    # Toggle train/eval on the underlying module; run the forward through the
    # outer wrapper (DDP/FSDP) so wrapper hooks see every forward.
    inner = unwrap(model)
    was_training = inner.training
    inner.eval()
    try:
        with torch.no_grad():
            while True:
                batch = vb.next_batch()
                if batch is None:
                    break
                xb, yb = batch
                xb = xb.to(device)
                yb = yb.to(device)
                loss_sum = model(
                    xb, yb, args.lm_chunk_size, ignore_index=-100,
                    use_amp=False, reduction="sum",
                )
                total_nll += float(loss_sum.item())
                total_tokens += int((yb.reshape(-1) != -100).sum().item())
                windows += 1
    finally:
        if was_training:
            inner.train()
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
    ap.add_argument(
        "--lm-chunk-size", type=int, default=DEFAULT_LM_CHUNK_SIZE,
        help="flatten(B*T) token chunk size for tied LM head + cross-entropy "
             "(0 = legacy full-logits path; smaller = less peak memory)",
    )
    ap.add_argument(
        "--native-gqa", action="store_true",
        help="use SDPA native GQA (torch>=2.5) to avoid materialising expanded K/V",
    )
    ap.add_argument(
        "--fsdp", action="store_true",
        help="Fully Sharded Data Parallel (ZeRO-3): shard params+grads+optimizer "
             "state across ranks; required for 1.5B/9B configs (DDP replicates "
             "~16 B/param/rank)",
    )
    ap.add_argument(
        "--fsdp-sharding", choices=sorted(FSDP_SHARDING_STRATEGIES), default="full",
        help="full=ZeRO-3 (everything sharded), grad_op=ZeRO-2, hybrid=shard per "
             "node / replicate across nodes",
    )
    ap.add_argument(
        "--fsdp-cpu-offload", action="store_true",
        help="offload FSDP param/optimizer shards to CPU RAM between uses "
             "(CPU RAM offload, not NVMe per-step offload)",
    )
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
            f"grad_checkpoint={args.grad_checkpoint} lm_chunk_size={args.lm_chunk_size} "
            f"native_gqa={args.native_gqa and _SDPA_SUPPORTS_GQA} "
            f"fsdp={args.fsdp}/{args.fsdp_sharding}",
            flush=True,
        )
        print(
            f"model: d_model={cfg['d_model']} n_layers={cfg['n_layers']} "
            f"n_heads={cfg['n_heads']} n_kv_heads={cfg['n_kv_heads']} d_ff={cfg['d_ff']} "
            f"vocab={VOCAB_SIZE} max_seq_len={max_seq_len}",
            flush=True,
        )

    model = TechCoreLM(
        cfg, grad_checkpoint=args.grad_checkpoint, native_gqa=args.native_gqa
    ).to(device)
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"parameters: {n_params:,} ({n_params / 1e6:.2f} M)", flush=True)

    fsdp_mode = bool(distributed and args.fsdp and use_cuda)
    if args.fsdp and not fsdp_mode:
        if rank == 0:
            print(
                "[warn] --fsdp requires CUDA GPUs and a multi-rank launch "
                "(torch FSDP has no CPU path); continuing with DDP/single-process",
                flush=True,
            )
    if fsdp_mode:
        if rank == 0:
            print(
                f"fsdp: sharding={args.fsdp_sharding} cpu_offload={args.fsdp_cpu_offload} "
                "(params+grads+optimizer state sharded across ranks)",
                flush=True,
            )
        model = build_fsdp_model(model, args, device, use_cuda, use_amp)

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
    adamw_kwargs = dict(lr=args.lr, betas=(0.9, 0.95))
    fused_adamw = False
    optimizer = None
    # fused AdamW operates on contiguous tensors; keep it off FSDP's sharded
    # param views (foreach is the FSDP-recommended implementation).
    if use_cuda and not fsdp_mode:
        try:
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay, "weight_decay": args.weight_decay},
                    {"params": no_decay, "weight_decay": 0.0},
                ],
                fused=True,
                **adamw_kwargs,
            )
            fused_adamw = True
        except (TypeError, RuntimeError):
            # Older torch / unsupported CUDA device: fall back to foreach AdamW.
            optimizer = None
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": args.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            **adamw_kwargs,
        )
    if rank == 0:
        print(f"optimizer: AdamW fused={fused_adamw}", flush=True)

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
        if fsdp_mode:
            resume_dir = (
                args.resume if os.path.isdir(args.resume)
                else os.path.dirname(os.path.abspath(args.resume))
            )
            meta = load_checkpoint_file(
                os.path.join(resume_dir, "checkpoint.pt"), map_location="cpu"
            )
            validate_fsdp_checkpoint_meta(
                meta, args, model_config, warmup, use_cuda, use_amp
            )
            load_fsdp_checkpoint(resume_dir, model, optimizer)
            validate_checkpoint_data(meta, data_meta)
            if meta.get("scaler") is not None:
                scaler.load_state_dict(meta["scaler"])
            if meta.get("sampler") is not None:
                batcher.load_state_dict(meta["sampler"])
            restore_rng_state(meta["rng"], use_cuda)
            start_step = int(meta.get("step", 0))
            del meta
            if rank == 0:
                print(f"resumed from {resume_dir} (fsdp) at step {start_step}", flush=True)
        else:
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

    ddp_model = None
    if distributed and not fsdp_mode:
        # gradient_as_bucket_view=True avoids duplicating DDP grad buffers.
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if use_cuda else None,
            gradient_as_bucket_view=True,
        )
    # Forward/`no_sync()` must go through the wrapper (DDP/FSDP) so wrapper
    # hooks fire; with no distributed parallelism the bare module is used.
    parallel_model = model if fsdp_mode else ddp_model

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
        do_validate = bool(
            (rank == 0 or fsdp_mode) and args.eval_every > 0 and v3_val_available
        )
    else:
        do_validate = bool(
            (rank == 0 or fsdp_mode) and args.eval_every > 0 and (
                args.val_train_bin if args.mode == "pretrain"
                else (args.val_sft_tokens_bin and args.val_sft_mask_bin)
            )
        )
    while step < args.max_steps:
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(args.grad_accum):
            xb, yb = batcher.next_batch()
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            # One all-reduce per optimizer step instead of per microbatch
            # (DDP no_sync / FSDP no_sync defer reduction to the last microbatch).
            sync_ctx = (
                parallel_model.no_sync()
                if parallel_model is not None and micro < args.grad_accum - 1
                else contextlib.nullcontext()
            )
            with sync_ctx:
                run_model = parallel_model if parallel_model is not None else model
                loss = run_model(
                    xb, yb, args.lm_chunk_size,
                    ignore_index=-100, use_amp=use_amp, reduction="mean",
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
            # Under FSDP every rank must run the forward (param all-gathers are
            # collective); results are deterministic, rank 0 records them.
            val_rec = evaluate_validation(model, args, device, step=step, v3_split=v3_split)
            if val_rec is not None and rank == 0:
                append_val_metrics(args.out, val_rec)
                print(
                    f"[val] step {step}: loss {val_rec['val_loss']:.4f} "
                    f"ppl {val_rec['val_ppl']:.2f} bpt {val_rec['bits_per_token']:.4f} "
                    f"tokens {val_rec['target_tokens']}",
                    flush=True,
                )
        if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps:
            if fsdp_mode:
                save_fsdp_checkpoint(
                    args.out, model, optimizer, step, model_config, args,
                    scaler=scaler, batcher=batcher, use_cuda=use_cuda,
                    use_amp=use_amp, warmup=warmup, data_meta=data_meta,
                )
            elif rank == 0:
                save_checkpoint(
                    os.path.join(args.out, "checkpoint.pt"), model, optimizer, step,
                    model_config, args, scaler=scaler, batcher=batcher,
                    use_cuda=use_cuda, use_amp=use_amp, warmup=warmup,
                    data_meta=data_meta,
                )

    if fsdp_mode:
        save_fsdp_checkpoint(
            args.out, model, optimizer, step, model_config, args,
            scaler=scaler, batcher=batcher, use_cuda=use_cuda,
            use_amp=use_amp, warmup=warmup, data_meta=data_meta,
        )
        # Collective full-state-dict gather; only rank 0 gets the tensors.
        fsd = export_fsdp_full_state_dict(model)
        if rank == 0:
            save_artifacts_from_state_dict(fsd, model_config, args.out, step)
            print(
                f"done: steps {start_step}->{step}, last loss {last_loss:.4f}, "
                f"total {time.time() - t_start:.1f}s",
                flush=True,
            )
        torch.distributed.barrier()
    else:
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
