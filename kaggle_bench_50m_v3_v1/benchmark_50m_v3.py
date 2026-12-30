#!/usr/bin/env python3
"""TechCore 50M V3 — free Kaggle training-step benchmark (TH-09 direction).

BENCHMARK_ONLY.  This script measures 50M training-step throughput and memory
for pretrain/SFT on **synthetic** batches (`BENCHMARK_ONLY_SYNTHETIC_NOT_TRAINING_DATA`).
It never starts a training run, never reads or writes V3 corpus/bins, never
downloads anything and spends nothing (`cloud_spend_usd=0`).

Scope is deliberately partial: it implements only a B2-style training-step
benchmark (pretrain/SFT, seq_len 512/2048, micro_batch 1/2/4/8, effective
tokens/step 16384 pretrain / 4096 SFT, fp16 AMP on CUDA + short fp32 reference).
It is not the full Task04 B1-B5 benchmark and is not production evidence.
Results are for owner TH-09 review only; the script never approves a budget.

Local verification profile:
  python benchmark_50m_v3.py --profile local_cpu_smoke --device cpu --out OUT
Kaggle quick profile (default):
  python benchmark_50m_v3.py            # writes /kaggle/working/benchmark_50m_v3/
The same code is embedded in benchmark_50m_v3_kaggle.ipynb.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"numpy is required: {exc}")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.utils.checkpoint
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"torch is required: {exc}")

# ---------------------------------------------------------------------------
# Model definition — verbatim copy of trainer/train.py (50M config contract).
# Local preflight verifies parameter count and forward parity against
# trainer/train.py.  Do not silently change values here.
# ---------------------------------------------------------------------------
CONFIGS = {
    "50m": {"d_model": 512, "n_layers": 8, "n_heads": 8, "n_kv_heads": 2,
            "d_ff": 1408, "max_seq_len": 2048},
}
VOCAB_SIZE = 32768
ROPE_THETA = 100000.0
EPS = 1e-5
EXPECTED_50M_PARAMS = 39_330_304


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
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
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(h).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=2)
            v = v.repeat_interleave(self.n_groups, dim=2)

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
        self.lm_head.weight = self.embed_tokens.weight
        self._init_weights()

        head_dim = d // cfg["n_heads"]
        inv_freq = ROPE_THETA ** (-2.0 * torch.arange(head_dim // 2, dtype=torch.float32) / head_dim)
        positions = torch.arange(cfg["max_seq_len"], dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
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
# Profiles / constants
# ---------------------------------------------------------------------------
PROFILES: Dict[str, Dict[str, Any]] = {
    "local_cpu_smoke": {
        "modes": ["pretrain", "sft"],
        "seq_lens": [32],
        "micro_batches": [1],
        "target_tokens_per_step": {"pretrain": 32, "sft": 32},
        "warmup_steps": 1,
        "measured_steps": 1,
        "repeats": 1,
        "include_fp32_reference": False,
    },
    "kaggle_quick": {
        "modes": ["pretrain", "sft"],
        "seq_lens": [512, 2048],
        "micro_batches": [1, 2, 4, 8],
        "target_tokens_per_step": {"pretrain": 16384, "sft": 4096},
        "warmup_steps": 5,
        "measured_steps": 20,
        "repeats": 1,
        "include_fp32_reference": True,
    },
    "kaggle_full": {
        "modes": ["pretrain", "sft"],
        "seq_lens": [512, 2048],
        "micro_batches": [1, 2, 4, 8],
        "target_tokens_per_step": {"pretrain": 16384, "sft": 4096},
        "warmup_steps": 20,
        "measured_steps": 100,
        "repeats": 3,
        "include_fp32_reference": True,
    },
}

# Reference token plans from TH-09 audit (projection examples only; NOT approved).
TH09_REFERENCE_PLANS = {
    "minimal": {"pretrain_tokens": 32_770_000, "sft_tokens": 46_940_000},
    "balanced": {"pretrain_tokens": 100_000_000, "sft_tokens": 93_880_000},
    "extended": {"pretrain_tokens": 786_610_000, "sft_tokens": 140_820_000},
}
FREE_KAGGLE_SESSION_HOURS = 12.0
FREE_KAGGLE_WEEKLY_HOURS = 30.0
PROJECTION_UTILIZATION_FACTOR = 0.75  # reserve for eval/checkpoint/startup/overhead; heuristic only
BENCHMARK_ONLY_MARKER = "BENCHMARK_ONLY_SYNTHETIC_NOT_TRAINING_DATA"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(msg, flush=True)


def _mem_to_gb(value: Any) -> Optional[float]:
    if not isinstance(value, (int, float)):
        return None
    return round(float(value) / (1024.0 ** 3), 4)


def collect_environment(device: torch.device) -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "selected_device": str(device),
        "device_type": device.type,
        "kaggle_working_exists": os.path.isdir("/kaggle/working"),
        "kaggle_env_present": bool(
            os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE")
        ),
        "cloud_spend_usd": 0,
        "provider": "free-local-CPU-smoke" if device.type == "cpu" else "free-Kaggle-GPU",
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            env["gpu"] = {
                "name": props.name,
                "total_memory_bytes": int(props.total_memory),
                "total_memory_gb": _mem_to_gb(int(props.total_memory)),
                "major": int(props.major),
                "minor": int(props.minor),
                "multi_processor_count": int(props.multi_processor_count),
                "device_count": int(torch.cuda.device_count()),
                "device_index": 0,
            }
        except Exception as exc:
            env["gpu"] = {"error": str(exc)}
        try:
            out = subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=10
            )
            env["nvidia_smi"] = (out.stdout or out.stderr or "").strip()[:4000]
        except Exception as exc:
            env["nvidia_smi"] = f"unavailable: {exc}"
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        env["ram_total_gb"] = _mem_to_gb(int(vm.total))
        env["ram_available_gb"] = _mem_to_gb(int(vm.available))
    except Exception:
        env["ram_total_gb"] = None
        env["ram_available_gb"] = None
    return env


def make_synthetic_pool(
    mode: str, seq_len: int, micro_batch: int, pool_size: int, seed: int
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Synthetic token windows; NEVER real training data."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    pool: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(max(1, pool_size)):
        tokens = torch.randint(
            0, VOCAB_SIZE, (micro_batch, seq_len + 1), generator=gen, dtype=torch.int64
        )
        x = tokens[:, :seq_len].contiguous()
        y = tokens[:, 1:].contiguous()
        if mode == "sft":
            mask = torch.zeros((micro_batch, seq_len), dtype=torch.bool)
            mask[:, max(0, seq_len // 2):] = True
            drop = torch.rand((micro_batch, seq_len), generator=gen) < 0.25
            mask = mask & ~drop
            mask[:, -1] = True  # guarantee at least one valid target
            y = torch.where(mask, y, torch.full_like(y, -100))
        pool.append((x, y))
    return pool


def autocast_ctx(use_amp: bool):
    if not use_amp:
        return _nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def make_scaler(use_amp: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=3e-4,
        betas=(0.9, 0.95),
    )


def _pct(values: List[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def run_config(
    *,
    mode: str,
    seq_len: int,
    micro_batch: int,
    grad_accum: int,
    device: torch.device,
    use_amp: bool,
    warmup_steps: int,
    measured_steps: int,
    seed: int,
    label: str,
) -> Dict[str, Any]:
    """Run one benchmark config with a fresh model; never a training run."""
    cfg = dict(CONFIGS["50m"])
    tokens_per_step = int(seq_len) * int(micro_batch) * int(grad_accum)
    result: Dict[str, Any] = {
        "label": label,
        "mode": mode,
        "seq_len": int(seq_len),
        "micro_batch": int(micro_batch),
        "grad_accum": int(grad_accum),
        "effective_tokens_per_step": tokens_per_step,
        "precision": "fp16_amp" if use_amp else "fp32",
        "grad_checkpoint": False,
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measured_steps),
        "seed": int(seed),
        "model_params": None,
        "params_match_expected_50m": False,
        "benchmark_only": True,
        "training_data": BENCHMARK_ONLY_MARKER,
        "training_run": False,
        "status": "OK",
        "peak_vram_allocated_gb": None,
        "peak_vram_reserved_gb": None,
    }
    model = None
    optimizer = None
    scaler = None
    pool: List[Tuple[torch.Tensor, torch.Tensor]] = []
    phase = "init"
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        phase = "model_init"
        model = TechCoreLM(cfg, grad_checkpoint=False).to(device)
        params = sum(p.numel() for p in model.parameters())
        result["model_params"] = int(params)
        result["params_match_expected_50m"] = int(params) == EXPECTED_50M_PARAMS
        optimizer = _build_optimizer(model)
        scaler = make_scaler(use_amp)
        phase = "batch_pool_init"
        pool = make_synthetic_pool(mode, seq_len, micro_batch, max(2, grad_accum), seed + 1009)
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        def do_step(step_i: int) -> float:
            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            for ga in range(grad_accum):
                xb_cpu, yb_cpu = pool[ga % len(pool)]
                xb = xb_cpu.to(device, non_blocking=(device.type == "cuda"))
                yb = yb_cpu.to(device, non_blocking=(device.type == "cuda"))
                with autocast_ctx(use_amp):
                    logits = model(xb)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        yb.reshape(-1),
                        ignore_index=-100,
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at warmup/step {step_i}")
                if use_amp:
                    scaler.scale(loss / float(grad_accum)).backward()
                else:
                    (loss / float(grad_accum)).backward()
                loss_total += float(loss.item()) / float(grad_accum)
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            return loss_total

        phase = "warmup"
        warmup_t0 = time.perf_counter()
        last_loss = float("nan")
        for i in range(max(0, warmup_steps)):
            last_loss = do_step(i)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        warmup_elapsed = time.perf_counter() - warmup_t0
        phase = "measured"
        measured_t0 = time.perf_counter()
        step_times: List[float] = []
        losses: List[float] = []
        for i in range(max(1, measured_steps)):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            last_loss = do_step(warmup_steps + i)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            step_times.append(dt)
            losses.append(last_loss)
        measured_elapsed = time.perf_counter() - measured_t0
        median_s = statistics.median(step_times)
        mean_s = statistics.fmean(step_times)
        p90_s = _pct(step_times, 0.90)
        p95_s = _pct(step_times, 0.95)
        tokens_per_s = tokens_per_step / max(median_s, 1e-12)
        result.update({
            "warmup_elapsed_s": round(warmup_elapsed, 4),
            "measured_elapsed_s": round(measured_elapsed, 4),
            "step_time_includes_host_device_sync": True,
            "step_time_ms": {
                "median": round(median_s * 1000.0, 3),
                "mean": round(mean_s * 1000.0, 3),
                "p90": round(p90_s * 1000.0, 3),
                "p95": round(p95_s * 1000.0, 3),
                "min": round(min(step_times) * 1000.0, 3),
                "max": round(max(step_times) * 1000.0, 3),
            },
            "tokens_per_second": round(tokens_per_s, 2),
            "effective_tokens_per_second": round(tokens_per_s, 2),
            "examples_per_second": round(float(micro_batch * grad_accum) / max(median_s, 1e-12), 3),
            "loss_first": round(float(losses[0]), 6),
            "loss_last": round(float(losses[-1]), 6),
            "loss_finite": bool(all(math.isfinite(x) for x in losses)),
        })
    except Exception as exc:
        is_oom = "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"
        result["status"] = "OOM" if is_oom else "ERROR"
        result["error"] = f"{exc.__class__.__name__}: {exc}"
        result["error_phase"] = phase
        result["traceback_tail"] = traceback.format_exc()[-2000:]
    finally:
        # Capture peak VRAM even for OOM/init failures (best effort).
        if device.type == "cuda":
            try:
                result["peak_vram_allocated_gb"] = _mem_to_gb(torch.cuda.max_memory_allocated(device))
                result["peak_vram_reserved_gb"] = _mem_to_gb(torch.cuda.max_memory_reserved(device))
            except Exception:
                pass
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        try:
            del optimizer
        except Exception:
            pass
        try:
            del model
        except Exception:
            pass
    return result


def _build_runs(profile: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    runs: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for mode in profile["modes"]:
        target = int(profile["target_tokens_per_step"][mode])
        for seq_len in profile["seq_lens"]:
            for mb in profile["micro_batches"]:
                per_micro = int(seq_len) * int(mb)
                grad_accum = target // per_micro
                if grad_accum < 1:
                    skipped.append({
                        "mode": mode, "seq_len": seq_len, "micro_batch": mb,
                        "reason": "target_effective_tokens_less_than_one_micro_batch",
                        "target_tokens_per_step": target, "micro_tokens": per_micro,
                    })
                    continue
                effective = per_micro * grad_accum
                runs.append({
                    "label": f"{mode}_seq{seq_len}_mb{mb}_ga{grad_accum}",
                    "mode": mode, "seq_len": int(seq_len), "micro_batch": int(mb),
                    "grad_accum": int(grad_accum), "effective_tokens_per_step": int(effective),
                    "target_tokens_per_step": target,
                    "effective_target_matched": effective == target,
                })
    return runs, skipped


def compute_projections(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Conservative heuristic hours for TH-09 reference plans (NEVER a budget).

    Withholds projections if the seq_len=2048 matrix is incomplete, uses the
    minimum (not median) tokens/s across OK configs and an explicit 25%
    reserve for eval/checkpoint/startup overhead.  Session counts are computed
    per stage (pretrain and SFT are separate runs).
    """
    seq2048_runs = [r for r in runs if int(r.get("seq_len", 0)) == 2048]
    failed_seq2048 = [r for r in seq2048_runs if r.get("status") != "OK"]
    by_mode: Dict[str, List[Dict[str, Any]]] = {"pretrain": [], "sft": []}
    for r in seq2048_runs:
        if r.get("status") == "OK":
            by_mode.setdefault(str(r.get("mode")), []).append(r)
    out: Dict[str, Any] = {
        "method": (
            "conservative hours estimate: minimum tokens/s across OK seq_len=2048 configs "
            f"and utilization factor {PROJECTION_UTILIZATION_FACTOR}; per-stage 12h session counts; "
            "gross compute + reserve only; excludes eval/checkpoint/data/startup/interruptions; NOT authorization"
        ),
        "estimation_basis": {
            "tokens_per_second_aggregation": "min",
            "utilization_factor": PROJECTION_UTILIZATION_FACTOR,
            "reserve_note": "25% reserve added to raw compute hours for eval/checkpoint/startup/overhead; heuristic only",
            "session_rule": "ceil(stage_hours_with_reserve / 12h) per stage; pretrain and SFT are separate runs",
        },
        "reference_plans": TH09_REFERENCE_PLANS,
        "platform_assumptions": {
            "free_kaggle_session_hours": FREE_KAGGLE_SESSION_HOURS,
            "free_kaggle_weekly_quota_hours": FREE_KAGGLE_WEEKLY_HOURS,
            "note": "Public free-Kaggle limits used only for a heuristic comparison; verify current platform limits. Not an owner-approved budget.",
        },
        "matrix_complete": False,
        "failed_seq2048_runs": [
            {"label": r.get("label"), "status": r.get("status"), "error": str(r.get("error", ""))[:300]}
            for r in failed_seq2048
        ],
        "warnings": [],
        "per_mode_seq2048_tps": {},
        "plans": {},
        "skipped_reason": None,
    }
    non_ok_any = [r for r in runs if r.get("status") != "OK"]
    if non_ok_any:
        out["warnings"].append(
            f"{len(non_ok_any)}/{len(runs)} benchmark runs are non-OK: "
            + ", ".join(f"{r.get('label')}={r.get('status')}" for r in non_ok_any[:10])
        )
    if not seq2048_runs:
        out["skipped_reason"] = (
            "seq_len=2048 metrics unavailable (profile without seq_len=2048; "
            "local CPU smoke does not project)"
        )
        return out
    if failed_seq2048:
        out["skipped_reason"] = (
            f"seq_len=2048 matrix incomplete: {len(failed_seq2048)}/{len(seq2048_runs)} runs non-OK "
            f"({', '.join(str(r.get('label')) for r in failed_seq2048[:8])}); projections withheld"
        )
        return out
    missing_modes = [m for m in ("pretrain", "sft") if not by_mode.get(m)]
    if missing_modes:
        out["skipped_reason"] = f"seq_len=2048 OK metrics missing for mode(s): {', '.join(missing_modes)}"
        return out

    expected_tps: Dict[str, float] = {}
    for mode in ("pretrain", "sft"):
        vals = [float(r["tokens_per_second"]) for r in by_mode[mode] if r.get("tokens_per_second")]
        if not vals:
            out["skipped_reason"] = f"no OK seq_len=2048 tokens/s metrics for {mode}"
            return out
        min_tps = min(vals)
        out["per_mode_seq2048_tps"][mode] = {
            "min": round(min_tps, 2),
            "median": round(statistics.median(vals), 2),
            "max": round(max(vals), 2),
            "runs_ok": len(vals),
            "aggregation_used": "min",
        }
        expected_tps[mode] = min_tps
    out["matrix_complete"] = True
    verdicts: Dict[str, str] = {}
    for plan_name, plan in TH09_REFERENCE_PLANS.items():
        pre_raw_h = plan["pretrain_tokens"] / expected_tps["pretrain"] / 3600.0
        sft_raw_h = plan["sft_tokens"] / expected_tps["sft"] / 3600.0
        pre_adj_h = pre_raw_h / PROJECTION_UTILIZATION_FACTOR
        sft_adj_h = sft_raw_h / PROJECTION_UTILIZATION_FACTOR
        total_adj_h = pre_adj_h + sft_adj_h
        pre_sessions = int(math.ceil(pre_adj_h / FREE_KAGGLE_SESSION_HOURS)) if pre_adj_h > 0 else 0
        sft_sessions = int(math.ceil(sft_adj_h / FREE_KAGGLE_SESSION_HOURS)) if sft_adj_h > 0 else 0
        total_sessions = pre_sessions + sft_sessions
        if total_adj_h <= FREE_KAGGLE_SESSION_HOURS:
            verdict = "WITHIN_12H_CONSERVATIVE_ESTIMATE_WITH_RESERVE"
        elif total_adj_h <= FREE_KAGGLE_WEEKLY_HOURS:
            verdict = "WITHIN_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE"
        else:
            verdict = "EXCEEDS_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE"
        verdicts[plan_name] = verdict
        out["plans"][plan_name] = {
            "pretrain_tokens": plan["pretrain_tokens"],
            "sft_tokens": plan["sft_tokens"],
            "pretrain_tps_used_min": round(expected_tps["pretrain"], 2),
            "sft_tps_used_min": round(expected_tps["sft"], 2),
            "pretrain_raw_compute_hours": round(pre_raw_h, 3),
            "sft_raw_compute_hours": round(sft_raw_h, 3),
            "total_raw_compute_hours": round(pre_raw_h + sft_raw_h, 3),
            "pretrain_hours_with_reserve": round(pre_adj_h, 3),
            "sft_hours_with_reserve": round(sft_adj_h, 3),
            "total_hours_with_reserve": round(total_adj_h, 3),
            "pretrain_sessions_12h": pre_sessions,
            "sft_sessions_12h": sft_sessions,
            "total_sessions_12h": total_sessions,
            "fit_verdict_heuristic": verdict,
            "is_budget_or_approval": False,
        }
    out["verdicts"] = verdicts
    out["notes"] = [
        "Hours are conservative heuristic estimates (min tokens/s + 25% reserve), not a budget or authorization.",
        "Sessions are counted per stage (pretrain and SFT separately); both stages may fit in one 12h session only if total_hours_with_reserve <= 12.",
        "Measured step time includes H2D copies, Python overhead and host-device synchronizations from per-microbatch loss/finite checks; not pure GPU compute.",
        "Only a single GPU (cuda:0, world_size=1) is measured; DDP/2xT4 projections are out of scope.",
    ]
    return out


def _md_cell(value: Any, limit: int = 240) -> str:
    s = str(value).replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return s[:limit]


def _fmt_report_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    a = lines.append
    env = report["environment"]
    gpu = env.get("gpu")
    if isinstance(gpu, dict) and gpu.get("error"):
        gpu_line = f"ошибка: {gpu['error']}"
    elif isinstance(gpu, dict):
        gpu_line = str(gpu.get("name", "неизвестно"))
    elif isinstance(gpu, str):
        gpu_line = gpu
    else:
        gpu_line = "нет (CPU)"
    a("# TechCore 50M V3 — Kaggle/локальный benchmark (B2 training-step, BENCHMARK_ONLY)")
    a("")
    a(f"- **Статус:** `{report['status']}`")
    a(f"- **Профиль:** `{report['profile']}`; устройство: `{env['selected_device']}`; torch `{env['torch']}`")
    a(f"- **GPU:** {_md_cell(gpu_line)}")
    a(f"- **Benchmark-only:** `{report['benchmark_only']}`; training_run=`{report['training_run']}`; data=`{report['training_data']}`; cloud_spend_usd={report['cloud_spend_usd']}")
    a(f"- **Параметры 50M:** {report['model']['params']} (ожидается {EXPECTED_50M_PARAMS}, match={report['model']['params_match_expected_50m']})")
    rs = report.get("run_summary", {})
    a(
        f"- **Запуски:** OK {rs.get('runs_ok')}/{rs.get('runs_total')}; OOM {rs.get('runs_oom')}; "
        f"ERROR {rs.get('runs_error')}; fp32 reference expected={rs.get('fp32_reference_expected')}, ok={rs.get('fp32_reference_ok')}"
    )
    a("")
    a("> Это не обучение и не разрешение на обучение. Числовые лимиты/бюджет TH-09 не утверждены; отчёт предназначен для решения владельца.")
    a("")
    a("## Результаты по конфигурациям")
    a("")
    a("| mode | seq | mb | ga | eff tok/step | step ms (median) | tok/s | peak VRAM GB | loss finite | status |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for r in report["runs"]:
        if r.get("status") == "OK":
            st = r["step_time_ms"]["median"]
            tps = r["tokens_per_second"]
            vram = r.get("peak_vram_allocated_gb")
            a(f"| {r['mode']} | {r['seq_len']} | {r['micro_batch']} | {r['grad_accum']} | {r['effective_tokens_per_step']} | {st} | {tps} | {vram if vram is not None else 'n/a'} | {r['loss_finite']} | {r['status']} |")
        else:
            err = _md_cell(f"{r.get('status')}: {r.get('error', '')}")
            a(f"| {r['mode']} | {r['seq_len']} | {r['micro_batch']} | {r['grad_accum']} | {r['effective_tokens_per_step']} | — | — | {r.get('peak_vram_allocated_gb') if r.get('peak_vram_allocated_gb') is not None else 'n/a'} | — | {err} |")
    if report.get("skipped_configs"):
        a("")
        a("Пропущено: " + "; ".join(
            f"{s['mode']} seq{s['seq_len']} mb{s['micro_batch']} ({s['reason']})" for s in report["skipped_configs"]
        ))
    if report.get("warnings"):
        a("")
        a("## Предупреждения")
        for w in report["warnings"]:
            a(f"- {_md_cell(w, 500)}")
    a("")
    fp = report.get("fp32_reference", [])
    fsum = report.get("fp32_reference_summary", {})
    if fp or fsum.get("expected"):
        a("## fp32 short reference (только finite-loss sanity, НЕ numerical parity)")
        a("")
        if not fp:
            a("- Reference не выполнялся (например, нет CUDA или отключён флагом).")
        for r in fp:
            if r.get("status") == "OK":
                a(f"- `{r['label']}`: OK, loss_last={r.get('loss_last')}, finite={r.get('loss_finite')}, precision={r.get('precision')}; в проектном смысле только sanity.")
            else:
                a(f"- `{r['label']}`: {r.get('status')}: {_md_cell(r.get('error', ''))}")
        a("")
    a("## Проекция на планы TH-09 (консервативная оценка, НЕ бюджет)")
    a("")
    proj = report["projections"]
    if proj.get("warnings"):
        for w in proj["warnings"]:
            a(f"- Внимание: {_md_cell(w, 500)}")
        a("")
    if proj.get("plans"):
        a("| plan | pretrain raw h | sft raw h | total raw h | total h (+25% резерв) | сессии 12ч (pre+sft) | эвристика |")
        a("|---|---:|---:|---:|---:|---:|---|")
        for name, p in proj["plans"].items():
            a(
                f"| {name} | {p['pretrain_raw_compute_hours']} | {p['sft_raw_compute_hours']} | "
                f"{p['total_raw_compute_hours']} | {p['total_hours_with_reserve']} | "
                f"{p['total_sessions_12h']} ({p['pretrain_sessions_12h']}+{p['sft_sessions_12h']}) | "
                f"{p['fit_verdict_heuristic']} |"
            )
        a("")
        a(
            f"Метод: `{proj['method']}`. Резерв: {proj.get('estimation_basis', {}).get('reserve_note', '')}. "
            f"Допущения платформы: {proj['platform_assumptions']['free_kaggle_session_hours']} ч/сессия, "
            f"{proj['platform_assumptions']['free_kaggle_weekly_quota_hours']} ч/неделя "
            "(проверить актуальные лимиты Kaggle; это не бюджет владельца)."
        )
        for n in proj.get("notes", []):
            a(f"- {_md_cell(n, 500)}")
    else:
        a(f"Проекция не рассчитана: {_md_cell(proj.get('skipped_reason'))}")
    a("")
    a("## Ограничения")
    for x in report.get("limitations", []):
        a(f"- {x}")
    a("")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    default_profile = os.environ.get("TECHCORE_BENCH_PROFILE", "kaggle_quick")
    default_out = os.environ.get("TECHCORE_BENCH_OUT")
    if not default_out:
        default_out = "/kaggle/working/benchmark_50m_v3" if os.path.isdir("/kaggle/working") else str(Path.cwd() / "benchmark_50m_v3_out")
    ap = argparse.ArgumentParser(description="TechCore 50M V3 BENCHMARK_ONLY training-step benchmark")
    ap.add_argument("--profile", default=default_profile, choices=sorted(PROFILES.keys()))
    ap.add_argument("--device", default=os.environ.get("TECHCORE_BENCH_DEVICE", "auto"), choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=default_out)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--measured", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--no-fp32-reference", action="store_true")
    ap.add_argument(
        "--allow-cpu-heavy", action="store_true",
        help="Разрешить kaggle_quick/kaggle_full на CPU (очень медленно; только для отладки)",
    )
    args = ap.parse_args(argv)

    profile = dict(PROFILES[args.profile])
    if args.warmup is not None:
        profile["warmup_steps"] = max(0, int(args.warmup))
    if args.measured is not None:
        profile["measured_steps"] = max(1, int(args.measured))
    if args.repeats is not None:
        profile["repeats"] = max(1, int(args.repeats))
    if args.no_fp32_reference:
        profile["include_fp32_reference"] = False

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            log("ERROR: --device cuda requested but CUDA is not available")
            return 2
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    use_amp = device.type == "cuda"
    if device.type == "cpu" and args.profile != "local_cpu_smoke" and not args.allow_cpu_heavy:
        log(
            f"ERROR: profile={args.profile} requires CUDA GPU; CPU fallback would be extremely slow. "
            "Use --profile local_cpu_smoke for CPU checks or pass --allow-cpu-heavy explicitly to override."
        )
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment(device)
    log(f"[bench] profile={args.profile} device={device} torch={torch.__version__} cuda={env['cuda_available']}")
    log(f"[bench] out={out_dir}")

    cfg = dict(CONFIGS["50m"])
    torch.manual_seed(args.seed)
    probe_model = TechCoreLM(cfg).to("cpu")
    model_params = sum(p.numel() for p in probe_model.parameters())
    del probe_model
    log(f"[bench] 50M params={model_params:,} expected={EXPECTED_50M_PARAMS:,} match={model_params == EXPECTED_50M_PARAMS}")

    planned_runs, skipped = _build_runs(profile)
    runs: List[Dict[str, Any]] = []
    log(f"[bench] planned configs={len(planned_runs)} repeats={profile['repeats']} skipped={len(skipped)}")
    for idx, spec in enumerate(planned_runs):
        for rep in range(int(profile["repeats"])):
            seed = int(args.seed) + idx * 10 + rep
            label = spec["label"] if int(profile["repeats"]) == 1 else f"{spec['label']}_rep{rep}"
            log(f"[bench] ({idx + 1}/{len(planned_runs)} rep {rep + 1}/{profile['repeats']}) {label} ...")
            r = run_config(
                mode=spec["mode"], seq_len=spec["seq_len"], micro_batch=spec["micro_batch"],
                grad_accum=spec["grad_accum"], device=device, use_amp=use_amp,
                warmup_steps=int(profile["warmup_steps"]),
                measured_steps=int(profile["measured_steps"]),
                seed=seed, label=label,
            )
            r["repeat"] = rep
            r["target_tokens_per_step"] = spec["target_tokens_per_step"]
            r["effective_target_matched"] = spec["effective_target_matched"]
            runs.append(r)
            if r["status"] == "OK":
                log(
                    f"[bench]   OK median={r['step_time_ms']['median']}ms tok/s={r['tokens_per_second']} "
                    f"vram={r.get('peak_vram_allocated_gb')}GB loss={r['loss_last']}"
                )
            else:
                log(f"[bench]   {r['status']}: {r.get('error', '')}")

    fp32_reference: List[Dict[str, Any]] = []
    fp32_expected = bool(profile.get("include_fp32_reference") and device.type == "cuda")
    warnings: List[str] = []
    if profile.get("include_fp32_reference") and device.type != "cuda":
        warnings.append("fp32 reference requested but skipped because device is not CUDA")
    if fp32_expected:
        log("[bench] fp32 short reference (pretrain seq512 mb1 ga1, 2 steps; finite-loss sanity only) ...")
        fp32_reference.append(run_config(
            mode="pretrain", seq_len=512, micro_batch=1, grad_accum=1,
            device=device, use_amp=False, warmup_steps=1,
            measured_steps=min(2, int(profile["measured_steps"])),
            seed=int(args.seed) + 99999, label="fp32_reference_pretrain_seq512_mb1",
        ))
    fp32_reference_ok: Optional[bool] = None
    if fp32_expected:
        fp32_reference_ok = bool(fp32_reference) and all(r.get("status") == "OK" for r in fp32_reference)
        if not fp32_reference_ok:
            warnings.append("fp32 short reference did not finish OK: " + "; ".join(
                f"{r.get('label')}={r.get('status')}: {str(r.get('error', ''))[:160]}" for r in fp32_reference
            ))

    runs_total = len(runs)
    runs_ok = sum(1 for r in runs if r.get("status") == "OK")
    runs_oom = sum(1 for r in runs if r.get("status") == "OOM")
    runs_error = sum(1 for r in runs if r.get("status") not in ("OK", "OOM"))
    all_runs_ok = runs_total > 0 and runs_ok == runs_total
    non_ok_runs = [r for r in runs if r.get("status") != "OK"]
    if non_ok_runs:
        warnings.append(
            f"{len(non_ok_runs)}/{runs_total} benchmark runs non-OK: "
            + ", ".join(f"{r.get('label')}={r.get('status')}" for r in non_ok_runs[:10])
        )
    if args.profile != "kaggle_full":
        warnings.append(
            f"Profile {args.profile} is not the full Task04 B2 protocol "
            "(requires 20 warmup + 100 measured and 3 independent processes)"
        )
    if int(profile["repeats"]) > 1:
        warnings.append("Repeats run sequentially in one process with fresh model/seed; Task04 B2 independent-process repeats are NOT implemented")
    env_gpu = env.get("gpu")
    if device.type == "cuda" and isinstance(env_gpu, dict) and int(env_gpu.get("device_count") or 0) > 1:
        warnings.append(
            f"Only cuda:0 (world_size=1) is measured; {env_gpu.get('device_count')} GPUs visible; DDP/multi-GPU not measured"
        )

    projections = compute_projections(runs)
    if not all_runs_ok:
        warnings.append("Benchmark matrix is incomplete/non-OK; see run_summary and projections.skipped_reason")
    if device.type == "cpu":
        status = "LOCAL_CPU_SMOKE_ONLY" if (all_runs_ok and fp32_reference_ok in (None, True)) else "FAILED"
    else:
        if all_runs_ok and fp32_reference_ok in (None, True):
            status = "COMPLETED_AWAITING_OWNER_REVIEW"
        elif runs_ok > 0:
            status = "COMPLETED_WITH_ERRORS"
        else:
            status = "FAILED"

    report: Dict[str, Any] = {
        "schema": "techcore.kaggle_training_step_benchmark.v2",
        "scope": "B2_TRAINING_STEP_ONLY_PARTIAL_NOT_FULL_TASK04_B1_B5",
        "status": status,
        "profile": args.profile,
        "created_utc": utc_now(),
        "benchmark_only": True,
        "training_run": False,
        "training_data": BENCHMARK_ONLY_MARKER,
        "production_evidence_eligible": False,
        "cloud_spend_usd": 0,
        "gpu_benchmark_attempted": device.type == "cuda",
        "gpu_benchmark_runs": 1 if (device.type == "cuda" and status == "COMPLETED_AWAITING_OWNER_REVIEW") else 0,
        "training_runs": 0,
        "single_gpu_only": True,
        "world_size": 1,
        "environment": env,
        "model": {
            "config": "50m",
            "config_values": cfg,
            "vocab_size": VOCAB_SIZE,
            "expected_params": EXPECTED_50M_PARAMS,
            "params": int(model_params),
            "params_match_expected_50m": int(model_params) == EXPECTED_50M_PARAMS,
            "model_source": "verbatim copy of trainer/train.py TechCoreLM/Layer/RMSNorm/apply_rope; local preflight checks parity",
        },
        "parameters": {
            "seq_lens": profile["seq_lens"],
            "micro_batches": profile["micro_batches"],
            "target_tokens_per_step": profile["target_tokens_per_step"],
            "warmup_steps": profile["warmup_steps"],
            "measured_steps": profile["measured_steps"],
            "repeats": profile["repeats"],
            "grad_checkpoint": False,
            "optimizer": "AdamW lr=3e-4 betas=(0.9,0.95) wd=0.1 (same grouping as trainer/train.py)",
            "amp": "fp16 autocast + GradScaler on CUDA; fp32 on CPU",
            "step_time_includes_host_device_sync": True,
        },
        "runs": runs,
        "run_summary": {
            "planned_configs": len(planned_runs),
            "repeats": int(profile["repeats"]),
            "runs_planned": len(planned_runs) * int(profile["repeats"]),
            "runs_total": runs_total,
            "runs_ok": runs_ok,
            "runs_oom": runs_oom,
            "runs_error": runs_error,
            "all_runs_ok": all_runs_ok,
            "skipped_configs": len(skipped),
            "fp32_reference_expected": fp32_expected,
            "fp32_reference_ok": fp32_reference_ok,
            "matrix_complete_for_projections": bool(projections.get("matrix_complete")),
        },
        "warnings": warnings,
        "fp32_reference": fp32_reference,
        "fp32_reference_summary": {
            "expected": fp32_expected,
            "performed": bool(fp32_reference),
            "ok": fp32_reference_ok,
            "purpose": "short fp32 finite-loss sanity run only; NOT numerical parity against AMP/fp16",
        },
        "skipped_configs": skipped,
        "projections": projections,
        "owner_thresholds": None,
        "owner_approval": "NOT_GRANTED_BY_BENCHMARK; TH-09 numeric parameters/budget remain pending owner decision",
        "limitations": [
            "Only B2-style training-step throughput/memory is measured; B1 inference/parity, B3 checkpoint/resume/storage, B4 eval harness, B5 failure paths are not covered.",
            "Batches are synthetic BENCHMARK_ONLY tokens, not V3 data and not real training data; data-loader/storage effects are not measured.",
            "grad_checkpoint=False only; fp32 reference is a single short finite-loss sanity run on CUDA, not a numerical-parity check against AMP.",
            "kaggle_quick uses 5 warmup + 20 measured, 1 repeat; kaggle_full uses 20 warmup + 100 measured, 3 repeats but all repeats still run sequentially in one process. Task04 B2 requires 3 independent processes.",
            "Only a single GPU (cuda:0, world_size=1) is measured; DDP/2xT4 is not measured, and projections refer to 1 GPU only.",
            "Step timing includes H2D copies, Python overhead and host-device synchronizations caused by per-microbatch loss/finite checks; it is not pure GPU compute time.",
            "Local CPU smoke is only a correctness check; its throughput is NOT representative of Kaggle GPU or training time. Heavy profiles on CPU are refused unless --allow-cpu-heavy is passed explicitly.",
            "Projection uses minimum tokens/s across OK seq_len=2048 configs, a 0.75 utilization factor (25% reserve) and per-stage 12h session counts, with TH-09 audit reference token plans; it is a conservative heuristic, not a budget, and still excludes full eval, checkpoint/storage, validation, data/tokenization and interruptions.",
            "If any seq_len=2048 run is non-OK, projections are withheld instead of reporting optimistic FITS verdicts.",
            "Free-Kaggle limits (12h/session, 30h/week) are heuristic platform assumptions, not owner-approved budget; verify current Kaggle terms.",
            "Report is not production evidence and does not authorize training, GPU rental, TH-09 approval, Gate closure or OD-12 activation.",
        ],
    }
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = out_dir / "benchmark_report.md"
    md_path.write_text(_fmt_report_md(report), encoding="utf-8")
    log(f"[bench] wrote {report_path}")
    log(f"[bench] wrote {md_path}")
    log(f"[bench] status={status} runs_ok={runs_ok}/{runs_total} oom={runs_oom} error={runs_error}")
    for w in warnings:
        log(f"[bench] warning: {w}")
    if projections.get("plans"):
        for name, p in projections["plans"].items():
            log(
                f"[bench] projection {name}: total_with_reserve={p['total_hours_with_reserve']}h "
                f"sessions={p['total_sessions_12h']} -> {p['fit_verdict_heuristic']}"
            )
    return 0 if status in ("LOCAL_CPU_SMOKE_ONLY", "COMPLETED_AWAITING_OWNER_REVIEW") else 1


if __name__ == "__main__":
    raise SystemExit(main())
