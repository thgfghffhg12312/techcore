#!/usr/bin/env python3
"""Analytic memory budget & launch-config advisor for TechCore training.

Pure Python (no torch / GPU required).  Estimates persistent state and the two
dominant variable costs -- the tied LM head logits and transformer activations
-- and recommends trainer flags that avoid the memory bottleneck.

These are *analytic upper-bound estimates*, not GPU measurements.  Real numbers
must be confirmed by the TH-09 Kaggle GPU benchmark on the target device.

Examples:
  python trainer/memory_budget.py
  python trainer/memory_budget.py --config 50m --seq-len 2048 --batch-size 4 \\
      --world-size 2 --vram-gb 16
  python trainer/memory_budget.py --config 600m --seq-len 4096 --batch-size 1 \\
      --world-size 8 --vram-gb 40
"""
from __future__ import annotations

import argparse
import json
import math

VOCAB_SIZE = 32768
CONFIGS = {
    "micro": {"d_model": 128, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
              "d_ff": 256, "max_seq_len": 1024},
    "50m": {"d_model": 512, "n_layers": 8, "n_heads": 8, "n_kv_heads": 2,
            "d_ff": 1408, "max_seq_len": 2048},
    "600m": {"d_model": 1536, "n_layers": 22, "n_heads": 24, "n_kv_heads": 4,
             "d_ff": 4096, "max_seq_len": 4096},
    # Target scaling configs (marked estimated*: defined by this table only;
    # trainer/train.py has no such configs yet -- they are the 1.5B / 9B runs
    # that DDP cannot fit because it replicates ~16 B/param on every GPU).
    "1.5b*": {"d_model": 2048, "n_layers": 32, "n_heads": 32, "n_kv_heads": 8,
              "d_ff": 5632, "max_seq_len": 4096},
    "9b*": {"d_model": 4096, "n_layers": 48, "n_heads": 64, "n_kv_heads": 8,
            "d_ff": 12288, "max_seq_len": 4096},
}

GB = 1024 ** 3
MB = 1024 ** 2


def param_count(cfg):
    """Exact parameter count (tied embeddings, no biases except RMSNorm)."""
    d = cfg["d_model"]
    kv_dim = cfg["n_kv_heads"] * (d // cfg["n_heads"])
    per_layer = 2 * d + 2 * d * d + 2 * d * kv_dim + 3 * d * cfg["d_ff"]
    return VOCAB_SIZE * d + cfg["n_layers"] * per_layer + d


def bytes_per_param_ddp():
    """Replicated fp32 AdamW training state per rank (no ZeRO/FSDP)."""
    return {
        "weights_fp32": 4,
        "grads_fp32": 4,
        "adam_m": 4,
        "adam_v": 4,
    }


def largest_unit_params(cfg):
    """Largest FSDP shard unit: one transformer layer vs root (embed+lm_head)."""
    d = cfg["d_model"]
    kv_dim = cfg["n_kv_heads"] * (d // cfg["n_heads"])
    per_layer = 2 * d + 2 * d * d + 2 * d * kv_dim + 3 * d * cfg["d_ff"]
    root = 2 * VOCAB_SIZE * d + d
    return max(per_layer, root)


def state_bytes_per_rank(p, world_size=1, sharding="ddp", amp=True):
    """Persistent optimizer/weight state per rank for a sharding mode.

    ddp: full fp32 weights+grads+AdamW m/v replicated on every rank (16 B/param).
    fsdp: all three sharded across world_size ranks (16 B/param / world).
    fsdp-cpu-offload: same shards live in CPU RAM; GPU keeps only transients.
    """
    total = 16 * p
    if sharding == "ddp":
        return total, 0
    if world_size < 1:
        world_size = 1
    shard = total // world_size
    if sharding == "fsdp":
        return shard, 0
    if sharding == "fsdp-cpu-offload":
        return 0, shard  # GPU resident, CPU RAM
    raise ValueError(f"unknown sharding mode: {sharding!r}")


def allgather_transient_bytes(cfg, amp=True):
    """Transient fp16 bytes for one FSDP unit all-gathered during forward.

    With FULL_SHARD, at any moment at most one layer unit (plus the root unit
    holding embed+lm_head) is materialized in param_dtype.
    """
    dtype = 2 if amp else 4
    return largest_unit_params(cfg) * dtype + (2 * VOCAB_SIZE * cfg["d_model"]) * dtype


def logits_peak_bytes(tokens, dtype_bytes=4, chunk_size=0):
    """Peak bytes held by tied LM head + CE for `tokens` positions.

    Full path: logits + fp32 log_softmax/CE workspace + grad_logits.
    Chunked path: same multiplier over `min(tokens, chunk_size)` positions
    because each chunk's CE is checkpointed (recomputed on backward).
    """
    active = tokens if chunk_size <= 0 else min(tokens, chunk_size)
    # fp16 autocast: 2B logits + 4B fp32 CE workspace + 2B grad = 8B/vocab
    # fp32: 4B + 4B + 4B = 12B/vocab
    multiplier = (2 * dtype_bytes + 4) if dtype_bytes == 2 else (3 * dtype_bytes)
    return active * VOCAB_SIZE * multiplier


def activation_peak_bytes(cfg, tokens, grad_checkpoint, dtype_bytes=2,
                          attention_workspace=True):
    """Rough activation memory for one microbatch (SDPA-flash assumed)."""
    d = cfg["d_model"]
    kv_dim = cfg["n_kv_heads"] * (d // cfg["n_heads"])
    d_ff = cfg["d_ff"]
    # Saved per layer: ln1 out, q, k, v, attn out, ln2 out, w1, w3 outputs.
    per_elem = 4 * d + 2 * kv_dim + 2 * d_ff
    per_layer = tokens * per_elem * dtype_bytes
    if grad_checkpoint:
        # Only layer inputs are kept; one layer's activations are recomputed.
        return cfg["n_layers"] * tokens * d * dtype_bytes + per_layer
    total = cfg["n_layers"] * per_layer
    if attention_workspace:
        # Worst case: one layer's flash-attention scratch + softcap buffers.
        total += tokens * d * 4 * dtype_bytes
    return total


def estimate(config="50m", seq_len=2048, batch_size=1, grad_accum=1,
             world_size=1, lm_chunk_size=512, grad_checkpoint=False,
             amp=True, native_gqa=False, vram_gb=None, sharding="ddp"):
    cfg = CONFIGS[config]
    p = param_count(cfg)
    state_bytes, offloaded_bytes = state_bytes_per_rank(
        p, world_size, sharding=sharding, amp=amp
    )
    tokens = seq_len * batch_size
    dtype_bytes = 2 if amp else 4
    logits_full = logits_peak_bytes(tokens, dtype_bytes=dtype_bytes, chunk_size=0)
    logits_chunked = logits_peak_bytes(tokens, dtype_bytes=dtype_bytes,
                                       chunk_size=lm_chunk_size)
    act_no_ckpt = activation_peak_bytes(cfg, tokens, False, dtype_bytes)
    act_ckpt = activation_peak_bytes(cfg, tokens, True, dtype_bytes)
    act = act_ckpt if grad_checkpoint else act_no_ckpt
    logits = logits_chunked if lm_chunk_size > 0 else logits_full
    transient = allgather_transient_bytes(cfg, amp=amp) if sharding != "ddp" else 0

    # CUDA caching allocator + cuBLAS workspaces + fragments: ~15% headroom.
    peak = (state_bytes + act + logits + transient) * 1.15
    eff_tokens_per_step = tokens * grad_accum * world_size
    return {
        "config": config,
        "params": p,
        "sharding": sharding,
        "state_gb": round(state_bytes / GB, 3),
        "cpu_offload_ram_gb": round(offloaded_bytes / GB, 3),
        "allgather_transient_gb": round(transient / GB, 3),
        "state_mb_per_param": 16,
        "logits_full_gb": round(logits_full / GB, 3),
        "logits_with_chunk_gb": round(logits_chunked / GB, 3),
        "activations_no_ckpt_gb": round(act_no_ckpt / GB, 3),
        "activations_ckpt_gb": round(act_ckpt / GB, 3),
        "estimated_peak_gb": round(peak / GB, 3),
        "effective_tokens_per_step": eff_tokens_per_step,
        "fits_vram": (None if vram_gb is None else peak / GB <= vram_gb),
        "needs_replication_sharding": world_size > 1 and peak / GB > (vram_gb or 1e9) * 0.8,
        "note": "analytic estimate, not a GPU measurement; confirm with TH-09 benchmark",
    }


def recommend(config="50m", seq_len=2048, batch_size=1, world_size=1,
              vram_gb=16, amp=True, target_utilization=0.75, lm_chunk_size=512):
    """Suggest trainer flags for the largest safe config on a given GPU.

    Considers DDP first; when the replicated state alone breaks the VRAM
    budget it escalates to FSDP sharding and then to CPU-RAM offload
    (per project constraint: CPU RAM offload is acceptable, NVMe per-step
    optimizer offload is not).
    """
    cfg = CONFIGS[config]
    p = param_count(cfg)
    dtype_bytes = 2 if amp else 4
    ddp_state = p * sum(bytes_per_param_ddp().values())
    flags = []
    notes = []
    sharding = "ddp"

    if ddp_state > vram_gb * GB * target_utilization:
        # DDP cannot hold the state; escalate to sharding.
        if world_size <= 1:
            return {
                "flags": ["--fsdp  # requires --nproc_per_node>=2"],
                "feasible": False,
                "reason": (
                    f"DDP replicates {ddp_state / GB:.1f} GB of fp32 weights+grads+"
                    f"AdamW state per rank, which exceeds the {vram_gb:.0f} GB "
                    "budget on its own; single-GPU training of this config needs "
                    "CPU-RAM offload or a bigger accelerator"
                ),
            }
        sharding = "fsdp"
        flags.append("--fsdp")
        if world_size > 8:
            flags.append("--fsdp-sharding hybrid")
            notes.append("hybrid shards within a node and replicates across nodes")

    shard_state, offload_ram = state_bytes_per_rank(
        p, world_size, sharding=sharding, amp=amp
    )
    transient = allgather_transient_bytes(cfg, amp=amp) if sharding != "ddp" else 0
    budget = vram_gb * GB * target_utilization - shard_state - transient

    if sharding == "fsdp" and budget <= 0:
        # Still too big: offload shards to CPU RAM (not NVMe).
        sharding = "fsdp-cpu-offload"
        flags.append("--fsdp-cpu-offload")
        shard_state, offload_ram = state_bytes_per_rank(
            p, world_size, sharding=sharding, amp=amp
        )
        budget = vram_gb * GB * target_utilization - transient
        notes.append(
            f"optimizer/weight shards offloaded to CPU RAM: "
            f"{offload_ram / GB:.1f} GB host memory required per rank "
            "(per-step NVMe offload is rejected by project constraints)"
        )

    # Start with the widest chunk that keeps logits <= 64 MB.
    bytes_per_tok = VOCAB_SIZE * (2 * dtype_bytes + 4 if dtype_bytes == 2 else 3 * dtype_bytes)
    chunk = max(32, min(512, 64 * MB // bytes_per_tok))
    while logits_peak_bytes(seq_len * batch_size, dtype_bytes, chunk) > budget * 0.35 and chunk > 32:
        chunk //= 2
    flags.append(f"--lm-chunk-size {chunk}")
    if cfg["n_heads"] > cfg["n_kv_heads"]:
        flags.append("--native-gqa")
    act = activation_peak_bytes(cfg, seq_len * batch_size, False, dtype_bytes)
    logits = logits_peak_bytes(seq_len * batch_size, dtype_bytes, chunk)
    if (act + logits) * 1.15 > budget:
        flags.append("--grad-checkpoint")
        act = activation_peak_bytes(cfg, seq_len * batch_size, True, dtype_bytes)
        notes.append("activation checkpointing trades ~25-35% compute for O(L) activation memory")
    feasible = (act + logits) * 1.15 <= budget
    if not feasible:
        flags.append("--batch-size 1")
        flags.append("--grad-accum >= 4")
        notes.append("reduce microbatch and compensate with --grad-accum")
        if sharding == "ddp" and world_size > 1:
            notes.append("if still tight, shard optimizer states across GPUs (FSDP/ZeRO)")
    if world_size > 1:
        notes.append("no_sync() already performs one all-reduce per optimizer step")
    return {
        "flags": flags,
        "feasible": feasible,
        "sharding": sharding,
        "state_gb_per_rank": round(shard_state / GB, 3),
        "cpu_offload_ram_gb": round(offload_ram / GB, 3),
        "lm_chunk_bytes_per_vocab": bytes_per_tok,
        "estimated_variable_gb": round((act + logits) * 1.15 / GB, 3),
        "budget_for_variable_gb": round(budget / GB, 3),
        "notes": notes,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", choices=sorted(CONFIGS))
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--lm-chunk-size", type=int, default=512)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="no AMP (fp32 activations/logits)")
    ap.add_argument("--native-gqa", action="store_true")
    ap.add_argument("--sharding", choices=["ddp", "fsdp", "fsdp-cpu-offload"],
                    default="ddp", help="state sharding mode (fsdp = ZeRO-3)")
    ap.add_argument("--vram-gb", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.config:
        seq_len = args.seq_len or CONFIGS[args.config]["max_seq_len"]
        est = estimate(
            args.config, seq_len, args.batch_size, args.grad_accum,
            args.world_size, args.lm_chunk_size, args.grad_checkpoint,
            amp=not args.fp32, native_gqa=args.native_gqa, vram_gb=args.vram_gb,
            sharding=args.sharding,
        )
        rec = recommend(
            args.config, seq_len, args.batch_size, args.world_size,
            vram_gb=args.vram_gb or 16, amp=not args.fp32,
            lm_chunk_size=args.lm_chunk_size,
        )
        out = {"estimate": est, "recommendation": rec}
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"config={args.config} seq={seq_len} batch={args.batch_size} "
                  f"grad_accum={args.grad_accum} world={args.world_size} "
                  f"sharding={args.sharding}")
            print(f"params={est['params']:,} | state/rank={est['state_gb']:.2f} GB "
                  f"({'DDP replicated, 16 B/param' if args.sharding == 'ddp' else 'sharded'})"
                  + (f" | CPU RAM={est['cpu_offload_ram_gb']:.2f} GB"
                     if est["cpu_offload_ram_gb"] else ""))
            print(f"logits: full={est['logits_full_gb']:.2f} GB -> "
                  f"chunked({args.lm_chunk_size})={est['logits_with_chunk_gb']:.2f} GB")
            print(f"activations: no_ckpt={est['activations_no_ckpt_gb']:.2f} GB, "
                  f"ckpt={est['activations_ckpt_gb']:.2f} GB")
            print(f"estimated peak VRAM={est['estimated_peak_gb']:.2f} GB")
            print("recommended flags: " + " ".join(rec["flags"]))
            for n in rec["notes"]:
                print("  note: " + n)
            print("  " + est["note"])
        return

    scenarios = [
        ("micro", 256, 2, 1, 1, "ddp"),
        ("50m", 512, 4, 1, 1, "ddp"),
        ("50m", 2048, 1, 4, 1, "ddp"),
        ("50m", 2048, 2, 2, 2, "ddp"),
        ("600m", 2048, 1, 8, 4, "ddp"),
        ("600m", 4096, 1, 8, 8, "ddp"),
        ("1.5b*", 4096, 1, 8, 4, "ddp"),
        ("1.5b*", 4096, 1, 8, 4, "fsdp"),
        ("1.5b*", 4096, 1, 8, 8, "fsdp"),
        ("9b*", 4096, 1, 8, 8, "ddp"),
        ("9b*", 4096, 1, 8, 8, "fsdp"),
        ("9b*", 4096, 1, 16, 16, "fsdp"),
        ("9b*", 4096, 1, 8, 8, "fsdp-cpu-offload"),
    ]
    print("TechCore analytic memory budget (AMP fp16, chunk=512, grad_checkpoint)")
    print(f"{'cfg':<6}{'seq':>6}{'mb':>4}{'ga':>4}{'gpu':>5}  {'sharding':<16}"
          f"{'params':>14}{'state/rank':>12}{'CPU RAM':>9}{'peak GB':>10}")
    for cfg, seq, mb, ga, w, sh in scenarios:
        e = estimate(cfg, seq, mb, ga, w, 512, grad_checkpoint=True, amp=True,
                     sharding=sh)
        print(f"{cfg:<6}{seq:>6}{mb:>4}{ga:>4}{w:>5}  {sh:<16}"
              f"{e['params']:>14,}{e['state_gb']:>10.2f}G"
              f"{e['cpu_offload_ram_gb']:>8.2f}G{e['estimated_peak_gb']:>10.2f}")
    print("\nEstimates only; confirm on GPU via TH-09 benchmark.")


if __name__ == "__main__":
    main()
