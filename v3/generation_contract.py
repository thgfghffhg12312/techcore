#!/usr/bin/env python3
"""Canonical V3 generation/EOS contract and metrics (pure Python, no runtime).

Implements the normative rules from ``TECHCORE_GENERATION_EOS_CONTRACT.md``
(``techcore.generation.v1``) as a new versioned module:

* EOS (id 0) is included in ``generated_token_ids`` only when the model emitted
  it; it must be the final token and only allowed with ``stop_reason=eos``;
* ``completion_tokens`` counts generated non-EOS tokens;
* ``decoding_steps`` equals ``len(generated_token_ids)`` in the normal flow;
* ``ended_with_eos`` is true iff ``stop_reason == "eos"``;
* timeout/error/cancel/guard never add EOS and never count as EOS success;
* numeric thresholds are NOT defined here; metrics return counts/N + Wilson CI.

Legacy V1/V2/Rust/HTTP code is untouched; this module is for V3 preparation and
``VERIFICATION_REQUIRED`` contract tests only.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

EOS_ID = 0
STOP_REASONS = (
    "eos",
    "max_new_tokens",
    "max_seq_len",
    "guard_repetition",
    "guard_loop",
    "guard_other",
    "timeout",
    "error",
    "cancelled",
)
OPERATIONAL_FAILURES = ("timeout", "error", "cancelled")
GUARD_REASONS = ("guard_repetition", "guard_loop", "guard_other")
TRUNCATION_REASONS = ("max_new_tokens", "max_seq_len")


class GenerationContractError(ValueError):
    """Explicit validation error for a non-canonical generation record."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"[{code}] {message}")


def validate_generation_record(record: Dict[str, Any],
                               eos_id: int = EOS_ID) -> Dict[str, Any]:
    """Validate and normalize one generation record (fail-closed)."""
    if not isinstance(record, dict):
        raise GenerationContractError("NOT_OBJECT", "record must be a dict")
    required = (
        "generated_token_ids", "stop_reason", "ended_with_eos",
        "completion_tokens", "decoding_steps",
    )
    missing = [k for k in required if k not in record]
    if missing:
        raise GenerationContractError(
            "MISSING_FIELDS", f"missing required fields: {missing}"
        )
    ids = record["generated_token_ids"]
    if not isinstance(ids, list) or any(
        not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in ids
    ):
        raise GenerationContractError(
            "INVALID_TOKEN_IDS", "generated_token_ids must be a list of non-negative ints"
        )
    stop_reason = record["stop_reason"]
    if stop_reason not in STOP_REASONS:
        raise GenerationContractError(
            "INVALID_STOP_REASON",
            f"stop_reason={stop_reason!r} not in {STOP_REASONS}",
        )
    ended = record["ended_with_eos"]
    if not isinstance(ended, bool):
        raise GenerationContractError("INVALID_ENDED_FLAG", "ended_with_eos must be bool")
    completion = record["completion_tokens"]
    steps = record["decoding_steps"]
    if not isinstance(completion, int) or isinstance(completion, bool) or completion < 0:
        raise GenerationContractError(
            "INVALID_COMPLETION_TOKENS", "completion_tokens must be non-negative int"
        )
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise GenerationContractError(
            "INVALID_DECODING_STEPS", "decoding_steps must be non-negative int"
        )

    eos_positions = [i for i, t in enumerate(ids) if t == eos_id]
    if eos_positions:
        if eos_positions != [len(ids) - 1]:
            raise GenerationContractError(
                "EOS_MUST_BE_LAST_ONCE",
                f"eos_id={eos_id} must appear at most once and only as last token; "
                f"positions={eos_positions}",
            )
    has_eos = bool(eos_positions)
    if stop_reason == "eos":
        if not has_eos:
            raise GenerationContractError(
                "EOS_STOP_WITHOUT_EOS_TOKEN",
                "stop_reason='eos' requires the final generated token to be eos_id",
            )
        if not ended:
            raise GenerationContractError(
                "EOS_STOP_FLAG_FALSE", "stop_reason='eos' requires ended_with_eos=True"
            )
    else:
        if has_eos:
            raise GenerationContractError(
                "EOS_TOKEN_WITH_NON_EOS_STOP",
                f"eos token present but stop_reason={stop_reason!r}",
            )
        if ended:
            raise GenerationContractError(
                "ENDED_FLAG_WITHOUT_EOS_STOP",
                f"ended_with_eos=True requires stop_reason='eos', got {stop_reason!r}",
            )
    if len(ids) != steps:
        raise GenerationContractError(
            "DECODING_STEPS_MISMATCH",
            f"decoding_steps={steps} != len(generated_token_ids)={len(ids)}",
        )
    expected_completion = len(ids) - (1 if has_eos else 0)
    if completion != expected_completion:
        raise GenerationContractError(
            "COMPLETION_TOKENS_MISMATCH",
            f"completion_tokens={completion} != non-EOS generated tokens={expected_completion}",
        )
    if stop_reason not in OPERATIONAL_FAILURES and not ids:
        raise GenerationContractError(
            "EMPTY_IDS_FOR_NORMAL_STOP",
            f"stop_reason={stop_reason!r} requires at least one generated token",
        )
    if not ids and stop_reason == "eos":
        # unreachable because eos requires token, kept explicit for clarity
        raise GenerationContractError("EOS_REQUIRES_TOKEN", "eos stop requires token")

    empty = completion == 0
    empty_reason = None
    if empty:
        if stop_reason == "eos":
            empty_reason = "eos_first"
        elif stop_reason == "timeout":
            empty_reason = "timeout_before_token"
        elif stop_reason in ("error", "cancelled"):
            empty_reason = stop_reason
        else:
            # e.g. max_new_tokens=0 should be rejected by request validation; a
            # record with zero generated non-EOS tokens and a length stop is
            # ambiguous and flagged, not silently accepted.
            empty_reason = "empty_length_stop"

    out = dict(record)
    out.update({
        "generated_token_ids": list(ids),
        "ended_with_eos": ended,
        "completion_tokens": completion,
        "decoding_steps": steps,
        "empty_generation": empty,
        "empty_reason": empty_reason,
        "truncated": stop_reason in TRUNCATION_REASONS,
        "guard_triggered": stop_reason in GUARD_REASONS,
        "operational_failure": stop_reason in OPERATIONAL_FAILURES,
    })
    if "manual_premature_eos" in record:
        if stop_reason != "eos":
            out["manual_premature_eos"] = False
        elif record["manual_premature_eos"] not in (True, False):
            raise GenerationContractError(
                "INVALID_MANUAL_PREMATURE", "manual_premature_eos must be bool"
            )
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Optional[List[float]]:
    """Wilson score 95% CI for k/n; returns None when n==0."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid k={k}, n={n}")
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _new_bucket() -> Dict[str, Any]:
    return {
        "n": 0,
        "eos": 0,
        "max_new_tokens": 0,
        "max_seq_len": 0,
        "guard": 0,
        "timeout": 0,
        "error": 0,
        "cancelled": 0,
        "empty": 0,
        "truncated": 0,
        "eos_manual_premature": 0,
        "eos_manual_total": 0,
    }


def _add(bucket: Dict[str, Any], rec: Dict[str, Any]) -> None:
    bucket["n"] += 1
    sr = rec["stop_reason"]
    if sr == "eos":
        bucket["eos"] += 1
        if "manual_premature_eos" in rec:
            bucket["eos_manual_total"] += 1
            if rec["manual_premature_eos"]:
                bucket["eos_manual_premature"] += 1
    elif sr in TRUNCATION_REASONS:
        bucket[sr] += 1
        bucket["truncated"] += 1
    elif sr in GUARD_REASONS:
        bucket["guard"] += 1
    elif sr in ("timeout", "error", "cancelled"):
        bucket[sr] += 1
    if rec["empty_generation"]:
        bucket["empty"] += 1


def _finalize(bucket: Dict[str, Any]) -> Dict[str, Any]:
    n = bucket["n"]
    out = dict(bucket)
    rates = {
        "eos_rate": bucket["eos"],
        "max_new_tokens_rate": bucket["max_new_tokens"],
        "max_seq_len_rate": bucket["max_seq_len"],
        "guard_rate": bucket["guard"],
        "timeout_rate": bucket["timeout"],
        "error_rate": bucket["error"] + bucket["cancelled"],
        "empty_rate": bucket["empty"],
        "truncated_rate": bucket["truncated"],
    }
    for name, k in rates.items():
        out[name] = (k / n) if n else None
        out[name + "_ci95"] = wilson_ci(k, n) if n else None
    out["premature_eos_rate_of_eos"] = (
        bucket["eos_manual_premature"] / bucket["eos_manual_total"]
        if bucket["eos_manual_total"] else None
    )
    out["premature_eos_rate_of_eos_ci95"] = (
        wilson_ci(bucket["eos_manual_premature"], bucket["eos_manual_total"])
        if bucket["eos_manual_total"] else None
    )
    out["premature_eos_unrated_eos"] = (
        bucket["eos"] - bucket["eos_manual_total"]
    )
    out["note"] = (
        "counts/N with 95% Wilson CI; thresholds are NOT defined here "
        "(TH-02/TH-04 remain PENDING_OWNER_APPROVAL)"
    )
    return out


def summarize_generation(records: Iterable[Dict[str, Any]],
                         group_key: Optional[str] = None) -> Dict[str, Any]:
    """Validate records and report counts/N + Wilson CI overall and by group."""
    overall = _new_bucket()
    groups: Dict[Any, Dict[str, Any]] = {}
    for idx, raw in enumerate(records):
        rec = validate_generation_record(raw)
        _add(overall, rec)
        if group_key is not None:
            key = rec.get(group_key, "__missing__")
            _add(groups.setdefault(key, _new_bucket()), rec)
    result: Dict[str, Any] = {"overall": _finalize(overall)}
    if group_key is not None:
        result["by_group"] = {
            str(k): _finalize(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))
        }
        result["group_key"] = group_key
    return result


def repetition_metrics(token_ids: Sequence[int], *,
                       window_ngram: int = 4) -> Dict[str, Any]:
    """Token-level repetition diagnostics (explicit V3 definitions).

    These are V3 diagnostics, NOT asserted equivalent to undocumented V2
    definitions or to Rust word-level 3-gram metrics.
    """
    ids = [int(t) for t in token_ids if int(t) != EOS_ID]
    n = len(ids)
    if n == 0:
        return {
            "n_tokens_excl_eos": 0,
            "unique_token_ratio": None,
            "repeated_ngram_frac": None,
            "ngram_size": int(window_ngram),
            "max_same_token_run": 0,
        }
    unique_ratio = len(set(ids)) / n
    if n >= window_ngram:
        ngrams = [tuple(ids[i:i + window_ngram]) for i in range(n - window_ngram + 1)]
        repeated_frac = 1.0 - len(set(ngrams)) / len(ngrams)
    else:
        repeated_frac = 0.0
    max_run = 1
    run = 1
    for i in range(1, n):
        if ids[i] == ids[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    return {
        "n_tokens_excl_eos": n,
        "unique_token_ratio": unique_ratio,
        "repeated_ngram_frac": repeated_frac,
        "ngram_size": int(window_ngram),
        "max_same_token_run": max_run,
    }


def quality_flags(record: Dict[str, Any], repetition: Optional[Dict[str, Any]] = None,
                  *, max_repeated_ngram_frac: Optional[float] = None,
                  min_unique_token_ratio: Optional[float] = None,
                  max_same_token_run: Optional[int] = None) -> Dict[str, Any]:
    """Return explicit diagnostic flags; numerical flags apply only if supplied.

    No thresholds are invented: if a threshold is None the corresponding
    gate flag is ``None`` (diagnostic only).
    """
    rec = validate_generation_record(record)
    rep = repetition if repetition is not None else repetition_metrics(
        rec["generated_token_ids"]
    )
    flags: Dict[str, Any] = {
        "empty": rec["empty_generation"],
        "eos": rec["stop_reason"] == "eos",
        "truncated": rec["truncated"],
        "guard_triggered": rec["guard_triggered"],
        "operational_failure": rec["operational_failure"],
        "repetition_gate": None,
        "degenerate_gate": None,
        "repetition_diagnostics": rep,
    }
    if max_repeated_ngram_frac is not None:
        flags["repetition_gate"] = (
            rep["repeated_ngram_frac"] is not None
            and rep["repeated_ngram_frac"] <= max_repeated_ngram_frac
        )
    if min_unique_token_ratio is not None or max_same_token_run is not None:
        ok = True
        if min_unique_token_ratio is not None:
            ok = ok and (rep["unique_token_ratio"] is not None)
            ok = ok and rep["unique_token_ratio"] >= min_unique_token_ratio
        if max_same_token_run is not None:
            ok = ok and rep["max_same_token_run"] <= max_same_token_run
        flags["degenerate_gate"] = ok
    return flags
