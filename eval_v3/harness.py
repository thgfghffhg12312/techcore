#!/usr/bin/env python3
"""Evaluation V3 harness: run suite, gate verdicts, aggregate metrics.

Reuses v3/eval_contract_v2.py (anti-false-PASS gating), v3/generation_contract.py
(EOS/repetition/Wilson CI) and v3/role_contract.py (canonical prompt) unchanged.
No code execution, no real tools, no network.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from v3.eval_contract_v2 import (
    combine_verdict,
    evaluate_auto_layer,
    summarize_auto_results,
)
from v3.generation_contract import (
    EOS_ID,
    GenerationContractError,
    quality_flags,
    repetition_metrics,
    summarize_generation,
    validate_generation_record,
)
from eval_v3.backends import BackendError, BackendNotImplementedError, SETUP_ERROR_CODES
from eval_v3.checks import (
    check_runner,
    evaluate_tool_use_mock,
    is_tool_use_mock_task,
)
from eval_v3.protocol import (
    PROTOCOL_VERSION,
    ProtocolError,
    build_generation_record,
    build_prompt,
    generation_limits,
    validate_task,
)
from eval_v3.rubric import manual_status_for_task, summarize_manual

DEFAULT_MODEL_MAX_SEQ_LEN = 2048  # V3 50M model max_seq_len (not a quality threshold)
DEFAULT_BACKEND_CAP = 2048
THRESHOLD_KEYS = ("max_repeated_ngram_frac", "min_unique_token_ratio", "max_same_token_run")
_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)


def _error_generation() -> Dict[str, Any]:
    return validate_generation_record({
        "generated_token_ids": [],
        "stop_reason": "error",
        "ended_with_eos": False,
        "completion_tokens": 0,
        "decoding_steps": 0,
    })


def _auto_error(task: Mapping[str, Any], reason: str, *, error: Optional[str] = None) -> Dict[str, Any]:
    mode = task.get("mode", task.get("eval_mode", "auto"))
    out = {
        "status": "error", "applicable": 0, "passed": 0, "failed": 0,
        "errors": 1, "disabled": 0, "check_results": [],
        "gate_reason": reason, "auto_layer_only": mode != "auto",
    }
    if error:
        out["error"] = error
    return out


def _auto_generation_failure(task: Mapping[str, Any], gen: Mapping[str, Any]) -> Dict[str, Any]:
    mode = task.get("mode", task.get("eval_mode", "auto"))
    reason = gen.get("stop_reason") or "generation_error"
    return {
        "status": "error", "applicable": 0, "passed": 0, "failed": 0,
        "errors": 1, "disabled": 0, "check_results": [],
        "gate_reason": reason, "auto_layer_only": mode != "auto",
    }


def validate_thresholds(thresholds: Any) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Thresholds are fail-closed: applied only when explicitly approved."""
    if thresholds is None:
        return None, {
            "status": "DIAGNOSTIC_ONLY",
            "approval_ref": None,
            "thresholds": None,
            "note": "TH-02/TH-04/TH-05 thresholds PENDING_OWNER_APPROVAL; diagnostic only",
        }
    if not isinstance(thresholds, dict):
        raise ProtocolError("THRESHOLDS_INVALID", "thresholds must be a JSON object")
    status = thresholds.get("status")
    if status not in ("APPROVED", "OWNER_APPROVED"):
        raise ProtocolError(
            "THRESHOLDS_NOT_APPROVED",
            "thresholds require explicit approved status and ref; "
            "unapproved thresholds may not gate evaluation",
        )
    ref = thresholds.get("approval_ref") or thresholds.get("ref")
    if not isinstance(ref, str) or not ref.strip():
        raise ProtocolError("THRESHOLDS_NOT_APPROVED", "thresholds require non-empty approval_ref/ref")
    allowed = {"status", "approval_ref", "ref", *THRESHOLD_KEYS}
    extra = sorted(set(thresholds) - allowed)
    if extra:
        raise ProtocolError("THRESHOLDS_INVALID", f"unknown threshold keys: {extra}")
    args: Dict[str, Any] = {}
    for key in THRESHOLD_KEYS:
        if key not in thresholds:
            continue
        val = thresholds[key]
        if key == "max_same_token_run":
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ProtocolError("THRESHOLDS_INVALID", "max_same_token_run must be int >= 1")
            args[key] = val
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ProtocolError("THRESHOLDS_INVALID", f"{key} must be a number in [0,1]")
            f = float(val)
            if not (0.0 <= f <= 1.0):
                raise ProtocolError("THRESHOLDS_INVALID", f"{key} must be in [0,1]")
            args[key] = f
    if not args:
        raise ProtocolError("THRESHOLDS_INVALID", "thresholds must define at least one gate value")
    return args, {
        "status": "APPLIED",
        "approval_ref": ref.strip(),
        "thresholds": dict(args),
    }


def legacy_word_repetition(text: str) -> Dict[str, Any]:
    words = _WORD_RE.findall((text or "").lower())
    if len(words) < 3:
        return {"n_words": len(words), "n_ngrams": 0, "repeat_ratio": None}
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return {
        "n_words": len(words),
        "n_ngrams": len(grams),
        "repeat_ratio": 1.0 - len(set(grams)) / len(grams),
    }


def _extract_response(raw: Any, gen: Dict[str, Any], tokenizer: Any) -> str:
    if isinstance(raw, dict):
        for key in ("text", "response", "generated_text"):
            if isinstance(raw.get(key), str):
                return raw[key]
    ids = [t for t in gen.get("generated_token_ids", []) if t != EOS_ID]
    try:
        return tokenizer.decode(ids, skip_special_tokens=False)
    except Exception:
        return ""


def _final_counts(records: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    keys = ("pass", "fail", "error", "pending_manual", "pending", "insufficient_checks", "skipped", "other")
    out = {k: 0 for k in keys}
    for r in records:
        f = r.get("final")
        out[f if f in out else "other"] += 1
    return out


def _auto_status_counts(records: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    keys = ("pass", "fail", "error", "insufficient_checks", "not_applicable_manual_only", "other")
    out = {k: 0 for k in keys}
    for r in records:
        st = (r.get("auto_result") or {}).get("status")
        out[st if st in out else "other"] += 1
    return out


def _build_group_summary(records: Sequence[Mapping[str, Any]], task_by_id: Mapping[str, Dict[str, Any]],
                         attr: str, auto_buckets: Mapping[str, Dict[str, Any]],
                         gen_groups: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    prefix = {"lang": "lang", "dimension": "dimension", "eval_mode": "mode"}[attr]
    values = sorted({str(task_by_id[r["task_id"]][attr]) for r in records})
    out: Dict[str, Any] = {}
    for val in values:
        sub = [r for r in records if str(task_by_id[r["task_id"]][attr]) == val]
        auto_b = dict(auto_buckets.get(f"{prefix}:{val}", {}))
        fc = _final_counts(sub)
        ac = _auto_status_counts(sub)
        entry = dict(auto_b)
        entry["tasks"] = len(sub)
        entry["auto_status_counts"] = ac
        entry["final"] = fc
        n = len(sub)
        entry["final_pass_rate"] = (fc["pass"] / n) if n else None
        entry["final_fail_rate"] = (fc["fail"] / n) if n else None
        entry["final_error_rate"] = (fc["error"] / n) if n else None
        entry["final_pending_manual_rate"] = (fc["pending_manual"] / n) if n else None
        entry.update(gen_groups.get(val, {}))
        out[val] = entry
    return out


def _validate_tasks(tasks: Sequence[Any]) -> List[Dict[str, Any]]:
    norm: List[Dict[str, Any]] = []
    seen: set = set()
    if not isinstance(tasks, (list, tuple)):
        raise ProtocolError("TASKS_INVALID", "tasks must be a list")
    for raw in tasks:
        t = validate_task(raw)
        if t["id"] in seen:
            raise ProtocolError("DUPLICATE_TASK_ID", f"duplicate task id {t['id']!r}")
        seen.add(t["id"])
        norm.append(t)
    return norm


def run_suite(
    tasks: Sequence[Dict[str, Any]],
    backend: Any,
    tokenizer: Any,
    *,
    mode: str = "greedy",
    seed: int = 42,
    manual_scores: Optional[Mapping[str, Any]] = None,
    thresholds: Optional[Dict[str, Any]] = None,
    include_tool_use_mock: bool = False,
    model_max_seq_len: Optional[int] = None,
    backend_cap: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a suite through a backend and return records + summary.

    Returns a dict containing all summary keys plus ``records`` and
    ``summary`` (same summary object) for convenience.
    """
    norm_tasks = _validate_tasks(tasks)
    task_by_id = {t["id"]: t for t in norm_tasks}
    thr_args, thr_status = validate_thresholds(thresholds)
    if mode not in ("greedy", "sampling", "sample"):
        raise ProtocolError("MODE_INVALID", f"mode must be greedy or sampling, got {mode!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ProtocolError("SEED_INVALID", "seed must be a non-negative int")
    if not hasattr(backend, "generate") or not isinstance(getattr(backend, "name", None), str):
        raise ProtocolError("BACKEND_INVALID", "backend must expose name and generate()")
    if model_max_seq_len is None:
        model_max_seq_len = int(getattr(backend, "max_seq_len", DEFAULT_MODEL_MAX_SEQ_LEN))
    if backend_cap is None:
        backend_cap = int(getattr(backend, "max_new_tokens_cap", DEFAULT_BACKEND_CAP))

    backend_name = str(getattr(backend, "name", ""))
    records: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for task in norm_tasks:
        tid = task["id"]
        tool_task = is_tool_use_mock_task(task)
        if tool_task and not include_tool_use_mock:
            skipped.append({
                "task_id": tid,
                "reason": "tool_use_mock_requires_--include-tool-use-mock_and_DATA-03/TH-10",
            })
            continue

        # 1. Prompt + limits
        prompt_tokens = None
        marker_pos = None
        used_adapter = None
        limit_reason = None
        effective_max = None
        prompt_error = None
        try:
            prompt = build_prompt(task, tokenizer)
            prompt_tokens = prompt["prompt_tokens"]
            marker_pos = prompt["generation_marker_pos"]
            used_adapter = prompt["used_system_adapter"]
            lim = generation_limits(task, prompt_tokens, model_max_seq_len, backend_cap)
            effective_max = lim["effective_max_tokens"]
            limit_reason = lim["limit_reason"]
        except ProtocolError as exc:
            prompt_error = f"{exc.code}: {exc.message}"

        # 2. Backend generation
        raw = None
        backend_error = None
        contract_error = None
        gen: Optional[Dict[str, Any]] = None
        response = ""
        auto_result: Dict[str, Any]
        if prompt_error is not None:
            gen = _error_generation()
            auto_result = _auto_error(task, "prompt_limit_error", error=prompt_error)
        else:
            try:
                raw = backend.generate(
                    task, prompt["prompt_ids"], max_new_tokens=effective_max,
                    mode=mode, seed=seed,
                )
            except BackendNotImplementedError:
                raise
            except BackendError as exc:
                if exc.code in SETUP_ERROR_CODES:
                    raise
                backend_error = f"[{exc.code}] {exc.message}"
                raw = None
            except Exception as exc:
                backend_error = f"{type(exc).__name__}: {exc}"
                raw = None
            if backend_error is not None or not isinstance(raw, dict):
                if backend_error is None:
                    backend_error = f"backend returned non-dict: {type(raw).__name__}"
                gen = _error_generation()
                auto_result = _auto_error(task, "backend_error", error=backend_error)
            else:
                try:
                    gen = build_generation_record(raw)
                except GenerationContractError as exc:
                    contract_error = {"code": exc.code, "message": str(exc)}
                    gen = _error_generation()
                    auto_result = _auto_error(
                        task, f"generation_contract_error:{exc.code}", error=str(exc),
                    )
                else:
                    response = _extract_response(raw, gen, tokenizer)
                    if gen["operational_failure"]:
                        auto_result = _auto_generation_failure(task, gen)
                        response = ""
                    elif not response.strip() or gen["empty_generation"]:
                        mode_ = task.get("mode", "auto")
                        response = ""
                        auto_result = {
                            "status": "fail", "applicable": 0, "passed": 0, "failed": 0,
                            "errors": 0, "disabled": 0, "check_results": [],
                            "gate_reason": "empty_response",
                            "auto_layer_only": mode_ != "auto",
                        }
                    elif tool_task:
                        auto_result = evaluate_tool_use_mock(task, response)
                    else:
                        auto_result = evaluate_auto_layer(task, response, gen, check_runner)

        # 3. Repetition + quality flags
        token_rep = repetition_metrics(gen["generated_token_ids"])
        word_rep = legacy_word_repetition(response)
        rep = dict(token_rep)
        rep["legacy_word_3gram"] = word_rep
        rep["legacy_word_repeat_ratio"] = word_rep["repeat_ratio"]
        try:
            qflags = quality_flags(
                gen, token_rep,
                **(thr_args if thr_args is not None else {}),
            )
        except Exception as exc:
            qflags = {"error": f"{type(exc).__name__}: {exc}"}

        # 4. Manual layer + final combine
        entries = None
        if isinstance(manual_scores, Mapping):
            entries = manual_scores.get(tid)
        manual_status = manual_status_for_task(task, entries)
        verdict = combine_verdict(task, auto_result, manual_status)

        row = {
            # Canonical generation contract fields
            "generated_token_ids": list(gen["generated_token_ids"]),
            "stop_reason": gen["stop_reason"],
            "ended_with_eos": bool(gen["ended_with_eos"]),
            "completion_tokens": int(gen["completion_tokens"]),
            "decoding_steps": int(gen["decoding_steps"]),
            # Evaluation V3 identity/context
            "task_id": tid,
            "suite_id": task["suite_id"],
            "suite_version": task["suite_version"],
            "dimension": task["dimension"],
            "lang": task["lang"],
            "eval_mode": task["eval_mode"],
            "prompt_tokens": prompt_tokens,
            "effective_max_tokens": effective_max,
            "limit_reason": limit_reason,
            "generation_marker_pos": marker_pos,
            "used_system_adapter": used_adapter,
            "response": response,
            "auto_result": auto_result,
            "manual_status": manual_status,
            "final": verdict["final"],
            "reason": verdict["reason"],
            "verdict": verdict,
            "repetition": rep,
            "quality_flags": qflags,
            "backend": backend_name,
            "generation_metadata": (
                raw.get("metadata")
                if isinstance(raw, dict) and isinstance(raw.get("metadata"), dict)
                else None
            ),
        }
        if prompt_error is not None:
            row["prompt_error"] = prompt_error
        if backend_error is not None:
            row["backend_error"] = backend_error
        if contract_error is not None:
            row["generation_contract_error"] = contract_error
        records.append(row)

    # ---- aggregation ----------------------------------------------------
    evaluated_tasks = [task_by_id[r["task_id"]] for r in records]
    auto_inputs = [{"task": task_by_id[r["task_id"]], "auto_result": r["auto_result"]} for r in records]
    auto_summary = summarize_auto_results(auto_inputs)
    gen_lang = summarize_generation(records, group_key="lang")
    gen_dim = summarize_generation(records, group_key="dimension")
    gen_mode = summarize_generation(records, group_key="eval_mode")
    fc = _final_counts(records)
    ac = _auto_status_counts(records)
    n = len(records)
    overall = dict(auto_summary.get("overall", {}))
    overall["tasks"] = n
    overall["final"] = fc
    overall["auto_status_counts"] = ac
    overall["final_pass_rate"] = (fc["pass"] / n) if n else None
    overall["final_fail_rate"] = (fc["fail"] / n) if n else None
    overall["final_error_rate"] = (fc["error"] / n) if n else None
    overall["final_pending_manual_rate"] = (fc["pending_manual"] / n) if n else None

    auto_buckets = auto_summary.get("buckets", {})
    by_lang = _build_group_summary(records, task_by_id, "lang", auto_buckets, gen_lang.get("by_group", {}))
    by_dim = _build_group_summary(records, task_by_id, "dimension", auto_buckets, gen_dim.get("by_group", {}))
    by_mode = _build_group_summary(records, task_by_id, "eval_mode", auto_buckets, gen_mode.get("by_group", {}))

    # Repetition aggregate (diagnostic only unless approved thresholds applied)
    def _vals(key: str) -> List[float]:
        out = []
        for r in records:
            v = r["repetition"].get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(float(v))
        return out

    uniq = _vals("unique_token_ratio")
    repf = _vals("repeated_ngram_frac")
    runs = [int(r["repetition"].get("max_same_token_run") or 0) for r in records]
    legacy = _vals("legacy_word_repeat_ratio")
    repetition_summary = {
        "n": n,
        "mean_unique_token_ratio": (sum(uniq) / len(uniq)) if uniq else None,
        "mean_repeated_ngram_frac": (sum(repf) / len(repf)) if repf else None,
        "max_same_token_run": max(runs) if runs else None,
        "mean_legacy_word_repeat_ratio": (sum(legacy) / len(legacy)) if legacy else None,
        "legacy_n": len(legacy),
        "note": "diagnostic only; TH-04 thresholds PENDING_OWNER_APPROVAL",
    }
    manual_summary = summarize_manual(evaluated_tasks, dict(manual_scores or {}) if isinstance(manual_scores, Mapping) else {})
    tool_tasks_total = sum(1 for t in norm_tasks if is_tool_use_mock_task(t))
    tool_evaluated = sum(1 for r in records if is_tool_use_mock_task(task_by_id[r["task_id"]]))

    summary: Dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "suite_ids": sorted({t["suite_id"] for t in norm_tasks}),
        "counts": {
            "tasks_total": len(norm_tasks),
            "evaluated": n,
            "skipped": len(skipped),
            "final": fc,
            "auto": ac,
        },
        "overall": overall,
        "by_lang": by_lang,
        "by_dimension": by_dim,
        "by_mode": by_mode,
        "auto": auto_summary,
        "generation": gen_lang,
        "generation_by_dimension": gen_dim,
        "generation_by_mode": gen_mode,
        "eos": gen_lang["overall"],
        "repetition": repetition_summary,
        "manual": manual_summary,
        "thresholds_status": thr_status,
        "quality_flags": {
            "mode": "diagnostic_only" if thr_args is None else "approved_thresholds_applied",
            "per_task": {r["task_id"]: r["quality_flags"] for r in records},
        },
        "tool_use_mock": {
            "included_by_flag": bool(include_tool_use_mock),
            "tasks_total": tool_tasks_total,
            "evaluated": tool_evaluated,
            "skipped": len(skipped),
            "simulation": True,
            "live_execution": False,
            "tools_executed": False,
            "status": "PENDING_DATA-03/TH-10",
        },
        "backend": {
            "name": backend_name,
            "test_only": backend_name == "fixture",
            "production_evidence_eligible": backend_name != "fixture",
            "fixture_isolation": {
                "test_only": backend_name == "fixture",
                "never_production_evidence": backend_name == "fixture",
                "note": "fixture backend is for tests/CLI smoke only; its runs cannot satisfy readiness/evaluation PASS",
            },
        },
        "verdict_scope": (
            "TEST_ONLY_FIXTURE_NOT_FOR_PRODUCTION" if backend_name == "fixture"
            else "CANDIDATE_DIAGNOSTIC_NOT_APPROVED"
        ),
        "skipped": skipped,
        "note": "counts/N + Wilson CI only; no quality thresholds invented; legacy eval untouched",
    }
    result = dict(summary)
    result["records"] = records
    result["summary"] = summary
    return result
