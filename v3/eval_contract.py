#!/usr/bin/env python3
"""Evaluation V3 anti-false-PASS verdict helpers and auto-check gating.

New versioned helpers for V3 preparation.  No legacy harness is modified.
Rules implemented:
* generation error/timeout/cancel -> auto status ``error`` (never PASS);
* empty generation -> auto status ``fail`` (never PASS);
* code_tests / disabled checks never count as PASS; no sandbox -> ``disabled``;
* ``non_empty``/pure substring checks cannot be the sole basis for PASS of a
  content task;
* no applicable checks -> ``insufficient_checks`` (never PASS);
* manual-only tasks never receive auto-PASS;
* hybrid tasks require both auto and manual layers; auto layer alone is not a
  full PASS.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

from .generation_contract import (
    GenerationContractError,
    validate_generation_record,
)

TRIVIAL_ONLY_TYPES = frozenset({
    "non_empty",
    "contains_word",
    "word_groups",
    "substring",
})
DISABLED_TYPES = frozenset({"code_tests"})


def evaluate_auto_layer(task: Dict[str, Any], response: str,
                        generation: Dict[str, Any],
                        check_runner: Callable[[Dict[str, Any], str], Dict[str, Any]],
                        ) -> Dict[str, Any]:
    """Run checks with V3 gating and explicit anti-false-PASS reasons.

    ``check_runner(check, response)`` must return dict with ``type`` and
    ``status`` in {"pass","fail","error","disabled"}.
    """
    mode = task.get("mode", "auto")
    checks = list(task.get("checks") or [])
    try:
        gen = validate_generation_record(generation)
    except GenerationContractError as exc:
        return {
            "status": "error",
            "applicable": 0, "passed": 0, "failed": 0, "errors": 1,
            "disabled": 0, "check_results": [],
            "gate_reason": f"generation_contract_error:{exc.code}",
            "gate_error": str(exc),
            "auto_layer_only": mode != "auto",
        }
    if gen["operational_failure"]:
        return {
            "status": "error", "applicable": 0, "passed": 0, "failed": 0,
            "errors": 1, "disabled": 0, "check_results": [],
            "gate_reason": gen["stop_reason"],
            "auto_layer_only": mode != "auto",
        }
    if mode == "manual":
        return {
            "status": "not_applicable_manual_only",
            "applicable": 0, "passed": 0, "failed": 0, "errors": 0,
            "disabled": 0, "check_results": [],
            "gate_reason": "manual_only_no_auto_pass",
            "auto_layer_only": True,
        }
    if not (response or "").strip() or gen["empty_generation"]:
        return {
            "status": "fail", "applicable": 0, "passed": 0, "failed": 0,
            "errors": 0, "disabled": 0, "check_results": [],
            "gate_reason": "empty_response",
            "auto_layer_only": mode != "auto",
        }
    results: List[Dict[str, Any]] = []
    for check in checks:
        if not isinstance(check, dict):
            results.append({"type": "invalid", "status": "error",
                            "error": "check is not an object"})
            continue
        try:
            res = check_runner(check, response)
        except Exception as exc:  # defensive: harness bug is error, never PASS
            res = {"type": check.get("type", "unknown"), "status": "error",
                   "error": f"{type(exc).__name__}: {exc}"}
        results.append(res)
    applicable = [r for r in results if r.get("status") != "disabled"]
    disabled = [r for r in results if r.get("status") == "disabled"]
    passed = [r for r in applicable if r.get("status") == "pass"]
    failed = [r for r in applicable if r.get("status") == "fail"]
    errors = [r for r in applicable if r.get("status") not in ("pass", "fail")]
    status = "pass"
    gate_reason = None
    if errors:
        status, gate_reason = "error", "check_error"
    elif failed:
        status, gate_reason = "fail", "check_failed"
    elif not applicable:
        status, gate_reason = "insufficient_checks", "no_applicable_checks"
    else:
        types = {r.get("type") for r in applicable}
        if types and types.issubset(TRIVIAL_ONLY_TYPES):
            status, gate_reason = "insufficient_checks", "trivial_only_checks"
    return {
        "status": status,
        "applicable": len(applicable),
        "passed": len(passed),
        "failed": len(failed),
        "errors": len(errors),
        "disabled": len(disabled),
        "check_results": results,
        "gate_reason": gate_reason,
        "auto_layer_only": mode != "auto",
    }


def combine_verdict(task: Dict[str, Any], auto_result: Dict[str, Any],
                    manual_status: Optional[str] = None) -> Dict[str, Any]:
    """Combine auto/manual layers without allowing silent false PASS.

    Manual layer status must be supplied by a separate manual rubric process:
    one of ``pass``, ``fail``, ``pending``/None.  For ``hybrid`` tasks both
    layers are required; for ``manual`` tasks only the manual layer matters.
    """
    mode = task.get("mode", "auto")
    if mode == "manual":
        if manual_status == "pass":
            final = "pass"
        elif manual_status == "fail":
            final = "fail"
        else:
            final = "pending_manual"
        return {
            "mode": mode, "final": final,
            "auto_status": auto_result.get("status"),
            "manual_status": manual_status,
            "reason": "manual_only" if manual_status else "manual_required",
        }
    if mode == "hybrid":
        if auto_result.get("status") != "pass":
            final = "fail" if auto_result.get("status") in ("fail", "error", "insufficient_checks") else "pending"
            reason = f"auto_{auto_result.get('status')}"
        elif manual_status == "pass":
            final, reason = "pass", "auto_and_manual_pass"
        elif manual_status == "fail":
            final, reason = "fail", "manual_fail"
        else:
            final, reason = "pending_manual", "manual_required"
        return {
            "mode": mode, "final": final,
            "auto_status": auto_result.get("status"),
            "manual_status": manual_status, "reason": reason,
        }
    # auto
    st = auto_result.get("status")
    final = st if st in ("pass", "fail", "error", "insufficient_checks") else "pending"
    return {
        "mode": mode, "final": final,
        "auto_status": st, "manual_status": manual_status,
        "reason": auto_result.get("gate_reason") or final,
    }


def summarize_auto_results(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate already-gated auto_result dicts (counts/N; no thresholds)."""
    buckets: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        task = rec.get("task", {})
        auto = rec.get("auto_result", {})
        keys = [("overall", "all"), (f"dimension:{task.get('dimension')}", "dim")]
        keys.append((f"lang:{task.get('lang')}", "lang"))
        keys.append((f"mode:{task.get('mode')}", "mode"))
        for key, _kind in keys:
            b = buckets.setdefault(key, {
                "tasks": 0, "pass": 0, "fail": 0, "error": 0,
                "insufficient_checks": 0, "other": 0,
                "checks_applicable": 0, "checks_passed": 0,
                "checks_failed": 0, "checks_errors": 0,
                "checks_disabled": 0,
            })
            b["tasks"] += 1
            st = auto.get("status")
            if st in ("pass", "fail", "error", "insufficient_checks"):
                b[st] += 1
            else:
                b["other"] += 1
            for field, key2 in (
                ("applicable", "checks_applicable"),
                ("passed", "checks_passed"),
                ("failed", "checks_failed"),
                ("errors", "checks_errors"),
                ("disabled", "checks_disabled"),
            ):
                b[key2] += int(auto.get(field) or 0)
    for b in buckets.values():
        n = b["tasks"]
        b["pass_rate"] = (b["pass"] / n) if n else None
        b["fail_rate"] = (b["fail"] / n) if n else None
        b["error_rate"] = (b["error"] / n) if n else None
        b["insufficient_rate"] = (b["insufficient_checks"] / n) if n else None
    return {"overall": buckets.get("overall", {}), "buckets": buckets,
            "note": "counts/N only; thresholds remain PENDING_OWNER_APPROVAL"}
