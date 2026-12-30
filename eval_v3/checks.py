#!/usr/bin/env python3
"""Evaluation V3 check adapters: legacy robust checks + read-only tool mock.

* ``check_runner`` delegates to legacy ``eval.run_eval.run_check`` (read-only)
  for robust non-executing check types; ``code_tests`` is always ``disabled``
  and is never passed to a runner (no sandbox in 50M V3).
* ``evaluate_tool_use_mock`` scores only held-out tool_use_v2 records using the
  existing rule-based mock evaluator and the proposed tool registry.  It never
  executes tools, never opens sockets and never touches the network.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.run_eval import (  # noqa: E402
    CODE_TESTS_REASON,
    CODE_TESTS_STATUS,
    run_check as legacy_run_check,
)
from eval_v3.protocol import ProtocolError  # noqa: E402

TOOL_EVAL_PATH = (
    PROJECT_ROOT / "data" / "agent_skills" / "tool_use_v2" / "eval" / "evaluate_eval.py"
)
TOOL_EVAL_DATA = (
    PROJECT_ROOT / "data" / "agent_skills" / "tool_use_v2" / "eval" / "tool_use_v2_eval.jsonl"
)
TOOL_REGISTRY_PATH = PROJECT_ROOT / "agent_system_v2" / "proposed" / "registry.json"
TOOL_DIMENSIONS = (
    "tool_choice", "arguments", "sequence", "error_handling", "permissions", "completion",
)

_CACHE: Dict[str, Any] = {}


def check_runner(check: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Run one declared check; never executes generated code."""
    if not isinstance(check, dict):
        return {"type": "invalid", "status": "error", "error": "check must be an object"}
    ctype = check.get("type")
    if ctype == "code_tests":
        return {
            "type": "code_tests",
            "status": "disabled",
            "executed": False,
            "reason": CODE_TESTS_STATUS,
            "note": CODE_TESTS_REASON,
            "language": check.get("language"),
        }
    if ctype == "tool_use_mock":
        # Require task context via evaluate_tool_use_mock; a bare check cannot
        # invent a reference trace and must not become a keyword PASS.
        return {
            "type": "tool_use_mock",
            "status": "error",
            "error": "tool_use_mock requires task context (use evaluate_tool_use_mock)",
        }
    try:
        res = legacy_run_check(check, response)
    except Exception as exc:  # defensive: never crash / never PASS
        return {"type": ctype, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(res, dict):
        return {"type": ctype, "status": "error", "error": "runner returned non-dict"}
    return res


def _load_tool_eval_module():
    mod = _CACHE.get("tool_eval_mod")
    if mod is not None:
        return mod
    if not TOOL_EVAL_PATH.is_file():
        raise ProtocolError("TOOL_EVAL_MISSING", f"tool evaluator not found: {TOOL_EVAL_PATH}")
    spec = importlib.util.spec_from_file_location("techcore_eval_v3_tool_eval_legacy", str(TOOL_EVAL_PATH))
    if spec is None or spec.loader is None:
        raise ProtocolError("TOOL_EVAL_LOAD_FAILED", "cannot load tool evaluator spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHE["tool_eval_mod"] = mod
    return mod


def _load_tool_fixtures():
    if "tool_records" in _CACHE:
        return _CACHE["tool_records"], _CACHE["tool_registry"]
    if not TOOL_EVAL_DATA.is_file():
        raise ProtocolError("TOOL_EVAL_DATA_MISSING", f"tool eval data not found: {TOOL_EVAL_DATA}")
    records: Dict[str, Dict[str, Any]] = {}
    try:
        for line in TOOL_EVAL_DATA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                records[rec["id"]] = rec
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("TOOL_EVAL_DATA_INVALID", f"cannot load tool eval data: {exc}") from exc
    try:
        reg = json.loads(TOOL_REGISTRY_PATH.read_text(encoding="utf-8"))
        tools_list = reg.get("tools") if isinstance(reg, dict) else None
        if not isinstance(tools_list, list) or not tools_list:
            raise ValueError("registry.tools must be a non-empty list")
        tools = {}
        for t in tools_list:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                raise ValueError("invalid tool entry")
            tools[t["name"]] = t
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ProtocolError("TOOL_REGISTRY_INVALID", f"cannot load tool registry: {exc}") from exc
    _CACHE["tool_records"] = records
    _CACHE["tool_registry"] = tools
    return records, tools


def is_tool_use_mock_task(task: Mapping[str, Any]) -> bool:
    if task.get("tool_use_mock") is True or task.get("dimension") == "tool_use_mock":
        return True
    checks = task.get("checks")
    return isinstance(checks, list) and any(
        isinstance(c, dict) and c.get("type") == "tool_use_mock" for c in checks
    )


def _parse_tool_mock_actions(response: str) -> List[str]:
    """Map a single generated response string to assistant action strings.

    Accepted forms (documented Evaluation V3 mock contract; no tools run):
    * JSON list of assistant action strings, e.g. ``["```json\\n{...}\\n```", "final"]``;
    * JSON object ``{"assistant_messages": [...]}``;
    * anything else is treated as a single assistant action (e.g. one tool_call
      fenced block or one plain-text final answer).  A single-action trace for a
      multi-step reference then fails the rule-based mock scorer rather than
      being silently accepted.
    """
    text = (response or "").strip()
    if text.startswith("[") or text.startswith("{"):
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
        if isinstance(obj, list) and all(isinstance(x, str) for x in obj) and obj:
            return list(obj)
        if isinstance(obj, dict) and isinstance(obj.get("assistant_messages"), list):
            raw = obj["assistant_messages"]
            if all(isinstance(x, str) for x in raw):
                return list(raw)
            if all(isinstance(x, dict) and isinstance(x.get("content"), str) for x in raw):
                return [x["content"] for x in raw]
    return [text]


def _mock_result(rec: Dict[str, Any], response: str) -> Dict[str, Any]:
    if not isinstance(rec, dict) or rec.get("split") != "eval":
        return {"status": "error", "error": "reference record is not a held-out eval record"}
    prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
    if rec.get("simulation") is not True or rec.get("simulated_tool_results") is not True or prov.get("live_execution") is not False:
        return {"status": "error", "error": "reference record is not flagged simulation-only/live_execution=false"}
    if not (response or "").strip():
        return {"status": "fail", "gate_reason": "empty_response", "result": None}
    try:
        mod = _load_tool_eval_module()
        actions = _parse_tool_mock_actions(response)
        r = mod.evaluate_record(
            rec,
            {"id": rec.get("id"), "assistant_messages": actions},
            _CACHE["tool_registry"],
        )
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(r, dict):
        return {"status": "error", "error": "tool evaluator returned non-dict"}
    passed = bool(r.get("passed") is True and all(r.get(d) is True for d in TOOL_DIMENSIONS))
    return {"status": "pass" if passed else "fail", "result": r}


def evaluate_tool_use_mock(task: Dict[str, Any], response: str) -> Dict[str, Any]:
    """Evaluation-V3 auto-like result for a held-out tool-use mock task.

    Uses only recorded simulated tool results; ``live_execution=false``,
    ``simulation=true``, no tools or network are invoked.
    """
    records, _tools = _load_tool_fixtures()
    rec = task.get("tool_use_record") or task.get("reference_record")
    if not isinstance(rec, dict):
        rid = task.get("reference_id") or task.get("id")
        rec = records.get(rid)
    base = {
        "type": "tool_use_mock",
        "simulation": True,
        "simulated_tool_results": True,
        "live_execution": False,
        "tools_executed": False,
        "auto_layer_only": False,
    }
    if not isinstance(rec, dict):
        return {
            **base,
            "status": "error",
            "applicable": 0, "passed": 0, "failed": 0, "errors": 1, "disabled": 0,
            "check_results": [], "gate_reason": "reference_record_missing",
            "error": "held-out tool-use reference record not found",
        }
    res = _mock_result(rec, response)
    if res["status"] == "error":
        return {
            **base,
            "status": "error",
            "applicable": 0, "passed": 0, "failed": 0, "errors": 1, "disabled": 0,
            "check_results": [], "gate_reason": "tool_mock_error",
            "error": res.get("error"),
        }
    if res["status"] == "fail" and res.get("result") is None:
        return {
            **base,
            "status": "fail",
            "applicable": len(TOOL_DIMENSIONS), "passed": 0,
            "failed": len(TOOL_DIMENSIONS), "errors": 0, "disabled": 0,
            "check_results": [
                {"type": f"tool_use_mock:{d}", "status": "fail"} for d in TOOL_DIMENSIONS
            ],
            "gate_reason": res.get("gate_reason", "tool_mock_failed"),
            "details": {"parse": "empty response"},
        }
    r = res["result"]
    check_results = []
    for d in TOOL_DIMENSIONS:
        ok = r.get(d) is True
        check_results.append({
            "type": f"tool_use_mock:{d}",
            "status": "pass" if ok else "fail",
            "details": r.get("details", {}).get(d),
        })
    passed_n = sum(1 for d in TOOL_DIMENSIONS if r.get(d) is True)
    passed = res["status"] == "pass"
    return {
        **base,
        "status": "pass" if passed else "fail",
        "applicable": len(TOOL_DIMENSIONS),
        "passed": passed_n,
        "failed": len(TOOL_DIMENSIONS) - passed_n,
        "errors": 0,
        "disabled": 0,
        "check_results": check_results,
        "gate_reason": None if passed else "tool_mock_failed",
        "details": r.get("details", {}),
        "score_of_6": r.get("score"),
    }
