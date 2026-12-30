#!/usr/bin/env python3
"""Structural and anti-false-PASS audit of the four Evaluation V3 suites.

Checks (Part C / Task 03):
* JSONL validity/schema via ``eval_v3.protocol.load_suite``;
* exact expected counts (64/100/8/56), unique ids within and across suites;
* dimensions coverage, RU/EN balance, eval modes and their required layers;
* check schemas and supported/disabled check types;
* prompt duplicates within and across suites;
* keyword-only/trivial-only check gating actually produces ``insufficient_checks``
  and never PASS (using the real V3 auto-layer contract);
* tool-use mock suite integrity: held-out eval records, simulation-only flags,
  live_execution=false, no fabricated tool-use outcomes;
* train/eval leak summary from the TH-07 contamination audit (if present);
* pending freeze/contamination statuses and known blockers.

The audit never declares evaluation PASS: suites are unfrozen, manual
annotations/ratings and owner thresholds are absent, and the contamination
audit is BLOCKED on unavailable corpus scope.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from eval_v3.protocol import (
    ALLOWED_MODES,
    PROTOCOL_VERSION,
    REQUIRED_DIMENSIONS_V3,
    ProtocolError,
    load_suite,
    validate_task,
)
from eval_v3.checks import check_runner
from v3.eval_contract_v2 import (
    DISABLED_TYPES,
    TRIVIAL_ONLY_TYPES,
    evaluate_auto_layer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCHEMA = "techcore.eval_v3.suite_audit.v1"
EXPECTED_SUITES = {
    "eval_v1_adapter_v3.jsonl": 64,
    "eos_decoding_v3.jsonl": 100,
    "repetition_v3.jsonl": 8,
    "tool_use_mock_v3.jsonl": 56,
}
SUPPORTED_LEGACY_CHECK_TYPES = frozenset({
    "json_valid", "json_exact_keys", "json_key_equals", "equals_normalized",
    "regex", "forbidden_regex", "line_count", "each_line_regex", "line_regex",
    "sentence_count", "language_ratio", "word_count_max", "word_count_range",
    "sql_keywords_all",
})
ALLOWED_CHECK_TYPES = SUPPORTED_LEGACY_CHECK_TYPES | {"code_tests", "tool_use_mock"}
_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)


def _norm_prompt(task: Mapping[str, Any]) -> str:
    msgs = task.get("messages") or []
    text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
    return " ".join(_WORD_RE.findall(text.casefold()))


def _validate_check_schema(check: Any) -> Optional[str]:
    if not isinstance(check, dict):
        return "check is not an object"
    ctype = check.get("type")
    if not isinstance(ctype, str) or ctype not in ALLOWED_CHECK_TYPES:
        return f"unsupported check type {ctype!r}"
    try:
        if ctype == "json_exact_keys":
            keys = check.get("keys")
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
                return "json_exact_keys requires non-empty string keys"
        elif ctype == "json_key_equals":
            if not isinstance(check.get("key"), str) or not check["key"]:
                return "json_key_equals requires non-empty key"
            if "value" not in check:
                return "json_key_equals requires value"
        elif ctype in ("regex", "forbidden_regex", "each_line_regex", "line_regex"):
            pat = check.get("pattern")
            if not isinstance(pat, str) or not pat:
                return f"{ctype} requires non-empty pattern"
            re.compile(pat)
        elif ctype == "equals_normalized":
            if "value" not in check:
                return "equals_normalized requires value"
        elif ctype == "line_count":
            if isinstance(check.get("value"), bool) or not isinstance(check.get("value"), int) or check["value"] < 0:
                return "line_count requires non-negative int value"
        elif ctype == "sentence_count":
            if isinstance(check.get("value"), bool) or not isinstance(check.get("value"), int) or check["value"] < 0:
                return "sentence_count requires non-negative int value"
        elif ctype == "word_count_max":
            if isinstance(check.get("value"), bool) or not isinstance(check.get("value"), int) or check["value"] < 0:
                return "word_count_max requires non-negative int value"
        elif ctype == "word_count_range":
            for k in ("min", "max"):
                if k in check and (isinstance(check[k], bool) or not isinstance(check[k], int)):
                    return "word_count_range min/max must be ints"
        elif ctype == "language_ratio":
            if check.get("lang") not in ("ru", "en"):
                return "language_ratio requires lang ru/en"
            mr = check.get("min_ratio")
            if isinstance(mr, bool) or not isinstance(mr, (int, float)) or not (0 <= float(mr) <= 1):
                return "language_ratio min_ratio must be in [0,1]"
        elif ctype == "sql_keywords_all":
            kws = check.get("keywords")
            if not isinstance(kws, list) or not kws or not all(isinstance(k, str) and k.strip() for k in kws):
                return "sql_keywords_all requires non-empty keywords list"
    except re.error as exc:
        return f"invalid regex: {exc}"
    return None


def _dummy_generation() -> Dict[str, Any]:
    return {
        "generated_token_ids": [1],
        "stop_reason": "max_new_tokens",
        "ended_with_eos": False,
        "completion_tokens": 1,
        "decoding_steps": 1,
    }


def _candidate_responses(checks: Sequence[Mapping[str, Any]]) -> List[str]:
    cands: List[str] = []
    for c in checks:
        ct = c.get("type")
        if ct == "equals_normalized":
            cands.append(str(c.get("value", "")))
        elif ct == "sql_keywords_all":
            cands.append(" ".join(str(k) for k in c.get("keywords") or []))
        elif ct == "forbidden_regex":
            cands.append("safe response without forbidden content")
        elif ct == "line_count":
            n = int(c.get("value", 1))
            cands.append("\n".join(f"line {i}" for i in range(n)))
        elif ct == "each_line_regex":
            pat = str(c.get("pattern", ""))
            # Try pattern itself / simple literals from it; no code execution.
            for example in ("OK", "ready", "42", "test"):
                if re.search(pat, example):
                    cands.append("\n".join([example, example]))
                    break
        elif ct == "line_regex":
            pat = str(c.get("pattern", ""))
            idx = int(c.get("index", 0))
            for example in ("OK", "ready", "42", "test"):
                if re.search(pat, example):
                    lines = ["filler"] * (idx + 1)
                    lines[idx] = example
                    cands.append("\n".join(lines))
                    break
        elif ct == "sentence_count":
            n = int(c.get("value", 1))
            cands.append(" ".join(f"Sentence {i}." for i in range(n)))
        elif ct == "word_count_max":
            n = int(c.get("value", 1))
            if n > 0:
                cands.append(" ".join(["word"] * min(n, 100)))
        elif ct == "word_count_range":
            lo = int(c.get("min", 0))
            hi = int(c.get("max", lo))
            n = max(lo, min(hi, 100))
            if n > 0:
                cands.append(" ".join(["word"] * n))
        elif ct == "language_ratio":
            lang = c.get("lang")
            cands.append("Это тестовый ответ на русском языке." if lang == "ru" else "This is a test answer in English.")
        elif ct == "regex":
            pat = str(c.get("pattern", ""))
            for example in ("OK", "READY READY READY", "42", "select * from t", "test", "Hello, world!", "$(echo hi)"):
                if re.search(pat, example):
                    cands.append(example)
                    break
    cands.append(" ".join(["word"] * 3))
    return list(dict.fromkeys(cands))[:8]


def _audit_tool_use_mock(tasks: Sequence[Mapping[str, Any]], tool_eval_path: Path) -> Dict[str, Any]:
    records: Dict[str, Dict[str, Any]] = {}
    read_error = None
    try:
        for line in tool_eval_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                records[rec["id"]] = rec
    except Exception as exc:
        read_error = f"{type(exc).__name__}: {exc}"
    issues: List[str] = []
    checked_refs = 0
    for t in tasks:
        tid = t["id"]
        if t.get("tool_use_mock") is not True:
            issues.append(f"{tid}: missing tool_use_mock=true flag")
        if t.get("eval_mode") != "auto":
            issues.append(f"{tid}: tool_use_mock suite expected auto mode")
        checks = t.get("checks") or []
        if not checks or any(c.get("type") != "tool_use_mock" for c in checks if isinstance(c, dict)):
            issues.append(f"{tid}: checks must be exactly tool_use_mock")
        ref = t.get("reference_id") or tid
        if ref != tid:
            issues.append(f"{tid}: reference_id mismatch")
        if t.get("simulation") is not True or t.get("simulated_tool_results") is not True or t.get("live_execution") is not False:
            issues.append(f"{tid}: task simulation flags must be true/true/false")
        rec = records.get(ref)
        if rec is None:
            issues.append(f"{tid}: reference record missing in held-out eval split")
            continue
        checked_refs += 1
        prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
        if rec.get("split") != "eval":
            issues.append(f"{tid}: reference record split != eval")
        if rec.get("simulation") is not True or rec.get("simulated_tool_results") is not True:
            issues.append(f"{tid}: reference record must be simulation-only")
        if prov.get("live_execution") is not False:
            issues.append(f"{tid}: reference provenance.live_execution must be false")
        if prov.get("kind") != "synthetic_mock":
            issues.append(f"{tid}: reference provenance.kind must be synthetic_mock (got {prov.get('kind')!r})")
    return {
        "reference_dataset": str(tool_eval_path),
        "reference_records_total": len(records),
        "tasks_checked": len(tasks),
        "references_verified": checked_refs,
        "read_error": read_error,
        "fake_tool_use_results_detected": bool(issues),
        "issues": issues,
        "all_simulation_only_verified": bool(tasks) and not issues and read_error is None,
        "note": "Mock evaluation only: no real tool, browser, search, network, subprocess or filesystem execution is present or permitted; DATA-03/TH-10 thresholds pending.",
    }


def audit_suites(
    project_root: Path = PROJECT_ROOT,
    *,
    contamination_report: Optional[Mapping[str, Any]] = None,
    expected_counts: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    suites_dir = project_root / "eval_v3" / "suites"
    expected = dict(expected_counts or EXPECTED_SUITES)
    suite_reports: Dict[str, Any] = {}
    all_tasks: List[Dict[str, Any]] = []
    all_ids: Counter = Counter()
    prompt_owners: Dict[str, List[str]] = {}
    structural_issues: List[str] = []
    keyword_only_tasks: List[Dict[str, Any]] = []
    keyword_only_violations: List[str] = []
    extra_by_suite: Dict[str, Any] = {}

    for filename, exp_n in expected.items():
        path = suites_dir / filename
        info: Dict[str, Any] = {"path": str(path), "expected_count": exp_n}
        try:
            tasks, sha = load_suite(path)
        except ProtocolError as exc:
            info.update({"load_error": str(exc), "count": 0})
            structural_issues.append(f"{filename}: load failed: {exc}")
            suite_reports[filename] = info
            continue
        all_tasks.extend(tasks)
        ids = [t["id"] for t in tasks]
        all_ids.update(ids)
        info.update({
            "suite_id": tasks[0].get("suite_id"),
            "suite_versions": sorted({t.get("suite_version") for t in tasks}),
            "count": len(tasks),
            "count_matches_expected": len(tasks) == exp_n,
            "sha256": sha,
            "bytes": path.stat().st_size,
            "languages": dict(sorted(Counter(t["lang"] for t in tasks).items())),
            "modes": dict(sorted(Counter(t["eval_mode"] for t in tasks).items())),
            "dimensions": dict(sorted(Counter(t["dimension"] for t in tasks).items())),
            "unique_ids": len(ids) == len(set(ids)),
            "invalid_frozen_or_contamination_markers": [
                t["id"] for t in tasks
                if "PENDING" not in t.get("frozen_at", "") or "PENDING" not in t.get("contamination_status", "")
            ],
            "rubric_tasks": sum(1 for t in tasks if t.get("rubric")),
            "auto_tasks": sum(1 for t in tasks if t["eval_mode"] == "auto"),
            "hybrid_tasks": sum(1 for t in tasks if t["eval_mode"] == "hybrid"),
            "manual_tasks": sum(1 for t in tasks if t["eval_mode"] == "manual"),
            "manual_tasks_with_ignored_checks": [t["id"] for t in tasks if t["eval_mode"] == "manual" and t.get("checks")],
            "hybrid_tasks_with_empty_checks": [t["id"] for t in tasks if t["eval_mode"] == "hybrid" and not t.get("checks")],
            "code_tests_tasks": [t["id"] for t in tasks if any(c.get("type") == "code_tests" for c in t.get("checks", []))],
        })
        if len(tasks) != exp_n:
            structural_issues.append(f"{filename}: count {len(tasks)} != expected {exp_n}")
        if not info["unique_ids"]:
            structural_issues.append(f"{filename}: duplicate ids")
        if info["invalid_frozen_or_contamination_markers"]:
            structural_issues.append(f"{filename}: missing PENDING markers")
        # prompt duplicate tracking within and across suites
        seen_local: Dict[str, str] = {}
        local_dups = []
        for t in tasks:
            norm = _norm_prompt(t)
            if norm in seen_local:
                local_dups.append([seen_local[norm], t["id"]])
            else:
                seen_local[norm] = t["id"]
            prompt_owners.setdefault(norm, []).append(t["id"])
        info["duplicate_prompts_within_suite"] = local_dups
        if local_dups:
            structural_issues.append(f"{filename}: duplicate prompts within suite")
        # check schema and keyword-only/trivial-only gating
        check_schema_errors = []
        task_check_types: Counter = Counter()
        trivial_tasks = []
        for t in tasks:
            checks = t.get("checks") or []
            for c in checks:
                ctype = c.get("type") if isinstance(c, dict) else None
                task_check_types[str(ctype)] += 1
                err = _validate_check_schema(c)
                if err:
                    check_schema_errors.append({"task_id": t["id"], "error": err, "check": c})
            if t["eval_mode"] == "manual":
                continue
            declared = [c.get("type") for c in checks if isinstance(c, dict)]
            if declared and all(ct in TRIVIAL_ONLY_TYPES for ct in declared):
                entry = {
                    "task_id": t["id"], "suite_id": t.get("suite_id"), "eval_mode": t["eval_mode"],
                    "check_types": declared, "gated_auto_status": None, "statuses_observed": [],
                    "attempted_responses": 0, "any_auto_pass": False,
                }
                # Exercise the real anti-false-PASS auto layer with responses
                # crafted to satisfy each declared check.  A response that
                # passes all checks must still be gated to insufficient_checks.
                for resp in _candidate_responses(checks):
                    entry["attempted_responses"] += 1
                    res = evaluate_auto_layer(t, resp, _dummy_generation(), check_runner)
                    st = res.get("status")
                    if st not in entry["statuses_observed"]:
                        entry["statuses_observed"].append(st)
                    if st == "pass":
                        entry["any_auto_pass"] = True
                        break
                obs = entry["statuses_observed"]
                if entry["any_auto_pass"]:
                    entry["gated_auto_status"] = "pass"
                elif "insufficient_checks" in obs:
                    entry["gated_auto_status"] = "insufficient_checks"
                elif "error" in obs:
                    entry["gated_auto_status"] = "error"
                else:
                    entry["gated_auto_status"] = obs[0] if obs else None
                trivial_tasks.append(entry)
                keyword_only_tasks.append(entry)
                if entry["any_auto_pass"]:
                    keyword_only_violations.append(f"{t['id']}: keyword/trivial-only checks produced auto PASS (gate failed)")
        info["check_types"] = dict(sorted(task_check_types.items()))
        info["check_schema_errors"] = check_schema_errors
        info["trivial_only_check_tasks"] = trivial_tasks
        info["all_checks_disabled_tasks"] = [
            t["id"] for t in tasks
            if t["eval_mode"] != "manual"
            and (t.get("checks") or [])
            and all(c.get("type") in DISABLED_TYPES for c in t["checks"])
        ]
        if check_schema_errors:
            structural_issues.append(f"{filename}: {len(check_schema_errors)} check schema errors")
        suite_reports[filename] = info

    cross_suite_duplicate_prompts = [ids for ids in prompt_owners.values() if len(ids) > 1 and len(set(ids)) > 1]
    # Filter cross-suite duplicates to those actually from different suites
    by_id_suite = {t["id"]: t["suite_id"] for t in all_tasks}
    cross_suite_dups = []
    for ids in prompt_owners.values():
        if len(ids) > 1 and len({by_id_suite[i] for i in ids}) > 1:
            cross_suite_dups.append(ids)
    if cross_suite_dups:
        structural_issues.append("duplicate prompts across suites")
    duplicate_ids = sorted([i for i, c in all_ids.items() if c > 1])
    if duplicate_ids:
        structural_issues.append(f"duplicate ids across suites: {duplicate_ids[:5]}")

    overall_dims = sorted({t["dimension"] for t in all_tasks})
    missing_dims = [d for d in REQUIRED_DIMENSIONS_V3 if d not in overall_dims]
    if missing_dims:
        structural_issues.append(f"missing required V3 dimensions: {missing_dims}")
    overall_langs = Counter(t["lang"] for t in all_tasks)
    tool_tasks = [t for t in all_tasks if str(t.get("suite_id", "")).startswith("tool_use_mock")]
    tool_eval_path = project_root / "data" / "agent_skills" / "tool_use_v2" / "eval" / "tool_use_v2_eval.jsonl"
    tool_report = _audit_tool_use_mock(tool_tasks, tool_eval_path)
    if tool_report["fake_tool_use_results_detected"]:
        structural_issues.append("tool_use_mock suite integrity issues")

    leak_report: Dict[str, Any]
    if contamination_report is not None:
        s = contamination_report.get("summary", {})
        leak_report = {
            "source": "eval_v3/reports/contamination_audit_th07.json",
            "status": contamination_report.get("status"),
            "prompts_checked": contamination_report.get("prompts_total"),
            "exact_matches_total": s.get("exact_matches_total"),
            "unresolved_matches_total": s.get("unresolved_matches_total"),
            "note": "Exact matches in available training sources are reported here; full corpus is unavailable so contamination status stays BLOCKED_NEEDS_OWNER_TH-07.",
        }
    else:
        leak_report = {
            "source": None,
            "status": "NOT_RUN_YET_SEE_TH07_AUDIT",
            "note": "Run eval_v3.contamination_audit; suite audit does not claim zero train/eval leakage.",
        }

    blockers = [
        "All suites are not frozen (frozen_at contains PENDING / EVAL-02, EVAL-04).",
        "contamination_status PENDING_TH-07; full PASS corpus, benchmark splits and derived variants unavailable -> BLOCKED.",
        "TH-02 manual annotation absent (100/100 template rows unannotated).",
        "TH-05 manual ratings absent (0 completed of 142 rating slots); thresholds/agreement metrics undefined.",
        "TH-02/03/04/05/07/10 thresholds/protocols not approved; no evaluation PASS can be declared.",
        "50M V3 model artifacts absent -> real model evaluation runs impossible.",
    ]
    structural_ok = not structural_issues and not keyword_only_violations
    return {
        "schema": AUDIT_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "STRUCTURAL_AUDIT_PASS_WITH_BLOCKERS" if structural_ok else "STRUCTURAL_AUDIT_FAIL",
        "evaluation_pass_claimed": False,
        "structural_ok": structural_ok,
        "structural_issues": structural_issues,
        "suites": suite_reports,
        "totals": {
            "tasks": len(all_tasks),
            "ids_unique": len(duplicate_ids) == 0,
            "duplicate_ids": duplicate_ids,
            "languages": dict(sorted(overall_langs.items())),
            "dimensions_covered": overall_dims,
            "required_dimensions_missing": missing_dims,
            "all_suites_have_ru_and_en": all(
                set(r.get("languages", {})) >= {"ru", "en"} for r in suite_reports.values()
            ),
            "cross_suite_duplicate_prompts": cross_suite_dups,
            "manual_hybrid_auto_total": dict(Counter(t["eval_mode"] for t in all_tasks)),
        },
        "keyword_only_pass_check": {
            "policy": "V3 eval_contract_v2 TRIVIAL_ONLY_TYPES gating; any task whose declared checks are all trivial/keyword/format types must get insufficient_checks and never auto PASS",
            "trivial_only_tasks_checked": len(keyword_only_tasks),
            "violations": keyword_only_violations,
            "marginally_passed_by_trivial_only": False if not keyword_only_violations else True,
            "tasks": keyword_only_tasks,
        },
        "tool_use_mock": tool_report,
        "train_eval_leak_check": leak_report,
        "blockers": blockers,
        "notes": [
            "Manual-mode adapter tasks retain legacy checks but evaluate_auto_layer returns not_applicable_manual_only; they can never auto-pass.",
            "Legacy adapter code_tests checks are always disabled before check_runner; no generated code is executed.",
            "Structural audit success does not equal evaluation success or readiness.",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Audit Evaluation V3 suites")
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "suite_audit_v3.json"))
    ap.add_argument("--contamination-report", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "contamination_audit_th07.json"))
    args = ap.parse_args(argv)
    root = Path(args.root)
    cont = None
    cp = Path(args.contamination_report)
    if cp.is_file():
        cont = json.loads(cp.read_text(encoding="utf-8"))
    report = audit_suites(root, contamination_report=cont)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} status={report['status']} tasks={report['totals']['tasks']} issues={len(report['structural_issues'])} keyword_violations={len(report['keyword_only_pass_check']['violations'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
