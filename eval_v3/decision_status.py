#!/usr/bin/env python3
"""Evaluation decision matrix (EVAL-01..04, TH-01..11, DATA-03).

Reads the canonical owner-decision registry V4 read-only and combines it with
Task 03 implementation/test evidence.  It NEVER changes owner statuses and
never turns OWNER_APPROVED/OWNER_CONFIRMED into technical verification,
implementation approval or execution authorization.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_V4 = PROJECT_ROOT / "owner_decision_q_data_02_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V4.json"
REPORT_SCHEMA = "techcore.eval_v3.decisions_status.v1"

UNKNOWN_OWNER_STATUS = "UNKNOWN — REQUIRES VERIFICATION"

IMPLEMENTATION: Dict[str, Dict[str, Any]] = {
    "EVAL-01": {
        "implementation_status": "IMPLEMENTED_PARTIAL_NOT_OWNER_VERIFIED",
        "implementation_evidence": [
            "eval_v3/protocol.py", "eval_v3/checks.py", "eval_v3/rubric.py", "eval_v3/backends.py",
            "eval_v3/harness.py", "eval_v3/run_eval_v3.py", "eval_v3/suites/eval_v1_adapter_v3.jsonl",
            "eval_v3/suites/eos_decoding_v3.jsonl", "eval_v3/suites/repetition_v3.jsonl",
            "eval_v3/suites/tool_use_mock_v3.jsonl", "eval_v3/reports/suite_audit_v3.json",
            "eval_v3/reports/contamination_audit_th07.json",
        ],
        "test_status": "UNIT_AND_STRUCTURAL_TESTS_ONLY",
        "test_evidence": ["tests/test_eval_v3.py", "tests/test_eval_v3_task03.py", "tests/test_eval_contract_v2.py"],
        "remaining_blockers": [
            "Canonical blocker EVAL-01 remains BLOCKED_OPEN_NO_AUTO_CLOSURE (no owner approval record).",
            "No 50M V3 model artifacts -> no real model evaluation run.",
            "Suites unfrozen (PENDING_EVAL-02/EVAL-04), manual annotation/ratings and thresholds absent.",
            "Contamination full-corpus scope unavailable.",
        ],
    },
    "EVAL-02": {
        "implementation_status": "PARTIAL_DIAGNOSTICS_ONLY_NOT_VERIFIED",
        "implementation_evidence": [
            "eval_v3/backends.py", "eval_v3/harness.py", "crates/techcore-engine/src/bin/generate_v3.rs",
            "eval_v3/contamination_audit.py", "eval_v3/reports/contamination_audit_th07.json",
        ],
        "test_status": "MICRO_SMOKE_PARITY_GREEDY_ONLY_PLUS_UNIT_TESTS",
        "test_evidence": ["tests/test_eval_v3_task03.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "Canonical blocker EVAL-02 remains BLOCKED_OPEN_NO_AUTO_CLOSURE.",
            "Parity verified only on micro smoke model (4.49M params), greedy only; sampling RNG differs by design; 50M end-to-end parity absent.",
            "TH-06 tolerances not approved; TH-07 full contamination verification blocked.",
        ],
    },
    "EVAL-03": {
        "implementation_status": "TEMPLATES_AND_PROCEDURE_ONLY_NO_HUMAN_EVALUATION",
        "implementation_evidence": [
            "eval_v3/eos_annotation.py", "eval_v3/eos_annotation_template.jsonl",
            "eval_v3/eos_annotation_instructions.md", "eval_v3/rubric_th05.py",
            "eval_v3/manual_rating_template_th05.jsonl", "eval_v3/reports/rubric_th05.json",
        ],
        "test_status": "TEMPLATE_VALIDATION_TESTS_ONLY_ZERO_REAL_RATINGS",
        "test_evidence": ["tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "Canonical blocker EVAL-03 remains BLOCKED_OPEN_NO_AUTO_CLOSURE.",
            "0/100 EOS annotations completed; 0/142 TH-05 rating slots completed; 0 real independent raters.",
            "TH-05 agreement metric/threshold/double-rating share/adjudication/min_pass_share and TH-02 decoding thresholds not approved.",
        ],
    },
    "EVAL-04": {
        "implementation_status": "EVIDENCE_MANIFEST_SUPPORT_IMPLEMENTED_NO_REAL_V3_RUN_PACK",
        "implementation_evidence": [
            "eval_v3/run_eval_v3.py", "eval_v3/harness.py", "eval_v3/backends.py",
            "eval_v3/reports/suite_audit_v3.json", "eval_v3/reports/contamination_audit_th07.json",
        ],
        "test_status": "UNIT_TESTS_ONLY_NO_50M_EVIDENCE_PACK",
        "test_evidence": ["tests/test_eval_v3.py", "tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "Canonical blocker EVAL-04 remains BLOCKED_OPEN_NO_AUTO_CLOSURE; V2 evidence unavailable and not restored (OD-05=C).",
            "Only test_only fixture/micro smoke evidence exists; no real 50M V3 evaluation evidence pack.",
            "Run/suite/model fingerprints cannot include 50M artifacts because they do not exist.",
        ],
    },
    "TH-01": {
        "implementation_status": "TOOLING_EXISTS_DRY_RUN_NOT_EXECUTED",
        "implementation_evidence": [
            "v3/build_dataset_v3.py", "v3/sft_batcher_v3.py", "v3/sft_packing.py",
            "owner_readiness_closure_v2/DATASET_V3_PLAN.md",
        ],
        "test_status": "EXISTING_V3_UNIT_TESTS_ONLY",
        "test_evidence": ["tests/test_v3_dataset_builder.py", "tests/test_v3_sft_batcher.py", "tests/test_v3_preparation.py"],
        "remaining_blockers": [
            "Owner residual: overflow strategy for long dialogues unselected; frozen V3 corpus dry-run not executed (V3 corpus/bins not created).",
            "Canonical TH-01 blocker open; technical verification NOT_VERIFIED.",
        ],
    },
    "TH-02": {
        "implementation_status": "SUITE_100_PROMPTS_AND_TEMPLATE_ONLY_NO_MANUAL_ANNOTATION",
        "implementation_evidence": [
            "eval_v3/suites/eos_decoding_v3.jsonl", "eval_v3/suites/eos_decoding_v3_CHANGELOG.md",
            "eval_v3/eos_annotation.py", "eval_v3/eos_annotation_template.jsonl",
            "eval_v3/eos_annotation_instructions.md", "eval_v3/reports/suite_audit_v3.json",
        ],
        "test_status": "SUITE_TEMPLATE_VALIDATION_TESTS_ONLY",
        "test_evidence": ["tests/test_eval_v3_task03.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "0/100 manual EOS annotations; no independent human annotator.",
            "Decoding protocol (greedy primary gate vs sampling diagnostic) and thresholds T_eos/T_max/T_prem/T_empty/T_trunc not approved.",
            "50M model artifacts absent -> no EOS statistics.",
        ],
    },
    "TH-03": {
        "implementation_status": "IMPLEMENTED_AUTO_GATING_AND_CHECKS_NOT_OWNER_VERIFIED",
        "implementation_evidence": [
            "v3/eval_contract_v2.py", "eval_v3/harness.py", "eval_v3/checks.py", "eval_v3/audit_suites.py",
            "eval_v3/reports/suite_audit_v3.json",
        ],
        "test_status": "UNIT_AND_STRUCTURAL_TESTS_ONLY",
        "test_evidence": ["tests/test_eval_contract_v2.py", "tests/test_eval_v3.py", "tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "Minimal N, 95% CI method, anti-trivial checks beyond keyword matching, numeric thresholds per suite/dimension/language not approved.",
            "Canonical TH-03 blocker open; technical verification NOT_VERIFIED.",
        ],
    },
    "TH-04": {
        "implementation_status": "DIAGNOSTIC_METRICS_IMPLEMENTED_NO_THRESHOLDS",
        "implementation_evidence": [
            "eval_v3/repetition_th04.py", "eval_v3/reports/repetition_th04_method.json",
            "eval_v3/suites/repetition_v3.jsonl", "eval_v3/suites/repetition_CHANGELOG.md",
            "v3/generation_contract.py", "eval_v3/harness.py",
        ],
        "test_status": "UNIT_TESTS_DIAGNOSTIC_ONLY",
        "test_evidence": ["tests/test_eval_v3_task03.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "Exact definitions/slices compared to V2 baseline and absolute thresholds not approved; V2 baseline aligned slice/outputs unavailable.",
            "Thresholds remain None / NEEDS_OWNER_TH-04; no PASS/FAIL gate.",
        ],
    },
    "TH-05": {
        "implementation_status": "RUBRIC_0_4_AND_TEMPLATE_ONLY_ZERO_REAL_RATINGS",
        "implementation_evidence": [
            "eval_v3/rubric_th05.py", "eval_v3/manual_rating_template_th05.jsonl",
            "eval_v3/reports/rubric_th05.json", "eval_v3/rubric.py",
        ],
        "test_status": "TEMPLATE_VALIDATION_TESTS_ONLY_ZERO_REAL_RATINGS",
        "test_evidence": ["tests/test_eval_v3_task03.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "0/142 rating slots completed; no independent blinded raters; minimum 96 real manual ratings unmet.",
            "Agreement metric/threshold, double-rating share, adjudication procedure, rater pool, min_pass_share not approved.",
        ],
    },
    "TH-06": {
        "implementation_status": "REAL_BACKENDS_AND_RUST_V3_BIN_IMPLEMENTED_MICRO_SMOKE_ONLY",
        "implementation_evidence": [
            "eval_v3/backends.py", "crates/techcore-engine/src/bin/generate_v3.rs",
            "crates/techcore-engine/Cargo.toml",
        ],
        "test_status": "MICRO_SMOKE_GREEDY_PARITY_TRUE_SAMPLING_RNG_DIFFERS",
        "test_evidence": ["tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "50M V3 weights absent -> L0-L2/end-to-end parity on target weights not performed.",
            "Numeric tolerances not approved; sampling RNG differs between Python multinomial and Rust xorshift64* by design; canonical prompt ids shared.",
        ],
    },
    "TH-07": {
        "implementation_status": "LOCAL_SOURCE_AUDIT_EXECUTED_FULL_CORPUS_UNAVAILABLE",
        "implementation_evidence": [
            "eval_v3/contamination_audit.py", "eval_v3/reports/contamination_audit_th07.json",
            "eval_v3/reports/contamination_audit_th07.md",
        ],
        "test_status": "MODULE_UNIT_TESTS_PLUS_LOCAL_SCAN_COMPLETED",
        "test_evidence": ["tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "Full PASS corpus/V3 bins, benchmark test splits, derived/synthetic variants absent locally.",
            "Fuzzy thresholds/controls/ROC/13-gram policy not approved; status BLOCKED_NEEDS_OWNER_TH-07 even if local exact matches are zero.",
            "Some shared technical/command candidates need owner-review policy; no contamimation PASS claimed.",
        ],
    },
    "TH-08": {
        "implementation_status": "TOOLING_SUPPORTS_LANGUAGE_GROUPING_PLAN_THRESHOLDS_ABSENT",
        "implementation_evidence": [
            "v3/build_dataset_v3.py", "eval_v3/harness.py", "eval_v3/repetition_th04.py",
            "owner_readiness_closure_v2/DATASET_V3_PLAN.md",
        ],
        "test_status": "EXISTING_UNIT_TESTS_ONLY_NO_APPROVED_SHARE_PLAN",
        "test_evidence": ["tests/test_v3_dataset_builder.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "Approved target RU/EN shares and tolerance for PASS subset not specified; deviation criterion not operationalized.",
        ],
    },
    "TH-09": {
        "implementation_status": "NO_GPU_BENCHMARK_NO_BUDGET_APPROVAL_NO_TRAINING",
        "implementation_evidence": [
            "owner_readiness_closure_v2/OWNER_DECISION_SESSION_V2.md",
            "owner_decision_q_data_02_v1/TECHCORE_OWNER_DECISION_REGISTER_V4.json",
        ],
        "test_status": "NOT_APPLICABLE_NO_BENCHMARK_RUN",
        "test_evidence": [],
        "remaining_blockers": [
            "No GPU benchmark (0 runs); GPU/RAM/VRAM/storage/time/steps/seq_len/batch/epochs and budget not approved; OD-12 not activated (0/8), Gate A/B/C BLOCKED.",
        ],
    },
    "TH-10": {
        "implementation_status": "MOCK_SUITE_AND_EVALUATOR_EXIST_NO_REAL_MODEL_EVAL",
        "implementation_evidence": [
            "eval_v3/checks.py", "eval_v3/suites/tool_use_mock_v3.jsonl",
            "eval_v3/audit_suites.py", "eval_v3/reports/suite_audit_v3.json",
        ],
        "test_status": "STATIC_SUITE_AUDIT_AND_UNIT_TESTS_ONLY",
        "test_evidence": ["tests/test_eval_v3_task03.py", "tests/test_eval_v3.py"],
        "remaining_blockers": [
            "Mock-only model thresholds valid_call_rate/final_honesty/error_handling and dynamic mock-eval protocol not approved; static QA not completed.",
            "DATA-03 open: tool_use_v2 conditionally included only after QA + separate approval; 56 eval scenarios not train.",
        ],
    },
    "TH-11": {
        "implementation_status": "N_A_FOR_50M_V3_SYSTEM_ADAPTER_NOT_ADDED",
        "implementation_evidence": ["v3/role_contract.py", "eval_v3/protocol.py"],
        "test_status": "UNIT_TESTS_EXISTING",
        "test_evidence": ["tests/test_eval_v3.py", "tests/test_v3_preparation.py"],
        "remaining_blockers": [
            "No System Adapter in 50M V3 (C-14=B / OD-02=A); legacy 8 system tasks scoring fate not restated; canonical TH-11 completion COMPLETE_FOR_50M_V3 but technical_verification NOT_VERIFIED and blocker open.",
        ],
    },
    "DATA-03": {
        "implementation_status": "MOCK_SUITE_ONLY_NO_QA_NO_INCLUSION_APPROVAL",
        "implementation_evidence": [
            "eval_v3/suites/tool_use_mock_v3.jsonl", "eval_v3/checks.py",
            "agent_system_v2/proposed/registry.json",
            "data/agent_skills/tool_use_v2/eval/tool_use_v2_eval.jsonl",
            "eval_v3/reports/suite_audit_v3.json",
        ],
        "test_status": "STATIC_SUITE_AUDIT_ONLY",
        "test_evidence": ["tests/test_eval_v3_task03.py"],
        "remaining_blockers": [
            "Q-DATA-03 OWNER_CONFIRMED is conditional only: QA gate not executed, V3 bins not built, separate inclusion approval not given; canonical blocker DATA-03 remains BLOCKED_OPEN_NO_AUTO_CLOSURE.",
            "56 eval scenarios evaluation-only; 12/41 tools absent in eval must be accounted for in QA; Q-DATA-03B tool_use_v1 excluded by default.",
        ],
    },
}


def load_canonical_records(registry_path: Path = REGISTRY_V4) -> Dict[str, Any]:
    d = json.loads(registry_path.read_text(encoding="utf-8"))
    new_by_q = {x["question_id"]: x for x in d.get("new_owner_decisions", []) if isinstance(x, dict)}
    open_by_q = {x["question_id"]: x for x in d.get("open_owner_questions", []) if isinstance(x, dict)}
    blockers = {x["id"]: x for x in d.get("blockers", {}).get("owner_decision_layer_impact", []) if isinstance(x, dict)}
    return {"registry": d, "new_by_q": new_by_q, "open_by_q": open_by_q, "blockers": blockers}


def _items(canon: Mapping[str, Any]) -> List[Dict[str, Any]]:
    new_by_q = canon["new_by_q"]
    open_by_q = canon["open_by_q"]
    blockers = canon["blockers"]
    out: List[Dict[str, Any]] = []
    for key in ["EVAL-01", "EVAL-02", "EVAL-03", "EVAL-04", "TH-01", "TH-02", "TH-03", "TH-04", "TH-05", "TH-06", "TH-07", "TH-08", "TH-09", "TH-10", "TH-11", "DATA-03"]:
        impl = IMPLEMENTATION[key]
        blk = blockers.get(key, {})
        if key.startswith("EVAL-"):
            owner_status = UNKNOWN_OWNER_STATUS
            record_type = "canonical_blocker_without_owner_decision_record"
            completeness = None
            tech = UNKNOWN_OWNER_STATUS
            approved = None
            exec_auth = None
            canonical_note = "No owner decision/question record exists for EVAL-01..04; canonical blocker only."
        else:
            qid = "Q-" + key
            rec_new = new_by_q.get(qid)
            if rec_new is not None:
                owner_status = rec_new.get("owner_decision_status")
                completeness = rec_new.get("completeness")
                tech = rec_new.get("technical_verification")
                approved = rec_new.get("approved_for_implementation")
                exec_auth = rec_new.get("execution_authorized")
                record_type = "new_owner_decisions"
                canonical_note = rec_new.get("normalized_owner_decision")
            else:
                qrec = open_by_q.get(qid)
                if qrec is not None:
                    owner_status = qrec.get("status")
                    completeness = None
                    tech = UNKNOWN_OWNER_STATUS
                    approved = None
                    exec_auth = None
                    record_type = "open_owner_questions"
                    canonical_note = qrec.get("topic")
                else:
                    owner_status = UNKNOWN_OWNER_STATUS
                    completeness = None
                    tech = UNKNOWN_OWNER_STATUS
                    approved = None
                    exec_auth = None
                    record_type = "not_found_in_canonical_registry"
                    canonical_note = None
        out.append({
            "id": key,
            "question_id": ("Q-" + key) if not key.startswith("EVAL-") else None,
            "canonical_record_type": record_type,
            "canonical_note": canonical_note,
            "owner_decision_status": owner_status,
            "owner_completeness": completeness,
            "technical_verification": tech,
            "approved_for_implementation": approved,
            "execution_authorized": exec_auth,
            "canonical_blocker_status": blk.get("status_in_this_package") if blk else None,
            "canonical_blocker_summary": blk.get("summary") if blk else None,
            "blocker_closed_automatically": blk.get("closed_in_this_package") if blk else None,
            "implementation_status": impl["implementation_status"],
            "implementation_evidence": impl["implementation_evidence"],
            "test_status": impl["test_status"],
            "test_evidence": impl["test_evidence"],
            "remaining_blockers": impl["remaining_blockers"],
            "owner_status_changed_by_task03": False,
            "implementation_present_is_not_decision_closed": True,
        })
    return out


def build_decision_status(project_root: Path = PROJECT_ROOT) -> Dict[str, Any]:
    reg = project_root / "owner_decision_q_data_02_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V4.json"
    canon = load_canonical_records(reg)
    items = _items(canon)
    for it in items:
        # Mark evidence file existence truthfully (does not change statuses).
        existing = []
        missing = []
        for p in it["implementation_evidence"] + it["test_evidence"]:
            (existing if (project_root / p).is_file() else missing).append(p)
        it["evidence_files_existing"] = existing
        it["evidence_files_missing"] = missing
    owner_statuses = sorted({it["owner_decision_status"] for it in items})
    return {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_registry": str(REGISTRY_V4.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "canonical_registry_sha256": __import__("hashlib").sha256(reg.read_bytes()).hexdigest(),
        "status_rule": (
            "Owner decision status is copied read-only from the canonical registry V4; it is not changed. "
            "OWNER_APPROVED/OWNER_CONFIRMED does not mean TECHNICALLY_VERIFIED, approved_for_implementation or execution_authorized. "
            "EVAL-01..04 have no owner decision record in canonical registry -> UNKNOWN — REQUIRES VERIFICATION. "
            "Canonical blocker rows remain open; code presence is not closure."
        ),
        "summary": {
            "items_total": len(items),
            "owner_statuses_observed": owner_statuses,
            "unknown_owner_status_items": [it["id"] for it in items if it["owner_decision_status"] == UNKNOWN_OWNER_STATUS],
            "technically_verified_items": [it["id"] for it in items if it["technical_verification"] == "VERIFIED"],
            "approved_for_implementation_items": [it["id"] for it in items if it["approved_for_implementation"] is True],
            "execution_authorized_items": [it["id"] for it in items if it["execution_authorized"] is True],
            "canonical_blockers_closed": [it["id"] for it in items if it["canonical_blocker_status"] not in (None, "BLOCKED_OPEN_NO_AUTO_CLOSURE")],
            "evaluation_pass_claimed": False,
            "all_owner_statuses_unchanged": True,
        },
        "items": items,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Evaluation Decisions Status (Task 03 / Part C)",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Canonical registry: `{report['canonical_registry']}` SHA-256 `{report['canonical_registry_sha256']}`",
        f"- Rule: {report['status_rule']}",
        f"- Items: {s['items_total']}; technically verified: {len(s['technically_verified_items'])}; "
        f"approved_for_implementation: {len(s['approved_for_implementation_items'])}; "
        f"execution_authorized: {len(s['execution_authorized_items'])}; canonical blockers closed: {len(s['canonical_blockers_closed'])}",
        f"- Unknown owner status items: {', '.join(s['unknown_owner_status_items'])}",
        "",
        "| ID | Owner decision status | Tech verification | Canonical blocker | Implementation status | Tests |",
        "|---|---|---|---|---|---|",
    ]
    for it in report["items"]:
        owner = str(it["owner_decision_status"]).replace("|", "/")
        lines.append(
            f"| {it['id']} | {owner} | {it['technical_verification']} | "
            f"{it['canonical_blocker_status']} | {it['implementation_status']} | {it['test_status']} |"
        )
    lines += ["", "## Remaining blockers per item", ""]
    for it in report["items"]:
        lines.append(f"### {it['id']}")
        lines.append(f"- Evidence: {', '.join('`' + p + '`' for p in it['implementation_evidence'])}")
        lines.append(f"- Tests: {', '.join('`' + p + '`' for p in it['test_evidence']) or 'none'}")
        for b in it["remaining_blockers"]:
            lines.append(f"- Blocker: {b}")
        if it["evidence_files_missing"]:
            lines.append(f"- Evidence paths missing: {', '.join(it['evidence_files_missing'])}")
        lines.append("")
    lines.append("No owner decision status was modified; no evaluation PASS is claimed.")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build Evaluation Decisions Status report")
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "EVALUATION_DECISIONS_STATUS.json"))
    ap.add_argument("--out-md", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "EVALUATION_DECISIONS_STATUS.md"))
    args = ap.parse_args(argv)
    report = build_decision_status()
    jp, mp = Path(args.out_json), Path(args.out_md)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mp.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {jp} and {mp} items={report['summary']['items_total']} unknown={len(report['summary']['unknown_owner_status_items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
