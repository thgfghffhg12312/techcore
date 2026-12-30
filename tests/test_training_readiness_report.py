#!/usr/bin/env python3
"""Consistency tests for the TechCore 50M V3 training readiness report (Task 03 / Part E).

Read-only: verifies that the Markdown report and the machine-readable JSON are
consistent with each other and with canonical owner-decision records.  Does not
modify registries, does not train, does not use GPU/network.
"""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "reports" / "TECHCORE_50M_V3_TRAINING_READINESS.md"
JSON_PATH = ROOT / "reports" / "techcore_50m_v3_training_readiness.json"
V4_PATH = ROOT / "owner_decision_q_data_02_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V4.json"
V5_PATH = ROOT / "pre_training_readiness_closure_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V5.json"
EVAL_STATUS_PATH = ROOT / "eval_v3" / "reports" / "EVALUATION_DECISIONS_STATUS.json"
CAND_PATH = ROOT / "data" / "research_acquisition_v3_extended" / "sources_candidates_extended.json"
SUITE_AUDIT_PATH = ROOT / "eval_v3" / "reports" / "suite_audit_v3.json"
CONTAM_PATH = ROOT / "eval_v3" / "reports" / "contamination_audit_th07.json"

STATUSES = ("READY", "BLOCKED", "NEEDS_OWNER")
SECTION_ORDER = [
    "A_architecture_and_model",
    "B_dataset",
    "C_training_pipeline",
    "D_evaluation",
    "E_bundle_and_deployment_preparation",
    "F_legal_and_ownership",
    "G_compute",
]
SECTION_TITLES = [
    "A. Architecture and model",
    "B. Dataset",
    "C. Training pipeline",
    "D. Evaluation",
    "E. Bundle and deployment preparation",
    "F. Legal and ownership",
    "G. Compute",
]


def _load(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TrainingReadinessReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = _load(JSON_PATH)
        cls.md = MD_PATH.read_text(encoding="utf-8")
        cls.v4 = _load(V4_PATH)
        cls.v5 = _load(V5_PATH)
        cls.eval_status = _load(EVAL_STATUS_PATH)
        cls.cand = _load(CAND_PATH)
        cls.suite_audit = _load(SUITE_AUDIT_PATH)
        cls.contam = _load(CONTAM_PATH)

    # ---------------------------------------------------------------- structure
    def test_schema_statuses_sections_and_counts(self):
        rep = self.report
        self.assertEqual(rep["schema"], "techcore.training_readiness.v1")
        self.assertEqual(rep["status_model"]["allowed"], list(STATUSES))
        self.assertEqual(list(rep["sections"].keys()), SECTION_ORDER)
        total = 0
        by_status = {s: 0 for s in STATUSES}
        for key, sec in rep["sections"].items():
            self.assertIn(sec["status"], STATUSES)
            self.assertEqual(sec["title"], SECTION_TITLES[SECTION_ORDER.index(key)])
            self.assertTrue(sec["items"])
            local = {s: 0 for s in STATUSES}
            ids = []
            for it in sec["items"]:
                self.assertIn(it["status"], STATUSES)
                self.assertTrue(it["evidence"], it["id"])
                self.assertTrue(it["title"].strip(), it["id"])
                if it["status"] == "READY":
                    self.assertIsNone(it["blocking_condition"] if "blocking_condition" in it else None, it["id"])
                else:
                    self.assertIsInstance(it["blocking_condition"], str, it["id"])
                    self.assertTrue(it["blocking_condition"].strip(), it["id"])
                local[it["status"]] += 1
                by_status[it["status"]] += 1
                total += 1
                ids.append(it["id"])
            self.assertEqual(len(ids), len(set(ids)), key)
            self.assertEqual(sec["counts"], local, key)
            expected = "BLOCKED" if local["BLOCKED"] else ("NEEDS_OWNER" if local["NEEDS_OWNER"] else "READY")
            self.assertEqual(sec["status"], expected, key)
            self.assertEqual(sum(sec["counts"].values()), len(sec["items"]), key)
        self.assertEqual(rep["counts"], dict(by_status, total=total))
        self.assertEqual(rep["counts"]["total"], 80)
        self.assertEqual(rep["counts"]["BLOCKED"], 25)
        self.assertEqual(rep["counts"]["NEEDS_OWNER"], 19)
        self.assertEqual(rep["counts"]["READY"], 36)

    def test_verdict_and_invariants(self):
        v = self.report["verdict"]
        self.assertEqual(v["overall_status"], "BLOCKED")
        self.assertEqual(v["training_readiness"], "NOT_READY_FOR_TRAINING")
        self.assertEqual(v["ready_for_training"], "NO")
        self.assertFalse(v["ready_means_permission"])
        self.assertEqual(v["gates"], {"A": "BLOCKED", "B": "BLOCKED", "C": "BLOCKED"})
        self.assertEqual(v["od12"]["confirmation_status"], "CONDITIONAL_CONSENT")
        self.assertEqual(v["od12"]["execution_status"], "NOT_ACTIVATED")
        self.assertEqual(v["od12"]["activation_conditions_met"], "0/8")
        self.assertFalse(v["od12"]["activation_performed"])
        self.assertEqual(v["readiness_conditions_met"], "0/12")
        self.assertFalse(v["final_training_start_authorization_required_created"])
        self.assertEqual(v["training_runs"], 0)
        self.assertEqual(v["gpu_benchmark_runs"], 0)
        self.assertEqual(v["cloud_spend_usd"], 0)
        for key in (
            "production_bins_created", "production_corpus_created_or_frozen",
            "owner_decisions_signed", "tos_accepted", "gpu_rented",
            "sources_included_in_production",
        ):
            self.assertFalse(v[key], key)
        inv = self.report["invariants"]
        self.assertTrue(inv["only_three_readiness_statuses"])
        self.assertTrue(inv["owner_statuses_unchanged"])
        self.assertTrue(inv["owner_approvals_not_signed"])
        self.assertTrue(inv["od12_not_activated"])
        self.assertTrue(inv["gates_a_b_c_blocked"])
        self.assertTrue(inv["training_not_started"])
        self.assertTrue(inv["production_bins_not_created"])
        self.assertTrue(inv["production_corpus_not_frozen"])
        self.assertTrue(inv["gpu_not_rented"])
        self.assertTrue(inv["no_costs_incurred"])
        self.assertTrue(inv["sources_not_included_in_production"])

    def test_split_readiness_is_separate_and_not_percentage(self):
        sr = self.report["split_readiness"]
        self.assertEqual(
            list(sr.keys()),
            ["engineering", "data", "evaluation", "legal", "compute", "training_authorization"],
        )
        for key, val in sr.items():
            self.assertIn(val["status"], STATUSES, key)
            self.assertTrue(val["summary"].strip(), key)
            self.assertTrue(val["evidence"], key)
            self.assertNotIn("%", val["summary"], key)
        self.assertEqual(sr["legal"]["status"], "BLOCKED")
        self.assertEqual(sr["compute"]["status"], "BLOCKED")
        self.assertEqual(sr["data"]["status"], "BLOCKED")
        self.assertEqual(sr["evaluation"]["status"], "BLOCKED")
        self.assertEqual(sr["engineering"]["status"], "BLOCKED")
        self.assertEqual(sr["training_authorization"]["status"], "NEEDS_OWNER")

    def test_canonical_sources_hashes_match_current_files(self):
        for rel, meta in self.report["canonical_sources"].items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(p.stat().st_size, meta["bytes"], rel)
            self.assertEqual(_sha256(p), meta["sha256"], rel)
        cs = self.report["canonical_snapshot"]
        self.assertEqual(cs["registry_v4"]["sha256"], _sha256(V4_PATH))
        self.assertEqual(cs["registry_v4"]["gates_and_execution_status"], self.v4["gates_and_execution_status"])
        self.assertEqual(cs["registry_v4"]["legal_status"], self.v4["legal_status"])
        self.assertEqual(cs["registry_v4"]["data_scope_status"], self.v4["data_scope_status"])
        self.assertEqual(cs["registry_v4"]["quarantine_status"], self.v4["quarantine_status"])
        self.assertEqual(cs["registry_v4"]["aste_status"], self.v4["aste_status"])
        self.assertEqual(cs["registry_v5_readiness_verdict"], self.v5["readiness_verdict"])
        self.assertEqual(cs["evaluation_decisions"]["summary"], self.eval_status["summary"])
        self.assertEqual(
            cs["suite_audit"]["status"], self.suite_audit["status"]
        )
        self.assertEqual(cs["contamination_th07"]["status"], self.contam["status"])
        self.assertIsNone(cs["contamination_th07"]["thresholds"])

    # ---------------------------------------------------------------- owner actions
    def test_dataset_and_legal_rows_use_canonical_statuses(self):
        oa = self.report["owner_action_required"]
        rows = {r["id"]: r for r in oa["dataset_and_legal"]}
        required_ids = [
            "Q-SCOPE-01", "Q-DATA-06", "Q-TH-01 (overflow residual)", "Q-LEG-01", "Q-LEG-02",
            "Q-LEG-03", "Q-LEG-04", "Q-LEG-05", "Q-LEG-06", "PA-02",
            "NOTICE/attribution requirements", "ShareAlike policy", "ToS restrictions",
            "Production source allowlist", "BLK-01", "BLK-02", "BLK-03", "BLK-05",
            "Synthetic data provenance and rights", "DATA-01", "DATA-02",
            "Q-DATA-03B", "DATA-04", "DATA-05", "Q-QUAR-01",
            "Q-ASTE-01…05", "Q-C07-* (16 details)",
        ]
        for rid in required_ids:
            self.assertIn(rid, rows, rid)
            self.assertTrue(rows[rid]["current_status"].strip(), rid)
            self.assertTrue(rows[rid]["required_action"].strip(), rid)
            self.assertTrue(rows[rid]["evidence"].strip(), rid)
            self.assertTrue(rows[rid]["blocks_training"].strip(), rid)
        q = {x["question_id"]: x for x in self.v4["open_owner_questions"]}
        self.assertEqual(rows["Q-SCOPE-01"]["current_status"], q["Q-SCOPE-01"]["status"])
        self.assertEqual(rows["Q-DATA-06"]["current_status"], q["Q-DATA-06"]["status"])
        self.assertEqual(rows["Q-LEG-03"]["current_status"], q["Q-LEG-03"]["status"])
        self.assertEqual(rows["PA-02"]["current_status"], self.v4["legal_status"]["pa02"])
        self.assertIn("NOTICE=ABSENT", rows["NOTICE/attribution requirements"]["current_status"])
        self.assertIn(self.v4["legal_status"]["share_alike"], rows["ShareAlike policy"]["current_status"])
        self.assertIn(self.v4["legal_status"]["tos"], rows["ToS restrictions"]["current_status"])
        for blk in ("BLK-01", "BLK-02", "BLK-03", "BLK-05"):
            self.assertEqual(rows[blk]["current_status"], "BLOCKED_OPEN_NO_AUTO_CLOSURE")
            self.assertIn(blk, self.v4["legal_status"]["blockers_open"])
        for qid in ("Q-LEG-01", "Q-LEG-02", "Q-LEG-04", "Q-LEG-05", "Q-LEG-06", "Q-DATA-03B"):
            self.assertIn("OWNER_CONFIRMED", rows[qid]["current_status"], qid)
        for bid, qid in (("DATA-01", "Q-DATA-01"), ("DATA-02", "Q-DATA-02"), ("DATA-04", "Q-DATA-04"), ("DATA-05", "Q-DATA-05")):
            self.assertIn(qid + " OWNER_CONFIRMED", rows[bid]["current_status"], bid)
            self.assertTrue(rows[bid]["current_status"].startswith(qid), bid)
        self.assertIn("BLOCKED_OPEN_NO_AUTO_CLOSURE", rows["DATA-01"]["current_status"])
        self.assertIn("RESOLVED_N/A_EXCLUDED_FROM_50M_V3_BY_OWNER_DECISION", rows["DATA-02"]["current_status"])
        self.assertIn("BLOCKED_OPEN_NO_AUTO_CLOSURE", rows["DATA-04"]["current_status"])
        self.assertIn("BLOCKED_OPEN_NO_AUTO_CLOSURE", rows["DATA-05"]["current_status"])
        self.assertIn("OWNER_APPROVED (PARTIAL)", rows["Q-TH-01 (overflow residual)"]["current_status"])
        self.assertIn("overflow strategy OPEN", rows["Q-TH-01 (overflow residual)"]["current_status"])

    def test_technical_and_evaluation_rows_match_canonical_records(self):
        oa = self.report["owner_action_required"]
        rows = {r["id"]: r for r in oa["technical_and_evaluation"]}
        eval_items = {it["id"]: it for it in self.eval_status["items"]}
        for qid in [f"TH-{i:02d}" for i in range(1, 12)] + ["DATA-03"]:
            self.assertIn(qid, rows, qid)
            it = eval_items[qid]
            cur = rows[qid]["current_status"]
            self.assertIn(it["owner_decision_status"], cur, qid)
            self.assertIn(f"TECHNICAL_VERIFICATION={it['technical_verification']}", cur, qid)
            self.assertIn("BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE", cur, qid)
            self.assertIn("APPROVED_FOR_IMPLEMENTATION=false", cur, qid)
            self.assertIn("EXECUTION_AUTHORIZED=false", cur, qid)
            if it.get("owner_completeness"):
                self.assertIn(f"({it['owner_completeness']})", cur, qid)
        self.assertIn("OWNER_CONFIRMED (EXPLICIT_ANSWER)", rows["DATA-03"]["current_status"])
        for qid in [f"EVAL-{i:02d}" for i in range(1, 5)]:
            self.assertIn(qid, rows, qid)
            cur = rows[qid]["current_status"]
            self.assertIn("UNKNOWN — REQUIRES VERIFICATION (no owner decision record)", cur, qid)
            self.assertIn("BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE", cur, qid)
            self.assertIn(qid, self.eval_status["summary"]["unknown_owner_status_items"])
        self.assertEqual(len(eval_items), 16)
        self.assertEqual(self.eval_status["summary"]["technically_verified_items"], [])
        self.assertEqual(self.eval_status["summary"]["approved_for_implementation_items"], [])
        self.assertEqual(self.eval_status["summary"]["execution_authorized_items"], [])
        self.assertEqual(self.eval_status["summary"]["canonical_blockers_closed"], [])
        for i in range(1, 14):
            oid = f"OD-{i:02d}"
            self.assertIn(oid, rows, oid)
            self.assertTrue(rows[oid]["required_action"].strip(), oid)
        ods = {od["id"]: od for od in self.v4["preserved_owner_decisions"]["formal_owner_decisions_od_01_13"]}
        self.assertEqual(len(ods), 13)
        for oid, od in ods.items():
            cur = rows[oid]["current_status"]
            self.assertIn(od["confirmation_status"], cur, oid)
            self.assertIn(f"TECHNICAL_VERIFICATION={od['technical_verification_status']}", cur, oid)
            self.assertIn(f"IMPLEMENTATION_APPROVAL={od['implementation_approval_status']}", cur, oid)
            self.assertIn(f"EXECUTION_AUTHORIZATION={od['execution_authorization_status']}", cur, oid)
        cur12 = rows["OD-12"]["current_status"]
        self.assertIn("CONDITIONAL_CONSENT", cur12)
        self.assertIn("NOT_ACTIVATED", cur12)
        self.assertIn("(0/8)", cur12)
        self.assertIn("ACTIVATION_PERFORMED=false", cur12)
        self.assertIn("not activated", rows["OD-12"]["blocks_training"])

    def test_open_blockers_and_questions_complete(self):
        oa = self.report["owner_action_required"]
        self.assertEqual(len(oa["open_owner_questions"]), 24)
        canon_q = {q["question_id"]: q for q in self.v4["open_owner_questions"]}
        self.assertEqual({q["id"] for q in oa["open_owner_questions"]}, set(canon_q))
        for q in oa["open_owner_questions"]:
            self.assertEqual(q["status"], canon_q[q["id"]]["status"])
        listed = (
            {r["id"] for r in oa["dataset_and_legal"]}
            | {r["id"] for r in oa["technical_and_evaluation"]}
            | {r["id"] for r in oa["other_open_blockers"]}
        )
        canon_blockers = {b["id"]: b for b in self.v4["blockers"]["owner_decision_layer_impact"]}
        self.assertEqual(len(canon_blockers), 34)
        for bid in canon_blockers:
            self.assertIn(bid, listed, bid)
        self.assertEqual({r["id"] for r in oa["other_open_blockers"]}, {"INFRA-01", "INFRA-02", "INFRA-03", "AGENT-01", "AGENT-02", "AGENT-03", "AGENT-04", "PROC-02", "PROC-03", "PROC-04"})
        self.assertEqual(
            {r["id"] for r in oa["other_open_blockers"] if r["applicable_to_50m_v3"]},
            {"INFRA-01", "INFRA-02", "PROC-02", "PROC-03"},
        )
        applicable_other = {r["id"] for r in oa["other_open_blockers"] if r["applicable_to_50m_v3"]}
        applicable_tech = {
            r["id"] for r in oa["technical_and_evaluation"]
            if r["id"] in ({f"TH-{i:02d}" for i in range(1, 12)} | {f"EVAL-{i:02d}" for i in range(1, 5)} | {"DATA-03"})
        }
        self.assertEqual(len(applicable_tech), 16)
        applicable_dataset = {"BLK-01", "BLK-02", "BLK-03", "BLK-05", "DATA-01", "DATA-04", "DATA-05"}
        self.assertTrue(applicable_dataset <= {r["id"] for r in oa["dataset_and_legal"]})
        self.assertEqual(len(applicable_other) + len(applicable_tech) + len(applicable_dataset), 27)
        self.assertEqual(self.v4["blockers"]["summary"]["open_total"], 33)
        self.assertEqual(self.v4["blockers"]["summary"]["applicable_to_50m_v3_gate_a"], 27)
        self.assertEqual(self.v4["blockers"]["summary"]["separate_tracks_or_600m"], 6)

    def test_gpu_and_training_authorization_not_granted(self):
        oa = self.report["owner_action_required"]["gpu_and_training_authorization"]
        ids = [r["id"] for r in oa]
        self.assertEqual(ids, [
            "GPU provider", "Compute budget", "Training duration", "Storage requirements",
            "Approved training configuration", "Explicit authorization to start the first training run",
        ])
        for r in oa:
            self.assertIn("NOT_APPROVED", r["current_status"]) if r["id"] != "Explicit authorization to start the first training run" else None
            self.assertTrue(r["blocks_training"].startswith("Yes"), r["id"])
        last = oa[-1]["current_status"]
        self.assertIn("NOT_GRANTED", last)
        self.assertIn("CONDITIONAL_CONSENT / NOT_ACTIVATED (0/8)", last)
        self.assertIn("activation_performed=false", last)
        self.assertIn("FINAL_TRAINING_START_AUTHORIZATION_REQUIRED.md not created", last)

    def test_extended_candidate_lists_complete(self):
        ext = self.report["owner_action_required"]["extended_research"]
        cno = [c for c in self.cand["candidates"] if c["status"] == "CANDIDATE_NEEDS_OWNER"]
        self.assertEqual(len(cno), 36)
        self.assertEqual(ext["candidate_needs_owner_total"], 36)
        group_ids = []
        detailed = {}
        for g in ext["groups"]:
            self.assertEqual(g["count"], len(g["candidates"]), g["id"])
            group_ids.extend(x["id"] for x in g["candidates"])
            for x in g["candidates"]:
                self.assertTrue(x["license"], x["id"])
                detailed[x["id"]] = x
        self.assertEqual(len(group_ids), 36)
        self.assertEqual(len(set(group_ids)), 36)
        self.assertEqual(set(group_ids), {c["id"] for c in cno})
        self.assertEqual([g["count"] for g in ext["groups"]], [13, 12, 4, 2, 5])
        self.assertEqual(ext["candidate_counts"]["CANDIDATE_NEEDS_OWNER"], 36)
        self.assertEqual(ext["candidate_counts"]["PASS_DOWNLOADED"], 21)
        self.assertEqual(ext["candidate_counts"]["GATED_PUBLIC_INFO_ONLY"], 7)
        self.assertEqual(ext["candidate_counts"]["REJECTED"], 9)
        self.assertEqual(len(ext["gated_bigcode"]), 7)
        self.assertEqual(len(ext["task03_preliminary_pass"]), 3)
        self.assertEqual(len(ext["downloaded_attribution_required"]), 21)
        for cid in ("theseus-rs-ristretto", "duckdb-duckdb", "pingcap-tidb", "victoriametrics-victoriametrics", "mechtafork-compiler"):
            self.assertIn(cid, detailed)
        for g in ext["groups"]:
            self.assertTrue(g["required_action"].strip())
        self.assertIn("not legal approval", ext["policy"])

    # ---------------------------------------------------------------- markdown
    def test_markdown_matches_json(self):
        rep = self.report
        md = self.md
        c = rep["counts"]
        self.assertIn(f"всего **{c['total']}** пунктов; **READY {c['READY']}**, **BLOCKED {c['BLOCKED']}**, **NEEDS_OWNER {c['NEEDS_OWNER']}**", md)
        self.assertIn("READY ≠ разрешение на обучение", md)
        self.assertIn("ready_for_training=NO", md)
        self.assertIn("Gate A = `BLOCKED`; Gate B = `BLOCKED`; Gate C = `BLOCKED`", md)
        self.assertIn("CONDITIONAL_CONSENT / NOT_ACTIVATED", md)
        self.assertIn("activation_performed=false", md)
        self.assertIn("0/12", md)
        self.assertIn("UNKNOWN — REQUIRES VERIFICATION", md)
        self.assertIn("## OWNER ACTION REQUIRED", md)
        self.assertIn("### Split readiness", md)
        self.assertIn("READY:** 36", md)
        self.assertIn("BLOCKED:** 25", md)
        self.assertIn("NEEDS_OWNER:** 19", md)
        self.assertIn("FINAL_TRAINING_START_AUTHORIZATION_REQUIRED.md", md)
        for title in SECTION_TITLES:
            self.assertIn(f"## {title}", md)
        for sec in rep["sections"].values():
            self.assertIn(f"**Статус секции: `{sec['status']}`**", md)
            for it in sec["items"]:
                self.assertIn(f"| {it['id']} |", md, it["id"])
                self.assertIn(f"**{it['status']}**", md, it["id"])
        oa = rep["owner_action_required"]
        for r in oa["dataset_and_legal"] + oa["technical_and_evaluation"] + oa["gpu_and_training_authorization"]:
            self.assertIn(r["current_status"], md, r["id"])
        for q in oa["open_owner_questions"]:
            self.assertIn(q["id"], md)
        for g in oa["extended_research"]["groups"]:
            for x in g["candidates"]:
                self.assertIn(x["id"], md)
        for cid in oa["extended_research"]["downloaded_attribution_required"]:
            self.assertTrue(cid)  # listed in JSON; markdown notes count 21
        for label in (
            "Engineering readiness", "Data readiness", "Evaluation readiness",
            "Legal readiness", "Compute readiness", "Training authorization",
        ):
            self.assertIn(label, md)
        for split in rep["split_readiness"].values():
            self.assertIn(split["summary"], md)

    def test_no_train_or_fake_readiness_claims(self):
        rep = self.report
        v = rep["verdict"]
        self.assertEqual(v["training_readiness"], "NOT_READY_FOR_TRAINING")
        self.assertNotEqual(v["training_readiness"], "READY_FOR_TRAINING")
        self.assertNotEqual(v["overall_status"], "READY")
        self.assertEqual(v["ready_for_training"], "NO")
        for key, val in v.items():
            if isinstance(val, str):
                self.assertNotIn(val, ("READY", "READY_FOR_TRAINING"), key)
        self.assertIn("`NOT_READY_FOR_TRAINING`", self.md)
        stripped = self.md.replace("NOT_READY_FOR_TRAINING", "")
        self.assertNotIn("READY_FOR_TRAINING", stripped)
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["gates_and_execution_status"]["training"], "NOT_STARTED")
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["gates_and_execution_status"]["ready_for_training"], "NO")
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["gates_and_execution_status"]["od12"]["activation_conditions_met"], "0/8")
        self.assertFalse(rep["canonical_snapshot"]["registry_v4"]["gates_and_execution_status"]["od12"]["activation_performed"])
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["legal_status"]["legal_blockers_closed"] if "legal_blockers_closed" in rep["canonical_snapshot"]["registry_v4"]["legal_status"] else rep["canonical_snapshot"]["registry_v4"]["legal_status"]["blockers_closed"], 0)
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["legal_status"]["pa02"], "NOT_FORMED")
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["legal_status"]["notice"], "ABSENT")
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["legal_status"]["tos"], "NOT_ACCEPTED")
        q = rep["canonical_snapshot"]["registry_v4"]["quarantine_status"]
        self.assertEqual(q["sources_total"], 71)
        self.assertEqual(q["breakdown"], {"PARTIAL": 21, "PENDING_REVIEW": 7, "UNKNOWN": 11, "FAIL": 32})
        self.assertEqual(q["automatic_return"], "FORBIDDEN")
        self.assertEqual(q["owner_decision_status"], "OWNER_APPROVED")
        self.assertEqual(q["v3_bins_check"], "NOT_TESTED")
        self.assertFalse(q["legal_clearance"])
        self.assertFalse(q["source_file_modified"])
        self.assertEqual(rep["canonical_snapshot"]["registry_v4"]["legal_status"]["blockers_open"], self.v4["legal_status"]["blockers_open"])
        self.assertEqual(len(self.v4["legal_status"]["blockers_open"]), 4)
        for key in ("critical_blockers", "legal_blockers", "technical_blockers", "missing_evidence", "owner_actions"):
            self.assertTrue(rep["final_summary"][key], key)
        self.assertTrue(rep["final_summary"]["next_recommended_technical_task"].strip())

    def test_task05_breakdown_separate_and_consistent(self):
        t5 = self.report["task05_update"]
        br = t5["breakdown"]
        self.assertEqual(list(br.keys()), [
            "actually_performed", "partially_performed", "blocked",
            "awaiting_owner", "gpu_required", "manual_evaluation_required",
        ])
        for key in ("actually_performed", "partially_performed", "blocked", "awaiting_owner", "gpu_required", "manual_evaluation_required"):
            self.assertTrue(br[key], key)
            ids = [x["id"] for x in br[key]]
            self.assertEqual(len(ids), len(set(ids)), key)
        for x in br["actually_performed"]:
            for f in ("id", "check", "result", "evidence"):
                self.assertTrue(x[f].strip(), f)
        for x in br["partially_performed"]:
            for f in ("id", "check", "status", "evidence"):
                self.assertTrue(x[f].strip(), f)
            self.assertTrue(x["status"].startswith("PARTIAL"), x["id"])
        for x in br["blocked"]:
            for f in ("id", "description", "evidence"):
                self.assertTrue(x[f].strip(), f)
        for x in br["awaiting_owner"]:
            for f in ("id", "status"):
                self.assertTrue(x[f].strip(), f)
        for x in br["gpu_required"] + br["manual_evaluation_required"]:
            for f in ("id", "description", "current_status", "evidence"):
                self.assertTrue(x[f].strip(), f)
        packet = _load(ROOT / "reports" / "owner_decision_packet_task05.json")
        packet_ids = [x["id"] for x in packet["items"]]
        self.assertEqual([x["id"] for x in br["awaiting_owner"]], packet_ids)
        self.assertFalse(packet["owner_choice_made"])
        self.assertEqual(len(br["awaiting_owner"]), 20)
        # Key categories must stay separate with their real evidence, not merged into a percentage.
        self.assertTrue(any("gpu_benchmark_runs=0" in x["current_status"] for x in br["gpu_required"]))
        self.assertTrue(any("0/100" in x["current_status"] for x in br["manual_evaluation_required"]))
        self.assertTrue(any("0/142" in x["current_status"] for x in br["manual_evaluation_required"]))
        self.assertTrue(any("NOTICE" in x["description"] for x in br["blocked"]))
        # Task 05 states: TH-01 not verified/overflow open; TH-07 incomplete fail-closed; parity protocol-only.
        t01 = t5["th01_state"]
        self.assertEqual(t01["technical_verification"], "NOT_VERIFIED")
        self.assertFalse(t01["approved_for_implementation"])
        self.assertFalse(t01["execution_authorized"])
        self.assertIn("OPEN", t01["overflow_strategy"])
        self.assertEqual(t01["blocker"], "BLOCKED_OPEN_NO_AUTO_CLOSURE (TH-01)")
        self.assertIn("NOT_EXECUTED", t01["dry_run_on_frozen_v3_corpus"])
        th07 = t5["evaluation_v3_state"]["th07_contamination"]
        for needle in ("BLOCKED_NEEDS_OWNER_TH-07", "228 prompts", "exact=0", "unresolved=0",
                       "thresholds=None", "6 missing dirs/inputs", "incomplete_coverage=true", "fail_closed=true"):
            self.assertIn(needle, th07)
        p50 = t5["parity_protocol_50m"]
        self.assertEqual(p50["status"], "PROTOCOL_ONLY_NOT_EXECUTED_NEEDS_OWNER_TH-06")
        self.assertEqual(p50["expected_params"], 39330304)
        self.assertFalse(p50["real_50m_parity_executed"])
        self.assertIn("micro_smoke_only=true", p50["micro_report"])
        self.assertIn("is_real_50m_v3=false", p50["micro_report"])
        self.assertIn("parity_claimed=false", p50["micro_report"])
        self.assertIn("gpu_benchmark_runs=0", p50["micro_report"])
        self.assertIn("never called 50M parity", p50["rule"])
        # MD contains the separate Task 05 breakdown and all its entries.
        md = self.md
        self.assertIn("## Task 05 Addendum", md)
        for label in (
            "Actually performed", "Partially performed", "Blocked", "Awaiting owner",
            "GPU required", "Manual evaluation required",
        ):
            self.assertIn(label, md, label)
        for key, fields in (
            ("actually_performed", ("check", "result")),
            ("partially_performed", ("check", "status")),
            ("blocked", ("description",)),
            ("awaiting_owner", ("id", "status")),
            ("gpu_required", ("description", "current_status")),
            ("manual_evaluation_required", ("description", "current_status")),
        ):
            for x in br[key]:
                for f in fields:
                    self.assertIn(x[f].replace("|", "/"), md, (key, x["id"], f))
        self.assertIn("owner_choice_made=false", md)
        self.assertIn("chosen_option=null", md)
        self.assertIn("PARITY_PROTOCOL_50M_V3.md", md)
        self.assertIn("micro никогда не называется 50M parity", md)
        self.assertEqual(t5["owner_decision_packet"]["owner_choice_made"], False)
        self.assertEqual(t5["owner_decision_packet"]["items_total"], 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
