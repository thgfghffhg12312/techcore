#!/usr/bin/env python3
"""Consistency tests for the Task 05 Owner Decision Packet.

Read-only: verifies that the packet covers all required owner decisions, copies
canonical statuses without changing them, and never chooses an option for the
owner. Does not modify registries, does not train, does not use GPU/network.
"""

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKET_JSON = ROOT / "reports" / "owner_decision_packet_task05.json"
PACKET_MD = ROOT / "reports" / "OWNER_DECISION_PACKET_TASK05.md"
V4_PATH = ROOT / "owner_decision_q_data_02_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V4.json"
EVAL_STATUS_PATH = ROOT / "eval_v3" / "reports" / "EVALUATION_DECISIONS_STATUS.json"

REQUIRED_IDS = [
    "Q-SCOPE-01", "Q-DATA-06", "Q-TH-01 (overflow residual)", "Q-LEG-03",
    "TH-02", "TH-03", "TH-04", "TH-05", "TH-06", "TH-07", "TH-08", "TH-10",
    "TH-09", "INFRA-01", "INFRA-02",
    "EVAL-01", "EVAL-02", "EVAL-03", "EVAL-04", "OD-12",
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


class OwnerDecisionPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = _load(PACKET_JSON)
        cls.md = PACKET_MD.read_text(encoding="utf-8")
        cls.v4 = _load(V4_PATH)
        cls.eval_status = _load(EVAL_STATUS_PATH)
        cls.items = {it["id"]: it for it in cls.packet["items"]}

    def test_schema_and_owner_never_chooses(self):
        p = self.packet
        self.assertEqual(p["schema"], "techcore.owner_decision_packet.v1")
        self.assertEqual(p["mode"], "READ_ONLY_OWNER_ACTION_SUPPORT_NO_DECISION_MADE")
        self.assertFalse(p["owner_choice_made"])
        self.assertIsNone(p["recommended_option"])
        self.assertEqual(list(self.items.keys()), REQUIRED_IDS)
        self.assertEqual(len(self.items), 20)
        for it in p["items"]:
            self.assertIsNone(it["chosen_option"], it["id"])
            self.assertTrue(it["owner_decision_required"], it["id"])
            self.assertGreaterEqual(len(it["options"]), 2, it["id"])
            self.assertTrue(it["what_is_blocked"], it["id"])
            self.assertTrue(it["required_evidence"], it["id"])
            self.assertTrue(it["current_status"].strip(), it["id"])
            self.assertTrue(it["canonical_source"].strip(), it["id"])
            self.assertTrue(it["title"].strip(), it["id"])
            for o in it["options"]:
                self.assertTrue(o["option"].strip(), it["id"])
                self.assertTrue(o["description"].strip(), it["id"])
                self.assertTrue(o["consequences"].strip(), it["id"])
                self.assertNotIn("recommended", o, it["id"])

    def test_statuses_match_canonical_sources_read_only(self):
        q = {x["question_id"]: x for x in self.v4["open_owner_questions"]}
        self.assertEqual(self.items["Q-SCOPE-01"]["current_status"], q["Q-SCOPE-01"]["status"])
        self.assertEqual(self.items["Q-DATA-06"]["current_status"], q["Q-DATA-06"]["status"])
        self.assertEqual(self.items["Q-LEG-03"]["current_status"], q["Q-LEG-03"]["status"])
        th01 = self.v4["new_owner_decisions"]
        th01 = next(d for d in th01 if d["question_id"] == "Q-TH-01")
        cur = self.items["Q-TH-01 (overflow residual)"]["current_status"]
        self.assertIn(th01["owner_decision_status"] + " (" + th01["completeness"] + ")", cur)
        self.assertIn("TECHNICAL_VERIFICATION=" + th01["technical_verification"], cur)
        self.assertIn("APPROVED_FOR_IMPLEMENTATION=false", cur)
        self.assertIn("EXECUTION_AUTHORIZED=false", cur)
        self.assertIn("overflow strategy OPEN", cur)
        self.assertIn("BLOCKED_OPEN_NO_AUTO_CLOSURE", cur)
        ev = {it["id"]: it for it in self.eval_status["items"]}
        for tid in [f"TH-{i:02d}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10)]:
            cur = self.items[tid]["current_status"]
            self.assertIn(ev[tid]["owner_decision_status"], cur, tid)
            self.assertIn("(" + ev[tid]["owner_completeness"] + ")", cur, tid)
            self.assertIn("TECHNICAL_VERIFICATION=" + ev[tid]["technical_verification"], cur, tid)
            self.assertIn("BLOCKER=" + ev[tid]["canonical_blocker_status"], cur, tid)
            self.assertIn("APPROVED_FOR_IMPLEMENTATION=false", cur, tid)
            self.assertIn("EXECUTION_AUTHORIZED=false", cur, tid)
        for eid in [f"EVAL-{i:02d}" for i in (1, 2, 3, 4)]:
            cur = self.items[eid]["current_status"]
            self.assertIn("UNKNOWN — REQUIRES VERIFICATION", cur, eid)
            self.assertIn("no owner decision record", cur, eid)
            self.assertIn("BLOCKER=" + ev[eid]["canonical_blocker_status"], cur, eid)
            self.assertIn(eid, self.eval_status["summary"]["unknown_owner_status_items"])
        for bid in ("INFRA-01", "INFRA-02"):
            blockers = {b["id"]: b for b in self.v4["blockers"]["owner_decision_layer_impact"]}
            self.assertEqual(self.items[bid]["current_status"], blockers[bid]["status_in_this_package"])
            self.assertEqual(self.items[bid]["current_status"], "BLOCKED_OPEN_NO_AUTO_CLOSURE")
        od12 = next(od for od in self.v4["preserved_owner_decisions"]["formal_owner_decisions_od_01_13"] if od["id"] == "OD-12")
        cur = self.items["OD-12"]["current_status"]
        self.assertIn(od12["confirmation_status"], cur)
        self.assertIn("NOT_ACTIVATED (0/8)", cur)
        self.assertIn("ACTIVATION_PERFORMED=false", cur)
        self.assertIn("TECHNICAL_VERIFICATION=" + od12["technical_verification_status"], cur)
        self.assertIn("IMPLEMENTATION_APPROVAL=" + od12["implementation_approval_status"], cur)
        self.assertIn("EXECUTION_AUTHORIZATION=" + od12["execution_authorization_status"], cur)

    def test_canonical_source_hashes_match_current_files(self):
        for rel, meta in self.packet["canonical_sources"].items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(p.stat().st_size, meta["bytes"], rel)
            self.assertEqual(_sha256(p), meta["sha256"], rel)

    def test_markdown_matches_json_and_no_choice(self):
        md = self.md
        p = self.packet
        self.assertIn("owner_choice_made=false", md)
        self.assertIn("recommended_option=null", md)
        for it in p["items"]:
            self.assertIn("## " + it["id"] + " — ", md, it["id"])
            self.assertIn(it["current_status"], md, it["id"])
            self.assertIn(it["canonical_note"], md, it["id"])
            for x in it["what_is_blocked"]:
                self.assertIn(x, md, it["id"])
            for x in it["required_evidence"]:
                self.assertIn(x, md, it["id"])
            for o in it["options"]:
                self.assertIn(o["description"], md, it["id"])
                self.assertIn(o["consequences"], md, it["id"])
        self.assertEqual(md.count("**Решение владельца:** не принято; `chosen_option=null`; `owner_decision_required=true`."), 20)
        # Never present the packet as a decision/authorization.
        for forbidden in ("решение принято:", "вариант выбран:", "training authorized", "OD-12 ACTIVATED"):
            self.assertNotIn(forbidden, md)

    def test_restrictions_not_violated(self):
        p = self.packet
        for x in ("training_not_started", "gpu_not_rented", "cloud_spend_usd=0",
                  "od12_not_activated", "gates_a_b_c_not_closed",
                  "owner_decisions_not_signed_or_modified", "no_legal_decision_made"):
            self.assertIn(x, p["forbidden_actions_not_performed"])
        self.assertIn("разрешением на обучение", p["status_policy"])
        self.assertIn("не выбирает за владельца", self.md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
