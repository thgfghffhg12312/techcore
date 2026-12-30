#!/usr/bin/env python3
"""Task 04 tests: EOS annotation workflow, TH-05 rating workflow, contamination
coverage discovery, and CPU-only parity/metadata/reproducibility checks.

No training, no real 50M weights, no network, no invented human annotations or
ratings.  Synthetic records are used only to verify fail-closed workflow
machinery; they are never written to production evaluation outputs.
"""

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_v3 import contamination_audit, eos_annotation, parity_reproducibility, rubric_th05  # noqa: E402
from eval_v3.protocol import ProtocolError, load_suite, sha256_file  # noqa: E402

SUITES = ROOT / "eval_v3" / "suites"
TS = "2026-12-30T10:00:00Z"

_EOS_ANN = {
    "eos_observed": True,
    "premature_eos": False,
    "missing_eos": False,
    "correct_completion": True,
    "correct_eos": True,
}
_EOS_ANN_BAD = dict(_EOS_ANN, premature_eos=True, correct_eos=False)
_SCORES_A = {
    "correctness": 4, "completeness": 4, "reasoning_quality": 4,
    "instruction_following": 4, "code_correctness": 4, "explanation_quality": 4,
    "uncertainty_handling": 4, "hallucination_unsupported_claims": 4,
}
_SCORES_B = dict(_SCORES_A, completeness=3)


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8", newline="\n",
    )


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _eos_tasks():
    return [
        {
            "id": "T-EOS-1", "suite_id": "test", "suite_version": "1.0.0",
            "dimension": "math_reasoning", "lang": "en", "eval_mode": "auto",
            "eos_case": "short_exact", "max_new_tokens": 32,
            "messages": [{"role": "user", "content": "Return strictly JSON {\"answer\": 4}."}],
        },
        {
            "id": "T-EOS-2", "suite_id": "test", "suite_version": "1.0.0",
            "dimension": "programming_debugging", "lang": "ru", "eval_mode": "auto",
            "eos_case": "code_answer", "max_new_tokens": 64,
            "messages": [{"role": "user", "content": "Найди ошибку в коде."}],
        },
    ]


def _th05_tasks():
    return [
        {
            "id": "T-TH05-1", "suite_id": "test", "suite_version": "1.0.0",
            "dimension": "math_reasoning", "lang": "en", "eval_mode": "manual",
            "messages": [{"role": "user", "content": "Explain the calculation."}],
        },
        {
            "id": "T-TH05-2", "suite_id": "test", "suite_version": "1.0.0",
            "dimension": "technical_explanation", "lang": "ru", "eval_mode": "manual",
            "messages": [{"role": "user", "content": "Объясни архитектуру."}],
        },
    ]


class TestEOSAnnotationWorkflowTH02(unittest.TestCase):
    def _setup_package(self, td: Path):
        tasks = _eos_tasks()
        template = eos_annotation.build_template(tasks)
        template_path = td / "template.jsonl"
        _write_jsonl(template_path, template)
        pkg = td / "package.jsonl"
        key = td / "key.json"
        generations = [{
            "task_id": "T-EOS-1",
            "response_text": "{\"answer\": 4}",
            "text": "{\"answer\": 4}",
        }]
        built = eos_annotation.write_blinded_package(
            tasks, out_package=pkg, out_key=key,
            template_rows=template, generations=generations,
            salt="unit-test-salt", created_utc=TS,
        )
        return tasks, template, template_path, pkg, key, built

    def test_blinded_package_key_and_no_metadata_leak(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            tasks, template, template_path, pkg, key, built = self._setup_package(td)
            rows = eos_annotation.load_package(pkg)
            self.assertEqual(len(rows), 2)
            self.assertEqual(built["response_rows"], 1)
            by_lang = {r["language"]: r for r in rows}
            en = by_lang["en"]
            ru = by_lang["ru"]
            self.assertTrue(en["response_available"])
            self.assertEqual(en["response_text"], "{\"answer\": 4}")
            self.assertFalse(ru["response_available"])
            self.assertIsNone(ru["response_text"])
            for r in rows:
                self.assertIsNone(r["annotation"])
                self.assertIsNone(r["annotator_id"])
                self.assertEqual(r["annotation_status"], "NEEDS_HUMAN_ANNOTATION")
                for forbidden in eos_annotation.PACKAGE_FORBIDDEN_KEYS:
                    self.assertNotIn(forbidden, r)
                self.assertEqual(r["blind_id"], eos_annotation.blind_id_for(
                    "T-EOS-1" if r["language"] == "en" else "T-EOS-2", "unit-test-salt"))
            k = eos_annotation.load_package_key(key)
            self.assertEqual(k["package_sha256"], hashlib.sha256(pkg.read_bytes()).hexdigest())
            self.assertEqual({e["prompt_id"] for e in k["rows"]}, {"T-EOS-1", "T-EOS-2"})
            # Package/key mismatch is rejected with a clear code.
            bad_key = dict(k, package_sha256="0" * 64)
            bad_key_path = td / "bad_key.json"
            bad_key_path.write_text(json.dumps(bad_key), encoding="utf-8")
            ann_path = td / "single.jsonl"
            blind_en = next(r["blind_id"] for r in rows if r["language"] == "en")
            _write_jsonl(ann_path, [{
                "blind_id": blind_en, "annotator_id": "human-a",
                "annotation_timestamp": TS, "annotation": _EOS_ANN,
            }])
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.import_annotations(pkg, bad_key_path, ann_path)
            self.assertEqual(cm.exception.code, "EOS_PACKAGE_SHA_MISMATCH")

    def test_import_merge_agree_disagree_adjudicate_and_stats(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            tasks, template, template_path, pkg, key, built = self._setup_package(td)
            rows = eos_annotation.load_package(pkg)
            en_bid = next(r["blind_id"] for r in rows if r["language"] == "en")
            ru_bid = next(r["blind_id"] for r in rows if r["language"] == "ru")
            a_file = td / "ann_a.jsonl"
            b_file = td / "ann_b.jsonl"
            b_bad_file = td / "ann_b_bad.jsonl"
            _write_jsonl(a_file, [{
                "blind_id": en_bid, "annotator_id": "human-a",
                "annotation_timestamp": TS, "annotation": _EOS_ANN,
            }])
            _write_jsonl(b_file, [{
                "blind_id": en_bid, "annotator_id": "human-b",
                "annotation_timestamp": TS, "annotation": _EOS_ANN,
            }])
            _write_jsonl(b_bad_file, [{
                "blind_id": en_bid, "annotator_id": "human-b",
                "annotation_timestamp": TS, "annotation": _EOS_ANN_BAD,
            }])
            rec_a = eos_annotation.import_annotations(pkg, key, a_file)
            rec_b = eos_annotation.import_annotations(pkg, key, b_file)
            self.assertEqual(len(rec_a), 1)
            self.assertEqual(rec_a[0]["prompt_id"], "T-EOS-1")
            self.assertEqual(rec_a[0]["annotation_status"], "ANNOTATED_SINGLE")
            self.assertEqual(rec_a[0]["disagreement_status"], "NOT_ASSESSED")
            # No-response row cannot be annotated; forged agreement/adjudication fails.
            ru_file = td / "ru.jsonl"
            _write_jsonl(ru_file, [{
                "blind_id": ru_bid, "annotator_id": "human-a",
                "annotation_timestamp": TS, "annotation": _EOS_ANN,
            }])
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.import_annotations(pkg, key, ru_file)
            self.assertEqual(cm.exception.code, "EOS_IMPORT_NO_RESPONSE")
            forged = td / "forged.jsonl"
            _write_jsonl(forged, [{
                "blind_id": en_bid, "annotator_id": "human-a",
                "annotation_timestamp": TS, "annotation": _EOS_ANN,
                "annotation_status": "ANNOTATED_INDEPENDENT",
            }])
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.import_annotations(pkg, key, forged)
            self.assertEqual(cm.exception.code, "EOS_IMPORT_STATUS_INVALID")
            # Agreement via merge -> ANNOTATED_INDEPENDENT / AGREED.
            merged_agree = eos_annotation.merge_annotations(template, rec_a + rec_b)
            en_agree = next(r for r in merged_agree if r["prompt_id"] == "T-EOS-1")
            ru_blank = next(r for r in merged_agree if r["prompt_id"] == "T-EOS-2")
            self.assertEqual(en_agree["annotation_status"], "ANNOTATED_INDEPENDENT")
            self.assertEqual(en_agree["disagreement_status"], "AGREED")
            self.assertEqual(en_agree["adjudication_status"], "NOT_REQUIRED")
            self.assertIsNone(en_agree["annotator_id"])
            self.assertEqual(len(en_agree["annotations"]), 2)
            self.assertEqual(ru_blank["annotation_status"], "NEEDS_HUMAN_ANNOTATION")
            # Self-double guard: same annotator twice cannot count as independent.
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.merge_annotations(template, rec_a + rec_a)
            self.assertEqual(cm.exception.code, "EOS_DUPLICATE_ANNOTATOR")
            # Disagreement -> ADJUDICATION_PENDING, then independent adjudication resolves.
            rec_b_bad = eos_annotation.import_annotations(pkg, key, b_bad_file)
            merged_dis = eos_annotation.merge_annotations(template, rec_a + rec_b_bad)
            en_pending = next(r for r in merged_dis if r["prompt_id"] == "T-EOS-1")
            self.assertEqual(en_pending["annotation_status"], "ADJUDICATION_PENDING")
            self.assertEqual(en_pending["disagreement_status"], "ADJUDICATION_REQUIRED")
            self.assertEqual(en_pending["adjudication_status"], "PENDING")
            self.assertIsNone(en_pending["annotation"])
            stats_before = eos_annotation.descriptive_stats(merged_dis)
            self.assertIsNone(stats_before["thresholds"])
            self.assertFalse(stats_before["evaluation_pass_claimed"])
            self.assertEqual(stats_before["pending_adjudication_prompts"], 1)
            # Pending rows have no final annotation yet; individual votes are counted separately.
            self.assertEqual(stats_before["annotated_prompts"], 0)
            self.assertEqual(stats_before["individual_annotations_total"], 2)
            # Adjudicator cannot be one of the original annotators.
            conflict = [{
                "prompt_id": "T-EOS-1", "adjudicator_id": "human-a",
                "adjudication_timestamp": TS, "annotation": _EOS_ANN,
            }]
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.adjudicate_annotations(merged_dis, conflict)
            self.assertEqual(cm.exception.code, "EOS_ADJUDICATOR_CONFLICT")
            # Non-pending prompt cannot be adjudicated.
            wrong_target = [{
                "prompt_id": "T-EOS-2", "adjudicator_id": "human-c",
                "adjudication_timestamp": TS, "annotation": _EOS_ANN,
            }]
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.adjudicate_annotations(merged_dis, wrong_target)
            self.assertEqual(cm.exception.code, "EOS_ADJUDICATION_NOT_PENDING")
            resolved = eos_annotation.adjudicate_annotations(merged_dis, [{
                "prompt_id": "T-EOS-1", "adjudicator_id": "human-c",
                "adjudication_timestamp": TS, "annotation": _EOS_ANN,
            }])
            en_res = next(r for r in resolved["rows"] if r["prompt_id"] == "T-EOS-1")
            self.assertEqual(en_res["annotation_status"], "ADJUDICATED")
            self.assertEqual(en_res["disagreement_status"], "RESOLVED_BY_ADJUDICATION")
            self.assertEqual(en_res["adjudication_status"], "RESOLVED")
            self.assertEqual(en_res["annotator_id"], "human-c")
            self.assertEqual(resolved["remaining_pending_prompt_ids"], [])
            stats_after = eos_annotation.descriptive_stats(resolved["rows"])
            self.assertIsNone(stats_after["thresholds"])
            self.assertEqual(stats_after["annotated_prompts"], 1)
            self.assertEqual(stats_after["pending_adjudication_prompts"], 0)
            readiness = eos_annotation.readiness_summary(resolved["rows"])
            self.assertFalse(readiness["annotation_complete"])
            self.assertEqual(readiness["status"], "BLOCKED_NEEDS_HUMAN_ANNOTATION")

    def test_cli_stats_and_readiness_never_invent_annotations(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = eos_annotation.main(["stats", "--json"])
        self.assertEqual(rc, 0)
        stats = json.loads(out.getvalue())
        self.assertIsNone(stats["thresholds"])
        self.assertFalse(stats["evaluation_pass_claimed"])
        self.assertEqual(stats["annotated_prompts"], 0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = eos_annotation.main(["readiness", "--json"])
        self.assertEqual(rc, 0)
        readiness = json.loads(out.getvalue())
        self.assertEqual(readiness["status"], "BLOCKED_NEEDS_HUMAN_ANNOTATION")
        self.assertEqual(readiness["annotated_rows"], 0)


class TestTH05RatingWorkflow(unittest.TestCase):
    def _templates(self, td: Path):
        tasks = _th05_tasks()
        template = rubric_th05.build_template(tasks)
        template_path = td / "template.jsonl"
        _write_jsonl(template_path, template)
        return tasks, template

    def _package(self, td: Path, tasks, slot: str, responses):
        pkg = td / f"{slot}.jsonl"
        key = td / f"{slot}.key.json"
        built = rubric_th05.write_blinded_rating_package(
            tasks, slot=slot, responses=responses, salt="unit-test-rating-salt",
            created_utc=TS, out_package=pkg, out_key=key,
        )
        return pkg, key, built

    def test_blinded_packages_and_import_guards(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            tasks, template = self._templates(td)
            responses = [{"task_id": "T-TH05-1", "response_text": "A clear explanation."}]
            pkg_a, key_a, built_a = self._package(td, tasks, "slot-A", responses)
            pkg_b, key_b, built_b = self._package(td, tasks, "slot-B", responses)
            rows_a = rubric_th05.load_rating_package(pkg_a)
            rows_b = rubric_th05.load_rating_package(pkg_b)
            self.assertEqual(len(rows_a), 2)
            self.assertEqual(built_a["rows"], 2)
            self.assertEqual(built_a["response_rows"], 1)
            self.assertNotEqual(rows_a[0]["blind_id"], rows_b[0]["blind_id"])
            for row in rows_a + rows_b:
                for forbidden in rubric_th05.TH05_PACKAGE_FORBIDDEN_KEYS:
                    self.assertNotIn(forbidden, row)
                self.assertTrue(all(v is None for v in row["scores"].values()))
                self.assertIsNone(row["overall_pass"])
                self.assertEqual(row["threshold_status"], "NEEDS_OWNER_TH-05")
                self.assertTrue(row["blinded"] and row["independent"])
            available_a = next(r for r in rows_a if r["response_available"])
            unavailable_a = next(r for r in rows_a if not r["response_available"])
            rating_a = td / "rating_a.jsonl"
            _write_jsonl(rating_a, [{
                "blind_id": available_a["blind_id"], "annotator_id": "rater-a",
                "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True,
            }])
            imported_a = rubric_th05.import_ratings(pkg_a, key_a, rating_a)
            self.assertEqual(len(imported_a), 1)
            self.assertEqual(imported_a[0]["task_id"], "T-TH05-1")
            self.assertEqual(imported_a[0]["rater_slot"], "slot-A")
            self.assertEqual(imported_a[0]["annotation_status"], "ANNOTATED_SINGLE")
            # No-response row rejected; forged status and auto_result rejected.
            no_resp = td / "no_resp.jsonl"
            _write_jsonl(no_resp, [{
                "blind_id": unavailable_a["blind_id"], "annotator_id": "rater-a",
                "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True,
            }])
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.import_ratings(pkg_a, key_a, no_resp)
            self.assertEqual(cm.exception.code, "TH05_IMPORT_NO_RESPONSE")
            forged = td / "forged.jsonl"
            _write_jsonl(forged, [{
                "blind_id": available_a["blind_id"], "annotator_id": "rater-a",
                "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True,
                "annotation_status": "ANNOTATED_INDEPENDENT",
            }])
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.import_ratings(pkg_a, key_a, forged)
            self.assertEqual(cm.exception.code, "TH05_IMPORT_STATUS_INVALID")
            # Key/package mismatch rejected.
            key_bad = json.loads(key_a.read_text(encoding="utf-8"))
            key_bad["package_sha256"] = "0" * 64
            bad_key_path = td / "bad_key.json"
            bad_key_path.write_text(json.dumps(key_bad), encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.import_ratings(pkg_a, bad_key_path, rating_a)
            self.assertEqual(cm.exception.code, "TH05_PACKAGE_SHA_MISMATCH")

    def test_merge_agreement_disagreement_self_double_and_adjudication(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            tasks, template = self._templates(td)
            responses = [
                {"task_id": "T-TH05-1", "response_text": "Response one."},
                {"task_id": "T-TH05-2", "response_text": "Ответ два."},
            ]
            pkg_a, key_a, _ = self._package(td, tasks, "slot-A", responses)
            pkg_b, key_b, _ = self._package(td, tasks, "slot-B", responses)
            rows_a = rubric_th05.load_rating_package(pkg_a)
            rows_b = rubric_th05.load_rating_package(pkg_b)
            bid_a = {r["language"] + "-" + r["dimension"]: r["blind_id"] for r in rows_a}
            bid_b = {r["language"] + "-" + r["dimension"]: r["blind_id"] for r in rows_b}
            # Agree on task 1; disagree on task 2.
            a_file = td / "a.jsonl"
            b_file = td / "b.jsonl"
            _write_jsonl(a_file, [
                {"blind_id": bid_a["en-math_reasoning"], "annotator_id": "rater-a",
                 "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True},
                {"blind_id": bid_a["ru-technical_explanation"], "annotator_id": "rater-a",
                 "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True},
            ])
            _write_jsonl(b_file, [
                {"blind_id": bid_b["en-math_reasoning"], "annotator_id": "rater-b",
                 "rating_timestamp": TS, "scores": _SCORES_A, "overall_pass": True},
                {"blind_id": bid_b["ru-technical_explanation"], "annotator_id": "rater-b",
                 "rating_timestamp": TS, "scores": _SCORES_B, "overall_pass": False},
            ])
            imp_a = rubric_th05.import_ratings(pkg_a, key_a, a_file)
            imp_b = rubric_th05.import_ratings(pkg_b, key_b, b_file)
            merged = rubric_th05.merge_ratings(template, imp_a + imp_b)
            by_id = {r["rating_id"]: r for r in merged}
            agree = by_id["T-TH05-1::slot-A"]
            self.assertEqual(agree["annotation_status"], "ANNOTATED_INDEPENDENT")
            self.assertEqual(agree["disagreement_status"], "AGREED")
            self.assertEqual(agree["adjudication_status"], "NOT_REQUIRED")
            pending = by_id["T-TH05-2::slot-A"]
            self.assertEqual(pending["annotation_status"], "ANNOTATED_INDEPENDENT")
            self.assertEqual(pending["disagreement_status"], "ADJUDICATION_REQUIRED")
            self.assertEqual(pending["adjudication_status"], "PENDING")
            self.assertTrue(all(by_id[f"T-TH05-2::{s}"]["disagreement_status"] == "ADJUDICATION_REQUIRED"
                                for s in ("slot-A", "slot-B")))
            agg = rubric_th05.aggregate_ratings(merged)
            self.assertIsNone(agg["thresholds"])
            self.assertIsNone(agg["pass_verdict"])
            self.assertEqual(agg["completed_ratings"], 4)
            self.assertEqual(agg["tasks_double_rated"], 2)
            self.assertEqual(agg["disagreement_tasks"], ["T-TH05-2"])
            self.assertEqual(agg["adjudication_pending_tasks"], 1)
            self.assertEqual(agg["status"], "BLOCKED_NEEDS_HUMAN_RATINGS")
            # Self-double guard: same rater identity in both slots.
            same_rater = [
                dict(imp_a[0]), dict(imp_b[0]),
            ]
            same_rater[1]["annotator_id"] = imp_a[0]["annotator_id"]
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.merge_ratings(template, same_rater)
            self.assertEqual(cm.exception.code, "TH05_DOUBLE_RATER_CONFLICT")
            # Adjudicator must be distinct from original raters.
            bad_adj = [{
                "task_id": "T-TH05-2", "adjudicator_id": "rater-a",
                "adjudication_timestamp": TS, "scores": _SCORES_B, "overall_pass": False,
            }]
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.adjudicate_ratings(merged, bad_adj)
            self.assertEqual(cm.exception.code, "TH05_ADJUDICATOR_CONFLICT")
            # Non-pending task cannot be adjudicated.
            wrong_adj = [{
                "task_id": "T-TH05-1", "adjudicator_id": "rater-c",
                "adjudication_timestamp": TS, "scores": _SCORES_A, "overall_pass": True,
            }]
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.adjudicate_ratings(merged, wrong_adj)
            self.assertEqual(cm.exception.code, "TH05_ADJUDICATION_NOT_PENDING")
            result = rubric_th05.adjudicate_ratings(merged, [{
                "task_id": "T-TH05-2", "adjudicator_id": "rater-c",
                "adjudication_timestamp": TS, "scores": _SCORES_B, "overall_pass": False,
            }])
            self.assertEqual(result["adjudicated_task_ids"], ["T-TH05-2"])
            self.assertEqual(result["remaining_pending_task_ids"], [])
            adj_rows = [r for r in result["rows"] if r["task_id"] == "T-TH05-2"]
            self.assertTrue(all(r["annotation_status"] == "ADJUDICATED" for r in adj_rows))
            self.assertTrue(all(r["adjudication_status"] == "RESOLVED" for r in adj_rows))
            agg2 = rubric_th05.aggregate_ratings(result["rows"])
            self.assertEqual(agg2["adjudication_resolved_tasks"], 1)
            self.assertIsNone(agg2["thresholds"])

    def test_cli_status_on_template_is_blocked_and_no_thresholds(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = rubric_th05.main(["status", "--json"])
        self.assertEqual(rc, 0)
        agg = json.loads(out.getvalue())
        self.assertEqual(agg["status"], "BLOCKED_NEEDS_HUMAN_RATINGS")
        self.assertIsNone(agg["thresholds"])
        self.assertIsNone(agg["pass_verdict"])
        self.assertEqual(agg["completed_ratings"], 0)
        self.assertGreaterEqual(agg["rating_slots_total"], 96)


class TestContaminationCoverageInputsTH07(unittest.TestCase):
    def _mini_root(self, td: Path, *, auto_v3: bool = False) -> Path:
        suites = td / "eval_v3" / "suites"
        suites.mkdir(parents=True)
        for name in ("eval_v1_adapter_v3.jsonl", "eos_decoding_v3.jsonl",
                     "repetition_v3.jsonl", "tool_use_mock_v3.jsonl"):
            shutil.copyfile(SUITES / name, suites / name)
        if auto_v3:
            d = td / "data" / "processed_v3"
            d.mkdir(parents=True)
            _write_jsonl(d / "clean_corpus.jsonl", [{"text": "unrelated local corpus text " * 20}])
        return td

    def test_auto_discovery_and_explicit_complete_coverage_still_blocked(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            root = self._mini_root(td, auto_v3=True)
            report = contamination_audit.load_and_audit(root)
            self.assertEqual(report["status"], "BLOCKED_NEEDS_OWNER_TH-07")
            self.assertIsNone(report["thresholds"])
            self.assertIn("v3_processed_corpus", report["coverage"]["categories_scanned"])
            self.assertTrue(report["coverage"]["v3_processed_corpora_found"])
            self.assertFalse(report["coverage"]["complete_corpus_coverage"])
            self.assertIn("full_pass_corpus", report["coverage"]["missing_required_categories"])
            self.assertIn("benchmark_split", report["coverage"]["missing_required_categories"])
            self.assertIn("derived_variant", report["coverage"]["missing_required_categories"])
            auto = [s for s in report["sources_scanned"] if s.get("auto_discovered")]
            self.assertEqual(len(auto), 1)
            self.assertEqual(auto[0]["category"], "v3_processed_corpus")
            # No match -> never PASS because thresholds/coverage remain open.
            md = contamination_audit.render_markdown(report)
            self.assertIn("BLOCKED_NEEDS_OWNER_TH-07", md)
            self.assertIn("NEEDS_OWNER_TH-07", md)

    def test_explicit_full_inputs_can_complete_coverage_but_never_pass(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            root = self._mini_root(td, auto_v3=False)
            extra_dir = td / "inputs"
            extra_dir.mkdir()
            full_corpus = extra_dir / "full_pass.jsonl"
            bench = extra_dir / "benchmark_split.jsonl"
            derived = extra_dir / "derived_variant.jsonl"
            _write_jsonl(full_corpus, [{"text": "completely unrelated synthetic text for scan " * 20}])
            _write_jsonl(bench, [{"text": "benchmark row without any overlap " * 20}])
            _write_jsonl(derived, [{"text": "derived variant row without overlap " * 20}])
            report = contamination_audit.load_and_audit(
                root,
                extra_corpora=[{
                    "path": str(full_corpus), "category": "v3_processed_corpus",
                    "name": "explicit/full_pass.jsonl", "full_pass_corpus": True,
                }],
                benchmark_splits=[{
                    "path": str(bench), "name": "explicit/benchmark_split.jsonl",
                    "full_benchmark_test_splits": True,
                }],
                derived_variants=[{"path": str(derived), "name": "explicit/derived.jsonl"}],
            )
            cov = report["coverage"]
            self.assertTrue(cov["full_pass_corpus_available"])
            self.assertTrue(cov["full_benchmark_test_splits_available"])
            self.assertTrue(cov["derived_synthetic_variants_available"])
            self.assertTrue(cov["complete_corpus_coverage"])
            self.assertEqual(cov["missing_required_categories"], [])
            self.assertEqual(report["status"], "BLOCKED_NEEDS_OWNER_TH-07")
            self.assertIsNone(report["thresholds"])
            self.assertEqual(report["threshold_status"], "NEEDS_OWNER_TH-07")
            self.assertEqual(report["derived_synthetic"]["status"],
                             "LOCAL_VARIANTS_SCANNED_THRESHOLD_UNRESOLVED_NEEDS_OWNER_TH-07")
            # Missing explicit file fails closed.
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(
                    root, benchmark_splits=[str(extra_dir / "does_not_exist.jsonl")],
                )
            self.assertEqual(cm.exception.code, "CONTAMINATION_SOURCE_MISSING")

    def test_explicit_exact_match_status_flagged_for_owner(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            root = self._mini_root(td, auto_v3=False)
            tasks, _ = load_suite(SUITES / "repetition_v3.jsonl")
            prompt_text = "\n".join(m["content"] for m in tasks[0]["messages"])
            corpus = td / "corpus_with_match.jsonl"
            _write_jsonl(corpus, [{"text": prompt_text}])
            report = contamination_audit.load_and_audit(root, extra_corpora=[str(corpus)])
            self.assertGreaterEqual(report["summary"]["exact_matches_total"], 1)
            self.assertEqual(report["status"], "BLOCKED_CONTAMINATION_FOUND_NEEDS_OWNER_TH-07")
            self.assertIn("extra_corpus", report["coverage"]["categories_scanned"])


class TestParityMetadataReproducibility(unittest.TestCase):
    def test_tokenizer_config_and_safetensors_metadata(self):
        from tokenizers import Tokenizer
        tok_info = parity_reproducibility.inspect_tokenizer(ROOT / "data" / "tokenizer.json")
        self.assertEqual(tok_info["status"], "OK")
        self.assertEqual(tok_info["vocab_size"], 32768)
        self.assertEqual(tok_info["ids"], {"eos_id": 0, "user_id": 6, "assistant_id": 7})
        self.assertEqual(len(tok_info["special_token_ids"]), 8)
        cfg = parity_reproducibility.inspect_config(ROOT / "out_smoke" / "config.json")
        self.assertEqual(cfg["expected_params_formula"], 4489856)
        self.assertFalse(cfg["is_50m_config"])
        sf = parity_reproducibility.inspect_safetensors(ROOT / "out_smoke" / "model.safetensors")
        self.assertEqual(sf["sha256"], sha256_file(ROOT / "out_smoke" / "model.safetensors"))
        self.assertGreater(sf["tensor_count"], 0)
        self.assertEqual(sf["dtypes"], ["F32"])
        # Canonical prompt IDs for the full EOS suite are deterministic and end with assistant marker.
        tasks, _ = load_suite(SUITES / "eos_decoding_v3.jsonl")
        tok = Tokenizer.from_file(str(ROOT / "data" / "tokenizer.json"))
        prompts = parity_reproducibility.verify_prompt_ids(tasks, tok)
        self.assertEqual(prompts["suite_tasks_verified"], 100)
        self.assertTrue(prompts["deterministic_rebuild"])
        self.assertTrue(prompts["all_end_with_assistant_marker"])
        self.assertTrue(prompts["all_contain_user_marker"])

    def test_task04_cpu_verification_report_exists_and_not_fake_50m_or_gpu(self):
        rp = ROOT / "eval_v3" / "reports" / "task04_cpu_parity_reproducibility.json"
        self.assertTrue(rp.is_file())
        report = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], parity_reproducibility.REPORT_SCHEMA)
        self.assertTrue(report["all_checks_ok"])
        self.assertEqual(report["th06_status"], "NEEDS_OWNER_TH-06")
        self.assertIsNone(report["thresholds"])
        self.assertFalse(report["parity_claimed"])
        self.assertTrue(report["model_scope"]["micro_smoke_only"])
        self.assertFalse(report["model_scope"]["production_evidence_eligible"])
        self.assertFalse(report["cpu_benchmark"]["gpu_used"])
        self.assertEqual(report["cpu_benchmark"]["gpu_benchmark_runs"], 0)
        self.assertFalse(report["cpu_benchmark"]["production_evidence_eligible"])
        self.assertTrue(report["generation_parity"]["token_ids_equal"])
        self.assertEqual(report["generation_parity"]["python_token_ids"],
                         report["generation_parity"]["rust_token_ids"])
        self.assertGreater(report["cpu_benchmark"]["python_wall_ms"]["runs"], 0)
        self.assertGreater(report["cpu_benchmark"]["rust_wall_ms"]["runs"], 0)
        for check in report["checks"]:
            self.assertTrue(check["ok"], check["name"])
        md = (ROOT / "eval_v3" / "reports" / "task04_cpu_parity_reproducibility.md").read_text(encoding="utf-8")
        self.assertIn("micro_smoke_only=True", md)
        self.assertIn("parity_claimed=`False`", md)
        self.assertIn("gpu_benchmark_runs=0", md)
        self.assertIn("gpu_used=False", md)
        gpu_req = (ROOT / "eval_v3" / "reports" / "task04_gpu_benchmark_requirements.md").read_text(encoding="utf-8")
        self.assertIn("39 330 304", gpu_req)
        self.assertIn("gpu_benchmark_runs=0", gpu_req)


if __name__ == "__main__":
    unittest.main(verbosity=2)
