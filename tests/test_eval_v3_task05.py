#!/usr/bin/env python3
"""Task 05 tests: TH-07 contamination hardening and other technical readiness
checks.  Synthetic test data only; no production annotations/ratings/training.
"""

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
from eval_v3.protocol import ProtocolError  # noqa: E402

SUITES = ROOT / "eval_v3" / "suites"


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mini_root(td: Path) -> Path:
    suites = td / "eval_v3" / "suites"
    suites.mkdir(parents=True)
    for name in ("eval_v1_adapter_v3.jsonl", "eos_decoding_v3.jsonl",
                 "repetition_v3.jsonl", "tool_use_mock_v3.jsonl"):
        shutil.copyfile(SUITES / name, suites / name)
    return td


class TestContaminationHardeningTH07(unittest.TestCase):
    def test_missing_directories_and_inputs_reported(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            report = contamination_audit.load_and_audit(root)
            cov = report["coverage"]
            missing_dirs = {m["path"] for m in cov["missing_directories"]}
            self.assertIn("data/processed_v3", missing_dirs)
            self.assertIn("data/eval_v3_benchmark_splits", missing_dirs)
            self.assertTrue(any(m["kind"] == "missing_directory" for m in cov["missing_inputs"]))
            # Default processed_v2 inputs are absent in the mini root -> reported.
            self.assertTrue(any(m["kind"] == "source_missing" for m in cov["missing_inputs"]))
            self.assertFalse(cov["complete_corpus_coverage"])
            self.assertTrue(cov["fail_closed"])
            self.assertEqual(report["status"], "BLOCKED_NEEDS_OWNER_TH-07")

    def test_empty_and_whitespace_jsonl_not_full_coverage(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            d = root / "data" / "processed_v3"
            d.mkdir(parents=True)
            (d / "empty.jsonl").write_bytes(b"")
            (d / "whitespace.jsonl").write_text("\n   \n\t\n", encoding="utf-8")
            report = contamination_audit.load_and_audit(root)
            by_name = {s["name"]: s for s in report["sources_scanned"]}
            auto = [s for s in report["sources_scanned"] if s.get("auto_discovered")]
            self.assertEqual(len(auto), 2)
            for src in auto:
                self.assertEqual(src["coverage"], "EMPTY_FILE")
                self.assertFalse(src["fully_scanned"])
                self.assertEqual(src["records_scanned"], 0)
            cov = report["coverage"]
            self.assertEqual(cov["v3_processed_corpora_found"], [])
            self.assertEqual(len(cov["empty_sources"]), 2)
            self.assertIn("v3_processed_corpus", cov["missing_required_categories"])
            self.assertFalse(cov["complete_corpus_coverage"])
            self.assertTrue(any(m["kind"] == "empty_source" for m in cov["missing_inputs"]))
            # An explicit empty "full" corpus cannot satisfy coverage either.
            report2 = contamination_audit.load_and_audit(
                root, extra_corpora=[{
                    "path": str(d / "empty.jsonl"),
                    "category": "v3_processed_corpus",
                    "full_pass_corpus": True,
                }],
            )
            self.assertFalse(report2["coverage"]["full_pass_corpus_available"])
            self.assertFalse(report2["coverage"]["complete_corpus_coverage"])

    def test_malformed_jsonl_fails_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            d = root / "data" / "processed_v3"
            d.mkdir(parents=True)
            bad = d / "broken.jsonl"
            bad.write_text('{"text": "ok"}\n{"text": \n', encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(root)
            self.assertEqual(cm.exception.code, "CONTAMINATION_INPUT_INVALID_JSON")
            not_obj = d / "not_object.jsonl"
            bad.unlink()
            not_obj.write_text('[1, 2, 3]\n', encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(root)
            self.assertEqual(cm.exception.code, "CONTAMINATION_RECORD_NOT_OBJECT")

    def test_corrupted_or_empty_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            d = root / "data" / "processed_v3"
            d.mkdir(parents=True)
            _write_jsonl(d / "clean.jsonl", [{"text": "unrelated local text " * 20}])
            manifest = d / "manifest.json"
            manifest.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(root)
            self.assertEqual(cm.exception.code, "CONTAMINATION_MANIFEST_INVALID")
            manifest.write_text("{}", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(root)
            self.assertEqual(cm.exception.code, "CONTAMINATION_MANIFEST_INVALID")
            manifest.write_text(json.dumps({"schema": "test", "files": []}), encoding="utf-8")
            report = contamination_audit.load_and_audit(root)
            manifests = report["coverage"]["manifests"]
            self.assertEqual(len(manifests), 1)
            self.assertEqual(manifests[0]["status"], "VALID")
            self.assertTrue(manifests[0]["sha256"])
            self.assertTrue(report["coverage"]["manifests_all_valid"])
            # Explicit missing / corrupted manifest fails closed.
            with self.assertRaises(ProtocolError) as cm:
                contamination_audit.load_and_audit(root, manifests=[str(d / "absent.json")])
            self.assertEqual(cm.exception.code, "CONTAMINATION_MANIFEST_MISSING")
            # Valid explicit manifest is deduped with the auto-discovered one.
            report_exp = contamination_audit.load_and_audit(root, manifests=[str(manifest)])
            self.assertEqual(len(report_exp["coverage"]["manifests"]), 1)
            self.assertEqual(report_exp["coverage"]["manifests"][0]["status"], "VALID")

    def test_nested_auto_discovery_dedupes_and_merges_explicit_flags(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            pv3 = root / "data" / "processed_v3"
            clean = pv3 / "clean.jsonl"
            bench = pv3 / "benchmark_splits" / "bench.jsonl"
            derived = pv3 / "derived_variants" / "derived.jsonl"
            _write_jsonl(clean, [{"text": "unrelated local corpus text " * 20}])
            _write_jsonl(bench, [{"text": "benchmark split unrelated text " * 20}])
            _write_jsonl(derived, [{"text": "derived variant unrelated text " * 20}])
            report = contamination_audit.load_and_audit(root)
            auto = [s for s in report["sources_scanned"] if s.get("auto_discovered")]
            self.assertEqual(len(auto), 3)
            by_path = {Path(s["path"]).resolve(): s for s in auto}
            self.assertEqual(by_path[clean.resolve()]["category"], "v3_processed_corpus")
            self.assertEqual(by_path[bench.resolve()]["category"], "benchmark_split")
            self.assertEqual(by_path[derived.resolve()]["category"], "derived_variant")
            # Explicit inputs pointing at auto-discovered files merge flags instead
            # of being skipped or duplicated.
            report2 = contamination_audit.load_and_audit(
                root,
                extra_corpora=[{
                    "path": str(clean), "category": "v3_processed_corpus",
                    "full_pass_corpus": True,
                }],
                benchmark_splits=[{
                    "path": str(bench), "full_benchmark_test_splits": True,
                }],
            )
            auto2 = [s for s in report2["sources_scanned"] if s.get("auto_discovered")]
            self.assertEqual(len(auto2), 3)
            by_path2 = {Path(s["path"]).resolve(): s for s in auto2}
            self.assertTrue(by_path2[clean.resolve()].get("full_pass_corpus"))
            self.assertTrue(by_path2[clean.resolve()].get("explicit_input"))
            self.assertTrue(by_path2[bench.resolve()].get("full_benchmark_test_splits"))
            self.assertTrue(by_path2[bench.resolve()].get("explicit_input"))
            cov2 = report2["coverage"]
            self.assertTrue(cov2["full_pass_corpus_available"])
            self.assertTrue(cov2["full_benchmark_test_splits_available"])
            self.assertTrue(cov2["derived_synthetic_variants_available"])
            self.assertTrue(cov2["complete_corpus_coverage"])
            # Even complete coverage with all thresholds missing never becomes PASS.
            self.assertEqual(report2["status"], "BLOCKED_NEEDS_OWNER_TH-07")
            self.assertIsNone(report2["thresholds"])

    def test_empty_inline_source_not_full_coverage(self):
        with tempfile.TemporaryDirectory() as raw:
            root = _mini_root(Path(raw))
            from eval_v3.protocol import load_suite
            tasks, _ = load_suite(SUITES / "repetition_v3.jsonl")
            idx = contamination_audit._PromptIndex(tasks[:1])
            src = contamination_audit.scan_inline_source(idx, [], "inline_empty")
            self.assertEqual(src["coverage"], "EMPTY_INLINE_RECORDS")
            self.assertFalse(src["fully_scanned"])


class TestEvaluationWorkflowHardening(unittest.TestCase):
    """Task 05: import provenance, reuse protection, adjudication integrity."""

    _EOS_ANN = {
        "eos_observed": True, "premature_eos": False, "missing_eos": False,
        "correct_completion": True, "correct_eos": True,
    }
    _SCORES_A = {
        "correctness": 4, "completeness": 4, "reasoning_quality": 4,
        "instruction_following": 4, "code_correctness": 4, "explanation_quality": 4,
        "uncertainty_handling": 4, "hallucination_unsupported_claims": 4,
    }
    _SCORES_B = dict(_SCORES_A, completeness=2)

    def _eos_setup(self, td: Path):
        tasks = [{
            "id": "T-EOS-1", "lang": "en", "dimension": "math_reasoning",
            "eval_mode": "auto", "eos_case": "json_contract",
            "messages": [{"role": "user", "content": "Return a JSON object."}],
        }]
        template = eos_annotation.build_template(tasks)
        _write_jsonl(td / "eos_template.jsonl", template)
        pkg = td / "eos_pkg.jsonl"
        key = td / "eos_key.json"
        eos_annotation.write_blinded_package(
            tasks, template_rows=template, out_package=pkg, out_key=key,
            generations=[{"task_id": "T-EOS-1", "response_text": "{\"ok\": true}"}],
            salt="t05-eos-salt", created_utc="2026-12-30T00:00:00Z",
        )
        pkg_rows = eos_annotation.load_package(pkg)
        return tasks, template, pkg, key, pkg_rows[0]["blind_id"]

    def _th05_setup(self, td: Path, slots=("slot-A", "slot-B")):
        tasks = [{
            "id": "T-TH05-1", "lang": "en", "dimension": "math_reasoning",
            "eval_mode": "manual", "messages": [{"role": "user", "content": "Explain."}],
        }]
        template = rubric_th05.build_template(tasks)
        _write_jsonl(td / "th05_template.jsonl", template)
        tpl = []
        for slot in slots:
            pkg = td / f"{slot}.jsonl"
            key = td / f"{slot}.key.json"
            rubric_th05.write_blinded_rating_package(
                tasks, slot=slot, out_package=pkg, out_key=key,
                responses=[{"task_id": "T-TH05-1", "response_text": "Answer text."}],
                salt="t05-rating-salt", created_utc="2026-12-30T00:00:00Z",
            )
            rows = rubric_th05.load_rating_package(pkg)
            tpl.append((slot, pkg, key, rows[0]["blind_id"]))
        return tasks, template, tpl

    def test_empty_imports_and_merges_fail_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            _tasks, eos_template, eos_pkg, eos_key, bid = self._eos_setup(td)
            empty = td / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.import_annotations(eos_pkg, eos_key, empty)
            self.assertEqual(cm.exception.code, "EOS_IMPORT_EMPTY")
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.merge_annotations(eos_template, [])
            self.assertEqual(cm.exception.code, "EOS_MERGE_EMPTY")

            _ttasks, th05_template, setup = self._th05_setup(td)
            _slot, pkg_a, key_a, bid_a = setup[0]
            empty2 = td / "empty_rating.jsonl"
            empty2.write_text("\n\n", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.import_ratings(pkg_a, key_a, empty2)
            self.assertEqual(cm.exception.code, "TH05_IMPORT_EMPTY")
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.merge_ratings(th05_template, [])
            self.assertEqual(cm.exception.code, "TH05_MERGE_EMPTY")

    def test_provenance_reuse_and_blind_id_reuse_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            _tasks, eos_template, eos_pkg, eos_key, bid = self._eos_setup(td)
            eos_ann = td / "eos_a.jsonl"
            _write_jsonl(eos_ann, [{
                "blind_id": bid, "annotator_id": "human-a",
                "annotation_timestamp": "2026-12-30T00:00:00Z", "annotation": self._EOS_ANN,
            }])
            rec_a = eos_annotation.import_annotations(eos_pkg, eos_key, eos_ann)
            # Same raw file cannot be imported twice as two independent records.
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.import_annotations(eos_pkg, eos_key, [eos_ann, eos_ann])
            self.assertEqual(cm.exception.code, "EOS_IMPORT_DUPLICATE_RATER")
            fabricated = dict(rec_a[0])
            for k in ("import_schema", "source_package_sha256", "blind_id"):
                fabricated.pop(k, None)
            with self.assertRaises(ProtocolError) as cm:
                eos_annotation.merge_annotations(eos_template, rec_a + [fabricated])
            self.assertEqual(cm.exception.code, "EOS_MERGE_NOT_IMPORTED")
            # Duplicate prompt ids rejected before stats/readiness.
            for fn in (eos_annotation.descriptive_stats, eos_annotation.readiness_summary):
                with self.assertRaises(ProtocolError) as cm:
                    fn([rec_a[0], dict(rec_a[0])])
                self.assertEqual(cm.exception.code, "EOS_DUPLICATE_PROMPT")

            _ttasks, th05_template, setup = self._th05_setup(td)
            (_slot_a, pkg_a, key_a, bid_a), (_slot_b, pkg_b, key_b, bid_b) = setup
            rat_a = td / "rat_a.jsonl"
            rat_b = td / "rat_b.jsonl"
            _write_jsonl(rat_a, [{
                "blind_id": bid_a, "annotator_id": "rater-a",
                "rating_timestamp": "2026-12-30T00:00:00Z",
                "scores": self._SCORES_A, "overall_pass": True,
            }])
            _write_jsonl(rat_b, [{
                "blind_id": bid_b, "annotator_id": "rater-b",
                "rating_timestamp": "2026-12-30T00:00:00Z",
                "scores": self._SCORES_B, "overall_pass": False,
            }])
            imp_a = rubric_th05.import_ratings(pkg_a, key_a, rat_a)
            imp_b = rubric_th05.import_ratings(pkg_b, key_b, rat_b)
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.import_ratings(pkg_a, key_a, [rat_a, rat_a])
            self.assertEqual(cm.exception.code, "TH05_IMPORT_DUPLICATE_SLOT")
            fabricated2 = dict(imp_a[0])
            fabricated2.pop("source_package_sha256", None)
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.merge_ratings(th05_template, imp_a + [fabricated2])
            self.assertEqual(cm.exception.code, "TH05_MERGE_NOT_IMPORTED")
            # Same blind_id cannot be reused across two rater slots.
            reused = dict(imp_b[0], blind_id=imp_a[0]["blind_id"])
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.merge_ratings(th05_template, imp_a + [reused])
            self.assertEqual(cm.exception.code, "TH05_MERGE_BLIND_ID_REUSE")
            # Duplicate slot in merge is rejected.
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.merge_ratings(th05_template, imp_a + [imp_a[0]])
            self.assertEqual(cm.exception.code, "TH05_MERGE_DUPLICATE_SLOT")

    def test_th05_adjudication_evidence_tamper_and_replay_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            _tasks, th05_template, setup = self._th05_setup(td)
            (_slot_a, pkg_a, key_a, bid_a), (_slot_b, pkg_b, key_b, bid_b) = setup
            rat_a = td / "rat_a.jsonl"
            rat_b = td / "rat_b.jsonl"
            _write_jsonl(rat_a, [{
                "blind_id": bid_a, "annotator_id": "rater-a",
                "rating_timestamp": "2026-12-30T00:00:00Z",
                "scores": self._SCORES_A, "overall_pass": True,
            }])
            _write_jsonl(rat_b, [{
                "blind_id": bid_b, "annotator_id": "rater-b",
                "rating_timestamp": "2026-12-30T00:00:00Z",
                "scores": self._SCORES_B, "overall_pass": False,
            }])
            imp_a = rubric_th05.import_ratings(pkg_a, key_a, rat_a)
            imp_b = rubric_th05.import_ratings(pkg_b, key_b, rat_b)
            merged = rubric_th05.merge_ratings(th05_template, imp_a + imp_b)
            adj_row = {
                "task_id": "T-TH05-1", "adjudicator_id": "rater-c",
                "adjudication_timestamp": "2026-12-30T00:00:00Z",
                "scores": self._SCORES_B, "overall_pass": False,
            }
            # Tamper only the OTHER rater's evidence on one row: schema/self
            # checks still pass, but canonical cross-check must fail closed.
            tampered = json.loads(json.dumps(merged))
            for row in tampered:
                if row["rater_slot"] == "slot-A":
                    other = dict(self._SCORES_B)
                    other["completeness"] = 1
                    for ev in row["ratings_evidence"]:
                        if ev["annotator_id"] == "rater-b":
                            ev["scores"] = other
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.adjudicate_ratings(tampered, [adj_row])
            self.assertEqual(cm.exception.code, "TH05_ADJUDICATION_EVIDENCE_MISMATCH")
            result = rubric_th05.adjudicate_ratings(merged, [adj_row])
            self.assertEqual(result["adjudicated_task_ids"], ["T-TH05-1"])
            # Replaying an adjudication is rejected as not pending.
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.adjudicate_ratings(result["rows"], [adj_row])
            self.assertEqual(cm.exception.code, "TH05_ADJUDICATION_NOT_PENDING")
            # Adjudicated row scores must match preserved evidence.
            bad = json.loads(json.dumps(result["rows"]))
            bad[0]["scores"]["correctness"] = 0
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.validate_rating_row(bad[0])
            self.assertEqual(cm.exception.code, "TH05_RATING_INVALID")
            # Duplicate rating rows rejected by aggregate.
            with self.assertRaises(ProtocolError) as cm:
                rubric_th05.aggregate_ratings(result["rows"] + [dict(result["rows"][0])])
            self.assertEqual(cm.exception.code, "TH05_RATING_INVALID")


class TestReal50MParityProtocol(unittest.TestCase):
    """Task 05: unified real-50M protocol guard; micro is never 50M parity."""

    def test_real_50m_contract_rejects_micro_and_accepts_synthetic_50m_metadata(self):
        tok = parity_reproducibility.inspect_tokenizer(ROOT / "data" / "tokenizer.json")
        micro_cfg = parity_reproducibility.inspect_config(ROOT / "out_smoke" / "config.json")
        micro_sf = parity_reproducibility.inspect_safetensors(ROOT / "out_smoke" / "model.safetensors")
        tc4 = parity_reproducibility.inspect_tc4_config(ROOT / "out_smoke" / "model.tc4")
        self.assertEqual(tc4["status"], "OK")
        self.assertEqual(tc4["config"], micro_cfg["config"])
        self.assertEqual(micro_sf["param_count"], 4489856)
        contract = parity_reproducibility.check_50m_artifact_contract(tok, micro_cfg, micro_sf, tc4)
        self.assertFalse(contract["is_real_50m_v3"])
        self.assertFalse(contract["parity_claimed"])
        self.assertTrue(contract["errors"])
        self.assertFalse(contract["checks"]["config_50m_contract"])
        self.assertFalse(contract["checks"]["safetensors_param_count_50m"])
        with self.assertRaises(ProtocolError) as cm:
            parity_reproducibility.validate_50m_artifact_contract(tok, micro_cfg, micro_sf, tc4)
        self.assertEqual(cm.exception.code, "NOT_REAL_50M_V3")
        with tempfile.TemporaryDirectory() as raw:
            td = Path(raw)
            cfg_path = td / "config.json"
            cfg_path.write_text(json.dumps(parity_reproducibility.EXPECTED_50M_CONFIG), encoding="utf-8")
            cfg50 = parity_reproducibility.inspect_config(cfg_path)
            self.assertTrue(cfg50["is_50m_config"])
            self.assertEqual(cfg50["expected_params_formula"], 39_330_304)
            sf50 = {
                "sha256": "a" * 64, "bytes": 1, "tensor_count": 66,
                "param_count": 39_330_304, "dtypes": ["F32"],
            }
            tc4_50 = {
                "sha256": "b" * 64, "config": dict(parity_reproducibility.EXPECTED_50M_CONFIG),
                "status": "OK",
            }
            ok = parity_reproducibility.validate_50m_artifact_contract(tok, cfg50, sf50, tc4_50)
            self.assertTrue(ok["is_real_50m_v3"])
            self.assertFalse(ok["parity_claimed"])
            self.assertEqual(ok["observed_params"]["safetensors_param_count"], 39_330_304)
            # Any identity/config mismatch fails closed.
            bad_tok = dict(tok, sha256="0" * 64)
            self.assertFalse(parity_reproducibility.check_50m_artifact_contract(
                bad_tok, cfg50, sf50, tc4_50)["is_real_50m_v3"])
            bad_tc4 = dict(tc4_50, config=dict(parity_reproducibility.EXPECTED_50M_CONFIG, d_model=256))
            self.assertFalse(parity_reproducibility.check_50m_artifact_contract(
                tok, cfg50, sf50, bad_tc4)["is_real_50m_v3"])

    def test_strict_require_50m_rejects_micro_before_backend_load(self):
        with self.assertRaises(ProtocolError) as cm:
            parity_reproducibility.run_verification(
                model_py=ROOT / "out_smoke",
                model_rust=ROOT / "out_smoke" / "model.tc4",
                tokenizer_path=ROOT / "data" / "tokenizer.json",
                rust_binary=ROOT / "target" / "release" / "generate_v3.exe",
                suite_path=SUITES / "eos_decoding_v3.jsonl",
                task_id="EOS-ALGO-EN-04",
                max_new_tokens=1, sampling_tokens=1, benchmark_runs=1,
                device="cpu", require_50m=True,
            )
        self.assertEqual(cm.exception.code, "PARITY_REQUIRES_REAL_50M_V3")

    def test_protocol_document_exists_and_declares_not_executed(self):
        doc = (ROOT / "eval_v3" / "reports" / "PARITY_PROTOCOL_50M_V3.md").read_text(encoding="utf-8")
        for needle in ("PROTOCOL_ONLY_NOT_EXECUTED_NEEDS_OWNER_TH-06", "39 330 304",
                       "PARITY_REQUIRES_REAL_50M_V3", "NEEDS_OWNER_TH-06",
                       "никогда", "gpu_benchmark_runs=0"):
            self.assertIn(needle, doc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
