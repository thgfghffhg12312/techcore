#!/usr/bin/env python3
"""Task 03 tests: real backends, EOS/TH-02, repetition/TH-04, rubric/TH-05,
contamination/TH-07, suite audit, decision matrix, reproducibility metadata.

No training, no real 50M weights, no network, no tool execution.  Micro smoke
model ``out_smoke`` is used only to verify inference adapters; it is NOT a
50M V3 model and does not qualify as production readiness evidence.
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_v3 import (  # noqa: E402
    audit_suites,
    backends,
    contamination_audit,
    decision_status,
    eos_annotation,
    repetition_th04,
    rubric_th05,
    run_eval_v3,
)
from eval_v3.backends import (  # noqa: E402
    BackendError,
    FixtureBackend,
    PythonGenerationBackend,
    RustGenerationBackend,
    make_backend,
)
from eval_v3.checks import check_runner  # noqa: E402
from eval_v3.harness import run_suite  # noqa: E402
from eval_v3.protocol import build_prompt, load_suite, sha256_file, validate_task  # noqa: E402
from v3.eval_contract_v2 import evaluate_auto_layer  # noqa: E402
from v3.generation_contract import EOS_ID, validate_generation_record  # noqa: E402

SUITES = ROOT / "eval_v3" / "suites"
REPORTS = ROOT / "eval_v3" / "reports"
TOKENIZER_PATH = ROOT / "data" / "tokenizer.json"
SMOKE_PY_MODEL = ROOT / "out_smoke"
SMOKE_RS_MODEL = ROOT / "out_smoke" / "model.tc4"
RUST_BIN = ROOT / "target" / "release" / "generate_v3.exe"
REGISTRY_V4 = ROOT / "owner_decision_q_data_02_v1" / "TECHCORE_OWNER_DECISION_REGISTER_V4.json"

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(str(TOKENIZER_PATH))
    return _TOK


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_jsonl(path: Path, rows) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = run_eval_v3.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def base_task(tid, **over):
    t = {
        "id": tid, "suite_id": "task03_test", "suite_version": "1.0.0",
        "dimension": "math_reasoning", "lang": "en", "eval_mode": "auto",
        "messages": [{"role": "user", "content": "Return strictly JSON {\"answer\": 4}."}],
        "max_new_tokens": 16,
        "checks": [
            {"type": "json_valid"},
            {"type": "json_exact_keys", "keys": ["answer"]},
            {"type": "json_key_equals", "key": "answer", "value": 4},
        ],
        "rubric": None, "source": "tests/test_eval_v3_task03.py",
        "license": "PROJECT_INTERNAL_EVAL_ONLY",
        "contamination_status": "PENDING_TH-07", "frozen_at": "PENDING_EVAL-02",
    }
    t.update(over)
    return t


def fixture_record(text="{\"answer\": 4}", eos=True, ids=None):
    if ids is None:
        ids = [11, 12] + ([EOS_ID] if eos else [])
    return {
        "generated_token_ids": ids,
        "stop_reason": "eos" if eos else "max_new_tokens",
        "ended_with_eos": bool(eos),
        "completion_tokens": len(ids) - (1 if eos else 0),
        "decoding_steps": len(ids),
        "text": text,
    }


class TestRealBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.task = [t for t in load_suite(SUITES / "eos_decoding_v3.jsonl")[0] if t["id"] == "EOS-ALGO-EN-04"][0]
        cls.prompt = build_prompt(cls.task, cls.tok)

    def test_missing_artifacts_and_binary_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "does_not_exist"
            with self.assertRaises(BackendError) as cm:
                PythonGenerationBackend(missing, tokenizer_path=TOKENIZER_PATH).preflight()
            self.assertEqual(cm.exception.code, "MODEL_ARTIFACT_MISSING")
            with self.assertRaises(BackendError) as cm:
                RustGenerationBackend(missing, tokenizer_path=TOKENIZER_PATH, binary=str(RUST_BIN)).preflight()
            self.assertEqual(cm.exception.code, "MODEL_ARTIFACT_MISSING")
            # Python model exists but tokenizer missing
            with self.assertRaises(BackendError) as cm:
                PythonGenerationBackend(SMOKE_PY_MODEL, tokenizer_path=Path(td) / "no_tok.json").preflight()
            self.assertEqual(cm.exception.code, "TOKENIZER_MISSING")
            # Rust model exists but binary missing
            with self.assertRaises(BackendError) as cm:
                RustGenerationBackend(SMOKE_RS_MODEL, tokenizer_path=TOKENIZER_PATH,
                                      binary=str(Path(td) / "no_bin.exe")).preflight()
            self.assertEqual(cm.exception.code, "RUST_BINARY_MISSING")
            # Unknown backend and fixture without responses
            with self.assertRaises(BackendError) as cm:
                make_backend("bogus", str(SMOKE_PY_MODEL), self.tok, tokenizer_path=str(TOKENIZER_PATH))
            self.assertEqual(cm.exception.code, "BACKEND_UNKNOWN")
            with self.assertRaises(BackendError) as cm:
                make_backend("fixture", str(SMOKE_PY_MODEL), self.tok,
                             tokenizer_path=str(TOKENIZER_PATH))
            self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_REQUIRED")

    def test_python_and_rust_backends_greedy_parity_and_metadata(self):
        py = PythonGenerationBackend(SMOKE_PY_MODEL, tokenizer_path=TOKENIZER_PATH, tokenizer=self.tok,
                                     max_seq_len=1024, max_new_tokens_cap=64, device="cpu")
        rs = RustGenerationBackend(SMOKE_RS_MODEL, tokenizer_path=TOKENIZER_PATH, tokenizer=self.tok,
                                   binary=str(RUST_BIN), max_seq_len=1024, max_new_tokens_cap=64)
        pre_py = py.preflight()
        pre_rs = rs.preflight()
        for pre in (pre_py, pre_rs):
            self.assertEqual(pre["status"], "BACKEND_PREFLIGHT_OK")
            self.assertFalse(pre["test_only"])
            self.assertTrue(pre["production_evidence_eligible"])
            self.assertEqual(pre["generation_contract"], "techcore.generation.v1")
        r_py = py.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=4, mode="greedy", seed=42)
        r_rs = rs.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=4, mode="greedy", seed=42)
        validate_generation_record(r_py)
        validate_generation_record(r_rs)
        self.assertEqual(r_py["schema"], "techcore.generation.v1")
        self.assertEqual(r_rs["schema"], "techcore.generation.v1")
        self.assertEqual(r_py["generated_token_ids"], r_rs["generated_token_ids"])
        self.assertEqual(r_py["stop_reason"], r_rs["stop_reason"])
        self.assertEqual(r_py["completion_tokens"], r_rs["completion_tokens"])
        # Python metadata
        m = r_py["metadata"]
        self.assertEqual(m["backend"], "python")
        self.assertEqual(m["task_id"], self.task["id"])
        self.assertEqual(m["finish_reason"], r_py["stop_reason"])
        self.assertEqual(m["eos_observed"], r_py["ended_with_eos"])
        self.assertIs(m["error"], None)
        self.assertIsInstance(m["params"], int)
        self.assertGreater(m["params"], 4_000_000)
        self.assertGreater(m["prompt_tokens"], 0)
        self.assertEqual(m["completion_tokens"], r_py["completion_tokens"])
        self.assertGreaterEqual(m["duration_ms"], 0.0)
        ident = m["model_identity"]
        self.assertEqual(ident["checkpoint_sha256"], sha256_file(SMOKE_PY_MODEL / "model.safetensors"))
        self.assertEqual(ident["config_sha256"], sha256_file(SMOKE_PY_MODEL / "config.json"))
        self.assertEqual(ident["tokenizer_sha256"], sha256_file(TOKENIZER_PATH))
        self.assertEqual(ident["params"], m["params"])
        # Rust metadata
        rm = r_rs["metadata"]
        self.assertEqual(rm["backend"], "rust")
        self.assertEqual(rm["task_id"], self.task["id"])
        self.assertEqual(rm["finish_reason"], r_rs["stop_reason"])
        self.assertEqual(rm["eos_observed"], r_rs["ended_with_eos"])
        self.assertIsNone(rm["error"])
        self.assertEqual(rm["params"], m["params"])
        rid = rm["model_identity"]
        self.assertEqual(rid["model_sha256"], sha256_file(SMOKE_RS_MODEL))
        self.assertEqual(rid["tokenizer_sha256"], sha256_file(TOKENIZER_PATH))
        self.assertEqual(rid["binary_sha256"], sha256_file(RUST_BIN))
        self.assertEqual(rid["params"], m["params"])
        self.assertTrue(rid["config_sha256"])
        self.assertEqual(rm["checkpoint_data_sha256"], sha256_file(SMOKE_RS_MODEL))
        self.assertEqual(rm["model_sha256"], sha256_file(SMOKE_RS_MODEL))
        self.assertIsInstance(rm["duration_ms"], (int, float))
        self.assertEqual(rm["generated_token_count"], len(r_rs["generated_token_ids"]))

    def test_sampling_deterministic_per_backend_and_greedy_contract(self):
        py = PythonGenerationBackend(SMOKE_PY_MODEL, tokenizer_path=TOKENIZER_PATH, tokenizer=self.tok,
                                     max_seq_len=1024, max_new_tokens_cap=64)
        rs = RustGenerationBackend(SMOKE_RS_MODEL, tokenizer_path=TOKENIZER_PATH, tokenizer=self.tok,
                                   binary=str(RUST_BIN), max_seq_len=1024, max_new_tokens_cap=64)
        a = py.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=2, mode="sampling", seed=7)
        b = py.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=2, mode="sampling", seed=7)
        self.assertEqual(a["generated_token_ids"], b["generated_token_ids"])
        c = rs.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=2, mode="sampling", seed=7)
        d = rs.generate(self.task, self.prompt["prompt_ids"], max_new_tokens=2, mode="sampling", seed=7)
        self.assertEqual(c["generated_token_ids"], d["generated_token_ids"])
        # sampling is diagnostic; per-backend RNG differs (documented), so do not require equality cross-backend

    def test_backend_error_and_missing_generation_interface_fail(self):
        class FailingBackend:
            name = "python"
            max_seq_len = 128
            max_new_tokens_cap = 32

            def generate(self, task, prompt_ids, **kwargs):
                raise BackendError("RUST_PREFLIGHT_FAILED", "simulated setup failure for test")

        class NoGenerate:
            name = "rust"

        suite = [validate_task(base_task("T-FAIL"))]
        with self.assertRaises(BackendError) as cm:
            run_suite(suite, FailingBackend(), self.tok)
        self.assertIn(cm.exception.code, backends.SETUP_ERROR_CODES)
        from eval_v3.protocol import ProtocolError
        with self.assertRaises(ProtocolError) as cm2:
            run_suite(suite, NoGenerate(), self.tok)
        self.assertEqual(cm2.exception.code, "BACKEND_INVALID")
        # per-task generation failure is recorded as error, never PASS
        rec = fixture_record(text="not json", eos=True)
        fb = FixtureBackend({sid: rec for sid in ["T-FAIL"]})
        res = run_suite(suite, fb, self.tok)
        self.assertEqual(res["records"][0]["final"], "fail")
        self.assertNotEqual(res["records"][0]["final"], "pass")

    def test_fixture_isolation_and_cli_test_only_markers(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            suite = tmp / "suite.jsonl"
            task = base_task("FIX-1")
            write_jsonl(suite, [task])
            out = tmp / "out"
            rc, stdout, stderr = run_cli([
                "--suite", str(suite), "--backend", "fixture", "--model", str(SMOKE_PY_MODEL),
                "--tokenizer", str(TOKENIZER_PATH), "--out", str(out), "--mode", "greedy",
                "--fixture-responses", str(tmp / "resp.jsonl"),
            ])
            self.assertEqual(rc, 2)
            # missing responses file is fail-closed
            self.assertIn("FIXTURE_RESPONSES_MISSING", stderr)
            resp = tmp / "resp.jsonl"
            write_jsonl(resp, [{"task_id": "FIX-1", "record": fixture_record()}])
            rc, stdout, stderr = run_cli([
                "--suite", str(suite), "--backend", "fixture", "--model", str(SMOKE_PY_MODEL),
                "--tokenizer", str(TOKENIZER_PATH), "--out", str(out), "--mode", "greedy",
                "--fixture-responses", str(resp),
            ])
            self.assertEqual(rc, 0, stderr)
            res = json.loads(stdout)
            self.assertEqual(res["status"], "EVAL_RUN_OK")
            rc_cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
            self.assertTrue(rc_cfg["test_only"])
            self.assertFalse(rc_cfg["production_evidence_eligible"])
            self.assertEqual(rc_cfg["fixture_isolation"]["test_only"], True)
            self.assertEqual(rc_cfg["generation_contract"], "techcore.generation.v1")
            for key in ("timestamp_utc", "environment", "backend_preflight", "decisions_ref"):
                self.assertIn(key, rc_cfg)
            self.assertIn("python", rc_cfg["environment"])
            self.assertIn("cuda_available", rc_cfg["environment"])
            ev = json.loads((out / "evidence_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(ev["test_only"])
            self.assertFalse(ev["production_evidence_eligible"])
            self.assertEqual(ev["backend"], "fixture")
            gen_rows = [json.loads(l) for l in (out / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(gen_rows[0]["backend"], "fixture")
            self.assertIsNone(gen_rows[0]["generation_metadata"])
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["verdict_scope"], "TEST_ONLY_FIXTURE_NOT_FOR_PRODUCTION")
            self.assertEqual(summary["backend"]["test_only"], True)
            self.assertFalse(summary["backend"]["production_evidence_eligible"])
            # --check reports markers
            rc, stdout, stderr = run_cli(["--check", "--out", str(out), "--suite", str(suite),
                                          "--model", str(SMOKE_PY_MODEL), "--tokenizer", str(TOKENIZER_PATH)])
            self.assertEqual(rc, 0, stderr)
            chk = json.loads(stdout)
            self.assertEqual(chk["status"], "EVAL_CHECK_OK")
            self.assertTrue(chk["test_only"])
            self.assertFalse(chk["production_evidence_eligible"])
            # tamper model identity / suite fingerprint -> fail closed
            suite.write_text(suite.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            rc, stdout, stderr = run_cli(["--check", "--out", str(out), "--suite", str(suite),
                                          "--model", str(SMOKE_PY_MODEL), "--tokenizer", str(TOKENIZER_PATH)])
            self.assertEqual(rc, 2)
            self.assertIn("EVIDENCE_INPUT_MISMATCH", stderr)
            # hybrid task without manual scores cannot PASS
            suite_b = tmp / "suite_b.jsonl"
            rb = rubric_th05.build_th05_rubric()
            task_b = base_task(
                "HYB-1", eval_mode="hybrid",
                checks=[{"type": "json_valid"}],
                rubric={
                    "scale": {"min": 0, "max": 2},
                    "criteria": [{"id": "c", "description": "quality", "weight": 1.0, "min_score": 1}],
                    "pass_rule": "explicit_rater_pass_required",
                },
            )
            write_jsonl(suite_b, [task_b])
            write_jsonl(resp, [{"task_id": "HYB-1", "record": fixture_record()}])
            out_b = tmp / "out_b"
            rc, stdout, stderr = run_cli([
                "--suite", str(suite_b), "--backend", "fixture", "--model", str(SMOKE_PY_MODEL),
                "--tokenizer", str(TOKENIZER_PATH), "--out", str(out_b),
                "--fixture-responses", str(resp),
            ])
            self.assertEqual(rc, 0, stderr)
            s_b = json.loads((out_b / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s_b["overall"]["final"]["pass"], 0)
            self.assertEqual(s_b["overall"]["final"]["pending_manual"], 1)

    def test_real_backends_cli_metadata_and_check(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            suite = tmp / "suite.jsonl"
            task = base_task("REAL-1", max_new_tokens=3)
            # Use an English task that will generate tokens; checks irrelevant for metadata test
            write_jsonl(suite, [task])
            for backend_name, model in (("python", SMOKE_PY_MODEL), ("rust", SMOKE_RS_MODEL)):
                out = tmp / f"out_{backend_name}"
                argv = [
                    "--suite", str(suite), "--backend", backend_name, "--model", str(model),
                    "--tokenizer", str(TOKENIZER_PATH), "--out", str(out), "--mode", "greedy",
                ]
                if backend_name == "rust":
                    argv += ["--rust-binary", str(RUST_BIN)]
                rc, stdout, stderr = run_cli(argv)
                self.assertEqual(rc, 0, stderr)
                rc_cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
                self.assertEqual(rc_cfg["backend"], backend_name)
                self.assertFalse(rc_cfg["test_only"])
                self.assertTrue(rc_cfg["production_evidence_eligible"])
                self.assertEqual(rc_cfg["backend_preflight"]["status"], "BACKEND_PREFLIGHT_OK")
                self.assertIn("environment", rc_cfg)
                self.assertIn("timestamp_utc", rc_cfg)
                self.assertEqual(rc_cfg["decisions_ref"]["EVAL-01"],
                                 run_eval_v3.DECISIONS_REF["EVAL-01"])
                row = json.loads((out / "generations.jsonl").read_text(encoding="utf-8").splitlines()[0])
                gm = row["generation_metadata"]
                self.assertIsInstance(gm, dict)
                self.assertEqual(gm["backend"], backend_name)
                self.assertIn("model_identity", gm)
                self.assertIn("finish_reason", gm)
                self.assertIn("eos_observed", gm)
                self.assertIn("params", gm)
                self.assertIsInstance(gm["params"], int)
                validate_generation_record(row)
                ev = json.loads((out / "evidence_manifest.json").read_text(encoding="utf-8"))
                self.assertFalse(ev["test_only"])
                self.assertTrue(ev["production_evidence_eligible"])
                check_argv = ["--check", "--out", str(out), "--suite", str(suite)]
                if backend_name == "python":
                    # model directory fingerprint check
                    check_argv += ["--model", str(SMOKE_PY_MODEL), "--tokenizer", str(TOKENIZER_PATH)]
                else:
                    check_argv += ["--model", str(SMOKE_RS_MODEL), "--tokenizer", str(TOKENIZER_PATH)]
                rc, stdout, stderr = run_cli(check_argv)
                self.assertEqual(rc, 0, stderr)
                self.assertEqual(json.loads(stdout)["status"], "EVAL_CHECK_OK")

    def test_missing_model_cli_fails_without_output(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            suite = tmp / "suite.jsonl"
            write_jsonl(suite, [base_task("MISS-1")])
            out = tmp / "out"
            for backend_name in ("python", "rust"):
                rc, stdout, stderr = run_cli([
                    "--suite", str(suite), "--backend", backend_name,
                    "--model", str(tmp / "no_model.bin"),
                    "--tokenizer", str(TOKENIZER_PATH), "--out", str(out),
                ])
                self.assertEqual(rc, 2)
                self.assertIn("MODEL_ARTIFACT_MISSING", stderr)
                self.assertFalse(out.exists())

    def test_check_rejects_unconfirmed_model_identity_and_incomplete_results(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            suite = tmp / "suite.jsonl"
            write_jsonl(suite, [base_task("ID-1")])
            resp = tmp / "resp.jsonl"
            write_jsonl(resp, [{"task_id": "ID-1", "record": fixture_record()}])
            out = tmp / "out"
            rc, stdout, stderr = run_cli([
                "--suite", str(suite), "--backend", "fixture", "--model", str(SMOKE_PY_MODEL),
                "--tokenizer", str(TOKENIZER_PATH), "--out", str(out),
                "--fixture-responses", str(resp),
            ])
            self.assertEqual(rc, 0, stderr)
            # A different model directory means the model identity is not confirmed.
            other_model = tmp / "other_model"
            other_model.mkdir()
            (other_model / "config.json").write_text('{"model":"different"}', encoding="utf-8")
            (other_model / "model.safetensors").write_bytes(b"not-the-same-model")
            rc, _, err = run_cli([
                "--check", "--out", str(out), "--suite", str(suite),
                "--model", str(other_model), "--tokenizer", str(TOKENIZER_PATH),
            ])
            self.assertEqual(rc, 2)
            self.assertIn("EVIDENCE_INPUT_MISMATCH", err)
            # Incomplete artifacts never validate as evidence.
            incomplete = tmp / "incomplete"
            shutil.copytree(out, incomplete)
            (incomplete / "summary.json").unlink()
            rc, _, err = run_cli(["--check", "--out", str(incomplete)])
            self.assertEqual(rc, 2)
            self.assertIn("EVIDENCE_ARTIFACT_MISSING", err)
            # Truncated/partial results break the evidence SHA (never PASS).
            partial = tmp / "partial"
            shutil.copytree(out, partial)
            lines = (partial / "generations.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 1)
            (partial / "generations.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            rc, _, err = run_cli(["--check", "--out", str(partial)])
            self.assertEqual(rc, 2)
            self.assertIn("EVIDENCE_SHA_MISMATCH", err)


class TestEOSAnnotationTH02(unittest.TestCase):
    def test_eos_suite_100_balanced_no_encoding_corruption(self):
        tasks, _ = load_suite(SUITES / "eos_decoding_v3.jsonl")
        self.assertEqual(len(tasks), 100)
        self.assertEqual(sum(1 for t in tasks if t["lang"] == "ru"), 50)
        self.assertEqual(sum(1 for t in tasks if t["lang"] == "en"), 50)
        self.assertEqual(len({t["dimension"] for t in tasks}), 8)
        self.assertGreaterEqual(len({t["max_new_tokens"] for t in tasks}), 8)
        self.assertEqual(len({t["eos_case"] for t in tasks}), 8)
        self.assertEqual(tasks[0]["suite_version"], "1.1.0")
        ru = [t for t in tasks if t["lang"] == "ru"]
        for t in ru:
            text = t["messages"][0]["content"]
            self.assertTrue(any("\u0400" <= ch <= "\u04ff" for ch in text), t["id"])
            self.assertNotIn("????", text, t["id"])
            for c in (t.get("rubric") or {}).get("criteria", []):
                self.assertNotIn("????", c["description"], t["id"])
        # original ten ids preserved
        ids = {t["id"] for t in tasks}
        for tid in ("EOS-MATH-RU-01", "EOS-DEBUG-EN-02", "EOS-CODE-RU-03", "EOS-ALGO-EN-04",
                    "EOS-SYS-EN-05", "EOS-TECH-RU-06", "EOS-IF-EN-07", "EOS-CONTRA-RU-08",
                    "EOS-INSUFF-EN-09", "EOS-INSUFF-RU-10"):
            self.assertIn(tid, ids)

    def test_annotation_template_fields_validator_and_blocked_status(self):
        tasks, _ = load_suite(SUITES / "eos_decoding_v3.jsonl")
        template_path = ROOT / "eval_v3" / "eos_annotation_template.jsonl"
        rows = eos_annotation.load_template(template_path)
        self.assertEqual(len(rows), 100)
        task_ids = {t["id"] for t in tasks}
        self.assertEqual({r["prompt_id"] for r in rows}, task_ids)
        for r in rows:
            for k in eos_annotation.REQUIRED_ANNOTATION_FIELDS:
                self.assertIn(k, r)
            self.assertIsNone(r["annotation"])
            self.assertIsNone(r["annotator_id"])
            self.assertIsNone(r["annotation_timestamp"])
            self.assertEqual(r["annotation_status"], "NEEDS_HUMAN_ANNOTATION")
            eos_annotation.validate_annotation_row(r, task_ids=task_ids)
        summary = eos_annotation.readiness_summary(rows)
        self.assertFalse(summary["annotation_complete"])
        self.assertEqual(summary["annotated_rows"], 0)
        self.assertEqual(summary["status"], "BLOCKED_NEEDS_HUMAN_ANNOTATION")
        # A fake annotation without annotator identity is rejected.
        fake = dict(rows[0])
        fake["annotation"] = {
            "eos_observed": True, "premature_eos": False, "missing_eos": False,
            "correct_completion": True, "correct_eos": True,
        }
        fake["annotation_status"] = "ANNOTATED_SINGLE"
        with self.assertRaises(Exception):
            eos_annotation.validate_annotation_row(fake)
        # A properly attributed annotation is accepted, but template remains unannotated
        good = dict(fake)
        good["annotator_id"] = "human-annotator-1"
        good["annotation_timestamp"] = "2026-12-30T00:00:00Z"
        eos_annotation.validate_annotation_row(good)
        self.assertEqual(eos_annotation.readiness_summary([good] + rows[1:])["annotated_rows"], 1)


class TestRepetitionTH04(unittest.TestCase):
    def test_exact_vs_fragment_ru_en_length_raw_evidence_and_no_thresholds(self):
        text_en = "This is a complete sentence. This is a complete sentence. alpha beta gamma alpha beta gamma alpha beta gamma delta epsilon zeta eta theta."
        r = repetition_th04.analyze_repetition([5, 6, 7, 8, 9, 10, 11, 11, 11], text_en,
                                               task_id="R-1", lang="en", dimension="technical_explanation")
        self.assertIsNone(r["thresholds"])
        self.assertEqual(r["threshold_status"], "NEEDS_OWNER_TH-04")
        self.assertIsNone(r["verdict"])
        self.assertGreaterEqual(r["exact_repeats"]["exact_duplicate_sentences"], 1)
        self.assertGreaterEqual(r["repeated_fragments"]["word_3gram"]["repeated_occurrences"], 1)
        self.assertEqual(r["length"]["n_tokens_excl_eos"], 9)
        self.assertGreaterEqual(r["exact_repeats"]["max_same_token_run"], 3)
        self.assertIn("text", r["raw_evidence"])
        self.assertEqual(r["raw_evidence"]["text"], text_en)
        self.assertIsNotNone(r["v2_compatibility"]["legacy_word_3gram_repeat_ratio_raw"])
        self.assertIsNotNone(r["v2_compatibility"]["legacy_word_3gram_repeat_ratio_prose"])
        ru = repetition_th04.analyze_repetition([1, 2, 3], "Это предложение. Это предложение. Тест повторов.", lang="ru")
        self.assertGreaterEqual(ru["exact_repeats"]["exact_duplicate_sentences"], 1)
        self.assertEqual(ru["raw_evidence"]["text"], "Это предложение. Это предложение. Тест повторов.")
        # Empty/short generation cannot be declared pass or have thresholds
        short = repetition_th04.analyze_repetition([EOS_ID], "", lang="en")
        self.assertIsNone(short["repeated_fragments"]["word_3gram"]["repeated_frac"])
        self.assertIsNone(short["thresholds"])

    def test_code_and_structured_false_positive_masking(self):
        json_text = json.dumps({"value": "ok-ok", "items": ["x", "x", "x"], "nested": {"n": 1, "n2": 1}})
        r = repetition_th04.analyze_repetition([1, 2, 3, 4], json_text, lang="en")
        self.assertTrue(r["false_positive_controls"]["masking"]["structured_json"])
        self.assertEqual(r["exact_repeats"]["exact_duplicate_sentences"], 0)
        self.assertEqual(r["repeated_fragments"]["word_3gram"]["repeated_occurrences"], 0)
        # raw metrics retained
        self.assertIn("token_ids", r["raw_evidence"])
        code_text = "Explanation before code.\n```python\nx = 1\nprint(x)\nprint(x)\nprint(x)\n```\nDone."
        c = repetition_th04.analyze_repetition([1, 2], code_text, lang="en")
        self.assertTrue(c["false_positive_controls"]["masking"]["code_present"])
        self.assertGreater(c["false_positive_controls"]["masking"]["masked_char_count"], 0)
        self.assertEqual(c["repeated_fragments"]["word_3gram"]["repeated_occurrences"], 0)

    def test_aggregate_groups_rules_and_method_report(self):
        items = []
        for i, (lang, text) in enumerate([("en", "One two three one two three four."),
                                          ("ru", "Один два три один два три четыре."),
                                          ("en", "Short.")]):
            items.append(repetition_th04.analyze_repetition(
                [1, 2, 3, 4], text, lang=lang, dimension="math_reasoning" if i == 0 else "technical_explanation"))
        agg = repetition_th04.aggregate_repetition(items)
        self.assertEqual(agg["tasks"], 3)
        self.assertEqual(agg["thresholds"], None)
        self.assertIsNone(agg["pass_verdict"])
        self.assertIn("lang:ru", agg["groups"])
        self.assertIn("lang:en", agg["groups"])
        self.assertGreaterEqual(len([k for k in agg["groups"] if k.startswith("token_bucket:")]), 1)
        method = repetition_th04.method_document()
        self.assertIsNone(method["thresholds"])
        self.assertEqual(method["threshold_status"], "NEEDS_OWNER_TH-04")
        on_disk = json.loads((REPORTS / "repetition_th04_method.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["method_version"], repetition_th04.METHOD_VERSION)
        self.assertIsNone(on_disk["thresholds"])


class TestRubricTH05(unittest.TestCase):
    def test_rubric_eight_criteria_zero_to_four_anchors(self):
        rubric = rubric_th05.build_th05_rubric()
        rubric_th05.validate_th05_rubric(rubric)
        self.assertEqual(rubric["scale"], {"min": 0, "max": 4})
        ids = [c["id"] for c in rubric["criteria"]]
        self.assertEqual(ids, list(rubric_th05.TH05_CRITERIA))
        self.assertEqual(len(ids), 8)
        for c in rubric["criteria"]:
            self.assertEqual(set(c["anchors"]), {"0", "1", "2", "3", "4"})
            self.assertTrue(all(c["anchors"][str(i)].strip() for i in range(5)))
        self.assertIsNone(rubric["agreement_threshold"])
        self.assertEqual(rubric["threshold_status"], "NEEDS_OWNER_TH-05")

    def test_template_at_least_96_slots_no_fake_scores(self):
        rows = rubric_th05.load_template(ROOT / "eval_v3" / "manual_rating_template_th05.jsonl")
        self.assertGreaterEqual(len(rows), 96)
        self.assertEqual(len({r["rating_id"] for r in rows}), len(rows))
        for r in rows:
            self.assertTrue(r["blinded"])
            self.assertTrue(r["independent"])
            self.assertIsNone(r["annotator_id"])
            self.assertIsNone(r["overall_pass"])
            self.assertTrue(all(v is None for v in r["scores"].values()))
            self.assertEqual(r["annotation_status"], "NEEDS_HUMAN_ANNOTATION")
            rubric_th05.validate_rating_row(r)
        agg = rubric_th05.aggregate_ratings(rows)
        self.assertFalse(agg["min_manual_ratings_met"])
        self.assertEqual(agg["completed_ratings"], 0)
        self.assertEqual(agg["status"], "BLOCKED_NEEDS_HUMAN_RATINGS")
        self.assertIsNone(agg["thresholds"])
        self.assertIsNone(agg["pass_verdict"])
        self.assertGreaterEqual(agg["min_manual_ratings"], 96)
        # Reject fake/partial/out-of-range/blinding-violating entries
        fake = dict(rows[0])
        fake["scores"] = {c: 4 for c in rubric_th05.TH05_CRITERIA}
        fake["overall_pass"] = True
        with self.assertRaises(Exception):
            rubric_th05.validate_rating_row(fake)  # no annotator id/timestamp
        bad_score = dict(fake, annotator_id="a1", rating_timestamp="2026-12-30T00:00:00Z")
        bad_score["scores"] = {c: 5 for c in rubric_th05.TH05_CRITERIA}
        with self.assertRaises(Exception):
            rubric_th05.validate_rating_row(bad_score)
        partial = dict(fake, annotator_id="a1", rating_timestamp="2026-12-30T00:00:00Z")
        partial["scores"] = {c: (None if i else 3) for i, c in enumerate(rubric_th05.TH05_CRITERIA)}
        with self.assertRaises(Exception):
            rubric_th05.validate_rating_row(partial)
        unblinded = dict(rows[0], auto_result={"status": "pass"})
        with self.assertRaises(Exception):
            rubric_th05.validate_rating_row(unblinded)

    def test_aggregate_real_ratings_and_disagreement_without_invented_thresholds(self):
        rows = rubric_th05.load_template(ROOT / "eval_v3" / "manual_rating_template_th05.jsonl")
        # Fill first 96 slots as real attributable ratings to exercise >=96 gate.
        completed = []
        for idx, r in enumerate(rows[:96]):
            c = dict(r)
            c["annotator_id"] = f"human-{r['rater_slot']}-{idx}"
            c["rating_timestamp"] = "2026-12-30T00:00:00Z"
            c["scores"] = {cid: 3 for cid in rubric_th05.TH05_CRITERIA}
            c["overall_pass"] = True
            c["annotation_status"] = "ANNOTATED_SINGLE"
            rubric_th05.validate_rating_row(c)
            completed.append(c)
        # Make one pair disagree (tasks have slot-A/slot-B adjacent)
        completed[0] = dict(completed[0], overall_pass=True)
        completed[1] = dict(completed[1], overall_pass=False)
        completed[1]["disagreement_status"] = "DISAGREED"
        completed[1]["adjudication_status"] = "PENDING"
        agg = rubric_th05.aggregate_ratings(completed + rows[96:])
        self.assertTrue(agg["min_manual_ratings_met"])
        self.assertEqual(agg["completed_ratings"], 96)
        self.assertEqual(agg["status"], "COMPLETE_PENDING_OWNER_THRESHOLDS")
        self.assertIsNone(agg["thresholds"])
        self.assertIsNone(agg["pass_verdict"])
        self.assertEqual(agg["threshold_status"], "NEEDS_OWNER_TH-05")
        self.assertEqual(len(agg["disagreement_tasks"]), 1)
        self.assertGreaterEqual(agg["adjudication_pending_tasks"], 1)
        self.assertEqual(set(agg["by_language"]), {"ru", "en"})


class TestContaminationTH07(unittest.TestCase):
    def test_exact_fuzzy_terminology_and_provenance(self):
        tasks = [
            {"id": "C-EXACT", "suite_id": "s", "lang": "ru", "dimension": "math_reasoning",
             "messages": [{"role": "user", "content": "Вычисли 17*23 и верни строго JSON объект с ключом answer."}]},
            {"id": "C-TERM", "suite_id": "s", "lang": "en", "dimension": "technical_explanation",
             "messages": [{"role": "user", "content": "HTTP status code 404 means the resource was not found; explain."}]},
            {"id": "C-NONE", "suite_id": "s", "lang": "en", "dimension": "math_reasoning",
             "messages": [{"role": "user", "content": "Unrelated unique prompt about orbital mechanics of exoplanets."}]},
        ]
        idx = contamination_audit._PromptIndex(tasks)
        src = contamination_audit.scan_inline_source(idx, [
            {"id": "rec-1", "source": "test-src", "source_url": "https://example.invalid/a", "license": "MIT",
             "text": "Вычисли 17*23 и верни строго JSON объект с ключом answer."},
            {"id": "rec-2", "source": "test-src", "text": "HTTP status code 404 means the requested resource was not found."},
        ], "inline_test")
        rep = contamination_audit.build_report(tasks, idx, [src])
        self.assertIn(rep["status"], ("BLOCKED_CONTAMINATION_FOUND_NEEDS_OWNER_TH-07",))
        self.assertFalse(rep["coverage"]["complete_corpus_coverage"])
        self.assertFalse(rep["coverage"]["full_pass_corpus_available"])
        by_id = {it["prompt_id"]: it for it in rep["items"]}
        ex = by_id["C-EXACT"]
        self.assertEqual(ex["classification"], "exact_match")
        self.assertEqual(len(ex["exact_matches"]), 1)
        prov = ex["exact_matches"][0]
        self.assertEqual(prov["source"], "inline_test")
        self.assertEqual(prov["record_id"], "rec-1")
        self.assertEqual(prov["record_source_url"], "https://example.invalid/a")
        self.assertEqual(prov["record_license"], "MIT")
        self.assertTrue(prov["record_text_sha256"])
        self.assertEqual(by_id["C-TERM"]["classification"], "shared_technical_terminology_or_boilerplate_only")
        self.assertEqual(by_id["C-TERM"]["fuzzy_candidates_count"], 1)
        self.assertIn("shared_technical_terminology_or_boilerplate_only", by_id["C-TERM"]["fuzzy_candidates_top"][0]["scores"]["classification"])
        self.assertEqual(by_id["C-NONE"]["classification"], "no_match_in_available_sources")
        self.assertEqual(rep["summary"]["exact_matches_total"], 1)
        self.assertIsNone(rep["thresholds"])
        self.assertEqual(rep["threshold_status"], "NEEDS_OWNER_TH-07")

    def test_no_exact_still_blocked_and_real_report_status(self):
        tasks = [{"id": "C-1", "suite_id": "s", "lang": "en", "dimension": "math_reasoning",
                  "messages": [{"role": "user", "content": "Completely unique astronomy question about pulsars and magnetars."}]}]
        idx = contamination_audit._PromptIndex(tasks)
        src = contamination_audit.scan_inline_source(idx, [{"id": "r", "text": "A totally unrelated cooking recipe with potatoes."}], "inline")
        rep = contamination_audit.build_report(tasks, idx, [src])
        self.assertEqual(rep["summary"]["exact_matches_total"], 0)
        self.assertTrue(rep["status"].startswith("BLOCKED"))
        self.assertNotEqual(rep["status"], "PASS")
        on_disk = json.loads((REPORTS / "contamination_audit_th07.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["status"], "BLOCKED_NEEDS_OWNER_TH-07")
        self.assertFalse(on_disk["coverage"]["complete_corpus_coverage"])
        self.assertEqual(on_disk["prompts_total"], 228)
        self.assertEqual(on_disk["summary"]["exact_matches_total"], 0)
        self.assertEqual(on_disk["thresholds"], None)
        self.assertEqual(len(on_disk["coverage"]["available_sources_scanned_fully"]), 2)
        self.assertTrue((REPORTS / "contamination_audit_th07.md").is_file())
        md = (REPORTS / "contamination_audit_th07.md").read_text(encoding="utf-8")
        self.assertIn("BLOCKED_NEEDS_OWNER_TH-07", md)
        self.assertIn("Exact prompt matches", md)


class TestSuiteAuditAndDecisionStatus(unittest.TestCase):
    def test_real_suite_audit_report_and_tool_mock_integrity(self):
        report = json.loads((REPORTS / "suite_audit_v3.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], audit_suites.AUDIT_SCHEMA)
        self.assertTrue(report["structural_ok"], report["structural_issues"])
        self.assertEqual(report["structural_issues"], [])
        self.assertFalse(report["evaluation_pass_claimed"])
        self.assertEqual(report["status"], "STRUCTURAL_AUDIT_PASS_WITH_BLOCKERS")
        self.assertEqual(report["totals"]["tasks"], 228)
        self.assertTrue(report["totals"]["ids_unique"])
        self.assertEqual(report["totals"]["cross_suite_duplicate_prompts"], [])
        self.assertEqual(report["totals"]["required_dimensions_missing"], [])
        self.assertTrue(report["totals"]["all_suites_have_ru_and_en"])
        self.assertEqual(report["keyword_only_pass_check"]["violations"], [])
        self.assertFalse(report["keyword_only_pass_check"]["marginally_passed_by_trivial_only"])
        self.assertGreater(report["keyword_only_pass_check"]["trivial_only_tasks_checked"], 0)
        for t in report["keyword_only_pass_check"]["tasks"]:
            self.assertNotEqual(t["gated_auto_status"], "pass")
            self.assertFalse(t["any_auto_pass"])
        tool = report["tool_use_mock"]
        self.assertEqual(tool["tasks_checked"], 56)
        self.assertEqual(tool["references_verified"], 56)
        self.assertFalse(tool["fake_tool_use_results_detected"])
        self.assertEqual(tool["issues"], [])
        self.assertTrue(tool["all_simulation_only_verified"])
        self.assertEqual(report["train_eval_leak_check"]["status"], "BLOCKED_NEEDS_OWNER_TH-07")
        self.assertGreaterEqual(len(report["blockers"]), 5)

    def test_audit_detects_keyword_only_false_pass_and_fake_tool_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "eval_v3" / "suites"
            sdir.mkdir(parents=True)
            # One keyword-only auto task + one tool task that claims live execution
            t_kw = base_task("KW-1", checks=[{"type": "sql_keywords_all", "keywords": ["select", "from"]}])
            # protocol validate_task allows keyword check; audit runs evaluate_auto_layer
            tool_task = base_task(
                "TU-1", suite_id="tool_use_mock_v3", dimension="tool_use_mock",
                messages=[{"role": "user", "content": "List files via mock tool."}],
                checks=[{"type": "tool_use_mock"}], tool_use_mock=True,
                reference_id="tool_use_v2:eval:en:0001", simulation=True,
                simulated_tool_results=True, live_execution=True,
            )
            write_jsonl(sdir / "eval_v1_adapter_v3.jsonl", [t_kw])
            write_jsonl(sdir / "tool_use_mock_v3.jsonl", [tool_task])
            # minimal other suites to satisfy load_suite if expected counts overridden only for two files
            tool_eval = root / "data" / "agent_skills" / "tool_use_v2" / "eval" / "tool_use_v2_eval.jsonl"
            tool_eval.parent.mkdir(parents=True)
            write_jsonl(tool_eval, [{
                "id": "tool_use_v2:eval:en:0001", "split": "eval",
                "simulation": True, "simulated_tool_results": True,
                "provenance": {"kind": "synthetic_mock", "live_execution": True},
            }])
            rep = audit_suites.audit_suites(root, expected_counts={"eval_v1_adapter_v3.jsonl": 1, "tool_use_mock_v3.jsonl": 1})
            kw = rep["keyword_only_pass_check"]
            self.assertEqual(kw["trivial_only_tasks_checked"], 1)
            self.assertFalse(kw["violations"])
            self.assertEqual(kw["tasks"][0]["gated_auto_status"], "insufficient_checks")
            self.assertFalse(kw["tasks"][0]["any_auto_pass"])
            # live_execution/task flags and provenance violations detected
            self.assertTrue(rep["tool_use_mock"]["fake_tool_use_results_detected"])
            issues = " ".join(rep["tool_use_mock"]["issues"])
            self.assertIn("simulation flags", issues)
            self.assertIn("live_execution", issues)
            self.assertFalse(rep["tool_use_mock"]["all_simulation_only_verified"])
            # structural audit fails on issues (suite list lacks ru/en/dims as expected here)
            self.assertEqual(rep["status"], "STRUCTURAL_AUDIT_FAIL")

    def test_keyword_only_auto_layer_never_pass(self):
        t = validate_task(base_task("KW-2", checks=[{"type": "sql_keywords_all", "keywords": ["select", "from"]}]))
        gen = {"generated_token_ids": [1], "stop_reason": "max_new_tokens",
               "ended_with_eos": False, "completion_tokens": 1, "decoding_steps": 1}
        res = evaluate_auto_layer(t, "select * from users", gen, check_runner)
        self.assertEqual(res["status"], "insufficient_checks")
        self.assertEqual(res["gate_reason"], "trivial_only_checks")
        self.assertNotEqual(res["status"], "pass")

    def test_decision_status_matrix_matches_canonical_registry(self):
        report = json.loads((REPORTS / "EVALUATION_DECISIONS_STATUS.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema"], decision_status.REPORT_SCHEMA)
        self.assertEqual(len(report["items"]), 16)
        self.assertEqual(report["canonical_registry_sha256"], sha256_file(REGISTRY_V4))
        s = report["summary"]
        self.assertTrue(s["all_owner_statuses_unchanged"])
        self.assertFalse(s["evaluation_pass_claimed"])
        self.assertEqual(s["technically_verified_items"], [])
        self.assertEqual(s["approved_for_implementation_items"], [])
        self.assertEqual(s["execution_authorized_items"], [])
        self.assertEqual(s["canonical_blockers_closed"], [])
        self.assertEqual(set(s["unknown_owner_status_items"]), {"EVAL-01", "EVAL-02", "EVAL-03", "EVAL-04"})
        by_id = {it["id"]: it for it in report["items"]}
        reg = json.loads(REGISTRY_V4.read_text(encoding="utf-8"))
        new_by_q = {x["question_id"]: x for x in reg["new_owner_decisions"]}
        for i in range(1, 12):
            key = f"TH-{i:02d}"
            it = by_id[key]
            rec = new_by_q[f"Q-{key}"]
            self.assertEqual(it["owner_decision_status"], rec["owner_decision_status"])
            self.assertEqual(it["owner_decision_status"], "OWNER_APPROVED")
            self.assertEqual(it["technical_verification"], "NOT_VERIFIED")
            self.assertFalse(it["approved_for_implementation"])
            self.assertFalse(it["execution_authorized"])
            self.assertEqual(it["canonical_blocker_status"], "BLOCKED_OPEN_NO_AUTO_CLOSURE")
            self.assertFalse(it["owner_status_changed_by_task03"])
            self.assertFalse(it["blocker_closed_automatically"])
        for ev in ("EVAL-01", "EVAL-02", "EVAL-03", "EVAL-04"):
            it = by_id[ev]
            self.assertTrue(it["owner_decision_status"].startswith("UNKNOWN — REQUIRES VERIFICATION"))
            self.assertEqual(it["canonical_blocker_status"], "BLOCKED_OPEN_NO_AUTO_CLOSURE")
            self.assertEqual(it["technical_verification"], decision_status.UNKNOWN_OWNER_STATUS)
        d3 = by_id["DATA-03"]
        self.assertEqual(d3["owner_decision_status"], new_by_q["Q-DATA-03"]["owner_decision_status"])
        self.assertEqual(d3["owner_decision_status"], "OWNER_CONFIRMED")
        self.assertEqual(d3["canonical_blocker_status"], "BLOCKED_OPEN_NO_AUTO_CLOSURE")
        self.assertTrue(
            "conditional" in d3["canonical_note"].lower()
            or "условное" in d3["canonical_note"].lower()
        )
        for key in ("TH-02", "TH-04", "TH-05", "TH-07", "TH-10", "DATA-03"):
            self.assertTrue(by_id[key]["remaining_blockers"])
        # All listed evidence files that exist are real; missing ones only if genuinely absent
        for it in report["items"]:
            for p in it["implementation_evidence"]:
                self.assertTrue((ROOT / p).is_file(), f"missing evidence {p}")
        # decision refs in run_config no longer legacy PENDING labels
        for k, v in run_eval_v3.DECISIONS_REF.items():
            self.assertNotIn("PENDING_OWNER_APPROVAL", v, k)
            self.assertIn("BLOCKED_OPEN_NO_AUTO_CLOSURE", v, k)
        self.assertIn("UNKNOWN — REQUIRES VERIFICATION", run_eval_v3.DECISIONS_REF["EVAL-01"])


if __name__ == "__main__":
    unittest.main()
