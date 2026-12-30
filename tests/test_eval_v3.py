#!/usr/bin/env python3
"""Tests for Evaluation V3 (protocol, checks, harness, rubric, CLI, suites).

All tests use FixtureBackend / synthetic records; no training, no real model
inference, no sandbox, no network, no tools executed.  Legacy eval files are
verified unchanged by SHA-256 against the V2 baseline snapshot.
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_v3 import backends, checks, harness, protocol, rubric, run_eval_v3  # noqa: E402
from eval_v3.backends import (  # noqa: E402
    BackendError,
    BackendNotImplementedError,
    FixtureBackend,
    PythonBackend,
    RustBackend,
    make_backend,
)
from eval_v3.checks import check_runner, evaluate_tool_use_mock, is_tool_use_mock_task  # noqa: E402
from eval_v3.harness import (  # noqa: E402
    legacy_word_repetition,
    run_suite,
    validate_thresholds,
)
from eval_v3.protocol import (  # noqa: E402
    REQUIRED_DIMENSIONS_V3,
    REQUIRED_TASK_FIELDS,
    ProtocolError,
    build_generation_record,
    build_prompt,
    contamination_report,
    generation_limits,
    load_suite,
    sha256_file,
    validate_task,
)
from eval_v3.rubric import (  # noqa: E402
    build_worksheet,
    load_manual_scores,
    manual_status_for_task,
    summarize_manual,
    validate_manual_entry,
)
from v3.eval_contract_v2 import (  # noqa: E402
    DISABLED_TYPES,
    TRIVIAL_ONLY_TYPES,
    combine_verdict,
    evaluate_auto_layer,
    summarize_auto_results,
)
from v3.generation_contract import (  # noqa: E402
    EOS_ID,
    GenerationContractError,
    quality_flags,
    repetition_metrics,
    summarize_generation,
    validate_generation_record,
    wilson_ci,
)
from v3.role_contract import SYSTEM_ADAPTER_V1  # noqa: E402

SUITES = Path(ROOT) / "eval_v3" / "suites"
TOKENIZER_PATH = str(Path(ROOT) / "data" / "tokenizer.json")
TOOL_EVAL_PATH = Path(ROOT) / "data" / "agent_skills" / "tool_use_v2" / "eval" / "tool_use_v2_eval.jsonl"
V1_PATH = Path(ROOT) / "eval" / "techcore_eval_v1.jsonl"

LEGACY_BASELINE = {
    "eval/run_eval.py": ("94864bbd01e12fc7fe4f0c776cd655d072e0946fffe0f44a704df895d8ede018", 50876),
    "eval/techcore_eval_v1.jsonl": ("ad7ebcc1c1d5667e674276fd8639864697ca5baab64e8d9eb572fd04e369dcf3", 33599),
    "tests/test_eval_runner.py": ("c142a274612b1d2ce8f807ea933edefdf23c2bbd513330c285d1eb6d4e3468cd", 35399),
    "v3/eval_contract_v2.py": ("362cbe88e43c7f9865e848cc0f4d8dfbfdd2f42bf4da46dac418cdce8cfe89a0", 11876),
    "v3/generation_contract.py": ("c6796a4e459ae24d504f9a76e7d80352a8ce3e2edb9817bd4814da99011cb9b1", 13507),
    "v3/role_contract.py": ("3b92588482ba61b685414efc39327c15f7280948e078baba24589eaae900df65", 12641),
    # Task 04 deliberately repaired conversation-aware packing, per-turn
    # role/EOS verification and coverage accounting in v3/sft_packing.py.
    # The three approved contracts above remain byte-identical.
    "v3/sft_packing.py": ("18a7768b3f458ee71f1b5ccef6b321c92d23a094796a5b7ac9fb81ed8c9e891e", 17069),
}

_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(TOKENIZER_PATH)
    return _TOK


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(base):
    base = Path(base)
    return {
        p.relative_to(base).as_posix(): sha_path(p)
        for p in sorted(base.rglob("*")) if p.is_file()
    }


def write_jsonl(path, rows):
    Path(path).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8", newline="\n",
    )


def rubric_obj(cid="task_quality", maxs=2):
    return {
        "scale": {"min": 0, "max": maxs},
        "criteria": [{
            "id": cid,
            "description": "Correctness and completeness of the response.",
            "weight": 1.0,
            "min_score": 1,
        }],
        "pass_rule": "explicit_rater_pass_required",
    }


def base_task(tid="T-1", **over):
    t = {
        "id": tid,
        "suite_id": "test_suite_v3",
        "suite_version": "1.0.0",
        "dimension": "math_reasoning",
        "lang": "ru",
        "eval_mode": "auto",
        "messages": [{"role": "user", "content": "Reply with ok."}],
        "max_new_tokens": 16,
        "checks": [{"type": "equals_normalized", "value": "ok"}],
        "rubric": None,
        "source": "tests/test_eval_v3.py",
        "license": "TEST_ONLY",
        "contamination_status": "TEST",
        "frozen_at": "TEST",
    }
    for k, v in over.items():
        t[k] = v
    return t


def gen_eos(text="ok"):
    return {
        "generated_token_ids": [101, 102, EOS_ID],
        "stop_reason": "eos",
        "ended_with_eos": True,
        "completion_tokens": 2,
        "decoding_steps": 3,
        "text": text,
    }


def gen_max(text="ok"):
    return {
        "generated_token_ids": [101, 102],
        "stop_reason": "max_new_tokens",
        "ended_with_eos": False,
        "completion_tokens": 2,
        "decoding_steps": 2,
        "text": text,
    }


def gen_timeout():
    return {
        "generated_token_ids": [],
        "stop_reason": "timeout",
        "ended_with_eos": False,
        "completion_tokens": 0,
        "decoding_steps": 0,
        "text": "",
    }


def gen_empty_eos():
    return {
        "generated_token_ids": [EOS_ID],
        "stop_reason": "eos",
        "ended_with_eos": True,
        "completion_tokens": 0,
        "decoding_steps": 1,
        "text": "",
    }


def manual_entry(tid, rater="r1", pass_=True, scores=None, notes=""):
    if scores is None:
        scores = {"task_quality": 2 if pass_ else 0}
    return {
        "id": tid, "rater": rater, "scores": scores,
        "pass": pass_, "notes": notes,
    }


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = run_eval_v3.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


def parse_err_json(stderr_text):
    try:
        return json.loads(stderr_text)
    except Exception as exc:
        raise AssertionError(f"expected JSON error on stderr, got: {stderr_text!r}") from exc


class TestSuitesAndAdapters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter, cls.adapter_sha = load_suite(SUITES / "eval_v1_adapter_v3.jsonl")
        cls.eos, cls.eos_sha = load_suite(SUITES / "eos_decoding_v3.jsonl")
        cls.rep, cls.rep_sha = load_suite(SUITES / "repetition_v3.jsonl")
        cls.tool, cls.tool_sha = load_suite(SUITES / "tool_use_mock_v3.jsonl")
        cls.v1 = [json.loads(l) for l in V1_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    def test_all_suites_valid_counts_unique_ids_and_dimension_coverage(self):
        self.assertEqual(len(self.adapter), 64)
        self.assertEqual(len(self.eos), 100)
        self.assertEqual(len(self.rep), 8)
        self.assertEqual(len(self.tool), 56)
        all_tasks = self.adapter + self.eos + self.rep + self.tool
        ids = [t["id"] for t in all_tasks]
        self.assertEqual(len(ids), len(set(ids)))
        # SHA-256 returned by load_suite is the real file hash.
        self.assertEqual(self.adapter_sha, sha_path(SUITES / "eval_v1_adapter_v3.jsonl"))
        self.assertEqual(self.eos_sha, sha_path(SUITES / "eos_decoding_v3.jsonl"))
        self.assertEqual(self.rep_sha, sha_path(SUITES / "repetition_v3.jsonl"))
        self.assertEqual(self.tool_sha, sha_path(SUITES / "tool_use_mock_v3.jsonl"))

        new_tasks = self.eos + self.rep
        dims = {t["dimension"] for t in new_tasks}
        self.assertTrue(set(REQUIRED_DIMENSIONS_V3).issubset(dims), REQUIRED_DIMENSIONS_V3)
        for name, tasks in (("adapter", self.adapter), ("eos", self.eos),
                            ("rep", self.rep), ("tool", self.tool)):
            langs = {t["lang"] for t in tasks}
            self.assertEqual(langs, {"ru", "en"}, name)
        self.assertEqual(sum(1 for t in self.adapter if t["lang"] == "ru"), 32)
        self.assertEqual(sum(1 for t in self.adapter if t["lang"] == "en"), 32)
        self.assertEqual(sum(1 for t in self.eos if t["lang"] == "ru"), 50)
        self.assertEqual(sum(1 for t in self.eos if t["lang"] == "en"), 50)
        for t in all_tasks:
            self.assertIn("PENDING", t["frozen_at"])
            self.assertIn("PENDING", t["contamination_status"])
            self.assertEqual(t["license"], "PROJECT_INTERNAL_EVAL_ONLY")

    def test_v1_adapter_preserves_64_id_dimension_lang_mode(self):
        self.assertEqual(len(self.v1), len(self.adapter))
        for src, got in zip(self.v1, self.adapter):
            self.assertEqual(got["id"], src["id"])
            self.assertEqual(got["dimension"], src["dimension"])
            self.assertEqual(got["lang"], src["lang"])
            self.assertEqual(got["eval_mode"], src["mode"])
            self.assertEqual(got["mode"], src["mode"])
            self.assertEqual(got["max_new_tokens"], src["max_tokens"])
            self.assertEqual(got["checks"], src["checks"] or [])
            self.assertEqual(got["key_points"], src["key_points"] or [])
            self.assertEqual(got["suite_id"], "eval_v1_adapter_v3")
            if src.get("system"):
                self.assertEqual(got["messages"][0], {"role": "system", "content": src["system"]})
                self.assertEqual(got["messages"][1], {"role": "user", "content": src["prompt"]})
                self.assertEqual(got["system_adapter"], SYSTEM_ADAPTER_V1)
                self.assertEqual(got["used_system_adapter"], SYSTEM_ADAPTER_V1)
            else:
                self.assertEqual(got["messages"], [{"role": "user", "content": src["prompt"]}])
                self.assertNotIn("system_adapter", got)
                self.assertIsNone(got["used_system_adapter"])
            if src["mode"] in ("hybrid", "manual"):
                self.assertIsInstance(got["rubric"], dict)
                self.assertTrue(got["rubric"]["criteria"])
                self.assertEqual(got["legacy_manual_note"], src.get("manual") or "")
            else:
                self.assertIsNone(got["rubric"])
        self.assertEqual(sum(1 for t in self.adapter if t["eval_mode"] == "auto"), 20)
        self.assertEqual(sum(1 for t in self.adapter if t["eval_mode"] == "hybrid"), 32)
        self.assertEqual(sum(1 for t in self.adapter if t["eval_mode"] == "manual"), 12)
        self.assertEqual(sum(1 for t in self.adapter if t["messages"][0]["role"] == "system"), 8)
        # Legacy hybrid tasks with empty checks are preserved (fail-closed in V3).
        self.assertEqual(sum(1 for t in self.adapter
                             if t["eval_mode"] == "hybrid" and not t["checks"]), 22)

    def test_tool_adapter_preserves_56_ids_and_mock_flags(self):
        recs = [json.loads(l) for l in TOOL_EVAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        prompts = [
            json.loads(l)
            for l in (TOOL_EVAL_PATH.parent / "tool_use_v2_eval_prompts.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        pmap = {p["id"]: p for p in prompts}
        self.assertEqual(len(recs), 56)
        self.assertEqual([t["id"] for t in self.tool], [r["id"] for r in recs])
        for rec, task in zip(recs, self.tool):
            self.assertEqual(task["lang"], rec["lang"])
            self.assertTrue(task["tool_use_mock"])
            self.assertTrue(is_tool_use_mock_task(task))
            self.assertEqual(task["reference_id"], rec["id"])
            self.assertIs(task["simulation"], True)
            self.assertIs(task["simulated_tool_results"], True)
            self.assertIs(task["live_execution"], False)
            self.assertEqual(task["dimension"], "tool_use_mock")
            self.assertEqual(task["eval_mode"], "auto")
            self.assertEqual(task["checks"], [{"type": "tool_use_mock"}])
            self.assertIsNone(task["rubric"])
            self.assertEqual(task["messages"], [{"role": "user", "content": pmap[rec["id"]]["prompt"]}])
            self.assertIsNone(task.get("system_adapter"))

    def test_load_suite_fail_closed(self):
        tmp = Path(tempfile.mkdtemp(prefix="eval_v3_suite_"))
        try:
            dup = tmp / "dup.jsonl"
            t = base_task("D-1")
            write_jsonl(dup, [t, dict(t)])
            with self.assertRaises(ProtocolError) as cm:
                load_suite(dup)
            self.assertEqual(cm.exception.code, "DUPLICATE_TASK_ID")

            empty = tmp / "empty.jsonl"
            empty.write_text("\n\n", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                load_suite(empty)
            self.assertEqual(cm.exception.code, "SUITE_EMPTY")

            badjson = tmp / "bad.jsonl"
            badjson.write_text('{"id": "x"\n', encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                load_suite(badjson)
            self.assertEqual(cm.exception.code, "SUITE_INVALID_JSONL")

            missing = tmp / "missing.jsonl"
            with self.assertRaises(ProtocolError) as cm:
                load_suite(missing)
            self.assertEqual(cm.exception.code, "SUITE_MISSING")

            badenc = tmp / "latin1.jsonl"
            badenc.write_bytes(b'{"id": "\xff"}\n')
            with self.assertRaises(ProtocolError) as cm:
                load_suite(badenc)
            self.assertEqual(cm.exception.code, "SUITE_NOT_UTF8")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_validate_task_rules(self):
        t = validate_task(base_task("OK-1"))
        self.assertEqual(t["mode"], "auto")
        self.assertEqual(t["used_system_adapter"], None)
        for fld in REQUIRED_TASK_FIELDS:
            c = base_task("M-1")
            c.pop(fld)
            with self.assertRaises(ProtocolError) as cm:
                validate_task(c)
            self.assertEqual(cm.exception.code, "TASK_FIELD_MISSING", fld)
        with self.assertRaises(ProtocolError) as cm:
            validate_task(base_task(eval_mode="execution"))
        self.assertEqual(cm.exception.code, "EXECUTION_MODE_FORBIDDEN")
        for kw, code in (
            ({"id": "a/b"}, "TASK_ID_INVALID"),
            ({"lang": "de"}, "TASK_LANG_INVALID"),
            ({"eval_mode": "other"}, "TASK_MODE_INVALID"),
            ({"max_new_tokens": 0}, "TASK_MAX_TOKENS_INVALID"),
            ({"max_new_tokens": True}, "TASK_MAX_TOKENS_INVALID"),
            ({"messages": []}, "TASK_MESSAGES_INVALID"),
            ({"messages": [{"role": "user", "content": "x", "extra": 1}]}, "TASK_MESSAGES_INVALID"),
            ({"messages": [{"role": "assistant", "content": "x"}]}, "TASK_MESSAGES_INVALID"),
            ({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}, "TASK_MESSAGES_INVALID"),
            ({"checks": []}, "TASK_CHECKS_REQUIRED"),
            ({"checks": "nope"}, "TASK_CHECKS_INVALID"),
            ({"checks": [{"type": ""}]}, "TASK_CHECKS_INVALID"),
            ({"eval_mode": "manual", "checks": [], "rubric": None}, "TASK_RUBRIC_REQUIRED"),
            ({"eval_mode": "hybrid", "checks": [], "rubric": None}, "TASK_HYBRID_LAYERS_REQUIRED"),
            ({"key_points": "x"}, "TASK_KEY_POINTS_INVALID"),
            ({"tool_use_mock": "yes"}, "TASK_TOOL_MOCK_FLAG_INVALID"),
        ):
            with self.subTest(kw=kw):
                c = base_task("B-1")
                c.update(kw)
                with self.assertRaises(ProtocolError) as cm:
                    validate_task(c)
                self.assertEqual(cm.exception.code, code)

        # Hybrid with rubric and empty checks is schema-valid.
        h = validate_task(base_task("H-1", eval_mode="hybrid", checks=[], rubric=rubric_obj()))
        self.assertEqual(h["checks"], [])
        # System messages require explicit adapter; no silent rewrite.
        sys_msgs = [{"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hi"}]
        with self.assertRaises(ProtocolError) as cm:
            validate_task(base_task("S-1", messages=sys_msgs))
        self.assertEqual(cm.exception.code, "SYSTEM_ADAPTER_REQUIRED")
        with self.assertRaises(ProtocolError) as cm:
            validate_task(base_task("S-1", messages=sys_msgs, system_adapter="wrong.v1"))
        self.assertEqual(cm.exception.code, "SYSTEM_ADAPTER_UNSUPPORTED")
        ok = validate_task(base_task("S-1", messages=sys_msgs, system_adapter=SYSTEM_ADAPTER_V1))
        self.assertEqual(ok["used_system_adapter"], SYSTEM_ADAPTER_V1)
        # Adapter does not allow system elsewhere or double system.
        bad_msgs = [{"role": "user", "content": "Hi"},
                    {"role": "system", "content": "Be brief."}]
        with self.assertRaises(ProtocolError) as cm:
            validate_task(base_task("S-2", messages=bad_msgs, system_adapter=SYSTEM_ADAPTER_V1))
        self.assertEqual(cm.exception.code, "TASK_MESSAGES_INVALID")

        # Rubric shape validation.
        for bad_rubric in (
            "not-object",
            {"scale": {"min": 0, "max": 2}, "criteria": [], "pass_rule": "x"},
            {"scale": {"min": 2, "max": 2}, "criteria": [{"id": "a", "description": "d", "weight": 1, "min_score": 1}], "pass_rule": "x"},
            {"scale": {"min": 0, "max": 2}, "criteria": [{"id": "a", "description": "", "weight": 1, "min_score": 1}], "pass_rule": "x"},
            {"scale": {"min": 0, "max": 2}, "criteria": [{"id": "a", "description": "d", "weight": 0, "min_score": 1}], "pass_rule": "x"},
            {"scale": {"min": 0, "max": 2}, "criteria": [{"id": "a", "description": "d", "weight": 1, "min_score": 3}], "pass_rule": "x"},
            {"scale": {"min": 0, "max": 2}, "criteria": [{"id": "a", "description": "d", "weight": 1, "min_score": 1}], "pass_rule": ""},
            {"scale": {"min": 0, "max": 2}, "criteria": [
                {"id": "a", "description": "d", "weight": 1, "min_score": 1},
                {"id": "a", "description": "d2", "weight": 1, "min_score": 1}], "pass_rule": "x"},
        ):
            with self.subTest(bad_rubric=bad_rubric):
                c = base_task("R-1", eval_mode="manual", checks=[], rubric=bad_rubric)
                with self.assertRaises(ProtocolError) as cm:
                    validate_task(c)
                self.assertEqual(cm.exception.code, "RUBRIC_INVALID")

        # Optional metadata preserved.
        extra = validate_task(base_task("X-1", custom_meta={"k": 1}))
        self.assertEqual(extra["custom_meta"], {"k": 1})

    def test_build_prompt_and_generation_limits(self):
        tok = tokenizer()
        t = validate_task(base_task("P-1", messages=[{"role": "user", "content": "Reply ok."}]))
        prompt = build_prompt(t, tok)
        ids = prompt["prompt_ids"]
        self.assertTrue(ids)
        self.assertEqual(ids[-1], 7)  # <|assistant|>
        self.assertEqual(prompt["generation_marker_pos"], len(ids) - 1)
        self.assertEqual(prompt["prompt_tokens"], len(ids))
        self.assertEqual(prompt["used_system_adapter"], None)
        self.assertEqual(prompt["prompt_text"].count("<|user|>"), 1)
        self.assertTrue(prompt["prompt_text"].endswith("<|assistant|>"))
        self.assertEqual(prompt["segments"][0]["role"], "user")

        sys_msgs = [{"role": "system", "content": "SYSTEM_MARKER"},
                    {"role": "user", "content": "USER_MARKER"}]
        st = validate_task(base_task("P-2", messages=sys_msgs, system_adapter=SYSTEM_ADAPTER_V1))
        sp = build_prompt(st, tok)
        self.assertEqual(sp["used_system_adapter"], SYSTEM_ADAPTER_V1)
        self.assertEqual(sp["prompt_ids"][-1], 7)
        self.assertIn("SYSTEM_MARKER", sp["prompt_text"])
        self.assertIn("USER_MARKER", sp["prompt_text"])
        self.assertEqual(len(sp["segments"]), 1)  # system folded into first user
        self.assertEqual(sp["segments"][0]["role"], "user")

        # Limits: min(task, available, backend cap) with correct reason.
        t2 = validate_task(base_task("L-1", max_new_tokens=100))
        self.assertEqual(generation_limits(t2, 10, 2048, 2048),
                         {"effective_max_tokens": 100, "limit_reason": "task_max_new_tokens"})
        self.assertEqual(generation_limits(t2, 2000, 2048, 2048),
                         {"effective_max_tokens": 48, "limit_reason": "model_max_seq_len"})
        self.assertEqual(generation_limits(t2, 10, 2048, 30),
                         {"effective_max_tokens": 30, "limit_reason": "backend_cap"})
        self.assertEqual(generation_limits(t2, 2000, 2048, 10),
                         {"effective_max_tokens": 10, "limit_reason": "backend_cap"})
        t3 = validate_task(base_task("L-2", max_new_tokens=10))
        self.assertEqual(generation_limits(t3, 10, 2048, 2048),
                         {"effective_max_tokens": 10, "limit_reason": "task_max_new_tokens"})
        with self.assertRaises(ProtocolError) as cm:
            generation_limits(t2, 2048, 2048, 2048)
        self.assertEqual(cm.exception.code, "PROMPT_EXCEEDS_CONTEXT")
        with self.assertRaises(ProtocolError) as cm:
            generation_limits(t2, 10, 2048, 0)
        self.assertEqual(cm.exception.code, "LIMIT_ARG_INVALID")
        with self.assertRaises(ProtocolError) as cm:
            generation_limits(t2, -1, 2048, 10)
        self.assertEqual(cm.exception.code, "LIMIT_ARG_INVALID")
        with self.assertRaises(GenerationContractError):
            build_generation_record({"stop_reason": "eos"})
        rec = build_generation_record(gen_eos("ok"))
        self.assertTrue(rec["ended_with_eos"])
        self.assertFalse(rec["truncated"])
        self.assertFalse(rec["empty_generation"])
        rec2 = build_generation_record(gen_empty_eos())
        self.assertTrue(rec2["empty_generation"])
        self.assertEqual(rec2["empty_reason"], "eos_first")

    def test_contamination_exact_and_fuzzy(self):
        corpus = [
            "Explain the difference between a process and a thread in an operating system.",
            "Binary search on a sorted array runs in O(log n) time.",
            "A hash table maps keys to values using a hash function.",
        ]
        tasks = [
            {"id": "EXACT", "messages": [{"role": "user", "content": "explain the difference between a process and a thread in an operating system"}]},
            {"id": "FUZZY", "messages": [{"role": "user", "content": "Explain the difference between a process and a thread in operating systems."}]},
            {"id": "CLEAN", "messages": [{"role": "user", "content": "Напиши короткое приветствие на русском языке."}]},
        ]
        r0 = contamination_report(tasks, corpus)
        self.assertEqual(r0["schema"], "techcore.eval_v3.contamination/1")
        self.assertEqual(r0["corpus_docs"], 3)
        self.assertEqual(r0["tasks"], 3)
        self.assertEqual(r0["exact_contaminated"], 1)
        self.assertIsNone(r0["fuzzy_threshold"])
        self.assertIsNone(r0["fuzzy_contaminated"])
        self.assertTrue(r0["any_contaminated"])
        by_id = {x["task_id"]: x for x in r0["items"]}
        self.assertTrue(by_id["EXACT"]["exact_contaminated"])
        self.assertIsNone(by_id["EXACT"]["fuzzy_contaminated"])
        self.assertFalse(by_id["CLEAN"]["exact_contaminated"])
        self.assertGreater(by_id["FUZZY"]["fuzzy_score"], 0.5)
        self.assertGreater(by_id["EXACT"]["fuzzy_score"], 0.5)

        r1 = contamination_report(tasks, corpus, fuzzy_threshold=0.5)
        self.assertEqual(r1["fuzzy_threshold"], 0.5)
        by1 = {x["task_id"]: x for x in r1["items"]}
        self.assertTrue(by1["FUZZY"]["fuzzy_contaminated"])
        self.assertTrue(by1["EXACT"]["fuzzy_contaminated"])  # exact overlap is also fuzzy 1.0
        self.assertFalse(by1["CLEAN"]["fuzzy_contaminated"])
        self.assertEqual(r1["fuzzy_contaminated"], 2)
        self.assertTrue(r1["any_contaminated"])

        r2 = contamination_report(tasks, corpus, fuzzy_threshold=0.99)
        self.assertEqual(r2["fuzzy_contaminated"], 1)  # only the exact duplicate scores 1.0
        self.assertTrue(r2["any_contaminated"])  # exact still flagged
        r3 = contamination_report([tasks[2]], corpus, fuzzy_threshold=0.5)
        self.assertEqual(r3["exact_contaminated"], 0)
        self.assertEqual(r3["fuzzy_contaminated"], 0)
        self.assertFalse(r3["any_contaminated"])
        for bad in (-0.1, 1.1, "0.5", True):
            with self.assertRaises(ProtocolError) as cm:
                contamination_report(tasks, corpus, fuzzy_threshold=bad)
            self.assertEqual(cm.exception.code, "CONTAMINATION_THRESHOLD_INVALID")
        # Empty corpus and empty prompt are not contaminated.
        r4 = contamination_report([{"id": "E", "messages": [{"role": "user", "content": ""}]}], [])
        self.assertEqual(r4["exact_contaminated"], 0)
        self.assertFalse(r4["items"][0]["exact_contaminated"])


class TestAntiFalsePass(unittest.TestCase):
    def test_code_tests_disabled_and_runner_never_called(self):
        gen = validate_generation_record(gen_eos("ok"))
        task = validate_task(base_task("C-1", checks=[{"type": "code_tests", "language": "python"}]))
        calls = []

        def runner(check, response):
            calls.append(check)
            return {"type": "code_tests", "status": "pass"}

        auto = evaluate_auto_layer(task, "ok", gen, runner)
        self.assertEqual(calls, [])
        self.assertEqual(auto["status"], "insufficient_checks")
        self.assertEqual(auto["disabled"], 1)
        self.assertEqual(auto["applicable"], 0)
        self.assertEqual(auto["check_results"][0]["status"], "disabled")
        verdict = combine_verdict(task, auto, None)
        self.assertEqual(verdict["final"], "insufficient_checks")
        self.assertNotEqual(verdict["final"], "pass")

        # Real check_runner never calls legacy_run_check for code_tests.
        with mock.patch.object(checks, "legacy_run_check", side_effect=AssertionError("called")):
            res = check_runner({"type": "code_tests", "language": "python"}, "print(1)")
        self.assertEqual(res["status"], "disabled")
        self.assertIs(res["executed"], False)
        self.assertIn("code_tests", DISABLED_TYPES)

        # Disabled check never contributes PASS even with a robust passing check.
        task2 = validate_task(base_task("C-2", checks=[
            {"type": "code_tests"},
            {"type": "equals_normalized", "value": "ok"},
        ]))
        auto2 = evaluate_auto_layer(task2, "ok", gen, check_runner)
        self.assertEqual(auto2["status"], "pass")
        self.assertEqual(auto2["disabled"], 1)
        self.assertEqual(auto2["applicable"], 1)
        self.assertEqual(auto2["passed"], 1)

    def test_trivial_only_and_keyword_checks_never_pass_alone(self):
        gen = validate_generation_record(gen_eos("cat cat cat"))
        for ctype in sorted(TRIVIAL_ONLY_TYPES):
            task = validate_task(base_task(f"K-{ctype}", checks=[{"type": ctype, "keywords": ["cat"], "value": 1}]))
            calls = []

            def runner(check, response, ctype=ctype):
                calls.append(ctype)
                # Attempt to relabel the weak declared check as a strong one.
                return {"type": "strong_custom_check", "status": "pass"}

            auto = evaluate_auto_layer(task, "cat cat cat", gen, runner)
            self.assertEqual(len(calls), 1, ctype)
            self.assertEqual(auto["status"], "insufficient_checks", ctype)
            self.assertEqual(auto["gate_reason"], "trivial_only_checks")
            self.assertEqual(auto["passed"], 1)
            verdict = combine_verdict(task, auto, None)
            self.assertNotEqual(verdict["final"], "pass", ctype)
            # Declared type wins over runner-provided type in results.
            self.assertEqual(auto["check_results"][0]["type"], ctype)
            self.assertEqual(auto["check_results"][0]["runner_type"], "strong_custom_check")

        # Robust + trivial: robust check is the basis; still need it to pass.
        task = validate_task(base_task("MIX-1", checks=[
            {"type": "language_ratio", "lang": "en", "min_ratio": 0.0},
            {"type": "equals_normalized", "value": "ok"},
        ]))
        auto_pass = evaluate_auto_layer(task, "ok", gen, check_runner)
        self.assertEqual(auto_pass["status"], "pass")
        auto_fail = evaluate_auto_layer(task, "cat", gen, check_runner)
        self.assertEqual(auto_fail["status"], "fail")
        # Actual keyword-only check via harness never passes.
        kw_task = base_task("KW-1", checks=[{"type": "contains_keywords", "keywords": ["cat"]}])
        out = run_suite([kw_task], FixtureBackend({"KW-1": gen_eos("cat")}, tokenizer=tokenizer()),
                        tokenizer())
        self.assertNotEqual(out["records"][0]["final"], "pass")

        # Unknown/error checks are errors, never PASS.
        err_task = validate_task(base_task("E-1", checks=[{"type": "unknown_check_type"}]))
        auto = evaluate_auto_layer(err_task, "ok", gen, check_runner)
        self.assertEqual(auto["status"], "error")
        self.assertEqual(combine_verdict(err_task, auto, None)["final"], "error")

    def test_manual_and_hybrid_combine_verdicts(self):
        gen = validate_generation_record(gen_eos("ok"))
        # Manual-only task: auto layer never passes; explicit manual verdict decides.
        mt = validate_task(base_task("M-1", eval_mode="manual", checks=[],
                                     rubric=rubric_obj(), messages=[{"role": "user", "content": "x"}]))
        auto_m = evaluate_auto_layer(mt, "ok", gen, check_runner)
        self.assertEqual(auto_m["status"], "not_applicable_manual_only")
        self.assertEqual(combine_verdict(mt, auto_m, "pass")["final"], "pass")
        self.assertEqual(combine_verdict(mt, auto_m, "pass")["reason"], "manual_only")
        self.assertEqual(combine_verdict(mt, auto_m, "fail")["final"], "fail")
        self.assertEqual(combine_verdict(mt, auto_m, None)["final"], "pending_manual")

        # Empty generation is fail even if a manual rater voted pass.
        auto_empty = evaluate_auto_layer(mt, "", gen_empty_eos(), check_runner)
        self.assertEqual(auto_empty["status"], "fail")
        self.assertEqual(auto_empty["gate_reason"], "empty_response")
        self.assertEqual(combine_verdict(mt, auto_empty, "pass")["final"], "fail")
        # Operational error is error even if manual pass.
        auto_to = evaluate_auto_layer(mt, "", gen_timeout(), check_runner)
        self.assertEqual(auto_to["status"], "error")
        self.assertEqual(combine_verdict(mt, auto_to, "pass")["final"], "error")

        # Hybrid needs BOTH robust auto pass and manual pass.
        ht = validate_task(base_task("H-1", eval_mode="hybrid",
                                     checks=[{"type": "equals_normalized", "value": "ok"}],
                                     rubric=rubric_obj()))
        auto_h = evaluate_auto_layer(ht, "ok", gen, check_runner)
        self.assertEqual(auto_h["status"], "pass")
        self.assertEqual(combine_verdict(ht, auto_h, "pass")["final"], "pass")
        self.assertEqual(combine_verdict(ht, auto_h, "fail")["final"], "fail")
        self.assertEqual(combine_verdict(ht, auto_h, None)["final"], "pending_manual")
        auto_h_fail = evaluate_auto_layer(ht, "no", gen, check_runner)
        self.assertEqual(auto_h_fail["status"], "fail")
        self.assertEqual(combine_verdict(ht, auto_h_fail, "pass")["final"], "fail")
        # Hybrid with no checks can never PASS (insufficient auto layer).
        ht0 = validate_task(base_task("H-0", eval_mode="hybrid", checks=[], rubric=rubric_obj()))
        auto_h0 = evaluate_auto_layer(ht0, "anything", gen, check_runner)
        self.assertEqual(auto_h0["status"], "insufficient_checks")
        self.assertEqual(combine_verdict(ht0, auto_h0, "pass")["final"], "fail")

        # Harness end-to-end with fixture backend and manual scores.
        tasks = [base_task("M-1", eval_mode="manual", checks=[], rubric=rubric_obj()),
                 ht, base_task("A-1")]
        backend = FixtureBackend({"M-1": gen_eos("manual text"), "H-1": gen_eos("ok"),
                                  "A-1": gen_eos("ok")}, tokenizer=tokenizer())
        ms = {"M-1": [manual_entry("M-1", "r1", True)],
              "H-1": [manual_entry("H-1", "r1", True)]}
        res = run_suite(tasks, backend, tokenizer(), manual_scores=ms)
        by_id = {r["task_id"]: r for r in res["records"]}
        self.assertEqual(by_id["M-1"]["final"], "pass")
        self.assertEqual(by_id["M-1"]["auto_result"]["status"], "not_applicable_manual_only")
        self.assertEqual(by_id["H-1"]["final"], "pass")
        self.assertEqual(by_id["A-1"]["final"], "pass")
        # Missing manual score -> pending_manual (never auto PASS).
        res2 = run_suite(tasks, backend, tokenizer(), manual_scores={})
        by2 = {r["task_id"]: r for r in res2["records"]}
        self.assertEqual(by2["M-1"]["final"], "pending_manual")
        self.assertEqual(by2["H-1"]["final"], "pending_manual")
        self.assertEqual(by2["A-1"]["final"], "pass")
        # Hybrid manual fail -> final fail.
        res3 = run_suite([ht], backend, tokenizer(),
                         manual_scores={"H-1": [manual_entry("H-1", "r1", False)]})
        self.assertEqual(res3["records"][0]["final"], "fail")

    def test_harness_generation_and_backend_errors_never_pass(self):
        tasks = [base_task("G-1"), base_task("G-2", eval_mode="manual", checks=[], rubric=rubric_obj())]
        # Backend raises -> error record, never pass.
        class Boom:
            name = "boom"
            max_seq_len = 2048
            max_new_tokens_cap = 2048

            def generate(self, task, prompt_ids, **kw):
                raise RuntimeError("boom")

        res = run_suite(tasks[:1], Boom(), tokenizer())
        rec = res["records"][0]
        self.assertEqual(rec["auto_result"]["status"], "error")
        self.assertEqual(rec["auto_result"]["gate_reason"], "backend_error")
        self.assertEqual(rec["final"], "error")
        self.assertIn("boom", rec["backend_error"])

        # Invalid generation contract records -> error, never pass.
        bad_records = [
            {"generated_token_ids": [5, 6], "stop_reason": "eos", "ended_with_eos": True,
             "completion_tokens": 2, "decoding_steps": 2, "text": "ok"},  # eos without token
            {"generated_token_ids": [0, 5], "stop_reason": "eos", "ended_with_eos": True,
             "completion_tokens": 1, "decoding_steps": 2, "text": "ok"},  # eos not last
            {"generated_token_ids": [5, 0], "stop_reason": "max_new_tokens", "ended_with_eos": False,
             "completion_tokens": 1, "decoding_steps": 2, "text": "ok"},  # eos with non-eos stop
            {"generated_token_ids": [5], "stop_reason": "eos", "ended_with_eos": False,
             "completion_tokens": 1, "decoding_steps": 1, "text": "ok"},  # flag mismatch
            {"generated_token_ids": [5], "stop_reason": "eos", "ended_with_eos": True,
             "completion_tokens": 0, "decoding_steps": 1, "text": "ok"},  # completion mismatch
        ]
        for i, bad in enumerate(bad_records):
            res = run_suite([tasks[0]], FixtureBackend({"G-1": bad}, tokenizer=tokenizer()), tokenizer())
            r = res["records"][0]
            self.assertEqual(r["auto_result"]["status"], "error", i)
            self.assertTrue(r["auto_result"]["gate_reason"].startswith("generation_contract_error:"), i)
            self.assertEqual(r["final"], "error", i)
            self.assertIn("generation_contract_error", r)

        # Timeout/error/cancel are not EOS and never count as EOS success.
        for stop, rec_bad in (
            ("timeout", gen_timeout()),
            ("error", {"generated_token_ids": [], "stop_reason": "error", "ended_with_eos": False,
                       "completion_tokens": 0, "decoding_steps": 0}),
            ("cancelled", {"generated_token_ids": [], "stop_reason": "cancelled", "ended_with_eos": False,
                           "completion_tokens": 0, "decoding_steps": 0}),
        ):
            res = run_suite(tasks[:1], FixtureBackend({"G-1": rec_bad}, tokenizer=tokenizer()), tokenizer())
            r = res["records"][0]
            self.assertEqual(r["auto_result"]["status"], "error", stop)
            self.assertEqual(r["auto_result"]["gate_reason"], stop)
            self.assertFalse(r["ended_with_eos"], stop)
            self.assertEqual(r["stop_reason"], stop)
            self.assertEqual(r["final"], "error")
            self.assertEqual(res["summary"]["eos"]["eos_rate"], 0.0)
            self.assertEqual(res["summary"]["eos"][stop], 1)
            if stop == "timeout":
                self.assertEqual(res["summary"]["eos"]["error"], 0)
            else:
                self.assertEqual(res["summary"]["eos"]["error_rate"], 1.0)

        # Empty generation (EOS first) fails in every mode even with manual pass.
        res = run_suite(tasks, FixtureBackend({"G-1": gen_empty_eos(), "G-2": gen_empty_eos()},
                                              tokenizer=tokenizer()),
                        tokenizer(), manual_scores={"G-2": [manual_entry("G-2", "r1", True)]})
        for r in res["records"]:
            self.assertEqual(r["auto_result"]["status"], "fail")
            self.assertEqual(r["auto_result"]["gate_reason"], "empty_response")
            self.assertEqual(r["final"], "fail")
            self.assertEqual(r["response"], "")
        self.assertEqual(res["summary"]["eos"]["empty"], 2)

        # Missing fixture response -> backend error record, never pass.
        res = run_suite([tasks[0]], FixtureBackend({}, tokenizer=tokenizer()), tokenizer())
        self.assertEqual(res["records"][0]["final"], "error")
        self.assertEqual(res["records"][0]["auto_result"]["gate_reason"], "backend_error")

        # Prompt exceeding context -> prompt_limit_error, backend not called.
        class NeverCalled:
            name = "never"
            max_seq_len = 8
            max_new_tokens_cap = 8

            def generate(self, *a, **kw):
                raise AssertionError("backend must not be called when prompt exceeds context")

        res = run_suite([tasks[0]], NeverCalled(), tokenizer())
        r = res["records"][0]
        self.assertEqual(r["auto_result"]["status"], "error")
        self.assertEqual(r["auto_result"]["gate_reason"], "prompt_limit_error")
        self.assertIn("PROMPT_EXCEEDS_CONTEXT", r["prompt_error"])

        # Real Python/Rust adapters are fail-closed when artifacts are missing
        # (Task 03 replaced the old not-implemented placeholders).
        for backend in (PythonBackend("model.bin"), RustBackend("model.bin")):
            with self.assertRaises(BackendError) as cm:
                backend.generate(tasks[0], [1, 2], max_new_tokens=4, mode="greedy", seed=1)
            self.assertEqual(cm.exception.code, "MODEL_ARTIFACT_MISSING")
            with self.assertRaises(BackendError):
                run_suite([tasks[0]], backend, tokenizer())


class TestHarnessMetrics(unittest.TestCase):
    def _four_tasks(self):
        return [
            base_task("L1", lang="ru", dimension="math_reasoning"),
            base_task("L2", lang="en", dimension="programming_debugging"),
            base_task("L3", lang="ru", dimension="math_reasoning"),
            base_task("L4", lang="en", dimension="programming_debugging"),
        ]

    def test_eos_grouping_wilson_and_ru_en_aggregation(self):
        tasks = self._four_tasks()
        backend = FixtureBackend({
            "L1": gen_eos("ok"),
            "L2": gen_max("ok"),
            "L3": gen_timeout(),
            "L4": gen_eos("no"),
        }, tokenizer=tokenizer())
        res = run_suite(tasks, backend, tokenizer(), mode="greedy", seed=7)
        recs = res["records"]
        self.assertEqual(len(recs), 4)
        finals = {r["task_id"]: r["final"] for r in recs}
        self.assertEqual(finals, {"L1": "pass", "L2": "pass", "L3": "error", "L4": "fail"})
        self.assertEqual(res["summary"]["counts"]["final"]["pass"], 2)
        self.assertEqual(res["summary"]["counts"]["final"]["fail"], 1)
        self.assertEqual(res["summary"]["counts"]["final"]["error"], 1)

        eos = res["summary"]["eos"]
        self.assertEqual(eos["n"], 4)
        self.assertEqual(eos["eos"], 2)
        self.assertEqual(eos["max_new_tokens"], 1)
        self.assertEqual(eos["max_seq_len"], 0)
        self.assertEqual(eos["timeout"], 1)
        self.assertEqual(eos["error"], 0)
        self.assertEqual(eos["truncated"], 1)
        self.assertAlmostEqual(eos["eos_rate"], 0.5)
        self.assertAlmostEqual(eos["max_new_tokens_rate"], 0.25)
        self.assertAlmostEqual(eos["timeout_rate"], 0.25)
        self.assertAlmostEqual(eos["truncated_rate"], 0.25)
        ci = eos["eos_rate_ci95"]
        self.assertEqual(ci, wilson_ci(2, 4))
        self.assertTrue(0.0 <= ci[0] < 0.5 < ci[1] <= 1.0)

        by_lang = res["summary"]["by_lang"]
        self.assertEqual(set(by_lang), {"ru", "en"})
        self.assertEqual(by_lang["ru"]["tasks"], 2)
        self.assertEqual(by_lang["ru"]["final"]["pass"], 1)
        self.assertEqual(by_lang["ru"]["final"]["error"], 1)
        self.assertEqual(by_lang["ru"]["eos"], 1)
        self.assertAlmostEqual(by_lang["ru"]["eos_rate"], 0.5)
        self.assertEqual(by_lang["en"]["tasks"], 2)
        self.assertEqual(by_lang["en"]["final"]["pass"], 1)
        self.assertEqual(by_lang["en"]["final"]["fail"], 1)
        self.assertEqual(by_lang["en"]["max_new_tokens"], 1)
        self.assertEqual(by_lang["en"]["eos"], 1)

        by_dim = res["summary"]["by_dimension"]
        self.assertEqual(set(by_dim), {"math_reasoning", "programming_debugging"})
        self.assertEqual(by_dim["math_reasoning"]["tasks"], 2)
        self.assertEqual(by_dim["programming_debugging"]["tasks"], 2)
        by_mode = res["summary"]["by_mode"]
        self.assertEqual(by_mode["auto"]["tasks"], 4)

        # Auto summary shape matches v3.eval_contract_v2.
        auto_sum = summarize_auto_results([{"task": t, "auto_result": r["auto_result"]}
                                           for t, r in zip(tasks, recs)])
        self.assertEqual(auto_sum["overall"]["tasks"], 4)
        self.assertEqual(auto_sum["overall"]["pass"], 2)
        self.assertEqual(auto_sum["overall"]["error"], 1)
        self.assertEqual(auto_sum["overall"]["fail"], 1)
        self.assertEqual(res["summary"]["auto"]["overall"]["pass"], 2)
        self.assertEqual(res["summary"]["thresholds_status"]["status"], "DIAGNOSTIC_ONLY")
        self.assertEqual(res["summary"]["quality_flags"]["mode"], "diagnostic_only")
        for r in recs:
            self.assertIsNone(r["quality_flags"]["repetition_gate"])
            self.assertIsNone(r["quality_flags"]["degenerate_gate"])
        # Generation records validate under the canonical contract.
        for r in recs:
            v = validate_generation_record(r)
            self.assertEqual(v["decoding_steps"], len(r["generated_token_ids"]))

    def test_repetition_metrics_quality_flags_and_wilson(self):
        m1 = repetition_metrics([5, 5, 5, 6, 6, 7, EOS_ID])
        self.assertEqual(m1["n_tokens_excl_eos"], 6)
        self.assertAlmostEqual(m1["unique_token_ratio"], 3 / 6)
        self.assertEqual(m1["ngram_size"], 4)
        self.assertEqual(m1["max_same_token_run"], 3)
        self.assertAlmostEqual(m1["repeated_ngram_frac"], 0.0)
        m2 = repetition_metrics([5] * 8)
        self.assertAlmostEqual(m2["unique_token_ratio"], 1 / 8)
        self.assertAlmostEqual(m2["repeated_ngram_frac"], 0.8)
        self.assertEqual(m2["max_same_token_run"], 8)
        m3 = repetition_metrics([EOS_ID])
        self.assertEqual(m3["n_tokens_excl_eos"], 0)
        self.assertIsNone(m3["unique_token_ratio"])
        self.assertIsNone(m3["repeated_ngram_frac"])
        self.assertEqual(m3["max_same_token_run"], 0)

        rec = validate_generation_record({
            "generated_token_ids": [5] * 8 + [EOS_ID], "stop_reason": "eos",
            "ended_with_eos": True, "completion_tokens": 8, "decoding_steps": 9,
        })
        flags0 = quality_flags(rec)
        self.assertIsNone(flags0["repetition_gate"])
        self.assertIsNone(flags0["degenerate_gate"])
        self.assertTrue(flags0["eos"])
        flags1 = quality_flags(rec, max_repeated_ngram_frac=0.5,
                               min_unique_token_ratio=0.2, max_same_token_run=7)
        self.assertFalse(flags1["repetition_gate"])
        self.assertFalse(flags1["degenerate_gate"])
        flags2 = quality_flags(rec, max_repeated_ngram_frac=0.9,
                               min_unique_token_ratio=0.1, max_same_token_run=8)
        self.assertTrue(flags2["repetition_gate"])
        self.assertTrue(flags2["degenerate_gate"])

        self.assertIsNone(wilson_ci(0, 0))
        lo, hi = wilson_ci(50, 100)
        self.assertTrue(0.40 < lo < 0.41)
        self.assertTrue(0.59 < hi < 0.60)
        lo0, hi0 = wilson_ci(0, 10)
        self.assertEqual(lo0, 0.0)
        self.assertTrue(0.2 < hi0 < 0.4)
        with self.assertRaises(ValueError):
            wilson_ci(5, 4)
        with self.assertRaises(ValueError):
            wilson_ci(-1, 4)

        lr1 = legacy_word_repetition("one two three one two three four five six")
        self.assertEqual(lr1["n_words"], 9)
        self.assertEqual(lr1["n_ngrams"], 7)
        self.assertAlmostEqual(lr1["repeat_ratio"], 1 / 7)
        self.assertIsNone(legacy_word_repetition("one two")["repeat_ratio"])

        # summarize_generation grouping on canonical records.
        records = [
            {"generated_token_ids": [1, 0], "stop_reason": "eos", "ended_with_eos": True,
             "completion_tokens": 1, "decoding_steps": 2, "lang": "ru"},
            {"generated_token_ids": [1, 2], "stop_reason": "max_new_tokens",
             "ended_with_eos": False, "completion_tokens": 2, "decoding_steps": 2, "lang": "en"},
        ]
        sg = summarize_generation(records, group_key="lang")
        self.assertEqual(sg["overall"]["n"], 2)
        self.assertEqual(sg["overall"]["eos"], 1)
        self.assertEqual(sg["by_group"]["ru"]["eos_rate"], 1.0)
        self.assertEqual(sg["by_group"]["en"]["eos_rate"], 0.0)

    def test_thresholds_fail_closed_and_applied_only_when_approved(self):
        args, status = validate_thresholds(None)
        self.assertIsNone(args)
        self.assertEqual(status["status"], "DIAGNOSTIC_ONLY")
        with self.assertRaises(ProtocolError) as cm:
            validate_thresholds({"status": "PENDING_OWNER_APPROVAL"})
        self.assertEqual(cm.exception.code, "THRESHOLDS_NOT_APPROVED")
        with self.assertRaises(ProtocolError) as cm:
            validate_thresholds({"status": "APPROVED", "max_same_token_run": 5})
        self.assertEqual(cm.exception.code, "THRESHOLDS_NOT_APPROVED")
        with self.assertRaises(ProtocolError) as cm:
            validate_thresholds({"status": "APPROVED", "approval_ref": "X"})
        self.assertEqual(cm.exception.code, "THRESHOLDS_INVALID")
        with self.assertRaises(ProtocolError) as cm:
            validate_thresholds({"status": "APPROVED", "approval_ref": "X", "unknown": 1})
        self.assertEqual(cm.exception.code, "THRESHOLDS_INVALID")
        for bad in (
            {"max_repeated_ngram_frac": 1.5},
            {"min_unique_token_ratio": -0.1},
            {"max_same_token_run": 0},
            {"max_same_token_run": True},
            {"min_unique_token_ratio": "0.5"},
        ):
            d = {"status": "APPROVED", "approval_ref": "X", **bad}
            with self.assertRaises(ProtocolError) as cm:
                validate_thresholds(d)
            self.assertEqual(cm.exception.code, "THRESHOLDS_INVALID")

        tasks = [base_task("T-1")]
        backend = FixtureBackend({"T-1": gen_eos("ok")}, tokenizer=tokenizer())
        thr = {"status": "APPROVED", "approval_ref": "OWNER-TEST-ONLY",
               "max_repeated_ngram_frac": 0.5, "min_unique_token_ratio": 0.1,
               "max_same_token_run": 10}
        res = run_suite(tasks, backend, tokenizer(), thresholds=thr)
        self.assertEqual(res["summary"]["thresholds_status"]["status"], "APPLIED")
        self.assertEqual(res["summary"]["thresholds_status"]["approval_ref"], "OWNER-TEST-ONLY")
        self.assertEqual(res["summary"]["quality_flags"]["mode"], "approved_thresholds_applied")
        flags = res["records"][0]["quality_flags"]
        self.assertIs(flags["repetition_gate"], True)
        self.assertIs(flags["degenerate_gate"], True)
        res0 = run_suite(tasks, backend, tokenizer())
        flags0 = res0["records"][0]["quality_flags"]
        self.assertIsNone(flags0["repetition_gate"])
        self.assertIsNone(flags0["degenerate_gate"])

    def test_repetition_diagnostics_in_summary_and_harness(self):
        # Text response with repeated words + token-level record.
        tok = tokenizer()
        repeated_text = "word " * 12
        rec = gen_eos(repeated_text)
        ids = list(tok.encode(repeated_text, add_special_tokens=False).ids) + [EOS_ID]
        rec["generated_token_ids"] = ids
        rec["completion_tokens"] = len(ids) - 1
        rec["decoding_steps"] = len(ids)
        n_tokens = len(ids) - 1
        n_unique = len(set(ids[:-1]))
        tasks = [base_task("R-1", checks=[{"type": "language_ratio", "lang": "en", "min_ratio": 0.0}])]
        # language_ratio is trivial-only -> never PASS, but metrics are still recorded.
        res = run_suite(tasks, FixtureBackend({"R-1": rec}, tokenizer=tok), tok)
        row = res["records"][0]
        self.assertEqual(row["final"], "insufficient_checks")
        self.assertEqual(row["repetition"]["n_tokens_excl_eos"], n_tokens)
        self.assertEqual(row["repetition"]["unique_token_ratio"], n_unique / n_tokens)
        self.assertGreaterEqual(row["repetition"]["max_same_token_run"], 1)
        self.assertLessEqual(row["repetition"]["max_same_token_run"], n_tokens)
        self.assertIsNotNone(row["repetition"]["legacy_word_repeat_ratio"])
        self.assertIsNotNone(res["summary"]["repetition"]["mean_unique_token_ratio"])
        self.assertEqual(res["summary"]["repetition"]["max_same_token_run"],
                         row["repetition"]["max_same_token_run"])


class TestToolUseMockAndRubric(unittest.TestCase):
    def _first_tool(self):
        tasks, _ = load_suite(SUITES / "tool_use_mock_v3.jsonl")
        task = tasks[0]
        recs = {}
        for line in TOOL_EVAL_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
        rec = recs[task["id"]]
        actions = [m["content"] for m in rec["messages"] if m["role"] == "assistant"]
        return task, rec, actions

    def test_tool_use_mock_scores_reference_trace_and_rejects_mutations(self):
        task, rec, actions = self._first_tool()
        response = json.dumps(actions, ensure_ascii=False)
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("no subprocess")), \
             mock.patch.object(os, "system", side_effect=AssertionError("no shell")), \
             mock.patch.object(socket, "create_connection", side_effect=AssertionError("no network")):
            res = evaluate_tool_use_mock(task, response)
        self.assertEqual(res["status"], "pass", res)
        self.assertEqual(res["passed"], 6)
        self.assertEqual(res["failed"], 0)
        self.assertEqual(res["errors"], 0)
        self.assertIs(res["simulation"], True)
        self.assertIs(res["simulated_tool_results"], True)
        self.assertIs(res["live_execution"], False)
        self.assertIs(res["tools_executed"], False)
        self.assertEqual(len(res["check_results"]), 6)
        self.assertEqual(res["score_of_6"], 6)

        # Wrong args in one tool_call -> fail (never PASS).
        m = re.match(r"^```json\n(.*)\n```$", actions[0].strip(), re.S)
        self.assertIsNotNone(m)
        env = json.loads(m.group(1))
        env["arguments"] = {"wrong": True}
        bad_action = "```json\n" + json.dumps(env, ensure_ascii=False) + "\n```"
        bad_resp = json.dumps([bad_action] + actions[1:], ensure_ascii=False)
        bad = evaluate_tool_use_mock(task, bad_resp)
        self.assertEqual(bad["status"], "fail")
        self.assertLess(bad["passed"], 6)
        self.assertIs(bad["simulation"], True)
        self.assertIs(bad["live_execution"], False)

        # Single action (incomplete trace) -> fail.
        single = evaluate_tool_use_mock(task, json.dumps(actions[:1], ensure_ascii=False))
        self.assertEqual(single["status"], "fail")
        # Object form {"assistant_messages": [...]} accepted.
        obj_resp = json.dumps({"assistant_messages": actions}, ensure_ascii=False)
        self.assertEqual(evaluate_tool_use_mock(task, obj_resp)["status"], "pass")
        # Plain text single action fails multi-step reference.
        self.assertEqual(evaluate_tool_use_mock(task, "just a final answer")["status"], "fail")
        # Empty response.
        empty = evaluate_tool_use_mock(task, "   ")
        self.assertEqual(empty["status"], "fail")
        self.assertEqual(empty["gate_reason"], "empty_response")
        # Missing reference record -> error.
        miss = evaluate_tool_use_mock({"id": "x", "reference_id": "missing"}, response)
        self.assertEqual(miss["status"], "error")
        self.assertEqual(miss["gate_reason"], "reference_record_missing")
        # Non-eval / non-simulated reference rejected -> error, never PASS.
        badrec = copy.deepcopy(rec)
        badrec["split"] = "train"
        t_bad = dict(task, tool_use_record=badrec)
        self.assertEqual(evaluate_tool_use_mock(t_bad, response)["status"], "error")
        badrec2 = copy.deepcopy(rec)
        badrec2["provenance"]["live_execution"] = True
        self.assertEqual(evaluate_tool_use_mock(dict(task, tool_use_record=badrec2), response)["status"], "error")

    def test_tool_use_mock_in_harness_flag_and_skip(self):
        task, rec, actions = self._first_tool()
        tok = tokenizer()
        response = json.dumps(actions, ensure_ascii=False)
        backend = FixtureBackend({task["id"]: response}, tokenizer=tok)
        skipped = run_suite([task], backend, tok)
        self.assertEqual(skipped["records"], [])
        self.assertEqual(skipped["counts"]["evaluated"], 0)
        self.assertEqual(skipped["counts"]["skipped"], 1)
        self.assertEqual(skipped["skipped"][0]["task_id"], task["id"])
        self.assertEqual(skipped["tool_use_mock"]["evaluated"], 0)
        self.assertIs(skipped["tool_use_mock"]["included_by_flag"], False)
        self.assertEqual(skipped["summary"]["counts"]["tasks_total"], 1)

        included = run_suite([task], FixtureBackend({task["id"]: response}, tokenizer=tok),
                             tok, include_tool_use_mock=True)
        self.assertEqual(len(included["records"]), 1)
        row = included["records"][0]
        self.assertEqual(row["final"], "pass")
        self.assertEqual(row["auto_result"]["status"], "pass")
        self.assertIs(row["auto_result"]["simulation"], True)
        self.assertIs(row["auto_result"]["live_execution"], False)
        self.assertIs(row["auto_result"]["tools_executed"], False)
        self.assertEqual(included["summary"]["tool_use_mock"]["evaluated"], 1)
        self.assertIs(included["summary"]["tool_use_mock"]["included_by_flag"], True)
        self.assertEqual(included["summary"]["tool_use_mock"]["status"], "PENDING_DATA-03/TH-10")

        # Mutated trace inside harness -> final fail.
        m = re.match(r"^```json\n(.*)\n```$", actions[0].strip(), re.S)
        env = json.loads(m.group(1))
        env["tool"] = "shell.exec"
        bad_action = "```json\n" + json.dumps(env, ensure_ascii=False) + "\n```"
        bad_resp = json.dumps([bad_action] + actions[1:], ensure_ascii=False)
        bad = run_suite([task], FixtureBackend({task["id"]: bad_resp}, tokenizer=tok),
                        tok, include_tool_use_mock=True)
        self.assertEqual(bad["records"][0]["final"], "fail")
        self.assertEqual(bad["records"][0]["auto_result"]["status"], "fail")

    def test_mock_backend_requires_responses_and_fixture_contract(self):
        tok = tokenizer()
        with self.assertRaises(BackendError) as cm:
            make_backend("fixture", "m", tok)
        self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_REQUIRED")
        b = FixtureBackend({"X": "hello"}, tokenizer=tok)
        rec = b.generate({"id": "X"}, [1], max_new_tokens=4, mode="greedy", seed=1)
        self.assertEqual(rec["stop_reason"], "eos")
        self.assertEqual(rec["generated_token_ids"][-1], EOS_ID)
        with self.assertRaises(BackendError) as cm:
            make_backend("fixture", "m", None, fixture_responses={"X": "hi"}).generate(
                {"id": "X"}, [1], max_new_tokens=4, mode="greedy", seed=1)
        self.assertEqual(cm.exception.code, "FIXTURE_TOKENIZER_REQUIRED")
        with self.assertRaises(BackendError) as cm:
            FixtureBackend({}, tokenizer=tok).generate(
                {"id": "MISSING"}, [1], max_new_tokens=4, mode="greedy", seed=1)
        self.assertEqual(cm.exception.code, "FIXTURE_RESPONSE_MISSING")
        with self.assertRaises(BackendError) as cm:
            make_backend("nope", "m", tok)
        self.assertEqual(cm.exception.code, "BACKEND_UNKNOWN")
        # Python/Rust backends construct fine but their generate() is fail-closed
        # (tested in TestAntiFalsePass); legacy generate --chat is never used.

    def test_fixture_response_file_errors_and_isolation(self):
        tmp = Path(tempfile.mkdtemp(prefix="eval_v3_fix_"))
        try:
            with self.assertRaises(BackendError) as cm:
                backends.load_fixture_responses(tmp / "missing.jsonl")
            self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_MISSING")
            bad = tmp / "bad.jsonl"
            bad.write_text("{oops\n", encoding="utf-8")
            with self.assertRaises(BackendError) as cm:
                backends.load_fixture_responses(bad)
            self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_INVALID")
            dup = tmp / "dup.jsonl"
            write_jsonl(dup, [{"task_id": "A", "response": "x"}, {"task_id": "A", "response": "y"}])
            with self.assertRaises(BackendError) as cm:
                backends.load_fixture_responses(dup, tokenizer=tokenizer())
            self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_DUPLICATE")
            notid = tmp / "notid.jsonl"
            write_jsonl(notid, [{"response": "x"}])
            with self.assertRaises(BackendError) as cm:
                backends.load_fixture_responses(notid)
            self.assertEqual(cm.exception.code, "FIXTURE_RESPONSES_INVALID")
            ok = tmp / "ok.jsonl"
            write_jsonl(ok, [
                {"task_id": "A", "response": "hello"},
                {"task_id": "B", "record": gen_eos("ok")},
                {"task_id": "C", "generated_token_ids": [5, 0], "stop_reason": "eos",
                 "ended_with_eos": True, "completion_tokens": 1, "decoding_steps": 2, "text": "ok"},
            ])
            loaded = backends.load_fixture_responses(ok, tokenizer=tokenizer())
            self.assertEqual(set(loaded), {"A", "B", "C"})
            self.assertEqual(loaded["A"]["text"], "hello")
            fb = FixtureBackend(responses_path=ok, tokenizer=tokenizer())
            r1 = fb.generate({"id": "B"}, [1], max_new_tokens=4, mode="greedy", seed=1)
            r1["generated_token_ids"].append(999)
            r2 = fb.generate({"id": "B"}, [1], max_new_tokens=4, mode="greedy", seed=1)
            self.assertNotIn(999, r2["generated_token_ids"])
            self.assertEqual(len(r2["generated_token_ids"]), 3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_rubric_blinding_scoring_and_aggregation(self):
        tmp = Path(tempfile.mkdtemp(prefix="eval_v3_rub_"))
        try:
            # validate/load manual scores
            ent = manual_entry("T-1", "r1", True, {"task_quality": 2}, "note")
            self.assertEqual(validate_manual_entry(ent)["id"], "T-1")
            for bad in (
                "nope", {}, {"id": "T", "rater": "r", "scores": {}, "pass": "yes"},
                {"id": "", "rater": "r", "scores": {}, "pass": True},
                {"id": "T", "rater": "", "scores": {}, "pass": True},
                {"id": "T", "rater": "r", "scores": {"a": True}, "pass": True},
                {"id": "T", "rater": "r", "scores": {"a": "2"}, "pass": True},
            ):
                with self.assertRaises(ProtocolError) as cm:
                    validate_manual_entry(bad)
                self.assertEqual(cm.exception.code, "MANUAL_SCORE_INVALID")
            mp = tmp / "scores.jsonl"
            write_jsonl(mp, [ent])
            loaded = load_manual_scores(mp)
            self.assertEqual(len(loaded["T-1"]), 1)
            with self.assertRaises(ProtocolError) as cm:
                load_manual_scores(tmp / "absent.jsonl")
            self.assertEqual(cm.exception.code, "MANUAL_SCORES_MISSING")
            dup = tmp / "dup.jsonl"
            write_jsonl(dup, [ent, ent])
            with self.assertRaises(ProtocolError) as cm:
                load_manual_scores(dup)
            self.assertEqual(cm.exception.code, "MANUAL_SCORE_DUPLICATE")
            badj = tmp / "bad.jsonl"
            badj.write_text("{bad\n", encoding="utf-8")
            with self.assertRaises(ProtocolError) as cm:
                load_manual_scores(badj)
            self.assertEqual(cm.exception.code, "MANUAL_SCORES_INVALID")

            # manual_status_for_task combinations.
            self.assertEqual(manual_status_for_task({}, [ent]), "pass")
            self.assertEqual(manual_status_for_task({}, [manual_entry("T", "r1", False)]), "fail")
            self.assertIsNone(manual_status_for_task({}, [manual_entry("T", "r1", True),
                                                           manual_entry("T", "r2", False)]))
            self.assertIsNone(manual_status_for_task({}, [manual_entry("T", "r1", None)]))
            self.assertIsNone(manual_status_for_task({}, None))
            self.assertEqual(manual_status_for_task({}, "pass"), "pass")
            self.assertEqual(manual_status_for_task({}, "fail"), "fail")

            tasks = [
                base_task("M-1", eval_mode="manual", checks=[], rubric=rubric_obj()),
                base_task("H-1", eval_mode="hybrid", rubric=rubric_obj()),
                base_task("A-1"),
            ]
            records = [
                {"task_id": "M-1", "response": "manual answer", "auto_result": {"status": "not_applicable_manual_only"},
                 "final": "pass", "verdict": {"final": "pass"}, "reason": "manual_only"},
                {"task_id": "H-1", "response": "hybrid answer", "auto_result": {"status": "pass"},
                 "final": "pending_manual", "verdict": {"final": "pending_manual"}, "reason": "manual_required"},
                {"task_id": "A-1", "response": "auto answer", "auto_result": {"status": "pass"},
                 "final": "pass", "verdict": {"final": "pass"}, "reason": "pass"},
            ]
            ws = build_worksheet(tasks, records)
            self.assertEqual(len(ws), 3)
            for row in ws:
                self.assertTrue(row["blinded"])
                for forbidden in ("auto_result", "final", "verdict", "reason", "manual_status", "checks"):
                    self.assertNotIn(forbidden, row)
            self.assertEqual(ws[0]["rubric"], rubric_obj())
            self.assertEqual(ws[1]["rubric"], rubric_obj())
            self.assertIsNone(ws[2]["rubric"])  # auto task has no rubric
            self.assertEqual(ws[0]["response"], "manual answer")
            self.assertEqual(ws[1]["task_id"], "H-1")
            # Also accepts mapping responses and dict rows with "response".
            ws2 = build_worksheet(tasks, {"M-1": {"response": "r"}, "H-1": "h"})
            self.assertEqual(ws2[0]["response"], "r")
            self.assertEqual(ws2[1]["response"], "h")
            self.assertIsNone(ws2[2]["response"])

            scores = {
                "M-1": [manual_entry("M-1", "r1", True, {"task_quality": 2}),
                        manual_entry("M-1", "r2", True, {"task_quality": 2})],
                "H-1": [manual_entry("H-1", "r1", True, {"task_quality": 2}),
                        manual_entry("H-1", "r2", False, {"task_quality": 0})],
                "UNKNOWN": [manual_entry("UNKNOWN", "r1", True)],
            }
            sm = summarize_manual(tasks, scores)
            self.assertEqual(sm["counts"]["tasks_total"], 3)
            self.assertEqual(sm["counts"]["tasks_scored"], 2)
            self.assertEqual(sm["counts"]["tasks_unscored"], 1)
            self.assertEqual(sm["counts"]["pass"], 1)
            self.assertEqual(sm["counts"]["fail"], 0)
            self.assertEqual(sm["counts"]["disagreement"], 1)
            self.assertEqual(sm["counts"]["unknown_score_ids"], 1)
            self.assertEqual(sm["unknown_score_ids"], ["UNKNOWN"])
            self.assertAlmostEqual(sm["pass_share"], 0.5)
            self.assertAlmostEqual(sm["pass_share_of_all"], 1 / 3)
            self.assertAlmostEqual(sm["criteria_mean"]["task_quality"], 1.5)
            self.assertEqual(sm["criteria_counts"]["task_quality"], 4)
            self.assertEqual(sm["agreement"]["tasks_with_multiple_raters"], 2)
            self.assertEqual(sm["agreement"]["pass_pairwise_total"], 2)
            self.assertEqual(sm["agreement"]["pass_pairwise_agree"], 1)
            self.assertAlmostEqual(sm["agreement"]["pass_pairwise_agreement"], 0.5)
            self.assertEqual(sm["agreement"]["criterion_pairwise_total"], 2)
            self.assertAlmostEqual(sm["agreement"]["criterion_pairwise_agreement"], 0.5)
            self.assertIn("TH-05", sm["note"])

            # Unknown criterion and out-of-range score rejected.
            with self.assertRaises(ProtocolError) as cm:
                summarize_manual(tasks, {"M-1": [manual_entry("M-1", "r1", True, {"nope": 2})]})
            self.assertEqual(cm.exception.code, "MANUAL_SCORE_CRITERION_UNKNOWN")
            with self.assertRaises(ProtocolError) as cm:
                summarize_manual(tasks, {"M-1": [manual_entry("M-1", "r1", True, {"task_quality": 5})]})
            self.assertEqual(cm.exception.code, "MANUAL_SCORE_OUT_OF_RANGE")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestCLIAndEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="eval_v3_cli_"))
        self.suite = self.tmp / "suite.jsonl"
        self.tasks = [
            base_task("CLI-AUTO", lang="ru", dimension="math_reasoning",
                      messages=[{"role": "user", "content": "Return JSON with answer 2."}],
                      checks=[
                          {"type": "json_valid"},
                          {"type": "json_exact_keys", "keys": ["answer"]},
                          {"type": "json_key_equals", "key": "answer", "value": 2},
                      ]),
            base_task("CLI-HYB", lang="en", dimension="programming_debugging",
                      eval_mode="hybrid",
                      messages=[{"role": "user", "content": "Reply exactly ok."}],
                      checks=[{"type": "equals_normalized", "value": "ok"}],
                      rubric=rubric_obj()),
            base_task("CLI-MAN", lang="ru", dimension="technical_explanation",
                      eval_mode="manual", checks=[], rubric=rubric_obj(),
                      messages=[{"role": "user", "content": "Explain briefly."}]),
        ]
        write_jsonl(self.suite, self.tasks)
        self.fixtures = self.tmp / "fixtures.jsonl"
        write_jsonl(self.fixtures, [
            {"task_id": "CLI-AUTO", "response": "{\"answer\": 2}"},
            {"task_id": "CLI-HYB", "response": "ok"},
            {"task_id": "CLI-MAN", "response": "final note"},
        ])
        self.model = self.tmp / "model.safetensors"
        self.model.write_bytes(b"fixture-model-bytes-not-a-real-model")
        self.manual = self.tmp / "manual.jsonl"
        write_jsonl(self.manual, [
            manual_entry("CLI-HYB", "r1", True, {"task_quality": 2}),
            manual_entry("CLI-MAN", "r1", True, {"task_quality": 2}),
        ])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _args(self, out, **extra):
        argv = [
            "--suite", str(self.suite),
            "--backend", "fixture",
            "--model", str(self.model),
            "--tokenizer", TOKENIZER_PATH,
            "--out", str(out),
            "--mode", "greedy",
            "--seed", "42",
            "--manual-scores", str(self.manual),
            "--fixture-responses", str(self.fixtures),
        ]
        for k, v in extra.items():
            if v is True:
                argv.append("--" + k.replace("_", "-"))
            elif v is not None:
                argv += ["--" + k.replace("_", "-"), str(v)]
        return argv

    def test_cli_run_evidence_check_non_overwrite_and_tamper(self):
        out = self.tmp / "run_001"
        self.assertFalse(out.exists())
        rc, stdout, stderr = run_cli(self._args(out))
        self.assertEqual(rc, 0, stderr)
        res = json.loads(stdout)
        self.assertEqual(res["status"], "EVAL_RUN_OK")
        self.assertEqual(res["records"], 3)
        self.assertEqual(res["files"], sorted([
            "generations.jsonl", "summary.json", "manual_worksheet.jsonl",
            "run_config.json", "evidence_manifest.json",
        ]))
        self.assertTrue(out.is_dir())
        self.assertEqual(sorted(p.name for p in out.iterdir()), res["files"])
        self.assertEqual(list(out.parent.glob(out.name + ".tmp-*")), [])

        gens = [json.loads(l) for l in (out / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(gens), 3)
        by_id = {g["task_id"]: g for g in gens}
        self.assertEqual(by_id["CLI-AUTO"]["final"], "pass")
        self.assertEqual(by_id["CLI-HYB"]["final"], "pass")
        self.assertEqual(by_id["CLI-MAN"]["final"], "pass")
        self.assertEqual(by_id["CLI-MAN"]["auto_result"]["status"], "not_applicable_manual_only")
        for g in gens:
            for k in ("generated_token_ids", "stop_reason", "ended_with_eos", "completion_tokens",
                      "decoding_steps", "task_id", "suite_id", "dimension", "lang", "eval_mode",
                      "prompt_tokens", "effective_max_tokens", "limit_reason", "auto_result",
                      "manual_status", "final", "reason", "repetition", "verdict"):
                self.assertIn(k, g)
            self.assertEqual(g["stop_reason"], "eos")
            self.assertTrue(g["ended_with_eos"])
            self.assertEqual(g["generated_token_ids"][-1], EOS_ID)

        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["protocol_version"], "techcore.eval.v3")
        self.assertEqual(summary["counts"]["evaluated"], 3)
        self.assertEqual(summary["counts"]["final"]["pass"], 3)
        self.assertEqual(summary["by_lang"]["ru"]["tasks"], 2)
        self.assertEqual(summary["by_lang"]["en"]["tasks"], 1)
        self.assertEqual(summary["by_dimension"]["math_reasoning"]["tasks"], 1)
        self.assertEqual(summary["by_mode"]["manual"]["tasks"], 1)
        self.assertEqual(summary["eos"]["eos_rate"], 1.0)
        self.assertEqual(summary["manual"]["counts"]["tasks_scored"], 2)
        self.assertEqual(summary["manual"]["counts"]["pass"], 2)
        self.assertEqual(summary["thresholds_status"]["status"], "DIAGNOSTIC_ONLY")

        ws = [json.loads(l) for l in (out / "manual_worksheet.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(ws), 3)
        for row in ws:
            self.assertTrue(row["blinded"])
            self.assertNotIn("auto_result", row)
            self.assertNotIn("final", row)

        rc_cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(rc_cfg["schema"], "techcore.eval_v3.run_config/1")
        self.assertEqual(rc_cfg["status"], "CANDIDATE_DIAGNOSTIC")
        self.assertEqual(rc_cfg["backend"], "fixture")
        self.assertEqual(rc_cfg["mode"], "greedy")
        self.assertEqual(rc_cfg["seed"], 42)
        self.assertFalse(rc_cfg["include_tool_use_mock"])
        self.assertEqual(rc_cfg["suite"]["sha256"], sha_path(self.suite))
        self.assertEqual(rc_cfg["model"]["sha256"], sha_path(self.model))
        self.assertEqual(rc_cfg["manual_scores"]["sha256"], sha_path(self.manual))
        self.assertEqual(
            rc_cfg["decisions_ref"]["EVAL-01"],
            "UNKNOWN — REQUIRES VERIFICATION (no owner decision record); "
            "BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE",
        )
        self.assertEqual(
            rc_cfg["decisions_ref"]["TH-05"],
            "OWNER_APPROVED(PARTIAL); TECHNICAL_VERIFICATION=NOT_VERIFIED; "
            "APPROVED_FOR_IMPLEMENTATION=false; EXECUTION_AUTHORIZED=false; "
            "BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE",
        )
        self.assertIn("--suite", rc_cfg["command"])
        self.assertEqual(rc_cfg["thresholds"], {"input": None, "status": summary["thresholds_status"]})

        ev = json.loads((out / "evidence_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(ev["schema"], "techcore.eval_v3.evidence/1")
        self.assertEqual(ev["protocol_version"], "techcore.eval.v3")
        self.assertEqual(ev["backend"], "fixture")
        for name in ("generations.jsonl", "summary.json", "manual_worksheet.jsonl", "run_config.json"):
            ent = ev["artifacts"][name]
            p = out / name
            self.assertEqual(ent["path"], name)
            self.assertEqual(ent["bytes"], p.stat().st_size)
            self.assertEqual(ent["sha256"], sha_path(p))
        self.assertEqual(ev["inputs"]["suite"]["sha256"], sha_path(self.suite))
        self.assertEqual(ev["inputs"]["tokenizer"]["sha256"], sha_path(TOKENIZER_PATH))
        self.assertIn("eval_v3/protocol.py", ev["code"])
        self.assertEqual(ev["code"]["eval_v3/protocol.py"]["sha256"], sha_path(Path(ROOT) / "eval_v3" / "protocol.py"))
        self.assertIn("python", ev["environment"])
        self.assertIn("cuda_available", ev["environment"])
        self.assertTrue(any("--suite" in str(x) for x in ev["command"]))

        # --check is read-only and verifies artifacts/inputs/code.
        before = tree_hashes(out)
        rc, stdout, stderr = run_cli([
            "--check", "--out", str(out), "--suite", str(self.suite),
            "--model", str(self.model), "--tokenizer", TOKENIZER_PATH,
        ])
        self.assertEqual(rc, 0, stderr)
        chk = json.loads(stdout)
        self.assertEqual(chk["status"], "EVAL_CHECK_OK")
        self.assertEqual(set(chk["artifacts_verified"]), {
            "generations.jsonl", "summary.json", "manual_worksheet.jsonl", "run_config.json",
        })
        self.assertGreater(chk["code_files_verified"], 5)
        self.assertEqual(chk["evidence_manifest_sha256"], sha_path(out / "evidence_manifest.json"))
        self.assertEqual(tree_hashes(out), before)

        # Re-running into existing out is refused and does not overwrite.
        rc2, stdout2, stderr2 = run_cli(self._args(out))
        self.assertEqual(rc2, 2)
        self.assertEqual(parse_err_json(stderr2)["code"], "EVAL_OUT_EXISTS")
        self.assertEqual(tree_hashes(out), before)

        # Tamper artifact -> SHA mismatch; no writes.
        def copy_out(name):
            d = self.tmp / name
            shutil.copytree(out, d)
            return d

        b1 = copy_out("tamper_artifact")
        with open(b1 / "summary.json", "ab") as f:
            f.write(b" ")
        rc, _, err = run_cli(["--check", "--out", str(b1)])
        self.assertEqual(rc, 2)
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_SHA_MISMATCH")

        b2 = copy_out("missing_artifact")
        (b2 / "manual_worksheet.jsonl").unlink()
        rc, _, err = run_cli(["--check", "--out", str(b2)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_ARTIFACT_MISSING")

        b3 = copy_out("tamper_code")
        ev3 = json.loads((b3 / "evidence_manifest.json").read_text(encoding="utf-8"))
        ev3["code"]["eval_v3/protocol.py"]["sha256"] = "0" * 64
        (b3 / "evidence_manifest.json").write_text(json.dumps(ev3, indent=2), encoding="utf-8")
        rc, _, err = run_cli(["--check", "--out", str(b3)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_CODE_MISMATCH")

        b4 = copy_out("bad_path")
        ev4 = json.loads((b4 / "evidence_manifest.json").read_text(encoding="utf-8"))
        ev4["artifacts"]["summary.json"]["path"] = "../escape.json"
        (b4 / "evidence_manifest.json").write_text(json.dumps(ev4, indent=2), encoding="utf-8")
        rc, _, err = run_cli(["--check", "--out", str(b4)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_PATH_INVALID")

        b5 = copy_out("bad_schema")
        ev5 = json.loads((b5 / "evidence_manifest.json").read_text(encoding="utf-8"))
        ev5["schema"] = "wrong"
        (b5 / "evidence_manifest.json").write_text(json.dumps(ev5, indent=2), encoding="utf-8")
        rc, _, err = run_cli(["--check", "--out", str(b5)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_SCHEMA_MISMATCH")

        b6 = copy_out("bad_json")
        (b6 / "evidence_manifest.json").write_text("{oops", encoding="utf-8")
        rc, _, err = run_cli(["--check", "--out", str(b6)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_INVALID")

        # Input mismatch when a different suite is supplied to --check.
        other = self.tmp / "other_suite.jsonl"
        write_jsonl(other, [self.tasks[0]])
        rc, _, err = run_cli(["--check", "--out", str(out), "--suite", str(other)])
        self.assertEqual(rc, 2)
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_INPUT_MISMATCH")

        # --check missing out / run dir.
        rc, _, err = run_cli(["--check"])
        self.assertEqual(parse_err_json(err)["code"], "CLI_ARG_MISSING")
        rc, _, err = run_cli(["--check", "--out", str(self.tmp / "no_such_out")])
        self.assertEqual(parse_err_json(err)["code"], "EVAL_OUT_MISSING")
        empty = self.tmp / "empty_out"
        empty.mkdir()
        rc, _, err = run_cli(["--check", "--out", str(empty)])
        self.assertEqual(parse_err_json(err)["code"], "EVIDENCE_MISSING")

        # Evidence exists and SHA verified; all code/input checks match.
        rc, stdout, stderr = run_cli(["--check", "--out", str(out)])
        self.assertEqual(rc, 0, stderr)
        self.assertEqual(json.loads(stdout)["status"], "EVAL_CHECK_OK")

    def test_cli_fail_closed_arguments_backends_and_thresholds(self):
        out = self.tmp / "out_fail"
        # Missing required args.
        rc, _, err = run_cli([])
        self.assertEqual(rc, 2)
        self.assertEqual(parse_err_json(err)["code"], "CLI_ARG_MISSING")

        # Real Python/Rust backends fail closed on the fake model artifact
        # before the output directory is created (Task 03).
        for backend, code in (("python", "MODEL_ARTIFACT_MISSING"),
                              ("rust", "MODEL_FORMAT_UNSUPPORTED")):
            argv = self._args(out, backend=None)
            argv[argv.index("--backend") + 1] = backend
            rc, _, err = run_cli(argv)
            self.assertEqual(rc, 2, backend)
            self.assertEqual(parse_err_json(err)["code"], code, backend)
            self.assertFalse(out.exists())

        # Fixture backend without responses refuses.
        argv = self._args(out)
        i = argv.index("--fixture-responses")
        del argv[i:i + 2]
        rc, _, err = run_cli(argv)
        self.assertEqual(rc, 2)
        self.assertEqual(parse_err_json(err)["code"], "FIXTURE_RESPONSES_REQUIRED")
        self.assertFalse(out.exists())

        # Missing model/tokenizer/suite files fail closed.
        argv_m = self._args(out)
        argv_m[argv_m.index("--model") + 1] = str(self.tmp / "no_model.bin")
        rc, _, err = run_cli(argv_m)
        self.assertEqual(parse_err_json(err)["code"], "MODEL_ARTIFACT_MISSING")
        argv_t = self._args(out)
        argv_t[argv_t.index("--tokenizer") + 1] = str(self.tmp / "no_tok.json")
        rc, _, err = run_cli(argv_t)
        self.assertEqual(parse_err_json(err)["code"], "TOKENIZER_MISSING")
        argv_s = self._args(out)
        argv_s[argv_s.index("--suite") + 1] = str(self.tmp / "no_suite.jsonl")
        rc, _, err = run_cli(argv_s)
        self.assertEqual(parse_err_json(err)["code"], "SUITE_MISSING")
        self.assertFalse(out.exists())

        # Unapproved thresholds are rejected, no out written.
        thr_bad = self.tmp / "thr_bad.json"
        thr_bad.write_text(json.dumps({"status": "PENDING_OWNER_APPROVAL"}), encoding="utf-8")
        rc, _, err = run_cli(self._args(out, thresholds=str(thr_bad)))
        self.assertEqual(rc, 2)
        self.assertEqual(parse_err_json(err)["code"], "THRESHOLDS_NOT_APPROVED")
        self.assertFalse(out.exists())

        # Approved thresholds applied and recorded in evidence/run_config.
        thr_ok = self.tmp / "thr_ok.json"
        thr_ok.write_text(json.dumps({
            "status": "APPROVED", "approval_ref": "OWNER-TEST-ONLY",
            "max_repeated_ngram_frac": 0.5, "min_unique_token_ratio": 0.1,
            "max_same_token_run": 10,
        }), encoding="utf-8")
        out_thr = self.tmp / "out_thr"
        rc, stdout, stderr = run_cli(self._args(out_thr, thresholds=str(thr_ok),
                                               include_tool_use_mock=True))
        self.assertEqual(rc, 0, stderr)
        summary = json.loads((out_thr / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["thresholds_status"]["status"], "APPLIED")
        self.assertEqual(summary["quality_flags"]["mode"], "approved_thresholds_applied")
        self.assertIs(summary["tool_use_mock"]["included_by_flag"], True)
        self.assertEqual(summary["tool_use_mock"]["evaluated"], 0)
        ev = json.loads((out_thr / "evidence_manifest.json").read_text(encoding="utf-8"))
        self.assertIs(ev["include_tool_use_mock"], True)
        cfg = json.loads((out_thr / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["thresholds"]["status"]["status"], "APPLIED")
        self.assertIsNotNone(cfg["thresholds"]["input"])
        rc, stdout, stderr = run_cli(["--check", "--out", str(out_thr)])
        self.assertEqual(rc, 0, stderr)

    def test_legacy_eval_files_untouched(self):
        for rel, (sha, nbytes) in LEGACY_BASELINE.items():
            p = Path(ROOT) / rel
            self.assertTrue(p.is_file(), rel)
            self.assertEqual(p.stat().st_size, nbytes, rel)
            self.assertEqual(sha_path(p), sha, rel)


if __name__ == "__main__":
    unittest.main()
