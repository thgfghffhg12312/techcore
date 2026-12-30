# -*- coding: utf-8 -*-
"""Tests for the versioned V3 preparation helpers (no training/inference)."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v3.role_contract import (  # noqa: E402
    ASSISTANT_ID,
    EOS_ID,
    ROLE_IDS,
    RoleContractError,
    SYSTEM_ADAPTER_V1,
    USER_ID,
    apply_system_adapter,
    serialize_messages,
    validate_messages,
)
from v3.sft_packing import build_units, pack_records, pack_units  # noqa: E402
from v3.generation_contract import (  # noqa: E402
    GenerationContractError,
    quality_flags,
    repetition_metrics,
    summarize_generation,
    validate_generation_record,
)
from v3.eval_contract import (  # noqa: E402
    combine_verdict,
    evaluate_auto_layer,
    summarize_auto_results,
)


def _load_tokenizer():
    from tokenizers import Tokenizer
    path = os.path.join(ROOT, "data", "tokenizer.json")
    return Tokenizer.from_file(path)


def _rec(rid, text_u, text_a, extra=None):
    msgs = [
        {"role": "user", "content": text_u},
        {"role": "assistant", "content": text_a},
    ]
    if extra:
        msgs.extend(extra)
    return {"doc_id": rid, "messages": msgs}


def _gen(ids, stop=None, ended=None, completion=None, steps=None, **extra):
    if stop is None:
        stop = "eos" if ids and ids[-1] == 0 else "max_new_tokens"
    if ended is None:
        ended = stop == "eos"
    if completion is None:
        completion = sum(1 for t in ids if t != 0)
    if steps is None:
        steps = len(ids)
    rec = {
        "generated_token_ids": list(ids),
        "stop_reason": stop,
        "ended_with_eos": ended,
        "completion_tokens": completion,
        "decoding_steps": steps,
    }
    rec.update(extra)
    return rec


class RealTokenizerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _load_tokenizer()

    def test_real_tokenizer_ids_and_specials(self):
        self.assertEqual(self.tok.get_vocab_size(), 32768)
        expected = {
            "<|eos|>": 0,
            "<|fim_prefix|>": 1,
            "<|fim_suffix|>": 2,
            "<|fim_middle|>": 3,
            "<|think|>": 4,
            "</|think|>": 5,
            "<|user|>": 6,
            "<|assistant|>": 7,
        }
        for token, tid in expected.items():
            self.assertEqual(self.tok.token_to_id(token), tid)
            self.assertEqual(
                self.tok.encode(token, add_special_tokens=False).ids, [tid]
            )
        # No native system role token in the frozen 50M V3 tokenizer.
        additions = {t.content for t in self.tok.get_added_tokens_decoder().values()}
        self.assertNotIn("<|system|>", additions)


class RoleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _load_tokenizer()

    def test_serialize_masks_only_assistant_and_its_eos(self):
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        out = serialize_messages(msgs, self.tok, doc_id="d1")
        ids, mask = out["token_ids"], out["mask"]
        self.assertEqual(ids[0], USER_ID)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertEqual(mask[0], 0)
        asst_pos = ids.index(ASSISTANT_ID)
        self.assertEqual(mask[asst_pos], 0)
        self.assertTrue(all(m == 1 for m in mask[asst_pos + 1:]))
        self.assertTrue(all(m == 0 for m in mask[:asst_pos]))
        seg = out["segments"][1]
        self.assertEqual(sum(mask), seg["content_end"] - seg["content_start"] + 1)
        self.assertEqual(out["n_messages"], 2)
        self.assertTrue(out["ends_with_assistant"])
        self.assertIsNone(out["system_adapter"])
        # Deterministic serialization.
        out2 = serialize_messages(msgs, self.tok, doc_id="d1")
        self.assertEqual(out, out2)

    def test_unknown_role_fails_closed(self):
        msgs = [{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}]
        with self.assertRaises(RoleContractError) as ctx:
            validate_messages(msgs, doc_id="bad")
        self.assertEqual(ctx.exception.code, "ROLE_NOT_ALLOWED")

    def test_system_requires_explicit_versioned_adapter(self):
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "Answer"},
        ]
        with self.assertRaises(RoleContractError) as ctx:
            serialize_messages(msgs, self.tok, doc_id="sys")
        self.assertEqual(ctx.exception.code, "SYSTEM_REQUIRES_EXPLICIT_ADAPTER")
        normalized, applied = apply_system_adapter(
            msgs, adapter_version=SYSTEM_ADAPTER_V1, doc_id="sys"
        )
        self.assertEqual(applied, SYSTEM_ADAPTER_V1)
        self.assertEqual([m["role"] for m in normalized], ["user", "assistant"])
        self.assertEqual(normalized[0]["content"], "Be concise.\n\nQuestion")

    def test_literal_special_token_in_content_is_rejected(self):
        msgs = [
            {"role": "user", "content": "x <|eos|> y"},
            {"role": "assistant", "content": "ok"},
        ]
        with self.assertRaises(RoleContractError) as ctx:
            validate_messages(msgs, doc_id="lit")
        self.assertEqual(ctx.exception.code, "LITERAL_SPECIAL_TOKEN")

    def test_empty_content_and_bad_structure_rejected(self):
        cases = [
            ([], "MESSAGES_NOT_NONEMPTY_LIST"),
            ([{"role": "user", "content": "   "}, {"role": "assistant", "content": "a"}], "EMPTY_CONTENT"),
            ([{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}], "FIRST_ROLE_MUST_BE_USER"),
            ([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}], "ROLES_MUST_ALTERNATE"),
            ([{"role": "user", "content": "a", "extra": 1}, {"role": "assistant", "content": "b"}], "MESSAGE_UNKNOWN_FIELDS"),
        ]
        for msgs, code in cases:
            with self.assertRaises(RoleContractError) as ctx:
                validate_messages(msgs, doc_id="struct")
            self.assertEqual(ctx.exception.code, code)

    def test_generation_prompt_appends_assistant_marker_with_mask_zero(self):
        msgs = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Again"},
        ]
        out = serialize_messages(
            msgs, self.tok, add_generation_prompt=True,
            require_assistant_ending=False, doc_id="g",
        )
        self.assertEqual(out["token_ids"][-1], ASSISTANT_ID)
        self.assertEqual(out["mask"][-1], 0)
        self.assertEqual(out["generation_marker_pos"], len(out["token_ids"]) - 1)
        self.assertFalse(out["ends_with_assistant"])


class SftPackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = _load_tokenizer()

    def test_valid_dialogs_pack_into_complete_windows(self):
        recs = [
            _rec("a", "Hi", "Hello"),
            _rec("b", "Question one", "Answer one"),
            _rec("c", "Q2", "A2"),
        ]
        out = pack_records(recs, self.tok, seq_len=64)
        self.assertEqual(out["rejected"], [])
        led = out["ledger"]
        self.assertEqual(led["docs_total"], 3)
        self.assertEqual(led["units_total"], 3)
        self.assertEqual(led["full_dialog_units"], 3)
        self.assertEqual(led["assistant_target_tokens"], led["label_tokens_total"])
        self.assertEqual(led["label_tokens_with_role_marker"], led["label_tokens_total"])
        self.assertEqual(led["eos_target_tokens"], 3)
        for w in out["windows"]:
            self.assertEqual(len(w.token_ids), 64)
            self.assertEqual(len(w.mask), 64)
            self.assertEqual(w.mask.count(0), len(w.mask) - sum(w.mask))
            for u in w.units:
                self.assertTrue(u["complete"])
                self.assertLessEqual(0, u["start"])
                self.assertLessEqual(u["end"], len(w.token_ids))
                self.assertLessEqual(u["start"], u["end"])
            # Explicit padding is EOS token with mask 0.
            if w.pad_tokens:
                self.assertTrue(all(m == 0 for m in w.mask[-w.pad_tokens:]))
        # Deterministic.
        out2 = pack_records(recs, self.tok, seq_len=64)
        self.assertEqual(
            [(w.token_ids, w.mask, w.units) for w in out["windows"]],
            [(w.token_ids, w.mask, w.units) for w in out2["windows"]],
        )

    def test_unknown_role_is_rejected_not_silently_templated(self):
        bad = {
            "doc_id": "bad-role",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ],
        }
        out = pack_records([bad, _rec("ok", "u", "a")], self.tok, seq_len=64)
        self.assertEqual(len(out["rejected"]), 1)
        self.assertEqual(out["rejected"][0]["doc_id"], "bad-role")
        self.assertEqual(out["rejected"][0]["reason"], "ROLE_NOT_ALLOWED")
        self.assertEqual(out["ledger"]["units_total"], 1)

    def test_long_dialog_rejected_not_split_or_truncated(self):
        # Create a dialog that surely exceeds a tiny seq_len.
        long_answer = "x" * 400
        multi = _rec(
            "long", "first question", long_answer,
            extra=[
                {"role": "user", "content": "second question"},
                {"role": "assistant", "content": "second answer"},
            ],
        )
        seq_len = 32
        built = build_units([multi], self.tok, seq_len=seq_len)
        self.assertEqual(built["units"], [])
        self.assertEqual(len(built["rejected"]), 1)
        self.assertEqual(built["rejected"][0]["reason"], "DIALOG_EXCEEDS_SEQ_LEN")
        self.assertEqual(built["ledger"]["rejected_docs"], 1)
        self.assertEqual(built["ledger"]["turn_pair_units"], 0)
        packed = pack_units([], seq_len)
        self.assertEqual(packed["windows"], [])

    def test_multi_turn_dialog_stays_single_unit_when_fits(self):
        rec = _rec(
            "multi", "q1", "a1",
            extra=[
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2"},
            ],
        )
        built = build_units([rec], self.tok, seq_len=128)
        self.assertEqual(len(built["units"]), 1)
        unit = built["units"][0]
        self.assertEqual(unit.kind, "full_dialog")
        self.assertEqual(unit.n_messages, 4)
        self.assertEqual(unit.segments[0]["role"], "user")
        self.assertEqual(unit.segments[-1]["role"], "assistant")
        self.assertEqual(unit.token_ids[-1], EOS_ID)

    def test_pack_units_rejects_oversized_unit(self):
        built = build_units(
            [_rec("a", "Hi there", "Hello, this is a longer answer for the token length test.")],
            self.tok, seq_len=128,
        )
        self.assertEqual(len(built["units"]), 1)
        self.assertGreater(len(built["units"][0].token_ids), 8)
        with self.assertRaises(ValueError):
            pack_units(built["units"], seq_len=8)


class GenerationContractTests(unittest.TestCase):
    def test_eos_record_canonicalization(self):
        rec = validate_generation_record(_gen([5, 6, 0]))
        self.assertTrue(rec["ended_with_eos"])
        self.assertEqual(rec["completion_tokens"], 2)
        self.assertEqual(rec["decoding_steps"], 3)
        self.assertFalse(rec["empty_generation"])
        self.assertFalse(rec["truncated"])

    def test_eos_first_is_empty_not_error(self):
        rec = validate_generation_record(_gen([0]))
        self.assertTrue(rec["ended_with_eos"])
        self.assertEqual(rec["completion_tokens"], 0)
        self.assertEqual(rec["decoding_steps"], 1)
        self.assertTrue(rec["empty_generation"])
        self.assertEqual(rec["empty_reason"], "eos_first")

    def test_invalid_eos_records_rejected(self):
        cases = [
            (_gen([5, 6], stop="eos", ended=True, completion=2), "EOS_STOP_WITHOUT_EOS_TOKEN"),
            (_gen([0, 5], stop="eos", ended=True, completion=1), "EOS_MUST_BE_LAST_ONCE"),
            (_gen([5, 0], stop="max_new_tokens", ended=False, completion=1), "EOS_TOKEN_WITH_NON_EOS_STOP"),
            (_gen([5, 6], stop="max_new_tokens", ended=True), "ENDED_FLAG_WITHOUT_EOS_STOP"),
            (_gen([5, 6, 0], completion=3), "COMPLETION_TOKENS_MISMATCH"),
            (_gen([5, 6, 0], steps=2), "DECODING_STEPS_MISMATCH"),
            (_gen([], stop="eos", ended=True, completion=0, steps=0), "EOS_STOP_WITHOUT_EOS_TOKEN"),
            (_gen([5], stop="bogus", ended=False, completion=1), "INVALID_STOP_REASON"),
        ]
        for rec, code in cases:
            with self.assertRaises(GenerationContractError) as ctx:
                validate_generation_record(rec)
            self.assertEqual(ctx.exception.code, code)

    def test_operational_failure_empty_allowed_but_never_eos(self):
        rec = validate_generation_record(
            _gen([], stop="timeout", ended=False, completion=0, steps=0)
        )
        self.assertTrue(rec["empty_generation"])
        self.assertEqual(rec["empty_reason"], "timeout_before_token")
        self.assertTrue(rec["operational_failure"])
        self.assertFalse(rec["ended_with_eos"])

    def test_summary_and_no_thresholds(self):
        recs = [
            _gen([5, 6, 0], manual_premature_eos=True),
            _gen([5, 6], stop="max_new_tokens"),
            _gen([0], manual_premature_eos=False),
            _gen([], stop="timeout", ended=False, completion=0, steps=0),
        ]
        s = summarize_generation(recs)
        ov = s["overall"]
        self.assertEqual(ov["n"], 4)
        self.assertEqual(ov["eos"], 2)
        self.assertEqual(ov["max_new_tokens"], 1)
        self.assertEqual(ov["timeout"], 1)
        self.assertEqual(ov["empty"], 2)
        self.assertAlmostEqual(ov["eos_rate"], 0.5)
        self.assertEqual(ov["premature_eos_rate_of_eos"], 0.5)
        self.assertIsNotNone(ov["eos_rate_ci95"])
        self.assertIn("NOT defined here", ov["note"])
        flags = quality_flags(_gen([5, 6, 0]))
        self.assertIsNone(flags["repetition_gate"])
        self.assertIsNone(flags["degenerate_gate"])
        rep = repetition_metrics([1, 1, 1, 1, 0])
        self.assertEqual(rep["n_tokens_excl_eos"], 4)
        self.assertEqual(rep["max_same_token_run"], 4)


class EvalContractTests(unittest.TestCase):
    def _ok_runner(self, status="pass", ctype=None):
        def run(check, response):
            return {"type": ctype or check.get("type"), "status": status}
        return run

    def test_generation_failure_never_pass(self):
        task = {"mode": "auto", "checks": [{"type": "json_valid"}]}
        timeout = _gen([], stop="timeout", ended=False, completion=0, steps=0)
        res = evaluate_auto_layer(task, "", timeout, self._ok_runner())
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["gate_reason"], "timeout")
        bad = {"generated_token_ids": [5], "stop_reason": "eos",
               "ended_with_eos": True, "completion_tokens": 1, "decoding_steps": 1}
        res = evaluate_auto_layer(task, "x", bad, self._ok_runner())
        self.assertEqual(res["status"], "error")
        self.assertTrue(res["gate_reason"].startswith("generation_contract_error:"))

    def test_empty_and_disabled_and_trivial_cannot_pass(self):
        ok = _gen([5, 0])
        task = {"mode": "auto", "checks": [{"type": "code_tests"}]}
        res = evaluate_auto_layer(
            task, "code", ok, lambda c, r: {"type": c["type"], "status": "disabled"}
        )
        self.assertEqual(res["status"], "insufficient_checks")
        self.assertEqual(res["disabled"], 1)
        task = {"mode": "auto", "checks": [{"type": "contains_word"}]}
        res = evaluate_auto_layer(task, "hello", ok, self._ok_runner("pass"))
        self.assertEqual(res["status"], "insufficient_checks")
        self.assertEqual(res["gate_reason"], "trivial_only_checks")
        task = {"mode": "auto", "checks": []}
        res = evaluate_auto_layer(task, "hello", ok, self._ok_runner("pass"))
        self.assertEqual(res["status"], "insufficient_checks")
        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [{"type": "json_valid"}]},
            "   ", _gen([5], stop="max_new_tokens"), self._ok_runner("pass")
        )
        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["gate_reason"], "empty_response")

    def test_robust_checks_pass_and_runner_error(self):
        ok = _gen([5, 0])
        task = {"mode": "auto", "checks": [{"type": "json_valid"}]}
        res = evaluate_auto_layer(task, "{}", ok, self._ok_runner("pass"))
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["passed"], 1)
        res = evaluate_auto_layer(task, "{}", ok, self._ok_runner("fail"))
        self.assertEqual(res["status"], "fail")
        def boom(check, response):
            raise RuntimeError("boom")
        res = evaluate_auto_layer(task, "{}", ok, boom)
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["gate_reason"], "check_error")

    def test_manual_and_hybrid_verdicts(self):
        ok = _gen([5, 0])
        manual = {"mode": "manual", "checks": []}
        res = evaluate_auto_layer(manual, "answer", ok, self._ok_runner("pass"))
        self.assertEqual(res["status"], "not_applicable_manual_only")
        self.assertEqual(combine_verdict(manual, res)["final"], "pending_manual")
        self.assertEqual(combine_verdict(manual, res, "pass")["final"], "pass")
        self.assertEqual(combine_verdict(manual, res, "fail")["final"], "fail")
        hybrid = {"mode": "hybrid", "checks": [{"type": "json_valid"}]}
        auto = evaluate_auto_layer(hybrid, "{}", ok, self._ok_runner("pass"))
        self.assertEqual(combine_verdict(hybrid, auto)["final"], "pending_manual")
        self.assertEqual(combine_verdict(hybrid, auto, "pass")["final"], "pass")
        self.assertEqual(combine_verdict(hybrid, auto, "fail")["final"], "fail")
        auto_fail = evaluate_auto_layer(hybrid, "{}", ok, self._ok_runner("fail"))
        self.assertEqual(combine_verdict(hybrid, auto_fail, "pass")["final"], "fail")

    def test_summary_counts_only(self):
        task = {"mode": "auto", "dimension": "programming", "lang": "en"}
        res = summarize_auto_results([
            {"task": task, "auto_result": {"status": "pass", "applicable": 1, "passed": 1}},
            {"task": task, "auto_result": {"status": "fail", "applicable": 1, "failed": 1}},
        ])
        ov = res["overall"]
        self.assertEqual(ov["tasks"], 2)
        self.assertEqual(ov["pass"], 1)
        self.assertEqual(ov["fail"], 1)
        self.assertAlmostEqual(ov["pass_rate"], 0.5)
        self.assertIn("PENDING_OWNER_APPROVAL", res["note"])


if __name__ == "__main__":
    unittest.main()
