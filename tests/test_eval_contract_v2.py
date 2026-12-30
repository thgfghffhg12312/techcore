# -*- coding: utf-8 -*-
"""Tests for v3.eval_contract_v2 anti-false-PASS fixes (TH-03).

New versioned test module; the legacy tests/test_v3_preparation.py and the
v3/eval_contract.py prototype stay unchanged for SHA-256 history.
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v3.eval_contract_v2 import (  # noqa: E402
    DISABLED_TYPES,
    TRIVIAL_ONLY_TYPES,
    combine_verdict,
    evaluate_auto_layer,
)


def _gen(ids, stop=None, ended=None, completion=None, steps=None):
    if stop is None:
        stop = "eos" if ids and ids[-1] == 0 else "max_new_tokens"
    if ended is None:
        ended = stop == "eos"
    if completion is None:
        completion = sum(1 for t in ids if t != 0)
    if steps is None:
        steps = len(ids)
    return {
        "generated_token_ids": list(ids),
        "stop_reason": stop,
        "ended_with_eos": ended,
        "completion_tokens": completion,
        "decoding_steps": steps,
    }


OK = _gen([5, 0])
TIMEOUT = _gen([], stop="timeout", ended=False, completion=0, steps=0)
EMPTY_EOS = _gen([0])


class DisabledTypesTests(unittest.TestCase):
    def test_code_tests_is_disabled_without_calling_runner(self):
        called = []

        def runner(check, response):
            called.append(check)
            return {"type": check["type"], "status": "pass"}

        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [{"type": "code_tests"}]},
            "print(1)", OK, runner,
        )
        self.assertEqual(called, [])
        self.assertEqual(res["status"], "insufficient_checks")
        self.assertEqual(res["disabled"], 1)
        self.assertEqual(res["applicable"], 0)
        self.assertEqual(res["gate_reason"], "no_applicable_checks")
        self.assertEqual(res["check_results"][0]["status"], "disabled")

    def test_code_tests_mixed_with_robust_check_not_counted_as_pass(self):
        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [
                {"type": "code_tests"}, {"type": "json_valid"}]},
            "{}", OK, lambda c, r: {"type": c["type"], "status": "pass"},
        )
        self.assertEqual(res["disabled"], 1)
        self.assertEqual(res["applicable"], 1)
        self.assertEqual(res["status"], "pass")


class TrivialOnlyTypesTests(unittest.TestCase):
    def test_keyword_alias_types_cannot_be_sole_pass_basis(self):
        for ctype in ("word_groups_all", "sql_keywords_all", "keyword_match",
                      "keywords", "keywords_any", "keywords_all",
                      "non_empty", "contains_word", "word_groups",
                      "substring", "regex", "each_line_regex", "line_regex",
                      "forbidden_regex", "line_count", "sentence_count",
                      "word_count_range", "word_count_max", "language_ratio"):
            self.assertIn(ctype, TRIVIAL_ONLY_TYPES)
            res = evaluate_auto_layer(
                {"mode": "auto", "checks": [{"type": ctype}]},
                "hello", OK, lambda c, r: {"type": c["type"], "status": "pass"},
            )
            self.assertEqual(res["status"], "insufficient_checks", ctype)
            self.assertEqual(res["gate_reason"], "trivial_only_checks", ctype)

    def test_declared_type_used_for_gating_even_if_runner_relabels(self):
        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [{"type": "word_groups_all"}]},
            "hello", OK,
            lambda c, r: {"type": "json_valid", "status": "pass"},
        )
        self.assertEqual(res["status"], "insufficient_checks")
        self.assertEqual(res["gate_reason"], "trivial_only_checks")
        self.assertEqual(res["check_results"][0]["type"], "word_groups_all")
        self.assertEqual(res["check_results"][0]["runner_type"], "json_valid")

    def test_keyword_plus_robust_check_can_pass(self):
        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [
                {"type": "sql_keywords_all"}, {"type": "json_valid"}]},
            "{}", OK, lambda c, r: {"type": c["type"], "status": "pass"},
        )
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["applicable"], 2)
        self.assertEqual(res["passed"], 2)


class GenerationFailureNeverPassTests(unittest.TestCase):
    def test_manual_timeout_never_pass(self):
        task = {"mode": "manual", "checks": []}
        auto = evaluate_auto_layer(task, "answer", TIMEOUT,
                                   lambda c, r: {"status": "pass"})
        self.assertEqual(auto["status"], "error")
        self.assertEqual(combine_verdict(task, auto, "pass")["final"], "error")

    def test_manual_empty_eos_first_never_pass(self):
        task = {"mode": "manual", "checks": []}
        auto = evaluate_auto_layer(task, "", EMPTY_EOS,
                                   lambda c, r: {"status": "pass"})
        self.assertEqual(auto["status"], "fail")
        self.assertEqual(auto["gate_reason"], "empty_response")
        self.assertEqual(combine_verdict(task, auto, "pass")["final"], "fail")
        # Non-empty gen ids but empty decoded response is also a failure.
        auto2 = evaluate_auto_layer(task, "   ", OK,
                                    lambda c, r: {"status": "pass"})
        self.assertEqual(auto2["status"], "fail")
        self.assertEqual(combine_verdict(task, auto2, "pass")["final"], "fail")

    def test_manual_valid_generation_requires_manual_status(self):
        task = {"mode": "manual", "checks": []}
        auto = evaluate_auto_layer(task, "answer", OK,
                                   lambda c, r: {"status": "pass"})
        self.assertEqual(auto["status"], "not_applicable_manual_only")
        self.assertEqual(combine_verdict(task, auto)["final"], "pending_manual")
        self.assertEqual(combine_verdict(task, auto, "pass")["final"], "pass")
        self.assertEqual(combine_verdict(task, auto, "fail")["final"], "fail")

    def test_hybrid_timeout_never_pass(self):
        task = {"mode": "hybrid", "checks": [{"type": "json_valid"}]}
        auto = evaluate_auto_layer(task, "", TIMEOUT,
                                   lambda c, r: {"status": "pass"})
        self.assertEqual(auto["status"], "error")
        self.assertNotEqual(combine_verdict(task, auto, "pass")["final"], "pass")

    def test_generation_contract_error_never_pass_manual(self):
        task = {"mode": "manual", "checks": []}
        bad = {"generated_token_ids": [5], "stop_reason": "eos",
               "ended_with_eos": True, "completion_tokens": 1,
               "decoding_steps": 1}
        auto = evaluate_auto_layer(task, "x", bad, lambda c, r: {"status": "pass"})
        self.assertEqual(auto["status"], "error")
        self.assertNotEqual(combine_verdict(task, auto, "pass")["final"], "pass")


class SummaryTests(unittest.TestCase):
    def test_summary_counts_only(self):
        task = {"mode": "auto", "dimension": "programming", "lang": "en"}
        res = evaluate_auto_layer(
            {"mode": "auto", "checks": [{"type": "json_valid"}]},
            "{}", OK, lambda c, r: {"type": c["type"], "status": "pass"},
        )
        s = __import__("v3.eval_contract_v2", fromlist=["summarize_auto_results"]).summarize_auto_results([
            {"task": task, "auto_result": res},
        ])
        self.assertEqual(s["overall"]["tasks"], 1)
        self.assertEqual(s["overall"]["pass"], 1)
        self.assertIn("PENDING_OWNER_APPROVAL", s["note"])


if __name__ == "__main__":
    unittest.main()
