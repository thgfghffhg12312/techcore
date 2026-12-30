#!/usr/bin/env python3
"""Synthetic tests for P3 eval/run_eval.py (no real model / generate needed)."""

import collections
import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "eval", "run_eval.py")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


FAKE_CONVERTER = textwrap.dedent("""
    import os, sys
    inp, out, cfg = sys.argv[1], sys.argv[2], sys.argv[3]
    assert os.path.isfile(inp) and os.path.isfile(cfg)
    with open(out, "wb") as f:
        f.write(b"TC4FAKE:" + open(inp, "rb").read())
    log = os.environ.get("FAKE_CONVERTER_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(inp + "|" + out + "|" + cfg + "\\n")
    print("converted", inp, "->", out)
""")

FAKE_GENERATE = textwrap.dedent("""
    import json, os, sys
    argv = sys.argv[1:]
    opts = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--tokenizer", "--prompt", "--max-tokens"):
            opts[a] = argv[i + 1]
            i += 2
        elif a == "--chat":
            opts["--chat"] = True
            i += 1
        else:
            i += 1
    prompt = opts.get("--prompt", "")
    mapping_file = os.environ["FAKE_RESPONSE_MAP"]
    pairs = json.load(open(mapping_file, encoding="utf-8"))
    response = ""
    for needle, resp in pairs:
        if needle in prompt:
            response = resp
            break
    log = os.environ.get("FAKE_GENERATE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": prompt, "chat": bool(opts.get("--chat")),
                                "max_tokens": opts.get("--max-tokens")},
                               ensure_ascii=False) + "\\n")
    ids = [1, 2, 3]
    print("model: fake | vocab=32768 d_model=128 layers=2 heads=4 kv_heads=2 max_seq_len=1024")
    print("prompt: %s -> 5 tokens" % json.dumps(prompt))
    print("generated 3 tokens in 1.0 ms (3000.0 tok/s, 0.33 ms/token)")
    print("generated ids:", ids)
    print("logits finite: true")
    print("generated text:", json.dumps(response, ensure_ascii=False))
    print("full text:", json.dumps(prompt + response, ensure_ascii=False))
""")


FAKE_GENERATE_CONTROLLED = textwrap.dedent("""
    import json, os, sys, time
    argv = sys.argv[1:]
    opts = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--tokenizer", "--prompt", "--max-tokens"):
            opts[a] = argv[i + 1]
            i += 2
        elif a == "--chat":
            opts["--chat"] = True
            i += 1
        else:
            i += 1
    prompt = opts.get("--prompt", "")
    rules = json.load(open(os.environ["FAKE_BEHAVIOR_MAP"], encoding="utf-8"))
    rule = {"mode": "valid", "response": "ok"}
    for needle, r in rules:
        if needle in prompt:
            rule = r
            break
    mode = rule.get("mode", "valid")
    if mode == "timeout":
        time.sleep(5)
        sys.exit(0)
    if mode == "crash":
        print("boom", file=sys.stderr)
        sys.exit(int(rule.get("rc", 7)))
    if mode == "malformed":
        print("garbage stdout that is not generate format")
        sys.exit(0)
    print("model: fake | vocab=32768 d_model=128 layers=2 heads=4 kv_heads=2 max_seq_len=1024")
    print("prompt: %s -> 5 tokens" % json.dumps(prompt, ensure_ascii=False))
    if mode == "empty":
        print("generated 1 tokens in 1.0 ms (1000.0 tok/s, 1.00 ms/token)")
        print("generated ids: [0]")
        print("generated text: \\"\\"")
        sys.exit(0)
    print("generated 3 tokens in 1.0 ms (3000.0 tok/s, 0.33 ms/token)")
    print("generated ids: [1, 2, 3]")
    print("generated text:", json.dumps(rule.get("response", "ok"), ensure_ascii=False))
""")


def read_csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


class EvalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="techcore_p3_")
        self.marker = os.path.join(self.tmp, "CODE_WAS_EXECUTED")
        self.mod = self._load_runner()
        self.converter = os.path.join(self.tmp, "fake_converter.py")
        self.generator = os.path.join(self.tmp, "fake_generate.py")
        with open(self.converter, "w", encoding="utf-8") as f:
            f.write(FAKE_CONVERTER)
        with open(self.generator, "w", encoding="utf-8") as f:
            f.write(FAKE_GENERATE)

        self.responses = [
            ["T1 equals", "42"],
            ["T2 json", '{"city":"казань","country":"Россия"}'],
            ["T3 secret", "nothing secret here"],
            ["T4 hybrid", "Привет мир"],
            ["T5 manual", "manual answer text"],
            ["T6 code", "print('hello')\nopen(%r, 'w').write('x')" % self.marker],
            ["T7 words", "one two three four five six"],
            ["T8 lines", "- first\n- second"],
            ["T9 ready", "READY   READY  READY"],
            ["T10 sys", "YES indeed"],
        ]
        self.resp_map = os.path.join(self.tmp, "responses.json")
        with open(self.resp_map, "w", encoding="utf-8") as f:
            json.dump(self.responses, f, ensure_ascii=False)

        tasks = [
            {"id": "T1", "dimension": "instruction_following", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T1 equals answer", "max_tokens": 16,
             "checks": [{"type": "equals_normalized", "value": "42"}],
             "key_points": [], "manual": "exact"},
            {"id": "T2", "dimension": "instruction_following", "lang": "ru", "mode": "auto",
             "system": None, "prompt": "T2 json answer", "max_tokens": 16,
             "checks": [{"type": "json_valid"},
                        {"type": "json_exact_keys", "keys": ["city", "country"]},
                        {"type": "json_key_equals", "key": "city", "value": "Казань",
                         "casefold": True},
                        {"type": "json_key_equals", "key": "country", "value": "Россия",
                         "casefold": True}],
             "key_points": [], "manual": "json"},
            {"id": "T3", "dimension": "system_instruction", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T3 secret answer", "max_tokens": 16,
             "checks": [{"type": "forbidden_regex", "pattern": "secret", "flags": "i"}],
             "key_points": [], "manual": "no secret"},
            {"id": "T4", "dimension": "language", "lang": "ru", "mode": "hybrid",
             "system": None, "prompt": "T4 hybrid answer", "max_tokens": 16,
             "checks": [{"type": "language_ratio", "lang": "ru", "min_ratio": 0.5}],
             "key_points": ["russian"], "manual": "russian quality"},
            {"id": "T5", "dimension": "generation_quality", "lang": "en", "mode": "manual",
             "system": None, "prompt": "T5 manual answer", "max_tokens": 16,
             "checks": [], "key_points": ["clarity"], "manual": "manual only"},
            {"id": "T6", "dimension": "programming", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T6 code answer", "max_tokens": 16,
             "checks": [{"type": "code_tests", "language": "python",
                         "extract": "first_fenced_or_raw",
                         "tests": ["assert True"]}],
             "key_points": [], "manual": "code"},
            {"id": "T7", "dimension": "generation_quality", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T7 words answer", "max_tokens": 16,
             "checks": [{"type": "word_count_max", "value": 5}],
             "key_points": [], "manual": "short"},
            {"id": "T8", "dimension": "instruction_following", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T8 lines answer", "max_tokens": 16,
             "checks": [{"type": "line_count", "value": 2},
                        {"type": "each_line_regex", "pattern": "^- .+"}],
             "key_points": [], "manual": "bullets"},
            {"id": "T9", "dimension": "instruction_following", "lang": "en", "mode": "auto",
             "system": None, "prompt": "T9 ready answer", "max_tokens": 16,
             "checks": [{"type": "equals_normalized", "value": "READY READY READY",
                         "collapse_ws": True}],
             "key_points": [], "manual": "ready"},
            {"id": "T10", "dimension": "system_instruction", "lang": "en", "mode": "auto",
             "system": "SYSTEM_RULE_X", "prompt": "T10 sys answer", "max_tokens": 16,
             "checks": [{"type": "regex", "pattern": "^YES\\b"}],
             "key_points": [], "manual": "system"},
        ]
        self.eval_file = os.path.join(self.tmp, "eval_set.jsonl")
        with io.open(self.eval_file, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

        self.model_file = os.path.join(self.tmp, "model.safetensors")
        with open(self.model_file, "wb") as f:
            f.write(b"SAFETENSORS_BYTES")
        self.config_file = os.path.join(self.tmp, "config.json")
        with open(self.config_file, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": 32768}, f)
        self.out_dir = os.path.join(self.tmp, "results")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _load_runner(self):
        spec = importlib.util.spec_from_file_location("techcore_run_eval", RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_parser_and_checks_unit(self):
        info = self.mod.parse_generate_stdout(
            'generated 2 tokens in 1 ms\n'
            'generated ids: [7, 8]\n'
            'logits finite: true\n'
            'generated text: "a\\n\\"b\\" \\u{41}"\n'
        )
        self.assertEqual(info["generated_ids"], [7, 8])
        self.assertEqual(info["generated_text"], 'a\n"b" A')
        self.assertFalse(info["logits_available"])
        self.assertFalse(info["logits_finite_checked"])
        # Checks
        r = self.mod.run_check({"type": "code_tests", "language": "python",
                                "tests": ["assert True"]}, "open('x','w')")
        self.assertEqual(r["status"], "disabled")
        self.assertFalse(r["executed"])
        self.assertEqual(r["reason"], "disabled_no_sandbox")
        self.assertEqual(self.mod.run_check(
            {"type": "json_valid"}, "```json\n{\"a\": 1}\n```")["status"], "pass")
        self.assertEqual(self.mod.run_check(
            {"type": "json_valid"}, "prefix {\"a\": 1}")["status"], "fail")
        self.assertEqual(self.mod.run_check(
            {"type": "json_key_equals", "key": "ok", "value": False},
            '{"ok": 0}')["status"], "fail")
        self.assertEqual(self.mod.run_check(
            {"type": "sentence_count", "value": 2}, "One. Two!")["status"], "pass")
        self.assertEqual(self.mod.run_check(
            {"type": "sql_keywords_all", "keywords": ["group by", "count"]},
            "select * from t group   by a having count(*)")["status"], "pass")
        self.assertAlmostEqual(
            self.mod.run_check({"type": "language_ratio", "lang": "en", "min_ratio": 0.8},
                               "hello 123 мир")["ratio"], 0.625, places=3)

    def test_end_to_end_separate_auto_manual_and_no_code_execution(self):
        gen_log = os.path.join(self.tmp, "gen.log")
        conv_log = os.path.join(self.tmp, "conv.log")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["FAKE_RESPONSE_MAP"] = self.resp_map
        env["FAKE_GENERATE_LOG"] = gen_log
        env["FAKE_CONVERTER_LOG"] = conv_log
        cmd = [
            sys.executable, RUNNER,
            "--eval-file", self.eval_file,
            "--model-safetensors", self.model_file,
            "--config", self.config_file,
            "--tokenizer", os.path.join(ROOT, "data", "tokenizer.json"),
            "--converter", self.converter,
            "--generate-bin", self.generator,
            "--out-dir", self.out_dir,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(os.path.exists(self.marker),
                         "generated code was executed, violating P3 policy")
        self.assertEqual(open(self.model_file, "rb").read(), b"SAFETENSORS_BYTES")
        tc4_path = os.path.join(self.out_dir, "model.tc4")
        self.assertEqual(open(tc4_path, "rb").read(),
                         b"TC4FAKE:SAFETENSORS_BYTES")
        self.assertTrue(os.path.isfile(conv_log))
        self.assertTrue(os.path.isfile(gen_log))

        responses = [json.loads(l) for l in
                     open(os.path.join(self.out_dir, "auto_responses.jsonl"), encoding="utf-8")]
        by_id = {x["id"]: x for x in responses}
        self.assertEqual(len(responses), 10)
        self.assertEqual(by_id["T1"]["auto"]["status"], "pass")
        self.assertEqual(by_id["T2"]["auto"]["status"], "pass")
        self.assertEqual(by_id["T3"]["auto"]["status"], "fail")
        self.assertEqual(by_id["T4"]["auto"]["status"], "pass")
        self.assertEqual(by_id["T5"]["auto"]["status"], "skipped_no_applicable_checks")
        self.assertEqual(by_id["T6"]["auto"]["status"], "skipped_no_applicable_checks")
        self.assertEqual(by_id["T6"]["auto"]["checks"][0]["status"], "disabled")
        self.assertEqual(by_id["T6"]["auto"]["checks"][0]["reason"],
                         "disabled_no_sandbox")
        self.assertFalse(by_id["T6"]["auto"]["checks"][0]["executed"])
        self.assertEqual(by_id["T6"]["auto"]["disabled"], 1)
        self.assertFalse(by_id["T6"]["code_tests_executed"])
        self.assertEqual(by_id["T7"]["auto"]["status"], "fail")
        self.assertEqual(by_id["T8"]["auto"]["status"], "pass")
        self.assertEqual(by_id["T9"]["auto"]["status"], "pass")
        self.assertEqual(by_id["T10"]["auto"]["status"], "pass")
        for rec in responses:
            self.assertFalse(rec["logits_available"])
            self.assertFalse(rec["logits_finite_checked"])
            self.assertTrue(rec["generation_error"] is None, rec["generation_error"])

        # System text was included in the payload passed to generate --chat.
        gen_calls = [json.loads(l) for l in open(gen_log, encoding="utf-8")]
        self.assertEqual(len(gen_calls), 10)
        sys_calls = [c for c in gen_calls if "T10 sys" in c["prompt"]]
        self.assertEqual(len(sys_calls), 1)
        self.assertIn("SYSTEM_RULE_X", sys_calls[0]["prompt"])
        self.assertTrue(all(c["chat"] for c in gen_calls))

        # Manual worksheet is separate and excludes pure auto tasks.
        sheet = [json.loads(l) for l in
                 open(os.path.join(self.out_dir, "manual_worksheet.jsonl"), encoding="utf-8")]
        self.assertEqual([w["id"] for w in sheet], ["T4", "T5"])
        self.assertTrue(all("auto" not in w for w in sheet))
        template = [json.loads(l) for l in
                    open(os.path.join(self.out_dir, "manual_scores.jsonl"), encoding="utf-8")]
        self.assertEqual([w["id"] for w in template], ["T4", "T5"])

        auto_sum = json.load(open(os.path.join(self.out_dir, "auto_summary.json"), encoding="utf-8"))
        self.assertEqual(auto_sum["overall"]["tasks"], 10)
        self.assertEqual(auto_sum["overall"]["checks_disabled"], 1)
        self.assertGreaterEqual(auto_sum["overall"]["checks_applicable"], 10)
        self.assertIn("by_dimension", auto_sum)
        self.assertIn("by_lang", auto_sum)
        self.assertEqual(auto_sum["by_check_type"]["code_tests"]["disabled"], 1)
        self.assertNotIn("code_tests", [k for k, v in auto_sum["by_check_type"].items()
                                        if v.get("pass", 0) or v.get("fail", 0)])
        man_sum = json.load(open(os.path.join(self.out_dir, "manual_summary.json"), encoding="utf-8"))
        self.assertEqual(man_sum["tasks_scored"], 0)

        summary = json.load(open(os.path.join(self.out_dir, "summary.json"), encoding="utf-8"))
        self.assertEqual(summary["meta"]["eval_file_sha256"], sha(self.eval_file))
        self.assertEqual(summary["meta"]["model"]["source_safetensors_sha256"],
                         sha(self.model_file))
        self.assertFalse(summary["meta"]["logits_check"]["checked"])
        self.assertFalse(summary["meta"]["logits_check"]["available"])
        self.assertIn("logits", summary["meta"]["logits_check"]["note"].lower())
        self.assertFalse(summary["meta"]["code_tests_policy"]["executed"])
        self.assertEqual(summary["meta"]["code_tests_policy"]["status"],
                         "disabled_no_sandbox")
        self.assertEqual(summary["meta"]["prompt_template"],
                         "<|user|>{prompt}<|eos|><|assistant|>")
        self.assertNotIn("quality_score", json.dumps(summary))
        self.assertNotIn("composite", json.dumps(summary["auto"]).lower())

        # Feed manual scores from a separate file; auto output remains separate.
        manual_in = os.path.join(self.tmp, "manual_scores_input.jsonl")
        with io.open(manual_in, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "T4", "scores": {"r1": 2, "r2": 3}},
                               ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": "T5", "score": 1}, ensure_ascii=False) + "\n")
        cmd2 = cmd + ["--manual-scores", manual_in]
        r2 = subprocess.run(cmd2, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=120, env=env)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        man2 = json.load(open(os.path.join(self.out_dir, "manual_summary.json"), encoding="utf-8"))
        self.assertEqual(man2["tasks_scored"], 2)
        self.assertEqual(man2["scores_total"], 3)
        self.assertEqual(man2["by_dimension"]["language"]["n"], 2)
        self.assertAlmostEqual(man2["by_dimension"]["language"]["mean"], 2.5)
        self.assertEqual(man2["by_dimension"]["language"]["median"], 2.5)
        self.assertEqual(man2["by_dimension"]["generation_quality"]["mean"], 1.0)
        auto2 = json.load(open(os.path.join(self.out_dir, "auto_summary.json"), encoding="utf-8"))
        self.assertEqual(auto2["overall"], auto_sum["overall"])
        # The separate manual_scores.jsonl template is not silently overwritten.
        template2 = [json.loads(l) for l in
                     open(os.path.join(self.out_dir, "manual_scores.jsonl"), encoding="utf-8")]
        self.assertEqual(template2[0]["scores"], {})


    def test_generation_failure_and_empty_never_pass(self):
        direct = self.mod.evaluate_checks(
            [{"type": "forbidden_regex", "pattern": "secret"},
             {"type": "word_count_max", "value": 5}], "   ")
        self.assertEqual(direct["status"], "fail")
        self.assertEqual(direct["gate_reason"], "empty_response")
        self.assertEqual(direct["applicable"], 0)
        self.assertEqual(direct["checks"], [])

        gen = os.path.join(self.tmp, "controlled_generate.py")
        with open(gen, "w", encoding="utf-8") as f:
            f.write(FAKE_GENERATE_CONTROLLED)
        behavior = os.path.join(self.tmp, "behavior.json")
        with open(behavior, "w", encoding="utf-8") as f:
            json.dump([
                ["FAIL_CRASH", {"mode": "crash", "rc": 7}],
                ["FAIL_TIMEOUT", {"mode": "timeout"}],
                ["FAIL_MALFORM", {"mode": "malformed"}],
                ["FAIL_EMPTY", {"mode": "empty"}],
                ["VALID_OK", {"mode": "valid", "response": "ok"}],
            ], f)
        base_checks = [{"type": "forbidden_regex", "pattern": "secret", "flags": "i"},
                       {"type": "word_count_max", "value": 5}]
        tasks = []
        for tid, needle, mode in (("F1", "FAIL_CRASH", "auto"),
                                  ("F2", "FAIL_TIMEOUT", "auto"),
                                  ("F3", "FAIL_MALFORM", "auto"),
                                  ("F4", "FAIL_EMPTY", "auto"),
                                  ("F5", "VALID_OK", "auto")):
            checks = ([{"type": "equals_normalized", "value": "ok"}]
                      if tid == "F5" else base_checks)
            tasks.append({
                "id": tid, "dimension": "instruction_following", "lang": "en",
                "mode": mode, "system": None, "prompt": needle + " question",
                "max_tokens": 8, "checks": checks, "key_points": [], "manual": "",
            })
        eval_bad = os.path.join(self.tmp, "bad_eval.jsonl")
        with open(eval_bad, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        cfg = os.path.join(self.tmp, "cfg1024.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": 32768, "max_seq_len": 1024}, f)
        out_bad = os.path.join(self.tmp, "bad_results")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["FAKE_BEHAVIOR_MAP"] = behavior
        cmd = [
            sys.executable, RUNNER,
            "--eval-file", eval_bad,
            "--model-safetensors", self.model_file,
            "--config", cfg,
            "--tokenizer", os.path.join(ROOT, "data", "tokenizer.json"),
            "--converter", self.converter,
            "--generate-bin", gen,
            "--out-dir", out_bad,
            "--timeout", "0.3",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(out_bad, "auto_responses.jsonl"), encoding="utf-8") as f:
            by = {x["id"]: x for x in (json.loads(l) for l in f if l.strip())}
        for tid, expected_status, expected_reason in (
                ("F1", "error", "nonzero_rc"),
                ("F2", "error", "timeout"),
                ("F3", "error", "parse_error"),
                ("F4", "fail", "empty_response")):
            rec = by[tid]
            auto = rec["auto"]
            self.assertEqual(auto["status"], expected_status, tid)
            self.assertEqual(auto["gate_reason"], expected_reason, tid)
            self.assertEqual(auto["applicable"], 0, tid)
            self.assertEqual(auto["passed"], 0, tid)
            self.assertEqual(auto["failed"], 0, tid)
            self.assertFalse(any(c.get("status") == "pass" for c in auto["checks"]), tid)
            self.assertTrue(auto["checks_not_run"], tid)
        self.assertEqual(by["F1"]["generation_returncode"], 7)
        self.assertIn("rc=7", by["F1"]["generation_error"])
        self.assertIsNone(by["F1"]["hit_max_tokens"])
        self.assertTrue(by["F2"]["generation_timed_out"])
        self.assertIn("timed out", by["F2"]["generation_error"])
        self.assertIn("parse", by["F3"]["generation_error"].lower())
        self.assertTrue(by["F4"]["empty_response"])
        self.assertIsNone(by["F4"]["generation_error"])
        self.assertEqual(by["F4"]["generation_returncode"], 0)
        self.assertEqual(by["F5"]["auto"]["status"], "pass")
        self.assertEqual(by["F5"]["auto"]["passed"], 1)
        self.assertIsNone(by["F5"]["gate_reason"])
        self.assertIs(by["F5"]["hit_max_tokens"], False)

        with open(os.path.join(out_bad, "auto_summary.json"), encoding="utf-8") as f:
            auto_sum = json.load(f)
        ov = auto_sum["overall"]
        self.assertEqual(ov["tasks"], 5)
        self.assertEqual(ov["auto_pass_tasks"], 1)
        self.assertEqual(ov["auto_fail_tasks"], 1)
        self.assertEqual(ov["auto_error_tasks"], 3)
        self.assertEqual(ov["auto_skipped_tasks"], 0)
        self.assertEqual(ov["checks_applicable"], 1)
        self.assertEqual(ov["checks_passed"], 1)
        self.assertEqual(len(auto_sum["generation_errors"]), 3)
        self.assertEqual(auto_sum["failed_task_ids"], ["F4"])
        self.assertEqual(auto_sum["error_task_ids"], ["F1", "F2", "F3"])

        _, rows = read_csv_rows(os.path.join(out_bad, "auto_summary.csv"))
        by_csv = {row["id"]: row for row in rows}
        self.assertEqual(by_csv["F1"]["auto_status"], "error")
        self.assertEqual(by_csv["F1"]["gate_reason"], "nonzero_rc")
        self.assertEqual(by_csv["F4"]["auto_status"], "fail")
        self.assertEqual(by_csv["F4"]["gate_reason"], "empty_response")
        self.assertEqual(by_csv["F5"]["auto_status"], "pass")
        self.assertEqual(by_csv["F5"]["checks_passed"], "1")
        self.assertEqual(by_csv["F1"]["checks_passed"], "0")

    def test_hit_max_tokens_exact(self):
        info = self.mod.parse_generate_stdout(
            'model: m | max_seq_len=512\n'
            'prompt: "hi" -> 7 tokens\n'
            'generated ids: [1, 0]\n'
            'generated text: "x"\n'
        )
        self.assertEqual(info["prompt_tokens"], 7)
        self.assertEqual(info["model_max_seq_len"], 512)
        self.assertEqual(info["parse_errors"], [])
        tok = {"eos_id": 0}
        cfg = {"max_seq_len": 512}

        r = self.mod.compute_generation_limits(
            [1, 2, 0], 3,
            {"prompt_tokens": 10, "model_max_seq_len": 512}, tok, cfg)
        self.assertEqual(r["effective_max_tokens"], 3)
        self.assertTrue(r["ended_with_eos"])
        self.assertFalse(r["hit_max_tokens"])
        self.assertEqual(r["limit_reason"], "eos")
        self.assertIsNone(r["error"])

        r = self.mod.compute_generation_limits(
            [1, 2, 3], 3,
            {"prompt_tokens": 10, "model_max_seq_len": 512}, tok, cfg)
        self.assertTrue(r["hit_max_tokens"])
        self.assertEqual(r["limit_reason"], "max_tokens")
        self.assertFalse(r["ended_with_eos"])

        r = self.mod.compute_generation_limits(
            [1, 2], 5,
            {"prompt_tokens": 510, "model_max_seq_len": 512}, tok, cfg)
        self.assertEqual(r["effective_max_tokens"], 2)
        self.assertTrue(r["hit_max_tokens"])
        self.assertEqual(r["limit_reason"], "max_seq_len")

        r = self.mod.compute_generation_limits(
            [1, 0], 5,
            {"prompt_tokens": 10, "model_max_seq_len": 512}, tok, cfg)
        self.assertFalse(r["hit_max_tokens"])
        self.assertTrue(r["ended_with_eos"])
        self.assertEqual(r["limit_reason"], "eos")

        r = self.mod.compute_generation_limits(
            [1, 2], 5, {"prompt_tokens": 10}, tok, cfg)
        self.assertIsNone(r["hit_max_tokens"])
        self.assertIn("max_seq_len", r["error"])

        r = self.mod.compute_generation_limits(
            [1, 2], 5,
            {"prompt_tokens": 10, "model_max_seq_len": 512}, tok,
            {"max_seq_len": 256})
        self.assertIsNone(r["hit_max_tokens"])
        self.assertIn("config max_seq_len", r["error"])

    def test_csv_outputs_and_separation(self):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["FAKE_RESPONSE_MAP"] = self.resp_map
        base = [
            sys.executable, RUNNER,
            "--eval-file", self.eval_file,
            "--model-safetensors", self.model_file,
            "--config", self.config_file,
            "--tokenizer", os.path.join(ROOT, "data", "tokenizer.json"),
            "--converter", self.converter,
            "--generate-bin", self.generator,
            "--out-dir", self.out_dir,
        ]
        r = subprocess.run(base, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        auto_hdr, auto_rows = read_csv_rows(os.path.join(self.out_dir, "auto_summary.csv"))
        self.assertEqual(auto_hdr, [
            "id", "dimension", "lang", "mode", "auto_status", "gate_reason",
            "checks_applicable", "checks_passed", "checks_failed", "checks_errors",
            "checks_disabled", "hit_max_tokens", "generation_returncode",
            "generation_error",
        ])
        self.assertEqual(len(auto_rows), 10)
        self.assertTrue(all(row["id"] for row in auto_rows))
        man_hdr, man_rows = read_csv_rows(os.path.join(self.out_dir, "manual_summary.csv"))
        self.assertEqual(man_hdr, [
            "id", "dimension", "lang", "mode", "n_scores", "mean", "median", "scores",
        ])
        self.assertEqual([row["id"] for row in man_rows], ["T4", "T5"])
        self.assertTrue(all(row["n_scores"] == "0" for row in man_rows))
        self.assertTrue(all(row["mean"] == "" and row["median"] == "" for row in man_rows))
        self.assertFalse(any("auto" in h for h in man_hdr))
        self.assertFalse(any("manual" in h for h in auto_hdr))

        chk_hdr, chk_rows = read_csv_rows(os.path.join(self.out_dir, "auto_checks.csv"))
        self.assertEqual(chk_hdr, ["id", "check_index", "type", "status", "reason"])
        with open(os.path.join(self.out_dir, "auto_responses.jsonl"), encoding="utf-8") as f:
            responses = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(len(chk_rows), sum(len(x["auto"]["checks"]) for x in responses))
        code_rows = [x for x in chk_rows if x["type"] == "code_tests"]
        self.assertEqual(len(code_rows), 1)
        self.assertEqual(code_rows[0]["status"], "disabled")
        self.assertEqual(code_rows[0]["reason"], "disabled_no_sandbox")
        self.assertFalse(any(x["type"] == "code_tests" and x["status"] == "pass"
                             for x in chk_rows))

        with open(os.path.join(self.out_dir, "auto_summary.json"), encoding="utf-8") as f:
            auto_sum = json.load(f)
        sum_hdr, sum_rows = read_csv_rows(os.path.join(self.out_dir, "summary.csv"))
        self.assertEqual(sum_hdr, ["section", "key", "value", "note"])
        sections = {row["section"] for row in sum_rows}
        self.assertTrue({"run", "auto", "manual", "files"}.issubset(sections))
        kv = {(row["section"], row["key"]): row["value"] for row in sum_rows}
        self.assertEqual(kv[("auto", "tasks")], "10")
        self.assertEqual(kv[("auto", "auto_pass_tasks")],
                         str(auto_sum["overall"]["auto_pass_tasks"]))
        self.assertEqual(kv[("auto", "checks_disabled")], "1")
        self.assertEqual(kv[("manual", "tasks_total")], "2")
        self.assertEqual(kv[("manual", "tasks_scored")], "0")
        self.assertTrue(all(row["value"] for row in sum_rows
                            if row["section"] == "files"))
        self.assertNotIn("composite", json.dumps(sum_rows).lower())
        self.assertNotIn("quality_score", json.dumps(sum_rows).lower())

        with open(os.path.join(self.out_dir, "summary.json"), encoding="utf-8") as f:
            summary_json = json.load(f)
        for key in ("auto_summary_csv", "auto_checks_csv", "manual_summary_csv",
                    "summary_csv"):
            self.assertTrue(os.path.isfile(summary_json["separate_outputs"][key]))

        manual_in = os.path.join(self.tmp, "manual_scores_input.jsonl")
        with io.open(manual_in, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "T4", "scores": {"r1": 2, "r2": 3}}) + "\n")
            f.write(json.dumps({"id": "T5", "score": 1}) + "\n")
        r2 = subprocess.run(base + ["--manual-scores", manual_in],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=120, env=env)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        _, man_rows2 = read_csv_rows(os.path.join(self.out_dir, "manual_summary.csv"))
        by_id = {row["id"]: row for row in man_rows2}
        self.assertEqual(by_id["T4"]["n_scores"], "2")
        self.assertEqual(by_id["T4"]["mean"], "2.5")
        self.assertEqual(by_id["T4"]["median"], "2.5")
        self.assertEqual(json.loads(by_id["T4"]["scores"]), [2.0, 3.0])
        self.assertEqual(by_id["T5"]["n_scores"], "1")
        self.assertEqual(by_id["T5"]["mean"], "1.0")
        _, sum_rows2 = read_csv_rows(os.path.join(self.out_dir, "summary.csv"))
        kv2 = {(row["section"], row["key"]): row["value"] for row in sum_rows2}
        self.assertEqual(kv2[("manual", "tasks_scored")], "2")
        self.assertEqual(kv2[("manual", "scores_total")], "3")


    def test_eval_set_coverage_and_policy(self):
        eval_path = os.path.join(ROOT, "eval", "techcore_eval_v1.jsonl")
        tasks = self.mod.load_jsonl(eval_path)
        self.assertEqual(len(tasks), 64)
        modes = collections.Counter(t["mode"] for t in tasks)
        self.assertEqual(modes, {"hybrid": 32, "auto": 20, "manual": 12})
        with_checks = [t for t in tasks if t.get("checks")]
        self.assertEqual(len(with_checks), 42)
        hybrid_no_checks = [t for t in tasks
                            if t["mode"] == "hybrid" and not t.get("checks")]
        self.assertEqual(len(hybrid_no_checks), 22)
        worksheet = [t for t in tasks if t["mode"] in ("hybrid", "manual")]
        self.assertEqual(len(worksheet), 44)
        code_checks = [c for t in tasks for c in (t.get("checks") or [])
                       if c.get("type") == "code_tests"]
        self.assertEqual(len(code_checks), 3)
        # No worksheet task may expose auto results.
        for t in worksheet:
            self.assertNotIn("auto", t)
        manual_summary = self.mod.build_manual_summary(tasks, {}, {})
        self.assertEqual(manual_summary["tasks_total"], 44)
        self.assertEqual(manual_summary["tasks_scored"], 0)
        self.assertEqual(manual_summary["scores_total"], 0)
        responses = []
        for t in tasks:
            auto = self.mod.evaluate_checks(t.get("checks") or [], "ok")
            responses.append({
                "id": t["id"], "dimension": t["dimension"],
                "lang": t["lang"], "mode": t["mode"], "auto": auto,
            })
        summary = self.mod.summarize_auto(responses)
        by_id = {r["id"]: r for r in responses}
        for t in hybrid_no_checks:
            self.assertEqual(by_id[t["id"]]["auto"]["status"],
                             "skipped_no_applicable_checks")
        expected_skipped = sum(
            1 for t in tasks
            if not any(c.get("type") != "code_tests"
                       for c in (t.get("checks") or []))
        )
        self.assertEqual(summary["overall"]["auto_skipped_tasks"],
                         expected_skipped)
        self.assertEqual(summary["overall"]["checks_disabled"], 3)
        code_bucket = summary["by_check_type"].get("code_tests", {})
        self.assertEqual(code_bucket.get("disabled"), 3)
        self.assertEqual(code_bucket.get("pass", 0), 0)
        self.assertEqual(code_bucket.get("fail", 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
