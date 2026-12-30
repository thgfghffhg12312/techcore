#!/usr/bin/env python3
"""Synthetic tests for P2 data/build_validation_split.py."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "data", "build_validation_split.py")
TOKENIZER = os.path.join(ROOT, "data", "tokenizer.json")
EOS = "<|eos|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def words(prefix, n, offset=0):
    return " ".join(f"{prefix}{offset + i}" for i in range(n))


class ValidationSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="techcore_p2_")
        self.out = os.path.join(self.tmp, "split")
        # Pretrain: 30 docs; doc 5/6 are near duplicates (one changed word);
        # doc 7 is a short text contained in doc 8 (must not be near-merged).
        pre = []
        for i in range(30):
            src = "srcA" if i % 2 == 0 else "srcB"
            lang = "en" if i % 3 else "ru"
            if i == 5:
                t = words("alpha", 100, 0)
            elif i == 6:
                t = words("alpha", 100, 0).rsplit(" ", 1)[0] + " change99"
            elif i == 7:
                t = words("short", 6, 0)
            elif i == 8:
                t = words("short", 6, 0) + " " + words("extra", 80, 0)
            else:
                t = words("token" + str(i) + "x", 80, 0)
            pre.append({"id": f"p{i}", "text": t, "source": src, "lang": lang,
                        "token_est": 100})
        self.pre_path = os.path.join(self.tmp, "pretrain.jsonl")
        with io.open(self.pre_path, "w", encoding="utf-8") as f:
            for r in pre:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        sft_raw = []
        for i in range(12):
            prompt = words("q" + str(i), 25, i * 10)
            answer = words("a" + str(i), 25, i * 10)
            sft_raw.append({
                "id": f"s{i}", "source": "qa-test", "lang": "en" if i % 2 else "ru",
                "messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": answer}],
            })
        self.sft_raw_path = os.path.join(self.tmp, "sft_raw.jsonl")
        with io.open(self.sft_raw_path, "w", encoding="utf-8") as f:
            for r in sft_raw:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        strict = [
            {"id": "st0", "lang": "en", "category": "cat",
             "messages": [{"role": "user", "content": "persona question"},
                          {"role": "assistant", "content": "persona answer"}]},
            {"id": "st1", "lang": "ru", "category": "cat",
             "messages": [{"role": "user", "content": "persona question ru"},
                          {"role": "assistant", "content": "persona answer ru"}]},
            # exact duplicate of sft_raw[0] -> must be dropped from the SFT stream
            {"id": "st_dup", "lang": "ru", "category": "dup",
             "messages": sft_raw[0]["messages"]},
        ]
        self.strict_path = os.path.join(self.tmp, "strict_persona.jsonl")
        with io.open(self.strict_path, "w", encoding="utf-8") as f:
            for r in strict:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, out=None, extra=None):
        cmd = [
            sys.executable, SCRIPT,
            "--pretrain", self.pre_path,
            "--sft-raw", self.sft_raw_path,
            "--strict-persona", self.strict_path,
            "--tokenizer", TOKENIZER,
            "--out", out or self.out,
            "--min-near-words", "10",
            "--min-shingles", "8",
            "--min-containment-words", "80",
            "--max-near-words", "4000",
            "--source-date-epoch", "1798070400",
        ]
        if extra:
            cmd.extend(extra)
        return subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=180)

    def test_split_manifest_dedup_leakage_and_compatibility(self):
        before = {p: sha(p) for p in (self.pre_path, self.sft_raw_path,
                                      self.strict_path, TOKENIZER)}
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Source datasets/tokenizer are strictly read-only.
        for p, h in before.items():
            self.assertEqual(sha(p), h, f"input modified: {p}")

        self.assertTrue(os.path.isfile(os.path.join(self.out, "manifest.json")))
        m = json.load(open(os.path.join(self.out, "manifest.json"), encoding="utf-8"))
        self.assertEqual(m["algorithm"]["version"], "techcore-val-split-v1")
        self.assertEqual(m["tokenizer"]["sha256"], sha(TOKENIZER))
        self.assertEqual(m["script"]["sha256"], sha(SCRIPT))
        self.assertEqual(m["inputs"]["pretrain"]["sha256"], sha(self.pre_path))
        self.assertIn("near_pairs_union", m["dedup"])
        # strict_persona exact duplicate of sft_raw[0] is dropped; no other exact.
        self.assertEqual(m["dedup"]["strict_vs_sft_raw_exact_duplicates"], 1)
        self.assertEqual(m["dedup"]["sft_exact_duplicates_dropped_total"], 1)
        self.assertEqual(m["dedup"]["sft_exact_duplicates_dropped_by_source"].get("strict_persona"), 1)
        # Short text protection parameters recorded; short pair is not near-merged.
        self.assertGreaterEqual(m["params"]["min_near_words"], 10)
        self.assertIn("min_containment_words", m["params"])
        self.assertIn("max_group_size", m["params"])
        for p in m["dedup"]["near_pairs_examples"]:
            self.assertNotEqual(p["id_a"], "p7")
            self.assertNotEqual(p["id_b"], "p7")
        self.assertGreaterEqual(m["dedup"]["near_pairs_union"], 1)

        # Outputs exist with hashes; train/val both non-empty; no component leak.
        for key in ("pretrain_train_bin", "pretrain_val_bin",
                    "sft_train_tokens_bin", "sft_train_mask_bin",
                    "sft_val_tokens_bin", "sft_val_mask_bin"):
            o = m["outputs"][key]
            self.assertTrue(os.path.isfile(o["path"]), key)
            self.assertEqual(sha(o["path"]), o["sha256"], key)
        self.assertGreater(m["outputs"]["pretrain_train_bin"]["tokens"], 0)
        self.assertGreater(m["outputs"]["pretrain_val_bin"]["tokens"], 0)
        self.assertGreater(m["outputs"]["sft_train_tokens_bin"]["tokens"], 0)
        self.assertGreater(m["outputs"]["sft_val_tokens_bin"]["tokens"], 0)
        self.assertEqual(m["integrity"]["duplicate_components_cross_split"], 0)
        self.assertTrue(m["integrity"]["train_val_disjoint_by_component"])
        self.assertGreater(m["split"]["actual_val_token_fraction"], 0.0)
        self.assertLess(m["split"]["actual_val_token_fraction"], 1.0)

        # Near-duplicate p5/p6 must both be in the same split (no leakage).
        tok = Tokenizer.from_file(TOKENIZER)
        eos = tok.token_to_id(EOS)
        p5_ids = tok.encode(words("alpha", 100, 0), add_special_tokens=False).ids + [eos]
        p6_text = words("alpha", 100, 0).rsplit(" ", 1)[0] + " change99"
        p6_ids = tok.encode(p6_text, add_special_tokens=False).ids + [eos]

        def find_in_bins(ids, paths):
            found = []
            for p in paths:
                arr = np.fromfile(p, dtype=np.uint16)
                n = len(ids)
                if n > len(arr):
                    continue
                # exact sequence match
                for start in range(0, len(arr) - n + 1):
                    if np.array_equal(arr[start:start + n], np.asarray(ids, dtype=np.uint16)):
                        found.append(p)
                        break
            return found

        bins = [m["outputs"]["pretrain_train_bin"]["path"],
                m["outputs"]["pretrain_val_bin"]["path"]]
        f5 = find_in_bins(p5_ids, bins)
        f6 = find_in_bins(p6_ids, bins)
        self.assertEqual(len(f5), 1, f"p5 found in {f5}")
        self.assertEqual(len(f6), 1, f"p6 found in {f6}")
        self.assertEqual(f5, f6, "near-duplicate component leaked across split")

        # SFT bin tokenization/packing/mask compatibility with data/build_bins.py.
        user_id, asst_id = tok.token_to_id(USER), tok.token_to_id(ASSISTANT)
        first = json.loads(open(self.sft_raw_path, encoding="utf-8").readline())
        prompt_ids = tok.encode(first["messages"][0]["content"],
                                add_special_tokens=False).ids
        ans_ids = tok.encode(first["messages"][1]["content"],
                             add_special_tokens=False).ids
        exp_t = [user_id] + prompt_ids + [eos] + [asst_id] + ans_ids + [eos]
        exp_m = ([0] * (1 + len(prompt_ids) + 1) + [0]
                 + [1] * len(ans_ids) + [1])

        def find_with_mask(split):
            tp = m["outputs"][f"sft_{split}_tokens_bin"]["path"]
            mp = m["outputs"][f"sft_{split}_mask_bin"]["path"]
            arr = np.fromfile(tp, dtype=np.uint16)
            mask = np.fromfile(mp, dtype=np.uint8)
            n = len(exp_t)
            for start in range(0, len(arr) - n + 1):
                if np.array_equal(arr[start:start + n], np.asarray(exp_t, dtype=np.uint16)):
                    return np.array_equal(mask[start:start + n], np.asarray(exp_m, dtype=np.uint8))
            return None

        r_train = find_with_mask("train")
        r_val = find_with_mask("val")
        self.assertIn(True, (r_train, r_val), "SFT record not found or mask mismatch")
        # The dropped strict duplicate must not appear a second time.
        cnt = 0
        for split in ("train", "val"):
            tp = m["outputs"][f"sft_{split}_tokens_bin"]["path"]
            arr = np.fromfile(tp, dtype=np.uint16)
            n = len(exp_t)
            for start in range(0, len(arr) - n + 1):
                if np.array_equal(arr[start:start + n], np.asarray(exp_t, dtype=np.uint16)):
                    cnt += 1
        self.assertEqual(cnt, 1, "exact duplicate was not dropped from SFT bins")
        self.assertEqual(m["stats"]["sft"]["train"]["docs"]
                         + m["stats"]["sft"]["val"]["docs"], 14)


    def test_split_rebuild_is_byte_identical_and_check_detects_drift(self):
        out2 = os.path.join(self.tmp, "split2")
        r1 = self._run()
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        r2 = self._run(out=out2)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        m1 = json.load(open(os.path.join(self.out, "manifest.json"), encoding="utf-8"))
        m2 = json.load(open(os.path.join(out2, "manifest.json"), encoding="utf-8"))
        files = ["pretrain_train.bin", "pretrain_val.bin",
                 "sft_train_tokens.bin", "sft_train_mask.bin",
                 "sft_val_tokens.bin", "sft_val_mask.bin"]
        for name in files:
            self.assertEqual(sha(os.path.join(self.out, name)),
                             sha(os.path.join(out2, name)), name)
        for m in (m1, m2):
            for o in m["outputs"].values():
                o["path"] = os.path.basename(o["path"])
        self.assertEqual(m1, m2, "deterministic rebuild manifest differs")
        self.assertEqual(m1["created_utc"], "2026-12-24T00:00:00Z")

        ok = self._run(extra=["--check"])
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        # Mutating an input invalidates --check and the build output must be stable.
        with open(self.pre_path, "ab") as f:
            f.write(b"\n")
        bad = self._run(extra=["--check"])
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("input mismatch: pretrain", bad.stdout + bad.stderr)

    def test_protected_directories_are_never_written(self):
        v1_manifest = os.path.join(ROOT, "data", "splits", "v1", "manifest.json")
        before = sha(v1_manifest)
        for protected in ("data/splits/v1", "data/processed", "data/processed_v2"):
            cmd = [sys.executable, SCRIPT,
                   "--pretrain", self.pre_path,
                   "--sft-raw", self.sft_raw_path,
                   "--strict-persona", self.strict_path,
                   "--tokenizer", TOKENIZER,
                   "--out", os.path.join(ROOT, protected)]
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=60)
            self.assertNotEqual(r.returncode, 0, protected)
            self.assertIn("refusing to overwrite protected directory", r.stdout + r.stderr)
        self.assertEqual(sha(v1_manifest), before)

    def test_strict_snapshot_is_reproducible(self):
        snap = os.path.join(ROOT, "data", "sft_strict", "versions",
                            "strict_persona_6c8049d8")
        snap_jsonl = os.path.join(snap, "strict_persona.jsonl")
        expected_sha = "6c8049d8f7f60e7873c43fa1f1f1bca395fc01fe174636f08136afb1b007a10d"
        self.assertEqual(sha(snap_jsonl), expected_sha)
        work = os.path.join(self.tmp, "snap_regen")
        shutil.copytree(snap, work)
        r = subprocess.run([sys.executable, "build_strict_persona.py"], cwd=work,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        regen = os.path.join(work, "strict_persona.jsonl")
        self.assertEqual(sha(regen), expected_sha)
        with open(regen, encoding="utf-8") as f:
            self.assertEqual(sum(1 for line in f if line.strip()), 414)


class RealSplitProvenanceTests(unittest.TestCase):
    """Fast provenance checks against the committed v2 split and immutable v1."""

    def test_v2_manifest_provenance_and_v1_immutable(self):
        manifest = os.path.join(ROOT, "data", "splits", "v2", "manifest.json")
        m = json.load(open(manifest, encoding="utf-8"))
        self.assertEqual(m["split_version"], "v2")
        self.assertEqual(m["created_utc"], "2026-12-24T00:00:00Z")
        snap = os.path.join(ROOT, "data", "sft_strict", "versions",
                            "strict_persona_6c8049d8", "strict_persona.jsonl")
        self.assertEqual(sha(snap), m["inputs"]["strict_persona"]["sha256"])
        self.assertEqual(os.path.getsize(snap), m["inputs"]["strict_persona"]["bytes"])
        self.assertEqual(m["inputs"]["strict_persona"]["sha256"],
                         "6c8049d8f7f60e7873c43fa1f1f1bca395fc01fe174636f08136afb1b007a10d")
        self.assertEqual(m["inputs"]["pretrain"]["sha256"],
                         "8e5a2b21325d1d463ae2ee6b704dbdc79f01e8358f9b55e24ff0f97d931c3348")
        self.assertEqual(m["inputs"]["sft_raw"]["sha256"],
                         "e7fb307c1a977aa63367c80004261e256297eac012778e56ef05a0ee7a18090f")
        self.assertEqual(m["tokenizer"]["sha256"],
                         "e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2")
        self.assertEqual(m["script"]["sha256"], sha(SCRIPT))
        expected = {
            "pretrain_train_bin": ("ddea84b3e40ee6b95e04cddcb97e23bbf1b9c9b7995de9c2f29c240d7c84a6db", 31429831),
            "pretrain_val_bin": ("3e1a19889441b30326565c8c8ec6008c129ab66a796173f627b7430657265d8c", 1619772),
            "sft_train_tokens_bin": ("5a5284449b0b1a617c8f5d2c7a877adf699a70ad8ed9f9ab7feae41fadd0e8b7", 46939506),
            "sft_val_tokens_bin": ("6aa99968a89cedc6fe56561ca6a094f26957d5e150ae92c6511bcd4c23e31ec3", 2529975),
        }
        for key, (h, toks) in expected.items():
            o = m["outputs"][key]
            self.assertEqual(o["sha256"], h, key)
            self.assertEqual(o["tokens"], toks, key)
            self.assertEqual(sha(o["path"]), h, key)
        self.assertEqual(m["outputs"]["sft_train_mask_bin"]["sha256"],
                         "59dcc02ee0e2915591856a8d2b36b9850df36ea544c16bd58c2f52de2ae60e8b")
        self.assertEqual(m["outputs"]["sft_val_mask_bin"]["sha256"],
                         "fc47d72f417af64833bfce1c4325a6a18f1cd8c32a0e9200b9e369b831cb5c30")
        self.assertEqual(m["stats"]["sft"]["train"]["tokens"], 46939506)
        self.assertEqual(m["stats"]["sft"]["train"]["docs"], 59317)
        self.assertEqual(m["stats"]["sft"]["val"]["docs"], 649)
        self.assertEqual(m["stats"]["pretrain"]["train"]["tokens"], 31429831)
        self.assertEqual(m["stats"]["pretrain"]["val"]["tokens"], 1619772)
        self.assertEqual(m["integrity"]["duplicate_components_cross_split"], 0)
        self.assertTrue(m["integrity"]["train_val_disjoint_by_component"])
        self.assertEqual(m["dedup"]["sft_exact_duplicates_dropped_total"], 0)

        # Historical v1 is preserved byte-for-byte.
        v1dir = os.path.join(ROOT, "data", "splits", "v1")
        self.assertEqual(sha(os.path.join(v1dir, "manifest.json")),
                         "0660276c45fbef1be3dd10ae42b35b66283dfba95464b2422d06eeffb940a66d")
        v1_expected = {
            "pretrain_train.bin": "74abd5c59fb0857e93c75fea0daa03fbe1863dfacda2f1851bc3350affa2e334",
            "pretrain_val.bin": "bacb9a5a2b55ee5402d4cadcfd46a03868fb83b9e4e8a60cf4eb58667ea1c043",
            "sft_train_tokens.bin": "543099c316ab8164066862113bc113616f52b8ede41e44d7a00c92d216ad65e2",
            "sft_train_mask.bin": "e235cfaf8190578afabbced0ec1053f06b211cd7b4b4287656743a875fd68f2a",
            "sft_val_tokens.bin": "72a53d33b61982a9042e3866fb87f5a7ae2ecb1304dc058c143ee6846d9ad7a0",
            "sft_val_mask.bin": "ecc44383b9ec2a683612645c637498815daa56761c477d6ed50da021b44d009c",
        }
        for name, h in v1_expected.items():
            self.assertEqual(sha(os.path.join(v1dir, name)), h, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
