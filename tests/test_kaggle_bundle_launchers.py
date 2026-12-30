#!/usr/bin/env python3
"""Tests for the Kaggle v2 bundle, manifest verification and launchers."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = os.path.join(ROOT, "kaggle_bundle")
SPLIT_DIR = os.path.join(ROOT, "data", "splits", "v2")
PACK_SCRIPT = os.path.join(ROOT, "data", "pack_kaggle_bundle.py")
REQUIRED_FILES = (
    "train.bin", "val.bin", "sft_tokens.bin", "sft_mask.bin",
    "sft_val_tokens.bin", "sft_val_mask.bin",
)
MAPPING = {
    "train.bin": "pretrain_train_bin",
    "val.bin": "pretrain_val_bin",
    "sft_tokens.bin": "sft_train_tokens_bin",
    "sft_mask.bin": "sft_train_mask_bin",
    "sft_val_tokens.bin": "sft_val_tokens_bin",
    "sft_val_mask.bin": "sft_val_mask_bin",
}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_temp_bundle(tmp):
    data_dir = os.path.join(tmp, "bundle_data")
    os.makedirs(data_dir)
    files = {}
    for name in REQUIRED_FILES:
        payload = name.encode("utf-8") + b":test-payload"
        with open(os.path.join(data_dir, name), "wb") as f:
            f.write(payload)
        files[name] = {
            "bytes": len(payload),
            "sha256": sha_bytes(payload),
            "tokens": 1,
            "role": name,
            "source": "test/" + name,
        }
    trainer_path = os.path.join(BUNDLE, "trainer", "train.py")
    with open(trainer_path, "rb") as f:
        tb = f.read()
    manifest = {
        "format_version": 1,
        "bundle_version": "techcore-kaggle-bundle-v2",
        "split_version": "v2",
        "tokenizer": {"path": "data/tokenizer.json"},
        "trainer": {
            "path": "trainer/train.py",
            "bytes": len(tb),
            "sha256": sha_bytes(tb),
        },
        "files": files,
    }
    with open(os.path.join(data_dir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    return data_dir, manifest


def install_fake_subprocess(mod, calls):
    mod.subprocess = type(
        "SP", (), {"call": staticmethod(lambda cmd: calls.append(cmd) or 0)}
    )


def run_main(mod, argv, expect_code=0):
    old = sys.argv
    sys.argv = argv
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            try:
                mod.main()
            except SystemExit as e:
                return e.code, buf.getvalue()
        return None, buf.getvalue()
    finally:
        sys.argv = old


class KaggleBundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="techcore_kaggle_v2_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_bundle_files_match_split_v2_manifest(self):
        with open(os.path.join(SPLIT_DIR, "manifest.json"), encoding="utf-8") as f:
            sm = json.load(f)
        with open(os.path.join(BUNDLE, "bundle_manifest.json"), encoding="utf-8") as f:
            bm = json.load(f)
        self.assertEqual(bm["format_version"], 1)
        self.assertEqual(bm["bundle_version"], "techcore-kaggle-bundle-v2")
        self.assertEqual(bm["split_version"], "v2")
        self.assertEqual(bm["split_manifest_sha256"],
                         sha(os.path.join(SPLIT_DIR, "manifest.json")))
        # The frozen V2 bundle pins its own bundled trainer copy.  The live
        # trainer/train.py is allowed to evolve (opt-in V3 manifest support was
        # added after this bundle was frozen), so only the bundled copy and the
        # immutable V2 hash are asserted here.  V2 artifacts stay untouched.
        bundled_trainer = os.path.join(BUNDLE, "trainer", "train.py")
        self.assertEqual(bm["trainer"]["sha256"], sha(bundled_trainer))
        self.assertEqual(bm["trainer"]["sha256"],
                         "3a90925c0eeada01d527ea5764fad93b677a7d3a21a466585adb7a7d13a8716d")
        self.assertEqual(bm["trainer"]["bytes"], os.path.getsize(bundled_trainer))
        for bname, key in MAPPING.items():
            entry = bm["files"][bname]
            out = sm["outputs"][key]
            self.assertEqual(entry["bytes"], out["bytes"], bname)
            self.assertEqual(entry["sha256"], out["sha256"], bname)
            self.assertEqual(sha(os.path.join(BUNDLE, bname)), entry["sha256"], bname)
            if key.endswith("_mask_bin"):
                self.assertEqual(entry["tokens"], out["bytes"], bname)
            else:
                self.assertEqual(entry["tokens"], out["tokens"], bname)
            self.assertEqual(entry["source"],
                             "data/splits/v2/" + os.path.basename(out["path"]), bname)
        # Not the old full/unsplit data and not the old SFT corpus.
        train_sha = bm["files"]["train.bin"]["sha256"]
        sft_sha = bm["files"]["sft_tokens.bin"]["sha256"]
        self.assertFalse(train_sha.startswith("886818e3"))
        self.assertFalse(sft_sha.startswith("09a3a439"))
        self.assertNotEqual(train_sha, sha(os.path.join(ROOT, "data", "processed", "train.bin")))
        self.assertEqual(bm["files"]["train.bin"]["tokens"], 31429831)
        self.assertEqual(bm["files"]["val.bin"]["tokens"], 1619772)
        self.assertEqual(bm["files"]["sft_tokens.bin"]["tokens"], 46939506)
        self.assertEqual(bm["files"]["sft_val_tokens.bin"]["tokens"], 2529975)
        self.assertEqual(bm["files"]["sft_mask.bin"]["tokens"], 46939506)
        ok = subprocess.run([sys.executable, PACK_SCRIPT, "--check"],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=120)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

    def test_bundle_manifest_is_relocatable(self):
        with open(os.path.join(BUNDLE, "bundle_manifest.json"), encoding="utf-8") as f:
            raw = f.read()
        self.assertIsNone(re.search(r"[A-Za-z]:[\\/]", raw))
        self.assertNotIn("/kaggle/", raw)
        self.assertNotIn("\\", raw)
        bm = json.loads(raw)
        paths = [bm["tokenizer"]["path"], bm["trainer"]["path"]]
        paths += [e["source"] for e in bm["files"].values()]
        for p in paths:
            self.assertFalse(os.path.isabs(p), p)
            self.assertFalse(p.startswith("/"), p)
            self.assertNotIn("..", p.replace("\\", "/").split("/"), p)

    def test_launchers_pass_validation_flags(self):
        data_dir, _ = make_temp_bundle(self.tmp)
        alt_val = os.path.join(self.tmp, "alt_val.bin")
        alt_tok = os.path.join(self.tmp, "alt_val_tok.bin")
        alt_mask = os.path.join(self.tmp, "alt_val_mask.bin")
        for p in (alt_val, alt_tok, alt_mask):
            with open(p, "wb") as f:
                f.write(b"\0\0")

        rp = load_module("test_run_pretrain_v2", os.path.join(BUNDLE, "run_pretrain.py"))
        calls = []
        install_fake_subprocess(rp, calls)
        out_pre = os.path.join(self.tmp, "out_pre")
        code, _ = run_main(rp, ["run_pretrain.py", "--data-dir", data_dir,
                                "--out", out_pre])
        self.assertEqual(code, 0)
        cmd = calls[-1]
        self.assertEqual(cmd[cmd.index("--train-bin") + 1],
                         os.path.join(data_dir, "train.bin"))
        self.assertEqual(cmd[cmd.index("--val-train-bin") + 1],
                         os.path.join(data_dir, "val.bin"))
        self.assertEqual(cmd[cmd.index("--eval-every") + 1], "250")
        # Resume still passes validation flags.
        with open(os.path.join(out_pre, "checkpoint.pt"), "wb") as f:
            f.write(b"ckpt")
        code, _ = run_main(rp, ["run_pretrain.py", "--data-dir", data_dir,
                                "--out", out_pre])
        self.assertEqual(code, 0)
        self.assertIn("--resume", calls[-1])
        self.assertIn("--val-train-bin", calls[-1])
        # Explicit override.
        code, _ = run_main(rp, ["run_pretrain.py", "--data-dir", data_dir,
                                "--out", out_pre, "--fresh",
                                "--val-train-bin", alt_val, "--eval-every", "17"])
        self.assertEqual(code, 0)
        self.assertEqual(calls[-1][calls[-1].index("--val-train-bin") + 1], alt_val)
        self.assertEqual(calls[-1][calls[-1].index("--eval-every") + 1], "17")
        self.assertNotIn("--resume", calls[-1])

        rs = load_module("test_run_sft_v2", os.path.join(BUNDLE, "run_sft.py"))
        calls_s = []
        install_fake_subprocess(rs, calls_s)
        pre_dir = os.path.join(self.tmp, "pretrain_ready")
        os.makedirs(pre_dir)
        with open(os.path.join(pre_dir, "model.safetensors"), "wb") as f:
            f.write(b"fake")
        out_sft = os.path.join(self.tmp, "out_sft")
        code, _ = run_main(rs, ["run_sft.py", "--data-dir", data_dir,
                                "--out", out_sft, "--init-from", pre_dir])
        self.assertEqual(code, 0)
        cmd = calls_s[-1]
        self.assertEqual(cmd[cmd.index("--sft-tokens-bin") + 1],
                         os.path.join(data_dir, "sft_tokens.bin"))
        self.assertEqual(cmd[cmd.index("--sft-mask-bin") + 1],
                         os.path.join(data_dir, "sft_mask.bin"))
        self.assertEqual(cmd[cmd.index("--val-sft-tokens-bin") + 1],
                         os.path.join(data_dir, "sft_val_tokens.bin"))
        self.assertEqual(cmd[cmd.index("--val-sft-mask-bin") + 1],
                         os.path.join(data_dir, "sft_val_mask.bin"))
        self.assertEqual(cmd[cmd.index("--eval-every") + 1], "250")
        # Resume SFT passes validation flags without requiring init weights.
        with open(os.path.join(out_sft, "checkpoint.pt"), "wb") as f:
            f.write(b"ckpt")
        code, _ = run_main(rs, ["run_sft.py", "--data-dir", data_dir, "--out", out_sft,
                                "--init-from", os.path.join(self.tmp, "missing")])
        self.assertEqual(code, 0)
        self.assertIn("--resume", calls_s[-1])
        self.assertIn("--val-sft-tokens-bin", calls_s[-1])
        # Explicit override.
        code, _ = run_main(rs, ["run_sft.py", "--data-dir", data_dir, "--out", out_sft,
                                "--init-from", pre_dir, "--fresh",
                                "--val-sft-tokens-bin", alt_tok,
                                "--val-sft-mask-bin", alt_mask,
                                "--eval-every", "5"])
        self.assertEqual(code, 0)
        self.assertEqual(calls_s[-1][calls_s[-1].index("--val-sft-tokens-bin") + 1], alt_tok)
        self.assertEqual(calls_s[-1][calls_s[-1].index("--val-sft-mask-bin") + 1], alt_mask)
        self.assertEqual(calls_s[-1][calls_s[-1].index("--eval-every") + 1], "5")
        self.assertNotIn("--resume", calls_s[-1])

    def test_launcher_refuses_tampered_bundle(self):
        data_dir, manifest = make_temp_bundle(self.tmp)
        # Pretrain: flip one byte in val.bin.
        val_path = os.path.join(data_dir, "val.bin")
        with open(val_path, "r+b") as f:
            f.seek(0)
            b = f.read(1)
            f.seek(0)
            f.write(bytes([b[0] ^ 0xFF]))
        rp = load_module("test_run_pretrain_tamper", os.path.join(BUNDLE, "run_pretrain.py"))
        calls = []
        install_fake_subprocess(rp, calls)
        out_dir = os.path.join(self.tmp, "out_tampered")
        code, _ = run_main(rp, ["run_pretrain.py", "--data-dir", data_dir,
                                "--out", out_dir])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [])
        self.assertFalse(os.path.exists(out_dir))

        # SFT: tamper manifest hash for sft_val_mask.bin.
        data_dir2, manifest2 = make_temp_bundle(os.path.join(self.tmp, "second"))
        manifest2["files"]["sft_val_mask.bin"]["sha256"] = "0" * 64
        with open(os.path.join(data_dir2, "bundle_manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump(manifest2, f)
        rs = load_module("test_run_sft_tamper", os.path.join(BUNDLE, "run_sft.py"))
        calls_s = []
        install_fake_subprocess(rs, calls_s)
        pre_dir = os.path.join(self.tmp, "pre2")
        os.makedirs(pre_dir)
        with open(os.path.join(pre_dir, "model.safetensors"), "wb") as f:
            f.write(b"fake")
        code, _ = run_main(rs, ["run_sft.py", "--data-dir", data_dir2,
                                "--out", os.path.join(self.tmp, "out_sft_tampered"),
                                "--init-from", pre_dir])
        self.assertNotEqual(code, 0)
        self.assertEqual(calls_s, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
