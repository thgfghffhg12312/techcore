#!/usr/bin/env python3
"""Synthetic CPU micro-tests for P1 checkpoint/resume and validation metrics."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, "trainer", "train.py")
BUNDLE = os.path.join(ROOT, "kaggle_bundle")


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tokens(path, n, seed, mask_path=None, mask_mode="alt"):
    rng = np.random.default_rng(seed)
    # All token ids fit uint16 and are non-special; ignore_index=-100 is not here.
    arr = rng.integers(1, 32000, size=n, dtype=np.uint16)
    arr.tofile(path)
    if mask_path:
        if mask_mode == "alt":
            mask = (np.arange(n) % 2 == 1).astype(np.uint8)
        else:
            mask = np.ones(n, dtype=np.uint8)
        mask.tofile(mask_path)


def _run(args, timeout=180, env_extra=None):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable] + args,
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout, env=env,
    )


def _base_args(mode, data_args, out_dir, max_steps, save_every, seed=7):
    return [
        TRAINER, "--mode", mode, "--config", "micro",
        "--seq-len", "32", "--batch-size", "2", "--grad-accum", "2",
        "--max-steps", str(max_steps), "--lr", "0.001", "--weight-decay", "0.01",
        "--warmup", "2", "--save-every", str(save_every), "--seed", str(seed),
        "--threads", "1", "--log-every", "1", "--out", out_dir,
    ] + data_args


def _compare_ckpt(a, b, tol_exact=True):
    assert a["format_version"] == 2 and b["format_version"] == 2
    assert int(a["step"]) == int(b["step"])
    for k in a["model"]:
        ta, tb = a["model"][k], b["model"][k]
        if tol_exact:
            if not torch.equal(ta, tb):
                raise AssertionError(f"model tensor differs after resume: {k}")
        else:
            if not torch.allclose(ta.float(), tb.float(), atol=1e-6, rtol=1e-6):
                raise AssertionError(f"model tensor differs after resume: {k}")
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert set(sa.keys()) == set(sb.keys()), "optimizer step keys differ"
    for pid in sa:
        for k in sa[pid]:
            va, vb = sa[pid][k], sb[pid][k]
            if torch.is_tensor(va):
                if not torch.equal(va, vb):
                    raise AssertionError(f"optimizer tensor differs: {pid}.{k}")
            elif va != vb:
                raise AssertionError(f"optimizer value differs: {pid}.{k}")
    assert a.get("scaler") == b.get("scaler"), "scaler state differs"
    assert a.get("data") == b.get("data"), "data metadata differs"
    assert a.get("sampler") == b.get("sampler"), "sampler state differs"
    # RNG state comparison (Python ints / floats / torch CPU tensor).
    ra, rb = a["rng"], b["rng"]
    assert ra["python"]["version"] == rb["python"]["version"]
    assert ra["python"]["state"] == rb["python"]["state"]
    assert ra["python"]["gauss"] == rb["python"]["gauss"]
    assert ra["numpy"]["name"] == rb["numpy"]["name"]
    assert ra["numpy"]["keys"] == rb["numpy"]["keys"]
    assert ra["numpy"]["pos"] == rb["numpy"]["pos"]
    assert ra["numpy"]["has_gauss"] == rb["numpy"]["has_gauss"]
    assert ra["numpy"]["cached_gaussian"] == rb["numpy"]["cached_gaussian"]
    assert torch.equal(ra["torch_cpu"].cpu().to(torch.uint8),
                       rb["torch_cpu"].cpu().to(torch.uint8)), "torch RNG differs"


class TrainerResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="techcore_p1_")
        cls.pretrain_bin = os.path.join(cls.tmp, "train.bin")
        cls.val_bin = os.path.join(cls.tmp, "val.bin")
        _write_tokens(cls.pretrain_bin, 4096, seed=11)
        _write_tokens(cls.val_bin, 2048, seed=12)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _data_args(self):
        return ["--train-bin", self.pretrain_bin]

    def test_continuous_vs_interrupted_exact(self):
        out_a = os.path.join(self.tmp, "out_cont")
        out_b = os.path.join(self.tmp, "out_int")
        args_a = _base_args("pretrain", self._data_args(), out_a, 12, 5)
        r = _run(args_a)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ck = torch.load(os.path.join(out_a, "checkpoint.pt"),
                        map_location="cpu", weights_only=True)
        self.assertEqual(int(ck["step"]), 12)
        self.assertTrue(os.path.isfile(os.path.join(out_a, "checkpoint.prev.pt")))
        self.assertTrue(os.path.isfile(os.path.join(out_a, "model.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(out_a, "config.json")))

        # Interrupted run: kill as soon as a mid-run checkpoint exists.
        args_b = _base_args("pretrain", self._data_args(), out_b, 12, 5)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen([sys.executable] + args_b, cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace", env=env)
        ck_path = os.path.join(out_b, "checkpoint.pt")
        interrupted_step = None
        deadline = time.time() + 60
        while time.time() < deadline:
            if os.path.isfile(ck_path):
                try:
                    c = torch.load(ck_path, map_location="cpu", weights_only=True)
                    st = int(c.get("step", 0))
                except Exception:
                    st = None
                if st is not None and 0 < st < 12:
                    interrupted_step = st
                    if proc.poll() is None:
                        proc.terminate()
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.01)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)
        self.assertIsNotNone(interrupted_step,
                             "could not interrupt run at a mid-run save boundary")
        self.assertLess(interrupted_step, 12)

        resume_args = _base_args("pretrain", self._data_args(), out_b, 12, 5)
        resume_args += ["--resume", out_b]
        r2 = _run(resume_args)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn(f"resumed from", r2.stdout)
        self.assertIn(f"at step {interrupted_step}", r2.stdout)

        ca = torch.load(os.path.join(out_a, "checkpoint.pt"),
                        map_location="cpu", weights_only=True)
        cb = torch.load(os.path.join(out_b, "checkpoint.pt"),
                        map_location="cpu", weights_only=True)
        _compare_ckpt(ca, cb, tol_exact=True)
        # Final exports must exist and come from the final checkpoint.
        self.assertTrue(os.path.isfile(os.path.join(out_b, "model.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(out_b, "config.json")))

    def test_resume_rejects_incompatible_args_and_falls_back(self):
        out_a = os.path.join(self.tmp, "out_cont")
        if not os.path.isfile(os.path.join(out_a, "checkpoint.pt")):
            self.test_continuous_vs_interrupted_exact()
        # Incompatible batch_size must be rejected before running/saving.
        out_bad = os.path.join(self.tmp, "out_bad")
        bad = _base_args("pretrain", self._data_args(), out_bad, 12, 5)
        bad[bad.index("--batch-size") + 1] = "1"
        bad += ["--resume", out_a]
        r = _run(bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("batch_size", (r.stdout + r.stderr))
        self.assertFalse(os.path.isfile(os.path.join(out_bad, "checkpoint.pt")))
        # Incompatible max_steps must be rejected.
        bad2 = _base_args("pretrain", self._data_args(), out_bad, 13, 5)
        bad2 += ["--resume", out_a]
        r = _run(bad2)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("max_steps", (r.stdout + r.stderr))

        # Fallback to checkpoint.prev.pt when checkpoint.pt is corrupt.
        out_fb = os.path.join(self.tmp, "out_fallback")
        os.makedirs(out_fb, exist_ok=True)
        shutil.copyfile(os.path.join(out_a, "checkpoint.pt"),
                        os.path.join(out_fb, "checkpoint.prev.pt"))
        with open(os.path.join(out_fb, "checkpoint.pt"), "wb") as f:
            f.write(b"corrupted checkpoint bytes")
        args_fb = _base_args("pretrain", self._data_args(), out_fb, 12, 5)
        args_fb += ["--resume", out_fb]
        r = _run(args_fb)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("using backup checkpoint", r.stdout)
        ck = torch.load(os.path.join(out_fb, "checkpoint.pt"),
                        map_location="cpu", weights_only=True)
        self.assertEqual(int(ck["step"]), 12)

    def test_sft_resume_val_metrics_and_batcher_state(self):
        sft_tok = os.path.join(self.tmp, "sft_tokens.bin")
        sft_mask = os.path.join(self.tmp, "sft_mask.bin")
        val_tok = os.path.join(self.tmp, "sft_val_tokens.bin")
        val_mask = os.path.join(self.tmp, "sft_val_mask.bin")
        _write_tokens(sft_tok, 4096, seed=21, mask_path=sft_mask, mask_mode="alt")
        _write_tokens(val_tok, 2048, seed=22, mask_path=val_mask, mask_mode="alt")
        data_args = ["--sft-tokens-bin", sft_tok, "--sft-mask-bin", sft_mask]
        out_s = os.path.join(self.tmp, "out_sft")
        args = _base_args("sft", data_args, out_s, 3, 1)
        args += ["--val-sft-tokens-bin", val_tok, "--val-sft-mask-bin", val_mask,
                 "--eval-every", "1"]
        r = _run(args)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        vm_path = os.path.join(out_s, "val_metrics.jsonl")
        self.assertTrue(os.path.isfile(vm_path))
        records = [json.loads(l) for l in open(vm_path, encoding="utf-8") if l.strip()]
        self.assertEqual([r0["step"] for r0 in records], [1, 2, 3])
        for rec in records:
            self.assertEqual(rec["mode"], "sft")
            self.assertTrue(np.isfinite(rec["val_loss"]))
            self.assertGreater(rec["target_tokens"], 0)
            self.assertAlmostEqual(rec["bits_per_token"],
                                   rec["val_loss"] / np.log(2.0), places=5)
        # Resume SFT from its own checkpoint (no --init-from / pretrain needed).
        args_res = _base_args("sft", data_args, out_s, 3, 1)
        args_res += ["--resume", out_s]
        r2 = _run(args_res)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("resumed from", r2.stdout)
        ck = torch.load(os.path.join(out_s, "checkpoint.pt"),
                        map_location="cpu", weights_only=True)
        self.assertEqual(ck["mode"], "sft")
        self.assertEqual(int(ck["step"]), 3)

        # Unit check: SftBatcher state restore is exact.
        mod = _load_module("techcore_trainer_mod", TRAINER)
        b1 = mod.SftBatcher(sft_tok, sft_mask, 32, 2, seed=123)
        b1.next_batch()
        st = b1.state_dict()
        x_exp, y_exp = b1.next_batch()
        b2 = mod.SftBatcher(sft_tok, sft_mask, 32, 2, seed=999)
        b2.load_state_dict(st)
        x_got, y_got = b2.next_batch()
        self.assertTrue(torch.equal(x_exp, x_got))
        self.assertTrue(torch.equal(y_exp, y_got))

    def test_launchers_resume_and_fresh_archive(self):
        lt = tempfile.mkdtemp(prefix="techcore_launchers_")
        try:
            data_dir = os.path.join(lt, "data")
            os.makedirs(data_dir)
            files = {}
            for n in ("train.bin", "val.bin", "sft_tokens.bin", "sft_mask.bin",
                      "sft_val_tokens.bin", "sft_val_mask.bin"):
                payload = n.encode("utf-8") + b":stub"
                with open(os.path.join(data_dir, n), "wb") as f:
                    f.write(payload)
                files[n] = {"bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest()}
            trainer_path = os.path.join(BUNDLE, "trainer", "train.py")
            with open(trainer_path, "rb") as f:
                trainer_bytes = f.read()
            manifest = {
                "format_version": 1,
                "bundle_version": "test-bundle",
                "split_version": "v2",
                "files": files,
                "trainer": {
                    "path": "trainer/train.py",
                    "bytes": len(trainer_bytes),
                    "sha256": hashlib.sha256(trainer_bytes).hexdigest(),
                },
            }
            with open(os.path.join(data_dir, "bundle_manifest.json"), "w",
                      encoding="utf-8") as f:
                json.dump(manifest, f)
            # Pretrain with only checkpoint.prev.pt -> resume, no pretrain model needed.
            out_pre = os.path.join(lt, "out_pre")
            os.makedirs(out_pre)
            with open(os.path.join(out_pre, "checkpoint.prev.pt"), "wb") as f:
                f.write(b"x")
            rp = _load_module("run_pretrain_mod", os.path.join(BUNDLE, "run_pretrain.py"))
            calls = []
            rp.subprocess = type("SP", (), {"call": staticmethod(lambda cmd: calls.append(cmd) or 0)})
            old_argv = sys.argv
            try:
                sys.argv = ["run_pretrain.py", "--data-dir", data_dir, "--out", out_pre]
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        rp.main()
                    except SystemExit as e:
                        self.assertEqual(e.code, 0)
                self.assertIn("--resume", calls[-1])
                calls.clear()
                sys.argv = ["run_pretrain.py", "--data-dir", data_dir, "--out", out_pre, "--fresh"]
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        rp.main()
                    except SystemExit as e:
                        self.assertEqual(e.code, 0)
                self.assertNotIn("--resume", calls[-1])
                arch = os.path.join(out_pre, "archive")
                self.assertTrue(os.path.isdir(arch))
                self.assertTrue(os.listdir(arch))
                self.assertFalse(os.path.exists(os.path.join(out_pre, "checkpoint.prev.pt")))

                # SFT resume must not require pretrain model.safetensors.
                out_sft = os.path.join(lt, "out_sft")
                os.makedirs(out_sft)
                with open(os.path.join(out_sft, "checkpoint.pt"), "wb") as f:
                    f.write(b"x")
                missing_init = os.path.join(lt, "no_pretrain_dir")
                rs = _load_module("run_sft_mod", os.path.join(BUNDLE, "run_sft.py"))
                rs.subprocess = type("SP", (), {"call": staticmethod(lambda cmd: calls.append(cmd) or 0)})
                calls.clear()
                sys.argv = ["run_sft.py", "--data-dir", data_dir, "--out", out_sft,
                            "--init-from", missing_init]
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        rs.main()
                    except SystemExit as e:
                        self.assertEqual(e.code, 0)
                self.assertIn("--resume", calls[-1])
                self.assertNotIn("--init-from", calls[-1])
                # SFT fresh archives old checkpoint and requires pretrain weights.
                calls.clear()
                sys.argv = ["run_sft.py", "--data-dir", data_dir, "--out", out_sft,
                            "--init-from", missing_init, "--fresh"]
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        rs.main()
                self.assertNotEqual(cm.exception.code, 0)
                # With existing init weights fresh archives and initializes.
                pre_dir = os.path.join(lt, "pretrain_ready")
                os.makedirs(pre_dir)
                with open(os.path.join(pre_dir, "model.safetensors"), "wb") as f:
                    f.write(b"fake")
                calls.clear()
                sys.argv = ["run_sft.py", "--data-dir", data_dir, "--out", out_sft,
                            "--init-from", pre_dir, "--fresh"]
                with contextlib.redirect_stdout(io.StringIO()):
                    try:
                        rs.main()
                    except SystemExit as e:
                        self.assertEqual(e.code, 0)
                self.assertIn("--init-from", calls[-1])
                self.assertNotIn("--resume", calls[-1])
                self.assertFalse(os.path.exists(os.path.join(out_sft, "checkpoint.pt")))
                self.assertTrue(os.path.isdir(os.path.join(out_sft, "archive")))
            finally:
                sys.argv = old_argv
        finally:
            shutil.rmtree(lt, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
