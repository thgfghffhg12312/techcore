#!/usr/bin/env python3
"""D-06 GPU/CUDA/AMP resume and 50M smoke tests (run on a T4 or better).

These tests require a real CUDA device.  On a CPU-only host every test is
skipped honestly (exit code 0, no fake GPU results).  See the "D-06 GPU
verification" section in kaggle_bundle/README_KAGGLE.md for the exact command
and artifact checklist.
"""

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

CUDA_AVAILABLE = torch.cuda.is_available()
GPU_SKIP_REASON = (
    "CUDA GPU required for D-06 (torch.cuda.is_available() is false); "
    "run tests/test_trainer_gpu_resume.py on a T4/CUDA host"
)

AMP_ATOL = 2e-3
AMP_RTOL = 2e-3


def _write_tokens(path, n, seed, mask_path=None, mask_mode="alt"):
    rng = np.random.default_rng(seed)
    arr = rng.integers(1, 32000, size=n, dtype=np.uint16)
    arr.tofile(path)
    if mask_path:
        if mask_mode == "alt":
            mask = (np.arange(n) % 2 == 1).astype(np.uint8)
        else:
            mask = np.ones(n, dtype=np.uint8)
        mask.tofile(mask_path)


def _run(args, timeout=600):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable] + args, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, env=env,
    )


def _base_args(mode, config, data_args, out_dir, max_steps, save_every,
               seed=7, seq_len=32, batch_size=2, grad_accum=2):
    return [
        TRAINER, "--mode", mode, "--config", config,
        "--seq-len", str(seq_len), "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum), "--max-steps", str(max_steps),
        "--lr", "0.001", "--weight-decay", "0.01", "--warmup", "2",
        "--save-every", str(save_every), "--seed", str(seed),
        "--device", "cuda", "--threads", "1", "--log-every", "1",
        "--out", out_dir,
    ] + data_args


def _load_ckpt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _interrupt_when_checkpoint(args, ck_path, max_steps, timeout=180):
    """Start trainer and terminate it once a mid-run checkpoint is written."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable] + args, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace", env=env,
    )
    interrupted_step = None
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            if os.path.isfile(ck_path):
                try:
                    c = _load_ckpt(ck_path)
                    st = int(c.get("step", 0))
                except Exception:
                    st = None
                if st is not None and 0 < st < max_steps:
                    interrupted_step = st
                    if proc.poll() is None:
                        proc.terminate()
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.01)
    finally:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
    return interrupted_step, proc


def _assert_close_tensor(ta, tb, atol, rtol, label):
    ta = ta.detach().cpu().float()
    tb = tb.detach().cpu().float()
    if not torch.allclose(ta, tb, atol=atol, rtol=rtol):
        diff = (ta - tb).abs().max().item()
        raise AssertionError(
            f"{label} differs beyond tolerance (max abs diff {diff:.3e}, "
            f"atol={atol}, rtol={rtol})"
        )


def _compare_scaler(sa, sb, atol, rtol):
    assert isinstance(sa, dict) and isinstance(sb, dict), "scaler state missing"
    assert set(sa.keys()) == set(sb.keys()), "scaler state keys differ"
    for k in sa:
        va, vb = sa[k], sb[k]
        if torch.is_tensor(va):
            if va.is_floating_point():
                _assert_close_tensor(va, vb, atol, rtol, f"scaler.{k}")
            else:
                assert torch.equal(va.cpu(), vb.cpu()), f"scaler.{k} differs"
        elif isinstance(va, float):
            assert abs(va - vb) <= atol + rtol * abs(va), f"scaler.{k} differs"
        else:
            assert va == vb, f"scaler.{k} differs"


def _compare_amp_ckpt(a, b, atol=AMP_ATOL, rtol=AMP_RTOL):
    assert int(a["format_version"]) == 2 and int(b["format_version"]) == 2
    assert int(a["step"]) == int(b["step"])
    assert a["use_cuda"] is True and b["use_cuda"] is True
    assert a["use_amp"] is True and b["use_amp"] is True
    assert a.get("scaler") is not None, "AMP checkpoint has no scaler state"
    assert a.get("data") == b.get("data")
    assert a.get("sampler") == b.get("sampler"), "sampler state differs"

    assert set(a["model"].keys()) == set(b["model"].keys())
    for k in a["model"]:
        _assert_close_tensor(a["model"][k], b["model"][k], atol, rtol,
                             f"model.{k}")

    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert set(sa.keys()) == set(sb.keys()), "optimizer state keys differ"
    for pid in sa:
        assert set(sa[pid].keys()) == set(sb[pid].keys())
        for k in sa[pid]:
            va, vb = sa[pid][k], sb[pid][k]
            if torch.is_tensor(va):
                if va.is_floating_point():
                    _assert_close_tensor(va, vb, atol * 10, rtol,
                                         f"optimizer.{pid}.{k}")
                else:
                    assert torch.equal(va.cpu(), vb.cpu()), \
                        f"optimizer.{pid}.{k} differs"
            elif isinstance(va, float):
                assert abs(va - vb) <= atol * 10 + rtol * abs(va), \
                    f"optimizer.{pid}.{k} differs"
            else:
                assert va == vb, f"optimizer.{pid}.{k} differs"

    _compare_scaler(a["scaler"], b["scaler"], atol * 10, rtol)

    ra, rb = a["rng"], b["rng"]
    assert ra["python"]["state"] == rb["python"]["state"]
    assert ra["numpy"]["keys"] == rb["numpy"]["keys"]
    assert torch.equal(ra["torch_cpu"].cpu().to(torch.uint8),
                       rb["torch_cpu"].cpu().to(torch.uint8))
    ca, cb = ra.get("torch_cuda") or [], rb.get("torch_cuda") or []
    assert len(ca) > 0, "CUDA RNG state is empty in checkpoint"
    assert len(ca) == len(cb), "CUDA RNG device count differs"
    for x, y in zip(ca, cb):
        assert torch.equal(x.detach().cpu().to(torch.uint8),
                           y.detach().cpu().to(torch.uint8)), \
            "CUDA RNG state differs"


@unittest.skipUnless(CUDA_AVAILABLE, GPU_SKIP_REASON)
class TrainerGpuResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="techcore_d06_")
        cls.train_bin = os.path.join(cls.tmp, "train.bin")
        cls.sft_tok = os.path.join(cls.tmp, "sft_tokens.bin")
        cls.sft_mask = os.path.join(cls.tmp, "sft_mask.bin")
        cls.val_tok = os.path.join(cls.tmp, "sft_val_tokens.bin")
        cls.val_mask = os.path.join(cls.tmp, "sft_val_mask.bin")
        _write_tokens(cls.train_bin, 65536, seed=11)
        _write_tokens(cls.sft_tok, 16384, seed=21, mask_path=cls.sft_mask)
        _write_tokens(cls.val_tok, 4096, seed=22, mask_path=cls.val_mask)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cuda_amp_continuous_vs_resume(self):
        out_cont = os.path.join(self.tmp, "gpu_cont")
        out_int = os.path.join(self.tmp, "gpu_int")
        data_args = ["--train-bin", self.train_bin]

        r = _run(_base_args("pretrain", "micro", data_args, out_cont, 12, 5))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("device=cuda", r.stdout)
        self.assertIn("amp=True", r.stdout)
        ck_cont = _load_ckpt(os.path.join(out_cont, "checkpoint.pt"))
        self.assertTrue(ck_cont["use_cuda"])
        self.assertTrue(ck_cont["use_amp"])
        self.assertTrue(ck_cont["rng"].get("torch_cuda"))
        self.assertIsNotNone(ck_cont.get("scaler"))
        self.assertIn("scale", ck_cont["scaler"])

        args_int = _base_args("pretrain", "micro", data_args, out_int, 12, 5)
        ck_path = os.path.join(out_int, "checkpoint.pt")
        interrupted_step, _ = _interrupt_when_checkpoint(args_int, ck_path, 12)
        self.assertIsNotNone(interrupted_step,
                             "could not interrupt GPU run at a save boundary")
        self.assertLess(interrupted_step, 12)

        resume_args = _base_args("pretrain", "micro", data_args, out_int, 12, 5)
        resume_args += ["--resume", out_int]
        r2 = _run(resume_args)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("resumed from", r2.stdout)
        self.assertIn(f"at step {interrupted_step}", r2.stdout)

        ck_res = _load_ckpt(os.path.join(out_int, "checkpoint.pt"))
        _compare_amp_ckpt(ck_cont, ck_res)
        self.assertTrue(os.path.isfile(os.path.join(out_int, "model.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(out_int, "config.json")))

    def test_cuda_sft_init_from_and_resume(self):
        # Pretrain micro on CUDA to export init weights for SFT.
        out_pre = os.path.join(self.tmp, "gpu_pre")
        r = _run(_base_args("pretrain", "micro",
                            ["--train-bin", self.train_bin], out_pre, 2, 1))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(out_pre, "model.safetensors")))

        sft_data = ["--sft-tokens-bin", self.sft_tok,
                    "--sft-mask-bin", self.sft_mask]
        val_args = ["--val-sft-tokens-bin", self.val_tok,
                    "--val-sft-mask-bin", self.val_mask, "--eval-every", "1"]

        out_cont = os.path.join(self.tmp, "gpu_sft_cont")
        args_cont = _base_args("sft", "micro", sft_data, out_cont, 4, 1)
        args_cont += val_args + ["--init-from", out_pre]
        r = _run(args_cont)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("initialized weights from", r.stdout)
        ck_cont = _load_ckpt(os.path.join(out_cont, "checkpoint.pt"))
        self.assertEqual(ck_cont["mode"], "sft")
        self.assertEqual(int(ck_cont["step"]), 4)
        self.assertTrue(ck_cont["use_cuda"])
        self.assertTrue(ck_cont["use_amp"])

        out_int = os.path.join(self.tmp, "gpu_sft_int")
        args_int = _base_args("sft", "micro", sft_data, out_int, 4, 1)
        args_int += val_args + ["--init-from", out_pre]
        ck_path = os.path.join(out_int, "checkpoint.pt")
        interrupted_step, _ = _interrupt_when_checkpoint(args_int, ck_path, 4)
        self.assertIsNotNone(interrupted_step,
                             "could not interrupt SFT GPU run")
        self.assertLess(interrupted_step, 4)

        resume_args = _base_args("sft", "micro", sft_data, out_int, 4, 1)
        resume_args += val_args + ["--resume", out_int]
        r2 = _run(resume_args)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("resumed from", r2.stdout)
        self.assertIn(f"at step {interrupted_step}", r2.stdout)
        ck_res = _load_ckpt(os.path.join(out_int, "checkpoint.pt"))
        _compare_amp_ckpt(ck_cont, ck_res)

        for out_dir in (out_cont, out_int):
            vm_path = os.path.join(out_dir, "val_metrics.jsonl")
            self.assertTrue(os.path.isfile(vm_path), vm_path)
            with open(vm_path, encoding="utf-8") as f:
                records = [json.loads(l) for l in f if l.strip()]
            self.assertEqual([int(x["step"]) for x in records], [1, 2, 3, 4])
            for rec in records:
                self.assertEqual(rec["mode"], "sft")
                self.assertTrue(np.isfinite(rec["val_loss"]))
                self.assertGreater(rec["target_tokens"], 0)

    def test_50m_amp_smoke_no_oom(self):
        out50 = os.path.join(self.tmp, "gpu_50m_smoke")
        args = _base_args(
            "pretrain", "50m", ["--train-bin", self.train_bin], out50,
            max_steps=20, save_every=10, seq_len=512, batch_size=2,
            grad_accum=1,
        )
        r = _run(args, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("out of memory", (r.stdout + r.stderr).lower())
        self.assertIn("config=50m", r.stdout)
        self.assertIn("device=cuda", r.stdout)
        self.assertIn("amp=True", r.stdout)
        self.assertIn("step 20/20", r.stdout)
        ck = _load_ckpt(os.path.join(out50, "checkpoint.pt"))
        self.assertEqual(int(ck["step"]), 20)
        self.assertTrue(ck["use_cuda"])
        self.assertTrue(ck["use_amp"])
        self.assertIsNotNone(ck.get("scaler"))
        self.assertTrue(ck["rng"].get("torch_cuda"))
        self.assertTrue(os.path.isfile(os.path.join(out50, "model.safetensors")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
