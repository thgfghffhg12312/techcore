#!/usr/bin/env python3
"""CPU tests for training speed/memory optimizations (chunked LM head+CE,
native GQA, DDP no_sync wiring, analytic memory budget).

GPU-only checks (peak CUDA memory / fused AdamW / multi-GPU no_sync) are
honestly skipped when CUDA is unavailable.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, "trainer", "train.py")
BUDGET = os.path.join(ROOT, "trainer", "memory_budget.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load("techcore_train_eff", TRAINER)
budget = _load("techcore_memory_budget", BUDGET)


def _write_tokens(path, n, seed=11, mask_path=None):
    rng = np.random.default_rng(seed)
    arr = rng.integers(1, 32000, size=n, dtype=np.uint16)
    arr.tofile(path)
    if mask_path:
        mask = (np.arange(n) % 3 != 0).astype(np.uint8)
        mask.tofile(mask_path)


class ChunkedLmHeadCETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.cfg = dict(train.CONFIGS["micro"])
        self.model = train.TechCoreLM(self.cfg)
        self.tokens = torch.randint(1, 32000, (2, 29))
        self.targets = torch.randint(1, 32000, (2, 29))
        self.targets[:, :4] = -100  # SFT-style ignored prompt tokens

    def test_forward_hidden_matches_forward(self):
        h = self.model.forward_hidden(self.tokens)
        self.assertEqual(tuple(h.shape), (2, 29, self.cfg["d_model"]))
        self.assertTrue(torch.equal(self.model.lm_head(h), self.model(self.tokens)))

    def test_chunked_ce_matches_full_loss_and_gradients(self):
        h = self.model.forward_hidden(self.tokens)
        ref_loss = F.cross_entropy(
            self.model(self.tokens).reshape(-1, train.VOCAB_SIZE),
            self.targets.reshape(-1),
            ignore_index=-100,
        )
        self.model.zero_grad(set_to_none=True)
        ref_loss.backward()
        ref_grads = {k: p.grad.clone() for k, p in self.model.named_parameters()}

        for chunk in (0, 1, 7, 29, 512):
            other = train.TechCoreLM(self.cfg)
            other.load_state_dict(self.model.state_dict())
            other.zero_grad(set_to_none=True)
            h_other = other.forward_hidden(self.tokens)
            loss = train.chunked_lm_head_ce(other, h_other, self.targets, chunk)
            loss.backward()
            self.assertAlmostEqual(loss.item(), ref_loss.item(), places=5)
            for k, p in other.named_parameters():
                self.assertTrue(
                    torch.allclose(p.grad, ref_grads[k], atol=2e-6, rtol=2e-6),
                    f"grad mismatch for {k} at chunk={chunk}",
                )

    def test_native_gqa_parity(self):
        if not train._SDPA_SUPPORTS_GQA:
            self.skipTest("torch SDPA lacks enable_gqa")
        a = train.TechCoreLM(self.cfg, native_gqa=False)
        b = train.TechCoreLM(self.cfg, native_gqa=True)
        b.load_state_dict(a.state_dict())
        a.eval()
        b.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(a(self.tokens), b(self.tokens), atol=1e-5, rtol=1e-5))

    def test_chunked_eval_loss_parity(self):
        out_full = os.path.join(tempfile.mkdtemp(prefix="tc_eval_full_"), "out")
        out_chunk = os.path.join(tempfile.mkdtemp(prefix="tc_eval_chunk_"), "out")
        try:
            val_bin = os.path.join(os.path.dirname(out_full), "val.bin")
            _write_tokens(val_bin, 2048, seed=23)
            base = [
                TRAINER, "--mode", "pretrain", "--config", "micro",
                "--seq-len", "32", "--batch-size", "2", "--grad-accum", "1",
                "--max-steps", "1", "--threads", "1", "--log-every", "1",
                "--save-every", "0", "--eval-every", "1",
                "--train-bin", val_bin, "--val-train-bin", val_bin,
            ]
            for out, chunk in ((out_full, "0"), (out_chunk, "7")):
                r = subprocess.run(
                    [sys.executable] + base + ["--lm-chunk-size", chunk, "--out", out],
                    cwd=ROOT, capture_output=True, text=True, timeout=180,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(os.path.join(out_full, "val_metrics.jsonl"), encoding="utf-8") as f:
                a = json.loads(f.read().strip())
            with open(os.path.join(out_chunk, "val_metrics.jsonl"), encoding="utf-8") as f:
                b = json.loads(f.read().strip())
            self.assertEqual(a["target_tokens"], b["target_tokens"])
            self.assertAlmostEqual(a["val_loss"], b["val_loss"], places=5)
        finally:
            shutil.rmtree(os.path.dirname(out_full), ignore_errors=True)
            shutil.rmtree(os.path.dirname(out_chunk), ignore_errors=True)


class TrainerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tc_eff_int_")
        cls.train_bin = os.path.join(cls.tmp, "train.bin")
        cls.sft_tok = os.path.join(cls.tmp, "sft_tokens.bin")
        cls.sft_mask = os.path.join(cls.tmp, "sft_mask.bin")
        _write_tokens(cls.train_bin, 4096, seed=31)
        _write_tokens(cls.sft_tok, 4096, seed=32, mask_path=cls.sft_mask)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run(self, extra):
        cmd = [
            sys.executable, TRAINER, "--mode", "pretrain", "--config", "micro",
            "--seq-len", "32", "--batch-size", "2", "--grad-accum", "2",
            "--max-steps", "3", "--lr", "0.001", "--threads", "1",
            "--log-every", "1", "--save-every", "0",
            "--train-bin", self.train_bin, "--out", os.path.join(self.tmp, "out"),
        ] + extra
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    def test_cli_chunked_vs_full_and_resume_with_changed_chunk(self):
        out_full = os.path.join(self.tmp, "out_full")
        out_chunk = os.path.join(self.tmp, "out_chunk")
        common = ["--seed", "7", "--warmup", "2"]
        for out, cs in ((out_full, "0"), (out_chunk, "7")):
            r = subprocess.run(
                [sys.executable, TRAINER, "--mode", "pretrain", "--config", "micro",
                 "--seq-len", "32", "--batch-size", "2", "--grad-accum", "2",
                 "--max-steps", "3", "--lr", "0.001", "--threads", "1",
                 "--log-every", "1", "--save-every", "0", "--train-bin", self.train_bin,
                 "--out", out, "--lm-chunk-size", cs] + common,
                cwd=ROOT, capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a = torch.load(os.path.join(out_full, "checkpoint.pt"), map_location="cpu", weights_only=True)
        b = torch.load(os.path.join(out_chunk, "checkpoint.pt"), map_location="cpu", weights_only=True)
        self.assertEqual(a["step"], b["step"])
        for k in a["model"]:
            # Chunked reduction changes fp32 accumulation order by ~1e-6.
            self.assertTrue(torch.allclose(a["model"][k], b["model"][k], atol=1e-5, rtol=1e-5), k)

        # Changing only an allowed optimization arg must not invalidate resume.
        out_res = os.path.join(self.tmp, "out_res")
        base_res = [
            sys.executable, TRAINER, "--mode", "pretrain", "--config", "micro",
            "--seq-len", "32", "--batch-size", "2", "--grad-accum", "2",
            "--max-steps", "5", "--lr", "0.001", "--threads", "1",
            "--log-every", "1", "--save-every", "3", "--train-bin", self.train_bin,
            "--out", out_res, "--lm-chunk-size", "7",
        ] + common
        r1 = subprocess.run(base_res, cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        # Simulate interruption at the step-3 checkpoint (final save rotated it).
        shutil.copyfile(
            os.path.join(out_res, "checkpoint.prev.pt"),
            os.path.join(out_res, "checkpoint.pt"),
        )
        r2 = subprocess.run(
            base_res[:base_res.index("--lm-chunk-size")]
            + ["--resume", out_res, "--lm-chunk-size", "0"]
            + base_res[base_res.index("--lm-chunk-size") + 2:],
            cwd=ROOT, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("allowed args changed: resume, lm_chunk_size", r2.stdout)
        self.assertIn("at step 3", r2.stdout)

    def test_sft_mode_chunked(self):
        r = subprocess.run(
            [sys.executable, TRAINER, "--mode", "sft", "--config", "micro",
             "--seq-len", "32", "--batch-size", "2", "--grad-accum", "1",
             "--max-steps", "2", "--threads", "1", "--log-every", "1",
             "--save-every", "0", "--lm-chunk-size", "5",
             "--sft-tokens-bin", self.sft_tok, "--sft-mask-bin", self.sft_mask,
             "--out", os.path.join(self.tmp, "out_sft")],
            cwd=ROOT, capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("loss", r.stdout)


class MemoryBudgetTests(unittest.TestCase):
    def test_exact_param_counts(self):
        self.assertEqual(budget.param_count(budget.CONFIGS["micro"]), 4_489_856)
        self.assertEqual(budget.param_count(budget.CONFIGS["50m"]), 39_330_304)
        self.assertEqual(budget.param_count(budget.CONFIGS["600m"]), 586_747_392)
        for name, cfg in budget.CONFIGS.items():
            if name.endswith("*"):
                # Estimated scaling configs (1.5B/9B): analytic count only,
                # instantiating a 9B model here would exhaust host RAM.
                continue
            self.assertEqual(budget.param_count(cfg),
                             sum(p.numel() for p in train.TechCoreLM(cfg).parameters()), name)

    def test_chunking_reduces_logits_peak(self):
        full = budget.logits_peak_bytes(2048)
        chunk = budget.logits_peak_bytes(2048, chunk_size=512)
        self.assertEqual(full, 2048 * train.VOCAB_SIZE * 12)
        self.assertEqual(chunk, 512 * train.VOCAB_SIZE * 12)
        self.assertEqual(full / chunk, 4.0)
        self.assertEqual(budget.logits_peak_bytes(256, chunk_size=512), full * 256 / 2048)

    def test_estimate_and_recommend(self):
        est = budget.estimate("50m", seq_len=2048, batch_size=4, lm_chunk_size=512)
        self.assertLess(est["logits_with_chunk_gb"], est["logits_full_gb"])
        self.assertTrue(est["fits_vram"] is None)
        tight = budget.recommend("600m", seq_len=4096, batch_size=1, vram_gb=14)
        self.assertTrue(any(f.startswith("--lm-chunk-size") for f in tight["flags"]))
        self.assertIn("--grad-checkpoint", tight["flags"])

    def test_scaling_configs_param_counts(self):
        # 1.5B / 9B target configs (estimated, defined by memory_budget only).
        self.assertEqual(budget.param_count(budget.CONFIGS["1.5b*"]), 1_510_082_560)
        self.assertEqual(budget.param_count(budget.CONFIGS["9b*"]), 9_194_311_680)

    def test_ddp_state_is_the_15b_9b_bottleneck(self):
        for name, expected_state in (("1.5b*", 22.5), ("9b*", 137.01)):
            est = budget.estimate(name, seq_len=4096, batch_size=1, world_size=8,
                                  sharding="ddp")
            self.assertAlmostEqual(est["state_gb"], expected_state, places=1, msg=name)
        # Full shard (ZeRO-3) divides the replicated state by world size.
        fsdp = budget.estimate("9b*", seq_len=4096, batch_size=1, world_size=8,
                               sharding="fsdp")
        self.assertAlmostEqual(fsdp["state_gb"], 137.01 / 8, places=1)
        self.assertLess(fsdp["estimated_peak_gb"], 40)
        # CPU-RAM offload moves the shard off the GPU (never to NVMe per-step).
        off = budget.estimate("9b*", seq_len=4096, batch_size=1, world_size=8,
                              sharding="fsdp-cpu-offload")
        self.assertEqual(off["state_gb"], 0)
        self.assertAlmostEqual(off["cpu_offload_ram_gb"], 137.01 / 8, places=1)
        self.assertLess(off["estimated_peak_gb"], fsdp["estimated_peak_gb"])

    def test_recommend_esccales_to_fsdp_when_state_does_not_fit(self):
        # 1.5B on 8x16GB: FSDP alone is enough.
        rec = budget.recommend("1.5b*", seq_len=4096, batch_size=1, world_size=8,
                               vram_gb=16)
        self.assertIn("--fsdp", rec["flags"])
        self.assertNotIn("--fsdp-cpu-offload", rec["flags"])
        # 9B on 8x16GB: needs CPU-RAM offload of optimizer shards.
        rec9 = budget.recommend("9b*", seq_len=4096, batch_size=1, world_size=8,
                                vram_gb=16)
        self.assertIn("--fsdp", rec9["flags"])
        self.assertIn("--fsdp-cpu-offload", rec9["flags"])
        self.assertTrue(rec9["feasible"])
        self.assertTrue(any("NVMe" in n or "CPU RAM" in n for n in rec9["notes"]))
        # Single GPU cannot hold 1.5B state at all -> explicit refusal.
        solo = budget.recommend("1.5b*", seq_len=4096, batch_size=1, world_size=1,
                                vram_gb=16)
        self.assertFalse(solo["feasible"])
        self.assertIn("--fsdp", solo["flags"][0])


class ForwardTargetsTests(unittest.TestCase):
    """model(x, y, ...) loss path (used through DDP/FSDP wrappers) parity."""

    def setUp(self):
        torch.manual_seed(17)
        self.model = train.TechCoreLM(train.CONFIGS["micro"])
        self.tokens = torch.randint(1, 32000, (2, 29))
        self.targets = torch.randint(1, 32000, (2, 29))
        self.targets[:, :4] = -100

    def test_forward_targets_matches_chunked_helpers_and_full_ce(self):
        m = self.model
        h = m.forward_hidden(self.tokens)
        ref_mean = train.chunked_lm_head_ce(m, h, self.targets, 7)
        ref_sum = train.chunked_lm_head_ce_sum(m, h, self.targets, 7)
        self.assertTrue(torch.allclose(
            m(self.tokens, self.targets, 7), ref_mean, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(
            m(self.tokens, self.targets, 7, reduction="sum"), ref_sum,
            atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(
            m(self.tokens, self.targets, 0), ref_mean, atol=1e-6, rtol=1e-6))
        full = F.cross_entropy(
            m(self.tokens).reshape(-1, train.VOCAB_SIZE),
            self.targets.reshape(-1), ignore_index=-100,
        )
        self.assertAlmostEqual(float(ref_mean), float(full), places=5)

    def test_forward_targets_logits_path_unchanged(self):
        self.assertTrue(torch.equal(
            self.model(self.tokens), self.model.lm_head(self.model.forward_hidden(self.tokens))
        ))


class FsdpStructuralTests(unittest.TestCase):
    """FSDP plumbing testable without a GPU (torch FSDP has no CPU path)."""

    def _args(self):
        from unittest import mock
        with mock.patch("sys.argv", [
            "train.py", "--mode", "pretrain", "--config", "micro",
            "--seq-len", "32", "--batch-size", "2", "--grad-accum", "2",
            "--max-steps", "5", "--threads", "1", "--out", "/tmp/tc_fsdp_args",
        ]):
            return train.parse_args()

    def _meta(self, args, step=3):
        return {
            "format_version": train.CHECKPOINT_FORMAT_VERSION,
            "format": "fsdp",
            "world_size": 2,
            "mode": args.mode,
            "model": None,
            "optimizer": None,
            "scaler": {},
            "step": step,
            "config": dict(train.CONFIGS["micro"]),
            "args": dict(vars(args)),
            "warmup": 2,
            "use_cuda": False,
            "use_amp": False,
            "rng": {"torch_cpu": torch.get_rng_state()},
            "sampler": {"pos": 4},
            "data": {"kind": "pretrain", "tokens": 4096},
        }

    def test_meta_validator_accepts_valid_and_changed_allowed_args(self):
        args = self._args()
        meta = self._meta(args)
        train.validate_fsdp_checkpoint_meta(
            meta, args, dict(train.CONFIGS["micro"]), 2, False, False
        )
        meta["args"]["lm_chunk_size"] = 0  # allowed change
        train.validate_fsdp_checkpoint_meta(
            meta, args, dict(train.CONFIGS["micro"]), 2, False, False
        )

    def test_meta_validator_rejects_corruption(self):
        args = self._args()
        meta = self._meta(args)
        with self.assertRaisesRegex(RuntimeError, "incompatible with resume args"):
            meta["args"]["batch_size"] = 9
            train.validate_fsdp_checkpoint_meta(
                meta, args, dict(train.CONFIGS["micro"]), 2, False, False
            )
        meta = self._meta(args)
        meta["format"] = "legacy-single-file"
        with self.assertRaisesRegex(RuntimeError, "not an FSDP checkpoint"):
            train.validate_fsdp_checkpoint_meta(
                meta, args, dict(train.CONFIGS["micro"]), 2, False, False
            )
        meta = self._meta(args)
        meta["config"] = dict(train.CONFIGS["50m"])
        with self.assertRaisesRegex(RuntimeError, "config mismatch"):
            train.validate_fsdp_checkpoint_meta(
                meta, args, dict(train.CONFIGS["micro"]), 2, False, False
            )
        meta = self._meta(args)
        meta["use_amp"] = True
        with self.assertRaisesRegex(RuntimeError, "AMP mismatch"):
            train.validate_fsdp_checkpoint_meta(
                meta, args, dict(train.CONFIGS["micro"]), 2, False, False
            )

    def test_fsdp_flags_degrade_gracefully_on_cpu(self):
        tmp = tempfile.mkdtemp(prefix="tc_fsdp_cpu_")
        val_bin = os.path.join(tmp, "train.bin")
        _write_tokens(val_bin, 4096, seed=61)
        out = os.path.join(tmp, "out")
        try:
            r = subprocess.run(
                [sys.executable, TRAINER, "--mode", "pretrain", "--config", "micro",
                 "--seq-len", "32", "--batch-size", "2", "--grad-accum", "1",
                 "--max-steps", "2", "--threads", "1", "--log-every", "1",
                 "--save-every", "0", "--train-bin", val_bin, "--out", out,
                 "--seed", "7", "--warmup", "2",
                 "--fsdp", "--fsdp-sharding", "full", "--fsdp-cpu-offload"],
                cwd=ROOT, capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[warn] --fsdp requires CUDA GPUs", r.stdout)
            self.assertIn("done: steps 0->2", r.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DdpNoSyncTests(unittest.TestCase):
    def test_no_sync_defers_reduction_and_synchronizes_rank_diff_grads(self):
        """Rank-offset data + comm-hook counting: no_sync must (a) keep grads
        synchronized across ranks despite different per-rank batches and
        (b) perform exactly ONE bucket all-reduce per optimizer step."""
        torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
        if not os.path.isfile(torchrun):
            self.skipTest("torchrun not available")
        script = os.path.join(tempfile.mkdtemp(prefix="tc_ddp_"), "check.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(
                "import contextlib, importlib.util, torch, torch.distributed as dist\n"
                f"spec = importlib.util.spec_from_file_location('train', {TRAINER!r})\n"
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                "dist.init_process_group('gloo')\n"
                "ws, rank = dist.get_world_size(), dist.get_rank()\n"
                "torch.manual_seed(7)\n"
                "model = m.TechCoreLM(m.CONFIGS['micro'])\n"
                "ddp = torch.nn.parallel.DistributedDataParallel(\n"
                "    model, gradient_as_bucket_view=True)\n"
                "calls = []\n"
                "def counting_hook(state, bucket):\n"
                "    calls.append(1)\n"
                "    t = bucket.buffer()\n"
                "    dist.all_reduce(t)\n"
                "    fut = torch.futures.Future()\n"
                "    fut.set_result(t)\n"
                "    return fut\n"
                "ddp.register_comm_hook(state=None, hook=counting_hook)\n"
                "opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)\n"
                "# Rank-offset tokens: without all-reduce the grads MUST differ.\n"
                "base_x = torch.randint(1, 30000, (2, 16))\n"
                "x = base_x + rank * 13\n"
                "y = torch.randint(1, 32000, (2, 16))\n"
                "# Calibrate buckets-per-backward (DDP rebuilds buckets after\n"
                "# the first backward, so warm up once, then measure).\n"
                "opt.zero_grad(set_to_none=True)\n"
                "loss = ddp(x, y, lm_chunk_size=7)\n"
                "(loss / 3).backward()\n"
                "calls.clear()\n"
                "opt.zero_grad(set_to_none=True)\n"
                "loss = ddp(x, y, lm_chunk_size=7)\n"
                "(loss / 3).backward()\n"
                "buckets = len(calls)\n"
                "# Step: grad_accum=3 with no_sync on the first two microbatches.\n"
                "calls.clear()\n"
                "opt.zero_grad(set_to_none=True)\n"
                "for micro in range(3):\n"
                "    with (ddp.no_sync() if micro < 2 else contextlib.nullcontext()):\n"
                "        loss = ddp(x, y, lm_chunk_size=7)\n"
                "        (loss / 3).backward()\n"
                "t = model.layers[0].wq.weight.grad\n"
                "g = [torch.zeros_like(t) for _ in range(ws)]\n"
                "dist.all_gather(g, t)\n"
                "assert all(torch.equal(g[0], gi) for gi in g), 'grads not synchronized'\n"
                "assert len(calls) == buckets, (\n"
                "    f'no_sync step must reduce {buckets} buckets once, got {len(calls)}')\n"
                "# Without no_sync every microbatch reduces: 3x the buckets.\n"
                "calls.clear()\n"
                "opt.zero_grad(set_to_none=True)\n"
                "for micro in range(3):\n"
                "    loss = ddp(x, y, lm_chunk_size=7)\n"
                "    (loss / 3).backward()\n"
                "assert len(calls) == 3 * buckets, (\n"
                "    f'expected {3 * buckets} all-reduces without no_sync, got {len(calls)}')\n"
                "if rank == 0: print('DDP_NOSYNC_OK')\n"
                "dist.destroy_process_group()\n"
            )
        try:
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            r = subprocess.run(
                [torchrun, "--nproc_per_node=2", "--master_addr=127.0.0.1",
                 "--master_port=29523", script],
                cwd=ROOT, capture_output=True, text=True, timeout=180, env=env,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("DDP_NOSYNC_OK", r.stdout)
        finally:
            shutil.rmtree(os.path.dirname(script), ignore_errors=True)


@unittest.skipUnless(
    torch.cuda.is_available() and os.path.isfile(
        os.path.join(os.path.dirname(sys.executable), "torchrun")
    ),
    "CUDA + torchrun required for 2-rank FSDP functional run",
)
class FsdpGpuTests(unittest.TestCase):
    """2-rank FSDP end-to-end: loss parity vs DDP, exact sharded resume, export.

    torch FSDP cannot execute on CPU, so these run only on the GPU machine
    (e.g. the TH-09 Kaggle benchmark host); they are skipped on CPU sandboxes.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tc_fsdp_gpu_")
        cls.train_bin = os.path.join(cls.tmp, "train.bin")
        _write_tokens(cls.train_bin, 8192, seed=51)
        cls.torchrun = os.path.join(os.path.dirname(sys.executable), "torchrun")
        cls.port = 29541

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _launch(self, out, extra, steps, timeout=600):
        cmd = [
            self.torchrun, "--nproc_per_node=2", "--master_addr=127.0.0.1",
            "--master_port", str(self.port), TRAINER,
            "--mode", "pretrain", "--config", "micro", "--seq-len", "32",
            "--batch-size", "2", "--grad-accum", "2", "--max-steps", str(steps),
            "--lr", "0.001", "--threads", "1", "--log-every", "1",
            "--save-every", "0", "--train-bin", self.train_bin,
            "--out", out, "--seed", "7", "--warmup", "2",
        ] + extra
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r

    @staticmethod
    def _losses(stdout):
        out = []
        for line in stdout.splitlines():
            if line.startswith("step ") and " loss " in line:
                out.append((int(line.split()[1].split("/")[0]), float(line.split("|")[1].split()[1])))
        return out

    def test_fsdp_loss_parity_with_ddp_and_sharded_checkpoint(self):
        out_ddp = os.path.join(self.tmp, "out_ddp")
        out_fsdp = os.path.join(self.tmp, "out_fsdp")
        r_ddp = self._launch(out_ddp, ["--lm-chunk-size", "7"], steps=4)
        r_fsdp = self._launch(out_fsdp, ["--lm-chunk-size", "7", "--fsdp"], steps=4)
        ddp_losses = self._losses(r_ddp.stdout)
        fsdp_losses = self._losses(r_fsdp.stdout)
        self.assertEqual([s for s, _ in ddp_losses], [1, 2, 3, 4])
        self.assertEqual(len(fsdp_losses), 4)
        for (s, ld), (_, lf) in zip(ddp_losses, fsdp_losses):
            self.assertAlmostEqual(ld, lf, delta=2e-3, msg=f"step {s}")
        # Sharded checkpoint layout + exported artifacts exist.
        self.assertTrue(os.path.isdir(os.path.join(out_fsdp, "fsdp_shards")))
        self.assertTrue(os.path.isfile(os.path.join(out_fsdp, "checkpoint.pt")))
        st_path = os.path.join(out_fsdp, "model.safetensors")
        self.assertTrue(os.path.isfile(st_path))
        from safetensors.torch import load_file
        sd = load_file(st_path)
        self.assertIn("embed_tokens.weight", sd)
        self.assertIn("lm_head.weight", sd)
        self.assertTrue(torch.equal(sd["embed_tokens.weight"], sd["lm_head.weight"]))

    def test_fsdp_resume_continues_exactly(self):
        out_cont = os.path.join(self.tmp, "out_cont")
        out_res = os.path.join(self.tmp, "out_res")
        r_cont = self._launch(out_cont, ["--fsdp"], steps=6)
        # Interrupted run: mid-training checkpoints at steps 2 and 4.
        self._launch(out_res, ["--fsdp", "--save-every", "2"], steps=6)
        # Simulate a crash after step 4: restore the rotated previous checkpoint.
        ckpt = os.path.join(out_res, "checkpoint.pt")
        prev = os.path.join(out_res, "checkpoint.prev.pt")
        shutil.copyfile(prev, ckpt)
        shards_prev = os.path.join(out_res, "fsdp_shards.prev")
        if os.path.isdir(shards_prev):
            shutil.rmtree(os.path.join(out_res, "fsdp_shards"))
            shutil.copytree(shards_prev, os.path.join(out_res, "fsdp_shards"))
        # Resume to the same max_steps; chunk size change must stay allowed.
        resumed = self._launch(
            out_res, ["--fsdp", "--resume", out_res, "--lm-chunk-size", "0"],
            steps=6,
        )
        self.assertIn("resumed from", resumed.stdout)
        self.assertIn("at step 4", resumed.stdout)
        cont = dict(self._losses(r_cont.stdout))
        res = dict(self._losses(resumed.stdout))
        for s in (5, 6):
            self.assertAlmostEqual(cont[s], res[s], delta=2e-3, msg=f"step {s}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for peak VRAM check")
class CudaMemoryTests(unittest.TestCase):
    def test_chunked_reduces_peak_allocated_vram(self):
        torch.cuda.reset_peak_memory_stats()
        m = train.TechCoreLM(train.CONFIGS["50m"]).cuda()
        x = torch.randint(1, 32000, (1, 2048), device="cuda")
        y = torch.randint(1, 32000, (1, 2048), device="cuda")
        h = m.forward_hidden(x)
        loss_full = train.chunked_lm_head_ce(m, h, y, 0, use_amp=True)
        loss_full.backward()
        peak_full = torch.cuda.max_memory_allocated()
        del loss_full
        m.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        h = m.forward_hidden(x)
        loss_chunk = train.chunked_lm_head_ce(m, h, y, 256, use_amp=True)
        loss_chunk.backward()
        peak_chunk = torch.cuda.max_memory_allocated()
        self.assertAlmostEqual(loss_full.item(), loss_chunk.item(), places=3)
        self.assertLess(peak_chunk, peak_full)


if __name__ == "__main__":
    unittest.main()
