# -*- coding: utf-8 -*-
"""Tests for v3/sft_batcher_v3.py and the opt-in --v3-manifest trainer path.

Covers fixed-window SFT batching (conversation-aware packed windows, target
masking, last-column ignore, deterministic epoch order, rank sharding, JSON
state save/load/resume), fail-closed manifest loading via ``check_split`` and
the opt-in trainer integration (checkpoint data metadata, exact interrupted
resume, resume rejections, validation metrics, legacy isolation).

All data is synthetic in temporary directories; no real training is started
and legacy V2/production files are never touched.
"""

import contextlib
import copy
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
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from v3.build_dataset_v3 import VOCAB_SIZE, build_v3_dataset  # noqa: E402
from v3.sft_batcher_v3 import (  # noqa: E402
    STATE_FORMAT,
    FixedWindowEvalBatcher,
    SftWindowBatcher,
    V3ManifestError,
    fixed_window_batch,
    load_v3_dataset_manifest,
    load_v3_split,
)

BATCHER_VERSION = SftWindowBatcher.VERSION

TRAINER = os.path.join(ROOT, "trainer", "train.py")
TS = "2026-01-01T00:00:00Z"


def _load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reuse the synthetic V3 builder fixture from tests/test_v3_dataset_builder.py
# (read-only helper; importing the module does not run its tests).
BH = _load_module_from_path(
    "tc_builder_test_helpers",
    os.path.join(ROOT, "tests", "test_v3_dataset_builder.py"),
)

WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
    "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
    "oscar", "papa", "quebec", "romeo", "sierra", "tango",
]


def _sft_records(n=14):
    recs = []
    for i in range(n):
        order = WORDS[i:] + WORDS[:i]
        q = f"Question {i} " + " ".join(order[:4])
        a = "Answer explains " + " ".join(order[1:11])
        recs.append(
            BH._sft(str(i + 1), [BH._u(q), BH._a(a)],
                    lang=("ru" if i % 2 == 0 else "en"))
        )
    return recs


def _build_fixture(root):
    fx = BH._Fixture(root, sft=_sft_records())
    res = build_v3_dataset(fx.args(seq_len=64, val_fraction=0.2), now_utc=TS)
    return fx, res


def _write_window_bins(dirpath, num_windows, seq_len, seed=1, name="b"):
    """Write valid per-window synthetic V3 bins.

    Token 0 of window ``w`` encodes ``w + 1`` so tests can recover the window
    order from a batch.  Mask is 0 at window start and 1 everywhere else
    (including the last column, to verify the batcher always ignores it).
    """
    rng = np.random.default_rng(seed)
    tokens = rng.integers(100, 30000, size=(num_windows, seq_len), dtype=np.uint16)
    tokens[:, 0] = np.arange(1, num_windows + 1, dtype=np.uint16)
    mask = np.ones((num_windows, seq_len), dtype=np.uint8)
    mask[:, 0] = 0
    tp = os.path.join(dirpath, f"{name}_tokens.bin")
    mp = os.path.join(dirpath, f"{name}_mask.bin")
    tokens.reshape(-1).tofile(tp)
    mask.reshape(-1).tofile(mp)
    return tp, mp, tokens, mask


def _write_raw_bins(dirpath, name, tokens, mask):
    tp = os.path.join(dirpath, f"{name}_tokens.bin")
    mp = os.path.join(dirpath, f"{name}_mask.bin")
    np.asarray(tokens, dtype=np.uint16).tofile(tp)
    np.asarray(mask, dtype=np.uint8).tofile(mp)
    return tp, mp


def _write_legacy_bins(tok_path, mask_path, n, seed=11):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(1, 32000, size=n, dtype=np.uint16)
    mask = (np.arange(n) % 2 == 1).astype(np.uint8)
    tokens.tofile(tok_path)
    mask.tofile(mask_path)


def _expect_v3_error(tc, code, fn, *args, **kwargs):
    with tc.assertRaises(V3ManifestError) as cm:
        fn(*args, **kwargs)
    tc.assertEqual(cm.exception.code, code, msg=str(cm.exception))
    return cm.exception


def _run_subprocess(args, timeout=240):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable] + list(args),
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout, env=env,
    )


def _alter_manifest_created_utc(root, new_ts="2030-01-01T00:00:00Z"):
    """Change only manifest.created_utc and re-seal manifest_id.

    created_utc is excluded from manifest_core_sha256, so ledger binding stays
    valid; manifest_id changes, giving a distinct but fully valid manifest.
    """
    mp = Path(root) / "data" / "splits" / "v3" / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["created_utc"] = new_ts
    m.pop("manifest_id", None)
    m["manifest_id"] = BH.sha256_json(m)
    BH._write_pretty_json(mp, m)
    return mp


def _trainer_base_args(
    mode, out_dir, manifest=None, root=None, *, seq_len=64, batch_size=2,
    grad_accum=2, max_steps=10, save_every=2, eval_every=2, seed=7,
    lr="0.001", weight_decay="0.01", warmup=2, threads=1,
):
    args = [
        TRAINER, "--mode", mode, "--config", "micro",
        "--seq-len", str(seq_len), "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum), "--max-steps", str(max_steps),
        "--lr", str(lr), "--weight-decay", str(weight_decay),
        "--warmup", str(warmup), "--save-every", str(save_every),
        "--eval-every", str(eval_every), "--seed", str(seed),
        "--threads", str(threads), "--log-every", "1", "--device", "cpu",
        "--out", str(out_dir),
    ]
    if manifest is not None:
        args += ["--v3-manifest", str(manifest), "--v3-root", str(root)]
    return args


_TRAINER_MOD = None


def _get_trainer_module():
    global _TRAINER_MOD
    if _TRAINER_MOD is None:
        _TRAINER_MOD = _load_module_from_path("tc_trainer_v3_test_mod", TRAINER)
    return _TRAINER_MOD


def _call_trainer_main(argv):
    """Run trainer main() in-process with patched sys.argv (returns stdout)."""
    mod = _get_trainer_module()
    old_argv = sys.argv
    out_buf, err_buf = io.StringIO(), io.StringIO()
    sys.argv = ["trainer/train.py"] + list(argv)
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            mod.main()
    finally:
        sys.argv = old_argv
    return out_buf.getvalue(), err_buf.getvalue()


def _compare_checkpoints(tc, a, b):
    tc.assertEqual(a["format_version"], 2)
    tc.assertEqual(b["format_version"], 2)
    tc.assertEqual(int(a["step"]), int(b["step"]))
    tc.assertEqual(set(a["model"]), set(b["model"]))
    for k in a["model"]:
        tc.assertTrue(
            torch.equal(a["model"][k], b["model"][k]),
            f"model tensor differs after resume: {k}",
        )
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    tc.assertEqual(set(sa), set(sb), "optimizer step keys differ")
    for pid in sa:
        tc.assertEqual(set(sa[pid]), set(sb[pid]))
        for k in sa[pid]:
            va, vb = sa[pid][k], sb[pid][k]
            if torch.is_tensor(va):
                tc.assertTrue(torch.equal(va, vb), f"optimizer tensor differs: {pid}.{k}")
            else:
                tc.assertEqual(va, vb, f"optimizer value differs: {pid}.{k}")
    tc.assertEqual(a.get("scaler"), b.get("scaler"), "scaler state differs")
    tc.assertEqual(a.get("data"), b.get("data"), "data metadata differs")
    tc.assertEqual(a.get("sampler"), b.get("sampler"), "sampler state differs")
    ra, rb = a["rng"], b["rng"]
    tc.assertEqual(ra["python"]["version"], rb["python"]["version"])
    tc.assertEqual(ra["python"]["state"], rb["python"]["state"])
    tc.assertEqual(ra["python"]["gauss"], rb["python"]["gauss"])
    for key in ("name", "keys", "pos", "has_gauss", "cached_gaussian"):
        tc.assertEqual(ra["numpy"][key], rb["numpy"][key], f"numpy rng {key} differs")
    tc.assertTrue(
        torch.equal(ra["torch_cpu"].cpu().to(torch.uint8),
                    rb["torch_cpu"].cpu().to(torch.uint8)),
        "torch CPU rng differs",
    )


# ---------------------------------------------------------------------------
# Fixed-window batch construction + deterministic evaluator
# ---------------------------------------------------------------------------

class TestFixedWindowBatchAndEval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="v3_winbatch_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fixed_window_batch_masks_and_last_column(self):
        tokens = np.array([10, 11, 12, 13, 20, 21, 22, 23], dtype=np.uint16)
        mask = np.array([0, 1, 0, 1, 0, 1, 1, 0], dtype=np.uint8)
        xs, ys = fixed_window_batch(tokens, mask, [0, 1], 4)
        self.assertEqual(xs.dtype, np.int64)
        self.assertEqual(ys.dtype, np.int64)
        np.testing.assert_array_equal(xs, [[10, 11, 12, 13], [20, 21, 22, 23]])
        np.testing.assert_array_equal(ys, [[11, -100, 13, -100], [21, 22, -100, -100]])

        # Custom ignore_index and a mask=1 at the last column: last target is
        # still ignore_index (no token from the next window/row is used).
        tokens2 = np.array([5, 6, 7, 8, 9, 10, 11, 12], dtype=np.uint16)
        mask2 = np.array([0, 1, 0, 1, 0, 1, 1, 1], dtype=np.uint8)
        xs2, ys2 = fixed_window_batch(tokens2, mask2, [0, 1], 4, ignore_index=-1)
        np.testing.assert_array_equal(ys2, [[6, -1, 8, -1], [10, 11, 12, -1]])
        with self.assertRaises(IndexError):
            fixed_window_batch(tokens2, mask2, [2], 4)

    def test_eval_batcher_sequential_partial_batch_and_errors(self):
        tp, mp, tokens, _mask = _write_window_bins(self.tmp, 5, 8, seed=3, name="ev")
        vb = FixedWindowEvalBatcher(tp, mp, 8, 2, ignore_index=-100)
        batches = []
        while True:
            batch = vb.next_batch()
            if batch is None:
                break
            batches.append(batch)
        self.assertIsNone(vb.next_batch())
        self.assertEqual([len(x) for x, _ in batches], [2, 2, 1])
        all_x = torch.cat([x for x, _ in batches], dim=0)
        all_y = torch.cat([y for _, y in batches], dim=0)
        np.testing.assert_array_equal(all_x[:, 0].numpy(), [1, 2, 3, 4, 5])
        flat = tokens.reshape(-1)
        # Compare against the real bins via fixed_window_batch for every window.
        for w in range(5):
            ex, ey = fixed_window_batch(flat, vb.mask, [w], 8, -100)
            np.testing.assert_array_equal(all_x[w].numpy(), ex[0])
            np.testing.assert_array_equal(all_y[w].numpy(), ey[0])
            self.assertTrue(int(all_y[w, -1]) == -100)

        # Fail-closed constructor validation.
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(tp, mp, 1, 2)
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(tp, mp, 8, 0)
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(tp, mp, 8, 2, ignore_index=0)
        bad_t, bad_m = _write_raw_bins(self.tmp, "badlen", np.ones(16, dtype=np.uint16), np.zeros(8, dtype=np.uint8))
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(bad_t, bad_m, 8, 2)
        bad_t, bad_m = _write_raw_bins(self.tmp, "nonmult", np.ones(10, dtype=np.uint16), np.zeros(10, dtype=np.uint8))
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(bad_t, bad_m, 8, 2)
        bad_tok = np.zeros(16, dtype=np.uint16)
        bad_tok[3] = VOCAB_SIZE
        bad_t, bad_m = _write_raw_bins(self.tmp, "badtok", bad_tok, np.zeros(16, dtype=np.uint8))
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(bad_t, bad_m, 8, 2)
        bad_mask = np.zeros(16, dtype=np.uint8)
        bad_mask[5] = 2
        bad_t, bad_m = _write_raw_bins(self.tmp, "badmask", np.ones(16, dtype=np.uint16), bad_mask)
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(bad_t, bad_m, 8, 2)
        start_mask = np.zeros(16, dtype=np.uint8)
        start_mask[8] = 1
        bad_t, bad_m = _write_raw_bins(self.tmp, "startmask", np.ones(16, dtype=np.uint16), start_mask)
        with self.assertRaises(ValueError):
            FixedWindowEvalBatcher(bad_t, bad_m, 8, 2)


# ---------------------------------------------------------------------------
# SftWindowBatcher mechanics
# ---------------------------------------------------------------------------

class TestSftWindowBatcherMechanics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="v3_sftbatcher_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bins(self, num_windows, seq_len=8, seed=1, name="b"):
        tp, mp, tokens, mask = _write_window_bins(self.tmp, num_windows, seq_len, seed=seed, name=name)
        return tp, mp, tokens, mask

    def _batcher(self, num_windows, *, seq_len=8, batch_size=2, seed=5,
                 rank=0, world_size=1, bins_seed=1, name=None):
        name = name or f"n{num_windows}_s{seq_len}_{bins_seed}"
        tp, mp, tokens, _mask = self._bins(num_windows, seq_len, seed=bins_seed, name=name)
        b = SftWindowBatcher(
            tp, mp, seq_len, batch_size, seed,
            rank=rank, world_size=world_size, ignore_index=-100,
        )
        return b, tp, mp, tokens

    def _assert_batch_matches(self, x, y, tokens, seq_len):
        """x rows are exact windows; y matches fixed_window_batch semantics."""
        for row in range(x.shape[0]):
            idx = int(x[row, 0].item()) - 1
            exp_x = tokens[idx]
            np.testing.assert_array_equal(x[row].numpy(), exp_x.astype(np.int64))
            exp_y = np.full(seq_len, -100, dtype=np.int64)
            mask_row = np.ones(seq_len, dtype=np.uint8)
            mask_row[0] = 0
            for j in range(seq_len - 1):
                if mask_row[j + 1] == 1:
                    exp_y[j] = int(exp_x[j + 1])
            np.testing.assert_array_equal(y[row].numpy(), exp_y)
            self.assertEqual(int(y[row, -1]), -100)

    def test_epoch_order_crossing_and_determinism(self):
        b1, _tp, _mp, tokens = self._batcher(5, seq_len=8, batch_size=2, seed=11)
        b2, _tp2, _mp2, _ = self._batcher(5, seq_len=8, batch_size=2, seed=11, name="b2")
        seq1, seq2 = [], []
        batches1 = []
        for _ in range(5):  # 10 windows = 2 full epochs
            x1, y1 = b1.next_batch()
            x2, y2 = b2.next_batch()
            self._assert_batch_matches(x1, y1, tokens, 8)
            self.assertTrue(torch.equal(x1, x2) and torch.equal(y1, y2))
            batches1.append((x1.clone(), y1.clone()))
            seq1.extend((x1[:, 0].numpy() - 1).tolist())
            seq2.extend((x2[:, 0].numpy() - 1).tolist())
        perm0 = np.random.default_rng([11, 0]).permutation(5).tolist()
        perm1 = np.random.default_rng([11, 1]).permutation(5).tolist()
        self.assertEqual(perm0, np.random.default_rng([11, 0]).permutation(5).tolist())
        self.assertEqual(seq1, perm0 + perm1)
        self.assertEqual(seq1, seq2)
        # Same seed but the first epoch is a real shuffle, not identity.
        self.assertNotEqual(perm0, list(range(5)))

        b3, _tp3, _mp3, _ = self._batcher(5, seq_len=8, batch_size=2, seed=12, name="b3")
        first3 = b3.next_batch()[0]
        self.assertFalse(torch.equal(first3, batches1[0][0]))

    def test_rank_sharding_disjoint_equal_and_cross_epoch(self):
        num_windows, seq_len, batch_size, seed = 7, 8, 2, 5
        b0, _t0, _m0, tokens = self._batcher(num_windows, seq_len=seq_len, batch_size=batch_size, seed=seed, rank=0, world_size=2)
        b1, _t1, _m1, _ = self._batcher(num_windows, seq_len=seq_len, batch_size=batch_size, seed=seed, rank=1, world_size=2, name="r1")
        self.assertEqual(b0.windows_per_epoch, 3)
        self.assertEqual(b1.windows_per_epoch, 3)
        seq0, seq1 = [], []
        for _ in range(4):  # 8 items per rank => epoch0 + epoch1 + 2 items of epoch2
            x0, y0 = b0.next_batch()
            x1, y1 = b1.next_batch()
            self._assert_batch_matches(x0, y0, tokens, seq_len)
            self._assert_batch_matches(x1, y1, tokens, seq_len)
            seq0.extend((x0[:, 0].numpy() - 1).tolist())
            seq1.extend((x1[:, 0].numpy() - 1).tolist())
        perms = [np.random.default_rng([seed, e]).permutation(num_windows) for e in range(3)]
        exp0 = perms[0][0::2][:3].tolist() + perms[1][0::2][:3].tolist() + perms[2][0::2][:3][:2].tolist()
        exp1 = perms[0][1::2][:3].tolist() + perms[1][1::2][:3].tolist() + perms[2][1::2][:3][:2].tolist()
        self.assertEqual(seq0, exp0)
        self.assertEqual(seq1, exp1)
        self.assertFalse(set(seq0[:3]) & set(seq1[:3]))
        self.assertTrue(set(seq0[:3]) | set(seq1[:3]) <= set(perms[0].tolist()))

    def test_state_restore_exact_mid_epoch_and_across_epoch(self):
        b1, tp, mp, tokens = self._batcher(5, seq_len=8, batch_size=2, seed=11, name="src")
        b1.next_batch()
        b1.next_batch()  # cursor=4 of 5 windows; next batch crosses epoch boundary
        state = b1.state_dict()
        self.assertEqual(state["format"], STATE_FORMAT)
        self.assertEqual(state["epoch"], 0)
        self.assertEqual(state["cursor"], 4)
        # JSON-compatible and weights_only-safe.
        roundtrip = json.loads(json.dumps(state))
        self.assertEqual(roundtrip, state)
        tmp_ck = os.path.join(self.tmp, "batcher_state.pt")
        torch.save({"sampler": state}, tmp_ck)
        loaded = torch.load(tmp_ck, map_location="cpu", weights_only=True)
        self.assertEqual(loaded["sampler"], state)

        expected = [b1.next_batch() for _ in range(4)]
        b2 = SftWindowBatcher(tp, mp, 8, 2, seed=11, rank=0, world_size=1)
        # Different seed initially, then restored from the serialized state.
        b2.load_state_dict(loaded["sampler"])
        for ex, ey in expected:
            gx, gy = b2.next_batch()
            self.assertTrue(torch.equal(ex, gx))
            self.assertTrue(torch.equal(ey, gy))
        # Also verify a state saved mid-epoch after crossing into epoch 1.
        b1.next_batch()
        mid = b1.state_dict()
        self.assertGreaterEqual(mid["epoch"], 1)
        b3 = SftWindowBatcher(tp, mp, 8, 2, seed=11, rank=0, world_size=1)
        b3.load_state_dict(mid)
        self.assertTrue(torch.equal(b1.next_batch()[0], b3.next_batch()[0]))

    def test_distributed_rank_state_restore_is_rank_agnostic(self):
        num_windows, seq_len, batch_size, seed = 7, 8, 2, 9
        b_r0, _t0, _m0, _ = self._batcher(num_windows, seq_len=seq_len, batch_size=batch_size, seed=seed, rank=0, world_size=2, name="ddp0")
        b_r1_ref, tp, mp, _ = self._batcher(num_windows, seq_len=seq_len, batch_size=batch_size, seed=seed, rank=1, world_size=2, name="ddp1")
        b_r0.next_batch()
        state_r0 = b_r0.state_dict()
        self.assertEqual(state_r0["rank"], 0)
        b_r1_ref.next_batch()
        exp = b_r1_ref.next_batch()
        # Simulate DDP resume: rank 1 restores state written by rank 0.
        b_r1_new = SftWindowBatcher(tp, mp, seq_len, batch_size, seed=seed, rank=1, world_size=2)
        b_r1_new.load_state_dict(state_r0)
        got = b_r1_new.next_batch()
        self.assertTrue(torch.equal(exp[0], got[0]))
        self.assertTrue(torch.equal(exp[1], got[1]))

    def test_state_validation_rejects_mismatch(self):
        b, _tp, _mp, _ = self._batcher(5, seq_len=8, batch_size=2, seed=3, name="val")
        b.next_batch()
        good = b.state_dict()
        with self.assertRaises(RuntimeError):
            b.load_state_dict([])
        for key, value in (
            ("version", "wrong"),
            ("format", "wrong"),
            ("seed", 999),
            ("world_size", 2),
            ("batch_size", 1),
            ("seq_len", 4),
            ("num_windows", 99),
            ("n_windows", 99),
            ("windows_per_epoch", 99),
            ("shuffle", False),
            ("ignore_index", -1),
            ("tokens_sha256", "0" * 64),
            ("mask_sha256", "0" * 64),
            ("epoch", -1),
            ("cursor", 99),
            ("order_sha256", "0" * 64),
            ("batches_seen", -1),
            ("windows_seen_total", "x"),
        ):
            bad = copy.deepcopy(good)
            bad[key] = value
            with self.assertRaises(RuntimeError, msg=f"state key {key} accepted {value!r}"):
                b.load_state_dict(bad)

    def test_coverage_meta_and_shuffle_false_validation_mode(self):
        b, tp, mp, tokens = self._batcher(5, seq_len=8, batch_size=2, seed=11, name="cov")
        c0 = b.coverage()
        for key in ("epoch", "cursor", "batches_seen", "windows_seen_total",
                    "epochs_completed"):
            self.assertEqual(c0[key], 0, key)
        self.assertEqual(c0["shard_size"], 5)
        self.assertEqual(c0["epochs_covered"], 0.0)
        for _ in range(3):  # 6 windows = 1.2 epochs of 5 windows
            b.next_batch()
        c1 = b.coverage()
        self.assertEqual(c1["epoch"], 1)
        self.assertEqual(c1["cursor"], 1)
        self.assertEqual(c1["shard_size"], 5)
        self.assertEqual(c1["batches_seen"], 3)
        self.assertEqual(c1["windows_seen_total"], 6)
        self.assertEqual(c1["epochs_completed"], 1)
        self.assertAlmostEqual(c1["epochs_covered"], 6 / 5)
        # Blueprint formula: steps * batch_size * grad_accum * world_size / n_windows
        # for 1 rank: 6 * 1 * 1 * 1 / 5 == windows_seen_total / n_windows.
        state = b.state_dict()
        self.assertEqual(state["version"], BATCHER_VERSION)
        self.assertEqual(state["n_windows"], 5)
        self.assertEqual(state["batches_seen"], 3)
        self.assertEqual(state["windows_seen_total"], 6)
        self.assertEqual(len(state["order_sha256"]), 64)

        meta = b.meta()
        self.assertEqual(meta["kind"], "sft_v3_windows")
        self.assertEqual(meta["batcher_version"], BATCHER_VERSION)
        self.assertEqual(meta["split_version"], "v3")
        self.assertEqual(meta["seq_len"], 8)
        self.assertEqual(meta["n_windows"], 5)
        self.assertEqual(meta["shuffle"], "epoch_permutation_v1")
        self.assertEqual(meta["tokens_sha256"], state["tokens_sha256"])
        self.assertEqual(meta["mask_sha256"], state["mask_sha256"])
        blob = json.dumps(meta, sort_keys=True)
        self.assertNotIn(self.tmp, blob)
        self.assertNotIn("tokens_path", meta)
        self.assertNotIn("mask_path", meta)

        # shuffle=False: sequential all windows, deterministic batches, None at end.
        vb = SftWindowBatcher(tp, mp, 8, 2, 0, n_windows=5, shuffle=False)
        meta_v = vb.meta()
        self.assertEqual(meta_v["shuffle"], "sequential")
        self.assertNotIn("manifest_id", meta_v)
        got = []
        sizes = []
        while True:
            batch = vb.next_batch()
            if batch is None:
                break
            x, y = batch
            sizes.append(int(x.shape[0]))
            self._assert_batch_matches(x, y, tokens, 8)
            got.extend((x[:, 0].numpy() - 1).tolist())
        self.assertEqual(got, [0, 1, 2, 3, 4])
        self.assertEqual(sizes, [2, 2, 1])
        self.assertIsNone(vb.next_batch())
        cv = vb.coverage()
        self.assertEqual(cv["epochs_completed"], 1)
        self.assertAlmostEqual(cv["epochs_covered"], 1.0)
        self.assertEqual(cv["windows_seen_total"], 5)
        vstate = vb.state_dict()
        self.assertFalse(vstate["shuffle"])
        self.assertEqual(vstate["epoch"], 0)
        self.assertEqual(vstate["cursor"], 5)
        vb2 = SftWindowBatcher(tp, mp, 8, 2, 0, n_windows=5, shuffle=False)
        vb2.load_state_dict(json.loads(json.dumps(vstate)))
        self.assertIsNone(vb2.next_batch())
        # State saved mid-validation resumes the remaining sequential windows.
        vb_mid = SftWindowBatcher(tp, mp, 8, 2, 0, n_windows=5, shuffle=False)
        first = vb_mid.next_batch()
        mid_state = vb_mid.state_dict()
        vb_rest = SftWindowBatcher(tp, mp, 8, 2, 0, n_windows=5, shuffle=False)
        vb_rest.load_state_dict(mid_state)
        second = vb_rest.next_batch()
        vb_all = SftWindowBatcher(tp, mp, 8, 2, 0, n_windows=5, shuffle=False)
        self.assertTrue(torch.equal(first[0], vb_all.next_batch()[0]))
        self.assertTrue(torch.equal(second[0], vb_all.next_batch()[0]))

        # Blueprint alias delegates to load_v3_split.
        self.assertTrue(callable(load_v3_dataset_manifest))

    def test_constructor_fail_closed_validation(self):
        tp, mp, _tokens, mask = self._bins(5, 8, seed=2, name="ok")
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 1, 2, seed=1)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 0, seed=1)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=-1)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, rank=-1)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, world_size=0)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, rank=1, world_size=1)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, rank=0, world_size=6)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, ignore_index=0)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, n_windows=99)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, n_windows=True)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, mp, 8, 2, seed=1, shuffle="yes")

        # tokens/mask length mismatch
        tm = os.path.join(self.tmp, "short_mask.bin")
        np.zeros(8, dtype=np.uint8).tofile(tm)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tp, tm, 8, 2, seed=1)
        # non-multiple of seq_len
        t10, m10 = _write_raw_bins(self.tmp, "nonmult", np.ones(10, dtype=np.uint16), np.zeros(10, dtype=np.uint8))
        with self.assertRaises(ValueError):
            SftWindowBatcher(t10, m10, 8, 2, seed=1)
        # empty files
        te = os.path.join(self.tmp, "empty_t.bin")
        me = os.path.join(self.tmp, "empty_m.bin")
        open(te, "wb").close()
        open(me, "wb").close()
        with self.assertRaises(ValueError):
            SftWindowBatcher(te, me, 8, 2, seed=1)
        # token id >= VOCAB_SIZE
        tok = np.ones(16, dtype=np.uint16)
        tok[4] = VOCAB_SIZE
        msk = np.ones(16, dtype=np.uint8)
        msk[0] = msk[8] = 0
        tbad, mbad = _write_raw_bins(self.tmp, "tokrange", tok, msk)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tbad, mbad, 8, 2, seed=1)
        # mask value > 1
        tok = np.ones(16, dtype=np.uint16)
        msk = np.ones(16, dtype=np.uint8)
        msk[0] = msk[8] = 0
        msk[3] = 2
        tbad, mbad = _write_raw_bins(self.tmp, "maskval", tok, msk)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tbad, mbad, 8, 2, seed=1)
        # window start mask nonzero
        tok = np.ones(16, dtype=np.uint16)
        msk = np.ones(16, dtype=np.uint8)
        msk[0] = 0
        msk[8] = 1
        tbad, mbad = _write_raw_bins(self.tmp, "start1", tok, msk)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tbad, mbad, 8, 2, seed=1)
        # window without any assistant targets
        tok = np.ones(16, dtype=np.uint16)
        msk = np.ones(16, dtype=np.uint8)
        msk[0] = msk[8:] = 0
        tbad, mbad = _write_raw_bins(self.tmp, "emptywin", tok, msk)
        with self.assertRaises(ValueError):
            SftWindowBatcher(tbad, mbad, 8, 2, seed=1)


# ---------------------------------------------------------------------------
# Manifest loader (fail-closed via build_dataset_v3.check_split)
# ---------------------------------------------------------------------------

class TestLoadV3Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="v3_loader_tests_"))
        cls.fx, cls.res = _build_fixture(cls.tmp / "base")
        cls.manifest = cls.fx.split_dir / "manifest.json"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _clone(self, name):
        dst = self.tmp / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.fx.root, dst)
        return dst

    def test_valid_load_modes_metadata_and_relative_path(self):
        info = load_v3_split(self.manifest, root=self.fx.root, mode="sft", seq_len=64)
        self.assertEqual(info["mode"], "sft")
        self.assertEqual(info["seq_len_manifest"], 64)
        self.assertEqual(info["manifest_id"], self.res["manifest_id"])
        self.assertEqual(info["manifest_core_sha256"], self.res["manifest_core_sha256"])
        self.assertEqual(
            info["manifest_sha256"],
            hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
        )
        self.assertEqual(info["stats"]["sft_windows"], {"train": 12, "val": 2})
        meta = info["data_meta"]
        self.assertEqual(meta["kind"], "sft_v3")
        self.assertEqual(meta["split"], "train")
        self.assertEqual(meta["seq_len"], 64)
        self.assertEqual(meta["windows"], 12)
        self.assertEqual(meta["tokens"], 12 * 64)
        self.assertEqual(meta["mask"], 12 * 64)
        self.assertEqual(
            meta["tokens_sha256"],
            self.res["outputs"]["sft_train_tokens_bin"]["sha256"],
        )
        self.assertEqual(
            meta["mask_sha256"],
            self.res["outputs"]["sft_train_mask_bin"]["sha256"],
        )
        self.assertEqual(
            meta["window_index_sha256"],
            self.res["outputs"]["sft_windows_index_jsonl"]["sha256"],
        )
        self.assertEqual(meta["manifest_id"], self.res["manifest_id"])
        self.assertEqual(info["check_summary"]["status"], "CHECK_OK")
        for p in info["paths"].values():
            self.assertTrue(os.path.isfile(p), p)

        # Relative manifest path resolves against root; seq_len=None uses manifest seq_len.
        rel = load_v3_split("data/splits/v3/manifest.json", root=self.fx.root, mode="sft")
        self.assertEqual(rel["manifest_id"], info["manifest_id"])
        self.assertEqual(rel["data_meta"], meta)

        pre = load_v3_split(self.manifest, root=self.fx.root, mode="pretrain", seq_len=32)
        pre_meta = pre["data_meta"]
        self.assertEqual(pre_meta["kind"], "pretrain_v3")
        self.assertEqual(pre_meta["seq_len"], 32)
        self.assertEqual(pre_meta["tokens"], self.res["outputs"]["pretrain_train_bin"]["tokens"])
        self.assertEqual(
            pre_meta["pretrain_train_sha256"],
            self.res["outputs"]["pretrain_train_bin"]["sha256"],
        )
        self.assertEqual(pre["stats"]["pretrain"]["train"]["docs"], 3)
        self.assertEqual(pre["stats"]["pretrain"]["train"]["tokens"], 60)
        self.assertEqual(pre["stats"]["pretrain"]["val"]["tokens"], 21)
        self.assertEqual(pre["manifest_id"], self.res["manifest_id"])

        _expect_v3_error(self, "SEQ_LEN_MISMATCH", load_v3_split, self.manifest,
                         root=self.fx.root, mode="sft", seq_len=32)
        _expect_v3_error(self, "MODE_INVALID", load_v3_split, self.manifest,
                         root=self.fx.root, mode="eval")

    def test_fail_closed_corruption_and_guard_errors(self):
        # Missing manifest and manifest outside root (read-only on base fixture).
        _expect_v3_error(self, "MANIFEST_MISSING", load_v3_split,
                         self.tmp / "nope" / "manifest.json", root=self.fx.root, mode="sft")
        _expect_v3_error(self, "MANIFEST_OUTSIDE_ROOT", load_v3_split,
                         self.manifest, root=self.fx.proc_dir, mode="sft")

        def case(name, mutate, code, **load_kw):
            root = self._clone(f"case_{name}")
            mp, split_dir = mutate(root)
            root_arg = load_kw.pop("root_override", root)
            _expect_v3_error(self, code, load_v3_split, mp, root=root_arg, mode="sft", **load_kw)
            return root, mp, split_dir

        # Invalid JSON manifest.
        def m_bad_json(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            mp.write_text("{broken", encoding="utf-8")
            return mp, mp.parent
        case("bad_json", m_bad_json, "MANIFEST_INVALID_JSON")

        # Status tamper (checked before hashes).
        def m_status(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            BH._edit_json(mp, lambda m: m.__setitem__("status", "FROZEN"))
            return mp, mp.parent
        case("status", m_status, "STATUS_INVALID")

        # Core hash tamper (seed is in manifest_core_sha256).
        def m_core(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            BH._edit_json(mp, lambda m: m.__setitem__("seed", int(m["seed"]) + 1))
            return mp, mp.parent
        case("core", m_core, "MANIFEST_CORE_MISMATCH")

        # manifest_id tamper without core change (created_utc excluded from core).
        def m_id(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            BH._edit_json(mp, lambda m: m.__setitem__("created_utc", "2099-01-01T00:00:00Z"))
            return mp, mp.parent
        case("mid", m_id, "MANIFEST_ID_MISMATCH")

        # Output bin tamper.
        def m_out(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            p = root / "data" / "splits" / "v3" / "sft_train_tokens.bin"
            with open(p, "ab") as f:
                f.write(b"\x00")
            return mp, mp.parent
        case("output", m_out, "OUTPUT_SHA_MISMATCH")

        # Missing output file.
        def m_missing_out(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            (root / "data" / "splits" / "v3" / "sft_val_mask.bin").unlink()
            return mp, mp.parent
        case("missing_out", m_missing_out, "OUTPUT_SHA_MISMATCH")

        # Extra file in split dir.
        def m_extra(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            (mp.parent / "extra.txt").write_text("x", encoding="utf-8")
            return mp, mp.parent
        case("extra", m_extra, "UNEXPECTED_SPLIT_FILES")

        # Processed output tamper.
        def m_proc(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            p = root / "data" / "processed_v3" / "sft_v3.jsonl"
            with open(p, "ab") as f:
                f.write(b"\n")
            return mp, mp.parent
        case("proc", m_proc, "PROCESSED_SHA_MISMATCH")

        # Read-only input tamper (processed_v2 sft_raw.jsonl).
        def m_input(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            p = root / "data" / "processed_v2" / "sft_raw.jsonl"
            with open(p, "ab") as f:
                f.write(b"\n")
            return mp, mp.parent
        case("input", m_input, "INPUT_MISMATCH")

        # Approval ref missing, re-sealed manifest + ledger binding.
        def m_approval(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            def edit(m):
                del m["approval_refs"]["Q-SCOPE-01"]
            BH._edit_json(mp, edit)
            BH._reseal_split(root, mp.parent)
            return mp, mp.parent
        case("approval", m_approval, "APPROVAL_REFS_MISSING")

        # ShareAlike source field tamper, re-sealed (loader extra guard).
        def m_sharealike(root):
            mp = root / "data" / "splits" / "v3" / "manifest.json"
            def edit(m):
                m["sources"][0]["share_alike"] = "required"
            BH._edit_json(mp, edit)
            BH._reseal_split(root, mp.parent)
            return mp, mp.parent
        case("sharealike", m_sharealike, "SHARE_ALIKE_NOT_ALLOWED")

    def test_resealed_created_utc_is_valid_but_changes_manifest_identity(self):
        root = self._clone("created_utc")
        mp = _alter_manifest_created_utc(root)
        base = load_v3_split(self.manifest, root=self.fx.root, mode="sft", seq_len=64)
        alt = load_v3_split(mp, root=root, mode="sft", seq_len=64)
        self.assertNotEqual(alt["manifest_id"], base["manifest_id"])
        self.assertNotEqual(alt["manifest_sha256"], base["manifest_sha256"])
        self.assertEqual(alt["manifest_core_sha256"], base["manifest_core_sha256"])
        for k in ("kind", "split", "seq_len", "windows", "tokens", "mask",
                  "tokens_sha256", "mask_sha256"):
            self.assertEqual(alt["data_meta"][k], base["data_meta"][k], k)
        self.assertNotEqual(alt["data_meta"], base["data_meta"])


# ---------------------------------------------------------------------------
# Opt-in trainer integration
# ---------------------------------------------------------------------------

class TestV3TrainerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="v3_trainer_tests_"))
        cls.fx, cls.res = _build_fixture(cls.tmp / "base")
        cls.manifest = cls.fx.split_dir / "manifest.json"
        cls._cont_ready = False
        cls._cont_argv = None
        cls._cont_stdout = ""
        cls._cont_stderr = ""

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _sft_argv(self, out_dir, *, max_steps=10, save_every=2, eval_every=2,
                  seq_len=64, out_manifest=None, out_root=None):
        return _trainer_base_args(
            "sft", out_dir,
            out_manifest or self.manifest, out_root or self.fx.root,
            seq_len=seq_len, batch_size=2, grad_accum=2,
            max_steps=max_steps, save_every=save_every, eval_every=eval_every,
            seed=7, lr="0.001", weight_decay="0.01", warmup=2, threads=1,
        )

    def _ensure_continuous(self):
        cls = type(self)
        out_a = str(self.tmp / "out_sft_cont")
        ck_path = os.path.join(out_a, "checkpoint.pt")
        if not cls._cont_ready or not os.path.isfile(ck_path):
            if os.path.isdir(out_a):
                shutil.rmtree(out_a, ignore_errors=True)
            argv = self._sft_argv(out_a, max_steps=10, save_every=2, eval_every=2)
            r = _run_subprocess(argv)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            cls._cont_argv = argv
            cls._cont_stdout = r.stdout
            cls._cont_stderr = r.stderr
            cls._cont_ready = True
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        return out_a, ck, cls._cont_stdout

    def test_opt_in_sft_continuous_checkpoint_metadata_and_validation(self):
        out_a, ck, stdout = self._ensure_continuous()
        self.assertIn("v3 manifest", stdout)
        self.assertIn("fixed windows=12", stdout)
        self.assertIn("ignore_index=-100", stdout)
        self.assertEqual(int(ck["step"]), 10)
        self.assertEqual(ck["format_version"], 2)
        self.assertTrue(os.path.isfile(os.path.join(out_a, "checkpoint.prev.pt")))
        self.assertTrue(os.path.isfile(os.path.join(out_a, "model.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(out_a, "config.json")))

        info = load_v3_split(self.manifest, root=self.fx.root, mode="sft", seq_len=64)
        expected_meta = {
            "kind": "sft_v3_windows",
            "batcher_version": BATCHER_VERSION,
            "split_version": "v3",
            "seq_len": 64,
            "n_windows": 12,
            "tokens_sha256": info["data_meta"]["tokens_sha256"],
            "mask_sha256": info["data_meta"]["mask_sha256"],
            "shuffle": "epoch_permutation_v1",
            "manifest_id": info["manifest_id"],
            "manifest_core_sha256": info["manifest_core_sha256"],
            "manifest_sha256": info["manifest_sha256"],
            "split": "train",
            "window_index_sha256": info["data_meta"]["window_index_sha256"],
        }
        self.assertEqual(ck["data"], expected_meta)
        self.assertEqual(ck["args"]["v3_manifest"], str(self.manifest))
        self.assertEqual(ck["args"]["v3_root"], str(self.fx.root))
        sampler = ck["sampler"]
        self.assertEqual(sampler["format"], STATE_FORMAT)
        self.assertEqual(sampler["version"], BATCHER_VERSION)
        self.assertEqual(sampler["n_windows"], 12)
        self.assertTrue(sampler["shuffle"])
        self.assertEqual(sampler["batches_seen"], 20)
        self.assertEqual(sampler["windows_seen_total"], 40)
        self.assertEqual(sampler["tokens_sha256"], info["data_meta"]["tokens_sha256"])
        self.assertEqual(sampler["mask_sha256"], info["data_meta"]["mask_sha256"])
        self.assertEqual(sampler["world_size"], 1)
        self.assertEqual(sampler["rank"], 0)
        self.assertEqual(sampler["num_windows"], 12)
        self.assertEqual(sampler["windows_per_epoch"], 12)
        # 10 steps * batch 2 * grad_accum 2 = 40 windows consumed.
        consumed = 10 * 2 * 2
        self.assertEqual(sampler["epoch"], (consumed - 1) // 12)
        self.assertEqual(sampler["cursor"], (consumed - 1) % 12 + 1)

        # Fixed-window validation metrics: 2 val windows, batch 2 => 1 batch.
        vm_path = os.path.join(out_a, "val_metrics.jsonl")
        self.assertTrue(os.path.isfile(vm_path), stdout)
        with open(vm_path, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        self.assertEqual([int(r["step"]) for r in records], [2, 4, 6, 8, 10])
        for rec in records:
            self.assertEqual(rec["mode"], "sft")
            self.assertEqual(rec["seq_len"], 64)
            self.assertTrue(np.isfinite(rec["val_loss"]))
            self.assertGreater(rec["target_tokens"], 0)
            self.assertEqual(rec["windows"], 1)
            self.assertEqual(rec["val_bin_tokens"], 2 * 64)
            self.assertTrue(rec["window_aligned"])
            self.assertEqual(rec["manifest_id"], self.res["manifest_id"])
            self.assertEqual(
                rec["manifest_sha256"],
                hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            )
            self.assertAlmostEqual(
                rec["bits_per_token"], rec["val_loss"] / np.log(2.0), places=5,
            )

    def test_opt_in_sft_interrupted_resume_exact(self):
        out_a, ck_a, _stdout = self._ensure_continuous()
        out_b = str(self.tmp / "out_sft_interrupted")
        if os.path.isdir(out_b):
            shutil.rmtree(out_b, ignore_errors=True)
        argv = self._sft_argv(out_b, max_steps=10, save_every=2, eval_every=2)
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            [sys.executable] + argv, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", env=env,
        )
        ck_path = os.path.join(out_b, "checkpoint.pt")
        interrupted_step = None
        stdout = stderr = ""
        deadline = time.time() + 120
        try:
            while time.time() < deadline:
                if os.path.isfile(ck_path):
                    try:
                        c = torch.load(ck_path, map_location="cpu", weights_only=True)
                        st = int(c.get("step", 0))
                    except Exception:
                        st = None
                    if st is not None and 0 < st < 10:
                        interrupted_step = st
                        if proc.poll() is None:
                            proc.terminate()
                        break
                if proc.poll() is not None:
                    break
                time.sleep(0.003)
        finally:
            try:
                stdout, stderr = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate(timeout=30)
        self.assertIsNotNone(
            interrupted_step,
            f"could not interrupt at a mid-run save boundary\nstdout:\n{stdout}\nstderr:\n{stderr}",
        )
        self.assertEqual(interrupted_step % 2, 0)
        self.assertLess(interrupted_step, 10)

        resume_argv = argv + ["--resume", out_b]
        r2 = _run_subprocess(resume_argv)
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        self.assertIn("resumed from", r2.stdout)
        self.assertIn(f"at step {interrupted_step}", r2.stdout)
        self.assertTrue(os.path.isfile(os.path.join(out_b, "model.safetensors")))
        ck_b = torch.load(
            os.path.join(out_b, "checkpoint.pt"),
            map_location="cpu", weights_only=True,
        )
        self.assertEqual(int(ck_b["step"]), 10)
        _compare_checkpoints(self, ck_a, ck_b)

    def test_opt_in_pretrain_v3_smoke_and_metadata(self):
        out_pre = str(self.tmp / "out_pre_v3")
        if os.path.isdir(out_pre):
            shutil.rmtree(out_pre, ignore_errors=True)
        argv = _trainer_base_args(
            "pretrain", out_pre, self.manifest, self.fx.root,
            seq_len=32, batch_size=2, grad_accum=1, max_steps=2,
            save_every=0, eval_every=0, seed=3, lr="0.001",
            weight_decay="0.01", warmup=1, threads=1,
        )
        r = _run_subprocess(argv)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("v3 manifest", r.stdout)
        self.assertNotIn("sft ignore_index", r.stdout)
        ck = torch.load(
            os.path.join(out_pre, "checkpoint.pt"),
            map_location="cpu", weights_only=True,
        )
        info = load_v3_split(self.manifest, root=self.fx.root, mode="pretrain", seq_len=32)
        self.assertEqual(int(ck["step"]), 2)
        self.assertEqual(ck["data"], info["data_meta"])
        self.assertEqual(ck["data"]["kind"], "pretrain_v3")
        self.assertEqual(ck["data"]["seq_len"], 32)
        self.assertEqual(ck["data"]["tokens"], 60)
        self.assertEqual(ck["data"]["manifest_id"], self.res["manifest_id"])
        self.assertIsInstance(ck["sampler"].get("rng_state"), str)
        self.assertEqual(ck["args"]["v3_manifest"], str(self.manifest))
        self.assertTrue(os.path.isfile(os.path.join(out_pre, "model.safetensors")))

    def test_resume_rejected_changed_manifest_seq_len_and_data(self):
        out_a, ck_a, _stdout = self._ensure_continuous()
        ck_path = os.path.join(out_a, "checkpoint.pt")
        sha_before = hashlib.sha256(Path(ck_path).read_bytes()).hexdigest()

        # --- changed manifest (valid re-sealed manifest, different manifest_id)
        clone = self.tmp / "clone_changed_manifest"
        if clone.exists():
            shutil.rmtree(clone)
        shutil.copytree(self.fx.root, clone)
        alt_mp = _alter_manifest_created_utc(clone)
        base_info = load_v3_split(self.manifest, root=self.fx.root, mode="sft", seq_len=64)
        alt_info = load_v3_split(alt_mp, root=clone, mode="sft", seq_len=64)
        self.assertNotEqual(base_info["data_meta"], alt_info["data_meta"])
        out_rej = str(self.tmp / "out_reject_manifest")
        if os.path.exists(out_rej):
            shutil.rmtree(out_rej)
        bad_argv = self._sft_argv(
            out_rej, max_steps=10, save_every=2, eval_every=2,
            out_manifest=alt_mp, out_root=clone,
        ) + ["--resume", out_a]
        with self.assertRaises(RuntimeError) as cm:
            _call_trainer_main(bad_argv[1:])
        self.assertIn("data metadata mismatch", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(out_rej, "checkpoint.pt")))
        self.assertEqual(
            hashlib.sha256(Path(ck_path).read_bytes()).hexdigest(), sha_before,
        )

        # --- changed seq_len (must equal manifest params.seq_len)
        out_rej2 = str(self.tmp / "out_reject_seqlen")
        bad_seq = self._sft_argv(
            out_rej2, max_steps=10, save_every=2, eval_every=2, seq_len=32,
        ) + ["--resume", out_a]
        with self.assertRaises(RuntimeError) as cm:
            _call_trainer_main(bad_seq[1:])
        self.assertIn("SEQ_LEN_MISMATCH", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(out_rej2, "checkpoint.pt")))

        # --- V3 checkpoint resumed with legacy bins (no --v3-manifest)
        leg_dir = self.tmp / "legacy_bins"
        leg_dir.mkdir(exist_ok=True)
        tok = str(leg_dir / "sft_tokens.bin")
        mask = str(leg_dir / "sft_mask.bin")
        _write_legacy_bins(tok, mask, 256, seed=99)
        out_rej3 = str(self.tmp / "out_reject_legacy_data")
        legacy_resume = _trainer_base_args(
            "sft", out_rej3, None, None, seq_len=64, batch_size=2, grad_accum=2,
            max_steps=10, save_every=2, eval_every=2, seed=7, lr="0.001",
            weight_decay="0.01", warmup=2, threads=1,
        ) + ["--sft-tokens-bin", tok, "--sft-mask-bin", mask, "--resume", out_a]
        with self.assertRaises(RuntimeError) as cm:
            _call_trainer_main(legacy_resume[1:])
        self.assertIn("data metadata mismatch", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(out_rej3, "checkpoint.pt")))

        # --- legacy checkpoint resumed with --v3-manifest (legacy SFT unchanged)
        out_legacy = str(self.tmp / "out_legacy_sft")
        if os.path.isdir(out_legacy):
            shutil.rmtree(out_legacy)
        legacy_run = _trainer_base_args(
            "sft", out_legacy, None, None, seq_len=64, batch_size=2, grad_accum=1,
            max_steps=1, save_every=0, eval_every=0, seed=7, lr="0.001",
            weight_decay="0.01", warmup=1, threads=1,
        ) + ["--sft-tokens-bin", tok, "--sft-mask-bin", mask]
        stdout, _stderr = _call_trainer_main(legacy_run[1:])
        self.assertIn("sft ignore_index=-100", stdout)
        legacy_ck = torch.load(
            os.path.join(out_legacy, "checkpoint.pt"),
            map_location="cpu", weights_only=True,
        )
        self.assertEqual(legacy_ck["data"], {"kind": "sft", "tokens": 256, "mask": 256})
        self.assertIsInstance(legacy_ck["sampler"].get("rng_state"), str)
        self.assertIsNone(legacy_ck["args"]["v3_manifest"])
        self.assertIsNone(legacy_ck["args"]["v3_root"])
        out_rej4 = str(self.tmp / "out_reject_v3_on_legacy_ckpt")
        v3_on_legacy = _trainer_base_args(
            "sft", out_rej4, self.manifest, self.fx.root, seq_len=64,
            batch_size=2, grad_accum=1, max_steps=1, save_every=0, eval_every=0,
            seed=7, lr="0.001", weight_decay="0.01", warmup=1, threads=1,
        ) + ["--resume", out_legacy]
        with self.assertRaises(RuntimeError) as cm:
            _call_trainer_main(v3_on_legacy[1:])
        self.assertIn("data metadata mismatch", str(cm.exception))
        self.assertFalse(os.path.exists(os.path.join(out_rej4, "checkpoint.pt")))

    def test_v3_manifest_rejects_legacy_bin_overrides(self):
        out_rej = str(self.tmp / "out_reject_conflict")
        if os.path.exists(out_rej):
            shutil.rmtree(out_rej)
        bad = self._sft_argv(out_rej) + ["--sft-tokens-bin", os.path.join(str(self.tmp), "x.bin")]
        with self.assertRaises(RuntimeError) as cm:
            _call_trainer_main(bad[1:])
        self.assertIn("cannot be combined with explicit legacy bin flags", str(cm.exception))
        self.assertIn("--sft-tokens-bin", str(cm.exception))
        self.assertFalse(os.path.exists(out_rej))


if __name__ == "__main__":
    unittest.main(verbosity=2)
