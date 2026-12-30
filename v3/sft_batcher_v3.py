#!/usr/bin/env python3
"""V3 fixed-window SFT batcher and fail-closed V3 split manifest loader.

V3 SFT bins are produced by ``v3/build_dataset_v3.py``:

* tokens: flat ``uint16`` array of fixed ``seq_len`` windows; each window holds
  whole ``full_dialog`` units (conversation-aware packing, explicit trailing
  padding ``token=0, mask=0``);
* mask:   flat ``uint8`` array of the same length; ``mask[i] == 1`` marks the
  assistant target token at position ``i`` (including the assistant EOS).

``SftWindowBatcher`` trains over the pre-packed windows without sliding across
window boundaries: inside a window the target at position ``j`` is
``tokens[j + 1]`` when ``mask[j + 1] == 1`` (else ``ignore_index``), and the
last column is always ``ignore_index``.  Epoch order is the deterministic
permutation ``np.random.default_rng([seed, epoch]).permutation(num_windows)``
sharded across ranks as ``order[rank::world_size]`` truncated to an equal
number of windows per rank so all ranks stay in lockstep.  The state is plain
JSON-compatible data (safe for ``torch.load(..., weights_only=True)``).

``load_v3_split`` delegates integrity verification to
``build_dataset_v3.check_split`` (full manifest/input/output/ledger check) and
returns resolved paths plus the data metadata stored in checkpoints.  Legacy
trainer paths are untouched: nothing here runs unless the caller opts in via
``--v3-manifest``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from v3.build_dataset_v3 import (
    OUTPUT_FILENAMES,
    PROJECT_ROOT,
    REQUIRED_OUTPUT_KEYS,
    VOCAB_SIZE,
    BuilderError,
    check_split,
    sha256_file,
)

STATE_FORMAT = "techcore.sft_window_batcher.state.v1"


class V3ManifestError(RuntimeError):
    """Fail-closed V3 manifest / data error with stable machine-readable code."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


# ---------------------------------------------------------------------------
# Manifest loading and verification
# ---------------------------------------------------------------------------

def _bad(code: str, message: str) -> None:
    raise V3ManifestError(code, message)


def _meta_manifest_fields(manifest: Dict[str, Any], manifest_sha: str) -> Dict[str, Any]:
    return {
        "manifest_id": manifest["manifest_id"],
        "manifest_core_sha256": manifest["manifest_core_sha256"],
        "manifest_sha256": manifest_sha,
    }


def load_v3_split(
    manifest_path: Any,
    *,
    root: Any = None,
    mode: str = "sft",
    seq_len: Optional[int] = None,
    verify_inputs: bool = True,
) -> Dict[str, Any]:
    """Verify a V3 split manifest and return resolved paths + checkpoint metadata.

    Integrity verification delegates to ``build_dataset_v3.check_split`` (the
    single fail-closed source of truth: manifest self hashes, builder
    fingerprint, allowlist / quarantine / licence / approval-refs guards,
    tokenizer + notice + input fingerprints, output and processed SHA-256,
    bin contents, index, TH-01 ledger and processed rows).  This loader adds
    mode-specific consistency: for SFT the requested ``seq_len`` must equal
    ``manifest.params.seq_len`` because windows are pre-packed.  Any drift
    raises ``V3ManifestError`` with the builder error code.
    """
    if mode not in ("sft", "pretrain"):
        _bad("MODE_INVALID", f"mode must be 'sft' or 'pretrain', got {mode!r}")
    root_p = Path(str(root)).resolve() if root is not None else Path(str(PROJECT_ROOT)).resolve()
    mp = Path(str(manifest_path))
    if not mp.is_absolute():
        mp = root_p / mp
    mp = mp.resolve()
    if not mp.is_file():
        _bad("MANIFEST_MISSING", f"V3 manifest not found: {mp}")
    try:
        mp.relative_to(root_p)
    except ValueError:
        _bad("MANIFEST_OUTSIDE_ROOT", f"V3 manifest {mp} must be inside root {root_p}")

    try:
        summary = check_split(mp, root=root_p, verify_inputs=bool(verify_inputs))
    except BuilderError as exc:
        raise V3ManifestError(exc.code, exc.message) from exc

    try:
        raw = mp.read_bytes()
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _bad("MANIFEST_INVALID_JSON", f"cannot read V3 manifest {mp}: {exc}")
    if not isinstance(manifest, dict):
        _bad("MANIFEST_INVALID", "V3 manifest must be a JSON object")

    for s in manifest.get("sources", []) if isinstance(manifest.get("sources"), list) else []:
        sa = s.get("share_alike") if isinstance(s, dict) else None
        if sa is True or (
            isinstance(sa, str)
            and sa.strip().lower() in {"true", "yes", "required", "conditional", "sa", "share-alike", "sharealike"}
        ):
            _bad("SHARE_ALIKE_NOT_ALLOWED", f"source {s.get('source_id')!r} is ShareAlike")

    outputs = manifest["outputs"]
    split_dir = mp.parent
    split_rel = split_dir.relative_to(root_p)
    prefix = "" if split_rel == Path(".") else split_rel.as_posix() + "/"
    paths: Dict[str, str] = {}
    for key in REQUIRED_OUTPUT_KEYS:
        expected = prefix + OUTPUT_FILENAMES[key]
        declared = outputs[key].get("path")
        if declared != expected:
            _bad("OUTPUT_PATH_INVALID", f"output {key!r}: path must be {expected!r}, got {declared!r}")
        paths[key] = str(split_dir / OUTPUT_FILENAMES[key])

    manifest_seq_len = int(manifest["params"]["seq_len"])
    manifest_sha = sha256_file(str(mp))
    base_meta = _meta_manifest_fields(manifest, manifest_sha)

    if mode == "sft":
        if seq_len is not None and (isinstance(seq_len, bool) or int(seq_len) != manifest_seq_len):
            _bad(
                "SEQ_LEN_MISMATCH",
                f"V3 SFT windows were packed with seq_len={manifest_seq_len}; "
                f"requested seq_len={seq_len} (pass --seq-len {manifest_seq_len})",
            )
        windows = {
            "train": int(summary["windows"]["train"]),
            "val": int(summary["windows"]["val"]),
        }
        if windows["train"] < 1:
            _bad("NO_TRAIN_WINDOWS", "V3 manifest has zero SFT train windows")
        train_tok = outputs["sft_train_tokens_bin"]
        train_mask = outputs["sft_train_mask_bin"]
        meta = dict(base_meta)
        meta.update({
            "kind": "sft_v3",
            "split": "train",
            "seq_len": manifest_seq_len,
            "windows": windows["train"],
            "tokens": int(train_tok["tokens"]),
            "mask": int(train_mask["tokens"]),
            "tokens_sha256": train_tok["sha256"],
            "mask_sha256": train_mask["sha256"],
            "window_index_sha256": outputs["sft_windows_index_jsonl"]["sha256"],
        })
        return {
            "manifest_path": str(mp),
            "manifest_sha256": manifest_sha,
            "manifest_id": manifest["manifest_id"],
            "manifest_core_sha256": manifest["manifest_core_sha256"],
            "root": str(root_p),
            "mode": mode,
            "seq_len_manifest": manifest_seq_len,
            "paths": paths,
            "stats": {"sft_windows": windows},
            "data_meta": meta,
            "check_summary": summary,
        }

    pre = summary["pretrain"]
    pre_stats = {
        split: {"tokens": int(pre[split]["tokens"]), "docs": int(pre[split]["docs"])}
        for split in ("train", "val")
    }
    if pre_stats["train"]["tokens"] < 2:
        _bad("NO_TRAIN_TOKENS", "V3 manifest has too few pretrain train tokens")
    train_ent = outputs["pretrain_train_bin"]
    meta = dict(base_meta)
    meta.update({
        "kind": "pretrain_v3",
        "split": "train",
        "seq_len": int(seq_len) if seq_len is not None else manifest_seq_len,
        "tokens": pre_stats["train"]["tokens"],
        "pretrain_train_sha256": train_ent["sha256"],
    })
    return {
        "manifest_path": str(mp),
        "manifest_sha256": manifest_sha,
        "manifest_id": manifest["manifest_id"],
        "manifest_core_sha256": manifest["manifest_core_sha256"],
        "root": str(root_p),
        "mode": mode,
        "seq_len_manifest": manifest_seq_len,
        "paths": paths,
        "stats": {"pretrain": pre_stats},
        "data_meta": meta,
        "check_summary": summary,
    }


# ---------------------------------------------------------------------------
# Fixed-window batch construction
# ---------------------------------------------------------------------------

def fixed_window_batch(
    tokens: Any,
    mask: Any,
    window_indices: Sequence[int],
    seq_len: int,
    ignore_index: int = -100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ``(x, y)`` int64 arrays for V3 fixed windows.

    Inputs and targets stay inside one window: for position ``j`` in
    ``[0, seq_len - 2]`` the target is ``tokens[j + 1]`` when
    ``mask[j + 1] == 1`` else ``ignore_index``; the last column is always
    ``ignore_index`` (so no token from the next window is ever predicted).
    """
    n = len(window_indices)
    xs = np.empty((n, seq_len), dtype=np.int64)
    ys = np.full((n, seq_len), ignore_index, dtype=np.int64)
    for row, idx in enumerate(window_indices):
        off = int(idx) * seq_len
        tok = np.asarray(tokens[off:off + seq_len], dtype=np.int64)
        msk = np.asarray(mask[off:off + seq_len], dtype=np.uint8)
        if tok.shape[0] != seq_len or msk.shape[0] != seq_len:
            raise IndexError(f"fixed window {idx} out of range for seq_len={seq_len}")
        xs[row] = tok
        ys[row, :-1] = np.where(msk[1:] == 1, tok[1:], ignore_index)
        ys[row, -1] = ignore_index
    return xs, ys


# ---------------------------------------------------------------------------
# Training batcher
# ---------------------------------------------------------------------------

class SftWindowBatcher:
    """Deterministic fixed-window SFT batcher (blueprint version v3).

    ``shuffle=True`` (training): each epoch is a permutation produced by
    ``np.random.default_rng([seed, epoch]).permutation(num_windows)``; rank
    ``r`` receives ``order[r::world_size]`` truncated to
    ``num_windows // world_size`` windows so every rank has the same number of
    windows per epoch and advances epochs in lockstep.  A batch crossing an
    epoch boundary continues seamlessly into the next epoch's order and
    ``next_batch()`` always returns ``(x, y)``.

    ``shuffle=False`` (validation): deterministic sequential coverage of all
    windows (no sharding, no RNG) and ``next_batch()`` returns ``None`` after
    the last window.  The last column of every target row is always
    ``ignore_index`` (no cross-window token is ever predicted).

    ``state_dict()`` is plain JSON-compatible data (safe for
    ``torch.load(..., weights_only=True)``) with ``version``, ``epoch``,
    ``cursor``, ``order_sha256``, ``batches_seen`` and ``windows_seen_total``
    in addition to the immutable shape/hash constants.  ``rank`` is
    diagnostic only: checkpoints are written by rank 0 and every rank replays
    its own ``order[rank::world_size]`` shard locally from the shared cursor.
    """

    VERSION = "v3-sft-window-batcher-1"
    STATE_FORMAT = STATE_FORMAT

    def __init__(
        self,
        tokens_path: Any,
        mask_path: Any,
        seq_len: int,
        batch_size: int,
        seed: int,
        *,
        n_windows: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        ignore_index: int = -100,
        meta: Optional[Dict[str, Any]] = None,
    ):
        if not isinstance(shuffle, bool):
            raise ValueError(f"shuffle must be a bool, got {shuffle!r}")
        if n_windows is not None and (isinstance(n_windows, bool) or not isinstance(n_windows, int)):
            raise ValueError(f"n_windows must be an int, got {n_windows!r}")
        for name, val in (
            ("seq_len", seq_len), ("batch_size", batch_size),
            ("seed", seed), ("rank", rank), ("world_size", world_size),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an int, got {val!r}")
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"invalid rank/world_size: rank={rank}, world_size={world_size}")
        if ignore_index >= 0:
            raise ValueError(f"ignore_index must be negative, got {ignore_index}")

        self.tokens_path = str(tokens_path)
        self.mask_path = str(mask_path)
        self.tokens = np.memmap(self.tokens_path, dtype=np.uint16, mode="r")
        self.mask = np.memmap(self.mask_path, dtype=np.uint8, mode="r")
        if len(self.tokens) != len(self.mask):
            raise ValueError(
                f"V3 SFT tokens/mask length mismatch: {len(self.tokens)} != {len(self.mask)}"
            )
        if len(self.tokens) == 0:
            raise ValueError("V3 SFT bins are empty")
        if len(self.tokens) % seq_len != 0:
            raise ValueError(
                f"V3 SFT bins length {len(self.tokens)} is not a multiple of seq_len={seq_len}"
            )
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.ignore_index = ignore_index
        self.num_windows = len(self.tokens) // seq_len
        if n_windows is not None and int(n_windows) != self.num_windows:
            raise ValueError(
                f"n_windows={n_windows} does not match bins "
                f"({self.num_windows} windows of seq_len={seq_len})"
            )
        if self.shuffle:
            self.windows_per_epoch = self.num_windows // world_size
            if self.windows_per_epoch < 1:
                raise ValueError(
                    f"num_windows={self.num_windows} < world_size={world_size}: "
                    "no training windows for this rank"
                )
        else:
            self.windows_per_epoch = self.num_windows

        # Contract sanity checks for pre-packed V3 bins.
        if int(self.tokens.max()) >= VOCAB_SIZE:
            raise ValueError(f"V3 SFT token id out of range [0,{VOCAB_SIZE})")
        if int(self.mask.max()) > 1:
            raise ValueError("V3 SFT mask values must be 0/1")
        starts = np.asarray(self.mask[::seq_len])
        if starts.any():
            raise ValueError("V3 SFT window start mask must be 0")
        mask_rows = np.asarray(self.mask).reshape(self.num_windows, seq_len)
        empty_windows = int(np.sum(mask_rows.sum(axis=1) == 0))
        if empty_windows:
            raise ValueError(f"V3 SFT bins contain {empty_windows} windows without assistant targets")

        self.tokens_sha256 = sha256_file(self.tokens_path)
        self.mask_sha256 = sha256_file(self.mask_path)
        self.v3_meta = dict(meta) if isinstance(meta, dict) else None
        self.epoch = 0
        self.cursor = 0
        self.batches_seen = 0
        self.windows_seen_total = 0
        self._order = self._make_order(self.epoch)

    def _full_epoch_order(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.num_windows, dtype=np.int64)
        rng = np.random.default_rng([self.seed, int(epoch)])
        return rng.permutation(self.num_windows).astype(np.int64, copy=False)

    def _make_order(self, epoch: int) -> np.ndarray:
        full = self._full_epoch_order(epoch)
        if self.shuffle:
            shard = full[self.rank::self.world_size][: self.windows_per_epoch]
            return np.ascontiguousarray(shard, dtype=np.int64)
        return np.ascontiguousarray(full, dtype=np.int64)

    def _order_sha256(self, epoch: int) -> str:
        full = np.ascontiguousarray(self._full_epoch_order(epoch), dtype=np.int64)
        return hashlib.sha256(full.tobytes()).hexdigest()

    def _next_window_index(self) -> Optional[int]:
        if not self.shuffle:
            if self.cursor >= self.num_windows:
                return None
            idx = int(self._order[self.cursor])
            self.cursor += 1
            return idx
        if self.cursor >= self.windows_per_epoch:
            self.epoch += 1
            self.cursor = 0
            self._order = self._make_order(self.epoch)
        idx = int(self._order[self.cursor])
        self.cursor += 1
        return idx

    def next_batch(self):
        idxs: List[int] = []
        for _ in range(self.batch_size):
            idx = self._next_window_index()
            if idx is None:
                break
            idxs.append(idx)
        if not idxs:
            return None
        xs, ys = fixed_window_batch(self.tokens, self.mask, idxs, self.seq_len, self.ignore_index)
        self.batches_seen += 1
        self.windows_seen_total += len(idxs)
        return torch.from_numpy(xs), torch.from_numpy(ys)

    def state_dict(self) -> Dict[str, Any]:
        # Plain JSON-compatible primitives only (safe with weights_only=True).
        return {
            "version": self.VERSION,
            "format": self.STATE_FORMAT,
            "seed": int(self.seed),
            "rank": int(self.rank),
            "world_size": int(self.world_size),
            "batch_size": int(self.batch_size),
            "seq_len": int(self.seq_len),
            "num_windows": int(self.num_windows),
            "n_windows": int(self.num_windows),
            "windows_per_epoch": int(self.windows_per_epoch),
            "shuffle": bool(self.shuffle),
            "ignore_index": int(self.ignore_index),
            "epoch": int(self.epoch),
            "cursor": int(self.cursor),
            "order_sha256": self._order_sha256(self.epoch),
            "batches_seen": int(self.batches_seen),
            "windows_seen_total": int(self.windows_seen_total),
            "tokens_sha256": self.tokens_sha256,
            "mask_sha256": self.mask_sha256,
        }

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            raise RuntimeError("SFT v3 batcher state must be a dict")
        if state.get("format") != self.STATE_FORMAT:
            raise RuntimeError(
                f"SFT v3 batcher state format mismatch: {state.get('format')!r} != {self.STATE_FORMAT!r}"
            )
        if state.get("version") != self.VERSION:
            raise RuntimeError(
                f"SFT v3 batcher state version mismatch: {state.get('version')!r} != {self.VERSION!r}"
            )
        # ``rank`` is intentionally not matched: checkpoints are written by
        # rank 0, while every rank restores the shared epoch/cursor and
        # replays its own ``order[rank::world_size]`` shard locally.
        for key, current in (
            ("seed", self.seed),
            ("world_size", self.world_size),
            ("batch_size", self.batch_size),
            ("seq_len", self.seq_len),
            ("num_windows", self.num_windows),
            ("n_windows", self.num_windows),
            ("windows_per_epoch", self.windows_per_epoch),
            ("shuffle", self.shuffle),
            ("ignore_index", self.ignore_index),
            ("tokens_sha256", self.tokens_sha256),
            ("mask_sha256", self.mask_sha256),
        ):
            if state.get(key) != current:
                raise RuntimeError(
                    f"SFT v3 batcher state mismatch for {key}: "
                    f"state={state.get(key)!r}, current={current!r}"
                )
        epoch = state.get("epoch")
        cursor = state.get("cursor")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise RuntimeError(f"SFT v3 batcher state epoch invalid: {epoch!r}")
        if not self.shuffle and epoch != 0:
            raise RuntimeError(f"SFT v3 validation batcher state epoch must be 0, got {epoch!r}")
        if isinstance(cursor, bool) or not isinstance(cursor, int) or not (0 <= cursor <= self.windows_per_epoch):
            raise RuntimeError(f"SFT v3 batcher state cursor invalid: {cursor!r}")
        for key in ("batches_seen", "windows_seen_total"):
            val = state.get(key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise RuntimeError(f"SFT v3 batcher state {key} invalid: {val!r}")
        expected_order = self._order_sha256(epoch)
        if state.get("order_sha256") != expected_order:
            raise RuntimeError(
                f"SFT v3 batcher state order_sha256 mismatch for epoch {epoch}"
            )
        self.epoch = epoch
        self.cursor = cursor
        self.batches_seen = int(state["batches_seen"])
        self.windows_seen_total = int(state["windows_seen_total"])
        self._order = self._make_order(self.epoch)

    def coverage(self) -> Dict[str, Any]:
        """Progress counters; ``epochs_covered`` matches the blueprint formula."""
        if not self.shuffle:
            epochs_completed = 1 if self.cursor >= self.num_windows else 0
            epochs_covered = (self.windows_seen_total / self.num_windows) if self.num_windows else 0.0
            return {
                "epoch": 0,
                "cursor": int(self.cursor),
                "shard_size": int(self.windows_per_epoch),
                "batches_seen": int(self.batches_seen),
                "windows_seen_total": int(self.windows_seen_total),
                "epochs_completed": int(epochs_completed),
                "epochs_covered": float(epochs_covered),
            }
        epochs_completed = (
            self.windows_seen_total // self.windows_per_epoch if self.windows_per_epoch else 0
        )
        global_windows = self.windows_seen_total * self.world_size
        epochs_covered = (global_windows / self.num_windows) if self.num_windows else 0.0
        return {
            "epoch": int(self.epoch),
            "cursor": int(self.cursor),
            "shard_size": int(self.windows_per_epoch),
            "batches_seen": int(self.batches_seen),
            "windows_seen_total": int(self.windows_seen_total),
            "epochs_completed": int(epochs_completed),
            "epochs_covered": float(epochs_covered),
        }

    def meta(self) -> Dict[str, Any]:
        """Stable checkpoint metadata (no absolute paths, no timestamps)."""
        out: Dict[str, Any] = {
            "kind": "sft_v3_windows",
            "batcher_version": self.VERSION,
            "split_version": "v3",
            "seq_len": int(self.seq_len),
            "n_windows": int(self.num_windows),
            "tokens_sha256": self.tokens_sha256,
            "mask_sha256": self.mask_sha256,
            "shuffle": "epoch_permutation_v1" if self.shuffle else "sequential",
        }
        if isinstance(self.v3_meta, dict):
            for key, val in self.v3_meta.items():
                if key not in out and key not in ("windows", "tokens", "mask"):
                    out[key] = val
        return out


def load_v3_dataset_manifest(manifest_path: Any, **kwargs: Any) -> Dict[str, Any]:
    """Blueprint-compatible alias for :func:`load_v3_split`."""
    return load_v3_split(manifest_path, **kwargs)


# ---------------------------------------------------------------------------
# Validation batcher (deterministic, all fixed windows)
# ---------------------------------------------------------------------------

class FixedWindowEvalBatcher:
    """Sequential evaluator over all pre-packed fixed V3 windows (no RNG)."""

    def __init__(
        self,
        tokens_path: Any,
        mask_path: Any,
        seq_len: int,
        batch_size: int,
        ignore_index: int = -100,
    ):
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
            raise ValueError(f"seq_len must be an int >= 2, got {seq_len!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r}")
        if ignore_index >= 0:
            raise ValueError(f"ignore_index must be negative, got {ignore_index}")
        self.tokens = np.memmap(str(tokens_path), dtype=np.uint16, mode="r")
        self.mask = np.memmap(str(mask_path), dtype=np.uint8, mode="r")
        if len(self.tokens) != len(self.mask):
            raise ValueError(
                f"V3 SFT validation tokens/mask length mismatch: {len(self.tokens)} != {len(self.mask)}"
            )
        if len(self.tokens) % seq_len != 0:
            raise ValueError(
                f"V3 SFT validation bins length {len(self.tokens)} is not a multiple of seq_len={seq_len}"
            )
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.ignore_index = ignore_index
        self.num_windows = len(self.tokens) // seq_len
        if len(self.tokens):
            if int(self.tokens.max()) >= VOCAB_SIZE:
                raise ValueError(f"V3 SFT token id out of range [0,{VOCAB_SIZE})")
            if int(self.mask.max()) > 1:
                raise ValueError("V3 SFT mask values must be 0/1")
            if np.asarray(self.mask[::seq_len]).any():
                raise ValueError("V3 SFT window start mask must be 0")
        self.cursor = 0

    def next_batch(self):
        if self.cursor >= self.num_windows:
            return None
        idxs = list(range(self.cursor, min(self.cursor + self.batch_size, self.num_windows)))
        self.cursor += len(idxs)
        xs, ys = fixed_window_batch(self.tokens, self.mask, idxs, self.seq_len, self.ignore_index)
        return torch.from_numpy(xs), torch.from_numpy(ys)


__all__ = [
    "STATE_FORMAT",
    "FixedWindowEvalBatcher",
    "SftWindowBatcher",
    "V3ManifestError",
    "fixed_window_batch",
    "load_v3_dataset_manifest",
    "load_v3_split",
]
