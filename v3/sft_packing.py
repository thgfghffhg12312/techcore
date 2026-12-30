#!/usr/bin/env python3
"""Deterministic conversation-aware SFT V3 packing prototype.

This module is a new versioned implementation for V3 preparation only; legacy
``data/build_validation_split.py`` and v2 bins are untouched.

Design implemented here
-----------------------
* Every dialog is validated with the canonical OD-02=A role contract.
* A dialog is kept as one complete ``full_dialog`` unit only when the whole
  dialog fits ``seq_len``.  A longer dialog is rejected with an explicit
  ``DIALOG_EXCEEDS_SEQ_LEN`` reason instead of being truncated, split inside a
  turn, or detached into context-free turn pairs (preserves dialog context).
* Packing is deterministic: whole units are placed into fixed-size windows
  (``seq_len`` tokens); a unit never spans two windows; remaining positions are
  explicit padding (token 0, mask 0) recorded in metadata.
* Coverage ledger reports actual counts: documents, accepted/rejected units,
  assistant target tokens, EOS target tokens, and label tokens whose assistant
  role marker is present in the same window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .role_contract import (
    ASSISTANT_ID,
    EOS_ID,
    USER_ID,
    RoleContractError,
    serialize_messages,
    validate_messages,
)


class PackingStructureError(ValueError):
    """Fail-closed turn/role/EOS structure error during packing or verification."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _raw_assistant_turns(messages: Any) -> int:
    """Count assistant messages in a raw (possibly role-invalid) message list."""
    if not isinstance(messages, list):
        return 0
    return sum(
        1 for m in messages
        if isinstance(m, dict) and m.get("role") == "assistant"
    )


def parse_unit_turns(
    token_ids: Sequence[int], mask: Sequence[int], start: int, end: int,
) -> Dict[str, Any]:
    """Verify complete per-turn role/marker/EOS structure inside one unit.

    A canonical full dialog consists of strict alternating ``user`` /
    ``assistant`` turns starting with user and ending with assistant.  Each
    turn is ``<|role|><content...><|eos|>`` where the role marker has mask 0,
    user content+EOS have mask 0 and assistant content+EOS have mask 1.
    Raises :class:`PackingStructureError` on the first violation; never
    silently accepts a missing per-turn assistant marker.
    """
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(token_ids) == len(mask)):
        raise PackingStructureError(
            "UNIT_BOUNDS_INVALID", f"invalid unit bounds [{start},{end}) for length {len(token_ids)}"
        )
    i = start
    expected = "user"
    counts = {
        "user_turns": 0, "assistant_turns": 0,
        "user_content_tokens": 0, "user_eos_tokens": 0,
        "assistant_content_tokens": 0, "assistant_eos_tokens": 0,
        "role_marker_preserved_tokens": 0,
    }
    last_role: Optional[str] = None
    while i < end:
        t = int(token_ids[i])
        m = int(mask[i])
        role = expected
        if role == "user":
            if t != USER_ID or m != 0:
                raise PackingStructureError(
                    "ROLE_SEQUENCE_MISMATCH",
                    f"position {i}: expected user role marker {USER_ID}/mask0, got token={t} mask={m}",
                )
        else:
            if t != ASSISTANT_ID or m != 0:
                raise PackingStructureError(
                    "ROLE_MARKER_MISSING",
                    f"position {i}: expected assistant role marker {ASSISTANT_ID}/mask0, got token={t} mask={m}",
                )
        i += 1
        content_expected_mask = 1 if role == "assistant" else 0
        content_len = 0
        while i < end and int(token_ids[i]) != EOS_ID:
            ct = int(token_ids[i])
            cm = int(mask[i])
            if ct in (USER_ID, ASSISTANT_ID):
                raise PackingStructureError(
                    "UNEXPECTED_ROLE_MARKER_IN_CONTENT",
                    f"position {i}: role marker {ct} inside {role} content",
                )
            if cm != content_expected_mask:
                raise PackingStructureError(
                    "MASK_ROLE_MISMATCH",
                    f"position {i}: {role} content must have mask {content_expected_mask}, got {cm}",
                )
            content_len += 1
            i += 1
        if i >= end:
            raise PackingStructureError(
                "MESSAGE_NOT_EOS_TERMINATED",
                f"{role} turn starting at {start} has no terminating EOS before unit end {end}",
            )
        if content_len == 0:
            raise PackingStructureError(
                "EMPTY_MESSAGE_CONTENT",
                f"position {i}: empty {role} message content before EOS",
            )
        if int(token_ids[i]) != EOS_ID or int(mask[i]) != content_expected_mask:
            raise PackingStructureError(
                "ROLE_EOS_MASK_MISMATCH",
                f"position {i}: {role} EOS must be token={EOS_ID}/mask={content_expected_mask}, "
                f"got token={int(token_ids[i])} mask={int(mask[i])}",
            )
        if role == "assistant":
            counts["assistant_turns"] += 1
            counts["assistant_content_tokens"] += content_len
            counts["assistant_eos_tokens"] += 1
            counts["role_marker_preserved_tokens"] += content_len + 1
        else:
            counts["user_turns"] += 1
            counts["user_content_tokens"] += content_len
            counts["user_eos_tokens"] += 1
        last_role = role
        i += 1
        if role == "user":
            expected = "assistant"
            if i >= end:
                raise PackingStructureError(
                    "LAST_ROLE_MUST_BE_ASSISTANT", "dialog unit ends with a user turn"
                )
        else:
            expected = "user"
    if last_role != "assistant" or counts["assistant_turns"] != counts["user_turns"] or counts["assistant_turns"] == 0:
        raise PackingStructureError(
            "LAST_ROLE_MUST_BE_ASSISTANT",
            "full dialog unit must contain equal non-zero user/assistant turns ending with assistant",
        )
    counts["unit_tokens"] = end - start
    counts["label_tokens"] = counts["assistant_content_tokens"] + counts["assistant_eos_tokens"]
    return counts


@dataclass
class Unit:
    doc_id: Any
    unit_index: int
    kind: str  # full_dialog
    token_ids: List[int]
    mask: List[int]
    two_turns: bool
    n_messages: int
    segments: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class PackedWindow:
    window_index: int
    token_ids: List[int]
    mask: List[int]
    units: List[Dict[str, Any]]
    pad_tokens: int


def build_units(records: Iterable[Dict[str, Any]], tokenizer: Any,
                seq_len: int) -> Dict[str, Any]:
    """Build complete units + rejected records from validated SFT records.

    Each record must have ``doc_id`` (optional; defaults to index) and
    ``messages``.  Returns ``{"units": [...], "rejected": [...], "ledger": ...}``.
    """
    if not isinstance(seq_len, int) or seq_len < 8:
        raise ValueError("seq_len must be an int >= 8")
    units: List[Unit] = []
    rejected: List[Dict[str, Any]] = []
    docs_total = 0
    full_dialogs = 0
    for doc_idx, record in enumerate(records):
        docs_total += 1
        doc_id = record.get("doc_id", doc_idx)
        messages = record.get("messages")
        try:
            normalized = validate_messages(messages, doc_id=doc_id)
        except RoleContractError as exc:
            rejected.append({
                "doc_id": doc_id, "reason": exc.code, "error": str(exc),
                "expected_eos_targets": _raw_assistant_turns(messages),
                "expected_canonical_tokens": None,
            })
            continue
        if normalized[-1]["role"] != "assistant" or len(normalized) % 2 != 0:
            rejected.append({
                "doc_id": doc_id,
                "reason": "LAST_ROLE_MUST_BE_ASSISTANT",
                "error": "dialog must consist of complete user/assistant turn pairs",
                "expected_eos_targets": _raw_assistant_turns(normalized),
                "expected_canonical_tokens": None,
            })
            continue
        try:
            serial = serialize_messages(
                normalized, tokenizer, doc_id=doc_id, require_assistant_ending=True,
            )
        except RoleContractError as exc:
            rejected.append({
                "doc_id": doc_id, "reason": exc.code, "error": str(exc),
                "expected_eos_targets": _raw_assistant_turns(normalized),
                "expected_canonical_tokens": None,
            })
            continue
        if len(serial["token_ids"]) <= seq_len:
            units.append(Unit(
                doc_id=doc_id, unit_index=0, kind="full_dialog",
                token_ids=serial["token_ids"], mask=serial["mask"],
                two_turns=len(normalized) == 2, n_messages=len(normalized),
                segments=serial["segments"],
            ))
            full_dialogs += 1
            continue

        rejected.append({
            "doc_id": doc_id,
            "reason": "DIALOG_EXCEEDS_SEQ_LEN",
            "error": (
                f"complete dialog has {len(serial['token_ids'])} tokens > "
                f"seq_len={seq_len}; refusing silent truncation or splitting "
                "that would lose dialog context"
            ),
            "expected_eos_targets": sum(1 for s in serial["segments"] if s["role"] == "assistant"),
            "expected_canonical_tokens": len(serial["token_ids"]),
        })

    rejected_reasons: Dict[str, int] = {}
    for r in rejected:
        key = str(r.get("reason"))
        rejected_reasons[key] = rejected_reasons.get(key, 0) + 1
    ledger = {
        "docs_total": docs_total,
        "units_total": len(units),
        "full_dialog_units": full_dialogs,
        "turn_pair_units": 0,
        "documents_with_full_dialog": full_dialogs,
        "rejected_docs": len(rejected),
        "rejected_by_reason": dict(sorted(rejected_reasons.items())),
        "seq_len": seq_len,
    }
    return {"units": units, "rejected": rejected, "ledger": ledger}


def pack_units(units: Sequence[Unit], seq_len: int) -> Dict[str, Any]:
    """Deterministically pack whole units into fixed-size windows."""
    if not isinstance(seq_len, int) or seq_len < 8:
        raise ValueError("seq_len must be an int >= 8")
    windows: List[PackedWindow] = []
    cur_ids: List[int] = []
    cur_mask: List[int] = []
    cur_units: List[Dict[str, Any]] = []
    window_index = 0

    def flush() -> None:
        nonlocal cur_ids, cur_mask, cur_units, window_index
        if not cur_units:
            return
        pad = seq_len - len(cur_ids)
        if pad < 0:
            raise RuntimeError("packed window exceeds seq_len")
        windows.append(PackedWindow(
            window_index=window_index,
            token_ids=cur_ids + [EOS_ID] * pad,
            mask=cur_mask + [0] * pad,
            units=cur_units,
            pad_tokens=pad,
        ))
        window_index += 1
        cur_ids, cur_mask, cur_units = [], [], []

    for unit in units:
        if len(unit.token_ids) > seq_len:
            raise ValueError(
                f"unit doc={unit.doc_id!r} len={len(unit.token_ids)} exceeds seq_len={seq_len}"
            )
        if len(unit.token_ids) != len(unit.mask):
            raise ValueError(f"unit doc={unit.doc_id!r} tokens/mask length mismatch")
        if cur_units and len(cur_ids) + len(unit.token_ids) > seq_len:
            flush()
        start = len(cur_ids)
        cur_ids.extend(unit.token_ids)
        cur_mask.extend(unit.mask)
        cur_units.append({
            "doc_id": unit.doc_id,
            "unit_index": unit.unit_index,
            "kind": unit.kind,
            "start": start,
            "end": start + len(unit.token_ids),
            "complete": True,
        })
    flush()

    # Coverage ledger computed from packed windows (actual placement) and
    # verified per turn: every assistant content+EOS target token must be
    # preceded by its own assistant role marker within the same complete unit,
    # and every user/assistant turn must end with EOS with the correct mask.
    unit_tokens_total = sum(len(u.token_ids) for u in units)
    unit_tokens_placed = 0
    units_packed = 0
    assistant_target_tokens = 0
    eos_target_tokens = 0
    assistant_turns = 0
    user_turns = 0
    assistant_eos_tokens = 0
    user_eos_tokens = 0
    label_tokens_with_role_marker = 0
    for w in windows:
        ids, mask = w.token_ids, w.mask
        window_mask_ones = sum(1 for m in mask if m == 1)
        for u in w.units:
            if u.get("complete") is not True or u.get("kind") != "full_dialog":
                raise PackingStructureError(
                    "UNIT_NOT_COMPLETE_FULL_DIALOG",
                    f"window {w.window_index}: unit {u.get('doc_id')!r} is not a complete full_dialog",
                )
            try:
                parsed = parse_unit_turns(ids, mask, u["start"], u["end"])
            except PackingStructureError as exc:
                raise PackingStructureError(
                    exc.code,
                    f"window {w.window_index} doc={u.get('doc_id')!r}: {exc.message}",
                ) from exc
            units_packed += 1
            unit_tokens_placed += u["end"] - u["start"]
            assistant_turns += parsed["assistant_turns"]
            user_turns += parsed["user_turns"]
            assistant_eos_tokens += parsed["assistant_eos_tokens"]
            user_eos_tokens += parsed["user_eos_tokens"]
            label_tokens_with_role_marker += parsed["role_marker_preserved_tokens"]
        # Padding is explicit EOS token 0 with mask 0; no label may exist there.
        units_end = w.units[-1]["end"] if w.units else 0
        if any(int(m) != 0 for m in mask[units_end:]) or any(
            int(t) != EOS_ID for t in w.token_ids[units_end:]
        ):
            raise PackingStructureError(
                "PADDING_INVALID", f"window {w.window_index}: padding must be EOS/mask0"
            )
        if any(int(m) == 1 for m in mask[units_end:]) or (
            len(w.units) and w.units[0]["start"] != 0
        ):
            raise PackingStructureError(
                "LABEL_OUTSIDE_UNITS", f"window {w.window_index}: mask=1 token outside unit bounds"
            )
        assistant_target_tokens += window_mask_ones
    # Totals come strictly from parsed turns (independent of mask sum above).
    eos_target_tokens = assistant_eos_tokens
    if label_tokens_with_role_marker != assistant_target_tokens:
        raise PackingStructureError(
            "ROLE_MARKER_MISMATCH",
            f"verified role-marker tokens {label_tokens_with_role_marker} != assistant targets {assistant_target_tokens}",
        )
    if units_packed != len(units):
        raise PackingStructureError(
            "UNIT_VISIBILITY_INCOMPLETE", f"packed {units_packed} of {len(units)} units"
        )
    full_unit_visibility_pct = (
        (100.0 * unit_tokens_placed / unit_tokens_total) if unit_tokens_total else 0.0
    )
    ledger = {
        "windows": len(windows),
        "seq_len": seq_len,
        "unit_count": len(units),
        "units_packed": units_packed,
        "unit_tokens_total": unit_tokens_total,
        "unit_tokens_placed": unit_tokens_placed,
        "assistant_target_tokens": assistant_target_tokens,
        "assistant_turns": assistant_turns,
        "user_turns": user_turns,
        "eos_target_tokens": eos_target_tokens,
        "assistant_eos_tokens": assistant_eos_tokens,
        "user_eos_tokens": user_eos_tokens,
        "label_tokens_with_role_marker": label_tokens_with_role_marker,
        "role_marker_preserved_tokens": label_tokens_with_role_marker,
        "role_marker_preservation": (
            label_tokens_with_role_marker / assistant_target_tokens
            if assistant_target_tokens else 0.0
        ),
        "label_tokens_total": sum(sum(w.mask) for w in windows),
        "padding_tokens": sum(w.pad_tokens for w in windows),
        "full_unit_visibility_pct": full_unit_visibility_pct,
    }
    return {"windows": windows, "ledger": ledger}


def pack_records(records: Iterable[Dict[str, Any]], tokenizer: Any,
                 seq_len: int) -> Dict[str, Any]:
    """Convenience pipeline: validate -> units -> pack + combined ledger."""
    built = build_units(records, tokenizer, seq_len)
    packed = pack_units(built["units"], seq_len)
    ledger = dict(built["ledger"])
    ledger.update(packed["ledger"])
    ledger["rejected_docs"] = built["ledger"]["rejected_docs"]
    return {
        "windows": packed["windows"],
        "rejected": built["rejected"],
        "ledger": ledger,
    }
