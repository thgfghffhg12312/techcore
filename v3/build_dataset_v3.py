#!/usr/bin/env python3
"""V3 Dataset Builder (versioned, fail-closed, opt-in; legacy V2 untouched).

Implements the approved 50M V3 Implementation Blueprint for the dataset
builder while keeping all V2 data, splits, launchers and legacy scripts
read-only.  Real ``build`` writes only new output directories (defaults:
``data/processed_v3`` and ``data/splits/v3``) and is fail-closed until the
owner supplies explicit approval for Q-SCOPE-01, Q-DATA-06, Q-TH-01,
Q-LEG-03 and TH-09 plus a non-empty NOTICE/attribution file.  ``--dry-run``
computes everything in memory and writes nothing.  The manifest status is
always ``CANDIDATE``; production freeze is never performed here.

CLI
---
    python -m v3.build_dataset_v3 build --root . --dry-run
    python -m v3.build_dataset_v3 build --root . --notice FILE --owner-approval FILE
    python -m v3.build_dataset_v3 check --root . --manifest data/splits/v3/manifest.json
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.build_validation_split import (  # noqa: E402
    DEFAULTS as LEGACY_SPLIT_DEFAULTS,
    UnionFind,
    _WORD_RE,
    assign_split,
    iter_jsonl,
    minhash_signature,
    norm_text,
    sha256_file,
    sha256_str,
    shingle_hashes,
    sft_canonical_messages,
    sft_near_text,
)
from v3.role_contract import (  # noqa: E402
    ASSISTANT_ID,
    EOS_ID,
    USER_ID,
    VOCAB_SIZE,
    RoleContractError,
    serialize_messages,
    validate_messages,
)
from v3.sft_packing import (  # noqa: E402
    PackingStructureError,
    build_units,
    pack_units,
    parse_unit_turns,
)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

ALLOWLIST_V3: Tuple[str, ...] = (
    "docs-rust-book",
    "docs-cpython",
    "docs-kubernetes",
    "docs-docker",
    "docs-tldr",
    "qa-oasst2",
)
PRETRAIN_SOURCES_V3: Tuple[str, ...] = (
    "docs-rust-book",
    "docs-cpython",
    "docs-kubernetes",
    "docs-docker",
    "docs-tldr",
)
SFT_SOURCES_V3: Tuple[str, ...] = ("qa-oasst2",)
SFT_OVERFLOW_POLICIES: Tuple[str, ...] = ("reject",)
SFT_DIRECTION = "general_assistant"

SPLIT_VERSION = "v3"
FORMAT_VERSION = 1
ALGORITHM_NAME = "techcore_v3_dataset_builder"
ALGORITHM_VERSION = "v3-dataset-builder-1"
LEDGER_VERSION = "v3-th01-ledger-2"
OWNER_APPROVAL_SCHEMA = "techcore.owner_approval.v1"
TH01_EVALUATION_SCHEMA = "techcore.v3.th01_threshold_evaluation/1"
# Owner-approved Q-TH-01 threshold values (TechCore Owner Decision Register V4,
# OWNER_APPROVED / PARTIAL / technical_verification=NOT_VERIFIED).  They are
# evaluated descriptively and fail-closed; evaluation is never an approval.
TH01_THRESHOLDS: Dict[str, Any] = {
    "min_epochs": 1.0,
    "document_coverage": 0.95,
    "eos_coverage": 0.95,
    "full_prompt_response_share": 0.90,
    "role_marker_preservation": 0.95,
    "pre_training_dry_run_required": True,
}
TH01_THRESHOLD_SOURCE = (
    "Q-TH-01 owner_decision_q_data_02_v1/TECHCORE_OWNER_DECISION_REGISTER_V4.json "
    "(OWNER_APPROVED, PARTIAL; technical_verification=NOT_VERIFIED)"
)
REQUIRED_OWNER_DECISIONS: Tuple[str, ...] = (
    "Q-SCOPE-01",
    "Q-DATA-06",
    "Q-TH-01",
    "Q-LEG-03",
    "TH-09",
)
BUILDER_REL_PATH = "v3/build_dataset_v3.py"
DEFAULT_SEQ_LEN = 2048
DEFAULT_VAL_FRACTION = 0.05
DEFAULT_SEED = 20261223

OUTPUT_FILENAMES: Dict[str, str] = {
    "pretrain_train_bin": "pretrain_train.bin",
    "pretrain_val_bin": "pretrain_val.bin",
    "sft_train_tokens_bin": "sft_train_tokens.bin",
    "sft_train_mask_bin": "sft_train_mask.bin",
    "sft_val_tokens_bin": "sft_val_tokens.bin",
    "sft_val_mask_bin": "sft_val_mask.bin",
    "sft_windows_index_jsonl": "sft_windows_index.jsonl",
    "sft_th01_ledger_json": "sft_th01_ledger.json",
    "sft_rejected_jsonl": "sft_rejected.jsonl",
}
PROCESSED_FILENAMES: Dict[str, str] = {
    "pretrain_jsonl": "pretrain.jsonl",
    "sft_v3_jsonl": "sft_v3.jsonl",
    "excluded_by_allowlist_json": "excluded_by_allowlist.json",
}
REQUIRED_OUTPUT_KEYS: Tuple[str, ...] = tuple(OUTPUT_FILENAMES.keys())
REQUIRED_PROCESSED_KEYS: Tuple[str, ...] = tuple(PROCESSED_FILENAMES.keys())

_DEDUP_KEYS = (
    "shingle_words",
    "minhash_bins",
    "lsh_bands",
    "lsh_rows",
    "jaccard_threshold",
    "containment_threshold",
    "containment_min_jaccard",
    "min_near_words",
    "min_shingles",
    "max_near_words",
    "min_containment_words",
    "max_group_size",
    "lsh_max_bucket",
    "chars_per_token",
)
DEFAULT_DEDUP_PARAMS: Dict[str, Any] = {
    k: LEGACY_SPLIT_DEFAULTS[k] for k in _DEDUP_KEYS
}

PROTECTED_RELATIVE_PATHS: Tuple[str, ...] = (
    "data/processed",
    "data/processed_v2",
    "data/splits/v1",
    "data/splits/v2",
    "data/raw_data",
    "data/sft_strict",
    "data/agent_skills",
    "kaggle_bundle",
    "kaggle_bundle_v3",
    "eval",
    "eval_post_train_50m_v2",
    "techcore_unified_dataset",
    "trainer",
    "v3",
    "tests",
)


class BuilderError(RuntimeError):
    """Explicit fail-closed builder error with stable machine-readable code."""

    def __init__(self, code: str, message: str, *, details: Any = None):
        self.code = code
        self.message = message
        self.details = details
        super().__init__(f"[{code}] {message}")


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def json_line(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def pretty_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _utc_now(now_utc: Optional[str] = None) -> str:
    if now_utc is not None:
        if not isinstance(now_utc, str) or not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", now_utc):
            raise BuilderError("INVALID_CREATED_UTC", f"created_utc must be YYYY-MM-DDTHH:MM:SSZ, got {now_utc!r}")
        return now_utc
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch:
        try:
            ts = int(epoch)
        except ValueError as exc:
            raise BuilderError("INVALID_SOURCE_DATE_EPOCH", f"SOURCE_DATE_EPOCH={epoch!r} is not an integer") from exc
        return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _arg(args: Any, name: str, default: Any = None) -> Any:
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def _as_bool(value: Any) -> bool:
    return bool(value)


def _resolve(root: Path, value: Any, *, must_exist: bool = False, what: str = "path") -> Path:
    if value is None:
        raise BuilderError(f"{what.upper()}_MISSING", f"{what} is required")
    p = Path(str(value))
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if must_exist and not p.is_file():
        raise BuilderError(f"{what.upper()}_MISSING", f"{what} file does not exist: {p}")
    return p


def _rel_under_root(path: Path, root: Path, *, what: str = "path") -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise BuilderError(
            f"{what.upper()}_OUTSIDE_ROOT",
            f"{what} {path} must be inside root {root}; manifests store relative paths",
        ) from exc
    return PurePosixPath(rel.as_posix()).as_posix()


def _fingerprint(path: Path, root: Path, *, what: str = "input") -> Dict[str, Any]:
    if not path.is_file():
        raise BuilderError(f"{what.upper()}_MISSING", f"{what} file does not exist: {path}")
    return {
        "path": _rel_under_root(path, root, what=what),
        "bytes": os.path.getsize(path),
        "sha256": sha256_file(str(path)),
    }


def builder_fingerprint() -> Dict[str, Any]:
    fp = Path(__file__).resolve()
    return {
        "path": BUILDER_REL_PATH,
        "bytes": os.path.getsize(fp),
        "sha256": sha256_file(str(fp)),
    }


def _iter_jsonl_strict(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    try:
        f = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise BuilderError("INPUT_UNREADABLE", f"cannot open {path}: {exc}") from exc
    with f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise BuilderError("INPUT_INVALID_JSON", f"{path}:{lineno}: {exc}") from exc
            if not isinstance(rec, dict):
                raise BuilderError("RECORD_NOT_OBJECT", f"{path}:{lineno}: record must be a JSON object")
            yield lineno, rec


def _load_json_file(path: Path, *, code: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as exc:
        raise BuilderError(f"{code}_MISSING", f"file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise BuilderError(f"{code}_INVALID_JSON", f"{path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Registry / quarantine preflight
# ---------------------------------------------------------------------------


def load_registry(path: Any) -> Dict[str, Any]:
    p = Path(str(path)).resolve()
    raw = _load_json_file(p, code="REGISTRY")
    sources_obj = raw.get("sources") if isinstance(raw, dict) else None
    if not isinstance(sources_obj, (list, dict)) or not sources_obj:
        raise BuilderError("REGISTRY_INVALID", "source registry must contain a non-empty 'sources' list/mapping")
    if isinstance(sources_obj, list):
        by_id = {}
        for ent in sources_obj:
            if not isinstance(ent, dict) or not isinstance(ent.get("source_id"), str):
                raise BuilderError("REGISTRY_INVALID", "every registry source must be an object with string source_id")
            sid = ent["source_id"]
            if sid in by_id:
                raise BuilderError("REGISTRY_INVALID", f"duplicate source_id in registry: {sid}")
            by_id[sid] = ent
    else:
        by_id = sources_obj
    return {
        "path": str(p),
        "bytes": os.path.getsize(p),
        "sha256": sha256_file(str(p)),
        "raw": raw,
        "sources": by_id,
        "duplicate_source_ids": 0,
    }


def _registry_sources(registry: Any) -> Dict[str, Dict[str, Any]]:
    if isinstance(registry, dict) and isinstance(registry.get("sources"), dict) and "raw" in registry:
        return registry["sources"]
    if isinstance(registry, dict) and isinstance(registry.get("sources"), list):
        return {s["source_id"]: s for s in registry["sources"] if isinstance(s, dict) and s.get("source_id")}
    if isinstance(registry, dict) and isinstance(registry.get("sources"), dict):
        return registry["sources"]
    if isinstance(registry, list):
        return {s["source_id"]: s for s in registry if isinstance(s, dict) and s.get("source_id")}
    raise BuilderError("REGISTRY_INVALID", "registry object has no usable 'sources' mapping")


def _unified_materials(unified: Any) -> List[Dict[str, Any]]:
    raw = unified.get("raw", unified) if isinstance(unified, dict) and "raw" in unified else unified
    if not isinstance(raw, dict):
        raise BuilderError("UNIFIED_MANIFEST_INVALID", "unified manifest must be a JSON object")
    mats = raw.get("materials")
    if not isinstance(mats, list):
        raise BuilderError("UNIFIED_MANIFEST_INVALID", "unified manifest must contain a 'materials' list")
    return mats


def _quarantine_index_sources(qi: Any) -> Tuple[set, set]:
    if not isinstance(qi, dict):
        return set(), set()
    ids = set()
    for key in ("source_ids", "quarantined_sources"):
        val = qi.get(key)
        if isinstance(val, list):
            for x in val:
                if isinstance(x, str):
                    ids.add(x)
                elif isinstance(x, dict) and isinstance(x.get("source_id"), str):
                    ids.add(x["source_id"])
    material_ids = set(qi.get("material_ids") or [])
    return ids, material_ids


def preflight_sources(
    allowlist: Sequence[str],
    registry: Any,
    unified_manifest: Any,
    *,
    quarantine_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fail-closed allowlist / licence / quarantine check.

    Raises ``BuilderError`` on any disallowed source, non-PASS licence or
    verification, non-allowed AI training, ShareAlike flag, quarantine hit, or
    registry/unified-manifest SHA mismatch.  Returns the manifest source list
    and quarantine guard summary.
    """
    if isinstance(allowlist, str):
        allowlist = [s.strip() for s in allowlist.split(",") if s.strip()]
    allowlist = list(allowlist or [])
    if not allowlist:
        raise BuilderError("ALLOWLIST_EMPTY", "source allowlist must not be empty")
    if len(set(allowlist)) != len(allowlist):
        raise BuilderError("ALLOWLIST_DUPLICATE", "source allowlist contains duplicates")
    for s in allowlist:
        if s not in ALLOWLIST_V3:
            raise BuilderError(
                "SOURCE_NOT_ALLOWED",
                f"source {s!r} is not in the V3 allowlist {ALLOWLIST_V3}; "
                "excluded / unknown / ShareAlike sources are refused",
            )

    reg_sources = _registry_sources(registry)
    materials = _unified_materials(unified_manifest)
    raw_um = unified_manifest.get("raw", unified_manifest) if isinstance(unified_manifest, dict) and "raw" in unified_manifest else unified_manifest

    # Registry SHA consistency with unified-manifest refs when both known.
    reg_sha = registry.get("sha256") if isinstance(registry, dict) else None
    ref_sr = None
    if isinstance(raw_um, dict):
        refs = raw_um.get("refs") or {}
        if isinstance(refs, dict) and isinstance(refs.get("source_registry"), dict):
            ref_sr = refs["source_registry"].get("sha256")
    if reg_sha and ref_sr and reg_sha != ref_sr:
        raise BuilderError(
            "REGISTRY_SHA_MISMATCH",
            f"source_registry sha256 {reg_sha} != unified manifest ref {ref_sr}",
        )

    # Quarantine sources from unified materials (category QUARANTINE or QUARANTINED_*).
    quarantine_from_materials = set()
    for mat in materials:
        if not isinstance(mat, dict):
            continue
        cat = str(mat.get("category", ""))
        status = str(mat.get("status", ""))
        if cat == "QUARANTINE" or status.startswith("QUARANTINED") or "QUARANTINE" in status:
            for sid in mat.get("source_ids") or []:
                if isinstance(sid, str):
                    quarantine_from_materials.add(sid)
    qi_sources, qi_material_ids = _quarantine_index_sources(quarantine_index or {})
    quarantine_all = quarantine_from_materials | qi_sources

    source_entries: List[Dict[str, Any]] = []
    for sid in allowlist:
        entry = reg_sources.get(sid)
        if not isinstance(entry, dict):
            raise BuilderError("SOURCE_NOT_ALLOWED", f"source {sid!r} is missing from source_registry")
        if sid in quarantine_all or entry.get("unified_category") == "QUARANTINE":
            raise BuilderError("QUARANTINE_SOURCE", f"allowlisted source {sid!r} appears in quarantine")
        if entry.get("license_status") != "PASS":
            raise BuilderError(
                "LICENSE_NOT_PASS",
                f"source {sid!r} license_status={entry.get('license_status')!r} != 'PASS'",
            )
        if entry.get("ai_training") != "allowed":
            raise BuilderError(
                "AI_TRAINING_NOT_ALLOWED",
                f"source {sid!r} ai_training={entry.get('ai_training')!r} != 'allowed'",
            )
        if entry.get("verification_status") != "PASS":
            raise BuilderError(
                "VERIFICATION_NOT_PASS",
                f"source {sid!r} verification_status={entry.get('verification_status')!r} != 'PASS'",
            )
        sa = entry.get("share_alike")
        sa_norm = str(sa).strip().lower() if sa is not None else ""
        if sa is True or sa_norm in {"true", "yes", "required", "conditional", "sa", "share-alike", "sharealike"}:
            raise BuilderError("SHARE_ALIKE_NOT_ALLOWED", f"source {sid!r} has ShareAlike flag {sa!r}")
        if entry.get("unified_category") in {"REFERENCE_ONLY", "EVALUATION"}:
            raise BuilderError("SOURCE_NOT_ALLOWED", f"source {sid!r} category {entry.get('unified_category')!r} is not training data")
        # Any material that is itself quarantine-flagged may not carry this source.
        for mat in materials:
            if not isinstance(mat, dict):
                continue
            cat = str(mat.get("category", ""))
            status = str(mat.get("status", ""))
            if (cat == "QUARANTINE" or status.startswith("QUARANTINED") or "QUARANTINE" in status) and sid in (mat.get("source_ids") or []):
                raise BuilderError("QUARANTINE_SOURCE", f"source {sid!r} is referenced by quarantine material {mat.get('material_id')}")
        source_entries.append({
            "source_id": sid,
            "name": entry.get("name"),
            "license_id": entry.get("license_id"),
            "license": entry.get("license"),
            "license_status": entry.get("license_status"),
            "ai_training": entry.get("ai_training"),
            "verification_status": entry.get("verification_status"),
            "attribution_required": bool(entry.get("attribution_required")),
            "share_alike": entry.get("share_alike"),
            "source_url": entry.get("primary_url") or (entry.get("urls") or [None])[0],
            "registry_sha256": reg_sha,
        })

    um_sha = unified_manifest.get("sha256") if isinstance(unified_manifest, dict) else None
    qi_sha = quarantine_index.get("sha256") if isinstance(quarantine_index, dict) and "sha256" in quarantine_index else None
    return {
        "allowlist": allowlist,
        "sources": source_entries,
        "quarantine_guard": {
            "registry_sha256": reg_sha,
            "unified_manifest_sha256": um_sha,
            "quarantine_index_sha256": qi_sha,
            "allowlist": allowlist,
            "fixed_allowlist": list(ALLOWLIST_V3),
            "hits": [],
        },
    }


# ---------------------------------------------------------------------------
# Owner approval / output path guards
# ---------------------------------------------------------------------------


def load_owner_approval(path: Any) -> Dict[str, Any]:
    p = Path(str(path)).resolve()
    if not p.is_file():
        raise BuilderError(
            "OWNER_APPROVAL_MISSING",
            f"real V3 build requires --owner-approval JSON with decisions: {', '.join(REQUIRED_OWNER_DECISIONS)}",
        )
    obj = _load_json_file(p, code="OWNER_APPROVAL")
    if not isinstance(obj, dict) or obj.get("schema") != OWNER_APPROVAL_SCHEMA:
        raise BuilderError(
            "OWNER_APPROVAL_INVALID",
            f"owner approval must be an object with schema={OWNER_APPROVAL_SCHEMA!r}",
        )
    decisions = obj.get("decisions")
    if not isinstance(decisions, dict):
        raise BuilderError("OWNER_APPROVAL_INVALID", "owner approval must contain a 'decisions' object")
    missing: List[str] = []
    refs: Dict[str, str] = {}
    for did in REQUIRED_OWNER_DECISIONS:
        ent = decisions.get(did)
        if not isinstance(ent, dict):
            missing.append(did)
            continue
        status = str(ent.get("status", "")).upper()
        ref = ent.get("ref")
        if status != "APPROVED" or not isinstance(ref, str) or not ref.strip():
            missing.append(did)
            continue
        refs[did] = ref.strip()
    if missing:
        raise BuilderError(
            "OWNER_DECISIONS_NOT_APPROVED",
            "V3 production build is fail-closed: missing owner approval for "
            + ", ".join(missing)
            + f" (required: {', '.join(REQUIRED_OWNER_DECISIONS)}; see Q-SCOPE-01, Q-DATA-06, Q-TH-01, Q-LEG-03, TH-09)",
            details={"missing": missing},
        )
    return {"schema": obj["schema"], "decisions": decisions, "refs": refs, "path": str(p), "sha256": sha256_file(str(p))}


def _validate_output_paths(root: Path, out_processed: Path, out_split: Path, *, check_empty: bool) -> None:
    for label, out in (("out_processed", out_processed), ("out_split", out_split)):
        try:
            out.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise BuilderError("OUTPUT_OUTSIDE_ROOT", f"{label} {out} must be inside root {root}") from exc
        for rel in PROTECTED_RELATIVE_PATHS:
            prot = (root / rel).resolve()
            if out == prot or prot in out.parents:
                raise BuilderError(
                    "PROTECTED_OUTPUT_PATH",
                    f"{label} {out} is inside protected legacy path {prot}",
                )
    rp, rs = out_processed.resolve(), out_split.resolve()
    if rp == rs or rp in rs.parents or rs in rp.parents:
        raise BuilderError("OUTPUT_PATHS_OVERLAP", "out_processed and out_split must be separate, non-nested directories")
    if check_empty:
        for out in (rp, rs):
            if out.exists():
                if not out.is_dir():
                    raise BuilderError("OUTPUT_NOT_DIRECTORY", f"output path exists and is not a directory: {out}")
                if any(out.iterdir()):
                    raise BuilderError("OUTPUT_NOT_EMPTY", f"refusing to write into non-empty output directory: {out}")


# ---------------------------------------------------------------------------
# Record loading / scanning (read-only inputs)
# ---------------------------------------------------------------------------


def _sft_near_text(messages: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(norm_text(m.get("content", "") or "") for m in messages)


def _check_record_common(
    rec: Dict[str, Any], *,
    source: str, path: Path, lineno: int, doc_id: Any,
) -> str:
    if not isinstance(doc_id, str) or not doc_id:
        raise BuilderError("RECORD_MISSING_ID", f"{path}:{lineno}: record must have a non-empty string id")
    if not doc_id.startswith(source + ":"):
        raise BuilderError(
            "ID_PREFIX_MISMATCH",
            f"{path}:{lineno}: id {doc_id!r} does not start with source prefix {source + ':'!r}",
        )
    if rec.get("license_verified") is not True:
        raise BuilderError("LICENSE_NOT_VERIFIED", f"{path}:{lineno}: record {doc_id} license_verified is not true")
    ff = rec.get("filter_flags")
    if ff not in (None, []):
        raise BuilderError("RECORD_HAS_FILTER_FLAGS", f"{path}:{lineno}: record {doc_id} has non-empty filter_flags={ff!r}")
    return doc_id


def _provenance(
    *, source_id: str, entry: Dict[str, Any], source_url: Any,
    registry_sha256: Optional[str],
) -> Dict[str, Any]:
    return {
        "source_id": source_id,
        "license_id": entry.get("license_id"),
        "license": entry.get("license"),
        "attribution_required": bool(entry.get("attribution_required")),
        "source_url": source_url,
        "registry_sha256": registry_sha256,
    }


def load_pretrain_records(
    path: Any,
    allowlist: Sequence[str],
    registry: Any,
    *,
    excluded_counts: Optional[Dict[str, int]] = None,
    registry_sha256: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield normalized allowed pretrain records (read-only).

    Sources outside ``allowlist`` are counted in ``excluded_counts`` and never
    normalized/tokenized.  Structural corruption in allowed records fails
    closed with ``BuilderError``.
    """
    p = Path(str(path)).resolve()
    allow = set(allowlist)
    reg_sources = _registry_sources(registry)
    rsha = registry_sha256 if registry_sha256 is not None else (
        registry.get("sha256") if isinstance(registry, dict) else None
    )
    for lineno, rec in _iter_jsonl_strict(p):
        source = rec.get("source")
        if not isinstance(source, str) or not source:
            raise BuilderError("RECORD_MISSING_SOURCE", f"{p}:{lineno}: record has no string source")
        if source not in allow:
            if excluded_counts is not None:
                excluded_counts[source] = excluded_counts.get(source, 0) + 1
            continue
        entry = reg_sources.get(source)
        if not isinstance(entry, dict):
            raise BuilderError("SOURCE_NOT_ALLOWED", f"{p}:{lineno}: allowed source {source!r} missing from registry")
        doc_id = _check_record_common(rec, source=source, path=p, lineno=lineno, doc_id=rec.get("id"))
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            raise BuilderError("EMPTY_TEXT", f"{p}:{lineno}: record {doc_id} has empty/non-string text")
        source_url = rec.get("source_url") or entry.get("primary_url")
        yield {
            "id": doc_id,
            "doc_id": doc_id,
            "source": source,
            "source_id": source,
            "lang": rec.get("lang") or "unknown",
            "source_url": source_url,
            "license": entry.get("license") or rec.get("license"),
            "license_id": entry.get("license_id"),
            "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"),
            "title": rec.get("title"),
            "text": text,
            "sha256": rec.get("sha256"),
            "line_no": lineno,
            "provenance": _provenance(
                source_id=source, entry=entry, source_url=source_url, registry_sha256=rsha,
            ),
        }


def load_sft_records(
    path: Any,
    sft_sources: Sequence[str],
    registry: Any,
    *,
    excluded_counts: Optional[Dict[str, int]] = None,
    registry_sha256: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield normalized valid allowed SFT records (role-contract validated)."""
    p = Path(str(path)).resolve()
    allow = set(sft_sources)
    reg_sources = _registry_sources(registry)
    rsha = registry_sha256 if registry_sha256 is not None else (
        registry.get("sha256") if isinstance(registry, dict) else None
    )
    for lineno, rec in _iter_jsonl_strict(p):
        source = rec.get("source")
        if not isinstance(source, str) or not source:
            raise BuilderError("RECORD_MISSING_SOURCE", f"{p}:{lineno}: record has no string source")
        if source not in allow:
            if excluded_counts is not None:
                excluded_counts[source] = excluded_counts.get(source, 0) + 1
            continue
        entry = reg_sources.get(source)
        if not isinstance(entry, dict):
            raise BuilderError("SOURCE_NOT_ALLOWED", f"{p}:{lineno}: allowed SFT source {source!r} missing from registry")
        doc_id = _check_record_common(rec, source=source, path=p, lineno=lineno, doc_id=rec.get("id"))
        normalized = validate_messages(rec.get("messages"), doc_id=doc_id)
        source_url = rec.get("source_url") or entry.get("primary_url")
        yield {
            "id": doc_id,
            "doc_id": doc_id,
            "source": source,
            "source_id": source,
            "lang": rec.get("lang") or "unknown",
            "source_url": source_url,
            "license": entry.get("license") or rec.get("license"),
            "license_id": entry.get("license_id"),
            "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"),
            "messages": normalized,
            "line_no": lineno,
            "provenance": _provenance(
                source_id=source, entry=entry, source_url=source_url, registry_sha256=rsha,
            ),
        }


def _near_signature_if_eligible(
    text: str, params: Dict[str, Any],
) -> Tuple[bool, Optional[Tuple[int, ...]], int]:
    words = _WORD_RE.findall((text or "").casefold())
    n_words = len(words)
    if not (params["min_near_words"] <= n_words <= params["max_near_words"]):
        return False, None, n_words
    shingles, _ = shingle_hashes(text, params["shingle_words"])
    if len(shingles) < params["min_shingles"]:
        return False, None, n_words
    return True, minhash_signature(shingles, params["minhash_bins"]), n_words


def _scan_pretrain_file(
    path: Path, sources: Sequence[str], registry: Any, registry_sha256: Optional[str],
    params: Dict[str, Any], excluded_counts: Dict[str, int],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[int, int]], Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    docs: List[Dict[str, Any]] = []
    exact_dup_pairs: List[Tuple[int, int]] = []
    seen_exact: Dict[str, int] = {}
    seen_ids: set = set()
    reg_sources = _registry_sources(registry)
    allow = set(sources)
    for lineno, rec in _iter_jsonl_strict(path):
        source = rec.get("source")
        if not isinstance(source, str) or not source:
            raise BuilderError("RECORD_MISSING_SOURCE", f"{path}:{lineno}: record has no string source")
        if source not in allow:
            excluded_counts[source] = excluded_counts.get(source, 0) + 1
            continue
        entry = reg_sources.get(source)
        if not isinstance(entry, dict):
            raise BuilderError("SOURCE_NOT_ALLOWED", f"{path}:{lineno}: allowed source {source!r} missing from registry")
        doc_id = _check_record_common(rec, source=source, path=path, lineno=lineno, doc_id=rec.get("id"))
        if doc_id in seen_ids:
            raise BuilderError("DUPLICATE_DOC_ID", f"{path}:{lineno}: duplicate id {doc_id!r}")
        seen_ids.add(doc_id)
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            raise BuilderError("EMPTY_TEXT", f"{path}:{lineno}: record {doc_id} has empty/non-string text")
        lang = rec.get("lang") or "unknown"
        tok_est = rec.get("token_est")
        try:
            est = int(tok_est)
        except Exception:
            est = max(1, int(len(text) / params["chars_per_token"]))
        if est <= 0:
            est = max(1, int(len(text) / params["chars_per_token"]))
        source_url = rec.get("source_url") or entry.get("primary_url")
        normalized_rec = {
            "id": doc_id,
            "doc_id": doc_id,
            "source": source,
            "source_id": source,
            "lang": lang,
            "source_url": source_url,
            "license": entry.get("license") or rec.get("license"),
            "license_id": entry.get("license_id"),
            "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"),
            "title": rec.get("title"),
            "text": text,
            "sha256": rec.get("sha256"),
            "line_no": lineno,
            "provenance": _provenance(
                source_id=source, entry=entry, source_url=source_url, registry_sha256=registry_sha256,
            ),
        }
        idx = len(docs)
        exact = sha256_str(norm_text(text))
        near, sig, n_words = _near_signature_if_eligible(text, params)
        doc: Dict[str, Any] = {
            "idx": idx, "corpus": "pretrain", "source": source, "lang": lang,
            "id": doc_id, "line_no": lineno, "chars": len(text), "est_tokens": est,
            "keep": True, "near": near, "sig": sig, "exact_hash": exact, "n_words": n_words,
        }
        if exact in seen_exact:
            first = seen_exact[exact]
            exact_dup_pairs.append((idx, first))
            doc["exact_dup_of"] = first
        else:
            seen_exact[exact] = idx
        records.append(normalized_rec)
        docs.append(doc)
    return records, docs, exact_dup_pairs, {"exact_duplicates_linked": len(exact_dup_pairs)}


def _scan_sft_file(
    path: Path, sft_sources: Sequence[str], registry: Any, registry_sha256: Optional[str],
    params: Dict[str, Any], excluded_counts: Dict[str, int], start_idx: int,
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Scan allowed SFT records; returns docs metadata, valid kept records, rejected pre-list."""
    reg_sources = _registry_sources(registry)
    allow = set(sft_sources)
    docs: List[Dict[str, Any]] = []
    records_by_idx: Dict[int, Dict[str, Any]] = {}
    pre_rejected_by_idx: Dict[int, Dict[str, Any]] = {}
    seen_exact: Dict[str, Tuple[int, str]] = {}
    seen_ids: set = set()
    dropped_exact = 0

    def add_doc(idx: int, **kw: Any) -> Dict[str, Any]:
        doc = {
            "idx": idx, "corpus": "sft", "keep": False, "near": False, "sig": None,
            "exact_hash": None, "n_words": 0,
        }
        doc.update(kw)
        docs.append(doc)
        return doc

    for lineno, rec in _iter_jsonl_strict(path):
        source = rec.get("source")
        if not isinstance(source, str) or not source:
            raise BuilderError("RECORD_MISSING_SOURCE", f"{path}:{lineno}: record has no string source")
        if source not in allow:
            excluded_counts[source] = excluded_counts.get(source, 0) + 1
            continue
        entry = reg_sources.get(source)
        if not isinstance(entry, dict):
            raise BuilderError("SOURCE_NOT_ALLOWED", f"{path}:{lineno}: allowed SFT source {source!r} missing from registry")
        doc_id = _check_record_common(rec, source=source, path=path, lineno=lineno, doc_id=rec.get("id"))
        if doc_id in seen_ids:
            raise BuilderError("DUPLICATE_DOC_ID", f"{path}:{lineno}: duplicate id {doc_id!r}")
        seen_ids.add(doc_id)
        lang = rec.get("lang") or "unknown"
        idx = start_idx + len(docs)
        source_url = rec.get("source_url") or entry.get("primary_url")

        try:
            normalized = validate_messages(rec.get("messages"), doc_id=doc_id)
        except RoleContractError as exc:
            add_doc(idx, source=source, lang=lang, id=doc_id, line_no=lineno, chars=0, est_tokens=0)
            raw_msgs = rec.get("messages")
            raw_assistant = (
                sum(1 for m in raw_msgs if isinstance(m, dict) and m.get("role") == "assistant")
                if isinstance(raw_msgs, list) else 0
            )
            pre_rejected_by_idx[idx] = {
                "doc_id": doc_id, "source": source, "lang": lang, "line_no": lineno,
                "reason": exc.code, "error": str(exc), "stage": "role_contract",
                "expected_eos_targets": raw_assistant,
                "expected_canonical_tokens": None,
            }
            continue
        if normalized[-1]["role"] != "assistant" or len(normalized) % 2 != 0:
            add_doc(idx, source=source, lang=lang, id=doc_id, line_no=lineno, chars=0, est_tokens=0)
            pre_rejected_by_idx[idx] = {
                "doc_id": doc_id, "source": source, "lang": lang, "line_no": lineno,
                "reason": "LAST_ROLE_MUST_BE_ASSISTANT",
                "error": "dialog must consist of complete user/assistant turn pairs",
                "stage": "role_contract",
                "expected_eos_targets": sum(1 for m in normalized if m["role"] == "assistant"),
                "expected_canonical_tokens": None,
            }
            continue
        canonical = sft_canonical_messages({"messages": normalized})
        exact = sha256_str(canonical)
        if exact in seen_exact:
            first_idx, first_id = seen_exact[exact]
            add_doc(
                idx, source=source, lang=lang, id=doc_id, line_no=lineno, chars=0, est_tokens=0,
                exact_hash=exact, exact_dup_of=first_idx,
            )
            pre_rejected_by_idx[idx] = {
                "doc_id": doc_id, "source": source, "lang": lang, "line_no": lineno,
                "reason": "EXACT_DUPLICATE", "error": f"exact duplicate of {first_id}",
                "stage": "dedup", "duplicate_of": first_id,
                "expected_eos_targets": sum(1 for m in normalized if m["role"] == "assistant"),
                "_messages": normalized,
            }
            dropped_exact += 1
            continue
        seen_exact[exact] = (idx, doc_id)
        chars = sum(len(m["content"]) for m in normalized)
        est = max(1, int(chars / params["chars_per_token"]))
        near_text = _sft_near_text(normalized)
        near, sig, n_words = _near_signature_if_eligible(near_text, params)
        add_doc(
            idx, source=source, lang=lang, id=doc_id, line_no=lineno, chars=chars,
            est_tokens=est, keep=True, near=near, sig=sig, exact_hash=exact, n_words=n_words,
        )
        records_by_idx[idx] = {
            "id": doc_id, "doc_id": doc_id, "source": source, "source_id": source, "lang": lang,
            "source_url": source_url, "license": entry.get("license") or rec.get("license"),
            "license_id": entry.get("license_id"), "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"), "messages": normalized,
            "line_no": lineno,
            "provenance": _provenance(
                source_id=source, entry=entry, source_url=source_url, registry_sha256=registry_sha256,
            ),
        }
    return docs, records_by_idx, pre_rejected_by_idx, [], {"dropped_exact_sft": dropped_exact}


def _lsh_candidates(docs: Sequence[Dict[str, Any]], params: Dict[str, Any]) -> Tuple[set, Dict[str, Any]]:
    bands = params["lsh_bands"]
    rows = params["lsh_rows"]
    bins = params["minhash_bins"]
    if bands * rows != bins:
        raise BuilderError("DEDUP_PARAMS_INVALID", "lsh_bands * lsh_rows must equal minhash_bins")
    bucket_map: Dict[Any, List[int]] = collections.defaultdict(list)
    near_indices = [
        i for i, d in enumerate(docs)
        if d.get("keep", True) and d.get("near") and d.get("sig") is not None
    ]
    for i in near_indices:
        sig = docs[i]["sig"]
        corpus = docs[i]["corpus"]
        for b in range(bands):
            key = (corpus,) + tuple(sig[b * rows:(b + 1) * rows])
            bucket_map[key].append(i)
    candidates = set()
    skipped = 0
    max_bucket = params["lsh_max_bucket"]
    for vals in bucket_map.values():
        if len(vals) < 2:
            continue
        if len(vals) > max_bucket:
            skipped += 1
            continue
        for ai in range(len(vals)):
            for bi in range(ai + 1, len(vals)):
                a, b = vals[ai], vals[bi]
                candidates.add((a, b) if a < b else (b, a))
    return candidates, {
        "near_eligible": len(near_indices),
        "lsh_buckets": len(bucket_map),
        "candidate_pairs": len(candidates),
        "lsh_skipped_buckets": skipped,
    }


def _verify_near_candidates(
    docs: Sequence[Dict[str, Any]], candidates: set, near_texts: Dict[int, str],
    params: Dict[str, Any],
) -> Tuple[UnionFind, Dict[str, Any]]:
    uf = UnionFind(len(docs))
    stats = {
        "candidate_pairs": len(candidates), "near_pairs": 0,
        "jaccard_pairs": 0, "containment_pairs": 0,
        "blocked_short_containment": 0, "blocked_group_size": 0,
    }
    if not candidates:
        return uf, stats
    need = set()
    for a, b in candidates:
        need.add(a)
        need.add(b)
    shingle_sets: Dict[int, set] = {}
    for i in need:
        S, _ = shingle_hashes(near_texts.get(i, ""), params["shingle_words"])
        shingle_sets[i] = S
    for a, b in sorted(candidates):
        da, db = docs[a], docs[b]
        if not da.get("keep", True) or not db.get("keep", True):
            continue
        Sa, Sb = shingle_sets.get(a, set()), shingle_sets.get(b, set())
        if not Sa or not Sb:
            continue
        inter = len(Sa & Sb)
        union = len(Sa | Sb)
        jac = inter / union if union else 0.0
        cont = inter / min(len(Sa), len(Sb)) if min(len(Sa), len(Sb)) else 0.0
        is_near = False
        kind = None
        if jac >= params["jaccard_threshold"]:
            is_near = True
            kind = "jaccard"
        elif cont >= params["containment_threshold"] and jac >= params["containment_min_jaccard"]:
            words_a = int(da.get("n_words") or 0)
            words_b = int(db.get("n_words") or 0)
            if (
                min(words_a, words_b) >= params["min_containment_words"]
                and min(len(Sa), len(Sb)) >= params["min_shingles"]
            ):
                is_near = True
                kind = "containment"
            else:
                stats["blocked_short_containment"] += 1
        if not is_near:
            continue
        stats["near_pairs"] += 1
        stats["jaccard_pairs" if kind == "jaccard" else "containment_pairs"] += 1
        res = uf.union(a, b, max_group_size=params["max_group_size"])
        if res is None:
            stats["blocked_group_size"] += 1
    return uf, stats


def split_components(
    docs: Sequence[Dict[str, Any]],
    *,
    seed: int,
    val_fraction: float,
    params: Optional[Dict[str, Any]] = None,
    uf: Optional[UnionFind] = None,
    exact_dup_pairs: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[List[Optional[str]], Dict[str, Any]]:
    """Deterministic component-based train/val split (reuses legacy assign_split).

    Components are formed by exact/near-duplicate unions already encoded in
    ``uf`` / ``exact_dup_pairs`` (or derived from ``exact_hash`` when absent);
    all members of a component land in the same split, stratified by
    ``corpus|source|lang``.  Returns ``(assignment, stratum_report)``.
    """
    p = dict(DEFAULT_DEDUP_PARAMS)
    if params:
        p.update(params)
    p["seed"] = int(seed)
    p["val_fraction"] = float(val_fraction)
    n = len(docs)
    if uf is None:
        uf = UnionFind(n)
    pairs = list(exact_dup_pairs or [])
    if exact_dup_pairs is None:
        by_hash: Dict[Any, int] = {}
        for i, d in enumerate(docs):
            if not d.get("keep", True):
                continue
            h = d.get("exact_hash")
            if h is None:
                continue
            key = (d.get("corpus"), h)
            if key in by_hash:
                pairs.append((i, by_hash[key]))
            else:
                by_hash[key] = i
    assignment, _comp_info, stratum_report = assign_split(list(docs), uf, pairs, p)
    return assignment, stratum_report


# ---------------------------------------------------------------------------
# Pretrain / SFT builders (compute in memory; write only at the end)
# ---------------------------------------------------------------------------


def _empty_pretrain_stats() -> Dict[str, Any]:
    return {
        "docs": 0, "tokens": 0, "bytes": 0,
        "doc_tokens_min": None, "doc_tokens_max": 0,
        "by_source": {}, "by_lang": {},
    }


def _add_group_stat(container: Dict[str, Any], key: str, docs: int, tokens: int) -> None:
    ent = container.setdefault(key, {"docs": 0, "tokens": 0})
    ent["docs"] += docs
    ent["tokens"] += tokens


def _build_pretrain_outputs(
    pretrain_records: Sequence[Dict[str, Any]],
    pretrain_docs: Sequence[Dict[str, Any]],
    assignment: Sequence[Optional[str]],
    tokenizer: Any,
    seq_len: int,
) -> Dict[str, Any]:
    split_stats = {"train": _empty_pretrain_stats(), "val": _empty_pretrain_stats()}
    buffers = {"train": bytearray(), "val": bytearray()}
    chunk = 32
    for start in range(0, len(pretrain_records), chunk):
        recs = pretrain_records[start:start + chunk]
        try:
            encs = tokenizer.encode_batch([r["text"] for r in recs], add_special_tokens=False)
        except Exception as exc:
            raise BuilderError("TOKENIZATION_FAILED", f"pretrain tokenization failed: {exc}") from exc
        for offset, (rec, enc) in enumerate(zip(recs, encs)):
            doc_idx = start + offset
            split = assignment[doc_idx]
            if split not in ("train", "val"):
                raise BuilderError("INTERNAL_SPLIT_MISSING", f"pretrain doc {rec['id']} has no split assignment")
            doc = pretrain_docs[doc_idx]
            ids = list(enc.ids)
            if any((not isinstance(t, int)) or t < 0 or t >= VOCAB_SIZE for t in ids):
                raise BuilderError("TOKEN_ID_OUT_OF_RANGE", f"pretrain doc {rec['id']} has token id outside [0,{VOCAB_SIZE})")
            tokens = ids + [EOS_ID]
            arr = np.asarray(tokens, dtype="<u2")
            buffers[split].extend(arr.tobytes())
            st = split_stats[split]
            st["docs"] += 1
            st["tokens"] += len(tokens)
            n_doc = len(ids)
            st["doc_tokens_min"] = n_doc if st["doc_tokens_min"] is None else min(st["doc_tokens_min"], n_doc)
            st["doc_tokens_max"] = max(st["doc_tokens_max"], n_doc)
            _add_group_stat(st["by_source"], doc["source"], 1, len(tokens))
            _add_group_stat(st["by_lang"], doc["lang"], 1, len(tokens))
    blobs = {}
    for split in ("train", "val"):
        blobs[split] = bytes(buffers[split])
        split_stats[split]["bytes"] = len(blobs[split])
        if split_stats[split]["doc_tokens_min"] is None:
            split_stats[split]["doc_tokens_min"] = 0
        # cross-check byte/token relation
        if len(blobs[split]) % 2 != 0 or len(blobs[split]) // 2 != split_stats[split]["tokens"]:
            raise BuilderError("INTERNAL_PRETRAIN_SIZE", f"pretrain {split} byte/token mismatch")
    return {"blobs": blobs, "stats": split_stats}


def evaluate_th01_thresholds(
    metrics: Dict[str, Any], *, epoch_plan: Any, mode: str,
) -> Dict[str, Any]:
    """Descriptive fail-closed evaluation against owner-approved Q-TH-01 values.

    This never sets an approval/PASS verdict for training.  TH-01 remains open
    (residual overflow strategy and frozen-corpus dry-run not closed).
    """
    if mode not in ("DRY_RUN", "BUILT"):
        raise BuilderError("TH01_MODE_INVALID", f"mode must be DRY_RUN/BUILT, got {mode!r}")
    checks: Dict[str, Any] = {}
    for key in (
        "document_coverage", "eos_coverage",
        "full_prompt_response_share", "role_marker_preservation",
    ):
        val = metrics.get(key)
        valid = (
            isinstance(val, (int, float)) and not isinstance(val, bool)
            and math.isfinite(float(val))
        )
        fval = float(val) if valid else None
        threshold = float(TH01_THRESHOLDS[key])
        if fval is None:
            status = "MISSING"
        else:
            status = "PASS" if fval + 1e-12 >= threshold else "FAIL"
        checks[key] = {
            "threshold": threshold,
            "comparator": ">=",
            "value": fval,
            "status": status,
        }
    epochs_val = epoch_plan.get("epochs") if isinstance(epoch_plan, dict) else None
    if (
        isinstance(epochs_val, (int, float)) and not isinstance(epochs_val, bool)
        and math.isfinite(float(epochs_val))
    ):
        ev = float(epochs_val)
        epoch_status = "PASS" if ev + 1e-12 >= float(TH01_THRESHOLDS["min_epochs"]) else "FAIL"
    else:
        ev = None
        epoch_status = "NOT_EVALUATED"
    checks["epochs"] = {
        "threshold": float(TH01_THRESHOLDS["min_epochs"]),
        "comparator": ">=",
        "value": ev,
        "status": epoch_status,
        "reason": "PENDING_TH-09" if epoch_status == "NOT_EVALUATED" else None,
    }
    if mode == "DRY_RUN":
        dry = {
            "required_before_training": True,
            "value": True,
            "status": "EXECUTED_CANDIDATE_DRY_RUN_NOT_FROZEN_CORPUS",
            "reason": "V3_CORPUS_NOT_FROZEN",
        }
    else:
        dry = {
            "required_before_training": True,
            "value": None,
            "status": "NOT_VERIFIED",
            "reason": "PRE_TRAINING_FROZEN_CORPUS_DRY_RUN_EVIDENCE_NOT_RECORDED",
        }
    coverage_keys = (
        "document_coverage", "eos_coverage",
        "full_prompt_response_share", "role_marker_preservation",
    )
    numeric_fail = any(checks[k]["status"] == "FAIL" for k in coverage_keys)
    numeric_missing = any(checks[k]["status"] == "MISSING" for k in coverage_keys)
    if numeric_fail or epoch_status == "FAIL":
        overall = "THRESHOLDS_NOT_MET"
    elif numeric_missing:
        overall = "METRICS_UNAVAILABLE"
    elif epoch_status == "PASS" and dry["status"] == "PASS":
        overall = "THRESHOLDS_MET_NOT_APPROVAL"
    elif epoch_status == "PASS":
        overall = "NUMERIC_THRESHOLDS_MET_PENDING_DRY_RUN"
    elif dry["status"] == "PASS":
        overall = "NUMERIC_THRESHOLDS_MET_PENDING_EPOCH"
    else:
        overall = "NUMERIC_THRESHOLDS_MET_PENDING_EPOCH_AND_DRY_RUN"
    return {
        "schema": TH01_EVALUATION_SCHEMA,
        "thresholds_ref": "TH-01",
        "threshold_source": TH01_THRESHOLD_SOURCE,
        "thresholds": dict(TH01_THRESHOLDS),
        "mode": mode,
        "checks": checks,
        "dry_run": dry,
        "status": overall,
        "technical_verification": "NOT_VERIFIED",
        "residual_open_items": [
            "Q-TH-01 overflow strategy for long dialogs not selected by owner",
            "Frozen V3 corpus / pre-training dry-run evidence not available",
            "TH-09 epoch plan pending owner approval",
        ],
        "threshold_evaluation_does_not_authorize_training": True,
        "note": (
            "Descriptive evaluation against Q-TH-01 owner-approved values; "
            "never an approval, never closes TH-01 and never authorizes training."
        ),
    }


def _values_close_json(a: Any, b: Any, *, tol: float = 1e-12) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_values_close_json(a[k], b[k], tol=tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_close_json(x, y, tol=tol) for x, y in zip(a, b))
    return a == b


def _sft_full_dialog_units_stats(units: Sequence[Any]) -> Dict[str, Any]:
    assist = 0
    eos = 0
    for u in units:
        for t, m in zip(u.token_ids, u.mask):
            if m == 1:
                assist += 1
                if t == EOS_ID:
                    eos += 1
    return {"assistant_target_tokens": assist, "eos_target_tokens": eos}


def _build_sft_outputs(
    sft_records_by_idx: Dict[int, Dict[str, Any]],
    sft_docs: Sequence[Dict[str, Any]],
    pre_rejected_by_idx: Dict[int, Dict[str, Any]],
    assignment: Sequence[Optional[str]],
    tokenizer: Any,
    seq_len: int,
    overflow_policy: str,
    dedup_stats: Dict[str, Any],
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    if overflow_policy not in SFT_OVERFLOW_POLICIES:
        raise BuilderError(
            "OVERFLOW_POLICY_NOT_APPROVED",
            f"overflow policy {overflow_policy!r} is fail-closed; only {SFT_OVERFLOW_POLICIES} "
            "(reject full dialogs > seq_len) is implemented until Q-TH-01 residual is approved",
        )
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    valid_records: List[Dict[str, Any]] = []
    for idx in sorted(sft_records_by_idx):
        rec = sft_records_by_idx[idx]
        doc_id = rec["id"]
        meta_by_id[doc_id] = {
            "idx": idx, "doc_id": doc_id, "source": rec["source"], "lang": rec["lang"],
            "line_no": rec["line_no"], "split": assignment[idx], "rec": rec,
        }
        valid_records.append({"doc_id": doc_id, "messages": rec["messages"]})
    accepted_ids: set = set()
    # build_units validates roles again and rejects dialogs > seq_len; it does not mutate inputs.
    try:
        built = build_units(valid_records, tokenizer, seq_len)
    except RoleContractError as exc:
        raise BuilderError("ROLE_CONTRACT_UNEXPECTED", f"validated SFT record failed role contract: {exc}") from exc

    rejected: List[Dict[str, Any]] = []
    for idx, ent in pre_rejected_by_idx.items():
        expected_eos = int(ent.get("expected_eos_targets", 0) or 0)
        canonical_tokens = ent.get("expected_canonical_tokens")
        messages = ent.get("_messages")
        if messages is not None:
            try:
                serial = serialize_messages(
                    messages, tokenizer, doc_id=ent["doc_id"], require_assistant_ending=True,
                )
            except RoleContractError as exc:
                raise BuilderError("INTERNAL_SFT_REJECT_SERIAL", f"pre-rejected dialog serialization failed: {exc}") from exc
            canonical_tokens = len(serial["token_ids"])
            expected_eos = sum(1 for seg in serial["segments"] if seg["role"] == "assistant")
        rejected.append({
            "doc_id": ent["doc_id"], "source": ent.get("source"), "lang": ent.get("lang"),
            "line_no": ent.get("line_no", 0), "reason": ent["reason"],
            "error": ent.get("error", ""), "stage": ent.get("stage", "role_contract"),
            "expected_eos_targets": expected_eos,
            "expected_canonical_tokens": canonical_tokens,
        })
    for rej in built["rejected"]:
        doc_id = rej.get("doc_id")
        meta = meta_by_id.get(doc_id)
        if meta is None:
            raise BuilderError("INTERNAL_SFT_REJECT_UNKNOWN", f"rejected doc {doc_id!r} not found in SFT metadata")
        rejected.append({
            "doc_id": doc_id, "source": meta["source"], "lang": meta["lang"],
            "line_no": meta["line_no"], "reason": rej.get("reason", "UNKNOWN"),
            "error": rej.get("error", ""), "stage": "packing",
            "expected_eos_targets": int(rej.get("expected_eos_targets", 0) or 0),
            "expected_canonical_tokens": rej.get("expected_canonical_tokens"),
        })
    rejected.sort(key=lambda r: (int(r.get("line_no") or 0), str(r.get("doc_id"))))
    rejected_bytes = b"".join(json_line(r) for r in rejected)
    rejected_expected_eos_total = sum(int(r["expected_eos_targets"]) for r in rejected)
    rejected_expected_canonical_tokens_total = sum(
        int(r["expected_canonical_tokens"]) for r in rejected
        if isinstance(r.get("expected_canonical_tokens"), int)
    )
    rejected_role_valid_full_dialogs = sum(
        1 for r in rejected if isinstance(r.get("expected_canonical_tokens"), int)
    )

    units_by_split: Dict[str, List[Any]] = {"train": [], "val": []}
    for unit in built["units"]:
        meta = meta_by_id.get(unit.doc_id)
        if meta is None:
            raise BuilderError("INTERNAL_UNIT_UNKNOWN", f"unit doc {unit.doc_id!r} not in SFT metadata")
        split = meta["split"]
        if split not in ("train", "val"):
            raise BuilderError("INTERNAL_SPLIT_MISSING", f"SFT doc {unit.doc_id} has no split assignment")
        units_by_split[split].append(unit)
        accepted_ids.add(unit.doc_id)

    accepted_units = list(units_by_split["train"]) + list(units_by_split["val"])
    unit_core = _sft_full_dialog_units_stats(accepted_units)

    index_rows: List[Dict[str, Any]] = []
    out_tokens = {"train": b"", "val": b""}
    out_mask = {"train": b"", "val": b""}
    windows_by_split = {"train": 0, "val": 0}
    sft_stats: Dict[str, Any] = {}
    total_mask_ones = 0
    total_eos_in_windows = 0
    total_role_preserved = 0
    total_padding = 0
    total_assistant_turns = 0
    total_user_turns = 0
    total_user_eos = 0
    total_accepted_unit_tokens = 0

    for split in ("train", "val"):
        try:
            packed = pack_units(units_by_split[split], seq_len)
        except PackingStructureError as exc:
            raise BuilderError(exc.code, f"SFT {split} packing failed: {exc}") from exc
        except (ValueError, RuntimeError) as exc:
            raise BuilderError("PACKING_FAILED", f"SFT {split} packing failed: {exc}") from exc
        windows = packed["windows"]
        windows_by_split[split] = len(windows)
        tbuf = bytearray()
        mbuf = bytearray()
        split_mask = 0
        split_eos = 0
        split_role = 0
        split_pad = 0
        split_assistant_turns = 0
        split_user_turns = 0
        split_user_eos = 0
        split_unit_tokens = 0
        for w in windows:
            if len(w.token_ids) != seq_len or len(w.mask) != seq_len:
                raise BuilderError("PACKING_WINDOW_SIZE", f"SFT window {w.window_index} has wrong size")
            if any((not isinstance(t, int)) or t < 0 or t >= VOCAB_SIZE for t in w.token_ids):
                raise BuilderError("TOKEN_ID_OUT_OF_RANGE", f"SFT window {w.window_index} token id out of range")
            if any(m not in (0, 1) for m in w.mask):
                raise BuilderError("PACKING_MASK_INVALID", f"SFT window {w.window_index} mask has non-binary value")
            tarr = np.asarray(w.token_ids, dtype="<u2")
            marr = np.asarray(w.mask, dtype="u1")
            tbuf.extend(tarr.tobytes())
            mbuf.extend(marr.tobytes())
            digest = sha256_bytes(tarr.tobytes() + marr.tobytes())
            mask_ones = int(sum(w.mask))
            # Per-turn verification (role marker -> content -> EOS with correct mask).
            win_assistant_turns = 0
            win_user_turns = 0
            win_assistant_eos = 0
            win_user_eos = 0
            win_preserved = 0
            win_unit_tokens = 0
            for u in w.units:
                try:
                    parsed = parse_unit_turns(w.token_ids, w.mask, u["start"], u["end"])
                except PackingStructureError as exc:
                    raise BuilderError(
                        exc.code,
                        f"SFT window {w.window_index} unit {u.get('doc_id')!r}: {exc.message}",
                    ) from exc
                win_assistant_turns += parsed["assistant_turns"]
                win_user_turns += parsed["user_turns"]
                win_assistant_eos += parsed["assistant_eos_tokens"]
                win_user_eos += parsed["user_eos_tokens"]
                win_preserved += parsed["role_marker_preserved_tokens"]
                win_unit_tokens += parsed["unit_tokens"]
            units_end = w.units[-1]["end"] if w.units else 0
            if any(int(m) != 0 for m in w.mask[units_end:]) or any(
                int(t) != EOS_ID for t in w.token_ids[units_end:]
            ):
                raise BuilderError("SFT_PADDING_INVALID", f"SFT window {w.window_index}: bad trailing padding")
            if win_preserved != mask_ones:
                raise BuilderError("ROLE_MARKER_MISMATCH", f"SFT window {w.window_index}: role-marker coverage != label tokens")
            if win_assistant_eos != sum(1 for t, m in zip(w.token_ids, w.mask) if m == 1 and t == EOS_ID):
                raise BuilderError("EOS_TARGET_MISMATCH", f"SFT window {w.window_index}: assistant EOS count mismatch")
            units_info = []
            for u in w.units:
                meta = meta_by_id.get(u["doc_id"])
                if meta is None:
                    raise BuilderError("INTERNAL_UNIT_UNKNOWN", f"index unit {u['doc_id']!r} unknown")
                units_info.append({
                    "doc_id": u["doc_id"], "source": meta["source"], "lang": meta["lang"],
                    "direction": SFT_DIRECTION, "unit_index": u["unit_index"],
                    "kind": u["kind"], "start": u["start"], "end": u["end"],
                    "complete": bool(u["complete"]),
                })
            index_rows.append({
                "split": split, "window_index": w.window_index, "window_sha256": digest,
                "units": units_info, "pad_tokens": w.pad_tokens,
                "assistant_target_tokens": mask_ones, "eos_target_tokens": win_assistant_eos,
                "label_tokens_with_role_marker": win_preserved, "label_tokens_total": mask_ones,
                "assistant_turns": win_assistant_turns, "user_turns": win_user_turns,
                "assistant_eos_tokens": win_assistant_eos, "user_eos_tokens": win_user_eos,
            })
            split_mask += mask_ones
            split_eos += win_assistant_eos
            split_role += win_preserved
            split_pad += w.pad_tokens
            split_assistant_turns += win_assistant_turns
            split_user_turns += win_user_turns
            split_user_eos += win_user_eos
            split_unit_tokens += win_unit_tokens
        out_tokens[split] = bytes(tbuf)
        out_mask[split] = bytes(mbuf)
        expected_tokens = len(windows) * seq_len
        if len(out_tokens[split]) != expected_tokens * 2 or len(out_mask[split]) != expected_tokens:
            raise BuilderError("INTERNAL_SFT_SIZE", f"SFT {split} bin size mismatch")
        label_tokens = sum(sum(u.mask) for u in units_by_split[split])
        sft_stats[split] = {
            "docs": len(units_by_split[split]), "windows": len(windows),
            "tokens": expected_tokens, "mask_ones": split_mask,
            "eos_targets": split_eos, "pad_tokens": split_pad,
            "bytes_tokens": len(out_tokens[split]), "bytes_mask": len(out_mask[split]),
            "by_direction": {SFT_DIRECTION: {"docs": len(units_by_split[split]), "label_tokens": label_tokens}},
        }
        total_mask_ones += split_mask
        total_eos_in_windows += split_eos
        total_role_preserved += split_role
        total_padding += split_pad
        total_assistant_turns += split_assistant_turns
        total_user_turns += split_user_turns
        total_user_eos += split_user_eos
        total_accepted_unit_tokens += split_unit_tokens

    if unit_core["eos_target_tokens"] != total_eos_in_windows:
        raise BuilderError(
            "EOS_TARGET_MISMATCH",
            f"accepted units have {unit_core['eos_target_tokens']} EOS targets, windows have {total_eos_in_windows}",
        )
    if total_mask_ones != unit_core["assistant_target_tokens"]:
        raise BuilderError("LABEL_TOKEN_MISMATCH", "window label tokens != accepted units assistant target tokens")
    if total_role_preserved != total_mask_ones:
        raise BuilderError("ROLE_MARKER_MISMATCH", "role-marker-preserved tokens != total label tokens")
    accepted_unit_tokens_total = sum(len(u.token_ids) for u in accepted_units)
    if total_accepted_unit_tokens != accepted_unit_tokens_total:
        raise BuilderError("UNIT_TOKEN_MISMATCH", "window unit tokens != accepted unit token total")

    docs_total = len(sft_docs)
    docs_accepted = len(accepted_units)
    docs_rejected = len(rejected)
    if docs_accepted + docs_rejected != docs_total:
        raise BuilderError(
            "DOC_ACCOUNTING_MISMATCH",
            f"docs_accepted={docs_accepted} + rejected={docs_rejected} != docs_total={docs_total}",
        )

    # Group stats by source / language.
    label_by_id = {u.doc_id: sum(u.mask) for u in accepted_units}

    def _group_stats(field: str) -> Dict[str, Any]:
        agg: Dict[str, Any] = {}
        for d in sft_docs:
            key = str(d.get(field) or "unknown")
            ent = agg.setdefault(key, {"docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0})
            ent["docs_total"] += 1
        for uid in accepted_ids:
            meta = meta_by_id[uid]
            key = str(meta[field] or "unknown")
            ent = agg.setdefault(key, {"docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0})
            ent["docs_accepted"] += 1
            ent["label_tokens"] += label_by_id.get(uid, 0)
        for r in rejected:
            key = str(r.get(field) or "unknown")
            ent = agg.setdefault(key, {"docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0})
            ent["docs_rejected"] += 1
        return dict(sorted(agg.items()))

    rejected_reasons = collections.Counter(r["reason"] for r in rejected)
    windows_total = windows_by_split["train"] + windows_by_split["val"]
    label_tokens_total = total_mask_ones
    document_coverage = (docs_accepted / docs_total) if docs_total else 0.0
    corpus_eos_targets_total = total_eos_in_windows + rejected_expected_eos_total
    eos_coverage = (total_eos_in_windows / corpus_eos_targets_total) if corpus_eos_targets_total else 0.0
    corpus_role_valid_tokens_total = accepted_unit_tokens_total + rejected_expected_canonical_tokens_total
    full_prompt_response_share = (
        accepted_unit_tokens_total / corpus_role_valid_tokens_total
        if corpus_role_valid_tokens_total else 0.0
    )
    role_marker_preservation = (
        total_role_preserved / label_tokens_total if label_tokens_total else 0.0
    )
    padding_ratio = (total_padding / (windows_total * seq_len)) if windows_total else 0.0
    full_dialog_units_total = docs_accepted + rejected_role_valid_full_dialogs
    epoch_plan = {
        "planned_steps": None, "batch_size": None, "grad_accum": None, "epochs": None,
        "status": "PENDING_TH-09",
    }
    threshold_metrics = {
        "document_coverage": document_coverage,
        "eos_coverage": eos_coverage,
        "full_prompt_response_share": full_prompt_response_share,
        "role_marker_preservation": role_marker_preservation,
    }
    threshold_evaluation = evaluate_th01_thresholds(
        threshold_metrics, epoch_plan=epoch_plan, mode="DRY_RUN" if dry_run else "BUILT",
    )
    ledger = {
        "ledger_version": LEDGER_VERSION,
        "mode": "DRY_RUN" if dry_run else "BUILT",
        "seq_len": seq_len,
        "overflow_policy": overflow_policy,
        "docs_total": docs_total,
        "docs_accepted": docs_accepted,
        "docs_rejected": docs_rejected,
        "document_coverage": document_coverage,
        "full_dialog_units": docs_accepted,
        "full_dialog_units_total": full_dialog_units_total,
        "turn_pair_units": 0,
        "windows_train": windows_by_split["train"],
        "windows_val": windows_by_split["val"],
        "assistant_target_tokens": total_mask_ones,
        "assistant_turns_in_windows": total_assistant_turns,
        "user_turns_in_windows": total_user_turns,
        "eos_targets_total": corpus_eos_targets_total,
        "eos_targets_in_accepted_units": unit_core["eos_target_tokens"],
        "eos_targets_in_rejected_docs": rejected_expected_eos_total,
        "eos_targets_in_windows": total_eos_in_windows,
        "eos_coverage": eos_coverage,
        "assistant_eos_tokens_in_windows": total_eos_in_windows,
        "user_eos_tokens_in_windows": total_user_eos,
        "eos_tokens_mask1_in_windows": total_eos_in_windows,
        "eos_tokens_mask0_in_windows": total_user_eos + total_padding,
        "full_prompt_response_units": docs_accepted,
        "full_prompt_response_units_total": full_dialog_units_total,
        "full_prompt_response_tokens_total": corpus_role_valid_tokens_total,
        "full_prompt_response_tokens_in_windows": accepted_unit_tokens_total,
        "full_prompt_response_share": full_prompt_response_share,
        "label_tokens_total": label_tokens_total,
        "role_marker_preserved_tokens": total_role_preserved,
        "role_marker_preservation": role_marker_preservation,
        "padding_tokens": total_padding,
        "padding_ratio": padding_ratio,
        "rejected_by_reason": dict(sorted(rejected_reasons.items())),
        "by_source": _group_stats("source"),
        "by_lang": _group_stats("lang"),
        "rejected_dialogs_ref": {
            "path": "sft_rejected.jsonl", "bytes": len(rejected_bytes),
            "sha256": sha256_bytes(rejected_bytes), "count": len(rejected),
        },
        "thresholds_ref": "TH-01",
        "threshold_evaluation": threshold_evaluation,
        "epoch_plan": epoch_plan,
        "status": "CANDIDATE",
    }
    index_bytes = b"".join(json_line(r) for r in index_rows)
    return {
        "out_tokens": out_tokens, "out_mask": out_mask, "windows_by_split": windows_by_split,
        "sft_stats": sft_stats, "index_rows": index_rows, "index_bytes": index_bytes,
        "ledger": ledger, "rejected": rejected, "rejected_bytes": rejected_bytes,
        "accepted_ids": accepted_ids, "meta_by_id": meta_by_id, "accepted_units": accepted_units,
        "dedup": dedup_stats,
    }


def _blob_fingerprint(root: Path, path: Path, data: bytes, *, what: str = "output", **extra: Any) -> Dict[str, Any]:
    ent = {
        "path": _rel_under_root(path, root, what=what),
        "bytes": len(data),
        "sha256": sha256_bytes(data),
    }
    ent.update(extra)
    return ent


def _write_outputs(files: Sequence[Tuple[Path, bytes]]) -> None:
    written: List[Path] = []
    try:
        for path, data in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp-v3build")
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            written.append(path)
    except Exception:
        for p in written:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise


def build_v3_dataset(args: Any, *, now_utc: Optional[str] = None) -> Dict[str, Any]:
    """Run preflight + dry-run or authorized real build.

    ``args`` may be an argparse Namespace or a dict.  Real build is fail-closed
    without ``owner_approval`` (all required decisions APPROVED) and
    non-empty ``notice``; ``dry_run`` writes nothing at all.
    """
    root = Path(str(_arg(args, "root", str(PROJECT_ROOT)))).resolve()
    dry_run = bool(_arg(args, "dry_run", False))

    registry_p = _resolve(root, _arg(args, "registry", "techcore_unified_dataset/source_registry.json"), must_exist=True, what="registry")
    unified_p = _resolve(root, _arg(args, "unified_manifest", "techcore_unified_dataset/manifest.json"), must_exist=True, what="unified_manifest")
    pretrain_p = _resolve(root, _arg(args, "pretrain_input", "data/processed_v2/pretrain.jsonl"), must_exist=True, what="pretrain_input")
    sft_p = _resolve(root, _arg(args, "sft_input", "data/processed_v2/sft_raw.jsonl"), must_exist=True, what="sft_input")
    tokenizer_p = _resolve(root, _arg(args, "tokenizer", "data/tokenizer.json"), must_exist=True, what="tokenizer")
    out_processed = _resolve(root, _arg(args, "out_processed", "data/processed_v3"), what="out_processed")
    out_split = _resolve(root, _arg(args, "out_split", "data/splits/v3"), what="out_split")

    qi_arg = _arg(args, "quarantine_index", None)
    if qi_arg is None:
        cand = unified_p.parent / "quarantine" / "INDEX.json"
        q_index_p = cand.resolve() if cand.is_file() else None
    else:
        q_index_p = _resolve(root, qi_arg, must_exist=True, what="quarantine_index")

    sources_arg = _arg(args, "sources", None)
    if sources_arg is None:
        sources = list(ALLOWLIST_V3)
    elif isinstance(sources_arg, str):
        sources = [s.strip() for s in sources_arg.split(",") if s.strip()]
    else:
        sources = [str(s).strip() for s in sources_arg if str(s).strip()]
    if not sources:
        raise BuilderError("ALLOWLIST_EMPTY", "source allowlist must not be empty")
    if len(set(sources)) != len(sources):
        raise BuilderError("ALLOWLIST_DUPLICATE", "source allowlist contains duplicates")
    for s in sources:
        if s not in ALLOWLIST_V3:
            raise BuilderError(
                "SOURCE_NOT_ALLOWED",
                f"source {s!r} is not in the V3 allowlist {ALLOWLIST_V3}; excluded sources are refused",
            )

    seq_len = _arg(args, "seq_len", DEFAULT_SEQ_LEN)
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 8:
        raise BuilderError("INVALID_SEQ_LEN", f"seq_len must be an integer >= 8, got {seq_len!r}")
    overflow_policy = _arg(args, "overflow_policy", "reject")
    if overflow_policy not in SFT_OVERFLOW_POLICIES:
        raise BuilderError(
            "OVERFLOW_POLICY_NOT_APPROVED",
            f"overflow policy {overflow_policy!r} is fail-closed; only {SFT_OVERFLOW_POLICIES} "
            "is implemented until owner decision Q-TH-01 residual is approved",
        )
    try:
        val_fraction = float(_arg(args, "val_fraction", DEFAULT_VAL_FRACTION))
    except (TypeError, ValueError) as exc:
        raise BuilderError("INVALID_VAL_FRACTION", "val_fraction must be a number in [0,1]") from exc
    if not (0.0 <= val_fraction <= 1.0):
        raise BuilderError("INVALID_VAL_FRACTION", f"val_fraction must be in [0,1], got {val_fraction}")
    seed = _arg(args, "seed", DEFAULT_SEED)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BuilderError("INVALID_SEED", f"seed must be an integer, got {seed!r}")

    _validate_output_paths(root, out_processed, out_split, check_empty=not dry_run)

    approval = None
    notice_p = None
    notice_fp = None
    notice_bytes = b""
    if not dry_run:
        approval_arg = _arg(args, "owner_approval", None)
        if approval_arg is None:
            raise BuilderError(
                "OWNER_APPROVAL_MISSING",
                "V3 production build is fail-closed: --owner-approval JSON is required with "
                f"approved decisions {', '.join(REQUIRED_OWNER_DECISIONS)} "
                "(Q-SCOPE-01, Q-DATA-06, Q-TH-01, Q-LEG-03, TH-09)",
            )
        approval_p = Path(str(approval_arg))
        if not approval_p.is_absolute():
            approval_p = root / approval_p
        approval = load_owner_approval(approval_p.resolve())
        notice_arg = _arg(args, "notice", None)
        if notice_arg is None:
            raise BuilderError(
                "NOTICE_MISSING",
                "real V3 build requires --notice <NOTICE/attribution file> (Q-LEG-03 / attribution obligations); "
                "no production dataset may be written before legal conditions are confirmed",
            )
        notice_p = _resolve(root, notice_arg, must_exist=True, what="notice")
        _rel_under_root(notice_p, root, what="notice")
        notice_bytes = notice_p.read_bytes()
        if not notice_bytes.strip():
            raise BuilderError("NOTICE_EMPTY", f"NOTICE/attribution file is empty: {notice_p}")
        notice_fp = _fingerprint(notice_p, root, what="notice")

    registry = load_registry(registry_p)
    registry_fp = _fingerprint(registry_p, root, what="registry")
    unified_raw = _load_json_file(unified_p, code="UNIFIED_MANIFEST")
    unified_fp = _fingerprint(unified_p, root, what="unified_manifest")
    unified = {"raw": unified_raw, "sha256": unified_fp["sha256"], "bytes": unified_fp["bytes"], "path": str(unified_p)}
    q_index_raw = None
    q_fp = None
    if q_index_p is not None:
        q_index_raw = _load_json_file(q_index_p, code="QUARANTINE_INDEX")
        q_fp = _fingerprint(q_index_p, root, what="quarantine_index")
    qi_for_preflight = dict(q_index_raw or {})
    if q_fp:
        qi_for_preflight["sha256"] = q_fp["sha256"]
    preflight = preflight_sources(sources, registry, unified, quarantine_index=qi_for_preflight)

    try:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_p))
    except Exception as exc:
        raise BuilderError("TOKENIZER_LOAD_FAILED", f"cannot load tokenizer {tokenizer_p}: {exc}") from exc
    tok_fp = _fingerprint(tokenizer_p, root, what="tokenizer")
    try:
        tok_eos = tokenizer.token_to_id("<|eos|>")
        tok_user = tokenizer.token_to_id("<|user|>")
        tok_asst = tokenizer.token_to_id("<|assistant|>")
        tok_vocab = tokenizer.get_vocab_size()
    except Exception as exc:
        raise BuilderError("TOKENIZER_LOAD_FAILED", f"tokenizer metadata failed: {exc}") from exc
    if tok_vocab != VOCAB_SIZE or (tok_eos, tok_user, tok_asst) != (EOS_ID, USER_ID, ASSISTANT_ID):
        raise BuilderError(
            "TOKENIZER_CONTRACT_MISMATCH",
            f"tokenizer contract mismatch: vocab={tok_vocab}, eos/user/assistant={(tok_eos, tok_user, tok_asst)}",
        )
    tokenizer_manifest = {
        **tok_fp, "vocab_size": tok_vocab,
        "eos_id": EOS_ID, "user_id": USER_ID, "assistant_id": ASSISTANT_ID,
    }

    pretrain_fp = _fingerprint(pretrain_p, root, what="pretrain_input")
    sft_fp = _fingerprint(sft_p, root, what="sft_input")
    pretrain_sources = [s for s in sources if s in PRETRAIN_SOURCES_V3]
    sft_sources = [s for s in sources if s in SFT_SOURCES_V3]
    dedup_params = dict(DEFAULT_DEDUP_PARAMS)
    split_params = dict(dedup_params)
    split_params["seed"] = seed
    split_params["val_fraction"] = val_fraction

    excluded_counts: Dict[str, int] = {}
    pretrain_records, pretrain_docs, exact_pairs, pretrain_meta = _scan_pretrain_file(
        pretrain_p, pretrain_sources, registry, registry_fp["sha256"], dedup_params, excluded_counts,
    )
    sft_docs, sft_records_by_idx, sft_pre_rej, _sft_unused, sft_meta = _scan_sft_file(
        sft_p, sft_sources, registry, registry_fp["sha256"], dedup_params, excluded_counts,
        start_idx=len(pretrain_docs),
    )
    docs = list(pretrain_docs) + list(sft_docs)
    candidates, lsh_stats = _lsh_candidates(docs, split_params)
    need: set = set()
    for a, b in candidates:
        need.add(a)
        need.add(b)
    near_texts: Dict[int, str] = {}
    n_pre = len(pretrain_docs)
    for i in need:
        if i < n_pre:
            near_texts[i] = pretrain_records[i]["text"]
        else:
            rec = sft_records_by_idx.get(i)
            near_texts[i] = _sft_near_text(rec["messages"]) if rec is not None else ""
    uf, near_stats = _verify_near_candidates(docs, candidates, near_texts, split_params)
    assignment, comp_info, stratum_report = assign_split(docs, uf, exact_pairs, split_params)
    cross = sum(1 for c in comp_info if len({assignment[m] for m in c["members"]}) > 1)
    if cross:
        raise BuilderError("SPLIT_COMPONENT_CROSSES_SPLIT", f"{cross} duplicate components span train and val")
    pre_out = _build_pretrain_outputs(pretrain_records, pretrain_docs, assignment, tokenizer, seq_len)

    dedup_stats = {
        "pretrain_exact_duplicates_linked": pretrain_meta["exact_duplicates_linked"],
        "sft_exact_duplicates_dropped": sft_meta["dropped_exact_sft"],
        "near_eligible": lsh_stats["near_eligible"],
        "lsh_buckets": lsh_stats["lsh_buckets"],
        "lsh_skipped_buckets": lsh_stats["lsh_skipped_buckets"],
        "candidate_pairs": near_stats["candidate_pairs"],
        "near_pairs": near_stats["near_pairs"],
        "jaccard_pairs": near_stats["jaccard_pairs"],
        "containment_pairs": near_stats["containment_pairs"],
        "blocked_short_containment": near_stats["blocked_short_containment"],
        "blocked_group_size": near_stats["blocked_group_size"],
    }
    sft_out = _build_sft_outputs(
        sft_records_by_idx, sft_docs, sft_pre_rej, assignment, tokenizer,
        seq_len, overflow_policy, dedup_stats, dry_run=dry_run,
    )

    # Train/val doc-id disjointness check (integrity evidence).
    train_ids = {d["id"] for i, d in enumerate(docs) if d.get("keep", True) and assignment[i] == "train"}
    val_ids = {d["id"] for i, d in enumerate(docs) if d.get("keep", True) and assignment[i] == "val"}
    if train_ids & val_ids:
        raise BuilderError("SPLIT_ID_OVERLAP", f"train/val doc-id overlap: {sorted(train_ids & val_ids)[:5]}")
    excluded_present = sorted(set(excluded_counts) & set(sources))
    if excluded_present:
        raise BuilderError("INTERNAL_EXCLUDED_PRESENT", f"excluded source leaked into allowlist: {excluded_present}")

    ledger = dict(sft_out["ledger"])
    ledger["split_manifest_sha256"] = None

    # Planned/actual output fingerprints for dry-run report.
    planned_outputs = {
        "pretrain_train_bin": _blob_fingerprint(root, out_split / "pretrain_train.bin", pre_out["blobs"]["train"], what="output", tokens=pre_out["stats"]["train"]["tokens"], docs=pre_out["stats"]["train"]["docs"]),
        "pretrain_val_bin": _blob_fingerprint(root, out_split / "pretrain_val.bin", pre_out["blobs"]["val"], what="output", tokens=pre_out["stats"]["val"]["tokens"], docs=pre_out["stats"]["val"]["docs"]),
        "sft_train_tokens_bin": _blob_fingerprint(root, out_split / "sft_train_tokens.bin", sft_out["out_tokens"]["train"], what="output", tokens=sft_out["sft_stats"]["train"]["tokens"], windows=sft_out["windows_by_split"]["train"]),
        "sft_train_mask_bin": _blob_fingerprint(root, out_split / "sft_train_mask.bin", sft_out["out_mask"]["train"], what="output", tokens=sft_out["sft_stats"]["train"]["tokens"], windows=sft_out["windows_by_split"]["train"]),
        "sft_val_tokens_bin": _blob_fingerprint(root, out_split / "sft_val_tokens.bin", sft_out["out_tokens"]["val"], what="output", tokens=sft_out["sft_stats"]["val"]["tokens"], windows=sft_out["windows_by_split"]["val"]),
        "sft_val_mask_bin": _blob_fingerprint(root, out_split / "sft_val_mask.bin", sft_out["out_mask"]["val"], what="output", tokens=sft_out["sft_stats"]["val"]["tokens"], windows=sft_out["windows_by_split"]["val"]),
    }
    if dry_run:
        dry = {
            "status": "DRY_RUN_OK", "dry_run": True, "written": [],
            "split_version": SPLIT_VERSION, "seq_len": seq_len, "overflow_policy": overflow_policy,
            "sources": sources,
            "preflight": {"allowlist": preflight["allowlist"], "quarantine_guard": preflight["quarantine_guard"]},
            "dedup": dedup_stats,
            "strata": stratum_report,
            "stats": {"pretrain": pre_out["stats"], "sft": sft_out["sft_stats"]},
            "th01_ledger": ledger,
            "rejected": sft_out["rejected"],
            "outputs_planned": planned_outputs,
            "excluded_sources": dict(sorted(excluded_counts.items())),
            "no_files_written": True,
        }
        return dry

    # --- Real build (authorized above) -----------------------------------
    assert approval is not None and notice_fp is not None
    pretrain_rows: List[bytes] = []
    for idx, rec in enumerate(pretrain_records):
        split = assignment[idx]
        row = {
            "dataset_version": "v3", "split_version": SPLIT_VERSION,
            "id": rec["id"], "doc_id": rec["doc_id"], "source": rec["source"],
            "source_id": rec["source_id"], "lang": rec["lang"],
            "source_url": rec["source_url"], "license": rec["license"],
            "license_id": rec["license_id"], "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"), "stage": "pretrain",
            "split": split, "text": rec["text"], "provenance": rec["provenance"],
        }
        pretrain_rows.append(json_line(row))
    sft_rows: List[bytes] = []
    for idx in sorted(sft_records_by_idx):
        rec = sft_records_by_idx[idx]
        if rec["id"] not in sft_out["accepted_ids"]:
            continue
        meta = sft_out["meta_by_id"][rec["id"]]
        row = {
            "dataset_version": "v3", "split_version": SPLIT_VERSION,
            "id": rec["id"], "doc_id": rec["doc_id"], "source": rec["source"],
            "source_id": rec["source_id"], "lang": rec["lang"],
            "source_url": rec["source_url"], "license": rec["license"],
            "license_id": rec["license_id"], "license_verified": True,
            "retrieved_at": rec.get("retrieved_at"), "stage": "sft",
            "split": meta["split"], "direction": SFT_DIRECTION, "synthetic": False,
            "messages": rec["messages"], "provenance": rec["provenance"],
        }
        sft_rows.append(json_line(row))
    excluded_blob = pretty_json_bytes({
        "schema": "techcore.v3.excluded_by_allowlist/1",
        "allowlist": sources,
        "excluded_sources": dict(sorted(excluded_counts.items())),
        "note": "Excluded sources were not tokenized and are not part of V3 outputs.",
    })
    processed_blobs = {
        "pretrain_jsonl": b"".join(pretrain_rows),
        "sft_v3_jsonl": b"".join(sft_rows),
        "excluded_by_allowlist_json": excluded_blob,
    }
    processed_paths = {k: out_processed / PROCESSED_FILENAMES[k] for k in REQUIRED_PROCESSED_KEYS}
    processed_outputs = {
        "pretrain_jsonl": _blob_fingerprint(root, processed_paths["pretrain_jsonl"], processed_blobs["pretrain_jsonl"], what="processed_output", rows=len(pretrain_rows)),
        "sft_v3_jsonl": _blob_fingerprint(root, processed_paths["sft_v3_jsonl"], processed_blobs["sft_v3_jsonl"], what="processed_output", rows=len(sft_rows)),
        "excluded_by_allowlist_json": _blob_fingerprint(root, processed_paths["excluded_by_allowlist_json"], processed_blobs["excluded_by_allowlist_json"], what="processed_output", excluded_sources=len(excluded_counts)),
    }
    if len(sft_rows) != ledger["docs_accepted"]:
        raise BuilderError("INTERNAL_PROCESSED_COUNT", f"SFT processed rows {len(sft_rows)} != accepted {ledger['docs_accepted']}")

    manifest: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "split_version": SPLIT_VERSION,
        "algorithm": {
            "name": ALGORITHM_NAME, "version": ALGORITHM_VERSION,
            "description": "V3 allowlist/quarantine preflight + exact/near-duplicate components + stratified split + conversation-aware full-dialog packing + TH-01 ledger",
        },
        "seed": seed,
        "params": {
            "seq_len": seq_len, "overflow_policy": overflow_policy,
            "val_fraction": val_fraction, "dedup": dict(dedup_params),
        },
        "tokenizer": tokenizer_manifest,
        "builder": builder_fingerprint(),
        "sources": preflight["sources"],
        "required_owner_decisions": list(REQUIRED_OWNER_DECISIONS),
        "approval_refs": dict(approval["refs"]),
        "inputs": {
            "pretrain": pretrain_fp, "sft_raw": sft_fp,
            "registry": registry_fp, "unified_manifest": unified_fp,
            **({"quarantine_index": q_fp} if q_fp else {}),
        },
        "notice": notice_fp,
        "quarantine_guard": preflight["quarantine_guard"],
        "dedup": dedup_stats,
        "strata": stratum_report,
        "stats": {"pretrain": pre_out["stats"], "sft": sft_out["sft_stats"]},
        "integrity": {
            "train_val_disjoint": True,
            "train_val_disjoint_by_component": True,
            "duplicate_components_cross_split": 0,
            "train_val_doc_id_overlap": 0,
            "excluded_sources_present": [],
            "sft_turn_pair_units": 0,
        },
        "status": "CANDIDATE",
    }
    core_view = {k: v for k, v in manifest.items() if k not in {"manifest_id", "manifest_core_sha256", "outputs", "processed_outputs", "created_utc"}}
    core_sha = sha256_json(core_view)
    manifest["manifest_core_sha256"] = core_sha
    ledger["split_manifest_sha256"] = core_sha
    ledger_bytes = pretty_json_bytes(ledger)
    index_bytes = sft_out["index_bytes"]
    rejected_bytes = sft_out["rejected_bytes"]

    split_paths = {k: out_split / OUTPUT_FILENAMES[k] for k in REQUIRED_OUTPUT_KEYS}
    outputs: Dict[str, Any] = {}
    outputs["pretrain_train_bin"] = _blob_fingerprint(root, split_paths["pretrain_train_bin"], pre_out["blobs"]["train"], what="output", role="pretrain_train_bin", dtype="uint16", tokens=pre_out["stats"]["train"]["tokens"], docs=pre_out["stats"]["train"]["docs"], eos_token_id=EOS_ID)
    outputs["pretrain_val_bin"] = _blob_fingerprint(root, split_paths["pretrain_val_bin"], pre_out["blobs"]["val"], what="output", role="pretrain_val_bin", dtype="uint16", tokens=pre_out["stats"]["val"]["tokens"], docs=pre_out["stats"]["val"]["docs"], eos_token_id=EOS_ID)
    for split in ("train", "val"):
        outputs[f"sft_{split}_tokens_bin"] = _blob_fingerprint(root, split_paths[f"sft_{split}_tokens_bin"], sft_out["out_tokens"][split], what="output", role=f"sft_{split}_tokens_bin", dtype="uint16", tokens=sft_out["sft_stats"][split]["tokens"], windows=sft_out["sft_stats"][split]["windows"], docs=sft_out["sft_stats"][split]["docs"])
        outputs[f"sft_{split}_mask_bin"] = _blob_fingerprint(root, split_paths[f"sft_{split}_mask_bin"], sft_out["out_mask"][split], what="output", role=f"sft_{split}_mask_bin", dtype="uint8", tokens=sft_out["sft_stats"][split]["tokens"], windows=sft_out["sft_stats"][split]["windows"])
    outputs["sft_windows_index_jsonl"] = _blob_fingerprint(root, split_paths["sft_windows_index_jsonl"], index_bytes, what="output", role="sft_windows_index", rows=len(sft_out["index_rows"]))
    outputs["sft_th01_ledger_json"] = _blob_fingerprint(root, split_paths["sft_th01_ledger_json"], ledger_bytes, what="output", role="sft_th01_ledger", ledger_version=LEDGER_VERSION)
    outputs["sft_rejected_jsonl"] = _blob_fingerprint(root, split_paths["sft_rejected_jsonl"], rejected_bytes, what="output", role="sft_rejected", rows=len(sft_out["rejected"]))
    manifest["outputs"] = outputs
    manifest["processed_outputs"] = processed_outputs
    manifest["created_utc"] = _utc_now(now_utc)
    manifest_id = sha256_json(manifest)
    manifest["manifest_id"] = manifest_id
    manifest_bytes = pretty_json_bytes(manifest)

    files: List[Tuple[Path, bytes]] = []
    for k in REQUIRED_PROCESSED_KEYS:
        files.append((processed_paths[k], processed_blobs[k]))
    for k in REQUIRED_OUTPUT_KEYS:
        if k == "sft_windows_index_jsonl":
            files.append((split_paths[k], index_bytes))
        elif k == "sft_th01_ledger_json":
            files.append((split_paths[k], ledger_bytes))
        elif k == "sft_rejected_jsonl":
            files.append((split_paths[k], rejected_bytes))
        elif k == "pretrain_train_bin":
            files.append((split_paths[k], pre_out["blobs"]["train"]))
        elif k == "pretrain_val_bin":
            files.append((split_paths[k], pre_out["blobs"]["val"]))
        elif k == "sft_train_tokens_bin":
            files.append((split_paths[k], sft_out["out_tokens"]["train"]))
        elif k == "sft_train_mask_bin":
            files.append((split_paths[k], sft_out["out_mask"]["train"]))
        elif k == "sft_val_tokens_bin":
            files.append((split_paths[k], sft_out["out_tokens"]["val"]))
        elif k == "sft_val_mask_bin":
            files.append((split_paths[k], sft_out["out_mask"]["val"]))
    files.append((out_split / "manifest.json", manifest_bytes))
    _write_outputs(files)
    return {
        "status": "BUILT", "dry_run": False, "written": [str(p) for p, _ in files],
        "manifest": manifest["manifest_id"],
        "manifest_id": manifest["manifest_id"],
        "manifest_core_sha256": core_sha,
        "manifest_path": _rel_under_root(out_split / "manifest.json", root, what="output"),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "split_version": SPLIT_VERSION, "seq_len": seq_len,
        "outputs": outputs, "processed_outputs": processed_outputs,
        "th01_ledger": ledger,
        "rejected": sft_out["rejected"],
        "dedup": dedup_stats,
        "excluded_sources": dict(sorted(excluded_counts.items())),
    }


# ---------------------------------------------------------------------------
# Read-only checker (--check)
# ---------------------------------------------------------------------------


def _fail(code: str, message: str) -> None:
    raise BuilderError(code, message)


def _resolve_declared(root: Path, declared: Any, *, what: str, inside: Optional[Path] = None) -> Path:
    if not isinstance(declared, str) or not declared:
        _fail("MANIFEST_PATH_INVALID", f"{what}: declared path must be a non-empty string")
    pp = PurePosixPath(declared)
    if pp.is_absolute() or ".." in pp.parts or "\\" in declared:
        _fail("MANIFEST_PATH_INVALID", f"{what}: path must be a clean POSIX relative path, got {declared!r}")
    p = (root / Path(*pp.parts)).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        _fail("MANIFEST_PATH_OUTSIDE_ROOT", f"{what}: path escapes root: {declared!r}")
    if inside is not None:
        try:
            p.relative_to(inside.resolve())
        except ValueError:
            _fail("OUTPUT_OUTSIDE_SPLIT_DIR", f"{what}: declared path {declared!r} is outside {inside}")
    return p


def _fp_check(path: Path, fp: Dict[str, Any], *, code: str, what: str) -> bytes:
    if not isinstance(fp, dict):
        _fail(code, f"{what}: fingerprint entry must be an object")
    if not path.is_file():
        _fail(code, f"{what}: missing file {path}")
    data = path.read_bytes()
    if len(data) != fp.get("bytes"):
        _fail(code, f"{what}: bytes mismatch ({len(data)} != {fp.get('bytes')})")
    if sha256_bytes(data) != fp.get("sha256"):
        _fail(code, f"{what}: sha256 mismatch")
    return data


def _load_jsonl_bytes(data: bytes, *, what: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not data:
        return rows
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        _fail("FILE_NOT_UTF8", f"{what}: {exc}")
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            _fail("FILE_INVALID_JSONL", f"{what}:{lineno}: {exc}")
        if not isinstance(obj, dict):
            _fail("FILE_INVALID_JSONL", f"{what}:{lineno}: row must be an object")
        rows.append(obj)
    return rows


def check_split(
    split_dir_or_manifest: Any, *, root: Any = None, verify_inputs: bool = True,
) -> Dict[str, Any]:
    """Verify a built V3 split (manifest, hashes, inputs, bins, index, ledger).

    Returns a summary on success; raises ``BuilderError`` on any drift/corruption.
    """
    root_p = Path(str(root)).resolve() if root is not None else PROJECT_ROOT
    mp = Path(str(split_dir_or_manifest)).resolve()
    if mp.is_dir():
        mp = mp / "manifest.json"
    if not mp.is_file():
        _fail("MANIFEST_MISSING", f"manifest not found: {mp}")
    split_dir = mp.parent
    try:
        split_dir.relative_to(root_p)
    except ValueError:
        _fail("SPLIT_OUTSIDE_ROOT", f"split dir {split_dir} is outside root {root_p}")
    manifest = _load_json_file(mp, code="MANIFEST")
    if not isinstance(manifest, dict):
        _fail("MANIFEST_INVALID", "manifest must be a JSON object")
    required_top = (
        "format_version", "split_version", "algorithm", "seed", "params", "tokenizer",
        "builder", "sources", "required_owner_decisions", "approval_refs", "inputs",
        "notice", "quarantine_guard", "dedup", "strata", "stats", "integrity",
        "status", "manifest_core_sha256", "outputs", "processed_outputs",
        "created_utc", "manifest_id",
    )
    for k in required_top:
        if k not in manifest:
            _fail("MANIFEST_FIELD_MISSING", f"manifest missing required field {k!r}")
    if manifest.get("format_version") != FORMAT_VERSION:
        _fail("MANIFEST_FORMAT_MISMATCH", f"format_version={manifest.get('format_version')!r} != {FORMAT_VERSION}")
    if manifest.get("split_version") != SPLIT_VERSION:
        _fail("SPLIT_VERSION_MISMATCH", f"split_version={manifest.get('split_version')!r} != {SPLIT_VERSION!r}")
    alg = manifest.get("algorithm")
    if not isinstance(alg, dict) or alg.get("name") != ALGORITHM_NAME or alg.get("version") != ALGORITHM_VERSION:
        _fail("ALGORITHM_MISMATCH", "algorithm name/version mismatch")
    if manifest.get("status") != "CANDIDATE":
        _fail("STATUS_INVALID", f"manifest status must be CANDIDATE, got {manifest.get('status')!r}")
    params = manifest.get("params")
    if not isinstance(params, dict):
        _fail("PARAMS_INVALID", "params must be an object")
    seq_len = params.get("seq_len")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 8:
        _fail("PARAMS_INVALID", f"invalid seq_len {seq_len!r}")
    if params.get("overflow_policy") not in SFT_OVERFLOW_POLICIES:
        _fail("OVERFLOW_POLICY_NOT_APPROVED", f"overflow_policy={params.get('overflow_policy')!r}")
    vocab = manifest["tokenizer"].get("vocab_size") if isinstance(manifest["tokenizer"], dict) else None
    if vocab != VOCAB_SIZE:
        _fail("TOKENIZER_CONTRACT_MISMATCH", f"tokenizer vocab_size={vocab!r} != {VOCAB_SIZE}")
    for k, expected in (("eos_id", EOS_ID), ("user_id", USER_ID), ("assistant_id", ASSISTANT_ID)):
        if manifest["tokenizer"].get(k) != expected:
            _fail("TOKENIZER_CONTRACT_MISMATCH", f"tokenizer {k}={manifest['tokenizer'].get(k)!r} != {expected}")

    # Manifest self-hashes.
    core_view = {k: v for k, v in manifest.items() if k not in {"manifest_id", "manifest_core_sha256", "outputs", "processed_outputs", "created_utc"}}
    if sha256_json(core_view) != manifest.get("manifest_core_sha256"):
        _fail("MANIFEST_CORE_MISMATCH", "manifest_core_sha256 does not match manifest content")
    no_id = {k: v for k, v in manifest.items() if k != "manifest_id"}
    if sha256_json(no_id) != manifest.get("manifest_id"):
        _fail("MANIFEST_ID_MISMATCH", "manifest_id does not match manifest content")
    if manifest.get("builder") != builder_fingerprint():
        _fail("BUILDER_SHA_MISMATCH", "builder script fingerprint differs from manifest")

    # Contract lists / approval / sources.
    allow = manifest["quarantine_guard"].get("allowlist") if isinstance(manifest["quarantine_guard"], dict) else None
    if not isinstance(allow, list) or not allow or any(s not in ALLOWLIST_V3 for s in allow):
        _fail("ALLOWLIST_INVALID", f"manifest allowlist invalid: {allow!r}")
    if manifest["quarantine_guard"].get("hits") != []:
        _fail("QUARANTINE_HITS", "quarantine_guard.hits must be empty")
    if manifest.get("integrity", {}).get("excluded_sources_present") != []:
        _fail("EXCLUDED_SOURCE_PRESENT", "integrity.excluded_sources_present must be empty")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or [s.get("source_id") for s in sources] != allow:
        _fail("SOURCES_MISMATCH", "manifest sources must match quarantine_guard.allowlist in order")
    for s in sources:
        if s.get("license_status") != "PASS" or s.get("ai_training") != "allowed" or s.get("verification_status") != "PASS":
            _fail("SOURCE_STATUS_INVALID", f"source {s.get('source_id')!r} is not PASS/allowed")
        if not isinstance(s.get("attribution_required"), bool):
            _fail("SOURCE_STATUS_INVALID", f"source {s.get('source_id')!r} attribution_required must be bool")
    if not isinstance(manifest.get("approval_refs"), dict):
        _fail("APPROVAL_REFS_INVALID", "approval_refs must be an object")
    for did in REQUIRED_OWNER_DECISIONS:
        if not isinstance(manifest["approval_refs"].get(did), str) or not manifest["approval_refs"][did].strip():
            _fail("APPROVAL_REFS_MISSING", f"approval_refs missing decision {did}")

    # Tokenizer + notice + inputs.
    tok = manifest["tokenizer"]
    tok_p = _resolve_declared(root_p, tok.get("path"), what="tokenizer")
    _fp_check(tok_p, tok, code="TOKENIZER_FINGERPRINT_MISMATCH", what="tokenizer")
    nfp = manifest["notice"]
    notice_p = _resolve_declared(root_p, nfp.get("path") if isinstance(nfp, dict) else None, what="notice")
    notice_bytes = _fp_check(notice_p, nfp, code="NOTICE_MISMATCH", what="notice")
    if not notice_bytes.strip():
        _fail("NOTICE_EMPTY", "notice file is empty")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict) or "pretrain" not in inputs or "sft_raw" not in inputs:
        _fail("INPUTS_INVALID", "manifest inputs must include pretrain and sft_raw")
    if verify_inputs:
        for name, fp in inputs.items():
            if not isinstance(fp, dict):
                _fail("INPUTS_INVALID", f"input {name} fingerprint invalid")
            ip = _resolve_declared(root_p, fp.get("path"), what=f"input:{name}")
            _fp_check(ip, fp, code="INPUT_MISMATCH", what=f"input:{name}")

    # Output path/keys + directory contents.
    outputs = manifest["outputs"]
    processed = manifest["processed_outputs"]
    if not isinstance(outputs, dict) or set(outputs) != set(REQUIRED_OUTPUT_KEYS):
        _fail("OUTPUTS_KEYS_MISMATCH", f"outputs keys must be {sorted(REQUIRED_OUTPUT_KEYS)}")
    if not isinstance(processed, dict) or set(processed) != set(REQUIRED_PROCESSED_KEYS):
        _fail("PROCESSED_KEYS_MISMATCH", f"processed_outputs keys must be {sorted(REQUIRED_PROCESSED_KEYS)}")
    out_paths: Dict[str, Path] = {}
    out_bytes: Dict[str, bytes] = {}
    for k in REQUIRED_OUTPUT_KEYS:
        ent = outputs[k]
        p = _resolve_declared(root_p, ent.get("path"), what=f"output:{k}", inside=split_dir)
        if p.parent != split_dir:
            _fail("OUTPUT_OUTSIDE_SPLIT_DIR", f"output {k} must be directly inside split dir")
        out_paths[k] = p
        out_bytes[k] = _fp_check(p, ent, code="OUTPUT_SHA_MISMATCH", what=f"output:{k}")
    expected_split_files = set(OUTPUT_FILENAMES.values()) | {"manifest.json"}
    actual_split_entries = {p.name for p in split_dir.iterdir()}
    if actual_split_entries != expected_split_files:
        _fail("UNEXPECTED_SPLIT_FILES", f"split dir entries mismatch: extra={sorted(actual_split_entries - expected_split_files)} missing={sorted(expected_split_files - actual_split_entries)}")
    proc_paths: Dict[str, Path] = {}
    proc_bytes: Dict[str, bytes] = {}
    for k in REQUIRED_PROCESSED_KEYS:
        ent = processed[k]
        p = _resolve_declared(root_p, ent.get("path"), what=f"processed:{k}")
        proc_paths[k] = p
        proc_bytes[k] = _fp_check(p, ent, code="PROCESSED_SHA_MISMATCH", what=f"processed:{k}")
    proc_dirs = {p.parent for p in proc_paths.values()}
    if len(proc_dirs) != 1:
        _fail("PROCESSED_DIR_MISMATCH", "processed outputs must live in one directory")
    proc_dir = next(iter(proc_dirs))
    expected_proc_files = set(PROCESSED_FILENAMES.values())
    actual_proc_entries = {p.name for p in proc_dir.iterdir()} if proc_dir.is_dir() else set()
    if actual_proc_entries != expected_proc_files:
        _fail("UNEXPECTED_PROCESSED_FILES", f"processed dir entries mismatch: extra={sorted(actual_proc_entries - expected_proc_files)} missing={sorted(expected_proc_files - actual_proc_entries)}")
    return _check_split_contents(
        split_dir=split_dir, root=root_p, manifest=manifest, out_paths=out_paths,
        out_bytes=out_bytes, proc_paths=proc_paths, proc_bytes=proc_bytes,
    )


def _check_split_contents(
    *, split_dir: Path, root: Path, manifest: Dict[str, Any],
    out_paths: Dict[str, Path], out_bytes: Dict[str, bytes],
    proc_paths: Dict[str, Path], proc_bytes: Dict[str, bytes],
) -> Dict[str, Any]:
    params = manifest["params"]
    seq_len = params["seq_len"]
    outputs = manifest["outputs"]
    processed = manifest["processed_outputs"]
    allow = manifest["quarantine_guard"]["allowlist"]
    pretrain_sources = [s for s in allow if s in PRETRAIN_SOURCES_V3]
    sft_sources = [s for s in allow if s in SFT_SOURCES_V3]

    # --- pretrain bins ---------------------------------------------------
    pre_computed: Dict[str, Dict[str, Any]] = {}
    for split in ("train", "val"):
        key = f"pretrain_{split}_bin"
        data = out_bytes[key]
        ent = outputs[key]
        if len(data) % 2 != 0:
            _fail("PRETRAIN_BIN_ODD_SIZE", f"{key}: odd byte size")
        arr = np.frombuffer(data, dtype="<u2")
        if ent.get("dtype") != "uint16":
            _fail("PRETRAIN_BIN_DTYPE", f"{key}: dtype must be uint16")
        if ent.get("tokens") != len(arr):
            _fail("PRETRAIN_BIN_TOKENS", f"{key}: tokens={ent.get('tokens')} != bytes//2={len(arr)}")
        if len(arr) and int(arr.max()) >= VOCAB_SIZE:
            _fail("TOKEN_ID_OUT_OF_RANGE", f"{key}: token id >= {VOCAB_SIZE}")
        st = manifest["stats"]["pretrain"][split]
        if st.get("bytes") != len(data) or st.get("tokens") != len(arr) or st.get("docs") != ent.get("docs"):
            _fail("PRETRAIN_STATS_MISMATCH", f"{key}: stats do not match bin")
        if sum(int(v["tokens"]) for v in st.get("by_source", {}).values()) != len(arr):
            _fail("PRETRAIN_STATS_MISMATCH", f"{key}: by_source token sum mismatch")
        if sum(int(v["tokens"]) for v in st.get("by_lang", {}).values()) != len(arr):
            _fail("PRETRAIN_STATS_MISMATCH", f"{key}: by_lang token sum mismatch")
        if sum(int(v["docs"]) for v in st.get("by_source", {}).values()) != st.get("docs"):
            _fail("PRETRAIN_STATS_MISMATCH", f"{key}: by_source doc sum mismatch")
        pre_computed[split] = {"docs": st["docs"], "tokens": len(arr)}

    # --- SFT bins + index ------------------------------------------------
    sft_tokens: Dict[str, np.ndarray] = {}
    sft_masks: Dict[str, np.ndarray] = {}
    sft_stats_expected: Dict[str, Dict[str, Any]] = {}
    for split in ("train", "val"):
        tkey, mkey = f"sft_{split}_tokens_bin", f"sft_{split}_mask_bin"
        tb, mb = out_bytes[tkey], out_bytes[mkey]
        tent, ment = outputs[tkey], outputs[mkey]
        windows = tent.get("windows")
        if isinstance(windows, bool) or not isinstance(windows, int) or windows < 0:
            _fail("SFT_WINDOWS_INVALID", f"{tkey}: windows must be a non-negative int")
        if ment.get("windows") != windows:
            _fail("SFT_WINDOWS_MISMATCH", f"{mkey}: windows != tokens bin windows")
        if len(tb) != windows * seq_len * 2 or len(mb) != windows * seq_len:
            _fail("SFT_BIN_SIZE_MISMATCH", f"{tkey}/{mkey}: sizes do not match seq_len*windows")
        if tent.get("dtype") != "uint16" or ment.get("dtype") != "uint8":
            _fail("SFT_BIN_DTYPE", f"{tkey}/{mkey}: dtype mismatch")
        if tent.get("tokens") != windows * seq_len or ment.get("tokens") != windows * seq_len:
            _fail("SFT_BIN_TOKENS", f"{tkey}/{mkey}: tokens mismatch")
        tarr = np.frombuffer(tb, dtype="<u2")
        marr = np.frombuffer(mb, dtype="u1")
        if len(tarr) != windows * seq_len or len(marr) != windows * seq_len:
            _fail("SFT_BIN_SIZE_MISMATCH", f"{tkey}/{mkey}: decoded length mismatch")
        if len(tarr) and int(tarr.max()) >= VOCAB_SIZE:
            _fail("TOKEN_ID_OUT_OF_RANGE", f"{tkey}: token id out of range")
        if len(marr) and int(marr.max()) > 1:
            _fail("SFT_MASK_INVALID", f"{mkey}: mask values must be 0/1")
        for w in range(windows):
            off = w * seq_len
            if int(marr[off]) != 0:
                _fail("SFT_MASK_WINDOW_START", f"{mkey}: window {w} position 0 mask must be 0")
            wmask = marr[off:off + seq_len]
            ones = np.nonzero(wmask == 1)[0]
            if len(ones) == 0:
                _fail("SFT_WINDOW_EMPTY", f"{tkey}: window {w} has no assistant targets")
            last = int(ones[-1])
            tail = slice(off + last + 1, off + seq_len)
            if len(marr[tail]):
                if int(marr[tail].max()) != 0 or int(tarr[tail].max()) != EOS_ID:
                    _fail("SFT_PADDING_INVALID", f"{tkey}: window {w} trailing padding must be EOS=0 and mask=0")
        sft_tokens[split], sft_masks[split] = tarr, marr
        st = manifest["stats"]["sft"][split]
        if st.get("windows") != windows or st.get("tokens") != windows * seq_len:
            _fail("SFT_STATS_MISMATCH", f"{split}: stats windows/tokens mismatch")

    index_rows = _load_jsonl_bytes(out_bytes["sft_windows_index_jsonl"], what="sft_windows_index.jsonl")
    if len(index_rows) != outputs["sft_windows_index_jsonl"].get("rows"):
        _fail("INDEX_ROWS_MISMATCH", "index row count != outputs.rows")
    expected_seq: List[Tuple[str, int]] = []
    for split in ("train", "val"):
        for w in range(outputs[f"sft_{split}_tokens_bin"]["windows"]):
            expected_seq.append((split, w))
    if len(index_rows) != len(expected_seq):
        _fail("INDEX_ROWS_MISMATCH", f"index rows {len(index_rows)} != expected windows {len(expected_seq)}")
    computed = {
        "train": {"windows": 0, "mask": 0, "eos": 0, "role": 0, "pad": 0, "docs": 0,
                  "assistant_turns": 0, "user_turns": 0, "user_eos": 0, "unit_tokens": 0},
        "val": {"windows": 0, "mask": 0, "eos": 0, "role": 0, "pad": 0, "docs": 0,
                "assistant_turns": 0, "user_turns": 0, "user_eos": 0, "unit_tokens": 0},
    }
    seen_docs: set = set()
    accepted_doc_meta: Dict[str, Dict[str, Any]] = {}
    accepted_group_stats: Dict[str, Dict[str, Dict[str, int]]] = {"by_source": {}, "by_lang": {}}
    for row, (split, w) in zip(index_rows, expected_seq):
        if row.get("split") != split or row.get("window_index") != w:
            _fail("INDEX_ORDER_MISMATCH", f"index row order mismatch at {split}/{w}")
        off = w * seq_len
        wt = sft_tokens[split][off:off + seq_len]
        wm = sft_masks[split][off:off + seq_len]
        digest = sha256_bytes(wt.tobytes() + wm.tobytes())
        if row.get("window_sha256") != digest:
            _fail("INDEX_WINDOW_SHA_MISMATCH", f"window {split}/{w}: sha256 mismatch")
        units = row.get("units")
        if not isinstance(units, list) or not units:
            _fail("INDEX_UNITS_INVALID", f"window {split}/{w}: units must be non-empty")
        cursor = 0
        win_assistant_turns = 0
        win_user_turns = 0
        win_assistant_eos = 0
        win_user_eos = 0
        win_preserved = 0
        win_unit_tokens = 0
        for u in units:
            if not isinstance(u, dict):
                _fail("INDEX_UNITS_INVALID", f"window {split}/{w}: unit must be object")
            if u.get("start") != cursor or not isinstance(u.get("end"), int) or u["end"] <= cursor or u["end"] > seq_len:
                _fail("INDEX_UNITS_INVALID", f"window {split}/{w}: unit bounds invalid/non-contiguous")
            if u.get("complete") is not True or u.get("kind") != "full_dialog" or u.get("direction") != SFT_DIRECTION:
                _fail("INDEX_UNITS_INVALID", f"window {split}/{w}: unit must be complete full_dialog/{SFT_DIRECTION}")
            if u.get("source") not in allow or u.get("source") not in sft_sources:
                _fail("INDEX_UNIT_SOURCE", f"window {split}/{w}: unit source {u.get('source')!r} not allowed")
            if not isinstance(u.get("unit_index"), int) or not isinstance(u.get("lang"), str):
                _fail("INDEX_UNITS_INVALID", f"window {split}/{w}: unit metadata invalid")
            doc_id = u.get("doc_id")
            if not isinstance(doc_id, str) or not doc_id or doc_id in seen_docs:
                _fail("INDEX_UNIT_DOC_ID", f"window {split}/{w}: doc_id missing/duplicate: {doc_id!r}")
            try:
                parsed = parse_unit_turns(wt, wm, u["start"], u["end"])
            except PackingStructureError as exc:
                _fail(exc.code, f"window {split}/{w} unit {doc_id!r}: {exc.message}")
            win_assistant_turns += parsed["assistant_turns"]
            win_user_turns += parsed["user_turns"]
            win_assistant_eos += parsed["assistant_eos_tokens"]
            win_user_eos += parsed["user_eos_tokens"]
            win_preserved += parsed["role_marker_preserved_tokens"]
            win_unit_tokens += parsed["unit_tokens"]
            seen_docs.add(doc_id)
            accepted_doc_meta[doc_id] = {
                "split": split, "source": u.get("source"), "lang": u.get("lang"),
            }
            for group_name, gkey in (("by_source", u.get("source")), ("by_lang", u.get("lang"))):
                gent = accepted_group_stats[group_name].setdefault(
                    str(gkey), {"docs_accepted": 0, "label_tokens": 0},
                )
                gent["docs_accepted"] += 1
                gent["label_tokens"] += parsed["role_marker_preserved_tokens"]
            cursor = u["end"]
            computed[split]["docs"] += 1
            computed[split]["unit_tokens"] += parsed["unit_tokens"]
        if row.get("pad_tokens") != seq_len - cursor:
            _fail("INDEX_PAD_MISMATCH", f"window {split}/{w}: pad_tokens mismatch")
        if len(wt[cursor:]) and (int(wt[cursor:].max()) != EOS_ID or int(wm[cursor:].max()) != 0):
            _fail("SFT_PADDING_INVALID", f"window {split}/{w}: padding tokens must be EOS=0 with mask=0")
        mask_ones = int(wm.sum())
        eos_here = win_assistant_eos
        preserved = win_preserved
        if preserved != mask_ones:
            _fail("ROLE_MARKER_MISMATCH", f"window {split}/{w}: role marker count mismatch")
        for fld, val in (
            ("assistant_target_tokens", mask_ones), ("eos_target_tokens", eos_here),
            ("label_tokens_with_role_marker", preserved), ("label_tokens_total", mask_ones),
            ("assistant_turns", win_assistant_turns), ("user_turns", win_user_turns),
            ("assistant_eos_tokens", win_assistant_eos), ("user_eos_tokens", win_user_eos),
        ):
            if row.get(fld) != val:
                _fail("INDEX_METRICS_MISMATCH", f"window {split}/{w}: {fld} mismatch")
        cc = computed[split]
        cc["windows"] += 1
        cc["mask"] += mask_ones
        cc["eos"] += eos_here
        cc["role"] += preserved
        cc["pad"] += row["pad_tokens"]
        cc["assistant_turns"] += win_assistant_turns
        cc["user_turns"] += win_user_turns
        cc["user_eos"] += win_user_eos
    for split in ("train", "val"):
        st = manifest["stats"]["sft"][split]
        if st.get("docs") != computed[split]["docs"] or st.get("windows") != computed[split]["windows"]:
            _fail("SFT_STATS_MISMATCH", f"{split}: stats docs/windows mismatch vs index")
        if st.get("mask_ones") != computed[split]["mask"] or st.get("eos_targets") != computed[split]["eos"] or st.get("pad_tokens") != computed[split]["pad"]:
            _fail("SFT_STATS_MISMATCH", f"{split}: stats mask/eos/pad mismatch vs index")
        bd = st.get("by_direction", {}).get(SFT_DIRECTION)
        if not isinstance(bd, dict) or bd.get("docs") != st.get("docs"):
            _fail("SFT_STATS_MISMATCH", f"{split}: by_direction mismatch")

    # --- rejected + ledger ----------------------------------------------
    rejected_rows = _load_jsonl_bytes(out_bytes["sft_rejected_jsonl"], what="sft_rejected.jsonl")
    if len(rejected_rows) != outputs["sft_rejected_jsonl"].get("rows"):
        _fail("REJECTED_ROWS_MISMATCH", "rejected row count != outputs.rows")
    reason_counts = collections.Counter(str(r.get("reason")) for r in rejected_rows)
    if any(not isinstance(r.get("doc_id"), str) or not r.get("doc_id") for r in rejected_rows):
        _fail("REJECTED_ROW_INVALID", "rejected row missing doc_id")
    rejected_expected_eos_total = 0
    rejected_expected_tokens_total = 0
    rejected_role_valid_full_dialogs = 0
    rejected_ids: set = set()
    rejected_group_docs: Dict[str, Dict[str, int]] = {"by_source": {}, "by_lang": {}}
    for r in rejected_rows:
        rid = r.get("doc_id")
        if rid in rejected_ids or rid in accepted_doc_meta:
            _fail("REJECTED_ROW_INVALID", f"rejected row doc_id duplicate or collides with accepted doc: {rid!r}")
        rejected_ids.add(rid)
        rsrc = r.get("source")
        if rsrc not in sft_sources:
            _fail("REJECTED_ROW_INVALID", f"rejected row {rid!r}: source {rsrc!r} not in SFT allowlist")
        rlang = r.get("lang")
        if not isinstance(rlang, str) or not rlang:
            _fail("REJECTED_ROW_INVALID", f"rejected row {rid!r}: lang must be a non-empty string")
        rreason = r.get("reason")
        if not isinstance(rreason, str) or not rreason:
            _fail("REJECTED_ROW_INVALID", f"rejected row {rid!r}: reason must be a non-empty string")
        for group_name, gkey in (("by_source", rsrc), ("by_lang", rlang)):
            gent = rejected_group_docs[group_name].setdefault(gkey, {"docs_rejected": 0})
            gent["docs_rejected"] += 1
        eos_val = r.get("expected_eos_targets")
        tok_val = r.get("expected_canonical_tokens")
        if isinstance(eos_val, bool) or not isinstance(eos_val, int) or eos_val < 0:
            _fail("REJECTED_ROW_INVALID", "rejected row expected_eos_targets must be non-negative int")
        if tok_val is not None and (isinstance(tok_val, bool) or not isinstance(tok_val, int) or tok_val < 0):
            _fail("REJECTED_ROW_INVALID", "rejected row expected_canonical_tokens must be null or non-negative int")
        rejected_expected_eos_total += eos_val
        if isinstance(tok_val, int):
            rejected_expected_tokens_total += tok_val
            rejected_role_valid_full_dialogs += 1
    try:
        ledger = json.loads(out_bytes["sft_th01_ledger_json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("LEDGER_INVALID", f"sft_th01_ledger.json is not valid UTF-8 JSON: {exc}")
    if not isinstance(ledger, dict) or ledger.get("ledger_version") != LEDGER_VERSION:
        _fail("LEDGER_INVALID", "ledger version invalid")
    if ledger.get("mode") != "BUILT":
        _fail("LEDGER_MODE", "ledger mode must be BUILT")
    if ledger.get("split_manifest_sha256") != manifest.get("manifest_core_sha256"):
        _fail("LEDGER_MANIFEST_BINDING", "ledger.split_manifest_sha256 != manifest_core_sha256")
    if ledger.get("seq_len") != seq_len or ledger.get("overflow_policy") != params["overflow_policy"]:
        _fail("LEDGER_PARAMS_MISMATCH", "ledger seq_len/overflow_policy mismatch")
    if ledger.get("thresholds_ref") != "TH-01":
        _fail("LEDGER_THRESHOLDS_REF", "ledger thresholds_ref must be TH-01")
    if ledger.get("status") != "CANDIDATE":
        _fail("LEDGER_STATUS", "ledger status must be CANDIDATE")
    total_mask = computed["train"]["mask"] + computed["val"]["mask"]
    total_eos = computed["train"]["eos"] + computed["val"]["eos"]
    total_role = computed["train"]["role"] + computed["val"]["role"]
    total_pad = computed["train"]["pad"] + computed["val"]["pad"]
    total_windows = computed["train"]["windows"] + computed["val"]["windows"]
    total_assistant_turns = computed["train"]["assistant_turns"] + computed["val"]["assistant_turns"]
    total_user_turns = computed["train"]["user_turns"] + computed["val"]["user_turns"]
    total_user_eos = computed["train"]["user_eos"] + computed["val"]["user_eos"]
    total_unit_tokens = computed["train"]["unit_tokens"] + computed["val"]["unit_tokens"]
    docs_total = ledger.get("docs_total")
    docs_acc = ledger.get("docs_accepted")
    docs_rej = ledger.get("docs_rejected")
    if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (docs_total, docs_acc, docs_rej)):
        _fail("LEDGER_INVALID", "ledger doc counts invalid")
    if docs_acc + docs_rej != docs_total:
        _fail("LEDGER_DOC_ACCOUNTING", "docs_accepted + docs_rejected != docs_total")
    if docs_acc != computed["train"]["docs"] + computed["val"]["docs"]:
        _fail("LEDGER_DOC_ACCOUNTING", "docs_accepted != index full_dialog units")
    if docs_rej != len(rejected_rows):
        _fail("LEDGER_DOC_ACCOUNTING", "docs_rejected != rejected rows")
    full_dialog_units_total = docs_acc + rejected_role_valid_full_dialogs
    if ledger.get("full_dialog_units") != docs_acc or ledger.get("full_prompt_response_units") != docs_acc or ledger.get("turn_pair_units") != 0:
        _fail("LEDGER_UNITS_MISMATCH", "full_dialog/turn_pair accounting mismatch")
    if ledger.get("full_prompt_response_units_total") != full_dialog_units_total:
        _fail("LEDGER_UNITS_MISMATCH", "full_prompt_response_units_total mismatch")
    if ledger.get("windows_train") != computed["train"]["windows"] or ledger.get("windows_val") != computed["val"]["windows"]:
        _fail("LEDGER_WINDOWS_MISMATCH", "ledger windows do not match bins")
    if ledger.get("assistant_target_tokens") != total_mask or ledger.get("label_tokens_total") != total_mask:
        _fail("LEDGER_MASK_MISMATCH", "ledger assistant/label token totals mismatch")
    corpus_eos_targets_total = total_eos + rejected_expected_eos_total
    if (
        ledger.get("eos_targets_total") != corpus_eos_targets_total
        or ledger.get("eos_targets_in_windows") != total_eos
        or ledger.get("eos_targets_in_accepted_units") != total_eos
        or ledger.get("eos_targets_in_rejected_docs") != rejected_expected_eos_total
    ):
        _fail("LEDGER_EOS_MISMATCH", "ledger EOS totals mismatch")
    if (
        ledger.get("assistant_eos_tokens_in_windows") != total_eos
        or ledger.get("user_eos_tokens_in_windows") != total_user_eos
        or ledger.get("eos_tokens_mask1_in_windows") != total_eos
        or ledger.get("eos_tokens_mask0_in_windows") != total_user_eos + total_pad
    ):
        _fail("LEDGER_EOS_MISMATCH", "ledger EOS mask totals mismatch")
    if (
        ledger.get("assistant_turns_in_windows") != total_assistant_turns
        or ledger.get("user_turns_in_windows") != total_user_turns
    ):
        _fail("LEDGER_TURNS_MISMATCH", "ledger turn totals mismatch")
    corpus_role_valid_tokens_total = total_unit_tokens + rejected_expected_tokens_total
    if (
        ledger.get("full_prompt_response_tokens_total") != corpus_role_valid_tokens_total
        or ledger.get("full_prompt_response_tokens_in_windows") != total_unit_tokens
    ):
        _fail("LEDGER_TOKENS_MISMATCH", "ledger prompt+response token totals mismatch")
    if ledger.get("role_marker_preserved_tokens") != total_role or total_role != total_mask:
        _fail("LEDGER_ROLE_MARKER_MISMATCH", "ledger role-marker tokens mismatch")
    if ledger.get("padding_tokens") != total_pad:
        _fail("LEDGER_PADDING_MISMATCH", "ledger padding tokens mismatch")

    def _close(a: Any, b: float) -> bool:
        return isinstance(a, (int, float)) and not isinstance(a, bool) and abs(float(a) - b) <= 1e-9

    document_coverage = (docs_acc / docs_total) if docs_total else 0.0
    eos_coverage = (total_eos / corpus_eos_targets_total) if corpus_eos_targets_total else 0.0
    full_prompt_response_share = (
        total_unit_tokens / corpus_role_valid_tokens_total
        if corpus_role_valid_tokens_total else 0.0
    )
    role_marker_preservation = (total_role / total_mask) if total_mask else 0.0
    padding_ratio = (total_pad / (total_windows * seq_len)) if total_windows else 0.0
    if not _close(ledger.get("document_coverage"), document_coverage):
        _fail("LEDGER_COVERAGE_MISMATCH", "document_coverage mismatch")
    if not _close(ledger.get("eos_coverage"), eos_coverage):
        _fail("LEDGER_COVERAGE_MISMATCH", "eos_coverage mismatch")
    if not _close(ledger.get("full_prompt_response_share"), full_prompt_response_share):
        _fail("LEDGER_COVERAGE_MISMATCH", "full_prompt_response_share mismatch")
    if not _close(ledger.get("role_marker_preservation"), role_marker_preservation):
        _fail("LEDGER_COVERAGE_MISMATCH", "role_marker_preservation mismatch")
    if not _close(ledger.get("padding_ratio"), padding_ratio):
        _fail("LEDGER_COVERAGE_MISMATCH", "padding_ratio mismatch")
    if ledger.get("rejected_by_reason") != dict(sorted(reason_counts.items())):
        _fail("LEDGER_REJECTED_REASONS", "rejected_by_reason mismatch")
    ref = ledger.get("rejected_dialogs_ref")
    if not isinstance(ref, dict) or ref.get("path") != "sft_rejected.jsonl" or ref.get("count") != len(rejected_rows) or ref.get("bytes") != len(out_bytes["sft_rejected_jsonl"]) or ref.get("sha256") != outputs["sft_rejected_jsonl"].get("sha256"):
        _fail("LEDGER_REJECTED_REF", "ledger rejected_dialogs_ref mismatch")
    if ledger.get("rejected_by_reason") and sum(ledger["rejected_by_reason"].values()) != docs_rej:
        _fail("LEDGER_REJECTED_REASONS", "rejected_by_reason sum != docs_rejected")
    for group in ("by_source", "by_lang"):
        g = ledger.get(group)
        if not isinstance(g, dict):
            _fail("LEDGER_GROUP_INVALID", f"ledger {group} must be object")
        if group == "by_source":
            for key in g:
                if key not in sft_sources:
                    _fail("LEDGER_GROUP_SOURCE", f"ledger {group} contains non-allowlisted source {key!r}")
        else:
            for key in g:
                if not isinstance(key, str) or not key:
                    _fail("LEDGER_GROUP_LANG", f"ledger {group} contains invalid language key {key!r}")
        for key, ent in g.items():
            if not isinstance(ent, dict):
                _fail("LEDGER_GROUP_INVALID", f"ledger {group}[{key!r}] must be object")
            for fname in ("docs_total", "docs_accepted", "docs_rejected", "label_tokens"):
                fval = ent.get(fname)
                if isinstance(fval, bool) or not isinstance(fval, int) or fval < 0:
                    _fail("LEDGER_GROUP_INVALID", f"ledger {group}[{key!r}].{fname} must be non-negative int")
        if sum(v.get("docs_total", 0) for v in g.values()) != docs_total or sum(v.get("docs_accepted", 0) for v in g.values()) != docs_acc or sum(v.get("docs_rejected", 0) for v in g.values()) != docs_rej:
            _fail("LEDGER_GROUP_MISMATCH", f"ledger {group} counts mismatch")
        if sum(v.get("label_tokens", 0) for v in g.values()) != total_mask:
            _fail("LEDGER_GROUP_MISMATCH", f"ledger {group} label_tokens mismatch")
    ep = ledger.get("epoch_plan")
    if not isinstance(ep, dict) or ep.get("status") != "PENDING_TH-09" or any(ep.get(k) is not None for k in ("planned_steps", "batch_size", "grad_accum", "epochs")):
        _fail("LEDGER_EPOCH_PLAN", "epoch_plan must remain PENDING_TH-09 with null values")
    expected_eval = evaluate_th01_thresholds(
        {
            "document_coverage": document_coverage,
            "eos_coverage": eos_coverage,
            "full_prompt_response_share": full_prompt_response_share,
            "role_marker_preservation": role_marker_preservation,
        },
        epoch_plan=ep, mode="BUILT",
    )
    if not isinstance(ledger.get("threshold_evaluation"), dict) or not _values_close_json(
        ledger["threshold_evaluation"], expected_eval
    ):
        _fail("LEDGER_THRESHOLD_EVALUATION_MISMATCH", "ledger threshold_evaluation does not match recomputed fail-closed evaluation")

    # --- processed outputs content --------------------------------------
    pre_rows = _load_jsonl_bytes(proc_bytes["pretrain_jsonl"], what="processed pretrain.jsonl")
    if len(pre_rows) != processed["pretrain_jsonl"].get("rows"):
        _fail("PROCESSED_ROWS_MISMATCH", "pretrain processed rows mismatch")
    pre_split_counts = collections.Counter()
    for r in pre_rows:
        if r.get("dataset_version") != "v3" or r.get("split_version") != "v3":
            _fail("PROCESSED_SCHEMA", "pretrain row dataset_version/split_version invalid")
        if r.get("source") not in allow or r.get("source") not in pretrain_sources:
            _fail("PROCESSED_SOURCE", f"pretrain row source {r.get('source')!r} not allowed")
        if r.get("split") not in ("train", "val") or not isinstance(r.get("provenance"), dict):
            _fail("PROCESSED_SCHEMA", "pretrain row split/provenance invalid")
        pre_split_counts[r["split"]] += 1
    for split in ("train", "val"):
        if pre_split_counts[split] != manifest["stats"]["pretrain"][split]["docs"]:
            _fail("PROCESSED_STATS_MISMATCH", f"pretrain processed docs != stats for {split}")
    sft_rows = _load_jsonl_bytes(proc_bytes["sft_v3_jsonl"], what="processed sft_v3.jsonl")
    if len(sft_rows) != processed["sft_v3_jsonl"].get("rows") or len(sft_rows) != docs_acc:
        _fail("PROCESSED_ROWS_MISMATCH", "sft processed rows mismatch")
    sft_split_counts = collections.Counter()
    sft_seen_ids: set = set()
    for r in sft_rows:
        if r.get("dataset_version") != "v3" or r.get("split_version") != "v3":
            _fail("PROCESSED_SCHEMA", "sft row dataset_version/split_version invalid")
        if r.get("source") not in allow or r.get("source") not in sft_sources:
            _fail("PROCESSED_SOURCE", f"sft row source {r.get('source')!r} not allowed")
        if r.get("direction") != SFT_DIRECTION or r.get("synthetic") is not False:
            _fail("PROCESSED_SCHEMA", "sft row direction/synthetic invalid")
        if r.get("split") not in ("train", "val") or not isinstance(r.get("provenance"), dict):
            _fail("PROCESSED_SCHEMA", "sft row split/provenance invalid")
        rid = r.get("id")
        if not isinstance(rid, str) or rid in sft_seen_ids:
            _fail("PROCESSED_SCHEMA", f"sft row id invalid/duplicate: {rid!r}")
        sft_seen_ids.add(rid)
        acc_meta = accepted_doc_meta.get(rid)
        if acc_meta is None:
            _fail("PROCESSED_INDEX_MISMATCH", f"sft processed row {rid!r} is not an accepted unit in the index")
        if (r.get("split") != acc_meta["split"] or r.get("source") != acc_meta["source"]
                or r.get("lang") != acc_meta["lang"]):
            _fail("PROCESSED_INDEX_MISMATCH", f"sft processed row {rid!r} split/source/lang differs from index unit")
        try:
            validate_messages(r.get("messages"), doc_id=rid)
        except RoleContractError as exc:
            _fail("PROCESSED_ROLE_CONTRACT", f"sft row {rid}: {exc}")
        sft_split_counts[r["split"]] += 1
    for split in ("train", "val"):
        if sft_split_counts[split] != manifest["stats"]["sft"][split]["docs"]:
            _fail("PROCESSED_STATS_MISMATCH", f"sft processed docs != stats for {split}")
    # Ledger group aggregates must equal the actual accepted/rejected records,
    # not merely have matching totals (prevents sum-preserving tampering).
    expected_groups: Dict[str, Dict[str, Any]] = {}
    for group_name in ("by_source", "by_lang"):
        exp: Dict[str, Dict[str, int]] = {}
        for key, agg in accepted_group_stats[group_name].items():
            exp[key] = {
                "docs_total": agg["docs_accepted"],
                "docs_accepted": agg["docs_accepted"],
                "docs_rejected": 0,
                "label_tokens": agg["label_tokens"],
            }
        for key, agg in rejected_group_docs[group_name].items():
            ent = exp.setdefault(key, {
                "docs_total": 0, "docs_accepted": 0, "docs_rejected": 0, "label_tokens": 0,
            })
            ent["docs_total"] += agg["docs_rejected"]
            ent["docs_rejected"] += agg["docs_rejected"]
        expected_groups[group_name] = dict(sorted(exp.items()))
    for group_name in ("by_source", "by_lang"):
        if ledger.get(group_name) != expected_groups[group_name]:
            _fail("LEDGER_GROUP_MISMATCH", f"ledger {group_name} does not match processed/rejected records")
    try:
        excl = json.loads(proc_bytes["excluded_by_allowlist_json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail("PROCESSED_SCHEMA", f"excluded_by_allowlist.json is not valid UTF-8 JSON: {exc}")
    if not isinstance(excl, dict) or excl.get("schema") != "techcore.v3.excluded_by_allowlist/1":
        _fail("PROCESSED_SCHEMA", "excluded_by_allowlist schema invalid")
    if excl.get("allowlist") != allow:
        _fail("PROCESSED_SCHEMA", "excluded_by_allowlist allowlist mismatch")
    ex_src = excl.get("excluded_sources")
    if not isinstance(ex_src, dict) or any(k in allow for k in ex_src):
        _fail("PROCESSED_SCHEMA", "excluded_by_allowlist contains allowlisted source or invalid map")
    return {
        "status": "CHECK_OK",
        "manifest": _rel_under_root(mp := (split_dir / "manifest.json"), root, what="manifest"),
        "manifest_id": manifest["manifest_id"],
        "manifest_core_sha256": manifest["manifest_core_sha256"],
        "split_version": SPLIT_VERSION,
        "outputs_checked": len(out_paths),
        "processed_outputs_checked": len(proc_paths),
        "docs_total": docs_total,
        "docs_accepted": docs_acc,
        "docs_rejected": docs_rej,
        "windows": {"train": computed["train"]["windows"], "val": computed["val"]["windows"]},
        "pretrain": pre_computed,
        "th01": {
            "document_coverage": document_coverage,
            "eos_coverage": eos_coverage,
            "full_prompt_response_share": full_prompt_response_share,
            "role_marker_preservation": role_marker_preservation,
            "eos_targets_total": corpus_eos_targets_total,
            "eos_targets_in_windows": total_eos,
            "eos_targets_in_rejected_docs": rejected_expected_eos_total,
            "full_prompt_response_tokens_total": corpus_role_valid_tokens_total,
            "full_prompt_response_tokens_in_windows": total_unit_tokens,
            "threshold_evaluation": ledger["threshold_evaluation"],
            "thresholds_ref": ledger["thresholds_ref"],
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_build_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--root", default=str(PROJECT_ROOT), help="project root (default: techcore)")
    ap.add_argument("--registry", default="techcore_unified_dataset/source_registry.json")
    ap.add_argument("--unified-manifest", default="techcore_unified_dataset/manifest.json")
    ap.add_argument("--quarantine-index", default=None, help="default: <unified-manifest dir>/quarantine/INDEX.json if present")
    ap.add_argument("--pretrain-input", default="data/processed_v2/pretrain.jsonl")
    ap.add_argument("--sft-input", default="data/processed_v2/sft_raw.jsonl")
    ap.add_argument("--sources", default=",".join(ALLOWLIST_V3), help="comma-separated subset of V3 allowlist")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    ap.add_argument("--overflow-policy", default="reject", choices=list(SFT_OVERFLOW_POLICIES))
    ap.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out-processed", default="data/processed_v3")
    ap.add_argument("--out-split", default="data/splits/v3")
    ap.add_argument("--notice", default=None, help="NOTICE/attribution file (required for real build)")
    ap.add_argument("--owner-approval", default=None, help="owner approval JSON (required for real build)")
    ap.add_argument("--dry-run", action="store_true", help="compute in memory, write nothing")
    ap.add_argument("--check", action="store_true", help="verify existing split at --out-split instead of building")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m v3.build_dataset_v3", description="TechCore V3 dataset builder (fail-closed, read-only V2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build", help="preflight + dry-run or authorized build")
    _add_build_arguments(bp)
    cp = sub.add_parser("check", help="read-only verification of an existing V3 split")
    cp.add_argument("--root", default=str(PROJECT_ROOT))
    cp.add_argument("--manifest", default="data/splits/v3/manifest.json")
    cp.add_argument("--skip-input-check", action="store_true", help="skip re-hashing input files (not recommended)")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            root = Path(args.root).resolve()
            if args.check:
                mp = Path(args.out_split)
                if not mp.is_absolute():
                    mp = root / mp
                res = check_split(mp, root=root)
            else:
                res = build_v3_dataset(args)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.cmd == "check":
            root = Path(args.root).resolve()
            mp = Path(args.manifest)
            if not mp.is_absolute():
                mp = root / mp
            res = check_split(mp, root=root, verify_inputs=not args.skip_input_check)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        ap.error("unknown command")
    except BuilderError as exc:
        print(json.dumps({
            "status": "ERROR", "code": exc.code, "message": exc.message, "details": exc.details,
        }, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
