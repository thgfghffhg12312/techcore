#!/usr/bin/env python3
"""V3 Kaggle bundle contract, verifier and launch-config validator.

The V3 bundle is a *relocatable root* mirroring the project paths recorded in
the V3 split manifest.  That is deliberately stricter than the flat V2 bundle:
``load_v3_split(..., verify_inputs=True)`` delegates to
``v3.build_dataset_v3.check_split`` and therefore needs the tokenizer, notice,
inputs, processed outputs and split outputs at their declared relative paths
inside the root passed as ``--v3-root``.  Keeping the project-relative layout
lets the trainer verify the real V3 manifest with ``verify_inputs=True``
without weakening any check.

Legacy V2 bundle code in ``data/pack_kaggle_bundle.py`` and
``kaggle_bundle/`` is untouched and rejects V3; this module rejects V2.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from v3.build_dataset_v3 import (
    ALLOWLIST_V3,
    OUTPUT_FILENAMES,
    REQUIRED_OUTPUT_KEYS,
    SFT_OVERFLOW_POLICIES,
    BuilderError,
    check_split,
    load_registry,
    preflight_sources,
    sha256_file,
)

BUNDLE_FORMAT_VERSION = 2
BUNDLE_VERSION = "techcore-kaggle-bundle-v3"
SPLIT_VERSION = "v3"
BUNDLE_MANIFEST_FILENAME = "bundle_manifest.json"
SPLIT_MANIFEST_DEFAULT = "data/splits/v3/manifest.json"

REQUIRED_ROLES: Tuple[str, ...] = (
    "pretrain_train_bin",
    "pretrain_val_bin",
    "sft_train_tokens_bin",
    "sft_train_mask_bin",
    "sft_val_tokens_bin",
    "sft_val_mask_bin",
)
INDEX_ROLE = "sft_windows_index_jsonl"
LEDGER_ROLE = "sft_th01_ledger_json"
REJECTED_ROLE = "sft_rejected_jsonl"
BUNDLE_FILE_ROLES: Tuple[str, ...] = REQUIRED_ROLES + (INDEX_ROLE, LEDGER_ROLE, REJECTED_ROLE)

TRAINER_REL_PATH = "trainer/train.py"
RUNTIME_REQUIRED: Tuple[str, ...] = (
    "v3/__init__.py",
    "v3/role_contract.py",
    "v3/sft_packing.py",
    "v3/build_dataset_v3.py",
    "v3/sft_batcher_v3.py",
    "v3/bundle_v3.py",
    "data/build_validation_split.py",
)
LAUNCHER_FILES: Tuple[str, ...] = (
    "run_pretrain.py",
    "run_sft.py",
    "launch_config_v3.template.json",
)

REQUIRED_BUNDLE_FIELDS: Tuple[str, ...] = (
    "format_version",
    "bundle_version",
    "split_version",
    "split_manifest_sha256",
    "manifest_id",
    "dataset_sha256",
    "created_utc",
    "seed",
    "seq_len",
    "overflow_policy",
    "tokenizer",
    "sources",
    "quarantine_guard",
    "notice",
    "trainer",
    "runtime_files",
    "files",
)

LAUNCH_SCHEMA = "techcore.launch.v3/1"
LAUNCH_MODES: Tuple[str, ...] = ("pretrain", "sft")
LAUNCH_FIELDS: Tuple[str, ...] = (
    "batch_size",
    "grad_accum",
    "max_steps",
    "lr",
    "min_lr_ratio",
    "weight_decay",
    "warmup",
    "grad_checkpoint",
    "save_every",
    "eval_every",
    "seed",
)
LAUNCH_TOP_LEVEL_FIELDS: Tuple[str, ...] = (
    "schema",
    "approval_ref",
    "seq_len",
    "pretrain",
    "sft",
)
_PLACEHOLDERS = frozenset({
    "",
    "TBD",
    "TODO",
    "NULL",
    "NONE",
    "N/A",
    "NA",
    "OWNER_APPROVAL_REQUIRED",
    "OWNER_DECISION_REQUIRED",
    "OWNER_APPROVAL",
    "REQUIRED",
    "PENDING",
})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class BundleError(RuntimeError):
    """Fail-closed V3 bundle / launch-config error with stable code."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _bad(code: str, message: str) -> None:
    raise BundleError(code, message)


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_rel_path(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value:
        _bad("PATH_INVALID", f"{what}: path must be a non-empty string")
    if "\\" in value:
        _bad("PATH_INVALID", f"{what}: path must use POSIX separators: {value!r}")
    pp = PurePosixPath(value)
    if pp.is_absolute() or ".." in pp.parts or value.startswith("/"):
        _bad("PATH_ESCAPE", f"{what}: path must be a clean relative path: {value!r}")
    return pp.as_posix()


def _resolve_under(root: Path, rel: Any, what: str) -> Path:
    clean = _clean_rel_path(rel, what)
    p = (root / Path(*PurePosixPath(clean).parts)).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError as exc:
        raise BundleError("PATH_ESCAPE", f"{what}: {rel!r} escapes {root}") from exc
    return p


def _require_int(value: Any, what: str, *, minimum: Optional[int] = None,
                 maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _bad("FIELD_INVALID", f"{what} must be an int, got {value!r}")
    if minimum is not None and value < minimum:
        _bad("FIELD_INVALID", f"{what} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        _bad("FIELD_INVALID", f"{what} must be <= {maximum}, got {value}")
    return value


def _require_finite_number(value: Any, what: str, *, minimum: Optional[float] = None,
                           maximum: Optional[float] = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _bad("FIELD_INVALID", f"{what} must be a number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        _bad("FIELD_INVALID", f"{what} must be finite, got {value!r}")
    if strictly_positive and val <= 0.0:
        _bad("FIELD_INVALID", f"{what} must be > 0, got {value!r}")
    if minimum is not None and val < minimum:
        _bad("FIELD_INVALID", f"{what} must be >= {minimum}, got {value!r}")
    if maximum is not None and val > maximum:
        _bad("FIELD_INVALID", f"{what} must be <= {maximum}, got {value!r}")
    return val


def _load_json_object(path: Path, *, code: str, what: str) -> Dict[str, Any]:
    if not path.is_file():
        _bad(code, f"{what} not found: {path}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _bad(code, f"{what} invalid JSON ({path}): {exc}")
    if not isinstance(obj, dict):
        _bad(code, f"{what} must be a JSON object: {path}")
    return obj


def _file_fp(path: Path, *, code: str, what: str) -> Dict[str, Any]:
    if not path.is_file():
        _bad(code, f"{what}: missing file {path}")
    return {"bytes": path.stat().st_size, "sha256": sha256_file(str(path))}


def _check_fp(root: Path, entry: Any, *, what: str, code: str,
              allowed_prefix: Optional[str] = None) -> Tuple[Path, str, int, str]:
    if not isinstance(entry, dict):
        _bad(code, f"{what}: fingerprint must be an object")
    rel = _clean_rel_path(entry.get("path"), what)
    if allowed_prefix is not None and not (rel == allowed_prefix or rel.startswith(allowed_prefix.rstrip("/") + "/")):
        _bad("PATH_INVALID", f"{what}: path {rel!r} outside {allowed_prefix!r}")
    b = entry.get("bytes")
    if isinstance(b, bool) or not isinstance(b, int) or b < 0:
        _bad(code, f"{what}: bytes must be a non-negative int")
    sha = entry.get("sha256")
    if not isinstance(sha, str) or not _HEX64.match(sha):
        _bad(code, f"{what}: sha256 must be 64 lowercase hex chars")
    p = _resolve_under(root, rel, what)
    if not p.is_file():
        _bad(code, f"{what}: file missing: {rel}")
    actual_bytes = p.stat().st_size
    if actual_bytes != b:
        _bad(code, f"{what}: bytes mismatch ({actual_bytes} != {b})")
    actual_sha = sha256_file(str(p))
    if actual_sha != sha:
        _bad(code, f"{what}: sha256 mismatch")
    return p, rel, b, sha


def canonical_dataset_sha256(files: Mapping[str, Any]) -> str:
    """SHA-256 of sorted ``"role:sha256\\n"`` lines (deterministic)."""
    if not isinstance(files, Mapping) or not files:
        _bad("DATASET_FILES_INVALID", "files mapping must be a non-empty object")
    lines: List[str] = []
    for role in sorted(files):
        if not isinstance(role, str) or not role:
            _bad("DATASET_FILES_INVALID", f"invalid role key {role!r}")
        ent = files[role]
        sha = ent.get("sha256") if isinstance(ent, dict) else ent
        if not isinstance(sha, str) or not _HEX64.match(sha):
            _bad("DATASET_FILES_INVALID", f"role {role!r}: invalid sha256")
        lines.append(f"{role}:{sha}\n")
    return _sha256_text("".join(lines))


def manifest_meta(manifest: Mapping[str, Any]) -> Dict[str, str]:
    """Identity tuple used by trainer/checkpoint metadata."""
    if not isinstance(manifest, Mapping):
        _bad("MANIFEST_INVALID", "manifest must be an object")
    out: Dict[str, str] = {}
    for key in ("manifest_id", "dataset_sha256", "split_manifest_sha256"):
        val = manifest.get(key)
        if not isinstance(val, str) or not _HEX64.match(val):
            _bad("MANIFEST_INVALID", f"manifest.{key} must be 64 lowercase hex chars")
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# Launch configuration
# ---------------------------------------------------------------------------

def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return True
        up = s.upper()
        if up in _PLACEHOLDERS:
            return True
        if (s.startswith("<") and s.endswith(">")):
            return True
    return False


def _validate_launch_mode_section(section: Any, mode: str) -> Dict[str, Any]:
    if not isinstance(section, dict):
        _bad("LAUNCH_SECTION_INVALID", f"launch config.{mode} must be an object")
    keys = set(section)
    expected = set(LAUNCH_FIELDS)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        _bad("LAUNCH_FIELD_MISSING", f"launch config.{mode} missing fields: {', '.join(missing)}")
    if extra:
        _bad("LAUNCH_FIELD_UNKNOWN", f"launch config.{mode} has unknown fields: {', '.join(extra)}")
    for k in LAUNCH_FIELDS:
        if _is_placeholder(section[k]):
            _bad("LAUNCH_PLACEHOLDER", f"launch config.{mode}.{k} must not be null/TBD/placeholder")

    out: Dict[str, Any] = {}
    out["batch_size"] = _require_int(section["batch_size"], f"{mode}.batch_size", minimum=1)
    out["grad_accum"] = _require_int(section["grad_accum"], f"{mode}.grad_accum", minimum=1)
    out["max_steps"] = _require_int(section["max_steps"], f"{mode}.max_steps", minimum=1)
    out["lr"] = _require_finite_number(section["lr"], f"{mode}.lr", strictly_positive=True)
    out["min_lr_ratio"] = _require_finite_number(
        section["min_lr_ratio"], f"{mode}.min_lr_ratio", minimum=0.0, maximum=1.0,
    )
    out["weight_decay"] = _require_finite_number(
        section["weight_decay"], f"{mode}.weight_decay", minimum=0.0,
    )
    out["warmup"] = _require_int(section["warmup"], f"{mode}.warmup", minimum=0)
    if not isinstance(section["grad_checkpoint"], bool):
        _bad("FIELD_INVALID", f"{mode}.grad_checkpoint must be a bool")
    out["grad_checkpoint"] = section["grad_checkpoint"]
    out["save_every"] = _require_int(section["save_every"], f"{mode}.save_every", minimum=0)
    out["eval_every"] = _require_int(section["eval_every"], f"{mode}.eval_every", minimum=0)
    out["seed"] = _require_int(
        section["seed"], f"{mode}.seed", minimum=0, maximum=2**32 - 1,
    )
    return out


def validate_launch_config(config: Any) -> Dict[str, Any]:
    """Validate launch config object; fail-closed, no defaults substituted."""
    if not isinstance(config, dict):
        _bad("LAUNCH_CONFIG_INVALID", "launch config must be a JSON object")
    keys = set(config)
    required = set(LAUNCH_TOP_LEVEL_FIELDS)
    missing = sorted(required - keys)
    extra = sorted(keys - required)
    if missing:
        _bad("LAUNCH_FIELD_MISSING", f"launch config missing fields: {', '.join(missing)}")
    if extra:
        _bad("LAUNCH_FIELD_UNKNOWN", f"launch config has unknown fields: {', '.join(extra)}")
    if config.get("schema") != LAUNCH_SCHEMA:
        _bad("LAUNCH_SCHEMA_MISMATCH", f"launch config schema must be {LAUNCH_SCHEMA!r}")
    approval_ref = config.get("approval_ref")
    if _is_placeholder(approval_ref) or not isinstance(approval_ref, str) or not approval_ref.strip():
        _bad("LAUNCH_APPROVAL_REF_MISSING", "launch config approval_ref is required (non-placeholder string)")
    seq_len = _require_int(config.get("seq_len"), "launch config.seq_len", minimum=8)
    out = {
        "schema": LAUNCH_SCHEMA,
        "approval_ref": approval_ref.strip(),
        "seq_len": seq_len,
        "pretrain": _validate_launch_mode_section(config.get("pretrain"), "pretrain"),
        "sft": _validate_launch_mode_section(config.get("sft"), "sft"),
    }
    return out


def load_launch_config(path: Any) -> Dict[str, Any]:
    """Load and validate a V3 launch config JSON file."""
    p = Path(str(path))
    if not p.is_file():
        _bad("LAUNCH_CONFIG_MISSING", f"launch config not found: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _bad("LAUNCH_CONFIG_INVALID", f"invalid launch config {p}: {exc}")
    return validate_launch_config(obj)


def validate_launch_for_bundle(config: Any, manifest: Mapping[str, Any], mode: str, *,
                               world_size: int = 1) -> Dict[str, Any]:
    """Cross-check launch config against bundle manifest and TH-01 coverage."""
    if mode not in LAUNCH_MODES:
        _bad("LAUNCH_MODE_INVALID", f"mode must be one of {LAUNCH_MODES}, got {mode!r}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        _bad("WORLD_SIZE_INVALID", f"world_size must be a positive int, got {world_size!r}")
    cfg = validate_launch_config(config)
    m_seq = manifest.get("seq_len") if isinstance(manifest, Mapping) else None
    if isinstance(m_seq, bool) or not isinstance(m_seq, int):
        _bad("MANIFEST_INVALID", "bundle manifest seq_len invalid")
    if cfg["seq_len"] != m_seq:
        _bad(
            "LAUNCH_SEQ_LEN_MISMATCH",
            f"launch config seq_len={cfg['seq_len']} != bundle manifest seq_len={m_seq}",
        )
    section = cfg[mode]
    result: Dict[str, Any] = {
        "mode": mode,
        "approval_ref": cfg["approval_ref"],
        "seq_len": m_seq,
        "world_size": world_size,
        "section": section,
    }
    if mode == "sft":
        files = manifest.get("files")
        train_ent = files.get("sft_train_tokens_bin") if isinstance(files, dict) else None
        windows = train_ent.get("windows") if isinstance(train_ent, dict) else None
        if isinstance(windows, bool) or not isinstance(windows, int) or windows < 1:
            _bad("BUNDLE_MANIFEST_INVALID", "bundle manifest has no valid sft_train_tokens_bin.windows")
        planned_windows = (
            section["max_steps"] * section["batch_size"] * section["grad_accum"] * world_size
        )
        if planned_windows < windows:
            _bad(
                "SFT_STEPS_BELOW_ONE_EPOCH",
                f"SFT training plan covers {planned_windows} windows < "
                f"n_windows_train={windows} (TH-01 requires >= 1 full epoch)",
            )
        result["sft_windows_train"] = windows
        result["planned_windows"] = planned_windows
    return result


# ---------------------------------------------------------------------------
# Bundle verification
# ---------------------------------------------------------------------------

def _verify_files_mapping(root: Path, manifest: Mapping[str, Any], split_manifest: Mapping[str, Any]) -> Dict[str, Any]:
    files = manifest.get("files")
    if not isinstance(files, dict):
        _bad("BUNDLE_MANIFEST_INVALID", "files must be an object")
    for role in BUNDLE_FILE_ROLES:
        if role not in files:
            _bad("BUNDLE_FILE_MISSING", f"bundle manifest files missing role {role!r}")
    split_outputs = split_manifest.get("outputs")
    if not isinstance(split_outputs, dict):
        _bad("SPLIT_MANIFEST_INVALID", "split manifest has no outputs mapping")
    checked: Dict[str, Any] = {}
    for role, raw_ent in files.items():
        if not isinstance(role, str) or not role:
            _bad("BUNDLE_MANIFEST_INVALID", "files role keys must be non-empty strings")
        ent = raw_ent
        if not isinstance(ent, dict):
            _bad("BUNDLE_FILE_INVALID", f"files.{role} must be an object")
        if ent.get("role") != role:
            _bad("BUNDLE_FILE_INVALID", f"files.{role}.role mismatch: {ent.get('role')!r}")
        p, rel, b, sha = _check_fp(
            root, ent, what=f"files.{role}", code="BUNDLE_FILE_MISMATCH",
        )
        # Must match the split manifest outputs fingerprint/entry exactly,
        # including the project-relative split output path.
        split_role = role
        if split_role not in split_outputs:
            _bad("BUNDLE_FILE_INVALID", f"files.{role} has no matching split manifest output")
        so = split_outputs[split_role]
        if so.get("path") != rel or so.get("bytes") != b or so.get("sha256") != sha:
            _bad("BUNDLE_SPLIT_MISMATCH", f"files.{role} differs from split manifest outputs.{split_role}")
        for k in ("tokens", "windows", "docs", "dtype", "rows", "ledger_version"):
            if k in so and ent.get(k) != so.get(k):
                _bad("BUNDLE_FILE_INVALID", f"files.{role}.{k} differs from split manifest output")
        checked[role] = {"path": rel, "bytes": b, "sha256": sha, **{
            k: ent[k] for k in ("tokens", "windows", "docs", "dtype", "rows", "ledger_version") if k in ent
        }}
    # Validate concrete sizes/tokens from split manifest outputs.
    out = split_manifest["outputs"]
    seq_len = split_manifest.get("params", {}).get("seq_len")
    for split in ("train", "val"):
        pt = out.get(f"pretrain_{split}_bin")
        if not isinstance(pt, dict) or pt.get("bytes", -1) % 2 != 0 or pt.get("bytes", -1) // 2 != pt.get("tokens"):
            _bad("BUNDLE_FILE_INVALID", f"pretrain_{split}_bin bytes/tokens mismatch")
        st = out.get(f"sft_{split}_tokens_bin")
        sm = out.get(f"sft_{split}_mask_bin")
        if not isinstance(st, dict) or not isinstance(sm, dict):
            _bad("BUNDLE_FILE_INVALID", f"sft_{split} outputs missing")
        w = st.get("windows")
        if isinstance(w, bool) or not isinstance(w, int) or w < 0:
            _bad("BUNDLE_FILE_INVALID", f"sft_{split}_tokens_bin.windows invalid")
        if sm.get("windows") != w:
            _bad("BUNDLE_FILE_INVALID", f"sft_{split} mask windows mismatch")
        if not isinstance(seq_len, int) or seq_len < 8:
            _bad("SPLIT_MANIFEST_INVALID", "split manifest seq_len invalid")
        if st.get("bytes") != 2 * seq_len * w or sm.get("bytes") != seq_len * w:
            _bad("BUNDLE_FILE_INVALID", f"sft_{split} bin sizes do not match seq_len*windows")
    return checked


def _verify_tokenizer_manifest(manifest: Mapping[str, Any], split_manifest: Mapping[str, Any]) -> None:
    tok = manifest.get("tokenizer")
    if not isinstance(tok, dict):
        _bad("BUNDLE_TOKENIZER_INVALID", "tokenizer must be an object")
    for k in ("path", "bytes", "sha256", "vocab_size", "eos_id", "user_id", "assistant_id"):
        if k not in tok:
            _bad("BUNDLE_TOKENIZER_INVALID", f"tokenizer missing field {k!r}")
    stok = split_manifest.get("tokenizer")
    if not isinstance(stok, dict):
        _bad("SPLIT_MANIFEST_INVALID", "split manifest tokenizer invalid")
    for k in ("path", "bytes", "sha256", "vocab_size", "eos_id", "user_id", "assistant_id"):
        if tok.get(k) != stok.get(k):
            _bad("BUNDLE_TOKENIZER_MISMATCH", f"tokenizer.{k} differs from split manifest")
    if tok.get("vocab_size") != 32768 or (tok.get("eos_id"), tok.get("user_id"), tok.get("assistant_id")) != (0, 6, 7):
        _bad("BUNDLE_TOKENIZER_MISMATCH", "tokenizer contract ids/vocab mismatch")


def _verify_quarantine_and_sources(
    root: Path,
    manifest: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    *,
    registry_path: Any = None,
    unified_manifest_path: Any = None,
) -> None:
    qg = manifest.get("quarantine_guard")
    if not isinstance(qg, dict):
        _bad("QUARANTINE_GUARD_INVALID", "quarantine_guard must be an object")
    allow = qg.get("allowlist")
    if not isinstance(allow, list) or not allow or any(s not in ALLOWLIST_V3 for s in allow):
        _bad("QUARANTINE_GUARD_INVALID", f"invalid allowlist: {allow!r}")
    if len(set(allow)) != len(allow):
        _bad("QUARANTINE_GUARD_INVALID", "allowlist duplicates")
    if qg.get("hits") != []:
        _bad("QUARANTINE_HITS", "quarantine_guard.hits must be empty")
    sqg = split_manifest.get("quarantine_guard")
    if not isinstance(sqg, dict) or sqg.get("allowlist") != allow or sqg.get("hits") != []:
        _bad("QUARANTINE_GUARD_MISMATCH", "bundle quarantine_guard differs from split manifest")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or len(sources) != len(allow):
        _bad("SOURCES_INVALID", "bundle sources must match allowlist length")
    for ent, sid in zip(sources, allow):
        if not isinstance(ent, dict) or ent.get("source_id") != sid:
            _bad("SOURCES_INVALID", "bundle sources order must match allowlist")
        if ent.get("license_status") != "PASS":
            _bad("SOURCE_STATUS_INVALID", f"source {sid!r} is not PASS")
        if not isinstance(ent.get("license_id"), str) or not ent.get("license_id"):
            _bad("SOURCES_INVALID", f"source {sid!r} license_id invalid")
        if not isinstance(ent.get("attribution_required"), bool):
            _bad("SOURCES_INVALID", f"source {sid!r} attribution_required must be bool")
        if ent.get("registry_sha256") != qg.get("registry_sha256"):
            _bad("SOURCES_INVALID", f"source {sid!r} registry_sha256 mismatch")

    # Load current/bundled registry + unified manifest and re-run preflight.
    inputs = split_manifest.get("inputs")
    if not isinstance(inputs, dict):
        _bad("SPLIT_MANIFEST_INVALID", "split manifest inputs missing")
    reg_in = inputs.get("registry")
    uni_in = inputs.get("unified_manifest")
    if not isinstance(reg_in, dict) or not isinstance(uni_in, dict):
        _bad("SPLIT_MANIFEST_INVALID", "split manifest registry/unified input refs missing")
    if registry_path is not None:
        reg_p = Path(str(registry_path))
        if not reg_p.is_absolute():
            reg_p = root / reg_p
        reg_p = reg_p.resolve()
        if not reg_p.is_file():
            _bad("REGISTRY_MISSING", f"registry not found: {reg_p}")
        if sha256_file(str(reg_p)) != reg_in.get("sha256"):
            _bad("REGISTRY_SHA_MISMATCH", "external registry sha256 differs from split manifest")
    else:
        reg_p = _resolve_under(root, reg_in.get("path"), "inputs.registry")
    if unified_manifest_path is not None:
        uni_p = Path(str(unified_manifest_path))
        if not uni_p.is_absolute():
            uni_p = root / uni_p
        uni_p = uni_p.resolve()
        if not uni_p.is_file():
            _bad("UNIFIED_MANIFEST_MISSING", f"unified manifest not found: {uni_p}")
        if sha256_file(str(uni_p)) != uni_in.get("sha256"):
            _bad("UNIFIED_SHA_MISMATCH", "external unified manifest sha256 differs from split manifest")
    else:
        uni_p = _resolve_under(root, uni_in.get("path"), "inputs.unified_manifest")

    try:
        reg = load_registry(reg_p)
        unified_raw = json.loads(uni_p.read_text(encoding="utf-8"))
    except (BuilderError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _bad("QUARANTINE_INPUT_INVALID", f"cannot load registry/unified manifest: {exc}")
    unified = {"raw": unified_raw, "sha256": sha256_file(str(uni_p)), "bytes": uni_p.stat().st_size}
    qi_meta = inputs.get("quarantine_index")
    qi = None
    if isinstance(qi_meta, dict):
        qi_p = _resolve_under(root, qi_meta.get("path"), "inputs.quarantine_index")
        if sha256_file(str(qi_p)) != qi_meta.get("sha256"):
            _bad("QUARANTINE_INDEX_MISMATCH", "quarantine index sha256 mismatch")
        try:
            qi = json.loads(qi_p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            _bad("QUARANTINE_INDEX_INVALID", f"quarantine index invalid: {exc}")
        if not isinstance(qi, dict):
            _bad("QUARANTINE_INDEX_INVALID", "quarantine index must be an object")
        qi = dict(qi)
        qi["sha256"] = qi_meta.get("sha256")
    try:
        pf = preflight_sources(allow, reg, unified, quarantine_index=qi)
    except BuilderError as exc:
        _bad("QUARANTINE_VALIDATION_FAILED", f"{exc.code}: {exc.message}")
    pq = pf["quarantine_guard"]
    if pq.get("registry_sha256") != qg.get("registry_sha256"):
        _bad("QUARANTINE_GUARD_MISMATCH", "registry sha256 in quarantine_guard mismatch")
    if pq.get("unified_manifest_sha256") != qg.get("unified_manifest_sha256"):
        _bad("QUARANTINE_GUARD_MISMATCH", "unified manifest sha256 in quarantine_guard mismatch")
    if pq.get("quarantine_index_sha256") != qg.get("quarantine_index_sha256"):
        _bad("QUARANTINE_GUARD_MISMATCH", "quarantine index sha256 in quarantine_guard mismatch")
    if pq.get("allowlist") != allow:
        _bad("QUARANTINE_GUARD_MISMATCH", "allowlist mismatch")
    # Compare source entries against registry/preflight.
    pf_by_id = {x["source_id"]: x for x in pf["sources"]}
    split_sources = split_manifest.get("sources")
    split_by_id = {
        x.get("source_id"): x for x in split_sources if isinstance(x, dict)
    } if isinstance(split_sources, list) else {}
    for ent in sources:
        sid = ent["source_id"]
        pfe = pf_by_id.get(sid)
        if pfe is None:
            _bad("SOURCES_INVALID", f"source {sid!r} missing from preflight")
        if ent["license_id"] != pfe.get("license_id"):
            _bad("SOURCES_INVALID", f"source {sid!r} license_id differs from registry")
        if ent["attribution_required"] != bool(pfe.get("attribution_required")):
            _bad("SOURCES_INVALID", f"source {sid!r} attribution_required differs from registry")
        se = split_by_id.get(sid)
        if se is None or se.get("license_id") != ent["license_id"] or se.get("license_status") != ent["license_status"] or bool(se.get("attribution_required")) != ent["attribution_required"]:
            _bad("SOURCES_INVALID", f"source {sid!r} differs from split manifest sources")


def verify_bundle_v3(
    bundle_dir: Any,
    *,
    split_dir: Any = None,
    registry_path: Any = None,
    unified_manifest_path: Any = None,
) -> Dict[str, Any]:
    """Verify an assembled V3 bundle without writing anything.

    Raises :class:`BundleError` on any missing, extra, tampered or inconsistent
    component.  Delegates full V3 split validation to
    ``v3.build_dataset_v3.check_split(..., root=bundle_dir, verify_inputs=True)``
    so no check is weakened when the bundle is mounted on Kaggle.
    """
    root = Path(str(bundle_dir)).resolve()
    if not root.is_dir():
        _bad("BUNDLE_MISSING", f"bundle directory not found: {root}")
    bm_path = root / BUNDLE_MANIFEST_FILENAME
    manifest = _load_json_object(bm_path, code="BUNDLE_MANIFEST_INVALID", what="bundle_manifest.json")
    for k in REQUIRED_BUNDLE_FIELDS:
        if k not in manifest:
            _bad("BUNDLE_FIELD_MISSING", f"bundle_manifest.json missing required field {k!r}")
    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        _bad("BUNDLE_FORMAT_MISMATCH", f"format_version={manifest.get('format_version')!r} != {BUNDLE_FORMAT_VERSION}")
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        _bad("BUNDLE_VERSION_MISMATCH", f"bundle_version={manifest.get('bundle_version')!r} != {BUNDLE_VERSION!r}")
    if manifest.get("split_version") != SPLIT_VERSION:
        _bad("SPLIT_VERSION_MISMATCH", f"split_version={manifest.get('split_version')!r} != {SPLIT_VERSION!r}")
    if not isinstance(manifest.get("created_utc"), str) or not manifest["created_utc"].strip():
        _bad("BUNDLE_MANIFEST_INVALID", "created_utc must be a non-empty string")
    _require_int(manifest.get("seed"), "seed")
    seq_len = _require_int(manifest.get("seq_len"), "seq_len", minimum=8)
    if manifest.get("overflow_policy") not in SFT_OVERFLOW_POLICIES:
        _bad("OVERFLOW_POLICY_NOT_APPROVED", f"overflow_policy={manifest.get('overflow_policy')!r}")
    sm_sha = manifest.get("split_manifest_sha256")
    if not isinstance(sm_sha, str) or not _HEX64.match(sm_sha):
        _bad("BUNDLE_MANIFEST_INVALID", "split_manifest_sha256 must be 64 lowercase hex chars")
    mid = manifest.get("manifest_id")
    if not isinstance(mid, str) or not _HEX64.match(mid):
        _bad("BUNDLE_MANIFEST_INVALID", "manifest_id must be 64 lowercase hex chars")
    dsha = manifest.get("dataset_sha256")
    if not isinstance(dsha, str) or not _HEX64.match(dsha):
        _bad("BUNDLE_MANIFEST_INVALID", "dataset_sha256 must be 64 lowercase hex chars")

    # Locate the bundled split manifest (self-contained layout).
    smeta = manifest.get("split_manifest")
    if smeta is None:
        sm_rel = SPLIT_MANIFEST_DEFAULT
    else:
        if not isinstance(smeta, dict):
            _bad("BUNDLE_MANIFEST_INVALID", "split_manifest must be an object")
        sm_rel = _clean_rel_path(smeta.get("path"), "split_manifest")
        if smeta.get("sha256") != sm_sha:
            _bad("SPLIT_MANIFEST_SHA_MISMATCH", "split_manifest.sha256 != split_manifest_sha256")
    sm_path = _resolve_under(root, sm_rel, "split_manifest")
    if not sm_path.is_file():
        _bad("SPLIT_MANIFEST_MISSING", f"split manifest not found in bundle: {sm_rel}")
    if sha256_file(str(sm_path)) != sm_sha:
        _bad("SPLIT_MANIFEST_SHA_MISMATCH", "bundled split manifest sha256 mismatch")
    if isinstance(smeta, dict) and smeta.get("bytes") != sm_path.stat().st_size:
        _bad("SPLIT_MANIFEST_SHA_MISMATCH", "split manifest bytes mismatch")
    if split_dir is not None:
        ext = Path(str(split_dir)).resolve()
        if ext.is_dir():
            ext = ext / "manifest.json"
        if not ext.is_file():
            _bad("SPLIT_MANIFEST_MISSING", f"external split manifest not found: {ext}")
        if sha256_file(str(ext)) != sm_sha:
            _bad("SPLIT_MANIFEST_SHA_MISMATCH", "external split manifest differs from bundle manifest")
    split_manifest = _load_json_object(sm_path, code="SPLIT_MANIFEST_INVALID", what="split manifest")
    if split_manifest.get("manifest_id") != mid:
        _bad("MANIFEST_ID_MISMATCH", "bundle manifest_id differs from split manifest_id")
    if split_manifest.get("split_version") != SPLIT_VERSION:
        _bad("SPLIT_VERSION_MISMATCH", "bundled split manifest split_version mismatch")
    if split_manifest.get("params", {}).get("seq_len") != seq_len:
        _bad("SEQ_LEN_MISMATCH", "bundle seq_len differs from split manifest")
    if split_manifest.get("seed") != manifest.get("seed"):
        _bad("SEED_MISMATCH", "bundle seed differs from split manifest")
    if split_manifest.get("params", {}).get("overflow_policy") != manifest.get("overflow_policy"):
        _bad("OVERFLOW_POLICY_MISMATCH", "bundle overflow_policy differs from split manifest")

    # Tokenizer + notice fingerprints must match both bundle and split manifest.
    tok = manifest.get("tokenizer")
    _verify_tokenizer_manifest(manifest, split_manifest)
    _check_fp(root, tok, what="tokenizer", code="TOKENIZER_FINGERPRINT_MISMATCH")
    ntf = manifest.get("notice")
    npath, nrel, nb, nsha = _check_fp(root, ntf, what="notice", code="NOTICE_MISMATCH")
    if not npath.read_bytes().strip():
        _bad("NOTICE_EMPTY", "bundled notice file is empty")
    sn = split_manifest.get("notice")
    if not isinstance(sn, dict) or (sn.get("path"), sn.get("bytes"), sn.get("sha256")) != (nrel, nb, nsha):
        _bad("NOTICE_MISMATCH", "bundle notice fingerprint differs from split manifest")

    # Trainer + runtime files.
    trainer = manifest.get("trainer")
    tp, trel, tb, tsha = _check_fp(root, trainer, what="trainer", code="TRAINER_FINGERPRINT_MISMATCH")
    if trel != TRAINER_REL_PATH:
        _bad("TRAINER_FINGERPRINT_MISMATCH", f"trainer.path must be {TRAINER_REL_PATH!r}, got {trel!r}")
    runtime = manifest.get("runtime_files")
    if not isinstance(runtime, list) or not runtime:
        _bad("RUNTIME_FILES_INVALID", "runtime_files must be a non-empty list")
    seen_rt: set = set()
    rt_summary: Dict[str, Any] = {}
    for ent in runtime:
        if not isinstance(ent, dict):
            _bad("RUNTIME_FILES_INVALID", "runtime_files entries must be objects")
        rel = _clean_rel_path(ent.get("path"), "runtime_files")
        if rel in seen_rt:
            _bad("RUNTIME_FILES_INVALID", f"duplicate runtime file {rel!r}")
        seen_rt.add(rel)
        _, rr, rb, rsha = _check_fp(root, ent, what=f"runtime:{rel}", code="RUNTIME_FINGERPRINT_MISMATCH")
        rt_summary[rr] = {"bytes": rb, "sha256": rsha}
    missing_rt = [r for r in RUNTIME_REQUIRED if r not in seen_rt]
    if missing_rt:
        _bad("RUNTIME_FILES_INVALID", f"runtime_files missing required files: {missing_rt}")
    builder = split_manifest.get("builder")
    if not isinstance(builder, dict) or builder.get("path") != "v3/build_dataset_v3.py":
        _bad("BUILDER_SHA_MISMATCH", "split manifest builder fingerprint invalid")
    br = rt_summary.get("v3/build_dataset_v3.py")
    if not br or br["bytes"] != builder.get("bytes") or br["sha256"] != builder.get("sha256"):
        _bad("BUILDER_SHA_MISMATCH", "bundled v3/build_dataset_v3.py differs from split manifest builder fingerprint")

    # Optional launcher fingerprints (included by pack_kaggle_bundle_v3.py).
    launchers = manifest.get("launchers")
    if launchers is not None:
        if not isinstance(launchers, list):
            _bad("LAUNCHER_FILES_INVALID", "launchers must be a list")
        seen_l: set = set()
        for ent in launchers:
            if not isinstance(ent, dict):
                _bad("LAUNCHER_FILES_INVALID", "launcher entry must be an object")
            rel = _clean_rel_path(ent.get("path"), "launchers")
            if rel in seen_l:
                _bad("LAUNCHER_FILES_INVALID", f"duplicate launcher {rel!r}")
            seen_l.add(rel)
            _check_fp(root, ent, what=f"launcher:{rel}", code="LAUNCHER_FINGERPRINT_MISMATCH")
        missing_l = [x for x in LAUNCHER_FILES if x not in seen_l]
        if missing_l:
            _bad("LAUNCHER_FILES_INVALID", f"launchers missing: {missing_l}")

    # Optional bundle-level inputs/processed/files maps (verify if present).
    for extra_key in ("inputs", "processed_outputs", "split_outputs"):
        extra = manifest.get(extra_key)
        if extra is not None:
            if not isinstance(extra, dict) or not extra:
                _bad("BUNDLE_MANIFEST_INVALID", f"{extra_key} must be a non-empty object")
            for name, ent in extra.items():
                _check_fp(root, ent, what=f"{extra_key}.{name}", code="BUNDLE_EXTRA_MISMATCH")

    # Full V3 split verification at bundle root (including verify_inputs=True).
    try:
        summary = check_split(sm_path, root=root, verify_inputs=True)
    except BuilderError as exc:
        _bad(exc.code or "SPLIT_CHECK_FAILED", f"{exc.message}")
    # Cross-check split manifest builder/approval etc. already done by check_split.
    if summary["manifest_id"] != mid:
        _bad("MANIFEST_ID_MISMATCH", "check_split manifest_id mismatch")

    files_summary = _verify_files_mapping(root, manifest, split_manifest)
    if canonical_dataset_sha256(manifest["files"]) != dsha:
        _bad("DATASET_SHA_MISMATCH", "dataset_sha256 does not match files mapping")

    # Quarantine/sources and optional external registry/unified sync.
    _verify_quarantine_and_sources(
        root, manifest, split_manifest,
        registry_path=registry_path,
        unified_manifest_path=unified_manifest_path,
    )

    # Metadata triple sanity.
    meta = manifest_meta(manifest)
    if meta["dataset_sha256"] != dsha or meta["split_manifest_sha256"] != sm_sha:
        _bad("BUNDLE_MANIFEST_INVALID", "manifest_meta mismatch")

    return {
        "status": "BUNDLE_CHECK_OK",
        "bundle_dir": str(root),
        "bundle_manifest": BUNDLE_MANIFEST_FILENAME,
        "manifest_id": mid,
        "manifest_core_sha256": split_manifest.get("manifest_core_sha256"),
        "dataset_sha256": dsha,
        "split_manifest_sha256": sm_sha,
        "split_manifest_path": sm_rel,
        "root": str(root),
        "seq_len": seq_len,
        "seed": manifest["seed"],
        "overflow_policy": manifest["overflow_policy"],
        "files_checked": sorted(files_summary),
        "required_files_checked": len(BUNDLE_FILE_ROLES),
        "runtime_files_checked": len(rt_summary),
        "roles": files_summary,
        "split_check": summary,
        "launch_config": None,
    }
