#!/usr/bin/env python3
"""Task 04 CPU-only parity, metadata and reproducibility verification.

This module verifies, without modifying approved contracts and without
training/GPU/network:

* tokenizer contract (vocab 32768, special ids 0/6/7 and all 8 special tokens);
* canonical Evaluation V3 prompt IDs (deterministic, end with <|assistant|>,
  mask marker valid) across a whole suite and for the selected parity task;
* artifact SHA-256 / byte fingerprints and config/checkpoint metadata
  (safetensors header, config JSON, checkpoint.pt existence/fingerprint);
* PythonGenerationBackend vs RustGenerationBackend greedy output parity and
  per-backend deterministic sampling on the local micro smoke artifacts;
* generation metadata identity/hash consistency for both backends;
* a CPU-only micro benchmark (cold load / preflight and per-call latency).

The micro smoke model in ``out_smoke`` is NOT a 50M V3 model.  Passing checks
here never claims TH-06 parity/tolerances approval, never claims production
evidence eligibility and never changes owner statuses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_v3.backends import (  # noqa: E402
    BackendError,
    PythonGenerationBackend,
    RustGenerationBackend,
)
from eval_v3.protocol import (  # noqa: E402
    ProtocolError,
    build_prompt,
    load_suite,
    sha256_file,
)
from v3.generation_contract import validate_generation_record  # noqa: E402
from v3.role_contract import (  # noqa: E402
    ASSISTANT_ID,
    EOS_ID,
    USER_ID,
    VOCAB_SIZE,
    SPECIAL_TOKENS,
)

REPORT_SCHEMA = "techcore.eval_v3.task04_cpu_parity_reproducibility.v1"
PROTOCOL_50M_SCHEMA = "techcore.eval_v3.parity_protocol_50m_v3.v1"
STATUS_VERIFIED_MICRO = "CPU_MICRO_SMOKE_VERIFIED_PARTIAL_NEEDS_OWNER_TH-06"
STATUS_VERIFIED_50M_OBSERVED = "CPU_50M_V3_OBSERVED_PARTIAL_NEEDS_OWNER_TH-06"
STATUS_FAILED = "VERIFICATION_FAILED"
PROTOCOL_50M_DOC_REF = "eval_v3/reports/PARITY_PROTOCOL_50M_V3.md"
EXPECTED_50M_PARAMS = 39_330_304
EXPECTED_50M_CONFIG = {
    "vocab_size": 32768,
    "d_model": 512,
    "n_layers": 8,
    "n_heads": 8,
    "n_kv_heads": 2,
    "d_ff": 1408,
    "max_seq_len": 2048,
    "rope_theta": 100000.0,
    "tie_word_embeddings": True,
    "eps": 1e-5,
}
CANONICAL_TOKENIZER_SHA256 = "e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2"
REQUIRED_METADATA_KEYS = (
    "backend", "schema", "mode", "seed", "model_identity", "params",
    "prompt_tokens", "generated_token_count", "completion_tokens",
    "finish_reason", "eos_observed", "duration_ms", "error", "runtime",
    "task_id",
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _check(name: str, ok: bool, detail: Any = None) -> Dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def inspect_tokenizer(tokenizer_path: Path) -> Dict[str, Any]:
    """Load tokenizer and verify the canonical special-id contract."""
    p = Path(tokenizer_path)
    if not p.is_file():
        raise ProtocolError("TOKENIZER_MISSING", f"tokenizer not found: {p}")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(p))
    except Exception as exc:
        raise ProtocolError("TOKENIZER_LOAD_FAILED", f"cannot load tokenizer {p}: {exc}") from exc
    vocab = tok.get_vocab_size()
    ids = {
        "eos_id": tok.token_to_id("<|eos|>"),
        "user_id": tok.token_to_id("<|user|>"),
        "assistant_id": tok.token_to_id("<|assistant|>"),
    }
    special_map = {s: tok.token_to_id(s) for s in SPECIAL_TOKENS}
    ok = (
        vocab == VOCAB_SIZE
        and ids == {"eos_id": EOS_ID, "user_id": USER_ID, "assistant_id": ASSISTANT_ID}
        and all(isinstance(v, int) and 0 <= v < VOCAB_SIZE for v in special_map.values())
    )
    if not ok:
        raise ProtocolError(
            "TOKENIZER_CONTRACT_MISMATCH",
            f"tokenizer contract mismatch: vocab={vocab}, ids={ids}, specials={special_map}",
        )
    return {
        "path": str(p),
        "sha256": sha256_file(p),
        "bytes": p.stat().st_size,
        "vocab_size": vocab,
        "ids": ids,
        "special_token_ids": special_map,
        "status": "OK",
    }


def inspect_config(config_path: Path) -> Dict[str, Any]:
    p = Path(config_path)
    if not p.is_file():
        raise ProtocolError("CONFIG_MISSING", f"config.json not found: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError("CONFIG_INVALID", f"cannot parse {p}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ProtocolError("CONFIG_INVALID", "config.json must be an object")
    required = ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ProtocolError("CONFIG_INVALID", f"config missing fields: {missing}")
    vocab = int(cfg.get("vocab_size", VOCAB_SIZE))
    d = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"])
    d_ff = int(cfg["d_ff"])
    if vocab != VOCAB_SIZE or n_heads <= 0 or d % n_heads != 0:
        raise ProtocolError("CONFIG_INVALID", "config vocab/heads inconsistent with V3 contract")
    head_dim = d // n_heads
    kv_dim = n_kv_heads * head_dim
    per_layer = d * d + 2 * d * kv_dim + d * d + 3 * d * d_ff + 2 * d
    expected_params = int(vocab * d + n_layers * per_layer + d)
    raw_sha = sha256_file(p)
    semantic = dict(cfg)
    semantic["vocab_size"] = vocab
    semantic_sha = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "path": str(p),
        "sha256": raw_sha,
        "bytes": p.stat().st_size,
        "config": semantic,
        "expected_params_formula": expected_params,
        "semantic_config_sha256_utf8_json": semantic_sha,
        "is_50m_config": (
            d == 512 and n_layers == 8 and n_heads == 8 and n_kv_heads == 2
            and d_ff == 1408 and int(cfg["max_seq_len"]) == 2048 and expected_params == 39_330_304
        ),
    }


def inspect_safetensors(path: Path) -> Dict[str, Any]:
    """Read safetensors header metadata and fingerprint the whole file."""
    p = Path(path)
    if not p.is_file():
        raise ProtocolError("MODEL_ARTIFACT_MISSING", f"safetensors not found: {p}")
    with p.open("rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ProtocolError("SAFETENSORS_INVALID", "truncated header length")
        n = struct.unpack("<Q", head)[0]
        if n <= 0 or n > 64 * 1024 * 1024:
            raise ProtocolError("SAFETENSORS_INVALID", f"implausible header length {n}")
        raw_header = f.read(n)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:
        raise ProtocolError("SAFETENSORS_INVALID", f"invalid header JSON: {exc}") from exc
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    dtypes = sorted({str(v.get("dtype")) for v in tensors.values() if isinstance(v, dict)})
    param_count = 0
    tensor_shapes: Dict[str, List[int]] = {}
    for name, ent in tensors.items():
        if not isinstance(ent, dict):
            continue
        shape = ent.get("shape")
        if not isinstance(shape, list) or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in shape):
            raise ProtocolError("SAFETENSORS_INVALID", f"tensor {name!r} has invalid shape")
        numel = 1
        for dim in shape:
            numel *= dim
        param_count += numel
        tensor_shapes[str(name)] = list(shape)
    return {
        "path": str(p),
        "sha256": sha256_file(p),
        "bytes": p.stat().st_size,
        "tensor_count": len(tensors),
        "param_count": param_count,
        "tensor_shapes": tensor_shapes,
        "dtypes": dtypes,
        "header_metadata": metadata,
        "header_sha256": hashlib.sha256(raw_header).hexdigest(),
    }


def inspect_tc4_config(path: Path) -> Dict[str, Any]:
    """Parse the embedded config JSON of a ``.tc4`` Rust checkpoint header."""
    p = Path(path)
    if not p.is_file():
        raise ProtocolError("MODEL_ARTIFACT_MISSING", f"tc4 checkpoint not found: {p}")
    try:
        with p.open("rb") as f:
            magic = f.read(4)
            if magic != b"TC4\x01":
                raise ProtocolError("TC4_INVALID", f"unexpected tc4 magic {magic!r}")
            len_bytes = f.read(4)
            if len(len_bytes) != 4:
                raise ProtocolError("TC4_INVALID", "truncated tc4 config length")
            n = struct.unpack("<I", len_bytes)[0]
            if n <= 0 or n > 4 * 1024 * 1024:
                raise ProtocolError("TC4_INVALID", f"implausible tc4 config length {n}")
            raw = f.read(n)
            if len(raw) != n:
                raise ProtocolError("TC4_INVALID", "truncated tc4 config JSON")
    except ProtocolError:
        raise
    except OSError as exc:
        raise ProtocolError("TC4_INVALID", f"cannot read tc4 checkpoint {p}: {exc}") from exc
    try:
        cfg = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ProtocolError("TC4_INVALID", f"invalid tc4 embedded config JSON: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ProtocolError("TC4_INVALID", "tc4 embedded config must be object")
    semantic_sha = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "path": str(p),
        "sha256": sha256_file(p),
        "bytes": p.stat().st_size,
        "config": cfg,
        "config_sha256_utf8_json": semantic_sha,
        "status": "OK",
    }


def _config_matches_50m(cfg: Mapping[str, Any]) -> bool:
    if not isinstance(cfg, Mapping):
        return False
    for k in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len"):
        val = cfg.get(k)
        if isinstance(val, bool) or not isinstance(val, int) or val != EXPECTED_50M_CONFIG[k]:
            return False
    if cfg.get("tie_word_embeddings") is not True:
        return False
    try:
        rope = float(cfg.get("rope_theta"))
        eps = float(cfg.get("eps"))
    except (TypeError, ValueError):
        return False
    if abs(rope - EXPECTED_50M_CONFIG["rope_theta"]) > 1e-6:
        return False
    if abs(eps - EXPECTED_50M_CONFIG["eps"]) > 1e-9:
        return False
    return True


def _configs_match_required(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Compare the required 50M architecture fields across configs with float tolerance."""
    for k in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len"):
        if a.get(k) != b.get(k):
            return False
    if bool(a.get("tie_word_embeddings")) != bool(b.get("tie_word_embeddings")):
        return False
    try:
        return (
            abs(float(a.get("rope_theta")) - float(b.get("rope_theta"))) <= 1e-6
            and abs(float(a.get("eps")) - float(b.get("eps"))) <= 1e-9
        )
    except (TypeError, ValueError):
        return False


def check_50m_artifact_contract(
    tokenizer_info: Mapping[str, Any],
    config_info: Optional[Mapping[str, Any]],
    safetensors_info: Mapping[str, Any],
    tc4_info: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Verify artifact identity for a real 50M V3 checkpoint (fail-closed result).

    Any micro/smoke artifact, wrong tokenizer, wrong config shape/params, or
    mismatched Python/Rust embedded config yields ``is_real_50m_v3=False`` with
    explicit errors.  It never grants TH-06 or production evidence status.
    """
    checks: Dict[str, bool] = {}
    errors: List[str] = []
    tok = tokenizer_info or {}
    cfg_ent = config_info or {}
    sf = safetensors_info or {}
    tc4 = tc4_info or {}
    py_cfg = cfg_ent.get("config") if isinstance(cfg_ent.get("config"), Mapping) else {}
    tc4_cfg = tc4.get("config") if isinstance(tc4.get("config"), Mapping) else {}

    checks["tokenizer_vocab_32768"] = tok.get("vocab_size") == VOCAB_SIZE
    checks["tokenizer_ids_0_6_7"] = tok.get("ids") == {"eos_id": EOS_ID, "user_id": USER_ID, "assistant_id": ASSISTANT_ID}
    checks["tokenizer_special_map_complete"] = (
        isinstance(tok.get("special_token_ids"), Mapping)
        and set(tok["special_token_ids"]) == set(SPECIAL_TOKENS)
        and all(isinstance(v, int) and 0 <= v < VOCAB_SIZE for v in tok["special_token_ids"].values())
    )
    checks["tokenizer_canonical_sha256"] = tok.get("sha256") == CANONICAL_TOKENIZER_SHA256
    checks["config_50m_contract"] = bool(cfg_ent.get("is_50m_config")) and _config_matches_50m(py_cfg)
    checks["config_params_formula_50m"] = cfg_ent.get("expected_params_formula") == EXPECTED_50M_PARAMS
    checks["safetensors_param_count_50m"] = sf.get("param_count") == EXPECTED_50M_PARAMS
    checks["tc4_present_and_parsed"] = bool(tc4.get("sha256")) and bool(tc4_cfg)
    checks["tc4_config_50m"] = _config_matches_50m(tc4_cfg)
    checks["python_tc4_config_match"] = bool(py_cfg) and bool(tc4_cfg) and _configs_match_required(py_cfg, tc4_cfg)
    checks["tokenizer_sha256_present"] = isinstance(tok.get("sha256"), str) and len(tok.get("sha256", "")) == 64

    for name, ok in checks.items():
        if not ok:
            if name.startswith("tokenizer"):
                errors.append(f"tokenizer contract/identity failed: {name}")
            elif name.startswith("config"):
                errors.append(f"config is not the canonical 50M V3 contract: {name}")
            elif name.startswith("safetensors"):
                errors.append(f"safetensors params != {EXPECTED_50M_PARAMS}: {name}")
            else:
                errors.append(f".tc4/Python artifact identity mismatch: {name}")
    is_50m = all(checks.values())
    return {
        "schema": PROTOCOL_50M_SCHEMA,
        "protocol_doc": PROTOCOL_50M_DOC_REF,
        "expected_params": EXPECTED_50M_PARAMS,
        "observed_params": {
            "config_formula": cfg_ent.get("expected_params_formula"),
            "safetensors_param_count": sf.get("param_count"),
        },
        "expected_tokenizer_sha256": CANONICAL_TOKENIZER_SHA256,
        "observed_tokenizer_sha256": tok.get("sha256"),
        "artifact_sha256": {
            "python_safetensors": sf.get("sha256"),
            "tc4": tc4.get("sha256"),
            "tokenizer": tok.get("sha256"),
            "config": cfg_ent.get("sha256"),
        },
        "checks": checks,
        "errors": errors,
        "is_real_50m_v3": is_50m,
        "owner_thresholds_approved": False,
        "parity_claimed": False,
    }


def validate_50m_artifact_contract(
    tokenizer_info: Mapping[str, Any],
    config_info: Optional[Mapping[str, Any]],
    safetensors_info: Mapping[str, Any],
    tc4_info: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Strict guard: raise unless artifacts are a real 50M V3 checkpoint."""
    contract = check_50m_artifact_contract(tokenizer_info, config_info, safetensors_info, tc4_info)
    if not contract["is_real_50m_v3"]:
        raise ProtocolError(
            "NOT_REAL_50M_V3",
            "artifacts do not satisfy the real 50M V3 contract: " + "; ".join(contract["errors"][:4]),
        )
    return contract


def verify_prompt_ids(tasks: Sequence[Mapping[str, Any]], tokenizer: Any) -> Dict[str, Any]:
    """Verify deterministic canonical prompt IDs for all tasks and one target."""
    if not tasks:
        raise ProtocolError("PROMPT_SUITE_EMPTY", "no tasks to verify")
    task_ids = [t.get("id") for t in tasks]
    if any(not isinstance(x, str) or not x for x in task_ids) or len(set(task_ids)) != len(task_ids):
        raise ProtocolError("PROMPT_TASK_IDS_INVALID", "task ids missing or duplicated")
    hashes = hashlib.sha256()
    prompt_lengths: List[int] = []
    for task in tasks:
        p1 = build_prompt(dict(task), tokenizer)
        p2 = build_prompt(dict(task), tokenizer)
        ids = p1["prompt_ids"]
        if ids != p2["prompt_ids"]:
            raise ProtocolError("PROMPT_NONDETERMINISTIC", f"prompt ids differ between builds for {task.get('id')}")
        if not ids or ids[-1] != ASSISTANT_ID:
            raise ProtocolError("PROMPT_MARKER_INVALID", f"{task.get('id')}: prompt must end with <|assistant|>")
        if p1["generation_marker_pos"] != len(ids) - 1:
            raise ProtocolError("PROMPT_MARKER_INVALID", f"{task.get('id')}: generation marker not last")
        if USER_ID not in ids:
            raise ProtocolError("PROMPT_MARKER_INVALID", f"{task.get('id')}: user role marker missing")
        if any(isinstance(x, bool) or not isinstance(x, int) or not (0 <= x < VOCAB_SIZE) for x in ids):
            raise ProtocolError("PROMPT_ID_INVALID", f"{task.get('id')}: invalid token id")
        hashes.update(json.dumps([task["id"], ids], separators=(",", ":")).encode("utf-8"))
        prompt_lengths.append(len(ids))
    return {
        "suite_tasks_verified": len(tasks),
        "deterministic_rebuild": True,
        "all_end_with_assistant_marker": True,
        "all_contain_user_marker": True,
        "all_ids_in_vocab": True,
        "tree_sha256_over_task_prompt_ids": hashes.hexdigest(),
        "min_prompt_tokens": min(prompt_lengths),
        "max_prompt_tokens": max(prompt_lengths),
        "mean_prompt_tokens": round(sum(prompt_lengths) / len(prompt_lengths), 3),
    }


def _to_backend_error(exc: Exception, context: str) -> None:
    if isinstance(exc, ProtocolError):
        raise exc
    if isinstance(exc, BackendError):
        raise exc
    raise ProtocolError("PARITY_VERIFY_ERROR", f"{context}: {type(exc).__name__}: {exc}") from exc


def _summarize_times(values: Sequence[float]) -> Dict[str, Any]:
    vals = [float(v) for v in values]
    return {
        "runs": len(vals),
        "min_ms": round(min(vals), 3),
        "median_ms": round(statistics.median(vals), 3),
        "max_ms": round(max(vals), 3),
        "mean_ms": round(sum(vals) / len(vals), 3),
        "all_ms": [round(v, 3) for v in vals],
    }


def run_verification(
    *,
    model_py: Path,
    model_rust: Path,
    tokenizer_path: Path,
    rust_binary: Path,
    suite_path: Path,
    task_id: str,
    max_new_tokens: int = 4,
    sampling_tokens: int = 2,
    benchmark_runs: int = 3,
    device: str = "cpu",
    require_50m: bool = False,
) -> Dict[str, Any]:
    """Run the complete CPU-only verification and micro benchmark.

    ``require_50m=True`` is the strict real-50M protocol guard: it fails closed
    with ``PARITY_REQUIRES_REAL_50M_V3`` before loading model backends unless
    the artifacts satisfy the full 50M V3 identity/config/tokenizer contract.
    """
    tokenizer_info = inspect_tokenizer(tokenizer_path)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))

    tasks, suite_sha = load_suite(suite_path)
    by_id = {t["id"]: t for t in tasks}
    if task_id not in by_id:
        raise ProtocolError("TASK_NOT_FOUND", f"task_id {task_id!r} not in {suite_path}")
    prompt_info = verify_prompt_ids(tasks, tok)
    target_task = by_id[task_id]
    target_prompt = build_prompt(target_task, tok)

    cfg = inspect_config(Path(model_py) / "config.json") if Path(model_py).is_dir() else None
    st_path = Path(model_py) / "model.safetensors" if Path(model_py).is_dir() else Path(model_py)
    st_info = inspect_safetensors(st_path)
    checkpoint_pt = Path(model_py) / "checkpoint.pt" if Path(model_py).is_dir() else Path(model_py).parent / "checkpoint.pt"
    checkpoint_pt_info = None
    if checkpoint_pt.is_file():
        checkpoint_pt_info = {
            "path": str(checkpoint_pt),
            "bytes": checkpoint_pt.stat().st_size,
            "sha256": sha256_file(checkpoint_pt),
            "exists": True,
        }
    tc4_info: Dict[str, Any] = {
        "path": str(model_rust),
        "bytes": Path(model_rust).stat().st_size if Path(model_rust).is_file() else None,
        "sha256": sha256_file(model_rust) if Path(model_rust).is_file() else None,
    }
    try:
        tc4_parsed = inspect_tc4_config(Path(model_rust))
        tc4_info.update({
            "config": tc4_parsed["config"],
            "embedded_config_sha256_utf8_json": tc4_parsed["config_sha256_utf8_json"],
            "parse_status": "OK",
        })
    except ProtocolError as exc:
        tc4_parsed = None
        tc4_info.update({"parse_status": "FAILED", "parse_error": str(exc), "error_code": exc.code})
    binary_info = {
        "path": str(rust_binary),
        "bytes": Path(rust_binary).stat().st_size if Path(rust_binary).is_file() else None,
        "sha256": sha256_file(rust_binary) if Path(rust_binary).is_file() else None,
    }
    suite_info = {"path": str(suite_path), "sha256": suite_sha, "bytes": Path(suite_path).stat().st_size}

    contract = check_50m_artifact_contract(
        tokenizer_info, cfg, st_info,
        tc4_info if tc4_parsed is not None else None,
    )
    claims_50m_shape = bool((cfg or {}).get("is_50m_config"))
    if require_50m and not contract["is_real_50m_v3"]:
        raise ProtocolError(
            "PARITY_REQUIRES_REAL_50M_V3",
            "strict real-50M protocol rejected artifacts: "
            + "; ".join(contract["errors"][:5]),
        )

    checks: List[Dict[str, Any]] = []
    checks.append(_check(
        "tokenizer_contract",
        tokenizer_info["status"] == "OK" and tokenizer_info["vocab_size"] == VOCAB_SIZE,
        tokenizer_info,
    ))
    checks.append(_check(
        "prompt_ids_suite_deterministic",
        prompt_info["deterministic_rebuild"] and prompt_info["all_end_with_assistant_marker"],
        prompt_info,
    ))
    if claims_50m_shape:
        checks.append(_check("real_50m_artifact_contract", contract["is_real_50m_v3"], contract))
    else:
        checks.append(_check(
            "micro_scope_explicitly_not_50m_parity", True,
            {
                "micro_smoke_only": True,
                "real_50m_v3_contract": contract["is_real_50m_v3"],
                "contract_errors": contract["errors"],
                "note": "Micro smoke artifacts are explicitly NOT 50M V3 artifacts and this report is NOT 50M parity.",
            },
        ))

    # Backends: fail-closed preflight, then generate.
    py = PythonGenerationBackend(
        model_py, tokenizer_path=tokenizer_path, tokenizer=tok,
        max_seq_len=2048, max_new_tokens_cap=max_new_tokens, device=device,
    )
    rs = RustGenerationBackend(
        model_rust, tokenizer_path=tokenizer_path, tokenizer=tok,
        binary=str(rust_binary), max_seq_len=2048, max_new_tokens_cap=max_new_tokens,
    )
    t0 = time.perf_counter()
    pre_py = py.preflight()
    py_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    t0 = time.perf_counter()
    pre_rs = rs.preflight()
    rs_load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    checks.append(_check(
        "python_backend_preflight",
        pre_py.get("status") == "BACKEND_PREFLIGHT_OK" and not pre_py.get("test_only"),
        {"status": pre_py.get("status"), "params": pre_py.get("params"), "load_wall_ms": py_load_ms},
    ))
    checks.append(_check(
        "rust_backend_preflight",
        pre_rs.get("status") == "BACKEND_PREFLIGHT_OK" and not pre_rs.get("test_only"),
        {"status": pre_rs.get("status"), "params": pre_rs.get("model_identity", {}).get("params"),
         "load_wall_ms": rs_load_ms},
    ))

    # Greedy repeated benchmark + parity.
    py_greedy: List[Dict[str, Any]] = []
    rs_greedy: List[Dict[str, Any]] = []
    py_wall: List[float] = []
    rs_wall: List[float] = []
    for _ in range(max(1, benchmark_runs)):
        t = time.perf_counter()
        rec = py.generate(target_task, target_prompt["prompt_ids"], max_new_tokens=max_new_tokens, mode="greedy", seed=42)
        py_wall.append((time.perf_counter() - t) * 1000.0)
        py_greedy.append(validate_generation_record(rec))
        t = time.perf_counter()
        rec = rs.generate(target_task, target_prompt["prompt_ids"], max_new_tokens=max_new_tokens, mode="greedy", seed=42)
        rs_wall.append((time.perf_counter() - t) * 1000.0)
        rs_greedy.append(validate_generation_record(rec))

    p0, r0 = py_greedy[0], rs_greedy[0]
    parity_fields = ("generated_token_ids", "stop_reason", "ended_with_eos", "completion_tokens", "decoding_steps", "text")
    parity_compare = {k: {"python": p0.get(k), "rust": r0.get(k), "equal": p0.get(k) == r0.get(k)} for k in parity_fields}
    checks.append(_check(
        "greedy_token_and_contract_parity",
        all(v["equal"] for v in parity_compare.values()),
        parity_compare,
    ))
    checks.append(_check(
        "python_greedy_deterministic",
        all(r["generated_token_ids"] == p0["generated_token_ids"] for r in py_greedy),
        [r["generated_token_ids"] for r in py_greedy],
    ))
    checks.append(_check(
        "rust_greedy_deterministic",
        all(r["generated_token_ids"] == r0["generated_token_ids"] for r in rs_greedy),
        [r["generated_token_ids"] for r in rs_greedy],
    ))

    # Sampling determinism per backend (RNG differs by design, no cross equality).
    py_sampling = [
        validate_generation_record(py.generate(target_task, target_prompt["prompt_ids"],
                                               max_new_tokens=sampling_tokens, mode="sampling", seed=7))
        for _ in range(2)
    ]
    rs_sampling = [
        validate_generation_record(rs.generate(target_task, target_prompt["prompt_ids"],
                                               max_new_tokens=sampling_tokens, mode="sampling", seed=7))
        for _ in range(2)
    ]
    checks.append(_check(
        "python_sampling_deterministic_per_backend",
        py_sampling[0]["generated_token_ids"] == py_sampling[1]["generated_token_ids"],
        [r["generated_token_ids"] for r in py_sampling],
    ))
    checks.append(_check(
        "rust_sampling_deterministic_per_backend",
        rs_sampling[0]["generated_token_ids"] == rs_sampling[1]["generated_token_ids"],
        [r["generated_token_ids"] for r in rs_sampling],
    ))

    pm, rm = p0["metadata"], r0["metadata"]
    common_missing = {
        "python": [k for k in REQUIRED_METADATA_KEYS if k not in pm],
        "rust": [k for k in REQUIRED_METADATA_KEYS if k not in rm],
    }
    checks.append(_check(
        "generation_metadata_required_keys",
        not common_missing["python"] and not common_missing["rust"],
        common_missing,
    ))
    pid, rid = pm.get("model_identity", {}), rm.get("model_identity", {})
    expected_cfg_params = cfg["expected_params_formula"] if cfg else pre_py.get("params")
    metadata_checks = {
        "python_checkpoint_sha_matches_safetensors": pid.get("checkpoint_sha256") == st_info["sha256"],
        "python_config_sha_matches_file": pid.get("config_sha256") == (cfg or {}).get("sha256"),
        "python_tokenizer_sha_matches": pid.get("tokenizer_sha256") == tokenizer_info["sha256"],
        "rust_model_sha_matches_tc4": rid.get("model_sha256") == tc4_info["sha256"],
        "rust_tokenizer_sha_matches": rid.get("tokenizer_sha256") == tokenizer_info["sha256"],
        "rust_binary_sha_matches": rid.get("binary_sha256") == binary_info["sha256"],
        "params_match_formula": pm.get("params") == rm.get("params") == pre_py.get("params") == expected_cfg_params,
        "prompt_tokens_match": pm.get("prompt_tokens") == rm.get("prompt_tokens") == len(target_prompt["prompt_ids"]),
        "completion_tokens_match": pm.get("completion_tokens") == rm.get("completion_tokens") == p0["completion_tokens"],
        "finish_reason_match": pm.get("finish_reason") == rm.get("finish_reason") == p0["stop_reason"],
        "eos_observed_match": pm.get("eos_observed") is rm.get("eos_observed") is p0["ended_with_eos"],
        "task_id_match": pm.get("task_id") == rm.get("task_id") == task_id,
        "mode_seed_match": pm.get("mode") == rm.get("mode") == "greedy" and pm.get("seed") == rm.get("seed") == 42,
        "error_null": pm.get("error") is None and rm.get("error") is None,
        "generated_count_match": pm.get("generated_token_count") == rm.get("generated_token_count") == len(p0["generated_token_ids"]),
    }
    checks.append(_check(
        "metadata_identity_and_hashes",
        all(metadata_checks.values()),
        metadata_checks,
    ))
    # Config semantic comparison: Rust embeds float32-rounded eps; compare numeric values with tolerance.
    rust_cfg = rm.get("config") if isinstance(rm.get("config"), dict) else {}
    cfg_sem_match = False
    if cfg:
        py_cfg = cfg["config"]
        cfg_sem_match = (
            all(rust_cfg.get(k) == py_cfg.get(k) for k in ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "vocab_size", "rope_theta", "tie_word_embeddings"))
            and abs(float(rust_cfg.get("eps", 0.0)) - float(py_cfg.get("eps", 0.0))) <= 1e-6
        )
    checks.append(_check("config_semantics_match_python_rust", cfg_sem_match, {
        "python": (cfg or {}).get("config"), "rust": rust_cfg,
        "note": "Rust embeds float32-rounded eps; config digest differs (file SHA vs embedded-config canonical SHA) by representation, not semantic value.",
    }))

    all_ok = all(c["ok"] for c in checks)
    params = pm.get("params")
    micro_only = not claims_50m_shape
    real_50m_verified = bool(contract["is_real_50m_v3"])
    if all_ok and micro_only:
        status = STATUS_VERIFIED_MICRO
    elif all_ok and real_50m_verified:
        status = STATUS_VERIFIED_50M_OBSERVED
    else:
        status = STATUS_FAILED
    if micro_only:
        scope_label = "MICRO_SMOKE_ONLY_NOT_50M_PARITY"
        scope_note = "out_smoke micro fixture only: NOT a 50M V3 model, NOT 50M parity, NOT production evidence."
        parity_scope = (
            "GREEDY_OUTPUT_AND_METADATA_MICRO_SMOKE_ONLY; TH-06 tolerances not approved; "
            "50M end-to-end absent; micro parity is never 50M parity"
        )
    elif real_50m_verified:
        scope_label = "REAL_50M_V3_CPU_OBSERVATION_ONLY_NEEDS_OWNER_TH-06"
        scope_note = (
            "Real 50M V3 artifact identity/config contract passed, but TH-06 tolerances/protocol "
            "are not owner-approved; parity_claimed=false and this report is not production evidence."
        )
        parity_scope = (
            "GREEDY_OUTPUT_AND_METADATA_50M_V3_CPU_OBSERVATION_ONLY; "
            "TH-06 tolerances not approved; parity_claimed=false"
        )
    else:
        scope_label = "FAILED_REAL_50M_V3_ARTIFACT_CONTRACT"
        scope_note = "50M-shaped config but artifact identity/contract failed; not 50M parity evidence."
        parity_scope = "FAILED_50M_V3_ARTIFACT_CONTRACT; parity_claimed=false"
    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": _now(),
        "status": status,
        "all_checks_ok": all_ok,
        "checks": checks,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "device": device,
            "gpu_used": False,
            "gpu_benchmark_runs": 0,
            "torch": pre_py.get("runtime", {}).get("torch") if isinstance(pre_py.get("runtime"), dict) else None,
            "cuda_available": pre_py.get("runtime", {}).get("cuda_available") if isinstance(pre_py.get("runtime"), dict) else None,
            "rust_runtime": pre_rs.get("runtime"),
        },
        "model_scope": {
            "params": params,
            "is_50m_v3_config": claims_50m_shape,
            "real_50m_v3_artifact_contract_ok": real_50m_verified,
            "is_real_50m_v3": real_50m_verified,
            "micro_smoke_only": micro_only,
            "scope_label": scope_label,
            "production_evidence_eligible": False,
            "note": scope_note,
        },
        "th06_status": "NEEDS_OWNER_TH-06",
        "thresholds": None,
        "parity_claimed": False,
        "parity_scope": parity_scope,
        "parity_protocol_50m_ref": PROTOCOL_50M_DOC_REF,
        "real_50m_artifact_contract": contract,
        "artifacts": {
            "tokenizer": tokenizer_info,
            "suite": suite_info,
            "python_model": {
                "model_dir": str(model_py),
                "safetensors": st_info,
                "config": cfg,
                "checkpoint_pt": checkpoint_pt_info,
            },
            "rust_model": tc4_info,
            "rust_binary": binary_info,
        },
        "prompts": {
            **prompt_info,
            "parity_task_id": task_id,
            "parity_task_prompt_tokens": len(target_prompt["prompt_ids"]),
            "parity_task_prompt_ids_sha256": hashlib.sha256(
                json.dumps(target_prompt["prompt_ids"], separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "parity_task_prompt_tail_ids": target_prompt["prompt_ids"][-4:],
            "generation_marker_pos": target_prompt["generation_marker_pos"],
        },
        "generation_parity": {
            "mode": "greedy",
            "max_new_tokens": max_new_tokens,
            "seed": 42,
            "python_token_ids": p0["generated_token_ids"],
            "rust_token_ids": r0["generated_token_ids"],
            "token_ids_equal": p0["generated_token_ids"] == r0["generated_token_ids"],
            "stop_reason": p0["stop_reason"],
            "ended_with_eos": p0["ended_with_eos"],
            "completion_tokens": p0["completion_tokens"],
            "fields_compared": parity_compare,
            "sampling_determinism_per_backend": {
                "cross_backend_equality_required": False,
                "reason": "Python torch.multinomial vs Rust xorshift64* RNG differ by design.",
                "python_token_ids": [r["generated_token_ids"] for r in py_sampling],
                "rust_token_ids": [r["generated_token_ids"] for r in rs_sampling],
            },
        },
        "metadata": {
            "required_keys": list(REQUIRED_METADATA_KEYS),
            "python": pm,
            "rust": rm,
            "checks": metadata_checks,
            "config_digest_note": (
                "Python model_identity.config_sha256 is SHA-256 of config.json bytes; "
                "Rust config_sha256 is SHA-256 of the canonical embedded config; "
                "values therefore differ in representation and are both recorded, not equated."
            ),
        },
        "cpu_benchmark": {
            "status": (
                "CPU_MICRO_SMOKE_BENCHMARK_ONLY_NOT_50M_NOT_GPU"
                if micro_only else
                "CPU_50M_V3_BENCHMARK_OBSERVATION_ONLY_NOT_GPU_NOT_PRODUCTION_EVIDENCE"
            ),
            "gpu_benchmark_runs": 0,
            "gpu_used": False,
            "production_evidence_eligible": False,
            "python_initial_load_wall_ms": py_load_ms,
            "rust_initial_preflight_wall_ms": rs_load_ms,
            "greedy_generation_runs": max(1, benchmark_runs),
            "max_new_tokens": max_new_tokens,
            "python_wall_ms": _summarize_times(py_wall),
            "rust_wall_ms": _summarize_times(rs_wall),
            "python_internal_duration_ms": _summarize_times([r["metadata"].get("duration_ms", 0.0) for r in py_greedy]),
            "rust_internal_duration_ms": _summarize_times([r["metadata"].get("duration_ms", 0.0) for r in rs_greedy]),
            "note": (
                "CPU wall timings include Python in-process decode call / Rust subprocess invocation "
                "(including process startup and .tc4 load inside duration). Micro 4.49M fixture only; "
                "timings are NOT 50M throughput, NOT training step benchmarks and NOT GPU benchmarks."
            ),
        },
        "gpu_benchmark_requirements_ref": "eval_v3/reports/task04_gpu_benchmark_requirements.md",
        "limitations": [
            (
                "Micro smoke artifacts (4 489 856 params) are not 50M V3 weights; no 50M parity or performance claim."
                if micro_only else
                "CPU observation only; TH-06 tolerances/protocol and production evidence eligibility remain owner decisions."
            ),
            "TH-06 numeric tolerances and L0-L2 policy are not owner-approved; parity_claimed=false.",
            "Sampling RNG differs by design between Python and Rust; only per-backend determinism is checked.",
            "No GPU/CUDA locally; gpu_benchmark_runs=0; no training, no cloud spend, no owner decisions changed.",
        ],
    }
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    env = report["environment"]
    model = report["model_scope"]
    b = report["cpu_benchmark"]
    lines = [
        "# Task 04 — Python/Rust Comparable Verification, Metadata & CPU Micro Benchmark",
        "",
        f"- **Status:** `{report['status']}` (all_checks_ok={report['all_checks_ok']})",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Schema:** `{report['schema']}`",
        f"- **TH-06:** `{report['th06_status']}`, thresholds=`{report['thresholds']}`, parity_claimed=`{report['parity_claimed']}`",
        f"- **Model scope:** params={model['params']}, is_50m_v3_config={model['is_50m_v3_config']}, "
        f"micro_smoke_only={model['micro_smoke_only']}, real_50m_v3={model.get('is_real_50m_v3')}, scope={model.get('scope_label')}",
        "- **Never production evidence:** this report is a CPU technical verification; 50M V3 production evidence and owner-approved TH-06 tolerances are absent.",
        f"- **Real 50M parity protocol:** `{report.get('parity_protocol_50m_ref', PROTOCOL_50M_DOC_REF)}` "
        f"(real_50m_contract_ok={report.get('real_50m_artifact_contract', {}).get('is_real_50m_v3')}); "
        "micro smoke checks are NEVER 50M parity.",
        "",
        "## Checks",
        "",
        "| Check | OK |",
        "|---|---|",
    ]
    for c in report["checks"]:
        lines.append(f"| {c['name']} | **{c['ok']}** |")
    tok = report["artifacts"]["tokenizer"]
    lines += [
        "",
        "## Tokenizer and prompt contract",
        "",
        f"- Tokenizer: `{tok['path']}` SHA-256 `{tok['sha256']}`, vocab={tok['vocab_size']}, ids={tok['ids']}",
        f"- Special token ids: `{tok['special_token_ids']}`",
        f"- Suite prompts verified: {report['prompts']['suite_tasks_verified']} "
        f"(min/max/mean tokens: {report['prompts']['min_prompt_tokens']}/"
        f"{report['prompts']['max_prompt_tokens']}/{report['prompts']['mean_prompt_tokens']})",
        f"- Prompt IDs tree SHA-256: `{report['prompts']['tree_sha256_over_task_prompt_ids']}`",
        f"- Parity task `{report['prompts']['parity_task_id']}`: prompt_tokens={report['prompts']['parity_task_prompt_tokens']}, "
        f"tail_ids={report['prompts']['parity_task_prompt_tail_ids']}",
        "",
        "## Artifacts and reproducibility fingerprints",
        "",
        "| Artifact | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    art = report["artifacts"]
    for label, fp in (
        ("data/tokenizer.json", art["tokenizer"]),
        ("eval suite", art["suite"]),
        ("model.safetensors", art["python_model"]["safetensors"]),
        ("config.json", art["python_model"]["config"]),
        ("checkpoint.pt", art["python_model"].get("checkpoint_pt") or {}),
        ("model.tc4", art["rust_model"]),
        ("generate_v3 binary", art["rust_binary"]),
    ):
        if fp and fp.get("sha256"):
            lines.append(f"| `{label}` | {fp.get('bytes')} | `{fp['sha256']}` |")
    sf = art["python_model"]["safetensors"]
    cfg = art["python_model"].get("config") or {}
    lines += [
        "",
        f"- Safetensors header: {sf['tensor_count']} tensors, dtypes={sf['dtypes']}, header_metadata={sf['header_metadata']}",
        f"- Config fields: `{cfg.get('config')}`; expected params formula={cfg.get('expected_params_formula')}",
        "- Python vs Rust config digest note: Python hashes `config.json` bytes; Rust hashes canonical embedded config (eps is float32-rounded in `.tc4`); both digests recorded separately.",
        "",
        "## Generation parity and metadata",
        "",
        f"- Greedy token IDs (Python): `{report['generation_parity']['python_token_ids']}`",
        f"- Greedy token IDs (Rust): `{report['generation_parity']['rust_token_ids']}`",
        f"- Equal: **{report['generation_parity']['token_ids_equal']}**; stop_reason=`{report['generation_parity']['stop_reason']}`; "
        f"ended_with_eos={report['generation_parity']['ended_with_eos']}; completion_tokens={report['generation_parity']['completion_tokens']}",
        f"- Sampling determinism per backend: Python `{report['generation_parity']['sampling_determinism_per_backend']['python_token_ids']}`, "
        f"Rust `{report['generation_parity']['sampling_determinism_per_backend']['rust_token_ids']}` (cross-backend equality not required by design).",
        "",
        "## CPU-only micro benchmark",
        "",
        f"- Status: `{b['status']}`; gpu_used={b['gpu_used']}; gpu_benchmark_runs={b['gpu_benchmark_runs']}",
        f"- Environment: {env['platform']}; Python {env['python']}; torch `{env['torch']}`; cuda_available={env['cuda_available']}; cpu_count={env['cpu_count']}",
        f"- Python initial load wall ms: {b['python_initial_load_wall_ms']}; Rust preflight wall ms: {b['rust_initial_preflight_wall_ms']}",
        f"- Greedy {b['greedy_generation_runs']} runs × max_new_tokens={b['max_new_tokens']}:",
        f"  - Python wall ms: {b['python_wall_ms']}",
        f"  - Rust wall ms: {b['rust_wall_ms']}",
        f"  - Python internal duration_ms: {b['python_internal_duration_ms']}",
        f"  - Rust internal duration_ms: {b['rust_internal_duration_ms']}",
        "",
        f"- {b['note']}",
        f"- GPU benchmark requirements: `{report['gpu_benchmark_requirements_ref']}` (document only; no GPU benchmark run).",
        "",
        "## Limitations",
        "",
    ]
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Task 04 CPU-only parity/metadata/reproducibility verification and micro benchmark"
    )
    ap.add_argument("--model-py", default=str(PROJECT_ROOT / "out_smoke"))
    ap.add_argument("--model-rust", default=str(PROJECT_ROOT / "out_smoke" / "model.tc4"))
    ap.add_argument("--tokenizer", default=str(PROJECT_ROOT / "data" / "tokenizer.json"))
    ap.add_argument("--rust-binary", default=str(PROJECT_ROOT / "target" / "release" / "generate_v3.exe"))
    ap.add_argument("--suite", default=str(PROJECT_ROOT / "eval_v3" / "suites" / "eos_decoding_v3.jsonl"))
    ap.add_argument("--task-id", default="EOS-ALGO-EN-04")
    ap.add_argument("--max-new-tokens", type=int, default=4)
    ap.add_argument("--sampling-tokens", type=int, default=2)
    ap.add_argument("--benchmark-runs", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--require-50m", action="store_true",
        help="Strict real-50M V3 protocol guard: fail closed unless artifacts satisfy the 50M contract",
    )
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "task04_cpu_parity_reproducibility.json"))
    ap.add_argument("--out-md", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "task04_cpu_parity_reproducibility.md"))
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        report = run_verification(
            model_py=Path(args.model_py),
            model_rust=Path(args.model_rust),
            tokenizer_path=Path(args.tokenizer),
            rust_binary=Path(args.rust_binary),
            suite_path=Path(args.suite),
            task_id=args.task_id,
            max_new_tokens=args.max_new_tokens,
            sampling_tokens=args.sampling_tokens,
            benchmark_runs=args.benchmark_runs,
            device=args.device,
            require_50m=args.require_50m,
        )
    except (ProtocolError, BackendError) as exc:
        print(json.dumps({"status": STATUS_FAILED, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_bytes(_json_bytes(report))
    out_md.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    summary = {
        "status": report["status"],
        "all_checks_ok": report["all_checks_ok"],
        "params": report["model_scope"]["params"],
        "micro_smoke_only": report["model_scope"]["micro_smoke_only"],
        "out_json": str(out_json),
        "out_md": str(out_md),
        "checks_total": len(report["checks"]),
        "checks_failed": [c["name"] for c in report["checks"] if not c["ok"]],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if report["all_checks_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
