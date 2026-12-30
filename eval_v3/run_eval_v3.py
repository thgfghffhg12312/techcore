#!/usr/bin/env python3
"""Evaluation V3 CLI: run a suite, write evidence, verify evidence read-only.

Usage:
  python -m eval_v3.run_eval_v3 --suite <jsonl> --backend python|rust|fixture \\
      --model <path> --tokenizer data/tokenizer.json --out eval_post_train_50m_v3/<run_id> \\
      --mode greedy --seed 42 [--manual-scores <jsonl>] [--thresholds <json>] \\
      [--include-tool-use-mock] [--fixture-responses <jsonl>]
  python -m eval_v3.run_eval_v3 --check --out eval_post_train_50m_v3/<run_id>

The output directory must not already exist; it is assembled in a sibling temp
directory and atomically published.  ``--check`` writes nothing and verifies
every artifact SHA/bytes and input/code fingerprints.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_v3.backends import BackendError, load_fixture_responses, make_backend  # noqa: E402
from eval_v3.harness import run_suite  # noqa: E402
from eval_v3.protocol import (  # noqa: E402
    PROTOCOL_VERSION,
    ProtocolError,
    load_suite,
    sha256_file,
)
from eval_v3.rubric import build_worksheet, load_manual_scores  # noqa: E402

EVIDENCE_SCHEMA = "techcore.eval_v3.evidence/1"
RUN_CONFIG_SCHEMA = "techcore.eval_v3.run_config/1"
ARTIFACTS = ("generations.jsonl", "summary.json", "manual_worksheet.jsonl", "run_config.json")
CODE_FILES = (
    "eval_v3/__init__.py",
    "eval_v3/protocol.py",
    "eval_v3/checks.py",
    "eval_v3/backends.py",
    "eval_v3/rubric.py",
    "eval_v3/harness.py",
    "eval_v3/run_eval_v3.py",
    "v3/generation_contract.py",
    "v3/eval_contract_v2.py",
    "v3/role_contract.py",
    "eval/run_eval.py",
    "data/agent_skills/tool_use_v2/eval/evaluate_eval.py",
    "crates/techcore-engine/Cargo.toml",
    "crates/techcore-engine/src/bin/generate_v3.rs",
    "crates/techcore-engine/src/bin/generate.rs",
    "crates/techcore-engine/src/lib.rs",
)
_TH_OWNER_REF = (
    "OWNER_APPROVED(PARTIAL); TECHNICAL_VERIFICATION=NOT_VERIFIED; "
    "APPROVED_FOR_IMPLEMENTATION=false; EXECUTION_AUTHORIZED=false; "
    "BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE"
)
_EVAL_BLOCKER_REF = (
    "UNKNOWN — REQUIRES VERIFICATION (no owner decision record); "
    "BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE"
)
DECISIONS_REF = {
    "TH-02": _TH_OWNER_REF,
    "TH-04": _TH_OWNER_REF,
    "TH-05": _TH_OWNER_REF,
    "TH-07": _TH_OWNER_REF,
    "TH-10": _TH_OWNER_REF,
    "DATA-03": (
        "Q-DATA-03=OWNER_CONFIRMED(CONDITIONAL); QA_AND_SEPARATE_APPROVAL_PENDING; "
        "BLOCKER=BLOCKED_OPEN_NO_AUTO_CLOSURE"
    ),
    "EVAL-01": _EVAL_BLOCKER_REF,
    "EVAL-02": _EVAL_BLOCKER_REF,
    "EVAL-03": _EVAL_BLOCKER_REF,
    "EVAL-04": _EVAL_BLOCKER_REF,
}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fp_file(path: Path, *, what: str) -> Dict[str, Any]:
    if not path.is_file():
        raise ProtocolError("FILE_MISSING", f"{what} not found: {path}")
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _artifact_fp(path: Path, *, what: str) -> Dict[str, Any]:
    """Fingerprint a file artifact or a model directory (model.safetensors+config.json)."""
    if path.is_file():
        return _fp_file(path, what=what)
    if path.is_dir() and what == "model":
        ms = path / "model.safetensors"
        cfg = path / "config.json"
        missing = [str(p) for p in (ms, cfg) if not p.is_file()]
        if missing:
            raise BackendError("MODEL_ARTIFACT_MISSING", f"model directory missing files: {missing}")
        ms_fp, cfg_fp = _fp_file(ms, what="model.safetensors"), _fp_file(cfg, what="config.json")
        return {
            "kind": "model_directory",
            "bytes": ms_fp["bytes"] + cfg_fp["bytes"],
            "sha256": ms_fp["sha256"],
            "config_sha256": cfg_fp["sha256"],
            "files": {"model.safetensors": ms_fp, "config.json": cfg_fp},
        }
    if not path.exists():
        raise BackendError("MODEL_ARTIFACT_MISSING", f"{what} artifact not found: {path}")
    raise ProtocolError("FILE_MISSING", f"{what} is neither a file nor a model directory: {path}")


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode("utf-8")


def _jsonl_bytes(rows: Sequence[Any]) -> bytes:
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]
    return (("\n".join(lines) + "\n") if lines else "").encode("utf-8")


def _load_tokenizer(path: str):
    p = Path(path)
    if not p.is_file():
        raise ProtocolError("TOKENIZER_MISSING", f"tokenizer not found: {p}")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(p))
    except Exception as exc:
        raise ProtocolError("TOKENIZER_LOAD_FAILED", f"cannot load tokenizer {p}: {exc}") from exc
    try:
        ids = (tok.token_to_id("<|eos|>"), tok.token_to_id("<|user|>"), tok.token_to_id("<|assistant|>"))
        vocab = tok.get_vocab_size()
    except Exception as exc:
        raise ProtocolError("TOKENIZER_LOAD_FAILED", f"tokenizer metadata failed: {exc}") from exc
    if ids != (0, 6, 7) or vocab != 32768:
        raise ProtocolError(
            "TOKENIZER_CONTRACT_MISMATCH",
            f"tokenizer contract mismatch: eos/user/assistant={ids}, vocab={vocab}",
        )
    return tok


def _code_fingerprints() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for rel in CODE_FILES:
        p = PROJECT_ROOT / rel
        out[rel] = _fp_file(p, what=f"code:{rel}")
    return out


def _env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["torch"] = None
        info["cuda_available"] = False
    return info


def _clean_artifact_rel(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ProtocolError("EVIDENCE_PATH_INVALID", f"invalid artifact path: {value!r}")
    pp = PurePosixPath(value)
    if pp.is_absolute() or ".." in pp.parts:
        raise ProtocolError("EVIDENCE_PATH_INVALID", f"artifact path escapes run dir: {value!r}")
    return pp.as_posix()


def _run(args, command: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    command_list = list(command) if command is not None else [sys.executable, "-m", "eval_v3.run_eval_v3", *sys.argv[1:]]
    for name in ("suite", "backend", "model", "out"):
        if not getattr(args, name, None):
            raise ProtocolError("CLI_ARG_MISSING", f"--{name} is required")
    out = Path(args.out).resolve()
    if out.exists():
        raise ProtocolError("EVAL_OUT_EXISTS", f"output directory already exists (no overwrite): {out}")
    suite_path = Path(args.suite)
    if not suite_path.is_file():
        suite_path = (PROJECT_ROOT / args.suite).resolve()
    tasks, suite_sha = load_suite(suite_path)
    suite_fp = _fp_file(suite_path, what="suite")
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_absolute():
        tokenizer_path = (PROJECT_ROOT / tokenizer_path).resolve()
    tokenizer = _load_tokenizer(str(tokenizer_path))
    tok_fp = _fp_file(tokenizer_path, what="tokenizer")
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = (PROJECT_ROOT / model_path).resolve()
    if not model_path.exists():
        raise BackendError("MODEL_ARTIFACT_MISSING", f"model artifact not found: {model_path}")
    model_fp = _artifact_fp(model_path, what="model")

    manual_scores = None
    manual_fp = None
    if args.manual_scores:
        mp = Path(args.manual_scores)
        if not mp.is_absolute() and not mp.is_file():
            mp = (PROJECT_ROOT / args.manual_scores).resolve()
        manual_scores = load_manual_scores(mp)
        manual_fp = {"path": str(args.manual_scores), **_fp_file(mp, what="manual_scores")}

    thresholds = None
    if args.thresholds:
        tp = Path(args.thresholds)
        if not tp.is_file():
            tp = (PROJECT_ROOT / args.thresholds).resolve()
        if not tp.is_file():
            raise ProtocolError("THRESHOLDS_MISSING", f"thresholds file not found: {tp}")
        try:
            thresholds = json.loads(tp.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError("THRESHOLDS_INVALID", f"thresholds JSON invalid: {exc}") from exc

    backend = make_backend(
        args.backend, str(model_path), tokenizer,
        tokenizer_path=str(tokenizer_path),
        fixture_responses_path=args.fixture_responses,
        max_seq_len=int(args.max_seq_len) if args.max_seq_len else 2048,
        max_new_tokens_cap=int(args.backend_cap) if args.backend_cap else 2048,
        rust_binary=args.rust_binary,
        device=args.device,
    )
    # Fail-closed preflight BEFORE running anything or creating the out directory:
    # missing artifacts/tokenizer/binary produce clear error codes.
    preflight = backend.preflight() if hasattr(backend, "preflight") else None
    result = run_suite(
        tasks, backend, tokenizer,
        mode=args.mode, seed=args.seed,
        manual_scores=manual_scores,
        thresholds=thresholds,
        include_tool_use_mock=bool(args.include_tool_use_mock),
    )
    records = result["records"]
    summary = result["summary"]

    worksheet = build_worksheet(tasks, records)
    generations_bytes = _jsonl_bytes(records)
    summary_bytes = _json_bytes(summary)
    worksheet_bytes = _jsonl_bytes(worksheet)
    timestamp_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    test_only = bool((preflight or {}).get("test_only", args.backend == "fixture"))
    production_eligible = bool((preflight or {}).get("production_evidence_eligible", args.backend != "fixture"))
    run_config = {
        "schema": RUN_CONFIG_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "status": "CANDIDATE_DIAGNOSTIC",
        "timestamp_utc": timestamp_utc,
        "generation_contract": "techcore.generation.v1",
        "suite": {"path": str(args.suite), **suite_fp},
        "model": {"path": str(args.model), **model_fp},
        "tokenizer": {"path": str(args.tokenizer), **tok_fp},
        "backend": args.backend,
        "backend_preflight": preflight,
        "test_only": test_only,
        "production_evidence_eligible": production_eligible,
        "fixture_isolation": {
            "test_only": args.backend == "fixture",
            "never_production_evidence": args.backend == "fixture",
            "note": "fixture runs are CLI/test smoke only and can never satisfy readiness PASS",
        },
        "mode": args.mode,
        "seed": args.seed,
        "include_tool_use_mock": bool(args.include_tool_use_mock),
        "manual_scores": manual_fp,
        "thresholds": {
            "input": thresholds,
            "status": summary.get("thresholds_status"),
        },
        "environment": _env_info(),
        "command": command_list,
        "decisions_ref": DECISIONS_REF,
    }
    run_config_bytes = _json_bytes(run_config)
    payload = {
        "generations.jsonl": generations_bytes,
        "summary.json": summary_bytes,
        "manual_worksheet.jsonl": worksheet_bytes,
        "run_config.json": run_config_bytes,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".tmp-", dir=str(out.parent)))
    try:
        for name, data in payload.items():
            (tmp / name).write_bytes(data)
        artifacts = {}
        for name in ARTIFACTS:
            b = payload[name]
            artifacts[name] = {"path": name, "bytes": len(b), "sha256": _sha_bytes(b)}
        evidence = {
            "schema": EVIDENCE_SCHEMA,
            "protocol_version": PROTOCOL_VERSION,
            "artifacts": artifacts,
            "inputs": {
                "suite": {"path": str(args.suite), **suite_fp},
                "model": {"path": str(args.model), **model_fp},
                "tokenizer": {"path": str(args.tokenizer), **tok_fp},
                "manual_scores": manual_fp,
            },
            "code": _code_fingerprints(),
            "environment": _env_info(),
            "command": command_list,
            "backend": args.backend,
            "backend_preflight": preflight,
            "test_only": test_only,
            "production_evidence_eligible": production_eligible,
            "timestamp_utc": timestamp_utc,
            "generation_contract": "techcore.generation.v1",
            "mode": args.mode,
            "seed": args.seed,
            "include_tool_use_mock": bool(args.include_tool_use_mock),
            "thresholds_status": summary.get("thresholds_status"),
            "decisions_ref": DECISIONS_REF,
        }
        ev_bytes = _json_bytes(evidence)
        (tmp / "evidence_manifest.json").write_bytes(ev_bytes)
        if out.exists():
            raise ProtocolError("EVAL_OUT_EXISTS", f"output directory already exists (no overwrite): {out}")
        os.replace(tmp, out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {
        "status": "EVAL_RUN_OK",
        "out": str(out),
        "records": len(records),
        "skipped": len(result.get("skipped", [])),
        "summary_sha256": artifacts["summary.json"]["sha256"],
        "evidence_manifest_sha256": _sha_bytes(ev_bytes),
        "files": sorted([*ARTIFACTS, "evidence_manifest.json"]),
    }


def _check(args) -> Dict[str, Any]:
    if not args.out:
        raise ProtocolError("CLI_ARG_MISSING", "--out is required for --check")
    out = Path(args.out)
    if not out.is_dir():
        raise ProtocolError("EVAL_OUT_MISSING", f"run output directory not found: {out}")
    ev_path = out / "evidence_manifest.json"
    if not ev_path.is_file():
        raise ProtocolError("EVIDENCE_MISSING", f"evidence_manifest.json not found: {ev_path}")
    try:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("EVIDENCE_INVALID", f"invalid evidence manifest: {exc}") from exc
    if not isinstance(ev, dict) or ev.get("schema") != EVIDENCE_SCHEMA:
        raise ProtocolError("EVIDENCE_SCHEMA_MISMATCH", "evidence manifest schema mismatch")
    artifacts = ev.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ProtocolError("EVIDENCE_INVALID", "evidence artifacts must be an object")
    for required in ARTIFACTS:
        if required not in artifacts:
            raise ProtocolError("EVIDENCE_ARTIFACT_MISSING", f"required artifact missing from evidence: {required}")
    verified: Dict[str, Any] = {}
    for name, ent in artifacts.items():
        if not isinstance(ent, dict):
            raise ProtocolError("EVIDENCE_INVALID", f"artifact entry {name!r} must be object")
        rel = _clean_artifact_rel(ent.get("path", name))
        if rel != name:
            raise ProtocolError("EVIDENCE_PATH_INVALID", f"artifact path mismatch for {name!r}: {rel!r}")
        p = out / Path(*PurePosixPath(rel).parts)
        if not p.is_file():
            raise ProtocolError("EVIDENCE_ARTIFACT_MISSING", f"artifact missing: {rel}")
        b = p.stat().st_size
        s = sha256_file(p)
        if b != ent.get("bytes") or s != ent.get("sha256"):
            raise ProtocolError("EVIDENCE_SHA_MISMATCH", f"artifact bytes/sha mismatch: {rel}")
        verified[rel] = {"bytes": b, "sha256": s}
    # Verify code fingerprints against current project (code drift detection).
    code = ev.get("code")
    if not isinstance(code, dict):
        raise ProtocolError("EVIDENCE_INVALID", "evidence code map missing")
    for rel, ent in code.items():
        p = PROJECT_ROOT / rel
        if not p.is_file():
            raise ProtocolError("EVIDENCE_CODE_MISMATCH", f"code file missing: {rel}")
        if p.stat().st_size != ent.get("bytes") or sha256_file(p) != ent.get("sha256"):
            raise ProtocolError("EVIDENCE_CODE_MISMATCH", f"code fingerprint mismatch: {rel}")
    inputs = ev.get("inputs") if isinstance(ev.get("inputs"), dict) else {}
    for flag_name, key in (("suite", "suite"), ("model", "model"), ("tokenizer", "tokenizer")):
        arg_val = getattr(args, flag_name, None)
        if arg_val:
            p = Path(arg_val)
            if not p.is_absolute() and not p.is_file():
                p = (PROJECT_ROOT / arg_val).resolve()
            ent = inputs.get(key)
            if not isinstance(ent, dict):
                raise ProtocolError("EVIDENCE_INPUT_MISMATCH", f"evidence missing input {key}")
            if p.is_dir() and key == "model":
                files = ent.get("files")
                if not isinstance(files, dict):
                    raise ProtocolError("EVIDENCE_INPUT_MISMATCH", "evidence model is not a directory fingerprint")
                for fname in ("model.safetensors", "config.json"):
                    fent = files.get(fname)
                    fp = p / fname
                    if not isinstance(fent, dict) or not fp.is_file():
                        raise ProtocolError("EVIDENCE_INPUT_MISSING", f"model directory file missing: {fp}")
                    if fp.stat().st_size != fent.get("bytes") or sha256_file(fp) != fent.get("sha256"):
                        raise ProtocolError("EVIDENCE_INPUT_MISMATCH", f"model file differs from evidence: {fname}")
                continue
            if not p.is_file():
                raise ProtocolError("EVIDENCE_INPUT_MISSING", f"--{flag_name} not found: {p}")
            if p.stat().st_size != ent.get("bytes") or sha256_file(p) != ent.get("sha256"):
                raise ProtocolError("EVIDENCE_INPUT_MISMATCH", f"input {key} differs from evidence")
    return {
        "status": "EVAL_CHECK_OK",
        "out": str(out),
        "artifacts_verified": verified,
        "code_files_verified": len(code),
        "evidence_manifest_sha256": sha256_file(ev_path),
        "test_only": bool(ev.get("test_only", ev.get("backend") == "fixture")),
        "production_evidence_eligible": bool(
            ev.get("production_evidence_eligible", ev.get("backend") != "fixture")
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval_v3.run_eval_v3")
    ap.add_argument("--suite")
    ap.add_argument("--backend", choices=["python", "rust", "fixture"])
    ap.add_argument("--model")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--out")
    ap.add_argument("--mode", default="greedy", choices=["greedy", "sampling"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manual-scores", default=None)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--include-tool-use-mock", action="store_true")
    ap.add_argument("--fixture-responses", default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--backend-cap", type=int, default=None)
    ap.add_argument("--rust-binary", default=None, help="path to generate_v3 binary (default: target/release)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="device for the Python backend (default: cpu)")
    ap.add_argument("--check", action="store_true", help="verify existing run evidence; write nothing")
    args = ap.parse_args(argv)
    cmd = [sys.executable, "-m", "eval_v3.run_eval_v3", *list(argv if argv is not None else sys.argv[1:])]
    try:
        res = _check(args) if args.check else _run(args, cmd)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (ProtocolError, BackendError) as exc:
        code = getattr(exc, "code", "EVAL_ERROR")
        msg = getattr(exc, "message", str(exc))
        print(json.dumps({"status": "ERROR", "code": code, "message": msg}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    except OSError as exc:
        print(json.dumps({"status": "ERROR", "code": "IO_ERROR", "message": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
