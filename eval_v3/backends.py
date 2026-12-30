#!/usr/bin/env python3
"""Evaluation V3 backend interfaces (Task 03: real Python/Rust adapters).

* ``PythonGenerationBackend`` (alias ``PythonBackend``) loads the existing
  ``trainer/train.py::TechCoreLM`` + ``model.safetensors`` + ``config.json``
  and performs decoding through the model's own ``forward`` interface.  No
  second inference engine is implemented here.
* ``RustGenerationBackend`` (alias ``RustBackend``) invokes the new
  ``crates/techcore-engine/src/bin/generate_v3.rs`` binary which reuses the
  existing ``TechCoreModel``/``TechCoreTokenizer`` (``.tc4``) and emits the
  canonical ``techcore.generation.v1`` JSON record.  Legacy
  ``generate --chat`` is deliberately never used for V3 evaluation.
* ``FixtureBackend`` stays test-only: it never invokes networks/tools/models
  and its evidence is marked ``test_only`` / not production eligible.

Both real backends are fail-closed: missing artifacts raise
``BackendError("MODEL_ARTIFACT_MISSING", ...)`` and never create a fake
checkpoint.  No backend performs network calls or tool execution.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, runtime_checkable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATION_SCHEMA = "techcore.generation.v1"
REQUIRED_SPECIAL_IDS = (0, 6, 7)
VOCAB_SIZE = 32768

# Setup/configuration errors must abort the whole run (never become per-task
# error records that could silently produce a green exit code).
SETUP_ERROR_CODES = frozenset({
    "BACKEND_NOT_IMPLEMENTED",
    "BACKEND_UNKNOWN",
    "MODEL_ARTIFACT_MISSING",
    "MODEL_FORMAT_UNSUPPORTED",
    "TOKENIZER_MISSING",
    "TOKENIZER_LOAD_FAILED",
    "TOKENIZER_CONTRACT_MISMATCH",
    "TRAINER_IMPORT_FAILED",
    "RUNTIME_MISSING",
    "DEVICE_UNAVAILABLE",
    "RUST_BINARY_MISSING",
    "RUST_PREFLIGHT_FAILED",
    "FIXTURE_RESPONSES_REQUIRED",
    "FIXTURE_RESPONSES_MISSING",
})


class BackendError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class BackendNotImplementedError(BackendError):
    pass


@runtime_checkable
class EvalBackend(Protocol):
    name: str

    def generate(self, task: Dict[str, Any], prompt_ids: list, *,
                 max_new_tokens: int, mode: str, seed: int) -> Dict[str, Any]:
        ...


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _file_fp(path: Path) -> Dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _validate_tokenizer_contract(tok: Any, source: str) -> Dict[str, Any]:
    try:
        ids = (tok.token_to_id("<|eos|>"), tok.token_to_id("<|user|>"),
               tok.token_to_id("<|assistant|>"))
        vocab = tok.get_vocab_size()
    except Exception as exc:
        raise BackendError("TOKENIZER_LOAD_FAILED",
                           f"tokenizer metadata failed for {source}: {exc}") from exc
    if ids != REQUIRED_SPECIAL_IDS or vocab != VOCAB_SIZE:
        raise BackendError(
            "TOKENIZER_CONTRACT_MISMATCH",
            f"tokenizer contract mismatch for {source}: eos/user/assistant={ids}, vocab={vocab}",
        )
    return {"eos_id": 0, "user_id": 6, "assistant_id": 7, "vocab_size": VOCAB_SIZE}


def _load_tokenizer_from_path(path: Path) -> Any:
    if not path.is_file():
        raise BackendError("TOKENIZER_MISSING", f"tokenizer not found: {path}")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
    except Exception as exc:
        raise BackendError("TOKENIZER_LOAD_FAILED", f"cannot load tokenizer {path}: {exc}") from exc
    _validate_tokenizer_contract(tok, str(path))
    return tok


def _resolve_python_artifacts(model_path: Any) -> Dict[str, Path]:
    p = Path(str(model_path))
    if p.is_dir():
        model_file = p / "model.safetensors"
        config_file = p / "config.json"
    elif p.is_file():
        if p.suffix.lower() != ".safetensors":
            raise BackendError(
                "MODEL_FORMAT_UNSUPPORTED",
                f"PythonGenerationBackend expects a directory with model.safetensors+config.json "
                f"or a .safetensors file; got {p} (use --backend rust for .tc4)",
            )
        model_file = p
        config_file = p.parent / "config.json"
    else:
        raise BackendError(
            "MODEL_ARTIFACT_MISSING",
            f"model artifact not found: {p} (expected training output directory with "
            "model.safetensors + config.json, or an existing .safetensors file)",
        )
    missing = [str(x) for x in (model_file, config_file) if not x.is_file()]
    if missing:
        raise BackendError("MODEL_ARTIFACT_MISSING",
                           f"missing model artifact files: {missing}")
    return {"model_file": model_file, "config_file": config_file}


def _load_trainer_module() -> Any:
    path = PROJECT_ROOT / "trainer" / "train.py"
    if not path.is_file():
        raise BackendError("TRAINER_IMPORT_FAILED", f"trainer module not found: {path}")
    try:
        spec = importlib.util.spec_from_file_location("techcore_v3_trainer_runtime", str(path))
        if spec is None or spec.loader is None:
            raise ImportError("cannot create module spec")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:
        raise BackendError("TRAINER_IMPORT_FAILED",
                           f"cannot import trainer/train.py: {type(exc).__name__}: {exc}") from exc


class PythonGenerationBackend:
    """Real Python backend using the existing ``TechCoreLM`` forward path."""

    name = "python"

    def __init__(self, model_path: Any, *, tokenizer_path: Any = None,
                 tokenizer: Any = None, max_seq_len: int = 2048,
                 max_new_tokens_cap: int = 2048, device: str = "cpu",
                 **kwargs: Any):
        self.model_path = str(model_path)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.max_new_tokens_cap = int(max_new_tokens_cap)
        self.device_requested = str(device or "cpu")
        self.options = dict(kwargs)
        self._loaded = False
        self._model: Any = None
        self._torch: Any = None
        self._device: Any = None
        self._config: Optional[Dict[str, Any]] = None
        self._params = 0
        self._fingerprints: Dict[str, Any] = {}
        self._runtime: Dict[str, Any] = {}
        self._artifacts: Optional[Dict[str, Path]] = None

    # -- loading ---------------------------------------------------------
    def _ensure_tokenizer(self) -> Any:
        if self.tokenizer is not None:
            _validate_tokenizer_contract(self.tokenizer, "provided tokenizer")
            return self.tokenizer
        if not self.tokenizer_path:
            raise BackendError("TOKENIZER_MISSING",
                               "tokenizer is required (pass tokenizer_path or tokenizer)")
        self.tokenizer = _load_tokenizer_from_path(Path(self.tokenizer_path))
        return self.tokenizer

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        artifacts = _resolve_python_artifacts(self.model_path)
        self._artifacts = artifacts
        tok = self._ensure_tokenizer()
        try:
            import torch
        except Exception as exc:
            raise BackendError("RUNTIME_MISSING",
                               f"PyTorch is required for the Python backend: {exc}") from exc
        trainer = _load_trainer_module()
        try:
            cfg = json.loads(artifacts["config_file"].read_text(encoding="utf-8"))
        except Exception as exc:
            raise BackendError("MODEL_ARTIFACT_MISSING",
                               f"cannot read config.json: {exc}") from exc
        if not isinstance(cfg, dict):
            raise BackendError("MODEL_ARTIFACT_MISSING", "config.json must be an object")
        required = ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len")
        missing = [k for k in required if k not in cfg]
        if missing:
            raise BackendError("MODEL_ARTIFACT_MISSING",
                               f"config.json missing required fields: {missing}")
        if int(cfg.get("vocab_size", VOCAB_SIZE)) != VOCAB_SIZE:
            raise BackendError("MODEL_ARTIFACT_MISSING",
                               f"config.json vocab_size must be {VOCAB_SIZE}, got {cfg.get('vocab_size')!r}")
        if "rope_theta" in cfg and float(cfg["rope_theta"]) != 100000.0:
            raise BackendError("MODEL_ARTIFACT_MISSING", "config.json rope_theta must be 100000.0")
        if "eps" in cfg and float(cfg["eps"]) != 1e-5:
            raise BackendError("MODEL_ARTIFACT_MISSING", "config.json eps must be 1e-5")

        if self.device_requested == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device_requested
        if device == "cuda" and not torch.cuda.is_available():
            raise BackendError("DEVICE_UNAVAILABLE",
                               "cuda requested but torch.cuda.is_available() is False")
        if device not in ("cpu", "cuda"):
            raise BackendError("DEVICE_UNAVAILABLE", f"unsupported device: {device!r}")

        try:
            from safetensors.torch import load_file
            sd = load_file(str(artifacts["model_file"]), device="cpu")
            model = trainer.TechCoreLM(cfg)
            model_sd = model.state_dict()
            tied_key = "lm_head.weight"
            if tied_key in sd and tied_key not in model_sd:
                pass
            elif tied_key not in sd and "embed_tokens.weight" in sd:
                sd[tied_key] = sd["embed_tokens.weight"]
            elif tied_key in sd and "embed_tokens.weight" in sd and not torch.equal(
                    sd[tied_key], sd["embed_tokens.weight"]):
                raise RuntimeError("lm_head.weight differs from embed_tokens.weight")
            missing_t = [k for k in model_sd if k not in sd]
            unexpected = [k for k in sd if k not in model_sd]
            if missing_t:
                raise RuntimeError(f"missing tensors: {missing_t[:8]}")
            if unexpected:
                raise RuntimeError(f"unexpected tensors: {unexpected[:8]}")
            for k in model_sd:
                if tuple(sd[k].shape) != tuple(model_sd[k].shape):
                    raise RuntimeError(
                        f"shape mismatch for {k}: file {tuple(sd[k].shape)} vs model {tuple(model_sd[k].shape)}"
                    )
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError("MODEL_ARTIFACT_MISSING",
                               f"cannot load checkpoint {artifacts['model_file']}: {type(exc).__name__}: {exc}") from exc

        self._torch = torch
        self._model = model
        self._device = device
        self._config = cfg
        self._params = int(sum(p.numel() for p in model.parameters()))
        try:
            self.max_seq_len = int(cfg["max_seq_len"])
        except Exception:
            pass
        fp = {
            "checkpoint_sha256": _sha256_file(artifacts["model_file"]),
            "checkpoint_bytes": artifacts["model_file"].stat().st_size,
            "config_sha256": _sha256_file(artifacts["config_file"]),
            "config_bytes": artifacts["config_file"].stat().st_size,
            "tokenizer_sha256": (_sha256_file(Path(self.tokenizer_path))
                                  if self.tokenizer_path and Path(self.tokenizer_path).is_file()
                                  else None),
            "tokenizer_contract": _validate_tokenizer_contract(tok, "backend tokenizer"),
        }
        self._fingerprints = fp
        self._runtime = {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "device": device,
            "model_class": "trainer.train.TechCoreLM",
            "adapter": "eval_v3.backends.PythonGenerationBackend",
        }
        self._loaded = True

    def preflight(self) -> Dict[str, Any]:
        self._ensure_loaded()
        assert self._artifacts is not None and self._config is not None
        return {
            "backend": self.name,
            "status": "BACKEND_PREFLIGHT_OK",
            "test_only": False,
            "production_evidence_eligible": True,
            "generation_contract": GENERATION_SCHEMA,
            "model_identity": {
                "backend": self.name,
                "model_path": str(self._artifacts["model_file"]),
                "config_path": str(self._artifacts["config_file"]),
                "checkpoint_sha256": self._fingerprints["checkpoint_sha256"],
                "config_sha256": self._fingerprints["config_sha256"],
                "tokenizer_sha256": self._fingerprints["tokenizer_sha256"],
                "params": self._params,
            },
            "params": self._params,
            "config": self._config,
            "max_seq_len": self.max_seq_len,
            "runtime": self._runtime,
        }

    def generate(self, task: Dict[str, Any], prompt_ids: list, *,
                 max_new_tokens: int, mode: str, seed: int) -> Dict[str, Any]:
        self._ensure_loaded()
        torch = self._torch
        model = self._model
        if mode not in ("greedy", "sampling"):
            raise BackendError("MODE_INVALID", f"unsupported mode: {mode!r}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise BackendError("LIMIT_ARG_INVALID", f"max_new_tokens must be positive int, got {max_new_tokens!r}")
        if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
            raise BackendError("PROMPT_INVALID", "prompt_ids must be a non-empty list")
        ids = []
        for x in prompt_ids:
            if isinstance(x, bool) or not isinstance(x, int) or x < 0 or x >= VOCAB_SIZE:
                raise BackendError("PROMPT_INVALID", f"invalid prompt token id: {x!r}")
            ids.append(int(x))
        model_max = int(self.max_seq_len)
        prompt_len = len(ids)
        if prompt_len >= model_max:
            raise BackendError("PROMPT_EXCEEDS_CONTEXT",
                               f"prompt_tokens={prompt_len} leaves no generation room (max_seq_len={model_max})")
        allowed = min(int(max_new_tokens), model_max - prompt_len)
        if allowed < 1:
            raise BackendError("PROMPT_EXCEEDS_CONTEXT", "no generation room")
        limited_by_seq_len = allowed < int(max_new_tokens)
        eos_id = 0
        device = self._device
        generated = []
        stop_reason = None
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                gen = None
                if mode == "sampling":
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(int(seed))
                for step in range(allowed):
                    logits = model(input_ids)[:, -1, :].float()
                    if not bool(torch.isfinite(logits).all().item()):
                        raise RuntimeError(f"non-finite logits at decode step {step}")
                    if mode == "sampling":
                        probs = torch.softmax(logits[0].to("cpu"), dim=-1)
                        nxt = int(torch.multinomial(probs, 1, generator=gen).item())
                    else:
                        nxt = int(torch.argmax(logits[0], dim=-1).item())
                    generated.append(nxt)
                    if nxt == eos_id:
                        stop_reason = "eos"
                        break
                    if step == allowed - 1:
                        stop_reason = "max_seq_len" if limited_by_seq_len else "max_new_tokens"
                        break
                    input_ids = torch.cat(
                        [input_ids, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError("PYTHON_BACKEND_ERROR",
                               f"inference failed: {type(exc).__name__}: {exc}") from exc
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        assert stop_reason is not None
        completion_ids = [t for t in generated if t != eos_id]
        ended = stop_reason == "eos"
        try:
            text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        except Exception as exc:
            raise BackendError("DECODE_FAILED", f"tokenizer decode failed: {exc}") from exc
        return {
            "schema": GENERATION_SCHEMA,
            "generated_token_ids": generated,
            "stop_reason": stop_reason,
            "ended_with_eos": ended,
            "completion_tokens": len(completion_ids),
            "decoding_steps": len(generated),
            "text": text,
            "metadata": {
                "backend": self.name,
                "schema": GENERATION_SCHEMA,
                "mode": mode,
                "seed": int(seed),
                "model_identity": {
                    "backend": self.name,
                    "model_path": str(self._artifacts["model_file"]),
                    "config_path": str(self._artifacts["config_file"]),
                    "checkpoint_sha256": self._fingerprints["checkpoint_sha256"],
                    "config_sha256": self._fingerprints["config_sha256"],
                    "tokenizer_sha256": self._fingerprints["tokenizer_sha256"],
                    "params": self._params,
                    "model_class": "trainer.train.TechCoreLM",
                    "device": str(device),
                },
                "params": self._params,
                "prompt_tokens": prompt_len,
                "generated_token_count": len(generated),
                "completion_tokens": len(completion_ids),
                "finish_reason": stop_reason,
                "eos_observed": ended,
                "duration_ms": duration_ms,
                "error": None,
                "runtime": self._runtime,
                "checkpoint_sha256": self._fingerprints["checkpoint_sha256"],
                "config_sha256": self._fingerprints["config_sha256"],
                "tokenizer_sha256": self._fingerprints["tokenizer_sha256"],
                "task_id": task.get("id") if isinstance(task, dict) else None,
            },
        }


# Backward-compatible name used by existing Evaluation V3 tests/CLI.
PythonBackend = PythonGenerationBackend


def _resolve_rust_binary(binary: Optional[Any]) -> Path:
    # Explicitly supplied binary path is authoritative: a missing/typo path
    # fails closed instead of silently falling back to another executable.
    if binary:
        c = Path(str(binary))
        if c.is_file():
            return c
        raise BackendError(
            "RUST_BINARY_MISSING",
            f"explicitly supplied Rust eval binary not found: {c}",
        )
    candidates = []
    env_bin = os.environ.get("TECHCORE_GENERATE_V3_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    exe = "generate_v3.exe" if os.name == "nt" else "generate_v3"
    candidates.append(PROJECT_ROOT / "target" / "release" / exe)
    candidates.append(PROJECT_ROOT / "target" / "debug" / exe)
    for c in candidates:
        if c.is_file():
            return c
    raise BackendError(
        "RUST_BINARY_MISSING",
        "Rust eval binary generate_v3 not found; build it with "
        "`cargo build --release --bin generate_v3` (or set TECHCORE_GENERATE_V3_BIN / --rust-binary)",
    )


def _resolve_rust_artifacts(model_path: Any, tokenizer_path: Any,
                            binary: Optional[Any]) -> Dict[str, Path]:
    p = Path(str(model_path))
    if not p.is_file():
        if p.exists():
            raise BackendError("MODEL_FORMAT_UNSUPPORTED",
                               f"RustGenerationBackend expects a .tc4 file, got {p}")
        raise BackendError("MODEL_ARTIFACT_MISSING",
                           f"Rust model artifact not found: {p} (expected .tc4 converted from model.safetensors)")
    if p.suffix.lower() != ".tc4":
        raise BackendError("MODEL_FORMAT_UNSUPPORTED",
                           f"RustGenerationBackend expects a .tc4 model, got {p}")
    if not tokenizer_path:
        raise BackendError("TOKENIZER_MISSING", "RustGenerationBackend requires tokenizer_path")
    tp = Path(str(tokenizer_path))
    if not tp.is_file():
        raise BackendError("TOKENIZER_MISSING", f"tokenizer not found: {tp}")
    return {"model_file": p, "tokenizer": tp, "binary": _resolve_rust_binary(binary)}


class RustGenerationBackend:
    """Real Rust backend invoking the new ``generate_v3`` binary (.tc4)."""

    name = "rust"

    def __init__(self, model_path: Any, *, tokenizer_path: Any = None,
                 binary: Optional[str] = None, tokenizer: Any = None,
                 max_seq_len: int = 2048, max_new_tokens_cap: int = 2048,
                 timeout_s: float = 600.0, **kwargs: Any):
        self.model_path = str(model_path)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self.binary = binary
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.max_new_tokens_cap = int(max_new_tokens_cap)
        self.timeout_s = float(timeout_s)
        self.options = dict(kwargs)
        self._preflight: Optional[Dict[str, Any]] = None
        self._fingerprints: Dict[str, Any] = {}

    def preflight(self) -> Dict[str, Any]:
        if self._preflight is not None:
            return copy.deepcopy(self._preflight)
        artifacts = _resolve_rust_artifacts(self.model_path, self.tokenizer_path, self.binary)
        tok = self.tokenizer or _load_tokenizer_from_path(artifacts["tokenizer"])
        _validate_tokenizer_contract(tok, str(artifacts["tokenizer"]))
        try:
            proc = subprocess.run(
                [str(artifacts["binary"]), "--self-check"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30,
            )
        except Exception as exc:
            raise BackendError("RUST_PREFLIGHT_FAILED", f"cannot execute {artifacts['binary']}: {exc}") from exc
        if proc.returncode != 0:
            raise BackendError("RUST_PREFLIGHT_FAILED",
                               f"generate_v3 --self-check failed rc={proc.returncode}: {proc.stderr.strip()[:500]}")
        try:
            info = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as exc:
            raise BackendError("RUST_PREFLIGHT_FAILED", f"invalid --self-check JSON: {exc}") from exc
        if not isinstance(info, dict) or info.get("schema") != "techcore.generate_v3.selfcheck.v1":
            raise BackendError("RUST_PREFLIGHT_FAILED", "unexpected --self-check schema")
        self._fingerprints = {
            "model_sha256": _sha256_file(artifacts["model_file"]),
            "model_bytes": artifacts["model_file"].stat().st_size,
            "tokenizer_sha256": _sha256_file(artifacts["tokenizer"]),
            "binary_sha256": _sha256_file(artifacts["binary"]),
            "binary_bytes": artifacts["binary"].stat().st_size,
            "binary_path": str(artifacts["binary"]),
            "tokenizer_contract": _validate_tokenizer_contract(tok, str(artifacts["tokenizer"])),
        }
        self._preflight = {
            "backend": self.name,
            "status": "BACKEND_PREFLIGHT_OK",
            "test_only": False,
            "production_evidence_eligible": True,
            "generation_contract": GENERATION_SCHEMA,
            "model_identity": {
                "backend": self.name,
                "model_path": str(artifacts["model_file"]),
                "model_sha256": self._fingerprints["model_sha256"],
                "tokenizer_path": str(artifacts["tokenizer"]),
                "tokenizer_sha256": self._fingerprints["tokenizer_sha256"],
                "binary": str(artifacts["binary"]),
                "binary_sha256": self._fingerprints["binary_sha256"],
            },
            "runtime": info,
            "max_seq_len_config_hint": self.max_seq_len,
        }
        return copy.deepcopy(self._preflight)

    def generate(self, task: Dict[str, Any], prompt_ids: list, *,
                 max_new_tokens: int, mode: str, seed: int) -> Dict[str, Any]:
        pre = self.preflight()
        artifacts = _resolve_rust_artifacts(self.model_path, self.tokenizer_path, self.binary)
        if mode not in ("greedy", "sampling"):
            raise BackendError("MODE_INVALID", f"unsupported mode: {mode!r}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise BackendError("LIMIT_ARG_INVALID", f"max_new_tokens must be positive int, got {max_new_tokens!r}")
        if not isinstance(prompt_ids, (list, tuple)) or not prompt_ids:
            raise BackendError("PROMPT_INVALID", "prompt_ids must be a non-empty list")
        request = {
            "schema": "techcore.generate_v3.request.v1",
            "prompt_ids": [int(x) for x in prompt_ids],
            "max_new_tokens": int(max_new_tokens),
            "mode": mode,
            "seed": int(seed),
            "task_id": task.get("id") if isinstance(task, dict) else None,
        }
        fd, req_path = tempfile.mkstemp(prefix="techcore_gen_v3_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(request, f, ensure_ascii=False)
            try:
                proc = subprocess.run(
                    [str(artifacts["binary"]), "--model", str(artifacts["model_file"]),
                     "--tokenizer", str(artifacts["tokenizer"]), "--request", req_path],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendError("RUST_BACKEND_TIMEOUT",
                                   f"generate_v3 timed out after {self.timeout_s}s") from exc
            except Exception as exc:
                raise BackendError("RUST_BACKEND_ERROR", f"cannot execute generate_v3: {exc}") from exc
        finally:
            try:
                os.unlink(req_path)
            except OSError:
                pass
        if proc.returncode != 0:
            code, msg = "RUST_BACKEND_ERROR", proc.stderr.strip()[:1000]
            try:
                err = json.loads(proc.stderr.strip().splitlines()[-1])
                if isinstance(err, dict) and isinstance(err.get("code"), str):
                    code = err["code"]
                    msg = str(err.get("message", msg))
            except Exception:
                pass
            if code in ("MODEL_ARTIFACT_MISSING", "TOKENIZER_MISSING"):
                raise BackendError(code, msg)
            raise BackendError(code, "generate_v3 failed: " + msg)
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise BackendError("RUST_BACKEND_ERROR", "generate_v3 produced empty stdout")
        try:
            raw = json.loads(lines[-1])
        except Exception as exc:
            raise BackendError("RUST_BACKEND_ERROR", f"generate_v3 returned invalid JSON: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("schema") != GENERATION_SCHEMA:
            raise BackendError("RUST_BACKEND_ERROR",
                               "generate_v3 output is not a techcore.generation.v1 record")
        md = raw.get("metadata")
        if not isinstance(md, dict):
            md = {}
        md = dict(md)
        cfg = md.get("config") if isinstance(md.get("config"), dict) else {}
        params = None
        config_sha = None
        if cfg:
            try:
                vocab = int(cfg["vocab_size"])
                d = int(cfg["d_model"])
                n_layers = int(cfg["n_layers"])
                n_heads = int(cfg["n_heads"])
                n_kv_heads = int(cfg["n_kv_heads"])
                d_ff = int(cfg["d_ff"])
                head_dim = d // n_heads
                kv_dim = n_kv_heads * head_dim
                per_layer = (
                    d * d + 2 * d * kv_dim + d * d + 3 * d * d_ff + 2 * d
                )
                params = int(vocab * d + n_layers * per_layer + d)
                config_sha = hashlib.sha256(
                    json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                params = None
                config_sha = None
        identity = dict(pre["model_identity"])
        identity.update({
            "config_sha256": config_sha,
            "config_source": "embedded_in_tc4" if config_sha else None,
            "params": params,
        })
        md.update({
            "backend": self.name,
            "model_identity": identity,
            "params": params,
            "config_sha256": config_sha,
            "checkpoint_data_sha256": pre["model_identity"]["model_sha256"],
            "model_sha256": pre["model_identity"]["model_sha256"],
            "tokenizer_sha256": pre["model_identity"]["tokenizer_sha256"],
            "binary_sha256": pre["model_identity"]["binary_sha256"],
            "runtime": pre["runtime"],
            "task_id": task.get("id") if isinstance(task, dict) else None,
            "error": md.get("error"),
        })
        raw = dict(raw)
        raw["metadata"] = md
        return raw


RustBackend = RustGenerationBackend


def _record_from_text(text: str, tokenizer: Any) -> Dict[str, Any]:
    if tokenizer is None:
        raise BackendError("FIXTURE_TOKENIZER_REQUIRED", "string fixture response requires a tokenizer")
    ids = list(tokenizer.encode(text, add_special_tokens=False).ids)
    ids.append(0)  # explicit EOS emitted at end
    return {
        "generated_token_ids": ids,
        "stop_reason": "eos",
        "ended_with_eos": True,
        "completion_tokens": len(ids) - 1,
        "decoding_steps": len(ids),
        "text": text,
    }


def load_fixture_responses(path: Any, *, tokenizer: Any = None) -> Dict[str, Dict[str, Any]]:
    p = Path(str(path))
    if not p.is_file():
        raise BackendError("FIXTURE_RESPONSES_MISSING", f"fixture responses not found: {p}")
    out: Dict[str, Dict[str, Any]] = {}
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: entry must be object")
        tid = obj.get("task_id") or obj.get("id")
        if not isinstance(tid, str) or not tid:
            raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: missing task_id")
        if tid in out:
            raise BackendError("FIXTURE_RESPONSES_DUPLICATE", f"{p}:{lineno}: duplicate {tid!r}")
        if "record" in obj:
            rec = obj["record"]
            if not isinstance(rec, dict):
                raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: record must be object")
            out[tid] = copy.deepcopy(rec)
        elif "response" in obj:
            resp = obj["response"]
            if isinstance(resp, str):
                out[tid] = _record_from_text(resp, tokenizer)
            elif isinstance(resp, dict):
                out[tid] = copy.deepcopy(resp)
            else:
                raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: response must be str or record")
        elif "generated_token_ids" in obj:
            rec = dict(obj)
            rec.pop("task_id", None)
            out[tid] = rec
        else:
            raise BackendError("FIXTURE_RESPONSES_INVALID", f"{p}:{lineno}: needs response or record")
    return out


class FixtureBackend:
    """Test-only deterministic backend; never invokes networks/tools/models."""

    name = "fixture"

    def __init__(self, responses: Optional[Mapping[str, Any]] = None, *,
                 tokenizer: Any = None, responses_path: Any = None,
                 max_seq_len: int = 2048, max_new_tokens_cap: int = 2048):
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.max_new_tokens_cap = int(max_new_tokens_cap)
        self.responses: Dict[str, Any] = {}
        if responses_path is not None:
            self.responses.update(load_fixture_responses(responses_path, tokenizer=tokenizer))
        if responses is not None:
            self.responses.update(dict(responses))

    def preflight(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "status": "TEST_ONLY_NOT_FOR_PRODUCTION",
            "test_only": True,
            "production_evidence_eligible": False,
            "generation_contract": GENERATION_SCHEMA,
            "model_identity": None,
            "runtime": {"python": platform.python_version()},
        }

    def generate(self, task: Dict[str, Any], prompt_ids: list, *,
                 max_new_tokens: int, mode: str, seed: int) -> Dict[str, Any]:
        tid = task.get("id")
        if tid not in self.responses:
            raise BackendError("FIXTURE_RESPONSE_MISSING", f"no fixture response for task {tid!r}")
        val = self.responses[tid]
        if callable(val):
            val = val(task, prompt_ids, max_new_tokens=max_new_tokens, mode=mode, seed=seed)
        if isinstance(val, str):
            return _record_from_text(val, self.tokenizer)
        if isinstance(val, dict):
            return copy.deepcopy(val)
        raise BackendError("FIXTURE_RESPONSE_INVALID", f"invalid fixture response for {tid!r}")


def make_backend(name: str, model_path: Any, tokenizer: Any, *,
                 tokenizer_path: Any = None,
                 fixture_responses: Any = None,
                 fixture_responses_path: Any = None,
                 max_seq_len: int = 2048,
                 max_new_tokens_cap: int = 2048,
                 rust_binary: Optional[str] = None,
                 device: str = "cpu"):
    if name == "python":
        return PythonGenerationBackend(
            model_path, tokenizer_path=tokenizer_path, tokenizer=tokenizer,
            max_seq_len=max_seq_len, max_new_tokens_cap=max_new_tokens_cap,
            device=device,
        )
    if name == "rust":
        return RustGenerationBackend(
            model_path, tokenizer_path=tokenizer_path, binary=rust_binary,
            tokenizer=tokenizer, max_seq_len=max_seq_len,
            max_new_tokens_cap=max_new_tokens_cap,
        )
    if name == "fixture":
        if fixture_responses is None and fixture_responses_path is None:
            raise BackendError(
                "FIXTURE_RESPONSES_REQUIRED",
                "--backend fixture requires --fixture-responses <jsonl>",
            )
        return FixtureBackend(
            fixture_responses, tokenizer=tokenizer,
            responses_path=fixture_responses_path,
            max_seq_len=max_seq_len, max_new_tokens_cap=max_new_tokens_cap,
        )
    raise BackendError("BACKEND_UNKNOWN", f"unknown backend {name!r}")
