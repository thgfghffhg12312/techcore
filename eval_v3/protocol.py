#!/usr/bin/env python3
"""Evaluation V3 protocol: schema validation, prompt building, limits, records.

Legacy ``eval/run_eval.py`` and ``v3/eval_contract_v2.py`` are reused read-only;
no legacy evaluation files are modified.  Execution mode is never accepted in
50M V3 (no code sandbox exists); ``code_tests`` checks are disabled upstream.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from v3.generation_contract import (
    EOS_ID,
    GenerationContractError,
    validate_generation_record,
)
from v3.role_contract import (
    ASSISTANT_ID,
    SYSTEM_ADAPTER_V1,
    RoleContractError,
    apply_system_adapter,
    serialize_messages,
    validate_messages,
)

EVAL_SCHEMA_VERSION = "eval_test_v3"
PROTOCOL_VERSION = "techcore.eval.v3"
ALLOWED_MODES = ("auto", "hybrid", "manual")
ALLOWED_LANGS = ("ru", "en")
REQUIRED_DIMENSIONS_V3 = (
    "math_reasoning",
    "programming_debugging",
    "code_understanding",
    "algorithms_data_structures",
    "systems_programming",
    "technical_explanation",
    "instruction_following",
    "contradiction_detection",
)
REQUIRED_TASK_FIELDS = (
    "id",
    "suite_id",
    "suite_version",
    "dimension",
    "lang",
    "eval_mode",
    "messages",
    "max_new_tokens",
    "checks",
    "rubric",
    "source",
    "license",
    "contamination_status",
    "frozen_at",
)
_SHA64 = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(RuntimeError):
    """Fail-closed evaluation protocol error with stable code."""

    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _bad(code: str, message: str) -> None:
    raise ProtocolError(code, message)


def sha256_file(path: Any) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_rel_path(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        _bad("PATH_INVALID", f"{what}: expected POSIX relative path")
    pp = PurePosixPath(value)
    if pp.is_absolute() or ".." in pp.parts:
        _bad("PATH_ESCAPE", f"{what}: path must be clean relative: {value!r}")
    return pp.as_posix()


def _validate_rubric_shape(rubric: Any) -> Dict[str, Any]:
    if not isinstance(rubric, dict):
        _bad("RUBRIC_INVALID", "rubric must be an object")
    for k in ("criteria", "scale", "pass_rule"):
        if k not in rubric:
            _bad("RUBRIC_INVALID", f"rubric missing field {k!r}")
    scale = rubric.get("scale")
    if not isinstance(scale, dict) or set(scale) != {"min", "max"}:
        _bad("RUBRIC_INVALID", "rubric.scale must be {min,max}")
    lo, hi = scale["min"], scale["max"]
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (lo, hi)) or lo >= hi:
        _bad("RUBRIC_INVALID", "rubric.scale min/max must be ints with min < max")
    criteria = rubric.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        _bad("RUBRIC_INVALID", "rubric.criteria must be a non-empty list")
    seen = set()
    for c in criteria:
        if not isinstance(c, dict):
            _bad("RUBRIC_INVALID", "rubric criterion must be an object")
        for k in ("id", "description", "weight", "min_score"):
            if k not in c:
                _bad("RUBRIC_INVALID", f"rubric criterion missing {k!r}")
        cid = c["id"]
        if not isinstance(cid, str) or not cid or cid in seen:
            _bad("RUBRIC_INVALID", f"rubric criterion id invalid/duplicate: {cid!r}")
        seen.add(cid)
        if not isinstance(c["description"], str) or not c["description"].strip():
            _bad("RUBRIC_INVALID", f"criterion {cid}: description required")
        w = c["weight"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)) or float(w) <= 0:
            _bad("RUBRIC_INVALID", f"criterion {cid}: weight must be > 0")
        ms = c["min_score"]
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (lo <= float(ms) <= hi):
            _bad("RUBRIC_INVALID", f"criterion {cid}: min_score outside scale")
    pr = rubric.get("pass_rule")
    if isinstance(pr, str):
        if not pr.strip():
            _bad("RUBRIC_INVALID", "rubric.pass_rule must not be empty")
    elif isinstance(pr, dict):
        if not pr:
            _bad("RUBRIC_INVALID", "rubric.pass_rule object must not be empty")
    else:
        _bad("RUBRIC_INVALID", "rubric.pass_rule must be string or object")
    return rubric


def validate_task(task: Any) -> Dict[str, Any]:
    """Validate and normalize an ``eval_test_v3`` task (fail-closed)."""
    if not isinstance(task, dict):
        _bad("TASK_INVALID", "task must be an object")
    missing = [k for k in REQUIRED_TASK_FIELDS if k not in task]
    if missing:
        _bad("TASK_FIELD_MISSING", f"task missing required fields: {missing}")
    out = dict(task)

    for key in ("id", "suite_id", "suite_version", "dimension", "source", "license",
                "contamination_status", "frozen_at"):
        val = task.get(key)
        if not isinstance(val, str) or not val.strip():
            _bad("TASK_FIELD_INVALID", f"task.{key} must be a non-empty string")
        out[key] = val.strip()
    if "/" in out["id"] or "\\" in out["id"]:
        _bad("TASK_ID_INVALID", f"task id must not contain path separators: {out['id']!r}")

    lang = task.get("lang")
    if lang not in ALLOWED_LANGS:
        _bad("TASK_LANG_INVALID", f"task.lang must be one of {ALLOWED_LANGS}, got {lang!r}")
    out["lang"] = lang

    eval_mode = task.get("eval_mode")
    if eval_mode == "execution":
        raise ProtocolError(
            "EXECUTION_MODE_FORBIDDEN",
            "execution mode is forbidden in 50M V3 evaluation: no sandbox exists",
        )
    if eval_mode not in ALLOWED_MODES:
        _bad("TASK_MODE_INVALID", f"eval_mode must be one of {ALLOWED_MODES}, got {eval_mode!r}")
    out["eval_mode"] = eval_mode
    out["mode"] = eval_mode  # required by v3.eval_contract_v2

    max_new = task.get("max_new_tokens")
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
        _bad("TASK_MAX_TOKENS_INVALID", f"max_new_tokens must be positive int, got {max_new!r}")
    out["max_new_tokens"] = max_new

    messages = task.get("messages")
    if not isinstance(messages, list) or not messages:
        _bad("TASK_MESSAGES_INVALID", "messages must be a non-empty list")
    adapter_version = task.get("system_adapter")
    norm_msgs: List[Dict[str, str]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) - {"role", "content"}:
            _bad("TASK_MESSAGES_INVALID", f"message {i} must be {{role, content}}")
        if not isinstance(m.get("role"), str) or not isinstance(m.get("content"), str):
            _bad("TASK_MESSAGES_INVALID", f"message {i} role/content must be strings")
        norm_msgs.append({"role": m["role"], "content": m["content"]})
    if adapter_version is not None and adapter_version != SYSTEM_ADAPTER_V1:
        _bad("SYSTEM_ADAPTER_UNSUPPORTED", f"unsupported system_adapter={adapter_version!r}")
    has_system = any(m["role"] == "system" for m in norm_msgs)
    if has_system and adapter_version != SYSTEM_ADAPTER_V1:
        raise ProtocolError(
            "SYSTEM_ADAPTER_REQUIRED",
            f"system message requires explicit system_adapter={SYSTEM_ADAPTER_V1!r}; "
            "silent system rewriting is forbidden",
        )
    try:
        transformed, applied = apply_system_adapter(
            norm_msgs, adapter_version=adapter_version, doc_id=out["id"],
        )
        validated = validate_messages(transformed, doc_id=out["id"])
    except RoleContractError as exc:
        raise ProtocolError("TASK_MESSAGES_INVALID", f"{exc.code}: {exc}") from exc
    if validated[-1]["role"] != "user":
        raise ProtocolError(
            "TASK_MESSAGES_INVALID",
            "evaluation prompt must end with a user message (generation prompt)",
        )
    out["messages"] = norm_msgs
    if applied is not None:
        out["system_adapter"] = applied
        out["used_system_adapter"] = applied
    else:
        out.pop("system_adapter", None)
        out["used_system_adapter"] = None

    checks = task.get("checks")
    if checks is None:
        checks = []
    if not isinstance(checks, list):
        _bad("TASK_CHECKS_INVALID", "checks must be a list")
    norm_checks: List[Dict[str, Any]] = []
    for i, c in enumerate(checks):
        if not isinstance(c, dict):
            _bad("TASK_CHECKS_INVALID", f"check {i} must be an object")
        ct = c.get("type")
        if not isinstance(ct, str) or not ct:
            _bad("TASK_CHECKS_INVALID", f"check {i} must have non-empty string type")
        norm_checks.append(dict(c))
    out["checks"] = norm_checks

    rubric = task.get("rubric")
    if rubric is not None:
        rubric = _validate_rubric_shape(rubric)
    out["rubric"] = rubric

    if eval_mode == "auto" and not norm_checks:
        _bad("TASK_CHECKS_REQUIRED", "auto mode requires non-empty checks")
    if eval_mode == "manual" and not rubric:
        _bad("TASK_RUBRIC_REQUIRED", "manual mode requires rubric")
    if eval_mode == "hybrid" and not rubric:
        # Hybrid tasks always carry a manual rubric; structured checks may be
        # empty (legacy V1 hybrid tasks): the auto layer then reports
        # insufficient_checks and can never PASS on keyword/manual grounds.
        _bad("TASK_HYBRID_LAYERS_REQUIRED", "hybrid mode requires rubric")

    # Preserve optional task metadata (key_points, manual notes, tool-use flags).
    if "key_points" in task and not isinstance(task["key_points"], list):
        _bad("TASK_KEY_POINTS_INVALID", "key_points must be a list when present")
    if "tool_use_mock" in task and not isinstance(task["tool_use_mock"], bool):
        _bad("TASK_TOOL_MOCK_FLAG_INVALID", "tool_use_mock must be bool when present")
    return out


def load_suite(path: Any) -> Tuple[List[Dict[str, Any]], str]:
    """Load JSONL suite; returns ``(normalized_tasks, sha256)``; fail-closed."""
    p = Path(str(path))
    if not p.is_file():
        _bad("SUITE_MISSING", f"suite not found: {p}")
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        _bad("SUITE_READ_FAILED", f"cannot read suite {p}: {exc}")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        _bad("SUITE_NOT_UTF8", f"suite is not UTF-8: {exc}")
    tasks: List[Dict[str, Any]] = []
    seen: set = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            _bad("SUITE_INVALID_JSONL", f"{p}:{lineno}: {exc}")
        try:
            norm = validate_task(obj)
        except ProtocolError as exc:
            raise ProtocolError(exc.code, f"{p}:{lineno}: {exc.message}") from exc
        if norm["id"] in seen:
            _bad("DUPLICATE_TASK_ID", f"{p}:{lineno}: duplicate task id {norm['id']!r}")
        seen.add(norm["id"])
        tasks.append(norm)
    if not tasks:
        _bad("SUITE_EMPTY", f"suite has no tasks: {p}")
    return tasks, digest


def build_prompt(task: Dict[str, Any], tokenizer: Any) -> Dict[str, Any]:
    """Build canonical V3 prompt ids using the role contract.

    Appends ``<|assistant|>`` generation marker (mask=0) via
    ``serialize_messages(..., add_generation_prompt=True)``.  A system message
    is only allowed through the explicit, versioned system adapter.
    """
    norm = validate_task(task)
    try:
        res = serialize_messages(
            norm["messages"], tokenizer,
            add_generation_prompt=True,
            adapter_version=norm.get("system_adapter"),
            doc_id=norm["id"],
        )
    except RoleContractError as exc:
        raise ProtocolError("PROMPT_BUILD_FAILED", f"{exc.code}: {exc}") from exc
    ids = [int(t) for t in res["token_ids"]]
    if not ids or ids[-1] != ASSISTANT_ID or res["generation_marker_pos"] != len(ids) - 1:
        raise ProtocolError("PROMPT_MARKER_INVALID", "generation prompt must end with <|assistant|> marker")
    mark = res["generation_marker_pos"]
    if res["mask"][mark] != 0:
        raise ProtocolError("PROMPT_MARKER_INVALID", "generation marker must have mask=0")
    try:
        prompt_text = tokenizer.decode(ids, skip_special_tokens=False)
    except Exception:
        prompt_text = None
    return {
        "prompt_ids": ids,
        "prompt_text": prompt_text,
        "prompt_tokens": len(ids),
        "generation_marker_pos": mark,
        "used_system_adapter": res.get("system_adapter"),
        "segments": res.get("segments", []),
    }


def generation_limits(task: Dict[str, Any], prompt_tokens: int,
                      model_max_seq_len: int, backend_cap: int) -> Dict[str, Any]:
    """Compute effective max new tokens and the reason for the limiting bound."""
    if not isinstance(task, dict) or "max_new_tokens" not in task:
        _bad("TASK_INVALID", "generation_limits requires a validated task with max_new_tokens")
    tmax = task["max_new_tokens"]
    if isinstance(tmax, bool) or not isinstance(tmax, int) or tmax < 1:
        _bad("TASK_MAX_TOKENS_INVALID", f"max_new_tokens invalid: {tmax!r}")
    for name, val in (("prompt_tokens", prompt_tokens), ("model_max_seq_len", model_max_seq_len),
                      ("backend_cap", backend_cap)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            _bad("LIMIT_ARG_INVALID", f"{name} must be a non-negative int, got {val!r}")
    if model_max_seq_len < 1 or backend_cap < 1:
        _bad("LIMIT_ARG_INVALID", "model_max_seq_len and backend_cap must be >= 1")
    available = model_max_seq_len - prompt_tokens
    if available < 1:
        raise ProtocolError(
            "PROMPT_EXCEEDS_CONTEXT",
            f"prompt_tokens={prompt_tokens} leaves no generation room "
            f"(model_max_seq_len={model_max_seq_len})",
        )
    effective = min(tmax, available, backend_cap)
    if effective == tmax:
        reason = "task_max_new_tokens"
    elif effective == available:
        reason = "model_max_seq_len"
    else:
        reason = "backend_cap"
    return {"effective_max_tokens": int(effective), "limit_reason": reason}


def build_generation_record(raw: Any) -> Dict[str, Any]:
    """Validate a raw generation record; raises GenerationContractError."""
    return validate_generation_record(raw)


# ---------------------------------------------------------------------------
# Contamination diagnostics (exact + fuzzy; thresholds only when supplied)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)


def _norm_contamination_text(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _shingles(words: List[str], k: int = 5) -> set:
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def _task_prompt_text(task: Mapping[str, Any]) -> str:
    msgs = task.get("messages") or []
    if not isinstance(msgs, list):
        return ""
    return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))


def contamination_report(
    tasks: Sequence[Mapping[str, Any]],
    corpus: Iterable[str],
    *,
    fuzzy_threshold: Optional[float] = None,
    min_shingle_words: int = 5,
) -> Dict[str, Any]:
    """Exact/fuzzy contamination diagnostics for tasks against text corpus.

    Exact check normalizes case/whitespace/punctuation; fuzzy check uses word
    5-gram Jaccard and containment.  If ``fuzzy_threshold`` is None, fuzzy
    flags are diagnostic (``None``), never invented thresholds (TH-07 pending);
    exact matches are always flagged because they are unambiguous duplicates.
    """
    if fuzzy_threshold is not None:
        if isinstance(fuzzy_threshold, bool) or not isinstance(fuzzy_threshold, (int, float)):
            _bad("CONTAMINATION_THRESHOLD_INVALID", "fuzzy_threshold must be a number in [0,1]")
        if not (0.0 <= float(fuzzy_threshold) <= 1.0):
            _bad("CONTAMINATION_THRESHOLD_INVALID", "fuzzy_threshold must be in [0,1]")
    exact_hashes: set = set()
    corpus_shingles: List[set] = []
    for text in corpus:
        if not isinstance(text, str):
            continue
        norm = _norm_contamination_text(text)
        if not norm:
            continue
        exact_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        words = norm.split()
        if len(words) >= min_shingle_words:
            corpus_shingles.append(_shingles(words, 5))
    items = []
    exact_hits = 0
    fuzzy_hits = 0
    for task in tasks:
        raw = _task_prompt_text(task)
        norm = _norm_contamination_text(raw)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else None
        exact = bool(norm) and digest in exact_hashes
        if exact:
            exact_hits += 1
        best_j = 0.0
        best_c = 0.0
        if norm:
            words = norm.split()
            if len(words) >= min_shingle_words:
                sh = _shingles(words, 5)
                for cs in corpus_shingles:
                    inter = len(sh & cs)
                    if inter == 0:
                        continue
                    best_j = max(best_j, inter / len(sh | cs))
                    best_c = max(best_c, inter / min(len(sh), len(cs)))
        score = max(best_j, best_c)
        if fuzzy_threshold is None:
            fuzzy_flag = None
        else:
            fuzzy_flag = bool(norm) and score >= float(fuzzy_threshold)
            if fuzzy_flag:
                fuzzy_hits += 1
        items.append({
            "task_id": task.get("id"),
            "prompt_sha256_normalized": digest,
            "exact_contaminated": exact,
            "fuzzy_score": score,
            "fuzzy_jaccard": best_j,
            "fuzzy_containment": best_c,
            "fuzzy_contaminated": fuzzy_flag,
            "contamination_status": task.get("contamination_status"),
        })
    return {
        "schema": "techcore.eval_v3.contamination/1",
        "corpus_docs": len(exact_hashes),
        "fuzzy_threshold": fuzzy_threshold,
        "threshold_note": (
            "diagnostic only (fuzzy_contaminated=None); TH-07 threshold PENDING_OWNER_APPROVAL"
            if fuzzy_threshold is None else "explicit fuzzy_threshold supplied by caller"
        ),
        "tasks": len(items),
        "exact_contaminated": exact_hits,
        "fuzzy_contaminated": None if fuzzy_threshold is None else fuzzy_hits,
        "any_contaminated": exact_hits > 0 or (fuzzy_threshold is not None and fuzzy_hits > 0),
        "items": items,
    }
