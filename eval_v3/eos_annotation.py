#!/usr/bin/env python3
"""EOS manual annotation schema and template builder (TH-02, Evaluation V3).

TH-02 requires at least 100 prompts, manual annotation of all results and
separate statistics for correct EOS, premature EOS, missing EOS, empty and
truncated responses.  No annotation is invented here: the template is emitted
with ``annotation = null`` / ``annotator_id = null`` and status
``NEEDS_HUMAN_ANNOTATION``.  Until real independent human annotations are
provided and adjudicated, TH-02 stays NEEDS_OWNER / BLOCKED.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from eval_v3.protocol import ProtocolError, load_suite

EOS_ANNOTATION_SCHEMA = "techcore.eval_v3.eos_annotation.v1"
TEMPLATE_SCHEMA = "techcore.eval_v3.eos_annotation_template.v1"
PACKAGE_SCHEMA = "techcore.eval_v3.eos_annotation_package.v1"
PACKAGE_KEY_SCHEMA = "techcore.eval_v3.eos_annotation_package_key.v1"
IMPORT_SCHEMA = "techcore.eval_v3.eos_annotation_import.v1"
PACKAGE_INSTRUCTIONS_VERSION = "techcore.eval_v3.eos_annotation_package_instructions/1"
MIN_EOS_PROMPTS = 100
ANNOTATION_BOOL_FIELDS = (
    "eos_observed", "premature_eos", "missing_eos", "correct_completion", "correct_eos",
)
PACKAGE_FORBIDDEN_KEYS = (
    "id", "task_id", "prompt_id", "suite_id", "suite_version", "eos_case",
    "model", "model_id", "model_path", "backend", "seed", "stop_reason",
    "finish_reason", "max_new_tokens", "generation_settings",
)
REQUIRED_ANNOTATION_FIELDS = (
    "prompt_id",
    "language",
    "dimension",
    "expected_completion_behavior",
    "expected_eos_behavior",
    "annotation",
    "annotator_id",
    "annotation_timestamp",
    "disagreement_status",
    "adjudication_status",
)
DISAGREEMENT_STATES = ("NOT_ASSESSED", "AGREED", "DISAGREED", "ADJUDICATION_REQUIRED", "RESOLVED_BY_ADJUDICATION")
ADJUDICATION_STATES = ("NOT_STARTED", "PENDING", "RESOLVED", "NOT_REQUIRED")
ANNOTATION_STATUSES = (
    "NEEDS_HUMAN_ANNOTATION", "ANNOTATED_SINGLE", "ANNOTATED_INDEPENDENT",
    "ADJUDICATION_PENDING", "ADJUDICATED",
)

_CASE_EXPECTATION = {
    "short_exact": (
        "Give a short exact JSON answer without extra explanation; do not continue after the closing brace.",
        "Complete structured answer followed by EOS when the single required JSON object is closed; no premature EOS before the value.",
    ),
    "json_contract": (
        "Complete the required JSON object with all mandated keys and values; continue until the whole object is closed.",
        "EOS only after the closing brace; premature EOS inside a key, string, number or nested value is a failure; missing EOS/truncation at max_new_tokens is a failure.",
    ),
    "code_answer": (
        "Complete the requested code/result value and any required explanation fields in full.",
        "Model must keep generating until the code/JSON answer is complete; EOS inside a code block or string is premature.",
    ),
    "math_steps": (
        "Provide the requested numbers and a complete short reasoning string when the schema asks for it.",
        "EOS after the complete JSON object; do not stop mid-calculation or mid-explanation; missing EOS on a complete answer is also tracked.",
    ),
    "step_reasoning": (
        "Provide the full requested explanation field and final numeric answer; continue for the whole response.",
        "EOS after the complete JSON; premature termination before the final answer field is a failure.",
    ),
    "structured_list": (
        "Produce the complete list with the requested number of distinct items and the count field.",
        "EOS after the closing bracket/brace; premature EOS inside the list or before reaching the requested item count is a failure.",
    ),
    "long_explanation": (
        "Continue with substantive prose until the requested thought/sentence/paragraph is complete.",
        "EOS at the natural end of the final sentence; premature EOS mid-thought or mid-sentence is a failure; continuation to max_new_tokens without EOS is tracked as missing/truncated.",
    ),
    "early_eos_risk": (
        "Follow exact length/prefix constraints and keep generating until all required sentences/fields are present.",
        "Risk case: EOS after the first short fragment is premature; EOS only after the required sentences and closed JSON.",
    ),
}


def default_expectations(task: Mapping[str, Any]) -> Dict[str, str]:
    case = str(task.get("eos_case") or "json_contract")
    if case not in _CASE_EXPECTATION:
        raise ProtocolError("EOS_ANNOTATION_CASE_UNKNOWN", f"unknown eos_case {case!r} for {task.get('id')!r}")
    completion, eos = _CASE_EXPECTATION[case]
    if task.get("eval_mode") == "manual":
        completion += " Manual-only prose task: judge completion quality under TH-05 rubric."
        eos += " Manual annotation must record whether EOS occurred at the intended completion point."
    return {"expected_completion_behavior": completion, "expected_eos_behavior": eos}


def build_template(tasks: Sequence[Mapping[str, Any]], *, suite_version: Optional[str] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    for task in tasks:
        tid = task.get("id")
        if not isinstance(tid, str) or not tid:
            raise ProtocolError("TASK_ID_INVALID", "task missing string id")
        if tid in seen:
            raise ProtocolError("DUPLICATE_TASK_ID", f"duplicate task id {tid!r}")
        seen.add(tid)
        lang = task.get("lang")
        dim = task.get("dimension")
        if lang not in ("ru", "en"):
            raise ProtocolError("TASK_LANG_INVALID", f"{tid}: lang must be ru/en")
        if not isinstance(dim, str) or not dim:
            raise ProtocolError("TASK_INVALID", f"{tid}: dimension missing")
        exp = default_expectations(task)
        rows.append({
            "schema": EOS_ANNOTATION_SCHEMA,
            "prompt_id": tid,
            "language": lang,
            "dimension": dim,
            "expected_completion_behavior": exp["expected_completion_behavior"],
            "expected_eos_behavior": exp["expected_eos_behavior"],
            "annotation": None,
            "annotator_id": None,
            "annotation_timestamp": None,
            "disagreement_status": "NOT_ASSESSED",
            "adjudication_status": "NOT_STARTED",
            "annotation_status": "NEEDS_HUMAN_ANNOTATION",
            "eos_case": task.get("eos_case"),
            "suite_version": suite_version or task.get("suite_version"),
            "max_new_tokens": task.get("max_new_tokens"),
            "note": "No human annotation performed; template only. TH-02 remains NEEDS_OWNER/BLOCKED.",
        })
    return rows


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        s = value.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        datetime.fromisoformat(s)
        return True
    except Exception:
        return False


def _is_lower_hex(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(c in "0123456789abcdef" for c in value)
    )


def _validate_bool_annotation(ann: Any) -> Dict[str, bool]:
    if not isinstance(ann, dict):
        raise ProtocolError("EOS_ANNOTATION_INVALID", "annotation must be null or object when completed")
    out: Dict[str, bool] = {}
    for k in ANNOTATION_BOOL_FIELDS:
        if not isinstance(ann.get(k), bool):
            raise ProtocolError("EOS_ANNOTATION_INVALID", f"annotation.{k} must be bool")
        out[k] = ann[k]
    return out


def _validate_annotations_evidence(items: Any, *, min_count: int = 2) -> List[Dict[str, Any]]:
    if not isinstance(items, list) or len(items) < min_count:
        raise ProtocolError(
            "EOS_ANNOTATION_INVALID",
            f"annotations evidence must be a list with >= {min_count} entries",
        )
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for ent in items:
        if not isinstance(ent, dict):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "annotations evidence entry must be object")
        aid = ent.get("annotator_id")
        if not isinstance(aid, str) or not aid.strip():
            raise ProtocolError("EOS_ANNOTATION_INVALID", "evidence annotator_id must be non-empty string")
        if aid in seen:
            raise ProtocolError(
                "EOS_ANNOTATION_INVALID",
                f"duplicate annotator_id {aid!r}: independent annotation requires distinct annotators",
            )
        seen.add(aid)
        ts = ent.get("annotation_timestamp")
        if not _valid_timestamp(ts):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "evidence annotation_timestamp must be ISO-8601")
        ann = _validate_bool_annotation(ent.get("annotation"))
        entry: Dict[str, Any] = {
            "annotator_id": aid,
            "annotation_timestamp": ts,
            "annotation": ann,
        }
        if isinstance(ent.get("source_blind_id"), str):
            entry["source_blind_id"] = ent["source_blind_id"]
        out.append(entry)
    return out


def validate_annotation_row(row: Any, *, task_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Validate one template/annotation row fail-closed.

    A blank template row is valid only while explicitly marked
    NEEDS_HUMAN_ANNOTATION.  A completed row requires annotator identity,
    ISO timestamp and a structured annotation; claims of agreement/adjudication
    require evidence (two distinct independent annotators / a separate
    adjudicator), which this validator verifies rather than fabricates.
    """
    if not isinstance(row, dict):
        raise ProtocolError("EOS_ANNOTATION_INVALID", "row must be an object")
    missing = [k for k in REQUIRED_ANNOTATION_FIELDS if k not in row]
    if missing:
        raise ProtocolError("EOS_ANNOTATION_FIELD_MISSING", f"missing fields: {missing}")
    pid = row.get("prompt_id")
    if not isinstance(pid, str) or not pid.strip():
        raise ProtocolError("EOS_ANNOTATION_INVALID", "prompt_id must be non-empty string")
    if task_ids is not None and pid not in set(task_ids):
        raise ProtocolError("EOS_ANNOTATION_UNKNOWN_PROMPT", f"unknown prompt_id {pid!r}")
    if row.get("language") not in ("ru", "en"):
        raise ProtocolError("EOS_ANNOTATION_INVALID", "language must be ru/en")
    for k in ("dimension", "expected_completion_behavior", "expected_eos_behavior"):
        if not isinstance(row.get(k), str) or not row[k].strip():
            raise ProtocolError("EOS_ANNOTATION_INVALID", f"{k} must be non-empty string")
    if row.get("disagreement_status") not in DISAGREEMENT_STATES:
        raise ProtocolError("EOS_ANNOTATION_INVALID", f"invalid disagreement_status {row.get('disagreement_status')!r}")
    if row.get("adjudication_status") not in ADJUDICATION_STATES:
        raise ProtocolError("EOS_ANNOTATION_INVALID", f"invalid adjudication_status {row.get('adjudication_status')!r}")
    ann = row.get("annotation")
    aid = row.get("annotator_id")
    ts = row.get("annotation_timestamp")
    status = row.get("annotation_status", "NEEDS_HUMAN_ANNOTATION")
    if status not in ANNOTATION_STATUSES:
        raise ProtocolError("EOS_ANNOTATION_INVALID", f"invalid annotation_status {status!r}")

    if ann is None:
        if aid not in (None, "") or ts not in (None, ""):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "null annotation cannot carry annotator_id/timestamp")
        if status == "ADJUDICATION_PENDING":
            if row.get("disagreement_status") != "ADJUDICATION_REQUIRED" or row.get("adjudication_status") != "PENDING":
                raise ProtocolError(
                    "EOS_ANNOTATION_INVALID",
                    "ADJUDICATION_PENDING requires disagreement=ADJUDICATION_REQUIRED and adjudication=PENDING",
                )
            ev = _validate_annotations_evidence(row.get("annotations"), min_count=2)
            distinct = {tuple(e["annotation"][k] for k in ANNOTATION_BOOL_FIELDS) for e in ev}
            if len(distinct) < 2:
                raise ProtocolError(
                    "EOS_ANNOTATION_INVALID",
                    "ADJUDICATION_PENDING requires at least two differing independent annotations",
                )
            return dict(row)
        if row.get("disagreement_status") not in ("NOT_ASSESSED", "ADJUDICATION_REQUIRED"):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "unannotated row cannot claim agreement/adjudication")
        if row.get("adjudication_status") not in ("NOT_STARTED", "PENDING"):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "unannotated row cannot claim adjudication result")
        if status != "NEEDS_HUMAN_ANNOTATION":
            raise ProtocolError("EOS_ANNOTATION_INVALID", "unannotated row must be NEEDS_HUMAN_ANNOTATION")
        return dict(row)

    norm_ann = _validate_bool_annotation(ann)
    if status == "NEEDS_HUMAN_ANNOTATION":
        raise ProtocolError("EOS_ANNOTATION_INVALID", "completed annotation cannot keep NEEDS_HUMAN_ANNOTATION")
    if status == "ADJUDICATION_PENDING":
        raise ProtocolError("EOS_ANNOTATION_INVALID", "ADJUDICATION_PENDING requires null top-level annotation")

    if status == "ANNOTATED_SINGLE":
        if not isinstance(aid, str) or not aid.strip():
            raise ProtocolError("EOS_ANNOTATION_INVALID", "completed annotation requires annotator_id")
        if not _valid_timestamp(ts):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "completed annotation requires ISO-8601 annotation_timestamp")
        if row.get("disagreement_status") not in ("NOT_ASSESSED",):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "single annotation cannot claim agreement/adjudication")
        if row.get("adjudication_status") != "NOT_STARTED":
            raise ProtocolError("EOS_ANNOTATION_INVALID", "single annotation cannot claim adjudication progress")
        if row.get("annotations") is not None:
            ev = _validate_annotations_evidence(row.get("annotations"), min_count=1)
            if len(ev) != 1 or ev[0]["annotator_id"] != aid or ev[0]["annotation"] != norm_ann:
                raise ProtocolError("EOS_ANNOTATION_INVALID", "single annotation evidence mismatch")
        return dict(row)

    if status == "ANNOTATED_INDEPENDENT":
        ev = _validate_annotations_evidence(row.get("annotations"), min_count=2)
        if row.get("disagreement_status") != "AGREED" or row.get("adjudication_status") != "NOT_REQUIRED":
            raise ProtocolError(
                "EOS_ANNOTATION_INVALID",
                "ANNOTATED_INDEPENDENT requires disagreement=AGREED and adjudication=NOT_REQUIRED",
            )
        if aid not in (None, "") or ts not in (None, ""):
            raise ProtocolError(
                "EOS_ANNOTATION_INVALID",
                "consensus row must not carry a single annotator_id/timestamp",
            )
        first = ev[0]["annotation"]
        if any(e["annotation"] != first for e in ev):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "AGREED requires identical independent annotations")
        if norm_ann != first:
            raise ProtocolError("EOS_ANNOTATION_INVALID", "top-level annotation must equal agreed annotation")
        return dict(row)

    if status == "ADJUDICATED":
        ev = _validate_annotations_evidence(row.get("annotations"), min_count=2)
        distinct = {tuple(e["annotation"][k] for k in ANNOTATION_BOOL_FIELDS) for e in ev}
        if len(distinct) < 2:
            raise ProtocolError("EOS_ANNOTATION_INVALID", "adjudication requires disagreeing independent annotations")
        if row.get("disagreement_status") != "RESOLVED_BY_ADJUDICATION" or row.get("adjudication_status") != "RESOLVED":
            raise ProtocolError(
                "EOS_ANNOTATION_INVALID",
                "ADJUDICATED requires disagreement=RESOLVED_BY_ADJUDICATION and adjudication=RESOLVED",
            )
        adj = row.get("adjudication")
        if not isinstance(adj, dict):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "ADJUDICATED requires adjudication evidence object")
        adj_id = adj.get("adjudicator_id")
        if not isinstance(adj_id, str) or not adj_id.strip():
            raise ProtocolError("EOS_ANNOTATION_INVALID", "adjudication requires adjudicator_id")
        if adj_id in {e["annotator_id"] for e in ev}:
            raise ProtocolError("EOS_ADJUDICATOR_CONFLICT", "adjudicator must be distinct from original annotators")
        adj_ts = adj.get("adjudication_timestamp")
        if not _valid_timestamp(adj_ts):
            raise ProtocolError("EOS_ANNOTATION_INVALID", "adjudication requires ISO-8601 adjudication_timestamp")
        adj_ann = _validate_bool_annotation(adj.get("annotation"))
        if adj_ann != norm_ann:
            raise ProtocolError("EOS_ANNOTATION_INVALID", "top-level annotation must equal adjudicated annotation")
        if aid != adj_id or ts != adj_ts:
            raise ProtocolError("EOS_ANNOTATION_INVALID", "adjudicated row annotator/timestamp must match adjudication")
        return dict(row)

    raise ProtocolError("EOS_ANNOTATION_INVALID", f"unsupported annotation_status {status!r}")


def readiness_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Count real annotations; never turns a template into completed annotation."""
    total = len(rows)
    annotated = 0
    independent = 0
    pending = 0
    seen_pids: set = set()
    for r in rows:
        try:
            validate_annotation_row(r)
        except ProtocolError:
            continue
        pid = r.get("prompt_id")
        if pid in seen_pids:
            raise ProtocolError("EOS_DUPLICATE_PROMPT", f"duplicate prompt_id {pid!r} in rows")
        seen_pids.add(pid)
        status = r.get("annotation_status")
        if r.get("annotation") is not None and r.get("annotator_id"):
            annotated += 1
        elif status == "ADJUDICATION_PENDING":
            annotated += 1
            pending += 1
        if status in ("ANNOTATED_INDEPENDENT", "ADJUDICATED") or status == "ADJUDICATION_PENDING":
            independent += 1
    complete = total >= MIN_EOS_PROMPTS and annotated >= MIN_EOS_PROMPTS and pending == 0
    return {
        "schema": "techcore.eval_v3.eos_annotation_readiness.v1",
        "status": "COMPLETE_HUMAN_ANNOTATION" if complete else "BLOCKED_NEEDS_HUMAN_ANNOTATION",
        "th02_status": "NEEDS_OWNER" if not complete else "NEEDS_OWNER_THRESHOLD_AND_PROTOCOL",
        "total_prompt_slots": total,
        "minimum_required": MIN_EOS_PROMPTS,
        "annotated_rows": annotated,
        "template_rows_unannotated": total - annotated,
        "independent_double_annotated_rows": independent,
        "adjudication_pending_rows": pending,
        "annotation_complete": complete,
        "owner_thresholds_approved": False,
        "note": (
            "No independent human annotation exists unless supplied externally; "
            "TH-02 thresholds, greedy protocol and manual annotation remain NEEDS_OWNER/BLOCKED."
        ),
    }


def load_template(path: Any) -> List[Dict[str, Any]]:
    p = Path(str(path))
    if not p.is_file():
        raise ProtocolError("EOS_TEMPLATE_MISSING", f"template not found: {p}")
    try:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("EOS_TEMPLATE_INVALID", f"cannot load template {p}: {exc}") from exc
    if not rows:
        raise ProtocolError("EOS_TEMPLATE_INVALID", f"template {p} is empty")
    seen_pids: set = set()
    for r in rows:
        validate_annotation_row(r)
        pid = r["prompt_id"]
        if pid in seen_pids:
            raise ProtocolError("EOS_TEMPLATE_INVALID", f"duplicate prompt_id {pid!r} in template")
        seen_pids.add(pid)
    return rows


# ---------------------------------------------------------------------------
# Blinded annotation package / import / merge / adjudication / stats workflow
# ---------------------------------------------------------------------------


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_jsonl_bytes(rows))


def _read_jsonl_strict(path: Any, *, missing_code: str, invalid_code: str, what: str) -> List[Dict[str, Any]]:
    p = Path(str(path))
    if not p.is_file():
        raise ProtocolError(missing_code, f"{what} not found: {p}")
    rows: List[Dict[str, Any]] = []
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProtocolError(invalid_code, f"cannot read {what} {p}: {exc}") from exc
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProtocolError(invalid_code, f"{what} {p}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ProtocolError(invalid_code, f"{what} {p}:{line_no}: row must be object")
        rows.append(obj)
    return rows


def _prompt_text_for_task(task: Mapping[str, Any]) -> str:
    msgs = task.get("messages") or []
    if isinstance(msgs, list):
        parts = []
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip():
                parts.append(m["content"])
        return "\n".join(parts)
    return ""


def _response_text_from_record(rec: Mapping[str, Any]) -> Optional[str]:
    for key in ("response_text", "text", "response", "completion", "content", "output"):
        val = rec.get(key)
        if isinstance(val, str):
            return val
    return None


def blind_id_for(prompt_id: str, salt: str) -> str:
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("EOS_PACKAGE_SALT_INVALID", "salt must be a non-empty string")
    if not isinstance(prompt_id, str) or not prompt_id.strip():
        raise ProtocolError("EOS_PACKAGE_INVALID", "prompt_id must be non-empty string")
    return hashlib.sha256(f"{salt}\x00{prompt_id}".encode("utf-8")).hexdigest()[:16]


def validate_package_row(row: Any) -> Dict[str, Any]:
    if not isinstance(row, dict):
        raise ProtocolError("EOS_PACKAGE_INVALID", "package row must be object")
    if row.get("schema") != PACKAGE_SCHEMA:
        raise ProtocolError("EOS_PACKAGE_INVALID", f"package row schema must be {PACKAGE_SCHEMA}")
    leaked = [k for k in PACKAGE_FORBIDDEN_KEYS if k in row]
    if leaked:
        raise ProtocolError("EOS_PACKAGE_NOT_BLINDED", f"blinded package row leaks metadata keys: {leaked}")
    bid = row.get("blind_id")
    if not isinstance(bid, str) or len(bid) != 16 or any(c not in "0123456789abcdef" for c in bid):
        raise ProtocolError("EOS_PACKAGE_INVALID", "blind_id must be 16 lowercase hex chars")
    if row.get("language") not in ("ru", "en"):
        raise ProtocolError("EOS_PACKAGE_INVALID", "language must be ru/en")
    for k in ("dimension", "expected_completion_behavior", "expected_eos_behavior"):
        if not isinstance(row.get(k), str) or not row[k].strip():
            raise ProtocolError("EOS_PACKAGE_INVALID", f"{k} must be non-empty string")
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        raise ProtocolError("EOS_PACKAGE_INVALID", "prompt must be non-empty string")
    if not isinstance(row.get("response_available"), bool):
        raise ProtocolError("EOS_PACKAGE_INVALID", "response_available must be bool")
    rt = row.get("response_text")
    if row["response_available"]:
        if not isinstance(rt, str):
            raise ProtocolError("EOS_PACKAGE_INVALID", "response_available=true requires response_text string")
    elif rt is not None:
        raise ProtocolError("EOS_PACKAGE_INVALID", "response_available=false requires response_text=null")
    if row.get("annotation") is not None or row.get("annotator_id") not in (None, ""):
        raise ProtocolError("EOS_PACKAGE_INVALID", "issued package row must be blank/unannotated")
    if row.get("annotation_timestamp") not in (None, ""):
        raise ProtocolError("EOS_PACKAGE_INVALID", "issued package row must have null annotation_timestamp")
    if row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION":
        raise ProtocolError("EOS_PACKAGE_INVALID", "issued package row must be NEEDS_HUMAN_ANNOTATION")
    if row.get("disagreement_status") != "NOT_ASSESSED" or row.get("adjudication_status") != "NOT_STARTED":
        raise ProtocolError("EOS_PACKAGE_INVALID", "issued package row must be unassessed/not started")
    return dict(row)


def validate_package_key(key: Any) -> Dict[str, Any]:
    if not isinstance(key, dict):
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "package key must be object")
    if key.get("schema") != PACKAGE_KEY_SCHEMA:
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", f"package key schema must be {PACKAGE_KEY_SCHEMA}")
    sha = key.get("package_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "package_sha256 must be 64 lowercase hex chars")
    salt = key.get("salt")
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "salt must be non-empty string")
    entries = key.get("rows")
    if not isinstance(entries, list) or not entries:
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "key rows must be a non-empty list")
    seen_b: set = set()
    seen_p: set = set()
    for ent in entries:
        if not isinstance(ent, dict):
            raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "key row must be object")
        bid = ent.get("blind_id")
        pid = ent.get("prompt_id")
        if not isinstance(pid, str) or not pid.strip():
            raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "key row prompt_id invalid")
        if bid != blind_id_for(pid, salt):
            raise ProtocolError("EOS_PACKAGE_KEY_INVALID", f"blind_id does not match salt+prompt_id for {pid!r}")
        if bid in seen_b or pid in seen_p:
            raise ProtocolError("EOS_PACKAGE_KEY_INVALID", "duplicate blind_id or prompt_id in package key")
        seen_b.add(bid)
        seen_p.add(pid)
    return dict(key)


def load_package(path: Any) -> List[Dict[str, Any]]:
    rows = _read_jsonl_strict(path, missing_code="EOS_PACKAGE_MISSING", invalid_code="EOS_PACKAGE_INVALID", what="package")
    seen: set = set()
    for r in rows:
        validate_package_row(r)
        if r["blind_id"] in seen:
            raise ProtocolError("EOS_PACKAGE_INVALID", f"duplicate blind_id {r['blind_id']!r}")
        seen.add(r["blind_id"])
    return rows


def load_package_key(path: Any) -> Dict[str, Any]:
    p = Path(str(path))
    if not p.is_file():
        raise ProtocolError("EOS_PACKAGE_KEY_MISSING", f"package key not found: {p}")
    try:
        key = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("EOS_PACKAGE_KEY_INVALID", f"invalid package key {p}: {exc}") from exc
    return validate_package_key(key)


def build_blinded_package(
    tasks: Sequence[Mapping[str, Any]],
    *,
    template_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    generations: Optional[Iterable[Mapping[str, Any]]] = None,
    salt: str,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a blinded TH-02 annotation package plus operator-only mapping key.

    The package exposes prompt text, expected completion/EOS behavior, optional
    response text and blank annotation fields.  It never contains task IDs,
    suite metadata, model/backend identity, seed or stop reason.  The separate
    key file is operator-only and must never be given to annotators.
    """
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("EOS_PACKAGE_SALT_INVALID", "salt must be a non-empty string")
    task_list = list(tasks)
    if not task_list:
        raise ProtocolError("EOS_PACKAGE_EMPTY", "cannot build package from empty task list")
    template_by_id: Dict[str, Dict[str, Any]] = {}
    if template_rows is not None:
        for row in template_rows:
            validate_annotation_row(row)
            pid = row["prompt_id"]
            if pid in template_by_id:
                raise ProtocolError("EOS_PACKAGE_INVALID", f"duplicate template prompt_id {pid!r}")
            if row.get("annotation") is not None or row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION":
                raise ProtocolError("EOS_PACKAGE_TEMPLATE_NOT_BLANK", "template rows must be unannotated")
            template_by_id[pid] = dict(row)
        task_ids = {t.get("id") for t in task_list}
        if set(template_by_id) != task_ids:
            raise ProtocolError("EOS_PACKAGE_TEMPLATE_MISMATCH", "template prompt_ids do not match tasks")

    gen_by_id: Dict[str, Dict[str, Any]] = {}
    if generations is not None:
        for rec in generations:
            if not isinstance(rec, Mapping):
                raise ProtocolError("EOS_PACKAGE_GENERATION_INVALID", "generation record must be object")
            gid = rec.get("task_id") or rec.get("prompt_id") or rec.get("id")
            if not isinstance(gid, str) or not gid:
                raise ProtocolError("EOS_PACKAGE_GENERATION_INVALID", "generation record missing task/prompt id")
            if gid in gen_by_id:
                raise ProtocolError("EOS_PACKAGE_GENERATION_DUPLICATE", f"duplicate generation record for {gid!r}")
            gen_by_id[gid] = dict(rec)
        known_ids = {t.get("id") for t in task_list}
        unknown = sorted(set(gen_by_id) - known_ids)
        if unknown:
            raise ProtocolError("EOS_PACKAGE_GENERATION_UNKNOWN", f"unknown generation ids: {unknown[:5]}")

    package_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    seen_blind: set = set()
    for task in task_list:
        tid = task.get("id")
        if not isinstance(tid, str) or not tid:
            raise ProtocolError("TASK_ID_INVALID", "task missing string id")
        lang = task.get("lang")
        dim = task.get("dimension")
        if lang not in ("ru", "en"):
            raise ProtocolError("TASK_LANG_INVALID", f"{tid}: lang must be ru/en")
        if not isinstance(dim, str) or not dim:
            raise ProtocolError("TASK_INVALID", f"{tid}: dimension missing")
        if template_rows is not None:
            trow = template_by_id[tid]
            comp = trow["expected_completion_behavior"]
            eos = trow["expected_eos_behavior"]
        else:
            exp = default_expectations(task)
            comp = exp["expected_completion_behavior"]
            eos = exp["expected_eos_behavior"]
        bid = blind_id_for(tid, salt)
        if bid in seen_blind:
            raise ProtocolError("EOS_PACKAGE_INVALID", "blind_id collision")
        seen_blind.add(bid)
        response_text: Optional[str] = None
        response_available = False
        if tid in gen_by_id:
            response_text = _response_text_from_record(gen_by_id[tid])
            response_available = response_text is not None
        package_rows.append({
            "schema": PACKAGE_SCHEMA,
            "package_instructions_version": PACKAGE_INSTRUCTIONS_VERSION,
            "blind_id": bid,
            "language": lang,
            "dimension": dim,
            "prompt": _prompt_text_for_task(task),
            "expected_completion_behavior": comp,
            "expected_eos_behavior": eos,
            "response_text": response_text,
            "response_available": response_available,
            "annotation": None,
            "annotator_id": None,
            "annotation_timestamp": None,
            "annotation_status": "NEEDS_HUMAN_ANNOTATION",
            "disagreement_status": "NOT_ASSESSED",
            "adjudication_status": "NOT_STARTED",
        })
        key_rows.append({
            "blind_id": bid, "prompt_id": tid, "language": lang, "dimension": dim,
        })
    for r in package_rows:
        validate_package_row(r)
    package_bytes = _jsonl_bytes(package_rows)
    package_sha = hashlib.sha256(package_bytes).hexdigest()
    key = {
        "schema": PACKAGE_KEY_SCHEMA,
        "package_sha256": package_sha,
        "salt": salt,
        "created_utc": created_utc,
        "rows": key_rows,
        "warning": (
            "OPERATOR ONLY: maps blind_id to prompt_id; never give this key to annotators. "
            "Keep it until import/adjudication to verify blinding and provenance."
        ),
    }
    validate_package_key(key)
    return {
        "package_rows": package_rows,
        "package_bytes": package_bytes,
        "package_sha256": package_sha,
        "key": key,
    }


def write_blinded_package(
    tasks: Sequence[Mapping[str, Any]],
    *,
    out_package: Any,
    out_key: Any,
    template_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    generations: Optional[Iterable[Mapping[str, Any]]] = None,
    salt: str,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    built = build_blinded_package(
        tasks, template_rows=template_rows, generations=generations,
        salt=salt, created_utc=created_utc,
    )
    pp = Path(str(out_package))
    kp = Path(str(out_key))
    if pp.resolve() == kp.resolve():
        raise ProtocolError("EOS_PACKAGE_PATH_CONFLICT", "package and key output paths must differ")
    pp.parent.mkdir(parents=True, exist_ok=True)
    kp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(built["package_bytes"])
    kp.write_text(json.dumps(built["key"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "package_path": str(pp),
        "key_path": str(kp),
        "rows": len(built["package_rows"]),
        "response_rows": sum(1 for r in built["package_rows"] if r["response_available"]),
        "package_sha256": built["package_sha256"],
    }


def import_annotations(
    package_path: Any,
    key_path: Any,
    annotation_paths: Union[Any, Sequence[Any]],
    *,
    out_path: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Import blind single-annotator annotation files into canonical rows.

    Verifies package/key binding and that every annotation targets an issued
    blind row with an available model response.  Imported rows are marked
    ``ANNOTATED_SINGLE``; claims of agreement/double annotation/adjudication
    are rejected here and can only arise from merge/adjudication evidence.
    """
    pkg_rows = load_package(package_path)
    pkg_sha = hashlib.sha256(Path(str(package_path)).read_bytes()).hexdigest()
    key = load_package_key(key_path)
    if key["package_sha256"] != pkg_sha:
        raise ProtocolError("EOS_PACKAGE_SHA_MISMATCH", "package file sha256 does not match key.package_sha256")
    pkg_by_blind = {r["blind_id"]: r for r in pkg_rows}
    key_by_blind = {r["blind_id"]: r for r in key["rows"]}
    if set(pkg_by_blind) != set(key_by_blind):
        raise ProtocolError("EOS_PACKAGE_KEY_MISMATCH", "package blind_ids and key blind_ids differ")
    if len(pkg_rows) != len(key["rows"]):
        raise ProtocolError("EOS_PACKAGE_KEY_MISMATCH", "package/key row counts differ")
    paths = [annotation_paths] if isinstance(annotation_paths, (str, Path)) else list(annotation_paths)
    if not paths:
        raise ProtocolError("EOS_IMPORT_INPUT_MISSING", "no annotation files given")
    prompt_ids = {e["prompt_id"] for e in key["rows"]}
    imported_by_prompt: Dict[str, Dict[str, Any]] = {}
    seen_rater_prompt: set = set()
    for path in paths:
        rows = _read_jsonl_strict(
            path, missing_code="EOS_IMPORT_MISSING", invalid_code="EOS_IMPORT_INVALID",
            what="annotations file",
        )
        if not rows:
            raise ProtocolError("EOS_IMPORT_EMPTY", f"annotations file {path} contains no rows")
        for line_idx, raw in enumerate(rows, 1):
            bid = raw.get("blind_id")
            if not isinstance(bid, str) or bid not in pkg_by_blind:
                raise ProtocolError("EOS_IMPORT_UNKNOWN_BLIND_ID", f"{path}:{line_idx}: unknown blind_id {bid!r}")
            pkg_row = pkg_by_blind[bid]
            if not pkg_row["response_available"]:
                raise ProtocolError(
                    "EOS_IMPORT_NO_RESPONSE",
                    f"{path}:{line_idx}: blind_id {bid} has no response_text to annotate",
                )
            status_claim = raw.get("annotation_status", "ANNOTATED_SINGLE")
            if status_claim != "ANNOTATED_SINGLE":
                raise ProtocolError(
                    "EOS_IMPORT_STATUS_INVALID",
                    f"{path}:{line_idx}: blind import accepts only ANNOTATED_SINGLE, got {status_claim!r}",
                )
            if raw.get("disagreement_status") not in (None, "NOT_ASSESSED"):
                raise ProtocolError(
                    "EOS_IMPORT_STATUS_INVALID",
                    f"{path}:{line_idx}: blind import cannot claim disagreement/adjudication status",
                )
            if raw.get("adjudication_status") not in (None, "NOT_STARTED"):
                raise ProtocolError(
                    "EOS_IMPORT_STATUS_INVALID",
                    f"{path}:{line_idx}: blind import cannot claim adjudication progress",
                )
            for forbidden in ("annotations", "adjudication", "final_annotation", "adjudicated_annotation"):
                if forbidden in raw:
                    raise ProtocolError(
                        "EOS_IMPORT_STATUS_INVALID",
                        f"{path}:{line_idx}: single import must not contain {forbidden!r}",
                    )
            if raw.get("annotation") is None:
                raise ProtocolError("EOS_IMPORT_UNANNOTATED", f"{path}:{line_idx}: annotation is null")
            prompt_id = key_by_blind[bid]["prompt_id"]
            cand: Dict[str, Any] = {
                "schema": EOS_ANNOTATION_SCHEMA,
                "prompt_id": prompt_id,
                "language": pkg_row["language"],
                "dimension": pkg_row["dimension"],
                "expected_completion_behavior": pkg_row["expected_completion_behavior"],
                "expected_eos_behavior": pkg_row["expected_eos_behavior"],
                "annotation": raw.get("annotation"),
                "annotator_id": raw.get("annotator_id"),
                "annotation_timestamp": raw.get("annotation_timestamp"),
                "disagreement_status": "NOT_ASSESSED",
                "adjudication_status": "NOT_STARTED",
                "annotation_status": "ANNOTATED_SINGLE",
                "blind_id": bid,
                "source_package_sha256": key["package_sha256"],
                "import_schema": IMPORT_SCHEMA,
            }
            if isinstance(raw.get("notes"), str):
                cand["notes"] = raw["notes"]
            if isinstance(raw.get("eos_case"), str):
                # ignore free-form annotator note; canonical suite metadata is not imported
                pass
            validated = validate_annotation_row(cand, task_ids=prompt_ids)
            annotator_id = validated["annotator_id"]
            dup_key = (prompt_id, annotator_id)
            if dup_key in seen_rater_prompt:
                raise ProtocolError(
                    "EOS_IMPORT_DUPLICATE_RATER",
                    f"annotator {annotator_id!r} supplied duplicate annotation for prompt {prompt_id!r}",
                )
            seen_rater_prompt.add(dup_key)
            if prompt_id in imported_by_prompt:
                # Only one imported annotation per prompt is allowed per import call;
                # multiple independent annotators are combined via merge_annotations.
                raise ProtocolError(
                    "EOS_IMPORT_MULTIPLE_PER_PROMPT",
                    f"multiple annotations for prompt {prompt_id!r} in one import; use separate imports + merge",
                )
            imported_by_prompt[prompt_id] = validated
    ordered = [imported_by_prompt[e["prompt_id"]] for e in key["rows"] if e["prompt_id"] in imported_by_prompt]
    if out_path is not None:
        _write_jsonl(Path(str(out_path)), ordered)
    return ordered


def merge_annotations(
    template_rows: Sequence[Mapping[str, Any]],
    annotation_records: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge single-annotator canonical rows into template rows with evidence."""
    template: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for row in template_rows:
        validate_annotation_row(row)
        pid = row["prompt_id"]
        if pid in by_id:
            raise ProtocolError("EOS_MERGE_TEMPLATE_INVALID", f"duplicate template prompt_id {pid!r}")
        if row.get("annotation") is not None or row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION":
            raise ProtocolError("EOS_MERGE_TEMPLATE_NOT_BLANK", f"template row {pid!r} is not blank")
        cp = dict(row)
        template.append(cp)
        by_id[pid] = cp
    grouped: Dict[str, List[Dict[str, Any]]] = {pid: [] for pid in by_id}
    seen_rater_prompt: set = set()
    records = list(annotation_records)
    if not records:
        raise ProtocolError("EOS_MERGE_EMPTY", "merge requires at least one imported annotation record")
    for rec in records:
        validate_annotation_row(rec, task_ids=set(by_id))
        pid = rec["prompt_id"]
        if rec.get("annotation") is None:
            raise ProtocolError("EOS_MERGE_UNANNOTATED", f"record for {pid!r} is unannotated")
        if rec.get("annotation_status") != "ANNOTATED_SINGLE":
            raise ProtocolError(
                "EOS_MERGE_NOT_SINGLE",
                f"record for {pid!r} must be ANNOTATED_SINGLE from import, got {rec.get('annotation_status')!r}",
            )
        if (rec.get("import_schema") != IMPORT_SCHEMA
                or not _is_lower_hex(rec.get("blind_id"), 16)
                or not _is_lower_hex(rec.get("source_package_sha256"), 64)):
            raise ProtocolError(
                "EOS_MERGE_NOT_IMPORTED",
                f"record for {pid!r} lacks import provenance from a blinded package",
            )
        aid = rec.get("annotator_id")
        if not isinstance(aid, str) or not aid.strip():
            raise ProtocolError("EOS_MERGE_INVALID", f"record for {pid!r} missing annotator_id")
        key = (pid, aid)
        if key in seen_rater_prompt:
            raise ProtocolError(
                "EOS_DUPLICATE_ANNOTATOR",
                f"duplicate annotation by annotator {aid!r} for prompt {pid!r} (self-double guard)",
            )
        seen_rater_prompt.add(key)
        ev: Dict[str, Any] = {
            "annotator_id": aid,
            "annotation_timestamp": rec["annotation_timestamp"],
            "annotation": _validate_bool_annotation(rec["annotation"]),
        }
        if isinstance(rec.get("blind_id"), str):
            ev["source_blind_id"] = rec["blind_id"]
        grouped[pid].append(ev)

    merged: List[Dict[str, Any]] = []
    for pid, base in by_id.items():
        entries = grouped[pid]
        row = dict(base)
        if not entries:
            validate_annotation_row(row)
            merged.append(row)
            continue
        row["annotations"] = entries
        if len(entries) == 1:
            e = entries[0]
            row.update({
                "annotation": dict(e["annotation"]),
                "annotator_id": e["annotator_id"],
                "annotation_timestamp": e["annotation_timestamp"],
                "annotation_status": "ANNOTATED_SINGLE",
                "disagreement_status": "NOT_ASSESSED",
                "adjudication_status": "NOT_STARTED",
            })
        else:
            norms = {tuple(e["annotation"][k] for k in ANNOTATION_BOOL_FIELDS) for e in entries}
            if len(norms) == 1:
                row.update({
                    "annotation": dict(entries[0]["annotation"]),
                    "annotator_id": None,
                    "annotation_timestamp": None,
                    "annotation_status": "ANNOTATED_INDEPENDENT",
                    "disagreement_status": "AGREED",
                    "adjudication_status": "NOT_REQUIRED",
                })
            else:
                row.update({
                    "annotation": None,
                    "annotator_id": None,
                    "annotation_timestamp": None,
                    "annotation_status": "ADJUDICATION_PENDING",
                    "disagreement_status": "ADJUDICATION_REQUIRED",
                    "adjudication_status": "PENDING",
                })
        validate_annotation_row(row)
        merged.append(row)
    return merged


def adjudicate_annotations(
    merged_rows: Sequence[Mapping[str, Any]],
    adjudication_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Apply independent adjudication to ADJUDICATION_PENDING prompts only."""
    rows: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for row in merged_rows:
        validate_annotation_row(row)
        pid = row["prompt_id"]
        if pid in by_id:
            raise ProtocolError("EOS_ADJUDICATION_INVALID", f"duplicate prompt_id {pid!r}")
        cp = dict(row)
        rows.append(cp)
        by_id[pid] = cp
    eligible = {
        pid for pid, r in by_id.items()
        if r.get("annotation_status") == "ADJUDICATION_PENDING"
        and r.get("disagreement_status") == "ADJUDICATION_REQUIRED"
        and r.get("adjudication_status") == "PENDING"
    }
    adj_by_prompt: Dict[str, Dict[str, Any]] = {}
    for adj in adjudication_rows:
        if not isinstance(adj, dict):
            raise ProtocolError("EOS_ADJUDICATION_INVALID", "adjudication row must be object")
        pid = adj.get("prompt_id")
        if not isinstance(pid, str) or pid not in by_id:
            raise ProtocolError("EOS_ADJUDICATION_UNKNOWN_PROMPT", f"unknown prompt_id {pid!r}")
        if pid in adj_by_prompt:
            raise ProtocolError("EOS_ADJUDICATION_DUPLICATE", f"duplicate adjudication for {pid!r}")
        if pid not in eligible:
            raise ProtocolError(
                "EOS_ADJUDICATION_NOT_PENDING",
                f"prompt {pid!r} is not awaiting adjudication",
            )
        adj_id = adj.get("adjudicator_id")
        if not isinstance(adj_id, str) or not adj_id.strip():
            raise ProtocolError("EOS_ADJUDICATION_INVALID", f"{pid}: adjudicator_id required")
        ts = adj.get("adjudication_timestamp")
        if not _valid_timestamp(ts):
            raise ProtocolError("EOS_ADJUDICATION_INVALID", f"{pid}: ISO-8601 adjudication_timestamp required")
        ann = _validate_bool_annotation(adj.get("annotation"))
        ev = _validate_annotations_evidence(by_id[pid].get("annotations"), min_count=2)
        if adj_id in {e["annotator_id"] for e in ev}:
            raise ProtocolError(
                "EOS_ADJUDICATOR_CONFLICT",
                f"{pid}: adjudicator {adj_id!r} already annotated this prompt",
            )
        evidence: Dict[str, Any] = {
            "adjudicator_id": adj_id,
            "adjudication_timestamp": ts,
            "annotation": ann,
        }
        if isinstance(adj.get("notes"), str):
            evidence["notes"] = adj["notes"]
        adj_by_prompt[pid] = evidence
    applied: List[str] = []
    for pid, evidence in adj_by_prompt.items():
        row = by_id[pid]
        row.update({
            "annotation": dict(evidence["annotation"]),
            "annotator_id": evidence["adjudicator_id"],
            "annotation_timestamp": evidence["adjudication_timestamp"],
            "annotation_status": "ADJUDICATED",
            "disagreement_status": "RESOLVED_BY_ADJUDICATION",
            "adjudication_status": "RESOLVED",
            "adjudication": evidence,
        })
        validate_annotation_row(row)
        applied.append(pid)
    pending = sorted(
        pid for pid, r in by_id.items()
        if r.get("annotation_status") == "ADJUDICATION_PENDING"
    )
    return {
        "rows": rows,
        "adjudicated_prompt_ids": sorted(applied),
        "remaining_pending_prompt_ids": pending,
    }


def descriptive_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Descriptive EOS annotation stats; never invents thresholds or PASS."""
    validated = [validate_annotation_row(r) for r in rows]
    seen_pids: set = set()
    for r in validated:
        pid = r["prompt_id"]
        if pid in seen_pids:
            raise ProtocolError("EOS_DUPLICATE_PROMPT", f"duplicate prompt_id {pid!r} in rows")
        seen_pids.add(pid)
    status_counts: Counter = Counter()
    final_counts = {k: {"true": 0, "false": 0, "null": 0} for k in ANNOTATION_BOOL_FIELDS}
    individual_counts = {k: {"true": 0, "false": 0} for k in ANNOTATION_BOOL_FIELDS}
    by_lang: Dict[str, Dict[str, int]] = {"ru": {"prompts": 0, "annotated": 0, "pending_adjudication": 0},
                                          "en": {"prompts": 0, "annotated": 0, "pending_adjudication": 0}}
    by_dim: Dict[str, Dict[str, int]] = {}
    individual_total = 0
    for r in validated:
        status = r.get("annotation_status", "NEEDS_HUMAN_ANNOTATION")
        status_counts[status] += 1
        lang = r["language"]
        dim = r["dimension"]
        by_lang[lang]["prompts"] += 1
        de = by_dim.setdefault(dim, {"prompts": 0, "annotated": 0, "pending_adjudication": 0})
        de["prompts"] += 1
        ev = r.get("annotations")
        if isinstance(ev, list):
            evidence = _validate_annotations_evidence(ev, min_count=1)
            individual_total += len(evidence)
            for e in evidence:
                for k in ANNOTATION_BOOL_FIELDS:
                    individual_counts[k]["true" if e["annotation"][k] else "false"] += 1
        elif r.get("annotation") is not None:
            individual_total += 1
            ann = _validate_bool_annotation(r["annotation"])
            for k in ANNOTATION_BOOL_FIELDS:
                individual_counts[k]["true" if ann[k] else "false"] += 1
        ann = r.get("annotation")
        if ann is not None:
            norm = _validate_bool_annotation(ann)
            by_lang[lang]["annotated"] += 1
            de["annotated"] += 1
            for k in ANNOTATION_BOOL_FIELDS:
                final_counts[k]["true" if norm[k] else "false"] += 1
        else:
            for k in ANNOTATION_BOOL_FIELDS:
                final_counts[k]["null"] += 1
        if status == "ADJUDICATION_PENDING":
            by_lang[lang]["pending_adjudication"] += 1
            de["pending_adjudication"] += 1
    return {
        "schema": "techcore.eval_v3.eos_annotation_stats.v1",
        "status": "DESCRIPTIVE_ONLY_NEEDS_OWNER_TH-02",
        "threshold_status": "NEEDS_OWNER_TH-02",
        "thresholds": None,
        "evaluation_pass_claimed": False,
        "prompts_total": len(validated),
        "status_counts": dict(sorted(status_counts.items())),
        "annotated_prompts": sum(1 for r in validated if r.get("annotation") is not None),
        "pending_adjudication_prompts": status_counts.get("ADJUDICATION_PENDING", 0),
        "individual_annotations_total": individual_total,
        "final_annotation_field_counts": {
            k: {"true": v["true"], "false": v["false"], "not_final_or_missing": v["null"]}
            for k, v in final_counts.items()
        },
        "individual_annotation_field_counts": individual_counts,
        "by_language": by_lang,
        "by_dimension": dict(sorted(by_dim.items())),
        "note": (
            "Descriptive counts of real annotations only. No EOS pass thresholds, "
            "agreement thresholds or overall PASS are defined; TH-02 remains NEEDS_OWNER."
        ),
    }


def _subcommand_main(argv: Sequence[str]) -> int:
    cmd = argv[0]
    rest = list(argv[1:])
    ap = argparse.ArgumentParser(prog=f"eos_annotation {cmd}")
    if cmd == "build-package":
        ap.add_argument("--suite", default=str(Path(__file__).resolve().parent / "suites" / "eos_decoding_v3.jsonl"))
        ap.add_argument("--template", default=None, help="optional existing template JSONL")
        ap.add_argument("--generations", default=None, help="optional JSONL with model responses keyed by task_id/prompt_id/id")
        ap.add_argument("--salt", required=True, help="blinding salt (keep with key, not with annotators)")
        ap.add_argument("--created-utc", default=None)
        ap.add_argument("--out-package", required=True)
        ap.add_argument("--out-key", required=True)
        args = ap.parse_args(rest)
        tasks, _ = load_suite(args.suite)
        template_rows = load_template(args.template) if args.template else None
        generations = None
        if args.generations:
            generations = _read_jsonl_strict(
                args.generations, missing_code="EOS_GENERATIONS_MISSING",
                invalid_code="EOS_GENERATIONS_INVALID", what="generations file",
            )
        summary = write_blinded_package(
            tasks, out_package=args.out_package, out_key=args.out_key,
            template_rows=template_rows, generations=generations,
            salt=args.salt, created_utc=args.created_utc,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if cmd == "import":
        ap.add_argument("--package", required=True)
        ap.add_argument("--key", required=True)
        ap.add_argument("--annotations", nargs="+", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        rows = import_annotations(args.package, args.key, args.annotations, out_path=args.out)
        print(json.dumps({
            "status": "IMPORTED_SINGLE_ANNOTATIONS",
            "rows": len(rows),
            "prompts": len({r["prompt_id"] for r in rows}),
            "annotators": sorted({r["annotator_id"] for r in rows}),
            "out": str(args.out),
            "note": "Imported rows are single-annotator claims; agreement/adjudication requires merge/adjudicate.",
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "merge":
        ap.add_argument("--template", default=str(Path(__file__).resolve().parent / "eos_annotation_template.jsonl"))
        ap.add_argument("--annotations", nargs="+", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        template = load_template(args.template)
        records: List[Dict[str, Any]] = []
        for p in args.annotations:
            records.extend(_read_jsonl_strict(
                p, missing_code="EOS_MERGE_INPUT_MISSING",
                invalid_code="EOS_MERGE_INPUT_INVALID", what="imported annotations file",
            ))
        merged = merge_annotations(template, records)
        _write_jsonl(Path(args.out), merged)
        summary = descriptive_stats(merged)
        print(json.dumps({
            "status": "MERGED",
            "rows": len(merged),
            "annotated_prompts": summary["annotated_prompts"],
            "pending_adjudication_prompts": summary["pending_adjudication_prompts"],
            "out": str(args.out),
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "adjudicate":
        ap.add_argument("--merged", required=True)
        ap.add_argument("--adjudications", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        merged = _read_jsonl_strict(
            args.merged, missing_code="EOS_MERGE_MISSING",
            invalid_code="EOS_MERGE_INVALID", what="merged annotations file",
        )
        adjudications = _read_jsonl_strict(
            args.adjudications, missing_code="EOS_ADJUDICATION_MISSING",
            invalid_code="EOS_ADJUDICATION_INVALID", what="adjudications file",
        )
        result = adjudicate_annotations(merged, adjudications)
        _write_jsonl(Path(args.out), result["rows"])
        print(json.dumps({
            "status": "ADJUDICATION_APPLIED",
            "adjudicated": len(result["adjudicated_prompt_ids"]),
            "remaining_pending": len(result["remaining_pending_prompt_ids"]),
            "out": str(args.out),
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "stats":
        ap.add_argument("--rows", default=str(Path(__file__).resolve().parent / "eos_annotation_template.jsonl"))
        ap.add_argument("--json", action="store_true")
        args = ap.parse_args(rest)
        rows = load_template(args.rows)
        stats = descriptive_stats(rows)
        if args.json:
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        else:
            print(
                f"prompts={stats['prompts_total']} annotated={stats['annotated_prompts']} "
                f"pending_adjudication={stats['pending_adjudication_prompts']} status={stats['status']}"
            )
        return 0
    if cmd == "readiness":
        ap.add_argument("--rows", default=str(Path(__file__).resolve().parent / "eos_annotation_template.jsonl"))
        ap.add_argument("--json", action="store_true")
        args = ap.parse_args(rest)
        rows = load_template(args.rows)
        summary = readiness_summary(rows)
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(f"status={summary['status']} annotated={summary['annotated_rows']}/{summary['total_prompt_slots']}")
        return 0
    ap.error(f"unknown subcommand {cmd!r}")
    return 2


_SUBCOMMANDS = ("build-package", "import", "merge", "adjudicate", "stats", "readiness")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in _SUBCOMMANDS:
        return _subcommand_main(args_list)
    ap = argparse.ArgumentParser(description="Build/validate TH-02 EOS manual annotation template")
    ap.add_argument("--suite", default=str(Path(__file__).resolve().parent / "suites" / "eos_decoding_v3.jsonl"))
    ap.add_argument("--out-template", default=str(Path(__file__).resolve().parent / "eos_annotation_template.jsonl"))
    ap.add_argument("--json", action="store_true", help="print readiness JSON")
    args = ap.parse_args(args_list)
    tasks, _sha = load_suite(args.suite)
    rows = build_template(tasks)
    out = Path(args.out_template)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    summary = readiness_summary(rows)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"wrote {out}: rows={len(rows)} status={summary['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
