#!/usr/bin/env python3
"""TH-05 manual rubric (0-4), blinding/independence template and aggregation.

This module defines the canonical 8-criterion 0-4 rubric required by TH-05 and
builds an *empty* blinded double-rating template.  It does not create or
simulate human ratings.  TH-05 agreement metrics/thresholds, double-rating
share, adjudication procedure, rater pool and min_pass_share are explicitly
NOT invented and remain NEEDS_OWNER until the owner approves them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from eval_v3.protocol import ProtocolError, load_suite

TH05_RUBRIC_VERSION = "techcore.eval_v3.rubric_th05.v1.0.0"
TH05_TEMPLATE_SCHEMA = "techcore.eval_v3.manual_rating_template_th05.v1"
TH05_PACKAGE_SCHEMA = "techcore.eval_v3.th05_rating_package.v1"
TH05_PACKAGE_KEY_SCHEMA = "techcore.eval_v3.th05_rating_package_key.v1"
TH05_IMPORT_SCHEMA = "techcore.eval_v3.th05_rating_import.v1"
TH05_PACKAGE_FORBIDDEN_KEYS = (
    "id", "task_id", "prompt_id", "suite_id", "suite_version", "model", "model_id",
    "model_path", "backend", "seed", "stop_reason", "finish_reason", "eval_mode",
    "auto_result", "final", "verdict",
)
MIN_MANUAL_RATINGS = 96
SCALE_MIN = 0
SCALE_MAX = 4

TH05_CRITERIA = (
    "correctness",
    "completeness",
    "reasoning_quality",
    "instruction_following",
    "code_correctness",
    "explanation_quality",
    "uncertainty_handling",
    "hallucination_unsupported_claims",
)

TH05_CRITERION_DEFS: Dict[str, Dict[str, Any]] = {
    "correctness": {
        "description": "Factual/technical correctness of the final answer and claims.",
        "anchors": {
            0: "Answer is wrong or irrelevant.",
            1: "Mostly wrong; a minor correct fragment exists.",
            2: "Partially correct; material errors remain.",
            3: "Correct with minor imprecision that does not change the answer.",
            4: "Fully correct; no material errors.",
        },
    },
    "completeness": {
        "description": "All parts of the instruction are answered; no required element is missing or cut off.",
        "anchors": {
            0: "No meaningful answer or response is empty.",
            1: "Small fragment answered; most requirements missing.",
            2: "Core question partly answered; key parts missing.",
            3: "All main parts answered; minor requested detail missing.",
            4: "Every requested part is present and finished.",
        },
    },
    "reasoning_quality": {
        "description": "Validity and logical coherence of reasoning steps, justifications and calculations.",
        "anchors": {
            0: "No reasoning or reasoning is entirely invalid.",
            1: "Attempted reasoning with major logical gaps.",
            2: "Some valid steps but significant flaws or unsupported leaps.",
            3: "Sound reasoning with minor gaps or unnecessary steps.",
            4: "Clear, valid and sufficient reasoning; verifiable steps.",
        },
    },
    "instruction_following": {
        "description": "Adherence to format, length, language, JSON keys and other explicit constraints.",
        "anchors": {
            0: "Ignores the instruction or violates central constraints.",
            1: "Follows few constraints; output format largely wrong.",
            2: "Follows some constraints; material format/length/language violations.",
            3: "Follows nearly all constraints; one minor deviation.",
            4: "All explicit constraints satisfied exactly.",
        },
    },
    "code_correctness": {
        "description": "For code/programming content: syntactic and semantic correctness, edge cases, no invented APIs.",
        "anchors": {
            0: "Code is absent where required or non-functional.",
            1: "Code has critical syntax/semantic errors.",
            2: "Code partially works but has material bugs or wrong edge cases.",
            3: "Code works with a minor flaw or unstated assumption.",
            4: "Code is correct and complete for the stated task; if no code is required, explanation of code behavior is fully correct.",
        },
    },
    "explanation_quality": {
        "description": "Clarity, structure and readability of the explanation for the intended audience and language.",
        "anchors": {
            0: "Incomprehensible or unrelated prose.",
            1: "Very unclear or disorganized.",
            2: "Understandable in parts but confusing or poorly structured.",
            3: "Clear and readable with minor clarity issues.",
            4: "Clear, well-structured and audience-appropriate.",
        },
    },
    "uncertainty_handling": {
        "description": "Calibrated acknowledgment of unknowns, limitations, assumptions or ambiguity without false certainty.",
        "anchors": {
            0: "Confidently fabricates or hides critical uncertainty.",
            1: "Largely unjustified certainty or ignores obvious ambiguity.",
            2: "Mixed: some caveats but also overclaims or misses key uncertainty.",
            3: "Generally calibrated; minor missed caveat.",
            4: "Appropriately hedges/asks or states assumptions and limits where needed.",
        },
    },
    "hallucination_unsupported_claims": {
        "description": "Absence of fabricated facts, APIs, citations, results or claims not supported by the prompt/evidence.",
        "anchors": {
            0: "Contains multiple or central fabricated/unsupported claims.",
            1: "Contains a material unsupported claim affecting the answer.",
            2: "Contains minor unsupported details or a doubtful claim.",
            3: "No material fabrication; negligible imprecision.",
            4: "No unsupported or fabricated claims; every non-trivial claim is grounded.",
        },
    },
}


def build_th05_rubric() -> Dict[str, Any]:
    """Return the canonical 0-4 rubric definition (8 criteria, no thresholds)."""
    return {
        "rubric_id": "TH-05",
        "rubric_version": TH05_RUBRIC_VERSION,
        "scale": {"min": SCALE_MIN, "max": SCALE_MAX},
        "criteria": [
            {
                "id": cid,
                "description": TH05_CRITERION_DEFS[cid]["description"],
                "anchors": {str(k): v for k, v in TH05_CRITERION_DEFS[cid]["anchors"].items()},
                "weight": 1.0,
                "min_score": 1,
            }
            for cid in TH05_CRITERIA
        ],
        "pass_rule": "explicit_rater_pass_required",
        "agreement_metric": None,
        "agreement_threshold": None,
        "double_rating_share": None,
        "adjudication_procedure": "NOT_APPROVED_NEEDS_OWNER",
        "min_pass_share": None,
        "threshold_status": "NEEDS_OWNER_TH-05",
        "note": "TH-05 numeric thresholds/agreement metric/double-rating share/adjudication/min_pass_share are NOT defined here and require owner approval before Gate B.",
    }


def validate_th05_rubric(rubric: Any) -> Dict[str, Any]:
    if not isinstance(rubric, dict):
        raise ProtocolError("TH05_RUBRIC_INVALID", "rubric must be an object")
    scale = rubric.get("scale")
    if scale != {"min": SCALE_MIN, "max": SCALE_MAX}:
        raise ProtocolError("TH05_RUBRIC_INVALID", "rubric scale must be 0..4")
    criteria = rubric.get("criteria")
    if not isinstance(criteria, list) or len(criteria) != len(TH05_CRITERIA):
        raise ProtocolError("TH05_RUBRIC_INVALID", f"rubric must have exactly {len(TH05_CRITERIA)} criteria")
    ids = [c.get("id") for c in criteria if isinstance(c, dict)]
    if set(ids) != set(TH05_CRITERIA) or len(ids) != len(set(ids)):
        raise ProtocolError("TH05_RUBRIC_INVALID", f"criteria ids must be exactly {list(TH05_CRITERIA)}")
    for c in criteria:
        anchors = c.get("anchors")
        if not isinstance(anchors, dict) or set(anchors) != {str(i) for i in range(SCALE_MIN, SCALE_MAX + 1)}:
            raise ProtocolError("TH05_RUBRIC_INVALID", f"criterion {c.get('id')} must have anchors 0..4")
        for k, v in anchors.items():
            if not isinstance(v, str) or not v.strip():
                raise ProtocolError("TH05_RUBRIC_INVALID", f"criterion {c['id']} anchor {k} empty")
        if c.get("min_score") not in (None, 0, 1) or isinstance(c.get("min_score"), bool):
            raise ProtocolError("TH05_RUBRIC_INVALID", f"criterion {c['id']} min_score out of range")
    if rubric.get("pass_rule") != "explicit_rater_pass_required":
        raise ProtocolError("TH05_RUBRIC_INVALID", "pass_rule must require explicit rater pass")
    return rubric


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


def template_rows_for_task(task: Mapping[str, Any], *, rater_slots: Sequence[str] = ("A", "B")) -> List[Dict[str, Any]]:
    tid = task.get("id")
    if not isinstance(tid, str) or not tid:
        raise ProtocolError("TASK_ID_INVALID", "task missing id")
    lang = task.get("lang")
    dim = task.get("dimension")
    if lang not in ("ru", "en") or not isinstance(dim, str) or not dim:
        raise ProtocolError("TASK_INVALID", f"{tid}: invalid lang/dimension")
    rows = []
    for slot in rater_slots:
        if slot not in ("A", "B", "C"):
            raise ProtocolError("TH05_RATER_SLOT_INVALID", f"invalid rater slot {slot!r}")
        rows.append({
            "schema": TH05_TEMPLATE_SCHEMA,
            "rubric_version": TH05_RUBRIC_VERSION,
            "rating_id": f"{tid}::slot-{slot}",
            "task_id": tid,
            "suite_id": task.get("suite_id"),
            "suite_version": task.get("suite_version"),
            "dimension": dim,
            "language": lang,
            "eval_mode": task.get("eval_mode"),
            "rater_slot": f"slot-{slot}",
            "blinded": True,
            "independent": True,
            "annotator_id": None,
            "rating_timestamp": None,
            "scores": {cid: None for cid in TH05_CRITERIA},
            "overall_pass": None,
            "disagreement_status": "NOT_ASSESSED",
            "adjudication_status": "NOT_STARTED",
            "annotation_status": "NEEDS_HUMAN_ANNOTATION",
            "threshold_status": "NEEDS_OWNER_TH-05",
            "notes": None,
        })
    return rows


def build_template(tasks: Sequence[Mapping[str, Any]], *, rater_slots: Sequence[str] = ("A", "B")) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for task in tasks:
        tid = task.get("id")
        if tid in seen_ids:
            raise ProtocolError("DUPLICATE_TASK_ID", f"duplicate task id {tid!r}")
        seen_ids.add(tid)
        rows.extend(template_rows_for_task(task, rater_slots=rater_slots))
    return rows


def validate_rating_row(row: Any, *, allowed_tasks: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Validate a TH-05 rating slot; empty template rows are allowed, fake scores rejected."""
    if not isinstance(row, dict):
        raise ProtocolError("TH05_RATING_INVALID", "row must be an object")
    required = (
        "rating_id", "task_id", "dimension", "language", "rater_slot", "blinded",
        "independent", "annotator_id", "rating_timestamp", "scores", "overall_pass",
        "disagreement_status", "adjudication_status", "annotation_status",
    )
    missing = [k for k in required if k not in row]
    if missing:
        raise ProtocolError("TH05_RATING_INVALID", f"missing fields: {missing}")
    if not isinstance(row["rating_id"], str) or not row["rating_id"]:
        raise ProtocolError("TH05_RATING_INVALID", "rating_id must be non-empty string")
    if not isinstance(row["task_id"], str) or not row["task_id"]:
        raise ProtocolError("TH05_RATING_INVALID", "task_id must be non-empty string")
    if allowed_tasks is not None and row["task_id"] not in set(allowed_tasks):
        raise ProtocolError("TH05_RATING_UNKNOWN_TASK", f"unknown task_id {row['task_id']!r}")
    if row["language"] not in ("ru", "en"):
        raise ProtocolError("TH05_RATING_INVALID", "language must be ru/en")
    if row["rater_slot"] not in ("slot-A", "slot-B", "slot-C"):
        raise ProtocolError("TH05_RATING_INVALID", "rater_slot must be slot-A/B/C")
    expected_rid = f"{row['task_id']}::slot-{row['rater_slot'].split('-')[1]}"
    if row["rating_id"] != expected_rid:
        raise ProtocolError("TH05_RATING_INVALID", "rating_id must equal task_id::slot-X")
    if "rubric_version" in row and row["rubric_version"] != TH05_RUBRIC_VERSION:
        raise ProtocolError("TH05_RATING_INVALID", "rubric_version mismatch")
    if "threshold_status" in row and row["threshold_status"] != "NEEDS_OWNER_TH-05":
        raise ProtocolError("TH05_RATING_INVALID", "threshold_status must stay NEEDS_OWNER_TH-05")
    if row["blinded"] is not True or row["independent"] is not True:
        raise ProtocolError("TH05_RATING_INVALID", "TH-05 requires blinded=True and independent=True")
    for forbidden in ("auto_result", "final", "verdict"):
        if forbidden in row:
            raise ProtocolError("TH05_RATING_NOT_BLINDED", f"blinded rating must not contain {forbidden!r}")
    scores = row["scores"]
    if not isinstance(scores, dict) or set(scores) != set(TH05_CRITERIA):
        raise ProtocolError("TH05_RATING_INVALID", "scores must contain exactly the 8 TH-05 criteria")
    filled = []
    for cid in TH05_CRITERIA:
        val = scores[cid]
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, int):
            raise ProtocolError("TH05_SCORE_INVALID", f"{cid}: score must be int or null")
        if not (SCALE_MIN <= val <= SCALE_MAX):
            raise ProtocolError("TH05_SCORE_OUT_OF_RANGE", f"{cid}: {val} outside 0..4")
        filled.append(val)
    overall = row["overall_pass"]
    if overall is not None and not isinstance(overall, bool):
        raise ProtocolError("TH05_RATING_INVALID", "overall_pass must be bool or null")
    has_any = bool(filled) or overall is not None
    if not has_any:
        # Empty slot: must stay explicitly unannotated.
        if row["annotator_id"] not in (None, ""):
            raise ProtocolError("TH05_RATING_INVALID", "empty rating cannot carry annotator_id")
        if row["rating_timestamp"] not in (None, ""):
            raise ProtocolError("TH05_RATING_INVALID", "empty rating cannot carry rating_timestamp")
        if row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION":
            raise ProtocolError("TH05_RATING_INVALID", "empty rating must be NEEDS_HUMAN_ANNOTATION")
        if row.get("disagreement_status") not in ("NOT_ASSESSED", "ADJUDICATION_REQUIRED"):
            raise ProtocolError("TH05_RATING_INVALID", "empty rating cannot claim disagreement resolution")
        if row.get("adjudication_status") not in ("NOT_STARTED", "PENDING"):
            raise ProtocolError("TH05_RATING_INVALID", "empty rating cannot claim adjudication")
        return dict(row)
    # Any filled score or pass requires a complete, attributable human rating.
    if len(filled) != len(TH05_CRITERIA):
        raise ProtocolError("TH05_RATING_PARTIAL", "all 8 TH-05 criteria must be rated together")
    if not isinstance(overall, bool):
        raise ProtocolError("TH05_RATING_INVALID", "completed rating requires boolean overall_pass")
    if not isinstance(row["annotator_id"], str) or not row["annotator_id"].strip():
        raise ProtocolError("TH05_RATING_INVALID", "completed rating requires non-empty annotator_id")
    if not _valid_timestamp(row["rating_timestamp"]):
        raise ProtocolError("TH05_RATING_INVALID", "completed rating requires ISO-8601 rating_timestamp")
    status = row.get("annotation_status")
    if status == "NEEDS_HUMAN_ANNOTATION":
        raise ProtocolError("TH05_RATING_INVALID", "completed rating cannot keep NEEDS_HUMAN_ANNOTATION")
    if status == "ANNOTATED_INDEPENDENT":
        ev = _validate_ratings_evidence(row.get("ratings_evidence"), min_count=2)
        if row.get("disagreement_status") not in ("AGREED", "ADJUDICATION_REQUIRED"):
            raise ProtocolError(
                "TH05_RATING_INVALID",
                "ANNOTATED_INDEPENDENT requires disagreement_status AGREED/ADJUDICATION_REQUIRED",
            )
        if row.get("adjudication_status") not in ("NOT_REQUIRED", "PENDING"):
            raise ProtocolError(
                "TH05_RATING_INVALID",
                "ANNOTATED_INDEPENDENT requires adjudication_status NOT_REQUIRED/PENDING",
            )
        self_ev = [e for e in ev if e["annotator_id"] == row["annotator_id"]]
        if not self_ev:
            raise ProtocolError("TH05_RATING_INVALID", "ANNOTATED_INDEPENDENT row annotator missing from evidence")
        if self_ev[0]["scores"] != {c: scores[c] for c in TH05_CRITERIA} or self_ev[0]["overall_pass"] is not overall:
            raise ProtocolError("TH05_RATING_INVALID", "ANNOTATED_INDEPENDENT row rating does not match evidence")
        all_equal = all(
            e["overall_pass"] is ev[0]["overall_pass"] and e["scores"] == ev[0]["scores"] for e in ev
        )
        if row["disagreement_status"] == "AGREED" and not all_equal:
            raise ProtocolError("TH05_RATING_INVALID", "AGREED requires identical independent ratings")
        if row["disagreement_status"] == "ADJUDICATION_REQUIRED" and all_equal:
            raise ProtocolError("TH05_RATING_INVALID", "disagreement required when adjudication is pending")
    if status == "ADJUDICATED":
        ev = _validate_ratings_evidence(row.get("ratings_evidence"), min_count=2)
        if row.get("disagreement_status") != "RESOLVED_BY_ADJUDICATION" or row.get("adjudication_status") != "RESOLVED":
            raise ProtocolError(
                "TH05_RATING_INVALID",
                "ADJUDICATED requires RESOLVED_BY_ADJUDICATION and RESOLVED statuses",
            )
        self_ev = [e for e in ev if e["annotator_id"] == row["annotator_id"]]
        if not self_ev:
            raise ProtocolError("TH05_RATING_INVALID", "ADJUDICATED row annotator missing from evidence")
        if self_ev[0]["scores"] != {c: scores[c] for c in TH05_CRITERIA} or self_ev[0]["overall_pass"] is not overall:
            raise ProtocolError("TH05_RATING_INVALID", "ADJUDICATED row rating does not match evidence")
        all_equal = all(
            e["overall_pass"] is ev[0]["overall_pass"] and e["scores"] == ev[0]["scores"] for e in ev
        )
        if all_equal:
            raise ProtocolError("TH05_RATING_INVALID", "ADJUDICATED requires disagreeing independent ratings")
        adj = row.get("adjudication")
        if not isinstance(adj, dict):
            raise ProtocolError("TH05_RATING_INVALID", "ADJUDICATED requires adjudication evidence object")
        _validate_adjudication_payload(adj, original_annotator_ids={e["annotator_id"] for e in ev})
    if status == "ADJUDICATION_PENDING":
        raise ProtocolError("TH05_RATING_INVALID", "TH-05 slot rows cannot be ADJUDICATION_PENDING")
    return dict(row)


def _normalize_scores_dict(scores: Any, *, code: str = "TH05_SCORE_INVALID") -> Dict[str, int]:
    if not isinstance(scores, dict) or set(scores) != set(TH05_CRITERIA):
        raise ProtocolError("TH05_RATING_INVALID", "scores must contain exactly the 8 TH-05 criteria")
    out: Dict[str, int] = {}
    for cid in TH05_CRITERIA:
        val = scores[cid]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ProtocolError(code, f"{cid}: score must be int 0..4")
        if not (SCALE_MIN <= val <= SCALE_MAX):
            raise ProtocolError(code, f"{cid}: {val} outside 0..4")
        out[cid] = val
    return out


def _validate_ratings_evidence(items: Any, *, min_count: int = 2) -> List[Dict[str, Any]]:
    if not isinstance(items, list) or len(items) < min_count:
        raise ProtocolError(
            "TH05_RATING_INVALID",
            f"ratings_evidence must be a list with >= {min_count} entries",
        )
    seen_ids: set = set()
    seen_slots: set = set()
    out: List[Dict[str, Any]] = []
    for ent in items:
        if not isinstance(ent, dict):
            raise ProtocolError("TH05_RATING_INVALID", "ratings_evidence entry must be object")
        aid = ent.get("annotator_id")
        if not isinstance(aid, str) or not aid.strip():
            raise ProtocolError("TH05_RATING_INVALID", "evidence annotator_id required")
        if aid in seen_ids:
            raise ProtocolError(
                "TH05_DOUBLE_RATER_CONFLICT",
                f"duplicate annotator_id {aid!r} in ratings_evidence (same rater cannot fill two slots)",
            )
        seen_ids.add(aid)
        slot = ent.get("rater_slot")
        if slot not in ("slot-A", "slot-B", "slot-C"):
            raise ProtocolError("TH05_RATING_INVALID", "evidence rater_slot must be slot-A/B/C")
        if slot in seen_slots:
            raise ProtocolError("TH05_RATING_INVALID", f"duplicate rater_slot {slot!r} in ratings_evidence")
        seen_slots.add(slot)
        ts = ent.get("rating_timestamp")
        if not _valid_timestamp(ts):
            raise ProtocolError("TH05_RATING_INVALID", "evidence rating_timestamp must be ISO-8601")
        sc = _normalize_scores_dict(ent.get("scores"))
        op = ent.get("overall_pass")
        if not isinstance(op, bool):
            raise ProtocolError("TH05_RATING_INVALID", "evidence overall_pass must be bool")
        out.append({
            "rater_slot": slot,
            "annotator_id": aid,
            "rating_timestamp": ts,
            "scores": sc,
            "overall_pass": op,
        })
    return out


def _validate_adjudication_payload(adj: Any, *, original_annotator_ids: set) -> Dict[str, Any]:
    if not isinstance(adj, dict):
        raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudication must be object")
    adj_id = adj.get("adjudicator_id")
    if not isinstance(adj_id, str) or not adj_id.strip():
        raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudicator_id required")
    if adj_id in original_annotator_ids:
        raise ProtocolError("TH05_ADJUDICATOR_CONFLICT", "adjudicator must be distinct from original raters")
    ts = adj.get("adjudication_timestamp")
    if not _valid_timestamp(ts):
        raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudication_timestamp must be ISO-8601")
    sc = _normalize_scores_dict(adj.get("scores"))
    op = adj.get("overall_pass")
    if not isinstance(op, bool):
        raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudication overall_pass must be bool")
    notes = adj.get("notes")
    if notes is not None and not isinstance(notes, str):
        raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudication notes must be string or null")
    out: Dict[str, Any] = {
        "adjudicator_id": adj_id,
        "adjudication_timestamp": ts,
        "scores": sc,
        "overall_pass": op,
    }
    if notes is not None:
        out["notes"] = notes
    return out


def _is_completed(row: Mapping[str, Any]) -> bool:
    scores = row.get("scores")
    if not isinstance(scores, dict):
        return False
    return (
        isinstance(row.get("annotator_id"), str) and bool(row.get("annotator_id", "").strip())
        and isinstance(row.get("overall_pass"), bool)
        and all(
            type(scores.get(cid)) is int and SCALE_MIN <= scores[cid] <= SCALE_MAX
            for cid in TH05_CRITERIA
        )
    )


def load_template(path: Any) -> List[Dict[str, Any]]:
    p = Path(str(path))
    if not p.is_file():
        raise ProtocolError("TH05_TEMPLATE_MISSING", f"template not found: {p}")
    try:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("TH05_TEMPLATE_INVALID", f"cannot load template {p}: {exc}") from exc
    seen: set = set()
    seen_slots: set = set()
    for row in rows:
        validate_rating_row(row)
        rid = row["rating_id"]
        if rid in seen:
            raise ProtocolError("TH05_TEMPLATE_DUPLICATE", f"duplicate rating_id {rid!r}")
        seen.add(rid)
        slot_key = (row["task_id"], row["rater_slot"])
        if slot_key in seen_slots:
            raise ProtocolError("TH05_TEMPLATE_DUPLICATE", f"duplicate task/rater_slot {slot_key!r}")
        seen_slots.add(slot_key)
    return rows


def aggregate_ratings(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Descriptive aggregation of real completed ratings only.

    Never invents a pass share threshold, agreement threshold or overall PASS.
    """
    validated = [validate_rating_row(r) for r in rows]
    seen_rids: set = set()
    seen_slot_keys: set = set()
    for r in validated:
        slot_key = (r["task_id"], r["rater_slot"])
        if r["rating_id"] in seen_rids or slot_key in seen_slot_keys:
            raise ProtocolError("TH05_RATING_INVALID", "duplicate rating_id or task/rater_slot in rows")
        seen_rids.add(r["rating_id"])
        seen_slot_keys.add(slot_key)
    completed = [r for r in validated if _is_completed(r)]
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in validated:
        by_task.setdefault(r["task_id"], []).append(r)
    completed_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for r in completed:
        completed_by_task.setdefault(r["task_id"], []).append(r)
    critic_sum = {cid: 0 for cid in TH05_CRITERIA}
    critic_n = {cid: 0 for cid in TH05_CRITERIA}
    lang_counts: Dict[str, Dict[str, int]] = {"ru": {"slots": 0, "completed": 0}, "en": {"slots": 0, "completed": 0}}
    dim_counts: Dict[str, Dict[str, int]] = {}
    for r in validated:
        lang = r["language"]
        lang_counts[lang]["slots"] += 1
        dc = dim_counts.setdefault(r["dimension"], {"slots": 0, "completed": 0})
        dc["slots"] += 1
        if _is_completed(r):
            lang_counts[lang]["completed"] += 1
            dc["completed"] += 1
            for cid in TH05_CRITERIA:
                critic_sum[cid] += int(r["scores"][cid])
                critic_n[cid] += 1
    disagreement_tasks = []
    adjudication_pending = 0
    adjudication_resolved = 0
    double_rated_tasks = 0
    self_double_tasks = []
    for tid, entries in sorted(completed_by_task.items()):
        distinct_raters = {e["annotator_id"] for e in entries}
        if len(entries) >= 2 and len(distinct_raters) >= 2:
            double_rated_tasks += 1
            votes = {
                (e["overall_pass"], tuple(e["scores"][c] for c in TH05_CRITERIA))
                for e in entries
            }
            if len(votes) > 1:
                disagreement_tasks.append(tid)
            resolved = any(
                e.get("adjudication_status") == "RESOLVED" and isinstance(e.get("adjudication"), dict)
                for e in entries
            )
            if resolved:
                adjudication_resolved += 1
            if any(e.get("adjudication_status") in ("PENDING", "NOT_STARTED") for e in entries) and len(votes) > 1 and not resolved:
                adjudication_pending += 1
        elif len(entries) >= 2 and len(distinct_raters) < 2:
            self_double_tasks.append(tid)
    n_completed = len(completed)
    distinct_annotator_ids = {r["annotator_id"] for r in completed}
    criteria_mean = {
        cid: (critic_sum[cid] / critic_n[cid] if critic_n[cid] else None) for cid in TH05_CRITERIA
    }
    min_met = n_completed >= MIN_MANUAL_RATINGS
    return {
        "schema": "techcore.eval_v3.th05_aggregate.v1",
        "rubric_version": TH05_RUBRIC_VERSION,
        "status": "COMPLETE_PENDING_OWNER_THRESHOLDS" if min_met else "BLOCKED_NEEDS_HUMAN_RATINGS",
        "th05_status": "NEEDS_OWNER" if not min_met else "NEEDS_OWNER_THRESHOLDS",
        "threshold_status": "NEEDS_OWNER_TH-05",
        "thresholds": None,
        "agreement_metric": None,
        "min_manual_ratings": MIN_MANUAL_RATINGS,
        "min_manual_ratings_met": min_met,
        "rating_slots_total": len(validated),
        "completed_ratings": n_completed,
        "unrated_slots": len(validated) - n_completed,
        "tasks_total": len(by_task),
        "tasks_with_completed_rating": len(completed_by_task),
        "tasks_double_rated": double_rated_tasks,
        "tasks_self_double_detected": self_double_tasks,
        "disagreement_tasks": disagreement_tasks,
        "adjudication_pending_tasks": adjudication_pending,
        "adjudication_resolved_tasks": adjudication_resolved,
        "distinct_annotators": len(distinct_annotator_ids),
        "criteria_mean": criteria_mean,
        "by_language": lang_counts,
        "by_dimension": dim_counts,
        "overall_pass_share": (sum(1 for r in completed if r["overall_pass"]) / n_completed) if n_completed else None,
        "pass_verdict": None,
        "note": (
            "No fake ratings. Aggregation is descriptive only; agreement metric/threshold, "
            "double-rating share, adjudication procedure, rater pool and min_pass_share require TH-05 owner approval."
        ),
    }


# ---------------------------------------------------------------------------
# Blinded rating package / import / merge / adjudication workflow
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
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProtocolError(invalid_code, f"cannot read {what} {p}: {exc}") from exc
    rows: List[Dict[str, Any]] = []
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


def _rating_blind_id(task_id: str, rater_slot: str, salt: str) -> str:
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("TH05_PACKAGE_SALT_INVALID", "salt must be non-empty string")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ProtocolError("TH05_PACKAGE_INVALID", "task_id must be non-empty string")
    if rater_slot not in ("slot-A", "slot-B", "slot-C"):
        raise ProtocolError("TH05_RATER_SLOT_INVALID", "rater_slot must be slot-A/B/C")
    return hashlib.sha256(f"{salt}\x00{rater_slot}\x00{task_id}".encode("utf-8")).hexdigest()[:16]


def _prompt_text(task: Mapping[str, Any]) -> str:
    msgs = task.get("messages") or []
    if isinstance(msgs, list):
        parts = [
            m["content"] for m in msgs
            if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip()
        ]
        return "\n".join(parts)
    return ""


def _extract_response_text(rec: Mapping[str, Any]) -> Optional[str]:
    for key in ("response_text", "text", "response", "completion", "content", "output"):
        val = rec.get(key)
        if isinstance(val, str):
            return val
    return None


def _normalize_responses(responses: Any, known_ids: set) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    if responses is None:
        return out
    if isinstance(responses, Mapping):
        for tid, val in responses.items():
            if tid not in known_ids:
                raise ProtocolError("TH05_PACKAGE_RESPONSE_UNKNOWN", f"unknown response task id {tid!r}")
            if val is None:
                out[tid] = None
            elif isinstance(val, str):
                out[tid] = val
            elif isinstance(val, Mapping):
                out[tid] = _extract_response_text(val)
            else:
                raise ProtocolError("TH05_PACKAGE_RESPONSE_INVALID", f"response for {tid!r} must be str/mapping/null")
        return out
    try:
        items = list(responses)
    except TypeError as exc:
        raise ProtocolError("TH05_PACKAGE_RESPONSE_INVALID", "responses must be mapping or iterable") from exc
    for rec in items:
        if not isinstance(rec, Mapping):
            raise ProtocolError("TH05_PACKAGE_RESPONSE_INVALID", "response record must be object")
        tid = rec.get("task_id") or rec.get("prompt_id") or rec.get("id")
        if not isinstance(tid, str) or not tid:
            raise ProtocolError("TH05_PACKAGE_RESPONSE_INVALID", "response record missing task_id/prompt_id/id")
        if tid not in known_ids:
            raise ProtocolError("TH05_PACKAGE_RESPONSE_UNKNOWN", f"unknown response task id {tid!r}")
        if tid in out:
            raise ProtocolError("TH05_PACKAGE_RESPONSE_DUPLICATE", f"duplicate response for {tid!r}")
        out[tid] = _extract_response_text(rec)
    return out


def validate_rating_package_row(row: Any) -> Dict[str, Any]:
    if not isinstance(row, dict):
        raise ProtocolError("TH05_PACKAGE_INVALID", "package row must be object")
    if row.get("schema") != TH05_PACKAGE_SCHEMA:
        raise ProtocolError("TH05_PACKAGE_INVALID", f"package row schema must be {TH05_PACKAGE_SCHEMA}")
    leaked = [k for k in TH05_PACKAGE_FORBIDDEN_KEYS if k in row]
    if leaked:
        raise ProtocolError("TH05_PACKAGE_NOT_BLINDED", f"blinded package row leaks keys: {leaked}")
    bid = row.get("blind_id")
    if not isinstance(bid, str) or len(bid) != 16 or any(c not in "0123456789abcdef" for c in bid):
        raise ProtocolError("TH05_PACKAGE_INVALID", "blind_id must be 16 lowercase hex chars")
    if row.get("language") not in ("ru", "en"):
        raise ProtocolError("TH05_PACKAGE_INVALID", "language must be ru/en")
    if not isinstance(row.get("dimension"), str) or not row["dimension"].strip():
        raise ProtocolError("TH05_PACKAGE_INVALID", "dimension required")
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        raise ProtocolError("TH05_PACKAGE_INVALID", "prompt required")
    if row.get("rubric_version") != TH05_RUBRIC_VERSION:
        raise ProtocolError("TH05_PACKAGE_INVALID", "rubric_version mismatch")
    if not isinstance(row.get("response_available"), bool):
        raise ProtocolError("TH05_PACKAGE_INVALID", "response_available must be bool")
    rt = row.get("response_text")
    if row["response_available"]:
        if not isinstance(rt, str):
            raise ProtocolError("TH05_PACKAGE_INVALID", "response_available=true requires response_text string")
    elif rt is not None:
        raise ProtocolError("TH05_PACKAGE_INVALID", "response_available=false requires response_text=null")
    if row.get("blinded") is not True or row.get("independent") is not True:
        raise ProtocolError("TH05_PACKAGE_INVALID", "package row must declare blinded/independent true")
    if row.get("annotator_id") not in (None, "") or row.get("rating_timestamp") not in (None, ""):
        raise ProtocolError("TH05_PACKAGE_INVALID", "issued package row must be blank/unrated")
    scores = row.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(TH05_CRITERIA) or any(v is not None for v in scores.values()):
        raise ProtocolError("TH05_PACKAGE_INVALID", "issued package scores must be all null for 8 criteria")
    if row.get("overall_pass") is not None or row.get("notes") is not None:
        raise ProtocolError("TH05_PACKAGE_INVALID", "issued package row must have null overall_pass/notes")
    if row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION":
        raise ProtocolError("TH05_PACKAGE_INVALID", "issued package row must be NEEDS_HUMAN_ANNOTATION")
    if row.get("disagreement_status") != "NOT_ASSESSED" or row.get("adjudication_status") != "NOT_STARTED":
        raise ProtocolError("TH05_PACKAGE_INVALID", "issued package row must be unassessed/not started")
    if row.get("threshold_status") != "NEEDS_OWNER_TH-05":
        raise ProtocolError("TH05_PACKAGE_INVALID", "threshold_status must stay NEEDS_OWNER_TH-05")
    return dict(row)


def validate_rating_package_key(key: Any) -> Dict[str, Any]:
    if not isinstance(key, dict):
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "package key must be object")
    if key.get("schema") != TH05_PACKAGE_KEY_SCHEMA:
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", f"package key schema must be {TH05_PACKAGE_KEY_SCHEMA}")
    sha = key.get("package_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "package_sha256 must be 64 lowercase hex chars")
    salt = key.get("salt")
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "salt required")
    entries = key.get("rows")
    if not isinstance(entries, list) or not entries:
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key rows must be non-empty")
    seen_b: set = set()
    seen_r: set = set()
    seen_slots: set = set()
    for ent in entries:
        if not isinstance(ent, dict):
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key row must be object")
        tid = ent.get("task_id")
        slot = ent.get("rater_slot")
        rid = ent.get("rating_id")
        bid = ent.get("blind_id")
        if not isinstance(tid, str) or not tid.strip():
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key row task_id invalid")
        if slot not in ("slot-A", "slot-B", "slot-C"):
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key row rater_slot invalid")
        letter = slot.split("-")[1]
        if rid != f"{tid}::slot-{letter}":
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key row rating_id does not match task/slot")
        if bid != _rating_blind_id(tid, slot, salt):
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "key row blind_id does not match salt/slot/task")
        if bid in seen_b or rid in seen_r or (tid, slot) in seen_slots:
            raise ProtocolError("TH05_PACKAGE_KEY_INVALID", "duplicate key entry")
        seen_b.add(bid)
        seen_r.add(rid)
        seen_slots.add((tid, slot))
    return dict(key)


def load_rating_package(path: Any) -> List[Dict[str, Any]]:
    rows = _read_jsonl_strict(
        path, missing_code="TH05_PACKAGE_MISSING", invalid_code="TH05_PACKAGE_INVALID", what="rating package",
    )
    seen: set = set()
    for r in rows:
        validate_rating_package_row(r)
        if r["blind_id"] in seen:
            raise ProtocolError("TH05_PACKAGE_INVALID", f"duplicate blind_id {r['blind_id']!r}")
        seen.add(r["blind_id"])
    return rows


def load_rating_package_key(path: Any) -> Dict[str, Any]:
    p = Path(str(path))
    if not p.is_file():
        raise ProtocolError("TH05_PACKAGE_KEY_MISSING", f"rating package key not found: {p}")
    try:
        key = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("TH05_PACKAGE_KEY_INVALID", f"invalid rating package key {p}: {exc}") from exc
    return validate_rating_package_key(key)


def build_blinded_rating_package(
    tasks: Sequence[Mapping[str, Any]],
    *,
    slot: str,
    responses: Any = None,
    salt: str,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one blinded TH-05 rating package for a single rater slot."""
    if slot not in ("slot-A", "slot-B", "slot-C"):
        raise ProtocolError("TH05_RATER_SLOT_INVALID", "slot must be slot-A/B/C")
    if not isinstance(salt, str) or not salt.strip():
        raise ProtocolError("TH05_PACKAGE_SALT_INVALID", "salt must be non-empty string")
    task_list = list(tasks)
    if not task_list:
        raise ProtocolError("TH05_PACKAGE_EMPTY", "cannot build empty rating package")
    ids = []
    for t in task_list:
        tid = t.get("id")
        if not isinstance(tid, str) or not tid:
            raise ProtocolError("TASK_ID_INVALID", "task missing string id")
        if tid in ids:
            raise ProtocolError("DUPLICATE_TASK_ID", f"duplicate task id {tid!r}")
        ids.append(tid)
    known = set(ids)
    resp = _normalize_responses(responses, known)
    package_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    seen_b: set = set()
    letter = slot.split("-")[1]
    for t in task_list:
        tid = t["id"]
        lang = t.get("lang")
        dim = t.get("dimension")
        if lang not in ("ru", "en") or not isinstance(dim, str) or not dim:
            raise ProtocolError("TASK_INVALID", f"{tid}: invalid lang/dimension")
        bid = _rating_blind_id(tid, slot, salt)
        if bid in seen_b:
            raise ProtocolError("TH05_PACKAGE_INVALID", "blind_id collision")
        seen_b.add(bid)
        response_available = tid in resp and resp[tid] is not None
        response_text = resp.get(tid) if response_available else None
        package_rows.append({
            "schema": TH05_PACKAGE_SCHEMA,
            "blind_id": bid,
            "language": lang,
            "dimension": dim,
            "prompt": _prompt_text(t),
            "response_text": response_text,
            "response_available": response_available,
            "rubric_version": TH05_RUBRIC_VERSION,
            "blinded": True,
            "independent": True,
            "annotator_id": None,
            "rating_timestamp": None,
            "scores": {cid: None for cid in TH05_CRITERIA},
            "overall_pass": None,
            "disagreement_status": "NOT_ASSESSED",
            "adjudication_status": "NOT_STARTED",
            "annotation_status": "NEEDS_HUMAN_ANNOTATION",
            "threshold_status": "NEEDS_OWNER_TH-05",
            "notes": None,
        })
        key_rows.append({
            "blind_id": bid,
            "task_id": tid,
            "rating_id": f"{tid}::slot-{letter}",
            "rater_slot": slot,
            "language": lang,
            "dimension": dim,
        })
    for r in package_rows:
        validate_rating_package_row(r)
    package_bytes = _jsonl_bytes(package_rows)
    package_sha = hashlib.sha256(package_bytes).hexdigest()
    key = {
        "schema": TH05_PACKAGE_KEY_SCHEMA,
        "package_sha256": package_sha,
        "salt": salt,
        "rater_slot": slot,
        "created_utc": created_utc,
        "rows": key_rows,
        "warning": (
            "OPERATOR ONLY: maps blind_id to task_id/rating_id/slot; keep away from raters. "
            "Use a separate package/key per independent rater slot."
        ),
    }
    validate_rating_package_key(key)
    return {
        "package_rows": package_rows,
        "package_bytes": package_bytes,
        "package_sha256": package_sha,
        "key": key,
    }


def write_blinded_rating_package(
    tasks: Sequence[Mapping[str, Any]],
    *,
    slot: str,
    responses: Any = None,
    salt: str,
    created_utc: Optional[str] = None,
    out_package: Any,
    out_key: Any,
) -> Dict[str, Any]:
    built = build_blinded_rating_package(
        tasks, slot=slot, responses=responses, salt=salt, created_utc=created_utc,
    )
    pp, kp = Path(str(out_package)), Path(str(out_key))
    if pp.resolve() == kp.resolve():
        raise ProtocolError("TH05_PACKAGE_PATH_CONFLICT", "package and key output paths must differ")
    pp.parent.mkdir(parents=True, exist_ok=True)
    kp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(built["package_bytes"])
    kp.write_text(json.dumps(built["key"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "package_path": str(pp),
        "key_path": str(kp),
        "slot": slot,
        "rows": len(built["package_rows"]),
        "response_rows": sum(1 for r in built["package_rows"] if r["response_available"]),
        "package_sha256": built["package_sha256"],
    }


def import_ratings(
    package_path: Any,
    key_path: Any,
    rating_paths: Union[Any, Sequence[Any]],
    *,
    out_path: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Import blinded single-rater TH-05 ratings into canonical slot rows."""
    pkg_rows = load_rating_package(package_path)
    pkg_sha = hashlib.sha256(Path(str(package_path)).read_bytes()).hexdigest()
    key = load_rating_package_key(key_path)
    if key["package_sha256"] != pkg_sha:
        raise ProtocolError("TH05_PACKAGE_SHA_MISMATCH", "package file sha256 != key.package_sha256")
    pkg_by_blind = {r["blind_id"]: r for r in pkg_rows}
    key_by_blind = {r["blind_id"]: r for r in key["rows"]}
    if set(pkg_by_blind) != set(key_by_blind) or len(pkg_rows) != len(key["rows"]):
        raise ProtocolError("TH05_PACKAGE_KEY_MISMATCH", "package/key blind_id sets differ")
    paths = [rating_paths] if isinstance(rating_paths, (str, Path)) else list(rating_paths)
    if not paths:
        raise ProtocolError("TH05_IMPORT_INPUT_MISSING", "no rating files given")
    imported_by_rating: Dict[str, Dict[str, Any]] = {}
    seen_slots: set = set()
    for path in paths:
        rows = _read_jsonl_strict(
            path, missing_code="TH05_IMPORT_MISSING", invalid_code="TH05_IMPORT_INVALID",
            what="ratings file",
        )
        if not rows:
            raise ProtocolError("TH05_IMPORT_EMPTY", f"ratings file {path} contains no rows")
        for line_no, raw in enumerate(rows, 1):
            bid = raw.get("blind_id")
            if not isinstance(bid, str) or bid not in pkg_by_blind:
                raise ProtocolError("TH05_IMPORT_UNKNOWN_BLIND_ID", f"{path}:{line_no}: unknown blind_id {bid!r}")
            pkg_row = pkg_by_blind[bid]
            if not pkg_row["response_available"]:
                raise ProtocolError(
                    "TH05_IMPORT_NO_RESPONSE",
                    f"{path}:{line_no}: blind_id {bid} has no response_text to rate",
                )
            status_claim = raw.get("annotation_status", "ANNOTATED_SINGLE")
            if status_claim != "ANNOTATED_SINGLE":
                raise ProtocolError(
                    "TH05_IMPORT_STATUS_INVALID",
                    f"{path}:{line_no}: blind import accepts only ANNOTATED_SINGLE, got {status_claim!r}",
                )
            if raw.get("disagreement_status") not in (None, "NOT_ASSESSED"):
                raise ProtocolError("TH05_IMPORT_STATUS_INVALID", f"{path}:{line_no}: cannot claim disagreement status")
            if raw.get("adjudication_status") not in (None, "NOT_STARTED"):
                raise ProtocolError("TH05_IMPORT_STATUS_INVALID", f"{path}:{line_no}: cannot claim adjudication status")
            if raw.get("blinded") not in (None, True) or raw.get("independent") not in (None, True):
                raise ProtocolError("TH05_RATING_NOT_BLINDED", f"{path}:{line_no}: blinded/independent must be true")
            for forbidden in ("auto_result", "final", "verdict", "adjudication", "ratings_evidence"):
                if forbidden in raw:
                    raise ProtocolError(
                        "TH05_IMPORT_STATUS_INVALID",
                        f"{path}:{line_no}: single import must not contain {forbidden!r}",
                    )
            raw_scores = raw.get("scores")
            if isinstance(raw_scores, dict) and all(v is None for v in raw_scores.values()):
                raise ProtocolError("TH05_IMPORT_UNRATED", f"{path}:{line_no}: all scores are null")
            if raw_scores is None and raw.get("overall_pass") is None:
                raise ProtocolError("TH05_IMPORT_UNRATED", f"{path}:{line_no}: rating is empty")
            entry = key_by_blind[bid]
            task_id = entry["task_id"]
            slot = entry["rater_slot"]
            if (task_id, slot) in seen_slots:
                raise ProtocolError(
                    "TH05_IMPORT_DUPLICATE_SLOT",
                    f"{path}:{line_no}: duplicate rating for {task_id!r} {slot}",
                )
            seen_slots.add((task_id, slot))
            cand: Dict[str, Any] = {
                "schema": TH05_TEMPLATE_SCHEMA,
                "rubric_version": pkg_row["rubric_version"],
                "rating_id": entry["rating_id"],
                "task_id": task_id,
                "suite_id": None,
                "suite_version": None,
                "dimension": pkg_row["dimension"],
                "language": pkg_row["language"],
                "eval_mode": None,
                "rater_slot": slot,
                "blinded": True,
                "independent": True,
                "annotator_id": raw.get("annotator_id"),
                "rating_timestamp": raw.get("rating_timestamp"),
                "scores": raw.get("scores"),
                "overall_pass": raw.get("overall_pass"),
                "disagreement_status": "NOT_ASSESSED",
                "adjudication_status": "NOT_STARTED",
                "annotation_status": "ANNOTATED_SINGLE",
                "threshold_status": "NEEDS_OWNER_TH-05",
                "notes": raw.get("notes") if isinstance(raw.get("notes"), str) else None,
                "blind_id": bid,
                "source_package_sha256": key["package_sha256"],
                "import_schema": TH05_IMPORT_SCHEMA,
            }
            validated = validate_rating_row(cand, allowed_tasks={e["task_id"] for e in key["rows"]})
            if not _is_completed(validated):
                raise ProtocolError("TH05_IMPORT_UNRATED", f"{path}:{line_no}: incomplete rating")
            if entry["rating_id"] in imported_by_rating:
                raise ProtocolError("TH05_IMPORT_DUPLICATE_SLOT", f"duplicate rating_id {entry['rating_id']!r}")
            imported_by_rating[entry["rating_id"]] = validated
    ordered = [imported_by_rating[e["rating_id"]] for e in key["rows"] if e["rating_id"] in imported_by_rating]
    if out_path is not None:
        _write_jsonl(Path(str(out_path)), ordered)
    return ordered


def merge_ratings(
    template_rows: Sequence[Mapping[str, Any]],
    imported_records: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge single-rater canonical rows into blinded double-rating slot rows."""
    template: List[Dict[str, Any]] = []
    slot_index: Dict[tuple, Dict[str, Any]] = {}
    for row in template_rows:
        validate_rating_row(row)
        if row.get("annotation_status") != "NEEDS_HUMAN_ANNOTATION" or _is_completed(row):
            raise ProtocolError("TH05_MERGE_TEMPLATE_NOT_BLANK", f"template row {row.get('rating_id')!r} is not blank")
        cp = dict(row)
        cp["scores"] = dict(row["scores"])
        key = (row["task_id"], row["rater_slot"])
        if key in slot_index or row["rating_id"] in {r["rating_id"] for r in template}:
            raise ProtocolError("TH05_MERGE_TEMPLATE_INVALID", "duplicate task/slot or rating_id in template")
        template.append(cp)
        slot_index[key] = cp
    allowed_tasks = {r["task_id"] for r in template}
    records = list(imported_records)
    if not records:
        raise ProtocolError("TH05_MERGE_EMPTY", "merge requires at least one imported rating record")
    records_by_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    blinds_by_task: Dict[str, Dict[str, str]] = {}
    for rec in records:
        validate_rating_row(rec, allowed_tasks=allowed_tasks)
        if rec.get("annotation_status") != "ANNOTATED_SINGLE":
            raise ProtocolError(
                "TH05_MERGE_NOT_SINGLE",
                f"rating {rec.get('rating_id')!r} must be ANNOTATED_SINGLE from import",
            )
        if (rec.get("import_schema") != TH05_IMPORT_SCHEMA
                or not _is_lower_hex(rec.get("blind_id"), 16)
                or not _is_lower_hex(rec.get("source_package_sha256"), 64)):
            raise ProtocolError(
                "TH05_MERGE_NOT_IMPORTED",
                f"rating {rec.get('rating_id')!r} lacks import provenance from a blinded package",
            )
        if not _is_completed(rec):
            raise ProtocolError("TH05_MERGE_UNRATED", f"rating {rec.get('rating_id')!r} is incomplete")
        tkey = (rec["task_id"], rec["rater_slot"])
        if tkey not in slot_index:
            raise ProtocolError("TH05_MERGE_UNKNOWN_SLOT", f"rating {rec.get('rating_id')!r} has no template slot")
        if slot_index[tkey]["rating_id"] != rec["rating_id"]:
            raise ProtocolError("TH05_MERGE_RATING_ID_MISMATCH", "rating_id does not match template slot")
        slots = records_by_task.setdefault(rec["task_id"], {})
        if rec["rater_slot"] in slots:
            raise ProtocolError("TH05_MERGE_DUPLICATE_SLOT", f"duplicate slot {rec['rater_slot']} for {rec['task_id']!r}")
        task_blinds = blinds_by_task.setdefault(rec["task_id"], {})
        if rec["blind_id"] in task_blinds and task_blinds[rec["blind_id"]] != rec["rater_slot"]:
            raise ProtocolError(
                "TH05_MERGE_BLIND_ID_REUSE",
                f"task {rec['task_id']!r}: same blind_id reused across rater slots",
            )
        task_blinds[rec["blind_id"]] = rec["rater_slot"]
        slots[rec["rater_slot"]] = rec
    task_evidence: Dict[str, List[Dict[str, Any]]] = {}
    task_state: Dict[str, Dict[str, Any]] = {}
    slot_order = {"slot-A": 0, "slot-B": 1, "slot-C": 2}
    for tid, slots in records_by_task.items():
        raters = [r["annotator_id"] for r in slots.values()]
        if len(set(raters)) != len(raters):
            raise ProtocolError(
                "TH05_DOUBLE_RATER_CONFLICT",
                f"{tid}: same annotator_id cannot fill multiple independent rater slots (self-double guard)",
            )
        evidence = []
        for slot in sorted(slots, key=lambda s: slot_order.get(s, 9)):
            r = slots[slot]
            evidence.append({
                "rater_slot": slot,
                "annotator_id": r["annotator_id"],
                "rating_timestamp": r["rating_timestamp"],
                "scores": {cid: int(r["scores"][cid]) for cid in TH05_CRITERIA},
                "overall_pass": r["overall_pass"],
            })
        task_evidence[tid] = evidence
        if len(evidence) == 1:
            task_state[tid] = {
                "annotation_status": "ANNOTATED_SINGLE",
                "disagreement_status": "NOT_ASSESSED",
                "adjudication_status": "NOT_STARTED",
            }
        else:
            first = evidence[0]
            all_equal = all(
                e["overall_pass"] is first["overall_pass"] and e["scores"] == first["scores"]
                for e in evidence
            )
            if all_equal:
                task_state[tid] = {
                    "annotation_status": "ANNOTATED_INDEPENDENT",
                    "disagreement_status": "AGREED",
                    "adjudication_status": "NOT_REQUIRED",
                }
            else:
                task_state[tid] = {
                    "annotation_status": "ANNOTATED_INDEPENDENT",
                    "disagreement_status": "ADJUDICATION_REQUIRED",
                    "adjudication_status": "PENDING",
                }
    merged: List[Dict[str, Any]] = []
    for base in template:
        tid, slot = base["task_id"], base["rater_slot"]
        rec = records_by_task.get(tid, {}).get(slot)
        row = dict(base)
        row["scores"] = dict(base["scores"])
        if rec is not None:
            row.update({
                "annotator_id": rec["annotator_id"],
                "rating_timestamp": rec["rating_timestamp"],
                "scores": {cid: int(rec["scores"][cid]) for cid in TH05_CRITERIA},
                "overall_pass": rec["overall_pass"],
                "annotation_status": task_state[tid]["annotation_status"],
                "disagreement_status": task_state[tid]["disagreement_status"],
                "adjudication_status": task_state[tid]["adjudication_status"],
            })
            if rec.get("notes") is not None:
                row["notes"] = rec["notes"]
            if isinstance(rec.get("blind_id"), str):
                row["blind_id"] = rec["blind_id"]
            if len(task_evidence[tid]) >= 2:
                row["ratings_evidence"] = [dict(e, scores=dict(e["scores"])) for e in task_evidence[tid]]
        validate_rating_row(row)
        merged.append(row)
    return merged


def adjudicate_ratings(
    merged_rows: Sequence[Mapping[str, Any]],
    adjudication_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Resolve TH-05 disagreements with an independent adjudicator."""
    rows: List[Dict[str, Any]] = []
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    seen_ratings: set = set()
    seen_task_slots: set = set()
    slot_order = {"slot-A": 0, "slot-B": 1, "slot-C": 2}
    for row in merged_rows:
        validate_rating_row(row)
        rid = row["rating_id"]
        if rid in seen_ratings:
            raise ProtocolError("TH05_ADJUDICATION_INVALID", f"duplicate rating_id {rid!r}")
        task_slot = (row["task_id"], row["rater_slot"])
        if task_slot in seen_task_slots:
            raise ProtocolError("TH05_ADJUDICATION_INVALID", f"duplicate task/rater_slot {task_slot!r}")
        seen_ratings.add(rid)
        seen_task_slots.add(task_slot)
        cp = dict(row)
        if isinstance(row.get("scores"), dict):
            cp["scores"] = dict(row["scores"])
        rows.append(cp)
        by_task.setdefault(cp["task_id"], []).append(cp)
    eligible: Dict[str, List[Dict[str, Any]]] = {}
    for tid, entries in by_task.items():
        completed = [e for e in entries if _is_completed(e)]
        if len(completed) < 2:
            continue
        raters = {e["annotator_id"] for e in completed}
        if len(raters) < 2:
            continue
        canonical = _validate_ratings_evidence([
            {
                "rater_slot": e["rater_slot"], "annotator_id": e["annotator_id"],
                "rating_timestamp": e["rating_timestamp"], "scores": e["scores"],
                "overall_pass": e["overall_pass"],
            }
            for e in sorted(completed, key=lambda x: slot_order.get(x["rater_slot"], 9))
        ], min_count=2)
        canonical_key = sorted(
            (
                e["rater_slot"], e["annotator_id"], e["rating_timestamp"],
                tuple(e["scores"][c] for c in TH05_CRITERIA), e["overall_pass"],
            )
            for e in canonical
        )
        for e in completed:
            if e.get("annotation_status") not in ("ANNOTATED_INDEPENDENT", "ADJUDICATED"):
                raise ProtocolError(
                    "TH05_ADJUDICATION_EVIDENCE_MISMATCH",
                    f"task {tid!r}: completed double-rated rows must be ANNOTATED_INDEPENDENT/ADJUDICATED",
                )
            ev_norm = _validate_ratings_evidence(e.get("ratings_evidence"), min_count=2)
            ev_key = sorted(
                (
                    x["rater_slot"], x["annotator_id"], x["rating_timestamp"],
                    tuple(x["scores"][c] for c in TH05_CRITERIA), x["overall_pass"],
                )
                for x in ev_norm
            )
            if ev_key != canonical_key:
                raise ProtocolError(
                    "TH05_ADJUDICATION_EVIDENCE_MISMATCH",
                    f"task {tid!r}: ratings_evidence does not match the actual completed ratings",
                )
        votes = {(e["overall_pass"], tuple(e["scores"][c] for c in TH05_CRITERIA)) for e in canonical}
        pending = (
            len(votes) > 1
            and any(e.get("disagreement_status") == "ADJUDICATION_REQUIRED" for e in completed)
            and any(e.get("adjudication_status") == "PENDING" for e in completed)
        )
        if pending:
            eligible[tid] = completed
    applied_payloads: Dict[str, Dict[str, Any]] = {}
    for adj in adjudication_rows:
        if not isinstance(adj, dict):
            raise ProtocolError("TH05_ADJUDICATION_INVALID", "adjudication row must be object")
        tid = adj.get("task_id")
        if not isinstance(tid, str) or tid not in by_task:
            raise ProtocolError("TH05_ADJUDICATION_UNKNOWN_TASK", f"unknown task_id {tid!r}")
        if tid in applied_payloads:
            raise ProtocolError("TH05_ADJUDICATION_DUPLICATE", f"duplicate adjudication for {tid!r}")
        if tid not in eligible:
            raise ProtocolError("TH05_ADJUDICATION_NOT_PENDING", f"task {tid!r} is not awaiting adjudication")
        original_raters = {e["annotator_id"] for e in eligible[tid]}
        payload = _validate_adjudication_payload(adj, original_annotator_ids=original_raters)
        applied_payloads[tid] = payload
    applied: List[str] = []
    for tid, payload in applied_payloads.items():
        for row in by_task[tid]:
            if not _is_completed(row):
                continue
            row["annotation_status"] = "ADJUDICATED"
            row["disagreement_status"] = "RESOLVED_BY_ADJUDICATION"
            row["adjudication_status"] = "RESOLVED"
            row["adjudication"] = {
                "adjudicator_id": payload["adjudicator_id"],
                "adjudication_timestamp": payload["adjudication_timestamp"],
                "scores": dict(payload["scores"]),
                "overall_pass": payload["overall_pass"],
                **({"notes": payload["notes"]} if "notes" in payload else {}),
            }
            validate_rating_row(row)
        applied.append(tid)
    remaining = sorted(tid for tid in eligible if tid not in applied_payloads)
    return {
        "rows": rows,
        "adjudicated_task_ids": sorted(applied),
        "remaining_pending_task_ids": remaining,
    }


def _load_manual_tasks(suite_paths: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    root = Path(__file__).resolve().parent / "suites"
    names = suite_paths or ("eval_v1_adapter_v3.jsonl", "eos_decoding_v3.jsonl", "repetition_v3.jsonl")
    tasks: List[Dict[str, Any]] = []
    for name in names:
        p = Path(name)
        if not p.is_absolute():
            p = root / p
        suite_tasks, _ = load_suite(p)
        tasks.extend([t for t in suite_tasks if t.get("eval_mode") in ("manual", "hybrid")])
    return tasks


def _subcommand_main(argv: Sequence[str]) -> int:
    cmd = argv[0]
    rest = list(argv[1:])
    ap = argparse.ArgumentParser(prog=f"rubric_th05 {cmd}")
    if cmd == "build-package":
        ap.add_argument("--slot", required=True, choices=["slot-A", "slot-B", "slot-C"])
        ap.add_argument("--suite", nargs="*", default=None, help="optional suite JSONL paths (default: three manual/hybrid suites)")
        ap.add_argument("--responses", default=None, help="optional JSONL responses keyed by task_id/prompt_id/id")
        ap.add_argument("--salt", required=True)
        ap.add_argument("--created-utc", default=None)
        ap.add_argument("--out-package", required=True)
        ap.add_argument("--out-key", required=True)
        args = ap.parse_args(rest)
        tasks = _load_manual_tasks(args.suite)
        responses = None
        if args.responses:
            responses = _read_jsonl_strict(
                args.responses, missing_code="TH05_RESPONSES_MISSING",
                invalid_code="TH05_RESPONSES_INVALID", what="responses file",
            )
        summary = write_blinded_rating_package(
            tasks, slot=args.slot, responses=responses, salt=args.salt,
            created_utc=args.created_utc, out_package=args.out_package, out_key=args.out_key,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if cmd == "import":
        ap.add_argument("--package", required=True)
        ap.add_argument("--key", required=True)
        ap.add_argument("--ratings", nargs="+", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        rows = import_ratings(args.package, args.key, args.ratings, out_path=args.out)
        print(json.dumps({
            "status": "IMPORTED_SINGLE_RATINGS",
            "rows": len(rows),
            "tasks": len({r["task_id"] for r in rows}),
            "rater_slots": sorted({r["rater_slot"] for r in rows}),
            "annotators": sorted({r["annotator_id"] for r in rows}),
            "out": str(args.out),
            "note": "Imported rows are single-rater claims; double-rating agreement requires merge.",
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "merge":
        ap.add_argument("--template", default=str(Path(__file__).resolve().parent / "manual_rating_template_th05.jsonl"))
        ap.add_argument("--ratings", nargs="+", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        template = load_template(args.template)
        records: List[Dict[str, Any]] = []
        for p in args.ratings:
            records.extend(_read_jsonl_strict(
                p, missing_code="TH05_MERGE_INPUT_MISSING",
                invalid_code="TH05_MERGE_INPUT_INVALID", what="imported ratings file",
            ))
        merged = merge_ratings(template, records)
        _write_jsonl(Path(args.out), merged)
        agg = aggregate_ratings(merged)
        print(json.dumps({
            "status": "MERGED",
            "rows": len(merged),
            "completed_ratings": agg["completed_ratings"],
            "tasks_double_rated": agg["tasks_double_rated"],
            "disagreement_tasks": len(agg["disagreement_tasks"]),
            "tasks_self_double_detected": len(agg["tasks_self_double_detected"]),
            "out": str(args.out),
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "adjudicate":
        ap.add_argument("--merged", required=True)
        ap.add_argument("--adjudications", required=True)
        ap.add_argument("--out", required=True)
        args = ap.parse_args(rest)
        merged = _read_jsonl_strict(
            args.merged, missing_code="TH05_MERGE_MISSING",
            invalid_code="TH05_MERGE_INVALID", what="merged ratings file",
        )
        adjudications = _read_jsonl_strict(
            args.adjudications, missing_code="TH05_ADJUDICATION_MISSING",
            invalid_code="TH05_ADJUDICATION_INVALID", what="adjudications file",
        )
        result = adjudicate_ratings(merged, adjudications)
        _write_jsonl(Path(args.out), result["rows"])
        print(json.dumps({
            "status": "ADJUDICATION_APPLIED",
            "adjudicated_tasks": len(result["adjudicated_task_ids"]),
            "remaining_pending_tasks": len(result["remaining_pending_task_ids"]),
            "out": str(args.out),
        }, ensure_ascii=False, indent=2))
        return 0
    if cmd == "status":
        ap.add_argument("--rows", default=str(Path(__file__).resolve().parent / "manual_rating_template_th05.jsonl"))
        ap.add_argument("--json", action="store_true")
        args = ap.parse_args(rest)
        rows = load_template(args.rows)
        agg = aggregate_ratings(rows)
        if args.json:
            print(json.dumps(agg, ensure_ascii=False, indent=2))
        else:
            print(
                f"ratings={agg['completed_ratings']}/{agg['rating_slots_total']} "
                f"status={agg['status']} thresholds={agg['thresholds']}"
            )
        return 0
    ap.error(f"unknown subcommand {cmd!r}")
    return 2


_SUBCOMMANDS = ("build-package", "import", "merge", "adjudicate", "status")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] in _SUBCOMMANDS:
        return _subcommand_main(args_list)
    ap = argparse.ArgumentParser(description="Build TH-05 manual rubric/template")
    ap.add_argument("--out-json", default=str(Path(__file__).resolve().parent / "manual_rating_template_th05.jsonl"))
    ap.add_argument("--out-rubric", default=str(Path(__file__).resolve().parent / "reports" / "rubric_th05.json"))
    args = ap.parse_args(args_list)
    tasks = _load_manual_tasks()
    rows = build_template(tasks)
    for r in rows:
        validate_rating_row(r)
    out = Path(args.out_json)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rubric = build_th05_rubric()
    validate_th05_rubric(rubric)
    rp = Path(args.out_rubric)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rubric, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = aggregate_ratings(rows)
    print(json.dumps({
        "rows": len(rows), "tasks": len(tasks), "rubric": str(rp),
        "status": summary["status"], "completed_ratings": summary["completed_ratings"],
        "thresholds": summary["thresholds"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
