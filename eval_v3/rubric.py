#!/usr/bin/env python3
"""Manual rubric support for Evaluation V3: blinded worksheet + aggregation.

No numeric pass thresholds are invented here (TH-05 remains owner-pending);
manual task verdicts come only from explicit per-rater ``pass`` values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from eval_v3.protocol import ProtocolError, validate_task


def _bad(code: str, message: str) -> None:
    raise ProtocolError(code, message)


def validate_manual_entry(entry: Any, *, lineno: Optional[int] = None) -> Dict[str, Any]:
    where = f"line {lineno}: " if lineno is not None else ""
    if not isinstance(entry, dict):
        _bad("MANUAL_SCORE_INVALID", where + "score entry must be an object")
    for k in ("id", "rater", "scores", "pass"):
        if k not in entry:
            _bad("MANUAL_SCORE_INVALID", where + f"missing field {k!r}")
    tid, rater = entry.get("id"), entry.get("rater")
    if not isinstance(tid, str) or not tid.strip():
        _bad("MANUAL_SCORE_INVALID", where + "id must be a non-empty string")
    if not isinstance(rater, str) or not rater.strip():
        _bad("MANUAL_SCORE_INVALID", where + "rater must be a non-empty string")
    scores = entry.get("scores")
    if not isinstance(scores, dict):
        _bad("MANUAL_SCORE_INVALID", where + "scores must be an object")
    clean_scores: Dict[str, int] = {}
    for cid, val in scores.items():
        if not isinstance(cid, str) or not cid:
            _bad("MANUAL_SCORE_INVALID", where + "criterion ids must be non-empty strings")
        if isinstance(val, bool) or not isinstance(val, int):
            _bad("MANUAL_SCORE_INVALID", where + f"score for {cid!r} must be an int")
        clean_scores[cid] = val
    p = entry.get("pass")
    if p is not None and not isinstance(p, bool):
        _bad("MANUAL_SCORE_INVALID", where + "'pass' must be bool or null")
    notes = entry.get("notes", "")
    if notes is None:
        notes = ""
    if not isinstance(notes, str):
        _bad("MANUAL_SCORE_INVALID", where + "notes must be a string")
    return {
        "id": tid.strip(),
        "rater": rater.strip(),
        "scores": clean_scores,
        "pass": p,
        "notes": notes,
    }


def load_manual_scores(path: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Load manual score JSONL -> ``{task_id: [validated entries...]}``."""
    p = Path(str(path))
    if not p.is_file():
        _bad("MANUAL_SCORES_MISSING", f"manual scores not found: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        _bad("MANUAL_SCORES_INVALID", f"cannot read manual scores {p}: {exc}")
    out: Dict[str, List[Dict[str, Any]]] = {}
    seen_pairs: set = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            _bad("MANUAL_SCORES_INVALID", f"{p}:{lineno}: invalid JSON: {exc}")
        ent = validate_manual_entry(obj, lineno=lineno)
        pair = (ent["id"], ent["rater"])
        if pair in seen_pairs:
            _bad("MANUAL_SCORE_DUPLICATE", f"{p}:{lineno}: duplicate rater entry for ({ent['id']!r}, {ent['rater']!r})")
        seen_pairs.add(pair)
        out.setdefault(ent["id"], []).append(ent)
    return out


def manual_status_for_task(task: Mapping[str, Any], entries: Any) -> Optional[str]:
    """Derive manual layer status: pass/fail only on unanimous explicit votes.

    Missing scores or disagreement between raters -> None (pending), never PASS.
    """
    if entries is None:
        return None
    if isinstance(entries, str):
        return entries if entries in ("pass", "fail") else None
    if isinstance(entries, dict):
        if "entries" in entries:
            return manual_status_for_task(task, entries["entries"])
        if "pass" in entries:
            p = entries.get("pass")
            return "pass" if p is True else ("fail" if p is False else None)
        return None
    if not isinstance(entries, (list, tuple)):
        return None
    votes: List[bool] = []
    for ent in entries:
        if isinstance(ent, dict) and "pass" in ent:
            p = ent.get("pass")
            if isinstance(p, bool):
                votes.append(p)
    if not votes:
        return None
    if all(v is True for v in votes):
        return "pass"
    if all(v is False for v in votes):
        return "fail"
    return None


def build_worksheet(tasks: Sequence[Mapping[str, Any]],
                    responses: Any) -> List[Dict[str, Any]]:
    """Blinded manual worksheet: prompt/rubric/response only (no auto or final)."""
    resp_map: Dict[str, str] = {}
    if isinstance(responses, Mapping):
        for k, v in responses.items():
            if isinstance(v, str):
                resp_map[str(k)] = v
            elif isinstance(v, dict) and isinstance(v.get("response"), str):
                resp_map[str(k)] = v["response"]
    elif isinstance(responses, Iterable):
        for rec in responses:
            if not isinstance(rec, dict):
                continue
            tid = rec.get("task_id") or rec.get("id")
            if not isinstance(tid, str):
                continue
            text = rec.get("response")
            if not isinstance(text, str):
                text = rec.get("text")
            if isinstance(text, str):
                resp_map[tid] = text
    rows: List[Dict[str, Any]] = []
    for raw_task in tasks:
        task = validate_task(raw_task)
        # Whitelisted keys only: never leak checks/auto_result/final/verdict.
        rows.append({
            "task_id": task["id"],
            "suite_id": task["suite_id"],
            "suite_version": task["suite_version"],
            "dimension": task["dimension"],
            "lang": task["lang"],
            "eval_mode": task["eval_mode"],
            "messages": task["messages"],
            "response": resp_map.get(task["id"]),
            "rubric": task.get("rubric"),
            "blinded": True,
        })
    return rows


def _validate_scores_against_rubric(task: Mapping[str, Any], entries: Sequence[Mapping[str, Any]]) -> None:
    rubric = task.get("rubric")
    if not isinstance(rubric, dict):
        return
    scale = rubric.get("scale", {})
    criteria = {c["id"]: c for c in rubric.get("criteria", []) if isinstance(c, dict)}
    lo, hi = scale.get("min"), scale.get("max")
    for ent in entries:
        for cid, val in ent.get("scores", {}).items():
            if cid not in criteria:
                _bad("MANUAL_SCORE_CRITERION_UNKNOWN", f"task {task['id']}: unknown criterion {cid!r}")
            if not (lo <= val <= hi):
                _bad("MANUAL_SCORE_OUT_OF_RANGE", f"task {task['id']}: score {val} for {cid} outside [{lo},{hi}]")


def summarize_manual(tasks: Sequence[Mapping[str, Any]], scores: Any) -> Dict[str, Any]:
    """Aggregate manual scores: counts/N, criterion means, pass share, agreement."""
    norm_tasks = [validate_task(t) for t in tasks]
    by_id = {t["id"]: t for t in norm_tasks}
    score_map: Dict[str, List[Dict[str, Any]]] = {}
    if isinstance(scores, Mapping):
        for tid, val in scores.items():
            if isinstance(val, str):
                score_map[str(tid)] = [{"id": str(tid), "rater": "rater_1", "scores": {}, "pass": (True if val == "pass" else (False if val == "fail" else None)), "notes": ""}]
            elif isinstance(val, dict):
                score_map[str(tid)] = [validate_manual_entry({**val, "id": str(tid)})]
            elif isinstance(val, (list, tuple)):
                score_map[str(tid)] = [validate_manual_entry(e) for e in val]
    else:
        _bad("MANUAL_SCORES_INVALID", "scores must be a mapping id -> entries")

    unknown = sorted(set(score_map) - set(by_id))
    for tid, entries in score_map.items():
        if tid in by_id:
            _validate_scores_against_rubric(by_id[tid], entries)

    criteria_sum: Dict[str, float] = {}
    criteria_n: Dict[str, int] = {}
    tasks_scored = 0
    pass_count = fail_count = pending_count = disagreement_count = 0
    unscored = 0
    per_task: List[Dict[str, Any]] = []
    tasks_with_multiple = 0
    pair_agree = pair_total = 0
    criteria_agree_checks: List[bool] = []

    for task in norm_tasks:
        tid = task["id"]
        entries = score_map.get(tid, [])
        if not entries:
            unscored += 1
            per_task.append({"task_id": tid, "raters": 0, "manual_status": "unscored",
                             "pass_votes": 0, "fail_votes": 0, "pending_votes": 0})
            continue
        tasks_scored += 1
        for ent in entries:
            for cid, val in ent["scores"].items():
                criteria_sum[cid] = criteria_sum.get(cid, 0) + val
                criteria_n[cid] = criteria_n.get(cid, 0) + 1
        votes = [e["pass"] for e in entries]
        pass_votes = sum(1 for v in votes if v is True)
        fail_votes = sum(1 for v in votes if v is False)
        pending_votes = sum(1 for v in votes if v is None)
        if pass_votes and fail_votes:
            status = "disagreement"
            disagreement_count += 1
        elif pass_votes:
            status = "pass"
            pass_count += 1
        elif fail_votes:
            status = "fail"
            fail_count += 1
        else:
            status = "pending"
            pending_count += 1
        per_task.append({
            "task_id": tid, "raters": len(entries), "manual_status": status,
            "pass_votes": pass_votes, "fail_votes": fail_votes, "pending_votes": pending_votes,
        })
        if len(entries) >= 2:
            tasks_with_multiple += 1
            rated = [e for e in entries if isinstance(e["pass"], bool)]
            for i in range(len(rated)):
                for j in range(i + 1, len(rated)):
                    pair_total += 1
                    if rated[i]["pass"] == rated[j]["pass"]:
                        pair_agree += 1
            scored_entries = [e for e in entries if e.get("scores")]
            if len(scored_entries) >= 2:
                common = set(scored_entries[0]["scores"])
                for e in scored_entries[1:]:
                    common &= set(e["scores"])
                for cid in sorted(common):
                    vals = {e["scores"][cid] for e in scored_entries}
                    criteria_agree_checks.append(len(vals) == 1)

    criteria_mean = {
        cid: (criteria_sum[cid] / criteria_n[cid]) if criteria_n[cid] else None
        for cid in sorted(criteria_sum)
    }
    return {
        "counts": {
            "tasks_total": len(norm_tasks),
            "tasks_scored": tasks_scored,
            "tasks_unscored": unscored,
            "pass": pass_count,
            "fail": fail_count,
            "pending": pending_count,
            "disagreement": disagreement_count,
            "unknown_score_ids": len(unknown),
        },
        "unknown_score_ids": unknown,
        "criteria_mean": criteria_mean,
        "criteria_counts": {cid: criteria_n[cid] for cid in sorted(criteria_n)},
        "pass_share": (pass_count / tasks_scored) if tasks_scored else None,
        "pass_share_of_all": (pass_count / len(norm_tasks)) if norm_tasks else None,
        "agreement": {
            "tasks_with_multiple_raters": tasks_with_multiple,
            "pass_pairwise_total": pair_total,
            "pass_pairwise_agree": pair_agree,
            "pass_pairwise_agreement": (pair_agree / pair_total) if pair_total else None,
            "criterion_pairwise_total": len(criteria_agree_checks),
            "criterion_pairwise_agreement": (
                sum(1 for x in criteria_agree_checks if x) / len(criteria_agree_checks)
                if criteria_agree_checks else None
            ),
        },
        "per_task": per_task,
        "note": "no invented pass thresholds; agreement is descriptive (TH-05 PENDING_OWNER_APPROVAL)",
    }
