#!/usr/bin/env python3
"""TH-04 repetition diagnostics: exact repeats vs repeated fragments.

Design rules:
* Reuse existing V3 token metrics (``v3.generation_contract.repetition_metrics``)
  and the existing legacy word 3-gram metric
  (``eval_v3.harness.legacy_word_repetition``) for V2-baseline comparability.
* Separate exact repeats (identical sentences / immediate runs) from repeated
  fragments (repeated word/char n-grams inside prose).
* Normalize by response length and report raw counts + ratios + length buckets.
* Code blocks, inline code and structured JSON responses are masked from prose
  metrics to avoid false positives on natural repetition in code/data, while
  raw metrics and raw evidence are always retained.
* RU/EN word tokenization (Cyrillic + Latin); separate aggregation by language,
  dimension and length bucket.
* No thresholds are invented.  Thresholds and gates stay ``None`` with status
  ``NEEDS_OWNER_TH-04``.  This module never produces a PASS/FAIL verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from eval_v3.harness import legacy_word_repetition
from v3.generation_contract import EOS_ID, quality_flags, repetition_metrics

METHOD_VERSION = "techcore.eval_v3.repetition_th04.v1"
THRESHOLD_STATUS = "NEEDS_OWNER_TH-04"
_WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_FENCED_RE = re.compile(r"```.*?```", re.S)
_INLINE_RE = re.compile(r"`[^`\n]+`")


def _norm_words(text: str) -> List[str]:
    return [w.casefold() for w in _WORD_RE.findall(text or "")]


def mask_code_and_structured(text: str) -> Dict[str, Any]:
    """Mask fenced/inline code and top-level JSON for prose-only metrics.

    Returns masked prose plus explicit span evidence (original offsets) and
    flags indicating which masking rules applied.  Raw text is never mutated.
    """
    raw = text or ""
    spans: List[Dict[str, Any]] = []
    structured = False
    code_present = False
    stripped = raw.strip()
    if stripped and stripped[0] in "[{":
        try:
            json.loads(stripped)
            structured = True
            start = raw.find(stripped)
            spans.append({"kind": "structured_json", "start": start, "end": start + len(stripped)})
        except Exception:
            structured = False
    if structured:
        masked = raw[:spans[0]["start"]] + " " * len(stripped) + raw[spans[0]["end"]:]
    else:
        masked = raw
        for regex, kind in ((_FENCED_RE, "fenced_code"), (_INLINE_RE, "inline_code")):
            def repl(m: re.Match, _kind: str = kind) -> str:
                nonlocal code_present
                code_present = True
                spans.append({"kind": _kind, "start": m.start(), "end": m.end()})
                return " " * (m.end() - m.start())
            masked = regex.sub(repl, masked)
    spans.sort(key=lambda s: s["start"])
    return {
        "masked_prose": masked,
        "masked_spans": spans,
        "structured_json": structured,
        "code_present": code_present,
        "masked_char_count": sum(s["end"] - s["start"] for s in spans),
    }


def _ngram_stats(words: Sequence[str], n: int) -> Dict[str, Any]:
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(words) < n:
        return {
            "n": n, "total_ngrams": 0, "unique_ngrams": 0,
            "repeated_occurrences": 0, "repeated_frac": None, "max_count": 0,
            "top_repeated": [],
        }
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    repeated_occ = sum(c - 1 for c in counts.values() if c > 1)
    top = [
        {"ngram": " ".join(g), "count": c}
        for g, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if c > 1
    ][:10]
    return {
        "n": n,
        "total_ngrams": len(grams),
        "unique_ngrams": len(counts),
        "repeated_occurrences": repeated_occ,
        "repeated_frac": repeated_occ / len(grams),
        "max_count": max(counts.values()),
        "top_repeated": top,
    }


def _sentence_duplicates(prose: str) -> Dict[str, Any]:
    """Exact sentence duplicates (identical normalized sentence repeated)."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(prose or "") if p.strip()]
    norm_sents = [" ".join(_norm_words(p)) for p in parts]
    counts: Counter = Counter(s for s in norm_sents if len(s.split()) >= 2)
    dup_sents = [
        {"sentence": s, "count": c}
        for s, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if c > 1
    ]
    total_exact_duplicates = sum(c - 1 for _s, c in counts.items() if c > 1)
    return {
        "sentence_count": len(parts),
        "duplicate_sentence_groups": len(dup_sents),
        "exact_duplicate_sentences": total_exact_duplicates,
        "exact_duplicate_sentence_frac": (total_exact_duplicates / len(parts)) if parts else None,
        "top_duplicate_sentences": dup_sents[:10],
    }


def _max_same_word_run(words: Sequence[str]) -> int:
    if not words:
        return 0
    best = run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def length_bucket(n: int) -> str:
    """Descriptive buckets only (not performance thresholds)."""
    if n < 8:
        return "000_short_lt8"
    if n < 32:
        return "001_8_to_31"
    if n < 128:
        return "002_32_to_127"
    return "003_long_ge128"


def _char_ngram_stats(prose: str, n: int = 12) -> Dict[str, Any]:
    compact = re.sub(r"\s+", " ", (prose or "").strip().casefold())
    if len(compact) < n:
        return {"n": n, "total_ngrams": 0, "repeated_occurrences": 0, "repeated_frac": None, "max_count": 0}
    grams = [compact[i:i + n] for i in range(len(compact) - n + 1)]
    counts = Counter(grams)
    repeated_occ = sum(c - 1 for c in counts.values() if c > 1)
    return {
        "n": n,
        "total_ngrams": len(grams),
        "unique_ngrams": len(counts),
        "repeated_occurrences": repeated_occ,
        "repeated_frac": repeated_occ / len(grams),
        "max_count": max(counts.values()),
    }


def analyze_repetition(
    token_ids: Sequence[int],
    text: str,
    *,
    task_id: Optional[str] = None,
    lang: Optional[str] = None,
    dimension: Optional[str] = None,
    generation_record: Optional[Mapping[str, Any]] = None,
    v3_ngram: int = 4,
) -> Dict[str, Any]:
    """Compute TH-04 diagnostics for one generation; never returns PASS/FAIL."""
    raw_text = text or ""
    token_list = [int(t) for t in token_ids]
    masked_info = mask_code_and_structured(raw_text)
    prose = masked_info["masked_prose"]
    raw_words = _norm_words(raw_text)
    prose_words = _norm_words(prose)

    v3_tok = repetition_metrics(token_list, window_ngram=v3_ngram)
    v2_raw = legacy_word_repetition(raw_text)
    v2_prose = legacy_word_repetition(prose)

    exact_sent = _sentence_duplicates(prose)
    word3_prose = _ngram_stats(prose_words, 3)
    word5_prose = _ngram_stats(prose_words, 5)
    char12_prose = _char_ngram_stats(prose, 12)
    word3_raw = _ngram_stats(raw_words, 3)

    n_tokens = v3_tok["n_tokens_excl_eos"]
    n_words = len(prose_words)
    exact = {
        "definition": "identical normalized prose sentences (>=2 words) repeated, exact duplicate sentences; consecutive identical word runs",
        "duplicate_sentence_groups": exact_sent["duplicate_sentence_groups"],
        "exact_duplicate_sentences": exact_sent["exact_duplicate_sentences"],
        "exact_duplicate_sentence_frac": exact_sent["exact_duplicate_sentence_frac"],
        "top_duplicate_sentences": exact_sent["top_duplicate_sentences"],
        "max_same_word_run": _max_same_word_run(prose_words),
        "max_same_token_run": v3_tok["max_same_token_run"],
        "sentence_count": exact_sent["sentence_count"],
    }
    fragment = {
        "definition": "repeated word n-grams (n=3 legacy-compatible, n=5) and char 12-grams inside masked prose; counts are occurrences beyond first, normalized by total n-grams",
        "word_3gram": word3_prose,
        "word_5gram": word5_prose,
        "char_12gram": char12_prose,
    }
    gates: Optional[Dict[str, Any]] = None
    if generation_record is not None:
        # No thresholds supplied: every numerical gate stays None.
        gates = quality_flags(generation_record, v3_tok)
    return {
        "schema": "techcore.eval_v3.repetition_th04.v1",
        "method_version": METHOD_VERSION,
        "task_id": task_id,
        "lang": lang,
        "dimension": dimension,
        "threshold_status": THRESHOLD_STATUS,
        "thresholds": None,
        "verdict": None,
        "length": {
            "n_tokens_incl_eos": len(token_list),
            "n_tokens_excl_eos": n_tokens,
            "n_raw_words": len(raw_words),
            "n_prose_words": n_words,
            "raw_chars": len(raw_text),
            "prose_chars": len(prose.strip()),
            "token_length_bucket": length_bucket(n_tokens),
            "word_length_bucket": length_bucket(n_words),
        },
        "exact_repeats": exact,
        "repeated_fragments": fragment,
        "v3_token_metrics": v3_tok,
        "v2_compatibility": {
            "legacy_word_3gram_repeat_ratio_raw": v2_raw["repeat_ratio"],
            "legacy_word_3gram_repeat_ratio_prose": v2_prose["repeat_ratio"],
            "legacy_raw": v2_raw,
            "legacy_prose": v2_prose,
            "v2_baseline_definition": "word 3-gram repeat ratio = 1 - unique_word_3grams/total_word_3grams (legacy_word_repetition); compared against V2 baseline only after owner-approved aligned slice; V2 baseline files are not modified",
            "v2_baseline_slice_available": False,
        },
        "false_positive_controls": {
            "masking": {
                "structured_json": masked_info["structured_json"],
                "code_present": masked_info["code_present"],
                "masked_char_count": masked_info["masked_char_count"],
                "masked_spans": masked_info["masked_spans"],
                "prose_metrics_exclude_code_and_json": True,
                "raw_metrics_retained": True,
            },
            "raw_word_3gram": word3_raw,
            "natural_repeat_examples_policy": "hyphenated tokens such as ok-ok and repeated identifiers inside code/JSON are not counted as prose repetition; raw metrics are kept for audit only",
        },
        "gates": gates,
        "raw_evidence": {
            "text": raw_text,
            "text_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
            "token_ids": token_list,
            "eos_id": EOS_ID,
        },
    }


def aggregate_repetition(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Descriptive aggregation (RU/EN, dimension, length buckets); no thresholds."""
    def _bucket() -> Dict[str, Any]:
        return {
            "tasks": 0,
            "exact_duplicate_sentences_total": 0,
            "tasks_with_exact_duplicate_sentence": 0,
            "mean_word3_repeat_frac": None,
            "mean_token_repeated_ngram_frac": None,
            "mean_unique_token_ratio": None,
            "mean_legacy_word3_raw": None,
        }
    groups: Dict[str, Dict[str, Any]] = {"overall": _bucket()}
    sums: Dict[str, Dict[str, List[float]]] = {}
    for it in items:
        keys = [
            "overall",
            f"lang:{(it.get('lang') or 'unknown')}",
            f"dimension:{(it.get('dimension') or 'unknown')}",
            f"token_bucket:{it.get('length', {}).get('token_length_bucket', 'unknown')}",
        ]
        frag = it.get("repeated_fragments", {})
        exact = it.get("exact_repeats", {})
        v3 = it.get("v3_token_metrics", {})
        v2 = it.get("v2_compatibility", {})
        vals = {
            "word3": frag.get("word_3gram", {}).get("repeated_frac"),
            "tok_rep": v3.get("repeated_ngram_frac"),
            "uniq": v3.get("unique_token_ratio"),
            "legacy": v2.get("legacy_word_3gram_repeat_ratio_raw"),
        }
        for key in keys:
            b = groups.setdefault(key, _bucket())
            s = sums.setdefault(key, {"word3": [], "tok_rep": [], "uniq": [], "legacy": []})
            b["tasks"] += 1
            ed = int(exact.get("exact_duplicate_sentences", 0) or 0)
            b["exact_duplicate_sentences_total"] += ed
            if ed > 0:
                b["tasks_with_exact_duplicate_sentence"] += 1
            for name, val in vals.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    s[name].append(float(val))
    for key, b in groups.items():
        s = sums[key]
        b["mean_word3_repeat_frac"] = (sum(s["word3"]) / len(s["word3"])) if s["word3"] else None
        b["mean_token_repeated_ngram_frac"] = (sum(s["tok_rep"]) / len(s["tok_rep"])) if s["tok_rep"] else None
        b["mean_unique_token_ratio"] = (sum(s["uniq"]) / len(s["uniq"])) if s["uniq"] else None
        b["mean_legacy_word3_raw"] = (sum(s["legacy"]) / len(s["legacy"])) if s["legacy"] else None
    return {
        "schema": "techcore.eval_v3.repetition_th04_aggregate.v1",
        "method_version": METHOD_VERSION,
        "status": "DIAGNOSTIC_ONLY_NEEDS_OWNER_TH-04",
        "thresholds": None,
        "threshold_status": THRESHOLD_STATUS,
        "pass_verdict": None,
        "tasks": len(items),
        "groups": groups,
    }


def method_document() -> Dict[str, Any]:
    return {
        "schema": "techcore.eval_v3.repetition_th04_method.v1",
        "method_version": METHOD_VERSION,
        "status": "IMPLEMENTED_DIAGNOSTIC_ONLY_NEEDS_OWNER_TH-04",
        "owner_decision_ref": "Q-TH-04 owner_decision_status=OWNER_APPROVED, completeness=PARTIAL, technical_verification=NOT_VERIFIED, approved_for_implementation=false, execution_authorized=false",
        "approved_owner_requirements": [
            "V2 is baseline; degradation relative to baseline is forbidden",
            "loops, repeated phrases and meaningless continuation must be checked",
            "separate RU/EN statistics",
            "absolute thresholds are defined only after V2 baseline analysis, not in advance",
        ],
        "residual_owner_items": [
            "exact definitions/slices comparable to V2 baseline and absolute thresholds are not approved",
            "no model outputs / V2 baseline aligned slice are present in this task",
        ],
        "metric_definitions": {
            "v3_token_metrics": "reuses v3.generation_contract.repetition_metrics (token n=4 repeated fraction, unique token ratio, max same-token run)",
            "v2_legacy_word_3gram": "reuses eval_v3.harness.legacy_word_repetition: 1 - unique word 3-grams / total word 3-grams; raw and masked prose reported",
            "exact_repeats": "identical normalized sentences (>=2 words) repeated; consecutive identical word/token runs",
            "repeated_fragments": "repeated word 3/5-grams and char 12-grams in masked prose, reported as counts, ratios, top examples",
            "length_normalization": "all counts paired with denominators and descriptive length buckets (<8, 8-31, 32-127, >=128 tokens/words)",
            "code_structured_false_positive_control": "fenced code, inline code and top-level valid JSON are masked out of prose metrics; raw metrics and raw text/token evidence retained",
            "language_support": "Unicode word regex covering Cyrillic + Latin, casefold normalization; RU/EN grouped separately",
            "raw_evidence": "raw text, text SHA-256, token ids, masked spans and raw n-gram stats are retained for later analysis",
        },
        "thresholds": None,
        "threshold_status": THRESHOLD_STATUS,
        "pass_verdict_policy": "NO PASS/FAIL from repetition diagnostics until owner approves thresholds and V2-aligned baseline slice; never keyword-based PASS.",
        "limitations": [
            "no V2 model generation outputs or approved baseline slice were available; comparability code exists but a numeric baseline comparison cannot be claimed",
            "masking is syntactic (fenced/inline code + top-level JSON); un-fenced pseudo-code or nested mixed prose can under/over-mask and raw metrics remain available",
            "RU/EN analysis is tokenization-based, no lemmatization; natural inflection/word forms are not conflated",
            "absolute thresholds, loops/meaningless-continuation operational definitions and V2 slices require owner approval (TH-04)",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Write TH-04 repetition method status report")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "reports" / "repetition_th04_method.json"))
    args = ap.parse_args(argv)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = method_document()
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {p} status={doc['status']} thresholds={doc['thresholds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
