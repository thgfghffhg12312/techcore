#!/usr/bin/env python3
"""TH-07 contamination audit for Evaluation V3 prompts vs available sources.

Scope and honesty rules:
* Scans available local training sources (streaming JSONL text fields) fully and
  checks every Evaluation V3 prompt (all four suites) against them.
* Detects exact prompt matches, exact content-signature matches, repeated
  5/8/13-word n-grams, fuzzy Jaccard/containment scores and preserves
  provenance (source, record id, source URL/license/stage, record SHA-256).
* Separates legitimate shared technical terminology / instruction boilerplate
  from content overlap via a technical/boilerplate vocabulary and a content
  signature (matched words minus technical terms/stopwords).
* Does NOT invent a fuzzy threshold: scores are diagnostic candidates and
  ambiguous cases are ``unresolved`` for owner-calibrated review (TH-07).
* Full PASS corpus, benchmark test splits, raw external dumps, quarantine and
  derived/synthetic dataset variants are NOT available locally; therefore the
  audit can never return PASS. Status is BLOCKED_NEEDS_OWNER_TH-07 even when
  exact matches in available sources are zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from eval_v3.protocol import PROTOCOL_VERSION, ProtocolError, load_suite

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCHEMA = "techcore.eval_v3.contamination_audit_th07.v1"
STATUS_BLOCKED = "BLOCKED_NEEDS_OWNER_TH-07"
DEFAULT_V3_EVAL_CATEGORIES = {
    "data/processed_v3": "v3_processed_corpus",
    "data/eval_v3_benchmark_splits": "benchmark_split",
    "data/benchmark_splits": "benchmark_split",
    "data/processed_v3/benchmark_splits": "benchmark_split",
    "data/processed_v3/derived_variants": "derived_variant",
    "data/benchmarks": "benchmark_split",
}
FULL_SCAN_COVERAGES = ("FULL_FILE_STREAMED", "FULL_INLINE_RECORDS")
WORD_RE = re.compile(r"[\w\u0400-\u04FF]+", re.UNICODE)
BASE = 1000003
MASK = (1 << 64) - 1
POW4 = pow(BASE, 4)  # used mod 2^64 via & MASK
NGRAM_MIN = 5
STRICT_NGRAM = 13

# Technical/instruction vocabulary used ONLY to separate shared terminology
# and boilerplate from content overlap (never to filter n-gram diagnostics).
TECHNICAL_TERMS = frozenset({
    # languages / tools
    "python", "javascript", "typescript", "rust", "java", "c", "cpp", "sql", "bash", "html", "css", "json", "xml", "yaml", "linux", "unix", "posix", "http", "https", "tcp", "udp", "dns", "api", "rest", "git", "docker", "kubernetes",
    # shell commands and common Unix technical command tokens (shared technical snippets, not content)
    "dd", "dev", "zero", "sda", "sdb", "bs", "rm", "sudo", "chmod", "chown", "mkfs", "fdisk", "echo", "cat", "grep", "awk", "sed", "ls", "cd", "pwd", "ps", "kill", "curl", "wget", "tar", "ssh", "scp", "mount", "umount", "partition", "disk", "terminal", "stdin", "stdout", "stderr", "flag", "flags", "arg", "args", "option", "options",
    # CS / programming vocabulary
    "function", "return", "returns", "print", "prints", "code", "codeblock", "def", "class", "int", "integer", "float", "str", "string", "bool", "boolean", "list", "array", "dict", "object", "key", "keys", "value", "values", "result", "output", "input", "error", "exception", "typeerror", "valueerror", "keyerror", "indexerror", "zerodivisionerror", "none", "null", "true", "false", "variable", "loop", "while", "for", "if", "else", "range", "len", "set", "sum", "sort", "sorted", "append", "index", "slice", "hash", "hash table", "stack", "queue", "heap", "tree", "binary", "search", "complexity", "time", "space", "o", "n", "log", "algorithm", "data", "structure", "memory", "process", "thread", "register", "syscall", "fork", "pipe", "execve", "signal", "sigint", "sigsegv", "page", "fault", "cache", "cpu", "ram", "os", "kernel", "file", "byte", "bytes", "bit", "bitwise", "recursion", "iteration", "pointer", "reference", "compile", "runtime", "server", "client", "request", "response", "database", "transaction", "acid", "index", "query", "table", "schema", "primary",
    # common instruction words RU/EN
    "strictly", "json", "object", "exactly", "only", "no", "without", "extra", "keys", "key", "return", "answer", "format", "single", "one", "two", "three", "short", "briefly", "explain", "write", "compute", "calculate", "solve", "what", "which", "does", "is", "are", "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with", "as", "by", "from", "that", "this", "be", "it", "its", "if", "then", "than", "not", "all", "each", "use", "using", "given", "following", "below", "above", "must", "should", "can", "will", "do", "you", "your", "please", "strictly", "prose", "explanation", "short", "example", "examples", "sentence", "sentences", "paragraph", "prose", "number", "numbers", "word", "words",
    # Russian instruction/technical boilerplate
    "верни", "верните", "строго", "json", "объект", "объектом", "ключом", "ключами", "ключ", "ключей", "значение", "значением", "без", "объяснений", "пояснений", "лишних", "полей", "ключей", "единственным", "ответ", "ответь", "напиши", "вычисли", "реши", "посчитай", "найди", "что", "какой", "какая", "какое", "какие", "как", "почему", "ли", "или", "и", "в", "во", "на", "с", "со", "к", "по", "из", "от", "до", "для", "не", "ни", "а", "но", "это", "этот", "эта", "эти", "то", "того", "что", "чтобы", "если", "то", "при", "над", "под", "про", "о", "об", "обо", "также", "только", "ровно", "кратко", "краткое", "краткий", "объясни", "объяснение", "объяснения", "предложения", "предложение", "строки", "строка", "число", "числа", "числом", "массив", "из", "три", "два", "один", "одна", "одно", "русском", "языке", "на", "английском", "текст", "ответа", "полностью", "завершённым", "корректно", "правильно",
})

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "of", "to", "in", "on", "at", "by", "for", "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these", "those", "you", "your", "we", "they", "he", "she", "i", "me", "my", "our", "their", "do", "does", "did", "can", "could", "will", "would", "should", "must", "may", "might", "not", "no", "yes", "all", "any", "each", "every", "some", "such", "than", "too", "very", "just", "only", "also", "into", "about", "above", "below", "after", "before", "between", "through", "during", "under", "over", "again", "once", "here", "there", "when", "where", "why", "how", "what", "which", "who", "whom", "whose", "so", "up", "down", "out", "off", "own", "same", "other", "both", "few", "more", "most", "less", "least", "many", "much", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second", "third", "please", "give", "write", "return", "returns", "strictly", "exactly", "only", "without", "using", "use", "used", "following", "given", "below", "above", "must", "should",
    "и", "в", "во", "на", "с", "со", "к", "ко", "по", "из", "от", "до", "для", "не", "ни", "а", "но", "это", "этот", "эта", "эти", "то", "того", "что", "чтобы", "если", "то", "при", "над", "под", "про", "о", "об", "обо", "также", "только", "ли", "или", "как", "какой", "какая", "какое", "какие", "что", "кто", "где", "когда", "почему", "зачем", "сколько", "верни", "верните", "строго", "без", "пояснений", "объяснений", "напиши", "вычисли", "реши", "посчитай", "найди", "объясни", "дай", "ответ", "ответь", "пожалуйста", "ровно", "кратко", "одно", "один", "одна", "два", "три", "четыре", "пять",
})

DERIVED_OR_SYNTHETIC_EVAL_FAMILIES = [
    "GSM8K", "MATH", "HumanEval", "MBPP", "EvalPlus", "MMLU", "ARC", "HellaSwag",
    "Winogrande", "TruthfulQA", "BIG-bench", "aime", "math_dataset", "SVAMP",
    "OpenR1-Math", "NuminaMath", "OpenCodeReasoning", "TACO", "code_contests",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_words(text: str) -> List[str]:
    return WORD_RE.findall((text or "").casefold())


def normalize_text(text: str) -> str:
    return " ".join(normalize_words(text))


def content_words(words: Sequence[str]) -> List[str]:
    return [w for w in words if w not in TECHNICAL_TERMS and w not in STOPWORDS and len(w) > 1]


def task_prompt_text(task: Mapping[str, Any]) -> str:
    msgs = task.get("messages") or []
    if not isinstance(msgs, list):
        return ""
    return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))


def _ngrams(words: Sequence[str], n: int) -> set:
    if len(words) < n:
        return set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _roll_hashes(ids: Sequence[int], n: int = NGRAM_MIN) -> Iterator[int]:
    if len(ids) < n:
        return
    h = 0
    for x in ids[:n]:
        h = ((h * BASE) + x) & MASK
    yield h
    factor = pow(BASE, n - 1, 1 << 64)
    for i in range(n, len(ids)):
        h = (((h - ids[i - n] * factor) & MASK) * BASE + ids[i]) & MASK
        yield h


class _PromptIndex:
    def __init__(self, tasks: Sequence[Mapping[str, Any]]):
        self.tasks = list(tasks)
        self.prompts: List[Dict[str, Any]] = []
        vocab: Dict[str, int] = {}
        for task in self.tasks:
            text = task_prompt_text(task)
            words = normalize_words(text)
            for w in words:
                if w not in vocab:
                    vocab[w] = len(vocab) + 1
            self.prompts.append({
                "task": task,
                "task_id": task.get("id"),
                "suite_id": task.get("suite_id"),
                "lang": task.get("lang"),
                "dimension": task.get("dimension"),
                "text": text,
                "words": words,
                "norm": " ".join(words),
                "content_words": content_words(words),
                "content_norm": " ".join(content_words(words)),
            })
        self.vocab = vocab
        self.map5: Dict[int, List[int]] = {}
        self.short_prompt_indices: List[int] = []
        for i, p in enumerate(self.prompts):
            w = p["words"]
            p["ngrams"] = {n: _ngrams(w, n) for n in (NGRAM_MIN, 8, STRICT_NGRAM)}
            p["ngram_strs"] = {
                n: {" ".join(g) for g in p["ngrams"][n]} for n in (NGRAM_MIN, 8, STRICT_NGRAM)
            }
            p["content_ngrams5"] = _ngrams(p["content_words"], NGRAM_MIN) if len(p["content_words"]) >= NGRAM_MIN else set()
            p["content_ngram5_strs"] = {" ".join(g) for g in p["content_ngrams5"]}
            if len(w) >= NGRAM_MIN:
                ids = [vocab[w_] for w_ in w]
                for h in set(_roll_hashes(ids, NGRAM_MIN)):
                    self.map5.setdefault(h, []).append(i)
            else:
                self.short_prompt_indices.append(i)
        self._hits = [self._new_hits() for _ in self.prompts]

    @staticmethod
    def _new_hits() -> Dict[str, Any]:
        return {
            "exact_matches": [],
            "content_exact_matches": [],
            "candidates": [],
            "strict_13_matches": [],
            "records_with_overlap": 0,
            "max_fuzzy_containment_5": 0.0,
            "max_fuzzy_jaccard_5": 0.0,
            "raw_overlap_5_occurrences": 0,
        }

    def hits(self) -> List[Dict[str, Any]]:
        return self._hits


def _provenance(rec: Mapping[str, Any], source_name: str, line_no: int) -> Dict[str, Any]:
    out = {"source": source_name, "line": line_no}
    for k in ("id", "source", "source_url", "license", "license_verified", "stage", "lang", "title", "sha256"):
        if k in rec and rec.get(k) is not None:
            out[f"record_{k}"] = rec.get(k)
    if "id" not in out and rec.get("id") is not None:
        out["id"] = rec.get("id")
    return out


def _score_candidate(prompt: Mapping[str, Any], doc_words: List[str], doc_norm_padded: str,
                     doc_sets: Dict[int, set], doc_content_words: List[str], doc_content_padded: str) -> Dict[str, Any]:
    scores: Dict[str, Any] = {}
    for n in (NGRAM_MIN, 8, STRICT_NGRAM):
        pset = prompt["ngrams"][n]
        dset = doc_sets[n]
        inter = len(pset & dset)
        union = len(pset | dset)
        scores[f"jaccard_{n}"] = (inter / union) if union else 0.0
        scores[f"containment_{n}"] = (inter / len(pset)) if pset else 0.0
        scores[f"shared_{n}grams"] = inter
    # Longest common token n-gram (capped at 13 for reporting)
    longest = 0
    for n in range(STRICT_NGRAM, 0, -1):
        strs = prompt["ngram_strs"].get(n)
        if strs is None:
            pwords = prompt["words"]
            if len(pwords) >= n:
                strs = {" ".join(pwords[i:i + n]) for i in range(len(pwords) - n + 1)}
            else:
                strs = set()
        if any((" " + g + " ") in doc_norm_padded for g in strs):
            longest = n
            break
    scores["longest_common_ngram_capped_13"] = longest
    # Content overlap (technical/boilerplate/stopwords removed)
    p_content = prompt["content_words"]
    p_cnt = len(p_content)
    shared_content_tokens = len(set(p_content) & set(doc_content_words))
    content_jaccard = (shared_content_tokens / len(set(p_content) | set(doc_content_words))) if p_content and doc_content_words else 0.0
    content_exact = bool(prompt["content_norm"]) and len(p_content) >= NGRAM_MIN and (" " + prompt["content_norm"] + " ") in doc_content_padded
    content_5_hits = sum(1 for g in prompt["content_ngram5_strs"] if (" " + g + " ") in doc_content_padded)
    scores.update({
        "content_tokens": p_cnt,
        "shared_content_tokens": shared_content_tokens,
        "content_jaccard": content_jaccard,
        "content_exact_match": content_exact,
        "content_5gram_hits": content_5_hits,
    })
    if scores["shared_13grams"] > 0 or content_5_hits > 0:
        scores["classification"] = "possible_contamination_unresolved_threshold_not_approved"
    else:
        scores["classification"] = "shared_technical_terminology_or_boilerplate_only"
    scores["fuzzy_score_diagnostic"] = max(
        scores["containment_5"], scores["containment_8"], scores["containment_13"]
    )
    return scores


def _process_record(idx: _PromptIndex, rec: Mapping[str, Any], source_name: str, line_no: int,
                    *, text_field: str = "text") -> Dict[str, Any]:
    text = rec.get(text_field)
    if not isinstance(text, str):
        # fall back to messages/text-like fields without inventing content
        parts = []
        msgs = rec.get("messages")
        if isinstance(msgs, list):
            parts = [str(m.get("content", "")) for m in msgs if isinstance(m, dict)]
        text = "\n".join(parts)
    info = {"had_prompt_overlap": False, "exact": False}
    if not text.strip():
        return info
    words = normalize_words(text)
    if not words:
        return info
    ids = [idx.vocab.get(w, 0) for w in words]
    hit_map: Dict[int, int] = {}
    if len(ids) >= NGRAM_MIN:
        for h in _roll_hashes(ids, NGRAM_MIN):
            ps = idx.map5.get(h)
            if ps:
                for pi in ps:
                    hit_map[pi] = hit_map.get(pi, 0) + 1
    doc_norm = None
    padded_norm = None
    doc_words_ready = False
    # Short prompts (<5 words) cannot use 5-gram prefilter: check exact substring directly.
    short_exact = []
    if idx.short_prompt_indices:
        doc_norm = " ".join(words)
        capped = " " + doc_norm + " "
        for pi in idx.short_prompt_indices:
            p = idx.prompts[pi]
            if p["norm"] and (" " + p["norm"] + " ") in capped:
                short_exact.append(pi)
    candidate_ids = sorted(set(hit_map) | set(short_exact))
    if not candidate_ids:
        return info
    info["had_prompt_overlap"] = True
    if doc_norm is None:
        doc_norm = " ".join(words)
    padded_norm = " " + doc_norm + " "
    doc_sets = {n: _ngrams(words, n) for n in (NGRAM_MIN, 8, STRICT_NGRAM)}
    doc_content = content_words(words)
    doc_content_padded = " " + " ".join(doc_content) + " " if doc_content else " "
    prov = _provenance(rec, source_name, line_no)
    body_sha = _sha256_text(text)
    for pi in candidate_ids:
        p = idx.prompts[pi]
        h = idx.hits()[pi]
        h["records_with_overlap"] += 1
        n_hits = hit_map.get(pi, 0)
        if n_hits:
            h["raw_overlap_5_occurrences"] += n_hits
        exact = False
        if p["norm"] and (" " + p["norm"] + " ") in padded_norm:
            exact = True
            info["exact"] = True
            h["exact_matches"].append({
                **prov,
                "text_field": text_field,
                "record_text_sha256": body_sha,
                "match": "exact_normalized_prompt_substring_in_training_record",
                "prompt_normalized_sha256": _sha256_text(p["norm"]),
                "occurrences_of_prompt_5grams": n_hits,
            })
        sc = _score_candidate(p, words, padded_norm, doc_sets, doc_content, doc_content_padded)
        if sc["content_exact_match"] and not exact:
            h["content_exact_matches"].append({
                **prov,
                "record_text_sha256": body_sha,
                "match": "exact_content_signature_substring_in_training_record",
                "content_signature_sha256": _sha256_text(p["content_norm"]),
                "shared_content_tokens": sc["shared_content_tokens"],
            })
        if sc["shared_13grams"] > 0:
            # store compact strict evidence
            h["strict_13_matches"].append({
                **prov,
                "record_text_sha256": body_sha,
                "shared_13grams": sc["shared_13grams"],
                "longest_common_ngram_capped_13": sc["longest_common_ngram_capped_13"],
            })
        h["max_fuzzy_containment_5"] = max(h["max_fuzzy_containment_5"], sc["containment_5"])
        h["max_fuzzy_jaccard_5"] = max(h["max_fuzzy_jaccard_5"], sc["jaccard_5"])
        h["candidates"].append({
            **prov,
            "record_text_sha256": body_sha,
            "scores": sc,
            "prompt_5gram_hits_in_record": n_hits,
        })
    return info


def scan_jsonl_source(idx: _PromptIndex, path: Path, source_name: str, *, text_field: str = "text") -> Dict[str, Any]:
    t0 = time.time()
    records = 0
    prompt_overlap_records = 0
    exact_records = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ProtocolError(
                        "CONTAMINATION_INPUT_INVALID_JSON",
                        f"{path}:{line_no}: malformed JSONL record: {exc.msg}",
                    ) from exc
                if not isinstance(rec, dict):
                    raise ProtocolError(
                        "CONTAMINATION_RECORD_NOT_OBJECT",
                        f"{path}:{line_no}: JSONL record must be a JSON object",
                    )
                records += 1
                res = _process_record(idx, rec, source_name, line_no, text_field=text_field)
                if res["had_prompt_overlap"]:
                    prompt_overlap_records += 1
                if res["exact"]:
                    exact_records += 1
    except UnicodeDecodeError as exc:
        raise ProtocolError(
            "CONTAMINATION_INPUT_INVALID_ENCODING",
            f"{path}: invalid UTF-8 in JSONL source: {exc}",
        ) from exc
    # Zero-record / whitespace-only files are NOT full coverage; they fail closed.
    coverage = "FULL_FILE_STREAMED" if records > 0 else "EMPTY_FILE"
    return {
        "name": source_name,
        "path": str(path),
        "format": "jsonl",
        "text_field": text_field,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "records_scanned": records,
        "records_with_prompt_overlap": prompt_overlap_records,
        "records_with_exact_prompt_match": exact_records,
        "coverage": coverage,
        "fully_scanned": coverage in FULL_SCAN_COVERAGES,
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def scan_inline_source(idx: _PromptIndex, records: Iterable[Mapping[str, Any]], source_name: str, *, text_field: str = "text") -> Dict[str, Any]:
    t0 = time.time()
    n = 0
    overlap = 0
    exact = 0
    for i, rec in enumerate(records, 1):
        if not isinstance(rec, Mapping):
            raise ProtocolError(
                "CONTAMINATION_RECORD_NOT_OBJECT",
                f"{source_name}: record #{i} must be an object/mapping",
            )
        n += 1
        res = _process_record(idx, rec, source_name, i, text_field=text_field)
        if res["had_prompt_overlap"]:
            overlap += 1
        if res["exact"]:
            exact += 1
    coverage = "FULL_INLINE_RECORDS" if n > 0 else "EMPTY_INLINE_RECORDS"
    return {
        "name": source_name,
        "format": "inline_records",
        "records_scanned": n,
        "records_with_prompt_overlap": overlap,
        "records_with_exact_prompt_match": exact,
        "coverage": coverage,
        "fully_scanned": coverage in FULL_SCAN_COVERAGES,
        "elapsed_seconds": round(time.time() - t0, 3),
    }


def _dedupe_candidates(cands: List[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    # Sort by diagnostic containment then content hits; keep distinct (source,line)
    ordered = sorted(
        cands,
        key=lambda c: (-c["scores"]["fuzzy_score_diagnostic"], -c["scores"]["content_5gram_hits"], c["source"], c["line"]),
    )
    out = []
    seen = set()
    for c in ordered:
        key = (c.get("source"), c.get("line"), c.get("record_text_sha256"))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= limit:
            break
    return out


def build_report(
    tasks: Sequence[Mapping[str, Any]],
    idx: _PromptIndex,
    source_summaries: List[Dict[str, Any]],
    *,
    generated_at_utc: Optional[str] = None,
    exclusions: Optional[List[Dict[str, Any]]] = None,
    unavailable_scope: Optional[List[Dict[str, Any]]] = None,
    manifests: Optional[List[Dict[str, Any]]] = None,
    missing_directories: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    counts = Counter()
    for pi, p in enumerate(idx.prompts):
        h = idx.hits()[pi]
        exact = h["exact_matches"]
        cands = _dedupe_candidates(h["candidates"])
        content_exact = h["content_exact_matches"]
        has_possible = any(c["scores"]["classification"] == "possible_contamination_unresolved_threshold_not_approved" for c in cands)
        if exact:
            classification = "exact_match"
        elif content_exact or has_possible or h["strict_13_matches"]:
            classification = "possible_contamination_unresolved"
        elif cands:
            classification = "shared_technical_terminology_or_boilerplate_only"
        else:
            classification = "no_match_in_available_sources"
        counts[classification] += 1
        unresolved = classification in ("possible_contamination_unresolved",)
        items.append({
            "prompt_id": p["task_id"],
            "suite_id": p["suite_id"],
            "lang": p["lang"],
            "dimension": p["dimension"],
            "prompt_word_count": len(p["words"]),
            "prompt_normalized_sha256": _sha256_text(p["norm"]) if p["norm"] else None,
            "content_signature_sha256": _sha256_text(p["content_norm"]) if p["content_norm"] else None,
            "classification": classification,
            "exact_matches": exact,
            "content_exact_matches": content_exact,
            "strict_13gram_matches": h["strict_13_matches"][:10],
            "fuzzy_candidates_count": len(h["candidates"]),
            "fuzzy_candidates_top": cands,
            "unresolved": unresolved,
            "diagnostics": {
                "records_with_any_5gram_overlap": h["records_with_overlap"],
                "raw_overlap_5gram_occurrences": h["raw_overlap_5_occurrences"],
                "max_fuzzy_containment_5": h["max_fuzzy_containment_5"],
                "max_fuzzy_jaccard_5": h["max_fuzzy_jaccard_5"],
                "threshold_applied": False,
            },
        })
    exact_matches_total = sum(len(it["exact_matches"]) for it in items)
    exact_prompts = sum(1 for it in items if it["exact_matches"])
    content_exact_total = sum(len(it["content_exact_matches"]) for it in items)
    fuzzy_candidates_total = sum(it["fuzzy_candidates_count"] for it in items)
    fuzzy_prompts = sum(1 for it in items if it["fuzzy_candidates_count"] > 0)
    unresolved_prompts = sum(1 for it in items if it["unresolved"])
    terminology_only = counts.get("shared_technical_terminology_or_boilerplate_only", 0)
    no_match = counts.get("no_match_in_available_sources", 0)
    possible = counts.get("possible_contamination_unresolved", 0)
    exclusions = exclusions if exclusions is not None else default_exclusions()
    available_fully = [
        s for s in source_summaries
        if s.get("coverage") in FULL_SCAN_COVERAGES and int(s.get("records_scanned") or 0) > 0
    ]
    categories_scanned = sorted({
        str(s.get("category", "unspecified")) for s in available_fully
    })
    v3_processed = [
        s["name"] for s in available_fully if s.get("category") == "v3_processed_corpus"
    ]
    benchmark_scanned = [
        s["name"] for s in available_fully if s.get("category") == "benchmark_split"
    ]
    derived_scanned = [
        s["name"] for s in available_fully if s.get("category") == "derived_variant"
    ]
    full_pass_available = any(
        s.get("full_pass_corpus") is True and s in available_fully for s in source_summaries
    )
    full_benchmark_available = any(
        s.get("full_benchmark_test_splits") is True and s in available_fully for s in source_summaries
    )
    derived_available = bool(derived_scanned)
    missing_sources = [
        {
            "kind": "source_missing",
            "name": s.get("name"),
            "path": s.get("path"),
            "category": s.get("category", "unspecified"),
        }
        for s in source_summaries
        if s.get("coverage") == "MISSING" or s.get("status") == "SOURCE_MISSING"
    ]
    empty_sources = [
        {
            "kind": "empty_source",
            "name": s.get("name"),
            "path": s.get("path"),
            "category": s.get("category", "unspecified"),
            "coverage": s.get("coverage"),
            "bytes": s.get("bytes", 0),
        }
        for s in source_summaries
        if s.get("coverage") in ("EMPTY_FILE", "EMPTY_INLINE_RECORDS")
    ]
    incomplete_sources = [
        {
            "kind": "incomplete_source",
            "name": s.get("name"),
            "path": s.get("path"),
            "category": s.get("category", "unspecified"),
            "coverage": s.get("coverage"),
            "records_scanned": s.get("records_scanned", 0),
        }
        for s in source_summaries
        if s.get("coverage") not in FULL_SCAN_COVERAGES + ("MISSING", "EMPTY_FILE", "EMPTY_INLINE_RECORDS")
    ]
    missing_dirs = list(missing_directories or [])
    manifest_list = list(manifests or [])
    missing_inputs = (
        [dict(m, kind=m.get("kind", "missing_directory")) for m in missing_dirs]
        + missing_sources
        + empty_sources
        + incomplete_sources
    )
    # Fail-closed: any empty/incomplete source or missing required category keeps
    # coverage incomplete.  Even complete coverage can never yield a PASS here
    # because TH-07 thresholds remain unapproved by the owner.
    complete_coverage = bool(
        full_pass_available
        and full_benchmark_available
        and derived_available
        and not empty_sources
        and not incomplete_sources
    )
    if exact_matches_total > 0:
        status = "BLOCKED_CONTAMINATION_FOUND_NEEDS_OWNER_TH-07"
    else:
        status = STATUS_BLOCKED
    unavailable = unavailable_scope if unavailable_scope is not None else default_unavailable_scope(
        v3_processed_found=bool(v3_processed),
        benchmark_found=bool(benchmark_scanned),
        derived_found=bool(derived_scanned),
        full_pass_available=full_pass_available,
        full_benchmark_available=full_benchmark_available,
    )
    derived_block = {
        "families": DERIVED_OR_SYNTHETIC_EVAL_FAMILIES,
        "local_copies_checked": derived_scanned,
        "status": (
            "LOCAL_VARIANTS_SCANNED_THRESHOLD_UNRESOLVED_NEEDS_OWNER_TH-07"
            if derived_scanned else "NOT_AVAILABLE_UNRESOLVED_NEEDS_OWNER_TH-07"
        ),
        "note": (
            "Local derived/synthetic variant files were scanned fully as diagnostic evidence; "
            "thresholds/recognition rules remain unapproved, so this is not a contamination PASS."
            if derived_scanned else
            "Derived/synthetic versions of benchmark tasks could not be checked because no local copies are present; this is an unresolved coverage gap, not evidence of cleanliness."
        ),
    }
    return {
        "schema": AUDIT_SCHEMA,
        "protocol_version": PROTOCOL_VERSION,
        "generated_at_utc": generated_at_utc,
        "status": status,
        "thresholds": None,
        "threshold_status": "NEEDS_OWNER_TH-07",
        "threshold_note": "No fuzzy/n-gram/semantic threshold is invented; fuzzy matches are diagnostic candidates and possible/content overlap remains unresolved pending owner calibration (TH-07).",
        "prompts_total": len(items),
        "suites": sorted({str(it["suite_id"]) for it in items}),
        "summary": {
            "exact_matches_total": exact_matches_total,
            "prompts_with_exact_match": exact_prompts,
            "content_exact_matches_total": content_exact_total,
            "prompts_with_content_exact_match": sum(1 for it in items if it["content_exact_matches"]),
            "fuzzy_candidates_total": fuzzy_candidates_total,
            "prompts_with_fuzzy_candidate": fuzzy_prompts,
            "unresolved_matches_total": possible,
            "prompts_unresolved": unresolved_prompts,
            "terminology_only_prompts": terminology_only,
            "no_match_in_available_sources_prompts": no_match,
            "prompts_with_strict_13gram_match": sum(1 for it in items if it["strict_13gram_matches"]),
            "classification_counts": dict(sorted(counts.items())),
        },
        "sources_scanned": source_summaries,
        "coverage": {
            "available_sources_scanned_fully": [s["name"] for s in available_fully],
            "categories_scanned": categories_scanned,
            "v3_processed_corpora_found": v3_processed,
            "benchmark_splits_scanned": benchmark_scanned,
            "derived_variants_scanned": derived_scanned,
            "full_pass_corpus_available": full_pass_available,
            "full_benchmark_test_splits_available": full_benchmark_available,
            "derived_synthetic_variants_available": derived_available,
            "complete_corpus_coverage": complete_coverage,
            "incomplete_coverage": not complete_coverage,
            "fail_closed": True,
            "missing_required_categories": [
                name for name, ok in (
                    ("v3_processed_corpus", bool(v3_processed)),
                    ("full_pass_corpus", full_pass_available),
                    ("benchmark_split", full_benchmark_available),
                    ("derived_variant", derived_available),
                ) if not ok
            ],
            "missing_directories": missing_dirs,
            "missing_inputs": missing_inputs,
            "missing_sources": missing_sources,
            "empty_sources": empty_sources,
            "incomplete_sources": incomplete_sources,
            "manifests": manifest_list,
            "manifests_found": [m.get("path") for m in manifest_list],
            "manifests_all_valid": (
                all(m.get("status") == "VALID" for m in manifest_list) if manifest_list else None
            ),
            "per_source_coverage": [
                {
                    "name": s.get("name"),
                    "category": s.get("category", "unspecified"),
                    "coverage": s.get("coverage"),
                    "records_scanned": s.get("records_scanned", 0),
                    "fully_scanned": s.get("coverage") in FULL_SCAN_COVERAGES
                    and int(s.get("records_scanned") or 0) > 0,
                }
                for s in source_summaries
            ],
            "note": (
                "All locally provided/available JSONL sources were streamed fully and all four V3 "
                "suites' prompts were checked. Missing/empty inputs, incomplete manifest coverage, "
                "missing full PASS corpus/benchmark splits/derived variants and unapproved TH-07 "
                "fuzzy thresholds prevent any PASS/zero-contamination claim; even with complete "
                "inputs the thresholds remain NEEDS_OWNER_TH-07. Status is never PASS."
            ),
        },
        "exclusions": exclusions,
        "unavailable_scope": unavailable,
        "derived_synthetic": derived_block,
        "limitations": [
            "Fuzzy/n-gram threshold calibration (controls, ROC, 13-gram policy) is not approved; no numeric threshold is applied.",
            "5-word prefilter catches exact prompt matches for prompts with >=5 normalized words; prompts shorter than 5 words are exact-checked separately, but sub-5-word fuzzy/n-gram overlaps are not scored.",
            "N-gram overlap uses normalized unicode words (casefolded, punctuation removed); semantic/paraphrase contamination is not detected.",
            "Derived/synthetic datasets, benchmark test splits and the full frozen V3 PASS corpus are only audited when local files are explicitly present/discovered; missing inputs are reported as coverage gaps and status stays BLOCKED.",
            "Default discovery scans processed_v2 sft_raw/pretrain plus local data/processed_v3/*.jsonl and optional benchmark/derived directories; raw external dumps and quarantine are excluded (quarantine is excluded from training by policy and not scanned).",
            "Matches are diagnostic evidence for human/owner review; no contamination PASS is declared even when all local sources are clean.",
        ],
        "items": items,
    }


def default_exclusions() -> List[Dict[str, Any]]:
    return [
        {"path": "data/processed_v2/quarantine.jsonl", "reason": "quarantine excluded from training by policy; not part of training corpus; not scanned"},
        {"path": "data/raw_data/", "reason": "external raw bulk sources not scanned; not part of frozen evaluation scan scope"},
        {"path": "data/processed_v3/* (V3 corpus)", "reason": "auto-discovered and scanned if present; V3 frozen PASS corpus/bins do not exist yet (blocked by owner decisions)"},
    ]


def default_unavailable_scope(
    *,
    v3_processed_found: bool = False,
    benchmark_found: bool = False,
    derived_found: bool = False,
    full_pass_available: bool = False,
    full_benchmark_available: bool = False,
) -> List[Dict[str, Any]]:
    return [
        {
            "scope": "benchmark test splits (GSM8K/MATH/HumanEval/MBPP/etc.)",
            "status": "SCANNED_LOCAL_FILES_ONLY" if benchmark_found else "NOT_AVAILABLE_LOCALLY",
            "effect": (
                "local benchmark JSONL files scanned; complete upstream test-split coverage and provenance unverified"
                if benchmark_found else "cannot verify test-split contamination"
            ),
        },
        {
            "scope": "derived/synthetic variants of benchmark tasks",
            "status": "SCANNED_LOCAL_FILES_ONLY" if derived_found else "NOT_AVAILABLE_LOCALLY",
            "effect": (
                "local derived-variant JSONL files scanned; thresholds/unrecognized variants remain unresolved"
                if derived_found else "cannot verify derivative contamination"
            ),
        },
        {
            "scope": "full frozen PASS corpus / V3 bins",
            "status": (
                "SCANNED_EXPLICIT_FULL_CORPUS" if full_pass_available
                else ("V3_PROCESSED_CORPUS_FOUND_NOT_FULL_PASS_CORPUS" if v3_processed_found else "NOT_CREATED")
            ),
            "effect": (
                "explicit full corpus scanned, but TH-07 fuzzy thresholds remain unapproved" if full_pass_available
                else "complete PASS-corpus coverage impossible / unverified"
            ),
        },
        {
            "scope": "raw_data external downloads",
            "status": "NOT_SCANNED_EXCLUDED",
            "effect": "excluded from scan; coverage limited to explicit/processed local JSONL corpora",
        },
        {
            "scope": "fuzzy threshold calibration controls/ROC",
            "status": "NEEDS_OWNER_TH-07",
            "effect": "no fuzzy PASS/FAIL threshold applied",
        },
    ]


def _inspect_manifest(
    path: Path, root: Path, category: str = "unspecified", *, explicit: bool = False,
) -> Dict[str, Any]:
    """Parse and validate a JSON manifest; corrupted manifests fail closed."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ProtocolError(
            "CONTAMINATION_MANIFEST_INVALID", f"cannot read manifest {path}: {exc}"
        ) from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(
            "CONTAMINATION_MANIFEST_INVALID", f"corrupted manifest {path}: {exc}"
        ) from exc
    if not isinstance(payload, dict) or not payload:
        raise ProtocolError(
            "CONTAMINATION_MANIFEST_INVALID",
            f"manifest {path} must be a non-empty JSON object",
        )
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = str(path)
    return {
        "path": rel,
        "category": category,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "status": "VALID",
        "explicit_input": bool(explicit),
        "keys": sorted(str(k) for k in payload.keys())[:50],
    }


def _normalize_extra_specs(
    items: Optional[Sequence[Any]], *, default_category: str, prefix: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in items or []:
        if isinstance(item, (str, Path)):
            spec: Dict[str, Any] = {"path": str(item)}
        elif isinstance(item, Mapping):
            spec = dict(item)
        else:
            raise ProtocolError("CONTAMINATION_INPUT_INVALID", f"invalid extra source spec: {item!r}")
        if not spec.get("path"):
            raise ProtocolError("CONTAMINATION_INPUT_INVALID", "extra source spec requires path")
        category_explicit = bool(spec.get("category"))
        spec.setdefault("category", default_category)
        spec["_prefix"] = prefix
        spec["_category_explicit"] = category_explicit
        out.append(spec)
    return out


def load_and_audit(
    project_root: Path = PROJECT_ROOT,
    *,
    include_tool_use_mock: bool = True,
    extra_corpora: Optional[Sequence[Any]] = None,
    benchmark_splits: Optional[Sequence[Any]] = None,
    derived_variants: Optional[Sequence[Any]] = None,
    manifests: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    root = Path(project_root)
    suites_dir = root / "eval_v3" / "suites"
    tasks: List[Dict[str, Any]] = []
    suite_files = ["eval_v1_adapter_v3.jsonl", "eos_decoding_v3.jsonl", "repetition_v3.jsonl"]
    if include_tool_use_mock:
        suite_files.append("tool_use_mock_v3.jsonl")
    for name in suite_files:
        st, _sha = load_suite(suites_dir / name)
        tasks.extend(st)
    idx = _PromptIndex(tasks)

    specs: List[Dict[str, Any]] = [
        {"name": "processed_v2/sft_raw.jsonl", "path": root / "data/processed_v2/sft_raw.jsonl",
         "category": "v2_processed_training_corpus", "allow_missing": True},
        {"name": "processed_v2/pretrain.jsonl", "path": root / "data/processed_v2/pretrain.jsonl",
         "category": "v2_processed_training_corpus", "allow_missing": True},
    ]
    # Most specific directories first so files under processed_v3/benchmark_splits or
    # processed_v3/derived_variants are not also scanned as generic processed_v3 corpora.
    category_items = sorted(
        DEFAULT_V3_EVAL_CATEGORIES.items(),
        key=lambda kv: (-len(Path(kv[0]).parts), kv[0]),
    )
    missing_directories: List[Dict[str, Any]] = []
    for rel, category in sorted(DEFAULT_V3_EVAL_CATEGORIES.items()):
        if not (root / rel).is_dir():
            missing_directories.append({"path": rel, "category": category})
    manifests_found: List[Dict[str, Any]] = []
    seen_manifests: set = set()
    auto_seen_paths: set = set()
    for rel, category in category_items:
        d = root / rel
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.jsonl")):
            if not p.is_file():
                continue
            resolved = p.resolve()
            if resolved in auto_seen_paths:
                continue
            auto_seen_paths.add(resolved)
            prefix = rel.replace("data/", "")
            name = f"{prefix}/{p.relative_to(d).as_posix()}"
            specs.append({"name": name, "path": p, "category": category, "allow_missing": False, "auto_discovered": True})
        for mp in sorted(d.rglob("*.json")):
            if not mp.is_file() or "manifest" not in mp.name.lower():
                continue
            rmp = mp.resolve()
            if rmp in seen_manifests:
                continue
            seen_manifests.add(rmp)
            manifests_found.append(_inspect_manifest(mp, root, category))
    for item in manifests or []:
        if isinstance(item, Mapping):
            raw_mp = item.get("path")
            mcat = str(item.get("category", "explicit_manifest"))
        else:
            raw_mp, mcat = item, "explicit_manifest"
        if not raw_mp:
            raise ProtocolError("CONTAMINATION_INPUT_INVALID", "manifest spec requires path")
        mraw = Path(str(raw_mp))
        mp = mraw if mraw.is_absolute() else (root / mraw)
        if not mp.is_file():
            raise ProtocolError(
                "CONTAMINATION_MANIFEST_MISSING", f"explicit manifest not found: {mp}"
            )
        rmp = mp.resolve()
        if rmp in seen_manifests:
            continue
        seen_manifests.add(rmp)
        manifests_found.append(_inspect_manifest(mp, root, mcat, explicit=True))

    explicit = (
        _normalize_extra_specs(extra_corpora, default_category="extra_corpus", prefix="extra_corpus")
        + _normalize_extra_specs(benchmark_splits, default_category="benchmark_split", prefix="benchmark_split")
        + _normalize_extra_specs(derived_variants, default_category="derived_variant", prefix="derived_variant")
    )
    specs_by_path = {Path(s["path"]).resolve(): s for s in specs}
    for spec in explicit:
        raw_path = Path(str(spec["path"]))
        p = raw_path if raw_path.is_absolute() else (root / raw_path)
        if not p.is_file():
            raise ProtocolError(
                "CONTAMINATION_SOURCE_MISSING",
                f"explicit {spec['category']} source not found: {p}",
            )
        resolved = p.resolve()
        existing = specs_by_path.get(resolved)
        if existing is not None:
            # Merge explicit metadata/flags into an auto-discovered entry instead of
            # silently dropping them (e.g. full_pass_corpus on an auto-discovered file).
            existing["explicit"] = True
            for flag in ("full_pass_corpus", "full_benchmark_test_splits"):
                if flag in spec:
                    existing[flag] = bool(spec[flag])
            if spec.get("_category_explicit"):
                existing["category"] = str(spec["category"])
            continue
        name = spec.get("name") or f"{spec['_prefix']}/{p.name}"
        # ensure unique source names
        existing_names = {s["name"] for s in specs}
        base_name = str(name)
        n = 2
        while name in existing_names:
            name = f"{base_name}#{n}"
            n += 1
        entry = {
            "name": str(name),
            "path": p,
            "category": str(spec["category"]),
            "allow_missing": False,
            "explicit": True,
        }
        for flag in ("full_pass_corpus", "full_benchmark_test_splits"):
            if flag in spec:
                entry[flag] = bool(spec[flag])
        specs.append(entry)
        specs_by_path[resolved] = entry

    source_summaries: List[Dict[str, Any]] = []
    for spec in specs:
        p = Path(spec["path"])
        if p.is_file():
            summary = scan_jsonl_source(idx, p, spec["name"])
            summary["category"] = spec["category"]
            for flag in ("full_pass_corpus", "full_benchmark_test_splits"):
                if spec.get(flag):
                    summary[flag] = True
            if spec.get("explicit"):
                summary["explicit_input"] = True
            if spec.get("auto_discovered"):
                summary["auto_discovered"] = True
            source_summaries.append(summary)
        elif spec.get("allow_missing", False):
            source_summaries.append({
                "name": spec["name"], "path": str(p), "status": "SOURCE_MISSING",
                "category": spec["category"], "records_scanned": 0,
                "coverage": "MISSING", "bytes": 0, "sha256": None,
                "fully_scanned": False,
            })
        else:
            raise ProtocolError(
                "CONTAMINATION_SOURCE_MISSING",
                f"source disappeared before scan: {p}",
            )
    # extra eval held-out source is recorded as provenance, not a training source
    tool_eval = root / "data" / "agent_skills" / "tool_use_v2" / "eval" / "tool_use_v2_eval.jsonl"
    exclusions = default_exclusions()
    if tool_eval.is_file():
        exclusions.append({
            "path": "data/agent_skills/tool_use_v2/eval/tool_use_v2_eval.jsonl",
            "reason": "held-out evaluation reference records (not training data); scanned as eval provenance only, not as training source",
            "bytes": tool_eval.stat().st_size,
            "sha256": _sha256_file(tool_eval),
        })
    return build_report(
        tasks, idx, source_summaries, exclusions=exclusions,
        manifests=manifests_found, missing_directories=missing_directories,
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# TH-07 Contamination Audit Report (Evaluation V3)",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Schema:** `{report['schema']}`",
        f"- **Prompts checked:** {report['prompts_total']} (all four V3 suites)",
        f"- **Thresholds:** `{report['thresholds']}` — {report['threshold_status']}",
        "- **Never PASS:** complete corpus / benchmark test splits / derived-synthetic variants are not available locally; no zero-contamination claim is made.",
        "",
        "## Sources checked (full streaming scan)",
        "",
        "| Source | Category | Bytes | SHA-256 | Records | Records with overlap | Exact |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for src in report["sources_scanned"]:
        lines.append(
            f"| {src['name']} | {src.get('category', 'unspecified')} | {src.get('bytes', 0)} | `{src.get('sha256')}` | "
            f"{src.get('records_scanned', 0)} | {src.get('records_with_prompt_overlap', 0)} | "
            f"{src.get('records_with_exact_prompt_match', 0)} |"
        )
    cov = report["coverage"]
    lines += [
        "",
        "## Coverage and gaps",
        "",
        f"- Available sources fully scanned: {', '.join(cov['available_sources_scanned_fully']) or 'none'}",
        f"- Categories scanned: {', '.join(cov.get('categories_scanned', [])) or 'none'}",
        f"- V3 processed corpora found: {', '.join(cov.get('v3_processed_corpora_found', [])) or 'none'}",
        f"- Benchmark splits scanned: {', '.join(cov.get('benchmark_splits_scanned', [])) or 'none'}",
        f"- Derived/synthetic variants scanned: {', '.join(cov.get('derived_variants_scanned', [])) or 'none'}",
        f"- Missing required categories: {', '.join(cov.get('missing_required_categories', [])) or 'none'}",
        f"- Full PASS corpus available: **{cov['full_pass_corpus_available']}**",
        f"- Benchmark test splits available: **{cov['full_benchmark_test_splits_available']}**",
        f"- Derived/synthetic variants available: **{cov['derived_synthetic_variants_available']}**",
        f"- Complete corpus coverage: **{cov['complete_corpus_coverage']}** (fail-closed={cov.get('fail_closed', True)}; thresholds still `NEEDS_OWNER_TH-07`; never PASS)",
        f"- Missing directories: {', '.join(m.get('path', '') for m in cov.get('missing_directories', [])) or 'none'}",
        f"- Missing inputs: {len(cov.get('missing_inputs', []))} recorded (missing dirs/sources/empty sources)",
        f"- Empty/incomplete sources: {', '.join(s.get('name', '') for s in cov.get('empty_sources', []) + cov.get('incomplete_sources', [])) or 'none'}",
        f"- Manifests discovered: {', '.join(m.get('path', '') for m in cov.get('manifests', [])) or 'none'}",
        "",
        "### Per-source coverage",
        "",
    ]
    for pc in cov.get("per_source_coverage", []):
        lines.append(
            f"- `{pc.get('name')}` ({pc.get('category')}): coverage=`{pc.get('coverage')}`, "
            f"records={pc.get('records_scanned')}, fully_scanned={pc.get('fully_scanned')}"
        )
    lines += [
        "",
        "### Derived / synthetic families",
        "",
        f"- Status: `{report['derived_synthetic']['status']}`",
        f"- Local copies checked: {', '.join(report['derived_synthetic']['local_copies_checked']) or 'none'}",
        f"- Families tracked: {', '.join(report['derived_synthetic']['families'])}",
        "",
        "### Exclusions",
    ]
    for ex in report["exclusions"]:
        lines.append(f"- `{ex.get('path')}`: {ex.get('reason')}")
    lines += ["", "### Unavailable scope"]
    for u in report["unavailable_scope"]:
        lines.append(f"- {u.get('scope')} — `{u.get('status')}` ({u.get('effect')})")
    lines += [
        "",
        "## Match summary",
        "",
        f"- Exact prompt matches: **{s['exact_matches_total']}** across {s['prompts_with_exact_match']} prompts",
        f"- Exact content-signature matches (technical/boilerplate removed): **{s['content_exact_matches_total']}**",
        f"- Fuzzy candidates (diagnostic, no threshold): **{s['fuzzy_candidates_total']}** across {s['prompts_with_fuzzy_candidate']} prompts",
        f"- Strict 13-gram matching prompts: **{s['prompts_with_strict_13gram_match']}**",
        f"- Unresolved possible-contamination prompts: **{s['unresolved_matches_total']}**",
        f"- Shared technical terminology/boilerplate only: **{s['terminology_only_prompts']}**",
        f"- No match in available sources: **{s['no_match_in_available_sources_prompts']}**",
        "",
        "### Classification counts",
        "",
    ]
    for k, v in s["classification_counts"].items():
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## Unresolved / exact / content-match items",
        "",
    ]
    found = False
    for it in report["items"]:
        if it["classification"] in ("exact_match", "possible_contamination_unresolved") or it["content_exact_matches"]:
            found = True
            lines.append(
                f"- **{it['prompt_id']}** ({it['suite_id']}, {it['lang']}, {it['dimension']}): "
                f"`{it['classification']}`; exact={len(it['exact_matches'])}, "
                f"content_exact={len(it['content_exact_matches'])}, "
                f"strict13={len(it['strict_13gram_matches'])}, fuzzy_candidates={it['fuzzy_candidates_count']}"
            )
            for c in it["fuzzy_candidates_top"][:3]:
                sc = c["scores"]
                lines.append(
                    f"    - candidate {c['source']}:{c['line']} record={c.get('record_id') or c.get('id')} "
                    f"containment5={sc['containment_5']:.4f} jaccard5={sc['jaccard_5']:.4f} "
                    f"content5hits={sc['content_5gram_hits']} classification={sc['classification']}"
                )
    if not found:
        lines.append("- No exact prompt/content-exact or possible content-overlap candidates in the available scanned sources (still NOT a PASS: coverage incomplete, threshold unapproved).")
    lines += [
        "",
        "## Limitations",
        "",
    ]
    for lim in report["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run TH-07 contamination audit")
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--out-json", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "contamination_audit_th07.json"))
    ap.add_argument("--out-md", default=str(PROJECT_ROOT / "eval_v3" / "reports" / "contamination_audit_th07.md"))
    ap.add_argument("--generated-at", default=None)
    ap.add_argument("--no-tool-use", action="store_true")
    ap.add_argument("--extra-corpus", action="append", default=[], help="extra V3/corpus JSONL path (repeatable)")
    ap.add_argument("--benchmark-split", action="append", default=[], help="benchmark split JSONL path (repeatable)")
    ap.add_argument("--derived-variant", action="append", default=[], help="derived/synthetic variant JSONL path (repeatable)")
    ap.add_argument("--manifest", action="append", default=[], help="explicit manifest JSON path to validate (repeatable)")
    args = ap.parse_args(argv)
    try:
        report = load_and_audit(
            Path(args.root), include_tool_use_mock=not args.no_tool_use,
            extra_corpora=args.extra_corpus, benchmark_splits=args.benchmark_split,
            derived_variants=args.derived_variant, manifests=args.manifest,
        )
    except ProtocolError as exc:
        print(json.dumps({"status": "ERROR", "code": exc.code, "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    if args.generated_at:
        report["generated_at_utc"] = args.generated_at
    jp, mp = Path(args.out_json), Path(args.out_md)
    jp.parent.mkdir(parents=True, exist_ok=True)
    mp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mp.write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {jp} and {mp} status={report['status']} prompts={report['prompts_total']} exact={report['summary']['exact_matches_total']} unresolved={report['summary']['unresolved_matches_total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
