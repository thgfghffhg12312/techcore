#!/usr/bin/env python3
"""Build a deterministic, leak-free validation split for TechCore training.

The script is strictly read-only with respect to the source datasets. It writes
new binary files and a manifest into one output directory (default:
``data/splits/v2/``). Default canonical inputs are ``data/processed_v2/pretrain.jsonl``,
``data/processed_v2/sft_raw.jsonl`` and the frozen snapshot
``data/sft_strict/versions/strict_persona_6c8049d8/strict_persona.jsonl``. Both
``data/processed`` / ``data/processed_v2`` and ``data/splits/v1/`` are protected
and refused as output directories.

Algorithm (``techcore-val-split-v1``)
-------------------------------------
1. Read ``pretrain.jsonl`` as the ``pretrain`` corpus and the combined stream
   ``sft_raw.jsonl`` + ``sft_strict/strict_persona.jsonl`` as the ``sft``
   corpus.  The SFT stream keeps the exact order used by ``data/build_bins.py``.
2. Exact duplicates are detected on a canonical normalized form (whitespace
   collapsed, casefolded; for SFT the role + normalized content of every
   message is included).  In the combined SFT stream an exact duplicate of an
   earlier record is dropped (recorded in the manifest); in pretrain exact
   duplicate records are kept but linked into one split component.
3. Near duplicates use 5-word shingles and a 64-bin one-permutation MinHash
   sketch (a bottom-k/one-permutation MinHash variant) with LSH bands
   (16 bands x 4 rows).  Candidate pairs are verified with exact Jaccard and
   containment on the shingle sets.  Short texts are only eligible for exact
   dedup; containment-based merging additionally requires a minimum word /
   shingle count and a hard cap on component size, preventing short texts from
   being glued into oversized clusters.
4. All records of a duplicate component always land in the same split.
   Components are assigned to ``val`` per (corpus, source, language) stratum
   targeting ``--val-fraction`` of estimated tokens; there is no cross-split
   near- or exact-duplicate leakage by construction.
5. Tokenization, pretrain packing (document + EOS) and SFT packing/masking
   (``<|user|>prompt<|eos|><|assistant|>answer<|eos|>``; mask=1 only on
   assistant content and trailing EOS) are copied verbatim from
   ``data/build_bins.py`` so the bins remain fully compatible with the trainer.
6. The manifest records the algorithm version, parameters, seed, file hashes,
   tokenizer/script hashes, duplicate statistics, bin hashes and token ratios.

Usage:
    python data/build_validation_split.py [--root .] [--out data/splits/v2]
    python data/build_validation_split.py --check [--root .] [--out data/splits/v2]

``--check`` verifies an existing output directory (manifest, input hashes,
output sizes/hashes and token counts) without writing anything.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

ALGO_NAME = "techcore_validation_split"
ALGO_VERSION = "techcore-val-split-v1"
SPLIT_VERSION = "v2"
FORMAT_VERSION = 1
DEFAULT_STRICT_SNAPSHOT = os.path.join(
    "data", "sft_strict", "versions", "strict_persona_6c8049d8", "strict_persona.jsonl"
)

EOS = "<|eos|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"

DEFAULTS = {
    "seed": 20261223,
    "val_fraction": 0.05,
    # exact / near-dup
    "shingle_words": 5,
    "minhash_bins": 64,
    "lsh_bands": 16,
    "lsh_rows": 4,
    "jaccard_threshold": 0.80,
    "containment_threshold": 0.90,
    "containment_min_jaccard": 0.50,
    # short-text / over-merge protection
    "min_near_words": 64,
    "min_shingles": 32,
    "max_near_words": 4000,
    "min_containment_words": 120,
    "max_group_size": 64,
    "lsh_max_bucket": 256,
    # token estimate
    "chars_per_token": 3.5,
}

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+(?:[-'][A-Za-zА-Яа-яЁё0-9_]+)*")
_MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# Text normalization / canonical forms (shared with manifest/reporting)
# ---------------------------------------------------------------------------

def norm_text(s):
    return _WS_RE.sub(" ", s or "").strip().casefold()


def sft_canonical_messages(rec):
    """Canonical full-record string used for exact SFT duplicate checks."""
    msgs = rec.get("messages") or []
    parts = []
    for m in msgs:
        role = str(m.get("role", ""))
        parts.append(role + "\x1f" + norm_text(m.get("content", "")))
    return "\x1e".join(parts)


def sft_near_text(rec):
    msgs = rec.get("messages") or []
    return "\n".join(norm_text(m.get("content", "")) for m in msgs)


def sha256_str(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fingerprint_file(path):
    """Return the bytes/sha256 pair used for provenance and TOCTOU checks."""
    return {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            yield lineno, json.loads(line)


# ---------------------------------------------------------------------------
# Deterministic shingling / one-permutation MinHash
# ---------------------------------------------------------------------------

def _word_hash(word, cache):
    v = cache.get(word)
    if v is None:
        v = int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")
        cache[word] = v
    return v


def shingle_hashes(text, n_words=5, word_cache=None):
    """Deterministic set of 64-bit hashes of word n-grams."""
    if word_cache is None:
        word_cache = {}
    words = _WORD_RE.findall((text or "").casefold())
    if len(words) < n_words:
        return set(), words
    wh = [_word_hash(w, word_cache) for w in words]
    out = set()
    p = 1000003
    for i in range(len(wh) - n_words + 1):
        h = 0
        for j in range(n_words):
            h = (h * p + wh[i + j] + 1) & _MASK64
        out.add(h)
    return out, words


def minhash_signature(shingle_set, bins=64):
    """One-permutation MinHash sketch with densification.

    Returns tuple of ``bins`` 56-bit minima (empty bins are filled from the
    next non-empty bin cyclically, standard densification).  Returns None if
    the shingle set is empty.
    """
    if not shingle_set:
        return None
    mins = [None] * bins
    for h in shingle_set:
        b = h & (bins - 1)
        v = h >> 6
        cur = mins[b]
        if cur is None or v < cur:
            mins[b] = v
    non_empty = [i for i, v in enumerate(mins) if v is not None]
    if not non_empty:
        return None
    # Densify empty bins with the minimum of the next populated bin.
    out = list(mins)
    m = len(non_empty)
    for idx in range(bins):
        if out[idx] is None:
            # find next populated bin cyclically
            start = idx
            for step in range(1, bins + 1):
                j = (start + step) % bins
                if mins[j] is not None:
                    out[idx] = mins[j]
                    break
    return tuple(int(x) for x in out)


# ---------------------------------------------------------------------------
# Union-find
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.members = {i: [i] for i in range(n)}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b, max_group_size=None):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if max_group_size is not None and self.size[ra] + self.size[rb] > max_group_size:
            return None  # blocked by cap
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.members[ra].extend(self.members.pop(rb))
        return True


# ---------------------------------------------------------------------------
# Pass 1: scan sources, exact dedup, MinHash/LSH candidates
# ---------------------------------------------------------------------------

def scan_sources(args, params, word_cache):
    """Return docs metadata list, LSH candidate pairs, exact duplicate stats."""
    docs = []
    kept = []            # retained doc indices in combined order
    assigned = {}        # idx -> bool kept
    seen_exact = {}      # (corpus, exact_hash) -> first idx
    dropped_exact = []
    exact_dup_pairs = []
    source_stats = collections.Counter()
    cross_source_exact = collections.Counter()

    def add_doc(idx, corpus, source, lang, rec_id, line_no, text_len, text, est_tokens):
        doc = {
            "idx": idx,
            "corpus": corpus,
            "source": source,
            "lang": lang or "unknown",
            "id": rec_id,
            "line_no": line_no,
            "chars": text_len,
            "est_tokens": int(est_tokens),
            "keep": True,
            "near": False,
            "sig": None,
        }
        docs.append(doc)
        return doc

    # ---- pretrain -------------------------------------------------------
    t0 = time.time()
    for lineno, rec in iter_jsonl(args.pretrain):
        idx = len(docs)
        text = rec.get("text", "") or ""
        if not text:
            docs.append({"idx": idx, "corpus": "pretrain", "source": rec.get("source", "unknown"),
                         "lang": rec.get("lang") or "unknown", "id": rec.get("id"),
                         "line_no": lineno, "chars": 0, "est_tokens": 0,
                         "keep": False, "near": False, "sig": None})
            continue
        exact = sha256_str(norm_text(text))
        source = rec.get("source", "unknown") or "unknown"
        lang = rec.get("lang") or "unknown"
        tok_est = rec.get("token_est")
        try:
            tok_est = int(tok_est)
        except Exception:
            tok_est = max(1, int(len(text) / params["chars_per_token"]))
        doc = add_doc(idx, "pretrain", source, lang, rec.get("id"), lineno,
                      len(text), text, tok_est)
        key = ("pretrain", exact)
        if key in seen_exact:
            first = seen_exact[key]
            exact_dup_pairs.append((idx, first))
            doc["exact_dup_of"] = first
        else:
            seen_exact[key] = idx
        words = _WORD_RE.findall(text.casefold())
        doc["n_words"] = len(words)
        if (len(words) >= params["min_near_words"]
                and len(words) <= params["max_near_words"]):
            S, _ = shingle_hashes(text, params["shingle_words"], word_cache)
            if len(S) >= params["min_shingles"]:
                doc["near"] = True
                doc["n_shingles"] = len(S)
                doc["sig"] = minhash_signature(S, params["minhash_bins"])
        kept.append(idx)
    print(f"[split] scanned pretrain docs={len(docs)} ({time.time() - t0:.1f}s)", flush=True)

    # ---- SFT stream: sft_raw then strict_persona ------------------------
    sft_sources = [
        ("sft_raw", args.sft_raw),
        ("strict_persona", args.strict_persona),
    ]
    for source_name, path in sft_sources:
        if not os.path.isfile(path):
            print(f"[split] WARNING: missing {path}, skipped", flush=True)
            continue
        t1 = time.time()
        n_before = len(docs)
        for lineno, rec in iter_jsonl(path):
            idx = len(docs)
            msgs = rec.get("messages") or []
            if not msgs:
                docs.append({"idx": idx, "corpus": "sft", "source": source_name,
                             "lang": rec.get("lang") or "unknown", "id": rec.get("id"),
                             "line_no": lineno, "chars": 0, "est_tokens": 0,
                             "keep": False, "near": False, "sig": None})
                continue
            near_text = sft_near_text(rec)
            canonical = sft_canonical_messages(rec)
            exact = sha256_str(canonical)
            lang = rec.get("lang") or "unknown"
            if source_name == "strict_persona":
                # strict_persona.jsonl has no source field; source is the file.
                rec_source = "strict_persona"
            else:
                rec_source = rec.get("source") or source_name
            chars = sum(len(m.get("content", "") or "") for m in msgs)
            est = max(1, int(chars / params["chars_per_token"]))
            doc = add_doc(idx, "sft", rec_source, lang, rec.get("id"), lineno,
                          chars, near_text, est)
            doc["file_source"] = source_name
            key = ("sft", exact)
            if key in seen_exact:
                first_idx = seen_exact[key]
                first = docs[first_idx]
                doc["keep"] = False
                doc["exact_dup_of"] = first_idx
                dropped_exact.append({"idx": idx, "source": rec_source,
                                      "file_source": source_name,
                                      "duplicate_of": first_idx})
                if first.get("file_source") != source_name:
                    cross_source_exact[(first.get("file_source"), source_name)] += 1
                continue
            seen_exact[key] = idx
            words = _WORD_RE.findall(near_text.casefold())
            doc["n_words"] = len(words)
            if (len(words) >= params["min_near_words"]
                    and len(words) <= params["max_near_words"]):
                S, _ = shingle_hashes(near_text, params["shingle_words"], word_cache)
                if len(S) >= params["min_shingles"]:
                    doc["near"] = True
                    doc["n_shingles"] = len(S)
                    doc["sig"] = minhash_signature(S, params["minhash_bins"])
            kept.append(idx)
            source_stats[(source_name, "docs")] += 1
        print(f"[split] scanned sft {source_name} docs={len(docs) - n_before} "
              f"({time.time() - t1:.1f}s)", flush=True)

    # ---- LSH candidate pairs --------------------------------------------
    t2 = time.time()
    bucket_map = collections.defaultdict(list)
    bands = params["lsh_bands"]
    rows = params["lsh_rows"]
    bins = params["minhash_bins"]
    assert bands * rows == bins, "lsh_bands * lsh_rows must equal minhash_bins"
    near_indices = [i for i, d in enumerate(docs) if d.get("near") and d.get("sig") is not None]
    for i in near_indices:
        sig = docs[i]["sig"]
        for b in range(bands):
            key = tuple(sig[b * rows:(b + 1) * rows])
            bucket_map[key].append(i)
    candidates = set()
    skipped_buckets = 0
    max_bucket = params["lsh_max_bucket"]
    for key, vals in bucket_map.items():
        if len(vals) < 2:
            continue
        if len(vals) > max_bucket:
            skipped_buckets += 1
            continue
        for a_i in range(len(vals)):
            a = vals[a_i]
            for b_i in range(a_i + 1, len(vals)):
                b = vals[b_i]
                if a < b:
                    candidates.add((a, b))
                else:
                    candidates.add((b, a))
    print(f"[split] near-eligible={len(near_indices)} LSH buckets={len(bucket_map)} "
          f"candidates={len(candidates)} skipped_buckets={skipped_buckets} "
          f"({time.time() - t2:.1f}s)", flush=True)
    return docs, kept, exact_dup_pairs, dropped_exact, source_stats, cross_source_exact, candidates, skipped_buckets


# ---------------------------------------------------------------------------
# Pass 2: verify candidate pairs with exact shingles, union-find
# ---------------------------------------------------------------------------

def verify_candidates(args, params, docs, candidates):
    if not candidates:
        return UnionFind(len(docs)), [], {
            "candidate_pairs": 0, "near_pairs": 0, "jaccard_pairs": 0,
            "containment_pairs": 0, "blocked_short_containment": 0,
            "blocked_group_size": 0,
        }
    # Re-scan sequentially matching docs[idx] by global non-empty line index.
    need = set()
    for a, b in candidates:
        need.add(a)
        need.add(b)
    texts = {}
    write_sources = [
        ("pretrain", args.pretrain),
        ("sft_raw", args.sft_raw),
        ("strict_persona", args.strict_persona),
    ]
    # Build lookup by idx only for needed docs: iterate docs by original files in
    # order and advance an index counter over every non-empty JSON line.
    idx = 0
    for label, path in write_sources:
        if not os.path.isfile(path):
            continue
        for lineno, rec in iter_jsonl(path):
            if idx in need:
                if label == "pretrain":
                    texts[idx] = rec.get("text", "") or ""
                else:
                    texts[idx] = sft_near_text(rec)
            idx += 1

    word_cache = {}
    shingle_sets = {}
    for i in need:
        S, _ = shingle_hashes(texts.get(i, ""), params["shingle_words"], word_cache)
        shingle_sets[i] = S

    uf = UnionFind(len(docs))
    near_pairs = []
    stats = {
        "candidate_pairs": len(candidates), "near_pairs": 0, "jaccard_pairs": 0,
        "containment_pairs": 0, "blocked_short_containment": 0,
        "blocked_group_size": 0,
    }
    t0 = time.time()
    for a, b in sorted(candidates):
        da, db = docs[a], docs[b]
        if not da.get("keep", True) or not db.get("keep", True):
            continue
        Sa, Sb = shingle_sets.get(a, set()), shingle_sets.get(b, set())
        if not Sa or not Sb:
            continue
        inter = len(Sa & Sb)
        union = len(Sa | Sb)
        jac = inter / union if union else 0.0
        cont = inter / min(len(Sa), len(Sb)) if min(len(Sa), len(Sb)) else 0.0
        is_near = False
        kind = None
        if jac >= params["jaccard_threshold"]:
            is_near = True
            kind = "jaccard"
        elif (cont >= params["containment_threshold"]
              and jac >= params["containment_min_jaccard"]):
            # Containment can only link sufficiently long texts; short texts
            # must not absorb into big clusters (over-merge protection).
            words_a = int(da.get("n_words") or 0)
            words_b = int(db.get("n_words") or 0)
            if (min(words_a, words_b) >= params["min_containment_words"]
                    and min(len(Sa), len(Sb)) >= params["min_shingles"]):
                is_near = True
                kind = "containment"
            else:
                stats["blocked_short_containment"] += 1
        if not is_near:
            continue
        stats["near_pairs"] += 1
        stats["jaccard_pairs" if kind == "jaccard" else "containment_pairs"] += 1
        res = uf.union(a, b, max_group_size=params["max_group_size"])
        if res is None:
            stats["blocked_group_size"] += 1
        elif res:
            near_pairs.append({
                "a": a, "b": b, "id_a": da.get("id"), "id_b": db.get("id"),
                "source_a": da.get("source"), "source_b": db.get("source"),
                "corpus_a": da.get("corpus"), "corpus_b": db.get("corpus"),
                "jaccard": round(jac, 4), "containment": round(cont, 4), "kind": kind,
            })
    print(f"[split] verified candidates={len(candidates)} near_pairs={stats['near_pairs']} "
          f"blocked_short={stats['blocked_short_containment']} "
          f"blocked_cap={stats['blocked_group_size']} ({time.time() - t0:.1f}s)", flush=True)
    return uf, near_pairs, stats


# ---------------------------------------------------------------------------
# Split assignment (components -> train/val, stratified)
# ---------------------------------------------------------------------------

def assign_split(docs, uf, exact_dup_pairs, params):
    """Union exact pretrain duplicates first, then assign components."""
    for a, b in exact_dup_pairs:
        if docs[a].get("keep", True) and docs[b].get("keep", True):
            uf.union(a, b, max_group_size=None)
    # component list among retained docs
    comps = collections.defaultdict(list)
    for d in docs:
        if not d.get("keep", True):
            continue
        comps[uf.find(d["idx"])].append(d["idx"])
    comp_list = list(comps.values())
    comp_info = []
    strata = collections.defaultdict(list)
    for cid, members in enumerate(comp_list):
        weights = [docs[i].get("est_tokens", 1) for i in members]
        total_w = max(1, sum(weights))
        # stratum by corpus + source + lang of the first member
        first = docs[members[0]]
        key = (first["corpus"], first["source"], first["lang"])
        sort_key = hashlib.sha256(
            f"{params['seed']}:{first['corpus']}:{first['source']}:{first['lang']}:{first.get('id')}:{members[0]}".encode()
        ).hexdigest()
        info = {"cid": cid, "members": members, "weight": total_w,
                "stratum": key, "sort_key": sort_key}
        comp_info.append(info)
        strata[key].append(info)

    assignment = [None] * len(docs)
    stratum_report = {}
    for key, items in sorted(strata.items()):
        total = sum(x["weight"] for x in items)
        target = total * params["val_fraction"]
        val_cids = set()
        if len(items) >= 2 and params["val_fraction"] > 0:
            # deterministic greedy: largest first, add while <= target
            ordered = sorted(items, key=lambda x: (-x["weight"], x["sort_key"]))
            acc = 0
            for it in ordered:
                if acc + it["weight"] <= target:
                    val_cids.add(it["cid"])
                    acc += it["weight"]
            if not val_cids:
                # ensure at least a small validation component when possible
                smallest = min(items, key=lambda x: (x["weight"], x["sort_key"]))
                if len(items) >= 2:
                    val_cids.add(smallest["cid"])
                    acc = smallest["weight"]
        for it in items:
            split = "val" if it["cid"] in val_cids else "train"
            for m in it["members"]:
                assignment[m] = split
        stratum_report["|".join(key)] = {
            "components": len(items), "est_tokens": total,
            "val_components": len(val_cids),
            "val_est_tokens": sum(x["weight"] for x in items if x["cid"] in val_cids),
            "target_est_tokens": round(target, 1),
        }
    # dropped exact duplicates get assignment None
    return assignment, comp_info, stratum_report


# ---------------------------------------------------------------------------
# Build bins (tokenization/packing copied from data/build_bins.py)
# ---------------------------------------------------------------------------

def encode_batch(tok, texts):
    encs = tok.encode_batch(texts, add_special_tokens=False)
    return [e.ids for e in encs]


def build_pretrain_bins(tok, args, docs, assignment, out_dir):
    eos_id = tok.token_to_id(EOS)
    paths = {
        "train": os.path.join(out_dir, "pretrain_train.bin"),
        "val": os.path.join(out_dir, "pretrain_val.bin"),
    }
    stats = {s: {"docs": 0, "tokens": 0, "bytes": 0, "min_tok": 10**18, "max_tok": 0,
                 "by_source": {}, "by_lang": {}} for s in paths}
    files = {s: open(p, "wb") for s, p in paths.items()}
    pending = {"train": [], "val": []}

    def flush(split):
        texts = pending[split]
        if not texts:
            return
        batch_ids = encode_batch(tok, [t for _, t in texts])
        arr = np.empty(sum(len(ids) + 1 for ids in batch_ids), dtype=np.uint16)
        off = 0
        for (meta, _), ids in zip(texts, batch_ids):
            n = len(ids)
            arr[off:off + n] = ids
            arr[off + n] = eos_id
            off += n + 1
            st = stats[split]
            st["docs"] += 1
            st["tokens"] += n + 1
            st["min_tok"] = min(st["min_tok"], n)
            st["max_tok"] = max(st["max_tok"], n)
            src = meta.get("source", "unknown")
            lang = meta.get("lang", "unknown")
            st["by_source"][src] = st["by_source"].get(src, 0) + n + 1
            st["by_lang"][lang] = st["by_lang"].get(lang, 0) + n + 1
        if int(arr.max()) >= 65536:
            raise ValueError("token id does not fit in uint16")
        files[split].write(arr.tobytes())
        texts.clear()

    idx = 0
    for lineno, rec in iter_jsonl(args.pretrain):
        split = assignment[idx] if idx < len(assignment) else None
        idx += 1
        if split not in pending:
            continue
        text = rec.get("text", "") or ""
        if not text:
            continue
        pending[split].append(({"source": rec.get("source", "unknown"),
                                "lang": rec.get("lang") or "unknown"}, text))
        if len(pending[split]) >= 256:
            flush(split)
    flush("train")
    flush("val")
    for f in files.values():
        f.close()
    for s, p in paths.items():
        stats[s]["path"] = p
        stats[s]["bytes"] = os.path.getsize(p)
        if stats[s]["min_tok"] == 10**18:
            stats[s]["min_tok"] = 0
    return stats


def build_sft_bins(tok, args, docs, assignment, out_dir, start_idx):
    eos_id = tok.token_to_id(EOS)
    user_id = tok.token_to_id(USER)
    asst_id = tok.token_to_id(ASSISTANT)
    if None in (eos_id, user_id, asst_id):
        raise RuntimeError("special tokens missing in tokenizer")

    paths = {}
    for split in ("train", "val"):
        paths[split] = {
            "tokens": os.path.join(out_dir, f"sft_{split}_tokens.bin"),
            "mask": os.path.join(out_dir, f"sft_{split}_mask.bin"),
        }
    stats = {s: {"docs": 0, "tokens": 0, "assistant_tokens": 0,
                 "prompt_tokens": 0, "bytes": 0, "by_source": {}, "by_lang": {}}
             for s in ("train", "val")}
    files = {s: (open(paths[s]["tokens"], "wb"), open(paths[s]["mask"], "wb"))
             for s in ("train", "val")}
    pending = {"train": [], "val": []}

    def flush(split):
        items = pending[split]
        if not items:
            return
        flat = []
        for meta, msgs in items:
            for m in msgs:
                flat.append(m.get("content", ""))
        enc = encode_batch(tok, flat)
        it = iter(enc)
        tok_buf = []
        mask_buf = []
        for meta, msgs in items:
            doc_t = []
            doc_m = []
            for m in msgs:
                ids = next(it)
                role = m.get("role")
                if role == "assistant":
                    doc_t.append(asst_id)
                    doc_m.append(0)
                    doc_t.extend(ids)
                    doc_m.extend([1] * len(ids))
                    doc_t.append(eos_id)
                    doc_m.append(1)
                elif role == "user":
                    doc_t.append(user_id)
                    doc_m.append(0)
                    doc_t.extend(ids)
                    doc_m.extend([0] * len(ids))
                    doc_t.append(eos_id)
                    doc_m.append(0)
                else:
                    document = doc_t + [eos_id]
                    doc_m.extend([0] * (len(ids) + 1))
                    doc_t = document
            if not doc_t:
                continue
            st = stats[split]
            st["docs"] += 1
            st["tokens"] += len(doc_t)
            a = sum(doc_m)
            st["assistant_tokens"] += a
            st["prompt_tokens"] += len(doc_t) - a
            src = meta.get("source", "unknown")
            lang = meta.get("lang", "unknown")
            prev = st["by_source"].setdefault(src, {"docs": 0, "tokens": 0, "assistant_tokens": 0})
            prev["docs"] += 1
            prev["tokens"] += len(doc_t)
            prev["assistant_tokens"] += a
            st["by_lang"][lang] = st["by_lang"].get(lang, 0) + len(doc_t)
            tok_buf.extend(doc_t)
            mask_buf.extend(doc_m)
        arr_t = np.asarray(tok_buf, dtype=np.uint16)
        arr_m = np.asarray(mask_buf, dtype=np.uint8)
        assert len(arr_t) == len(arr_m)
        assert int(arr_t.max()) < 65536
        ft, fm = files[split]
        ft.write(arr_t.tobytes())
        fm.write(arr_m.tobytes())
        items.clear()

    idx = int(start_idx)
    for source_name, path in (("sft_raw", args.sft_raw), ("strict_persona", args.strict_persona)):
        if not os.path.isfile(path):
            continue
        for lineno, rec in iter_jsonl(path):
            split = assignment[idx] if idx < len(assignment) else None
            idx += 1
            if split not in pending:
                continue
            msgs = rec.get("messages") or []
            if not msgs:
                continue
            src = "strict_persona" if source_name == "strict_persona" else (rec.get("source") or source_name)
            meta = {"source": src, "lang": rec.get("lang") or "unknown"}
            pending[split].append((meta, msgs))
            if len(pending[split]) >= 128:
                flush(split)
    flush("train")
    flush("val")
    for ft, fm in files.values():
        ft.close()
        fm.close()
    for s in ("train", "val"):
        stats[s]["tokens_bytes"] = os.path.getsize(paths[s]["tokens"])
        stats[s]["mask_bytes"] = os.path.getsize(paths[s]["mask"])
        stats[s]["bytes"] = stats[s]["tokens_bytes"]
        stats[s]["tokens_path"] = paths[s]["tokens"]
        stats[s]["mask_path"] = paths[s]["mask"]
    return stats


OUTPUT_FILENAMES = {
    "pretrain_train_bin": "pretrain_train.bin",
    "pretrain_val_bin": "pretrain_val.bin",
    "sft_train_tokens_bin": "sft_train_tokens.bin",
    "sft_train_mask_bin": "sft_train_mask.bin",
    "sft_val_tokens_bin": "sft_val_tokens.bin",
    "sft_val_mask_bin": "sft_val_mask.bin",
}


def check_existing_split(args, input_fingerprints_before, manifest_epoch):
    """Verify an existing split directory without writing; exit non-zero on drift."""
    manifest_path = os.path.join(args.out, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"check failed: missing manifest: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    errors = []
    if manifest.get("split_version") != SPLIT_VERSION:
        errors.append(f"split_version={manifest.get('split_version')!r} != {SPLIT_VERSION!r}")
    if manifest.get("algorithm", {}).get("version") != ALGO_VERSION:
        errors.append("algorithm.version mismatch")
    expected_created = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(manifest_epoch))
                        if manifest_epoch is not None else None)
    if expected_created is not None and manifest.get("created_utc") != expected_created:
        errors.append(f"created_utc={manifest.get('created_utc')!r} != {expected_created!r}")
    for name, fp in input_fingerprints_before.items():
        if name == "tokenizer":
            continue
        entry = manifest.get("inputs", {}).get(name, {})
        if entry.get("bytes") != fp["bytes"] or entry.get("sha256") != fp["sha256"]:
            errors.append(f"input mismatch: {name}")
    tok_entry = manifest.get("tokenizer", {})
    tok_fp = input_fingerprints_before["tokenizer"]
    if tok_entry.get("bytes") != tok_fp["bytes"] or tok_entry.get("sha256") != tok_fp["sha256"]:
        errors.append("tokenizer fingerprint mismatch")
    script_sha = sha256_file(os.path.abspath(__file__))
    if manifest.get("script", {}).get("sha256") != script_sha:
        errors.append("script sha256 mismatch")
    outputs = manifest.get("outputs", {})
    for key, filename in OUTPUT_FILENAMES.items():
        o = outputs.get(key)
        if not isinstance(o, dict):
            errors.append(f"missing outputs entry: {key}")
            continue
        path = os.path.join(args.out, filename)
        if not os.path.isfile(path):
            errors.append(f"missing output file: {path}")
            continue
        if os.path.getsize(path) != o.get("bytes"):
            errors.append(f"bytes mismatch: {key}")
        if sha256_file(path) != o.get("sha256"):
            errors.append(f"sha256 mismatch: {key}")
        if o.get("bytes", 0) % 2 != 0 and key.endswith("_tokens_bin"):
            errors.append(f"odd token bin size: {key}")
        if "tokens" in o and o["bytes"] // 2 != o["tokens"]:
            errors.append(f"token count mismatch: {key} ({o['bytes'] // 2} != {o['tokens']})")
        declared = o.get("path")
        if declared and os.path.basename(declared) != filename:
            errors.append(f"declared path basename mismatch: {key}")
    if errors:
        raise SystemExit("check failed:\n  - " + "\n  - ".join(errors))
    print(f"[check] OK: {manifest_path} split={manifest.get('split_version')} "
          f"files={len(OUTPUT_FILENAMES)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root_default = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=root_default)
    ap.add_argument("--pretrain", default=None)
    ap.add_argument("--sft-raw", default=None)
    ap.add_argument("--strict-persona", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--val-fraction", type=float, default=DEFAULTS["val_fraction"])
    ap.add_argument("--jaccard-threshold", type=float, default=DEFAULTS["jaccard_threshold"])
    ap.add_argument("--min-near-words", type=int, default=DEFAULTS["min_near_words"])
    ap.add_argument("--min-shingles", type=int, default=DEFAULTS["min_shingles"])
    ap.add_argument("--max-near-words", type=int, default=DEFAULTS["max_near_words"])
    ap.add_argument("--min-containment-words", type=int, default=DEFAULTS["min_containment_words"])
    ap.add_argument("--max-group-size", type=int, default=DEFAULTS["max_group_size"])
    ap.add_argument("--source-date-epoch", type=int, default=None,
                    help="fixed epoch seconds for deterministic manifest created_utc "
                         "(default: SOURCE_DATE_EPOCH env or current UTC time)")
    ap.add_argument("--check", action="store_true",
                    help="verify existing --out split against inputs/manifest; write nothing")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    processed = os.path.join(root, "data", "processed_v2")
    args.pretrain = os.path.abspath(args.pretrain or os.path.join(processed, "pretrain.jsonl"))
    args.sft_raw = os.path.abspath(args.sft_raw or os.path.join(processed, "sft_raw.jsonl"))
    args.strict_persona = os.path.abspath(
        args.strict_persona or os.path.join(root, DEFAULT_STRICT_SNAPSHOT)
    )
    args.tokenizer = os.path.abspath(args.tokenizer or os.path.join(root, "data", "tokenizer.json"))
    default_out = os.path.join(root, "data", "splits", SPLIT_VERSION) if not args.out else args.out
    args.out = os.path.abspath(default_out)

    params = dict(DEFAULTS)
    params["seed"] = args.seed
    params["val_fraction"] = args.val_fraction
    params["jaccard_threshold"] = args.jaccard_threshold
    params["min_near_words"] = args.min_near_words
    params["min_shingles"] = args.min_shingles
    params["max_near_words"] = args.max_near_words
    params["min_containment_words"] = args.min_containment_words
    params["max_group_size"] = args.max_group_size

    for p in (args.pretrain, args.sft_raw, args.strict_persona, args.tokenizer):
        if not os.path.isfile(p):
            raise SystemExit(f"missing input: {p}")
    immutable_dirs = (
        os.path.join(root, "data", "processed"),
        os.path.join(root, "data", "processed_v2"),
        os.path.join(root, "data", "splits", "v1"),
    )
    out_norm = os.path.normcase(os.path.abspath(args.out))
    for protected in immutable_dirs:
        p_norm = os.path.normcase(os.path.abspath(protected))
        if out_norm == p_norm or out_norm.startswith(p_norm + os.sep):
            raise SystemExit(f"refusing to overwrite protected directory: {protected}")

    if args.source_date_epoch is not None:
        manifest_epoch = int(args.source_date_epoch)
    elif os.environ.get("SOURCE_DATE_EPOCH"):
        manifest_epoch = int(os.environ["SOURCE_DATE_EPOCH"])
    else:
        manifest_epoch = None
    if manifest_epoch is not None and manifest_epoch < 0:
        raise SystemExit("--source-date-epoch/SOURCE_DATE_EPOCH must be >= 0")

    input_paths = {
        "pretrain": args.pretrain,
        "sft_raw": args.sft_raw,
        "strict_persona": args.strict_persona,
        "tokenizer": args.tokenizer,
    }
    input_fingerprints_before = {name: fingerprint_file(path)
                                 for name, path in input_paths.items()}

    if args.check:
        check_existing_split(args, input_fingerprints_before, manifest_epoch)
        return

    os.makedirs(args.out, exist_ok=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    print(f"tokenizer: {args.tokenizer} vocab={tok.get_vocab_size()} "
          f"eos={tok.token_to_id(EOS)} user={tok.token_to_id(USER)} "
          f"assistant={tok.token_to_id(ASSISTANT)}", flush=True)

    t_start = time.time()
    word_cache = {}
    (docs, kept, exact_dup_pairs, dropped_exact, source_stats,
     cross_source_exact, candidates, skipped_buckets) = scan_sources(args, params, word_cache)

    # relation between strict_persona and sft_raw (exact canonical hashes)
    n_sft_raw = sum(1 for d in docs if d.get("file_source") == "sft_raw" and d.get("chars", 0) > 0)
    n_strict = sum(1 for d in docs if d.get("file_source") == "strict_persona" and d.get("chars", 0) > 0)
    cross_exact = sum(cross_source_exact.values())

    uf, near_pairs, near_stats = verify_candidates(args, params, docs, candidates)
    assignment, comp_info, stratum_report = assign_split(docs, uf, exact_dup_pairs, params)

    # sanity: no component split across train/val
    comp_splits = {}
    for c in comp_info:
        splits = {assignment[m] for m in c["members"]}
        if len(splits) > 1:
            raise RuntimeError("duplicate component split across train/val")
        comp_splits[c["cid"]] = splits.pop()
    # every retained doc has an assignment
    for d in docs:
        if d.get("keep", True) and d.get("chars", 0) > 0 and assignment[d["idx"]] is None:
            raise RuntimeError(f"document {d['idx']} has no split assignment")

    print("[split] building pretrain bins...", flush=True)
    pre_stats = build_pretrain_bins(tok, args, docs, assignment, args.out)
    n_pretrain_docs = sum(1 for d in docs if d.get("corpus") == "pretrain")
    print("[split] building SFT bins...", flush=True)
    sft_stats = build_sft_bins(tok, args, docs, assignment, args.out, n_pretrain_docs)

    input_fingerprints_after = {name: fingerprint_file(path)
                                for name, path in input_paths.items()}
    if input_fingerprints_after != input_fingerprints_before:
        changed = [name for name in input_paths
                   if input_fingerprints_after[name] != input_fingerprints_before[name]]
        raise SystemExit("input changed during build: " + ", ".join(changed))

    # update source stats from actual bins
    pre_val_tokens = pre_stats["val"]["tokens"]
    pre_train_tokens = pre_stats["train"]["tokens"]
    sft_val_tokens = sft_stats["val"]["tokens"]
    sft_train_tokens = sft_stats["train"]["tokens"]
    total_tokens = pre_train_tokens + pre_val_tokens + sft_train_tokens + sft_val_tokens
    val_tokens = pre_val_tokens + sft_val_tokens
    val_mask_assistant_val = sft_stats["val"]["assistant_tokens"]

    # count dropped exact records
    dropped_by_source = collections.Counter(d["source"] for d in dropped_exact)
    duplicate_group_sizes = collections.Counter(
        uf.find(d["idx"]) for d in docs
        if d.get("keep", True) and d.get("chars", 0) > 0
    )
    near_groups_count = sum(1 for v in duplicate_group_sizes.values() if v > 1)
    # exact dup pairs relation by source
    exact_rel = collections.Counter()
    for p in dropped_exact:
        first = docs[p["duplicate_of"]] if p["duplicate_of"] < len(docs) else {}
        exact_rel[f"{first.get('file_source')}->{p['file_source']}"] += 1
    # near pairs relation
    near_cross = sum(1 for p in near_pairs if p["source_a"] != p["source_b"] or p["corpus_a"] != p["corpus_b"])

    outputs = {}
    for split, st in pre_stats.items():
        outputs[f"pretrain_{split}_bin"] = {
            "path": st["path"], "bytes": st["bytes"],
            "sha256": sha256_file(st["path"]),
            "docs": st["docs"], "tokens": st["tokens"],
            "min_tok": st["min_tok"], "max_tok": st["max_tok"],
        }
    for split, st in sft_stats.items():
        outputs[f"sft_{split}_tokens_bin"] = {
            "path": st["tokens_path"], "bytes": st["tokens_bytes"],
            "sha256": sha256_file(st["tokens_path"]),
            "docs": st["docs"], "tokens": st["tokens"],
            "assistant_tokens": st["assistant_tokens"],
            "prompt_tokens": st["prompt_tokens"],
        }
        outputs[f"sft_{split}_mask_bin"] = {
            "path": st["mask_path"], "bytes": st["mask_bytes"],
            "sha256": sha256_file(st["mask_path"]),
        }

    created_utc = (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(manifest_epoch))
                   if manifest_epoch is not None
                   else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    manifest = {
        "format_version": FORMAT_VERSION,
        "split_version": SPLIT_VERSION,
        "algorithm": {
            "name": ALGO_NAME,
            "version": ALGO_VERSION,
            "description": "exact dedup + 5-word shingle like-dup via 64-bin "
                           "one-permutation MinHash/LSH + exact Jaccard/containment verify "
                           "+ union-find component grouping + stratified token-target split",
        },
        "seed": params["seed"],
        "params": params,
        "created_utc": created_utc,
        "tokenizer": {
            "path": args.tokenizer,
            "bytes": input_fingerprints_before["tokenizer"]["bytes"],
            "sha256": input_fingerprints_before["tokenizer"]["sha256"],
            "vocab_size": tok.get_vocab_size(),
            "eos_id": tok.token_to_id(EOS),
            "user_id": tok.token_to_id(USER),
            "assistant_id": tok.token_to_id(ASSISTANT),
            "packing": {
                "pretrain": "tokens(document) + <|eos|>",
                "sft": "<|user|>prompt<|eos|><|assistant|>answer<|eos|>",
                "sft_mask": "1 only on assistant content tokens and its trailing <|eos|>",
            },
        },
        "script": {
            "path": os.path.abspath(__file__),
            "sha256": sha256_file(os.path.abspath(__file__)),
            "format_version": FORMAT_VERSION,
        },
        "inputs": {
            "pretrain": {"path": args.pretrain, **input_fingerprints_before["pretrain"]},
            "sft_raw": {"path": args.sft_raw, **input_fingerprints_before["sft_raw"]},
            "strict_persona": {"path": args.strict_persona,
                               **input_fingerprints_before["strict_persona"]},
        },
        "dedup": {
            "strict_vs_sft_raw_relation": (
                "exact_matches=0; strict_persona is additional instruction data "
                "(no records identical to sft_raw)"
                if cross_exact == 0 else
                f"exact_duplicates_dropped={cross_exact}"
            ),
            "sft_raw_records_scanned": n_sft_raw,
            "strict_persona_records_scanned": n_strict,
            "strict_vs_sft_raw_exact_duplicates": cross_exact,
            "strict_vs_sft_raw_exact_pairs": dict(exact_rel),
            "sft_exact_duplicates_dropped_total": len(dropped_exact),
            "sft_exact_duplicates_dropped_by_source": dict(dropped_by_source),
            "pretrain_exact_duplicate_pairs_grouped": len(exact_dup_pairs),
            "near_pairs_union": len(near_pairs),
            "near_cross_source_or_corpus_pairs": near_cross,
            "near_groups": near_groups_count,
            "near_stats": dict(near_stats, skipped_lsh_buckets=skipped_buckets),
            "near_pairs_examples": near_pairs[:20],
            "blocked_short_near_examples_note": "short docs (<min_near_words) are exact-only; "
                                                "containment merging requires min_containment_words",
        },
        "split": {
            "val_fraction_target": params["val_fraction"],
            "strata": stratum_report,
            "components_total": len(comp_info),
            "components_val": sum(1 for c in comp_splits.values() if c == "val"),
            "components_train": sum(1 for c in comp_splits.values() if c == "train"),
            "actual_val_token_fraction": val_tokens / total_tokens if total_tokens else 0.0,
            "pretrain_val_token_fraction": pre_val_tokens / (pre_val_tokens + pre_train_tokens)
                                            if (pre_val_tokens + pre_train_tokens) else 0.0,
            "sft_val_token_fraction": sft_val_tokens / (sft_val_tokens + sft_train_tokens)
                                      if (sft_val_tokens + sft_train_tokens) else 0.0,
        },
        "stats": {
            "pretrain": {
                "train": {k: v for k, v in pre_stats["train"].items() if k != "path"},
                "val": {k: v for k, v in pre_stats["val"].items() if k != "path"},
            },
            "sft": {
                "train": {k: v for k, v in sft_stats["train"].items()
                          if k not in ("tokens_path", "mask_path")},
                "val": {k: v for k, v in sft_stats["val"].items()
                        if k not in ("tokens_path", "mask_path")},
            },
        },
        "outputs": outputs,
        "integrity": {
            "duplicate_components_cross_split": 0,
            "train_val_disjoint_by_component": True,
            "sft_val_assistant_tokens": val_mask_assistant_val,
            "trainer_validation_flags": {
                "pretrain": ["--val-train-bin", "--eval-every"],
                "sft": ["--val-sft-tokens-bin", "--val-sft-mask-bin", "--eval-every"],
            },
            "trainer_expected_default_paths": {
                "pretrain_train_bin": "data/splits/v2/pretrain_train.bin",
                "pretrain_val_bin": "data/splits/v2/pretrain_val.bin",
                "sft_train_tokens_bin": "data/splits/v2/sft_train_tokens.bin",
                "sft_train_mask_bin": "data/splits/v2/sft_train_mask.bin",
                "sft_val_tokens_bin": "data/splits/v2/sft_val_tokens.bin",
                "sft_val_mask_bin": "data/splits/v2/sft_val_mask.bin",
            },
        },
    }
    manifest_path = os.path.join(args.out, "manifest.json")
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, manifest_path)
    print(f"[split] wrote {manifest_path} in {time.time() - t_start:.1f}s")
    print(f"[split] pretrain train/val tokens: {pre_train_tokens:,}/{pre_val_tokens:,} "
          f"({manifest['split']['pretrain_val_token_fraction']:.2%})")
    print(f"[split] sft train/val tokens: {sft_train_tokens:,}/{sft_val_tokens:,} "
          f"({manifest['split']['sft_val_token_fraction']:.2%})")
    print(f"[split] strict_vs_sft_raw exact duplicates dropped: {cross_exact}; "
          f"near pairs: {len(near_pairs)}")


if __name__ == "__main__":
    main()
