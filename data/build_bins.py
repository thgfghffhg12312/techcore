#!/usr/bin/env python3
"""Pack tokenized datasets into flat binary files for trainer/train.py.

Outputs (in data/processed/):
  train.bin        uint16 flat token stream from pretrain.jsonl, each document
                   followed by <|eos|> (no padding).
  sft_tokens.bin   uint16 flat token stream from sft_raw.jsonl and
                   sft_strict/strict_persona.jsonl laid out as
                   <|user|>{prompt}<|eos|><|assistant|>{answer}<|eos|>.
  sft_mask.bin     uint8 mask, 1 ONLY on assistant answer tokens including the
                   trailing <|eos|>, 0 on the prompt and role markers.
  bins_meta.json   counts actually written.

Usage: python data/build_bins.py [--root .]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from tokenizers import Tokenizer

EOS = "<|eos|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"


def encode_batch(tok: Tokenizer, texts):
    encs = tok.encode_batch(texts, add_special_tokens=False)
    return [e.ids for e in encs]


def build_train(tok: Tokenizer, src_path: str, dst_path: str, chunk_docs: int = 256):
    eos_id = tok.token_to_id(EOS)
    docs = 0
    tokens = 0
    lens = []
    t0 = time.time()
    with open(dst_path, "wb") as out:
        texts = []
        def flush():
            nonlocal docs, tokens
            if not texts:
                return
            batch_ids = encode_batch(tok, texts)
            arr = np.empty(sum(len(ids) + 1 for ids in batch_ids), dtype=np.uint16)
            off = 0
            for ids in batch_ids:
                n = len(ids)
                arr[off:off + n] = ids
                arr[off + n] = eos_id
                off += n + 1
                tokens += n + 1
                docs += 1
                lens.append(n)
            if int(arr.max()) >= 65536:
                raise ValueError("token id does not fit in uint16")
            out.write(arr.tobytes())
            texts.clear()

        with open(src_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                if not text:
                    continue
                texts.append(text)
                if len(texts) >= chunk_docs:
                    flush()
        flush()
    size = os.path.getsize(dst_path)
    print(f"[train] docs={docs} tokens={tokens} bytes={size} "
          f"mean_tok/doc={tokens / max(1, docs):.1f} elapsed={time.time() - t0:.1f}s")
    return {"docs": docs, "tokens": tokens, "bytes": size, "eos_id": eos_id,
            "min_tok": int(min(lens)) if lens else 0,
            "max_tok": int(max(lens)) if lens else 0}


def iterate_sft(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            msgs = rec.get("messages")
            if not msgs:
                continue
            yield msgs


def build_sft(tok: Tokenizer, sources, tokens_path: str, mask_path: str,
              chunk_docs: int = 128):
    eos_id = tok.token_to_id(EOS)
    user_id = tok.token_to_id(USER)
    asst_id = tok.token_to_id(ASSISTANT)
    assert None not in (eos_id, user_id, asst_id), "special tokens missing"

    stats = {"docs": 0, "tokens": 0, "assistant_tokens": 0, "prompt_tokens": 0,
             "by_source": {}}
    t0 = time.time()

    with open(tokens_path, "wb") as f_tok, open(mask_path, "wb") as f_mask:
        pending = []  # list of (source, msgs)

        def flush():
            if not pending:
                return
            # one encode_batch for all message contents
            flat = []
            for _, msgs in pending:
                for m in msgs:
                    flat.append(m.get("content", ""))
            enc = encode_batch(tok, flat)
            it = iter(enc)
            tok_buf = []
            mask_buf = []
            for source, msgs in pending:
                doc_t = []
                doc_m = []
                for m in msgs:
                    ids = next(it)
                    role = m.get("role")
                    if role == "user":
                        doc_t.append(user_id)
                        doc_m.append(0)
                        doc_t.extend(ids)
                        doc_m.extend([0] * len(ids))
                        doc_t.append(eos_id)
                        doc_m.append(0)
                    elif role == "assistant":
                        doc_t.append(asst_id)
                        doc_m.append(0)
                        doc_t.extend(ids)
                        doc_m.extend([1] * len(ids))
                        doc_t.append(eos_id)
                        doc_m.append(1)
                    else:
                        document = doc_t + [eos_id]
                        doc_m.extend([0] * (len(ids) + 1))
                        doc_t = document
                if not doc_t:
                    continue
                stats["docs"] += 1
                stats["tokens"] += len(doc_t)
                stats["assistant_tokens"] += sum(doc_m)
                stats["prompt_tokens"] += len(doc_t) - sum(doc_m)
                prev = stats["by_source"].setdefault(source, {"docs": 0, "tokens": 0})
                prev["docs"] += 1
                prev["tokens"] += len(doc_t)
                tok_buf.extend(doc_t)
                mask_buf.extend(doc_m)
            arr_t = np.asarray(tok_buf, dtype=np.uint16)
            arr_m = np.asarray(mask_buf, dtype=np.uint8)
            assert len(arr_t) == len(arr_m)
            assert int(arr_t.max()) < 65536
            f_tok.write(arr_t.tobytes())
            f_mask.write(arr_m.tobytes())
            pending.clear()

        for src in sources:
            if not os.path.exists(src):
                print(f"[sft] WARNING: missing {src}, skipped")
                continue
            for msgs in iterate_sft(src):
                pending.append((os.path.basename(src), msgs))
                if len(pending) >= chunk_docs:
                    flush()
        flush()

    stats["tokens_bytes"] = os.path.getsize(tokens_path)
    stats["mask_bytes"] = os.path.getsize(mask_path)
    print(f"[sft] docs={stats['docs']} tokens={stats['tokens']} "
          f"(assistant={stats['assistant_tokens']}, prompt={stats['prompt_tokens']}) "
          f"bytes={stats['tokens_bytes']} elapsed={time.time() - t0:.1f}s")
    for src, s in stats["by_source"].items():
        print(f"[sft]   {src}: docs={s['docs']} tokens={s['tokens']}")
    return stats


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root_default = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=root_default)
    ap.add_argument("--processed-dir", default=None,
                    help="directory with pretrain.jsonl / sft_raw.jsonl (default data/processed)")
    ap.add_argument("--out-dir", default=None,
                    help="directory for bins (default = processed dir)")
    ap.add_argument("--strict-persona", default=None,
                    help="path to strict_persona.jsonl (default data/sft_strict/strict_persona.jsonl)")
    args = ap.parse_args()
    root = os.path.abspath(args.root)

    tok_path = os.path.join(root, "data", "tokenizer.json")
    processed = os.path.abspath(args.processed_dir) if args.processed_dir else os.path.join(root, "data", "processed")
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else processed
    strict_persona = (os.path.abspath(args.strict_persona) if args.strict_persona
                      else os.path.join(root, "data", "sft_strict", "strict_persona.jsonl"))
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tok_path)
    print(f"tokenizer: {tok_path} vocab={tok.get_vocab_size()} "
          f"eos={tok.token_to_id(EOS)} user={tok.token_to_id(USER)} "
          f"assistant={tok.token_to_id(ASSISTANT)}")
    print(f"processed={processed} out={out_dir}")

    train_meta = build_train(
        tok,
        os.path.join(processed, "pretrain.jsonl"),
        os.path.join(out_dir, "train.bin"),
    )

    sft_sources = [
        os.path.join(processed, "sft_raw.jsonl"),
        strict_persona,
    ]
    sft_meta = build_sft(
        tok,
        sft_sources,
        os.path.join(out_dir, "sft_tokens.bin"),
        os.path.join(out_dir, "sft_mask.bin"),
    )

    meta = {"tokenizer": tok_path, "train": train_meta, "sft": sft_meta}
    with open(os.path.join(out_dir, "bins_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(out_dir, "bins_meta.json"))


if __name__ == "__main__":
    main()
