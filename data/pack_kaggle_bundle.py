#!/usr/bin/env python3
"""Pack data/splits/v2 into the Kaggle bundle and write bundle_manifest.json.

The Kaggle bundle is written with stable, relative file names:

  train.bin            <- pretrain_train.bin
  val.bin              <- pretrain_val.bin
  sft_tokens.bin       <- sft_train_tokens.bin
  sft_mask.bin         <- sft_train_mask.bin
  sft_val_tokens.bin   <- sft_val_tokens.bin
  sft_val_mask.bin     <- sft_val_mask.bin
  bundle_manifest.json <- SHA-256 / bytes / token counts / relative sources

Usage:
  python data/pack_kaggle_bundle.py
  python data/pack_kaggle_bundle.py --check
"""

import argparse
import hashlib
import json
import os
import shutil

ROOT_DEFAULT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE_VERSION = "techcore-kaggle-bundle-v2"
FORMAT_VERSION = 1

# (bundle filename, split manifest output key, role, is_mask)
FILES = [
    ("train.bin", "pretrain_train_bin", "pretrain_train", False),
    ("val.bin", "pretrain_val_bin", "pretrain_val", False),
    ("sft_tokens.bin", "sft_train_tokens_bin", "sft_train_tokens", False),
    ("sft_mask.bin", "sft_train_mask_bin", "sft_train_mask", True),
    ("sft_val_tokens.bin", "sft_val_tokens_bin", "sft_val_tokens", False),
    ("sft_val_mask.bin", "sft_val_mask_bin", "sft_val_mask", True),
]
REQUIRED_BUNDLE_FILES = tuple(f[0] for f in FILES)
TRAINER_REL = "trainer/train.py"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel_posix(path, root):
    return os.path.relpath(path, root).replace(os.sep, "/")


def resolve(root, p):
    return os.path.abspath(p if os.path.isabs(p) else os.path.join(root, p))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_split_files(split_dir, manifest):
    errors = []
    for _bname, key, _role, is_mask in FILES:
        entry = manifest.get("outputs", {}).get(key)
        if not isinstance(entry, dict):
            errors.append(f"split manifest missing outputs.{key}")
            continue
        path = os.path.join(split_dir, os.path.basename(entry.get("path", "")))
        if not os.path.isfile(path):
            errors.append(f"missing split output: {path}")
            continue
        if os.path.getsize(path) != entry.get("bytes"):
            errors.append(f"split bytes mismatch: {key}")
        if sha256_file(path) != entry.get("sha256"):
            errors.append(f"split sha256 mismatch: {key}")
        if not is_mask and entry.get("bytes") // 2 != entry.get("tokens"):
            errors.append(f"split token count mismatch: {key}")
    if errors:
        raise SystemExit("split verification failed:\n  - " + "\n  - ".join(errors))


def build_manifest(root, split_dir, bundle_dir):
    split_manifest_path = os.path.join(split_dir, "manifest.json")
    if not os.path.isfile(split_manifest_path):
        raise SystemExit(f"missing split manifest: {split_manifest_path}")
    split_m = load_json(split_manifest_path)
    if split_m.get("split_version") != "v2":
        raise SystemExit(f"expected split_version v2, got {split_m.get('split_version')!r}")
    verify_split_files(split_dir, split_m)

    tok = split_m.get("tokenizer", {})
    tok_path = os.path.join(root, "data", "tokenizer.json")
    if not os.path.isfile(tok_path):
        raise SystemExit(f"missing tokenizer: {tok_path}")
    tok_fp = {"bytes": os.path.getsize(tok_path), "sha256": sha256_file(tok_path)}
    if tok_fp["bytes"] != tok.get("bytes") or tok_fp["sha256"] != tok.get("sha256"):
        raise SystemExit("tokenizer does not match split manifest")

    trainer_src = os.path.join(root, TRAINER_REL)
    trainer_bundle = os.path.join(bundle_dir, TRAINER_REL)
    if not os.path.isfile(trainer_src) or not os.path.isfile(trainer_bundle):
        raise SystemExit(f"missing trainer copy: {trainer_src} / {trainer_bundle}")
    trainer_sha = sha256_file(trainer_src)
    if sha256_file(trainer_bundle) != trainer_sha:
        raise SystemExit("trainer/train.py and kaggle_bundle/trainer/train.py differ")
    trainer_meta = {
        "path": TRAINER_REL,
        "bytes": os.path.getsize(trainer_src),
        "sha256": trainer_sha,
    }

    files = {}
    for bname, key, role, is_mask in FILES:
        o = split_m["outputs"][key]
        src = os.path.join(split_dir, os.path.basename(o["path"]))
        tokens = o["bytes"] if is_mask else o["tokens"]
        files[bname] = {
            "bytes": o["bytes"],
            "sha256": o["sha256"],
            "tokens": tokens,
            "role": role,
            "source": rel_posix(src, root),
        }
    manifest = {
        "format_version": FORMAT_VERSION,
        "bundle_version": BUNDLE_VERSION,
        "split_version": "v2",
        "split_manifest_sha256": sha256_file(split_manifest_path),
        "tokenizer": {
            "path": "data/tokenizer.json",
            "bytes": tok_fp["bytes"],
            "sha256": tok_fp["sha256"],
            "vocab_size": tok.get("vocab_size"),
            "eos_id": tok.get("eos_id"),
            "user_id": tok.get("user_id"),
            "assistant_id": tok.get("assistant_id"),
        },
        "trainer": trainer_meta,
        "files": files,
    }
    return manifest


def check_bundle(root, split_dir, bundle_dir):
    manifest_path = os.path.join(bundle_dir, "bundle_manifest.json")
    if not os.path.isfile(manifest_path):
        raise SystemExit(f"missing bundle manifest: {manifest_path}")
    manifest = load_json(manifest_path)
    errors = []
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("format_version mismatch")
    if manifest.get("bundle_version") != BUNDLE_VERSION:
        errors.append("bundle_version mismatch")
    if manifest.get("split_version") != "v2":
        errors.append("split_version mismatch")
    split_manifest_path = os.path.join(split_dir, "manifest.json")
    if not os.path.isfile(split_manifest_path):
        errors.append(f"missing split manifest: {split_manifest_path}")
    elif sha256_file(split_manifest_path) != manifest.get("split_manifest_sha256"):
        errors.append("split_manifest_sha256 mismatch")
    files = manifest.get("files", {})
    for bname in REQUIRED_BUNDLE_FILES:
        entry = files.get(bname)
        if not isinstance(entry, dict):
            errors.append(f"missing manifest entry: {bname}")
            continue
        path = os.path.join(bundle_dir, bname)
        if not os.path.isfile(path):
            errors.append(f"missing bundle file: {path}")
            continue
        if os.path.getsize(path) != entry.get("bytes"):
            errors.append(f"bytes mismatch: {bname}")
        if sha256_file(path) != entry.get("sha256"):
            errors.append(f"sha256 mismatch: {bname}")
    trainer = manifest.get("trainer", {})
    tpath = os.path.join(bundle_dir, str(trainer.get("path", "")))
    if not os.path.isfile(tpath):
        errors.append("missing bundled trainer")
    elif os.path.getsize(tpath) != trainer.get("bytes") or sha256_file(tpath) != trainer.get("sha256"):
        errors.append("trainer fingerprint mismatch")
    if errors:
        raise SystemExit("bundle check failed:\n  - " + "\n  - ".join(errors))
    print(f"[bundle] check OK: {manifest_path} files={len(REQUIRED_BUNDLE_FILES)}")


def pack(root, split_dir, bundle_dir):
    manifest = build_manifest(root, split_dir, bundle_dir)
    os.makedirs(bundle_dir, exist_ok=True)
    split_m = load_json(os.path.join(split_dir, "manifest.json"))
    for bname, key, _role, _is_mask in FILES:
        src = os.path.join(split_dir, os.path.basename(split_m["outputs"][key]["path"]))
        dst = os.path.join(bundle_dir, bname)
        tmp = dst + ".tmp"
        shutil.copyfile(src, tmp)
        if sha256_file(tmp) != manifest["files"][bname]["sha256"]:
            os.remove(tmp)
            raise SystemExit(f"copy verification failed: {bname}")
        os.replace(tmp, dst)
        print(f"[bundle] {bname}: {manifest['files'][bname]['bytes']} B "
              f"{manifest['files'][bname]['sha256']}")
    manifest_path = os.path.join(bundle_dir, "bundle_manifest.json")
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, manifest_path)
    print(f"[bundle] wrote {manifest_path}")
    check_bundle(root, split_dir, bundle_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--split", default="data/splits/v2")
    ap.add_argument("--bundle", default="kaggle_bundle")
    ap.add_argument("--check", action="store_true",
                    help="verify existing bundle against manifest; write nothing")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    split_dir = resolve(root, args.split)
    bundle_dir = resolve(root, args.bundle)
    if args.check:
        check_bundle(root, split_dir, bundle_dir)
    else:
        pack(root, split_dir, bundle_dir)


if __name__ == "__main__":
    main()
