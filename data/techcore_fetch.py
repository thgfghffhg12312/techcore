#!/usr/bin/env python3
"""TechCore-600M raw-data fetcher.

Downloads ONLY sources listed in manifest.json. Usage:
  python techcore_fetch.py --list
  python techcore_fetch.py --profile core
  python techcore_fetch.py --source docs-rust-book
  python techcore_fetch.py --profile full --cloud hf --hf-repo USER/techcore-raw
  python techcore_fetch.py --verify

Local disk protection: refuses to download if free space - needed < --min-free-gb.
Cloud mode (--cloud hf): downloads one file, uploads it to a HuggingFace dataset
repo, then deletes the local copy unless --keep-local is set.
Uses only Python 3 stdlib for downloading; huggingface_hub is required only for cloud upload.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
UA = "techcore-datacollector/1.0 (+https://github.com/)"


class FetchError(RuntimeError):
    pass


class AuthError(FetchError):
    pass


class DiskSpaceError(FetchError):
    pass


def human(n: float) -> str:
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000.0
    return f"{n:.2f} TB"


def load_manifest() -> dict:
    with open(MANIFEST, "r", encoding="utf-8") as f:
        return json.load(f)


def get_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val:
            return val.strip()
    for p in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path(os.environ.get("HF_HOME", "")) / "token" if os.environ.get("HF_HOME") else None,
    ):
        if p and p.is_file():
            val = p.read_text(encoding="utf-8", errors="ignore").strip()
            if val:
                return val
    return None


def http_json(url: str, token: str | None = None, timeout: int = 40):
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise AuthError(f"HTTP {e.code}: доступ запрещён (gated/private или неверный HF_TOKEN)") from e
        raise FetchError(f"HTTP {e.code} для {url}: {e.read()[:200]!r}") from e


def hf_list_files(source: dict, token: str | None) -> list[dict]:
    dataset = source["dataset"]
    url = f"https://huggingface.co/api/datasets/{dataset}/tree/main?recursive=true"
    try:
        tree = http_json(url, token=token, timeout=60)
    except AuthError as e:
        raise AuthError(
            f"{dataset}: {e}. Примите условия на https://huggingface.co/datasets/{dataset} и задайте HF_TOKEN."
        ) from e
    entries = [
        {"path": x["path"], "size": int(x.get("size") or 0)}
        for x in tree
        if x.get("type") == "file" and x.get("path")
    ]
    if "files" in source:
        wanted = set(source["files"])
        entries = [x for x in entries if x["path"] in wanted]
        found = {x["path"] for x in entries}
        missing = sorted(wanted - found)
        if missing:
            raise FetchError(f"{dataset}: в дереве HF не найдены файлы: {missing}")
    else:
        pats = source.get("patterns") or ["*"]
        entries = [x for x in entries if any(fnmatch.fnmatch(x["path"], p) for p in pats)]
    entries.sort(key=lambda x: x["path"])
    max_files = source.get("max_files")
    if max_files:
        entries = entries[: int(max_files)]
    if not entries:
        raise FetchError(f"{dataset}: фильтр не вернул ни одного файла")
    return entries


def hf_resolve_url(dataset: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{dataset}/resolve/main/{urllib.parse.quote(path)}?download=true"


def safe_relpath(path: str) -> Path:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        raise FetchError(f"небезопасный путь в манифесте/дереве: {path}")
    return Path(*p.parts)


def check_free(local_dir: Path, need_bytes: int, min_free_gb: float) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local_dir).free
    reserve = int(min_free_gb * 1e9)
    if need_bytes > 0 and free - need_bytes < reserve:
        raise DiskSpaceError(
            f"мало места в {local_dir}: свободно {human(free)}, нужно {human(need_bytes)} + резерв {min_free_gb} GB. "
            f"Освободите диск, используйте --cloud hf или уменьшите --min-free-gb осознанно."
        )


def download_http(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    token: str | None = None,
    sha1: str | None = None,
    min_free_gb: float = 10.0,
    retries: int = 4,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    reserve = int(min_free_gb * 1e9)
    need = int(expected_size or 0)
    check_free(dest.parent, need, min_free_gb)

    print(f"    -> {dest.name} ({human(need) if need else 'size ?'})")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            pos = part.stat().st_size if part.exists() else 0
            if expected_size and pos == expected_size:
                part.replace(dest)
                break
            headers = {"User-Agent": UA}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            if pos:
                headers["Range"] = f"bytes={pos}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200)
                mode = "ab" if (pos and status == 206) else "wb"
                if mode == "wb":
                    pos = 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            actual = part.stat().st_size
            if expected_size and actual != expected_size:
                part.unlink(missing_ok=True)
                raise IOError(f"размер не совпал: получено {actual}, ожидалось {expected_size}")
            part.replace(dest)
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise AuthError(
                    f"HTTP {e.code}: gated/private или неверный HF_TOKEN. Для gated-датасетов примите условия на HF."
                ) from e
            if e.code == 416 and expected_size and part.exists() and part.stat().st_size == expected_size:
                part.replace(dest)
                break
            last_err = e
            if e.code == 416:
                part.unlink(missing_ok=True)
            if attempt == retries:
                raise FetchError(f"HTTP {e.code} после {retries} попыток: {url}") from e
            time.sleep(2 ** attempt)
        except Exception as e:  # network errors, size mismatch
            last_err = e
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    else:
        raise FetchError(f"не удалось скачать {url}: {last_err}")

    if sha1:
        h = hashlib.sha1()
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != sha1:
            dest.unlink(missing_ok=True)
            raise FetchError(f"sha1 не совпал для {dest.name}: получено {h.hexdigest()}, ожидалось {sha1}")


def upload_to_hf(local_path: Path, repo_path: str, repo_id: str, token: str) -> None:
    try:
        from huggingface_hub import HfApi
    except Exception as e:
        raise FetchError("для --cloud hf нужен пакет huggingface_hub (pip install huggingface_hub)") from e
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True, token=token)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
    )
    print(f"    ^ uploaded: hf://datasets/{repo_id}/{repo_path}")


def write_log(raw_dir: Path, entry: dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_dir / "_download_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def make_tar_gz(src_dir: Path, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_file, "w:gz") as tar:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                tar.add(p, arcname=str(p.relative_to(src_dir)))


def git_stats(dest: Path, sparse: list[str]) -> tuple[int, int]:
    files = 0
    total = 0
    for sub in sparse:
        base = dest / sub
        if base.is_file():
            files += 1
            total += base.stat().st_size
        elif base.is_dir():
            for p in base.rglob("*"):
                if p.is_file():
                    files += 1
                    total += p.stat().st_size
    return files, total


def process_git(source: dict, args, raw_dir: Path) -> dict:
    name = source["name"]
    dest = raw_dir / name
    sparse = source.get("sparse") or []
    if args.verify:
        if dest.exists() and (dest / ".git").exists():
            files, total = git_stats(dest, sparse)
            ok = files > 0
            print(f"  [{'OK  ' if ok else 'FAIL'}] {name}: {files} файлов, {human(total)}")
            return {"files": files, "bytes": total, "status": "ok" if ok else "fail"}
        print(f"  [FAIL] {name}: нет git-клона в {dest}")
        return {"files": 0, "bytes": 0, "status": "fail"}
    if dest.exists() and (dest / ".git").exists():
        files, total = git_stats(dest, sparse)
        if files > 0:
            print(f"[skip] {name}: уже склонировано ({files} файлов, {human(total)})")
            return {"files": files, "bytes": total, "status": "skipped"}
        shutil.rmtree(dest)

    check_free(raw_dir, int(source.get("est_bytes", 0)) * 3, args.min_free_gb)
    if dest.exists():
        shutil.rmtree(dest)
    cmd = [
        "git", "clone", "--filter=blob:none", "--depth", "1", "--sparse",
        "--branch", source.get("ref", "main"), source["repo"], str(dest),
    ]
    print(f"[git ] {name}: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *sparse], check=True)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    files, total = git_stats(dest, sparse)
    if files == 0:
        raise FetchError(f"{name}: после sparse-checkout нет файлов в {sparse}")
    print(f"    cloned: {files} файлов, {human(total)}")

    cloud_path = None
    if args.cloud == "hf":
        tmp_tar = raw_dir / ".tmp" / f"{name}.tar.gz"
        make_tar_gz(dest, tmp_tar)
        repo_path = f"raw/{name}/{name}.tar.gz"
        upload_to_hf(tmp_tar, repo_path, args.hf_repo, args.hf_token)
        cloud_path = f"hf://datasets/{args.hf_repo}/{repo_path}"
        tmp_tar.unlink(missing_ok=True)
        if not args.keep_local:
            shutil.rmtree(dest)
            print(f"    local copy deleted (cloud: {cloud_path})")
    write_log(raw_dir, {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": name, "kind": "git",
        "repo": source["repo"], "files": files, "bytes": total, "cloud_path": cloud_path,
    })
    return {"files": files, "bytes": total, "status": "ok"}


def process_hf(source: dict, args, raw_dir: Path, token: str | None) -> dict:
    name = source["name"]
    files = hf_list_files(source, token)
    total = sum(f["size"] for f in files)
    if args.verify:
        missing = 0
        for f in files:
            dest = raw_dir / name / safe_relpath(f["path"])
            if not dest.is_file():
                print(f"  [FAIL] {name}: нет файла {f['path']}")
                missing += 1
            elif dest.stat().st_size != f["size"]:
                print(f"  [FAIL] {name}: размер {f['path']} = {dest.stat().st_size}, ожидалось {f['size']}")
                missing += 1
        if missing == 0:
            print(f"  [OK  ] {name}: {len(files)} файлов, {human(total)}")
        return {"files": len(files), "bytes": total, "status": "ok" if missing == 0 else "fail"}

    print(f"[hf  ] {name}: {len(files)} файлов, {human(total)}")
    if args.dry_run:
        return {"files": len(files), "bytes": total, "status": "listed"}

    if args.cloud == "none":
        missing = sum(
            f["size"] for f in files
            if not (raw_dir / name / safe_relpath(f["path"])).is_file()
        )
        check_free(raw_dir, missing, args.min_free_gb)

    done = 0
    for idx, f in enumerate(files, 1):
        rel = safe_relpath(f["path"])
        dest = raw_dir / name / rel
        if args.cloud == "none":
            if dest.is_file() and dest.stat().st_size == f["size"]:
                print(f"  [{idx}/{len(files)}] skip {f['path']}")
                done += 1
                continue
            download_http(
                hf_resolve_url(source["dataset"], f["path"]), dest,
                expected_size=f["size"], token=token, min_free_gb=args.min_free_gb,
            )
            done += 1
            write_log(raw_dir, {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": name, "kind": "hf",
                "dataset": source["dataset"], "path": f["path"], "bytes": f["size"],
            })
        else:
            tmp = raw_dir / ".tmp" / name / rel
            if tmp.is_file() and tmp.stat().st_size == f["size"]:
                print(f"  [{idx}/{len(files)}] using existing temp {f['path']}")
            else:
                download_http(
                    hf_resolve_url(source["dataset"], f["path"]), tmp,
                    expected_size=f["size"], token=token, min_free_gb=args.min_free_gb,
                )
            repo_path = f"raw/{name}/{f['path']}"
            upload_to_hf(tmp, repo_path, args.hf_repo, args.hf_token)
            cloud_path = f"hf://datasets/{args.hf_repo}/{repo_path}"
            if args.keep_local:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp), str(dest))
            else:
                tmp.unlink(missing_ok=True)
            done += 1
            write_log(raw_dir, {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": name, "kind": "hf",
                "dataset": source["dataset"], "path": f["path"], "bytes": f["size"],
                "cloud_path": cloud_path,
            })
    print(f"    done: {done}/{len(files)}")
    return {"files": done, "bytes": total, "status": "ok"}


def process_url(source: dict, args, raw_dir: Path) -> dict:
    name = source["name"]
    dest = raw_dir / name / source["filename"]
    size = int(source.get("expected_bytes", 0))
    if args.verify:
        if not dest.is_file():
            print(f"  [FAIL] {name}: нет файла {dest}")
            return {"files": 0, "bytes": 0, "status": "fail"}
        ok = dest.stat().st_size == size
        if ok and source.get("sha1"):
            h = hashlib.sha1()
            with open(dest, "rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            ok = h.hexdigest() == source["sha1"]
        print(f"  [{'OK  ' if ok else 'FAIL'}] {name}: {human(dest.stat().st_size)}")
        return {"files": 1, "bytes": size, "status": "ok" if ok else "fail"}

    print(f"[url ] {name}: {human(size)} -> {dest}")
    if args.dry_run:
        return {"files": 1, "bytes": size, "status": "listed"}
    if args.cloud == "none" and dest.is_file() and dest.stat().st_size == size:
        print("    skip: уже скачано")
        return {"files": 1, "bytes": size, "status": "skipped"}

    if args.cloud == "none":
        download_http(
            source["url"], dest, expected_size=size, sha1=source.get("sha1"),
            min_free_gb=args.min_free_gb,
        )
        write_log(raw_dir, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": name, "kind": "url",
            "url": source["url"], "bytes": size,
        })
    else:
        tmp = raw_dir / ".tmp" / name / source["filename"]
        download_http(
            source["url"], tmp, expected_size=size, sha1=source.get("sha1"),
            min_free_gb=args.min_free_gb,
        )
        repo_path = f"raw/{name}/{source['filename']}"
        upload_to_hf(tmp, repo_path, args.hf_repo, args.hf_token)
        cloud_path = f"hf://datasets/{args.hf_repo}/{repo_path}"
        if args.keep_local:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), str(dest))
        else:
            tmp.unlink(missing_ok=True)
        write_log(raw_dir, {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": name, "kind": "url",
            "url": source["url"], "bytes": size, "cloud_path": cloud_path,
        })
    return {"files": 1, "bytes": size, "status": "ok"}


def process_manual(source: dict, args, raw_dir: Path) -> dict:
    name = source["name"]
    print(f"[manual] {name}: НЕ скачивается автоматически. {source.get('size_note', '')}")
    if args.verify:
        return {"files": 0, "bytes": 0, "status": "skip"}
    return {"files": 0, "bytes": 0, "status": "manual"}


def select_sources(manifest: dict, args) -> list[dict]:
    by_name = {s["name"]: s for s in manifest["sources"]}
    if args.source:
        names = []
        for n in args.source:
            if n not in by_name:
                raise SystemExit(f"Неизвестный источник: {n}. Доступные: {', '.join(by_name)}")
            names.append(n)
    else:
        if args.profile == "core":
            names = list(manifest["profiles"]["core"])
        elif args.profile == "full":
            names = list(manifest["profiles"]["core"]) + list(manifest["profiles"]["full"])
        elif args.profile == "optional":
            names = list(manifest["profiles"].get("optional", []))
        else:
            raise SystemExit(f"Неизвестный профиль: {args.profile}")
        if args.include_optional:
            names += list(manifest["profiles"].get("optional", []))
    seen = set()
    out = []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(by_name[n])
    return out


def print_list(sources: list[dict], manifest: dict) -> None:
    print(f"{'source':30} {'kind':7} {'profile':13} {'est.size':>12} {'stage':12} flags")
    print("-" * 105)
    total = 0
    for s in sources:
        prof = ",".join(s.get("profiles") or []) or "manual/optional"
        size = s.get("expected_bytes") or s.get("est_bytes") or 0
        total += size
        flags = []
        if s.get("requires_token"):
            flags.append("HF_TOKEN+gate")
        if s.get("kind") == "manual":
            flags.append("manual")
        print(f"{s['name']:30} {s['kind']:7} {prof:13} {human(size):>12} {s.get('stage',''):12} {' '.join(flags)}")
        if s["kind"] in ("hf", "url"):
            pass
        elif s.get("size_note"):
            print(f"    note: {s['size_note']}")
    print("-" * 105)
    print(f"TOTAL estimated download size: {human(total)} ({total} bytes) for {len(sources)} sources")
    print("Sizes are from manifest (verified via API on 2026-12-23); docs sizes are blob sums, not tarball size.")
    print("HF gated sources are skipped without HF_TOKEN; --cloud hf uploads to HF and deletes local files.")


def main() -> int:
    ap = argparse.ArgumentParser(description="TechCore-600M verified-source fetcher")
    ap.add_argument("--profile", choices=["core", "full", "optional"], default="core")
    ap.add_argument("--source", action="append", help="имя источника из manifest.json (можно несколько)")
    ap.add_argument("--include-optional", action="store_true", help="добавить optional-источники к профилю")
    ap.add_argument("--list", "--dry-run", dest="dry_run", action="store_true", help="показать источники и размеры, ничего не скачивать")
    ap.add_argument("--verify", action="store_true", help="проверить уже скачанное в raw_data/")
    ap.add_argument("--cloud", choices=["none", "hf"], default="none", help="hf = скачивать по одному файлу, заливать в HF, удалять локально")
    ap.add_argument("--hf-repo", default=os.environ.get("TECHCORE_HF_REPO", ""), help="USER/REPO для --cloud hf")
    ap.add_argument("--keep-local", action="store_true", help="в cloud-режиме оставлять локальные копии")
    ap.add_argument("--raw-dir", default=os.environ.get("TECHCORE_RAW_DIR", str(HERE / "raw_data")))
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="не опускать свободное место ниже этого порога (GB)")
    args = ap.parse_args()

    manifest = load_manifest()
    sources = select_sources(manifest, args)
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run and not args.verify:
        print_list(sources, manifest)
        if args.profile in ("full", "optional") or args.include_optional:
            free = shutil.disk_usage(raw_dir).free
            est = sum(int(s.get("expected_bytes") or s.get("est_bytes") or 0) for s in sources)
            if args.cloud == "none" and free - est < int(args.min_free_gb * 1e9):
                print(f"\nВНИМАНИЕ: локально не хватит места (free {human(free)}, нужно {human(est)} + резерв {args.min_free_gb} GB).")
                print("Используйте: --cloud hf --hf-repo USER/REPO (нужен HF_TOKEN).")
        return 0

    args.hf_token = get_hf_token()
    token = args.hf_token
    if args.cloud == "hf":
        if not token:
            print("ОШИБКА: --cloud hf требует HF_TOKEN (или huggingface-cli login).", file=sys.stderr)
            return 2
        if not args.hf_repo:
            print("ОШИБКА: --cloud hf требует --hf-repo USER/REPO (или TECHCORE_HF_REPO).", file=sys.stderr)
            return 2

    results = []
    skipped_gated = []
    for s in sources:
        name = s["name"]
        try:
            if s.get("requires_token") and not token:
                print(f"[skip] {name}: нужен HF_TOKEN (gated). Примите условия на https://huggingface.co/datasets/{s.get('dataset')}")
                skipped_gated.append(name)
                continue
            kind = s["kind"]
            if kind == "manual":
                res = process_manual(s, args, raw_dir)
            elif kind == "git":
                res = process_git(s, args, raw_dir)
            elif kind == "hf":
                res = process_hf(s, args, raw_dir, token)
            elif kind == "url":
                res = process_url(s, args, raw_dir)
            else:
                raise FetchError(f"неизвестный kind={kind}")
            results.append((name, res))
        except KeyboardInterrupt:
            print("\nПрервано пользователем.")
            return 130
        except Exception as e:
            print(f"[FAIL] {name}: {e}", file=sys.stderr)
            results.append((name, {"status": "fail", "files": 0, "bytes": 0, "error": str(e)}))

    print("\n=== ИТОГ ===")
    ok = fail = 0
    for name, r in results:
        st = r.get("status")
        if st in ("ok", "skipped"):
            ok += 1
        elif st == "fail":
            fail += 1
        print(f"  {name:30} {st:8} files={r.get('files',0):5} bytes={human(r.get('bytes',0))}")
    if skipped_gated:
        print(f"  SKIPPED (no HF_TOKEN): {', '.join(skipped_gated)}")
    if fail:
        return 1
    if skipped_gated and ok == 0:
        print("Ничего не скачано: все выбранные источники требуют HF_TOKEN.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
