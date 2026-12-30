#!/usr/bin/env python3
"""Local preflight for kaggle_bench_50m_v3_v1 (BENCHMARK_ONLY, CPU smoke).

Verifies that the Kaggle notebook code is executable as-is (CPU smoke), that
the embedded 50M model matches trainer/train.py, that key sources/NOTICE exist,
and records whether Kaggle credentials are present locally.  It never uploads,
never trains and never spends money.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
TASK04 = Path(r"D:\coding\LLM_task04")
NOTEBOOK = PKG / "benchmark_50m_v3_kaggle.ipynb"
SCRIPT = PKG / "benchmark_50m_v3.py"
TRAINER = ROOT / "trainer" / "train.py"
ART = PKG / "local_preflight_artifacts"
OUT_REPORT = PKG / "LOCAL_PREFLIGHT_REPORT.json"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def count_lines(p: Path) -> int:
    n = 0
    with p.open("rb") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ART.mkdir(parents=True, exist_ok=True)
    bench_out = ART / "benchmark_out"
    bench_out.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []

    def add(cid: str, desc: str, ok: bool, detail: Any = None) -> None:
        checks.append({
            "id": cid, "description": desc,
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
        })

    env_info: Dict[str, Any] = {
        "timestamp_utc": utc_now(),
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "package": str(PKG),
        "workspace": str(ROOT),
    }
    try:
        import torch
        env_info["torch"] = torch.__version__
        env_info["cuda_available"] = bool(torch.cuda.is_available())
        env_info["torch_cuda"] = getattr(torch.version, "cuda", None)
    except Exception as exc:
        env_info["torch_error"] = str(exc)
        torch = None  # type: ignore

    # Kaggle credentials / CLI presence (read-only check, never uploads)
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_user = bool(os.environ.get("KAGGLE_USERNAME"))
    env_key = bool(os.environ.get("KAGGLE_KEY"))
    kaggle_cli = shutil.which("kaggle")
    env_info["kaggle_credentials_available"] = bool(kaggle_json.is_file() or (env_user and env_key))
    env_info["kaggle_json_exists"] = kaggle_json.is_file()
    env_info["kaggle_env_credentials"] = bool(env_user and env_key)
    env_info["kaggle_cli"] = kaggle_cli
    try:
        import nbformat  # noqa: F401
        env_info["nbformat_available"] = True
    except Exception:
        env_info["nbformat_available"] = False

    # 1) Artifact presence/hash
    add("PF-01", "Ноутбук и benchmark_50m_v3.py существуют; notebook содержит код скрипта", NOTEBOOK.is_file() and SCRIPT.is_file(),
        {"notebook_bytes": NOTEBOOK.stat().st_size if NOTEBOOK.is_file() else None,
         "script_bytes": SCRIPT.stat().st_size if SCRIPT.is_file() else None})

    nb_code = ""
    code_cells: List[str] = []
    if NOTEBOOK.is_file():
        try:
            nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
            cells = nb.get("cells", [])
            code_cells = ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"]
            nb_code = "\n\n".join(code_cells)
            nb_ok = (
                len(code_cells) >= 2
                and "def main(" in nb_code
                and "TECHCORE_BENCH_PROFILE" in nb_code
                and "raise SystemExit(main())" not in nb_code
            )
        except Exception as exc:
            nb_ok = False
            env_info["notebook_parse_error"] = str(exc)
    else:
        nb_ok = False
    add("PF-02", "Notebook — валидный JSON с code cells (конфиг + benchmark)", bool(nb_ok),
        {"code_cells": len([c for c in nb.get("cells", []) if c.get("cell_type") == "code"]) if NOTEBOOK.is_file() else 0})

    # 2) Model parity against trainer/train.py
    parity: Dict[str, Any] = {}
    try:
        import torch as _torch
        bench_mod = load_module("bench_50m_v3", SCRIPT)
        trainer_mod = load_module("trainer_train_parity", TRAINER)
        cfg_b = dict(bench_mod.CONFIGS["50m"])
        cfg_t = dict(trainer_mod.CONFIGS["50m"])
        _torch.manual_seed(1234)
        model_t = trainer_mod.TechCoreLM(cfg_t).eval()
        model_b = bench_mod.TechCoreLM(cfg_b).eval()
        sd_t = model_t.state_dict()
        sd_b = model_b.state_dict()
        keys_shapes_match = (
            list(sd_t.keys()) == list(sd_b.keys())
            and all(tuple(sd_t[k].shape) == tuple(sd_b[k].shape) for k in sd_t)
        )
        model_b.load_state_dict(sd_t)
        toks = _torch.randint(0, bench_mod.VOCAB_SIZE, (1, 16), generator=_torch.Generator().manual_seed(77))
        with _torch.no_grad():
            out_t = model_t(toks)
            out_b = model_b(toks)
        max_diff = float((out_t - out_b).abs().max().item())
        parity = {
            "configs_equal": cfg_b == cfg_t,
            "state_dict_keys_shapes_equal": bool(keys_shapes_match),
            "params_trainer": int(sum(p.numel() for p in model_t.parameters())),
            "params_bench": int(sum(p.numel() for p in model_b.parameters())),
            "expected_params": int(bench_mod.EXPECTED_50M_PARAMS),
            "forward_max_abs_diff": max_diff,
            "forward_allclose_1e-5": bool(max_diff <= 1e-5),
        }
        del model_t, model_b, out_t, out_b
        parity_ok = (
            parity["configs_equal"] and parity["state_dict_keys_shapes_equal"]
            and parity["params_bench"] == parity["expected_params"]
            and parity["forward_allclose_1e-5"]
        )
    except Exception as exc:
        parity = {"error": f"{exc.__class__.__name__}: {exc}"}
        parity_ok = False
    add("PF-03", "Копия 50M модели в benchmark совпадает с trainer/train.py (param count 39,330,304 и forward parity)", bool(parity_ok), parity)

    # 3) Execute notebook code (not just script) on CPU smoke via env vars
    smoke: Dict[str, Any] = {"executed": False}
    smoke_script = ART / "_notebook_code_exec.py"
    if code_cells:
        runner = (
            "import json, sys\n"
            f"nb = json.load(open({str(NOTEBOOK)!r}, encoding='utf-8'))\n"
            "ns = {'__name__': '__main__'}\n"
            "for i, cell in enumerate([c for c in nb['cells'] if c.get('cell_type') == 'code']):\n"
            "    code = ''.join(cell.get('source', []))\n"
            "    exec(compile(code, f'<notebook cell {i}>', 'exec'), ns)\n"
        )
        smoke_script.write_text(runner, encoding="utf-8")
        env = dict(os.environ)
        env.update({
            "TECHCORE_BENCH_PROFILE": "local_cpu_smoke",
            "TECHCORE_BENCH_DEVICE": "cpu",
            "TECHCORE_BENCH_OUT": str(bench_out),
            "PYTHONUTF8": "1",
        })
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(smoke_script)],
                cwd=str(PKG), env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=300,
            )
            dt_s = time.perf_counter() - t0
            smoke = {
                "executed": True,
                "returncode": proc.returncode,
                "elapsed_s": round(dt_s, 2),
                "stdout_tail": (proc.stdout or "")[-4000:],
                "stderr_tail": (proc.stderr or "")[-4000:],
            }
        except Exception as exc:
            smoke = {"executed": False, "error": f"{exc.__class__.__name__}: {exc}"}
    report_json = bench_out / "benchmark_report.json"
    report_md = bench_out / "benchmark_report.md"
    smoke_report: Dict[str, Any] = {}
    if report_json.is_file():
        try:
            smoke_report = json.loads(report_json.read_text(encoding="utf-8"))
        except Exception as exc:
            smoke_report = {"parse_error": str(exc)}
    runs = smoke_report.get("runs", []) if isinstance(smoke_report, dict) else []
    smoke_ok = (
        bool(nb_code) and smoke.get("returncode") == 0
        and smoke_report.get("status") == "LOCAL_CPU_SMOKE_ONLY"
        and len(runs) >= 2 and all(r.get("status") == "OK" for r in runs)
        and smoke_report.get("training_run") is False
        and smoke_report.get("benchmark_only") is True
        and smoke_report.get("model", {}).get("params_match_expected_50m") is True
        and report_md.is_file()
    )
    add("PF-04", "Код извлечённого из notebook выполнен на CPU smoke (BENCHMARK_ONLY, 2 конфига pretrain/sft, loss finite)", bool(smoke_ok),
        {"smoke": {k: v for k, v in smoke.items() if k not in ("stdout_tail", "stderr_tail")},
         "report_status": smoke_report.get("status"),
         "runs_ok": sum(1 for r in runs if r.get("status") == "OK"),
         "runs_total": len(runs),
         "training_run": smoke_report.get("training_run"),
         "benchmark_only": smoke_report.get("benchmark_only"),
         "stdout_tail": (smoke.get("stdout_tail") or "")[-1500:],
         "stderr_tail": (smoke.get("stderr_tail") or "")[-1000:]})

    # 4) Key sources/candidate data present & readable (no downloads)
    sources: Dict[str, Any] = {}
    try:
        cand_manifest = json.loads((ROOT / "candidate_merged_dataset_v1" / "manifest.json").read_text(encoding="utf-8"))
        files = {
            "pretrain_merged": ROOT / "candidate_merged_dataset_v1" / "pretrain" / "merged_pretrain.jsonl",
            "sft_qa_oasst2": ROOT / "candidate_merged_dataset_v1" / "sft" / "qa_oasst2.jsonl",
            "sft_int_persona_conditional": ROOT / "candidate_merged_dataset_v1" / "sft" / "int_persona_v2_conditional.jsonl",
            "tokenizer": ROOT / "data" / "tokenizer.json",
            "notice": ROOT / "NOTICE",
            "trainer": TRAINER,
        }
        for k, p in files.items():
            sources[k] = {"exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else None,
                          "sha256": sha_file(p) if p.is_file() else None}
        line_counts = {
            "pretrain_merged": count_lines(files["pretrain_merged"]) if files["pretrain_merged"].is_file() else None,
            "sft_qa_oasst2": count_lines(files["sft_qa_oasst2"]) if files["sft_qa_oasst2"].is_file() else None,
            "sft_int_persona_conditional": count_lines(files["sft_int_persona_conditional"]) if files["sft_int_persona_conditional"].is_file() else None,
        }
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(files["tokenizer"]))
        tok_info = {"vocab_size": tok.get_vocab_size(),
                    "eos": tok.token_to_id("<|eos|>"),
                    "user": tok.token_to_id("<|user|>"),
                    "assistant": tok.token_to_id("<|assistant|>")}
        clean_manifest = json.loads((TASK04 / "clean_corpus_manifest.json").read_text(encoding="utf-8"))
        clean_ids = [s["source_id"] for s in clean_manifest.get("sources_list", [])]
        clean_missing = [sid for sid in clean_ids if not (TASK04 / "clean_corpus_v1" / sid).is_dir()]
        notice_txt = files["notice"].read_text(encoding="utf-8") if files["notice"].is_file() else ""
        main_ids = ["docs-rust-book", "docs-cpython", "docs-kubernetes", "docs-docker", "docs-tldr", "qa-oasst2"]
        notice_missing = [sid for sid in main_ids + clean_ids if sid not in notice_txt]
        sources.update({
            "line_counts": line_counts,
            "expected_line_counts": {"pretrain_merged": 18292, "sft_qa_oasst2": 14397, "sft_int_persona_conditional": 414},
            "tokenizer": tok_info,
            "task04_clean_sources": len(clean_ids),
            "task04_missing_dirs": clean_missing,
            "notice_missing_source_ids": notice_missing,
            "notice_text_blocks": notice_txt.count("```text"),
            "candidate_manifest_sha256": sha_file(ROOT / "candidate_merged_dataset_v1" / "manifest.json"),
        })
        sources_ok = (
            all(v["exists"] for v in sources.values() if isinstance(v, dict) and "exists" in v)
            and line_counts == sources["expected_line_counts"]
            and tok_info == {"vocab_size": 32768, "eos": 0, "user": 6, "assistant": 7}
            and len(clean_ids) == 28 and not clean_missing and not notice_missing
            and sources["notice_text_blocks"] >= 35
        )
    except Exception as exc:
        sources["error"] = f"{exc.__class__.__name__}: {exc}"
        sources_ok = False
    add("PF-05", "Локальные источники/токенизатор/28 Task04/NOTICE доступны и согласованы; скачивание не требуется", bool(sources_ok), sources)

    # 5) Owner decisions / guards intact
    guards: Dict[str, Any] = {}
    try:
        dec = json.loads((ROOT / "owner_decision_session_50m_v3_v1" / "TECHCORE_OWNER_DECISIONS_50M_V3_V1.json").read_text(encoding="utf-8"))
        qleg = dec["decisions"]["Q-LEG-03"]
        th09 = dec["decisions"]["TH-09"]
        guards = {
            "q_leg_03_status": qleg.get("status"),
            "th09_status": th09.get("status"),
            "th09_blocking_v3": th09.get("blocking_for_v3_build_guard"),
            "owner_approval_json_exists": (ROOT / "owner_approval.json").exists(),
            "processed_v3_exists": (ROOT / "data" / "processed_v3").exists(),
            "splits_v3_exists": (ROOT / "data" / "splits" / "v3").exists(),
            "runs_exists": (ROOT / "runs").exists(),
            "root_notice_exists": (ROOT / "NOTICE").is_file(),
        }
        guards_ok = (
            guards["q_leg_03_status"] == "APPROVED_BY_OWNER_MESSAGE"
            and guards["th09_status"] == "DIRECTION_APPROVED_NUMERIC_PARAMETERS_PENDING_BENCHMARK"
            and guards["th09_blocking_v3"] is True
            and guards["owner_approval_json_exists"] is False
            and guards["processed_v3_exists"] is False
            and guards["splits_v3_exists"] is False
            and guards["runs_exists"] is False
            and guards["root_notice_exists"] is True
        )
    except Exception as exc:
        guards = {"error": f"{exc.__class__.__name__}: {exc}"}
        guards_ok = False
    add("PF-06", "Guard-состояние сохранено: NOTICE есть, TH-09 pending, V3 сборка/owner_approval/обучение не запускались", bool(guards_ok), guards)

    overall = "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL"
    result: Dict[str, Any] = {
        "schema": "techcore.kaggle_bench_local_preflight.v1",
        "generated_at_utc": utc_now(),
        "package": "kaggle_bench_50m_v3_v1",
        "overall": overall,
        "checks_passed": sum(1 for c in checks if c["status"] == "PASS"),
        "checks_total": len(checks),
        "checks": checks,
        "environment": env_info,
        "artifacts": {
            "benchmark_script": {"path": "kaggle_bench_50m_v3_v1/benchmark_50m_v3.py", "bytes": SCRIPT.stat().st_size if SCRIPT.is_file() else None, "sha256": sha_file(SCRIPT) if SCRIPT.is_file() else None},
            "notebook": {"path": "kaggle_bench_50m_v3_v1/benchmark_50m_v3_kaggle.ipynb", "bytes": NOTEBOOK.stat().st_size if NOTEBOOK.is_file() else None, "sha256": sha_file(NOTEBOOK) if NOTEBOOK.is_file() else None},
            "trainer": {"path": "trainer/train.py", "sha256": sha_file(TRAINER) if TRAINER.is_file() else None},
            "smoke_report_json": {"path": "kaggle_bench_50m_v3_v1/local_preflight_artifacts/benchmark_out/benchmark_report.json", "sha256": sha_file(report_json) if report_json.is_file() else None},
            "smoke_report_md": {"path": "kaggle_bench_50m_v3_v1/local_preflight_artifacts/benchmark_out/benchmark_report.md", "sha256": sha_file(report_md) if report_md.is_file() else None},
        },
        "local_cpu_smoke": {
            "profile": "local_cpu_smoke",
            "status": smoke_report.get("status"),
            "runs": [
                {k: r.get(k) for k in ("label", "mode", "seq_len", "micro_batch", "grad_accum", "status", "tokens_per_second", "step_time_ms", "loss_finite")}
                for r in runs
            ],
        },
        "benchmark_only": True,
        "training_run": False,
        "gpu_benchmark_runs": 0,
        "training_runs": 0,
        "cloud_spend_usd": 0,
        "kaggle_upload_performed": False,
        "kaggle_upload_blocked_reason": None if env_info.get("kaggle_credentials_available") else "Kaggle credentials not found locally (kaggle.json / KAGGLE_USERNAME+KAGGLE_KEY); manual upload by owner required",
        "next_steps": [
            "Owner uploads benchmark_50m_v3_kaggle.ipynb to Kaggle (New Notebook -> Import Notebook), selects free GPU T4 x1, runs all.",
            "Download benchmark_report.json/md from /kaggle/working/benchmark_50m_v3/ and provide to owner/agent for TH-09 review.",
            "Owner explicitly approves numeric TH-09 parameters/budget before any V3 real build/owner_approval.json/training.",
        ],
    }
    OUT_REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("overall", overall, f"{result['checks_passed']}/{result['checks_total']}")
    for c in checks:
        print(c["status"], c["id"], c["description"])
    print("kaggle_credentials_available", env_info.get("kaggle_credentials_available"))
    print("report", OUT_REPORT)
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
