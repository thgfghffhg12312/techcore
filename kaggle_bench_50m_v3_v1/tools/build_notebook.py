#!/usr/bin/env python3
"""Build benchmark_50m_v3_kaggle.ipynb from benchmark_50m_v3.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
SCRIPT = PKG / "benchmark_50m_v3.py"
NOTEBOOK = PKG / "benchmark_50m_v3_kaggle.ipynb"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    script = SCRIPT.read_text(encoding="utf-8")
    old_tail = 'if __name__ == "__main__":\n    raise SystemExit(main())\n'
    new_tail = (
        '# Notebook execution: no CLI args (Jupyter sys.argv contains kernel args);\n'
        '# profile/device/out come from environment defaults or the config cell above.\n'
        '_bench_rc = main([])\n'
        'print(f"[bench] exit_code={_bench_rc}")\n'
        'if _bench_rc != 0:\n'
        '    raise RuntimeError(\n'
        '        f"benchmark failed with exit code {_bench_rc}; inspect warnings and benchmark_report.json"\n'
        '    )\n'
    )
    if old_tail not in script:
        raise RuntimeError("expected __main__ tail not found in benchmark_50m_v3.py")
    nb_code = script.replace(old_tail, new_tail)
    if "raise SystemExit(main())" in nb_code:
        raise RuntimeError("standalone SystemExit tail still present in notebook code")

    md_intro = """# TechCore 50M V3 — бесплатный Kaggle benchmark (TH-09, BENCHMARK_ONLY)

Этот ноутбук **не обучает модель** и **не скачивает данные**. Он измеряет скорость и память одного шага обучения 50M-модели (pretrain/SFT) на **синтетических** батчах (`BENCHMARK_ONLY_SYNTHETIC_NOT_TRAINING_DATA`), чтобы владелец мог оценить ресурсы и время и решить, имеет ли смысл обучение на бесплатном Kaggle GPU.

- Модель: 50M (`d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, d_ff=1408`, vocab 32768), код совпадает с `trainer/train.py` (локальный preflight проверил 39 330 304 параметра и forward parity).
- Профиль по умолчанию: `kaggle_quick` (seq_len 512/2048, micro_batch 1/2/4/8, effective tokens/step pretrain 16384 / SFT 4096, 5 warmup + 20 measured, 1 повтор, fp16 AMP на CUDA + короткий fp32 reference). Это **не** полный Task04 B2.
- Для более полного, но всё ещё не полного B2 профиля (20 warmup + 100 measured, 3 повтора в одном процессе) поменяйте в ячейке ниже `kaggle_quick` на `kaggle_full` — это заметно дольше и расходует бесплатную квоту GPU.
- Настройки Kaggle: **Accelerator: GPU T4 x1 (Free)**; интернет не нужен; датасеты не нужны. Без GPU ноутбук завершится ошибкой, а не зависнет в CPU-прогоне.
- Результаты появятся в `/kaggle/working/benchmark_50m_v3/benchmark_report.json` и `benchmark_report.md` (скачайте их из Output).
- **Это не разрешение на обучение и не одобрение бюджета.** TH-09 числовые параметры/бюджет остаются на утверждении владельца.
"""
    md_after = """## Как читать результат

- `runs` — по каждой конфигурации: median/p90/p95 времени шага, tokens/s, peak VRAM (на GPU), finite loss. Время шага включает H2D-копии, Python-overhead и синхронизации; это не «чистый GPU compute».
- `run_summary` и `warnings` — сколько запусков OK/OOM/ERROR, статус fp32 reference, предупреждения о неполной матрице и отличиях от Task04 B2.
- `projections.plans` — консервативная оценка времени для ориентировочных планов TH-09 `minimal` / `balanced` / `extended` (32.77M/46.94M; 100M/93.88M; 786.61M/140.82M токенов). Использует **минимальный** tokens/s среди OK-конфигов `seq_len=2048`, резерв 25% и отдельные 12-часовые сессии для pretrain/SFT.
- Если хотя бы один запуск `seq_len=2048` не OK, проекции **не рассчитываются** (вместо оптимистичных вердиктов будет причина в `skipped_reason`).
- `fit_verdict_heuristic` — `WITHIN_12H_CONSERVATIVE_ESTIMATE_WITH_RESERVE`, `WITHIN_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE` или `EXCEEDS_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE`; это эвристика по публичным лимитам бесплатного Kaggle (12 ч/сессия, 30 ч/неделя; проверьте актуальные условия), а не бюджет владельца.
- Если `extended` выходит за оценку 30 ч/неделю, а `minimal`/`balanced` укладываются — обучение имеет практический смысл только в меньшем плане (или нужно другое GPU/уменьшение плана), но окончательное решение и числовые лимиты утверждает владелец.
- Локальный CPU smoke (`LOCAL_PREFLIGHT_REPORT.json`) проверяет только работоспособность кода; его tokens/s не являются оценкой Kaggle T4.
"""
    config_code = """import os
# Профиль: kaggle_quick (по умолчанию) или kaggle_full (дольше, 3 повтора).
os.environ.setdefault("TECHCORE_BENCH_PROFILE", "kaggle_quick")
os.environ.setdefault("TECHCORE_BENCH_DEVICE", "auto")
# os.environ.setdefault("TECHCORE_BENCH_OUT", "/kaggle/working/benchmark_50m_v3")
print("TH-09 benchmark ONLY: no training, no data download, cloud_spend_usd=0; requires GPU for kaggle_quick/kaggle_full")
"""
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": md_intro.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": config_code.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": nb_code.splitlines(keepends=True)},
        {"cell_type": "markdown", "metadata": {}, "source": md_after.splitlines(keepends=True)},
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "kaggle": {
                "accelerator": "gpu",
                "dataSources": [],
                "isInternetEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", NOTEBOOK, NOTEBOOK.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
