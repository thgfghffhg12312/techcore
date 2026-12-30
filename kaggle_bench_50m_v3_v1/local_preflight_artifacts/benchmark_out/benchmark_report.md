# TechCore 50M V3 — Kaggle/локальный benchmark (B2 training-step, BENCHMARK_ONLY)

- **Статус:** `LOCAL_CPU_SMOKE_ONLY`
- **Профиль:** `local_cpu_smoke`; устройство: `cpu`; torch `2.0.1+cpu`
- **GPU:** нет (CPU)
- **Benchmark-only:** `True`; training_run=`False`; data=`BENCHMARK_ONLY_SYNTHETIC_NOT_TRAINING_DATA`; cloud_spend_usd=0
- **Параметры 50M:** 39330304 (ожидается 39330304, match=True)
- **Запуски:** OK 2/2; OOM 0; ERROR 0; fp32 reference expected=False, ok=None

> Это не обучение и не разрешение на обучение. Числовые лимиты/бюджет TH-09 не утверждены; отчёт предназначен для решения владельца.

## Результаты по конфигурациям

| mode | seq | mb | ga | eff tok/step | step ms (median) | tok/s | peak VRAM GB | loss finite | status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| pretrain | 32 | 1 | 1 | 32 | 450.451 | 71.04 | n/a | True | OK |
| sft | 32 | 1 | 1 | 32 | 429.366 | 74.53 | n/a | True | OK |

## Предупреждения
- Profile local_cpu_smoke is not the full Task04 B2 protocol (requires 20 warmup + 100 measured and 3 independent processes)

## Проекция на планы TH-09 (консервативная оценка, НЕ бюджет)

Проекция не рассчитана: seq_len=2048 metrics unavailable (profile without seq_len=2048; local CPU smoke does not project)

## Ограничения
- Only B2-style training-step throughput/memory is measured; B1 inference/parity, B3 checkpoint/resume/storage, B4 eval harness, B5 failure paths are not covered.
- Batches are synthetic BENCHMARK_ONLY tokens, not V3 data and not real training data; data-loader/storage effects are not measured.
- grad_checkpoint=False only; fp32 reference is a single short finite-loss sanity run on CUDA, not a numerical-parity check against AMP.
- kaggle_quick uses 5 warmup + 20 measured, 1 repeat; kaggle_full uses 20 warmup + 100 measured, 3 repeats but all repeats still run sequentially in one process. Task04 B2 requires 3 independent processes.
- Only a single GPU (cuda:0, world_size=1) is measured; DDP/2xT4 is not measured, and projections refer to 1 GPU only.
- Step timing includes H2D copies, Python overhead and host-device synchronizations caused by per-microbatch loss/finite checks; it is not pure GPU compute time.
- Local CPU smoke is only a correctness check; its throughput is NOT representative of Kaggle GPU or training time. Heavy profiles on CPU are refused unless --allow-cpu-heavy is passed explicitly.
- Projection uses minimum tokens/s across OK seq_len=2048 configs, a 0.75 utilization factor (25% reserve) and per-stage 12h session counts, with TH-09 audit reference token plans; it is a conservative heuristic, not a budget, and still excludes full eval, checkpoint/storage, validation, data/tokenization and interruptions.
- If any seq_len=2048 run is non-OK, projections are withheld instead of reporting optimistic FITS verdicts.
- Free-Kaggle limits (12h/session, 30h/week) are heuristic platform assumptions, not owner-approved budget; verify current Kaggle terms.
- Report is not production evidence and does not authorize training, GPU rental, TH-09 approval, Gate closure or OD-12 activation.

