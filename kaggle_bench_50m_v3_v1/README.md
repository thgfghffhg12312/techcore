# Kaggle benchmark 50M V3 (TH-09, BENCHMARK_ONLY)

**Статус:** ноутбук и скрипт исправлены по ревью, локальный preflight **PASS 6/6** (CPU smoke), GPU benchmark на Kaggle **ещё не запускался** (`gpu_benchmark_runs=0`, `training_runs=0`, `cloud_spend_usd=0`). Локальных credentials Kaggle нет — загрузку в Kaggle выполняет владелец вручную.

## Файлы

| Файл | Назначение |
|---|---|
| `benchmark_50m_v3_kaggle.ipynb` | Готовый ноутбук для загрузки в Kaggle (New Notebook → Import Notebook). |
| `benchmark_50m_v3.py` | Тот же код отдельным скриптом (для локального запуска/CLI). |
| `run_local_preflight.py` | Локальная проверка: notebook-код исполняется на CPU smoke, parity модели с `trainer/train.py`, доступность источников/NOTICE, отсутствие Kaggle credentials. |
| `LOCAL_PREFLIGHT_REPORT.json` | Отчёт локальной проверки `PASS 6/6`; `local_cpu_smoke_only=true`; GPU benchmark не выполнялся. |
| `local_preflight_artifacts/benchmark_out/benchmark_report.{json,md}` | Результат CPU smoke (2 конфига pretrain/sft, seq32); **не** оценка Kaggle T4. |
| `tools/build_notebook.py` | Пересборка ноутбука из `benchmark_50m_v3.py`. |

## Что делает ноутбук

- Модель ровно как в `trainer/train.py`: 50M (`d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, d_ff=1408`, vocab 32768, tied embeddings) — **39 330 304 параметра**; локальный preflight подтвердил совпадение state_dict и forward (max abs diff ≤ 1e-5).
- Профиль по умолчанию `kaggle_quick`: pretrain и SFT, `seq_len` 512 и 2048, `micro_batch` 1/2/4/8, effective tokens/step 16 384 (pretrain) / 4 096 (SFT), 5 warmup + 20 measured, 1 повтор, fp16 AMP на CUDA + короткий fp32 reference. Это **не полный Task04 B2**.
- `kaggle_full`: 20 warmup + 100 measured, 3 повтора в одном процессе (тоже не полный B2: нет 3 независимых процессов; дольше и расходует бесплатную квоту GPU).
- На CPU профили `kaggle_quick`/`kaggle_full` отказываются запускаться (`exit code 2`), чтобы не уйти в многочасовой CPU-прогон; для CPU-проверки есть `local_cpu_smoke` (или явный `--allow-cpu-heavy`).
- Данные — **синтетические** батчи `BENCHMARK_ONLY_SYNTHETIC_NOT_TRAINING_DATA`; реальный V3-корпус/бины не читаются, ничего не скачивается, обучение не запускается.
- `run_summary` и `warnings` показывают OK/OOM/ERROR и отличия от Task04 B2. Если хотя бы один запуск `seq_len=2048` не OK, проекции не считаются (`projections.skipped_reason`), чтобы не выдавать оптимистичные вердикты.
- Статусы: `COMPLETED_AWAITING_OWNER_REVIEW` (всё OK), `COMPLETED_WITH_ERRORS` (часть запусков не OK / fp32 reference failed), `FAILED`; при ошибках exit code ненулевой, ноутбук падает с ошибкой.
- Результат: `/kaggle/working/benchmark_50m_v3/benchmark_report.json` и `benchmark_report.md`; скачать из Output ноутбука.

## Как запустить на Kaggle (бесплатно)

1. Откройте Kaggle → **Create → New Notebook** → **File → Import Notebook** → загрузите `benchmark_50m_v3_kaggle.ipynb`.
2. Справа: **Accelerator → GPU T4 x1** (Free). **Internet: Off** (не нужен), датасеты не нужны. Без GPU ноутбук быстро завершится ошибкой.
3. **Run All**. По умолчанию `kaggle_quick`; для более полного профиля в первой ячейке замените `"kaggle_quick"` на `"kaggle_full"` (осторожно с бесплатной квотой — 30 ч/неделя, сессия до 12 ч; проверьте актуальные лимиты Kaggle).
4. Скачайте `benchmark_report.json` и `benchmark_report.md` и передайте их агенту/владельцу для решения по TH-09.

Локальные Kaggle credentials отсутствуют (`~/.kaggle/kaggle.json` нет, `KAGGLE_USERNAME/KAGGLE_KEY` не заданы) — автоматическая загрузка невозможна и не выполнялась.

## Как понять, «есть ли смысл тратить время»

В отчёте `projections.plans` даёт **консервативную эвристику** часов для ориентировочных планов TH-09 (минимальный 32.77M/46.94M токенов; сбалансированный 100M/93.88M; расширенный 786.61M/140.82M):

- Используется **минимальный** tokens/s среди OK-конфигов `seq_len=2048`, резерв 25% (коэффициент утилизации 0.75) и отдельные 12-часовые сессии для pretrain и SFT.
- `WITHIN_12H_CONSERVATIVE_ESTIMATE_WITH_RESERVE` — оценка с резервом ≤ 12 ч.
- `WITHIN_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE` — ≤ 30 ч/неделя: ориентир на несколько сессий с checkpoint/resume.
- `EXCEEDS_30H_WEEKLY_CONSERVATIVE_ESTIMATE_WITH_RESERVE` — > 30 ч/неделя: на бесплатном Kaggle расширенный план не помещается; имеет смысл только меньший план или другое GPU.

**Важно:** это эвристика по публичным лимитам Kaggle и не бюджет/одобрение владельца. Время шага включает H2D-копии, Python-overhead и host-device синхронизации (не «чистый GPU compute»); проекция не учитывает полный eval, checkpoint/storage, валидацию, токенизацию/данные и простои. Если `extended` не помещается, а `minimal`/`balanced` помещаются — практический смысл есть только в меньшем плане; окончательное решение и числовые параметры TH-09 утверждает владелец отдельно.

## Ограничения

- Это **не полный** Task04 B1–B5 benchmark: измеряется только B2-подобный training step (pretrain/SFT). B1 inference/parity, B3 checkpoint/resume/storage, B4 eval harness, B5 failure paths не покрываются.
- `grad_checkpoint=False`; fp32 reference — только короткая проверка finite loss, не numerical parity с AMP. Повторы идут в одном процессе; независимые процессы не реализованы.
- Измеряется только один GPU (`cuda:0`, `world_size=1`); DDP/2×T4 не измерялись.
- Локальный CPU smoke проверяет только корректность кода; его tokens/s не характерны для Kaggle GPU.
- Отчёт не является production evidence и не разрешает обучение, аренду GPU, закрытие Gate, активацию OD-12 или одобрение TH-09.
