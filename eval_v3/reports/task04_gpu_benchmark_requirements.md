# Task 04 — точные требования к GPU benchmark (TH-09 / INFRA-01 / INFRA-02)

**Статус:** `REQUIREMENTS_ONLY_NOT_EXECUTED`  
**GPU benchmark runs:** `gpu_benchmark_runs=0`  
**GPU использовался / арендовался:** нет (`gpu_used=false`, `cloud_spend_usd=0`)  
**Важно:** документ фиксирует, что именно должно быть измерено после одобрения владельцем. Он не проводит GPU benchmark, не выбирает провайдера, не утверждает бюджет и не задаёт численные пороги производительности (их утверждает владелец отдельным решением).

## 1. Предварительные условия (до любого GPU-запуска)

1. Владелец утверждает провайдера/тип GPU, бюджет, план и stop conditions (TH-09, INFRA-01, INFRA-02, Q-C07-09-D1); OD-12 остаётся `NOT_ACTIVATED` до отдельной активации.
2. Есть явное разрешение на benchmark-запуск (не training run); `training_runs=0` сохраняется.
3. Для benchmark используются только одобренные артефакты с зафиксированными SHA-256:
   - целевая 50M V3 модель: `39 330 304` параметра, decoder-only, `d_model=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=2`, `d_ff=1408`, `max_seq_len=2048`, `vocab_size=32768`, tied embeddings, `rope_theta=100000.0`, `eps=1e-5`;
   - один и тот же checkpoint в форматах Python (`model.safetensors` + `config.json`) и Rust (`.tc4`), преобразованный из одних весов; SHA-256 обоих файлов и `config.json` записываются в манифест;
   - `data/tokenizer.json` (SHA-256 `e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2`), контракт special ids `0/6/7`, vocab `32768`;
   - зафиксированные SHA-256 Python/Rust кода и Rust-бинаря `generate_v3`.
4. Локальный CPU smoke (`out_smoke`, 4 489 856 параметров) не является 50M V3 артефактом и не может засчитываться как GPU benchmark 50M.
5. Никакие данные обучения (V3 corpus/bins) не создаются этим benchmark; для training step benchmark допускаются только синтетические/учебные батчи с явной пометкой `BENCHMARK_ONLY_NOT_TRAINING_DATA`, пока V3 build не разрешён.

## 2. Обязательная среда и метаданные каждого запуска

Записать в JSON-манифест benchmark-запуска:

- GPU: vendor, точное имя модели (`NVIDIA T4`, `A100-SXM4-80GB` и т.п.), число GPU, UUID/индекс, VRAM всего/доступно, driver version, CUDA runtime version, `nvidia-smi` вывод;
- CPU/RAM/хост, ОС, Python, PyTorch + CUDA/AMP настройки, Rust `rustc`/`cargo`, версия `generate_v3`;
- SHA-256 и bytes: `model.safetensors`, `config.json`, `model.tc4`, `checkpoint.pt` (если есть), `tokenizer.json`, Rust binary, benchmark-скрипта, Python/Rust eval кода;
- параметры запуска: `gpu_count`, `dtype` (`fp16_amp`/`fp32`), `seq_len`, `micro_batch`, `grad_accum`, `world_size`, `seed`, `warmup_steps`, `measured_steps`, `torch.cuda.max_memory_allocated`, `gpu_benchmark_runs`;
- время старта/окончания UTC, exit code, stderr/stdout логи, признак `benchmark_only=true`, `training_run=false`, `production_evidence_eligible` (true только для реального 50M V3 прогона с одобренной конфигурацией).

Минимально допустимый класс GPU для первого benchmark: **1× NVIDIA T4 16 GB (или письменно одобренный владельцем эквивалент с CUDA)**; для сравнения с 600M-планом отдельно может быть запрошен `A100 80GB`, но 50M benchmark не требует 8 GPU. Kaggle/T4 без подтверждённого доступа не считается доступным GPU.

## 3. B1 — Inference latency/throughput и parity на 50M V3

Цель: измерить реальную скорость и совпадение Python/Rust на целевых 50M весах.

Обязательная матрица:

| Параметр | Требование |
|---|---|
| Backends | `PythonGenerationBackend` и `RustGenerationBackend` на одном 50M checkpoint |
| Устройство | CUDA (`device=cuda`) для Python; Rust binary на той же GPU/хосте; отдельно CPU-reference допустим только как диагностика |
| Задачи | не менее 16 зафиксированных Evaluation V3 prompts: по 1 задаче на каждый из 8 `eos_case` для `ru` и `en` (или все 100 EOS prompts, если позволяет время) |
| Decoding | greedy (`mode=greedy`, `seed=42`), `max_new_tokens` из задачи; sampling — только диагностика с фиксированным seed per backend |
| Повторы | 3 независимых запуска (разные процессы), внутри каждого 1 warmup + 3 измеряемых вызова на задачу |
| Метрики | wall time и internal duration ms (min/median/p90/max), prefill tokens/s, decode tokens/s, generated tokens, prompt tokens, peak VRAM (`torch.cuda.max_memory_allocated/reserved`), CPU RSS, OOM/ошибки |
| Parity | для greedy сравнить `generated_token_ids`, `stop_reason`, `ended_with_eos`, `completion_tokens`, `decoding_steps`, `text`; для 50M зафиксировать расхождения, но не объявлять PASS без утверждённых TH-06 tolerances |
| Contract | каждый результат проходит `validate_generation_record` (`techcore.generation.v1`); metadata содержит SHA-256, params, runtime, counts, finish reason, eos_observed, duration, error |

Дополнительно: prefill scaling на 50M при `seq_len` = 128, 512, 1024, 2048 токенов, batch=1, по 20 измеряемых повторов на точку; записать latency и peak VRAM.

## 4. B2 — Training step benchmark 50M (только после разрешения benchmark)

Цель: получить фактические tokens/s, step time, VRAM и eval throughput для TH-09/INFRA-01/02 без запуска обучения.

Обязательная матрица (каждая конфигурация — отдельный короткий benchmark-процесс):

| Ось | Значения |
|---|---|
| Режим | pretrain step и SFT step (с `labels`/loss mask; маска должна проверяться на корректность) |
| `seq_len` | 512 и 2048 |
| `micro_batch` | 1, 2, 4, 8 (пропускать только при документированном OOM; OOM фиксируется как результат) |
| Накопление | привести к effective tokens/step: pretrain `16 384`, SFT `4 096` (как в baseline V2; владелец может утвердить иные значения) |
| Точность | `fp16_amp` (основной) и `fp32` (1 короткий reference для сверки finite loss) |
| Прогрев/измерение | 20 warmup steps + 100 measured steps на конфигурацию; 3 независимых процесса/повтора |
| Метрики | median/p90/p95 step time ms, tokens/s, effective tokens/s, peak VRAM, CPU RAM, loss finite (no NaN/Inf), throughput scaling от micro_batch, ошибки/OOM |
| Budget-проекция | время на 1M pretrain/SFT токенов; ожидаемое время для minimal/balanced/extended планов TH-09 (32.77M/46.94M; 100M/93.88M; 786.61M/140.82M токенов) с оговоркой, что это оценка по benchmark, а не разрешение на обучение |

Ожидаемые ориентиры из TH-09 audit (только для сравнения, не порог и не PASS): T4 baseline Stage 3/ V2 retrain давал ~21–23 тыс. pretrain tokens/s и ~8.6–9.3 тыс. SFT tokens/s при `seq_len=512`; 50M FLOPs `6·P·D`, T4 FP16 peak 65 TFLOPS. Любое отклонение объясняется в отчёте.

## 5. B3 — Checkpoint / interrupt-resume / storage benchmark

1. Сохранить 50M checkpoint в `safetensors` + `checkpoint.pt` + `config.json` + `.tc4`; измерить bytes, SHA-256 и время сохранения/загрузки (3 повтора).
2. Прервать benchmark-процесс на шаге `N`, возобновить с сохранённого состояния до `N+M`; проверить, что optimizer state, scheduler/step, RNG/sampler state и loss-траектория восстанавливаются детерминированно (сравнить с непрерывным CPU/GPU reference, где применимо). Записать `resume_ok`, расхождение loss, время resume.
3. Измерить скорость чтения token bins/batch (CPU и GPU dataloader) на синтетическом/разрешённом наборе; зафиксировать фактический размер артефактов. Справочно из TH-09 audit: минимальный storage 1812.7–2756.7 MB, balanced 2087.9–3031.9 MB, extended 3602.0–4546.0 MB — эти оценки подлежат проверке после сборки корпуса.

## 6. B4 — Evaluation harness benchmark

- Прогнать 4 Evaluation V3 suites (228 задач) или, минимум, 20 задач на suite (по 10 `ru`/10 `en`), greedy fixed seed, Python и Rust backends на 50M.
- Записать: суммарное время suite, latency p50/p95, tokens/s, peak VRAM, число ошибок/timeout/guard срабатываний, размер evidence pack.
- Автоматические verdicts не выносятся без утверждённых thresholds/протоколов; benchmark сохраняет только сырые измерения.

## 7. B5 — Failure paths и безопасность

Обязательно проверить и записать: OOM при превышении `max_seq_len`/batch, нехватку VRAM, отсутствие CUDA, таймаут, некорректный prompt ID, отсутствие EOS (max_new_tokens), guard/stop reason; все ошибки должны быть fail-closed и не превращаться в PASS. GPU benchmark не должен скачивать данные, принимать ToS, менять owner records или запускать обучение.

## 8. Что должно быть на выходе (deliverable)

Один JSON-отчёт (`techcore.task04.gpu_benchmark.v1`, предлагаемое имя `eval_v3/reports/gpu_benchmark_50m_v3.json`) + сырые логи + SHA-256 манифест, содержащий:

- `status`: `COMPLETED_AWAITING_OWNER_REVIEW` (никогда не `PASS` автоматически);
- `gpu_benchmark_runs`: фактическое число >= 1; `training_runs`: 0; `cloud_spend_usd`: фактическое значение (должно быть 0 до одобрения бюджета);
- `environment`, `artifact_hashes`, `b1_inference`, `b2_training_steps`, `b3_checkpoint_resume`, `b4_eval_harness`, `b5_failure_paths`;
- `owner_thresholds`: `null` / `NEEDS_OWNER`, если владелец не утвердил пороги;
- `limitations` и точный список того, что не измерено.

До выполнения этого benchmark и утверждения владельцем TH-09/INFRA-01/02/бюджета: `gpu_benchmark_runs=0`, `TH-09=OWNER_APPROVED (PARTIAL) / TECHNICAL_VERIFICATION=NOT_VERIFIED`, `INFRA-01/02=BLOCKED_OPEN_NO_AUTO_CLOSURE`, обучение запрещено.
