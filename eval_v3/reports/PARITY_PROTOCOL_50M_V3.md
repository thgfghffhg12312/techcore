# Единый протокол Python/Rust parity для реального 50M V3 checkpoint

**Статус:** `PROTOCOL_ONLY_NOT_EXECUTED_NEEDS_OWNER_TH-06`  
**Реальные 50M V3 артефакты:** отсутствуют (`out_smoke` — 4 489 856 параметров, micro smoke only)  
**`parity_claimed`:** `false` (для micro и для любых будущих наблюдений до одобрения TH-06 владельцем)  
**TH-06:** `NEEDS_OWNER_TH-06`, численные tolerances / L0–L2 политика не утверждены  
**GPU:** локально отсутствует; `gpu_benchmark_runs=0`, `cloud_spend_usd=0`, обучение не запускается

> Этот документ задаёт единый проверяемый контракт для будущего запуска parity на **реальном 50M V3
> checkpoint**. Он не является разрешением на GPU, обучение или production freeze. Micro parity на
> `out_smoke` (12/12 CPU-проверок) **никогда** не называется 50M parity и не может засчитываться как
> evidence для TH-06 / Gate B.

## 1. Область и границы

- Протокол применяется только к одному и тому же реальному 50M V3 checkpoint, представленному в двух
  форматах: Python (`model.safetensors` + `config.json`, опционально `checkpoint.pt`) и Rust
  (`model.tc4`), преобразованному из одних весов.
- Один запуск проверяет: tokenizer/generation контракт, канонические prompt IDs, greedy parity,
  sampling determinism per backend, metadata identity, artifact SHA-256 и воспроизводимость.
- Протокол **не** утверждает пороги TH-06, не выносит PASS/FAIL gate-вердикт, не меняет owner-статусы,
  не запускает обучение, не требует/не арендует GPU и не создаёт training data.
- Micro smoke артефакты (`out_smoke`: 4 489 856 params, config `d_model=128, n_layers=2, max_seq_len=1024`)
  явно не проходят 50M-контракт; отчёт для них имеет `micro_smoke_only=true`,
  `is_real_50m_v3=false`, `scope_label=MICRO_SMOKE_ONLY_NOT_50M_PARITY`.

## 2. Обязательный контракт артефактов и идентичности (fail-closed)

Все проверки выполняются до генерации; любое несоответствие — ошибка, а не предупреждение.

| Объект | Требование |
|---|---|
| Python config (`config.json`) | `vocab_size=32768`, `d_model=512`, `n_layers=8`, `n_heads=8`, `n_kv_heads=2`, `d_ff=1408`, `max_seq_len=2048`, `rope_theta=100000.0`, `tie_word_embeddings=true`, `eps=1e-5`; формула параметров = **39 330 304** |
| Python weights (`model.safetensors`) | суммарное число элементов всех тензоров = **39 330 304**; заголовок safetensors валиден; `__metadata__` (`format`, `step`) и SHA-256/bytes фиксируются; dtype и имена тензоров записываются |
| Rust checkpoint (`model.tc4`) | magic `TC4\x01`, встроенный JSON config парсится и семантически совпадает с Python config по всем архитектурным полям; SHA-256/bytes фиксируются |
| Tokenizer (`data/tokenizer.json`) | SHA-256 `e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2`, vocab `32768`, special ids `<|eos|>=0`, `<|user|>=6`, `<|assistant|>=7`, все 8 special tokens присутствуют |
| Rust binary (`generate_v3`) | SHA-256/bytes фиксируются; `--self-check` возвращает `schema=techcore.generate_v3.selfcheck.v1`, `generation_contract=techcore.generation.v1` |
| Python/Rust eval код | SHA-256 ключевых модулей/бинаря фиксируются в манифесте отчёта |
| Сюита | SHA-256 JSONL-сюиты и всех выбранных задач фиксируются |

При любом отказе контракта отчёт помечается `status=VERIFICATION_FAILED` /
`FAILED_REAL_50M_V3_ARTIFACT_CONTRACT`, `is_real_50m_v3=false`; при строгом запуске
`--require-50m` скрипт завершается с ошибкой `PARITY_REQUIRES_REAL_50M_V3` (exit code 2) до загрузки
моделей. Micro-артефакты и 50M-подобный config без совпадения всех SHA/params/config отклоняются.

## 3. Единый запуск

### 3.1 Строгий режим для реального 50M V3

```powershell
python -X utf8 -m eval_v3.parity_reproducibility `
  --require-50m `
  --model-py <path/to/50m_v3_python_dir> `
  --model-rust <path/to/model.tc4> `
  --tokenizer data/tokenizer.json `
  --rust-binary target/release/generate_v3.exe `
  --suite eval_v3/suites/eos_decoding_v3.jsonl `
  --task-id <task-id> `
  --max-new-tokens <N> --sampling-tokens <M> --benchmark-runs 3 `
  --device cpu `
  --out-json <evidence>/parity_50m.json `
  --out-md <evidence>/parity_50m.md
```

Устройство `device=cpu` является допустимым только как техническая диагностика. Для GPU parity нужен
отдельный owner-approved запуск по `task04_gpu_benchmark_requirements.md`; `--require-50m` сам по себе
не является разрешением на GPU и не меняет `gpu_benchmark_runs=0`.

### 3.2 Micro smoke (не 50M parity)

Запуск без `--require-50m` на `out_smoke` остаётся допустимым только как micro smoke проверка
(`CPU_MICRO_SMOKE_VERIFIED_PARTIAL_NEEDS_OWNER_TH-06`, `micro_smoke_only=true`). Его отчёт обязан
содержать `parity_claimed=false`, `is_real_50m_v3=false`, `micro_smoke_only=true`,
`scope_label=MICRO_SMOKE_ONLY_NOT_50M_PARITY`. Запрещено называть этот результат «50M parity»,
«TH-06 PASS» или production evidence.

## 4. Обязательные проверки одного запуска

1. **Tokenizer/generation contract.** Проверить SHA-256/vocab/special ids токенизатора; для каждой
   выбранной задачи построить канонический prompt дважды и убедиться в детерминизме ID, наличии
   `<|user|>` (6), завершении `<|assistant|>` (7), `generation_marker_pos == len-1`, диапазоне
   `0..32767`; записать SHA-256 списка prompt IDs и tail IDs. Каждый результат генерации проходит
   `validate_generation_record` (`techcore.generation.v1`).
2. **Greedy parity.** Одинаковые prompt IDs, `mode=greedy`, `seed=42` (seed не влияет на greedy),
   одинаковый `max_new_tokens`. Для каждой выбранной задачи сравнить `generated_token_ids`,
   `stop_reason`, `ended_with_eos`, `completion_tokens`, `decoding_steps`, `text`; расхождение
   фиксируется как failure parity-наблюдения (не PASS). Рекомендуемый минимум — все 100 EOS prompts
   или стратифицированно 16+ prompts (8 `eos_case` × `ru`/`en`); для 50M прогона список задач и
   `max_new_tokens` фиксируются до запуска и не меняются между backend'ами.
3. **Sampling comparison.** Для каждого backend отдельно: `mode=sampling`, одинаковый seed и
   параметры; повторить генерацию дважды и проверить per-backend детерминизм. Кросс-backend
   равенство token IDs **не требуется и не ожидается**: Python использует `torch.multinomial`,
   Rust — `xorshift64*`; сравниваются только валидность контракта, детерминизм и (опционально,
   описательно) распределения/метрики после одобрения владельцем. Любая попытка объявить
   стохастическое совпадение token-to-token обязательным — ошибка протокола.
4. **Metadata validation.** Для каждого результата проверить обязательные ключи
   (`backend`, `schema`, `mode`, `seed`, `model_identity`, `params`, `prompt_tokens`,
   `generated_token_count`, `completion_tokens`, `finish_reason`, `eos_observed`, `duration_ms`,
   `error`, `runtime`, `task_id`) и совпадение identity hashes: checkpoint/config/tokenizer для
   Python; model/tokenizer/binary для Rust; `params == 39 330 304`; prompt/completion counts,
   finish/eos, mode/seed, `task_id`, `error=null`; семантика config Python/Rust совпадает
   (`eps` сравнивается с допуском, а не по строковому SHA).
5. **Artifact identity.** В отчёт включить SHA-256/bytes всех артефактов, `config_sha256`,
   `embedded_config_sha256`, `checkpoint_sha256`, `parity_task_prompt_ids_sha256`, commit/дату
   сборки Rust-бинаря (если доступна) и environment (ОС, Python, torch/CUDA, Rust). Проверить, что
   Python `model.safetensors` и Rust `model.tc4` относятся к одному checkpoint (совпадающие config
   и зафиксированный provenance конвертации).
6. **Воспроизводимость.** Не менее 3 независимых запусков/процессов; внутри каждого 1 warmup +
   3 измеряемых вызова на задачу; записывать все сырые токены, метрики, ошибки/OOM/timeout и
   временные метки UTC. Повторный запуск должен давать те же SHA-256 артефактов и те же greedy
   token IDs при неизменных входах.

## 5. Что является и что не является доказательством

- **Техническое наблюдение (не PASS):** отчёт `CPU_50M_V3_OBSERVED_PARTIAL_NEEDS_OWNER_TH-06` с
  `all_checks_ok=true`, `is_real_50m_v3=true`, `parity_claimed=false`, где greedy-поля совпали на
  всех выбранных задачах, metadata/identity валидны, sampling детерминирован per backend.
- **Не доказательство:** micro smoke `out_smoke`; запуск без `--require-50m` на не-50M весах;
  совпадение только на одной короткой задаче без metadata/identity; сравнение sampling token IDs
  между разными RNG; любой автоматический `PASS` без утверждённых TH-06 tolerances/протокола.
- **TH-06 остаётся `NEEDS_OWNER_TH-06`:** численные tolerances и L0–L2 политика утверждаются
  владельцем отдельно; `parity_claimed` в коде всегда `false`; отчёт не закрывает Gate B.
- **Production evidence:** только после явного одобрения владельцем TH-06 и протокола запуска;
  этот документ и скрипт не меняют статусы готовности и не активируют OD-12/Gate B.

## 6. Текущее состояние (Task 05)

| Пункт | Состояние |
|---|---|
| Реальные 50M V3 checkpoint/config/tc4 | отсутствуют (BLOCKED) |
| Micro CPU smoke (`out_smoke`) | 12/12 проверок OK, `micro_smoke_only=true`, **не 50M parity** |
| `--require-50m` на micro | fail-closed `PARITY_REQUIRES_REAL_50M_V3` (проверено тестом) |
| 50M artifact contract helper | реализован: config/params/tokenizer/safetensors-param-count/tc4 embedded config |
| GPU benchmark | `gpu_benchmark_runs=0`, `gpu_used=false`, требования в `task04_gpu_benchmark_requirements.md` |
| TH-06 | `NEEDS_OWNER_TH-06`, thresholds=`null`, `parity_claimed=false` |
