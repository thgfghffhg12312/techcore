# Ускорение обучения и бюджет памяти (TechCore trainer)

Документ описывает оптимизации `trainer/train.py`, направленные на две цели:
**увеличить tok/s** и **убрать узкие места памяти** при переходе от `micro` к `50m` и `600m`.

> Все числа ниже — **аналитические оценки и результаты CPU-тестов equivalence**.
> Числовые GPU-значения (tok/s, peak VRAM на T4) не утверждены: GPU-бенчмарк TH-09
> ещё не запускался, `owner_approval.json` отсутствует. Подтверждение — только после
> запуска `kaggle_bench_50m_v3_v1/benchmark_50m_v3.py` на GPU.

---

## 1. Где было узкое горлышко

| Место | Проблема | Решение |
|---|---|---|
| `lm_head` + `cross_entropy` | Полный тензор `[B·T, 32768]` логитов + `log_softmax` + `grad_logits`: ~8–12 байт на позицию словаря. Для `50m`, `seq=2048`, `batch=4`: **~2.0 ГБ** только под логиты | `--lm-chunk-size 512` (по умолчанию): чанкованный LM head + CE с `checkpoint` → **~0.12 ГБ** (~17× меньше) |
| Валидация | `evaluate_validation` материализовала все логиты | Тот же чанкованный путь суммы NLL |
| DDP + `--grad-accum` | All-reduce градиентов на **каждом** микробатче (GA раз на шаг) + дублирование grad-буферов | `ddp.no_sync()` на всех микробатчах кроме последнего → **1 all-reduce на шаг**; `gradient_as_bucket_view=True` |
| AdamW | По-элементный Python-цикл обновления весов на CUDA | `fused=True` на CUDA (автоматически, с fallback на старых версиях) |
| GQA `repeat_interleave` | K/V расширялись до `n_heads` и сохранялись для backward | `--native-gqa`: `SDPA(enable_gqa=True)` на torch ≥ 2.5, K/V остаются `n_kv_heads` |
| Подбор конфигурации | Память считалась «на глаз» | `trainer/memory_budget.py`: аналитический расчёт и рекомендация флагов |

### Масштаб экономии логитов (AMP fp16, chunk=512)

| Конфиг | seq | batch | полные логиты | чанкованные |
|---|---:|---:|---:|---:|
| `micro` | 256 | 2 | 0.12 ГБ | 0.12 ГБ (чанк не нужен) |
| `50m` | 512 | 4 | 0.50 ГБ | 0.12 ГБ |
| `50m` | 2048 | 1 | 0.50 ГБ | 0.12 ГБ |
| `50m` | 2048 | 4 | 2.00 ГБ | 0.12 ГБ |
| `600m` | 4096 | 1 | 1.00 ГБ | 0.12 ГБ |

Постоянное состояние на ранг при DDP: **16 байт/параметр** (fp32 веса 4 + grads 4 +
AdamW `m,v` 8; AMP не создаёт отдельный fp32 master, т.к. параметры уже fp32):
`micro` 0.07 ГБ, `50m` 0.59 ГБ, `600m` **8.74 ГБ на каждую GPU**.

---

## 2. Как пользоваться

```bash
# Рекомендация флагов под конкретную видеокарту (без torch/GPU)
python trainer/memory_budget.py --config 50m --seq-len 2048 --batch-size 4 \
    --world-size 2 --vram-gb 16

# Таблица по типовым сценариям
python trainer/memory_budget.py

# Обучение 50M на одной T4 (16 ГБ): чанкованный LM head включён по умолчанию
python trainer/train.py --mode pretrain --config 50m --seq-len 2048 \
    --batch-size 2 --grad-accum 8 --native-gqa --out out_50m

# МногоГПУ: 1 all-reduce на optimizer step, градиентный чекпоинт при нехватке VRAM
torchrun --nproc_per_node=2 trainer/train.py --mode pretrain --config 600m \
    --seq-len 4096 --batch-size 1 --grad-accum 8 \
    --grad-checkpoint --native-gqa --lm-chunk-size 512 --out out_600m

# Отключить чанкование (максимум скорости при запасе VRAM)
... --lm-chunk-size 0
```

Флаги `--lm-chunk-size` и `--native-gqa` внесены в `RESUME_ALLOWED_CHANGE_ARGS`:
можно менять их при resume без нарушения контракта точного возобновления.

---

## 3. Числовая эквивалентность (проверено на CPU)

`tests/test_trainer_efficiency.py` (11 тестов, 1 GPU-тест пропущен на CPU):

- `forward_hidden` + `lm_head` == `forward` **побитово** (max diff `0.0`).
- Loss чанкованного LM head+CE против полного пути: расхождение `< 1e-5`,
  максимум по градиентам всех параметров `< 5.1e-6` (порядок fp32-аккумуляции).
- Native GQA (`enable_gqa=True`) против `repeat_interleave`: max diff `0.0` на CPU.
- 3 шага обучения с `--lm-chunk-size 0` против `7`: веса совпадают в пределах `1.9e-6`.
- Resume с изменением `--lm-chunk-size` проходит валидацию чекпоинта v2.

**Компромисс:** чекпоинт чанка пересчитывает `F.linear + CE` на backward, т.е.
добавляет ~1 проход LM head. При `B·T ≤ chunk_size` дополнительных чанков нет и
используется исходный путь без накладных расходов. На GPU, где FW/BW LM head
дешевле нехватки VRAM (и особенно при `--grad-checkpoint`), это выгодно; на CPU
с большим объёмом RAM можно задать `--lm-chunk-size 0` для максимума tok/s.

---

## 4. 1.5B / 9B: почему DDP не справляется и что делать

**Корень проблемы.** DDP реплицирует на *каждую* GPU полный fp32-статус обучения:
веса 4 B + градиенты 4 B + AdamW `m,v` 8 B = **16 Б/параметр/ранг**. Для целевых
конфигов (оценки `trainer/memory_budget.py`, конфиги помечены `*`):

| Конфиг | Параметры | DDP-статус/ранг | Вывод |
|---|---:|---:|---|
| `1.5b*` (d=2048, L=32, H=32, KV=8, FF=5632) | 1,510,082,560 | **22.50 ГБ** | не влезает в 16 ГБ (T4/P100) даже без активаций |
| `9b*` (d=4096, L=48, H=64, KV=8, FF=12288) | 9,194,311,680 | **137.01 ГБ** | не влезает ни в одну одиночную GPU (A100 40/80 ГБ) |

**Решение — FSDP (ZeRO-3)**: `--fsdp` шардирует веса, градиенты и состояние
оптимизатора по рангам; на GPU в каждый момент времени материализуется только
один слой (fp16) + root-юнит (embed+lm_head).

| Конфиг | Схема | GPU/ранг | CPU RAM/ранг | Пиковая VRAM (аналит.) |
|---|---|---:|---:|---:|
| `1.5b*` | FSDP, 4 GPU | 5.62 ГБ | 0 | ~7.9 ГБ |
| `1.5b*` | FSDP, 8 GPU | 2.81 ГБ | 0 | ~4.7 ГБ |
| `9b*` | FSDP, 8 GPU | 17.13 ГБ | 0 | ~23 ГБ (нужны ≥24 ГБ) |
| `9b*` | FSDP, 16 GPU | 8.56 ГБ | 0 | ~13 ГБ |
| `9b*` | FSDP + CPU offload, 8 GPU | ~0 | **17.13 ГБ** | ~3.4 ГБ GPU |

Запуск:

```bash
# 1.5B на 2xT4 (Kaggle, 16 ГБ) — оффлоад в CPU RAM обязателен
torchrun --nproc_per_node=2 trainer/train.py --mode pretrain --config 600m \
    ... --fsdp --fsdp-cpu-offload --grad-checkpoint --native-gqa

# 9B — только узлы с A100/H100 (8x24+ ГБ) либо 16 GPU
torchrun --nproc_per_node=8 ... --fsdp --grad-checkpoint --native-gqa --lm-chunk-size 512
```

Флаги: `--fsdp` (ZeRO-3), `--fsdp-sharding full|grad_op|hybrid` (hybrid — шардирование
внутри узла, репликация между узлами), `--fsdp-cpu-offload` (шарды в CPU RAM;
**NVMe-оффлоад на каждый шаг отклонён как непригодный** — NVMe 5–7 ГБ/с против
PCIe ~25 ГБ/с и HBM ~ТБ/с, для 9B это 150–220 ГБ перекачки на шаг).

Контракт чекпоинта при FSDP: веса/оптимизатор пишутся **шардировано** через
`torch.distributed.checkpoint` в `out/fsdp_shards/` (ничего не собирается на
rank 0 — fp32-статус 9B это 110–150 ГБ, его нельзя материализовать на одной
GPU), а маленький `checkpoint.pt` хранит args/config/RNG/sampler/scaler и валидируется
тем же контрактом `RESUME_MUST_MATCH_ARGS` (`format: "fsdp"`). Финальный
`model.safetensors` экспортируется в обычном формате (tied-веса сохранены).
`lm_chunk_size`, `native_gqa`, `fsdp*` — в `RESUME_ALLOWED_CHANGE_ARGS`.

Планировщик: `python trainer/memory_budget.py --config 9b* --seq-len 4096 --world-size 8 --vram-gb 16`
сам эскалирует DDP → FSDP → CPU-offload и печатает флаги.

Ограничения (честно):
- **Все числа — аналитика.** Требуется TH-09 на GPU; FSDP-тесты
  (`tests/test_trainer_efficiency.py::FsdpGpuTests`) выполняются только на
  GPU-машине (torch FSDP не работает на CPU, на CPU-ранах `--fsdp` деградирует
  с предупреждением — preflight-скрипты не ломаются).
- 9B на Kaggle (2×T4, ~29 ГБ host RAM) невозможен даже с offload (68 ГБ/ранг).
- `1.5b*`/`9b*` пока существуют только в `memory_budget.py`; конфиги тренера
  не менялись (контракт паритетности).
- DDP-фикс: прямой вызов `forward_hidden` в обход DDP-обёртки ломал `no_sync()`
  (all-reduce на каждом микробатче). Теперь форвард идёт через обёртку —
  подтверждено comm-hook-тестом: 1 all-reduce на шаг вместо 3.
- Throughput 1.5B/9B упирается в данные: 1.5B ≈ 30B токенов (Chinchilla),
  9B ≈ 180B токенов.

## 5. Что остаётся для масштабирования

1. **TH-09 GPU-бенчмарк** — числовые tok/s и peak VRAM на T4; до него все числа выше аналитические.
2. **DDP не шардирует память**: на `600m` каждый ранг держит 8.74 ГБ состояния.
   При переходе к 1.5B/9B нужны FSDP/ZeRO-2/3 (шардирование весов, градиентов и
   состояния оптимизатора), иначе `--batch-size`/`--seq-len` упираются в VRAM.
3. **SSD-оффлоад** не решает проблему: NVMe ~5–7 ГБ/с против PCIe ~25 ГБ/с и HBM
   ~ТБ/с; для 9B это 150–220 ГБ перекачки на шаг. Разумный компромисс — CPU RAM
   offload, лучше — шардирование по GPU. NVMe подходит только для чекпоинтов.
4. **Data-bound**: `50m` имеет ~32.6M токенов против ~0.8–1B по Chinchilla;
   оптимизации trainer не заменяют расширение данных и code-SFT.

---

## 6. Проверка

```bash
python -m unittest tests.test_trainer_efficiency -v   # 21 тест; 3 GPU-теста на CPU пропущены
python -m unittest tests.test_trainer_resume -q

# 2-ранговые функциональные FSDP/DDP-тесты (на GPU-машине):
# FsdpGpuTests: паритет loss FSDP vs DDP, точный sharded-resume, экспорт safetensors
# DdpNoSyncTests: 1 all-reduce на шаг при no_sync (comm-hook счётчик)
```

GPU-тест `CudaMemoryTests.test_chunked_reduces_peak_allocated_vram` автоматически
проверяет `torch.cuda.max_memory_allocated()` для `chunk=0` против `chunk=256` на CUDA.
