# TechCore — архитектура проекта (как всё работает) + конспект

Дата: 2026-12-23. Источник истины — код в этом репозитории (README/DEVELOPMENT/IMPLEMENTATION_STATUS устарели).

---

## 1. Общая картина

```
raw_data/ (docs-*, qa-*, se-*, без code-the-stack-smol)
   │  techcore_fetch.py / techcore_prep.py
   ▼
processed/
   pretrain.jsonl        23 644 док.  (105.8 МБ текста; 122.1 МБ JSONL)
   sft_raw.jsonl         59 533 пар   (307.3 МБ JSONL)
   sft_strict/strict_persona.jsonl  414 пар
   │
   ├─ train_tokenizer (crates/techcore-tokenizer)  ← учится на pretrain.jsonl
   ▼
data/tokenizer.json      BPE 32768, byte_fallback, 8 спецтокенов, ID 0..7
   │
   │  data/build_bins.py
   ▼
processed/train.bin        31 324 618 токенов uint16  (62 649 236 Б)
processed/sft_tokens.bin   49 463 385 токенов uint16  (98 926 770 Б)
processed/sft_mask.bin     49 463 385 байт   uint8   (49 463 385 Б)
   │
   ├─ pretrain: trainer/train.py --mode pretrain
   │     → out/model.safetensors (F32) + out/config.json + out/checkpoint.pt
   │
   ├─ sft: trainer/train.py --mode sft --init-from <pretrain_dir>
   │     → sft_out/model.safetensors + sft_out/config.json + sft_out/checkpoint.pt
   │
   │  safetensors2tc4 (crates/techcore-quant)
   ▼
model.tc4 (Q4_0 матрицы, Q8_0 эмбеддинги, F32 нормы; заголовок с ModelConfig)
   │
   │  generate (crates/techcore-engine) + data/tokenizer.json
   ▼
greedy-генерация: --prompt ... [--chat] --max-tokens N
```

Крейты workspace: `techcore-common`, `techcore-quant`, `techcore-engine`, `techcore-tokenizer`.
(`techcore-dataprep` и `techcore-server` из старых README не существуют.)

---

## 2. Модель: математика

Llama/Qwen-подобный decoder-only пре-норм трансформер, без bias, tied embeddings.

Обозначения: `V=32768`, `d=d_model`, `L=n_layers`, `H=n_heads`, `KH=n_kv_heads`,
`hd=d/H`, `kv_dim=KH*hd`, `groups=H/KH`, `dff=d_ff`, `theta=rope_theta=100000`,
`eps=1e-5`.

### 2.1 Тензоры (имена в safetensors / .tc4)

| Имя | Форма (torch, row-major) | dtype в .tc4 |
|---|---|---|
| `embed_tokens.weight` | `[V, d]` | Q8_0 |
| `layers.{i}.ln1.weight` | `[d]` | F32 |
| `layers.{i}.wq.weight` | `[d, d]` | Q4_0 |
| `layers.{i}.wk.weight` | `[kv_dim, d]` | Q4_0 |
| `layers.{i}.wv.weight` | `[kv_dim, d]` | Q4_0 |
| `layers.{i}.wo.weight` | `[d, d]` | Q4_0 |
| `layers.{i}.ln2.weight` | `[d]` | F32 |
| `layers.{i}.w1.weight` (gate) | `[dff, d]` | Q4_0 |
| `layers.{i}.w3.weight` (up) | `[dff, d]` | Q4_0 |
| `layers.{i}.w2.weight` (down) | `[d, dff]` | Q4_0 |
| `ln_final.weight` | `[d]` | F32 |

`lm_head.weight` не хранится: он tied с `embed_tokens.weight`. В `train.py`
`self.lm_head.weight = self.embed_tokens.weight` (один Parameter). При сохранении
`dedup_state_dict()` выкидывает все тензоры с общим storage (остаётся
`embed_tokens.weight`): 20 тензоров у micro, 74 у 50m. `--init-from` наоборот
восстанавливает `lm_head.weight <- embed_tokens.weight`.
В `checkpoint.pt` (`torch.save(state_dict)`) лежат оба имени.

Все `nn.Linear` без bias. Матрицы в safetensors — `[out_features, in_features]`,
в `.tc4`/engine layout не меняется: `out[r] = dot(W[r, :], x)`.

### 2.2 Forward (одна последовательность)

```
x = embed_tokens[t]                       # [d]
for layer in layers:
    h  = RMSNorm(x, ln1)                  # eps ВНУТРИ sqrt
    q  = wq(h)                            # [d] = H голов по hd
    k  = wk(h)                            # [kv_dim] = KH голов по hd
    v  = wv(h)
    q, k = RoPE(q, pos), RoPE(k, pos)     # half-split
    k,v: KV-голова g используется для query-голов [g*groups .. (g+1)*groups)
    attn[g] over t=0..pos: softmax(dot(q_head, K[t, kv_head]) / sqrt(hd)) @ V[t, kv_head]
    x = x + wo(attn)                      # pre-norm residual
    h  = RMSNorm(x, ln2)
    x = x + w2(SiLU(w1(h)) * w3(h))       # SwiGLU: w1 gate, w3 up, w2 down
x = RMSNorm(x, ln_final)
logits = embed_tokens.weight @ x          # tied LM head, [V]
```

Точные формулы:
- **RMSNorm**: `out = x / sqrt(mean(x^2) + eps) * weight` (eps внутри sqrt; в
  `verify_math.py`, `train.py`, `kernels::rmsnorm` одинаково).
- **RoPE half-split**: для `i in 0..hd/2`: `freq = pos * theta^(-2i/hd)`;
  `(a, b) = (x[i], x[i+hd/2])`; `x'[i] = a*cos - b*sin`,
  `x'[i+hd/2] = a*sin + b*cos`. Сдвиг только по головам одной размерности.
  В engine `sin_cos` считается на лету (`powf`), в train.py — предвычисленная
  таблица `rope_cos/rope_sin` (f32, non-persistent буферы).
- **GQA**: `kv_head = q_head / groups`; K/V хранятся только `KH` голов.
- **Attention scale**: `1/sqrt(hd)`; causal — только `0..=pos` (engine) /
  `F.scaled_dot_product_attention(..., is_causal=True)` (train).
- **SiLU**: `x / (1 + exp(-x))`; **SwiGLU**: `w2(silu(w1(h)) * w3(h))`.
- **Softmax**: max-subtracted, f32.

Проверено: `verify_math.py` (mini, vocab=512) против Rust-движка даёт
cosine > 0.9999 в F32 и > 0.95 в Q4_0; KV-cache prefill+decode даёт
cosine > 0.9999 с single-pass; SDPA vs ручной attention в train.py — max
abs diff 7.45e-9.

### 2.3 Конфиги (`CONFIGS` в `trainer/train.py`)

| config | d_model | L | H | KH | hd | kv_dim | groups | d_ff | max_seq_len | параметров |
|---|---|---|---|---|---|---|---|---|---|---|
| micro | 128 | 2 | 4 | 2 | 32 | 64 | 2 | 256 | 1024 | 4 489 856 (4.49 M) |
| 50m | 512 | 8 | 8 | 2 | 64 | 128 | 4 | 1408 | 2048 | 39 330 304 (39.33 M) |
| 600m | 1536 | 22 | 24 | 4 | 64 | 256 | 6 | 4096 | 4096 | 586 747 392 (586.7 M) |

`vocab_size=32768`, `rope_theta=100000.0`, `tie_word_embeddings=true`, `eps=1e-5`.
При старте `train.py` берёт `max(cfg.max_seq_len, args.seq_len)` и пишет это в
`config.json` (и в `.tc4` header).

Параметры считаются как `V*d + d + L*(2*d*d + 2*d*kv_dim + 3*d*dff + 2*d)`
(эмбеддинг + ln_final + слои; lm_head бесплатно).

### 2.4 Память (расчётно, f32 KV-cache)

- KV-cache: `2 * L * max_seq_len * kv_dim * 4` байт (K и V, f32):
  micro 1.0 МБ, 50m 16.78 МБ, 600m 184.55 МБ.
- Веса в `.tc4`: Q4_0 = 20 Б на 32 значения (0.625 Б/пар.), Q8_0 = 36 Б на 32
  (1.125 Б/пар.), нормы F32:
  - micro: embed 4.72 МБ + матрицы 0.18 МБ ≈ **4.91 МБ** (измерено)
  - 50m: embed 18.87 + матрицы 14.09 + нормы 0.03 ≈ **33.0 МБ** (расчёт)
  - 600m: embed 56.6 + матрицы 335.2 + нормы 0.28 ≈ **392 МБ** (расчёт)
- f32 `model.safetensors`: micro 17.96 МБ (20 тензоров), 50m 157.33 МБ
  (74 тензора). Полный `checkpoint.pt` 50m — 472 МБ (веса + AdamW state).

---

## 3. Токенизатор (`crates/techcore-tokenizer`)

- Rust-крейт `tokenizers = 0.21.x` (`default-features = false, features=["fancy-regex"]`, без onig).
- BPE, ровно **32 768** токенов: 8 спецтокенов + 256 byte-fallback `<0x00>..<0xFF>`
  + обычные токены/мерджи. `BPE::builder().byte_fallback(true)`.
- Спецтокены (atomic, регистрируются как special: `AddedToken::from(s, true)`),
  порядок/ID зафиксированы:
  `0 <|eos|>`, `1 <|fim_prefix|>`, `2 <|fim_suffix|>`, `3 <|fim_middle|>`,
  `4 <|think|>`, `5 </|think|>`, `6 <|user|>`, `7 <|assistant|>`.
  В JSON сохранены как added tokens (спецтокены не матчатся pre-tokenizer'ом).
- Pre-tokenizer: `Split(Regex(r"\s+|[0-9]"), Isolated)` → каждая цифра отдельный
  чанк (`"123"` → `["1","2","3"]`, 3 токена), каждый пробельный run отдельный
  чанк (`"    let"` → `["    ", "let"]`, отступы не слипаются с ключевым словом).
- Обучение: `BpeTrainer` (vocab_size=32768, min_frequency=2), 256 байтовых
  токенов передаются как обычные added tokens в тренер, но special-токенами в
  готовом tokenizer'е не являются (иначе `skip_special_tokens` съедал бы байты).
  Тренер режет текст той же логикой `split_chunks()`.
- Decoder: `Sequence([ByteFallback, Fuse])` — любой UTF-8 round-trip.
- API: `TechCoreTokenizer::{from_file, from_json, encode(&str)->Vec<u32>,
  decode(&[u32])->String, decode_raw, token_id, eos_id, vocab_size, save, ...}`.
  `encode` — без добавления спецтокенов; `decode` — `skip_special_tokens=true`.
- Бинарь: `train_tokenizer <input.jsonl> <output.json> [vocab_size]` (читает поле `text`).
- Обучен на `processed/pretrain.jsonl` → `data/tokenizer.json` (1 079 115 Б).
- Python-скрипты (`build_bins.py`) используют пакет `tokenizers==0.21.4`
  (`encode_batch(..., add_special_tokens=False)`); версия 0.14 не читает этот JSON,
  1.0 ломает API.
- Тесты: 5 юнит (roundtrip RU, Rust/Python, цифры, спецтокены, редкие UTF-8) +
  4 интеграционных на реальном `data/tokenizer.json` (vocab/спецтокены, "123"=3,
  отступы, roundtrip).

---

## 4. Данные и бинарники

### 4.1 Сыр/обработка
- `data/raw_data/`: `docs-cpython`, `docs-docker`, `docs-kubernetes`, `docs-mdn-en`,
  `docs-mdn-ru`, `docs-rust-book`, `docs-tldr`, `qa-*`, `se-*`.
  `code-the-stack-smol` **отсутствует** (gated, без HF-токена не скачивался).
- `techcore_prep.py`: docs → `processed/pretrain.jsonl` (очистка markdown/rst);
  OASST2, ru_stackoverflow, StackExchange → `processed/sft_raw.jsonl` (пары
  `messages` user/assistant); Habr → `quarantine.jsonl`
  (2.8 ГБ, не используется); `prep_stats.json`.
- `sft_strict/strict_persona.jsonl` — 414 пар (207 RU / 207 EN) по категориям
  off_topic / wrong_fact / hallucination_trap / persona_baseline.

### 4.2 `data/build_bins.py`

- `train.bin`: uint16, документы из `pretrain.jsonl` подряд, после каждого —
  `<|eos|>` (id 0), без padding. Итог: **23 644 док., 31 324 618 токенов,
  62 649 236 байт**; min 73 / max 118 431 токенов на док.
- `sft_tokens.bin` + `sft_mask.bin`: документы из `sft_raw.jsonl` (59 533) и
  `strict_persona.jsonl` (414), всего **59 947 док., 49 463 385 токенов**
  (assistant 30 264 940, prompt 19 198 445).
  Каждое сообщение раскладывается:
  - user: `<|user|>` (mask 0) + prompt-токены (0) + `<|eos|>` (0)
  - assistant: `<|assistant|>` (0) + answer-токены (1) + `<|eos|>` (1)
  mask — uint8 0/1, длина = длине токенов.
- `bins_meta.json` — счётчики и абсолютный путь к tokenizer (только информация;
  trainer его не читает).

### 4.3 SFT-метка в trainer

Для окна `s = random(0 .. len-seq-2)`:
```
x = tokens[s   : s+T]
y_raw = tokens[s+1 : s+T+1]
m = mask  [s+1 : s+T+1]
y = where(m == 1, y_raw, -100)
loss = F.cross_entropy(logits.view(-1, V), y.view(-1), ignore_index=-100)
```
Т.е. веса получают градиент только за предсказание токенов ответа ассистента,
включая завершающий `<|eos|>`. Первый токен ответа предсказывается из
`<|assistant|>`. Маркеры ролей, промпт и `<|eos|>` пользователя — `-100`.
Бачер отбрасывает окна без единой `1` в маске (до 32 попыток, затем скан).

---

## 5. Обучение (`trainer/train.py`)

### 5.1 Модель
`RMSNorm`, `apply_rope` (half-split через `cos/sin [1,T,1,hd/2]`), `Layer`
(`ln1,wq,wk,wv,wo,ln2,w1,w3,w2`), `TechCoreLM` (`embed_tokens`, `layers`,
`ln_final`, `lm_head` с tied weight). 1:1 с engine/verify_math.
SDPA `F.scaled_dot_product_attention(q,k,v,is_causal=True)`.
Grad checkpoint: `torch.utils.checkpoint.checkpoint(layer, x, cos, sin, use_reentrant=False)`
включается флагом `--grad-checkpoint` (только в training).

Инициализация: нормы = 1; `wo.weight`/`w2.weight` ~ N(0, 0.02/sqrt(2L));
остальные веса ~ N(0, 0.02).

### 5.2 Оптимизация
- AdamW `betas=(0.9, 0.95)`, `lr=--lr`, `weight_decay=--weight-decay` (0.1)
  только для 2D-матриц кроме `embed_tokens`/`lm_head`; нормы и эмбеддинги — wd=0.
- LR: `warmup = --warmup` или `max(1, min(100, int(0.03*max_steps)))`;
  линейный разогрев `(step+1)/warmup * base_lr`, затем косинус до
  `min_lr_ratio * base_lr` (0.1).
- AMP: на CUDA `torch.amp.autocast("cuda", dtype=float16)` + `GradScaler`
  (fallback на `torch.cuda.amp.*` для torch 2.0); на CPU — чистый f32.
  Потеря делится на `grad_accum`, `scaler.step/update`.
- Non-finite loss → `RuntimeError` (стоп).
- DDP: если задан env `RANK` (`torchrun`), `init_process_group` nccl на GPU /
  gloo на CPU, `DistributedDataParallel`; сиды данных `seed + rank`.
- Логи: `step k/N | loss | lr | tok/s | s`. `tokens_per_step = seq_len *
  batch * grad_accum * world_size`.

### 5.3 CLI (главные аргументы)

| Аргумент | Смысл |
|---|---|
| `--mode pretrain\|sft` | режим |
| `--config micro\|50m\|600m` | архитектура |
| `--seq-len`, `--batch-size`, `--grad-accum`, `--max-steps`, `--lr` | гиперпараметры |
| `--train-bin PATH` | явный путь к train.bin (иначе `<data-dir>/train.bin`) |
| `--sft-tokens-bin PATH`, `--sft-mask-bin PATH` | явные пути SFT (иначе из `--data-dir`) |
| `--data-dir DIR` | fallback-каталог (по умолчанию `<repo>/data/processed`) |
| `--out DIR` | куда писать checkpoint.pt / model.safetensors / config.json |
| `--init-from PATH` | только веса из pretrain `model.safetensors` (или директории): строгая проверка ключей/форм, tied `lm_head.weight <- embed_tokens.weight`, `step=0`, свежий optimizer, LR из `--lr` |
| `--resume PATH` | полное продолжение: веса + optimizer + step из `checkpoint.pt` (или директории) |
| `--save-every N` | сохранять артефакты каждые N шагов (по умолчанию 250; 0 = только в конце) |
| `--grad-checkpoint` | активационный чекпоинтинг |
| `--device auto\|cpu\|cuda`, `--seed`, `--log-every`, `--warmup`, `--min-lr-ratio`, `--weight-decay`, `--threads` | прочее |

`--init-from` и `--resume` — взаимоисключающая группа argparse. Абсолютных
путей в коде нет (`ROOT` от `__file__`), запуск из любой cwd работает.

### 5.4 Сохранение
- `model.safetensors`: `dedup_state_dict` (пропуск тензоров с общим storage;
  `embed_tokens.weight` имеет приоритет, `lm_head.weight` пропускается с
  логом `[save] skipping shared tensor ...`), metadata `{"format":"pt","step":...}`.
- `config.json`: `vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff,
  max_seq_len, rope_theta, tie_word_embeddings, eps` — ровно поля `ModelConfig`.
- `checkpoint.pt`: `{model: state_dict, optimizer: state_dict, step, config, args}`.
- Сохраняет только rank 0; в конце прогона `model.safetensors` + `config.json` +
  `checkpoint.pt` всегда; каждые `--save-every` шагов — те же три файла
  (перезаписью). SFT-прогон пишут в отдельный `--out`, pretrain не трогает.

### 5.5 Kaggle-бандл (`kaggle_bundle/`, ~211 МБ)

Содержимое: `trainer/train.py`, `train.bin`, `sft_tokens.bin`, `sft_mask.bin`,
`run_pretrain.py`, `run_sft.py`, `README_KAGGLE.md` (бинарники побайтово = `data/processed`).

- `run_pretrain.py`: данные из `TECHCORE_DATA` или `--data-dir`; запускает
  `--mode pretrain --config 50m --seq-len 512 --batch-size 4 --grad-accum 8
  --max-steps 2000 --lr 3e-4 --save-every 250`; output по умолчанию
  `/kaggle/working/runs/pretrain_50m`; если есть `checkpoint.pt` — `--resume`
  (кроме `--fresh`).
- `run_sft.py`: `--mode sft --config 50m --seq-len 512 --batch-size 4
  --grad-accum 2 --max-steps 1000 --lr 2e-5 --save-every 250`; `--init-from`
  по умолчанию `/kaggle/working/runs/pretrain_50m`; output
  `/kaggle/working/runs/sft_50m`; запрещает `--out == pretrain dir`;
  при наличии своего `checkpoint.pt` — `--resume`, иначе `--init-from`.
- Бюджет pretrain: 2000 шагов × 16 384 ток/шаг = 32.8M токенов ≈ 1.05 эпохи
  `train.bin`. SFT: 1000 × 4 096 = 4.1M токенов.
- T4 16 ГБ: 50m fp32 weights+AdamW ~0.63 ГБ + активации ~1–2 ГБ → пик ~3 ГБ.

---

## 6. Квантизация и формат `.tc4` (`techcore-common`, `techcore-quant`)

### 6.1 Формат файла (всё little-endian)
```
"TC4\x01"                       magic[4]
u32                             len(config_json)
config_json                     serde ModelConfig (snake_case)
u64                             tensor_count
на тензор:
  u16 len(name); name utf8
  u8 dtype                     0=F32, 1=Q4_0, 2=Q8_0
  u8 ndim; u64 shape[ndim]
  u64 offset                   от начала data-секции
  u64 nbytes
padding до 8 байт → data-секция (data_start = align8(header_end))
```
Тензоры пишутся в алфавитном порядке, payload'ы вплотную (offset накопительный).
`engine` читает заголовок из mmap; `config` берётся из header (не из внешнего файла).

### 6.2 Блоки квантования (`BLOCK=32`)

- **F32**: сырые f32.
- **Q4_0**: 20 байт/блок: `[f32 scale][16 packed bytes]`.
  `scale = max_abs/8` (или 1.0 если все нули); `q = clamp(round(v/scale), -8..7)`;
  хранимый nibble `= q + 8` (0..15); чётный индекс — старший nibble, нечётный —
  младший. Деквант: `(nibble - 8) * scale`.
- **Q8_0**: 36 байт/блок: `[f32 scale][32 × i8]`.
  `scale = max_abs/127`; `q = clamp(round(v/scale), -127..127)`; деквант `q * scale`.

Блоки не пересекают границу строки матрицы (строки кратны 32).

### 6.3 Правила `dtype_for(name, shape, quant)`
`quant=false` (`--f32`) → всё F32 (режим сверки с PyTorch).
`quant=true`:
1. 1D и (`name` содержит `norm` или заканчивается `ln1.weight`/`ln2.weight`) → F32;
2. последняя размерность не кратна 32 → F32;
3. `name` содержит `embed` или `lm_head` → Q8_0;
4. 2D → Q4_0;
5. иначе F32.

Следствие: `d_model`, `kv_dim`, `d_ff` должны быть кратны 32 (у всех 3 конфигов
кратны 64/128/…); иначе матрица молча уйдёт в F32 (и движок это переварит, но
размер вырастет).

### 6.4 CLI
```
safetensors2tc4 <in.safetensors> <out.tc4> <config.json> [--f32]
```
Требует, чтобы все тензоры в safetensors были F32; конвертер не проверяет
наличие/полноту ключей — просто переносит то, что есть, с dtype по правилам.
`config.json` парсится в `techcore_common::ModelConfig` и кладётся в header.

---

## 7. Инференс (`techcore-engine`)

- `TechCoreModel::load(path)`: mmap файла (`memmap2`), парсит `Tc4Header`,
  строит `HashMap<String, Tc4TensorEntry>`, заранее формирует имена тензоров
  слоёв (`LayerNames`), аллоцирует `InferenceState`.
- `InferenceState` (все буферы один раз, в `forward` нет heap-аллокаций):
  `pos`, `x/h/q [d]`, `k/v [kv_dim]`, `attn_out [d]`, `scores [max_seq_len]`,
  `gate/up/ffn [d_ff]`, `k_cache/v_cache [L * max_seq_len * kv_dim]` (f32!),
  `logits [V]`.
- `forward(&mut self, tokens: &[u32], start_pos: usize) -> &[f32]`:
  идёт по токенам по одному; для каждого токена на позиции `pos = start_pos + i`:
  embedding row → для каждого слоя (RMSNorm → q/k/v matvec → RoPE (q на `H` голов,
  k на `KH`) → запись k/v в KV-cache на `[layer][pos]` → для каждой query-головы
  `g`: `kv_head = g / groups`, scores по `0..=pos`, softmax, взвешенный V →
  `wo` + residual → RMSNorm → w1/w3 → `silu(gate)*up` → w2 + residual) →
  `ln_final` → `matvec("embed_tokens.weight", h, logits)` (tied LM head).
  Возвращает logits **последнего** токена; `st.pos = pos + 1`.
  `debug_assert!`: `start_pos + len <= max_seq_len`, `token < vocab_size`.
- `reset()` — обнулить KV-cache и `pos`; `logits()`, `argmax()`.
- Prefill = `forward(prompt_ids, 0)` (последовательно токен за токеном,
  KV-cache заполняется), decode = `forward(&[next], pos)` по одному токену.
  Внимание при этом O(pos) на голову за токен → prefill O(T²) (без батч-матриц).

### 7.1 Кернелы (`kernels.rs`)
- `rmsnorm`, `rope_inplace`, `softmax_inplace`, `silu`, `dot` — f32 scalar.
- `matvec_f32`, `matvec_q8_0` — rayon по строкам (`par_iter_mut`), деквант
  «на лету» в скалярном цикле, без SIMD-интринсик.
- `matvec_q4_0` — rayon по строкам; при наличии `avx2+fma` (runtime detect)
  `q4_row_avx2` (16 байт → nibble → i8→i32→f32 → FMA), иначе `q4_row_scalar`.
- `read_row` — деквант строки эмбеддинга (F32/Q8_0/Q4_0).
- Внешнего BLAS нет; rayon threads = доступные ядра.

### 7.2 CLI `generate`
```
generate --model m.tc4 --tokenizer tokenizer.json --prompt "..." --max-tokens N [--chat]
```
(есть и позиционная форма). Greedy argmax; EOS (id 0) останавливает цикл;
проверяет конечность logits; печатает model/prompt/время/tok/s/ids/текст.
`--chat` формирует промпт `<|user|>{prompt}<|eos|><|assistant|>` (без
завершающего eos; шаблон захардкожен). Текст печатается `decode` со
`skip_special_tokens=true`, поэтому спецтокены не видны.
Ограничение: `prompt_len + max_tokens <= max_seq_len`.
Замер на micro smoke: 10 токенов за ~20 мс (≈2 мс/токен, CPU).

### 7.3 `bench_600m`
Генерирует случайный `.tc4` для 600m (без большого пика памяти), меряет prefill
64 токенов + decode 50 токенов и peak RSS.

---

## 8. Тесты и сверки

- `techcore-common` (4): header roundtrip, Q4_0 known values / sign roundtrip,
  Q8_0 roundtrip.
- `techcore-engine` (7 unit): rmsnorm (eps внутри), rope (норма/поворот),
  softmax, state_buffers_match_config, matvec q8/q4 vs f32, read_row.
- `techcore-engine/tests/verify_pytorch.rs` (3): `f32_mode_matches_pytorch`
  (cosine > 0.9999), `q4_mode_matches_pytorch` (> 0.95),
  `kv_cache_matches_single_pass` (> 0.9999). Фикстуры: `test.safetensors`
  (f32, mini config **vocab=512**) и `expected_logits.json` в корне; если нет —
  запускает `verify_math.py`. Внимание: это mini-проверка математики, не 32768.
- `techcore-quant` (2): dtype_rules, Q4_0 layout/sign.
- `techcore-tokenizer`: 5 unit + 4 integration на реальном `data/tokenizer.json`.
- smoke пайплайн (micro): train pretrain 5 шагов → safetensors (20 тензоров) →
  `safetensors2tc4` (q4, 4.91 МБ) → `generate` 10 токенов, logits finite.
- локальные проверки 50m: 1 шаг pretrain/SFT (39 330 304 параметра, 74 тензора,
  157.33 МБ safetensors), SFT `--init-from` (strict, step=0, lr 2e-5),
  negative-test (пропущенный вес → RuntimeError), mask/ignore_index на окнах.

---

## 9. Ключевые инварианты и места для правок при смене архитектуры

Архитектура продублирована в **четырёх** местах — менять синхронно:

1. `trainer/train.py` — `CONFIGS`, `TechCoreLM`/`Layer`/`RMSNorm`/`apply_rope`,
   имена модулей = имена тензоров, `dedup_state_dict`, `load_init_weights`
   (ожидает ровно набор `embed_tokens.weight`, `layers.*`, `ln_final.weight` и tied `lm_head`).
2. `crates/techcore-engine/src/lib.rs` — `forward` (жёстко зашит порядок
   операций пре-норм Llama-блока) + `LayerNames` + `InferenceState`.
3. `crates/techcore-engine/src/kernels.rs` — формулы и форматы кернелов.
4. `crates/techcore-common/src/lib.rs` — `ModelConfig` (поля + serde),
   `Tc4Header`, `Tc4Dtype`, блок-кодеки Q4_0/Q8_0.

Плюс:
- `crates/techcore-quant/src/lib.rs::dtype_for` — правила dtype по имени/форме
  (имена `ln1/ln2/norm/embed/lm_head`); `convert_safetensors_to_tc4` ожидает
  все тензоры F32, матрицы `[out, in]`, последняя размерность кратна 32.
- `crates/techcore-engine/src/bin/generate.rs` — chat-шаблон, greedy, eos.
- `verify_math.py` — эталон для `mini` (константы 512/128/2/4/2/256 зашиты),
  его фикстуры использует `verify_pytorch.rs`. При смене математики — обновить
  и `expected_logits.json`/`test.safetensors` (перегенерировать `python verify_math.py`).
- `data/build_bins.py` — формат ленты (EOS, роли, маска) зависит от спецтокенов;
  при смене vocab/спецтокенов — переобучить `tokenizer.json` и пересобрать все `.bin`
  (сейчас `tokenizer.json` и бинарники согласованы: 32768, eos=0, user=6, assistant=7).
- `kaggle_bundle/` — копия `trainer/train.py` + три `.bin`; после правок
  обновить копии и пересчитать SHA-256.

Ограничения текущей реализации (важно, если переделывать):
- Нет bias, нет dropout, нет learned pos-embeddings, нет MQA/MLA, нет
  sliding-window/attention sinks; только pre-RMSNorm + GQA + RoPE + SwiGLU + tied LM.
- KV-cache всегда f32 (веса квантованы, кэш — нет) и живёт в `Vec<f32>`.
- `forward` обрабатывает токены поштучно, без батчинга и без оптимизированного
  prefill; matmul только matrix-vector (batch=1).
- Нет сэмплинга (temperature/top-k/top-p), стоп-токенов кроме eos, multi-turn
  chat, стриминга, сервера.
- Загрузка `.tc4` не валидирует наличие/формы тензоров — падение будет позже
  (`panic!` в `Weights::tensor_bytes` при первом обращении).
- Модель `vocab_size` жёстко 32768 в `train.py`; `ModelConfig::mini()` с vocab
  512 — только для тестов; `tc4` несёт свой `vocab_size/config`.
- `bench_600m`, `verify_math.py` пишут в cwd; `bins_meta.json` содержит
  абсолютный Windows-путь (информативно).
- README.md / DEVELOPMENT.md / IMPLEMENTATION_STATUS.md устарели (описывают
  несуществующие крейты и «ещё не реализовано»; фактически пайплайн замкнут).
- Окружение этой машины: Python 3.11, torch 2.0.1+cpu, numpy, safetensors,
  tokenizers 0.21.4; Rust stable; GPU нет. На Kaggle — torch 2.x + CUDA T4.

---

## 10. КОНСПЕКТ (шпаргалка)

**Суть:** Llama-style decoder-only (pre-RMSNorm, GQA, half-split RoPE θ=1e5,
SwiGLU, tied LM head, без bias), обучается на своём BPE 32768, инференс —
свой Rust-движок с Q4_0/Q8_0 весами в `.tc4`.

**Числа:**
- vocab 32768; special IDs: eos 0, fim_prefix 1, fim_suffix 2, fim_middle 3,
  think 4, `</|think|>` 5, user 6, assistant 7.
- micro 4.49M / 50m 39.33M / 600m 586.7M параметров.
- 50m: d=512, L=8, H=8, KH=2 (GQA 4:1), hd=64, dff=1408, seq≤2048.
- 600m: d=1536, L=22, H=24, KH=4 (GQA 6:1), hd=64, dff=4096, seq≤4096.
- Кванты: Q4_0 20 Б/32 значения, Q8_0 36 Б/32; embed Q8_0, матрицы Q4_0,
  нормы F32; .tc4 50m ≈ 33 МБ (расчёт), 600m ≈ 392 МБ (расчёт).
- Данные: train.bin 31 324 618 ток. (23 644 док.), SFT 49 463 385 ток.
  (59 947 док.; assistant 30.26M / prompt 19.20M).
- 50m-план: pretrain 2000 шагов (512×4×8 = 16 384 ток/шаг ≈ 32.8M ток.),
  lr 3e-4; SFT 1000 шагов (512×4×2 = 4 096 ток/шаг), lr 2e-5, `--init-from`.

**Формулы:**
- RMSNorm `x/sqrt(mean(x²)+eps)*w`.
- RoPE `freq=pos*θ^(-2i/hd)`, пары `(i, i+hd/2)`.
- Attn `softmax(q·k^T/√hd)@v`, kv_head = q_head/(H/KH), causal 0..pos.
- FFN `w2(silu(w1(h))*w3(h))`, residual `x + ...`.
- Logits `x_norm @ embed_tokensᵀ`.

**Формат `.tc4`:** `"TC4\x01" | u32 len + JSON ModelConfig | u64 n | [u16 name, u8 dtype,
u8 ndim, u64 shape*, u64 off, u64 nbytes] | pad8 | payloads`; dtype 0=F32, 1=Q4_0
(nibble=q+8, scale=max_abs/8, high nibble — чётный), 2=Q8_0 (scale=max_abs/127).

**Токенизатор:** BPE+ByteFallback, 8 atomic special, Split(`\s+|[0-9]`, Isolated):
каждая цифра и каждый пробельный run — отдельный чанк.

**SFT:** поток `<|user|>p<|eos|><|assistant|>a<|eos|>`, mask=1 только на `a` и
завершающем `<|eos|>`; сдвиг +1: `y=where(mask[t+1], tok[t+1], -100)`,
`cross_entropy(ignore_index=-100)`.

**Чекпоинты/веса:** `model.safetensors` (tied lm_head не хранится; 74 тензора у 50m) +
`config.json` (поля ModelConfig) + `checkpoint.pt` (model+optimizer+step+config+args).
`--init-from` = только веса, step=0, новый AdamW; `--resume` = полное продолжение.
`--save-every` (по умолчанию 250). SFT пишет в отдельный `--out`.

**Куда менять при редизайне архитектуры:**
1) `trainer/train.py` (CONFIGS + классы модели + save/load имена),
2) `crates/techcore-engine/src/lib.rs` (forward + LayerNames + InferenceState),
3) `crates/techcore-engine/src/kernels.rs` (математика/кернелы),
4) `crates/techcore-common/src/lib.rs` (ModelConfig + .tc4 + кодеки),
5) `crates/techcore-quant/src/lib.rs` (dtype_for + конвертер),
6) `verify_math.py` + перегенерировать `test.safetensors`/`expected_logits.json`
   (тест `verify_pytorch.rs`),
7) `data/build_bins.py` + переобучение токенизатора, если меняются vocab/спецтокены,
8) `generate.rs` (chat-шаблон/декодинг) и `kaggle_bundle/` (копия train.py + бинарники).

**Быстрые команды:**
```
cargo test --workspace --release
python data/build_bins.py
python trainer/train.py --mode pretrain --config micro --seq-len 64 --batch-size 2 --max-steps 5 --out out_smoke
cargo run --release -p techcore-quant --bin safetensors2tc4 -- out_smoke/model.safetensors out_smoke/model.tc4 out_smoke/config.json
cargo run --release -p techcore-engine --bin generate -- --model out_smoke/model.tc4 --tokenizer data/tokenizer.json --prompt "fn main() {" --max-tokens 10
```
