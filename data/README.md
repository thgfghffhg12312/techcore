# TechCore-600M — data layer

Проверка источников: **2026-12-23** (GitHub API, HuggingFace API/datasets-server, archive.org metadata).
Полная таблица — `SOURCES.md`; правила очистки — `FILTER_RULES.md`; список источников и размеры — `manifest.json`.

## Файлы

| Файл | Назначение |
|---|---|
| `manifest.json` | 25 источников (24 автоматических + 1 manual): URL/ID, файлы/паттерны, лицензия, размер, sha1, профиль, этап |
| `techcore_fetch.py` | Загрузчик только из manifest.json; проверяет размер/sha1; защита диска; `--verify`; `--cloud hf` |
| `download_linux.sh` | Обёртка для Linux |
| `download_windows.ps1` | Обёртка для Windows PowerShell |
| `download_mac.sh` | Обёртка для macOS |
| `FILTER_RULES.md` | Правила для `techcore-dataprep` |
| `SOURCES.md` | Таблица проверки источников + оценки объёма/токенов |
| `techcore_prep.py` | Реальный пайплайн очистки: docs, OASST2, ru_stackoverflow, StackExchange 7z, Habr (карантин) → `processed/` |
| `sft_strict/strict_persona.jsonl` | 414 примеров (207 RU / 207 EN) в формате `messages`: запрет галлюцинаций, сухое исправление ошибок, оговорки по непрофильным темам |
| `sft_strict/build_strict_persona.py` + `seeds_*.py` | Генератор и проверяемые исходники `strict_persona.jsonl` |

## Быстрый старт

```bash
chmod +x download_linux.sh download_mac.sh   # Linux/macOS, один раз
# посмотреть, что будет скачано (сеть нужна для HF-списков)
bash download_linux.sh --list

# ядро (~2.81 GB): документация + the-stack-smol (7 языков) + RU/EN Q&A
bash download_linux.sh --profile core

# Windows PowerShell
.\download_windows.ps1 --list
.\download_windows.ps1 --profile core

# macOS
bash download_mac.sh --profile core
```

По умолчанию всё пишется в `raw_data/` рядом со скриптами. Можно переопределить:
`--raw-dir D:\techcore\raw_data` или `TECHCORE_RAW_DIR`.

## Облако (чтобы не забивать диск)

Свободно на диске: C: ~25.9 GB, D: ~33–35 GB (проверено 2026-12-23).
Полный профиль — **111.30 GB** (без optional StackOverflow 23.03 GB), локально не помещается.
Поэтому `--profile full` в локальном режиме блокируется проверкой свободного места.

```bash
export HF_TOKEN=hf_xxx
export TECHCORE_HF_REPO=USER/techcore-600m-raw
bash download_linux.sh --profile full --cloud hf
# качает по одному файлу -> upload -> удаляет локальную копию (--keep-local оставит)
```

- Репозиторий создаётся приватным (`private=True`).
- Путь в HF: `raw/<source>/<path>`; для git-доков — `raw/<source>/<source>.tar.gz`.
- **НЕ ПРОВЕРЕНО**: фактическая загрузка в HF не выполнялась — на машине нет `HF_TOKEN`
  и не подтверждён доступ к репозиторию. Код upload использует `huggingface_hub 0.17.3`
  (сигнатуры `create_repo`/`upload_file` проверены).
- Kaggle CLI установлен (`kaggle 2.2.4`), но `kaggle.json`/`KAGGLE_KEY` отсутствуют;
  автоматическая загрузка в Kaggle не реализована и не проверялась.

## Gated-источники

`code-the-stack-smol` и `code-starcoderdata` помечены `gated=auto`. Без `HF_TOKEN`
они пропускаются; нужно принять условия на странице датасета и указать токен.
Лицензии этих двух датасетов НЕ ПРОВЕРЕНЫ (README отдаёт 401 до принятия gate).

## Проверка скачанного

```bash
python techcore_fetch.py --verify --profile core
python techcore_fetch.py --verify --source se-unix   # проверит размер и sha1
```

`--verify` сверяет размеры файлов с деревом HF и sha1 для StackExchange-архивов.
Для `--cloud hf` локальных файлов не остаётся — проверять на стороне HF.

## Обработка (`techcore_prep.py`)

```bash
# установленные пакеты: pyarrow 17.0.0, py7zr 1.1.4, beautifulsoup4, lxml
python techcore_prep.py \
  --raw-dir D:\coding\LLM\techcore\data\raw_data \
  --out-dir D:\coding\LLM\techcore\data\processed
# быстрый прогон без 3.7 GB Habr-статей:
python techcore_prep.py --skip-habr-articles
```

Выходы в `processed/`:

- `pretrain.jsonl` — очищенные статьи docs-* (Markdown/rst → текст, frontmatter/шаблоны/навигация срезаны);
- `sft_raw.jsonl` — пары `user`/`assistant` (`messages`): OASST2 (ru/en, rank 0, reviewed), `ru_stackoverflow` (score>=5 + accepted), `se-*` raw XML (7z → Posts.xml, score>=5 + accepted, HTML→Markdown с сохранением код-блоков);
- `quarantine.jsonl` — Habr (`qa-habr-vikhrmodels`, `qa-habr-its5q`, `qa-habr-georgiyozhegov`): права на исходный контент Habr не проверены (FILTER_RULES §1);
- `prep_stats.json` — счётчики по каждому источнику и причинам отбраковки.

Особенности: дедупликация по SHA-256 глобальная (общая для всех выходов); лицензионные шапки, base64, минифицированный текст, секреты и слишком короткие документы отбрасываются; `token_count` = `null`, есть эвристика `token_est`. Gated `code-the-stack-smol`/`starcoderdata` в raw_data отсутствуют и не обрабатываются.

## Строгий SFT-блок (`sft_strict/`)

`strict_persona.jsonl` — 414 записей, 207 RU + 207 EN, формат `messages` (user/assistant) плюс `id`, `lang`, `category`, `topic`.

| Категория | RU | EN | Что формирует |
|---|---|---|---|
| `off_topic` | 50 | 50 | Обязательная оговорка в начале: «Я технический специалист, не врач/юрист/психолог… могу ошибаться» |
| `wrong_fact` | 67 | 67 | Сухое исправление ложных утверждений про Rust, Linux/chmod, SQL, безопасность, Python, Docker/K8s, Git |
| `hallucination_trap` | 60 | 60 | Отказ угадывать несуществующие флаги/API/факты; требование `--help`, логов, кода, версий |
| `persona_baseline` | 30 | 30 | Базовый тон: без похвалы и соглашательства, честные границы, конкретные следующие шаги |

Пересборка (детерминированная, seed 42): `python sft_strict/build_strict_persona.py`; валидатор проверяет оговорки, отсутствие запрещённых фраз, дубликаты промптов и язык.

## Важные ограничения

- `smollm-corpus/python-edu` **не содержит текста кода**: только `blob_id`, `repo_name`, `path`,
  `length_bytes`, `score`. Текст лежит в Software Heritage S3 и требует AWS/boto3 и лицензии
  the-stack-v2. В профили не включён.
- `bigcode/the-stack-smol` не содержит YAML (проверено дерево: 31 директория, YAML нет).
  YAML есть только в `starcoderdata`.
- `lahwaacz/arch-wiki-docs` — не дамп, а скрипт-загрузчик (81 KB, релизов нет). Автоматически
  не качается; размер дампа НЕ ПРОВЕРЕН.
- Все 6 архивов StackExchange и StackOverflow Posts проверены HEAD-запросом и sha1 из
  archive.org metadata. Имена вида `*-Posts.7z` для unix/superuser/askubuntu/ru дают 404 —
  у archive.org это единый архив `<site>.7z`, содержащий Posts внутри.
- Точное число токенов НЕ ПРОВЕРЕНО: нужна токенизация итогового датасета. См. оценки в `SOURCES.md`.
