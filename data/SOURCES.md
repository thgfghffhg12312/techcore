# TechCore-600M — проверка источников (2026-12-23)

Обозначения команд (все выполняются из `techcore/data/`):

- **L**: `bash download_linux.sh --source NAME`
- **W**: `powershell -ExecutionPolicy Bypass -File .\download_windows.ps1 --source NAME` (в PowerShell: `.\download_windows.ps1 --source NAME`)
- **M**: `bash download_mac.sh --source NAME`
- **V**: `python techcore_fetch.py --verify --source NAME` (Linux/macOS: `python3`)

`NAME` — имя источника в `manifest.json`. Все размеры — байты при скачивании, если не указано иное.

## 1. Документация (GitHub)

| NAME / источник | URL / ID | Яз. | Формат | Лицензия (проверена) | Реальный размер | Профиль | Скачать L/W/M | Проверка |
|---|---|---|---|---|---|---|---|---|
| `docs-rust-book` rust-lang/book | github.com/rust-lang/book | en | Markdown | MIT OR Apache-2.0 (LICENSE-MIT/APACHE) | `src/` 140 файлов, 2 368 412 B (2.37 MB); repo API 72 MB | core | L/W/M `--source docs-rust-book` | V `--source docs-rust-book` |
| `docs-cpython` python/cpython | github.com/python/cpython | en | rst/md | PSF-2.0 (LICENSE) | `Doc/` 672 файла, 18 257 589 B (18.26 MB); repo 930 MB | core | L/W/M `--source docs-cpython` | V `--source docs-cpython` |
| `docs-mdn-en` mdn/content | github.com/mdn/content | en | Markdown | prose CC-BY-SA-2.5; code examples CC0-1.0 (LICENSE.md) | `files/` 16 411 файлов, 116 768 479 B (116.77 MB) | core | L/W/M `--source docs-mdn-en` | V `--source docs-mdn-en` |
| `docs-mdn-ru` mdn/translated-content | github.com/mdn/translated-content | ru | Markdown | prose CC-BY-SA-2.5; code examples CC0-1.0 | `files/ru/` >= 22 358 972 B (22.36 MB); tree API truncated=True, реальный размер >= | core | L/W/M `--source docs-mdn-ru` | V `--source docs-mdn-ru` |
| `docs-kubernetes` kubernetes/website | github.com/kubernetes/website | en, ru | Markdown | CC-BY-4.0 | `content/en/docs` 18 104 170 B + `content/ru/docs` 1 538 220 B = 19.64 MB | core | L/W/M `--source docs-kubernetes` | V `--source docs-kubernetes` |
| `docs-docker` docker/docs | github.com/docker/docs | en | Markdown | Apache-2.0 | `content/` 1 148 файлов, 18 259 967 B (18.26 MB) | core | L/W/M `--source docs-docker` | V `--source docs-docker` |
| `docs-tldr` tldr-pages/tldr | github.com/tldr-pages/tldr | multi | Markdown | CC-BY-4.0 (pages), MIT (scripts) | `pages/` 7 766 файлов, 4 510 716 B (4.51 MB) | core | L/W/M `--source docs-tldr` | V `--source docs-tldr` |
| `docs-archwiki` lahwaacz/arch-wiki-docs | github.com/lahwaacz/arch-wiki-docs | en/multi | downloader script, не дамп | GPL-3.0 (repo), GFDL-1.3+ (контент wiki) | repo 81 KB; дампа нет, размер дампа НЕ ПРОВЕРЕН | manual | не качается автоматически | — |

## 2. Код

| NAME / источник | URL / ID | Яз. | Формат | Лицензия | Реальный размер | Профиль | Скачать | Проверка |
|---|---|---|---|---|---|---|---|---|
| `code-the-stack-smol` bigcode/the-stack-smol | huggingface.co/datasets/bigcode/the-stack-smol | code | JSON (7 файлов: c, c++, dockerfile, python, rust, shell, sql) | НЕ ПРОВЕРЕНО: README 401, gated=auto; YAML в датасете отсутствует | 708 077 206 B (708.08 MB), 7 файлов | core (нужен HF_TOKEN) | L/W/M `--source code-the-stack-smol` | V `--source code-the-stack-smol` |
| `code-starcoderdata` bigcode/starcoderdata | huggingface.co/datasets/bigcode/starcoderdata | code | Parquet, 8 языков: rust, python, c, cpp, shell, sql, yaml, dockerfile | other (BigCode), README 401, gated=auto — НЕ ПРОВЕРЕНО | 68 797 058 891 B (68.80 GB), 189 файлов | full (нужен HF_TOKEN) | L/W/M `--source code-starcoderdata` | V `--source code-starcoderdata` |
| `smollm-cosmopedia-sample` | HuggingFaceTB/smollm-corpus / `cosmopedia-v2/*` first 5 | en | Parquet | ODC-BY (card) | 5 879 393 188 B (5.88 GB); весь subset 122.36 GB / 211.2 GB текста / 39.1M строк | full | L/W/M `--source smollm-cosmopedia-sample` | V `--source smollm-cosmopedia-sample` |
| `smollm-fineweb-sample` | HuggingFaceTB/smollm-corpus / `fineweb-edu-dedup/*` first 5 | en | Parquet | ODC-BY (card) | 11 953 135 948 B (11.95 GB); весь subset 550.07 GB / 927.9 GB текста / 190.2M строк | full | L/W/M `--source smollm-fineweb-sample` | V `--source smollm-fineweb-sample` |
| ❌ python-edu (не включён) | HuggingFaceTB/smollm-corpus / `python-edu` | en | Parquet **без текста**: `blob_id`, `repo_name`, `path`, `length_bytes`, `score` | ODC-BY card; текст — лицензия the-stack-v2 | 643 903 049 B, 7 678 448 строк | исключён | — | — |

## 3. Википедия

| NAME | URL / ID | Яз. | Формат | Лицензия | Реальный размер | Профиль | Скачать | Проверка |
|---|---|---|---|---|---|---|---|---|
| `wiki-en-ru` wikimedia/wikipedia | huggingface.co/datasets/wikimedia/wikipedia, конфиги `20231101.en` + `20231101.ru` | en, ru | Parquet | CC-BY-SA-3.0 + GFDL | 16 507 778 619 B (16.51 GB), 62 файла. en: 41 файл, 6 407 814 строк, 20.254 GB in-memory; ru: 21 файл, 1 945 063 строки, 10.295 GB in-memory | full | L/W/M `--source wiki-en-ru` | V `--source wiki-en-ru` |

## 4. Q&A, диалоги, Habr

| NAME / источник | URL / ID | Яз. | Формат | Лицензия | Реальный размер | Профиль | Скачать | Проверка |
|---|---|---|---|---|---|---|---|---|
| `qa-oasst2` OpenAssistant/oasst2 | huggingface.co/datasets/OpenAssistant/oasst2 | multi (ru/en есть) | Parquet train+validation | Apache-2.0 | 66 674 129 B (66.67 MB), 135 174 строки (128 575 + 6 599), 0.109 GB in-memory | core | L/W/M `--source qa-oasst2` | V `--source qa-oasst2` |
| `qa-ru-stackoverflow` IlyaGusev/ru_stackoverflow | huggingface.co/datasets/IlyaGusev/ru_stackoverflow | ru | JSONL zstd | CC-BY-SA-2.5 (card); контент SO 2.5/3.0/4.0 по дате | 670 468 664 B (670.47 MB); 437 604 вопроса; 3.01 GB uncompressed; есть `answers[].is_accepted`, `score` | core | L/W/M `--source qa-ru-stackoverflow` | V `--source qa-ru-stackoverflow` |
| `qa-habr-vikhrmodels` Vikhrmodels/habr_qa_sbs | huggingface.co/datasets/Vikhrmodels/habr_qa_sbs | ru | Parquet (question, best, bad) | Apache-2.0 (card); права на контент Habr НЕ ПРОВЕРЕНЫ | 65 044 080 B (65.04 MB); 102 558 строк; 119 263 751 B текста | core | L/W/M `--source qa-habr-vikhrmodels` | V `--source qa-habr-vikhrmodels` |
| `qa-habr-its5q` its5Q/habr_qna | huggingface.co/datasets/its5Q/habr_qna | ru | JSONL zstd | CC0-1.0 (card); права на контент Habr НЕ ПРОВЕРЕНЫ | 499 328 323 B (499.33 MB); uncompressed НЕ ПРОВЕРЕН | core | L/W/M `--source qa-habr-its5q` | V `--source qa-habr-its5q` |
| `qa-habr-georgiyozhegov` georgiyozhegov/habr | huggingface.co/datasets/georgiyozhegov/habr | ru | ZIP Markdown-статей | MIT (card); права на контент Habr НЕ ПРОВЕРЕНЫ | 597 426 987 B (597.43 MB) | core (этап pretrain) | L/W/M `--source qa-habr-georgiyozhegov` | V `--source qa-habr-georgiyozhegov` |

## 5. StackExchange data dump (archive.org item `stackexchange`, метаданные проверены)

Лицензия всех сайтов: CC-BY-SA 2.5/3.0/4.0 по дате поста (stackoverflow.com/help/licensing).
Все архивы — 7z с XML-дампами; внутри единый `<site>.7z` (не `*-Posts.7z`).

| NAME | URL | Яз. | Размер (HEAD + metadata) | SHA1 (metadata) | Профиль | Скачать | Проверка |
|---|---|---|---|---|---|---|---|
| `se-unix` | archive.org/download/stackexchange/unix.stackexchange.com.7z | en | 705 946 631 B | `628c865b7667e093f890d76f0b0bfcfcc7ce6c1a` | full | L/W/M `--source se-unix` | V `--source se-unix` |
| `se-superuser` | archive.org/download/stackexchange/superuser.com.7z | en | 1 294 499 667 B | `bb6ffb10cdd148dedde5a978d4efe2bd52f1d2a1` | full | L/W/M `--source se-superuser` | V `--source se-superuser` |
| `se-askubuntu` | archive.org/download/stackexchange/askubuntu.com.7z | en | 1 071 610 861 B | `15102a3bfa4578cd67ed34df8952ed5064184c7a` | full | L/W/M `--source se-askubuntu` | V `--source se-askubuntu` |
| `se-serverfault` | archive.org/download/stackexchange/serverfault.com.7z | en | 859 606 467 B | `d9e7c0987f9e11c44d279aa95e1345f8563b1f81` | full | L/W/M `--source se-serverfault` | V `--source se-serverfault` |
| `se-softwareengineering` | archive.org/download/stackexchange/softwareengineering.stackexchange.com.7z | en | 363 040 159 B | `164eb3ffadd794221f7be21c3b20759538be56af` | full | L/W/M `--source se-softwareengineering` | V `--source se-softwareengineering` |
| `se-ru-stackoverflow` | archive.org/download/stackexchange/ru.stackoverflow.com.7z | ru | 1 060 807 944 B | `32a8897c021e9c943b93f8fd70dfafb180925451` | full | L/W/M `--source se-ru-stackoverflow` | V `--source se-ru-stackoverflow` |
| `se-stackoverflow-posts` (optional) | archive.org/download/stackexchange/stackoverflow.com-Posts.7z | en | 23 026 928 274 B (23.03 GB) | `ea0b89fea1848593028a368b2bea046df9e835ef` | optional | L/W/M `--source se-stackoverflow-posts` | V `--source se-stackoverflow-posts` |

## 6. Что оказалось мёртвым/неподходящим (проверено)

- `tldr-pages/tldr-pages` — 404; реальный репозиторий `tldr-pages/tldr`.
- `archlinux/arch-wiki-docs`, `lucaswerkmeister/arch-wiki-docs` — 404; реальный `lahwaacz/arch-wiki-docs` (но это скрипт, не дамп).
- `archive.org/.../unix.stackexchange.com-Posts.7z`, `ru.stackoverflow.com-Posts.7z`, `superuser.com-Posts.7z`, `askubuntu.com-Posts.7z` — 404; реальные архивы `<site>.7z` (проверены HEAD 200).
- `vypivshiy/habr` — существует, 6.20 GB, но лицензия отсутствует → исключён.
- `HuggingFaceGECLM/StackExchange_Mar2023` — существует, 52.71 GB, 342 split'а; лицензия отсутствует, схема `metadata` — sequence of strings без явных score/accepted → не используется.
- `bigcode/the-stack-smol`: YAML отсутствует; `code-starcoderdata`: YAML есть (2.098 GB, 4 файла).

## 7. Суммарные объёмы и оценки токенов

| Набор | Скачивание (факт) | Текст после распаковки | Токены (оценка) |
|---|---|---|---|
| `--profile core` | 2 809 185 914 B = 2.81 GB | ~5.5–7 GB [ВЫВОД] | ~1.6–2.3 млрд [ВЫВОД; точное — НЕ ПРОВЕРЕНО] |
| `--profile full` (core + full) | 111 302 064 289 B = 111.30 GB | ~190–280 GB [ВЫВОД; starcoderdata и SE распакованный текст НЕ ПРОВЕРЕНЫ] | ~50–80 млрд [ВЫВОД; точное — НЕ ПРОВЕРЕНО до токенизации] |
| full + optional StackOverflow Posts | 134 328 992 563 B = 134.33 GB | не оценено (23 GB 7z) | НЕ ПРОВЕРЕНО |

Что именно проверено по тексту:

- Wikipedia en+ru: 20.254 + 10.295 = 30.549 GB in-memory (факт datasets-server). После фильтра IT + 5–10% random ожидается 3.1–6.1 GB текста [ВЫВОД] → ~0.9–1.8 млрд токенов [ВЫВОД].
- OASST2: 0.109 GB in-memory; Vikhrmodels: 119 MB; ru_stackoverflow: 3.01 GB uncompressed (HTML+markdown, факт card); cosmopedia 5 файлов ≈ 10.15 GB [ВЫВОД по 211.2 GB × 5/104]; fineweb 5 файлов ≈ 19.7 GB [ВЫВОД по 927.9 GB × 5/235].
- starcoderdata selected: 68.797 GB Parquet (факт); объём текста и токенов НЕ ПРОВЕРЕН (PyArrow/datasets не установлены, parquet не читался).
- StackExchange raw: 5.356 GB 7z (факт); текст после распаковки/фильтра НЕ ПРОВЕРЕН.
- Допущения оценки токенов: EN/код ≈ 4/3.5 байта на токен, RU ≈ 2.8–3 байта на токен. Точный подсчёт — только токенизатором TechCore после сборки.

## 8. Этапы: Pretrain 90% / SFT 10%

| Этап | Что идёт | Доля токенов |
|---|---|---|
| **Pretrain** | все `docs-*`; `code-the-stack-smol`; `code-starcoderdata`; `qa-habr-georgiyozhegov`; `smollm-cosmopedia-sample`; `smollm-fineweb-sample`; `wiki-en-ru` после IT-фильтра; stackexchange raw — остаток постов после отбора SFT (score<5 / без accepted) | целевые 90% |
| **SFT** | `qa-oasst2` (ru/en ready); `qa-ru-stackoverflow` (accepted + score>=5); `qa-habr-vikhrmodels` (`question -> best`); `qa-habr-its5q` (Q->A); stackexchange raw (score>=5 + accepted answer); синтетика User->Assistant из docs/code/StackExchange | целевые 10% |

Важно: реальных качественных SFT-токенов набирается примерно 2–3 млрд (≈3–5% от 50–80 млрд).
Чтобы получить ровно 10% SFT, придётся сгенерировать ещё ~3–5 млрд синтетических токенов;
повторять SFT-примеры ради массы не рекомендуется. Это дорого и повышает риск деградации;
фактически разумнее 95/5.
По заданию этапы размечены 90/10; решение о доборе синтетикой — за владельцем проекта.
