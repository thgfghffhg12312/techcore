# V3 Extension Design — `v3_extension_50m_v3_v1`

Дата: 2026-12-30 (created_utc `2026-12-30T11:41:27Z`).
Назначение: версионированное расширение реестра/манифеста под 28 локальных источников Task04 `clean_corpus_v1` и `int-persona-v2` для 50M V3, **без изменения канонических файлов**.
Статус: `EXTENSION_CANDIDATE_NOT_CANONICAL`; `legal_clean_claim=false`; сборка V3 и обучение не запускались; `owner_approval.json`, `data/processed_v3`, `data/splits/v3`, `runs` не создавались.

## 1. Созданные артефакты (только `v3_extension_50m_v3_v1/`)

| Файл | bytes | sha256 |
|---|---:|---|
| `TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json` | 394943 | `3af4c9dfe185bbb46bd82d3a68b6cbb1f8653f52ae1c569cd7f819a18606b57d` |
| `TECHCORE_UNIFIED_MANIFEST_V3_EXT.json` | 404187 | `8e20c548fdb438d5c0e296a96209c8557fb6b6f6cd4730252d6f203585a97480` |
| `validate_extension.py` | 31663 | `7707bddffeba08d994ecc287b468e8c94bf5ba04a79d08e90f24419560d506f9` |
| `build_extension.py` | 23527 | `a7998632d85ec8944b7a1239fb966d1853b02e6c8db1b153a15ed184c44d4c3d` |
| `EXTENSION_DESIGN.md` | — | — |

Основание (канонические файлы не изменены):
- `techcore_unified_dataset/source_registry.json`: 252281 bytes, sha256 `2b229ebd072972f94a426005ca100a9ff1d408040374c7b08e145c42745bcd5b`;
- `techcore_unified_dataset/manifest.json`: 400092 bytes, sha256 `8151e2614e1b13e4974f0e4de2f87381f277f92fd778d912759137176fd0a43e`;
- `techcore_unified_dataset/quarantine/INDEX.json`: 43654 bytes, sha256 `011c12f07f2920519eb9eeb13f21516e2022527227d180372e42be213972e89c`.

Реестр: 97 канонических + 28 Task04 = **125 записей**; `int-persona-v2` **уже существовал** в каноническом реестре, поэтому его запись дополнена на месте (`share_alike: "unknown" -> false`, `synthetic: true`, `attribution_required: false`, `license_id: LIC-INT-PERSONA-V2`, `source_kind: internal`, `source_type: internal_synthetic_dataset`, `owner_decision_ref`), а не продублирована (иначе `load_registry()` падает на duplicate `source_id`).
`counts`: `total=125`, `by_kind={internal:13, upstream:112}`, `by_category={EVALUATION:4, PRETRAINING:35, QUARANTINE:73, REFERENCE_ONLY:5, SFT:8}`, `by_verification={FAIL:32, PARTIAL:21, PASS:54, PENDING_REVIEW:7, UNKNOWN:11}`, `collected_locally=55`, `with_local_material_sha256=50`.
`TECHCORE_UNIFIED_MANIFEST_V3_EXT.json`: изменены только `refs.source_registry` (`path=v3_extension_50m_v3_v1/TECHCORE_UNIFIED_SOURCE_REGISTRY_V3_EXT.json`, `bytes=394943`, `sha256=3af4c9df...`) и добавлен блок `extension`; `materials` (44), `counts`, `categories`, `blockers`, `policy`, quarantine-ссылки байт-в-байт совпадают с каноническим manifest. 28 Task04 источников пока **не оформлены материалами каталога** (`materials_total` остаётся 44) — это отдельный шаг каталогизации.

## 2. Что нужно изменить в будущей версии V3 (не в каноническом файле)

### 2.1. Почему нельзя молча менять `v3/build_dataset_v3.py` и `v3/bundle_v3.py`

- `v3/build_dataset_v3.py`: 137325 bytes, sha256 `71bb142a3ee93f3b50475d6cdc0df4cf37a6ddf63322022271dd8434dc58f105` — закреплён в `reports/task07/TASK07_LAUNCH_PLAN.json#canonical_hashes["v3/build_dataset_v3.py"]` и продублирован в `candidate_merged_dataset_v1/manifest.json#inputs.canonical_hashes_now["v3/build_dataset_v3.py"]` (`matches_task07: true`); Task07 snapshot: `checked=18, mismatches=0`.
- `v3/bundle_v3.py`: 37562 bytes, sha256 `df8c2af333a0c9470815ad85486bd26d16c6bfcfbdb4297b61fdcab6069cc833` — закреплён в `TASK07_LAUNCH_PLAN.json#reference_source_hashes["v3/bundle_v3.py"]`.
- `builder_fingerprint()` (`build_dataset_v3.py` строки 282–288, `BUILDER_REL_PATH = "v3/build_dataset_v3.py"` строка 124) и `check_split` (строки 2146–2147: `manifest["builder"] != builder_fingerprint()`) привязаны к пути/хэшу файла; `bundle_v3.py` жёстко проверяет `builder.path == "v3/build_dataset_v3.py"` и `rt_summary["v3/build_dataset_v3.py"]` (строки 730–735), а `RUNTIME_REQUIRED` (строки 58–66) требует именно этот файл.
- Любая правка канонического файла ломает Task07 canonical snapshot, существующие тесты (`tests/test_v3_dataset_builder.py`, `tests/test_v3_bundle_launcher.py`, `tests/test_v3_preparation.py`) и все манифесты, собранные прежним builder'ом. Нужна **версионная копия/новый модуль** (например `v3_ext/build_dataset_v3_ext.py`, `v3_ext/sft_packing_ext.py`, `v3_ext/bundle_v3_ext.py`) с новыми `ALGORITHM_NAME/ALGORITHM_VERSION/LEDGER_VERSION/BUILDER_REL_PATH`, либо явное решение владельца об изменении канонического файла с одновременным обновлением Task07 canonical hashes, тестов и отчётов. Молчаливое изменение запрещено.

### 2.2. Константы allowlist/source/policy (`v3/build_dataset_v3.py` строки 76–93)

Текущее:
- `ALLOWLIST_V3` (строки 76–83): 6 источников — `docs-rust-book, docs-cpython, docs-kubernetes, docs-docker, docs-tldr, qa-oasst2`;
- `PRETRAIN_SOURCES_V3` (строки 84–90): 5 docs;
- `SFT_SOURCES_V3` (строка 91): `("qa-oasst2",)`;
- `SFT_OVERFLOW_POLICIES` (строка 92): `("reject",)`.

Целевое для V3-ext:
- `PRETRAIN_SOURCES_V3` = 5 docs + 28 Task04 = **33**:
  `minecraft-fabric-loader, minecraft-quilt-loader, minecraft-sponge, minecraft-luckperms, minecraft-adventure, minecraft-brigadier, minecraft-configurate, lean-kernel-verify, lowrisc-ibex, godotengine__godot-cpp, godotengine__godot-demo-projects, EpicGames__PixelStreamingInfrastructure, tranek__GASDocumentation, godot-rust__gdnative-book, godotengine__godot-headers, NVIDIAGameWorks__rtx-remix-minecraft, Unity-Technologies__Unity-Robotics-Hub, microsoft__AirSim, tomlooman__EpicSurvivalGame, godotengine__godot-cpp-template, FabricMC__fabric-example-mod, QuiltMC__quilt-template-mod, EpicGames__BlenderTools, EpicGames__lore, EpicGames__raddebugger, gildor2__UEViewer, ketoo__NoahGameFrame, TheUsefulLists__UsefulMods`.
- `SFT_SOURCES_V3` = `("qa-oasst2", "int-persona-v2")` (**2**).
- `SFT_OVERFLOW_POLICIES` = `("reject", "segment")` (или `("segment",)` после переключения default; `"reject"` сохранить для обратной совместимости и fail-closed тестов).
- **Внимание: 34 vs 35.** В постановке указано «ALLOWLIST_V3 (34 источника)»: 34 = 6 канонических + 28 Task04 (без `int-persona-v2`). Но `preflight_sources` (строки 411–417) и `build_v3_dataset` (строки 1676–1681) требуют, чтобы **каждый** источник allowlist присутствовал в `ALLOWLIST_V3`, а `int-persona-v2` входит в `SFT_SOURCES_V3`. Поэтому фактический расширенный allowlist = 6 + 28 + 1 = **35** (`validator` патчит `ALLOWLIST_V3` именно на 35 в памяти). Если оставить 34, `int-persona-v2` не сможет пройти preflight/check_split/bundle; вариант «34 + отдельный SFT-allowlist» ломает единый fail-closed контур и не рекомендуется.
- Дефолт `--sources` (`build_dataset_v3.py` строка 2730 / `build_v3_dataset` строка 1667) и `--overflow-policy` (строка 2733 / 1686) должны использовать новые константы.
- `REQUIRED_OWNER_DECISIONS` (строки 117–123) = 5 решений; для ext добавить `int-persona-v2` (см. `load_owner_approval` строки 521–558 и `check_split` строки 2166–2169), формат `owner_approval` — новая схема (`techcore.owner_approval.v2`), сам `owner_approval.json` в этом расширении не создаётся; TH-09 остаётся не APPROVED.

### 2.3. Q-TH-01: сегментация длинных диалогов (silent truncation запрещён)

OWNER-решение (дословно): «Длинные диалоги сегментировать, сохраняя контекст и роли. Прежние пороги оставить».
Пороги `TH01_THRESHOLDS` (строки 105–112) **не менять**: `min_epochs=1.0, document_coverage=0.95, eos_coverage=0.95, full_prompt_response_share=0.90, role_marker_preservation=0.95, pre_training_dry_run_required=true`. В `evaluate_th01_thresholds` (строки 1132–1233) обновить `residual_open_items` (строки 1223–1227): пункт «Q-TH-01 overflow strategy ... not selected» больше не актуален; оставить открытыми frozen-corpus dry-run и TH-09.

Конкретные изменения `v3/sft_packing.py` (в версионной копии):
1. `build_units` (строки 181–263) сейчас для диалога `len(token_ids) > seq_len` сразу добавляет reject `DIALOG_EXCEEDS_SEQ_LEN` (строки 227–247). Ввести параметр `overflow_policy: str = "reject"`; при `"segment"`:
   - сериализовать диалог как сейчас (`validate_messages`, `serialize_messages`, строки 197–226);
   - резать **только по границам полных пар user/assistant** (не внутри хода); каждый сегмент начинается с `user`, заканчивается `assistant`, содержит полные ходы с корректными `<|user|>/<|assistant|>/<|eos|>` (контракт `parse_unit_turns`, строки 56–157);
   - **контекст**: в начало сегмента (кроме первого) добавлять предшествующую пару ходов как `context`-префикс с mask=0 для всех токенов (включая assistant content/EOS), с ограничением (например, не более 2 ходов / 25% `seq_len`); `target`-ходы сохраняют штатную маску (assistant content+EOS = 1). Каждый исходный ход ровно один раз является `target` (метки не дублируются), context-токены в обучение не идут; так сохраняются и контекст, и роли;
   - расширить `parse_unit_turns` (или добавить `parse_segment_turns`) для проверки ведущего context-префикса с mask=0: роль-маркеры/EOS/чередование ролей валидируются, context-токены не входят в `label_tokens`/`role_marker_preserved_tokens`/`assistant_target_tokens`;
   - `Unit` (строки 160–169) для сегментов: `kind="segment"` (плюс `"full_dialog"` для диалогов, влезающих целиком), `unit_index=k`, метаданные `parent_doc_id`, `segment_index`, `segment_count`, `context_turn_range`, `target_turn_range`, `context_tokens`, `target_tokens`, `source_doc_tokens`, `complete=True`;
   - если **один** ход/пара не влезает в `seq_len` даже без контекста — reject с явной причиной `TURN_PAIR_EXCEEDS_SEQ_LEN` (или `TURN_EXCEEDS_SEQ_LEN`), без обрезки; добавить в `sft_rejected.jsonl`;
   - `pack_units` (строки 266–404): сохранить проверку `len(unit.token_ids) > seq_len -> raise` (строки 293–297), разрешить `kind in {"full_dialog","segment"}` (сейчас строка 333–337 требует только `full_dialog`), проверить `sum(target)+context <= seq_len`, добавить в ledger `segmented_docs`, `segment_units`, `context_tokens_mask0`, `truncated_tokens=0`, `max_unit_tokens`.
   - **Silent truncation запрещён**: никакого срезания `token_ids[:seq_len]`; любое несоответствие — fail-closed `PackingStructureError`/`BuilderError`.

Изменения `build_dataset_v3.py` (строки 1260–1605):
- `_build_sft_outputs`: проверка политики (строки 1272–1277) должна принимать `"segment"`; вызов `build_units` (строка 1291) — передавать policy; сейчас accounting предполагает 1 unit = 1 doc: `docs_accepted = len(accepted_units)` (строка 1492), `docs_accepted + docs_rejected != docs_total` (строки 1493–1498), `label_by_id` (строка 1501), `_group_stats` (строки 1503–1519), coverage (строки 1524–1534). Разделить `docs_accepted` (уникальные doc_id с ≥1 сегментом) и `units_total`; для сегментированного диалога документ считается покрытым, если все его target-ходы вошли в сегменты; `eos_coverage` считать по всем assistant EOS исходных диалогов; `full_prompt_response_share` — по токенам; в ledger (строки 1550–1597) добавить `units_total`, `segmented_docs`, `segment_units`, `context_tokens_mask0`, `target_tokens_total`, `untargeted_tokens_total=0`; в `sft_windows_index.jsonl` (строки 1440–1447) писать `kind`, `segment_index`, `segment_count`, `synthetic`, контекст/цель.
- `check_split` (строки 2352–2389): разрешить `kind in {"full_dialog","segment"}` (строка 2357); снять запрет повторного `doc_id` для сегментов (строки 2364–2365), проверять уникальность `(doc_id, unit_index)`/`segment_index`; `computed[split]["docs"]` (строка 2387) и сверки stats (строки 2415–2423), ledger doc accounting (строки 2489–2503), processed rows (строки 2624–2655: `len(sft_rows) == docs_acc`, строки 2642–2647 сопоставление doc-level) переопределить через `docs_accepted` vs `units`. Проверять `truncated_tokens==0` и суммы context/target. `validate_messages` в processed rows без изменений.

### 2.4. `synthetic=true` для `int-persona-v2`

Сейчас жёстко `False`:
- `build_dataset_v3.py` строка **1896**: processed SFT row `"synthetic": False`;
- `check_split` строки **2634–2635**: `if r.get("direction") != SFT_DIRECTION or r.get("synthetic") is not False: _fail("PROCESSED_SCHEMA", ...)`;
- `preflight_sources` (строки 486–498) не переносит `synthetic`/`source_kind` в `sources` манифеста;
- `bundle_v3.py` `_verify_quarantine_and_sources` (строки 516–529, 595–612) проверяет только `license_id`, `license_status`, `attribution_required`, но не `synthetic`.

Изменения:
- брать `synthetic` из записи реестра (`bool(entry.get("synthetic"))`), прокинуть в `load_pretrain_records` (строки 628–682), `load_sft_records` (685–730), `_scan_pretrain_file` (746–818), `_scan_sft_file` (821–925), `preflight_sources` `source_entries` и в manifest `sources` (строка 1934);
- processed SFT row (строка 1896): `syn: rec["synthetic"]`; pretrain row (строки 1873–1881) тоже добавить `synthetic` (false для всех текущих pretrain, true для будущих synthetic);
- index rows (строки 1434–1447): `"synthetic": meta["synthetic"]`, window-level `"contains_synthetic": any(...)`; ledger: `synthetic_docs`, `synthetic_label_tokens`, `synthetic_by_source`; сохранить `by_source`/`by_lang` с прежней семантикой;
- `check_split`: вместо `is not False` (строка 2634) проверять `isinstance(r.get("synthetic"), bool)` и равенство registry-флагу источника; сверить с index unit/window и ledger агрегатами (по аналогии с `expected_groups`, строки 2656–2677);
- `bundle_v3.py`: в проверку `sources` (строки 519–529) добавить `synthetic` (bool) и сверку `ent["synthetic"] == bool(pfe.get("synthetic"))` (строки 606–609); в `bundle_manifest.json` фиксировать `synthetic_sources: ["int-persona-v2"]` и synthetic-долю; trainer/launcher metadata должны видеть маркировку. `int-persona-v2`: `synthetic=true`, `attribution_required=false`, `share_alike=false`, `source_kind=internal`, `license_id=LIC-INT-PERSONA-V2`, все 414 записей (207 RU / 207 EN) должны попасть в SFT с `synthetic=true`.

### 2.5. Q-DATA-06: точные дубли, конфликтующие версии, язык, synthetic/mock

Политика владельца: «Удаление точных дублей, конфликтующие версии в карантин, языковые метки сохранять, synthetic/mock маркировать отдельно».

1. **Точные дубли — удалять, а не только связывать.**
   - Pretrain: `_scan_pretrain_file` (строки 746–818) сейчас дубли не удаляет, а помечает `doc["exact_dup_of"]=first` и складывает в `exact_dup_pairs` (строки 810–817), возвращая `exact_duplicates_linked` (818); дубли остаются в `records/docs` и в бинах. Нужно выкидывать все вхождения кроме детерминированного keeper (порядок allowlist + минимальный `line_no`), не добавлять их в `records`/`docs` (или `keep=False` + исключение из `_build_pretrain_outputs`, строки 1084–1129), писать `removed_exact_duplicates`, `removed_by_source`, примеры `(removed_id, keeper_id)` в ledger/manifest dedup. Учесть в `split_components` (1023–1062), `stats.pretrain` и сверках `check_split` (2259–2268, 2610–2623).
   - SFT: `_scan_sft_file` (строки 821–925) уже отбрасывает точные дубли (строки 889–905, `dropped_exact_sft` 925), но причина в `sft_rejected.jsonl` называется `EXACT_DUPLICATE` и дубликат попадает в rejected — сохранить поведение, унифицировать имена счётчиков (`exact_duplicates_removed_pretrain/sft`), keeper выбирать по allowlist-порядку/строке; проверять совпадение языка у дублей.
2. **Конфликтующие версии — в карантин.** Сейчас near-дубли только объединяются в один split-компонент (`_lsh_candidates` 928–963, `_verify_near_candidates` 966–1020, `assign_split` 1806–1809), а детекции конфликтов и карантина записей нет. Добавить шаг после exact-dedup и до `assign_split` (район строк 1783–1810):
   - кандидаты конфликта: одинаковый нормализованный «идентификатор версии» (source + относительный путь/`meta.path`/`title`/id-основа) при разных `exact_hash`; либо высокое сходство (containment/jaccard) при несовпадающем содержимом; либо одинаковый `id` с разным содержимым (сейчас duplicate id — жёсткая ошибка `DUPLICATE_DOC_ID`, строки 768–770/855–857 — оставить fail-closed);
   - детерминированно выбирать каноническую версию (приоритет allowlist/более свежий pinned commit), альтернативу не удалять молча, а класть в отдельный карантинный артефакт (`quarantine_conflicts.jsonl` в split dir или причина `CONFLICTING_VERSION_QUARANTINE` в `sft_rejected.jsonl` для SFT + pretrain-аналог), с `doc_id`, `conflict_with`, `sha256`, причиной;
   - обновить `OUTPUT_FILENAMES`/`REQUIRED_OUTPUT_KEYS` (строки 129–146), `bundle_v3.BUNDLE_FILE_ROLES`/`REQUIRED_BUNDLE_FIELDS` (строки 44–91), `check_split` `expected_split_files` (2206), ledger `conflict_quarantine` счётчики; карантин записей не путать с source-level quarantine (`quarantine_guard.hits`).
3. **Языковые метки сохранять.** Сейчас при отсутствии `lang` подставляется `"unknown"` (строки 669, 719, 774, 858). Заменить на fail-closed/сохранение: `lang` обязателен, брать из записи/метаданных clean-корпуса, не перезаписывать при дедупликации/сегментации; проверять непустую строку; прокидывать в processed rows (1873–1899), index units (1434–1439), ledger `by_lang` (1503–1519, 1588), rejected rows (1316–1327); при конфликте языков у дублей — в карантин; в `check_split` сверять lang processed/index/ledger (уже 2645–2647, 2577–2590).
4. **Synthetic/mock маркировать отдельно.** Ввести в реестр/записи/индекс/ledger/bundle поля `synthetic: bool` и `mock: bool` (или `simulated: bool` + `content_origin: "real"|"synthetic"|"mock"`). Сейчас `synthetic` есть только в material-каталоге, в source registry отсутствует (у новых записей добавлен), в V3 коде — только hardcoded `False` (строка 1896); `mock` отсутствует. Правило: synthetic и mock никогда не смешиваются с real без отдельной маркировки в каждой строке/окне/ledger/bundle; mock-источники (например, tool_use mock) при будущем включении обязаны иметь `synthetic=true, mock=true` и отдельные счётчики; `int-persona-v2`: `synthetic=true, mock=false`.

### 2.6. Совместимость `check_split` / `bundle_v3` с расширенным allowlist и входными данными

- `bundle_v3.py` импортирует `ALLOWLIST_V3`, `SFT_OVERFLOW_POLICIES`, `preflight_sources`, `check_split` из `v3.build_dataset_v3` (строки 26–36) и проверяет `any(s not in ALLOWLIST_V3 for s in allow)` (строка 506, также `check_split` строки 2150–2152) — переключить на версионный ext-модуль/константы, иначе 29 новых источников будут отклонены.
- `bundle_v3.py`: `BUNDLE_FILE_ROLES` (44–55), `REQUIRED_BUNDLE_FIELDS` (73–91), `RUNTIME_REQUIRED` (58–66, включает `v3/build_dataset_v3.py`), проверки `builder.path`/`rt_summary` (730–735); при добавлении `v3_ext/*` и `quarantine_conflicts.jsonl` обновить все списки, `expected_split_files` в `check_split` (2206), `PROCESSED_FILENAMES`/`REQUIRED_PROCESSED_KEYS` при необходимости.
- `SFT_OVERFLOW_POLICIES`: `bundle_v3.py` строка 647 (`manifest["overflow_policy"] not in SFT_OVERFLOW_POLICIES`), строка 693–694 (сверка bundle vs split manifest), `build_dataset_v3.py` строки 1686–1692, 2130–2131, 2474–2475 (ledger) — все должны принимать `"segment"` и требовать совпадения.
- SHA-контур: `preflight_sources` сверяет `registry.sha256 == unified.refs.source_registry.sha256` (строки 423–434); новый manifest ссылается на новый реестр (`3af4c9df...`) — при сборке split manifest `inputs.registry`/`inputs.unified_manifest` должны указывать на ext-файлы и их SHA, `inputs.quarantine_index` — на канонический `INDEX.json` (`011c12f0...`); `bundle_v3._verify_quarantine_and_sources` (531–594) повторно грузит их и сверяет SHA/guard. Смешивать канонический manifest с ext-реестром нельзя: `REGISTRY_SHA_MISMATCH` (проверено валидатором).
- **Входные данные V3-ext.** Канонический `data/processed_v2/sft_raw.jsonl` (59 552 записи) содержит только `qa-oasst2` (14 397) + `se-unix`/`se-softwareengineering`/`qa-ru-stackoverflow`; `int-persona-v2` там нет. `data/processed_v2/pretrain.jsonl` содержит 7 docs-источников (включая исключённые MDN) и не содержит 28 Task04. В `candidate_merged_dataset_v1/` есть подготовленные кандидаты:
  - `pretrain/merged_pretrain.jsonl` (18 292 записи = 5 docs + 28 Task04; sha256 `c222381ad57947cf7fb1758e1ad6e15f72d762d84fd7593bcadd9528b257846d`), но у Task04 `id` = `task04:<source>:00001` и `license_verified: false` — `_check_record_common` (строки 595–611) отклонит их по `ID_PREFIX_MISMATCH`/`LICENSE_NOT_VERIFIED`. Нужен версионный нормализатор/адаптер входа: id `<source_id>:...`, `license_verified: true` после owner approval (или отказ от проверки record-флага с проверкой registry `license_status=PASS`), сохранить `license` как в clean metadata;
  - `sft/qa_oasst2.jsonl` (14 397, sha256 `c762bf4f544f08983e9bd6d568264c3ddc7fe833b63b55e3b96e5e08d77e1606`) уже совместим с V3 SFT-схемой;
  - `sft/int_persona_v2_conditional.jsonl` (414, sha256 `041163b96f8de0e6186e77957cd2b755782140cced801fedee99d82b87b9c1a3`): `id=strict_persona:...` (нужен префикс `int-persona-v2:`), `license_verified: false` (нужно `true` после письменного подтверждения владельца), `synthetic: true`; исходник — `data/sft_strict/versions/strict_persona_6c8049d8/strict_persona.jsonl` (414 записей, 207 RU / 207 EN).

## 3. Риски и открытые вопросы

1. **ALLOWLIST 34 vs 35**: если владелец/ревьюер настаивает на 34, `int-persona-v2` нельзя пропустить через `preflight_sources`/`check_split`/bundle без отдельного исключения — это ослабляет fail-closed; рекомендуется 35 и явная фиксация в owner decision.
2. **Юридические оговорки**: `QuiltMC__quilt-template-mod` — raw LICENSE не найден, лицензия `CC0-1.0 (API; raw LICENSE not found, LICENSE-TEMPLATE.md)` требует юридического подтверждения; `attribution_required=true` для CC0/Unlicense — консервативно по Q-LEG-03; `legal_clean_claim=false`.
3. **28 Task04 не оформлены материалами unified manifest** (`materials_total=44`, `counts` манифеста не менялись); для полной каталогизации потребуется отдельный шаг с material-записями и обновлением `counts`.
4. **V3-ext код ещё не написан**: валидатор доказывает только согласованность реестра/манифеста и прохождение `preflight_sources` при monkeypatch allowlist в памяти; реальная сборка V3 (сегментация, synthetic, Q-DATA-06, адаптер входов) — следующий этап.
5. **Блокеры сборки/обучения не сняты**: TH-09 не APPROVED (нужен бесплатный Kaggle benchmark + утверждение числовых лимитов), `owner_approval.json` не создан, `data/processed_v3`/`data/splits/v3`/`runs` отсутствуют, обучение не запускалось, деньги не тратились.
