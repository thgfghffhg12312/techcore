# eos_decoding_v3.jsonl — change log

## 1.1.0 (2026-12-30, Task 03 / Part C)

Reasons for change (Task 02 defect + TH-02 minimum coverage):

1. **Encoding defect in 1.0.0**: the ten original tasks were written through a
   PowerShell pipeline that lost Cyrillic characters; Russian prompts and
   Russian rubric descriptions were stored as literal `?` (0x3F) bytes.
   In 1.1.0 the Russian text of the ten original tasks was reconstructed from
   their preserved ids, checks, rubric criterion ids and intended semantics.
   Task ids, checks, modes, dimensions, languages and max_new_tokens of the
   original tasks are unchanged.
2. **TH-02 coverage**: TH-02 requires **at least 100 prompts with manual
   annotation**. 1.0.0 contained only 10 prompts. 1.1.0 contains **100**
   prompts (the 10 original ids preserved + 90 new authored tasks). No prompts
   were copied from training data; all are project-authored evaluation tasks.
3. Added `eos_case` classification for EOS analysis and `suite_version`
   bumped `1.0.0 -> 1.1.0`.

## 1.1.0 composition

| Property | Value |
|---|---|
| tasks | 100 |
| languages | 50 ru / 50 en |
| dimensions | 8 (all `REQUIRED_DIMENSIONS_V3`) |
| modes | 77 auto / 21 hybrid / 2 manual |
| max_new_tokens | 32, 40, 48, 64, 80, 96, 128, 160, 192, 256 |
| `eos_case` | short_exact, json_contract, code_answer, math_steps, step_reasoning, structured_list, long_explanation, early_eos_risk |
| license | PROJECT_INTERNAL_EVAL_ONLY |
| contamination_status | PENDING_TH-07 (no clean claim) |
| frozen_at | PENDING_EVAL-02 (not frozen) |

## Status of manual annotation

`eval_v3/eos_annotation_template.jsonl` contains **100 unannotated rows**
(status `NEEDS_HUMAN_ANNOTATION`). No independent human annotation exists in
this task, therefore TH-02 remains **NEEDS_OWNER / BLOCKED** and the suite is
not PASS and not frozen.

## Validation

`eval_v3/protocol.py::load_suite` validates every row (schema, modes, checks,
rubrics, UTF-8). `eval_v3/audit_suites.py` records the audit in
`eval_v3/reports/suite_audit_v3.json`.
