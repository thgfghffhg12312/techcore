# repetition_v3.jsonl — change log

## 1.1.0 (2026-12-30, Task 03 / Part C)

Reason for change (Task 02 encoding defect):

- In 1.0.0, Russian prompts of `REP-MATH-RU-02`, `REP-CODE-RU-04`,
  `REP-TECH-RU-05`, `REP-IF-RU-07` and rubric descriptions of `REP-CODE-EN-03`
  and `REP-TECH-RU-05` were corrupted to literal `?` (0x3F) bytes by a
  PowerShell encoding loss.
- In 1.1.0 the text is restored as clean UTF-8 from the preserved ids,
  checks, rubric criterion ids and intended semantics. No task was added or
  removed: ids, dimensions, languages, eval modes, max_new_tokens and checks
  are unchanged (8 tasks: 4 ru / 4 en; 4 auto / 3 hybrid / 1 manual).
- `suite_version` bumped `1.0.0 -> 1.1.0`.

## TH-04 status

- Metrics and method definitions: `eval_v3/repetition_th04.py` and
  `eval_v3/reports/repetition_th04_method.json`.
- No thresholds are defined here. Absolute thresholds and V2-baseline slices
  remain **NEEDS_OWNER (TH-04)**. Suite is not frozen (`PENDING_EVAL-02`) and
  contamination status remains `PENDING_TH-07`.
