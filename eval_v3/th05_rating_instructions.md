# TH-05 manual rubric rating workflow (blinded double rating)

Status: **NEEDS_OWNER / BLOCKED — no human rating has been performed.**
`eval_v3/manual_rating_template_th05.jsonl` is an empty 142-slot template
(71 manual/hybrid tasks × slot A/B; minimum 96 completed ratings). It is not a
rating result. `eval_v3/reports/rubric_th05.json` defines 8 criteria with
0–4 anchors; agreement metric/threshold, double-rating share, adjudication
procedure, rater pool and min_pass_share remain `NEEDS_OWNER_TH-05`.

## Blinded package workflow

Each independent rater gets a separate package for one slot (`slot-A`,
`slot-B` or `slot-C`) and its operator-only key. Never share responses
between raters or give the key to a rater. Use a distinct salt (or distinct
slot) per rater; the package contains `blind_id`, prompt, optional response,
rubric version and blank scores only — no task id, model identity, seed,
auto-result or verdict.

```powershell
python -X utf8 -m eval_v3.rubric_th05 build-package `
  --slot slot-A --suite eval_v3/suites/eval_v1_adapter_v3.jsonl `
  eval_v3/suites/eos_decoding_v3.jsonl eval_v3/suites/repetition_v3.jsonl `
  --responses <responses.jsonl> --salt <OPERATOR_SECRET_SALT> `
  --out-package <operator>/th05_slot_A.jsonl `
  --out-key <operator>/th05_slot_A.key.json
```

Responses are optional JSONL records keyed by `task_id`, `prompt_id` or `id`.
Rows without a response stay `response_available=false` and cannot be rated.
Repeat `build-package` with `--slot slot-B` for the second independent rater.

A rater returns one JSONL row per task with:

```json
{"blind_id":"<16 hex>","annotator_id":"rater-a","rating_timestamp":"2026-12-30T10:00:00Z","scores":{"correctness":4,"completeness":4,"reasoning_quality":4,"instruction_following":4,"code_correctness":4,"explanation_quality":4,"uncertainty_handling":4,"hallucination_unsupported_claims":4},"overall_pass":true,"notes":"optional factual note"}
```

All 8 criteria must be integers 0–4 and `overall_pass` must be an explicit
boolean; partial ratings are rejected.

## Import, merge, adjudicate (operator)

```powershell
python -X utf8 -m eval_v3.rubric_th05 import `
  --package <operator>/th05_slot_A.jsonl --key <operator>/th05_slot_A.key.json `
  --ratings rater_a.jsonl --out imported_a.jsonl

python -X utf8 -m eval_v3.rubric_th05 import `
  --package <operator>/th05_slot_B.jsonl --key <operator>/th05_slot_B.key.json `
  --ratings rater_b.jsonl --out imported_b.jsonl

python -X utf8 -m eval_v3.rubric_th05 merge `
  --template eval_v3/manual_rating_template_th05.jsonl `
  --ratings imported_a.jsonl imported_b.jsonl --out merged.jsonl

python -X utf8 -m eval_v3.rubric_th05 adjudicate `
  --merged merged.jsonl --adjudications adjudications.jsonl --out final.jsonl

python -X utf8 -m eval_v3.rubric_th05 status --rows final.jsonl --json
```

Fail-closed guards:

- `import` verifies package SHA-256 against the key, requires an issued
  `blind_id` with `response_available=true`, accepts only `ANNOTATED_SINGLE`
  claims, rejects empty input files, forged
  agreement/adjudication/auto_result/final/verdict fields and duplicate slot
  ratings.
- Imported rows carry provenance (`blind_id`, `source_package_sha256`,
  `import_schema`). `merge` rejects rows without that provenance
  (`TH05_MERGE_NOT_IMPORTED`), rejects an empty record list
  (`TH05_MERGE_EMPTY`), requires distinct `annotator_id` values across slots
  for the same task (self-double guard), and rejects reuse of the same
  `blind_id` across slots (`TH05_MERGE_BLIND_ID_REUSE`). Equal independent
  ratings become `ANNOTATED_INDEPENDENT` / `AGREED` / `NOT_REQUIRED`;
  differing scores or `overall_pass` become `ANNOTATED_INDEPENDENT` /
  `ADJUDICATION_REQUIRED` / `PENDING` with `ratings_evidence` preserved.
- `adjudicate` applies only to pending disagreements whose preserved
  `ratings_evidence` matches the actual completed rows; the adjudicator must
  differ from all original raters; resolved rows become `ADJUDICATED` /
  `RESOLVED_BY_ADJUDICATION` / `RESOLVED`; replaying an adjudication is
  rejected as not pending.
- Duplicate `rating_id` / task+slot rows, invalid `rating_id` formats, wrong
  rubric/threshold status and mismatched evidence are rejected before merge,
  adjudication or aggregation.
- `status` (aggregate) is descriptive only: `thresholds=null`,
  `agreement_metric=null`, `pass_verdict=null`, status
  `BLOCKED_NEEDS_HUMAN_RATINGS` until at least 96 completed ratings, then
  `COMPLETE_PENDING_OWNER_THRESHOLDS`; it never claims TH-05 PASS.

## Provenance, reuse and archival rules (operator)

- **One slot package per rater.** Build a separate package/key pair for each
  rater slot (`slot-A`, `slot-B`, `slot-C`) and use distinct salts. Never
  reuse one package/key for two slots or two raters, and never show a key or
  another rater's response/package to a rater.
- **Import is the only entry point.** Do not hand-write or hand-edit
  `ANNOTATED_SINGLE`/merged/final rows; `merge` rejects rows lacking import
  provenance. If import/merge fails, fix the raw rater file and re-import.
- **One annotator identity = one real human.** Code rejects the same
  `annotator_id` in multiple slots for a task, duplicate slots and duplicate
  input files, but cannot verify human identity. Never copy a rating or
  rename `annotator_id` to fake a second independent rater.
- **No reuse of responses or ratings.** A `blind_id` is bound to one
  task+slot; unknown blind ids and package/key SHA mismatches are rejected.
  Same `blind_id` across slots, duplicate task+slot, duplicate `rating_id`
  and repeated files are rejected.
- **Adjudication is a separate human and a separate owner-approved step.**
  Code support for applying adjudication is engineering tooling only: the
  formal adjudication procedure, rater pool, agreement metric/threshold,
  double-rating share and `min_pass_share` remain `NEEDS_OWNER_TH-05`. Do not
  treat adjudicated rows as a pass until the owner approves the protocol.
- **Archive evidence.** Keep raw rater JSONL, package/key pairs,
  imported/merged/final JSONL and adjudication files unchanged with SHA-256
  checksums and operator/date metadata. Do not mix packages or rounds.
- **Status remains blocked.** Aggregates never define thresholds or PASS;
  fixed 50M benchmarks still require real 50M artifacts and owner approval.

## Current status

- template slots: 142, completed ratings: **0**, minimum required: 96;
- independent raters / adjudicated disagreements: **0**;
- TH-05 thresholds and agreement metric/procedure remain **NEEDS_OWNER_TH-05**;
  real 50M V3 evaluation runs are impossible without 50M artifacts.
