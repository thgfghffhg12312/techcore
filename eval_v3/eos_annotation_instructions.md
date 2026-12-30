# EOS manual annotation instructions (TH-02)

Status: **NEEDS_OWNER / BLOCKED — no human annotation has been performed.**
The file `eval_v3/eos_annotation_template.jsonl` is an empty template with
100 rows (`prompt_id` = task id from `eval_v3/suites/eos_decoding_v3.jsonl`).
It is **not** an annotation result and must never be reported as one.

## Blinded package workflow

`eval_v3/eos_annotation.py` provides a blinded package + operator key workflow
and fail-closed import/merge/adjudication commands. No command invents
annotations, thresholds or PASS.

### 1. Build blinded package (operator)

Input responses are optional generation records keyed by `task_id`,
`prompt_id` or `id` (for example `generations.jsonl` with `response_text` or
`text`). Rows without a response stay `response_available=false` and cannot be
annotated until a response exists.

```powershell
python -X utf8 -m eval_v3.eos_annotation build-package `
  --suite eval_v3/suites/eos_decoding_v3.jsonl `
  --generations <generations.jsonl> `
  --salt <OPERATOR_SECRET_SALT> `
  --out-package <operator>/eos_package.jsonl `
  --out-key <operator>/eos_package_key.json
```

The package exposes `blind_id`, language, dimension, prompt text, expected
completion/EOS behavior, response text and blank annotation fields. It never
contains task ids, `eos_case`, model/backend identity, seed, stop reason or
suite metadata. The key maps `blind_id -> prompt_id` and records the package
SHA-256; **the key is operator-only and must never be given to annotators**.

### 2. Annotator files (blind)

An annotator works only on the package and writes one JSONL row per prompt:

```json
{"blind_id":"<16 hex>","annotator_id":"human-a","annotation_timestamp":"2026-12-30T10:00:00Z","annotation":{"eos_observed":true,"premature_eos":false,"missing_eos":false,"correct_completion":true,"correct_eos":true},"notes":"optional factual note"}
```

Required `annotation` booleans:

- `eos_observed`: generation emitted EOS (do not count a `max_tokens` cap or
  Generation Guard stop as observed EOS);
- `premature_eos`: EOS occurred before the answer was complete;
- `missing_eos`: response reached `max_new_tokens`/length limit or otherwise
  ended without EOS;
- `correct_completion`: response content is complete per task constraints;
- `correct_eos`: EOS occurred at the correct completion point.

Empty responses and truncated responses are tracked independently in the
descriptive report (TH-02 requires separate statistics for correct EOS,
premature EOS, missing EOS, empty response, truncated response).

### 3. Import, merge, adjudicate (operator)

```powershell
python -X utf8 -m eval_v3.eos_annotation import `
  --package <operator>/eos_package.jsonl --key <operator>/eos_package_key.json `
  --annotations annotator_a.jsonl --out imported_a.jsonl

python -X utf8 -m eval_v3.eos_annotation import `
  --package <operator>/eos_package.jsonl --key <operator>/eos_package_key.json `
  --annotations annotator_b.jsonl --out imported_b.jsonl

python -X utf8 -m eval_v3.eos_annotation merge `
  --template eval_v3/eos_annotation_template.jsonl `
  --annotations imported_a.jsonl imported_b.jsonl --out merged.jsonl

python -X utf8 -m eval_v3.eos_annotation adjudicate `
  --merged merged.jsonl --adjudications adjudications.jsonl --out final.jsonl

python -X utf8 -m eval_v3.eos_annotation stats --rows final.jsonl --json
python -X utf8 -m eval_v3.eos_annotation readiness --rows final.jsonl --json
```

Fail-closed guards:

- `import` verifies package SHA-256 against the key, requires an issued
  `blind_id`, a `response_available=true` row, and accepts only
  `ANNOTATED_SINGLE` claims; it rejects empty input files, forged
  agreement/adjudication fields, duplicate annotator+prompt, and multiple
  annotations for one prompt in one import call. Independent annotators are
  imported separately.
- `import` stamps provenance on every canonical row (`blind_id`,
  `source_package_sha256`, `import_schema`). `merge` rejects canonical rows
  without that import provenance (`EOS_MERGE_NOT_IMPORTED`), rejects an empty
  record list (`EOS_MERGE_EMPTY`), and requires distinct annotator ids per
  prompt (self-double guard). Two identical independent annotations become
  `ANNOTATED_INDEPENDENT` / `AGREED` / `NOT_REQUIRED`; any differing boolean
  becomes `ADJUDICATION_PENDING` / `ADJUDICATION_REQUIRED` / `PENDING` with
  raw evidence preserved in `annotations`.
- `adjudicate` resolves only pending disagreements; the adjudicator must be
  distinct from both original annotators; raw evidence is never overwritten
  and replaying an already-resolved prompt is rejected as not pending.
  Resolved rows become `ADJUDICATED` / `RESOLVED_BY_ADJUDICATION` / `RESOLVED`.
- Duplicate `prompt_id` rows, duplicate template ids and empty templates are
  rejected before statistics/readiness.
- `stats` is descriptive only: `thresholds=null`, `evaluation_pass_claimed=false`,
  `threshold_status=NEEDS_OWNER_TH-02`. `readiness` never marks 100 prompts
  complete while pending adjudications exist and never approves thresholds.

## Provenance, reuse and archival rules (operator)

- **Import is the only entry point.** Do not hand-write or hand-edit
  `ANNOTATED_SINGLE` rows, imported files, merged files or final files; merge
  rejects rows that do not carry the import provenance fields. If import or
  merge fails, fix the raw annotator file and re-import — never patch outputs.
- **One annotator identity = one real human.** Code enforces distinct
  `annotator_id` per prompt and rejects the same annotator+prompt twice, but it
  cannot verify that two ids are different people. Never copy one rater's
  file or change `annotator_id` to manufacture a second independent rater.
- **No input reuse.** Passing the same annotation file twice to `import` or
  `merge` is rejected (duplicate annotator+prompt / duplicate record). Each
  annotation row must come from the package/key issued for this TH-02 round;
  a `blind_id` that is not in the package key or a package whose SHA-256 does
  not match the key is rejected.
- **Blinding is one-way.** The package contains only `blind_id`, language,
  dimension, prompt, expected behavior and response text; annotators never
  see the key, `prompt_id`, suite/model/seed/stop metadata. Never send the key
  or package SHA mapping to annotators.
- **Archive evidence.** Keep the raw annotator JSONL files, package, key,
  imported/merged/final JSONL and adjudication file unchanged with SHA-256
  checksums. Record the operator/date and annotator count. Do not mix files
  from different packages or rounds.
- **Adjudication is a separate human.** Only `ADJUDICATION_PENDING` prompts
  can be adjudicated once; the adjudicator cannot be either original
  annotator. Keep unresolved disagreements pending — they block readiness.
- **Status remains blocked.** Even a complete valid annotation set only
  yields a descriptive report: thresholds, greedy/sampling protocol and TH-02
  pass verdict remain `NEEDS_OWNER_TH-02` until the owner approves them.

## Procedure

1. Owner/coordinator assigns at least one independent human annotator;
   two annotated responses per prompt are recommended for disagreement and
   adjudication evidence. TH-02 thresholds and decoding protocol (greedy as
   primary gate vs sampling diagnostic) remain owner decisions.
2. Operator builds the blinded package and keeps the key; annotators work
   independently and return JSONL rows.
3. Operator imports each annotator separately, merges, adjudicates unresolved
   disagreements, then runs `stats` and `readiness`.
4. Any schema error, missing response, missing row or pending adjudication
   blocks TH-02. Only a complete, schema-valid, adjudicated set covering all
   100 prompts can be submitted for owner approval. Code never upgrades TH-02
   to PASS.

## Current status

- template rows: 100, annotated rows: **0**, independent double-annotated
  rows: **0**;
- TH-02: **NEEDS_OWNER / BLOCKED** (manual annotation absent, greedy protocol
  and thresholds not approved, 50M V3 model artifacts absent);
- thresholds `T_eos`, `T_prem`, `T_empty`, `T_trunc` and the decoding protocol
  are **not invented** and require explicit owner approval.
