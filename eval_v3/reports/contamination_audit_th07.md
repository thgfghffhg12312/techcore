# TH-07 Contamination Audit Report (Evaluation V3)

- **Status:** `BLOCKED_NEEDS_OWNER_TH-07`
- **Schema:** `techcore.eval_v3.contamination_audit_th07.v1`
- **Prompts checked:** 228 (all four V3 suites)
- **Thresholds:** `None` — NEEDS_OWNER_TH-07
- **Never PASS:** complete corpus / benchmark test splits / derived-synthetic variants are not available locally; no zero-contamination claim is made.

## Sources checked (full streaming scan)

| Source | Category | Bytes | SHA-256 | Records | Records with overlap | Exact |
|---|---|---:|---|---:|---:|---:|
| processed_v2/sft_raw.jsonl | v2_processed_training_corpus | 307854554 | `e7fb307c1a977aa63367c80004261e256297eac012778e56ef05a0ee7a18090f` | 59552 | 921 | 0 |
| processed_v2/pretrain.jsonl | v2_processed_training_corpus | 125065445 | `8e5a2b21325d1d463ae2ee6b704dbdc79f01e8358f9b55e24ff0f97d931c3348` | 23857 | 313 | 0 |

## Coverage and gaps

- Available sources fully scanned: processed_v2/sft_raw.jsonl, processed_v2/pretrain.jsonl
- Categories scanned: v2_processed_training_corpus
- V3 processed corpora found: none
- Benchmark splits scanned: none
- Derived/synthetic variants scanned: none
- Missing required categories: v3_processed_corpus, full_pass_corpus, benchmark_split, derived_variant
- Full PASS corpus available: **False**
- Benchmark test splits available: **False**
- Derived/synthetic variants available: **False**
- Complete corpus coverage: **False** (fail-closed=True; thresholds still `NEEDS_OWNER_TH-07`; never PASS)
- Missing directories: data/benchmark_splits, data/benchmarks, data/eval_v3_benchmark_splits, data/processed_v3, data/processed_v3/benchmark_splits, data/processed_v3/derived_variants
- Missing inputs: 6 recorded (missing dirs/sources/empty sources)
- Empty/incomplete sources: none
- Manifests discovered: none

### Per-source coverage

- `processed_v2/sft_raw.jsonl` (v2_processed_training_corpus): coverage=`FULL_FILE_STREAMED`, records=59552, fully_scanned=True
- `processed_v2/pretrain.jsonl` (v2_processed_training_corpus): coverage=`FULL_FILE_STREAMED`, records=23857, fully_scanned=True

### Derived / synthetic families

- Status: `NOT_AVAILABLE_UNRESOLVED_NEEDS_OWNER_TH-07`
- Local copies checked: none
- Families tracked: GSM8K, MATH, HumanEval, MBPP, EvalPlus, MMLU, ARC, HellaSwag, Winogrande, TruthfulQA, BIG-bench, aime, math_dataset, SVAMP, OpenR1-Math, NuminaMath, OpenCodeReasoning, TACO, code_contests

### Exclusions
- `data/processed_v2/quarantine.jsonl`: quarantine excluded from training by policy; not part of training corpus; not scanned
- `data/raw_data/`: external raw bulk sources not scanned; not part of frozen evaluation scan scope
- `data/processed_v3/* (V3 corpus)`: auto-discovered and scanned if present; V3 frozen PASS corpus/bins do not exist yet (blocked by owner decisions)
- `data/agent_skills/tool_use_v2/eval/tool_use_v2_eval.jsonl`: held-out evaluation reference records (not training data); scanned as eval provenance only, not as training source

### Unavailable scope
- benchmark test splits (GSM8K/MATH/HumanEval/MBPP/etc.) — `NOT_AVAILABLE_LOCALLY` (cannot verify test-split contamination)
- derived/synthetic variants of benchmark tasks — `NOT_AVAILABLE_LOCALLY` (cannot verify derivative contamination)
- full frozen PASS corpus / V3 bins — `NOT_CREATED` (complete PASS-corpus coverage impossible / unverified)
- raw_data external downloads — `NOT_SCANNED_EXCLUDED` (excluded from scan; coverage limited to explicit/processed local JSONL corpora)
- fuzzy threshold calibration controls/ROC — `NEEDS_OWNER_TH-07` (no fuzzy PASS/FAIL threshold applied)

## Match summary

- Exact prompt matches: **0** across 0 prompts
- Exact content-signature matches (technical/boilerplate removed): **0**
- Fuzzy candidates (diagnostic, no threshold): **2477** across 45 prompts
- Strict 13-gram matching prompts: **0**
- Unresolved possible-contamination prompts: **0**
- Shared technical terminology/boilerplate only: **45**
- No match in available sources: **183**

### Classification counts

- `no_match_in_available_sources`: 183
- `shared_technical_terminology_or_boilerplate_only`: 45

## Unresolved / exact / content-match items

- No exact prompt/content-exact or possible content-overlap candidates in the available scanned sources (still NOT a PASS: coverage incomplete, threshold unapproved).

## Limitations

- Fuzzy/n-gram threshold calibration (controls, ROC, 13-gram policy) is not approved; no numeric threshold is applied.
- 5-word prefilter catches exact prompt matches for prompts with >=5 normalized words; prompts shorter than 5 words are exact-checked separately, but sub-5-word fuzzy/n-gram overlaps are not scored.
- N-gram overlap uses normalized unicode words (casefolded, punctuation removed); semantic/paraphrase contamination is not detected.
- Derived/synthetic datasets, benchmark test splits and the full frozen V3 PASS corpus are only audited when local files are explicitly present/discovered; missing inputs are reported as coverage gaps and status stays BLOCKED.
- Default discovery scans processed_v2 sft_raw/pretrain plus local data/processed_v3/*.jsonl and optional benchmark/derived directories; raw external dumps and quarantine are excluded (quarantine is excluded from training by policy and not scanned).
- Matches are diagnostic evidence for human/owner review; no contamination PASS is declared even when all local sources are clean.
