# Task 04 — Python/Rust Comparable Verification, Metadata & CPU Micro Benchmark

- **Status:** `CPU_MICRO_SMOKE_VERIFIED_PARTIAL_NEEDS_OWNER_TH-06` (all_checks_ok=True)
- **Generated (UTC):** 2026-12-30T08:53:03Z
- **Schema:** `techcore.eval_v3.task04_cpu_parity_reproducibility.v1`
- **TH-06:** `NEEDS_OWNER_TH-06`, thresholds=`None`, parity_claimed=`False`
- **Model scope:** params=4489856, is_50m_v3_config=False, micro_smoke_only=True, real_50m_v3=False, scope=MICRO_SMOKE_ONLY_NOT_50M_PARITY
- **Never production evidence:** this report is a CPU technical verification; 50M V3 production evidence and owner-approved TH-06 tolerances are absent.
- **Real 50M parity protocol:** `eval_v3/reports/PARITY_PROTOCOL_50M_V3.md` (real_50m_contract_ok=False); micro smoke checks are NEVER 50M parity.

## Checks

| Check | OK |
|---|---|
| tokenizer_contract | **True** |
| prompt_ids_suite_deterministic | **True** |
| micro_scope_explicitly_not_50m_parity | **True** |
| python_backend_preflight | **True** |
| rust_backend_preflight | **True** |
| greedy_token_and_contract_parity | **True** |
| python_greedy_deterministic | **True** |
| rust_greedy_deterministic | **True** |
| python_sampling_deterministic_per_backend | **True** |
| rust_sampling_deterministic_per_backend | **True** |
| generation_metadata_required_keys | **True** |
| metadata_identity_and_hashes | **True** |
| config_semantics_match_python_rust | **True** |

## Tokenizer and prompt contract

- Tokenizer: `D:\coding\LLM\techcore\data\tokenizer.json` SHA-256 `e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2`, vocab=32768, ids={'eos_id': 0, 'user_id': 6, 'assistant_id': 7}
- Special token ids: `{'<|eos|>': 0, '<|fim_prefix|>': 1, '<|fim_suffix|>': 2, '<|fim_middle|>': 3, '<|think|>': 4, '</|think|>': 5, '<|user|>': 6, '<|assistant|>': 7}`
- Suite prompts verified: 100 (min/max/mean tokens: 31/122/58.91)
- Prompt IDs tree SHA-256: `2e8d7f4c577c916ec271e767b3036d1b00cd0bc70008ca9a2d96dd8468e4cea0`
- Parity task `EOS-ALGO-EN-04`: prompt_tokens=52, tail_ids=[7269, 13487, 0, 7]

## Artifacts and reproducibility fingerprints

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `data/tokenizer.json` | 1079115 | `e1e28034aca417244dd48b0d00674a2fae4f033ec16d40be127ce44eaf3bdbf2` |
| `eval suite` | 90966 | `07b439ff4585d7510d6b13bdc1c00afc109ff6159e982fcf02619e1dcc96ac8a` |
| `model.safetensors` | 17961248 | `d549b75ca6cd8e7b6ef4da67c32b143c907b3c3a1d23df69b453d91f236dac2b` |
| `config.json` | 217 | `5182aa92e4df752fe1245411b456d78705a10890151c915365cdb68c516c32d1` |
| `checkpoint.pt` | 53902187 | `69c7ebb7bd50db7d3173d465bb1e638b927ca453afdfefd67895c2e4147006da` |
| `model.tc4` | 4906704 | `7707828fa2b3a1b96d276059643fd93e67443cd505555208f603aa6809b89508` |
| `generate_v3 binary` | 3490304 | `84469fae7fac9f041ac9609e2ff318defd3882da92895a863dbcabc894c42d3b` |

- Safetensors header: 20 tensors, dtypes=['F32'], header_metadata={'format': 'pt', 'step': '5'}
- Config fields: `{'vocab_size': 32768, 'd_model': 128, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'd_ff': 256, 'max_seq_len': 1024, 'rope_theta': 100000.0, 'tie_word_embeddings': True, 'eps': 1e-05}`; expected params formula=4489856
- Python vs Rust config digest note: Python hashes `config.json` bytes; Rust hashes canonical embedded config (eps is float32-rounded in `.tc4`); both digests recorded separately.

## Generation parity and metadata

- Greedy token IDs (Python): `[266, 266, 266, 266]`
- Greedy token IDs (Rust): `[266, 266, 266, 266]`
- Equal: **True**; stop_reason=`max_new_tokens`; ended_with_eos=False; completion_tokens=4
- Sampling determinism per backend: Python `[[3696, 1707], [3696, 1707]]`, Rust `[[26877, 30405], [26877, 30405]]` (cross-backend equality not required by design).

## CPU-only micro benchmark

- Status: `CPU_MICRO_SMOKE_BENCHMARK_ONLY_NOT_50M_NOT_GPU`; gpu_used=False; gpu_benchmark_runs=0
- Environment: Windows-10-10.0.26300-SP0; Python 3.11.4; torch `2.0.1+cpu`; cuda_available=False; cpu_count=16
- Python initial load wall ms: 6162.935; Rust preflight wall ms: 252.293
- Greedy 3 runs × max_new_tokens=4:
  - Python wall ms: {'runs': 3, 'min_ms': 52.356, 'median_ms': 71.156, 'max_ms': 119.653, 'mean_ms': 81.055, 'all_ms': [119.653, 52.356, 71.156]}
  - Rust wall ms: {'runs': 3, 'min_ms': 245.115, 'median_ms': 320.45, 'max_ms': 357.507, 'mean_ms': 307.691, 'all_ms': [320.45, 245.115, 357.507]}
  - Python internal duration_ms: {'runs': 3, 'min_ms': 51.455, 'median_ms': 69.758, 'max_ms': 118.567, 'mean_ms': 79.927, 'all_ms': [118.567, 51.455, 69.758]}
  - Rust internal duration_ms: {'runs': 3, 'min_ms': 81.764, 'median_ms': 103.299, 'max_ms': 124.306, 'mean_ms': 103.123, 'all_ms': [103.299, 81.764, 124.306]}

- CPU wall timings include Python in-process decode call / Rust subprocess invocation (including process startup and .tc4 load inside duration). Micro 4.49M fixture only; timings are NOT 50M throughput, NOT training step benchmarks and NOT GPU benchmarks.
- GPU benchmark requirements: `eval_v3/reports/task04_gpu_benchmark_requirements.md` (document only; no GPU benchmark run).

## Limitations

- Micro smoke artifacts (4 489 856 params) are not 50M V3 weights; no 50M parity or performance claim.
- TH-06 numeric tolerances and L0-L2 policy are not owner-approved; parity_claimed=false.
- Sampling RNG differs by design between Python and Rust; only per-backend determinism is checked.
- No GPU/CUDA locally; gpu_benchmark_runs=0; no training, no cloud spend, no owner decisions changed.
