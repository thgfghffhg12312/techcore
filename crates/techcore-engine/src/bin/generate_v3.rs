//! Evaluation V3 Rust generation backend (canonical `techcore.generation.v1`).
//!
//! Reuses the existing `TechCoreModel` (`.tc4`) and `TechCoreTokenizer`;
//! emits one JSON record on stdout.  Legacy `generate` (--chat) is untouched
//! and is never used by Evaluation V3 because of its EOS/template drift.
//!
//! Usage:
//!   generate_v3 --model model.tc4 --tokenizer tokenizer.json --request req.json
//!   generate_v3 --self-check
//!
//! Request JSON (schema `techcore.generate_v3.request.v1`):
//!   {"prompt_ids": [..], "max_new_tokens": 32, "mode": "greedy", "seed": 42}
//!
//! Errors are reported as one JSON object on stderr with a non-zero exit code.

use std::fs;
use std::time::Instant;

use serde_json::{json, Value};
use techcore_engine::TechCoreModel;
use techcore_tokenizer::TechCoreTokenizer;

const REQUEST_SCHEMA: &str = "techcore.generate_v3.request.v1";
const SELF_CHECK_SCHEMA: &str = "techcore.generate_v3.selfcheck.v1";
const GENERATION_SCHEMA: &str = "techcore.generation.v1";
const VOCAB_SIZE: usize = 32768;

fn fail(code: &str, message: &str) -> ! {
    let err = json!({"status": "ERROR", "code": code, "message": message});
    eprintln!("{}", err);
    std::process::exit(2);
}

fn usage() -> ! {
    eprintln!(
        "usage: generate_v3 --model <model.tc4> --tokenizer <tokenizer.json> \
--request <request.json> [--mode greedy|sampling] [--seed <u64>] | --self-check"
    );
    std::process::exit(2);
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self(s)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn pick_next(logits: &[f32], mode: &str, rng: &mut Rng) -> u32 {
    if mode == "greedy" {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        best as u32
    } else {
        let max_v = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut total = 0.0f64;
        for &v in logits {
            total += ((v as f64) - max_v).exp();
        }
        if !(total.is_finite() && total > 0.0) {
            fail("INFERENCE_ERROR", "invalid sampling distribution (non-finite total)");
        }
        let r = rng.next_f64() * total;
        let mut acc = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            acc += ((v as f64) - max_v).exp();
            if r <= acc {
                return i as u32;
            }
        }
        (logits.len() - 1) as u32
    }
}

fn self_check() -> ! {
    let out = json!({
        "schema": SELF_CHECK_SCHEMA,
        "engine": "techcore-engine",
        "binary": "generate_v3",
        "version": env!("CARGO_PKG_VERSION"),
        "generation_contract": GENERATION_SCHEMA,
        "supports": {
            "greedy": true,
            "sampling": true,
            "sampling_rng": "xorshift64star",
            "sampling_temperature": 1.0,
            "sampling_top_p": 1.0,
            "prompt_ids_input": true,
            "eos_included_contract": true
        }
    });
    println!("{}", out);
    std::process::exit(0);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut request_path: Option<String> = None;
    let mut prompt_ids_arg: Option<String> = None;
    let mut max_new_arg: Option<u64> = None;
    let mut mode_override: Option<String> = None;
    let mut seed_override: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--self-check" => self_check(),
            "--help" | "-h" => usage(),
            "--model" | "-m" => {
                i += 1;
                model_path = args.get(i).cloned();
            }
            "--tokenizer" | "-t" => {
                i += 1;
                tokenizer_path = args.get(i).cloned();
            }
            "--request" | "-r" => {
                i += 1;
                request_path = args.get(i).cloned();
            }
            "--prompt-ids" => {
                i += 1;
                prompt_ids_arg = args.get(i).cloned();
            }
            "--max-new-tokens" => {
                i += 1;
                max_new_arg = args.get(i).and_then(|s| s.parse::<u64>().ok());
                if max_new_arg.is_none() {
                    fail("ARG_INVALID", "--max-new-tokens must be a positive integer");
                }
            }
            "--mode" => {
                i += 1;
                mode_override = args.get(i).cloned();
            }
            "--seed" => {
                i += 1;
                seed_override = args.get(i).and_then(|s| s.parse::<u64>().ok());
                if seed_override.is_none() {
                    fail("ARG_INVALID", "--seed must be a non-negative integer");
                }
            }
            other => fail("ARG_INVALID", &format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let model_path = model_path.unwrap_or_else(|| fail("ARG_INVALID", "--model is required"));
    let tokenizer_path = tokenizer_path.unwrap_or_else(|| fail("ARG_INVALID", "--tokenizer is required"));

    let tok = match TechCoreTokenizer::from_file(&tokenizer_path) {
        Ok(t) => t,
        Err(e) => fail("TOKENIZER_LOAD_FAILED", &format!("cannot load tokenizer: {e}")),
    };
    let eos_id = tok.token_id("<|eos|>");
    let user_id = tok.token_id("<|user|>");
    let assistant_id = tok.token_id("<|assistant|>");
    if eos_id != Some(0) || user_id != Some(6) || assistant_id != Some(7) || tok.vocab_size() != VOCAB_SIZE {
        fail(
            "TOKENIZER_CONTRACT_MISMATCH",
            &format!(
                "tokenizer contract mismatch: eos/user/assistant={:?}/{:?}/{:?}, vocab={}",
                eos_id, user_id, assistant_id, tok.vocab_size()
            ),
        );
    }
    let eos_id = 0u32;

    let mut model = match TechCoreModel::load(&model_path) {
        Ok(m) => m,
        Err(e) => fail("MODEL_LOAD_FAILED", &format!("cannot load model {model_path}: {e}")),
    };
    let cfg = model.config().clone();
    if cfg.vocab_size != VOCAB_SIZE {
        fail(
            "MODEL_FORMAT_UNSUPPORTED",
            &format!("model vocab_size must be {VOCAB_SIZE}, got {}", cfg.vocab_size),
        );
    }

    // ---- request --------------------------------------------------------
    let mut prompt_ids: Vec<u32> = Vec::new();
    let mut max_new_tokens: u64 = 0;
    let mut mode = String::from("greedy");
    let mut seed: u64 = 0;

    if let Some(rp) = request_path.as_ref() {
        let text = match fs::read_to_string(rp) {
            Ok(t) => t,
            Err(e) => fail("REQUEST_INVALID", &format!("cannot read request {rp}: {e}")),
        };
        let v: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => fail("REQUEST_INVALID", &format!("invalid request JSON: {e}")),
        };
        if v.get("schema").and_then(|x| x.as_str()) != Some(REQUEST_SCHEMA) {
            fail("REQUEST_INVALID", &format!("request schema must be {REQUEST_SCHEMA}"));
        }
        let arr = match v.get("prompt_ids").and_then(|x| x.as_array()) {
            Some(a) => a,
            None => fail("REQUEST_INVALID", "prompt_ids must be an array"),
        };
        for item in arr {
            match item.as_u64() {
                Some(t) if t < cfg.vocab_size as u64 => prompt_ids.push(t as u32),
                _ => fail("PROMPT_INVALID", "prompt_ids must contain integers in [0, vocab_size)"),
            }
        }
        max_new_tokens = match v.get("max_new_tokens").and_then(|x| x.as_u64()) {
            Some(n) if n >= 1 && n <= 1_000_000 => n,
            _ => fail("REQUEST_INVALID", "max_new_tokens must be an integer in [1, 1000000]"),
        };
        if let Some(m) = v.get("mode") {
            match m.as_str() {
                Some(s @ ("greedy" | "sampling")) => mode = s.to_string(),
                _ => fail("REQUEST_INVALID", "mode must be 'greedy' or 'sampling'"),
            }
        }
        if let Some(s) = v.get("seed") {
            match s.as_u64() {
                Some(x) => seed = x,
                None => fail("REQUEST_INVALID", "seed must be a non-negative integer"),
            }
        }
    } else if let Some(list) = prompt_ids_arg.as_ref() {
        for part in list.split(',').filter(|s| !s.trim().is_empty()) {
            match part.trim().parse::<u64>() {
                Ok(t) if t < cfg.vocab_size as u64 => prompt_ids.push(t as u32),
                _ => fail("PROMPT_INVALID", "invalid token id in --prompt-ids"),
            }
        }
        max_new_tokens = max_new_arg.unwrap_or(16);
    } else {
        fail("REQUEST_INVALID", "either --request or --prompt-ids is required");
    }
    if let Some(m) = mode_override.as_ref() {
        if m != "greedy" && m != "sampling" {
            fail("ARG_INVALID", "--mode must be 'greedy' or 'sampling'");
        }
        mode = m.clone();
    }
    if let Some(s) = seed_override {
        seed = s;
    }
    if prompt_ids.is_empty() {
        fail("PROMPT_INVALID", "prompt_ids must be non-empty");
    }
    if prompt_ids.len() >= cfg.max_seq_len {
        fail(
            "PROMPT_EXCEEDS_CONTEXT",
            &format!(
                "prompt_tokens={} leaves no generation room (max_seq_len={})",
                prompt_ids.len(),
                cfg.max_seq_len
            ),
        );
    }

    let available = cfg.max_seq_len - prompt_ids.len();
    let allowed = (max_new_tokens as usize).min(available);
    let limited_by_seq_len = (max_new_tokens as usize) > available;
    let prompt_len = prompt_ids.len();
    let mut rng = Rng::new(seed);
    let t0 = Instant::now();
    model.reset();

    let mut next: u32 = {
        let logits = model.forward(&prompt_ids, 0);
        if !logits.iter().all(|v| v.is_finite()) {
            fail("INFERENCE_ERROR", "non-finite logits after prefill");
        }
        pick_next(logits, &mode, &mut rng)
    };
    let mut generated: Vec<u32> = Vec::with_capacity(allowed);
    let stop_reason: &str;
    loop {
        generated.push(next);
        if next == eos_id {
            stop_reason = "eos";
            break;
        }
        if generated.len() >= allowed {
            stop_reason = if limited_by_seq_len { "max_seq_len" } else { "max_new_tokens" };
            break;
        }
        let pos = prompt_len + generated.len() - 1;
        let n = {
            let logits = model.forward(&[next], pos);
            if !logits.iter().all(|v| v.is_finite()) {
                fail("INFERENCE_ERROR", &format!("non-finite logits at decode step {}", generated.len()));
            }
            pick_next(logits, &mode, &mut rng)
        };
        next = n;
    }
    let duration_ms = {
        let us = t0.elapsed().as_micros() as f64;
        (us / 1000.0 * 1000.0).round() / 1000.0
    };

    let completion_ids: Vec<u32> = generated.iter().copied().filter(|&t| t != eos_id).collect();
    let ended = stop_reason == "eos";
    let text = tok.decode(&completion_ids);
    let sampling_meta = if mode == "sampling" {
        json!({
            "rng": "xorshift64star",
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": seed
        })
    } else {
        Value::Null
    };

    let out = json!({
        "schema": GENERATION_SCHEMA,
        "generated_token_ids": generated,
        "stop_reason": stop_reason,
        "ended_with_eos": ended,
        "completion_tokens": completion_ids.len(),
        "decoding_steps": generated.len(),
        "text": text,
        "metadata": {
            "backend": "rust",
            "schema": GENERATION_SCHEMA,
            "engine": "techcore-engine",
            "mode": mode,
            "seed": seed,
            "prompt_tokens": prompt_len,
            "generated_token_count": generated.len(),
            "completion_tokens": completion_ids.len(),
            "finish_reason": stop_reason,
            "eos_observed": ended,
            "duration_ms": duration_ms,
            "error": null,
            "config": {
                "vocab_size": cfg.vocab_size,
                "d_model": cfg.d_model,
                "n_layers": cfg.n_layers,
                "n_heads": cfg.n_heads,
                "n_kv_heads": cfg.n_kv_heads,
                "d_ff": cfg.d_ff,
                "max_seq_len": cfg.max_seq_len,
                "rope_theta": cfg.rope_theta,
                "eps": cfg.eps,
                "tie_word_embeddings": cfg.tie_word_embeddings
            },
            "sampling": sampling_meta,
            "tokenizer_contract": {
                "eos_id": 0,
                "user_id": 6,
                "assistant_id": 7,
                "vocab_size": VOCAB_SIZE
            }
        }
    });
    println!("{}", out);
}
