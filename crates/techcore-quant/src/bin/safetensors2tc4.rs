//! Convert a float32 `.safetensors` model into `.tc4`.
//!
//! Usage:
//!   safetensors2tc4 <input.safetensors> <output.tc4> <config.json> [--f32]
//!
//! `<config.json>` is the model config written by `trainer/train.py` (same
//! fields as `ModelConfig`). Without `--f32` the output is quantized
//! (Q4_0 matrices, Q8_0 embeddings, F32 norms).

use std::path::Path;

use techcore_common::ModelConfig;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let positional: Vec<&String> = args[1..].iter().filter(|a| !a.starts_with("--")).collect();
    let f32_mode = args.iter().any(|a| a == "--f32");
    if positional.len() < 3 {
        eprintln!("usage: safetensors2tc4 <input.safetensors> <output.tc4> <config.json> [--f32]");
        std::process::exit(2);
    }
    let input = Path::new(positional[0]);
    let output = Path::new(positional[1]);
    let config_path = Path::new(positional[2]);

    let cfg_text = match std::fs::read_to_string(config_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot read config {}: {e}", config_path.display());
            std::process::exit(1);
        }
    };
    let cfg: ModelConfig = match serde_json::from_str(&cfg_text) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("bad config JSON: {e}");
            std::process::exit(1);
        }
    };

    let quant = !f32_mode;
    match techcore_quant::convert_safetensors_to_tc4(
        input.to_str().expect("utf-8 path"),
        output.to_str().expect("utf-8 path"),
        &cfg,
        quant,
    ) {
        Ok(()) => {
            let in_mb = std::fs::metadata(input).map(|m| m.len()).unwrap_or(0) as f64 / 1e6;
            let out_mb = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0) as f64 / 1e6;
            println!(
                "converted {} ({:.2} MB) -> {} ({:.2} MB), mode={}",
                input.display(),
                in_mb,
                output.display(),
                out_mb,
                if quant { "q4_0 (quantized)" } else { "f32" }
            );
            println!(
                "config: vocab={} d_model={} n_layers={} n_heads={} n_kv_heads={} d_ff={} max_seq_len={}",
                cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff,
                cfg.max_seq_len
            );
        }
        Err(e) => {
            eprintln!("conversion failed: {e}");
            std::process::exit(1);
        }
    }
}
