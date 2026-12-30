//! Greedy text generation with a `.tc4` model.
//!
//! Usage:
//!   generate --model model.tc4 --tokenizer tokenizer.json \
//!            --prompt "fn main() {" --max-tokens 10 [--chat]
//!
//! Positional form is also accepted:
//!   generate model.tc4 tokenizer.json "prompt" 10

use std::time::Instant;

use techcore_engine::TechCoreModel;
use techcore_tokenizer::TechCoreTokenizer;

fn usage() -> ! {
    eprintln!(
        "usage: generate --model <model.tc4> --tokenizer <tokenizer.json> \
--prompt <text> --max-tokens <n> [--chat]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<String> = None;
    let mut tokenizer_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 16;
    let mut chat = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" => {
                i += 1;
                model_path = args.get(i).cloned();
            }
            "--tokenizer" | "-t" => {
                i += 1;
                tokenizer_path = args.get(i).cloned();
            }
            "--prompt" | "-p" => {
                i += 1;
                prompt = args.get(i).cloned();
            }
            "--max-tokens" | "-n" => {
                i += 1;
                max_tokens = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!("--max-tokens must be a positive integer");
                        std::process::exit(2);
                    });
            }
            "--chat" => chat = true,
            "--help" | "-h" => usage(),
            other if other.starts_with("--") => {
                eprintln!("unknown flag: {other}");
                usage();
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    if positional.len() >= 3 {
        if model_path.is_none() {
            model_path = Some(std::mem::take(&mut positional[0]));
        }
        if tokenizer_path.is_none() {
            tokenizer_path = Some(std::mem::take(&mut positional[0]));
        }
        if prompt.is_none() {
            prompt = Some(std::mem::take(&mut positional[0]));
        }
        if let Some(n) = positional.first().and_then(|s| s.parse().ok()) {
            max_tokens = n;
        }
    }

    let model_path = model_path.unwrap_or_else(|| usage());
    let tokenizer_path = tokenizer_path.unwrap_or_else(|| usage());
    let prompt = prompt.unwrap_or_else(|| usage());
    assert!(max_tokens > 0, "max_tokens must be > 0");

    let tok = TechCoreTokenizer::from_file(&tokenizer_path).expect("load tokenizer");
    let mut model = TechCoreModel::load(&model_path).expect("load model");
    let cfg = model.config().clone();

    let text = if chat {
        format!("<|user|>{prompt}<|eos|><|assistant|>")
    } else {
        prompt.clone()
    };
    let mut ids = tok.encode(&text);
    if ids.is_empty() {
        ids.push(tok.eos_id());
    }
    assert!(
        ids.len() < cfg.max_seq_len,
        "prompt is too long: {} tokens, max_seq_len = {}",
        ids.len(),
        cfg.max_seq_len
    );
    let max_new = max_tokens.min(cfg.max_seq_len - ids.len());

    println!(
        "model: {} | vocab={} d_model={} layers={} heads={} kv_heads={} max_seq_len={}",
        model_path,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.max_seq_len
    );
    println!("prompt: {prompt:?} -> {} tokens", ids.len());

    let t0 = Instant::now();
    let logits = model.forward(&ids, 0);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite logits after prefill"
    );
    let mut next = argmax(logits);
    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    generated.push(next);
    let mut pos = ids.len();

    while generated.len() < max_new {
        if next == tok.eos_id() {
            break;
        }
        let logits = model.forward(&[next], pos);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite logits at decode step {}",
            generated.len()
        );
        pos += 1;
        next = argmax(logits);
        generated.push(next);
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let all_ids: Vec<u32> = ids.iter().chain(generated.iter()).copied().collect();
    let decoded = tok.decode(&generated);
    let full = tok.decode(&all_ids);

    println!(
        "generated {} tokens in {:.1} ms ({:.1} tok/s, {:.2} ms/token)",
        generated.len(),
        elapsed * 1000.0,
        generated.len() as f64 / elapsed,
        elapsed * 1000.0 / generated.len().max(1) as f64
    );
    println!("generated ids: {:?}", generated);
    println!("logits finite: true");
    println!("generated text: {decoded:?}");
    println!("full text: {full:?}");
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}
