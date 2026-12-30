//! Train the TechCore tokenizer from a JSONL corpus with a `"text"` field.
//!
//! Usage:
//!   train_tokenizer <input.jsonl> <output.json> [vocab_size]

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: train_tokenizer <input.jsonl> <output.json> [vocab_size]");
        std::process::exit(2);
    }
    let input = Path::new(&args[1]);
    let output = Path::new(&args[2]);
    let vocab: usize = args
        .get(3)
        .map(|s| s.parse().expect("vocab_size must be an integer"))
        .unwrap_or(techcore_tokenizer::VOCAB_SIZE);

    let t = std::time::Instant::now();
    if let Err(e) = techcore_tokenizer::train_from_jsonl(input, output, vocab) {
        eprintln!("training failed: {e}");
        std::process::exit(1);
    }
    println!("done in {:.1}s", t.elapsed().as_secs_f64());
}
