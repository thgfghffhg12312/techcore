//! Tests against the real `data/tokenizer.json` trained in step 2.

use std::path::PathBuf;

use techcore_tokenizer::{TechCoreTokenizer, SPECIAL_TOKENS, VOCAB_SIZE};

fn real_tokenizer() -> TechCoreTokenizer {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("tokenizer.json");
    assert!(
        path.exists(),
        "data/tokenizer.json is missing; run: cargo run --release -p techcore-tokenizer --bin train_tokenizer -- data/processed/pretrain.jsonl data/tokenizer.json 32768"
    );
    TechCoreTokenizer::from_file(&path).expect("load real tokenizer")
}

#[test]
fn real_tokenizer_has_exact_vocab_and_specials() {
    let tok = real_tokenizer();
    assert_eq!(tok.vocab_size(), VOCAB_SIZE, "expected exactly 32768 tokens");
    for (i, s) in SPECIAL_TOKENS.iter().enumerate() {
        let id = tok.token_id(s).unwrap_or_else(|| panic!("missing special {s}"));
        assert_eq!(id as usize, i, "special {s} should have id {i}");
        assert_eq!(tok.encode(s), vec![id], "{s} must encode to exactly 1 ID");
    }
}

#[test]
fn real_tokenizer_digits_are_three_tokens() {
    let tok = real_tokenizer();
    let ids = tok.encode("123");
    assert_eq!(ids.len(), 3, "123 must give 3 tokens, got {:?}", ids);
    let pieces: Vec<String> = ids.iter().map(|&id| tok.decode(&[id])).collect();
    assert_eq!(pieces, vec!["1", "2", "3"]);
    assert_eq!(tok.encode("42"), {
        let a = tok.encode("4");
        let b = tok.encode("2");
        vec![a[0], b[0]]
    });
    assert_eq!(tok.decode(&ids), "123");
}

#[test]
fn real_tokenizer_indentation_is_not_glued() {
    let tok = real_tokenizer();
    let ids = tok.encode("    let");
    let pieces: Vec<String> = ids.iter().map(|&id| tok.decode(&[id])).collect();
    // whitespace chunks never mix with non-whitespace chunks
    let mut seen_non_ws = false;
    for p in &pieces {
        let is_ws = p.chars().all(|c| c.is_whitespace());
        if !is_ws {
            seen_non_ws = true;
        } else if seen_non_ws {
            panic!("whitespace token after code token: {pieces:?}");
        }
        assert!(
            is_ws || !p.chars().any(|c| c.is_whitespace()),
            "token mixes whitespace and code: {p:?} in {pieces:?}"
        );
    }
    assert_eq!(pieces.concat(), "    let");
    assert!(pieces.len() >= 2, "indent and keyword must be separate: {pieces:?}");
}

#[test]
fn real_tokenizer_roundtrip_russian_and_code() {
    let tok = real_tokenizer();
    let ru = "Привет, мир! Это проверка кодирования и декодирования русского текста. \
              Числа 123 и 4567 должны сохраняться, а отступы — нетронутыми.";
    let rust = "fn main() {\n    let x = 123;\n    // комментарий\n    println!(\"x = {}\", x);\n}";
    let python = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n";
    for text in [ru, rust, python] {
        let ids = tok.encode(text);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), text, "roundtrip failed for {text:?}");
    }
}
