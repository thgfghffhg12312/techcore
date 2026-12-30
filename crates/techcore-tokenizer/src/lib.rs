//! TechCore BPE tokenizer.
//!
//! * vocabulary: 32768 tokens (8 special + 256 byte-fallback `<0xXX>` + chars + merges)
//! * `byte_fallback = true` so any UTF-8 byte sequence round-trips
//! * pre-tokenizer: every digit is isolated (``"123"`` -> 3 tokens) and
//!   every whitespace run is an isolated chunk (indentation is never glued
//!   to keywords)
//! * special tokens are atomic (matched before pre-tokenization)

use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence as DecoderSequence;
use tokenizers::models::bpe::{BpeTrainer, BPE};
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokenizerSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::tokenizer::Trainer;
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

/// Error type compatible with the `tokenizers` crate (Send + Sync).
pub type BoxError = Box<dyn Error + Send + Sync>;

/// Target vocabulary size.
pub const VOCAB_SIZE: usize = 32768;

/// Special tokens, in ID order (ids 0..=7).
pub const SPECIAL_TOKENS: &[&str] = &[
    "<|eos|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|think|>",
    "</|think|>",
    "<|user|>",
    "<|assistant|>",
];

/// Regex that isolates every digit and every run of whitespace.
///
/// With `Isolated` behavior the `PreTokenizer` produces chunks like:
/// `"  let x = 123;"` -> `["  ", "let", " ", "x", " ", "=", " ", "1", "2", "3", ";"]`
pub const SPLIT_PATTERN: &str = r"\s+|[0-9]";

/// Build the deterministic pre-tokenizer shared by training and inference.
pub fn build_pre_tokenizer() -> PreTokenizerSequence {
    let split = Split::new(
        SplitPattern::Regex(SPLIT_PATTERN.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .expect("valid split regex");
    PreTokenizerSequence::new(vec![split.into()])
}

/// Split text exactly like the `SPLIT_PATTERN` pre-tokenizer:
/// each digit is its own chunk, each whitespace run is its own chunk.
pub fn split_chunks(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_is_space = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            chunks.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !cur.is_empty() && !cur_is_space {
                chunks.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
            cur_is_space = true;
        } else {
            if !cur.is_empty() && cur_is_space {
                chunks.push(std::mem::take(&mut cur));
            }
            cur.push(ch);
            cur_is_space = false;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn build_decoder() -> DecoderSequence {
    DecoderSequence::new(vec![
        ByteFallback::new().into(),
        Fuse::new().into(),
    ])
}

fn special_added_tokens() -> Vec<AddedToken> {
    SPECIAL_TOKENS
        .iter()
        .map(|s| AddedToken::from(*s, true))
        .collect()
}

/// Tokens handed to the trainer: the 8 real special tokens plus the 256
/// byte-fallback tokens `<0x00>..<0xFF>` placed directly into the BPE vocab.
/// Only the 8 real ones are registered as special tokens afterwards, so the
/// byte tokens stay decodable even with `skip_special_tokens = true`.
fn trainer_tokens() -> Vec<AddedToken> {
    let mut v: Vec<AddedToken> = special_added_tokens();
    for b in 0..=255u8 {
        v.push(AddedToken::from(format!("<0x{b:02X}>"), false));
    }
    v
}

/// Wrap a trained BPE model into the TechCore tokenizer pipeline.
pub fn build_tokenizer(model: BPE) -> Result<Tokenizer, BoxError> {
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(build_pre_tokenizer()));
    tok.with_decoder(Some(build_decoder()));
    tok.add_special_tokens(&special_added_tokens());
    Ok(tok)
}

/// Train a BPE tokenizer from an iterator of documents.
pub fn train_bpe_from_texts<I>(texts: I, vocab_size: usize) -> Result<Tokenizer, BoxError>
where
    I: IntoIterator<Item = String>,
    I::IntoIter: Send,
{
    let mut trainer: BpeTrainer = BpeTrainer::builder()
        .vocab_size(vocab_size)
        .min_frequency(2)
        .show_progress(false)
        .special_tokens(trainer_tokens())
        .build();

    // The trainer only needs the same chunks the Split pre-tokenizer produces:
    // every digit alone and every whitespace run alone, other text kept intact.
    trainer.feed(texts.into_iter(), |s| Ok(split_chunks(s)))?;

    let mut model = BPE::builder().byte_fallback(true).build()?;
    let _ = trainer.train(&mut model)?;
    build_tokenizer(model)
}

/// Load document texts from a JSONL file whose records contain a `"text"` field.
pub fn load_texts_from_jsonl(path: &Path) -> Result<Vec<String>, BoxError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut texts = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line)
            .map_err(|e| format!("line {}: {e}", i + 1))?;
        if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
            texts.push(t.to_string());
        }
    }
    Ok(texts)
}

/// Ready-to-use tokenizer with the API required by the engine and data scripts.
pub struct TechCoreTokenizer {
    tok: Tokenizer,
}

impl TechCoreTokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, BoxError> {
        let tok = Tokenizer::from_file(path)?;
        Ok(Self { tok })
    }

    pub fn from_json(json: &str) -> Result<Self, BoxError> {
        let tok = Tokenizer::from_bytes(json.as_bytes())?;
        Ok(Self { tok })
    }

    /// Encode text into token IDs (no special tokens added automatically).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tok
            .encode(text, false)
            .expect("tokenizer encode failed")
            .get_ids()
            .to_vec()
    }

    /// Decode token IDs back to text (special tokens are skipped).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.tok
            .decode(ids, true)
            .expect("tokenizer decode failed")
    }

    /// Decode token IDs keeping special tokens visible.
    pub fn decode_raw(&self, ids: &[u32]) -> String {
        self.tok
            .decode(ids, false)
            .expect("tokenizer decode failed")
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tok.token_to_id(token)
    }

    pub fn eos_id(&self) -> u32 {
        self.token_id("<|eos|>").expect("eos token missing")
    }

    pub fn vocab_size(&self) -> usize {
        self.tok.get_vocab_size(true)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), BoxError> {
        self.tok.save(path, false)?;
        Ok(())
    }
}

/// Training entry point used by the CLI binary.
pub fn train_from_jsonl(
    input: &Path,
    output: &Path,
    vocab_size: usize,
) -> Result<(), BoxError> {
    let texts = load_texts_from_jsonl(input)?;
    let bytes: usize = texts.iter().map(|t| t.len()).sum();
    println!(
        "loaded {} documents, {:.1} MB text from {}",
        texts.len(),
        bytes as f64 / 1e6,
        input.display()
    );
    let tok = train_bpe_from_texts(texts, vocab_size)?;
    let tok = TechCoreTokenizer { tok };
    println!("vocab_size = {}", tok.vocab_size());
    for s in SPECIAL_TOKENS {
        println!("special {s} -> {:?}", tok.token_id(s));
    }
    tok.save(output)?;
    println!("saved {}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn tiny_tokenizer() -> TechCoreTokenizer {
        let docs = vec![
            "Привет, мир! Это тест токенизатора для русского языка. Как дела? Всё хорошо.".to_string(),
            "fn main() {\n    let x = 123;\n    println!(\"x = {}\", x);\n}".to_string(),
            "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n".to_string(),
            "    отступы пробелами и табуляцией\n\tсохраняются\n".to_string(),
        ];
        let corpus: Vec<String> = docs.iter().cycle().take(400).cloned().collect();
        let tok = train_bpe_from_texts(corpus, 900).expect("train tiny tokenizer");
        TechCoreTokenizer { tok }
    }

    #[test]
    fn roundtrip_russian() {
        let tok = tiny_tokenizer();
        let text = "Привет, мир! Это проверка кодирования и декодирования русского текста.";
        let ids = tok.encode(text);
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids), text);
    }

    #[test]
    fn roundtrip_code_rust_python_preserves_indentation() {
        let tok = tiny_tokenizer();
        let rust = "fn main() {\n    let x = 123;\n    // комментарий\n    println!(\"{}\", x);\n}";
        let py = "def foo(x):\n\tif x > 10:\n\t\treturn x * 2\n\treturn x\n";
        for text in [rust, py] {
            let ids = tok.encode(text);
            assert_eq!(tok.decode(&ids), text, "roundtrip failed for:\n{text}");
        }
        // indentation must not be glued to the next keyword: indent and "let"
        // must be two separate tokens ("    " + "let", never one "    let")
        let ids = tok.encode("    let");
        let pieces: Vec<String> = ids.iter().map(|&id| tok.decode(&[id])).collect();
        assert_eq!(pieces, vec!["    ".to_string(), "let".to_string()]);
        // and digits inside code are isolated too
        let code = "let x = 42;";
        let pieces: Vec<String> = tok
            .encode(code)
            .iter()
            .map(|&id| tok.decode(&[id]))
            .collect();
        assert!(pieces.iter().any(|p| p == "4"));
        assert!(pieces.iter().any(|p| p == "2"));
        assert!(!pieces.iter().any(|p| p.contains("42")));
    }

    #[test]
    fn digits_are_single_token_each() {
        let tok = tiny_tokenizer();
        let ids = tok.encode("123");
        assert_eq!(ids.len(), 3, "expected 3 tokens for 123, got {:?}", ids);
        assert_eq!(tok.decode(&ids), "123");
        // digits inside code too
        let ids = tok.encode("x = 456");
        let digit_ids: Vec<u32> = tok.encode("456");
        assert_eq!(digit_ids.len(), 3);
        for d in digit_ids {
            assert!(ids.contains(&d), "digit token missing from code encoding");
        }
    }

    #[test]
    fn special_tokens_encode_to_single_id() {
        let tok = tiny_tokenizer();
        let mut seen: HashSet<u32> = HashSet::new();
        for s in SPECIAL_TOKENS {
            let ids = tok.encode(s);
            assert_eq!(ids.len(), 1, "{s} must be exactly one token, got {ids:?}");
            assert!(seen.insert(ids[0]), "duplicate id for {s}");
        }
        // mixed with text and back-to-back
        let mixed = format!("<|user|>привет<|eos|><|assistant|>ok<|eos|>");
        let ids = tok.encode(&mixed);
        let eos = tok.token_id("<|eos|>").unwrap();
        let user = tok.token_id("<|user|>").unwrap();
        let assistant = tok.token_id("<|assistant|>").unwrap();
        assert_eq!(ids[0], user);
        assert_eq!(*ids.last().unwrap(), eos);
        assert!(ids.contains(&assistant));
        assert_eq!(tok.encode("<|fim_prefix|>").len(), 1);
    }

    #[test]
    fn byte_fallback_roundtrips_rare_characters() {
        let tok = tiny_tokenizer();
        // Characters that likely were not in the tiny training corpus.
        let text = "🌍🚀 ∑∫ ≈ \u{10FFFF}";
        let ids = tok.encode(text);
        assert_eq!(tok.decode(&ids), text);
    }
}
