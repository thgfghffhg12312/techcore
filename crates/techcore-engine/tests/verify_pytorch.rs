//! Cross-verification against the PyTorch reference (verify_math.py).
//!
//! Pipeline:
//!   1. runs `python verify_math.py` if fixtures are missing,
//!   2. converts `test.safetensors` -> `.tc4` in F32 mode, runs
//!      `[1, 42, 7]` through the engine, requires cosine > 0.9999
//!      (proves RoPE, GQA, SwiGLU, RMSNorm match PyTorch 1:1),
//!   3. converts to Q4_0/Q8_0 mode and requires cosine > 0.95
//!      (proves the quantization round-trip is sane).

use std::path::PathBuf;
use std::process::Command;

use techcore_common::ModelConfig;
use techcore_engine::TechCoreModel;
use techcore_quant::convert_safetensors_to_tc4;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "logit length mismatch");
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn ensure_fixtures(root: &std::path::Path) {
    let st = root.join("test.safetensors");
    let lg = root.join("expected_logits.json");
    if st.exists() && lg.exists() {
        return;
    }
    println!("fixtures missing, running python verify_math.py ...");
    let status = Command::new("python")
        .arg("verify_math.py")
        .current_dir(root)
        .status()
        .expect("failed to spawn python; run `python verify_math.py` manually");
    assert!(status.success(), "verify_math.py failed");
}

fn load_expected(root: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read_to_string(root.join("expected_logits.json"))
        .expect("expected_logits.json");
    // flat JSON array of numbers
    raw.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|s| s.trim().parse::<f32>().expect("bad float in json"))
        .collect()
}

#[test]
fn f32_mode_matches_pytorch() {
    let root = workspace_root();
    ensure_fixtures(&root);
    let expected = load_expected(&root);
    assert_eq!(expected.len(), ModelConfig::mini().vocab_size);

    let tc4 = std::env::temp_dir().join("techcore_mini_f32.tc4");
    convert_safetensors_to_tc4(
        root.join("test.safetensors").to_str().unwrap(),
        tc4.to_str().unwrap(),
        &ModelConfig::mini(),
        false, // F32 mode
    )
    .expect("convert to .tc4 (f32)");

    let mut model = TechCoreModel::load(tc4.to_str().unwrap()).expect("load .tc4");
    let logits = model.forward(&[1, 42, 7], 0).to_vec();
    let cos = cosine(&logits, &expected);
    println!("[F32] cosine vs PyTorch = {cos:.6}");
    println!("[F32] rust  [0..5] = {:?}", &logits[..5]);
    println!("[F32] torch [0..5] = {:?}", &expected[..5]);
    assert!(
        cos > 0.9999,
        "F32 mode cosine {cos:.6} <= 0.9999: forward math diverges from PyTorch"
    );
}

#[test]
fn q4_mode_matches_pytorch() {
    let root = workspace_root();
    ensure_fixtures(&root);
    let expected = load_expected(&root);

    let tc4 = std::env::temp_dir().join("techcore_mini_q4.tc4");
    convert_safetensors_to_tc4(
        root.join("test.safetensors").to_str().unwrap(),
        tc4.to_str().unwrap(),
        &ModelConfig::mini(),
        true, // Q4_0/Q8_0 mode
    )
    .expect("convert to .tc4 (q4)");

    let mut model = TechCoreModel::load(tc4.to_str().unwrap()).expect("load .tc4");
    let logits = model.forward(&[1, 42, 7], 0).to_vec();
    let cos = cosine(&logits, &expected);
    println!("[Q4_0] cosine vs PyTorch = {cos:.6}");
    println!("[Q4_0] rust  [0..5] = {:?}", &logits[..5]);
    println!("[Q4_0] torch [0..5] = {:?}", &expected[..5]);
    assert!(
        cos > 0.95,
        "Q4_0 mode cosine {cos:.6} <= 0.95: quantization path is broken"
    );
}

/// KV-cache continuity: processing [1,42] then [7] must give the same
/// logits as processing [1,42,7] in one call.
#[test]
fn kv_cache_matches_single_pass() {
    let root = workspace_root();
    ensure_fixtures(&root);

    let tc4 = std::env::temp_dir().join("techcore_mini_f32.tc4");
    convert_safetensors_to_tc4(
        root.join("test.safetensors").to_str().unwrap(),
        tc4.to_str().unwrap(),
        &ModelConfig::mini(),
        false,
    )
    .unwrap();

    let mut model = TechCoreModel::load(tc4.to_str().unwrap()).unwrap();
    let full = model.forward(&[1, 42, 7], 0).to_vec();

    let mut model2 = TechCoreModel::load(tc4.to_str().unwrap()).unwrap();
    model2.forward(&[1, 42], 0);
    let split = model2.forward(&[7], 2).to_vec();

    let cos = cosine(&full, &split);
    println!("[KV] split vs single-pass cosine = {cos:.6}");
    assert!(cos > 0.9999, "KV cache continuity broken: cosine {cos:.6}");
}
