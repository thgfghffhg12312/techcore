//! Real benchmark for the full 600M configuration.
//!
//! 1. generates a `.tc4` file with random weights for the full config
//!    (d_model=1536, n_layers=22, n_heads=24, n_kv_heads=4, d_ff=4096,
//!    vocab=32768) — written row-by-row, no big allocations;
//! 2. loads it via memmap;
//! 3. prefills 64 tokens, then decodes 50 tokens one at a time (greedy);
//! 4. prints prefill time, decode tokens/sec and the real peak RSS
//!    of this process.

use std::io::{BufWriter, Write};
use std::time::Instant;

use techcore_common::{ModelConfig, Tc4Dtype, Tc4Header, Tc4TensorEntry};

/// xorshift64* — deterministic, fast, no dependencies.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    /// uniform in [-1, 1)
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn tensor_specs(cfg: &ModelConfig) -> Vec<(String, Tc4Dtype, Vec<usize>)> {
    let mut v = Vec::new();
    v.push((
        "embed_tokens.weight".to_string(),
        Tc4Dtype::Q8_0,
        vec![cfg.vocab_size, cfg.d_model],
    ));
    for i in 0..cfg.n_layers {
        v.push((format!("layers.{i}.ln1.weight"), Tc4Dtype::F32, vec![cfg.d_model]));
        v.push((format!("layers.{i}.wq.weight"), Tc4Dtype::Q4_0, vec![cfg.d_model, cfg.d_model]));
        v.push((format!("layers.{i}.wk.weight"), Tc4Dtype::Q4_0, vec![cfg.kv_dim(), cfg.d_model]));
        v.push((format!("layers.{i}.wv.weight"), Tc4Dtype::Q4_0, vec![cfg.kv_dim(), cfg.d_model]));
        v.push((format!("layers.{i}.wo.weight"), Tc4Dtype::Q4_0, vec![cfg.d_model, cfg.d_model]));
        v.push((format!("layers.{i}.ln2.weight"), Tc4Dtype::F32, vec![cfg.d_model]));
        v.push((format!("layers.{i}.w1.weight"), Tc4Dtype::Q4_0, vec![cfg.d_ff, cfg.d_model]));
        v.push((format!("layers.{i}.w3.weight"), Tc4Dtype::Q4_0, vec![cfg.d_ff, cfg.d_model]));
        v.push((format!("layers.{i}.w2.weight"), Tc4Dtype::Q4_0, vec![cfg.d_model, cfg.d_ff]));
    }
    v.push(("ln_final.weight".to_string(), Tc4Dtype::F32, vec![cfg.d_model]));
    v
}

/// Stream random weights into a `.tc4` file. Returns bytes written.
fn generate_tc4(path: &str, cfg: &ModelConfig) -> std::io::Result<u64> {
    let specs = tensor_specs(cfg);

    let mut entries = Vec::with_capacity(specs.len());
    let mut offset: u64 = 0;
    for (name, dt, shape) in &specs {
        let nbytes = dt.byte_size(shape) as u64;
        entries.push(Tc4TensorEntry {
            name: name.clone(),
            dtype: *dt,
            shape: shape.clone(),
            offset,
            nbytes,
        });
        offset += nbytes;
    }

    let header = Tc4Header {
        config: cfg.clone(),
        tensors: entries,
        data_start: 0,
    };
    let mut header_bytes = header.to_bytes();
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + pad, 0);

    let mut w = BufWriter::new(std::fs::File::create(path)?);
    w.write_all(&header_bytes)?;

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut row: Vec<u8> = Vec::new();

    for (name, dt, shape) in &specs {
        match dt {
            Tc4Dtype::F32 => {
                // 1-D norms: values around 1.0
                for _ in 0..shape[0] {
                    let v = 1.0 + 0.1 * rng.f32();
                    row.clear();
                    row.extend_from_slice(&v.to_le_bytes());
                    w.write_all(&row)?;
                }
            }
            Tc4Dtype::Q4_0 => {
                let (rows, cols) = (shape[0], shape[1]);
                let blocks = cols / techcore_common::QUANT_BLOCK;
                for _ in 0..rows {
                    row.clear();
                    for _ in 0..blocks {
                        let scale = 0.001 + 0.009 * rng.f32().abs();
                        row.extend_from_slice(&scale.to_le_bytes());
                        for _ in 0..techcore_common::Q4_0_PACKED_BYTES {
                            row.push(rng.next() as u8);
                        }
                    }
                    w.write_all(&row)?;
                }
            }
            Tc4Dtype::Q8_0 => {
                let (rows, cols) = (shape[0], shape[1]);
                let blocks = cols / techcore_common::QUANT_BLOCK;
                for _ in 0..rows {
                    row.clear();
                    for _ in 0..blocks {
                        let scale = 0.001 + 0.004 * rng.f32().abs();
                        row.extend_from_slice(&scale.to_le_bytes());
                        for _ in 0..techcore_common::QUANT_BLOCK {
                            row.push(rng.next() as u8);
                        }
                    }
                    w.write_all(&row)?;
                }
            }
        }
        eprint!("\rgenerating {name} ...");
    }
    w.flush()?;
    eprintln!();
    Ok(offset)
}

/// Peak working set of this process, in bytes (Windows).
fn peak_rss_bytes() -> u64 {
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!("(Get-Process -Id {pid}).PeakWorkingSet64"),
        ])
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().parse().unwrap_or(0),
        Err(_) => 0,
    }
}

fn main() {
    let cfg = ModelConfig::default_600m();
    println!("=== TechCore 600M benchmark ===");
    println!(
        "config: d_model={}, n_layers={}, n_heads={}, n_kv_heads={}, d_ff={}, vocab={}",
        cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.d_ff, cfg.vocab_size
    );
    println!(
        "cpu: avx2={}, fma={}, rayon threads={}",
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
        rayon::current_num_threads()
    );

    // ---- weights -------------------------------------------------------
    let data_bytes: u64 = tensor_specs(&cfg)
        .iter()
        .map(|(_, dt, shape)| dt.byte_size(shape) as u64)
        .sum();
    let path = std::env::temp_dir().join(format!("techcore_bench_600m_{data_bytes}.tc4"));
    let path = path.to_str().unwrap().to_string();

    if std::fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false) {
        println!("reusing existing weights: {path}");
    } else {
        println!("generating random weights (~{:.1} MB) ...", data_bytes as f64 / 1e6);
        let t = Instant::now();
        generate_tc4(&path, &cfg).expect("generate weights");
        println!("generated in {:.1}s", t.elapsed().as_secs_f64());
    }
    let file_mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
    println!("weights file: {file_mb:.1} MB");

    // ---- load ----------------------------------------------------------
    let t = Instant::now();
    let mut model = techcore_engine::TechCoreModel::load(&path).expect("load model");
    println!("loaded in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);

    // ---- prefill 64 tokens --------------------------------------------
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    let tokens: Vec<u32> = (0..64)
        .map(|_| (rng.next() % cfg.vocab_size as u64) as u32)
        .collect();

    let t = Instant::now();
    model.forward(&tokens, 0);
    let prefill_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!("prefill 64 tokens: {prefill_ms:.1} ms ({:.1} tok/s)", 64.0 / (prefill_ms / 1000.0));

    // ---- decode 50 tokens, one at a time ------------------------------
    let mut tok = model.argmax();
    let t = Instant::now();
    for i in 0..50u32 {
        model.forward(&[tok], 64 + i as usize);
        tok = model.argmax();
    }
    let decode_s = t.elapsed().as_secs_f64();
    println!(
        "decode 50 tokens: {decode_s:.2} s ({:.1} tok/s, {:.1} ms/token)",
        50.0 / decode_s,
        decode_s * 1000.0 / 50.0
    );

    // ---- memory --------------------------------------------------------
    let rss = peak_rss_bytes();
    println!("peak RSS: {:.1} MB", rss as f64 / 1e6);
    println!("KV cache allocated: {:.1} MB",
        (cfg.n_layers * cfg.max_seq_len * cfg.kv_dim() * 2 * 4) as f64 / 1e6);
}
