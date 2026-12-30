//! Quantization tools: safetensors -> `.tc4` conversion.
//!
//! Layout rules (see `techcore-common` for the format itself):
//! * matrix tensors keep PyTorch's `[out_features, in_features]` row-major
//!   layout, so a row is exactly one output neuron;
//! * Q4_0 blocks of 32 never cross row boundaries (rows are multiples of 32);
//! * 1-D norm tensors stay F32, embeddings become Q8_0, matrices Q4_0
//!   (or everything F32 when `quant = false`, used by the PyTorch
//!   cross-verification test).

use std::fs::File;
use std::io::{BufWriter, Write};

use safetensors::tensor::SafeTensors;
use safetensors::Dtype;

use techcore_common::{
    ModelConfig, Tc4Dtype, Tc4Header, Tc4TensorEntry, QUANT_BLOCK, Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
};

/// Decide the storage dtype for a tensor by name and shape.
pub fn dtype_for(name: &str, shape: &[usize], quant: bool) -> Tc4Dtype {
    if !quant {
        return Tc4Dtype::F32;
    }
    let is_norm = name.contains("norm") || name.ends_with("ln1.weight") || name.ends_with("ln2.weight");
    if is_norm && shape.len() == 1 {
        return Tc4Dtype::F32;
    }
    // Quantized paths require whole blocks of 32 along the last dim.
    if shape.is_empty() || shape[shape.len() - 1] % QUANT_BLOCK != 0 {
        return Tc4Dtype::F32;
    }
    if name.contains("embed") || name.contains("lm_head") {
        Tc4Dtype::Q8_0
    } else if shape.len() == 2 {
        Tc4Dtype::Q4_0
    } else {
        Tc4Dtype::F32
    }
}

/// Read a f32 tensor from raw little-endian bytes.
fn f32_from_bytes(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Quantize a row-major `[rows, cols]` f32 matrix into Q4_0.
pub fn quantize_matrix_q4_0(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(vals.len(), rows * cols);
    assert_eq!(cols % QUANT_BLOCK, 0, "cols must be a multiple of {QUANT_BLOCK}");
    let blocks_per_row = cols / QUANT_BLOCK;
    let mut out = Vec::with_capacity(rows * blocks_per_row * Q4_0_BLOCK_BYTES);
    let mut scale = 0.0f32;
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let block = &row[b * QUANT_BLOCK..(b + 1) * QUANT_BLOCK];
            let start = out.len();
            out.resize(start + Q4_0_BLOCK_BYTES, 0);
            techcore_common::q4_0_quantize_block(block, &mut out[start + 4..start + 20], &mut scale);
            out[start..start + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }
    out
}

/// Quantize a row-major `[rows, cols]` f32 matrix into Q8_0.
pub fn quantize_matrix_q8_0(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(vals.len(), rows * cols);
    assert_eq!(cols % QUANT_BLOCK, 0);
    let blocks_per_row = cols / QUANT_BLOCK;
    let mut out = Vec::with_capacity(rows * blocks_per_row * Q8_0_BLOCK_BYTES);
    let mut scale = 0.0f32;
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let block = &row[b * QUANT_BLOCK..(b + 1) * QUANT_BLOCK];
            let start = out.len();
            out.resize(start + Q8_0_BLOCK_BYTES, 0);
            techcore_common::q8_0_quantize_block(block, &mut out[start + 4..start + 36], &mut scale);
            out[start..start + 4].copy_from_slice(&scale.to_le_bytes());
        }
    }
    out
}

/// Convert a `.safetensors` file into `.tc4`.
///
/// * `quant = false` -> every tensor stored as raw F32 (reference mode).
/// * `quant = true`  -> Q4_0 matrices, Q8_0 embeddings, F32 norms.
pub fn convert_safetensors_to_tc4(
    input_path: &str,
    output_path: &str,
    config: &ModelConfig,
    quant: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(input_path)?;
    let st = SafeTensors::deserialize(&data)?;

    // Stable order: sort names so both writer and tests are deterministic.
    let mut names: Vec<String> = st.names().into_iter().cloned().collect();
    names.sort_unstable();

    // Pass 1: build the index (payload offsets are relative to data section).
    let mut entries: Vec<Tc4TensorEntry> = Vec::with_capacity(names.len());
    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(names.len());
    let mut offset: u64 = 0;

    for name in names {
        let t = st.tensor(&name)?;
        if t.dtype() != Dtype::F32 {
            return Err(format!("tensor {name} has dtype {:?}, expected F32", t.dtype()).into());
        }
        let shape: Vec<usize> = t.shape().to_vec();
        let vals = f32_from_bytes(t.data());
        let dtype = dtype_for(&name, &shape, quant);

        let payload: Vec<u8> = match dtype {
            Tc4Dtype::F32 => {
                let mut v = Vec::with_capacity(vals.len() * 4);
                for &x in &vals {
                    v.extend_from_slice(&x.to_le_bytes());
                }
                v
            }
            Tc4Dtype::Q4_0 => {
                let rows = shape[0];
                let cols = shape[1];
                quantize_matrix_q4_0(&vals, rows, cols)
            }
            Tc4Dtype::Q8_0 => {
                let rows = shape[0];
                let cols = shape[1];
                quantize_matrix_q8_0(&vals, rows, cols)
            }
        };

        entries.push(Tc4TensorEntry {
            name: name.to_string(),
            dtype,
            shape,
            offset,
            nbytes: payload.len() as u64,
        });
        offset += payload.len() as u64;
        payloads.push(payload);
    }

    // Pass 2: header + data. The engine computes absolute positions as
    // data_start + entry.offset.
    let header = Tc4Header {
        config: config.clone(),
        tensors: entries,
        data_start: 0,
    };
    let mut header_bytes = header.to_bytes();
    // Align data section start to 8 bytes.
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.extend(std::iter::repeat(0u8).take(pad));

    let file = File::create(output_path)?;
    let mut w = BufWriter::new(file);
    w.write_all(&header_bytes)?;
    for p in &payloads {
        w.write_all(p)?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use techcore_common::{q4_0_dequantize_block, QUANT_BLOCK as B};

    #[test]
    fn quantize_matrix_q4_0_layout_and_sign() {
        // 2x64 matrix: check row layout ([out, in]) and sign roundtrip.
        let mut vals = Vec::new();
        for r in 0..2 {
            for c in 0..64 {
                vals.push((c as f32 - 32.0) * 0.1 + r as f32);
            }
        }
        let q = quantize_matrix_q4_0(&vals, 2, 64);
        // 2 rows * 2 blocks * 20 bytes
        assert_eq!(q.len(), 2 * 2 * Q4_0_BLOCK_BYTES);

        // Dequantize row 0, block 1 and compare elementwise.
        let row_bytes = 2 * Q4_0_BLOCK_BYTES;
        for r in 0..2 {
            for b in 0..2 {
                let off = r * row_bytes + b * Q4_0_BLOCK_BYTES;
                let scale = f32::from_le_bytes(q[off..off + 4].try_into().unwrap());
                let mut out = [0.0f32; B];
                q4_0_dequantize_block(scale, &q[off + 4..off + 20], &mut out);
                for i in 0..B {
                    let orig = vals[r * 64 + b * B + i];
                    let err = (orig - out[i]).abs();
                    let step = scale; // one quantization step = scale
                    assert!(err <= step * 1.001, "r{r} b{b} i{i}: {orig} vs {} err {err} step {step}", out[i]);
                    // sign must not flip for values clearly above one step
                    if orig.abs() > step * 1.5 {
                        assert_eq!(orig.signum(), out[i].signum(), "sign flip r{r} b{b} i{i}");
                    }
                }
            }
        }
    }

    #[test]
    fn dtype_rules() {
        assert_eq!(dtype_for("layers.0.ln1.weight", &[128], true), Tc4Dtype::F32);
        assert_eq!(dtype_for("embed_tokens.weight", &[512, 128], true), Tc4Dtype::Q8_0);
        assert_eq!(dtype_for("layers.0.wq.weight", &[128, 128], true), Tc4Dtype::Q4_0);
        assert_eq!(dtype_for("layers.0.wq.weight", &[128, 128], false), Tc4Dtype::F32);
    }
}
