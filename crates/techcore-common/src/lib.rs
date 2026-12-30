//! Common types and configurations for the TechCore LLM.
//!
//! This crate owns the single source of truth for the `.tc4` binary weight
//! format so that `techcore-quant` (writer) and `techcore-engine` (reader)
//! can never disagree on layout or on the Q4_0 sign scheme.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Model configuration
// ---------------------------------------------------------------------------

/// Model configuration parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model dimension.
    pub d_model: usize,
    /// Number of transformer layers.
    pub n_layers: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Number of key/value heads (for GQA).
    pub n_kv_heads: usize,
    /// Feed-forward dimension.
    pub d_ff: usize,
    /// Maximum sequence length (KV cache capacity).
    pub max_seq_len: usize,
    /// RoPE theta parameter.
    pub rope_theta: f32,
    /// Whether to tie word embeddings with the LM head.
    pub tie_word_embeddings: bool,
    /// RMSNorm epsilon.
    #[serde(default = "default_eps")]
    pub eps: f32,
}

fn default_eps() -> f32 {
    1e-5
}

impl ModelConfig {
    /// Head dimension (`d_model / n_heads`).
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// Per-layer KV dimension (`n_kv_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    /// How many query heads share one KV head.
    pub fn n_kv_groups(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Create the default 600M model configuration.
    pub fn default_600m() -> Self {
        Self {
            vocab_size: 32768,
            d_model: 1536,
            n_layers: 22,
            n_heads: 24,
            n_kv_heads: 4,
            d_ff: 4096,
            max_seq_len: 4096,
            rope_theta: 100_000.0,
            tie_word_embeddings: true,
            eps: 1e-5,
        }
    }

    /// Mini configuration used for PyTorch cross-verification.
    pub fn mini() -> Self {
        Self {
            vocab_size: 512,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            d_ff: 256,
            max_seq_len: 1024,
            rope_theta: 100_000.0,
            tie_word_embeddings: true,
            eps: 1e-5,
        }
    }
}

// ---------------------------------------------------------------------------
// .tc4 format
// ---------------------------------------------------------------------------

/// File magic: "TC4" + format version byte 1.
pub const TC4_MAGIC: [u8; 4] = *b"TC4\x01";

/// Number of elements per quantization block (both Q4_0 and Q8_0).
pub const QUANT_BLOCK: usize = 32;

/// Bytes of packed values per Q4_0 block (32 values, 4 bits each).
pub const Q4_0_PACKED_BYTES: usize = QUANT_BLOCK / 2; // 16

/// Total bytes per Q4_0 block (f32 scale + packed values).
pub const Q4_0_BLOCK_BYTES: usize = 4 + Q4_0_PACKED_BYTES; // 20

/// Total bytes per Q8_0 block (f32 scale + 32 x i8).
pub const Q8_0_BLOCK_BYTES: usize = 4 + QUANT_BLOCK; // 36

/// Element storage kind inside a `.tc4` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Tc4Dtype {
    /// Raw little-endian f32 (norms, and everything in F32 verification mode).
    F32 = 0,
    /// Block-quantized 4-bit: blocks of 32 = [f32 scale][16 packed bytes].
    Q4_0 = 1,
    /// Block-quantized 8-bit: blocks of 32 = [f32 scale][32 x i8].
    Q8_0 = 2,
}

impl Tc4Dtype {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::Q4_0),
            2 => Some(Self::Q8_0),
            _ => None,
        }
    }

    /// Byte size of a tensor with the given shape under this dtype.
    pub fn byte_size(&self, shape: &[usize]) -> usize {
        let elems: usize = shape.iter().product();
        match self {
            Self::F32 => elems * 4,
            Self::Q4_0 => {
                assert_eq!(elems % QUANT_BLOCK, 0, "Q4_0 requires a multiple of {QUANT_BLOCK} elements");
                (elems / QUANT_BLOCK) * Q4_0_BLOCK_BYTES
            }
            Self::Q8_0 => {
                assert_eq!(elems % QUANT_BLOCK, 0, "Q8_0 requires a multiple of {QUANT_BLOCK} elements");
                (elems / QUANT_BLOCK) * Q8_0_BLOCK_BYTES
            }
        }
    }
}

/// Entry of the `.tc4` tensor index.
#[derive(Debug, Clone)]
pub struct Tc4TensorEntry {
    pub name: String,
    pub dtype: Tc4Dtype,
    pub shape: Vec<usize>,
    /// Offset of the tensor payload relative to the start of the data section.
    pub offset: u64,
    pub nbytes: u64,
}

/// Parsed `.tc4` header.
#[derive(Debug, Clone)]
pub struct Tc4Header {
    pub config: ModelConfig,
    pub tensors: Vec<Tc4TensorEntry>,
    /// Absolute offset (from file start) of the data section.
    pub data_start: usize,
}

impl Tc4Header {
    /// Serialize the header to bytes.
    ///
    /// Layout:
    /// ```text
    /// magic[4] = "TC4\x01"
    /// u32 config_json_len
    /// config_json (utf-8)
    /// u64 tensor_count
    /// per tensor:
    ///     u16 name_len, name (utf-8)
    ///     u8 dtype
    ///     u8 ndim, u64 shape[ndim]
    ///     u64 offset (relative to data section)
    ///     u64 nbytes
    /// ```
    pub fn to_bytes(&self) -> Vec<u8> {
        let config_json = serde_json::to_vec(&self.config).expect("config serializes");
        let mut out = Vec::new();
        out.extend_from_slice(&TC4_MAGIC);
        out.extend_from_slice(&(config_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&config_json);
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        for t in &self.tensors {
            let name = t.name.as_bytes();
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name);
            out.push(t.dtype as u8);
            out.push(t.shape.len() as u8);
            for &d in &t.shape {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&t.offset.to_le_bytes());
            out.extend_from_slice(&t.nbytes.to_le_bytes());
        }
        out
    }

    /// Parse a header from the beginning of `buf` (the whole mmapped file).
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        let mut r = Reader { buf, pos: 0 };
        let magic = r.take(4)?;
        if magic != TC4_MAGIC {
            return Err(format!("bad magic: {magic:?}"));
        }
        let cfg_len = r.u32()? as usize;
        let cfg_json = r.take(cfg_len)?;
        let config: ModelConfig =
            serde_json::from_slice(cfg_json).map_err(|e| format!("config json: {e}"))?;
        let n = r.u64()? as usize;
        let mut tensors = Vec::with_capacity(n);
        for _ in 0..n {
            let name_len = r.u16()? as usize;
            let name = std::str::from_utf8(r.take(name_len)?)
                .map_err(|e| format!("tensor name: {e}"))?
                .to_string();
            let dtype_raw = r.take(1)?[0];
            let dtype = Tc4Dtype::from_u8(dtype_raw)
                .ok_or_else(|| format!("unknown dtype {dtype_raw} for tensor {name}"))?;
            let ndim = r.take(1)?[0] as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(r.u64()? as usize);
            }
            let offset = r.u64()?;
            let nbytes = r.u64()?;
            tensors.push(Tc4TensorEntry {
                name,
                dtype,
                shape,
                offset,
                nbytes,
            });
        }
        let data_start = align8(r.pos);
        Ok(Self {
            config,
            tensors,
            data_start,
        })
    }
}

fn align8(v: usize) -> usize {
    (v + 7) & !7
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "header overflow".to_string())?;
        if end > self.buf.len() {
            return Err("header truncated".to_string());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
}

// ---------------------------------------------------------------------------
// Q4_0 / Q8_0 block codecs (single source of truth for both crates)
// ---------------------------------------------------------------------------

/// Quantize 32 f32 values into one Q4_0 block.
///
/// Sign scheme: stored nibble = `(q + 8)` with `q` in `-8..=7`
/// (i.e. nibble `0..=15`), so dequant is `nibble - 8`.
/// Scale = `max_abs / 8.0`.
pub fn q4_0_quantize_block(block: &[f32], packed: &mut [u8], scale_out: &mut f32) {
    debug_assert_eq!(block.len(), QUANT_BLOCK);
    debug_assert_eq!(packed.len(), Q4_0_PACKED_BYTES);
    let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale = if max_abs > 0.0 { max_abs / 8.0 } else { 1.0 };
    *scale_out = scale;
    let inv = 1.0 / scale;
    for i in 0..QUANT_BLOCK {
        let q = (block[i] * inv).round() as i32;
        let q = q.clamp(-8, 7);
        let nibble = (q + 8) as u8; // 0..=15
        if i % 2 == 0 {
            packed[i / 2] = nibble << 4;
        } else {
            packed[i / 2] |= nibble;
        }
    }
}

/// Dequantize one Q4_0 block back to 32 f32 values.
pub fn q4_0_dequantize_block(scale: f32, packed: &[u8], out: &mut [f32]) {
    debug_assert_eq!(packed.len(), Q4_0_PACKED_BYTES);
    debug_assert_eq!(out.len(), QUANT_BLOCK);
    for i in 0..QUANT_BLOCK {
        let byte = packed[i / 2];
        let nibble = if i % 2 == 0 { byte >> 4 } else { byte & 0x0F };
        let q = nibble as i32 - 8; // inverse of `q + 8`
        out[i] = q as f32 * scale;
    }
}

/// Quantize 32 f32 values into one Q8_0 block (i8 two's complement).
pub fn q8_0_quantize_block(block: &[f32], out_bytes: &mut [u8], scale_out: &mut f32) {
    debug_assert_eq!(block.len(), QUANT_BLOCK);
    debug_assert_eq!(out_bytes.len(), QUANT_BLOCK);
    let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    *scale_out = scale;
    let inv = 1.0 / scale;
    for (i, &v) in block.iter().enumerate() {
        let q = ((v * inv).round() as i32).clamp(-127, 127);
        out_bytes[i] = q as u8; // two's complement
    }
}

/// Dequantize one Q8_0 block back to 32 f32 values.
pub fn q8_0_dequantize_block(scale: f32, bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(bytes.len(), QUANT_BLOCK);
    debug_assert_eq!(out.len(), QUANT_BLOCK);
    for (i, &b) in bytes.iter().enumerate() {
        out[i] = b as i8 as f32 * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_roundtrip_preserves_sign_and_magnitude() {
        // Includes negative values: the classic +8/-8 mismatch would flip
        // -1 into +7 here, so this test pins the scheme down.
        let block: Vec<f32> = (0..32)
            .map(|i| (i as f32 - 16.0) * 0.1) // -1.6 .. +1.5
            .collect();
        let mut packed = vec![0u8; Q4_0_PACKED_BYTES];
        let mut scale = 0.0f32;
        q4_0_quantize_block(&block, &mut packed, &mut scale);
        assert!(scale > 0.0);

        let mut out = vec![0.0f32; QUANT_BLOCK];
        q4_0_dequantize_block(scale, &packed, &mut out);

        for (i, (&orig, &deq)) in block.iter().zip(out.iter()).enumerate() {
            // Same sign (or both ~0), and within one quantization step.
            if orig.abs() > scale {
                assert!(
                    orig.signum() == deq.signum(),
                    "sign flipped at {i}: {orig} -> {deq}"
                );
            }
            assert!(
                (orig - deq).abs() <= scale,
                "error too large at {i}: {orig} -> {deq} (scale {scale})"
            );
        }
        // Explicit spot check: -1 must stay negative.
        let neg = block.iter().position(|&v| v < -1.0).unwrap();
        assert!(out[neg] < 0.0, "-1.0 became {}", out[neg]);
    }

    #[test]
    fn q4_0_known_values() {
        // Two identical halves of -8 and +7 (the extremes) must survive.
        let mut block = vec![-8.0f32; 32];
        block[16..].fill(7.0);
        let mut packed = vec![0u8; Q4_0_PACKED_BYTES];
        let mut scale = 0.0f32;
        q4_0_quantize_block(&block, &mut packed, &mut scale);
        assert!((scale - 1.0).abs() < 1e-6); // max_abs 8 / 8

        let mut out = vec![0.0f32; QUANT_BLOCK];
        q4_0_dequantize_block(scale, &packed, &mut out);
        assert!((out[0] - (-8.0)).abs() < 1e-6, "got {}", out[0]);
        assert!((out[31] - 7.0).abs() < 1e-6, "got {}", out[31]);
    }

    #[test]
    fn q8_0_roundtrip() {
        let block: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let mut bytes = vec![0u8; QUANT_BLOCK];
        let mut scale = 0.0f32;
        q8_0_quantize_block(&block, &mut bytes, &mut scale);
        let mut out = vec![0.0f32; QUANT_BLOCK];
        q8_0_dequantize_block(scale, &bytes, &mut out);
        for (&a, &b) in block.iter().zip(out.iter()) {
            assert!((a - b).abs() <= scale * 1.01, "{a} vs {b}");
        }
    }

    #[test]
    fn header_roundtrip() {
        let mut h = Tc4Header {
            config: ModelConfig::mini(),
            tensors: vec![
                Tc4TensorEntry {
                    name: "embed_tokens.weight".into(),
                    dtype: Tc4Dtype::Q8_0,
                    shape: vec![512, 128],
                    offset: 0,
                    nbytes: Tc4Dtype::Q8_0.byte_size(&[512, 128]) as u64,
                },
                Tc4TensorEntry {
                    name: "layers.0.ln1.weight".into(),
                    dtype: Tc4Dtype::F32,
                    shape: vec![128],
                    offset: 1000,
                    nbytes: 512,
                },
            ],
            data_start: 0,
        };
        let bytes = h.to_bytes();
        let parsed = Tc4Header::parse(&bytes).unwrap();
        assert_eq!(parsed.config.d_model, 128);
        assert_eq!(parsed.tensors.len(), 2);
        assert_eq!(parsed.tensors[0].name, "embed_tokens.weight");
        assert_eq!(parsed.tensors[0].dtype, Tc4Dtype::Q8_0);
        assert_eq!(parsed.tensors[0].shape, vec![512, 128]);
        h.data_start = parsed.data_start; // silence unused warning
    }
}
