//! Math kernels for the inference engine.
//!
//! All functions here operate on preallocated buffers: no allocation happens
//! inside the inference loop.

use std::arch::x86_64::*;

use rayon::prelude::*;
use techcore_common::{
    q4_0_dequantize_block, q8_0_dequantize_block, Q4_0_BLOCK_BYTES, Q4_0_PACKED_BYTES,
    Q8_0_BLOCK_BYTES, QUANT_BLOCK,
};

/// RMSNorm: `out = x / sqrt(mean(x^2) + eps) * weight`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let mean = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let rms = (mean + eps).sqrt(); // NOTE: eps is INSIDE the sqrt
    let inv = 1.0 / rms;
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Half-split RoPE applied in place to one head slice.
///
/// Pairs are `(i, i + head_dim/2)` with frequency
/// `pos * theta^(-2i/head_dim)` — the Llama/Qwen convention.
pub fn rope_inplace(v: &mut [f32], pos: usize, theta: f32) {
    let d = v.len();
    debug_assert!(d % 2 == 0);
    let half = d / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = p * theta.powf(-(2.0 * i as f32) / d as f32);
        let (s, c) = freq.sin_cos();
        let a = v[i];
        let b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// In-place softmax.
pub fn softmax_inplace(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// SiLU (swish): `x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Dot product.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

// ---------------------------------------------------------------------------
// matvec dispatchers (parallel over rows via rayon)
// ---------------------------------------------------------------------------

/// `out[row] = dot(W[row, :], x)` for a raw F32 `[rows, cols]` row-major blob.
pub fn matvec_f32(out: &mut [f32], x: &[f32], w: &[u8], rows: usize, cols: usize) {
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(w.len(), rows * cols * 4);
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let row = &w[r * cols * 4..(r + 1) * cols * 4];
        let mut s = 0.0f32;
        for c in 0..cols {
            let wb = f32::from_le_bytes([
                row[c * 4],
                row[c * 4 + 1],
                row[c * 4 + 2],
                row[c * 4 + 3],
            ]);
            s += x[c] * wb;
        }
        *o = s;
    });
}

/// `out[row] = dot(W_q8[row, :], x)` for a Q8_0 blob.
/// Row layout: `cols/32` blocks of `[f32 scale][32 x i8]`.
pub fn matvec_q8_0(out: &mut [f32], x: &[f32], w: &[u8], rows: usize, cols: usize) {
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(cols % QUANT_BLOCK, 0);
    let row_bytes = (cols / QUANT_BLOCK) * Q8_0_BLOCK_BYTES;
    debug_assert_eq!(w.len(), rows * row_bytes);
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let row = &w[r * row_bytes..(r + 1) * row_bytes];
        let mut s = 0.0f32;
        for b in 0..cols / QUANT_BLOCK {
            let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
            for j in 0..QUANT_BLOCK {
                let q = blk[4 + j] as i8;
                s += x[b * QUANT_BLOCK + j] * (q as f32) * scale;
            }
        }
        *o = s;
    });
}

/// `out[row] = dot(W_q4[row, :], x)` for a Q4_0 blob.
/// Row layout: `cols/32` blocks of `[f32 scale][16 packed bytes]`,
/// packed nibble = `q + 8` (q in `-8..=7`), even index in the high nibble.
pub fn matvec_q4_0(out: &mut [f32], x: &[f32], w: &[u8], rows: usize, cols: usize) {
    debug_assert_eq!(out.len(), rows);
    debug_assert_eq!(cols % QUANT_BLOCK, 0);
    let row_bytes = (cols / QUANT_BLOCK) * Q4_0_BLOCK_BYTES;
    debug_assert_eq!(w.len(), rows * row_bytes);
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let row = &w[r * row_bytes..(r + 1) * row_bytes];
        *o = if use_avx2 {
            unsafe { q4_row_avx2(row, x, cols) }
        } else {
            q4_row_scalar(row, x, cols)
        };
    });
}

/// Scalar Q4_0 row dot product (reference path).
fn q4_row_scalar(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nblocks = cols / QUANT_BLOCK;
    let mut s = 0.0f32;
    for b in 0..nblocks {
        let blk = &row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        let packed = &blk[4..4 + QUANT_BLOCK / 2];
        for j in 0..QUANT_BLOCK {
            let byte = packed[j / 2];
            let nibble = if j % 2 == 0 { byte >> 4 } else { byte & 0x0F };
            let q = nibble as i32 - 8; // inverse of pack `q + 8`
            s += x[b * QUANT_BLOCK + j] * (q as f32) * scale;
        }
    }
    s
}

/// Real AVX2/FMA Q4_0 row dot product.
///
/// Per 16 packed bytes (= 32 values): load xmm, split nibbles, subtract 8,
/// sign-extend i8 -> i32 -> f32 in two ymm registers, FMA with `x`.
#[target_feature(enable = "avx2,fma")]
unsafe fn q4_row_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let nblocks = cols / QUANT_BLOCK;
    let mut acc = _mm256_setzero_ps();
    let mask0f = _mm_set1_epi8(0x0F);
    let eight = _mm_set1_epi8(8i8);

    for b in 0..nblocks {
        let blk = row.as_ptr().add(b * Q4_0_BLOCK_BYTES);
        let scale = f32::from_le_bytes([
            *blk,
            *blk.add(1),
            *blk.add(2),
            *blk.add(3),
        ]);
        let sv = _mm256_set1_ps(scale);

        // 16 packed bytes -> two halves of 16 values each
        let vb = _mm_loadu_si128(blk.add(4) as *const __m128i);
        // high nibble of byte j = value 2j, low nibble = value 2j+1
        let hi = _mm_and_si128(_mm_srli_epi16(vb, 4), mask0f);
        let lo = _mm_and_si128(vb, mask0f);
        // unpack(hi, lo) interleaves as [v0, v1, v2, ...] in order
        let va = _mm_sub_epi8(_mm_unpacklo_epi8(hi, lo), eight); // values 0..15
        let vbv = _mm_sub_epi8(_mm_unpackhi_epi8(hi, lo), eight); // values 16..31

        let xp = x.as_ptr().add(b * QUANT_BLOCK);
        acc = fma16(acc, va, xp, sv); // x[b*32 .. +16]
        acc = fma16(acc, vbv, xp.add(16), sv); // x[b*32+16 .. +32]
    }

    // horizontal sum of acc
    let mut tmp = [0.0f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
    tmp.iter().sum()
}

/// Consume 16 packed i8 values (already offset by -8) and FMA 16 floats
/// from `xp[0..16]` into `acc`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma16(
    mut acc: __m256,
    v16: __m128i,
    xp: *const f32,
    sv: __m256,
) -> __m256 {
    // low 8 values
    let f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
    let x_lo = _mm256_loadu_ps(xp);
    acc = _mm256_fmadd_ps(_mm256_mul_ps(f_lo, sv), x_lo, acc);
    // high 8 values
    let f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
    let x_hi = _mm256_loadu_ps(xp.add(8));
    acc = _mm256_fmadd_ps(_mm256_mul_ps(f_hi, sv), x_hi, acc);
    acc
}

// ---------------------------------------------------------------------------
// Row readers (embedding lookup / tied LM head)
// ---------------------------------------------------------------------------

/// Dequantize row `row` of a `[rows, cols]` tensor into `out`.
pub fn read_row(out: &mut [f32], w: &[u8], dtype: techcore_common::Tc4Dtype, row: usize, cols: usize) {
    use techcore_common::Tc4Dtype::*;
    match dtype {
        F32 => {
            let off = row * cols * 4;
            let bytes = &w[off..off + cols * 4];
            for (i, ch) in bytes.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        Q8_0 => {
            let row_bytes = (cols / QUANT_BLOCK) * Q8_0_BLOCK_BYTES;
            let r = &w[row * row_bytes..(row + 1) * row_bytes];
            for b in 0..cols / QUANT_BLOCK {
                let blk = &r[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                q8_0_dequantize_block(
                    scale,
                    &blk[4..4 + QUANT_BLOCK],
                    &mut out[b * QUANT_BLOCK..(b + 1) * QUANT_BLOCK],
                );
            }
        }
        Q4_0 => {
            let row_bytes = (cols / QUANT_BLOCK) * Q4_0_BLOCK_BYTES;
            let r = &w[row * row_bytes..(row + 1) * row_bytes];
            for b in 0..cols / QUANT_BLOCK {
                let blk = &r[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                q4_0_dequantize_block(
                    scale,
                    &blk[4..4 + Q4_0_PACKED_BYTES],
                    &mut out[b * QUANT_BLOCK..(b + 1) * QUANT_BLOCK],
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use techcore_common::{
        q4_0_quantize_block, q8_0_quantize_block, Tc4Dtype, Q4_0_PACKED_BYTES,
    };

    #[test]
    fn rmsnorm_matches_formula() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 2.0];
        let mut out = [0.0f32; 2];
        rmsnorm(&mut out, &x, &w, 1e-5);
        // mean(x^2) = 12.5, rms = sqrt(12.5 + 1e-5)
        let rms = (12.5f32 + 1e-5).sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6, "got {:?}", out);
        assert!((out[1] - 4.0 / rms * 2.0).abs() < 1e-6, "got {:?}", out);
        // eps inside sqrt: with eps=1 mean(x^2)=1 case
        let x1 = [1.0f32];
        let w1 = [1.0f32];
        let mut o1 = [0.0f32; 1];
        rmsnorm(&mut o1, &x1, &w1, 1.0);
        assert!((o1[0] - 1.0 / 2f32.sqrt()).abs() < 1e-6, "eps outside sqrt? got {}", o1[0]);
    }

    #[test]
    fn rope_preserves_norm_and_rotates() {
        let mut v = [1.0f32, 0.0, 0.0, 1.0];
        let orig_norm = dot(&v, &v);
        rope_inplace(&mut v, 3, 10_000.0);
        let new_norm = dot(&v, &v);
        assert!((orig_norm - new_norm).abs() < 1e-5, "norm changed: {orig_norm} vs {new_norm}");
        // pos=0 -> identity
        let mut v0 = [0.5f32, -1.0, 2.0, 3.0];
        let copy = v0;
        rope_inplace(&mut v0, 0, 10_000.0);
        for i in 0..4 {
            assert!((v0[i] - copy[i]).abs() < 1e-6, "pos=0 must be identity");
        }
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0f32, 2.0, 3.0, -5.0];
        softmax_inplace(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum = {sum}");
        assert!(v[2] > v[1] && v[1] > v[0], "ordering wrong: {:?}", v);
    }

    /// Pack a matrix with the SAME code path the converter uses, then check
    /// that matvec_q4_0 reproduces the f32 matvec within quantization error,
    /// and specifically that negative weights stay negative.
    #[test]
    fn matvec_q4_0_agrees_with_f32() {
        let rows = 3;
        let cols = 64;
        let mut f32mat = vec![0.0f32; rows * cols];
        for (i, v) in f32mat.iter_mut().enumerate() {
            // deterministic values in [-1, 1]
            *v = ((i % 17) as f32 - 8.0) / 8.0;
        }
        // pack
        let mut q = Vec::new();
        let mut scale = 0.0f32;
        for r in 0..rows {
            for b in 0..cols / QUANT_BLOCK {
                let block = &f32mat[r * cols + b * QUANT_BLOCK..r * cols + (b + 1) * QUANT_BLOCK];
                let mut blk = [0u8; Q4_0_PACKED_BYTES];
                q4_0_quantize_block(block, &mut blk, &mut scale);
                q.extend_from_slice(&scale.to_le_bytes());
                q.extend_from_slice(&blk);
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 32.0) / 32.0).collect();

        let mut out_q = vec![0.0f32; rows];
        matvec_q4_0(&mut out_q, &x, &q, rows, cols);

        let mut out_f = vec![0.0f32; rows];
        let mut fbytes = Vec::with_capacity(rows * cols * 4);
        for &v in &f32mat {
            fbytes.extend_from_slice(&v.to_le_bytes());
        }
        matvec_f32(&mut out_f, &x, &fbytes, rows, cols);

        for r in 0..rows {
            let err = (out_q[r] - out_f[r]).abs();
            let mag = out_f[r].abs().max(1e-3);
            assert!(
                err / mag < 0.15,
                "row {r}: q={:.6} f32={:.6} rel_err={:.4}",
                out_q[r],
                out_f[r],
                err / mag
            );
        }
        // negative-weight sanity: x = -1 vector, all weights negative ->
        // result must be positive (neg * neg). If the sign scheme were
        // flipped, weights would come out positive and this would fail.
        let neg_mat: Vec<f32> = (0..rows * cols).map(|_| -0.5).collect();
        let mut nq = Vec::new();
        for r in 0..rows {
            for b in 0..cols / QUANT_BLOCK {
                let block = &neg_mat[r * cols + b * QUANT_BLOCK..r * cols + (b + 1) * QUANT_BLOCK];
                let mut blk = [0u8; Q4_0_PACKED_BYTES];
                q4_0_quantize_block(block, &mut blk, &mut scale);
                nq.extend_from_slice(&scale.to_le_bytes());
                nq.extend_from_slice(&blk);
            }
        }
        let neg_x = vec![-1.0f32; cols];
        let mut out_neg = vec![0.0f32; rows];
        matvec_q4_0(&mut out_neg, &neg_x, &nq, rows, cols);
        for r in 0..rows {
            assert!(
                out_neg[r] > 0.0,
                "row {r}: sign scheme broken, got {}",
                out_neg[r]
            );
        }
    }

    #[test]
    fn matvec_q8_0_agrees_with_f32() {
        let rows = 2;
        let cols = 64;
        let mut f32mat = vec![0.0f32; rows * cols];
        for (i, v) in f32mat.iter_mut().enumerate() {
            *v = ((i % 13) as f32 - 6.0) / 6.0;
        }
        let mut q = Vec::new();
        let mut scale = 0.0f32;
        for r in 0..rows {
            for b in 0..cols / QUANT_BLOCK {
                let block = &f32mat[r * cols + b * QUANT_BLOCK..r * cols + (b + 1) * QUANT_BLOCK];
                let mut blk = [0u8; QUANT_BLOCK];
                q8_0_quantize_block(block, &mut blk, &mut scale);
                q.extend_from_slice(&scale.to_le_bytes());
                q.extend_from_slice(&blk);
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 32.0) / 32.0).collect();
        let mut out_q = vec![0.0f32; rows];
        matvec_q8_0(&mut out_q, &x, &q, rows, cols);

        let mut fbytes = Vec::new();
        for &v in &f32mat {
            fbytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut out_f = vec![0.0f32; rows];
        matvec_f32(&mut out_f, &x, &fbytes, rows, cols);
        for r in 0..rows {
            let err = (out_q[r] - out_f[r]).abs();
            assert!(err < 0.05, "row {r}: {} vs {}", out_q[r], out_f[r]);
        }
    }

    #[test]
    fn read_row_q8_0() {
        let cols = 64;
        let vals: Vec<f32> = (0..cols).map(|i| i as f32 - 32.0).collect();
        let mut q = Vec::new();
        let mut scale = 0.0f32;
        for b in 0..cols / QUANT_BLOCK {
            let block = &vals[b * QUANT_BLOCK..(b + 1) * QUANT_BLOCK];
            let mut blk = [0u8; QUANT_BLOCK];
            q8_0_quantize_block(block, &mut blk, &mut scale);
            q.extend_from_slice(&scale.to_le_bytes());
            q.extend_from_slice(&blk);
        }
        let mut out = vec![0.0f32; cols];
        read_row(&mut out, &q, Tc4Dtype::Q8_0, 0, cols);
        for i in 0..cols {
            assert!((out[i] - vals[i]).abs() <= scale * 1.01, "i={i}: {} vs {}", out[i], vals[i]);
        }
    }
}
