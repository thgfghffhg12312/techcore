//! TechCore inference engine.
//!
//! Loads `.tc4` quantized weights through `memmap2` (zero-copy) and runs a
//! full pre-norm Transformer: Embedding -> N x (RMSNorm + GQA/RoPE attention
//! + RMSNorm + SwiGLU) -> final RMSNorm -> tied LM head.
//!
//! No heap allocation happens inside [`TechCoreModel::forward`]: every buffer
//! is preallocated in [`InferenceState`].

mod kernels;

use std::collections::HashMap;
use std::fs::File;

use memmap2::{Mmap, MmapOptions};
use techcore_common::{ModelConfig, Tc4Dtype, Tc4Header, Tc4TensorEntry};

use kernels::*;

/// All scratch buffers for inference, allocated once.
pub struct InferenceState {
    /// Next position to be written (absolute).
    pub pos: usize,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn: Vec<f32>,
    /// KV cache, flat: `[n_layers][max_seq_len][kv_dim]`.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    logits: Vec<f32>,
}

impl InferenceState {
    fn new(cfg: &ModelConfig) -> Self {
        let kv_cache_len = cfg.n_layers * cfg.max_seq_len * cfg.kv_dim();
        Self {
            pos: 0,
            x: vec![0.0; cfg.d_model],
            h: vec![0.0; cfg.d_model],
            q: vec![0.0; cfg.d_model],
            k: vec![0.0; cfg.kv_dim()],
            v: vec![0.0; cfg.kv_dim()],
            attn_out: vec![0.0; cfg.d_model],
            scores: vec![0.0; cfg.max_seq_len],
            gate: vec![0.0; cfg.d_ff],
            up: vec![0.0; cfg.d_ff],
            ffn: vec![0.0; cfg.d_ff],
            k_cache: vec![0.0; kv_cache_len],
            v_cache: vec![0.0; kv_cache_len],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

/// Pre-formatted tensor names for one layer (no allocation in the loop).
struct LayerNames {
    ln1: String,
    ln2: String,
    wq: String,
    wk: String,
    wv: String,
    wo: String,
    w1: String,
    w2: String,
    w3: String,
}

/// The loaded model.
pub struct TechCoreModel {
    config: ModelConfig,
    mmap: Mmap,
    tensors: HashMap<String, Tc4TensorEntry>,
    data_start: usize,
    names: Vec<LayerNames>,
    state: InferenceState,
}

/// Cast a byte slice (4-byte aligned) to `&[f32]` without copying.
/// Alignment is guaranteed by the `.tc4` writer: `data_start` is 8-aligned
/// and every tensor size/offset is a multiple of 4.
fn as_f32(bytes: &[u8]) -> &[f32] {
    debug_assert_eq!(bytes.len() % 4, 0);
    debug_assert_eq!(bytes.as_ptr() as usize % 4, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

/// Immutable view over model weights (avoids borrow conflicts with state).
struct Weights<'a> {
    mmap: &'a Mmap,
    tensors: &'a HashMap<String, Tc4TensorEntry>,
    data_start: usize,
}

impl<'a> Weights<'a> {
    fn tensor_bytes(&self, name: &str) -> (&Tc4TensorEntry, &'a [u8]) {
        let t = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("tensor `{name}` not found in .tc4"));
        let start = self.data_start + t.offset as usize;
        let end = start + t.nbytes as usize;
        (t, &self.mmap[start..end])
    }

    /// `out = W @ x` for the named tensor (dtype dispatched automatically).
    fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) {
        let (t, w) = self.tensor_bytes(name);
        debug_assert_eq!(t.shape.len(), 2, "tensor `{name}` must be 2-D");
        let (rows, cols) = (t.shape[0], t.shape[1]);
        debug_assert_eq!(x.len(), cols, "tensor `{name}` expects input of {cols}");
        debug_assert_eq!(out.len(), rows, "tensor `{name}` produces {rows}");
        match t.dtype {
            Tc4Dtype::F32 => matvec_f32(out, x, w, rows, cols),
            Tc4Dtype::Q4_0 => matvec_q4_0(out, x, w, rows, cols),
            Tc4Dtype::Q8_0 => matvec_q8_0(out, x, w, rows, cols),
        }
    }

    /// `&[f32]` view of a 1-D F32 tensor (RMSNorm weight).
    fn norm_weight(&self, name: &str) -> &'a [f32] {
        let (t, w) = self.tensor_bytes(name);
        debug_assert_eq!(t.dtype, Tc4Dtype::F32, "norm `{name}` must be F32");
        debug_assert_eq!(t.shape.len(), 1);
        as_f32(w)
    }

    /// Dequantize one embedding row into `out`.
    fn embed_row(&self, token: usize, out: &mut [f32]) {
        let (t, w) = self.tensor_bytes("embed_tokens.weight");
        read_row(out, w, t.dtype, token, t.shape[1]);
    }
}

impl TechCoreModel {
    /// Load a `.tc4` file; config comes from its header.
    pub fn load(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let header = Tc4Header::parse(&mmap)?;
        let data_start = header.data_start;
        let tensors: HashMap<String, Tc4TensorEntry> = header
            .tensors
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        let state = InferenceState::new(&header.config);
        let names = (0..header.config.n_layers)
            .map(|layer| LayerNames {
                ln1: format!("layers.{layer}.ln1.weight"),
                ln2: format!("layers.{layer}.ln2.weight"),
                wq: format!("layers.{layer}.wq.weight"),
                wk: format!("layers.{layer}.wk.weight"),
                wv: format!("layers.{layer}.wv.weight"),
                wo: format!("layers.{layer}.wo.weight"),
                w1: format!("layers.{layer}.w1.weight"),
                w2: format!("layers.{layer}.w2.weight"),
                w3: format!("layers.{layer}.w3.weight"),
            })
            .collect();
        Ok(Self {
            config: header.config,
            mmap,
            tensors,
            data_start,
            names,
            state,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Run the model over `tokens` starting at absolute position `start_pos`.
    ///
    /// Returns the logits of the **last** token (length `vocab_size`).
    /// The KV cache retains history, so consecutive calls with
    /// `start_pos = previous_start + previous_len` continue the sequence.
    pub fn forward(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        assert!(!tokens.is_empty(), "empty token slice");
        assert!(
            start_pos + tokens.len() <= self.config.max_seq_len,
            "sequence exceeds max_seq_len"
        );

        let cfg = &self.config;
        let w = Weights {
            mmap: &self.mmap,
            tensors: &self.tensors,
            data_start: self.data_start,
        };
        let names = &self.names;
        let st = &mut self.state;

        let d_model = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let n_groups = cfg.n_kv_groups();
        let head_dim = cfg.head_dim();
        let kv_dim = cfg.kv_dim();
        let max_seq = cfg.max_seq_len;
        let theta = cfg.rope_theta;
        let eps = cfg.eps;
        let inv_scale = 1.0 / (head_dim as f32).sqrt();

        for (i, &token) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            debug_assert!((token as usize) < cfg.vocab_size, "token out of range");

            // ---- embedding lookup ------------------------------------
            w.embed_row(token as usize, &mut st.x);

            for (layer, tn) in names.iter().enumerate() {
                // ---- attention (pre-norm) ----------------------------
                rmsnorm(&mut st.h, &st.x, w.norm_weight(&tn.ln1), eps);
                w.matvec(&tn.wq, &st.h, &mut st.q);
                w.matvec(&tn.wk, &st.h, &mut st.k);
                w.matvec(&tn.wv, &st.h, &mut st.v);

                // RoPE per head (half-split), absolute position
                for g in 0..n_heads {
                    rope_inplace(&mut st.q[g * head_dim..(g + 1) * head_dim], pos, theta);
                }
                for g in 0..n_kv_heads {
                    rope_inplace(&mut st.k[g * head_dim..(g + 1) * head_dim], pos, theta);
                }

                // write K/V into the cache at this position
                let kv_base = (layer * max_seq + pos) * kv_dim;
                st.k_cache[kv_base..kv_base + kv_dim].copy_from_slice(&st.k);
                st.v_cache[kv_base..kv_base + kv_dim].copy_from_slice(&st.v);

                // GQA attention over 0..=pos
                let layer_base = layer * max_seq * kv_dim;
                for g in 0..n_heads {
                    let kv_head = g / n_groups;
                    let q_head = &st.q[g * head_dim..(g + 1) * head_dim];
                    for t in 0..=pos {
                        let k_off = layer_base + t * kv_dim + kv_head * head_dim;
                        let k_t = &st.k_cache[k_off..k_off + head_dim];
                        st.scores[t] = dot(q_head, k_t) * inv_scale;
                    }
                    softmax_inplace(&mut st.scores[..=pos]);
                    let out_head = &mut st.attn_out[g * head_dim..(g + 1) * head_dim];
                    out_head.fill(0.0);
                    for t in 0..=pos {
                        let wgt = st.scores[t];
                        if wgt == 0.0 {
                            continue;
                        }
                        let v_off = layer_base + t * kv_dim + kv_head * head_dim;
                        let v_t = &st.v_cache[v_off..v_off + head_dim];
                        for j in 0..head_dim {
                            out_head[j] += wgt * v_t[j];
                        }
                    }
                }

                w.matvec(&tn.wo, &st.attn_out, &mut st.h);
                for j in 0..d_model {
                    st.x[j] += st.h[j];
                }

                // ---- SwiGLU FFN (pre-norm) ---------------------------
                rmsnorm(&mut st.h, &st.x, w.norm_weight(&tn.ln2), eps);
                w.matvec(&tn.w1, &st.h, &mut st.gate);
                w.matvec(&tn.w3, &st.h, &mut st.up);
                for j in 0..d_ff {
                    st.ffn[j] = silu(st.gate[j]) * st.up[j];
                }
                w.matvec(&tn.w2, &st.ffn, &mut st.h);
                for j in 0..d_model {
                    st.x[j] += st.h[j];
                }
            }

            // ---- final norm + tied LM head ----------------------------
            rmsnorm(&mut st.h, &st.x, w.norm_weight("ln_final.weight"), eps);
            // tied embeddings: logits[v] = dot(embed[v], h)
            w.matvec("embed_tokens.weight", &st.h, &mut st.logits);
            st.pos = pos + 1;
        }

        &self.state.logits
    }

    /// Logits from the last [`Self::forward`] call.
    pub fn logits(&self) -> &[f32] {
        &self.state.logits
    }

    /// Clear KV cache (start a fresh sequence).
    pub fn reset(&mut self) {
        self.state.k_cache.fill(0.0);
        self.state.v_cache.fill(0.0);
        self.state.pos = 0;
    }

    /// Argmax over the last logits (greedy decoding helper).
    pub fn argmax(&self) -> u32 {
        self.state
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_buffers_match_config() {
        let cfg = ModelConfig::mini();
        let st = InferenceState::new(&cfg);
        assert_eq!(st.x.len(), 128);
        assert_eq!(st.k.len(), cfg.kv_dim()); // 2 * 32 = 64
        assert_eq!(st.ffn.len(), 256);
        assert_eq!(st.logits.len(), 512);
        assert_eq!(st.k_cache.len(), 2 * 1024 * 64);
        assert_eq!(st.scores.len(), 1024);
    }
}
