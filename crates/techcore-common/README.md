# TechCore Common

Common types and configurations used across the TechCore LLM project.

## Model Configuration

The `ModelConfig` struct defines all parameters needed to configure a TechCore model:

```rust
pub struct ModelConfig {
    pub vocab_size: usize,        // Vocabulary size
    pub d_model: usize,           // Model dimension
    pub n_layers: usize,          // Number of transformer layers
    pub n_heads: usize,           // Number of attention heads
    pub n_kv_heads: usize,        // Number of key-value heads (for GQA)
    pub d_ff: usize,              // Feed-forward dimension
    pub max_seq_len: usize,       // Maximum sequence length
    pub rope_theta: f32,          // RoPE theta parameter
    pub tie_word_embeddings: bool, // Whether to tie word embeddings
}
```

## Quantization Configuration

The `QuantConfig` struct defines quantization parameters:

```rust
pub struct QuantConfig {
    pub quant_type: String,    // Quantization type (Q4_0, Q8_0, etc.)
    pub block_size: usize,     // Block size for quantization
}
```

## Inference State

The `InferenceState` struct manages the state during inference:

```rust
pub struct InferenceState {
    pub kv_cache: Vec<Vec<Vec<f32>>>,  // KV cache for all layers
    pub position: usize,               // Current position in sequence
}
```

## Usage

```rust
use techcore_common::ModelConfig;

// Create default 600M model configuration
let config = ModelConfig::default_600m();

// Or create custom configuration
let custom_config = ModelConfig {
    vocab_size: 32768,
    d_model: 1536,
    n_layers: 22,
    ...
};
```