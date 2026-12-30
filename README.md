# TechCore - Technical LLM Project

> **Note:** This repository contains source code and documentation only. Datasets, tokenized bins, checkpoints and model weights are not included. No LICENSE file is included yet.

This project implements a technical-oriented LLM optimized for CPU inference on low-resource hardware (like VDS with 4GB RAM).

## Project Structure

```
techcore/
├── Cargo.toml                  # Workspace definition
├── Makefile                    # Build automation
├── README.md                   # This document
├── DEVELOPMENT.md              # Development guide
├── PROJECT_STRUCTURE.md        # Project structure documentation
├── crates/
│   ├── techcore-common/        # Shared types and configurations
│   ├── techcore-tokenizer/     # Tokenizer implementation
│   ├── techcore-dataprep/      # Data preparation pipeline
│   ├── techcore-quant/         # Quantization tools
│   ├── techcore-engine/        # Inference engine
│   └── techcore-server/        # API server
└── examples/                   # Usage examples
```

## Model Architecture

### Configuration (600M Parameters)
- **Vocabulary Size**: 32768
- **Model Dimension**: 1536
- **Layers**: 22
- **Attention Heads**: 24 (with GQA 6:1)
- **Feed-forward Dimension**: 4096
- **Max Sequence Length**: 4096
- **RoPE Theta**: 100000.0
- **Embedding Tie**: true

### Memory Requirements
- **Weights (Q4_0)**: ~340 MB
- **KV Cache (4096 tokens)**: ~88 MB
- **Total RAM**: ~500 MB

## Key Features

1. **Fast CPU Inference** - Optimized for Xeon E5 with SIMD support (AVX2/FMA)
2. **Memory Efficient** - GQA reduces KV cache by 6x
3. **Quantized Weights** - Q4_0 quantization for low memory usage
4. **Zero Allocation** - During inference, no heap allocations
5. **Memory Mapping** - Uses mmap for efficient weight loading

## Components

### techcore-common
Common types and configurations shared across the project.

### techcore-engine
Core inference engine with:
- Memory-mapped weight loading
- SIMD-optimized matrix operations
- KV cache management
- Zero-allocation inference

### techcore-quant
Quantization tools for converting safetensors to TechCore binary format (.tc4).

### techcore-server
Lightweight API server for serving the model via HTTP.

## Building

To build the project:
```bash
cargo build --workspace
```

To run tests:
```bash
cargo test --workspace
```

To run math tests:
```bash
cargo run -p techcore-engine --bin test_math
```

## Development

For development:
```bash
cargo run -p techcore-engine --example basic_inference
```

To run tests:
```bash
cargo test -p techcore-engine
```

## Mathematical Implementation Status

The current implementation includes:

### Implemented Components:
1. **RMSNorm** - Normalization function
2. **RoPE** - Rotary Positional Embeddings (half-split format)
3. **SwiGLU** - Swish-gated linear unit activation
4. **Q4_0 Matrix-vector multiplication** - SIMD-optimized with AVX2 support
5. **GQA (Grouped Query Attention)** - KV cache management

### Coming Soon:
1. **Full Transformer layers** - Complete implementation
2. **KV cache with causal mask** - For prefill/decode operations
3. **Complete weight loading** - From quantized binary format
4. **Integration testing** - With PyTorch reference implementation
5. **Performance benchmarking** - Full 600M model benchmarking

## Training performance & memory

See [TRAINING_PERFORMANCE.md](TRAINING_PERFORMANCE.md) for chunked LM head + CE,
DDP `no_sync`, fused AdamW, native GQA, and the `trainer/memory_budget.py` advisor.

## Requirements

- Rust 1.70+ with Cargo
- Python 3.8+ (for training scripts and verification)
- Git

## Usage

For development:
```bash
cargo run -p techcore-engine
```

To run tests:
```bash
cargo test -p techcore-engine
```