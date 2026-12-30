# TechCore Engine

Core inference engine for the TechCore LLM, optimized for CPU execution on low-resource hardware.

## Features

1. **Memory Efficient Inference**
   - Uses memory mapping for weight loading
   - Zero allocation during inference
   - Efficient KV cache management

2. **SIMD Optimization**
   - AVX2/FMA detection at runtime
   - SIMD-optimized matrix operations
   - Support for older Xeon E5 processors

3. **Quantized Weights**
   - Supports Q4_0 quantization for weights
   - Q8_0 quantization for embeddings
   - Efficient memory layout for inference

## Architecture

The engine is designed with the following components:

1. **QuantizedWeights** - Structure holding all model weights in quantized format
2. **InferenceState** - Keeps track of KV cache and current position
3. **TechCoreEngine** - Main engine interface for inference

## Performance

The engine is optimized for:
- Minimal memory usage (~500MB for 600M model)
- Fast token generation
- Efficient matrix operations using SIMD
- Low-latency inference

## Usage Example

```rust
use techcore_common::ModelConfig;
use techcore_engine::TechCoreEngine;

// Create engine with configuration
let config = ModelConfig::default_600m();
let mut engine = TechCoreEngine::new(config, "model_weights.bin")?;

// Run inference
let tokens = vec![1, 2, 3, 4, 5];
let output = engine.run_inference(&tokens);
```

## Implementation Details

### Memory Mapping
Weights are loaded via memory mapping to avoid copying into heap memory.

### KV Cache Management
Key-value cache is pre-allocated and managed efficiently to reduce allocation overhead.

### SIMD Operations
Matrix-vector operations use SIMD instructions when available for better performance.

### Zero Allocation
All inference operations are designed to avoid heap allocations during token generation.