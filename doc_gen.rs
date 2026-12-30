//! Documentation generator for TechCore project

use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = File::create("PROJECT_STRUCTURE.md")?;
    
    writeln!(file, "# TechCore Project Structure")?;
    writeln!(file, "")?;
    writeln!(file, "This document describes the structure and components of the TechCore project.")?;
    writeln!(file, "")?;
    writeln!(file, "## Overview")?;
    writeln!(file, "")?;
    writeln!(file, "TechCore is a technical LLM optimized for CPU inference on low-resource hardware.")?;
    writeln!(file, "")?;
    writeln!(file, "## Project Components")?;
    writeln!(file, "")?;
    writeln!(file, "### Cargo Workspace")?;
    writeln!(file, "")?;
    writeln!(file, "- **techcore-common**: Shared types and configurations")?;
    writeln!(file, "- **techcore-tokenizer**: Tokenizer implementation")?;
    writeln!(file, "- **techcore-dataprep**: Data preparation pipeline")?;
    writeln!(file, "- **techcore-quant**: Quantization tools")?;
    writeln!(file, "- **techcore-engine**: Core inference engine")?;
    writeln!(file, "- **techcore-server**: API server implementation")?;
    writeln!(file, "")?;
    writeln!(file, "### Key Features")?;
    writeln!(file, "")?;
    writeln!(file, "1. **Memory Efficient**: Uses GQA to reduce KV cache by 6x")?;
    writeln!(file, "2. **Quantized Weights**: Supports Q4_0 and Q8_0 quantization")?;
    writeln!(file, "3. **SIMD Optimized**: Uses AVX2/FMA when available")?;
    writeln!(file, "4. **Zero Allocation**: No heap allocations during inference")?;
    writeln!(file, "5. **Memory Mapping**: Efficient weight loading with mmap")?;
    writeln!(file, "")?;
    writeln!(file, "### Model Architecture")?;
    writeln!(file, "")?;
    writeln!(file, "- **Vocabulary Size**: 32768")?;
    writeln!(file, "- **Model Dimension**: 1536")?;
    writeln!(file, "- **Layers**: 22")?;
    writeln!(file, "- **Attention Heads**: 24 (GQA 6:1)")?;
    writeln!(file, "- **Feed-forward Dimension**: 4096")?;
    writeln!(file, "- **Max Sequence Length**: 4096")?;
    writeln!(file, "- **RoPE Theta**: 100000.0")?;
    writeln!(file, "- **Embedding Tie**: true")?;
    writeln!(file, "")?;
    writeln!(file, "### Memory Requirements")?;
    writeln!(file, "")?;
    writeln!(file, "- **Weights (Q4_0)**: ~340 MB")?;
    writeln!(file, "- **KV Cache (4096 tokens)**: ~88 MB")?;
    writeln!(file, "- **Total RAM**: ~500 MB")?;
    
    println!("Project documentation generated successfully!");
    
    Ok(())
}