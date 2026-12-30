//! Example showing basic usage of the TechCore engine

use techcore_common::ModelConfig;
use techcore_engine::TechCoreEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("TechCore Engine - Basic Inference Example");
    println!("=========================================");
    
    // Create a small model config for demonstration
    let config = ModelConfig {
        vocab_size: 1024,
        d_model: 128,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 1,
        d_ff: 256,
        max_seq_len: 1024,
        rope_theta: 100000.0,
        tie_word_embeddings: true,
    };
    
    println!("Model Configuration:");
    println!("  Vocabulary Size: {}", config.vocab_size);
    println!("  Model Dimension: {}", config.d_model);
    println!("  Layers: {}", config.n_layers);
    println!("  Heads: {}", config.n_heads);
    println!("  KV Heads: {}", config.n_kv_heads);
    println!("  FF Dimension: {}", config.d_ff);
    
    // Create engine (using dummy weights file)
    println!("\nCreating engine...");
    let mut engine = TechCoreEngine::new(config, "dummy_weights.bin")?;
    
    // Run a simple inference
    let test_tokens = vec![1, 2, 3, 4, 5];
    println!("Running inference on tokens: {:?}", test_tokens);
    
    let output = engine.run_inference(&test_tokens);
    
    println!("Output size: {}", output.len());
    println!("First 10 output values: {:?}", &output[..10]);
    
    println!("\nInference completed successfully!");
    
    Ok(())
}