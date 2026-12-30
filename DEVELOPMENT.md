# Development Guide for TechCore

This guide explains how to develop and test the TechCore project.

## Prerequisites

- Rust 1.70+ with Cargo
- Git
- Basic understanding of Rust and ML concepts

## Project Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd techcore
```

2. Build the project:
```bash
cargo build --workspace
```

3. Run tests:
```bash
cargo test --workspace
```

## Directory Structure

```
techcore/
├── Cargo.toml                  # Workspace definition
├── Makefile                    # Build automation
├── README.md                   # Project overview
├── DEVELOPMENT.md              # This document
├── PROJECT_STRUCTURE.md        # Project structure documentation
├── crates/
│   ├── techcore-common/        # Shared types and configurations
│   ├── techcore-tokenizer/     # Tokenizer implementation
│   ├── techcore-dataprep/      # Data preparation pipeline
│   ├── techcore-quant/         # Quantization tools
│   ├── techcore-engine/        # Core inference engine
│   └── techcore-server/        # API server
└── examples/                   # Usage examples
```

## Building and Testing

### Building
```bash
# Build all crates
cargo build --workspace

# Build in release mode
cargo build --workspace --release
```

### Testing
```bash
# Run all tests
cargo test --workspace

# Run tests for specific crate
cargo test -p techcore-engine

# Run tests with verbose output
cargo test --workspace -- --nocapture
```

### Running Examples
```bash
# Run example
cargo run -p techcore-engine --example basic_inference
```

## Development Workflow

1. **Create a new feature branch**:
```bash
git checkout -b feature/new-feature
```

2. **Make your changes** to the appropriate crate

3. **Write tests** for your new functionality

4. **Run all tests** to ensure nothing is broken:
```bash
cargo test --workspace
```

5. **Commit and push** your changes:
```bash
git add .
git commit -m "Add new feature"
git push origin feature/new-feature
```

6. **Create a Pull Request** for review

## Code Style

- Follow Rust best practices
- Use descriptive variable and function names
- Add documentation comments for public APIs
- Keep functions small and focused
- Use appropriate error handling

## Troubleshooting

### Common Issues

1. **Rust not found**: Make sure Rust is installed with `rustc --version`
2. **Build failures**: Run `cargo clean` and try again
3. **Test failures**: Check the specific error messages in test output

## Performance Considerations

The TechCore engine is optimized for:
- Minimal memory usage
- Fast token generation
- Efficient SIMD operations
- Zero heap allocations during inference

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License.