# Makefile for TechCore project

.PHONY: build test clean

build:
	cargo build --workspace

test:
	cargo test --workspace

run-engine-test:
	cargo run -p techcore-engine

clean:
	cargo clean

check:
	cargo check --workspace

fmt:
	cargo fmt --workspace

clippy:
	cargo clippy --workspace -- -D warnings