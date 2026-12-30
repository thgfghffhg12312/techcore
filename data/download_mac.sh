#!/usr/bin/env bash
# TechCore-600M verified-source fetcher (macOS).
# Examples:
#   bash download_mac.sh --list
#   bash download_mac.sh --profile core
#   bash download_mac.sh --source docs-rust-book
#   HF_TOKEN=hf_xxx bash download_mac.sh --profile full --cloud hf --hf-repo USER/techcore-raw
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 127
fi

exec "$PY" "$SCRIPT_DIR/techcore_fetch.py" "$@"
