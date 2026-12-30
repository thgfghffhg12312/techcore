#!/usr/bin/env bash
# TechCore-600M verified-source fetcher (Linux).
# Examples:
#   bash download_linux.sh --list
#   bash download_linux.sh --profile core
#   bash download_linux.sh --source docs-rust-book
#   HF_TOKEN=hf_xxx bash download_linux.sh --profile full --cloud hf --hf-repo USER/techcore-raw
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Install Python 3.9+ (apt/dnf/pacman) and retry." >&2
  exit 127
fi

exec "$PY" "$SCRIPT_DIR/techcore_fetch.py" "$@"
