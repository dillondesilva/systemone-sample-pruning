#!/usr/bin/env bash
# SFT a curated Alpaca split from Modal volume alpagasus-jev-data.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

SPLIT="${1:?usage: $0 <split> [--smoke|--dry-run|…]}"
shift || true

uv sync --extra modal
modal run modal_apps/sft.py --split "$SPLIT" "$@"
