#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run alpagasus-jev --config configs/smoke.yaml smoke --limit "${1:-64}"
