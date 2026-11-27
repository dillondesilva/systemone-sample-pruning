#!/usr/bin/env bash
# Score full Alpaca-52k once with Ollama d1, then write keep-8/16/32 stack-rank sets.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

mkdir -p data/outputs/alpaca52k-d1-stackrank logs
echo "[$(date -Is)] starting alpaca52k d1 multi-curate" | tee -a logs/alpaca52k_d1_curate.log

uv sync
uv run alpagasus-jev --config configs/alpaca52k_d1.yaml curate-multi \
  --output-dir data/outputs/alpaca52k-d1-stackrank \
  --ollama-model d1 \
  --batch-size 64 \
  --keep-sizes 8,10,16,32 \
  --concurrency 8 \
  2>&1 | tee -a logs/alpaca52k_d1_curate.log

echo "[$(date -Is)] finished alpaca52k d1 multi-curate" | tee -a logs/alpaca52k_d1_curate.log
