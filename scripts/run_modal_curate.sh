#!/usr/bin/env bash
# Parallel Alpaca-52k d1 curation on Modal → volume alpagasus-jev-data.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

uv sync --extra modal

# Auth: `modal token new` (once) if not already logged in.
modal run modal_apps/curate.py \
  --model "${MODEL:-d1}" \
  --backend "${BACKEND:-ollama}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --keep-sizes "${KEEP_SIZES:-8,10,16,32}" \
  --shard-batches "${SHARD_BATCHES:-20}" \
  --max-containers "${MAX_CONTAINERS:-40}" \
  --concurrency "${CONCURRENCY:-4}" \
  ${LIMIT:+--limit "$LIMIT"} \
  "$@"
