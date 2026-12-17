#!/bin/bash
set -euo pipefail

# Wave 47.4 / 47.3 serve script for DeepSeek-V4.1-Flash-1214 (TP=3, SM120)
# Elastic Scratch VMM is DEFAULT OFF. Pass EXTRA_ARGS="--elastic-scratch-vmm" to opt in experimentally.
FLARE_BIN="${FLARE_BIN:-flare}"
CORE_DIR="${CORE_DIR:?Set CORE_DIR=/path/to/gb202-tp3-...}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15015}"
MEMORY_LIMIT="${MEMORY_LIMIT:--16M}"
PREFIX_CACHE="${PREFIX_CACHE:-12G}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-ram}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

exec env CUDA_DEVICE_MAX_CONNECTIONS=32 "$FLARE_BIN" run "$CORE_DIR" \
  --gpus 0,1,2 \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name DeepSeek-V4.1-Flash \
  --prefix-cache-memory "$PREFIX_CACHE" \
  --mtp-draft-tokens 5 \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy balanced \
  --memory-limit "$MEMORY_LIMIT" \
  --embedding-table-storage "$EMBEDDING_STORAGE" \
  $EXTRA_ARGS
