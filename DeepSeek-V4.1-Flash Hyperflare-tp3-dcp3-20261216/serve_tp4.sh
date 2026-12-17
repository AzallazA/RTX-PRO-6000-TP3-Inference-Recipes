#!/bin/bash
set -euo pipefail

# Wave 47.4 / 47.3 TP=4 serve script (follows upstream TP=4 MTP d=7 adaptive defaults).
# Elastic Scratch VMM is DEFAULT OFF. Pass EXTRA_ARGS="--elastic-scratch-vmm" only for experimental testing.
FLARE_BIN="${FLARE_BIN:-flare}"
CORE_DIR="${CORE_DIR:?Set CORE_DIR=/path/to/gb202-tp4-...}"
GPUS="${GPUS:-0,1,2,3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15015}"
MEMORY_LIMIT="${MEMORY_LIMIT:--16M}"
PREFIX_CACHE="${PREFIX_CACHE:-16G}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-ram}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
MTP_BUDGET="${MTP_BUDGET:-256}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

exec env CUDA_DEVICE_MAX_CONNECTIONS=32 "$FLARE_BIN" run "$CORE_DIR" \
  --gpus "$GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name DeepSeek-V4.1-Flash \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefix-cache-memory "$PREFIX_CACHE" \
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget "$MTP_BUDGET" \
  --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy balanced \
  --memory-limit "$MEMORY_LIMIT" \
  --embedding-table-storage "$EMBEDDING_STORAGE" \
  $EXTRA_ARGS
