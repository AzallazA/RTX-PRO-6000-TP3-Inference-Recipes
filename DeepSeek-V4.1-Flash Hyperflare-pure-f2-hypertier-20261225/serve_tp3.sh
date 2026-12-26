#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 Pure-F2 TP=3 core (~22.02M static all-VRAM KV).
set -euo pipefail

CORE_DIR="${CORE_DIR:?Set CORE_DIR=/path/to/exported/gb202-tp3-core}"
FLARE="${FLARE:-flare}"
GPUS="${GPUS:-0,1,2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15015}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-12G}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-ram}"

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

exec "$FLARE" run "$CORE_DIR" \
  --gpus "$GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --memory-limit -16M \
  --kv-cache-extend off \
  --prefix-cache-memory "$PREFIX_CACHE_MEMORY" \
  --mtp-draft-tokens 5 \
  --scheduler-policy interactive \
  --embedding-table-storage "$EMBEDDING_STORAGE" \
  "$@"
