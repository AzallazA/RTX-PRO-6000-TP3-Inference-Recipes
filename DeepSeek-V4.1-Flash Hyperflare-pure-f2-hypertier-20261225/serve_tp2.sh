#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 HyperTier + Pure-F2 TP=2 core.
# Change KV_CACHE_LIMIT across 4000000 / 8000000 / 12000000 / 16000000 at boot with ZERO re-export!
# Default flags (102G RAM pool + disk Engram 24G row cache) keep 100% of MoE experts in VRAM+RAM
# with zero NVMe expert misses on a 251 GiB DDR5 host.
set -euo pipefail

CORE_DIR="${CORE_DIR:?Set CORE_DIR=/path/to/exported/gb202-tp2-pool-core}"
FLARE="${FLARE:-flare}"
GPUS="${GPUS:-0,1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15017}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash}"
KV_CACHE_LIMIT="${KV_CACHE_LIMIT:-8000000}"
POOL_RAM="${POOL_RAM:-102G}"
PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-12G}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-disk}"
EMBEDDING_CACHE_SIZE="${EMBEDDING_CACHE_SIZE:-24G}"

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

exec "$FLARE" run "$CORE_DIR" \
  --gpus "$GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --memory-limit -16M \
  --kv-cache-limit "$KV_CACHE_LIMIT" \
  --kv-cache-extend off \
  --pool-ram "$POOL_RAM" \
  --prefix-cache-memory "$PREFIX_CACHE_MEMORY" \
  --mtp-draft-tokens 5 \
  --scheduler-policy interactive \
  --embedding-table-storage "$EMBEDDING_STORAGE" \
  --embedding-table-cache-size "$EMBEDDING_CACHE_SIZE" \
  "$@"
