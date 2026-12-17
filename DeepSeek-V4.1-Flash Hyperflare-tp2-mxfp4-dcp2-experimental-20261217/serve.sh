#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 TP=2 Lossless MXFP4 + Adaptive Residency + Arch B DCP=2 (Experimental v1)
# Default profile: 80.7G VRAM pool (82650M) = 4.02M lossless KV + peak C=16 decode (350 tok/s)
# Alternative profiles (same exported core):
#   POOL_VRAM=79G   -> 8.16M KV (balanced workstation)
#   POOL_VRAM=76G   -> 15.41M KV (max KV)
#   POOL_RAM=272G   -> inclusive zero-D2H eviction mode (384–512 GB host RAM)
set -euo pipefail

FLARE_BIN="${FLARE_BIN:-flare}"
PKG="${1:?Usage: $0 <path-to-exported-gb202-tp2-package>}"
PORT="${PORT:-15015}"
HOST="${HOST:-127.0.0.1}"
GPUS="${GPUS:-0,1}"
POOL_VRAM="${POOL_VRAM:-82650M}"
POOL_RAM="${POOL_RAM:-152G}"
EMBED_STORAGE="${EMBED_STORAGE:-hybrid}"
EMBED_CACHE="${EMBED_CACHE:-16G}"

exec env CUDA_DEVICE_MAX_CONNECTIONS=32 "$FLARE_BIN" run "$PKG" \
  --gpus "$GPUS" --host "$HOST" --port "$PORT" \
  --served-model-name DeepSeek-V4.1-Flash \
  --pool-vram "$POOL_VRAM" \
  --pool-ram "$POOL_RAM" \
  --prefix-cache-memory 8G \
  --embedding-table-storage "$EMBED_STORAGE" \
  --embedding-table-cache-size "$EMBED_CACHE" \
  --scheduler-policy balanced \
  --memory-limit -16M \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0
