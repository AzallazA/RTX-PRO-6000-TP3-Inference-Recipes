#!/usr/bin/env bash
set -euo pipefail

# Pure-Upstream origin/main serve script for DeepSeek-V4.1-Flash-1214 (TP=3, SM120)
# Works identically with both the DCP=3 core and the Non-DCP control core using
# the 100% unmodified NVIDIA/hyperflare-inference @ a0df39ba `flare` binary.
#
# Note: stock flare-core @ a0df39ba eagerly uploads all 270 graphs before cache
# sizing and uses its default 64 MiB VRAM headroom (no --memory-limit override).

FLARE_BIN="${FLARE_BIN:-flare}"
CORE_DIR="${CORE_DIR:?Set CORE_DIR=/path/to/gb202-tp3-...}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15016}"
PREFIX_CACHE="${PREFIX_CACHE:-12G}"
EMBEDDING_STORAGE="${EMBEDDING_STORAGE:-ram}"
CONFIG="${CONFIG:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ARGS=(
  run "$CORE_DIR"
  --gpus 0,1,2
  --host "$HOST"
  --port "$PORT"
  --served-model-name DeepSeek-V4.1-Flash
  --prefix-cache-memory "$PREFIX_CACHE"
  --mtp-draft-tokens 5
  --mtp-adaptive-verification
  --mtp-max-verification-token-budget 64
  --mtp-adaptive-verification-alpha 1.0
  --scheduler-policy balanced
  --embedding-table-storage "$EMBEDDING_STORAGE"
)

[ -n "$CONFIG" ] && ARGS+=(--config "$CONFIG")

# shellcheck disable=SC2086
exec env CUDA_DEVICE_MAX_CONNECTIONS=32 "$FLARE_BIN" "${ARGS[@]}" $EXTRA_ARGS
