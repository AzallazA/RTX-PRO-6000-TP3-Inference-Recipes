#!/usr/bin/env bash
# Serve Wave 12.1 DeepSeek-V4.1-Flash-1214 Native MXFP4 (Non-F2, 9.16M static all-VRAM KV, TP=3, DCP=3).
# Runtime draft depth switching without re-export: set DRAFTS=7 (headline) or DRAFTS=5 (1:1 baseline).
# Pure CLI flags — zero custom FLARE_* / B12X_* tuning environment variables.
#
# Usage:
#   CORE_PATH=<CORE_PATH> ./scripts/serve-nonf2.sh              # default: DRAFTS=7
#   CORE_PATH=<CORE_PATH> DRAFTS=5 ./scripts/serve-nonf2.sh     # switch to 5-draft mode
set -euo pipefail

FLARE="${FLARE:-flare}"
CORE_PATH="${CORE_PATH:?Set CORE_PATH=<CORE_PATH> (path to exported Wave 12.1 Non-F2 gb202-tp3 core)}"
GPUS="${GPUS:-0,1,2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-15015}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash}"
PREFIX_CACHE="${PREFIX_CACHE:-12G}"
DRAFTS="${DRAFTS:-7}"
ALPHA="${ALPHA:-1.0}"
SCHEDULER="${SCHEDULER:-interactive}"
HEADROOM_MIB="${HEADROOM_MIB:-16}"
KV_EXTEND="${KV_EXTEND:-off}"
ENGRAM_RAM="${ENGRAM_RAM:-1}"
ENGRAM_CACHE="${ENGRAM_CACHE:-32GiB}"
ENGRAM_COMPACT="${ENGRAM_COMPACT:-0}"

# Strip legacy tuning env vars from caller environment.
unset CUDA_VISIBLE_DEVICES FLARE_ENGINE_HEADROOM_MIB
unset FLARE_SM120_F2_HOT_R1_JSON FLARE_SM120_F2_HOT_R1_COUNT
unset FLARE_SM120_MOE_MATERIALIZED_F2_PREFILL FLARE_SM120_MOE_MATERIALIZED_F2_OUT_MODE
unset FLARE_SM120_MOE_MATERIALIZED_F2_LUT_MODE FLARE_SM120_MOE_MATERIALIZED_F2_HALF_WINDOW
unset FLARE_SM120_MOE_F2_P2_GROUP_N FLARE_SM120_MOE_F2_P2_PRUNE_K1_SYNC FLARE_SM120_MOE_MATERIALIZED_F2_MIN_M
unset B12X_F2_PREFILL_DYNAMIC_TASKS B12X_F2_W13_SM_RESERVE

STORAGE=()
case "$ENGRAM_RAM" in
  1) STORAGE=(--embedding-table-storage ram) ;;
  0) STORAGE=(--embedding-table-storage disk --embedding-table-cache-size "$ENGRAM_CACHE") ;;
  *) echo "ENGRAM_RAM must be 1 or 0 (got: $ENGRAM_RAM)" >&2; exit 2 ;;
esac
[ "$ENGRAM_COMPACT" = "1" ] && STORAGE+=(--engram-compact-224b)

EXTRA=()
[ -n "$HEADROOM_MIB" ] && EXTRA+=(--memory-limit "-${HEADROOM_MIB}M")
[ -n "${CONFIG_PATH:-}" ] && EXTRA+=(--config "$CONFIG_PATH")
[ -n "${PUBLISHER_KEYS:-}" ] && EXTRA+=(--publisher-keys "$PUBLISHER_KEYS")
[ -n "${APPROVE_KEY:-}" ] && EXTRA+=(--dangerously-approve-key "$APPROVE_KEY")
[ -n "${ACCEPT_PUBLISHER:-}" ] && EXTRA+=(--dangerously-accept-publisher "$ACCEPT_PUBLISHER")

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

exec "$FLARE" run "$CORE_PATH" \
  --gpus "$GPUS" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --kv-cache-extend "$KV_EXTEND" \
  --prefix-cache-memory "$PREFIX_CACHE" \
  --mtp-draft-tokens "$DRAFTS" \
  --mtp-adaptive-verification-alpha "$ALPHA" \
  --scheduler-policy "$SCHEDULER" \
  "${EXTRA[@]}" \
  "${STORAGE[@]}" \
  "$@"
