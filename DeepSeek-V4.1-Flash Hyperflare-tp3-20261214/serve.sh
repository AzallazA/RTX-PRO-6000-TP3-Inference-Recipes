#!/bin/bash
# Serve the Wave 45.3 DeepSeek-V4.1-Flash (1214 or 1017) TP=3 core on 3x RTX PRO 6000 Blackwell (SM120).
# Pure upstream CLI flags — zero custom FLARE_* / B12X_* tuning env vars required.
#
# Environment variables:
#   FLARE           Path to flare binary (default: ./flare-core/flare-cli/target/release/flare or flare in PATH)
#   PACKAGE         Path to exported TP=3 core directory (required if not passed via P=...)
#   ENGRAM_RAM      1 (default) = both FP8 Engram tables in host RAM (~189 GiB; ~218 GiB total RAM @ PREFIX_CACHE=12G)
#                   0 = serve both Engram tables from NVMe disk through ENGRAM_CACHE (default 32GiB)
#   ENGRAM_PREFETCH 1 (default) = graph-driven disk lookahead prefetch; 0 = --no-embedding-table-prefetch
#   PREFIX_CACHE    Host RAM for reusable prompt KV (default: 12G)
#   KV_COMP         --lossless-kv-compression (off|cpu|gpu; default empty = off)
#   BUDGET          Max verification rows per step (default: 64)
#   DRAFTS          DSpark drafts (default: 5; must match export)
#   ALPHA           Adaptive-verification alpha (default: 1.0)
#   SCHEDULER       Scheduler policy (default: interactive; use balanced for stock upstream flare)
#   TTFT_ORDER      Interactive overdue priority (default: shortest; set empty for stock upstream flare)
#   TAIL_MERGE      --scheduler-prefill-tail-merge (default: true; set empty for stock upstream flare)
#   PREFILL_MERGE   --scheduler-prefill-merge-min-rows (default: 512; set empty for stock upstream flare)
#   HEADROOM_MIB    GPU memory reserve via --memory-limit -<N>M (default: 16)
#   CONFIG          Optional flare config.toml (passed via --config)
#   GPUS, PORT, HOST  defaults: 0,1,2 / 15015 / 127.0.0.1
#
# Usage:
#   FLARE=/path/to/flare PACKAGE=/path/to/gb202-tp3-... ./serve.sh [--dry-run]
set -euo pipefail

if (( $# > 1 )) || { (( $# == 1 )) && [[ $1 != --dry-run ]]; }; then
  echo "usage: ${0##*/} [--dry-run]" >&2
  exit 2
fi

FLARE=${FLARE:-$(command -v flare || echo ./flare-core/flare-cli/target/release/flare)}
PACKAGE=${P:-${PACKAGE:?set PACKAGE to your exported gb202-tp3-... core directory}}
PREFIX_CACHE=${PCM:-${PREFIX_CACHE:-12G}}
DRAFTS=${K:-${DRAFTS:-5}}
SCHEDULER=${SCHED:-${SCHEDULER:-interactive}}
TAIL_MERGE=${TAILMERGE:-${TAIL_MERGE:-true}}

STORAGE=() EXTRA=()
case "${ENGRAM_RAM:-1}" in
  1) STORAGE=(--embedding-table-storage ram) ;;
  0) STORAGE=(--embedding-table-storage disk --embedding-table-cache-size "${ENGRAM_CACHE:-32GiB}") ;;
  *) echo "ENGRAM_RAM must be 1 or 0" >&2; exit 2 ;;
esac
[ "${ENGRAM_PREFETCH:-1}" = 0 ] && STORAGE+=(--no-embedding-table-prefetch)

HM=${HEADROOM_MIB-16}
PM=${PREFILL_MERGE-512}
TO=${TTFT_ORDER-shortest}
[ -n "$HM" ] && EXTRA+=(--memory-limit "-${HM}M")
[ -n "$PM" ] && EXTRA+=(--scheduler-prefill-merge-min-rows "$PM")
[ -n "$TO" ] && EXTRA+=(--scheduler-ttft-order "$TO")
[ -n "$TAIL_MERGE" ] && EXTRA+=(--scheduler-prefill-tail-merge "$TAIL_MERGE")
[ -n "${CONFIG:-}" ] && EXTRA+=(--config "$CONFIG")

if [ -n "${KV_COMP:-}" ]; then
  case "$KV_COMP" in
    off|cpu|gpu) EXTRA+=(--lossless-kv-compression "$KV_COMP") ;;
    *) echo "KV_COMP must be off, cpu, or gpu" >&2; exit 2 ;;
  esac
fi

exec "$FLARE" run "$PACKAGE" \
  --gpus "${GPUS:-0,1,2}" \
  --port "${PORT:-15015}" \
  --host "${HOST:-127.0.0.1}" \
  --served-model-name "${MODEL_NAME:-DeepSeek-V4.1-Flash}" \
  --prefix-cache-memory "$PREFIX_CACHE" \
  --mtp-draft-tokens "$DRAFTS" \
  --mtp-adaptive-verification \
  --mtp-max-verification-token-budget "${BUDGET:-64}" \
  --mtp-adaptive-verification-alpha "${ALPHA:-1.0}" \
  --scheduler-policy "$SCHEDULER" \
  "${EXTRA[@]}" "${STORAGE[@]}" "$@"
