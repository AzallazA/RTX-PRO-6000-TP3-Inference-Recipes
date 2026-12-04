#!/bin/bash
# Serve the Experimental Full NVFP4 Stock-Weight DeepSeek-V4.1-Flash-1017 TP2 package (2026-12-04)
# on 2x RTX PRO 6000 Blackwell 96 GB (SM120).
#
# Default HOT=251 build serves 1,135,872 live KV tokens (8,874 KV pages, 1.9 GiB) and 269 shared
# snapshot slots with disk-backed FP8 Engram + 32 GiB row cache + lookahead prefetch (~157 GiB host
# RAM used / ~94 GiB free on a 256 GB host), STACK_LIMIT=128 B, HEADROOM_MIB=64, and 8x12 MiB lazy
# speculative graph cache slots (preventing non-BRRR cuGraphInstantiateWithFlags OOM at C=4..8).
#
# CLI options:
#   --dry-run / --print-cmd   Print resolved env + exact `flare run` command and exit 0 (CPU-only)
#   --plan                    Pass --dry-run to `flare run` (prints GPU memory plan, KV tokens, snapshots)
#   --alias <NAME>            Override --served-model-name (default: DeepSeek-V4.1-Flash)
#   --                        Forward remaining arguments verbatim to `flare run`
#
# Environment overrides:
#   FLARE / FLARE_BIN         Path to the flare binary (default: ./flare/flare or flare-cli/target/release/flare)
#   PACKAGE / P               Model name, name@version, or package directory (default: ds41-1017-engram-fp8)
#   CONFIG                    Optional Flare config.toml (--config)
#   PUBLISHER_KEYS            Optional publisher-keys JSON (--publisher-keys, for locally signed dev packages)
#   GPUS                      2 GPUs in rank order (default: 0,1)
#   HOST / PORT               Bind address & port (default: 127.0.0.1 / 15015)
#   ENGRAM                    disk (default: both FP8 Engram tables on NVMe + 32GiB row cache + lookahead prefetch;
#                                   fits 256 GB host RAM cleanly with 92.4 GiB cold experts)
#                             one  (layer 1 in RAM + layer 14 on NVMe; requires >= 256-320 GB host RAM)
#                             ram  (both tables in host RAM; requires >= 384 GB host RAM)
#   ENGRAM_CACHE              Row-cache size for ENGRAM=disk|one (default: 32GiB)
#   ENGRAM_PREFETCH           1 (default) = graph-driven advisory lookahead prefetch; 0 = disabled
#   PREFETCH_WORKERS          Lookahead prefetch workers (default: 2)
#   PREFIX_CACHE              Host prefix cache memory (default: 8G)
#   DRAFTS                    DSpark draft tokens, must match export (default: 5)
#   BUDGET                    Max verification token budget per step (default: 32)
#   ALPHA                     Adaptive-verification alpha (default: 1.0)
#   SCHEDULER                 interactive (default) | balanced | throughput
#   TTFT_ORDER                shortest (default) | oldest | empty
#   TAIL_MERGE                --scheduler-prefill-tail-merge (default: true)
#   PREFILL_MERGE             FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS (default: 512)
#   STACK_LIMIT               FLARE_CUDA_STACK_LIMIT bytes/thread (default: 128; floor 128 B for MoEDynamicKernelSilu)
#   HEADROOM_MIB              FLARE_ENGINE_HEADROOM_MIB in MiB (default: 64)
#   LAZY_SPEC_SLOTS           FLARE_LAZY_SPEC_CACHE_SLOTS (default: 8)
#   LAZY_SPEC_SLOT_CAP_MIB    FLARE_LAZY_SPEC_SLOT_CAP_MIB in MiB (default: 12; non-BRRR spec graphs are ~8-10 MiB each)
#   FAST                      1 (default) = FLARE_ENGRAM_PRIVATE_TABLES=1 FLARE_FAST_EXIT=1; 0 = off
set -euo pipefail

PRINT_CMD=0
FLARE_PLAN=0
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash}
PASS_ARGS=()

while (( $# > 0 )); do
  case "$1" in
    --dry-run|--print-cmd) PRINT_CMD=1; shift ;;
    --plan) FLARE_PLAN=1; shift ;;
    --alias)
      (( $# >= 2 )) || { echo "error: --alias requires a model name" >&2; exit 2; }
      SERVED_MODEL_NAME="$2"; shift 2 ;;
    --alias=*) SERVED_MODEL_NAME="${1#*=}"; shift ;;
    --) shift; PASS_ARGS+=("$@"); break ;;
    -h|--help)
      sed -n '2,43p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) PASS_ARGS+=("$1"); shift ;;
  esac
done

DEFAULT_BIN="./flare/flare"
[ -x "$DEFAULT_BIN" ] || DEFAULT_BIN="flare-cli/target/release/flare"
BIN=${FLARE:-${FLARE_BIN:-$DEFAULT_BIN}}
PACKAGE=${PACKAGE:-${P:-ds41-1017-engram-fp8}}
CFG=${CONFIG:-}
PUB_KEYS=${PUBLISHER_KEYS:-}

if [ "$PRINT_CMD" != 1 ]; then
  [ -x "$BIN" ] || { echo "error: flare binary not executable: $BIN (set FLARE=/path/to/flare)" >&2; exit 2; }
fi
[ -z "$CFG" ] || [ -f "$CFG" ] || { echo "error: CONFIG file not found: $CFG" >&2; exit 2; }
[ -z "$PUB_KEYS" ] || [ -f "$PUB_KEYS" ] || { echo "error: PUBLISHER_KEYS file not found: $PUB_KEYS" >&2; exit 2; }

GPUS=${GPUS:-0,1}
WORLD=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
if [ "$WORLD" -ne 2 ]; then
  echo "error: TP2 serve requires exactly 2 GPUs in GPUS (got GPUS=$GPUS -> world=$WORLD)" >&2
  exit 2
fi

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-15015}
ENGRAM=${ENGRAM:-disk}
ENGRAM_CACHE=${ENGRAM_CACHE:-32GiB}
ENGRAM_PREFETCH=${ENGRAM_PREFETCH:-1}
PREFETCH_WORKERS=${PREFETCH_WORKERS:-2}
PREFIX_CACHE=${PREFIX_CACHE:-8G}
DRAFTS=${DRAFTS:-5}
BUDGET=${BUDGET:-32}
ALPHA=${ALPHA:-1.0}
SCHEDULER=${SCHEDULER:-interactive}
TTFT_ORDER=${TTFT_ORDER:-shortest}
TAIL_MERGE=${TAIL_MERGE:-true}
PREFILL_MERGE=${PREFILL_MERGE:-512}
STACK_LIMIT=${STACK_LIMIT:-128}
HEADROOM_MIB=${HEADROOM_MIB:-64}
LAZY_SPEC_SLOTS=${LAZY_SPEC_SLOTS:-8}
LAZY_SPEC_SLOT_CAP_MIB=${LAZY_SPEC_SLOT_CAP_MIB:-12}
FAST=${FAST:-1}

ENV_ARGS=(-u CUDA_VISIBLE_DEVICES)
if [ "$FAST" = 1 ]; then
  ENV_ARGS+=(FLARE_ENGRAM_PRIVATE_TABLES=1 FLARE_FAST_EXIT=1)
fi
ENV_ARGS+=(
  "FLARE_CUDA_STACK_LIMIT=$STACK_LIMIT"
  "FLARE_ENGINE_HEADROOM_MIB=$HEADROOM_MIB"
  "FLARE_LAZY_SPEC_CACHE_SLOTS=$LAZY_SPEC_SLOTS"
  "FLARE_LAZY_SPEC_SLOT_CAP_MIB=$LAZY_SPEC_SLOT_CAP_MIB"
)
[ -n "$PREFILL_MERGE" ] && ENV_ARGS+=("FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS=$PREFILL_MERGE")
if [ "$ENGRAM" != "ram" ] && [ "$ENGRAM_PREFETCH" = 1 ]; then
  ENV_ARGS+=("FLARE_ENGRAM_PREFETCH_WORKERS=$PREFETCH_WORKERS")
fi

CMD=(
  "$BIN" run "$PACKAGE"
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --prefix-cache-memory "$PREFIX_CACHE"
  --mtp-draft-tokens "$DRAFTS"
  --mtp-adaptive-verification
  --mtp-max-verification-token-budget "$BUDGET"
  --mtp-adaptive-verification-alpha "$ALPHA"
  --scheduler-policy "$SCHEDULER"
  --scheduler-prefill-tail-merge "$TAIL_MERGE"
)
[ -n "$CFG" ] && CMD+=(--config "$CFG")
[ -n "$PUB_KEYS" ] && CMD+=(--publisher-keys "$PUB_KEYS")
[ -n "$TTFT_ORDER" ] && CMD+=(--scheduler-ttft-order "$TTFT_ORDER")

case "$ENGRAM" in
  disk)
    CMD+=(--embedding-table-storage disk --embedding-table-cache-size "$ENGRAM_CACHE")
    [ "$ENGRAM_PREFETCH" = 0 ] && CMD+=(--no-embedding-table-prefetch)
    ;;
  one)
    CMD+=(--embedding-table-storage disk --embedding-table-ram-tables 1 --embedding-table-cache-size "$ENGRAM_CACHE")
    [ "$ENGRAM_PREFETCH" = 0 ] && CMD+=(--no-embedding-table-prefetch)
    ;;
  ram)
    CMD+=(--embedding-table-storage ram)
    ;;
  *)
    echo "error: ENGRAM must be disk, one, or ram (got '$ENGRAM')" >&2
    exit 2 ;;
esac

[ "$FLARE_PLAN" = 1 ] && CMD+=(--dry-run)
(( ${#PASS_ARGS[@]} > 0 )) && CMD+=("${PASS_ARGS[@]}")

if [ "$PRINT_CMD" = 1 ]; then
  echo "=== DS41 Full NVFP4 Stock-Weight TP2 Experimental Serve (dry-run) ==="
  printf 'exec /usr/bin/env'
  printf ' %q' "${ENV_ARGS[@]}" "${CMD[@]}"
  echo
  exit 0
fi

exec /usr/bin/env "${ENV_ARGS[@]}" "${CMD[@]}"
