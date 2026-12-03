#!/bin/bash
# Serve the Wave 23 DeepSeek-V4.1-Flash-1017 EXL3 3-bit TP2 package (2026-12-02) on 2x RTX PRO 6000 Blackwell 96 GB.
#
# A single WARMIND 1.3 DUO package (gb202-tp2-202612030039) natively serves BOTH:
#   - default (unsteered, bit-exact uint16 bypass): core_parameters.steering_scale = 0.0 (or omitted)
#   - warmind (WARMIND 1.3 DUO steered):            core_parameters.steering_scale = 1.0 (any value in [0.0, 1.0])
#
# Reuses the prebuilt Wave 23 `flare` binary from AzallazA/hyperflare-inference @ v0.5.0-tp3-20261202 unmodified.
# Default HOT=330 build serves 2,723,328 live KV tokens (21,276 pages, 4.6 GiB total) and 644 shared snapshot slots
# at STACK_LIMIT=144 B (largest registered kernel stack 136 B) and HEADROOM_MIB=16 MiB.
#
# CLI options:
#   --steering <default|warmind|duo>   Select served-model alias / WARMIND DUO convenience mode (default: default)
#   --alias <NAME>                     Override --served-model-name (default: DeepSeek-V4.1-Flash, or
#                                      DeepSeek-V4.1-Flash-WARMIND when --steering warmind)
#   --steering-keys <PATH>             File of API keys gating nonzero steering_scale (FLARE_STEERING_API_KEYS_FILE)
#   --gateway                          Also launch WARMIND adaptive gateway on HOST:(PORT+1) -> HOST:PORT
#                                      (requires WARMIND_GW_SCRIPT=/path/to/WARMIND/serve/warmind_gateway.py)
#   --dry-run / --print-cmd            Print resolved env + exact `flare run` command and exit 0 (CPU-only, zero GPU touch)
#   --plan                             Pass --dry-run to `flare run` (prints GPU memory plan, KV tokens, and snapshot slots)
#   --                                 Forward remaining arguments verbatim to `flare run`
#
# Environment overrides:
#   FLARE / FLARE_BIN    Path to the v0.5.0-tp3-20261202 flare binary (default: flare-cli/target/release/flare)
#   PACKAGE / P          Model name, name@version, or package path (default: DeepSeek-V4.1-Flash-1017-EXL3-3bpw)
#   CONFIG               Optional Flare config.toml (--config; unset = Flare default ~/.config/flare/config.toml)
#   GPUS                 2 GPUs in rank order (default: 0,1)
#   HOST / PORT          HTTP bind address & port (default: 127.0.0.1 / 15015; loopback unless behind TLS/auth)
#   ENGRAM               ram (default: both int4 Engram tables in host RAM, ~151 GiB RSS, ~42.2s cold / ~39.2-40.2s warm boot)
#                        one (layer 1 in RAM, layer 14 on NVMe + ENGRAM_CACHE row cache + #566/#70 lookahead prefetch,
#                             ~110 GiB RSS, ~35.2s boot, verified 0.979 consistency / 0 miss / 0 prefetch errors)
#                        disk (both tables on NVMe + ENGRAM_CACHE row cache + #566/#70 lookahead prefetch, ~64 GiB RSS)
#   ENGRAM_CACHE         Row-cache size for ENGRAM=one|disk (default: 4GiB)
#   ENGRAM_PREFETCH      1 (default) = graph-driven advisory lookahead prefetch (#566+#70); 0 = --no-embedding-table-prefetch
#   PREFETCH_WORKERS     Advisory lookahead prefetch workers for ENGRAM=one|disk (FLARE_ENGRAM_PREFETCH_WORKERS; default: 2)
#   ENGRAM_WORKERS       Optional disk workers per embedding table (--embedding-table-workers, e.g. 1, 2, 4)
#   READ_AHEAD           Optional legacy CPU pre-chunk Engram read-ahead (FLARE_ENGRAM_READ_AHEAD; empty = core default)
#   PREFIX_CACHE         Host RAM for reusable prompt KV (default: 8G)
#   DRAFTS               DSpark draft tokens, must match export (default: 5)
#   BUDGET               Max verification rows per step (default: 32)
#   ALPHA                Adaptive-verification alpha scalar or schedule (default: 0.8)
#   SCHEDULER            Scheduler policy: interactive (default) | balanced | throughput
#   TTFT_ORDER           Overdue request order: shortest (default) | oldest | empty (omit)
#   TAIL_MERGE           --scheduler-prefill-tail-merge (default: true)
#   PREFILL_MERGE        FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS (default: 512; empty = off)
#   STACK_LIMIT          FLARE_CUDA_STACK_LIMIT bytes/thread (default: 144; exact floor 136 B from exl3_moe_kernel_pb)
#   HEADROOM_MIB         FLARE_ENGINE_HEADROOM_MIB in MiB (default: 16)
#   FAST                 1 (default) = FLARE_ENGRAM_PRIVATE_TABLES=1 FLARE_FAST_EXIT=1; 0 = off
#   STEERING_MODE        default | warmind | duo (same as --steering)
#   SERVED_MODEL_NAME    Override --served-model-name (same as --alias)
#   STEERING_KEYS_FILE   Path to steering API keys file (same as --steering-keys)
#   WARMIND_GATEWAY      1 = launch warmind_gateway.py on WARMIND_PORT (default PORT+1) -> HOST:PORT
#   WARMIND_PY           Python executable for WARMIND gateway (default: python3)
#   WARMIND_GW_SCRIPT    Path to jcartu/WARMIND/serve/warmind_gateway.py (required when --gateway is used)
#   WARMIND_GW_LOG       Log file for background WARMIND gateway (default: ./warmind-gateway.log)
set -euo pipefail

PRINT_CMD=0
FLARE_PLAN=0
STEERING_MODE=${STEERING_MODE:-default}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-}
STEERING_KEYS_FILE=${STEERING_KEYS_FILE:-}
WARMIND_GATEWAY=${WARMIND_GATEWAY:-0}
PASS_ARGS=()

while (( $# > 0 )); do
  case "$1" in
    --dry-run|--print-cmd)
      PRINT_CMD=1; shift ;;
    --plan)
      FLARE_PLAN=1; shift ;;
    --gateway)
      WARMIND_GATEWAY=1; shift ;;
    --steering)
      (( $# >= 2 )) || { echo "error: --steering requires a value (default|warmind|duo)" >&2; exit 2; }
      STEERING_MODE="$2"; shift 2 ;;
    --steering=*)
      STEERING_MODE="${1#*=}"; shift ;;
    --alias)
      (( $# >= 2 )) || { echo "error: --alias requires a model name" >&2; exit 2; }
      SERVED_MODEL_NAME="$2"; shift 2 ;;
    --alias=*)
      SERVED_MODEL_NAME="${1#*=}"; shift ;;
    --steering-keys)
      (( $# >= 2 )) || { echo "error: --steering-keys requires a file path" >&2; exit 2; }
      STEERING_KEYS_FILE="$2"; shift 2 ;;
    --steering-keys=*)
      STEERING_KEYS_FILE="${1#*=}"; shift ;;
    --)
      shift; PASS_ARGS+=("$@"); break ;;
    -h|--help)
      sed -n '2,55p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      PASS_ARGS+=("$1"); shift ;;
  esac
done

# ---- Resolve binary, optional config, and package ----
BIN=${FLARE:-${FLARE_BIN:-flare-cli/target/release/flare}}
CFG=${CONFIG:-}
PACKAGE=${PACKAGE:-${P:-DeepSeek-V4.1-Flash-1017-EXL3-3bpw}}

if [ "$PRINT_CMD" != 1 ]; then
  [ -x "$BIN" ] || { echo "error: flare binary not executable: $BIN (set FLARE=/path/to/flare)" >&2; exit 2; }
fi
if [ -n "$CFG" ] && [ ! -f "$CFG" ]; then
  echo "error: CONFIG file not found: $CFG" >&2; exit 2
fi

# ---- GPUs, Host, Port ----
GPUS=${GPUS:-0,1}
WORLD=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
if [ "$WORLD" -ne 2 ]; then
  echo "error: TP2 serve requires exactly 2 GPUs in GPUS (got GPUS=$GPUS -> world=$WORLD)" >&2; exit 2
fi
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-15015}

# ---- WARMIND 1.3 DUO mode & served-model alias ----
case "$STEERING_MODE" in
  default|duo)
    DEFAULT_ALIAS="DeepSeek-V4.1-Flash"
    STEERING_NOTE="single WARMIND 1.3 DUO core: default steering_scale=0.0 (bit-exact uint16 bypass), per-request core_parameters.steering_scale in [0.0, 1.0]"
    ;;
  warmind)
    DEFAULT_ALIAS="DeepSeek-V4.1-Flash-WARMIND"
    STEERING_NOTE="single WARMIND 1.3 DUO core with WARMIND alias (clients pass core_parameters.steering_scale=1.0, or use --gateway for warmind/warmind-auto/stock aliases)"
    ;;
  *)
    echo "error: --steering / STEERING_MODE must be default, warmind, or duo (got $STEERING_MODE)" >&2; exit 2 ;;
esac
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-$DEFAULT_ALIAS}

# ---- Runtime environment & Engram storage ----
ENV=()
STORAGE=()
EXTRA=()

PW=${PREFETCH_WORKERS-2}
case "${ENGRAM:-ram}" in
  ram)
    STORAGE=(--embedding-table-storage ram)
    ;;
  one)
    ENV+=(FLARE_ENGRAM_RAM_LAYERS=0)
    [ -n "$PW" ] && [ "${ENGRAM_PREFETCH:-1}" != 0 ] && ENV+=("FLARE_ENGRAM_PREFETCH_WORKERS=$PW")
    STORAGE=(--embedding-table-storage disk --embedding-table-cache-size "${ENGRAM_CACHE:-4GiB}")
    ;;
  disk)
    [ -n "$PW" ] && [ "${ENGRAM_PREFETCH:-1}" != 0 ] && ENV+=("FLARE_ENGRAM_PREFETCH_WORKERS=$PW")
    STORAGE=(--embedding-table-storage disk --embedding-table-cache-size "${ENGRAM_CACHE:-4GiB}")
    ;;
  *)
    echo "error: ENGRAM must be ram, one, or disk (got ${ENGRAM:-})" >&2; exit 2 ;;
esac

[ "${ENGRAM_PREFETCH:-1}" = 0 ] && STORAGE+=(--no-embedding-table-prefetch)
[ -n "${ENGRAM_WORKERS:-}" ] && STORAGE+=(--embedding-table-workers "$ENGRAM_WORKERS")

if [ "${FAST:-1}" = 1 ]; then
  ENV+=(FLARE_ENGRAM_PRIVATE_TABLES=1 FLARE_FAST_EXIT=1)
fi

SL=${STACK_LIMIT-144}
HM=${HEADROOM_MIB-16}
PM=${PREFILL_MERGE-512}
TO=${TTFT_ORDER-shortest}
RA=${READ_AHEAD-}
[ -n "$SL" ] && ENV+=("FLARE_CUDA_STACK_LIMIT=$SL")
[ -n "$HM" ] && ENV+=("FLARE_ENGINE_HEADROOM_MIB=$HM")
[ -n "$PM" ] && ENV+=("FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS=$PM")
[ -n "$RA" ] && ENV+=("FLARE_ENGRAM_READ_AHEAD=$RA")
[ -n "$TO" ] && EXTRA+=(--scheduler-ttft-order "$TO")
[ -n "$CFG" ] && EXTRA+=(--config "$CFG")
[ "$FLARE_PLAN" = 1 ] && EXTRA+=(--dry-run)

if [ -n "$STEERING_KEYS_FILE" ]; then
  [ -r "$STEERING_KEYS_FILE" ] || { echo "error: STEERING_KEYS_FILE is not readable: $STEERING_KEYS_FILE" >&2; exit 2; }
  ENV+=("FLARE_STEERING_API_KEYS_FILE=$STEERING_KEYS_FILE")
fi

# ---- Exact Wave 23 `flare run` command ----
CMD=(
  "$BIN" run "$PACKAGE"
  --gpus "$GPUS"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --prefix-cache-memory "${PREFIX_CACHE:-8G}"
  --mtp-draft-tokens "${DRAFTS:-5}"
  --mtp-adaptive-verification
  --mtp-max-verification-token-budget "${BUDGET:-32}"
  --mtp-adaptive-verification-alpha "${ALPHA:-0.8}"
  --scheduler-policy "${SCHEDULER:-interactive}"
  --scheduler-prefill-tail-merge "${TAIL_MERGE:-true}"
  "${EXTRA[@]}"
  "${STORAGE[@]}"
)
if (( ${#PASS_ARGS[@]} > 0 )); then
  CMD+=("${PASS_ARGS[@]}")
fi

WARMIND_HOST=${WARMIND_HOST:-$HOST}
WARMIND_PORT=${WARMIND_PORT:-$((PORT + 1))}
WARMIND_PY=${WARMIND_PY:-python3}
WARMIND_GW_SCRIPT=${WARMIND_GW_SCRIPT:-}
WARMIND_GW_LOG=${WARMIND_GW_LOG:-./warmind-gateway.log}

if [ "$PRINT_CMD" = 1 ]; then
  echo "=== DS41 EXL3 TP2 Wave 23 Serve Configuration (--dry-run / --print-cmd) ==="
  echo "  package:       $PACKAGE"
  echo "  config:        ${CFG:-<Flare default>}"
  echo "  binary:        $BIN"
  echo "  gpus:          $GPUS (TP=2)"
  echo "  endpoint:      http://$HOST:$PORT  (served-model-name=$SERVED_MODEL_NAME)"
  echo "  engram:        ${ENGRAM:-ram} (prefetch=${ENGRAM_PREFETCH:-1}, prefetch_workers=${PW:-<core>}, cache=${ENGRAM_CACHE:-4GiB}, read_ahead=${RA:-<core>})"
  echo "  steering:      mode=$STEERING_MODE — $STEERING_NOTE"
  echo "  stack/headrm:  STACK_LIMIT=${SL:-<core>} B | HEADROOM_MIB=${HM:-<core>} MiB"
  printf '  env:           %s\n' "${ENV[*]}"
  printf '  cmd:          '
  printf ' %q' "${CMD[@]}"
  echo
  if [ "$WARMIND_GATEWAY" = 1 ]; then
    printf '  gateway_cmd:   %q %q --host %q --port %q --upstream-url %q\n' \
      "$WARMIND_PY" "${WARMIND_GW_SCRIPT:-/path/to/WARMIND/serve/warmind_gateway.py}" \
      "$WARMIND_HOST" "$WARMIND_PORT" "http://$HOST:$PORT"
    echo "  gateway_log:   $WARMIND_GW_LOG"
  fi
  exit 0
fi

if [ "$WARMIND_GATEWAY" = 1 ] && [ "$FLARE_PLAN" != 1 ]; then
  if [ -z "$WARMIND_GW_SCRIPT" ] || [ ! -f "$WARMIND_GW_SCRIPT" ]; then
    echo "error: --gateway requires WARMIND_GW_SCRIPT=/path/to/WARMIND/serve/warmind_gateway.py (from jcartu/WARMIND)" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$WARMIND_GW_LOG")"
  nohup "$WARMIND_PY" "$WARMIND_GW_SCRIPT" \
    --host "$WARMIND_HOST" --port "$WARMIND_PORT" \
    --upstream-url "http://$HOST:$PORT" \
    > "$WARMIND_GW_LOG" 2>&1 < /dev/null &
  echo "Started WARMIND adaptive gateway on http://$WARMIND_HOST:$WARMIND_PORT -> http://$HOST:$PORT (pid=$!, log=$WARMIND_GW_LOG)" >&2
fi

ENV_CMD=(
  /usr/bin/env
  -u CUDA_VISIBLE_DEVICES
  -u FLARE_ENGRAM_RAM_TABLES
  -u FLARE_ENGRAM_RAM_LAYERS
  -u FLARE_ENGRAM_PREFETCH_WORKERS
  -u FLARE_ENGRAM_READ_AHEAD
  -u FLARE_ENGRAM_PRIVATE_TABLES
  -u FLARE_FAST_EXIT
  -u FLARE_CUDA_STACK_LIMIT
  -u FLARE_ENGINE_HEADROOM_MIB
  -u FLARE_SCHEDULER_PREFILL_MERGE_MIN_ROWS
  -u FLARE_STEERING_API_KEYS_FILE
  "${ENV[@]}"
)

exec "${ENV_CMD[@]}" "${CMD[@]}"
