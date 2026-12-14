#!/bin/bash
# Export DeepSeek-V4.1-Flash (1214 or 1017) TP=3 using the Wave 45.3 clean upstream-aligned stack
# on 3x RTX PRO 6000 Blackwell 96 GB (SM120).
#
# Pure CLI + typed DeepSeek41TP3Policy export (zero recipe/b12x env vars):
#   - Pure-GPU zero-ABI Triton HostRowGather enabled automatically for standalone SM120 TP=3 resident exports
#   - Native CuTe DSL persistent W4A8 megakernels
#   - Canonical LCM resident MXFP4 lossless CSF (csf_32x2_v1) weight sharing
#   - Works drop-in on both deepseek-ai/DeepSeek-V4.1-Flash-1214 and deepseek-ai/DeepSeek-V4.1-Flash-1017
#
# Required env vars:
#   CKPT          Path to local checkpoint directory (e.g. /path/to/DeepSeek-V4.1-Flash-1214)
#
# Optional env vars:
#   STACK_ROOT    Root containing flare-core/, flashinfer/, hyperflare-recipes/, pyoverlay/, b12x-overlay/ (default: $PWD)
#   VENV          Python venv path (default: $STACK_ROOT/.venv)
#   GPUS          GPU list (default: 0,1,2)
#   PREFILL       Prefill chunk size, multiple of 768 (default: 18432)
#   MAXC          Max concurrency (default: 16)
#   DRAFTS        MTP / DSpark draft tokens (default: 5)
#   SPEC_BUDGET   Speculative graph budget (default: 64)
#   REPO_ID       Target identifier for local export organization (default: wave45/DeepSeek-V4.1-Flash-1214-tp3)
#   CONFIG        Optional flare config.toml (use [paths] core_cache / export_staging to export onto a secondary NVMe)
#   REUSE_WEIGHTS 1 to reuse cached weights when re-exporting same checkpoint (default: 0)
set -euo pipefail

MODE="run"
EXTRA_ARGS=()
HAS_EXPLICIT_REPO_ID=0
HAS_EXPLICIT_SPEC_BUDGET=0
HAS_EXPLICIT_PACKED_PREFILL=0
HAS_EXPLICIT_REUSE_WEIGHTS=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) MODE="dry-run" ;;
    --repo-id|--repo-id=*) HAS_EXPLICIT_REPO_ID=1; EXTRA_ARGS+=("$arg") ;;
    --speculative-graph-budget|--speculative-graph-budget=*) HAS_EXPLICIT_SPEC_BUDGET=1; EXTRA_ARGS+=("$arg") ;;
    --packed-prefill|--no-packed-prefill) HAS_EXPLICIT_PACKED_PREFILL=1; EXTRA_ARGS+=("$arg") ;;
    --reuse-weights) HAS_EXPLICIT_REUSE_WEIGHTS=1; EXTRA_ARGS+=("$arg") ;;
    -h|--help) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

STACK_ROOT=${STACK_ROOT:-$PWD}
HELIOPAUSE_OVERLAY=${HELIOPAUSE_OVERLAY:-$STACK_ROOT/pyoverlay}
FLARE_CORE=${FLARE_CORE:-$STACK_ROOT/flare-core}
B12X_OVERLAY=${B12X_OVERLAY:-$STACK_ROOT/b12x-overlay}
FLASHINFER_ROOT=${FLASHINFER_ROOT:-$STACK_ROOT/flashinfer}
RECIPES_DIR=${RECIPES_DIR:-$STACK_ROOT/hyperflare-recipes}
FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$STACK_ROOT/.fi-cache-export}
VENV=${VENV:-$STACK_ROOT/.venv}
IGNITION_PYTHON=${IGNITION_PYTHON:-$VENV/bin/python}

if [ "$MODE" = "dry-run" ]; then
  CKPT=${CKPT:-deepseek-v4.1-flash}
else
  : "${CKPT:?set CKPT to your local DeepSeek-V4.1-Flash-1214 (or 1017) checkpoint directory}"
fi

GPUS=${GPUS:-0,1,2}
WORLD=$(tr ',' '\n' <<< "$GPUS" | grep -c . || true)
[ "$WORLD" -eq 3 ] || { echo "error: TP3 export requires exactly 3 GPUs (got GPUS=$GPUS)" >&2; exit 2; }

PREFILL=${PREFILL:-18432}
if [[ "$PREFILL" =~ ^[0-9]+$ ]] && (( PREFILL % 768 != 0 )); then
  echo "error: row-sharded TP3 prefill requires PREFILL to be a multiple of 768 (got $PREFILL)" >&2
  exit 2
fi

[ -x "$IGNITION_PYTHON" ] || { echo "error: IGNITION_PYTHON not executable: $IGNITION_PYTHON" >&2; exit 2; }
[ -d "$FLARE_CORE/ignition" ] || { echo "error: missing flare-core/ignition under $FLARE_CORE" >&2; exit 2; }
[ -d "$RECIPES_DIR/hyperflare_recipes" ] || { echo "error: missing hyperflare_recipes under $RECIPES_DIR" >&2; exit 2; }
[ -d "$B12X_OVERLAY/b12x" ] || { echo "error: missing b12x overlay under $B12X_OVERLAY/b12x" >&2; exit 2; }
[ -d "$FLASHINFER_ROOT/flashinfer/data/csrc" ] && [ -d "$FLASHINFER_ROOT/flashinfer/data/include" ] || {
  echo "error: missing flashinfer/data/{csrc,include} symlinks under $FLASHINFER_ROOT (see EXPORT.md Step 3)" >&2
  exit 2
}

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ -d "$CUDA_HOME/bin" ]; then
  case ":${PATH:-}:" in
    *":$CUDA_HOME/bin:"*) ;;
    *) export PATH="$CUDA_HOME/bin${PATH:+:$PATH}" ;;
  esac
fi

export TRITON_LIBDEVICE_PATH="${TRITON_LIBDEVICE_PATH:-$CUDA_HOME/nvvm/libdevice/libdevice.10.bc}"
export PYTHONPATH="$RECIPES_DIR:$B12X_OVERLAY:$HELIOPAUSE_OVERLAY:$FLASHINFER_ROOT:$FLARE_CORE${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_WORKSPACE_BASE="$FLASHINFER_WORKSPACE_BASE"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:2}"

REPO_ID=${REPO_ID:-wave45/DeepSeek-V4.1-Flash-1214-tp3}
MAXC=${MAXC:-16}
DRAFTS=${DRAFTS:-5}
DRAFT_HEAD_QUANT=${DRAFT_HEAD_QUANT:-nvfp4}
SPEC_BUDGET=${SPEC_BUDGET:-64}
PACKED_PREFILL=${PACKED_PREFILL:-1}
REUSE_WEIGHTS=${REUSE_WEIGHTS:-0}

DRAFT_HEAD_FLAG=()
case "$DRAFT_HEAD_QUANT" in
  nvfp4|mxfp8) DRAFT_HEAD_FLAG=(--draft-head-quantization "$DRAFT_HEAD_QUANT") ;;
  ""|none|bf16) ;;
  *) echo "error: invalid DRAFT_HEAD_QUANT=$DRAFT_HEAD_QUANT" >&2; exit 2 ;;
esac

CMD=(
  "$IGNITION_PYTHON" -m hyperflare_recipes.cli export "$CKPT"
  --gpus "$GPUS"
  --max-concurrency "$MAXC"
  --prefill-chunk-size "$PREFILL"
  --mtp-draft-tokens "$DRAFTS"
  "${DRAFT_HEAD_FLAG[@]}"
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --row-shard-prefill
  --row-shard-attention
  --verbose
)
[ "$HAS_EXPLICIT_REPO_ID" -eq 0 ] && CMD+=(--repo-id "$REPO_ID")
[ "$HAS_EXPLICIT_SPEC_BUDGET" -eq 0 ] && [ -n "$SPEC_BUDGET" ] && CMD+=(--speculative-graph-budget "$SPEC_BUDGET")
[ "$HAS_EXPLICIT_PACKED_PREFILL" -eq 0 ] && [ "$PACKED_PREFILL" = 1 ] && CMD+=(--packed-prefill)
[ "$HAS_EXPLICIT_REUSE_WEIGHTS" -eq 0 ] && [ "$REUSE_WEIGHTS" = 1 ] && CMD+=(--reuse-weights)
[ -n "${COMPILE_WORKERS:-}" ] && CMD+=(--compile-workers "$COMPILE_WORKERS")
[ -n "${CONFIG:-}" ] && CMD+=(--config "$CONFIG")
[ -n "${STEERING:-}" ] && CMD+=(--steering-sidecar "$STEERING")
(( ${#EXTRA_ARGS[@]} > 0 )) && CMD+=("${EXTRA_ARGS[@]}")

if [ "$MODE" = "dry-run" ]; then
  echo "=== Wave 45.3 TP3 Export Dry-Run ==="
  printf ' %q' "${CMD[@]}"
  echo
  exit 0
fi

exec "${CMD[@]}"
