#!/bin/bash
# Experimental Study Export: Full NVFP4 Stock-Weight DeepSeek-V4.1-Flash-1017 at TP2 (C=8)
# on 2x RTX PRO 6000 Blackwell 96 GB (SM120) — 2026-12-04.
#
# Uses stock NVFP4 weights (no EXL3 re-quantization) + static VMM-aligned global hot-expert
# residency (HOT=251 avg/layer across PARK=0-39 -> 93.88% route coverage in VRAM, 6.12% cold
# tail in pinned host RAM) + TP2 row-sharded 15,360-token prefill + WARMIND 1.3 DUO steering.
#
# Modes:
#   --dry-run   CPU-only check: print resolved paths, env switches, and exact export argv, then exit 0.
#
# Required environment variables:
#   CKPT                 Path to stock NVFP4 DeepSeek-V4.1-Flash-1017 checkpoint (config.json + safetensors)
#
# Optional environment variables:
#   FLARE_CORE           Path to AzallazA/hyperflare-inference checkout (default: ./flare-core)
#   RECIPES_DIR          Path to patched hyperflare-recipes checkout (default: ./hyperflare-recipes)
#   B12X_OVERLAY         Path to b12x overlay directory from AzallazA/flashinfer (default: ./b12x-overlay)
#   FLASHINFER_ROOT      Optional path to AzallazA/flashinfer checkout (default: ./flashinfer if present)
#   HELIOPAUSE_OVERLAY   Optional directory containing flare_heliopause .so (if built outside venv)
#   IGNITION_PYTHON      Python executable with Ignition + PyTorch + FlashInfer (default: $FLARE_CORE/.venv/bin/python)
#   CONFIG               Optional Flare config.toml (recommended for isolated TP2 caches)
#   COUNTS               Expert-order directory (default: <this-dir>/expert-order)
#   STEERING             Optional WARMIND steering sidecar (.safetensors; unset = unsteered-only package)
#   GPUS                 2 GPUs in rank order (default: 0,1)
#   MAXC                 Max concurrency (default: 8)
#   DRAFTS               DSpark draft tokens (default: 5)
#   PREFILL              Prefill chunk size, multiple of 512 on TP2 (default: 15360)
#   PARK                 Host-parked MoE layers (default: 0-39)
#   HOT                  Target avg hot experts/layer in VRAM at serve time (default: 251 -> ~1.14M KV; 247 -> ~2.7M KV)
#   EXPORT_HOT           Temporary on-device hot count during tuning/compile (default: 120 for cold tune; set 200 on cached re-runs)
#   GLOBAL_HOT_BUDGET    1 (default) = global route-weighted hot-expert DP budget across PARK layers
#   STACK_LIMIT          FLARE_CUDA_STACK_LIMIT in bytes/thread (default: 128; floor 128 B from MoEDynamicKernelSilu)
#   HEADROOM_MIB         FLARE_ENGINE_HEADROOM_MIB in MiB (default: 16 during export; serve defaults to 64)
#   COMPILE_WORKERS      Forward compiler worker cap (default: 3)
#   IMAGE_CONCURRENCY    Vision concurrency (default: 1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="run"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) MODE="dry-run" ;;
    -h|--help)
      sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

FLARE_CORE=${FLARE_CORE:-$PWD/flare-core}
RECIPES_DIR=${RECIPES_DIR:-$PWD/hyperflare-recipes}
B12X_OVERLAY=${B12X_OVERLAY:-$PWD/b12x-overlay}
FLASHINFER_ROOT=${FLASHINFER_ROOT:-$PWD/flashinfer}
HELIOPAUSE_OVERLAY=${HELIOPAUSE_OVERLAY:-}
IGNITION_PYTHON=${IGNITION_PYTHON:-$FLARE_CORE/.venv/bin/python}
CONFIG=${CONFIG:-}
CKPT=${CKPT:-}
COUNTS=${COUNTS:-$SCRIPT_DIR/expert-order}
STEERING=${STEERING:-}
TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$PWD/.ext-build-tp2-nvfp4}

GPUS=${GPUS:-0,1}
WORLD=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
if [ "$WORLD" -ne 2 ]; then
  echo "error: TP2 stock NVFP4 export requires exactly 2 GPUs in GPUS (got GPUS=$GPUS -> world=$WORLD)" >&2
  exit 2
fi

if [ "$MODE" != "dry-run" ]; then
  [ -n "$CKPT" ] && [ -f "$CKPT/config.json" ] || { echo "error: set CKPT=/path/to/DeepSeek-V4.1-Flash-1017 (missing config.json)" >&2; exit 2; }
  [ -x "$IGNITION_PYTHON" ] || { echo "error: missing IGNITION_PYTHON: $IGNITION_PYTHON" >&2; exit 2; }
  [ -d "$FLARE_CORE" ] || { echo "error: missing FLARE_CORE: $FLARE_CORE" >&2; exit 2; }
  [ -d "$RECIPES_DIR" ] || { echo "error: missing RECIPES_DIR: $RECIPES_DIR" >&2; exit 2; }
  [ -d "$B12X_OVERLAY" ] || { echo "error: missing B12X_OVERLAY: $B12X_OVERLAY" >&2; exit 2; }
  [ -d "$COUNTS" ] || { echo "error: missing expert-order COUNTS dir: $COUNTS" >&2; exit 2; }
  if [ -n "$CONFIG" ] && [ ! -f "$CONFIG" ]; then
    echo "error: CONFIG file not found: $CONFIG" >&2; exit 2
  fi
  if [ -n "$STEERING" ] && [ ! -f "$STEERING" ]; then
    echo "error: STEERING file not found: $STEERING" >&2; exit 2
  fi
fi

if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
  CUDA_HOME=/usr/local/cuda
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
case ":${PATH:-}:" in
  *":$CUDA_HOME/bin:"*) ;;
  *) export PATH="$CUDA_HOME/bin${PATH:+:$PATH}" ;;
esac

# Clean out any TP3-only BRRR / H24 / EXL3 env vars from caller shell.
unset FLARE_DS41_EXL3 FLARE_DS41_MLA_H24 FLARE_DS41_MLA_H24_PREFILL FLARE_DS41_MLA_H24_C1_CW32
unset FLARE_DS41_BRRR_LAYERS FLARE_DS41_BRRR_DRAFT FLARE_DS41_BRRR_CKPT FLARE_DS41_BRRR_ALL_RESIDENT
unset FLARE_DS41_ROUTE_COUNTS FLARE_DEBUG_SERVE_SERVER_JSON FLARE_DS41_DEBUG_KV_PAGES FLARE_DS41_INDEX_ROW_SPLIT_CHECK
unset B12X_MHC_PREFILL_FUSE_PROJ B12X_DSA_FUSED_SELF_RESET

MAXC=${MAXC:-8}
DRAFTS=${DRAFTS:-5}
PREFILL=${PREFILL:-15360}
PARK=${PARK:-0-39}
HOT=${HOT:-251}
EXPORT_HOT=${EXPORT_HOT:-120}
GLOBAL_HOT_BUDGET=${GLOBAL_HOT_BUDGET:-1}
HEADROOM_MIB=${HEADROOM_MIB:-16}
STACK_LIMIT=${STACK_LIMIT:-128}
IMAGE_CONCURRENCY=${IMAGE_CONCURRENCY:-1}
COMPILE_WORKERS=${COMPILE_WORKERS:-3}

case "$PREFILL" in
  15360)
    DEFAULT_PREFILL_GRAPHS="128,256,512,1024,1536,2048,3072,4096,6144,8192,9216,12288,15360"
    DEFAULT_SKIP_SUFFIX="15360"
    ;;
  12288)
    DEFAULT_PREFILL_GRAPHS="128,256,512,1024,1536,3072,4608,6144,7680,9216,12288"
    DEFAULT_SKIP_SUFFIX="12288"
    ;;
  *)
    DEFAULT_PREFILL_GRAPHS=""
    DEFAULT_SKIP_SUFFIX="$PREFILL"
    ;;
esac

PY_PARTS=("$B12X_OVERLAY")
[ -n "$HELIOPAUSE_OVERLAY" ] && PY_PARTS+=("$HELIOPAUSE_OVERLAY")
[ -d "$FLASHINFER_ROOT" ] && PY_PARTS+=("$FLASHINFER_ROOT")
PY_PARTS+=("$FLARE_CORE" "$RECIPES_DIR")
JOINED_PY=$(IFS=:; echo "${PY_PARTS[*]}")
export PYTHONPATH="$JOINED_PY${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TORCH_EXTENSIONS_DIR
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0a}"
export MAX_JOBS="${MAX_JOBS:-4}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG-:4096:2}"

# Stock NVFP4 TP2 expert parking (VMM-aligned MixedRegion global hot budget + CSF scales)
export FLARE_DS41_TP3_GRAPH_GIB=1
export FLARE_DS41_HOST_EXPERT_LAYERS="$PARK"
export FLARE_DS41_HOT_EXPERTS="$HOT"
export FLARE_DS41_GLOBAL_HOT_BUDGET="$GLOBAL_HOT_BUDGET"
export FLARE_DS41_MERGED_BANK=1
export FLARE_DS41_EXPERT_COUNTS_DIR="$COUNTS"
[ -n "$EXPORT_HOT" ] && export FLARE_DS41_EXPORT_HOT="$EXPORT_HOT"

# TP2 attention / WO / MLA / memory savings (WOA_SINGLE drops unread tiled WO-A: -688 MiB/GPU)
export FLARE_DS41_EXL3_WOA_SINGLE="${WOA_SINGLE:-1}"
export FLARE_DS41_ZERO_REP_ATTENTION=1
export FLARE_DS41_WEIGHT_PREPACK=1
export FLARE_DS41_MLA_DECODE_SPLITS="${MLA_SPLITS:-9:10,18:5,23:4,31:3,47:2,94:1}"
export FLARE_DS41_PREFILL_SKIP_SUFFIX="${SKIP_SUFFIX-$DEFAULT_SKIP_SUFFIX}"
[ -n "${PREFILL_GRAPHS-$DEFAULT_PREFILL_GRAPHS}" ] && export FLARE_DS41_PREFILL_GRAPHS="${PREFILL_GRAPHS-$DEFAULT_PREFILL_GRAPHS}"
export FLARE_DS41_INDEX_ROW_SPLIT=""
export FLARE_DS41_ROW_SHARD_INDEX_OVERLAP=1
export FLARE_DS41_PHASED_WG_L1_19=1
export FLARE_DS41_ASYM_WG_DMA=1
export FLARE_DS41_INDEXER_QUERY_ROWS=3072
export FLARE_DS41_MOE_RESERVE_SMS=0
export FLARE_DS41_A16_QKV=0
export FLARE_FLAT_MEMORY_POOL=1
export FLARE_EXPORT_LIBRARY_SCRATCH=1
export FLARE_EXPORT_SHARE_COMPUTED_OPERANDS=1
export FLARE_TUNE_SCRATCH_TOLERANCE=0.05
export FLARE_TUNE_SCRATCH_MIN_SAVING_MIB=16
export FLARE_ENGINE_HEADROOM_MIB="$HEADROOM_MIB"
export FLARE_CUDA_STACK_LIMIT="$STACK_LIMIT"

# Host-parked embeddings, vision, Markov, Engram & VRAM reclaim
export FLARE_DS41_EMBED_HOST=1
export FLARE_DS41_EMBED_ROWS=1
export FLARE_DS41_VRAM_RECLAIM=1
export FLARE_DS41_VISION_HOST=1
export FLARE_DS41_VISION_STAGE=1
export FLARE_DS41_VISION_ARENA_HOST=1
export FLARE_DS41_MARKOV_EMBED_HOST=1
export FLARE_DS41_MARKOV_STAGE_ROWS=1
export FLARE_DS41_ENGRAM_STAGING_HOST=1
export FLARE_DS41_ENGRAM_PROJECTION_GATHER=1
export FLARE_DS41_ENGRAM_FULL_PROJECTION=1
export FLARE_DS41_ENGRAM_CHUNK_ROWS=768
export FLARE_DS41_SHARE_ENGRAM_RESIDUAL=1
export FLARE_DS41_ENGRAM_NO_READINESS_BARRIER=1
export FLARE_DS41_ENGRAM_LOCAL_LOOKUP=1
export FLARE_DS41_ENGRAM_SIDE_LAYERS="${ENGRAM_SIDE:-14}"
export FLARE_DS41_ENGRAM_SIDE_SPLIT="${ENGRAM_SIDE_SPLIT:-1}"
export FLARE_DS41_INDEX_SIDE_STREAM=1
export FLARE_DS41_CONTEXT_SIDE_STREAM=1
export FLARE_DS41_INDEX_SIDE_PREFILL=1
export FLARE_DS41_ADMISSION_HISTOGRAM_HOST=1
export FLARE_DS41_KV_RANK_MAJOR_OUT=1
export FLARE_DS41_VOCAB_FUSED_SUMMARY=1
export FLARE_DS41_FUSE_WINDOW_WRITER=1
export FLARE_DS41_MMA_PAD_ONCE=1
export FLARE_DS41_GLUE_PASS2=1
export FLARE_DS41_ROTARY_ONCE=1
export FLARE_DS41_ROTARY_ONCE_PREFILL=1
export FLARE_DS41_PIN_SMALL_QPROJ=1
export FLARE_DS41_PIN_MID_QKV_NORM=1
export FLARE_DS41_LOGPROB_SINGLE_EXCHANGE=1

# Proven lossless non-BRRR switches (PREFILL_SHARED_HIGH_PRIO=0, PARALLEL_INDEX_WEIGHT=0)
export B12X_PCIE_TP2_PLAIN_REMOTE_PUSH="${B12X_PCIE_TP2_PLAIN_REMOTE_PUSH:-0}"
export B12X_PCIE_DMA_MEMOP_SYNC=1
export B12X_PCIE_TWOSHOT_PULL=1
export B12X_PCIE_DCP_GATHER_PULL=1
export B12X_MHC_PDL=1
export B12X_SM120_DSMEM_SPLIT=1
export B12X_MLA_PREFILL_PDL=1
export B12X_PCIE_DMA_COPY_MAX_GRID=128
export B12X_PCIE_ONESHOT_BLOCK_LIMIT=24
export B12X_PCIE_ONESHOT_WIDE_EXEMPT_PACKS=262144
export B12X_CSF_ALLOW_SHARED_EXCEPTIONS=0
export B12X_CSF_PREFILL_MIN_GROUPS_PER_TASK=8
export B12X_DSA_INDEXER_MIN_KEYS_PER_CTA=512
export B12X_DSA_HIER_MERGE_SPLIT2=1
export B12X_DSA_HIER_PREFILTER=1
export B12X_DSA_STRAGGLER_BALANCE=1
export B12X_DSA_HIER_MERGE_P1_SPLITS=4
export B12X_MLA_REG_MERGE_MAX_CHUNKS=4
export B12X_MLA_REG_MERGE_LARGE_M_MIN_M=19
export B12X_MLA_REG_MERGE_LARGE_M_MAX_CHUNKS=5
export B12X_MLA_PREFILL_SWA32_PIPE=1
export B12X_SWIGLU_MXFP8_THREADS=128
export B12X_W4A8_P1_GROUP_N=12
export B12X_W4A8_HOIST_SHIFTS=1
export B12X_MOE_ALLOW_TRITON_PLANNER_LARGE_M=1
export B12X_MOE_W4A8_PREFILL_CSF_INLINE=0
export B12X_MHC_POST_YNORM_CLUSTER4_MAX_M=47
export B12X_MHC_POST_YNORM_CLUSTER2_MAX_M=48
export B12X_NVFP4_TC_GEMV_MAX_ROWS=32
export B12X_DENSE_GEMM_ENGRAM_M32_POLICY=1
export B12X_DENSE_GEMM_BK64_FORCE_UNROLL=1

export FLARE_DS41_COMPACT_ONESHOT=1
export FLARE_DS41_ENGRAM_PROJ_STREAM_DUAL=1
export FLARE_DS41_KV_SPLIT_GATHER=0
export FLARE_DS41_MLA_FUSE_MXFP8_WO=1
export FLARE_DS41_HOST_EMBED_MAX_CTAS=128
export FLARE_DS41_QKVA_TILE_M=32
export FLARE_DS41_QB_TILE_N=128
export FLARE_DS41_A16_QB=0
export FLARE_DS41_ENGRAM_LOW_PRIO=1
export FLARE_DS41_ENGRAM_PREFILL_CHUNK_ROWS=6144
export FLARE_DS41_WG_SCRATCH_VIEWS=1
export FLARE_DS41_DEFER_CR_MLP1=512
export FLARE_DS41_FUSE_INDEX_K_QUANT=1
export FLARE_DS41_ENGRAM_VIEWS3_K6144=1
export FLARE_DS41_COMP_VIEWS3=1
export FLARE_DS41_HOST_EMBED_CPU_DMA=1
export FLARE_DS41_ENGRAM_FUSED_LAYOUT=1
export FLARE_DS41_ENGRAM_FUSED_MIX4=0
export FLARE_DS41_DSA_EARLY_MIN_MQ_ROWS=16
export FLARE_DS41_DSA_PERSISTENT_MERGE_STATE=1
export FLARE_DS41_MARKOV_BATCHED_OPT=1
export FLARE_DS41_ENGRAM_COLLECTIVE_TOKENS=256
export FLARE_DS41_MLA_DRAFT_SINGLE_SPLIT_MIN_ROWS=60
export FLARE_DS41_SPLIT_WO_WAIT=1
export FLARE_DS41_PACE_CR_MLP1=1
export FLARE_DS41_PREFILL_SHARED_HIGH_PRIO=0
export FLARE_DS41_ENGRAM_SINGLE_CHUNK_DECODE=1
export FLARE_DS41_PARALLEL_INDEX_WEIGHT=0
export FLARE_DS41_FUSE_INDEX_LATENT_CACHE=1
export FLARE_DS41_OVERLAP_HOST_EMBED=1

if [ -n "$STEERING" ]; then
  export FLARE_DS41_STEERING_PLAIN_IDENTITY=1
fi

ARGV=(
  "$IGNITION_PYTHON" -m hyperflare_recipes.cli export "${CKPT:-<CKPT>}"
  --gpus 0,1
  --max-concurrency "$MAXC"
  --prefill-chunk-size "$PREFILL"
  --mtp-draft-tokens "$DRAFTS"
  --mtp-only
  --draft-head-quantization nvfp4
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --row-shard-prefill
  --row-shard-attention
  --image-concurrency "$IMAGE_CONCURRENCY"
  --compile-workers "$COMPILE_WORKERS"
  --verbose
)
[ -n "$CONFIG" ] && ARGV+=(--config "$CONFIG")
[ -n "$STEERING" ] && ARGV+=(--steering-sidecar "$STEERING")
(( ${#EXTRA_ARGS[@]} > 0 )) && ARGV+=("${EXTRA_ARGS[@]}")

echo "=== DS41 Full NVFP4 Stock-Weight TP2 Experimental Export ==="
echo "  GPUS=$GPUS (TP=2) | MAXC=$MAXC | PREFILL=$PREFILL | DRAFTS=$DRAFTS"
echo "  PARK=$PARK | HOT=$HOT (EXPORT_HOT=$EXPORT_HOT) | GLOBAL_HOT_BUDGET=$GLOBAL_HOT_BUDGET"
echo "  STACK_LIMIT=$STACK_LIMIT B | HEADROOM_MIB=$HEADROOM_MIB MiB | WOA_SINGLE=${WOA_SINGLE:-1}"
echo "  COUNTS=$COUNTS | CONFIG=${CONFIG:-<flare default>}"
echo "  STEERING=${STEERING:-<none>}"

if [ "$MODE" = "dry-run" ]; then
  printf 'ARGV: CUDA_VISIBLE_DEVICES=%q' "$GPUS"
  printf ' %q' "${ARGV[@]}"
  echo
  exit 0
fi

cd "$RECIPES_DIR"
exec /usr/bin/env CUDA_VISIBLE_DEVICES="$GPUS" "${ARGV[@]}"
