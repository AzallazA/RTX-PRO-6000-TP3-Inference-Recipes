#!/bin/bash
# Export the DeepSeek-V4.1-Flash-1017 EXL3 3-bit TP2 Wave 23 (2026-12-02) package on 2x RTX PRO 6000 Blackwell 96 GB.
#
# Stack (unified with TP3 Wave 23 — zero separate binary or FlashInfer fork needed!):
#   - Runtime / Ignition: AzallazA/hyperflare-inference @ v0.5.0-tp3-20261202 (77e58539, reused unmodified;
#                         `uv sync --locked --extra prepare` inside flare-core)
#   - Kernels (b12x):     AzallazA/flashinfer @ tp3-20261202 (784435d1, reused unmodified via B12X_OVERLAY)
#   - Recipes / EXL3:     local-inference-lab/hyperflare-recipes @ 39c157a4 +
#                         tp3-patches/hyperflare-recipes-tp2-exl3-20261202.patch
#                         (or TP3 Wave 23 @ 406c7c51 + tp3-patches/hyperflare-recipes-tp2-exl3-20261202-delta.patch)
# See EXPORT.md steps 2-5 for the complete setup workflow.
#
# The defaults reproduce the qualified Wave 23 TP2 package gb202-tp2-202612030039 (2,723,328 live KV tokens, 644 shared
# snapshot slots, HOT=330 with PARK=2-4,6-39 & GLOBAL_HOT_BUDGET=1 -> 334.25 avg hot experts across 40 layers, 99.766%
# route coverage, PREFILL=15360, SKIP_SUFFIX=15360, MAXC=8, DRAFTS=5, PREFILL_GROUPS=1, SCRATCH_ROWS=4096, WOA_SINGLE=1,
# COMPACT_ONESHOT=1, MLA_FUSE_MXFP8_WO=1, WG_SCRATCH_VIEWS=1, DEFER_CR_MLP1=kv512, STACK_LIMIT=144, HEADROOM_MIB=16)
# except the optional WARMIND 1.3 DUO steering sidecar, passed via STEERING=.
#
# Key environment overrides:
#   CKPT                 Diffbot EXL3 3-bit pack directory (required; directory name becomes the model name)
#   B12X_OVERLAY         b12x overlay directory containing b12x_tree symlink and b12x/__init__.py shim from
#                        AzallazA/flashinfer @ tp3-20261202 (required while TWOSHOT=1 or GATHER_PULL=1; see EXPORT.md)
#   IGNITION_PYTHON      Python binary from flare-core/.venv (default: $FLARE_CORE/.venv/bin/python or .venv/bin/python)
#   FLARE_CORE           Path to AzallazA/hyperflare-inference @ v0.5.0-tp3-20261202 checkout (optional; added to PYTHONPATH)
#   HELIOPAUSE_OVERLAY   Optional directory containing flare_heliopause package if not installed in IGNITION_PYTHON venv
#   RECIPES_DIR          Patched hyperflare-recipes checkout (optional; added to PYTHONPATH and used by --plan-only)
#   COUNTS               Expert route-count directory (default: expert-order/ next to this script)
#   CONFIG               Optional Flare config file (--config; unset = Flare's default ~/.config/flare/config.toml)
#   GPUS                 Exactly 2 GPU indices in rank order (default: 0,1; masked via CUDA_VISIBLE_DEVICES)
#   STEERING             WARMIND steering sidecar (.safetensors, layers 4-36; single WARMIND 1.3 DUO package serving both
#                        bit-exact unsteered scale=0.0 and steered scale in (0, 1.0]; unset = unsteered-only package)
#   STEERING_PLAIN_ID    1 (default) = with STEERING, tune under the checkpoint's plain identity; 0 = sidecar-keyed identity
#   PREFILL              Prefill chunk size, multiple of 512 on TP2 when ROW_SHARD_PREFILL=1 (default: 15360)
#   SKIP_SUFFIX          Encoder-only prefill twin capacities (default: 15360 at PREFILL=15360; empty = off)
#   PREFILL_GRAPHS       Comma list of prefill capacities
#                        (default at 15360: 128,256,512,1024,1536,2048,3072,4096,6144,8192,9216,12288,15360)
#   MAXC                 Max concurrent request slots (default: 8)
#   DRAFTS               DSpark draft tokens (default: 5; serve with the same DRAFTS in serve.sh)
#   HOT                  Average hot experts per parked layer (default: 330 -> 334.25 avg across 40 layers, 99.766% cov,
#                        2,723,328 live KV tokens / 644 shared snapshots; lower HOT to 325/320 for ~4.0M-5.4M+ KV)
#   PARK                 Parked MoE layers (default: 2-4,6-39 = 37 parked layers, keeping L0/L1/L5 all-resident 384)
#   GLOBAL_HOT_BUDGET    1 (default) = global VMM 2 MiB granule-aligned route-weighted hot allocation across PARK layers
#   EXPORT_HOT           VRAM hot rows mapped during export tuning only (default: 240; frees ~15.5 GiB during b12x tuning
#                        while preserving the exact VMM-DP HOT=330 layout in the exported package)
#   PREFILL_GROUPS       EXL3 prefill group-kernel groups (default: 1; saves ~184 MiB pool0 vs 2)
#   PREFILL_SCRATCH_ROWS EXL3 prefill decode-once routes per pass (default: 4096)
#   PREFILL_COLD_SIDE    1 (default) = run cold parked prefill on side stream beside decode-once hot kernels (MOE_PREFILL=do)
#   WOA_SINGLE           1 (default) = drop unread tile-major WO-A copy (-688 MiB/GPU at TP2; do not disable)
#   ZERO_REP_ATTENTION   1 (default) = zero-replication encoder attention weight gather (-2,380 MiB/GPU)
#   ROW_SHARD_PREFILL    1 (default) = --row-shard-prefill (requires PREFILL % 512 == 0 on TP2)
#   ROW_SHARD_ATTENTION  1 (default) = --row-shard-attention (requires ROW_SHARD_PREFILL=1)
#   MOE_RESERVE_SMS      SMs reserved on overlapped encoder MoE layers (default: 0 with B12X_PCIE_DMA_MEMOP_SYNC=1)
#   B12X_PCIE_DMA_MEMOP_SYNC  1 (default) = CUDA Graph Node-12 hardware stream-memop sync for PCIe DMA collectives
#   COMPACT_ONESHOT      1 (default) = compact oneshot PCIe collective path (FLARE_DS41_COMPACT_ONESHOT)
#   MLA_FUSE_MXFP8_WO    1 (default) = fused inv-RoPE MXFP8 MLA output omitting unused BF16 scratch (FLARE_DS41_MLA_FUSE_MXFP8_WO)
#   WG_SCRATCH_VIEWS     1 (default) = Wave 23 weight-gather DMA scratch views (FLARE_DS41_WG_SCRATCH_VIEWS)
#   DEFER_CR_MLP1        kv512 (default) = Wave 23 scoped KV DMA deferral without MLA pool0 bump (FLARE_DS41_DEFER_CR_MLP1)
#   ENGRAM_LOW_PRIO      1 (default) = lower Engram projection stream priority to prevent decode stalls
#   ENGRAM_PROJ_STREAM_DUAL 1 (default) = dual-stream Engram projection overlap (FLARE_DS41_ENGRAM_PROJ_STREAM_DUAL)
#   ENGRAM_PREFILL_CHUNK_ROWS 3072 (default) = Wave 23 Engram prefill chunk rows (FLARE_DS41_ENGRAM_PREFILL_CHUNK_ROWS)
#   HOST_EMBED_MAX_CTAS  128 (default) = host embedding gather CTA cap (FLARE_DS41_HOST_EMBED_MAX_CTAS)
#   QKVA_TILE_M / QB_TILE_N / A16_QB  32 / 128 / 0 (default) = Wave 23 SM120-gated DenseGemm tile overrides
#   KV_SPLIT_GATHER      0 (default) = disable split KV gather (FLARE_DS41_KV_SPLIT_GATHER)
#   MHC_PREFILL_FUSE_PROJ / MLA_PREFILL_SWA32_PIPE  0 / 0 (default) = Wave 23 SM120-gated prefill toggles
#   PCIE_DMA_COPY_MAX_GRID 128 (default) = PCIe DMA CopyLaunch max grid (B12X_PCIE_DMA_COPY_MAX_GRID)
#   MLA_SPLITS           TP2 H32 1-wave MLA decode split schedule (default: 9:10,18:5,23:4,31:3,47:2,94:1)
#   HEADROOM_MIB         GPU engine headroom in MiB (default: 16; FLARE_ENGINE_HEADROOM_MIB)
#   STACK_LIMIT          CUDA per-thread stack limit in bytes (default: 144; exact floor 136 B from exl3_moe_kernel_pb)
#   IMAGE_CONCURRENCY    --image-concurrency N (default: 1; saves 120 MiB/GPU vision arena; empty = recipe default)
#   COMPILE_WORKERS      --compile-workers N (default: 3)
#   MINI8                1 = 8-layer EXL3 mini checkpoint (sets FLARE_DS41_MINI=1, PARK=2-7, STEERING="", ENGRAM_SIDE="")
#   FLARE_EXPORT_TUNE_ONLY=1  warm the shared b12x tuning cache only without writing a package
#
# Modes:
#   --dry-run            print resolved environment + exact export command and exit 0 (CPU-only, zero GPU touch)
#   --plan-only          run CPU-only EXL3 plan check (tp3-tools/ds41_exl3_plan_check.py) with CUDA_VISIBLE_DEVICES=""
set -euo pipefail

MODE="run"
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) MODE="dry-run" ;;
    --plan-only) MODE="plan-only" ;;
    -h|--help)
      sed -n '2,76p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

HERE=$(dirname "$(readlink -f "$0")")
: "${CKPT:?set CKPT to the Diffbot EXL3 3-bit pack directory}"

# ---- Resolve Python, recipes, and expert-order paths ----
if [ -z "${IGNITION_PYTHON:-}" ]; then
  if [ -n "${FLARE_CORE:-}" ] && [ -x "$FLARE_CORE/.venv/bin/python" ]; then
    IGNITION_PYTHON="$FLARE_CORE/.venv/bin/python"
  elif [ -x .venv/bin/python ]; then
    IGNITION_PYTHON=".venv/bin/python"
  else
    IGNITION_PYTHON="$(command -v python3 || true)"
  fi
fi

MINI8=${MINI8:-0}
if [ "$MINI8" = 1 ]; then
  DEFAULT_PARK="2-7"
  DEFAULT_ENGRAM_SIDE=""
else
  DEFAULT_PARK="2-4,6-39"
  DEFAULT_ENGRAM_SIDE="14"
fi

COUNTS=${COUNTS:-$HERE/expert-order}
STEERING=${STEERING-}
STEERING_PLAIN_ID=${STEERING_PLAIN_ID:-1}
TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${RECIPES_DIR:-$PWD}/.exl3-ext}

# ---- Sanity checks (CPU-only) ----
GPUS=${GPUS:-0,1}
WORLD=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
if [ "$WORLD" -ne 2 ]; then
  echo "error: TP2 export requires exactly 2 GPUs in GPUS (got GPUS=$GPUS -> world=$WORLD)" >&2
  exit 2
fi
[ -x "${IGNITION_PYTHON:-}" ] || { echo "error: IGNITION_PYTHON not executable: ${IGNITION_PYTHON:-<unset>}" >&2; exit 2; }
[ -d "$COUNTS" ] || { echo "error: missing expert-order dir: $COUNTS" >&2; exit 2; }
[ -f "$CKPT/config.json" ] || { echo "error: missing checkpoint config.json: $CKPT/config.json" >&2; exit 2; }
python3 -I -c "import json,sys; q=json.load(open(sys.argv[1]))['quantization_config']; sys.exit(q.get('quant_method') != 'exl3')" \
  "$CKPT/config.json" || { echo "error: $CKPT is not an EXL3 pack" >&2; exit 2; }
if [ -n "$STEERING" ] && [ ! -f "$STEERING" ]; then
  echo "error: STEERING sidecar not found: $STEERING" >&2; exit 2
fi
if [ -n "${CONFIG:-}" ] && [ ! -f "$CONFIG" ]; then
  echo "error: CONFIG file not found: $CONFIG" >&2; exit 2
fi

# Refuse MXFP4-only BRRR, TP3-only H24, and debug-serve-only env vars.
for v in $(compgen -e | grep -E '^FLARE_DS41_BRRR' || true); do
  echo "refusing: $v is set (BRRR is MXFP4-only, not EXL3)" >&2; exit 2
done
for v in $(compgen -e | grep -E '^FLARE_DS41_MLA_H24' || true); do
  echo "refusing: $v is set (MLA_H24 is TP3 24-head only; TP2 is 32-head H32)" >&2; exit 2
done
for v in FLARE_DS41_ROUTE_COUNTS FLARE_DS41_EXL3_ROUTE_CAPTURE FLARE_DEBUG_SERVE_SERVER_JSON FLARE_DS41_DEBUG_KV_PAGES FLARE_DS41_INDEX_ROW_SPLIT_CHECK; do
  [ -n "${!v:-}" ] && { echo "refusing: $v is set (debug-serve only, never export with it)" >&2; exit 2; }
done

# Ensure CUDA_HOME / nvcc >= 13.1 for SM120 (sm_120a) extension builds.
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
  CUDA_HOME=/usr/local/cuda
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ -d "$CUDA_HOME/bin" ]; then
  case ":${PATH:-}:" in
    *":$CUDA_HOME/bin:"*) ;;
    *) export PATH="$CUDA_HOME/bin${PATH:+:$PATH}" ;;
  esac
fi
if [ "$MODE" = "run" ]; then
  NVCC_BIN=$(command -v nvcc || true)
  [ -n "$NVCC_BIN" ] || { echo "error: nvcc not found (need CUDA >= 13.1 in CUDA_HOME/bin)" >&2; exit 1; }
  NVCC_VER=$("$NVCC_BIN" --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
  if [ -n "$NVCC_VER" ] && [ "$(printf '%s\n%s\n' "$NVCC_VER" "13.1" | sort -V | head -1)" != "13.1" ]; then
    echo "error: nvcc $NVCC_VER is too old for SM120 (need CUDA >= 13.1)" >&2; exit 1
  fi
fi

# ---- Validate B12X_OVERLAY ----
TWOSHOT=${TWOSHOT:-${B12X_PCIE_TWOSHOT_PULL:-1}}
GATHER_PULL=${GATHER_PULL:-${B12X_PCIE_DCP_GATHER_PULL:-1}}
MEMOP_SYNC=${B12X_PCIE_DMA_MEMOP_SYNC:-1}

if [ -n "${B12X_OVERLAY:-}" ]; then
  if [ ! -d "$B12X_OVERLAY/b12x_tree" ] || [ ! -f "$B12X_OVERLAY/b12x/__init__.py" ]; then
    echo "error: invalid B12X_OVERLAY=$B12X_OVERLAY (needs b12x_tree symlink and b12x/__init__.py shim)" >&2; exit 2
  fi
fi
PCIE_DIR="${B12X_OVERLAY:-/nonexistent}/b12x_tree/comm/pcie"
if [ "$TWOSHOT" = 1 ]; then
  if [ -z "${B12X_OVERLAY:-}" ] || ! grep -qs '^def twoshot_pull_enabled(' "$PCIE_DIR/_collective_tuning.py"; then
    echo "error: TWOSHOT=1 requires B12X_OVERLAY from AzallazA/flashinfer @ tp3-20261202 (see EXPORT.md)" >&2; exit 2
  fi
fi
if [ "$GATHER_PULL" = 1 ]; then
  if [ -z "${B12X_OVERLAY:-}" ] || ! grep -qs '^def _gather_pull_enabled(' "$PCIE_DIR/_dcp_a2a_cute.py"; then
    echo "error: GATHER_PULL=1 requires B12X_OVERLAY from AzallazA/flashinfer @ tp3-20261202 (see EXPORT.md)" >&2; exit 2
  fi
fi

# ---- Wave 23 TP2 balanced defaults (all overridable via env vars) ----
PREFILL=${PREFILL:-15360}
MAXC=${MAXC:-8}
DRAFTS=${DRAFTS:-5}
# Calibrated TP2 Wave 23 default (PARK=2-4,6-39, GLOBAL_HOT_BUDGET=1, PREFILL=15360):
# HOT=330 -> 334.25 avg hot experts across 40 layers, 99.766% route cov, 2,723,328 live KV tokens / 644 snapshots.
HOT=${HOT:-330}
if [[ "$HOT" =~ ^[0-9]+$ ]] && (( HOT >= 384 )); then
  DEFAULT_PARK=""
  DEFAULT_GLOBAL_HOT_BUDGET=0
  DEFAULT_EXPORT_HOT=""
else
  DEFAULT_GLOBAL_HOT_BUDGET=1
  if [ "$MINI8" = 1 ]; then
    DEFAULT_EXPORT_HOT=""
  else
    DEFAULT_EXPORT_HOT="240"
  fi
fi
PARK=${PARK-$DEFAULT_PARK}
GLOBAL_HOT_BUDGET=${GLOBAL_HOT_BUDGET-$DEFAULT_GLOBAL_HOT_BUDGET}
EXPORT_HOT=${EXPORT_HOT-$DEFAULT_EXPORT_HOT}
if [ "$GLOBAL_HOT_BUDGET" = 1 ] && [ -n "${FLARE_DS41_EXL3_HOT_LAYERS:-}" ]; then
  echo "refusing: FLARE_DS41_EXL3_HOT_LAYERS cannot be combined with GLOBAL_HOT_BUDGET=1" >&2; exit 2
fi

HEADROOM_MIB=${HEADROOM_MIB:-16}
# Calibrated floor: exl3_moe_kernel_pb uses 136 B stack -> 144 B (16-byte aligned; all other kernels <= 32 B).
STACK_LIMIT=${STACK_LIMIT:-144}

ROW_SHARD_PREFILL=${ROW_SHARD_PREFILL:-1}
ROW_SHARD_ATTENTION=${ROW_SHARD_ATTENTION-$ROW_SHARD_PREFILL}
if [ "$ROW_SHARD_ATTENTION" = 1 ] && [ "$ROW_SHARD_PREFILL" != 1 ]; then
  echo "error: ROW_SHARD_ATTENTION=1 requires ROW_SHARD_PREFILL=1" >&2; exit 2
fi
# TP2 row-sharded prefill requires chunk divisible by 2 * world * 128 = 512.
if [ "$ROW_SHARD_PREFILL" = 1 ] && [[ "$PREFILL" =~ ^[0-9]+$ ]] && (( PREFILL % 512 != 0 )); then
  echo "error: ROW_SHARD_PREFILL=1 on TP2 requires PREFILL to be a multiple of 512 (got $PREFILL)" >&2; exit 2
fi

# Prefill bucket ladder and SKIP_SUFFIX defaults aligned to TP2's 512-token row-shard step.
DEFAULT_PREFILL_GRAPHS=""
DEFAULT_SKIP_SUFFIX=""
case "$PREFILL" in
  15360)
    DEFAULT_PREFILL_GRAPHS="128,256,512,1024,1536,2048,3072,4096,6144,8192,9216,12288,15360"
    DEFAULT_SKIP_SUFFIX="15360"
    ;;
  12288)
    DEFAULT_PREFILL_GRAPHS="128,256,512,1024,1536,3072,4608,6144,7680,9216,12288"
    DEFAULT_SKIP_SUFFIX="12288"
    ;;
  8192)
    DEFAULT_PREFILL_GRAPHS="128,256,512,1024,2048,3072,4096,6144,8192"
    DEFAULT_SKIP_SUFFIX="8192"
    ;;
  4096)
    DEFAULT_PREFILL_GRAPHS=""
    DEFAULT_SKIP_SUFFIX="3072,3584,4096"
    ;;
  *)
    DEFAULT_SKIP_SUFFIX="$PREFILL"
    ;;
esac
PREFILL_GRAPHS_EFF=${PREFILL_GRAPHS-${FLARE_DS41_PREFILL_GRAPHS-$DEFAULT_PREFILL_GRAPHS}}
SKIP_SUFFIX_EFF=${SKIP_SUFFIX-$DEFAULT_SKIP_SUFFIX}

MOE_PREFILL=${MOE_PREFILL:-do}
PREFILL_COLD_SIDE=${PREFILL_COLD_SIDE:-1}
if [ "$PREFILL_COLD_SIDE" = 1 ] && [ "$MOE_PREFILL" != "do" ]; then
  echo "refusing: PREFILL_COLD_SIDE=1 requires MOE_PREFILL=do (got MOE_PREFILL=$MOE_PREFILL)" >&2; exit 2
fi

MERGE_TOPK=${MERGE_TOPK:-1}
FUSED_PREP=${FUSED_PREP:-1}
FUSED_PREP_MAX_ROWS=${FUSED_PREP_MAX_ROWS:-48}
if [ "$MERGE_TOPK" = 1 ] && [ "$FUSED_PREP" != 1 ]; then
  echo "refusing: MERGE_TOPK=1 requires FUSED_PREP=1" >&2; exit 2
fi

MERGE_EPILOGUE=${MERGE_EPILOGUE:-1}
SHARED_SIDE=${SHARED_SIDE:-1}
if [ "$MERGE_EPILOGUE" = 1 ] && [ "$SHARED_SIDE" != 1 ]; then
  echo "refusing: MERGE_EPILOGUE=1 requires SHARED_SIDE=1" >&2; exit 2
fi

ENGRAM_SIDE_EFF=${ENGRAM_SIDE-$DEFAULT_ENGRAM_SIDE}
if [ -n "$ENGRAM_SIDE_EFF" ]; then
  ENGRAM_SIDE_SPLIT_EFF=${ENGRAM_SIDE_SPLIT:-1}
else
  ENGRAM_SIDE_SPLIT_EFF=0
fi

# ---- Assemble PYTHONPATH cleanly ----
PY_PREFIX=""
[ -n "${B12X_OVERLAY:-}" ] && PY_PREFIX="${PY_PREFIX:+$PY_PREFIX:}$B12X_OVERLAY"
[ -n "${HELIOPAUSE_OVERLAY:-}" ] && PY_PREFIX="${PY_PREFIX:+$PY_PREFIX:}$HELIOPAUSE_OVERLAY"
[ -n "${FLARE_CORE:-}" ] && PY_PREFIX="${PY_PREFIX:+$PY_PREFIX:}$FLARE_CORE"
[ -n "${RECIPES_DIR:-}" ] && PY_PREFIX="${PY_PREFIX:+$PY_PREFIX:}$RECIPES_DIR"
if [ -n "$PY_PREFIX" ]; then
  export PYTHONPATH="$PY_PREFIX${PYTHONPATH:+:$PYTHONPATH}"
fi

# ---- Export environment ----
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0a}"
export MAX_JOBS="${MAX_JOBS:-4}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG-:4096:2}"

# EXL3 TP2 core & expert placement
export FLARE_DS41_EXL3=1
export FLARE_DS41_TP3_GRAPH_GIB=1
export FLARE_DS41_HOST_EXPERT_LAYERS="$PARK"
export FLARE_DS41_HOT_EXPERTS="$HOT"
export FLARE_DS41_GLOBAL_HOT_BUDGET="$GLOBAL_HOT_BUDGET"
export FLARE_DS41_MERGED_BANK=1
export FLARE_DS41_EXPERT_COUNTS_DIR="$COUNTS"
[ "$MINI8" = 1 ] && export FLARE_DS41_MINI=1 || unset FLARE_DS41_MINI
[ -n "${EXPORT_HOT:-}" ] && export FLARE_DS41_EXL3_EXPORT_HOT="$EXPORT_HOT"

# EXL3 kernel & scratch switches
export FLARE_DS41_EXL3_PREFILL="$MOE_PREFILL"
export FLARE_DS41_EXL3_WOA_SINGLE="${WOA_SINGLE:-1}"
export FLARE_DS41_EXL3_MERGE_TOPK="$MERGE_TOPK"
export FLARE_DS41_EXL3_MERGE_EPILOGUE="$MERGE_EPILOGUE"
export FLARE_DS41_EXL3_MERGE_ROPEQ="${MERGE_ROPEQ:-0}"
export FLARE_DS41_EXL3_FUSED_PREP="$FUSED_PREP"
export FLARE_DS41_EXL3_FUSED_PREP_MAX_ROWS="$FUSED_PREP_MAX_ROWS"
export FLARE_DS41_EXL3_SHARED_SIDE="$SHARED_SIDE"
export FLARE_DS41_EXL3_COLD_SIDE="${COLD_SIDE:-16}"
export FLARE_DS41_EXL3_COLD_WIDTH="${COLD_WIDTH:-16}"
export FLARE_DS41_EXL3_BULK_MIN_ROWS="${BULK_MIN_ROWS:-1}"
export FLARE_DS41_EXL3_MASK_PADDING="${MASK_PADDING:-1}"
export FLARE_DS41_EXL3_POOL_SCRATCH="${POOL_SCRATCH:-1}"
export FLARE_DS41_EXL3_PREFILL_GROUPS="${PREFILL_GROUPS:-1}"
export FLARE_DS41_EXL3_PREFILL_SCRATCH_ROWS="${PREFILL_SCRATCH_ROWS:-4096}"
export FLARE_DS41_EXL3_PREFILL_COLD_SIDE="$PREFILL_COLD_SIDE"

# Wave 21-23 memory, attention, prefill & collective switches
export FLARE_DS41_ZERO_REP_ATTENTION="${ZERO_REP_ATTENTION:-1}"
export FLARE_DS41_WEIGHT_PREPACK="${WEIGHT_PREPACK:-1}"
export FLARE_DS41_MLA_DECODE_SPLITS="${MLA_SPLITS:-9:10,18:5,23:4,31:3,47:2,94:1}"
export FLARE_DS41_PREFILL_SKIP_SUFFIX="$SKIP_SUFFIX_EFF"
if [ -n "$PREFILL_GRAPHS_EFF" ]; then
  export FLARE_DS41_PREFILL_GRAPHS="$PREFILL_GRAPHS_EFF"
else
  unset FLARE_DS41_PREFILL_GRAPHS
fi
# Under ROW_SHARD_ATTENTION=1, index row split is disabled (row-shard owns encoder attention).
if [ "$ROW_SHARD_ATTENTION" = 1 ]; then
  export FLARE_DS41_INDEX_ROW_SPLIT="${IDX_SPLIT-}"
else
  export FLARE_DS41_INDEX_ROW_SPLIT="${IDX_SPLIT-$PREFILL}"
fi
export FLARE_DS41_ROW_SHARD_INDEX_OVERLAP="${ROW_SHARD_INDEX_OVERLAP:-1}"
export FLARE_DS41_PHASED_WG_L1_19="${PHASED_WG_L1_19:-1}"
export FLARE_DS41_ASYM_WG_DMA="${ASYM_WG_DMA:-1}"
export FLARE_DS41_INDEXER_QUERY_ROWS="${INDEXER_QUERY_ROWS:-3072}"
export FLARE_DS41_MOE_RESERVE_SMS="${MOE_RESERVE_SMS:-0}"
export FLARE_DS41_A16_QKV="${A16_QKV:-0}"
export FLARE_FLAT_MEMORY_POOL="${FLAT_POOL:-1}"
export FLARE_EXPORT_LIBRARY_SCRATCH="${LIBRARY_SCRATCH:-1}"
export FLARE_EXPORT_SHARE_COMPUTED_OPERANDS="${SHARE_OPERANDS:-1}"
export FLARE_TUNE_SCRATCH_TOLERANCE="${FLARE_TUNE_SCRATCH_TOLERANCE:-0.05}"
export FLARE_TUNE_SCRATCH_MIN_SAVING_MIB="${FLARE_TUNE_SCRATCH_MIN_SAVING_MIB:-16}"
export FLARE_ENGINE_HEADROOM_MIB="$HEADROOM_MIB"
export FLARE_CUDA_STACK_LIMIT="$STACK_LIMIT"

# Engram, embeddings, vision, Markov & decode micro-levers
export FLARE_DS41_EMBED_HOST=1
export FLARE_DS41_EMBED_ROWS="${EMBED_ROWS:-1}"
export FLARE_DS41_VRAM_RECLAIM="${RECLAIM:-1}"
export FLARE_DS41_VISION_HOST="${VISION_HOST:-1}"
export FLARE_DS41_VISION_STAGE="${VISION_STAGE:-1}"
export FLARE_DS41_VISION_ARENA_HOST="${VISION_ARENA_HOST:-1}"
export FLARE_DS41_MARKOV_EMBED_HOST="${MARKOV_HOST:-1}"
export FLARE_DS41_MARKOV_STAGE_ROWS="${MARKOV_STAGE:-1}"
export FLARE_DS41_ENGRAM_STAGING_HOST="${ENGRAM_STAGING_HOST:-1}"
export FLARE_DS41_ENGRAM_PROJECTION_GATHER="${ENGRAM_PROJECTION_GATHER:-1}"
export FLARE_DS41_ENGRAM_FULL_PROJECTION="${ENGRAM_FULL_PROJECTION:-1}"
export FLARE_DS41_ENGRAM_CHUNK_ROWS="${ENGRAM_CHUNK_ROWS:-768}"
export FLARE_DS41_SHARE_ENGRAM_RESIDUAL="${SHARE_ENGRAM_RESIDUAL:-1}"
export FLARE_DS41_ENGRAM_NO_READINESS_BARRIER="${ENGRAM_NO_READINESS_BARRIER:-1}"
export FLARE_DS41_ENGRAM_LOCAL_LOOKUP="${ENGRAM_LOCAL_LOOKUP:-1}"
export FLARE_DS41_ENGRAM_SIDE_LAYERS="$ENGRAM_SIDE_EFF"
export FLARE_DS41_ENGRAM_SIDE_SPLIT="$ENGRAM_SIDE_SPLIT_EFF"
export FLARE_DS41_INDEX_SIDE_STREAM="${INDEX_SIDE:-1}"
export FLARE_DS41_CONTEXT_SIDE_STREAM="${CONTEXT_SIDE:-1}"
export FLARE_DS41_INDEX_SIDE_PREFILL="${INDEX_SIDE_PREFILL:-1}"
export FLARE_DS41_ADMISSION_HISTOGRAM_HOST="${ADMISSION_HISTOGRAM_HOST:-1}"
export FLARE_DS41_KV_RANK_MAJOR_OUT="${KV_RANK_MAJOR_OUT:-1}"
export FLARE_DS41_VOCAB_FUSED_SUMMARY="${VOCAB_FUSED_SUMMARY:-1}"
export FLARE_DS41_FUSE_WINDOW_WRITER="${FUSE_WINDOW_WRITER:-1}"
export FLARE_DS41_MMA_PAD_ONCE="${PAD_ONCE:-1}"
export FLARE_DS41_GLUE_PASS2="${GLUE2:-1}"
export FLARE_DS41_ROTARY_ONCE="${ROTARY_ONCE:-1}"
export FLARE_DS41_ROTARY_ONCE_PREFILL="${ROTARY_PREFILL:-1}"
export FLARE_DS41_PIN_SMALL_QPROJ="${PIN_QPROJ:-1}"
export FLARE_DS41_PIN_MID_QKV_NORM="${PIN_MID_QKV_NORM:-1}"
export FLARE_DS41_LOGPROB_SINGLE_EXCHANGE="${LOGPROB_ONE_EXCHANGE:-1}"

# B12X PCIe / SM120 switches (B12X_PCIE_DCP_GATHER_PULL=1 explicitly enables world-2 pull)
export B12X_PCIE_DMA_MEMOP_SYNC="$MEMOP_SYNC"
export B12X_PCIE_TWOSHOT_PULL="$TWOSHOT"
export B12X_PCIE_DCP_GATHER_PULL="$GATHER_PULL"
export B12X_MHC_PDL="${MHC_PDL:-1}"
export B12X_SM120_DSMEM_SPLIT="${B12X_SM120_DSMEM_SPLIT:-1}"
export B12X_MLA_PREFILL_PDL="${B12X_MLA_PREFILL_PDL:-1}"

# Wave 22A / 22B / 23 TP2 switches (all empirically SM120-gated; H24 & BRRR remain excluded on TP2 EXL3)
export FLARE_DS41_COMPACT_ONESHOT="${COMPACT_ONESHOT-1}"
export FLARE_DS41_ENGRAM_PROJ_STREAM_DUAL="${ENGRAM_PROJ_STREAM_DUAL-1}"
export FLARE_DS41_KV_SPLIT_GATHER="${KV_SPLIT_GATHER-0}"
export FLARE_DS41_MLA_FUSE_MXFP8_WO="${MLA_FUSE_MXFP8_WO-1}"
export FLARE_DS41_HOST_EMBED_MAX_CTAS="${HOST_EMBED_MAX_CTAS-128}"
export FLARE_DS41_QKVA_TILE_M="${QKVA_TILE_M-32}"
export FLARE_DS41_QB_TILE_N="${QB_TILE_N-128}"
export FLARE_DS41_A16_QB="${A16_QB-0}"
export FLARE_DS41_ENGRAM_LOW_PRIO="${ENGRAM_LOW_PRIO-1}"
export FLARE_DS41_ENGRAM_PREFILL_CHUNK_ROWS="${ENGRAM_PREFILL_CHUNK_ROWS-3072}"
export FLARE_DS41_WG_SCRATCH_VIEWS="${WG_SCRATCH_VIEWS-1}"
export FLARE_DS41_DEFER_CR_MLP1="${DEFER_CR_MLP1-kv512}"
export B12X_MHC_PREFILL_FUSE_PROJ="${MHC_PREFILL_FUSE_PROJ-0}"
export B12X_MLA_PREFILL_SWA32_PIPE="${MLA_PREFILL_SWA32_PIPE-0}"
export B12X_PCIE_DMA_COPY_MAX_GRID="${PCIE_DMA_COPY_MAX_GRID-128}"
[ "${QKVA_SPLIT_K+x}" ] && export FLARE_DS41_QKVA_SPLIT_K="$QKVA_SPLIT_K"

# WARMIND 1.3 DUO plain-identity tuning
if [ -n "$STEERING" ]; then
  export FLARE_DS41_STEERING_PLAIN_IDENTITY="$STEERING_PLAIN_ID"
else
  unset FLARE_DS41_STEERING_PLAIN_IDENTITY
fi

# ---- Build export argv ----
# Inside CUDA_VISIBLE_DEVICES=$GPUS, the two visible devices are always indexed 0,1.
ROW_SHARD_FLAGS=()
[ "$ROW_SHARD_PREFILL" = 1 ] && ROW_SHARD_FLAGS+=(--row-shard-prefill)
[ "$ROW_SHARD_ATTENTION" = 1 ] && ROW_SHARD_FLAGS+=(--row-shard-attention)

DRAFT_HEAD_QUANT=${DRAFT_HEAD_QUANT-nvfp4}
DRAFT_HEAD_FLAGS=()
case "$DRAFT_HEAD_QUANT" in
  nvfp4|mxfp8) DRAFT_HEAD_FLAGS=(--draft-head-quantization "$DRAFT_HEAD_QUANT") ;;
  ""|none|bf16) ;;
  *) echo "error: DRAFT_HEAD_QUANT must be nvfp4, mxfp8, bf16, none, or empty (got $DRAFT_HEAD_QUANT)" >&2; exit 2 ;;
esac

IMAGE_CONCURRENCY=${IMAGE_CONCURRENCY-1}
COMPILE_WORKERS=${COMPILE_WORKERS-3}

IGNITION_CMD=("$IGNITION_PYTHON" -m hyperflare_recipes.cli)
ARGV=(
  "${IGNITION_CMD[@]}" export "$CKPT"
  --gpus 0,1
  --max-concurrency "$MAXC"
  --prefill-chunk-size "$PREFILL"
  --mtp-draft-tokens "$DRAFTS"
  "${DRAFT_HEAD_FLAGS[@]}"
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --verbose
)
[ -n "${CONFIG:-}" ] && ARGV+=(--config "$CONFIG")
[ "${MTP_ONLY:-1}" = 1 ] && ARGV+=(--mtp-only)
[ -n "$IMAGE_CONCURRENCY" ] && ARGV+=(--image-concurrency "$IMAGE_CONCURRENCY")
[ -n "$COMPILE_WORKERS" ] && ARGV+=(--compile-workers "$COMPILE_WORKERS")
ARGV+=("${ROW_SHARD_FLAGS[@]}")
[ -n "$STEERING" ] && ARGV+=(--steering-sidecar "$STEERING")
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  ARGV+=("${EXTRA_ARGS[@]}")
fi

print_resolved_env() {
  echo "=== DS41 EXL3 TP2 Wave 23 Export Configuration ==="
  echo "  MODE:               $MODE"
  echo "  GPUS (visible):     CUDA_VISIBLE_DEVICES=$GPUS  (ignition --gpus 0,1, TP=2)"
  echo "  CKPT:               $CKPT (MINI8=$MINI8)"
  echo "  CONFIG:             ${CONFIG:-<Flare default>}"
  echo "  IGNITION_PYTHON:    $IGNITION_PYTHON"
  echo "  B12X_OVERLAY:       ${B12X_OVERLAY:-<none>}"
  echo "  HELIOPAUSE_OVERLAY: ${HELIOPAUSE_OVERLAY:-<venv>}"
  echo "  TORCH_EXT_DIR:      $TORCH_EXTENSIONS_DIR"
  echo "  COUNTS:             $COUNTS"
  echo "  STEERING (DUO):     ${STEERING:-<none>}"
  echo "  HOT / PARK:         HOT=$HOT EXPORT_HOT=${EXPORT_HOT:-<same>} GLOBAL_HOT_BUDGET=$GLOBAL_HOT_BUDGET PARK=${PARK:-<none>}"
  echo "  PREFILL / SCRATCH:  PREFILL=$PREFILL SKIP_SUFFIX=${SKIP_SUFFIX_EFF:-<none>} GROUPS=${FLARE_DS41_EXL3_PREFILL_GROUPS} SCRATCH_ROWS=${FLARE_DS41_EXL3_PREFILL_SCRATCH_ROWS} WOA_SINGLE=${FLARE_DS41_EXL3_WOA_SINGLE}"
  echo "  WAVE 23 SWITCHES:   COMPACT_ONESHOT=${FLARE_DS41_COMPACT_ONESHOT} MLA_FUSE_MXFP8_WO=${FLARE_DS41_MLA_FUSE_MXFP8_WO} WG_SCRATCH_VIEWS=${FLARE_DS41_WG_SCRATCH_VIEWS} DEFER_CR_MLP1=${FLARE_DS41_DEFER_CR_MLP1} COPY_MAX_GRID=${B12X_PCIE_DMA_COPY_MAX_GRID}"
  echo "  STACK / HEADROOM:   STACK_LIMIT=$STACK_LIMIT B (floor 136 B) | HEADROOM_MIB=$HEADROOM_MIB MiB"
  echo ""
  echo "--- Resolved Python Module Origins (CPU-only import check) ---"
  CUDA_VISIBLE_DEVICES="" "$IGNITION_PYTHON" -c 'import hyperflare_recipes, ignition, flare_heliopause, b12x
print("  recipes:   ", hyperflare_recipes.__file__)
print("  ignition:  ", ignition.__file__)
print("  heliopause:", flare_heliopause.__file__)
print("  b12x:      ", b12x.__file__)'
  echo ""
  echo "--- Resolved Export Env (FLARE_* / B12X_* / TORCH_* / CUBLAS_*) ---"
  echo "CUDA_VISIBLE_DEVICES=$GPUS"
  /usr/bin/env | grep -E '^(FLARE_|B12X_|TORCH_EXTENSIONS_DIR=|TORCH_CUDA_ARCH_LIST=|CUBLAS_WORKSPACE_CONFIG=|HF_HUB_OFFLINE=)' | sort
  echo ""
  printf 'export argv: CUDA_VISIBLE_DEVICES=%q' "$GPUS"
  printf ' %q' "${ARGV[@]}"
  echo
}

if [ "$MODE" = "dry-run" ]; then
  print_resolved_env
  exit 0
fi

if [ "$MODE" = "plan-only" ]; then
  PLAN_CHECK=""
  for cand in "${RECIPES_DIR:-}/tp3-tools/ds41_exl3_plan_check.py" "$PWD/hyperflare-recipes/tp3-tools/ds41_exl3_plan_check.py" "$PWD/tp3-tools/ds41_exl3_plan_check.py"; do
    if [ -n "$cand" ] && [ -f "$cand" ]; then
      PLAN_CHECK="$cand"
      break
    fi
  done
  [ -n "$PLAN_CHECK" ] || { echo "error: ds41_exl3_plan_check.py not found; set RECIPES_DIR=/path/to/hyperflare-recipes" >&2; exit 2; }
  print_resolved_env
  echo ""
  echo "--- Running CPU-only Plan Check ($PLAN_CHECK) ---"
  PLAN_ARGS=("${ARGV[@]:${#IGNITION_CMD[@]}}")
  exec /usr/bin/env CUDA_VISIBLE_DEVICES="" "$IGNITION_PYTHON" "$PLAN_CHECK" "$CKPT" --world "$WORLD" -- "${PLAN_ARGS[@]}"
fi

print_resolved_env
exec /usr/bin/env CUDA_VISIBLE_DEVICES="$GPUS" "${ARGV[@]}"
