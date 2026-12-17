#!/bin/bash
set -euo pipefail

# Wave 47.4 / 47.3 export script for DeepSeek-V4.1-Flash-1214 (TP=3, SM120, MXFP4-CSF)
# Set USE_DCP=0 for matched non-DCP control; set REUSE_WEIGHTS=1 for fast re-export.
PYTHON="${PYTHON:-python3}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214}"
USE_DCP="${USE_DCP:-1}"
REUSE_WEIGHTS="${REUSE_WEIGHTS:-0}"
CONFIG="${CONFIG:-}"
PUBLISHER_KEY="${PUBLISHER_KEY:-}"
REPO_ID="${REPO_ID:-wave47.4/DeepSeek-V4.1-Flash-1214-tp3-$([ "$USE_DCP" = "1" ] && echo dcp3 || echo nodcp)}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TRITON_LIBDEVICE_PATH="${TRITON_LIBDEVICE_PATH:-$CUDA_HOME/nvvm/libdevice/libdevice.10.bc}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=":4096:2"

ARGS=(
  -m hyperflare_recipes.cli export "$CHECKPOINT"
  --gpus 0,1,2
  --max-concurrency 16
  --prefill-chunk-size 18432
  --mtp-draft-tokens 5
  --draft-head-quantization nvfp4
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --row-shard-prefill
  --row-shard-attention
  --speculative-graph-budget 36
  --packed-prefill
  --repo-id "$REPO_ID"
  --verbose
)

[ "$USE_DCP" = "1" ] && ARGS+=(--dcp)
[ -n "$CONFIG" ] && ARGS+=(--config "$CONFIG")
if [ "$REUSE_WEIGHTS" = "1" ]; then
  ARGS+=(--reuse-weights)
  [ -n "$PUBLISHER_KEY" ] && ARGS+=(--publisher-key "$PUBLISHER_KEY")
fi

exec "$PYTHON" "${ARGS[@]}"
