#!/usr/bin/env bash
set -euo pipefail

# Pure-Upstream origin/main + Architecture B DCP-Only export script
# DeepSeek-V4.1-Flash-1214 (TP=3, SM120, MXFP4-CSF, MTP=5)
#
# Uses unmodified NVIDIA/hyperflare-inference @ a0df39ba serving binary
# (+ 1 exporter-only heliopause capture.rs fix a4db21bd / upstream PR #1058)
# and pure-DCP patches over local-inference-lab/flashinfer @ 2a609f33d
# and local-inference-lab/hyperflare-recipes @ ba577682.
#
# Set USE_DCP=0 to export the exact same-commit Non-DCP control package.
# Set REUSE_WEIGHTS=1 for fast re-export against an existing local core.

PYTHON="${PYTHON:-python3}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214}"
USE_DCP="${USE_DCP:-1}"
REUSE_WEIGHTS="${REUSE_WEIGHTS:-0}"
CONFIG="${CONFIG:-}"
PUBLISHER_KEY="${PUBLISHER_KEY:-}"
REPO_ID="${REPO_ID:-upstream-dcp-only/DeepSeek-V4.1-Flash-1214-tp3-$([ "$USE_DCP" = "1" ] && echo dcp3 || echo nodcp)}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TRITON_LIBDEVICE_PATH="${TRITON_LIBDEVICE_PATH:-$CUDA_HOME/nvvm/libdevice/libdevice.10.bc}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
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
