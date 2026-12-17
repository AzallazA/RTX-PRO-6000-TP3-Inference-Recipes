#!/usr/bin/env bash
# Export DeepSeek-V4.1-Flash-1214 TP=2 Lossless MXFP4 + Adaptive Residency + Arch B DCP=2 (Experimental v1)
# Requires 2x RTX PRO 6000 Blackwell 96 GB (GPUs 0,1) + wave47-tp2-mxfp4 stack
set -euo pipefail

MODEL_DIR="${1:?Usage: $0 <path-to-DeepSeek-V4.1-Flash-1214> [flare.toml]}"
FLARE_CFG="${2:-flare.toml}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=":4096:2"

exec "$PYTHON_BIN" -m hyperflare_recipes.cli export \
  "$MODEL_DIR" \
  --gpus "${GPUS:-0,1}" \
  --enable-offload \
  --offload-only \
  --offload-predictor auto \
  --dcp \
  --dcp-degree 2 \
  --max-concurrency 16 \
  --prefill-chunk-size 4096 \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 64 \
  --image-concurrency 4 \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --vocabulary-parallel-sampling \
  --packed-prefill \
  --repo-id "${REPO_ID:-experimental/DeepSeek-V4.1-Flash-1214-tp2-mxfp4-dcp2}" \
  --config "$FLARE_CFG" \
  --verbose
