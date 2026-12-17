#!/bin/bash
set -euo pipefail

# Wave 47.4 / 47.3 TP=4 (and selectable DCP=1/2/3/4) export script for DeepSeek-V4.1-Flash-1214
# Follows upstream TP=4 defaults (MTP d=7, C=64, 16384 prefill chunk, spec-cap 256, graph-budget 80, vision C=4) + our fork items.
#   DCP_DEGREE=1 : Non-DCP TP=4 control (fork optimizations only)
#   DCP_DEGREE=2 : Architecture B DCP=2 on TP=4 (paired {0,1} & {2,3} subgroups, page_tokens=256)
#   DCP_DEGREE=4 : Architecture B DCP=4 on TP=4 (full 4-GPU sharding, page_tokens=512)
PYTHON="${PYTHON:-python3}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214}"
GPUS="${GPUS:-0,1,2,3}"
WORLD_COUNT=$(echo "$GPUS" | awk -F',' '{print NF}')
DCP_DEGREE="${DCP_DEGREE:-$WORLD_COUNT}"
PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-64}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SPEC_TOKEN_CAPACITY="${SPEC_TOKEN_CAPACITY:-256}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-80}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
REUSE_WEIGHTS="${REUSE_WEIGHTS:-0}"
CONFIG="${CONFIG:-}"
PUBLISHER_KEY="${PUBLISHER_KEY:-}"
REPO_ID="${REPO_ID:-wave47.4/DeepSeek-V4.1-Flash-1214-tp${WORLD_COUNT}-$([ "$DCP_DEGREE" -gt 1 ] && echo "dcp${DCP_DEGREE}" || echo nodcp)}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TRITON_LIBDEVICE_PATH="${TRITON_LIBDEVICE_PATH:-$CUDA_HOME/nvvm/libdevice/libdevice.10.bc}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG=":4096:2"

ARGS=(
  -m hyperflare_recipes.cli export "$CHECKPOINT"
  --gpus "$GPUS"
  --max-concurrency "$MAX_CONCURRENCY"
  --prefill-chunk-size "$PREFILL_CHUNK"
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS"
  --speculative-token-capacity "$SPEC_TOKEN_CAPACITY"
  --speculative-graph-budget "$SPEC_GRAPH_BUDGET"
  --image-concurrency "$IMAGE_CONCURRENCY"
  --expert-scale-compression csf
  --draft-head-quantization nvfp4
  --markov-head-quantization fp8
  --mla-compute-mode bf16
  --vocabulary-parallel-sampling
  --row-shard-prefill
  --row-shard-attention
  --packed-prefill
  --repo-id "$REPO_ID"
  --verbose
)

if [ "$DCP_DEGREE" -gt 1 ]; then
  ARGS+=(--dcp --dcp-degree "$DCP_DEGREE")
fi
[ -n "$CONFIG" ] && ARGS+=(--config "$CONFIG")
if [ "$REUSE_WEIGHTS" = "1" ]; then
  ARGS+=(--reuse-weights)
  [ -n "$PUBLISHER_KEY" ] && ARGS+=(--publisher-key "$PUBLISHER_KEY")
fi

exec "$PYTHON" "${ARGS[@]}"
