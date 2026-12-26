#!/usr/bin/env bash
# Export DeepSeek-V4.1-Flash-1214 (TP=3, DCP=3, C=32) with Pure-F2 lossless 3.80 bpw + CSF v2a.
# Run with GPUs at stock 600W (0/0 offsets) and zero competing GPU processes.
set -euo pipefail

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214}"
IGNITION="${IGNITION:-ignition}"
GPUS="${GPUS:-0-2}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-18432}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

exec "$IGNITION" export "$CHECKPOINT" \
  --gpus "$GPUS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
  --mtp-draft-tokens 5 \
  --speculative-token-capacity 128 \
  --speculative-graph-budget 64 \
  --image-concurrency 4 \
  --expert-scale-compression csf \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --mla-compute-mode bf16 \
  --vocabulary-parallel-sampling \
  --row-shard-prefill \
  --row-shard-attention \
  --packed-prefill \
  --dcp \
  --csf-v2a \
  --moe-weight-compression f2 \
  --autotune-effort "$AUTOTUNE_EFFORT" \
  "$@"
