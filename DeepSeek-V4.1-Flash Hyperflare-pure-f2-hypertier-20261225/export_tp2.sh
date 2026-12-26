#!/usr/bin/env bash
# Export DeepSeek-V4.1-Flash-1214 (TP=2, DCP=2, C=16) with Pure-F2 + HyperTier lossless offload.
# Produces ONE single core supporting boot-time 4M-16M KV auto-sizing with zero re-export.
# Run with GPUs at stock 600W (0/0 offsets) and zero competing GPU processes.
set -euo pipefail

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214}"
EXTENTS_DIR="${EXTENTS_DIR:?Set EXTENTS_DIR=/path/to/extents-storage-dir (~250 GiB free)}"
IGNITION="${IGNITION:-ignition}"
GPUS="${GPUS:-0-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-16384}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"

mkdir -p "$EXTENTS_DIR"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

exec "$IGNITION" export "$CHECKPOINT" \
  --gpus "$GPUS" \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
  --mtp-draft-tokens 5 \
  --speculative-token-capacity 96 \
  --speculative-graph-budget 64 \
  --image-concurrency 4 \
  --expert-scale-compression csf \
  --enable-offload \
  --offload-only \
  --offload-predictor none \
  --offload-extents-dir "$EXTENTS_DIR" \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --mla-compute-mode bf16 \
  --vocabulary-parallel-sampling \
  --packed-prefill \
  --dcp \
  --dcp-degree 2 \
  --csf-v2a \
  --moe-weight-compression f2 \
  --autotune-effort "$AUTOTUNE_EFFORT" \
  "$@"
