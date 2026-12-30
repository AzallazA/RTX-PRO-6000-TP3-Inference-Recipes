#!/usr/bin/env bash
# Export DeepSeek-V4.1-Flash-1214 (TP=3, DCP=3, C=32, M=128) — Wave 12.1 Lossless Pure-F2.
# Produces a single dual-depth core serving both --mtp-draft-tokens 5 and --mtp-draft-tokens 7
# (25.35M static all-VRAM KV with Pure-F2 3.80 bpw + CSF v2a, capture-scratch lending,
# compact 32x32 dense FP8 scales, 188-SM full-grid execution, and pure-LUT half-pair overlap).
#
# Run with GPUs at stock 600W (0/0 clock offsets) and zero competing GPU processes.
# Usage:
#   CHECKPOINT_DIR=<CHECKPOINT_DIR> ./scripts/export-f2.sh [--config <FLARE_TOML>] [extra ignition args...]
set -euo pipefail

CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR=<CHECKPOINT_DIR> (path to DeepSeek-V4.1-Flash-1214)}"
IGNITION="${IGNITION:-ignition}"
GPUS="${GPUS:-0,1,2}"
COMPILE_WORKERS="${COMPILE_WORKERS:-12}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-32}"
PREFILL_CHUNK_SIZE="${PREFILL_CHUNK_SIZE:-18432}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-7}"
SPEC_TOKEN_CAPACITY="${SPEC_TOKEN_CAPACITY:-128}"
SPEC_GRAPH_BUDGET="${SPEC_GRAPH_BUDGET:-64}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"

# Pure-CLI hygiene: strip any legacy tuning environment variables from the caller shell.
unset FLARE_SM120_F2_HOT_R1_JSON FLARE_SM120_F2_HOT_R1_COUNT
unset FLARE_SM120_MOE_MATERIALIZED_F2_PREFILL FLARE_SM120_MOE_MATERIALIZED_F2_OUT_MODE
unset FLARE_SM120_MOE_MATERIALIZED_F2_LUT_MODE FLARE_SM120_MOE_MATERIALIZED_F2_HALF_WINDOW
unset FLARE_SM120_MOE_F2_P2_GROUP_N FLARE_SM120_MOE_F2_P2_PRUNE_K1_SYNC FLARE_SM120_MOE_MATERIALIZED_F2_MIN_M
unset B12X_F2_PREFILL_DYNAMIC_TASKS B12X_F2_W13_SM_RESERVE

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:2}"
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-3}"

exec "$IGNITION" export "$CHECKPOINT_DIR" \
  --gpus "$GPUS" \
  --compile-workers "$COMPILE_WORKERS" \
  --no-reserve-kv-codec-sms \
  --max-concurrency "$MAX_CONCURRENCY" \
  --prefill-chunk-size "$PREFILL_CHUNK_SIZE" \
  --mtp-draft-tokens "$MTP_DRAFT_TOKENS" \
  --speculative-token-capacity "$SPEC_TOKEN_CAPACITY" \
  --speculative-graph-budget "$SPEC_GRAPH_BUDGET" \
  --image-concurrency "$IMAGE_CONCURRENCY" \
  --expert-scale-compression csf \
  --compact-32x32-scales \
  --lm-head-quantization bf12 \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --mla-compute-mode bf16 \
  --decode-l2-prefetch qkva_qb \
  --vocabulary-parallel-sampling \
  --row-shard-prefill \
  --row-shard-attention \
  --packed-prefill \
  --dcp \
  --dcp-kv-dedup \
  --dcp-tiled-carry-reuse \
  --csf-v2a \
  --moe-weight-compression f2 \
  --autotune-effort "$AUTOTUNE_EFFORT" \
  "$@"
