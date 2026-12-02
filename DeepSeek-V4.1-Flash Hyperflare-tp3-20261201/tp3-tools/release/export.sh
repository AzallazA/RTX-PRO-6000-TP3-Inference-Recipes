#!/bin/bash
# Export the DS41 TP3 Wave 21.1 (2026-12-01) package from a checkpoint view (make_checkpoint_view.sh). Run with the
# flare-core .venv (uv sync --locked --extra prepare), patched hyperflare-recipes, and B12X_OVERLAY pointing to
# patched flashinfer (EXPORT.md steps 3-5; Hyperflare's torch/Triton fixes are applied in memory by
# ignition.runtime_patches). The defaults reproduce the Wave 21.1 release package gb202-tp3-202612020001
# (HOT=384 all-resident zero-parked, PREFILL=18432, 2,374,656 KV tokens / 564 shared snapshot slots) except the
# steering sidecar, which you pass with STEERING= (download: EXPORT.md step 4). The DS41 recipe settings are
# recorded in the package's tp3-config.json.
#   CKPT     checkpoint view directory (required; the directory name becomes the model name, default view: ds41-1017-engram-fp8)
#   B12X_OVERLAY  b12x overlay directory with b12x_tree symlinked to flashinfer/flashinfer/experimental/b12x and the
#            b12x/__init__.py shim (required while TWOSHOT=1 or GATHER_PULL=1, the defaults; see EXPORT.md step 3)
#   STEERING  path of the steering sidecar (.safetensors, layers 4-36) = --steering-sidecar; the package then takes a
#            per-request core_parameters.steering_scale in [0, 1] (0 = unsteered, bit-exact WARMIND 1.3 DUO Triton
#            bypass). Unset = no sidecar (nonzero scales get HTTP 400)
#   STEERING_PLAIN_ID  1 (default) = with STEERING, tune under the checkpoint's plain identity: the same tuning records
#            and plan selections as the package without the sidecar; 0 = upstream's sidecar-keyed identity
#   COUNTS   expert route counts that decide the hot experts when HOT < 384 (default: the blended code and prose order
#            of the release, expert-order/ next to this script in the release folder)
#   PARK     layers whose routed experts are split between VRAM and host RAM (default empty at HOT=384; 20-39 when HOT < 384)
#   HOT      hot experts per parked layer kept in VRAM, out of 384 (default 384 = all-resident 15,360/15,360 experts in
#            VRAM, 0 parked, 2,374,656 KV tokens / 564 shared snapshots, fitting 16x 128K concurrently; lower HOT to
#            375/365/355 for ~3.5M-5.9M+ KV tokens at ~+127K KV per -1 expert)
#   GLOBAL_HOT_BUDGET  default 0 at HOT=384 (all experts resident), 1 when HOT < 384 (allocates len(PARK) * HOT
#            resident experts globally across PARK layers by normalized route frequency)
#   MAXC     request slots the package captures graphs for (default 16)
#   PREFILL  prefill chunk size (default 18432, ladder 128,256,512,768,1536,2304,3072,4608,6144,8448,9216,12288,15360,18432)
#   DRAFTS   DSpark drafts (default 5); serve with the same DRAFTS (serve.sh)
#   PARKED_ROWS  BRRR row gate of the parked layers (default 0 = BRRR at every width)
#   TWOSHOT  1 (default) = race the BF16 two-shot pull all-reduce beside the upstream candidates (needs B12X_OVERLAY);
#            0 = upstream candidate set
#   GATHER_PULL  1 (default) = world-3 DCP column gathers pull instead of push (needs B12X_OVERLAY with the gather pull
#            patch; copies only); 0 = push, as before
#   ATTN     1 (default) = each attention decode's 16-head grid on a side stream beside the 8-head remainder grid
#   MLA_SPLITS  ROWS:SPLITS,... decode split count per prepared row count (default 18:10,37:5,47:4,62:3,94:2,96:3;
#            empty = the code's rule)
#   H24      ROWS:0|1,... row counts whose decode attention runs all 24 heads in one launch (default 128:1; empty = off)
#   H24_PREFILL  1 (default) = 24-head one-launch DSV41 BF16 prefill MLA (replaces 16 + 8 partitions; bit-identical); 0 = off
#   H24_PREFILL_PDL  1 (default) = programmatic dependent launch in H24PrefillKernel; 0 = off
#   FLARE_DS41_MLA_H24_PREFILL_V2  1 (default) = H24PrefillKernel V2 (early PDL hoist, empty-row fast-exit, zero-drain SWA->Indexed prefetch, quad-max S4, LDS.128 QK + batch 4-scale unpack); 0 = V1
#   H24_BALANCED_SPLITS  0 (default) = uniform SWA+NVFP4 split partitioning in H24DecodeKernel; 1 = weight-balanced
#   PREFILL_SHARED_DEFER  0 (default) = launch overlapped prefill shared expert immediately; 1 = defer launch
#   FLARE_DS41_PREFILL_SHARED_PREINIT_SCATTER  1 (default) = pre-init MoE scatter_output with overlapped shared_expert (skips scatter zeroing & routed+shared add); 0 = off
#   FLARE_DS41_PREFILL_STRIDED_FFN_A  1 (default) = skip 22.5 MiB FP8 unpack copy via strided A-read in dynamic W4A8 MoE; 0 = off
#   FLARE_DS41_WEIGHT_PREPACK  1 (default) = pre-pack static zero-rep attention weight shards once at init (skips 80x/chunk pack kernel); 0 = runtime pack
#   FLARE_DS41_ROW_SHARD_INDEX_OVERLAP  1 (default) = overlap source-layer (L2/L8/L14) index_side chain with q_b under ROW_SHARD_ATTENTION=1; 0 = off
#   B12X_PCIE_DMA_MEMOP_SYNC  1 (default in Wave 21.1) = CUDA 12+ CU_GRAPH_NODE_TYPE_BATCH_MEM_OP (node type 12) hardware
#            stream-memory-op synchronization for PCIe DMA collectives (enables MOE_RESERVE_SMS=0 cleanly); 0 = legacy spin-wait
#   B12X_MLA_PREFILL_PDL  1 (default); B12X_MOE_W4A8_PDL / B12X_MOE_W4A8_P1_N128  0 (default)
#   PREFILL_DMA  1 (default) = copy-engine PCIe DMA all-reduce for TP3 prefill reductions (rows % 3 tail on SM collective),
#            shrinking the SM decode collective to decode capacity; 0 = shared SM collective
#   MHC_PDL  1 (default) = programmatic dependent launch in b12x's mHC norm kernels
#   AR_PART_ROWS, ENGRAM_PART_ROWS  prefill all-reduce part caps for the decoder and the Engram projection (default 0 with
#            PREFILL_DMA=1 for full-chunk DMA; 768 each with PREFILL_DMA=0)
#   INDEX_SIDE   1 (default) = indexer query chain on a side stream
#   CONTEXT_SIDE 1 (default) = DSpark context projection on a side stream beside verification
#   ENGRAM_SIDE  layer list for the Engram side stream (default 1,14; empty = off)
#   ENGRAM_SIDE_SPLIT  1 (default when ENGRAM_SIDE is non-empty) = split side-stream Engram across L-2 and L-1 attention
#   ENGRAM_LOCAL_LOOKUP  1 (default) = TP3 rank-local 8-head Engram lookup (no [tokens, 6144] fill or index_select)
#   ENGRAM_CHUNK_ROWS  Engram prefill projection chunk rows (default 768 = 6x128)
#   ENGRAM_FULL_PROJECTION  1 (default) = load projection_full (full-chunk Engram projection);
#            0 = omit Engram full-projection weights & 6/5 DMA slab headroom (~324 MiB/rank)
#   A16_QKV  0 (default on TP3) = TP3 split_k_norm (m<=8) + mla_reduce_norm (9..32)
#   FLAT_POOL  1 (default) = FLARE_FLAT_MEMORY_POOL=1 (1D flat Inductor pool); 0 = legacy per-dtype pool
#   ROW_SHARD_PREFILL  1 (default) = pass --row-shard-prefill (PCIe row-sharded encoder prefill; needs chunk divisible
#            by 2*world*128, e.g. PREFILL=18432, 15360, 12288, 9216, or 7680 on TP3); 0 = off
#   ROW_SHARD_ATTENTION  1 (default) = pass --row-shard-attention (64-head encoder attention on layers 0-19;
#            requires ROW_SHARD_PREFILL=1); 0 = off
#   ZERO_REP_ATTENTION  1 (default) = zero-replication encoder attention weight gather (keeps only 5 KiB of FP32
#            attn_sink resident and all-gathers wq_b/wo_a/wo_b on demand, saving ~2.26 GiB/rank); 0 = replicate MXFP8
#   MOE_RESERVE_SMS  SMs reserved on overlapped encoder MoE layers (0-19) for concurrent weight AllGather (default 0 in
#            Wave 21.1 with B12X_PCIE_DMA_MEMOP_SYNC=1; set 2 if disabling MEMOP_SYNC)
#   BRRR_DRAFT   1 (default) = DSpark draft layers (mtp.0..2, 128 experts, top-3) run through the fused BRRR kernel
#   BRRR_R1_M_THRESH  BRRR hot-expert R1 row threshold (default 3; empty = kernel default 48)
#   BRRR_PARKED_HOT_R1P  BRRR parked-layer hot R1P warps/expert (unset at HOT=384; default 2 when HOT < 384)
#   BRRR_WOB_KS24_MAXM   BRRR wo_b ks=24 max row threshold (default 96)
#   BRRR_SH1_EARLY       BRRR schedule J_SH1 post-J_ROUTE early overlap (default 1 in Wave 21.1; 0 = off)
#   PREFILL_SHARED_OVERLAP  1 (default) = overlap prefill shared expert with routed experts on side stream
#   FUSE_WINDOW_WRITER   1 (default) = fuse decode/verify/draft SWA window cache write into mla_reduce_norm
#   SPLIT_SWA_H24        1 (default) = zero-copy split-SWA gather in H24DecodeKernel for verify/draft (22x smaller staging)
#   B12X_SM120_DSMEM_SPLIT  1 (default) = opt-in b12x SM120 DSMEM split (#169)
#   WOA_UNEVEN   BRRR wo_a job split for <= 8 rows (default 1); WOA_SMALL default 0
#   EMBED_ROWS   1 (default) = vectorised host-row embedding gather
#   RECLAIM  1 (default) = the four VRAM reclaim switches (shared Engram token map, trimmed vocabulary gather, no
#            draft-vocabulary channel, shared vocabulary columns)
#   LIBRARY_SCRATCH  unset = code default (on): cuBLAS's own 64 MiB pool is kept out of the package; 0 = off
#   PAD_ONCE     1 (default) = one MXFP8 MMA-scale zero fill per forward instead of one per layer
#   VISION_ARENA_HOST  1 (default) = image feature arena (160 MiB/GPU) in device-visible host memory
#   MARKOV_HOST  1 (default) = DSpark Markov-head embedding (63 MiB/GPU) in device-visible host memory
#   MARKOV_STAGE 1 (default) = with MARKOV_HOST=1, copy each request's Markov row into VRAM once per draft step
#   MARKOV_TILE N = Markov score tiles cover N request rows per program (default unset = one program per row)
#   GLUE2    1 (default) = second decode-glue pass (fewer zero fills and copies around verification; same bytes)
#   SKIP_SUFFIX  prefill capacities that get an encoder-only twin (default 18432 at PREFILL=18432; empty = none).
#            Non-final chunks of long prompts skip layers 21-39 and the head.
#   IDX_SPLIT  prefill capacities whose index layers split the indexer rows across the GPUs (default empty when
#            ROW_SHARD_ATTENTION=1; otherwise PREFILL when captured)
#   IDX_SPLIT_MIN_CTX  only for prefill chunks from this many tokens on (default unset)
#   DRAFT_HEAD_QUANT  DSpark draft head quantization: nvfp4 (default), mxfp8, or bf16/none/empty (reuses BF16 target head)
#   SHARE_OPERANDS  1 (default) = one computed copy per shared pointwise operand of opaque calls
#   ROTARY_ONCE  1 (default) = decode/verify/draft forwards compute each RoPE table once (bit-identical)
#   ROTARY_PREFILL  1 (default) = prefill graphs read one shared RoPE table per forward (bit-identical)
#   PIN_QPROJ    1 (default) = attention of <= 8 rows takes the pinned q projection plans
#   LOGPROB_ONE_EXCHANGE  1 (default with generation logprobs) = use one exchange for their reduction
#   NO_GEN_LOGPROBS  1 = package without generation logprobs (requests that ask for them get HTTP 400); default 0
#   DRAFT_VOCAB, DRAFT_HEAD_PLANS  draft-head experiments (default unset; not used by the release)
#   BRRR_LAYERS  layers with the fused BRRR tail (default 0-39)
#   CONFIG   Flare config file for the export (--config; default: Flare's default config)
#   COMPILE_WORKERS  CPU compiler processes (--compile-workers; default automatic)
#   TUNING_MARGIN_MIB  VRAM margin reserved during tuning in MiB (default 128 at HOT=384; unset = upstream default at HOT < 384)
#   FLARE_EXPORT_FORWARD_WORKERS=N, FLARE_EXPORT_FORWARD_WORKER_GIB=G, FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=M  (optional,
#            export speed only) forward compiler processes per host and their admission estimates (Wave 21.1 verified
#            with FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=768 on warm tuning cache)
#   FLARE_EXPORT_TUNE_ONLY=1  stop after kernel tuning (no package): a warm-up before a cold-cache export
#   FLARE_DS41_VISION_STAGE 1 (default) = vision tower in host RAM, weights staged through VRAM slots per block
#   GPUS     default 0,1,2
# A cold tuning cache needs more free VRAM than serving. Warm the shared tuning cache once with
# HOT=300 PREFILL=18432 FLARE_EXPORT_TUNE_ONLY=1, then export the default HOT=384 target.
set -euo pipefail
: "${CKPT:?set CKPT to the checkpoint view directory}"
HERE=$(dirname "$(readlink -f "$0")")
# Ensure CUDA_HOME / nvcc >= 13.1 for SM120 (sm_120a) BRRR kernel compilation.
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda
fi
if [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/bin" ]; then
    case ":${PATH:-}:" in
        *":$CUDA_HOME/bin:"*) ;;
        *) export PATH="$CUDA_HOME/bin${PATH:+:$PATH}" ;;
    esac
fi
NVCC_BIN=$(command -v nvcc || true)
if [ -z "$NVCC_BIN" ]; then
    echo "nvcc not found: install CUDA 13.1+ and export CUDA_HOME=/usr/local/cuda PATH=\$CUDA_HOME/bin:\$PATH" >&2
    exit 1
fi
NVCC_VER=$("$NVCC_BIN" --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
if [ -n "$NVCC_VER" ] && [ "$(printf '%s\n%s\n' "$NVCC_VER" "13.1" | sort -V | head -1)" != "13.1" ]; then
    echo "nvcc $NVCC_VER at $NVCC_BIN is too old for SM120 (need CUDA >= 13.1; export CUDA_HOME=/usr/local/cuda PATH=\$CUDA_HOME/bin:\$PATH)" >&2
    exit 1
fi
TWOSHOT=${TWOSHOT:-1}
GATHER_PULL=${GATHER_PULL:-1}
if [ -n "${B12X_OVERLAY:-}" ]; then
    if [ ! -d "$B12X_OVERLAY/b12x_tree" ] || [ ! -f "$B12X_OVERLAY/b12x/__init__.py" ]; then
        echo "B12X_OVERLAY=$B12X_OVERLAY needs b12x_tree and the b12x package shim" >&2
        exit 1
    fi
    export PYTHONPATH="$B12X_OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
fi
PCIE="${B12X_OVERLAY:-/nonexistent}/b12x_tree/comm/pcie"
if [ "$TWOSHOT" = 1 ]; then
    if [ -z "${B12X_OVERLAY:-}" ] ||
       ! grep -qs '^def twoshot_pull_enabled(' "$PCIE/_collective_tuning.py" ||
       ! grep -qs 'if twoshot_pull_enabled():' "$PCIE/pcie_allreduce.py"; then
        echo "TWOSHOT=1 needs B12X_OVERLAY with flashinfer-pcie-twoshot-pull-world3.patch" >&2
        exit 1
    fi
fi
if [ "$GATHER_PULL" = 1 ]; then
    if [ -z "${B12X_OVERLAY:-}" ] ||
       ! grep -qs '^def _gather_pull_enabled(' "$PCIE/_dcp_a2a_cute.py" ||
       ! grep -qs 'gather_pull = _gather_pull_enabled(world_size)' "$PCIE/_dcp_a2a_cute.py"; then
        echo "GATHER_PULL=1 needs B12X_OVERLAY with flashinfer-dcp-gather-pull-world3.patch" >&2
        exit 1
    fi
    export B12X_PCIE_DCP_GATHER_PULL=auto
else
    export B12X_PCIE_DCP_GATHER_PULL=0
fi
# Default expert order: expert-order/ next to this script in the release folder. In the fork checkout the release
# order is tp3-tools/release/expert-orders/order-mix-provisional-exl3S (tp3-tools/release/expert-order/ there keeps the
# 20261116 order, which other scripts use); the same file serves both places.
DEFAULT_COUNTS=$HERE/expert-order
[ -d "$HERE/expert-orders/order-mix-provisional-exl3S" ] && DEFAULT_COUNTS=$HERE/expert-orders/order-mix-provisional-exl3S
if [ "${MARKOV_STAGE-1}" = 1 ] && [ "${MARKOV_HOST-1}" != 1 ]; then
    echo "MARKOV_STAGE=1 needs MARKOV_HOST=1 (it stages rows of the parked table)" >&2; exit 1
fi
NO_GEN_LOGPROBS=${NO_GEN_LOGPROBS-${FLARE_DS41_NO_GENERATION_LOGPROBS-0}}
DEFAULT_LOGPROB_EXCHANGE=1
if [ "$NO_GEN_LOGPROBS" = 1 ]; then
    DEFAULT_LOGPROB_EXCHANGE=0
fi
PREFILL_DMA=${PREFILL_DMA-1}
if [ "$PREFILL_DMA" = 1 ]; then
    DEFAULT_AR_ROWS=0
    DEFAULT_AR_PART_ROWS=0
    DEFAULT_ENGRAM_PART_ROWS=0
else
    DEFAULT_AR_ROWS=1024
    DEFAULT_AR_PART_ROWS=768
    DEFAULT_ENGRAM_PART_ROWS=768
fi
HOT_EFF=${HOT:-384}
if [[ "$HOT_EFF" =~ ^[0-9]+$ ]] && (( HOT_EFF >= 384 )); then
    DEFAULT_PARK=""
    DEFAULT_GLOBAL_HOT_BUDGET=0
    DEFAULT_BRRR_ALL_RESIDENT=1
    DEFAULT_BRRR_PARKED_HOT_R1P=""
    DEFAULT_TUNING_MARGIN_MIB=128
else
    DEFAULT_PARK="20-39"
    DEFAULT_GLOBAL_HOT_BUDGET=1
    DEFAULT_BRRR_ALL_RESIDENT=0
    DEFAULT_BRRR_PARKED_HOT_R1P=2
    DEFAULT_TUNING_MARGIN_MIB=""
fi
export FLARE_DS41_TP3_GRAPH_GIB=1 FLARE_DS41_HOST_EXPERT_LAYERS=${PARK-$DEFAULT_PARK} FLARE_DS41_HOT_EXPERTS=$HOT_EFF \
       FLARE_DS41_GLOBAL_HOT_BUDGET=${GLOBAL_HOT_BUDGET-$DEFAULT_GLOBAL_HOT_BUDGET} \
       FLARE_DS41_MERGED_BANK=1 FLARE_DS41_TP3_VOCAB_PARALLEL=1 \
       FLARE_DS41_EXPERT_COUNTS_DIR=${COUNTS:-$DEFAULT_COUNTS} HF_HUB_OFFLINE=1 \
       FLARE_DS41_BRRR_LAYERS=${BRRR_LAYERS:-0-39} FLARE_DS41_BRRR_DRAFT=${BRRR_DRAFT-1} FLARE_DS41_BRRR_CKPT="$CKPT" FLARE_DS41_BRRR_PARKED_MAX_ROWS=${PARKED_ROWS:-0} \
       FLARE_DS41_EMBED_HOST=1 FLARE_DS41_VISION_HOST="${FLARE_DS41_VISION_HOST:-1}" FLARE_DS41_VISION_STAGE="${FLARE_DS41_VISION_STAGE:-1}" \
       FLARE_DS41_PREFILL_DMA=$PREFILL_DMA \
       FLARE_DS41_AR_ROWS=${AR_ROWS-$DEFAULT_AR_ROWS} FLARE_DS41_ENGRAM_CHUNK_ROWS=${ENGRAM_CHUNK_ROWS-768} FLARE_DS41_SHARE_ENGRAM_RESIDUAL=1 \
       FLARE_DS41_AR_PART_ROWS=${AR_PART_ROWS-$DEFAULT_AR_PART_ROWS} FLARE_DS41_ENGRAM_PART_ROWS=${ENGRAM_PART_ROWS-$DEFAULT_ENGRAM_PART_ROWS} \
       FLARE_DS41_BRRR_WOA_UNEVEN=${WOA_UNEVEN:-1} FLARE_DS41_BRRR_WOA_SMALL=${WOA_SMALL:-0} \
       FLARE_DS41_VRAM_RECLAIM=${RECLAIM:-1} \
       FLARE_TUNE_SCRATCH_TOLERANCE=${FLARE_TUNE_SCRATCH_TOLERANCE-0.01} FLARE_TUNE_SCRATCH_MIN_SAVING_MIB=16 \
       CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG-:4096:2} \
       B12X_PCIE_TWOSHOT_PULL=$TWOSHOT B12X_MLA_DECODE_REMAINDER_STREAM=${ATTN:-1} B12X_MHC_PDL=${MHC_PDL:-1} \
       B12X_SM120_DSMEM_SPLIT=${B12X_SM120_DSMEM_SPLIT-1} \
       B12X_PCIE_TP2_PLAIN_REMOTE_PUSH=${B12X_PCIE_TP2_PLAIN_REMOTE_PUSH-0}
export FLARE_DS41_INDEX_SIDE_STREAM=${INDEX_SIDE-1} \
       FLARE_DS41_CONTEXT_SIDE_STREAM=${CONTEXT_SIDE-1} \
       FLARE_DS41_SHARD_MAIN_PROJ=${SHARD_MAIN_PROJ-0} \
       FLARE_DS41_PHASED_WG_L1_19=${PHASED_WG_L1_19-1} \
       FLARE_DS41_EMBED_ROWS=${EMBED_ROWS-1} \
       FLARE_DS41_MMA_PAD_ONCE=${PAD_ONCE-1} \
       FLARE_DS41_VISION_ARENA_HOST=${VISION_ARENA_HOST-1} \
       FLARE_DS41_MARKOV_EMBED_HOST=${MARKOV_HOST-1} \
       FLARE_DS41_MARKOV_STAGE_ROWS=${MARKOV_STAGE-1} \
       FLARE_DS41_MLA_DECODE_SPLITS=${MLA_SPLITS-18:10,37:5,47:4,62:3,94:2,96:3} \
       FLARE_DS41_MLA_H24=${H24-128:1} \
       FLARE_DS41_MLA_H24_BALANCED_SPLITS=${H24_BALANCED_SPLITS-0} \
       FLARE_DS41_MLA_H24_PREFILL=${H24_PREFILL-1} \
       FLARE_DS41_MLA_H24_PREFILL_PDL=${H24_PREFILL_PDL-1} \
       FLARE_DS41_MLA_H24_Q_ROPE=${H24_Q_ROPE-1} \
       FLARE_DS41_GLUE_PASS2=${GLUE2-1} \
       FLARE_EXPORT_SHARE_COMPUTED_OPERANDS=${SHARE_OPERANDS-1} \
       FLARE_DS41_ROTARY_ONCE=${ROTARY_ONCE-1} \
       FLARE_DS41_ROTARY_ONCE_PREFILL=${ROTARY_PREFILL-1} \
       FLARE_DS41_PIN_SMALL_QPROJ=${PIN_QPROJ-1} \
       FLARE_DS41_PIN_MID_QKV_NORM=${PIN_MID_QKV_NORM-1} \
       FLARE_DS41_INDEX_SIDE_PREFILL=${INDEX_SIDE_PREFILL-1} \
       FLARE_DS41_BRRR_PUSH=${BRRR_PUSH-1} \
       FLARE_DS41_BRRR_PUSH_V2=${BRRR_PUSH_V2-2} \
       FLARE_DS41_BRRR_ROPE_ANGLES=${BRRR_ROPE_ANGLES-1} \
       FLARE_DS41_BRRR_SKIP_PAD=${BRRR_SKIP_PAD-1} \
       FLARE_DS41_BRRR_COLD_BEFORE_SH1_ALL=${BRRR_COLD_BEFORE_SH1_ALL-0} \
       FLARE_DS41_BRRR_TWO_SHOT_MIN=${BRRR_TWO_SHOT_MIN-129} \
       FLARE_DS41_BRRR_SPIN_NS=${BRRR_SPIN_NS-0} \
       FLARE_DS41_ENGRAM_NO_READINESS_BARRIER=${ENGRAM_NO_READINESS_BARRIER-1} \
       FLARE_DS41_ENGRAM_FULL_PROJECTION=${ENGRAM_FULL_PROJECTION-1} \
       FLARE_DS41_ENGRAM_STAGING_HOST=${ENGRAM_STAGING_HOST-1} \
       FLARE_DS41_ENGRAM_PROJECTION_GATHER=${ENGRAM_PROJECTION_GATHER-1} \
       FLARE_DS41_ADMISSION_HISTOGRAM_HOST=${ADMISSION_HISTOGRAM_HOST-1} \
       FLARE_DS41_KV_RANK_MAJOR_OUT=${KV_RANK_MAJOR_OUT-1} \
       FLARE_DS41_A16_QKV=${A16_QKV-0} \
       FLARE_DS41_ZERO_REP_ATTENTION=${ZERO_REP_ATTENTION-1} \
       FLARE_FLAT_MEMORY_POOL=${FLAT_POOL-1} \
       FLARE_DS41_LOGPROB_SINGLE_EXCHANGE=${LOGPROB_ONE_EXCHANGE-$DEFAULT_LOGPROB_EXCHANGE} \
       FLARE_DS41_NO_GENERATION_LOGPROBS=$NO_GEN_LOGPROBS \
       FLARE_DS41_ENGRAM_LOCAL_LOOKUP=${ENGRAM_LOCAL_LOOKUP-1} \
       FLARE_DS41_ENGRAM_SIDE_LAYERS=${ENGRAM_SIDE-1,14}
if [ -n "${FLARE_DS41_ENGRAM_SIDE_LAYERS:-}" ]; then
    export FLARE_DS41_ENGRAM_SIDE_SPLIT=${ENGRAM_SIDE_SPLIT-1}
else
    export FLARE_DS41_ENGRAM_SIDE_SPLIT=0
fi
# Omitted optional wrapper switches leave the underlying settings in place.
[ "${LIBRARY_SCRATCH+x}" ] && export FLARE_EXPORT_LIBRARY_SCRATCH=$LIBRARY_SCRATCH
_eff_tuning_margin=${TUNING_MARGIN_MIB-$DEFAULT_TUNING_MARGIN_MIB}
if [ -n "$_eff_tuning_margin" ]; then
    export FLARE_EXPORT_TUNING_MARGIN_MIB=$_eff_tuning_margin
fi
[ "${MARKOV_TILE+x}" ] && export FLARE_DS41_MARKOV_TILE_ROWS=$MARKOV_TILE
[ "${DRAFT_VOCAB+x}" ] && export FLARE_DS41_DRAFT_VOCAB=$DRAFT_VOCAB
[ "${DRAFT_HEAD_PLANS+x}" ] && export FLARE_DS41_DRAFT_HEAD_PLANS=$DRAFT_HEAD_PLANS
export FLARE_DS41_BRRR_R1_M_THRESH=${BRRR_R1_M_THRESH-3}
export FLARE_DS41_BRRR_ALL_RESIDENT=${BRRR_ALL_RESIDENT-$DEFAULT_BRRR_ALL_RESIDENT}
_eff_parked_hot_r1p=${BRRR_PARKED_HOT_R1P-$DEFAULT_BRRR_PARKED_HOT_R1P}
if [ -n "$_eff_parked_hot_r1p" ]; then
    export FLARE_DS41_BRRR_PARKED_HOT_R1P=$_eff_parked_hot_r1p
else
    unset FLARE_DS41_BRRR_PARKED_HOT_R1P
fi
export FLARE_DS41_BRRR_WOB_KS24_MAXM=${BRRR_WOB_KS24_MAXM-96}
export FLARE_DS41_BRRR_SH1_EARLY=${BRRR_SH1_EARLY-1}
export FLARE_DS41_BRRR_R1P1_THRESH=${BRRR_R1P1_THRESH-24}
[ "${BRRR_GATE_KS+x}" ] && export FLARE_DS41_BRRR_GATE_KS=$BRRR_GATE_KS
export FLARE_PACKED_ALIGN_SM120=${PACKED_ALIGN_SM120-1}
export FLARE_DS41_PRUNE_WIDE_P64=${PRUNE_WIDE_P64-1}
export FLARE_DS41_VOCAB_FUSED_SUMMARY=${VOCAB_FUSED_SUMMARY-1}
export FLARE_DS41_DEFER_MHC_JOIN=${DEFER_MHC_JOIN-0}
export FLARE_DS41_PREFILL_SHARED_OVERLAP=${PREFILL_SHARED_OVERLAP-1}
export FLARE_DS41_PREFILL_SHARED_DEFER=${PREFILL_SHARED_DEFER-0}
export FLARE_DS41_FUSE_WINDOW_WRITER=${FUSE_WINDOW_WRITER-1}
export FLARE_DS41_SPLIT_SWA_H24=${SPLIT_SWA_H24-1}
export FLARE_DS41_MOE_RESERVE_SMS=${MOE_RESERVE_SMS-0}
# Wave 21.1 prefill fusions, zero-copy weight pre-pack, H24Prefill V2, and b12x W4A8/DMA/MLA toggles.
# B12X_PCIE_DMA_MEMOP_SYNC=1 uses CUDA Graph Node-12 (CU_GRAPH_NODE_TYPE_BATCH_MEM_OP), enabling MOE_RESERVE_SMS=0 cleanly.
export B12X_PCIE_DMA_MEMOP_SYNC=${B12X_PCIE_DMA_MEMOP_SYNC:-1} \
       B12X_MLA_PREFILL_PDL=${B12X_MLA_PREFILL_PDL:-1} \
       B12X_MOE_W4A8_PDL=${B12X_MOE_W4A8_PDL:-0} \
       B12X_MOE_W4A8_P1_N128=${B12X_MOE_W4A8_P1_N128:-0} \
       FLARE_DS41_WEIGHT_PREPACK=${FLARE_DS41_WEIGHT_PREPACK:-1} \
       FLARE_DS41_PREFILL_SHARED_PREINIT_SCATTER=${FLARE_DS41_PREFILL_SHARED_PREINIT_SCATTER:-1} \
       FLARE_DS41_PREFILL_STRIDED_FFN_A=${FLARE_DS41_PREFILL_STRIDED_FFN_A:-1} \
       FLARE_DS41_ROW_SHARD_INDEX_OVERLAP=${FLARE_DS41_ROW_SHARD_INDEX_OVERLAP:-1} \
       FLARE_DS41_MLA_H24_PREFILL_V2=${FLARE_DS41_MLA_H24_PREFILL_V2:-1} \
       FLARE_DS41_ASYM_WG_DMA=${FLARE_DS41_ASYM_WG_DMA:-1} \
       FLARE_DS41_INDEXER_QUERY_ROWS=${FLARE_DS41_INDEXER_QUERY_ROWS:-3072}
if [ "${RECLAIM:-}" = 0 ]; then
    export FLARE_DS41_SHARE_ENGRAM_TOKEN_MAP=$FLARE_DS41_VRAM_RECLAIM \
           FLARE_DS41_TRIM_VOCAB_GATHER=$FLARE_DS41_VRAM_RECLAIM \
           FLARE_DS41_SKIP_DRAFT_VOCAB_GATHER=$FLARE_DS41_VRAM_RECLAIM \
           FLARE_DS41_SHARE_VOCAB_COLUMNS=$FLARE_DS41_VRAM_RECLAIM
fi
if [ "${STEERING_PLAIN_ID+x}" ] || [ -n "${STEERING:-}" ]; then
    export FLARE_DS41_STEERING_PLAIN_IDENTITY=${STEERING_PLAIN_ID-1}
fi

# The row split check uses a Python operator available only in debug-serve.
[ -n "${FLARE_DS41_INDEX_ROW_SPLIT_CHECK:-}" ] && { echo "FLARE_DS41_INDEX_ROW_SPLIT_CHECK is debug-serve only" >&2; exit 2; }
PREFILL=${PREFILL:-18432}
if [ "$PREFILL" = 18432 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS+x}" ]; then
    export FLARE_DS41_PREFILL_GRAPHS=128,256,512,768,1536,2304,3072,4608,6144,8448,9216,12288,15360,18432
elif [ "$PREFILL" = 15360 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS+x}" ]; then
    export FLARE_DS41_PREFILL_GRAPHS=128,256,512,768,1536,2304,3072,4608,6144,8448,9216,12288,15360
elif [ "$PREFILL" = 12288 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS+x}" ]; then
    export FLARE_DS41_PREFILL_GRAPHS=128,256,512,768,1536,3072,4608,6144,8448,9216,12288
elif [ "$PREFILL" = 9216 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS+x}" ]; then
    export FLARE_DS41_PREFILL_GRAPHS=128,256,512,768,1536,3072,4608,6144,8448,9216
elif [ "$PREFILL" = 7680 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS+x}" ]; then
    export FLARE_DS41_PREFILL_GRAPHS=128,256,512,768,1536,3072,4608,6144,7680
fi
DEFAULT_SKIP_SUFFIX=
DEFAULT_IDX_SPLIT=
if [ "$PREFILL" = 18432 ] && [ "${FLARE_DS41_PREFILL_GRAPHS:-}" = "128,256,512,768,1536,2304,3072,4608,6144,8448,9216,12288,15360,18432" ]; then
    DEFAULT_SKIP_SUFFIX=18432
    DEFAULT_IDX_SPLIT=18432
elif [ "$PREFILL" = 15360 ] && [ "${FLARE_DS41_PREFILL_GRAPHS:-}" = "128,256,512,768,1536,2304,3072,4608,6144,8448,9216,12288,15360" ]; then
    DEFAULT_SKIP_SUFFIX=15360
    DEFAULT_IDX_SPLIT=15360
elif [ "$PREFILL" = 12288 ] && [ "${FLARE_DS41_PREFILL_GRAPHS:-}" = "128,256,512,768,1536,3072,4608,6144,8448,9216,12288" ]; then
    DEFAULT_SKIP_SUFFIX=12288
    DEFAULT_IDX_SPLIT=12288
elif [ "$PREFILL" = 9216 ] && [ "${FLARE_DS41_PREFILL_GRAPHS:-}" = "128,256,512,768,1536,3072,4608,6144,8448,9216" ]; then
    DEFAULT_SKIP_SUFFIX=9216
    DEFAULT_IDX_SPLIT=9216
elif [ "$PREFILL" = 7680 ] && [ "${FLARE_DS41_PREFILL_GRAPHS:-}" = "128,256,512,768,1536,3072,4608,6144,7680" ]; then
    DEFAULT_SKIP_SUFFIX=3072,4608,6144,7680
    DEFAULT_IDX_SPLIT=7680
elif [ "$PREFILL" = 3840 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS:-}" ]; then
    DEFAULT_SKIP_SUFFIX=3072,3584,3840
    DEFAULT_IDX_SPLIT=3840
elif [ "$PREFILL" = 4096 ] && [ -z "${FLARE_DS41_PREFILL_GRAPHS:-}" ]; then
    DEFAULT_SKIP_SUFFIX=3072,3584,4096
    DEFAULT_IDX_SPLIT=4096
elif [ -z "${SKIP_SUFFIX+x}" ] || [ -z "${IDX_SPLIT+x}" ]; then
    if ! _prefill_defaults=$("${IGNITION_PYTHON:-.venv/bin/python}" - "$PREFILL" "${FLARE_DS41_PREFILL_GRAPHS:-}" <<'PY'
import sys

from ignition.components.capacity import prefill_capacities
from hyperflare_recipes.recipes.deepseek41.tp3_config import parse_capacities

try:
    chunk = int(sys.argv[1])
    selected = parse_capacities(sys.argv[2])
except ValueError:
    # Ignition reports invalid arguments and graph capacities during configuration.
    print("- -")
    sys.exit()
captured = set(prefill_capacities(chunk))
if selected is not None:
    if chunk % 768 == 0:
        captured.update(range(768, chunk + 1, 768))
    captured &= set(selected)
skip = ",".join(str(c) for c in (3072, 3584, 3840, 4096, 4608, 5376, 6144, 7680, 9216, 12288, 15360, 18432) if c in captured) or "-"
idx = str(chunk) if chunk in (3840, 4096, 4608, 5376, 6144, 7680, 9216, 12288, 15360, 18432) and chunk in captured else "-"
print(skip, idx)
PY
    ); then
        echo "failed to compute prefill defaults for PREFILL=$PREFILL using ${IGNITION_PYTHON:-.venv/bin/python}" >&2
        exit 1
    fi
    read -r DEFAULT_SKIP_SUFFIX DEFAULT_IDX_SPLIT <<< "$_prefill_defaults"
    [ "$DEFAULT_SKIP_SUFFIX" = "-" ] && DEFAULT_SKIP_SUFFIX=
    [ "$DEFAULT_IDX_SPLIT" = "-" ] && DEFAULT_IDX_SPLIT=
fi
ROW_SHARD_PREFILL=${ROW_SHARD_PREFILL-1}
ROW_SHARD_ATTENTION=${ROW_SHARD_ATTENTION-$ROW_SHARD_PREFILL}
if [ "$ROW_SHARD_ATTENTION" = 1 ] && [ "$ROW_SHARD_PREFILL" != 1 ]; then
    echo "ROW_SHARD_ATTENTION=1 requires ROW_SHARD_PREFILL=1" >&2; exit 2
fi
if [ "$ROW_SHARD_PREFILL" = 1 ] && [[ "$PREFILL" =~ ^[0-9]+$ ]] && (( PREFILL % 768 != 0 )); then
    echo "ROW_SHARD_PREFILL=1 on TP3 requires PREFILL to be a multiple of 768 (got $PREFILL; e.g. 7680, 9216, 12288, 15360, or 18432)" >&2
    exit 2
fi
if [ "$ROW_SHARD_ATTENTION" = 1 ]; then
    DEFAULT_IDX_SPLIT=
fi
export FLARE_DS41_PREFILL_SKIP_SUFFIX=${SKIP_SUFFIX-$DEFAULT_SKIP_SUFFIX}
export FLARE_DS41_INDEX_ROW_SPLIT=${IDX_SPLIT-$DEFAULT_IDX_SPLIT}
if [[ "$FLARE_DS41_INDEX_ROW_SPLIT" =~ ^[[:space:]]*(0)?[[:space:]]*$ ]]; then
    unset FLARE_DS41_INDEX_ROW_SPLIT_MIN_CTX FLARE_DS41_INDEX_ROW_SPLIT_VARIANTS
else
    export FLARE_DS41_INDEX_ROW_SPLIT_MIN_CTX=${IDX_SPLIT_MIN_CTX-}
    if [ -z "$FLARE_DS41_INDEX_ROW_SPLIT_MIN_CTX" ]; then
        unset FLARE_DS41_INDEX_ROW_SPLIT_VARIANTS
    elif [ "${IDX_SPLIT_VARIANTS+x}" ]; then
        export FLARE_DS41_INDEX_ROW_SPLIT_VARIANTS=$IDX_SPLIT_VARIANTS
    fi
fi
DRAFT_HEAD_QUANT=${DRAFT_HEAD_QUANT-nvfp4}
DRAFT_HEAD_FLAG=()
case "$DRAFT_HEAD_QUANT" in
    nvfp4|mxfp8) DRAFT_HEAD_FLAG=(--draft-head-quantization "$DRAFT_HEAD_QUANT") ;;
    ""|none|bf16) ;;
    *) echo "DRAFT_HEAD_QUANT must be nvfp4, mxfp8, bf16, none, or empty (got $DRAFT_HEAD_QUANT)" >&2; exit 2 ;;
esac
if [ -n "${DRAFT_VOCAB:-}" ] && [ "$DRAFT_HEAD_QUANT" != nvfp4 ]; then
    echo "DRAFT_VOCAB requires DRAFT_HEAD_QUANT=nvfp4" >&2; exit 2
fi
if [ -z "${IGNITION_PYTHON:-}" ] && [ -x .venv/bin/ignition ]; then
    IGNITION_CMD=(.venv/bin/ignition)
else
    IGNITION_CMD=("${IGNITION_PYTHON:-.venv/bin/python}" -m hyperflare_recipes.cli)
fi
ROW_SHARD_FLAG=()
[ "$ROW_SHARD_PREFILL" = 1 ] && ROW_SHARD_FLAG+=(--row-shard-prefill)
[ "$ROW_SHARD_ATTENTION" = 1 ] && ROW_SHARD_FLAG+=(--row-shard-attention)
exec "${IGNITION_CMD[@]}" export "$CKPT" --gpus "${GPUS:-0,1,2}" --max-concurrency "${MAXC:-16}" \
  --prefill-chunk-size "$PREFILL" --mtp-draft-tokens "${DRAFTS:-5}" "${DRAFT_HEAD_FLAG[@]}" \
  --markov-head-quantization fp8 --vocabulary-parallel-sampling --mtp-only --verbose \
  ${COMPILE_WORKERS:+--compile-workers "$COMPILE_WORKERS"} ${CONFIG:+--config "$CONFIG"} \
  "${ROW_SHARD_FLAG[@]}" \
  ${STEERING:+--steering-sidecar "$STEERING"} "$@"
