# Build, Export, and Serve Guide — Wave 12.1 (`v0.8.0`)

← Back to [README.md](README.md) · See also [BENCHMARKS.md](BENCHMARKS.md) · [PATCHES.md](PATCHES.md)

---

## 1. Hardware and System Requirements

- **GPUs:** `3×` NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7 per GPU, `288 GB` total VRAM, `SM120`, PCIe Gen5 x16 P2P, `ECC OFF`, `188` SMs per GPU).
- **Host CPU and Memory:** Single-NUMA AMD Threadripper PRO 7965WX (`24` physical cores across `4` L3 cache domains, `251 GiB` `DDR5-6000 EXPO`).
  - Default serving (`ENGRAM_RAM=1`, `PREFIX_CACHE=12G`) pins **`188.8 GiB`** of lossless FP8 Engram tables plus `12 GiB` host prefix cache in RAM (`ulimit -l unlimited` required).
  - Lower-RAM hosts can set `ENGRAM_RAM=0` (`ENGRAM_CACHE=32GiB` on NVMe) or enable `ENGRAM_COMPACT=1` (lossless 224-byte AVX-512 codec, saving `~28.5 GiB` host RAM).
- **Checkpoint:** `DeepSeek-V4.1-Flash-1214` (40 layers, 384 routed MXFP4 experts, 6 experts per token, 3 DSpark MTP draft layers, full vision encoder).
- **Zero Custom Tuning Env Vars:** No `FLARE_*` or `B12X_*` tuning overrides are required for export or serving.

---

## 2. Clone Repositories, Apply Pinned Patches, and Build `flare`

Exact upstream base commits and SHA-256 checksums are recorded in [patches/BASE_SHAS.txt](patches/BASE_SHAS.txt) and summarized in [PATCHES.md](PATCHES.md).

```bash
KIT_DIR=/path/to/ds41-tp3-wave12_1

# 1. local-inference-lab/flashinfer (SM120a kernels: Pure-F2 pure-LUT half-pair
#    overlap, LUT/epoch overlap, F2 Phase 1 3-block hoist, 8-warp register-resident
#    4-pass radix DCP TopK, 188-SM single-split dense indexer, 80-CTA mHC + split
#    finalizer, 4-warp ReduceNorm, CSF v2a, BF12+CSR, compact 32x32 scales)
git clone https://github.com/local-inference-lab/flashinfer.git
git -C flashinfer checkout 5c91d2427532c145ba40ab4b87d115b28ee61785
git -C flashinfer apply --check "$KIT_DIR/patches/flashinfer-wave12_1.patch"
git -C flashinfer apply         "$KIT_DIR/patches/flashinfer-wave12_1.patch"

# 2. local-inference-lab/hyperflare-recipes (TP=3 DCP=3 recipe, dual-depth MTP-5/7,
#    B=32 D=4 persistent cap, zero-draft skip & final-layer draft pruning, split-SWA
#    H24 + 40-layer fused SWA verify write, unique-token deduplicated host embedding,
#    Non-F2 Small-M L2 prefetch gating, compact 32x32 dense FP8 scales, Pure-F2)
git clone https://github.com/local-inference-lab/hyperflare-recipes.git
git -C hyperflare-recipes checkout 02f3c60f5ad0c2100998118465c1cd153e12b087
git -C hyperflare-recipes apply --check "$KIT_DIR/patches/hyperflare-recipes-wave12_1.patch"
git -C hyperflare-recipes apply         "$KIT_DIR/patches/hyperflare-recipes-wave12_1.patch"

# 3. NVIDIA/hyperflare-inference (v0.8.0 runtime + safe-first KV allocator, bounded-
#    delta packed terminal prefill, uncensored conditional-tail speculative forecasting,
#    --no-reserve-kv-codec-sms, Helios host pipeline overlap, capture-scratch lending,
#    CCD L3-domain pinning, X86Wait, Codec224, shared-prefix coalescing)
git clone https://github.com/NVIDIA/hyperflare-inference.git
git -C hyperflare-inference checkout 73a95ac8c240535f869a648079dcdf17b6620189
git -C hyperflare-inference apply --check "$KIT_DIR/patches/hyperflare-inference-v080-wave12_1.patch"
git -C hyperflare-inference apply         "$KIT_DIR/patches/hyperflare-inference-v080-wave12_1.patch"
cargo build --manifest-path hyperflare-inference/Cargo.toml --release --bin flare
```

Install `flashinfer` (`b12x`) and `hyperflare-recipes` into your Hyperflare Python environment (`PYTHONPATH` or editable `pip install --no-build-isolation --no-deps -e`). If running from a fresh `flashinfer` git checkout or worktree, verify that `flashinfer/data/{cccl,csrc,cutlass,include,spdlog}` resolves cleanly to the tree and installed CUTLASS/CCCL headers.

---

## 3. Export Cores (Strictly at Stock `600W`, `0/0` Offsets)

Reset all 3 GPUs to **stock `600W` (`0` MHz core / `0` MHz memory offset)** with zero competing GPU processes before exporting (see [Section 5](#5-clock-and-power-profiles-525w-oc-daily-vs-600w-oc-bench)).

```bash
# Export Native MXFP4 (Non-F2, 9.16M static KV, dual-depth MTP-5/7, 188-SM grid)
CHECKPOINT_DIR=<CHECKPOINT_DIR> ./scripts/export-nonf2.sh

# Export Lossless Pure-F2 (25.35M static KV, dual-depth MTP-5/7, 188-SM grid)
CHECKPOINT_DIR=<CHECKPOINT_DIR> ./scripts/export-f2.sh
```

### Reference Export Scripts & Wall Times
| Variant | Script | Key Export Flags | Wall Time (Warm Cache) | Fixed Allocation / Rank |
|---|---|---|---|---:|
| **Non-F2** | [scripts/export-nonf2.sh](scripts/export-nonf2.sh) | `--no-reserve-kv-codec-sms --mtp-draft-tokens 7 --max-concurrency 32 --expert-scale-compression csf --compact-32x32-scales --lm-head-quantization bf12 --decode-l2-prefetch qkva_qb --dcp --dcp-kv-dedup --dcp-tiled-carry-reuse` | `~80 min` (`4,813 s`) | `92.30 GiB` |
| **Pure-F2** | [scripts/export-f2.sh](scripts/export-f2.sh) | Same + `--csf-v2a --moe-weight-compression f2` | `~41 min` (`2,431 s`) | `87.82 GiB` |

Note on `--decode-l2-prefetch qkva_qb`: Both variants pass `qkva_qb`; for Native MXFP4 (`Non-F2`), the persistent decode planner automatically gates exit L2 prefetch off on uncompressed Small-M buckets (`M <= 16`) and applies `qkva_qb` on Mid-M buckets, whereas `Pure-F2` applies `qkva_qb` across both Small-M and Mid-M buckets.

Both scripts accept overrides via environment variables (`IGNITION`, `GPUS`, `COMPILE_WORKERS`, `MAX_CONCURRENCY`, `PREFILL_CHUNK_SIZE`, `MTP_DRAFT_TOKENS`, `SPEC_TOKEN_CAPACITY`, `SPEC_GRAPH_BUDGET`, `IMAGE_CONCURRENCY`, `AUTOTUNE_EFFORT`) and forward additional CLI arguments (such as `--config <FLARE_TOML>`, `--publisher-key <KEY_JSON>`, or `--repo-id <REPO_ID>`).

---

## 4. Serve and Switch `MTP-5` ↔ `MTP-7` Without Re-Exporting

Both exported cores contain dual-depth verification graphs (`170` graphs/rank, `360` uploaded execution graphs) and switch draft depth directly via `--mtp-draft-tokens` (`DRAFTS=7` or `DRAFTS=5`):

```bash
# Native MXFP4 Non-F2 (9.16M static KV, 512 snapshots, ~48 s cold boot)
CORE_PATH=<NONF2_CORE_PATH> DRAFTS=7 ./scripts/serve-nonf2.sh   # MTP-7 headline (default)
CORE_PATH=<NONF2_CORE_PATH> DRAFTS=5 ./scripts/serve-nonf2.sh   # MTP-5 1:1 mode (same core)

# Lossless Pure-F2 (25.35M static KV, 1,787 snapshots, ~47 s cold boot)
CORE_PATH=<F2_CORE_PATH>    DRAFTS=7 ./scripts/serve-f2.sh      # MTP-7 headline (default)
CORE_PATH=<F2_CORE_PATH>    DRAFTS=5 ./scripts/serve-f2.sh      # MTP-5 1:1 mode (same core)
```

### Serve Script Environment Overrides
Both [scripts/serve-nonf2.sh](scripts/serve-nonf2.sh) and [scripts/serve-f2.sh](scripts/serve-f2.sh) support:

| Variable | Default | Description |
|---|---|---|
| `FLARE` | `flare` | Path to compiled Wave 12.1 (`v0.8.0`) `flare` binary |
| `CORE_PATH` | *(required)* | Exported `gb202-tp3-*` core directory |
| `DRAFTS` | `7` | Runtime speculation depth (`7` or `5`, no re-export required) |
| `GPUS` | `0,1,2` | GPU indices |
| `HOST` / `PORT` | `127.0.0.1` / `15015` | Bind address and port |
| `PREFIX_CACHE` | `12G` | Host prefix-cache RAM (`--prefix-cache-memory`) |
| `ENGRAM_RAM` | `1` | `1` holds `188.8 GiB` lossless FP8 Engram in RAM; `0` uses NVMe (`ENGRAM_CACHE=32GiB`) |
| `ENGRAM_COMPACT` | `0` | `1` enables lossless 224-byte AVX-512 RAM Engram codec (`~-28.5 GiB` host RAM) |
| `HEADROOM_MIB` | `16` | `--memory-limit -<N>M` VRAM headroom |
| `KV_EXTEND` | `off` | `--kv-cache-extend` setting (`off` keeps static all-VRAM KV) |
| `ALPHA` | `1.0` | `--mtp-adaptive-verification-alpha` |
| `SCHEDULER` | `interactive` | `--scheduler-policy` |

---

## 5. Clock and Power Profiles (`525W OC` Daily vs. `600W OC` Bench)

> **Safety invariant:** Never change GPU clocks or VF offsets while `flare` or `ignition` is running. Confirm `0` active compute processes and `< 1,500 MiB` used VRAM per GPU first. Always lock a temporary low ceiling (`1200..1500 MHz`) and verify clocks drop to `<= 1600 MHz` **before** applying `+900 MHz` core VF offsets; applying high positive offsets while GPUs sit in high boost states can trigger a GSP PMU halt (`Xid 62`).

```bash
# Step 1 — Reset to stock 600W (required before any ignition export)
sudo nvoc -d 0,1,2 reset
sudo nvidia-smi -i 0,1,2 -rgc
sudo nvidia-smi -i 0,1,2 -rmc
sudo nvoc -d 0,1,2 -p 100

# Step 2A — Daily Quiet Profile: 525W OC (1200..2850 MHz, +900 core / +6000 mem)
sudo nvidia-smi -i 0,1,2 -pl 525
sudo nvoc -d 0,1,2 -c 1200,1500
# Verify all GPUs report clocks.gr <= 1600 MHz before running the next line:
nvidia-smi -i 0,1,2 --query-gpu=index,clocks.gr --format=csv,noheader
sudo nvoc -d 0,1,2 -o 900 -m 6000
sudo nvoc -d 0,1,2 -c 1200,2850

# Step 2B — Benchmark Max Profile: 600W OC (1200..2850 MHz, +900 core / +6000 mem)
sudo nvidia-smi -i 0,1,2 -pl 600
sudo nvoc -d 0,1,2 -c 1200,1500
nvidia-smi -i 0,1,2 --query-gpu=index,clocks.gr --format=csv,noheader
sudo nvoc -d 0,1,2 -o 900 -m 6000
sudo nvoc -d 0,1,2 -c 1200,2850
```
