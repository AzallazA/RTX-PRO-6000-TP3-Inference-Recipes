# Exporting & Testing Wave 47.3 on `TP=4` (and `DCP=2/3/4`)

> **Status:** Untested on physical 4-GPU or 2-GPU hardware (our testbed is `3 × RTX PRO 6000 Blackwell`). All `DCP=2/3/4` geometry, alignment (`page_tokens = 256 / 384 / 512`), `TP=4` subgroup IPC (`{0,1}` / `{2,3}` via `PeerStorage.for_group`), `TP=2` MXFP4 `tiered_offload` / TrellisMX `staged_row_shard_max_tokens = 0` + Active-KV `dcp_recon_runtime` fallback, and `PCIeDCPKVGather` kernels (`SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 16)`) are unlocked, Carbon-audited, and CPU + 4-rank simulated oracle unit-tested (`64/64` tests passing in `hyperflare-recipes`).

## 1. What `TP=4` Gets From This Fork

Following upstream's exact `gb202-tp4` serving envelope (**`--mtp-draft-tokens 7`**, **`--max-concurrency 64`**, **`--prefill-chunk-size 16384`**, **`--speculative-token-capacity 256`**, **`--speculative-graph-budget 80`**, full multimodal vision **`--image-concurrency 4`**), applying the 3 pinned patches in `tp3-patches/` adds:

- **Non-DCP `TP=4` (`DCP_DEGREE=1` / `USE_DCP=0`):** All of our non-DCP SM120 kernel, host-loop, and runtime wins on top of upstream `TP=4` — `lazy_graphs.rs` deferred CUDA graphs, x86_64 `MWAITX`/`UMWAIT` (`58–64°C` CPU), `Ds41FastTokenizer`, guarded 2-frame `Init → Chunk0` pipelining, Sweep A `FI #548`-twin last-CTA PDL guards, and `.cs` L2-streaming PCIe DMA.
- **`DCP=2` on `TP=4` (`--dcp-degree 2`, `page_tokens = 256`):** Splits the 4 GPUs into two mirrored 2-GPU DCP subgroups (`{0, 1}` and `{2, 3}`) via `PeerStorage.for_group(subgroup)` — **zero cross-pair KV traffic** (ideal for dual-socket `2+2` GPU rigs!), analytically doubling default static KV to **`~44.7M` lossless KV tokens**.
- **`DCP=4` on `TP=4` (`--dcp` / `--dcp-degree 4`, `page_tokens = 512`):** Shards MLA KV pages across all 4 GPUs (`1/4` KV per rank, exact `1,048,576`-token context aligned to `512`!). Analytically projected to expand default static KV from `~22.4M` to **`~88–89M` lossless KV tokens** (`~3.97×`) with **`--elastic-scratch-vmm` default OFF**.
- **`DCP=2` on `TP=2` or `DCP=3` on `TP=3`:** Same `--dcp` / `--dcp-degree` flag works for any `dcp_degree in (2, 3, 4)` dividing `world_size`. *(Note: `TP=2` lossless MXFP4 requires `--enable-offload` / `--pool-vram` or TrellisMX/EXL3 weights.)*

## 2. Export Commands (`export_tp4.sh`)

First apply the 3 patches from `tp3-patches/` as shown in [EXPORT.md](EXPORT.md), then choose **`DCP_DEGREE=1` (Non-DCP)**, **`DCP_DEGREE=2` (`DCP=2` pairs `{0,1}/{2,3}`)**, or **`DCP_DEGREE=4` (`DCP=4`, default)**:

```bash
# 1. TP=4 Non-DCP control (upstream MTP=7, C=64, 16384 chunk + our fork optimizations)
DCP_DEGREE=1 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export_tp4.sh

# 2. TP=4 Architecture B DCP=2 (paired {0,1} & {2,3} subgroups, page_tokens=256, ~44.7M KV)
DCP_DEGREE=2 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export_tp4.sh

# 3. TP=4 Architecture B DCP=4 (full 4-GPU sharding, page_tokens=512, ~88.8M KV)
DCP_DEGREE=4 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export_tp4.sh

# Optional: override prefill chunk size (e.g. 18432, also 512-aligned) or reuse cached weights
DCP_DEGREE=4 PREFILL_CHUNK=18432 REUSE_WEIGHTS=1 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export_tp4.sh
```

## 3. Serve & Verify Commands (`serve_tp4.sh`)

`--elastic-scratch-vmm` is **DEFAULT OFF** in `flare-core` (`elastic_scratch_vmm: false`).

```bash
# Serve TP=4 (MTP=7 adaptive, C=64, budget 256, default OFF elastic VMM)
FLARE_BIN=./flare-core/flare-cli/target/release/flare \
CORE_DIR=/path/to/exported/gb202-tp4-... \
./serve_tp4.sh

# Run our custom multi-workload + 512K + vision + fixed-draft verification suite
python3 ./bench_workloads.py --url http://127.0.0.1:15015 --model DeepSeek-V4.1-Flash
```

## 4. What To Report Back on `TP=4`

If you test `TP=4` (Non-DCP or `DCP=4`), please report:
1. Boot log (`Allocate cache.` line showing default static KV pages & tokens, plus `lazy prefill / lazy spec` reserve).
2. `600W` Stock (`0/0`) prefill (`8K / 32K / 64K / 128K / 256K`) and `C=1 / C=2 / C=16 / C=64` decode.
3. `hotel` (`60`), `lavd` (`20`), `bench_workloads.py` (`batched_prefill,mixed,agentic,long_512k,vision`), and `XID_DELTA`.
