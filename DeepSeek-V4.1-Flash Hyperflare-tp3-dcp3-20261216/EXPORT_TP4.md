# Exporting & Testing Wave 47.4 on `TP=4` (and `DCP=2/3/4`)

> **Status:** Untested on physical 4-GPU hardware (our testbed is `3 × RTX PRO 6000 Blackwell`). All Wave 47.4 `DCP=2/3/4` kernels and runtime paths — including `page_tokens = 256 / 384 / 512`, `TP=4` mirrored `{0,1}` / `{2,3}` subgroup IPC (`PeerStorage.for_group` + `coordinator.register_group`), dynamic CuTe P2P `PCIeDCPKVReconstruct` with planar SoA MXFP4 index support (`planar_index=True`, `0` spills across `world ∈ {2,3,4}`), zero-DMA raw-`int32` `PCIeSmP2PAllGather`, fused 1-op `_fused_owner_topk_kernel`, contiguous per-rank packed `PCIeDCPKVGather` (`SUPPORTED_WORLD_SIZES = (2, 3, 4, 6, 8, 16)`), and `already_mapped` guards — are dual-audited and CPU + CUDA parity unit-tested (`world ∈ {2,3,4} × ratio ∈ {1,2}`).

## 1. What `TP=4` Gets From Wave 47.4

Following upstream's exact `gb202-tp4` serving envelope (**`--mtp-draft-tokens 7`**, **`--max-concurrency 64`**, **`--prefill-chunk-size 16384`**, **`--speculative-token-capacity 256`**, **`--speculative-graph-budget 80`**, full multimodal vision **`--image-concurrency 4`**), applying the 3 pinned Wave 47.4 patches in `tp3-patches/` (or cloning the `wave47.4-dcp3` branches — see [EXPORT.md](EXPORT.md)) adds:

- **Wave 47.4 Core & Host Upgrades (all `DCP_DEGREE` values):**
  - `PinnedWakeWords` `cuStreamWriteValue64_v2` host sync in `ThreadedExecutor` + `AsyncTransfer` (`79×–135×` fewer `cuEventQuery` calls, `67×` lower max `C=16` host dispatch stalls), x86_64 `MWAITX`/`UMWAIT` (`58–64°C` CPU), `lazy_graphs.rs` deferred CUDA graphs, merged `#1142` hybrid RAM+disk Engram, merged `#235` A4 prefill spill elimination, `Ds41FastTokenizer`, and Sweep A `FI #548`-twin last-CTA PDL guards.
- **Wave 47.4 Architecture B `DCP` Kernel Upgrades (`DCP_DEGREE=2` or `4`):**
  - **Planar SoA MXFP4 Index-Page Fix ([PR #1](https://github.com/AzallazA/hyperflare-recipes/pull/1)):** Bit-exact `[P*64 E2M1 data | P*4 UE8M0 scales]` reconstruction across both Triton/CPU and CuTe P2P (`PCIeDCPKVReconstruct`), plus `already_mapped` guards in `fused_mxfp8_wo` (`--mla-compute-mode auto`).
  - **Dynamic CuTe P2P `PCIeDCPKVReconstruct`:** `15×` faster `32K` recon (`0.28%` of prefill) and `22×` faster `8K` recon vs Wave 47.3 DMA+Triton, unlocking prefill DMA overlap on `L2/L8/L14`.
  - **Fused 1-op `_fused_owner_topk_kernel` + zero-DMA raw-`int32` `PCIeSmP2PAllGather` + packed `PCIeDCPKVGather` + A2 follower reuse:** `-107` kernels/step and `-22.3%` pure-DCP decode overhead.
- **`DCP=2` on `TP=4` (`--dcp-degree 2`, `page_tokens = 256`):** Splits the 4 GPUs into two mirrored 2-GPU DCP subgroups (`{0, 1}` and `{2, 3}`) via `PeerStorage.for_group(subgroup)` — **zero cross-pair KV traffic** (ideal for dual-socket `2+2` GPU rigs!), analytically doubling default static KV to **`~44.7M` lossless KV tokens**.
- **`DCP=4` on `TP=4` (`--dcp` / `--dcp-degree 4`, `page_tokens = 512`):** Shards MLA KV pages across all 4 GPUs (`1/4` KV per rank, exact `1,048,576`-token context aligned to `512`!). Analytically projected to expand default static KV from `~22.4M` to **`~88–89M` lossless KV tokens** (`~3.97×`) with **`--elastic-scratch-vmm` default OFF**.
- **`DCP=2` on `TP=2` or `DCP=3` on `TP=3`:** Same `--dcp` / `--dcp-degree` flag works for any `dcp_degree in (2, 3, 4)` dividing `world_size`. *(Note: `TP=2` lossless MXFP4 requires `--enable-offload` / `--pool-vram` or TrellisMX/EXL3 weights.)*

## 2. Export Commands (`export_tp4.sh`)

First apply the 3 Wave 47.4 patches from `tp3-patches/` (or clone `wave47.4-dcp3` branches) as shown in [EXPORT.md](EXPORT.md), then choose **`DCP_DEGREE=1` (Non-DCP)**, **`DCP_DEGREE=2` (`DCP=2` pairs `{0,1}/{2,3}`)**, or **`DCP_DEGREE=4` (`DCP=4`, default)**:

```bash
# 1. TP=4 Non-DCP control (upstream MTP=7, C=64, 16384 chunk + Wave 47.4 optimizations)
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

If you test Wave 47.4 on `TP=4` (`DCP=1`, `DCP=2`, or `DCP=4`), please report:
1. Boot log (`Allocate cache.` line showing default static KV pages & tokens, plus `lazy prefill / lazy spec` reserve).
2. `600W` Stock (`0/0`) prefill (`8K / 32K / 64K / 128K / 256K`) and `C=1 / C=4 / C=16 / C=64` decode (`tok/s` and `verif/s`).
3. `estonia` (`60`), `hotel` (`60`), `lavd` (`20`), `bench_workloads.py` (`batched_prefill,mixed,agentic,long_512k,vision`), and `XID_DELTA`.
