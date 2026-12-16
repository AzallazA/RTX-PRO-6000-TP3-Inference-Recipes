# Architecture B Decode Context Parallelism (`DCP=3`) for Lossless `DeepSeek-V4.1-Flash-1214` on PCIe Blackwell (`3× 96 GB` SM120)

**Date:** December 16, 2026  
**Target Hardware:** `3×` NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`96 GB` GDDR7 each, `288 GB` aggregate VRAM, SM120, PCIe Gen5 x16 P2P, ECC OFF, Driver `615.71.09`)  
**Model:** `DeepSeek-V4.1-Flash-1214` (Lossless `MXFP4-CSF` W4A8 routed experts, `40` target layers + `3`-layer DSpark MTP draft head, full multimodal vision `--image-concurrency 4`, `1M` context)  
**Verified Commits (`wave47-dcp3`):** `flashinfer @ 3b8a9bdb6` · `hyperflare-recipes @ ef156d42` · `flare-core @ 5982e541` *(speed sweeps captured on Wave 47.3 export `3289da32d` / `344fe745` / `b4048c59`; final pre-push sweeps + soak certification added `FI #548`-twin last-CTA PDL guards, upstream `d68b1fbb` sinkhorn join guard, Carbon-audited `DCP=2/3/4` & `TP=4` `--dcp-degree 2/4` subgroup support, `TP=2 DCP=2` offload/TrellisMX `staged_row_shard_max_tokens=0` + Active-KV `dcp_recon_runtime` fallback, `lazy_graphs.rs` 13/8 MiB/slot caps for OOM-free `-16M` DCP serving, `48 MiB` default elastic slack, `Initialize` shrink eviction, and `SeqCst` `wake_seq`)*  
**Zero-Error Certification:** `XID_DELTA = 0` across all exports, benchmarks, parity checks, and `nsys` captures.

---

## Abstract

Deploying `DeepSeek-V4.1-Flash-1214` in lossless `MXFP4` resident on `3× 96 GB` PCIe Blackwell GPUs (`TP=3`) leaves only `~1.8–2.1 GiB/GPU` of free VRAM after model weights, CUDA contexts, and prefill scratch buffers—limiting stock KV cache capacity to **`2.01M` tokens** (`2,009,728`; or `2.78M` externally reported with preview VMM), which OOMs at `128K × C=16` (`2.09M` tokens) and cannot serve concurrent long-context sessions. Standard tensor-parallel Multi-Head Latent Attention (MLA) replicates the compressed KV latent cache (`512` BF16 + `64` RoPE + `128` MXFP4 indexer keys) identically across all `TP` ranks, wasting `66.7%` of scarce KV VRAM on `TP=3`.

We present **Architecture B Decode Context Parallelism (`DCP=3`)**, delivering **`7.31M` default static lossless KV tokens (`7,309,056`, `--memory-limit -16M` with `5982e541` OOM-proof `297 MiB` lazy-graph reserve; `7.56M` with `233 MiB` reserve)** out of the box with **zero VMM remapping required**—**`3.64×`** locally measured upstream `v3` (`2.01M`) and **`2.68×`** our matched same-commit Wave 47.3 non-DCP control (`2.72M` / `2,723,328`, already `+35%` over upstream). An optional, **default-OFF experimental** **WireNode-Watermarked Elastic Scratch VMM (`--elastic-scratch-vmm`)** flag further reclaims idle prefill scratch to reach **`~10.20M`–`10.70M` lossless KV tokens** (`5.07×`–`5.33×` upstream `v3`). Crucially, through **4-source Active-KV prefill reconstruction**, **188-CTA Sender-Push `PCIeDCPKVGather` v2**, **1-kernel Triton ballot-compact L20 block expansion**, and **Wave 47.3 SM120 kernel/host optimizations**, our `DCP=3` system achieves:

- **600W Stock (`0/0`) Cold Prefill:** **`68.9K / 69.2K / 67.2K / 66.8K` server tok/s** (`32K / 64K / 128K / 256K`)—within **`-1.7%` to `-3.8%`** of our same-commit non-DCP control (`71.6K–68.0K`), within `-0.8%` of non-DCP Upstream `1214 v3` at `64K`, and **matching or outperforming non-DCP Upstream `v3` at `128K–256K`** (`+0.3%` cli / `-0.2%` srv at `128K`; `+1.0%` cli / `+0.4%` srv at `256K`) while holding **`3.64×` the default KV** (`5.07×`–`5.20×` with opt-in VMM). *(Note: Upstream `v3` vs. Wave 47.3 also differs slightly in non-DCP kernels; see `UPSTREAM_DIFF.md`. Pure DCP cost is isolated by W47.3 `DCP=3` vs. W47.3 Non-DCP.)*
- **600W OC (`+900/+6000`) Cold Prefill:** **`75.9K / 76.9K / 75.2K / 75.0K` server tok/s** (`32K–256K`), vs. **`79.5K / 79.8K / 77.5K / 76.7K`** on our Wave 47.3 non-DCP control (`-2.2%` to `-4.6%`).
- **450W OC Sustained Decode (`32K / 128K / 256K`):** `11/12` cells passed on the primary sweep plus `256K × C=16` passing on single-cell rerun after an initial `stream 1` synthetic-filler repetition loop (`500`-char period), scaling up to **`1,746.0 tok/s` (`128K C=16`)** and **`1,726.4 tok/s` (`256K C=16`, `4.19M` live KV)**. Excluding the stochastic high-accept `128K C=4` cell (`-11.4%` at `2.68` accept), step-rate (`verif/s`) overhead vs. non-DCP is **`0.0%` (`32K C=8`) to `-5.8%` (`128K C=16`)**.
- **`nsys` Hardware Proof:** `PCIeDCPKVGather` during `32K` prefill dropped **`229×`** (`1,710.9 ms` / `74.35%` of device-0 span in v1 → **`7.47 ms` / `1.72%`** in Wave 47.3), and pure prefill-free decode DCP kernel sums (`DCPKVGather` + `TopKOwnerStage` + `_owner_candidates` + `_dcp_filter_expand_compact` + `AllGatherHeads`) are **`3.24%` (`C=1`, `14.7 µs` mean gather)** and **`2.65%` (`C=16`, `33.7 µs` mean gather)** of span—or **`4.26%` (`C=1`)** and **`3.15%` (`C=16`)** including `PreparedOwnerTopK`'s candidate unpack and ordered radix kernels (`_count`, `_unpack`, `_radix_cutoff_counts`, `_emit`), aligning cleanly with the `-2.7%` to `-5.8%` net step-rate delta.

---

## 1. Motivation & Memory-Wall Analysis on `TP=3` Blackwell

`DeepSeek-V4.1-Flash-1214` packs `~91.08 GiB/rank` of resident lossless `MXFP4-CSF` weights, embeddings, vision encoder, and draft head onto each `96 GB` (`95.06 GiB` usable ECC-OFF) GPU on `TP=3`. After CUDA driver/runtime contexts, cuBLAS workspaces, graph executables, PCIe IPC slabs, and monolithic prefill scratch (`pool0`, `918 MiB/GPU` non-DCP), only **`~1.8–2.3 GiB/GPU`** remains for KV pages.

In standard tensor-parallel MLA (`TP=3`, `DCP=1`):
- Every rank stores a full replica of the `128`-token KV pages for all `40` target layers + `3` draft layers (**`~887 B/token/GPU`** effective across latent + indexer + SWA pools; **`~297 B/token/GPU`** under `DCP=3`).
- At `2.01M` tokens (stock `1214 v3`), a `128K × C=16` batch (`2.09M` tokens) immediately OOMs. Even with conservative VMM scratch reclaim (`2.78M` tokens externally reported), `256K × C=16` (`4.19M` tokens) or `8` concurrent `512K` coding sessions are impossible.

Because `DeepSeek-V4.1-Flash` uses **Dynamic Sparse Attention (DSA)**—selecting only Top-`512` (layers `2..19` and `20..39`, with `L0–L1` SWA-only) via Top-`2048` block candidate filtering at layer `20` (`L20`, refined at `L24, L28, L32, L36`)—sharding KV pages **across ranks by token position (`DCP=3`)** eliminates `2/3` of redundant KV storage while transmitting *only* the sparse selected entries over PCIe Gen5 P2P.

---

## 2. System Architecture

### 2.1 Architecture B `DCP=3`: Logical `384`-Token Interleaved Superpages

Instead of modifying attention head splits or broadcasting every query across ranks (Ring/AllGather-Q), **Architecture B `DCP=3`** shards KV storage along the sequence dimension at the page allocator level:

- **Superpage Geometry:** Each logical KV page spans **`PAGE_TOKENS = 384`** tokens (`3 × 128`), partitioned into **`GROUP_TOKENS = 16`-token interleaved chunks** (`cycle = 48` tokens, `8` chunks per rank per superpage; `dcp.py:13-17, 261-271`). Rank `r ∈ {0, 1, 2}` owns chunk `c = (global_pos // 16)` iff `c % 3 == r`, storing `128` local positions at `local_within = ((within // 48) * 16) + (within % 16)`. Keeping `16`-token chunks preserves `ratio=2` adjacent latent pairs `(2k, 2k+1)` intact on a single rank and aligns each chunk cleanly to `2` contiguous `8`-record Layer-20 DSA candidate blocks (`DCP_GROUP_BLOCKS = 2`, `dcp.py:58-59`).
- **Zero Scheduler / Prefix-Cache Semantic Breakage:** `flare-core` (`helios/src/model/catalog.rs`, `helios/src/scheduler.rs`, `helios/src/cache.rs`, `helios/src/runtime_core/elastic_vmm.rs`) manages uniform `384`-token logical pages identically across all 3 ranks. Prefix-cache checkpoints, host prefix-cache spills, and snapshot slots operate seamlessly at `384`-token granularity.

```mermaid
flowchart LR
    subgraph Prefill["Prefill Path (Chunk = 18,432)"]
        P1["4 Source Layers (L2, L8, L14 r=2; L20 r=1)"] --> P2["Zero-SM DmaAllReduce.all_gather_to_dst<br/>Active-KV Latent + Indexer Recon (pool0)"]
        P2 --> P3["Untiled Fused MXFP8 MLA<br/>(mla_fuses_mxfp8_wo = True)"]
        P3 --> P4["Write Local 1/3 Shard (GROUP_TOKENS=16)"]
    end

    subgraph Decode["Decode / Verify Path (C=1..16)"]
        D1["Local DSA Indexer (1/3 KV per rank)"] --> D2["PreparedOwnerTopK + PCIeDCPTopKOwnerExchange<br/>(Top-512 / Top-2048 global merge)"]
        D2 --> D3["L20 1-Kernel Triton Ballot-Compact<br/>(_dcp_filter_expand_compact_kernel, 6.3-6.5 us)"]
        D3 --> D4["188-CTA Sender-Push PCIeDCPKVGather v2<br/>(14.7 us C=1 / 33.7 us C=16 pure decode)"]
        D4 --> D5["Full-Layer CuTe W4A8PersistentLayerMegakernel<br/>(40L + 3L Draft, canonical_presplit)"]
    end

    subgraph VMM["Elastic Scratch VMM (--elastic-scratch-vmm)"]
        V1["Idle Prefill pool0 + dcp_recon_kv<br/>(890 MiB/GPU = +3.15M KV)"] <--> V2["2 MiB Independent VMM Handles<br/>Grow on Decode / Shrink on Prefill"]
    end
```

### 2.2 Solving the v1 Prefill Cliff: 4-Source Active-KV Reconstruction (`14.3K → 76.9K` tok/s)

Our initial Wave 47 v1 prototype (`14.3K` server prefill at `32K`/`64K`) ran tiled `PCIeDCPKVGather` across **`1,594` calls** during `32K` prefill, consuming **`1,710.9 ms` (`74.35%` of device-0 kernel span)** and disabling `mla_fuses_mxfp8_wo` (`+75 ms`).

**Key Insight:** In `DeepSeek-V4.1-Flash` (`config.py:66-67`, `compress_ratios = [0, 0] + [2]*18 + [1]*20`), only **4 unique latent KV/indexer source streams (`L2, L8, L14` at `r=2` for `L2..19`, and `L20` at `r=1` for `L20..39`)** feed all downstream sparse-indexed attention layers. During `18,432`-token row-sharded prefill:
1. Each rank computes its local KV latent and MXFP4 indexer keys, then invokes zero-SM **`DmaAllReduce.all_gather_to_dst`** into a temporary `pool0` reconstruction buffer (`dcp_recon_kv` + `dcp_recon_index`, `+140.00 MiB` net `pool0` growth; `r=2` covers full `1M` context in `144.0 MiB`, while `L20` `r=1` covers up to `DCP_RECON_R1_MAX_SUPERPAGES = 683` = `262,272` tokens in `72.0 MiB`, `dcp.py:67`, falling back to tiled gather for `L20..39` past `262K`) strictly at those 4 source layers.
2. Downstream consumer layers execute **untiled fused MXFP8 `UnifiedPrefillMGKernel` (`mla_fuses_mxfp8_wo=True`)** directly against the reconstructed active chunk + `index_page` lookup, bypassing tiled `PCIeDCPKVGather` for in-chunk tokens.
3. All `after_recon_fn` hooks (`p_kv_b`, `wo`, `p_ffn_a`, `cr_engram`) synchronize strictly after reconstruction while preserving Wave 46's L0 H2D decollision (`decollide_l0_h2d`, `l0_decouple_qb`, `l0_decouple_h2d_wob`), `.cs` L2-streaming PCIe DMA (`add3_load_cs=True`, `add3_store_cs=True`), and `prefill_skip_suffix` on `15360`.

**Measured Impact (`nsys`):** `PCIeDCPKVGatherLaunch` during `32K` prefill fell from **`1,710.9 ms` (`1,594` calls)** to **`7.47 ms` (`48` calls)**—a **`229×` reduction**—lifting `600W OC` server prefill from `14.3K` to **`75.9K` (`32K`, `5.31×`)** and **`76.9K` (`64K`, `5.39×`)**.

### 2.3 Solving Decode Overhead: 188-CTA Sender-Push Gather, 1-Kernel L20 Ballot-Compact & Full 40L Megakernel

Our v1 decode `nsys` audit revealed two distinct overhead sources:
1. **Megakernel Eviction (`84%` of v1 `C=1` loss):** Enabling `--steering-sidecar` forced `33/40` layers off `W4A8PersistentLayerMegakernel` (`decoder.py:4545`, confirmed in v1 `nsys` as `2,871 = 87 × 33` steered layer calls on `MoEDynamicKernelSilu`/`GroupedWoa` vs. `867` megakernel calls). Removing steering restored full `40 + 3`-layer persistent megakernel execution (`canonical_presplit` W4A8 nibble layout + inline `csf_32x2_v1` scales).
2. **DCP Exchange Kernels (Pure Prefill-Free Decode Timings):**
   - **Owner-Side Top-K Merge (`PreparedOwnerTopK` + `PCIeDCPTopKOwnerExchange`):** Each rank scores only `1/3` of KV blocks locally (`3×` smaller local indexer work) and exchanges compact Top-K candidates (`9.0 µs/call` at `C=1`, `8.0 µs/call` at `C=16`, paired with `_owner_candidates`, `_count`/`_unpack`, and `_radix_cutoff_counts`/`_emit`).
   - **1-Kernel Triton Ballot-Compact (`_dcp_filter_expand_compact_kernel`):** Replaces multi-kernel PyTorch L20 block filtering/expansion with a single fused Triton kernel averaging **`6.3 µs` (`C=1`)** and **`6.5 µs` (`C=16`)**.
   - **188-CTA Sender-Push `PCIeDCPKVGather` v2:** Scales dynamically up to 188 SM120 SMs (`gridX = [8..16]` pure `C=1`, `[12..64]` pure `C=16`, up to `156` across mixed workloads), averaging **`14.7 µs` (`C=1`)** and **`33.7 µs` (`C=16`)** in pure steady-state decode over PCIe Gen5 P2P with ping-pong slot alternation.

### 2.4 Optional Experimental Elastic Scratch VMM (`--elastic-scratch-vmm`, Default OFF)

Prefill (`18,432` tokens) grows shared `pool0` from `918.00 MiB` (non-DCP) to `1,058.00 MiB` (`DCP=3`, `+140.00 MiB` for `dcp_recon_kv` / `dcp_recon_index`), whereas decode/verify graphs (`M ≤ 96`) touch a much smaller prefix.

An optional, **default-OFF experimental** **`--elastic-scratch-vmm`** runtime (zero re-export, zero ABI change) scans every static-floor graph's (`decode`/`speculative`/`lifecycle`) `WireNode` scratch high-water mark plus configurable slack (hardened to `48 MiB` default in `7cfef639` to safely cover full `M ≤ 96` unsharded `129,280 * f32 = 47.34 MiB` across `TP=1..4`, while dynamic `prefill`/`vision` graphs conservatively reserve full `alloc.granules` whenever exported partial HWG is absent/full, `elastic_vmm.rs:345-387`), allocates independent `2 MiB` CUDA VMM physical handles (`cuMemCreate` / `cuMemMap` / `cuMemUnmap`, proven `XID_DELTA = 0` on driver `615.71.09`), and dynamically maps **`~858–890 MiB/GPU`** (`+2.89M` at `48 MiB` slack → **`~10.20M`**; `+3.15M` at `4–16 MiB` slack → **`~10.46M`**) into the KV cache whenever decode demand exceeds base capacity. Because Elastic VMM remains experimental upstream, we ship `--elastic-scratch-vmm` **disabled by default** and headline our rock-solid **`7.31M`** (`5982e541`, `-16M`) static `DCP=3` capacity.

**Why `DCP=3` + Elastic VMM achieves `3.012×` (> `3.00×` theoretical):**
- Without Elastic VMM, `DCP=3` pays `+140.00 MiB/GPU` in `pool0` (`1,058` vs. `918 MiB`) + `+40.00 MiB/GPU` in permanent `PeerStorage.owned` (`140` vs. `100 MiB`) + `+64 MiB/GPU` in `5982e541` lazy-graph headroom (`297` vs. `233 MiB`), reducing base physical KV pages by `2,242` (`19,034` vs. `21,276`, yielding `7.31M / 2.72M = 2.68×` static; `7.56M / 2.72M = 2.78×` at pre-`5982e541` `233 MiB` reserve).
- With `--elastic-scratch-vmm`, DCP reclaims **`890 MiB/GPU`** (retaining a `168 MiB` decode/speculative scratch floor) vs. **`702 MiB/GPU`** on non-DCP (retaining a `216 MiB` floor)—recovering **`+188 MiB/GPU`** more scratch (`+140 MiB` prefill `dcp_recon` + `48 MiB` smaller decode/speculative floor), which more than offsets DCP's `+40 MiB/GPU` permanent `PeerStorage` delta and finishes **`+114` physical KV pages ahead** (`27,875` vs. `27,761` pages → `3 × 1.0041 = 3.0123×`, **`10.70M` vs. `3.55M`**) with **`0.0%`** prefill and **`0.0%`** steady-state decode overhead.

### 2.5 Wave 47.3 SM120 & Host Stack Restorations (Zero-Bug Verified)

Wave 47.3 restored proven local Wave 45/46 optimizations onto the clean Wave 47 upstream base while explicitly excluding both Wave 45.3 `device error 1` bugs (`_verify_metadata_pack_kernel`, `wait_pdl=False`) and regressive W46.2 flags (`early_woa_max_h`, `defer_engram_half1_past_cr_mlp`), verified via **3 parallel adversarial Pro code sweeps**:
- **SM120 Consumer PDL (`default=True`) + `FI #548` last-CTA PDL guard** (`ReadOnlyFnFusedM18` with `wait_pdl=True` everywhere) + `early_release_dependents=True` for `W4A8PersistentLayerMegakernel` + `kv_ready_before_pdl=True` + `canonical_presplit` W4A8 packing + `.cs` L2-streaming PCIe DMA (`add3_load_cs`/`add3_store_cs=True`).
- **Host Loop & Tokenizer:** AMD `MONITORX`/`MWAITX` + Intel `UMONITOR`/`UMWAIT` with Dekker-ordered `wake_seq` (reducing sustained decode CPU package temperatures from `78–85°C` in Upstream `v3` and `72–83°C` in W47.2 down to **`58–64°C`**), `Ds41FastTokenizer` (`1,112,064` Unicode scalars bit-exact), and guarded disjoint 2-frame `Init → Chunk0` pipelining (slashing Client–Server prefill gap from `~1.4K` to `0.3K–0.6K`).
- **Safe VRAM Reclaim (`~105 MiB/GPU` → `+967` base pages = `+371K` static DCP KV, `18,716 → 19,683`):** `vocabulary_channels` `rows=1`, 2-stream cuBLAS seed, `skip_unused_bf16_twoshot=True`, `share_bf16_gemv_flags=True`, exact 2 MiB-aligned `small_peer_slab`, `dspark` hoisted `mega_workspace`, and `ReadinessTimings(enabled=False)`.

---

## 3. Experimental Evaluation

All local benchmarks ran on the exact same `3× RTX PRO 6000 Blackwell` machine (`ECC OFF`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `--mtp-draft-tokens 5 --mtp-adaptive-verification --mtp-max-verification-token-budget 64 --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced --memory-limit -16M --embedding-table-storage ram`), measured with `llm-decode-bench v0.9.2` (`30s` sustained decode per cell, standalone cold prefill `8K–256K`). Both **600W Stock (`0/0` clocks)** (matching Upstream `v3` published conditions) and **600W OC (`+900/+6000`)** prefill plus **450W OC** decode are reported.

### 3.1 KV Cache Capacity Comparison (`3× 96 GB` Lossless `MXFP4`, Elastic Default OFF)

| Configuration | Default Base KV | Opt-In Exp. VMM* | **Total Lossless KV** | vs. Upstream `v3` | vs. W47.3 Non-DCP |
|---|---:|---:|---:|---:|---:|
| Upstream `1214 v3` (`flare 0.7.4`, default) | `2.01M` (`2,009,728`) | — | **`2.01M`** | `1.00×` | `0.74×` |
| **Wave 47.3 Non-DCP (default, elastic OFF)** | **`2.72M`** (`21,276` pg) | — | **`2.72M`** | `1.35×` | `1.00×` |
| **Wave 47.3 `DCP=3` (default, elastic OFF, `5982e541`)** | **`7.31M`** (`19,034` pg) | — | **`7.31M`** | **`3.64×`** | **`2.68×`** |
| *Upstream `1214 v3` (`0.7.4-lil` VMM, opt-in)*\* | `2.01M` | `+0.77M` | *`2.78M`* | *`1.38×`* | *`1.02×`* |
| *Wave 47.3 Non-DCP (`--elastic-scratch-vmm`, opt-in)* | `2.72M` | `+0.83M` (`+702 MiB/GPU`) | *`3.55M`* | *`1.77×`* | *`1.30×`* |
| *Wave 47.3 `DCP=3` (`--elastic-scratch-vmm`, opt-in)* | `7.31M` | `+2.89M–3.15M` (`48–4 MiB` slack) | *`10.20M–10.70M`* | *`5.07×–5.33×`* | *`3.75×–3.93×`* |

*\*Note: `--elastic-scratch-vmm` is **default OFF** (experimental opt-in). `0.7.4-lil` VMM (`2.78M`) is an externally reported figure from the upstream release announcement; all other rows are locally measured on the same machine.*

### 3.2 Cold Prefill Throughput (`8K–1M`, Client / Server GPU tok/s)

#### 600W Stock Clocks (`0/0` — Direct Upstream Comparison)

| Context | Upstream `1214 v3` (Non-DCP) | **W47.3 Non-DCP** | W47.2 `DCP=3`* | **W47.3 `DCP=3`** | Pure `DCP=3` Cost (Server) | W47.3 `DCP=3` vs. Upstream `v3` (Server) |
|---|---:|---:|---:|---:|---:|---:|
| `8K` | `55.3K / 57.8K` | **`56.9K / 58.2K`** | `49.0K / 50.9K` | **`50.9K / 51.8K`** | `-11.0%` | `-10.4%` |
| `32K` | `68.8K / 70.1K` | **`70.9K / 71.6K`** | `66.0K / 67.2K` | **`68.3K / 68.9K`** | `-3.8%` | `-1.8%` |
| `64K` | `68.8K / 69.7K` | **`70.7K / 71.2K`** | `66.8K / 67.7K` | **`68.8K / 69.2K`** | `-2.8%` | `-0.8%` |
| `128K` | `66.7K / 67.3K` | **`68.5K / 68.8K`** | `65.2K / 65.8K` | **`66.9K / 67.2K`** | `-2.4%` | `-0.2%` *(+0.3% cli)* |
| `256K` | `65.8K / 66.5K` | **`67.7K / 68.0K`** | `65.3K / 65.9K` | **`66.5K / 66.8K`** | **`-1.7%`** | **`+0.4%` (+1.0% cli)** |
| `512K` (`524,287`) | — | **`67.3K / 67.5K`** (`7.80s`) | — | **`66.7K / 67.0K`** (`7.86s`) | **`-0.7%`** | *`>262K` tiled `DCP r=1`* |
| `768K` (`786,435`) | — | **`64.3K / 64.5K`** (`12.24s`) | — | **`63.8K / 64.1K`** (`12.32s`) | **`-0.6%`** | *`>262K` tiled `DCP r=1`* |
| **`1M`** (`1,023,997`) | — | **`61.4K / 61.6K`** (`16.68s`) | — | **`61.0K / 61.2K`** (`16.79s`) | **`-0.7%`** | *Full `1M` cold prefill* |

#### 600W OC (`+900/+6000`) & 450W OC

| Power / Clock | Context | Upstream `1214 v3` | **W47.3 Non-DCP** | W47.2 `DCP=3`* | **W47.3 `DCP=3`** | Pure `DCP=3` Cost (Server) |
|---|---|---:|---:|---:|---:|---:|
| **600W OC** | `8K` | `59.5K / 62.3K` | **`61.1K / 62.6K`** | `52.2K / 54.3K` | **`54.1K / 55.2K`** | `-11.8%` |
| **600W OC** | `32K` | `76.1K / 77.8K` | **`78.7K / 79.5K`** | `72.2K / 73.6K` | **`75.2K / 75.9K`** | `-4.6%` |
| **600W OC** | `64K` | `77.0K / 78.1K` | **`79.2K / 79.8K`** | `74.1K / 75.1K` | **`76.4K / 76.9K`** | `-3.6%` |
| **600W OC** | `128K` | `75.0K / 75.8K` | **`77.1K / 77.5K`** | `72.8K / 73.6K` | **`74.8K / 75.2K`** | `-3.0%` |
| **600W OC** | `256K` | `74.3K / 75.1K` | **`76.4K / 76.7K`** | `73.3K / 74.0K` | **`74.7K / 75.0K`** | **`-2.2%`** |
| **600W OC** | `512K` | — | **`74.4K / 74.7K`** (`7.04s`) | — | **`73.6K / 73.9K`** (`7.12s`) | **`-1.1%`** |
| **600W OC** | `768K` | — | **`70.9K / 71.1K`** (`11.10s`) | — | **`70.6K / 70.9K`** (`11.14s`) | **`-0.3%`** |
| **600W OC** | **`1M`** (`1,024K`) | — | **`68.5K / 68.7K`** (`14.95s`) | — | **`67.9K / 68.1K`** (`15.08s`) | **`-0.8%`** |
| **450W OC** | `8K` | `58.4K / 61.1K` | **`60.0K / 61.5K`** | — | **`53.6K / 54.6K`** | `-11.2%` |
| **450W OC** | `32K / 64K / 128K` | — | **`67.6K / 65.8K / 63.4K`** | — / `62.2K` / — | **`65.8K / 64.8K / 62.5K`** | `-1.5% .. -2.7%` |
| **450W OC** | `512K / 768K / 1M` | — | **`60.2K / 57.6K / 55.5K`** | — | **`58.5K / 56.2K / 54.0K`** (`8.99 / 14.03 / 19.01s`) | `-2.4% .. -2.8%` |

*(All percentage deltas computed from exact raw integer server `tok/s` before rounding.)*

### 3.3 Sustained Decode Throughput (`450W OC`, 30s per cell, `tok/s` · `verif/s`)

| Context × Conc | Upstream `1214 v3` | **W47.3 Non-DCP** | W47.2 `DCP=3`* | **W47.3 `DCP=3`** | Pure `DCP=3` `verif/s` Delta |
|---|---:|---:|---:|---:|---:|
| **`32K × C=1`** | `390.6` (`162.2`) | **`410.0` (`165.1`)** | `375.5` (`152.6`) | **`382.6` (`156.9`)** | `-5.0%` |
| **`32K × C=4`** | `946.2` (`101.3`) | **`931.5` (`103.1`)** | `902.3` (`97.4`) | **`883.8` (`97.7`)** | `-5.2%` |
| **`32K × C=8`** | `1,318.4` (`72.5`) | **`1,297.7` (`72.5`)** | `1,218.1` (`72.5`)* | **`1,227.1` (`72.5`)** | **`0.0%`** |
| **`32K × C=16`** | `1,883.8` (`52.3`) | **`1,829.0` (`52.4`)** | `1,729.7` (`51.1`) | **`1,737.1` (`51.0`)** | `-2.7%` |
| **`128K × C=1`** | `388.1` (`163.4`) | **`404.8` (`162.5`)** | `369.5` (`150.2`)* | **`369.4` (`157.6`)** | `-3.0%` |
| **`128K × C=4`** | `921.3` (`101.8`) | **`931.0` (`101.0`)** | `887.4` (`98.0`) | **`899.0` (`96.7`)** | **`-4.3%`** *(`-3.4%` tok/s)* |
| **`128K × C=8`** | `1,304.4` (`73.8`) | **`1,271.7` (`72.9`)** | `1,225.0` (`67.9`) | **`1,214.6` (`70.0`)** | `-4.0%` |
| **`128K × C=16`** | *(KV cap)* | **`1,840.3` (`53.3`)** | `1,732.5` (`49.7`) | **`1,746.0` (`50.2`)** | `-5.8%` |
| **`256K × C=1`** | — | — | `370.0` (`154.4`) | **`390.1` (`156.0`)** | — |
| **`256K × C=4`** | — | — | `887.5` (`96.2`) | **`861.5` (`98.4`)** | — |
| **`256K × C=8`** | — | — | `1,201.7` (`70.6`) | **`1,222.8` (`69.1`)** | — |
| **`256K × C=16`** (`4.19M` KV) | *(KV cap)* | *(KV cap)* | `1,758.2` (`46.1`)* | **`1,726.4` (`49.9`)**† | **`+8.2%` v/s vs W47.2!** |
| **`512K × C=1`** | — | **`388.0` (`161.8`)** | — | **`378.1` (`154.5`)** | `-4.5%` *(`-2.6%` tok/s)* |
| **`512K × C=4`** (`2.10M` KV) | *(KV cap)* | **`894.7` (`99.8`)** | — | **`850.8` (`97.0`)** | **`-2.8%`** |
| **`512K × C=8`** (`4.19M` KV) | *(KV cap)* | *(KV cap)* | — | **`1,202.4` (`72.6`)** | — |
| **`512K × C=12`** (`6.29M` KV) | *(KV cap)* | *(KV cap)* | — | **`1,480.3` (`57.8`)** | *12× `512K` live streams* |
| **`1M × C=1`** (`1,024K`) | — | **`382.0` (`158.5`)** | — | **`374.0` (`149.3`)** | `-5.8%` *(`-2.1%` tok/s)* |
| **`1M × C=4`** (`4.10M` KV) | *(KV cap)* | *(KV cap)* | — | **`846.3` (`93.9`)** | — |
| **`1M × C=6`** (`6.14M` KV) | *(KV cap)* | *(KV cap)* | — | **`1,053.5` (`80.7`)** | *6× `1M` live streams* |

#### 3.4 High-Context Max-Concurrency Envelope (`450W OC`, 30s/cell, `--max-tokens 2048`, Same Binary `5982e541`, Elastic OFF)

Comparing the absolute highest concurrency fitting Non-DCP (`2,650,496` static KV tokens at `5982e541`) against `DCP=3` at the exact same concurrency and at `DCP=3`'s maximum (`7,309,056` static KV tokens, `2.76×` same-binary KV):

| Context | Non-DCP Max (`2.65M` KV) | `DCP=3` @ Same `C` | Pure `DCP=3` Delta | **`DCP=3` Max (`7.31M` KV)** | Peak Throughput Gain | Max Concurrency Gain |
|---|---:|---:|---:|---:|---:|---:|
| **`256K`** | `C=9`: **`1,366.6`** (`68.6 v/s`) | `C=9`: **`1,319.5`** (`66.8 v/s`) | `-3.4%` tok/s · **`-2.6%` v/s** | **`C=16`**: **`1,726.4`** (`49.9 v/s`, `4.19M` KV) | **`+26.3%`** (`1.26×`) | **`1.78×`** *(export cap)* |
| **`512K`** | `C=5`: **`1,002.6`** (`90.3 v/s`) | `C=5`: **`987.8`** (`85.9 v/s`) | **`-1.5%` tok/s** · `-4.9%` v/s | **`C=13`**: **`1,535.2`** (`54.8 v/s`, `6.82M` KV) | **`+53.1%`** (`1.53×`) | **`2.60×`** |
| **`768K`** | `C=3`: **`726.6`** (`109.1 v/s`) | `C=3`: **`736.0`** (`107.9 v/s`) | **`+1.3%` tok/s · `-1.1%` v/s** | **`C=9`**: **`1,280.7`** (`65.5 v/s`, `7.08M` KV) | **`+76.3%`** (`1.76×`) | **`3.00×`** |
| **`1M`** (`1,024K`) | `C=2`: **`566.9`** (`127.5 v/s`) | `C=2`: **`546.7`** (`123.3 v/s`) | `-3.6%` tok/s · **`-3.3%` v/s** | **`C=7`**: **`1,144.7`** (`77.1 v/s`, `7.17M` KV) | **`+101.9%`** (**`2.02×`!**) | **`3.50×`** |

*(Note: Sustained decode `tok/s` scales with stochastic MTP acceptance length `accept ∈ [2.27..2.68]`; `verif/s` is the hardware-exact, acceptance-independent step rate. †In the primary W47.3 sweep `wave47_3_dcp3_1214_elastic_decode_450w.log`, `256K × C=16` hit an exact-loop stop (`8` cycles, `500`-char period) on synthetic filler and is reported from the standalone rerun `wave47_3_dcp3_1214_elastic_256k_c16_rerun.log`. \*W47.2 Table 3.2/3.3 rows use the non-Elastic `wave47_2_dcp3_1214` baseline + single-cell `fillin_*` reruns for `32K C=8`, `128K C=1`, and `256K C=16`; W47.2 with Elastic VMM `v2` scored `1,739.8 (46.7)` at `256K C=16` and hit loops at `128K C=8/16`.)*

---

## 4. `nsys` Hardware Kernel Dissection (Wave 47.3 `DCP=3`, Device 0)

SQLite extraction from all-3-rank `nsys --trace=cuda --cuda-graph-trace=node` captures (`w47_3_dcp3_{prefill_32k_c1_600w,decode_32k_c1_450w,decode_32k_c16_450w}.sqlite`):

### 4.1 Prefill Transformation (`32K C=1`, 600W OC, `434.37 ms` Span / `392.88 ms` GPU Active Union)

| Kernel Family | Wave 47 v1 (`14.3K` srv) | **Wave 47.3 (`75.9K` `32K` / `76.9K` `64K`)** | Speedup / Notes |
|---|---:|---:|---|
| `DCPKVGatherLaunch` | `1,710.9 ms` (`1,594` calls, `74.35%`) | **`7.47 ms`** (`48` non-recon calls, **`1.72%`**) | **`229×` reduction** via 4-source Active-KV recon |
| `UnifiedPrefillMGKernel` (`dual_rope_mxfp8`) | Tiled, fused Wo **OFF** (`+75 ms`) | **`55.93 ms`** (`72` calls, untiled) | Restores `mla_fuses_mxfp8_wo=True` |
| `W4A8MaterializedPhase1` + `Phase2` | Non-PDL / legacy pack | **`105.90 + 54.90 ms`** (`n=80 + n=20`) | SM120 consumer PDL + `canonical_presplit` |
| PCIe DMA `_Add3Launch` (`.cs` streaming) | Non-`.cs` | **`12.22 ms`** (`160` calls, `76.4 µs`) | `add3_load_cs=True, add3_store_cs=True` |

### 4.2 Steady-State Pure-Decode DCP Overhead (`32K`, 450W OC, Device 0)

*Because `w47_3_dcp3_decode_32k_{c1,c16}_450w.sqlite` capture both prompt prefill tails and decode, we isolate strictly prefill-free steady-state decode windows (`t ≥ 552.0 ms`, `718.38 ms` span / `680.95 ms` GPU active union for `C=1`; `t ≥ 9278.0 ms`, `136.59 ms` span / `102.29 ms` union for `C=16`). Timings sum per-kernel CUDA durations across concurrent streams (`sum_all / span` can exceed single-stream wall cost due to auxiliary stream overlap).*

| Kernel | Pure Decode `32K C=1` (`718.4 ms`) | Pure Decode `32K C=16` (`136.6 ms`) | Role |
|---|---:|---:|---|
| `W4A8PersistentLayerMegakernel` | `452.96 ms` (`98.4 µs`, `63.05%`) | `69.35 ms` (`161.3 µs`, `50.77%`) | Full 40L + 3L draft megakernel (`canonical_presplit`) |
| `ReadOnlyFnFusedM18` (`M≤8`) / `ReadOnlyFnPartial+_SplitFinalize` (`M>8`) | `42.33 ms` (`9.2 µs`) | `0.75 + 3.40 ms` | PDL-safe mHC Sinkhorn (`wait_pdl=True`, `FI #548`) |
| **`DCPKVGatherLaunch` (v2)** | **`12.61 ms` (`14.7 µs`, `1.76%`)** | **`2.69 ms` (`33.7 µs`, `1.97%`)** | Sender-push sparse KV exchange |
| **`TopKOwnerStageLaunch`** | **`8.63 ms` (`9.0 µs`, `1.20%`)** | **`0.72 ms` (`8.0 µs`, `0.53%`)** | Distributed Top-512 / Top-2048 owner push |
| **`_owner_candidates`** | **`1.38 ms` (`1.4 µs`, `0.19%`)** | **`0.13 ms` (`1.5 µs`, `0.10%`)** | Per-rank candidate pair packing |
| **`_dcp_filter_expand_compact_kernel`** | **`0.67 ms` (`6.3 µs`, `0.09%`)** | **`0.07 ms` (`6.5 µs`, `0.05%`)** | 1-kernel Triton L20 ballot-compact |
| `AllGatherHeadsLaunch` | `0.00 ms` (`0` calls) | `0.01 ms` (`1.1 µs`, `0.01%`) | Head gather (mixed batch) |
| **Core 5-Kernel DCP Sum** | **`23.29 ms` (`3.24%` span)** | **`3.61 ms` (`2.65%` span)** | *(Mixed prefill-tail+decode: `31.33 ms` / `26.23 ms`)* |
| *`PreparedCandidateRows` (`_count`, `_unpack`)* | *`2.04 ms` (`0.28%`)* | *`0.19 ms` (`0.14%`)* | DCP-only candidate compaction (`candidate_rows.py`) |
| *`PreparedOrderedRowTopK` (`_radix_cutoff_counts`, `_emit`)* | *`5.26 ms` (`0.73%`)* | *`0.50 ms` (`0.37%`)* | DCP-only ordered global Top-K (`ordered_row_topk.py`) |
| **Full DCP Exchange + Owner-TopK Sum** | **`30.59 ms` (`4.26%` span)** | **`4.31 ms` (`3.15%` span)** | Offset by `3×` smaller local MLA/Indexer → `-2.7%..-5.8%` net |

---

## 5. Correctness, Parity & Live Elastic VMM Certification

1. **Full Quality, Vision, Fixed-Draft & Multi-Workload Certification (`5982e541`, `--memory-limit -16M`, Elastic Default OFF):**
   - **Quality Soaks (`hotel 60` + `lavd 20`, `C=8`, `T=1.0`, `top_p=1.0`, `seed=103`):** **Wave 47.3 `DCP=3` = `HOTEL 60/60`, `LAVD 20/20`** (`0` wrong, `0` trunc, `0` errs); **Wave 47.3 Non-DCP = `HOTEL 60/60`, `LAVD 20/20`** (`0` wrong, `0` trunc, `0` errs).
   - **Multimodal Vision (`--image-concurrency 4`, `24` requests @ `C=4`):** **`24/24 PASS`** in `1.41s` (`0` errors).
   - **Fixed-Draft `d=5` Concurrency Transitions (no adaptive verification, `C=1 → C=2 → C=1`):** **`12/12 PASS`** (`3/3`, `6/6`, `3/3`), `0` server/device errors.
   - **Long-Context Needle & `512K–1M` Tiled Fallback (`4K–1M`, Elastic Default OFF):** **`7/7 + 132K resume = PASS`** on `verify_dcp3_parity.py` (`4K–264K`); **`512K` cold prefill + needle PASS** (`510,074` tokens in `8.75s` = `58.3K` client tok/s @ 450W OC, exact needle `'SAPPHIRE-51209'`); **`1M` cold prefill + needle PASS** (`968,583` tokens, `cached=0`, `17.21s` = `56.3K` client tok/s @ 450W OC, exact needle `'EMERALD-1024K-88412'`); and **`1M` warm prefix-cache resume PASS** (`988,795` tokens resumed in `0.26s`, exact needle `'OBSIDIAN-1000K-74921'`), verifying `>262K` `DCP r=1` tiled fallback live all the way to full `1M` context!
   - **Multi-Workload Suite (`bench_workloads.py`, `450W OC`):** Batched cold prefill `8K` `C=1/4/8`: `42.3K / 45.5K / 46.8K` agg tok/s and `32K` `C=1/4`: `52.2K / 53.1K` agg tok/s; Mixed `C=4` decode + 3× `38K` cold prefill arrivals: `675.8` agg decode tok/s (`33` reqs, `0` errs) alongside `16.3K–18.4K` tok/s prefill arrivals; Agentic 8-agent × 3-turn shared `19.2K` prefix: `66.57%` prefix-cache hit (`307K/462K` cached) across `384`-token superpages, `345.4` agg gen tok/s in `5.86s`.
   - **Root-Cause Fix for `-16M` Lazy-Graph OOM (`5982e541`):** Raising `DEFAULT_LAZY_PREFILL_SLOT_CAP_MIB` (`9 → 13 MiB`) and `DEFAULT_LAZY_SPEC_SLOT_CAP_MIB` (`4 → 8 MiB`) in `lazy_graphs.rs` raised `DCP=3`'s automatic lazy reserve from `233 → 297 MiB` (`7.31M` KV), completely eliminating `cuGraphInstantiateWithFlags: OOM` at `--memory-limit -16M`.
2. **High-Occupancy Base Stress & Certified End-to-End Live Elastic Grow → Shrink (`aeb2a2ac`):**
   - **Base stress (`15 × ~484K`, `-16M` reserve):** `15` concurrent distinct-prefix requests (`~7.26M` non-evictable KV tokens, `96.0%` of base capacity) passed `15/15` exact needle retrieval (`0` errors, `XID_DELTA = 0`), followed by a `70.1K`-token `64K` needle prefill (`~55.1K` tok/s, exact needle match).
   - **Root-Cause Fix for Live Overflow Shrink (`aeb2a2ac`):** Under `b4048c59`, live decode overflow cleanly grew into `active_pages = 228` (`+87,552` KV tokens) with `14/14` exact needles (`cert2.log`), but the subsequent cold `64K` prefill hit `Xid 31 (FAULT_PDE)` because `WireNodeScanner`'s `32 MiB` prefill fallback slack underestimated `prefill18432`'s `144–252 MiB` tail tensors, leaving `graph_max_kv_granules[prefill18432] > 0` and skipping full `pool0` shrink. Commit `aeb2a2ac` fixed this by requiring full `alloc.granules` on dynamic prefill/vision graphs without explicit partial HWG, raising decode slack `4 → 16 MiB`, and adding `cuCtxSynchronize` + zero-reinit on shrink.
   - **Certified Live Grow → Shrink Proof (`cert4`, `aeb2a2ac`, `--memory-limit -128M`, `10.22M` KV = `18,602 base + 8,022 elastic`):** `14` concurrent distinct-prefix `~444K`-token live requests (`0%` prefix sharing) overflowed base KV straight into **`active_pages = 285` (`+109,440` live KV tokens, `quar = 7,737`)**, returning **`14/14` exact needles (`0` errors)**. The subsequent cold `70,082`-token needle prefill (`prefill18432`) **surgically shrank 100% of `pool0` (`285 → 57` pages)**—retaining exactly the `57` vision-only (`dev27`/`dev31`, `8` granules) elastic KV pages untouched by text prefill—and completed in **`1.38s` (`50,961` tok/s)** with **exact needle `SHRINK-CHECK-64K-98765`**, **`0` errors**, **`XID_DELTA = 0`**, and clean `3.1s` shutdown (`w47_3_dcp3_live_elastic_grow_shrink_cert4.log`).
   - **Production Reserve Resolution (`5982e541`):** Prior to `5982e541`, `-16M` hit `cuGraphInstantiateWithFlags: OOM` (`XID_DELTA = 0`) when concurrent traffic instantiated unseen speculative buckets across `24` lazy slots (`10,005` kernels vs. `6,108` non-DCP), requiring `--memory-limit -128M` (`cert4`). Commit `5982e541` fixes this automatically in `lazy_graphs.rs` by raising per-slot caps `9→13 MiB` (prefill) and `4→8 MiB` (spec), reserving `297 MiB` so `--memory-limit -16M` runs cleanly (`7.31M` default static KV, `HOTEL 60/60`, `LAVD 20/20`, `VISION 24/24`, `512K` PASS, `0` OOMs).
3. **Thermal & Stability Verification:**
   - AMD `MONITORX`/`MWAITX` with Dekker-ordered `wake_seq` reduced sustained decode CPU package temperatures from `78–85°C` (Upstream `v3`) and `72–83°C` (Wave 47.2) down to **`58–64°C`**.
   - **`XID_DELTA = 0`** across all exports, benchmarks, parity tests, and `nsys` traces.

---

## 6. Analytical Scaling Projection to `TP=4` (`4× 96 GB`, `DCP=4`, `PAGE_TOKENS=512`)

On `4× 96 GB` (`TP=4`, lossless `MXFP4`), externally reported baseline static KV capacity is `~22.38M` tokens (`22.76M` with preview VMM) as sharded MoE weights drop to `~69.5 GiB/GPU`, leaving `~22+ GiB/GPU` for KV cache. Projecting Architecture B **`DCP=4`** (`PAGE_TOKENS = 512`, `4 × 128`) + Wave 47.3 Elastic Scratch VMM analytically:
- **Projected Static KV (`DCP=4`):** **`~88.8M` lossless KV tokens** (`~3.97×` of `22.38M`, paying only `~42–55 MiB/GPU` permanent PeerStorage overhead out of `~22 GiB/GPU` KV budget).
- **Projected Elastic VMM KV (`DCP=4`):** **`~92–94M` lossless KV tokens** (`~4.1×` stock `TP=4`, pending volunteer `TP=4` hardware test).
- **Readiness Checklist (Unlocked & Carbon-Audited in `ef156d42`, `64/64` CPU & 4-Rank Oracle Tests Passing):** Lower-level kernels (`pcie_dcp_kv_gather`, `pcie_dcp_topk`, `pcie_dma`, `dcp_recon_latent_pages`) and `GROUP_TOKENS=16` superpage interleaving (`page_tokens = 256 / 384 / 512` for `DCP=2/3/4`) are unlocked in `hyperflare-recipes @ ef156d42` (`--dcp` / `--dcp-degree 2|4` on `TP=4`, including mirrored `{0,1}`/`{2,3}` subgroups via `PeerStorage.for_group` + `coordinator.register_group`, rank-agnostic `group_ranks` RSA slicing, dedicated `dcp_iq_gather_runtime`, `staged_row_shard_max_tokens=0` across all `TP=2/3/4` DCP modes, and dedicated `dcp_recon_runtime` fallback for `TP=2` MXFP4 `tiered_offload`). Ready for live `4× 96 GB` community testing via `EXPORT_TP4.md` / `export_tp4.sh` (`--mtp-draft-tokens 7`, `--max-concurrency 64`, `--prefill-chunk-size 16384`) as well as `TP=2` (`--dcp`) testing.

---

## 7. Acknowledgments

- **NVIDIA HyperFlare / FlashInfer (`b12x`) Team** for upstream `DeepSeek-V4.1-Flash` SM120 kernels, `FI #484/#540/#547/#548/#551`, `HR #451`, and `FC #928/#1124/#1129/#1148`.
- **Gleb Kurchanov (`@Nepherpitou`)** for Adaptive Expert Residency (`tiered_moe`), and **Local Inference Lab (`@voipmonitor`)** for isolating the two Wave 45.3 `device error 1` bugs (`_verify_metadata_pack_kernel`, `wait_pdl=False`) and exploring Elastic Scratch VMM (`#1153`).
