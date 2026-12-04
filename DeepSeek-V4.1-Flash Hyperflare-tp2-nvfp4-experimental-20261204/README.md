# DeepSeek-V4.1-Flash (Full Stock NVFP4) on Hyperflare at TP2 — Experimental Study Release (2026-12-04)

> **Experimental Study Release (Pre-release):** This is an **experimental concept & scaling study** running **unmodified stock NVFP4 `DeepSeek-V4.1-Flash-1017`** (`~276 GiB` model weights + `188.8 GiB` FP8 Engram tables) across **two 96 GB RTX PRO 6000 Blackwell GPUs (TP2, `C=8`)** without re-quantizing to EXL3 3-bit and without dynamic eviction predictors.  
> For daily production TP2 serving of DeepSeek-V4.1-Flash, [Hyperflare-tp2-exl3-20261202](../DeepSeek-V4.1-Flash%20Hyperflare-tp2-exl3-20261202/README.md) remains `1.8×–2.4×` faster on decode with `2.4×` more KV (`2.72M` KV, `269 / 627 / 892 tok/s`). This release exists to share **100% reproducible benchmarks, kernel/PCIe roofline data, upstream bugfixes, and next steps for larger host-offloaded MoE models** — including the exact prebuilt `flare` binary.

- **Prebuilt Serving Binary & Runtime (`flare-linux-amd64.tgz` + `SHA256SUMS.txt`):** [AzallazA/hyperflare-inference@v0.5.0-tp2-nvfp4-experimental-20261204](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp2-nvfp4-experimental-20261204) (`68d58222`)
- **Kernels (`b12x` / FlashInfer):** [AzallazA/flashinfer@tp2-nvfp4-experimental-20261204](https://github.com/AzallazA/flashinfer/releases/tag/tp2-nvfp4-experimental-20261204) (`6d6bcda42`)
- **Recipes:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [patches/hyperflare-recipes-tp2-nvfp4-experimental-20261204.patch](patches/hyperflare-recipes-tp2-nvfp4-experimental-20261204.patch) (`5ca7f099`; clean 4-commit `+41 / -4` TP2 delta over `607926d0` also included in [patches/hyperflare-recipes-tp2-nvfp4-experimental-20261204-delta.patch](patches/hyperflare-recipes-tp2-nvfp4-experimental-20261204-delta.patch))
- **Quick Start:** Follow [EXPORT.md](EXPORT.md) to download `flare-linux-amd64.tgz` and export from stock `deepseek-ai/DeepSeek-V4.1-Flash-1017`, then serve with [serve.sh](serve.sh):
  ```bash
  FLARE=./flare/flare ./serve.sh
  ```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); full lossless gate results are in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## 1. Study Goal & Executive Summary

Can two 96 GB Blackwell GPUs (`192 GB` aggregate VRAM) serve a **`~276 GiB` full-precision stock NVFP4 MoE model** (`40` MoE layers × `384` experts + `188.8 GiB` FP8 Engram) **without re-quantizing weights** and **without dynamic offload/eviction predictors**, while keeping `> 1.0M` live KV tokens and full `15,360`-token row-sharded prefill?

Instead of dynamic LRU/predictor paging, we tested Hyperflare's static **VMM-aligned `MixedRegion` global route-weighted hot-expert allocation** (`GLOBAL_HOT_BUDGET=1`, `HOT=251` avg experts/layer across `PARK=0-39` → **`93.88%`** route coverage in VRAM, **`6.12%`** cold tail in pinned host RAM) paired with **disk-backed Engram + `32 GiB` row cache + lookahead prefetch** and **no BRRR** (`b12x` `MoEDynamicKernelSilu` + `ClusterMhcAllReducePostYNorm`).

### Five Core Findings

1. **Zero-Requantization TP2 Is Clean & 100% Lossless:** Just `+41 / -4` lines over the unified runtime/kernel base suffice. Cold boot takes **`52–53 s`**, leaving **`1,135,872` live KV tokens** (`269` shared snapshot slots) and **`~94 GiB` free host RAM** on a `256 GB` host. All lossless gates passed: WARMIND 1.3 DUO `4/4` (including `8/8` concurrent interleaved `0.0`/`1.0`), `verify_fix.py 10`: **`0` TRUE corruptions** pre- and heat-soaked post-bench (`3,178` tokens), `consistency.py 48×4`: **`0.943` top-1 / `0` top-5 misses / `0.0041` med `|dlogprob|`**, long-context NIAH pass, **`0` Engram prefetch errors**, **`0` new NVRM Xids**.
2. **Prefill Reaches `21.0K` Client / `21.1K` Server GPU tok/s — Edging Out TP2 EXL3 at `128K–256K` and `> 2.1×` Faster Than Dynamic-Offload Predictor TP2:** Native SM120 NVFP4 Tensor Cores + row-sharded `15,360`-token prefill hit **`11.2K / 16.8K / 19.7K / 21.0K / 20.6K`** client tok/s (`11.3K / 17.0K / 19.8K / 21.1K / 20.7K` server GPU tok/s) at `8K / 32K / 64K / 128K / 256K` — beating TP2 EXL3 Wave 23 (`20.7K / 20.5K`) at `128K–256K` despite disk Engram, and running **`+70%` to `+117%` faster** than PR #150's dynamic-offload predictor TP2 (`6.7K / 8.6K / 9.1K`).
3. **Decode Hits `149–154 tok/s` (`C=1`) and `369 tok/s` (`C=8`), Saturated by PCIe/DDR5 Cold-Expert Bandwidth:** Sustained decode runs **`+49%` (`C=1`) to `+102%` (`C=8`) faster** than PR #150's dynamic-offload predictor TP2 (`100.0 / 165.5 / 183.1 tok/s`), and real-world coding (`tetristest.py`, `38,970` tokens) sustains **`131.73 tok/s`** (**`176.12 tok/s` peak**). It trails TP2 EXL3 Wave 23 (`269 / 627 / 892 tok/s`, also non-BRRR) by `1.8×–2.4×` purely because **`6.12%` cold misses vs `0.23%`** triggers `26×` more cold host-RAM expert fetches.
4. **Hard Roofline Proof Against Porting BRRR to `~94%`-Hot Offloaded TP2:** SQLite kernel tracing and live NVML PCIe counters prove that **`~70%` of `C=1` (`14.2 ms/g`) and `~85%` of `C=8` (`34.8–42.2 ms/g`) is pure host-RAM cold-expert PCIe RX**, following an exact **`~170 µs` staircase per cold expert hit** (`~6.64 MiB/GPU ÷ ~40 GB/s`) with aggregate live PCIe RX pinned at **`66.9 GB/s` (`C=1`) → `89.2 GB/s` avg / `98.8 GB/s` peak (`C=8`)**. A TP2 BRRR port could save at most `~1.5 ms/step` (`+10–12%` at `C=1`, only `+3.5–5.5%` at `C=8`) — **low ROI** compared to attacking cold-expert residency or cold-tail transfer bytes.
5. **Two Real Non-BRRR Bugs Uncovered & Resolved:** Non-BRRR, non-EXL3 decode/verify exposed a latent **Layer 13 collective deadlock** (`engram_side_stage2` `OneshotAllReduce` colliding with `attn_fused_mhc` `ClusterMhcAllReducePostYNorm` on the same single-channel `b12x` Lamport epoch/slot table — fixed in `5ca7f099`) and a **lazy speculative graph VRAM reserve shortfall** (`3 MiB/slot` BRRR estimate vs `~8–10 MiB/graph` non-BRRR graphs — fixed at serve time via `HEADROOM_MIB=64`, `LAZY_SPEC_SLOTS=8`, `LAZY_SPEC_SLOT_CAP_MIB=12`).

---

## 2. System Architecture & Memory Budget

```mermaid
flowchart LR
    subgraph Host["Host RAM (251 GiB DDR5-6000, ~157 GiB used / ~94 GiB free)"]
        Cold["Cold Stock NVFP4 Experts<br/>~133 experts/layer (92.4 GiB total)<br/>6.12% of decode routes"]
        EngCache["Disk Engram Row Cache<br/>32 GiB RAM + 5.7 GiB FP8 Scales<br/>+ MWAITX Lookahead Prefetch"]
        HostEmbed["Host-Parked Embeddings / Vision / Markov<br/>+ 7 GiB Host Prefix Cache"]
    end

    subgraph NVMe["PCIe Gen5 NVMe"]
        EngDisk["FP8 Engram Tables<br/>188.8 GiB on disk"]
    end

    subgraph GPUs["2x RTX PRO 6000 Blackwell (192 GB GDDR7, TP2, C=8)"]
        Hot["Hot Stock NVFP4 Experts (VMM MixedRegion)<br/>HOT=251 avg/layer (206..292 DP)<br/>93.88% of decode routes | 186.5 GiB GPU"]
        KV["Live KV Cache<br/>1.9 GiB -> 1,135,872 KV tokens<br/>269 shared snapshot slots"]
        Graphs["108 Graphs | 1,104 MiB pool0<br/>64 MiB PeerStorage | 8x12 MiB lazy spec"]
    end

    EngDisk -->|"Async prefetch (0 errors)"| EngCache
    EngCache -->|"~13-70 us/step"| GPUs
    Cold -->|"67-89 GB/s live PCIe RX<br/>(peak 98.8 GB/s, ~170 us/cold expert)"| GPUs
```

### Runtime Memory Footprint (`gb202-tp2-202612041656`)

| Component | Measured Value | Notes |
|---|---:|---|
| **GPU Model Memory (2 GPUs total)** | **`186.5 GiB`** (`93.62 GiB/GPU` loaded) | `HOT=251` avg/layer (`PARK=0-39`, `GLOBAL_HOT_BUDGET=1`, `WOA_SINGLE=1`, `VRAM_RECLAIM=1`) |
| **Host Model Memory** | **`92.4 GiB`** | Cold stock NVFP4 expert tail (`~133` experts/layer) + host-parked embeddings/vision/Markov |
| **Engram Storage** | **Disk + `32 GiB` row cache** (`5.7 GiB` scales) | `188.8 GiB` FP8 tables on NVMe; `MWAITX` wait + `PREFETCH_WORKERS=2` lookahead |
| **Graph Capture Pool (`pool0`)** | **`1,104.00 MiB / GPU`** | Hole-free strip-packing `pool0` compaction |
| **TP2 Comm (`PeerStorage.owned`)** | **`64.00 MiB / GPU`** | Single-channel `b12x` PCIe oneshot + DMA prefill ring (`FLARE_DS41_COMPACT_ONESHOT=1`) |
| **Graphs / Kernels / Stack** | **`108` graphs · `13,138` kernels · `128 B` stack** | Largest kernel stack `128 B` (`MoEDynamicKernelSilu`) → `STACK_LIMIT=128` |
| **Lazy Graph Cache & Headroom** | **`18` prefill (`3` cached) + `51` spec (`8` cached)** | `HEADROOM_MIB=64`, `LAZY_SPEC_SLOTS=8`, `LAZY_SPEC_SLOT_CAP_MIB=12` |
| **Live KV Cache & Snapshots** | **`1,135,872` KV tokens** (`8,874` pages, `1.9 GiB`) | **`269` shared snapshot slots**; `7.0 GiB` host prefix cache (`27,803` slots) |
| **Host RAM RSS / Free (`256 GB` host)** | **`~157 GiB` used / `~94 GiB` available** | Comfortable headroom for OS/page cache |
| **Cold Boot Time** | **`52–53 s`** (`44.2 s` weight load) | Zero warmup needed; ready for `C=1..8` immediately |

### `HOT` vs. KV Capacity vs. Route-Coverage Tradeoff (`PARK=0-39`, `GLOBAL_HOT_BUDGET=1`)

| `HOT` Avg / Layer | Global-DP Range (Min–Max, Med) | Global-DP Route Coverage | Cold Miss Rate | Uniform Coverage | Live KV Tokens (`HEADROOM=64`) | Notes |
|---:|---:|---:|---:|---:|---:|---|
| **`251`** *(tested)* | `206–292` (med `255`) | **`93.88%`** | **`6.12%`** | `93.64%` | **`1,135,872`** *(measured)* | Target `1.0–1.5M` KV bullseye; max hot residency |
| **`247`** *(measured)* | `201–287` (med `251`) | **`93.46%`** | `6.54%` | `93.21%` | **`~2.69M`** (`2.75M` @ `H=16`) | `+1.55M` KV for only `+0.42%` extra cold miss rate |
| **`240`** *(projected)* | `192–280` (med `246`) | **`92.69%`** | `7.31%` | `92.44%` | **`~4.7M`** | High-KV long-context option (`~+19%` more cold hits vs `251`) |
| **`220`** *(projected)* | `173–264` (med `223`) | **`90.23%`** | `9.77%` | `89.97%` | **`~10M+`** | Heavy cold-miss penalty (`+60%` more cold hits vs `251`) |

---

## 3. Benchmarks & Lossless Verification (`450 W` PL, `llm-decode-bench v0.9.2`)

### 3.1 Standalone Cold Prefill (`C=1`, Client / Server GPU tok/s)

| Context | Tokens | TTFT (s) | **TP2 Stock NVFP4 (`HOT=251`, Disk Engram)** | Live PCIe RX / TX (MB/s) | TP2 EXL3 W23 (`HOT=330`, RAM Engram) | PR #150 Predictor TP2 (`68G/280G`) |
|---|---:|---:|---:|---:|---:|---:|
| **`8K`** | `~8,192` | `0.73` | **`11,231` / `11,337`** (`N=8`) | `42,979 / 10,573` | `18,328` / `18,643` | `6,671` |
| **`32K`** | `32,767` | `1.95` | **`16,844` / `16,970`** (`N=5`) | `71,724 / 17,617` | `20,074` / `20,229` | `8,624` |
| **`64K`** | `65,533` | `3.33` | **`19,683` / `19,771`** (`N=3`) | `85,798 / 26,974` | `20,696` / `20,804` | `9,091` |
| **`128K`** | `~131,072` | `6.24` | **`21,007` / `21,123`** (`N=2`) | `82,812 / 26,466` | `20,694` / `20,838` | — |
| **`256K`** | `262,145` | `12.71` | **`20,631` / `20,731`** (`N=1`) | `69,272 / 21,464` | `20,549` / `20,624` | — |

### 3.2 Sustained Decode & Real-World Coding (`32K` / `128K`, `BUDGET=32`, `ALPHA=1.0`, Disk Engram `32 GiB` Cache)

| Workload | **Agg tok/s** | **Per-Req tok/s** | **Verif/s** (`accept`) | **GPU Step (`ms/g`)** | **Engram Wait** | **Live PCIe RX avg / max (GB/s)** | **Power avg / max (W)** | TP2 EXL3 W23 (`HOT=330`) | PR #150 Predictor TP2 (`68G/280G`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`32K C=1`** | **`149.0`** | `149.0` | `70.40` (`2.12`) | **`14.183 ms`** | `70.0 µs` | **`66.9` / `83.3`** | `489 / 515 W` | `269.2` (`9.2 ms`) | `100.0` (`17.31 ms`) |
| **`128K C=1`** | **`154.2`** | `154.2` | `74.39` (`2.07`) | **`13.435 ms`** | `61.2 µs` | **`54.7` / `78.4`** | `504 / 512 W` | `257.7` (`9.4 ms`) | — |
| **`32K C=4`** | **`287.3`** | `71.8` | `38.93` (`2.15`) | **`25.449 ms`** | `27.4 µs` | **`84.1` / `91.3`** | `488 / 536 W` | `626.6` (`14.2 ms`) | `165.5` |
| **`128K C=4`** | **`274.2`** | `68.6` | `36.53` (`2.08`) | **`27.164 ms`** | `27.6 µs` | **`85.3` / `92.2`** | `472 / 502 W` | `625.0` (`14.4 ms`) | — |
| **`32K C=6`** | **`319.7`** | `53.3` | `31.27` (`2.16`) | **`31.373 ms`** | `21.4 µs` | **`80.1` / `87.7`** | `470 / 491 W` | — | — |
| **`128K C=6`** | **`332.3`** | `55.4` | `32.07` (`2.07`) | **`31.020 ms`** | `13.1 µs` | **`86.1` / `98.3`** | `472 / 525 W` | — | — |
| **`32K C=8`** | **`369.1`** | `46.1` | `28.60` (`2.13`) | **`34.818 ms`** | `24.8 µs` | **`83.2` / `96.5`** | `478 / 509 W` | `891.9` (`19.4 ms`) | `183.1` |
| **`128K C=8`** | **`366.6`** | `45.8` | `23.60` (`2.16`) | **`42.177 ms`** | `13.5 µs` | **`89.2` / `98.8`** | `465 / 489 W` | `849.2` (`19.7 ms`) | — |
| **Tetris ×1** | **`131.73`** | *(MAX **`176.12`**)* | — | `38,970` tok in `295.8 s` | — | — | — | `264.2 / 419.6` | — |

### 3.3 Lossless Quality Summary (Full Table in [qualification/SUMMARY.md](qualification/SUMMARY.md))
- **WARMIND 1.3 DUO (`verify.py --expect-duo`):** **`4/4 PASS`** pre-bench and post-reboot (including `8/8` concurrent interleaved `0.0` & `1.0`, `1.5→1.0` clamp, parameter-salted prefix cache `hit=3057/3059`, HTTP 400 on undeclared key).
- **`verify_fix.py 10`:** **`0` TRUE corruptions** pre-bench (`1,505` tokens) and heat-soaked post-bench (`1,673` tokens), `0` retries.
- **`consistency.py 48 4` (disk Engram):** `192` positions → **`0.943` top-1 agree**, **`0` decode top-1 missing from prefill top-5**, median `|dlogprob| = 0.0041`.
- **Long-Context NIAH & Prefetch:** `37,970` prompt tokens exact recall in `2.89 s`; **`0` Engram prefetch errors**; **`0` new NVRM Xids** (`423 == 423`).

---

## 4. Kernel & PCIe Roofline Analysis (and BRRR Port ROI)

From SM120 SQLite kernel profiling (`speculative1x6`, `W=6`, GPU 0, Layers `0..12`):
- **`MoEDynamicKernelSilu` (`grid=(1,1,188)`) consumed `5,417.0 µs` of `7,751.2 µs` total GPU kernel time (`69.9%`)** with per-layer durations:
  ```text
  [197.3, 532.1, 194.7, 363.1, 369.7, 362.7, 534.2, 193.9, 195.8, 362.6, 1042.3, 702.7, 365.8] us
  ```
- Every layer falls onto an exact **`~170 µs` per cold host-RAM expert** staircase (`195 / 365 / 533 / 703 / 1,042 µs` for `1 / 2 / 3 / 4 / 6` cold experts). Each TP2 NVFP4 expert shard is `~6.64 MiB/GPU`, matching `~39.3 GB/s` per-GPU PCIe RX (`~78.6 GB/s` aggregate) and live NVML telemetry (**`66.9 GB/s` at `C=1` → `89.2 GB/s` avg / `98.8 GB/s` peak at `C=8`**).
- All non-MoE kernels in the BRRR-fusible tail (`ClusterMhcAllReducePostYNorm`, Sinkhorn, router, shared expert, steering, `OneshotLaunch`) sum to only **`~2.2–2.7 ms/step`** across 40 layers.
- **BRRR Port Verdict:** Saving `~1.5 ms/step` via a TP2 BRRR port yields at most **`+10–12%` at `C=1`** (`149 → ~166 tok/s`) and **`+3.5–5.5%` at `C=4..8`** (`369 → ~386 tok/s`) — **low ROI** for a `~94%`-hot host-offloaded config. BRRR only becomes high-ROI when cold-expert misses drop below `< 1%` (`>= 99%` VRAM-resident).

---

## 5. Engineering Issues Found & Resolved (`+41 / -4` Lines Over Base)

1. **Layer 13 Collective Deadlock (`engram_side_stage2` vs. `attn_fused_mhc`) — Fixed (`5ca7f099`):** Non-BRRR, non-EXL3 decode/verify enables `attn_fused_mhc` (`ClusterMhcAllReducePostYNorm`) on Layer 13 while `self.attention.concurrent_query` forced `defer_engram_side=False`, launching `engram_side_stage2` (`OneshotAllReduce`) concurrently with `attn_fused_mhc` on the same single-channel `b12x` Lamport epoch/slot table. Adding `defer_after_attn_reduce` in `decoder.py` serializes `_launch_engram_side(normalized)` strictly after `attn_fused_mhc` while keeping 100% overlap with Layer 13 attention (`0` speed regression).
2. **Non-BRRR Lazy Spec Graph Reserve (`cuGraphInstantiateWithFlags` OOM at `C=4`):** The default `3 MiB/slot` spec reserve assumes `~650–700`-node BRRR graphs, whereas non-BRRR graphs have `~2,200+` nodes (`~8–10 MiB/graph`). Fixed at serve time in [serve.sh](serve.sh) via `HEADROOM_MIB=64`, `LAZY_SPEC_SLOTS=8`, `LAZY_SPEC_SLOT_CAP_MIB=12`.
3. **CUDA Stack Limit Floor (`STACK_LIMIT=128 B`):** `MoEDynamicKernelSilu` requires `128 B` per thread (vs `32 B` for TP3 BRRR).
4. **Export VRAM Headroom (`FLARE_DS41_EXPORT_HOT`, `1ca40ab4`):** Added `declared_device_bytes` support on stock NVFP4 `MixedRegion` banks so cold tuning (`EXPORT_HOT=120`) and cached compiles (`EXPORT_HOT=200`, `2` parallel workers) run cleanly while preserving the full `HOT=251` serve layout.
5. **TP2 Planner & Row-Shard Prefill (`949d5fed`, `250af29a`):** Enabled `row_shard_prefill_world_sizes=(2, 3, 4)` + 512-aligned prefill ladder and credited `WOA_SINGLE=1` (`-688 MiB`) and `VRAM_RECLAIM=1` (`-750 MiB`) in `recipe.py:_parked_bytes()`.

---

## 6. Prioritized Next Steps (DS41 TP2 & Larger Host-Offloaded MoE Models)

1. **Upstream the Two Core Fixes:** Merge `defer_after_attn_reduce` (`5ca7f099`) + unit test into `hyperflare-recipes`, and make `helios/src/execution/lazy_graphs.rs` scale per-slot VRAM reserves proportionally to actual `CUgraph` node count rather than a fixed `3 MiB` BRRR constant.
2. **Attack the `70–85%` Cold-Expert PCIe Bottleneck Directly:**
   - **Hybrid static VMM hot + targeted cold-tail async prefetch:** Keep `93.9%` hot experts pinned in VRAM (zero eviction churn) and kick off async H2D prefetch for *only* the `6.1%` cold tail during attention/post-router windows (e.g., conditioning early-layer cold prediction on DSpark/hidden state).
   - **Mixed-precision hot/cold storage:** Keep hot experts in stock NVFP4 (`> 90%` of activations) and compress *only* the host-parked cold tail (`2–3 bpw`), cutting cold PCIe transfer bytes by `~35–50%` (`170 µs → ~90–110 µs`/cold expert).
   - **Workload-calibrated route histograms:** Replace general route counts (`order-mix-provisional-exl3S`) with target-workload histograms to cut cold misses by `10–25%` with zero code changes.
3. **Follow-Up Sweeps on This Stack:**
   - Benchmark **`HOT=247`** (`~2.7M` KV, `93.46%` hot) vs `HOT=251` (`1.14M` KV, `93.88%` hot) to quantify exact decode delta for `2.4×` more KV.
   - Re-test **`B12X_PCIE_TP2_PLAIN_REMOTE_PUSH=1`** now that the Layer 13 deadlock is resolved.
   - Reserve **TP2 BRRR** for `>= 99%`-VRAM-resident TP2 models where kernel/collective overhead dominates rather than PCIe cold-expert fetches.

---

## 7. Test System, Licenses & Credits

- **Test System:** `2 × RTX PRO 6000 Blackwell Workstation Edition` (`96 GB`, SM120, PCIe Gen5 ×16, **450 W PL**, ECC off, persistence mode on, PCIe ACS off, PCIe MRRS `4096 B`); AMD Ryzen Threadripper PRO 7965WX (24-core Zen 4, `MWAITX` active); `256 GB` DDR5-6000 (8-ch); PCIe Gen5 ×4 NVMe; NVIDIA driver `615.71.09`, CUDA `13.3`.
- **DeepSeek-V4.1-Flash-1017 weights:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, and `flashinfer`:** Apache-2.0 (see [licenses/](licenses/) and third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar), [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
