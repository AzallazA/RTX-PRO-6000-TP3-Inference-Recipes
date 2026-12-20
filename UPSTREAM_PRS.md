# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-19 (21:45 EST)  
> **Live Upstream PRs (`36` tracked total):** **`20` MERGED + `10` OPEN + `6` Closed** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Current Action Status:** **`6` of `10` open PRs are `Ready To Merge` (`0B/0SF`)** — `#508`, `#568`, `#509`, `#1086`, `#1195`, `#1203`. The other `4` are maintainer-gated (`#1197` `@lukealonso` sign-off, `#1196` Principle 2 decision) or stacked behind `#509` (`#510`, `#511`).
>
> ### Live Scoreboard (`36` Tracked PRs)
> - **`20` MERGED into upstream `main`:**
>   - **`local-inference-lab/flashinfer` — `9 / 9` (`100%` CLEAN SWEEP MERGED, `0` open):**
>     - `#578`, `#579`, `#580`, `#581`, `#582`, `#583`, `#584`, `#585`, `#586` — *all FlashInfer DCP and SM120 perf/bugfix PRs are live on `flashinfer@main`!*
>   - **`local-inference-lab/hyperflare-recipes` — `6` MERGED:**
>     - `#497` (`fused_mxfp8_wo already_mapped`), `#499` (`parallel_draft active_steps > 0`), `#500` (Engram P2P `wait_stream`), `#501` (DCP bridge kwargs), `#502` (fused owner top-k + `PreparedOwnedRowAllGather`), **`#505`** (folded `#498` + DCP ops/context foundation!)
>   - **`NVIDIA/hyperflare-inference` — `5` MERGED:**
>     - `#1058` (`flare-core` DCP export prereq), `#1085` (errored-request resurrection fix), `#1189` (`DCP=3` superpage=384 tests), `#1193` (x86_64 `MONITORX/MWAITX` coherent host waits: `-9.4°C` to `-12.7°C`), `#1194` (rotated per-rank `decl_key` reconciliation)
> - **`6` Open `Ready To Merge` (`0` Blockers / `0` Should Fix):**
>   - `local-inference-lab/hyperflare-recipes`:
>     - **`#508`** (`bd741292` on `5031dcda`, `MERGEABLE/CLEAN`, 4/4 CI GREEN) — **consolidated end-to-end DCP PR**, full SM120 TP=3 `--dcp` `ignition export` + live `flare run` verified `5,736,192` KV tokens (`Ready To Merge` `0B/0SF`).
>     - **`#568`** (`a0b501bf` on `833a3a55`, `MERGEABLE/CLEAN`, 4/4 CI GREEN) — standalone `side_streams.Task._require_open` AOT `SymInt` fix, deduped vs `#509`, independent plain-`main` SM120 TP=3 export/serve verified (`Ready To Merge` `0B/0SF`).
>     - **`#509`** (`658e54e8` on `833a3a55`, `lint` + `pytest` GREEN, gated only on `Depends-On: NVIDIA/hyperflare-inference#1197`) — **18K prefill overlap ladder + strided compressor + fused SwiGLU up+quant**, full SM120 Layer-2 (`16/17` green, `617 pass, 70 skip`) + TP CUDA (`20/20`) + isolated TP=3 A/B (`prefill18432-split-ctx258048`, `32K` `+1.59%`, `64K` **`+3.05%`**, `351.6K` needle **`+1.97%`** `hit=True`, `XID_DELTA=0`) (**`Ready To Merge` `0B/0SF`**!).
>   - `NVIDIA/hyperflare-inference`: **`#1086`** (`cc83e7c1`), **`#1195`** (`82f1ef19`), **`#1203`** (`0d739477`) — all `Ready To Merge` (`0B/0SF`, `MERGEABLE/CLEAN`).
> - **`2` Maintainer-Decision / Sign-Off Only (`NVIDIA/hyperflare-inference`, `MERGEABLE/CLEAN`, `0` code bugs):**
>   - **`#1197`** (`866a8b43`, `-split-ctx<N>` long-context prefill dispatch): **`cargo kani` `36/36` harnesses verified (`0` failures)** matching CI toolchain (`kani-verifier 0.68.0`, `CBMC 6.11.0`, `nightly-2026-08-21`); awaits only `@lukealonso` contract sign-off!
>   - **`#1196`** (`9d0118f7`, `lazy_graphs` deferred CUDA graph cache): Rust unit + clippy + **`16/16` TLA+ TLC models PASS**; isolated Row 3 vs Row 4 A/B delivers `+327,552` static KV (`+4.79%`), `-40%` graph upload, `512K C=13` (`1,571.4 tok/s`), `0%` prefill penalty; awaits maintainer Principle 2 deferral decision.
> - **`2` Stacked TP=3 Perf PRs (`local-inference-lab/hyperflare-recipes`, `lint` + `pytest` CI GREEN, waiting on `#509` merge + on-head GPU verification):**
>   - **`#510`** (`71702861`) → **`#511`** (`4a0f3a95`): Cleanly re-stacked onto `Ready To Merge` `#509 @ 658e54e8` on `833a3a55` (`0` code bugs verified in prior Autobot reviews, `lint` + `pytest` `20m` CI GREEN; blocked on unmerged `#509`/`#510` + post-base on-head Layer-2/3 GPU A/B).
> - **`6` Closed (Consolidated / Superseded / Withdrawn):**
>   - `hyperflare-recipes`: `#498` (folded into merged `#505`), `#506` & `#507` (consolidated into `Ready To Merge` `#508`)
>   - `hyperflare-inference`: `#1063`, `#1192`, `#1204`
>
> **Full Certified 5-Row Fresh-`main` `TP=3` Benchmark Report (`2×2` + `#1196`, `LAVD 30/30`, `Hotel-Lights 30/30`):**  
> [DeepSeek-V4.1-Flash Hyperflare-tp3-fresh-main-20261218/README.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-fresh-main-20261218/README.md)  
> **Prior Pure-DCP Control (`2026-12-17`):**  
> [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-upstream-main-20261217/README.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-upstream-main-20261217/README.md)  
> **Local Wave 47.4 Reference Writeup:**  
> [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md)
>
> ### Headline 5-Row Fresh-`main` `TP=3` Results (`3 × RTX PRO 6000`, `0` Errors, `XID_DELTA = 0`)
>
> | Row (`--kv-cache-extend off`, `600W` prefill / `450W OC` decode) | Static KV Tokens | Cold Prefill `32K / 256K / 1M` | Decode `32K C=16` | `512K` Max Fit | `1M` Max Fit | CPU `Tctl` | Quality Gate |
> |---|---:|---:|---:|---:|---:|---:|---|
> | **Row 1 (`Main`, non-DCP)** | `2,111,616` (`1.00×`) | `63.5K / 65.3K / 58.4K` | `1,826.4` (`52.0`) | `C=3`: `743.6` | `C=2`: `577.5` | `+74.6°C` | Needles + `1M` PASS |
> | **Row 5 (`Main + Perf/KV`, non-DCP)** | **`2,548,608` (`+20.7%`)** | **`68.1K / 66.8K / 60.1K`** | **`1,856.9` (`53.2`)** | `C=4`: **`882.2`** | `C=2`: `540.4` | **`+65.2°C`** | Needles + `1M` PASS |
> | **Row 2 (`Main + DCP`, stock `flare`)** | **`5,551,104` (`2.63×`)** | `62.7K / 64.6K / 57.8K` | `1,751.0` (`51.3`) | `C=10`: **`1,335.3`** | `C=5`: **`952.2`** | `+75.1°C` | Needles + `1M` PASS |
> | **Row 3 (`Main + DCP + Perf/KV`)** | **`6,837,504` (`3.24×`)** | **`67.5K / 66.2K / 59.3K`** | **`1,801.5` (`52.4`)** | `C=12`: **`1,502.3`** | `C=6`: **`1,036.0`** | **`+63.4°C`** | **Needles + `LAVD 30/30` + `Hotel 30/30`** |
> | **Row 4 (`+ cleaned #1196`, same core)** | **`7,165,056` (`3.39×`)** | **`67.6K / 66.1K / 59.2K`** | **`1,797.2` (`52.2`)** | `C=13`: **`1,571.4`** | `C=6`: **`1,030.3`** | **`+62.4°C`** | Needles + `1M` PASS |

---

## Quick E2E Checkout Guide (`DCP=2/3/4`)

To test the **complete end-to-end Architecture B `DCP=2/3/4`** stack on `3 × RTX PRO 6000` (or `TP=2/4`):

- **`NVIDIA/hyperflare-inference` (`flare-core`):**
  - **100% unmodified `origin/main` (`>= 651d2b76`)** — **`0` unmerged PRs** needed (`#1058`, `#1189`, `#1194` all **MERGED**).
- **`local-inference-lab/flashinfer` (`b12x`):**
  - **100% unmodified `origin/main` (`>= 99b0b71dd`)** — **ALL 9/9 PRs (`#578–#586`) MERGED** (`0` unmerged PRs needed).
- **`local-inference-lab/hyperflare-recipes`:**
  - **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** (`bd741292`, **`Ready To Merge`**, single consolidated PR directly on `main` — `#497`, `#501`, `#502`, `#505` are all **MERGED**!) + **[`#568`](https://github.com/local-inference-lab/hyperflare-recipes/pull/568)** (`a0b501bf`, 4-line `side_streams.py` AOT `SymInt` fix).

---

## Dependency & Merge Order

```mermaid
flowchart LR
    subgraph FC["NVIDIA/hyperflare-inference (5 MERGED, 3 Ready, 2 Maintainer-Gated)"]
        FC1058["#1058 MERGED"]
        FC1085["#1085 MERGED"]
        FC1189["#1189 MERGED"]
        FC1193["#1193 MERGED"]
        FC1194["#1194 MERGED"]
        FC1086["#1086 Ready To Merge"]
        FC1195["#1195 Ready To Merge"]
        FC1203["#1203 Ready To Merge"]
        FC1197["#1197 36/36 Kani (Sign-off)"]
        FC1196["#1196 Design Review"]
    end

    subgraph FI["local-inference-lab/flashinfer (9/9 MERGED!)"]
        FIALL["#578-#586 ALL MERGED"]
    end

    subgraph HR["local-inference-lab/hyperflare-recipes (6 MERGED, 3 Ready, 2 Stacked)"]
        HRMERGED["#497,#499,#500,#501,#502,#505 MERGED"]
        HR508["#508 Ready To Merge (Consolidated DCP)"]
        HR568["#568 Ready To Merge (side_streams Fix)"]
        HR509["#509 Ready To Merge (Depends #1197)"]
        HR510["#510 Stacked on #509"]
        HR511["#511 Stacked on #510"]
    end

    FIALL --> HRMERGED
    HRMERGED --> HR508
    FC1197 --> HR509
    HR509 --> HR510
    HR510 --> HR511
```

---

## 1. `local-inference-lab/flashinfer` (`9/9` **MERGED** — `0` Open)

| PR | Status | Category | Title |
|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **`MERGED`** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **`MERGED`** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | **`MERGED`** | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **`MERGED`** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` |
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`MERGED`** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`MERGED`** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | **`MERGED`** | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and restore DMA_COPY_MAX_GRID=128` |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | **`MERGED`** | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **`MERGED`** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` |

---

## 2. `local-inference-lab/hyperflare-recipes` (`6` **MERGED**, `5` Open, `3` Closed)

| PR | Status | Category | Title | Live Verification / Merge Notes |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`MERGED`** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` | Merged on `main`. |
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`MERGED`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | Merged on `main`. |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | **`MERGED`** | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | Merged on `main`. |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | **`MERGED`** | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | Merged on `main`. |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | **`MERGED`** | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | Merged on `main`. |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | **`MERGED`** | DCP Foundation | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | Merged on `main` (absorbed `#498`). |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | **`Ready To Merge`** (`bd741292`, `0B/0SF`) | End-to-End DCP | `feat(deepseek41): wire grouped-superpage DCP end-to-end across CLI, contract, bootstrap, attention, decoder, and staged compilation` | Consolidated `#506 + #507 + #508` onto `main @ 5031dcda`; 4/4 CI GREEN; full 3× SM120 `--dcp` export (`69` graphs, `4,536` kernels) + live `flare run` **`5,736,192` static KV tokens**, `32K` DCP needle `hit=True`, `C=4` `695.1 tok/s`, `XID_DELTA=0`. **`Ready To Merge`!** |
| **[`#568`](https://github.com/local-inference-lab/hyperflare-recipes/pull/568)** | **`Ready To Merge`** (`a0b501bf`, `0B/0SF`) | AOT Bugfix | `fix(components/side_streams): skip _TASKS and run checks in Task._require_open under torch.compile and SymInt` | Split from `#509` (`0` overlap); rebased onto `main @ 833a3a55`; independent plain-`main @ 1c4b9e62` SM120 TP=3 export (`69/69` graphs) + live `flare run` (`2,169,856` KV, `351.6K` needle `hit=True`, `XID_DELTA=0`) verified. **`Ready To Merge`!** |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | **`Ready To Merge`** (`658e54e8`, `0B/0SF`) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | Rebased onto `main @ 833a3a55` (`20` files, `0` overlap vs `#568`); CI `lint` + `pytest` (`25m40s`) GREEN; Layer-2 `16/17` suites green (`617 pass, 70 skip`) + TP CUDA `20/20` + isolated TP=3 A/B (`prefill18432-split-ctx258048`, `32K` `+1.59%`, `64K` **`+3.05%`**, `351.6K` needle **`+1.97%`** `hit=True`, `XID_DELTA=0`). **`Ready To Merge`** (merge-gated by `Depends-On: NVIDIA/hyperflare-inference#1197`)! |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Stacked (`71702861`, CI `pytest` GREEN) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | Cleanly re-stacked onto `#509 @ 658e54e8` on `833a3a55` (`0` code bugs verified; `lint` + `pytest` `20m` GREEN; waits on `#509` merge + isolated on-head GPU verification). |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Stacked (`4a0f3a95`, CI `pytest` GREEN) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | Cleanly re-stacked onto `#510 @ 71702861` (`0` code bugs verified; both `flashinfer#583` & `flare-core#1194` **MERGED**; `lint` + `pytest` `20m` GREEN; waits on `#510` merge + isolated on-head GPU verification). |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | **`Closed`** (Folded into `#505`) | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | Folded into merged `#505`. |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)**, **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | **`Closed`** (Consolidated into `#508`) | DCP Wiring | `--dcp` CLI/bootstrap (`#506`) + attention DCP wiring (`#507`) | Consolidated into `Ready To Merge` `#508` (`bd741292`). |

---

## 3. `NVIDIA/hyperflare-inference` (`5` **MERGED**, `5` Open, `3` Closed)

| PR | Status | Category | Title | Live Verification / Merge Notes |
|---|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | **`MERGED`** | Export VRAM | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | Merged on `main`. |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`MERGED`** | Scheduler Fix | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Merged on `main`. |
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`MERGED`** | DCP Tests | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | Merged on `main`. |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | **`MERGED`** | Host Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | Merged on `main` (`-9.4°C` to `-12.7°C` CPU cooling). |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **`MERGED`** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | Merged on `main` (unblocks `recipes#511`). |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** (`cc83e7c1`, `0B/0SF`) | Prefix Hash Perf | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix (`MERGEABLE/CLEAN`). |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** (`82f1ef19`, `0B/0SF`) | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | `0` Blockers / `0` Should fix (`MERGEABLE/CLEAN`). |
| **[`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** | **`Ready To Merge`** (`0d739477`, `0B/0SF`) | Tokenizer Perf | `perf(helios): add native byte-level BPE encoder with ignore_merges support` | `0` Blockers / `0` Should fix (`MERGEABLE/CLEAN`); `6.91×`–`17.01×` `/v1/messages/count_tokens` speedup, `0` token diff. |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | **Sign-Off Only** (`866a8b43`, `MERGEABLE/CLEAN`) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | **`cargo kani` `36/36` harnesses verified (`0` failures)** (`kani-verifier 0.68.0` / `CBMC 6.11.0` / `nightly-2026-08-21`); live 3× SM120 `351.6K` `-split-ctx258048` crossing verified with `recipes#509`; `0` code bugs — awaiting only `@lukealonso` contract sign-off! |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | **`triage:design-review`** (`9d0118f7`, `MERGEABLE/CLEAN`) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Rebased onto `main`, Rust unit + clippy + `16/16` TLA+ TLC PASS; `+327,552` static KV (`+4.79%`), `-40%` graph upload, `512K C=13` (`1,571.4 tok/s`), `0%` prefill penalty; awaits maintainer decision on Principle 2 deferral policy. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)**, **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)**, **[`#1204`](https://github.com/NVIDIA/hyperflare-inference/pull/1204)** | **`Closed`** | Superseded / Withdrawn | Multi-collective capture (`#1063`), `AsyncTransfer` wake words (`#1192`), 2-frame lifecycle (`#1204`) | Superseded by merged `#1058`/`#1156`/`#478` (`#1063`) & `#1118` (`#1204`), or withdrawn after A/B regression (`#1192`). |

---

## 4. Already-Open / Recently-Merged Upstream PRs (Not Duplicated Here)

| Author | Upstream PR | Status | Scope |
|---|---|---|---|
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1156`](https://github.com/NVIDIA/hyperflare-inference/pull/1156) | **MERGED** | Trim redundant staged `graph_pool` priming segments |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1118`](https://github.com/NVIDIA/hyperflare-inference/pull/1118) | **MERGED** | Chain disjoint state-lifecycle frames (`Init`/`Restore`/`Resume`/`Snapshot`) + wire v12 |
| **`voipmonitor`** | [`local-inference-lab/flashinfer#567`](https://github.com/local-inference-lab/flashinfer/pull/567) | **MERGED** | `include_tiled=False` on `wo_mxfp8.py` (`688 MiB/GPU`) |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478), [`#475`](https://github.com/local-inference-lab/hyperflare-recipes/pull/475), [`#476`](https://github.com/local-inference-lab/hyperflare-recipes/pull/476) | **MERGED** | `staged.py` `_CaptureCollectives`, persistent arena `weight_gather`, TP3/TP2/TP1 VRAM diet |
| **`jcartu`** | [`local-inference-lab/hyperflare-recipes#449`](https://github.com/local-inference-lab/hyperflare-recipes/pull/449) | **MERGED** | Unbacked VMM `ScratchPool` tuning-borrow guard |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1121`](https://github.com/NVIDIA/hyperflare-inference/pull/1121) & [`#1120`](https://github.com/NVIDIA/hyperflare-inference/pull/1120) | Open | Offline stateless fat-cubin consolidation + `--no-vision` / `--max-prefill-chunk` graph pruning |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1039`](https://github.com/NVIDIA/hyperflare-inference/pull/1039) | Open | Sequence of collective runtimes in `capture_forwards` |
| **`fernandaspets`** | [`local-inference-lab/hyperflare-recipes#405`](https://github.com/local-inference-lab/hyperflare-recipes/pull/405) | Open | Vectorized 2D tiled L2-shared Markov step kernel |
