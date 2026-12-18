# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-18 (18:22 EST)  
> **Live Upstream PRs:** **`18` MERGED + `14` OPEN + `3` Closed (`#1063`, `#1192`, `#1204`)** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` & Merge Board (`35` tracked PRs total):**
> - **`18` MERGED into upstream `main`!!**
>   - **`local-inference-lab/flashinfer` — `9 / 9` = `100%` CLEAN SWEEP MERGED (`22:43–23:01Z`)!!**
>     - **`#578`** (`20a18705`), **`#579`** (`41dd8d68`), **`#580`** (`bb66c864`), **`#581`** (`5780f1a8`), **`#582`** (`52c07864`), **`#583`** (`a55d348f`), **`#584`** (`01871bfc`), **`#585`** (`54d7520b`), **`#586`** (`36df0cfc`) — *ALL cross-repo FlashInfer DCP (`#578–#581`, `#586`) and perf/bugfix (`#582–#585`) blockers are now LIVE on `flashinfer@main`!*
>   - **`local-inference-lab/hyperflare-recipes` — `4` MERGED (`22:45–22:46Z`)!!**
>     - **`#497`** (`a0d9ec4a`, `fused_mxfp8_wo already_mapped`), **`#499`** (`0c4b678a`, `parallel_draft active_steps > 0`), **`#500`** (`92822b02`, Engram P2P `wait_stream`), **`#502`** (`fec37af2`, fused owner top-k + `PreparedOwnedRowAllGather`) — *(plus companion `#478` `8fc319d8` merged at `22:52Z`!)*
>   - **`NVIDIA/hyperflare-inference` — `5` MERGED (`00:57Z` & `17:02Z`)!!**
>     - **`#1058`** (`63f15e32`, sole `flare-core` requirement for DCP export), **`#1194`** (`427ac543`, rotated per-rank `decl_key` reconciliation), **`#1189`** (`f4388d4e`, `DCP=3` superpage=384 unit tests), **`#1085`** (`447388d6`, errored-request resurrection fix), **`#1193`** (`73d58e35`, x86_64 `MONITORX/MWAITX` coherent host waits: `-9.4°C` to `-12.7°C` CPU cooling!)
> - **`4` Open `Ready To Merge` (`0` Blockers / `0` Should fix) + `1` Zero-Blocker (`#498` R5 `0B/2S` → pushed `1f193189` fixing R5 S1) — `23` MERGED / CLEARED!**
>   - `local-inference-lab/hyperflare-recipes`: **`#501`** (`fc84caa8`, `Ready To Merge`, `MERGEABLE`, `pytest` PASS — `flashinfer#586` dependency now MERGED!), **`#498`** (`1f193189`, `MERGEABLE` on `main @ 6c758357`, R5 `21:50Z` `0B/2S`, pushed `1f193189` adding `DCPShards.on` subgroup `global_rank` guard + unit test, lint & `depends` PASS, `pytest` running)
>   - `NVIDIA/hyperflare-inference`: **`#1086`**, **`#1195`**, **`#1203`** (`0d739477`, `MERGEABLE/CLEAN`)
> - **`8` Code-Clean Stack PRs (`0` Code-Correctness Bugs Across All 8!):**
>   - `local-inference-lab/hyperflare-recipes` (**`7` PRs — ALL `7/7` verified `0` code-correctness bugs & ALL FlashInfer blockers now MERGED!**):
>     - **`#505`** (`074bd984`, `MERGEABLE` on `main @ 6c758357`, lint & `depends` PASS, `pytest` running): R6/7 (`20:33Z`, `1B/0S`) verified `0` code/hot-path bugs & `0` Should-Fix; its sole prior blocker (`flashinfer#578–#581/#586`) is now **100% MERGED**!
>     - **`#506 → #507 → #508`** (`3035ee67 → a6b8bf51 → b1e26842`, all **`MERGEABLE`** on `main @ a92d6791`): **`#506`** (`3B/0S`), **`#507`** (`3B/3S`, `0` bugs), **`#508`** (`2B/0S`) — cleanly rebased onto `#459`, `#478`, and `#487` (`546/546` CPU tests PASS incl. `#478` + `#487` suites).
>     - **`#509 → #510 → #511`** (`a203828b → 0e5354c7 → b9ffe723`, all **`MERGEABLE`** on `main @ a92d6791`): **`#509`** R10 (`2B/1S`, folded `side_streams.py` Dynamo `SymInt`/`_Unavailable` fix + bound-mode `ConcurrentSharedExpert` fix + tests), **`#510`** R10 (`1B/2S`), **`#511`** R11 (`1B/3S`, `0` code bugs; companion `flashinfer#583` & `flare-core#1194` now **BOTH MERGED**!) — cleanly rebased onto `#458`/`#459`/`#478`/`#487` (`1,061/1,061` CPU tests PASS).
>   - `NVIDIA/hyperflare-inference` (**`1` active PR — `0` code or doc bugs on `main`!**):
>     - **`#1197`** (`ecba9e1e`, R8 `20:05Z`: **`1B/1S`**, `MERGEABLE/CLEAN`): Verified `0` code/doc bugs; only `@lukealonso` naming sign-off (`1B`) and `cargo kani` waiver (`S1`) remain.
> - **`1` `triage:design-review` (Value Report: *"Worth it with changes — resolve Principle 2 / lazy-cache doc conflict first"*):**
>   - `hyperflare-inference#1196` (`639dfc51`, `19:16Z` autobot halt on Principle 2 / `core-principles.md:104` lazy-cache rule): Isolated same-core Row 3 vs Row 4 A/B delivers **`+327,552` static KV (`6.84M → 7.17M`, `+4.79%`)** after `248 MiB/GPU` reserve, **`-40%` graph upload (`2.0s → 1.2s`)**, **`512K C=13` (`1,571.4 tok/s`)**, and **zero prefill overhead** (`XID_DELTA=0`); awaits maintainer decision on Principle 2 / `#927` deferral policy.
> - **`3` Closed (Superseded / Withdrawn after A/B):**
>   - `hyperflare-inference#1063`, `#1192`, `#1204` *(details below)*.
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
>
> *(Full tables, warm prefill, `verif/s` matrices, and `#1196` vs `#927` reconciliation in [DeepSeek-V4.1-Flash Hyperflare-tp3-fresh-main-20261218/README.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-fresh-main-20261218/README.md).)*

---

## Quick E2E Checkout Guide (`DCP=2/3/4`)

To test the **complete end-to-end Architecture B `DCP=2/3/4`** stack on `3 × RTX PRO 6000` (or `TP=2/4`):

- **`NVIDIA/hyperflare-inference` (`flare-core`):**
  - **100% unmodified `origin/main` (`>= b4f58df6`)** — BOTH exporter AND serving binary (`bin/flare`) need **`0` unmerged PRs** now that [`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058) and [`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194) are **MERGED** on `main`!
- **`local-inference-lab/flashinfer` (`b12x`):**
  - **100% unmodified `origin/main` (`>= 52c07864`)** — **ALL 9/9 PRs (`#578–#586`) are now MERGED on `main`** (`0` unmerged PRs needed)!
- **`local-inference-lab/hyperflare-recipes`:**
  - [`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508) *(complete stacked DCP chain tip: `#498 → #501 → #505 → #506 → #507 → #508`; `#497`, `#502`, and `#478` are already **MERGED** on `main`!)*

---

## Dependency & Merge Order

```mermaid
flowchart LR
    subgraph FC0["Earlier Open (flare-core)"]
        O1058["#1058 MERGED"]
        O1085["#1085 MERGED"]
        O1086["#1086 Ready To Merge"]
        O1063["#1063 Closed (Superseded)"]
    end

    subgraph FI["FlashInfer DCP (5/5 MERGED!)"]
        FI578["#578 MERGED"]
        FI579["#579 MERGED"]
        FI580["#580 MERGED"]
        FI581["#581 MERGED"]
        FI586["#586 MERGED"]
    end

    subgraph HR["Hyperflare-Recipes DCP (2 MERGED, 1 Ready, 1 Zero-Blocker, 4 Code-Clean)"]
        HR497["#497 MERGED"]
        HR498["#498 Zero-Blocker R5 (0B/2S -> 1f193189)"]
        HR501["#501 Ready To Merge"]
        HR502["#502 MERGED"]
        HR505["#505 Code-Clean (0 bugs, FI unblocked!)"]
        HR506["#506 Code-Clean (MERGEABLE @ a92d6791)"]
        HR507["#507 Code-Clean (MERGEABLE @ a92d6791)"]
        HR508["#508 Code-Clean (MERGEABLE @ a92d6791)"]
    end

    O1058 --> HR506
    FI579 --> FI586
    FI586 --> HR501
    FI578 --> HR502
    FI580 --> HR505
    FI581 --> HR505
    HR498 --> HR505
    HR501 --> HR505
    HR502 --> HR505
    HR505 --> HR506
    HR497 --> HR507
    HR506 --> HR507
    HR507 --> HR508
```

---

## 1. Earlier Open PRs (`NVIDIA/hyperflare-inference` — `2` MERGED, `1` Open `Ready To Merge`, `1` Closed)

| PR | Autobot / Merge Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | **`MERGED` (`63f15e32`)** | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **MERGED into `main` (`2026-12-18T00:57:55Z`)!** Unblocks `#506/#507/#508`'s sole `flare-core` DCP export requirement. |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`MERGED` (`447388d6`)** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | **MERGED into `main` (`2026-12-18T17:02:13Z`)!** |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix (`mergeable: true`). |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | **`Closed` (Superseded)** | `feat(ignition): support multi-collective capture and compact pool prime plan` | **Closed as superseded (not required by DCP or Wave 47.4):** `#1058` (`63f15e32`), `#1156` (`e0192f51`), and `hyperflare-recipes#478` (`8fc319d8`, `_CaptureCollectives`) are now **MERGED** on `main`. |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Tracked PRs — `8` MERGED, `6` Open)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs — `5/5` **MERGED**!)
| PR | Status | Category | Title | Merge / Verification Notes |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **`MERGED` (`20a18705`)** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | **MERGED into `main` (`2026-12-18T22:44:28Z`)!** |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **`MERGED` (`41dd8d68`)** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | **MERGED into `main` (`2026-12-18T22:44:23Z`)!** |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | **`MERGED` (`bb66c864`)** | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | **MERGED into `main` (`2026-12-18T22:55:49Z`)!** |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **`MERGED` (`5780f1a8`)** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | **MERGED into `main` (`2026-12-18T22:57:08Z`)!** |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **`MERGED` (`36df0cfc`)** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | **MERGED into `main` (`2026-12-18T22:58:03Z`)!** |

### `local-inference-lab/hyperflare-recipes` (`2` **MERGED**, `6` Open)
| PR | Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`MERGED` (`a0d9ec4a`)** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | **MERGED into `main` (`2026-12-18T22:45:57Z`)!** |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | Zero-Blocker R5 (`0B/2S`) → Pushed `1f193189` (`MERGEABLE`) | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | R5 (`21:50Z` on `56ae815f`) hit **`0B/2S / 0 Subtract`**; pushed `1f193189` rebased onto `main @ 3a03cc77` (still `MERGEABLE` on `6c758357`) fixing R5 S1 (`DCPShards.on` explicit `global_rank` guard + `test_dcp_shards_subgroup_requires_explicit_global_rank`, `55 passed, 3 skipped, 0 failed` CPU); CI lint & `depends` PASS, `pytest` running |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | **`Ready To Merge`** (`fc84caa8`) | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | **`0` Blockers / `0` Should fix**, `MERGEABLE`, CI `lint` & `pytest` PASS; companion `flashinfer#586` is now **MERGED**! |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | **`MERGED` (`fec37af2`)** | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | **MERGED into `main` (`2026-12-18T22:46:30Z`)!** |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Code-Clean (`074bd984`, `MERGEABLE`, FI unblocked!) | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | R6/7 (`20:33Z`, `1B/0S`) verified **`0` code/hot-path bugs & `0` Should-Fix**; rebased onto `main @ 3a03cc77` (dropping merged `#502`, still `MERGEABLE` on `6c758357`), CI lint & `depends` PASS; **all 5 companion `flashinfer` PRs (`#578–#581/#586`) are now MERGED!** |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Code-Clean (`3035ee67`, **`MERGEABLE`**) | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, and bootstrap DCPContext lifecycle` | R7 (`20:19Z`) verified **`0` code bugs & `0` Should-Fix**; cleanly rebased onto `main @ a92d6791` (preserving `#459`, `#478` `_CaptureCollectives`/`_clear_tuning_owners`, and `#487` docs); all 5 FlashInfer blockers merged! |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Code-Clean (`a6b8bf51`, **`MERGEABLE`**) | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | R7 (`20:27Z`) verified **`0` code-correctness bugs**; cleanly rebased onto `main @ a92d6791` (incl. merged `#497`, `#458`, `#459`, `#478`, `#487`) |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Code-Clean (`b1e26842`, **`MERGEABLE`**) | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | R7 (`20:31Z`) verified **`0` code/runtime/hot-path bugs & `0` Should-Fix**; cleanly rebased onto `main @ a92d6791` (`546/546` CPU tests PASS incl. `#478` & `#487` suites); all 5 FlashInfer blockers merged! |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR — **`MERGED`!**)
| PR | Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`MERGED` (`f4388d4e`)** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | **MERGED into `main` (`2026-12-18T17:02:04Z`)!** |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`17` PRs — `8` **MERGED**, `7` Open, `2` Closed)

### `local-inference-lab/flashinfer` (`4/4` **MERGED** — `9/9` Repo `100%` Merged!)
| PR | Status | Category | Title | Merge Notes |
|---|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`MERGED` (`52c07864`)** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* | **MERGED into `main` (`2026-12-18T23:01:32Z`)!** |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`MERGED` (`a55d348f`)** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* | **MERGED into `main` (`2026-12-18T22:44:04Z`)!** Unblocks `recipes#511`! |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | **`MERGED` (`01871bfc`)** | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | **MERGED into `main` (`2026-12-18T22:45:13Z`)!** (`+18.9%` `dma_add3 .cs` + L2 GEMM, `+9.7%` `dma_sm_copy` `grid=128`) |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | **`MERGED` (`54d7520b`)** | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | **MERGED into `main` (`2026-12-18T22:43:46Z`)!** (`+5.0–7.2%` PDL chain at `M=8448`) |

### `local-inference-lab/hyperflare-recipes` (`2` **MERGED**, `3` Open Code-Clean)
| PR | Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`MERGED` (`0c4b678a`)** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | **MERGED into `main` (`2026-12-18T22:45:48Z`)!** |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | **`MERGED` (`92822b02`)** | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | **MERGED into `main` (`2026-12-18T22:46:07Z`)!** |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Code-Clean (`a203828b`, **`MERGEABLE`**) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | R10 (`20:59Z`) verified **`0` code bugs**; cleanly rebased onto `main @ a92d6791` (preserving `#458`, `#459`, `#478`, `#487`), folding `side_streams.py` Dynamo `SymInt`/`_Unavailable` fix + R10 S1 bound-mode `ConcurrentSharedExpert` fix + tests (`888/888` CPU PASS) |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Code-Clean (`0e5354c7`, **`MERGEABLE`**) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | R10 (`21:00Z`) verified **`0` code bugs**; cleanly rebased onto `main @ a92d6791` (preserving `#459` RoCE mHC/Sinkhorn & `#478` `_CaptureCollectives`, `968/968` CPU PASS) |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Code-Clean (`b9ffe723`, **`MERGEABLE`**) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | R11 (`21:08Z`) verified **`0` code-correctness bugs**; both cross-repo companions (`flashinfer#583` & `flare-core#1194`) are now **MERGED**! Cleanly rebased onto `main @ a92d6791` (`1,061/1,061` CPU PASS) |

### `NVIDIA/hyperflare-inference` (`8` PRs — `2` **MERGED**, `2` Open `Ready To Merge`, `1` Active, `1` `triage:design-review`, `2` Closed)
| PR | Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | **`Closed` (Withdrawn after A/B)** | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | **Closed cleanly after 3-GPU A/B:** companion `#1193` (now **MERGED**) delivers `-9.4°C` to `-12.7°C` CPU cooling, while standalone `AsyncTransfer` `PinnedWakeWords` regressed 4 MiB DMA throughput `-5.0%` (`264.8 → 251.5 GB/s`, 5/5 trials); zero PRs depend on `#1192`. |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | **`MERGED` (`73d58e35`)** | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | **MERGED into `main` (`2026-12-18T17:02:35Z`)!** Confirmed **`-9.4°C` to `-12.7°C`** post-decode CPU cooling across fresh-`main` Rows 3–5. |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **`MERGED` (`427ac543`)** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | **MERGED into `main` (`2026-12-18T00:58:25Z`)!** Unblocks `#511`'s `flare-core` dependency. |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | **`0` Blockers / `0` Should fix** on `59d1817f` (`MERGEABLE`, rescoped pure 2-file descriptor-guard bugfix) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` / `triage:design-review` (`639dfc51`, `19:16Z`) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Value report *"Worth it with changes"* — halted on Principle 2 / `core-principles.md:104` lazy-cache policy (`#927`); isolated Row 3 vs Row 4 A/B delivers **`+327,552` static KV (`+4.79%`)**, **`-40%` graph upload**, **`512K C=13`**, **`0%` prefill penalty**; awaits maintainer policy call |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Code-Clean R8 (`ecba9e1e`, **`1B/1S`**, `0` code/doc bugs) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | R8 (`20:05Z` on `ecba9e1e`) verified **`0` code/doc bugs** (`MERGEABLE/CLEAN`, `644/644` `scheduler::`, `877/877` sim PASS); only `@lukealonso` naming sign-off (`1B`) & `cargo kani` waiver (`S1`) remain |
| **[`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** | **`Ready To Merge`** (`0d739477`) | Tokenizer Perf | `perf(tokenizer): fast byte-level BPE encoder with ignore_merges and pre-tokenized fast path` | **`0` Blockers / `0` Should fix** on `0d739477` (`MERGEABLE/CLEAN`); live 3-GPU `/v1/messages/count_tokens` A/B **`6.91×` (64 KiB `C=1`)**, **`13.39×` (256 KiB `C=4`)**, **`17.01×` (1 MiB `C=4`, `20.3×` less CPU)**, `0` token diff |
| **[`#1204`](https://github.com/NVIDIA/hyperflare-inference/pull/1204)** | **`Closed` (Superseded)** | Scheduler / 2-Frame | `perf(helios): add guarded slot-disjoint 2-frame lifecycle and prefill pipelining` | **Closed as superseded by merged `#1118` (`b4f58df6`):** `#1118` already merged disjoint state-lifecycle chaining (`Init`/`Restore`/`Resume`/`Snapshot`), non-terminal `Prefill` overlap, wire v12, and TLA+ updates (`+1.1%` concurrent decode); zero PRs depend on `#1204`. |

---

## 4. Wave 47.4 Submission Completeness

All **`35`** tracked PRs across `local-inference-lab/flashinfer` (**`9/9` MERGED!**), `local-inference-lab/hyperflare-recipes` (**`4` MERGED** + `9` open), and `NVIDIA/hyperflare-inference` (**`5` MERGED** + `5` open + `3` closed: `#1063`, `#1192`, `#1204`) are accounted for (`0` unposted items remaining).

---

## 5. Already-Open / Recently-Merged Upstream PRs (Not Duplicated Here)

These Wave 47.4 / related items already had upstream PRs (four now merged!), so we intentionally avoided duplicating them:

| Author | Upstream PR | Status | Scope |
|---|---|---|---|
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1156`](https://github.com/NVIDIA/hyperflare-inference/pull/1156) | **MERGED (`e0192f51`)** | Trim redundant staged `graph_pool` priming segments *(supersedes `#1063` alongside `#1058` + `#478`)* |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1118`](https://github.com/NVIDIA/hyperflare-inference/pull/1118) | **MERGED (`b4f58df6`)** | Chain disjoint state-lifecycle frames (`Init`/`Restore`/`Resume`/`Snapshot`) behind non-blocking text + wire v12 *(largely supersedes `#1204`)* |
| **`voipmonitor`** | [`local-inference-lab/flashinfer#567`](https://github.com/local-inference-lab/flashinfer/pull/567) | **MERGED (`2de5e7e9`)** | `include_tiled=False` on `wo_mxfp8.py` (`688 MiB/GPU`) |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478) | **MERGED (`8fc319d8`)** | `staged.py` `packed_speculation` 6 args, `clear_tuning_owners`, `_CaptureCollectives` |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#475`](https://github.com/local-inference-lab/hyperflare-recipes/pull/475) & [`#476`](https://github.com/local-inference-lab/hyperflare-recipes/pull/476) | Open | Persistent arena `weight_gather` + TP3/TP2/TP1 VRAM diet *(partial overlap with `#510`)* |
| **`jcartu`** | [`local-inference-lab/hyperflare-recipes#449`](https://github.com/local-inference-lab/hyperflare-recipes/pull/449) | Open | Unbacked VMM `ScratchPool` tuning-borrow guard |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1121`](https://github.com/NVIDIA/hyperflare-inference/pull/1121) & [`#1120`](https://github.com/NVIDIA/hyperflare-inference/pull/1120) | Open | Offline stateless fat-cubin consolidation + `--no-vision` / `--max-prefill-chunk` graph pruning |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1039`](https://github.com/NVIDIA/hyperflare-inference/pull/1039) | Open | Sequence of collective runtimes in `capture_forwards` *(supersedes `#1063` alongside merged `#1156`)* |
| **`fernandaspets`** | [`local-inference-lab/hyperflare-recipes#405`](https://github.com/local-inference-lab/hyperflare-recipes/pull/405) | Open | Vectorized 2D tiled L2-shared Markov step kernel |
