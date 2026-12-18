# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-18 (16:36 EST)  
> **Live Upstream PRs:** **`5` MERGED + `27` OPEN + `3` Closed (`#1063`, `#1192`, `#1204`)** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` Board (`35` tracked PRs total):**
> - **`5` MERGED into upstream `NVIDIA/hyperflare-inference@main`!!**
>   - **`#1058`** (`63f15e32`, `00:57Z`) — *sole `flare-core` requirement for DCP export is LIVE on `main`!*
>   - **`#1194`** (`427ac543`, `00:58Z`) — *rotated per-rank `decl_key` reconciliation (companion to `#511`) is LIVE on `main`!*
>   - **`#1189`** (`f4388d4e`, `17:02Z`) — *`DCP=3` superpage=384 geometry, alignment, resume, and offload unit tests are LIVE on `main`!*
>   - **`#1085`** (`447388d6`, `17:02Z`) — *pipelined errored-request resurrection & forecast pollution fix is LIVE on `main`!*
>   - **`#1193`** (`73d58e35`, `17:02Z`) — *x86_64 `MONITORX/MWAITX` coherent host waits (`-9.4°C` to `-12.7°C` CPU cooling!) are LIVE on `main`!*
> - **`17` Open `Ready To Merge` (`0` Blockers / `0` Should fix) + `1` Zero-Blocker (`#498` R4 `0B/3S`, pushed `56ae815f` on `777727be` fixing all 3S) — `23` CLEARED / ZERO-BLOCKER!**
>   - `local-inference-lab/flashinfer` (**`9/9` = 100% GREEN!**): **`#578`**, **`#579`**, **`#580`**, **`#581`**, **`#582`**, **`#583`**, **`#584`**, **`#585`**, **`#586`**
>   - `local-inference-lab/hyperflare-recipes` (**`5` green + `#498` R4 `0B/3S` → `56ae815f` on `777727be`:**): **`#497`**, **`#498`** *(R4 `21:00Z` `0B/3S` on `c7e7a081`, all R3 3S closed; pushed `56ae815f` fixing all 3 fresh helper validation edge cases, `53 passed, 4 skipped, 0 failed` CPU, awaiting R5)*, **`#499`**, **`#500`**, **`#501`**, **`#502`**
>   - `NVIDIA/hyperflare-inference` (**`3` open green + `5` merged = `8/10` cleared!!**): **`#1086`**, **`#1195`**, **`#1203`** *(`0d739477`, clean)*
> - **`8` Code-Clean Stack PRs — `20:59–21:08Z` Autobot Wave Landed on `#509–#511` (`0` Code-Correctness Bugs Across All 8!):**
>   - `local-inference-lab/hyperflare-recipes` (**`7` PRs — ALL `7/7` verified `0` code-correctness bugs!**):
>     - **`#505 → #506 → #507 → #508`** (`c15ef6aa → 0c3fe599 → 25da0027 → 5b68c0b2` on `c379b89a`): **`#505` R6/7 (`20:33Z`, `1B/0S`)**, **`#506` R7 (`20:19Z`, `3B/0S`)**, and **`#508` R7 (`20:31Z`, `2B/0S`)** all cleared with **`0` code/hot-path bugs & `0` Should-Fix** (only carried stacking/FlashInfer gates remain); **`#507` R7 (`20:27Z`, `3B/3S`)** verified **`0` code-correctness bugs** (`3B` governance/stacking/non-DCP `gpu_replay.py` gates + `3S` small polish)
>     - **`#509 → #510 → #511`** (`eb9aa18c → 8b260c1c → f1eb6f2a` cleanly rebased onto `main @ 777727be` incl. `#529`): **`#509`** R10 (`20:59Z`, `2B/1S` — R9 Should-Fix & `#529` rebase verified closed; all 3 upstream code-correctness alarms falsified/dropped; `2B` standing governance/isolated-evidence gates + `1S` bound-mode `ConcurrentSharedExpert`); **`#510`** R10 (`21:00Z`, `1B/2S` — `#529` rebase + `packer.py` drop + `flashinfer@main @ 69ede0835` provenance verified clean; `1B` standing stacking/isolated Layer-3 gate + `2S` edge cases); **`#511`** R11 (`21:08Z`, **`1B/3S` — ZERO verified code-correctness bugs remain!** Clean `#529` + `#455` rebase verified; standing Layer-3 isolated `#511` verification gate + owner sign-off + stacked/companion deps + PR body refresh remain)
>   - `NVIDIA/hyperflare-inference` (**`1` active PR — `0` code or doc bugs on `main @ 95002af7`!**):
>     - **`#1197`** (`ecba9e1e`, R8 `20:05Z`: **`1B/1S`** — down from `1B/2S`, `mergeable: true` on `95002af7`): Verified `S2` doc gap closed + `#1113`/`#1242` `checkpoints.rs` fix clean (**ZERO code/doc bugs**); only `@lukealonso` naming sign-off (`1B`) and `cargo kani` waiver (`S1`) remain
> - **`1` `triage:design-review` (Value Report: *"Worth it with changes — resolve Principle 2 / lazy-cache doc conflict first"*):**
>   - `hyperflare-inference#1196` (`639dfc51`, `19:16Z` autobot halt on Principle 2 / `core-principles.md:104` lazy-cache rule, `mergeable: true` on `95002af7`): Cleaned & rebased (`2,846/2,846` `helios` tests, `16/16` TLC TLA+); isolated same-core Row 3 vs Row 4 A/B delivers **`+327,552` static KV (`6.84M → 7.17M`, `+4.79%`)** after `248 MiB/GPU` reserve, **`-40%` graph upload (`2.0s → 1.2s`)**, **`512K C=13` (`1,571.4 tok/s`)**, and **zero prefill overhead** (`XID_DELTA=0`); awaits maintainer decision on Principle 2 / `#927` deferral policy.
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
  - [`#578`](https://github.com/local-inference-lab/flashinfer/pull/578) (`PCIeSmP2PAllGather`) + [`#580`](https://github.com/local-inference-lab/flashinfer/pull/580) (`PCIeDCPKVReconstruct` incl. planar SoA MXFP4 index) + [`#581`](https://github.com/local-inference-lab/flashinfer/pull/581) (`PCIeDCPKVGather`) + [`#586`](https://github.com/local-inference-lab/flashinfer/pull/586) *(stacked on & includes [`#579`](https://github.com/local-inference-lab/flashinfer/pull/579))*
- **`local-inference-lab/hyperflare-recipes`:**
  - [`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508) *(complete stacked DCP chain tip: `#501 → #502 → #498 → #505 → #506 → #507 → #508`)* + [`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497) (`fused_mxfp8_wo already_mapped`) + [`#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478) *(open by `voipmonitor` for `staged.py` + `clear_tuning_owners`)*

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

    subgraph FI["FlashInfer DCP (5/5 Ready To Merge!)"]
        FI578["#578 Ready To Merge"]
        FI579["#579 Ready To Merge"]
        FI580["#580 Ready To Merge"]
        FI581["#581 Ready To Merge"]
        FI586["#586 Ready To Merge"]
    end

    subgraph HR["Hyperflare-Recipes DCP (3 Ready, 1 Zero-Blocker, 4 Code-Clean)"]
        HR497["#497 Ready To Merge"]
        HR498["#498 Zero-Blocker R4 (0B/3S -> R5)"]
        HR501["#501 Ready To Merge"]
        HR502["#502 Ready To Merge"]
        HR505["#505 Code-Clean R6/7 (1B/0S)"]
        HR506["#506 Code-Clean R7 (3B/0S)"]
        HR507["#507 Code-Clean R7 (3B/3S, 0 bugs)"]
        HR508["#508 Code-Clean R7 (2B/0S)"]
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

| PR | Autobot Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | **`MERGED` (`63f15e32`)** | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **MERGED into `main` (`2026-12-18T00:57:54Z`)!** Unblocks `#506/#507/#508`'s sole `flare-core` DCP export requirement. |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`MERGED` (`447388d6`)** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | **MERGED into `main` (`2026-12-18T17:02:13Z`)!** |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix (`mergeable: true`). |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | **`Closed` (Superseded)** | `feat(ignition): support multi-collective capture and compact pool prime plan` | **Closed as superseded (not required by DCP or Wave 47.4):** both `#1058` (`63f15e32`) and `#1156` (`e0192f51`) are now **MERGED** on `main`, and multi-collective capture is covered by `#1039` (and `_CompositeCaptureCollective` in `hyperflare-recipes#506`/`#478`). |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs — `5/5` `Ready To Merge`!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **`Ready To Merge`** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | **`0` Blockers / `0` Should fix** on `323b70de3` (`3 × RTX PRO 6000` eager + `CUDAGraph` PASS) |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **`Ready To Merge`** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | **`0` Blockers / `0` Should fix** on `a3bf9e519` (pure-PyTorch `_dcp.py`, `0` diff on `hierarchical_fused.py`) |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | **`Ready To Merge`** | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | **`0` Blockers / `0` Should fix** on `d443f3197` (opt-in `test_pcie_dcp_kv_reconstruct_gpu.py`, `3-GPU PASS 5.95s`) |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **`Ready To Merge`** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | **`0` Blockers / `0` Should fix** on `e55bc7910` (`3 × RTX PRO 6000` parity + delayed-consumer WAR stress PASS) |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **`Ready To Merge`** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | **`0` Blockers / `0` Should fix** on `8e5a1e2a2` (`40/40` SM120 GPU + CPU tests PASS) |

### `local-inference-lab/hyperflare-recipes` (`7/7` DCP PRs + `1` DCP-Related Fix)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`Ready To Merge`** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | `0` Blockers / `0` Should fix |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | Zero-Blocker R4 (`0B/3S`) → Pushed `56ae815f` (awaiting R5) | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | R4 (`21:00Z` on `c7e7a081`) verified **`0B/3S`** (all 3 R3 Should-Fix items closed, `0` Blockers; fresh read flagged 3 helper validation edge cases); pushed `56ae815f` (`main @ 777727be`): allowed `DCPShards.on(0, 1, "cuda").owner == 0` under capture/`is_compiling()`/`get_proxy_mode()` using pure-device `torch.zeros((1,))` on Triton path, added `world_size`/`ratio`/`rank` validation + `.reshape(())` across `dcp_local_slots`/`dcp_local_record_counts`/`dcp_force_newest_rows`, and enforced full validation parity on `local_to_global_dcp_index_tensor`'s tensor branch (`53 passed, 4 skipped, 0 failed` CPU tests); awaiting R5 `@flare-autobot` |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | **`Ready To Merge`** | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | **`0` Blockers / `0` Should fix** on `fc84caa8` (`23/23` SM120 CUDA PASS `21.97s` overlaid on `flashinfer#586`) |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | **`Ready To Merge`** | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | **`0` Blockers / `0` Should fix** on `28e59acd` (`69` CPU + **`42/42` SM120 1+2-GPU TP CUDA PASS `34.37s`**) |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Code-Clean R6/7 (`c15ef6aa`, **`1B/0S`**, `0` code bugs) | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | R6/7 (`20:33Z`, rebased on `c379b89a`) verified **`0` code-correctness or hot-path defects & `0` Should-Fix**; sole remaining blocker is the 5 unmerged companion `flashinfer` PRs (`#578/#579/#580/#581/#586`) |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Code-Clean R7 (`0c3fe599`, **`3B/0S`**, `0` code bugs) | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, and bootstrap DCPContext lifecycle` | R7 (`20:19Z`, rebased on `c379b89a`) verified **`0` code-correctness bugs & `0` Should-Fix**; only carried governance/stacking/FlashInfer gates remain |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Code-Clean R7 (`25da0027`, **`3B/3S`**, `0` code bugs) | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | R7 (`20:27Z`, rebased on `c379b89a`) verified **`0` code-correctness bugs** (PR body resync, `docs/TODO.txt` 5-PR FlashInfer sync, & tracing/validation hardening verified); `3B` governance/stacking/non-DCP `gpu_replay.py` gates + `3S` small polish (`manifest_parameters`, `PreparedDCPTopK.__call__` validation, `Depends-On:` sync) |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Code-Clean R7 (`5b68c0b2`, **`2B/0S`**, `0` code bugs) | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | R7 (`20:31Z`, rebased on `c379b89a`) verified **`0` code/runtime/hot-path bugs & `0` Should-Fix**; only the 2 carried integration/stacking gates remain (`flashinfer` PRs `#578–#581/#586` + base PRs `#501–#507`) |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR — **`MERGED`!**)
| PR | Autobot Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`MERGED` (`f4388d4e`)** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | **MERGED into `main` (`2026-12-18T17:02:04Z`)!** |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`17` PRs — `1` MERGED, `15` Open, `1` `Review Stopped`)

### `local-inference-lab/flashinfer` (`4/4` `Ready To Merge` — `9/9` Repo 100% Green!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`Ready To Merge`** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* | `0` Blockers / `0` Should fix |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`Ready To Merge`** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* | `0` Blockers / `0` Should fix |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | **`Ready To Merge`** | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | **`0` Blockers / `0` Should fix** on `112612fb2` (`+18.9%` `dma_add3 .cs` + L2 GEMM, `+9.7%` `dma_sm_copy` `grid=128`) |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | **`Ready To Merge`** | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | **`0` Blockers / `0` Should fix** on `5e137565c` (committed `bench_mla_norm_mxfp8.py`, `+5.0–7.2%` PDL chain at `M=8448`) |

### `local-inference-lab/hyperflare-recipes` (`5` Open — `2` `Ready To Merge`, `3` Code-Clean Awaiting Layer-3 E2E / Owner Sign-Off)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`Ready To Merge`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | `0` Blockers / `0` Should fix |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | **`Ready To Merge`** | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | **`0` Blockers / `0` Should fix** on `1164b71d` (`12/12` SM120 CUDA-graph capture/replay PASS `3.04s`) |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Code-Clean R10 (`eb9aa18c`, **`2B/1S`**, `0` code bugs) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | R10 (`20:59Z` on `eb9aa18c`, `main @ 777727be`) verified R9 Should-Fix & `#529` rebase closed and falsified/dropped all 3 upstream code-correctness alarms (**`0` code bugs**); `2B` standing governance/isolated-evidence gates + `1S` bound-mode `ConcurrentSharedExpert` (`223 passed, 18 skipped, 0 failed` CPU) |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Code-Clean R10 (`8b260c1c`, **`1B/2S`**, `0` code bugs) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | R10 (`21:00Z` on `8b260c1c`, stacked on `#509 @ eb9aa18c` / `main @ 777727be`) verified `#529` rebase + `packer.py` drop + `flashinfer@main @ 69ede0835` provenance clean (**`0` code bugs**); `1B` standing stacking/isolated Layer-3 gate + `2S` edge cases (`175 passed, 13 skipped, 0 failed` CPU) |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Code-Clean R11 (`f1eb6f2a`, **`1B/3S`**, **`0` code bugs**) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | R11 (`21:08Z` on `f1eb6f2a`, stacked on `#510 @ 8b260c1c` / `main @ 777727be`): **`1B/3S` — ZERO verified code-correctness bugs remain!** Clean `#529` + `#455` rebase verified; standing Layer-3 isolated `#511` verification gate + owner sign-off + stacked/companion deps + PR body refresh remain (`370 passed, 24 skipped, 0 failed` CPU across 16 suites) |

### `NVIDIA/hyperflare-inference` (`8` PRs — `2` MERGED, `2` Open `Ready To Merge`, `1` Active, `1` `triage:design-review`, `2` Closed)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | **`Closed` (Withdrawn after A/B)** | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | **Closed cleanly after 3-GPU A/B:** companion `#1193` (now **MERGED**) delivers `-9.4°C` to `-12.7°C` CPU cooling, while standalone `AsyncTransfer` `PinnedWakeWords` regressed 4 MiB DMA throughput `-5.0%` (`264.8 → 251.5 GB/s`, 5/5 trials); zero PRs depend on `#1192`. |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | **`MERGED` (`73d58e35`)** | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | **MERGED into `main` (`2026-12-18T17:02:36Z`)!** Confirmed **`-9.4°C` to `-12.7°C`** post-decode CPU cooling across fresh-`main` Rows 3–5. |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **`MERGED` (`427ac543`)** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | **MERGED into `main` (`2026-12-18T00:58:24Z`)!** Unblocks `#511`'s `flare-core` dependency. |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | **`0` Blockers / `0` Should fix** on `59d1817f` (rescoped pure 2-file descriptor-guard bugfix) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` / `triage:design-review` (`639dfc51`, `19:16Z`) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Value report *"Worth it with changes"* — halted on Principle 2 / `core-principles.md:104` lazy-cache policy (`#927`); isolated Row 3 vs Row 4 A/B delivers **`+327,552` static KV (`+4.79%`)**, **`-40%` graph upload**, **`512K C=13`**, **`0%` prefill penalty**; awaits maintainer policy call |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Code-Clean R8 (`ecba9e1e`, **`1B/1S`**, `0` code/doc bugs) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | R8 (`20:05Z` on `ecba9e1e`) verified `S2` doc gap closed + `#1113`/`#1242` `checkpoints.rs` fix (**ZERO code/doc bugs**, `644/644` `scheduler::`, `877/877` sim PASS); only `@lukealonso` naming sign-off (`1B`) & `cargo kani` waiver (`S1`) remain |
| **[`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** | **`Ready To Merge`** (`0d739477`) | Tokenizer Perf | `perf(tokenizer): fast byte-level BPE encoder with ignore_merges and pre-tokenized fast path` | **`0` Blockers / `0` Should fix** on `0d739477` (`mergeable: true / clean`); live 3-GPU `/v1/messages/count_tokens` A/B **`6.91×` (64 KiB `C=1`)**, **`13.39×` (256 KiB `C=4`)**, **`17.01×` (1 MiB `C=4`, `20.3×` less CPU)**, `0` token diff |
| **[`#1204`](https://github.com/NVIDIA/hyperflare-inference/pull/1204)** | **`Closed` (Superseded)** | Scheduler / 2-Frame | `perf(helios): add guarded slot-disjoint 2-frame lifecycle and prefill pipelining` | **Closed as superseded by merged `#1118` (`b4f58df6`):** `#1118` already merged disjoint state-lifecycle chaining (`Init`/`Restore`/`Resume`/`Snapshot`), non-terminal `Prefill` overlap, wire v12, and TLA+ updates (`+1.1%` concurrent decode); zero PRs depend on `#1204`. |

---

## 4. Wave 47.4 Submission Completeness

All **`35`** tracked PRs across `local-inference-lab/flashinfer` (`9`), `local-inference-lab/hyperflare-recipes` (`13`), and `NVIDIA/hyperflare-inference` (`5` **MERGED** + `5` open + `3` closed: `#1063`, `#1192`, `#1204`) are accounted for (`0` unposted items remaining).

---

## 5. Already-Open / Recently-Merged Upstream PRs (Not Duplicated Here)

These Wave 47.4 / related items already had upstream PRs (several now merged), so we intentionally avoided duplicating them:

| Author | Upstream PR | Status | Scope |
|---|---|---|---|
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1156`](https://github.com/NVIDIA/hyperflare-inference/pull/1156) | **MERGED (`e0192f51`)** | Trim redundant staged `graph_pool` priming segments *(supersedes `#1063` alongside `#1058` + `#1039`)* |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1118`](https://github.com/NVIDIA/hyperflare-inference/pull/1118) | **MERGED (`b4f58df6`)** | Chain disjoint state-lifecycle frames (`Init`/`Restore`/`Resume`/`Snapshot`) behind non-blocking text + wire v12 *(largely supersedes `#1204`)* |
| **`voipmonitor`** | [`local-inference-lab/flashinfer#567`](https://github.com/local-inference-lab/flashinfer/pull/567) | Open | `include_tiled=False` on `wo_mxfp8.py` (`688 MiB/GPU`) |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478) | Open | `staged.py` `packed_speculation` 6 args, `clear_tuning_owners`, `_CompositeCaptureCollective` |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#475`](https://github.com/local-inference-lab/hyperflare-recipes/pull/475) & [`#476`](https://github.com/local-inference-lab/hyperflare-recipes/pull/476) | Open | Persistent arena `weight_gather` + TP3/TP2/TP1 VRAM diet *(partial overlap with `#510`)* |
| **`jcartu`** | [`local-inference-lab/hyperflare-recipes#449`](https://github.com/local-inference-lab/hyperflare-recipes/pull/449) | Open | Unbacked VMM `ScratchPool` tuning-borrow guard |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1121`](https://github.com/NVIDIA/hyperflare-inference/pull/1121) & [`#1120`](https://github.com/NVIDIA/hyperflare-inference/pull/1120) | Open | Offline stateless fat-cubin consolidation + `--no-vision` / `--max-prefill-chunk` graph pruning |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1039`](https://github.com/NVIDIA/hyperflare-inference/pull/1039) | Open | Sequence of collective runtimes in `capture_forwards` *(supersedes `#1063` alongside merged `#1156`)* |
| **`fernandaspets`** | [`local-inference-lab/hyperflare-recipes#405`](https://github.com/local-inference-lab/hyperflare-recipes/pull/405) | Open | Vectorized 2D tiled L2-shared Markov step kernel |
