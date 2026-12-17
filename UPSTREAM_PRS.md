# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-17 (16:56 EST)  
> **Live Upstream PRs:** **`33` open, ALL Ready (non-draft) & `MERGEABLE`** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` Board (`33` open PRs — `33/33` reviewed):**
> - **`13` `Ready To Merge` (`0` Blockers / `0` Should fix):**
>   - `local-inference-lab/flashinfer` (**`6/9` green!**): **`#578`**, **`#579`**, **`#581`**, **`#582`**, **`#583`**, **`#586`**
>   - `local-inference-lab/hyperflare-recipes` (**`3/13` green!**): **`#497`**, **`#498`**, **`#499`**
>   - `NVIDIA/hyperflare-inference` (**`4/11` green**): **`#1085`** *(re-verified on `79c503bb`)*, **`#1086`**, **`#1189`**, **`#1195`**
> - **`2` freshly pushed & awaiting `flare-autobot` re-review:**
>   - `local-inference-lab/hyperflare-recipes#500` (`d3ab998d`, CI registered + `b12x` `pcie_dma.py:3057-3064` citation + SM120 CUDA-graph PASS)
>   - `NVIDIA/hyperflare-inference#1194` (`52717fbe`, Round-2 asymmetric `CompositePlan` fix + `63/63` Gloo + `74,067` randomized sims `0` fails)
> - **`3` `flashinfer` Round-2 items wrapping up (`#580`, `#584`, `#585`):**
>   - **`#580`** (`0B/1S` — moved multi-GPU test to opt-in `test_pcie_dcp_kv_reconstruct_gpu.py`, in pre-push review -> re-pushing shortly for `Ready To Merge`!)
>   - **`#585`** (`0` code bugs / `0` Should Fix — needs reproducible benchmark script + updated PR body + `@voipmonitor` sign-off on `fused_grid=True` default flip)
>   - **`#584`** (fixed `_DmaExecutionState._sync_launchers()` + shared strict bool validation in pre-push review — needs overlapped SM120 benchmark + updated PR body + maintainer sign-off on reversing `#561` defaults)
> - **`13` other `Changes Requested` (active GPU verification wave + parallel workers):**
>   - `hyperflare-recipes#501`: Round-2 review just arrived (inspecting now)
>   - `hyperflare-recipes#502`: `37/38` SM120 CUDA PASS (fixing 1 `PreparationSession` coordinator test)
>   - `hyperflare-recipes#509`: `231/231` existing GPU tests PASS; live SM120 test caught a 256B `ScratchArena` DP-tactic bug in `PreparedFusedMXFP8SwiGLUUpQuant._finalize_preparation()` — fixing cleanly on `#509/#510/#511`!
>   - `hyperflare-recipes#505–#508, #510–#511`: Actively rebasing onto fixed parent PRs
>   - `hyperflare-inference#1192`: All Layer-1 crates + Layer-4 1-GPU/2-GPU CUDA tests PASS (`live_cuda_async_transfer_end_to_end`, `two_gpu_local_threaded_and_parallel_mask_0xff_reclaimed_kv_pages_in_place`, etc.); **live 3× RTX PRO 6000 `flare run` A/B running right now!**
>   - `hyperflare-inference#1193` & `#1197`: **Code cleared pre-push review (`0` code defects)** — squashing clean `AzallazA` DCO commits & building release `flare` binaries for live GPU A/B
>   - `hyperflare-inference#1058`: Rebasing onto `d5ef0773` + adding real-GPU tests for `trial_graph_pool`, `_warmup_pool`, and adjacent-allocation `cuMemsetD8_v2`
> - **`2` `Review Stopped` (Policy / Supersession):**
>   - `hyperflare-inference#1063`: Superseded by open `#1039` + `#1156`
>   - `hyperflare-inference#1196` (`lazy_graphs`): Halted by bot citing pre-DCP `#927` closure — kept open pending maintainer sign-off & isolated `DCP=3` A/B receipt (`+2.36M` KV)
> - **Remaining `2` Wave 47.4 PRs** (fast byte-level BPE encoder `2e71e0ed` built & **running live 3× RTX PRO 6000 TTFT A/B right now** before opening; 2-frame disjoint pipelining finishing Round-2 Layer-1 & mutation checks).  
>
> **Pure-Upstream `origin/main` `DCP=3` vs Non-DCP A/B Proof (unmodified `flare @ a0df39ba`, `1.88M → 4.94M` `2.63×` static KV, full cert + logs):**  
> [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-upstream-main-20261217](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-upstream-main-20261217/README.md)  
> **Full Tuned Stack Writeup (`7.30M` default static KV, `58.8°C` `MWAITX`, `+11–13%` prefill):**  
> [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md)

---

## Quick E2E Checkout Guide (`DCP=2/3/4`)

To test the **complete end-to-end Architecture B `DCP=2/3/4`** stack on `3 × RTX PRO 6000` (or `TP=2/4`):

- **`NVIDIA/hyperflare-inference` (`flare-core`):**
  - Exporter (`heliopause`): [`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058) *(only code change required for DCP export — splits disposable `cuMemsetD8` at allocation boundaries)*
  - Serving binary (`bin/flare`): **100% unmodified `origin/main`** (`0` diff required for DCP)
- **`local-inference-lab/flashinfer` (`b12x`):**
  - [`#578`](https://github.com/local-inference-lab/flashinfer/pull/578) (`PCIeSmP2PAllGather`) + [`#580`](https://github.com/local-inference-lab/flashinfer/pull/580) (`PCIeDCPKVReconstruct` incl. planar SoA MXFP4 index) + [`#581`](https://github.com/local-inference-lab/flashinfer/pull/581) (`PCIeDCPKVGather`) + [`#586`](https://github.com/local-inference-lab/flashinfer/pull/586) *(stacked on & includes [`#579`](https://github.com/local-inference-lab/flashinfer/pull/579))*
- **`local-inference-lab/hyperflare-recipes`:**
  - [`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508) *(complete stacked DCP chain tip: `#501 → #502 → #498 → #505 → #506 → #507 → #508`)* + [`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497) (`fused_mxfp8_wo already_mapped`) + [`#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478) *(open by `voipmonitor` for `staged.py` + `clear_tuning_owners`)*

---

## Dependency & Merge Order

```mermaid
flowchart LR
    subgraph FC0["Earlier Open (flare-core)"]
        O1058["#1058 GPU receipt"]
        O1085["#1085 Ready To Merge"]
        O1086["#1086 Ready To Merge"]
        O1063["#1063 Superseded (#1039/#1156)"]
    end

    subgraph FI["FlashInfer DCP (4/5 Ready To Merge, #580 R2 1-file test split)"]
        FI578["#578 Ready To Merge"]
        FI579["#579 Ready To Merge"]
        FI580["#580 R2 test split (0B/1S)"]
        FI581["#581 Ready To Merge"]
        FI586["#586 Ready To Merge"]
    end

    subgraph HR["Hyperflare-Recipes DCP (8/8 Ready)"]
        HR497["#497 Ready To Merge"]
        HR498["#498 Ready To Merge"]
        HR501["#501 Round-2 review arrived"]
        HR502["#502 GPU test (37/38 PASS)"]
        HR505["#505 Rebasing onto #498/#501/#502"]
        HR506["#506 Rebasing onto #505"]
        HR507["#507 Rebasing onto #506"]
        HR508["#508 Rebasing onto #507"]
    end

    O1058 --> O1063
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

## 1. Earlier Open PRs (`NVIDIA/hyperflare-inference` — `4` PRs, All Ready & `MERGEABLE`)

| PR | Autobot Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | Iterating (`0B/1S`) | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **Only `flare-core` code change needed for DCP export** — zero code bugs; rebasing onto `d5ef0773` + adding real-GPU tests for `trial_graph_pool`, `_warmup_pool`, and adjacent-allocation `cuMemsetD8_v2`. |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`Ready To Merge`** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Re-verified **`0B/0S`** on fresh rebase `79c503bb` onto `d5ef0773`; awaiting dismissal of pre-trim human review. |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | `Review Stopped` (Superseded) | `feat(ignition): support multi-collective capture and compact pool prime plan` | Superseded by open `#1039` (multi-collective capture) + `#1156` (pool prime rewrite with `-32` to `-84 MiB` A/B & 8 CUDA tests). |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs — `4/5` `Ready To Merge`, `#580` `0B/1S` R2!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **`Ready To Merge`** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | **`0` Blockers / `0` Should fix** on `323b70de3` (`3 × RTX PRO 6000` eager + `CUDAGraph` PASS) |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **`Ready To Merge`** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | **`0` Blockers / `0` Should fix** on `a3bf9e519` (pure-PyTorch `_dcp.py`, `0` diff on `hierarchical_fused.py`) |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | Iterating (`0B/1S` R2) | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | Round-2 cleared all Blockers (`0B/1S`); split multi-GPU test to opt-in `test_pcie_dcp_kv_reconstruct_gpu.py` (`d443f3197`) in pre-push review |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **`Ready To Merge`** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | **`0` Blockers / `0` Should fix** on `e55bc7910` (`3 × RTX PRO 6000` parity + delayed-consumer WAR stress PASS) |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **`Ready To Merge`** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | **`0` Blockers / `0` Should fix** on `8e5a1e2a2` (`40/40` SM120 GPU + CPU tests PASS) |

### `local-inference-lab/hyperflare-recipes` (`7/7` DCP PRs + `1` DCP-Related Fix)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`Ready To Merge`** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | `0` Blockers / `0` Should fix |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | **`Ready To Merge`** | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | **`0` Blockers / `0` Should fix** on `01cfa4fe` (`FLARE_RUN_CUDA_TESTS=1` SM120 PASS) |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | Iterating (R2) | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | Round-2 review just arrived on `2095ba08` (inspecting now) |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | Iterating (`4B/5S`) | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | Cleared pre-push review (`080d2185`, standalone on `main`, opt-in `fused=False`); SM120 GPU `37/38` PASS (fixing 1 `PreparationSession` coordinator test before push) |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Iterating (`4B/3S`) | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | Rebasing onto fixed `#498/#501/#502` + fixing `num_pages` warmup specialization + CUDA run |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Iterating (`5B/5S`) | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, pool, and bootstrap DCPContext lifecycle` | Fixing `bootstrap.py` `dcp_context` pass-through + `Depends-On:` + rebase onto `#505` |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Iterating (`5B/4S`) | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | Rebasing onto fixed `#506` + CUDA tests |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Iterating (`4B/3S`) | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | Rebasing onto fixed `#507` + CUDA/export verification |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR)
| PR | Autobot Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`Ready To Merge`** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | `0` Blockers / `0` Should fix (`0` production diff) |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`15` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`4` Ready)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`Ready To Merge`** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* | `0` Blockers / `0` Should fix |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`Ready To Merge`** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* | `0` Blockers / `0` Should fix |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | Iterating (`1B/1S` R2) | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | Fixed `_DmaExecutionState._sync_launchers()` + shared strict bool (`112612fb2`, in pre-push review); needs overlapped SM120 bench + PR body refresh + maintainer sign-off |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | Iterating (Sign-off + Bench) | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | **`0` code bugs / `0` Should Fix** (`62` GPU tests PASS); needs committed reproducible bench script + PR body update + `@voipmonitor` sign-off on `fused_grid=True` |

### `local-inference-lab/hyperflare-recipes` (`5` Ready)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`Ready To Merge`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | `0` Blockers / `0` Should fix |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | Re-reviewing (`d3ab998d`) | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | **Pushed + pinged `@flare-autobot`**: CI registered + `b12x` `pcie_dma.py:3057-3064` citation + `11/11` tests & SM120 CUDA-graph PASS |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Iterating (`4B/5S`) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | `231/231` existing SM120 GPU tests PASS; live SM120 DP-tactic test caught 256B `ScratchArena` `_finalize_preparation` bug — fixing cleanly across `#509/#510/#511` |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Iterating (`6B/5S`) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | Rebasing onto fixed `#509` + restoring `_ASYNC_CSF_PERSISTENT_CTAS` default + CI registration + GPU check |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Iterating (`5B/3S`) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | Rebasing onto fixed `#510` + fixing `weight_gather.py` + `Depends-On: #1194, flashinfer#583` + GPU check |

### `NVIDIA/hyperflare-inference` (`6` Ready)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | Iterating (`2B/2S`) | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | Cleared pre-push review (`9505db8f`), Layer-1 + Layer-4 1-GPU/2-GPU CUDA tests PASS; **running isolated 3-GPU `flare run` A/B now** |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | Iterating (`3B/2S`) | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | **Code cleared pre-push review (`0` code defects)**; squashing clean `AzallazA` DCO commit + building release binary for live GPU A/B |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | Re-reviewing (`52717fbe`) | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | **Pushed R2 + pinged `@flare-autobot`**: asymmetric rotated `CompositePlan` fix + `63/63` Gloo + `74,067` randomized sims (`0` fails) |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | **`0` Blockers / `0` Should fix** on `59d1817f` (rescoped pure 2-file descriptor-guard bugfix) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` (Maintainer Sign-Off) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Halted by bot citing pre-DCP `#927` closure; keeping open for maintainer sign-off + isolated `DCP=3` RTX PRO 6000 A/B (`+2.36M` KV) |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Iterating (`2B/3S`) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | **Code cleared pre-push review (`0` code defects)**; squashing clean `AzallazA` DCO commit + building release binary for live `-split-ctx` GPU A/B |

---

## 4. Final `2` Wave 47.4 PRs Currently Finishing Pre-Push Review

| Item | Target Repo | Status | Notes |
|---|---|---|---|
| **Fast byte-level BPE tokenizer encoder + `ignore_merges`** | `NVIDIA/hyperflare-inference` | Final mutation checks | Finished live `Split` checks, real 128K `tokenizer.json` parity + `push_segment` A/B, and full 5-crate Layer-1 release suites; entering Round-2 pre-push review next. |
| **Guarded slot-disjoint 2-frame pipelining + orphan-free packed prefill** | `NVIDIA/hyperflare-inference` | Full Layer-1 & mutations | Scheduling/TLA+/64-seed sim math verified clean (`12,288` sim runs, `15/15` TLA+); updated all 4 spec docs and running dependent-crate Layer-1 + full mutation sweep. |

---

## 5. Already-Open Upstream PRs (Not Duplicated Here)

These Wave 47.4 / related items already have open upstream PRs, so we intentionally avoided duplicating them:

| Author | Open Upstream PR | Scope |
|---|---|---|
| **`voipmonitor`** | [`local-inference-lab/flashinfer#567`](https://github.com/local-inference-lab/flashinfer/pull/567) | `include_tiled=False` on `wo_mxfp8.py` (`688 MiB/GPU`) |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#478`](https://github.com/local-inference-lab/hyperflare-recipes/pull/478) | `staged.py` `packed_speculation` 6 args, `clear_tuning_owners`, `_CompositeCaptureCollective` |
| **`voipmonitor`** | [`local-inference-lab/hyperflare-recipes#475`](https://github.com/local-inference-lab/hyperflare-recipes/pull/475) & [`#476`](https://github.com/local-inference-lab/hyperflare-recipes/pull/476) | Persistent arena `weight_gather` + TP3/TP2/TP1 VRAM diet *(partial overlap with `#510`)* |
| **`jcartu`** | [`local-inference-lab/hyperflare-recipes#449`](https://github.com/local-inference-lab/hyperflare-recipes/pull/449) | Unbacked VMM `ScratchPool` tuning-borrow guard |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1121`](https://github.com/NVIDIA/hyperflare-inference/pull/1121) & [`#1120`](https://github.com/NVIDIA/hyperflare-inference/pull/1120) | Offline stateless fat-cubin consolidation + `--no-vision` / `--max-prefill-chunk` graph pruning |
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1039`](https://github.com/NVIDIA/hyperflare-inference/pull/1039) | Sequence of collective runtimes in `capture_forwards` *(supersedes `#1063` alongside `#1156`)* |
| **`fernandaspets`** | [`local-inference-lab/hyperflare-recipes#405`](https://github.com/local-inference-lab/hyperflare-recipes/pull/405) | Vectorized 2D tiled L2-shared Markov step kernel |
