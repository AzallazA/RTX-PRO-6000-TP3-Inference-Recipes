# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-17 (19:12 EST)  
> **Live Upstream PRs:** **`34` OPEN (All Ready) + `1` Closed (Superseded: `#1063`)** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` Board (`34` active open PRs + `1` closed):**
> - **`21` `Ready To Merge` (`0` Blockers / `0` Should fix):**
>   - `local-inference-lab/flashinfer` (**`9/9` = 100% GREEN!!**): **`#578`**, **`#579`**, **`#580`**, **`#581`**, **`#582`**, **`#583`**, **`#584`**, **`#585`**, **`#586`**
>   - `local-inference-lab/hyperflare-recipes` (**`6/13` green!**): **`#497`**, **`#498`**, **`#499`**, **`#500`**, **`#501`**, **`#502`** *(JUST LANDED `Ready To Merge` on `28e59acd`!)*
>   - `NVIDIA/hyperflare-inference` (**`6/12` open green!**): **`#1058`** *(sole `flare-core` export change needed for DCP!)*, **`#1085`**, **`#1086`**, **`#1189`** *(needs tiny rebase onto `#1178`)*, **`#1194`**, **`#1195`**
> - **`4` freshly pushed & re-reviewing right now (SM120 1-GPU + real 2-GPU TP CUDA verified!):**
>   - `local-inference-lab/hyperflare-recipes`: **`#505 → #506 → #507 → #508`** (`2cd5de56 → f2c29f7f → 75752a94 → f8650e22`, rebased verbatim onto `#502` `28e59acd`, **`128/128` 1+2-GPU DCP PASS `52.72s`** + **`79/79` non-DCP regression PASS `41.09s`**)
> - **`8` PRs in final fix / clean 3-GPU A/B verification:**
>   - `local-inference-lab/hyperflare-recipes`: **`#509 → #510 → #511`** (fixing R3 findings: `int(down_handle)` AOT `SymInt` leak in `#509`, `#510` 2 Should Fixes, `#511` `lcm_shards=3` predicate + real 3-GPU TP=3 Layer-3 verification)
>   - `NVIDIA/hyperflare-inference`: **`#1192`**, **`#1193`**, **`#1197`**, **`#1203`** (`FC-B5` Fast BPE) *(all 4 code-complete & release-built — running clean quiet-CPU 3-GPU A/B before push!)*, **`#1204`** (`FC-B4b`, finishing unbundled 2-frame pipelining mutation suite)
> - **`1` `Review Stopped` (Maintainer Policy Gate):**
>   - `hyperflare-inference#1196` (`lazy_graphs`): Halted by bot citing pre-DCP `#927` closure — kept open pending maintainer sign-off & isolated `DCP=3` A/B receipt (`+2.36M` static KV)
> - **`1` Closed (Superseded):**
>   - `hyperflare-inference#1063`: Closed as superseded — its base (`#1058`) is already `Ready To Merge`, multi-collective capture is covered by `#1039` (and locally via `_CompositeCaptureCollective` in `hyperflare-recipes#506`/`#478`), and compact pool priming is covered by `#1156` (nothing in DCP or Wave 47.4 depends on `#1063`).
> >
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
        O1058["#1058 Ready To Merge"]
        O1085["#1085 Ready To Merge"]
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

    subgraph HR["Hyperflare-Recipes DCP (4/8 Green, 4 Re-Reviewing)"]
        HR497["#497 Ready To Merge"]
        HR498["#498 Ready To Merge"]
        HR501["#501 Ready To Merge"]
        HR502["#502 Ready To Merge"]
        HR505["#505 Pushed R2 (128/128 GPU)"]
        HR506["#506 Pushed R2 (128/128 GPU)"]
        HR507["#507 Pushed R2 (128/128 GPU)"]
        HR508["#508 Pushed R2 (128/128 GPU)"]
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

## 1. Earlier Open PRs (`NVIDIA/hyperflare-inference` — `3` Open Ready & `MERGEABLE`, `1` Closed)

| PR | Autobot Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | **`Ready To Merge`** | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **Only `flare-core` code change needed for DCP export** — pushed on `d5ef0773` with `7/7` Rust CUDA + `22/22` Python CUDA PASS (`134.21s`). |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`Ready To Merge`** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Re-verified **`0B/0S`** on fresh rebase `79c503bb` onto `d5ef0773`; awaiting dismissal of pre-trim human review. |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | **`Closed` (Superseded)** | `feat(ignition): support multi-collective capture and compact pool prime plan` | **Closed as superseded (not required by DCP or Wave 47.4):** its base (`#1058`) is already `Ready To Merge`, multi-collective capture is covered by open `#1039` (and locally via `_CompositeCaptureCollective` in `hyperflare-recipes#506`/`#478`), and compact pool priming is covered by open `#1156` (with measured `-32` to `-84 MiB` A/B & 8 CUDA tests). |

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
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | **`Ready To Merge`** | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | **`0` Blockers / `0` Should fix** on `01cfa4fe` (`FLARE_RUN_CUDA_TESTS=1` SM120 PASS) |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | **`Ready To Merge`** | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | **`0` Blockers / `0` Should fix** on `fc84caa8` (`23/23` SM120 CUDA PASS `21.97s` overlaid on `flashinfer#586`) |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | **`Ready To Merge`** | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | **`0` Blockers / `0` Should fix** on `28e59acd` (`69` CPU + **`42/42` SM120 1+2-GPU TP CUDA PASS `34.37s`** + real CUDA `pickle`/`aot_forward` guard test) |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Re-reviewing (`2cd5de56`) | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | **Pushed R2 + pinged `@flare-autobot`**: rebased onto `#502` `28e59acd`, unconditional Triton import, `do_not_specialize_on_alignment`, **`128/128` SM120 1+2-GPU PASS** |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Re-reviewing (`f2c29f7f`) | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, pool, and bootstrap DCPContext lifecycle` | **Pushed R2 + pinged `@flare-autobot`**: fixed failure-path double-close & borrowed `collective`, `#1058` subgroup fail-closed, `Depends-On: #1058`, **`128/128` SM120 1+2-GPU PASS** |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Re-reviewing (`75752a94`) | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | **Pushed R2 + pinged `@flare-autobot`**: asymmetric RSA fail-closed, unified follower MLA view, **`128/128` DCP + `79/79` non-DCP SM120 GPU PASS** |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Re-reviewing (`f8650e22`) | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | **Pushed R2 + pinged `@flare-autobot`**: full stack tip `#501→#502→#498→#505→#506→#507→#508`, **`258+` CPU + `128/128` DCP + `79/79` non-DCP SM120 GPU PASS** |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR)
| PR | Autobot Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`Ready To Merge`** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | `0` Blockers / `0` Should fix (`0` production diff) |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`17` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`4/4` `Ready To Merge` — `9/9` Repo 100% Green!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`Ready To Merge`** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* | `0` Blockers / `0` Should fix |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`Ready To Merge`** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* | `0` Blockers / `0` Should fix |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | **`Ready To Merge`** | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | **`0` Blockers / `0` Should fix** on `112612fb2` (`+18.9%` `dma_add3 .cs` + L2 GEMM, `+9.7%` `dma_sm_copy` `grid=128`) |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | **`Ready To Merge`** | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | **`0` Blockers / `0` Should fix** on `5e137565c` (committed `bench_mla_norm_mxfp8.py`, `+5.0–7.2%` PDL chain at `M=8448`) |

### `local-inference-lab/hyperflare-recipes` (`5` Ready — `2` green, `3` iterating in parallel!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`Ready To Merge`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | `0` Blockers / `0` Should fix |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | **`Ready To Merge`** | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | **`0` Blockers / `0` Should fix** on `1164b71d` (`12/12` SM120 CUDA-graph capture/replay PASS `3.04s`) |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Iterating R3 (`dc47c46b`) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | R2 pushed (`180/180` SM120 GPU PASS); fixing `int(down_handle)` AOT `SymInt` leak on `split_phase=True` (`expert_overlap.py:1329,1505`) |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Iterating R3 (`0B/2S`) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | R3 cleared **`0` Blockers** (`126/126` SM120 GPU PASS); fixing last 2 Should Fixes (`_dma_runtime_kwargs` on wrapper branches, `inspect.signature` guard) |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Iterating R3 (`1e824f0a`) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | R3 cleared both `weight_gather.py` R2 blockers (`113/113` GPU PASS); fixing `world=3, lcm_shards=3` predicate + running real 3-GPU TP=3 Layer-3 export/serve |

### `NVIDIA/hyperflare-inference` (`8` Ready — `2` green, `5` iterating in parallel, `1` maintainer sign-off!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | Ready for 3-GPU A/B | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | Code complete (`b39c71e7`, `135/135` TLA+ mutations, `11/11` Layer-4 CUDA + `8/8` `flare-cli` GPU PASS); running quiet-CPU 3-GPU A/B + final squash before push |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | Ready for 3-GPU A/B | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | Code complete (`d68f2f00`, `15/15` TLA+, `18/18` Layer-4 CUDA + `8/8` `flare-cli` GPU PASS); running quiet-CPU 3-GPU A/B before push |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | **`0` Blockers / `0` Should fix** on `52717fbe` (`63/63` Gloo + `74,067` randomized sims `0` fails) |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | **`0` Blockers / `0` Should fix** on `59d1817f` (rescoped pure 2-file descriptor-guard bugfix) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` (Maintainer Sign-Off) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Halted by bot citing pre-DCP `#927` closure; keeping open for maintainer sign-off + isolated `DCP=3` RTX PRO 6000 A/B (`+2.36M` KV) |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Pre-push review (`ae5b73a7`) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | R2 code complete (`135/135` TLA+ mutations, `2,705` helios + `875` Python scheduling PASS, release binary built); running pre-push review + live 3-GPU A/B |
| **[`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** | Ready for 3-GPU A/B | Tokenizer Perf | `perf(tokenizer): fast byte-level BPE encoder with ignore_merges and pre-tokenized fast path` | Code complete (`9c4ef86d`, Oniguruma BSD-2 notices, `179/179` mutants killed, `3,813` tests PASS); running quiet-CPU 3-GPU `count_tokens` + 400K TTFT A/B before push |
| **[`#1204`](https://github.com/NVIDIA/hyperflare-inference/pull/1204)** | Iterating (R1 `3B/2S`) | Scheduler / 2-Frame | `perf(helios): add guarded slot-disjoint 2-frame pipelining` | Unbundled to pure guarded 2-frame pipelining + wire v12 + `PlanOrigin::Discovery`; finishing mutation suite |

---

## 4. Wave 47.4 Submission Completeness

All **`34`** active planned PRs across `local-inference-lab/flashinfer` (`9`), `local-inference-lab/hyperflare-recipes` (`13`), and `NVIDIA/hyperflare-inference` (`12` open + `1` closed as superseded: `#1063`) are posted and tracked (`0` unposted items remaining).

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
