# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-17 (16:02 EST)  
> **Live Upstream PRs:** **`33` open, ALL Ready (non-draft) & `MERGEABLE`** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` Board (`33` open PRs — `0` unqueued):**
> - **`7` `Ready To Merge` (`0` Blockers / `0` Should fix):** `flashinfer#582`, `flashinfer#583`, `hyperflare-recipes#497`, `hyperflare-recipes#499`, `hyperflare-inference#1085` *(re-verified on `79c503bb`)*, `hyperflare-inference#1086`, `hyperflare-inference#1189`
> - **`17` `Changes Requested` (actively fixing & running pre-push review + upcoming RTX PRO 6000 GPU verification sweep):**
>   - **Pre-push review cleared (queued for GPU wave + push):** `hyperflare-recipes#498` (`01cfa4fe`), `#500` (`d3ab998d`)
>   - **CPU fixes committed & in pre-push review:** `flashinfer#579` (`ffc7c87c0`), `#586` (`8e5a1e2a2`), `#584` (`7e928e5f9`), `#585` (`2820a877e`)
>   - **CPU fixes in progress:** `flashinfer#578, #580, #581`; `hyperflare-recipes#501, #502, #509`; `hyperflare-inference#1058` *(GPU receipt only)*, `#1192, #1193, #1194, #1197`
> - **`6` actively in `flare-autobot` review:** `hyperflare-recipes#505, #506, #507, #508, #510, #511`
> - **`3` `Review Stopped` (Policy / Supersession):**
>   - `hyperflare-inference#1195`: Rescoping to pure grammar-delivery descriptor bugfix (keeping `enabled=True` default per `#1066`)
>   - `hyperflare-inference#1063`: Superseded by open `#1039` (multi-collective capture) + `#1156` (pool prime plan)
>   - `hyperflare-inference#1196` (`lazy_graphs`): Halted by bot citing pre-DCP `#927` closure — kept open pending maintainer sign-off & isolated `DCP=3` A/B receipt (`+2.36M` KV)
> - **Remaining `2` Wave 47.4 PRs** (fast byte-level BPE encoder addressing pre-push review with real 128K `tokenizer.json` parity + `push_segment` A/B + 5-crate Layer-1 tests; 2-frame disjoint pipelining finishing 64-seed sim validation — will be appended as soon as opened).  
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
        O1058["#1058 Iterating (GPU receipt)"]
        O1085["#1085 Ready To Merge"]
        O1086["#1086 Ready To Merge"]
        O1063["#1063 Superseded (#1039/#1156)"]
    end

    subgraph FI["FlashInfer DCP (5/5 Ready)"]
        FI578["#578 Iterating: SmP2PAllGather"]
        FI579["#579 Pre-push review: DSA helpers"]
        FI580["#580 Iterating: KVReconstruct"]
        FI581["#581 Iterating: KVGather"]
        FI586["#586 Pre-push review: MXFP4 hooks"]
    end

    subgraph HR["Hyperflare-Recipes DCP (8/8 Ready)"]
        HR497["#497 Ready To Merge"]
        HR498["#498 Cleared for GPU wave: dcp.py"]
        HR501["#501 Iterating: MLA/indexer kwargs"]
        HR502["#502 Iterating: owner_topk + AG"]
        HR505["#505 Bot In Progress: dcp ops"]
        HR506["#506 Bot In Progress: CLI/pool"]
        HR507["#507 Bot In Progress: attention"]
        HR508["#508 Bot In Progress: decoder/staged"]
    end

    O1058 --> O1063
    FI579 --> FI586
    FI586 --> HR501
    FI578 --> HR502
    HR501 --> HR502
    FI580 --> HR505
    FI581 --> HR505
    HR498 --> HR505
    HR502 --> HR505
    HR505 --> HR506
    HR497 --> HR507
    HR501 --> HR507
    HR506 --> HR507
    HR507 --> HR508
```

---

## 1. Earlier Open PRs (`NVIDIA/hyperflare-inference` — `4` PRs, All Ready & `MERGEABLE`)

| PR | Autobot Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | Iterating (`0B/1S`) | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **Only `flare-core` code change needed for DCP export** — zero code bugs; queued for real-GPU smoke receipt on `74efdc46`. |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`Ready To Merge`** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Re-verified **`0B/0S`** on fresh rebase `79c503bb` onto `d5ef0773`; awaiting dismissal of pre-trim human review. |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | `Review Stopped` (Superseded) | `feat(ignition): support multi-collective capture and compact pool prime plan` | Superseded by open `#1039` (multi-collective capture) + `#1156` (pool prime rewrite with `-32` to `-84 MiB` A/B & 8 CUDA tests). |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | Iterating (`1B/4S`) | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | Fixing 4 wrapper guards; queued for GPU test receipt |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | Iterating (`0B/2S`) | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | Extracted to pure-PyTorch `_dcp.py` (`0` diff on `hierarchical_fused.py`) + `ruff@0.12.8` PASS (`ffc7c87c0`); in pre-push review |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | Iterating (`2B/3S`) | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | Enforcing `capture()` / no lazy compile + contract & `device_index` key fixes; queued for GPU test |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | Iterating (`2B/4S`) | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | Fixing ping-pong WAR race + `slot=None` + `_device_guard` + sync tests; queued for GPU test |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | Iterating (`1B/3S`) | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | All 4 kernel audit checks verified clean; rebased onto `#579` + `ruff@0.12.8` PASS (`8e5a1e2a2`); in pre-push review + queued for SM120 GPU parity tests |

### `local-inference-lab/hyperflare-recipes` (`7/7` DCP PRs + `1` DCP-Related Fix)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`Ready To Merge`** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | `0` Blockers / `0` Should fix |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | Iterating (`2B/3S`) | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | All CPU fixes cleared pre-push review (`01cfa4fe`); queued for `FLARE_RUN_CUDA_TESTS=1` GPU run |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | Iterating (`1B/2S`) | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | Adding `Depends-On: flashinfer#586`, bidirectional DCP validation, real `FakeTensorMode` trace; queued for GPU test |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | Iterating (`4B/5S`) | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | Making `fused=False` opt-in by default (fixes Kimi-3.1 caller regression) + decoupling from `#501`; queued for CUDA Triton tests |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Bot In Progress | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | Active in `flare-autobot` intake |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Bot In Progress | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, pool, and bootstrap DCPContext lifecycle` | Active in `flare-autobot` intake |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Bot In Progress | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | Active in `flare-autobot` intake |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Bot In Progress | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | Active in `flare-autobot` intake (complete E2E DCP tip) |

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
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | Iterating (`1B/1S`) | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | Strict `bool` validation committed (`7e928e5f9`, `94` passed); in pre-push review + queued for SM120 microbenchmark |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | Iterating (`2B/1S`) | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | Tighter BF16 seam + split scale/payload check committed (`2820a877e`, `38` passed); in pre-push review + queued for SM120 GPU tests & microbenchmark |

### `local-inference-lab/hyperflare-recipes` (`5` Ready)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`Ready To Merge`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | `0` Blockers / `0` Should fix |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | Iterating (`0B/3S`) | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | CI registration + `11` tests + `b12x` citations cleared pre-push review (`d3ab998d`); queued for GPU verification |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Iterating (`4B/5S`) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | Fixing broken `test_host_embedding.py:385`, SwiGLU up+quant/DP bugs, dead `PreparedIndexExchange`, and CI registration |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Bot In Progress | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | Active in `flare-autobot` intake |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Bot In Progress | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | Active in `flare-autobot` intake |

### `NVIDIA/hyperflare-inference` (`6` Ready)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | Iterating (`2B/2S`) | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | Fixing non-WFxT cooperative yield + immediate first untracked DMA probe + happens-before analysis; queued for Layer-4 GPU A/B |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | Iterating (`3B/2S`) | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | Fixing `available()` Pause guard + Linux-only `X86Wait` + Engram park test; queued for isolated Layer-4 GPU A/B |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | Iterating (`3B/2S`) | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | Fixing 3 cohort edge cases + `component_id` keying + expanded Gloo tests |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | Rescoping (Bugfix) | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | Narrowing to pure grammar-delivery descriptor bugfix (keeping `enabled=True` default per `#1066`) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` (Maintainer Sign-Off) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Halted by bot citing pre-DCP `#927` closure; keeping open for maintainer sign-off + isolated `DCP=3` RTX PRO 6000 A/B (`+2.36M` KV) |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Iterating (`2B/3S`) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | Adding `GraphContract.state` validation + unblended `PrefillCostModel` + full CPU suite; queued for GPU A/B |

---

## 4. Final `2` Wave 47.4 PRs Currently Finishing Pre-Push Review

| Item | Target Repo | Status | Notes |
|---|---|---|---|
| **Fast byte-level BPE tokenizer encoder + `ignore_merges`** | `NVIDIA/hyperflare-inference` | Addressing pre-push review | Adding live `Split` field checks, real 128K `tokenizer.json` parity + `push_segment` A/B benchmark, and full 5-crate Layer-1 release suite before opening. |
| **Guarded slot-disjoint 2-frame pipelining + orphan-free packed prefill** | `NVIDIA/hyperflare-inference` | 64-seed sim validation | Finishing 64-seed `learning.py --preset validate` + TLA+ & mutation checks before pre-push review and opening. |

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
