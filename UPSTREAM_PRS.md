# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-17  
> **Live Upstream PRs:** **`33` open & `MERGEABLE`** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference` (`4` earlier open + `19` new **Ready** + `10` new **Draft**).  
> **Remaining Wave 47.4 PRs in final review/verification:** **`2`** (2-frame disjoint pipelining & fast byte-level BPE encoder — will be appended here as soon as opened).  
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

## Dependency & `Draft → Ready` Merge Order

```mermaid
flowchart LR
    subgraph FC0["Already Open (flare-core)"]
        O1058["#1058 Ready (DCP memset fix)"]
        O1085["#1085 Ready (lifecycle fix)"]
        O1086["#1086 Ready (PrefixHistory)"]
        O1063["#1063 Draft -> Ready after #1058"]
    end

    subgraph FI["FlashInfer DCP (5/5 Live)"]
        FI578["#578 Ready: SmP2PAllGather"]
        FI579["#579 Ready: DSA helpers"]
        FI580["#580 Ready: KVReconstruct"]
        FI581["#581 Ready: KVGather"]
        FI586["#586 Draft: MXFP4 hooks"]
    end

    subgraph HR["Hyperflare-Recipes DCP (8/8 Live)"]
        HR497["#497 Ready: already_mapped"]
        HR498["#498 Ready: dcp.py geometry"]
        HR501["#501 Draft: MLA/indexer kwargs"]
        HR502["#502 Draft: owner_topk + AG"]
        HR505["#505 Draft: dcp ops + context"]
        HR506["#506 Draft: CLI/pool/bootstrap"]
        HR507["#507 Draft: attention DCP"]
        HR508["#508 Draft: decoder/staged DCP"]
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

## 1. Earlier Open PRs (`NVIDIA/hyperflare-inference` — `4` PRs, All `MERGEABLE`)

| PR | Status | Title | Role & Merge Notes |
|---|---|---|---|
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | **Ready** | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **Only `flare-core` code change needed for DCP export** (`5/5` RTX PRO 6000 GPU receipt posted; awaiting dismissal of pre-fix review & merge). |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **Ready** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Rebased cleanly onto `d5ef0773` (`611/611` `scheduler::` tests PASS); awaiting dismissal of pre-trim review & merge. |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **Ready** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | Ready to merge. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | **Draft** | `feat(ignition): support multi-collective capture and compact pool prime plan` | Stacked on `#1058`; rebase onto `main` once `#1058` lands (trim multi-collective hunk if `#1039` merges first) → flip **Draft → Ready**. |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Live PRs — `100% MERGEABLE`)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs)
| PR | Status | Category | Title | `Draft → Ready` Trigger |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **Ready** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | Zero dependencies |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **Ready** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | Zero dependencies |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | **Ready** | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | Zero dependencies |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **Ready** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | Zero dependencies |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **Draft** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | Rebase cleanly onto `main` & flip **Ready** once `#579` merges |

### `local-inference-lab/hyperflare-recipes` (`7/7` DCP PRs + `1` DCP-Related Fix)
| PR | Status | Category | Title | `Draft → Ready` Trigger |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **Ready** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | Zero dependencies |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | **Ready** | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton ballot-compact block expansion` | Zero dependencies (standalone off `main`) |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | **Draft** | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | Rebase & flip **Ready** once `flashinfer#586` merges |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | **Draft** | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | Rebase & flip **Ready** once `flashinfer#578` & `#501` merge |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | **Draft** | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | Rebase & flip **Ready** once `flashinfer#580`, `#581`, `#498`, `#502` merge |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | **Draft** | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, pool, and bootstrap DCPContext lifecycle` | Rebase & flip **Ready** once `#505` & `#478` merge |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | **Draft** | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | Rebase & flip **Ready** once `#497`, `#501`, `#506` merge |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | **Draft** | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` *(complete E2E DCP tip + A/B table)* | Rebase & flip **Ready** once `#507` & `#478` merge |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR)
| PR | Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **Ready** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | Pure `#[cfg(test)]`, `0` production diff (`253 passed, 0 failed`) |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`15` Live PRs — `100% MERGEABLE`)

### `local-inference-lab/flashinfer` (`4` Ready)
| PR | Status | Category | Title |
|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **Ready** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **Ready** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | **Ready** | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and restore DMA_COPY_MAX_GRID=128` |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | **Ready** | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` |

### `local-inference-lab/hyperflare-recipes` (`3` Ready + `2` Draft)
| PR | Status | Category | Title | Notes / `Draft → Ready` Trigger |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **Ready** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | Standalone (`20 passed`) |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | **Ready** | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | Standalone (`43 passed`) |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | **Ready** | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | Standalone (`460 passed`; pairs with `hyperflare-inference#1197`) |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | **Draft** | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | Stacked on `#509` (rebased cleanly onto `#480`); will trim `#475`/`#476` overlap when rebasing before flipping **Ready** |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | **Draft** | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | Stacked on `#510`; flip **Ready** once `#510`, `hyperflare-inference#1194`, and `flashinfer#583` merge |

### `NVIDIA/hyperflare-inference` (`5` Ready + `1` Draft)
| PR | Status | Category | Title | Proof / Gate |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | **Ready** | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | `79–135×` fewer `cuEventQuery` calls, `67×` lower `C=16` max stall; `15/15` TLA+ PASS |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | **Ready** | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | `-17.1°C` CPU package A/B with `#1192`; hypervisor guard; `15/15` TLA+ PASS |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **Ready** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | `58` CPU Gloo tests PASS; unblocks `recipes#511` |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **Ready** | Prep Perf | `perf(ignition): default ReadinessTimings enabled=False to omit unused instrumentation buffers` | `65` CPU + `317` `heliopause` PASS |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | **Ready** | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | `6/6` `context_variant` + `195` + `254` `server::runtime::` tests PASS; pairs with `recipes#509` |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | **Draft** | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | `+2.36M` (`+47.8%`) static KV on identical core; `66,098` TLA+ edges + `100` `scheduling_sim` PASS; flip **Ready** after isolated-branch GPU smoke test |

---

## 4. Final `2` Wave 47.4 PRs Currently Finishing Verification

| Item | Target Repo | Status | Notes |
|---|---|---|---|
| **Guarded slot-disjoint 2-frame pipelining + orphan-free packed prefill** | `NVIDIA/hyperflare-inference` | In rework & 64-seed sim validation | Cleaning up scheduler unified `ValueRate` scoring & running 64-seed `learning.py --preset validate` + TLA+ mutations before opening as Draft (live multi-GPU collective verification required before flipping Ready). |
| **Fast byte-level BPE tokenizer encoder + `ignore_merges`** | `NVIDIA/hyperflare-inference` | Staging & parity testing | Generic structure-driven byte-level BPE encoder (`0` overlap with `#1103`) with differential token-for-token parity tests and CPU throughput benchmark. |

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
| **`jcartu`** | [`NVIDIA/hyperflare-inference#1039`](https://github.com/NVIDIA/hyperflare-inference/pull/1039) | Sequence of collective runtimes in `capture_forwards` *(partial overlap with `#1063`)* |
| **`fernandaspets`** | [`local-inference-lab/hyperflare-recipes#405`](https://github.com/local-inference-lab/hyperflare-recipes/pull/405) | Vectorized 2D tiled L2-shared Markov step kernel |
