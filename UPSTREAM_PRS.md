# Upstream PR Tracker — Architecture B DCP (`DCP=2/3/4`) + Wave 47.4 Stack

> **Last updated:** 2026-12-17 (17:20 EST)  
> **Live Upstream PRs:** **`34` open, ALL Ready (non-draft) & `MERGEABLE`** across `local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes`, and `NVIDIA/hyperflare-inference`.  
> **Live `flare-autobot` Board (`34` open PRs):**
> - **`14` `Ready To Merge` (`0` Blockers / `0` Should fix):**
>   - `local-inference-lab/flashinfer` (**`6/9` green!**): **`#578`**, **`#579`**, **`#581`**, **`#582`**, **`#583`**, **`#586`**
>   - `local-inference-lab/hyperflare-recipes` (**`3/13` green!**): **`#497`**, **`#498`**, **`#499`**
>   - `NVIDIA/hyperflare-inference` (**`5/12` green!**): **`#1085`** *(re-verified on `79c503bb`)*, **`#1086`**, **`#1189`**, **`#1194`** *(flipped green on `52717fbe`!)*, **`#1195`**
> - **`13` freshly pushed / newly opened & awaiting `flare-autobot` review (ALL SM120 GPU-verified!):**
>   - `local-inference-lab/flashinfer` (**`3/3` remaining pushed!**): **`#580`** (`d443f3197`, 3-GPU PASS), **`#584`** (`112612fb2`, overlapped SM120 `+18.9%` / `+9.7%` proof + maintainer sign-off request), **`#585`** (`5e137565c`, committed SM120 isolated & 3-kernel PDL-chain benchmark + `@voipmonitor` sign-off request)
>   - `local-inference-lab/hyperflare-recipes` (**`5` pushed!**): **`#501`** (`fc84caa8`, `23/23` SM120 PASS overlaid on `flashinfer#586`), **`#502`** (`548c6ea6`, standalone on `main`, `38/38` SM120 PASS overlaid on `flashinfer#578`), **`#509`** (`02db6b4e`, fixed frozen `ScratchArena` DP bug + `231/231` SM120 PASS), **`#510`** (`e3dbf416`, `570` CPU + `107/107` SM120 PASS), **`#511`** (`04fded1a`, `363` CPU + `78/78` SM120 PASS + `Depends-On: #1194, flashinfer#583`)
>   - `NVIDIA/hyperflare-inference` (**`5` pushed / opened!**): **`#1058`** (`de2aad96`, `7/7` Rust CUDA + `22/22` Python CUDA PASS), **`#1192`** (`9505db8f`, `12/12` Layer-4 CUDA + 3-GPU `flare run` A/B `+4.6%` C=1, `-23.6%` CPU), **`#1193`** (`9ca7041a`, `17/17` Layer-4 CUDA + isolated 3-GPU A/B `-8.28°C`, `-83.9%` sys CPU, `+6.0%` C=16), **`#1197`** (`648a9d3e`, `857` sched tests + live 3-GPU `prefill18432-split-ctx276480` `60,956 tok/s` & Prometheus `chunks=6 / tokens=110592`), **NEW [`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** (`2e71e0ed`, Fast Byte-Level BPE: `3,798` Layer-1 tests, `5/5` mutants killed, `522,330/522,330` bit-exact 3-GPU parity + faster TTFT across 24K/97K/400K!)
> - **`5` `hyperflare-recipes` PRs wrapping up final review & GPU pass right now:**
>   - **`#500`** (`1164b71d`): real single-GPU `FLARE_RUN_CUDA_TESTS=1` CUDA-graph capture/replay test **`12/12` PASS (`3.04s`)** on SM120 — pushing momentarily after final 4-line check!
>   - **`#505 → #506 → #507 → #508`** (DCP activation stack): cleanly rebased onto `#501/#502/#498` (`197/197` CPU PASS); running final pre-push review + combined FlashInfer DCP overlay SM120 GPU suite now!
> - **`2` `Review Stopped` (Policy / Supersession):**
>   - `hyperflare-inference#1063`: Superseded by open `#1039` + `#1156`
>   - `hyperflare-inference#1196` (`lazy_graphs`): Halted by bot citing pre-DCP `#927` closure — kept open pending maintainer sign-off & isolated `DCP=3` A/B receipt (`+2.36M` KV)
> - **Final `1` Wave 47.4 PR left to open:** Guarded slot-disjoint 2-frame pipelining (`FC-B4b`, finishing Round-2 Layer-1 & mutation checks before live 3-GPU `flare run` verification and PR open).  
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
        O1058["#1058 Pushed (29/29 CUDA PASS)"]
        O1085["#1085 Ready To Merge"]
        O1086["#1086 Ready To Merge"]
        O1063["#1063 Superseded (#1039/#1156)"]
    end

    subgraph FI["FlashInfer DCP (4/5 Ready To Merge, #580 R2 Pushed)"]
        FI578["#578 Ready To Merge"]
        FI579["#579 Ready To Merge"]
        FI580["#580 Pushed (3-GPU PASS)"]
        FI581["#581 Ready To Merge"]
        FI586["#586 Ready To Merge"]
    end

    subgraph HR["Hyperflare-Recipes DCP (8/8 Ready)"]
        HR497["#497 Ready To Merge"]
        HR498["#498 Ready To Merge"]
        HR501["#501 Pushed (23/23 SM120 PASS)"]
        HR502["#502 Pushed (38/38 SM120 PASS)"]
        HR505["#505 Review + SM120 GPU pass"]
        HR506["#506 Review + SM120 GPU pass"]
        HR507["#507 Review + SM120 GPU pass"]
        HR508["#508 Review + SM120 GPU pass"]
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
| **[`#1058`](https://github.com/NVIDIA/hyperflare-inference/pull/1058)** | Re-reviewing (`de2aad96`) | `feat(ignition,heliopause): add trial graph pools, aux cuBLAS seed opt-out, warmup-pool zeroing, and allocation-boundary disposable memset` | **Only `flare-core` code change needed for DCP export** — pushed on `d5ef0773` with `7/7` Rust CUDA + `22/22` Python CUDA PASS (`134.21s`). |
| **[`#1085`](https://github.com/NVIDIA/hyperflare-inference/pull/1085)** | **`Ready To Merge`** | `fix(helios): prevent pipelined errored-request resurrection and forecast pollution` | Re-verified **`0B/0S`** on fresh rebase `79c503bb` onto `d5ef0773`; awaiting dismissal of pre-trim human review. |
| **[`#1086`](https://github.com/NVIDIA/hyperflare-inference/pull/1086)** | **`Ready To Merge`** | `refactor(helios,selene): avoid PrefixHistory clones on publish, speed up eager block hashing, and fast-path empty index lookups` | `0` Blockers / `0` Should fix. |
| **[`#1063`](https://github.com/NVIDIA/hyperflare-inference/pull/1063)** | `Review Stopped` (Superseded) | `feat(ignition): support multi-collective capture and compact pool prime plan` | Superseded by open `#1039` (multi-collective capture) + `#1156` (pool prime rewrite with `-32` to `-84 MiB` A/B & 8 CUDA tests). |

---

## 2. Complete Architecture B `DCP=2/3/4` Stack (`14` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`5/5` DCP PRs — `4/5` `Ready To Merge`, `#580` R2 pushed!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#578`](https://github.com/local-inference-lab/flashinfer/pull/578)** | **`Ready To Merge`** | DCP Transport | `feat(b12x/comm/pcie): add zero-DMA SM-P2P all-gather (PCIeSmP2PAllGather)` | **`0` Blockers / `0` Should fix** on `323b70de3` (`3 × RTX PRO 6000` eager + `CUDAGraph` PASS) |
| **[`#579`](https://github.com/local-inference-lab/flashinfer/pull/579)** | **`Ready To Merge`** | DCP Helpers | `feat(b12x/dsa_indexer): add pure DCP block filter/expand and index mapping helpers` | **`0` Blockers / `0` Should fix** on `a3bf9e519` (pure-PyTorch `_dcp.py`, `0` diff on `hierarchical_fused.py`) |
| **[`#580`](https://github.com/local-inference-lab/flashinfer/pull/580)** | Re-reviewing (`d443f3197`) | DCP Prefill Recon | `feat(b12x/comm/pcie): add dynamic (start_sp, end_sp) SM-P2P DCP KV/index reconstructor` *(incl. planar SoA MXFP4 index, credit Martin Vit)* | **Pushed R2 + pinged `@flare-autobot`**: split multi-GPU test to opt-in `test_pcie_dcp_kv_reconstruct_gpu.py` (`3-GPU PASS 5.95s`, both `bounds_i64=False & True`) |
| **[`#581`](https://github.com/local-inference-lab/flashinfer/pull/581)** | **`Ready To Merge`** | DCP Decode Gather | `feat(b12x/comm/pcie): add Architecture B DCP sender-push sparse KV gather (PCIeDCPKVGather)` | **`0` Blockers / `0` Should fix** on `e55bc7910` (`3 × RTX PRO 6000` parity + delayed-consumer WAR stress PASS) |
| **[`#586`](https://github.com/local-inference-lab/flashinfer/pull/586)** | **`Ready To Merge`** | DCP Indexer Hooks | `feat(b12x/dsa_indexer): add opt-in DCP block export and force_newest hooks on MXFP4 indexer` | **`0` Blockers / `0` Should fix** on `8e5a1e2a2` (`40/40` SM120 GPU + CPU tests PASS) |

### `local-inference-lab/hyperflare-recipes` (`7/7` DCP PRs + `1` DCP-Related Fix)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#497`](https://github.com/local-inference-lab/hyperflare-recipes/pull/497)** | **`Ready To Merge`** | DCP / Auto-WO Fix | `fix(deepseek41/attention): respect already_mapped guard in fused_mxfp8_wo branches` *(credit Martin Vit)* | `0` Blockers / `0` Should fix |
| **[`#498`](https://github.com/local-inference-lab/hyperflare-recipes/pull/498)** | **`Ready To Merge`** | DCP Geometry | `feat(deepseek41/dcp): add grouped-superpage DCP geometry, sharding helpers, and Triton prefix-sum compact block expansion` | **`0` Blockers / `0` Should fix** on `01cfa4fe` (`FLARE_RUN_CUDA_TESTS=1` SM120 PASS) |
| **[`#501`](https://github.com/local-inference-lab/hyperflare-recipes/pull/501)** | Re-reviewing (`fc84caa8`) | DCP Bridge | `feat(components): add optional DCP pass-through kwargs to PreparedCompressedMLA and PreparedMXFP4Indexer` | **Pushed R2 + pinged `@flare-autobot`**: clean DCO squash, fail-closed `invocation_from_tensors`, bounded signature cache, **`23/23` SM120 CUDA PASS (`21.97s`)** overlaid on `flashinfer#586` |
| **[`#502`](https://github.com/local-inference-lab/hyperflare-recipes/pull/502)** | Re-reviewing (`548c6ea6`) | DCP Bridge | `feat(components): add fused owner top-k Triton kernel and PreparedOwnedRowAllGather` | **Pushed + pinged `@flare-autobot`**: decoupled standalone on `main`, opt-in `fused=False`, **`38/38` SM120 CUDA PASS (`23.32s`)** overlaid on `flashinfer#578` *(needs maintainer op sign-off)* |
| **[`#505`](https://github.com/local-inference-lab/hyperflare-recipes/pull/505)** | Final Review + GPU | DCP Activation (1/4) | `feat(deepseek41/dcp): add DCP KV gather/reconstruct ops, PreparedDCPTopK, planar SoA index recon, and DCPContext` | Code review passed (`112/112` CPU PASS); running SM120 overlay GPU suite + clean DCO commit pass |
| **[`#506`](https://github.com/local-inference-lab/hyperflare-recipes/pull/506)** | Final Review + GPU | DCP Activation (2/4) | `feat(deepseek41): add --dcp/--dcp-degree CLI, policy, contract, pool, and bootstrap DCPContext lifecycle` | Fixing `--dcp`/`--no-dcp` `explicit_flags` CLI check + SM120 overlay GPU suite + clean DCO commit pass |
| **[`#507`](https://github.com/local-inference-lab/hyperflare-recipes/pull/507)** | Final Review + GPU | DCP Activation (3/4) | `feat(deepseek41/attention): wire grouped-superpage DCP decode, active-KV prefill recon, tiled >262K fallback, and follower reuse` | Rebased onto `#506` (`147/147` CPU PASS); in final review + SM120 overlay GPU suite |
| **[`#508`](https://github.com/local-inference-lab/hyperflare-recipes/pull/508)** | Final Review + GPU | DCP Activation (4/4) | `feat(deepseek41/decoder,staged): wire end-to-end grouped-superpage DCP through PreparedDecoder and staged compilation` | Rebased onto `#507` (`197/197` CPU PASS); in final review + SM120 overlay GPU suite |

### `NVIDIA/hyperflare-inference` (`1` Test-Only DCP PR)
| PR | Autobot Status | Category | Title | Notes |
|---|---|---|---|---|
| **[`#1189`](https://github.com/NVIDIA/hyperflare-inference/pull/1189)** | **`Ready To Merge`** | DCP Test-Only | `test(helios): add DCP=3 superpage=384 geometry, alignment, resume, and offload unit tests` | `0` Blockers / `0` Should fix (`0` production diff) |

---

## 3. Wave 47.4 Bugfixes, Perf, KV & Runtime Stack (`16` Live PRs — All Ready & `MERGEABLE`)

### `local-inference-lab/flashinfer` (`4` Ready — `2` green, `2` pushed & awaiting re-review!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#582`](https://github.com/local-inference-lab/flashinfer/pull/582)** | **`Ready To Merge`** | PDL Fix | `fix(b12x/pdl): guard ClusterMhcPostYNorm launch_dependents on use_pdl and scope split-K PDL release to last CTA` *(follow-up to `#548`)* | `0` Blockers / `0` Should fix |
| **[`#583`](https://github.com/local-inference-lab/flashinfer/pull/583)** | **`Ready To Merge`** | MoE Layout Fix | `fix(b12x/moe): align inter=768 oa=2048 persistent-layer workspace offsets with oa=3072 for shared forward workspace` *(W4A8 + TrellisMX)* | `0` Blockers / `0` Should fix |
| **[`#584`](https://github.com/local-inference-lab/flashinfer/pull/584)** | Re-reviewing (`112612fb2`) | PCIe DMA Perf | `perf(b12x/pcie): enable streaming .cs defaults for DMA add3 and set DMA_COPY_MAX_GRID=128` | **Pushed R2 + pinged `@flare-autobot`**: `_sync_launchers()` + strict bools + overlapped SM120 proof (**`+18.9%`** `dma_add3 .cs` + L2 GEMM, **`+9.7%`** `dma_sm_copy` `grid=128`) + maintainer sign-off request |
| **[`#585`](https://github.com/local-inference-lab/flashinfer/pull/585)** | Re-reviewing (`5e137565c`) | Quant Perf | `perf(b12x/quantization): enable fused_grid CuTe FusedMlaNormMxfp8 default in mla_norm_mxfp8 preparation` | **Pushed R2 + pinged `@flare-autobot`**: committed `bench_mla_norm_mxfp8.py` + SM120 isolated (`1.029x` geomean, `+15–40%` at `M=8448`) & 3-kernel PDL chain (`M<=512` parity, **`+5.0–7.2%`** at `M=8448`) + `@voipmonitor` sign-off request |

### `local-inference-lab/hyperflare-recipes` (`5` Ready — `1` green, `3` pushed, `1` pushing now!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#499`](https://github.com/local-inference-lab/hyperflare-recipes/pull/499)** | **`Ready To Merge`** | Bugfix | `fix(parallel_draft): guard empty draft allocation on active_steps > 0` | `0` Blockers / `0` Should fix |
| **[`#500`](https://github.com/local-inference-lab/hyperflare-recipes/pull/500)** | Final check (`1164b71d`) | Bugfix | `fix(deepseek41): unconditionally wait_stream(main) on Engram P2P side streams` | Added committed real single-GPU CUDA-graph capture/replay test for both `torch.ops.flare.*` ops (**`12/12` SM120 PASS `3.04s`**) — pushing after quick delta sign-off! |
| **[`#509`](https://github.com/local-inference-lab/hyperflare-recipes/pull/509)** | Re-reviewing (`02db6b4e`) | Prefill Perf | `perf(deepseek41): add 18K prefill overlap ladder, strided compressor, and fused SwiGLU up+quant` | **Pushed DCO-clean + pinged `@flare-autobot`**: fixed frozen `ScratchArena` DP bug (`include_sk=self.streamk_nbytes > 0`) + direct SM120 parity (`cos=0.999636`) + **`231/231` SM120 CUDA PASS** |
| **[`#510`](https://github.com/local-inference-lab/hyperflare-recipes/pull/510)** | Re-reviewing (`e3dbf416`) | Decode / VRAM | `perf(deepseek41): wire decode overlap, shared pool0 megakernel workspace, and safe VRAM reclaim` | **Pushed DCO-clean + pinged `@flare-autobot`**: stacked on `#509`, fixed `SpeculativeAcceptance.valid`, reverted `moe.py`, `570` CPU + **`107/107` SM120 CUDA PASS (`39.43s`)** |
| **[`#511`](https://github.com/local-inference-lab/hyperflare-recipes/pull/511)** | Re-reviewing (`04fded1a`) | VRAM / TP3 | `perf(deepseek41): rotate unpadded (3,3,2) attention groups across TP=3 layers` | **Pushed DCO-clean + pinged `@flare-autobot`**: stacked on `#510`, `Depends-On: #1194, flashinfer#583`, zero-alloc `start_wo` disjoint `compact_buf`, `363` CPU + **`78/78` SM120 CUDA PASS (`97.33s`)** |

### `NVIDIA/hyperflare-inference` (`7` Ready — `2` green, `4` pushed/opened, `1` maintainer sign-off!)
| PR | Autobot Status | Category | Title | Live Fix / Verification Status |
|---|---|---|---|---|
| **[`#1192`](https://github.com/NVIDIA/hyperflare-inference/pull/1192)** | Re-reviewing (`9505db8f`) | Host Dispatch Perf | `perf(helios): eliminate ThreadedExecutor & AsyncTransfer cuEventQuery mutex storm via coherent wake words` | **Pushed + pinged `@flare-autobot`**: `3,800+` Layer-1 + `12/12` Layer-4 CUDA PASS + standalone 3-GPU `flare run` A/B (**`+4.6%`** C=1, `-10.7%` TTFT, **`-23.6%`** user CPU) |
| **[`#1193`](https://github.com/NVIDIA/hyperflare-inference/pull/1193)** | Re-reviewing (`9ca7041a`) | Host Power/Thermal | `perf(helios): add x86_64 MONITORX/MWAITX and UMONITOR/UMWAIT coherent host waits` | **Pushed + pinged `@flare-autobot`**: `17/17` Layer-4 CUDA PASS + isolated 3-GPU `flare run` A/B (**`-8.28°C`** load `k10temp`, **`-83.9%`** kernel sys CPU, **`+6.0%`** C=16) |
| **[`#1194`](https://github.com/NVIDIA/hyperflare-inference/pull/1194)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): reconcile rotated per-rank declarations by decl_key` | **`0` Blockers / `0` Should fix** on `52717fbe` (`63/63` Gloo + `74,067` randomized sims `0` fails) |
| **[`#1195`](https://github.com/NVIDIA/hyperflare-inference/pull/1195)** | **`Ready To Merge`** | Prep Fix | `fix(ignition): omit grammar readiness_interval when readiness timings are disabled` | **`0` Blockers / `0` Should fix** on `59d1817f` (rescoped pure 2-file descriptor-guard bugfix) |
| **[`#1196`](https://github.com/NVIDIA/hyperflare-inference/pull/1196)** | `Review Stopped` (Maintainer Sign-Off) | Static KV Capacity | `feat(helios): add lazy_graphs deferred CUDA graph cache, VRAM reserve caps, and prewarm` | Halted by bot citing pre-DCP `#927` closure; keeping open for maintainer sign-off + isolated `DCP=3` RTX PRO 6000 A/B (`+2.36M` KV) |
| **[`#1197`](https://github.com/NVIDIA/hyperflare-inference/pull/1197)** | Re-reviewing (`648a9d3e`) | Long-Context Prefill | `feat(helios): support -split-ctx<N> long-context prefill graph variants` | **Pushed + pinged `@flare-autobot`**: `857` sched tests + live 3-GPU `prefill18432-split-ctx276480` **`60,956 tok/s`** on 409.9K prompt with Prometheus `chunks=6 / tokens=110592` *(needs `@lukealonso` contract sign-off)* |
| **[`#1203`](https://github.com/NVIDIA/hyperflare-inference/pull/1203)** | **NEW — Awaiting First Review** (`2e71e0ed`) | Tokenizer Perf | `perf(tokenizer): fast byte-level BPE encoder with ignore_merges and pre-tokenized fast path` | **Opened Ready!** `3,798` Layer-1 tests, `5/5` mutants killed, `push_segment` `7.3×–36.4×` & `14.34M → 149` allocs, live 3-GPU `flare run` **bit-exact `522,330/522,330` token parity** + faster live TTFT across 24K/97K/400K! |

---

## 4. Final `1` Wave 47.4 PR Currently Finishing Pre-Push Review

| Item | Target Repo | Status | Notes |
|---|---|---|---|
| **Guarded slot-disjoint 2-frame pipelining + orphan-free packed prefill** | `NVIDIA/hyperflare-inference` | Round-2 Layer-1 & mutations | Scheduling/TLA+/64-seed sim math verified clean (`12,288` sim runs, `15/15` TLA+); finishing Round-2 Layer-1 & mutation checks before live 3-GPU `flare run` verification and PR open. |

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
