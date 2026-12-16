# Upstream Delta Inventory — Wave 47.3 (`2026-12-16`) vs `origin/main`

This document catalogs **every single change** in our Wave 47.3 stack relative to upstream `origin/main` as of **December 16, 2026**, separating **Architecture B `DCP=3`** from **Non-DCP optimizations and fixes**, explaining **why** each change exists, what it touches, and its upstream PR status.

> **TL;DR:** Once you separate **DCP=3** and commits that already landed in `origin/main` today (`FI #540/#547/#548/#551/#560/#561`, `HR #282–#285/#465/#466 + d68b1fbb`, `FC #928/#1060/#1087/#1124/#1127`), our `flashinfer` and `hyperflare-recipes` deltas are small and self-contained; `flare-core` carries our 4 open upstream PRs (`#1058, #1063, #1085, #1086`) plus 6 held local runtime features.

---

## Summary Table

| Repository | Upstream Base (`merge-base`) | Wave 47.3 `HEAD` | Patch File | Non-DCP Delta Size |
|---|---|---|---|---|
| `local-inference-lab/flashinfer` | `03328b4a` | `3b8a9bdb6` | [flashinfer-wave47.3.patch](tp3-patches/flashinfer-wave47.3.patch) | **Very small** (`2` groups: 3 PDL fixes + SM120 defaults) |
| `local-inference-lab/hyperflare-recipes` | `58c86ad8` | `ef156d42` | [hyperflare-recipes-wave47.3.patch](tp3-patches/hyperflare-recipes-wave47.3.patch) | **Small** (`4` groups: W47.3 VRAM/speed polish, Track 1C `(3,3,2)` rotation, Markov fixes, Sweep B hygiene) |
| `NVIDIA/hyperflare-inference` (`flare-core`) | `c9c0c364` | `5982e541` | [flare-core-wave47.3.patch](tp3-patches/flare-core-wave47.3.patch) | **Medium** (`4` open PRs + `6` local runtime features) |

---

## Part 1 — Architecture B `DCP=3` Additions (All 3 Repos)

Everything required to shard MLA KV pages across `TP=3` ranks (`PAGE_TOKENS=384`, `GROUP_TOKENS=16`) for **`7.31M` default static KV (`3.64×` Upstream `v3`, `5982e541` `-16M`)** at near-parity prefill/decode speed:

| Repo | Commits | Key Files | Why It's Here |
|---|---|---|---|
| `flashinfer` | `9d17357ef`, `5ac07ee28`, `bd107f4f4` | `comm/pcie/pcie_dcp_kv_gather.py`, `_dcp_kv_gather_cute.py`, `attention/dsa_indexer/hierarchical_fused.py` | **188-CTA Sender-Push `PCIeDCPKVGather` v2:** Parallel page-table resolution + 2-stage pipelined P2P push + ping-pong slot alternation (`14.7 µs` C=1 / `33.7 µs` C=16 pure decode); omits unused tagged shards on `TP=3` while keeping Lamport payload-ready storage. |
| `hyperflare-recipes` | `9f58f8f7`, `98702261`, `49e08b1d`, `062d8115`, `431f57d3`, `e50ab83d`, `d423c527`, `b1e35323`, `515c7b75`, `33ab9c22`, `e76db5f1`, `ef156d42` | `recipes/deepseek41/{dcp.py,attention.py,decoder.py,bootstrap.py,staged.py,tp3_policy.py,recipe.py}`, `components/{owner_topk.py,candidate_rows.py,ordered_row_topk.py}` | **Arch B `DCP=2/3/4` recipe + `--dcp-degree` subgroups + 4-source Active-KV prefill reconstruction + 1-kernel Triton L20 ballot-compact:** Eliminates `99.6%` of prefill `DCPKVGather` calls (`1,594 → 48`, **`229×`** faster: `14.3K → 76.9K` 600W OC prefill) and restores untiled fused MXFP8 MLA (`mla_fuses_mxfp8_wo=True`); replaces multi-kernel L20 CUB argsort with 1-kernel `_dcp_filter_expand_compact_kernel` (`6.3–6.5 µs`); `33ab9c22`+`e76db5f1`+`ef156d42` unlock `DCP=2/3/4` (`page_tokens=256/384/512`), `TP=4 DCP=2` mirrored `{0,1}/{2,3}` subgroups (`PeerStorage.for_group`, `coordinator.register_group`, rank-agnostic `group_ranks` RSA slicing), dedicated `dcp_iq_gather_runtime`, and `TP=2 DCP=2` offload/TrellisMX `staged_row_shard_max_tokens=0` + Active-KV `dcp_recon_runtime` fallback. |
| `flare-core` | `3a86452c` | `helios/src/{cache.rs,cache/hash.rs,model/catalog.rs,scheduler.rs,offload/transfer.rs}` | **Uniform `PAGE_TOKENS=384` superpage geometry:** Enables prefix-cache hashing, checkpoints, mid-superpage resume, and non-replicated rank-sharded KV offload at `384`-token page granularity. |

---

## Part 2 — Non-DCP Deltas vs `origin/main`

### 2.1 `local-inference-lab/flashinfer` (Outside DCP)

Already merged in `origin/main` (present in our tree via cherry-pick/port): `#358`, `#540`, `#547`, `#548`, `#551`, `#560`, `#561`.

| Change | Commit(s) | Files | Why It's Here |
|---|---|---|---|
| **Pre-push Sweep A PDL fixes (`FI #548` twins + `use_pdl` guard)** | `3b8a9bdb6` | `norm/mhc/_split_lagged.py`, `gemm/wo_projection/_tc_gemv.py`, `moe/_fused_sigmoid_router.py` | **1)** `ClusterMhcPostYNorm` emitted `griddepcontrol_launch_dependents()` when `emit_mxfp8_dense=True` even if `use_pdl=False` → gated on `self.use_pdl`. **2)** `GroupedWoaTCGemvKernel` & `FusedTensorCoreSigmoidRouterKernel` ran trailing `sync_threads() + launch_dependents()` outside the last-CTA branch → moved strictly inside last-CTA (exact `FI #548` fix, bumped compile spec versions `7→8`, `15→16`, `5→6`). |
| **Prepared DMA `.cs` streaming** | `3289da32d` | `comm/pcie/_dma_preparation.py` | Propagates `add3_load_cs=True, add3_store_cs=True` through prepared PCIe DMA surface so 3-way addend streams bypass L2 pollution on prefill/decode. |
| **SM120 Wave 45/46 lossless tuning defaults** | `b2c8671ed`, `aa56f2a12`, `4a4167418` | `_lib/utils/pdl.py`, `attention/compressed_sparse_mla/_tuning.py`, `moe/_shared/tuning.py`, `gemm/blockscaled/_tuning.py` | Restores zero-env-var SM120 defaults: consumer PDL default-ON, `DEEP_CTX_QT11_C2_MIN_KV_LEN=276480`, W4A8 M128 prefill defaults, and `mhc_default_res_cs_store` threshold. |

*(Upstream commit `#553` `c3cd65bd4` — SM residency floors for smaller 36–110 SM GPUs — is not yet pulled; zero effect on 188-SM RTX PRO 6000.)*

---

### 2.2 `local-inference-lab/hyperflare-recipes` (Outside DCP)

Already merged in `origin/main` (present in our tree): `#282`, `#283`, `#284`, `#285`, `#441`, `#451`, `#460`, `#462`, `#464`, `#465`, `#466`, plus `d68b1fbb` (`join_mhc_fn_sinkhorn` `mutates_args=("dependency", ...)` ported at `122480a4`).

| Change | Commit(s) | Files | Why It's Here |
|---|---|---|---|
| **Wave 47.3 Safe VRAM Reclaim (`~+105 MiB/GPU` → `+371K` static DCP KV)** | `e2a927f8`, `6270a78a`, `344fe745` | `recipes/deepseek41/{bootstrap.py,dspark.py,tp3_policy.py}`, `components/{ds41_mxfp4_megakernel.py,staged.py}` | Exact 2 MiB-aligned `small_peer_slab`, `dspark` hoisted `mega_workspace`, `uses_pool_workspace=True`, `skip_unused_bf16_twoshot=True`, `share_bf16_gemv_flags=True`, and `staged_row_shard_max_tokens=0` (prevents staged carry + `pool0` OOM). |
| **Wave 46 Track 1C `(3,3,2)` attention group rotation** | `4465b200`, `0d36644c`, `b2bc6fee` | `recipes/deepseek41/{decoder.py,attention.py,bootstrap.py}` | Rotates the 8 attention head groups unevenly `(3,3,2)` across ranks by `layer % 3` instead of padding to `(3,3,3)`, saving fixed weight VRAM on `TP=3`. |
| **Wave 45/46 Prefill & Decode Overlap Polish** | `4d6d9b7c`, `7029bdfb`, `076975cc`, `344fe745` | `recipes/deepseek41/{decoder.py,attention.py,tp3_policy.py}`, `components/{compressed_mla.py,mhc_overlap.py,tiered_moe/packer.py}` | L0 H2D decollision (`decollide_l0_h2d`, `l0_decouple_qb`, `l0_decouple_h2d_wob`), `prefill_skip_suffix` on `15360`, `early_release_dependents=True` on `ffn_fused_mhc`, `kv_ready_before_pdl=True` on pure-SWA, `canonical_presplit` in `single_slab_v1`, and `-split-ctx276480` on non-DCP. Explicitly excludes both Wave 45.3 bugs (`wait_pdl=False`, old `_verify_metadata_pack_kernel`) and regressive W46.2 flags (`early_woa_max_h`, `defer_engram_half1_past_cr_mlp`). |
| **Markov & Greedy Sampling Fixes** | `bf0909c1`, `ec5a0494`, `8e4b0b24`, `105bf8a8` | `components/{markov_sampling.py,parallel_draft.py}`, `recipes/deepseek41/decoder.py` | Vectorized 2D tiled Markov kernel, OOB arg-read guard on inactive NaN rows, strict greedy argmax/one-hot `Q` at `temperature <= 0`, and hoisted row-shard DMA image mask. |
| **Pre-Push Sweep B Hygiene** | `d24817d4`, `122480a4` | `recipes/deepseek41/{decoder.py,engram.py}`, `components/{parallel_draft.py,mhc_overlap.py}` | Unconditional `target.wait_stream(main)` before P2P `wait_event` on side streams; guard `torch.empty` draft buffers on `active_steps > 0`; upstream `d68b1fbb` `join_mhc_fn_sinkhorn` dependency edge. |
| **Parked `TP=2` EXL3 3bpw Work** | `343c81f8..10473900` | `recipes/deepseek41/exl3_parked/` | Self-contained `TP=2` EXL3 3.0 bpw support (`.mcg` auto-detect, capture-safe `do_i8`, INT4 Engram) — completely inactive during `TP=3 MXFP4` runs. |

---

### 2.3 `NVIDIA/hyperflare-inference` (`flare-core`, Outside DCP)

Already merged in `origin/main` (present in our tree): `#928`, `#965`, `#1026`, `#1060`, `#1087`, `#1091`, `#1124`, `#1125`, `#1126`, `#1127`, `#1129`, `#1148`.

#### A. Open Upstream PRs (Submitted & `MERGEABLE` on `NVIDIA/hyperflare-inference`)

| Upstream PR | Commits | Why It's Here |
|---|---|---|
| **#1058** | `c3973ee6`, `da4faef3`, `b6064ec7` | Export workspace pruning, trial graph pools, and allocation-boundary disposable memset (reclaims unused export scratch VRAM). |
| **#1063** | `58e6b1cd`, `18c1e80d`, `52b3f183`, `908b644d` | Offline stateless fat-cubin linking via `libnvJitLink` + load-time graph/allocation pruning + parallel startup (cuts cubin count/VRAM & boot time). |
| **#1085** | `3727cbe4`, `98c5e041` | Scheduler guards against padded `TerminalPrefill` domination, single-token anchor splits, and errored request resurrection. |
| **#1086** | `025ae4b7`, `38a84386`, `c8b85f7c` | Lazy endpoint-bounded `PrefixHistory` with Blake2b block-0 prefilter and `O(1)` `ready_for_history` (cuts host CPU overhead on long prompts). |

#### B. Local Runtime Features (Held Until Open PRs Merge)

| Feature | Commit(s) | Key Files | Why It's Here |
|---|---|---|---|
| **Deferred Lazy CUDA Graph Cache (`lazy_graphs.rs`)** | `937cec08`, `d650e030`, `5982e541` | `helios/src/runtime_core/{lazy_graphs.rs,mod.rs}`, `helios/src/execution/lazy_graphs.rs` | Defers instantiation of rarely used prefill/speculative CUDA graphs (`16` prefill / `24` spec slots + idle prewarm; `5982e541` raises per-slot caps `9→13` / `4→8 MiB` so denser DCP graphs never OOM `cuGraphInstantiateWithFlags` at `-16M`), saving `~500+ MiB/GPU` of fixed VRAM. Also adds `-split-ctx<N>` long-context prefill dispatch. |
| **x86_64 `MONITORX`/`MWAITX` + `UMONITOR`/`UMWAIT` Coherent Host Waits** | `c2e15b20`, `b4048c59`, `7cfef639` | `helios/src/execution/{transport.rs,threaded.rs}`, `helios/src/engram.rs` | Replaces busy-spin loops on AMD/Intel hosts with low-power cacheline-coherent waits (`SeqCst` + fence `wake_seq` Dekker check), cutting sustained decode CPU package temperatures from **`78–85°C` → `58–64°C`** with zero latency regression. |
| **`Ds41FastTokenizer` + `EncodeWorkerPool`** | `124baf1c`, `7cfef639` | `helios/src/frontend/{ds41_fast.rs,mod.rs}` | Bit-exact fast ByteLevel BPE tokenizer (`1,112,064` Unicode scalars verified, `ignore_merges` rejection guard) + parallel encode pool, eliminating host tokenization stalls on `64K–256K` prompts. |
| **Guarded 2-Frame `Init → Chunk0` Pipelining + `ReadinessTimings(enabled=False)`** | `c36422fd`, `2598b812` | `helios/src/{scheduler.rs,server/runtime.rs}`, `ignition/preparation/readiness.py` | Overlaps request `Init` with first prefill chunk (`Chunk0`) safely when disjoint (shrinking Client–Server prefill gap from `~1.4K` to `0.3K–0.6K` tok/s) and omits unused readiness instrumentation buffers during export. |
| **Hybrid Engram Overrides & Quantized Encodings** | `33f81581`, `022d3295` | `helios/src/{engram.rs,runtime_core/model.rs}` | `FLARE_ENGRAM_TABLES_DIR` + per-table `FLARE_ENGRAM_RAM_TABLES`/`FLARE_ENGRAM_RAM_LAYERS` RAM/NVMe splits, plus `INT4_FP16_BLOCK32` / `MXFP4` Engram table encodings. |
| **Optional Experimental `--elastic-scratch-vmm` (DEFAULT OFF)** | `c81c3ef4`, `a6172bff`, `5a81dedb`, `aeb2a2ac`, `7cfef639` | `helios/src/runtime_core/{elastic_vmm.rs,selection.rs}`, `helios/src/{scheduler.rs,server/runtime.rs}`, `flare-cli/src/cli.rs` | Opt-in (`elastic_scratch_vmm: false` by default) CUDA VMM scratch-to-KV pooling using independent 2 MiB handles, `48 MiB` hardened decode slack (`M<=96` full-vocab safe across `TP=1..4`), conservative full-`pool0` prefill shrink, `poisoned` atomic guard, and `Initialize` shrink eviction. Kept default OFF while Elastic VMM matures upstream. |
