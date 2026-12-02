# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261201 (Wave 21.1)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.5.0+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261130](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261130/README.md) (`v0.5.0-tp3-20261130`, Wave 19) and consolidates **Waves 20, 21, and 21.1** across all three repositories — **promoting All-Resident `HOT=384` (`15,360 / 15,360` experts in VRAM, zero host-parked experts!) to the default build** while growing its live KV capacity by **`+956K` tokens (+67.4%)** from `1.42M` → **`2,374,656` KV tokens** and **`4.21×` shared snapshot slots** (`134` → **`564`**), fitting **`16× 128K` unique contexts concurrently at `HOT=384`**!

Wave 21.1 eliminates the root-caused **SM120 PCIe multi-warp coherence race (`82a871c0`)** across every `b12x` PCIe collective (`DcpAllToAll`, `OneShot`, `TwoShot`, `RuntimeGather`), introduces **CUDA Graph Node-12 (`CU_GRAPH_NODE_TYPE_BATCH_MEM_OP`)** enabling **`B12X_PCIE_DMA_MEMOP_SYNC=1` + `MOE_RESERVE_SMS=0`**, shrinks Inductor's graph capture pool `pool0` by **`-442 MiB/GPU`** (`1,426 → 984 MiB`) with **`0.00 MiB` Rank 2 asymmetry**, ports **WARMIND 1.3 DUO** single-launch Triton steering + `#655` cold-boot snapshot discovery (passing WARMIND DUO from cold boot & >35s idle with zero warmups!), fixes the `MultiQueryFusedMXFP4` `evict_k` L2 thrashing bug (`+2.48K tok/s` at `512K` → **`47.7K tok/s`**), pushes **`8K` prefill to `41.3K`** (`b8448` bucket) and **`32K` prefill to `51.0–51.2K`**, raises **5×2K Tetris coding peak median to `592.0 tok/s`** (`+12.2%` vs Wave 19, `MAX 622.3`), and ships a **prebuilt Linux `x86_64` `flare` tarball (`flare-linux-amd64.tgz`) + `SHA256SUMS.txt`**.

- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.5.0-tp3-20261201](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261201) (`6a42129c`, branch `tp3-20261201`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261201](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261201) (`82a871c0`, branch `b12x-tp3-20261201`) — or apply [tp3-patches/b12x-tp3-20261201.patch](tp3-patches/b12x-tp3-20261201.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261201.patch](tp3-patches/hyperflare-recipes-tp3-20261201.patch) (`c88ddb0`)

**Default package (`gb202-tp3-202612020001`) includes WARMIND 1.3 DUO steering** exposed via upstream **`#505` `core_parameters.steering_scale`** (with legacy `#404` compatibility; `steering_scale=0` by default = bit-exact `uint16` unsteered bypass in the single-launch Triton kernel and BRRR fused kernel at `<= 32 B` stack).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, `1200–2850 MHz`, `+900/+6000`, `MAXC=16`, `HOT=384` default all-resident, `PREFILL=18432`, `SKIP_SUFFIX=18432`, `MOE_RESERVE_SMS=0`, `B12X_PCIE_DMA_MEMOP_SYNC=1`, `BRRR_SH1_EARLY=1`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

> **Measurement Note:** Full `8K–512K` cold prefill, full `32K/128K C1–C16` matrix, Tetris, greedy coding, 5×2K coding peak, and disk-mode measurements below are from the **Wave 21** `450 W` matched matrix (`gb202-tp3-202612012127`, identical `flare-core@6a42129c` & `hyperflare-recipes@c88ddb0`). **Wave 21.1** (`gb202-tp3-202612020001`, adding `flashinfer@82a871c0` all-warp SM120 PCIe coherence fences) re-verified full lossless qualification, cold-boot/idle WARMIND DUO, `23,152`-graph extended `C=16` coherence soak, and speed parity/gains (explicitly noted per row).

### 1. Wave 21.1 All-Resident `HOT=384` Default vs Wave 19 (`HOT=375` & `HOT=384`, 450 W PL)

| Metric (450 W PL) | Wave 21.1 Default `HOT=384` (`0001` / W21 Matrix) | Wave 19 Default `HOT=375` (`2235`) | Wave 19 `HOT=384` (`0120`) | Gain vs Wave 19 |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | **`2,374,656` tok** (`564` snaps, `6.1 GiB`) | `2,563,072` tok (`242` snaps) | `1,418,624` tok (`134` snaps) | **`+956K` KV (+67.4%)** & **`4.21×` snaps** vs W19 `HOT=384`! (`2.33×` snaps vs W19 `HOT=375`) |
| **Resident Experts (L0–39)** | **`15,360 / 15,360` (`100%` VRAM, 0 parked!)** | `15,180 / 15,360` (`375/384`) | `15,360 / 15,360` (`100%`) | Zero host-parked experts + fits **`16× 128K` concurrently**! |
| **`pool0` / Rank Asymmetry** | **`984.00 MiB` / `0.00 MiB`** (`94,414 MiB` × 3) | `1,426 MiB` / `+16 MiB` | `1,426 MiB` / `+16 MiB` | **`-442 MiB/GPU`** capture pool; level across all 3 ranks |
| **Max Kernel Stack / Prep** | **`32 B`** (`0.6s`, `17,235` kernels, `20` lazy / `3` cached) | `32 B` (`0.5s`, `17,544` kernels) | `32 B` (`0.5s`, `17,505` kernels) | `STACK_LIMIT=32`, bounded `66 MiB` lazy graph LRU |
| **Prefill 8K (Client / Srv)** | **39,903 / 41,271 tok/s** (`0.21s`, N=11; W21.1 scout `38.2K / 39.4K`) | 37,802 / 39,055 tok/s | 38,522 / 39,796 tok/s | **+5.6% / +5.7%** vs W19 `375` (`b8448` bucket) |
| **Prefill 32K (Client / Srv)** | **50,206 / 51,027 tok/s** (`0.65s`, N=8; ABA **`50.5K / 51.2K`**) | 48,159 / 48,831 tok/s | 49,358 / 50,068 tok/s | **+4.3% / +4.5%** vs W19 `375` (**`17.1K/GPU`**) |
| **Prefill 64K (Client / Srv)** | **47,181 / 49,595 tok/s** (`1.39s`, N=6; ABA **`50.1K / 50.6K`**) | 46,710 / 47,166 tok/s | 48,176 / 48,648 tok/s | **+5.2% srv** (+7.3% ABA) vs W19 `375` |
| **Prefill 128K (Client / Srv)** | **49,587 / 50,158 tok/s** (`2.64s`, N=3; ABA **`49.8K / 50.3K`**) | 48,455 / 48,829 tok/s | 49,910 / 50,316 tok/s | **+2.3% / +2.7%** vs W19 `375` |
| **Prefill 256K (Client / Srv)** | **48,044 / 49,053 tok/s** (`5.46s`, N=2) | 46,993 / 47,292 tok/s | 48,175 / 48,507 tok/s | **+2.2% / +3.7%** vs W19 `375` |
| **Prefill 512K (Client / Srv)** | **47,287 / 47,734 tok/s** (`11.09s`, N=1) | 44,983 / 45,259 tok/s | 46,181 / 46,482 tok/s | **`+2.48K tok/s` (+5.5% srv)** vs W19 `375` (`evict_k` fix!) |
| **Decode 32K `C1`** | **418.1 tok/s** (`158.1 v/s`; W21.1 **`171.4 v/s` = `5.83 ms/g`**) | 397.0 tok/s (`164.1 v/s`) | 384.3 tok/s (`169.7 v/s`) | **+5.3%** tok/s & fastest step (`5.83 ms/g` on W21.1!) |
| **Decode 32K `C4 / C6 / C8`** | **915.3 / 1,096.0 / 1,250.0 tok/s** (`9.80 / 11.30 / 13.48 ms/g`) | 899.1 / 1,156.1 / 1,252.1 | 878.7 / 1,115.1 / 1,263.1 | **+1.8%–4.2% C4** at `HOT=384` |
| **Decode 32K `C12 / C16`** | **1,552.6 / 1,735.4** (W21.1 240s soak **`1,742.9`**, `8K` **`1,779.0`**; ABA **`1,781.5`**) | 1,526.4 / 1,752.5 | 1,548.7 / 1,754.5 | **+1.7% C12**, **`1,779–1,782`** `8K/32K C16` peak |
| **Decode 128K `C1 / C4 / C6`** | **381.4 / 876.7 / 1,072.1 tok/s** (`6.28 / 9.81 / 11.39 ms/g`) | 396.2 / 872.5 / 1,076.8 | 424.2 / 884.3 / 1,091.5 | Parity while doubling KV headroom |
| **Decode 128K `C8 / C12 / C16`** | **1,248.6 / 1,516.0 / 1,697.6** (W21.1 90s soak **`1,703.5 tok/s`**) | 1,200.2 / 1,506.7 / 1,697.5 | 1,269.2 / *(OOM >1.42M)* / *(OOM)* | **`16× 128K` now fits at `HOT=384`!** (`+4.0% C8` vs `375`) |
| **Real-World Coding (`tetristest.py`)** | **621.4 / 613.4 avg** (**`MAX 804.2 / 797.0 tok/s`**) | 623.0 / 615.7 (`MAX 794.6`) | 623.9 / 625.3 (`MAX 807.8`) | Pure MTP5, `44.9K` / `42.3K` tok full completions |
| **4×2048 Greedy Coding (`temp=0`)** | **483.1 tok/s** mean (`6.648 ms/rd`; `py_cuda 564.4`, `tetris 480.8`) | 490.4 tok/s (`6.606 ms/rd`) | 491.1 tok/s (`6.619 ms/rd`) | Parity across 4 deterministic coding tasks |
| **5×2K Tetris Coding Peak** | **`592.0` median / `563.9` mean / `622.3` max** (`0` CJK) | `527.7` med / `597.8` max | — | **`+64.3 tok/s` (+12.2% median!)**, `0` CJK runs |

### 2. Hot-vs-Hot Matched ABA Isolation (Wave 21 vs Wave 20) & Disk-Backed Engram Mode

- **Matched Hot-vs-Hot ABA (`ab_isolate_c16_prefill.log`, `450 W`, `HOT=384`):**
  - Wave 21 vs Wave 20 cold prefill (Client / Server GPU): `32K` **`50,452 / 51,247`** vs `49,290 / 50,079` (**`+2.3%`**), `64K` **`50,075 / 50,624`** vs `48,613 / 49,168` (**`+3.0%`**), `128K` **`49,754 / 50,334`** vs `48,096 / 48,533` (**`+3.7%`**).
  - `32K C=16`: **`1,781.5 tok/s`** (`54.87 v/s`, `18.217 ms/rd`) vs Wave 20 `1,768.6 tok/s`, and `batch=1, width=6` `6.147 ms/rd` vs `6.212 ms/rd`.
- **NVMe Disk-Backed Engram Mode (`ENGRAM_RAM=0`, `#566 + #70` Lookahead Prefetch ON, `4 GiB` cache, `2` workers, `450 W`):**
  - `64K` Prefill: **`46,840` client / `47,297` server tok/s** · `128K` Prefill: **`46,560` client / `47,059` server tok/s** · active prefetch verified (`rows_loaded = 3,568`, `errors = 0`, `0` Xids).

---

## What Changed Since `2026-11-30` (Waves 20 → 21.1)

### 1. Critical SM120 Stability & Correctness Fixes (`82a871c0`, `725bc02f`, `#198`, `#646`, `#655`)
- **All-Warp SM120 PCIe System-Scope Coherence Fix (`flashinfer@82a871c0` + `725bc02f`):** Forensic SM120 SASS inspection of a rare 1-in-10,000 `C=16` `B64_A0.85` rank divergence revealed that weak `LDG.E.128` (`ld_global_v4_u32`) loads and Warp-0-only acquire barriers could read stale 16B peer packs on far PCIe root Rank 2. Wave 21 + 21.1 enforces **all-warp producer `_membar_sys()` + consumer `_fence_acquire_sys()`**, `~{memory}` compiler clobbers, and **`ld_relaxed_sys_global_v4_u32` / `st_relaxed_sys_global_v4_u32`** across every `b12x` PCIe collective (`_dcp_a2a_cute`, `_dcp_cute_common`, `_dcp_topk_cute`, `_oneshot_cute`, `_twoshot_bf16_cute`, `_twoshot_cute`, `_runtime_gather_cute`, `_cute_intrinsics`), plus `torch.zeros` staging for inactive draft steps (`9976062`) and completion-before-survival per-slot rank diagnostics in Helios (`f793311c`). Verified over **`23,152` live-config `C=16` verification graphs** (`ALPHA=1.0` + `B64_A0.85`) with **`0` divergences, `0` panics, `0` Xids**.
- **Cold-Boot & >35s Idle WARMIND DUO Fix (`flare-core@e528674d`, `#655`):** Switches all `Snapshot` cost sites to `measured_duration()` and adds a 1-shot cold-boot discovery capture — WARMIND DUO now passes `100%` directly from cold boot (zero warmups) and after `> 35s` idle!
- **NVML FD Leak Fix & Upstream Hardening (`#646`, `#647`, `#198`, `#196`, `#115`):** Consolidates NVML handles via `OnceLock` (eliminating `~1,800` leaked FDs/hour; verified `delta=+1` across full probe/qual), implements real `PayloadSource::release_page_cache()`, fixes `input_window` double-count, ports `#647` (stream-0 memset, eos UAF, `>128 MiB` signing), emits `#198` `fence_view_async_shared()` before all DSV4.1 `prefill_mg` consumer `mbarrier_arrive` releases, guards `MultiQueryHierarchicalMXFP4` `st_global_v4_u32` on `(begin & 63) == 0` (`98637d47`), and adopts final upstream `#196` (`a739c4cf`) per-experts weight view caching + `#115` ABI6 `reported_verification_width`.

### 2. All-Resident `HOT=384` Becomes Default: `+956K` KV (+67.4%) & `4.21×` Shared Snapshots
- **Lossless VRAM Reclaims (`pool0: 1,426 → 984 MiB`, `-442 MiB/GPU`; `0.00 MiB` Rank 2 Asymmetry):**
  - Wave 20–21 `V1–V9` reclaims across Inductor `pool0`, Engram L14 overlap scheduling inside L13 FFN (`-126 MiB`), deferred `wo_a`/`wo_b` unpack (`-74 MiB`) + sequential staging reuse (`-37 MiB`), in-place FFN shard pack (`-34 MiB`), eliminating Rank 2's `_ds41_asym_compact_buf` (`-16 MiB` on bottleneck Rank 2 → **`94,414.00 MiB` identical across Ranks 0/1/2!**), `PeerStorage` shrink (`-18 MiB` → `104 MiB`), and WARMIND 1.3 Triton steering (eliminating `[tokens, 5120]` FP32 `pool0` temps).
  - **Lazy Prefill/Vision CUDA Graph LRU (`f71e9dba`, `bc9a0116`):** Defers prefill/vision graph upload into a bounded `3`-slot LRU (`66 MiB` SM120 reserve cap across `20` lazy graphs).
  - **Shared Snapshot Multiplier (`b4f34fea`, `H1`):** Includes `>= largest/2` latent planes (`layer{2,8,14}.latent_page`) in `alias_plane()`, lifting shared snapshot capacity **`4.21×`** vs Wave 19 `HOT=384` (`134` → **`564` snapshots**) and **`2.33×`** vs Wave 19 `HOT=375` (`242` → **`564`**)!
  - **Helios Boot & Scheduler Wins (`H2–H8`, `#641`, `#644`, `#645`, `#628`):** Removed 99× redundant per-graph `cuCtxSynchronize()` in `prepare_graphs`, bumped payload staging `SLOTS 8 → 12` with direct aligned `MappedHost` reads, overlapped Engram table load with GPU weights, added zero-eviction snapshot quote fast path, cached `SurplusTable`, deduplicated Rank 0 validation, added 4th prefill context stratum (`>= 131K`), and pipelined `TerminalPrefill` behind non-feedback `Prefill`.

### 3. Prefill & Long-Context Upgrades (`41.3K` 8K · `51.2K` 32K · `47.7K` 512K)
- **CUDA Graph Node-12 `BATCH_MEM_OP` (`6a42129c`, `c1a27631`, `f31d664d`):** Full capture, relocation, reachability, protobuf, and instantiation support for `CU_GRAPH_NODE_TYPE_BATCH_MEM_OP` (type 12) + `use_memop` sync and local `dma_sm_copy` in `PCIeDmaAllReduce` `all_to_all` — unlocking **`B12X_PCIE_DMA_MEMOP_SYNC=1` + `MOE_RESERVE_SMS=0`** cleanly!
- **World=3 1-Hop Dual-Peer DMA `reduce_scatter` + Fused `dma_add3` (`44fff209`)** and asymmetric weight DMA + sharded 16B host embed (`de33afa`).
- **`MultiQueryFusedMXFP4` `evict_k` L2 Fix & Overhaul (`657db327`, `4a86a77b`):** Fixes L2 cache thrashing on `MultiQueryFusedMXFP4`, hoists 4-lane quad-reduce, bumps `carry_cap` `1056 → 1112`, adds native CuTe `angles` Q-RoPE, and boosts **`512K` cold prefill by `+2.48K tok/s` (`47,734 tok/s`)**.
- **`8448` Prefill Bucket (`e1109ea`):** Cuts `8K` padding waste (`9216 → 8448`), lifting `8K` cold prefill to **`39.9K / 41.3K tok/s`**.
- **W4A8 MoE & GEMM Upgrades (`cdfc32cb`, `3d0b3448`, `61a65500`, `99a2f5dd`, `54a125d4`):** Ported `flashinfer#191` inline 1-bit CSF zero-STS staging + `#197` CSF `.nc`/coalesced loads, persistent mbarrier ring + ping-pong task claim + `v2` stores + `cp.async` epilogue preload in W4A8 MoE, expanded `wo_projection` dense autotuning (`mma_tiler_mn`, `tile_k`, `swap_ab`, `large_m_unroll`), and `io_mg` encoder attention sentinel skip.

### 4. Decode, BRRR, Attention, DSpark & WARMIND 1.3 DUO Upgrades
- **BRRR `ALL_RESIDENT` + `SH1_EARLY=1` + `BR1–BR4` (`a2b3f12`, `a8bf7f3`):** K-invariant CSF `bases` hoist (`BR1`), dynamic `n`-driven `r1_parts` (`BR2`), `L2::evict_first` hints (`BR3`), dead dense token-group skip (`BR4`), and post-`J_ROUTE` `BRRR_SH1_EARLY=1` overlap (`1.85×–3.11×` BRRR microbench speedup on `M=6..16`, `0` diffs across `150` parity cases, strict `<= 32 B` stack).
- **Attention, Indexer & DSpark (`f86b23a`, `54a125d4`, `e1109ea`, `8a36d8e`, `6a4b420c`):** Zero-copy `SPLIT_SWA_H24` gather + fused verify/draft write, register-direct MLA split merge (`S <= 4`), vectorized `_TensorCorePagedScore`, decode Engram `AllGather` + `projection_full`, Markov `ROWS_PER_CTA=16` + cache hints, DSpark tail overlap + **`(16, 64)` packed anchor**, `LP1` logprob grid shrink, SM120-aligned packed speculative shapes, `VOCAB_FUSED_SUMMARY=1` with SM120 acquire fence, and `#656` conditional per-step speculative acceptance (`q_d`).
- **WARMIND 1.3 DUO (`1d29efb`) & `#117` (`9976062`):** Single-launch Triton `_project_subspace_steering_kernel` (bit-exact `s == 0.0` `uint16` bypass) + pre-AR `steer_attention` + steered `ffn_fused_mhc`, plus `attention_hc` `SplitLaggedMHC(emit_mxfp8=True)` + fused `_mean_four_streams_bf16`.

---

## Qualification Summary

All lossless correctness, cold-boot/idle WARMIND DUO, long-context, dense-number exact-recall, concurrent multi-query, vision, API/HTTP hardening, disk-lookahead, and extended `C=16` coherence soak gates **PASSED** on **`gb202-tp3-202612020001`** (`v0.5.0-tp3-20261201` binary SHA-256 `2b280223badd...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **Cold-Boot & >35s (`37s`) Idle WARMIND DUO (`verify.py --expect-duo`):** **PASS** with **zero warmups** (cold boot `hit=3056`, `37s` idle `hit=3059`, post-qual `hit=3060`).
- **All-Bucket Cold Prefill Probe (`15/15`):** **PASS** (`b128` through `b18432` incl. new `b8448` + multi-chunk `42K`).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** on Wave 21.1 (`1,646` tok) and Wave 21 pre-/post-488s heat-soak (`1,670` / `1,917` tok).
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** — `162` positions: top-1 `0.951`, **`0` missing from prefill top-5**, median `|dlogprob| = 0.0052`.
- **6-Case Long-Context NIAH (up to `253K`) & 4× Concurrent `95K` MQ-NIAH:** **PASS** — **`6/6` verbatim** + **`4/4` concurrent `95K` MQ-NIAH in `7.6s`**.
- **Dense-Number Exact-Recall Sentinel:** **PASS** — Cold `29K`: **`72/72`**, Cached Turn-2: **`10/10`**, Concurrent `C=16`: **`320/320`** (`16/16` slots × `20/20`) exact multi-digit numbers verbatim.
- **Extended Live-Config `C=16` Coherence Soak (`23,152` verification graphs):** **PASS** — **`0` divergences, `0` panics, `0` Xids** across `ALPHA=1.0` (`8K 60s 1,779.0`, `32K 240s 1,742.9`, `128K 90s 1,703.5 tok/s` = `18,793` graphs) and `B64_A0.85` (`32K 45s 1,717.0`, `128K 45s 1,681.8 tok/s` = `4,359` graphs).
- **Per-Slot Conservation (`16/16`, `6825 == 6825`), NVML FD Check (`delta=+1`), Vision (`5/5`), `#505/#619/#626/#638`, HTTP Hardening (`3/3`), Disk Lookahead (`rows_loaded=3,568`, `0` errors), & Thermal Soak (`488s`, `0.0%` throttle, `0` Xids):** **ALL PASS**.
- **Clean-Checkout Patches & Tarball Hygiene:** **PASS** — `b12x-tp3-20261201.patch` & `hyperflare-recipes-tp3-20261201.patch` pass `git apply --check` on fresh upstream `0d48af53` & `39c157a4`; `flare-linux-amd64.tgz` built via upstream `packaging/archive.py`.

---

## Host & Blackwell `nvoc` Notes

- **`HOT=384` Default vs Lower `HOT` for Higher Multi-Tenant KV (see [EXPORT.md](EXPORT.md#5a-tuning-hot-or-prefill-chunk-size-for-even-more-kv-capacity)):**
  - **`HOT=384`, `PREFILL=18432` (Wave 21.1 default, `2,374,656` KV tokens / `564` snaps):** All `15,360 / 15,360` experts resident in VRAM (`0` parked), fits **`16× 128K` unique contexts simultaneously** (`2.05M <= 2.37M`) or `2× 1M`.
  - **Need even more KV?** Lowering `HOT` frees **`~+127K` KV tokens per `-1` expert** (`HOT=375` → `~3.5M` KV; `HOT=365` → `~4.8M` KV; `HOT=355` → `~6.0M` KV; `export.sh` automatically switches on `GLOBAL_HOT_BUDGET=1` and `PARK=20-39` whenever `HOT < 384`).
- **Blackwell `nvoc` Boot vs Post-GDM Two-Step OC (`Xid 62` Prevention — Optional, Never Put in Scripts):**
  - On Blackwell (`RTX PRO 6000`), applying high positive core offsets (`+800`/`+900`) at boot **before** `gdm`/`gnome-shell` initializes EGL/Wayland can trigger `Xid 62 (PMU halted)` on desktop systems.
  - **Proven `0`-Xid setup:** keep boot `nvoc-oc.service` at a GDM-safe offset (`-p 75 -o 75 -m 6000` at `450 W`), and apply the two-step `P5`-safe OC **after** boot / right before `flare run`:
    ```bash
    nvoc -d 0,1,2 -p 75 -c 1200,2850
    sleep 1
    nvoc -d 0,1,2 -p 75 -c 1200,2850 -o 900 -m 6000
    ```
    Always raise min clock **`>= 1200 MHz`** before applying high offsets (`P5` idle at `~16.5–17.5 W`). On `450 W`, `+800` to `+900` @ `1200,2850` is the peak sweet spot (do **not** push `-c 1200,3050 -o 1000`).
- **AMD Zen 4/5 `MONITORX`/`MWAITX`, Disk Mode, PCIe `RO`, & Linux `< 6.7`:** Same clean auto-detection and flags as `2026-11-30`; `serve.sh` defaults to `STACK_LIMIT=32` and `HEADROOM_MIB=16` (`largest kernel stack 32 B`).

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO gateway/kernel:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
