# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261202 (Wave 23 v4 `kv512`)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.5.0+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261201](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261201/README.md) (`v0.5.0-tp3-20261201`, Wave 21.1) and consolidates **Waves 22A, 22B, and 23 v4 (`kv512`)** across all three repositories — keeping **All-Resident `HOT=384` (`15,360 / 15,360` experts in VRAM, zero host-parked experts!)** as the default build while expanding live KV capacity by another **`+224,896` tokens (+9.5%)** from `2,374,656` → **`2,599,552` KV tokens (`6.6 GiB`)** and **`616` shared snapshot slots** (`+52` snaps vs Wave 21.1; **`+83.2%` KV / `4.60×` snaps** vs Wave 19 `HOT=384`!), breaking **`54.0K tok/s` cold prefill** (`18.0K tok/s per GPU` at `32K`; **`49.9K tok/s` at `512K`**; **`50.8K tok/s` in NVMe disk-backed Engram mode!**), cutting `C=1` decode to **sub-`5.80 ms` (`5.796 ms/g` @ `32K`, `5.982 ms/g` @ `128K`)**, and lifting **`4×2048` greedy coding to `526.0 tok/s` (`+8.9%` vs Wave 21.1)** with **`41.22s` RAM / `29.16s` Disk boot times**!

- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`, shared unmodified with TP2 EXL3 Wave 23):** [AzallazA/hyperflare-inference@v0.5.0-tp3-20261202](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202) (`77e58539`, branch `tp3-20261202`)
- **Kernels (`b12x`, shared unmodified with TP2 EXL3 Wave 23):** [AzallazA/flashinfer@tp3-20261202](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261202) (`784435d1`, branch `b12x-tp3-20261202`) — or apply [tp3-patches/b12x-tp3-20261202.patch](tp3-patches/b12x-tp3-20261202.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261202.patch](tp3-patches/hyperflare-recipes-tp3-20261202.patch) (`406c7c51`)

**Default package (`gb202-tp3-202612022154`) includes WARMIND 1.3 DUO steering** exposed via upstream **`#505` `core_parameters.steering_scale`** (with legacy `#404` compatibility; `steering_scale=0` by default = bit-exact `uint16` unsteered bypass in the single-launch Triton kernel and BRRR fused kernel at `REG:168`, `STACK:16 B`, `LOCAL:0 B`, `SYS_FENCE=0`, `CUDA stack limit 32 B`).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, `MAXC=16`, `HOT=384` default all-resident, `PREFILL=18432`, `SKIP_SUFFIX=18432`, `DEFER_CR_MLP1=kv512`, `WG_SCRATCH_VIEWS=1`, `MOE_RESERVE_SMS=0`, `B12X_PCIE_DMA_MEMOP_SYNC=1`, `BRRR_SH1_EARLY=1`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

### 1. Wave 23 v4 (`kv512`, `HOT=384`) vs Wave 21.1 (`HOT=384`) & Wave 19 (`HOT=384`, 450 W PL)

| Metric (450 W PL) | Wave 23 v4 Default `HOT=384` (`2154`) | Wave 21.1 Default `HOT=384` (`0001` / W21) | Wave 19 `HOT=384` (`0120`) | Gain vs Wave 21.1 |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | **`2,599,552` tok** (`616` snaps, `6.6 GiB`) | `2,374,656` tok (`564` snaps, `6.1 GiB`) | `1,418,624` tok (`134` snaps) | **`+224,896` KV (+9.5%)** & **`+52` snaps (+9.2%)** (`4.60×` vs W19!) |
| **Resident Experts (L0–39)** | **`15,360 / 15,360` (`100%` VRAM, 0 parked!)** | `15,360 / 15,360` (`100%`, 0 parked) | `15,360 / 15,360` (`100%`) | Zero host-parked experts; `92.42 GiB/GPU` loaded (`-0.18 GiB` vs W21.1) |
| **`pool0` / `PeerStorage` / Symmetry** | **`978.00 MiB` / `96.00 MiB` / `0.00 MiB`** (`94,392 MiB` × 3) | `984.00 MiB` / `104.00 MiB` / `0.00 MiB` (`94,414 MiB` × 3) | `1,426 MiB` / `122 MiB` / `+16 MiB` | **`-22 MiB/rank` fixed**, `-8 MiB` `PeerStorage`, `55 MiB` lazy reserve (`-11 MiB`) |
| **Max Kernel Stack / Startup** | **`32 B`** (`16,866` kernels in `0.5–0.7s`; **`41.22s` RAM / `29.16s` Disk**) | `32 B` (`17,235` kernels in `0.6s`, `66 MiB` reserve) | `32 B` (`17,505` kernels) | `19` prefill (`3` cached) + `54` spec (`6` cached) lazy LRU (`55 MiB`) |
| **Prefill 8K (Client / Srv, Cool / Warm)** | **`41,663 / 43,150`** (`41,376 / 42,855` warm, `0.20s`, N=11) | `39,903 / 41,271 tok/s` (`0.21s`, N=11) | `38,522 / 39,796 tok/s` | **`+4.4% / +4.6%`** (`+1.88K` srv!) |
| **Prefill 32K (Client / Srv, Cool / Warm)** | **`53,068 / 54,006`** (`52,064 / 52,934` warm, `0.62s`, N=8) | `50,206 / 51,027 tok/s` (ABA `50.5K / 51.2K`) | `49,358 / 50,068 tok/s` | **`+5.7% / +5.8%`** (**`18.0K/GPU`**!) |
| **Prefill 64K (Client / Srv, Cool / Warm)** | **`52,849 / 53,502`** (`51,644 / 52,246` warm, `1.24s`, N=6) | `47,181 / 49,595 tok/s` (ABA `50.1K / 50.6K`) | `48,176 / 48,648 tok/s` | **`+7.9%` srv** (`+5.7%` vs W21 ABA!) |
| **Prefill 128K (Client / Srv, Cool / Warm)** | **`51,740 / 52,691`** (`49,988 / 51,566` warm, `2.53s`, N=4) | `49,587 / 50,158 tok/s` (ABA `49.8K / 50.3K`) | `49,910 / 50,316 tok/s` | **`+4.3% / +5.1%`** (`+2.53K` srv!) |
| **Prefill 256K (Client / Srv, Cool / Warm)** | **`51,468 / 51,931`** (`50,497 / 50,951` warm, `5.09s`, N=2) | `48,044 / 49,053 tok/s` (`5.46s`, N=2) | `48,175 / 48,507 tok/s` | **`+7.1% / +5.9%`** (`+2.88K` srv!) |
| **Prefill 512K (Client / Srv, Cool / Warm)** | **`49,505 / 49,941`** (`48,733 / 49,162` warm, `10.59s`, N=1) | `47,287 / 47,734 tok/s` (`11.09s`, N=1) | `46,181 / 46,482 tok/s` | **`+4.7% / +4.6%`** (`+2.21K` srv; **`+3.46K` vs W19**!) |
| **Decode 32K `C1`** | **`387.1 tok/s`** (**`172.26 v/s` = `5.796 ms/g`!** `alen=2.25`) | `418.1` (`158.1 v/s`; W21.1 `171.4 v/s` = `5.83 ms/g`) | `384.3` (`169.7 v/s`) | **Fastest `C1` step (`5.796 ms/g`)** |
| **Decode 32K `C4 / C6 / C8`** | **`919.4 / 1,121.9 / 1,251.1 tok/s`** (`9.692 / 11.739 / 13.232 ms/g`) | `915.3 / 1,096.0 / 1,250.0` (`9.80 / 11.30 / 13.48 ms/g`) | `878.7 / 1,115.1 / 1,263.1` | **`+2.4% C6`**, `-248 µs/g` at `C8` |
| **Decode 32K `C12 / C16`** | **`1,590.2 / 1,753.4 tok/s`** (`15.962 / 18.581 ms/g`; soak `8K` **`1,775.2`**, `32K A0.85` **`1,765.7`**) | `1,552.6 / 1,735.4` (soak `32K` `1,742.9`, `8K` `1,779.0`) | `1,548.7 / 1,754.5` | **`+37.6 tok/s` (+2.4%) `C12`**, **`+18.0 tok/s` `C16`** |
| **Decode 128K `C1 / C4 / C6`** | **`374.5 / 912.4 / 1,100.2 tok/s`** (**`5.982 / 9.370 / 10.652 ms/g`**!) | `381.4 / 876.7 / 1,072.1` (`6.28 / 9.81 / 11.39 ms/g`) | `424.2 / 884.3 / 1,091.5` | **Sub-`6 ms` @ `128K C1` (`-298 µs/g`)**, **`+4.1% C4` (`-440 µs/g`)**, **`+2.6% C6` (`-738 µs/g`)** |
| **Decode 128K `C8 / C12 / C16`** | **`1,251.7 / 1,498.1 / 1,721.4 tok/s`** (`13.446 / 16.507 / 19.388 ms/g`) | `1,248.6 / 1,516.0 / 1,697.6` (soak `1,703.5`) | `1,269.2` / *(OOM)* / *(OOM)* | **`+23.8 tok/s` (+1.4%) `128K C16`** |
| **Real-World Coding (`tetristest.py`)** | **`623.41 / 625.96 avg`** (**`MAX 800.83 / 809.03 tok/s`**) | `621.4 / 613.4` (`MAX 804.2 / 797.0`) | `623.9 / 625.3` (`MAX 807.8`) | Pure MTP5, `42.1K` / `37.9K` tok full completions |
| **4×2048 Greedy Coding (`temp=0`, `w6`)** | **`526.0 tok/s` mean (`6.724 ms/rd`)** (`py_cuda 622.1`, `tetris 520.1`, `rust 491.3`, `cpp 470.4`) | `483.1 tok/s` (`6.648 ms/rd`; W22B.1 `7.087 ms/rd`) | `491.1 tok/s` (`6.619 ms/rd`) | **`+42.9 tok/s` (+8.9%!)** vs W21.1 (`-363 µs/rd` vs W22B.1) |
| **5×2K Tetris Coding Peak** | **`536.2` median / `535.9` mean / `586.1` max** (`0` CJK) | `592.0` med / `622.3` max (`0` CJK) | — | `5/5` clean runs, `0` CJK |

### 2. NVMe Disk-Backed Engram Mode (`ENGRAM_RAM=0`, `#566 + #70` Lookahead Prefetch ON, `4 GiB` Cache)

- **Boot Time:** **`29.16s`** ready (`Load weights 24.3s`, `Prepare kernels 0.5s`, `Prepare execution 0.7s`, `Prepare embedding tables disk 0.1s`) vs **`41.22s`** in RAM mode (`serve_disk_prefetch_on.log` / `serve_ram.log`).
- **Cold Prefill (`ldb_disk_prefetch_on.log`, `450 W PL`, `2` prefetch workers, Client / Server GPU):**
  - `64K` (`65,534` tok, `1.30s`, N=6): **`50,344` / `50,842 tok/s`** (**`+3.54K tok/s` / `+7.5%`** vs Wave 21.1's `46,840 / 47,297`!)
  - `128K` (`131,070` tok, `2.62s`, N=3): **`50,101` / `50,530 tok/s`** (**`+3.47K tok/s` / `+7.4%`** vs Wave 21.1's `46,560 / 47,059`!)
  - Active prefetch verified: `rows_loaded = 3,424`, `errors = 0`, `0` Xids.

---

## What Changed Since `2026-12-01` (Waves 22A → 22B → 23 v4 `kv512`)

Every Wave 23 feature was individually microbenchmarked and parity-gated on real SM120 silicon — **only measurable SM120 winners are enabled by default**, while neutral or slower experiments (`BRRR_R2_FUSE2=0`, `MOE_ASYM_CSF=0`, `B12X_MHC_PREFILL_FUSE_PROJ=0`, `B12X_MLA_PREFILL_SWA32_PIPE=0`, `B12X_W4A8_HOIST_SHIFTS=0`, `A16_QB=0`) remain cleanly gated OFF.

### 1. Critical Correctness, Stability & Upstream Syncs (`U1–U4`, `S1–S4`)
- **P0 SM120 PDL Side-Effect Fix (`flashinfer@ab5a82e7`, `#176`):** Sets `has_side_effects=True` on `_ld_global_cs_v4_u32` in `norm/mhc/_fused_tf32.py` (preventing LLVM/PTXAS hoisting under `B12X_MHC_PDL=1`), adds `_has_cross_chunk_overlap` guard in `norm/mhc/_impl.py`, and keys `use_pdl` in `comm/pcie/_oneshot_cute.py`.
- **Fenced TMA/Async Pipelines & AST Fingerprinting (`flashinfer@00a8fc5d`, `abaaf09a`, `ee6f765b`, `990d81a6`):** Ports `flashinfer#200` fenced TMA/async pipelines across 9 kernel families (verified by `test_tma_pipeline_sass.py`), `#198` wide-tile MTP prefill, `#175` + `#200` MLA WAR fences, `#199` AST `TuningContract.source_fingerprint` + MoE scale-flag gating, and all-warp SM120 PCIe coherence on `oneshot remote_push_simple` and `tp2_remote_push_simple` (`S3`).
- **PCIe Collective Fence Cleanup (`flashinfer@ab5a82e7`, `C1`):** Removes duplicate/triple leader-thread `membar.sys`/`fence.sc.sys` after `sync_threads()` and downgrades producer all-warp `membar.sys -> fence.acq_rel.sys` + `st.release.sys` while preserving all-warp release, all-warp `fence.acquire.sys`, and `.relaxed.sys` payload ops — verified across `200,000`-iter DCP soak (`400,000` push+pull gathers, `0` errors), `5,000`-iter `twoshot_bf16_pull` (`0` mismatches), and `27,427`-graph live `C=16` soak (`0` divergences).
- **Upstream `hyperflare-inference` & `hyperflare-recipes` Ports (`flare-core@77e58539`, `recipes@841e7e65`):**
  - **Helios (`#660`, `#661`, `#663`, `#665`, `#667`, `#655` delta, `#677`, `#681`):** Cohort-mean coalescing horizon (`#681`), burst decode gap fix compatible with `SKIP_SUFFIX=18432` (`#661`), scan-resistant dual-turnover prefix cache eviction (`#665`), budgeted interior conversation-anchor splits with DS41 thinking-turn preservation (`#660` + `3c019d03`), first-output waiting-age credit under `balanced` (`#663`), `snapshot_discovery` lifecycle cleanup (`#655` delta), Chat Completions `reasoning_content`/`thinking`/`reasoning` aliases & `reasoning_effort` + literal closing tool tags inside non-JSON tagged arguments (`#677`), and Unix `flock(LOCK_UN)` Drop (`#667`).
  - **Ignition (`#668`, `#642` delta, `#658`):** Hashes execution-relevant `B12X_*` env vars in `ForwardCache` SHA-256 identity with atomic `.bin` writes and corrupt-entry recovery (`#668`), unifies AST exact-identifier `_source_kernel_refs` (`#642` delta), and marks `DeviceRequestState.vocab_ids` via `record_numeric_tensor` (`#658`).
  - **Recipes (`#131`):** `tl.max(..., propagate_nan=tl.PropagateNan.ALL)` in `draft_sampling.py` and `config.context <= max_position_embeddings` guard in `deepseek41/bootstrap.py`.

### 2. VRAM Engineering: `+224,896` More Live KV Tokens (`2.60M` KV / `616` Snaps) at `HOT=384`
- **Core Fixed Mappings Cut `-22 MiB/rank` (`94,414 → 94,392 MiB` × 3, `0.00 MiB` Rank Asymmetry):**
  - **Inductor `pool0` Compaction & Capture cuBLAS Trim (`flare-core@4c7425f3`, `e8fa60b3`):** Compacts flat `pool0` and clears warmup side-stream cuBLAS workspaces before first capture (`-64 MiB` peak).
  - **Fused MXFP8 Inv-RoPE MLA → `wo_projection` (`flashinfer@ce65067d`, `recipes@7769f333`):** Omits the unused `192 MiB` BF16 MLA output buffer from fused MXFP8 MLA scratch (`MLA_FUSE_MXFP8_WO=1`).
  - **Zero-Copy DMA Scratch Views (`flashinfer@d8fba472`, `recipes@841e7e65`, `P5`):** Unpacks `q_b`, `wo_a`, and `wo_b` directly from `b12x` PCIe DMA scratch views (`WG_SCRATCH_VIEWS=1`), reclaiming `46.4 MiB` `pool0` and eliminating `2,700` `CopyLaunch`es per prefill.
  - **30 MiB `lookup_local` Liveness Fix (`recipes@7cacb9db`) & BRRR Forward-Local Pool Scratch (`recipes@6b118451`, `84b41794`):** Moves `16 MiB` BRRR scratch into forward-local `pool0` (`BRRR_POOL_SCRATCH=1`) and shrinks SM `Oneshot` collective `320 → 128` tokens (`COMPACT_ONESHOT=1`), reducing `PeerStorage.owned` from `104 → 96 MiB` even after adding `kv512`'s `+6 MiB` `small_ipc` KV DMA channel!
  - **Tightened Lazy Graph LRU (`flare-core@74270b26`, `881613fc`):** Eager largest `terminal_prefill`, hot-only lazy speculative graphs with separate `6`-slot LRU (`19` prefill [3 cached] + `54` spec [6 cached]), and tightened per-slot reserve (`22 → 13 MiB/slot`), cutting lazy reserve from `66 MiB` → **`55 MiB`**.

### 3. Prefill Breakthrough (`54.0K` 32K · `53.5K` 64K · `52.7K` 128K · `49.9K` 512K · `50.8K` Disk!)
- **Wave 23 P6 `kv512` Mode (`recipes@406c7c51`):** Allocates a dedicated `512`-col AG-only KV DMA channel (`ds41-kv-p2p`) packed into `small_ipc` (`+6 MiB` net; `DEFER_CR_MLP1=kv512`) so `kv_gather_0/1` overlaps with `q_b` and `cr_mlp_1` without contending on `prefill_collective`, while finishing `cr_mlp_1` before `MLA(Half A)` for zero MLA `pool0` bump.
- **Single-Pass Dual-Half Engram Streaming & Chunk Tuning (`recipes@6b118451`, `bb56518f`, `841e7e65`):** Streams `(ga, gb)` through 1 packed double-buffered AG behind `DenseGemmKernel` (`ENGRAM_PROJ_STREAM_DUAL=1`, `ENGRAM_PREFILL_CHUNK_ROWS=3072`), sharing declaration examples across buckets (`-425 MiB` export peak).
- **SM120 Prefill Regression Recovery & Kernel Wins (`flashinfer@09850ce9`, `8c41af21`, `d87129b3`, `recipes@dd4e472e`):**
  - Disables `B12X_MHC_PREFILL_FUSE_PROJ=0` (`P1`), `B12X_MLA_PREFILL_SWA32_PIPE=0` (`P2`), and `B12X_W4A8_HOIST_SHIFTS=0` (`P3`) where SM120 silicon gates proved regressions, while keeping **warp-coalesced 16B MXFP8 inv-RoPE scale stores** (`P2`), **Triton route planner at `M >= 4096`** (`B12X_MOE_ALLOW_TRITON_PLANNER_LARGE_M=1`, `-3.90 ms/40L` on `18K`), **`B12X_PCIE_DMA_COPY_MAX_GRID=128`** + `_Add3Launch` gridX cap `64 → 188`, **`ASYM_WOB_PHASED=1`**, guarded `_vision_inject_kernel`, and persistent `.cs` host embedding (`HOST_EMBED_MAX_CTAS=128`).

### 4. Decode, `BRRR::layer_kernel` & Attention Upgrades (`5.796 ms/g` C1 · `526.0 tok/s` 4×2K Greedy!)
- **BRRR Wave 23 Track 1 (`B1–B7`, `recipes@e6a4b7bd`, `2876192a`):**
  - **Wave-aligned non-monotonic `r1_parts_for_n()` (`B1`, `BRRR_R1_WAVE_POLICY=1`):** Fixes the Wave 22A `M=6` cliff (`-188 to -229 µs/40L` on 3-GPU BRRR microbench!).
  - **Relaxed GPU spin-poll + `56 B` `r1d_seen` bitmask (`B2`, `BRRR_RELAXED_SPIN=1`):** Eliminates `38×` `CCTL.IVALL` inside `SPIN_NS=0` spin loops with single acquire on exit (plus SM120 `wait_r1d` race fix `2876192a`).
  - **Producer-prefetched `csf_gdesc()` (`B3`, `BRRR_PREFETCH_GDESC=1`), wide-pass `J_R1` staging (`B4`, `BRRR_R1_WIDEPASS=1`), decoupled `C_RS` from 1-CTA `J_MIX` (`B6`, `BRRR_FAST_CRS=1`), and ring-rotated peer push `(rank+1)%3,(rank+2)%3` (`B7`, `BRRR_RING_PUSH=1`)**, with `BRRR_R2_FUSE2=0` (`B5` gated OFF after SM120 A/B showed `no B5` faster across `M=4..64`), plus Wave 22B fused `PostYNorm+MXFP8` (`BRRR_FUSE_POST_NORM=1` up to `M=2`). Strict SM120 limits maintained: `REG:168, STACK:16 B, LOCAL:0 B, SYS_FENCE=0`.
- **DenseGemm, LM Head, H24, mHC, Markov & Engram Side-Stream (`U2`, `D1–D8`, `D2-A..D`):**
  - **Upstream `#187` `tk=128` 2-stage TMA BF16 prefill tiles (`flashinfer@ab5a82e7`):** Raced alongside `torch` for `M >= 24, N >= 8192` (`lm_head`).
  - **Fixed `evict_first=False` L2 thrashing (`D2-A`) & `qkv_a` `split_k=5` scratch fix (`D2-B`, `flashinfer@c27f3a30`, `784435d1`):** `QKVA_TILE_M=32`, auto `split_k=5` (`M <= 48`) / `4` (`M > 48`), `QB_TILE_N=128`.
  - **Low-priority Engram stream + `after_q_b` deferral (`D2-D`, `ENGRAM_LOW_PRIO=1`):** Eliminates L0/L12 side-stream starvation on decode.
  - **Wave 22A/22B Decode Wins:** 2D vectorized `_score_tiles_markov_batched` (`8×` fewer static barriers `465 → 58`, `0 B` stack), NVFP4 A16 `(128, 128)` tile & Draft LM Head weight-reload fix (`a9133dfa`), `H24` fused sink-merge (`H24_FUSED_MERGE=1`), single-launch `ReadOnlyFnFusedM18` + `DEFER_MHC_JOIN_MAX_M=18` (`D8`), and `ClusterMhcPostYNorm` split-lagged cluster cap (`D3`).

---

## Qualification Summary

All lossless correctness, cold-boot/idle WARMIND 1.3 DUO, long-context, dense-number exact-recall, concurrent multi-query, vision, API/HTTP hardening, disk-lookahead, and extended `C=16` coherence soak gates **PASSED** on **`gb202-tp3-202612022154`** (`v0.5.0-tp3-20261202` binary SHA-256 `cc7af79478c1...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **Cold-Boot & >35s (`37s`) Idle WARMIND 1.3 DUO (`verify.py --expect-duo`):** **PASS** with **zero warmups** (cold boot `hit=3057`, `37s` idle `hit=3059`, post-qual `hit=3058`).
- **All-Bucket Cold Prefill Probe (`15/15`):** **PASS** (`b128` through `b18432` incl. `b8448` + multi-chunk `42,037` tok @ `49,641.5 tok/s`; `FD delta=0`).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** pre-soak (`1,706` tok) and post-`473s` heat-soak (`1,644` tok), `0` retries, `0` skipped.
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** — `192` positions: **top-1 agree `0.979`** (up from `0.951` in Wave 21.1!), **`0` missing from prefill top-5**, median `|dlogprob| = 0.0025`.
- **6-Case Long-Context NIAH (up to `253K`) & 4× Concurrent `95K` MQ-NIAH:** **PASS** — **`6/6` verbatim** (incl. `ALPHA-6123` @ `253,187` actual prompt tok) + **`4/4` concurrent `95K` MQ-NIAH in `7.5s`**.
- **Dense-Number Exact-Recall Sentinel (`402/402`):** **PASS** — Cold `29,131` tok: **`72/72`**, Cached Turn-2: **`10/10`**, Concurrent `C=16`: **`320/320`** (`16/16` slots × `20/20`) verbatim.
- **Extended Live-Config `C=16` Coherence Soak (`27,427` verification graphs):** **PASS** — **`0` divergences, `0` panics, `0` new NVRM Xids (`422 == 422`)** across Fix-1 `B64_A0.85` (`4,382` graphs), `ALPHA=1.0` (`8K` 60s `1,775.2`, `32K` 240s `1,733.6`, `128K` 90s `1,685.2 tok/s` = `18,697` graphs), and `B64_A0.85` (`32K` 45s `1,765.7`, `128K` 45s `1,691.4 tok/s` = `4,348` graphs).
- **Per-Slot Conservation (`16/16`, `6631 == 6631`), NVML FD Check (`delta=0..1`), Vision (`5/5`), `#505/#619/#626/#638`, HTTP Hardening (`3/3`), Disk Lookahead (`rows_loaded=3,424`, `0` errors, `50.8K / 50.5K`), & Thermal Soak (`473s`, `0.0%` throttle, `0` new Xids):** **ALL PASS**.
- **Clean-Checkout Patches & Tarball Hygiene:** **PASS** — `b12x-tp3-20261202.patch` (`4.6M`) & `hyperflare-recipes-tp3-20261202.patch` (`5.6M`) pass `git apply --check` on fresh upstream `0d48af53` & `39c157a4`; `flare-linux-amd64.tgz` built via upstream `packaging/archive.py`.

---

## Host & Capacity Tuning Notes

- **`HOT=384` Default vs Lower `HOT` for Higher Multi-Tenant KV (see [EXPORT.md](EXPORT.md#5a-tuning-hot-or-prefill-chunk-size-for-even-more-kv-capacity)):**
  - **`HOT=384`, `PREFILL=18432`, `DEFER_CR_MLP1=kv512` (Wave 23 v4 default, `2,599,552` KV tokens / `616` snaps):** All `15,360 / 15,360` experts resident in VRAM (`0` parked), fits **`16× 128K` unique contexts simultaneously** (`2.05M <= 2.60M`) or `2× 1M` with generous headroom.
  - **Need even more KV?** Lowering `HOT` frees **`~+127K` KV tokens per `-1` expert** (`HOT=375` → `~3.7M` KV; `HOT=365` → `~5.0M` KV; `HOT=355` → `~6.2M` KV; `export.sh` automatically switches on `GLOBAL_HOT_BUDGET=1`, `PARK=20-39`, and `BRRR_PARKED_HOT_R1P=2` whenever `HOT < 384`).
- **Power Limit & System Hygiene:** Tested at **450 W PL** (`persistence mode on`, `ECC off`, `PCIe ACS OFF`, unlocked memory clocks — do **not** lock `-lmc` under a power limit). Keep idle GPU VRAM usage minimal when exporting `HOT=384`.
- **AMD Zen 4/5 `MONITORX`/`MWAITX`, Disk Mode, PCIe `RO`, & Linux `< 6.7`:** Same clean auto-detection and flags as `2026-12-01`; `serve.sh` defaults to `STACK_LIMIT=32` and `HEADROOM_MIB=16` (`largest kernel stack 32 B`), `ENGRAM_RAM=1|layer1|0`, and `#566/#70` disk lookahead prefetch (`ENGRAM_PREFETCH=1`).

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO gateway/kernel:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
