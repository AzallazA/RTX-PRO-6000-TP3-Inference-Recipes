# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261204 (Wave 27 v2)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.5.0+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261202](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261202/README.md) (`v0.5.0-tp3-20261202`, Wave 23 v4) and consolidates **four full engineering waves (Waves 24, 25, 26, and 27 v2)** across all three repositories — keeping **All-Resident `HOT=384` (`15,360 / 15,360` experts in VRAM, zero host-parked experts!)** as the default build while cutting `pool0` below `900 MiB` (**`896.00 MiB`**, `-82 MiB` vs Wave 23 via `0.03 MiB`-slack strip-packing!), shrinking core fixed mappings by **`-70 MiB/rank`** (`94,322.00 MiB` × 3, **`0.00 MiB` asymmetry**), expanding live KV capacity to **`2,665,088` KV tokens (`6.8 GiB`) / `630` shared snapshot slots** (`+65,536` KV / `+14` snaps vs Wave 23 — even while tripling the lazy spec graph cache `6 → 20` slots and prefill cache `3 → 4` slots!), pushing cold prefill to **`55.4K tok/s` at `450 W`** (`18.5K/GPU` at `32K`; `54.3K` at `128K`; `54.0K` at `256K`; `51.9K` at `512K`; `51.3K` server in NVMe disk-backed Engram mode) and **`63.8K tok/s` at `600 W`** (`21.3K/GPU` at `128K`; **`60.8K tok/s` even at `512K` in `8.70s`!**), cutting `C=1` decode to **`5.430 ms/g` (`183.8 v/s` @ `32K`, `5.638 ms/g` @ `128K`)**, breaking **`1,850 tok/s` sustained `32K C=16`** and **`1,800 tok/s` `128K C=16`** (`+78..+97 tok/s` vs Wave 23), and lifting **Tetris coding to `650.6 / 665.8` avg (`MAX 840.6 tok/s`)** and **`4×2048` greedy step latency to `6.085 ms/rd` (`-639 µs/rd` vs Wave 23!)** — 100% lossless!

- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.5.0-tp3-20261204](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261204) (`177a114a`, branch `tp3-20261204`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261204](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261204) (`d8e76093`, branch `b12x-tp3-20261204`) — or apply [tp3-patches/b12x-tp3-20261204.patch](tp3-patches/b12x-tp3-20261204.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261204.patch](tp3-patches/hyperflare-recipes-tp3-20261204.patch) (`241a72a2`)

**Default package (`gb202-tp3-202612042336`) includes WARMIND 1.3 DUO steering** exposed via upstream **`#505` `core_parameters.steering_scale`** (`steering_scale=0` by default = bit-exact `uint16` unsteered bypass in the single-launch Triton kernel and BRRR fused kernel at `REG:168`, **`STACK:0 B`**, `LOCAL:0 B`, `SYS_FENCE=0`, `CUDA stack limit 32 B`).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, `MAXC=16`, `HOT=384` default all-resident, `PREFILL=18432`, `SKIP_SUFFIX=6144,8448,9216,12288,15360,18432`, `DEFER_CR_MLP1=512`, `DEFER_CR_MLP1_ZERO_COPY=1`, `WOB_DOUBLE_BUF=1`, `ASYM_WG_DMA=1`, `B12X_PCIE_DMA_AG_PHASE_LOCK=1`, `B12X_PCIE_BF16_TWOSHOT_TP3=1`, `B12X_DSA_MQ_MERGE_SPLIT=1`, BRRR `w27_clean_lag6`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

### 1. Wave 27 v2 (`HOT=384`) vs Wave 23 v4 (`tp3-20261202`) & Wave 21.1 (`tp3-20261201`, 450 W PL)

| Metric (450 W PL) | Wave 27 v2 Default `HOT=384` (`2336`) | Wave 23 v4 `HOT=384` (`2154`) | Wave 21.1 `HOT=384` (`0001`) | Gain vs Wave 23 v4 |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | **`2,665,088` tok** (`630` snaps, `6.8 GiB`) | `2,599,552` tok (`616` snaps, `6.6 GiB`) | `2,374,656` tok (`564` snaps) | **`+65,536` KV** & **`+14` snaps** *(even w/ 4 pf + 20 spec cache!)* |
| **Resident Experts (L0–39)** | **`15,360 / 15,360` (`100%` VRAM, 0 parked!)** | `15,360 / 15,360` (`100%`, 0 parked) | `15,360 / 15,360` (`100%`) | Zero host-parked experts; `92.35 GiB/GPU` loaded |
| **`pool0` / Core Fixed / Symmetry** | **`896.00 MiB` / `94,322 MiB` × 3 / `0.00 MiB`** | `978.00 MiB` / `94,392 MiB` × 3 / `0.00 MiB` | `984.00 MiB` / `94,414 MiB` × 3 | **`-82 MiB` `pool0` (`0.03 MiB` slack!)**, **`-70 MiB/rank` fixed** |
| **Disposable / Lazy LRU / Stack** | **`0.55 MiB`** / `4 pf + 20 spec` (`77 MiB`) / **`32 B`** (BRRR **`0 B`**) | `2.67 MiB` / `3 pf + 6 spec` (`55 MiB`) / `32 B` (BRRR `16 B`) | `3 pf + 6 spec` (`66 MiB`) / `32 B` | **`-2.12 MiB` Disposable**, **`3.3×` spec cache**, **`0 B` BRRR stack** |
| **Prefill 8K (Client / Srv)** | **`43,737 / 45,597`** (`0.19s`, N=11) | `41,663 / 43,150` (`0.20s`, N=11) | `39,903 / 41,271` | **`+2,074 / +2,447 tok/s` (+5.7% srv!)** |
| **Prefill 32K (Client / Srv, Cool / Cert)** | **`54,436 / 55,404`** (`53,982 / 54,923` cert, `0.60s`, N=8) | `53,068 / 54,006` (`52,064 / 52,934` warm) | `50,206 / 51,027` | **`+1,368 / +1,398 tok/s` (`18.5K/GPU`!)** |
| **Prefill 64K (Client / Srv)** | **`53,764 / 54,391`** (`1.22s`, N=6) | `52,849 / 53,502` (`51,644 / 52,246` warm) | `47,181 / 49,595` | **`+915 / +889 tok/s`** (`+2.89K` client vs W26!) |
| **Prefill 128K (Client / Srv, Cool / Cert)** | **`53,689 / 54,312`** (`52,978 / 53,622` cert, `2.44s`, N=4) | `51,740 / 52,691` (`49,988 / 51,566` warm) | `49,587 / 50,158` | **`+1,949 / +1,621 tok/s` (+3.1% srv!)** |
| **Prefill 256K (Client / Srv, Cool / Cert)** | **`53,430 / 54,004`** (`52,343 / 52,909` cert, `4.91s`, N=2) | `51,468 / 51,931` (`50,497 / 50,951` warm) | `48,044 / 49,053` | **`+1,962 / +2,073 tok/s` (+4.0% srv!)** |
| **Prefill 512K (Client / Srv, Cool / Cert)** | **`51,588 / 51,915`** (`50,471 / 50,943` cert, `10.16s`, N=1) | `49,505 / 49,941` (`48,733 / 49,162` warm) | `47,287 / 47,734` | **`+2,083 / +1,974 tok/s` (+4.0% srv!)** |
| **Decode 32K `C1`** | **`385.2–403.2 tok/s`** (**`183.84 v/s` = `5.430 ms/g`!**) | `387.1` (`172.26 v/s` = `5.796 ms/g`) | `418.1` (`5.83 ms/g`) | **`-366 µs/g` (-6.3% step latency!)** |
| **Decode 32K `C4 / C6 / C8`** | **`926.5–977.4 / 1,143.2 / 1,347.3–1,357.2`** (`8.926 / 10.933 / 12.558 ms/g`) | `919.4 / 1,121.9 / 1,251.1` (`9.692 / 11.739 / 13.232 ms/g`) | `915.3 / 1,096.0 / 1,250.0` | **`-766 / -806 / -674 µs/g`**, **`+96.2 tok/s` (+7.7%) `C8`!** |
| **Decode 32K `C12 / C16`** | **`1,622.7 / 1,835.9–1,846.1`** (soak **`1,850.8`**, `15.279 / 17.815 ms/g`) | `1,590.2 / 1,753.4` (`15.962 / 18.581 ms/g`) | `1,552.6 / 1,735.4` | **`+32.5` `C12`**, **`+82.5..+97.4 tok/s` (+5.6%) `C16`!** |
| **Decode 128K `C1 / C4 / C6`** | **`417.4–422.1 / 902.6–963.2 / 1,144.7`** (**`5.638 / 9.150 / 10.636 ms/g`**!) | `374.5 / 912.4 / 1,100.2` (`5.982 / 9.370 / 10.652 ms/g`) | `381.4 / 876.7 / 1,072.1` | **`-344 µs/g` (`+42.9` `C1`)**, **`+44.5 tok/s` `C6`** |
| **Decode 128K `C8 / C12 / C16`** | **`1,332.9 / 1,610.1 / 1,799.8`** (`13.034 / 15.390 / 17.550 ms/g`; soak `1,785.3–1,789.8`) | `1,251.7 / 1,498.1 / 1,721.4` (`13.446 / 16.507 / 19.388 ms/g`) | `1,248.6 / 1,516.0 / 1,697.6` | **`+81.2` `C8`**, **`+112.0` (+7.5%) `C12`**, **`+78.4` (`-1.84 ms/g`!) `C16`** |
| **Real-World Coding (`tetristest.py`)** | **`650.55 / 665.84 avg`** (**`MAX 839.41 / 840.61 tok/s`**) | `623.41 / 625.96` (`MAX 800.83 / 809.03`) | `621.4 / 613.4` (`MAX 804.2`) | **`+27..+40 tok/s` avg**, **`+32..+39` MAX!** |
| **4×2048 Greedy Coding (`temp=0`, `w6`)** | **`520.3 tok/s` mean (`6.085 ms/rd`!)** (`py_cuda 636.7`, `tetris 518.6`, `rust 472.9`, `cpp 453.3`) | `526.0` (`6.724 ms/rd`) | `483.1` (`6.648 ms/rd`) | **`-639 µs/rd` (-9.5% faster step latency!)** |
| **5×2K Tetris Coding Peak** | **`574.9` median / `556.9` mean / `604.6` max** (`0` CJK) | `536.2` med / `535.9` mean / `586.1` max | `592.0` med / `622.3` max | **`+38.7 tok/s` (+7.2%) median**, `0` CJK |

### 2. Full-TDP `600 W` Power Limit Cold Prefill (`llm-decode-bench v0.9.2`, `1,800 W` Total Limit)

With the exact same certified package (`gb202-tp3-202612042336`) and `HOT=384` All-Resident defaults at **`600 W PL`** (`max 1,796.3 W` total across 3 GPUs, `Tmax 73.0 °C`, `CPU Tmax 63.9 °C`, peak PCIe `82.7 / 80.8 GB/s` RX/TX):

| Context | Prompt Tokens | TTFT (s) | Client `tok/s` | Server GPU `tok/s` | Per-GPU Server `tok/s` | Gain vs `450 W` Cool | Samples (`N`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`32K`** | `32,766` | **`0.537 s`** | **`61,033`** | **`62,282`** | `20,761 / GPU` | `+12.4%` (`+6,878`) | `8` |
| **`128K`** | `131,068` | **`2.075 s`** | **`63,166`** | **`63,777`** | **`21,259 / GPU`** | **`+17.4%` (`+9,465`)** | `4` |
| **`256K`** | `262,142` | **`4.201 s`** | **`62,395`** | **`63,149`** | `21,050 / GPU` | `+16.9%` (`+9,145`) | `3` |
| **`512K`** | `524,288` | **`8.700 s`** | **`60,261`** | **`60,825`** | **`20,275 / GPU`** | **`+17.2%` (`+8,910`)** | `2` |

### 3. NVMe Disk-Backed Engram Mode (`ENGRAM_RAM=0`, `#566 + #70` Lookahead Prefetch ON, `4 GiB` Cache)

- **Boot Time:** **`29.17s`** ready (`Load weights 24.3s`, `Prepare kernels 0.5s`, `Prepare execution 0.9s`, `Prepare embedding tables disk 0.1s`) vs **`44.24s`** in RAM mode (`serve_disk_prefetch_on.log` / `serve_ram.log`).
- **Cold Prefill (`ldb_disk_prefetch_on.log`, `450 W PL`, `2` prefetch workers, Client / Server GPU):**
  - `64K` (`65,534` tok, `1.29s`, N=6): **`50,765` / `51,312 tok/s`** (`+470` srv vs Wave 23!)
  - `128K` (`131,070` tok, `2.63s`, N=3): **`49,823` / `50,853 tok/s`** (`+323` srv vs Wave 23!)
  - Active prefetch verified: `rows_loaded = 3,424`, `errors = 0`, `0` Xids.

---

## What Changed Since `2026-12-02` (Waves 24 → 25 → 26 → 27 v2)

Every Wave 24–27 feature was microbenchmarked, `nsys`-profiled, and parity-gated on real SM120 silicon — **only 100% lossless SM120 winners are enabled by default**, with zero FP8/INT8 wire compression, zero single-pass TF32, zero FP8 PV, `BRRR_E2M1_NOMASK=0`, and zero THP (`MADV_HUGEPAGE`).

### 1. Upstream Stability, Safety & Runtime Syncs (`flare-core@177a114a`, `flashinfer@d8e76093`, `recipes@241a72a2`)
- **Upstream `hyperflare-inference` Ports (Waves 24–27):**
  - **`#727` (`8e606a99`):** PCIe `CopyEngineGate` peer-access gating (`#722` deadlock fix), 3-phase teardown UAF fix, and rank wedge watchdog.
  - **`#728` + v2 (`484a5a88`, `177a114a`):** Export reachability diagnostics, native `.cu`/`.cuh` `ForwardCache` hashing, owned warmup pools, and Wave 27 v2 fix seeding aux-stream cuBLAS workspaces into `warmup_pool` when `trim_cublas` is active (`-20/-20/-40 MiB` `graph_pool` & `0.00 MiB` rank asymmetry!).
  - **`#729` (`f1720d60`):** Live KV preservation across `</think>` grammar transitions, KV codec batching/locking, and `Mixed` cost stratification.
  - **Waves 24–26 Syncs:** `#673`, `#674` (GPU snapshot packing `#451`, pressure eviction, prefill-delta pricing, `O_DIRECT` v4), `#683`, `#684` (1-launch `row_independent_rng` `PreparedSampling`), `#685` (stream DeepSeek DSML tool-call arguments), `#688`, `#689` (typed `Error::Admission` + `x-request-id`), `#690`, **`#691` (`continuous_usage_stats` `cached_tokens`, `98/98` verified)**, **`#692` (`RequestOutcome` metrics)**, `#693` (`CurveCache` batch-alpha), `#696` (selective parallel Engram load w/ retained `mprotect` + `F_SEAL_FUTURE_WRITE`, **zero THP**), `#697`, `#705`, `#708`, `#709` (lossless `ZKV1`/`GKV1` KV offload compression & 3-way Green Contexts), and `#716`.
- **Upstream `flashinfer` & `hyperflare-recipes` Ports:** `flashinfer` `#205`/`#207` (sliding-window V-register `0*NaN` masking), `#208` (`row_independent_rng`), `#211` (`bf16_gemv`), `#212`/`#223`/`#224` (safety & CUTLASS 4.9 guards), plus `hyperflare-recipes` `#136`/`#139`/`#144`/`#147` and TP2 unification (`5ca7f099` Layer-13 collective deadlock fix).

### 2. VRAM Compaction: Sub-`900 MiB` `pool0` (`896 MiB`), `-70 MiB/rank` Fixed, & `+65.5K` More KV
- **Multi-Threshold Hole-Free Strip-Packing (`flare-core@68d58222`, `faec4e32`, `FC27-1`):** Carries the winning Stage-0 floor-pin threshold into Stage-1 and Stage-2 compaction in `memory_planning.py`, compacting `pool0` from `978 → 896.00 MiB` (`-82 MiB`, **`0.03 MiB` packing slack!**) — the first sub-900 MiB `PREFILL=18432` package.
- **Zero-Asymmetry Aux cuBLAS Trim (`flare-core@177a114a`) & Compact Disposable Storage (`recipes@a5289cfe`, `FC27-4`):** Keeps all 3 ranks identically at `94,322.00 MiB` core fixed (`-70 MiB/rank` vs Wave 23, `0.00 MiB` asymmetry) and caps persistent DSA `merge_state` to `<= 16` rows, cutting `Disposable` from `2.67 → 0.55 MiB` (`560.5 KiB`).
- **Expanded Lazy Graph Cache (`flare-core@d794ceef`, `ff1d04c1`, `72bfd542`, `FC27-3`):** Pins largest `prefill18432` eager and expands lazy LRU caches from `3` prefill / `6` spec (`55 MiB`) → **`4` prefill / `20` spec (`77 MiB`, `FLARE_LAZY_ASYNC_DESTROY=0`)** while still adding **`+65,536` net live KV tokens** (`2,665,088` tok / `630` snaps)!

### 3. Prefill & PCIe P2P DMA Breakthrough (`55.4K` 32K · `54.3K` 128K · `54.0K` 256K · `51.9K` 512K!)
- **RX-Incast Phase-Locked TP3 AllGather (`flashinfer@13aeeddc`, `PF27-2`):** Eliminates PCIe Gen5 RX-incast collisions across all 3 ranks (`B12X_PCIE_DMA_AG_PHASE_LOCK=1`, `RS_PHASE_LOCK=0`), verified in `nsys` SQLite at **`-58.8 ms` GPU 0 / `-60.0 ms` GPU 2** on `128K`!
- **Zero-Copy `piece_slice` Paced `cr_mlp_1` (`flare-core@b0c54507`, `flashinfer@13aeeddc`, `recipes@8f80c57b`, `PF27-4`):** Replaces `_split_reduce_scatter_halves` (`135 → 0` calls on `128K`!) with zero-copy `piece_slice=(0,2)/(1,2)` views on `PreparedReduceScatter`.
- **Direct-to-AllToAll Engram Chunk Lookup & Hoisted L1 Scheduling (`recipes@b339fbed`, `241a72a2`, `FC27-2`):** Fuses `_lookup_a2a_chunk_kernel` (`0 B` stack) and hoists `eng_srcs_1` ahead of `cr_mlp_0` (`ASYM_WG_DMA=1`, `DEFER_L1_ENGRAM_LOOKUP=0`) for uncontended `~234 µs` GPU-2 reads (`-24.0 ms` vs deferred, `-70.9 ms` P2P vs symmetric) and zero `pool0` bloat, plus `WOB_DOUBLE_BUF=1` (sentinel `-2`), `engram` `use_blocks4` zero-copy (`PF27-8`), and `MAX_GATHER_THREADS 16 → 36` (`PF27-3`).
- **Scheduler Tail-Chunk Chaining & Clean Cost Model (`flare-core@ff1d04c1`, `PF27-1/7`):** Chains sampling prefill tail chunks and excludes cold graph builds from `PrefillCostModel` (fixing the `64K` client stall: `+2,885 tok/s` vs Wave 26!).
- **Waves 24–26 Prefill Foundations:** CPU DDR5 host-embedding gather + split H2D overlap (`PF-2/PF25-2`), `B12X_MLA_PREFILL_SWA32_PIPE=1`, `B12X_W4A8_P1_GROUP_N=12` + `B12X_W4A8_HOIST_SHIFTS=1`, wide-M W4A8 `max_active_clusters=None` (`gridZ=376`, `-61.9 ms` GPU-2 `nvfp4_csf_Pair`), `ENGRAM_VIEWS3_K6144=1` + `PREFETCH_BLK0=3` + `ENGRAM_FUSED_LAYOUT=1`, and `SPLIT_WO_WAIT=1` + `PACE_CR_MLP1=1`.

### 4. Decode, `BRRR::layer_kernel` & Attention Breakthrough (`5.430 ms/g` C1 · `1,850.8` 32K C16 · `1,799.8` 128K C16!)
- **BRRR Waves 24–27 Gate-1 Locked `w27_clean_lag6` (`recipes@fe6c1505`, `cb6cf598`, `76851109`, `6e534601`):**
  - Wave 27: `M_REGIME_SPLIT=1` (split Engine/PreparedBRRRTail dispatch), `DENSE_L2_REUSE=1`, `GATE_TG_INNER=1`, `NATIVE_PTR_STEP=1`, `R2_LAG_MAX=6` (`-38.3 ms` total BRRR on `C16_32K` vs Wave 26!).
  - Waves 24–26: `MAX_TS2=1`, native `QMMA.SF` E2M1, `SH2_BEFORE_R2=1`, zero-fence 2-shot W0, compensated-TF32 `OWNA_MMA=1`, `DENSE_LDSM=1` (`ldmatrix.x4`), `FAST_RCP=1`, `CANON_FRAG_DENSE=1`, `XF_PUSH_ALL=1`, `BAR_OPT=1`, `L1_XQ=1`, `ROUTE_FSQRT=1` — all within **`REG:168, STACK:0 B, LOCAL:0 B, SYS_FENCE=0`** (down from `16 B` stack in Wave 23!).
- **FlashInfer / `b12x` Decode Kernels (`flashinfer@aaa13887`, `332ee0df`, `c68da796`, `e3116fe5`, `b933c674`, `66c415d8`, `d8e76093`):**
  - **`DN27-1` (`PCIeTwoShotBF16` TP3 Engram):** Lossless two-shot BF16 for `256 KiB..4 MiB` (`-46.8 µs/L`).
  - **`DN27-2/7/8` (Draft & Target LM Heads):** NVFP4 Draft LM `(64, 128)` (`63/72 µs` vs `176 µs`), Target LM `M=17..64` tuning fix, and small-N BF16 cuBLASLt split-K block (`<= 32`).
  - **`DN27-3` v2 (`MultiQueryFusedMXFP4`):** Parallel split-merge (`17.9 → 14.3 µs`) paired with fast `O(N)` proportional CTA partition prologue (`37.0 µs` local at `C=16`), plus Waves 25–26 `B12X_DSA_HIER_PREFILTER=1`, `B12X_DSA_STRAGGLER_BALANCE=1`, `B12X_DSA_HIER_MERGE_P1_SPLITS=4`, and `H24` `C=1` `CAND_WINDOW=32 S=20` (`MLA_H24_C1_CW32=1`).
  - **`DN27-4/5/6/9`:** `MHC_POST_YNORM_CLUSTER4_MAX_M=41`, `ReadOnlyFnPartialM8` `k_steps=2`, hoisted `table_requests` + 1-warp register-shuffle `_allocate` (`0 B` SMEM/stack), `ReadbackCopyBatch` coalesced DtoH telemetry, and `0 B`-stack Markov.

---

## Qualification Summary

All lossless correctness, cold-boot/idle WARMIND 1.3 DUO, long-context, dense-number exact-recall, concurrent multi-query, vision, API/HTTP hardening, disk-lookahead, `nsys` SQLite, and extended `28,643`-graph `C=16` coherence soak gates **PASSED** on **`gb202-tp3-202612042336`** (`v0.5.0-tp3-20261204` binary SHA-256 `de1d8d97c060...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **Cold-Boot & `37s`-Idle WARMIND 1.3 DUO (`verify.py --expect-duo`):** **PASS** with **zero warmups** (`hit=3060` cold, `hit=3058` `37s` idle, `hit=3060` post-qual).
- **All-Bucket Cold Prefill Probe (`15/15`):** **PASS** (`b128` through `b18432` + multi-chunk `42,037` tok @ `51,272.4 tok/s`; `FD delta=0`).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** pre-soak (`1,753` tok) and post-`466s` heat-soak (`1,857` tok), `0` retries, `0` skipped.
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** — `163` positions (`0` cut): top-1 agree `0.957`, median `|dlogprob| = 0.0047`.
- **6-Case Long-Context NIAH (up to `253K`) & 4× Concurrent `95K` MQ-NIAH:** **PASS** — **`6/6` verbatim** (incl. `ALPHA-6123` @ `253,187` actual prompt tok) + **`4/4` concurrent `95K` MQ-NIAH in `7.4s`**.
- **Dense-Number Exact-Recall Sentinel (`402/402`):** **PASS** — Cold `29,131` tok: **`72/72`**, Cached Turn-2: **`10/10`**, Concurrent `C=16`: **`320/320`** (`16/16` slots × `20/20`) verbatim.
- **Extended Live-Config `C=16` Coherence Soak (`28,643` verification graphs):** **PASS** — **`0` divergences, `0` panics, `0` new NVRM Xids (`423 == 423`)** across `ALPHA=1.00` (`32K` **`1,850.8 tok/s`** `6,489` graphs; `128K` **`1,785.3 tok/s`** `6,074` graphs) and `ALPHA=0.85` (`32K` **`1,819.1 tok/s`** `8,119` graphs; `128K` **`1,789.8 tok/s`** `7,961` graphs).
- **Per-Slot Conservation (`16/16`, `6498 == 6498`), NVML FD Check (`delta=0..1`), Vision (`5/5`), `#505/#619/#626/#638/#691 (98/98)/#692`, HTTP Hardening (`3/3`), Disk Lookahead (`rows_loaded=3,424`, `0` errors, `51.3K / 50.9K` srv), & Thermal Soak (`466s`, `0.0%` throttle, `0` new Xids):** **ALL PASS**.
- **Clean-Checkout Patches & Tarball Hygiene:** **PASS** — `b12x-tp3-20261204.patch` (`5.0M`) & `hyperflare-recipes-tp3-20261204.patch` (`6.2M`) pass `git apply --check` on fresh upstream `0d48af53` & `39c157a4`; `flare-linux-amd64.tgz` built via upstream `packaging/archive.py`.

---

## Host & Capacity Tuning Notes

- **`HOT=384` Default vs Lower `HOT` for Higher Multi-Tenant KV (see [EXPORT.md](EXPORT.md#5a-tuning-hot-or-prefill-chunk-size-for-even-more-kv-capacity)):**
  - **`HOT=384`, `PREFILL=18432` (Wave 27 v2 default, `2,665,088` KV tokens / `630` snaps):** All `15,360 / 15,360` experts resident in VRAM (`0` parked), fits **`16× 128K` unique contexts simultaneously** (`2.05M <= 2.67M`) or `2× 1M` with generous headroom.
  - **Need even more KV?** Lowering `HOT` frees **`~+127K` KV tokens per `-1` expert** (`HOT=375` → `~3.8M` KV; `HOT=365` → `~5.1M` KV; `HOT=355` → `~6.3M` KV; `export.sh` automatically switches on `GLOBAL_HOT_BUDGET=1`, `PARK=20-39`, and `BRRR_PARKED_HOT_R1P=2` whenever `HOT < 384`).
- **Power Limit & System Hygiene:** Tested at **450 W PL** (`persistence mode on`, `ECC off`, `PCIe ACS OFF`, unlocked memory clocks — do **not** lock `-lmc` under a power limit). Keep idle GPU VRAM usage minimal when exporting `HOT=384`.
- **AMD Zen 4/5 `MONITORX`/`MWAITX`, Disk Mode, PCIe `RO`, & Linux `< 6.7`:** Same clean auto-detection and flags as `2026-12-02`; `serve.sh` defaults to `STACK_LIMIT=32` and `HEADROOM_MIB=16` (`largest kernel stack 32 B`), `ENGRAM_RAM=1|layer1|0`, and `#566/#70` disk lookahead prefetch (`ENGRAM_PREFETCH=1`).

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO gateway/kernel:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
