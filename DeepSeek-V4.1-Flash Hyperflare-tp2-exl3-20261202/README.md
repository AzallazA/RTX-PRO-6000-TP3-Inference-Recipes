# DeepSeek-V4.1-Flash-1017 (EXL3 3-bit) on NVIDIA Hyperflare at TP2 — 20261202 (Wave 23)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.5.0+` at tensor parallel 2 on two 96 GB RTX PRO 6000 Blackwell cards** from Diffbot's EXL3 3-bit expert pack. This release supersedes [Hyperflare-tp2-exl3-20261124](../DeepSeek-V4.1-Flash%20Hyperflare-tp2-exl3-20261124/README.md) (`gb202-tp2-202611241005`) and brings **TP2 EXL3 onto the full unified Wave 23 stack** shared with [Hyperflare-tp3-20261202](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261202/README.md) — **reusing BOTH the prebuilt `v0.5.0-tp3-20261202` `flare` binary AND `AzallazA/flashinfer @ tp3-20261202` 100% unmodified!** Only a single clean 12-file commit (`1097218b`) on top of TP3 Wave 23 (`406c7c51`) in `hyperflare-recipes` is needed.

Wave 23 combines TP2 row-sharded encoder prefill & attention (`PREFILL=15360`, `SKIP_SUFFIX=15360`, `ZERO_REP_ATTENTION=1`, `WEIGHT_PREPACK=1`), CUDA Graph Node-12 `BATCH_MEM_OP` (`B12X_PCIE_DMA_MEMOP_SYNC=1`, `MOE_RESERVE_SMS=0`), VMM 2 MiB granule-aligned global hot-expert allocation (`HOT=330` across `PARK=2-4,6-39` → `334.25` avg hot experts/layer, `99.766%` route coverage), compact 12-head INT4 Engram with `MAPPED_HOST` staging, H1 `alias_plane()` shared snapshots, and Wave 22A–23 VRAM & kernel engineering (compacted Inductor flat `pool0` `-28 MiB`, hot-only lazy spec LRU `6` slots / `63 MiB` reserve, `MLA_FUSE_MXFP8_WO=1` omitting unused `192 MiB` BF16 scratch, `WG_SCRATCH_VIEWS=1`, `DEFER_CR_MLP1=kv512`, `PeerStorage` `-8 MiB`, `C1` SM120 PCIe fence cleanup, `U1/U2/D2/P1–P5`). The result: **`2,723,328` live KV tokens (`+320,384` / `+13.3%` vs internal Wave 21.1)**, **`644` shared snapshot slots (`2.39×` Nov 24!)**, **`+49–61%` faster prefill over Nov 24 (`20.7K` @ `64K–128K`, `20.5K` @ `256K`!)**, **`269.2 / 626.6 / 891.9 tok/s` @ `32K C=1/4/8` & `257.7 / 625.0 / 849.2 tok/s` @ `128K C=1/4/8`**, a **`60 s` `64K C=8 ALPHA=1.0` soak at `873.8 tok/s` (`3,214` verification graphs, `0` errors)**, and a **single WARMIND 1.3 DUO package** serving both bit-exact unsteered (`steering_scale=0.0`) and steered (`steering_scale=1.0`) traffic cleanly from cold boot and after `> 35s` idle!

- **Runtime / Ignition (REUSED 100% UNMODIFIED, with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.5.0-tp3-20261202](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202) (`77e58539`, branch `tp3-20261202`)
- **Kernels (`b12x`, REUSED 100% UNMODIFIED — zero TP2 fork or `b12x` delta patch needed!):** [AzallazA/flashinfer@tp3-20261202](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261202) (`784435d1`, branch `tp3-20261202`)
- **Recipes / EXL3 kernels:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp2-exl3-20261202.patch](tp3-patches/hyperflare-recipes-tp2-exl3-20261202.patch) (`1097218b`; clean 1-commit `35 KiB` EXL3 delta over TP3 Wave 23 `406c7c51` also provided in [tp3-patches/hyperflare-recipes-tp2-exl3-20261202-delta.patch](tp3-patches/hyperflare-recipes-tp2-exl3-20261202-delta.patch))

**Default package (`gb202-tp2-202612030039`) is a single WARMIND 1.3 DUO package** exposing upstream **`#505` `core_parameters.steering_scale`** (`0.0` by default = bit-exact `uint16` bypass in the single-launch Triton steering kernel; any value in `[0.0, 1.0]` per request, with `#655` cold-boot/idle snapshot discovery).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` from `v0.5.0-tp3-20261202` (or build from source), export the package from Diffbot's EXL3 pack using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); full qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `2 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, `MAXC=8`, `HOT=330`, `EXPORT_HOT=240`, `PARK=2-4,6-39`, `GLOBAL_HOT_BUDGET=1` → `334.25` avg across 40 layers / `99.766%` route cov, `PREFILL=15360`, `SKIP_SUFFIX=15360`, `PREFILL_GROUPS=1`, `SCRATCH_ROWS=4096`, `WOA_SINGLE=1`, `COMPACT_ONESHOT=1`, `MLA_FUSE_MXFP8_WO=1`, `WG_SCRATCH_VIEWS=1`, `DEFER_CR_MLP1=kv512`, `DRAFTS=5`, `BUDGET=32`, `ALPHA=0.8`, `PREFIX_CACHE=8G`, `ENGRAM=ram`, `STACK_LIMIT=144`, `HEADROOM_MIB=16`, single **WARMIND 1.3 DUO** package, `llm-decode-bench v0.9.2`).

| Metric (450 W PL) | Wave 23 TP2 (`gb202-tp2-202612030039`) | Internal W21.1 (`gb202-tp2-202612020338`) | Last Published TP2 (`2026-11-24`, R1–R2) | Gain vs `2026-11-24` (and vs W21.1) |
|---|---:|---:|---:|---|
| **Live KV Cache Capacity** | **`2,723,328` tok** (`21,276` pages, `4.6 GiB`) | `2,402,944` (`18,773` pages, `4.0 GiB`) | `2,839,808` (`269` snaps) / `2,868,992` (`272` snaps) | **`+320,384` KV (`+13.3%`) vs W21.1**; full `PREFILL=15360` (`3.75×` chunk) |
| **Shared Snapshot Slots** | **`644` shared snapshots** | `569` shared snapshots | `269` (plain) / `272` (WARMIND) | **`2.39×` Nov 24** (`+375` slots; **`+75` vs W21.1**) |
| **Loaded VRAM / `pool0` / Comm** | **`92.34 GiB/GPU`** · `1,430 MiB` · `62 MiB` | `92.61 GiB/GPU` · `1,458 MiB` · `70 MiB` | — | **`-276 MiB/GPU` loaded** (`-28 MiB` `pool0`, `-8 MiB` comm vs W21.1) |
| **Resident Experts (L0–39)** | **`334.25` avg** (`HOT=330`, `PARK=2-4,6-39`, `99.766%` cov) | `334.25` avg (`99.766%` cov) | `344/316` split (`99.712%` cov) | **`-18.6%` fewer cold misses** vs Nov 24 (VMM 2 MiB DP) |
| **Boot Time (`ENGRAM=ram` / `one`)** | **`42.23 s`** cold (`39.2–40.2 s` warm) / **`35.20 s`** (`one`) | `41.2 s` (`ram`) / `35.2 s` (`one`) | — | `18` prefill (`3` cached) + `51` spec (`6` cached) lazy graphs (`63 MiB` reserve) |
| **Max Kernel Stack / `STACK_LIMIT`** | **`136 B` / `144 B`** (`108` graphs, `13,072` kernels) | `136 B` / `144 B` (`108` graphs, `12,922` kernels) | `136 B` / `144 B` (`102` graphs) | Every non-`pb` kernel `<= 32 B`; `0.5–0.7 s` kernel prep |
| **Prefill `8K` (Client / Server)** | **`18,328` / `18,643` tok/s** (`0.45 s` TTFT) | `18,220` / `18,519` | `11,119–13,348` tok/s | **`+37.3%` to `+64.8%`** vs Nov 24 (`+0.6%` vs W21.1) |
| **Prefill `32K` (Client / Server)** | **`20,074` / `20,229` tok/s** (`1.63 s` TTFT) | `19,868` / `19,990` *(auto)* | `13,428–13,510` tok/s | **`+48.6%` to `+49.5%`** vs Nov 24 (`+1.0%` vs W21.1 auto) |
| **Prefill `64K` (Client / Server)** | **`20,696` / `20,804` tok/s** (`3.17 s` TTFT) | `20,465` / `20,600` *(auto)* | `12,831–13,566` tok/s | **`+52.6%` to `+61.3%`** vs Nov 24 (`+1.1%` vs W21.1 auto) |
| **Prefill `128K` (Client / Server)** | **`20,694` / `20,838` tok/s** (`6.33 s` TTFT) | `20,375` / `20,724` *(auto)* | `13,266–13,469` tok/s | **`+53.6%` to `+56.0%`** vs Nov 24 (`+1.6%` vs W21.1 auto) |
| **Prefill `256K` (Client / Server)** | **`20,549` / `20,624` tok/s** (`12.76 s` TTFT) | `20,308` / `20,571` (`12.91 s`) | — | **Flat `> 20.5K tok/s` all the way to `256K`!** (`+241 tok/s` vs W21.1) |
| **Decode `32K C=1`** | **`269.2 tok/s`** (`108.6 v/s`, `2.48` acc) | `255.2` (`114.5 v/s`) / `271.6` (`105.7 v/s`) | `246.3–253.6` (`104.2–106.4 v/s`) | **`+6.2%` to `+9.3%`** vs Nov 24 (`+2.9 v/s` vs W21.1 matrix) |
| **Decode `32K C=4`** | **`626.6 tok/s`** (`70.5 v/s`, `2.24` acc) | `621.8` (`70.7 v/s`) / `645.6` (`71.3 v/s`) | `569.6–575.4` (`71.3–74.5 v/s`) | **`+8.9%` to `+10.0%`** vs Nov 24 |
| **Decode `32K C=8`** | **`891.9 tok/s`** (`51.5 v/s`, `2.24` acc) | `878.5` (`53.7 v/s`) / `868.9` (`52.8 v/s`) | `804.9–813.2` (`53.7–54.2 v/s`) | **`+9.7%` to `+10.8%`** vs Nov 24 (**`+13.4` to `+23.0 tok/s` vs W21.1!**) |
| **Decode `128K C=1`** | **`257.7 tok/s`** (`106.5 v/s`, `2.42` acc) | `258.5` (`102.0 v/s`) / `273.6` (`103.5 v/s`) | `255.0–260.9` (`102.7–103.7 v/s`) | **`+2.7%` to `+3.7%` higher `verif/s`** vs Nov 24 (`+4.4%` vs W21.1 auto) |
| **Decode `128K C=4`** | **`625.0 tok/s`** (`69.4 v/s`, `2.28` acc) | `627.0` (`71.2 v/s`) / `617.5` (`68.7 v/s`) | `563.3–594.2` (`71.0–72.9 v/s`) | **`+5.2%` to `+11.0%`** vs Nov 24 |
| **Decode `128K C=8`** | **`849.2 tok/s`** (`50.8 v/s`, `2.19` acc) | `866.6` (`48.9 v/s`) / `862.8` (`50.3 v/s`) | `806.1–807.2` (`55.1–56.3 v/s`) | **`+5.2%` to `+5.3%`** vs Nov 24 (`+1.9 v/s` vs W21.1 auto) |
| **60 s Sustained `64K C=8 ALPHA=1.0` Soak** | **`873.8 tok/s`** (`3,214` graphs, `53.57 v/s`, `18.532 ms/g`, `0` err) | — | — | `109.2 tok/s`/user, `52,427` tok, `0` failed, `0` Xids |
| **Real-World Coding (`tetristest.py`)** | **`264.21 avg / 419.57 MAX tok/s`** (`48,343` tok, `183.0 s`) | `279.59 avg / 422.46 MAX` (`51,208` tok) | `296.1–296.9 avg / 413.6–416.4 MAX` | Higher peak vs Nov 24, `48.3K` full completion |

*(Wave 23 decode rows report the clean standalone `llm-decode-bench v0.9.2` matrix on `gb202-tp2-202612030039`; cold prefill, 60 s soak, and `tetristest.py` are from the full TP2 Wave 23 certification run on the exact same package; Nov 24 baseline is `Hyperflare-tp2-exl3-20261124` plain `1005` R1–R2.)*

---

## What Changed (Unified Wave 23 Upgrade for TP2 EXL3)

### 1. Radical Architectural Simplification — Shared Wave 23 Binary & Unified FlashInfer!
- **Reuses [`AzallazA/hyperflare-inference@v0.5.0-tp3-20261202`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202) (`77e58539`) 100% unmodified:** Same prebuilt `flare-linux-amd64.tgz` binary used by TP3 Wave 23!
- **Reuses [`AzallazA/flashinfer@tp3-20261202`](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261202) (`784435d1`) 100% unmodified:** No separate TP2 FlashInfer branch, tag, or `b12x` delta patch needed — all SM120 TP2/TP3 all-warp PCIe system-scope coherence fences (`tp2_remote_push_simple`, `remote_push_simple`, Wave 23 `C1` fence cleanup) and Wave 22A–23 kernels are already unified!
- **Only 1 clean commit (`1097218b`, 12 files, `+175 / -75`) in `hyperflare-recipes`** on top of TP3 Wave 23 (`406c7c51`).

### 2. `+320K` Live KV (`+13.3%` vs W21.1) & `2.39×` Shared Snapshots vs Nov 24
- **Compacted VRAM Footprint (`92.61 → 92.34 GiB/GPU`, `-276 MiB/GPU`):**
  - Wave 22B/23 compacted Inductor flat `pool0` (`1,458 → 1,430 MiB`, `-28 MiB`), `PeerStorage.owned` (`70 → 62 MiB`, `-8 MiB`), and trimmed capture cuBLAS workspaces (`4c7425f3`, `e8fa60b3`).
  - **Hot-only lazy speculative graphs (`74270b26`, `881613fc`):** `18` prefill (`3` cached) + `51` spec (`6` cached) lazy graphs inside a bounded **`63 MiB`** reserve.
  - **`MLA_FUSE_MXFP8_WO=1` (`ce65067d`):** Fused inv-RoPE MXFP8 MLA output omits the unused `192 MiB` BF16 scratch buffer.
  - **`WG_SCRATCH_VIEWS=1` + `DEFER_CR_MLP1=kv512` (`P5` / `P6`):** Reuses weight-gather DMA scratch views and runs scoped `512`-col KV DMA deferral with zero MLA `pool0` growth.
  - **H1 `alias_plane()` shared snapshots + VMM 2 MiB DP EXL3 hot budget:** Delivers **`2,723,328` live KV tokens** (`21,276` pages, `4.6 GiB`) and **`644` shared snapshot slots** (`+75` vs W21.1's `569`; **`2.39×`** Nov 24's `269` snaps!) while keeping `334.25` avg hot experts/layer (`99.766%` route cov = `-18.6%` fewer cold misses than Nov 24).

### 3. Wave 22A–23 Runtime, Kernel & Prefill/Decode Upgrades
- **Helios & Ignition `v0.5.0+` (`77e58539`):** CUDA Graph Node-12 (`CU_GRAPH_NODE_TYPE_BATCH_MEM_OP`) for `B12X_PCIE_DMA_MEMOP_SYNC=1` + `MOE_RESERVE_SMS=0`; `#681` cohort-mean coalescing horizon; `#677` Chat Completions `thinking`/`reasoning` aliases & `reasoning_effort`; `#668` `B12X_*` env vars in `ForwardCache` keys + atomic cache writes; `#665` scan-resistant dual-turnover prefix cache; `#661` burst decode gap fix; `#660` interior conversation-anchor budget (w/ DS41 thinking-turn fix); `#663`/`#667`/`#658`/`#656`/`#655`/`#646`/`#642`/`#637`; `#619` stop-string, `#626` grammar, `#638` `/v1/responses`; `#566/#70` graph-driven advisory disk Engram lookahead prefetch.
- **Unified `b12x` Kernels (`784435d1`):**
  - `U1` (`#176` P0 PDL `has_side_effects=True` fix in `norm/mhc/_fused_tf32.py` under default `B12X_MHC_PDL=1`), `U2` (`#187` `tk=128` 2-stage TMA prefill tiles for BF16 `lm_head` at `M >= 24`), `C1` (removes 7 duplicate leader fences across `b12x` PCIe collectives while preserving SM120 all-warp release/acquire + `.relaxed.sys` payload ops in `tp2_remote_push_simple` and all collectives), `D2-A/B/C` (`DenseGemm` `evict_first` L2 thrash fix, `split_k=5/8` + `784435d1` scratch fix, `occ=2` MXFP8 tiles, TC-GEMV PDL), `P1–P3/P5` (`B12X_MHC_PREFILL_FUSE_PROJ=0`, `B12X_MLA_PREFILL_SWA32_PIPE=0`, coalesced MLA scale stores, `B12X_PCIE_DMA_COPY_MAX_GRID=128`), `#200` fenced TMA/async pipelines, `#199` AST `TuningContract` fingerprinting, `ReadOnlyFnFusedM18` (`M <= 18`).
- **TP2 EXL3 Port & Wave 23 Wiring (`1097218b`):**
  - TP2 `--row-shard-prefill` + `--row-shard-attention` (`512`-token prefill step ladder `128..15360`, `PREFILL=15360`, `SKIP_SUFFIX=15360`, `ZERO_REP_ATTENTION=1`, static `WEIGHT_PREPACK=1` + `_retain_wo_scale_rows=False` when `MERGE_ROPEQ=0`).
  - Safe `exl3_do` prefill overlap, row-shard `MERGE_EPILOGUE=1`, clean `<0` router sentinel mapping in `exl3_merges.cu`, compact 12-head INT4 Engram with `MAPPED_HOST` staging & kernel warmup, `ENGRAM_LOW_PRIO=1`, `ENGRAM_PROJ_STREAM_DUAL=1`, `ENGRAM_PREFILL_CHUNK_ROWS=3072`, `COMPACT_ONESHOT=1`, `HOST_EMBED_MAX_CTAS=128`, `WOA_SINGLE=1`, `EXPORT_HOT=240`, and single-launch **WARMIND 1.3 DUO** Triton steering (`#505` + `#655`).

---

## Qualification Summary

All lossless correctness, cold-boot/idle WARMIND 1.3 DUO, bucket-probe, long-context NIAH, concurrent multi-query NIAH, dense-number exact-recall, `ENGRAM=one` disk-lookahead, vision, API/HTTP hardening, heat-soaked stability, and 60 s sustained `C=8 ALPHA=1.0` soak gates **PASSED (`100%`, `0` new Xids)** on **`gb202-tp2-202612030039`** (full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **Cold-Boot (ZERO Warmups!), `37s`-Idle (`> 35s`), & Post-Qual WARMIND 1.3 DUO (`verify.py --expect-duo`):** **ALL PASS** (`hit=3057` cold boot, `hit=3061` post-`37s`-idle, `hit=3060` post-qual; `8/8` concurrent interleaved `0.0` & `1.0` exact match, `1.5→1.0` clamp, HTTP 400 on undeclared key).
- **All-Bucket Cold Prefill Probe (`13/13`):** **PASS** (`90` → `35,578` tokens, **`20,994.5 tok/s`** at `35.5K`), **`0` FD leaks** (`start=66 -> end=66, delta=0` in both probe & qual).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** pre-bench (`1,630` tok) and heat-soaked post-bench (`1,714` tok).
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** —
  - `ENGRAM=ram`: `192` positions, **`0.984` top-1** (up from W21.1's `0.973`), **`0` miss**, **`0.0034` med `|dlogprob|`**.
  - `ENGRAM=one` (`4 GiB` cache + `#566/#70` lookahead prefetch): `192` positions, **`0.979` top-1**, **`0` miss**, **`0.0024` med `|dlogprob|`**, **`0` prefetch errors** (`35.20 s` boot).
- **6-Case NIAH (up to `253K`) & `4× 95K` MQ-NIAH:** **PASS** — **`6/6` verbatim** (up to `253,187` actual prompt tok) + **`4/4` concurrent `95K` MQ-NIAH in `18.3 s`**.
- **Dense-Number Exact-Recall Sentinel:** **PASS** — Cold `29,131` tok: **`72/72`**, Cached Turn-2: **`10/10`**, Concurrent `C=8`: **`8/8 × 20/20` (`160/160`)** exact multi-digit numbers verbatim (**`242/242`** total), plus `8/8` per-slot conservation (`5107 == 5107`).
- **60 s Sustained `64K C=8 ALPHA=1.0` Soak:** **PASS** — **`873.8 tok/s`**, **`3,214` verification graphs (`53.57 v/s`, `18.532 ms/g`, `2.24` accept, `52,427` tok)**, `0` failed, `0` server errors, `loop_detected=false`.
- **Vision (`5/5`), `#505/#619/#626/#638`, HTTP Hardening (`3/3`), & Clean-Checkout Patches:** **ALL PASS**, **`0` new Xids** (`422 == 422`).

---

## Test System & Host Notes (Linux)

- **Test System:** `2 × RTX PRO 6000 Blackwell Workstation Edition` (`96 GB`, SM120, PCIe Gen5 x16, **450 W PL**, ECC off, persistence mode on, PCIe ACS off); AMD Ryzen Threadripper PRO 7965WX (24-core, Zen 4 `MONITORX`/`MWAITX` active); `256 GB` DDR5-6000 (8-ch); PCIe Gen5 x4 NVMe; NVIDIA driver `615.71.09`, CUDA `13.3`.
- **Host RAM:** `~151 GiB` RSS for `ENGRAM=ram` (`42.23 s` cold / `39.2–40.2 s` warm boot); `~110 GiB` RSS for `ENGRAM=one` (`4 GiB` cache + `#566/#70` lookahead prefetch with `PREFETCH_WORKERS=2`, `35.20 s` boot, verified `0.979` top-1 / `0` miss); `~64 GiB` RSS for `ENGRAM=disk`.
- **Tuning `HOT` for More KV Capacity (see [EXPORT.md](EXPORT.md#5a-tuning-hot-or-prefill-for-higher-kv-capacity)):** Default `HOT=330` (`PARK=2-4,6-39`, `GLOBAL_HOT_BUDGET=1`, `PREFILL=15360`) delivers **`2,723,328` live KV tokens / `644` shared snapshots** (`99.766%` route cov). Lowering `HOT` to `325` or `320` yields `~4.0M–5.4M+` live KV tokens at `PREFILL=15360` while keeping the same `15,360`-token prefill engine.
- **PCIe MRRS = 4096 B:** Raising PCIe Max Read Request Size to `4096 B` on both GPUs (`setpci -s <bus> CAP_EXP+0x08.w=5000:7000`) and keeping `pcie_aspm=off` / `iommu=off` maximizes P2P DMA throughput.

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Diffbot EXL3 3-bit pack & `xmoe` kernels:** Weights MIT (DeepSeek's), recipe code MIT; pack's `patches/vllm-exl3/` (AGPL-3.0-only) is **not** used, copied, or linked. `xmoe` kernels (`exl3/kernels/xmoe/`): MIT, Copyright (c) 2025 Turboderp and Copyright (c) 2026 Diffbot (see [licenses/EXL3-xmoe-LICENSE.diffbot](licenses/EXL3-xmoe-LICENSE.diffbot) and [licenses/EXL3-xmoe-LICENSE.exllamav3](licenses/EXL3-xmoe-LICENSE.exllamav3)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, and `flashinfer`:** Apache-2.0 (see [licenses/](licenses/) and third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO gateway/kernel:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND) @ `9c5c571`).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Diffbot for the [EXL3 3-bit pack](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000), int4 Engram tables, and `xmoe` kernels; `turboderp` for ExLlamaV3/EXL3; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
