# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261130 (Wave 19)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.5.0+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261128](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261128/README.md) (`v0.4.1-tp3-20261128.1`, Wave 15.2) and consolidates **Waves 16 through 19** across all three repositories — scaling row-sharded encoder prefill from `7,680` to **`18,432` tokens (`SKIP_SUFFIX=18432`)**, pushing cold prefill from `38.8K–40.4K` to **`48.5K–50.3K tok/s` (+24% at 450 W, `46.5K` sustained at `512K` context!)**, **growing live KV capacity to `2,563,072` tokens at `HOT=375`**, AND **for the first time fitting all 384/384 routed experts across all 40 layers (`HOT=384`, zero host-parked experts!) alongside `PREFILL=18432`** (`1,418,624` KV tokens, `32K C1` step down to **`5.883 ms/g`**, `128K C8` **`1,269 tok/s`**, Tetris **`MAX 807.8 tok/s`**).

This release rebases onto **Hyperflare `v0.5.0+`** (`0a8c20f4`, including `#626` speculative grammar, `#619` stop-strings, `#628` `CopyEngineGate`, `#637` tool-call IDs, `#638` `/v1/responses`, `#505/#621` native `core_parameters.steering_scale`, and `eos::map_host` Linux THP compaction-stall protection), fixes a critical **SM120 PDL race in `ReadOnlyFnPartialM8`/`ReadOnlyFnPartial`** (`15945f89`), and ships a **prebuilt Linux `x86_64` `flare` tarball (`flare-linux-amd64.tgz`) + `SHA256SUMS.txt`**.

- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.5.0-tp3-20261130](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261130) (`b77bd598`, branch `tp3-20261130`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261130](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261130) (`15945f89`, branch `b12x-tp3-20261130`) — or apply [tp3-patches/b12x-tp3-20261130.patch](tp3-patches/b12x-tp3-20261130.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261130.patch](tp3-patches/hyperflare-recipes-tp3-20261130.patch) (`24dfc47`)

**Default package (`gb202-tp3-202611302235`) includes the WARMIND v1.1 steering sidecar** exposed via upstream **`#505` `core_parameters.steering_scale`** (with legacy `#404` `steering_scale` compatibility and optional `WARMIND` adaptive multi-scale gateway `warmind-auto`; `steering_scale=0` by default = unsteered model, running inside the BRRR fused kernel at `<= 32 B` stack).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, `MAXC=16`, `PREFILL=18432`, `SKIP_SUFFIX=18432`, `ROW_SHARD_PREFILL=1`, `ROW_SHARD_ATTENTION=1`, `ZERO_REP_ATTENTION=1`, `MOE_RESERVE_SMS=2`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

### 1. Wave 19 (`HOT=375` Default & `HOT=384` Zero-Parked) vs `2026-11-28.1` (450 W PL)

| Metric (450 W PL) | Wave 19 Default `HOT=375` (`2235`, `+800/+6000`) | Wave 19 All-Resident `HOT=384` (`0120`, `+900/+6000`) | Last Published (`2026-11-28.1`, `PREFILL=7680`) | Gain vs `2026-11-28.1` |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | **`2,563,072` tok** (`242` snaps, `6.5 GiB`) | **`1,418,624` tok** (`134` snaps, `3.7 GiB`) | `2,405,504` tok (`228` snaps) | **`+158K` KV** at `HOT=375` even at `2.4×` chunk! |
| **Resident Experts (L0–39)** | `15,180 / 15,360` (`375/384` L20–39 global) | **`15,360 / 15,360` (`100%` VRAM, 0 parked!)** | `15,180 / 15,360` (`375/384` L20–39) | Zero host-expert PCIe stalls at `HOT=384` |
| **Max Kernel Stack / Prep** | **`32 B`** (`0.5s` prep, `17,544` kernels) | **`32 B`** (`0.5s` prep, `17,505` kernels) | `32 B` (`0.5s`, `20,145` kernels) | `STACK_LIMIT=32` default |
| **Prefill 8K (Client / Srv)** | **37,802 / 39,055 tok/s** (`0.22s`) | **38,522 / 39,796 tok/s** (`0.21s`) | 31,576 tok/s (`0.26s`) | **+19.7% to +22.0%** |
| **Prefill 32K (Client / Srv)** | **48,159 / 48,831 tok/s** (`0.68s`) | **49,358 / 50,068 tok/s** (`0.66s`) | 38,528 tok/s (`0.84s`) | **+25.0% to +28.1%** |
| **Prefill 64K (Client / Srv)** | **46,710 / 47,166 tok/s** (`1.40s`) | **48,176 / 48,648 tok/s** (`1.36s`) | 40,406 tok/s (`1.59s`) | **+15.6% to +19.2%** |
| **Prefill 128K (Client / Srv)** | **48,455 / 48,829 tok/s** (`2.70s`, `~50.4K` @ `+900`) | **49,910 / 50,316 tok/s** (`2.63s`) | 38,793 tok/s (`3.31s`) | **+24.9% to +28.7%** (`16.8K/GPU`) |
| **Prefill 256K (Client / Srv)** | **46,993 / 47,292 tok/s** (`5.58s`) | **48,175 / 48,507 tok/s** (`5.44s`) | 40,113 tok/s (`6.40s`) | **+17.2% to +20.1%** |
| **Prefill 512K (Client / Srv)** | **44,983 / 45,259 tok/s** (`11.66s`) | **46,181 / 46,482 tok/s** (`11.35s`) | — | Sustained **`>46K` @ 512K context** |
| **Decode 32K `C1`** | **397.0 tok/s** (`164.1 v/s`, **`6.084 ms/g`**) | **384.3 tok/s** (`169.7 v/s`, **`5.883 ms/g`**) | 384.2 tok/s (`159.0 v/s`, `6.28 ms/g`) | **`-3.1%` to `-6.3%` faster step** |
| **Decode 128K `C1`** | **396.2 tok/s** (`163.3 v/s`, **`6.112 ms/g`**) | **424.2 tok/s** (`157.9 v/s`) | 369.0 tok/s (`163.2 v/s`, `6.12 ms/g`) | **+7.4% to +15.0%** |
| **Decode 32K `C4 / C6 / C8`** | **899.1 / 1,156.1 / 1,252.1 tok/s** | **878.7 / 1,115.1 / 1,263.1** (`8.89 / 11.04 / 12.36 ms/g`) | 882.2 / 1,091.2 / 1,269.0 | **`+5.9%` C6** (`HOT=375`); **`-3.3..-3.7%` step** (`HOT=384`) |
| **Decode 32K `C12 / C16`** | **1,526.4 / 1,752.5 tok/s** (`16.185 ms/g`) | **1,548.7 / 1,754.5 tok/s** (`15.618 / 16.807 ms/g`) | 1,530.0 / 1,700.3 (`16.92 ms/g`) | **`+3.1%` C16** (`-4.3%` step time) |
| **Decode 128K `C4 / C6 / C8`** | **872.5 / 1,076.8 / 1,200.2 tok/s** | **884.3 / 1,091.5 / 1,269.2 tok/s** | 877.6 / — / 1,205.3 | **`+5.3%` C8** (`HOT=384`) |
| **Decode 128K `C12 / C16`** | **1,506.7 / 1,697.5 tok/s** (`15.89 / 16.88 ms/g`) | *(exceeds `1.42M` KV for unique 128K lanes)* | 1,529.0 / 1,699.1 (`16.98 ms/g`) | Full `16× 128K` concurrent fit at `HOT=375` |
| **Real-World Coding (`tetristest.py`)** | **623.0 / 615.7 avg** (`MAX 794.6 / 783.1`) | **623.9 / 625.3 avg** (**`MAX 807.8`**) | 606.6–624.9 avg *(with SAM)* | Pure MTP5 (`--no-history-drafts` not needed) |
| **4×2048 Greedy Coding (`temp=0`)** | **490.4 tok/s** (`6.606 ms/rd`) | **491.1 tok/s** (`6.619 ms/rd`) | `6.620 ms/rd` | Parity + 5×2K Tetris peak `527.7 med / 597.8 max` (`0` CJK) |

### 2. Disk-Backed Engram Mode (`#566 + #70` Lookahead Prefetch + `#561` `io_uring`, `ENGRAM_RAM=0`)

Measured on `gb202-tp3-202611302235` with both Engram tables on NVMe (`4 GiB` cache, `2` workers, `450 W`):

| Disk Mode Configuration | 64K Prefill | 128K Prefill | 256K Prefill | Notes |
|---|---:|---:|---:|---|
| **Lookahead Prefetch ON** (`4 GiB` cache) | **48,648 tok/s** | **48,925 tok/s** | **48,138 tok/s** | `rows_loaded=144`, `0` errors; `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`) |
| **Lookahead Prefetch OFF** (`--no-embedding-table-prefetch`, `4 GiB`) | 48,283 tok/s | 48,511 tok/s | 47,699 tok/s | ON beats OFF at every context (`+0.8–0.9%`), **`+8.4K tok/s` (+21%)** vs `2026-11-28.1` |

---

## What Changed Since `2026-11-28.1` (Waves 16 → 19)

### 1. Prefill Leap: `38.8K–40.4K` → `48.5K–50.3K tok/s` (+24–28% at 450 W)
- **Big-Chunk `PREFILL=18432` + `SKIP_SUFFIX=18432`:** Scaled row-sharded encoder prefill `2.4×` from `7,680` → `9,216` → `12,288` → `15,360` → **`18,432` tokens** with ladder `128,256,512,768,1536,2304,3072,4608,6144,9216,12288,15360,18432` (`b2304` closes the `1536→3072` cliff), `SKIP_SUFFIX=18432` (skipping redundant `L20..L39` suffix work on non-terminal `18K` chunks), and `MOE_RESERVE_SMS=2` (halved from `4`, with L19 guard `3b86795` preventing 188-SM grid-barrier vs DMA spin-wait deadlocks).
- **1-Hop Dual-Peer PCIe DMA AllGather + SM Local Copy (`b12x`):** Eliminated multi-hop ring latency on `weight_gather` and attention input AllGathers, plus coalesced `weight_gather` scales with values (`8 → 4` DMAs), async `wo_a` unpack on auxiliary stream, and fused Triton unpack kernels.
- **Prefill Kernel Fusions (`b12x` + `recipes`):**
  - `strided_a` `DenseGemmKernel` (`FLARE_DS41_PREFILL_STRIDED_FFN_A=1`) eliminating FFN input copy/re-pack (`+400 tok/s` at `128K`).
  - `rank_major_out` DCP transpose (`FLARE_DS41_KV_RANK_MAJOR_OUT=1`), `ROW_SHARD_INDEX_OVERLAP=1`, `MLA_H24_PREFILL_V2=1`, `B12X_MLA_PREFILL_PDL=1`, and mutating `pool0` Engram split/slice ops with `DenseGemm` residual epilogue.
  - **`MultiQueryFusedMXFP4`** 1024-thread 2-part merge + `actual_q` local indexing for long-context scaling (`45.3K–46.5K` sustained at `512K`!).
  - Ported upstream `flashinfer` **`#176`**, **`#188`** (`.cs` streaming loads, `evict_first`, 64-chunk WO MXFP8 prefill quantizer), and **`#189`** (`_LAGGED_TMA_MIN_TOKENS` `1024 → 256`).

### 2. Decode, Speculative & BRRR Upgrades + Critical SM120 PDL Fix
- **Critical `flashinfer` SM120 PDL Race Fix (`15945f89`):** Root-caused and fixed `ReadOnlyFnPartialM8` and `ReadOnlyFnPartial` (`norm/mhc/_split_lagged.py`) launching with `use_pdl=True` without calling `cute.arch.griddepcontrol_wait()` before reading `residual_out` written by the preceding BRRR kernel (eliminates intermittent `device error 6` and `B=4` `proposal_confidence = NaN`, bumped spec `2 → 3`).
- **BRRR Decode Tuning (`7f362d1`, `1146890`, `ce4023a`, `feca7e9`):** `OWNA_SPANS=2`, `sh1_ks=32`, `BRRR_R1_M_THRESH=3`, `BRRR_WOB_KS24_MAXM=96`, `BRRR_SPIN_NS=0`, adaptive draft `r1_parts <= 8`, inline `csf_gdesc` (`-43.2 MiB/GPU`), and `BRRR_SH1_EARLY=0` (preventing `J_ROUTE` / `cold_before_sh1` starvation).
- **Vocab, Draft & Window Optimizations:** `DEFERRED_NORM=1` deferred vocab-parallel norm, 1-wave C1 Markov (`BLOCK_M=256`), `FUSE_WINDOW_WRITER=1` (decode SWA window write fused into `mla_reduce_norm`), PR `#80` device-side proposal step gates, PR `#105` draft `logit_slice`/backbone sharing, and `FLARE_DS41_VOCAB_FUSED_SUMMARY=0` default (avoiding SM120 inter-CTA acquire visibility race).

### 3. VRAM Reclaims — `+158K` MORE KV at `2.4×` Chunk & First-Ever `18K / HOT=384` Fit!
- **Serving VRAM Reclaims (`3a4ff7e`, `ece7b9e`, `7f7fc5eb`):**
  - Sharded L1/L14 Engram projection AllGather (`FLARE_DS41_ENGRAM_PROJECTION_GATHER=1`, **`-206 MiB/GPU`**).
  - `PeerSlab` + `small_peer_slab=4 MiB`, persistent `Graph I/O` packing, host `admission_histogram`, sequential `w1_sfb`/`w2_sfb` CSF sharing, `STACK_LIMIT=32`, and `HEADROOM_MIB=16` — growing `HOT=375` KV from `2.41M → 2.56M` tokens **even after scaling `PREFILL` from `7680 → 18432`**.
- **Export-Time VRAM & `HOT=384` Unlock (`b77bd598`, `24dfc47`, `ea3e26ac`, `a40f8dcc`):**
  - `ScratchPool.retire(discard_unbacked=True)` (eliminating `+2.5 GiB` rematerialization spike) + 1-page virtual guard between distinct `HostRegion`s (preventing `cuMemHostRegister` coalescing errors).
  - `set_declaration_pool` (`examples_pool`, `-1,085 MiB` across `session.tune()`), 8-pool `Scratch.allocate`, and `capture_forwards()` conditional `release_unused()` guard (catching cyclic Python `pool0` retention under `@_defer_full_collection()`). Together these unlocked clean **`PREFILL=18432` + `HOT=384`** export (`91.269 GiB/rank` weights, zero parked experts!).

### 4. Hyperflare `v0.5.0+` Runtime Rebase & WARMIND `#505` Gateway (`v0.5.0-tp3-20261130`)
- Rebased `flare-core` onto **`NVIDIA/hyperflare-inference @ 0a8c20f4` (`v0.5.0+`)** + ported **`#628`** `CopyEngineGate` (fairness, scoping, timeout, metrics), **`#621`/`#505`** native `core_parameters.steering_scale` (preserving `#404` compatibility & `X-Steering-Key` auth), **`#622`** L2 cache clamp, **`#624`**, **`#626`** speculative grammar, **`#637`** 37-char tool-call IDs, **`#638`** `/v1/responses` tools & `text.format`, **`#619`** stop-strings, `eos::map_host` Linux THP compaction-stall protection (`8e90f69e`), RAM Engram fused weight+scale prefetch (`aa0238b8`), and `FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB` discrete-GPU worker admission (`cf761491`).
- Qualified with the **WARMIND 1.2-DUO Adaptive Multi-Scale Gateway** (`warmind-auto` on `:15016 → :15015` using native `#505` `core_parameters.steering_scale` + `/v1/messages`).

---

## Qualification Summary

All lossless correctness, long-context, concurrent multi-query, vision, steering, API/HTTP hardening, disk-lookahead, and thermal soak gates **PASSED** on **`gb202-tp3-202611302235`** (`HOT=375`) and **`gb202-tp3-202612010120`** (`HOT=384`) (`v0.5.0-tp3-20261130` binary SHA-256 `fe26f13522d2...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **All-Bucket Cold Prefill Probe (`14/14`):** **PASS** on both `HOT=375` and `HOT=384` (`b128` through `b18432` + multi-chunk `42K`).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** pre-soak & post-soak on both `HOT=375` (`1,708` / `1,647` tok) and `HOT=384` (`1,968` / `2,002` tok).
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** — `163` positions: `0.969` top-1 agreement, **`0` missing from prefill top-5**, median `|dlogprob| = 0.0063`.
- **6-Case Long-Context NIAH (up to `253K`) & 4× Concurrent `95K` Multi-Query:** **PASS** — **`6/6` verbatim** + **`4/4` concurrent `95K` MQ-NIAH in `7.8s`** + `16/16` per-slot generated-token conservation (`2457 == 2457`).
- **Vision (`5/5`), WARMIND `#505` + `warmind-auto` (`:15016`) + `/v1/messages`, `#619` stop-string, `#626` grammar, `#638` `/v1/responses`, HTTP Hardening (`3/3`):** **ALL PASS**.
- **Disk Engram Multi-Lane Lookahead Prefetch (`4 GiB`, `2` workers):** **PASS** — ON (`48.6K / 48.9K / 48.1K`) > OFF (`48.3K / 48.5K / 47.7K`), `0` errors, `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`).
- **Thermal & Clock Stability (`450 W`, `1200–2850 MHz`, `+800/+900` core, `+6000` mem):** **PASS** — **`0` Xids** across `506s` (`HOT=375`) and `471s` (`HOT=384`) sustained 450W heat-soaks (`0.0%` SW/HW thermal throttle).
- **Clean-Checkout Patch & Tarball Hygiene:** **PASS** — `b12x-tp3-20261130.patch` & `hyperflare-recipes-tp3-20261130.patch` pass `git apply --check` on fresh upstream `0d48af53` & `39c157a4`; `flare-linux-amd64.tgz` built via upstream `packaging/archive.py`.

---

## Host & Blackwell `nvoc` Notes (Important GDM Boot Tip!)

- **`HOT=375` (default) vs `HOT=384` vs Tuning for More KV (see [EXPORT.md](EXPORT.md#5a-exporting-all-resident-hot384-prefill18432-zero-host-parked-experts--required-tricks)):**
  - **`HOT=375`, `PREFILL=18432` (default, `2,563,072` KV tokens):** Best all-around default — fits `16× 128K` unique contexts simultaneously (`2.05M <= 2.56M`) with `97.7%` of `L20–39` experts resident (`98.8%` overall).
  - **`HOT=384`, `PREFILL=18432` (all-resident variant, `1,418,624` KV tokens):** `384/384` experts in VRAM across all 40 layers (0 parked). Trims `32K C1–C6` decode step latency by `3.3–3.7%` (`5.883 ms/g` C1) and hits `1,269 tok/s` `128K C8` & `MAX 807.8 tok/s` Tetris; fits `1× 1M` or `10× 128K`. Requires warming the tuning cache first (`HOT=300 FLARE_EXPORT_TUNE_ONLY=1`), keeping GPUs free (`<100 MiB`), and exporting with `HOT=384 GLOBAL_HOT_BUDGET=0 TUNING_MARGIN_MIB=512 FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3` (full step-by-step in [EXPORT.md](EXPORT.md)).
  - **Need more KV?** Lowering `HOT` frees **`~+127K` KV tokens per `-1` expert** (`HOT=365` → `~3.8M` KV; `HOT=355` → `~5.1M` KV, keeping `GLOBAL_HOT_BUDGET=1` to protect hot layers). Or lower **`PREFILL`** chunk size: `PREFILL=15360` adds **`+437K` KV** (`3.00M` @ `HOT=375` / `~1.85M` @ `HOT=384`) at `~48.5K` prefill, and `PREFILL=12288` adds **`+553K` KV** (`3.12M` @ `HOT=375`). Combining `HOT=355` + `PREFILL=15360` gives **`~5.5M` KV tokens**.
- **Blackwell `nvoc` Boot vs Post-GDM Two-Step OC (`Xid 62` Prevention):**
  - On Blackwell (`RTX PRO 6000`), applying high positive core offsets (`+800`/`+900`) at boot **before** `gdm`/`gnome-shell` initializes EGL/Wayland can trigger `Xid 62 (PMU halted)` on desktop systems.
  - **Proven `0`-Xid setup:** keep boot `nvoc-oc.service` at a GDM-safe offset (`-p 75 -o 75 -m 6000` at `450 W`), and apply the two-step `P5`-safe OC **after** boot / right before `flare run`:
    ```bash
    nvoc -d 0,1,2 -p 75 -c 1200,2850
    sleep 1
    nvoc -d 0,1,2 -p 75 -c 1200,2850 -o 900 -m 6000
    ```
    Always raise min clock `>= 1200 MHz` before applying high offsets (`P5` idle at `~16.5–17.5 W`). On `450 W`, `+800` to `+900` @ `1200,2850` is the peak sweet spot (`+950/+1000` yields no further gain due to power cap; do **not** push `-c 1200,3050 -o 1000`).
- **AMD Zen 4/5 `MONITORX`/`MWAITX`, Disk Mode, PCIe `RO`, & Linux `< 6.7`:** Same clean auto-detection and flags as `2026-11-28.1`; `serve.sh` now defaults to `STACK_LIMIT=32` and `HEADROOM_MIB=16` (`largest kernel stack 32 B`).

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND v1.1 steering sidecar & WARMIND 1.2-DUO gateway:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
