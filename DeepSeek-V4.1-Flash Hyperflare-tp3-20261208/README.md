# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261208 (Wave 31.5)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.7.2+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261204](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261204/README.md) (`v0.5.0-tp3-20261204`, Wave 27 v2) and consolidates **Waves 28 through 31.5** across all three repositories:

- **Massive Prefill Breakthrough:** Cold prefill jumps from **`55.4K` → `64.3K` server (`62.9K` client) tok/s at `450 W`** (`+16.1%` vs `tp3-20261204`, `512K` in `8.93s`) and **`63.8K` → `73.1K` server (`72.2K` client) tok/s at `600 W`** (`+14.6%`, **`512K` in `7.55s`** at `70.1K` server / `69.5K` client tok/s!).
- **Contract-3 Packed Multi-Request Terminal Prefill (`+0.00 MiB` KV cost!):** Captures 3 packed terminal prefill graphs (`(4,128,512)`, `(8,128,1024)`, `(16,128,1024)`) inside the exact same **`962.00 MiB`** `pool0` (`129` graphs total) — delivering **`2.09×` (`short_c8`) to `2.53×` (`short_c16`)** faster cold short bursts and **`1.31×–1.98×`** faster `32K` warm-prefix agentic turns with **bit-exact parity (`max_|Δlogprob| = 0.0000`)** across Mixed-DUO (`0.0/0.5/1.0`), `host_embed > 128`, Engram, and Vision+Text!
- **Decode & Microsecond Polish:** **`426.9` (`32K C=1`)**, **`414.4` (`128K C=1` at `186.5 verif/s` = `5.36 ms/step`)**, **`1,850.0` (`32K C=16`)**, and **`1,864.7` (`128K C=16`, `+64.9 tok/s` vs `tp3-20261204`)** at `450 W`.
- **~4× Faster Exports (`~2 hrs` → `~30–35 min` cold / `~6.5 min` warm):** `STAGED_COMPILE=1`, tight-VRAM `b12x` autotuning + 2-stage `comm.pcie` tuning, zero-rehash `--reuse-weights`, single-pass Rust capture, and `#852` fixing the cold-export `pymalloc` SIGSEGV so cold Stage 1 + Stage 2 finishes in one pass.
- **`<= 30s` Launch Times (RAM & Disk Engram):** Parallel Gen5 NVMe Engram loading (`ENGRAM_LOAD_READERS=16`) brings RAM Engram boot down from `44.2s` → **`28.2–30.2s`** (and `< 30s` in Disk mode), while `#789` keeps 189 GiB Engram tables on 4 KiB pages (`AnonHugePages = 7.56 GiB < 24 GiB` even with host THP `[always]`).
- **Upstream `v0.7.2 + main` Sync & Hardening:** Ports `#750–#882` (incl. `#852` MemPool UAF fix, `#816` VA guard bookends, `#849` fail-closed ELF64 binary CUDA stack verifier independently proving **`auto 32 B / max 32 B`** across all `20,992` kernels in `0.4s`, `#856` `/v1/responses` plaintext `agent_message`, `#789` zero-THP, `#837`, `#844`) plus `flashinfer` `#236–#289` and `hyperflare-recipes` `#153/#168/#230`.

### Artifacts & Links
- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.7.2-tp3-20261208](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.7.2-tp3-20261208) (`440ce7a84`, branch `tp3-20261208`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261208](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261208) (`5b6b75d1`, branch `b12x-tp3-20261208`) — or apply [tp3-patches/b12x-tp3-20261208.patch](tp3-patches/b12x-tp3-20261208.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261208.patch](tp3-patches/hyperflare-recipes-tp3-20261208.patch) (`7a4b766e`)

**Default package (`gb202-tp3-202612082241`) includes WARMIND 1.3 DUO steering** exposed via `#505` `core_parameters.steering_scale` (`steering_scale=0` default = bit-exact unsteered bypass; `REG:168`, `STACK:0 B` BRRR, `auto 32 B` verified across all `20,992` kernels).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); full qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL** and **600 W PL**, `MAXC=16`, `HOT=384` default all-resident, `PREFILL=18432`, `PACKED_PREFILL=1`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `ENGRAM_LOAD_READERS=16`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

### 1. Cold Prefill (`C=1`, `llm-decode-bench v0.9.2`) — `450 W` & `600 W` vs `tp3-20261204` (Wave 27 v2)

| Context | W27 v2 `450 W` (Cli / Srv) | **W31.5 `450 W` Live (Cli / Srv, TTFT)** | Gain vs W27 (`450 W` Srv) | W27 v2 `600 W` (Cli / Srv) | **W31.5 `600 W` Live (Cli / Srv, TTFT)** | Gain vs W27 (`600 W` Srv) |
|---|---:|---:|---:|---:|---:|---:|
| **`8K`** *(cert)* | `43,737 / 45,597` | **`52,329 / 55,536`** (`0.16s`) | **`+21.8%`** | — | — | — |
| **`32K`** | `54,436 / 55,404` | **`62,885 / 64,302`** (`0.52s`) | **`+16.1%`** | `61,033 / 62,282` | **`70,703 / 72,475`** (`0.46s`) | **`+16.4%`** |
| **`64K`** *(cert)* | `53,764 / 54,391` | **`61,090 / 61,975`** (`1.07s`) | **`+13.9%`** | — | — | — |
| **`128K`** | `53,689 / 54,312` | **`61,938 / 62,530`** (`2.12s`) | **`+15.1%`** | `63,166 / 63,777` | **`72,158 / 73,073`** (`1.82s`) | **`+14.6%`** |
| **`256K`** | `53,430 / 54,004` | **`60,964 / 61,478`** (`4.30s`) | **`+13.8%`** | `62,395 / 63,149` | **`72,053 / 72,712`** (`3.64s`) | **`+15.1%`** |
| **`512K`** | `51,588 / 51,915` | **`58,727 / 59,156`** (`8.93s`) | **`+13.9%`** | `60,261 / 60,825` (`8.70s`) | **`69,480 / 70,086`** (**`7.55s`**) | **`+15.2%`** |

*(Cert `450 W` sweep across all 6 contexts: `8K: 52.3K/55.5K`, `32K: 61.7K/63.1K`, `64K: 61.1K/62.0K`, `128K: 60.4K/61.0K`, `256K: 59.6K/60.1K`, `512K: 57.4K/57.8K`; `8K C=8` cold concurrent: `50,812 tok/s` mean.)*

### 2. Contract-3 Packed Multi-Request Terminal Prefill Burst A/B (`450 W`, Wave 31.5 Packed vs Wave 31.4 Solo)

| Burst Workload | Solo Wall (p50) | **W31.5 Packed Wall (p50)** | Speedup | Parity Check |
|---|---:|---:|---:|---|
| **`short_c8`** (8× ~92 tok cold) | `276.5 ms` (`255.8 ms`) | **`132.1 ms`** (`113.0 ms`) | **`2.09×`** | Mixed-DUO (`0.0/0.5/1.0`): **`8/8`, `max_\|Δlp\|=0.0000`** |
| **`short_c16`** (16× ~93 tok cold) | `552.9 ms` (`397.2 ms`) | **`218.7 ms`** (`192.4 ms`) | **`2.53×`** | `host_embed > 128`: **`8/8`, `max_\|Δlp\|=0.0000`** |
| **`agentic32k_c8`** (warm 32K + 8 turns) | `248.8 ms` (`177.4 ms`) | **`190.1 ms`** (`167.3 ms`) | **`1.31×`** | Engram multi-lane: **`8/8`, `max_\|Δlp\|=0.0000`** |
| **`agentic32k_c16`** (warm 32K + 16 turns) | `484.3 ms` (`360.0 ms`) | **`244.7 ms`** (`196.4 ms`) | **`1.98×`** | Vision + 7 text: **`vis_ok=True`** |

### 3. Decode Matrix (`450 W`, `llm-decode-bench v0.9.2`, Live Wave 31.5 vs `tp3-20261204`)

| Context \ Concurrency | `C=1` | `C=4` | `C=8` | `C=16` |
|---|---:|---:|---:|---:|
| **`32K` Aggregate `tok/s`** (`W31.5` vs `W27 v2`) | **`426.9`** *(vs `385–403`)* | **`958.8`** *(vs `927–977`)* | **`1,331.9`** *(vs `1,347–1,357`)* | **`1,850.0`** *(vs `1,836–1,846`)* |
| **`32K` `verif/s (accept len)`** | `168.1 (2.54)` | `104.2 (2.38)` | `74.3 (2.35)` | `56.7 (2.23)` |
| **`128K` Aggregate `tok/s`** (`W31.5` vs `W27 v2`) | **`414.4`** *(vs `417–422`)* | **`950.9`** *(vs `903–963`)* | **`1,318.8`** *(vs `1,333`)* | **`1,864.7`** *(vs `1,800`, **`+64.7`**)* |
| **`128K` `verif/s (accept len)`** | **`186.5 (2.22)`** | `103.7 (2.38)` | `74.0 (2.34)` | `55.5 (2.26)` |

### 4. Export Times & Launch Times

| Phase / Metric | Before (`W30.8 / W31` Base) | **Current (`W31.1–W31.5`)** | Speedup |
|---|---:|---:|---:|
| **Stage 1 — Cold `b12x` Autotune (`~2,200` specs)** | `~79 min` | **`~18 min`** *(0s cached)* | **`~4.4×`** |
| **Stage 2 — Full Export (cold / `REUSE_WEIGHTS=1` warm)** | `19–24 min` | **`~11 min` cold / `~6.5 min` warm** | **`~2.9–3.7×`** |
| **Total Cold Stage 1 + Stage 2** | `~100–120+ min` | **`~30–35 min` (single-pass, 0 SIGSEGV)** | **`~3.5–4×`** |
| **Server Boot (`ENGRAM_RAM=1` / `ENGRAM_RAM=0`, Gen5 NVMe)** | `44.2s` RAM / `29.2s` Disk | **`28.2–30.2s` RAM / `<30s` Disk** | **`~1.5×` RAM boot** |

### 5. `nsys` GPU0 Timeline Verification (`450 W`, Wave 31.5 vs Wave 31.4 & Wave 31.1)

- `prefill_8k_c1` (`9,589` tok): `245.0 ms` (W31.1) → `232.0 ms` (W31.4) → **`232.3 ms`** (W31.5, `-5.2%` vs W31.1)
- `prefill_32k_c1` (`38,254` tok): `728.4 ms` (W31.1) → `625.4 ms` (W31.4) → **`619.8 ms`** (W31.5, `-0.88%` vs W31.4 / **`-14.9%`** vs W31.1)
- `prefill_128k_c1` (`153,334` tok): `2,431.0 ms` (W31.1) → `2,404.8 ms` (W31.4) → **`2,383.8 ms`** (W31.5, **`92.1%` GPU compute**)
- `prefill_256k_c1` (`306,634` tok): `4,970.0 ms` (W31.1) → `4,920.1 ms` (W31.4) → **`4,880.3 ms`** (W31.5, **`91.9%` GPU compute**)
- `packed_short_c16` (`16×~99` tok): **`248.1 ms`** GPU0 span (`82.1%` compute, 2× packed `terminal_prefill(16,128,1024)` launches)

---

## What Changed Since `2026-12-04` (Waves 28 → 31.5)

- **Prefill & Kernel Pipeline (`flashinfer@5b6b75d1`, `recipes@7a4b766e`):**
  - SM120 W4A8 MoE (`L2_MULTITILE=1`, `ldmatrix` + fused-MMA, Wave 31.2 `+3.4–10.1%`), `Prefill128x256 v1_qc` (`-8–14 µs`), MLA `LOP3/F2FP/PRMT` (`+1.6–2.0%`), DSA `nat_align/const_evict/fast_index/fast_merge2` (`+1.5–6.2%`) + compact `31.1 KB` SMEM (`0 B` stack spill), lossless 2-pass compensated-TF32 fused mHC (`B12X_MHC_PREFILL_FUSE_PROJ=race`), `trimmed_oneshot` `live_rows`, native CuTe `engram_mix_blocks4` + segmented PCIe `dma_copy` AllGather.
  - `BRRR` short-prefill (`prefill16`/`prefill32` `<= 64` tok), `HIDE_WOB_MAX_H=7680`, L2/L8 & L20 DMA overlaps, `WG_DECOUPLE_WOB`, `ASYNC_CSF_DECODE`, `FFN_PACKED_VIEWS3`, `DECOLLIDE_L0_H2D`, `HOIST_KV_ENGRAM_DMA`, `OVERLAP_L1_ENGRAM_W4A8`, and `DSA_R2_HOIST_KVA`.
  - **Contract-3 Packed Multi-Request Terminal Prefill:** TP3 `0 MiB` shape cap (`all_reduce_capable=False` → `(4,128,512)`, `(8,128,1024)`, `(16,128,1024)`), pooled packed declaration tensors before `session.tune()`, vectorized `HostRowGather` for `rows > 1`, `engram_gather_runtime=prefill_collective` (2× DMA AllGather), and WARMIND DUO `steering_scale` parity across mixed-scale packed batches.
- **Decode & BRRR (`recipes@7a4b766e`):**
  - Waves 28–30 locked BRRR SM120 winners (`M_REGIME_SPLIT=2`, `UNIFORM_HELPERS=1`, `FAST_GDESC=1`, `UNIFIED_U32_RING=1`, `R1_P4_POLICY=1`, `INLINE_POST_NORM=1`, `FUSE_XF_POSTY=1`, `PN_MULTI_TILE=1`, `PROD_CLEAN_POLICY=1`, `R1_WIDEPASS_TS2=1`, `OWNA_HOIST_DESC=1` — all within `REG:168, STACK:0 B, LOCAL:0 B, SYS_FENCE=0`), fused decode prologue, direct `MappedHost` Engram gather, `HotOnly` 15-anchor speculative policy, and expanded `16` prefill + `24` spec lazy graph caches (`223 MiB` reserve, `2,402,944` KV tokens / `568` snaps).
- **Export Speed, Boot Speed, & Upstream `v0.7.2 + main` Sync (`flare-core@440ce7a84`):**
  - `STAGED_COMPILE=1`, 2-stage `comm.pcie` tuning, tight-VRAM `b12x` reclaim + `release_benchmark_cache()` `empty_cache`, single-pass Rust capture, zero-rehash `--reuse-weights`, and `#852` curing the PyTorch 2.14.1 `MemPool` refcount-underflow SIGSEGV on cold export.
  - Parallel Gen5 NVMe RAM Engram loading (`FLARE_ENGRAM_LOAD_READERS=16`, `28–30s` boot) + `#789` zero-THP (`AnonHugePages = 7.56 GiB`).
  - Upstream `v0.7.2 + main` sync: `#750–#882` (incl. `#816` VA guard bookends, `#849` fail-closed ELF64 binary CUDA stack verifier, `#851` surgical 4-bug delta, `#856` `/v1/responses` plaintext `agent_message`, `#837`, `#844`, `#861/#867/#882`), `flashinfer` `#236–#289` (`#276` FP8 paged DSA deadlock fix, `#277`, `#278`, `#285`, surgical `#272`/`#283`), and `recipes` `#153/#168/#230`.

---

## Qualification Summary

All gates **PASSED** on `gb202-tp3-202612082241` (`v0.7.2-tp3-20261208`, binary SHA-256 `1c7fde8a76ef...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):
- **Packed Prefill Parity & Stress:** Mixed-DUO (`0.0/0.5/1.0`), `host_embed > 128`, Engram multi-lane all **`8/8` (`max_|Δlp| = 0.0000`)**; Vision+7text `vis_ok=True`; `1.31×–2.53×` burst speedups.
- **Cross-Wave Logit Parity:** **`8/8` exact top-1 matches** vs Waves 31, 31.1, 31.2, and 31.4.
- **WARMIND 1.3 DUO:** `4/4` PASS cold-boot, `37s`-idle, post-qual, and live on `:15015` & `:15016`.
- **Correctness & Retrieval:** `15/15` cold buckets, `verify_fix` **`0` TRUE corruptions** (`1,984` tok), `consistency` **`0.984` top-1 / `0` misses / `0.0022` med**, NIAH **`6/6`** (up to `253K`), MQ-NIAH **`4×95K` `4/4` in `6.5s`**, Dense-Number **`402/402`**, Vision **`5/5`**, HTTP **`3/3`**, `#505/#619/#626/#638/#691/#692/#856` PASS, `FD delta = 0`, **`XID_DELTA = 0`**.

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
