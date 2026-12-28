# DeepSeek-V4.1-Flash-1214 — Wave 10B (`v0.8.0`) TP=3 Release Kit

> **Hyperflare naming:** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)). The runtime binary (`flare`), export CLI (`ignition export`), and cache directory (`~/.cache/flare`) retain their existing names.

**Wave 10B (`v0.8.0`)** serves **DeepSeek-V4.1-Flash-1214** (`100%` lossless `0-ULP` weights, full vision enabled, `TP=3`, `DCP=3`, `max-concurrency=32`, `speculative-token-capacity=128`) on **3× NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, `SM120`, PCIe Gen5 x16 P2P)** with zero custom `FLARE_*` or `B12X_*` tuning environment variables.

A single unified codebase exports two zero-offload, all-VRAM cores — **Native MXFP4 (`Non-F2`, `9.09M` static KV)** and **Lossless Pure-F2 (`3.80 bpw`, `25.34M` static KV)** — each supporting **runtime `MTP-5` ↔ `MTP-7` switching** from the same exported core without re-exporting.

### Documentation & Subpages
- **[EXPORT.md](EXPORT.md)** — Hardware requirements, pinned patch application, `flare` build, Stock-`600W` export, `MTP-5`/`MTP-7` serving, and safe `525W OC` / `600W OC` clock profiles
- **[BENCHMARKS.md](BENCHMARKS.md)** — Full `Wave 47.4 → 9.1 → 10A → 10B` tables, `LDB 32K` sustained & burst, `1K–512K` cold prefill, `--suite lil` KLD, `Estonia 134K`, reproduction commands, and all scrubbed logs ([bench/](bench/))
- **[PATCHES.md](PATCHES.md)** — Technical architecture notes, `v0.8.0` (`73a95ac8`) rebase & verification summary, pinned base SHAs, SHA-256 checksums, and manifest hygiene ([patches/](patches/))
- **Scripts & Artifacts:** [scripts/export-nonf2.sh](scripts/export-nonf2.sh) · [scripts/export-f2.sh](scripts/export-f2.sh) · [scripts/serve-nonf2.sh](scripts/serve-nonf2.sh) · [scripts/serve-f2.sh](scripts/serve-f2.sh) · [bench/summary_wave10b.json](bench/summary_wave10b.json)

---

## What's New in Wave 10B (`v0.8.0`)

1. **Dual-Depth Speculative Core (`MTP-5` & `MTP-7` from One Export):** Exporting with `--mtp-draft-tokens 7` registers both 7-draft and 5-draft verification shapes (`175` graphs/rank) so operators switch `--mtp-draft-tokens 5` vs. `7` at server launch with zero re-export.
2. **Load-Time VMM Capture-Scratch Lending (`R2-8`) + Warm Prefill Guard:** Aliases the unused upper slice of the `18,432`-token prefill scratch arena into static KV at zero extra VRAM (**`+6,940` pages → `9.09M` KV** on Non-F2; **`+7,111` pages → `25.34M` KV** on Pure-F2), and evicts idle cached snapshots before large prefill chunks so post-decode `128K`/`256K` cold prefill stays at full speed (`74.1K / 73.6K tok/s`).
3. **Compact `32×32` Dense FP8 Scales (`R3-A-scales`):** Reclaims `~70–80 MiB/GPU` of resident VRAM (`+480K` KV Non-F2, `+568K` KV Pure-F2 vs. Wave 10A).
4. **Low-Rank `Q_low` Prefill Exchange (`R2-10`):** Exchanges compact `1,280`-dim low-rank queries in row-sharded prefill attention (`0-ULP` parity), lifting cold prefill across `1K–512K`.
5. **Upstream `v0.8.0` Runtime Rebase (`73a95ac8`):** All Wave 10A/10B runtime features (`R2-8`, CCD L3-domain pinning, `X86Wait`, `Codec224`, prefix coalescing) rebased cleanly onto `v0.8.0` (`428/428` CPU Rust tests + `flare inspect` PASS on both cores with zero re-export; see [PATCHES.md](PATCHES.md)).

---

## Visual Summary

### 1. DeepSeek-V4.1-Flash (`TP=3`) Evolution Through Wave 10B (`v0.8.0`)
![DeepSeek-V4.1-Flash TP=3 Evolution Through Wave 10B](charts/ds41_tp3_hyperflare_evolution_w10b.png)

### 2. Wave 10B Head-to-Head: Non-F2 (`9.09M` KV) vs. Pure-F2 (`25.34M` KV)
![Wave 10B Non-F2 vs Pure-F2](charts/ds41_tp3_wave10b_nonf2_vs_f2.png)

---

## Headline Numbers (`600W OC`, `3× RTX PRO 6000 Blackwell`)

> **Benchmark methodology note (`30s` Baselines vs. `20s / 256`-tok Matched-to-Prior):**
> - **Tables A & B (`--duration 30` with `max_tokens=2048` and `8192`, on rebased `v0.8.0` `flare`):** Standard `30s` baseline measurements matching `lil-bench` (`2048`) and raw `llm_decode_bench.py` defaults (`8192`). Long generations eliminate mid-window request-restart churn (`+10–20%` higher hardware `verif/s`) and measure steady-state MTP acceptance (`~2.15–2.35`).
> - **Table C (`--duration 20 --max-tokens 256`):** Retained alongside the `30s` baselines strictly for **1:1 apples-to-apples comparison** with our previously published **Dec 25 (`Pure-F2`)** and **Dec 27 (`Wave 9.1`)** releases (which used `20s / 256`-tok). Short `256`-tok runs show higher raw `tok/s` because opening-paragraph MTP acceptance is higher (`~2.55–3.00`).

Full cross-release tables, latencies, KLD splits, and scrubbed logs live in **[BENCHMARKS.md](BENCHMARKS.md)**.

### A. `lil-bench` Baseline (`--duration 30 --max-tokens 2048`, `v0.8.0` `MTP-7`)

| Variant & Context (`600W OC`) | `C=1` (`tok/s` · `v/s`) | `C=8` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|---:|
| **Non-F2 `0K`** (`9.20M` KV) | `365.7` (`162.4v`) | `1,269.2` (`73.4v`) | `1,826.4` (`54.5v`) | `2,511.6` (`44.5v`) |
| **Non-F2 `32K`** | `359.8` (`161.1v`) | `1,285.4` (`74.1v`) | `1,829.8` (`56.4v`) | `2,507.1` (`44.2v`) |
| **Non-F2 `64K`** | `365.0` (`161.0v`) | `1,278.0` (`75.7v`) | `1,830.3` (`55.3v`) | **`2,521.6`** (`44.8v`) |
| **Non-F2 `128K`** | **`372.3`** (`159.5v`) | **`1,288.2`** (`74.9v`) | **`1,831.9`** (`56.7v`) | `2,490.8` (`44.3v`) |
| **Pure-F2 `0K`** (`25.41M` KV) | `334.1` (`152.2v`) | `1,189.1` (`69.2v`) | **`1,714.4`** (`53.3v`) | **`2,239.1`** (`39.8v`) |
| **Pure-F2 `32K`** | `337.6` (`152.1v`) | **`1,196.7`** (`68.1v`) | `1,691.8` (`51.3v`) | `2,223.1` (`39.5v`) |
| **Pure-F2 `64K`** | `340.3` (`148.2v`) | `1,190.8` (`69.9v`) | `1,691.3` (`51.7v`) | `2,206.1` (`39.4v`) |
| **Pure-F2 `128K`** | **`344.0`** (`146.6v`) | `1,196.5` (`68.9v`) | `1,706.2` (`51.9v`) | `2,203.4` (`39.3v`) |

### B1. Raw LDB Default Baseline — `MTP-7` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s`) | `C=8` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** (`9.20M` KV) | `372.2` (`161.6v`) | `1,267.2` (`71.3v`) | `1,803.3` (`52.9v`) | `2,493.5` (`43.6v`) |
| **Non-F2 `128K`** | **`377.2`** (`160.4v`) | `1,267.1` (`71.8v`) | **`1,804.7`** (`55.1v`) | **`2,526.0`** (`44.2v`) |
| **Pure-F2 `32K`** (`25.41M` KV) | **`344.4`** (`147.3v`) | `1,191.9` (`65.7v`) | **`1,695.4`** (`49.4v`) | **`2,252.3`** (`39.5v`) |
| **Pure-F2 `128K`** | `342.0` (`148.6v`) | **`1,197.2`** (`67.1v`) | `1,660.6` (`55.0v`) | `2,247.3` (`39.4v`) |

### B2. Raw LDB Default Baseline — `MTP-5` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|
| **Non-F2 `32K`** (`9.20M` KV) | **`392.4`** (`160.3v`) | **`1,830.0`** (`54.0v`) | **`2,492.7`** (`43.5v`) |
| **Pure-F2 `32K`** (`25.41M` KV) | `337.4` (`149.8v`) | `1,706.7` (`51.5v`) | `2,248.2` (`39.4v`) |

### C1. Matched-to-Prior — `MTP-7` (`--duration 20 --max-tokens 256`)

| Metric (`600W OC`, `MTP-7`) | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **32K Sustained `C=1`** (`tok/s` · `v/s`) | `428.8` (`145.8v`; `437.4` `v0.8.0`) | `399.9` (`134.1v`; `415.7` `v0.8.0`) | `-6.7%` |
| **32K Sustained `C=16`** (`tok/s` · `v/s`) | **`1,940.9`** (`51.4v`) | `1,872.3` (`47.6v`) | `-3.5%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s`) | **`2,619.1`** (`36.2v`) | `2,309.7` (`34.7v`) | `-11.8%` |
| **32K Burst `C=32`** (`64/64` reqs) | `1,666.3 tok/s` | **`2,318.2 tok/s`** | **`+39.1%`** |
| **Tetris Codegen (`1×` E2E / Peak)** | **`611.23` / `913.54 tok/s`** | `576.82` / `819.66 tok/s` | `-5.6%` E2E |
| **Decode Power Avg / Max Temp (per GPU)** | **`299.4 W` / `63°C`** | `374.6 W` / `71°C` | `+75.2 W` |

### C2. Matched-to-Prior — `MTP-5` (`--duration 20 --max-tokens 256`, 1:1 vs. Dec 25 & Wave 9.1)

| Metric (`600W OC`, `MTP-5`) | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **32K Sustained `C=1`** (`tok/s` · `v/s`) | **`433.5`** (`145.3v`) | `402.9` (`133.9v`) | `-7.1%` |
| **32K Sustained `C=16`** (`tok/s` · `v/s`) | **`1,955.0`** (`50.4v`) | `1,816.2` (`49.6v`) | `-7.1%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s`) | **`2,630.1`** (`37.2v`) | `2,346.6` (`34.9v`) | `-10.8%` |
| **32K Burst `C=32`** (`64/64` reqs) | `1,352.1 tok/s` | **`2,321.9 tok/s`** | **`+71.7%`** |
| **Decode Power Avg / Max Temp (per GPU)** | **`293.1 W` / `61°C`** | `369.6 W` / `68°C` | `+76.5 W` |

### D. Memory, Cold Prefill & Fidelity (`600W OC`, `0` Tuning Env Vars)

| Metric | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Loaded VRAM / KV Budget (`v0.8.0`, per GPU)** | `92.57 / 1.90 GiB` | `88.10 / 6.38 GiB` | `-4.47 GiB/GPU` |
| **Static All-VRAM KV (`v0.8.0` `R2-8`)** | **`9,196,800` (`9.20M`, `513` snaps)** | **`25,405,824` (`25.41M`, `1,791` snaps)** | **`2.76×` Static KV** |
| **Cold Prefill `128K / 256K` (Client `tok/s`)** | **`74.1K / 73.6K`** (`Srv 74.6K / 74.0K`) | **`66.1K / 65.6K`** (`512K: 63.6K`) | `-10.8%` |
| **Fidelity (`--suite lil` `ood15` `KL_tail`)** | **`0.00975`** (`Top-5 100%`) | **`0.00864`** (`Top-5 100%`) | Lower KLD |
| **Estonia `134K` (`20@C=16`, `seed=42`)** | **`20/20` (`100%`)** | **`20/20` (`100%`)** | `0` errors · `0` Xids |

### E. Power & Thermals (`600W OC`, `+900 MHz` Curve, `2,842 MHz` Peak, Per GPU)

| Workload (`600W OC`, per GPU) | Non-F2 (`avg` / `peak` / `max °C`) | Pure-F2 (`avg` / `peak` / `max °C`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Decode `MTP-7`** *(active `>120W` avg)* | **`299.4 W`** (`336.2 W` act) / `418.5 W` / `63°C` | **`374.6 W`** (`406.4 W` act) / `509.0 W` / `71°C` | `+75.2 W` / `+8°C` |
| **Decode `MTP-5`** *(active `>120W` avg)* | **`293.1 W`** (`335.9 W` act) / `416.9 W` / `61°C` | **`369.6 W`** (`401.3 W` act) / `508.9 W` / `68°C` | `+76.5 W` / `+7°C` |
| **Tetris Codegen (`1×`)** | **`333.3 W`** / `353.9 W` / `66°C` | **`389.4 W`** / `421.5 W` / `73°C` | `+56.1 W` / `+7°C` |
| **Cold Prefill (`1K–256K/512K`)** | **`275.1 W`** (`333.5 W` act) / `604.1 W` / `76°C` | **`320.9 W`** (`351.6 W` act) / `601.9 W` / `81°C` | `+45.8 W` / `+5°C` |

*Decode and codegen stay well below `525 W/GPU` on both variants; only `128K+` cold prefill bursts touch the `600 W` cap.*

### Choosing a Variant
- **Pick Native MXFP4 (`Non-F2`, `9.20M` KV)** for peak single-user speed (`377 tok/s` `8192`-tok / `437 tok/s` `256`-tok, `913.5 tok/s` Tetris peak), lowest power/thermals (`~295 W`, `61–63°C`), and fastest cold prefill (`74.6K tok/s` at `128K`).
- **Pick Lossless Pure-F2 (`25.41M` KV)** for **`2.76×` static KV capacity**, `1,791` prefix snapshots, heavy multi-agent `C=32` long-context bursts (`2,322 tok/s` burst without snapshot eviction pressure), and flat `512K` prefill (`63.6K tok/s`).

---

## Quickstart

Full step-by-step instructions (patch checkout, Rust build, Stock-`600W` export, clock profiles, and all flags) are in **[EXPORT.md](EXPORT.md)**:

```bash
# 1. Apply the 3 pinned patches in patches/ and build flare (see EXPORT.md)
# 2. Export at Stock 600W (0/0 offsets)
CHECKPOINT_DIR=<CHECKPOINT_DIR> ./scripts/export-nonf2.sh   # or ./scripts/export-f2.sh

# 3. Serve — switch MTP-7 / MTP-5 from the same core with zero re-export
CORE_PATH=<CORE_PATH> DRAFTS=7 ./scripts/serve-nonf2.sh     # or DRAFTS=5 / serve-f2.sh
```

---

## Credits

- **NVIDIA Hyperflare Team (`NVIDIA/hyperflare-inference`):** For the `Hyperflare v0.8.0` runtime, CUDA graph scheduler, VMM memory subsystem, and upstream review.
- **Local Inference Lab (`local-inference-lab/flashinfer`, `local-inference-lab/hyperflare-recipes` — `@fester`(`@voipmonitor`) and contributors):** For the SM120a `b12x` kernels, `DeepSeek-V4.1-Flash` recipes, Elastic Scratch VMM exploration, `lil-bench` (`llm-inference-bench`), `--suite lil` KLD suite, and `Estonia 134K` coherence benchmarks.
- **DeepSeek & NVIDIA:** For `DeepSeek-V4.1-Flash-1214` and the MXFP4 / Engram checkpoint release.
- **Local Inference Lab Community:** For benchmarking feedback, testing, and SM120 `TP=3` profiling discussions.
