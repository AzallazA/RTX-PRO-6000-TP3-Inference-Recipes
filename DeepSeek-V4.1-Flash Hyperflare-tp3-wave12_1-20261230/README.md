# DeepSeek-V4.1-Flash-1214 — Wave 12.1 (`v0.8.0`) TP=3 Release Kit

> **Hyperflare naming:** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)). The runtime binary (`flare`), export CLI (`ignition export`), and cache directory (`~/.cache/flare`) retain their existing names.

**Wave 12.1 (`v0.8.0`)** serves **DeepSeek-V4.1-Flash-1214** (`100%` lossless `0-ULP` weights, full vision enabled, `TP=3`, `DCP=3`, `max-concurrency=32`, `speculative-token-capacity=128`) on **3× NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, `SM120`, PCIe Gen5 x16 P2P)** with zero custom `FLARE_*` or `B12X_*` tuning environment variables.

A single unified codebase exports two zero-offload, all-VRAM cores — **Native MXFP4 (`Non-F2`, `9.16M` static KV)** and **Lossless Pure-F2 (`3.80 bpw`, `25.35M` static KV)** — each supporting **runtime `MTP-5` ↔ `MTP-7` switching** from the same exported core without re-exporting.

### Documentation & Subpages
- **[EXPORT.md](EXPORT.md)** — Hardware requirements, pinned patch application, `flare` build, Stock-`600W` export, `MTP-5`/`MTP-7` serving, and safe `525W OC` / `600W OC` clock profiles
- **[BENCHMARKS.md](BENCHMARKS.md)** — Wave 10B vs. Wave 12.1 comparison tables, `30s` baselines (`2048` & `8192`), matched `20s/256` sustained & burst, `cc1` & Tetris codegen, `1K–512K` cold prefill, `--suite lil` KLD, `Estonia 134K`, reproduction commands, and all scrubbed logs ([bench/](bench/))
- **[PATCHES.md](PATCHES.md)** — Technical architecture notes, export-matched `TP=3` kernel verification summary, pinned base SHAs, SHA-256 checksums, and manifest hygiene ([patches/](patches/))
- **Scripts & Artifacts:** [scripts/export-nonf2.sh](scripts/export-nonf2.sh) · [scripts/export-f2.sh](scripts/export-f2.sh) · [scripts/serve-nonf2.sh](scripts/serve-nonf2.sh) · [scripts/serve-f2.sh](scripts/serve-f2.sh) · [bench/summary_wave12_1.json](bench/summary_wave12_1.json)

---

## What's New in Wave 12.1 (`v0.8.0`)

1. **Safe-First KV Page Allocator & Bounded-Delta Packed Terminal Prefill:** Prioritizes always-safe KV pages over capture-scratch-lent pages during normal allocation and admits bounded-delta packed terminal prefill batches into the safe scratch prefix. On Non-F2 (`9.16M` static KV), this eliminates Wave 10B's `C=32` burst admission collapse: `32K Burst C=32` rises from **`1,666.3 → 2,824.3 tok/s` (`+69.5%`)** at `MTP-7` (p99 TTFT `3.73 s → 233.2 ms`) and **`1,352.1 → 2,706.3 tok/s` (`+100.2%`)** at `MTP-5` (p99 TTFT `5.92 s → 237.8 ms`).
2. **Uncensored Conditional-Tail Speculative Forecasting & Draft Pruning:** Propagates conditional tail survival across right-censored speculative depths, removes mid-depth cliff oscillation, skips GPU confidence observation on zero-draft lanes, caps `B=32` persistent decode at `D=4`, and prunes unused final-layer draft outputs.
3. **Helios Host Pipeline Overlap & `-40%` Faster Cold Boot:** Pipelines disjoint-slot `Init`, `Restore`, and `Snapshot` graphs bidirectionally, pipelines post-anchor speculative `Discovery` through per-frame CUDA events, and defers post-launch streaming/metrics off the submission path. Cold startup with the full `188.8 GiB` FP8 RAM Engram table drops from **`80.9 / 78.5 s` (Wave 10B) to `48.0 / 46.9 s` (`MTP-7`)** and **`46.8 / 45.5 s` (`MTP-5`)**.
4. **Pure-F2 Zero-VRAM Overlap & Prefill Kernel Suite:** Defaults half-pair `Pure-F2` persistent decode to pure-LUT gather/QMMA overlap across Small-M and Mid-M (`panels=2`), overlaps the `4,096 B` LUT shared-memory fill with replay-epoch acquisition, and hoists 3-block prefill Phase 1 loads, lifting Pure-F2 `C=32` decode by **`+9.4%` (`30s/2048`: `2,223.1 → 2,432.1 tok/s`)** to **`+10.9%` (`20s/256`: `2,309.7 → 2,562.2 tok/s`)** at `25.35M` static KV.
5. **Full `188`-SM Grid, Fused Verify SWA & Deduplicated Host Embedding:** `--no-reserve-kv-codec-sms` exposes all `188` SMs per RTX PRO 6000 Blackwell for decode and prefill (`3,072`-row single-split dense indexer); an 8-warp register-resident 4-pass radix merge accelerates `DCP=3` TopK; verify attention fuses 40-layer sliding-window cache writes with split-SWA `H24` compact staging; stateless graph-capturable unique-token host embedding gather lifts `64K` cold prefill by **`+4.2%` to `+5.5%`**; and uncompressed Small-M buckets automatically gate exit L2 prefetch off while retaining `qkva_qb` prefetch on Mid-M and Pure-F2.

---

## Visual Summary

### 1. DeepSeek-V4.1-Flash (`TP=3`) — Wave 10B vs. Wave 12.1 (`v0.8.0`)
![DeepSeek-V4.1-Flash TP=3 Wave 10B vs Wave 12.1](charts/ds41_tp3_w10b_vs_w12_1.png)

### 2. Wave 12.1 Head-to-Head: Non-F2 (`9.16M` KV) vs. Pure-F2 (`25.35M` KV)
![Wave 12.1 Non-F2 vs Pure-F2](charts/ds41_tp3_wave12_1_nonf2_vs_f2.png)

---

## Headline Numbers (`600W OC`, `3× RTX PRO 6000 Blackwell`)

> **Benchmark methodology note (`30s` Baselines vs. `20s / 256`-tok Matched-to-Prior):**
> - **Tables A & B (`--duration 30` with `max_tokens=2048` and `8192`):** Standard `30s` baseline measurements matching `lil-bench` (`2048`) and raw `llm_decode_bench.py` defaults (`8192`). Long generations keep decode batches continuously packed (`166.9 / 74.6 / 55.9 / 43.6 v/s` Non-F2; `155.5 / 70.2 / 53.5 / 41.2 v/s` Pure-F2) and measure steady-state MTP acceptance (`~2.16–2.45`).
> - **Table C (`--duration 20 --max-tokens 256`):** Retained alongside the `30s` baselines strictly for **1:1 apples-to-apples comparison** with Wave 10B (which also reported `20s / 256`-tok). Short `256`-tok runs sample higher opening-paragraph MTP acceptance (`~2.40–3.08`).

Full cross-release tables, latencies, KLD splits, telemetry, and scrubbed logs live in **[BENCHMARKS.md](BENCHMARKS.md)**.

### A1. `lil-bench` Baseline — `MTP-7` (`--duration 30 --max-tokens 2048`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s`) | `C=4` (`tok/s` · `v/s`) | `C=8` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|---:|---:|
| **Non-F2 `32K`** (`9.16M` KV) | `369.5` (`166.5v`) | **`859.6`** (`100.4v`) | **`1,311.1`** (`73.6v`) | `1,845.6` (`53.5v`) | **`2,641.0`** (`42.0v`) |
| **Non-F2 `128K`** | **`372.9`** (`165.3v`) | — | `1,298.3` (`74.6v`) | **`1,868.4`** (`53.4v`) | `2,616.4` (`42.1v`) |
| **Pure-F2 `32K`** (`25.35M` KV) | `340.3` (`151.6v`) | **`828.0`** (`94.8v`) | `1,215.9` (`70.2v`) | `1,721.9` (`51.5v`) | **`2,432.1`** (`39.3v`) |
| **Pure-F2 `128K`** | **`345.8`** (`150.0v`) | — | **`1,223.1`** (`68.5v`) | **`1,722.1`** (`51.6v`) | `2,414.6` (`41.2v`) |

### A2. `lil-bench` Baseline — `MTP-5` (`--duration 30 --max-tokens 2048`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|
| **Non-F2 `32K`** (`9.16M` KV) | **`366.9`** (`166.9v`) | **`1,848.7`** (`55.9v`) | **`2,641.4`** (`42.0v`) |
| **Pure-F2 `32K`** (`25.35M` KV) | `336.6` (`155.5v`) | `1,748.6` (`53.5v`) | `2,386.5` (`38.9v`) |

### B1. Raw LDB Default Baseline — `MTP-7` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s`) | `C=8` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** (`9.16M` KV) | **`398.8`** (`163.0v`) | `1,282.1` (`70.9v`) | **`1,831.6`** (`51.9v`) | `2,621.8` (`41.2v`) |
| **Non-F2 `128K`** | `377.2` (`165.8v`) | **`1,288.1`** (`71.9v`) | `1,831.4` (`52.2v`) | **`2,622.1`** (`43.6v`) |
| **Pure-F2 `32K`** (`25.35M` KV) | **`353.9`** (`149.7v`) | **`1,238.2`** (`68.0v`) | **`1,732.9`** (`48.8v`) | **`2,383.3`** (`39.2v`) |
| **Pure-F2 `128K`** | **`353.9`** (`149.6v`) | `1,202.0` (`67.8v`) | `1,677.4` (`51.6v`) | `2,379.2` (`38.0v`) |

### B2. Raw LDB Default Baseline — `MTP-5` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s`) | `C=8` (`tok/s` · `v/s`) | `C=16` (`tok/s` · `v/s`) | `C=32` (`tok/s` · `v/s`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** (`9.16M` KV) | `391.1` (`165.0v`) | **`1,294.9`** (`71.9v`) | `1,842.9` (`52.4v`) | **`2,628.0`**† (`39.4v`) |
| **Non-F2 `128K`** | **`393.1`** (`163.5v`) | `1,281.7` (`72.9v`) | **`1,859.1`** (`52.1v`) | `2,610.8` (`42.2v`) |
| **Pure-F2 `32K`** (`25.35M` KV) | `351.1` (`149.7v`) | **`1,227.9`** (`67.9v`) | **`1,735.5`** (`50.9v`) | **`2,401.4`** (`39.2v`) |
| **Pure-F2 `128K`** | **`352.2`** (`147.9v`) | `1,203.0` (`68.9v`) | `1,731.9` (`49.3v`) | `2,387.1` (`37.1v`) |

*†Verified replacement cell (`0` loops, `0` errors) following a 3-arm, 96-stream `32K` long-output loop control (`0` loops, `0` errors); see [BENCHMARKS.md](BENCHMARKS.md).*

### C1. Matched-to-Prior — `MTP-7` (`--duration 20 --max-tokens 256`)

| Metric (`600W OC`, `MTP-7`) | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **32K Sustained `C=1`** (`tok/s` · `v/s`) | **`442.1`** (`149.1v`) | `409.9` (`133.3v`) | `-7.3%` |
| **32K Sustained `C=16`** (`tok/s` · `v/s`) | **`1,960.1`** (`51.3v`) | `1,788.0` (`50.1v`) | `-8.8%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s`) | **`2,661.2`** (`39.1v`) | `2,562.2` (`34.8v`) | `-3.7%` |
| **32K Burst `C=32`** (`64/64` reqs) | **`2,824.3 tok/s`** | `2,499.0 tok/s` | `-11.5%` |
| **Coding Peak `cc1`** (`5/5` med / max) | **`591.5` / `607.6 tok/s`** | `514.7` / `582.7 tok/s` | `-13.0%` med |
| **Tetris Codegen (`2×` best E2E / MAX)** | **`639.62` / `903.59 tok/s`** | `604.67` / `829.06 tok/s` | `-5.5%` E2E |

### C2. Matched-to-Prior — `MTP-5` (`--duration 20 --max-tokens 256`, 1:1 vs. Wave 10B)

| Metric (`600W OC`, `MTP-5`) | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **32K Sustained `C=1`** (`tok/s` · `v/s`) | **`433.1`** (`148.7v`) | `403.8` (`135.7v`) | `-6.8%` |
| **32K Sustained `C=16`** (`tok/s` · `v/s`) | **`1,930.8`** (`54.6v`) | `1,916.9` (`48.5v`) | `-0.7%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s`) | **`2,697.0`** (`38.4v`) | `2,555.8` (`34.7v`) | `-5.2%` |
| **32K Burst `C=32`** (`64/64` reqs) | **`2,706.3 tok/s`** | `2,498.1 tok/s` | `-7.7%` |

### D. Memory, Startup, Cold Prefill & Fidelity (`600W OC`, `0` Tuning Env Vars)

| Metric | Non-F2 | Pure-F2 | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Loaded VRAM / KV Budget (per GPU)** | `92.58 / 1.90 GiB` | `88.11 / 6.37 GiB` | `-4.47 GiB/GPU` |
| **Static All-VRAM KV (Scratch-Lent)** | **`9,159,552` (`9.16M`, `512` snaps)** | **`25,350,528` (`25.35M`, `1,787` snaps)** | **`2.77×` Static KV** |
| **Cold Startup (`MTP-7` / `MTP-5`)** | `48.0 s` / `46.8 s` | **`46.9 s` / `45.5 s`** | `-1.1 s` / `-1.3 s` |
| **Cold Prefill `64K / 128K` (Client `tok/s`)** | **`74.1K / 74.6K`** (`Srv 75.0K / 75.1K`) | **`66.3K / 66.4K`** (`Srv 66.8K / 66.8K`) | `-10.6%` / `-11.0%` |
| **Cold Prefill `256K / 512K` (Client `tok/s`)** | **`74.4K` / —** (`Srv 74.9K`) | **`65.8K / 63.7K`** (`96.0%` flat to `512K`) | Flat to `512K` |
| **Fidelity (`--suite lil` `ood15` `KL_tail`)** | **`0.00983`** repeat (`0.01032` primary, `Top-5 100%`) | **`0.00986`** (`Top-5 100%`) | Parity (`0-ULP` weights) |
| **Estonia `134K` (`20@C=16`, `seed=42`)** | **`20/20` (`100%`)** | **`20/20` (`100%`)** | `0` errors · `0` Xids |

### E. Power & Thermals (`600W OC`, `+900 MHz` Curve, `2,842 MHz` Peak, Per GPU)

| Workload (`600W OC`, per GPU) | Non-F2 (`avg` / `peak` / `max °C`) | Pure-F2 (`avg` / `peak` / `max °C`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Decode `30s` `MTP-7`** *(32K+128K; active `>120W`)* | **`349.7 W`** (`369.7 W` act) / `600.7 W`* / `78°C` | **`430.8 W`** (`451.7 W` act) / `600.9 W`* / `90°C` | `+81.1 W` / `+12°C` |
| **Decode `30s` `MTP-5`** *(32K+128K; active `>120W`)* | **`352.1 W`** (`370.4 W` act) / `601.6 W`* / `77°C` | **`417.0 W`** (`452.7 W` act) / `601.7 W`* / `88°C` | `+64.9 W` / `+11°C` |
| **Decode `32K` Burst `MTP-7` / `MTP-5`** | **`323.8 / 286.5 W`** / `438.1 W` / `75°C` | **`345.0 / 394.6 W`** / `541.1 W` / `86°C` | `+21–108 W` / `+11°C` |
| **Tetris Codegen (`2×`)** | **`337.5 W`** / `356.6 W` / `67°C` | **`404.3 W`** / `433.7 W` / `77°C` | `+66.8 W` / `+10°C` |
| **Cold Prefill (`1K–256K/512K`)** | **`237.5 W`** (`302.4 W` act) / `601.7 W` / `75°C` | **`311.1 W`** (`346.9 W` act) / `606.7 W` / `83°C` | `+73.6 W` / `+8°C` |

*\*`600 W` peaks in the combined `30s` sweeps occur during the `128K` scout prefill between cells; pure `32K` decode (`30s/2048` `32K` only) peaks at `429.7 W` (`69°C`) on Non-F2 and `542.4 W` (`81°C`) on Pure-F2.*

### Choosing a Variant
- **Pick Native MXFP4 (`Non-F2`, `9.16M` KV)** for peak single-stream and burst speed (`398.8 tok/s` `8192`-tok / `442.1 tok/s` `256`-tok, `2,824.3 tok/s` `C=32` burst, `639.6 tok/s` Tetris E2E), lowest power/thermals (`~350 W` avg, `<= 78°C`), and fastest cold prefill (`75.1K tok/s` server at `128K`).
- **Pick Lossless Pure-F2 (`25.35M` KV)** for **`2.77×` static KV capacity**, `1,787` prefix snapshots, heavy multi-tenant long-context concurrency (`2,432.1 tok/s` `30s/2048` `C=32`, `2,562.2 tok/s` `20s/256` `C=32`), and flat `512K` cold prefill (`63.7K tok/s` client).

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
