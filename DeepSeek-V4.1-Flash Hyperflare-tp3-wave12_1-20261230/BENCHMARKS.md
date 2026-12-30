# Benchmarks, Fidelity, and Qualification Logs — Wave 12.1 (`v0.8.0`)

← Back to [README.md](README.md) · See also [EXPORT.md](EXPORT.md) · [PATCHES.md](PATCHES.md)

All Wave 10B and Wave 12.1 measurements below ran on the same host (`3× RTX PRO 6000 Blackwell`, `ECC OFF`, Threadripper PRO 7965WX, `251 GiB` DDR5) at **`600W OC`** (`1200..2850 MHz`, `+900 MHz` core / `+6000 MHz` effective GDDR7, `188.8 GiB` FP8 RAM Engram, `12G` host prefix cache, `--memory-limit -16M`, `--kv-cache-extend off`, `--scheduler-policy interactive`, zero tuning env vars). Structured source data parsed directly from the qualification JSONs and telemetry CSVs is archived in [bench/summary_wave12_1.json](bench/summary_wave12_1.json).

---

## 1. Wave 10B vs. Wave 12.1 Comparison

### Native MXFP4 (`Non-F2`): Wave 10B vs. Wave 12.1

| Metric | Wave 10B Non-F2 (`d=7` / `d=5`) | **Wave 12.1 Non-F2 (`MTP-5`, 1:1)** | **Wave 12.1 Non-F2 (`MTP-7`, Headline)** |
|---|---:|---:|---:|
| **Max Concurrency / MTP Depth** | `C=32` / `d=5,7` (1 core) | `C=32` / **`d=5`** (1 core) | `C=32` / **`d=7`** (1 core) |
| **Resident VRAM / KV Budget (per GPU)** | `92.57 / 1.90 GiB` | **`92.58 / 1.89 GiB`** | **`92.58 / 1.90 GiB`** |
| **Static All-VRAM KV Tokens** | `9,196,800` (`9.20M` `v0.8.0`) | **`9,159,552` (`9.16M`)** | **`9,159,552` (`9.16M`)** |
| **KV Pages (Scratch-Lent) / Snapshots** | `23,950` (`+6,998`) / `513` | **`23,853` (`+6,988`) / `512`** | **`23,853` (`+6,988`) / `512`** |
| **Cold Startup (`188.8 GiB` RAM Engram)** | `80.9 s` / `86.1 s` | **`46.8 s`** (`-45.6%` vs W10B) | **`48.0 s`** (`-40.7%` vs W10B) |
| **30s/2048 `32K C=32` (`tok/s` · `v/s`)** | `2,507.1` (`44.2v`) | **`2,641.4`** (`42.0v`) | **`2,641.0`** (`42.0v`, `+5.3%`) |
| **30s/8192 `32K C=32` (`tok/s` · `v/s`)** | `2,493.5` / `2,492.7` | **`2,628.0`**† (`39.4v`, `+5.4%`) | **`2,621.8`** (`41.2v`, `+5.1%`) |
| **20s/256 `32K C=1` (`tok/s` · `v/s` · `acc`)** | `428.8` / `433.5` | **`433.1`** (`148.7v`, `2.92`) | **`442.1`** (`149.1v`, `2.97`) |
| **20s/256 `32K C=16` (`tok/s` · `v/s` · `acc`)** | `1,940.9` / `1,955.0` | **`1,930.8`** (`54.6v`, `2.39`) | **`1,960.1`** (`51.3v`, `2.59`) |
| **20s/256 `32K C=32` (`tok/s` · `v/s` · `acc`)** | `2,619.1` / `2,630.1` | **`2,697.0`** (`38.4v`, `2.48`) | **`2,661.2`** (`39.1v`, `2.41`) |
| **32K Burst/E2E (`C=16 / C=32`, `tok/s`)** | `1,910.5 / 1,666.3` (`d=7`) | **`2,030.5 / 2,706.3`** (`+100.2%`) | **`2,031.4 / 2,824.3`** (`+69.5%`) |
| **Tetris App E2E / MAX (`tok/s`)** | `611.23 / 913.54` | — (run at `d=7`) | **`639.62 / 903.59`** |
| **Cold Prefill `8K / 32K / 64K` (Client)** | `54.4K / 70.3K / 70.3K` | — (run at `d=7`) | **`55.4K / 71.2K / 74.1K`** |
| **Cold Prefill `128K / 256K` (Client)** | `74.1K / 73.6K` | — (run at `d=7`) | **`74.6K / 74.4K`** |
| **`--suite lil` `ood15` KLD (`KL_tail`)** | `0.00975` (`Top-5 100%`) | **`0.01087`** (`Top-5 100%`) | **`0.00983`** repeat (`0.01032` prim) |
| **Estonia 134K Coherence** | `20/20` (`100%`) | — (run at `d=7`) | **`20/20` (`100%`)** |

### Lossless Pure-F2 (`3.80 bpw + CSF v2a`): Wave 10B vs. Wave 12.1

| Metric | Wave 10B Pure-F2 (`d=7` / `d=5`) | **Wave 12.1 Pure-F2 (`MTP-5`, 1:1)** | **Wave 12.1 Pure-F2 (`MTP-7`, Headline)** |
|---|---:|---:|---:|
| **Max Concurrency / MTP Depth** | `C=32` / `d=5,7` (1 core) | `C=32` / **`d=5`** (1 core) | `C=32` / **`d=7`** (1 core) |
| **Resident VRAM / KV Budget (per GPU)** | `88.10 / 6.38 GiB` | **`88.11 / 6.36–6.37 GiB`** | **`88.11 / 6.37 GiB`** |
| **Static All-VRAM KV Tokens** | `25,405,824` (`25.41M` `v0.8.0`) | **`25,350,528` (`25.35M`)** | **`25,350,528` (`25.35M`)** |
| **KV Pages (Scratch-Lent) / Snapshots** | `66,161` (`+6,997`) / `1,791` | **`66,017` (`+6,967`) / `1,787`** | **`66,017` (`+6,967`) / `1,787`** |
| **Cold Startup (`188.8 GiB` RAM Engram)** | `78.5 s` / `84.2 s` | **`45.5 s`** (`-46.0%` vs W10B) | **`46.9 s`** (`-40.3%` vs W10B) |
| **30s/2048 `32K C=32` (`tok/s` · `v/s`)** | `2,223.1` (`39.5v`) | **`2,386.5`** (`38.9v`) | **`2,432.1`** (`39.3v`, **`+9.4%`**) |
| **30s/8192 `32K C=32` (`tok/s` · `v/s`)** | `2,252.3` / `2,248.2` | **`2,401.4`** (`39.2v`, `+6.8%`) | **`2,383.3`** (`39.2v`, `+5.8%`) |
| **20s/256 `32K C=1` (`tok/s` · `v/s` · `acc`)** | `399.9` / `402.9` | **`403.8`** (`135.7v`, `2.98`) | **`409.9`** (`133.3v`, `3.08`) |
| **20s/256 `32K C=16` (`tok/s` · `v/s` · `acc`)** | `1,872.3` / `1,816.2` | **`1,916.9`** (`48.5v`, `2.65`) | **`1,788.0`** (`50.1v`, `2.43`) |
| **20s/256 `32K C=32` (`tok/s` · `v/s` · `acc`)** | `2,309.7` / `2,346.6` | **`2,555.8`** (`34.7v`, `2.55`, `+8.9%`) | **`2,562.2`** (`34.8v`, `2.54`, **`+10.9%`**) |
| **32K Burst/E2E (`C=16 / C=32`, `tok/s`)** | `1,805.5 / 2,318.2` (`d=7`) | **`1,910.3 / 2,498.1`** (`+7.6%`) | **`1,803.6 / 2,499.0`** (`+7.8%`) |
| **Tetris App E2E / MAX (`tok/s`)** | `576.82 / 819.66` | — (run at `d=7`) | **`604.67 / 829.06`** |
| **Cold Prefill `8K / 32K / 64K` (Client)** | `49.6K / 63.9K / 63.6K` | — (run at `d=7`) | **`49.8K / 64.3K / 66.3K`** |
| **Cold Prefill `128K / 256K / 512K` (Client)** | `66.1K / 65.6K / 63.6K` | — (run at `d=7`) | **`66.4K / 65.8K / 63.7K`** |
| **`--suite lil` `ood15` KLD (`KL_tail`)** | `0.00864` (`Top-5 100%`) | — (run at `d=7`) | **`0.00986`** (`Top-5 100%`) |
| **Estonia 134K Coherence** | `20/20` (`100%`) | — (run at `d=7`) | **`20/20` (`100%`)** |

*†During the initial `30s/8192` `MTP-5` sweep on Non-F2, cell `32K C=32` triggered `llm-decode-bench`'s loop heuristic (`ERROR: loop`). A dedicated 3-arm `32K` long-output loop control (`C=32`, `max_tokens=4096`, `96` streams across exact LDB padding with `ignore_eos=True`/`False` and non-repeating 32K context) produced `0` loops and `0` errors (`2,540.9 / 2,529.2 / 2,512.2 tok/s`), and the verified replacement `30s/8192 32K C=32` cell completed cleanly at `2,628.0 tok/s` (`39.4 v/s`, `2.25 acc`, `0` loops, `0` errors).*

---

## 2A. Standard `30s` Decode Baselines on Wave 12.1 (`v0.8.0`, `600W OC`)

Measured directly on the Wave 12.1 `v0.8.0` `flare` binary across both cores (`Non-F2` `9,159,552` KV / `512` snaps; `Pure-F2` `25,350,528` KV / `1,787` snaps; `XID_DELTA=0`). We report both **`lil-bench`-matched (`--duration 30 --max-tokens 2048`)** and **raw `llm_decode_bench.py` default (`--duration 30 --max-tokens 8192`)** alongside the `20s / 256`-tok matched-to-prior tables in Section 2B.

### 1A. `lil-bench`-Matched Baseline — `MTP-7` (`--duration 30 --max-tokens 2048`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=4` (`tok/s` · `v/s` · `acc`) | `C=8` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|---:|---:|
| **Non-F2 `32K`** | `369.5` (`166.5v` · `2.22`) | **`859.6`** (`100.4v` · `2.19`) | **`1,311.1`** (`73.6v` · `2.29`) | `1,845.6` (`53.5v` · `2.25`) | **`2,641.0`** (`42.0v` · `2.19`) |
| **Non-F2 `128K`** | **`372.9`** (`165.3v` · `2.26`) | — | `1,298.3` (`74.6v` · `2.24`) | **`1,868.4`** (`53.4v` · `2.25`) | `2,616.4` (`42.1v` · `2.19`) |
| **Pure-F2 `32K`** | `340.3` (`151.6v` · `2.24`) | **`828.0`** (`94.8v` · `2.23`) | `1,215.9` (`70.2v` · `2.23`) | `1,721.9` (`51.5v` · `2.21`) | **`2,432.1`** (`39.3v` · `2.19`) |
| **Pure-F2 `128K`** | **`345.8`** (`150.0v` · `2.31`) | — | **`1,223.1`** (`68.5v` · `2.29`) | **`1,722.1`** (`51.6v` · `2.21`) | `2,414.6` (`41.2v` · `2.19`) |

### 1B. `lil-bench`-Matched Baseline — `MTP-5` (`--duration 30 --max-tokens 2048`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|
| **Non-F2 `32K`** | **`366.9`** (`166.9v` · `2.20`) | **`1,848.7`** (`55.9v` · `2.20`) | **`2,641.4`** (`42.0v` · `2.20`) |
| **Pure-F2 `32K`** | `336.6` (`155.5v` · `2.16`) | `1,748.6` (`53.5v` · `2.20`) | `2,386.5` (`38.9v` · `2.18`) |

### 2A. Raw `llm_decode_bench.py` Default Baseline — `MTP-7` (`--duration 30 --max-tokens 8192`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=8` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** | **`398.8`** (`163.0v` · `2.45`) | `1,282.1` (`70.9v` · `2.35`) | **`1,831.6`** (`51.9v` · `2.30`) | `2,621.8` (`41.2v` · `2.22`) |
| **Non-F2 `128K`** | `377.2` (`165.8v` · `2.28`) | **`1,288.1`** (`71.9v` · `2.33`) | `1,831.4` (`52.2v` · `2.29`) | **`2,622.1`** (`43.6v` · `2.22`) |
| **Pure-F2 `32K`** | **`353.9`** (`149.7v` · `2.37`) | **`1,238.2`** (`68.0v` · `2.38`) | **`1,732.9`** (`48.8v` · `2.30`) | **`2,383.3`** (`39.2v` · `2.21`) |
| **Pure-F2 `128K`** | **`353.9`** (`149.6v` · `2.37`) | `1,202.0` (`67.8v` · `2.32`) | `1,677.4` (`51.6v` · `2.24`) | `2,379.2` (`38.0v` · `2.21`) |

### 2B. Raw `llm_decode_bench.py` Default Baseline — `MTP-5` (`--duration 30 --max-tokens 8192`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=8` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** | `391.1` (`165.0v` · `2.37`) | **`1,294.9`** (`71.9v` · `2.34`) | `1,842.9` (`52.4v` · `2.30`) | **`2,628.0`**† (`39.4v` · `2.25`) |
| **Non-F2 `128K`** | **`393.1`** (`163.5v` · `2.40`) | `1,281.7` (`72.9v` · `2.33`) | **`1,859.1`** (`52.1v` · `2.31`) | `2,610.8` (`42.2v` · `2.23`) |
| **Pure-F2 `32K`** | `351.1` (`149.7v` · `2.34`) | **`1,227.9`** (`67.9v` · `2.35`) | **`1,735.5`** (`50.9v` · `2.29`) | **`2,401.4`** (`39.2v` · `2.21`) |
| **Pure-F2 `128K`** | **`352.2`** (`147.9v` · `2.38`) | `1,203.0` (`68.9v` · `2.29`) | `1,731.9` (`49.3v` · `2.29`) | `2,387.1` (`37.1v` · `2.21`) |

---

## 2B. Wave 12.1 Head-to-Head — Matched-to-Prior (`20s / 256` tok) & Codegen

### 1. Matched-to-Prior (`20s / 256` tok) & Codegen — `MTP-7` (Headline)

| Metric (`600W OC`, `MTP-7`) | Non-F2 (`gb202-tp3-202612300123`) | Pure-F2 (`gb202-tp3-202612300241`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Fixed Device Allocation / Rank** | `92.30 GiB` (`170` graphs/rank) | `87.82 GiB` (`170` graphs/rank) | `-4.48 GiB` |
| **Loaded VRAM / KV Budget (per GPU)** | `92.58 / 1.90 GiB` | `88.11 / 6.37 GiB` | `-4.47 GiB` |
| **Static All-VRAM KV (`GiB` / Tokens)** | `7.9 GiB` / `9,159,552` (`9.16M`) | `21.3 GiB` / **`25,350,528` (`25.35M`)** | **`2.77×`** |
| **KV Pages (`+` Scratch-Lent) / Snapshots** | `23,853` (`+6,988`) / `512` | `66,017` (`+6,967`) / `1,787` | `3.49×` snaps |
| **Cold Startup Time (`188.8 GiB` RAM Engram)** | `48.0 s` | **`46.9 s`** | `-1.1 s` |
| **32K Sustained `C=1`** (`tok/s` · `v/s` · `acc`) | **`442.1`** (`149.1v` · `2.97`) | `409.9` (`133.3v` · `3.08`) | `-7.3%` |
| **32K Sustained `C=1` p50 TTFT / ITL** | `11.6 ms` / `2.19 ms` | `11.6 ms` / `2.40 ms` | `+0.21 ms` ITL |
| **32K Sustained `C=16`** (`tok/s` · `v/s` · `acc`) | **`1,960.1`** (`51.3v` · `2.59`) | `1,788.0` (`50.1v` · `2.43`) | `-8.8%` |
| **32K Sustained `C=16` Per-Req (`tok/s`)** | `122.5` | `111.7` | `-8.8%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s` · `acc`) | **`2,661.2`** (`39.1v` · `2.41`) | `2,562.2` (`34.8v` · `2.54`) | `-3.7%` |
| **32K Sustained `C=32` Per-Req (`tok/s`)** | `83.2` | `80.1` | `-3.7%` |
| **32K Burst/E2E `C=1` (`2/2` reqs)** | **`405.9 tok/s`** (`TTFT 11.4 ms`) | `338.3 tok/s` (`TTFT 11.5 ms`) | `-16.7%` |
| **32K Burst/E2E `C=16` (`32/32` reqs)** | **`2,031.4 tok/s`** (`TTFT 75.5 ms`) | `1,803.6 tok/s` (`TTFT 71.9 ms`) | `-11.2%` |
| **32K Burst/E2E `C=32` (`64/64` reqs)** | **`2,824.3 tok/s`** (`p50 173.8 / p99 233.2 ms`) | `2,499.0 tok/s` (`p50 184.0 / p99 255.2 ms`) | `-11.5%` |
| **Coding Peak `cc1` (`5/5`, `0` CJK)** | **`591.5`** med / `579.9` mean / **`607.6`** max | `514.7` med / `527.4` mean / `582.7` max | `-13.0%` med |
| **Tetris Codegen Run 1 (E2E / MAX)** | **`630.32` / `896.43 tok/s`** (`44,330` tok, `70.3s`) | `604.67` / `823.48 tok/s` (`51,860` tok, `85.8s`) | `-4.1%` E2E |
| **Tetris Codegen Run 2 (E2E / MAX)** | **`639.62` / `903.59 tok/s`** (`44,869` tok, `70.1s`) | `590.72` / `829.06 tok/s` (`50,932` tok, `86.2s`) | `-7.6%` E2E |

### 2. Matched-to-Prior (`20s / 256` tok) — `MTP-5` (1:1 vs. Wave 10B)

| Metric (`600W OC`, `MTP-5`) | Non-F2 (`gb202-tp3-202612300123`) | Pure-F2 (`gb202-tp3-202612300241`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Cold Startup Time (`188.8 GiB` RAM Engram)** | `46.8 s` | **`45.5 s`** | `-1.3 s` |
| **32K Sustained `C=1`** (`tok/s` · `v/s` · `acc`) | **`433.1`** (`148.7v` · `2.92`) | `403.8` (`135.7v` · `2.98`) | `-6.8%` |
| **32K Sustained `C=1` p50 TTFT / ITL** | `11.5 ms` / `2.21 ms` | `11.6 ms` / `2.40 ms` | `+0.19 ms` ITL |
| **32K Sustained `C=16`** (`tok/s` · `v/s` · `acc`) | **`1,930.8`** (`54.6v` · `2.39`) | `1,916.9` (`48.5v` · `2.65`) | `-0.7%` |
| **32K Sustained `C=16` Per-Req (`tok/s`)** | `120.7` | `119.8` | `-0.7%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s` · `acc`) | **`2,697.0`** (`38.4v` · `2.48`) | `2,555.8` (`34.7v` · `2.55`) | `-5.2%` |
| **32K Sustained `C=32` Per-Req (`tok/s`)** | `84.3` | `79.9` | `-5.2%` |
| **32K Burst/E2E `C=1` (`2/2` reqs)** | **`405.5 tok/s`** (`TTFT 11.5 ms`) | `338.2 tok/s` (`TTFT 11.6 ms`) | `-16.6%` |
| **32K Burst/E2E `C=16` (`32/32` reqs)** | **`2,030.5 tok/s`** (`TTFT 73.5 ms`) | `1,910.3 tok/s` (`TTFT 71.5 ms`) | `-5.9%` |
| **32K Burst/E2E `C=32` (`64/64` reqs)** | **`2,706.3 tok/s`** (`p50 175.7 / p99 237.8 ms`) | `2,498.1 tok/s` (`p50 137.0 / p99 477.4 ms`) | `-7.7%` |

---

## 3. Standalone Cold Prefill (`1K` to `256K / 512K`)

Measured immediately after `32K` LDB at `600W OC` (`C=1`, `MTP-7` boot) after cooling GPUs below `52°C`. **Client `tok/s`** = `prompt_tokens / TTFT`; **Server `tok/s`** = `prometheus:flare_gpu_prefill`.

| Context | Non-F2 Client `tok/s` | Non-F2 Server `tok/s` | Non-F2 TTFT (`N`) | Pure-F2 Client `tok/s` | Pure-F2 Server `tok/s` | Pure-F2 TTFT (`N`) | Pure-F2 vs. Non-F2 (Client) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1K`** | `12,864` | `13,393` | `0.079 s` (`11`) | `11,949` | `12,509` | `0.086 s` (`11`) | `-7.1%` |
| **`2K`** | `21,217` | `22,162` | `0.096 s` (`11`) | `19,620` | `20,447` | `0.104 s` (`11`) | `-7.5%` |
| **`4K`** | `34,374` | `35,685` | `0.119 s` (`11`) | `30,711` | `31,825` | `0.133 s` (`11`) | `-10.7%` |
| **`6K`** | `42,982` | `44,413` | `0.143 s` (`11`) | `38,391` | `39,527` | `0.160 s` (`11`) | `-10.7%` |
| **`8K`** | `55,431` | `57,688` | `0.148 s` (`11`) | `49,838` | `51,322` | `0.164 s` (`11`) | `-10.1%` |
| **`32K`** | `71,214` | `72,651` | `0.460 s` (`11`) | `64,303` | `65,115` | `0.510 s` (`7`) | `-9.7%` |
| **`64K`** | **`74,123`** | **`75,035`** | **`0.884 s`** (`7`) | **`66,286`** | **`66,789`** | **`0.989 s`** (`7`) | `-10.6%` |
| **`128K`** | **`74,573`** | **`75,125`** | **`1.758 s`** (`5`) | **`66,404`** | **`66,793`** | **`1.974 s`** (`5`) | `-11.0%` |
| **`256K`** | **`74,425`** | **`74,851`** | **`3.522 s`** (`3`) | **`65,774`** | **`66,054`** | **`3.986 s`** (`3`) | `-11.6%` |
| **`512K`** | — | — | — | **`63,722`** | **`63,934`** | **`8.228 s`** (`2`) | `96.0%` flat vs `128K` |

*Relative to Wave 10B (`64K`: `70,271` Non-F2 / `63,595` Pure-F2), deduplicated host embedding gather plus `188`-SM prefill lifts `64K` cold prefill by `+5.5%` on Non-F2 and `+4.2%` on Pure-F2.*

---

## 4. Logit Fidelity, Coherence, and Thermals

### Exact Logit Fidelity (`--suite lil`, `4,416` Probes vs. Stock Upstream Main Control)

| Split / Domain | Positions | Non-F2 `MTP-7` Repeat (`Primary`) `KL_tail` | Non-F2 `MTP-7` Repeat Top-1 / Top-5 | Non-F2 `MTP-5` `KL_tail` (Top-1 / Top-5) | Pure-F2 `MTP-7` `KL_tail` | Pure-F2 `MTP-7` Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| `ood15` — `code_python` | `192` | `0.00199` (`0.00257`) | `99.48% / 100.00%` | `0.00399` (`99.48% / 100.00%`) | `0.00191` | `99.48% / 100.00%` |
| `ood15` — `code_rust` | `256` | `0.00777` (`0.00899`) | `98.05% / 100.00%` | `0.00814` (`97.27% / 100.00%`) | `0.00722` | `96.48% / 100.00%` |
| `ood15` — `prose_docs` | `256` | `0.01363` (`0.01338`) | `94.53% / 100.00%` | `0.01489` (`94.14% / 100.00%`) | `0.01376` | `94.14% / 100.00%` |
| `ood15` — `prose_paper` | `256` | `0.01399` (`0.01440`) | `94.92% / 100.00%` | `0.01475` (`93.36% / 100.00%`) | `0.01455` | `92.97% / 100.00%` |
| **`ood15` Aggregate** | **`960`** | **`0.00983`** (`0.01032`, `PPL 4.034`) | **`96.56% / 100.00%`** | **`0.01087`** (`95.83% / 100.00%`, `PPL 4.048`) | **`0.00986`** (`PPL 4.035`) | **`95.52% / 100.00%`** |
| `zf_2k_s16` | `2,048` | `0.06696` (`0.08130`) | `88.38% / 97.95%` | `0.07419` (`89.21% / 98.54%`) | `0.07401` | `88.77% / 98.19%` |
| `zf_8k_s64` | `1,024` | `0.15697` (`0.17108`) | `82.62% / 95.61%` | `0.17108` (`80.66% / 94.63%`) | `0.13999` | `80.96% / 95.61%` |
| `2k_decode1_exact` | `256` | `0.14674` (`0.18076`) | `84.38% / 96.48%` | `0.16748` (`83.98% / 96.88%`) | `0.15384` | `83.20% / 97.66%` |
| `8k_decode1_exact` | `128` | `0.22159` (`0.19887`) | `81.25% / 95.31%` | `0.17027` (`79.69% / 98.44%`) | `0.19590` | `82.03% / 95.31%` |

*(Reference native `ood15` perplexity: `4.067`. Non-F2 primary `MTP-7` `ood15` Top-1 / Top-5 = `95.73% / 100.00%`, `PPL 4.013`.)*

### Long-Context Multi-Stream Coherence (`Estonia 134K`, `20` Runs @ `C=16`, `seed=42`)

| Variant | Pass Rate | Errors / Truncated | Avg Completion Tokens | Avg TTFT | Aggregate Gen `tok/s` | Mean Per-Req Gen `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| **Wave 12.1 Non-F2 (`MTP-7`)** | **`20 / 20` (`100.0%`)** | `0 / 0` | `669.1` | `0.175 s` | `159.2` | `162.3` |
| **Wave 12.1 Pure-F2 (`MTP-7`)** | **`20 / 20` (`100.0%`)** | `0 / 0` | `736.1` | `0.153 s` | `146.1` | `147.6` |

### Power, Thermals, and Reliability (`600W OC`, `+900 MHz` Curve, `2,842 MHz` Peak)

Recorded at 1 Hz per GPU across all Wave 12.1 qualification workloads (`active` excludes `< 120 W` inter-phase idle gaps):

| Workload (`600W OC`, per GPU) | Non-F2 Avg (`Active`) | Non-F2 Peak / Max Temp | Pure-F2 Avg (`Active`) | Pure-F2 Peak / Max Temp |
|---|---:|---:|---:|---:|
| **Decode `30s` `MTP-7` (`32K + 128K`)** | **`349.7 W`** (`369.7 W`) | `600.7 W`* / `78°C` | **`430.8 W`** (`451.7 W`) | `600.9 W`* / `90°C` |
| **Decode `30s` `MTP-7` (`32K` only)** | **`338.6 W`** (`357.5 W`) | `429.7 W` / `69°C` | **`415.8 W`** (`438.1 W`) | `542.4 W` / `81°C` |
| **Decode `30s` `MTP-5` (`32K + 128K`)** | **`352.1 W`** (`370.4 W`) | `601.6 W`* / `77°C` | **`417.0 W`** (`452.7 W`) | `601.7 W`* / `88°C` |
| **Decode `30s` `MTP-5` (`32K` only)** | **`349.3 W`** (`370.2 W`) | `441.2 W` / `77°C` | **`421.9 W`** (`445.3 W`) | `553.4 W` / `88°C` |
| **Decode `32K` Burst `MTP-7`** | **`323.8 W`** (`355.7 W`) | `438.1 W` / `75°C` | **`345.0 W`** (`425.2 W`) | `531.6 W` / `83°C` |
| **Decode `32K` Burst `MTP-5`** | **`286.5 W`** (`353.8 W`) | `434.1 W` / `72°C` | **`394.6 W`** (`427.2 W`) | `541.1 W` / `86°C` |
| **Tetris Codegen (`2×`)** | **`337.5 W`** (`339.3 W`) | `356.6 W` / `67°C` | **`404.3 W`** (`405.5 W`) | `433.7 W` / `77°C` |
| **Cold Prefill (`1K–256K/512K`)** | **`237.5 W`** (`302.4 W`) | `601.7 W` / `75°C` | **`311.1 W`** (`346.9 W`) | `606.7 W` / `83°C` |

*\*`600 W` peaks in the combined `30s` sweeps come from the `128K` context scout prefill preceding decode.*

- **Headroom:** Pure `32K` decode and Tetris codegen peak at `441.2 W` (Non-F2) and `553.4 W` (Pure-F2) per GPU; `128K+` cold prefill touches the `600 W` board power cap.
- **Reliability:** `XID_DELTA=0` across both exports, all qualification sweeps, and the export-matched `TP=3` kernel gate.

---

## 5. Qualification Scope and Unrun Checks

- **Qualified:** Both Wave 12.1 cores (`gb202-tp3-202612300123` Non-F2 and `gb202-tp3-202612300241` Pure-F2) at `600W OC` on the Wave 12.1 `v0.8.0` runtime across:
  - `30s / 2048` (`lil-bench` matched: `32K × C=1,4,8,16,32` + `128K × C=1,8,16,32` at `MTP-7`; `32K × C=1,16,32` at `MTP-5`),
  - `30s / 8192` (LDB default: `32K, 128K × C=1,8,16,32` at both `MTP-7` and `MTP-5`, with verified replacement cell + 3-arm 96-stream loop control for Non-F2 `32K C=32` `MTP-5`),
  - `20s / 256` sustained + `2×` finite burst (`32K × C=1,16,32` at both `MTP-7` and `MTP-5`),
  - `cc1` Coding Peak (`5/5`, `MTP-7`) and `tetristest.py` (`2×`, `MTP-7`),
  - Cold prefill `1K–256K` (Non-F2) and `1K–512K` (Pure-F2) after `32K` decode,
  - `4,416`-probe `--suite lil` KLD (`MTP-7` on both cores, plus repeat `MTP-7` and `MTP-5` on Non-F2),
  - `Estonia 134K` `20@C=16` coherence (`MTP-7` on both cores),
  - Post-export manifest hygiene and `flare inspect` on both cores,
  - Export-matched 3-GPU `TP=3` kernel parity gate (`10/10` SASS-matched binaries, `98/98` CUPTI launch checks, reduced-grid parity across `188/180/160/144/128/124` SMs, and padded valid-token masking `0-ULP` parity).
- **Not run in this Wave 12.1 pass:** `0K` and `64K` `30s/2048` decode cells, `600W` stock-clock (`0/0`) serve benchmarks, `525W OC` serve sweeps, `512K` cold prefill on Non-F2, `1M`-token decode benchmarks, standalone `MTP-5` KLD on Pure-F2 inside this qualification directory, and vision accuracy re-runs (vision encoder path unchanged from prior qualification).

---

## 6. Benchmark Reproduction Commands

Run against a healthy local endpoint (`http://127.0.0.1:15015`):

```bash
# 1A. Standard 30s Baseline — lil-bench Matched (32K with cc1 coding peak, then 128K)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --contexts 32k --concurrency 1,4,8,16,32 \
  --max-tokens 2048 --duration 30 --coding-peak \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_30s_2048_32k.json

python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --contexts 128k --concurrency 1,8,16,32 \
  --max-tokens 2048 --duration 30 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_30s_2048_128k.json

# 1B. Standard 30s Baseline — Raw LDB Default (30s, 8192 max tokens, 32K/128K x C=1,8,16,32)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --contexts 32k,128k --concurrency 1,8,16,32 \
  --max-tokens 8192 --duration 30 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_30s_8192.json

# 1C. Matched-to-Prior 32K Decode (20s, 256 max tokens) + Burst/E2E (2x reqs/slot)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --contexts 32768 --concurrency 1,16,32 \
  --max-tokens 256 --duration 20 \
  --run-burst --burst-requests-per-concurrency 2 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_32k_burst.json

# 2. Standalone Cold Prefill (1K..128K and 256K..512K)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --prefill-only --prefill-contexts 1024,2048,4096,6144,8192,32768,65536,131072 \
  --display-mode plain --no-hw-monitor --no-resume \
  --output prefill_1k_128k.json

# Non-F2: 262144  |  Pure-F2: 262144,524288
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --prefill-only --prefill-contexts 262144,524288 \
  --display-mode plain --no-hw-monitor --no-resume \
  --output prefill_long.json

# 3. End-to-End Tetris Codegen (x2)
python -u tetristest.py --port 15015 > tetris_out.txt 2> tetris_err.log

# 4. Exact --suite lil KLD vs. Stock Upstream Main Control Reference
python -u eval_zero_floor_kld.py \
  --suite lil --mode eval \
  --tokenizer <CHECKPOINT_DIR>/tokenizer.json \
  --url http://127.0.0.1:15015 \
  --ref ref_stock_main_lil.json \
  --out kld_lil_vs_main.json --label wave12_1_vs_main

# 5. Estonia 134K Coherence Soak (20 runs @ C=16, seed=42)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 --model DeepSeek-V4.1-Flash \
  --test-profile estonia --profile-runs 20 --profile-concurrency 16 \
  --completion-stats-seed 42 --display-mode plain --no-hw-monitor --no-resume \
  --output coherence_estonia.json
```

---

## 7. Scrubbed Benchmark Logs & Summary Index

- **Structured JSON Summary:** [bench/summary_wave12_1.json](bench/summary_wave12_1.json)

| Suite | Wave 12.1 Non-F2 Logs | Wave 12.1 Pure-F2 Logs |
|---|---|---|
| **`lil-bench` (`30s / 2048` tok, `32K` + `cc1`, `MTP-7`)** | [ldb_30s_w12_1_nonf2_mtp7_2048_32k.log](bench/ldb_30s_w12_1_nonf2_mtp7_2048_32k.log) | [ldb_30s_w12_1_f2_mtp7_2048_32k.log](bench/ldb_30s_w12_1_f2_mtp7_2048_32k.log) |
| **`lil-bench` (`30s / 2048` tok, `128K`, `MTP-7`)** | [ldb_30s_w12_1_nonf2_mtp7_2048_128k.log](bench/ldb_30s_w12_1_nonf2_mtp7_2048_128k.log) | [ldb_30s_w12_1_f2_mtp7_2048_128k.log](bench/ldb_30s_w12_1_f2_mtp7_2048_128k.log) |
| **`lil-bench` (`30s / 2048` tok, `32K`, `MTP-5`)** | [ldb_30s_w12_1_nonf2_mtp5_2048.log](bench/ldb_30s_w12_1_nonf2_mtp5_2048.log) | [ldb_30s_w12_1_f2_mtp5_2048.log](bench/ldb_30s_w12_1_f2_mtp5_2048.log) |
| **LDB Default (`30s / 8192` tok, `32K/128K`, `MTP-7`)** | [ldb_30s_w12_1_nonf2_mtp7_8192.log](bench/ldb_30s_w12_1_nonf2_mtp7_8192.log) | [ldb_30s_w12_1_f2_mtp7_8192.log](bench/ldb_30s_w12_1_f2_mtp7_8192.log) |
| **LDB Default (`30s / 8192` tok, `32K/128K`, `MTP-5`)** | [ldb_30s_w12_1_nonf2_mtp5_8192.log](bench/ldb_30s_w12_1_nonf2_mtp5_8192.log) · [c32_replacement.log](bench/ldb_30s_w12_1_nonf2_mtp5_8192_c32_replacement.log) | [ldb_30s_w12_1_f2_mtp5_8192.log](bench/ldb_30s_w12_1_f2_mtp5_8192.log) |
| **Matched `LDB 32K` (`20s / 256` tok + Burst, `MTP-7`)** | [ldb_32k_burst_w12_1_nonf2_mtp7.log](bench/ldb_32k_burst_w12_1_nonf2_mtp7.log) | [ldb_32k_burst_w12_1_f2_mtp7.log](bench/ldb_32k_burst_w12_1_f2_mtp7.log) |
| **Matched `LDB 32K` (`20s / 256` tok + Burst, `MTP-5`)** | [ldb_32k_burst_w12_1_nonf2_mtp5.log](bench/ldb_32k_burst_w12_1_nonf2_mtp5.log) | [ldb_32k_burst_w12_1_f2_mtp5.log](bench/ldb_32k_burst_w12_1_f2_mtp5.log) |
| **Cold Prefill `1K–128K`** | [prefill_w12_1_nonf2_mtp7.log](bench/prefill_w12_1_nonf2_mtp7.log) | [prefill_w12_1_f2_mtp7.log](bench/prefill_w12_1_f2_mtp7.log) |
| **Cold Prefill `256K–512K`** | [prefill_long_w12_1_nonf2_mtp7.log](bench/prefill_long_w12_1_nonf2_mtp7.log) | [prefill_long_w12_1_f2_mtp7.log](bench/prefill_long_w12_1_f2_mtp7.log) |
| **`--suite lil` KLD (`4,416` probes, `MTP-7`)** | [primary](bench/kld_lil_w12_1_nonf2_mtp7_vs_main.log) · [repeat](bench/kld_lil_w12_1_nonf2_mtp7_repeat_vs_main.log) | [kld_lil_w12_1_f2_mtp7_vs_main.log](bench/kld_lil_w12_1_f2_mtp7_vs_main.log) |
| **`--suite lil` KLD (`4,416` probes, `MTP-5`)** | [kld_lil_w12_1_nonf2_mtp5_vs_main.log](bench/kld_lil_w12_1_nonf2_mtp5_vs_main.log) | — |
| **`Estonia 134K` (`20@C=16`, `MTP-7`)** | [coherence_estonia_w12_1_nonf2_mtp7.log](bench/coherence_estonia_w12_1_nonf2_mtp7.log) | [coherence_estonia_w12_1_f2_mtp7.log](bench/coherence_estonia_w12_1_f2_mtp7.log) |
