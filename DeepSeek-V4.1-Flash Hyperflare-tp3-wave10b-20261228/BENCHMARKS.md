# Benchmarks, Fidelity, and Qualification Logs — Wave 10B (`v0.8.0`)

← Back to [README.md](README.md) · See also [EXPORT.md](EXPORT.md) · [PATCHES.md](PATCHES.md)

All Wave 9.1, Wave 10A, and Wave 10B measurements below ran on the same host (`3× RTX PRO 6000 Blackwell`, `ECC OFF`, Threadripper PRO 7965WX, `251 GiB` DDR5) at **`600W OC`** (`1200..2850 MHz`, `+900 MHz` core / `+6000 MHz` effective GDDR7, `188.8 GiB` FP8 RAM Engram, `12G` host prefix cache, `--memory-limit -16M`, `--kv-cache-extend off`, `--scheduler-policy interactive`, zero tuning env vars). Wave 47.4 decode ran at `450W OC` (`C=16` max, `MTP-5`) and prefill at `600W OC`. Structured source data is archived in [bench/summary_wave10b.json](bench/summary_wave10b.json).

---

## 1. Cross-Release Progression (`Wave 47.4 → Wave 9.1 → Wave 10A → Wave 10B`)

### Native MXFP4 (`Non-F2`) Progression

| Metric | Wave 47.4 (`DCP=3`) | Wave 9.1 Non-F2 | Wave 10A Non-F2 (`R2-8`) | **Wave 10B Non-F2 (`MTP-5`, 1:1)** | **Wave 10B Non-F2 (`MTP-7`, Headline)** |
|---|---:|---:|---:|---:|---:|
| **Max Concurrency / MTP Depth** | `C=16` / `d=5` | `C=32` / `d=5` | `C=32` / `d=5` | `C=32` / **`d=5`** (1 core) | `C=32` / **`d=7`** (1 core) |
| **Resident VRAM / KV Budget (per GPU)** | `92.10 / 2.07 GiB` | `92.67 / 1.81 GiB` | `92.67 / 1.81 GiB` | **`92.60 / 1.87 GiB`** | **`92.60 / 1.87 GiB`** |
| **Static All-VRAM KV Tokens** | `7,296,000` (`7.30M`) | `6,160,128` (`6.16M`) | `8,606,976` (`8.61M`) | **`9,087,360` (`9.09M`)** | **`9,087,360` (`9.09M`)** |
| **KV Pages (Scratch-Lent) / Snapshots** | `19,000` (`0`) / `575` | `16,042` (`0`) / `485` | `22,414` (`+6,372`) / `485` | **`23,665` (`+6,940`) / `506`** | **`23,665` (`+6,940`) / `506`** |
| **32K Decode `C=1` (`tok/s` · `v/s` · `acc`)** | `395.4` (`155.0v`, `2.55`)* | `435.0` (`146.3v`, `2.98`) | `433.1` (`146.5v`, `2.96`) | **`433.5`** (`145.3v`, `2.99`) | **`428.8`** (`145.8v`, `2.94`) |
| **32K Decode `C=16` (`tok/s` · `v/s` · `acc`)** | `1,761.8` (`52.6v`, `2.26`)* | `2,011.3` (`52.2v`, `2.57`) | `1,990.6` (`52.9v`, `2.53`) | **`1,955.0`** (`50.4v`, `2.58`) | **`1,940.9`** (`51.4v`, `2.57`) |
| **32K Decode `C=32` (`tok/s` · `v/s` · `acc`)** | — (`C=16` max) | `2,676.9` (`38.7v`, `2.38`) | `2,683.4` (`38.4v`, `2.41`) | **`2,630.1`** (`37.2v`, `2.48`) | **`2,619.1`** (`36.2v`, `2.55`) |
| **32K Burst/E2E (`C=16 / C=32`, `tok/s`)** | — | `1,908.9 / 2,595.8` | `2,032.4 / 2,165.0` | **`2,029.5`** / `1,352.1`† | `1,910.5` / `1,666.3`† |
| **Tetris App E2E / MAX (`tok/s`)** | — | `621.12 / 780.34` | `630.93 / 791.83` | — (run at `d=7`) | **`611.23 / 913.54`** |
| **Cold Prefill `8K / 32K / 64K` (Client)** | `59.6K / 77.7K / 72.4K` | `54.9K / 70.3K / 72.9K` | `55.1K / 70.4K / 69.9K` | — (run at `d=7`) | **`54.4K / 70.3K / 70.3K`** |
| **Cold Prefill `128K / 256K` (Client)** | `77.5K / 76.2K` | `73.3K / 73.2K` | `19.6K / 19.4K`‡ | — (run at `d=7`) | **`74.1K / 73.6K`** |
| **`--suite lil` `ood15` KLD (`KL_tail`)** | — | `0.01002` | `0.00894` | — (run at `d=7`) | **`0.00975`** (`Top-5 100%`) |
| **Estonia 134K Coherence** | `60/60` (`100%`) | `20/20` (`100%`) | `20/20` (`100%`) | — (run at `d=7`) | **`20/20` (`100%`)** |

### Lossless Pure-F2 (`3.80 bpw + CSF v2a`) Progression

| Metric | Wave 9.1 Pure-F2 | Wave 10A Pure-F2 (`R2-8`) | **Wave 10B Pure-F2 (`MTP-5`, 1:1)** | **Wave 10B Pure-F2 (`MTP-7`, Headline)** |
|---|---:|---:|---:|---:|
| **Max Concurrency / MTP Depth** | `C=32` / `d=5` | `C=32` / `d=5` | `C=32` / **`d=5`** (1 core) | `C=32` / **`d=7`** (1 core) |
| **Resident VRAM / KV Budget (per GPU)** | `88.20 / 6.28 GiB` | `88.20 / 6.28 GiB` | **`88.12 / 6.35 GiB`** | **`88.12 / 6.35 GiB`** |
| **Static All-VRAM KV Tokens** | `22,369,536` (`22.37M`) | `24,772,608` (`24.77M`) | **`25,340,544` (`25.34M`)** | **`25,340,544` (`25.34M`)** |
| **KV Pages (Scratch-Lent) / Snapshots** | `58,254` (`0`) / `1,763` | `64,512` (`+6,258`) / `1,763` | **`65,991` (`+7,111`) / `1,783`** | **`65,991` (`+7,111`) / `1,783`** |
| **32K Decode `C=1` (`tok/s` · `v/s` · `acc`)** | `383.9` (`141.2v`, `2.72`) | `408.9` (`131.9v`, `3.11`) | **`402.9`** (`133.9v`, `3.01`) | **`399.9`** (`134.1v`, `2.99`) |
| **32K Decode `C=16` (`tok/s` · `v/s` · `acc`)** | `1,849.0` (`49.3v`, `2.51`) | `1,867.6` (`49.4v`, `2.54`) | `1,816.2` (`49.6v`, `2.46`) | **`1,872.3`** (`47.6v`, `2.69`) |
| **32K Decode `C=32` (`tok/s` · `v/s` · `acc`)** | `2,427.1` (`35.0v`, `2.40`) | `2,408.5` (`35.2v`, `2.38`) | **`2,346.6`** (`34.9v`, `2.42`) | `2,309.7` (`34.7v`, `2.40`) |
| **32K Burst/E2E (`C=16 / C=32`, `tok/s`)** | `1,804.4 / 2,497.4` | `1,804.1 / 2,498.7` | **`1,908.4 / 2,321.9`** | `1,805.5 /` **`2,318.2`** |
| **Tetris App E2E / MAX (`tok/s`)** | `550.04 / 716.54` | `546.59 / 719.92` | — (run at `d=7`) | **`576.82 / 819.66`** |
| **Cold Prefill `8K / 32K / 64K` (Client)** | `48.6K / 57.7K / 64.7K` | `48.7K / 62.8K / 64.4K` | — (run at `d=7`) | **`49.6K / 63.9K / 63.6K`** |
| **Cold Prefill `128K / 256K / 512K` (Client)** | `65.0K / 64.8K / 62.6K` | `64.9K / 64.6K / 62.5K` | — (run at `d=7`) | **`66.1K / 65.6K / 63.6K`** |
| **`--suite lil` `ood15` KLD (`KL_tail`)** | `0.00991` | `0.00953` | — (run at `d=7`) | **`0.00864`** (`Top-5 100%`) |
| **Estonia 134K Coherence** | `20/20` (`100%`) | `20/20` (`100%`) | — (run at `d=7`) | **`20/20` (`100%`)** |

*\*Wave 47.4 decode ran at `450W OC` (`C=16` max); prefill ran at `600W OC`.*
*†On Non-F2 (`506` shared snapshot slots, `+6,940` scratch-lent KV pages), `64`-request `C=32` bursts trigger occasional scratch-lending eviction transitions (`64/64` completed, `0` errors, TTFT p50 `181.3–253.9 ms`); Pure-F2 (`1,783` snapshots, `25.34M` KV) sustains `2,318.2–2,321.9 tok/s` burst without eviction pressure.*
*‡Wave 10A Non-F2 hit a warm-snapshot scratch-lending fallback after `32K` LDB; Wave 10B fixes snapshot eviction before large prefill, recovering `128K / 256K` prefill from `19.6K / 19.4K` to `74.1K / 73.6K tok/s`.*

---

## 2A. Standard `30s` Decode Baselines on Rebased `v0.8.0` `flare` (`600W OC`)

Measured directly on the **`v0.8.0` (`73a95ac8`) `flare` binary** across both Wave 10B cores (`Non-F2` `9,196,800` KV / `513` snaps; `Pure-F2` `25,405,824` KV / `1,791` snaps; `0` errors, `XID_DELTA=0`). We report both **`lil-bench`-matched (`--duration 30 --max-tokens 2048`)** and **raw `llm_decode_bench.py` default (`--duration 30 --max-tokens 8192`)** alongside the `20s / 256`-tok tables in Section 1–2B (which match the Dec 25 / Wave 9.1 release settings).

> **Why `20s / 256`-tok is reported alongside both `30s` baselines:**
> - **Purpose of `20s / 256`-tok (Sections 1 & 2B):** Matches the exact `--duration 20 --max-tokens 256` settings used in our previously published **Dec 25 (`Pure-F2`)** and **Dec 27 (`Wave 9.1`)** releases so cross-release deltas are strictly apples-to-apples (chosen originally to keep multi-variant GPU sweeps concise).
> - **Purpose of `30s / 2048` (`lil-bench`) and `30s / 8192` (LDB Default) (Sections 2A.1 & 2A.2):** Standard `30s` baseline measurements matching `lil-bench` and raw `llm_decode_bench.py` defaults.
> - **Observed difference:** At `max_tokens=256`, streams finish every `0.6–3s`, creating frequent request-restart TTFT bubbles (lowering hardware `verif/s` by `10–20%`) while sampling higher opening-paragraph MTP acceptance (`~2.55–3.00`, inflating raw `tok/s`). At `30s` with `2048` or `8192` tokens, decode lanes stay continuously packed (**`162.4 / 75.7 / 56.7 / 44.8 v/s`** Non-F2; **`152.2 / 69.9 / 53.3 / 39.8 v/s`** Pure-F2) and long-generation MTP acceptance stabilizes at **`~2.15–2.35`**, remaining flat from `0` to `128K` context.

### 1. `lil-bench`-Matched Baseline (`--duration 30 --max-tokens 2048`, `v0.8.0` `MTP-7`)

| Variant & Context (`600W OC`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=8` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|---:|
| **Non-F2 `0K`** | `365.7` (`162.4v` · `2.25`) | `1,269.2` (`73.4v` · `2.24`) | `1,826.4` (`54.5v` · `2.22`) | `2,511.6` (`44.5v` · `2.18`) |
| **Non-F2 `32K`** | `359.8` (`161.1v` · `2.23`) | `1,285.4` (`74.1v` · `2.23`) | `1,829.8` (`56.4v` · `2.20`) | `2,507.1` (`44.2v` · `2.17`) |
| **Non-F2 `64K`** | `365.0` (`161.0v` · `2.27`) | `1,278.0` (`75.7v` · `2.21`) | `1,830.3` (`55.3v` · `2.19`) | **`2,521.6`** (`44.8v` · `2.15`) |
| **Non-F2 `128K`** | **`372.3`** (`159.5v` · `2.33`) | **`1,288.2`** (`74.9v` · `2.23`) | **`1,831.9`** (`56.7v` · `2.17`) | `2,490.8` (`44.3v` · `2.14`) |
| **Pure-F2 `0K`** | `334.1` (`152.2v` · `2.19`) | `1,189.1` (`69.2v` · `2.22`) | **`1,714.4`** (`53.3v` · `2.19`) | **`2,239.1`** (`39.8v` · `2.16`) |
| **Pure-F2 `32K`** | `337.6` (`152.1v` · `2.22`) | **`1,196.7`** (`68.1v` · `2.27`) | `1,691.8` (`51.3v` · `2.20`) | `2,223.1` (`39.5v` · `2.17`) |
| **Pure-F2 `64K`** | `340.3` (`148.2v` · `2.30`) | `1,190.8` (`69.9v` · `2.21`) | `1,691.3` (`51.7v` · `2.20`) | `2,206.1` (`39.4v` · `2.16`) |
| **Pure-F2 `128K`** | **`344.0`** (`146.6v` · `2.35`) | `1,196.5` (`68.9v` · `2.23`) | `1,706.2` (`51.9v` · `2.19`) | `2,203.4` (`39.3v` · `2.14`) |

### 2A. Raw `llm_decode_bench.py` Default Baseline — `MTP-7` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-7`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=8` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|---:|
| **Non-F2 `32K`** | `372.2` (`161.6v` · `2.30`) | `1,267.2` (`71.3v` · `2.33`) | `1,803.3` (`52.9v` · `2.28`) | `2,493.5` (`43.6v` · `2.18`) |
| **Non-F2 `128K`** | **`377.2`** (`160.4v` · `2.35`) | `1,267.1` (`71.8v` · `2.33`) | **`1,804.7`** (`55.1v` · `2.25`) | **`2,526.0`** (`44.2v` · `2.18`) |
| **Pure-F2 `32K`** | **`344.4`** (`147.3v` · `2.34`) | `1,191.9` (`65.7v` · `2.34`) | **`1,695.4`** (`49.4v` · `2.36`) | **`2,252.3`** (`39.5v` · `2.17`) |
| **Pure-F2 `128K`** | `342.0` (`148.6v` · `2.30`) | **`1,197.2`** (`67.1v` · `2.33`) | `1,660.6` (`55.0v` · `2.26`) | `2,247.3` (`39.4v` · `2.16`) |

### 2B. Raw `llm_decode_bench.py` Default Baseline — `MTP-5` (`--duration 30 --max-tokens 8192`, `v0.8.0`)

| Variant & Context (`600W OC`, `MTP-5`) | `C=1` (`tok/s` · `v/s` · `acc`) | `C=16` (`tok/s` · `v/s` · `acc`) | `C=32` (`tok/s` · `v/s` · `acc`) |
|---|---:|---:|---:|
| **Non-F2 `32K`** | **`392.4`** (`160.3v` · `2.45`) | **`1,830.0`** (`54.0v` · `2.29`) | **`2,492.7`** (`43.5v` · `2.18`) |
| **Pure-F2 `32K`** | `337.4` (`149.8v` · `2.25`) | `1,706.7` (`51.5v` · `2.26`) | `2,248.2` (`39.4v` · `2.16`) |

---

## 2B. Wave 10B Head-to-Head — Matched-to-Prior (`20s / 256` tok, Apples-to-Apples with Dec 25 & Wave 9.1)

### 1. Matched-to-Prior (`20s / 256` tok) — `MTP-7` (Headline)

| Metric (`600W OC`, `MTP-7`) | Non-F2 (`gb202-tp3-202612280519`) | Pure-F2 (`gb202-tp3-202612280620`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Fixed Device Allocation / Rank** | `92.32 GiB` | `87.84 GiB` | `-4.48 GiB` |
| **Loaded VRAM / KV Budget (per GPU)** | `92.60 / 1.87 GiB` (`92.57` `v0.8.0`) | `88.12 / 6.35 GiB` (`88.10` `v0.8.0`) | `-4.48 GiB` |
| **Static All-VRAM KV (`GiB` / Tokens)** | `7.8 GiB` / `9,087,360` (`9.20M` `v0.8.0`) | `21.3 GiB` / **`25,340,544`** (`25.41M` `v0.8.0`) | **`2.79×`** |
| **KV Pages (`+` R2-8 Lent) / Snapshots** | `23,665` (`+6,940`) / `506` | `65,991` (`+7,111`) / `1,783` | `3.52×` snaps |
| **Cold Startup Time (`188.8 GiB` RAM Engram)** | `80.9 s` | **`78.5 s`** | `-2.4 s` |
| **32K Sustained `C=1`** (`tok/s` · `v/s` · `acc`) | **`428.8`** (`145.8v` · `2.94`) | `399.9` (`134.1v` · `2.99`) | `-6.7%` |
| **32K Sustained `C=1` p50 TTFT / ITL** | `11.6 ms` / `2.27 ms` | `11.7 ms` / `2.41 ms` | `+0.14 ms` ITL |
| **32K Sustained `C=16`** (`tok/s` · `v/s` · `acc`) | **`1,940.9`** (`51.4v` · `2.57`) | `1,872.3` (`47.6v` · `2.69`) | `-3.5%` |
| **32K Sustained `C=16` Per-Req (`tok/s`)** | `121.3` | `117.0` | `-3.5%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s` · `acc`) | **`2,619.1`** (`36.2v` · `2.55`) | `2,309.7` (`34.7v` · `2.40`) | `-11.8%` |
| **32K Sustained `C=32` Per-Req (`tok/s`)** | `81.8` | `72.2` | `-11.8%` |
| **32K Burst/E2E `C=1` (`2/2` reqs)** | **`406.1 tok/s`** | `337.9 tok/s` | `-16.8%` |
| **32K Burst/E2E `C=16` (`32/32` reqs)** | **`1,910.5 tok/s`** | `1,805.5 tok/s` | `-5.5%` |
| **32K Burst/E2E `C=32` (`64/64` reqs)** | `1,666.3 tok/s` | **`2,318.2 tok/s`** | **`+39.1%`** |
| **Tetris Codegen (`1×` E2E / MAX)** | **`611.23` / `913.54 tok/s`** (`52,362` tok, `85.7s`) | `576.82` / `819.66 tok/s` (`34,416` tok, `59.7s`) | `-5.6%` E2E |
| **Decode Power Avg / Max Temp (per GPU)** | **`299.4 W` / `63°C`** | `374.6 W` / `71°C` | `+75.2 W` |

### 2. Matched-to-Prior (`20s / 256` tok) — `MTP-5` (1:1 vs. Dec 25 & Wave 9.1)

| Metric (`600W OC`, `MTP-5`) | Non-F2 (`gb202-tp3-202612280519`) | Pure-F2 (`gb202-tp3-202612280620`) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Cold Startup Time (`188.8 GiB` RAM Engram)** | `86.1 s` | **`84.2 s`** | `-1.9 s` |
| **32K Sustained `C=1`** (`tok/s` · `v/s` · `acc`) | **`433.5`** (`145.3v` · `2.99`) | `402.9` (`133.9v` · `3.01`) | `-7.1%` |
| **32K Sustained `C=1` p50 TTFT / ITL** | `11.6 ms` / `2.24 ms` | `11.8 ms` / `2.43 ms` | `+0.19 ms` ITL |
| **32K Sustained `C=16`** (`tok/s` · `v/s` · `acc`) | **`1,955.0`** (`50.4v` · `2.58`) | `1,816.2` (`49.6v` · `2.46`) | `-7.1%` |
| **32K Sustained `C=16` Per-Req (`tok/s`)** | `122.2` | `113.5` | `-7.1%` |
| **32K Sustained `C=32`** (`tok/s` · `v/s` · `acc`) | **`2,630.1`** (`37.2v` · `2.48`) | `2,346.6` (`34.9v` · `2.42`) | `-10.8%` |
| **32K Sustained `C=32` Per-Req (`tok/s`)** | `82.2` | `73.3` | `-10.8%` |
| **32K Burst/E2E `C=1` (`2/2` reqs)** | `338.4 tok/s` | `338.4 tok/s` | `0.0%` |
| **32K Burst/E2E `C=16` (`32/32` reqs)** | **`2,029.5 tok/s`** | `1,908.4 tok/s` | `-6.0%` |
| **32K Burst/E2E `C=32` (`64/64` reqs)** | `1,352.1 tok/s` | **`2,321.9 tok/s`** | **`+71.7%`** |
| **Decode Power Avg / Max Temp (per GPU)** | **`293.1 W` / `61°C`** | `369.6 W` / `68°C` | `+76.5 W` |

---

## 3. Standalone Cold Prefill (`1K` to `256K / 512K`)

Measured immediately after `32K` LDB at `600W OC` (`C=1`, `MTP-7` boot). **Client `tok/s`** = `prompt_tokens / TTFT`; **Server `tok/s`** = `prometheus:flare_gpu_prefill`.

| Context | Non-F2 Client `tok/s` | Non-F2 Server `tok/s` | Non-F2 TTFT (`N`) | Pure-F2 Client `tok/s` | Pure-F2 Server `tok/s` | Pure-F2 TTFT (`N`) | Pure-F2 vs. Non-F2 (Client) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1K`** | `12,947` | `13,414` | `0.079 s` (`11`) | `11,982` | `12,415` | `0.085 s` (`11`) | `-7.5%` |
| **`2K`** | `21,486` | `22,165` | `0.095 s` (`11`) | `19,634` | `20,235` | `0.104 s` (`11`) | `-8.6%` |
| **`4K`** | `34,436` | `35,404` | `0.119 s` (`11`) | `30,710` | `31,486` | `0.133 s` (`11`) | `-10.8%` |
| **`8K`** | `54,403` | `56,983` | `0.151 s` (`11`) | `49,577` | `50,727` | `0.165 s` (`11`) | `-8.9%` |
| **`32K`** | `70,340` | `71,827` | `0.466 s` (`11`) | `63,851` | `64,554` | `0.513 s` (`7`) | `-9.2%` |
| **`64K`** | `70,271` | `71,099` | `0.933 s` (`7`) | `63,595` | `64,107` | `1.030 s` (`6`) | `-9.5%` |
| **`128K`** | **`74,082`** | **`74,636`** | **`1.769 s`** (`5`) | **`66,073`** | **`66,513`** | **`1.984 s`** (`5`) | `-10.8%` |
| **`256K`** | **`73,613`** | **`73,991`** | **`3.561 s`** (`3`) | **`65,561`** | **`65,868`** | **`3.998 s`** (`3`) | `-10.9%` |
| **`512K`** | — | — | — | **`63,587`** | **`63,822`** | **`8.245 s`** (`2`) | `96.2%` flat vs `128K` |

---

## 4. Logit Fidelity, Coherence, and Thermals

### Exact Logit Fidelity (`--suite lil`, `4,416` Probes vs. Stock Upstream Main Control)

| Split / Domain | Positions | Non-F2 `KL_tail` | Non-F2 Top-1 / Top-5 | Pure-F2 `KL_tail` | Pure-F2 Top-1 / Top-5 |
|---|---:|---:|---:|---:|---:|
| `ood15` — `code_python` | `192` | `0.00485` | `99.48% / 100.00%` | `0.00139` | `100.00% / 100.00%` |
| `ood15` — `code_rust` | `256` | `0.00746` | `95.70% / 100.00%` | `0.00749` | `96.88% / 100.00%` |
| `ood15` — `prose_docs` | `256` | `0.01138` | `95.31% / 100.00%` | `0.01148` | `93.75% / 100.00%` |
| `ood15` — `prose_paper` | `256` | `0.01410` | `92.58% / 100.00%` | `0.01240` | `93.36% / 100.00%` |
| **`ood15` Aggregate** | **`960`** | **`0.00975`** (`PPL 4.043`) | **`95.52% / 100.00%`** | **`0.00864`** (`PPL 4.031`) | **`95.73% / 100.00%`** |
| `zf_2k_s16` | `2,048` | `0.07673` | `88.48% / 98.49%` | `0.08071` | `88.96% / 98.24%` |
| `zf_8k_s64` | `1,024` | `0.14283` | `82.62% / 94.53%` | `0.14439` | `82.81% / 94.82%` |
| `2k_decode1_exact` | `256` | `0.10917` | `85.94% / 97.27%` | `0.13349` | `85.94% / 96.88%` |
| `8k_decode1_exact` | `128` | `0.18077` | `78.12% / 98.44%` | `0.24796` | `80.47% / 96.09%` |

*(Reference native `ood15` perplexity: `4.067`.)*

### Long-Context Multi-Stream Coherence (`Estonia 134K`, `20` Runs @ `C=16`, `seed=42`)

| Variant | Pass Rate | Errors / Truncated | Avg Completion Tokens | Avg TTFT | Aggregate Gen `tok/s` | Mean Per-Req Gen `tok/s` |
|---|---:|---:|---:|---:|---:|---:|
| **Wave 10B Non-F2 (`MTP-7`)** | **`20 / 20` (`100.0%`)** | `0 / 0` | `779.9` | `0.360 s` | `147.3` | `147.5` |
| **Wave 10B Pure-F2 (`MTP-7`)** | **`20 / 20` (`100.0%`)** | `0 / 0` | `854.8` | `0.158 s` | `145.2` | `145.6` |

### Power, Thermals, and Reliability (`600W OC`, `+900 MHz` Curve, `2,842 MHz` Peak)

Recorded at 1 Hz per GPU across all four Wave 10B qualification workloads (`active` excludes `<120 W` inter-phase idle gaps):

| Workload (`600W OC`, per GPU) | Non-F2 Avg (`Active`) | Non-F2 Peak / Max Temp | Pure-F2 Avg (`Active`) | Pure-F2 Peak / Max Temp |
|---|---:|---:|---:|---:|
| **Decode `MTP-7`** | **`299.4 W`** (`336.2 W`) | `418.5 W` / `63°C` | **`374.6 W`** (`406.4 W`) | `509.0 W` / `71°C` |
| **Decode `MTP-5`** | **`293.1 W`** (`335.9 W`) | `416.9 W` / `61°C` | **`369.6 W`** (`401.3 W`) | `508.9 W` / `68°C` |
| **Tetris Codegen (`1×`)** | **`333.3 W`** (`334.2 W`) | `353.9 W` / `66°C` | **`389.4 W`** (`389.4 W`) | `421.5 W` / `73°C` |
| **Cold Prefill (`1K–256K/512K`)** | **`275.1 W`** (`333.5 W`) | `604.1 W` / `76°C` | **`320.9 W`** (`351.6 W`) | `601.9 W` / `81°C` |

- **Headroom:** Decode and codegen peak at `418.5 W` (Non-F2) and `509.0 W` (Pure-F2) per GPU, staying below the `525 W OC` daily profile; only `128K+` cold prefill bursts touch the `600 W` cap.
- **Reliability:** `XID_DELTA=0`, `FAILURES=0` across both exports and all qualification suites.

---

## 5. Qualification Scope and Unrun Checks

- **Qualified:** `600W OC` `LDB` on the **rebased `v0.8.0` (`73a95ac8`) binary** for both Non-F2 and Pure-F2 across **`lil-bench` (`30s / 2048` tok, `0/32K/64K/128K × C=1,8,16,32`)** and **LDB default (`30s / 8192` tok, `32K/128K × C=1,8,16,32` `MTP-7` + `32K` `MTP-5`)**; `600W OC` matched-to-prior `LDB 32K` (`20s / 256` tok, `C=1, 16, 32`, sustained + burst) on both `MTP-5` and `MTP-7`; cold prefill `1K–256K` (Non-F2) and `1K–512K` (Pure-F2) immediately after `32K` LDB; `tetristest.py` (`MTP-7`); `4,416`-probe `--suite lil` KLD (`MTP-7`); `Estonia 134K` `20@C=16` (`MTP-7`); post-export manifest hygiene; `XID_DELTA=0` / `FAILURES=0`.
- **Not run in this Wave 10B pass:** `600W Default` (`0/0` clock) serve benchmarks, `512K` cold prefill on Non-F2, `1M`-token decode benchmarks, and vision accuracy re-runs (vision encoder path unchanged from Wave 47.4 / Pure-F2 qualification).
- **Known trade-off on Non-F2 `C=32` Burst:** Because Non-F2 operates with `506` shared snapshots and `6,940` scratch-lent KV pages (`9.09M` total KV), finite `64`-request `C=32` bursts incur extra admission/eviction overhead (`1,352.1–1,666.3 tok/s`, `64/64` complete, `0` errors) compared to sustained `C=32` (`2,619.1–2,630.1 tok/s`). Workloads requiring high-concurrency long-context bursts or `> 9M` KV should select **Pure-F2 (`25.34M` KV, `1,783` snapshots, `2,318.2–2,321.9 tok/s` `C=32` burst)**.

---

## 6. Benchmark Reproduction Commands

Run against a healthy local endpoint (`http://127.0.0.1:15015`):

```bash
# 1A. Standard 30s Baseline — lil-bench Matched (30s, 2048 max tokens, 0..128K x C=1,8,16,32)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --contexts 0,32768,65536,131072 --concurrency 1,8,16,32 \
  --max-tokens 2048 --duration 30 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_lil2048_30s.json

# 1B. Standard 30s Baseline — Raw LDB Default (30s, 8192 max tokens, 32K/128K x C=1,8,16,32)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --contexts 32768,131072 --concurrency 1,8,16,32 \
  --max-tokens 8192 --duration 30 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_default30s.json

# 1C. Matched-to-Prior 32K Decode (20s, 256 max tokens, matches Dec 25 / Wave 9.1) + Burst/E2E
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --contexts 32768 --concurrency 1,16,32 \
  --max-tokens 256 --duration 20 \
  --run-burst --burst-requests-per-concurrency 2 \
  --skip-prefill --display-mode plain --no-hw-monitor --no-resume \
  --output ldb_32k.json

# 2. Standalone Cold Prefill (1K..128K and 256K..512K)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --prefill-only --prefill-contexts 1024,2048,4096,8192,32768,65536,131072 \
  --display-mode plain --no-hw-monitor --no-resume \
  --output prefill_1k_128k.json

# Non-F2: 262144  |  Pure-F2: 262144,524288
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --prefill-only --prefill-contexts 262144,524288 \
  --display-mode plain --no-hw-monitor --no-resume \
  --output prefill_long.json

# 3. End-to-End Tetris Codegen (x1)
python -u tetristest.py --port 15015 > tetris_out.txt 2> tetris_err.log

# 4. Exact --suite lil KLD vs. Stock Upstream Main Control Reference
python -u eval_zero_floor_kld.py \
  --suite lil --mode eval \
  --tokenizer <CHECKPOINT_DIR>/tokenizer.json \
  --url http://127.0.0.1:15015 \
  --ref ref_stock_main_lil.json \
  --out kld_lil_vs_main.json --label wave10b_vs_main

# 5. Estonia 134K Coherence Soak (20 runs @ C=16, seed=42)
python -u llm_decode_bench.py \
  --host 127.0.0.1 --port 15015 \
  --test-profile estonia --profile-runs 20 --profile-concurrency 16 \
  --completion-stats-seed 42 --display-mode plain --no-hw-monitor --no-resume \
  --output coherence_estonia.json
```

---

## 7. Scrubbed Benchmark Logs & Summary Index

- **Structured JSON Summary:** [bench/summary_wave10b.json](bench/summary_wave10b.json)

| Suite | Wave 10B Non-F2 Logs | Wave 10B Pure-F2 Logs |
|---|---|---|
| **`v0.8.0` `lil-bench` (`30s / 2048` tok, `0–128K` `C=1..32`, `MTP-7`)** | [v080_ldb_lil2048_30s_nonf2_mtp7.log](bench/v080_ldb_lil2048_30s_nonf2_mtp7.log) | [v080_ldb_lil2048_30s_f2_mtp7.log](bench/v080_ldb_lil2048_30s_f2_mtp7.log) |
| **`v0.8.0` LDB Default (`30s / 8192` tok, `32K/128K` `C=1/16/32`, `MTP-7`)** | [v080_ldb_default30s_nonf2_mtp7.log](bench/v080_ldb_default30s_nonf2_mtp7.log) | [v080_ldb_default30s_f2_mtp7.log](bench/v080_ldb_default30s_f2_mtp7.log) |
| **`v0.8.0` LDB Default (`30s / 8192` tok, `32K/128K` `C=8`, `MTP-7`)** | [v080_ldb_default30s_nonf2_mtp7_c8.log](bench/v080_ldb_default30s_nonf2_mtp7_c8.log) | [v080_ldb_default30s_f2_mtp7_c8.log](bench/v080_ldb_default30s_f2_mtp7_c8.log) |
| **`v0.8.0` LDB Default (`30s / 8192` tok, `32K` `C=1/16/32`, `MTP-5`)** | [v080_ldb_default30s_nonf2_mtp5.log](bench/v080_ldb_default30s_nonf2_mtp5.log) | [v080_ldb_default30s_f2_mtp5.log](bench/v080_ldb_default30s_f2_mtp5.log) |
| **Matched-to-Prior `LDB 32K` (`20s / 256` tok, `MTP-5`)** | [ldb_32k_w10b_nonf2_600w_oc_mtp5.log](bench/ldb_32k_w10b_nonf2_600w_oc_mtp5.log) | [ldb_32k_w10b_f2_600w_oc_mtp5.log](bench/ldb_32k_w10b_f2_600w_oc_mtp5.log) |
| **Matched-to-Prior `LDB 32K` (`20s / 256` tok, `MTP-7`)** | [ldb_32k_w10b_nonf2_600w_oc_mtp7.log](bench/ldb_32k_w10b_nonf2_600w_oc_mtp7.log) | [ldb_32k_w10b_f2_600w_oc_mtp7.log](bench/ldb_32k_w10b_f2_600w_oc_mtp7.log) |
| **Cold Prefill `1K–128K`** | [prefill_w10b_nonf2_600w_oc_mtp7.log](bench/prefill_w10b_nonf2_600w_oc_mtp7.log) | [prefill_w10b_f2_600w_oc_mtp7.log](bench/prefill_w10b_f2_600w_oc_mtp7.log) |
| **Cold Prefill `256K–512K`** | [prefill_long_w10b_nonf2_600w_oc_mtp7.log](bench/prefill_long_w10b_nonf2_600w_oc_mtp7.log) | [prefill_long_w10b_f2_600w_oc_mtp7.log](bench/prefill_long_w10b_f2_600w_oc_mtp7.log) |
| **`--suite lil` KLD (`4,416` probes)** | [kld_lil_w10b_nonf2_600w_oc_mtp7_vs_main.log](bench/kld_lil_w10b_nonf2_600w_oc_mtp7_vs_main.log) | [kld_lil_w10b_f2_600w_oc_mtp7_vs_main.log](bench/kld_lil_w10b_f2_600w_oc_mtp7_vs_main.log) |
| **`Estonia 134K` (`20@C=16`)** | [coherence_estonia_w10b_nonf2_600w_oc_mtp7.log](bench/coherence_estonia_w10b_nonf2_600w_oc_mtp7.log) | [coherence_estonia_w10b_f2_600w_oc_mtp7.log](bench/coherence_estonia_w10b_f2_600w_oc_mtp7.log) |
