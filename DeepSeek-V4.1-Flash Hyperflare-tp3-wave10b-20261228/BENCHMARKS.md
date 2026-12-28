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

## 2. Wave 10B Head-to-Head (`Non-F2` vs. `Pure-F2`, `MTP-5` & `MTP-7`)

| Metric (`600W OC`) | Non-F2 `MTP-5` | **Non-F2 `MTP-7`** | Pure-F2 `MTP-5` | **Pure-F2 `MTP-7`** |
|---|---:|---:|---:|---:|
| **Core ID** | `gb202-tp3-202612280519` | `gb202-tp3-202612280519` | `gb202-tp3-202612280620` | `gb202-tp3-202612280620` |
| **Fixed Device Allocation / Rank** | `92.32 GiB` | `92.32 GiB` | `87.84 GiB` | `87.84 GiB` |
| **Loaded VRAM / KV Budget (per GPU)** | `92.60 / 1.87 GiB` | `92.60 / 1.87 GiB` | `88.12 / 6.35 GiB` | `88.12 / 6.35 GiB` |
| **Total Static All-VRAM KV (`GiB` / Tokens)** | `7.8 GiB` / `9,087,360` | `7.8 GiB` / `9,087,360` | `21.3 GiB` / **`25,340,544`** | `21.3 GiB` / **`25,340,544`** |
| **KV Pages (`+` R2-8 Lent) / Snapshots** | `23,665` (`+6,940`) / `506` | `23,665` (`+6,940`) / `506` | `65,991` (`+7,111`) / `1,783` | `65,991` (`+7,111`) / `1,783` |
| **Cold Startup Time (`188.8 GiB` RAM Engram)** | `86.1 s` | `80.9 s` | `84.2 s` | **`78.5 s`** |
| **32K Sustained `C=1`** (`tok/s` · `v/s` · `acc`) | **`433.5`** (`145.3v` · `2.99`) | `428.8` (`145.8v` · `2.94`) | `402.9` (`133.9v` · `3.01`) | `399.9` (`134.1v` · `2.99`) |
| **32K Sustained `C=1` p50 TTFT / ITL** | `11.6 ms` / `2.24 ms` | `11.6 ms` / `2.27 ms` | `11.8 ms` / `2.43 ms` | `11.7 ms` / `2.41 ms` |
| **32K Sustained `C=16`** (`tok/s` · `v/s` · `acc`) | **`1,955.0`** (`50.4v` · `2.58`) | `1,940.9` (`51.4v` · `2.57`) | `1,816.2` (`49.6v` · `2.46`) | `1,872.3` (`47.6v` · `2.69`) |
| **32K Sustained `C=16` Per-Req (`tok/s`)** | `122.2` | `121.3` | `113.5` | `117.0` |
| **32K Sustained `C=32`** (`tok/s` · `v/s` · `acc`) | **`2,630.1`** (`37.2v` · `2.48`) | `2,619.1` (`36.2v` · `2.55`) | `2,346.6` (`34.9v` · `2.42`) | `2,309.7` (`34.7v` · `2.40`) |
| **32K Sustained `C=32` Per-Req (`tok/s`)** | `82.2` | `81.8` | `73.3` | `72.2` |
| **32K Burst/E2E `C=1` (`2/2` reqs)** | `338.4 tok/s` | **`406.1 tok/s`** | `338.4 tok/s` | `337.9 tok/s` |
| **32K Burst/E2E `C=16` (`32/32` reqs)** | **`2,029.5 tok/s`** | `1,910.5 tok/s` | `1,908.4 tok/s` | `1,805.5 tok/s` |
| **32K Burst/E2E `C=32` (`64/64` reqs)** | `1,352.1 tok/s` | `1,666.3 tok/s` | **`2,321.9 tok/s`** | **`2,318.2 tok/s`** |
| **Tetris Codegen (`1×` E2E / MAX)** | — | **`611.23` / `913.54 tok/s`** (`52,362` tok, `85.7s`) | — | **`576.82` / `819.66 tok/s`** (`34,416` tok, `59.7s`) |
| **Decode Power Avg / Max Temp (per GPU)** | **`293.1 W` / `61°C`** | **`299.4 W` / `63°C`** | `369.6 W` / `68°C` | `374.6 W` / `71°C` |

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

### Power, Thermals, and Reliability (`600W OC`)
- **Non-F2 (per GPU):** Decode `MTP-5` `293.1 W` avg (`61°C` max), Decode `MTP-7` `299.4 W` avg (`63°C` max), Prefill `275.1 W` avg (`604.1 W` peak, `76°C` max), Tetris `333.3 W` avg (`66°C` max).
- **Pure-F2 (per GPU):** Decode `MTP-5` `369.6 W` avg (`68°C` max), Decode `MTP-7` `374.6 W` avg (`71°C` max), Prefill `320.9 W` avg (`601.9 W` peak, `81°C` max), Tetris `389.4 W` avg (`73°C` max).
- **Reliability:** `XID_DELTA=0`, `FAILURES=0` across both exports and all qualification suites.

---

## 5. Qualification Scope and Unrun Checks

- **Qualified:** `600W OC` `LDB 32K` (`C=1, 16, 32`, sustained + burst) on both `MTP-5` and `MTP-7` for both Non-F2 and Pure-F2; cold prefill `1K–256K` (Non-F2) and `1K–512K` (Pure-F2) immediately after `32K` LDB; `tetristest.py` (`MTP-7`); `4,416`-probe `--suite lil` KLD (`MTP-7`); `Estonia 134K` `20@C=16` (`MTP-7`); post-export manifest hygiene; live-silicon `v0.8.0` (`73a95ac8`) boot, `32K` needle, and `32K C=1` `MTP-7` smoke on both cores (`Non-F2: 9.20M KV, 437.4 tok/s`; `Pure-F2: 25.41M KV, 415.7 tok/s`); `XID_DELTA=0` / `FAILURES=0`.
- **Not run in this Wave 10B pass:** `600W Default` (`0/0` clock) serve benchmarks, `512K` cold prefill on Non-F2, `1M`-token decode benchmarks, vision accuracy re-runs (vision encoder path unchanged from Wave 47.4 / Pure-F2 qualification), and full `C=16`/`C=32` matrix re-run on the `v0.8.0`-rebased binary (smoke-verified at `C=1` + `32K` needle on both cores; full matrix measured on pre-rebase `R2-8` binary above `749991ba`).
- **Known trade-off on Non-F2 `C=32` Burst:** Because Non-F2 operates with `506` shared snapshots and `6,940` scratch-lent KV pages (`9.09M` total KV), finite `64`-request `C=32` bursts incur extra admission/eviction overhead (`1,352.1–1,666.3 tok/s`, `64/64` complete, `0` errors) compared to sustained `C=32` (`2,619.1–2,630.1 tok/s`). Workloads requiring high-concurrency long-context bursts or `> 9M` KV should select **Pure-F2 (`25.34M` KV, `1,783` snapshots, `2,318.2–2,321.9 tok/s` `C=32` burst)**.

---

## 6. Benchmark Reproduction Commands

Run against a healthy local endpoint (`http://127.0.0.1:15015`):

```bash
# 1. Sustained 32K Decode (C=1, 16, 32) + Burst/E2E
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
| **`LDB 32K` (`MTP-5`)** | [ldb_32k_w10b_nonf2_600w_oc_mtp5.log](bench/ldb_32k_w10b_nonf2_600w_oc_mtp5.log) | [ldb_32k_w10b_f2_600w_oc_mtp5.log](bench/ldb_32k_w10b_f2_600w_oc_mtp5.log) |
| **`LDB 32K` (`MTP-7`)** | [ldb_32k_w10b_nonf2_600w_oc_mtp7.log](bench/ldb_32k_w10b_nonf2_600w_oc_mtp7.log) | [ldb_32k_w10b_f2_600w_oc_mtp7.log](bench/ldb_32k_w10b_f2_600w_oc_mtp7.log) |
| **Cold Prefill `1K–128K`** | [prefill_w10b_nonf2_600w_oc_mtp7.log](bench/prefill_w10b_nonf2_600w_oc_mtp7.log) | [prefill_w10b_f2_600w_oc_mtp7.log](bench/prefill_w10b_f2_600w_oc_mtp7.log) |
| **Cold Prefill `256K–512K`** | [prefill_long_w10b_nonf2_600w_oc_mtp7.log](bench/prefill_long_w10b_nonf2_600w_oc_mtp7.log) | [prefill_long_w10b_f2_600w_oc_mtp7.log](bench/prefill_long_w10b_f2_600w_oc_mtp7.log) |
| **`--suite lil` KLD (`4,416` probes)** | [kld_lil_w10b_nonf2_600w_oc_mtp7_vs_main.log](bench/kld_lil_w10b_nonf2_600w_oc_mtp7_vs_main.log) | [kld_lil_w10b_f2_600w_oc_mtp7_vs_main.log](bench/kld_lil_w10b_f2_600w_oc_mtp7_vs_main.log) |
| **`Estonia 134K` (`20@C=16`)** | [coherence_estonia_w10b_nonf2_600w_oc_mtp7.log](bench/coherence_estonia_w10b_nonf2_600w_oc_mtp7.log) | [coherence_estonia_w10b_f2_600w_oc_mtp7.log](bench/coherence_estonia_w10b_f2_600w_oc_mtp7.log) |
