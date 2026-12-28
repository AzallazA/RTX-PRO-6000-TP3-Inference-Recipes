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

Full cross-release tables, burst/latency metrics, KLD splits, and raw logs live in **[BENCHMARKS.md](BENCHMARKS.md)**.

| Metric (`600W OC`, `0` tuning env vars) | Non-F2 (`MTP-5` / **`MTP-7`**) | Pure-F2 (`MTP-5` / **`MTP-7`**) | Pure-F2 vs. Non-F2 |
|---|---:|---:|---:|
| **Loaded VRAM / KV Budget (per GPU)** | `92.60 / 1.87 GiB` | `88.12 / 6.35 GiB` | `-4.48 GiB/GPU` |
| **Static All-VRAM KV Tokens (Snapshots)** | **`9,087,360` (`9.09M`, `506` snaps)** | **`25,340,544` (`25.34M`, `1,783` snaps)** | **`2.79×` Static KV** |
| **32K Sustained `C=1` (`tok/s`)** | **`433.5`** / `428.8` | `402.9` / `399.9` | `-7.1%` / `-6.7%` |
| **32K Sustained `C=16` (`tok/s`)** | **`1,955.0`** / `1,940.9` | `1,816.2` / **`1,872.3`** | `-7.1%` / `-3.5%` |
| **32K Sustained `C=32` (`tok/s`)** | **`2,630.1`** / `2,619.1` | `2,346.6` / `2,309.7` | `-10.8%` / `-11.8%` |
| **32K Burst `C=32` (`64/64` reqs, `tok/s`)** | `1,352.1` / `1,666.3` | **`2,321.9` / `2,318.2`** | **`+39%` to `+72%`** |
| **Tetris Codegen (`MTP-7`, E2E / Peak)** | **`611.23` / `913.54 tok/s`** | **`576.82` / `819.66 tok/s`** | `-5.6%` E2E |
| **Cold Prefill `128K / 256K` (Client `tok/s`)** | **`74.1K / 73.6K`** (`Srv 74.6K / 74.0K`) | **`66.1K / 65.6K`** (`512K: 63.6K`) | `-10.8%` |
| **Fidelity (`--suite lil` `ood15` `KL_tail`)** | **`0.00975`** (`Top-5 100%`) | **`0.00864`** (`Top-5 100%`) | Lower KLD |
| **Estonia `134K` (`20@C=16`, `seed=42`)** | **`20/20` (`100%`)** | **`20/20` (`100%`)** | `0` errors · `0` Xids |
| **Decode Power Avg / Max Temp (per GPU)** | **`293–299 W` / `61–63°C`** | `370–375 W` / `68–71°C` | `+~75 W` |

*Full benchmark tables in [BENCHMARKS.md](BENCHMARKS.md) ran on the pre-rebase `R2-8` `flare` binary (`749991ba`). Live-silicon `600W OC` (`MTP-7`) smoke on the rebased `v0.8.0` (`73a95ac8`) binary passed on both existing Wave 10B cores with `0` errors / `0` Xids — yielding **`9,196,800` static KV (`513` snaps) & `437.4 tok/s` (`146.0 v/s`, `3.00` acc)** on Non-F2 and **`25,405,824` static KV (`1,791` snaps) & `415.7 tok/s` (`133.7 v/s`, `3.11` acc)** on Pure-F2 (see [PATCHES.md](PATCHES.md)).*

### Choosing a Variant
- **Pick Native MXFP4 (`Non-F2`, `9.09M` KV)** for peak single-user speed (`433.5 tok/s` `C=1`, `913.5 tok/s` Tetris peak), lowest power/thermals (`~295 W`, `61–63°C`), and fastest cold prefill (`74.6K tok/s` at `128K`).
- **Pick Lossless Pure-F2 (`25.34M` KV)** for **`2.79×` static KV capacity**, `1,783` prefix snapshots, heavy multi-agent `C=32` long-context bursts (`2,322 tok/s` burst without snapshot eviction pressure), and flat `512K` prefill (`63.6K tok/s`).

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
