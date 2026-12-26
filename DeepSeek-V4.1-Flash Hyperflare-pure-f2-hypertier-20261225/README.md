# DeepSeek-V4.1-Flash-1214 — Pure-F2 (`TP=3`) & HyperTier + Pure-F2 (`TP=2`) on NVIDIA Hyperflare (2026-12-25)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare inspect`, `ignition export`), and cache paths (`~/.cache/flare`) keep their existing names.

This release delivers **lossless `0-ULP` `3.80 bpw` Pure-F2 MXFP4 weight compression** paired with inline **`CSF v2a`** scale compression across two production configurations on NVIDIA RTX PRO 6000 Blackwell (`96 GB` GDDR7, SM120, PCIe Gen5 x16 P2P):

1. **Pure-F2 All-VRAM (`TP=3, DCP=3, C=32`, `3× 96 GB`):** Reclaims **`4.48 GiB/GPU`** (`13.44 GiB` total) without changing a single dequantized weight value, expanding static all-VRAM KV cache **`3.78×`** from **`5.83M` → `22.02M` tokens** (`1,736` snapshot slots) while passing full quality certification (`94.44%` GPQA Diamond, `87.20%` MMLU-Pro 1K, `89.8%` Aider Polyglot pass@2, `120/120` Vision, `85/100` Tool-Eval-Bench, `ood15 KL = 0.00923`, `70/70` soak).
   - **Full Technical Paper:** **[PAPER_PURE_F2.md](PAPER_PURE_F2.md)** · **Build & Export Guide:** **[EXPORT_TP3.md](EXPORT_TP3.md)** · **Scripts:** [export_tp3.sh](export_tp3.sh), [serve_tp3.sh](serve_tp3.sh)
2. **HyperTier + Pure-F2 Offload (`TP=2, DCP=2, C=16`, `2× 96 GB` + `102 GiB` DDR5 RAM):** Runs **100% lossless MXFP4** on only **two 96 GB GPUs** via self-contained `4 KiB`-aligned **`F2SLAB01`** expert slabs, a 64-byte **`ExpertSlotDescriptor`** ABI inside `#734` persistent decode, `Immediate-#1` + `64 MiB` demand batching, and **S3-FIFO + `ExecutionKind` prefill firewall**. One exported core auto-sizes **`4M`–`16M` KV** at boot with **zero re-export/recompile** and **zero NVMe expert misses**, reaching **`730.5 tok/s`** sustained / **`901.2 tok/s`** burst `C=16` (`+109–115%` vs. baseline TP=2 offloading), **`16.9K tok/s`** `128K` prefill (`~2.0×`), **`70/70` (`100%`)** coherence, and **`ood15 KL = 0.00957`** (`3.5×` lower KL than lossy `2.50 bpw` TrellisMX).
   - **Full Technical Paper:** **[PAPER_HYPERTIER_TP2.md](PAPER_HYPERTIER_TP2.md)** · **Build & Export Guide:** **[EXPORT_TP2.md](EXPORT_TP2.md)** · **Scripts:** [export_tp2.sh](export_tp2.sh), [serve_tp2.sh](serve_tp2.sh)

---

## Reproducibility & Pinned Patches

All patches apply cleanly (`git apply --check` verified) on top of pinned 2026-12-24 upstream `main` SHAs listed in **[versions.txt](versions.txt)**:

| Target | Repo & Pinned Upstream Base | Patch File |
|---|---|---|
| **TP=3 Pure-F2** *(Step 1 — standalone)* | `NVIDIA/hyperflare-inference @ aca39b01` | [patches/tp3-pure-f2/hyperflare-inference-pure-f2.patch](patches/tp3-pure-f2/hyperflare-inference-pure-f2.patch) |
| | `local-inference-lab/flashinfer @ a6abb9fe5` | [patches/tp3-pure-f2/flashinfer-pure-f2.patch](patches/tp3-pure-f2/flashinfer-pure-f2.patch) |
| | `local-inference-lab/hyperflare-recipes @ 99bb1183` | [patches/tp3-pure-f2/hyperflare-recipes-pure-f2.patch](patches/tp3-pure-f2/hyperflare-recipes-pure-f2.patch) |
| **TP=2 HyperTier** *(Step 2 — apply on top of Step 1)* | `NVIDIA/hyperflare-inference` *(incremental)* | [patches/tp2-hypertier/hyperflare-inference-hypertier.patch](patches/tp2-hypertier/hyperflare-inference-hypertier.patch) |
| | `local-inference-lab/flashinfer` *(incremental)* | [patches/tp2-hypertier/flashinfer-hypertier.patch](patches/tp2-hypertier/flashinfer-hypertier.patch) |
| | `local-inference-lab/hyperflare-recipes` *(incremental)* | [patches/tp2-hypertier/hyperflare-recipes-hypertier.patch](patches/tp2-hypertier/hyperflare-recipes-hypertier.patch) |

- **Documentation & Scripts:** [PAPER_PURE_F2.md](PAPER_PURE_F2.md), [PAPER_HYPERTIER_TP2.md](PAPER_HYPERTIER_TP2.md), [EXPORT_TP3.md](EXPORT_TP3.md), [EXPORT_TP2.md](EXPORT_TP2.md), [export_tp3.sh](export_tp3.sh), [serve_tp3.sh](serve_tp3.sh), [export_tp2.sh](export_tp2.sh), [serve_tp2.sh](serve_tp2.sh), [versions.txt](versions.txt)
- **Sanitized Verification Logs:** [logs/tp3_post_expo_2pt_ab_summary.txt](logs/tp3_post_expo_2pt_ab_summary.txt), [logs/tp3_kld_lil_control_self.txt](logs/tp3_kld_lil_control_self.txt), [logs/tp3_kld_lil_pure_f2.txt](logs/tp3_kld_lil_pure_f2.txt), [logs/tp2_kld_lil_hypertier_f2.log](logs/tp2_kld_lil_hypertier_f2.log), [logs/tetris_3way_summary.txt](logs/tetris_3way_summary.txt), [logs/tp2_coherence_estonia.log](logs/tp2_coherence_estonia.log), [logs/tp2_coherence_hotel.log](logs/tp2_coherence_hotel.log), [logs/tp2_coherence_lavd.log](logs/tp2_coherence_lavd.log), [logs/tp3_flare_inspect.txt](logs/tp3_flare_inspect.txt), [logs/tp2_flare_inspect.txt](logs/tp2_flare_inspect.txt)

---

## How Pure-F2 & HyperTier Work (Architecture Summary)

| Layer | Pure-F2 (`TP=3` All-VRAM) — [Paper 1](PAPER_PURE_F2.md) | HyperTier + Pure-F2 (`TP=2` Offload) — [Paper 2](PAPER_HYPERTIER_TP2.md) |
|---|---|---|
| **Weight & Scale Format** | Lossless 4-tag mixed-radix **`F2`** (`~3.80 bpw` vs. `3.7787 bpw` empirical Shannon entropy) + **`CSF v2a`** constant-base / nibble-halved / 2 B exception scales (`0-ULP` bit-exact) | Same lossless `F2` + standalone 1-expert `CSF v2a` packed into fixed-stride `8.191 MiB` `4 KiB`-aligned **`F2SLAB01`** slabs (`245.74 GiB` total across 2 ranks) |
| **SM120a Kernel Execution** | Inline UR-folded F2 decode directly inside `#734` `W4A8DecodeLayerKernel` (`REG=128`, `TotSMEM=48,896 B`, `0` F2 spills) + materialized W4A8 prefill | Opt-in `use_slot_table` specialization on the 6 F2 expert-open sites in `#734` decode & `w4a8_f2_prefill` via 64-byte **`ExpertSlotDescriptor`** ABI + coherent loads + odd `k_slices_fc2 = 9` (`I_local = 1,152`) |
| **KV & Memory Scaling** | Static all-VRAM KV jumps **`3.78×`** (`5.83M → 22.02M` tokens, `1,736` slots) + `-4.8 s` faster boot | **100% graph-invariant** slot tables (`119/119` graphs): boot-time **`4M / 8M / 12M / 16M` KV** from 1 core (`63.6% → 59.6%` VRAM residency + `102 GiB` DDR5 = `0` NVMe misses) |
| **Transfer & Cache Policy** | All-resident in GDDR7 (zero PCIe weight traffic) | **`Immediate-#1` + `64 MiB`** demand-only H2D batching, single-H2D-stream wave scheduler, **10-state 64-bit FSM**, **S3-FIFO** + **`ExecutionKind` prefill firewall** + accepted-MTP filtering |

---

## Headline Post-EXPO (`DDR5-6000`) Benchmarks

All measurements ran on the exact same host (Threadripper PRO 7965WX, `251 GiB` `DDR5-6000 EXPO`, `3×` / `2×` RTX PRO 6000 Blackwell, `ECC OFF`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, MTP `d = 5`, `--scheduler-policy interactive`, `llm-decode-bench v0.9.2`, **`XID_DELTA = 0`**).

### 1. Three-Way Executive Matrix (`600W` Stock `0/0` & `600W` OC `1200–2850 · +900/+6000`)

| Dimension | TP=3 Stock Control (`CSF v2a`) | TP=3 Pure-F2 (`3.80 bpw` Lossless) | TP=2 HyperTier Pure-F2 (`3.80 bpw` Lossless) |
|---|---:|---:|---:|
| **GPUs / Pool** | `3× 96 GB` all-VRAM | `3× 96 GB` all-VRAM | **`2× 96 GB`** + `102 GiB` DDR5 (`0` NVMe miss) |
| **Static VRAM KV** | `5.83M` (`461` snaps) | **`22.02M` (`3.78×`, `1,736` snaps)** | **`8.00M` default** (`4M–16M` zero re-export) |
| **600W Stock `LDB 32K`** | `C=1 384.6` · `C=16 1,683.3` · `C=32 2,162.1` | `C=1 354.7` · **`C=16 1,670.7 (+1.1% v/s)`** · `C=32 2,087.2` | `C=1 194.5` · `C=4 412.0` · `C=8 550.7` · **`C=16 730.5`** |
| **600W OC `LDB 32K`** | `C=1 403.4` · `C=16 1,907.7` · `C=32 2,412.7` | `C=1 362.7` · `C=16 1,773.7` · **`C=32 2,204.4`** | `C=1 208.8` · `C=4 412.3` · `C=8 554.3` · `C=16 709.2` (**`901.2`** burst) |
| **600W Stock / OC `128K` Prefill** | `63.8K` / `72.9K` (`2.08s` / `1.82s`) | `57.1K` / **`65.1K`** (`2.32s` / `2.03s`) | `16.2K` / **`16.9K`** (`8.09s` / `7.75s`) |
| **600W Stock `tetristest.py` (×3)** | `535.1` avg (`MAX 699.0`) | `501.9` avg (`MAX 663.7`, `-6.2%`) | **`251.1` avg (`MAX 377.9`)** *(warm S3-FIFO)* |
| **600W OC `tetristest.py` (×3)** | `612.8` avg (`MAX 782.9`) | **`540.7` avg (`MAX 717.0`)** | `212.2` avg (`MAX 285.8`) *(cold boot)* |
| **Logit Fidelity (`ood15` KLD)** | `0.00963` *(self-noise, Top-5 100%)* | **`0.00923`** (`Top-5 100.0%`) | **`0.00957`** (`Top-5 100.0%`, `3.5×` < lossy TMX) |
| **Coherence Soak** | Reference | **`70 / 70` (`100%`)** | **`70 / 70` (`100%`)** |
| **Active GPU Power (Stock → OC)** | `368W → 306W` (`-62W`) | `446W →` **`366W` (`-80W`, `-9°C`)** | `405W →` **`322W` (`-83W`, `-9°C`)** |

### 2. Visual Charts

#### TP=3 Speeds & Memory (Control vs. Pure-F2 — [Paper 1](PAPER_PURE_F2.md))
![TP=3 Speeds & Memory](figures/ds41_tp3_control_vs_wave6_2_speeds.png)

#### TP=3 Qualifications & KLD (Pure-F2 Standalone — [Paper 1](PAPER_PURE_F2.md))
![TP=3 Qualifications & KLD](figures/ds41_tp3_control_vs_wave6_2_kl_quals.png)

#### TP=2 HyperTier + Pure-F2 (4M–16M KV, Stock & OC Speeds, KLD & Coherence — [Paper 2](PAPER_HYPERTIER_TP2.md))
![TP=2 HyperTier Pure-F2](figures/ds41_tp2_hypertier_pure_f2_speeds.png)

---

## Power & Clock Guidance

- **Export safety:** Always export cores at **stock `600W` (`0/0` offsets)** with zero competing GPU processes.
- **Benchmark maximum:** `600W · 1200–2850 MHz · +900` core curve / `+6000` GDDR7 simultaneously boosts throughput and cuts active GPU power by **`-80W` to `-83W`** (`-9°C` cooler) compared to stock `0/0`.
- **Daily TP=3 quiet sweet spot:** `525W · 1200–2850 MHz · +900 / +6000` matches `600W` OC `C=32` decode (`~2,205–2,219 tok/s`) since Pure-F2 decode peaks at `491W/GPU`.
- **Clock switching rule:** Only change GPU clocks or offsets while GPUs are completely idle (`0` active compute processes, `< 1.5 GiB` VRAM used).
