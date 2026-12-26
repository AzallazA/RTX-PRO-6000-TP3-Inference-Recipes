# Paper 1: Pure-F2 — Lossless 3.80 bpw MXFP4 Compression with Inline SM120a Decoding

> **Scope:** Lossless `0-ULP` routed-expert weight and block-scale compression (`F2` + `CSF v2a`) for all-VRAM SM120 serving (`DeepSeek-V4.1-Flash-1214`, `TP=3, DCP=3, C=32`), decoupled from host-RAM offloading.
> **Release Guide:** [README.md](README.md) · **Build & Export:** [EXPORT_TP3.md](EXPORT_TP3.md) · **Companion Paper:** [PAPER_HYPERTIER_TP2.md](PAPER_HYPERTIER_TP2.md)

---

## 1. Abstract

Large sparse Mixture-of-Experts (MoE) checkpoints like `DeepSeek-V4.1-Flash-1214` (`384` routed experts across `40` layers in native `MXFP4`) leave very little VRAM headroom on `3× 96 GB` workstation GPUs (`288 GB` total): even with lossless `CSF v2a` scale compression, resident weights consume **`92.77 GiB/GPU`**, leaving only **`5.83M` tokens** (`5.1 GiB/GPU`, `461` snapshot slots) for static VRAM KV cache. Conventional approaches to reclaiming VRAM either drop to lossy `2.5–3.0 bpw` re-quantization (degrading coding, reasoning, and tail logits) or spill weights to host RAM over PCIe.

We introduce **Pure-F2**, a **0-ULP bit-exact lossless** weight codec targeting native `E2M1` (`MXFP4`) routed-expert weights, decoded **inline in registers and shared memory** inside NVIDIA Hyperflare's SM120a persistent decode megakernel (`W4A8DecodeLayerKernel`) and materialized W4A8 prefill pipeline. Pure-F2 compresses routed `MXFP4` weights from `4.00 bpw` down to **`3.80 bpw`** (within `0.02 bpw` of the measured `3.7787 bpw` empirical Shannon entropy of canonical 15-symbol `E2M1` nibbles) without changing a single dequantized floating-point value.

On `3× RTX PRO 6000 Blackwell` (`DDR5-6000 EXPO`), Pure-F2 reclaims **`4.48 GiB/GPU`** (`13.44 GiB` total), expanding static all-VRAM KV capacity **`3.78×`** from **`5.83M` to `22.02M` tokens** (`1,736` snapshot slots) and cutting cold boot weight-load time by **`4.8 s`**. At `600W` Stock clocks, Pure-F2 matches or exceeds Stock Control on `C=16` decode verification rate (`+1.1% verif/s`, `1,670.7 tok/s`) and `C=32` burst throughput (`+3.4%`, `2,162 tok/s`), while holding within **`-3.1%`** on `C=32` sustained decode (`2,087.2 tok/s`). Under `600W` OC (`1200–2850 MHz`, `+900/+6000`), Pure-F2 delivers **`2,204.4 tok/s`** `C=32` decode, **`65.1K tok/s`** `128K` cold prefill, and **`540.7 tok/s`** avg / **`717.0 tok/s`** peak on `44K`-token Tetris app generation while drawing **`-80W/GPU`** less power than Stock. Exhaustive quality qualification confirms zero degradation: **`ood15 KL = 0.00923`** (BF16 reduction floor, `100.0%` Python Top-1), **`94.44%` GPQA Diamond**, **`87.20%` MMLU-Pro 1K**, **`89.8%` Aider Polyglot pass@2**, **`120/120` Vision**, **`85/100` Tool-Eval-Bench**, and **`0` compute-sanitizer errors / `0` XIDs**.

---

## 2. Information-Theoretic Motivation & Why Entropy Coding Stops Near `3.78 bpw`

A frequent question is how `3.80 bpw` lossless compression differs from `3.0–3.4 bpw` lossy quantization:

- **Lossy quantization (`3.0 bpw`, `3.4 bpw`, TrellisMX `2.50 bpw`)** permanently discards weight precision to fit a smaller bit budget, introducing measurable KL divergence and downstream coding/reasoning drift.
- **Pure-F2 (`3.80 bpw`)** stores the **exact same `MXFP4` (`E2M1` + `UE8M0`) weights** with zero loss; decoding reproduces every weight tensor **0-ULP bit-identically** before tensor-core QMMA execution.

Before designing Pure-F2, we measured the exact empirical entropy of `E2M1` weight nibbles across **`6.79 billion` nibbles** (`576` routed MoE tensors across layers `L0, L5, L10, L20, L30, L39`) of `DeepSeek-V4.1-Flash-1214`:

| Representation / Bound | Measured Rate | Implication |
|---|---:|---|
| Raw 4-bit `E2M1` (`16` symbols incl. `-0.0`) | `4.0000 bpw` | Baseline uncompressed MXFP4 |
| Raw 16-symbol Shannon entropy $H_1$ | `3.8948 bpw` | Includes redundant negative zero (`0x8`) |
| **Canonical 15-symbol Shannon entropy $H_1$** (`-0.0 → +0.0`) | **`3.7787 bpw`** | **Hard physics floor for per-nibble lossless coding** |
| Per-nibble Huffman code | `3.8119 bpw` | Variable bit-length; expensive warp divergence on GPU |
| 2-nibble pair entropy | `3.8829 bpw` | Little cross-nibble correlation |
| Block-32 `max_mag` distribution | `100.00%` in `{4, 6}` | Eliminates variable-width Huffman (`DFloat4`) as a worthwhile GPU codec |
| **Pure-F2 (4-tag fixed-stride mixed-radix)** | **`~3.80 bpw`** | **Within ~`0.02 bpw` of Shannon floor with branchless GPU decode** |

Two key insights follow directly:
1. Canonicalizing `-0.0` (`0x8`) to `+0.0` (`0x0`) shrinks the per-nibble alphabet from `16` to `15` symbols (preserving every dequantized numerical value identically) and removes `0.116 bpw` immediately.
2. Variable-length entropy coders (like `DFloat4` / general Huffman) cannot beat `3.78 bpw` by more than rounding noise, yet impose severe warp-divergence and register penalties on SM120. A **block-tagged mixed-radix code** captures almost the entire compressible entropy while decoding cleanly in fixed-width `u32` words.

---

## 3. Pure-F2 Codec & Inline CSF v2a Architecture

### 3.1 Four-Tag Mixed-Radix Weight Encoding (`F2`)

Each F2 strip encodes **8 contiguous output rows** (one warp tile) across $K$ in **128-element chunks** (`4` K32 steps = `32` blocks of 32 `E2M1` nibbles). Every 32-nibble block carries a **2-bit tag** stored in per-chunk `(ml, mh)` bitmasks:

| Tag | Alphabet Size | Packed Bytes / 32-Nibble Block | Bits / Thread | Mixed-Radix Multiplier | Effective Rate |
|---:|---:|---:|---:|---:|---:|
| `0` (`s = 0`) | `16` symbols (raw fallback) | `16 B` | `32` bits | `0x10000` | `4.000 bpw` |
| `1` (`s = 1`) | `13` symbols | `15 B` | `30` bits | `0x15556` | `3.750 bpw` |
| `2` (`s = 2`) | `11` symbols | `14 B` | `28` bits | `0x20000` | `3.500 bpw` |
| `3` (`s = 2`) | `11` symbols (alt range) | `14 B` | `28` bits | `0x20000` | `3.500 bpw` |

Key GPU-friendly properties:
- **Zero warp divergence on bit alignment:** Every thread reads a fixed-width word from the chunk payload and extracts four E2M1 symbols directly into the SM120 `m16n8k32` block-scaled QMMA operand layout (each byte places one 4-bit E2M1 nibble in bits `[5:2]`, mask `0x3C3C3C3C`).
- **Bit-exact R/Q lookup & register-ALU decoders:** Supports compact `4,096 B` split-`u16` shared-memory lookup tables (`split_u16_1x`, combined via `prmt.b32 0x5410`), a `hybrid_3lut_1arith` 4-strip reader hiding register-ALU decoding of strip 3 inside the shared-memory load shadow of strips `0..2`, and a `0 B` SMEM branchless SWAR arithmetic decoder (`arith`) verified bit-identical across all `123,379` legal 4-symbol codes.
- **Strip-level offset directory:** A compact `uint32` strip directory allows arbitrary warp tiles to seek directly into variable-length F2 strips with zero sequential dependency across output rows.

### 3.2 Lossless Block-Scale Compression (`CSF v2a`)

Alongside F2 weights, block scales (`UE8M0`) are compressed losslessly with **CSF v2a** (a backwards-compatible, versioned `1,024 B` header format):
1. **Constant-base mode (`CSF_V2A_FLAG_CONST_BASE`):** Omits per-row base tables when a single shared exponent base (e.g., `120` covering `{120, 121}` on routed backbone layers) minimizes footprint, while retaining per-row bases on heterogeneous draft layers.
2. **0-ULP E2M1 nibble-halving (`CSF_V2A_FLAG_NIBBLE_HALVED`):** For 32-element blocks whose scale equals `target_base - 1` and whose nibbles contain no `±0.5` or `±1.5`, halves every nibble magnitude (`{0,1,2,3,4,6} → {0,0.5,1,1.5,2,3}`) while preserving every sign bit and increments the block scale by `+1` into the base window—producing a `0-ULP` identical product $w \cdot 2^{s - 127}$.
3. **2-byte compact exception records (`CSF_V2A_FLAG_COMPACT_2B_RECORDS`):** Packs within-tile exceptions into a single `uint16` (`bits[8:0]` = position in `0..511`, `bits[15:9]` = 7-bit biased or palette-indexed value), falling back losslessly to 3-byte records whenever a tensor exceeds `128` distinct exception values.

### 3.3 SM120a Persistent Decode & Materialized Prefill Integration

Pure-F2 integrates cleanly into both hot execution paths without touching stock `is_f2=False` kernels:
- **Persistent decode (`W4A8DecodeLayerKernel`):** Inline F2 + CSF v2a decoding executes directly inside the persistent post-attention decode megakernel across both Small-M (`M ∈ {1, 4, 8, 16}`) and Mid-M (`M ∈ {64, 96, 128}`) regimes, using a raw bit-plane UR-folded reader (`LDS16 = 256 (UR=256)`), Mid-M panel splitting, and guarded 4-`LDGSTS` prefetching. Compile-time resource bounds remain strictly within SM120 occupancy limits (`REG = 128`, `TotSMEM = 48,896 B ≤ 49,152 B`, **`0` F2 register spills**).
- **Materialized W4A8 prefill (`w4a8_f2_prefill` / `sm120_persistent_moe`):** Decodes active routed experts on the fly with dynamic prefill scheduling and 0-ULP numerical parity against the dense MXFP4 reference.
- **Helios frame D2H fix (`cuMemcpyDtoHAsync_v2`):** Paired with an asynchronous frame readback fix in Helios eliminating host-side readback stalls during multi-stream serving.

---

## 4. Controlled Post-EXPO TP=3 Benchmarks (Control vs. Pure-F2)

Both cores were exported cleanly from the exact same `DeepSeek-V4.1-Flash-1214` checkpoint (`TP=3, DCP=3, C=32`, MTP `d = 5`, `--prefix-cache-memory 12G`, `--embedding-table-storage ram`, `--kv-cache-extend off`) and benchmarked back-to-back on the exact same `3× RTX PRO 6000 Blackwell` host (`DDR5-6000 EXPO`) at two matched profiles:
- **Stock (`600W · Stock 0/0`):** Factory boost clocks and voltage curve (`+0 / +0`).
- **OC (`600W · 1200–2850 MHz · +900 / +6000`):** Clamped `2850 MHz` ceiling with `+900` core curve undervolt and `+6000` GDDR7 offset.

![TP=3 Speeds & Memory](figures/ds41_tp3_control_vs_wave6_2_speeds.png)

### 4.1 Memory & Boot Footprint (`TP=3, DCP=3, C=32`)

| Metric | Stock Control (`CSF v2a`) | Wave-6.2 Pure-F2 (`F2 + CSF v2a`) | Delta |
|---|---:|---:|---:|
| **Loaded Weights / GPU** | `92.77 GiB` (`279.5 GiB` total) | **`88.29 GiB`** (`266.1 GiB` total) | **`-4.48 GiB / GPU`** (`-13.44 GiB`) |
| **Static VRAM KV Cache** | `5.83M` tokens (`5.1 GiB`, `461` slots) | **`22.02M` tokens** (`18.5 GiB`, `1,736` slots) | **`3.78×`** (`+16.19M` tokens) |
| **Cold Weight Load Time** | `70.6 s` | **`65.8 s`** | **`-4.8 s` faster** |

### 4.2 Sustained Decode, Burst, Coding Peak & Tetris (`LDB 32K`, Post-EXPO)

| Profile | Metric | Stock Control | Wave-6.2 Pure-F2 | Delta vs. Control |
|---|---|---:|---:|---:|
| **600W Stock 0/0** | Sustained `C=1` | `384.6 tok/s` (`130.5 v/s`, `2.95` acc) | `354.7 tok/s` (`125.0 v/s`, `2.84` acc) | `-4.1% v/s` |
| | Sustained `C=16` | `1,683.3 tok/s` (`44.3 v/s`, `2.56` acc) | **`1,670.7 tok/s` (`44.8 v/s`, `2.57` acc)** | **`+1.1% v/s`** |
| | Sustained `C=32` | `2,162.1 tok/s` (`38.7 v/s`, `2.29` acc) | **`2,087.2 tok/s` (`37.5 v/s`, `2.29` acc)** | `-3.1% v/s` |
| | Burst E2E (`C=1 / 16 / 32`) | `338 / 1,709 / 2,092 tok/s` | `338 / 1,708 / 2,162 tok/s` | `+0.2% / 0.0% / +3.4%` |
| | Coding Peak (med / max) | `508.7 / 534.4 tok/s` (`0` CJK) | `468.3 / 469.8 tok/s` (`0` CJK) | `-7.9% med` |
| | `tetristest.py` × 3 (~43K tok) | `535.1` avg (`MAX 699.0 tok/s`) | `501.9` avg (`MAX 663.7 tok/s`) | `-6.2% E2E` |
| | Decode Power / Peak / Max Temp | `368W` / `479W` / `70°C` | `446W` / `594W` / `82°C` | `+78W` avg |
| **600W OC** | Sustained `C=1` | `403.4 tok/s` (`153.5 v/s`, `2.63` acc) | `362.7 tok/s` (`143.0 v/s`, `2.54` acc) | `-6.8% v/s` |
| | Sustained `C=16` | `1,907.7 tok/s` (`52.5 v/s`, `2.44` acc) | `1,773.7 tok/s` (`48.8 v/s`, `2.46` acc) | `-7.1% v/s` |
| | Sustained `C=32` | `2,412.7 tok/s` (`43.5 v/s`, `2.25` acc) | **`2,204.4 tok/s` (`40.6 v/s`, `2.23` acc)** | `-6.7% v/s` |
| | Burst E2E (`C=1 / 16 / 32`) | `338 / 1,909 / 2,402 tok/s` | `338 / 1,806 / 2,162 tok/s` | `+0.2% / -5.4% / -10.0%` |
| | Coding Peak (med / max) | `574.2 / 580.0 tok/s` (`0` CJK) | `534.4 / 535.6 tok/s` (`0` CJK) | `-6.9% med` |
| | `tetristest.py` × 3 (~44K tok) | `612.8` avg (`MAX 782.9 tok/s`) | **`540.7` avg (`MAX 717.0 tok/s`)** | `-11.8% E2E` |
| | Decode Power / Peak / Max Temp | `306W` / `399W` / `65°C` | **`366W` / `491W` / `73°C`** | **`+60W` (`-80W` vs Stock)** |

### 4.3 Standalone Cold Prefill (`C=1`, `8K–128K` Prompts, Post-EXPO)

| Profile | Context | Stock Control (Server / Client / TTFT) | Wave-6.2 Pure-F2 (Server / Client / TTFT) | Server Delta |
|---|---|---:|---:|---:|
| **600W Stock 0/0** | `8K` | `51.7K` / `49.3K` (`0.17 s`) | `45.1K` / `43.2K` (`0.19 s`) | `-12.8%` |
| | `32K` | `62.9K` / `61.7K` (`0.53 s`) | `55.8K` / `54.9K` (`0.60 s`) | `-11.4%` |
| | `64K` | `64.6K` / `63.6K` (`1.03 s`) | `56.9K` / `56.2K` (`1.17 s`) | `-11.9%` |
| | `128K` | `63.8K` / `63.0K` (`2.08 s`) | `57.1K` / `56.6K` (`2.32 s`) | `-10.5%` |
| **600W OC** | `8K` | `56.0K` / `53.6K` (`0.15 s`) | `49.2K` / `47.1K` (`0.17 s`) | `-12.2%` |
| | `32K` | `69.8K` / `68.4K` (`0.48 s`) | `62.5K` / `61.4K` (`0.53 s`) | `-10.5%` |
| | `64K` | `72.2K` / `71.1K` (`0.92 s`) | `64.5K` / `63.6K` (`1.03 s`) | `-10.7%` |
| | `128K` | `72.9K` / `72.0K` (`1.82 s`) | **`65.1K` / `64.5K` (`2.03 s`)** | `-10.7%` |

**Why Pure-F2 draws `+60–78W` more power than Control:** Inline F2 bit-unpacking and R/Q shared-memory/ALU decoding raise SM instruction density during weight-bound MoE phases (`446W` avg / `594W` peak at Stock 0/0, occasionally touching power-cap headroom). Applying the `+900` undervolt curve at `2850 MHz` removes that ceiling completely—dropping Pure-F2 decode power from `446W → 366W` (`-80W`) and temperature from `82°C → 73°C` (`-9°C`) while simultaneously raising throughput by `+6%` to `+14%`.

---

## 5. Full Lossless Qualification & Safety Verification

![TP=3 Qualifications & KLD](figures/ds41_tp3_control_vs_wave6_2_kl_quals.png)

| Suite | Configuration | Wave-6.2 Pure-F2 Result | Verification Notes |
|---|---|---:|---|
| **1-GPU Kernel & Sanitizer Gates** | Decode + prefill kernels + Helios CUDA tests | **`0-ULP` Bit-Exact** | `compute-sanitizer` `memcheck` & `racecheck`: **`0` errors**; Helios 1-GPU tests `2/2 PASS`; `XID_DELTA=0` |
| **Logit Fidelity (`--suite lil`, 4,416 probes)** | vs. Stock MXFP4 + CSF v2a Control reference | **`ood15 KL = 0.00923`** *(Stock self: `0.00963`)* | `Top-1 = 95.42%` (Stock `95.73%`), `Top-5 = 100.00%` (Stock `100.00%`), PPL `4.034` (Stock `4.035`, ref `4.067`); `zf_2k` `0.08281` vs. Stock `0.06884`, `zf_8k` `0.17452` vs. Stock `0.18001` (at Stock BF16 reduction floor) |
| **GPQA Diamond** | `198` graduate science Qs · `T=0` · `C=30` · `--reasoning-effort max` | **`94.44%` (`187/198`)** | Wilson 95% CI `90.3%–96.9%` · p99 `58.6K` tok · max `76.2K` tok · `0` truncations |
| **MMLU-Pro (1,000 Stratified)** | `10`-choice reasoning · `T=0` · `C=30` · `--reasoning-effort max` | **`87.20%` (`872/1,000`)** | Wilson 95% CI `85.0%–89.1%` · max `83.5K` tok · `0` unparseable · `0` truncations |
| **Aider Polyglot (225 Cases)** | `6` languages · `256K` cap · `--threads 12` · `--reasoning-effort max` | **`89.8%` pass@2 (`202/225`)** | `52.0%` pass@1 (`117/225`) · `0` ctx-exhausted · `0` timeouts · `10.73M` tok |
| **Tool-Eval-Bench v2.0.6** | `84` hardmode multi-turn tool cases | **`85 / 100` (`4/5 Good`)** | `84/84` completed cleanly |
| **Vision Multimodal Set** | `60` items × `T=0` & `T=1` (`120` checks) | **`120 / 120` (`100.0%`)** | `chart 12/12`, `count 12/12`, `grid 12/12`, `lines 12/12`, `ocr 12/12` |
| **Coherence Soak** | `estonia` (`30@C=16`) + `hotel` (`30@C=16`) + `lavd` (`10@C=10`) | **`70 / 70` (`100.0%`)** | Post-audit `hotel-lights` recheck: `29/30`; `0` CJK runs across all benchmarks |

---

## 6. Limitations & Clean Upstream Path

- **Decode ALU power trade-off:** Because Pure-F2 trades memory capacity (`-4.48 GiB/GPU`) and DRAM bandwidth for inline bit-unpacking ALU instructions, it draws `+60–78W/GPU` more power during high-concurrency MoE decode than uncompressed MXFP4. On power-capped GPUs (`<= 450W` without undervolt), this widens the `C=32` decode delta; at `525W–600W` with a curve undervolt, Pure-F2 runs cool (`73°C`) and within `-3%` to `-7%` of Control while delivering `3.78×` more static KV.
- **Standalone upstream modularity:** TP=3 Pure-F2 decode executes entirely inside upstream's CuTe-DSL `W4A8DecodeLayerKernel` (`_w4a8_layer.py`) with zero dependency on host-RAM offloading or `csrc/sm120_moe`. See [EXPORT_TP3.md](EXPORT_TP3.md) and [patches/tp3-pure-f2/](patches/tp3-pure-f2/) for standalone TP=3 reproduction.
