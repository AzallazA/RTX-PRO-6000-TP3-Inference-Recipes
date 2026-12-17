# DeepSeek-V4.1-Flash-1214 — Hyperflare TP=2 Lossless MXFP4 + Adaptive Residency + Architecture B `DCP=2` (`EXPERIMENTAL v1`)

> **Status: Experimental (`v1`, `chunk=4096`, `MTP=7`, `C=16`, `DCP=2`) — 100% Quality-Certified (`HOTEL 60/60`, `LAVD 20/20`, `VISION 24/24`, `192K` exact needle PASS, `XID_DELTA=0`).**
>
> This is an **experimental v1** release validating lossless stock **MXFP4** (`DeepSeek-V4.1-Flash-1214`, zero EXL3 re-quantization) with Hyperflare **Adaptive Expert Residency** (`tiered_moe` + `--pool-vram` / `--pool-ram`) and **Architecture B `DCP=2`** on **`2× RTX PRO 6000 Blackwell 96 GB` (`192 GB` VRAM total, `256 GB` host RAM)**.
>
> **`v2` (already built & staged):** Raises prefill chunk `4K → 16K` with a Tier-1 VRAM diet (same or lower fixed VRAM as `v1` at `4K`, targeting **`~20–22K tok/s`** cold prefill) and ships the runtime-only **`flare-xfer-tier` `cuEventQuery` spin-storm fix** (caught in `v1` `nsys` traces, zero re-export needed).

![TP=2 Lossless MXFP4 + Arch B DCP=2 Experimental v1 Pareto](tp2_mxfp4_dcp2_v1_pareto.png)

---

## 1. Highlights & Key Architecture Changes

1. **Zero Lossy Re-Quantization (100% Stock MXFP4 `1214`):**
   - Uses original `DeepSeek-V4.1-Flash-1214` MXFP4 weights (`W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT`, `0-PRMT`) end-to-end with **Full Vision ON** and **16 concurrent slots (`C=16`)**.
2. **Architecture B `DCP=2` Compatible with `tiered_moe` Async Offload (`2×` KV per GiB):**
   - Shards MLA KV cache across both ranks (`256`-token superpages) rather than replicating KV `2×` on each GPU.
   - Replaces DMA `cudaMemcpyAsync` peer copies (rejected alongside `Execution.async_transfers` by `helios/src/runtime_core/model.rs`) with an **SM-P2P `PCIeSmP2PAllGather`** active-KV prefill reconstructor (`0` `Node::Copy(Memory::Peer)`), unlocking **`4.02M` to `15.41M` lossless KV tokens** on `2× 96 GB`!
3. **`is_tp2_mxfp4_offload` Fixed-VRAM Diet (`11.14 GiB/GPU` fixed + `342 MiB` lazy graph reserve):**
   - Host-parks embeddings (`+1.23 GiB`), vision tower & arena (`+1.08 GiB`), Markov embeddings (`+63 MiB`), Engram staging & histograms (`+29–57 MiB`), and applies `peer_slab`, `trim_vocab_gather`, `share_vocab_columns`, `skip_unused_bf16_twoshot`, and lazy CUDA graph caching (`19` prefill + `60` spec graphs -> `342 MiB` reserve).
   - Leaves **`~82–84 GiB/GPU`** free to split dynamically at **serve time** between `--pool-vram` (hot MoE expert residency) and live `DCP=2` KV cache — **one single exported core** serves every KV/speed point from `2.01M` KV (`81.5G`) up to `15.41M` KV (`76G`)!
4. **Adaptive Expert Residency (`--offload-predictor auto` / `1214` Knapsack + Runtime Promotion):**
   - Runtime frequency-shielded adaptive promotion (`ADMIT_THRESHOLD=2`, eviction shielding) stays active across domain/topic switches (e.g., Python → Rust → Math → Vision), while prefill misses stream through the bypass ring without thrashing decode hot experts.
   - **Host RAM flexibility on the same exported core:**
     - **256 GB Host (`--pool-ram 152G`, tested here):** `exclusive_ram` mode (`76 GiB/rank` RAM pool, zero NVMe spills since VRAM + RAM > `134.5 GiB/rank` total MoE).
     - **384–512 GB Host (`--pool-ram 272G`, same core!):** Flips automatically to **`inclusive` zero-D2H eviction mode** (`>= 134.5 GiB/rank` host mirror — eliminates all D2H writebacks on expert swaps).
5. **Cool & Quiet Host Loop (`flare` @ `3e21026a`):**
   - Eliminated `ThreadedExecutor` rank `cuEventQuery` spinning (`flare-rank-1` polling slowed **`263×`**, `0.96 µs → 252.2 µs` in `nsys`); sustained decode CPU package temperatures sat at **`52–57°C`**.

---

## 2. Runtime Memory & `--pool-vram` / KV Pareto (One Exported Core)

All four profiles below run the **exact same exported package** (`11.14 GiB/GPU` fixed + `342 MiB` lazy graph reserve, `115` graphs, `5,931` kernels, `--pool-ram 152G`, `--prefix-cache-memory 8G`, `--memory-limit -16M`, `MTP=7` adaptive verification):

| Profile (`--pool-vram`) | Engram Storage | VRAM Pool (2 GPUs) | Live `DCP=2` KV Tokens (`Pages`) | Shared Snapshots | Cold Boot | Best For |
|---|---|---:|---:|---:|---:|---|
| **`76G`** (`152G` RAM) | Disk + `4G` cache | `152.00 GiB` | **`15,408,128`** (`60,188`) | `1,822` | `61.2 s` | Maximum KV capacity (`4.82×` non-DCP `76G`) |
| **`79G`** (`152G` RAM) | Hybrid + `16G` cache | `158.00 GiB` | **`8,155,392`** (`31,857`) | `964` | `68.4 s` | High-KV balanced workstation (`8M+` KV) |
| **`80.7G` (`82650M`) ★** | Hybrid + `16G` cache | `161.43 GiB` | **`4,019,456`** (`15,701`) | `475` | `70.9 s` | **Sweet spot:** `4M` KV (`C=16 @ 128K` fits cleanly) + peak `C=16` (`350 tok/s`) |
| **`81.5G` (`83500M`)** | Hybrid + `16G` cache | `163.09 GiB` | **`2,009,600`** (`7,850`) | `237` | `72.6 s` | Tight KV (`128K C=16` hits `2.01M` KV cap; no speed gain over `80.7G`) |

---

## 3. Benchmarks (`2× RTX PRO 6000 Blackwell 96 GB`, `XID_DELTA = 0`)

### A. Sustained Decode Pareto (`450 W OC`, `MTP=7` Adaptive, `30s/cell` [`25s` @ `76G`])

**Aggregate Decode Throughput (`tok/s`):**

| Profile (`KV Capacity`) | `32K C=1` | `32K C=4` | `32K C=8` | `32K C=16` | `128K C=1` | `128K C=4` | `128K C=8` | `128K C=16` | Peak CPU Temp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`76G`** (`15.41M` KV, Disk Engram) | `125.2` | `220.1` | `237.6` | *—* | *—* | *—* | *—* | *—* | `52.5–55.3°C` |
| **`79G`** (`8.16M` KV, Hybrid `16G`) | **`127.5`** | **`221.6`** | `248.0` | `331.4` | `124.7` | `208.9` | **`278.8`** | `329.9` | `52.9–56.3°C` |
| **`80.7G` (`82650M`, `4.02M` KV) ★** | `121.6` | `211.9` | **`259.2`** | **`350.2`** | **`126.3`** | **`223.9`** | `261.1` | **`348.0`** | `52.4–55.0°C` |
| **`81.5G` (`83500M`, `2.01M` KV)** | `125.7` | `202.7` | `249.4` | `327.8` | *loop*\* | `215.8` | `267.7` | *KV cap*\* | `55.0–57.1°C` |

**Flare Decode Verifier Steps/s (`verif/s (mean accepted len)` — MTP-acceptance-independent):**

| Profile (`KV Capacity`) | `32K C=1` | `32K C=4` | `32K C=8` | `32K C=16` | `128K C=1` | `128K C=4` | `128K C=8` | `128K C=16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`76G`** (`15.41M` KV) | `65.5 (1.91)` | `33.0 (2.02)` | `16.4 (2.13)` | *—* | *—* | *—* | *—* | *—* |
| **`79G`** (`8.16M` KV) | `71.6 (1.79)` | `31.8 (2.05)` | `16.9 (2.22)` | `10.7 (2.12)` | `66.2 (2.02)` | `29.5 (2.10)` | `18.6 (2.15)` | `10.2 (2.18)` |
| **`80.7G` (`4.02M` KV) ★** | **`73.6 (1.66)`** | `29.8 (2.08)` | `18.0 (2.13)` | `10.6 (2.23)` | **`67.0 (1.99)`** | **`32.2 (2.06)`** | `18.4 (2.09)` | **`11.2 (2.14)`** |
| **`81.5G` (`2.01M` KV)** | `71.5 (1.76)` | `30.9 (1.98)` | `19.2 (2.05)` | `11.0 (2.15)` | *—* | `31.0 (2.12)` | `19.6 (2.08)` | *—* |

*\*Notes on `81.5G`: `128K C=16` requires `16 × 131K = 2.10M` KV > `2.01M` KV budget; `128K C=1` hit a synthetic prompt repetition loop in `llm_decode_bench.py`. Notice `32K C=1` `verif/s` climbs smoothly with hot VRAM (`65.5 → 71.6 → 73.6 v/s`), and `80.7G` (`4.02M` KV) cleanly runs full `128K C=16` at **`348.0 tok/s` (`11.2 v/s`)**.*

### B. Cold Prefill (`v1` · `chunk=4096` · `79G/152G` Hybrid `16G`, Server GPU `tok/s`)

| Context | `600 W Stock` Server GPU `tok/s` (TTFT) | `600 W OC` Server GPU `tok/s` (TTFT) | Chunks (`4K`) |
|---|---:|---:|---:|
| **`8K`** (`8,190` tok) | **`6,101`** (`1.34 s`) | **`6,462`** (`1.27 s`) | `2` |
| **`32K`** (`32,768` tok) | **`7,696`** (`4.26 s`) | **`8,238`** (`3.98 s`) | `8` |
| **`64K`** (`65,534` tok) | **`7,955`** (`8.25 s`) | **`8,668`** (`7.56 s`) | `16` |
| **`128K`** (`131,070` tok) | **`8,398`** (`15.61 s`) | **`8,880`** (`14.76 s`) | `32` |
| **`256K`** (`262,144` tok) | **`8,404`** (`31.19 s`) | **`8,936`** (`29.34 s`) | `64` |

*(Why `v1` prefill plateaus at `8.4–8.9K tok/s` — and why `v2` at `16K` chunk targets `~20–22K tok/s` — is explained directly from `nsys` traces in Section 5 below.)*

---

## 4. Quality & Stability Certification (`79G/152G`, `8.16M` KV, `XID_DELTA = 0`)

| Gate | Result | Details |
|---|---|---|
| **Coherence (`37 * 49`)** | **PASS** | Exact `'1813'` (`0.67 s`, `0` errors) |
| **`32K` Cold & Prefix-Resume Needles** | **PASS** | Exact `'ZEBRA-7491'` & `'7491'` across `256`-tok `DCP=2` superpage boundary |
| **`192K` Long-Context Exact Needle** | **PASS** | Exact `'SAPPHIRE-256K-90314'` (`192,064` prompt tok in `17.62 s`, exercises `PCIeSmP2PAllGather` active-KV recon) |
| **Adaptive Residency Topic Switch** | **PASS** | Python (`128.2 tok/s`) → Rust (`147.7 tok/s`) → Math (`100.9 tok/s`) cleanly promoting domain experts |
| **`HOTEL` (`60` runs, `C=8`, `temp=1`, `seed=103`)** | **`60/60` PASS** | `wrong=0`, `trunc=0`, `errs=0` |
| **`LAVD` (`20` runs, `C=8`, `temp=1`, `seed=103`)** | **`20/20` PASS** | `wrong=0`, `trunc=0`, `errs=0` |
| **`VISION` (`24` multimodal requests, `C=4`)** | **`24/24` PASS** | `6.23 s`, `fails=[]` |
| **Device Errors / Xids** | **`0` / `0`** | Zero server errors across all cert + Pareto + `nsys` runs (`XID_DELTA = 0`) |

---

## 5. `nsys` Forensic Findings & What's Coming in `v2` / `v3`

We captured full all-2-rank Nsight Systems (`nsys`) CUDA traces for `32K` prefill (`600 W OC`) and `32K C=1 / C=8` decode (`450 W OC`):

1. **`ThreadedExecutor` `cuEventQuery` Fix Verified on Hardware:**
   - `flare-rank-1` polling slowed **`263×`** (`0.96 µs → 252.2 µs` p50), GPU inter-graph decode gaps dropped to **`13.9–17.4 µs`**, AllReduce cross-rank skew dropped to **`0.45–0.87 µs`**, and CPU temps fell to **`52–57°C`**.
2. **Caught & Fixed Sibling `flare-xfer-tier` Spin-Storm (Runtime-Only, No Re-Export):**
   - `nsys` caught the two `tiered_moe` async transfer worker threads (`flare-xfer-tier`) still calling `cuEventQuery` every `0.62 µs` (`30.13M` calls in `25s` during `C=8` = `99.1%` of all `cuEventQuery` calls), contending on the NVIDIA driver mutex and inflating `cuGraphLaunch` **`2.6–3.1×` (`1.05 ms → 3.26 ms`)**!
   - **Already fixed in `flare-core` (`c6167fc8`)** using cache-line-isolated host-coherent `cuStreamWriteValue64_v2` wake words (`>99.8%` `cuEventQuery` reduction, zero ABI change — works directly on this `v1` core and `v2`).
3. **Why `v1` (`4K` Chunk) Prefill Plateaus at `8.9K` → `v2` (`16K` Chunk + VRAM Diet):**
   - In `v1` `32K` prefill, **`45.2%` (`1,649 ms`)** of GPU time is spent stalled in `tiered_moe_wait_kernel` because `4K` chunk compute (`~182 ms`) cannot hide cold expert H2D (`~210 ms`).
   - Raising chunk size **`4K → 16K`** increases compute per chunk to `~730 ms` (`3.3×` longer than cold H2D), hiding almost all `tiered_moe_wait` stalls and projecting **`~20–22K tok/s`** cold prefill!
   - **`v2` (already built & staged)** pairs `16K` chunk with a Tier-1 VRAM diet (`collective max_tokens=512`, `engram_chunk_rows=512` + in-place output, `wo_a` untiled `-688 MiB/GPU`, `prefill_skip_suffix=(16384,)`, `prune_wide_p64`) so `16K` prefill fits in **equal or less fixed VRAM than `v1` at `4K`**.
4. **`v3` Decode Architectural Target (`tiered_moe_gather_kernel`):**
   - `nsys` shows `tiered_moe_gather_kernel` accounts for **`17.4%` (`C=1`) → `40.4%` (`C=8` spec, `24.7 ms`)** of decode time while consuming **`2.3 GiB/GPU`** in staging/bypass buffers. Replacing gather-to-staging with direct-pool MXFP4 MoE indexing (`slot_ptrs[expert_id]`) is the major future lever for both decode throughput and extra VRAM.

---

## 6. Quick Start (`serve.sh` & `export.sh`)

- **Serve (`80.7G` `4.02M` KV sweet spot or `79G` `8.16M` KV):** see [serve.sh](serve.sh)
- **Export command used for `v1`:** see [export.sh](export.sh)
- **Built from `wave47-tp2-mxfp4` branch commits:**
  - `flare-core`: `8415f83b` (tested with `3e21026a`; `c6167fc8` adds `flare-xfer-tier` wake-word fix)
  - `flashinfer`: `546522746` (`PCIeSmP2PAllGather` + `FI #235/#478/#479/#561`)
  - `hyperflare-recipes`: `3bae9d21` (`is_tp2_mxfp4_offload` + `DCP=2` SM-P2P active-KV recon + `1214` knapsack)
