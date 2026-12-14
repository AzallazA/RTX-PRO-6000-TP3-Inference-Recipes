# Nsight Systems (`nsys`) & GPU Step Timing Profile — DeepSeek-V4.1-Flash (Wave 45.3, TP=3)

Detailed kernel-level Nsight Systems (`nsys`) profiling and Prometheus GPU step-timing characterization for **DeepSeek-V4.1-Flash-1214** on **Hyperflare Wave 45.3 (TP=3)**, with direct SQLite-verified comparisons against **DeepSeek-V4.1-Flash-1017** (Wave 45.3 and Wave 44.1).

---

## 1. Capture Setup & Methodology

- **Hardware:** `3 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB` (`SM120`, PCIe Gen5 x16, PCIe P2P enabled, ECC off, persistence mode on).
- **Power & Clocks:**
  - **Prefill traces:** `600 W` power limit (`600 W OC`: `+900 MHz` core offset, `+6,000 MHz` memory offset, `1,200–2,850 MHz` clock cap, pre-cooled to `≤ 38 °C` across all 3 GPUs).
  - **Decode traces & sustained 30s cert:** `450 W` power limit (`450 W OC`: `+900 MHz` core offset, `+6,000 MHz` memory offset, `1,200–2,850 MHz` clock cap).
- **Serving Configuration:** Wave 45.3 `flare` binary, zero custom recipe/`b12x` tuning env vars, `PREFILL=18432`, `PACKED_PREFILL=1`, `MAXC=16`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `--memory-limit -16M`, `RAM` Engram (`188.8 GiB`, plus NVMe Disk Engram `32 GiB` cache in the sustained decode cert), `--scheduler-policy interactive --scheduler-ttft-order shortest --scheduler-prefill-tail-merge true --scheduler-prefill-merge-min-rows 512`.
- **Nsight Systems Capture:** `nsys 2025.5.2` with `--trace=cuda --cuda-graph-trace=node --cudabacktrace=none --cuda-memory-usage=false`, capturing all 3 GPU ranks simultaneously across 5 traces (`8K first`, `8K warm`, `32K warm`, `128K warm` at `600 W OC`, plus `32K C=1` decode at `450 W OC`).
- **Sustained GPU Step Timings:** Measured separately without `nsys` overhead via `llm-decode-bench v0.9.2` (`30 s` per cell) using server Prometheus counters (`verification_gpu_nanoseconds`, `verification_graphs`, `verification_graphs_per_second`, `request_acceptance_length`, `embedding_readiness_nanoseconds`).
- **Stability:** `XID_DELTA = 0` (`0` GPU Xids before and after all `nsys` captures and sustained cert runs).

---

## 2. Cold Prefill Summary (`600 W OC`, `C=1`)

All four prefill traces were captured back-to-back in a single `nsys` session starting from a freshly booted server (`8K first` had zero prior warmups).

| Trace | Prompt Tokens | Chunks | Client Wall (ms) | Client `tok/s` | Active GPU Span (ms) | GPU `tok/s` | Rank Skew (`max − min`) | Host + HTTP Gap | Lazy Graph Instantiate / Upload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`8K` first (cold)**\* | `8,484` | `2` (`8,448` + `36`) | `157.3` | `53,949` | `154.85` | `54,790` | `0.006 ms` | `+2.5 ms` | `cuGraphInstantiate` `117.6 ms` + `Upload` `0.66 ms` (overlapped on CPU; `3.54 ms` GPU bubble) |
| **`8K` warm** | `8,159` | `1` (`8,159`) | `130.1` | `62,711` | `128.52` | `63,483` | `0.007 ms` | `+1.6 ms` | None (`0` calls) |
| **`32K` warm** | `32,809` | `2` (`18,432` + `14,377`) | `407.3` | `80,545` | `404.50` | `81,111` | `0.001 ms` | `+2.8 ms` | None (`0` calls) |
| **`128K` warm** | `131,134` | `8` (`7×18,432` + `2,110`) | `1,627.0` | `80,598` | `1,620.06` | `80,944` | `0.009 ms` | `+6.9 ms` | Tail graph: `Instantiate` `23.8 ms` + `Upload` `128.2 ms` (hidden behind Chunk 2; `0.67 ms` GPU gap) |

> **\*Notes on `8K first` vs `8K warm` and lazy CUDA graph upload:**
> - **Tokenization bucket note:** The cold `8K first` prompt tokenized to `8,484` tokens (`+325` tokens above `8K warm`'s `8,159` tokens because of its unique cache-busting tag), spilling `36` tokens past the `8,448`-token bucket into a `19.69 ms` second tail chunk (`cid=940`). Chunk 1 itself ran in `130.89 ms` vs `127.88 ms` on `8K warm`.
> - **Lazy graph overlap:** Because Wave 45.3 keeps `16` lazy prefill graph slots (`27` lazy prefill graphs total), first encounter of an uninstantiated bucket triggers `cuGraphInstantiateWithFlags` + `cuGraphUpload` on the CPU threads **concurrently** with the active GPU chunk. On `8K first`, the `117.55 ms` instantiation overlapped Chunk 1 (`37.59–168.50 ms`), leaving only a **`3.54 ms`** GPU bubble (`168.50–172.04 ms`) before the tail chunk ran (plus `22.1–22.7 ms` `cuGraphExecDestroy` after completion, outside client TTFT). On `128K warm`, instantiating and uploading the never-before-seen `2,110`-token tail graph during Chunk 2 left only a **`0.67 ms`** GPU gap before Chunk 3.
> - **Warm steady-state gap:** Once graphs are resident, inter-chunk GPU gaps drop to **`12–24 µs`**, and total client-wall vs GPU-span overhead (tokenization + HTTP + scheduling + stream sync) is just **`1.6–6.9 ms`** (`0.43%` of wall time at `128K`).

### Chunk-by-Chunk GPU Timing on `128K` Prefill (`131,134` Tokens, `600 W OC`)

| Chunk | Tokens | GPU 0 (ms) | GPU 1 (ms) | GPU 2 (ms) | 3-GPU Mean (ms) | Rank Skew (ms) | Inter-Chunk Gap (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Chunk 1** | `18,432` | `218.335` | `218.347` | `218.357` | `218.346` | `0.022` | — |
| **Chunk 2** | `18,432` | `216.226` | `216.231` | `216.224` | `216.227` | `0.007` | `0.022` |
| **Chunk 3** | `18,432` | `218.624` | `218.627` | `218.625` | `218.625` | `0.003` | `0.674`\* |
| **Chunk 4** | `18,432` | `220.217` | `220.212` | `220.215` | `220.215` | `0.004` | `0.024` |
| **Chunk 5** | `18,432` | `221.842` | `221.855` | `221.852` | `221.849` | `0.013` | `0.023` |
| **Chunk 6** | `18,432` | `223.437` | `223.428` | `223.428` | `223.431` | `0.009` | `0.024` |
| **Chunk 7** | `18,432` | `224.800` | `224.804` | `224.805` | `224.803` | `0.005` | `0.017` |
| **7 Full Chunks Mean** | **`18,432`** | **`220.497`** | **`220.501`** | **`220.501`** | **`220.499`** | **`0.009`** | **`83,592` tok/s** |
| **Chunk 8 (tail + final)** | `2,110` | `74.665` | `74.661` | `74.666` | `74.664` | `0.006` | `0.012` |
| **Total GPU Span** | **`131,134`** | **`1,620.056`** | **`1,620.053`** | **`1,620.062`** | **`1,620.057`** | **`0.009`** | **`80,944` tok/s** |

> \*The single `0.674 ms` gap before Chunk 3 is the tail of lazy `cuGraphUpload` waiting for Chunk 2's stream idle; all other chunk transitions are `0.012–0.024 ms`. From Chunk 2 to Chunk 7, per-chunk time grows smoothly by `+1.4–2.4 ms/chunk` as Sparse MLA + DSA indexer KV length increases from `36K` to `129K`.

---

## 3. Prefill `128K` Kernel Category Breakdown (`600 W OC`)

Because multiple streams overlap on SM120 (notably side-stream `Prefill128x256` shared-expert/projection kernels running concurrently alongside `W4A8MaterializedPhase1`, adding `+199.7 ms` / `+281.6 ms` / `+263.2 ms` of overlapped kernel duration on GPU 0 / 1 / 2), cumulative kernel time exceeds the `1,620.06 ms` wall-clock GPU span (`1,713.39 ms` on GPU 0; `1,780.31 ms` 3-GPU mean). Within the `1,620.06 ms` span, GPU active union is **`93.43%` / `93.95%` / `96.33%`** (kernels only) and **`98.17%` / `98.40%` / `98.80%`** (kernels + async DMA) across GPUs 0 / 1 / 2.

| Kernel Category | GPU 0 Total (ms) | 3-GPU Mean Total (ms) | GPU 0 `ms/full-ch` (7 ch) | 3-GPU Mean `ms/full-ch` (7 ch) | % of GPU 0 Kernel Time | % of 3-GPU Kernel Time |
|---|---:|---:|---:|---:|---:|---:|
| **Dense GEMM / `nvjet` / SwiGLU** (`Prefill128x256`, `DenseGemm`, `nvjet`, `SwiGLUQuant`)\* | `558.71` | `605.57` | `76.27` | `82.95` | `32.61%` | `34.01%` |
| **MoE W4A8 Phase 1** (`W4A8MaterializedPhase1`) | `394.86` | `402.91` | `53.78` | `54.92` | `23.05%` | `22.63%` |
| **Sparse MLA Attention & KV Cache** (`UnifiedPrefillMG`, `H24Prefill`, `ConcatAndCache`, `_split_kv_pack`) | `247.86` | `251.76` | `34.25` | `34.81` | `14.47%` | `14.14%` |
| **MoE W4A8 Phase 2** (`W4A8MaterializedPhase2`) | `212.85` | `215.01` | `29.17` | `29.48` | `12.42%` | `12.08%` |
| **mHC / Norm / Quant** (`FusedPartial`, `FusedFinalizeMxfp8`, `FusedMlaNormMxfp8`) | `115.38` | `115.73` | `15.86` | `15.92` | `6.73%` | `6.50%` |
| **PCIe Comm / DMA Support Kernels** (`Add3Launch`, `SmCopyLaunch`, `TrimmedOneshotLaunch`) | `51.27` | `54.54` | `6.76` | `7.22` | `2.99%` | `3.06%` |
| **Engram Lookup & Mix** (`_gather_host_rows_half`, `_lookup_a2a_chunk_vec4`, `FusedPostEngramMixBlocks4`) | `46.45` | `46.26` | `6.47` | `6.45` | `2.71%` | `2.60%` |
| **DSA Indexer (MXFP4)** (`MultiQueryFusedMXFP4`, `_index_norm_rotate_quant_cache`, `QuantizeWithRope`) | `43.39` | `45.22` | `5.44` | `5.70` | `2.53%` | `2.54%` |
| **CSF Scale & Weight Unpack** (`nvfp4_csf_Pair`, `_fused_unpack_wob_views3`, `_unpack_ffn_meta_only_views3`) | `27.52` | `27.63` | `3.80` | `3.81` | `1.61%` | `1.55%` |
| **MoE Routing & Pre-quant** (`SmemPrequantRoutePrefixScatter`, `WarpRouteTopK384K6`, `SmemPrequantRouteHist`) | `8.95` | `8.83` | `1.18` | `1.16` | `0.52%` | `0.50%` |
| **Other (Scheduler / Triton / Misc)** | `6.15` | `6.85` | `0.71` | `0.81` | `0.36%` | `0.38%` |
| **Cumulative Kernel Sum** | **`1,713.39`** | **`1,780.31`** | **`233.68`** | **`243.23`** | **`100.00%`** | **`100.00%`** |

> **\*`Prefill128x256 + nvjet` note & GPU 0 vs GPU 1/2 overlap:** Excluding `_zero_streamk_locks_kernel`, `Prefill128x256 + nvjet` averages **`76.08 ms/full-chunk`** on GPU 0 (`73.09 ms` `Prefill128x256` + `2.99 ms` `nvjet`) and **`82.76 ms/full-chunk`** 3-GPU mean (`87.78 ms` GPU 1, `84.42 ms` GPU 2). The GPU 1/2 delta comes almost entirely from `Prefill128x256Mxfp8Kernel (o768)` running concurrently on a side stream alongside `W4A8MaterializedPhase1` (`16.49 / 27.92 / 23.27 ms/ch` on GPUs 0/1/2) — it is completely hidden behind Phase 1, keeping overall chunk skew at `≤ 0.022 ms`.

### Async Copy-Engine (`memcpy` / `memset`) Activity on `128K` Prefill

| Transfer Kind | GPU 0 Ops | GPU 0 Volume | GPU 0 Engine Time (ms) | 3-GPU Mean Volume | 3-GPU Mean Engine Time (ms) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **P2P DMA (`PtoP`)** | `20,636` | `45.85 GB` | `840.90` | `44.43 GB` | `816.47` | PCIe Gen5 x16 AllGather / ReduceScatter / weight gather; **~91% overlapped with compute** |
| **Device-to-Device (`DtoD`)** | `5,797` | `24.19 GB` | `34.41` | `23.89 GB` | `35.97` | Intra-GPU staging / KV layout copies |
| **Device-to-Host (`DtoH`)** | `43` | `0.12 GB` | `2.35` | `0.12 GB` | `2.37` | Includes `119.7 MB` post-prefill host prefix-cache snapshot (async after final kernel) |
| **Host-to-Device (`HtoD`)** | `17` | `0.003 GB` | `0.14` | `0.003 GB` | `0.14` | Metadata & token IDs |
| **`memset`** | `20` | `< 0.001 GB` | `0.007` | `< 0.001 GB` | `0.007` | Zero-init scratch |

Across the `1,620.06 ms` prefill span, **exposed (unhidden) DMA wait time** is **`76.81 ms` (`4.74%`)** on GPU 0, **`72.07 ms` (`4.45%`)** on GPU 1, and **`39.98 ms` (`2.47%`)** on GPU 2.

---

## 4. Decode `32K C=1` `nsys` Kernel Breakdown (`450 W OC`)

### Trace Phase Isolation

The `w45_3_1214_decode_32k_c1_450w` trace captures a full uncached `32,665`-token prompt prefill (`37.55–505.94 ms`, `468.39 ms` at `450 W OC`) followed by `256` generated tokens (`506.80–1,205.58 ms`). Filtering strictly to graph launches containing `W4A8PersistentLayerMegakernel` isolates the pure decode phase:

- **Pure Decode GPU Span:** **`698.779 ms`** (`698.777 / 698.779 / 698.778 ms` across GPU 0/1/2; **`0.002 ms`** total rank skew).
- **Graph Launch Composition (`115` steps total):** `1` first-token bootstrap (`6.28 ms`, `40` layers) + **`112` full 43-layer speculative verify+draft steps** (`40` main target + `3` DSpark draft layers) + `2` final non-drafting tail steps (`4.41 ms`, `4.48 ms`).
- **43-Layer Verify+Draft Step Span (`n = 112`):** **`5.969 ms` mean / `5.969 ms` p50** (range `5.403–6.692 ms`; **`5.960 ms`** mean at the dominant `verify M=4` bucket, `n = 109`). Inter-GPU per-step skew averages **`13.2 µs`**.
- **GPU Active Union & Overlap (GPU 0, `n = 112`):** Kernel-active union is **`5.945 ms`** (**`99.70%`** of step span), while cumulative kernel sum is **`7.597 ms`** GPU 0 / **`7.608 ms`** 3-GPU mean (**`1.28×`** overlap ratio from Programmatic Dependent Launch [PDL] + multi-stream execution).
- **Inter-Step Host Gap:** Across steady-state steps (`n = 110`), median host gap between consecutive verify graphs is **`12.5 µs`** (`22.2 µs` mean). Four one-time gaps `> 0.5 ms` (`1.16`, `4.00`, `3.97`, `4.19 ms`) correspond to lazy `cuGraphInstantiateWithFlags` (`9` calls across 3 GPUs, max `3.28 ms`) + `cuGraphUpload` (`9` calls, max `0.33 ms`) on first encounter of new speculative batch buckets.

### Per-Kernel Timings Across All 3 GPUs (Pure Decode Phase)

| Kernel / Operator | Calls (GPU 0) | GPU 0 Mean (µs) | GPU 1 Mean (µs) | GPU 2 Mean (µs) | 3-GPU Mean (µs) | Role |
|---|---:|---:|---:|---:|---:|---|
| **`W4A8PersistentLayerMegakernel` (all 43 layers)** | `4,936` | **`96.47`** | **`96.57`** | **`96.40`** | **`96.48`** | Fused `W_o` + PCIe AR + mHC + Router + W4A8 MoE + Shared + PCIe AR |
| ↳ *Main 40 target layers* (43-layer steps) | `4,480` | `98.79` | `98.91` | `98.73` | **`98.81`** | Target verification layers (`M=4`: `98.74 µs` GPU 0) |
| ↳ *DSpark 3 draft layers* (43-layer steps) | `336` | `74.66` | `74.51` | `74.46` | **`74.54`** | 3-layer DSpark speculative drafter |
| **`DenseGemmKernel` (`q_b`, `o1280`)** | `4,936` | `15.32` | `15.42` | `15.43` | **`15.39`** | MLA query up-projection |
| **`DenseGemmKernel` (`qkv_a`, `o5120`, `split-K=5`)** | `4,896` | `7.39` | `7.29` | `7.36` | **`7.35`** | Fused QKV down-projection (`gridY=5`, PDL-overlapped) |
| **`reduce_norm_mxfp8_kernel` (`mla_reduce_norm`)** | `4,896` | `7.58` | `7.54` | `7.57` | **`7.56`** | Split-K reduction + RMSNorm + MXFP8 quant |
| **`H24DecodeKernel` (all variants)** | `4,896` | `10.82` | `10.86` | `10.98` | **`10.88`** | Sparse MLA paged decode attention |
| ↳ *Primary `h24_split` (`o42241`)* | `4,142` | `10.57` | `10.59` | `10.73` | **`10.63`** | Steady-state 32K sparse MLA decode |
| **`SparseMLASplitDecodeSinkMergeKernel`** | `4,896` | `3.32` | `3.32` | `3.35` | **`3.33`** | Split-K attention sink merge |
| **`ReadOnlyFnFusedM18` (mHC split-lagged)** | `4,893` | `9.68` | `9.75` | `9.84` | **`9.76`** | Overlapped on side stream with `H24Decode` |
| **`nvjet_sm120_tss_mma_64x8x128_5`** | `112` | `224.64` | `225.46` | `225.12` | **`225.07`** | Target FP8 LM head |
| **`NVFP4MultiRowTCGemvKernel`** | `110` | `65.35` | `65.31` | `65.33` | **`65.33`** | DSpark draft LM head |
| **`MXFP8MultiRowTCGemvKernel` (Engram `gx=800`)** | `222` | `38.29` | — | — | `38.10`\* | Wave 45.3 huge-N Engram (`n_per_cta=32, split_k=1`, halved `1,600→800` CTAs) |
| **`DSAFusedIndexerKernel`** | `802` | `11.19` | `11.14` | `11.17` | **`11.17`** | Sparse MLA top-k indexer |
| **`OneshotLaunch` (PCIe collective)** | `457` | `8.12` | `10.73` | `9.98` | **`9.61`** | Standalone PCIe oneshot allreduce (outside `W4A8PersistentLayer`) |
| **`WordExchange` (PCIe collective)** | `906` | `3.21` | `3.22` | `3.01` | **`3.15`** | Token/logit/proposal word exchange across 3 GPUs |
| **`_verify_metadata_pack_kernel`** | `112` | `1.17` | `1.17` | `1.18` | **`1.17`** | Wave 45.3 fused `Metadata.pack_verify` |

> \*`38.10 µs` 3-GPU mean covers all `230` huge-N Engram calls (`222` at `gx=800` + `8` at `gx=1600` on larger-M steps).

### Per-Step Category Breakdown (`112` Full 43-Layer Verify+Draft Steps)

| Category | GPU 0 (µs/step) | 3-GPU Mean (µs/step) | % of GPU 0 Kernel Sum | % of 3-GPU Kernel Sum |
|---|---:|---:|---:|---:|
| **MoE + `W_o` + PCIe AR Megakernel (`W4A8PersistentLayer`)** | `4,175.5` | `4,176.1` | `54.96%` | `54.89%` |
| **Dense GEMM: `q_b` (`o1280`)** | `660.4` | `663.4` | `8.69%` | `8.72%` |
| **Sparse MLA Attention & KV Cache** | `620.2` | `623.3` | `8.16%` | `8.19%` |
| **mHC / RMSNorm** | `443.1` | `446.3` | `5.83%` | `5.87%` |
| **MLA Reduce + Norm (`reduce_norm_mxfp8`)** | `326.0` | `325.3` | `4.29%` | `4.28%` |
| **Dense GEMM: `qkv_a` split-K=5 (`o5120`)** | `319.0` | `317.1` | `4.20%` | `4.17%` |
| **Target LM Head (`nvjet` FP8)** | `224.6` | `225.1` | `2.96%` | `2.96%` |
| **BF16 GEMV (Router / Indexer / Aux)** | `161.4` | `159.2` | `2.12%` | `2.09%` |
| **Aux MXFP8 GEMV (`index_q` + deferred `start_prepare_main`)**\* | `151.4` | `151.7` | `1.99%` | `1.99%` |
| **DSA Indexer (MXFP4 / Fused)** | `122.2` | `121.9` | `1.61%` | `1.60%` |
| **Spec Sampling / Verify / Commit / Prologue** | `111.4` | `111.8` | `1.47%` | `1.47%` |
| **Engram Projection (`MXFP8MultiRowTCGemv` huge-N)**\* | `76.6` | `76.6` | `1.01%` | `1.01%` |
| **DSpark Draft LM Head (`NVFP4MultiRowTCGemv`)** | `64.2` | `64.2` | `0.84%` | `0.84%` |
| **Engram Lookup & Mix** | `60.1` | `59.8` | `0.79%` | `0.79%` |
| **PCIe Collectives (`OneshotLaunch` + `WordExchange`)** | `57.9` | `63.1` | `0.76%` | `0.83%` |
| **Other (Triton / Scheduler / Misc)** | `22.8` | `22.8` | `0.30%` | `0.30%` |
| **Cumulative Kernel Sum (`1.28×` PDL/stream overlap)** | **`7,596.8`** | **`7,607.7`** | **`100.00%`** | **`100.00%`** |
| **Actual Wall-Clock GPU Step Span** | **`5,963.1`** | **`5,969.0`** | — | *(99.70% active union)* |

> \*Direct trace confirmation of Wave 45.3 stream overlap: in steady-state step `cid=22841`, Engram `MXFP8MultiRowTCGemv` (`gx=800`, `42.4 µs`) runs on stream `662` overlapped with Layer 0 attention (`0.477–0.520 ms`), and deferred `start_prepare_main` (`44.2 µs` + `3.1 µs` + `6.1 µs`) runs on stream `666` completely in parallel with `_score_tiles` + `WordExchange` + `_correction_tiles_deferred` on stream `662` (`5.843–5.896 ms`). Decode-phase `memcpy` on GPU 0 totals only `0.83 ms` across the entire `698.8 ms` decode span (`0.19 ms` HtoD, `0.63 ms` DtoH, `0.006 ms` DtoD).

---

## 5. Sustained Decode GPU Step Timings (Prometheus, `450 W OC`)

Measured across `30 s` sustained steady-state windows per cell (`llm-decode-bench v0.9.2`, zero `nsys` overhead). `GPU ms/step = verification_gpu_nanoseconds / verification_graphs / 1e6`; `GPU Duty Cycle = (verification_gpu_nanoseconds / 1e9) / measurement_seconds`.

### RAM Engram (`189 GiB` Host RAM)

| Context | Concurrency | Verify Graphs (`30 s`) | `GPU ms/step` | Wall `ms/step` | Host Gap (`µs/step`) | `steps/s` (`verif/s`) | GPU Duty Cycle | Accept Len | Aggregate `tok/s` | Avg 3-GPU Power |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`32K`** | `C=1` | `5,053` | **`5.927`** | `5.937` | `10` | **`168.43`** | **`99.83%`** | `2.368` | `398.9` | `982 W` |
| **`32K`** | `C=4` | `3,060` | **`9.794`** | `9.804` | `10` | **`102.00`** | **`99.89%`** | `2.355` | `931.5` | `1,110 W` |
| **`32K`** | `C=8` | `2,207` | **`13.578`** | `13.593` | `15` | **`73.57`** | **`99.89%`** | `2.402` | `1,334.3` | `1,171 W` |
| **`32K`** | `C=16` | `1,626` | **`18.433`** | `18.459` | `26` | **`54.17`** | **`99.86%`** | `2.309` | `1,862.6` | `1,242 W` |
| **`128K`** | `C=1` | `4,948` | **`6.050`** | `6.063` | `13` | **`164.94`** | **`99.79%`** | `2.478` | `408.7` | `1,006 W` |
| **`128K`** | `C=4` | `3,040` | **`9.845`** | `9.868` | `23` | **`101.33`** | **`99.77%`** | `2.438` | `952.3` | `1,133 W` |
| **`128K`** | `C=8` | `2,216` | **`13.524`** | `13.538` | `14` | **`73.87`** | **`99.90%`** | `2.292` | `1,286.1` | `1,182 W` |
| **`128K`** | `C=16` | `1,627` | **`18.420`** | `18.439` | `19` | **`54.23`** | **`99.90%`** | `2.270` | `1,827.2` | `1,252 W` |

### NVMe Disk Engram (`32 GiB` RAM Cache + Graph-Driven Lookahead Prefetch)

| Context | Concurrency | Verify Graphs (`30 s`) | `GPU ms/step` | Wall `ms/step` | Host Gap (`µs/step`) | `steps/s` (`verif/s`) | GPU Duty Cycle | Engram Readiness Stall | Cache Hits / Misses | Accept Len | Aggregate `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`32K`** | `C=1` | `4,789` | **`6.255`** | `6.265` | `10` | **`159.63`** | **`99.85%`** | **`0.0 ms`** | `284.6K / 662.1K` | `2.478` | `395.5` |
| **`32K`** | `C=4` | `2,922` | **`10.255`** | `10.270` | `15` | **`97.37`** | **`99.85%`** | **`0.0 ms`** | `914.8K / 838.4K` | `2.489` | `925.6` |
| **`32K`** | `C=8` | `2,173` | **`13.792`** | `13.806` | `15` | **`72.43`** | **`99.89%`** | **`0.0 ms`** | `1.45M / 949.4K` | `2.323` | `1,271.0` |
| **`32K`** | `C=16` | `1,586` | **`18.907`** | `18.916` | `9` | **`52.87`** | **`99.95%`** | **`0.0 ms`** | `2.32M / 969.9K` | `2.311` | `1,824.2` |
| **`128K`** | `C=1` | `4,834` | **`6.191`** | `6.206` | `15` | **`161.13`** | **`99.76%`** | **`0.0 ms`** | `398.6K / 532.5K` | `2.411` | `388.6` |
| **`128K`** | `C=4` | `3,041` | **`9.843`** | `9.865` | `22` | **`101.36`** | **`99.77%`** | **`0.0 ms`** | `1.10M / 625.4K` | `2.339` | `906.8` |
| **`128K`** | `C=8` | `2,220` | **`13.488`** | `13.513` | `26` | **`74.00`** | **`99.81%`** | **`0.0 ms`** | `1.67M / 691.2K` | `2.329` | `1,281.5` |
| **`128K`** | `C=16` | `1,591` | **`18.854`** | `18.857` | `3` | **`53.03`** | **`99.98%`** | **`0.0 ms`** | `2.51M / 787.9K` | `2.280` | `1,807.4` |

Key Prometheus takeaways:
- **Near-100% GPU saturation:** Across all 8 RAM cells, the GPUs spend **`99.77%–99.90%`** of wall clock inside verification CUDA graphs, with only **`10–26 µs/step`** of host scheduling/sync gap.
- **Context-invariant decode step latency:** Moving from `32K` to `128K` adds only `+0.123 ms/step` (`+2.1%`) at `C=1` and **`-0.013 ms/step` (`-0.1%`)** at `C=16`, confirming Sparse MLA + DSA top-k indexing keeps decode step cost flat out to `128K`.
- **Zero NVMe readiness stalls:** `embedding_readiness_nanoseconds = 0` across all 8 NVMe Disk Engram cells (`99.76%–99.98%` GPU duty cycle); the small `+0.00–0.47 ms/step` difference vs RAM comes from background PCIe traffic rather than synchronous waits.

---

## 6. Verified Cross-Wave & Cross-Checkpoint Deltas (Direct SQLite Queries)

All numbers below are queried directly from matched `nsys` SQLite traces captured on the same 3-GPU system (`600 W OC` prefill / `450 W OC` decode).

### 128K Prefill (7 Full `18,432`-Token Chunks, `600 W OC`)

| Metric | Wave 44.1 (`1017`) | Wave 45.3 (`1017`) | **Wave 45.3 (`1214`)** | Delta (`1214` W45.3 vs W44.1) |
|---|---:|---:|---:|---:|
| **`Prefill128x256 + nvjet` (GPU 0, `ms/chunk`)** | `88.39` | `74.11` | **`76.08`** | **`-12.31 ms/chunk`** (`-13.9%`) |
| **`Prefill128x256 + nvjet` (3-GPU mean, `ms/chunk`)** | `94.94` | `79.34` | **`82.76`** | **`-12.18 ms/chunk`** (`-12.8%`) |
| **`MoE W4A8 Phase 1 + 2` (GPU 0, `ms/chunk`)** | `79.81` | `80.32` | `82.95` | `+3.14 ms/chunk` *(routing distribution)* |
| **`Engram Lookup & Mix` (GPU 0, `ms/chunk`)** | `7.84` | `7.88` | **`6.47`** | **`-1.37 ms/chunk`** |
| **7-Chunk Mean Span (`ms/chunk`)** | `217.88` | **`216.94`** | `220.50` | `+2.62 ms/chunk` (`-0.94 ms/ch` on matched `1017`) |
| **Full `128K` GPU Span (all 8 chunks, `ms`)** | `1,605.11` | **`1,599.45`** | `1,620.06` | `+14.95 ms` (`-5.66 ms` on matched `1017`) |

### 32K `C=1` Decode (43-Layer Verify+Draft Steps, `450 W OC`)

| Metric | Wave 44.1 (`1017`, `n=45`) | Wave 45.3 (`1017`, `n=49`) | **Wave 45.3 (`1214`, `n=112`)** | Delta (`1214` W45.3 vs W44.1 / `1017` W45.3) |
|---|---:|---:|---:|---:|
| **43-Layer Step GPU Span (mean, `ms`)** | `6.083` | `6.025` | **`5.969`** | **`-114 µs`** vs W44.1 / **`-56 µs`** vs `1017` W45.3 |
| **Matched `verify M=4` Step GPU Span (mean, `ms`)** | `6.069` (`n=43`) | `6.038` (`n=48`) | **`5.960`** (`n=109`) | **`-109 µs`** vs W44.1 / **`-78 µs`** vs `1017` W45.3 |
| **`W4A8PersistentLayer` (all decode calls, 3-GPU mean, `µs`)** | `97.34` | `98.47` | **`96.48`** | **`-0.86 µs`** vs W44.1 / **`-1.99 µs`** vs `1017` W45.3 |
| **`W4A8PersistentLayer` (main 40 layers, 3-GPU mean, `µs`)** | `99.79` | `100.39` | **`98.81`** | **`-0.98 µs`** vs W44.1 / **`-1.58 µs`** vs `1017` W45.3 |
| **`DenseGemm q_b` (`o1280`, 3-GPU mean, `µs`)** | `12.49`\* | `15.64` | **`15.39`** | **`-0.25 µs`** vs `1017` W45.3 |
| **`DenseGemm qkv_a` (`o5120, split-K=5`, 3-GPU mean, `µs`)** | `7.13` | `7.32` | `7.35` | `+0.22 µs` / `+0.03 µs` |
| **`H24Decode` primary `h24_split` (3-GPU mean, `µs`)** | `6.98` | `10.67` | **`10.63`** | **`-0.04 µs`** vs `1017` W45.3 |
| **Engram `MXFP8MultiRowTCGemv` CTA Grid** | `1,600` CTAs | **`800` CTAs** | **`800` CTAs** | **`2×` fewer CTAs** (`n_per_cta=32, split_k=1`) |
| **DSA `index_q` `MXFP8MultiRowTCGemv` (`gx=256`)** | `16` calls (unpinned) | `392` (`8/step`) | **`920` (`8/step`)** | Pinned RoPE `MXFP8MultiRowTCGemv` active |
| **Fused `_verify_metadata_pack_kernel` (3-GPU mean)** | *(absent)* | `1.32 µs` | **`1.17 µs`** | Replaces multi-kernel verify metadata packing |

> \*In Wave 44.1, `DenseGemm o1280` included `+352` smaller unpinned `index_q` calls, lowering its arithmetic mean relative to Wave 45.3 where `index_q` is pinned to `MXFP8MultiRowTCGemv` (`gx=256`).

---

## 7. Bottleneck & Next-Wave Engineering Takeaways

1. **Host & Scheduling Overhead Is Effectively Zero:** Sustained decode GPU duty cycle is **`99.77%–99.90%`** (`10–26 µs` host gap per step), and warm `128K` prefill exposes only `6.9 ms` (`0.43%`) of client/host gap with `12–24 µs` inter-chunk transitions. Further gains must come from **on-GPU kernel efficiency** or **speculative acceptance length**, not host scheduling.
2. **Decode Critical Path = `W4A8PersistentLayerMegakernel` (`54.9%` of cumulative kernel time):** At `C=1`, `43` calls consume `4.18 ms` of the `5.97 ms` verify+draft step (`98.8 µs` across 40 main layers + `74.5 µs` across 3 DSpark layers). Every `1 µs/layer` shaved inside `W4A8PersistentLayer` saves `~43 µs/step` (`+0.7%` verif/s). Secondary decode targets are `q_b` (`663 µs/step`, `8.7%`), `Sparse MLA` (`623 µs/step`, `8.2%`), `mHC / RMSNorm` (`446 µs/step`, `5.9%`), `mla_reduce_norm` + `qkv_a` (`642 µs/step`, `8.5%`), and the unoverlapped `225 µs` FP8 target LM head (`3.0%`).
3. **Prefill `128K` Is Compute-Dominated with Tight P2P Overlap (`98.2%–98.8%` Active Union):** Three compute families represent **`85.1%`** of GPU 0 kernel time (`85.4%` 3-GPU mean): `MoE W4A8 Phase 1 + 2` (`35.5%`, `82.9 ms/full-chunk`), `Dense GEMM / nvjet / SwiGLU` (`32.6%`, `76.3 ms/full-chunk`), and `Sparse MLA + DSA Indexer` (`17.0%`, `39.7 ms/full-chunk`). Meanwhile `45.85 GB/GPU` of P2P DMA is `~91%` hidden behind compute, leaving **`40–77 ms`** (`2.5%–4.7%` of span) of exposed DMA wait time plus **`15.9 ms/chunk`** in `mHC / Norm / Quant` and **`3.8 ms/chunk`** in `CSF Scale & Weight Unpack` as the next concrete prefill optimization targets.
4. **NVMe Disk Engram Already Hides Storage Latency Completely:** With `0.0 ms` `embedding_readiness_nanoseconds` and `99.76%–99.98%` GPU duty cycle across all 8 cells (`32K–128K`, `C=1–16`), NVMe Disk Engram is no longer stall-bound; the residual `0.0–0.47 ms/step` delta vs RAM reflects PCIe bandwidth sharing during concurrent H2D cache fills.

---

*See [README.md](README.md) for the full quality evaluation A/B (`1214` vs `1017`), headline throughput tables, and upstream PR list, and [EXPORT.md](EXPORT.md) for step-by-step build and reproduction instructions.*
