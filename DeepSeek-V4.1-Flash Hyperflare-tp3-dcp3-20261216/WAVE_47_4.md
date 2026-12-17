# Wave 47.4 Update — DeepSeek-V4.1-Flash-1214 `TP=3 DCP=3` (2026-12-17)

> **Return to main folder:** [README.md](README.md) · **Full Wave 47.3 Technical Paper:** [PAPER.md](PAPER.md) · **TP=3 Build Guide:** [EXPORT.md](EXPORT.md) · **TP=4 (`DCP=2/4`) Guide & Scripts:** [EXPORT_TP4.md](EXPORT_TP4.md) ([export_tp4.sh](export_tp4.sh), [serve_tp4.sh](serve_tp4.sh))

**Wave 47.4** is an open-PR-free optimization and correctness release built directly on top of Wave 47.3 (`gb202-tp3-202612170945`, `97` graphs, `7,445` kernels, **`7.30M` default static KV**, Elastic VMM **default OFF**, `MTP=5`). It eliminates the Wave 47.3 `8K` prefill setup penalty (`+10.6%`), closes high-concurrency decode overhead (`+3.1%–4.3%` `verif/s` at `C=16`, matching/beating Non-DCP at `32K C=16`), removes host `cuEventQuery` mutex storms (`79×–135×` fewer calls, `67×` lower max `C=16` inter-graph dispatch stall), and integrates the **planar SoA MXFP4 index-page reconstruction fix** ([AzallazA/hyperflare-recipes#1](https://github.com/AzallazA/hyperflare-recipes/pull/1) by Martin Vit) across both the Triton/CPU path and Wave 47.4's new CuTe DSL P2P kernel.

![Wave 47.4 vs Wave 47.3 Benchmarks and nsys Forensics](wave47_4_dcp3_vs_w47_3_and_nsys.png)

---

## What Changed: Wave 47.3 → Wave 47.4

Wave 47.4 keeps **zero unmerged upstream PRs** — only merged upstream commits (`flare-core #1142` hybrid RAM+disk Engram, `flashinfer #235` A4 prefill spill elimination + L2 discard), [PR #1](https://github.com/AzallazA/hyperflare-recipes/pull/1), and our incremental Wave 47.4 kernel/runtime improvements (`55` files total across all 3 repos; `22` files from merged `#1142/#235`):

| Repo | Wave 47.3 → Wave 47.4 Commits | Incremental Diff | Key Changes |
|---|---:|---|---|
| **`flare-core`** (`5982e541` → `90a3f895`) | `7` commits (`24` files, `+3,750 / -240`) | [flare-core-w47.3-to-w47.4.patch](tp3-patches/diffs/flare-core-w47.3-to-w47.4.patch) | Merged `#1142` hybrid RAM+disk Engram; **`ThreadedExecutor` + `AsyncTransfer` (`flare-xfer-tier`) `cuEventQuery` mutex-storm fix** (`PinnedWakeWords` cache-line-isolated `cuStreamWriteValue64_v2` wake words, `wake_polled` retry throttle, depth-1 peer `wake_seq` poke). |
| **`flashinfer`** (`3b8a9bdb6` → `99bb8d16c`) | `7` commits (`18` files, `+6,167 / -453`) | [flashinfer-w47.3-to-w47.4.patch](tp3-patches/diffs/flashinfer-w47.3-to-w47.4.patch) | Merged `#235` A4 prefill spills + L2 discard; **dynamic `(start_sp, end_sp)` CuTe DSL `PCIeDCPKVReconstruct`** (with compile-time `planar_index=True` SoA support, `0` spills); **zero-DMA `PCIeSmP2PAllGather`** (raw `int32` owner top-K broadcast, `6×` smaller wire payload); **contiguous per-rank packed `DCPKVGatherLaunch`** with `C=1` CTA split. |
| **`hyperflare-recipes`** (`ef156d42` → `28d518f6`) | `12` commits (`13` files, `+3,694 / -196`) | [hyperflare-recipes-w47.3-to-w47.4.patch](tp3-patches/diffs/hyperflare-recipes-w47.3-to-w47.4.patch) | **[PR #1](https://github.com/AzallazA/hyperflare-recipes/pull/1) planar SoA MXFP4 index-page fix** (`[P*64 E2M1 data \| P*4 UE8M0 scales]` instead of AoS `[P, 68]`, plus `already_mapped` guard in `attention.py` `fused_mxfp8_wo`); dynamic `PCIeDCPKVReconstruct` wiring + prefill DMA overlap on `L2/L8/L14`; **A2 follower `scratch_indices` reuse** (`40× → 10×` tiled prefill gathers); **fused 1-op `_fused_owner_topk_kernel`** (fusing candidate prep + `local_to_global` + 4-pass MSB radix top-K) + raw-`int32` `PCIeSmP2PAllGather`. |

### Full Pinned Wave 47.4 Patches (over Upstream Bases)
- [tp3-patches/flare-core-wave47.4.patch](tp3-patches/flare-core-wave47.4.patch) (over `NVIDIA/hyperflare-inference @ c9c0c364`)
- [tp3-patches/flashinfer-wave47.4.patch](tp3-patches/flashinfer-wave47.4.patch) (over `local-inference-lab/flashinfer @ 03328b4a`)
- [tp3-patches/hyperflare-recipes-wave47.4.patch](tp3-patches/hyperflare-recipes-wave47.4.patch) (over `local-inference-lab/hyperflare-recipes @ 58c86ad8`)
- *(Note: `tp3-patches/hyperflare-recipes-wave47.3.patch` has also been refreshed to `45f6f912` to include the PR #1 planar SoA index fix for anyone staying on Wave 47.3.)*

---

## Quality & Stability Certification (`XID_DELTA = 0`)

Measured on `3 × RTX PRO 6000 Blackwell 96 GB` (`ECC OFF`, `--memory-limit -16M`, Elastic VMM default OFF, **`7,296,000` KV tokens / `19,000` pages / `575` shared snapshots**):

| Gate | Result | Notes & Compact Log |
|---|---|---|
| **Coherence + `32K` Cold & Prefix-Resume Needles** | **PASS** (`1813`, `ZEBRA-7491`, `1947-ARBEZ`) | [w47_4_dcp3_qual_summary.log](logs/wave47.4/w47_4_dcp3_qual_summary.log) |
| **`ESTONIA` (60 runs, `C=8`, reasoning max)** | **`60/60` exact (`0` decoys, `0` err)** | Verified PR #1 planar index fix ([w47_4_dcp3_estonia.log](logs/wave47.4/w47_4_dcp3_estonia.log)) |
| **`HOTEL` (60 runs, `C=8`, reasoning max)** | **`60/60` exact (`0` wrong, `0` err)** | [w47_4_dcp3_hotel.log](logs/wave47.4/w47_4_dcp3_hotel.log) |
| **`LAVD` (20 runs, `C=8`, reasoning max)** | **`20/20` exact (`0` wrong, `0` err)** | [w47_4_dcp3_lavd.log](logs/wave47.4/w47_4_dcp3_lavd.log) |
| **`VISION` Multimodal (`24` reqs @ `C=4`)** | **`24/24` PASS (`1.47s`, `0` fails)** | [w47_4_dcp3_vision_verify.json](logs/wave47.4/w47_4_dcp3_vision_verify.json) |
| **`512K` Cold Prefill + Exact Needle (`>262K` tiled fallback)** | **PASS (`SAPPHIRE-51209`, `9.58s`)** | Was `FAIL` before PR #1 planar index fix ([w47_4_dcp3_workloads.json](logs/wave47.4/w47_4_dcp3_workloads.json)) |
| **`1M` Exact Needle (`988,979` tok)** | **PASS (`OBSIDIAN-1000K-74921`, `15.93s`)** | `62,065` client tok/s ([w47_4_dcp3_1m_needle.log](logs/wave47.4/w47_4_dcp3_1m_needle.log)) |
| **Fixed-Draft `d=5` (`C=1 → C=2 → C=1`)** | **`12/12` PASS (`3/3`, `6/6`, `3/3`)** | [w47_4_dcp3_fixed_d5.json](logs/wave47.4/w47_4_dcp3_fixed_d5.json) |
| **Multi-Turn Agentic (`8×3` turns, `16K` shared sys)** | **PASS (`66.58%` cache hit, `394.6 tok/s`)** | [w47_4_dcp3_workloads.json](logs/wave47.4/w47_4_dcp3_workloads.json) |
| **Host Thermals & Device Stability** | **`58.8°C` post-decode CPU, `0` server errors, `XID_DELTA=0`** | `MWAITX` + `PinnedWakeWords` |

---

## Matched Benchmarks: Wave 47.4 vs Wave 47.3 vs Non-DCP

### 1. Sustained Decode (`450W OC`, `MTP=5` Adaptive, `30s/cell`)

Both aggregate throughput (`tok/s`) and batch verifier step rate (`verif/s`, independent of speculative acceptance variance) are shown:

| Context × Conc | W47.3 Non-DCP (`2.65M` KV) | W47.3 `DCP=3` (`7.31M` KV) | **Wave 47.4 `DCP=3` (`7.30M` KV)** | W47.4 vs W47.3 (`verif/s`) | W47.4 vs Non-DCP (`verif/s`) |
|---|---:|---:|---:|---:|---:|
| `32K C=1` | `410` (`165.1`) | `383` (`156.9`) | **`395`** (`155.0`) | `-1.2%` | `-6.1%` |
| `32K C=4` | `932` (`103.1`) | `884` (`97.7`) | **`920`** (`98.6`) | **`+1.0%`** | `-4.3%` |
| `32K C=8` | `1,298` (`72.5`) | `1,227` (`72.5`) | **`1,229`** (`71.5`) | `-1.4%` | `-1.4%` |
| **`32K C=16`** | `1,829` (`52.4`) | `1,737` (`51.0`) | **`1,762` (`52.6`)** | **`+3.1%`** | **`+0.3%`** |
| `128K C=1` | `405` (`162.5`) | `369` (`157.6`) | **`374`** (`158.2`) | **`+0.4%`** | `-2.6%` |
| **`128K C=4`** | `931` (`101.0`) | `899` (`96.7`) | **`876` (`99.2`)** | **`+2.7%`** | **`-1.8%`** |
| **`128K C=8`** | `1,272` (`72.9`) | `1,215` (`70.0`) | **`1,231` (`71.5`)** | **`+2.1%`** | **`-2.0%`** |
| **`128K C=16`** | `1,840` (`53.3`) | `1,746` (`50.2`) | **`1,753` (`52.4`)** | **`+4.3%`** | **`-1.8%`** *(was `-5.8%`)* |
| `256K C=1` | — | `390` (`156.0`) | **`387`** (`157.2`) | **`+0.8%`** | — |
| `256K C=4` | — | `862` (`98.4`) | **`906`** (`97.3`) | `-1.0%` | — |
| **`256K C=8`** | — | `1,223` (`69.1`) | **`1,253` (`71.6`)** | **`+3.6%`** | — |
| **`256K C=16`** | — | `1,726` (`49.9`) | **`1,734` (`51.0`)** | **`+2.2%`** | *Exceeds Non-DCP KV* |
| `512K C=1` | — | `378` (`154.5`) | **`391`** (`153.9`) | `-0.3%` | — |
| `512K C=5` | `1,003` (`90.3`) | `988` (`85.9`) | **`983`** (`84.7`) | `-1.4%` | `-6.2%` |
| **`512K C=13`** | — | `1,535` (`54.8`) | **`1,557` (`56.4`)** | **`+2.9%`** | *`2.6×` Non-DCP conc* |
| **`1M C=1`** | — | `374` (`149.3`) | **`369` (`154.1`)** | **`+3.2%`** | — |
| **`1M C=7`** | — | `1,145` (`77.1`) | **`1,130` (`77.6`)** | **`+0.7%`** | *`3.5×` Non-DCP conc* |

*(Logs: [decode_450w_oc](logs/wave47.4/w47_4_dcp3_decode_450w_oc.log), [decode_512k](logs/wave47.4/w47_4_dcp3_decode_512k_450w_oc.log), [decode_1m](logs/wave47.4/w47_4_dcp3_decode_1m_450w_oc.log).)*

### 2. Cold Prefill (`600W OC` & `600W Stock`, Server GPU `tok/s`)

| Context | W47.3 Non-DCP (`600W OC`) | W47.3 `DCP=3` (`600W OC`) | **Wave 47.4 `DCP=3` (`600W OC`)** | W47.4 vs W47.3 (`OC`) | W47.4 vs Non-DCP (`OC`) | **Wave 47.4 `DCP=3` (`600W Stock`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`8K`** | `62,592` | `55,184` | **`61,041`** | **`+10.61%`** | **`-2.48%`** *(was `-11.8%`)* | **`57,014`** (`+10.09%` vs W47.3!) |
| **`32K`** | `79,534` | `75,910` | **`78,561`** | **`+3.49%`** | **`-1.22%`** | `65,231`* |
| `64K` | `79,768` | `76,872` | `72,907`* | `-5.16%`* | `-8.60%`* | `65,092`* |
| **`128K`** | `77,508` | `75,176` | **`77,864`** | **`+3.58%`** | **`+0.46%`** *(beats Non-DCP!)* | **`68,383`** (`+1.78%` vs W47.3) |
| **`256K`** | `76,724` | `75,017` | **`76,483`** | **`+1.95%`** | **`-0.31%`** | **`66,907`** (`+0.18%` vs W47.3) |
| `512K`† | `74,733` | `73,931` | `73,084`† | `-1.15%`† | `-2.21%`† | `63,962`† |
| `768K`† | `71,113` | `70,883` | `69,857`† | `-1.45%`† | `-1.77%`† | `61,002`† |
| `1M`† | `68,695` | `68,123` | `66,509`† | `-2.37%`† | `-3.18%`† | `58,089`† |

*\*Measurement artifact in this single sweep: `32K`/`64K` Stock and `64K` OC happened to execute `3` and `5` chunks instead of `2` and `4` (`+1` chunk split).*
*†Thermal droop note: Wave 47.4 ran all 8 prefill lengths (`8K..1M`) back-to-back right after `QUAL` without inter-point cooling, reaching **`87°C` (OC) / `91°C` (Stock)** at `512K–1M` vs `81°C / 77°C` in Wave 47.3's cooled standalone high-context sweep. Pre-cleanup Wave 47.4 on a cooler run measured `32K 70.8K / 64K 70.5K` Stock and `64K 79.2K / 512K 74.0K` OC.*
*(Logs: [prefill_600w_oc](logs/wave47.4/w47_4_dcp3_prefill_600w_oc.log), [prefill_600w_stock](logs/wave47.4/w47_4_dcp3_prefill_600w_stock.log).)*

---

## `nsys` SQLite Silicon Verification (Wave 47.4 vs Wave 47.3)

All 4 matched `nsys` SQLite traces (`8K`/`32K` prefill @ 600W OC, `32K C=1`/`C=16` decode @ 450W OC) confirm every Wave 47.4 kernel & host win directly on silicon:

### Prefill (`32K` 2-Chunk & `8K` 1-Chunk @ 600W OC)

| Metric (GPU 0; GPUs 1 & 2 within `<0.5%`) | Wave 47.3 (`32K`) | **Wave 47.4 (`32K`)** | Speedup (`32K`) | **Wave 47.4 (`8K`)** |
|---|---:|---:|---:|---:|
| **Total Prefill GPU Span** | `424.18 ms` | **`404.87 ms`** | **`-19.32 ms (-4.55%)`** | `130.79 ms` warm |
| **Total DCP KV Recon** (`Latent + Planar Index`) | `16.739 ms` (`60` DMA windows) | **`1.119 ms`** (`24×` CuTe P2P) | **`15.0×` faster (`-93.3%`)** | **`0.377 ms`** (`~22×` vs W47.3 `~8.35 ms`) |
| └─ Latent Recon | `13.191 ms` | **`0.736 ms`** | **`17.9×` faster** | `0.222 ms` |
| └─ Planar Index Recon (PR #1) | `3.548 ms` | **`0.383 ms`** | **`9.3×` faster** | `0.155 ms` |
| **DCP Recon % of Prefill** | `3.95%` | **`0.28%`** | **`-3.67 pp`** | **`0.29%`** |
| **Tiled `DCPKVGatherLaunch` (A2 Follower Reuse)** | `7.442 ms` (`40×`) | **`1.506 ms`** (`10×`) | **`4.94×` faster (`-79.8%`)** | `1.510 ms` (`10×`) |
| **Total Pure-DCP Prefill GPU Time** | `24.68 ms` (`5.82%`) | **`3.00 ms` (`0.74%`)** | **`8.2×` faster** | `2.28 ms` (`1.74%`) |

### Decode (`32K C=1 T=4` & `32K C=16 T=48` @ 450W OC, Warm Steady-State Steps)

| Metric (`µs / step`, GPU 0) | `C=1 T=4` W47.3 | **`C=1 T=4` W47.4** | Delta (`C=1`) | `C=16 T=48` W47.3 | **`C=16 T=48` W47.4** | Delta (`C=16`) |
|---|---:|---:|---:|---:|---:|---:|
| **Step GPU Span** | `6,370.1` | **`6,328.9`** | **`-41.2 (-0.65%)`** | `20,057.9` | **`19,215.8`** | **`-842.1 (-4.20%)`** |
| **Kernels / step** | `671` | **`564`** | **`-107`** | `732` | **`625`** | **`-107`** |
| `local_to_global` (`9×`) | `8.37` | **`0.00`** | **Eliminated** | `7.93` | **`0.00`** | **Eliminated** |
| `owner_topk` (`9×`) | `108.27` | **`77.25`** | **`-31.02 (-28.6%)`** | `106.51` | **`79.02`** | **`-27.49 (-25.8%)`** |
| Broadcast (`9×`, raw-int32 SM-P2P) | `47.03` | `50.28` | `+3.25` | `114.40` | **`63.45`** | **`-50.95 (-44.5%)`** |
| **TopK + Broadcast Wall (`9×`)** | `254.68` | **`205.76`** | **`-48.92 (-19.2%)`** | `337.31` | **`260.71`** | **`-76.60 (-22.7%)`** |
| `DCPKVGatherLaunch` (`8×`, packed) | `116.96` | **`110.48`** | **`-6.49 (-5.5%)`** | `1,123.01` | **`872.60`** | **`-250.42 (-22.3%)`** |
| **Total Pure DCP / Step** | `377.95` (`5.93%`) | **`322.61` (`5.10%`)** | **`-55.34 (-14.6%)`** | `1,466.89` (`7.31%`) | **`1,139.90` (`5.93%`)** | **`-326.99 (-22.3%)`** |

### Host Loop Forensics (`cuEventQuery` Mutex-Storm Elimination)

| Trace / Metric | Wave 47.3 | **Wave 47.4** | Improvement |
|---|---:|---:|---:|
| `prefill_32k` `cuEventQuery` calls (CPU time) | `243,504×` (`157.7 ms`) | **`2,142×` (`1.6 ms`)** | **`113.7×` fewer / `97.4×` less CPU** |
| `decode_32k_c1` `cuEventQuery` calls (CPU time) | `1,490,790×` (`1,052.8 ms`) | **`11,048×` (`10.3 ms`)** | **`134.9×` fewer / `101.9×` less CPU** |
| `decode_32k_c16` `cuEventQuery` calls (CPU time) | `8,354,183×` (`5,828.7 ms`) | **`105,757×` (`74.1 ms`)** | **`79.0×` fewer / `78.6×` less CPU** |
| `C=1` Steady-State Inter-Graph Host Gap | `21.5 µs` mean / `455.0 µs` max | **`11.9 µs` mean / `17.6 µs` max** | **`-44.7%` mean / `25.9×` lower max** |
| **`C=16` Steady-State Inter-Graph Host Gap** | `187.5 µs` mean / `1,337.5 µs` max | **`14.1 µs` mean / `19.9 µs` max** | **`13.3×` lower mean / `67.2×` lower max** |

---

## Remaining Pure-DCP Bottlenecks (Future Wave Targets)

At `32K` prefill, pure DCP overhead is now just **`0.74%` (`3.00 ms`)** — `DCPKVReconstructLaunch` (`1.12 ms`, `0.28%`) is effectively solved. In `C=16` decode (`5.93%`, `1,140 µs/step`), remaining pure-DCP time breaks down to:
1. **`DCPKVGatherLaunch` (`872.6 µs/step`, `76.5%` of remaining DCP)** — pipelining/overlapping with independent projection/norm work on a side stream is the #1 remaining lever.
2. **Fusing `TopKOwnerStage + owner_topk + SmP2PAllGather` (`260.7 µs/step`, `22.9%`)** — eliminating 2 kernel boundaries and 1 cross-rank barrier per call (`~60–90 µs/step`), plus widening `K=2048` `_fused_owner_topk_kernel` (`num_warps=8/16`, `~9–10 µs/step`).
