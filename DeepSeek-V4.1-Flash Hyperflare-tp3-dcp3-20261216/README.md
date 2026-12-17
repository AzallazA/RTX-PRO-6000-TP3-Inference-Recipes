# DeepSeek-V4.1-Flash-1214 (`DCP=3` + Non-DCP) on NVIDIA Hyperflare at TP=3 — 20261216 (Wave 47.4 / Wave 47.3)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`, `flare inspect`), and cache paths (`~/.cache/flare`) are still called `flare`.

---

## Wave 47.4 Update (2026-12-17) — Open-PR-Free + Planar Index Fix ([Full Report: WAVE_47_4.md](WAVE_47_4.md))

**Wave 47.4** upgrades this `TP=3 DCP=3` release directly on top of Wave 47.3 (`gb202-tp3-202612170945`, **`7.30M` default static KV**, Elastic VMM **default OFF**, `MTP=5`, **zero unmerged upstream PRs**) with four major improvements verified on silicon via `nsys`:

- **Planar SoA MXFP4 Index-Page Fix ([PR #1](https://github.com/AzallazA/hyperflare-recipes/pull/1) by Martin Vit):** Fixes planar SoA `[P*64 E2M1 data | P*4 UE8M0 scales]` reconstruction on `68 B/rec` MXFP4 index pages across both the Triton/CPU path and Wave 47.4's new CuTe DSL `PCIeDCPKVReconstruct` kernel (plus `already_mapped` guards in `fused_mxfp8_wo`). Also backported into `tp3-patches/hyperflare-recipes-wave47.3.patch` (`45f6f912`). Unlocks **`ESTONIA 60/60` (`0` decoys)**, **`512K` needle PASS**, and loop-free `128K`/`512K` decode.
- **Dynamic CuTe P2P Prefill Recon (`15×` faster at `32K`, `22×` faster at `8K`) + A2 Follower Reuse (`4.9×` faster):** Replaces 60 fixed DMA+Triton recon windows (`16.74 ms`) with 24 dynamic `(start_sp, end_sp)` CuTe P2P calls (`1.12 ms`, **`0.28%`** of prefill) and cuts tiled `DCPKVGather` from `40× → 10×` (`7.44 ms → 1.51 ms`), slashing total pure-DCP prefill GPU time **`8.2×` (`24.68 ms → 3.00 ms`, `0.74%` of prefill)**. **`8K` cold prefill jumps `+10.6%`** (`55.2K → 61.0K` OC, `51.8K → 57.0K` Stock); **`128K` OC reaches `77.9K` (`+3.6%`, beating W47.3 Non-DCP `77.5K`)** and `256K` OC reaches `76.5K` (`-0.3%` vs Non-DCP).
- **Fused Owner Top-K + Raw-`int32` SM-P2P Broadcast + Packed `DCPKVGather` (`-107` kernels/step, `-22.3%` pure DCP):** Cuts `C=16` step GPU span **`-4.20%` (`20.06 → 19.22 ms`)**, boosting **`32K C=16` to `52.6 v/s` (`+3.1%` vs W47.3, `+0.3%` vs Non-DCP)**, **`128K C=16` to `52.4 v/s` (`+4.3%`, cutting `-5.8%` gap to `-1.75%`)**, `256K C=8/C=16` `+3.6%/+2.2%`, `512K C=13` `1,557 tok/s` (`+2.9%`), and `1M C=1` `154.1 v/s` (`+3.2%`).
- **Host `cuEventQuery` Mutex-Storm Eliminated (`79×–135×` fewer calls):** Cache-line-isolated `cuStreamWriteValue64_v2` wake words in `ThreadedExecutor` + `AsyncTransfer` drop `C=16` steady-state inter-graph host dispatch gaps **`13.3×` (`187.5 µs → 14.1 µs` mean)** and eliminate `1.34 ms` spikes (**`67.2×` lower max: `19.9 µs`**).
- **Full Certification (`XID_DELTA = 0`, `0` server errors):** **`ESTONIA 60/60`**, **`HOTEL 60/60`**, **`LAVD 20/20`**, **`VISION 24/24`**, **`512K` & `1M` needles PASS**, **`Fixed-Draft d=5` `12/12`**, CPU `58.8°C`.
- **Full Details, Patches, Diffs & Logs:**
  - Full report & `nsys` tables: **[WAVE_47_4.md](WAVE_47_4.md)**
  - Full Wave 47.4 patches (`tp3-patches/`): [flare-core-wave47.4.patch](tp3-patches/flare-core-wave47.4.patch), [flashinfer-wave47.4.patch](tp3-patches/flashinfer-wave47.4.patch), [hyperflare-recipes-wave47.4.patch](tp3-patches/hyperflare-recipes-wave47.4.patch)
  - Incremental W47.3 → W47.4 diffs (`tp3-patches/diffs/`): [flare-core](tp3-patches/diffs/flare-core-w47.3-to-w47.4.patch), [flashinfer](tp3-patches/diffs/flashinfer-w47.3-to-w47.4.patch), [hyperflare-recipes](tp3-patches/diffs/hyperflare-recipes-w47.3-to-w47.4.patch)
  - Compact Wave 47.4 logs: [logs/wave47.4/](logs/wave47.4/) · Updated scripts & SHAs: [export.sh](export.sh), [serve.sh](serve.sh), [versions.txt](versions.txt)

![Wave 47.4 vs Wave 47.3 Benchmarks and nsys Forensics](wave47_4_dcp3_vs_w47_3_and_nsys.png)

---

## Original Wave 47.3 Release Notes (2026-12-16)

**Architecture B Decode Context Parallelism (`DCP=3`)** and a matched **Non-DCP control** for lossless **DeepSeek-V4.1-Flash-1214** (`MXFP4-CSF` W4A8 routed experts, full multimodal vision `--image-concurrency 4`, `1M`-token context) on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, ECC OFF).

This release supersedes [Hyperflare-tp3-20261214](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261214/README.md) (Wave 45.3), fixes both Wave 45.3 `device error 1` bugs (`_verify_metadata_pack_kernel`, `wait_pdl=False`), ports upstream `FI #540/#547/#548/#551/#560/#561`, `HR #462/#464/#465/#466` + `d68b1fbb`, and `FC #928/#1060/#1124/#1127`, and delivers **`3.64×` lossless KV capacity out of the box (default OFF elastic VMM)**:

- **`7.31M` Default Lossless KV (`3.64×` Upstream `v3` `2.01M`, `2.76×` same-binary W47.3 Non-DCP `2.65M`):** Architecture B `DCP=3` shards MLA KV pages across all 3 ranks in `384`-token (`GROUP_TOKENS=16`) interleaved superpages — unlocking **`256K × C=16` (`1,726.4 tok/s`, `+26%` vs. Non-DCP max `C=9`)**, **`512K × C=13` (`1,535.2 tok/s`, `+53%` vs. Non-DCP max `C=5`)**, **`768K × C=9` (`1,280.7 tok/s`, `+76%` vs. Non-DCP max `C=3`)**, and **`1M × C=7` (`7.17M` live KV, `1,144.7 tok/s`, `2.02×` Non-DCP max `C=2`)** with **zero VMM remapping required** (`--elastic-scratch-vmm` is **default OFF**; `5982e541` automatically reserves `297 MiB` for lazy DCP graphs so `-16M` never hits `cuGraphInstantiateWithFlags` OOM; opt-in experimental VMM reaches `~10.2M–10.7M` KV).
- **Near-Parity Cold Prefill (`229×` Gather Reduction):** 4-source Active-KV prefill reconstruction (`L2, L8, L14` `r=2`; `L20` `r=1`) restores untiled fused MXFP8 MLA (`mla_fuses_mxfp8_wo=True`), dropping `PCIeDCPKVGather` from `1,710.9 ms` (`1,594` calls) to `7.47 ms` (`48` calls, `1.72%`).
  - **600W Stock (`0/0`) Server Prefill (`32K / 64K / 128K / 256K`):** **`68.9K / 69.2K / 67.2K / 66.8K`** (`DCP=3`) vs **`71.6K / 71.2K / 68.8K / 68.0K`** (`W47.3 Non-DCP`) vs **`70.1K / 69.7K / 67.3K / 66.5K`** (Upstream `1214 v3`) — **`DCP=3` matches/beats non-DCP Upstream `v3` at `128K–256K` while holding `3.64×` the KV!**
  - **600W OC (`+900/+6000`) Server Prefill (`32K–1M`):** **`75.9K / 76.9K / 75.2K / 75.0K`** (`32K–256K`) and **`73.9K / 70.9K / 68.1K`** (`512K / 768K / 1M` — **`1,024,000` tokens in `15.08s`**; **`16.79s` @ `61.2K` 600W Stock**).
- **Low-Overhead Sustained Decode (`450W OC`):** 188-CTA Sender-Push `PCIeDCPKVGather` v2 (`14.7 µs` C=1 / `33.7 µs` C=16), 1-kernel Triton L20 ballot-compact (`6.3–6.5 µs`), and full `40 + 3`-layer `W4A8PersistentLayerMegakernel` (`canonical_presplit`) hold pure `DCP=3` step-rate overhead to **`0.0%` (`32K C=8`) – `-5.8%` (`128K C=16`)**, reaching **`1,746.0 tok/s` (`128K C=16`)** and **`1,726.4 tok/s` (`256K C=16`)** where Upstream `v3` hits KV cap.
- **Cool & Silent Host Loop:** AMD `MONITORX`/`MWAITX` + Intel `UMONITOR`/`UMWAIT` with `SeqCst`-ordered `wake_seq` drops sustained decode CPU package temperatures from **`78–85°C`** (Upstream `v3`) down to **`58–64°C`**.
- **Full Technical Paper & `nsys` Kernel Dissection:** See **[PAPER.md](PAPER.md)** for full architecture diagrams, `nsys` SQLite kernel attribution, live certification logs, and analytical `TP=4 / DCP=4` scaling (`~88.8M` static KV).

![DeepSeek-V4.1-Flash-1214 Wave 47.3 DCP=3 vs Non-DCP vs Upstream v3](wave47_3_dcp3_vs_nodcp_vs_upstream_v3.png)

![Wave 47.3 Arch B DCP=3 vs Same-Commit Non-DCP Control Overhead](wave47_3_dcp3_vs_nodcp_overhead.png)

![Wave 47.3 Arch B DCP=3 High-Context Scaling up to 1M Tokens](wave47_3_dcp3_high_context_512k_1m.png)

> **Comparison Note (Upstream `v3` vs. Wave 47.3):** Beyond `DCP=3`, our Wave 47.3 stack also differs slightly from Upstream `v3` in several non-DCP kernels and runtime patches (custom SM120 `mHC`/`RoPE`/`wo_projection`/`MoE` tunings, `MWAITX` idle spin, lazy graph slot sizing — see [UPSTREAM_DIFF.md](UPSTREAM_DIFF.md)). For a strict apples-to-apples measurement of pure DCP overhead, compare **Wave 47.3 `DCP=3`** against our same-commit **Wave 47.3 Non-DCP** control.

---

## How Architecture B `DCP` Works

Standard tensor-parallel MLA replicates the compressed KV latent cache (`512` BF16 + `64` RoPE + `128` MXFP4 indexer keys) identically on every GPU — wasting `66.7%` of scarce KV VRAM on `TP=3` (`75%` on `TP=4`). **Architecture B Decode Context Parallelism (`DCP`)** shards KV storage across ranks without splitting attention heads or requiring online softmax LSE merges:

| Stage | What Architecture B Does | Why It Stays Fast |
|---|---|---|
| **1. Interleaved KV Superpages** | Groups `D` ranks (`D=2/3/4`) into logical superpages of `128 × D` tokens (`384` on `DCP=3`, `256` on `DCP=2`, `512` on `DCP=4`) with `GROUP_TOKENS=16` round-robin rank ownership. | Every rank stores `1/D` of KV tokens (`128` local tokens/physical page) → **`2.76×` same-binary / `3.64×` Upstream `v3` default static KV** with zero VMM remapping. |
| **2. Prefill — 4-Source Active-KV Recon (`≤262K`) & Tiled Fallback (`>262K`)** | Exploits `DeepSeek-V4.1-Flash`'s 4 shared KV/indexer source streams (`L2, L8, L14` `r=2`; `L20` `r=1`) to reconstruct only active in-chunk KV once per source group, falling back automatically to tiled `DCP r=1` gather beyond `262K` up to `1M`. | Drops `PCIeDCPKVGather` **`229×`** (`1,710.9 ms → 7.47 ms` at `32K`), restores untiled fused MXFP8 MLA (`mla_fuses_mxfp8_wo=True`), and narrows prefill cost to **`-0.3%`..`-1.1%` at `512K–1M`**. |
| **3. Decode — Owner-Side Top-K + 188-CTA Sender-Push Gather** | Each rank indexes only its own `1/D` local KV blocks, exchanges compact Top-K candidates (`8–9 µs`), expands `L20` blocks in 1 fused Triton ballot kernel (`6.3–6.5 µs`), and pushes only the winning sparse KV rows over PCIe Gen5 P2P (`14.7 µs` C=1 / `33.7 µs` C=16). | `3×` smaller local indexer work partially offsets P2P transfer, holding pure `DCP=3` decode overhead to **`~0%–5.8%`** (`verif/s`) while unlocking **`2.6×–3.5×` higher concurrency** (`+26%` to **`+102%` peak tok/s** at `256K–1M`). |
| **4. Multi-TP Subgroup Support (`--dcp-degree`)** | Supports `DCP=2/3/4` dividing `world_size` — including mirrored `{0,1}` / `{2,3}` subgroups for `TP=4 DCP=2` (`PeerStorage.for_group`, zero cross-pair KV traffic) and full `TP=4 DCP=4` (`~88.8M` projected static KV). | Zero ABI break on `flare`; runtime handles arbitrary `page_tokens` natively. |

For full mermaid architecture diagrams, `nsys` SQLite per-kernel attribution, and live certification logs, see **[PAPER.md](PAPER.md)**.

---

## Reproducibility & Pinned Patches

Apply the three pinned patches in `tp3-patches/` and follow [EXPORT.md](EXPORT.md):

- [tp3-patches/flare-core-wave47.3.patch](tp3-patches/flare-core-wave47.3.patch) (over `NVIDIA/hyperflare-inference @ c9c0c364`)
- [tp3-patches/flashinfer-wave47.3.patch](tp3-patches/flashinfer-wave47.3.patch) (over `local-inference-lab/flashinfer @ 03328b4a`)
- [tp3-patches/hyperflare-recipes-wave47.3.patch](tp3-patches/hyperflare-recipes-wave47.3.patch) (over `local-inference-lab/hyperflare-recipes @ 58c86ad8`)
- Technical paper, upstream delta inventory, scripts & versions: [PAPER.md](PAPER.md), [UPSTREAM_DIFF.md](UPSTREAM_DIFF.md), [EXPORT.md](EXPORT.md), [EXPORT_TP4.md](EXPORT_TP4.md), [export.sh](export.sh), [export_tp4.sh](export_tp4.sh), [serve.sh](serve.sh), [serve_tp4.sh](serve_tp4.sh), [bench_workloads.py](bench_workloads.py), [versions.txt](versions.txt)

---

## Headline Benchmarks (`3 × RTX PRO 6000 Blackwell 96 GB`, SM120)

Measured on the exact same machine (`ECC OFF`, Driver `615.71.09`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `--mtp-draft-tokens 5 --mtp-adaptive-verification --mtp-max-verification-token-budget 64 --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced --memory-limit -16M --embedding-table-storage ram`, `llm-decode-bench v0.9.2`, **`XID_DELTA = 0`**).

### 1. Lossless KV Cache Capacity (`--elastic-scratch-vmm` Default OFF)

| Configuration | Default Base KV | Opt-In Exp. VMM* | Total Lossless KV | vs Upstream `v3` | vs W47.3 Non-DCP |
|---|---:|---:|---:|---:|---:|
| Upstream `1214 v3` (`flare 0.7.4`, default) | `2.01M` (`2,009,728`) | — | **`2.01M`** | `1.00×` | `0.74×` |
| **Wave 47.3 Non-DCP (default, elastic OFF)** | **`2.72M`** (`21,276` pg) | — | **`2.72M`** | `1.35×` | `1.00×` |
| **Wave 47.3 `DCP=3` (default, elastic OFF, `5982e541`)** | **`7.31M`** (`19,034` pg) | — | **`7.31M`** | **`3.64×`** | **`2.68×`** |
| *Wave 47.3 Non-DCP (`--elastic-scratch-vmm`, opt-in)* | `2.72M` | `+0.83M` | *`3.55M`* | *`1.77×`* | *`1.30×`* |
| *Wave 47.3 `DCP=3` (`--elastic-scratch-vmm`, opt-in)* | `7.31M` | `+2.89M–3.15M` | *`10.20M–10.46M`* | *`5.07×–5.20×`* | *`3.75×–3.84×`* |

*\*`--elastic-scratch-vmm` is **default OFF** (experimental opt-in). With `flare-core @ 5982e541` (`lazy_graphs.rs` 13/8 MiB/slot caps, `297 MiB` lazy reserve), `--memory-limit -16M` runs `hotel 60/60`, `lavd 20/20`, `vision 24/24`, `512K`, and all concurrent workloads with zero `cuGraphInstantiateWithFlags` OOM (`7,309,056` default KV).*

### 2. Cold Prefill Throughput (`8K–256K`, Client / Server GPU `tok/s`)

#### 600W Stock Clocks (`0/0` — Direct Upstream Comparison)

| Context | Upstream `1214 v3` | **W47.3 Non-DCP** | **W47.3 `DCP=3`** | Pure `DCP=3` Cost (Srv) | W47.3 `DCP=3` vs Upstream `v3` (Srv) |
|---|---:|---:|---:|---:|---:|
| `8K` | `55.3K / 57.8K` | **`56.9K / 58.2K`** | **`50.9K / 51.8K`** | `-11.0%` | `-10.4%` |
| `32K` | `68.8K / 70.1K` | **`70.9K / 71.6K`** | **`68.3K / 68.9K`** | `-3.8%` | `-1.8%` |
| `64K` | `68.8K / 69.7K` | **`70.7K / 71.2K`** | **`68.8K / 69.2K`** | `-2.8%` | `-0.8%` |
| `128K` | `66.7K / 67.3K` | **`68.5K / 68.8K`** | **`66.9K / 67.2K`** | `-2.4%` | `-0.2%` *(+0.3% cli)* |
| `256K` | `65.8K / 66.5K` | **`67.7K / 68.0K`** | **`66.5K / 66.8K`** | **`-1.7%`** | **`+0.4%` (+1.0% cli)** |
| `512K` (`524,287`) | — | **`67.3K / 67.5K`** (`7.80s`) | **`66.7K / 67.0K`** (`7.86s`) | **`-0.7%`** | *`>262K` tiled `DCP r=1`* |
| `768K` (`786,435`) | — | **`64.3K / 64.5K`** (`12.24s`) | **`63.8K / 64.1K`** (`12.32s`) | **`-0.6%`** | *`>262K` tiled `DCP r=1`* |
| **`1M`** (`1,023,997`) | — | **`61.4K / 61.6K`** (`16.68s`) | **`61.0K / 61.2K`** (`16.79s`) | **`-0.7%`** | *Full `1M` cold prefill* |

#### 600W OC (`+900/+6000`) & 450W OC

| Power / Clock | Context | Upstream `1214 v3` | **W47.3 Non-DCP** | **W47.3 `DCP=3`** | Pure `DCP=3` Cost (Srv) |
|---|---|---:|---:|---:|---:|
| **600W OC** | `8K` | `59.5K / 62.3K` | **`61.1K / 62.6K`** | **`54.1K / 55.2K`** | `-11.8%` |
| **600W OC** | `32K` | `76.1K / 77.8K` | **`78.7K / 79.5K`** | **`75.2K / 75.9K`** | `-4.6%` |
| **600W OC** | `64K` | `77.0K / 78.1K` | **`79.2K / 79.8K`** | **`76.4K / 76.9K`** | `-3.6%` |
| **600W OC** | `128K` | `75.0K / 75.8K` | **`77.1K / 77.5K`** | **`74.8K / 75.2K`** | `-3.0%` |
| **600W OC** | `256K` | `74.3K / 75.1K` | **`76.4K / 76.7K`** | **`74.7K / 75.0K`** | **`-2.2%`** |
| **600W OC** | `512K` | — | **`74.4K / 74.7K`** (`7.04s`) | **`73.6K / 73.9K`** (`7.12s`) | **`-1.1%`** |
| **600W OC** | `768K` | — | **`70.9K / 71.1K`** (`11.10s`) | **`70.6K / 70.9K`** (`11.14s`) | **`-0.3%`** |
| **600W OC** | **`1M`** (`1,024K`) | — | **`68.5K / 68.7K`** (`14.95s`) | **`67.9K / 68.1K`** (`15.08s`) | **`-0.8%`** |
| **450W OC** | `8K` | `58.4K / 61.1K` | **`60.0K / 61.5K`** | **`53.6K / 54.6K`** | `-11.2%` |
| **450W OC** | `32K / 64K / 128K` | — | **`67.6K / 65.8K / 63.4K`** | **`65.8K / 64.8K / 62.5K`** | `-1.5% .. -2.7%` |
| **450W OC** | `512K / 768K / 1M` | — | **`60.2K / 57.6K / 55.5K`** | **`58.5K / 56.2K / 54.0K`** (`8.99 / 14.03 / 19.01s`) | `-2.4% .. -2.8%` |

### 3. Sustained Decode Throughput (`450W OC`, `30s/cell`, Aggregate `tok/s` · `verif/s`)

| Context × Conc | Upstream `1214 v3` | **W47.3 Non-DCP** | **W47.3 `DCP=3`** | Pure `DCP=3` `verif/s` Delta |
|---|---:|---:|---:|---:|
| **`32K × C=1`** | `390.6` (`162.2`) | **`410.0` (`165.1`)** | **`382.6` (`156.9`)** | `-5.0%` |
| **`32K × C=4`** | `946.2` (`101.3`) | **`931.5` (`103.1`)** | **`883.8` (`97.7`)** | `-5.2%` |
| **`32K × C=8`** | `1,318.4` (`72.5`) | **`1,297.7` (`72.5`)** | **`1,227.1` (`72.5`)** | **`0.0%`** |
| **`32K × C=16`** | `1,883.8` (`52.3`) | **`1,829.0` (`52.4`)** | **`1,737.1` (`51.0`)** | `-2.7%` |
| **`128K × C=1`** | `388.1` (`163.4`) | **`404.8` (`162.5`)** | **`369.4` (`157.6`)** | `-3.0%` |
| **`128K × C=4`** | `921.3` (`101.8`) | **`931.0` (`101.0`)** | **`899.0` (`96.7`)** | **`-4.3%`** *(`-3.4%` tok/s)* |
| **`128K × C=8`** | `1,304.4` (`73.8`) | **`1,271.7` (`72.9`)** | **`1,214.6` (`70.0`)** | `-4.0%` |
| **`128K × C=16`** | *(KV cap)* | **`1,840.3` (`53.3`)** | **`1,746.0` (`50.2`)** | `-5.8%` |
| **`256K × C=1`** | — | — | **`390.1` (`156.0`)** | — |
| **`256K × C=4`** | — | — | **`861.5` (`98.4`)** | — |
| **`256K × C=8`** | — | — | **`1,222.8` (`69.1`)** | — |
| **`256K × C=16`** | *(KV cap)* | *(KV cap)* | **`1,726.4` (`49.9`)** | — |
| **`512K × C=1`** | — | **`388.0` (`161.8`)** | **`378.1` (`154.5`)** | `-4.5%` *(`-2.6%` tok/s)* |
| **`512K × C=4`** (`2.10M` KV) | *(KV cap)* | **`894.7` (`99.8`)** | **`850.8` (`97.0`)** | **`-2.8%`** |
| **`512K × C=8`** (`4.19M` KV) | *(KV cap)* | *(KV cap)* | **`1,202.4` (`72.6`)** | — |
| **`512K × C=12`** (`6.29M` KV) | *(KV cap)* | *(KV cap)* | **`1,480.3` (`57.8`)** | — |
| **`1M × C=1`** (`1,024K`) | — | **`382.0` (`158.5`)** | **`374.0` (`149.3`)** | `-5.8%` *(`-2.1%` tok/s)* |
| **`1M × C=4`** (`4.10M` KV) | *(KV cap)* | *(KV cap)* | **`846.3` (`93.9`)** | — |
| **`1M × C=6`** (`6.14M` KV) | *(KV cap)* | *(KV cap)* | **`1,053.5` (`80.7`)** | — |

#### High-Context Max-Concurrency Envelope (`450W OC`, 30s/cell, `--max-tokens 2048`, Same Binary `5982e541`, Elastic OFF)

*Comparing the absolute maximum concurrency fitting Non-DCP (`2.65M` KV @ `5982e541`) against `DCP=3` at the exact same concurrency and at `DCP=3`'s maximum (`7.31M` KV):*

| Context | Non-DCP Max (`2.65M` KV) | `DCP=3` @ Same `C` | Pure `DCP=3` Delta | **`DCP=3` Max (`7.31M` KV)** | Peak Throughput Gain | Max Concurrency Gain |
|---|---:|---:|---:|---:|---:|---:|
| **`256K`** | `C=9`: **`1,366.6`** (`68.6 v/s`) | `C=9`: **`1,319.5`** (`66.8 v/s`) | `-3.4%` tok/s · **`-2.6%` v/s** | **`C=16`**: **`1,726.4`** (`49.9 v/s`, `4.19M` KV) | **`+26.3%`** (`1.26×`) | **`1.78×`** *(export cap)* |
| **`512K`** | `C=5`: **`1,002.6`** (`90.3 v/s`) | `C=5`: **`987.8`** (`85.9 v/s`) | **`-1.5%` tok/s** · `-4.9%` v/s | **`C=13`**: **`1,535.2`** (`54.8 v/s`, `6.82M` KV) | **`+53.1%`** (`1.53×`) | **`2.60×`** |
| **`768K`** | `C=3`: **`726.6`** (`109.1 v/s`) | `C=3`: **`736.0`** (`107.9 v/s`) | **`+1.3%` tok/s · `-1.1%` v/s** | **`C=9`**: **`1,280.7`** (`65.5 v/s`, `7.08M` KV) | **`+76.3%`** (`1.76×`) | **`3.00×`** |
| **`1M`** (`1,024K`) | `C=2`: **`566.9`** (`127.5 v/s`) | `C=2`: **`546.7`** (`123.3 v/s`) | `-3.6%` tok/s · **`-3.3%` v/s** | **`C=7`**: **`1,144.7`** (`77.1 v/s`, `7.17M` KV) | **`+101.9%`** (**`2.02×`!**) | **`3.50×`** |

### 4. Pure `DCP=3` vs. Same-Commit Wave 47.3 Non-DCP Slowdown Summary

*Strict apples-to-apples comparison isolating pure `DCP=3` overhead on the exact same Wave 47.3 commits (`flashinfer @ 3b8a9bdb6`, `hyperflare-recipes @ ef156d42`, `flare-core @ 5982e541`) — zero Upstream `v3` kernel differences mixed in:*

#### Prefill Slowdown (`DCP=3` vs. W47.3 Non-DCP, Server GPU `tok/s`)

| Context | 600W Stock (`0/0`) | 600W OC (`+900/+6000`) | 450W OC | Notes |
|---|---:|---:|---:|---|
| `8K` | `-11.0%` (`51.8K vs 58.2K`) | `-11.8%` (`55.2K vs 62.6K`) | `-11.2%` (`54.6K vs 61.5K`) | Fixed recon setup tax |
| `32K` | **`-3.8%`** (`68.9K vs 71.6K`) | **`-4.6%`** (`75.9K vs 79.5K`) | **`-2.7%`** (`65.8K vs 67.6K`) | Active-KV recon |
| `64K` | **`-2.8%`** (`69.2K vs 71.2K`) | **`-3.6%`** (`76.9K vs 79.8K`) | **`-1.5%`** (`64.8K vs 65.8K`) | Active-KV recon |
| `128K` | **`-2.4%`** (`67.2K vs 68.8K`) | **`-3.0%`** (`75.2K vs 77.5K`) | **`-1.4%`** (`62.5K vs 63.4K`) | Active-KV recon |
| `256K` | **`-1.7%`** (`66.8K vs 68.0K`) | **`-2.2%`** (`75.0K vs 76.7K`) | — | Active-KV recon |
| `512K` | **`-0.7%`** (`67.0K vs 67.5K`) | **`-1.1%`** (`73.9K vs 74.7K`) | `-2.8%` (`58.5K vs 60.2K`) | `>262K` tiled `DCP r=1` |
| `768K` | **`-0.6%`** (`64.1K vs 64.5K`) | **`-0.3%`** (`70.9K vs 71.1K`) | `-2.4%` (`56.2K vs 57.6K`) | `>262K` tiled `DCP r=1` |
| **`1M`** (`1,024K`) | **`-0.7%`** (`61.2K vs 61.6K`) | **`-0.8%`** (`68.1K vs 68.7K`) | `-2.7%` (`54.0K vs 55.5K`) | `0.11–0.13s` diff over `1M` tok |

#### Matched-Concurrency Decode Slowdown (`DCP=3` vs. W47.3 Non-DCP, `450W OC`, 30s/cell)

| Context | Concurrency | W47.3 Non-DCP (`tok/s` · `v/s`) | W47.3 `DCP=3` (`tok/s` · `v/s`) | `tok/s` Delta | Hardware `verif/s` Delta |
|---|---:|---:|---:|---:|---:|
| `32K` | `C=1` | `410.0` (`165.1`) | `382.6` (`156.9`) | `-6.7%` | **`-5.0%`** |
| `32K` | `C=4` | `931.5` (`103.1`) | `883.8` (`97.7`) | `-5.1%` | **`-5.2%`** |
| `32K` | `C=8` | `1,297.7` (`72.5`) | `1,227.1` (`72.5`) | `-5.4%` | **`0.0%`** |
| `32K` | `C=16` | `1,829.0` (`52.4`) | `1,737.1` (`51.0`) | `-5.0%` | **`-2.7%`** |
| `128K` | `C=1` | `404.8` (`162.5`) | `369.4` (`157.6`) | `-8.7%` | **`-3.0%`** |
| `128K` | `C=4` | `931.0` (`101.0`) | `899.0` (`96.7`) | **`-3.4%`** | **`-4.3%`** |
| `128K` | `C=8` | `1,271.7` (`72.9`) | `1,214.6` (`70.0`) | `-4.5%` | **`-4.0%`** |
| `128K` | `C=16` | `1,840.3` (`53.3`) | `1,746.0` (`50.2`) | `-5.1%` | **`-5.8%`** |
| `256K` | `C=9` *(Non-DCP max)* | `1,366.6` (`68.6`) | `1,319.5` (`66.8`) | **`-3.4%`** | **`-2.6%`** |
| `512K` | `C=1` | `388.0` (`161.8`) | `378.1` (`154.5`) | **`-2.6%`** | **`-4.5%`** |
| `512K` | `C=4` | `894.7` (`99.8`) | `850.8` (`97.0`) | `-4.9%` | **`-2.8%`** |
| `512K` | `C=5` *(Non-DCP max)* | `1,002.6` (`90.3`) | `987.8` (`85.9`) | **`-1.5%`** | **`-4.9%`** |
| `768K` | `C=3` *(Non-DCP max)* | `726.6` (`109.1`) | `736.0` (`107.9`) | **`+1.3%`** | **`-1.1%`** |
| **`1M`** | `C=1` | `382.0` (`158.5`) | `374.0` (`149.3`) | **`-2.1%`** | **`-5.8%`** |
| **`1M`** | `C=2` *(Non-DCP max)* | `566.9` (`127.5`) | `546.7` (`123.3`) | **`-3.6%`** | **`-3.3%`** |

- **Bottom Line:** For **`2.76×`** more default static KV (`2.65M → 7.31M` on the same binary, Elastic OFF), pure `DCP=3` overhead is **`-0.3%` to `-4.6%`** on prefill (`≥32K`, dropping below `1%` at `512K–1M`) and **`0.0%` to `-5.8%`** on decode step rate (`verif/s`) at matched concurrency — while unlocking **`+26%` to `+102%` (`2.02×`)** higher peak throughput at `256K–1M` once Non-DCP hits its KV wall.

---

## Quality, Parity, Multi-Workload & Stability Certification

All checks below ran with **`--elastic-scratch-vmm` OFF (default)** at `--memory-limit -16M` (`450W OC`, `flare-core @ 5982e541`):

- **Quality Consistency Soaks (`hotel 60` + `lavd 20`, `C=8`, `T=1.0`, `top_p=1.0`, `seed=103`):**
  - **Wave 47.3 `DCP=3`:** **`HOTEL 60/60`** · **`LAVD 20/20`** (`0` wrong, `0` truncated, `0` server errors).
  - **Wave 47.3 Non-DCP:** **`HOTEL 60/60`** · **`LAVD 20/20`** (`0` wrong, `0` truncated, `0` server errors).
- **Multimodal Vision (`--image-concurrency 4`, `24` requests @ `C=4`):** **`24/24 PASS`** in `1.41s` (`0` errors).
- **Fixed-Draft `d=5` Concurrency Transitions (no adaptive verification, `C=1 → C=2 → C=1`):** **`12/12 PASS`** (`c1_before 3/3`, `c2_pair 6/6`, `c1_after 3/3`), **`0` device errors / `0` `INVALID_DISTRIBUTION`**.
- **Long-Context Needle & Prefix-Cache Resume (`4K–1M`, Elastic Default OFF):**
  - `4K–264K` (`verify_dcp3_parity.py`): **`7/7 + 132K resume = PASS`** (exact needles + top-0 token matches non-DCP reference).
  - **`512K` Cold Prefill + Needle (`>262K` `DCP r=1` Tiled Fallback):** **`PASS`** — `510,074` tokens in **`8.75s` (`58.3K` client tok/s @ 450W OC)**, exact needle `'SAPPHIRE-51209'`.
  - **`1M` Cold Prefill + Warm Resume Exact Needles (`50%` depth):**
    - Cold (`0%` cache): **`PASS`** — `968,583` tokens in **`17.21s` (`56.3K` client tok/s @ 450W OC)**, exact needle `'EMERALD-1024K-88412'`.
    - Warm prefix-cache resume: **`PASS`** — `988,795` tokens resumed in **`0.26s`**, exact needle `'OBSIDIAN-1000K-74921'`.
- **High-Occupancy Base Stress (`96%` base KV, Elastic OFF):** `15` concurrent distinct-prefix `~484K`-token requests (`~7.26M` live KV) → **`15/15` exact needles**, followed by cold `70.1K`-token needle prefill (`55.1K` tok/s, exact match, `0` errors).
- **Custom Multi-Workload Suite ([bench_workloads.py](bench_workloads.py), `DCP=3` @ 450W OC):**
  - **Batched Cold Prefill (end-to-end incl. 16-tok reply):** `8K` `C=1/4/8`: `42.3K / 45.5K / 46.8K` agg tok/s · `32K` `C=1/4`: `52.2K / 53.1K` agg tok/s (`153K` tok in `2.89s`).
  - **Mixed Prefill + Decode (`C=4` decode + 3× `38K` cold prefill arrivals):** **`675.8` agg decode tok/s** (`33` completions, `8,448` tok, `0` errors) concurrently while serving 3 cold `38K` prefills (`16.3K–18.4K` tok/s each).
  - **Multi-Turn Agentic Coding (`8` agents × `3` turns on shared `19.2K` system prefix):** `24` turns in `5.86s`, **`66.57%` prefix-cache hit** across `384`-token superpages (`307K / 462K` cached), **`345.4` agg gen tok/s**.
- **Zero Device Errors / Zero Xids:** `0` `device error 1` / `INVALID_DISTRIBUTION` events and **`XID_DELTA = 0`** across all exports, benchmarks, soaks, and `nsys` captures.
- **Pre-Push Adversarial Audits:** All 3 repositories passed dedicated adversarial reviews covering PDL/`ScratchPool` WAR safety (`0` `wait_pdl=False` callers, `FI #548` last-CTA PDL guards on `ReadOnlyFnFusedM18`, `GroupedWoaTCGemvKernel`, and `FusedTensorCoreSigmoidRouterKernel`), Triton/CUDA cross-lane visibility, and multi-GPU `DCP=2/3/4` / Elastic VMM invariants.

---

## Next Plans

1. **Closing the Remaining `DCP` Speed Gap (`nsys`-Targeted):**
   - **Decode (`~3–5% → ~1.5–2.5%`):** Overlap `TopKOwnerStage` (`8–9 µs`) + `DCPKVGather` (`14.7–33.7 µs`) asynchronously behind `q_b`/`mHC` using physically disjoint buffers (never `wait_pdl=False`), and fuse the `PreparedOwnerTopK` micro-kernels (`_owner_candidates` + `_count`/`_unpack` + `_radix_cutoff_counts`/`_emit`, `1.20%` C=1 span) into 1–2 kernels.
   - **Prefill (`~1.8–3.8% → ~0.5–1.5%` at `≥32K`, faster `8K`):** Short-circuit the remaining `48` non-recon `DCPKVGather` calls (`7.47 ms` / `1.72%` at `32K`) on cold chunks with zero prior prefix, and overlap 4-source `dcp_recon` all-gather with adjacent FFN/MoE compute.
2. **Additional Default Static KV (`Wave 47.4`):** Integrate upstream `HR #475` / `#476` once merged (`~+400K–500K` more base static `DCP=3` KV, pushing default Elastic-OFF capacity toward `~7.7M–7.8M`).
3. **`TP=4` Physical 4-GPU Validation:** Benchmark [EXPORT_TP4.md](EXPORT_TP4.md) (`DCP=1` control, `DCP=2` paired `{0,1}/{2,3}` subgroups `~44.7M` KV, and `DCP=4` `~88.8M` KV at upstream `MTP=7` / `C=64` / `16,384` chunk) on 4× RTX PRO 6000 hardware.
4. **`TP=2` Adaptive Expert Residency + `DCP=2`:** Pair Gleb Kurchanov's (`@Nepherpitou`) Adaptive Expert Residency (`tiered_moe` + `--pool-vram`) with `DCP=2` (`page_tokens=256`, `2×` KV) for `2 × 96 GB` lossless `MXFP4` and `3-bit` serving.

---

## Acknowledgments

- **NVIDIA HyperFlare / FlashInfer (`b12x`) Team** for upstream `DeepSeek-V4.1-Flash` SM120 kernels, `FI #484/#540/#547/#548/#551/#560/#561`, `HR #451/#462/#464/#465/#466`, and `FC #928/#1060/#1124/#1127`.
- **Gleb Kurchanov (`@Nepherpitou`)** for Adaptive Expert Residency (`tiered_moe`), and **Local Inference Lab (`@voipmonitor`)** for isolating the two Wave 45.3 `device error 1` bugs (`_verify_metadata_pack_kernel`, `wait_pdl=False`) and exploring Elastic Scratch VMM (`#1153`).
