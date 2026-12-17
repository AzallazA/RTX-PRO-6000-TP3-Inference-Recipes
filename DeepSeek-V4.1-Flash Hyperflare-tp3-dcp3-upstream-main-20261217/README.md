# DeepSeek-V4.1-Flash-1214 on Pure Upstream `origin/main` — Architecture B `DCP=3` vs. Non-DCP A/B Proof (2026-12-17)

> **Zero Serving-Runtime Changes:** Both cores (`DCP=3` and Non-DCP control) run on the **100% unmodified `NVIDIA/hyperflare-inference @ a0df39ba` `flare` serving binary** (**`0` lines diff** in `helios`, `selene`, and `flare-cli`).
> Only a single exporter-only `heliopause/src/export/capture.rs` boundary-split fix (`a4db21bd`, open upstream as `NVIDIA/hyperflare-inference#1058`) plus pure Architecture B DCP patches over `local-inference-lab/flashinfer @ 2a609f33d` (`0` non-DCP kernel changes, `0` `wait_pdl=False`) and `local-inference-lab/hyperflare-recipes @ ba577682` are applied.
>
> Looking for our full tuned stack with `7.30M` default static KV, `MWAITX` cool host loop (`58.8°C`), `+11–13%` prefill, and `+5.0–7.6%` `C=16` decode? See **[Wave 47.4 (`DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-20261216`)](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md)**.

This standalone release isolates the **pure Architecture B Decode Context Parallelism (`DCP=3`)** patch set directly on top of today's upstream `origin/main` commits (`2026-12-17`) as a clean, same-commit, same-binary **1:1 upstream PR proof**:

- **Same unmodified `flare` binary (`NVIDIA/hyperflare-inference @ a0df39ba`)** serving both `origin/main` Non-DCP (`gb202-tp3-202612171422`) and `origin/main` `DCP=3`-Only (`gb202-tp3-202612171235`) with default `64 MiB` headroom and eager `270`-graph upload (zero `FLARE_*` env hacks, Elastic Scratch VMM absent).
- **`2.63×` Default Static KV Capacity (`1.88M → 4.94M` tokens):** `DCP=3` shards MLA KV pages into `384`-token (`GROUP_TOKENS=16`) superpages across all 3 ranks, jumping from `1,878,656` KV tokens (`14,677` pages) to **`4,936,704` KV tokens** (`12,856` pages) on stock `flare` — unlocking **`128K C=16` (`1,714 tok/s`)**, **`256K C=16` (`1,709 tok/s`, `+84%` vs Non-DCP `C=4`)**, **`512K C=9` (`1,273 tok/s`, `3.0×` concurrency, `+72%` peak tok/s)**, and **`1M C=4` (`846 tok/s`, `4.0×` concurrency, `2.29×` peak tok/s)** where `origin/main` Non-DCP hits its `1.88M` KV cap.
- **Minimal Matched-Concurrency Decode Overhead (`-0.6%` to `-4.1%` `verif/s` on high-context/high-C):** As context scales from `32K` to `1M` at `C=1`, `3×` smaller local indexer work offsets the SM-P2P gather/broadcast until **`1M C=1` is within `-0.6%`** (`152.1` vs `153.1 verif/s`). At `128K C=4/C=8` and `32K C=16`, step-rate delta is `+0.1%`, `-3.6%`, and `-4.1%`.
- **Sub-1% Matched-Chunk Prefill Overhead (`-0.9%` at `32K` 600W OC):** With matched `3`-chunk execution at `32K` (600W OC), `DCP=3` achieves **`70,411` vs `71,053` Server GPU `tok/s` (`-0.9%`, TTFT `0.475s` vs `0.472s`)** using dynamic CuTe DSL `PCIeDCPKVReconstruct` (with compile-time `planar_index=True` SoA MXFP4 index layout) and A2 follower `scratch_indices` reuse.
- **100% Quality & Stability Certification (`XID_DELTA = 0`, `0` server errors):** `DCP=3` passes `COHERENCE`, `32K` cold/resume needles, **`ESTONIA 60/60` (`0` decoys)**, **`HOTEL 60/60`**, **`LAVD 20/20`**, **`VISION 24/24`**, **`512K` & `1M` exact needles**, multi-turn agentic (`99.78%` cache hit), and **`Fixed-Draft d=5 12/12`**.

![DeepSeek-V4.1-Flash-1214 Pure Upstream origin/main DCP=3 vs Non-DCP A/B Benchmark](upstream_main_dcp3_vs_nodcp_ab.png)

---

## Pure-Upstream Patch Stack & Exact Provenance

Every repository starts from `2026-12-17` `origin/main` with **zero non-DCP runtime or kernel optimizations mixed in** (see [versions.txt](versions.txt) for full SHAs, toolchain versions, and SHA256 patch digests):

| Repository | Upstream `origin/main` Base | Pure-DCP HEAD | Diff Scope | Pinned Patch |
|---|---|---|---|---|
| **`NVIDIA/hyperflare-inference`** (`flare-core`) | `a0df39ba` | `a4db21bd` *(exporter only)* | **`0` lines diff in `bin/flare` (`helios`/`selene`/`flare-cli`)**; `1` file (`heliopause/src/export/capture.rs`, `+43` LOC impl / `+66` LOC tests) splitting disposable `cuMemsetD8_v2` ranges at allocation boundaries (open upstream as `NVIDIA/hyperflare-inference#1058`) | [flare-core-a0df39ba-heliopause-memset-boundary-only.patch](patches/flare-core-a0df39ba-heliopause-memset-boundary-only.patch) |
| **`local-inference-lab/flashinfer`** (`b12x`) | `2a609f33d` | `fac3a6b2d` (`2` commits) | `21` files (`+7,798 / -104`), **`0` non-DCP changes**, **`0` `wait_pdl=False`**: SM-P2P packed `PCIeDCPKVGather`, dynamic `(start_sp, end_sp)` CuTe DSL `PCIeDCPKVReconstruct` with `planar_index=True` SoA MXFP4 index layout, zero-DMA raw-`int32` `PCIeSmP2PAllGather`, DCP hierarchical block export & `force_newest_rows` owner gate + full unit tests | [flashinfer-2a609f33d-to-dcp-only.patch](patches/flashinfer-2a609f33d-to-dcp-only.patch) |
| **`local-inference-lab/hyperflare-recipes`** | `ba577682` | `bc44cec1` (`4` commits) | `19` files (`+9,205 / -395`): Architecture B `DCP=2/3/4` wiring (`e3740cc3`, incl. Martin Vit's [PR #1](https://github.com/AzallazA/hyperflare-recipes/pull/1) planar SoA MXFP4 index-page layout & `already_mapped` guards, fused 1-op `_fused_owner_topk_kernel`, A2 follower reuse), `_CompositeCaptureCollective` stock `flare-core` compatibility (`4ddc1ac6`), unbacked-span tuning-borrow guard (`7c4d3f92`), and `staged.py` `packed_speculation` 6-arg offset fix (`bc44cec1`, PR #451 follow-up) | [hyperflare-recipes-ba577682-to-dcp-only.patch](patches/hyperflare-recipes-ba577682-to-dcp-only.patch) |

---

## 1:1 Same-Commit A/B Benchmarks (`origin/main` Non-DCP vs. `origin/main` `DCP=3`-Only)

Measured back-to-back on the exact same machine (`3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB`, SM120, PCIe Gen5 x16, `ECC OFF`, Driver `615.71.09`, CUDA `13.3`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `--mtp-draft-tokens 5 --mtp-adaptive-verification --mtp-max-verification-token-budget 64 --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced --prefix-cache-memory 12G --embedding-table-storage ram`, `llm-decode-bench v0.9.2`, **`XID_DELTA = 0`**).

### 1. Default Static KV Capacity & Runtime Footprint (Unmodified `flare @ a0df39ba`)

| Metric | `origin/main` Non-DCP (`gb202-tp3-202612171422`) | **`origin/main` `DCP=3`-Only (`gb202-tp3-202612171235`)** | Delta |
|---|---:|---:|---:|
| **Default Static KV Capacity** | `1,878,656` tokens (`1.88M`) | **`4,936,704` tokens (`4.94M`)** | **`2.63×` (`+3,058,048` tok)** |
| **KV Pages × Tokens / Page** | `14,677` × `128` tok/page | **`12,856` × `384` tok/superpage** | `3×` tokens/page |
| **Shared Snapshot Slots** | `444` | `389` | `-55` (`-12.4%`) |
| **Loaded Model + Eager Graphs / GPU** | `92.77 GiB` (`270` graphs, `14,650` kernels) | `92.96 GiB` (`270` graphs, `18,046` kernels) | `+0.19 GiB/GPU` |
| **Per-GPU KV Cache Budget (Total KV)** | `1.61–1.64 GiB/GPU` (`4.8 GiB` total) | `1.42–1.45 GiB/GPU` (`4.2 GiB` total) | `-0.19 GiB/GPU` |
| **Cold Startup Time (`ram` Engram)** | `83.8s` | **`81.6s`** | `-2.2s` |
| **Max Fitting Concurrency (`128K / 256K / 512K / 1M`)** | `13 / 6 / 3 / 1` | **`16* / 16* / 9 / 4`** | **`1.2× / 2.7× / 3.0× / 4.0×`** |
| **Post-Decode Host CPU Temp (`Tctl`)** | `73.9°C` *(peak `81–93°C`)* | `75.9°C` *(peak `81–89°C`)* | `+2.0°C` *(stock spin loop)* |

*\*`128K` and `256K` concurrency on `DCP=3` reaches the export cap (`--max-concurrency 16`).*

### 2. Cold Prefill Throughput (`8K` to `1M`, `C=1` Standalone, Server GPU `tok/s` & TTFT)

#### 600W Stock Clocks (`0 / 0 MHz`)

| Context | `origin/main` Non-DCP Server `tok/s` (Client · TTFT · Chunks) | **`origin/main` `DCP=3`-Only Server `tok/s` (Client · TTFT · Chunks)** | Server `tok/s` Delta |
|---|---:|---:|---:|
| `8K`* | `35,773` (`34,753` · `0.24s` · `3 ch`) | **`52,436`** (`50,265` · `0.16s` · `2 ch`) | `+46.6%`* |
| `32K` | `61,625` (`60,293` · `0.54s` · `3 ch`) | **`58,904`** (`57,942` · `0.57s` · `4 ch`) | `-4.4%` |
| `64K` | `62,520` (`61,574` · `1.06s` · `5 ch`) | **`60,213`** (`59,509` · `1.10s` · `6 ch`) | `-3.7%` |
| `128K` | `64,863` (`64,240` · `2.04s` · `9 ch`) | **`61,602`** (`61,056` · `2.15s` · `10 ch`) | `-5.0%` |
| `256K` | `64,293` (`63,494` · `4.13s` · `16 ch`) | **`59,576`** (`59,146` · `4.43s` · `19 ch`) | `-7.3%` |
| `512K` | `62,688` (`62,041` · `8.45s` · `31 ch`) | **`58,447`** (`58,032` · `9.03s` · `35 ch`) | `-6.8%` |
| `768K` | `60,351` (`59,888` · `13.13s` · `44 ch`) | **`55,420`** (`55,014` · `14.30s` · `53 ch`) | `-8.2%` |
| **`1M`** (`1,024K`) | `57,694` (`57,271` · `17.88s` · `57 ch`) | **`52,657`** (`52,314` · `19.57s` · `69 ch`) | `-8.7%` |

#### 600W OC (`+900 / +6000 MHz`)

| Context | `origin/main` Non-DCP Server `tok/s` (Client · TTFT · Chunks) | **`origin/main` `DCP=3`-Only Server `tok/s` (Client · TTFT · Chunks)** | Server `tok/s` Delta |
|---|---:|---:|---:|
| `8K`* | `38,125` (`36,641` · `0.22s` · `3 ch`) | **`56,176`** (`53,691` · `0.15s` · `2 ch`) | `+47.3%`* |
| **`32K`** *(matched `3 ch`)* | `71,053` (`69,478` · `0.472s` · `3 ch`) | **`70,411`** (`68,979` · `0.475s` · `3 ch`) | **`-0.9%`** |
| `64K` | `72,754` (`71,461` · `0.92s` · `5 ch`) | **`66,737`** (`65,834` · `1.00s` · `6 ch`) | `-8.3%` |
| `128K` | `73,187` (`72,270` · `1.81s` · `9 ch`) | **`68,668`** (`67,909` · `1.93s` · `10 ch`) | `-6.2%` |
| `256K` | `72,994` (`72,304` · `3.63s` · `16 ch`) | **`67,598`** (`67,055` · `3.91s` · `18 ch`) | `-7.4%` |
| `512K` | `70,975` (`70,324` · `7.46s` · `31 ch`) | **`65,290`** (`64,755` · `8.10s` · `35 ch`) | `-8.0%` |
| `768K` | `68,575` (`68,001` · `11.56s` · `44 ch`) | **`62,397`** (`61,924` · `12.70s` · `52 ch`) | `-9.0%` |
| **`1M`** (`1,024K`) | `65,639` (`65,115` · `15.73s` · `57 ch`) | **`59,886`** (`59,461` · `17.22s` · `68 ch`) | `-8.8%` |

*\*Stock `flare-core @ a0df39ba` adaptive graph-cost chunker note: at `32K` (600W OC), both builds executed identical `3`-chunk schedules and pure `DCP=3` overhead was **`-0.90%`**. At `8K`, the stock cost model split Non-DCP into `3` chunks vs `2` chunks on `DCP=3`; conversely, across `64K–1M`, stock `flare-core` selected `~15,360`-token chunks on `DCP=3` (`+1` to `+12` extra chunk launches vs Non-DCP's `~18,432`-token chunks), accounting for most of the `-6%` to `-9%` gap beyond pure DCP recon/gather (`0.74%` on `nsys` in Wave 47.4).*

*(Logs: `DCP=3` [600W Stock](logs/dcp3/upstream_dcp_only_mtp5_prefill_600w_stock.log), [600W Stock HighCtx](logs/dcp3/upstream_dcp_only_mtp5_prefill_600w_stock_highctx.log), [600W OC](logs/dcp3/upstream_dcp_only_mtp5_prefill_600w_oc.log), [600W OC HighCtx](logs/dcp3/upstream_dcp_only_mtp5_prefill_600w_oc_highctx.log) · Non-DCP [600W Stock](logs/nodcp/upstream_nodcp_mtp5_prefill_600w_stock.log), [600W Stock HighCtx](logs/nodcp/upstream_nodcp_mtp5_prefill_600w_stock_highctx.log), [600W OC](logs/nodcp/upstream_nodcp_mtp5_prefill_600w_oc.log), [600W OC HighCtx](logs/nodcp/upstream_nodcp_mtp5_prefill_600w_oc_highctx.log).)*

### 3. Sustained Decode Throughput (`450W OC`, `MTP=5` Adaptive, `30s/cell`)

Both aggregate throughput (`tok/s`) and hardware batch verifier step rate (`verif/s`, independent of speculative acceptance length) are reported:

| Context × Conc | `origin/main` Non-DCP (`1.88M` KV) | **`origin/main` `DCP=3`-Only (`4.94M` KV)** | `tok/s` Delta | **`verif/s` Delta** | Notes |
|---|---:|---:|---:|---:|---|
| `32K × C=1` | `379.5 tok/s` (`161.8 verif/s`, `2.35`) | **`401.0 tok/s` (`153.7 verif/s`, `2.61`)** | `+5.7%` | `-5.0%` | Higher MTP accept on DCP run |
| `32K × C=4` | `927.4 tok/s` (`92.4 verif/s`, `2.56`) | **`885.5 tok/s` (`96.8 verif/s`, `2.39`)** | `-4.5%` | `+4.8%` | Non-DCP C=4 lower step rate |
| `32K × C=8` | `1,273.1 tok/s` (`75.4 verif/s`, `2.37`) | **`1,217.1 tok/s` (`70.1 verif/s`, `2.36`)** | `-4.4%` | `-6.9%` | Matched concurrency |
| `32K × C=16` | `1,805.6 tok/s` (`51.0 verif/s`, `2.31`) | **`1,713.7 tok/s` (`48.9 verif/s`, `2.29`)** | `-5.1%` | **`-4.1%`** | Matched concurrency |
| `128K × C=1` | `405.7 tok/s` (`159.6 verif/s`, `2.54`) | **`390.0 tok/s` (`154.5 verif/s`, `2.52`)** | `-3.9%` | **`-3.2%`** | Local indexer `3×` smaller |
| `128K × C=4` | `917.2 tok/s` (`97.2 verif/s`, `2.44`) | **`878.5 tok/s` (`97.3 verif/s`, `2.35`)** | `-4.2%` | **`+0.1%`** | Step-rate parity |
| `128K × C=8` | `1,257.7 tok/s` (`72.5 verif/s`, `2.35`) | **`1,203.2 tok/s` (`69.8 verif/s`, `2.29`)** | `-4.3%` | **`-3.6%`** | Matched concurrency |
| **`128K × C=16`** | *OOM (`2.10M > 1.88M` KV cap)* | **`1,714.1 tok/s` (`49.9 verif/s`, `2.27`)** | — | — | **DCP-only unlocked** |
| `256K × C=1` | `391.8 tok/s` (`158.4 verif/s`, `2.47`) | **`373.3 tok/s` (`155.7 verif/s`, `2.40`)** | `-4.7%` | **`-1.7%`** | Overhead shrinks with context |
| `256K × C=4` | `927.5 tok/s` (`97.4 verif/s`, `2.49`) | **`882.5 tok/s` (`96.0 verif/s`, `2.39`)** | `-4.9%` | **`-1.5%`** | Matched concurrency |
| **`256K × C=8`** | *OOM (`2.10M > 1.88M` KV cap)* | **`1,219.7 tok/s` (`70.7 verif/s`, `2.34`)** | — | — | **DCP-only unlocked** |
| **`256K × C=16`** | *OOM (`4.19M > 1.88M` KV cap)* | **`1,709.1 tok/s` (`49.9 verif/s`, `2.26`)** | — | — | **DCP-only unlocked (`+84%` vs `C=4`)** |
| `512K × C=1` | `370.0 tok/s` (`155.9 verif/s`, `2.37`) | **`379.3 tok/s` (`153.9 verif/s`, `2.46`)** | `+2.5%` | **`-1.3%`** | Overhead shrinks to `-1.3%` |
| `512K × C=3` | `742.0 tok/s` (`109.7 verif/s`, `2.37`) | — | — | — | *Non-DCP absolute max C (`1.57M` KV)* |
| **`512K × C=5`** | *OOM (`2.62M > 1.88M` KV cap)* | **`982.2 tok/s` (`84.7 verif/s`, `2.37`)** | — | — | **DCP-only unlocked** |
| **`512K × C=9`** | *OOM (`4.72M > 1.88M` KV cap)* | **`1,273.2 tok/s` (`63.9 verif/s`, `2.34`)** | — | — | **DCP-only max (`3.0×` C, `+71.6%` tok/s)** |
| **`1M × C=1`** | `369.1 tok/s` (`153.1 verif/s`, `2.41`) | **`384.5 tok/s` (`152.1 verif/s`, `2.53`)** | `+4.2%` | **`-0.6%`** | *Non-DCP max C; `-0.6%` `verif/s`!* |
| **`1M × C=2`** | *OOM (`2.05M > 1.88M` KV cap)* | **`584.8 tok/s` (`121.9 verif/s`, `2.43`)** | — | — | **DCP-only unlocked (`+58%` tok/s)** |
| **`1M × C=4`** | *OOM (`4.10M > 1.88M` KV cap)* | **`846.2 tok/s` (`95.2 verif/s`, `2.30`)** | — | — | **DCP-only max (`4.0×` C, `2.29×` tok/s!)** |

*(Logs: `DCP=3` [32K–256K](logs/dcp3/upstream_dcp_only_mtp5_decode_450w_oc.log), [512K](logs/dcp3/upstream_dcp_only_mtp5_decode_512k_450w_oc.log), [1M](logs/dcp3/upstream_dcp_only_mtp5_decode_1m_450w_oc.log) · Non-DCP [32K](logs/nodcp/upstream_nodcp_mtp5_decode_32k_450w_oc.log), [128K](logs/nodcp/upstream_nodcp_mtp5_decode_128k_450w_oc.log), [256K](logs/nodcp/upstream_nodcp_mtp5_decode_256k_450w_oc.log), [512K](logs/nodcp/upstream_nodcp_mtp5_decode_512k_450w_oc.log), [1M](logs/nodcp/upstream_nodcp_mtp5_decode_1m_450w_oc.log).)*

---

## 3-Way Same-Day Attribution: Pure `origin/main` DCP vs. Wave 47.4 Optimizations

Comparing all three cores measured on the exact same machine on **2026-12-17** cleanly separates what comes from **pure Architecture B `DCP=3`** vs. what comes from our full **[Wave 47.4](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md)** runtime and recipe optimizations:

| Metric | `origin/main` Non-DCP (`a0df39ba` stock) | **`origin/main` `DCP=3`-Only (`a0df39ba` stock)** | **[Wave 47.4 `DCP=3`](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md)** | Attribution |
|---|---:|---:|---:|---|
| **Default Static KV** | `1.88M` (`1,878,656`) | **`4.94M` (`4,936,704`, `2.63×`)** | **`7.30M` (`7,296,000`, `3.88×`)** | Pure DCP: **`+3.06M`** · W47.4 `lazy_graphs` + `-16M`: **`+2.36M`** |
| **Max Concurrency (`512K / 1M`)** | `C=3 / C=1` | **`C=9 / C=4`** (`3.0× / 4.0×`) | **`C=13 / C=7`** (`4.3× / 7.0×`) | Pure DCP unlocks `3–4×`; `lazy_graphs` adds another `+44–75%` |
| **Prefill `32K` (600W OC Srv)** | `71,053 tok/s` | **`70,411 tok/s`** (`-0.9%`) | **`78,561 tok/s`** (`+11.6%` vs stock DCP) | W47.4 SM120 prefill kernels + 2-chunk schedule |
| **Prefill `128K` (600W OC Srv)** | `73,187 tok/s` | **`68,668 tok/s`** (`-6.2%`) | **`77,864 tok/s`** (`+13.4%` vs stock DCP) | W47.4 SM120 prefill kernels + chunk alignment |
| **Prefill `256K` (600W OC Srv)** | `72,994 tok/s` | **`67,598 tok/s`** (`-7.4%`) | **`76,483 tok/s`** (`+13.1%` vs stock DCP) | W47.4 SM120 prefill kernels + chunk alignment |
| **Prefill `512K` (600W OC Srv)** | `70,975 tok/s` | **`65,290 tok/s`** (`-8.0%`) | **`73,084 tok/s`** (`+11.9%` vs stock DCP) | W47.4 SM120 prefill kernels + chunk alignment |
| **Prefill `1M` (600W OC Srv)** | `65,639 tok/s` | **`59,886 tok/s`** (`-8.8%`) | **`66,509 tok/s`** (`+11.1%` vs stock DCP) | W47.4 SM120 prefill kernels + chunk alignment |
| **Decode `32K C=16` (450W OC)** | `1,806 tok/s` (`51.0 v/s`) | **`1,714 tok/s` (`48.9 v/s`)** | **`1,762 tok/s` (`52.6 v/s`)** | W47.4 `PinnedWakeWords` + SM120 decode: **`+7.6%` `verif/s`** |
| **Decode `128K C=16` (450W OC)** | *OOM* | **`1,714 tok/s` (`49.9 v/s`)** | **`1,753 tok/s` (`52.4 v/s`)** | Pure DCP unlocks; W47.4 adds **`+5.0%` `verif/s`** |
| **Decode `256K C=16` (450W OC)** | *OOM* | **`1,709 tok/s` (`49.9 v/s`)** | **`1,734 tok/s` (`51.0 v/s`)** | Pure DCP unlocks; W47.4 adds `+2.2%` `verif/s` |
| **Decode `512K` Max C (450W OC)** | `C=3`: `742 tok/s` | **`C=9`: `1,273 tok/s` (`+72%`)** | **`C=13`: `1,557 tok/s` (`+110%`)** | Pure DCP: `+531 tok/s`; W47.4: `+284 tok/s` more |
| **Decode `1M` Max C (450W OC)** | `C=1`: `369 tok/s` | **`C=4`: `846 tok/s` (`2.29×`)** | **`C=7`: `1,130 tok/s` (`3.06×`)** | Pure DCP: `+477 tok/s`; W47.4: `+284 tok/s` more |
| **Post-Decode CPU Temp (`Tctl`)** | `73.9°C` | `75.9°C` | **`58.8°C`** (**`-17.1°C`**) | W47.4 AMD `MWAITX` + `PinnedWakeWords` eliminates host spin |

---

## Quality & Stability Certification (`XID_DELTA = 0`)

Both cores ran the full identical certification suite back-to-back on stock `flare @ a0df39ba`:

| Gate | `origin/main` Non-DCP Control | **`origin/main` `DCP=3`-Only** | Compact Logs |
|---|---|---|---|
| **Coherence (`37 × 49`)** | **PASS** (`'1813'`) | **PASS** (`'1813'`) | [dcp3 qual](logs/dcp3/upstream_dcp_only_mtp5_qual_summary.log) · [nodcp qual](logs/nodcp/upstream_nodcp_mtp5_qual_summary.log) |
| **`32K` Cold & Prefix-Resume Needles** | **PASS** (`ZEBRA-7491`, `1947-ARBEZ`) | **PASS** (`ZEBRA-7491`, `1947-ARBEZ`) | [dcp3 qual](logs/dcp3/upstream_dcp_only_mtp5_qual_summary.log) · [nodcp qual](logs/nodcp/upstream_nodcp_mtp5_qual_summary.log) |
| **`ESTONIA` (`60` runs, `C=8`, reasoning max)** | **`60/60`** (`0` wrong, `0` trunc, `0` err) | **`60/60`** (`0` decoys, `0` trunc, `0` err) | [dcp3 estonia](logs/dcp3/upstream_dcp_only_mtp5_estonia.log) · [nodcp estonia](logs/nodcp/upstream_nodcp_mtp5_estonia.log) |
| **`HOTEL` (`60` runs, `C=8`, reasoning max)** | **`60/60`** (`0` wrong, `0` trunc, `0` err) | **`60/60`** (`0` wrong, `0` trunc, `0` err) | [dcp3 hotel](logs/dcp3/upstream_dcp_only_mtp5_hotel.log) · [nodcp hotel](logs/nodcp/upstream_nodcp_mtp5_hotel.log) |
| **`LAVD` (`20` runs, `C=8`, reasoning max)** | **`20/20`** (`0` wrong, `0` trunc, `0` err) | **`20/20`** (`0` wrong, `0` trunc, `0` err) | [dcp3 lavd](logs/dcp3/upstream_dcp_only_mtp5_lavd.log) · [nodcp lavd](logs/nodcp/upstream_nodcp_mtp5_lavd.log) |
| **`VISION` Multimodal (`24` reqs @ `C=4`, `max_tokens=128`)** | `23/24` PASS (`1.67s`)* | **`24/24` PASS (`1.57s`, `0` fails)** | [dcp3 workloads](logs/dcp3/upstream_dcp_only_mtp5_workloads.json) · [nodcp workloads](logs/nodcp/upstream_nodcp_mtp5_workloads.json) |
| **`512K` Cold Prefill + Exact Needle (`510,074` tok)** | **PASS** (`SAPPHIRE-51209`, `10.76s`, `47.4K` cli) | **PASS** (`SAPPHIRE-51209`, `10.20s`, `50.0K` cli) | [dcp3 workloads](logs/dcp3/upstream_dcp_only_mtp5_workloads.json) · [nodcp workloads](logs/nodcp/upstream_nodcp_mtp5_workloads.json) |
| **`1M` Exact Needle (`988,795` tok)** | **PASS** (`OBSIDIAN-1000K-74921`, `16.60s`, `59.6K` cli) | **PASS** (`OBSIDIAN-1000K-74921`, `16.59s`, `59.6K` cli) | [dcp3 1m](logs/dcp3/upstream_dcp_only_mtp5_1m_needle.log) · [nodcp 1m](logs/nodcp/upstream_nodcp_mtp5_1m_needle.log) |
| **Multi-Turn Agentic (`8×3` turns, `16K` shared sys)** | **PASS** (`2.77s`, `99.79%` hit, `834.7 tok/s`) | **PASS** (`2.70s`, `99.78%` hit, `808.0 tok/s`) | [dcp3 workloads](logs/dcp3/upstream_dcp_only_mtp5_workloads.json) · [nodcp workloads](logs/nodcp/upstream_nodcp_mtp5_workloads.json) |
| **Mixed Prefill + Decode (`C=4` + `3×38K` cold)** | **PASS** (`631.2` dec tok/s, `0` err) | **PASS** (`598.8` dec tok/s, `0` err) | [dcp3 workloads](logs/dcp3/upstream_dcp_only_mtp5_workloads.json) · [nodcp workloads](logs/nodcp/upstream_nodcp_mtp5_workloads.json) |
| **Fixed-Draft `d=5` (`C=1 → C=2 → C=1`)** | **`12/12` PASS** (`3/3`, `6/6`, `3/3`, `0` err) | **`12/12` PASS** (`3/3`, `6/6`, `3/3`, `0` err) | [dcp3 fixed_d5](logs/dcp3/upstream_dcp_only_mtp5_fixed_d5.json) · [nodcp fixed_d5](logs/nodcp/upstream_nodcp_mtp5_fixed_d5.json) |
| **Server Errors & GPU Xids** | **`0` errors · `XID_DELTA = 0`** | **`0` errors · `XID_DELTA = 0`** | [dcp3 serve](logs/dcp3/serve_upstream_dcp_only_mtp5_adaptive.log) · [nodcp serve](logs/nodcp/serve_upstream_nodcp_mtp5_adaptive.log) |

*\*In the Non-DCP control run, `1` of `24` vision requests (`'yellow'`) exhausted the `128`-token `max_tokens` cap inside reasoning before emitting final content (`('yellow', '')`); `0` color misclassifications and `0` server errors.*

---

## Reproducing This Exact A/B From Upstream `origin/main`

1. **Checkout exact upstream bases and apply the 3 pinned patches in [patches/](patches/):**
   ```bash
   # 1. NVIDIA/hyperflare-inference (bin/flare built from unmodified a0df39ba; patch only touches heliopause exporter)
   git clone https://github.com/NVIDIA/hyperflare-inference.git flare-core
   git -C flare-core checkout a0df39ba0943e6fa75072600f3da433b0c1167f5
   cargo build --release --manifest-path flare-core/Cargo.toml -p flare-cli --bin flare
   git -C flare-core apply /path/to/patches/flare-core-a0df39ba-heliopause-memset-boundary-only.patch
   # Build/install flare_heliopause Python extension from flare-core/heliopause

   # 2. local-inference-lab/flashinfer (pure-DCP b12x primitives only)
   git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
   git -C flashinfer checkout 2a609f33da9d1704204503b8eb5a30cceb9d9133
   git -C flashinfer apply /path/to/patches/flashinfer-2a609f33d-to-dcp-only.patch

   # 3. local-inference-lab/hyperflare-recipes (pure Architecture B DCP wiring only)
   git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
   git -C hyperflare-recipes checkout ba5776820a0dca643d7e05670f39bd5b9db4b3a6
   git -C hyperflare-recipes apply /path/to/patches/hyperflare-recipes-ba577682-to-dcp-only.patch
   ```
2. **Export both cores with [export.sh](export.sh):**
   ```bash
   # Export Architecture B DCP=3 core
   CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 USE_DCP=1 ./export.sh

   # Export identical same-commit Non-DCP control core
   CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 USE_DCP=0 ./export.sh
   ```
3. **Serve either core with the unmodified `flare @ a0df39ba` binary via [serve.sh](serve.sh):**
   ```bash
   FLARE_BIN=/path/to/flare CORE_DIR=/path/to/gb202-tp3-... ./serve.sh
   ```

### Folder Inventory
- **Report & Chart:** [README.md](README.md) · [upstream_main_dcp3_vs_nodcp_ab.png](upstream_main_dcp3_vs_nodcp_ab.png)
- **Scripts & Provenance:** [export.sh](export.sh) · [serve.sh](serve.sh) · [versions.txt](versions.txt)
- **Pinned Patches:** [patches/](patches/) (`flare-core` exporter-only boundary fix, `flashinfer` pure-DCP `b12x`, `hyperflare-recipes` pure-DCP wiring)
- **Compact Verified Logs:** [logs/dcp3/](logs/dcp3/) · [logs/nodcp/](logs/nodcp/)

---

## Acknowledgments

- **Martin Vit** for identifying and fixing planar SoA `[P*64 E2M1 data | P*4 UE8M0 scales]` MXFP4 index-page reconstruction and `already_mapped` guards in `fused_mxfp8_wo` ([AzallazA/hyperflare-recipes#1](https://github.com/AzallazA/hyperflare-recipes/pull/1)), carried directly into both the Triton/CPU path and `PCIeDCPKVReconstruct(planar_index=True)` here (`ESTONIA 60/60`, `512K` & `1M` needles PASS).
- **NVIDIA HyperFlare & FlashInfer (`b12x`) Teams** for upstream `NVIDIA/hyperflare-inference`, `local-inference-lab/flashinfer`, and `local-inference-lab/hyperflare-recipes` (`#451`, `#1058`, and SM120 DeepSeek-V4.1-Flash support).
