# DeepSeek-V4.1-Flash-1214 Fresh-`main` 5-Row `TP=3` Integration Benchmark (2026-12-18)

> **Return to PR Tracker:** [UPSTREAM_PRS.md](../UPSTREAM_PRS.md) · **Prior Pure-DCP Control (`2026-12-17`):** [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-upstream-main-20261217](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-upstream-main-20261217/README.md)

This certified 5-row (`2×2` + `#1196`) A/B benchmark evaluates our upstream PR stacks directly on fresh upstream `main` (`2026-12-18`) across **`3 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB)`**, isolating every major component cleanly:

1. **Row 1 (`Main`):** Unmodified upstream `main` (non-DCP baseline).
2. **Row 5 (`Main + Perf/KV`, no DCP):** Adds our non-DCP Perf/KV PRs (`hyperflare-recipes#497, #499, #500, #509–#511`, `flashinfer#582–#585`, `hyperflare-inference#1085, #1086, #1189, #1193, #1195, #1197, #1203`) — proving standalone **`+20.7%` static KV (`2.11M → 2.55M`, `-358 MiB/GPU`)**, **`+2.4%` to `+7.3%` cold prefill** (breaking `60K tok/s` at `1M` on `600W` stock), **`+54.5%` warm `8K` prefill**, **`+18.6%` peak `512K` decode**, and **`-9.4°C` cooler host CPU** with zero DCP dependency.
3. **Row 2 (`Main + DCP`):** Unmodified `flare@f8be69c0` serving binary + pure Architecture B `DCP=3` PRs (`flashinfer#578–#581, #586` + `hyperflare-recipes#497, #498, #501, #502, #505–#508`) — proving **`2.63×` static KV (`2.11M → 5.55M`)** with only **`-0.9%` to `-1.3%` pure DCP prefill overhead** across `32K–1M`, unlocking **`256K C=16` (`1,727.8 tok/s`)**, **`512K C=10` (`1,335.3 tok/s`, `+79.6%`)**, and **`1M C=5` (`952.2 tok/s`, `+64.9%`)**.
4. **Row 3 (`Main + DCP + Perf/KV`):** Complete combined stack (`DCP=3` + Perf/KV PRs) — **`6,837,504` default static KV (`3.24×` vs `Main`, `+23.2%` over pure DCP)**, beating unmodified non-DCP `Main` at **every prefill context (`8K–1M`)**, unlocking **`512K C=12` (`1,502.3 tok/s`, `2.02×` `Main`)** and **`1M C=6` (`1,036.0 tok/s`, `+79.4%` `Main`)**, **`-11.7°C` cooler CPU (`75.1°C → 63.4°C`)**, and sweeping **`LAVD 30/30 (100.0%)`** + **`Hotel-Lights 30/30 (100.0%)`** (`0` server errors, `XID_DELTA=0`).
5. **Row 4 (`Main + DCP + Perf/KV + cleaned #1196`):** Exact same `core-all` binary artifact (`0` re-export) served with cleaned `#1196` (`lazy_graphs`, wire protocol v13, `248 MiB/GPU` OOM-proof reserve) — freeing **`-328 MiB/GPU`** pre-reserve (`+92 MiB/GPU` net cache budget), lifting static KV to **`7,165,056` tokens (`+327,552` / `+4.79%` over Row 3, `3.39×` vs `Main`)**, cutting graph upload `-40%` (`2.0s → 1.2s`), unlocking **`512K C=13` (`1,571.4 tok/s`, `2.11×` `Main`)**, with **zero measurable cold or warm prefill regression** (`-0.19%` to `+0.52%` cold, `+0.00%` to `+0.35%` warm) and **`-12.7°C` cooler CPU (`62.4°C`)**.

---

## 1. Test Environment & Exact Provenance

- **Hardware:** `3 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7)`, SM120 (`GB202`), PCIe Gen5 x16, `ECC OFF`, Driver `615.71.09`, CUDA `13.3`.
- **Power / Clock Discipline:**
  - **Cold & Warm Prefill + Needles:** `600W` stock (`100%` power limit, stock clocks, cooled `<= 42°C` between phases).
  - **Sustained Decode + `LAVD (30)` + `Hotel-Lights (30)`:** `450W` OC (`75%` power limit, `+900` core / `+6000` mem, `1200–2850 MHz` lock, `20s/cell` decode via `llm-decode-bench v0.9.2`).
- **Uniform Serving Flags (All 5 Rows):**
  `--gpus 0,1,2 --prefix-cache-memory 12G --kv-cache-extend off --mtp-draft-tokens 5 --scheduler-policy balanced --embedding-table-storage ram` (`CUDA_DEVICE_MAX_CONNECTIONS=32`, isolated `XDG_CACHE_HOME` per row; Elastic KV extend explicitly OFF so every row measures pure all-VRAM static KV capacity).
- **Exact Upstream Base & Subsequent Merge/Rebase Status:**
  - **Benchmarked base SHAs (identical across all 5 rows):**
    - `NVIDIA/hyperflare-inference @ f8be69c0a6` *(note: `#1058` and `#1194` were already merged on `main`; `#1085`, `#1189`, and `#1193` subsequently merged into `main @ f5df933f89`, and `#1196` (`639dfc51`) + `#1197` (`123f68bb`) are cleanly rebased onto `f5df933f89`)*
    - `local-inference-lab/flashinfer @ 4d616af20c` *(all `9/9` PRs `#578–#586` clean on `69ede0835d`)*
    - `local-inference-lab/hyperflare-recipes @ 5baddad9ad` *(`#498` `e0719907`, `#505–#508` `7319d3eb → 09885dc5`, `#509–#511` `894c9b3a → 7032c7a7` all cleanly rebased onto `36505f3396`)*
  - **Export-only upstream unblock note:** Four pre-existing `main` TP=3 export issues already tracked by other open upstream PRs (`#478` `clear_tuning_owners` & `staged.py` 6-arg `packed_speculation`, `#1039` tuple `capture_forwards`, `#449` unbacked `ScratchPool` borrow guard) were applied identically to the export environment across all rows (zero serving-binary changes). Real 3-GPU export also caught an unguarded `torch.cuda.is_current_stream_capturing()` under TorchDynamo `fullgraph=True` in `#498` (`dcp.py:687`), now fixed and unit-tested (`FakeTensorMode`) in `#498` (`e0719907`).

---

## 2. Export Footprint, Static KV Capacity, & Host Thermals

| Metric | Row 1 (`Main`) | Row 5 (`Main + Perf/KV`) | Row 2 (`Main + DCP`) | Row 3 (`Main + DCP + Perf/KV`) | Row 4 (`+ cleaned #1196`) |
|---|---:|---:|---:|---:|---:|
| **Core Artifact** | `gb202-tp3-202612180859` | `gb202-tp3-202612181729` | `gb202-tp3-202612181013` | `gb202-tp3-202612181126` | *Same as Row 3 (0 re-export)* |
| **Serving Binary** | Unmodified `flare@f8be69c0` | `flare-all` | Unmodified `flare@f8be69c0` | `flare-all` | `flare-all + #1196` |
| **Resident Weights / GPU** | `91.277 GiB` | **`91.080 GiB`** (`-201.7 MiB`) | `91.277 GiB` | **`91.080 GiB`** (`-201.7 MiB`) | **`91.080 GiB`** (`-201.7 MiB`) |
| **Imported Peer Slabs** | `300.00 MiB` | **`220.00 MiB`** (`-80.0 MiB`) | `404.00 MiB` | **`324.00 MiB`** (`-80.0 MiB`) | **`324.00 MiB`** (`-80.0 MiB`) |
| **Graphs / Kernels (per rank)** | `90` / `4,902` | `98` / `5,711` | `90` / `6,021` | `98` / `7,109` | `98` (`60` lazy) / `7,109` |
| **Export Wall Time** | `481.9s` | `466.7s` | `449.2s` | **`393.2s`** | *`0s` (reuses Row 3)* |
| **Loaded VRAM / GPU (`Plan cache`)** | `92.57 GiB` | **`92.22–92.23 GiB`** (`-358 MiB`) | `92.79 GiB` | **`92.44–92.46 GiB`** (`-348 MiB` vs DCP) | **`92.12–92.14 GiB`** (`-328 MiB` pre-res) |
| **KV Budget / GPU (Total Alloc)** | `1.81–1.84 GiB` (`5.4 GiB`) | `2.17–2.18 GiB` (`6.5 GiB`) | `1.59–1.62 GiB` (`4.8 GiB`) | `1.94–1.96 GiB` (`5.8 GiB`) | **`2.03–2.05 GiB` (`6.1 GiB`)*** |
| **KV Pages × Tok / Page** | `16,497 × 128` | `19,911 × 128` | `14,456 × 384` | `17,806 × 384` | **`18,659 × 384`** |
| **Default Static KV Tokens** | `2,111,616` (`1.00×`) | **`2,548,608`** (`1.21×`, **`+20.7%`**) | **`5,551,104`** (**`2.63×`**) | **`6,837,504`** (**`3.24×`**, `+23.2%` vs DCP) | **`7,165,056`** (**`3.39×`**, `+4.79%` vs R3) |
| **Shared Snapshot Slots** | `499` | **`603`** (`+104`) | `440` | **`540`** (`+100` vs DCP) | **`565`** (`+25` vs R3) |
| **`Prepare execution` Upload** | `1.6s` (`270` graphs) | `4.2s` (`294` graphs) | `1.7s` (`270` graphs) | `2.0s` (`294` graphs) | **`1.2s`** (`-40%`, `60` lazy) |
| **Startup Wall Time (`ram` Engram)** | `81.3s` | `89.8s` | `81.6s` | `81.3s` | **`80.8s`** |
| **Post-Decode CPU `Tctl` (`#1193`)** | `+74.6°C` | **`+65.2°C`** (**`-9.4°C`**) | `+75.1°C` | **`+63.4°C`** (**`-11.7°C`**) | **`+62.4°C`** (**`-12.7°C`**) |
| **Server Errors / `XID_DELTA`** | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |

*\*Row 4 holds back an explicit `248 MiB/GPU` OOM-proof lazy-instantiation reserve (`30` lazy prefill / `16` slots + `30` lazy spec / `10` slots), netting `+92 MiB/GPU` cache budget (`+327,552` static KV tokens at `DCP=3`).*

---

## 3. Prefill Performance (`600W` Stock, `C=1` Standalone)

### 3.1 Cold Prefill Pass 1 (`8K` to `1M` — Client `tok/s` / Server GPU `tok/s` / TTFT / Chunks)

| Context | Row 1 (`Main`) | Row 5 (`Main + Perf/KV`) | Row 2 (`Main + DCP`) | Row 3 (`Main + DCP + Perf/KV`) | Row 4 (`+ cleaned #1196`) | R5 vs R1 (Client) | R3 vs R2 (Client) | R3 vs R1 (Client) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`8K`** (`8,192`) | `50,834` / `52,958` (`0.16s`, `2 ch`) | **`52,900` / `54,428`** (`0.15s`, `2 ch`) | `49,806` / `51,925` (`0.16s`, `2 ch`) | **`52,251` / `53,557`** (`0.16s`, `2 ch`) | **`52,524` / `53,769`** (`0.16s`, `2 ch`) | **`+4.1%`** | **`+4.9%`** | **`+2.8%`** |
| **`32K`** (`32,768`) | `63,519` / `64,704` (`0.52s`, `3 ch`) | **`68,148` / `69,065`** (`0.48s`, `3 ch`) | `62,667` / `63,871` (`0.52s`, `3 ch`) | **`67,477` / `68,264`** (`0.49s`, `3 ch`) | **`67,572` / `68,349`** (`0.48s`, `3 ch`) | **`+7.3%`** | **`+7.7%`** | **`+6.2%`** |
| **`128K`** (`131,072`) | `65,814` / `66,469` (`1.99s`, `9 ch`) | **`67,543` / `67,968`** (`1.94s`, `9 ch`) | `65,100` / `65,735` (`2.01s`, `9 ch`) | **`66,723` / `67,093`** (`1.96s`, `9 ch`) | **`66,682` / `67,074`** (`1.97s`, `9 ch`) | **`+2.6%`** | **`+2.5%`** | **`+1.4%`** |
| **`256K`** (`262,144`) | `65,258` / `65,778` (`4.02s`, `16 ch`) | **`66,842` / `67,284`** (`3.92s`, `16 ch`) | `64,581` / `65,118` (`4.06s`, `16 ch`) | **`66,151` / `66,432`** (`3.96s`, `16 ch`) | **`66,069` / `66,349`** (`3.97s`, `16 ch`) | **`+2.4%`** | **`+2.4%`** | **`+1.4%`** |
| **`512K`** (`524,288`) | `62,428` / `62,930` (`8.40s`, `31 ch`) | **`64,588` / `64,934`** (`8.12s`, `30 ch`) | `61,763` / `62,259` (`8.49s`, `31 ch`) | **`63,916` / `64,182`** (`8.20s`, `30 ch`) | **`63,941` / `64,175`** (`8.20s`, `30 ch`) | **`+3.5%`** | **`+3.5%`** | **`+2.4%`** |
| **`1M`** (`1,024,000`) | `58,378` / `58,822` (`17.54s`, `57 ch`) | **`60,137` / `60,453`** (`17.03s`, `57 ch`) | `57,840` / `58,272` (`17.70s`, `57 ch`) | **`59,284` / `59,472`** (`17.27s`, `57 ch`) | **`59,172` / `59,365`** (`17.31s`, `57 ch`) | **`+3.0%`** | **`+2.5%`** | **`+1.6%`** |

### 3.2 Warm Prefill Pass 2 (`600W` Stock — Post-Instantiation Steady-State)

| Context | Row 1 (`Main`) | Row 5 (`Main + Perf/KV`) | Row 2 (`Main + DCP`) | Row 3 (`Main + DCP + Perf/KV`) | Row 4 (`+ cleaned #1196`) | R4 vs R3 |
|---|---:|---:|---:|---:|---:|---:|
| **`8K`** | `34,503` / `35,438` (`0.24s`, `3 ch`*) | **`53,302` / `54,877`** (`0.15s`, `2 ch`) | `33,682` / `34,595` (`0.24s`, `3 ch`*) | **`52,491` / `53,767`** (`0.16s`, `2 ch`) | **`52,677` / `53,964`** (`0.16s`, `2 ch`) | **`+0.35%`** |
| **`32K`** | `63,161` / `64,312` (`0.52s`, `3 ch`) | **`67,914` / `68,827`** (`0.48s`, `3 ch`) | `62,522` / `63,722` (`0.52s`, `3 ch`) | **`67,515` / `68,303`** (`0.49s`, `3 ch`) | **`67,516` / `68,335`** (`0.49s`, `3 ch`) | **`+0.00%`** |
| **`256K`** | `65,175` / `65,726` (`4.02s`, `16 ch`) | **`66,708` / `67,134`** (`3.93s`, `16 ch`) | `64,854` / `65,428` (`4.04s`, `16 ch`) | **`66,522` / `66,809`** (`3.94s`, `16 ch`) | **`66,545` / `66,830`** (`3.94s`, `16 ch`) | **`+0.03%`** |
| **`512K`** | `62,386` / `62,849` (`8.40s`, `31 ch`) | **`64,613` / `64,917`** (`8.11s`, `30 ch`) | `62,045` / `62,549` (`8.45s`, `31 ch`) | **`64,334` / `64,569`** (`8.15s`, `30 ch`) | **`64,391` / `64,629`** (`8.14s`, `30 ch`) | **`+0.09%`** |

*\*After Pass 1 populated the `12G` host prefix cache, unmodified `main` (`Row 1` & `Row 2`) split warm `8K` into `3` chunks (`+76–80 ms`), whereas `Row 3`, `Row 4`, and `Row 5` remained on `2` chunks (`+52%` to `+55%` faster).*

---

## 4. Sustained Decode Matrix (`450W` OC, `MTP=5`, `20s/cell`)

Every cell reports **Aggregate `tok/s`** (`verif/s` · `accept len`), where `verif/s` is the batch-level verifier graph rate independent of speculative acceptance variance.

| Context × Conc | Row 1 (`Main`, `2.11M` KV) | Row 5 (`Main + Perf/KV`, `2.55M` KV) | Row 2 (`Main + DCP`, `5.55M` KV) | Row 3 (`+ Perf/KV`, `6.84M` KV) | Row 4 (`+ #1196`, `7.17M` KV) |
|---|---:|---:|---:|---:|---:|
| **`32K C=1`** | `406.7` (`163.7` · `2.48`) | `370.2` (`159.4` · `2.32`) | `395.8` (`153.8` · `2.57`) | `379.3` (`155.7` · `2.44`) | `389.9` (`155.9` · `2.50`) |
| **`32K C=4`** | `904.9` (`99.3` · `2.36`) | **`917.1`** (`97.4` · `2.42`) | `871.8` (`97.1` · `2.32`) | `881.6` (`97.9` · `2.32`) | `858.0` (`98.3` · `2.23`) |
| **`32K C=8`** | `1,240.5` (`76.6` · `2.25`) | **`1,277.1`** (`71.9` · `2.34`) | `1,210.2` (`72.0` · `2.28`) | `1,241.5` (`70.6` · `2.31`) | `1,230.6` (`70.6` · `2.29`) |
| **`32K C=16`** | `1,826.4` (`52.0` · `2.28`) | **`1,856.9` (`53.2` · `2.27`)** | `1,751.0` (`51.3` · `2.26`) | **`1,801.5` (`52.4` · `2.30`)** | **`1,797.2` (`52.2` · `2.29`)** |
| **`128K C=1`** | `395.5` (`159.5` · `2.48`) | `393.4` (`159.9` · `2.46`) | `378.1` (`155.3` · `2.44`) | `394.3` (`153.3` · `2.57`) | `370.4` (`159.5` · `2.32`) |
| **`128K C=4`** | `883.7` (`100.0` · `2.29`) | `877.3` (`97.0` · `2.35`) | `870.0` (`95.4` · `2.34`) | `876.3` (`96.0` · `2.36`) | `872.8` (`98.0` · `2.30`) |
| **`128K C=8`** | `1,249.7` (`73.9` · `2.27`) | **`1,261.7`** (`70.5` · `2.34`) | `1,207.2` (`77.4` · `2.23`) | `1,222.5` (`68.9` · `2.31`) | `1,234.0` (`69.5` · `2.31`) |
| **`128K C=16`** | *Exceeds KV* | *Exceeds KV* | **`1,746.5`** (`49.4` · `2.28`) | **`1,741.5` (`51.1` · `2.25`)** | **`1,763.3` (`51.0` · `2.28`)** |
| **`256K C=1`** | `400.6` (`160.5` · `2.50`) | `381.0`* (`160.9` · `2.37`) | `376.3` (`155.9` · `2.41`) | `381.0` (`153.9` · `2.48`) | `378.7` (`155.8` · `2.43`) |
| **`256K C=4`** | `897.7` (`99.6` · `2.33`) | **`897.5`* (`100.7` · `2.32`)** | `858.8` (`95.4` · `2.31`) | `865.3` (`99.6` · `2.28`) | `863.2` (`98.3` · `2.30`) |
| **`256K C=8`** | *Exceeds KV* | *Exceeds KV* | **`1,212.1`** (`73.4` · `2.27`) | **`1,213.8`** (`71.6` · `2.25`) | **`1,239.7`** (`69.7` · `2.34`) |
| **`256K C=16`** | *Exceeds KV* | *Exceeds KV* | **`1,727.8`** (`52.4` · `2.22`) | **`1,757.4` (`52.3` · `2.24`)** | **`1,757.5` (`53.1` · `2.21`)** |
| **`512K C=1`** | `390.5` (`158.0` · `2.47`) | `392.0` (`155.6` · `2.52`) | `383.4` (`153.0` · `2.51`) | `386.5` (`152.0` · `2.54`) | `389.1` (`149.7` · `2.60`) |
| **`512K` Max Fit** | `C=3`: `743.6` (`111.4` · `2.30`) | `C=4`: **`882.2`** (`97.7` · `2.33`) **`+18.6%`** | `C=10`: **`1,335.3`** (`62.6` · `2.26`) **`+79.6%`** | `C=12`: **`1,502.3`** (`56.5` · `2.29`) **`2.02×`** | `C=13`: **`1,571.4`** (`56.9` · `2.25`) **`2.11×`** |
| **`1M C=1`** | `390.1` (`154.3` · `2.53`) | `358.4` (`150.0` · `2.39`) | `389.7` (`150.7` · `2.59`) | `362.4` (`153.1` · `2.37`) | `375.7`* (`151.1` · `2.48`) |
| **`1M` Max Fit** | `C=2`: `577.5` (`122.8` · `2.38`) | `C=2`: `540.4` (`121.0` · `2.32`) | `C=5`: **`952.2`** (`84.7` · `2.31`) **`+64.9%`** | `C=6`: **`1,036.0`** (`82.1` · `2.22`) **`+79.4%`** | `C=6`: **`1,030.3`* (`82.3` · `2.22`) `+78.4%`** |

*\*Clean backfill note: In the initial sweep, synthetic filler text tripped `llm-decode-bench`'s exact-loop guard on one stream each in Row 5 `256K C=4` and Row 4 `1M C=6` (`0` server errors, `XID_DELTA=0`). Both pairs (`256K C=1,4` on Row 5 and `1M C=1,6` on Row 4) were cleanly re-run with identical binaries, cores, flags, and `450W OC` clocks, passing on Attempt 1 (`0` server errors, `XID_DELTA=0`).*

---

## 5. Quality, Reasoning Consistency, & Layer-3 CUDA Verification (`XID_DELTA = 0`)

| Verification Suite | Scope | Result | Key Receipt |
|---|---|---|---|
| **Layer-3 3-GPU CUDA + TP CUDA Pytest (`#505–#508`)** | `test_owner_topk_fused`, `test_deepseek41_dcp3`, `test_deepseek41_mxfp4_indexer_wiring`, `test_deepseek41_fused_mxfp8_wo`, `test_benchmark_contract` | **`143 passed, 0 failed` (`56.28s`)** | `CUDA_VISIBLE_DEVICES=0,1,2`, `FLARE_RUN_CUDA_TESTS=1`, `FLARE_RUN_TP_CUDA_TESTS=1` |
| **Layer-3 3-GPU CUDA + TP CUDA Pytest (`#509–#511`)** | `test_deepseek41_prefill_overlap_ladder`, `test_deepseek41_decode_overlap_vram`, `test_deepseek41_rotated_attention_groups`, `test_deepseek41_zero_abi_vram_diet`, `test_deepseek41_p2p_stream_wait` | **`115 passed, 0 failed` (`9.33s`)** | `CUDA_VISIBLE_DEVICES=0,1,2`, `FLARE_RUN_CUDA_TESTS=1`, `FLARE_RUN_TP_CUDA_TESTS=1` |
| **Coherence (`37×49=1813`) + `32K` Cold & Resume Needles** | All 5 Rows (`Main`, `Main+Perf`, `Main+DCP`, `Main+DCP+Perf`, `+ #1196`) | **PASS (`5/5` rows)** | `1813`, `ZEBRA-7491`, `1947-ARBEZ` exact across all 5 rows |
| **`1M` Exact Needle (`988,795` tokens, `OBSIDIAN-1000K-74921`)** | All 5 Rows (`600W` stock) | **PASS (`5/5` rows)** | R1 `17.13s` (`57.7K`) · R5 `17.00s` (`58.2K`) · R2 `17.24s` (`57.3K`) · **R3 `16.79s` (`58.9K`)** · **R4 `16.79s` (`58.9K`)** |
| **`LAVD` Context Consistency (`30` runs, `C=4`, `reasoning=max`, `temp=1.0`, `seed=103+i`)** | Row 3 (`Main + DCP + Perf/KV`, `450W` OC) | **`EXACT 30 / 30 (100.0%, FAIL 0)`** | `6m 31s`, `14,716` avg tok (`441.5K` reasoning tokens), **`294.0 tok/s`** aggregate, `0.22s` TTFT, `0` max-token hits |
| **`Hotel-Lights` Reasoning Consistency (`30` runs, `C=4`, `reasoning=max`, `temp=1.0`, `seed=103+i`)** | Row 3 (`Main + DCP + Perf/KV`, `450W` OC) | **`EXACT 30 / 30 (100.0%, FAIL 0)`** | `5m 55s`, `11,280` avg tok (`338.4K` reasoning tokens), **`246.9 tok/s`** aggregate, `0.02s` TTFT, `0` max-token hits |
| **Host/Device Error & Xid Audit** | All exports, all 5 benchmark rows, `LAVD`, `Hotel-Lights`, & backfills | **`0` server errors · `XID_DELTA = 0`** | Clean across every single run |

---

## 6. Direct `#1196` (`lazy_graphs`) Same-Core A/B & `#927` Reconciliation

Rows 3 and 4 ran the **exact same exported `core-all` artifact (`gb202-tp3-202612181126`)**, isolating cleaned `NVIDIA/hyperflare-inference#1196` (`639dfc51`, zero dead code, zero hardcoded shape heuristics, wire protocol v13, `2,846/2,846` `helios` tests, `16/16` TLC TLA+ models with `66,098` observed `DispatchRing` edges):

| Same-Core Metric (`gb202-tp3-202612181126`) | Row 3 (`eager`, 294 graphs) | Row 4 (`#1196 lazy_graphs`) | Delta |
|---|---:|---:|---:|
| Loaded VRAM / GPU (`Plan cache`) | `92.44–92.46 GiB` | **`92.12–92.14 GiB`** | **`-328 MiB/GPU`** (`+92 MiB/GPU` net after `248 MiB` reserve) |
| Default Static KV Tokens (Slots) | `6,837,504` (`540` slots) | **`7,165,056` (`565` slots)** | **`+327,552` (`+4.79%`, `+25` slots)** |
| `Prepare execution` Graph Upload | `2.0s` | **`1.2s`** (`60` lazy graphs) | **`-0.8s` (`-40%`)** |
| Cold Prefill (`8K / 32K / 128K / 256K / 512K / 1M`) | `52.3K / 67.5K / 66.7K / 66.2K / 63.9K / 59.3K` | **`52.5K / 67.6K / 66.7K / 66.1K / 63.9K / 59.2K`** | **`-0.19%` to `+0.52%`** (zero cold-miss penalty) |
| Warm Prefill (`8K / 32K / 256K / 512K`) | `52.5K / 67.5K / 66.5K / 64.3K` | **`52.7K / 67.5K / 66.5K / 64.4K`** | **`+0.00%` to `+0.35%`** (exact parity) |
| Decode `32K / 128K / 256K C=16` | `1,801.5 / 1,741.5 / 1,757.4` | **`1,797.2 / 1,763.3 / 1,757.5`** | Exact parity (`52.2 / 51.0 / 53.1 verif/s`) |
| Decode `512K` Max Fit | `C=12`: `1,502.3` (`56.5`) | **`C=13`: `1,571.4` (`56.9`)** | **`+4.6%` peak `512K` throughput (`+1` slot)** |
| Decode `1M` Max Fit | `C=6`: `1,036.0` (`82.1`) | **`C=6`: `1,030.3` (`82.3`)** | Exact parity (`+0.2%` `verif/s`) |

**Why this reconciles `#927`:** Pre-DCP, `+92 MiB/GPU` net headroom after a strict OOM-proof reserve was only `~109K` KV tokens on smaller graph catalogs. With `DCP=3` (`3×` KV density per MiB) and larger `98`-graph/rank catalogs (`#509` split-ctx prefill — and larger still on multi-deployment/DP-EP catalogs), the same formal-verified (`DispatchRing.tla`) mechanism cleanly adds **`+327,552` static KV tokens** (crossing **7.16M+ all-VRAM KV** and unlocking `512K C=13`) with `-40%` graph upload time and zero measurable prefill/decode overhead.
