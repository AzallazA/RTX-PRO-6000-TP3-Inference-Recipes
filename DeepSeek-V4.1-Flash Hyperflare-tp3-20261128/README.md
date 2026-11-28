# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261128.1 (Wave 15.2)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261125](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261125/README.md) (`gb202-tp3-202611251350`) and consolidates **Waves 8 through 15.2 (`.1` maintenance release)** across all three repositories — jumping **prefill from `27.7K` to `38.8K–40.4K tok/s` (+43–48% at 450 W, `40.1K` @ 256K)**, **C1 decode step down to `6.12–6.28 ms/g`** (`607–625 tok/s` avg / **`1,016–1,074 tok/s` MAX** in real-world coding), adding **zero-replication encoder attention (`-2.26 GiB/GPU`)**, **global cross-layer hot-expert allocation (`HOT=375` default / `HOT=355` 5.06M KV)**, **wide SAM copy-verify (`1x16,2x16,4x16`)**, **AMD Zen 4 `MONITORX`/`MWAITX` low-latency host waits**, **ELF-guarded SHA-256 `CUmodule` cubin deduplication**, **`io_uring` fixed-file Engram disk refill + `#566/#70` graph-driven disk lookahead prefetch**, the **v0.4.1 `DispatchRing` deadlock fix (`da752e07`) + `#568` prefix-cache eviction protection**, and (in **`.1` / Wave 15.2**) **all three SM120 PCIe/DSA deadlock & cluster-tuning PRs (`flashinfer #154`, `#155`, `#158`) + `hyperflare #572` hang diagnostics + 4-way forensic hardening**.

For the first time, this release also ships a **prebuilt Linux x86_64 `flare` tarball (`flare-linux-amd64.tgz`) + `SHA256SUMS.txt`** matching upstream NVIDIA Hyperflare's release packaging format.

- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.4.1-tp3-20261128.1](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.4.1-tp3-20261128.1) (`3b0f3d5b`, branch `tp3-20261128`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261128.1](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261128.1) (`16761645`) — or apply [tp3-patches/b12x-tp3-20261128.patch](tp3-patches/b12x-tp3-20261128.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261128.patch](tp3-patches/hyperflare-recipes-tp3-20261128.patch)

**Default package (`gb202-tp3-202611282136`) includes the WARMIND v1.1 steering sidecar** (`steering_scale=0` by default = unsteered model; `steering_scale` in `[0, 1]` runs inside the BRRR fused kernel at **`24 B` stack**; `STEERING_KEYS_FILE` optional).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL**, headless, `MAXC=16`, `PREFILL=7680`, `ROW_SHARD_PREFILL=1`, `ROW_SHARD_ATTENTION=1`, `ZERO_REP_ATTENTION=1`, `MOE_RESERVE_SMS=4`, `GLOBAL_HOT_BUDGET=1`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `--history-drafts`, `PREFIX_CACHE=12G`, `ENGRAM_RAM=1`, `STACK_LIMIT=48`).

### 1. Wave 15.2 (`HOT=375` Default, `.1`) vs Wave 15 (`HOT=355`, 5.06M KV) vs `2026-11-25` (450 W PL)

| Metric (450 W PL) | Wave 15.2 `HOT=375` (`2136`, `1200–2850 / +800`) | Wave 15 `HOT=355` (`0459`, stock clocks) | Last Published (`2026-11-25`) | Gain vs `2026-11-25` |
|---|---:|---:|---:|---:|
| **KV Cache Capacity** | **2.41M–2.43M tok** (`228–230` snaps) | **5,060,736 tok** (`478` snaps) | 5,883,648 tok (`556` snaps) | Choose `HOT=375` (speed) or `HOT=355` (5M KV) |
| **Resident Experts (L20–39)** | **7,500 / 7,680 (97.7%)** global | **7,100 / 7,680 (92.4%)** global | 7,100 / 7,680 uniform | Global cross-layer allocation cuts cold hits |
| **Max Kernel Stack / Prep** | **`32 B`** (`0.5s` prep, `4,059` deduped modules) | **`32 B`** (`0.5s` prep) | `32 B` (`0.6s` prep) | `256 MiB` deduped cubins (`42.6 MB` saved) |
| **Prefill 8K (`LDB`)** | **31,576 tok/s** (`0.26s`) | 30,560 tok/s (`0.27s`) | — | `prefill768` closes sub-3K cliff |
| **Prefill 32K (`LDB`)** | **38,528 tok/s** (`0.84s`) | 36,898 tok/s (`0.87s`) | 27,624 tok/s | **+39.5%** |
| **Prefill 64K (`LDB`)** | **40,406 tok/s** (`1.59s`) | 38,498 tok/s (`1.67s`) | 28,008–28,453 tok/s | **+42.0% to +44.3%** |
| **Prefill 128K (`LDB`)** | **38,793 tok/s** (`3.31s`, `40.9K` cool) | 37,590 tok/s (`3.42s`) | 27,129–27,688 tok/s | **+40.1% to +47.6%** (`13.6K/GPU`) |
| **Prefill 256K (`LDB`)** | **40,113 tok/s** (`6.40s`) | 38,211 tok/s (`6.72s`) | — | Sustained **>40K @ 256K context** |
| **Decode 32K `C1`** | **384.2 tok/s** (`159.0 v/s`, **`6.28 ms/g`**) | 390.9 tok/s (`155.7 v/s`) | 371.6 tok/s | **+3.4% to +8.6%** (`403.6` @ higher MTP `k`) |
| **Decode 128K `C1`** | **369.0 tok/s** (`163.2 v/s`, **`6.12 ms/g`**) | 374.8 tok/s (`161.7 v/s`) | 363.6 tok/s | **`-4.5%` step time** vs W15.1 (`395.3` @ higher `k`) |
| **Decode 32K `C4 / C6 / C8`** | **882.2 / 1,091.2 / 1,269.0 tok/s** | 864.6 / 1,070.5 / 1,274.9 tok/s | — / — / 1,242.5 tok/s | Up to **+2.1% to +2.6%** |
| **Decode 32K `C12 / C16`** | **1,530.0 / 1,700.3 tok/s** (`16.92 ms/g`) | 1,506.7 / 1,727.7 tok/s | — / 1,733.1 tok/s | Matches @ `PREFILL=7680` (`1,738` @ higher `k`) |
| **Decode 128K `C4 / C8 / C16`** | **877.6 / 1,205.3 / 1,699.1** (`12.48 / 16.98 ms/g`) | 856.1 / 1,197.7 / 1,701.7 | — / 1,231.0 / 1,686.4 | **`-4.6% / -5.3%` step time** via `#158` (`1,723` @ higher `k`) |
| **Real-World Coding (`tetristest.py`)** | **606.6–624.9 tok/s avg / 1,016–1,074 MAX** | 577.7 avg / 922.3 MAX | 613.2 avg / 768–789 MAX | **+35% peak burst** via `1x16,2x16,4x16` copy-verify |
| **4×2048 Greedy Coding (`temp=0`)** | **`6.620 ms/rd`** mean (`459–507 tok/s`) | `6.935 ms/rd` (`458.4 tok/s`) | — | **`-3.9%` faster step** vs W15.1 |
| **SAM Verbatim Copy-Draft (`C1 / C4`)** | — (`1,016–1,074` burst in Tetris) | **1,044 C1 short / 917 C1 long / 1,373 C4** | — | Lossless `4×16` (`P=64`) copy-verify |

### 2. Disk-Backed Engram Mode (`#566 + #70` Lookahead Prefetch + `#561` `io_uring`, `ENGRAM_RAM=0`)

Measured on `gb202-tp3-202611281539` with both Engram tables on NVMe (`450 W`, `+800 / 2850 MHz`):

| Disk Mode Configuration | 64K Prefill | 128K Prefill | 256K Prefill | Notes |
|---|---:|---:|---:|---|
| **Lookahead Prefetch ON** (`16 GiB` cache) | **40,292 tok/s** | **40,552 tok/s** | **39,422 tok/s** | `0` prefetch errors; `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`) |
| **Lookahead Prefetch OFF** (`--no-embedding-table-prefetch`, `16 GiB`) | 39,685 tok/s | 39,838 tok/s | 38,863 tok/s | ON is `+1.5–1.8%` faster even on warm NVMe |
| **Cold-Cache Verification (`4 GiB` cache)** | **39,300 tok/s** | **39,400 tok/s** | **38,400 tok/s** | `flare_engram_prefetch_rows_loaded_total = 1,448`, `0` errors |

### 3. Power Efficiency (`450 W/GPU` Sweet Spot)

At `450 W/GPU` (`~1,095–1,350 W` total GPU draw across 3 cards), Wave 15.1 TP3 delivers **`~0.37 tok/s/W`** at single-user `C1` decode, **`~0.55–0.58 tok/s/W`** on real-world coding (`tetristest.py`), **`~1.29 tok/s/W`** at `C16` decode, and **`~29.5 tok/s/W`** on sustained `64K–256K` prefill.

---

## What Changed Since `2026-11-25` (Waves 8 → 15.1)

### 1. Prefill Leap: `27.7K → 40.9K tok/s` (+43–48% at 450 W)
- **Full 64-Head Row-Sharded Encoder Attention (`ROW_SHARD_ATTENTION=1`) + `PREFILL=7680`:** Scales row-sharded encoder prefill from `3840` to **`7680`** with ladder `128,256,512,768,1536,3072,4608,6144,7680` (`prefill768` closes the sub-3K prefill cliff), `H24_PREFILL=1` one-launch 24-head prefill MLA with streaming `.cs` Q/O, and split sequential `ScratchPool` materialization so `PREFILL=7680` fits comfortably inside 96 GB GPUs.
- **Zero-Replication Encoder Attention (`ZERO_REP_ATTENTION=1`) + `MOE_RESERVE_SMS=4`:** Eliminates full replicated MXFP8 copies of encoder `wq_b`/`wo_a`/`wo_b` across layers `0–19`, keeping only `5 KiB` of FP32 `attn_sink` resident and streaming weight AllGathers in a 2-window overlapped schedule beside MoE execution with `_flare_instantiation_flags=9` high-priority streams and `4` reserved SMs (`MOE_RESERVE_SMS=4`). Reclaims **`~2.26 GiB/GPU`** while keeping full `40K tok/s` prefill speed.
- **Inline CSF Scales for `M64/M128 N128` `w4a8_mx` (`b12x`):** Eliminates separate CSF scale expansion on encoder prefill GEMMs and adds configurable dynamic `reserve_sms`.

### 2. Decode, Copy-Verify, and Expert-Residency Wins
- **Global Cross-Layer Hot-Expert Allocation (`GLOBAL_HOT_BUDGET=1`):** Allocates `20 × HOT` VRAM-resident expert slots across parked layers `20–39` globally by normalized route frequency (`1 <= hot_l <= 384`) instead of a flat per-layer count. Combined with **`ZERO_REP_ATTENTION=1`** VRAM savings, the default build raises residency to **`HOT=375`** (`7,500 / 7,680` = **97.7% of parked decoder experts in VRAM**, `2.43M` KV tokens), while **`HOT=355`** offers **`5.06M` KV tokens** (`478` snaps).
- **Compact Wide SAM Copy-Verify (`--history-drafts`, `COPY_VERIFY=1x16,2x16,4x16`):** Async background Suffix-Automaton (SAM) prompt/history copy-drafting without bumping `request.epoch`, paired with width-matched sampling AllGathers and fixed `#540` scheduler accounting (`age refresh`, `Pareto pruning`, `copy isolation`, `debt cap`), pushing real-world coding peak speeds past **`1,034–1,074 tok/s`**.
- **Lossless Decode Kernel & BRRR Upgrades:**
  - `b12x` PR `#148` two-hop RSAG fused Lamport mHC all-reduce (`M <= 128`) + PR `#149` lossless decode GEMM/WO/KV-RoPE/compact MoE opts + `B12X_PCIE_ONESHOT_NANOSLEEP_NS=0` + lazy `PCIeTwoShotBF16` allocation + shared per-device split-K `tc_scratch` + `64 KiB` one-shot rank data buffer + `PR #37/#63/#67` determinism/NaN/memo fixes.
  - Tuned BRRR compile-time knobs (`BRRR_R1_M_THRESH=17`, `BRRR_PARKED_HOT_R1P=2`, `BRRR_SPIN_NS=32`), adaptive draft `r1_parts`, consolidated `CoreStorage` scratch, `H24DecodeKernel` cold I-cache `.text` shrink, and dense multi-query MXFP4 request-mapping gated to `P >= 16` (Layer 20 at `P >= 2`).

### 3. Upstream Hyperflare Runtime & Storage Ports (`v0.4.1-tp3-20261128.1`)
- **`v0.4.1` `da752e07` (`DispatchRing` Deadlock Fix):** Commit-before-launch ordering fix and stronger TP verification, preserving AMD Zen 4 `MONITORX`/`MWAITX` (`host_wait` & Engram) and `cleared_pages`.
- **`#568` (`5deacda9`):** Age-discounted marginal gain eviction protection for optional `Endpoint` prefix-cache checkpoints (preserved on `Cut` in `.1`).
- **`#566` (`7745deea`) + `hyperflare-recipes#70` (`4a5346e`):** Graph-driven advisory lookahead prefetch for disk-backed Engram tables, preserving `#561` continuous `io_uring` fixed-file (`COOP_TASKRUN`) disk lane refill.
- **Additional Upstream Ports:** `#542` lock-free `DispatchRing` + `PreparedAllToAll`, `#556` TLA+ `DispatchRing` fixes, `#504`/`#523`–`#527` pure-CUDA GPU/CPU lossless KV prefix-cache compression (`Latent576` page-split), `#539` Engram FD lease preflight & compact rank-local staging, `#540` scheduler cost model + 4 bug fixes, `#546` collective prep deadlock detector, `#559` deferred cyclic GC after capture retirement, `#484` `state_transfer._copy_rows` `gridDim.y` stride fix, and **ELF-guarded SHA-256 `CUmodule` cubin deduplication** at export (`6,954` kernels in `4,059` modules, `256.39 MiB` cubins).

### 4. What Changed in `.1` (Wave 15.2 Maintenance & SM120 Deadlock Fix Release)
- **`local-inference-lab/flashinfer#154`:** Enforces SM120 SASS/PTX `[epoch]` read-before-advance ordering across all entry-advancing PCIe graph collectives (`bar.red.and.pred` + `atom.release.gpu` + final-CTA `fence.acquire.gpu`), preserving dedicated `_LAMPORT_GRAPH_EPOCH_OFFSET` isolation.
- **`local-inference-lab/flashinfer#155`:** Fixes intra-CTA WAR barrier deadlocks & SMEM scalar aliasing in partitioned MXFP4 DSA indexers (`MultiQueryFusedMXFP4` / `MultiQueryHierarchicalMXFP4` / `HierarchicalFusedMXFP4`, cache v6) — eliminates ~90K-context & high-concurrency hangs (verified with 4× concurrent `95K`-ctx multi-query NIAH in `10.2s`).
- **`local-inference-lab/flashinfer#158`:** Fixes `192 > 188` SM co-residency oversubscription in `ClusterMhcAllReducePostYNorm` at `B6_W8` (`M=48`) + `4/1` cluster tuning (`cs=4` for `1..4`, `cs=1` for `5..128`) and `M >= 2` 2-hop RSAG cutoff — cutting `128K C8/C16` step latency by **`4.6%–5.3%`** on TP3.
- **`NVIDIA/hyperflare-inference#572`:** Includes graph kind/capacity and `ranks_done`/`ranks_pending` on 120s TP completion deadline errors.
- **4-Way Forensic Hardening (`flare-core`, `flashinfer`, `hyperflare-recipes`):** `io_uring` lane poisoning (`InFlightPoisonGuard`) + multi-lane `WarmAccumulator` gating + unregistered-buffer fallbacks; `ThreadedExecutor` peer startup drain + shared close deadline; AMD/Hygon `mwaitx` vendor guard + serialized `tsc_ticks_per_us()`; GPU batched GKV1 decode continuation past `Literal` pages; typed HTTP `AdmissionError` wire codes (`invalid_image`, `context_length_exceeded`) + `x-request-id` + constant-time bearer auth + `413` vs `400` body-limit split + subnormal `steering_scale` rejection; ELF section-header guard on cubin dedup; `ScratchPool` `try/finally` unwind; 4-slot `_WOA_FLAGS_CACHE` stream isolation; cross-rank lazy twoshot reclaim consensus; `#70` `shared_token_map` (`-16–32 MiB/GPU`).

---

## Qualification Summary

All lossless correctness, long-context, concurrent multi-query, HTTP hardening, disk-lookahead, vision, steering, and thermal soak gates **PASSED** on **`gb202-tp3-202611282136`** (`v0.4.1-tp3-20261128.1` binary SHA-256 `32aa83771293...`; see [qualification/SUMMARY.md](qualification/SUMMARY.md)):

- **Rust & Python Unit Suites (`flare-core` + `flashinfer` + `hyperflare-recipes`):** **PASS** — `2,716+` Rust tests + `128/128` `execution::` + `317` Ignition pytest + `717` `b12x` CPU pytest + `1,058+` recipes pytest (`0` failed).
- **Greedy Corruption Check (`verify_fix.py 10`):** **PASS** — **`0` TRUE corruptions** pre-soak (`1,516` tok) and post-soak (`1,656` tok after `427s` 450W soak).
- **Prefill vs Decode Consistency (`consistency.py 48 4`):** **PASS** — **`0` miss** both `--no-history-drafts` (`top-1 0.984`, med `0.0042`, `max 0.5210`) and `--history-drafts` (`top-1 0.958`, med `0.0050`).
- **6-Case Long-Context NIAH (up to `270K`) & 4× Concurrent `95K` Multi-Query (`#154/#155/#158`):** **PASS** — **`6/6` verbatim** (`1.8K` – `253K`) + **`4/4` concurrent `95K`-ctx multi-query NIAH PASS in `10.2s`**.
- **Images / Vision Smoke (`5` cases) & WARMIND v1.1 Steering:** **PASS** — **`5/5`** (`Red`, `Blue`, `Circle`, `Square`, `stripes`); `scale=0` vs `scale=1` verified.
- **HTTP Hardening Checks (`3/3`):** **PASS** — corrupt PNG (`400 invalid_image`), subnormal `steering_scale` (`400 invalid_request`), over-context `max_tokens=1,100,000` (`400 context_length_exceeded`), all returning `x-request-id`.
- **Disk Multi-Lane Lookahead Prefetch (`#566 + #70`, `4 GiB` cache, `2` workers):** **PASS** — `528` rows prefetched, `0` errors, ON faster than OFF across `64K/128K/256K`, `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`).
- **GPU Thermal, Clock & Idle Cooldown Soak (`450 W`, `1200–2850 MHz`, `+800 / +6000`):** **PASS** — **`0` Xids** across `65s` GPU-0 idle + `65s` all-3-GPU idle (`P5`, `16.5–17.5 W`) + `427s` sustained 450W heat-soak (`0.0%` SW/HW thermal throttle) + `30s` `P0 → P3 → P5` cooldown.
- **Clean-Checkout Patch & Packaging Hygiene:** **PASS** — `hyperflare-recipes-tp3-20261128.patch` & `b12x-tp3-20261128.patch` pass `git apply --check` on fresh upstream `39c157a4` & `0d48af53`; `flare-linux-amd64.tgz` built via upstream `packaging/archive.py` and verified.

---

## Troubleshooting & Host Notes

- **`HOT=375` vs `HOT=355` & `TUNING_MARGIN_MIB=384`:** `HOT=375` (`2.41M–2.43M` KV tokens) is the speed default (`~1.14 GiB` free before tuning). Pass **`TUNING_MARGIN_MIB=384`** when exporting `HOT=375` (and warm a cold tuning cache first with `HOT=300 FLARE_EXPORT_TUNE_ONLY=1`; see [EXPORT.md](EXPORT.md)). If you want **`5.06M` KV tokens** (`478` shared snapshots), export with `HOT=355`.
- **`PREFILL=7680` on TP3:** Row-sharded encoder prefill requires `(PREFILL / 2 / world_size) % 128 == 0` → multiples of `768` on TP3 (`7680` = `10 × 768`). `export.sh` automatically captures the `128,256,512,768,1536,3072,4608,6144,7680` ladder with `ROW_SHARD_ATTENTION=1` and `ZERO_REP_ATTENTION=1`.
- **Optional 450 W Pseudo-Undervolt (`nvoc`) — Important Blackwell `P8` `Xid 62` Note:**
  - On Blackwell (`RTX PRO 6000`), large positive `+o` offsets (`+650`/`+800`) shift the entire V/F curve upward (`~175 MHz` idle floor → `~975 MHz`). Leaving `-c 210,2850` allows idle cards to drop into `P8` below the shifted floor, which can trigger a deterministic GSP/PMU halt (`Xid 62`) seconds after idling or booting.
  - **Safe two-step workaround (`0` Xids across idle, load, and `P0 → P5` cooldown):** raise the minimum clock to **`1200 MHz`** *before* applying `+800`:
    ```bash
    nvoc -d all -c 1200,2850
    sleep 1
    nvoc -d all -c 1200,2850 -o 800 -m 6000
    ```
    Holding `min=1200 MHz` parks idle cards cleanly in **`P5`** (`1192–1200 MHz`, `810 MHz` mem) at just **`~16.5–17.5 W`** (essentially identical to `P8`) while lifting sustained 450 W clocks (`+100–250 MHz`) and capping peak boost at `2850 MHz`. Do **not** lock `-lmc` under a `450 W` PL, and avoid querying `nvidia-smi -q -d SUPPORTED_CLOCKS` while large offsets are active.
  - *Systemd boot-ordering tip:* Use `After=nvidia-persistenced.service nvidia-pl.service` (NOT `After=multi-user.target` while also `WantedBy=multi-user.target`) and keep the two-step `ExecStart` sequence (`-c 1200,2850`, `sleep 1`, `-c 1200,2850 -o 800 -m 6000`).
- **AMD Zen 4 `MONITORX`/`MWAITX`:** Detected automatically via CPUID on Zen 4/5 hosts (`[flare] engram request wait: MWAITX`, `[flare] frame completion wait: MWAITX`), cutting spin-wait heat and jitter with no configuration required.
- **Disk Mode (`ENGRAM_RAM=0` or `ENGRAM_RAM=layer1`):** `serve.sh` leaves `FLARE_ENGRAM_READ_AHEAD` unset by default so upstream `#566 + #70` graph-driven advisory lookahead prefetch runs automatically. Set `ENGRAM_PREFETCH=0` to pass `--no-embedding-table-prefetch`, or `READ_AHEAD=1` to use the legacy CPU pre-chunk reader instead.
- **PCIe `RO=0` vs `RO=1` (Zen 5 Note — upstream `#25`):** Recommended on Zen 4 (`iommu=off`, x16): `NVreg_EnablePCIERelaxedOrderingMode=1` + `MRRS=4096 B`. On Zen 5 with `iommu=pt` or mixed x4/x16 links, use `iommu=off` or `NVreg_EnablePCIERelaxedOrderingMode=0`.
- **Linux Kernels `< 6.7` (`#481`):** Keep `FAST=1` (`FLARE_ENGRAM_PRIVATE_TABLES=1`) so anonymous `MAP_PRIVATE` avoids the Linux `< 6.7` `F_SEAL_WRITE` + `MAP_SHARED` `EPERM` bug.
- **Older `nvcc` (`STACK_LIMIT`):** Default `STACK_LIMIT=48` fits this build (`largest kernel stack 32 B`). Set `STACK_LIMIT=64` (or `STACK_LIMIT=""`) if an older toolkit emits larger stack frames.

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party license notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND v1.1 steering sidecar:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`).
- **Credits:** NVIDIA Hyperflare & FlashInfer/b12x teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `lil-bench`, `llm-inference-bench`, `tool-eval-bench`); upstream contributors for `#23`/`#27`/`#46`/`#47`/`#49`/`#50`/`#70`, `#37`/`#63`/`#67`/`#138`–`#140`/`#147`–`#149`, and `#484`/`#504`/`#520`/`#523`–`#527`/`#539`/`#540`/`#542`/`#546`/`#556`/`#559`/`#561`/`#566`/`#568`/`da752e07`; Fraser Price for BRRR; jcartu for steering & WARMIND v1.1; DeepSeek for DeepSeek-V4.1-Flash-1017.
