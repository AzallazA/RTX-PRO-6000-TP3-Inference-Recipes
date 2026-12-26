# Paper 2: HyperTier + Pure-F2 — Lossless Tiered MoE Offloading on 2× 96 GB Blackwell GPUs

> **Scope:** Lossless `0-ULP` `TP=2, DCP=2, C=16` tiered MoE serving (`DeepSeek-V4.1-Flash-1214`) on `2× RTX PRO 6000 Blackwell` (`192 GB` VRAM) + `102 GiB` DDR5-6000 host RAM pool, built cleanly on top of Pure-F2 (`3.80 bpw`).
> **Release Guide:** [README.md](README.md) · **Build & Export:** [EXPORT_TP2.md](EXPORT_TP2.md) · **Companion Paper:** [PAPER_PURE_F2.md](PAPER_PURE_F2.md)

---

## 1. Abstract

Running `DeepSeek-V4.1-Flash-1214` (`40` layers × `384` routed experts, `MXFP4`) on **two 96 GB GPUs (`192 GB` total VRAM)** hits an unavoidable capacity wall: even after Pure-F2 `3.80 bpw` compression, all `30,720` routed expert shards occupy **`242.55 GiB`** (`245.74 GiB` including `4 KiB`-aligned slab framing and standalone CSF v2a scales)—exceeding `192 GB` VRAM by more than `50 GiB` before reserving KV cache, CUDA graphs, or workspace scratch. Existing `TP=2` solutions either apply lossy `2.50 bpw` re-quantization (e.g., TrellisMX at `KL = 0.0332`) to squeeze into VRAM, or offload uncompressed weights through non-persistent kernels at `~125–350 tok/s` decode and `~6.5–8.9K tok/s` prefill.

We present **HyperTier + Pure-F2**, a lossless tiered MoE architecture extending Hyperflare's `tiered_moe` + `AsyncTransfer` runtime with six technical mechanisms: (1) self-contained `4 KiB`-aligned **`F2SLAB01`** single-expert slabs (`8.191 MiB` fixed slot stride on TP=2), (2) a 64-byte **`ExpertSlotDescriptor`** ABI integrated directly into the SM120a persistent decode megakernel (`_w4a8_layer.py`) and prefill (`w4a8_f2_prefill.py`), (3) **100% graph-invariant** slot-table addressing enabling **`4M`–`16M` KV auto-sizing at boot with zero re-export/recompile**, (4) **`Immediate-#1` + `64 MiB`** demand-only PCIe H2D batching, (5) a single-H2D-stream demand wave scheduler backed by a **10-state, 64-bit generation/epoch slot FSM**, and (6) **S3-FIFO** residency management protected by an **`ExecutionKind` prefill firewall** and accepted-MTP filtering.

On `2× RTX PRO 6000 Blackwell` (`DDR5-6000 EXPO`, `102 GiB` host RAM pool, `24G` disk-Engram row cache, **0 NVMe MoE misses** across `4M`–`16M` KV), HyperTier + Pure-F2 reaches **`208.8 tok/s`** sustained `C=1` (`224.8` coding peak), **`730.5 tok/s`** sustained `C=16` (`901.2 tok/s` burst `C=16`, **`+109%` to `+115%`** vs. baseline TP=2 offloading), **`16.9K tok/s`** `128K` cold prefill (`~2.0×`), and **`251.1 tok/s`** avg / **`377.9 tok/s`** peak on `43K`-token Tetris app generation on a warm S3-FIFO pool. Crucially, quality stays **100% lossless**: **`70/70` (`100.0%`)** coherence (`estonia 30/30`, `hotel-lights 30/30`, `lavd 10/10`) and **`ood15 KL = 0.00957`** (`Top-5 = 100.00%`, PPL `4.011` vs. `4.067` ref)—matching TP=3 Pure-F2 (`0.00923`) and **`3.5×` lower KL** than lossy `2.50 bpw` TrellisMX (`0.0332`).

---

## 2. Exact `TP=2` Capacity Accounting & Host-RAM Physics

Every byte of the `TP=2` (`I_local = 2,304 / 2 = 1,152`, `H = 5,120`, `top_k = 6` target / `top_k = 3` draft) storage budget was measured directly across all `30,720` target shards and `768` DSpark draft shards of `DeepSeek-V4.1-Flash-1214`:

| Component | Exact Measured Footprint (`TP=2`) | Placement Policy |
|---|---:|---|
| Target Pure-F2 weight rate (`30,720` shards) | **`3.79665 bpw`** (`3.83285 bpw` complete `4 KiB` slab) | Tiered VRAM + pinned DDR5 RAM |
| Target `F2SLAB01` slab size (min / mean / **max**) | `8.047` / `8.085` / **`8.191 MiB`** (`8,589,312 B`) | Fixed target slot stride = `8,589,312 B` (`2,097 × 4 KiB`) |
| Total target routed extents (`2` ranks, `384/384`) | **`245.74 GiB`** (`122.87 GiB/rank` framed) | `59.6%–63.6%` in VRAM + `102 GiB` in DDR5 (**`100%` VRAM+RAM, `0` NVMe misses**) |
| DSpark draft Pure-F2 (`3L × 128E`, `I_local = 1,152`) | **`3.068 GiB/rank`** (max slab `8,630,272 B`) | **100% permanently resident in VRAM** (dedicated allocation) |
| Non-routed resident model tensors (attn, shared, norm, lm_head) | `8.661 GiB/rank` (`14.11 GiB/rank` total static loaded) | **100% permanently resident in VRAM** |
| `DCP=2` Static KV (`256` global tok/page) | `445 B/global tok/rank` (`6.7 GiB` total @ `8M` KV) | Boot-selectable **`4M / 8M / 12M / 16M` KV** |

### Why `--pool-ram 102G --embedding-table-storage disk --embedding-table-cache-size 24G` Matters on a `251 GiB` Host

On a `251 GiB` DDR5 host, keeping the full `188.8 GiB` Engram embedding table in RAM leaves insufficient headroom for `~90–102 GiB` of cold expert slabs and causes severe Linux page-cache pressure (`systemd-oomd` kills). Moving Engram to NVMe disk with a **`24 GiB` hot-row RAM cache** alongside **`--pool-ram 102G`** and `--prefix-cache-memory 12G` keeps total host RSS well under `150 GiB` (~`100+ GiB` free headroom, zero swap/OOM) while guaranteeing **`146.5–156.4 GiB` VRAM + `102.0 GiB` RAM = `248.5–258.4 GiB > 245.74 GiB`**—meaning **100% of all `384` routed experts remain in VRAM + DDR5 RAM with zero NVMe expert misses** across the entire `4M`–`16M` KV range.

---

## 3. How HyperTier Differs Technically From Stock Upstream Offloading

Hyperflare's upstream runtime already provides GPU-driven tiered MoE scaffolding (`tiered_moe`, `AsyncTransfer`, `DEVICE_POOL`, `ExternalExtentTable`). HyperTier builds directly on that foundation rather than duplicating it, introducing six architectural differences:

| Dimension | Stock Upstream Offloading (`tiered_moe` + `AsyncTransfer`) | HyperTier + Pure-F2 (`TP=2`) |
|---|---|---|
| **Weight format in pool** | Raw fixed-layout MXFP4 (`8.85 MiB`/expert) or lossy TrellisMX slabs (`KL = 0.0332`) | **Lossless variable-size Pure-F2** packed into fixed-stride `8.191 MiB` `4 KiB`-aligned **`F2SLAB01`** slabs with standalone 1-expert CSF v2a scales (`csf_index = 0, csf_count = 1`) |
| **GPU addressing ABI** | Direct fixed-stride slab base offsets | **64-byte `ExpertSlotDescriptor` ABI** (`w13`, `w2`, `w13_strip_dir`, `w2_strip_dir`, `csf13`, `csf2`, 64-bit `slot_generation`, `tier`, `format`) published on-GPU from a small resident `f2_slab_offsets[L, E, 6]` table (zero PCIe header readbacks; avoids `> 2 GiB` signed-32-bit `W13` offset overflow at `I_local = 1,152`) |
| **Decode & prefill kernels** | Non-persistent / materialized offload paths or TrellisMX tiered kernels | **Direct `use_slot_table` specialization inside `#734` SM120a persistent decode (`_w4a8_layer.py`) & `w4a8_f2_prefill.py`** with coherent global loads (never `.nc` on mutable transient slots) after acquire-ordering on completion cookies, plus `0-ULP` FP32 reduction |
| **KV / residency flexibility** | Pool geometry coupled to export sizing | **100% graph-invariant slot tables** (`119/119` CUDA graphs, compile keys, and kernel signatures independent of `K_res`), enabling boot-time **`4M → 16M` KV auto-sizing** with zero re-export or recapture |
| **H2D transfer batching** | Crate-wide `16 MiB` (`BATCH_BYTES`) batches | **`Immediate-#1` singleton launch** for the first cold expert in a wave + **`64 MiB` demand-only tail bursts** (`DEMAND_BATCH_BYTES = 64 MiB`, up to 7 slabs/batch), while background `Prefetch`/`Warm` keep `16 MiB` |
| **Eviction & prefill isolation** | Standard recency/demand caching vulnerable to prefill thrashing | **S3-FIFO** (`10%` probationary queue, ghost-hit admission, `<= 4` logical promotions/round) + **`ExecutionKind` prefill firewall** + segregated `[L, E]` decode/prefill histograms (`60 KiB` each) + **accepted-MTP filtering** |
| **DMA & slot safety** | Ring completion slots + epoch cancel | **Single-H2D-stream demand wave scheduler** (`demand_wave.rs`, preventing SM120 copy-engine deadlocks; zero fresh background H2D during active demand) + **10-state, 64-bit generation/epoch FSM** (`slots.rs`, `transfer_cookie.rs`) with explicit `CancelPending` drain |

### Key Design Details

1. **Zero-Re-Export Graph Invariance:** Because CUDA graphs read experts through fixed-shape descriptor tables and overlays (`directory_banks[2][40][384]` + `slot_overlay[384]`), changing `--kv-cache-limit` at boot only adjusts how many experts fill `DEVICE_POOL` before the first request—zero export, zero inductor compile, zero graph recapture.
2. **AOT `rq_lut` Capture Compatibility:** During `aot_autograd` / `_FirstInvocationContext` graph capture (`_storage_region` slicing), the prevalidated F2 `R/Q` lookup table can present `_version in {0, 1}` on unmutated views; validating original-tensor liveness, non-mutation, and storage containment inside `resolve_prevalidated_f2_rq_lut` enables clean capture of all `119/119` CUDA graphs.
3. **Odd `k_slices_fc2 = 9` Specialization (`I_local = 1,152`):** At `TP=2`, FC2's local reduction dimension (`1,152 / 128 = 9` chunks) is odd, unlike `TP=3` (`768 / 128 = 6`). Both `_w4a8_layer.py` (2-way split-K with 5 chunks on partition 0 and 4 on partition 1, masking chunk 8 cleanly) and `w4a8_f2_phase2.py` were specialized and verified bit-exact for `I_local = 1,152`.
4. **Symmetric Logical Residency Across Ranks:** Both TP=2 ranks maintain identical logical hot sets via double-buffered epoch commits using rank-local physical slot IDs, requiring **zero extra per-step TP collectives**.
5. **Pluggable Multi-Format Policy (`AdaptiveHybridAllocator`):** Although this release runs pure `F2Radix4` slabs, the Rust residency policy and `ExpertSlotDescriptor::format` field already support mixed-representation Lagrangian VRAM allocation (`R1Presplit` / `F2Radix4` / `C1B3Csf4` / `HostOnly`) on the same ABI.

---

## 4. Measured TP=2 Results (Post-EXPO `DDR5-6000`, `gb202-tp2-202612252024`)

![TP=2 HyperTier Pure-F2](figures/ds41_tp2_hypertier_pure_f2_speeds.png)

### 4.1 Zero-Re-Export Boot-Time KV Auto-Sizing Sweep (One Exported Core)

All four KV capacities booted from the exact same core (`gb202-tp2-202612252024`, `119/119` CUDA graphs, `--pool-ram 102G --embedding-table-storage disk --embedding-table-cache-size 24G`) with zero re-export, zero recompile, zero swap/OOM, and zero NVMe misses:

| `--kv-cache-limit` | KV VRAM / Slots | VRAM Expert Pool (`DEVICE_POOL`) | RAM Expert Pool | Combined Pool vs. `245.74 GiB` Extents | Boot Time & Smoke |
|---:|---:|---:|---:|---:|---|
| **`4,000,000`** | `3.4 GiB` (`474` slots) | `156.41 GiB` (`63.6%` in GDDR7) | `102.00 GiB` | `258.4 GiB` (`100%` VRAM+RAM, `0` NVMe) | `57.2 s` · PASS |
| **`8,000,000` (Default)** | `6.7 GiB` (`947` slots) | `153.10 GiB` (`62.3%` in GDDR7) | `102.00 GiB` | `255.1 GiB` (`100%` VRAM+RAM, `0` NVMe) | `57.4 s` · PASS |
| **`12,000,000`** | `10.1 GiB` (`1,419` slots) | `149.78 GiB` (`61.0%` in GDDR7) | `102.00 GiB` | `251.8 GiB` (`100%` VRAM+RAM, `0` NVMe) | `57.3 s` · PASS |
| **`16,000,000`** | `13.4 GiB` (`1,894` slots) | `146.46 GiB` (`59.6%` in GDDR7) | `102.00 GiB` | `248.5 GiB` (`100%` VRAM+RAM, `0` NVMe) | `56.9 s` · PASS |

### 4.2 Decode, Burst, Coding Peak, Tetris & Cold Prefill (`8M` KV, `600W` Stock vs. OC)

| Benchmark (`8M` KV, MTP `d = 5`) | Baseline TP=2 Offload (W47) | `600W · Stock 0/0` | `600W · OC (1200–2850, +900/+6000)` | Gain vs. Baseline |
|---|---:|---:|---:|---:|
| **Sustained `C=1` (`LDB 32K`)** | `125–128 tok/s` | `194.5 tok/s` (`92.5 v/s`, `2.10` acc) | **`208.8 tok/s`** (`86.3 v/s`, `2.42` acc) | **`+65%` (`1.65×`)** |
| **Coding Peak `C=1` (3 runs, `0` CJK)** | `~130 tok/s` | **`210.7` med / `224.8` max** | `209.9` mean / `216.7` max | **`+70%`** |
| **Sustained `C=4` (`Burst C=4`)** | `212–224 tok/s` | `412.0 tok/s` (`451.1` burst) | **`412.3 tok/s` (`476.6` burst)** | **`+89%` (`1.89×`)** |
| **Sustained `C=8` (`Burst C=8`)** | `248–279 tok/s` | `550.7 tok/s` (`601.6` burst) | **`554.3 tok/s` (`773.2` burst)** | **`+110%` (`2.10×`)** |
| **Sustained `C=16` (`Burst C=16`)** | `330–350 tok/s` | **`730.5 tok/s`** (`833.7` burst) | `709.2 tok/s` (**`901.2` burst**) | **`+109–115%` (`2.1×`)** |
| **`tetristest.py` × 3 (~43K tok)** | — | **`251.1` avg (`MAX 377.9`)** *(warm S3-FIFO)* | `212.2` avg (`MAX 285.8`) *(cold boot)* | **`+18%` S3-FIFO warm gain** |
| **Cold Prefill `8K` (Server / TTFT)** | `6.5–8.9K` | `9.7K` (`0.85 s`) | **`9.8K` (`0.84 s`)** | `~1.5×` |
| **Cold Prefill `32K` (Server / TTFT)** | `6.5–8.9K` | `15.0K` (`2.19 s`) | **`15.5K` (`2.12 s`)** | `~1.8×` |
| **Cold Prefill `64K` (Server / TTFT)** | `6.5–8.9K` | `16.0K` (`4.11 s`) | **`16.5K` (`3.98 s`)** | `~1.9×` |
| **Cold Prefill `128K` (Server / TTFT)** | `6.5–8.9K` | `16.2K` (`8.09 s`) | **`16.9K` (`7.75 s`)** | **`~2.0×`** |
| **Active GPU Power / Peak / Max Temp** | — | `405W` avg / `522W` peak / `71°C` | **`322W` avg / `421W` peak / `62°C`** | **`-83W` (`-9°C`)** |

**Warm S3-FIFO vs. Cold-Boot Observation on `tetristest.py`:** Stock `600W` Tetris ran immediately after the `LDB` + `KLD` + `70`-run coherence suite (with HyperTier's S3-FIFO VRAM pool warmed on coding/reasoning experts), averaging **`251.1 tok/s`** and peaking at **`377.9 tok/s`** (`422W` avg / `73°C`). OC `600W` Tetris ran straight off a fresh cold server boot with zero warm-up requests, averaging **`212.2 tok/s`** and peaking at **`285.8 tok/s`** while drawing `320W` avg / `62°C` (`-102W` cooler).

---

## 5. Lossless Fidelity (`--suite lil` KLD) & `70/70` Coherence Verification

Evaluated across **`4,416` probes** (`--suite lil`) against the **TP=3 Stock MXFP4 Control reference** (cross-topology TP=2 vs. TP=3 comparison):

| Suite / Domain | TP=3 Stock Control *(Self-Noise)* | TP=3 Pure-F2 (All-VRAM) | TP=2 HyperTier Pure-F2 (`8M` KV) | Lossy TrellisMX `2.50 bpw` (Published) |
|---|---:|---:|---:|---:|
| **`ood15` (960 pos, 4 domains)** | `KL 0.00963` (`Top-1 95.73%`, `Top-5 100.00%`) | `KL 0.00923` (`Top-1 95.42%`, `Top-5 100.00%`) | **`KL 0.00957` (`Top-1 95.83%`, `Top-5 100.00%`)** | `KL 0.0332` (`3.5×` worse) |
| `ood15` PPL (Ref `4.067`) | `4.035` | `4.034` | **`4.011`** | — |
| `code_python` / `code_rust` | `0.00445` / `0.00704` | `0.00081` / `0.00715` | `0.00498` (`99.48%`) / `0.00644` (`97.27%`) | — |
| `prose_docs` / `prose_paper` | `0.01204` / `0.01371` | `0.01256` / `0.01430` | `0.01197` (`93.75%`) / `0.01373` (`93.75%`) | — |
| `zf_2k_s16` (`2,048` pos) | `KL 0.06884` (`Top-1 89.31%`, `Top-5 98.54%`) | `KL 0.08281` (`Top-1 89.21%`) | **`KL 0.08492` (`Top-1 89.45%`, `Top-5 98.39%`)** | — |
| `zf_8k_s64` (`1,024` pos) | `KL 0.18001` (`Top-1 79.59%`, `Top-5 93.75%`) | `KL 0.17452` (`Top-1 81.84%`) | **`KL 0.16415` (`Top-1 81.84%`, `Top-5 94.24%`)** | — |
| `2k_decode1_exact` / `8k_decode1_exact` | `0.10131` / `0.17850` | `0.10415` / `0.23262` | `0.12414` / `0.19890` | — |

### Multi-Turn Long-Context Coherence Soak (`seed = 42`, `XID_DELTA = 0`)

| Profile | Workload | Concurrency | Score | Avg Completion / TTFT |
|---|---|---:|---:|---|
| **`estonia`** | `134K`-token 6-hop cross-reference chain (`707K` chars) | `C=16` | **`30 / 30` (`100.0%` PASS)** | `910` tok avg · `0.24 s` TTFT (`12.4K` scout) |
| **`hotel-lights`** | Multi-step state tracking + reset rule (`expected = 48`) | `C=16` | **`30 / 30` (`100.0%` EXACT)** | `7,430` tok avg · `0.20 s` TTFT |
| **`lavd`** | `48K`-char structured ledger error repair (`expected = 72, 46`) | `C=10` | **`10 / 10` (`100.0%` EXACT)** | `9,372` tok avg · `12.21 s` TTFT |
| **Combined Soak** | `70` concurrent multi-turn reasoning runs | `C=10–16` | **`70 / 70` (`100.0%`, `0` trunc, `0` CJK)** | **`XID_DELTA = 0`** |

---

## 6. Physics Boundaries & Trade-Offs vs. Lossy `TP=2` Quantization

HyperTier + Pure-F2 deliberately optimizes for **0-ULP lossless weight fidelity + boot-time `4M–16M` KV flexibility**:

- **Cold prefill PCIe ceiling:** During a cold `16K–18K` prefill chunk, nearly all `384` routed experts fire across `40` layers, requiring `~43–51 GB` of cold `F2SLAB01` transfers across PCIe Gen5 x16 (`~54.5 GB/s` P2P/H2D). That sets a hard transfer floor around `~15K–17K tok/s` on `18K` chunks (vs. `~31.0K tok/s` for all-VRAM lossy `2.50 bpw` TrellisMX, which never crosses PCIe).
- **Decode miss sensitivity:** Each cold TP=2 `F2SLAB01` slab (`8.191 MiB`) takes `~163–188 µs` over PCIe Gen5 x16 (`~34×` slower than GDDR7). Once S3-FIFO warms the hot working set (`62.3%` VRAM residency at `8M` KV), decode approaches all-VRAM responsiveness (`251–378 tok/s` single-stream Tetris, `730–901 tok/s` `C=16`) without sacrificing a single bit of weight precision.
- **Host RAM requirement:** Sustaining zero NVMe MoE misses requires at least `~102 GiB` of host RAM for the cold pool (easily satisfied on a `251 GiB` host with `--embedding-table-storage disk --embedding-table-cache-size 24G`, or with full RAM Engram on a `384 GiB+` host).
- **Build & Serve:** See [EXPORT_TP2.md](EXPORT_TP2.md), [export_tp2.sh](export_tp2.sh), [serve_tp2.sh](serve_tp2.sh), and [patches/tp2-hypertier/](patches/tp2-hypertier/).
