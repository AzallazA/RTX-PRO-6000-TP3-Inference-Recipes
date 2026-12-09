# DeepSeek-V4.1-Flash-1017 on NVIDIA Hyperflare at TP3 — 20261209 (Wave 32.3)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`), and cache paths (`~/.cache/flare`) are still called `flare`.

DeepSeek-V4.1-Flash-1017 served by **Hyperflare `v0.7.2+` at tensor parallel 3 with the full 1M-token context** on three 96 GB RTX PRO 6000 Blackwell cards. This release supersedes [Hyperflare-tp3-20261208](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261208/README.md) (`v0.7.2-tp3-20261208`, Wave 31.5) and consolidates **Waves 32, 32.1, 32.2, and 32.3** across all three repositories:

- **NVMe Disk Engram Decode Breakthrough (`+7.2%` to `+16.7%` tok/s, `+5.0%` to `+17.3%` verif/s vs `tp3-20261208`):** Multi-lane `MWAITX` wake, 3-rank coalesced `io_uring` batching + post-signal `commit_misses()`, stale prefill `WarmAccumulator` decode abort, and `STAGE1=10` / `L0_ENGRAM_POST_BRRR=1` graph overlap eliminate the NVMe Disk Engram decode stall — lifting `32K C=1` from **`152.4 → 178.8 verif/s` (`+17.3%`)**, practically matching RAM Engram (`179.2 verif/s`), and `32K C=16` from **`1,695.2 → 1,834.1 tok/s` (`+8.2%`)**!
- **Higher Cold Prefill (`+2%` to `+4.1%` vs `tp3-20261208`):** Waves 32–32.2 push cold prefill up to **`65.5K` server (`63.9K` client) tok/s at `450 W`** (`512K` `60.8K` server) and **`75.8K` server (`74.8K` client) tok/s at `600 W`** (`512K` **`73.0K` server**, `+4.1%` vs `tp3-20261208`).
- **Faster RAM & Coding Decode:** Fixes the `bf16_gemv` `persistent_flags` bypass (eliminating 8–15 `cudaMemsetAsync` full-GPU bubbles per decode graph), adds `B12X_BF16_SMALLN_PREFER_TC_MAX_M=8`, CuTeDSL `MarkovScoreOpt4` (`-31..62 µs/graph`, `16–24 B` stack), `FLARE_DS41_DRAFT_HEAD_AUTO_ACT=1` (`2.0×` faster draft `lm_head` at `M=60..80`), DSA `P1_SPLITS_M8=16` + `CAND_FAST_LOOKUP=1`, and async/smart-evict lazy spec caching — cutting `Coding C=16` GPU step time by **`-2.32 ms/graph`** (`2,135.7 tok/s`) and lifting `32K C=16` RAM decode to **`1,873.2 tok/s`**.
- **More Live KV & Tighter VRAM Footprint:** `pool0` shrinks `962 → 950 MiB` (`-12 MiB`) and core fixed mappings drop `94,400 → 94,392 MiB` (`0.00 MiB` rank asymmetry), delivering **`2,405,504` live KV tokens** and **`571` shared snapshot slots** (`+2,560` KV / `+3` snaps vs `tp3-20261208`) at `HOT=384` all-resident (`129` CUDA graphs, `28.2s` boot, `#849` auto-verified `32 B` stack).

![NVMe Disk Engram Decode A/B: Published Wave 31.5 vs Wave 32.3](nvme_disk_engram_pub_vs_w32_3.png)

### Artifacts & Links
- **Runtime / Ignition (with prebuilt `flare-linux-amd64.tgz`):** [AzallazA/hyperflare-inference@v0.7.2-tp3-20261209](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.7.2-tp3-20261209) (`88d03f394`, branch `tp3-20261209`)
- **Kernels (`b12x`):** [AzallazA/flashinfer@tp3-20261209](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261209) (`6bbac4e7`, branch `b12x-tp3-20261209`) — or apply [tp3-patches/b12x-tp3-20261209.patch](tp3-patches/b12x-tp3-20261209.patch) cleanly to `local-inference-lab/flashinfer @ 0d48af53`
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + [tp3-patches/hyperflare-recipes-tp3-20261209.patch](tp3-patches/hyperflare-recipes-tp3-20261209.patch) (`0abf1ce8`)

**Default package (`gb202-tp3-202612091601`) includes WARMIND 1.3 DUO steering** exposed via `#505` `core_parameters.steering_scale` (`steering_scale=0` default = bit-exact unsteered bypass; `REG:168`, `STACK:0 B` BRRR, `auto 32 B` verified across all `20,722` kernels).

**How to get it:** download the prebuilt `flare-linux-amd64.tgz` (or build from source), export the package from your checkpoint using [EXPORT.md](EXPORT.md), then serve with [serve.sh](serve.sh):
```bash
FLARE=/path/to/flare ./serve.sh
```

Exact tool versions, SHAs, and checksums are in [versions.txt](versions.txt); full qualification summary is in [qualification/SUMMARY.md](qualification/SUMMARY.md).

---

## Headline Numbers

Measured on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16, **450 W PL** and **600 W PL**, `MAXC=16`, `HOT=384` default all-resident, `PREFILL=18432`, `PACKED_PREFILL=1`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `STACK_LIMIT=32`, `HEADROOM_MIB=16`, `llm-decode-bench v0.9.2`).

### 1. NVMe Disk Engram Decode A/B (`ENGRAM_RAM=0`, `32 GiB` cache, `450 W`, `--duration 30s`)

| Context | Concurrency | Published W31.5 `tok/s` (`verif/s`, `acc`) | **Wave 32.3 `tok/s` (`verif/s`, `acc`)** | `tok/s` Δ | `verif/s` Δ |
|---|---:|---:|---:|---:|---:|
| **`32K`** | `C=1` | `342.3` (`152.4`, `2.25`) | **`383.7`** (`178.8`, `2.15`) | **`+12.1%`** | **`+17.3%`** |
| **`32K`** | `C=4` | `823.4` (`93.3`, `2.31`) | **`946.8`** (`102.6`, `2.38`) | **`+15.0%`** | **`+10.0%`** |
| **`32K`** | `C=8` | `1,159.1` (`70.9`, `2.21`) | **`1,283.1`** (`78.3`, `2.22`) | **`+10.7%`** | **`+10.4%`** |
| **`32K`** | `C=16` | `1,695.2` (`52.7`, `2.23`) | **`1,834.1`** (`55.8`, `2.27`) | **`+8.2%`** | **`+5.9%`** |
| **`128K`** | `C=1` | `339.7` (`153.4`, `2.21`) | **`396.3`** (`172.1`, `2.30`) | **`+16.7%`** | **`+12.2%`** |
| **`128K`** | `C=4` | `837.2` (`97.9`, `2.30`) | **`936.9`** (`108.2`, `2.32`) | **`+11.9%`** | **`+10.5%`** |
| **`128K`** | `C=8` | `1,171.5` (`69.5`, `2.26`) | **`1,272.8`** (`79.0`, `2.20`) | **`+8.6%`** | **`+13.7%`** |
| **`128K`** | `C=16` | `1,682.1` (`51.5`, `2.22`) | **`1,802.9`** (`54.1`, `2.29`) | **`+7.2%`** | **`+5.0%`** |

### 2. Cold Prefill (`C=1`, `llm-decode-bench v0.9.2`) — `450 W` & `600 W` vs `tp3-20261208` (Wave 31.5)

| Context | W31.5 `450 W` (Cli / Srv) | **W32.3 `450 W` Cert Warm (Cli / Srv)** | **W32.2/W32.3 `450 W` Cold (Cli / Srv)** | W31.5 `600 W` (Cli / Srv) | **W32.3 `600 W` (Cli / Srv)** | Gain vs W31.5 (`600 W` Srv) |
|---|---:|---:|---:|---:|---:|---:|
| **`32K`** | `62,885 / 64,302` | `62,730 / 64,222` (`0.52s`) | **`63,942 / 65,471`** (`0.51s`) | `70,703 / 72,475` | **`72,701 / 74,629`** | **`+3.0%`** |
| **`128K`** | `61,938 / 62,530` | `62,002 / 62,664` (`2.11s`) | **`63,535 / 64,248`** (`2.06s`) | `72,158 / 73,073` | **`74,826 / 75,757`** | **`+3.7%`** |
| **`256K`** | `60,964 / 61,478` | `61,200 / 61,684` (`4.28s`) | **`62,850 / 63,346`** (`4.17s`) | `72,053 / 72,712` | **`74,737 / 75,470`** | **`+3.8%`** |
| **`512K`** | `58,727 / 59,156` | `58,992 / 59,419` (`8.89s`) | **`60,224 / 60,773`** (`8.71s`) | `69,480 / 70,086` | **`72,330 / 72,979`** | **`+4.1%`** |

### 3. RAM Engram Decode (`450 W`, `llm-decode-bench v0.9.2`, `--duration 30s`) & Head-to-Head Coding

| Context \ Concurrency | `C=1` | `C=4` | `C=8` | `C=16` |
|---|---:|---:|---:|---:|
| **`32K` Aggregate `tok/s`** | `399.1` | **`970.1`** | **`1,334.2`** | **`1,873.2`** |
| **`32K` `verif/s (accept len)`** | **`179.2`** (`2.23`) | `104.4` (`2.41`) | `76.6` (`2.28`) | **`56.2`** (`2.24`) |
| **`128K` Aggregate `tok/s`** | `406.7` | **`947.6`** | **`1,335.8`** | **`1,841.8`** |
| **`128K` `verif/s (accept len)`** | **`175.4`** (`2.32`) | `105.9` (`2.33`) | `74.8` (`2.36`) | **`56.9`** (`2.25`) |

- **Fixed-prompt steady-state `B=C` GPU step time (W32.2 → W32.3, `ENGRAM_RAM=1`):** `32K C=1`: `6.201 → 6.026 ms/g (-175 µs)` · `128K C=1`: `5.952 → 5.770 ms/g (-182 µs)` · `32K C=16`: `16.836 → 16.309 ms/g (-527 µs)` · **`Coding C=16`: `19.051 → 16.735 ms/g (-2,316 µs/g, +5.2% verif/s, 2,135.7 tok/s)`**.
- **Contract-3 Packed Terminal Prefill Bursts (`450 W`):** `short_c8` **`2.16×`**, `short_c16` **`2.60×`**, `agentic32k_c8` **`1.29×`**, `agentic32k_c16` **`2.05×`** — all with **`8/8`, `max_|Δlogprob| = 0.0000`** parity across Mixed-DUO (`0.0/0.5/1.0`), `host_embed > 128`, Engram multi-lane, and Vision+7text.

---

## What Changed Since `2026-12-08` (Waves 32 → 32.3)

- **NVMe Disk Engram & Runtime (`flare-core@88d03f394`):**
  - Multi-lane `MWAITX` wake (`engram.rs`, `transport.rs`), 3-rank coalesced `io_uring` batching + post-signal `commit_misses()` (`FLARE_ENGRAM_DISK_BATCH=1`), and stale prefill `WarmAccumulator` decode abort.
  - `FLARE_LAZY_ASYNC_DESTROY=1` and `FLARE_LAZY_SPEC_SMART_EVICT=1` enabled by default at 24 spec slots (`2,405,504` live KV / `571` snaps).
  - Scheduler host-gap cuts: pipelined spec probes, chained snapshot, `RoundsScratch`, `completed_at_ns`, single `validate_uploads()`, direct `graph_index`, context-split prefill pre-upload, and prefill tail chunk balancing.
- **Decode & Prefill Kernels (`flashinfer@6bbac4e7`):**
  - **Decode:** `bf16_gemv` `persistent_flags` bypass fix (eliminates 8–15 `cudaMemsetAsync` full-GPU bubbles per decode graph), `B12X_BF16_SMALLN_PREFER_TC_MAX_M=8`, DSA `P1_SPLITS_M8=16` clobber fix + `B12X_DSA_CAND_FAST_LOOKUP=1`, and `B12X_PCIE_ONESHOT_WIDE_EXEMPT_PACKS=131072`.
  - **Prefill (Waves 32–32.2):** W4A8 MoE P1 TMA-first + mov-storm cleanup + fused `ldsm/MMA4x` + L2 fix + P2 prune K1 sync, mHC `ksplits15 + dbuf_B + safe aligned CS` + SMEM prequant route, DenseGEMM `241_dp` + `q_b` prefill variant + SwiGLU single-bar + V2 half-A, MLA `idx_interleave32` + `norm_fused_grid`, and PCIe symmetric AllGather fast path.
- **Recipes & Graph Overlap (`hyperflare-recipes@0abf1ce8`):**
  - **Decode:** CuTeDSL `MarkovScoreOpt4Kernel` (`FLARE_DS41_MARKOV_BATCHED_OPT=4`, `#849` stack `16–24 B <= 32 B`, `-31..62 µs/g`), `FLARE_DS41_DRAFT_HEAD_AUTO_ACT=1` + NVFP4 TC GEMV threshold `32` (`2.0×` faster draft `lm_head` at `M=60..80`), and Engram L1/L15 staging moved to `STAGE1_LAYER=10` / `STAGE2_LAYER=13` + `L0_ENGRAM_POST_BRRR=1`.
  - **Prefill (Waves 32–32.2):** Decollide `eng1/mlp0`, pace Engram `cr_mlp1`, L14 overlap fix, L0 `qb/h2d` decollide, `hide_wob_pre_qb`, `defer_l0_blk0`, and Engram DMA decouple + quad quant.

---

## Qualification Summary

All gates **PASSED** on `gb202-tp3-202612091601` (`v0.7.2-tp3-20261209`, binary SHA-256 `299a7fc64664...`; full table in [qualification/SUMMARY.md](qualification/SUMMARY.md)):
- **NVMe Disk Engram 30s A/B vs Published W31.5:** **`8/8` cells faster** (`+7.2%` to `+16.7%` tok/s, `+5.0%` to `+17.3%` verif/s).
- **Cross-Wave Logit Parity:** **`8/8` exact top-1 matches** vs Waves 31, 31.1, 31.2, 31.4, 32, 32.1, and 32.2.
- **Packed Prefill Parity:** Mixed-DUO, `host_embed > 128`, Engram multi-lane all **`8/8` (`max_|Δlp| = 0.0000`)**; Vision+7text `vis_ok=True`; `1.29×–2.60×` burst speedups.
- **WARMIND 1.3 DUO:** `4/4` PASS cold-boot, `37s`-idle, post-qual, and live on `:15015` & `:15016`.
- **Correctness & Stability:** `verify_fix` **`0` TRUE corruptions** (`1,658` tok), `consistency` **`0.965` top-1 / `0` misses / `0.0034` med**, NIAH **`6/6`** (up to `253K`), MQ-NIAH **`4×95K` `4/4` in `6.3s`**, Dense-Number **`402/402`**, Vision **`5/5`**, HTTP **`3/3`**, `#505/#619/#626/#638/#691/#692/#856` PASS, `AnonHugePages = 7.6 GiB < 24 GiB`, `FD delta = 0`, **`XID_DELTA = 0`**.

---

## Licenses & Credits

- **DeepSeek-V4.1-Flash-1017 weights & FP8 Engram tables:** MIT ([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)).
- **Hyperflare (`NVIDIA/hyperflare-inference`), `hyperflare-recipes`, `flashinfer`, and BRRR:** Apache-2.0 (see [licenses/](licenses/) and the third-party notices bundled inside `flare-linux-amd64.tgz`).
- **WARMIND steering sidecar & WARMIND 1.3 DUO:** MIT ([jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`, [jcartu/WARMIND](https://github.com/jcartu/WARMIND)).
- **Credits:** NVIDIA Hyperflare & FlashInfer/`b12x` teams; Local Inference Lab (`flashinfer`, `hyperflare-recipes`, `llm-inference-bench`); Fraser Price for BRRR; `jcartu` for steering & WARMIND 1.3 DUO; `yatesdr` for `eos::map_host` THP compaction protection; DeepSeek for DeepSeek-V4.1-Flash-1017.
