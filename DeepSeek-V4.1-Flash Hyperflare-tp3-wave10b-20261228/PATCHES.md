# Patches, Technical Architecture & `v0.8.0` Verification — Wave 10B

← Back to [README.md](README.md) · See also [EXPORT.md](EXPORT.md) · [BENCHMARKS.md](BENCHMARKS.md)

---

## 1. Pinned Patch Manifest

Full machine-readable base SHAs and checksums are tracked in [patches/BASE_SHAS.txt](patches/BASE_SHAS.txt). All three patches passed `git apply --check` on clean upstream checkouts and passed local-path hygiene verification (`0` forbidden path hits).

| Repository | Pinned Upstream Base | Patch File | Diff Summary | SHA-256 |
|---|---|---|---|---|
| `NVIDIA/hyperflare-inference` | `73a95ac8` (tag `v0.8.0`) | [hyperflare-inference-v080-wave10b.patch](patches/hyperflare-inference-v080-wave10b.patch) | `93` files (`+30,506 / -1,412`) | `fa612461e83cdf0a3d05c86cb61f721fa6e6c8bf52f5cac830485c81b734ed1b` |
| `local-inference-lab/hyperflare-recipes` | `02f3c60f` | [hyperflare-recipes-wave10b.patch](patches/hyperflare-recipes-wave10b.patch) | `42` files (`+23,588 / -981`) | `c6898d4e094638784cd7cd1d7bc6fff2af1931902d8d0000b9af5707526ea549` |
| `local-inference-lab/flashinfer` | `5c91d242` | [flashinfer-wave10b.patch](patches/flashinfer-wave10b.patch) | `120` files (`+130,380 / -10,931`) | `7297bf19a829bce6f9dc28e95ec350e576387d90089b775f2269792b1c360aff` |

---

## 2. Key Technical Capabilities Across the 3 Repositories

### A. Wave 10B Additions
1. **Dual-Depth Speculative Core (`MTP-5` & `MTP-7` from One Export — `hyperflare-recipes`):** Exporting with `--mtp-draft-tokens 7` registers both primary 7-draft packed verification shapes and 5-draft fallback shapes in one logical verification catalog (`175` graphs/rank, `357` uploaded execution graphs), allowing runtime `--mtp-draft-tokens 5` ↔ `7` switching without re-exporting.
2. **Load-Time VMM Capture-Scratch Lending (`R2-8`) + Snapshot-Eviction Prefill Guard (`hyperflare-inference`):** At load time, the runtime inspects every captured graph across all ranks, computes the conservative always-safe scratch prefix, and aliases the unused upper slice of the `18,432`-token prefill scratch arena into static KV at zero physical VRAM cost (`+6,940` lent pages on Non-F2 → `9,087,360` tokens; `+7,111` lent pages on Pure-F2 → `25,340,544` tokens). Before dispatching large prefill chunks touching the upper scratch slice, the scheduler evicts idle cached snapshots rather than throttling onto the single-lane fallback, preserving full `128K` (`74.1K tok/s`) and `256K` (`73.6K tok/s`) cold prefill after heavy `32K` decode traffic.
3. **Compact `32×32` Dense FP8 Weight Scales (`R3-A-scales`, `--compact-32x32-scales` — `flashinfer`, `hyperflare-recipes`):** Stores block-uniform dense MXFP8 weight scales in compact `32×32` UE8M0 layout rather than expanded `F8_128x4` tensors on `SM120`/`SM121`, reclaiming `~70–80 MiB/GPU` of resident VRAM (`+480K` KV Non-F2, `+568K` KV Pure-F2 over Wave 10A).
4. **Low-Rank `Q_low` Prefill Exchange (`R2-10` — `hyperflare-recipes`):** Exchanges compact `1,280`-dim MXFP8/BF16 low-rank queries (`1,344 B/row` aligned) across TP ranks in row-sharded prefill attention instead of replicating full head weights, lifting `1K–512K` cold prefill throughput with `0-ULP` parity.

### B. Inherited Wave 9.1 Lossless Foundation
- **CCD-Aware L3-Domain Core Pinning & `X86Wait` Park Mode (`hyperflare-inference`):** Pins rank workers to dedicated physical cores (`CPUs 1–3`), reserves CPU `0` for IRQs, distributes the host-RAM Engram thread pool across remaining L3 domains, and replaces busy `cuEventQuery` polling with cache-line-isolated wake words.
- **Bounded Cross-Layer L2 Weight Prefetch (`R3-C`, `--decode-l2-prefetch`):** Exiting Small-M (`M <= 16`) `W4A8DecodeLayerKernel` CTAs issue bounded `16 KiB` TMA L2 prefetch hints for next-layer `QKV-A` (`qkva` on Non-F2) or `QKV-A + Q-B` (`qkva_qb` on Pure-F2).
- **Bit-Exact `BF12 + CSR` Target `lm_head` (`--lm-head-quantization bf12`):** Packs the `129,280`-vocab BF16 output head losslessly at `12.011 bpw` with FP32 accumulation.
- **Lossless Routed-Expert Compression (`CSF` / `CSF v2a` + `Pure-F2`):** Non-F2 uses native MXFP4 with lossless `csf` scales; Pure-F2 adds `csf-v2a` and `0-ULP` lossless `3.80 bpw` four-tag mixed-radix weight packing (`--moe-weight-compression f2`), saving `4.48 GiB/GPU` (`2.79×` static KV).
- **Communication & Indexer Kernels:** `7.5 MiB` `TP=3` `PCIeTwoShotBF16` threshold, stream-memop DMA sync (`0` `FlagLaunch`), zero-scatter hash-deduplicated `DCP=3` KV gather (`--dcp-kv-dedup`), tiled carry reuse (`--dcp-tiled-carry-reuse`), and split-CTA `pack4b` dense MXFP4 DSA indexer kernels.

---

## 3. `v0.8.0` (`73a95ac8`) Rebase & Verification Summary

Rebasing the 12 Wave 10A/10B runtime commits onto upstream `NVIDIA/hyperflare-inference` `v0.8.0` (`73a95ac8`) required two semantic adaptations for new `v0.8.0` features:
- **`#1482` Zero-Copy Prefix-Cache Split + `R2-8` Topological Order (`helios/src/cache.rs`):** Updated all four `R2-8` snapshot-reclamation traversals to walk `nodes_by_depth` (`(consumed_tokens, CheckpointId)`) instead of raw node-ID order so split parents (`parent.id > child.id`) never miscount or panic.
- **`#1486` Host-Full VMM Demotion + `R2-8` Writable-Page Filtering (`helios/src/scheduler/{cache_memory.rs,sharing.rs}`):** Unified `active_writable_page_limit()` across both `#1486` shared host KV and active `R2-8` borrowed-page write guards.
- **Verification Status:**
  - `cargo check` across `helios`, `flare-cli`, `eos`: **PASS (`0` errors)**.
  - CPU Rust unit suites (`scratch_lending_tests` `14/14`, `scheduler::cache_memory::tests` `45/45`, `frontend::tests` `27/27`, plus `342/342` additional `helios` suites): **`428 passed, 0 failed`**.
  - `flare inspect` signature and layout validation on both existing Wave 10B cores (`gb202-tp3-202612280519` Non-F2 and `gb202-tp3-202612280620` Pure-F2): **PASS (zero re-export needed)**.
  - **Live-Silicon `v0.8.0` (`600W OC`, `MTP-7` & `MTP-5`) Full Qualification on Both Existing Cores (`FAILURES=0`, `XID_DELTA=0`):**
    - **Non-F2 (`gb202-tp3-202612280519`):** `81.3 s` boot, `92.57 GiB/GPU` loaded, **`9,196,800` static KV** (`23,950` pages incl. `+6,998` R2-8 lent, `513` snapshots), short + `32K` exact needle (`AMBER-9182`, `0.57 s`) PASS, full `30s / 2048`-tok `lil-bench` (`0–128K × C=1,8,16,32`, up to `2,521.6 tok/s`, `162.4 / 75.7 / 56.7 / 44.8 v/s`) and `30s / 8192`-tok LDB default (`32K/128K`, up to `2,526.0 tok/s`) PASS.
    - **Pure-F2 (`gb202-tp3-202612280620`):** `78.8 s` boot, `88.10 GiB/GPU` loaded, **`25,405,824` static KV** (`66,161` pages incl. `+6,997` R2-8 lent, `1,791` snapshots), short + `32K` exact needle (`AMBER-9182`, `0.53 s`) PASS, full `30s / 2048`-tok `lil-bench` (`0–128K × C=1,8,16,32`, up to `2,239.1 tok/s`, `152.2 / 69.9 / 53.3 / 39.8 v/s`) and `30s / 8192`-tok LDB default (`32K/128K`, up to `2,252.3 tok/s`) PASS.
  - Matched-to-prior `20s / 256`-tok tables (Section 2B), prefill, Tetris, KLD, and Estonia in [BENCHMARKS.md](BENCHMARKS.md) were measured on the pre-rebase `R2-8` binary (`749991ba`).

---

## 4. Post-Export Manifest Hygiene (Both Cores)

Verified identically on both Non-F2 (`gb202-tp3-202612280519`) and Pure-F2 (`gb202-tp3-202612280620`):

| Kernel / Hygiene Counter | Expected | Verified (Non-F2 & Pure-F2) |
|---|---:|---:|
| `scatter_gather` / `triton_spl` / `cub_radix` / `flag_launch` | `0` | **`0`** |
| `trimmed_oneshot` / `fused_topk` / `bf12_csr` / `tc_markov` | `1` | **`1`** |
| `hash_dedup` | `5` | **`5`** |
| `persistent_markov` | `0` | **`0`** |
