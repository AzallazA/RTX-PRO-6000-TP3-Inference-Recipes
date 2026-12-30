# Patches, Technical Architecture & Verification — Wave 12.1 (`v0.8.0`)

← Back to [README.md](README.md) · See also [EXPORT.md](EXPORT.md) · [BENCHMARKS.md](BENCHMARKS.md)

---

## 1. Pinned Patch Manifest

Full machine-readable base SHAs and checksums are tracked in [patches/BASE_SHAS.txt](patches/BASE_SHAS.txt). All three patches passed `git apply --check` on clean archives of their respective upstream base commits and contain zero local host paths.

| Repository | Pinned Upstream Base | Patch File | Diff Summary | SHA-256 |
|---|---|---|---|---|
| `NVIDIA/hyperflare-inference` | `73a95ac8` (tag `v0.8.0`) | [hyperflare-inference-v080-wave12_1.patch](patches/hyperflare-inference-v080-wave12_1.patch) | `142` files (`+52,755 / -2,274`) | `a63ec6b10e6316ec97201224a62def777d2db7531ad7b2c639bffb8c6bb47d07` |
| `local-inference-lab/hyperflare-recipes` | `02f3c60f` | [hyperflare-recipes-wave12_1.patch](patches/hyperflare-recipes-wave12_1.patch) | `72` files (`+47,095 / -1,782`) | `aabf5124001c1a50bead60694ea87b98d592dba2ea0251454375e464bf8dcaa1` |
| `local-inference-lab/flashinfer` | `5c91d242` | [flashinfer-wave12_1.patch](patches/flashinfer-wave12_1.patch) | `130` files (`+151,072 / -10,942`) | `c91fb5c831a660c2274ee333c6815e5478bd082d69dc56833bf3884d2f08b3f5` |

---

## 2. Key Technical Capabilities Across the 3 Repositories

### A. Wave 12.1 Additions (Relative to Wave 10B)
1. **Safe-First KV Page Allocator & Bounded-Delta Packed Terminal Prefill (`hyperflare-inference`):** Under load-time capture-scratch lending, normal KV page allocations prefer always-safe pages before borrowing pages aliased against the upper prefill scratch arena, and small bounded-delta packed terminal prefill batches execute directly within the safe scratch prefix. On Non-F2 (`9.16M` KV, `512` snapshots), this eliminates Wave 10B's `C=32` burst admission collapse (`1,666.3 → 2,824.3 tok/s` at `MTP-7`, `1,352.1 → 2,706.3 tok/s` at `MTP-5`; p99 TTFT drops from `3.73–5.92 s` to `233–238 ms`).
2. **Uncensored Conditional-Tail Speculative Forecasting & Draft Pruning (`hyperflare-inference`, `hyperflare-recipes`):** Propagates conditional survival probabilities across right-censored speculative depths without mid-depth cliff oscillation, skips GPU confidence observation on zero-draft lanes, caps `B=32` persistent decode at `D=4`, masks zero-draft DSpark tails against uninitialized reads, and prunes unused final-layer draft outputs.
3. **Helios Host Pipeline Overlap (`hyperflare-inference`):** Pipelines disjoint-slot `Init`, `Restore`, and `Snapshot` graph launches bidirectionally, pipelines post-anchor speculative `Discovery` via per-frame CUDA events, and defers post-submit streaming and metric updates off the submission critical path while preserving terminal metric ordering. Together with startup optimizations, cold boot with the full `188.8 GiB` FP8 RAM Engram table drops from `~79–86 s` to `45.5–48.0 s`.
4. **Pure-F2 Zero-VRAM Overlap & Prefill Suite (`flashinfer`):** Defaults `Pure-F2` half-pair persistent decode (`split_u16_1x`) to pure-LUT gather/QMMA overlap across Small-M and Mid-M (`panels=2`), overlaps the `4,096 B` LUT shared-memory initialization with replay-epoch acquisition, and adds standalone Phase 1 3-block hoisting and cross-slice step-0 lookahead for materialized `Pure-F2` prefill. This drives `+9.4%` (`30s/2048`) to `+10.9%` (`20s/256`) `C=32` decode gains on Pure-F2 at `25.35M` static KV.
5. **Full `188`-SM Grid, 8-Warp Radix DCP TopK & Fused Verify SWA (`hyperflare-inference`, `flashinfer`, `hyperflare-recipes`):**
   - `--no-reserve-kv-codec-sms` unlocks all `188` SMs per RTX PRO 6000 Blackwell for decode and prefill, keeps `3,072`-row dense DSA indexer prefill single-split, and carries clamp-safe SM caps across blockscaled dense GEMMs.
   - An 8-warp register-resident 4-pass radix selector accelerates `_FusedP2PTopKMergeLaunch` across `DCP=3` ranks.
   - Verify decoding enables split-SWA `H24` compact staging and 40-layer fused SWA cache writes.
   - Multi-head hyperconnection (`norm.mhc`) retains the `80`-CTA `ReadOnlyFnFusedM18` path with split finalizer for `M > 8`, and `mla_norm_mxfp8` uses the 4-warp trimmed Q reduction for `rows <= 64`.
6. **Stateless Graph-Capturable Deduplicated Host Embedding & Non-F2 Small-M Prefetch Gating (`hyperflare-recipes`):**
   - Deduplicates repeated token IDs before gathering host-RAM Engram embeddings during prefill chunks (`5` graph-capturable kernels), lifting `64K` cold prefill by `+5.5%` (Non-F2) and `+4.2%` (Pure-F2).
   - Pins `TP=3` `Q_B` decode projections to `tile_n=128`, adds `prefill6144` to the TP=3 prefill ladder, and automatically gates exit TMA L2 prefetch off for uncompressed Small-M (`M <= 16`) buckets on Non-F2 while retaining `qkva_qb` prefetch on Mid-M and Pure-F2.

### B. Retained Wave 10B / Wave 9.1 Lossless Foundation
- **Dual-Depth Speculative Core (`MTP-5` & `MTP-7` from One Export):** Exporting with `--mtp-draft-tokens 7` registers both 7-draft and 5-draft verification shapes in one core (`170` graphs/rank, `360` uploaded execution graphs), enabling runtime `--mtp-draft-tokens 5` ↔ `7` switching without re-exporting.
- **Load-Time VMM Capture-Scratch Lending + Warm Prefill Guard:** Aliases the unused upper slice of the `18,432`-token prefill scratch arena into static KV at zero extra physical VRAM (`+6,988` lent pages on Non-F2 → `9,159,552` tokens; `+6,967` lent pages on Pure-F2 → `25,350,528` tokens) and evicts idle cached snapshots before large prefill chunks.
- **Compact `32×32` Dense FP8 Weight Scales (`--compact-32x32-scales`):** Stores block-uniform dense MXFP8 weight scales in compact `32×32` UE8M0 layout on `SM120`.
- **Low-Rank `Q_low` Prefill Exchange:** Exchanges compact `1,280`-dim low-rank queries across TP ranks in row-sharded prefill attention (`0-ULP` parity).
- **Bit-Exact `BF12 + CSR` Target `lm_head` & Lossless Routed-Expert Compression:** Packs the `129,280`-vocab output head at `12.011 bpw` with FP32 accumulation; Non-F2 pairs native MXFP4 with lossless `csf` scales while Pure-F2 adds `csf-v2a` and `0-ULP` lossless `3.80 bpw` four-tag mixed-radix weight packing (`--moe-weight-compression f2`), saving `4.47 GiB/GPU` (`2.77×` static KV).
- **Host Scheduling & Collectives:** CCD-aware L3-domain physical core pinning (`CPUs 1–3` for rank workers, `CPU 0` reserved for IRQs, remaining cores for Engram), `X86Wait` park mode, optional `Codec224` (`--engram-compact-224b`), single-flight shared-prefix coalescing, `7.5 MiB` `PCIeTwoShotBF16` threshold, stream-memop DMA sync (`0` `FlagLaunch`), zero-scatter hash-deduplicated `DCP=3` KV gather, and tiled carry reuse.

---

## 3. Verification Summary

- **Patch Integrity:** All three diffs passed `git apply --check` against clean archives of their exact upstream base commits (`73a95ac8`, `02f3c60f`, `5c91d242`) with zero local host paths.
- **Core Inspection:** `flare inspect --all` passed signature, layout, and resource validation on both Wave 12.1 cores (`gb202-tp3-202612300123` Non-F2: `92.30 GiB/rank`, `170` graphs/rank; `gb202-tp3-202612300241` Pure-F2: `87.82 GiB/rank`, `170` graphs/rank).
- **Export-Matched 3-GPU `TP=3` Kernel Parity Gate:** Executed against the exact compiled `W4A8DecodeLayerKernel` binaries embedded in both exported cores (`10/10` exact `.text` SASS matches, `98/98` CUPTI launch geometry checks verified). Verified `0-ULP` parity across clamp-safe reduced grids (`188 / 180 / 160 / 144 / 128 / 124` SMs) for both Native MXFP4 (`csf`) and Pure-F2 (`csf-v2a`), plus `0-ULP` padded valid-token masking (`buf_rows=8`, `valid=5` with poisoned tail rows vs. unpadded `M=5`) at both `188` and `128` SMs.
- **Live-Silicon `600W OC` Qualification (`XID_DELTA=0`):**
  - Full `MTP-7` and `MTP-5` decode sweeps (`30s/2048`, `30s/8192`, `20s/256` sustained + burst), `cc1` Coding Peak (`5/5`), Tetris codegen (`2×`), cold prefill (`1K–256K` Non-F2 / `1K–512K` Pure-F2), `--suite lil` KLD (`4,416` probes), and `Estonia 134K` (`20/20`) on both cores.
  - Dedicated 3-arm `32K` long-output loop control (`C=32`, `max_tokens=4096`, `96` streams) on Non-F2 `MTP-5` confirmed `0` loops and `0` errors alongside the verified `30s/8192 C=32` replacement measurement (`2,628.0 tok/s`).

---

## 4. Post-Export Manifest Hygiene (Both Cores)

Verified identically on both Non-F2 (`gb202-tp3-202612300123`) and Pure-F2 (`gb202-tp3-202612300241`):

| Kernel / Hygiene Counter | Expected | Verified (Non-F2 & Pure-F2) |
|---|---:|---:|
| `scatter_gather` / `triton_spl` / `cub_radix` / `flag_launch` | `0` | **`0`** |
| `persistent_markov` | `0` | **`0`** |
| `trimmed_oneshot` / `fused_topk` / `bf12_csr` / `tc_markov` | `1` | **`1`** |
| `mhc_m18` / `split_fin` / `unpack_meta` | `1` | **`1`** |
| `hash_dedup` / `dedup_emb` | `5` | **`5`** |
