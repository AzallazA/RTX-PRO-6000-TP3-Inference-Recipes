# Native TP3

Inference recipes for 3× RTX PRO 6000 Blackwell (TP3) with NVIDIA Hyperflare (formerly Flare). Each folder contains the export recipe, launch scripts, benchmarks, and source patches.

All builds run on 3× RTX PRO 6000 Blackwell 96 GB (PCIe), TP3 unless noted otherwise. Power is the per-GPU limit used during measurement. Newest first in each table.

> Looking for earlier builds (Wave 1–31.5, upstream-main A/B proofs, older TP2/GLM, or legacy vLLM Kraken/Jovian recipes)? See **[ARCHIVE.md](ARCHIVE.md)**.

## NVIDIA Hyperflare: DeepSeek-V4.1-Flash

### TP3 (3× RTX PRO 6000)

| Release | Date | Hardware / TP | Key numbers | Highlights | Get it |
| --- | --- | --- | --- | --- | --- |
| [DeepSeek-V4.1-Flash Hyperflare-tp3-dcp3-20261216](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/README.md) | 2026-12-16 (**Wave 47.4** / 47.3) | TP3 (`DCP=3` + Non-DCP) · TP4 (`DCP=2/4`), 450 W / 600 W | **`7.30M` default static KV** (`3.63×` upstream `v3`, Elastic VMM OFF); **600 W OC prefill:** `8K` `61.0K`, `32K` `78.6K`, `128K` `77.9K`, `256K` `76.5K tok/s`; **450 W OC decode:** `32K C=16` `1,762`, `128K C=16` `1,753`, `512K C=13` `1,557`, `1M C=1/7` `369 / 1,130 tok/s` | Architecture B `DCP=3` (`1214`, Full Vision ON), planar SoA MXFP4 index layout, dynamic CuTe P2P `PCIeDCPKVReconstruct`, zero-DMA `PCIeSmP2PAllGather`, fused `_fused_owner_topk_kernel`, `PinnedWakeWords`; `ESTONIA 60/60`, `HOTEL 60/60`, `LAVD 20/20`, `VISION 24/24`, `512K` & `1M` needles PASS, `XID_DELTA=0` | [WAVE_47_4.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/WAVE_47_4.md), [EXPORT.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/EXPORT.md), [EXPORT_TP4.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-dcp3-20261216/EXPORT_TP4.md) |
| [DeepSeek-V4.1-Flash Hyperflare-tp3-20261214](DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261214/README.md) | 2026-12-14 (**Wave 45.3**) | TP3 (Non-DCP), 450 W / 600 W | **`2.44M` static KV** (`1214` & `1017`, `92.14 GiB/GPU`); **600 W prefill:** `8K` `61.1K`, `32K` `79.1K`, `64K` `79.5K`, `128K` `78.0K`, `512K` `74.2K tok/s`; **450 W RAM decode (`1214`):** `32K` C1/C4/C8/C16 `398.9 / 931.5 / 1,334.3 / 1,862.6`, `128K` `408.7 / 952.3 / 1,286.1 / 1,827.2 tok/s` | Clean upstream-aligned non-DCP Wave 45.3 stack (zero recipe/`b12x` env vars, pure CLI + typed `DeepSeek41TP3Policy`, Triton `HostRowGather`, lossless `csf_32x2_v1` MXFP4 scales); zero-ABI compatible with stock `flare`; GPQA `89.9%` (`1214`) / `91.4%` (`1017`), LiveBench Coding `83.2` / `84.5`, `XID_DELTA=0` | [EXPORT.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261214/EXPORT.md) |
| [DeepSeek-V4.1-Flash Hyperflare-tp3-20261209](DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261209/README.md) | 2026-12-09 (**Wave 32.3**) | TP3 (Non-DCP), 450 W / 600 W | **`2.41M` static KV** (`HOT=384` all-resident, `16` slots, `129` CUDA graphs, `pool0 950 MiB`, `~28s` boot); **600 W cold prefill:** `32K` `72.7K` (`74.6K` srv), `128K` `74.8K` (`75.8K` srv), `256K` `74.7K`, `512K` `72.3K tok/s`; **450 W RAM decode:** `32K` C1/C4/C8/C16 `399.1 / 970.1 / 1,334.2 / 1,873.2`, `128K` `406.7 / 947.6 / 1,335.8 / 1,841.8 tok/s` (NVMe disk `32K` `383.7–1,834.1`) | Last pre-Wave-45 release (`1017` + WARMIND 1.3 DUO, multi-lane `MWAITX` + coalesced `io_uring` disk Engram fix, Contract-3 packed terminal prefill `2.16×–2.60×`); `402/402` Dense-Number, `6/6` NIAH incl. `253K`, `5/5` Vision, `XID_DELTA=0` | [`flare-linux-amd64.tgz`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.7.2-tp3-20261209), [EXPORT.md](DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261209/EXPORT.md) |

### TP2 (2× RTX PRO 6000)

| Release | Date | Hardware / TP | Key numbers | Highlights | Get it |
| --- | --- | --- | --- | --- | --- |
| [DeepSeek-V4.1-Flash Hyperflare-tp2-mxfp4-dcp2-experimental-20261217](DeepSeek-V4.1-Flash%20Hyperflare-tp2-mxfp4-dcp2-experimental-20261217/README.md) | 2026-12-17 (**Experimental v1**) | **TP2 (`DCP=2`)**, 450 W / 600 W | Lossless stock MXFP4 `1214` (zero re-quant); scales dynamically **`15.41M` → `8.16M` → `4.02M` KV** at serve time; **450 W OC decode (`4.02M` KV):** `32K` C1/C4/C8/C16 `121.6 / 211.9 / 259.2 / 350.2`, `128K` `126.3 / 223.9 / 261.1 / 348.0 tok/s` | Adaptive residency (`tiered_moe`) + zero-DMA SM-P2P `DCP=2`, Full Vision ON; `HOTEL 60/60`, `LAVD 20/20`, `VISION 24/24`, `192K` needle PASS, `XID_DELTA=0` | [README.md](DeepSeek-V4.1-Flash%20Hyperflare-tp2-mxfp4-dcp2-experimental-20261217/README.md) |
| [DeepSeek-V4.1-Flash Hyperflare-tp2-exl3-20261202](DeepSeek-V4.1-Flash%20Hyperflare-tp2-exl3-20261202/README.md) | 2026-12-02 (**Wave 23**) | **TP2**, 450 W | `8` slots, **`2.72M` KV** (`HOT=330` VMM-DP); **450 W prefill:** `8K–256K` `18.3K–20.7K tok/s`; **450 W decode:** `32K` C1/C4/C8 `269.2 / 626.6 / 891.9`, `128K` `257.7 / 625.0 / 849.2 tok/s` | Diffbot EXL3 3-bit expert pack on Hyperflare (`1017` + WARMIND 1.3 DUO), `242/242` dense-number recall, `6/6` NIAH incl. `253K`, `XID_DELTA=0` | [`flare-linux-amd64.tgz`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202), [EXPORT.md](DeepSeek-V4.1-Flash%20Hyperflare-tp2-exl3-20261202/EXPORT.md) |

## NVIDIA Hyperflare: GLM-5.3-Flash

| Release | Date | Hardware / TP | Key numbers | Highlights | Get it |
| --- | --- | --- | --- | --- | --- |
| [GLM-5.3-Flash Hyperflare-tp3-20261116](GLM-5.3-Flash%20Hyperflare-tp3-20261116/README.md) | 2026-11-16 | TP3 (`DCP=3`) & TP2 (`DCP=2`), 450 W | **TP3:** `32` slots, `14.93M` KV, `32K` C1/C8/C32 `290 / 879 / 1,828 tok/s`; **TP2:** `8` slots, `3.11M` KV, C1/C8 `245 / 750 tok/s` | GLM-5.3-Flash (NVIDIA FP4-Local) with export-time VRAM reclaim (`+14%` KV TP3, `+40%` TP2), text + images, `128K`/`900K` retrieval PASS | [EXPORT.md](GLM-5.3-Flash%20Hyperflare-tp3-20261116/EXPORT.md) |

## Archive

All earlier builds — including upstream-main A/B proofs, Wave 1–31.5 DeepSeek-V4.1-Flash TP3/TP2 releases, earlier GLM-5.3-Flash builds, and legacy vLLM Kraken/Jovian recipes — are preserved in **[ARCHIVE.md](ARCHIVE.md)**.
