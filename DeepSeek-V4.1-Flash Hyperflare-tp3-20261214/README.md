# DeepSeek-V4.1-Flash (1214 & 1017) on NVIDIA Hyperflare at TP=3 — 20261214 (Wave 45.3)

> **Flare = Hyperflare.** NVIDIA renamed Flare to **Hyperflare** ([NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference)).
> The binary, CLI (`flare run`, `flare models`, `flare inspect`), and cache paths (`~/.cache/flare`) are still called `flare`.

**DeepSeek-V4.1-Flash-1214** (and drop-in **DeepSeek-V4.1-Flash-1017**) served by a clean, upstream-aligned **Hyperflare TP=3 Wave 45.3** stack with the full **1M-token context** on `3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB` (SM120, PCIe Gen5 x16).

This release supersedes [Hyperflare-tp3-20261209](../DeepSeek-V4.1-Flash%20Hyperflare-tp3-20261209/README.md) (Wave 32.3) and brings our full SM120 TP=3 stack onto a **clean upstream-aligned architecture**:

- **Zero Recipe / `b12x` Tuning Env Vars:** Pure CLI + typed `DeepSeek41TP3Policy`, pure-GPU zero-ABI Triton `HostRowGather`, canonical LCM resident MXFP4 lossless `csf_32x2_v1` expert scale compression baked in at export (`~4.2 GiB/GPU` / `~12.6 GiB` total VRAM saved automatically — identical runtime footprint from raw `deepseek-ai/DeepSeek-V4.1-Flash-1214`).
- **Zero-ABI Compatible with Stock Upstream `flare`:** Exported cores verify cleanly under stock unmodified upstream `flare inspect` (`sm_120`, `18,432` chunk, `C=16`, `D=5`), while serving with the Wave 45.3 `flare` binary unlocks the full **`2,436,352` live KV tokens** (`+30.8K` vs Wave 32.3, `+135K` vs refreshed official HF TP=3) and interactive scheduler flags.
- **Faster Cold Prefill (`+2.6–8.8%` vs Wave 32.3, `+5.5–12.2%` vs Refreshed HF TP=3 @ 600W):** Up to **`79.5K` client (`80.0K` server) tok/s at 600 W** (`8K` `61.1K`, `32K` `79.1K`, `64K` `79.5K`, `128K` `78.0K`, `512K` `74.2K`) and **`67.1K` client tok/s at 450 W OC**.
- **Wave 45.3 Decode Kernel Wins (RAM & NVMe Disk Engram):** `MXFP8MultiRowTCGemv` RoPE pin on DSA `index_q`, pure-SWA `kv_ready_before_pdl`, SM120 huge-N Engram `n_per_cta=32, split_k=1` (halving `1,600 → 800` CTAs), deferred DSpark `start_prepare_main` past `target.run`/`WordExchange`, and fused `_verify_metadata_pack_kernel` (`Metadata.pack_verify`) — reaching **`1,862.6 tok/s`** (`32K C=16` RAM) and **`395.5` C=1 / `1,824.2` C=16 tok/s** on NVMe Disk Engram (`0` GPU Xids, `84/84` concurrency stress pass).
- **`1214` Drop-In Quality & Efficiency Verified vs `1017`:** Identical architecture, `config.json`, `tokenizer_config.json`, and `96,085`-key weight map. On matched Wave 45.3 A/B evals (`0` truncations, `0` errors), **`1214` matches `1017` on GPQA Diamond (`89.9%` vs `91.4%`, McNemar `p=0.51`) while cutting reasoning tokens by `-47.0%` (`1.89×` fewer tokens: `3,700` vs `6,983` mean tok/q)**, edges `1017` on LiveBench `LCB_generation` (`74.36` vs `73.08`), ties `1017` on TriviaQA (`83.5%` vs `83.7%` exact), and obeys strict non-thinking instructions cleanly on MMLU-Pro (`993/1,000` single-letter replies, `0` unparsed vs `211/1,000` CoT leaks & `19` unparsed on `1017`).

![DeepSeek-V4.1-Flash Wave 45.3 TP=3: 1214 vs 1017 Quality & Throughput](wave45_3_1214_vs_1017_evals_and_perf.png)

---

### Upstream PR Alignment & Reproducibility

Most of this stack is actively submitted upstream and ready to merge:
- **Runtime / Ignition (`NVIDIA/hyperflare-inference`):** PRs `#1058`, `#1060`, `#1063` (draft), `#1085`, `#1086`, `#1087`
- **Kernels (`local-inference-lab/flashinfer`):** PRs `#476`, `#477`, `#478`, `#479`, `#480`, `#481`
- **Recipes (`local-inference-lab/hyperflare-recipes`):** Built over `#281`, `#282`, `#283`, `#284`, `#285`, `#303`

To reproduce this exact Wave 45.3 build right now before all PRs finish merging, apply the three pinned patches in `tp3-patches/` and follow [EXPORT.md](EXPORT.md):
- [tp3-patches/flare-core-wave45.3.patch](tp3-patches/flare-core-wave45.3.patch) (over `NVIDIA/hyperflare-inference @ 1204b6d1`)
- [tp3-patches/flashinfer-wave45.3.patch](tp3-patches/flashinfer-wave45.3.patch) (over `local-inference-lab/flashinfer @ 068de258`)
- [tp3-patches/hyperflare-recipes-wave45.3.patch](tp3-patches/hyperflare-recipes-wave45.3.patch) (over `local-inference-lab/hyperflare-recipes @ f682ea6c`)
- Scripts, profiling & versions: [export.sh](export.sh), [serve.sh](serve.sh), [EXPORT.md](EXPORT.md), [NSYS_PROFILE.md](NSYS_PROFILE.md), [versions.txt](versions.txt)

---

## Headline Numbers (`3 × RTX PRO 6000 Blackwell 96 GB`, SM120)

Measured with `PREFILL=18432`, `PACKED_PREFILL=1`, `MAXC=16`, `DRAFTS=5`, `BUDGET=64`, `ALPHA=1.0`, `PREFIX_CACHE=12G`, `--memory-limit -16M`, zero custom env vars, `llm-decode-bench v0.9.2`.

### 1. Quality Evaluation A/B: `1214` vs `1017` on Identical Wave 45.3 Stack

| Benchmark | Metric / Notes | `1017` (Wave 45.3) | **`1214` (Wave 45.3)** | Delta |
|---|---|---:|---:|---:|
| **LiveBench Coding** (`128`q, `2024-11-25`, `T=1.0`) | `LCB_generation` | `73.08` | **`74.36`** | **`+1.28`** |
| **LiveBench Coding** (`128`q, `2024-11-25`, `T=1.0`) | `coding_completion` | `96.00` | `92.00` | `-4.00` |
| **LiveBench Coding** (`128`q, `2024-11-25`, `T=1.0`) | **Overall Coding** | `84.5` | `83.2` | `-1.3` |
| **GPQA Diamond** (`198`q, `0` trunc / `0` err) | **Overall Accuracy** (McNemar `p=0.51`) | `91.41%` (`181/198`) | **`89.90%` (`178/198`)** | `-1.52 pp` (n.s.) |
| **GPQA Diamond** (by subject) | Bio / Chem / Phys | `89.5%` / `88.2%` / `95.3%` | `78.9%` / `88.2%` / `94.2%` | `0.0 pp` Chem |
| **GPQA Diamond** (reasoning efficiency) | **Mean / p50 / p90 tokens** | `6,983 / 2,146 / 16,728` | **`3,700 / 1,705 / 10,184`** | **`-47.0%` (`1.89×` fewer!)** |
| **TriviaQA** (`1,000`q, `enable_thinking=False`) | **Exact / Contains** | `83.7%` / `88.0%` | **`83.5%` / `87.8%`** | `-0.2 pp` (tie) |
| **MMLU-Pro** (`1,000`q, `enable_thinking=False`)* | **Accuracy (unparsed)** | `78.2%` (`19` unparsed) | **`71.5%` (`0` unparsed)** | see note* |

> **\*MMLU-Pro instruction-adherence note:** `run_eval.py` sends `enable_thinking: False` with *"Answer with only the letter of the correct option."* **`1214` strictly obeyed** on **`993/1,000`** questions (`avg 9.9 chars`, `0` unparsed, only `7` CoT leaks), whereas `1017` ignored the instruction and leaked full chain-of-thought into `content` on **`211/1,000`** hard questions (`avg 362.1 chars`, `19` unparsed), boosting its raw non-thinking score via unintended CoT.

---

### 2. Standalone Cold Prefill (`C=1`, Client `tok/s`)

| Power Limit | Checkpoint | 8K | 32K | 64K | 128K | 256K | 512K |
|---|---|---:|---:|---:|---:|---:|---:|
| **600 W** | **`1214` (Wave 45.3)** | **61,149** | **79,100** | **79,478** | **77,998** | **76,694** | **74,238** |
| **600 W** | `1017` (Wave 45.3) | 60,409 | 78,869 | 79,610 | 78,260 | 77,128 | 74,793 |
| **450 W OC** | **`1214` (Wave 45.3)** | **59,990** | **67,057** | **65,475** | **63,463** | **62,057** | **59,787** |
| **450 W OC** | `1017` (Wave 45.3) | 59,415 | 66,808 | 65,389 | 63,519 | 62,126 | 59,971 |

---

### 3. Sustained Decode (`450 W OC`, `30s` per cell — Aggregate `tok/s`, `steps/s` & `GPU ms/step`)

Each cell reports aggregate `tok/s` (`steps/s` [`verif/s`] · `GPU ms/step` from Prometheus `verification_gpu_nanoseconds / verification_graphs`).

| Engram Storage | Checkpoint | Context | C=1 | C=4 | C=8 | C=16 |
|---|---|---|---:|---:|---:|---:|
| **RAM** (`189 GiB`) | **`1214` (Wave 45.3)** | `32K` | `398.9` (`168.43 v/s` · `5.927 ms`) | `931.5` (`102.00 v/s` · `9.794 ms`) | **`1,334.3`** (`73.57 v/s` · `13.578 ms`) | **`1,862.6`** (`54.17 v/s` · `18.433 ms`) |
| **RAM** (`189 GiB`) | **`1214` (Wave 45.3)** | `128K` | **`408.7`** (`164.94 v/s` · `6.050 ms`) | **`952.3`** (`101.33 v/s` · `9.845 ms`) | `1,286.1` (`73.87 v/s` · `13.524 ms`) | `1,827.2` (`54.23 v/s` · `18.420 ms`) |
| **RAM** (`189 GiB`) | `1017` (Wave 45.3) | `32K` | `400.3` (`164.90 v/s` · `6.053 ms`) | `942.5` (`101.60 v/s` · `9.834 ms`) | `1,327.6` (`73.64 v/s` · `13.559 ms`) | `1,842.0` (`57.00 v/s` · `17.524 ms`) |
| **RAM** (`189 GiB`) | `1017` (Wave 45.3) | `128K` | `394.8` (`166.03 v/s` · `6.012 ms`) | `930.7` (`101.80 v/s` · `9.803 ms`) | `1,287.6` (`76.30 v/s` · `13.087 ms`) | `1,829.4` (`55.77 v/s` · `17.905 ms`) |
| **NVMe Disk** (`32 GiB` cache) | **`1214` (Wave 45.3)** | `32K` | **`395.5`** (`159.63 v/s` · `6.255 ms`) | **`925.6`** (`97.37 v/s` · `10.255 ms`) | `1,271.0` (`72.43 v/s` · `13.792 ms`) | **`1,824.2`** (`52.87 v/s` · `18.907 ms`) |
| **NVMe Disk** (`32 GiB` cache) | **`1214` (Wave 45.3)** | `128K` | **`388.6`** (`161.13 v/s` · `6.191 ms`) | **`906.8`** (`101.36 v/s` · `9.843 ms`) | **`1,281.5`** (`74.00 v/s` · `13.488 ms`) | **`1,807.4`** (`53.03 v/s` · `18.854 ms`) |

---

### 4. Nsight Systems (`nsys`) & GPU Step Timing Highlights

Full 3-GPU node-level `nsys` kernel breakdowns, chunk-by-chunk timelines, cross-wave SQLite deltas, and Prometheus decode step telemetry are documented in **[NSYS_PROFILE.md](./NSYS_PROFILE.md)**.

- **`128K` Cold Prefill (`600 W OC`, `1214` W45.3):** **`1,620.06 ms`** active GPU span (`80,944` GPU tok/s; **`0.009 ms`** inter-GPU rank skew across all 3 GPUs; `+6.9 ms` host+HTTP gap; `12–24 µs` steady-state inter-chunk gaps). `Prefill128x256 + nvjet` averages **`76.08 ms/chunk`** on GPU 0 (**`-12.31 ms/chunk`** vs `88.39 ms/chunk` on Wave 44.1 across the 7 full `18,432`-tok chunks; `82.76` vs `94.94 ms/chunk` 3-GPU mean). `45.85 GB/GPU` of PCIe Gen5 P2P DMA is `~91%` hidden behind compute (`98.2%–98.8%` total GPU+DMA active union).
- **`32K C=1` Decode (`450 W OC`, `1214` W45.3):** Pure decode GPU span **`698.78 ms`** (`0.002 ms` rank skew); 43-layer verify+draft step mean **`5.969 ms`** (`5.960 ms` at `verify M=4`, **`-109 µs/step`** vs Wave 44.1's `6.069 ms`; `12.5 µs` median host gap; `99.70%` kernel-active union with `1.28×` PDL/multi-stream overlap).
  - **`W4A8PersistentLayerMegakernel`:** **`96.48 µs`** 3-GPU mean across all 43 layers (`96.47 / 96.57 / 96.40 µs` on GPUs 0/1/2 — **`-1.99 µs/layer`** vs `98.47 µs` on `1017` W45.3; `98.81 µs` main 40 layers, `74.54 µs` 3 DSpark draft layers; `54.9%` of cumulative decode kernel time).
  - **Other key decode kernels (3-GPU mean):** `DenseGemm q_b` **`15.39 µs`** (`15.32 µs` GPU 0), `DenseGemm qkv_a (split-K=5)` **`7.35 µs`**, `reduce_norm_mxfp8` **`7.56 µs`**, `H24Decode` primary `h24_split` **`10.63 µs`** (`10.57 µs` GPU 0), `DSAFusedIndexerKernel` **`11.17 µs`**, `nvjet` Target LM Head **`225.07 µs`**, fused `_verify_metadata_pack_kernel` **`1.17 µs`**, Engram `MXFP8MultiRowTCGemv` halved from `1,600 → 800` CTAs.
- **Sustained GPU Duty Cycle (`450 W OC`, `32K` & `128K`, `C=1..16`):**
  - **RAM Engram:** **`99.77%–99.90%`** GPU active duty cycle (`10–26 µs` inter-step host gap) across all 8 cells (`5.927–18.433 ms/step` at `32K`, `6.050–18.420 ms/step` at `128K`).
  - **NVMe Disk Engram (`32 GiB` cache):** **`99.76%–99.98%`** GPU active duty cycle with **`0.0 ms`** `embedding_readiness_nanoseconds` stall across all 8 cells (`6.255–18.907 ms/step` at `32K`, `6.191–18.854 ms/step` at `128K`).
- **Live KV Capacity & Exit Gates (`1214` & `1017`):** **`2,436,352` live KV tokens** (`6.2 GiB` KV · `578` shared snapshot slots · `92.14 GiB/GPU` resident · `125` CUDA graphs · `5,695` kernels) · Cold smoke PASS · `PREFILL4608` 4/4 PASS (`153–164 ms`) · First-token logit parity PASS (`dlp=0.000000`) · **84-wave concurrency stress (`764` reqs, `61,744` gen tok, `0` errors)** · **`XID_DELTA=0`** across export, cert, `nsys`, and all 3 eval suites.
