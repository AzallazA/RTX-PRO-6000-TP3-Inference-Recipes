# Exporting & Serving the DS41 TP3 2026-12-04 (Wave 27 v2) Package

This release uses the **Wave 27 v2 Hyperflare `v0.5.0+` stack** (consolidating Waves 24, 25, 26, and 27 v2) — keeping **All-Resident `HOT=384` (`384/384` experts in VRAM across all 40 layers, zero host-parked experts!)** as the **default** build at **`2,665,088` live KV tokens (`6.8 GiB`) / `630` shared snapshot slots** with a sub-900 MiB **`pool0 = 896.00 MiB`** (`0.03 MiB` strip-packing slack), `94,322.00 MiB` symmetric core fixed mappings (`-70 MiB/rank` vs Wave 23), `4` prefill + `20` spec lazy graph caches (`77 MiB` reserve), `PREFILL=18432`, `B12X_PCIE_DMA_AG_PHASE_LOCK=1`, zero-copy `piece_slice` `cr_mlp_1`, `WOB_DOUBLE_BUF=1`, `B12X_PCIE_BF16_TWOSHOT_TP3=1`, `B12X_DSA_MQ_MERGE_SPLIT=1`, BRRR `w27_clean_lag6` (`0 B` stack), WARMIND 1.3 DUO Triton steering, and upstream `#727/#728/#729`:
- **Runtime / Ignition:** [`AzallazA/hyperflare-inference@v0.5.0-tp3-20261204`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261204) (`177a114a`, includes prebuilt **`flare-linux-amd64.tgz`** + `SHA256SUMS.txt`).
- **Kernels (`b12x`):** [`AzallazA/flashinfer@tp3-20261204`](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261204) (`d8e76093`) — or apply `tp3-patches/b12x-tp3-20261204.patch` to `local-inference-lab/flashinfer @ 0d48af53`.
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + `tp3-patches/hyperflare-recipes-tp3-20261204.patch` (`241a72a2`).

## 1. Requirements

- **GPUs:** 3 × RTX PRO 6000 Blackwell 96 GB (SM120), PCIe Gen5 x16 (tested at **450 W PL**, persistence mode on, ECC off, PCIe ACS off; do **not** lock `-lmc` under a power limit).
- **Host RAM:** 256 GB minimum for `ENGRAM_RAM=1` (~218 GiB committed at `PREFIX_CACHE=12G`; use `ENGRAM_RAM=layer1` or `ENGRAM_RAM=0` with `#566/#70` disk lookahead prefetch for lower RAM — disk mode achieves **`51.3K / 50.9K tok/s`** server prefill at `64K / 128K` with **`29.17s`** boot!).
- **Disk:** ~1.1 TB free (checkpoint ~510 GB, package ~469 GiB, tuning/forward cache 60–90 GB).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.3` (`/usr/local/cuda`, CUDA 13.1+ required for SM120 BRRR), Python `3.12`, Rust `1.93+` (only if building `flare` from source; prebuilt `flare-linux-amd64.tgz` needs no Rust toolchain), `uv` `0.11+`, `ulimit -l unlimited` (see [versions.txt](versions.txt)).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

## 2. Get the `flare` Serving Binary (Prebuilt Tarball or Source Build)

### Option A — Prebuilt Binary Tarball (Fastest)

Download `flare-linux-amd64.tgz` and `SHA256SUMS.txt` from [AzallazA/hyperflare-inference@v0.5.0-tp3-20261204](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261204):

```bash
mkdir -p flare-bin && cd flare-bin
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261204/flare-linux-amd64.tgz
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261204/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf flare-linux-amd64.tgz
./flare/flare --help
cd ..
```

### Option B — Build `flare` from Source

```bash
git clone --branch v0.5.0-tp3-20261204 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core
cargo build --locked --release --manifest-path flare-core/flare-cli/Cargo.toml
# Binary: flare-core/flare-cli/target/release/flare
```

## 3. Set Up Export Environment (Ignition, Heliopause, Recipes, and `b12x` Overlay)

Exporting a package requires Python + Ignition + the `flare_heliopause` extension from `flare-core`, plus patched `hyperflare-recipes` and `flashinfer`:

```bash
RECIPE_DIR=/path/to/this-folder
mkdir -p ds41-tp3-20261204 && cd ds41-tp3-20261204

# 1. Runtime / Ignition + Heliopause source (skip if cloned in Option B)
git clone --branch v0.5.0-tp3-20261204 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core

# 2. Upstream hyperflare-recipes @ 39c157a4 + Wave 27 v2 TP3 patch
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout 39c157a4
git -C hyperflare-recipes apply "$RECIPE_DIR/tp3-patches/hyperflare-recipes-tp3-20261204.patch"

# 3. FlashInfer / b12x (either clone AzallazA/flashinfer@tp3-20261204 OR apply patch to upstream 0d48af53)
git clone --branch tp3-20261204 --depth 1 https://github.com/AzallazA/flashinfer.git flashinfer
# Equivalent patch workflow:
#   git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
#   git -C flashinfer checkout 0d48af53
#   git -C flashinfer apply "$RECIPE_DIR/tp3-patches/b12x-tp3-20261204.patch"

# Python environment & Heliopause extension (required for export)
cd flare-core
uv sync --locked --extra prepare
cd ..
```

### Build the `b12x` Overlay

```bash
mkdir -p b12x-overlay/b12x
ln -s "$PWD/flashinfer/flashinfer/experimental/b12x" "$PWD/b12x-overlay/b12x_tree"
cat > b12x-overlay/b12x/__init__.py <<'PY'
import pathlib
_root = pathlib.Path(__file__).resolve().parent.parent / "b12x_tree"
__path__ = [str(_root)]
exec((_root / "__init__.py").read_text(), globals())
PY
```

## 4. Prepare the Checkpoint View & Optional WARMIND Sidecar

Download `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`1bae0e1088993b9b82de08f59de5be5a34e42170`, all 48 shards) and build the FP8-Engram checkpoint view:

```bash
./make_checkpoint_view.sh /path/to/DeepSeek-V4.1-Flash-1017 /path/to/views/ds41-1017-engram-fp8
```

Download the WARMIND steering sidecar (MIT, 684 KB — executed by WARMIND 1.3 DUO single-launch Triton steering kernel + steered fused-mHC + BRRR):
- Repo: [jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`
- File: `warmind-v1.1-orth4c-steering.safetensors` (`sha256: 68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`)

## 5. Export the Default Wave 27 v2 Package (`HOT=384` All-Resident, `PREFILL=18432`)

Wave 27 v2 compacts the shared Inductor graph capture pool below 900 MiB (`pool0 = 896.00 MiB`, `0.03 MiB` strip-packing slack), seeds aux-stream cuBLAS workspaces cleanly into `warmup_pool` when `trim_cublas` is active (`Core fixed = 94,322.00 MiB` identically on all 3 ranks, `-70 MiB/rank` vs Wave 23, `0.00 MiB` asymmetry), shrinks `Disposable` to `0.55 MiB`, and expands lazy graph caches to `4` prefill + `20` spec (`77 MiB` reserve) while lifting **`HOT=384` All-Resident** to **`2,665,088` live KV tokens (`6.8 GiB`) / `630` shared snapshot slots**, **`55.4K tok/s`** cold prefill, **`5.430 ms/g`** `32K C=1` decode, and **`1,850.8 tok/s`** sustained `32K C=16`!

### Pre-Flight Tips (for Smooth `HOT=384` Export)

1. **Free GPU VRAM & disk before starting:**
   - Stop any running `flare` server and check `nvidia-smi` — keep idle GPU usage minimal (`< 100 MiB/GPU`; close GPU-heavy desktop sessions if a compositor is holding hundreds of MiB on GPU 0–2).
   - Ensure `>= 150 GiB` free on `~/.cache/flare/packages` (`flare models gc` safely reclaims unreferenced blobs from prior failed/old exports without removing installed packages).
2. **Optional CPU-only dry run first (`0` GPU usage):**
   ```bash
   CUDA_VISIBLE_DEVICES="" B12X_OVERLAY="$PWD/b12x-overlay" \
   PYTHONPATH="$PWD/b12x-overlay:$PWD/flashinfer:$PWD/flare-core:$PWD/hyperflare-recipes" \
   IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python" \
   bash "$RECIPE_DIR/export.sh" --dry-run
   ```
3. **Pre-warm the shared `b12x` tuning cache first (mandatory on a cold cache):**
   `HOT=300` leaves `> 9 GiB` free per GPU so `b12x` can autotune every Wave 27 kernel cleanly; the subsequent `HOT=384` export then hits the warm tuning cache with minimal compilations.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export B12X_OVERLAY="$PWD/b12x-overlay"
export PYTHONPATH="$PWD/b12x-overlay:$PWD/flashinfer:$PWD/flare-core:$PWD/hyperflare-recipes"
export IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python"

# Step 5A (cold tuning cache only — run once to populate the shared b12x tuning cache):
CKPT=/path/to/views/ds41-1017-engram-fp8 \
HOT=300 PREFILL=18432 \
FLARE_EXPORT_TUNE_ONLY=1 \
bash "$RECIPE_DIR/export.sh"

# Step 5B — Default Wave 27 v2 All-Resident Build (HOT=384, 0 parked, 2,665,088 KV tokens / 630 snaps):
CKPT=/path/to/views/ds41-1017-engram-fp8 \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
bash "$RECIPE_DIR/export.sh"
```

> **Note:** `export.sh` automatically enables all SM120-gated Wave 24–27 v2 defaults: `HOT=384`, `GLOBAL_HOT_BUDGET=0`, `PARK=""`, `PREFILL=18432`, `SKIP_SUFFIX=6144,8448,9216,12288,15360,18432`, `PREFILL_GRAPHS=128..18432`, `ASYM_WG_DMA=1`, `DEFER_CR_MLP1=512`, `DEFER_CR_MLP1_ZERO_COPY=1`, `DEFER_L1_ENGRAM_LOOKUP=0`, `ENGRAM_SPLIT_MB_POOL=1`, `WOB_DOUBLE_BUF=1`, `DSA_PERSISTENT_MERGE_STATE_MAX_ROWS=16`, `B12X_PCIE_DMA_AG_PHASE_LOCK=1`, `B12X_PCIE_DMA_RS_PHASE_LOCK=0`, `B12X_PCIE_BF16_TWOSHOT_TP3=1`, `B12X_DSA_MQ_MERGE_SPLIT=1`, `B12X_MHC_POST_YNORM_CLUSTER4_MAX_M=41`, `B12X_MHC_RO_M8_K_STEPS=2`, `B12X_MHC_PREFILL_FUSE_PROJ=0`, `B12X_MLA_PREFILL_SWA32_PIPE=1`, `B12X_W4A8_P1_GROUP_N=12`, `B12X_W4A8_HOIST_SHIFTS=1`, `B12X_DSA_HIER_PREFILTER=1`, `B12X_DSA_STRAGGLER_BALANCE=1`, `B12X_DSA_HIER_MERGE_P1_SPLITS=4`, `BRRR_M_REGIME_SPLIT=1`, `BRRR_DENSE_L2_REUSE=1`, `BRRR_GATE_TG_INNER=1`, `BRRR_NATIVE_PTR_STEP=1`, `BRRR_R2_LAG_MAX=6`, `BRRR_E2M1_NOMASK=0`, `MOE_RESERVE_SMS=0`, `B12X_PCIE_DMA_MEMOP_SYNC=1`, `DRAFT_HEAD_QUANT=nvfp4`, `TUNING_MARGIN_MIB=128`, `FLARE_EXPORT_FORWARD_WORKERS=6`, and `FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=768`. Omit `STEERING=...` to export a plain unsteered package. If forward-capture parallelism hits VRAM limits on a host with a desktop compositor occupying GPU memory, lower `FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3`.

### 5a. Tuning `HOT` or `PREFILL` Chunk Size for Even More KV Capacity

Every **`-1` expert in `HOT`** frees **`~112 MiB/GPU`** (**`~+127K` KV tokens** across TP3), and `export.sh` automatically re-enables `PARK=20-39`, `GLOBAL_HOT_BUDGET=1`, and `BRRR_PARKED_HOT_R1P=2` whenever you pass `HOT < 384`. Dropping **`PREFILL`** further shrinks `pool0` and removes the largest prefill graphs:

| Configuration (`export.sh` overrides) | Resident Experts (L20–39) | Live KV Tokens | Concurrent Capacity / Notes |
|---|---:|---:|---|
| **`HOT=384 PREFILL=18432` *(Wave 27 v2 default)*** | **`384/384` (`100%`, 0 parked)** | **`2,665,088`** *(measured, `630` snaps)* | Zero cold-expert PCIe stalls; fits **`16× 128K` concurrently** or `2× 1M`, `53–55K` prefill |
| `HOT=384 PREFILL=15360` | `384/384` (`100%`, 0 parked) | **`~3.0M`** *(est.)* | Zero parked experts + lower `pool0` |
| `HOT=375 PREFILL=18432` | `375/384` (`97.7%`, global) | **`~3.8M`** *(est.)* | Full `18K` prefill + `+1.1M` extra KV over default (`GLOBAL_HOT_BUDGET=1` auto) |
| `HOT=365 PREFILL=18432` | `365/384` (`95.1%`, global) | **`~5.1M`** *(est.)* | Full `18K` prefill + `~5.1M` KV |
| `HOT=355 PREFILL=18432` | `355/384` (`92.4%`, global) | **`~6.3M`** *(est.)* | Maximum multi-tenant KV at full `18K` prefill |

> **Tip:** Always keep `PREFILL` a multiple of `768` on TP3 (supported presets with auto-configured `PREFILL_GRAPHS` and `SKIP_SUFFIX`: `18432`, `15360`, `12288`, `9216`, `7680`).

## 6. Serve

```bash
# Default: both FP8 Engram tables in host RAM (2,665,088 KV tokens / 630 shared snapshots @ HOT=384, ~44.2s boot)
FLARE=/path/to/flare ./serve.sh

# Hybrid / low-RAM: layer 1 in RAM, layer 14 on NVMe with #566+#70 graph-driven lookahead prefetch (32 GiB cache)
FLARE=/path/to/flare ENGRAM_RAM=layer1 ./serve.sh

# Full NVMe disk Engram with #566+#70 lookahead prefetch + #561 io_uring (32 GiB cache, ~29.2s boot, 51.3K srv prefill)
FLARE=/path/to/flare ENGRAM_RAM=0 ./serve.sh

# Dry run (prints memory plan, KV tokens, and snapshot slots without creating a CUDA context or allocating GPU memory)
FLARE=/path/to/flare ./serve.sh --dry-run

# Dry run with explicit per-GPU free-memory assumption (useful even when GPUs are busy)
FLARE=/path/to/flare ./serve.sh --dry-run --dry-run-free-memory 95GiB
```

### Optional: WARMIND Adaptive Gateway (`:15016 → :15015`)

Wave 27 natively exposes `core_parameters.steering_scale` (`#505`) on `/v1/models`, `/v1/chat/completions`, and `/v1/messages`, executes steering through the **WARMIND 1.3 DUO** single-launch Triton kernel (bit-exact `s == 0.0` `uint16` bypass), and preserves `#655` 1-shot cold-boot snapshot discovery + lifecycle cleanup so **WARMIND 1.3 DUO passes from cold boot and after `> 35s` idle with zero warmups**:

```bash
python3 /path/to/WARMIND/warmind_gateway.py \
  --upstream http://127.0.0.1:15015 \
  --host 127.0.0.1 --port 15016 \
  --model DeepSeek-V4.1-Flash --scale 1.0
```
