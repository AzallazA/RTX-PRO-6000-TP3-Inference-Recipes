# Exporting & Serving the DS41 EXL3 TP2 2026-12-02 (Wave 23) Package

This release runs **DeepSeek-V4.1-Flash-1017 (Diffbot EXL3 3-bit)** on the **unified Wave 23 Hyperflare `v0.5.0+` stack** at TP=2 (`2 × RTX PRO 6000 Blackwell 96 GB`), delivering **`2,723,328` live KV tokens** (`+320K` / `+13.3%` vs Wave 21.1), **`644` shared snapshot slots** (`2.39×` Nov 24), **`20.5–20.8K tok/s` prefill** (`PREFILL=15360`, flat out to `256K`), **`269.2 tok/s` @ `32K C=1` & `891.9 / 849.2 tok/s` @ `32K/128K C=8` decode**, a **`60 s` `64K C=8 ALPHA=1.0` soak at `873.8 tok/s` (`3,214` verif graphs, `0` errors)**, and a **single WARMIND 1.3 DUO package**:

- **Runtime / Ignition (REUSED 100% UNMODIFIED from TP3 Wave 23):** [`AzallazA/hyperflare-inference@v0.5.0-tp3-20261202`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202) (`77e58539`, includes prebuilt **`flare-linux-amd64.tgz`** + `SHA256SUMS.txt` — **no separate TP2 binary release needed!**).
- **Kernels (`b12x`, REUSED 100% UNMODIFIED from TP3 Wave 23):** [`AzallazA/flashinfer@tp3-20261202`](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261202) (`784435d1`, branch `tp3-20261202` — **no separate TP2 FlashInfer commit or `b12x` delta patch needed!** All SM120 TP2/TP3 PCIe coherence fences and Wave 23 kernels are already unified).
- **Recipes / EXL3 kernels (ONLY 1 clean commit on top of TP3 Wave 23!):** `local-inference-lab/hyperflare-recipes @ 39c157a4` + `tp3-patches/hyperflare-recipes-tp2-exl3-20261202.patch` (`1097218b`), or apply `tp3-patches/hyperflare-recipes-tp2-exl3-20261202-delta.patch` (`35 KiB`) cleanly onto a TP3 Wave 23 (`406c7c51`) checkout.

## 1. Requirements

- **GPUs:** `2 × RTX PRO 6000 Blackwell 96 GB` (SM120, PCIe Gen5 x16, tested at **450 W PL**).
- **Host RAM:**
  - `~151 GiB` RSS for `ENGRAM=ram` (both int4 Engram tables in host RAM, `42.2 s` cold / `39.2–40.2 s` warm boot).
  - `~110 GiB` RSS for `ENGRAM=one` (layer 1 in RAM, layer 14 on NVMe with `4 GiB` row cache + `#566/#70` lookahead prefetch, `35.2 s` boot, verified `0.979` top-1 / `0` miss / `0` prefetch errors).
  - `~64 GiB` RSS for `ENGRAM=disk` (both tables on NVMe with `4 GiB` row cache + lookahead prefetch).
- **Disk:** `~650 GB` free (Diffbot EXL3 pack + exported package + tuning cache).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.1+` (tested with CUDA `13.3` at `/usr/local/cuda`), Python `3.12`, Rust `1.93+` (only if building `flare` from source; prebuilt `flare-linux-amd64.tgz` requires no Rust toolchain), `uv` `0.11+`, `ulimit -l unlimited` (see [versions.txt](versions.txt)).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

## 2. Get the `flare` Serving Binary (Reuses `v0.5.0-tp3-20261202` Unmodified)

### Option A — Prebuilt Binary Tarball (Fastest)

Download `flare-linux-amd64.tgz` and `SHA256SUMS.txt` from [AzallazA/hyperflare-inference@v0.5.0-tp3-20261202](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261202):

```bash
mkdir -p flare-bin && cd flare-bin
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261202/flare-linux-amd64.tgz
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261202/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf flare-linux-amd64.tgz
./flare/flare --help
cd ..
```

### Option B — Build `flare` from Source

```bash
git clone --branch v0.5.0-tp3-20261202 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core
cargo build --locked --release --manifest-path flare-core/flare-cli/Cargo.toml
# Binary: flare-core/flare-cli/target/release/flare
```

## 3. Set Up Export Environment (Ignition, Heliopause, Patched Recipes, and Unified `b12x` Overlay)

Exporting a package requires Python + Ignition + `flare_heliopause` from `flare-core @ v0.5.0-tp3-20261202`, unified `AzallazA/flashinfer @ tp3-20261202` (`784435d1`, unmodified!), and patched `hyperflare-recipes` (`1097218b`):

```bash
RECIPE_DIR=/path/to/this-folder
mkdir -p ds41-tp2-exl3-20261202 && cd ds41-tp2-exl3-20261202

# 1. Runtime / Ignition + Heliopause source (skip if cloned in Option B)
git clone --branch v0.5.0-tp3-20261202 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core

# 2. Upstream hyperflare-recipes @ 39c157a4 + Wave 23 TP2 EXL3 patch
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout 39c157a4
git -C hyperflare-recipes apply "$RECIPE_DIR/tp3-patches/hyperflare-recipes-tp2-exl3-20261202.patch"
# (If you already have a TP3 Wave 23 checkout at 406c7c51, apply only tp3-patches/hyperflare-recipes-tp2-exl3-20261202-delta.patch.)

# 3. Unified FlashInfer / b12x @ tp3-20261202 (784435d1 — zero TP2 patches needed!)
git clone --branch tp3-20261202 --depth 1 https://github.com/AzallazA/flashinfer.git flashinfer

# 4. Python environment & Heliopause extension (required for export)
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

## 4. Download Diffbot's EXL3 3-bit Pack & WARMIND Steering Sidecar

1. **Diffbot EXL3 3-bit Pack:** Download [diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) to `/path/to/DeepSeek-V4.1-Flash-1017-EXL3-3bpw` (no checkpoint view script is needed — export directly from the pack directory).
2. **WARMIND Steering Sidecar (recommended for a single WARMIND 1.3 DUO package):**
   - Repo: [jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`
   - File: `warmind-v1.1-orth4c-steering.safetensors` (`684,060 B`, `sha256: 68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`, MIT)

## 5. Export the Default Wave 23 TP2 Package (`HOT=330`, `PREFILL=15360`, WARMIND 1.3 DUO)

`export.sh` automatically sets `EXPORT_HOT=240` during `b12x` kernel tuning (leaving `~22.3 GiB` free VRAM per GPU during tuning and capture!) while recording the full VMM-DP `HOT=330` (`334.25` avg across 40 layers, `99.766%` route cov) layout into the exported package — so even a cold-cache export runs smoothly in one pass:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export FLARE_CORE="$PWD/flare-core"
export RECIPES_DIR="$PWD/hyperflare-recipes"
export B12X_OVERLAY="$PWD/b12x-overlay"
export IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python"

# Optional CPU-only verification before touching GPUs:
CKPT=/path/to/DeepSeek-V4.1-Flash-1017-EXL3-3bpw \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
bash "$RECIPE_DIR/export.sh" --dry-run

# Default Wave 23 TP2 WARMIND 1.3 DUO build (2,723,328 live KV tokens, 644 shared snapshots):
CKPT=/path/to/DeepSeek-V4.1-Flash-1017-EXL3-3bpw \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
bash "$RECIPE_DIR/export.sh"
```

> **Note:** `export.sh` enables all Wave 23 TP2 defaults automatically: `HOT=330`, `EXPORT_HOT=240`, `PARK=2-4,6-39`, `GLOBAL_HOT_BUDGET=1`, `PREFILL=15360`, `SKIP_SUFFIX=15360`, `PREFILL_GRAPHS=128..15360`, `ROW_SHARD_PREFILL=1`, `ROW_SHARD_ATTENTION=1`, `ZERO_REP_ATTENTION=1`, `WOA_SINGLE=1`, `PREFILL_GROUPS=1`, `PREFILL_SCRATCH_ROWS=4096`, `PREFILL_COLD_SIDE=1`, `MOE_PREFILL=do`, `MERGE_TOPK=1`, `MERGE_EPILOGUE=1`, `MERGE_ROPEQ=0`, `WEIGHT_PREPACK=1`, `COMPACT_ONESHOT=1`, `ENGRAM_PROJ_STREAM_DUAL=1`, `KV_SPLIT_GATHER=0`, `MLA_FUSE_MXFP8_WO=1`, `HOST_EMBED_MAX_CTAS=128`, `QKVA_TILE_M=32`, `QB_TILE_N=128`, `A16_QB=0`, `ENGRAM_LOW_PRIO=1`, `ENGRAM_PREFILL_CHUNK_ROWS=3072`, `WG_SCRATCH_VIEWS=1`, `DEFER_CR_MLP1=kv512`, `B12X_MHC_PREFILL_FUSE_PROJ=0`, `B12X_MLA_PREFILL_SWA32_PIPE=0`, `B12X_PCIE_DMA_COPY_MAX_GRID=128`, `B12X_PCIE_DMA_MEMOP_SYNC=1`, `B12X_PCIE_TWOSHOT_PULL=1`, `B12X_PCIE_DCP_GATHER_PULL=1`, `MOE_RESERVE_SMS=0`, `MAXC=8`, `DRAFTS=5`, `DRAFT_HEAD_QUANT=nvfp4`, `IMAGE_CONCURRENCY=1`, `STACK_LIMIT=144`, `HEADROOM_MIB=16`, and `STEERING_PLAIN_ID=1`. Omit `STEERING=...` to export an unsteered-only package. If you run both TP3 and TP2 on the same machine, pass `CONFIG=/path/to/tp2-config.toml` with a dedicated `package_cache` and `kernel_cache` so TP2 packages never collide with TP3.

### 5a. Tuning `HOT` or `PREFILL` for Higher KV Capacity

At TP=2, every `-1` expert in `HOT` across the 37 parked layers (`PARK=2-4,6-39`) frees `~234 MiB/GPU` (`~+275K` live KV tokens):

| Configuration (`export.sh` overrides) | Avg Hot Experts / Layer | Route Cov % | Live KV Tokens / Shared Snapshots | Notes |
|---|---:|---:|---:|---|
| **`HOT=330 PREFILL=15360` *(Wave 23 default)*** | **`334.25`** | **`99.766%`** | **`2,723,328` tok / `644` snaps** *(measured)* | Balanced default: `+320K` KV vs W21.1, `20.5–20.8K` prefill, `269.2` C1 / `891.9` C8 (`32K`) decode |
| `HOT=325 PREFILL=15360` | `~329.7` | `~99.71%` | `~4.0M` tok / `~950` snaps *(est.)* | High multi-tenant KV at full `15360` prefill |
| `HOT=320 PREFILL=15360` | `325.07` | `99.637%` | `~5.4M` tok / `~1,280` snaps *(est.)* | Maximum multi-tenant KV at `PREFILL=15360` |
| `HOT=330 PREFILL=8192` | `334.25` | `99.766%` | `~3.2M` tok / `~755` snaps *(est.)* | Lower `pool0` if you prefer a smaller prefill chunk |

> **Tip:** Always keep `PREFILL` a multiple of `512` on TP2 when `ROW_SHARD_PREFILL=1` (supported presets with auto-configured `PREFILL_GRAPHS` and `SKIP_SUFFIX`: `15360`, `12288`, `8192`, `4096`).

## 6. Serve

```bash
# Default: both int4 Engram tables in host RAM (~151 GiB RSS, ~42.2s cold / ~39.2-40.2s warm boot, 2,723,328 KV / 644 snaps)
FLARE=/path/to/flare ./serve.sh

# Low-RAM option: layer 1 in RAM, layer 14 on NVMe + 4 GiB row cache + #566/#70 lookahead prefetch (~110 GiB RSS, ~35.2s boot)
FLARE=/path/to/flare ENGRAM=one ENGRAM_CACHE=4GiB ./serve.sh

# Disk option: both int4 Engram tables on NVMe + 4 GiB row cache + #566/#70 lookahead prefetch (~64 GiB RSS)
FLARE=/path/to/flare ENGRAM=disk ENGRAM_CACHE=4GiB ./serve.sh

# CPU-only command check (prints resolved env & exact `flare run` command without touching GPUs)
./serve.sh --dry-run

# GPU memory plan check (invokes `flare run --dry-run` to print KV tokens and snapshot slots without starting HTTP)
FLARE=/path/to/flare ./serve.sh --plan
```

### Optional: WARMIND 1.3 DUO & Adaptive Gateway (`:15016 → :15015`)

A single exported WARMIND 1.3 DUO package natively serves both unsteered (`core_parameters.steering_scale = 0.0`, default bit-exact `uint16` bypass) and steered (`core_parameters.steering_scale = 1.0`) requests on the same endpoint, and passes cold-boot and `> 35s`-idle DUO verification with zero warmups.

To also expose `warmind` / `warmind-auto` / `stock` aliases via [jcartu/WARMIND](https://github.com/jcartu/WARMIND) (`9c5c571`), launch `serve.sh` with `--gateway`:

```bash
FLARE=/path/to/flare \
WARMIND_GW_SCRIPT=/path/to/WARMIND/serve/warmind_gateway.py \
./serve.sh --gateway
```
