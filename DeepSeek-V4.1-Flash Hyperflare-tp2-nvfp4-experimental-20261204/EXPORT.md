# Reproducing the Experimental Full NVFP4 Stock-Weight DS41 TP2 Build (2026-12-04)

This guide reproduces the **`gb202-tp2-202612041656`** experimental study package (`HOT=251`, `93.88%` global-DP route coverage in VRAM, `1,135,872` live KV tokens, disk-backed FP8 Engram + `32 GiB` row cache + lookahead prefetch, single WARMIND 1.3 DUO package) directly from the official stock NVFP4 `DeepSeek-V4.1-Flash-1017` checkpoint — **zero re-quantization required**.

## 1. Hardware & Host Requirements

- **GPUs:** `2 × RTX PRO 6000 Blackwell 96 GB` (SM120, PCIe Gen5 ×16, tested at `450 W` PL, PCIe ACS off, PCIe MRRS `4096 B`).
- **Host RAM:** `256 GB` DDR5 recommended (`~157 GiB` used / `~94 GiB` available at serve time with `ENGRAM=disk` + `32 GiB` row cache + `92.4 GiB` cold experts + `7 GiB` host prefix cache).
  - For `ENGRAM=one` or `ENGRAM=ram` with full FP8 Engram tables (`188.8 GiB`), `384–512 GB` host RAM is required.
- **Disk:** `~750 GB` free NVMe space (stock checkpoint + exported package + kernel/tuning cache; PCIe Gen5 NVMe strongly recommended for `ENGRAM=disk`).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.1+` (tested with CUDA `13.3` at `/usr/local/cuda`), Python `3.12`, `uv` `0.11+`, `ulimit -l unlimited` (Rust `1.93+` only if building `flare` from source).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

## 2. Get the Prebuilt `flare` Serving Binary

### Option A — Prebuilt Tarball (Fastest)

Download `flare-linux-amd64.tgz` and `SHA256SUMS.txt` from [AzallazA/hyperflare-inference@v0.5.0-tp2-nvfp4-experimental-20261204](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp2-nvfp4-experimental-20261204):

```bash
mkdir -p flare-bin && cd flare-bin
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp2-nvfp4-experimental-20261204/flare-linux-amd64.tgz
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp2-nvfp4-experimental-20261204/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf flare-linux-amd64.tgz
./flare/flare --help
cd ..
```

### Option B — Build `flare` from Source

```bash
git clone --branch v0.5.0-tp2-nvfp4-experimental-20261204 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core
cargo build --locked --release --manifest-path flare-core/flare-cli/Cargo.toml
# Binary: flare-core/flare-cli/target/release/flare
```

## 3. Set Up the Export Environment

```bash
STUDY_DIR=/path/to/DeepSeek-V4.1-Flash\ Hyperflare-tp2-nvfp4-experimental-20261204
mkdir -p ds41-tp2-nvfp4-exp && cd ds41-tp2-nvfp4-exp

# 1. Runtime / Ignition + Heliopause source (skip if cloned in Option B)
git clone --branch v0.5.0-tp2-nvfp4-experimental-20261204 --depth 1 \
  https://github.com/AzallazA/hyperflare-inference.git flare-core

# 2. Upstream hyperflare-recipes @ 39c157a4 + experimental TP2 stock-NVFP4 patch
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout 39c157a4
git -C hyperflare-recipes apply "$STUDY_DIR/patches/hyperflare-recipes-tp2-nvfp4-experimental-20261204.patch"

# 3. FlashInfer / b12x kernels
git clone --branch tp2-nvfp4-experimental-20261204 --depth 1 \
  https://github.com/AzallazA/flashinfer.git flashinfer

# 4. Python environment & Heliopause extension
cd flare-core
uv sync --locked --extra prepare
cd ..

# 5. Build the b12x overlay
mkdir -p b12x-overlay/b12x
ln -s "$PWD/flashinfer/flashinfer/experimental/b12x" "$PWD/b12x-overlay/b12x_tree"
cat > b12x-overlay/b12x/__init__.py <<'PY'
import pathlib
_root = pathlib.Path(__file__).resolve().parent.parent / "b12x_tree"
__path__ = [str(_root)]
exec((_root / "__init__.py").read_text(), globals())
PY
```

## 4. Download Stock Checkpoint & Optional WARMIND Sidecar

1. **Stock NVFP4 Checkpoint:** Download [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (full NVFP4 weights + FP8 Engram tables) to `/path/to/DeepSeek-V4.1-Flash-1017`.
2. **Optional WARMIND 1.3 DUO Steering Sidecar:** Download `warmind-v1.1-orth4c-steering.safetensors` (`sha256: 68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`, MIT) from [jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar). Omit `STEERING=` for an unsteered-only package.

## 5. Export the TP2 Package

> **Isolated TP2 Config Recommended:** If you also run TP3 on the same host, pass `CONFIG=/path/to/tp2-config.toml` pointing `package_cache` and `kernel_cache` to dedicated directories so TP2 packages/caches never collide with TP3.

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export FLARE_CORE="$PWD/flare-core"
export RECIPES_DIR="$PWD/hyperflare-recipes"
export B12X_OVERLAY="$PWD/b12x-overlay"
export FLASHINFER_ROOT="$PWD/flashinfer"
export IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python"

# CPU-only sanity check before touching GPUs:
CKPT=/path/to/DeepSeek-V4.1-Flash-1017 \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
bash "$STUDY_DIR/export.sh" --dry-run

# First cold-cache export (EXPORT_HOT=120 keeps ample VRAM headroom during b12x tuning):
CKPT=/path/to/DeepSeek-V4.1-Flash-1017 \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
HOT=251 EXPORT_HOT=120 \
bash "$STUDY_DIR/export.sh"
```

- **Tip for cached re-exports (e.g., testing `HOT=247` for `~2.7M` KV):** Once all `2,133` `b12x` tuning plans are cached, pass `EXPORT_HOT=200` (frees `~103 GiB` host RAM and `~19 GiB/GPU` VRAM, admitting `2` parallel forward compile workers).
- **Note on post-compile `Load and warm`:** If `Load and warm compiled forwards` ever pauses after a long first-time `Compile model forwards` pass (`47/47`), restart the exact same command — with `missing 0` forwards, `Load and warm` → graph capture → export finishes in `~6–9 min`.

### Tuning `HOT` for More KV Capacity

| `HOT` | Global-DP Route Cov | Cold Miss Rate | Approx. Live KV Tokens (`HEADROOM=64`) |
|---:|---:|---:|---:|
| `251` *(default)* | `93.88%` | `6.12%` | **`1,135,872`** *(measured)* |
| `247` | `93.46%` | `6.54%` | **`~2.69M`** (`2.75M` @ `H=16`) |
| `240` | `92.69%` | `7.31%` | **`~4.7M`** |

## 6. Serve the Exported Package

```bash
# Dry-run (prints exact env + flare run argv):
FLARE="$PWD/flare-bin/flare/flare" \
PACKAGE=/path/to/exported/gb202-tp2-... \
bash "$STUDY_DIR/serve.sh" --dry-run

# Serve (disk Engram + 32 GiB row cache + lookahead prefetch, 1.14M KV, C=8):
FLARE="$PWD/flare-bin/flare/flare" \
PACKAGE=/path/to/exported/gb202-tp2-... \
bash "$STUDY_DIR/serve.sh"
```

> **Important Non-BRRR Serve Flags (already set by `serve.sh`):**
> - `FLARE_CUDA_STACK_LIMIT=128` (`MoEDynamicKernelSilu` requires `128 B` thread stack).
> - `FLARE_ENGINE_HEADROOM_MIB=64`, `FLARE_LAZY_SPEC_CACHE_SLOTS=8`, `FLARE_LAZY_SPEC_SLOT_CAP_MIB=12` (non-BRRR speculative graphs are `~8–10 MiB` each vs `3.1 MiB` for BRRR; prevents `cuGraphInstantiateWithFlags` OOM at `C=4..8`).
> - If using a locally generated signing key in an isolated `CONFIG`, pass `PUBLISHER_KEYS=/path/to/development-publisher.json`.
