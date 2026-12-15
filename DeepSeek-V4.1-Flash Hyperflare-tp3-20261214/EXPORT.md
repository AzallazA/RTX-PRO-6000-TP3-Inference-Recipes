<!-- Version 2026-12-15. Optional V4.1 tool argument grounding fix. -->
# Exporting & Serving DeepSeek-V4.1-Flash (1214 / 1017) TP=3 — 20261214 (Wave 45.3)

This release is a **clean, upstream-aligned Wave 45.3 stack** built over NVIDIA Hyperflare (`flare-core`), `local-inference-lab/flashinfer` (`b12x`), and `local-inference-lab/hyperflare-recipes` — with **zero recipe/b12x tuning env vars** (pure CLI + typed `DeepSeek41TP3Policy`), **lossless `csf_32x2_v1` MXFP4 expert scale compression** baked in automatically during export (`~4.2 GiB/GPU` / `~12.6 GiB` total VRAM saved), and **100% drop-in support for both `DeepSeek-V4.1-Flash-1214` and `DeepSeek-V4.1-Flash-1017`**.

Exported cores are **zero-ABI compatible** with stock upstream `flare` (`flare inspect` verifies cleanly on unmodified upstream `flare-main`), while building and serving with the Wave 45.3 `flare` binary unlocks the full **`2,436,352` live KV tokens** (16 lazy prefill graph slots + `eviction_immunity`) and interactive scheduler flags.

> **Note on `DeepSeek-V4.1-Flash-1214-lossless-CSF`:** You do **not** need the pre-encoded CSF HF mirror to get CSF VRAM savings — Wave 45.3's exporter already compresses all 40 main decoder layers' MXFP4 scales to lossless `csf_32x2_v1` during export, producing an identical runtime core from standard `deepseek-ai/DeepSeek-V4.1-Flash-1214`.

---

## 1. Requirements

- **GPUs:** 3 × RTX PRO 6000 Blackwell Workstation Edition 96 GB (SM120), PCIe Gen5 x16 (tested at **450 W PL** and **600 W PL**, persistence mode on, ECC off, PCIe ACS off / NVIDIA P2P override enabled).
- **Host RAM:** `256 GB` minimum for `ENGRAM_RAM=1` (`~189 GiB` FP8 Engram tables, `~218 GiB` total committed RAM at `PREFIX_CACHE=12G`); for `< 256 GB` RAM, use `ENGRAM_RAM=0` (NVMe Disk Engram with `32 GiB` RAM cache + graph-driven lookahead prefetch — delivers `395.5` C=1 / `1,824.2` C=16 tok/s!).
- **Disk:** `~510 GB` for the raw HF checkpoint + `~475 GB` free on fast NVMe for the exported core (can live on separate NVMe drives via `CONFIG` below).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.1+` (tested with `13.3` at `/usr/local/cuda`), Python `3.12`, Rust `1.93+`, `uv`, `ulimit -l unlimited` (see [versions.txt](versions.txt)).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

---

## 2. Clone Upstream Repos & Apply Wave 45.3 Patches

```bash
RECIPE_DIR=/path/to/"DeepSeek-V4.1-Flash Hyperflare-tp3-20261214"
mkdir -p ds41-wave45.3 && cd ds41-wave45.3
STACK_ROOT="$PWD"

# Verify patch integrity
(cd "$RECIPE_DIR/tp3-patches" && sha256sum *.patch)

# 1. flare-core (NVIDIA/hyperflare-inference @ 1204b6d1)
git clone https://github.com/NVIDIA/hyperflare-inference.git flare-core
git -C flare-core checkout 1204b6d1e03941487feb877e937a622cb47aea5b
git -C flare-core apply "$RECIPE_DIR/tp3-patches/flare-core-wave45.3.patch"

# 2. flashinfer / b12x (local-inference-lab/flashinfer @ 068de258)
git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
git -C flashinfer checkout 068de258d189fce487505cdfe032e6ab9f052d1c
git -C flashinfer apply "$RECIPE_DIR/tp3-patches/flashinfer-wave45.3.patch"

# 3. hyperflare-recipes (local-inference-lab/hyperflare-recipes @ f682ea6c)
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout f682ea6ce61e1eb55458686ded4ee0c1a21a5735
git -C hyperflare-recipes apply "$RECIPE_DIR/tp3-patches/hyperflare-recipes-wave45.3.patch"
```

---

## 3. Build `flare` CLI + `flare_heliopause` Extension & `b12x` Overlay

If you replay assistant tool calls containing visual grounding markers, you can apply the [optional V4.1 encoding fix](tp3-patches/grounding/README.md) before building the CLI. Skip it to reproduce the published Wave 45.3 build unchanged.

```bash
# 1. Build Wave 45.3 flare serving binary
cargo build --locked --release --manifest-path "$STACK_ROOT/flare-core/flare-cli/Cargo.toml"
# Binary: $STACK_ROOT/flare-core/flare-cli/target/release/flare

# 2. Create Python 3.12 venv and install Ignition/recipe dependencies
#    (tested with torch 2.14.1+cu132, triton 3.8.0, nvidia-cutlass-dsl 4.7.1, safetensors 0.8.0; see versions.txt)
uv venv --python 3.12 "$STACK_ROOT/.venv"
uv pip install --python "$STACK_ROOT/.venv/bin/python" --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  -e "$STACK_ROOT/flare-core[prepare]" maturin
# If you want the exact certified CuTe DSL version from versions.txt:
# uv pip install --no-deps --python "$STACK_ROOT/.venv/bin/python" "nvidia-cutlass-dsl[cu13]==4.7.1"

# 3. Build & install the patched flare_heliopause Python extension into $STACK_ROOT/pyoverlay/
mkdir -p "$STACK_ROOT/wheels" "$STACK_ROOT/pyoverlay"
"$STACK_ROOT/.venv/bin/maturin" build --release --locked \
  --manifest-path "$STACK_ROOT/flare-core/heliopause/Cargo.toml" \
  --interpreter "$STACK_ROOT/.venv/bin/python" \
  --out "$STACK_ROOT/wheels"
"$STACK_ROOT/.venv/bin/python" -m zipfile -e "$STACK_ROOT/wheels/flare_heliopause-"*.whl "$STACK_ROOT/pyoverlay"

# 4. Wire FlashInfer native source symlinks (required by ignition source_identity) & b12x _compat overlay
mkdir -p "$STACK_ROOT/flashinfer/flashinfer/data" "$STACK_ROOT/b12x-overlay"
ln -sfn "$STACK_ROOT/flashinfer/csrc" "$STACK_ROOT/flashinfer/flashinfer/data/csrc"
ln -sfn "$STACK_ROOT/flashinfer/include" "$STACK_ROOT/flashinfer/flashinfer/data/include"
ln -sfn "$STACK_ROOT/flashinfer/flashinfer/experimental/b12x/_compat/b12x" "$STACK_ROOT/b12x-overlay/b12x"
```

---

## 4. Download `DeepSeek-V4.1-Flash-1214` Weights

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /path/to/DeepSeek-V4.1-Flash-1214
```

*(Optionally, to place the exported `469 GiB` core on a secondary NVMe instead of `~/.cache/flare/cores`, create a tiny TOML config:)*

```toml
# flare-export.toml
[paths]
core_cache = "/mnt/nvme2/flare-cores"
export_staging = "/mnt/nvme2/flare-cores/staging"
```

---

## 5. Export the Wave 45.3 TP=3 Core

```bash
chmod +x "$RECIPE_DIR/export.sh" "$RECIPE_DIR/serve.sh"

# CPU-only dry-run check first
STACK_ROOT="$STACK_ROOT" VENV="$STACK_ROOT/.venv" \
  "$RECIPE_DIR/export.sh" --dry-run

# Full TP=3 export (PREFILL=18432, MAXC=16, DRAFTS=5, SPEC_BUDGET=64, NVFP4 draft head, FP8 Markov head)
STACK_ROOT="$STACK_ROOT" VENV="$STACK_ROOT/.venv" \
CKPT=/path/to/DeepSeek-V4.1-Flash-1214 \
REPO_ID=wave45/DeepSeek-V4.1-Flash-1214-tp3 \
  "$RECIPE_DIR/export.sh"
# Add CONFIG=/path/to/flare-export.toml if exporting to a secondary NVMe.
```

> **Note if using custom `CONFIG`:** When `--config` points outside `~/.config/flare/config.toml`, Ignition generates a local development signing key beside that config file (`development-publisher.json`). Add its SHA-256 fingerprint + hex public key to `~/.config/flare/trust.toml` (or pass `CONFIG=/path/to/flare-export.toml` to `serve.sh`) so `flare run` verifies the core signatures cleanly.

Expected export output:
- Resident model tensors: `91.28 GiB/rank` (`92.14 GiB/GPU` loaded at runtime)
- Package size: `469 GiB` (`279.5 GiB` GPU weights + `188.8 GiB` FP8 Engram tables)
- Graphs: `125` CUDA graphs (`5,695` kernels)
- Live KV capacity: **`2,436,352` tokens** (`6.2 GiB` KV · `578` shared snapshot slots)

---

## 6. Serve

```bash
# RAM Engram mode (default, ~218 GiB host RAM, best latency)
FLARE="$STACK_ROOT/flare-core/flare-cli/target/release/flare" \
PACKAGE=/path/to/gb202-tp3-202612141602 \
  "$RECIPE_DIR/serve.sh"

# NVMe Disk Engram mode (~32 GiB RAM cache, for <= 128-192 GiB RAM hosts)
ENGRAM_RAM=0 \
FLARE="$STACK_ROOT/flare-core/flare-cli/target/release/flare" \
PACKAGE=/path/to/gb202-tp3-202612141602 \
  "$RECIPE_DIR/serve.sh"

# Stock upstream flare binary (zero-ABI compatible)
SCHEDULER=balanced TTFT_ORDER="" TAIL_MERGE="" PREFILL_MERGE="" \
FLARE=/path/to/upstream-flare \
PACKAGE=/path/to/gb202-tp3-202612141602 \
  "$RECIPE_DIR/serve.sh"
```
