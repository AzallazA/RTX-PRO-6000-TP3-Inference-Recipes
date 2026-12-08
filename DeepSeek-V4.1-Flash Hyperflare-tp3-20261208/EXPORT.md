# Exporting & Serving the DS41 TP3 2026-12-08 (Wave 31.5) Package

This release uses the **Wave 31.5 Hyperflare `v0.7.2+` stack** (consolidating Waves 28–31.5) — keeping **All-Resident `HOT=384` (`384/384` experts in VRAM across all 40 layers, zero host-parked experts)** as the default build at **`2,402,944` live KV tokens (`6.1 GiB`) / `568` shared snapshot slots**, **`pool0 = 962.00 MiB`** (`+0.00 MiB` from packed prefill), `94,400.00 MiB` symmetric core fixed mappings (`0.00 MiB` rank asymmetry), **`129` CUDA graphs** (including 3 Contract-3 packed terminal prefill shapes `(4,128,512)`, `(8,128,1024)`, `(16,128,1024)`), `16` prefill + `24` spec lazy graph caches (`223 MiB` reserve), **`#852` single-pass cold export** (zero `pymalloc` SIGSEGVs), **`#849` ELF64 auto-verified `32 B` stack**, `STAGED_COMPILE=1` (**~30–35 min** cold Stage 1+2 / **~6.5 min** warm Stage 2), `BRRR_PREFILL_MAX_TOKENS=64` (`prefill16`/`prefill32`), and WARMIND 1.3 DUO Triton steering:

- **Runtime / Ignition:** [`AzallazA/hyperflare-inference@v0.7.2-tp3-20261208`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.7.2-tp3-20261208) (`440ce7a84`, includes prebuilt **`flare-linux-amd64.tgz`** + `SHA256SUMS.txt`).
- **Kernels (`b12x`):** [`AzallazA/flashinfer@tp3-20261208`](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261208) (`5b6b75d1`) — or apply `tp3-patches/b12x-tp3-20261208.patch` to `local-inference-lab/flashinfer @ 0d48af53`.
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + `tp3-patches/hyperflare-recipes-tp3-20261208.patch` (`7a4b766e`).

## 1. Requirements

- **GPUs:** 3 × RTX PRO 6000 Blackwell 96 GB (SM120), PCIe Gen5 x16 (tested at **450 W PL** and **600 W PL**, persistence mode on, ECC off, PCIe ACS off; do **not** lock `-lmc` under a power limit).
- **Host RAM:** 256 GB minimum for `ENGRAM_RAM=1` (~218 GiB committed at `PREFIX_CACHE=12G`; use `ENGRAM_RAM=layer1` or `ENGRAM_RAM=0` with `#566/#70` disk lookahead prefetch for lower RAM).
- **Disk:** ~1.1 TB free on fast NVMe (Gen5 NVMe gives **`~28–30s`** RAM & Disk launch times with `ENGRAM_LOAD_READERS=16`).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.3` (`/usr/local/cuda`, CUDA 13.1+ required for SM120 BRRR), Python `3.12`, Rust `1.93+` (only if building `flare` from source; prebuilt `flare-linux-amd64.tgz` needs no Rust toolchain), `uv` `0.11+`, `ulimit -l unlimited` (see [versions.txt](versions.txt)).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

## 2. Get the `flare` Serving Binary (Prebuilt Tarball or Source Build)

### Option A — Prebuilt Binary Tarball (Fastest)

Download `flare-linux-amd64.tgz` and `SHA256SUMS.txt` from [AzallazA/hyperflare-inference@v0.7.2-tp3-20261208](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.7.2-tp3-20261208):

```bash
mkdir -p flare-bin && cd flare-bin
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.7.2-tp3-20261208/flare-linux-amd64.tgz
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.7.2-tp3-20261208/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf flare-linux-amd64.tgz
./flare/flare --help
cd ..
```

### Option B — Build `flare` from Source

```bash
git clone --branch v0.7.2-tp3-20261208 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core
cargo build --locked --release --manifest-path flare-core/flare-cli/Cargo.toml
# Binary: flare-core/flare-cli/target/release/flare
```

## 3. Set Up Export Environment (Ignition, Heliopause, Recipes, and `b12x` Overlay)

Exporting a package requires Python + Ignition + the `flare_heliopause` extension from `flare-core`, plus patched `hyperflare-recipes` and `flashinfer`:

```bash
RECIPE_DIR=/path/to/this-folder
mkdir -p ds41-tp3-20261208 && cd ds41-tp3-20261208

# 1. Runtime / Ignition + Heliopause source (skip if cloned in Option B)
git clone --branch v0.7.2-tp3-20261208 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core

# 2. Upstream hyperflare-recipes @ 39c157a4 + Wave 31.5 TP3 patch
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout 39c157a4
git -C hyperflare-recipes apply "$RECIPE_DIR/tp3-patches/hyperflare-recipes-tp3-20261208.patch"

# 3. FlashInfer / b12x (either clone AzallazA/flashinfer@tp3-20261208 OR apply patch to upstream 0d48af53)
git clone --branch tp3-20261208 --depth 1 https://github.com/AzallazA/flashinfer.git flashinfer
# Equivalent patch workflow:
#   git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
#   git -C flashinfer checkout 0d48af53
#   git -C flashinfer apply "$RECIPE_DIR/tp3-patches/b12x-tp3-20261208.patch"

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

## 5. Export the Default Wave 31.5 Package (`HOT=384` All-Resident, `PREFILL=18432`, `PACKED_PREFILL=1`)

Wave 31.5 cuts end-to-end export time from ~2 hours down to **~30–35 min cold** (**~18 min** Stage 1 autotune + **~11 min** cold Stage 2) and **~6.5 min warm** (with cached kernels/forwards + `REUSE_WEIGHTS=1`), fixes the cold-export `pymalloc` SIGSEGV (`#852`), pools packed `terminal_prefill` declaration tensors before `session.tune()`, and exports **`129` CUDA graphs** at **`pool0 = 962.00 MiB`** (`+0.00 MiB` from packed prefill).

### Pre-Flight Tips

1. **Free GPU VRAM & disk before starting:**
   - Stop any running `flare` server and keep idle GPU usage minimal (`< 100 MiB/GPU`).
   - Ensure `>= 150 GiB` free on `~/.cache/flare/packages` (`flare models gc` safely reclaims unreferenced blobs from prior failed/old exports).
2. **Optional CPU-only dry run first (`0` GPU usage):**
   ```bash
   CUDA_VISIBLE_DEVICES="" B12X_OVERLAY="$PWD/b12x-overlay" \
   PYTHONPATH="$PWD/b12x-overlay:$PWD/flashinfer:$PWD/flare-core:$PWD/hyperflare-recipes" \
   IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python" \
   bash "$RECIPE_DIR/export.sh" --dry-run
   ```
3. **Export commands:**

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export B12X_OVERLAY="$PWD/b12x-overlay"
export PYTHONPATH="$PWD/b12x-overlay:$PWD/flashinfer:$PWD/flare-core:$PWD/hyperflare-recipes"
export IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python"

# Optional Step 5A (recommended on a completely cold b12x cache — leaves >9 GiB free/GPU during autotune):
CKPT=/path/to/views/ds41-1017-engram-fp8 \
HOT=300 PREFILL=18432 \
FLARE_EXPORT_TUNE_ONLY=1 \
bash "$RECIPE_DIR/export.sh"

# Step 5B — Default Wave 31.5 All-Resident Build (HOT=384, 0 parked, 129 graphs incl. packed prefill, 2,402,944 KV):
CKPT=/path/to/views/ds41-1017-engram-fp8 \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
bash "$RECIPE_DIR/export.sh"

# Optional fast re-export reusing weight blobs from an existing package (~6.5 min warm Stage 2):
# REUSE_WEIGHTS=1 CKPT=... STEERING=... bash "$RECIPE_DIR/export.sh"
```

> **Note:** Pass `PACKED_PREFILL=0` if you want to omit the 3 packed terminal prefill graphs (`126` graphs instead of `129`). Omit `STEERING=...` to export a plain unsteered package. On a host with a desktop compositor holding GPU VRAM, lower `FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3`.

### 5a. Tuning `HOT` or `PREFILL` Chunk Size for Even More KV Capacity

Every **`-1` expert in `HOT`** frees **`~112 MiB/GPU`** (**`~+127K` KV tokens** across TP3), and `export.sh` automatically enables `PARK=20-39`, `GLOBAL_HOT_BUDGET=1`, and `BRRR_PARKED_HOT_R1P=2` whenever you pass `HOT < 384`:

| Configuration (`export.sh` overrides) | Resident Experts (L20–39) | Live KV Tokens | Notes |
|---|---:|---:|---|
| **`HOT=384 PREFILL=18432` *(Wave 31.5 default)*** | **`384/384` (`100%`, 0 parked)** | **`2,402,944`** *(measured, `568` snaps)* | Zero cold-expert PCIe stalls; `16` pf + `24` spec lazy cache (`223 MiB`), `129` graphs, `64.3K`/`73.1K` prefill |
| `HOT=375 PREFILL=18432` | `375/384` (`97.7%`, global) | **`~3.5M`** *(est.)* | Full `18K` prefill + `+1.1M` extra KV (`GLOBAL_HOT_BUDGET=1` auto) |
| `HOT=365 PREFILL=18432` | `365/384` (`95.1%`, global) | **`~4.8M`** *(est.)* | Full `18K` prefill + `~4.8M` KV |
| `HOT=355 PREFILL=18432` | `355/384` (`92.4%`, global) | **`~6.0M`** *(est.)* | Maximum multi-tenant KV at full `18K` prefill |

> **Tip:** Always keep `PREFILL` a multiple of `768` on TP3 (supported presets: `18432`, `15360`, `12288`, `9216`, `7680`).

## 6. Serve

```bash
# Default: both FP8 Engram tables in host RAM (2,402,944 KV tokens / 568 snaps @ HOT=384, ~28-30s boot on Gen5 NVMe)
FLARE=/path/to/flare ./serve.sh

# Optional: point Engram tables at a dedicated Gen5 NVMe mount
FLARE=/path/to/flare ENGRAM_TABLES_DIR=/path/to/engram-nvme ENGRAM_LOAD_READERS=16 ./serve.sh

# Hybrid / low-RAM: layer 1 in RAM, layer 14 on NVMe with #566+#70 lookahead prefetch (32 GiB cache)
FLARE=/path/to/flare ENGRAM_RAM=layer1 ./serve.sh

# Full NVMe disk Engram with #566+#70 lookahead prefetch + #561 io_uring (32 GiB cache, <30s boot)
FLARE=/path/to/flare ENGRAM_RAM=0 ./serve.sh

# Dry run (prints memory plan, KV tokens, and snapshot slots without allocating GPU memory)
FLARE=/path/to/flare ./serve.sh --dry-run
```

### Optional: WARMIND Adaptive Gateway (`:15016 → :15015`)

Wave 31.5 natively exposes `core_parameters.steering_scale` (`#505`) on `/v1/models`, `/v1/chat/completions`, and `/v1/messages`, executes steering with bit-exact parity even across mixed-scale packed prefill batches (`max_|Δlogprob| = 0.0000`), and passes WARMIND 1.3 DUO from cold boot and after `> 35s` idle with zero warmups:

```bash
python3 /path/to/WARMIND/warmind_gateway.py \
  --upstream http://127.0.0.1:15015 \
  --host 127.0.0.1 --port 15016 \
  --model DeepSeek-V4.1-Flash --scale 1.0
```
