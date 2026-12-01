# Exporting & Serving the DS41 TP3 2026-11-30 (Wave 19) Package

This release uses the **Wave 19 Hyperflare `v0.5.0+` stack** (`PREFILL=18432`, `SKIP_SUFFIX=18432`, `ReadOnlyFnPartial*` PDL fix `15945f89`, native `#505` `core_parameters.steering_scale`, and full `HOT=375` & `HOT=384` export support):
- **Runtime / Ignition:** [`AzallazA/hyperflare-inference@v0.5.0-tp3-20261130`](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261130) (`b77bd598`, includes prebuilt **`flare-linux-amd64.tgz`** + `SHA256SUMS.txt`).
- **Kernels (`b12x`):** [`AzallazA/flashinfer@tp3-20261130`](https://github.com/AzallazA/flashinfer/releases/tag/tp3-20261130) (`15945f89`) — or apply `tp3-patches/b12x-tp3-20261130.patch` to `local-inference-lab/flashinfer @ 0d48af53`.
- **Recipes / BRRR:** `local-inference-lab/hyperflare-recipes @ 39c157a4` + `tp3-patches/hyperflare-recipes-tp3-20261130.patch` (`24dfc47`).

## 1. Requirements

- **GPUs:** 3 × RTX PRO 6000 Blackwell 96 GB (SM120), PCIe Gen5 x16 (tested at **450 W PL**; do **not** lock `-lmc` under a power limit).
- **Host RAM:** 256 GB minimum for `ENGRAM_RAM=1` (~218 GiB committed at `PREFIX_CACHE=12G`; use `ENGRAM_RAM=layer1` or `ENGRAM_RAM=0` with `#566/#70` disk lookahead prefetch for lower RAM).
- **Disk:** ~1.1 TB free (checkpoint ~510 GB, package ~469 GiB, tuning/forward cache 60–90 GB).
- **Toolchain:** NVIDIA driver `615.71.09`+, CUDA toolkit `13.3` (`/usr/local/cuda`), Python `3.12`, Rust `1.93+` (only if building `flare` from source; prebuilt `flare-linux-amd64.tgz` needs no Rust toolchain), `uv` `0.11+`, `ulimit -l unlimited` (see [versions.txt](versions.txt)).

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
ulimit -l   # must print "unlimited"
```

## 2. Get the `flare` Serving Binary (Prebuilt Tarball or Source Build)

### Option A — Prebuilt Binary Tarball (Fastest)

Download `flare-linux-amd64.tgz` and `SHA256SUMS.txt` from [AzallazA/hyperflare-inference@v0.5.0-tp3-20261130](https://github.com/AzallazA/hyperflare-inference/releases/tag/v0.5.0-tp3-20261130):

```bash
mkdir -p flare-bin && cd flare-bin
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261130/flare-linux-amd64.tgz
curl -LO https://github.com/AzallazA/hyperflare-inference/releases/download/v0.5.0-tp3-20261130/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt
tar -xzf flare-linux-amd64.tgz
./flare/flare --help
cd ..
```

### Option B — Build `flare` from Source

```bash
git clone --branch v0.5.0-tp3-20261130 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core
cargo build --locked --release --manifest-path flare-core/flare-cli/Cargo.toml
# Binary: flare-core/flare-cli/target/release/flare
```

## 3. Set Up Export Environment (Ignition, Heliopause, Recipes, and `b12x` Overlay)

Exporting a package requires Python + Ignition + the `flare_heliopause` extension from `flare-core`, plus patched `hyperflare-recipes` and `flashinfer`:

```bash
RECIPE_DIR=/path/to/this-folder
mkdir -p ds41-tp3-20261130 && cd ds41-tp3-20261130

# 1. Runtime / Ignition + Heliopause source (skip if cloned in Option B)
git clone --branch v0.5.0-tp3-20261130 --depth 1 https://github.com/AzallazA/hyperflare-inference.git flare-core

# 2. Upstream hyperflare-recipes @ 39c157a4 + Wave 19 TP3 patch
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
git -C hyperflare-recipes checkout 39c157a4
git -C hyperflare-recipes apply "$RECIPE_DIR/tp3-patches/hyperflare-recipes-tp3-20261130.patch"

# 3. FlashInfer / b12x (either clone AzallazA/flashinfer@tp3-20261130 OR apply patch to upstream 0d48af53)
git clone --branch tp3-20261130 --depth 1 https://github.com/AzallazA/flashinfer.git flashinfer
# Equivalent patch workflow:
#   git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
#   git -C flashinfer checkout 0d48af53
#   git -C flashinfer apply "$RECIPE_DIR/tp3-patches/b12x-tp3-20261130.patch"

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

Download the WARMIND v1.1 steering sidecar (MIT, 684 KB):
- Repo: [jcartu/WARMIND-1017-Steering-Sidecar](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) @ `1bf69d8f`
- File: `warmind-v1.1-orth4c-steering.safetensors` (`sha256: 68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`)

## 5. Export the Package (`PREFILL=18432`, `SKIP_SUFFIX=18432`)

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export B12X_OVERLAY="$PWD/b12x-overlay"
export PYTHONPATH="$PWD/b12x-overlay:$PWD/flare-core:$PWD/hyperflare-recipes"
export IGNITION_PYTHON="$PWD/flare-core/.venv/bin/python"

# Phase A (cold tuning cache only — run once with plenty of VRAM to populate the shared b12x tuning cache):
#   CKPT=/path/to/views/ds41-1017-engram-fp8 HOT=300 PREFILL=18432 SKIP_SUFFIX=18432 \
#   FLARE_EXPORT_TUNE_ONLY=1 bash "$RECIPE_DIR/export.sh"

# Default Wave 19 Build (HOT=375, 2,563,072 KV tokens, fits 16x 128K concurrently):
CKPT=/path/to/views/ds41-1017-engram-fp8 \
STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
HOT=375 PREFILL=18432 SKIP_SUFFIX=18432 GLOBAL_HOT_BUDGET=1 \
TUNING_MARGIN_MIB=512 \
FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3 \
bash "$RECIPE_DIR/export.sh"
```

> **Note:** `export.sh` automatically enables all Wave 19 defaults (`PREFILL_GRAPHS=128..18432` incl. `b2304`, `ROW_SHARD_PREFILL=1`, `ROW_SHARD_ATTENTION=1`, `ZERO_REP_ATTENTION=1`, `MOE_RESERVE_SMS=2`, `BRRR_R1_M_THRESH=3`, `BRRR_WOB_KS24_MAXM=96`, `ENGRAM_PROJECTION_GATHER=1`, `PREFILL_STRIDED_FFN_A=1`, `KV_RANK_MAJOR_OUT=1`, `MLA_H24_PREFILL_V2=1`, `VOCAB_FUSED_SUMMARY=0`). Omit `STEERING=...` to export a plain unsteered package.

### 5a. Exporting All-Resident `HOT=384` (`PREFILL=18432`, Zero Host-Parked Experts) — Required Tricks

With `HOT=384`, all 384/384 routed experts across all 40 layers (`91.269 GiB/GPU` weights) live in VRAM. Because export operates near the `95.06 GiB` ceiling, follow all five steps below to export cleanly with zero OOMs:

1. **Free GPU VRAM & disk before starting:**
   - Stop any running `flare` server and check `nvidia-smi` — keep idle GPU usage minimal (`< 100 MiB/GPU`; close GPU-heavy desktop apps/sessions if a compositor is holding hundreds of MiB on GPU 0–2).
   - Ensure `>= 150 GiB` free on `~/.cache/flare/packages` (`flare models gc` safely reclaims unreferenced blobs from prior failed/old exports without removing installed packages).
2. **Pre-warm the shared `b12x` tuning cache first (mandatory on a cold cache):**
   ```bash
   CKPT=/path/to/views/ds41-1017-engram-fp8 \
   HOT=300 PREFILL=18432 SKIP_SUFFIX=18432 \
   FLARE_EXPORT_TUNE_ONLY=1 bash "$RECIPE_DIR/export.sh"
   ```
   `HOT=300` leaves >`9 GiB` free so `b12x` can autotune every kernel cleanly; `HOT=384` then hits the warm tuning cache with `0` kernel compilations.
3. **Use the exact Wave 19 low-headroom export flags:**
   ```bash
   CKPT=/path/to/views/ds41-1017-engram-fp8 \
   STEERING=/path/to/warmind-v1.1-orth4c-steering.safetensors \
   HOT=384 GLOBAL_HOT_BUDGET=0 PREFILL=18432 SKIP_SUFFIX=18432 \
   TUNING_MARGIN_MIB=512 \
   FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3 \
   bash "$RECIPE_DIR/export.sh"
   ```
   - `GLOBAL_HOT_BUDGET=0`: disables cross-layer frequency budgeting (all 384/384 experts are resident on every layer).
   - `TUNING_MARGIN_MIB=512`: leaves ~`870 MiB` tuning scratch alongside Wave 19's `examples_pool` (`-1,085 MiB` during tuning) and 8-pool `Scratch.allocate` (avoiding the `2 GiB` retire spike).
   - `FLARE_EXPORT_FORWARD_WORKER_VRAM_MIB=256 FLARE_EXPORT_FORWARD_WORKERS=3`: admits 1 forward compiler worker per GPU (3 total) inside the ~`2.4 GiB` post-retire VRAM window, while Wave 19's `capture_forwards()` cyclic-GC guard prevents stale `pool0` retention across the 118 captured graphs.
4. **Serve with `STACK_LIMIT=32 HEADROOM_MIB=16`** (already the defaults in `serve.sh`) to get the full **`1,418,624` KV tokens** (`134` shared snapshot slots; fits `1× 1M` or `10× 128K`).

### 5b. Tuning `HOT` or `PREFILL` Chunk Size for More KV Capacity

Every **`-1` expert in `HOT`** frees **`~112 MiB/GPU`** (**`~+127K` KV tokens** across TP3), and dropping **`PREFILL`** shrinks Inductor's graph capture pool (`pool0`: `1,426 MiB` @ `18432` → `1,161 MiB` @ `15360` → `1,059 MiB` @ `12288`) plus removes the largest prefill graphs:

| Configuration (`export.sh` overrides) | Resident Experts (L20–39) | Live KV Tokens | Concurrent Capacity / Notes |
|---|---:|---:|---|
| `HOT=384 GLOBAL_HOT_BUDGET=0 PREFILL=18432` | `384/384` (`100%`) | **`1,418,624`** *(measured)* | Zero cold-expert PCIe stalls (`-3.3..-3.7%` C1–C6 step); fits `1× 1M` or `10× 128K` |
| `HOT=384 GLOBAL_HOT_BUDGET=0 PREFILL=15360` | `384/384` (`100%`) | **`~1.85M`** *(est.)* | Zero parked experts + `~+437K` KV over `18K/384`; `~48.5K` prefill |
| **`HOT=375 GLOBAL_HOT_BUDGET=1 PREFILL=18432` *(default)*** | `375/384` (`97.7%`) | **`2,563,072`** *(measured)* | Best speed + KV balance; fits `16× 128K` simultaneously, `48.5–50.4K` prefill |
| `HOT=375 GLOBAL_HOT_BUDGET=1 PREFILL=15360` | `375/384` (`97.7%`) | **`3,000,064`** *(measured)* | `+437K` KV vs `18K`, only ~`0.5–1%` slower `128K` prefill (`48.2–48.5K`) |
| `HOT=375 GLOBAL_HOT_BUDGET=1 PREFILL=12288` | `375/384` (`97.7%`) | **`3,116,544`** *(measured)* | `+553K` KV vs `18K`; easier export headroom |
| `HOT=365 GLOBAL_HOT_BUDGET=1 PREFILL=18432` | `365/384` (`95.1%`) | **`~3.8M`** *(est.)* | Full `18K` prefill speed + `~3.8M` KV (`+1.27M` over default) |
| `HOT=355 GLOBAL_HOT_BUDGET=1 PREFILL=18432` | `355/384` (`92.4%`) | **`~5.1M`** *(est.)* | High-KV build at full `18K` prefill (add `PREFILL=15360` for **`~5.5M` KV**!) |

> **Tip:** `GLOBAL_HOT_BUDGET=1` allocates hot slots globally by route frequency across `L20–39`, so lowering `HOT` to `365` or `355` preserves the hottest experts on skewed layers and has minimal impact on typical coding/chat decode latency while adding `+1.3M` to `+2.5M` KV tokens. Always keep `PREFILL` a multiple of `768` on TP3 (supported presets with auto-configured `PREFILL_GRAPHS` and `SKIP_SUFFIX`: `18432`, `15360`, `12288`, `9216`, `7680`).

## 6. Serve

```bash
# Default: both FP8 Engram tables in host RAM (2,563,072 KV tokens @ HOT=375; 1,418,624 @ HOT=384)
FLARE=/path/to/flare ./serve.sh

# Hybrid / low-RAM: layer 1 in RAM, layer 14 on NVMe with #566+#70 graph-driven lookahead prefetch (32 GiB cache)
FLARE=/path/to/flare ENGRAM_RAM=layer1 ./serve.sh

# Full NVMe disk Engram with #566+#70 lookahead prefetch + #561 io_uring (32 GiB cache)
FLARE=/path/to/flare ENGRAM_RAM=0 ./serve.sh

# Dry run (prints memory plan and KV capacity without starting the server)
FLARE=/path/to/flare ./serve.sh --dry-run
```

### Optional: WARMIND 1.2-DUO Adaptive Gateway (`:15016 → :15015`)

Wave 19 natively exposes `core_parameters.steering_scale` (`#505`) on `/v1/models`, `/v1/chat/completions`, and `/v1/messages`, so [jcartu/WARMIND](https://github.com/jcartu/WARMIND)'s adaptive gateway works out of the box on top of `:15015`:

```bash
python3 /path/to/WARMIND/warmind_gateway.py \
  --upstream http://127.0.0.1:15015 \
  --host 127.0.0.1 --port 15016 \
  --model DeepSeek-V4.1-Flash --scale 1.0
```
