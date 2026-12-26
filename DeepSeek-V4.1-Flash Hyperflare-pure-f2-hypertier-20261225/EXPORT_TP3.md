# Build, Export & Serve Guide — TP=3 Pure-F2 (`22.02M` Static All-VRAM KV)

> Companion to **[PAPER_PURE_F2.md](PAPER_PURE_F2.md)** and **[README.md](README.md)**.
> Target hardware: `3× RTX PRO 6000 Blackwell 96 GB` (SM120, PCIe Gen5 P2P), `251 GiB+` host RAM for `--embedding-table-storage ram` (or use `--embedding-table-storage disk --embedding-table-cache-size 24G` on smaller hosts).

---

## 1. Clone Pinned Upstream Bases & Apply TP=3 Pure-F2 Patches

Exact upstream base commits and patch SHA-256 checksums are recorded in **[versions.txt](versions.txt)**.

```bash
RELEASE_DIR="$(pwd)"   # inside DeepSeek-V4.1-Flash Hyperflare-pure-f2-hypertier-20261225
BUILD_ROOT="./build-tp3-pure-f2"
mkdir -p "$BUILD_ROOT"

# 1. NVIDIA/hyperflare-inference @ aca39b01
git clone https://github.com/NVIDIA/hyperflare-inference.git "$BUILD_ROOT/hyperflare-inference"
git -C "$BUILD_ROOT/hyperflare-inference" checkout aca39b01
git -C "$BUILD_ROOT/hyperflare-inference" apply "$RELEASE_DIR/patches/tp3-pure-f2/hyperflare-inference-pure-f2.patch"

# 2. local-inference-lab/flashinfer @ a6abb9fe5
git clone https://github.com/local-inference-lab/flashinfer.git "$BUILD_ROOT/flashinfer"
git -C "$BUILD_ROOT/flashinfer" checkout a6abb9fe5
git -C "$BUILD_ROOT/flashinfer" apply "$RELEASE_DIR/patches/tp3-pure-f2/flashinfer-pure-f2.patch"

# 3. local-inference-lab/hyperflare-recipes @ 99bb1183
git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$BUILD_ROOT/hyperflare-recipes"
git -C "$BUILD_ROOT/hyperflare-recipes" checkout 99bb1183
git -C "$BUILD_ROOT/hyperflare-recipes" apply "$RELEASE_DIR/patches/tp3-pure-f2/hyperflare-recipes-pure-f2.patch"
```

---

## 2. Build `flare` & Install Python Packages

```bash
# Build release flare binary (Rust toolchain with cargo)
cargo build --release --manifest-path "$BUILD_ROOT/hyperflare-inference/Cargo.toml" -p flare-cli

# Install patched Python packages in editable mode into your Hyperflare virtualenv
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/hyperflare-inference/python"
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/flashinfer"
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/hyperflare-recipes"
```

---

## 3. Export the TP=3 Pure-F2 Core

Reset GPUs `0,1,2` to **stock `600W` (`0/0` offsets)** before exporting, with no other GPU workloads active:

```bash
CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 \
  bash ./export_tp3.sh
```

Expected `flare inspect` resource summary ([logs/tp3_flare_inspect.txt](logs/tp3_flare_inspect.txt)):
- Deployment: `gb202-tp3`, `1,048,320` context, `18,432` prefill chunk, `C=32`, `118` CUDA graphs/rank
- Fixed device allocations: **`87.91 GiB/rank`** (`88.29 GiB/GPU` loaded at serve time)
- Resulting static all-VRAM KV cache: **`22.02M` tokens** (`18.5 GiB`, `1,736` snapshot slots)

---

## 4. Serve

```bash
FLARE="$BUILD_ROOT/hyperflare-inference/target/release/flare" \
CORE_DIR=/path/to/exported/gb202-tp3-core \
PORT=15015 \
  bash ./serve_tp3.sh
```

### Recommended GPU Power/Clock Profiles (Apply Only When GPUs Are Idle)
- **Daily quiet sweet spot:** `525W`, `1200–2850 MHz`, `+900` core curve / `+6000` GDDR7 (`~2,205–2,219 tok/s` `C=32`, `~366W` avg / `491W` peak, `73°C` max).
- **Benchmark maximum (prefill bursts):** `600W`, `1200–2850 MHz`, `+900` core curve / `+6000` GDDR7 (`65.1K tok/s` `128K` cold prefill, `2.03 s` TTFT).
- **Factory stock:** `600W`, `+0 / +0` (`1,671 tok/s` `C=16`, `2,087 tok/s` `C=32`, `57.1K` `128K` prefill).
