# Build, Export & Serve Guide — TP=2 HyperTier + Pure-F2 (`4M`–`16M` Zero-Re-Export KV)

> Companion to **[PAPER_HYPERTIER_TP2.md](PAPER_HYPERTIER_TP2.md)** and **[README.md](README.md)**.
> Target hardware: `2× RTX PRO 6000 Blackwell 96 GB` (`192 GB` VRAM, SM120, PCIe Gen5 P2P), `251 GiB+` DDR5 host RAM (`DDR5-6000 EXPO` recommended), `~250 GiB` fast NVMe space for external `F2SLAB01` extents.

---

## 1. Clone Pinned Upstream Bases & Apply TP=3 Pure-F2 + TP=2 HyperTier Patches

Apply the `tp3-pure-f2` base patches first, then chain the `tp2-hypertier` incremental patches cleanly on top (verified with `git apply --check`; exact checksums in **[versions.txt](versions.txt)**):

```bash
RELEASE_DIR="$(pwd)"   # inside DeepSeek-V4.1-Flash Hyperflare-pure-f2-hypertier-20261225
BUILD_ROOT="./build-tp2-hypertier"
mkdir -p "$BUILD_ROOT"

# 1. NVIDIA/hyperflare-inference @ aca39b01 -> Pure-F2 -> HyperTier
git clone https://github.com/NVIDIA/hyperflare-inference.git "$BUILD_ROOT/hyperflare-inference"
git -C "$BUILD_ROOT/hyperflare-inference" checkout aca39b01
git -C "$BUILD_ROOT/hyperflare-inference" apply "$RELEASE_DIR/patches/tp3-pure-f2/hyperflare-inference-pure-f2.patch"
git -C "$BUILD_ROOT/hyperflare-inference" apply "$RELEASE_DIR/patches/tp2-hypertier/hyperflare-inference-hypertier.patch"

# 2. local-inference-lab/flashinfer @ a6abb9fe5 -> Pure-F2 -> HyperTier
git clone https://github.com/local-inference-lab/flashinfer.git "$BUILD_ROOT/flashinfer"
git -C "$BUILD_ROOT/flashinfer" checkout a6abb9fe5
git -C "$BUILD_ROOT/flashinfer" apply "$RELEASE_DIR/patches/tp3-pure-f2/flashinfer-pure-f2.patch"
git -C "$BUILD_ROOT/flashinfer" apply "$RELEASE_DIR/patches/tp2-hypertier/flashinfer-hypertier.patch"

# 3. local-inference-lab/hyperflare-recipes @ 99bb1183 -> Pure-F2 -> HyperTier
git clone https://github.com/local-inference-lab/hyperflare-recipes.git "$BUILD_ROOT/hyperflare-recipes"
git -C "$BUILD_ROOT/hyperflare-recipes" checkout 99bb1183
git -C "$BUILD_ROOT/hyperflare-recipes" apply "$RELEASE_DIR/patches/tp3-pure-f2/hyperflare-recipes-pure-f2.patch"
git -C "$BUILD_ROOT/hyperflare-recipes" apply "$RELEASE_DIR/patches/tp2-hypertier/hyperflare-recipes-hypertier.patch"
```

---

## 2. Build `flare` & Install Python Packages

```bash
# Build release flare binary (includes helios/src/hypertier and 64 MiB demand wave scheduler)
cargo build --release --manifest-path "$BUILD_ROOT/hyperflare-inference/Cargo.toml" -p flare-cli

# Install patched Python packages (compiles tiered_moe_kernel CUDA extension on first import/install)
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/hyperflare-inference/python"
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/flashinfer"
pip install --no-build-isolation --no-deps -e "$BUILD_ROOT/hyperflare-recipes"
```

---

## 3. Export ONE Single TP=2 HyperTier Core (Supports `4M`–`16M` KV Without Re-Export)

Reset GPUs `0,1` to **stock `600W` (`0/0` offsets)** before exporting, with `>= 250 GiB` free on `EXTENTS_DIR`:

```bash
CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 \
EXTENTS_DIR=/path/to/tp2-hypertier-extents \
  bash ./export_tp2.sh
```

Expected `flare inspect` resource summary ([logs/tp2_flare_inspect.txt](logs/tp2_flare_inspect.txt)):
- Deployment: `gb202-tp2-pool`, `1,048,576` context, `16,384` prefill chunk, `C=16`, `119` CUDA graphs/rank
- Fixed resident tensors: `12.76 GiB/rank` (`14.11 GiB/rank` loaded at boot)
- External `F2SLAB01` extents: `40` segments / **`122.87 GiB/rank`** (`245.74 GiB` total, `8.2 MiB × 15,360` slots/rank)

---

## 4. Serve & Switch KV Capacity (`4M` / `8M` / `12M` / `16M`) With Zero Re-Export

```bash
# Default 8M KV (153.10 GiB VRAM pool + 102 GiB RAM = 255.1 GiB > 245.74 GiB -> 0 NVMe misses)
FLARE="$BUILD_ROOT/hyperflare-inference/target/release/flare" \
CORE_DIR=/path/to/exported/gb202-tp2-pool-core \
KV_CACHE_LIMIT=8000000 \
  bash ./serve_tp2.sh
```

To change KV capacity later, **only change `KV_CACHE_LIMIT` and restart `flare`** (~57 s boot, zero re-export):
- `KV_CACHE_LIMIT=4000000` → `3.4 GiB` KV (`474` slots), `156.41 GiB` VRAM pool (`63.6%` in GDDR7)
- `KV_CACHE_LIMIT=8000000` → `6.7 GiB` KV (`947` slots), `153.10 GiB` VRAM pool (`62.3%` in GDDR7)
- `KV_CACHE_LIMIT=12000000` → `10.1 GiB` KV (`1,419` slots), `149.78 GiB` VRAM pool (`61.0%` in GDDR7)
- `KV_CACHE_LIMIT=16000000` → `13.4 GiB` KV (`1,894` slots), `146.46 GiB` VRAM pool (`59.6%` in GDDR7)

### Host RAM Sizing Guide
- **`251 GiB` host (tested configuration):** Keep the defaults (`--pool-ram 102G --embedding-table-storage disk --embedding-table-cache-size 24G --prefix-cache-memory 12G`). This leaves `~100+ GiB` free headroom (preventing `systemd-oomd` page-cache kills) while still keeping **100% of all routed MoE experts in VRAM + DDR5 RAM (`0` NVMe expert misses)** across `4M`–`16M` KV.
- **`384 GiB+` host:** You may switch to `--embedding-table-storage ram` while retaining `--pool-ram 102G` to keep both Engram and all cold experts in DDR5 simultaneously.
