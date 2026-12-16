# Exporting & Serving Wave 47.3 (`DCP=3` and Non-DCP)

## 1. Prerequisites

- **Hardware:** `3 ×` RTX PRO 6000 Blackwell Workstation Edition (`96 GB`, SM120, PCIe Gen5 x16 P2P, ECC OFF recommended).
- **Software:** NVIDIA Driver `615.71.09+`, CUDA Toolkit `13.1+` (`13.3` tested), Rust `1.93+`, Python `3.12` (`uv`-managed `.venv` with `torch 2.14.1+cu132`, `triton 3.8.0`, `nvidia-cutlass-dsl 4.7.1`).
- **Disk Space:** `~500 GiB` free for the exported core (plus `~476 GiB` for the source checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1214`).

## 2. Apply Pinned Patches

```bash
# 1. flare-core (NVIDIA/hyperflare-inference)
git clone https://github.com/NVIDIA/hyperflare-inference.git flare-core
cd flare-core
git checkout c9c0c36410adef787062a47f178e0089035dab3e
git apply /path/to/tp3-patches/flare-core-wave47.3.patch
cargo build --release --manifest-path flare-cli/Cargo.toml --bin flare
cd ..

# 2. flashinfer (local-inference-lab/flashinfer)
git clone https://github.com/local-inference-lab/flashinfer.git flashinfer
cd flashinfer
git checkout 03328b4a663864ef233962fa633f28043ef5acdd
git apply /path/to/tp3-patches/flashinfer-wave47.3.patch
cd ..

# 3. hyperflare-recipes (local-inference-lab/hyperflare-recipes)
git clone https://github.com/local-inference-lab/hyperflare-recipes.git hyperflare-recipes
cd hyperflare-recipes
git checkout 58c86ad8f931b2b603a00323cc8a009b7f67c981
git apply /path/to/tp3-patches/hyperflare-recipes-wave47.3.patch
cd ..
```

## 3. Export (`DCP=3` or Non-DCP)

```bash
# Export Arch B DCP=3 (default, 7.31M base lossless KV @ -16M with 5982e541)
CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export.sh

# Or export matched Non-DCP control (2.72M base lossless KV)
USE_DCP=0 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export.sh

# Fast re-export reusing cached weight blobs (~20-25 min with warm kernel cache)
REUSE_WEIGHTS=1 CHECKPOINT=/path/to/DeepSeek-V4.1-Flash-1214 ./export.sh
```

## 4. Serve

```bash
# Production default (Elastic VMM is OFF by default; 7.31M default KV @ -16M with 5982e541 OOM-proof 297 MiB lazy-graph reserve)
FLARE_BIN=./flare-core/flare-cli/target/release/flare \
CORE_DIR=/path/to/exported/gb202-tp3-... \
./serve.sh

# Optional experimental Elastic Scratch VMM (default OFF; opt-in only)
EXTRA_ARGS="--elastic-scratch-vmm" \
FLARE_BIN=./flare-core/flare-cli/target/release/flare \
CORE_DIR=/path/to/exported/gb202-tp3-... \
./serve.sh
```
