# Qualification & Study Summary — tp2-nvfp4-experimental-20261204

Tested package: `ds41-1017-engram-fp8@gb202-tp2-202612041656` (`HOT=251`, `PARK=0-39`, `GLOBAL_HOT_BUDGET=1` → `93.88%` route coverage / `6.12%` cold, `PREFILL=15360`, `SKIP_SUFFIX=15360`, `MAXC=8`, `DRAFTS=5`, `WOA_SINGLE=1`, single **WARMIND 1.3 DUO** package, `model.safetensors` sha256 `d81a0d47...`)  
Binary: `AzallazA/hyperflare-inference@v0.5.0-tp2-nvfp4-experimental-20261204` (`68d58222`, `flare` sha256 `bae3d92d...`)  
Kernels / Recipes: `AzallazA/flashinfer@tp2-nvfp4-experimental-20261204` (`6d6bcda42`), `hyperflare-recipes` `5ca7f099` (`+41 / -4` over `607926d0` / upstream `39c157a4`)  
Serve configuration: `ENGRAM=disk`, `ENGRAM_CACHE=32GiB`, `PREFETCH_WORKERS=2`, `STACK_LIMIT=128 B`, `HEADROOM_MIB=64`, `LAZY_SPEC_SLOTS=8`, `LAZY_SPEC_SLOT_CAP_MIB=12`, `BUDGET=32`, `ALPHA=1.0`, `PREFIX_CACHE=8G`  
Live KV & Memory: **`1,135,872` live KV tokens** (`8,874` pages, `1.9 GiB`), **`269` shared snapshot slots**, `93.62 GiB/GPU` loaded (`186.5 GiB` GPU + `92.4 GiB` host), `pool0 = 1,104 MiB`, `PeerStorage = 64 MiB`, `~94 GiB` host RAM free (`256 GB` host), `52–53 s` cold boot.

| Gate | Result | Exact Detail |
|---|---|---|
| **WARMIND 1.3 DUO (`verify.py --expect-duo`)** | **PASS (`4/4`)** | Default `0.0` matches omitted `core_parameters`; `1.0` steers; parameter-salted prefix cache & `1.5→1.0` clamp (`hit=3057` initial, `hit=3059` final clean boot); `8/8` concurrent interleaved `0.0` & `1.0` exact match; HTTP 400 on undeclared key. |
| **Greedy Corruption (`verify_fix.py 10`) — Pre-Bench** | **PASS** | `10` runs, `1,505` tokens: **`0` TRUE corruptions**, `25` natural-uncertainty flags, `0` retries, `0` skipped. |
| **Greedy Corruption (`verify_fix.py 10`) — Post-Bench** | **PASS** | Heat-soaked after full `C=1..8` decode + `38.9K`-token Tetris: `10` runs, `1,673` tokens: **`0` TRUE corruptions**, `14` natural-uncertainty flags, `0` retries, `0` skipped. |
| **Prefill vs. Decode Consistency (`consistency.py 48 4`)** | **PASS** | `ENGRAM=disk` (`32 GiB` row cache): `192` positions → **`top-1 agree = 0.943`**, **`0` decode top-1 missing from prefill top-5**, median `\|dlogprob\| = 0.0041`, `p90 = 0.0982`, `p99 = 0.6224`, `max = 1.4059`. |
| **Long-Context NIAH** | **PASS** | `37,970` prompt tokens, `49` completion tokens in `2.89 s`, exact needle recall (`74918263`). |
| **Disk Engram Lookahead Prefetch** | **PASS** | `flare_engram_prefetch_rows_loaded_total = 744` (qual) / `312` (bench), **`flare_engram_prefetch_errors_total = 0`**, decode Engram wait `13.1–70.0 µs/step`. |
| **Standalone Cold Prefill (`llm-decode-bench v0.9.2`)** | **PASS** | `8K/32K/64K/128K/256K` = **`11,231 / 16,844 / 19,683 / 21,007 / 20,631`** client tok/s (**`11,337 / 16,970 / 19,771 / 21,123 / 20,731`** server GPU tok/s). |
| **Sustained Decode (`llm-decode-bench v0.9.2`, `32K` / `128K`)** | **PASS** | `C=1`: **`149.0 / 154.2 tok/s`** (`14.183 / 13.435 ms/g`, `70.4 / 74.4 v/s`, `66.9 / 54.7 GB/s` PCIe RX); `C=4`: **`287.3 / 274.2`** (`25.449 / 27.164 ms/g`, `84.1 / 85.3 GB/s` RX); `C=6`: **`319.7 / 332.3`** (`31.373 / 31.020 ms/g`, `80.1 / 86.1 GB/s` RX); `C=8`: **`369.1 / 366.6 tok/s`** (`34.818 / 42.177 ms/g`, **`83.2 / 89.2 GB/s` avg, `98.8 GB/s` peak RX**). |
| **Real-World Coding (`tetristest.py`)** | **PASS** | **`131.73 tok/s`** sustained (incl. TTFT), **`176.12 tok/s` MAX** (`38,970` completion tokens in `295.8 s`). |
| **Clean-Checkout Patches & Hardware Stability** | **PASS** | Both patches (`39c157a4` standalone and `607926d0` delta) pass `git apply --check`; **`0` new NVRM Xids** across entire campaign (`XID_BEFORE=423`, `XID_AFTER=423`). |
