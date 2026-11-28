# qualification qual-tp3-wave15.2-20261128.1

package: `ds41-1017-engram-fp8@gb202-tp3-202611282136` (Wave 15.2 Global `HOT=375`, WARMIND v1.1 default, `steering_scale=0`, `model.safetensors` sha256 `920d2ff7...`)  
binary: `v0.4.1-tp3-20261128.1` (`3b0f3d5b`, sha256 `32aa83771293...`)  
KV tokens: `2,405,504` (`228` shared snapshot slots with desktop `gdm`; `~2.43M` headless; `STACK_LIMIT=48 B`, largest kernel stack `32 B`)  

| gate | result | detail |
|---|---|---|
| Rust unit tests (`flare-core`) | PASS | `2,716+` Rust tests + `128/128` `execution::` tests (`#572`, `io_uring`/Engram, HTTP `AdmissionError`, ELF cubin dedup) |
| Python unit tests (`ignition` + `b12x` + `recipes`) | PASS | `317` Ignition pytest + `717` `b12x` CPU pytest (`#154/#155/#158`) + `1,058+` recipes pytest (`0` failed) |
| `verify_fix.py 10` (pre- & post-soak) | PASS | `0` TRUE corruptions pre-soak (`1,516` tok) and post-soak (`1,656` tok, `0` retries, `0` skipped) |
| consistency (`48 × 4`, `--no-history-drafts`) | PASS | `192` positions: top-1 `0.984`, `0` missing from prefill top-5, med `\|dlogprob\| 0.0042`, `max 0.5210` |
| consistency (`48 × 4`, `--history-drafts`) | PASS | `192` positions: top-1 `0.958`, `0` missing from prefill top-5, med `\|dlogprob\| 0.0050` |
| 6-case NIAH (`1.8K` – `270K`) | PASS | `6/6` verbatim (`OMEGA-7491`, `DELTA-3825`, `SIGMA-9104`, `ZETA-5519`, `KAPPA-8832`, `ALPHA-6123` @ `253,187` actual prompt tok) |
| 4× concurrent `95K`-ctx multi-query NIAH (`#154/#155/#158`) | PASS | `4/4` verbatim (`MULTI-1-98071`..`MULTI-4-98371`, `95,063` prompt tok each) in `10.2s`, zero hangs |
| vision / images smoke (`5` cases) | PASS | `5/5` served & verified (`Red`, `Blue`, `Circle`, `Square`, `stripes`) |
| WARMIND v1.1 steering | PASS | `scale=0` unsteered vs `scale=1` verified |
| HTTP hardening (`3/3`) | PASS | corrupt PNG -> `400 invalid_image`, subnormal `steering_scale` -> `400 invalid_request`, `max_tokens=1,100,000` -> `400 context_length_exceeded`, all with `x-request-id` |
| disk Engram multi-lane lookahead prefetch (`#566 + #70`, `4 GiB`, `2` workers) | PASS | `flare_engram_prefetch_rows_loaded_total = 528`, `0` errors; ON (`36.1K / 36.1K / 34.6K`) > OFF (`35.4K / 35.4K / 34.3K`) at `+75 MHz`; `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`) |
| GPU thermal, clock & `P0 → P5` idle soak (`450 W`, `1200–2850 / +800`) | PASS | `65s` GPU-0 idle + `65s` all-3-GPU idle (`P5`, `16.5–17.5 W`) + `427s` 450W heat-soak (`SM avg 2782/2771/2688 MHz`, `0.0%` SW/HW throttle) + `30s` `P0 → P3 → P5` cooldown: **`0` Xids** |
| SAM verbatim copy-draft (`HOT=355` Wave 15) | PASS | `C1 short 1,044.0 tok/s`, `C1 long 916.7 tok/s`, `C4 (4×16 P=64) 1,372.9 tok/s`, `100%` SHA-256 verbatim match |
| clean-checkout patches & tarball packaging | PASS | `hyperflare-recipes-tp3-20261128.patch` & `b12x-tp3-20261128.patch` pass `git apply --check` on fresh `39c157a4` & `0d48af53`; `flare-linux-amd64.tgz` (`13,962,789 B`) built via upstream `packaging/archive.py` and verified |
