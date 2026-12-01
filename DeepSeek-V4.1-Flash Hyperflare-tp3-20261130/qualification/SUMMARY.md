# qualification qual-tp3-wave19-20261130

default package: `ds41-1017-engram-fp8@gb202-tp3-202611302235` (Wave 19 Global `HOT=375`, `PREFILL=18432`, `SKIP_SUFFIX=18432`, WARMIND v1.1 default, `steering_scale=0`, `model.safetensors` sha256 `61bfbf8d...`)  
all-resident variant: `ds41-1017-engram-fp8@gb202-tp3-202612010120` (Wave 19 `HOT=384`, 0 parked experts, `PREFILL=18432`, `model.safetensors` sha256 `aefd0b0d...`)  
binary: `v0.5.0-tp3-20261130` (`b77bd598`, sha256 `fe26f13522d2...`)  
KV tokens: **`2,563,072`** (`242` shared snaps, `HOT=375`) / **`1,418,624`** (`134` shared snaps, `HOT=384`), `STACK_LIMIT=32 B`, `HEADROOM_MIB=16`

| gate | result | detail |
|---|---|---|
| Wave 19 kernel & PDL regression tests (`flashinfer@15945f89`) | PASS | `21/21` `test_wave19_kernels.py` PASS + SM120 `M=1..32` `ReadOnlyFnPartialM8`/`ReadOnlyFnPartial` `griddepcontrol_wait()` smoke PASS |
| All-bucket cold prefill probe (`14/14`) | PASS | `b128` through `b18432` (incl. `b2304`, `b12288`, `b15360`, `b18432`) + multi-chunk `42K` PASS on both `HOT=375` and `HOT=384` |
| `verify_fix.py 10` (`HOT=375`, pre- & post-soak) | PASS | `0` TRUE corruptions pre-soak (`1,708` tok) and post-soak (`1,647` tok, `0` retries, `0` skipped) |
| `verify_fix.py 10` (`HOT=384`, pre- & post-soak) | PASS | `0` TRUE corruptions pre-soak (`1,968` tok) and post-soak (`2,002` tok, `0` retries, `0` skipped) |
| consistency (`48 × 4`, `HOT=375`) | PASS | `163` positions: top-1 `0.969`, **`0` missing from prefill top-5**, med `\|dlogprob\| 0.0063`, `p90 0.1531`, `max 0.9054` |
| 6-case NIAH (`1.8K` – `253K`) | PASS | `6/6` verbatim (`OMEGA-7491`, `DELTA-3825`, `SIGMA-9104`, `ZETA-5519`, `KAPPA-8832`, `ALPHA-6123` @ `253,187` actual prompt tok) |
| 4× concurrent `95K`-ctx multi-query NIAH | PASS | `4/4` verbatim (`MULTI-1-98071`..`MULTI-4-98371`, `95,063` prompt tok each) in **`7.8s`**, zero hangs |
| Per-slot generated-token conservation (`/metrics`) | PASS | `16/16` dynamic slots reported, `sum=2457 == flare_generated_tokens_total=2457` |
| Vision / images smoke (`5` cases) | PASS | `5/5` served & verified (`Red`, `Blue`, `Circle`, `Square`, `stripes`) |
| WARMIND `#505` + `/v1/messages` + `warmind-auto` (`:15016`) | PASS | `/v1/models` exposes `core_parameters.steering_scale`, `verify.py --expect-duo` ALL PASS, `/v1/messages` + `warmind-auto` gateway verified |
| Upstream API features (`#619`, `#626`, `#638`) & HTTP hardening (`3/3`) | PASS | `#619` stop-string, `#626` grammar, `#638` `/v1/responses` PASS; corrupt PNG / subnormal `steering_scale` / over-context rejected with typed errors & `x-request-id` |
| Disk Engram multi-lane lookahead prefetch (`4 GiB`, `2` workers) | PASS | `rows_loaded=144`, `0` errors; ON (`48,648 / 48,925 / 48,138`) > OFF (`48,283 / 48,511 / 47,699`) across `64K/128K/256K`; `40K` disk NIAH PASS (`QUARTZ-91847-COBALT`) |
| GPU thermal, clock & clean-reboot soak (`450 W`, `1200–2850`, `+800/+900`) | PASS | `506s` (`HOT=375`) + `471s` (`HOT=384`) sustained 450W heat-soaks (`0.0%` SW/HW throttle) + clean GDM reboot (`nvoc-oc` `+75/+6000` -> post-GDM `+900/+6000`): **`0` Xids** |
| Clean-checkout patches & tarball packaging | PASS | `b12x-tp3-20261130.patch` & `hyperflare-recipes-tp3-20261130.patch` pass `git apply --check` on fresh `0d48af53` & `39c157a4`; `flare-linux-amd64.tgz` (`14,282,024 B`) built via `packaging/archive.py` |
