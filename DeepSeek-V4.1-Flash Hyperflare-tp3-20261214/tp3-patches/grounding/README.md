<!-- Version 2026-12-15 -->
# Optional V4.1 tool argument grounding fix

Use this only with the pinned Wave 45.3 sources. The V4.1 renderer in `5a548e5c` treats markers such as `<｜box｜>` in replayed assistant tool arguments as ordinary text. This changes prompt IDs even when the DSML text looks identical. See [the upstream discussion](https://github.com/NVIDIA/hyperflare-inference/issues/1114#issuecomment-7708529197) and [the proposed implementation and regression test](https://github.com/local-inference-lab/deepseek-recipe/pull/4).

The patch preserves the eight grounding markers in parameter keys and serialized values. Tool names, user text and tool results keep their existing behavior. It affects the CLI's Rust frontend and requires no weight conversion or Core re-export. It does not address multi-image color accuracy.

## Apply before building the CLI

Start from a clean stack after [EXPORT.md section 2](../../EXPORT.md). Keep the same shell with `STACK_ROOT` and an absolute `RECIPE_DIR`. Run the block once. The local checkout must remain alongside `flare-core` for future builds.

```bash
(
  set -eu
  cd "$STACK_ROOT"
  FIX="$RECIPE_DIR/tp3-patches/grounding"
  git clone https://github.com/local-inference-lab/deepseek-recipe.git deepseek-recipe
  git -C deepseek-recipe checkout --detach 5a548e5caf206009cef9b3c7266c4dd7d29a7553
  git -C deepseek-recipe apply --check "$FIX/deepseek-recipe.patch"
  git -C flare-core apply --check "$FIX/flare-cli.patch"
  git -C deepseek-recipe apply "$FIX/deepseek-recipe.patch"
  git -C flare-core apply "$FIX/flare-cli.patch"
  cargo test --locked --manifest-path deepseek-recipe/Cargo.toml \
    -p deepseek-recipe-encoding --test v41_tool_grounding
  cargo tree --locked --manifest-path flare-core/flare-cli/Cargo.toml \
    -i deepseek-recipe-encoding
)
```

The test should pass and the dependency tree should show the local `deepseek-recipe-encoding` path under `flare-helios`. Continue with [EXPORT.md section 3](../../EXPORT.md), including its normal `cargo build --locked --release` command. The CLI manifest overrides all four related crates together to keep their Rust types consistent. Only the CLI lockfile switches those packages to local paths.

## Revert

In the same stack, reverse the two patches and rebuild the CLI with the original command. These patches leave the three published Wave 45.3 patches intact.

```bash
(
  set -eu
  cd "$STACK_ROOT"
  FIX="$RECIPE_DIR/tp3-patches/grounding"
  git -C flare-core apply --reverse --check "$FIX/flare-cli.patch"
  git -C deepseek-recipe apply --reverse --check "$FIX/deepseek-recipe.patch"
  git -C flare-core apply --reverse "$FIX/flare-cli.patch"
  git -C deepseek-recipe apply --reverse "$FIX/deepseek-recipe.patch"
)
```
