# External repositories and directory layout

The harness measures engines that live **outside** this checkout. The engine
binaries build from separate repositories, and the weights sit in model trees
of their own ([`docs/model-locations.md`](model-locations.md)). A machine that
clones only `local-llm` cannot reproduce a published stack until it has them.

This page lists every engine tree that `benchmarks/agent/tasks.toml` names,
where to get it, and how a path resolves.
`benchmarks/agent/test_external_repos.py` asserts that every `engine_tree` in
`tasks.toml` is named here.

## How a path resolves

Every checkout defaults to `~/git/<name>`; release archives and virtualenvs sit
under `~/engines/` or `~/venvs/`. `~` is the current user's home.

- **`DS4_ROOT`**: where the default ds4 engine lives (default `~/git/ds4`).
  `run.py` and `decode_ab.py` (via the `DS4` env var) read it.
- **`engine_tree`**: a per-backend field in `tasks.toml`. It records the tree a
  backend's server was built from, feeds engine provenance
  (`engine_identity.identity`), and lets `run.py` confirm that the running
  server matches. On a different layout, edit the `engine_tree` or add a
  symlink from the default path.
- **`recipe_dir`**: most two-Spark backends name a cloned community recipe
  (scripts and Dockerfiles) instead of an engine tree, often with a
  `recipe_pin` commit. The clone and pin for each pick are in that machine's
  [`howto.md`](../hardware/Cortex-X925-128GB-GB10-x2/howto.md).

A path is **provenance and a launch hint, not an automatic clone**. You clone
the trees yourself. Versions are not pinned here: the policy is always-latest,
`preflight.py` refuses an engine behind its latest release (#1049), and each
result row stamps the exact sha it ran on.

- **`engine_pin`** and **`engine_pin_reason`**: the exception for a venv
  engine, like `recipe_pin` for a recipe. The gate reads a venv at exactly the
  pinned version as `pinned`, warns about each newer release, and refuses any
  other version. A pin without a reason refuses, and so does a pin on a
  backend that is not a venv engine. Backends that share a venv must give it
  one pin. Each row records the pin and its reason in `env.engine_pin`, and
  `scripts/report.py` prints them (#1744).

## The repositories

| local path | origin | engine | tracks | for |
|---|---|---|---|---|
| `~/git/ds4` | `evanwtf/ds4` (private fork of `antirez/ds4`) | ds4 | `main` | the default ds4 engine (`DS4_ROOT`): DeepSeek-V4, Qwen3.8-Flash-Next, GLM |
| `~/git/ds4-main` | `evanwtf/ds4` | ds4 | `main` | a second ds4 worktree at the tip of main, for A/B baselines |
| `~/git/ds4-ivan-qwen38fn` | `evanwtf/ds4` | ds4 | PR #991 head | Qwen3.8-Flash-Next upstreaming (antirez/ds4#991); the level-2 tensor-tile builds (#328) |
| `~/git/ds4-mainline-0aaea5a2` | `antirez/ds4` | ds4 | `0aaea5a2` (main) | upstream main as of 2026-09-29; the `qwen38fnds4main` tree (#834) |
| `~/git/ds4-metal` | `ivanfioravanti/ds4-metal` | ds4 | `qwen3.8-flash-next` | the Metal-optimized ds4 fork; the older engine tree for the qwen fast-packs |
| `~/git/ds4-metal-head` | `ivanfioravanti/ds4-metal` | ds4 | fork head | the current ds4-metal head, for the stale-tree re-measures (#228) |
| `~/git/ds4-metal-228` | `ivanfioravanti/ds4-metal` | ds4 | `6c1e8367` line | the #228 tree that dispatches only `qwen4exp` (#279) |
| `~/git/llama.cpp` | `ggml-org/llama.cpp` | llama.cpp | `master` | the GGUF baseline engine (Metal) |
| `~/git/llama.cpp-upstream` | `ggml-org/llama.cpp` | llama.cpp | `master` | a second worktree for a PR-vs-master A/B |
| `~/git/mlx-serve` | `ddalcu/mlx-serve` | mlx-serve | `main` | the MLX serving engine (Apple Silicon) |
| `~/git/mlx-serve-main` | `ddalcu/mlx-serve` | mlx-serve | `3a9181f` | main with the Responses content-parts fix (`92d1c1a`), before a release; the `qwen38fnmlxservenopld-main` tree (#707) |
| `~/git/mlx-serve-6dea4241` | `ddalcu/mlx-serve` | mlx-serve | `6dea4241` | main with Prism Bonsai 2 support (`89eeb249`), before a release; the `bonsai2mlxserve` tree (#479) |
| `~/git/hyperflare-inference-1459` | `NVIDIA/hyperflare-inference` | hyperflare | `v0.3.2` (`c0c4f798`) plus local commit `d4a30dc0` | a worktree of `~/git/hyperflare-inference` on branch `local/1459`, on both Sparks; the local commit is `hardware/Cortex-X925-128GB-GB10-x2/hyperflare/1459-skip-zero-preferred-cluster.patch`; `flare-cli/target/release/flare` serves the `glm53ffp4hyperflaredual2xrc` arm (#1459) |
| `~/git/hyperflare-inference-v071` | `NVIDIA/hyperflare-inference` | hyperflare | `v0.7.1` (`a2606642`) plus local commit `f95c6d6f` | a worktree of `~/git/hyperflare-inference` on branch `local/1548-v0.7.1`, on both Sparks; the local commit is `hardware/Cortex-X925-128GB-GB10-x2/hyperflare/1548-v0.7.1-skip-zero-preferred-cluster.patch`; `flare-cli/target/release/flare` serves the `glm53ffp4hyperflarev071dual2xrc` arm (#1548) |
| `~/git/sushi` | `beamivalice/sushi` | sushi | `v1.0.2` (`1a5332d`) | a detached mlx-serve fork for Qwen3.8-Flash-Next EXL3 packs, built with the repo's pinned Zig 0.17 nightly and MLX submodules; the `qwen38fnsushi4` tree (#749) |
| `~/venvs/vllm` | pip (`vllm`) | vllm | release | the vLLM engine on the DGX Spark: a virtualenv, **not a git checkout** |
| `~/venvs/vllm-0.32.0` | pip (`vllm==0.32.0`) | vllm | `0.32.0` | vLLM 0.32.0 on the worker Spark (#1088), on a uv-managed Python 3.12: the worker has no `python3-dev`, and Triton compiles against `Python.h` |
| `~/venvs/vllm-0.34.0` | pip (`vllm==0.34.0`) | vllm | `0.34.0` (`engine_pin`) | vLLM 0.34.0 on the head Spark (#1711), uv-managed Python 3.12, torch 2.14.0+cu130 from PyPI; pinned because 0.35.0 does not load on driver 580.178.04 (#1744) |
| `~/engines/tensorfold-dl-1.0.9/tensorfold-1.0.9-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.0.9` | the `nemotron35ltf109rcdgx` tree (#1066) |
| `~/engines/tensorfold-dl-1.0.10/tensorfold-1.0.10-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.0.10` | the `nemotron35ltf1010rcdgx` and `nemotron35ltf1010c262rcdgx` trees (#1066) |
| `~/engines/tensorfold-dl-1.0.11/tensorfold-1.0.11-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.0.11` | the `nemotron35ltf1011c262rcdgx` tree (#1066) |
| `~/tensorfold-native/tensorfold-1.1.3-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.1.3` | GLM-5.3-Flash on two CUDA ranks via `scripts/tensorfold_native_two_node.py`, with `libnccl.so.2` from `vllm/vllm-openai:v0.32.0` in `~/tensorfold-native/nccl` (the archive ships none) (#1095) |
| `~/tensorfold-native/tensorfold-1.3.4-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.3.4` | the same launcher, NCCL copy and weights as the 1.1.3 tree above; the first release with the two-GB10 GLM prefill changes (#1469). The archive and its inner `SHA256SUMS` were checked on both nodes on 2026-11-22. |
| `~/tensorfold-native/tensorfold-1.4.0-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.4.0` | GLM-5.3-Flash NVFP4 + DFlash2 on two CUDA ranks (`glm53fnvfp4tfnative140dual2x`, #1684) via `scripts/tensorfold_native_two_node.py` (`--tp 2`, `TF_RANK_SECRET_FILE`, `libnccl.so.2` in `~/tensorfold-native/nccl`), and single-Spark TensorFold `v1.4.0` screens (`inkling2mininvfp4tfnative140rcdgx`, #1624, #1685, #1688). The archive and its inner `SHA256SUMS` were checked on both nodes on 2026-12-07. |
| `~/tensorfold-native/tensorfold-1.4.2-linux-aarch64` | release archive (`ashhart/TensorFold`) | tensorfold | `v1.4.2` | Single-Spark Inkling 2 Mini NVFP4 + DFlash2 (`inkling2mininvfp4dflash2tfnative142rcdgx`, #1717 Arm 1) and dual-Spark GLM-5.3-Flash EXL3 4bpw + DFlash2 (`glm53fexl3dflash2tfnative142dual2x`, #1717 Arm 2) via `scripts/tensorfold_native_two_node.py` (`--tp 2`, `TF_RANK_SECRET_FILE`, `libnccl.so.2` in `~/tensorfold-native/nccl`). The archive and its `.sha256` were checked on both nodes on 2026-12-11. |
| `~/smalltide/v0.4.3/smalltide-v0.4.3-linux-aarch64-cuda` | release archive (`raspy135/SmallTide`) | smalltide | `v0.4.3` (`49959b5c00`) | Mistral 5 Nano on one Spark (`mistral5nanomxfp4mtpsmalltidedgx`, #1790). The release publishes no checksum file; the archive's sha256 is in `docs/approved-sources.md`. The packed experts and the weight symlinks are in `~/smalltide/models/NemoChonk-Nano-95B-A7B-Preview`. |
| `~/tessera/v0.8.14` | release binary (`kindlingai/tessera`) | tesserax | `v0.8.14` (`76a511fecc`) | Qwen4-35B-A3B EXLR8 k4 on one Spark (`qwen435ba3bexlr8k4dflash2tesseraxdgx`, #1792), and the same variant `k4` on two Sparks (`qwen435ba3bexlr8k4dflash2tesseraxdual2xrc`), on both nodes. The `@73fae1d0c5` directory there is used by no backend (`docs/approved-sources.md`). The directory holds only `tesserax-linux-arm64`; its sha256 is in `docs/approved-sources.md` and `run.TESSERAX_RELEASES`. Its weights are in `~/.cache/tessera/recipes/hf/kindlingai/`. |
| `~/tessera/recipes` | `kindlingai/recipes` | tesserax recipe | `b238f71e12` | the v2 recipe folder `qwen4-35b-a3b/` that the #1792 launch names with `--recipe`; preflight checks it against `recipe_pin`. |
| `~/rexl3/v0.1.5` | release binary (`REXL3/REXL3`) | rexl3 | `v0.1.5` (engine commit `5b710c61`) | DeepSeek-V4.1-Flash-1214 SAGE 2.84 bpw and 1.55 bpw on two Sparks (`dsv41f1214sage284rexl3dual2xrc`, `dsv41f1214sage155rexl3dual2xrc`, #1791). It holds `rexl3-serve-0.1.5-5b710c61-linux-aarch64-sm121` alone among the `rexl3-serve-*` files: the version is read from that name. The sha256 of each downloaded asset is in `docs/approved-sources.md`. The recipe checkout is `~/rexl3/recipe` at `c03c45fb9b`. |
| `~/engines/tandemllm-0.8.3/src` | `0xBakeer/TandemLLM` | tandemllm | `v0.8.3` (`792087c`) | set up by its own `install.sh --ref v0.8.3 --dir ~/engines/tandemllm-0.8.3 --no-start`; currency reads `src/VERSION`; the `qwen3827btandem083nvfp4nothinkrcdgx` tree (#1067) |
| `~/engines/llama.cpp-b11642` | `ggml-org/llama.cpp` | llama.cpp | `b11642` (`2639a3b`) | the #1086 refresh (#1089, #1090, #1094) |
| `~/engines/llama.cpp-b11669` | `ggml-org/llama.cpp` | llama.cpp | `b11669` (`620d222`) | the first tag with Nemotron 3.5 Super VL / Bolt support (ggml-org/llama.cpp#30520), for the #1103 Bolt screen |
| `~/engines/llama.cpp-b11700` | `ggml-org/llama.cpp` | llama.cpp | `b11700` (`23f7aab`) | the #1090 refresh, 2026-10-16 |
| `~/engines/llama.cpp-b11827` | `ggml-org/llama.cpp` | llama.cpp | `b11827` (`970b51c`) | the #1090 refresh, 2026-10-22, on both nodes; served from the head |
| `~/git/inkling2-exl3` | `oracle9i88/inkling2-exl3` (MIT fork of `0xSero/inkling2-exl3`) | exllamav3 | `spark` at `32419261` | the Inkling 2 overlay for exllamav3 v1.6.6 on two Sparks; the `inkling2sexl3255evanguodual2xrc` tree (#1435). On both nodes, with the build beside it in `~/engines/inkling2-exl3-32419261` (below) |
| `~/ling31-tensorfold` | `bertholomus/TensorFold` (fork of `ashhart/TensorFold`) | tensorfold | `ling-3.1-tp2` at `72f16e48` | the `bailing_v3` family on TensorFold v0.6.6's Python CUDA engine; the tree of `ling31f1019exl3tfbertnothinkdual2xrc` and its drafts-off arm `ling31f1019exl3tfbertnothinknomtpdual2xrc` (#1309). On both nodes, run from source in `nvcr.io/nvidia/pytorch:26.07-py3`, its CUDA extensions built by `scripts/ling31_two_node.py prepare` into `~/engines/ling31-tf-72f16e48`. Kept apart from `~/tensorfold-native` and `~/bert-tensorfold`, which other backends use |
| `~/ling31-tf-recipe` | `bertholomus/ling-3.1-tensorfold-tp2-2xgb10` | — | `v0.2.0` (`6088f47241`) | the recipe: settings, `serve/prebuild.py`, `serve/evict_page_cache.sh`, `serve/watchdog.sh` (mounted read-only into each rank's container); the backend's `recipe_dir` (#1309) |
| `~/miaai-qwen4-35b-fp8` | `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark` | tensorfold | `9d5ad0d914` | single-Spark Qwen4-35B-A3B FP8 + DFlash2 TensorFold Zig recipe (`qwen435ba3bfp8tfmiaaircdgx`, `qwen435ba3bfp8tfmiaainothinkrcdgx`, #1685); builds `tensorfold:source` locally from vendored `TensorFold/Dockerfile.source` |
| `~/miaai-inkling2-small` | `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` | tensorfold | `bea5f8f8e0` (`v1.2`) | two-Spark Inkling 2 Small EXL3 2.55 bpw + DSpark TensorFold Zig recipe (`inkling2sexl3255tfmiaaiv12dual2xrc`, #1687); builds `tensorfold-inkling2-small:tp4-29b5f93` locally from `ajensenwaud/TensorFold @29b5f9385c29` + 89 patches |
| `~/miaai-inkling2-mini` | `MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold` | tensorfold | `e4e3193977` | single-Spark Inkling 2 Mini NVFP4 + DFlash2 TensorFold Zig recipe (`inkling2mininvfp4dflash2tfmiaaircdgx`, #1688 Arm 2); builds `tensorfold-inkling2:c4-dc2ca8a` locally from `jschmied/TensorFold @dc2ca8a1785d` + patches `65fb1da82334` |
| `~/quasar-eval` | `Lesilva/quasar` | sglang | `70ef02f249` (`v0.19.9-1-g70ef02f`) | single-Spark GB10 SGLang + FlashInfer 0.7.6.post1 stack (`qwen435ba3bfp8quasardflash2nothinkrcdgx`, #1678); builds `quasar:70ef02f-gb10` locally from upstream `sgl-project/sglang @3f85a4d36a7c` + 31 Quasar patches + `sm_121a` `qfuse_ext.so` |
| `~/miaai-glm53-single-spark` | `MiaAI-Lab/GLM-5.3-Flash-Single-DGX-Spark` | tensorfold | `ccfc2be6` (`v1210`) | single- and dual-Spark GLM-5.3-Flash EXL3 + DFlash2 TensorFold Zig recipe (`glm53fexl325dflash2tfmiaaircdgx`, #1716, and TP=2 v2-4bpw #1718); builds `tensorfold-glm53-spark:d9244d16f2dc` locally from `ashhart/TensorFold @81de26f64967` + 96 patches |

Notes:

- **The TensorFold archives are not git checkouts.** Each is sha256-checked
  against its release, and currency reads its `VERSION` file.
- **The `~/engines/llama.cpp-b*` trees are CUDA builds for GB10.** Clone, check
  out the tag, and build with
  `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF --target llama-server`.
  `currency.tag_engine_item` checks each against the newest release tag.
- **The inkling2-exl3 build is not in its checkout.** `~/engines/inkling2-exl3-32419261` holds
  `build/exllamav3` (exllamav3 `v1.6.6` at `bd1f5191`, with the fork's `patches/` and `overlay/` applied,
  extension built with `TORCH_CUDA_ARCH_LIST=12.1 python setup.py build_ext --inplace`) and `wheels/`
  (`spark/requirements-spark.lock`, hash-checked), both made inside `nvcr.io/nvidia/pytorch:26.07-py3`
  as the fork's README says. That lock leaves out `huggingface-hub`, and the image ships 1.24.0 where
  `transformers==5.23.0` needs 1.31 or later, so `wheels/` also holds five PyPI wheels, each checked
  against its PyPI sha256 (#1435): `huggingface_hub==1.33.0`, `hf-xet==1.8.0`, `typer==0.27.3`,
  `annotated-doc==0.0.5` and `shellingham==1.5.4`. Their hashes are in
  `requirements-extra-local.lock` beside `wheels/`. `scripts/inkling2_two_node.py` refuses a node whose checkout is not at
  the pinned sha or whose extension is missing.
- **ds4 is one repository, several worktrees.** `~/git/ds4`, `~/git/ds4-main`
  and `~/git/ds4-ivan-qwen38fn` are the same `evanwtf/ds4` fork at different
  commits, so an A/B can keep two ds4 builds resident. PR worktrees
  (`~/git/ds4-pr<N>`) are made as needed; only the ones in `tasks.toml` appear
  above. `ds4-metal` is a different repository, not a worktree.
- **No machine needs every tree.** `tasks.toml` is shared across the fleet
  ([`hardware/MACHINES.md`](../hardware/MACHINES.md)), so it names trees that
  only another machine builds. The test checks this page against the config,
  never against the disk.

## Getting them

```sh
mkdir -p ~/git && cd ~/git
git clone https://github.com/antirez/ds4.git                # the evanwtf/ds4 fork is private
git clone https://github.com/ivanfioravanti/ds4-metal.git
git clone https://github.com/ggml-org/llama.cpp.git
git clone https://github.com/ddalcu/mlx-serve.git
```

Build each per its own README, point `DS4_ROOT` at your ds4 checkout, and
confirm that the `engine_tree` paths in `tasks.toml` resolve. `preflight.py`
reports which trees it can see and whether any is behind its upstream.
