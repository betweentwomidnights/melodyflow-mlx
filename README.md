# melodyflow-mlx

This implementation is a staging ground for running an optional MLX backend
inside gary4local/gary4juce
([betweentwomidnights/gary-localhost-installer-mac](https://github.com/betweentwomidnights/gary-localhost-installer-mac),
[betweentwomidnights/gary4juce](https://github.com/betweentwomidnights/gary4juce)).

MelodyFlow reference backend:
[betweentwomidnights/melodyflow](https://github.com/betweentwomidnights/melodyflow)

## Important Notes

- this repo is currently focused on MelodyFlow `edit` only (the gary4juce use case).
- Gradio exposes A/B testing for:
  - Torch baseline (`mps`/`cpu`/`cuda` device selection)
  - MLX patched flow (`parity-first`)
  - MLX native flow (`experimental`)
  - comparison modes (`sequential` recommended to avoid MPS OOM on heavy runs)
- MLX codec modes:
  - `torch` codec (default, stable)
  - `native` codec (experimental; uses deterministic `mean` prompt mode by default for stability)
- current status: native MLX codec output can still differ audibly from torch codec output in ear tests
- future work may include:
  - additional optimization/tuning for the MLX codec path
  - text2audio support from MelodyFlow
- for questions or complaints: [Discord](https://discord.gg/T8HVqwQw6T)

## Quickstart In 3 Commands

```bash
./scripts/pin_deps.sh
./scripts/setup_venv.sh
./run_gradio.sh
```

Then open `http://127.0.0.1:7861`.

## Project Snapshot

- smoke-tested Gradio A/B harness for Torch vs MLX edit paths
- plugin-like defaults wired for ear tests (`cinematic_epic`, euler schedule, regularization)
- detailed command catalog moved to `docs/running_melodyflow_edit.md`
- milestone log archived in `docs/project_history.md`

## Layout

```text
melodyflow-mlx/
  README.md
  app.py
  run_gradio.sh
  docs/
  scripts/
  melodyflow/
  mlx-examples/
  runs/
```

## Pinning Dependencies

Use the helper to clone/update and checkout known SHAs:

```bash
./scripts/pin_deps.sh
```

Current pinned default:

- `mlx-examples`: `e52c128d113f10546f0fa391f87edcc58d3880cb`

You can override SHA when needed:

```bash
MLX_EXAMPLES_SHA=<sha> ./scripts/pin_deps.sh
```

Set `PIN_DEPS_FETCH=1` if you want to force `git fetch` for existing clones.

## Python Environment

Use a local venv with Python 3.11:

```bash
./scripts/setup_venv.sh
source .venv/bin/activate
```

Optional setup flags:

- `PYTHON_BIN=python3.11` to pick interpreter
- `INSTALL_DEPS=0` to skip pip dependency install
- `UPGRADE_PACKAGING_TOOLS=1` to run `pip/setuptools/wheel` upgrade step

## Detailed Docs

- `docs/running_melodyflow_edit.md`
- `docs/implementation_plan.md`
- `docs/gary4local_mlx_mps_integration_plan.md`
- `docs/project_history.md`
