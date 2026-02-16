# melodyflow-mlx

Bootstrap workspace for porting MelodyFlow inference/editing to MLX on Apple Silicon.

## What is included

- `melodyflow/`: local known-good MelodyFlow backend baseline copied from:
  `/Users/kevingriffing/gary/gary-localhost-installer-mac/melodyflow`
- `scripts/pin_deps.sh`: clones/pins `ml-explore/mlx-examples` at
  `e52c128d113f10546f0fa391f87edcc58d3880cb`
- `scripts/setup_venv.sh`: local Python 3.11 venv setup
- `app.py`: Gradio A/B harness for `Torch` vs `MLX` edit runs
- `scripts/smoke_melodyflow_edit.py`: first smoke test for `MelodyFlow.edit`
- `scripts/export_torch_edit_fixture.py`: exports edit-step torch fixtures for MLX parity
- `scripts/smoke_mlx_t5_conditioning_from_fixture.py`: compares `mlx-examples/t5` conditioning vs torch fixture
- `scripts/smoke_mlx_encodec_roundtrip.py`: runs `mlx-examples/encodec` roundtrip on input audio
- `scripts/smoke_mlx_flow_step_from_fixture.py`: MLX Flow forward parity vs exported torch fixture
- `scripts/smoke_mlx_edit_loop_vs_torch.py`: full edit-loop parity (inversion + forward) with MLX-backed `lm.forward`
- `scripts/bench_mlx_edit_impls.py`: repeated benchmarks across MLX impl modes/dtypes with summary JSON
- `scripts/bench_mlx_flow_dtypes.py`: repeatable dtype benchmark for MLX Flow parity

## Setup In 3 Commands

```bash
cd /Users/kevingriffing/melodyflow-mlx
./scripts/pin_deps.sh && ./scripts/setup_venv.sh
.venv/bin/python app.py --inbrowser
```

This opens a Gradio app where you can run:

- `Torch baseline (MPS/CPU/CUDA)`
- `MLX patched flow (parity-first)`
- `MLX native flow (experimental)`

The UI uses the same smoke scripts and writes outputs under `runs/gradio_ui/...`.

## CLI Ear Test

Run smoke test with plugin-like defaults (uses `prompt.wav` automatically if
present in repo root, variation `cinematic_epic`, `euler` + `25` steps + regularization):

```bash
.venv/bin/python scripts/smoke_melodyflow_edit.py \
  --device auto \
  --variation cinematic_epic \
  --out runs/melodyflow_edit_eartest
```

Prompt override example:

```bash
.venv/bin/python scripts/smoke_melodyflow_edit.py \
  --variation cinematic_epic \
  --prompt "Epic orchestral arrangement with modern hybrid elements..." \
  --input /Users/kevingriffing/melodyflow-mlx/prompt.wav
```

Run full edit-loop parity (same schedule/regularization path as `MelodyFlow.edit`)
while swapping only `lm.forward` to MLX:

```bash
.venv/bin/python scripts/smoke_mlx_edit_loop_vs_torch.py \
  --variation cinematic_epic \
  --device auto \
  --mlx-impl patched \
  --mlx-dtype float32 \
  --out runs/mlx_edit_loop_vs_torch
```

This script writes:

- `input.wav`
- `torch_edited.wav`
- `mlx_edited.wav`
- `tokens.npz`
- `stats.json` (final token/audio parity + trajectory/runtimes)

`--mlx-impl patched` is the parity-first path and recommended default.
`--mlx-impl native` runs an experimental native MLX schedule loop to explore speed tradeoffs.

## Advanced Parity Utilities

Export a fixture using plugin-like edit settings:

```bash
.venv/bin/python scripts/export_torch_edit_fixture.py \
  --variation cinematic_epic \
  --out runs/torch_edit_fixture
```

Run MLX T5 parity against the exported fixture:

```bash
.venv/bin/python scripts/smoke_mlx_t5_conditioning_from_fixture.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --dtype float32
```

Run MLX EnCodec roundtrip smoke (using `mlx-community/encodec-48khz-float32` by default):

```bash
.venv/bin/python scripts/smoke_mlx_encodec_roundtrip.py \
  --input /Users/kevingriffing/melodyflow-mlx/prompt.wav \
  --out runs/mlx_encodec_roundtrip
```

Run MLX Flow forward parity against fixture tensors:

```bash
.venv/bin/python scripts/smoke_mlx_flow_step_from_fixture.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --dtype float32
```

`float32` is recommended for parity debugging. `bfloat16` is available for
speed experimentation but has noticeably larger forward error.

The flow parity report includes:

- raw Flow outputs (`cond`, `cfg`)
- derived CFG-guided velocity parity
- one-step Euler update parity (`z_next = z + v * dt`)

Quick dtype benchmark:

```bash
.venv/bin/python scripts/bench_mlx_flow_dtypes.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --repeats 5 \
  --dtypes float32 bfloat16
```

Benchmark impl/dtype combinations:

```bash
.venv/bin/python scripts/bench_mlx_edit_impls.py \
  --steps 8 \
  --repeats 3 \
  --impls patched native \
  --dtypes float32 \
  --no-progress
```

Writes per-run raw outputs plus `summary.json` under `runs/mlx_edit_impl_bench/<run-id>/`.

Artifacts are written under `runs/...`:

- `input.wav`
- `edited.wav`
- `stats.json`

Note: the smoke harness fails fast on non-finite (`NaN`/`Inf`) edit outputs unless
you pass `--allow-non-finite`.

## Maintenance

- Re-sync local MelodyFlow baseline from the existing MPS repo:

```bash
./scripts/sync_melodyflow_from_local.sh
```

Set `MELODYFLOW_SOURCE_DIR=/custom/path` to override source location.
