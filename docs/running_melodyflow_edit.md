# Running MelodyFlow Edit

This page collects command examples for Torch/MLX MelodyFlow edit runs, parity checks, and Gradio usage.

## Gradio

Launch the A/B app:

```bash
./run_gradio.sh
```

Equivalent explicit command:

```bash
./.venv/bin/python app.py --server-name 127.0.0.1 --server-port 7861 --inbrowser
```

If localhost access is restricted in your environment:

```bash
./.venv/bin/python app.py --server-name 127.0.0.1 --server-port 7861 --inbrowser --share
```

The app exposes:

- backend select:
  - `Torch baseline (MPS/CPU/CUDA)`
  - `MLX patched flow (parity-first)`
  - `MLX native flow (experimental)`
- MelodyFlow variation and optional prompt override
- source prompt
- solver/steps/flowstep/regularization controls
- auto-trim and safety toggles
- output audio + run stats + command logs
- comparison mode:
  - `Sequential (separate runs, recommended)` avoids MPS OOM by running torch reference and MLX in separate processes
  - `Integrated (single run)` runs torch+MLX parity in one process

## CLI Ear Tests

Torch baseline smoke with plugin-like defaults:

```bash
./.venv/bin/python scripts/smoke_melodyflow_edit.py \
  --device auto \
  --variation cinematic_epic \
  --out runs/melodyflow_edit_eartest
```

Full MLX parity harness (patched flow path):

```bash
./.venv/bin/python scripts/smoke_mlx_edit_loop_vs_torch.py \
  --variation cinematic_epic \
  --device auto \
  --mlx-impl patched \
  --mlx-dtype float32 \
  --out runs/mlx_edit_loop_vs_torch
```

By default, MLX runs use the torch codec path (`--mlx-codec torch`) for stable parity.
Use `--mlx-codec native` to test the experimental MLX-native codec encode/decode path.
For native codec runs, default prompt mode is `--mlx-native-prompt-mode mean` (deterministic)
to avoid stochastic prompt divergence. Use `--mlx-native-prompt-mode stochastic` for raw behavior.

Native MLX schedule loop path:

```bash
./.venv/bin/python scripts/smoke_mlx_edit_loop_vs_torch.py \
  --variation cinematic_epic \
  --device auto \
  --mlx-impl native \
  --mlx-dtype float32 \
  --out runs/mlx_edit_loop_vs_torch
```

## Benchmarks

Run implementation benchmark across patched/native:

```bash
./.venv/bin/python scripts/bench_mlx_edit_impls.py \
  --steps 8 \
  --repeats 3 \
  --impls patched native \
  --dtypes float32 \
  --no-progress
```

Run flow dtype benchmark from exported fixture:

```bash
./.venv/bin/python scripts/bench_mlx_flow_dtypes.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --repeats 5 \
  --dtypes float32 bfloat16
```

## Fixtures And Parity Utilities

Export torch fixture:

```bash
./.venv/bin/python scripts/export_torch_edit_fixture.py \
  --variation cinematic_epic \
  --out runs/torch_edit_fixture
```

MLX T5 conditioning parity:

```bash
./.venv/bin/python scripts/smoke_mlx_t5_conditioning_from_fixture.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --dtype float32
```

MLX Flow step parity:

```bash
./.venv/bin/python scripts/smoke_mlx_flow_step_from_fixture.py \
  --fixture runs/torch_edit_fixture/<run-id>/fixture.npz \
  --dtype float32
```

MLX EnCodec roundtrip smoke:

```bash
./.venv/bin/python scripts/smoke_mlx_encodec_roundtrip.py \
  --input /Users/kevingriffing/melodyflow-mlx/prompt.wav \
  --out runs/mlx_encodec_roundtrip
```
