# Project History

Archived milestone summary for `melodyflow-mlx`.

## Milestone Progress (Completed)

- baseline MelodyFlow local environment copied and pinned for repeatable smoke tests
- Torch `edit` smoke and ear-test harness working with plugin-like defaults
- MLX T5 conditioning parity checks wired from exported torch fixtures
- MLX EnCodec roundtrip smoke harness integrated for codec experiments
- MLX Flow single-step parity harness implemented
- full MLX `edit` loop parity harness implemented:
  - patched mode (`lm.forward` replacement)
  - native mode (experimental full MLX schedule path)
- Gradio A/B app implemented for backend listening tests

## Scope Notes

- main target is `edit` functionality for gary4juce usage
- MLX path is optional and comparative against Torch/MPS
- quality is evaluated primarily by ear tests, not strict deterministic parity

## Note

The top-level README intentionally stays short; this file keeps milestone context.
