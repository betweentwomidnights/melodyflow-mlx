# MelodyFlow MLX Implementation Plan

## Goal

Build an optional MLX backend for MelodyFlow `edit` that can be integrated into gary4local/gary4juce while preserving a reliable Torch/MPS fallback.

## Current State

- Torch baseline `edit` path is working and ear-tested.
- MLX `edit` parity harness is working in:
  - patched mode (`lm.forward` replacement, parity-first)
  - native mode (experimental schedule loop)
- MLX codec conversion parity is implemented and integrated into the MLX edit path.
- Gradio A/B runner is working for all three backend selections.

## Near-Term Priorities

1. tighten native MLX parity further against torch tokens/audio
2. improve runtime in native MLX path without degrading quality
3. maintain Torch/MPS baseline quality as fallback inside gary4local
4. keep reproducible smoke/bench scripts for regression checks

## Mid-Term Candidates

1. optimize and harden the integrated MLX codec path (speed + robustness)
2. evaluate text2audio implementation feasibility in this repo
3. package backend-switch contract for gary4local/gary4juce integration

## Non-Goals For Now

- replacing the gary4juce production path immediately
- removing Torch/MPS support
- broad feature parity beyond `edit` before backend stability is proven
