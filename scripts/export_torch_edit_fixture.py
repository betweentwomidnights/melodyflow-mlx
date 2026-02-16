#!/usr/bin/env python3
"""Export Torch fixtures from MelodyFlow edit path for MLX parity work."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))

from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models import MelodyFlow  # noqa: E402
from audiocraft.modules.conditioners import (  # noqa: E402
    ClassifierFreeGuidanceDropout,
)
from variations import VARIATIONS  # noqa: E402

DEFAULT_VARIATION = "cinematic_epic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Torch fixtures for MelodyFlow edit-step MLX parity."
    )
    parser.add_argument("--model", default="facebook/melodyflow-t24-30secs")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--variation", default=DEFAULT_VARIATION)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--src-prompt", default="")
    parser.add_argument("--input", default=None)
    parser.add_argument("--input-seconds", type=float, default=4.0)
    parser.add_argument("--input-freq-hz", type=float, default=220.0)
    parser.add_argument("--input-amplitude", type=float, default=0.08)
    parser.add_argument("--solver", default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--target-flowstep", type=float, default=None)
    parser.add_argument("--regularize-iters", type=int, default=None)
    parser.add_argument("--keep-last-k-iters", type=int, default=None)
    parser.add_argument("--lambda-kl", type=float, default=None)
    parser.add_argument("--no-regularize", action="store_true")
    parser.add_argument("--max-token-length", type=int, default=750)
    parser.add_argument("--disable-auto-trim", action="store_true")
    parser.add_argument(
        "--fixture-step-index",
        type=int,
        default=0,
        help="Step index in forward schedule after inversion (0-based).",
    )
    parser.add_argument("--sway-coefficient", type=float, default=-0.8)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--out", default="runs/torch_edit_fixture")
    return parser.parse_args()


def select_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def tensor_stats(t: torch.Tensor) -> dict[str, Any]:
    x = t.detach().cpu().float()
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
    }


def resolve_prompt_text(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    if args.variation not in VARIATIONS:
        raise ValueError(
            f"Unknown variation '{args.variation}'. Use --variation with a valid key."
        )
    variation_cfg = VARIATIONS[args.variation]
    prompt = args.prompt if args.prompt is not None else variation_cfg["prompt"]
    return prompt, variation_cfg


def resolve_input_path(args: argparse.Namespace) -> Path | None:
    if args.input:
        return Path(args.input).expanduser().resolve()
    default_prompt_wav = ROOT_DIR / "prompt.wav"
    if default_prompt_wav.is_file():
        return default_prompt_wav.resolve()
    return None


def build_input_audio(
    args: argparse.Namespace,
    sample_rate: int,
    audio_channels: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    input_path = resolve_input_path(args)
    if input_path is not None:
        waveform, sr = torchaudio.load(str(input_path))
        source = {"kind": "wav", "path": str(input_path)}
    else:
        total_samples = max(1, int(sample_rate * args.input_seconds))
        t = torch.arange(total_samples, dtype=torch.float32) / float(sample_rate)
        mono = args.input_amplitude * torch.sin(2.0 * math.pi * args.input_freq_hz * t)
        waveform = mono.unsqueeze(0)
        sr = sample_rate
        source = {
            "kind": "synthetic_sine",
            "seconds": float(args.input_seconds),
            "frequency_hz": float(args.input_freq_hz),
            "amplitude": float(args.input_amplitude),
        }

    if waveform.dim() != 2:
        raise ValueError(f"Expected waveform [C, T], got {list(waveform.shape)}")

    batch_wave = waveform.unsqueeze(0)
    converted = convert_audio(batch_wave, sr, sample_rate, audio_channels)
    if input_path is not None and input_path == (ROOT_DIR / "prompt.wav").resolve():
        source["selected_by_default"] = True
    return converted, source


def find_max_duration(
    model: MelodyFlow,
    waveform: torch.Tensor,
    *,
    sr: int = 32000,
    max_token_length: int = 750,
) -> tuple[float, torch.Tensor]:
    min_seconds = 1.0
    max_seconds = waveform.shape[-1] / sr

    if max_seconds <= min_seconds:
        tokens = model.encode_audio(waveform.to(model.device))
        return max_seconds, tokens

    best_duration = min_seconds
    best_tokens: torch.Tensor | None = None
    while max_seconds - min_seconds > 0.1:
        mid_seconds = (min_seconds + max_seconds) / 2.0
        samples = max(1, int(mid_seconds * sr))
        test_waveform = waveform[..., :samples]
        try:
            tokens = model.encode_audio(test_waveform.to(model.device))
            token_length = int(tokens.shape[-1])
            if token_length <= max_token_length:
                best_duration = mid_seconds
                best_tokens = tokens
                min_seconds = mid_seconds
            else:
                max_seconds = mid_seconds
        except Exception:
            max_seconds = mid_seconds

    if best_tokens is None:
        fallback_samples = max(1, int(min_seconds * sr))
        best_tokens = model.encode_audio(waveform[..., :fallback_samples].to(model.device))
        best_duration = min_seconds

    if int(best_tokens.shape[-1]) > max_token_length:
        raise RuntimeError(
            f"Prompt token length {int(best_tokens.shape[-1])} exceeds max_token_length={max_token_length}"
        )
    return best_duration, best_tokens


def resolve_edit_params(
    args: argparse.Namespace, variation_cfg: dict[str, Any]
) -> tuple[int, float, bool, int, int, float]:
    if args.steps is not None:
        steps = int(args.steps)
    else:
        steps = 64 if args.solver.lower() == "midpoint" else int(variation_cfg.get("steps", 25))

    if args.target_flowstep is not None:
        flowstep = float(args.target_flowstep)
    else:
        flowstep = float(variation_cfg.get("default_flowstep", 0.12))

    regularize = False if args.no_regularize else args.solver.lower() != "midpoint"
    regularize_iters = int(args.regularize_iters) if args.regularize_iters is not None else (2 if regularize else 0)
    keep_last_k_iters = (
        int(args.keep_last_k_iters) if args.keep_last_k_iters is not None else (1 if regularize else 0)
    )
    lambda_kl = float(args.lambda_kl) if args.lambda_kl is not None else (0.2 if regularize else 0.0)
    return steps, flowstep, regularize, regularize_iters, keep_last_k_iters, lambda_kl


def build_schedule(
    *,
    source_flowstep: float,
    target_flowstep: float,
    steps: int,
    sway_coefficient: float,
    device: torch.device,
) -> torch.Tensor:
    if target_flowstep > source_flowstep:
        schedule = torch.arange(0, 1 + 1e-5, 1 / steps, device=device)
    else:
        schedule = torch.arange(1, 0 - 1e-5, -1 / steps, device=device)
    schedule = schedule + sway_coefficient * (
        torch.cos(math.pi * 0.5 * schedule) - 1 + schedule
    )
    if target_flowstep > source_flowstep:
        schedule = schedule * (target_flowstep - source_flowstep) + source_flowstep
    else:
        schedule = schedule * (source_flowstep - target_flowstep) + target_flowstep
    return schedule


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)

    run_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    prompt_text, variation_cfg = resolve_prompt_text(args)
    steps, flowstep, regularize, regularize_iters, keep_last_k_iters, lambda_kl = resolve_edit_params(
        args, variation_cfg
    )

    device = select_device(args.device)
    print(f"[info] loading model={args.model} device={device}")
    model = MelodyFlow.get_pretrained(args.model, device=device)
    lm = model.lm

    input_audio, input_source = build_input_audio(args, model.sample_rate, model.audio_channels)
    if args.disable_auto_trim:
        prompt_tokens = model.encode_audio(input_audio.to(model.device))
        duration_seconds = input_audio.shape[-1] / float(model.sample_rate)
        auto_trim = {
            "enabled": False,
            "selected_duration_seconds": float(duration_seconds),
            "max_token_length": int(args.max_token_length),
            "prompt_token_length": int(prompt_tokens.shape[-1]),
        }
    else:
        duration_seconds, prompt_tokens = find_max_duration(
            model,
            input_audio,
            sr=model.sample_rate,
            max_token_length=int(args.max_token_length),
        )
        auto_trim = {
            "enabled": True,
            "selected_duration_seconds": float(duration_seconds),
            "max_token_length": int(args.max_token_length),
            "prompt_token_length": int(prompt_tokens.shape[-1]),
        }

    model.set_generation_params(
        solver=args.solver,
        steps=int(steps),
        duration=float(duration_seconds),
    )
    model.set_editing_params(
        solver=args.solver,
        steps=int(steps),
        target_flowstep=float(flowstep),
        regularize=regularize,
        regularize_iters=int(regularize_iters),
        keep_last_k_iters=int(keep_last_k_iters),
        lambda_kl=float(lambda_kl),
    )

    source_attributes, _ = model._prepare_tokens_and_attributes([args.src_prompt], None)
    edit_attributes, _ = model._prepare_tokens_and_attributes([prompt_text], None)

    inversion_params = model.editing_params.copy()
    print("[info] running inversion phase to capture intermediate tokens")
    t_inv_start = time.time()
    intermediate_tokens = model._generate_tokens(
        attributes=source_attributes,
        prompt_tokens=prompt_tokens,
        source_flowstep=1.0,
        progress=not args.no_progress,
        **inversion_params,
    )
    inversion_elapsed = time.time() - t_inv_start

    cfg_inputs = edit_attributes + ClassifierFreeGuidanceDropout(p=1.0)(edit_attributes)
    tokenized = lm.condition_provider.tokenize(cfg_inputs)
    cfg_conditions = lm.condition_provider(tokenized)
    cond_src_all, cond_mask_all = cfg_conditions["description"]

    tokenized_description = tokenized["description"]
    t5_input_ids = tokenized_description["input_ids"]
    t5_attention_mask = tokenized_description["attention_mask"]

    schedule = build_schedule(
        source_flowstep=float(flowstep),
        target_flowstep=1.0,
        steps=int(steps),
        sway_coefficient=float(args.sway_coefficient),
        device=intermediate_tokens.device,
    )

    if args.fixture_step_index < 0 or args.fixture_step_index >= (len(schedule) - 1):
        raise ValueError(
            f"fixture-step-index={args.fixture_step_index} must be in [0, {len(schedule) - 2}]"
        )

    step_index = int(args.fixture_step_index)
    current_t = float(schedule[step_index].item())
    next_t = float(schedule[step_index + 1].item())
    delta_t = next_t - current_t
    bsz = int(intermediate_tokens.shape[0])
    cfg_coef = float(lm.cfg_coef) if 1.0 > float(flowstep) else 0.0

    with torch.no_grad():
        z_cfg = intermediate_tokens.repeat(2, 1, 1)
        t_cfg = torch.tensor([current_t], device=intermediate_tokens.device).expand(bsz * 2, 1)
        cond_mask_log_cfg = torch.log(cond_mask_all.unsqueeze(1).unsqueeze(1))
        pred_velocity_cfg = lm.forward(z_cfg, t_cfg, cond_src_all, cond_mask_log_cfg)
        guided_velocity = (1 + cfg_coef) * pred_velocity_cfg[:bsz] - cfg_coef * pred_velocity_cfg[bsz : 2 * bsz]

        cond_src_cond = cond_src_all[:bsz]
        cond_mask_cond = cond_mask_all[:bsz]
        t_cond = torch.tensor([current_t], device=intermediate_tokens.device).expand(bsz, 1)
        cond_mask_log_cond = torch.log(cond_mask_cond.unsqueeze(1).unsqueeze(1))
        pred_velocity_cond = lm.forward(intermediate_tokens, t_cond, cond_src_cond, cond_mask_log_cond)

    desc_conditioner = lm.condition_provider.conditioners["description"]
    npz_path = run_dir / "fixture.npz"
    np.savez_compressed(
        npz_path,
        input_audio=to_numpy(input_audio),
        prompt_tokens=to_numpy(prompt_tokens),
        intermediate_tokens=to_numpy(intermediate_tokens),
        schedule=to_numpy(schedule),
        t5_input_ids=to_numpy(t5_input_ids),
        t5_attention_mask=to_numpy(t5_attention_mask),
        cond_src_all=to_numpy(cond_src_all),
        cond_mask_all=to_numpy(cond_mask_all),
        z_cfg=to_numpy(z_cfg),
        t_cfg=to_numpy(t_cfg),
        cond_mask_log_cfg=to_numpy(cond_mask_log_cfg),
        pred_velocity_cfg=to_numpy(pred_velocity_cfg),
        guided_velocity=to_numpy(guided_velocity),
        z_cond=to_numpy(intermediate_tokens),
        t_cond=to_numpy(t_cond),
        cond_src_cond=to_numpy(cond_src_cond),
        cond_mask_cond=to_numpy(cond_mask_cond),
        cond_mask_log_cond=to_numpy(cond_mask_log_cond),
        pred_velocity_cond=to_numpy(pred_velocity_cond),
        desc_output_proj_weight=to_numpy(desc_conditioner.output_proj.weight),
        desc_output_proj_bias=to_numpy(desc_conditioner.output_proj.bias),
    )

    stats = {
        "model": args.model,
        "device": device,
        "seed": int(args.seed),
        "variation": args.variation,
        "prompt": prompt_text,
        "src_prompt": args.src_prompt,
        "input_source": input_source,
        "sample_rate": int(model.sample_rate),
        "editing_params": {
            "solver": args.solver,
            "steps": int(steps),
            "target_flowstep": float(flowstep),
            "regularize": bool(regularize),
            "regularize_iters": int(regularize_iters),
            "keep_last_k_iters": int(keep_last_k_iters),
            "lambda_kl": float(lambda_kl),
        },
        "auto_trim": auto_trim,
        "inversion_elapsed_seconds": float(inversion_elapsed),
        "fixture_step": {
            "index": step_index,
            "current_t": current_t,
            "next_t": next_t,
            "delta_t": float(delta_t),
        },
        "cfg_coef": cfg_coef,
        "t5_name": getattr(desc_conditioner, "name", "t5-base"),
        "stats": {
            "input_audio": tensor_stats(input_audio),
            "prompt_tokens": tensor_stats(prompt_tokens),
            "intermediate_tokens": tensor_stats(intermediate_tokens),
            "cond_src_all": tensor_stats(cond_src_all),
            "pred_velocity_cfg": tensor_stats(pred_velocity_cfg),
            "guided_velocity": tensor_stats(guided_velocity),
            "pred_velocity_cond": tensor_stats(pred_velocity_cond),
        },
        "artifacts": {
            "fixture_npz": str(npz_path.resolve()),
        },
    }
    with (run_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {npz_path}")
    print(f"[ok] wrote {run_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

