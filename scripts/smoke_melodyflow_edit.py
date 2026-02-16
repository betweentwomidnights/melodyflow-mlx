#!/usr/bin/env python3
"""Smoke test for MelodyFlow edit path from the local copied baseline."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))

from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models import MelodyFlow  # noqa: E402
from variations import VARIATIONS  # noqa: E402

DEFAULT_VARIATION = "cinematic_epic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal MelodyFlow edit call to validate local model wiring."
    )
    parser.add_argument("--model", default="facebook/melodyflow-t24-30secs")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--variation",
        default=DEFAULT_VARIATION,
        help=f"Variation key from melodyflow/variations.py (default: {DEFAULT_VARIATION}).",
    )
    parser.add_argument(
        "--list-variations",
        action="store_true",
        help="List available variation keys and exit.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Optional explicit prompt override. If omitted, uses variation prompt.",
    )
    parser.add_argument(
        "--src-prompt",
        default="",
        help="Source conditioning prompt (defaults to empty string, matching localhost backend).",
    )
    parser.add_argument("--input", default=None, help="Optional input WAV path.")
    parser.add_argument("--input-seconds", type=float, default=4.0)
    parser.add_argument("--input-freq-hz", type=float, default=220.0)
    parser.add_argument("--input-amplitude", type=float, default=0.08)
    parser.add_argument("--solver", default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--steps", type=int, default=None, help="Override step count.")
    parser.add_argument(
        "--target-flowstep",
        type=float,
        default=None,
        help="Override target flowstep. Defaults to variation default_flowstep.",
    )
    parser.add_argument(
        "--regularize-iters",
        type=int,
        default=None,
        help="Override regularization iterations. Defaults to localhost behavior.",
    )
    parser.add_argument(
        "--keep-last-k-iters",
        type=int,
        default=None,
        help="Override moving-average iter count. Defaults to localhost behavior.",
    )
    parser.add_argument(
        "--lambda-kl",
        type=float,
        default=None,
        help="Override KL weight. Defaults to localhost behavior.",
    )
    parser.add_argument("--no-regularize", action="store_true")
    parser.add_argument(
        "--max-token-length",
        type=int,
        default=750,
        help="Token-length ceiling for auto-duration trim (matches localhost default).",
    )
    parser.add_argument(
        "--disable-auto-trim",
        action="store_true",
        help="Disable localhost-style prompt duration trimming.",
    )
    parser.add_argument(
        "--allow-non-finite",
        action="store_true",
        help="Do not fail if edited tokens/audio contain NaN or Inf values.",
    )
    parser.add_argument(
        "--clamp-output",
        action="store_true",
        help="Clamp output waveform to [-1, 1] before saving (disabled by default for localhost parity).",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--out", default="runs/melodyflow_edit_eartest")
    return parser.parse_args()


def select_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def tensor_stats(t: torch.Tensor) -> dict[str, Any]:
    x = t.detach().cpu().float()
    rms = torch.sqrt(torch.mean(torch.square(x))).item()
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "rms": float(rms),
        "peak_abs": float(x.abs().max().item()),
    }


def resolve_prompt_text(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    if args.variation not in VARIATIONS:
        raise ValueError(
            f"Unknown variation '{args.variation}'. "
            "Use --list-variations to inspect valid keys."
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
        raise ValueError(f"Expected waveform with [C, T], got {list(waveform.shape)}")

    batch_wave = waveform.unsqueeze(0)
    converted = convert_audio(batch_wave, sr, sample_rate, audio_channels)
    if input_path is not None:
        source = {"kind": "wav", "path": str(input_path)}
        if input_path == (ROOT_DIR / "prompt.wav").resolve():
            source["selected_by_default"] = True
    return converted, source


def find_max_duration(
    model: MelodyFlow,
    waveform: torch.Tensor,
    *,
    sr: int = 32000,
    max_token_length: int = 750,
) -> tuple[float, torch.Tensor]:
    """Binary search for max prompt duration under token-length ceiling."""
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
        fallback_waveform = waveform[..., :fallback_samples]
        best_tokens = model.encode_audio(fallback_waveform.to(model.device))
        best_duration = min_seconds

    if int(best_tokens.shape[-1]) > max_token_length:
        raise RuntimeError(
            f"Prompt token length {int(best_tokens.shape[-1])} exceeds max_token_length={max_token_length} "
            "after auto trim."
        )

    return best_duration, best_tokens


def resolve_edit_params(
    args: argparse.Namespace,
    variation_cfg: dict[str, Any],
) -> tuple[int, float, bool, int, int, float]:
    if args.steps is not None:
        steps = int(args.steps)
    else:
        if args.solver.lower() == "midpoint":
            steps = 64
        else:
            steps = int(variation_cfg.get("steps", 25))

    if args.target_flowstep is not None:
        flowstep = float(args.target_flowstep)
    else:
        flowstep = float(variation_cfg.get("default_flowstep", 0.12))

    if args.no_regularize:
        regularize = False
    else:
        regularize = args.solver.lower() != "midpoint"

    if args.regularize_iters is not None:
        regularize_iters = int(args.regularize_iters)
    else:
        regularize_iters = 2 if regularize else 0

    if args.keep_last_k_iters is not None:
        keep_last_k_iters = int(args.keep_last_k_iters)
    else:
        keep_last_k_iters = 1 if regularize else 0

    if args.lambda_kl is not None:
        lambda_kl = float(args.lambda_kl)
    else:
        lambda_kl = 0.2 if regularize else 0.0

    return steps, flowstep, regularize, regularize_iters, keep_last_k_iters, lambda_kl


def main() -> int:
    args = parse_args()
    if args.list_variations:
        for key in sorted(VARIATIONS.keys()):
            print(key)
        return 0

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

    src_descriptions = [args.src_prompt]
    print("[info] running edit path")
    t0 = time.time()
    edited_audio, edited_tokens = model.edit(
        prompt_tokens=prompt_tokens,
        descriptions=[prompt_text],
        src_descriptions=src_descriptions,
        progress=not args.no_progress,
        return_tokens=True,
    )
    elapsed = time.time() - t0

    if not args.allow_non_finite:
        if not torch.isfinite(edited_tokens).all():
            raise RuntimeError(
                "Edited tokens contain non-finite values. "
                "Try increasing --steps and/or keeping regularization enabled."
            )
        if not torch.isfinite(edited_audio).all():
            raise RuntimeError(
                "Edited audio contains non-finite values. "
                "Try increasing --steps and/or keeping regularization enabled."
            )

    input_save = input_audio[0].detach().cpu()
    output_raw = edited_audio[0].detach().cpu()
    output_save = output_raw.clamp(-1.0, 1.0) if args.clamp_output else output_raw
    clipped_ratio = float((output_raw.abs() > 1.0).float().mean().item())
    torchaudio.save(str(run_dir / "input.wav"), input_save, sample_rate=model.sample_rate)
    torchaudio.save(str(run_dir / "edited.wav"), output_save, sample_rate=model.sample_rate)

    payload = {
        "model": args.model,
        "device": device,
        "seed": int(args.seed),
        "elapsed_seconds": float(elapsed),
        "sample_rate": int(model.sample_rate),
        "audio_channels": int(model.audio_channels),
        "variation": args.variation,
        "prompt": prompt_text,
        "prompt_override": args.prompt,
        "src_prompt": args.src_prompt,
        "auto_trim": auto_trim,
        "editing_params": {
            "solver": args.solver,
            "steps": int(steps),
            "target_flowstep": float(flowstep),
            "regularize": bool(regularize),
            "regularize_iters": int(regularize_iters),
            "keep_last_k_iters": int(keep_last_k_iters),
            "lambda_kl": float(lambda_kl),
        },
        "input_source": input_source,
        "input_audio": tensor_stats(input_audio),
        "prompt_tokens": tensor_stats(prompt_tokens),
        "edited_tokens": tensor_stats(edited_tokens),
        "edited_audio": tensor_stats(edited_audio),
        "edited_audio_saved": tensor_stats(output_save.unsqueeze(0)),
        "clipping": {
            "output_clamped_before_save": bool(args.clamp_output),
            "raw_peak_abs": float(output_raw.abs().max().item()),
            "saved_peak_abs": float(output_save.abs().max().item()),
            "clipped_sample_ratio": clipped_ratio,
        },
        "artifacts": {
            "input_wav": str((run_dir / "input.wav").resolve()),
            "edited_wav": str((run_dir / "edited.wav").resolve()),
        },
    }

    stats_path = run_dir / "stats.json"
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    print(f"[ok] wrote {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
