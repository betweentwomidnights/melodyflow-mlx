#!/usr/bin/env python3
"""Run full MelodyFlow edit loop with torch forward vs MLX forward parity."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import numpy as np
import torch
import torchaudio
from omegaconf import OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models import MelodyFlow  # noqa: E402
from audiocraft.modules.conditioners import ClassifierFreeGuidanceDropout  # noqa: E402
from audiocraft.utils.renoise import noise_regularization  # noqa: E402
from audiocraft.utils.utils import vae_sample  # noqa: E402
from smoke_mlx_flow_step_from_fixture import build_mlx_flow_from_state  # noqa: E402
from melodyflow_mlx_codec import build_mlx_melodyflow_codec  # noqa: E402
from variations import VARIATIONS  # noqa: E402

DEFAULT_VARIATION = "cinematic_epic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run full MelodyFlow edit schedule twice (torch forward vs MLX forward) "
            "and compare final token/audio parity."
        )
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
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--allow-non-finite", action="store_true")
    parser.add_argument("--clamp-output", action="store_true")
    parser.add_argument("--mlx-dtype", default="float32", choices=["float16", "bfloat16", "float32"])
    parser.add_argument(
        "--mlx-impl",
        default="patched",
        choices=["patched", "native"],
        help="MLX integration path. 'patched' is parity-first and recommended; 'native' is experimental.",
    )
    parser.add_argument(
        "--mlx-codec",
        default="torch",
        choices=["native", "torch"],
        help="Codec path for MLX run. 'torch' is stable; 'native' is experimental and can be sensitive.",
    )
    parser.add_argument(
        "--mlx-native-prompt-mode",
        default="mean",
        choices=["stochastic", "mean"],
        help=(
            "Prompt handling for --mlx-codec native: 'stochastic' passes [B,256,T] mean/scale tokens, "
            "'mean' uses deterministic mean-only latent [B,128,T] for stability."
        ),
    )
    parser.add_argument(
        "--mlx-only",
        action="store_true",
        help="Run only the MLX path (skip baseline torch run and parity).",
    )
    parser.add_argument("--out", default="runs/mlx_edit_loop_vs_torch")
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
    rms = torch.sqrt(torch.mean(torch.square(x))).item()
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "rms": float(rms),
        "peak_abs": float(x.abs().max().item()),
    }


def compare_arrays(ref: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    return {
        "shape_ref": list(ref.shape),
        "shape_test": list(test.shape),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(math.sqrt(np.mean(diff**2))),
        "max_abs_diff": float(np.max(np.abs(diff))),
    }


def resolve_prompt_text(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    if args.variation not in VARIATIONS:
        raise ValueError(f"Unknown variation '{args.variation}'.")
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
    waveform: torch.Tensor,
    *,
    encode_audio_fn: Callable[[torch.Tensor], torch.Tensor],
    sr: int = 32000,
    max_token_length: int = 750,
) -> tuple[float, torch.Tensor]:
    min_seconds = 1.0
    max_seconds = waveform.shape[-1] / sr

    if max_seconds <= min_seconds:
        tokens = encode_audio_fn(waveform)
        return max_seconds, tokens

    best_duration = min_seconds
    best_tokens: torch.Tensor | None = None
    while max_seconds - min_seconds > 0.1:
        mid_seconds = (min_seconds + max_seconds) / 2.0
        samples = max(1, int(mid_seconds * sr))
        test_waveform = waveform[..., :samples]
        try:
            tokens = encode_audio_fn(test_waveform)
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
        best_tokens = encode_audio_fn(waveform[..., :fallback_samples])
        best_duration = min_seconds

    if int(best_tokens.shape[-1]) > max_token_length:
        raise RuntimeError(
            f"Prompt token length {int(best_tokens.shape[-1])} exceeds max_token_length={max_token_length}"
        )
    return best_duration, best_tokens


def encode_audio_with_torch_codec(model: MelodyFlow, waveform: torch.Tensor) -> torch.Tensor:
    return model.encode_audio(waveform.to(model.device))


def encode_audio_with_mlx_codec(
    *,
    mlx_codec: Any,
    waveform: torch.Tensor,
    mlx_dtype: Any,
    out_device: torch.device,
) -> torch.Tensor:
    wave_np = waveform.detach().cpu().float().numpy()
    wave_mx = mx.array(wave_np).astype(mlx_dtype)
    codes, _ = mlx_codec.encode(wave_mx)
    mx.eval(codes)
    latent = np.asarray(mx.squeeze(codes, axis=1), dtype=np.float32)
    return torch.from_numpy(latent).to(device=out_device)


def generate_audio_with_mlx_codec(
    *,
    model: MelodyFlow,
    mlx_codec: Any,
    gen_tokens: torch.Tensor,
    mlx_dtype: Any,
) -> torch.Tensor:
    assert gen_tokens.dim() == 3
    with torch.no_grad():
        if model.lm.latent_mean.shape[1] != gen_tokens.shape[1]:
            mean, scale = gen_tokens.chunk(2, dim=1)
            latent = vae_sample(mean, scale)
        else:
            latent = gen_tokens * (model.lm.latent_std + 1e-5) + model.lm.latent_mean
    latent_np = latent.detach().cpu().float().numpy()
    latent_mx = mx.array(latent_np).astype(mlx_dtype)
    audio_mx = mlx_codec.decode(latent_mx, None)
    mx.eval(audio_mx)
    audio_np = np.asarray(audio_mx, dtype=np.float32)
    # Keep decoded audio on CPU to avoid unnecessary MPS allocations at the end of runs.
    return torch.from_numpy(audio_np)


def prompt_tokens_to_mean_latent(
    *,
    prompt_tokens: torch.Tensor,
    lm: torch.nn.Module,
) -> torch.Tensor:
    # For [B, 256, T] prompt tokens (mean/scale), use deterministic mean-only latent
    # and normalize exactly like FlowModel.generate expects for [B, 128, T] prompts.
    if prompt_tokens.dim() != 3:
        raise ValueError(f"Expected prompt tokens [B, C, T], got shape={tuple(prompt_tokens.shape)}")
    if int(prompt_tokens.shape[1]) == int(lm.latent_mean.shape[1]):
        return prompt_tokens
    mean, _ = prompt_tokens.chunk(2, dim=1)
    return (mean - lm.latent_mean) / (lm.latent_std + 1e-5)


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


def _torch_rms(x: torch.Tensor) -> float:
    xf = x.detach().float()
    return float(torch.sqrt(torch.mean(torch.square(xf))).item())


def _mx_scalar(x: mx.array) -> float:
    return float(np.asarray(x).item())


def _mx_rms(x: mx.array) -> float:
    return _mx_scalar(mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)))))


def _mx_peak_abs(x: mx.array) -> float:
    return _mx_scalar(mx.max(mx.abs(x.astype(mx.float32))))


def _mx_repeat_batch(x: mx.array, repeats: int) -> mx.array:
    if repeats == 1:
        return x
    reps = [1] * x.ndim
    reps[0] = repeats
    return mx.tile(x, reps)


def _build_schedule_numpy(
    *,
    source_flowstep: float,
    target_flowstep: float,
    steps: int,
    sway_coefficient: float,
) -> np.ndarray:
    if target_flowstep > source_flowstep:
        schedule = np.arange(0.0, 1.0 + 1e-5, 1.0 / steps, dtype=np.float32)
    else:
        schedule = np.arange(1.0, 0.0 - 1e-5, -1.0 / steps, dtype=np.float32)
    schedule = schedule + sway_coefficient * (np.cos(np.pi * 0.5 * schedule) - 1.0 + schedule)
    if target_flowstep > source_flowstep:
        schedule = schedule * (target_flowstep - source_flowstep) + source_flowstep
    else:
        schedule = schedule * (source_flowstep - target_flowstep) + target_flowstep
    return schedule.astype(np.float32, copy=False)


@dataclass
class ForwardTelemetry:
    base_batch: int
    cfg_coef: float
    phase: str = "unknown"
    call_count: int = 0
    forward_elapsed_seconds: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        condition_src: torch.Tensor,
        out: torch.Tensor,
        elapsed_seconds: float,
    ) -> None:
        self.call_count += 1
        self.forward_elapsed_seconds += float(elapsed_seconds)
        batch = int(z.shape[0])
        base = int(self.base_batch)
        call: dict[str, Any] = {
            "index": self.call_count,
            "phase": self.phase,
            "t": float(t[0, 0].detach().cpu().item()),
            "batch": batch,
            "elapsed_seconds": float(elapsed_seconds),
            "out_rms": _torch_rms(out),
            "out_peak_abs": float(out.detach().abs().max().cpu().item()),
            "guided_velocity_rms": None,
            "guided_velocity_peak_abs": None,
            "regularizing_velocity_rms": None,
        }

        guided: torch.Tensor | None = None
        regularizing: torch.Tensor | None = None
        if self.phase == "inversion":
            guided = out[:base]
            if batch >= 2 * base:
                regularizing = out[base : 2 * base]
        else:
            if batch == 2 * base:
                guided = (1.0 + self.cfg_coef) * out[:base] - self.cfg_coef * out[base : 2 * base]
            elif batch == 4 * base:
                guided = (1.0 + self.cfg_coef) * out[:base] - self.cfg_coef * out[2 * base : 3 * base]
                regularizing = (1.0 + self.cfg_coef) * out[base : 2 * base] - self.cfg_coef * out[3 * base : 4 * base]
            else:
                guided = out[:base]

            if batch >= 2 * base:
                cond_diff = torch.mean(
                    torch.abs(condition_src[:base].detach().float() - condition_src[base : 2 * base].detach().float())
                )
                call["conditioning_half_diff_mae"] = float(cond_diff.cpu().item())

        if guided is not None:
            call["guided_velocity_rms"] = _torch_rms(guided)
            call["guided_velocity_peak_abs"] = float(guided.detach().abs().max().cpu().item())
        if regularizing is not None:
            call["regularizing_velocity_rms"] = _torch_rms(regularizing)

        self.calls.append(call)

    def record_mx(
        self,
        *,
        t_value: float,
        batch: int,
        elapsed_seconds: float,
        out: mx.array,
        guided: mx.array | None = None,
        regularizing: mx.array | None = None,
        conditioning_half_diff_mae: float | None = None,
    ) -> None:
        self.call_count += 1
        self.forward_elapsed_seconds += float(elapsed_seconds)
        call: dict[str, Any] = {
            "index": self.call_count,
            "phase": self.phase,
            "t": float(t_value),
            "batch": int(batch),
            "elapsed_seconds": float(elapsed_seconds),
            "out_rms": _mx_rms(out),
            "out_peak_abs": _mx_peak_abs(out),
            "guided_velocity_rms": _mx_rms(guided) if guided is not None else None,
            "guided_velocity_peak_abs": _mx_peak_abs(guided) if guided is not None else None,
            "regularizing_velocity_rms": _mx_rms(regularizing) if regularizing is not None else None,
        }
        if conditioning_half_diff_mae is not None:
            call["conditioning_half_diff_mae"] = float(conditioning_half_diff_mae)
        self.calls.append(call)

    def summary(self) -> dict[str, Any]:
        def _num_stats(values: list[float]) -> dict[str, float] | None:
            if not values:
                return None
            arr = np.array(values, dtype=np.float64)
            return {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }

        phase_counts: dict[str, int] = {}
        for call in self.calls:
            phase = str(call["phase"])
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
        guided_vals = [float(x["guided_velocity_rms"]) for x in self.calls if x["guided_velocity_rms"] is not None]
        reg_vals = [float(x["regularizing_velocity_rms"]) for x in self.calls if x["regularizing_velocity_rms"] is not None]
        return {
            "base_batch": int(self.base_batch),
            "cfg_coef": float(self.cfg_coef),
            "call_count": int(self.call_count),
            "phase_counts": phase_counts,
            "forward_elapsed_seconds": float(self.forward_elapsed_seconds),
            "guided_velocity_rms": _num_stats(guided_vals),
            "regularizing_velocity_rms": _num_stats(reg_vals),
            "calls": self.calls,
        }


@contextmanager
def patch_forward(
    lm: torch.nn.Module,
    *,
    backend: str,
    telemetry: ForwardTelemetry,
    mlx_model: Any | None = None,
):
    original_forward = lm.forward

    if backend not in {"torch", "mlx"}:
        raise ValueError(f"Unsupported backend: {backend}")

    def _forward_proxy(
        z: torch.Tensor,
        t: torch.Tensor,
        condition_src: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> torch.Tensor:
        start = time.perf_counter()
        if backend == "torch":
            out = original_forward(z, t, condition_src, condition_mask)
        else:
            if mlx_model is None:
                raise RuntimeError("mlx_model is required for backend='mlx'")
            out_mx = mlx_model.forward(
                mx.array(z.detach().float().cpu().numpy()),
                mx.array(t.detach().float().cpu().numpy()),
                mx.array(condition_src.detach().float().cpu().numpy()),
                mx.array(condition_mask.detach().float().cpu().numpy()),
            )
            mx.eval(out_mx)
            out_np = np.asarray(out_mx, dtype=np.float32)
            out = torch.from_numpy(out_np).to(device=z.device, dtype=z.dtype)
        elapsed = time.perf_counter() - start
        telemetry.record(z, t, condition_src, out, elapsed)
        return out

    lm.forward = _forward_proxy
    try:
        yield
    finally:
        lm.forward = original_forward


def run_edit_loop(
    model: MelodyFlow,
    *,
    prompt_tokens: torch.Tensor,
    source_attributes: list[Any],
    edit_attributes: list[Any],
    backend: str,
    progress: bool,
    mlx_model: Any | None = None,
    decode_audio_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    lm = model.lm
    telemetry = ForwardTelemetry(base_batch=int(prompt_tokens.shape[0]), cfg_coef=float(lm.cfg_coef))

    inversion_params = model.editing_params.copy()
    with patch_forward(lm, backend=backend, telemetry=telemetry, mlx_model=mlx_model):
        telemetry.phase = "inversion"
        t_inv = time.perf_counter()
        intermediate_tokens = model._generate_tokens(
            attributes=source_attributes,
            prompt_tokens=prompt_tokens,
            source_flowstep=1.0,
            progress=progress,
            **inversion_params,
        )
        inversion_elapsed = time.perf_counter() - t_inv

        if intermediate_tokens.shape[0] < len(edit_attributes):
            intermediate_tokens = intermediate_tokens.repeat(len(edit_attributes) // intermediate_tokens.shape[0], 1, 1)

        forward_params = inversion_params.copy()
        forward_params.pop("regularize")
        source_flowstep = forward_params.pop("target_flowstep")

        telemetry.phase = "forward"
        t_fwd = time.perf_counter()
        final_tokens = model._generate_tokens(
            attributes=edit_attributes,
            prompt_tokens=intermediate_tokens,
            source_flowstep=source_flowstep,
            target_flowstep=1.0,
            progress=progress,
            **forward_params,
        )
        forward_elapsed = time.perf_counter() - t_fwd

    t_dec = time.perf_counter()
    if decode_audio_fn is None:
        final_audio = model.generate_audio(final_tokens)
    else:
        final_audio = decode_audio_fn(final_tokens)
    decode_elapsed = time.perf_counter() - t_dec

    return {
        "intermediate_tokens": intermediate_tokens,
        "final_tokens": final_tokens,
        "final_audio": final_audio,
        "timing": {
            "inversion_elapsed_seconds": float(inversion_elapsed),
            "forward_elapsed_seconds": float(forward_elapsed),
            "decode_elapsed_seconds": float(decode_elapsed),
            "total_elapsed_seconds": float(inversion_elapsed + forward_elapsed + decode_elapsed),
            "forward_calls_elapsed_seconds": float(telemetry.forward_elapsed_seconds),
        },
        "trajectory": telemetry.summary(),
    }


def run_generate_mlx_native(
    lm: torch.nn.Module,
    *,
    mlx_model: Any,
    attributes: list[Any],
    prompt_tokens: torch.Tensor | None,
    solver: str,
    steps: int,
    max_gen_len: int,
    source_flowstep: float,
    target_flowstep: float,
    regularize: bool,
    regularize_iters: int,
    keep_last_k_iters: int,
    lambda_kl: float,
    telemetry: ForwardTelemetry,
    progress: bool,
    sway_coefficient: float = -0.8,
) -> torch.Tensor:
    assert solver in {"euler", "midpoint"}, "Supported ODE solvers are either euler or midpoint!"
    assert not (regularize and solver == "midpoint"), "Latent regularization is only supported with euler solver!"
    assert keep_last_k_iters <= regularize_iters
    lm_device = next(iter(lm.parameters())).device

    if prompt_tokens is not None and lm.latent_mean.shape[1] != prompt_tokens.shape[1]:
        mean, scale = prompt_tokens.chunk(2, dim=1)
        sampled = vae_sample(mean, scale)
        prompt_tokens = (sampled - lm.latent_mean) / (lm.latent_std + 1e-5)
    prompt_tokens_torch = prompt_tokens.detach().to(lm_device) if prompt_tokens is not None else None

    if attributes:
        null_conditions = ClassifierFreeGuidanceDropout(p=1.0)(attributes)
        tokenized = lm.condition_provider.tokenize(attributes + null_conditions)
        cfg_conditions = lm.condition_provider(tokenized)
    else:
        raise RuntimeError("Expected non-empty attributes for edit loop.")

    if "description" not in cfg_conditions:
        raise RuntimeError("Missing 'description' conditioning in condition provider output.")
    cond_src_t, cond_mask_t = cfg_conditions["description"]

    if prompt_tokens is None:
        gen_sequence_t = torch.randn(1, lm.latent_dim, max_gen_len, device=lm_device)
    else:
        gen_sequence_t = prompt_tokens

    bsz = int(gen_sequence_t.shape[0])
    mx_dtype = mlx_model.in_proj_w.dtype

    gen_sequence = mx.array(gen_sequence_t.detach().float().cpu().numpy()).astype(mx_dtype)
    prompt_mx = None
    if prompt_tokens is not None:
        prompt_mx = mx.array(prompt_tokens.detach().float().cpu().numpy()).astype(mx_dtype)

    cond_src_all = mx.array(cond_src_t.detach().float().cpu().numpy()).astype(mx_dtype)
    cond_mask_log_all = mx.array(
        torch.log(cond_mask_t.unsqueeze(1).unsqueeze(1)).detach().float().cpu().numpy()
    ).astype(mx_dtype)
    cond_src_cond = cond_src_all[:bsz]
    cond_mask_log_cond = cond_mask_log_all[:bsz]

    if solver == "midpoint":
        assert steps % 2 == 0, "Midpoint solver can only run with even number of steps"
        next_sequence: mx.array | None = None

    if not regularize:
        regularize_iters = 1
        keep_last_k_iters = 0
    else:
        avg_regularized_velocity = mx.zeros_like(gen_sequence)

    regularization_iters_threshold = regularize_iters - keep_last_k_iters
    cfg_coef = 0.0 if target_flowstep < source_flowstep else float(lm.cfg_coef)
    schedule = _build_schedule_numpy(
        source_flowstep=float(source_flowstep),
        target_flowstep=float(target_flowstep),
        steps=int(steps),
        sway_coefficient=float(sway_coefficient),
    )

    regularize_weight_denominator = float(
        keep_last_k_iters * regularization_iters_threshold + sum(range(keep_last_k_iters))
    )
    total_callback_steps = int(steps * regularize_iters)

    for idx, current_flowstep in enumerate(schedule[:-1]):
        delta_t = float(schedule[idx + 1] - current_flowstep)
        input_sequence = gen_sequence
        if solver == "midpoint" and idx % 2 == 1:
            assert next_sequence is not None
            input_sequence = next_sequence

        for jdx in range(regularize_iters):
            should_compute_kl = jdx >= regularization_iters_threshold
            if should_compute_kl:
                if prompt_mx is None:
                    raise RuntimeError("Regularization path requires prompt tokens.")
                if prompt_tokens_torch is None:
                    raise RuntimeError("Missing torch prompt tokens for regularization.")
                torch_shape = tuple(int(d) for d in input_sequence.shape)
                regularizing_sequence_torch = (
                    (1.0 - float(schedule[idx + 1]))
                    * torch.randn(torch_shape, device=lm_device, dtype=prompt_tokens_torch.dtype)
                    + float(schedule[idx + 1]) * prompt_tokens_torch
                    + 1e-5 * torch.randn(torch_shape, device=lm_device, dtype=prompt_tokens_torch.dtype)
                )
                regularizing_sequence = mx.array(
                    regularizing_sequence_torch.detach().float().cpu().numpy()
                ).astype(mx_dtype)
                input_sequence = mx.concatenate([input_sequence, regularizing_sequence], axis=0)

            effective_t = float(schedule[idx + 1] if regularize else current_flowstep)
            regularizing_velocity: mx.array | None = None
            conditioning_half_diff_mae: float | None = None

            if cfg_coef == 0.0:
                rep = 1 + int(should_compute_kl)
                cond_src = _mx_repeat_batch(cond_src_cond, rep)
                cond_mask_log = _mx_repeat_batch(cond_mask_log_cond, rep)
                t_batch = mx.full((bsz * rep, 1), effective_t, dtype=mx_dtype)
                t_start = time.perf_counter()
                predicted_velocity = mlx_model.forward(
                    input_sequence,
                    t_batch,
                    cond_src,
                    cond_mask_log,
                )
                mx.eval(predicted_velocity)
                forward_elapsed = time.perf_counter() - t_start
                velocity = predicted_velocity[:bsz]
                if should_compute_kl:
                    regularizing_velocity = predicted_velocity[bsz:]
            else:
                rep = 1 + int(should_compute_kl)
                input_repeated = _mx_repeat_batch(input_sequence, 2)
                cond_src = mx.repeat(cond_src_all, rep, axis=0)
                cond_mask_log = mx.repeat(cond_mask_log_all, rep, axis=0)
                t_batch = mx.full((bsz * 2 * rep, 1), effective_t, dtype=mx_dtype)
                t_start = time.perf_counter()
                predicted_velocity = mlx_model.forward(
                    input_repeated,
                    t_batch,
                    cond_src,
                    cond_mask_log,
                )
                mx.eval(predicted_velocity)
                forward_elapsed = time.perf_counter() - t_start
                if should_compute_kl:
                    velocity = (1.0 + cfg_coef) * predicted_velocity[:bsz] - cfg_coef * predicted_velocity[2 * bsz : 3 * bsz]
                    regularizing_velocity = (
                        (1.0 + cfg_coef) * predicted_velocity[bsz : 2 * bsz]
                        - cfg_coef * predicted_velocity[3 * bsz : 4 * bsz]
                    )
                else:
                    velocity = (1.0 + cfg_coef) * predicted_velocity[:bsz] - cfg_coef * predicted_velocity[bsz : 2 * bsz]
                if int(predicted_velocity.shape[0]) >= 2 * bsz:
                    conditioning_half_diff_mae = _mx_scalar(
                        mx.mean(mx.abs(cond_src[:bsz].astype(mx.float32) - cond_src[bsz : 2 * bsz].astype(mx.float32)))
                    )

            telemetry.record_mx(
                t_value=effective_t,
                batch=int(predicted_velocity.shape[0]),
                elapsed_seconds=forward_elapsed,
                out=predicted_velocity,
                guided=velocity,
                regularizing=regularizing_velocity,
                conditioning_half_diff_mae=conditioning_half_diff_mae,
            )

            if should_compute_kl:
                if regularizing_velocity is None:
                    raise RuntimeError("Expected regularizing velocity when should_compute_kl is true.")
                velocity_cpu = torch.from_numpy(np.asarray(velocity, dtype=np.float32))
                regularizing_cpu = torch.from_numpy(np.asarray(regularizing_velocity, dtype=np.float32))
                regularized_velocity_t = noise_regularization(
                    velocity_cpu,
                    regularizing_cpu,
                    lambda_kl=float(lambda_kl),
                    lambda_ac=0.0,
                    num_reg_steps=4,
                    num_ac_rolls=5,
                )
                regularized_velocity = mx.array(regularized_velocity_t.detach().float().cpu().numpy()).astype(mx_dtype)
                if regularize_weight_denominator > 0:
                    avg_regularized_velocity = avg_regularized_velocity + (
                        regularized_velocity * (float(jdx) / regularize_weight_denominator)
                    )
                input_sequence = gen_sequence + regularized_velocity * delta_t
            else:
                input_sequence = gen_sequence + velocity * delta_t

            if progress:
                elapsed = 1 + idx * regularize_iters + jdx
                print(f"{elapsed: 6d} / {total_callback_steps: 6d}", end="\r")

        if regularize:
            velocity = avg_regularized_velocity
            avg_regularized_velocity = mx.zeros_like(gen_sequence)

        if solver == "midpoint":
            if idx % 2 == 0:
                next_sequence = gen_sequence + velocity * delta_t
            else:
                gen_sequence = gen_sequence + velocity * float(schedule[idx + 1] - schedule[idx - 1])
        else:
            gen_sequence = gen_sequence + velocity * delta_t

    if progress:
        print()

    out_np = np.asarray(gen_sequence, dtype=np.float32)
    return torch.from_numpy(out_np).to(device=lm_device)


def run_edit_loop_native(
    model: MelodyFlow,
    *,
    prompt_tokens: torch.Tensor,
    source_attributes: list[Any],
    edit_attributes: list[Any],
    progress: bool,
    mlx_model: Any,
    decode_audio_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, Any]:
    lm = model.lm
    telemetry = ForwardTelemetry(base_batch=int(prompt_tokens.shape[0]), cfg_coef=float(lm.cfg_coef))

    inversion_params = model.editing_params.copy()
    telemetry.phase = "inversion"
    t_inv = time.perf_counter()
    intermediate_tokens = run_generate_mlx_native(
        lm,
        mlx_model=mlx_model,
        attributes=source_attributes,
        prompt_tokens=prompt_tokens,
        source_flowstep=1.0,
        target_flowstep=float(inversion_params["target_flowstep"]),
        solver=str(inversion_params["solver"]),
        steps=int(inversion_params["steps"]),
        regularize=bool(inversion_params["regularize"]),
        regularize_iters=int(inversion_params["regularize_iters"]),
        keep_last_k_iters=int(inversion_params["keep_last_k_iters"]),
        lambda_kl=float(inversion_params["lambda_kl"]),
        max_gen_len=int(prompt_tokens.shape[-1]),
        telemetry=telemetry,
        progress=progress,
    )
    inversion_elapsed = time.perf_counter() - t_inv

    if intermediate_tokens.shape[0] < len(edit_attributes):
        intermediate_tokens = intermediate_tokens.repeat(len(edit_attributes) // intermediate_tokens.shape[0], 1, 1)

    forward_params = inversion_params.copy()
    forward_params.pop("regularize")
    source_flowstep = float(forward_params.pop("target_flowstep"))

    telemetry.phase = "forward"
    t_fwd = time.perf_counter()
    final_tokens = run_generate_mlx_native(
        lm,
        mlx_model=mlx_model,
        attributes=edit_attributes,
        prompt_tokens=intermediate_tokens,
        source_flowstep=source_flowstep,
        target_flowstep=1.0,
        solver=str(forward_params["solver"]),
        steps=int(forward_params["steps"]),
        regularize=False,
        regularize_iters=int(forward_params["regularize_iters"]),
        keep_last_k_iters=int(forward_params["keep_last_k_iters"]),
        lambda_kl=float(forward_params["lambda_kl"]),
        max_gen_len=int(intermediate_tokens.shape[-1]),
        telemetry=telemetry,
        progress=progress,
    )
    forward_elapsed = time.perf_counter() - t_fwd

    t_dec = time.perf_counter()
    if decode_audio_fn is None:
        final_audio = model.generate_audio(final_tokens)
    else:
        final_audio = decode_audio_fn(final_tokens)
    decode_elapsed = time.perf_counter() - t_dec

    return {
        "intermediate_tokens": intermediate_tokens,
        "final_tokens": final_tokens,
        "final_audio": final_audio,
        "timing": {
            "inversion_elapsed_seconds": float(inversion_elapsed),
            "forward_elapsed_seconds": float(forward_elapsed),
            "decode_elapsed_seconds": float(decode_elapsed),
            "total_elapsed_seconds": float(inversion_elapsed + forward_elapsed + decode_elapsed),
            "forward_calls_elapsed_seconds": float(telemetry.forward_elapsed_seconds),
        },
        "trajectory": telemetry.summary(),
    }


def ensure_finite(name: str, t: torch.Tensor) -> None:
    if not torch.isfinite(t).all():
        raise RuntimeError(f"{name} contains non-finite values.")


def main() -> int:
    args = parse_args()
    run_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    prompt_text, variation_cfg = resolve_prompt_text(args)
    steps, flowstep, regularize, regularize_iters, keep_last_k_iters, lambda_kl = resolve_edit_params(
        args, variation_cfg
    )

    device = select_device(args.device)
    print(f"[info] loading model={args.model} device={device}")
    if args.mlx_codec == "native":
        print(
            "[warn] MLX codec encode path is experimental. "
            f"Prompt mode for native codec: {args.mlx_native_prompt_mode}"
        )
    model = MelodyFlow.get_pretrained(args.model, device=device)
    lm = model.lm

    print(f"[info] building MLX flow from loaded torch state dtype={args.mlx_dtype}")
    cfg = OmegaConf.create(
        {
            "transformer_lm": {
                "num_heads": int(lm.transformer.layers[0].self_attn.num_heads),
                "skip_connections": bool(lm.transformer.skip_connections),
            }
        }
    )
    mlx_dtype = getattr(mx, args.mlx_dtype)
    mlx_flow = build_mlx_flow_from_state(lm.state_dict(), cfg, dtype=mlx_dtype)

    mlx_codec = None
    mlx_codec_build_elapsed = 0.0
    if args.mlx_codec == "native":
        print("[info] building MLX MelodyFlow codec from loaded torch compression model")
        t_mlx_codec = time.perf_counter()
        mlx_codec = build_mlx_melodyflow_codec(model.compression_model, dtype=mlx_dtype)
        mlx_codec_build_elapsed = time.perf_counter() - t_mlx_codec

    input_audio, input_source = build_input_audio(args, model.sample_rate, model.audio_channels)
    max_token_length = int(args.max_token_length)
    sample_rate_f = float(model.sample_rate)
    selected_duration_seconds = input_audio.shape[-1] / sample_rate_f
    selected_samples = max(1, int(selected_duration_seconds * sample_rate_f))
    torch_selected_duration_seconds: float | None = None
    mlx_selected_duration_seconds: float | None = None

    if not args.disable_auto_trim:
        torch_selected_duration_seconds, _ = find_max_duration(
            input_audio,
            encode_audio_fn=lambda w: encode_audio_with_torch_codec(model, w),
            sr=model.sample_rate,
            max_token_length=max_token_length,
        )
        selected_duration_seconds = float(torch_selected_duration_seconds)
        selected_samples = max(1, int(selected_duration_seconds * sample_rate_f))

    selected_audio = input_audio[..., :selected_samples]
    torch_prompt_encode_elapsed = 0.0
    mlx_prompt_encode_elapsed: float | None = None

    t_torch_prompt = time.perf_counter()
    torch_prompt_tokens = encode_audio_with_torch_codec(model, selected_audio)
    torch_prompt_encode_elapsed += time.perf_counter() - t_torch_prompt

    if args.mlx_codec == "native":
        if mlx_codec is None:
            raise RuntimeError("mlx_codec was not initialized for --mlx-codec native")
        mlx_prompt_encode_elapsed = 0.0

        t_mlx_prompt = time.perf_counter()
        mlx_prompt_tokens = encode_audio_with_mlx_codec(
            mlx_codec=mlx_codec,
            waveform=selected_audio,
            mlx_dtype=mlx_dtype,
            out_device=model.device,
        )
        mlx_prompt_encode_elapsed += time.perf_counter() - t_mlx_prompt

        if not args.disable_auto_trim and int(mlx_prompt_tokens.shape[-1]) > max_token_length:
            print("[warn] MLX prompt token length exceeded max; recomputing trim using MLX codec")
            mlx_selected_duration_seconds, _ = find_max_duration(
                input_audio,
                encode_audio_fn=lambda w: encode_audio_with_mlx_codec(
                    mlx_codec=mlx_codec,
                    waveform=w,
                    mlx_dtype=mlx_dtype,
                    out_device=model.device,
                ),
                sr=model.sample_rate,
                max_token_length=max_token_length,
            )
            selected_duration_seconds = float(mlx_selected_duration_seconds)
            selected_samples = max(1, int(selected_duration_seconds * sample_rate_f))
            selected_audio = input_audio[..., :selected_samples]

            t_torch_prompt = time.perf_counter()
            torch_prompt_tokens = encode_audio_with_torch_codec(model, selected_audio)
            torch_prompt_encode_elapsed += time.perf_counter() - t_torch_prompt

            t_mlx_prompt = time.perf_counter()
            mlx_prompt_tokens = encode_audio_with_mlx_codec(
                mlx_codec=mlx_codec,
                waveform=selected_audio,
                mlx_dtype=mlx_dtype,
                out_device=model.device,
            )
            mlx_prompt_encode_elapsed += time.perf_counter() - t_mlx_prompt
    else:
        mlx_prompt_tokens = torch_prompt_tokens.clone()

    if args.mlx_codec == "native":
        if args.mlx_native_prompt_mode == "mean":
            mlx_prompt_tokens_for_flow = prompt_tokens_to_mean_latent(prompt_tokens=mlx_prompt_tokens, lm=lm)
        else:
            mlx_prompt_tokens_for_flow = mlx_prompt_tokens
    else:
        mlx_prompt_tokens_for_flow = mlx_prompt_tokens

    if int(torch_prompt_tokens.shape[-1]) > max_token_length:
        raise RuntimeError(
            f"Torch prompt token length {int(torch_prompt_tokens.shape[-1])} exceeds max_token_length={max_token_length}"
        )
    if int(mlx_prompt_tokens.shape[-1]) > max_token_length:
        raise RuntimeError(
            f"MLX prompt token length {int(mlx_prompt_tokens.shape[-1])} exceeds max_token_length={max_token_length}"
        )

    auto_trim = {
        "enabled": not args.disable_auto_trim,
        "selected_duration_seconds": float(selected_duration_seconds),
        "max_token_length": max_token_length,
        "prompt_token_length": int(torch_prompt_tokens.shape[-1]),
        "torch_prompt_token_length": int(torch_prompt_tokens.shape[-1]),
        "mlx_prompt_token_length": int(mlx_prompt_tokens.shape[-1]),
        "mlx_flow_prompt_channels": int(mlx_prompt_tokens_for_flow.shape[1]),
    }
    if torch_selected_duration_seconds is not None:
        auto_trim["torch_selected_duration_seconds"] = float(torch_selected_duration_seconds)
    if mlx_selected_duration_seconds is not None:
        auto_trim["mlx_selected_duration_seconds"] = float(mlx_selected_duration_seconds)

    model.set_generation_params(
        solver=args.solver,
        steps=int(steps),
        duration=float(selected_duration_seconds),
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

    mlx_decode_audio_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    if args.mlx_codec == "native":
        if mlx_codec is None:
            raise RuntimeError("mlx_codec was not initialized for --mlx-codec native")

        def _decode_with_mlx_codec(tokens: torch.Tensor) -> torch.Tensor:
            return generate_audio_with_mlx_codec(
                model=model,
                mlx_codec=mlx_codec,
                gen_tokens=tokens,
                mlx_dtype=mlx_dtype,
            )

        mlx_decode_audio_fn = _decode_with_mlx_codec

    torch_result: dict[str, Any] | None = None
    if args.mlx_only:
        print("[info] skipping baseline torch edit loop (--mlx-only)")
    else:
        print("[info] running baseline torch edit loop")
        torch.manual_seed(args.seed)
        torch_result = run_edit_loop(
            model,
            prompt_tokens=torch_prompt_tokens.clone(),
            source_attributes=source_attributes,
            edit_attributes=edit_attributes,
            backend="torch",
            progress=not args.no_progress,
            mlx_model=None,
        )

    print(f"[info] running MLX edit loop impl={args.mlx_impl}")
    torch.manual_seed(args.seed)
    mx.random.seed(args.seed)
    if args.mlx_impl == "patched":
        mlx_result = run_edit_loop(
            model,
            prompt_tokens=mlx_prompt_tokens_for_flow.clone(),
            source_attributes=source_attributes,
            edit_attributes=edit_attributes,
            backend="mlx",
            progress=not args.no_progress,
            mlx_model=mlx_flow,
            decode_audio_fn=mlx_decode_audio_fn,
        )
    else:
        mlx_result = run_edit_loop_native(
            model,
            prompt_tokens=mlx_prompt_tokens_for_flow.clone(),
            source_attributes=source_attributes,
            edit_attributes=edit_attributes,
            progress=not args.no_progress,
            mlx_model=mlx_flow,
            decode_audio_fn=mlx_decode_audio_fn,
        )

    mlx_tokens = mlx_result["final_tokens"]
    mlx_audio = mlx_result["final_audio"]
    torch_tokens = torch_result["final_tokens"] if torch_result is not None else None
    torch_audio = torch_result["final_audio"] if torch_result is not None else None

    if not args.allow_non_finite:
        if torch_tokens is not None:
            ensure_finite("torch_tokens", torch_tokens)
        ensure_finite("mlx_tokens", mlx_tokens)
        if torch_audio is not None:
            ensure_finite("torch_audio", torch_audio)
        ensure_finite("mlx_audio", mlx_audio)

    input_save = selected_audio[0].detach().cpu()
    torch_audio_save = torch_audio[0].detach().cpu() if torch_audio is not None else None
    mlx_audio_save = mlx_audio[0].detach().cpu()
    if args.clamp_output:
        if torch_audio_save is not None:
            torch_audio_save = torch_audio_save.clamp(-1.0, 1.0)
        mlx_audio_save = mlx_audio_save.clamp(-1.0, 1.0)

    torchaudio.save(str(run_dir / "input.wav"), input_save, sample_rate=model.sample_rate)
    if torch_audio_save is not None:
        torchaudio.save(str(run_dir / "torch_edited.wav"), torch_audio_save, sample_rate=model.sample_rate)
    torchaudio.save(str(run_dir / "mlx_edited.wav"), mlx_audio_save, sample_rate=model.sample_rate)

    npz_payload = {
        "prompt_tokens": to_numpy(torch_prompt_tokens),
        "torch_prompt_tokens": to_numpy(torch_prompt_tokens),
        "mlx_prompt_tokens": to_numpy(mlx_prompt_tokens),
        "mlx_prompt_tokens_for_flow": to_numpy(mlx_prompt_tokens_for_flow),
        "mlx_final_tokens": to_numpy(mlx_tokens),
        "mlx_final_audio": to_numpy(mlx_audio),
    }
    if torch_tokens is not None:
        npz_payload["torch_final_tokens"] = to_numpy(torch_tokens)
    if torch_audio is not None:
        npz_payload["torch_final_audio"] = to_numpy(torch_audio)
    np.savez_compressed(run_dir / "tokens.npz", **npz_payload)

    torch_prompt_tokens_np = to_numpy(torch_prompt_tokens)
    mlx_prompt_tokens_np = to_numpy(mlx_prompt_tokens)
    mlx_tokens_np = to_numpy(mlx_tokens)
    mlx_audio_np = to_numpy(mlx_audio)
    torch_tokens_np = to_numpy(torch_tokens) if torch_tokens is not None else None
    torch_audio_np = to_numpy(torch_audio) if torch_audio is not None else None

    parity_payload = {
        "prompt_tokens": compare_arrays(torch_prompt_tokens_np, mlx_prompt_tokens_np),
    }
    if torch_tokens_np is not None:
        parity_payload["final_tokens"] = compare_arrays(torch_tokens_np, mlx_tokens_np)
    if torch_audio_np is not None:
        parity_payload["final_audio"] = compare_arrays(torch_audio_np, mlx_audio_np)
    if torch_result is not None:
        parity_payload["intermediate_tokens"] = compare_arrays(
            to_numpy(torch_result["intermediate_tokens"]),
            to_numpy(mlx_result["intermediate_tokens"]),
        )

    payload = {
        "model": args.model,
        "device": device,
        "seed": int(args.seed),
        "variation": args.variation,
        "prompt": prompt_text,
        "src_prompt": args.src_prompt,
        "sample_rate": int(model.sample_rate),
        "audio_channels": int(model.audio_channels),
        "input_source": input_source,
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
        "mlx": {
            "dtype": args.mlx_dtype,
            "impl": args.mlx_impl,
            "codec": args.mlx_codec,
            "native_prompt_mode": args.mlx_native_prompt_mode if args.mlx_codec == "native" else None,
            "mlx_only": bool(args.mlx_only),
            "codec_timing": {
                "build_elapsed_seconds": float(mlx_codec_build_elapsed),
                "torch_prompt_encode_elapsed_seconds": float(torch_prompt_encode_elapsed),
                "mlx_prompt_encode_elapsed_seconds": (
                    float(mlx_prompt_encode_elapsed) if mlx_prompt_encode_elapsed is not None else None
                ),
            },
        },
        "torch_stats": (
            {
                "prompt_tokens": tensor_stats(torch_prompt_tokens),
                "intermediate_tokens": tensor_stats(torch_result["intermediate_tokens"]),
                "final_tokens": tensor_stats(torch_tokens),
                "final_audio": tensor_stats(torch_audio),
                "timing": torch_result["timing"],
                "trajectory": torch_result["trajectory"],
            }
            if torch_result is not None and torch_tokens is not None and torch_audio is not None
            else None
        ),
        "mlx_stats": {
            "prompt_tokens_encoded": tensor_stats(mlx_prompt_tokens),
            "prompt_tokens_for_flow": tensor_stats(mlx_prompt_tokens_for_flow),
            "intermediate_tokens": tensor_stats(mlx_result["intermediate_tokens"]),
            "final_tokens": tensor_stats(mlx_tokens),
            "final_audio": tensor_stats(mlx_audio),
            "timing": mlx_result["timing"],
            "trajectory": mlx_result["trajectory"],
        },
        "parity": parity_payload if torch_result is not None else None,
        "artifacts": {
            "input_wav": str((run_dir / "input.wav").resolve()),
            "torch_edited_wav": (
                str((run_dir / "torch_edited.wav").resolve()) if torch_audio_save is not None else None
            ),
            "mlx_edited_wav": str((run_dir / "mlx_edited.wav").resolve()),
            "tokens_npz": str((run_dir / "tokens.npz").resolve()),
        },
    }

    with (run_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {run_dir / 'stats.json'}")
    if payload["parity"] is not None and payload["torch_stats"] is not None:
        print(
            "[result] token mae={tok_mae:.6g} max={tok_max:.6g} | audio mae={aud_mae:.6g} max={aud_max:.6g} | "
            "torch total={torch_total:.3f}s mlx total={mlx_total:.3f}s".format(
                tok_mae=payload["parity"]["final_tokens"]["mae"],
                tok_max=payload["parity"]["final_tokens"]["max_abs_diff"],
                aud_mae=payload["parity"]["final_audio"]["mae"],
                aud_max=payload["parity"]["final_audio"]["max_abs_diff"],
                torch_total=payload["torch_stats"]["timing"]["total_elapsed_seconds"],
                mlx_total=payload["mlx_stats"]["timing"]["total_elapsed_seconds"],
            )
        )
    else:
        print(
            "[result] mlx-only total={mlx_total:.3f}s peak={peak:.6g} rms={rms:.6g}".format(
                mlx_total=payload["mlx_stats"]["timing"]["total_elapsed_seconds"],
                peak=payload["mlx_stats"]["final_audio"]["peak_abs"],
                rms=payload["mlx_stats"]["final_audio"]["rms"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
