#!/usr/bin/env python3
"""Parity smoke for MelodyFlow codec: torch compression vs MLX conversion."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audiocraft.data.audio_utils import convert_audio  # noqa: E402
from audiocraft.models import MelodyFlow  # noqa: E402
from audiocraft.utils.utils import vae_sample  # noqa: E402
from melodyflow_mlx_codec import build_mlx_melodyflow_codec  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare torch MelodyFlow compression model encode/decode against MLX conversion."
    )
    parser.add_argument("--model", default="facebook/melodyflow-t24-30secs")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--input", default=str(ROOT_DIR / "prompt.wav"))
    parser.add_argument("--input-max-seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--mlx-dtype", default="float32", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--out", default="runs/mlx_melodyflow_codec_parity")
    return parser.parse_args()


def select_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compare_arrays(ref: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    return {
        "shape_ref": list(ref.shape),
        "shape_test": list(test.shape),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(math.sqrt(np.mean(diff**2))),
        "max_abs_diff": float(np.max(np.abs(diff))),
    }


def tensor_stats_np(x: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(np.sqrt(np.mean(np.square(x.astype(np.float64))))),
        "peak_abs": float(np.max(np.abs(x))),
    }


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _save_audio(path: Path, audio_bct: np.ndarray, sample_rate: int) -> None:
    audio_ct = torch.from_numpy(audio_bct[0].astype(np.float32, copy=False))
    torchaudio.save(str(path), audio_ct, sample_rate=sample_rate)


def main() -> int:
    args = parse_args()
    run_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    torch.manual_seed(int(args.seed))
    mx.random.seed(int(args.seed))

    device = select_device(args.device)
    dtype = getattr(mx, args.mlx_dtype)

    print(f"[info] loading MelodyFlow model={args.model} device={device}")
    model = MelodyFlow.get_pretrained(args.model, device=device)
    compression_model = model.compression_model

    t_build = time.perf_counter()
    mlx_codec = build_mlx_melodyflow_codec(compression_model, dtype=dtype)
    build_elapsed = time.perf_counter() - t_build

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input WAV not found: {input_path}")
    waveform, sr = torchaudio.load(str(input_path))
    waveform = convert_audio(waveform.unsqueeze(0), sr, model.sample_rate, model.audio_channels)
    if args.input_max_seconds is not None and args.input_max_seconds > 0:
        max_samples = int(float(args.input_max_seconds) * float(model.sample_rate))
        waveform = waveform[..., :max(1, max_samples)]

    _save_audio(run_dir / "input.wav", _to_np(waveform), sample_rate=int(model.sample_rate))

    waveform_dev = waveform.to(model.device)
    print("[info] torch encode")
    t0 = time.perf_counter()
    torch_encoded = compression_model.encode(waveform_dev)[0].squeeze(1)
    torch_encode_elapsed = time.perf_counter() - t0

    print("[info] mlx encode")
    mx_wave = mx.array(_to_np(waveform).astype(np.float32, copy=False)).astype(dtype)
    t1 = time.perf_counter()
    mlx_encoded_codes, _ = mlx_codec.encode(mx_wave)
    mx.eval(mlx_encoded_codes)
    mlx_encode_elapsed = time.perf_counter() - t1
    mlx_encoded = np.asarray(mx.squeeze(mlx_encoded_codes, axis=1), dtype=np.float32)

    torch_encoded_np = _to_np(torch_encoded).astype(np.float32, copy=False)
    encode_parity = compare_arrays(torch_encoded_np, mlx_encoded)

    # Decode path parity uses sampled latent ([B, 128, T]) from encoded mean/scale,
    # matching MelodyFlow.generate_audio behavior.
    print("[info] decode parity (sampled latent from prompt encode)")
    mean, scale = torch_encoded.chunk(2, dim=1)
    torch.manual_seed(int(args.seed))
    latent_prompt = vae_sample(mean, scale)

    t2 = time.perf_counter()
    torch_dec_prompt = compression_model.decode(latent_prompt.to(model.device), None)
    torch_dec_prompt_elapsed = time.perf_counter() - t2
    torch_dec_prompt_np = _to_np(torch_dec_prompt).astype(np.float32, copy=False)

    latent_prompt_mx = mx.array(_to_np(latent_prompt).astype(np.float32, copy=False)).astype(dtype)
    t3 = time.perf_counter()
    mlx_dec_prompt = mlx_codec.decode(latent_prompt_mx, None)
    mx.eval(mlx_dec_prompt)
    mlx_dec_prompt_elapsed = time.perf_counter() - t3
    mlx_dec_prompt_np = np.asarray(mlx_dec_prompt, dtype=np.float32)

    decode_prompt_parity = compare_arrays(torch_dec_prompt_np, mlx_dec_prompt_np)

    print("[info] decode parity (random latent)")
    torch.manual_seed(int(args.seed) + 1)
    latent_rand = torch.randn_like(latent_prompt)

    t4 = time.perf_counter()
    torch_dec_rand = compression_model.decode(latent_rand.to(model.device), None)
    torch_dec_rand_elapsed = time.perf_counter() - t4
    torch_dec_rand_np = _to_np(torch_dec_rand).astype(np.float32, copy=False)

    latent_rand_mx = mx.array(_to_np(latent_rand).astype(np.float32, copy=False)).astype(dtype)
    t5 = time.perf_counter()
    mlx_dec_rand = mlx_codec.decode(latent_rand_mx, None)
    mx.eval(mlx_dec_rand)
    mlx_dec_rand_elapsed = time.perf_counter() - t5
    mlx_dec_rand_np = np.asarray(mlx_dec_rand, dtype=np.float32)

    decode_random_parity = compare_arrays(torch_dec_rand_np, mlx_dec_rand_np)

    _save_audio(run_dir / "torch_decoded_prompt.wav", torch_dec_prompt_np, sample_rate=int(model.sample_rate))
    _save_audio(run_dir / "mlx_decoded_prompt.wav", mlx_dec_prompt_np, sample_rate=int(model.sample_rate))
    _save_audio(run_dir / "torch_decoded_random.wav", torch_dec_rand_np, sample_rate=int(model.sample_rate))
    _save_audio(run_dir / "mlx_decoded_random.wav", mlx_dec_rand_np, sample_rate=int(model.sample_rate))

    payload = {
        "model": args.model,
        "device": device,
        "mlx_dtype": args.mlx_dtype,
        "seed": int(args.seed),
        "input_path": str(input_path),
        "input_max_seconds": float(args.input_max_seconds),
        "sample_rate": int(model.sample_rate),
        "audio_channels": int(model.audio_channels),
        "timing": {
            "build_mlx_codec_seconds": float(build_elapsed),
            "torch_encode_seconds": float(torch_encode_elapsed),
            "mlx_encode_seconds": float(mlx_encode_elapsed),
            "torch_decode_prompt_seconds": float(torch_dec_prompt_elapsed),
            "mlx_decode_prompt_seconds": float(mlx_dec_prompt_elapsed),
            "torch_decode_random_seconds": float(torch_dec_rand_elapsed),
            "mlx_decode_random_seconds": float(mlx_dec_rand_elapsed),
        },
        "parity": {
            "encode_latent": encode_parity,
            "decode_prompt_latent": decode_prompt_parity,
            "decode_random_latent": decode_random_parity,
        },
        "stats": {
            "input_audio": tensor_stats_np(_to_np(waveform).astype(np.float32, copy=False)),
            "torch_encoded_latent": tensor_stats_np(torch_encoded_np),
            "mlx_encoded_latent": tensor_stats_np(mlx_encoded),
            "torch_decoded_prompt": tensor_stats_np(torch_dec_prompt_np),
            "mlx_decoded_prompt": tensor_stats_np(mlx_dec_prompt_np),
            "torch_decoded_random": tensor_stats_np(torch_dec_rand_np),
            "mlx_decoded_random": tensor_stats_np(mlx_dec_rand_np),
        },
        "artifacts": {
            "input_wav": str((run_dir / "input.wav").resolve()),
            "torch_decoded_prompt_wav": str((run_dir / "torch_decoded_prompt.wav").resolve()),
            "mlx_decoded_prompt_wav": str((run_dir / "mlx_decoded_prompt.wav").resolve()),
            "torch_decoded_random_wav": str((run_dir / "torch_decoded_random.wav").resolve()),
            "mlx_decoded_random_wav": str((run_dir / "mlx_decoded_random.wav").resolve()),
        },
    }

    stats_path = run_dir / "stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {stats_path}")
    print(
        "[result] encode mae={e_mae:.6g} max={e_max:.6g} | "
        "decode(prompt) mae={p_mae:.6g} max={p_max:.6g} | "
        "decode(random) mae={r_mae:.6g} max={r_max:.6g}".format(
            e_mae=encode_parity["mae"],
            e_max=encode_parity["max_abs_diff"],
            p_mae=decode_prompt_parity["mae"],
            p_max=decode_prompt_parity["max_abs_diff"],
            r_mae=decode_random_parity["mae"],
            r_max=decode_random_parity["max_abs_diff"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
