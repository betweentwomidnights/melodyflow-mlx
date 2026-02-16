#!/usr/bin/env python3
"""Run an MLX EnCodec encode/decode roundtrip smoke test."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLX EnCodec roundtrip smoke using mlx-examples implementation."
    )
    parser.add_argument("--model", default="mlx-community/encodec-48khz-float32")
    parser.add_argument("--input", default=str(ROOT_DIR / "prompt.wav"))
    parser.add_argument("--bandwidth", type=float, default=None)
    parser.add_argument("--out", default="runs/mlx_encodec_roundtrip")
    return parser.parse_args()


def load_mlx_encodec_module():
    module_path = ROOT_DIR / "mlx-examples" / "encodec" / "encodec.py"
    spec = importlib.util.spec_from_file_location("mlx_examples_encodec", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_stats(x: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "rms": float(math.sqrt(np.mean(np.square(x)))),
        "peak_abs": float(np.max(np.abs(x))),
    }


def main() -> int:
    args = parse_args()

    run_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input WAV not found: {input_path}")

    encodec_module = load_mlx_encodec_module()
    import mlx.core as mx

    model, processor = encodec_module.EncodecModel.from_pretrained(args.model)
    target_sr = int(model.sampling_rate)

    waveform, sr = torchaudio.load(str(input_path))
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=target_sr)
        sr = target_sr

    # mlx-examples encodec expects [T, C] per sample before processor batching.
    waveform_tc = waveform.transpose(0, 1).contiguous().to(torch.float32).cpu().numpy()

    mx_in = mx.array(waveform_tc)
    inputs, padding_mask = processor(mx_in)
    if args.bandwidth is None:
        codes, scales = model.encode(inputs, padding_mask)
    else:
        codes, scales = model.encode(inputs, padding_mask, bandwidth=float(args.bandwidth))

    decoded = model.decode(codes, scales, padding_mask=padding_mask)
    mx.eval(decoded)

    decoded_np = np.array(decoded)[0]  # [T, C]
    input_np = waveform_tc

    input_wav_path = run_dir / "input_resampled.wav"
    output_wav_path = run_dir / "roundtrip.wav"
    sf.write(str(input_wav_path), input_np, samplerate=target_sr)
    sf.write(str(output_wav_path), decoded_np, samplerate=target_sr)

    stats = {
        "model": args.model,
        "input_path": str(input_path),
        "sample_rate": target_sr,
        "bandwidth": args.bandwidth,
        "input_stats": tensor_stats(input_np),
        "decoded_stats": tensor_stats(decoded_np),
        "codes_shape": list(np.array(codes).shape),
        "padding_mask_shape": list(np.array(padding_mask).shape),
        "artifacts": {
            "input_wav": str(input_wav_path),
            "roundtrip_wav": str(output_wav_path),
        },
    }
    with (run_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {run_dir / 'stats.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

