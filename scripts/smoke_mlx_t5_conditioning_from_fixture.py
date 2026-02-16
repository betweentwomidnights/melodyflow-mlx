#!/usr/bin/env python3
"""Compare MLX T5 conditioning tensors against exported Torch fixture tensors."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_ROOT = ROOT_DIR / "runs" / "torch_edit_fixture"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MLX T5 conditioning parity against a Torch fixture."
    )
    parser.add_argument(
        "--fixture",
        default=None,
        help="Path to fixture.npz. Defaults to latest run under runs/torch_edit_fixture.",
    )
    parser.add_argument(
        "--t5-model",
        default=None,
        help="HF model id/path for MLX T5. Defaults to fixture stats t5_name, then t5-base.",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float16", "bfloat16", "float32"],
        help="MLX dtype for T5 inference.",
    )
    parser.add_argument("--out", default="runs/mlx_t5_conditioning_parity")
    return parser.parse_args()


def latest_fixture_path() -> Path:
    if not DEFAULT_FIXTURE_ROOT.exists():
        raise FileNotFoundError(
            f"No fixture root found at {DEFAULT_FIXTURE_ROOT}. Run export_torch_edit_fixture.py first."
        )
    runs = [p for p in DEFAULT_FIXTURE_ROOT.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(
            f"No fixture runs under {DEFAULT_FIXTURE_ROOT}. Run export_torch_edit_fixture.py first."
        )
    latest = sorted(runs)[-1]
    fixture_path = latest / "fixture.npz"
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture not found: {fixture_path}")
    return fixture_path


def load_stats_near_fixture(fixture_path: Path) -> dict[str, Any]:
    stats_path = fixture_path.parent / "stats.json"
    if not stats_path.exists():
        return {}
    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_mlx_t5_module():
    module_path = ROOT_DIR / "mlx-examples" / "t5" / "t5.py"
    spec = importlib.util.spec_from_file_location("mlx_examples_t5", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare_arrays(ref: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(math.sqrt(np.mean(diff**2)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "shape_ref": list(ref.shape),
        "shape_test": list(test.shape),
        "mae": mae,
        "rmse": rmse,
        "max_abs_diff": max_abs,
    }


def main() -> int:
    args = parse_args()
    fixture_path = Path(args.fixture).expanduser().resolve() if args.fixture else latest_fixture_path()
    stats_hint = load_stats_near_fixture(fixture_path)

    if args.t5_model:
        t5_model = args.t5_model
    else:
        t5_model = stats_hint.get("t5_name", "t5-base")

    fixture = np.load(str(fixture_path), allow_pickle=False)
    input_ids = fixture["t5_input_ids"].astype(np.int32)
    attention_mask = fixture["t5_attention_mask"].astype(np.float32)
    ref_cond = fixture["cond_src_all"].astype(np.float32)
    proj_weight = fixture["desc_output_proj_weight"].astype(np.float32)
    proj_bias = fixture["desc_output_proj_bias"].astype(np.float32)

    import mlx.core as mx

    t5_module = load_mlx_t5_module()
    dtype = getattr(mx, args.dtype)
    model, _tokenizer = t5_module.T5.from_pretrained(t5_model, dtype=dtype)

    ids_mx = mx.array(input_ids)
    hidden = model.encode(ids_mx)

    w_t = mx.array(proj_weight.T.astype(np.float32))
    b = mx.array(proj_bias.astype(np.float32))
    mask = mx.array(attention_mask[..., None].astype(np.float32))

    cond_mx = mx.matmul(hidden.astype(mx.float32), w_t) + b
    cond_mx = cond_mx * mask
    mx.eval(cond_mx)
    cond_np = np.array(cond_mx)

    summary = {
        "fixture": str(fixture_path),
        "t5_model": t5_model,
        "dtype": args.dtype,
        "overall": compare_arrays(ref_cond, cond_np),
        "conditional_row": compare_arrays(ref_cond[:1], cond_np[:1]),
        "null_row": compare_arrays(ref_cond[1:2], cond_np[1:2]),
        "null_row_abs_max": float(np.max(np.abs(cond_np[1:2]))),
    }

    out_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    with (out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {out_dir / 'stats.json'}")
    print(
        "[result] overall mae={mae:.6g} rmse={rmse:.6g} max_abs_diff={max_abs:.6g}".format(
            mae=summary["overall"]["mae"],
            rmse=summary["overall"]["rmse"],
            max_abs=summary["overall"]["max_abs_diff"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

