#!/usr/bin/env python3
"""Benchmark MLX Flow parity script across dtypes."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark MLX Flow parity by dtype.")
    parser.add_argument(
        "--fixture",
        default=str(ROOT_DIR / "runs" / "torch_edit_fixture" / "20260215-233004" / "fixture.npz"),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--dtypes",
        nargs="+",
        default=["float32", "bfloat16"],
        choices=["float32", "bfloat16", "float16"],
    )
    parser.add_argument("--out", default="runs/mlx_flow_dtype_bench")
    return parser.parse_args()


def run_once(dtype: str, fixture: str) -> dict:
    cmd = [
        str(ROOT_DIR / ".venv" / "bin" / "python"),
        str(ROOT_DIR / "scripts" / "smoke_mlx_flow_step_from_fixture.py"),
        "--fixture",
        fixture,
        "--dtype",
        dtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    out = proc.stdout.strip().splitlines()
    stats_line = None
    for line in out:
        if line.startswith("[ok] wrote ") and line.endswith("/stats.json"):
            stats_line = line
    if stats_line is None:
        raise RuntimeError(f"Could not find stats path in output:\n{proc.stdout}\n{proc.stderr}")
    stats_path = Path(stats_line.replace("[ok] wrote ", "").strip())
    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def summarize(rows: list[dict]) -> dict:
    elapsed = [r["elapsed_seconds"] for r in rows]
    cond_mae = [r["parity"]["cond"]["mae"] for r in rows]
    cfg_mae = [r["parity"]["cfg"]["mae"] for r in rows]
    guided_mae = [r["parity"]["guided_velocity"]["mae"] for r in rows]
    znext_mae = [r["parity"]["z_next_euler"]["mae"] for r in rows]
    return {
        "n": len(rows),
        "elapsed_mean": statistics.mean(elapsed),
        "elapsed_median": statistics.median(elapsed),
        "elapsed_min": min(elapsed),
        "elapsed_max": max(elapsed),
        "cond_mae_mean": statistics.mean(cond_mae),
        "cfg_mae_mean": statistics.mean(cfg_mae),
        "guided_mae_mean": statistics.mean(guided_mae),
        "znext_mae_mean": statistics.mean(znext_mae),
    }


def main() -> int:
    args = parse_args()
    out_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    all_rows: dict[str, list[dict]] = {}
    for dtype in args.dtypes:
        rows = []
        for i in range(args.repeats):
            print(f"[run] dtype={dtype} iter={i+1}/{args.repeats}")
            rows.append(run_once(dtype=dtype, fixture=args.fixture))
        all_rows[dtype] = rows

    summary = {
        "fixture": str(Path(args.fixture).expanduser().resolve()),
        "repeats": int(args.repeats),
        "dtypes": args.dtypes,
        "summary_by_dtype": {dtype: summarize(rows) for dtype, rows in all_rows.items()},
    }
    with (out_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {out_dir / 'stats.json'}")
    for dtype in args.dtypes:
        s = summary["summary_by_dtype"][dtype]
        print(
            f"[summary] {dtype}: elapsed_mean={s['elapsed_mean']:.4f}s "
            f"cond_mae_mean={s['cond_mae_mean']:.6g} "
            f"guided_mae_mean={s['guided_mae_mean']:.6g} "
            f"znext_mae_mean={s['znext_mae_mean']:.6g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

