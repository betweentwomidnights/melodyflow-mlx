#!/usr/bin/env python3
"""Benchmark MLX edit-loop implementations against torch baseline."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = ROOT_DIR / "scripts" / "smoke_mlx_edit_loop_vs_torch.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run repeated smoke_mlx_edit_loop_vs_torch.py jobs across MLX impls/dtypes "
            "and summarize runtime + parity."
        )
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model", default="facebook/melodyflow-t24-30secs")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--variation", default="cinematic_epic")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--src-prompt", default="")
    parser.add_argument("--input", default=None)
    parser.add_argument("--solver", default="euler", choices=["euler", "midpoint"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--target-flowstep", type=float, default=None)
    parser.add_argument("--regularize-iters", type=int, default=None)
    parser.add_argument("--keep-last-k-iters", type=int, default=None)
    parser.add_argument("--lambda-kl", type=float, default=None)
    parser.add_argument("--no-regularize", action="store_true")
    parser.add_argument("--max-token-length", type=int, default=750)
    parser.add_argument("--disable-auto-trim", action="store_true")
    parser.add_argument("--allow-non-finite", action="store_true")
    parser.add_argument("--clamp-output", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--impls", nargs="+", default=["patched", "native"])
    parser.add_argument("--dtypes", nargs="+", default=["float32"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", default="runs/mlx_edit_impl_bench")
    return parser.parse_args()


def _append_if_present(cmd: list[str], flag: str, value: Any | None) -> None:
    if value is None:
        return
    cmd.extend([flag, str(value)])


def _latest_stats(run_root: Path) -> tuple[Path, dict[str, Any]]:
    runs = sorted([p for p in run_root.iterdir() if p.is_dir()])
    if not runs:
        raise RuntimeError(f"No runs produced under {run_root}")
    stats_path = runs[-1] / "stats.json"
    if not stats_path.exists():
        raise RuntimeError(f"Missing stats file: {stats_path}")
    with stats_path.open("r", encoding="utf-8") as f:
        return stats_path, json.load(f)


def _metric_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    mean = statistics.fmean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values),
        "mean": float(mean),
        "stdev": float(stdev),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> int:
    args = parse_args()
    if not SMOKE_SCRIPT.exists():
        raise FileNotFoundError(f"Missing smoke script: {SMOKE_SCRIPT}")

    top_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    raw_dir = top_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)

    records: list[dict[str, Any]] = []
    for impl in args.impls:
        for dtype in args.dtypes:
            case_root = raw_dir / f"{impl}_{dtype}"
            case_root.mkdir(parents=True, exist_ok=True)
            for repeat_idx in range(args.repeats):
                cmd: list[str] = [
                    args.python,
                    str(SMOKE_SCRIPT),
                    "--model",
                    args.model,
                    "--device",
                    args.device,
                    "--seed",
                    str(args.seed),
                    "--variation",
                    args.variation,
                    "--src-prompt",
                    args.src_prompt,
                    "--solver",
                    args.solver,
                    "--max-token-length",
                    str(args.max_token_length),
                    "--mlx-impl",
                    impl,
                    "--mlx-dtype",
                    dtype,
                    "--out",
                    str(case_root),
                ]
                _append_if_present(cmd, "--prompt", args.prompt)
                _append_if_present(cmd, "--input", args.input)
                _append_if_present(cmd, "--steps", args.steps)
                _append_if_present(cmd, "--target-flowstep", args.target_flowstep)
                _append_if_present(cmd, "--regularize-iters", args.regularize_iters)
                _append_if_present(cmd, "--keep-last-k-iters", args.keep_last_k_iters)
                _append_if_present(cmd, "--lambda-kl", args.lambda_kl)
                if args.no_regularize:
                    cmd.append("--no-regularize")
                if args.disable_auto_trim:
                    cmd.append("--disable-auto-trim")
                if args.allow_non_finite:
                    cmd.append("--allow-non-finite")
                if args.clamp_output:
                    cmd.append("--clamp-output")
                if args.no_progress:
                    cmd.append("--no-progress")

                print(f"[run] impl={impl} dtype={dtype} repeat={repeat_idx + 1}/{args.repeats}")
                subprocess.run(cmd, check=True)
                stats_path, payload = _latest_stats(case_root)
                torch_total = float(payload["torch_stats"]["timing"]["total_elapsed_seconds"])
                mlx_total = float(payload["mlx_stats"]["timing"]["total_elapsed_seconds"])
                record = {
                    "impl": impl,
                    "dtype": dtype,
                    "repeat": int(repeat_idx + 1),
                    "stats_path": str(stats_path.resolve()),
                    "torch_total_seconds": torch_total,
                    "mlx_total_seconds": mlx_total,
                    "mlx_vs_torch_ratio": float(mlx_total / torch_total) if torch_total > 0 else None,
                    "parity_final_tokens_mae": float(payload["parity"]["final_tokens"]["mae"]),
                    "parity_final_audio_mae": float(payload["parity"]["final_audio"]["mae"]),
                }
                records.append(record)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["impl"]), str(rec["dtype"]))
        grouped.setdefault(key, []).append(rec)

    summary_rows: list[dict[str, Any]] = []
    for (impl, dtype), rows in sorted(grouped.items()):
        torch_totals = [float(r["torch_total_seconds"]) for r in rows]
        mlx_totals = [float(r["mlx_total_seconds"]) for r in rows]
        ratios = [float(r["mlx_vs_torch_ratio"]) for r in rows if r["mlx_vs_torch_ratio"] is not None]
        token_mae = [float(r["parity_final_tokens_mae"]) for r in rows]
        audio_mae = [float(r["parity_final_audio_mae"]) for r in rows]
        summary_rows.append(
            {
                "impl": impl,
                "dtype": dtype,
                "repeats": len(rows),
                "torch_total_seconds": _metric_stats(torch_totals),
                "mlx_total_seconds": _metric_stats(mlx_totals),
                "mlx_vs_torch_ratio": _metric_stats(ratios),
                "parity_final_tokens_mae": _metric_stats(token_mae),
                "parity_final_audio_mae": _metric_stats(audio_mae),
            }
        )

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(SMOKE_SCRIPT.resolve()),
        "args": vars(args),
        "records": records,
        "summary": summary_rows,
    }
    out_path = top_dir / "summary.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {out_path}")
    for row in summary_rows:
        ratio_mean = row["mlx_vs_torch_ratio"]["mean"]
        print(
            "[summary] impl={impl} dtype={dtype} repeats={n} mlx_mean={mlx:.3f}s "
            "torch_mean={torch:.3f}s ratio={ratio:.3f}".format(
                impl=row["impl"],
                dtype=row["dtype"],
                n=row["repeats"],
                mlx=row["mlx_total_seconds"]["mean"],
                torch=row["torch_total_seconds"]["mean"],
                ratio=ratio_mean,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
