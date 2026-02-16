#!/usr/bin/env python3
"""Gradio UI for MelodyFlow backend A/B ear tests (Torch MPS vs MLX paths)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import gradio as gr
import gradio_client.utils as gradio_client_utils

ROOT_DIR = Path(__file__).resolve().parent
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))

from variations import VARIATIONS  # noqa: E402

SMOKE_TORCH_SCRIPT = ROOT_DIR / "scripts" / "smoke_melodyflow_edit.py"
SMOKE_MLX_SCRIPT = ROOT_DIR / "scripts" / "smoke_mlx_edit_loop_vs_torch.py"

DEFAULT_MODEL = "facebook/melodyflow-t24-30secs"
DEFAULT_VARIATION = "cinematic_epic"
BACKENDS = [
    ("Torch baseline (MPS/CPU/CUDA)", "torch"),
    ("MLX patched flow (parity-first)", "mlx_patched"),
    ("MLX native flow (experimental)", "mlx_native"),
]
MLX_CODEC_CHOICES = [
    ("Torch codec (stable)", "torch"),
    ("MLX codec (experimental)", "native"),
]
COMPARISON_MODES = [
    ("Sequential (separate runs, recommended)", "sequential"),
    ("Integrated (single run)", "integrated"),
]


def _patch_gradio_bool_schema_bug() -> None:
    """Work around gradio_client bool-schema crash on additionalProperties=true."""
    if getattr(gradio_client_utils, "_melodyflow_bool_schema_patch", False):
        return

    original = gradio_client_utils._json_schema_to_python_type

    def patched(schema: Any, defs: Any = None) -> str:
        if isinstance(schema, bool):
            return "Any" if schema else "None"
        return original(schema, defs)

    gradio_client_utils._json_schema_to_python_type = patched
    gradio_client_utils._melodyflow_bool_schema_patch = True


_patch_gradio_bool_schema_bug()


def _append_if_present(cmd: list[str], flag: str, value: Any | None) -> None:
    if value is None:
        return
    text = str(value).strip()
    if text == "":
        return
    cmd.extend([flag, text])


def _select_run_dir(run_root: Path, before_names: set[str]) -> Path:
    candidates = sorted([p for p in run_root.iterdir() if p.is_dir() and p.name not in before_names])
    if candidates:
        return candidates[-1]
    all_runs = sorted([p for p in run_root.iterdir() if p.is_dir()])
    if not all_runs:
        raise RuntimeError(f"No run directory found under {run_root}")
    return all_runs[-1]


def _summary_for_payload(
    backend: str,
    run_dir: Path,
    payload: dict[str, Any],
    command: list[str] | list[list[str]],
) -> str:
    lines = [
        f"**Backend:** `{backend}`",
        f"**Run Dir:** `{run_dir}`",
        f"**Variation:** `{payload.get('variation')}`",
        f"**Prompt:** `{payload.get('prompt', '')[:180]}`",
    ]

    auto_trim = payload.get("auto_trim", {})
    if auto_trim:
        lines.append(
            "**Auto Trim:** "
            f"enabled={auto_trim.get('enabled')} "
            f"duration_s={auto_trim.get('selected_duration_seconds')} "
            f"tokens={auto_trim.get('prompt_token_length')}"
        )

    if backend == "torch":
        lines.append(f"**Elapsed:** `{payload.get('elapsed_seconds')}` sec")
        edited_stats = payload.get("edited_audio", {})
        lines.append(
            "**Edited Audio:** "
            f"rms={edited_stats.get('rms')} peak={edited_stats.get('peak_abs')} dtype={edited_stats.get('dtype')}"
        )
    else:
        mlx_cfg = payload.get("mlx", {})
        torch_stats = payload.get("torch_stats") or {}
        mlx_stats = payload.get("mlx_stats") or {}
        parity = payload.get("parity") or {}
        torch_timing = torch_stats.get("timing", {})
        mlx_timing = mlx_stats.get("timing", {})
        parity_audio = parity.get("final_audio", {}) if isinstance(parity, dict) else {}
        parity_tokens = parity.get("final_tokens", {}) if isinstance(parity, dict) else {}
        comparison_mode = payload.get("comparison_mode", "integrated")
        lines.append(
            "**MLX Path:** "
            f"impl={mlx_cfg.get('impl')} codec={mlx_cfg.get('codec')} "
            f"prompt_mode={mlx_cfg.get('native_prompt_mode')} dtype={mlx_cfg.get('dtype')}"
        )
        lines.append(f"**Comparison Mode:** `{comparison_mode}`")
        lines.append(
            "**Timing:** "
            f"torch={torch_timing.get('total_elapsed_seconds')}s "
            f"mlx={mlx_timing.get('total_elapsed_seconds')}s"
        )
        if parity_audio or parity_tokens:
            lines.append(
                "**Parity:** "
                f"audio_mae={parity_audio.get('mae')} "
                f"token_mae={parity_tokens.get('mae')}"
            )
        ref_torch = payload.get("reference_torch")
        if isinstance(ref_torch, dict):
            lines.append(
                "**Reference Torch:** "
                f"elapsed={ref_torch.get('elapsed_seconds')}s "
                f"run_dir={ref_torch.get('run_dir')}"
            )

    lines.append("**Command:**")
    if command and isinstance(command[0], list):
        for idx, cmd in enumerate(command, start=1):
            lines.append(f"`{idx}. {' '.join(cmd)}`")
    else:
        lines.append(f"`{' '.join(command)}`")
    return "\n\n".join(lines)


def run_edit_job(
    backend: str,
    input_audio_path: str | None,
    model_name: str,
    device: str,
    variation: str,
    prompt_override: str,
    src_prompt: str,
    solver: str,
    steps: int,
    target_flowstep: float,
    enable_regularize: bool,
    regularize_iters: int,
    keep_last_k_iters: int,
    lambda_kl: float,
    max_token_length: int,
    seed: int,
    mlx_dtype: str,
    mlx_codec: str,
    comparison_mode: str,
    disable_auto_trim: bool,
    allow_non_finite: bool,
    clamp_output: bool,
):
    if backend not in {choice[1] for choice in BACKENDS}:
        raise gr.Error(f"Unsupported backend: {backend}")
    if variation not in VARIATIONS:
        raise gr.Error(f"Unknown variation '{variation}'")
    if comparison_mode not in {choice[1] for choice in COMPARISON_MODES}:
        raise gr.Error(f"Unsupported comparison mode '{comparison_mode}'")

    def _build_common_args(out_root: Path) -> list[str]:
        args = [
            "--model",
            model_name.strip() or DEFAULT_MODEL,
            "--device",
            device,
            "--seed",
            str(int(seed)),
            "--variation",
            variation,
            "--src-prompt",
            src_prompt,
            "--solver",
            solver,
            "--steps",
            str(int(steps)),
            "--target-flowstep",
            str(float(target_flowstep)),
            "--max-token-length",
            str(int(max_token_length)),
            "--out",
            str(out_root),
            "--no-progress",
        ]
        _append_if_present(args, "--input", input_audio_path)
        _append_if_present(args, "--prompt", prompt_override)
        if disable_auto_trim:
            args.append("--disable-auto-trim")
        if allow_non_finite:
            args.append("--allow-non-finite")
        if clamp_output:
            args.append("--clamp-output")
        if enable_regularize:
            args.extend(
                [
                    "--regularize-iters",
                    str(int(regularize_iters)),
                    "--keep-last-k-iters",
                    str(int(keep_last_k_iters)),
                    "--lambda-kl",
                    str(float(lambda_kl)),
                ]
            )
        else:
            args.append("--no-regularize")
        return args

    def _run_and_collect(cmd: list[str], run_root: Path) -> tuple[Path, Path, dict[str, Any], str]:
        run_root.mkdir(parents=True, exist_ok=True)
        before_names = {p.name for p in run_root.iterdir() if p.is_dir()}
        completed = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        logs = (
            "[stdout]\n"
            f"{completed.stdout}\n\n"
            "[stderr]\n"
            f"{completed.stderr}"
        ).strip()
        if completed.returncode != 0:
            raise gr.Error(f"Command failed with code {completed.returncode}.\n\n{logs[-8000:]}")
        run_dir = _select_run_dir(run_root, before_names)
        stats_path = run_dir / "stats.json"
        if not stats_path.exists():
            raise gr.Error(f"Missing stats.json at {stats_path}")
        payload = json.loads(stats_path.read_text(encoding="utf-8"))
        return run_dir, stats_path, payload, logs

    command_log: list[list[str]] = []
    if backend == "torch":
        run_root = ROOT_DIR / "runs" / "gradio_ui" / backend
        cmd = [sys.executable, str(SMOKE_TORCH_SCRIPT), *_build_common_args(run_root)]
        command_log.append(cmd)
        run_dir, stats_path, payload, logs = _run_and_collect(cmd, run_root)
        artifacts = payload.get("artifacts", {})
        edited_audio = artifacts.get("edited_wav")
        reference_audio = None
        payload_text = json.dumps(payload, indent=2, sort_keys=True)
        summary = _summary_for_payload(backend, run_dir, payload, cmd)
        return edited_audio, reference_audio, payload_text, str(stats_path), summary, logs[-16000:]

    mlx_run_root = ROOT_DIR / "runs" / "gradio_ui" / backend
    mlx_impl = "patched" if backend == "mlx_patched" else "native"

    if comparison_mode == "integrated":
        mlx_cmd = [
            sys.executable,
            str(SMOKE_MLX_SCRIPT),
            "--mlx-dtype",
            mlx_dtype,
            "--mlx-codec",
            mlx_codec,
            "--mlx-impl",
            mlx_impl,
            *_build_common_args(mlx_run_root),
        ]
        command_log.append(mlx_cmd)
        run_dir, stats_path, payload, logs = _run_and_collect(mlx_cmd, mlx_run_root)
        artifacts = payload.get("artifacts", {})
        edited_audio = artifacts.get("mlx_edited_wav")
        reference_audio = artifacts.get("torch_edited_wav")
        payload["comparison_mode"] = "integrated"
        stats_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        payload_text = json.dumps(payload, indent=2, sort_keys=True)
        summary = _summary_for_payload(backend, run_dir, payload, mlx_cmd)
        return edited_audio, reference_audio, payload_text, str(stats_path), summary, logs[-16000:]

    # Sequential mode: run reference torch and MLX separately to reduce MPS memory pressure.
    ref_run_root = ROOT_DIR / "runs" / "gradio_ui" / "reference_torch"
    torch_cmd = [sys.executable, str(SMOKE_TORCH_SCRIPT), *_build_common_args(ref_run_root)]
    command_log.append(torch_cmd)
    torch_run_dir, torch_stats_path, torch_payload, torch_logs = _run_and_collect(torch_cmd, ref_run_root)

    mlx_cmd = [
        sys.executable,
        str(SMOKE_MLX_SCRIPT),
        "--mlx-dtype",
        mlx_dtype,
        "--mlx-codec",
        mlx_codec,
        "--mlx-impl",
        mlx_impl,
        "--mlx-only",
        *_build_common_args(mlx_run_root),
    ]
    command_log.append(mlx_cmd)
    mlx_run_dir, mlx_stats_path, mlx_payload, mlx_logs = _run_and_collect(mlx_cmd, mlx_run_root)

    mlx_artifacts = mlx_payload.get("artifacts", {})
    torch_artifacts = torch_payload.get("artifacts", {})
    edited_audio = mlx_artifacts.get("mlx_edited_wav") or mlx_artifacts.get("edited_wav")
    reference_audio = torch_artifacts.get("edited_wav")

    merged_payload = dict(mlx_payload)
    merged_payload["comparison_mode"] = "sequential"
    merged_payload["reference_torch"] = {
        "run_dir": str(torch_run_dir),
        "stats_path": str(torch_stats_path),
        "elapsed_seconds": torch_payload.get("elapsed_seconds"),
        "artifacts": torch_artifacts,
        "edited_audio": torch_payload.get("edited_audio"),
    }
    merged_payload.setdefault("artifacts", {})
    merged_payload["artifacts"]["torch_reference_wav"] = reference_audio
    mlx_stats_path.write_text(json.dumps(merged_payload, indent=2, sort_keys=True), encoding="utf-8")

    logs = (
        "[torch reference]\n"
        f"{torch_logs}\n\n"
        "[mlx run]\n"
        f"{mlx_logs}"
    )
    payload_text = json.dumps(merged_payload, indent=2, sort_keys=True)
    summary = _summary_for_payload(backend, mlx_run_dir, merged_payload, command_log)
    return edited_audio, reference_audio, payload_text, str(mlx_stats_path), summary, logs[-16000:]


def build_demo() -> gr.Blocks:
    variation_keys = sorted(VARIATIONS.keys())
    with gr.Blocks(title="MelodyFlow MLX vs MPS Ear Test") as demo:
        gr.Markdown(
            "# MelodyFlow Edit A/B Harness\n"
            "Run the same edit settings across Torch baseline and MLX edit implementations."
        )

        with gr.Row():
            backend = gr.Dropdown(
                label="Backend",
                choices=BACKENDS,
                value="mlx_patched",
            )
            device = gr.Dropdown(
                label="Torch Device",
                choices=["auto", "mps", "cpu", "cuda"],
                value="auto",
            )
            mlx_dtype = gr.Dropdown(
                label="MLX Dtype",
                choices=["float32", "bfloat16", "float16"],
                value="float32",
            )
            mlx_codec = gr.Dropdown(
                label="MLX Codec",
                choices=MLX_CODEC_CHOICES,
                value="torch",
            )
            comparison_mode = gr.Dropdown(
                label="Comparison Mode",
                choices=COMPARISON_MODES,
                value="sequential",
            )

        input_audio = gr.Audio(
            label="Input Audio (optional; defaults to prompt.wav if empty)",
            sources=["upload"],
            type="filepath",
        )

        with gr.Row():
            model_name = gr.Textbox(label="Model", value=DEFAULT_MODEL)
            variation = gr.Dropdown(label="Variation", choices=variation_keys, value=DEFAULT_VARIATION)

        prompt_override = gr.Textbox(
            label="Prompt Override (optional)",
            placeholder="Leave empty to use variation prompt.",
            value="",
            lines=3,
        )
        src_prompt = gr.Textbox(label="Source Prompt", value="", lines=2)

        with gr.Accordion("Edit Parameters", open=True):
            with gr.Row():
                solver = gr.Dropdown(label="Solver", choices=["euler", "midpoint"], value="euler")
                steps = gr.Number(label="Steps", value=25, precision=0)
                target_flowstep = gr.Slider(label="Target Flowstep", minimum=0.01, maximum=1.0, value=0.12, step=0.01)
                seed = gr.Number(label="Seed", value=123, precision=0)

            enable_regularize = gr.Checkbox(label="Enable Regularization", value=True)
            with gr.Row():
                regularize_iters = gr.Number(label="Regularize Iters", value=2, precision=0)
                keep_last_k_iters = gr.Number(label="Keep Last K Iters", value=1, precision=0)
                lambda_kl = gr.Number(label="Lambda KL", value=0.2, precision=3)
                max_token_length = gr.Number(label="Max Token Length", value=750, precision=0)

        with gr.Accordion("Safety / IO", open=False):
            disable_auto_trim = gr.Checkbox(label="Disable Auto Trim", value=False)
            allow_non_finite = gr.Checkbox(label="Allow Non-finite Outputs", value=False)
            clamp_output = gr.Checkbox(label="Clamp Output to [-1, 1]", value=False)

        run_button = gr.Button("Run Edit", variant="primary")

        with gr.Row():
            edited_audio = gr.Audio(label="Edited Audio (selected backend)", type="filepath")
            reference_audio = gr.Audio(label="Reference Torch Audio (for MLX runs)", type="filepath")

        stats_json = gr.Code(label="Stats (JSON)", language="json")
        stats_file = gr.Textbox(label="Stats Path")
        summary = gr.Markdown()
        logs = gr.Textbox(label="Command Logs", lines=18, max_lines=24)

        run_button.click(
            fn=run_edit_job,
            inputs=[
                backend,
                input_audio,
                model_name,
                device,
                variation,
                prompt_override,
                src_prompt,
                solver,
                steps,
                target_flowstep,
                enable_regularize,
                regularize_iters,
                keep_last_k_iters,
                lambda_kl,
                max_token_length,
                seed,
                mlx_dtype,
                mlx_codec,
                comparison_mode,
                disable_auto_trim,
                allow_non_finite,
                clamp_output,
            ],
            outputs=[edited_audio, reference_audio, stats_json, stats_file, summary, logs],
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch MelodyFlow Gradio A/B UI.")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--inbrowser", action="store_true")
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    demo = build_demo()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=int(args.server_port),
        inbrowser=bool(args.inbrowser),
        share=bool(args.share),
        show_error=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
