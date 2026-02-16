#!/usr/bin/env python3
"""MLX FlowModel forward parity smoke using exported Torch fixture tensors."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from omegaconf import OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
MELODYFLOW_DIR = ROOT_DIR / "melodyflow"
if str(MELODYFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(MELODYFLOW_DIR))

from audiocraft.models.loaders import load_lm_model_ckpt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare MLX FlowModel forward against torch fixture outputs."
    )
    parser.add_argument("--model", default="facebook/melodyflow-t24-30secs")
    parser.add_argument(
        "--fixture",
        default=None,
        help="Path to fixture.npz from export_torch_edit_fixture.py. Defaults to latest run.",
    )
    parser.add_argument("--dtype", default="float32", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--out", default="runs/mlx_flow_step_parity")
    return parser.parse_args()


def latest_fixture_path() -> Path:
    root = ROOT_DIR / "runs" / "torch_edit_fixture"
    if not root.exists():
        raise FileNotFoundError(f"No fixture root found: {root}")
    runs = [p for p in root.iterdir() if p.is_dir()]
    if not runs:
        raise FileNotFoundError(f"No fixture runs under: {root}")
    latest = sorted(runs)[-1]
    fixture = latest / "fixture.npz"
    if not fixture.exists():
        raise FileNotFoundError(f"Missing fixture file: {fixture}")
    return fixture


def compare_arrays(ref: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    diff = ref.astype(np.float64) - test.astype(np.float64)
    return {
        "shape_ref": list(ref.shape),
        "shape_test": list(test.shape),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(math.sqrt(np.mean(diff**2))),
        "max_abs_diff": float(np.max(np.abs(diff))),
    }


def _mx_dtype(name: str):
    return getattr(mx, name)


def load_stats_near_fixture(fixture_path: Path) -> dict[str, Any]:
    stats_path = fixture_path.parent / "stats.json"
    if not stats_path.exists():
        return {}
    with stats_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def linear(x: mx.array, w_out_in: mx.array, b: mx.array | None = None) -> mx.array:
    y = x @ mx.transpose(w_out_in, (1, 0))
    if b is not None:
        y = y + b
    return y


def layer_norm(x: mx.array, gamma: mx.array, beta: mx.array, eps: float = 1e-5) -> mx.array:
    return mx.fast.layer_norm(x, gamma, beta, eps)


def rotate_half(x: mx.array) -> mx.array:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    stacked = mx.stack((-x2, x1), axis=-1)
    return stacked.reshape(x.shape)


def apply_rope(q: mx.array, k: mx.array, frequencies: mx.array) -> tuple[mx.array, mx.array]:
    # q,k: [B, H, T, D], frequencies: [D/2]
    t = q.shape[2]
    idx = mx.arange(t, dtype=mx.float32)
    angles = idx[:, None] * frequencies[None, :]
    cos = mx.cos(angles)
    sin = mx.sin(angles)
    cos = mx.repeat(cos, 2, axis=-1)[None, None, :, :]
    sin = mx.repeat(sin, 2, axis=-1)[None, None, :, :]
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot


@dataclass
class MlxAttention:
    in_proj_weight: mx.array  # [3D, D]
    out_proj_weight: mx.array  # [D, D]
    num_heads: int
    add_zero_attn: bool
    rope_frequencies: mx.array | None = None

    def _project_self(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        proj = linear(x, self.in_proj_weight)
        q, k, v = mx.split(proj, 3, axis=-1)
        return q, k, v

    def _project_cross(self, q_in: mx.array, kv_in: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        d = self.in_proj_weight.shape[1]
        wq = self.in_proj_weight[:d, :]
        wk = self.in_proj_weight[d : 2 * d, :]
        wv = self.in_proj_weight[2 * d :, :]
        q = linear(q_in, wq)
        k = linear(kv_in, wk)
        v = linear(kv_in, wv)
        return q, k, v

    def _reshape_heads(self, x: mx.array) -> mx.array:
        b, t, d = x.shape
        hd = d // self.num_heads
        x = x.reshape(b, t, self.num_heads, hd)
        return mx.transpose(x, (0, 2, 1, 3))

    def _merge_heads(self, x: mx.array) -> mx.array:
        b, h, t, d = x.shape
        return mx.transpose(x, (0, 2, 1, 3)).reshape(b, t, h * d)

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
        *,
        attn_mask: mx.array | None = None,
        use_rope: bool = False,
        is_cross: bool = False,
    ) -> mx.array:
        if is_cross:
            q, k, v = self._project_cross(query, key)
        else:
            q, k, v = self._project_self(query)

        q = self._reshape_heads(q)
        k = self._reshape_heads(k)
        v = self._reshape_heads(v)

        if use_rope and self.rope_frequencies is not None:
            q, k = apply_rope(q, k, self.rope_frequencies)

        if self.add_zero_attn:
            zero_k = mx.zeros((k.shape[0], k.shape[1], 1, k.shape[3]), dtype=k.dtype)
            zero_v = mx.zeros((v.shape[0], v.shape[1], 1, v.shape[3]), dtype=v.dtype)
            k = mx.concatenate([zero_k, k], axis=2)
            v = mx.concatenate([zero_v, v], axis=2)
            if attn_mask is not None:
                zero_col = mx.zeros(
                    (attn_mask.shape[0], attn_mask.shape[1], attn_mask.shape[2], 1), dtype=attn_mask.dtype
                )
                attn_mask = mx.concatenate([zero_col, attn_mask], axis=-1)

        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        scores = (q @ mx.transpose(k, (0, 1, 3, 2))) * scale
        if attn_mask is not None:
            if attn_mask.shape[0] == 1 and scores.shape[0] > 1:
                attn_mask = mx.repeat(attn_mask, scores.shape[0], axis=0)
            scores = scores + attn_mask.astype(scores.dtype)
        probs = mx.softmax(scores, axis=-1)
        out = probs @ v
        out = self._merge_heads(out)
        return linear(out, self.out_proj_weight)


@dataclass
class MlxFlowLayer:
    norm1_w: mx.array
    norm1_b: mx.array
    norm_cross_w: mx.array
    norm_cross_b: mx.array
    norm2_w: mx.array
    norm2_b: mx.array
    self_attn: MlxAttention
    cross_attn: MlxAttention
    ff1_w: mx.array
    ff2_w: mx.array

    def __call__(
        self,
        x: mx.array,
        *,
        cross_src: mx.array,
        cross_mask: mx.array | None,
        timestep_embedding: mx.array | None,
    ) -> mx.array:
        xn = layer_norm(x, self.norm1_w, self.norm1_b)
        if timestep_embedding is not None:
            xn = xn + timestep_embedding
        x = x + self.self_attn(xn, xn, xn, use_rope=True, is_cross=False)

        xn = layer_norm(x, self.norm_cross_w, self.norm_cross_b)
        if timestep_embedding is not None:
            xn = xn + timestep_embedding
        x = x + self.cross_attn(
            xn,
            cross_src,
            cross_src,
            attn_mask=cross_mask,
            use_rope=False,
            is_cross=True,
        )

        xn = layer_norm(x, self.norm2_w, self.norm2_b)
        ff = linear(nn_gelu(linear(xn, self.ff1_w)), self.ff2_w)
        x = x + ff
        return x


def nn_gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


@dataclass
class MlxFlowModel:
    in_proj_w: mx.array
    out_proj_w: mx.array
    out_norm_w: mx.array
    out_norm_b: mx.array
    t_mlp0_w: mx.array
    t_mlp2_w: mx.array
    t_freq_dim: int
    layers: list[MlxFlowLayer]
    skip_projections: list[mx.array]
    skip_connections: bool

    def timestep_embedding(self, t: mx.array) -> mx.array:
        # t: [B, 1] or [B]
        if t.ndim == 1:
            t = t[:, None]
        dim = self.t_freq_dim
        half = dim // 2
        freqs = mx.exp(
            -math.log(10000.0)
            * mx.arange(start=0, stop=half, dtype=mx.float32)
            / float(half)
        )
        args = t.astype(mx.float32)[:, :, None] * freqs[None, None, :]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        if dim % 2:
            emb = mx.concatenate([emb, mx.zeros_like(emb[:, :, :1])], axis=-1)
        return emb

    def timestep_embedder(self, t: mx.array) -> mx.array:
        x = self.timestep_embedding(t)
        x = linear(x, self.t_mlp0_w)
        x = nn_silu(x)
        x = linear(x, self.t_mlp2_w)
        return x

    def forward(
        self,
        z: mx.array,  # [B, K, T]
        t: mx.array,  # [B, 1]
        condition_src: mx.array,  # [B, S, D]
        condition_mask_log: mx.array | None,  # [B, 1, 1, S]
    ) -> mx.array:
        denom = mx.sqrt(mx.power(t[..., None], 2) + mx.power(1.0 - t[..., None], 2))
        x = z / denom
        x = mx.transpose(x, (0, 2, 1))
        x = linear(x, self.in_proj_w)

        t_emb = self.timestep_embedder(t)

        states: list[mx.array] = []
        n_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            if self.skip_connections and idx > n_layers / 2:
                skip = states.pop()
                x = mx.concatenate([x, skip], axis=-1)
                proj = self.skip_projections[idx % len(self.skip_projections)]
                x = linear(x, proj)
            x = layer(
                x,
                cross_src=condition_src,
                cross_mask=condition_mask_log,
                timestep_embedding=t_emb,
            )
            if self.skip_connections and idx < n_layers / 2 - 1:
                states.append(x)

        x = layer_norm(x, self.out_norm_w, self.out_norm_b)
        x = linear(x, self.out_proj_w)
        x = mx.transpose(x, (0, 2, 1)) * math.sqrt(2.0)
        return x


def nn_silu(x: mx.array) -> mx.array:
    return x * (1.0 / (1.0 + mx.exp(-x)))


def state_np(state_dict: dict[str, Any], key: str, dtype) -> mx.array:
    t = state_dict[key].detach().cpu().numpy().astype(np.float32, copy=False)
    arr = mx.array(t)
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    return arr


def build_mlx_flow_from_state(state_dict: dict[str, Any], cfg: Any, dtype) -> MlxFlowModel:
    # infer number of layers from keys
    layer_indices = []
    for k in state_dict.keys():
        if k.startswith("transformer.layers.") and ".self_attn.in_proj_weight" in k:
            idx = int(k.split(".")[2])
            layer_indices.append(idx)
    n_layers = max(layer_indices) + 1

    layers: list[MlxFlowLayer] = []
    for i in range(n_layers):
        prefix = f"transformer.layers.{i}"
        layers.append(
            MlxFlowLayer(
                norm1_w=state_np(state_dict, f"{prefix}.norm1.weight", dtype),
                norm1_b=state_np(state_dict, f"{prefix}.norm1.bias", dtype),
                norm_cross_w=state_np(state_dict, f"{prefix}.norm_cross.weight", dtype),
                norm_cross_b=state_np(state_dict, f"{prefix}.norm_cross.bias", dtype),
                norm2_w=state_np(state_dict, f"{prefix}.norm2.weight", dtype),
                norm2_b=state_np(state_dict, f"{prefix}.norm2.bias", dtype),
                self_attn=MlxAttention(
                    in_proj_weight=state_np(state_dict, f"{prefix}.self_attn.in_proj_weight", dtype),
                    out_proj_weight=state_np(state_dict, f"{prefix}.self_attn.out_proj.weight", dtype),
                    num_heads=int(cfg.transformer_lm.num_heads),
                    add_zero_attn=True,
                    rope_frequencies=state_np(state_dict, f"{prefix}.self_attn.rope.frequencies", dtype),
                ),
                cross_attn=MlxAttention(
                    in_proj_weight=state_np(state_dict, f"{prefix}.cross_attention.in_proj_weight", dtype),
                    out_proj_weight=state_np(state_dict, f"{prefix}.cross_attention.out_proj.weight", dtype),
                    num_heads=int(cfg.transformer_lm.num_heads),
                    add_zero_attn=True,
                    rope_frequencies=None,
                ),
                ff1_w=state_np(state_dict, f"{prefix}.linear1.weight", dtype),
                ff2_w=state_np(state_dict, f"{prefix}.linear2.weight", dtype),
            )
        )

    skip_projections: list[mx.array] = []
    i = 0
    while f"transformer.skip_projections.{i}.weight" in state_dict:
        skip_projections.append(state_np(state_dict, f"transformer.skip_projections.{i}.weight", dtype))
        i += 1

    return MlxFlowModel(
        in_proj_w=state_np(state_dict, "in_proj.weight", dtype),
        out_proj_w=state_np(state_dict, "out_proj.weight", dtype),
        out_norm_w=state_np(state_dict, "out_norm.weight", dtype),
        out_norm_b=state_np(state_dict, "out_norm.bias", dtype),
        t_mlp0_w=state_np(state_dict, "timestep_embedder.mlp.0.weight", dtype),
        t_mlp2_w=state_np(state_dict, "timestep_embedder.mlp.2.weight", dtype),
        t_freq_dim=256,
        layers=layers,
        skip_projections=skip_projections,
        skip_connections=bool(cfg.transformer_lm.get("skip_connections", False)),
    )


def main() -> int:
    args = parse_args()
    fixture_path = Path(args.fixture).expanduser().resolve() if args.fixture else latest_fixture_path()
    if not fixture_path.exists():
        raise FileNotFoundError(f"Fixture not found: {fixture_path}")

    fixture = np.load(str(fixture_path), allow_pickle=False)
    fixture_stats = load_stats_near_fixture(fixture_path)
    dtype = _mx_dtype(args.dtype)

    print(f"[info] loading flow checkpoint state for {args.model}")
    pkg = load_lm_model_ckpt(args.model)
    cfg = OmegaConf.create(pkg["xp.cfg"])
    state_dict = pkg["best_state"]

    print("[info] building MLX flow model from torch state")
    model = build_mlx_flow_from_state(state_dict, cfg, dtype=dtype)

    z_cond = mx.array(fixture["z_cond"].astype(np.float32))
    t_cond = mx.array(fixture["t_cond"].astype(np.float32))
    cond_src_cond = mx.array(fixture["cond_src_cond"].astype(np.float32))
    cond_mask_log_cond = mx.array(fixture["cond_mask_log_cond"].astype(np.float32))
    ref_cond = fixture["pred_velocity_cond"].astype(np.float32)

    z_cfg = mx.array(fixture["z_cfg"].astype(np.float32))
    t_cfg = mx.array(fixture["t_cfg"].astype(np.float32))
    cond_src_all = mx.array(fixture["cond_src_all"].astype(np.float32))
    cond_mask_log_cfg = mx.array(fixture["cond_mask_log_cfg"].astype(np.float32))
    ref_cfg = fixture["pred_velocity_cfg"].astype(np.float32)

    t0 = time.time()
    out_cond = model.forward(z_cond, t_cond, cond_src_cond, cond_mask_log_cond)
    out_cfg = model.forward(z_cfg, t_cfg, cond_src_all, cond_mask_log_cfg)
    mx.eval(out_cond, out_cfg)
    elapsed = time.time() - t0

    out_cond_np = np.array(out_cond)
    out_cfg_np = np.array(out_cfg)

    # Derived CFG and one-step Euler update parity.
    cfg_coef = float(fixture_stats.get("cfg_coef", 4.0))
    bsz = int(z_cond.shape[0])
    ml_guided = (1.0 + cfg_coef) * out_cfg_np[:bsz] - cfg_coef * out_cfg_np[bsz : 2 * bsz]
    ref_guided = fixture["guided_velocity"].astype(np.float32)

    schedule = fixture["schedule"].astype(np.float32)
    current_t = float(np.array(fixture["t_cond"])[0, 0])
    idx = int(np.argmin(np.abs(schedule - current_t)))
    if idx >= len(schedule) - 1:
        raise RuntimeError("Unable to infer delta_t from schedule for current timestep.")
    delta_t = float(schedule[idx + 1] - schedule[idx])

    z_cond_np = fixture["z_cond"].astype(np.float32)
    ref_z_next = z_cond_np + ref_guided * delta_t
    ml_z_next = z_cond_np + ml_guided * delta_t

    run_dir = (Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        run_dir / "outputs.npz",
        out_cond=out_cond_np,
        out_cfg=out_cfg_np,
    )

    summary = {
        "model": args.model,
        "fixture": str(fixture_path),
        "dtype": args.dtype,
        "elapsed_seconds": float(elapsed),
        "parity": {
            "cond": compare_arrays(ref_cond, out_cond_np),
            "cfg": compare_arrays(ref_cfg, out_cfg_np),
            "guided_velocity": compare_arrays(ref_guided, ml_guided),
            "z_next_euler": compare_arrays(ref_z_next, ml_z_next),
        },
        "integration": {
            "cfg_coef": cfg_coef,
            "current_t": current_t,
            "schedule_index": idx,
            "delta_t": delta_t,
        },
        "shapes": {
            "z_cond": list(z_cond.shape),
            "t_cond": list(t_cond.shape),
            "cond_src_cond": list(cond_src_cond.shape),
            "z_cfg": list(z_cfg.shape),
            "cond_src_all": list(cond_src_all.shape),
        },
        "artifacts": {
            "outputs_npz": str((run_dir / "outputs.npz").resolve()),
        },
    }
    with (run_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(f"[ok] wrote {run_dir / 'stats.json'}")
    print(
        "[result] cond mae={c_mae:.6g} max={c_max:.6g} | cfg mae={g_mae:.6g} max={g_max:.6g} | guided mae={v_mae:.6g} max={v_max:.6g} | z_next mae={z_mae:.6g} max={z_max:.6g}".format(
            c_mae=summary["parity"]["cond"]["mae"],
            c_max=summary["parity"]["cond"]["max_abs_diff"],
            g_mae=summary["parity"]["cfg"]["mae"],
            g_max=summary["parity"]["cfg"]["max_abs_diff"],
            v_mae=summary["parity"]["guided_velocity"]["mae"],
            v_max=summary["parity"]["guided_velocity"]["max_abs_diff"],
            z_mae=summary["parity"]["z_next_euler"]["mae"],
            z_max=summary["parity"]["z_next_euler"]["max_abs_diff"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
