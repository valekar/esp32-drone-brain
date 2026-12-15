"""Post-training symmetric int8 quantisation and C header exporter.

Reads a trained PyTorch checkpoint from train/train.py, calibrates per-layer
int8 activation scales and per-output-channel int8 weight scales, and writes
plain C arrays + scales + byte size macros to firmware/main/model_weights.h.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.train import SmallMLP


def _round_away_from_zero(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return np.where(
        x32 >= np.float32(0.0),
        np.floor(x32 + np.float32(0.5)),
        -np.floor(-x32 + np.float32(0.5)),
    )


def quantize_i8(val: np.ndarray, scale: float | np.floating[Any]) -> np.ndarray:
    """Quantise float32 values to symmetric int8 [-127, 127] matching C nn_quantize_i8."""
    s = np.float32(scale)
    q = _round_away_from_zero(np.asarray(val, dtype=np.float32) / s).astype(np.int64)
    return np.clip(q, -127, 127).astype(np.int8)


@dataclass
class Int8Layer:
    in_dim: int
    out_dim: int
    weights_q: np.ndarray  # int8, shape (out_dim, in_dim)
    bias_q: np.ndarray  # int32, shape (out_dim,)
    eff_scale: np.ndarray  # float32, shape (out_dim,) == in_act_scale * row_weight_scale
    out_act_scale: np.float32  # float32 (used when apply_relu=True; 0.0 on output layer)
    apply_relu: bool


@dataclass
class Int8MLP:
    name: str
    in_dim: int
    hidden_dims: tuple[int, ...]
    out_dim: int
    in_mean: np.ndarray  # float32, shape (in_dim,)
    in_inv_std: np.ndarray  # float32, shape (in_dim,)
    in_scale: np.float32  # float32
    layers: list[Int8Layer]

    def forward(self, x_raw: np.ndarray) -> np.ndarray:
        """Execute the exact int8*int8->int32 forward pass used by firmware/main/nn.c."""
        x = np.asarray(x_raw, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x.reshape(1, -1)

        x_norm = (x - self.in_mean) * self.in_inv_std
        act_q = quantize_i8(x_norm, self.in_scale)  # (B, in_dim), int8

        out_f = np.zeros((x.shape[0], self.out_dim), dtype=np.float32)
        for layer in self.layers:
            # Pure int32 matrix-vector accumulation: acc = bias_q + act_q @ weights_q.T
            acc = act_q.astype(np.int32) @ layer.weights_q.astype(np.int32).T
            acc = acc + layer.bias_q.astype(np.int32)
            real_y = acc.astype(np.float32) * layer.eff_scale  # float32

            if layer.apply_relu:
                real_y = np.maximum(real_y, np.float32(0.0))
                act_q = quantize_i8(real_y, layer.out_act_scale)
            else:
                out_f = real_y.astype(np.float32)

        return out_f[0] if single else out_f

    def total_bytes(self) -> int:
        """Return total C constant storage in bytes (weights + biases + scales + norm)."""
        # in_mean (float32) + in_inv_std (float32) + in_scale (float32)
        n_bytes = self.in_dim * 4 + self.in_dim * 4 + 4
        for layer in self.layers:
            n_bytes += int(layer.weights_q.size) * 1  # int8_t weights
            n_bytes += int(layer.bias_q.size) * 4  # int32_t biases
            n_bytes += int(layer.eff_scale.size) * 4  # float eff_scale
            if layer.apply_relu:
                n_bytes += 4  # float out_act_scale
        return n_bytes


def quantize_mlp_entry(name: str, entry: dict[str, Any]) -> tuple[SmallMLP, Int8MLP]:
    """Reconstruct float SmallMLP from checkpoint entry and calibrate an Int8MLP."""
    in_dim = int(entry["in_dim"])
    hidden_dims = tuple(int(h) for h in entry["hidden_dims"])
    out_dim = int(entry["out_dim"])

    float_model = SmallMLP(in_dim, hidden_dims, out_dim)
    float_model.load_state_dict(entry["state_dict"])
    float_model.eval()

    in_mean = np.asarray(entry["in_mean"], dtype=np.float32)
    in_inv_std = np.asarray(entry["in_inv_std"], dtype=np.float32)
    cal_x = np.asarray(entry["cal_inputs"], dtype=np.float32)

    cal_norm = (cal_x - in_mean) * in_inv_std
    in_max = max(float(np.max(np.abs(cal_norm))), 1e-6)
    in_scale = np.float32(in_max / 127.0)

    act_q = quantize_i8(cal_norm, in_scale)
    prev_scale = in_scale

    linears = float_model.linear_layers()
    q_layers: list[Int8Layer] = []

    for idx, lin in enumerate(linears):
        is_last = idx == (len(linears) - 1)
        w = lin.weight.detach().cpu().numpy().astype(np.float32)  # (out, in)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)  # (out,)

        row_max = np.maximum(np.max(np.abs(w), axis=1), np.float32(1e-6))
        w_scale = (row_max / np.float32(127.0)).astype(np.float32)
        w_q = np.stack(
            [quantize_i8(w[r], w_scale[r]) for r in range(w.shape[0])],
            axis=0,
        )

        eff_scale = (np.float32(prev_scale) * w_scale).astype(np.float32)
        b_q_i64 = _round_away_from_zero(b / eff_scale).astype(np.int64)
        b_q = np.clip(b_q_i64, -(2**30), 2**30).astype(np.int32)

        acc = act_q.astype(np.int32) @ w_q.astype(np.int32).T + b_q.astype(np.int32)
        real_y = acc.astype(np.float32) * eff_scale

        if not is_last:
            real_y = np.maximum(real_y, np.float32(0.0))
            out_max = max(float(np.max(real_y)), 1e-6)
            out_act_scale = np.float32(out_max / 127.0)
            act_q = quantize_i8(real_y, out_act_scale)
            prev_scale = out_act_scale
            apply_relu = True
        else:
            out_act_scale = np.float32(0.0)
            apply_relu = False

        q_layers.append(
            Int8Layer(
                in_dim=w.shape[1],
                out_dim=w.shape[0],
                weights_q=w_q,
                bias_q=b_q,
                eff_scale=eff_scale,
                out_act_scale=out_act_scale,
                apply_relu=apply_relu,
            )
        )

    q_mlp = Int8MLP(
        name=name,
        in_dim=in_dim,
        hidden_dims=hidden_dims,
        out_dim=out_dim,
        in_mean=in_mean,
        in_inv_std=in_inv_std,
        in_scale=in_scale,
        layers=q_layers,
    )
    return float_model, q_mlp


def _fmt_i8_array(c_name: str, arr: np.ndarray, per_line: int = 16) -> str:
    flat = arr.reshape(-1).astype(int).tolist()
    lines = [f"static const int8_t {c_name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(v) for v in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_i32_array(c_name: str, arr: np.ndarray, per_line: int = 12) -> str:
    flat = arr.reshape(-1).astype(int).tolist()
    lines = [f"static const int32_t {c_name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(v) for v in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_f32_array(c_name: str, arr: np.ndarray, per_line: int = 6) -> str:
    flat = arr.reshape(-1).astype(np.float32).tolist()
    lines = [f"static const float {c_name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _emit_mlp_c_block(prefix: str, q_mlp: Int8MLP) -> str:
    parts = [
        f"/* --- {prefix.upper()} MLP ({q_mlp.in_dim} -> "
        + " -> ".join(str(h) for h in q_mlp.hidden_dims)
        + f" -> {q_mlp.out_dim}), {q_mlp.total_bytes()} bytes --- */",
        _fmt_f32_array(f"{prefix}_in_mean", q_mlp.in_mean),
        _fmt_f32_array(f"{prefix}_in_inv_std", q_mlp.in_inv_std),
        f"static const float {prefix}_in_scale = {float(q_mlp.in_scale):.8e}f;",
    ]
    for idx, layer in enumerate(q_layers := q_mlp.layers):
        parts.append(_fmt_i8_array(f"{prefix}_w{idx}", layer.weights_q))
        parts.append(_fmt_i32_array(f"{prefix}_b{idx}", layer.bias_q))
        parts.append(_fmt_f32_array(f"{prefix}_s{idx}", layer.eff_scale))
        if idx < len(q_layers) - 1:
            parts.append(
                f"static const float {prefix}_act{idx}_scale = {float(layer.out_act_scale):.8e}f;"
            )
    return "\n\n".join(parts)


def export_int8_header(
    checkpoint_path: str | Path = "data/models.pt",
    out_header_path: str | Path = "firmware/main/model_weights.h",
) -> dict[str, Any]:
    """Quantise both MLPs in checkpoint to int8 and write firmware/main/model_weights.h."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu")
    att_float, att_q = quantize_mlp_entry("att", ckpt["att"])
    ctrl_float, ctrl_q = quantize_mlp_entry("ctrl", ckpt["ctrl"])

    if len(att_q.hidden_dims) != 2 or len(ctrl_q.hidden_dims) != 2:
        raise ValueError("firmware/main/nn.c expects 2 hidden layers per MLP.")

    att_bytes = att_q.total_bytes()
    ctrl_bytes = ctrl_q.total_bytes()
    total_bytes = att_bytes + ctrl_bytes

    max_dim = max(
        att_q.in_dim,
        *att_q.hidden_dims,
        att_q.out_dim,
        ctrl_q.in_dim,
        *ctrl_q.hidden_dims,
        ctrl_q.out_dim,
    )

    header_text = "\n".join(
        [
            "/* Auto-generated by train/export.py. Do not edit by hand. */",
            "#ifndef MODEL_WEIGHTS_H_",
            "#define MODEL_WEIGHTS_H_",
            "",
            "#include <stdint.h>",
            "",
            f"#define ATT_WINDOW {int(ckpt['att_window'])}",
            f"#define ATT_IMU_CHANNELS {int(ckpt['imu_channels'])}",
            f"#define ATT_IN_DIM {att_q.in_dim}",
            f"#define ATT_H0_DIM {att_q.hidden_dims[0]}",
            f"#define ATT_H1_DIM {att_q.hidden_dims[1]}",
            f"#define ATT_OUT_DIM {att_q.out_dim}",
            "",
            f"#define CTRL_IN_DIM {ctrl_q.in_dim}",
            f"#define CTRL_H0_DIM {ctrl_q.hidden_dims[0]}",
            f"#define CTRL_H1_DIM {ctrl_q.hidden_dims[1]}",
            f"#define CTRL_OUT_DIM {ctrl_q.out_dim}",
            "",
            f"#define NN_MAX_LAYER_DIM {max_dim}",
            f"#define ATT_MODEL_BYTES {att_bytes}u",
            f"#define CTRL_MODEL_BYTES {ctrl_bytes}u",
            f"#define MODEL_TOTAL_BYTES {total_bytes}u",
            "",
            _emit_mlp_c_block("att", att_q),
            "",
            _emit_mlp_c_block("ctrl", ctrl_q),
            "",
            "#endif /* MODEL_WEIGHTS_H_ */",
            "",
        ]
    )

    out_path = Path(out_header_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header_text, encoding="utf-8")
    file_bytes = out_path.stat().st_size

    print(
        f"Exported int8 weights to {out_path}: "
        f"MODEL_TOTAL_BYTES={total_bytes} B (att={att_bytes} B, ctrl={ctrl_bytes} B), "
        f"header file={file_bytes} B"
    )

    return {
        "header_path": out_path,
        "header_file_bytes": file_bytes,
        "total_bytes": total_bytes,
        "att_bytes": att_bytes,
        "ctrl_bytes": ctrl_bytes,
        "att_float": att_float,
        "ctrl_float": ctrl_float,
        "att_int8": att_q,
        "ctrl_int8": ctrl_q,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantise trained models to int8 and write firmware/main/model_weights.h."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/models.pt"),
        help="Trained PyTorch checkpoint path (default: data/models.pt)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("firmware/main/model_weights.h"),
        help="Output C header path (default: firmware/main/model_weights.h)",
    )
    args = parser.parse_args()

    export_int8_header(checkpoint_path=args.checkpoint, out_header_path=args.out)


if __name__ == "__main__":
    main()
