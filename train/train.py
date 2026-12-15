"""Behavioural cloning trainer for esp32-drone-brain (Python 3.11, NumPy + PyTorch).

Trains two small ReLU MLPs (each <= 2 hidden layers of <= 64 units) from a 100 Hz CSV:
  1. Attitude estimator MLP: 10-frame 6-axis IMU window (60 inputs) -> [roll_rad, pitch_rad]
  2. Controller MLP: [err_roll, err_pitch, err_yaw_rate, gx, gy, gz] (6 inputs)
                     -> [cmd_roll, cmd_pitch, cmd_yaw]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.make_synthetic import CSV_COLUMNS

ATT_WINDOW = 10
IMU_COLS: tuple[str, ...] = (
    "ax_mps2",
    "ay_mps2",
    "az_mps2",
    "gx_rad_s",
    "gy_rad_s",
    "gz_rad_s",
)
ATT_TARGET_COLS: tuple[str, ...] = ("roll_rad", "pitch_rad")
CTRL_TARGET_COLS: tuple[str, ...] = ("cmd_roll", "cmd_pitch", "cmd_yaw")

ATT_HIDDEN_DIMS: tuple[int, int] = (48, 32)
CTRL_HIDDEN_DIMS: tuple[int, int] = (32, 32)


class SmallMLP(nn.Module):
    """Plain feed-forward ReLU MLP constrained to <= 2 hidden layers of <= 64 units."""

    def __init__(self, in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> None:
        super().__init__()
        if len(hidden_dims) == 0 or len(hidden_dims) > 2:
            raise ValueError(f"Expected 1 or 2 hidden layers, got {len(hidden_dims)}.")
        if any(h <= 0 or h > 64 for h in hidden_dims):
            raise ValueError(f"Hidden layer sizes must be in 1..64, got {hidden_dims}.")

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)
        self.in_dim = in_dim
        self.hidden_dims = tuple(hidden_dims)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def linear_layers(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]


def load_flight_csv(csv_path: str | Path) -> dict[str, np.ndarray]:
    """Load and validate a 100 Hz flight CSV into per-column float32 NumPy arrays."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = [col.strip() for col in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"CSV file {path} is empty.") from exc

    missing = [col for col in CSV_COLUMNS if col not in header]
    if missing:
        raise ValueError(f"CSV {path} is missing required columns: {missing}")

    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[0] <= ATT_WINDOW + 10:
        raise ValueError(
            f"CSV {path} has {raw.shape[0]} rows; need more than {ATT_WINDOW + 10}."
        )

    col_idx = {name: header.index(name) for name in CSV_COLUMNS}
    return {name: raw[:, idx] for name, idx in col_idx.items()}


def build_datasets(
    cols: dict[str, np.ndarray], window: int = ATT_WINDOW
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct aligned (att_x, att_y, ctrl_x, ctrl_y) arrays from CSV columns."""
    imu = np.stack([cols[c] for c in IMU_COLS], axis=1)  # (N, 6)
    n_total = imu.shape[0]
    n_win = n_total - window + 1

    # Sliding window (n_win, window * 6) ordered oldest -> newest frame
    windows = np.lib.stride_tricks.sliding_window_view(imu, (window, len(IMU_COLS)))
    att_x = windows[:, 0, :, :].reshape(n_win, window * len(IMU_COLS)).astype(np.float32)
    att_y = np.stack([cols[c][window - 1 :] for c in ATT_TARGET_COLS], axis=1).astype(
        np.float32
    )

    sl = slice(window - 1, None)
    err_roll = cols["sp_roll_rad"][sl] - cols["roll_rad"][sl]
    err_pitch = cols["sp_pitch_rad"][sl] - cols["pitch_rad"][sl]
    err_yaw_rate = cols["sp_yaw_rate_rad_s"][sl] - cols["gz_rad_s"][sl]

    ctrl_x = np.stack(
        [
            err_roll,
            err_pitch,
            err_yaw_rate,
            cols["gx_rad_s"][sl],
            cols["gy_rad_s"][sl],
            cols["gz_rad_s"][sl],
        ],
        axis=1,
    ).astype(np.float32)
    ctrl_y = np.stack([cols[c][sl] for c in CTRL_TARGET_COLS], axis=1).astype(np.float32)

    return att_x, att_y, ctrl_x, ctrl_y


def _fit_standardizer(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    inv_std = (1.0 / np.maximum(std, 1e-5)).astype(np.float32)
    return mean, inv_std


def _train_single_mlp(
    model: SmallMLP,
    x_train_norm: np.ndarray,
    y_train: np.ndarray,
    x_val_norm: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> tuple[float, float]:
    gen = torch.Generator().manual_seed(seed)
    ds = TensorDataset(
        torch.from_numpy(x_train_norm),
        torch.from_numpy(y_train),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(x_val_norm)).numpy()
    diff = val_pred - y_val
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    return rmse, mae


def train_models(
    csv_path: str | Path,
    out_path: str | Path = "data/models.pt",
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train attitude and controller MLPs from CSV, print validation errors, and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cols = load_flight_csv(csv_path)
    att_x, att_y, ctrl_x, ctrl_y = build_datasets(cols, window=ATT_WINDOW)

    # Chronological 80/20 split avoids leaking overlapping windows into validation
    n_samples = att_x.shape[0]
    split = int(0.8 * n_samples)
    if split < 32 or (n_samples - split) < 16:
        raise ValueError(f"Not enough samples ({n_samples}) for an 80/20 train/val split.")

    att_mean, att_inv_std = _fit_standardizer(att_x[:split])
    ctrl_mean, ctrl_inv_std = _fit_standardizer(ctrl_x[:split])

    att_x_train_n = (att_x[:split] - att_mean) * att_inv_std
    att_x_val_n = (att_x[split:] - att_mean) * att_inv_std
    ctrl_x_train_n = (ctrl_x[:split] - ctrl_mean) * ctrl_inv_std
    ctrl_x_val_n = (ctrl_x[split:] - ctrl_mean) * ctrl_inv_std

    att_model = SmallMLP(att_x.shape[1], ATT_HIDDEN_DIMS, att_y.shape[1])
    ctrl_model = SmallMLP(ctrl_x.shape[1], CTRL_HIDDEN_DIMS, ctrl_y.shape[1])

    att_rmse, att_mae = _train_single_mlp(
        att_model,
        att_x_train_n,
        att_y[:split],
        att_x_val_n,
        att_y[split:],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    ctrl_rmse, ctrl_mae = _train_single_mlp(
        ctrl_model,
        ctrl_x_train_n,
        ctrl_y[:split],
        ctrl_x_val_n,
        ctrl_y[split:],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed + 1,
    )

    print(
        f"[Attitude MLP {att_model.in_dim}->{ATT_HIDDEN_DIMS[0]}->{ATT_HIDDEN_DIMS[1]}->{att_model.out_dim}] "
        f"val RMSE: {att_rmse:.4f} rad ({math.degrees(att_rmse):.2f} deg), "
        f"val MAE: {att_mae:.4f} rad ({math.degrees(att_mae):.2f} deg)"
    )
    print(
        f"[Controller MLP {ctrl_model.in_dim}->{CTRL_HIDDEN_DIMS[0]}->{CTRL_HIDDEN_DIMS[1]}->{ctrl_model.out_dim}] "
        f"val RMSE: {ctrl_rmse:.4f}, val MAE: {ctrl_mae:.4f} (normalized [-1, 1] cmd)"
    )

    # Store a representative calibration subset from training split for post-training int8 quantisation
    cal_count = min(2048, split)
    cal_idx = np.linspace(0, split - 1, num=cal_count, dtype=np.int64)

    checkpoint: dict[str, Any] = {
        "att_window": ATT_WINDOW,
        "imu_channels": len(IMU_COLS),
        "att": {
            "in_dim": att_model.in_dim,
            "hidden_dims": ATT_HIDDEN_DIMS,
            "out_dim": att_model.out_dim,
            "state_dict": att_model.state_dict(),
            "in_mean": torch.from_numpy(att_mean),
            "in_inv_std": torch.from_numpy(att_inv_std),
            "cal_inputs": torch.from_numpy(att_x[cal_idx]),
            "val_rmse": att_rmse,
            "val_mae": att_mae,
        },
        "ctrl": {
            "in_dim": ctrl_model.in_dim,
            "hidden_dims": CTRL_HIDDEN_DIMS,
            "out_dim": ctrl_model.out_dim,
            "state_dict": ctrl_model.state_dict(),
            "in_mean": torch.from_numpy(ctrl_mean),
            "in_inv_std": torch.from_numpy(ctrl_inv_std),
            "cal_inputs": torch.from_numpy(ctrl_x[cal_idx]),
            "val_rmse": ctrl_rmse,
            "val_mae": ctrl_mae,
        },
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    print(f"Saved trained checkpoint to {out}")

    return {
        "checkpoint_path": out,
        "att_model": att_model,
        "ctrl_model": ctrl_model,
        "att_val_x": att_x[split:],
        "att_val_y": att_y[split:],
        "ctrl_val_x": ctrl_x[split:],
        "ctrl_val_y": ctrl_y[split:],
        "att_val_rmse": att_rmse,
        "att_val_mae": att_mae,
        "ctrl_val_rmse": ctrl_rmse,
        "ctrl_val_mae": ctrl_mae,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train attitude estimator and controller MLPs from a 100 Hz flight CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/synthetic_flight.csv"),
        help="Input 100 Hz flight CSV path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models.pt"),
        help="Output PyTorch checkpoint path (default: data/models.pt)",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=3e-3, help="Initial Adam learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_models(
        csv_path=args.csv,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
