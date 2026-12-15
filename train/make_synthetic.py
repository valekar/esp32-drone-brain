"""Generate synthetic 100 Hz flight data with a complementary-filter + PID teacher.

Simulates a small indoor craft subject to smooth pilot setpoints, IMU noise,
and random angular/linear tilt kicks, controlled closed-loop by:
  1. A complementary attitude filter (accelerometer + gyroscope -> roll, pitch)
  2. A 3-axis PID controller (attitude/yaw-rate error + gyro rates -> axis commands)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

GRAVITY_MPS2 = 9.80665

CSV_COLUMNS: tuple[str, ...] = (
    "t_s",
    "ax_mps2",
    "ay_mps2",
    "az_mps2",
    "gx_rad_s",
    "gy_rad_s",
    "gz_rad_s",
    "sp_roll_rad",
    "sp_pitch_rad",
    "sp_yaw_rate_rad_s",
    "roll_rad",
    "pitch_rad",
    "cmd_roll",
    "cmd_pitch",
    "cmd_yaw",
)


def generate_synthetic_csv(
    out_path: str | Path = "data/synthetic_flight.csv",
    seconds: float = 600.0,
    hz: float = 100.0,
    seed: int = 42,
) -> Path:
    """Simulate closed-loop flight with random tilt kicks and write a training CSV."""
    if seconds <= 0.0 or hz <= 0.0:
        raise ValueError("seconds and hz must both be positive.")

    rng = np.random.default_rng(seed)
    dt = 1.0 / hz
    n_steps = int(round(seconds * hz))
    if n_steps < 50:
        raise ValueError("Need at least 50 samples to form IMU windows.")

    data = np.zeros((n_steps, len(CSV_COLUMNS)), dtype=np.float32)

    # True rigid-body state (rad and rad/s)
    true_roll = 0.0
    true_pitch = 0.0
    rate_p = 0.0
    rate_q = 0.0
    rate_r = 0.0

    # Small constant gyro biases (rad/s)
    bias_gx = float(rng.normal(0.0, 0.008))
    bias_gy = float(rng.normal(0.0, 0.008))
    bias_gz = float(rng.normal(0.0, 0.006))

    # Smoothed pilot setpoints and targets
    sp_roll = 0.0
    sp_pitch = 0.0
    sp_yaw_rate = 0.0
    target_roll = 0.0
    target_pitch = 0.0
    target_yaw_rate = 0.0
    next_sp_change = 0

    # Transient lateral acceleration gusts (m/s^2)
    gust_ax = 0.0
    gust_ay = 0.0

    # Teacher complementary filter state (alpha = 0.88 at 100 Hz -> ~0.073 s tau)
    comp_alpha = 0.88
    est_roll = 0.0
    est_pitch = 0.0

    # Teacher PID gains and leaky integrators (anti-windup clamped)
    kp_tilt, ki_tilt, kd_tilt = 2.4, 0.25, 0.36
    kp_yaw, ki_yaw = 1.1, 0.15
    int_leak = 0.96
    i_roll = 0.0
    i_pitch = 0.0
    i_yaw = 0.0

    # Simple micro-airframe rotational dynamics constants
    ctrl_authority_tilt = 28.0  # rad/s^2 per unit command
    ctrl_authority_yaw = 14.0
    damping_tilt = 3.2
    damping_yaw = 2.5

    for k in range(n_steps):
        t_s = k * dt

        # Update pilot setpoint targets every 1.0 to 2.5 seconds
        if k >= next_sp_change:
            if rng.random() < 0.25:
                target_roll = 0.0
                target_pitch = 0.0
                target_yaw_rate = 0.0
            else:
                target_roll = float(rng.uniform(-0.35, 0.35))
                target_pitch = float(rng.uniform(-0.35, 0.35))
                target_yaw_rate = float(rng.uniform(-1.2, 1.2))
            next_sp_change = k + int(rng.integers(int(1.0 * hz), int(2.5 * hz) + 1))

        # First-order stick smoothing
        sp_blend = 1.0 - math.exp(-dt / 0.12)
        sp_roll += sp_blend * (target_roll - sp_roll)
        sp_pitch += sp_blend * (target_pitch - sp_pitch)
        sp_yaw_rate += sp_blend * (target_yaw_rate - sp_yaw_rate)

        # Random tilt kicks (~1.8 impulses per second on angular rates + linear gusts)
        if rng.random() < 1.8 * dt:
            rate_p += float(rng.normal(0.0, 1.1))
            rate_q += float(rng.normal(0.0, 1.1))
            rate_r += float(rng.normal(0.0, 0.7))
            gust_ax += float(rng.normal(0.0, 1.2))
            gust_ay += float(rng.normal(0.0, 1.2))

        gust_decay = math.exp(-dt / 0.06)
        gust_ax *= gust_decay
        gust_ay *= gust_decay

        # Simulated 6-axis IMU in body frame (+X forward, +Y left, +Z up)
        cos_theta = math.cos(true_pitch)
        ax = -GRAVITY_MPS2 * math.sin(true_pitch) + gust_ax + float(rng.normal(0.0, 0.22))
        ay = (
            GRAVITY_MPS2 * cos_theta * math.sin(true_roll)
            + gust_ay
            + float(rng.normal(0.0, 0.22))
        )
        az = (
            GRAVITY_MPS2 * cos_theta * math.cos(true_roll)
            + float(rng.normal(0.0, 0.25))
        )

        gx = rate_p + bias_gx + float(rng.normal(0.0, 0.02))
        gy = rate_q + bias_gy + float(rng.normal(0.0, 0.02))
        gz = rate_r + bias_gz + float(rng.normal(0.0, 0.02))

        # Teacher 1: Complementary attitude filter
        acc_roll = math.atan2(ay, az)
        acc_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
        if k == 0:
            est_roll = acc_roll
            est_pitch = acc_pitch
        else:
            est_roll = comp_alpha * (est_roll + gx * dt) + (1.0 - comp_alpha) * acc_roll
            est_pitch = comp_alpha * (est_pitch + gy * dt) + (1.0 - comp_alpha) * acc_pitch

        # Teacher 2: 3-axis PID controller
        err_roll = sp_roll - est_roll
        err_pitch = sp_pitch - est_pitch
        err_yaw_rate = sp_yaw_rate - gz

        i_roll = max(-0.25, min(0.25, int_leak * i_roll + err_roll * dt))
        i_pitch = max(-0.25, min(0.25, int_leak * i_pitch + err_pitch * dt))
        i_yaw = max(-0.25, min(0.25, int_leak * i_yaw + err_yaw_rate * dt))

        cmd_roll = max(-1.0, min(1.0, kp_tilt * err_roll + ki_tilt * i_roll - kd_tilt * gx))
        cmd_pitch = max(-1.0, min(1.0, kp_tilt * err_pitch + ki_tilt * i_pitch - kd_tilt * gy))
        cmd_yaw = max(-1.0, min(1.0, kp_yaw * err_yaw_rate + ki_yaw * i_yaw))

        data[k] = (
            t_s,
            ax,
            ay,
            az,
            gx,
            gy,
            gz,
            sp_roll,
            sp_pitch,
            sp_yaw_rate,
            est_roll,
            est_pitch,
            cmd_roll,
            cmd_pitch,
            cmd_yaw,
        )

        # Integrate rigid-body plant forward one 100 Hz step
        acc_p = ctrl_authority_tilt * cmd_roll - damping_tilt * rate_p
        acc_q = ctrl_authority_tilt * cmd_pitch - damping_tilt * rate_q
        acc_r = ctrl_authority_yaw * cmd_yaw - damping_yaw * rate_r

        rate_p += acc_p * dt
        rate_q += acc_q * dt
        rate_r += acc_r * dt

        true_roll = max(-1.2, min(1.2, true_roll + rate_p * dt))
        true_pitch = max(-1.2, min(1.2, true_pitch + rate_q * dt))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(CSV_COLUMNS)
    np.savetxt(out, data, delimiter=",", header=header, comments="", fmt="%.6f")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 100 Hz flight CSV from a complementary-filter + PID teacher."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/synthetic_flight.csv"),
        help="Output CSV file path (default: data/synthetic_flight.csv)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=600.0,
        help="Flight duration in seconds at 100 Hz (default: 600.0 = 10 min)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out = generate_synthetic_csv(out_path=args.out, seconds=args.seconds, seed=args.seed)
    n_rows = int(round(args.seconds * 100.0))
    print(f"Wrote {n_rows} rows ({args.seconds:.1f} s at 100 Hz) to {out}")


if __name__ == "__main__":
    main()
