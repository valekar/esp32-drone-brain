# esp32-drone-brain

> **UNTESTED starter code, use at your own risk.**
> This repository has NOT been flight-tested on real hardware, and the ESP-IDF firmware skeleton has NOT been compiled with ESP-IDF here. Only the synthetic data generator, laptop training pipeline, and `int8` export tests have been run. Keep propellers off during all bench testing.

Made for the Rover Wing video.

A small, honest starter repository showing how to clone an existing flight controller's attitude filter and PID loop into two tiny `int8` neural networks that run at 100 Hz on an ESP32-S3.

## What It Does in 4 Steps

1. **Log 10 minutes of flight data (`100 Hz` CSV):** Record 6-axis IMU readings, pilot setpoints, your current filter's roll/pitch estimate, and your current controller's 3-axis commands into a CSV (see [`logger/README.md`](logger/README.md)), or start with synthetic flight logs from `train/make_synthetic.py`.
2. **Train two tiny MLPs on a laptop (behavioural cloning):** `train/train.py` trains (a) an attitude estimator MLP (`10`-sample IMU window to roll and pitch) and (b) a controller MLP (attitude error + gyro rates to roll, pitch, and yaw commands), each using 2 hidden layers of at most 48 units.
3. **Quantise to `int8`:** `train/export.py` applies post-training symmetric `int8` quantisation and writes plain C arrays and scale factors to `firmware/main/model_weights.h` (under 8 KB of binary weights).
4. **Run at 100 Hz on an ESP32-S3:** `firmware/` provides a minimal pure-C `int8` forward pass (`nn.c`) inside a 100 Hz FreeRTOS control loop (`main.c`) with clearly marked `TODO` stubs for your IMU, motor outputs, and hardware kill switch.

## Safety First

- **Propellers off for every bench test:** Remove all propellers before flashing firmware, checking sensor signs, or testing closed-loop outputs on a desk.
- **Tethered bench test:** Before any free indoor hover, restrain the craft on a slack tether so a sign flip or bad export cannot cause a flyaway.
- **Independent radio kill switch:** Wire a dedicated receiver switch channel that zeroes motor outputs directly at the top of the 100 Hz loop, completely independent of the neural network outputs. The firmware stub defaults to disarmed (`kill_switch_engaged() == true`).
- **Never fly near people:** Test indoors in a clear room away from people, pets, and fragile objects. Expect yaw drift without an external heading reference.

## Parts List

- **ESP32-S3 dev board** (240 MHz dual-core Xtensa LX7, 512 KB SRAM, about $5 to $10)
- **6-axis MEMS IMU** such as an **ICM-42688** or **MPU-6050** connected over SPI or I2C
- **Base flight platform:** Either your own micro quadcopter / flapping-wing craft with an existing flight controller to record training logs from, or Espressif's open **ESP-Drone** project as a hardware base

## Quickstart (Laptop Pipeline)

Requires Python 3.11+ with `numpy` and `torch`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r train/requirements.txt pytest

# 1. Generate 10 minutes (600 s at 100 Hz) of synthetic complementary-filter + PID data
.venv/bin/python train/make_synthetic.py --seconds 600 --out data/synthetic_flight.csv

# 2. Train both tiny MLPs and print validation errors
.venv/bin/python train/train.py --csv data/synthetic_flight.csv --epochs 20 --out data/models.pt

# 3. Quantise to int8 and write firmware/main/model_weights.h
.venv/bin/python train/export.py --checkpoint data/models.pt --out firmware/main/model_weights.h

# Run automated pipeline tests
.venv/bin/pytest -q
```

## CSV Columns (`100 Hz`)

| Column Group | Columns | Units |
| :--- | :--- | :--- |
| Time | `t_s` | seconds (`0.01` s step) |
| IMU | `ax_mps2, ay_mps2, az_mps2, gx_rad_s, gy_rad_s, gz_rad_s` | `m/s^2` and `rad/s` |
| Setpoints | `sp_roll_rad, sp_pitch_rad, sp_yaw_rate_rad_s` | `rad` and `rad/s` |
| Teacher Attitude | `roll_rad, pitch_rad` | `rad` |
| Teacher Commands | `cmd_roll, cmd_pitch, cmd_yaw` | normalized `[-1.0, 1.0]` |

Full logging instructions and sign conventions are in [`logger/README.md`](logger/README.md).

## Background & Paper Citation

Inspired by:

> **El Filali, Feng, Gao, and Gu**, *arXiv:2605.19430* — https://arxiv.org/abs/2605.19430

In that work, a sub-30 g flapping-wing drone flew indoors using two spiking neural networks running directly on an ESP32-S3 (240 MHz, 512 KB SRAM, ~$5), trained via behavioural cloning of a Madgwick attitude filter and PID controller from roughly 10 minutes of real flight data plus synthetic data. Their on-chip networks ran in **0.68 ms per inference at 100 Hz** using about **275 KiB of RAM**, with indoor-only flight and uncompensated yaw drift noted as practical limits.

**Important:** This repository is **not** the paper authors' code. It uses plain small ReLU MLPs so any maker can read and modify the full training and C inference loop in a couple hundred lines of code. Swapping the hidden layers for spiking Leaky Integrate-and-Fire (LIF) neurons is a natural next experiment once the baseline loop works on your hardware.

## Repository Layout

- `logger/README.md` — How to export or stream the 15 training CSV columns from an existing flight controller
- `train/make_synthetic.py` — Closed-loop rigid-body + complementary-filter + PID synthetic flight generator with random tilt kicks
- `train/train.py` — Trains the attitude MLP (`60 -> 48 -> 32 -> 2`) and controller MLP (`6 -> 32 -> 32 -> 3`)
- `train/export.py` — Post-training `int8` quantiser and C header exporter
- `train/tests/test_pipeline.py` — End-to-end pytest verification (`float32` vs `int8` error bound and `< 64 KB` header check)
- `firmware/` — Minimal ESP-IDF C skeleton (`CMakeLists.txt`, `main/main.c`, `main/nn.c`, `main/nn.h`, `main/model_weights.h`)

## License

MIT License. Copyright (c) 2026 Srinivas Valekar.
