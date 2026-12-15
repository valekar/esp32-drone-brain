# Logging 10 Minutes of Flight Data (`logger/`)

No special logging firmware is required to train your networks. You only need about **10 minutes of indoor flight logs** exported as a `100 Hz` CSV file (`data/flight.csv`) from whatever flight controller currently flies your craft (for example, Espressif's `ESP-Drone`, Crazyflie/Betaflight blackbox logs converted to CSV, or a simple UART telemetry stream).

## Required CSV Header

Your CSV file must have this header (column order can vary as long as all 15 names match):

```text
t_s,ax_mps2,ay_mps2,az_mps2,gx_rad_s,gy_rad_s,gz_rad_s,sp_roll_rad,sp_pitch_rad,sp_yaw_rate_rad_s,roll_rad,pitch_rad,cmd_roll,cmd_pitch,cmd_yaw
```

| Column | Meaning | Units / Range |
| :--- | :--- | :--- |
| `t_s` | Monotonic timestamp sampled at `100 Hz` (`0.01` s step) | seconds (`s`) |
| `ax_mps2`, `ay_mps2`, `az_mps2` | Raw or low-pass-filtered body accelerometer (`az_mps2` near `+9.81` when level) | `m/s^2` |
| `gx_rad_s`, `gy_rad_s`, `gz_rad_s` | Body angular rates around roll (`X`), pitch (`Y`), and yaw (`Z`) | `rad/s` |
| `sp_roll_rad`, `sp_pitch_rad` | Pilot attitude angle setpoints fed into your existing controller | `rad` |
| `sp_yaw_rate_rad_s` | Pilot yaw angular-rate setpoint | `rad/s` |
| `roll_rad`, `pitch_rad` | Your existing filter's estimated roll and pitch angles (Madgwick / complementary / EKF) | `rad` |
| `cmd_roll`, `cmd_pitch`, `cmd_yaw` | Your existing PID controller's 3-axis torque commands before motor mixing | `[-1.0, 1.0]` |

## Body-Frame Sign Convention

Keep the exact same axis convention when logging AND inside `firmware/main/main.c`:

- **Body axes:** `+X` forward, `+Y` left, `+Z` up (resting flat on a desk reads `ax ≈ 0`, `ay ≈ 0`, `az ≈ +9.81 m/s^2`).
- **Right-hand rotations:**
  - `+roll_rad` (`+gx_rad_s`): right wing down, left wing up (`ay_mps2 > 0`).
  - `+pitch_rad` (`+gy_rad_s`): nose down (`ax_mps2 < 0`).
  - `+gz_rad_s`: counter-clockwise yaw viewed from above.
- If your flight controller logs degrees or `g` units instead of radians and `m/s^2`, convert during CSV export:
  - `mps2 = accel_g * 9.80665`
  - `rad = deg * (pi / 180.0)`
  - Scale raw integer PID axis sums into `[-1.0, 1.0]` by dividing by your mixer's full-scale axis authority.

## Two Ways to Capture Logs

### Option A: Onboard Flash / Blackbox Export (Recommended)
1. Enable blackbox or SD-card logging on your existing flight controller at `100 Hz` (or `200–500 Hz` and downsample to `100 Hz`, `dt = 0.01 s`).
2. Record 8 to 12 short indoor flights (total ~10 minutes = ~60,000 rows): gentle hover, step tilts in roll and pitch, slow yaw turns, and recoveries from small disturbances.
3. Convert the decoded log CSV to the 15 columns above and save it to `data/real_flight.csv`.

### Option B: Serial / Wi-Fi / ESP-NOW Stream
1. Print one comma-separated line every `10 ms` (`100 Hz`) over a high-baud UART (`921600` baud) or UDP/ESP-NOW telemetry link while flying tethered or indoors.
2. Capture to disk on your laptop:
   ```bash
   # Example with pyserial miniterm or screen piped to a file
   python3 -m serial.tools.miniterm /dev/tty.usbmodem101 921600 --raw > data/real_flight.csv
   ```
3. Check that timestamps advance smoothly by `~0.01 s` with minimal dropped packets before training.

## Sanity Check Before Training

Before flashing anything:
1. Run `.venv/bin/python train/train.py --csv data/real_flight.csv --epochs 30 --out data/models.pt`.
2. Verify attitude validation RMSE is under a few degrees (`< 0.05 rad`) and controller validation RMSE is small (`< 0.05`).
3. With **propellers removed**, tilt the board by hand while printing `nn_estimate_attitude()` over serial and confirm roll/pitch signs and magnitudes match your teacher filter.
