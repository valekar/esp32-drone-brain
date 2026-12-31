---
plan_id: 01
plan_status: active
catalog_note: "Action plan from simulator training to a first free hover of our own network on the LiteWing ESP32-S3. Nothing built on the drone yet; parts not bought."
---

# Plan 01 — Train in the simulator, fly on the LiteWing

> **Version:** 1.1 (after review)
> **Date:** 2026-12-28
> **Goal:** Our own small neural network, trained only in simulation, holds the LiteWing in a steady indoor hover for 30 seconds.
> **Status:** Planning. Simulator training works on the Mac (13 min run, 28 Dec). Drone parts are not bought yet.
> **Request:** REQ-0170

## Contents

0. [Final Goal and Success State](#0-final-goal-and-success-state)
1. [Requirements](#1-requirements)
2. [Diagnosis and Evidence](#2-diagnosis-and-evidence)
3. [Target Architecture](#3-target-architecture)
4. [UI and Workflow Contracts](#4-ui-and-workflow-contracts)
5. [Implementation Details](#5-implementation-details)
6. [Migration and Rollback](#6-migration-and-rollback)
7. [Implementation Checklist](#7-implementation-checklist)
8. [Acceptance and Verification](#8-acceptance-and-verification)
9. [Open Decisions and Limits](#9-open-decisions-and-limits)

## 0. Final Goal and Success State

**When this plan is done:**
- A network of about 2,000-5,000 numbers, trained in RLtools on cf-gpu or the Mac, runs on the LiteWing's ESP32-S3.
- In a closed room it holds a hover for 30 s.
  - Height stays within ±10 cm.
  - Drift stays within ±30 cm.
- The normal ESP-Drone PID stays on board as a fallback, and one switch hands control back to it.

**Not in this plan:** outdoor flight, camera or vision, the bigger 5-inch drone, or flying near people.

**Snapshot of success:** a phone video of a 30 s hover, the flight log, and the test sheet with every gate in section 8 marked pass.

## 1. Requirements

| ID | Priority | Requirement | Source |
|---|---|---|---|
| BR1 | P0 | The network learns to fly only in simulation, then flies the real drone. | Bud, 28 Dec |
| BR2 | P0 | Lowest cost: free tools and machines first (Mac, cf-gpu); Colab only as a spare. | `~/.claude/CLAUDE.md` |
| BR3 | P0 | Every real test has a kill switch and a fallback to the normal flight software. | Kit note, test ladder |
| BR4 | P1 | Bud can watch training and replays with his own eyes. | Bud, 28 Dec |
| TR1 | P0 | The simulator uses the LiteWing's measured mass, arm length, motor thrust and motor delay. | RAPTOR / L2F method |
| TR2 | P0 | Training randomises the physics so the network still flies when the drone differs from the simulator. | RLtools paper |
| TR3 | P0 | The network runs on the ESP32-S3 in under 3 ms per step. | Kit note, step 5 |
| TR4 | P1 | One network file is exported from training as C code for the firmware. | `train/export.py` (existing pattern) |
| TR5 | P1 | Every flight writes a log for comparing the real drone with the simulator. | `logger/README.md` |

**Authorised now:** writing this plan only. Each phase below starts on Bud's yes.

## 2. Diagnosis and Evidence

| Item | State | Evidence |
|---|---|---|
| RLtools hover training (L2F) | Worked on Mac: 5M steps in 13 min 15 s; return −115 → 166 | Run of 28 Dec, `~/Projects/drone-sims/rl-tools` |
| Replay viewer | Worked, Bud watched it | localhost:8000 ExTrack UI |
| cf-gpu (RTX 4070 laptop, i9-13980HX) | Reachable over SSH; WSL installed, not set up | `ssh cf-gpu`, 28 Dec |
| `esp32-drone-brain` repo | Starter code only: synthetic data, two MLPs, int8 export, 100 Hz loop skeleton; never run on hardware | `README.md`, `BRIEF.md`, `firmware/main/` |
| LiteWing | ESP32-S3, MPU6050, 720 coreless motors, built on ESP-Drone; not bought | `02 Research/2026-12-28-drone-build-and-test-kit.md` |
| ESP32-S3 harness that feeds it simulator data | Missing; we write it | Same note, "Gaps" |
| The LiteWing's real thrust and delay figures | Unknown; measure on a kitchen-scale thrust stand | — |

```mermaid
flowchart TD
  A[RLtools trains on Mac<br/>works] --> B[Generic Crazyflie-size drone<br/>not our drone]
  B -.gap.-> C[LiteWing real numbers<br/>unknown]
  C -.gap.-> D[ESP32-S3 runs the net<br/>not written]
  D -.gap.-> E[Real hover<br/>not done]
```

## 3. Target Architecture

**Locked for v1 (review, 28 Dec):** the network outputs rate targets (roll, pitch and yaw rates, plus thrust) at 100 Hz. ESP-Drone's own fast rate PID turns them into motor commands, so training must simulate that rate PID too. Direct motor commands come only after gate 8. ESP-Drone keeps the sensors, the state estimate, the radio, the safety cut-offs and the outer PID fallback.

```mermaid
flowchart TD
  S[Simulator: RLtools L2F<br/>with LiteWing numbers] --> T[Training on cf-gpu or Mac]
  T --> X[Export: weights to C header]
  X --> F[ESP-Drone firmware<br/>plus our network task]
  IMU[MPU6050 + flow + distance] --> F
  F --> R[ESP-Drone rate PID] --> M[Motors]
  F --> L[Flight log over Wi-Fi]
  L --> S
  K[Kill switch / PID fallback] --> F
```

**Proposed folder tree (new paths marked +):**
```
esp32-drone-brain/
  docs/planning/01-final-sim-to-litewing-flight-plan.md   + this plan
  docs/research/                                          + test sheets, logs, thrust data
  sim/litewing.json                                       + LiteWing parameters for RLtools
  sim/train.sh                                            + one command to train on Mac or cf-gpu
  firmware/                                               ESP-Drone + our policy task (adapted)
  hil/                                                    + chip-in-the-loop harness (USB)
  logger/                                                 flight log reader (exists, README only)
```

## 4. UI and Workflow Contracts

What Bud sees at each step:
1. **Training:** the RLtools replay in the browser, with the drone flying better as training goes on.
2. **Chip test:** a terminal line per test: "chip answer = laptop answer, 0.8 ms".
3. **Bench tests:** a phone video and a pass/fail line on the test sheet.
4. **Each gate:** one message: "Gate N passed" or "Gate N failed: reason". The next phase starts only after a pass.

## 5. Implementation Details

| Step | Path | Input → output |
|---|---|---|
| LiteWing numbers | `sim/litewing.json` (+) | Weighed mass, measured arm length, thrust-stand curve, motor delay → RLtools parameter file |
| Training | `sim/train.sh` (+) on `rl-tools` | parameter file + seed → network checkpoint + replay |
| Export | adapt `train/export.py` or RLtools' own C export | checkpoint → `firmware/main/policy_weights.h` |
| On-chip test | `hil/` (+) | simulator state over USB → chip's rate targets → compare with the laptop's answers, with Wi-Fi, IMU, state estimate and logging all running |
| Firmware | `firmware/main/` adapted to the ESP-Drone tree | ESP-Drone + a policy task pinned to one core that reads the state estimate and writes rate targets; a switch picks PID or network |
| Logs | `logger/` | Wi-Fi log → CSV → replay in the simulator |

Invariants:
- The PID fallback is always compiled in.
- Planned switching between PID and network resets the PID integrators, so the handover has no jump.
- **Emergency cut-offs stop the motors.** They do not hand back to PID. A cut-off fires on any of these:
  - tilt above 35°;
  - no radio heartbeat for 300 ms;
  - the policy task stalling;
  - low battery.

## 6. Migration and Rollback

- Before the first flash: back up the LiteWing's stock firmware so it can be restored.
- Every network version gets a number and its checkpoint is kept until the next version passes its gates. After that it is removed, per the no-kept-backups rule.
- Rollback at any gate: flash the stock firmware, or flip the switch to PID.
- Effects:
  - Permissions: none.
  - Personal data: none.
  - Running cost: ₹0 beyond the parts, since the Mac and cf-gpu are free and Colab is not needed.
  - Public: nothing is posted.

## 7. Implementation Checklist

**Phase 0: Buy and set up.** Depends on: Bud's purchase.
- [ ] 0.1 Bud buys the shopping-list items (`~/Desktop/Srinivas/2026-12-28/NEW - Drone starter shopping list - made 28 Dec.md`).
- [ ] 0.2 Fit the flow + distance module (PMW3901 + VL53L1X); fly the LiteWing on its stock firmware with the phone app, including its height and position hold, to prove the drone and sensors work.
- [ ] 0.2a Safety kit ready:
  - prop guards;
  - safety glasses, bought locally since Moglix is out of stock;
  - fire extinguisher and LiPo pouch;
  - a textured floor mat or tape pattern for the flow sensor, since plain floors confuse it.
- [ ] 0.3 Back up the stock firmware; build ESP-Drone from source on the Mac and flash it back unchanged.
- **Proof:** the drone flies on firmware we built.

**Phase 1: Prepare the training and the chip.** Can start now, no parts needed.
- [ ] 1.1 Add ESP-Drone's rate PID and flow/height sensor noise to the RLtools hover task on the Mac.
- [ ] 1.2 Build the ESP-Drone tree with an empty policy task on a spare ESP32-S3 (XIAO, ₹956), and measure its timing with Wi-Fi and logging on.
- [ ] 1.3 Build the logger: Wi-Fi log → CSV → replay in the simulator.
- [ ] 1.4 Optional, for speed: set up Ubuntu WSL on cf-gpu and record its time per run against the Mac's 13 min.
- [x] 1.0 Colab notebook made (Bud, 28 Dec: train on Colab first). The notebook is `colab/Drone Pilot - 1 Train Hover - RLtools L2F.ipynb`, built by `colab/make_notebook.py`.
  - It saves everything to **My Drive / Drone Pilot**.
  - It plays music while waiting for Drive access, and disconnects after 15 min without access.
  - It disconnects 10 min after training ends.
  - Proof: the Linux build and a short training run passed in an Ubuntu 22.04 container. The disconnect timer passed a local test. The first real Colab run is still to do.
- **Proof:** the training run with rate targets returns a rising curve, the chip loop holds 100 Hz under load, and one test log replays.

**Phase 2: Make the simulator match the LiteWing.** Depends on: 0.1.
- [ ] 2.1 Weigh the drone with its battery; measure the motor-to-motor distance.
- [ ] 2.2 Thrust stand with the 1 kg load cell and HX711 (about 80 readings a second). Measure:
  - thrust at 10 throttle steps per motor;
  - torque at the same steps;
  - battery voltage sag, from full battery to empty.
- [ ] 2.2a Motor spin-up time: from a slow-motion phone video or the motor sound. The load cell is too slow for this.
- [ ] 2.2b Rotational inertia: estimate it from the parts' weights and positions, and widen its random range in training.
- [ ] 2.3 Write `sim/litewing.json`; check that the simulated hover throttle matches the real one within 10%, at full and at half battery.
- **Proof:** the simulator and the real drone need the same throttle to hover.

**Phase 3: Train the LiteWing pilot.** Depends on: 2.
- [ ] 3.1 Train with randomised physics: mass ±20%, thrust ±15%, delay 0-30 ms, sensor noise, gusts.
- [ ] 3.2 Run test gates 2-4 (section 8).
- **Proof:** gates 2-4 pass.

**Phase 4: Put it on the chip.** Depends on: 3; parts can be a spare ESP32-S3.
- [ ] 4.1 Export the weights as C; build a policy task inside ESP-Drone.
- [ ] 4.2 Chip-in-the-loop test: the laptop simulator sends the state over USB, and the chip answers with motor commands.
- **Proof:** gate 5 passes: the chip matches the laptop and each step runs in ≤3 ms.

**Phase 5: Bench tests on the real drone.** Depends on: 4.
- [ ] 5.1 Props off, "shadow mode". The network only computes; nothing it outputs reaches the motors. Hand-tilt and turn the drone, then check:
  - the network's outputs push the right way on every axis;
  - the frame signs are right;
  - the motor order M1-M4 is right;
  - switching between PID and network is clean.
- [ ] 5.1a Prove the kill switch and the 300 ms heartbeat cut-off: switch off the phone's Wi-Fi, and the motors must stop.
- [ ] 5.2 Props on and guarded, drone tied to a weighted base by one short string kept clear of the props, kill switch in hand; the network has control for 5 s, then 15 s.
- **Proof:** gates 6-7 pass.

**Phase 6: First free hover.** Depends on: 5.
- [ ] 6.1 Closed room, bedsheet net on the walls, textured floor, nobody else in the room. A phone above the drone films it against a tape grid with 10 cm squares, for ground truth. Take off on PID, then switch to the network at 50 cm.
- [ ] 6.2 Hover 5 s, then 15 s, then 30 s. Log every flight and replay it in the simulator.
- **Proof:** gate 8, the 30 s hover on video.

**Phase 7: Close the loop.** After 6.
- [ ] 7.1 Feed the real logs back into the simulator, retrain, and fly again; measure whether drift drops.

## 8. Acceptance and Verification

| Gate | Test | Pass mark | Requirement |
|---|---|---|---|
| 1 | cf-gpu training | Return curve similar to the Mac run | BR2 |
| 2 | Simulator, normal physics. Starts within 30 cm and 20° of the hover point, at up to 0.5 m/s, with no gusts | 1,000 runs, 0 crashes; settles within 2 s; after that, tilt error ≤2° | TR1 |
| 3 | Simulator, random physics (section 7, 3.1) and faults: gusts up to 1 m/s, one sensor dropout up to 50 ms. Unrecoverable cases are left out | 10,000 runs, ≤0.5% crashes, and no worse than the simulated ESP-Drone PID on the same seeds | TR2 |
| 4 | P2, optional: second simulator (gym-pybullet-drones) | 100 runs, 0 crashes | TR2 |
| 5 | Chip in the loop under full load (Wi-Fi, IMU, state estimate, logging) | Outputs within 2% of the laptop's; worst step ≤3 ms over 10 minutes | TR3 |
| 6 | Props off, shadow mode | Right direction on every axis, right motor order, clean switching; heartbeat cut-off stops the motors | BR3 |
| 7 | Tethered | 15 s without hitting the tether limit; kill switch works every time | BR3 |
| 8 | Free hover, measured by the overhead phone against the tape grid | 30 s, height ±10 cm, drift ±30 cm | BR1 |

**Checks done so far:** only the Mac training run on 28 Dec. No gate has passed yet.

## 9. Open Decisions and Limits

- **Where to train:** cf-gpu is recommended (free, no time limit); the Mac also works; Colab is a spare only.
- **Network output:** decided as rate targets for v1 (section 3); direct motor commands (RAPTOR style) after gate 8.
- **Unknowns:**
  - Whether ESP-Drone's MPU6050 timing and Wi-Fi link are steady enough.
  - Whether the battery comes with the LiteWing.
  - The exact LiteWing motor numbers, until the thrust stand measures them.
- **Rules:** indoors only. The drone weighs under 250 g (nano class, no pilot certificate). Whether it needs a UIN is unclear. No flying near the Hubballi airport zone outdoors.
- **Time estimate:**
  - Phase 1: about 1 day.
  - Phases 2-4: about 1-2 weeks after the parts arrive.
  - Phases 5-6: about 1 week, if the gates pass.
- **Next action:** Phase 1 can start today on the Mac, since it needs no parts.
- **Review (28 Dec, Gemini via AGY, `review` tier):** approve-with-changes, with 8 points. All 8 were taken into this version:
  - flow sensors added and simulated;
  - action space locked to rate targets;
  - load cell instead of a kitchen scale, plus spin-up, inertia and battery sag;
  - heartbeat watchdog, disarm on emergency, smooth PID handover;
  - phase order changed and a logger task added;
  - gate 6 redefined;
  - gates 2-4 given exact conditions;
  - gate 5 tolerance under full load, and gate 8 ground truth.

## Closeout

Keep plan ID 01. Update `plan_status`, `catalog_note` and `docs/ACTIVE.md`, then move this plan to `docs/completed/`.
