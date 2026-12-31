"""Builds the Colab notebook "Drone Pilot - 1 Train Hover - RLtools L2F.ipynb".

Run: python3 colab/make_notebook.py
Plan: docs/planning/01-final-sim-to-litewing-flight-plan.md, Phase 1.
"""
import json
from pathlib import Path

NAME = "Drone Pilot - 1 Train Hover - RLtools L2F"
RLTOOLS_COMMIT = "b32d9985c65a5e098a6bbf190fd994962d288b99"

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md(f"""
# {NAME}

Trains the hover pilot in the RLtools "Learning to Fly" simulator and saves everything to Google Drive, in **My Drive / Drone Pilot**.

**How to run:**
1. Menu **Runtime → Change runtime type → CPU**. This training runs on the processor, so a GPU is not needed and no GPU units are used.
2. Menu **Runtime → Run all**.
3. Music plays while Google asks for Drive access. Click **Allow** once; that is the only approval.
   - If nobody allows it within 15 minutes, the notebook disconnects by itself.
4. When training ends, a chime plays and the files are saved to Drive.
   - The viewer stays open for 10 minutes, then the notebook disconnects by itself.

Plan: `esp32-drone-brain/docs/planning/01-final-sim-to-litewing-flight-plan.md`, Phase 1.
""")

code(r'''
# 1. Connect Google Drive. Music plays until access is allowed; no approval in 15 minutes = disconnect.
WAIT_FOR_DRIVE_MINUTES = 15

import base64, io, os, threading, time, wave
import numpy as np
from IPython.display import HTML, display

def _tune(notes, beat=0.32, rate=22050, volume=0.25):
    """A soft music-box tune as a WAV file (made here, nothing downloaded)."""
    out = []
    for n in notes:
        t = np.arange(int(rate * beat)) / rate
        f = 440.0 * 2 ** ((n - 69) / 12)
        tone = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)
        out.append(tone * np.exp(-3.0 * t) * volume)
    pcm = (np.concatenate(out) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()

def play(notes, loop=False, label=""):
    b64 = _tune(notes)
    return display(HTML(
        f'<audio src="data:audio/wav;base64,{b64}" autoplay {"loop" if loop else ""}></audio>'
        f'<b style="font-size:16px">{label}</b>'), display_id=True)

WAITING_TUNE = [72, 76, 79, 84, 79, 76, 72, 74, 77, 81, 77, 74, 71, 74, 79, 83, 79, 74, 72, 72]
CHIME = [79, 84, 88, 91]

def disconnect(reason):
    print(f"Disconnecting: {reason}")
    try:
        from google.colab import runtime
        runtime.unassign()           # gives the machine back, so no compute is used
    except Exception as e:
        print("unassign failed:", e)
    time.sleep(20)
    os.kill(os.getpid(), 9)          # fallback: stop the kernel

if os.path.ismount("/content/drive"):
    print("Drive is already connected.")
else:
    music = play(WAITING_TUNE, loop=True,
                 label=f"Please click Allow for Google Drive. Disconnecting in {WAIT_FOR_DRIVE_MINUTES} min if not allowed.")
    allowed = threading.Event()

    def watchdog():
        if not allowed.wait(WAIT_FOR_DRIVE_MINUTES * 60):
            disconnect(f"Google Drive was not allowed within {WAIT_FOR_DRIVE_MINUTES} minutes.")

    threading.Thread(target=watchdog, daemon=True).start()
    from google.colab import drive
    try:
        drive.mount("/content/drive")
    except Exception as e:
        allowed.set()
        music.update(HTML("<b>Drive access was refused.</b>"))
        disconnect(f"Google Drive access failed: {e}")
        raise
    allowed.set()
    music.update(HTML("<b>Google Drive connected.</b>"))
    play(CHIME, label="")
''')

code(r'''
# 2. Folders on Google Drive: My Drive / Drone Pilot
from datetime import datetime, timezone, timedelta
IST = timezone(timedelta(hours=5, minutes=30))
RUN_NAME = datetime.now(IST).strftime("%Y-%m-%d_%H-%M") + "_hover_big"

DRIVE_ROOT = "/content/drive/MyDrive/Drone Pilot"
FOLDERS = {
    "runs":      f"{DRIVE_ROOT}/1 Training runs",      # one folder per run: logs, checkpoints, replays
    "pilots":    f"{DRIVE_ROOT}/2 Trained pilots",     # the finished network files, for the ESP32
    "timings":   f"{DRIVE_ROOT}/3 Timings",            # how long each machine took
    "notebooks": f"{DRIVE_ROOT}/Notebooks",
}
for path in FOLDERS.values():
    os.makedirs(path, exist_ok=True)
RUN_DIR = f"{FOLDERS['runs']}/{RUN_NAME}"
os.makedirs(RUN_DIR, exist_ok=True)
print("Saving this run to:", RUN_DIR)
''')

code(rf'''
# 3. Get and build the RLtools trainer (about 2-4 minutes)
RLTOOLS_COMMIT = "{RLTOOLS_COMMIT}"   # same version as the Mac run of 28 Dec 2026
''' + r'''
import subprocess, shutil

def sh(cmd):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True)

sh("apt-get -qq update > /dev/null && apt-get -qq install -y libopenblas-dev > /dev/null")
if not os.path.isdir("/content/rl-tools"):
    sh("git clone -q https://github.com/rl-tools/rl-tools /content/rl-tools")
sh(f"cd /content/rl-tools && git checkout -q {RLTOOLS_COMMIT}")
FLAGS = ("-std=c++17 -O3 -ffast-math -march=native -I include "
         "-I /usr/include/x86_64-linux-gnu/openblas-pthread "
         "-DRL_TOOLS_BACKEND_ENABLE_OPENBLAS")
t0 = time.time()
sh(f"cd /content/rl-tools && g++ {FLAGS} -DRL_TOOLS_RL_ZOO_ENVIRONMENT_L2F_BIG "
   "src/rl/zoo/l2f/sac.cpp -lopenblas -o l2f_sac_big")
print(f"Built in {time.time() - t0:.0f} s")
cpu = subprocess.run("lscpu | grep 'Model name' | sed 's/.*: *//'", shell=True,
                     capture_output=True, text=True).stdout.strip()
print("Processor:", cpu, "| cores:", os.cpu_count())
''')

code(r'''
# 4. Live viewer: watch the drone learn (opens in a new window; refresh it to see new replays)
sh("bash /content/rl-tools/static/extrack_ui/download_dependencies.sh > /dev/null 2>&1 || true")
os.makedirs("/content/rl-tools/experiments", exist_ok=True)
viewer = subprocess.Popen(
    "cd /content/rl-tools && while true; do ./tools/index_experiments.sh experiments; sleep 10; done "
    "& python3 -m http.server 8000 -d /content/rl-tools",
    shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(3)
from google.colab import output
output.serve_kernel_port_as_window(8000, anchor_text="Open the drone viewer")
''')

code(r'''
# 5. Train the hover pilot. Files are copied to Drive every minute, so nothing is lost if Colab stops.
SEED = 1337
EXP = "/content/rl-tools/experiments"
log_path = f"{RUN_DIR}/training_log.txt"

def sync():
    shutil.copytree(EXP, f"{RUN_DIR}/experiments", dirs_exist_ok=True)

t0 = time.time()
with open("/content/train.log", "w") as log:
    proc = subprocess.Popen(["./l2f_sac_big", str(SEED)], cwd="/content/rl-tools",
                            stdout=log, stderr=subprocess.STDOUT)
    last_sync = 0
    while proc.poll() is None:
        time.sleep(10)
        if time.time() - last_sync > 60:
            sync(); shutil.copy("/content/train.log", log_path); last_sync = time.time()
            lines = open("/content/train.log").read().strip().splitlines()
            print(f"[{(time.time() - t0) / 60:5.1f} min] " + (lines[-1][:150] if lines else "starting"))
minutes = (time.time() - t0) / 60
sync(); shutil.copy("/content/train.log", log_path)
print(f"Training finished with code {proc.returncode} in {minutes:.1f} min")
''')

code(r'''
# 6. Save the result and timing, chime, keep the viewer 10 minutes, then disconnect
import glob, json
KEEP_VIEWER_MINUTES = 10

for f in sorted(glob.glob(f"{EXP}/**/steps/*/checkpoint.*", recursive=True))[-2:]:
    dest = f"{FOLDERS['pilots']}/{RUN_NAME}_" + os.path.basename(f)
    shutil.copy(f, dest)
    print("Pilot saved:", dest)

timing = {"run": RUN_NAME, "machine": "Google Colab", "processor": cpu, "cores": os.cpu_count(),
          "task": "l2f_sac_big hover, 5M steps", "seed": SEED, "minutes": round(minutes, 1),
          "mac_m1_max_minutes": 13.3, "exit_code": proc.returncode}
with open(f"{FOLDERS['timings']}/{RUN_NAME}.json", "w") as fh:
    json.dump(timing, fh, indent=2)
print(json.dumps(timing, indent=2))

play(CHIME, label=f"Training done in {minutes:.0f} min. Saved to Drive. Disconnecting in {KEEP_VIEWER_MINUTES} min.")
time.sleep(KEEP_VIEWER_MINUTES * 60)
disconnect("training finished and saved")
''')

nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"},
                   "colab": {"name": NAME + ".ipynb", "provenance": []}}}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).parent / f"{NAME}.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out)
