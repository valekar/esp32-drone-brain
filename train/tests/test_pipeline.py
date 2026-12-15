"""End-to-end pytest suite: synthetic data -> train -> int8 export -> error & size bounds."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from train.export import export_int8_header
from train.make_synthetic import CSV_COLUMNS, generate_synthetic_csv
from train.train import load_flight_csv, train_models

MAX_HEADER_BYTES = 64 * 1024  # 64 KB upper bound for model_weights.h and C weights
MAX_ATT_INT8_VS_FLOAT_RMSE_RAD = 0.015  # ~0.86 deg max int8-vs-float RMSE drift
MAX_CTRL_INT8_VS_FLOAT_RMSE = 0.025  # max int8-vs-float RMSE drift on [-1, 1] commands


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def test_end_to_end_pipeline_and_int8_bounds(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic.csv"
    ckpt_path = tmp_path / "models.pt"
    hdr_path = tmp_path / "model_weights.h"

    # 1. Synthetic flight CSV with random tilt kicks
    generate_synthetic_csv(out_path=csv_path, seconds=90.0, seed=123)
    cols = load_flight_csv(csv_path)
    assert set(CSV_COLUMNS).issubset(cols.keys())
    assert cols["t_s"].shape[0] == 9000

    # 2. Train both tiny MLPs for a few epochs
    train_res = train_models(
        csv_path=csv_path,
        out_path=ckpt_path,
        epochs=8,
        batch_size=256,
        lr=3e-3,
        seed=123,
    )
    att_model = train_res["att_model"]
    ctrl_model = train_res["ctrl_model"]

    assert len(att_model.hidden_dims) <= 2 and max(att_model.hidden_dims) <= 64
    assert len(ctrl_model.hidden_dims) <= 2 and max(ctrl_model.hidden_dims) <= 64
    assert train_res["att_val_rmse"] < 0.06  # float attitude estimator learned (< 3.5 deg)
    assert train_res["ctrl_val_rmse"] < 0.08  # float controller learned

    # 3. Post-training int8 quantisation + C header export
    exp = export_int8_header(checkpoint_path=ckpt_path, out_header_path=hdr_path)
    assert hdr_path.is_file()
    assert exp["total_bytes"] < MAX_HEADER_BYTES
    assert exp["header_file_bytes"] < MAX_HEADER_BYTES

    hdr_text = hdr_path.read_text(encoding="utf-8")
    assert "#define MODEL_TOTAL_BYTES " in hdr_text
    assert "static const int8_t att_w0[" in hdr_text
    assert "static const int8_t ctrl_w0[" in hdr_text

    # 4. Compare float32 vs int8 predictions on held-out validation samples
    att_val_x = train_res["att_val_x"]
    att_val_y = train_res["att_val_y"]
    ctrl_val_x = train_res["ctrl_val_x"]
    ctrl_val_y = train_res["ctrl_val_y"]

    att_q = exp["att_int8"]
    ctrl_q = exp["ctrl_int8"]

    with torch.no_grad():
        att_x_n = torch.from_numpy((att_val_x - att_q.in_mean) * att_q.in_inv_std)
        ctrl_x_n = torch.from_numpy((ctrl_val_x - ctrl_q.in_mean) * ctrl_q.in_inv_std)
        att_float_pred = exp["att_float"](att_x_n).numpy()
        ctrl_float_pred = exp["ctrl_float"](ctrl_x_n).numpy()

    att_int8_pred = att_q.forward(att_val_x)
    ctrl_int8_pred = ctrl_q.forward(ctrl_val_x)

    att_quant_drift = _rmse(att_int8_pred, att_float_pred)
    ctrl_quant_drift = _rmse(ctrl_int8_pred, ctrl_float_pred)

    assert att_quant_drift <= MAX_ATT_INT8_VS_FLOAT_RMSE_RAD, (
        f"Attitude int8 vs float RMSE {att_quant_drift:.5f} exceeded bound "
        f"{MAX_ATT_INT8_VS_FLOAT_RMSE_RAD}"
    )
    assert ctrl_quant_drift <= MAX_CTRL_INT8_VS_FLOAT_RMSE, (
        f"Controller int8 vs float RMSE {ctrl_quant_drift:.5f} exceeded bound "
        f"{MAX_CTRL_INT8_VS_FLOAT_RMSE}"
    )

    # Validation error against teacher stays within stated bound of float model
    att_int8_val_rmse = _rmse(att_int8_pred, att_val_y)
    ctrl_int8_val_rmse = _rmse(ctrl_int8_pred, ctrl_val_y)
    assert abs(att_int8_val_rmse - train_res["att_val_rmse"]) <= 0.010
    assert abs(ctrl_int8_val_rmse - train_res["ctrl_val_rmse"]) <= 0.015


def test_c_forward_pass_matches_python_int8(tmp_path: Path) -> None:
    cc = shutil.which("cc")
    if cc is None:
        pytest.skip("No host C compiler available to verify pure-C nn.c parity.")

    repo_root = Path(__file__).resolve().parents[2]
    nn_c = repo_root / "firmware" / "main" / "nn.c"
    nn_h = repo_root / "firmware" / "main" / "nn.h"

    csv_path = tmp_path / "syn_c.csv"
    ckpt_path = tmp_path / "models_c.pt"
    hdr_path = tmp_path / "model_weights.h"

    generate_synthetic_csv(out_path=csv_path, seconds=30.0, seed=9)
    train_res = train_models(csv_path=csv_path, out_path=ckpt_path, epochs=4, seed=9)
    exp = export_int8_header(checkpoint_path=ckpt_path, out_header_path=hdr_path)

    shutil.copy2(nn_c, tmp_path / "nn.c")
    shutil.copy2(nn_h, tmp_path / "nn.h")

    att_sample = train_res["att_val_x"][0]
    ctrl_sample = train_res["ctrl_val_x"][0]
    py_att = exp["att_int8"].forward(att_sample)
    py_ctrl = exp["ctrl_int8"].forward(ctrl_sample)

    att_init = ", ".join(f"{float(v):.8e}f" for v in att_sample)
    ctrl_init = ", ".join(f"{float(v):.8e}f" for v in ctrl_sample)

    harness_c = tmp_path / "harness.c"
    harness_c.write_text(
        "\n".join(
            [
                "#include <stdio.h>",
                '#include "nn.h"',
                "int main(void) {",
                f"    const float att_in[ATT_IN_DIM] = {{ {att_init} }};",
                f"    const float ctrl_in[CTRL_IN_DIM] = {{ {ctrl_init} }};",
                "    float att_out[ATT_OUT_DIM] = {0};",
                "    float ctrl_out[CTRL_OUT_DIM] = {0};",
                "    nn_estimate_attitude(att_in, att_out);",
                "    nn_compute_control(ctrl_in, ctrl_out);",
                '    printf("%.8e %.8e\\n", att_out[0], att_out[1]);',
                '    printf("%.8e %.8e %.8e\\n", ctrl_out[0], ctrl_out[1], ctrl_out[2]);',
                "    return 0;",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    bin_path = tmp_path / "harness"
    subprocess.run(
        [
            cc,
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(tmp_path),
            str(tmp_path / "nn.c"),
            str(harness_c),
            "-o",
            str(bin_path),
        ],
        check=True,
    )
    out = subprocess.check_output([str(bin_path)], text=True).strip().splitlines()
    c_att = np.array([float(x) for x in out[0].split()], dtype=np.float32)
    c_ctrl = np.array([float(x) for x in out[1].split()], dtype=np.float32)

    np.testing.assert_allclose(c_att, py_att, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c_ctrl, py_ctrl, rtol=1e-5, atol=1e-5)
