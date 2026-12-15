/* Pure-C99 int8 MLP inference interface for esp32-drone-brain. */
#ifndef NN_H_
#define NN_H_

#include <stddef.h>
#include <stdint.h>

#include "model_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Estimate [roll_rad, pitch_rad] from a flattened window of ATT_WINDOW 6-axis IMU frames
 * ordered oldest -> newest: [ax, ay, az, gx, gy, gz] * ATT_WINDOW. */
void nn_estimate_attitude(const float imu_window[ATT_IN_DIM],
                          float out_rp_rad[ATT_OUT_DIM]);

/* Compute normalized [-1.0, 1.0] axis commands [cmd_roll, cmd_pitch, cmd_yaw] from
 * [err_roll_rad, err_pitch_rad, err_yaw_rate_rad_s, gx_rad_s, gy_rad_s, gz_rad_s]. */
void nn_compute_control(const float ctrl_in[CTRL_IN_DIM],
                        float out_cmd[CTRL_OUT_DIM]);

/* Total constant storage (bytes) compiled in from model_weights.h. */
size_t nn_total_weight_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* NN_H_ */
