/* Pure-C99 symmetric int8 MLP forward pass reading firmware/main/model_weights.h.
 *
 * Uses zero heap allocation and pure int8 * int8 -> int32 inner MAC loops so both
 * networks run well within a 100 Hz control tick on an ESP32-S3 (240 MHz).
 */

#include "nn.h"

static inline int8_t nn_quantize_i8(float val, float scale) {
    float scaled = val / scale;
    int32_t q = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f)
                                 : -(int32_t)(-scaled + 0.5f);
    if (q > 127) {
        q = 127;
    } else if (q < -127) {
        q = -127;
    }
    return (int8_t)q;
}

static void nn_standardize_and_quantize(const float *x,
                                        const float *mean,
                                        const float *inv_std,
                                        float in_scale,
                                        int dim,
                                        int8_t *out_q) {
    for (int j = 0; j < dim; ++j) {
        float norm = (x[j] - mean[j]) * inv_std[j];
        out_q[j] = nn_quantize_i8(norm, in_scale);
    }
}

static void nn_dense_relu_i8(const int8_t *x_q,
                             int in_dim,
                             int out_dim,
                             const int8_t *w_q,
                             const int32_t *b_q,
                             const float *eff_scale,
                             float out_act_scale,
                             int8_t *y_q) {
    for (int i = 0; i < out_dim; ++i) {
        int32_t acc = b_q[i];
        const int8_t *w_row = &w_q[i * in_dim];
        for (int j = 0; j < in_dim; ++j) {
            acc += (int32_t)w_row[j] * (int32_t)x_q[j];
        }
        float real_y = (float)acc * eff_scale[i];
        if (real_y < 0.0f) {
            real_y = 0.0f;
        }
        y_q[i] = nn_quantize_i8(real_y, out_act_scale);
    }
}

static void nn_dense_linear_i8(const int8_t *x_q,
                               int in_dim,
                               int out_dim,
                               const int8_t *w_q,
                               const int32_t *b_q,
                               const float *eff_scale,
                               float *out_f) {
    for (int i = 0; i < out_dim; ++i) {
        int32_t acc = b_q[i];
        const int8_t *w_row = &w_q[i * in_dim];
        for (int j = 0; j < in_dim; ++j) {
            acc += (int32_t)w_row[j] * (int32_t)x_q[j];
        }
        out_f[i] = (float)acc * eff_scale[i];
    }
}

void nn_estimate_attitude(const float imu_window[ATT_IN_DIM],
                          float out_rp_rad[ATT_OUT_DIM]) {
    int8_t buf_a[NN_MAX_LAYER_DIM];
    int8_t buf_b[NN_MAX_LAYER_DIM];

    nn_standardize_and_quantize(
        imu_window, att_in_mean, att_in_inv_std, att_in_scale, ATT_IN_DIM, buf_a);
    nn_dense_relu_i8(
        buf_a, ATT_IN_DIM, ATT_H0_DIM, att_w0, att_b0, att_s0, att_act0_scale, buf_b);
    nn_dense_relu_i8(
        buf_b, ATT_H0_DIM, ATT_H1_DIM, att_w1, att_b1, att_s1, att_act1_scale, buf_a);
    nn_dense_linear_i8(
        buf_a, ATT_H1_DIM, ATT_OUT_DIM, att_w2, att_b2, att_s2, out_rp_rad);
}

void nn_compute_control(const float ctrl_in[CTRL_IN_DIM],
                        float out_cmd[CTRL_OUT_DIM]) {
    int8_t buf_a[NN_MAX_LAYER_DIM];
    int8_t buf_b[NN_MAX_LAYER_DIM];

    nn_standardize_and_quantize(
        ctrl_in, ctrl_in_mean, ctrl_in_inv_std, ctrl_in_scale, CTRL_IN_DIM, buf_a);
    nn_dense_relu_i8(
        buf_a, CTRL_IN_DIM, CTRL_H0_DIM, ctrl_w0, ctrl_b0, ctrl_s0, ctrl_act0_scale, buf_b);
    nn_dense_relu_i8(
        buf_b, CTRL_H0_DIM, CTRL_H1_DIM, ctrl_w1, ctrl_b1, ctrl_s1, ctrl_act1_scale, buf_a);
    nn_dense_linear_i8(
        buf_a, CTRL_H1_DIM, CTRL_OUT_DIM, ctrl_w2, ctrl_b2, ctrl_s2, out_cmd);
}

size_t nn_total_weight_bytes(void) {
    return (size_t)MODEL_TOTAL_BYTES;
}
