/* UNTESTED ESP-IDF 100 Hz flight-control skeleton for ESP32-S3.
 *
 * SAFETY:
 *   1. Remove all propellers before flashing or bench-testing.
 *   2. Wire an independent radio kill-switch channel in kill_switch_engaged().
 *      The stub below returns true (DISARMED) so motors stay at zero until you
 *      implement your receiver driver and test on a tether.
 */

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "nn.h"

#define CONTROL_LOOP_HZ 100
#define CONTROL_PERIOD_MS (1000 / CONTROL_LOOP_HZ)

static const char *TAG = "drone_brain";

typedef struct {
    float ax_mps2;
    float ay_mps2;
    float az_mps2;
    float gx_rad_s;
    float gy_rad_s;
    float gz_rad_s;
} imu_sample_t;

typedef struct {
    float roll_rad;
    float pitch_rad;
    float yaw_rate_rad_s;
    float throttle; /* [0.0, 1.0] direct pilot collective throttle */
} pilot_setpoint_t;

static inline float clampf(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

/* --------------------------------------------------------------------------
 * Hardware stubs: TODO — replace with your ESP32-S3 board drivers.
 * -------------------------------------------------------------------------- */

static bool kill_switch_engaged(void) {
    /* TODO(user): Read your independent radio kill-switch channel (CRSF/SBUS/ESP-NOW)
     * and also return true on radio failsafe / packet timeout.
     * Kept true by default so unmodified starter code NEVER spins motors. */
    return true;
}

static void motors_zero(void) {
    /* TODO(user): Immediately cut all motor PWM / DShot outputs to zero. */
}

static bool imu_read(imu_sample_t *out) {
    /* TODO(user): Read your ICM-42688 or MPU-6050 over SPI/I2C in body frame:
     *   +X forward, +Y left, +Z up (flat on desk -> az_mps2 ~= +9.81f).
     * Convert raw counts to m/s^2 and rad/s before returning true. */
    memset(out, 0, sizeof(*out));
    out->az_mps2 = 9.80665f;
    return false;
}

static bool setpoints_read(pilot_setpoint_t *out) {
    /* TODO(user): Fill roll/pitch angle targets (rad), yaw-rate target (rad/s),
     * and collective throttle [0.0, 1.0] from your radio link. */
    memset(out, 0, sizeof(*out));
    return false;
}

static void motors_write(float cmd_roll,
                         float cmd_pitch,
                         float cmd_yaw,
                         float throttle) {
    /* TODO(user): Mix normalized [-1.0, 1.0] axis commands + throttle into your
     * airframe's motor or flapping-wing actuators and write hardware PWM/DShot. */
    (void)cmd_roll;
    (void)cmd_pitch;
    (void)cmd_yaw;
    (void)throttle;
}

/* --------------------------------------------------------------------------
 * 100 Hz closed-loop inference task
 * -------------------------------------------------------------------------- */

static void control_loop_task(void *arg) {
    (void)arg;

    float imu_window[ATT_IN_DIM];
    memset(imu_window, 0, sizeof(imu_window));
    int warm_frames = 0;

    TickType_t last_wake = xTaskGetTickCount();
    const TickType_t period_ticks = pdMS_TO_TICKS(CONTROL_PERIOD_MS);

    for (;;) {
        vTaskDelayUntil(&last_wake, period_ticks);

        /* 1. Independent safety check ALWAYS runs first and cuts motors directly. */
        if (kill_switch_engaged()) {
            motors_zero();
            continue;
        }

        /* 2. Read 6-axis IMU sample; cut motors on sensor read fault. */
        imu_sample_t imu;
        if (!imu_read(&imu)) {
            motors_zero();
            continue;
        }

        /* 3. Slide 10-frame IMU window (oldest -> newest) and append latest frame. */
        memmove(&imu_window[0],
                &imu_window[ATT_IMU_CHANNELS],
                (ATT_IN_DIM - ATT_IMU_CHANNELS) * sizeof(float));
        float *latest = &imu_window[ATT_IN_DIM - ATT_IMU_CHANNELS];
        latest[0] = imu.ax_mps2;
        latest[1] = imu.ay_mps2;
        latest[2] = imu.az_mps2;
        latest[3] = imu.gx_rad_s;
        latest[4] = imu.gy_rad_s;
        latest[5] = imu.gz_rad_s;

        if (warm_frames < ATT_WINDOW) {
            warm_frames++;
            motors_zero();
            continue;
        }

        /* 4. Read pilot setpoints; cut motors on radio link fault. */
        pilot_setpoint_t sp;
        if (!setpoints_read(&sp)) {
            motors_zero();
            continue;
        }

        /* 5. Attitude estimator int8 MLP: IMU window -> [roll_rad, pitch_rad]. */
        float attitude_rad[ATT_OUT_DIM] = {0.0f, 0.0f};
        nn_estimate_attitude(imu_window, attitude_rad);

        /* 6. Controller int8 MLP: attitude error + gyro rates -> 3 axis commands. */
        const float ctrl_in[CTRL_IN_DIM] = {
            sp.roll_rad - attitude_rad[0],
            sp.pitch_rad - attitude_rad[1],
            sp.yaw_rate_rad_s - imu.gz_rad_s,
            imu.gx_rad_s,
            imu.gy_rad_s,
            imu.gz_rad_s,
        };
        float axis_cmd[CTRL_OUT_DIM] = {0.0f, 0.0f, 0.0f};
        nn_compute_control(ctrl_in, axis_cmd);

        /* 7. Re-check kill switch right before writing actuators. */
        if (kill_switch_engaged()) {
            motors_zero();
            continue;
        }

        motors_write(clampf(axis_cmd[0], -1.0f, 1.0f),
                     clampf(axis_cmd[1], -1.0f, 1.0f),
                     clampf(axis_cmd[2], -1.0f, 1.0f),
                     clampf(sp.throttle, 0.0f, 1.0f));
    }
}

void app_main(void) {
    motors_zero();
    ESP_LOGI(TAG,
             "Starting esp32-drone-brain 100 Hz loop (%u bytes of int8 model weights)",
             (unsigned)nn_total_weight_bytes());

    xTaskCreatePinnedToCore(
        control_loop_task,
        "ctrl_100hz",
        4096,
        NULL,
        configMAX_PRIORITIES - 2,
        NULL,
        1);
}
