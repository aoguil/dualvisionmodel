#ifndef DV_TRACKER_CORE_H
#define DV_TRACKER_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../gimbal/gb01.h"
#include "../nir25/nir25.h"
#include "dv_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DV_REQUIRED_LOCK_FRAMES 5u

typedef struct dv_one_euro {
    double min_cutoff;
    double beta;
    double derivative_cutoff;
    bool initialized;
    double prev[3];
    double value[3];
    double velocity[3];
    double last_ts_s;
} dv_one_euro_t;

typedef struct dv_kalman3d {
    bool initialized;
    double x[6];        /* [px, py, pz, vx, vy, vz] in mm and mm/s */
    double P[6][6];     /* covariance */
    double process_var; /* acceleration variance (mm/s^2)^2 */
    double meas_var;    /* measurement variance mm^2 */
    double last_ts_s;
} dv_kalman3d_t;

typedef struct dv_tracker_cfg {
    char calib_dvsc_path[DV_MAX_PATH_LEN];
    char skull_json_path[DV_MAX_PATH_LEN];
    char profile_name[DV_MAX_NAME_LEN];
    double max_epipolar_px;      /* default: 5.0 */
    double min_ray_angle_deg;    /* default: 1.5 */
    double min_confidence;       /* default: 0.35 */
    double max_pair_skew_ms;     /* default: 25.0 */
    double max_frame_age_ms;     /* default: 80.0 */
    double spot_reff_mm;         /* default: 25.0 */
    double post_eval_delay_s;    /* default: 0.035 */
    double live_rmse_limit_px;   /* visual SOFT_3D vs JUMP gate (C99 laser safety stays 4.0 px) */
    uint8_t initial_target_id;   /* enum nir25_target_id */
    bool beam_verified;          /* false until calibrated hand-eye verified */
    double det_refresh_hz;       /* periodic RetinaFace refresh while locked, default: 2.0 */
    gb01_hand_eye_t hand_eye;
    bool hand_eye_valid;
    bool measured_roi_only;
} dv_tracker_cfg_t;

typedef struct dv_tracker dv_tracker_t;

/* Pure math helpers exposed for golden Python-vs-C99 parity unit tests */
void dv_one_euro_init(dv_one_euro_t *f, double min_cutoff, double beta, double derivative_cutoff);
void dv_one_euro_reset(dv_one_euro_t *f);
bool dv_one_euro_update(dv_one_euro_t *f, const double in_xyz[3], double ts_s, double out_xyz[3]);

void dv_kalman3d_init(dv_kalman3d_t *k, double process_var, double meas_var);
void dv_kalman3d_reset(dv_kalman3d_t *k);
void dv_kalman3d_update(dv_kalman3d_t *k, const double meas_xyz[3], double ts_s,
                        double out_xyz[3], double out_vel[3]);
bool dv_kalman3d_predict(const dv_kalman3d_t *k, double horizon_s, double out_xyz[3]);

/* Tracker lifecycle & runtime */
dv_tracker_t *dv_tracker_create(const dv_tracker_cfg_t *cfg);
void dv_tracker_destroy(dv_tracker_t *t);
void dv_tracker_set_target(dv_tracker_t *t, uint8_t target_id);
bool dv_tracker_load_skull_json(dv_tracker_t *t, const char *json_path, const char *profile_name);
void dv_tracker_clear_personal_skull(dv_tracker_t *t);

/* Returns current ROI hints & whether full detector should run on cam0/cam1 this frame */
void dv_tracker_next_hints(const dv_tracker_t *t,
                           uint64_t now_us,
                           dv_roi_box_t *cam0_hint,
                           bool *cam0_force_det,
                           dv_roi_box_t *cam1_hint,
                           bool *cam1_force_det);

/* Processes one synchronized pair of 2D detections -> in-process nir25 + S0-S3 + gb01 frame.
 * Populates *out_snapshot and (if out_gb01_frame != NULL) encodes the 24-byte GB01 frame.
 */
void dv_tracker_step(dv_tracker_t *t,
                     const dv_view_landmarks_t *cam0,
                     const dv_view_landmarks_t *cam1,
                     uint64_t eval_ts_us,
                     double sync_delta_ms,
                     const char *detector_name,
                     const dv_stage_timing_t *timing,
                     dv_status_snapshot_t *out_snapshot,
                     uint8_t out_gb01_frame[GB01_FRAME_BYTES]);

/* STM32 UART bridge (implemented in edge/dualvisiond/stm32_uart.c) */
typedef struct dv_stm32_uart dv_stm32_uart_t;
dv_stm32_uart_t *dv_stm32_open(const char *tty_path, int baud);
int dv_stm32_send_gb01(dv_stm32_uart_t *u, const uint8_t frame[GB01_FRAME_BYTES]);
void dv_stm32_close(dv_stm32_uart_t *u);

#ifdef __cplusplus
}
#endif

#endif /* DV_TRACKER_CORE_H */
