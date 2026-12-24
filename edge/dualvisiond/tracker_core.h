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

/* Serialized with step(). All times are monotonic microseconds. Completion
 * must be explicit. The matched attitude is advisory, never an actuator command. */
enum dv_home_phase { DV_HOME_PHASE_NONE, DV_HOME_PHASE_OBSERVING, DV_HOME_PHASE_COMPLETE };
enum dv_attitude_ts_source {
    DV_ATT_TS_NONE = 0, DV_ATT_TS_UART_RX_ONLY = 1, DV_ATT_TS_ENCODER_SYNCED = 2
};
enum dv_hint_reject_reason {
    DV_HINT_OK, DV_HINT_NO_CAMERA, DV_HINT_NO_FACE, DV_HINT_AMBIGUOUS,
    DV_HINT_STALE_FRAME, DV_HINT_DISCONTINUOUS, DV_HINT_UNSYNCED,
    DV_HINT_NO_REFERENCE, DV_HINT_BAD_ATTITUDE, DV_HINT_SKEW, DV_HINT_LIMIT,
    DV_HINT_EXPIRED, DV_HINT_CONSUMED, DV_HINT_WRONG_EPOCH
};
enum dv_boot_plan {
    DV_BOOT_PLAN_WAIT_HOME_COMPLETE, DV_BOOT_PLAN_RELOCK_CURRENT,
    DV_BOOT_PLAN_LOOK_AT_HINT, DV_BOOT_PLAN_BOUNDED_PATROL, DV_BOOT_PLAN_STOP
};
#define DV_HOME_HINT_TTL_US UINT64_C(5000000)
#define DV_PATROL_TIMEOUT_US UINT64_C(10000000)

typedef struct dv_homing_hint {
    uint64_t camera_ts_us, attitude_ts_us;
    double yaw_deg, pitch_deg; /* legacy aliases of base coordinates */
    uint64_t home_epoch, hint_ttl_us;
    double base_yaw_deg, base_pitch_deg;
} dv_homing_hint_t;

typedef struct dv_boot_recovery_plan {
    enum dv_boot_plan plan;
    enum dv_home_phase phase;
    enum dv_hint_reject_reason hint_reject_reason;
    bool hint_valid, saved_sweep;
    unsigned patrol_round_trips;
    uint64_t home_epoch, home_start_ts_us, cam_ready_ts_us, home_complete_ts_us;
    uint64_t patrol_timeout_us;
    double yaw_min_deg, yaw_max_deg, pitch_min_deg, pitch_max_deg;
    dv_homing_hint_t hint;
} dv_boot_recovery_plan_t;

/* Start returns the session token. Report first wide capture before its step.
 * Supply the matched sample before each step. Angles describe the wide optical
 * axis in fixed base coordinates (positive right/up, zero roll). */
uint64_t dv_tracker_homing_start(dv_tracker_t *t, uint64_t start_ts_us);
void dv_tracker_homing_camera_ready(dv_tracker_t *t, uint64_t epoch, uint64_t ts_us);
void dv_tracker_homing_observe_attitude_ex(dv_tracker_t *t, uint64_t epoch, uint64_t ts_us,
    enum dv_attitude_ts_source source, bool frame_ref_established,
    double yaw_deg, double pitch_deg, bool valid);
void dv_tracker_homing_complete_epoch(dv_tracker_t *t, uint64_t epoch, uint64_t ts_us);
/* A miss at the hint and a no-hint search both explicitly begin the single
 * patrol. Report its end after one round trip. Inspection never starts motion. */
void dv_tracker_patrol_begin(dv_tracker_t *t, uint64_t epoch, uint64_t ts_us);
void dv_tracker_patrol_finished(dv_tracker_t *t, uint64_t epoch);
void dv_tracker_boot_recovery_plan(const dv_tracker_t *t, uint64_t now_us,
                                   bool current_view_has_target, dv_boot_recovery_plan_t *out);
void dv_tracker_homing_observe_attitude(dv_tracker_t *t, uint64_t attitude_ts_us,
                                        double yaw_deg, double pitch_deg, bool attitude_valid);
void dv_tracker_homing_complete(dv_tracker_t *t, uint64_t home_complete_ts_us);
bool dv_tracker_get_homing_hint(const dv_tracker_t *t, dv_homing_hint_t *hint);
int dv_tracker_wide_camera(const dv_tracker_t *t); /* -1 when inconclusive */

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
