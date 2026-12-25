#ifndef DUALVISION_VOA_SHADOW_H
#define DUALVISION_VOA_SHADOW_H

/*
 * Independent C99 RV1126B Shadow Virtual Optical Axis (VOA) Calculation Module.
 *
 * SHADOW / DIAGNOSTIC ONLY ("只算不发"):
 * - Defaults to disabled (`cfg.enabled = false`).
 * - Never writes to UART, motors, light emitters, or any live control output.
 * - Never auto-switches target landmark (only explicitly selected P6 or P12).
 * - Never substitutes camera +Z when CAD emitter direction is missing.
 * - Never treats receive timestamps as exposure timestamps.
 * - Never reuses previous frame's candidate angles on invalid/dropped frames.
 *
 * Coordinate Conventions (right-handed, millimeters, degrees, monotonic microseconds):
 * - Base frame (B): stationary gimbal base. At (yaw_mech=0, pitch_mech=0),
 *   +X right, +Y down, +Z forward.
 * - Panel frame (H): rotates with gimbal head relative to Base (B):
 *     yaw_mech_deg   = yaw_sign_right * (act_yaw_deg   - yaw_zero_deg)
 *     pitch_mech_deg = pitch_sign_up  * (act_pitch_deg - pitch_zero_deg)
 *     R_BH(yaw, pitch) = R_y(yaw_mech_rad) * R_x(+pitch_mech_rad)
 *   so +yaw_mech rotates +Z toward +X (right) and +pitch_mech rotates +Z toward -Y (up).
 *   Axis order: Yaw (around Base +Y) outer, Pitch (around Panel +X) inner.
 * - CAM0 frame (C0): rigidly mounted on Panel (H) via CAD (R_HC0, t_HC0_mm):
 *     p_H = R_HC0 * p_C0 + t_HC0_mm
 *     p_B = R_BH * p_H + pivot_in_base_mm
 * - Virtual optical axis in Panel (H):
 *     origin = emitter_origin_panel_mm, unit direction = emitter_dir_panel
 *     p_ray_B(t) = R_BH * (emitter_origin_panel_mm + t * emitter_dir_panel) + pivot_in_base_mm, t > 0
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DV_VOA_TARGET_P6_NOSE_TIP 6
#define DV_VOA_TARGET_P12_CHIN_TIP 12
#define DV_VOA_MAX_ANGLE_SAMPLES 8

typedef enum dv_voa_ts_semantics {
    DV_VOA_TS_UNKNOWN = 0,
    DV_VOA_TS_RECEIVE_ONLY = 1,       /* Rejected: receive time must NOT masquerade as exposure time */
    DV_VOA_TS_EXPOSURE_MONOTONIC = 2  /* Verified CLOCK_MONOTONIC hardware/sampling timestamp */
} dv_voa_ts_semantics_t;

typedef enum dv_voa_status {
    DV_VOA_STATUS_DISABLED = 0,
    DV_VOA_STATUS_VALID = 1,
    DV_VOA_STATUS_REJECTED = 2,
    DV_VOA_STATUS_UNREACHABLE = 3,
    DV_VOA_STATUS_OUT_OF_RANGE = 4
} dv_voa_status_t;

enum dv_voa_reject_bit {
    DV_VOA_REJ_NONE = 0u,
    DV_VOA_REJ_DISABLED = 1u << 0,
    DV_VOA_REJ_INVALID_TARGET = 1u << 1,
    DV_VOA_REJ_DUPLICATE_FRAME = 1u << 2,
    DV_VOA_REJ_NOT_STEREO_OBS = 1u << 3,
    DV_VOA_REJ_INVALID_COORD = 1u << 4,
    DV_VOA_REJ_TIMESTAMP_INVALID = 1u << 5,
    DV_VOA_REJ_TIME_SEMANTICS_UNVERIFIED = 1u << 6,
    DV_VOA_REJ_RECEIVE_TIME_NOT_EXPOSURE = 1u << 7,
    DV_VOA_REJ_PAIR_SKEW = 1u << 8,
    DV_VOA_REJ_FRAME_STALE = 1u << 9,
    DV_VOA_REJ_ANGLE_MISSING = 1u << 10,
    DV_VOA_REJ_ANGLE_LINK_DOWN = 1u << 11,
    DV_VOA_REJ_ANGLE_STALE = 1u << 12,
    DV_VOA_REJ_ANGLE_TIME_MISMATCH = 1u << 13,
    DV_VOA_REJ_INTER_EXPOSURE_ROT = 1u << 14,
    DV_VOA_REJ_CAD_MISSING_EMITTER_ORIGIN = 1u << 15,
    DV_VOA_REJ_CAD_MISSING_EMITTER_DIR = 1u << 16,
    DV_VOA_REJ_CAD_MISSING_CAM0 = 1u << 17,
    DV_VOA_REJ_CAD_MISSING_AXES = 1u << 18,
    DV_VOA_REJ_CAD_INVALID_GEOM = 1u << 19,
    DV_VOA_REJ_SOLVER_UNREACHABLE = 1u << 20,
    DV_VOA_REJ_OUT_OF_RANGE = 1u << 21,
    DV_VOA_REJ_ANGLE_COVERAGE_INSUFFICIENT = 1u << 22,
    DV_VOA_REJ_CAD_NOT_EXPLICIT = 1u << 23
};

typedef struct dv_voa_cad {
    bool explicit_cad_loaded;          /* Must be true for formal candidates; test defaults leave this false */
    bool has_emitter_origin;
    double emitter_origin_panel_mm[3];
    bool has_emitter_dir;
    double emitter_dir_panel[3];       /* Must be explicitly supplied unit vector; never defaults to +Z */
    bool has_cam0_extrinsics;
    double cam0_in_panel_mm[3];
    double cam0_rot_panel_from_cam0[9]; /* Row-major 3x3 proper SO(3) */
    bool has_axis_geometry;
    double pivot_in_base_mm[3];
    double yaw_axis_base[3];           /* Expected (0, 1, 0) in Base frame */
    double pitch_axis_panel[3];        /* Expected (1, 0, 0) in Panel frame */
    int yaw_sign_right;                /* +1 or -1 */
    int pitch_sign_up;                 /* +1 or -1 */
    double yaw_zero_deg;
    double pitch_zero_deg;
    double yaw_limits_deg[2];          /* [min, max] in motor encoder deg */
    double pitch_limits_deg[2];        /* [min, max] in motor encoder deg */
} dv_voa_cad_t;

typedef struct dv_voa_angle_sample {
    uint64_t timestamp_us;
    dv_voa_ts_semantics_t ts_semantics;
    double yaw_deg;
    double pitch_deg;
    bool link_ok;
} dv_voa_angle_sample_t;

typedef struct dv_voa_shadow_config {
    bool enabled;                      /* Defaults to false ("板端只算不发" shadow switch) */
    int target_id;                     /* Explicitly 6 (P6) or 12 (P12); defaults to 6 */
    uint64_t max_pair_skew_us;         /* Default 20000 us (20 ms) */
    uint64_t max_frame_age_us;         /* Default 120000 us (120 ms) */
    uint64_t max_angle_age_us;         /* Default 70000 us (70 ms) */
    uint64_t max_angle_mismatch_us;    /* Default 35000 us (35 ms) */
    double max_inter_exposure_rot_deg; /* Default 0.05 deg */
    bool motion_comp_verified;         /* Default false */
    double min_valid_z_mm;             /* Default 200.0 mm */
    double max_valid_z_mm;             /* Default 1500.0 mm */
} dv_voa_shadow_config_t;

typedef struct dv_voa_shadow_input {
    uint32_t frame_seq;
    int target_id;                     /* Must match cfg.target_id (no silent auto-switch) */
    uint8_t point_source;              /* Must be NIR25_SOURCE_TRIANGULATED (1) */
    double target_xyz_cam0_mm[3];
    uint64_t cam0_ts_us;
    uint64_t cam1_ts_us;
    uint64_t eval_ts_us;
    dv_voa_ts_semantics_t frame_ts_semantics;
    dv_voa_angle_sample_t angle_samples[DV_VOA_MAX_ANGLE_SAMPLES];
    size_t angle_sample_count;
} dv_voa_shadow_input_t;

typedef struct dv_voa_shadow_state {
    bool has_last_seq;
    uint32_t last_frame_seq;
} dv_voa_shadow_state_t;

typedef struct dv_voa_shadow_result {
    bool valid;                        /* True ONLY when status == DV_VOA_STATUS_VALID */
    dv_voa_status_t status;
    uint32_t reject_mask;
    uint32_t frame_seq;
    int target_id;
    uint8_t point_source;
    double pair_skew_ms;
    double angle_skew_ms;
    double inter_exposure_rot_deg;
    double compute_us;
    double optical_err_yaw_deg;        /* Instantaneous virtual-axis aim error (+right * yaw_sign) */
    double optical_err_pitch_deg;      /* Instantaneous virtual-axis aim error (+up * pitch_sign) */
    double candidate_yaw_deg;          /* Diagnostic-only candidate absolute motor angle (NAN if !valid) */
    double candidate_pitch_deg;        /* Diagnostic-only candidate absolute motor angle (NAN if !valid) */
    double matched_act_yaw_deg;        /* Interpolated/matched motor yaw at frame midpoint */
    double matched_act_pitch_deg;      /* Interpolated/matched motor pitch at frame midpoint */
    double target_base_mm[3];          /* Target transformed to Base frame B */
    double aim_residual_mm;            /* Ray-to-target 3D residual at candidate angles */
} dv_voa_shadow_result_t;

/* Default shadow config: enabled=false, target_id=6 (P6 nose tip). */
void dv_voa_shadow_config_default(dv_voa_shadow_config_t *cfg);

/*
 * Test-only v56 CAD fixture: fills mechanical proxy values with +Z and 0 deg zeros,
 * leaving `explicit_cad_loaded = false` so formal evaluation rejects it unless a caller
 * explicitly loads/confirms a CAD configuration.
 */
void dv_voa_cad_v56_test_default(dv_voa_cad_t *cad);

/* Reset state (clears frame sequence history). */
void dv_voa_shadow_state_init(dv_voa_shadow_state_t *st);

/* Validate CAD geometry; returns reject bitmask (0 if complete and valid). */
uint32_t dv_voa_validate_cad(const dv_voa_cad_t *cad);

/* Evaluate one frame in shadow mode (pure computation, zero side effects on hardware). */
void dv_voa_shadow_eval(
    dv_voa_shadow_state_t *st,
    const dv_voa_shadow_config_t *cfg,
    const dv_voa_cad_t *cad,
    const dv_voa_shadow_input_t *in,
    dv_voa_shadow_result_t *out
);

/* Format reject bitmask into comma-separated reason tokens. */
void dv_voa_reject_mask_to_str(uint32_t mask, char *buf, size_t buf_size);
const char *dv_voa_status_to_str(dv_voa_status_t st);

/*
 * Track A Mac-Baseline Parity Interface:
 * Reproduces current `src/dualvision/virtual_spot_follow.py::compute_virtual_axis_aim_step`
 * (worktree HEAD 62c5d3e: kp=1.0, min_step_deg=0.50, deadband_enter=0.25, deadband_exit=0.45,
 * max_step_deg=10.0, yaw=[-55, 55], pitch=[2, 42], ray_origin=(27.5, 3.1, -2.4)).
 */
typedef struct dv_voa_mac_baseline_cfg {
    int yaw_sign_right;
    int pitch_sign_up;
    double kp;
    double min_step_deg;
    double deadband_enter_deg;
    double deadband_exit_deg;
    double max_step_deg;
    double yaw_min_deg;
    double yaw_max_deg;
    double pitch_min_deg;
    double pitch_max_deg;
    double min_valid_z_mm;
    double max_valid_z_mm;
    double ray_origin_cam0_mm[3];
    double ray_dir_cam0[3]; /* Unit vector in CAM0 frame (+Z forward); default (0, 0, 1) */
} dv_voa_mac_baseline_cfg_t;

typedef struct dv_voa_mac_baseline_out {
    char state[16]; /* TRACKING | DEADBAND | HOLDING */
    double cmd_yaw_deg;
    double cmd_pitch_deg;
    bool has_err;
    double err_yaw_deg;
    double err_pitch_deg;
} dv_voa_mac_baseline_out_t;

void dv_voa_mac_baseline_cfg_default(dv_voa_mac_baseline_cfg_t *cfg);
void dv_voa_mac_baseline_step(
    const dv_voa_mac_baseline_cfg_t *cfg,
    double act_yaw_deg,
    double act_pitch_deg,
    bool has_target,
    const double target_cam0_mm[3],
    bool has_prev_cmd,
    double prev_cmd_yaw_deg,
    double prev_cmd_pitch_deg,
    bool was_in_deadband,
    dv_voa_mac_baseline_out_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* DUALVISION_VOA_SHADOW_H */
