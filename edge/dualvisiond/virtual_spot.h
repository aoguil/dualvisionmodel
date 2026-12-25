#ifndef DV_VIRTUAL_SPOT_H
#define DV_VIRTUAL_SPOT_H

/*
 * Board-side Virtual Optical Spot (v56 CAD-proxy) & Zero-Light Closed-Loop Follower.
 *
 * Moves 100% of `/virtual-spot` computation and zero-light gimbal following onto
 * RV1126B `dualvisiond` so the web UI is purely a display + start/stop/target switch.
 *
 * Hard safety invariants:
 * - Light output is ALWAYS hardcoded OFF (red_on=false, ir_on=false, red_ma=0, ir_ma=0).
 * - Starts DISARMED (active=false, state="IDLE") until explicitly armed.
 * - Immediately disarms & sends safe motor-off release on stop, E-STOP, signal shutdown,
 *   or AA55 link loss.
 */

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "aa55_follow.h"
#include "dv_types.h"
#include "voa_shadow.h"
#include "../nir25/nir25.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DV_VSPOT_TRI_COUNT 34u

typedef struct dv_vspot_eval_result {
    bool ok;
    char status[32];                /* OK | NO_SURFACE | NO_INTERSECTION | INVALID_DATA */
    char mesh_mode[24];             /* canonical | convex_fallback | none */
    int valid_triangle_count;
    int valid_3d_point_count;

    /* Stereo face distance summary */
    int valid_face_points;
    bool has_face_z;
    double face_z_mm;
    double face_euclid_mm;
    bool has_p6_z;
    double p6_z_mm;
    bool has_p12_z;
    double p12_z_mm;

    /* Ray & reference point in CAM0 frame */
    double ray_origin_cam0_mm[3];
    double ray_dir_cam0[3];
    double ray_ref_z_mm;
    bool has_ray_ref_uv;
    double ray_ref_cam0_uv[2];
    double ray_ref_cam1_uv[2];

    /* Surface intersection spot (valid iff ok == true) */
    double spot_cam0_mm[3];
    bool has_spot_base;
    double spot_base_mm[3];
    double forward_distance_mm;
    int hit_tri[3];
    bool has_hit_tri;
    int nearest_landmark_idx;       /* -1 if none */
    double nearest_landmark_dist_mm;
    bool has_dist_p12;
    double dist_to_p12_mm;
    bool has_dist_p6;
    double dist_to_p6_mm;
    bool has_spot_uv;
    double spot_cam0_uv[2];
    double spot_cam1_uv[2];
} dv_vspot_eval_result_t;

typedef struct dv_vspot_follow_status {
    bool active;
    char state[16];                 /* IDLE | STARTING | TRACKING | DEADBAND | HOLDING | ERROR */
    int target_idx;
    bool zero_light_enforced;       /* Always true */
    bool has_err;
    double err_yaw_deg;
    double err_pitch_deg;
    bool has_cmd;
    double cmd_yaw_deg;
    double cmd_pitch_deg;
    char target_source[24];         /* stereo_3d | mono_depth_hold | none */
    char last_error[128];
} dv_vspot_follow_status_t;

typedef struct dv_vspot_pitch_diag_rec {
    uint64_t calc_seq;
    uint64_t stereo_pair_id;
    uint64_t status_seq;
    int target_idx;
    uint8_t p6_raw_source;          /* Raw nir25_point_source: 0=MISSING, 1=TRIANGULATED, 2=TEMPLATE_FILLED */
    char p6_source[24];             /* triangulated | template_filled | mono_depth_hold | missing */
    char target_source[24];         /* triangulated | template_filled | mono_depth_hold | missing */
    char cam0_ts_source[32];
    char cam1_ts_source[32];
    bool cam0_ts_replaced;
    bool cam1_ts_replaced;
    uint64_t cam0_ts_us;
    uint64_t cam1_ts_us;
    uint64_t eval_ts_us;
    bool has_err_pitch;
    double err_pitch_deg;           /* Signed visual pitch error (+up * pitch_sign) */
    double base_act_pitch_deg;      /* Readback pitch used as base for this calculation */
    uint64_t base_act_rx_ts_us;     /* UART receive timestamp of that readback */
    bool has_calc_pitch;
    double calc_pitch_deg;          /* RV calculated pitch target before UART quantization */
    char follow_state[16];          /* TRACKING | DEADBAND | HOLDING | ERROR */
    bool uart_sent;
    uint32_t uart_tx_count;
    int16_t uart_pitch_x10;         /* Quantized int16 (0.1 deg units) actually written to UART */
    uint64_t uart_tx_ts_us;         /* First actual UART write timestamp (CLOCK_MONOTONIC us) */
    uint64_t uart_last_tx_ts_us;    /* Last actual UART write timestamp if resent */
    char not_sent_reason[32];       /* Empty if uart_sent==true, else explicit reason */
} dv_vspot_pitch_diag_rec_t;

typedef struct dv_vspot_pitch_diag {
    pthread_mutex_t mu;             /* Strict leaf lock; zero disk I/O during control loop */
    bool mu_init;
    bool enabled;
    char out_path[DV_MAX_PATH_LEN];
    size_t max_records;
    size_t count;
    uint64_t dropped_overflow;
    uint64_t next_calc_seq;
    dv_vspot_pitch_diag_rec_t *recs;
} dv_vspot_pitch_diag_t;

typedef struct dv_vspot_follower {
    pthread_mutex_t mu;
    bool mu_init;
    dv_voa_mac_baseline_cfg_t cfg;
    bool active;
    int target_idx;
    bool has_last_z;
    double last_z_mm;
    uint64_t last_z_us;
    bool has_prev_cmd;
    double prev_cmd_yaw_deg;
    double prev_cmd_pitch_deg;
    uint64_t lost_since_us;
    uint64_t last_triangulated_us;
    uint64_t patrol_start_us;
    uint64_t patrol_last_us;
    uint64_t patrol_catch_until_us;
    double patrol_yaw_deg;
    double patrol_pitch_deg;
    double patrol_target_pitch_deg;
    double patrol_accum_yaw_deg;
    int patrol_turns;
    int patrol_dir;
    bool has_exit_hint;
    uint64_t last_seen_us;
    double last_world_yaw_deg;
    double last_world_pitch_deg;
    double exit_vel_yaw_dps;
    double exit_vel_pitch_dps;
    double last_err_yaw_deg;
    double last_err_pitch_deg;
    dv_vspot_follow_status_t status;
    dv_vspot_pitch_diag_t *pitch_diag; /* Opt-in, default NULL (disabled) */
} dv_vspot_follower_t;

/* Canonical 34 face+neck triangles matching FACE_NECK_25PT_TRIANGLES. */
static inline const uint8_t (*dv_vspot_triangles(size_t *out_count))[3] {
    static const uint8_t kTris[DV_VSPOT_TRI_COUNT][3] = {
        /* Nose bridge & mid-face */
        {4, 0, 5},   {4, 2, 5},   {5, 0, 7},   {5, 2, 8},
        {5, 7, 6},   {5, 8, 6},   {6, 7, 11},  {6, 8, 11},
        /* Cheeks & zygomatic */
        {0, 1, 13},  {0, 13, 7},  {2, 3, 14},  {2, 14, 8},
        {7, 13, 9},  {7, 9, 11},  {8, 14, 10}, {8, 10, 11},
        /* Lower face / mouth / chin */
        {11, 9, 12}, {11, 10, 12}, {13, 15, 9}, {9, 15, 12},
        {14, 17, 10}, {10, 17, 12},
        /* Ears / temples */
        {1, 16, 15}, {1, 15, 13}, {3, 18, 17}, {3, 17, 14},
        /* Neck */
        {12, 21, 20}, {12, 22, 20}, {20, 21, 19}, {20, 22, 19},
        {21, 23, 19}, {22, 24, 19}, {15, 21, 12}, {17, 22, 12}
    };
    if (out_count) *out_count = DV_VSPOT_TRI_COUNT;
    return kTris;
}

/* Returns true iff idx is in {4, 6, 9, 10, 11, 12, 13, 14}. */
static inline bool dv_vspot_target_allowed(int idx) {
    switch (idx) {
        case 4:
        case 6:
        case 9:
        case 10:
        case 11:
        case 12:
        case 13:
        case 14:
            return true;
        default:
            return false;
    }
}

/* UTF-8 landmark label for P0..P24 (e.g. "P6 鼻尖"). */
static inline const char *dv_vspot_landmark_label(int idx) {
    static const char *const kLabels[NIR25_POINT_COUNT] = {
        "P0 \xe5\xb7\xa6\xe5\x86\x85\xe7\x9c\xbc\xe8\xa7\x92",
        "P1 \xe5\xb7\xa6\xe5\xa4\x96\xe7\x9c\xbc\xe8\xa7\x92",
        "P2 \xe5\x8f\xb3\xe5\x86\x85\xe7\x9c\xbc\xe8\xa7\x92",
        "P3 \xe5\x8f\xb3\xe5\xa4\x96\xe7\x9c\xbc\xe8\xa7\x92",
        "P4 \xe9\xbc\xbb\xe6\xa0\xb9",
        "P5 \xe9\xbc\xbb\xe6\xa2\x81\xe4\xb8\xad\xe7\x82\xb9",
        "P6 \xe9\xbc\xbb\xe5\xb0\x96",
        "P7 \xe5\xb7\xa6\xe9\xbc\xbb\xe7\xbf\xbc",
        "P8 \xe5\x8f\xb3\xe9\xbc\xbb\xe7\xbf\xbc",
        "P9 \xe5\xb7\xa6\xe5\x98\xb4\xe8\xa7\x92",
        "P10 \xe5\x8f\xb3\xe5\x98\xb4\xe8\xa7\x92",
        "P11 \xe4\xb8\x8a\xe5\x94\x87\xe4\xb8\xad\xe7\x82\xb9",
        "P12 \xe4\xb8\x8b\xe5\xb7\xb4\xe5\xb0\x96",
        "P13 \xe5\xb7\xa6\xe9\xa2\xa7\xe9\xaa\xa8",
        "P14 \xe5\x8f\xb3\xe9\xa2\xa7\xe9\xaa\xa8",
        "P15 \xe5\xb7\xa6\xe8\x80\xb3\xe5\xb1\x8f",
        "P16 \xe5\xb7\xa6\xe8\x80\xb3\xe4\xb8\x8a\xe7\xbc\x98",
        "P17 \xe5\x8f\xb3\xe8\x80\xb3\xe5\xb1\x8f",
        "P18 \xe5\x8f\xb3\xe8\x80\xb3\xe4\xb8\x8a\xe7\xbc\x98",
        "P19 \xe8\x83\xb8\xe9\xaa\xa8\xe5\x88\x87\xe8\xbf\xb9",
        "P20 \xe9\xa2\x88\xe5\x89\x8d\xe4\xb8\xad\xe7\x82\xb9",
        "P21 \xe5\xb7\xa6\xe4\xb8\x8a\xe9\xa2\x88\xe4\xbe\xa7",
        "P22 \xe5\x8f\xb3\xe4\xb8\x8a\xe9\xa2\x88\xe4\xbe\xa7",
        "P23 \xe5\xb7\xa6\xe9\xa2\x88\xe8\x82\xa9\xe4\xba\xa4\xe7\x95\x8c",
        "P24 \xe5\x8f\xb3\xe9\xa2\x88\xe8\x82\xa9\xe4\xba\xa4\xe7\x95\x8c"
    };
    if (idx < 0 || idx >= (int)NIR25_POINT_COUNT) {
        return "UNKNOWN";
    }
    return kLabels[idx];
}

typedef struct dv_vspot_optical_axis {
    bool calibrated;
    double ray_origin_cam0_mm[3];
    double ray_dir_cam0[3];
    double stereo_baseline_mm;
    char calib_id[32];
    char session_id[64];
    char verdict[24];
    char source[24]; /* "calibrated" | "cad_proxy_v56" */
} dv_vspot_optical_axis_t;

void dv_vspot_optical_axis_default(dv_vspot_optical_axis_t *out);
void dv_vspot_get_optical_axis(dv_vspot_optical_axis_t *out);
void dv_vspot_set_optical_axis(const dv_vspot_optical_axis_t *axis);
bool dv_vspot_load_optical_axis_json(const char *path,
                                     const nir25_calibration_t *calib,
                                     dv_vspot_optical_axis_t *out,
                                     char *err_buf,
                                     size_t err_cap);

/* Pure board-side evaluation of virtual optical spot (calibrated or v56 CAD-proxy) on 25-pt surface. */
void dv_vspot_eval(const dv_status_snapshot_t *snap,
                   const nir25_calibration_t *calib,
                   dv_vspot_eval_result_t *out);

/* Thread-safe lifecycle & control for board-side zero-light virtual spot follower. */
void dv_vspot_follow_init(dv_vspot_follower_t *f, const dv_voa_mac_baseline_cfg_t *cfg_opt);
void dv_vspot_follow_apply_optical_axis(dv_vspot_follower_t *f, const dv_vspot_optical_axis_t *axis);
void dv_vspot_follow_destroy(dv_vspot_follower_t *f, aa55_link *aa);

bool dv_vspot_follow_start(dv_vspot_follower_t *f, int target_idx, dv_vspot_follow_status_t *out);
void dv_vspot_follow_stop(dv_vspot_follower_t *f, aa55_link *aa, dv_vspot_follow_status_t *out);
bool dv_vspot_follow_set_target(dv_vspot_follower_t *f, int target_idx, dv_vspot_follow_status_t *out);
void dv_vspot_follow_get_status(dv_vspot_follower_t *f, dv_vspot_follow_status_t *out);

/* Opt-in bounded in-memory Pitch diagnostic logger (default OFF, zero runtime disk I/O).
 * Correlates each board calculation (calc_seq) with actual quantized UART transmission. */
bool dv_vspot_pitch_diag_init(dv_vspot_pitch_diag_t *d, const char *out_path, size_t max_records);
void dv_vspot_pitch_diag_attach(dv_vspot_follower_t *f, dv_vspot_pitch_diag_t *d, aa55_link *aa);
bool dv_vspot_pitch_diag_flush_and_destroy(dv_vspot_pitch_diag_t *d);

/* Execute one closed-loop board-side zero-light step from latest vision snapshot.
 * Strictly enforces red_on=false, ir_on=false, red_ma=0, ir_ma=0 on every write. */
void dv_vspot_follow_step(dv_vspot_follower_t *f,
                          const dv_status_snapshot_t *snap,
                          const nir25_calibration_t *calib,
                          uint64_t now_us,
                          aa55_link *aa);

#ifdef __cplusplus
}
#endif

#endif /* DV_VIRTUAL_SPOT_H */
