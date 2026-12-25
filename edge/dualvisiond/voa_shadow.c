#define _POSIX_C_SOURCE 200809L

#include "voa_shadow.h"
#include "../nir25_contract.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double deg2rad(double d) { return d * (M_PI / 180.0); }
static inline double rad2deg(double r) { return r * (180.0 / M_PI); }
static inline double clamp_d(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline double round2(double v) { return rint(v * 100.0) / 100.0; }

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static bool finite3(const double v[3]) {
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

static double norm3(const double v[3]) {
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static double dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void mat3_mul_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

static void mat3_t_mul_vec(const double M[9], const double v[3], double out[3]) {
    out[0] = M[0] * v[0] + M[3] * v[1] + M[6] * v[2];
    out[1] = M[1] * v[0] + M[4] * v[1] + M[7] * v[2];
    out[2] = M[2] * v[0] + M[5] * v[1] + M[8] * v[2];
}

static void mat3_mul(const double A[9], const double B[9], double out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                             A[r * 3 + 1] * B[1 * 3 + c] +
                             A[r * 3 + 2] * B[2 * 3 + c];
        }
    }
}

static bool is_proper_so3(const double R[9]) {
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(R[i])) return false;
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = R[0 * 3 + r] * R[0 * 3 + c] +
                       R[1 * 3 + r] * R[1 * 3 + c] +
                       R[2 * 3 + r] * R[2 * 3 + c];
            double target = (r == c) ? 1.0 : 0.0;
            if (fabs(s - target) > 1e-5) return false;
        }
    }
    double det = R[0] * (R[4] * R[8] - R[5] * R[7]) -
                 R[1] * (R[3] * R[8] - R[5] * R[6]) +
                 R[2] * (R[3] * R[7] - R[4] * R[6]);
    return fabs(det - 1.0) <= 1e-5;
}

static void rot_panel_base_from_panel(double yaw_mech_rad, double pitch_mech_rad, double R_bh[9]) {
    double cy = cos(yaw_mech_rad), sy = sin(yaw_mech_rad);
    double cp = cos(pitch_mech_rad), sp = sin(pitch_mech_rad);
    double Ry[9] = {cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy};
    double Rx[9] = {1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp};
    mat3_mul(Ry, Rx, R_bh);
}

void dv_voa_shadow_config_default(dv_voa_shadow_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled = false; /* Shadow path defaults OFF */
    cfg->target_id = DV_VOA_TARGET_P6_NOSE_TIP;
    cfg->max_pair_skew_us = 20000u;
    cfg->max_frame_age_us = 120000u;
    cfg->max_angle_age_us = 70000u;
    cfg->max_angle_mismatch_us = 35000u;
    cfg->max_inter_exposure_rot_deg = 0.05;
    cfg->motion_comp_verified = false;
    cfg->min_valid_z_mm = 200.0;
    cfg->max_valid_z_mm = 1500.0;
}

void dv_voa_cad_v56_test_default(dv_voa_cad_t *cad) {
    if (!cad) return;
    memset(cad, 0, sizeof(*cad));
    /* Test-only default: NOT an explicit loaded CAD config; formal eval rejects until explicitly loaded. */
    cad->explicit_cad_loaded = false;
    cad->has_emitter_origin = true;
    cad->emitter_origin_panel_mm[0] = 0.3;
    cad->emitter_origin_panel_mm[1] = -26.25;
    cad->emitter_origin_panel_mm[2] = 6.0;

    cad->has_emitter_dir = true;
    cad->emitter_dir_panel[0] = 0.0;
    cad->emitter_dir_panel[1] = 0.0;
    cad->emitter_dir_panel[2] = 1.0;

    cad->has_cam0_extrinsics = true;
    cad->cam0_in_panel_mm[0] = -27.2;
    cad->cam0_in_panel_mm[1] = -29.35;
    cad->cam0_in_panel_mm[2] = 8.4;
    cad->cam0_rot_panel_from_cam0[0] = 1.0;
    cad->cam0_rot_panel_from_cam0[4] = 1.0;
    cad->cam0_rot_panel_from_cam0[8] = 1.0;

    cad->has_axis_geometry = true;
    cad->pivot_in_base_mm[0] = 0.0;
    cad->pivot_in_base_mm[1] = -124.0;
    cad->pivot_in_base_mm[2] = 0.0;
    cad->yaw_axis_base[0] = 0.0;
    cad->yaw_axis_base[1] = 1.0;
    cad->yaw_axis_base[2] = 0.0;
    cad->pitch_axis_panel[0] = 1.0;
    cad->pitch_axis_panel[1] = 0.0;
    cad->pitch_axis_panel[2] = 0.0;

    cad->yaw_sign_right = 1;
    cad->pitch_sign_up = 1;
    cad->yaw_zero_deg = 0.0;
    cad->pitch_zero_deg = 0.0;
    cad->yaw_limits_deg[0] = -55.0;
    cad->yaw_limits_deg[1] = 55.0;
    cad->pitch_limits_deg[0] = 2.0;
    cad->pitch_limits_deg[1] = 42.0;
}

void dv_voa_shadow_state_init(dv_voa_shadow_state_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

uint32_t dv_voa_validate_cad(const dv_voa_cad_t *cad) {
    if (!cad) {
        return DV_VOA_REJ_CAD_NOT_EXPLICIT |
               DV_VOA_REJ_CAD_MISSING_EMITTER_ORIGIN |
               DV_VOA_REJ_CAD_MISSING_EMITTER_DIR |
               DV_VOA_REJ_CAD_MISSING_CAM0 |
               DV_VOA_REJ_CAD_MISSING_AXES;
    }
    uint32_t mask = DV_VOA_REJ_NONE;
    if (!cad->explicit_cad_loaded) {
        mask |= DV_VOA_REJ_CAD_NOT_EXPLICIT;
    }
    if (!cad->has_emitter_origin) {
        mask |= DV_VOA_REJ_CAD_MISSING_EMITTER_ORIGIN;
    } else if (!finite3(cad->emitter_origin_panel_mm)) {
        mask |= DV_VOA_REJ_CAD_INVALID_GEOM;
    }

    if (!cad->has_emitter_dir) {
        mask |= DV_VOA_REJ_CAD_MISSING_EMITTER_DIR;
    } else if (!finite3(cad->emitter_dir_panel) || fabs(norm3(cad->emitter_dir_panel) - 1.0) > 1e-5) {
        mask |= DV_VOA_REJ_CAD_INVALID_GEOM;
    }

    if (!cad->has_cam0_extrinsics) {
        mask |= DV_VOA_REJ_CAD_MISSING_CAM0;
    } else if (!finite3(cad->cam0_in_panel_mm) || !is_proper_so3(cad->cam0_rot_panel_from_cam0)) {
        mask |= DV_VOA_REJ_CAD_INVALID_GEOM;
    }

    if (!cad->has_axis_geometry) {
        mask |= DV_VOA_REJ_CAD_MISSING_AXES;
    } else {
        if (!finite3(cad->pivot_in_base_mm) ||
            !finite3(cad->yaw_axis_base) || fabs(norm3(cad->yaw_axis_base) - 1.0) > 1e-5 ||
            !finite3(cad->pitch_axis_panel) || fabs(norm3(cad->pitch_axis_panel) - 1.0) > 1e-5 ||
            (cad->yaw_sign_right != 1 && cad->yaw_sign_right != -1) ||
            (cad->pitch_sign_up != 1 && cad->pitch_sign_up != -1) ||
            !isfinite(cad->yaw_zero_deg) || !isfinite(cad->pitch_zero_deg) ||
            !isfinite(cad->yaw_limits_deg[0]) || !isfinite(cad->yaw_limits_deg[1]) ||
            !isfinite(cad->pitch_limits_deg[0]) || !isfinite(cad->pitch_limits_deg[1]) ||
            !(cad->yaw_limits_deg[0] < cad->yaw_limits_deg[1]) ||
            !(cad->pitch_limits_deg[0] < cad->pitch_limits_deg[1])) {
            mask |= DV_VOA_REJ_CAD_INVALID_GEOM;
        }
        /* This module assumes canonical orthogonal Yaw=+Y (Base), Pitch=+X (Panel). */
        if (fabs(cad->yaw_axis_base[0]) > 1e-5 || fabs(cad->yaw_axis_base[1] - 1.0) > 1e-5 ||
            fabs(cad->yaw_axis_base[2]) > 1e-5 ||
            fabs(cad->pitch_axis_panel[0] - 1.0) > 1e-5 || fabs(cad->pitch_axis_panel[1]) > 1e-5 ||
            fabs(cad->pitch_axis_panel[2]) > 1e-5) {
            mask |= DV_VOA_REJ_CAD_INVALID_GEOM;
        }
    }
    return mask;
}

static void init_invalid_result(dv_voa_shadow_result_t *out, const dv_voa_shadow_input_t *in) {
    memset(out, 0, sizeof(*out));
    out->valid = false;
    out->status = DV_VOA_STATUS_REJECTED;
    out->reject_mask = DV_VOA_REJ_NONE;
    if (in) {
        out->frame_seq = in->frame_seq;
        out->target_id = in->target_id;
        out->point_source = in->point_source;
    }
    out->pair_skew_ms = NAN;
    out->angle_skew_ms = NAN;
    out->inter_exposure_rot_deg = NAN;
    out->optical_err_yaw_deg = NAN;
    out->optical_err_pitch_deg = NAN;
    out->candidate_yaw_deg = NAN;
    out->candidate_pitch_deg = NAN;
    out->matched_act_yaw_deg = NAN;
    out->matched_act_pitch_deg = NAN;
    out->target_base_mm[0] = NAN;
    out->target_base_mm[1] = NAN;
    out->target_base_mm[2] = NAN;
    out->aim_residual_mm = NAN;
}

static bool sample_angle_at(
    const dv_voa_angle_sample_t *sorted,
    size_t n,
    uint64_t t_us,
    double *yaw_out,
    double *pitch_out,
    uint64_t *mismatch_us_out
) {
    if (n == 0) return false;
    size_t before_idx = n;
    size_t after_idx = n;
    for (size_t i = 0; i < n; ++i) {
        if (sorted[i].timestamp_us <= t_us) before_idx = i;
        if (sorted[i].timestamp_us >= t_us && after_idx == n) after_idx = i;
    }
    if (before_idx < n && after_idx < n) {
        const dv_voa_angle_sample_t *s0 = &sorted[before_idx];
        const dv_voa_angle_sample_t *s1 = &sorted[after_idx];
        if (s0->timestamp_us == s1->timestamp_us) {
            *yaw_out = s0->yaw_deg;
            *pitch_out = s0->pitch_deg;
            *mismatch_us_out = 0u;
            return true;
        }
        uint64_t span = s1->timestamp_us - s0->timestamp_us;
        double w = (double)(t_us - s0->timestamp_us) / (double)span;
        *yaw_out = s0->yaw_deg + w * (s1->yaw_deg - s0->yaw_deg);
        *pitch_out = s0->pitch_deg + w * (s1->pitch_deg - s0->pitch_deg);
        uint64_t d0 = t_us - s0->timestamp_us;
        uint64_t d1 = s1->timestamp_us - t_us;
        *mismatch_us_out = d0 > d1 ? d0 : d1;
        return true;
    }
    const dv_voa_angle_sample_t *nearest = (before_idx < n) ? &sorted[before_idx] : &sorted[after_idx];
    *yaw_out = nearest->yaw_deg;
    *pitch_out = nearest->pitch_deg;
    *mismatch_us_out = (t_us >= nearest->timestamp_us) ? (t_us - nearest->timestamp_us) : (nearest->timestamp_us - t_us);
    return true;
}

static bool solve_aim_mech_angles(
    const double target_base_mm[3],
    const dv_voa_cad_t *cad,
    double *yaw_mech_deg_out,
    double *pitch_mech_deg_out,
    double *residual_mm_out
) {
    double rel[3] = {
        target_base_mm[0] - cad->pivot_in_base_mm[0],
        target_base_mm[1] - cad->pivot_in_base_mm[1],
        target_base_mm[2] - cad->pivot_in_base_mm[2]
    };
    const double ox = cad->emitter_origin_panel_mm[0];
    const double oy = cad->emitter_origin_panel_mm[1];
    const double oz = cad->emitter_origin_panel_mm[2];
    const double dx = cad->emitter_dir_panel[0];
    const double dy = cad->emitter_dir_panel[1];
    const double dz = cad->emitter_dir_panel[2];

    double yaw_rad = 0.0, pitch_rad = 0.0, t_fwd = 0.0;
    if (fabs(dx) < 1e-12 && fabs(dy) < 1e-12 && fabs(dz - 1.0) < 1e-12) {
        double r_xz = hypot(rel[0], rel[2]);
        if (r_xz <= fabs(ox) + 1e-9) return false;
        yaw_rad = atan2(rel[0], rel[2]) - asin(ox / r_xz);
        double z_prime = rel[0] * sin(yaw_rad) + rel[2] * cos(yaw_rad);
        double r_yz = hypot(rel[1], z_prime);
        if (r_yz <= fabs(oy) + 1e-9) return false;
        pitch_rad = asin(oy / r_yz) - atan2(rel[1], z_prime);
        double z_double = -rel[1] * sin(pitch_rad) + z_prime * cos(pitch_rad);
        t_fwd = z_double - oz;
        if (t_fwd <= 1e-6) return false;
    } else {
        double r_xz = hypot(rel[0], rel[2]);
        if (r_xz < 1e-6) return false;
        yaw_rad = atan2(rel[0], rel[2]);
        pitch_rad = -atan2(rel[1], r_xz);
        for (int iter = 0; iter < 24; ++iter) {
            double R[9], p_h[3], diff[3], err[3];
            rot_panel_base_from_panel(yaw_rad, pitch_rad, R);
            mat3_t_mul_vec(R, rel, p_h);
            for (int k = 0; k < 3; ++k) diff[k] = p_h[k] - cad->emitter_origin_panel_mm[k];
            double tc = dot3(diff, cad->emitter_dir_panel);
            for (int k = 0; k < 3; ++k) err[k] = diff[k] - tc * cad->emitter_dir_panel[k];
            if (norm3(err) < 1e-10) break;

            const double eps = 1e-7;
            double R_dy[9], p_dy[3], e_dy[3];
            rot_panel_base_from_panel(yaw_rad + eps, pitch_rad, R_dy);
            mat3_t_mul_vec(R_dy, rel, p_dy);
            double d_dy[3] = {p_dy[0] - ox, p_dy[1] - oy, p_dy[2] - oz};
            double t_dy = dot3(d_dy, cad->emitter_dir_panel);
            for (int k = 0; k < 3; ++k) e_dy[k] = ((d_dy[k] - t_dy * cad->emitter_dir_panel[k]) - err[k]) / eps;

            double R_dp[9], p_dp[3], e_dp[3];
            rot_panel_base_from_panel(yaw_rad, pitch_rad + eps, R_dp);
            mat3_t_mul_vec(R_dp, rel, p_dp);
            double d_dp[3] = {p_dp[0] - ox, p_dp[1] - oy, p_dp[2] - oz};
            double t_dp = dot3(d_dp, cad->emitter_dir_panel);
            for (int k = 0; k < 3; ++k) e_dp[k] = ((d_dp[k] - t_dp * cad->emitter_dir_panel[k]) - err[k]) / eps;

            /* Normal equations (J^T J + lambda I) step = -J^T err (2x2) */
            double a00 = dot3(e_dy, e_dy) + 1e-12;
            double a01 = dot3(e_dy, e_dp);
            double a11 = dot3(e_dp, e_dp) + 1e-12;
            double b0 = -dot3(e_dy, err);
            double b1 = -dot3(e_dp, err);
            double det = a00 * a11 - a01 * a01;
            if (fabs(det) < 1e-18) break;
            yaw_rad += (a11 * b0 - a01 * b1) / det;
            pitch_rad += (-a01 * b0 + a00 * b1) / det;
        }
        double R[9], p_h[3], diff[3];
        rot_panel_base_from_panel(yaw_rad, pitch_rad, R);
        mat3_t_mul_vec(R, rel, p_h);
        for (int k = 0; k < 3; ++k) diff[k] = p_h[k] - cad->emitter_origin_panel_mm[k];
        t_fwd = dot3(diff, cad->emitter_dir_panel);
        if (t_fwd <= 1e-6) return false;
    }

    yaw_rad = atan2(sin(yaw_rad), cos(yaw_rad));
    pitch_rad = atan2(sin(pitch_rad), cos(pitch_rad));

    double R_chk[9], o_b[3], d_b[3], closest[3], delta[3];
    rot_panel_base_from_panel(yaw_rad, pitch_rad, R_chk);
    mat3_mul_vec(R_chk, cad->emitter_origin_panel_mm, o_b);
    mat3_mul_vec(R_chk, cad->emitter_dir_panel, d_b);
    for (int k = 0; k < 3; ++k) {
        closest[k] = cad->pivot_in_base_mm[k] + o_b[k] + t_fwd * d_b[k];
        delta[k] = closest[k] - target_base_mm[k];
    }
    double res_mm = norm3(delta);
    if (!isfinite(res_mm) || res_mm > 1e-3) return false;

    *yaw_mech_deg_out = rad2deg(yaw_rad);
    *pitch_mech_deg_out = rad2deg(pitch_rad);
    *residual_mm_out = res_mm;
    return true;
}

void dv_voa_shadow_eval(
    dv_voa_shadow_state_t *st,
    const dv_voa_shadow_config_t *cfg,
    const dv_voa_cad_t *cad,
    const dv_voa_shadow_input_t *in,
    dv_voa_shadow_result_t *out
) {
    uint64_t t_begin_ns = mono_ns();
    if (!out) return;
    init_invalid_result(out, in);

    if (!cfg || !cfg->enabled) {
        out->status = DV_VOA_STATUS_DISABLED;
        out->reject_mask = DV_VOA_REJ_DISABLED;
        out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
        return;
    }

    if (!in) {
        out->reject_mask = DV_VOA_REJ_INVALID_COORD | DV_VOA_REJ_TIMESTAMP_INVALID;
        out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
        return;
    }

    uint32_t rej = DV_VOA_REJ_NONE;

    /* 1. Explicit target validation (only P6 or P12, must match configured target, never auto-switch) */
    if ((cfg->target_id != DV_VOA_TARGET_P6_NOSE_TIP && cfg->target_id != DV_VOA_TARGET_P12_CHIN_TIP) ||
        in->target_id != cfg->target_id) {
        rej |= DV_VOA_REJ_INVALID_TARGET;
    }

    /* 2. CAD completeness & validity (never substitute camera +Z for missing emitter_dir) */
    rej |= dv_voa_validate_cad(cad);

    /* 3. Monotonic frame sequence check (reject duplicates / out-of-order frames) */
    if (st) {
        if (st->has_last_seq && in->frame_seq <= st->last_frame_seq) {
            rej |= DV_VOA_REJ_DUPLICATE_FRAME;
        }
        if (!st->has_last_seq || in->frame_seq > st->last_frame_seq) {
            st->has_last_seq = true;
            st->last_frame_seq = in->frame_seq;
        }
    }

    /* 4. Real stereo observation check (reject MISSING, TEMPLATE_FILLED, mono hold, etc.) */
    if (in->point_source != NIR25_SOURCE_TRIANGULATED) {
        rej |= DV_VOA_REJ_NOT_STEREO_OBS;
    }

    /* 5. Finite & physically bounded 3D coordinate check */
    if (!finite3(in->target_xyz_cam0_mm) ||
        in->target_xyz_cam0_mm[2] < cfg->min_valid_z_mm ||
        in->target_xyz_cam0_mm[2] > cfg->max_valid_z_mm) {
        rej |= DV_VOA_REJ_INVALID_COORD;
    }

    /* 6. Frame timestamp semantics, freshness & stereo pair skew */
    if (in->frame_ts_semantics == DV_VOA_TS_RECEIVE_ONLY) {
        rej |= DV_VOA_REJ_RECEIVE_TIME_NOT_EXPOSURE;
    } else if (in->frame_ts_semantics != DV_VOA_TS_EXPOSURE_MONOTONIC) {
        rej |= DV_VOA_REJ_TIME_SEMANTICS_UNVERIFIED;
    }

    if (in->cam0_ts_us == 0u || in->cam1_ts_us == 0u || in->eval_ts_us == 0u) {
        rej |= DV_VOA_REJ_TIMESTAMP_INVALID;
    } else {
        uint64_t t_old = in->cam0_ts_us < in->cam1_ts_us ? in->cam0_ts_us : in->cam1_ts_us;
        uint64_t t_new = in->cam0_ts_us > in->cam1_ts_us ? in->cam0_ts_us : in->cam1_ts_us;
        uint64_t skew_us = t_new - t_old;
        out->pair_skew_ms = (double)skew_us / 1000.0;
        if (t_new > in->eval_ts_us) {
            rej |= DV_VOA_REJ_TIMESTAMP_INVALID;
        }
        if (skew_us > cfg->max_pair_skew_us) {
            rej |= DV_VOA_REJ_PAIR_SKEW;
        }
        if (in->eval_ts_us >= t_old && (in->eval_ts_us - t_old) > cfg->max_frame_age_us) {
            rej |= DV_VOA_REJ_FRAME_STALE;
        }
    }

    /* 7. Angle readback freshness, semantics, link status, alignment & inter-exposure rotation */
    dv_voa_angle_sample_t valid_ang[DV_VOA_MAX_ANGLE_SAMPLES];
    size_t n_ang = 0;
    bool saw_link_down = false;
    bool saw_receive_only = false;
    bool saw_unknown_sem = false;
    size_t count_in = in->angle_sample_count < DV_VOA_MAX_ANGLE_SAMPLES
                          ? in->angle_sample_count
                          : DV_VOA_MAX_ANGLE_SAMPLES;
    for (size_t i = 0; i < count_in; ++i) {
        const dv_voa_angle_sample_t *s = &in->angle_samples[i];
        if (!s->link_ok) {
            saw_link_down = true;
            continue;
        }
        if (s->ts_semantics == DV_VOA_TS_RECEIVE_ONLY) {
            saw_receive_only = true;
            continue;
        }
        if (s->ts_semantics != DV_VOA_TS_EXPOSURE_MONOTONIC) {
            saw_unknown_sem = true;
            continue;
        }
        if (s->timestamp_us == 0u || !isfinite(s->yaw_deg) || !isfinite(s->pitch_deg)) {
            continue;
        }
        valid_ang[n_ang++] = *s;
    }

    if (n_ang == 0) {
        if (saw_link_down) rej |= DV_VOA_REJ_ANGLE_LINK_DOWN;
        if (saw_receive_only) rej |= DV_VOA_REJ_RECEIVE_TIME_NOT_EXPOSURE;
        if (saw_unknown_sem) rej |= DV_VOA_REJ_TIME_SEMANTICS_UNVERIFIED;
        if (rej == DV_VOA_REJ_NONE || (!saw_link_down && !saw_receive_only && !saw_unknown_sem)) {
            rej |= DV_VOA_REJ_ANGLE_MISSING;
        }
    } else {
        /* Insertion sort by timestamp_us */
        for (size_t i = 1; i < n_ang; ++i) {
            dv_voa_angle_sample_t key = valid_ang[i];
            size_t j = i;
            while (j > 0 && valid_ang[j - 1].timestamp_us > key.timestamp_us) {
                valid_ang[j] = valid_ang[j - 1];
                --j;
            }
            valid_ang[j] = key;
        }
        uint64_t newest_ts = valid_ang[n_ang - 1].timestamp_us;
        if (in->eval_ts_us > 0u) {
            if (newest_ts > in->eval_ts_us) {
                rej |= DV_VOA_REJ_TIMESTAMP_INVALID;
            } else if ((in->eval_ts_us - newest_ts) > cfg->max_angle_age_us) {
                rej |= DV_VOA_REJ_ANGLE_STALE;
            }
        }
        if (in->cam0_ts_us > 0u && in->cam1_ts_us > 0u) {
            uint64_t t_old = in->cam0_ts_us < in->cam1_ts_us ? in->cam0_ts_us : in->cam1_ts_us;
            uint64_t t_new = in->cam0_ts_us > in->cam1_ts_us ? in->cam0_ts_us : in->cam1_ts_us;
            uint64_t first_ang_ts = valid_ang[0].timestamp_us;
            uint64_t last_ang_ts = valid_ang[n_ang - 1].timestamp_us;

            /*
             * Credible dual-exposure attitude coverage check:
             * When cam0 and cam1 exposures are not simultaneous (t_old != t_new),
             * a single readback sample (or samples that do not bracket [t_old, t_new])
             * CANNOT prove the gimbal was stationary between exposures. Reject fail-closed.
             */
            bool has_dual_coverage = (t_old == t_new) ||
                                     (n_ang >= 2u && first_ang_ts < last_ang_ts &&
                                      first_ang_ts <= t_old && last_ang_ts >= t_new);

            double y0 = 0.0, p0 = 0.0, y1 = 0.0, p1 = 0.0, ym = 0.0, pm = 0.0;
            uint64_t m0 = 0u, m1 = 0u, mm = 0u;
            uint64_t t_mid = in->cam0_ts_us / 2u + in->cam1_ts_us / 2u +
                             ((in->cam0_ts_us & 1u) & (in->cam1_ts_us & 1u));
            sample_angle_at(valid_ang, n_ang, in->cam0_ts_us, &y0, &p0, &m0);
            sample_angle_at(valid_ang, n_ang, in->cam1_ts_us, &y1, &p1, &m1);
            sample_angle_at(valid_ang, n_ang, t_mid, &ym, &pm, &mm);
            uint64_t max_mis = m0 > m1 ? m0 : m1;
            if (mm > max_mis) max_mis = mm;
            out->angle_skew_ms = (double)max_mis / 1000.0;
            out->matched_act_yaw_deg = ym;
            out->matched_act_pitch_deg = pm;
            if (max_mis > cfg->max_angle_mismatch_us) {
                rej |= DV_VOA_REJ_ANGLE_TIME_MISMATCH;
            }
            if (!has_dual_coverage && !cfg->motion_comp_verified) {
                rej |= DV_VOA_REJ_ANGLE_COVERAGE_INSUFFICIENT;
                out->inter_exposure_rot_deg = NAN;
            } else {
                double inter_rot = hypot(y1 - y0, p1 - p0);
                out->inter_exposure_rot_deg = inter_rot;
                if (inter_rot > cfg->max_inter_exposure_rot_deg && !cfg->motion_comp_verified) {
                    rej |= DV_VOA_REJ_INTER_EXPOSURE_ROT;
                }
            }
        }
    }

    if (rej != DV_VOA_REJ_NONE) {
        out->status = DV_VOA_STATUS_REJECTED;
        out->reject_mask = rej;
        out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
        return;
    }

    /* 8. Transform real stereo 3D point from CAM0 -> Panel (H) -> Base (B) using matched exposure-time angles */
    double p_rot[3], p_panel[3];
    mat3_mul_vec(cad->cam0_rot_panel_from_cam0, in->target_xyz_cam0_mm, p_rot);
    for (int k = 0; k < 3; ++k) p_panel[k] = p_rot[k] + cad->cam0_in_panel_mm[k];

    double act_yaw_mech_deg = (double)cad->yaw_sign_right * (out->matched_act_yaw_deg - cad->yaw_zero_deg);
    double act_pitch_mech_deg = (double)cad->pitch_sign_up * (out->matched_act_pitch_deg - cad->pitch_zero_deg);
    double R_bh[9], p_b_rel[3], target_b[3];
    rot_panel_base_from_panel(deg2rad(act_yaw_mech_deg), deg2rad(act_pitch_mech_deg), R_bh);
    mat3_mul_vec(R_bh, p_panel, p_b_rel);
    for (int k = 0; k < 3; ++k) {
        target_b[k] = p_b_rel[k] + cad->pivot_in_base_mm[k];
        out->target_base_mm[k] = target_b[k];
    }

    /* 9. Solve virtual optical axis aim angles in Base frame B */
    double cand_yaw_mech_deg = 0.0, cand_pitch_mech_deg = 0.0, res_mm = 0.0;
    if (!solve_aim_mech_angles(target_b, cad, &cand_yaw_mech_deg, &cand_pitch_mech_deg, &res_mm)) {
        out->status = DV_VOA_STATUS_UNREACHABLE;
        out->reject_mask = DV_VOA_REJ_SOLVER_UNREACHABLE;
        out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
        return;
    }

    double cand_yaw_enc = cad->yaw_zero_deg + (double)cad->yaw_sign_right * cand_yaw_mech_deg;
    double cand_pitch_enc = cad->pitch_zero_deg + (double)cad->pitch_sign_up * cand_pitch_mech_deg;
    out->optical_err_yaw_deg = cand_yaw_enc - out->matched_act_yaw_deg;
    out->optical_err_pitch_deg = cand_pitch_enc - out->matched_act_pitch_deg;
    out->aim_residual_mm = res_mm;

    if (cand_yaw_enc < cad->yaw_limits_deg[0] || cand_yaw_enc > cad->yaw_limits_deg[1] ||
        cand_pitch_enc < cad->pitch_limits_deg[0] || cand_pitch_enc > cad->pitch_limits_deg[1]) {
        out->status = DV_VOA_STATUS_OUT_OF_RANGE;
        out->reject_mask = DV_VOA_REJ_OUT_OF_RANGE;
        out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
        return;
    }

    out->valid = true;
    out->status = DV_VOA_STATUS_VALID;
    out->reject_mask = DV_VOA_REJ_NONE;
    out->candidate_yaw_deg = cand_yaw_enc;
    out->candidate_pitch_deg = cand_pitch_enc;
    out->compute_us = (double)(mono_ns() - t_begin_ns) / 1000.0;
}

const char *dv_voa_status_to_str(dv_voa_status_t st) {
    switch (st) {
        case DV_VOA_STATUS_DISABLED: return "DISABLED";
        case DV_VOA_STATUS_VALID: return "VALID";
        case DV_VOA_STATUS_REJECTED: return "REJECTED";
        case DV_VOA_STATUS_UNREACHABLE: return "UNREACHABLE";
        case DV_VOA_STATUS_OUT_OF_RANGE: return "OUT_OF_RANGE";
        default: return "UNKNOWN";
    }
}

void dv_voa_reject_mask_to_str(uint32_t mask, char *buf, size_t buf_size) {
    if (!buf || buf_size == 0) return;
    if (mask == DV_VOA_REJ_NONE) {
        snprintf(buf, buf_size, "NONE");
        return;
    }
    static const struct {
        uint32_t bit;
        const char *name;
    } kNames[] = {
        {DV_VOA_REJ_DISABLED, "DISABLED"},
        {DV_VOA_REJ_INVALID_TARGET, "INVALID_TARGET"},
        {DV_VOA_REJ_DUPLICATE_FRAME, "DUPLICATE_FRAME"},
        {DV_VOA_REJ_NOT_STEREO_OBS, "NOT_STEREO_OBS"},
        {DV_VOA_REJ_INVALID_COORD, "INVALID_COORD"},
        {DV_VOA_REJ_TIMESTAMP_INVALID, "TIMESTAMP_INVALID"},
        {DV_VOA_REJ_TIME_SEMANTICS_UNVERIFIED, "TIME_SEMANTICS_UNVERIFIED"},
        {DV_VOA_REJ_RECEIVE_TIME_NOT_EXPOSURE, "RECEIVE_TIME_NOT_EXPOSURE"},
        {DV_VOA_REJ_PAIR_SKEW, "PAIR_SKEW"},
        {DV_VOA_REJ_FRAME_STALE, "FRAME_STALE"},
        {DV_VOA_REJ_ANGLE_MISSING, "ANGLE_MISSING"},
        {DV_VOA_REJ_ANGLE_LINK_DOWN, "ANGLE_LINK_DOWN"},
        {DV_VOA_REJ_ANGLE_STALE, "ANGLE_STALE"},
        {DV_VOA_REJ_ANGLE_TIME_MISMATCH, "ANGLE_TIME_MISMATCH"},
        {DV_VOA_REJ_INTER_EXPOSURE_ROT, "INTER_EXPOSURE_ROT"},
        {DV_VOA_REJ_CAD_MISSING_EMITTER_ORIGIN, "CAD_MISSING_EMITTER_ORIGIN"},
        {DV_VOA_REJ_CAD_MISSING_EMITTER_DIR, "CAD_MISSING_EMITTER_DIR"},
        {DV_VOA_REJ_CAD_MISSING_CAM0, "CAD_MISSING_CAM0"},
        {DV_VOA_REJ_CAD_MISSING_AXES, "CAD_MISSING_AXES"},
        {DV_VOA_REJ_CAD_INVALID_GEOM, "CAD_INVALID_GEOM"},
        {DV_VOA_REJ_SOLVER_UNREACHABLE, "SOLVER_UNREACHABLE"},
        {DV_VOA_REJ_OUT_OF_RANGE, "OUT_OF_RANGE"},
        {DV_VOA_REJ_ANGLE_COVERAGE_INSUFFICIENT, "ANGLE_COVERAGE_INSUFFICIENT"},
        {DV_VOA_REJ_CAD_NOT_EXPLICIT, "CAD_NOT_EXPLICIT"},
    };
    size_t pos = 0;
    buf[0] = '\0';
    for (size_t i = 0; i < sizeof(kNames) / sizeof(kNames[0]); ++i) {
        if (mask & kNames[i].bit) {
            int n = snprintf(buf + pos, buf_size - pos, "%s%s", pos ? "," : "", kNames[i].name);
            if (n < 0 || (size_t)n >= buf_size - pos) break;
            pos += (size_t)n;
        }
    }
}

/* ---------------- Track A: Exact Mac Baseline Parity ---------------- */

void dv_voa_mac_baseline_cfg_default(dv_voa_mac_baseline_cfg_t *cfg) {
    if (!cfg) return;
    cfg->yaw_sign_right = 1;
    cfg->pitch_sign_up = 1;
    cfg->kp = 1.0;
    cfg->min_step_deg = 0.50;
    cfg->deadband_enter_deg = 0.25;
    cfg->deadband_exit_deg = 0.45;
    cfg->max_step_deg = 10.0;
    cfg->yaw_min_deg = -140.0;
    cfg->yaw_max_deg = 140.0;
    cfg->pitch_min_deg = 1.0;
    cfg->pitch_max_deg = 60.0;
    cfg->min_valid_z_mm = 200.0;
    cfg->max_valid_z_mm = 1500.0;
    cfg->ray_origin_cam0_mm[0] = 27.5;
    cfg->ray_origin_cam0_mm[1] = 3.1;
    cfg->ray_origin_cam0_mm[2] = -2.4;
    cfg->ray_dir_cam0[0] = 0.0;
    cfg->ray_dir_cam0[1] = 0.0;
    cfg->ray_dir_cam0[2] = 1.0;
}

static double mac_axis_step(double err, bool in_deadband, const dv_voa_mac_baseline_cfg_t *cfg, bool *db_out) {
    double mag = fabs(err);
    double thresh = in_deadband ? cfg->deadband_exit_deg : cfg->deadband_enter_deg;
    if (mag < thresh) {
        *db_out = true;
        return 0.0;
    }
    *db_out = false;
    double term = mag < cfg->min_step_deg ? mag : cfg->min_step_deg;
    double raw = cfg->kp * mag;
    if (term > raw) raw = term;
    double step_mag = raw < cfg->max_step_deg ? raw : cfg->max_step_deg;
    return copysign(step_mag, err);
}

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
) {
    if (!cfg || !out) return;
    memset(out, 0, sizeof(*out));
    double base_yaw = clamp_d(has_prev_cmd ? prev_cmd_yaw_deg : act_yaw_deg, cfg->yaw_min_deg, cfg->yaw_max_deg);
    double base_pitch = clamp_d(has_prev_cmd ? prev_cmd_pitch_deg : act_pitch_deg, cfg->pitch_min_deg, cfg->pitch_max_deg);

    if (!has_target || !target_cam0_mm || !finite3(target_cam0_mm)) {
        snprintf(out->state, sizeof(out->state), "HOLDING");
        out->cmd_yaw_deg = round2(base_yaw);
        out->cmd_pitch_deg = round2(base_pitch);
        out->has_err = false;
        return;
    }

    double px = target_cam0_mm[0], py = target_cam0_mm[1], pz = target_cam0_mm[2];
    double dz = pz - cfg->ray_origin_cam0_mm[2];
    if (dz < cfg->min_valid_z_mm || dz > cfg->max_valid_z_mm) {
        snprintf(out->state, sizeof(out->state), "HOLDING");
        out->cmd_yaw_deg = round2(base_yaw);
        out->cmd_pitch_deg = round2(base_pitch);
        out->has_err = false;
        return;
    }

    double ray_right_deg = 0.0;
    double ray_up_deg = 0.0;
    if (finite3(cfg->ray_dir_cam0) && cfg->ray_dir_cam0[2] > 0.1) {
        ray_right_deg = rad2deg(atan2(cfg->ray_dir_cam0[0], cfg->ray_dir_cam0[2]));
        ray_up_deg = rad2deg(atan2(-cfg->ray_dir_cam0[1], cfg->ray_dir_cam0[2]));
    }
    double err_right = rad2deg(atan2(px - cfg->ray_origin_cam0_mm[0], dz)) - ray_right_deg;
    double err_up = rad2deg(atan2(-(py - cfg->ray_origin_cam0_mm[1]), dz)) - ray_up_deg;
    double err_yaw = (double)cfg->yaw_sign_right * err_right;
    double err_pitch = (double)cfg->pitch_sign_up * err_up;

    bool db_y = false, db_p = false;
    double step_y = mac_axis_step(err_yaw, was_in_deadband, cfg, &db_y);
    double step_p = mac_axis_step(err_pitch, was_in_deadband, cfg, &db_p);

    out->has_err = true;
    out->err_yaw_deg = round2(err_yaw);
    out->err_pitch_deg = round2(err_pitch);

    if (db_y && db_p) {
        snprintf(out->state, sizeof(out->state), "DEADBAND");
        out->cmd_yaw_deg = round2(base_yaw);
        out->cmd_pitch_deg = round2(base_pitch);
        return;
    }

    snprintf(out->state, sizeof(out->state), "TRACKING");
    out->cmd_yaw_deg = round2(clamp_d(act_yaw_deg + step_y, cfg->yaw_min_deg, cfg->yaw_max_deg));
    out->cmd_pitch_deg = round2(clamp_d(act_pitch_deg + step_p, cfg->pitch_min_deg, cfg->pitch_max_deg));
}
