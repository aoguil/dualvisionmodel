#include "virtual_spot.h"

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static bool finite3(const double v[3]) {
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

static double dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void sub3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
}

static void cross3(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static double norm3(const double a[3]) {
    return sqrt(dot3(a, a));
}

static double dist3(const double a[3], const double b[3]) {
    double d[3];
    sub3(a, b, d);
    return norm3(d);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_double(const double *vals, size_t n) {
    if (n == 0u) return 0.0;
    double tmp[NIR25_POINT_COUNT];
    if (n > NIR25_POINT_COUNT) n = NIR25_POINT_COUNT;
    memcpy(tmp, vals, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmp_double);
    if ((n & 1u) != 0u) {
        return tmp[n / 2u];
    }
    return 0.5 * (tmp[n / 2u - 1u] + tmp[n / 2u]);
}

static bool project_cam(const nir25_calibration_t *c, unsigned cam,
                        const double p_c0[3], double uv[2]) {
    if (!c || !finite3(p_c0)) return false;
    double p[3] = {p_c0[0], p_c0[1], p_c0[2]};
    if (cam == 1u) {
        p[0] = c->R[0] * p_c0[0] + c->R[1] * p_c0[1] + c->R[2] * p_c0[2] + c->T_mm[0];
        p[1] = c->R[3] * p_c0[0] + c->R[4] * p_c0[1] + c->R[5] * p_c0[2] + c->T_mm[1];
        p[2] = c->R[6] * p_c0[0] + c->R[7] * p_c0[1] + c->R[8] * p_c0[2] + c->T_mm[2];
    }
    if (!finite3(p) || p[2] <= 10.0) return false;
    const double *K = (cam == 1u) ? c->K1 : c->K0;
    const double *D = (cam == 1u) ? c->dist1 : c->dist0;
    if (!isfinite(K[0]) || !isfinite(K[4]) || K[0] <= 0.0 || K[4] <= 0.0) return false;
    double x = p[0] / p[2];
    double y = p[1] / p[2];
    double r2 = x * x + y * y;
    double rad = 1.0 + ((D[4] * r2 + D[1]) * r2 + D[0]) * r2;
    double dx = 2.0 * D[2] * x * y + D[3] * (r2 + 2.0 * x * x);
    double dy = D[2] * (r2 + 2.0 * y * y) + 2.0 * D[3] * x * y;
    double xd = x * rad + dx;
    double yd = y * rad + dy;
    uv[0] = K[0] * xd + K[1] * yd + K[2];
    uv[1] = K[4] * yd + K[5];
    return isfinite(uv[0]) && isfinite(uv[1]);
}

/* Undistort a CAM0 pixel (u, v) into normalized pinhole coordinates (x, y) using K0, dist0. */
static bool undistort_cam0(const nir25_calibration_t *c, double u, double v, double out_xy[2]) {
    if (!c || !isfinite(u) || !isfinite(v)) return false;
    const double fx = c->K0[0], fy = c->K0[4], cx = c->K0[2], cy = c->K0[5];
    if (!isfinite(fx) || !isfinite(fy) || fx <= 0.0 || fy <= 0.0) return false;
    const double *D = c->dist0;
    double xd = (u - cx) / fx;
    double yd = (v - cy) / fy;
    double x = xd;
    double y = yd;
    for (int it = 0; it < 8; ++it) {
        double r2 = x * x + y * y;
        double rad = 1.0 + ((D[4] * r2 + D[1]) * r2 + D[0]) * r2;
        if (fabs(rad) < 1e-6) break;
        double dx = 2.0 * D[2] * x * y + D[3] * (r2 + 2.0 * x * x);
        double dy = D[2] * (r2 + 2.0 * y * y) + 2.0 * D[3] * x * y;
        x = (xd - dx) / rad;
        y = (yd - dy) / rad;
    }
    if (!isfinite(x) || !isfinite(y)) return false;
    out_xy[0] = x;
    out_xy[1] = y;
    return true;
}

static bool ray_tri_intersect(const double orig[3], const double dir[3],
                              const double v0[3], const double v1[3], const double v2[3],
                              double *out_t) {
    double e1[3], e2[3], h[3], s[3], q[3], n[3];
    sub3(v1, v0, e1);
    sub3(v2, v0, e2);
    cross3(e1, e2, n);
    if (norm3(n) <= 1e-6) return false;
    cross3(dir, e2, h);
    double a = dot3(e1, h);
    if (fabs(a) < 1e-9) return false;
    double f = 1.0 / a;
    sub3(orig, v0, s);
    double u = f * dot3(s, h);
    if (u < -1e-6 || u > 1.0 + 1e-6) return false;
    cross3(s, e1, q);
    double v = f * dot3(dir, q);
    if (v < -1e-6 || (u + v) > 1.0 + 1e-6) return false;
    double t = f * dot3(e2, q);
    if (!isfinite(t) || t <= 1e-6) return false;
    *out_t = t;
    return true;
}

static void cam0_to_base_v56(const double p_c0[3], double act_yaw_deg, double act_pitch_deg,
                             double out_base[3]) {
    /* v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0):
     *   cam0_in_panel_mm = (-27.2, -29.35, 8.4), R_HC0 = I,
     *   pivot_in_base_mm = (0.0, -124.0, 0.0), yaw_sign=+1, pitch_sign=+1. */
    double ph[3] = {p_c0[0] - 27.2, p_c0[1] - 29.35, p_c0[2] + 8.4};
    double yr = act_yaw_deg * (M_PI / 180.0);
    double pr = act_pitch_deg * (M_PI / 180.0);
    double cy = cos(yr), sy = sin(yr);
    double cp = cos(pr), sp = sin(pr);
    /* Rx(pr) * ph */
    double rx0 = ph[0];
    double rx1 = cp * ph[1] - sp * ph[2];
    double rx2 = sp * ph[1] + cp * ph[2];
    /* Ry(yr) * (Rx * ph) + pivot */
    out_base[0] = cy * rx0 + sy * rx2;
    out_base[1] = rx1 - 124.0;
    out_base[2] = -sy * rx0 + cy * rx2;
}

void dv_vspot_eval(const dv_status_snapshot_t *snap,
                   const nir25_calibration_t *calib,
                   dv_vspot_eval_result_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->nearest_landmark_idx = -1;
    snprintf(out->status, sizeof(out->status), "NO_SURFACE");
    snprintf(out->mesh_mode, sizeof(out->mesh_mode), "none");

    /* v56 CAD-proxy virtual optical axis in CAM0 frame */
    out->ray_origin_cam0_mm[0] = 27.5;
    out->ray_origin_cam0_mm[1] = 3.1;
    out->ray_origin_cam0_mm[2] = -2.4;
    out->ray_dir_cam0[0] = 0.0;
    out->ray_dir_cam0[1] = 0.0;
    out->ray_dir_cam0[2] = 1.0;

    if (!snap) {
        snprintf(out->status, sizeof(out->status), "INVALID_DATA");
        return;
    }

    bool valid[NIR25_POINT_COUNT];
    double pts[NIR25_POINT_COUNT][3];
    double all_z[NIR25_POINT_COUNT];
    double face_z[NIR25_POINT_COUNT];
    double face_euclid[NIR25_POINT_COUNT];
    size_t n_all_z = 0u, n_face = 0u;
    int valid_ids[NIR25_POINT_COUNT];
    size_t n_valid_ids = 0u;

    for (int i = 0; i < (int)NIR25_POINT_COUNT; ++i) {
        valid[i] = false;
        const nir25_solved_point_t *p = &snap->nir25.points[i];
        if (p->source != NIR25_SOURCE_MISSING && finite3(p->xyz_cam0_mm) && p->xyz_cam0_mm[2] >= 100.0) {
            valid[i] = true;
            pts[i][0] = p->xyz_cam0_mm[0];
            pts[i][1] = p->xyz_cam0_mm[1];
            pts[i][2] = p->xyz_cam0_mm[2];
            valid_ids[n_valid_ids++] = i;
            all_z[n_all_z++] = pts[i][2];
            if (i < 19) {
                face_z[n_face] = pts[i][2];
                face_euclid[n_face] = norm3(pts[i]);
                n_face++;
            }
        }
    }

    out->valid_3d_point_count = (int)n_all_z;
    out->valid_face_points = (int)n_face;
    if (n_face > 0u) {
        out->has_face_z = true;
        out->face_z_mm = median_double(face_z, n_face);
        out->face_euclid_mm = median_double(face_euclid, n_face);
    }
    if (valid[6]) {
        out->has_p6_z = true;
        out->p6_z_mm = pts[6][2];
    }
    if (valid[12]) {
        out->has_p12_z = true;
        out->p12_z_mm = pts[12][2];
    }

    double ref_z_mm = out->has_face_z ? out->face_z_mm
                                      : (n_all_z > 0u ? median_double(all_z, n_all_z) : 500.0);
    out->ray_ref_z_mm = ref_z_mm;

    if (calib) {
        double t_ref = ref_z_mm - out->ray_origin_cam0_mm[2];
        if (t_ref < 100.0) t_ref = 100.0;
        double ref_pt[3] = {
            out->ray_origin_cam0_mm[0] + t_ref * out->ray_dir_cam0[0],
            out->ray_origin_cam0_mm[1] + t_ref * out->ray_dir_cam0[1],
            out->ray_origin_cam0_mm[2] + t_ref * out->ray_dir_cam0[2]
        };
        if (project_cam(calib, 0u, ref_pt, out->ray_ref_cam0_uv) &&
            project_cam(calib, 1u, ref_pt, out->ray_ref_cam1_uv)) {
            out->has_ray_ref_uv = true;
        }
    }

    int valid_tris = 0;
    double best_t = DBL_MAX;
    bool hit = false;
    int hit_a = -1, hit_b = -1, hit_c = -1;

    size_t n_tris = 0u;
    const uint8_t (*tris)[3] = dv_vspot_triangles(&n_tris);
    for (size_t i = 0; i < n_tris; ++i) {
        int a = tris[i][0];
        int b = tris[i][1];
        int c = tris[i][2];
        if (!valid[a] || !valid[b] || !valid[c]) continue;
        double e1[3], e2[3], n[3];
        sub3(pts[b], pts[a], e1);
        sub3(pts[c], pts[a], e2);
        cross3(e1, e2, n);
        if (norm3(n) <= 1e-6) continue;
        valid_tris++;
        double t = 0.0;
        if (ray_tri_intersect(out->ray_origin_cam0_mm, out->ray_dir_cam0,
                              pts[a], pts[b], pts[c], &t)) {
            if (t < best_t) {
                best_t = t;
                hit = true;
                hit_a = a;
                hit_b = b;
                hit_c = c;
            }
        }
    }

    if (hit) {
        snprintf(out->mesh_mode, sizeof(out->mesh_mode), "canonical");
    } else if (n_valid_ids >= 3u) {
        /* Fallback strictly inside convex hull of currently valid 3D landmarks when a single
         * vertex drops out and leaves a hole in canonical triangles. */
        int fallback_tris = 0;
        for (size_t i = 0; i < n_valid_ids; ++i) {
            int a = valid_ids[i];
            for (size_t j = i + 1u; j < n_valid_ids; ++j) {
                int b = valid_ids[j];
                if (dist3(pts[a], pts[b]) > 140.0) continue;
                for (size_t k = j + 1u; k < n_valid_ids; ++k) {
                    int c = valid_ids[k];
                    if (dist3(pts[a], pts[c]) > 140.0 || dist3(pts[b], pts[c]) > 140.0) continue;
                    double t = 0.0;
                    if (ray_tri_intersect(out->ray_origin_cam0_mm, out->ray_dir_cam0,
                                          pts[a], pts[b], pts[c], &t)) {
                        fallback_tris++;
                        if (t < best_t) {
                            best_t = t;
                            hit = true;
                            hit_a = a;
                            hit_b = b;
                            hit_c = c;
                        }
                    }
                }
            }
        }
        if (hit) {
            snprintf(out->mesh_mode, sizeof(out->mesh_mode), "convex_fallback");
            if (valid_tris == 0) valid_tris = fallback_tris;
        }
    }

    out->valid_triangle_count = valid_tris;
    if (valid_tris == 0 && !hit) {
        snprintf(out->status, sizeof(out->status), "NO_SURFACE");
        return;
    }
    if (!hit) {
        snprintf(out->status, sizeof(out->status), "NO_INTERSECTION");
        return;
    }

    out->ok = true;
    snprintf(out->status, sizeof(out->status), "OK");
    out->forward_distance_mm = best_t;
    out->spot_cam0_mm[0] = out->ray_origin_cam0_mm[0] + best_t * out->ray_dir_cam0[0];
    out->spot_cam0_mm[1] = out->ray_origin_cam0_mm[1] + best_t * out->ray_dir_cam0[1];
    out->spot_cam0_mm[2] = out->ray_origin_cam0_mm[2] + best_t * out->ray_dir_cam0[2];
    out->has_hit_tri = true;
    out->hit_tri[0] = hit_a;
    out->hit_tri[1] = hit_b;
    out->hit_tri[2] = hit_c;

    if (snap->aa55.link_ok && isfinite(snap->aa55.act_yaw_deg) && isfinite(snap->aa55.act_pitch_deg)) {
        cam0_to_base_v56(out->spot_cam0_mm, snap->aa55.act_yaw_deg, snap->aa55.act_pitch_deg,
                         out->spot_base_mm);
        out->has_spot_base = true;
    }

    if (calib) {
        if (project_cam(calib, 0u, out->spot_cam0_mm, out->spot_cam0_uv) &&
            project_cam(calib, 1u, out->spot_cam0_mm, out->spot_cam1_uv)) {
            out->has_spot_uv = true;
        }
    }

    double best_d = DBL_MAX;
    int best_idx = -1;
    for (size_t i = 0; i < n_valid_ids; ++i) {
        int idx = valid_ids[i];
        double d = dist3(out->spot_cam0_mm, pts[idx]);
        if (d < best_d) {
            best_d = d;
            best_idx = idx;
        }
    }
    if (best_idx >= 0) {
        out->nearest_landmark_idx = best_idx;
        out->nearest_landmark_dist_mm = best_d;
    }
    if (valid[12]) {
        out->has_dist_p12 = true;
        out->dist_to_p12_mm = dist3(out->spot_cam0_mm, pts[12]);
    }
    if (valid[6]) {
        out->has_dist_p6 = true;
        out->dist_to_p6_mm = dist3(out->spot_cam0_mm, pts[6]);
    }
}

static void send_zero_light_release(aa55_link *aa) {
    if (!aa) return;
    aa55_manual_cmd_t rel;
    memset(&rel, 0, sizeof(rel));
    rel.active = false;
    rel.motor_on = false;
    rel.red_on = false;
    rel.ir_on = false;
    rel.red_ma = 0;
    rel.ir_ma = 0;
    aa55_set_manual(aa, &rel);
}

void dv_vspot_follow_init(dv_vspot_follower_t *f, const dv_voa_mac_baseline_cfg_t *cfg_opt) {
    if (!f) return;
    memset(f, 0, sizeof(*f));
    pthread_mutex_init(&f->mu, NULL);
    f->mu_init = true;
    if (cfg_opt) {
        f->cfg = *cfg_opt;
    } else {
        dv_voa_mac_baseline_cfg_default(&f->cfg);
    }
    f->active = false;
    f->target_idx = 6;
    f->last_z_mm = 520.0;
    f->status.active = false;
    snprintf(f->status.state, sizeof(f->status.state), "IDLE");
    f->status.target_idx = 6;
    f->status.zero_light_enforced = true;
    snprintf(f->status.target_source, sizeof(f->status.target_source), "none");
}

void dv_vspot_follow_destroy(dv_vspot_follower_t *f, aa55_link *aa) {
    if (!f) return;
    dv_vspot_follow_stop(f, aa, NULL);
    if (f->mu_init) {
        pthread_mutex_destroy(&f->mu);
        f->mu_init = false;
    }
}

bool dv_vspot_follow_start(dv_vspot_follower_t *f, int target_idx, dv_vspot_follow_status_t *out) {
    if (!f || !f->mu_init) return false;
    if (target_idx >= 0 && !dv_vspot_target_allowed(target_idx)) {
        return false;
    }
    pthread_mutex_lock(&f->mu);
    if (target_idx >= 0) {
        f->target_idx = target_idx;
        f->status.target_idx = target_idx;
    }
    if (!f->active) {
        f->active = true;
        f->has_prev_cmd = false;
        f->status.active = true;
        snprintf(f->status.state, sizeof(f->status.state), "STARTING");
        f->status.zero_light_enforced = true;
        f->status.last_error[0] = '\0';
    }
    if (out) *out = f->status;
    pthread_mutex_unlock(&f->mu);
    return true;
}

void dv_vspot_follow_stop(dv_vspot_follower_t *f, aa55_link *aa, dv_vspot_follow_status_t *out) {
    if (!f || !f->mu_init) return;
    pthread_mutex_lock(&f->mu);
    f->active = false;
    f->has_prev_cmd = false;
    f->status.active = false;
    snprintf(f->status.state, sizeof(f->status.state), "IDLE");
    f->status.zero_light_enforced = true;
    f->status.has_err = false;
    f->status.has_cmd = false;
    snprintf(f->status.target_source, sizeof(f->status.target_source), "none");
    f->status.last_error[0] = '\0';
    /* Hold f->mu across release so no in-flight dv_vspot_follow_step() can re-arm aa55 after stop.
     * Lock order is strictly f->mu -> aa->mu -> diag->mu. */
    send_zero_light_release(aa);
    if (out) *out = f->status;
    pthread_mutex_unlock(&f->mu);
}

bool dv_vspot_follow_set_target(dv_vspot_follower_t *f, int target_idx, dv_vspot_follow_status_t *out) {
    if (!f || !f->mu_init || !dv_vspot_target_allowed(target_idx)) return false;
    pthread_mutex_lock(&f->mu);
    f->target_idx = target_idx;
    f->status.target_idx = target_idx;
    if (out) *out = f->status;
    pthread_mutex_unlock(&f->mu);
    return true;
}

void dv_vspot_follow_get_status(dv_vspot_follower_t *f, dv_vspot_follow_status_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->target_idx = 6;
    out->zero_light_enforced = true;
    snprintf(out->state, sizeof(out->state), "IDLE");
    snprintf(out->target_source, sizeof(out->target_source), "none");
    if (!f || !f->mu_init) return;
    pthread_mutex_lock(&f->mu);
    *out = f->status;
    pthread_mutex_unlock(&f->mu);
}

static const char *ts_source_str(uint8_t s) {
    switch (s) {
        case DV_TS_SRC_V4L2_MONOTONIC_SOE:         return "v4l2_monotonic_soe";
        case DV_TS_SRC_V4L2_MONOTONIC_EOF:         return "v4l2_monotonic_eof";
        case DV_TS_SRC_V4L2_MONOTONIC_UNSPECIFIED: return "v4l2_monotonic_unspecified";
        case DV_TS_SRC_DQBUF_FALLBACK:             return "dqbuf_fallback";
        case DV_TS_SRC_MOCK_SYNTHETIC:             return "mock_synthetic";
        default:                                   return "unknown";
    }
}

static const char *raw_point_source_str(uint8_t raw_src, bool used_mono) {
    if (raw_src == NIR25_SOURCE_TRIANGULATED) return "triangulated";
    if (raw_src == NIR25_SOURCE_TEMPLATE_FILLED) return "template_filled";
    if (used_mono) return "mono_depth_hold";
    return "missing";
}

static void pitch_diag_on_uart_tx(uint64_t diag_seq,
                                  bool sent,
                                  int16_t pitch_x10,
                                  uint64_t tx_ts_us,
                                  const char *not_sent_reason,
                                  void *user_ctx) {
    dv_vspot_pitch_diag_t *d = (dv_vspot_pitch_diag_t *)user_ctx;
    if (!d || !d->mu_init || !d->enabled || diag_seq == 0u) return;
    pthread_mutex_lock(&d->mu);
    if (d->recs && diag_seq <= d->count) {
        dv_vspot_pitch_diag_rec_t *r = &d->recs[diag_seq - 1u];
        if (r->calc_seq == diag_seq) {
            if (sent) {
                if (!r->uart_sent) {
                    r->uart_tx_ts_us = tx_ts_us;
                }
                r->uart_sent = true;
                r->uart_tx_count++;
                r->uart_pitch_x10 = pitch_x10;
                r->uart_last_tx_ts_us = tx_ts_us;
                r->not_sent_reason[0] = '\0';
            } else if (!r->uart_sent) {
                r->uart_pitch_x10 = pitch_x10;
                r->uart_tx_ts_us = tx_ts_us;
                snprintf(r->not_sent_reason, sizeof(r->not_sent_reason), "%s",
                         not_sent_reason ? not_sent_reason : "not_sent");
            }
        }
    }
    pthread_mutex_unlock(&d->mu);
}

static uint64_t pitch_diag_record_calc(dv_vspot_pitch_diag_t *d,
                                       const dv_vspot_pitch_diag_rec_t *rec_in) {
    if (!d || !d->mu_init || !d->enabled || !rec_in) return 0u;
    uint64_t seq = 0u;
    pthread_mutex_lock(&d->mu);
    if (d->recs && d->count < d->max_records) {
        seq = ++d->next_calc_seq;
        dv_vspot_pitch_diag_rec_t *dst = &d->recs[d->count++];
        *dst = *rec_in;
        dst->calc_seq = seq;
    } else {
        d->dropped_overflow++;
    }
    pthread_mutex_unlock(&d->mu);
    return seq;
}

bool dv_vspot_pitch_diag_init(dv_vspot_pitch_diag_t *d, const char *out_path, size_t max_records) {
    if (!d || !out_path || out_path[0] == '\0' || max_records == 0u || max_records > 20000u) {
        return false;
    }
    memset(d, 0, sizeof(*d));
    d->recs = (dv_vspot_pitch_diag_rec_t *)calloc(max_records, sizeof(dv_vspot_pitch_diag_rec_t));
    if (!d->recs) {
        return false;
    }
    pthread_mutex_init(&d->mu, NULL);
    d->mu_init = true;
    d->enabled = true;
    d->max_records = max_records;
    snprintf(d->out_path, sizeof(d->out_path), "%s", out_path);
    return true;
}

void dv_vspot_pitch_diag_attach(dv_vspot_follower_t *f, dv_vspot_pitch_diag_t *d, aa55_link *aa) {
    if (f && f->mu_init) {
        pthread_mutex_lock(&f->mu);
        f->pitch_diag = (d && d->enabled) ? d : NULL;
        pthread_mutex_unlock(&f->mu);
    }
    if (aa) {
        if (d && d->enabled) {
            aa55_set_manual_tx_diag(aa, pitch_diag_on_uart_tx, d);
        } else {
            aa55_set_manual_tx_diag(aa, NULL, NULL);
        }
    }
}

bool dv_vspot_pitch_diag_flush_and_destroy(dv_vspot_pitch_diag_t *d) {
    if (!d) return true;
    bool ok = true;
    if (d->enabled && d->recs && d->out_path[0] != '\0') {
        FILE *fp = fopen(d->out_path, "w");
        if (!fp) {
            ok = false;
        } else {
            pthread_mutex_lock(&d->mu);
            for (size_t i = 0; i < d->count; ++i) {
                const dv_vspot_pitch_diag_rec_t *r = &d->recs[i];
                const char *reason = r->uart_sent
                    ? NULL
                    : (r->not_sent_reason[0] ? r->not_sent_reason : "pending_at_flush");
                fprintf(fp,
                        "{\"calc_seq\":%" PRIu64
                        ",\"stereo_pair_id\":%" PRIu64
                        ",\"status_seq\":%" PRIu64
                        ",\"target_idx\":%d"
                        ",\"p6_raw_source\":%u"
                        ",\"p6_source\":\"%s\""
                        ",\"target_source\":\"%s\""
                        ",\"cam0_ts_source\":\"%s\""
                        ",\"cam1_ts_source\":\"%s\""
                        ",\"cam0_ts_replaced\":%s"
                        ",\"cam1_ts_replaced\":%s"
                        ",\"cam0_ts_us\":%" PRIu64
                        ",\"cam1_ts_us\":%" PRIu64
                        ",\"eval_ts_us\":%" PRIu64
                        ",\"err_pitch_deg\":",
                        r->calc_seq, r->stereo_pair_id, r->status_seq, r->target_idx,
                        (unsigned)r->p6_raw_source, r->p6_source, r->target_source,
                        r->cam0_ts_source, r->cam1_ts_source,
                        r->cam0_ts_replaced ? "true" : "false",
                        r->cam1_ts_replaced ? "true" : "false",
                        r->cam0_ts_us, r->cam1_ts_us, r->eval_ts_us);
                if (r->has_err_pitch && isfinite(r->err_pitch_deg)) {
                    fprintf(fp, "%.3f", r->err_pitch_deg);
                } else {
                    fputs("null", fp);
                }
                fprintf(fp, ",\"base_act_pitch_deg\":%.2f,\"base_act_rx_ts_us\":%" PRIu64 ",\"calc_pitch_deg\":",
                        isfinite(r->base_act_pitch_deg) ? r->base_act_pitch_deg : 0.0,
                        r->base_act_rx_ts_us);
                if (r->has_calc_pitch && isfinite(r->calc_pitch_deg)) {
                    fprintf(fp, "%.2f", r->calc_pitch_deg);
                } else {
                    fputs("null", fp);
                }
                fprintf(fp, ",\"follow_state\":\"%s\",\"uart_sent\":%s,\"uart_tx_count\":%" PRIu32,
                        r->follow_state, r->uart_sent ? "true" : "false", r->uart_tx_count);
                if (r->uart_sent) {
                    fprintf(fp, ",\"uart_pitch_x10\":%d,\"uart_pitch_deg\":%.1f"
                                ",\"uart_tx_ts_us\":%" PRIu64 ",\"uart_last_tx_ts_us\":%" PRIu64
                                ",\"not_sent_reason\":null}\n",
                            (int)r->uart_pitch_x10, (double)r->uart_pitch_x10 / 10.0,
                            r->uart_tx_ts_us, r->uart_last_tx_ts_us);
                } else {
                    fprintf(fp, ",\"uart_pitch_x10\":null,\"uart_pitch_deg\":null"
                                ",\"uart_tx_ts_us\":null,\"uart_last_tx_ts_us\":null"
                                ",\"not_sent_reason\":\"%s\"}\n",
                            reason ? reason : "not_sent");
                }
            }
            pthread_mutex_unlock(&d->mu);
            if (fclose(fp) != 0) ok = false;
        }
    }
    free(d->recs);
    d->recs = NULL;
    d->enabled = false;
    if (d->mu_init) {
        pthread_mutex_destroy(&d->mu);
        d->mu_init = false;
    }
    return ok;
}

void dv_vspot_follow_step(dv_vspot_follower_t *f,
                          const dv_status_snapshot_t *snap,
                          const nir25_calibration_t *calib,
                          uint64_t now_us,
                          aa55_link *aa) {
    if (!f || !f->mu_init) return;

    pthread_mutex_lock(&f->mu);
    if (!f->active) {
        pthread_mutex_unlock(&f->mu);
        return;
    }
    dv_vspot_pitch_diag_t *diag = f->pitch_diag;

    if (!aa) {
        snprintf(f->status.state, sizeof(f->status.state), "ERROR");
        snprintf(f->status.last_error, sizeof(f->status.last_error),
                 "AA55 UART not configured (--follow-uart required)");
        f->status.has_err = false;
        f->status.has_cmd = false;
        snprintf(f->status.target_source, sizeof(f->status.target_source), "none");
        if (diag && snap) {
            dv_vspot_pitch_diag_rec_t dr;
            memset(&dr, 0, sizeof(dr));
            dr.stereo_pair_id = snap->stereo_pair_id;
            dr.status_seq = snap->seq;
            dr.target_idx = f->target_idx;
            dr.p6_raw_source = snap->nir25.points[NIR25_P6_NOSE_TIP].source;
            snprintf(dr.p6_source, sizeof(dr.p6_source), "%s", raw_point_source_str(dr.p6_raw_source, false));
            snprintf(dr.target_source, sizeof(dr.target_source), "missing");
            snprintf(dr.cam0_ts_source, sizeof(dr.cam0_ts_source), "%s", ts_source_str(snap->cam0_ts.ts_source));
            snprintf(dr.cam1_ts_source, sizeof(dr.cam1_ts_source), "%s", ts_source_str(snap->cam1_ts.ts_source));
            dr.cam0_ts_replaced = snap->cam0_ts.ts_replaced;
            dr.cam1_ts_replaced = snap->cam1_ts.ts_replaced;
            dr.cam0_ts_us = snap->cam0_ts.normalized_ts_us;
            dr.cam1_ts_us = snap->cam1_ts.normalized_ts_us;
            dr.eval_ts_us = now_us;
            dr.base_act_pitch_deg = snap->aa55.act_pitch_deg;
            dr.base_act_rx_ts_us = snap->aa55.status_ts_us;
            snprintf(dr.follow_state, sizeof(dr.follow_state), "ERROR");
            snprintf(dr.not_sent_reason, sizeof(dr.not_sent_reason), "uart_not_attached");
            (void)pitch_diag_record_calc(diag, &dr);
        }
        pthread_mutex_unlock(&f->mu);
        return;
    }

    if (!snap || !snap->aa55.link_ok) {
        snprintf(f->status.state, sizeof(f->status.state), "ERROR");
        snprintf(f->status.last_error, sizeof(f->status.last_error), "AA55 UART link_ok=false");
        f->status.has_err = false;
        f->status.has_cmd = false;
        snprintf(f->status.target_source, sizeof(f->status.target_source), "none");
        if (diag && snap) {
            dv_vspot_pitch_diag_rec_t dr;
            memset(&dr, 0, sizeof(dr));
            dr.stereo_pair_id = snap->stereo_pair_id;
            dr.status_seq = snap->seq;
            dr.target_idx = f->target_idx;
            dr.p6_raw_source = snap->nir25.points[NIR25_P6_NOSE_TIP].source;
            snprintf(dr.p6_source, sizeof(dr.p6_source), "%s", raw_point_source_str(dr.p6_raw_source, false));
            snprintf(dr.target_source, sizeof(dr.target_source), "missing");
            snprintf(dr.cam0_ts_source, sizeof(dr.cam0_ts_source), "%s", ts_source_str(snap->cam0_ts.ts_source));
            snprintf(dr.cam1_ts_source, sizeof(dr.cam1_ts_source), "%s", ts_source_str(snap->cam1_ts.ts_source));
            dr.cam0_ts_replaced = snap->cam0_ts.ts_replaced;
            dr.cam1_ts_replaced = snap->cam1_ts.ts_replaced;
            dr.cam0_ts_us = snap->cam0_ts.normalized_ts_us;
            dr.cam1_ts_us = snap->cam1_ts.normalized_ts_us;
            dr.eval_ts_us = now_us;
            dr.base_act_pitch_deg = snap->aa55.act_pitch_deg;
            dr.base_act_rx_ts_us = snap->aa55.status_ts_us;
            snprintf(dr.follow_state, sizeof(dr.follow_state), "ERROR");
            snprintf(dr.not_sent_reason, sizeof(dr.not_sent_reason), "link_down");
            (void)pitch_diag_record_calc(diag, &dr);
        }
        send_zero_light_release(aa);
        pthread_mutex_unlock(&f->mu);
        return;
    }

    const int target_idx = f->target_idx;
    bool has_target = false;
    double target_mm[3] = {0.0, 0.0, 0.0};
    const char *tgt_src = "none";
    bool used_mono_fallback = false;
    uint8_t tgt_raw_src = NIR25_SOURCE_MISSING;

    if (target_idx >= 0 && target_idx < (int)NIR25_POINT_COUNT) {
        const nir25_solved_point_t *pt = &snap->nir25.points[target_idx];
        tgt_raw_src = pt->source;
        if (pt->source != NIR25_SOURCE_MISSING && finite3(pt->xyz_cam0_mm) &&
            pt->xyz_cam0_mm[2] >= f->cfg.min_valid_z_mm &&
            pt->xyz_cam0_mm[2] <= f->cfg.max_valid_z_mm) {
            double z = pt->xyz_cam0_mm[2];
            f->last_z_mm = f->has_last_z ? (0.7 * f->last_z_mm + 0.3 * z) : z;
            f->has_last_z = true;
            f->last_z_us = now_us;
            target_mm[0] = pt->xyz_cam0_mm[0];
            target_mm[1] = pt->xyz_cam0_mm[1];
            target_mm[2] = pt->xyz_cam0_mm[2];
            has_target = true;
            tgt_src = "stereo_3d";
        } else if (calib && snap->cam0_face_ok && f->has_last_z &&
                   now_us >= f->last_z_us && (now_us - f->last_z_us) < UINT64_C(1500000)) {
            double u = snap->cam0_uv[target_idx][0];
            double v = snap->cam0_uv[target_idx][1];
            double xy[2];
            if ((u > 1.0 || v > 1.0) && undistort_cam0(calib, u, v, xy)) {
                double z = f->last_z_mm;
                target_mm[0] = xy[0] * z;
                target_mm[1] = xy[1] * z;
                target_mm[2] = z;
                has_target = true;
                used_mono_fallback = true;
                tgt_src = "mono_depth_hold";
            }
        }
    }

    /* Fix A: Align Pitch reference attitude to stereo camera timestamp (midpoint of cam0/cam1
     * V4L2 monotonic EOF timestamps) via AA55 RX history interpolation so delayed visual error
     * is never added onto a +25..60 ms newer motor readback angle. Yaw path stays unchanged. */
    uint64_t pitch_query_ts_us = 0u;
    if (snap->cam0_ts.normalized_ts_us > 0u && snap->cam1_ts.normalized_ts_us > 0u) {
        pitch_query_ts_us = (snap->cam0_ts.normalized_ts_us / 2u) +
                            (snap->cam1_ts.normalized_ts_us / 2u);
    } else if (snap->cam0_ts.normalized_ts_us > 0u) {
        pitch_query_ts_us = snap->cam0_ts.normalized_ts_us;
    }
    double base_pitch_deg = snap->aa55.act_pitch_deg;
    uint64_t base_pitch_ts_us = snap->aa55.status_ts_us;
    bool pitch_ts_aligned = true;
    if (pitch_query_ts_us > 0u) {
        double aligned_y = 0.0, aligned_p = 0.0;
        uint64_t aligned_ts = 0u;
        if (aa55_lookup_attitude_at(aa, pitch_query_ts_us,
                                    UINT64_C(250000), UINT64_C(80000),
                                    &aligned_y, &aligned_p, &aligned_ts)) {
            base_pitch_deg = aligned_p;
            base_pitch_ts_us = aligned_ts;
            pitch_ts_aligned = true;
        } else {
            pitch_ts_aligned = false;
        }
    }

    const bool was_db = (strcmp(f->status.state, "DEADBAND") == 0);
    dv_voa_mac_baseline_out_t step;
    dv_voa_mac_baseline_step(
        &f->cfg,
        snap->aa55.act_yaw_deg,
        base_pitch_deg,
        has_target,
        target_mm,
        f->has_prev_cmd,
        f->prev_cmd_yaw_deg,
        f->prev_cmd_pitch_deg,
        was_db,
        &step
    );

    /* Fix B: Do not update Pitch target from mono_depth_hold / template_filled / unaligned frames.
     * Hold the previous valid Pitch command so transient stereo dropouts during motion cannot
     * inject depth-lagged +1.2 deg jumps or sign flips. */
    const bool pitch_source_triangulated =
        has_target && !used_mono_fallback && (tgt_raw_src == NIR25_SOURCE_TRIANGULATED);
    if (!pitch_source_triangulated || !pitch_ts_aligned) {
        double hold_pitch = f->has_prev_cmd ? f->prev_cmd_pitch_deg : base_pitch_deg;
        if (hold_pitch < f->cfg.pitch_min_deg) hold_pitch = f->cfg.pitch_min_deg;
        if (hold_pitch > f->cfg.pitch_max_deg) hold_pitch = f->cfg.pitch_max_deg;
        step.cmd_pitch_deg = round(hold_pitch * 100.0) / 100.0;
    }

    f->has_prev_cmd = true;
    f->prev_cmd_yaw_deg = step.cmd_yaw_deg;
    f->prev_cmd_pitch_deg = step.cmd_pitch_deg;

    f->status.active = true;
    snprintf(f->status.state, sizeof(f->status.state), "%s", step.state);
    f->status.zero_light_enforced = true;
    f->status.has_err = step.has_err;
    f->status.err_yaw_deg = step.err_yaw_deg;
    f->status.err_pitch_deg = step.err_pitch_deg;
    f->status.has_cmd = true;
    f->status.cmd_yaw_deg = step.cmd_yaw_deg;
    f->status.cmd_pitch_deg = step.cmd_pitch_deg;
    snprintf(f->status.target_source, sizeof(f->status.target_source), "%s", tgt_src);
    f->status.last_error[0] = '\0';

    uint64_t diag_seq = 0u;
    if (diag) {
        dv_vspot_pitch_diag_rec_t dr;
        memset(&dr, 0, sizeof(dr));
        dr.stereo_pair_id = snap->stereo_pair_id;
        dr.status_seq = snap->seq;
        dr.target_idx = target_idx;
        dr.p6_raw_source = snap->nir25.points[NIR25_P6_NOSE_TIP].source;
        bool p6_mono = (target_idx == NIR25_P6_NOSE_TIP) && used_mono_fallback;
        snprintf(dr.p6_source, sizeof(dr.p6_source), "%s", raw_point_source_str(dr.p6_raw_source, p6_mono));
        snprintf(dr.target_source, sizeof(dr.target_source), "%s",
                 has_target ? raw_point_source_str(tgt_raw_src, used_mono_fallback) : "missing");
        snprintf(dr.cam0_ts_source, sizeof(dr.cam0_ts_source), "%s", ts_source_str(snap->cam0_ts.ts_source));
        snprintf(dr.cam1_ts_source, sizeof(dr.cam1_ts_source), "%s", ts_source_str(snap->cam1_ts.ts_source));
        dr.cam0_ts_replaced = snap->cam0_ts.ts_replaced;
        dr.cam1_ts_replaced = snap->cam1_ts.ts_replaced;
        dr.cam0_ts_us = snap->cam0_ts.normalized_ts_us;
        dr.cam1_ts_us = snap->cam1_ts.normalized_ts_us;
        dr.eval_ts_us = now_us;
        dr.has_err_pitch = step.has_err;
        dr.err_pitch_deg = step.err_pitch_deg;
        dr.base_act_pitch_deg = base_pitch_deg;
        dr.base_act_rx_ts_us = base_pitch_ts_us;
        dr.has_calc_pitch = true;
        dr.calc_pitch_deg = step.cmd_pitch_deg;
        snprintf(dr.follow_state, sizeof(dr.follow_state), "%s", step.state);
        diag_seq = pitch_diag_record_calc(diag, &dr);
    }

    aa55_manual_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.active = true;
    cmd.motor_on = true;
    cmd.yaw_deg = step.cmd_yaw_deg;
    cmd.pitch_deg = step.cmd_pitch_deg;
    /* Hardcoded zero-light invariant: NEVER allow red or IR output from virtual-spot follow. */
    cmd.red_on = false;
    cmd.ir_on = false;
    cmd.red_ma = 0;
    cmd.ir_ma = 0;
    cmd.diag_seq = diag_seq;
    /* Hold f->mu across aa55_set_manual so dv_vspot_follow_stop() strictly serializes against
     * any in-flight step and no stale active command can be written after stop returns. */
    aa55_set_manual(aa, &cmd);
    pthread_mutex_unlock(&f->mu);
}
