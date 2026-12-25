#include "voa_preview.h"

#include <float.h>
#include <math.h>
#include <string.h>

/* Fixed facial surface triangulation over FaceMesh direct-observed landmarks (0..14). */
static const uint8_t kFaceTris[][3] = {
    {4, 0, 5},   {4, 5, 2},
    {5, 0, 7},   {5, 7, 6},   {5, 6, 8},   {5, 8, 2},
    {0, 1, 13},  {0, 13, 7},
    {2, 8, 14},  {2, 14, 3},
    {6, 7, 11},  {6, 11, 8},
    {7, 13, 9},  {7, 9, 11},  {8, 11, 10}, {8, 10, 14},
    {11, 9, 12}, {11, 12, 10}
};

static bool finite3(const double v[3]) {
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

static void copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    size_t n = strlen(src);
    if (n >= cap) n = cap - 1;
    memcpy(dst, src, n);
    dst[n] = '\0';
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

static bool project_cam(const nir25_calibration_t *c, unsigned cam,
                        const double p_c0[3], double uv[2]) {
    if (!c || !finite3(p_c0)) return false;
    double p[3] = {p_c0[0], p_c0[1], p_c0[2]};
    if (cam == 1u) {
        p[0] = c->R[0] * p_c0[0] + c->R[1] * p_c0[1] + c->R[2] * p_c0[2] + c->T_mm[0];
        p[1] = c->R[3] * p_c0[0] + c->R[4] * p_c0[1] + c->R[5] * p_c0[2] + c->T_mm[1];
        p[2] = c->R[6] * p_c0[0] + c->R[7] * p_c0[1] + c->R[8] * p_c0[2] + c->T_mm[2];
    }
    if (!finite3(p) || p[2] <= 1e-6) return false;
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

static bool ray_tri_intersect_forward(const double orig[3], const double dir[3],
                                      const double v0[3], const double v1[3], const double v2[3],
                                      double *out_t) {
    double e1[3], e2[3], h[3], s[3], q[3];
    sub3(v1, v0, e1);
    sub3(v2, v0, e2);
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
    if (!isfinite(t) || t <= 10.0) return false; /* strictly forward */
    *out_t = t;
    return true;
}

dv_voa_preview_cfg_t dv_voa_preview_cfg_default(void) {
    dv_voa_preview_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.enabled = false;
    cfg.min_valid_z_mm = 200.0;
    cfg.max_valid_z_mm = 1500.0;
    cfg.max_tri_dz_mm = 45.0;
    cfg.max_tri_edge_mm = 95.0;
    cfg.max_vertex_p6_dz_mm = 80.0;
    return cfg;
}

dv_voa_preview_cad_t dv_voa_preview_cad_v56_panel(void) {
    dv_voa_preview_cad_t cad;
    memset(&cad, 0, sizeof(cad));
    cad.explicit_cad_loaded = true;
    cad.has_emitter_origin = true;
    cad.has_emitter_dir = true;
    cad.emitter_origin_cam0_mm[0] = 27.5;
    cad.emitter_origin_cam0_mm[1] = 3.1;
    cad.emitter_origin_cam0_mm[2] = -2.4;
    cad.emitter_dir_cam0[0] = 0.0;
    cad.emitter_dir_cam0[1] = 0.0;
    cad.emitter_dir_cam0[2] = 1.0;
    copy_str(cad.cad_label, sizeof(cad.cad_label), "v56_panel_proxy");
    return cad;
}

void dv_voa_preview_eval(const dv_voa_preview_cfg_t *cfg,
                         const nir25_calibration_t *calib,
                         const dv_status_snapshot_t *snap,
                         dv_voa_preview_t *out) {
    if (!out) return;
    /* Zero-init guarantees zero carry-over of any previous frame's predicted spot or follow ray. */
    memset(out, 0, sizeof(*out));
    out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_DISABLED;
    out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_DISABLED;

    if (snap) {
        copy_str(out->session_id, sizeof(out->session_id),
                 snap->session_id[0] ? snap->session_id : "unknown");
        out->status_seq = snap->seq;
        out->stereo_pair_id = snap->stereo_pair_id;
        out->cam0_v4l2_seq = snap->cam0_ts.v4l2_seq;
        out->cam1_v4l2_seq = snap->cam1_ts.v4l2_seq;
        out->pair_fresh = snap->pair_fresh;
        out->held = snap->held;
        out->is_synthetic = (snap->cam0_ts.ts_source == (uint8_t)DV_TS_SRC_MOCK_SYNTHETIC) ||
                            (snap->cam1_ts.ts_source == (uint8_t)DV_TS_SRC_MOCK_SYNTHETIC);
        out->calib_loaded = snap->calib_loaded && (calib != NULL);
        out->calib_crc32 = snap->calib_crc32;
        out->cam0_w = snap->cam0_w;
        out->cam0_h = snap->cam0_h;
        out->cam1_w = snap->cam1_w;
        out->cam1_h = snap->cam1_h;
        out->p6_source = snap->nir25.points[NIR25_P6_NOSE_TIP].source;
    }

    if (!cfg || !cfg->enabled) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_DISABLED;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_DISABLED;
        return;
    }
    copy_str(out->cad_label, sizeof(out->cad_label), cfg->cad.cad_label);

    if (!cfg->cad.explicit_cad_loaded || !cfg->cad.has_emitter_origin || !cfg->cad.has_emitter_dir ||
        !finite3(cfg->cad.emitter_origin_cam0_mm) || !finite3(cfg->cad.emitter_dir_cam0)) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CAD_UNCONFIGURED;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CAD_UNCONFIGURED;
        return;
    }
    double d_len = norm3(cfg->cad.emitter_dir_cam0);
    if (!isfinite(d_len) || d_len < 1e-6) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CAD_UNCONFIGURED;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CAD_UNCONFIGURED;
        return;
    }
    double dir[3] = {
        cfg->cad.emitter_dir_cam0[0] / d_len,
        cfg->cad.emitter_dir_cam0[1] / d_len,
        cfg->cad.emitter_dir_cam0[2] / d_len
    };
    const double *orig = cfg->cad.emitter_origin_cam0_mm;

    if (!snap || !calib || !snap->calib_loaded) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CALIB_NOT_LOADED;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_CALIB_NOT_LOADED;
        return;
    }

    /* Status sequence increment is NOT a new frame: reject held/stale frames immediately. */
    if (snap->held || !snap->pair_fresh || snap->cam0_hold || snap->cam1_hold) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_FRAME_HELD;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_FRAME_HELD;
        return;
    }

    /* Fixed P6 nose tip check: strictly real stereo (source == 1). */
    const uint8_t p6_src = snap->nir25.points[NIR25_P6_NOSE_TIP].source;
    const double *p6_xyz = snap->nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm;
    out->p6_source = p6_src;
    if (p6_src == NIR25_SOURCE_TEMPLATE_FILLED) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED;
        return;
    }
    if (p6_src != NIR25_SOURCE_TRIANGULATED || !snap->cam0_face_ok || !snap->cam1_face_ok) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_NOT_STEREO;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_NOT_STEREO;
        return;
    }
    if (!finite3(p6_xyz) ||
        p6_xyz[2] < cfg->min_valid_z_mm ||
        p6_xyz[2] > cfg->max_valid_z_mm) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_COORD;
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_COORD;
        return;
    }

    /* Populate verified P6 target point & projections. */
    memcpy(out->p6_cam0_mm, p6_xyz, sizeof(out->p6_cam0_mm));
    if (project_cam(calib, 0u, out->p6_cam0_mm, out->p6_uv0) &&
        project_cam(calib, 1u, out->p6_cam0_mm, out->p6_uv1)) {
        out->p6_valid = true;
    }

    /* Populate CAD optical axis reference point at P6 depth (reference ONLY). */
    if (fabs(dir[2]) > 1e-6) {
        double t_ref = (out->p6_cam0_mm[2] - orig[2]) / dir[2];
        if (isfinite(t_ref) && t_ref > 10.0) {
            double ref_pt[3] = {
                orig[0] + t_ref * dir[0],
                orig[1] + t_ref * dir[1],
                orig[2] + t_ref * dir[2]
            };
            if (project_cam(calib, 0u, ref_pt, out->cad_ref_uv0) &&
                project_cam(calib, 1u, ref_pt, out->cad_ref_uv1)) {
                memcpy(out->cad_ref_cam0_mm, ref_pt, sizeof(out->cad_ref_cam0_mm));
                out->cad_ref_valid = true;
            }
        }
    }

    /* Populate software follow virtual ray from explicit CAD emitter origin -> current-frame P6.
     * Software prediction ONLY; does NOT imply motor target angles or real laser alignment. */
    double follow_vec[3];
    sub3(out->p6_cam0_mm, orig, follow_vec);
    double follow_dist = norm3(follow_vec);
    double follow_dir[3] = {0.0, 0.0, 0.0};
    if (isfinite(follow_dist) && follow_dist > 10.0) {
        follow_dir[0] = follow_vec[0] / follow_dist;
        follow_dir[1] = follow_vec[1] / follow_dist;
        follow_dir[2] = follow_vec[2] / follow_dist;
        memcpy(out->follow_ray_origin_cam0_mm, orig, sizeof(out->follow_ray_origin_cam0_mm));
        memcpy(out->follow_ray_dir_cam0, follow_dir, sizeof(out->follow_ray_dir_cam0));
        out->follow_p6_dist_mm = follow_dist;
        out->follow_ray_valid = true;

        /* Project a forward point along the ray (well in front of both lenses) for 2D ray drawing. */
        double t_start = fmax(150.0, 0.55 * follow_dist);
        if (t_start >= follow_dist - 20.0) {
            t_start = 0.5 * follow_dist;
        }
        double start_pt[3] = {
            orig[0] + t_start * follow_dir[0],
            orig[1] + t_start * follow_dir[1],
            orig[2] + t_start * follow_dir[2]
        };
        if (project_cam(calib, 0u, start_pt, out->follow_ray_start_uv0) &&
            project_cam(calib, 1u, start_pt, out->follow_ray_start_uv1)) {
            out->follow_ray_start_uv_valid = true;
        }
    } else {
        out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_COORD;
    }

    /* Build local facial surface strictly from current-frame triangulated vertices (source == 1)
     * with depth-discontinuity & edge-length rejection, and test forward intersections for BOTH
     * the fixed CAD optical axis and the software follow ray. */
    const size_t n_tris = sizeof(kFaceTris) / sizeof(kFaceTris[0]);
    double best_t = DBL_MAX;
    bool hit = false;
    double best_follow_t = DBL_MAX;
    bool follow_hit = false;
    uint32_t valid_tris = 0u;
    uint32_t depth_rej = 0u;

    for (size_t i = 0; i < n_tris; ++i) {
        unsigned ia = kFaceTris[i][0], ib = kFaceTris[i][1], ic = kFaceTris[i][2];
        if (snap->nir25.points[ia].source != NIR25_SOURCE_TRIANGULATED ||
            snap->nir25.points[ib].source != NIR25_SOURCE_TRIANGULATED ||
            snap->nir25.points[ic].source != NIR25_SOURCE_TRIANGULATED) {
            continue;
        }
        const double *pa = snap->nir25.points[ia].xyz_cam0_mm;
        const double *pb = snap->nir25.points[ib].xyz_cam0_mm;
        const double *pc = snap->nir25.points[ic].xyz_cam0_mm;
        if (!finite3(pa) || !finite3(pb) || !finite3(pc)) {
            continue;
        }
        double za = pa[2], zb = pb[2], zc = pc[2];
        if (za < cfg->min_valid_z_mm || za > cfg->max_valid_z_mm ||
            zb < cfg->min_valid_z_mm || zb > cfg->max_valid_z_mm ||
            zc < cfg->min_valid_z_mm || zc > cfg->max_valid_z_mm) {
            ++depth_rej;
            continue;
        }
        double max_dz = fmax(fabs(za - zb), fmax(fabs(zb - zc), fabs(zc - za)));
        double max_p6_dz = fmax(fabs(za - out->p6_cam0_mm[2]),
                                fmax(fabs(zb - out->p6_cam0_mm[2]), fabs(zc - out->p6_cam0_mm[2])));
        double e_ab[3], e_bc[3], e_ca[3];
        sub3(pa, pb, e_ab);
        sub3(pb, pc, e_bc);
        sub3(pc, pa, e_ca);
        double max_edge = fmax(norm3(e_ab), fmax(norm3(e_bc), norm3(e_ca)));
        if (max_dz > cfg->max_tri_dz_mm || max_p6_dz > cfg->max_vertex_p6_dz_mm ||
            max_edge > cfg->max_tri_edge_mm) {
            ++depth_rej;
            continue;
        }
        ++valid_tris;
        double t = 0.0;
        if (ray_tri_intersect_forward(orig, dir, pa, pb, pc, &t)) {
            if (t < best_t) {
                best_t = t;
                hit = true;
            }
        }
        if (out->follow_ray_valid) {
            double ft = 0.0;
            if (ray_tri_intersect_forward(orig, follow_dir, pa, pb, pc, &ft)) {
                if (ft < best_follow_t) {
                    best_follow_t = ft;
                    follow_hit = true;
                }
            }
        }
    }

    out->valid_surface_tris = valid_tris;
    out->depth_rejected_tris = depth_rej;

    if (valid_tris == 0u) {
        uint8_t surf_reason = (depth_rej > 0u)
            ? (uint8_t)DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY
            : (uint8_t)DV_VOA_PREV_INVALID_NO_VALID_SURFACE;
        out->invalid_reason = surf_reason;
        if (out->follow_ray_valid) {
            out->follow_invalid_reason = surf_reason;
        }
        return;
    }

    /* Fixed CAD ray intersection result */
    if (!hit) {
        out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
    } else {
        double spot[3] = {
            orig[0] + best_t * dir[0],
            orig[1] + best_t * dir[1],
            orig[2] + best_t * dir[2]
        };
        if (project_cam(calib, 0u, spot, out->pred_spot_uv0) &&
            project_cam(calib, 1u, spot, out->pred_spot_uv1)) {
            memcpy(out->pred_spot_cam0_mm, spot, sizeof(out->pred_spot_cam0_mm));
            out->pred_spot_t_mm = best_t;
            out->pred_spot_valid = true;
            out->invalid_reason = (uint8_t)DV_VOA_PREV_OK;
        } else {
            out->invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
        }
    }

    /* Software follow ray first forward intersection (NEVER substitutes P6 when no hit) */
    if (out->follow_ray_valid) {
        if (!follow_hit) {
            out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
        } else {
            double fspot[3] = {
                orig[0] + best_follow_t * follow_dir[0],
                orig[1] + best_follow_t * follow_dir[1],
                orig[2] + best_follow_t * follow_dir[2]
            };
            if (project_cam(calib, 0u, fspot, out->follow_hit_uv0) &&
                project_cam(calib, 1u, fspot, out->follow_hit_uv1)) {
                double diff[3];
                sub3(fspot, out->p6_cam0_mm, diff);
                memcpy(out->follow_hit_cam0_mm, fspot, sizeof(out->follow_hit_cam0_mm));
                out->follow_hit_t_mm = best_follow_t;
                out->follow_hit_p6_offset_mm = norm3(diff);
                out->follow_hit_valid = true;
                out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_OK;
            } else {
                out->follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
            }
        }
    }
}
