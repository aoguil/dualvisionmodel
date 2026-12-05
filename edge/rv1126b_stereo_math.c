#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include "rv1126b_stereo_math.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint32_t read_u32_le_s(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static double read_f64_le_s(const uint8_t *p) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) {
        u |= ((uint64_t)p[i]) << (8 * i);
    }
    double d = 0.0;
    memcpy(&d, &u, sizeof(d));
    return d;
}

const char *dv_safety_name(int32_t safety_code) {
    if (safety_code == DV_SAFETY_STOP) return "STOP";
    if (safety_code == DV_SAFETY_WARN) return "WARN";
    return "OK";
}

int dv_stereo_calib_load(const char *path, dv_stereo_calib_t *out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    uint8_t buf[DV_CALIB_HEADER_BYTES + DV_CALIB_PAYLOAD_BYTES];
    size_t got = fread(buf, 1, sizeof(buf), fp);
    int extra = fgetc(fp);
    fclose(fp);
    if (got != sizeof(buf) || extra != EOF) return -3;

    if (buf[0] != DV_CALIB_MAGIC0 || buf[1] != DV_CALIB_MAGIC1 ||
        buf[2] != DV_CALIB_MAGIC2 || buf[3] != DV_CALIB_MAGIC3) {
        return -4;
    }
    uint32_t version = read_u32_le_s(buf + 4);
    out->w0 = read_u32_le_s(buf + 8);
    out->h0 = read_u32_le_s(buf + 12);
    out->w1 = read_u32_le_s(buf + 16);
    out->h1 = read_u32_le_s(buf + 20);
    uint32_t crc_expected = read_u32_le_s(buf + 24);
    if (version != DV_CALIB_VERSION || out->w0 == 0 || out->h0 == 0 || out->w1 == 0 || out->h1 == 0) {
        return -5;
    }
    const uint8_t *payload = buf + DV_CALIB_HEADER_BYTES;
    uint32_t crc_actual = dv_crc32(payload, DV_CALIB_PAYLOAD_BYTES);
    if (crc_actual != crc_expected) return -6;
    out->crc32 = crc_actual;

    size_t off = 0;
    double *targets[7] = {out->K0, out->dist0, out->K1, out->dist1, out->R, out->T_mm, out->F};
    int counts[7] = {9, 5, 9, 5, 9, 3, 9};
    for (int blk = 0; blk < 7; ++blk) {
        for (int i = 0; i < counts[blk]; ++i) {
            targets[blk][i] = read_f64_le_s(payload + off);
            off += 8;
        }
    }
    return 0;
}

void dv_undistort_pixel(
    const double K[9],
    const double dist[5],
    double u_px,
    double v_px,
    double *xn_out,
    double *yn_out
) {
    double xd = (u_px - K[2]) / K[0];
    double yd = (v_px - K[5]) / K[4];
    double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
    double x = xd, y = yd;
    for (int it = 0; it < 20; ++it) {
        double r2 = x * x + y * y;
        double icdist = 1.0 / (1.0 + ((k3 * r2 + k2) * r2 + k1) * r2);
        double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        double x_next = (xd - dx) * icdist;
        double y_next = (yd - dy) * icdist;
        double step2 = (x_next - x) * (x_next - x) + (y_next - y) * (y_next - y);
        x = x_next;
        y = y_next;
        if (step2 < 1e-22) break;
    }
    *xn_out = x;
    *yn_out = y;
}

int dv_project_point_cam(
    const double K[9],
    const double dist[5],
    const double R[9],
    const double T[3],
    const double xyz_cam0[3],
    double uv_out[2]
) {
    double xc[3];
    if (R && T) {
        xc[0] = R[0] * xyz_cam0[0] + R[1] * xyz_cam0[1] + R[2] * xyz_cam0[2] + T[0];
        xc[1] = R[3] * xyz_cam0[0] + R[4] * xyz_cam0[1] + R[5] * xyz_cam0[2] + T[1];
        xc[2] = R[6] * xyz_cam0[0] + R[7] * xyz_cam0[1] + R[8] * xyz_cam0[2] + T[2];
    } else {
        xc[0] = xyz_cam0[0];
        xc[1] = xyz_cam0[1];
        xc[2] = xyz_cam0[2];
    }
    if (!isfinite(xc[0]) || !isfinite(xc[1]) || !isfinite(xc[2]) || xc[2] <= 1e-6) {
        uv_out[0] = 0.0;
        uv_out[1] = 0.0;
        return -1;
    }
    double x = xc[0] / xc[2];
    double y = xc[1] / xc[2];
    double r2 = x * x + y * y;
    double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
    double rad = 1.0 + ((k3 * r2 + k2) * r2 + k1) * r2;
    double xp = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    double yp = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    uv_out[0] = K[0] * xp + K[2];
    uv_out[1] = K[4] * yp + K[5];
    return 0;
}

double dv_sampson_error_px(
    const double F[9],
    double u0_undist_px,
    double v0_undist_px,
    double u1_undist_px,
    double v1_undist_px
) {
    double l1[3] = {
        F[0] * u0_undist_px + F[1] * v0_undist_px + F[2],
        F[3] * u0_undist_px + F[4] * v0_undist_px + F[5],
        F[6] * u0_undist_px + F[7] * v0_undist_px + F[8]
    };
    double l0x = u1_undist_px * F[0] + v1_undist_px * F[3] + F[6];
    double l0y = u1_undist_px * F[1] + v1_undist_px * F[4] + F[7];
    double num = fabs(u1_undist_px * l1[0] + v1_undist_px * l1[1] + l1[2]);
    double den = sqrt(l1[0] * l1[0] + l1[1] * l1[1] + l0x * l0x + l0y * l0y);
    return (den > 1e-12) ? (num / den) : 1e9;
}

int dv_triangulate_point(
    const dv_stereo_calib_t *calib,
    const double uv0[2],
    const double uv1[2],
    double max_epi_px,
    double max_reproj_px,
    double min_depth_mm,
    double xyz_out[3],
    double *epi_err_out,
    double *reproj_err_out
) {
    if (!calib || !uv0 || !uv1 || !xyz_out) return -1;
    if (!isfinite(uv0[0]) || !isfinite(uv0[1]) || !isfinite(uv1[0]) || !isfinite(uv1[1])) return -2;
    if (uv0[0] < 0.0 || uv0[0] >= (double)calib->w0 || uv0[1] < 0.0 || uv0[1] >= (double)calib->h0 ||
        uv1[0] < 0.0 || uv1[0] >= (double)calib->w1 || uv1[1] < 0.0 || uv1[1] >= (double)calib->h1) {
        return -3;
    }

    double xn0 = 0.0, yn0 = 0.0, xn1 = 0.0, yn1 = 0.0;
    dv_undistort_pixel(calib->K0, calib->dist0, uv0[0], uv0[1], &xn0, &yn0);
    dv_undistort_pixel(calib->K1, calib->dist1, uv1[0], uv1[1], &xn1, &yn1);
    if (!isfinite(xn0) || !isfinite(yn0) || !isfinite(xn1) || !isfinite(yn1)) return -4;

    double u0u = calib->K0[0] * xn0 + calib->K0[2];
    double v0u = calib->K0[4] * yn0 + calib->K0[5];
    double u1u = calib->K1[0] * xn1 + calib->K1[2];
    double v1u = calib->K1[4] * yn1 + calib->K1[5];
    double epi = dv_sampson_error_px(calib->F, u0u, v0u, u1u, v1u);
    if (epi_err_out) *epi_err_out = epi;
    if (epi > max_epi_px) return -5;

    /* Ray angle convergence check */
    double r1c[3] = {
        calib->R[0] * xn1 + calib->R[3] * yn1 + calib->R[6],
        calib->R[1] * xn1 + calib->R[4] * yn1 + calib->R[7],
        calib->R[2] * xn1 + calib->R[5] * yn1 + calib->R[8]
    };
    double cx = yn0 * r1c[2] - 1.0 * r1c[1];
    double cy = 1.0 * r1c[0] - xn0 * r1c[2];
    double cz = xn0 * r1c[1] - yn0 * r1c[0];
    double n0 = sqrt(xn0 * xn0 + yn0 * yn0 + 1.0);
    double n1 = sqrt(r1c[0] * r1c[0] + r1c[1] * r1c[1] + r1c[2] * r1c[2]);
    double sine = sqrt(cx * cx + cy * cy + cz * cz) / (n0 * n1);
    if (sine < sin(0.25 * M_PI / 180.0)) return -6;

    /* Column-scaled (S = 500 mm) and row-normalized DLT */
    const double S = 500.0;
    const double invS = 1.0 / S;
    double A[4][4] = {
        {-1.0, 0.0, xn0, 0.0},
        { 0.0, -1.0, yn0, 0.0},
        {xn1 * calib->R[6] - calib->R[0], xn1 * calib->R[7] - calib->R[1], xn1 * calib->R[8] - calib->R[2], (xn1 * calib->T_mm[2] - calib->T_mm[0]) * invS},
        {yn1 * calib->R[6] - calib->R[3], yn1 * calib->R[7] - calib->R[4], yn1 * calib->R[8] - calib->R[5], (yn1 * calib->T_mm[2] - calib->T_mm[1]) * invS}
    };
    for (int r = 0; r < 4; ++r) {
        double rn = sqrt(A[r][0] * A[r][0] + A[r][1] * A[r][1] + A[r][2] * A[r][2] + A[r][3] * A[r][3]);
        if (rn > 1e-12) {
            double inv_r = 1.0 / rn;
            for (int c = 0; c < 4; ++c) A[r][c] *= inv_r;
        }
    }
    double M[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double acc = 0.0;
            for (int r = 0; r < 4; ++r) acc += A[r][i] * A[r][j];
            M[i][j] = acc;
        }
    }
    double evals[4], V[4][4];
    dv_jacobi_eigen_4x4(M, evals, V);
    int min_k = 0;
    for (int k = 1; k < 4; ++k) {
        if (evals[k] < evals[min_k]) min_k = k;
    }
    double w_hom = V[3][min_k] * invS;
    if (fabs(w_hom) < 1e-12) return -7;
    double pts[3] = {V[0][min_k] / w_hom, V[1][min_k] / w_hom, V[2][min_k] / w_hom};
    if (!isfinite(pts[0]) || !isfinite(pts[1]) || !isfinite(pts[2]) || pts[2] <= min_depth_mm) return -8;
    double z1 = calib->R[6] * pts[0] + calib->R[7] * pts[1] + calib->R[8] * pts[2] + calib->T_mm[2];
    if (z1 <= min_depth_mm) return -8;

    /* 6-iter 3D reprojection Gauss-Newton refinement in distorted pixel domains */
    const double h = 1e-3;
    for (int it = 0; it < 6; ++it) {
        double p0[2], p1[2];
        if (dv_project_point_cam(calib->K0, calib->dist0, NULL, NULL, pts, p0) != 0) break;
        if (dv_project_point_cam(calib->K1, calib->dist1, calib->R, calib->T_mm, pts, p1) != 0) break;
        double res[4] = {p0[0] - uv0[0], p0[1] - uv0[1], p1[0] - uv1[0], p1[1] - uv1[1]};
        double J[4][3];
        for (int ax = 0; ax < 3; ++ax) {
            double p_plus[3] = {pts[0], pts[1], pts[2]};
            double p_minus[3] = {pts[0], pts[1], pts[2]};
            p_plus[ax] += h;
            p_minus[ax] -= h;
            double a0[2], b0[2], a1[2], b1[2];
            dv_project_point_cam(calib->K0, calib->dist0, NULL, NULL, p_plus, a0);
            dv_project_point_cam(calib->K0, calib->dist0, NULL, NULL, p_minus, b0);
            dv_project_point_cam(calib->K1, calib->dist1, calib->R, calib->T_mm, p_plus, a1);
            dv_project_point_cam(calib->K1, calib->dist1, calib->R, calib->T_mm, p_minus, b1);
            double inv_2h = 0.5 / h;
            J[0][ax] = (a0[0] - b0[0]) * inv_2h;
            J[1][ax] = (a0[1] - b0[1]) * inv_2h;
            J[2][ax] = (a1[0] - b1[0]) * inv_2h;
            J[3][ax] = (a1[1] - b1[1]) * inv_2h;
        }
        double H[9] = {1e-8, 0, 0, 0, 1e-8, 0, 0, 0, 1e-8};
        double rhs[3] = {0, 0, 0};
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 4; ++k) {
                rhs[r] -= J[k][r] * res[k];
                for (int c = 0; c < 3; ++c) H[r * 3 + c] += J[k][r] * J[k][c];
            }
        }
        double step[3];
        if (dv_solve_linear_k(3, H, rhs, step) != 0) break;
        double slen = sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
        double scale = 1.0;
        if (slen > 0.1 * pts[2]) scale = (0.1 * pts[2]) / slen;
        pts[0] += step[0] * scale;
        pts[1] += step[1] * scale;
        pts[2] += step[2] * scale;
        if (slen < 1e-5) break;
    }

    if (pts[2] <= min_depth_mm) return -9;
    z1 = calib->R[6] * pts[0] + calib->R[7] * pts[1] + calib->R[8] * pts[2] + calib->T_mm[2];
    if (z1 <= min_depth_mm) return -9;

    double f0[2], f1[2];
    if (dv_project_point_cam(calib->K0, calib->dist0, NULL, NULL, pts, f0) != 0) return -9;
    if (dv_project_point_cam(calib->K1, calib->dist1, calib->R, calib->T_mm, pts, f1) != 0) return -9;
    double e0 = hypot(f0[0] - uv0[0], f0[1] - uv0[1]);
    double e1 = hypot(f1[0] - uv1[0], f1[1] - uv1[1]);
    if (reproj_err_out) {
        reproj_err_out[0] = e0;
        reproj_err_out[1] = e1;
    }
    if (e0 > max_reproj_px || e1 > max_reproj_px) return -10;

    xyz_out[0] = pts[0];
    xyz_out[1] = pts[1];
    xyz_out[2] = pts[2];
    return 0;
}

void dv_compute_aim_safety(
    const dv_track_output_t *track,
    const float target_cam_mm[3],
    dv_aim_safety_t *out
) {
    if (!track || !target_cam_mm || !out) return;
    double x = (double)target_cam_mm[0];
    double y = (double)target_cam_mm[1];
    double z = (double)target_cam_mm[2];
    out->target_cam_mm[0] = (float)x;
    out->target_cam_mm[1] = (float)y;
    out->target_cam_mm[2] = (float)z;
    /* NIR_facetracking gimbal_aim.py camera_to_world_axes: [x, z, -y] */
    out->world_mm[0] = (float)x;
    out->world_mm[1] = (float)z;
    out->world_mm[2] = (float)(-y);
    double r_horiz = hypot(x, z);
    const double rad2deg = 180.0 / M_PI;
    out->aim_yaw_deg = (r_horiz > 1e-6 || fabs(z) > 1e-6) ? (float)(atan2(x, z) * rad2deg) : 0.0f;
    out->aim_pitch_deg = (r_horiz > 1e-6 || fabs(y) > 1e-6) ? (float)(atan2(-y, r_horiz) * rad2deg) : 0.0f;

    float clr = dv_eye_safety_clearance_mm(track, target_cam_mm);
    out->eye_clearance_mm = clr;
    if (clr < DV_SAFE_STOP_MM) {
        out->safety_code = DV_SAFETY_STOP;
    } else if (clr < DV_SAFE_WARN_MM) {
        out->safety_code = DV_SAFETY_WARN;
    } else {
        out->safety_code = DV_SAFETY_OK;
    }
}
