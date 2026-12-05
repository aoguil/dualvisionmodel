#ifndef RV1126B_STEREO_MATH_H
#define RV1126B_STEREO_MATH_H

#include "rv1126b_head_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DV_CALIB_MAGIC0 'D'
#define DV_CALIB_MAGIC1 'V'
#define DV_CALIB_MAGIC2 'S'
#define DV_CALIB_MAGIC3 'C'
#define DV_CALIB_VERSION 1u
#define DV_CALIB_HEADER_BYTES 28u
#define DV_CALIB_PAYLOAD_BYTES (49u * 8u)

#define DV_SAFE_STOP_MM 10.0f
#define DV_SAFE_WARN_MM 30.0f

enum dv_safety_level {
    DV_SAFETY_OK = 0,
    DV_SAFETY_WARN = 1,
    DV_SAFETY_STOP = 2
};

typedef struct dv_stereo_calib {
    uint32_t w0, h0;
    uint32_t w1, h1;
    uint32_t crc32;
    double K0[9];
    double dist0[5];
    double K1[9];
    double dist1[5];
    double R[9];
    double T_mm[3];
    double F[9];
} dv_stereo_calib_t;

typedef struct dv_aim_safety {
    float target_cam_mm[3];
    float world_mm[3]; /* [x, z, -y] matching NIR_facetracking gimbal_aim.py */
    float aim_yaw_deg;
    float aim_pitch_deg;
    float eye_clearance_mm;
    int32_t safety_code; /* dv_safety_level */
} dv_aim_safety_t;

int dv_stereo_calib_load(const char *path, dv_stereo_calib_t *out);

void dv_undistort_pixel(
    const double K[9],
    const double dist[5],
    double u_px,
    double v_px,
    double *xn_out,
    double *yn_out
);

int dv_project_point_cam(
    const double K[9],
    const double dist[5],
    const double R[9],
    const double T[3],
    const double xyz_cam0[3],
    double uv_out[2]
);

double dv_sampson_error_px(
    const double F[9],
    double u0_undist_px,
    double v0_undist_px,
    double u1_undist_px,
    double v1_undist_px
);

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
);

void dv_compute_aim_safety(
    const dv_track_output_t *track,
    const float target_cam_mm[3],
    dv_aim_safety_t *out
);

const char *dv_safety_name(int32_t safety_code);

#ifdef __cplusplus
}
#endif

#endif /* RV1126B_STEREO_MATH_H */
