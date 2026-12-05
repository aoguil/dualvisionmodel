#ifndef RV1126B_HEAD_RUNTIME_H
#define RV1126B_HEAD_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DV_PROFILE_MAGIC0 'D'
#define DV_PROFILE_MAGIC1 'V'
#define DV_PROFILE_MAGIC2 'H'
#define DV_PROFILE_MAGIC3 'P'
#define DV_PROFILE_VERSION 1u
#define DV_PROFILE_HEADER_BYTES 64u

#define DV_OBS_MAGIC0 'D'
#define DV_OBS_MAGIC1 'V'
#define DV_OBS_MAGIC2 'O'
#define DV_OBS_MAGIC3 'B'
#define DV_OBS_VERSION 1u

#define DV_NUM_JOINTS 5
#define DV_NUM_ANCHORS 21
#define DV_NUM_MP468 468
#define DV_SKULL_GRID_DIM 16

enum dv_anchor_id {
    DV_ANC_NOSE_TIP = 0,
    DV_ANC_LEFT_EYE_OUTER = 1,
    DV_ANC_RIGHT_EYE_OUTER = 2,
    DV_ANC_LEFT_EYE_INNER = 3,
    DV_ANC_RIGHT_EYE_INNER = 4,
    DV_ANC_CHIN_MENTON = 5,
    DV_ANC_MOUTH_LEFT = 6,
    DV_ANC_MOUTH_RIGHT = 7,
    DV_ANC_LEFT_GONION = 8,
    DV_ANC_RIGHT_GONION = 9,
    DV_ANC_LEFT_EAR_HELIX = 10,
    DV_ANC_RIGHT_EAR_HELIX = 11,
    DV_ANC_LEFT_EAR_TRAGUS = 12,
    DV_ANC_RIGHT_EAR_TRAGUS = 13,
    DV_ANC_FOREHEAD_CENTER = 14,
    DV_ANC_CROWN = 15,
    DV_ANC_OCCIPUT = 16,
    DV_ANC_NECK_FRONT = 17,
    DV_ANC_NECK_LEFT = 18,
    DV_ANC_NECK_RIGHT = 19,
    DV_ANC_NECK_BACK = 20
};

enum dv_track_regime {
    DV_REGIME_FRONTAL = 0,
    DV_REGIME_PROFILE_LEFT = 1,
    DV_REGIME_PROFILE_RIGHT = 2
};

typedef struct dv_head_profile {
    uint32_t version;
    uint32_t num_vertices;
    uint32_t flags;
    uint32_t crc32;
    char subject_id[33];

    float joints_mm[DV_NUM_JOINTS][3];
    int32_t kintree_parent[DV_NUM_JOINTS];
    float eye_keepout_spheres_mm[2][4];
    int32_t anchor_vertex_idx[DV_NUM_ANCHORS];
    float canonical_mm_468[DV_NUM_MP468][3];

    float *v_personalized_mm;   /* num_vertices * 3 */
    float *vertex_normals_mm;   /* num_vertices * 3 */
    float *lbs_weights;         /* num_vertices * 5 */
    uint8_t *region_labels;     /* num_vertices */

    int32_t *skull_indices;
    int32_t n_skull;
    int32_t *neck_indices;
    int32_t n_neck;

    /* Uniform 3D spatial grid over skull_indices for fast exact ICP nearest-neighbor lookup */
    int32_t *skull_grid_offsets; /* DV_SKULL_GRID_DIM^3 + 1 */
    int32_t *skull_grid_items;   /* n_skull (global vertex indices) */
    float skull_grid_min[3];
    float skull_grid_cell_mm;
    uint8_t borrow_mesh_arrays;
} dv_head_profile_t;

typedef struct dv_track_input {
    const float *mp468_xyz_mm;    /* [468][3] or NULL */
    const uint8_t *mp468_valid;   /* [468] or NULL */
    const float *anchor_xyz_mm;   /* [21][3] or NULL */
    const float *anchor_conf;     /* [21] or NULL (<= 0 disables anchor) */
    const float *skull_surface_mm;/* [n_skull_surf][3] or NULL */
    int32_t n_skull_surf;
    const float *neck_surface_mm; /* [n_neck_surf][3] or NULL */
    int32_t n_neck_surf;
} dv_track_input_t;

typedef struct dv_track_output {
    float R[9];                       /* row-major cam0 <- head */
    float t_mm[3];
    float neck_rotvec[3];
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float oblique_deg;
    float off_axis_deg;
    float bearing_deg;
    int32_t regime;                   /* dv_track_regime */
    float eye_keepout_cam_mm[2][4];   /* [cx, cy, cz, radius_mm] */
    float anchors_cam_mm[DV_NUM_ANCHORS][3];
    double latency_ms;
} dv_track_output_t;

const char *dv_anchor_name(int idx);
uint32_t dv_crc32(const void *data, size_t len);
double dv_now_ms(void);
void dv_rodrigues3_d(const double rv[3], double R[9]);
void dv_jacobi_eigen_4x4(double A[4][4], double evals[4], double V[4][4]);
int dv_solve_linear_k(int n, const double *A_flat, const double *rhs, double *x);

int dv_head_profile_init_from_memory(dv_head_profile_t *prof);
int dv_head_profile_load(const char *path, dv_head_profile_t *out);
void dv_head_profile_free(dv_head_profile_t *prof);

int dv_eval_5joint_lbs_subset(
    const dv_head_profile_t *prof,
    const int32_t *indices,
    int32_t count,
    const float neck_rotvec[3],
    const float jaw_rotvec[3],
    float *v_head_out_mm,
    float joints_head_out_mm[DV_NUM_JOINTS][3]
);

int dv_weighted_rigid(
    const float *src,
    const float *dst,
    const double *weights,
    int n,
    double R_out[9],
    double t_out[3]
);

int dv_track_stereo(
    const dv_head_profile_t *prof,
    const dv_track_input_t *in,
    dv_track_output_t *out
);

float dv_eye_safety_clearance_mm(
    const dv_track_output_t *out,
    const float target_cam_mm[3]
);

#ifdef __cplusplus
}
#endif

#endif /* RV1126B_HEAD_RUNTIME_H */
