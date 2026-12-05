#ifndef RV1126B_HEAD_ENROLL_H
#define RV1126B_HEAD_ENROLL_H

#include "rv1126b_head_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DV_BASIS_MAGIC0 'D'
#define DV_BASIS_MAGIC1 'V'
#define DV_BASIS_MAGIC2 'H'
#define DV_BASIS_MAGIC3 'B'
#define DV_BASIS_VERSION 1u
#define DV_BASIS_HEADER_BYTES 64u
#define DV_MAX_SHAPE_MODES 64

typedef struct dv_head_basis {
    uint32_t version;
    uint32_t num_vertices;
    uint32_t num_faces;
    uint32_t num_shape_modes;
    uint32_t j_reg_nnz;
    uint32_t flags;
    uint32_t crc32;
    char name[17];

    float joints_template_mm[DV_NUM_JOINTS][3];
    int32_t kintree_parent[DV_NUM_JOINTS];
    float eye_keepout_spheres_mm[2][4];
    int32_t anchor_vertex_idx[DV_NUM_ANCHORS];

    int32_t *j_reg_joint;
    int32_t *j_reg_vert;
    float *j_reg_weight;

    int32_t mp468_tri_idx[DV_NUM_MP468];
    float mp468_bary[DV_NUM_MP468][3];

    int32_t *faces;       /* num_faces * 3 */
    float *v_template_mm; /* num_vertices * 3 */
    float *shapedirs;     /* num_vertices * 3 * num_shape_modes */
    float *lbs_weights;   /* num_vertices * 5 */
    uint8_t *region_labels;
} dv_head_basis_t;

typedef struct dv_enroll_report {
    uint32_t num_views_used;
    uint32_t num_shape_modes_used;
    uint32_t outer_iters_run;
    double enroll_time_ms;
    double anchor_fit_rmse_mm;
    double surface_fit_rmse_mm;
    uint32_t profile_bytes;
    uint32_t profile_crc32;
    float beta[DV_MAX_SHAPE_MODES];
} dv_enroll_report_t;

int dv_head_basis_load(const char *path, dv_head_basis_t *out);
void dv_head_basis_free(dv_head_basis_t *basis);

int dv_head_profile_save_bin(
    const dv_head_profile_t *prof,
    const char *path,
    uint32_t *bytes_out,
    uint32_t *crc_out
);

int dv_enroll_multiview(
    const dv_head_basis_t *basis,
    const dv_track_input_t *views,
    int n_views,
    const char *subject_id,
    const char *out_profile_path,
    dv_enroll_report_t *report
);

#ifdef __cplusplus
}
#endif

#endif /* RV1126B_HEAD_ENROLL_H */
