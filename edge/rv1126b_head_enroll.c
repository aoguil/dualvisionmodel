#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include "rv1126b_head_enroll.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t read_u32_le_e(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le_e(const uint8_t *p) {
    return (int32_t)read_u32_le_e(p);
}

static float read_f32_le_e(const uint8_t *p) {
    uint32_t u = read_u32_le_e(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_i32_le(uint8_t *p, int32_t v) {
    write_u32_le(p, (uint32_t)v);
}

static void write_f32_le(uint8_t *p, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    write_u32_le(p, u);
}

int dv_head_basis_load(const char *path, dv_head_basis_t *out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -3; }
    long fsize_l = ftell(fp);
    if (fsize_l < (long)DV_BASIS_HEADER_BYTES || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -3;
    }
    size_t fsize = (size_t)fsize_l;
    uint8_t *raw = (uint8_t *)malloc(fsize);
    if (!raw || fread(raw, 1, fsize, fp) != fsize) {
        free(raw);
        fclose(fp);
        return -4;
    }
    fclose(fp);

    if (raw[0] != DV_BASIS_MAGIC0 || raw[1] != DV_BASIS_MAGIC1 ||
        raw[2] != DV_BASIS_MAGIC2 || raw[3] != DV_BASIS_MAGIC3) {
        free(raw);
        return -5;
    }
    uint32_t version = read_u32_le_e(raw + 4);
    uint32_t n_verts = read_u32_le_e(raw + 8);
    uint32_t n_faces = read_u32_le_e(raw + 12);
    uint32_t n_modes = read_u32_le_e(raw + 16);
    uint32_t n_joints = read_u32_le_e(raw + 20);
    uint32_t n_anchors = read_u32_le_e(raw + 24);
    uint32_t n_mp468 = read_u32_le_e(raw + 28);
    uint32_t nnz = read_u32_le_e(raw + 32);
    uint32_t flags = read_u32_le_e(raw + 36);
    uint32_t crc_expected = read_u32_le_e(raw + 40);
    if (version != DV_BASIS_VERSION || n_verts == 0 || n_faces == 0 || n_modes == 0 ||
        n_modes > DV_MAX_SHAPE_MODES || n_joints != DV_NUM_JOINTS ||
        n_anchors != DV_NUM_ANCHORS || n_mp468 != DV_NUM_MP468) {
        free(raw);
        return -6;
    }
    size_t expected_payload = (size_t)(
        DV_NUM_JOINTS * 3 * 4 +
        DV_NUM_JOINTS * 4 +
        2 * 4 * 4 +
        DV_NUM_ANCHORS * 4 +
        (size_t)nnz * 12 +
        DV_NUM_MP468 * 4 +
        DV_NUM_MP468 * 3 * 4 +
        (size_t)n_faces * 3 * 4 +
        (size_t)n_verts * 3 * 4 +
        (size_t)n_verts * 3 * (size_t)n_modes * 4 +
        (size_t)n_verts * DV_NUM_JOINTS * 4 +
        (size_t)n_verts
    );
    if (fsize != DV_BASIS_HEADER_BYTES + expected_payload) {
        free(raw);
        return -7;
    }
    const uint8_t *payload = raw + DV_BASIS_HEADER_BYTES;
    uint32_t crc_actual = dv_crc32(payload, expected_payload);
    if (crc_actual != crc_expected) {
        free(raw);
        return -8;
    }

    out->version = version;
    out->num_vertices = n_verts;
    out->num_faces = n_faces;
    out->num_shape_modes = n_modes;
    out->j_reg_nnz = nnz;
    out->flags = flags;
    out->crc32 = crc_actual;
    memcpy(out->name, raw + 48, 16);
    out->name[16] = '\0';

    size_t off = 0;
    for (int j = 0; j < DV_NUM_JOINTS; ++j)
        for (int c = 0; c < 3; ++c) { out->joints_template_mm[j][c] = read_f32_le_e(payload + off); off += 4; }
    for (int j = 0; j < DV_NUM_JOINTS; ++j) { out->kintree_parent[j] = read_i32_le_e(payload + off); off += 4; }
    for (int e = 0; e < 2; ++e)
        for (int c = 0; c < 4; ++c) { out->eye_keepout_spheres_mm[e][c] = read_f32_le_e(payload + off); off += 4; }
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) { out->anchor_vertex_idx[a] = read_i32_le_e(payload + off); off += 4; }

    if (nnz > 0) {
        out->j_reg_joint = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
        out->j_reg_vert = (int32_t *)malloc((size_t)nnz * sizeof(int32_t));
        out->j_reg_weight = (float *)malloc((size_t)nnz * sizeof(float));
        if (!out->j_reg_joint || !out->j_reg_vert || !out->j_reg_weight) {
            free(raw); dv_head_basis_free(out); return -9;
        }
        for (uint32_t i = 0; i < nnz; ++i) { out->j_reg_joint[i] = read_i32_le_e(payload + off); off += 4; }
        for (uint32_t i = 0; i < nnz; ++i) { out->j_reg_vert[i] = read_i32_le_e(payload + off); off += 4; }
        for (uint32_t i = 0; i < nnz; ++i) { out->j_reg_weight[i] = read_f32_le_e(payload + off); off += 4; }
    }
    for (int m = 0; m < DV_NUM_MP468; ++m) { out->mp468_tri_idx[m] = read_i32_le_e(payload + off); off += 4; }
    for (int m = 0; m < DV_NUM_MP468; ++m)
        for (int c = 0; c < 3; ++c) { out->mp468_bary[m][c] = read_f32_le_e(payload + off); off += 4; }

    out->faces = (int32_t *)malloc((size_t)n_faces * 3 * sizeof(int32_t));
    out->v_template_mm = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    out->shapedirs = (float *)malloc((size_t)n_verts * 3 * (size_t)n_modes * sizeof(float));
    out->lbs_weights = (float *)malloc((size_t)n_verts * DV_NUM_JOINTS * sizeof(float));
    out->region_labels = (uint8_t *)malloc((size_t)n_verts);
    if (!out->faces || !out->v_template_mm || !out->shapedirs || !out->lbs_weights || !out->region_labels) {
        free(raw); dv_head_basis_free(out); return -10;
    }
    for (uint32_t i = 0; i < n_faces * 3; ++i) { out->faces[i] = read_i32_le_e(payload + off); off += 4; }
    for (uint32_t i = 0; i < n_verts * 3; ++i) { out->v_template_mm[i] = read_f32_le_e(payload + off); off += 4; }
    for (size_t i = 0; i < (size_t)n_verts * 3 * (size_t)n_modes; ++i) {
        out->shapedirs[i] = read_f32_le_e(payload + off);
        off += 4;
    }
    for (uint32_t i = 0; i < n_verts * DV_NUM_JOINTS; ++i) { out->lbs_weights[i] = read_f32_le_e(payload + off); off += 4; }
    memcpy(out->region_labels, payload + off, n_verts);
    free(raw);
    return 0;
}

void dv_head_basis_free(dv_head_basis_t *basis) {
    if (!basis) return;
    free(basis->j_reg_joint);
    free(basis->j_reg_vert);
    free(basis->j_reg_weight);
    free(basis->faces);
    free(basis->v_template_mm);
    free(basis->shapedirs);
    free(basis->lbs_weights);
    free(basis->region_labels);
    memset(basis, 0, sizeof(*basis));
}

int dv_head_profile_save_bin(
    const dv_head_profile_t *prof,
    const char *path,
    uint32_t *bytes_out,
    uint32_t *crc_out
) {
    if (!prof || !path || prof->num_vertices == 0) return -1;
    uint32_t V = prof->num_vertices;
    size_t payload_bytes = (size_t)(
        DV_NUM_JOINTS * 3 * 4 +
        DV_NUM_JOINTS * 4 +
        2 * 4 * 4 +
        DV_NUM_ANCHORS * 4 +
        DV_NUM_MP468 * 3 * 4 +
        (size_t)V * (3 * 4 + 3 * 4 + DV_NUM_JOINTS * 4 + 1)
    );
    size_t total = DV_PROFILE_HEADER_BYTES + payload_bytes;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -2;

    uint8_t *payload = buf + DV_PROFILE_HEADER_BYTES;
    size_t off = 0;
    for (int j = 0; j < DV_NUM_JOINTS; ++j)
        for (int c = 0; c < 3; ++c) { write_f32_le(payload + off, prof->joints_mm[j][c]); off += 4; }
    for (int j = 0; j < DV_NUM_JOINTS; ++j) { write_i32_le(payload + off, prof->kintree_parent[j]); off += 4; }
    for (int e = 0; e < 2; ++e)
        for (int c = 0; c < 4; ++c) { write_f32_le(payload + off, prof->eye_keepout_spheres_mm[e][c]); off += 4; }
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) { write_i32_le(payload + off, prof->anchor_vertex_idx[a]); off += 4; }
    for (int m = 0; m < DV_NUM_MP468; ++m)
        for (int c = 0; c < 3; ++c) { write_f32_le(payload + off, prof->canonical_mm_468[m][c]); off += 4; }
    for (uint32_t i = 0; i < V * 3; ++i) { write_f32_le(payload + off, prof->v_personalized_mm[i]); off += 4; }
    for (uint32_t i = 0; i < V * 3; ++i) { write_f32_le(payload + off, prof->vertex_normals_mm[i]); off += 4; }
    for (uint32_t i = 0; i < V * DV_NUM_JOINTS; ++i) { write_f32_le(payload + off, prof->lbs_weights[i]); off += 4; }
    memcpy(payload + off, prof->region_labels, V);

    uint32_t crc = dv_crc32(payload, payload_bytes);
    buf[0] = DV_PROFILE_MAGIC0; buf[1] = DV_PROFILE_MAGIC1; buf[2] = DV_PROFILE_MAGIC2; buf[3] = DV_PROFILE_MAGIC3;
    write_u32_le(buf + 4, DV_PROFILE_VERSION);
    write_u32_le(buf + 8, V);
    write_u32_le(buf + 12, DV_NUM_JOINTS);
    write_u32_le(buf + 16, DV_NUM_ANCHORS);
    write_u32_le(buf + 20, DV_NUM_MP468);
    write_u32_le(buf + 24, prof->flags);
    write_u32_le(buf + 28, crc);
    memset(buf + 32, 0, 32);
    size_t slen = strlen(prof->subject_id);
    if (slen > 32) slen = 32;
    memcpy(buf + 32, prof->subject_id, slen);

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -3; }
    size_t written = fwrite(buf, 1, total, fp);
    fclose(fp);
    free(buf);
    if (written != total) return -4;
    if (bytes_out) *bytes_out = (uint32_t)total;
    if (crc_out) *crc_out = crc;
    return 0;
}

static void compute_normals_f(const float *verts, const int32_t *faces, uint32_t F, uint32_t V, float *normals_out) {
    memset(normals_out, 0, (size_t)V * 3 * sizeof(float));
    for (uint32_t f = 0; f < F; ++f) {
        int32_t i0 = faces[3 * f + 0], i1 = faces[3 * f + 1], i2 = faces[3 * f + 2];
        const float *p0 = &verts[3 * i0], *p1 = &verts[3 * i1], *p2 = &verts[3 * i2];
        float e0x = p1[0] - p0[0], e0y = p1[1] - p0[1], e0z = p1[2] - p0[2];
        float e1x = p2[0] - p0[0], e1y = p2[1] - p0[1], e1z = p2[2] - p0[2];
        float nx = e0y * e1z - e0z * e1y;
        float ny = e0z * e1x - e0x * e1z;
        float nz = e0x * e1y - e0y * e1x;
        normals_out[3 * i0 + 0] += nx; normals_out[3 * i0 + 1] += ny; normals_out[3 * i0 + 2] += nz;
        normals_out[3 * i1 + 0] += nx; normals_out[3 * i1 + 1] += ny; normals_out[3 * i1 + 2] += nz;
        normals_out[3 * i2 + 0] += nx; normals_out[3 * i2 + 1] += ny; normals_out[3 * i2 + 2] += nz;
    }
    for (uint32_t v = 0; v < V; ++v) {
        float *n = &normals_out[3 * v];
        float norm = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (norm > 1e-8f) {
            float inv = 1.0f / norm;
            n[0] *= inv; n[1] *= inv; n[2] *= inv;
        }
    }
}

static void eval_shaped_profile(
    const dv_head_basis_t *basis,
    const float *beta,
    uint32_t K,
    const char *subject_id,
    float *v_shaped,
    float *v_norms,
    dv_head_profile_t *prof_out
) {
    uint32_t V = basis->num_vertices;
    uint32_t M = basis->num_shape_modes;
    for (uint32_t v = 0; v < V; ++v) {
        for (int c = 0; c < 3; ++c) {
            float acc = basis->v_template_mm[3 * v + c];
            const float *srow = &basis->shapedirs[((size_t)v * 3 + (size_t)c) * M];
            for (uint32_t k = 0; k < K; ++k) acc += srow[k] * beta[k];
            v_shaped[3 * v + c] = acc;
        }
    }

    float joints[DV_NUM_JOINTS][3];
    if (basis->j_reg_nnz > 0) {
        memset(joints, 0, sizeof(joints));
        for (uint32_t i = 0; i < basis->j_reg_nnz; ++i) {
            int32_t j = basis->j_reg_joint[i], v = basis->j_reg_vert[i];
            float w = basis->j_reg_weight[i];
            if (j >= 0 && j < DV_NUM_JOINTS && v >= 0 && (uint32_t)v < V) {
                joints[j][0] += w * v_shaped[3 * v + 0];
                joints[j][1] += w * v_shaped[3 * v + 1];
                joints[j][2] += w * v_shaped[3 * v + 2];
            }
        }
    } else {
        memcpy(joints, basis->joints_template_mm, sizeof(joints));
    }

    int32_t nose_idx = basis->anchor_vertex_idx[DV_ANC_NOSE_TIP];
    if (nose_idx >= 0 && (uint32_t)nose_idx < V) {
        float sx = v_shaped[3 * nose_idx + 0], sy = v_shaped[3 * nose_idx + 1], sz = v_shaped[3 * nose_idx + 2];
        for (uint32_t v = 0; v < V; ++v) {
            v_shaped[3 * v + 0] -= sx; v_shaped[3 * v + 1] -= sy; v_shaped[3 * v + 2] -= sz;
        }
        for (int j = 0; j < DV_NUM_JOINTS; ++j) {
            joints[j][0] -= sx; joints[j][1] -= sy; joints[j][2] -= sz;
        }
    }

    compute_normals_f(v_shaped, basis->faces, basis->num_faces, V, v_norms);

    memset(prof_out, 0, sizeof(*prof_out));
    prof_out->version = DV_PROFILE_VERSION;
    prof_out->num_vertices = V;
    prof_out->borrow_mesh_arrays = 1;
    if (subject_id) {
        snprintf(prof_out->subject_id, sizeof(prof_out->subject_id), "%s", subject_id);
    }
    memcpy(prof_out->joints_mm, joints, sizeof(joints));
    memcpy(prof_out->kintree_parent, basis->kintree_parent, sizeof(prof_out->kintree_parent));
    memcpy(prof_out->eye_keepout_spheres_mm, basis->eye_keepout_spheres_mm, sizeof(prof_out->eye_keepout_spheres_mm));
    prof_out->eye_keepout_spheres_mm[0][0] = joints[3][0];
    prof_out->eye_keepout_spheres_mm[0][1] = joints[3][1];
    prof_out->eye_keepout_spheres_mm[0][2] = joints[3][2];
    prof_out->eye_keepout_spheres_mm[1][0] = joints[4][0];
    prof_out->eye_keepout_spheres_mm[1][1] = joints[4][1];
    prof_out->eye_keepout_spheres_mm[1][2] = joints[4][2];
    memcpy(prof_out->anchor_vertex_idx, basis->anchor_vertex_idx, sizeof(prof_out->anchor_vertex_idx));

    /* Extract nose-tip-centered 468 landmarks */
    for (int m = 0; m < DV_NUM_MP468; ++m) {
        int32_t t_idx = basis->mp468_tri_idx[m];
        if (t_idx < 0 || (uint32_t)t_idx >= basis->num_faces) {
            prof_out->canonical_mm_468[m][0] = 0.0f;
            prof_out->canonical_mm_468[m][1] = 0.0f;
            prof_out->canonical_mm_468[m][2] = 0.0f;
            continue;
        }
        int32_t i0 = basis->faces[3 * t_idx + 0], i1 = basis->faces[3 * t_idx + 1], i2 = basis->faces[3 * t_idx + 2];
        float b0 = basis->mp468_bary[m][0], b1 = basis->mp468_bary[m][1], b2 = basis->mp468_bary[m][2];
        for (int c = 0; c < 3; ++c) {
            prof_out->canonical_mm_468[m][c] = b0 * v_shaped[3 * i0 + c] + b1 * v_shaped[3 * i1 + c] + b2 * v_shaped[3 * i2 + c];
        }
    }
    float n468x = prof_out->canonical_mm_468[1][0];
    float n468y = prof_out->canonical_mm_468[1][1];
    float n468z = prof_out->canonical_mm_468[1][2];
    for (int m = 0; m < DV_NUM_MP468; ++m) {
        prof_out->canonical_mm_468[m][0] -= n468x;
        prof_out->canonical_mm_468[m][1] -= n468y;
        prof_out->canonical_mm_468[m][2] -= n468z;
    }

    prof_out->v_personalized_mm = v_shaped;
    prof_out->vertex_normals_mm = v_norms;
    prof_out->lbs_weights = basis->lbs_weights;
    prof_out->region_labels = basis->region_labels;
    dv_head_profile_init_from_memory(prof_out);
}

static int32_t query_grid_nn_pts(
    const float *verts,
    const int32_t *offsets,
    const int32_t *items,
    int dim,
    const float gmin[3],
    float inv_cell,
    const double q[3],
    float max_dist_mm
) {
    float qx = (float)q[0], qy = (float)q[1], qz = (float)q[2];
    int ix0 = (int)floorf((qx - gmin[0]) * inv_cell);
    int iy0 = (int)floorf((qy - gmin[1]) * inv_cell);
    int iz0 = (int)floorf((qz - gmin[2]) * inv_cell);
    int x_lo = (ix0 - 1 < 0) ? 0 : ix0 - 1, x_hi = (ix0 + 1 >= dim) ? dim - 1 : ix0 + 1;
    int y_lo = (iy0 - 1 < 0) ? 0 : iy0 - 1, y_hi = (iy0 + 1 >= dim) ? dim - 1 : iy0 + 1;
    int z_lo = (iz0 - 1 < 0) ? 0 : iz0 - 1, z_hi = (iz0 + 1 >= dim) ? dim - 1 : iz0 + 1;
    float best_d2 = max_dist_mm * max_dist_mm;
    int32_t best_v = -1;
    for (int ix = x_lo; ix <= x_hi; ++ix) {
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            for (int iz = z_lo; iz <= z_hi; ++iz) {
                int cid = (ix * dim + iy) * dim + iz;
                for (int32_t p = offsets[cid]; p < offsets[cid + 1]; ++p) {
                    int32_t v = items[p];
                    const float *vp = &verts[3 * v];
                    float dx = vp[0] - qx, dy = vp[1] - qy, dz = vp[2] - qz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= best_d2) { best_d2 = d2; best_v = v; }
                }
            }
        }
    }
    return best_v;
}

int dv_enroll_multiview(
    const dv_head_basis_t *basis,
    const dv_track_input_t *views,
    int n_views,
    const char *subject_id,
    const char *out_profile_path,
    dv_enroll_report_t *report
) {
    if (!basis || !views || n_views <= 0 || !out_profile_path || !report) return -1;
    double t0 = dv_now_ms();
    memset(report, 0, sizeof(*report));

    uint32_t V = basis->num_vertices;
    uint32_t F = basis->num_faces;
    uint32_t M = basis->num_shape_modes;
    uint32_t K = (M > 24u) ? 24u : M;

    int32_t nose_idx = basis->anchor_vertex_idx[DV_ANC_NOSE_TIP];
    if (nose_idx < 0 || (uint32_t)nose_idx >= V) nose_idx = 0;

    float *S_full = (float *)malloc((size_t)V * 3 * (size_t)K * sizeof(float));
    float *S_mp468 = (float *)calloc((size_t)DV_NUM_MP468 * 3 * (size_t)K, sizeof(float));
    float *v_shaped = (float *)malloc((size_t)V * 3 * sizeof(float));
    float *v_norms = (float *)malloc((size_t)V * 3 * sizeof(float));
    float *v_head_k = (float *)malloc((size_t)V * 3 * sizeof(float));
    float *v_norms_k = (float *)malloc((size_t)V * 3 * sizeof(float));
    if (!S_full || !S_mp468 || !v_shaped || !v_norms || !v_head_k || !v_norms_k) {
        free(S_full); free(S_mp468); free(v_shaped); free(v_norms); free(v_head_k); free(v_norms_k);
        return -2;
    }

    for (uint32_t v = 0; v < V; ++v) {
        for (int c = 0; c < 3; ++c) {
            const float *sv = &basis->shapedirs[((size_t)v * 3 + (size_t)c) * M];
            const float *sn = &basis->shapedirs[((size_t)nose_idx * 3 + (size_t)c) * M];
            float *dst = &S_full[((size_t)v * 3 + (size_t)c) * K];
            for (uint32_t k = 0; k < K; ++k) dst[k] = sv[k] - sn[k];
        }
    }
    for (int m = 0; m < DV_NUM_MP468; ++m) {
        int32_t tid = basis->mp468_tri_idx[m];
        if (tid < 0 || (uint32_t)tid >= F) continue;
        int32_t i0 = basis->faces[3 * tid + 0], i1 = basis->faces[3 * tid + 1], i2 = basis->faces[3 * tid + 2];
        float b0 = basis->mp468_bary[m][0], b1 = basis->mp468_bary[m][1], b2 = basis->mp468_bary[m][2];
        for (int c = 0; c < 3; ++c) {
            const float *s0 = &S_full[((size_t)i0 * 3 + (size_t)c) * K];
            const float *s1 = &S_full[((size_t)i1 * 3 + (size_t)c) * K];
            const float *s2 = &S_full[((size_t)i2 * 3 + (size_t)c) * K];
            float *d = &S_mp468[((size_t)m * 3 + (size_t)c) * K];
            for (uint32_t k = 0; k < K; ++k) d[k] = b0 * s0[k] + b1 * s1[k] + b2 * s2[k];
        }
    }

    float beta[DV_MAX_SHAPE_MODES];
    memset(beta, 0, sizeof(beta));
    double H[DV_MAX_SHAPE_MODES * DV_MAX_SHAPE_MODES];
    double rhs[DV_MAX_SHAPE_MODES];
    double delta_beta[DV_MAX_SHAPE_MODES];

    dv_head_profile_t prof;
    memset(&prof, 0, sizeof(prof));

    const double reg_lambda = 0.15;
    uint32_t iters_run = 0;
    const uint32_t outer_iters = 7;

    for (uint32_t it = 0; it < outer_iters; ++it) {
        eval_shaped_profile(basis, beta, K, subject_id, v_shaped, v_norms, &prof);

        memset(H, 0, (size_t)K * (size_t)K * sizeof(double));
        for (uint32_t k = 0; k < K; ++k) {
            H[(size_t)k * K + k] = reg_lambda;
            rhs[k] = -reg_lambda * (double)beta[k];
        }

        for (int kv = 0; kv < n_views; ++kv) {
            dv_track_output_t tr;
            if (dv_track_stereo(&prof, &views[kv], &tr) != 0) continue;

            double R[9], t[3], R_neck[9];
            for (int i = 0; i < 9; ++i) R[i] = (double)tr.R[i];
            for (int i = 0; i < 3; ++i) t[i] = (double)tr.t_mm[i];
            double nrv[3] = {(double)tr.neck_rotvec[0], (double)tr.neck_rotvec[1], (double)tr.neck_rotvec[2]};
            dv_rodrigues3_d(nrv, R_neck);

            dv_eval_5joint_lbs_subset(&prof, NULL, (int32_t)V, tr.neck_rotvec, NULL, v_head_k, NULL);
            compute_normals_f(v_head_k, basis->faces, F, V, v_norms_k);

            /* 1. Frontal/semi-profile 468 landmark residuals */
            if (views[kv].mp468_xyz_mm && views[kv].mp468_valid) {
                for (int m = 0; m < DV_NUM_MP468; ++m) {
                    if (!views[kv].mp468_valid[m]) continue;
                    double dx = (double)views[kv].mp468_xyz_mm[3 * m + 0] - t[0];
                    double dy = (double)views[kv].mp468_xyz_mm[3 * m + 1] - t[1];
                    double dz = (double)views[kv].mp468_xyz_mm[3 * m + 2] - t[2];
                    double obs_h[3] = {
                        R[0] * dx + R[3] * dy + R[6] * dz,
                        R[1] * dx + R[4] * dy + R[7] * dz,
                        R[2] * dx + R[5] * dy + R[8] * dz
                    };
                    double res[3] = {
                        obs_h[0] - (double)prof.canonical_mm_468[m][0],
                        obs_h[1] - (double)prof.canonical_mm_468[m][1],
                        obs_h[2] - (double)prof.canonical_mm_468[m][2]
                    };
                    double err = sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
                    double hub = (err > 5.0) ? (5.0 / err) : 1.0;
                    double w = 0.95 * 0.25 * hub;
                    for (int c = 0; c < 3; ++c) {
                        const float *jrow = &S_mp468[((size_t)m * 3 + (size_t)c) * K];
                        double wr = w * res[c];
                        for (uint32_t r = 0; r < K; ++r) {
                            double jr = (double)jrow[r];
                            double wjr = w * jr;
                            rhs[r] += jr * wr;
                            for (uint32_t col = r; col < K; ++col) H[(size_t)r * K + col] += wjr * (double)jrow[col];
                        }
                    }
                }
            }

            /* 2. Profile / ear / jaw / neck anchor residuals */
            if (views[kv].anchor_xyz_mm && views[kv].anchor_conf) {
                for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
                    float cf = views[kv].anchor_conf[a];
                    int32_t v_idx = basis->anchor_vertex_idx[a];
                    if (cf <= 0.0f || v_idx < 0 || (uint32_t)v_idx >= V) continue;
                    double dx = (double)views[kv].anchor_xyz_mm[3 * a + 0] - t[0];
                    double dy = (double)views[kv].anchor_xyz_mm[3 * a + 1] - t[1];
                    double dz = (double)views[kv].anchor_xyz_mm[3 * a + 2] - t[2];
                    double obs_a[3] = {
                        R[0] * dx + R[3] * dy + R[6] * dz,
                        R[1] * dx + R[4] * dy + R[7] * dz,
                        R[2] * dx + R[5] * dy + R[8] * dz
                    };
                    double res[3] = {
                        obs_a[0] - (double)v_head_k[3 * v_idx + 0],
                        obs_a[1] - (double)v_head_k[3 * v_idx + 1],
                        obs_a[2] - (double)v_head_k[3 * v_idx + 2]
                    };
                    double err = sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
                    double hub = (err > 6.0) ? (6.0 / err) : 1.0;
                    double w = (double)cf * 4.5 * hub;
                    float w0 = basis->lbs_weights[(size_t)v_idx * DV_NUM_JOINTS + 0];

                    double Ja[3][DV_MAX_SHAPE_MODES];
                    const float *sx = &S_full[((size_t)v_idx * 3 + 0) * K];
                    const float *sy = &S_full[((size_t)v_idx * 3 + 1) * K];
                    const float *sz = &S_full[((size_t)v_idx * 3 + 2) * K];
                    if (w0 < 0.1f) {
                        for (uint32_t k = 0; k < K; ++k) { Ja[0][k] = sx[k]; Ja[1][k] = sy[k]; Ja[2][k] = sz[k]; }
                    } else {
                        for (uint32_t k = 0; k < K; ++k) {
                            double rx0 = R_neck[0] * sx[k] + R_neck[3] * sy[k] + R_neck[6] * sz[k];
                            double rx1 = R_neck[1] * sx[k] + R_neck[4] * sy[k] + R_neck[7] * sz[k];
                            double rx2 = R_neck[2] * sx[k] + R_neck[5] * sy[k] + R_neck[8] * sz[k];
                            Ja[0][k] = (double)w0 * rx0 + (1.0 - (double)w0) * sx[k];
                            Ja[1][k] = (double)w0 * rx1 + (1.0 - (double)w0) * sy[k];
                            Ja[2][k] = (double)w0 * rx2 + (1.0 - (double)w0) * sz[k];
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        for (uint32_t r = 0; r < K; ++r) {
                            rhs[r] += w * Ja[c][r] * res[c];
                            double wjr = w * Ja[c][r];
                            for (uint32_t col = r; col < K; ++col) H[(size_t)r * K + col] += wjr * Ja[c][col];
                        }
                    }
                }
            }

            /* 3a. Skull surface point-to-plane residuals (via prof.skull_grid) */
            if (views[kv].skull_surface_mm && views[kv].n_skull_surf >= 16) {
                int32_t stride = views[kv].n_skull_surf / 900;
                if (stride < 1) stride = 1;
                float inv_cell = 1.0f / prof.skull_grid_cell_mm;
                for (int32_t s = 0, used = 0; s < views[kv].n_skull_surf && used < 900; s += stride, ++used) {
                    double dx = (double)views[kv].skull_surface_mm[3 * s + 0] - t[0];
                    double dy = (double)views[kv].skull_surface_mm[3 * s + 1] - t[1];
                    double dz = (double)views[kv].skull_surface_mm[3 * s + 2] - t[2];
                    double q[3] = {
                        R[0] * dx + R[3] * dy + R[6] * dz,
                        R[1] * dx + R[4] * dy + R[7] * dz,
                        R[2] * dx + R[5] * dy + R[8] * dz
                    };
                    int32_t nn = query_grid_nn_pts(
                        v_head_k, prof.skull_grid_offsets, prof.skull_grid_items,
                        DV_SKULL_GRID_DIM, prof.skull_grid_min, inv_cell, q, 14.0f
                    );
                    if (nn < 0) continue;
                    const float *nk = &v_norms_k[3 * nn];
                    const float *vk = &v_head_k[3 * nn];
                    double r_pt2pl = (double)nk[0] * (q[0] - (double)vk[0])
                                   + (double)nk[1] * (q[1] - (double)vk[1])
                                   + (double)nk[2] * (q[2] - (double)vk[2]);
                    double ar = fabs(r_pt2pl);
                    uint8_t reg = basis->region_labels[nn];
                    double boost = (reg == 5 || reg == 6 || reg == 8) ? 3.0 : 1.0;
                    double w_s = boost * 0.8 * ((ar > 3.0) ? (3.0 / ar) : 1.0);

                    const float *sx = &S_full[((size_t)nn * 3 + 0) * K];
                    const float *sy = &S_full[((size_t)nn * 3 + 1) * K];
                    const float *sz = &S_full[((size_t)nn * 3 + 2) * K];
                    double jsurf[DV_MAX_SHAPE_MODES];
                    double w0 = (double)basis->lbs_weights[(size_t)nn * DV_NUM_JOINTS + 0];
                    for (uint32_t k = 0; k < K; ++k) {
                        double rx0 = R_neck[0] * sx[k] + R_neck[3] * sy[k] + R_neck[6] * sz[k];
                        double rx1 = R_neck[1] * sx[k] + R_neck[4] * sy[k] + R_neck[7] * sz[k];
                        double rx2 = R_neck[2] * sx[k] + R_neck[5] * sy[k] + R_neck[8] * sz[k];
                        double ex = (1.0 - w0) * sx[k] + w0 * rx0;
                        double ey = (1.0 - w0) * sy[k] + w0 * rx1;
                        double ez = (1.0 - w0) * sz[k] + w0 * rx2;
                        jsurf[k] = (double)nk[0] * ex + (double)nk[1] * ey + (double)nk[2] * ez;
                    }
                    for (uint32_t r = 0; r < K; ++r) {
                        double wjr = w_s * jsurf[r];
                        rhs[r] += wjr * r_pt2pl;
                        for (uint32_t col = r; col < K; ++col) H[(size_t)r * K + col] += wjr * jsurf[col];
                    }
                }
            }

            /* 3b. Neck surface point-to-plane residuals (posed v_head_k[neck_indices] via 8x8x8 grid) */
            if (views[kv].neck_surface_mm && views[kv].n_neck_surf >= 12 && prof.n_neck > 0) {
                float bmin[3] = {1e9f, 1e9f, 1e9f}, bmax[3] = {-1e9f, -1e9f, -1e9f};
                for (int32_t li = 0; li < prof.n_neck; ++li) {
                    const float *p = &v_head_k[3 * prof.neck_indices[li]];
                    for (int c = 0; c < 3; ++c) {
                        if (p[c] < bmin[c]) bmin[c] = p[c];
                        if (p[c] > bmax[c]) bmax[c] = p[c];
                    }
                }
                float span = 1.0f;
                for (int c = 0; c < 3; ++c) {
                    bmin[c] -= 20.0f; bmax[c] += 20.0f;
                    if (bmax[c] - bmin[c] > span) span = bmax[c] - bmin[c];
                }
                const int ndim = 8;
                float cell = span / (float)ndim;
                if (cell < 18.0f) cell = 18.0f;
                float gmin[3];
                for (int c = 0; c < 3; ++c) gmin[c] = 0.5f * (bmin[c] + bmax[c]) - 0.5f * cell * (float)ndim;
                float inv_cell = 1.0f / cell;
                int32_t noff[513], ncnt[512];
                int32_t *nitems = (int32_t *)malloc((size_t)prof.n_neck * sizeof(int32_t));
                if (nitems) {
                    memset(noff, 0, sizeof(noff));
                    memset(ncnt, 0, sizeof(ncnt));
                    for (int32_t li = 0; li < prof.n_neck; ++li) {
                        int32_t gi = prof.neck_indices[li];
                        const float *p = &v_head_k[3 * gi];
                        int ix = (int)((p[0] - gmin[0]) * inv_cell);
                        int iy = (int)((p[1] - gmin[1]) * inv_cell);
                        int iz = (int)((p[2] - gmin[2]) * inv_cell);
                        if (ix < 0) ix = 0; else if (ix >= ndim) ix = ndim - 1;
                        if (iy < 0) iy = 0; else if (iy >= ndim) iy = ndim - 1;
                        if (iz < 0) iz = 0; else if (iz >= ndim) iz = ndim - 1;
                        noff[(ix * ndim + iy) * ndim + iz + 1]++;
                    }
                    for (int c = 0; c < 512; ++c) noff[c + 1] += noff[c];
                    for (int32_t li = 0; li < prof.n_neck; ++li) {
                        int32_t gi = prof.neck_indices[li];
                        const float *p = &v_head_k[3 * gi];
                        int ix = (int)((p[0] - gmin[0]) * inv_cell);
                        int iy = (int)((p[1] - gmin[1]) * inv_cell);
                        int iz = (int)((p[2] - gmin[2]) * inv_cell);
                        if (ix < 0) ix = 0; else if (ix >= ndim) ix = ndim - 1;
                        if (iy < 0) iy = 0; else if (iy >= ndim) iy = ndim - 1;
                        if (iz < 0) iz = 0; else if (iz >= ndim) iz = ndim - 1;
                        int cid = (ix * ndim + iy) * ndim + iz;
                        nitems[noff[cid] + ncnt[cid]++] = gi;
                    }
                    int32_t stride = views[kv].n_neck_surf / 350;
                    if (stride < 1) stride = 1;
                    for (int32_t s = 0, used = 0; s < views[kv].n_neck_surf && used < 350; s += stride, ++used) {
                        double dx = (double)views[kv].neck_surface_mm[3 * s + 0] - t[0];
                        double dy = (double)views[kv].neck_surface_mm[3 * s + 1] - t[1];
                        double dz = (double)views[kv].neck_surface_mm[3 * s + 2] - t[2];
                        double q[3] = {
                            R[0] * dx + R[3] * dy + R[6] * dz,
                            R[1] * dx + R[4] * dy + R[7] * dz,
                            R[2] * dx + R[5] * dy + R[8] * dz
                        };
                        int32_t nn = query_grid_nn_pts(v_head_k, noff, nitems, ndim, gmin, inv_cell, q, 14.0f);
                        if (nn < 0) continue;
                        const float *nk = &v_norms_k[3 * nn];
                        const float *vk = &v_head_k[3 * nn];
                        double r_pt2pl = (double)nk[0] * (q[0] - (double)vk[0])
                                       + (double)nk[1] * (q[1] - (double)vk[1])
                                       + (double)nk[2] * (q[2] - (double)vk[2]);
                        double ar = fabs(r_pt2pl);
                        double w_s = 3.0 * 0.8 * ((ar > 3.0) ? (3.0 / ar) : 1.0);
                        const float *sx = &S_full[((size_t)nn * 3 + 0) * K];
                        const float *sy = &S_full[((size_t)nn * 3 + 1) * K];
                        const float *sz = &S_full[((size_t)nn * 3 + 2) * K];
                        double jsurf[DV_MAX_SHAPE_MODES];
                        double w0 = (double)basis->lbs_weights[(size_t)nn * DV_NUM_JOINTS + 0];
                        for (uint32_t k = 0; k < K; ++k) {
                            double rx0 = R_neck[0] * sx[k] + R_neck[3] * sy[k] + R_neck[6] * sz[k];
                            double rx1 = R_neck[1] * sx[k] + R_neck[4] * sy[k] + R_neck[7] * sz[k];
                            double rx2 = R_neck[2] * sx[k] + R_neck[5] * sy[k] + R_neck[8] * sz[k];
                            double ex = (1.0 - w0) * sx[k] + w0 * rx0;
                            double ey = (1.0 - w0) * sy[k] + w0 * rx1;
                            double ez = (1.0 - w0) * sz[k] + w0 * rx2;
                            jsurf[k] = (double)nk[0] * ex + (double)nk[1] * ey + (double)nk[2] * ez;
                        }
                        for (uint32_t r = 0; r < K; ++r) {
                            double wjr = w_s * jsurf[r];
                            rhs[r] += wjr * r_pt2pl;
                            for (uint32_t col = r; col < K; ++col) H[(size_t)r * K + col] += wjr * jsurf[col];
                        }
                    }
                    free(nitems);
                }
            }
        }

        for (uint32_t r = 0; r < K; ++r)
            for (uint32_t c = 0; c < r; ++c) H[(size_t)r * K + c] = H[(size_t)c * K + r];

        ++iters_run;
        if (dv_solve_linear_k((int)K, H, rhs, delta_beta) != 0) break;
        double dnorm2 = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            float b_new = beta[k] + 0.9f * (float)delta_beta[k];
            if (b_new < -4.5f) b_new = -4.5f; else if (b_new > 4.5f) b_new = 4.5f;
            beta[k] = b_new;
            dnorm2 += delta_beta[k] * delta_beta[k];
        }
        if (it >= 2 && sqrt(dnorm2) < 1e-3) break;
    }

    /* Final profile bake + accuracy evaluation across all views */
    eval_shaped_profile(basis, beta, K, subject_id, v_shaped, v_norms, &prof);

    double anc_sq = 0.0, surf_sq = 0.0;
    uint32_t anc_cnt = 0, surf_cnt = 0;
    for (int kv = 0; kv < n_views; ++kv) {
        dv_track_output_t tr;
        if (dv_track_stereo(&prof, &views[kv], &tr) != 0) continue;
        double R[9], t[3];
        for (int i = 0; i < 9; ++i) R[i] = (double)tr.R[i];
        for (int i = 0; i < 3; ++i) t[i] = (double)tr.t_mm[i];
        dv_eval_5joint_lbs_subset(&prof, NULL, (int32_t)V, tr.neck_rotvec, NULL, v_head_k, NULL);

        if (views[kv].anchor_xyz_mm && views[kv].anchor_conf) {
            for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
                int32_t v_idx = basis->anchor_vertex_idx[a];
                if (views[kv].anchor_conf[a] <= 0.0f || v_idx < 0 || (uint32_t)v_idx >= V) continue;
                double dx = (double)views[kv].anchor_xyz_mm[3 * a + 0] - t[0];
                double dy = (double)views[kv].anchor_xyz_mm[3 * a + 1] - t[1];
                double dz = (double)views[kv].anchor_xyz_mm[3 * a + 2] - t[2];
                double oa0 = R[0] * dx + R[3] * dy + R[6] * dz - (double)v_head_k[3 * v_idx + 0];
                double oa1 = R[1] * dx + R[4] * dy + R[7] * dz - (double)v_head_k[3 * v_idx + 1];
                double oa2 = R[2] * dx + R[5] * dy + R[8] * dz - (double)v_head_k[3 * v_idx + 2];
                anc_sq += oa0 * oa0 + oa1 * oa1 + oa2 * oa2;
                ++anc_cnt;
            }
        }
        if (views[kv].skull_surface_mm && views[kv].n_skull_surf > 0) {
            float inv_cell = 1.0f / prof.skull_grid_cell_mm;
            int32_t stride = views[kv].n_skull_surf / 400;
            if (stride < 1) stride = 1;
            for (int32_t s = 0, used = 0; s < views[kv].n_skull_surf && used < 400; s += stride, ++used) {
                double dx = (double)views[kv].skull_surface_mm[3 * s + 0] - t[0];
                double dy = (double)views[kv].skull_surface_mm[3 * s + 1] - t[1];
                double dz = (double)views[kv].skull_surface_mm[3 * s + 2] - t[2];
                double q[3] = {
                    R[0] * dx + R[3] * dy + R[6] * dz,
                    R[1] * dx + R[4] * dy + R[7] * dz,
                    R[2] * dx + R[5] * dy + R[8] * dz
                };
                int32_t nn = query_grid_nn_pts(
                    v_head_k, prof.skull_grid_offsets, prof.skull_grid_items,
                    DV_SKULL_GRID_DIM, prof.skull_grid_min, inv_cell, q, 15.0f
                );
                if (nn >= 0) {
                    double ex = q[0] - (double)v_head_k[3 * nn + 0];
                    double ey = q[1] - (double)v_head_k[3 * nn + 1];
                    double ez = q[2] - (double)v_head_k[3 * nn + 2];
                    surf_sq += ex * ex + ey * ey + ez * ez;
                    ++surf_cnt;
                }
            }
        }
    }

    uint32_t pbytes = 0, pcrc = 0;
    int save_rc = dv_head_profile_save_bin(&prof, out_profile_path, &pbytes, &pcrc);
    dv_head_profile_free(&prof);
    free(S_full); free(S_mp468); free(v_shaped); free(v_norms); free(v_head_k); free(v_norms_k);
    if (save_rc != 0) return -3;

    report->num_views_used = (uint32_t)n_views;
    report->num_shape_modes_used = K;
    report->outer_iters_run = iters_run;
    report->enroll_time_ms = dv_now_ms() - t0;
    report->anchor_fit_rmse_mm = anc_cnt ? sqrt(anc_sq / (double)anc_cnt) : 0.0;
    report->surface_fit_rmse_mm = surf_cnt ? sqrt(surf_sq / (double)surf_cnt) : 0.0;
    report->profile_bytes = pbytes;
    report->profile_crc32 = pcrc;
    memcpy(report->beta, beta, (size_t)K * sizeof(float));
    return 0;
}
