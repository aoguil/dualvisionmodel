#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include "rv1126b_head_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const char *const kAnchorNames[DV_NUM_ANCHORS] = {
    "nose_tip",
    "left_eye_outer",
    "right_eye_outer",
    "left_eye_inner",
    "right_eye_inner",
    "chin_menton",
    "mouth_left",
    "mouth_right",
    "left_gonion",
    "right_gonion",
    "left_ear_helix",
    "right_ear_helix",
    "left_ear_tragus",
    "right_ear_tragus",
    "forehead_center",
    "crown",
    "occiput",
    "neck_front",
    "neck_left",
    "neck_right",
    "neck_back",
};

const char *dv_anchor_name(int idx) {
    if (idx < 0 || idx >= DV_NUM_ANCHORS) {
        return "unknown";
    }
    return kAnchorNames[idx];
}

double dv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

uint32_t dv_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le(const uint8_t *p) {
    return (int32_t)read_u32_le(p);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

void dv_rodrigues3_d(const double rv[3], double R[9]) {
    double theta2 = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2];
    if (theta2 < 1e-16) {
        R[0] = 1.0; R[1] = -rv[2]; R[2] = rv[1];
        R[3] = rv[2]; R[4] = 1.0; R[5] = -rv[0];
        R[6] = -rv[1]; R[7] = rv[0]; R[8] = 1.0;
        return;
    }
    double theta = sqrt(theta2);
    double inv = 1.0 / theta;
    double kx = rv[0] * inv, ky = rv[1] * inv, kz = rv[2] * inv;
    double c = cos(theta), s = sin(theta), one_c = 1.0 - c;
    R[0] = c + kx * kx * one_c;
    R[1] = kx * ky * one_c - kz * s;
    R[2] = kx * kz * one_c + ky * s;
    R[3] = ky * kx * one_c + kz * s;
    R[4] = c + ky * ky * one_c;
    R[5] = ky * kz * one_c - kx * s;
    R[6] = kz * kx * one_c - ky * s;
    R[7] = kz * ky * one_c + kx * s;
    R[8] = c + kz * kz * one_c;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int dv_solve_linear_k(int n, const double *A_flat, const double *rhs, double *x) {
    /* Augmented n x (n + 1) Gaussian elimination with partial pivoting (n <= 64). */
    double M[64][65];
    if (n <= 0 || n > 64) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            M[i][j] = A_flat[i * n + j];
        }
        M[i][n] = rhs[i];
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < n; ++r) {
            double v = fabs(M[r][col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) {
            return -1;
        }
        if (piv != col) {
            for (int c = col; c <= n; ++c) {
                double tmp = M[col][c];
                M[col][c] = M[piv][c];
                M[piv][c] = tmp;
            }
        }
        double inv = 1.0 / M[col][col];
        for (int r = col + 1; r < n; ++r) {
            double f = M[r][col] * inv;
            for (int c = col; c <= n; ++c) {
                M[r][c] -= f * M[col][c];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = M[i][n];
        for (int c = i + 1; c < n; ++c) {
            s -= M[i][c] * x[c];
        }
        x[i] = s / M[i][i];
    }
    return 0;
}

void dv_jacobi_eigen_4x4(double A[4][4], double evals[4], double V[4][4]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 32; ++sweep) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                double val = fabs(A[i][j]);
                if (val > max_off) {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-15) {
            break;
        }
        double app = A[p][p];
        double aqq = A[q][q];
        double apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t);
        double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (int r = 0; r < 4; ++r) {
            if (r != p && r != q) {
                double arp = A[r][p];
                double arq = A[r][q];
                A[r][p] = c * arp - s * arq;
                A[p][r] = A[r][p];
                A[r][q] = s * arp + c * arq;
                A[q][r] = A[r][q];
            }
            double vrp = V[r][p];
            double vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }
    for (int i = 0; i < 4; ++i) {
        evals[i] = A[i][i];
    }
}

static int build_skull_grid(dv_head_profile_t *prof) {
    if (prof->n_skull <= 0) {
        return -1;
    }
    float bmin[3] = {1e9f, 1e9f, 1e9f};
    float bmax[3] = {-1e9f, -1e9f, -1e9f};
    for (int32_t s = 0; s < prof->n_skull; ++s) {
        int32_t v = prof->skull_indices[s];
        const float *p = &prof->v_personalized_mm[3 * v];
        for (int c = 0; c < 3; ++c) {
            if (p[c] < bmin[c]) bmin[c] = p[c];
            if (p[c] > bmax[c]) bmax[c] = p[c];
        }
    }
    float max_span = 1.0f;
    for (int c = 0; c < 3; ++c) {
        bmin[c] -= 20.0f;
        bmax[c] += 20.0f;
        float sp = bmax[c] - bmin[c];
        if (sp > max_span) max_span = sp;
    }
    float cell = max_span / (float)DV_SKULL_GRID_DIM;
    if (cell < 12.0f) cell = 12.0f;
    for (int c = 0; c < 3; ++c) {
        float mid = 0.5f * (bmin[c] + bmax[c]);
        prof->skull_grid_min[c] = mid - 0.5f * cell * (float)DV_SKULL_GRID_DIM;
    }
    prof->skull_grid_cell_mm = cell;

    const int n_cells = DV_SKULL_GRID_DIM * DV_SKULL_GRID_DIM * DV_SKULL_GRID_DIM;
    prof->skull_grid_offsets = (int32_t *)calloc((size_t)(n_cells + 1), sizeof(int32_t));
    prof->skull_grid_items = (int32_t *)malloc((size_t)prof->n_skull * sizeof(int32_t));
    int32_t *counts = (int32_t *)calloc((size_t)n_cells, sizeof(int32_t));
    if (!prof->skull_grid_offsets || !prof->skull_grid_items || !counts) {
        free(counts);
        return -1;
    }

    const float inv_cell = 1.0f / cell;
    for (int32_t s = 0; s < prof->n_skull; ++s) {
        int32_t v = prof->skull_indices[s];
        const float *p = &prof->v_personalized_mm[3 * v];
        int ix = (int)((p[0] - prof->skull_grid_min[0]) * inv_cell);
        int iy = (int)((p[1] - prof->skull_grid_min[1]) * inv_cell);
        int iz = (int)((p[2] - prof->skull_grid_min[2]) * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= DV_SKULL_GRID_DIM) ix = DV_SKULL_GRID_DIM - 1;
        if (iy < 0) iy = 0; else if (iy >= DV_SKULL_GRID_DIM) iy = DV_SKULL_GRID_DIM - 1;
        if (iz < 0) iz = 0; else if (iz >= DV_SKULL_GRID_DIM) iz = DV_SKULL_GRID_DIM - 1;
        int cell_id = (ix * DV_SKULL_GRID_DIM + iy) * DV_SKULL_GRID_DIM + iz;
        prof->skull_grid_offsets[cell_id + 1]++;
    }
    for (int c = 0; c < n_cells; ++c) {
        prof->skull_grid_offsets[c + 1] += prof->skull_grid_offsets[c];
    }
    for (int32_t s = 0; s < prof->n_skull; ++s) {
        int32_t v = prof->skull_indices[s];
        const float *p = &prof->v_personalized_mm[3 * v];
        int ix = (int)((p[0] - prof->skull_grid_min[0]) * inv_cell);
        int iy = (int)((p[1] - prof->skull_grid_min[1]) * inv_cell);
        int iz = (int)((p[2] - prof->skull_grid_min[2]) * inv_cell);
        if (ix < 0) ix = 0; else if (ix >= DV_SKULL_GRID_DIM) ix = DV_SKULL_GRID_DIM - 1;
        if (iy < 0) iy = 0; else if (iy >= DV_SKULL_GRID_DIM) iy = DV_SKULL_GRID_DIM - 1;
        if (iz < 0) iz = 0; else if (iz >= DV_SKULL_GRID_DIM) iz = DV_SKULL_GRID_DIM - 1;
        int cell_id = (ix * DV_SKULL_GRID_DIM + iy) * DV_SKULL_GRID_DIM + iz;
        int pos = prof->skull_grid_offsets[cell_id] + counts[cell_id]++;
        prof->skull_grid_items[pos] = v;
    }
    free(counts);
    return 0;
}

int dv_head_profile_load(const char *path, dv_head_profile_t *out) {
    if (!path || !out) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return -2;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -3;
    }
    long fsize_long = ftell(fp);
    if (fsize_long < (long)DV_PROFILE_HEADER_BYTES || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -3;
    }
    size_t fsize = (size_t)fsize_long;
    uint8_t *raw = (uint8_t *)malloc(fsize);
    if (!raw) {
        fclose(fp);
        return -4;
    }
    if (fread(raw, 1, fsize, fp) != fsize) {
        free(raw);
        fclose(fp);
        return -5;
    }
    fclose(fp);

    if (raw[0] != DV_PROFILE_MAGIC0 || raw[1] != DV_PROFILE_MAGIC1 ||
        raw[2] != DV_PROFILE_MAGIC2 || raw[3] != DV_PROFILE_MAGIC3) {
        free(raw);
        return -6;
    }
    uint32_t version = read_u32_le(raw + 4);
    uint32_t n_verts = read_u32_le(raw + 8);
    uint32_t n_joints = read_u32_le(raw + 12);
    uint32_t n_anchors = read_u32_le(raw + 16);
    uint32_t n_mp468 = read_u32_le(raw + 20);
    uint32_t flags = read_u32_le(raw + 24);
    uint32_t crc_expected = read_u32_le(raw + 28);
    if (version != DV_PROFILE_VERSION || n_verts == 0 ||
        n_joints != DV_NUM_JOINTS || n_anchors != DV_NUM_ANCHORS || n_mp468 != DV_NUM_MP468) {
        free(raw);
        return -7;
    }
    size_t expected_payload = (size_t)(
        DV_NUM_JOINTS * 3 * 4 +
        DV_NUM_JOINTS * 4 +
        2 * 4 * 4 +
        DV_NUM_ANCHORS * 4 +
        DV_NUM_MP468 * 3 * 4 +
        (size_t)n_verts * (3 * 4 + 3 * 4 + DV_NUM_JOINTS * 4 + 1)
    );
    if (fsize != DV_PROFILE_HEADER_BYTES + expected_payload) {
        free(raw);
        return -8;
    }
    const uint8_t *payload = raw + DV_PROFILE_HEADER_BYTES;
    uint32_t crc_actual = dv_crc32(payload, expected_payload);
    if (crc_actual != crc_expected) {
        free(raw);
        return -9;
    }

    out->version = version;
    out->num_vertices = n_verts;
    out->flags = flags;
    out->crc32 = crc_actual;
    memcpy(out->subject_id, raw + 32, 32);
    out->subject_id[32] = '\0';

    size_t off = 0;
    for (int j = 0; j < DV_NUM_JOINTS; ++j) {
        for (int c = 0; c < 3; ++c) {
            out->joints_mm[j][c] = read_f32_le(payload + off);
            off += 4;
        }
    }
    for (int j = 0; j < DV_NUM_JOINTS; ++j) {
        out->kintree_parent[j] = read_i32_le(payload + off);
        off += 4;
    }
    for (int e = 0; e < 2; ++e) {
        for (int c = 0; c < 4; ++c) {
            out->eye_keepout_spheres_mm[e][c] = read_f32_le(payload + off);
            off += 4;
        }
    }
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
        out->anchor_vertex_idx[a] = read_i32_le(payload + off);
        off += 4;
    }
    for (int m = 0; m < DV_NUM_MP468; ++m) {
        for (int c = 0; c < 3; ++c) {
            out->canonical_mm_468[m][c] = read_f32_le(payload + off);
            off += 4;
        }
    }

    out->v_personalized_mm = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    out->vertex_normals_mm = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    out->lbs_weights = (float *)malloc((size_t)n_verts * DV_NUM_JOINTS * sizeof(float));
    out->region_labels = (uint8_t *)malloc((size_t)n_verts);
    out->skull_indices = NULL;
    out->neck_indices = NULL;
    out->skull_grid_offsets = NULL;
    out->skull_grid_items = NULL;
    if (!out->v_personalized_mm || !out->vertex_normals_mm || !out->lbs_weights || !out->region_labels) {
        free(raw);
        dv_head_profile_free(out);
        return -10;
    }

    for (uint32_t i = 0; i < n_verts * 3; ++i) {
        out->v_personalized_mm[i] = read_f32_le(payload + off);
        off += 4;
    }
    for (uint32_t i = 0; i < n_verts * 3; ++i) {
        out->vertex_normals_mm[i] = read_f32_le(payload + off);
        off += 4;
    }
    for (uint32_t i = 0; i < n_verts * DV_NUM_JOINTS; ++i) {
        out->lbs_weights[i] = read_f32_le(payload + off);
        off += 4;
    }
    memcpy(out->region_labels, payload + off, n_verts);
    free(raw);

    if (dv_head_profile_init_from_memory(out) != 0) {
        dv_head_profile_free(out);
        return -11;
    }
    return 0;
}

int dv_head_profile_init_from_memory(dv_head_profile_t *out) {
    if (!out || out->num_vertices == 0 || !out->v_personalized_mm ||
        !out->vertex_normals_mm || !out->lbs_weights || !out->region_labels) {
        return -1;
    }
    free(out->skull_indices);
    free(out->neck_indices);
    free(out->skull_grid_offsets);
    free(out->skull_grid_items);
    out->skull_indices = (int32_t *)malloc((size_t)out->num_vertices * sizeof(int32_t));
    out->neck_indices = (int32_t *)malloc((size_t)out->num_vertices * sizeof(int32_t));
    out->skull_grid_offsets = NULL;
    out->skull_grid_items = NULL;
    if (!out->skull_indices || !out->neck_indices) {
        return -2;
    }

    int32_t n_skull = 0, n_neck = 0;
    for (uint32_t v = 0; v < out->num_vertices; ++v) {
        if (out->region_labels[v] != 8u) {
            out->skull_indices[n_skull++] = (int32_t)v;
        }
        if (out->region_labels[v] == 8u || out->lbs_weights[(size_t)v * DV_NUM_JOINTS + 0] > 0.15f) {
            out->neck_indices[n_neck++] = (int32_t)v;
        }
    }
    out->n_skull = n_skull;
    out->n_neck = n_neck;
    return build_skull_grid(out);
}

void dv_head_profile_free(dv_head_profile_t *prof) {
    if (!prof) {
        return;
    }
    if (!prof->borrow_mesh_arrays) {
        free(prof->v_personalized_mm);
        free(prof->vertex_normals_mm);
        free(prof->lbs_weights);
        free(prof->region_labels);
    }
    free(prof->skull_indices);
    free(prof->neck_indices);
    free(prof->skull_grid_offsets);
    free(prof->skull_grid_items);
    memset(prof, 0, sizeof(*prof));
}

static void build_5joint_skin_matrices(
    const dv_head_profile_t *prof,
    const double neck_rv[3],
    const double jaw_rv[3],
    double skin_mats[DV_NUM_JOINTS][12],
    double joints_head_out[DV_NUM_JOINTS][3],
    double nose_shift_out[3]
) {
    double local_rv[DV_NUM_JOINTS][3];
    memset(local_rv, 0, sizeof(local_rv));
    if (neck_rv) {
        local_rv[1][0] = neck_rv[0];
        local_rv[1][1] = neck_rv[1];
        local_rv[1][2] = neck_rv[2];
    }
    if (jaw_rv) {
        local_rv[2][0] = jaw_rv[0];
        local_rv[2][1] = jaw_rv[1];
        local_rv[2][2] = jaw_rv[2];
    }

    double T[DV_NUM_JOINTS][16];
    for (int j = 0; j < DV_NUM_JOINTS; ++j) {
        double Rj[9];
        dv_rodrigues3_d(local_rv[j], Rj);
        double T_rel[16];
        memset(T_rel, 0, sizeof(T_rel));
        T_rel[15] = 1.0;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                T_rel[r * 4 + c] = Rj[r * 3 + c];
            }
        }
        int p = prof->kintree_parent[j];
        if (j == 0 || p < 0 || p >= j) {
            T_rel[3] = (double)prof->joints_mm[j][0];
            T_rel[7] = (double)prof->joints_mm[j][1];
            T_rel[11] = (double)prof->joints_mm[j][2];
            memcpy(T[j], T_rel, sizeof(T_rel));
        } else {
            T_rel[3] = (double)prof->joints_mm[j][0] - (double)prof->joints_mm[p][0];
            T_rel[7] = (double)prof->joints_mm[j][1] - (double)prof->joints_mm[p][1];
            T_rel[11] = (double)prof->joints_mm[j][2] - (double)prof->joints_mm[p][2];
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        acc += T[p][r * 4 + k] * T_rel[k * 4 + c];
                    }
                    T[j][r * 4 + c] = acc;
                }
            }
        }
    }

    double R_neck_inv[9];
    double neg_neck[3] = {
        neck_rv ? -neck_rv[0] : 0.0,
        neck_rv ? -neck_rv[1] : 0.0,
        neck_rv ? -neck_rv[2] : 0.0
    };
    dv_rodrigues3_d(neg_neck, R_neck_inv);

    for (int j = 0; j < DV_NUM_JOINTS; ++j) {
        /* skin_full = R_neck_inv * (T[j] * translate(-joints[j])) */
        double S[12];
        for (int r = 0; r < 3; ++r) {
            S[r * 4 + 0] = T[j][r * 4 + 0];
            S[r * 4 + 1] = T[j][r * 4 + 1];
            S[r * 4 + 2] = T[j][r * 4 + 2];
            S[r * 4 + 3] = T[j][r * 4 + 3]
                - T[j][r * 4 + 0] * (double)prof->joints_mm[j][0]
                - T[j][r * 4 + 1] * (double)prof->joints_mm[j][1]
                - T[j][r * 4 + 2] * (double)prof->joints_mm[j][2];
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                skin_mats[j][r * 4 + c] =
                    R_neck_inv[r * 3 + 0] * S[0 * 4 + c] +
                    R_neck_inv[r * 3 + 1] * S[1 * 4 + c] +
                    R_neck_inv[r * 3 + 2] * S[2 * 4 + c];
            }
        }
        for (int r = 0; r < 3; ++r) {
            joints_head_out[j][r] =
                R_neck_inv[r * 3 + 0] * T[j][0 * 4 + 3] +
                R_neck_inv[r * 3 + 1] * T[j][1 * 4 + 3] +
                R_neck_inv[r * 3 + 2] * T[j][2 * 4 + 3];
        }
    }

    nose_shift_out[0] = nose_shift_out[1] = nose_shift_out[2] = 0.0;
    int32_t nose_idx = prof->anchor_vertex_idx[DV_ANC_NOSE_TIP];
    if (nose_idx >= 0 && (uint32_t)nose_idx < prof->num_vertices) {
        const float *vp = &prof->v_personalized_mm[3 * nose_idx];
        const float *wp = &prof->lbs_weights[(size_t)nose_idx * DV_NUM_JOINTS];
        for (int j = 0; j < DV_NUM_JOINTS; ++j) {
            double w = (double)wp[j];
            if (w == 0.0) continue;
            for (int r = 0; r < 3; ++r) {
                nose_shift_out[r] += w * (
                    skin_mats[j][r * 4 + 0] * (double)vp[0] +
                    skin_mats[j][r * 4 + 1] * (double)vp[1] +
                    skin_mats[j][r * 4 + 2] * (double)vp[2] +
                    skin_mats[j][r * 4 + 3]
                );
            }
        }
        for (int j = 0; j < DV_NUM_JOINTS; ++j) {
            for (int r = 0; r < 3; ++r) {
                joints_head_out[j][r] -= nose_shift_out[r];
            }
        }
    }
}

int dv_eval_5joint_lbs_subset(
    const dv_head_profile_t *prof,
    const int32_t *indices,
    int32_t count,
    const float neck_rotvec[3],
    const float jaw_rotvec[3],
    float *v_head_out_mm,
    float joints_head_out_mm[DV_NUM_JOINTS][3]
) {
    if (!prof || count < 0 || (count > 0 && !v_head_out_mm)) {
        return -1;
    }
    double neck_d[3] = {0.0, 0.0, 0.0};
    double jaw_d[3] = {0.0, 0.0, 0.0};
    if (neck_rotvec) {
        neck_d[0] = neck_rotvec[0]; neck_d[1] = neck_rotvec[1]; neck_d[2] = neck_rotvec[2];
    }
    if (jaw_rotvec) {
        jaw_d[0] = jaw_rotvec[0]; jaw_d[1] = jaw_rotvec[1]; jaw_d[2] = jaw_rotvec[2];
    }

    double skin_mats[DV_NUM_JOINTS][12];
    double joints_d[DV_NUM_JOINTS][3];
    double nose_shift[3];
    build_5joint_skin_matrices(prof, neck_d, jaw_d, skin_mats, joints_d, nose_shift);

    if (joints_head_out_mm) {
        for (int j = 0; j < DV_NUM_JOINTS; ++j) {
            for (int r = 0; r < 3; ++r) {
                joints_head_out_mm[j][r] = (float)joints_d[j][r];
            }
        }
    }

    for (int32_t i = 0; i < count; ++i) {
        int32_t v = indices ? indices[i] : i;
        if (v < 0 || (uint32_t)v >= prof->num_vertices) {
            return -2;
        }
        const float *vp = &prof->v_personalized_mm[3 * v];
        const float *wp = &prof->lbs_weights[(size_t)v * DV_NUM_JOINTS];
        double out0 = -nose_shift[0];
        double out1 = -nose_shift[1];
        double out2 = -nose_shift[2];
        double vx = (double)vp[0], vy = (double)vp[1], vz = (double)vp[2];
        for (int j = 0; j < DV_NUM_JOINTS; ++j) {
            double w = (double)wp[j];
            if (w == 0.0) continue;
            out0 += w * (skin_mats[j][0] * vx + skin_mats[j][1] * vy + skin_mats[j][2] * vz + skin_mats[j][3]);
            out1 += w * (skin_mats[j][4] * vx + skin_mats[j][5] * vy + skin_mats[j][6] * vz + skin_mats[j][7]);
            out2 += w * (skin_mats[j][8] * vx + skin_mats[j][9] * vy + skin_mats[j][10] * vz + skin_mats[j][11]);
        }
        v_head_out_mm[3 * i + 0] = (float)out0;
        v_head_out_mm[3 * i + 1] = (float)out1;
        v_head_out_mm[3 * i + 2] = (float)out2;
    }
    return 0;
}

int dv_weighted_rigid(
    const float *src,
    const float *dst,
    const double *weights,
    int n,
    double R_out[9],
    double t_out[3]
) {
    if (!src || !dst || !weights || n < 3) {
        return -1;
    }
    double w_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (weights[i] > 0.0) w_sum += weights[i];
    }
    if (w_sum <= 1e-12) {
        return -2;
    }
    double inv_w = 1.0 / w_sum;
    double c0[3] = {0.0, 0.0, 0.0};
    double c1[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        double wi = (weights[i] > 0.0) ? (weights[i] * inv_w) : 0.0;
        c0[0] += wi * (double)src[3 * i + 0];
        c0[1] += wi * (double)src[3 * i + 1];
        c0[2] += wi * (double)src[3 * i + 2];
        c1[0] += wi * (double)dst[3 * i + 0];
        c1[1] += wi * (double)dst[3 * i + 1];
        c1[2] += wi * (double)dst[3 * i + 2];
    }

    /* B = sum w_i b_i a_i^T (3x3) so optimal R maximizes tr(R^T B) */
    double B[3][3];
    memset(B, 0, sizeof(B));
    double trace_cov = 0.0;
    for (int i = 0; i < n; ++i) {
        double wi = (weights[i] > 0.0) ? (weights[i] * inv_w) : 0.0;
        double ax = (double)src[3 * i + 0] - c0[0];
        double ay = (double)src[3 * i + 1] - c0[1];
        double az = (double)src[3 * i + 2] - c0[2];
        double bx = (double)dst[3 * i + 0] - c1[0];
        double by = (double)dst[3 * i + 1] - c1[1];
        double bz = (double)dst[3 * i + 2] - c1[2];
        B[0][0] += wi * bx * ax; B[0][1] += wi * bx * ay; B[0][2] += wi * bx * az;
        B[1][0] += wi * by * ax; B[1][1] += wi * by * ay; B[1][2] += wi * by * az;
        B[2][0] += wi * bz * ax; B[2][1] += wi * bz * ay; B[2][2] += wi * bz * az;
        trace_cov += wi * (ax * ax + ay * ay + az * az);
    }
    if (trace_cov <= 1e-9) {
        return -3;
    }

    /* Horn / Davenport 4x4 symmetric matrix for optimal proper SO(3) quaternion q = [qw, qx, qy, qz] */
    double K[4][4];
    K[0][0] =  B[0][0] + B[1][1] + B[2][2];
    K[1][1] =  B[0][0] - B[1][1] - B[2][2];
    K[2][2] = -B[0][0] + B[1][1] - B[2][2];
    K[3][3] = -B[0][0] - B[1][1] + B[2][2];

    K[0][1] = K[1][0] = B[2][1] - B[1][2];
    K[0][2] = K[2][0] = B[0][2] - B[2][0];
    K[0][3] = K[3][0] = B[1][0] - B[0][1];
    K[1][2] = K[2][1] = B[0][1] + B[1][0];
    K[1][3] = K[3][1] = B[0][2] + B[2][0];
    K[2][3] = K[3][2] = B[1][2] + B[2][1];

    double evals[4], V[4][4];
    dv_jacobi_eigen_4x4(K, evals, V);
    int best_k = 0;
    for (int k = 1; k < 4; ++k) {
        if (evals[k] > evals[best_k]) {
            best_k = k;
        }
    }
    double qw = V[0][best_k], qx = V[1][best_k], qy = V[2][best_k], qz = V[3][best_k];
    double qnorm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qnorm <= 1e-12) {
        return -4;
    }
    qw /= qnorm; qx /= qnorm; qy /= qnorm; qz /= qnorm;

    R_out[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
    R_out[1] = 2.0 * (qx * qy - qw * qz);
    R_out[2] = 2.0 * (qx * qz + qw * qy);
    R_out[3] = 2.0 * (qx * qy + qw * qz);
    R_out[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
    R_out[5] = 2.0 * (qy * qz - qw * qx);
    R_out[6] = 2.0 * (qx * qz - qw * qy);
    R_out[7] = 2.0 * (qy * qz + qw * qx);
    R_out[8] = 1.0 - 2.0 * (qx * qx + qy * qy);

    t_out[0] = c1[0] - (R_out[0] * c0[0] + R_out[1] * c0[1] + R_out[2] * c0[2]);
    t_out[1] = c1[1] - (R_out[3] * c0[0] + R_out[4] * c0[1] + R_out[5] * c0[2]);
    t_out[2] = c1[2] - (R_out[6] * c0[0] + R_out[7] * c0[1] + R_out[8] * c0[2]);
    return 0;
}

static int32_t query_skull_grid_nn(const dv_head_profile_t *prof, const double q_head[3], float max_dist_mm) {
    const float inv_cell = 1.0f / prof->skull_grid_cell_mm;
    int ix0 = (int)floorf(((float)q_head[0] - prof->skull_grid_min[0]) * inv_cell);
    int iy0 = (int)floorf(((float)q_head[1] - prof->skull_grid_min[1]) * inv_cell);
    int iz0 = (int)floorf(((float)q_head[2] - prof->skull_grid_min[2]) * inv_cell);

    float max_d2 = max_dist_mm * max_dist_mm;
    float best_d2 = max_d2;
    int32_t best_v = -1;

    int x_lo = (ix0 - 1 < 0) ? 0 : ix0 - 1;
    int x_hi = (ix0 + 1 >= DV_SKULL_GRID_DIM) ? DV_SKULL_GRID_DIM - 1 : ix0 + 1;
    int y_lo = (iy0 - 1 < 0) ? 0 : iy0 - 1;
    int y_hi = (iy0 + 1 >= DV_SKULL_GRID_DIM) ? DV_SKULL_GRID_DIM - 1 : iy0 + 1;
    int z_lo = (iz0 - 1 < 0) ? 0 : iz0 - 1;
    int z_hi = (iz0 + 1 >= DV_SKULL_GRID_DIM) ? DV_SKULL_GRID_DIM - 1 : iz0 + 1;

    const float qx = (float)q_head[0], qy = (float)q_head[1], qz = (float)q_head[2];
    for (int ix = x_lo; ix <= x_hi; ++ix) {
        for (int iy = y_lo; iy <= y_hi; ++iy) {
            for (int iz = z_lo; iz <= z_hi; ++iz) {
                int cell_id = (ix * DV_SKULL_GRID_DIM + iy) * DV_SKULL_GRID_DIM + iz;
                int32_t start = prof->skull_grid_offsets[cell_id];
                int32_t end = prof->skull_grid_offsets[cell_id + 1];
                for (int32_t k = start; k < end; ++k) {
                    int32_t v = prof->skull_grid_items[k];
                    const float *vp = &prof->v_personalized_mm[3 * v];
                    float dx = vp[0] - qx, dy = vp[1] - qy, dz = vp[2] - qz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= best_d2) {
                        best_d2 = d2;
                        best_v = v;
                    }
                }
            }
        }
    }
    return best_v;
}

static void icp_polish_skull(
    const dv_head_profile_t *prof,
    const float *skull_surf_mm,
    int32_t n_surf,
    double R[9],
    double t[3]
) {
    if (!skull_surf_mm || n_surf < 20) {
        return;
    }
    int32_t stride = n_surf / 300;
    if (stride < 1) stride = 1;
    int32_t n_pts = 0;
    for (int32_t i = 0; i < n_surf && n_pts < 300; i += stride) {
        ++n_pts;
    }

    for (int it = 0; it < 3; ++it) {
        double H[36];
        double rhs[6];
        memset(H, 0, sizeof(H));
        memset(rhs, 0, sizeof(rhs));
        for (int k = 0; k < 6; ++k) H[k * 6 + k] = 1e-3;

        int kept = 0;
        for (int32_t i = 0, idx = 0; i < n_surf && idx < n_pts; i += stride, ++idx) {
            double px = (double)skull_surf_mm[3 * i + 0];
            double py = (double)skull_surf_mm[3 * i + 1];
            double pz = (double)skull_surf_mm[3 * i + 2];
            double dx = px - t[0], dy = py - t[1], dz = pz - t[2];
            double q_head[3] = {
                R[0] * dx + R[3] * dy + R[6] * dz,
                R[1] * dx + R[4] * dy + R[7] * dz,
                R[2] * dx + R[5] * dy + R[8] * dz
            };
            int32_t v = query_skull_grid_nn(prof, q_head, 10.0f);
            if (v < 0) continue;
            ++kept;

            const float *vh = &prof->v_personalized_mm[3 * v];
            const float *nh = &prof->vertex_normals_mm[3 * v];
            /* q_cam - t = R * vh */
            double rx = R[0] * (double)vh[0] + R[1] * (double)vh[1] + R[2] * (double)vh[2];
            double ry = R[3] * (double)vh[0] + R[4] * (double)vh[1] + R[5] * (double)vh[2];
            double rz = R[6] * (double)vh[0] + R[7] * (double)vh[1] + R[8] * (double)vh[2];
            double nx = R[0] * (double)nh[0] + R[1] * (double)nh[1] + R[2] * (double)nh[2];
            double ny = R[3] * (double)nh[0] + R[4] * (double)nh[1] + R[5] * (double)nh[2];
            double nz = R[6] * (double)nh[0] + R[7] * (double)nh[1] + R[8] * (double)nh[2];

            double r_err = nx * (px - (rx + t[0])) + ny * (py - (ry + t[1])) + nz * (pz - (rz + t[2]));
            double ar = fabs(r_err);
            double huber = (ar > 2.5) ? (2.5 / ar) : 1.0;

            double row[6] = {
                ry * nz - rz * ny,
                rz * nx - rx * nz,
                rx * ny - ry * nx,
                nx, ny, nz
            };
            for (int r = 0; r < 6; ++r) {
                double wr = row[r] * huber;
                rhs[r] += wr * r_err;
                for (int c = 0; c < 6; ++c) {
                    H[r * 6 + c] += wr * row[c];
                }
            }
        }
        if (kept < 16) {
            break;
        }
        double step[6];
        if (dv_solve_linear_k(6, H, rhs, step) != 0) {
            break;
        }
        double drot_n = sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
        double dt_n = sqrt(step[3] * step[3] + step[4] * step[4] + step[5] * step[5]);
        if (drot_n > 0.2 || dt_n > 20.0) {
            break;
        }
        double dR[9], R_new[9];
        dv_rodrigues3_d(step, dR);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_new[r * 3 + c] = dR[r * 3 + 0] * R[0 * 3 + c] + dR[r * 3 + 1] * R[1 * 3 + c] + dR[r * 3 + 2] * R[2 * 3 + c];
            }
        }
        memcpy(R, R_new, sizeof(R_new));
        t[0] += step[3]; t[1] += step[4]; t[2] += step[5];
    }
}

#define DV_NECK_GRID_DIM 8

static void estimate_neck_rot(
    const dv_head_profile_t *prof,
    const dv_track_input_t *in,
    const double R[9],
    const double t[3],
    double rotvec_out[3]
) {
    rotvec_out[0] = rotvec_out[1] = rotvec_out[2] = 0.0;
    if (prof->n_neck <= 0) {
        return;
    }

    typedef struct {
        int32_t local_idx;
        double tgt[3];
        double conf;
    } neck_anchor_tgt_t;

    neck_anchor_tgt_t anch_tgts[4];
    int n_anch_tgts = 0;
    const int neck_ids[4] = {DV_ANC_NECK_FRONT, DV_ANC_NECK_LEFT, DV_ANC_NECK_RIGHT, DV_ANC_NECK_BACK};
    if (in->anchor_xyz_mm && in->anchor_conf) {
        for (int k = 0; k < 4; ++k) {
            int aid = neck_ids[k];
            float cf = in->anchor_conf[aid];
            int32_t v_idx = prof->anchor_vertex_idx[aid];
            if (cf <= 0.0f || v_idx < 0) continue;
            for (int32_t li = 0; li < prof->n_neck; ++li) {
                if (prof->neck_indices[li] == v_idx) {
                    double dx = (double)in->anchor_xyz_mm[3 * aid + 0] - t[0];
                    double dy = (double)in->anchor_xyz_mm[3 * aid + 1] - t[1];
                    double dz = (double)in->anchor_xyz_mm[3 * aid + 2] - t[2];
                    anch_tgts[n_anch_tgts].local_idx = li;
                    anch_tgts[n_anch_tgts].tgt[0] = R[0] * dx + R[3] * dy + R[6] * dz;
                    anch_tgts[n_anch_tgts].tgt[1] = R[1] * dx + R[4] * dy + R[7] * dz;
                    anch_tgts[n_anch_tgts].tgt[2] = R[2] * dx + R[5] * dy + R[8] * dz;
                    anch_tgts[n_anch_tgts].conf = (double)cf;
                    ++n_anch_tgts;
                    break;
                }
            }
        }
    }

    int has_cloud = (in->neck_surface_mm && in->n_neck_surf >= 12);
    if (n_anch_tgts == 0 && !has_cloud) {
        return;
    }

    double neck_head[200][3];
    int n_cloud = 0;
    if (has_cloud) {
        int32_t stride = in->n_neck_surf / 200;
        if (stride < 1) stride = 1;
        for (int32_t i = 0; i < in->n_neck_surf && n_cloud < 200; i += stride) {
            double dx = (double)in->neck_surface_mm[3 * i + 0] - t[0];
            double dy = (double)in->neck_surface_mm[3 * i + 1] - t[1];
            double dz = (double)in->neck_surface_mm[3 * i + 2] - t[2];
            neck_head[n_cloud][0] = R[0] * dx + R[3] * dy + R[6] * dz;
            neck_head[n_cloud][1] = R[1] * dx + R[4] * dy + R[7] * dz;
            neck_head[n_cloud][2] = R[2] * dx + R[5] * dy + R[8] * dz;
            ++n_cloud;
        }
    }

    /* Fast path: when only neck anchors are present (no dense surface cloud), evaluate <= 4 verts! */
    if (!has_cloud) {
        int32_t sub_global[4];
        float v0_s[12], v1_s[12], v2_s[12], v3_s[12];
        for (int a = 0; a < n_anch_tgts; ++a) {
            sub_global[a] = prof->neck_indices[anch_tgts[a].local_idx];
        }
        const float eps = 2e-3f;
        for (int it = 0; it < 3; ++it) {
            float rv0[3] = {(float)rotvec_out[0], (float)rotvec_out[1], (float)rotvec_out[2]};
            float rvx[3] = {rv0[0] + eps, rv0[1], rv0[2]};
            float rvy[3] = {rv0[0], rv0[1] + eps, rv0[2]};
            float rvz[3] = {rv0[0], rv0[1], rv0[2] + eps};
            dv_eval_5joint_lbs_subset(prof, sub_global, n_anch_tgts, rv0, NULL, v0_s, NULL);
            dv_eval_5joint_lbs_subset(prof, sub_global, n_anch_tgts, rvx, NULL, v1_s, NULL);
            dv_eval_5joint_lbs_subset(prof, sub_global, n_anch_tgts, rvy, NULL, v2_s, NULL);
            dv_eval_5joint_lbs_subset(prof, sub_global, n_anch_tgts, rvz, NULL, v3_s, NULL);
            double H[9] = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
            double rhs[3] = {-8.0 * rotvec_out[0], -8.0 * rotvec_out[1], -8.0 * rotvec_out[2]};
            double inv_eps = 1.0 / (double)eps;
            for (int a = 0; a < n_anch_tgts; ++a) {
                double wt = anch_tgts[a].conf * 6.0;
                const float *vp[3] = {v1_s, v2_s, v3_s};
                double J[3][3], res[3];
                for (int coord = 0; coord < 3; ++coord) {
                    res[coord] = anch_tgts[a].tgt[coord] - (double)v0_s[3 * a + coord];
                    for (int ax = 0; ax < 3; ++ax) {
                        J[coord][ax] = ((double)vp[ax][3 * a + coord] - (double)v0_s[3 * a + coord]) * inv_eps;
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int k = 0; k < 3; ++k) {
                        rhs[r] += wt * J[k][r] * res[k];
                        for (int col = 0; col < 3; ++col) H[r * 3 + col] += wt * J[k][r] * J[k][col];
                    }
                }
            }
            double delta[3];
            if (dv_solve_linear_k(3, H, rhs, delta) != 0) break;
            for (int ax = 0; ax < 3; ++ax) {
                double v = rotvec_out[ax] + delta[ax];
                if (v < -0.75) v = -0.75; else if (v > 0.75) v = 0.75;
                rotvec_out[ax] = v;
            }
            if (sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]) < 1e-3) break;
        }
        return;
    }

    float *v0 = (float *)malloc((size_t)prof->n_neck * 3 * sizeof(float));
    int32_t *grid_items = (int32_t *)malloc((size_t)prof->n_neck * sizeof(int32_t));
    if (!v0 || !grid_items) {
        free(v0); free(grid_items);
        return;
    }

    const int n_cells = DV_NECK_GRID_DIM * DV_NECK_GRID_DIM * DV_NECK_GRID_DIM;
    const float eps = 2e-3f;
    for (int it = 0; it < 3; ++it) {
        float rv0[3] = {(float)rotvec_out[0], (float)rotvec_out[1], (float)rotvec_out[2]};
        dv_eval_5joint_lbs_subset(prof, prof->neck_indices, prof->n_neck, rv0, NULL, v0, NULL);

        /* Build 8x8x8 spatial grid over v0 (cell >= 20mm > 18mm query radius -> exact NN!) */
        float bmin[3] = {1e9f, 1e9f, 1e9f}, bmax[3] = {-1e9f, -1e9f, -1e9f};
        for (int32_t li = 0; li < prof->n_neck; ++li) {
            const float *p = &v0[3 * li];
            for (int c = 0; c < 3; ++c) {
                if (p[c] < bmin[c]) bmin[c] = p[c];
                if (p[c] > bmax[c]) bmax[c] = p[c];
            }
        }
        float max_span = 1.0f;
        for (int c = 0; c < 3; ++c) {
            bmin[c] -= 20.0f; bmax[c] += 20.0f;
            if (bmax[c] - bmin[c] > max_span) max_span = bmax[c] - bmin[c];
        }
        float cell = max_span / (float)DV_NECK_GRID_DIM;
        if (cell < 20.0f) cell = 20.0f;
        float gmin[3];
        for (int c = 0; c < 3; ++c) {
            gmin[c] = 0.5f * (bmin[c] + bmax[c]) - 0.5f * cell * (float)DV_NECK_GRID_DIM;
        }
        float inv_cell = 1.0f / cell;
        int32_t offsets[DV_NECK_GRID_DIM * DV_NECK_GRID_DIM * DV_NECK_GRID_DIM + 1];
        int32_t counts[DV_NECK_GRID_DIM * DV_NECK_GRID_DIM * DV_NECK_GRID_DIM];
        memset(offsets, 0, sizeof(offsets));
        memset(counts, 0, sizeof(counts));
        for (int32_t li = 0; li < prof->n_neck; ++li) {
            const float *p = &v0[3 * li];
            int ix = (int)((p[0] - gmin[0]) * inv_cell);
            int iy = (int)((p[1] - gmin[1]) * inv_cell);
            int iz = (int)((p[2] - gmin[2]) * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= DV_NECK_GRID_DIM) ix = DV_NECK_GRID_DIM - 1;
            if (iy < 0) iy = 0; else if (iy >= DV_NECK_GRID_DIM) iy = DV_NECK_GRID_DIM - 1;
            if (iz < 0) iz = 0; else if (iz >= DV_NECK_GRID_DIM) iz = DV_NECK_GRID_DIM - 1;
            offsets[(ix * DV_NECK_GRID_DIM + iy) * DV_NECK_GRID_DIM + iz + 1]++;
        }
        for (int c = 0; c < n_cells; ++c) offsets[c + 1] += offsets[c];
        for (int32_t li = 0; li < prof->n_neck; ++li) {
            const float *p = &v0[3 * li];
            int ix = (int)((p[0] - gmin[0]) * inv_cell);
            int iy = (int)((p[1] - gmin[1]) * inv_cell);
            int iz = (int)((p[2] - gmin[2]) * inv_cell);
            if (ix < 0) ix = 0; else if (ix >= DV_NECK_GRID_DIM) ix = DV_NECK_GRID_DIM - 1;
            if (iy < 0) iy = 0; else if (iy >= DV_NECK_GRID_DIM) iy = DV_NECK_GRID_DIM - 1;
            if (iz < 0) iz = 0; else if (iz >= DV_NECK_GRID_DIM) iz = DV_NECK_GRID_DIM - 1;
            int cid = (ix * DV_NECK_GRID_DIM + iy) * DV_NECK_GRID_DIM + iz;
            grid_items[offsets[cid] + counts[cid]++] = li;
        }

        int32_t matched_idx[200];
        int kept = 0;
        float max_d2 = 18.0f * 18.0f;
        for (int c_i = 0; c_i < n_cloud; ++c_i) {
            float qx = (float)neck_head[c_i][0];
            float qy = (float)neck_head[c_i][1];
            float qz = (float)neck_head[c_i][2];
            int ix0 = (int)floorf((qx - gmin[0]) * inv_cell);
            int iy0 = (int)floorf((qy - gmin[1]) * inv_cell);
            int iz0 = (int)floorf((qz - gmin[2]) * inv_cell);
            int x_lo = (ix0 - 1 < 0) ? 0 : ix0 - 1, x_hi = (ix0 + 1 >= DV_NECK_GRID_DIM) ? DV_NECK_GRID_DIM - 1 : ix0 + 1;
            int y_lo = (iy0 - 1 < 0) ? 0 : iy0 - 1, y_hi = (iy0 + 1 >= DV_NECK_GRID_DIM) ? DV_NECK_GRID_DIM - 1 : iy0 + 1;
            int z_lo = (iz0 - 1 < 0) ? 0 : iz0 - 1, z_hi = (iz0 + 1 >= DV_NECK_GRID_DIM) ? DV_NECK_GRID_DIM - 1 : iz0 + 1;
            float best_d2 = max_d2;
            int32_t best_li = -1;
            for (int ix = x_lo; ix <= x_hi; ++ix) {
                for (int iy = y_lo; iy <= y_hi; ++iy) {
                    for (int iz = z_lo; iz <= z_hi; ++iz) {
                        int cid = (ix * DV_NECK_GRID_DIM + iy) * DV_NECK_GRID_DIM + iz;
                        for (int32_t p = offsets[cid]; p < offsets[cid + 1]; ++p) {
                            int32_t li = grid_items[p];
                            float dx = v0[3 * li + 0] - qx;
                            float dy = v0[3 * li + 1] - qy;
                            float dz = v0[3 * li + 2] - qz;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 <= best_d2) {
                                best_d2 = d2;
                                best_li = li;
                            }
                        }
                    }
                }
            }
            matched_idx[c_i] = best_li;
            if (best_li >= 0) ++kept;
        }

        /* Deduplicate active neck vertices (<= 204) for sparse finite-diff LBS Jacobian */
        int32_t sub_global[204];
        int32_t cloud_slot[200];
        int32_t anch_slot[4];
        int n_sub = 0;
        if (kept >= 8) {
            for (int c_i = 0; c_i < n_cloud; ++c_i) {
                int32_t li = matched_idx[c_i];
                if (li < 0) {
                    cloud_slot[c_i] = -1;
                    continue;
                }
                int32_t g = prof->neck_indices[li];
                int slot = -1;
                for (int s = 0; s < n_sub; ++s) {
                    if (sub_global[s] == g) { slot = s; break; }
                }
                if (slot < 0) {
                    slot = n_sub;
                    sub_global[n_sub++] = g;
                }
                cloud_slot[c_i] = slot;
            }
        }
        for (int a = 0; a < n_anch_tgts; ++a) {
            int32_t g = prof->neck_indices[anch_tgts[a].local_idx];
            int slot = -1;
            for (int s = 0; s < n_sub; ++s) {
                if (sub_global[s] == g) { slot = s; break; }
            }
            if (slot < 0) {
                slot = n_sub;
                sub_global[n_sub++] = g;
            }
            anch_slot[a] = slot;
        }

        float v1[204 * 3], v2[204 * 3], v3[204 * 3];
        if (n_sub > 0) {
            float rvx[3] = {rv0[0] + eps, rv0[1], rv0[2]};
            float rvy[3] = {rv0[0], rv0[1] + eps, rv0[2]};
            float rvz[3] = {rv0[0], rv0[1], rv0[2] + eps};
            dv_eval_5joint_lbs_subset(prof, sub_global, n_sub, rvx, NULL, v1, NULL);
            dv_eval_5joint_lbs_subset(prof, sub_global, n_sub, rvy, NULL, v2, NULL);
            dv_eval_5joint_lbs_subset(prof, sub_global, n_sub, rvz, NULL, v3, NULL);
        }

        double H[9] = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
        double rhs[3] = {-8.0 * rotvec_out[0], -8.0 * rotvec_out[1], -8.0 * rotvec_out[2]};
        double inv_eps = 1.0 / (double)eps;

        if (kept >= 8) {
            const float *vp[3] = {v1, v2, v3};
            for (int c_i = 0; c_i < n_cloud; ++c_i) {
                int32_t li = matched_idx[c_i];
                int slot = cloud_slot[c_i];
                if (li < 0 || slot < 0) continue;
                double J[3][3], res[3];
                for (int coord = 0; coord < 3; ++coord) {
                    res[coord] = neck_head[c_i][coord] - (double)v0[3 * li + coord];
                    for (int ax = 0; ax < 3; ++ax) {
                        J[coord][ax] = ((double)vp[ax][3 * slot + coord] - (double)v0[3 * li + coord]) * inv_eps;
                    }
                }
                for (int r = 0; r < 3; ++r) {
                    for (int k = 0; k < 3; ++k) {
                        rhs[r] += J[k][r] * res[k];
                        for (int col = 0; col < 3; ++col) H[r * 3 + col] += J[k][r] * J[k][col];
                    }
                }
            }
        }

        const float *vp[3] = {v1, v2, v3};
        for (int a = 0; a < n_anch_tgts; ++a) {
            int32_t li = anch_tgts[a].local_idx;
            int slot = anch_slot[a];
            double wt = anch_tgts[a].conf * 6.0;
            double J[3][3], res[3];
            for (int coord = 0; coord < 3; ++coord) {
                res[coord] = anch_tgts[a].tgt[coord] - (double)v0[3 * li + coord];
                for (int ax = 0; ax < 3; ++ax) {
                    J[coord][ax] = ((double)vp[ax][3 * slot + coord] - (double)v0[3 * li + coord]) * inv_eps;
                }
            }
            for (int r = 0; r < 3; ++r) {
                for (int k = 0; k < 3; ++k) {
                    rhs[r] += wt * J[k][r] * res[k];
                    for (int col = 0; col < 3; ++col) H[r * 3 + col] += wt * J[k][r] * J[k][col];
                }
            }
        }

        double delta[3];
        if (dv_solve_linear_k(3, H, rhs, delta) != 0) {
            break;
        }
        for (int ax = 0; ax < 3; ++ax) {
            double v = rotvec_out[ax] + delta[ax];
            if (v < -0.75) v = -0.75;
            if (v > 0.75) v = 0.75;
            rotvec_out[ax] = v;
        }
        if (sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]) < 1e-3) {
            break;
        }
    }

    free(v0);
    free(grid_items);
}

int dv_track_stereo(
    const dv_head_profile_t *prof,
    const dv_track_input_t *in,
    dv_track_output_t *out
) {
    if (!prof || !in || !out) {
        return -1;
    }
    double t0 = dv_now_ms();
    memset(out, 0, sizeof(*out));

    float src_buf[DV_NUM_MP468 + DV_NUM_ANCHORS][3];
    float dst_buf[DV_NUM_MP468 + DV_NUM_ANCHORS][3];
    double w_buf[DV_NUM_MP468 + DV_NUM_ANCHORS];
    int n_corr = 0;

    if (in->mp468_xyz_mm && in->mp468_valid) {
        for (int i = 0; i < DV_NUM_MP468; ++i) {
            if (!in->mp468_valid[i]) continue;
            src_buf[n_corr][0] = prof->canonical_mm_468[i][0];
            src_buf[n_corr][1] = prof->canonical_mm_468[i][1];
            src_buf[n_corr][2] = prof->canonical_mm_468[i][2];
            dst_buf[n_corr][0] = in->mp468_xyz_mm[3 * i + 0];
            dst_buf[n_corr][1] = in->mp468_xyz_mm[3 * i + 1];
            dst_buf[n_corr][2] = in->mp468_xyz_mm[3 * i + 2];
            w_buf[n_corr] = 1.0;
            ++n_corr;
        }
    }

    if (in->anchor_xyz_mm && in->anchor_conf) {
        for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
            /* Match FullHeadTracker: exclude neck_* anchors from rigid skull solve */
            if (a >= DV_ANC_NECK_FRONT) continue;
            float cf = in->anchor_conf[a];
            int32_t v_idx = prof->anchor_vertex_idx[a];
            if (cf <= 0.0f || v_idx < 0 || (uint32_t)v_idx >= prof->num_vertices) continue;
            src_buf[n_corr][0] = prof->v_personalized_mm[3 * v_idx + 0];
            src_buf[n_corr][1] = prof->v_personalized_mm[3 * v_idx + 1];
            src_buf[n_corr][2] = prof->v_personalized_mm[3 * v_idx + 2];
            dst_buf[n_corr][0] = in->anchor_xyz_mm[3 * a + 0];
            dst_buf[n_corr][1] = in->anchor_xyz_mm[3 * a + 1];
            dst_buf[n_corr][2] = in->anchor_xyz_mm[3 * a + 2];
            double wt = (cf < 0.1f ? 0.1 : (double)cf) * 2.5;
            w_buf[n_corr] = wt;
            ++n_corr;
        }
    }

    if (n_corr < 3) {
        return -2;
    }

    double R[9], t[3];
    if (dv_weighted_rigid(&src_buf[0][0], &dst_buf[0][0], w_buf, n_corr, R, t) != 0) {
        return -3;
    }

    double err_sorted[DV_NUM_MP468 + DV_NUM_ANCHORS];
    double err_raw[DV_NUM_MP468 + DV_NUM_ANCHORS];
    double w_irls[DV_NUM_MP468 + DV_NUM_ANCHORS];
    for (int it = 0; it < 3; ++it) {
        for (int i = 0; i < n_corr; ++i) {
            double sx = src_buf[i][0], sy = src_buf[i][1], sz = src_buf[i][2];
            double dx = (R[0] * sx + R[1] * sy + R[2] * sz + t[0]) - (double)dst_buf[i][0];
            double dy = (R[3] * sx + R[4] * sy + R[5] * sz + t[1]) - (double)dst_buf[i][1];
            double dz = (R[6] * sx + R[7] * sy + R[8] * sz + t[2]) - (double)dst_buf[i][2];
            double e = sqrt(dx * dx + dy * dy + dz * dz);
            err_raw[i] = e;
            err_sorted[i] = e;
        }
        qsort(err_sorted, (size_t)n_corr, sizeof(double), cmp_double_asc);
        double med = (n_corr & 1) ? err_sorted[n_corr / 2]
                                  : 0.5 * (err_sorted[n_corr / 2 - 1] + err_sorted[n_corr / 2]);
        double cutoff = 2.0 * med;
        if (cutoff < 3.5) cutoff = 3.5;
        for (int i = 0; i < n_corr; ++i) {
            double scale = (err_raw[i] > cutoff) ? (cutoff / err_raw[i]) : 1.0;
            w_irls[i] = w_buf[i] * scale;
        }
        if (dv_weighted_rigid(&src_buf[0][0], &dst_buf[0][0], w_irls, n_corr, R, t) != 0) {
            break;
        }
    }

    if (in->skull_surface_mm && in->n_skull_surf >= 20) {
        icp_polish_skull(prof, in->skull_surface_mm, in->n_skull_surf, R, t);
    }

    double neck_rv[3];
    estimate_neck_rot(prof, in, R, t, neck_rv);
    float neck_rv_f[3] = {(float)neck_rv[0], (float)neck_rv[1], (float)neck_rv[2]};

    int32_t valid_anc_verts[DV_NUM_ANCHORS];
    int valid_anc_map[DV_NUM_ANCHORS];
    int n_valid_anc = 0;
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
        if (prof->anchor_vertex_idx[a] >= 0) {
            valid_anc_verts[n_valid_anc] = prof->anchor_vertex_idx[a];
            valid_anc_map[n_valid_anc] = a;
            ++n_valid_anc;
        }
    }
    float anc_head[DV_NUM_ANCHORS][3];
    float joints_head[DV_NUM_JOINTS][3];
    dv_eval_5joint_lbs_subset(prof, valid_anc_verts, n_valid_anc, neck_rv_f, NULL, &anc_head[0][0], joints_head);

    for (int i = 0; i < 9; ++i) out->R[i] = (float)R[i];
    for (int i = 0; i < 3; ++i) {
        out->t_mm[i] = (float)t[i];
        out->neck_rotvec[i] = neck_rv_f[i];
    }

    for (int k = 0; k < n_valid_anc; ++k) {
        int a = valid_anc_map[k];
        double hx = anc_head[k][0], hy = anc_head[k][1], hz = anc_head[k][2];
        out->anchors_cam_mm[a][0] = (float)(R[0] * hx + R[1] * hy + R[2] * hz + t[0]);
        out->anchors_cam_mm[a][1] = (float)(R[3] * hx + R[4] * hy + R[5] * hz + t[1]);
        out->anchors_cam_mm[a][2] = (float)(R[6] * hx + R[7] * hy + R[8] * hz + t[2]);
    }

    for (int e = 0; e < 2; ++e) {
        int j = (e == 0) ? 3 : 4;
        double hx = joints_head[j][0], hy = joints_head[j][1], hz = joints_head[j][2];
        out->eye_keepout_cam_mm[e][0] = (float)(R[0] * hx + R[1] * hy + R[2] * hz + t[0]);
        out->eye_keepout_cam_mm[e][1] = (float)(R[3] * hx + R[4] * hy + R[5] * hz + t[1]);
        out->eye_keepout_cam_mm[e][2] = (float)(R[6] * hx + R[7] * hy + R[8] * hz + t[2]);
        out->eye_keepout_cam_mm[e][3] = prof->eye_keepout_spheres_mm[e][3];
    }

    /* Exact match to dualvision.canonical_assets.compute_face_angles */
    const double rad2deg = 180.0 / M_PI;
    double sy = hypot(R[0], R[3]);
    double yaw_deg, pitch_deg, roll_deg;
    if (sy < 1e-6) {
        yaw_deg = 0.0;
        pitch_deg = atan2(R[7], R[8]) * rad2deg;
        roll_deg = 0.0;
    } else {
        yaw_deg = atan2(-R[6], sy) * rad2deg;
        pitch_deg = atan2(R[7], R[8]) * rad2deg;
        roll_deg = atan2(R[3], R[0]) * rad2deg;
    }
    double c_off = -R[8];
    if (c_off < -1.0) c_off = -1.0; else if (c_off > 1.0) c_off = 1.0;
    double off_deg = acos(c_off) * rad2deg;
    double t_norm = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    double obl_deg = 0.0, bear_deg = 0.0;
    if (t_norm >= 1e-6) {
        double cos_o = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]) / t_norm;
        if (cos_o < -1.0) cos_o = -1.0; else if (cos_o > 1.0) cos_o = 1.0;
        obl_deg = acos(cos_o) * rad2deg;
        bear_deg = atan2(t[0], t[2]) * rad2deg;
    }

    out->yaw_deg = (float)yaw_deg;
    out->pitch_deg = (float)pitch_deg;
    out->roll_deg = (float)roll_deg;
    out->oblique_deg = (float)obl_deg;
    out->off_axis_deg = (float)off_deg;
    out->bearing_deg = (float)bear_deg;
    if (yaw_deg > 40.0) {
        out->regime = DV_REGIME_PROFILE_LEFT;
    } else if (yaw_deg < -40.0) {
        out->regime = DV_REGIME_PROFILE_RIGHT;
    } else {
        out->regime = DV_REGIME_FRONTAL;
    }
    out->latency_ms = dv_now_ms() - t0;
    return 0;
}

float dv_eye_safety_clearance_mm(
    const dv_track_output_t *out,
    const float target_cam_mm[3]
) {
    if (!out || !target_cam_mm) {
        return -1000.0f;
    }
    double px = (double)target_cam_mm[0];
    double py = (double)target_cam_mm[1];
    double pz = (double)target_cam_mm[2];
    double p_dot = px * px + py * py + pz * pz;
    double min_clear = 1e9;
    for (int e = 0; e < 2; ++e) {
        double cx = (double)out->eye_keepout_cam_mm[e][0];
        double cy = (double)out->eye_keepout_cam_mm[e][1];
        double cz = (double)out->eye_keepout_cam_mm[e][2];
        double rad = (double)out->eye_keepout_cam_mm[e][3];
        /* Closest distance along LED/camera ray segment [0, target] AND at target point */
        double u = (p_dot > 1e-9) ? ((cx * px + cy * py + cz * pz) / p_dot) : 0.0;
        if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
        double qx = u * px - cx;
        double qy = u * py - cy;
        double qz = u * pz - cz;
        double clear = sqrt(qx * qx + qy * qy + qz * qz) - rad;
        if (clear < min_clear) min_clear = clear;
    }
    return (float)min_clear;
}
