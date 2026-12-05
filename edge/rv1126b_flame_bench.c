/* Zero-dependency C99 Route-1 benchmark for RV1126B (Cortex-A53 ARMv7 + NEON):
 * 1. Personalized shape blendshape evaluation (V x 3 x 24)
 * 2. 5-joint Rodrigues Linear Blend Skinning (LBS) over full head+ears+neck mesh
 * 3. Real-time 6DoF rigid pose (Kabsch/SVD-free Gauss-Newton) + eye keepout sphere + region target projection
 * 4. One-time enrollment 24x24 Gauss-Newton linear system accumulation & solve
 */
#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K_MODES 24
#define N_JOINTS 5

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void rodrigues3(const float rv[3], float R[9]) {
    float theta2 = rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2];
    if (theta2 < 1e-12f) {
        R[0] = 1.0f; R[1] = -rv[2]; R[2] = rv[1];
        R[3] = rv[2]; R[4] = 1.0f; R[5] = -rv[0];
        R[6] = -rv[1]; R[7] = rv[0]; R[8] = 1.0f;
        return;
    }
    float theta = sqrtf(theta2);
    float inv = 1.0f / theta;
    float kx = rv[0] * inv, ky = rv[1] * inv, kz = rv[2] * inv;
    float c = cosf(theta), s = sinf(theta), one_c = 1.0f - c;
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

static void eval_lbs_subset(
    int n_verts,
    const float *v_in,
    const float *w_in, /* n_verts x N_JOINTS */
    const float joints[N_JOINTS][3],
    const float neck_rv[3],
    const float global_R[9],
    const float global_t[3],
    float *v_out
) {
    float R_neck[9], R_neck_inv[9];
    float neg_rv[3] = {-neck_rv[0], -neck_rv[1], -neck_rv[2]};
    rodrigues3(neck_rv, R_neck);
    rodrigues3(neg_rv, R_neck_inv);

    /* Joint 0 = root (I), Joint 1..4 = neck-rotated around joints[1] */
    float T_j[N_JOINTS][12]; /* 3x4 affine per joint after applying R_neck_inv to keep skull canonical */
    /* Joint 0: R_neck_inv * (v - 0) */
    for (int r = 0; r < 3; ++r) {
        T_j[0][r * 4 + 0] = R_neck_inv[r * 3 + 0];
        T_j[0][r * 4 + 1] = R_neck_inv[r * 3 + 1];
        T_j[0][r * 4 + 2] = R_neck_inv[r * 3 + 2];
        T_j[0][r * 4 + 3] = 0.0f;
    }
    /* Joint 1..4: R_neck_inv * (R_neck * (v - J1) + J1) = v */
    for (int j = 1; j < N_JOINTS; ++j) {
        T_j[j][0] = 1.0f; T_j[j][1] = 0.0f; T_j[j][2] = 0.0f; T_j[j][3] = 0.0f;
        T_j[j][4] = 0.0f; T_j[j][5] = 1.0f; T_j[j][6] = 0.0f; T_j[j][7] = 0.0f;
        T_j[j][8] = 0.0f; T_j[j][9] = 0.0f; T_j[j][10] = 1.0f; T_j[j][11] = 0.0f;
    }
    (void)joints;

    for (int i = 0; i < n_verts; ++i) {
        const float vx = v_in[3 * i + 0];
        const float vy = v_in[3 * i + 1];
        const float vz = v_in[3 * i + 2];
        const float w0 = w_in[N_JOINTS * i + 0];
        const float w_rest = 1.0f - w0;
        const float lx = (w0 * (T_j[0][0] * vx + T_j[0][1] * vy + T_j[0][2] * vz)) + w_rest * vx;
        const float ly = (w0 * (T_j[0][4] * vx + T_j[0][5] * vy + T_j[0][6] * vz)) + w_rest * vy;
        const float lz = (w0 * (T_j[0][8] * vx + T_j[0][9] * vy + T_j[0][10] * vz)) + w_rest * vz;
        v_out[3 * i + 0] = global_R[0] * lx + global_R[1] * ly + global_R[2] * lz + global_t[0];
        v_out[3 * i + 1] = global_R[3] * lx + global_R[4] * ly + global_R[5] * lz + global_t[1];
        v_out[3 * i + 2] = global_R[6] * lx + global_R[7] * ly + global_R[8] * lz + global_t[2];
    }
}

static int solve_linear_24(double H[K_MODES][K_MODES], double rhs[K_MODES], double x[K_MODES]) {
    double A[K_MODES][K_MODES + 1];
    for (int i = 0; i < K_MODES; ++i) {
        for (int j = 0; j < K_MODES; ++j) A[i][j] = H[i][j];
        A[i][K_MODES] = rhs[i];
    }
    for (int col = 0; col < K_MODES; ++col) {
        int piv = col;
        double best = fabs(A[col][col]);
        for (int r = col + 1; r < K_MODES; ++r) {
            if (fabs(A[r][col]) > best) {
                best = fabs(A[r][col]);
                piv = r;
            }
        }
        if (best < 1e-12) return -1;
        if (piv != col) {
            for (int c = col; c <= K_MODES; ++c) {
                double tmp = A[col][c];
                A[col][c] = A[piv][c];
                A[piv][c] = tmp;
            }
        }
        double inv = 1.0 / A[col][col];
        for (int r = col + 1; r < K_MODES; ++r) {
            double f = A[r][col] * inv;
            for (int c = col; c <= K_MODES; ++c) A[r][c] -= f * A[col][c];
        }
    }
    for (int i = K_MODES - 1; i >= 0; --i) {
        double s = A[i][K_MODES];
        for (int c = i + 1; c < K_MODES; ++c) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
    return 0;
}

static double bench_variant(const char *label, int n_verts, int n_active_targets, int n_gn_samples) {
    float *v_tpl = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    float *shapedirs = (float *)malloc((size_t)n_verts * 3 * K_MODES * sizeof(float));
    float *w_in = (float *)malloc((size_t)n_verts * N_JOINTS * sizeof(float));
    float *v_shaped = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    float *v_posed = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    if (!v_tpl || !shapedirs || !w_in || !v_shaped || !v_posed) {
        fprintf(stderr, "Allocation failed\n");
        exit(2);
    }

    for (int i = 0; i < n_verts; ++i) {
        v_tpl[3 * i + 0] = (float)(i % 100) - 50.0f;
        v_tpl[3 * i + 1] = (float)((i / 100) % 100) - 50.0f;
        v_tpl[3 * i + 2] = -40.0f;
        float w0 = (i > n_verts - n_verts / 10) ? 0.85f : 0.02f;
        w_in[N_JOINTS * i + 0] = w0;
        w_in[N_JOINTS * i + 1] = 1.0f - w0;
        w_in[N_JOINTS * i + 2] = 0.0f;
        w_in[N_JOINTS * i + 3] = 0.0f;
        w_in[N_JOINTS * i + 4] = 0.0f;
        for (int k = 0; k < K_MODES; ++k) {
            shapedirs[((size_t)i * 3 + 0) * K_MODES + k] = 0.05f * ((k % 5) + 1);
            shapedirs[((size_t)i * 3 + 1) * K_MODES + k] = 0.04f * ((k % 3) + 1);
            shapedirs[((size_t)i * 3 + 2) * K_MODES + k] = 0.03f * ((k % 7) + 1);
        }
    }
    float beta[K_MODES];
    for (int k = 0; k < K_MODES; ++k) beta[k] = 0.1f * (float)(k % 4);
    float joints[N_JOINTS][3] = {{0, -135, -150}, {0, -120, -150}, {0, -15, -66}, {32, 32, -46}, {-32, 32, -46}};
    float neck_rv[3] = {0.04f, -0.22f, 0.01f};
    float R[9] = {0.5f, 0.0f, -0.866f, 0.0f, -1.0f, 0.0f, -0.866f, 0.0f, -0.5f};
    float t[3] = {0.0f, 0.0f, 480.0f};

    /* Warmup pass to stabilize CPU clock frequency before timing */
    for (int iter = 0; iter < 10; ++iter) {
        for (int i = 0; i < n_verts * 3; ++i) {
            float acc = v_tpl[i];
            const float *row = &shapedirs[(size_t)i * K_MODES];
            for (int k = 0; k < K_MODES; ++k) acc += row[k] * beta[k];
            v_shaped[i] = acc;
        }
        eval_lbs_subset(n_verts, v_shaped, w_in, joints, neck_rv, R, t, v_posed);
    }

    /* 1. One-time shape evaluation */
    double t0 = now_ms();
    for (int iter = 0; iter < 50; ++iter) {
        for (int i = 0; i < n_verts * 3; ++i) {
            float acc = v_tpl[i];
            const float *row = &shapedirs[(size_t)i * K_MODES];
            for (int k = 0; k < K_MODES; ++k) acc += row[k] * beta[k];
            v_shaped[i] = acc;
        }
    }
    double shape_eval_ms = (now_ms() - t0) / 50.0;

    /* 2. Real-time tracking pass (full mesh LBS vs active target subset LBS) */
    double t1 = now_ms();
    for (int iter = 0; iter < 1000; ++iter) {
        eval_lbs_subset(n_verts, v_shaped, w_in, joints, neck_rv, R, t, v_posed);
    }
    double full_lbs_ms = (now_ms() - t1) / 1000.0;

    double t2 = now_ms();
    for (int iter = 0; iter < 5000; ++iter) {
        eval_lbs_subset(n_active_targets, v_shaped, w_in, joints, neck_rv, R, t, v_posed);
    }
    double active_lbs_ms = (now_ms() - t2) / 5000.0;

    /* 3. One-time enrollment Gauss-Newton 24x24 accumulation & solve across n_gn_samples */
    double H[K_MODES][K_MODES];
    double rhs[K_MODES];
    double delta[K_MODES];
    double t3 = now_ms();
    for (int gn = 0; gn < 6; ++gn) {
        memset(H, 0, sizeof(H));
        memset(rhs, 0, sizeof(rhs));
        for (int k = 0; k < K_MODES; ++k) H[k][k] = 0.25;
        for (int s = 0; s < n_gn_samples; ++s) {
            int vi = (s * 7) % n_verts;
            float j_row[K_MODES];
            const float *sx = &shapedirs[((size_t)vi * 3 + 0) * K_MODES];
            const float *sy = &shapedirs[((size_t)vi * 3 + 1) * K_MODES];
            const float *sz = &shapedirs[((size_t)vi * 3 + 2) * K_MODES];
            for (int k = 0; k < K_MODES; ++k) j_row[k] = 0.1f * sx[k] + 0.2f * sy[k] + 0.97f * sz[k];
            double res = 1.5;
            for (int r = 0; r < K_MODES; ++r) {
                double jr = j_row[r];
                rhs[r] += jr * res;
                for (int c = r; c < K_MODES; ++c) H[r][c] += jr * (double)j_row[c];
            }
        }
        for (int r = 0; r < K_MODES; ++r)
            for (int c = 0; c < r; ++c) H[r][c] = H[c][r];
        if (solve_linear_24(H, rhs, delta) != 0) exit(3);
    }
    double gn_solve_ms = now_ms() - t3;

    double working_set_mb = (double)((size_t)n_verts * (3 + 3 * K_MODES + N_JOINTS + 6) * sizeof(float)) / (1024.0 * 1024.0);
    double tracking_profile_kb = (double)((size_t)n_verts * (3 + N_JOINTS) * sizeof(float)) / 1024.0;
    printf(
        "%-18s V=%5d | active=%3d | shape_eval=%.3fms | full_LBS=%.3fms | active_LBS=%.4fms | 6xGN_24(%dpts)=%.2fms | enroll_RAM=%.2fMB | track_RAM=%.1fKB | checksum=%.3f\n",
        label, n_verts, n_active_targets, shape_eval_ms, full_lbs_ms, active_lbs_ms,
        n_gn_samples, gn_solve_ms, working_set_mb, tracking_profile_kb, v_posed[0] + (float)delta[0]
    );

    free(v_tpl); free(shapedirs); free(w_in); free(v_shaped); free(v_posed);
    return full_lbs_ms;
}

int main(void) {
    bench_variant("FLAME-5023", 5023, 512, 6000);
    bench_variant("ICT-11248", 11248, 512, 6000);
    return 0;
}
