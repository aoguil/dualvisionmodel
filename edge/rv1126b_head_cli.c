#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include "rv1126b_head_enroll.h"
#include "rv1126b_head_runtime.h"
#include "rv1126b_stereo_math.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DV_2D_MAGIC0 'D'
#define DV_2D_MAGIC1 'V'
#define DV_2D_MAGIC2 '2'
#define DV_2D_MAGIC3 'D'
#define DV_2D_VERSION 1u

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t read_i32_le(const uint8_t *p) {
    return (int32_t)read_u32_le(p);
}

static long get_peak_rss_kb(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        long hwm = -1;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "VmHWM:", 6) == 0) {
                hwm = atol(line + 6);
                break;
            }
        }
        fclose(f);
        if (hwm > 0) return hwm;
    }
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return ru.ru_maxrss;
    }
    return 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (long)(ru.ru_maxrss / 1024L);
    }
    return 0;
#endif
}

static const char *regime_name(int32_t r) {
    if (r == DV_REGIME_PROFILE_LEFT) return "profile_left";
    if (r == DV_REGIME_PROFILE_RIGHT) return "profile_right";
    return "frontal";
}

typedef struct dvob_parsed {
    uint8_t *raw;
    uint32_t n_views;
    int32_t *pair_ids;
    dv_track_input_t *inputs;
} dvob_parsed_t;

static void dvob_free(dvob_parsed_t *p) {
    if (!p) return;
    free(p->raw);
    free(p->pair_ids);
    free(p->inputs);
    memset(p, 0, sizeof(*p));
}

static int dvob_load(const char *obs_path, dvob_parsed_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(obs_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsize_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsize_l < 16) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsize_l);
    if (!buf || fread(buf, 1, (size_t)fsize_l, fp) != (size_t)fsize_l) {
        free(buf); fclose(fp); return -2;
    }
    fclose(fp);
    if (buf[0] != DV_OBS_MAGIC0 || buf[1] != DV_OBS_MAGIC1 ||
        buf[2] != DV_OBS_MAGIC2 || buf[3] != DV_OBS_MAGIC3 ||
        read_u32_le(buf + 4) != DV_OBS_VERSION) {
        free(buf); return -3;
    }
    uint32_t n_views = read_u32_le(buf + 8);
    if (n_views == 0 || n_views > 256) { free(buf); return -4; }

    int32_t *pids = (int32_t *)malloc((size_t)n_views * sizeof(int32_t));
    dv_track_input_t *inps = (dv_track_input_t *)calloc(n_views, sizeof(dv_track_input_t));
    if (!pids || !inps) {
        free(buf); free(pids); free(inps); return -5;
    }

    size_t off = 16;
    for (uint32_t v = 0; v < n_views; ++v) {
        if (off + 16 > (size_t)fsize_l) { free(buf); free(pids); free(inps); return -6; }
        pids[v] = read_i32_le(buf + off); off += 4;
        uint32_t has_mp468 = read_u32_le(buf + off); off += 4;
        uint32_t n_skull_surf = read_u32_le(buf + off); off += 4;
        uint32_t n_neck_surf = read_u32_le(buf + off); off += 4;
        size_t need = DV_NUM_MP468 + DV_NUM_MP468 * 12 + DV_NUM_ANCHORS * 4 + DV_NUM_ANCHORS * 12 +
                      (size_t)n_skull_surf * 12 + (size_t)n_neck_surf * 12;
        if (off + need > (size_t)fsize_l) { free(buf); free(pids); free(inps); return -7; }
        const uint8_t *mp_valid = buf + off; off += DV_NUM_MP468;
        const float *mp_xyz = (const float *)(buf + off); off += DV_NUM_MP468 * 12;
        const float *anc_conf = (const float *)(buf + off); off += DV_NUM_ANCHORS * 4;
        const float *anc_xyz = (const float *)(buf + off); off += DV_NUM_ANCHORS * 12;
        const float *skull_surf = n_skull_surf > 0 ? (const float *)(buf + off) : NULL;
        off += (size_t)n_skull_surf * 12;
        const float *neck_surf = n_neck_surf > 0 ? (const float *)(buf + off) : NULL;
        off += (size_t)n_neck_surf * 12;

        inps[v].mp468_xyz_mm = has_mp468 ? mp_xyz : NULL;
        inps[v].mp468_valid = has_mp468 ? mp_valid : NULL;
        inps[v].anchor_xyz_mm = anc_xyz;
        inps[v].anchor_conf = anc_conf;
        inps[v].skull_surface_mm = skull_surf;
        inps[v].n_skull_surf = (int32_t)n_skull_surf;
        inps[v].neck_surface_mm = neck_surf;
        inps[v].n_neck_surf = (int32_t)n_neck_surf;
    }

    out->raw = buf;
    out->n_views = n_views;
    out->pair_ids = pids;
    out->inputs = inps;
    return 0;
}

static int run_bench_mode(const char *profile_path, int track_iters) {
    dv_head_profile_t prof;
    double t_load0 = dv_now_ms();
    int rc = dv_head_profile_load(profile_path, &prof);
    double load_ms = dv_now_ms() - t_load0;
    if (rc != 0) {
        fprintf(stderr, "Failed to load profile %s (rc=%d)\n", profile_path, rc);
        return 2;
    }

    int32_t subset_n = prof.num_vertices < 512 ? (int32_t)prof.num_vertices : 512;
    int32_t *sub_idx = (int32_t *)malloc((size_t)subset_n * sizeof(int32_t));
    float *v_sub_out = (float *)malloc((size_t)subset_n * 3 * sizeof(float));
    float *v_full_out = (float *)malloc((size_t)prof.num_vertices * 3 * sizeof(float));
    if (!sub_idx || !v_sub_out || !v_full_out) {
        free(sub_idx); free(v_sub_out); free(v_full_out);
        dv_head_profile_free(&prof);
        return 3;
    }
    for (int32_t i = 0; i < subset_n; ++i) sub_idx[i] = i;
    float neck_rv[3] = {0.05f, -0.22f, 0.0f};
    float joints_out[DV_NUM_JOINTS][3];

    for (int i = 0; i < 20; ++i) {
        dv_eval_5joint_lbs_subset(&prof, sub_idx, subset_n, neck_rv, NULL, v_sub_out, joints_out);
        dv_eval_5joint_lbs_subset(&prof, NULL, (int32_t)prof.num_vertices, neck_rv, NULL, v_full_out, joints_out);
    }

    double t0 = dv_now_ms();
    for (int i = 0; i < 1000; ++i) {
        dv_eval_5joint_lbs_subset(&prof, sub_idx, subset_n, neck_rv, NULL, v_sub_out, joints_out);
    }
    double active_lbs_512_ms = (dv_now_ms() - t0) / 1000.0;

    double t1 = dv_now_ms();
    for (int i = 0; i < 200; ++i) {
        dv_eval_5joint_lbs_subset(&prof, NULL, (int32_t)prof.num_vertices, neck_rv, NULL, v_full_out, joints_out);
    }
    double full_lbs_ms = (dv_now_ms() - t1) / 200.0;

    float mp468_front[DV_NUM_MP468][3];
    uint8_t valid_front[DV_NUM_MP468];
    float anc_front[DV_NUM_ANCHORS][3];
    float conf_front[DV_NUM_ANCHORS];
    float skull_front[300][3];
    float neck_front[120][3];

    for (int i = 0; i < DV_NUM_MP468; ++i) {
        valid_front[i] = 1;
        mp468_front[i][0] = prof.canonical_mm_468[i][0];
        mp468_front[i][1] = -prof.canonical_mm_468[i][1];
        mp468_front[i][2] = 480.0f - prof.canonical_mm_468[i][2];
    }
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
        int32_t vi = prof.anchor_vertex_idx[a];
        if (vi >= 0) {
            conf_front[a] = 0.92f;
            anc_front[a][0] = prof.v_personalized_mm[3 * vi + 0];
            anc_front[a][1] = -prof.v_personalized_mm[3 * vi + 1];
            anc_front[a][2] = 480.0f - prof.v_personalized_mm[3 * vi + 2];
        } else {
            conf_front[a] = 0.0f;
            memset(anc_front[a], 0, 12);
        }
    }
    int n_sk_f = 0;
    int32_t sk_step = prof.n_skull / 300;
    if (sk_step < 1) sk_step = 1;
    for (int32_t s = 0; s < prof.n_skull && n_sk_f < 300; s += sk_step) {
        int32_t vi = prof.skull_indices[s];
        skull_front[n_sk_f][0] = prof.v_personalized_mm[3 * vi + 0];
        skull_front[n_sk_f][1] = -prof.v_personalized_mm[3 * vi + 1];
        skull_front[n_sk_f][2] = 480.0f - prof.v_personalized_mm[3 * vi + 2];
        ++n_sk_f;
    }
    int n_nk_f = 0;
    int32_t nk_step = prof.n_neck / 120;
    if (nk_step < 1) nk_step = 1;
    for (int32_t s = 0; s < prof.n_neck && n_nk_f < 120; s += nk_step) {
        int32_t vi = prof.neck_indices[s];
        neck_front[n_nk_f][0] = prof.v_personalized_mm[3 * vi + 0];
        neck_front[n_nk_f][1] = -prof.v_personalized_mm[3 * vi + 1];
        neck_front[n_nk_f][2] = 480.0f - prof.v_personalized_mm[3 * vi + 2];
        ++n_nk_f;
    }

    dv_track_input_t in_front_dense = {
        &mp468_front[0][0], valid_front,
        &anc_front[0][0], conf_front,
        &skull_front[0][0], n_sk_f,
        &neck_front[0][0], n_nk_f
    };
    dv_track_input_t in_front_fast = {
        &mp468_front[0][0], valid_front,
        &anc_front[0][0], conf_front,
        NULL, 0, NULL, 0
    };

    uint8_t valid_prof[DV_NUM_MP468];
    memset(valid_prof, 0, sizeof(valid_prof));
    float anc_prof[DV_NUM_ANCHORS][3];
    float conf_prof[DV_NUM_ANCHORS];
    float skull_prof[300][3];
    float neck_prof[120][3];
    const float th = 80.0f * (float)M_PI / 180.0f;
    const float c80 = cosf(th), s80 = sinf(th);
    #define ROT_Y80(x, y, z, ox, oy, oz) do { \
        float rx = c80 * (x) + s80 * (z); \
        float ry = (y); \
        float rz = -s80 * (x) + c80 * (z); \
        (ox) = rx; (oy) = -ry; (oz) = 505.0f - rz; \
    } while (0)
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
        int32_t vi = prof.anchor_vertex_idx[a];
        if (vi >= 0 && (a == DV_ANC_NOSE_TIP || a == DV_ANC_RIGHT_EYE_OUTER || a == DV_ANC_RIGHT_EYE_INNER ||
                        a == DV_ANC_CHIN_MENTON || a == DV_ANC_MOUTH_RIGHT || a == DV_ANC_RIGHT_GONION ||
                        a == DV_ANC_RIGHT_EAR_TRAGUS || a == DV_ANC_RIGHT_EAR_HELIX || a == DV_ANC_NECK_FRONT ||
                        a == DV_ANC_NECK_RIGHT || a == DV_ANC_FOREHEAD_CENTER)) {
            conf_prof[a] = 0.92f;
            ROT_Y80(prof.v_personalized_mm[3 * vi + 0], prof.v_personalized_mm[3 * vi + 1], prof.v_personalized_mm[3 * vi + 2],
                    anc_prof[a][0], anc_prof[a][1], anc_prof[a][2]);
        } else {
            conf_prof[a] = 0.0f;
            memset(anc_prof[a], 0, 12);
        }
    }
    for (int i = 0; i < n_sk_f; ++i) {
        ROT_Y80(skull_front[i][0], -skull_front[i][1], 480.0f - skull_front[i][2],
                skull_prof[i][0], skull_prof[i][1], skull_prof[i][2]);
    }
    for (int i = 0; i < n_nk_f; ++i) {
        ROT_Y80(neck_front[i][0], -neck_front[i][1], 480.0f - neck_front[i][2],
                neck_prof[i][0], neck_prof[i][1], neck_prof[i][2]);
    }
    #undef ROT_Y80

    dv_track_input_t in_prof_dense = {
        NULL, valid_prof,
        &anc_prof[0][0], conf_prof,
        &skull_prof[0][0], n_sk_f,
        &neck_prof[0][0], n_nk_f
    };
    dv_track_input_t in_prof_fast = {
        NULL, valid_prof,
        &anc_prof[0][0], conf_prof,
        NULL, 0, NULL, 0
    };

    dv_track_output_t out_st;
    for (int i = 0; i < 5; ++i) {
        dv_track_stereo(&prof, &in_front_dense, &out_st);
        dv_track_stereo(&prof, &in_prof_dense, &out_st);
        dv_track_stereo(&prof, &in_front_fast, &out_st);
        dv_track_stereo(&prof, &in_prof_fast, &out_st);
    }

    double t2 = dv_now_ms();
    for (int i = 0; i < track_iters; ++i) {
        if (dv_track_stereo(&prof, &in_front_dense, &out_st) != 0) return 4;
    }
    double track_frontal_dense_ms = (dv_now_ms() - t2) / (double)track_iters;

    double t3 = dv_now_ms();
    for (int i = 0; i < track_iters; ++i) {
        if (dv_track_stereo(&prof, &in_prof_dense, &out_st) != 0) return 5;
    }
    double track_profile80_dense_ms = (dv_now_ms() - t3) / (double)track_iters;

    int fast_iters = track_iters * 4;
    double t4 = dv_now_ms();
    for (int i = 0; i < fast_iters; ++i) {
        if (dv_track_stereo(&prof, &in_front_fast, &out_st) != 0) return 6;
    }
    double track_frontal_fast_ms = (dv_now_ms() - t4) / (double)fast_iters;

    double t5 = dv_now_ms();
    for (int i = 0; i < fast_iters; ++i) {
        if (dv_track_stereo(&prof, &in_prof_fast, &out_st) != 0) return 7;
    }
    double track_profile80_fast_ms = (dv_now_ms() - t5) / (double)fast_iters;

    long rss_kb = get_peak_rss_kb();
    printf("{\n");
    printf("  \"subject_id\": \"%s\",\n", prof.subject_id);
    printf("  \"num_vertices\": %u,\n", prof.num_vertices);
    printf("  \"profile_load_ms\": %.4f,\n", load_ms);
    printf("  \"active_lbs_512_ms\": %.5f,\n", active_lbs_512_ms);
    printf("  \"full_lbs_ms\": %.4f,\n", full_lbs_ms);
    printf("  \"track_frontal_ms\": %.4f,\n", track_frontal_dense_ms);
    printf("  \"track_profile80_ms\": %.4f,\n", track_profile80_dense_ms);
    printf("  \"track_frontal_dense_ms\": %.4f,\n", track_frontal_dense_ms);
    printf("  \"track_profile80_dense_ms\": %.4f,\n", track_profile80_dense_ms);
    printf("  \"track_frontal_fast_ms\": %.4f,\n", track_frontal_fast_ms);
    printf("  \"track_profile80_fast_ms\": %.4f,\n", track_profile80_fast_ms);
    printf("  \"track_iters\": %d,\n", track_iters);
    printf("  \"peak_rss_kb\": %ld,\n", rss_kb);
    printf("  \"checksum\": %.6f\n", out_st.t_mm[2] + v_sub_out[0] + v_full_out[0]);
    printf("}\n");

    free(sub_idx); free(v_sub_out); free(v_full_out);
    dv_head_profile_free(&prof);
    return 0;
}

static int run_verify_mode(const char *profile_path, const char *obs_path) {
    dv_head_profile_t prof;
    int rc = dv_head_profile_load(profile_path, &prof);
    if (rc != 0) {
        fprintf(stderr, "Failed to load profile %s (rc=%d)\n", profile_path, rc);
        return 2;
    }
    dvob_parsed_t dvob;
    if (dvob_load(obs_path, &dvob) != 0) {
        fprintf(stderr, "Failed to parse DVOB %s\n", obs_path);
        dv_head_profile_free(&prof);
        return 3;
    }

    printf("{\n");
    printf("  \"subject_id\": \"%s\",\n", prof.subject_id);
    printf("  \"num_vertices\": %u,\n", prof.num_vertices);
    printf("  \"crc32\": \"0x%08x\",\n", prof.crc32);
    printf("  \"views\": [\n");

    for (uint32_t v = 0; v < dvob.n_views; ++v) {
        dv_track_output_t out;
        for (int w = 0; w < 2; ++w) {
            if (dv_track_stereo(&prof, &dvob.inputs[v], &out) != 0) {
                fprintf(stderr, "dv_track_stereo failed on view %u\n", v);
                dvob_free(&dvob); dv_head_profile_free(&prof);
                return 8;
            }
        }
        double t0 = dv_now_ms();
        const int runs = 10;
        for (int r = 0; r < runs; ++r) {
            dv_track_stereo(&prof, &dvob.inputs[v], &out);
        }
        double mean_ms = (dv_now_ms() - t0) / (double)runs;
        float neck_clr = dv_eye_safety_clearance_mm(&out, out.anchors_cam_mm[DV_ANC_NECK_FRONT]);
        float ear_r_clr = dv_eye_safety_clearance_mm(&out, out.anchors_cam_mm[DV_ANC_RIGHT_EAR_TRAGUS]);

        printf("    {\n");
        printf("      \"pair_id\": %d,\n", dvob.pair_ids[v]);
        printf("      \"regime\": \"%s\",\n", regime_name(out.regime));
        printf("      \"yaw_deg\": %.4f,\n", out.yaw_deg);
        printf("      \"pitch_deg\": %.4f,\n", out.pitch_deg);
        printf("      \"roll_deg\": %.4f,\n", out.roll_deg);
        printf("      \"oblique_deg\": %.4f,\n", out.oblique_deg);
        printf("      \"latency_ms\": %.4f,\n", mean_ms);
        printf("      \"R\": [[%.7f, %.7f, %.7f], [%.7f, %.7f, %.7f], [%.7f, %.7f, %.7f]],\n",
               out.R[0], out.R[1], out.R[2], out.R[3], out.R[4], out.R[5], out.R[6], out.R[7], out.R[8]);
        printf("      \"t_mm\": [%.5f, %.5f, %.5f],\n", out.t_mm[0], out.t_mm[1], out.t_mm[2]);
        printf("      \"neck_rotvec\": [%.6f, %.6f, %.6f],\n", out.neck_rotvec[0], out.neck_rotvec[1], out.neck_rotvec[2]);
        printf("      \"eye_keepout_cam_mm\": [[%.4f, %.4f, %.4f, %.4f], [%.4f, %.4f, %.4f, %.4f]],\n",
               out.eye_keepout_cam_mm[0][0], out.eye_keepout_cam_mm[0][1], out.eye_keepout_cam_mm[0][2], out.eye_keepout_cam_mm[0][3],
               out.eye_keepout_cam_mm[1][0], out.eye_keepout_cam_mm[1][1], out.eye_keepout_cam_mm[1][2], out.eye_keepout_cam_mm[1][3]);
        printf("      \"neck_front_eye_clearance_mm\": %.4f,\n", neck_clr);
        printf("      \"ear_right_eye_clearance_mm\": %.4f,\n", ear_r_clr);
        printf("      \"anchors_cam_mm\": {\n");
        for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
            printf("        \"%s\": [%.4f, %.4f, %.4f]%s\n",
                   dv_anchor_name(a),
                   out.anchors_cam_mm[a][0], out.anchors_cam_mm[a][1], out.anchors_cam_mm[a][2],
                   (a + 1 < DV_NUM_ANCHORS) ? "," : "");
        }
        printf("      }\n");
        printf("    }%s\n", (v + 1 < dvob.n_views) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"peak_rss_kb\": %ld\n", get_peak_rss_kb());
    printf("}\n");

    dvob_free(&dvob);
    dv_head_profile_free(&prof);
    return 0;
}

static int run_enroll_mode(const char *basis_path, const char *obs_path, const char *out_prof_path, const char *subject_id) {
    dv_head_basis_t basis;
    int rc = dv_head_basis_load(basis_path, &basis);
    if (rc != 0) {
        fprintf(stderr, "Failed to load DVHB basis %s (rc=%d)\n", basis_path, rc);
        return 2;
    }
    dvob_parsed_t dvob;
    if (dvob_load(obs_path, &dvob) != 0) {
        fprintf(stderr, "Failed to parse DVOB %s\n", obs_path);
        dv_head_basis_free(&basis);
        return 3;
    }

    dv_enroll_report_t rep;
    rc = dv_enroll_multiview(&basis, dvob.inputs, (int)dvob.n_views, subject_id, out_prof_path, &rep);
    if (rc != 0) {
        fprintf(stderr, "dv_enroll_multiview failed (rc=%d)\n", rc);
        dvob_free(&dvob); dv_head_basis_free(&basis);
        return 4;
    }

    printf("{\n");
    printf("  \"subject_id\": \"%s\",\n", subject_id);
    printf("  \"out_profile_path\": \"%s\",\n", out_prof_path);
    printf("  \"num_views_used\": %u,\n", rep.num_views_used);
    printf("  \"num_shape_modes_used\": %u,\n", rep.num_shape_modes_used);
    printf("  \"outer_iters_run\": %u,\n", rep.outer_iters_run);
    printf("  \"enroll_time_ms\": %.3f,\n", rep.enroll_time_ms);
    printf("  \"anchor_fit_rmse_mm\": %.4f,\n", rep.anchor_fit_rmse_mm);
    printf("  \"surface_fit_rmse_mm\": %.4f,\n", rep.surface_fit_rmse_mm);
    printf("  \"profile_bytes\": %u,\n", rep.profile_bytes);
    printf("  \"profile_crc32\": \"0x%08x\",\n", rep.profile_crc32);
    printf("  \"peak_rss_kb\": %ld,\n", get_peak_rss_kb());
    printf("  \"beta\": [");
    for (uint32_t k = 0; k < rep.num_shape_modes_used; ++k) {
        printf("%.5f%s", rep.beta[k], (k + 1 < rep.num_shape_modes_used) ? ", " : "");
    }
    printf("]\n");
    printf("}\n");

    dvob_free(&dvob);
    dv_head_basis_free(&basis);
    return 0;
}

static int run_track2d_mode(const char *calib_path, const char *profile_path, const char *dv2d_path) {
    dv_stereo_calib_t calib;
    if (dv_stereo_calib_load(calib_path, &calib) != 0) {
        fprintf(stderr, "Failed to load DVSC calib %s\n", calib_path);
        return 2;
    }
    dv_head_profile_t prof;
    if (dv_head_profile_load(profile_path, &prof) != 0) {
        fprintf(stderr, "Failed to load DVHP profile %s\n", profile_path);
        return 3;
    }

    FILE *fp = fopen(dv2d_path, "rb");
    if (!fp) {
        dv_head_profile_free(&prof);
        return 4;
    }
    fseek(fp, 0, SEEK_END);
    long fsize_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsize_l < 16) { fclose(fp); dv_head_profile_free(&prof); return 4; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsize_l);
    if (!buf || fread(buf, 1, (size_t)fsize_l, fp) != (size_t)fsize_l) {
        free(buf); fclose(fp); dv_head_profile_free(&prof); return 4;
    }
    fclose(fp);

    if (buf[0] != DV_2D_MAGIC0 || buf[1] != DV_2D_MAGIC1 ||
        buf[2] != DV_2D_MAGIC2 || buf[3] != DV_2D_MAGIC3 ||
        read_u32_le(buf + 4) != DV_2D_VERSION) {
        free(buf); dv_head_profile_free(&prof);
        return 5;
    }
    uint32_t n_views = read_u32_le(buf + 8);
    size_t view_bytes = 8 + DV_NUM_MP468 + DV_NUM_MP468 * 8 * 2 + DV_NUM_ANCHORS * 4 + DV_NUM_ANCHORS * 8 * 2;
    if (16 + (size_t)n_views * view_bytes > (size_t)fsize_l) {
        free(buf); dv_head_profile_free(&prof);
        return 6;
    }

    printf("{\n");
    printf("  \"subject_id\": \"%s\",\n", prof.subject_id);
    printf("  \"calib_crc32\": \"0x%08x\",\n", calib.crc32);
    printf("  \"views\": [\n");

    size_t off = 16;
    for (uint32_t v = 0; v < n_views; ++v) {
        int32_t pair_id = read_i32_le(buf + off); off += 4;
        uint32_t has_mp468 = read_u32_le(buf + off); off += 4;
        const uint8_t *mp_valid_2d = buf + off; off += DV_NUM_MP468;
        const float *mp_uv0 = (const float *)(buf + off); off += DV_NUM_MP468 * 8;
        const float *mp_uv1 = (const float *)(buf + off); off += DV_NUM_MP468 * 8;
        const float *anc_conf_2d = (const float *)(buf + off); off += DV_NUM_ANCHORS * 4;
        const float *anc_uv0 = (const float *)(buf + off); off += DV_NUM_ANCHORS * 8;
        const float *anc_uv1 = (const float *)(buf + off); off += DV_NUM_ANCHORS * 8;

        uint8_t tri_mp_valid[DV_NUM_MP468];
        float tri_mp_xyz[DV_NUM_MP468 * 3];
        float tri_anc_conf[DV_NUM_ANCHORS];
        float tri_anc_xyz[DV_NUM_ANCHORS * 3];
        dv_track_output_t out;
        int n_mp_tri = 0, n_anc_tri = 0;
        double reproj_sq_sum = 0.0;
        int reproj_cnt = 0;

        double tri_ms_sum = 0.0, trk_ms_sum = 0.0;
        const int runs = 10;
        for (int r = 0; r < runs + 1; ++r) {
            double t0 = dv_now_ms();
            memset(tri_mp_valid, 0, sizeof(tri_mp_valid));
            memset(tri_mp_xyz, 0, sizeof(tri_mp_xyz));
            memset(tri_anc_conf, 0, sizeof(tri_anc_conf));
            memset(tri_anc_xyz, 0, sizeof(tri_anc_xyz));
            int c_mp = 0, c_anc = 0;
            double rsq = 0.0;
            int rcnt = 0;

            if (has_mp468) {
                for (int m = 0; m < DV_NUM_MP468; ++m) {
                    if (!mp_valid_2d[m]) continue;
                    double uv0[2] = {(double)mp_uv0[2 * m + 0], (double)mp_uv0[2 * m + 1]};
                    double uv1[2] = {(double)mp_uv1[2 * m + 0], (double)mp_uv1[2 * m + 1]};
                    double xyz[3], epi = 0.0, rep[2] = {0.0, 0.0};
                    if (dv_triangulate_point(&calib, uv0, uv1, 4.0, 4.0, 50.0, xyz, &epi, rep) == 0) {
                        tri_mp_valid[m] = 1;
                        tri_mp_xyz[3 * m + 0] = (float)xyz[0];
                        tri_mp_xyz[3 * m + 1] = (float)xyz[1];
                        tri_mp_xyz[3 * m + 2] = (float)xyz[2];
                        rsq += 0.5 * (rep[0] * rep[0] + rep[1] * rep[1]);
                        ++rcnt;
                        ++c_mp;
                    }
                }
            }
            for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
                if (anc_conf_2d[a] <= 0.0f) continue;
                double uv0[2] = {(double)anc_uv0[2 * a + 0], (double)anc_uv0[2 * a + 1]};
                double uv1[2] = {(double)anc_uv1[2 * a + 0], (double)anc_uv1[2 * a + 1]};
                double xyz[3], epi = 0.0, rep[2] = {0.0, 0.0};
                if (dv_triangulate_point(&calib, uv0, uv1, 8.0, 6.0, 80.0, xyz, &epi, rep) == 0) {
                    tri_anc_conf[a] = anc_conf_2d[a];
                    tri_anc_xyz[3 * a + 0] = (float)xyz[0];
                    tri_anc_xyz[3 * a + 1] = (float)xyz[1];
                    tri_anc_xyz[3 * a + 2] = (float)xyz[2];
                    rsq += 0.5 * (rep[0] * rep[0] + rep[1] * rep[1]);
                    ++rcnt;
                    ++c_anc;
                }
            }
            double t1 = dv_now_ms();

            dv_track_input_t inp = {
                has_mp468 ? tri_mp_xyz : NULL,
                has_mp468 ? tri_mp_valid : NULL,
                tri_anc_xyz,
                tri_anc_conf,
                NULL, 0, NULL, 0
            };
            if (dv_track_stereo(&prof, &inp, &out) != 0) {
                fprintf(stderr, "dv_track_stereo failed in track2d view %u\n", v);
                free(buf); dv_head_profile_free(&prof);
                return 8;
            }
            double t2 = dv_now_ms();
            if (r > 0) {
                tri_ms_sum += (t1 - t0);
                trk_ms_sum += (t2 - t1);
            }
            n_mp_tri = c_mp;
            n_anc_tri = c_anc;
            reproj_sq_sum = rsq;
            reproj_cnt = rcnt;
        }

        dv_aim_safety_t safe_neck, safe_forehead, safe_ear_r, safe_eye_l;
        dv_compute_aim_safety(&out, out.anchors_cam_mm[DV_ANC_NECK_FRONT], &safe_neck);
        dv_compute_aim_safety(&out, out.anchors_cam_mm[DV_ANC_FOREHEAD_CENTER], &safe_forehead);
        dv_compute_aim_safety(&out, out.anchors_cam_mm[DV_ANC_RIGHT_EAR_TRAGUS], &safe_ear_r);
        dv_compute_aim_safety(&out, out.anchors_cam_mm[DV_ANC_LEFT_EYE_OUTER], &safe_eye_l);
        double tri_ms = tri_ms_sum / (double)runs;
        double trk_ms = trk_ms_sum / (double)runs;

        printf("    {\n");
        printf("      \"pair_id\": %d,\n", pair_id);
        printf("      \"triangulated_mp468\": %d,\n", n_mp_tri);
        printf("      \"triangulated_anchors\": %d,\n", n_anc_tri);
        printf("      \"reproj_rmse_px\": %.4f,\n", reproj_cnt ? sqrt(reproj_sq_sum / (double)reproj_cnt) : 0.0);
        printf("      \"regime\": \"%s\",\n", regime_name(out.regime));
        printf("      \"yaw_deg\": %.4f,\n", out.yaw_deg);
        printf("      \"triangulate_ms\": %.4f,\n", tri_ms);
        printf("      \"track_ms\": %.4f,\n", trk_ms);
        printf("      \"total_ms\": %.4f,\n", tri_ms + trk_ms);
        printf("      \"R\": [[%.7f, %.7f, %.7f], [%.7f, %.7f, %.7f], [%.7f, %.7f, %.7f]],\n",
               out.R[0], out.R[1], out.R[2], out.R[3], out.R[4], out.R[5], out.R[6], out.R[7], out.R[8]);
        printf("      \"t_mm\": [%.5f, %.5f, %.5f],\n", out.t_mm[0], out.t_mm[1], out.t_mm[2]);
        printf("      \"eye_keepout_cam_mm\": [[%.4f, %.4f, %.4f, %.4f], [%.4f, %.4f, %.4f, %.4f]],\n",
               out.eye_keepout_cam_mm[0][0], out.eye_keepout_cam_mm[0][1], out.eye_keepout_cam_mm[0][2], out.eye_keepout_cam_mm[0][3],
               out.eye_keepout_cam_mm[1][0], out.eye_keepout_cam_mm[1][1], out.eye_keepout_cam_mm[1][2], out.eye_keepout_cam_mm[1][3]);
        printf("      \"anchors_cam_mm\": {\n");
        printf("        \"neck_front\": [%.4f, %.4f, %.4f],\n",
               out.anchors_cam_mm[DV_ANC_NECK_FRONT][0],
               out.anchors_cam_mm[DV_ANC_NECK_FRONT][1],
               out.anchors_cam_mm[DV_ANC_NECK_FRONT][2]);
        printf("        \"forehead_center\": [%.4f, %.4f, %.4f],\n",
               out.anchors_cam_mm[DV_ANC_FOREHEAD_CENTER][0],
               out.anchors_cam_mm[DV_ANC_FOREHEAD_CENTER][1],
               out.anchors_cam_mm[DV_ANC_FOREHEAD_CENTER][2]);
        printf("        \"right_ear_tragus\": [%.4f, %.4f, %.4f]\n",
               out.anchors_cam_mm[DV_ANC_RIGHT_EAR_TRAGUS][0],
               out.anchors_cam_mm[DV_ANC_RIGHT_EAR_TRAGUS][1],
               out.anchors_cam_mm[DV_ANC_RIGHT_EAR_TRAGUS][2]);
        printf("      },\n");
        printf("      \"safety\": {\n");
        printf("        \"neck_front\": {\"level\": \"%s\", \"clearance_mm\": %.3f, \"aim_yaw_deg\": %.3f, \"aim_pitch_deg\": %.3f},\n",
               dv_safety_name(safe_neck.safety_code), safe_neck.eye_clearance_mm, safe_neck.aim_yaw_deg, safe_neck.aim_pitch_deg);
        printf("        \"forehead_center\": {\"level\": \"%s\", \"clearance_mm\": %.3f, \"aim_yaw_deg\": %.3f, \"aim_pitch_deg\": %.3f},\n",
               dv_safety_name(safe_forehead.safety_code), safe_forehead.eye_clearance_mm, safe_forehead.aim_yaw_deg, safe_forehead.aim_pitch_deg);
        printf("        \"right_ear_tragus\": {\"level\": \"%s\", \"clearance_mm\": %.3f, \"aim_yaw_deg\": %.3f, \"aim_pitch_deg\": %.3f},\n",
               dv_safety_name(safe_ear_r.safety_code), safe_ear_r.eye_clearance_mm, safe_ear_r.aim_yaw_deg, safe_ear_r.aim_pitch_deg);
        printf("        \"left_eye_outer\": {\"level\": \"%s\", \"clearance_mm\": %.3f, \"aim_yaw_deg\": %.3f, \"aim_pitch_deg\": %.3f}\n",
               dv_safety_name(safe_eye_l.safety_code), safe_eye_l.eye_clearance_mm, safe_eye_l.aim_yaw_deg, safe_eye_l.aim_pitch_deg);
        printf("      }\n");
        printf("    }%s\n", (v + 1 < n_views) ? "," : "");
    }

    printf("  ],\n");
    printf("  \"peak_rss_kb\": %ld\n", get_peak_rss_kb());
    printf("}\n");

    free(buf);
    dv_head_profile_free(&prof);
    return 0;
}

static int dv_anchor_index_from_name(const char *name) {
    if (!name) return -1;
    for (int i = 0; i < DV_NUM_ANCHORS; ++i) {
        const char *n = dv_anchor_name(i);
        if (n && strcmp(n, name) == 0) return i;
    }
    return -1;
}

#define DV_SERVE_LINE_BYTES 131072

static void serve_err(const char *cmd, const char *err) {
    printf("{\"ok\":false,\"cmd\":\"%s\",\"error\":\"%s\"}\n", cmd, err);
    fflush(stdout);
}

static void serve_handle_frame(const dv_stereo_calib_t *calib, const dv_head_profile_t *prof,
                               char *args, int active_target) {
    char *p = args;
    char *end = NULL;
    while (*p == ' ') ++p;
    char tname[64];
    size_t tl = 0;
    while (*p && *p != ' ' && tl + 1 < sizeof(tname)) tname[tl++] = *p++;
    tname[tl] = '\0';
    int tgt = active_target;
    if (tl == 0) { serve_err("frame", "malformed"); return; }
    if (strcmp(tname, "-") != 0) {
        tgt = dv_anchor_index_from_name(tname);
        if (tgt < 0) { serve_err("frame", "unknown_target"); return; }
    }
    long n_mp = strtol(p, &end, 10);
    if (end == p) { serve_err("frame", "malformed"); return; }
    p = end;
    long n_anc = strtol(p, &end, 10);
    if (end == p) { serve_err("frame", "malformed"); return; }
    p = end;
    if (n_mp < 0 || n_mp > DV_NUM_MP468 || n_anc < 0 || n_anc > DV_NUM_ANCHORS) {
        serve_err("frame", "bad_count");
        return;
    }

    uint8_t tri_mp_valid[DV_NUM_MP468];
    float tri_mp_xyz[DV_NUM_MP468 * 3];
    float tri_anc_conf[DV_NUM_ANCHORS];
    float tri_anc_xyz[DV_NUM_ANCHORS * 3];
    memset(tri_mp_valid, 0, sizeof(tri_mp_valid));
    memset(tri_mp_xyz, 0, sizeof(tri_mp_xyz));
    memset(tri_anc_conf, 0, sizeof(tri_anc_conf));
    memset(tri_anc_xyz, 0, sizeof(tri_anc_xyz));
    int c_mp = 0, c_anc = 0, rcnt = 0;
    double rsq = 0.0;

    double t0 = dv_now_ms();
    for (long k = 0; k < n_mp + n_anc; ++k) {
        int is_mp = (k < n_mp);
        double vals[5];
        long idx = strtol(p, &end, 10);
        if (end == p) { serve_err("frame", "malformed"); return; }
        p = end;
        for (int j = 0; j < 5; ++j) {
            vals[j] = strtod(p, &end);
            if (end == p) { serve_err("frame", "malformed"); return; }
            p = end;
        }
        if (idx < 0 || idx >= (is_mp ? DV_NUM_MP468 : DV_NUM_ANCHORS)) {
            serve_err("frame", "bad_index");
            return;
        }
        if (vals[4] <= 0.0) continue;
        double uv0[2] = {vals[0], vals[1]};
        double uv1[2] = {vals[2], vals[3]};
        double xyz[3], epi = 0.0, rep[2] = {0.0, 0.0};
        if (dv_triangulate_point(calib, uv0, uv1, 8.0, 6.0, 80.0, xyz, &epi, rep) == 0) {
            rsq += 0.5 * (rep[0] * rep[0] + rep[1] * rep[1]);
            ++rcnt;
            if (is_mp) {
                tri_mp_valid[idx] = 1;
                tri_mp_xyz[3 * idx + 0] = (float)xyz[0];
                tri_mp_xyz[3 * idx + 1] = (float)xyz[1];
                tri_mp_xyz[3 * idx + 2] = (float)xyz[2];
                ++c_mp;
            } else {
                tri_anc_conf[idx] = (float)vals[4];
                tri_anc_xyz[3 * idx + 0] = (float)xyz[0];
                tri_anc_xyz[3 * idx + 1] = (float)xyz[1];
                tri_anc_xyz[3 * idx + 2] = (float)xyz[2];
                ++c_anc;
            }
        }
    }
    double t1 = dv_now_ms();

    dv_track_input_t inp = {
        c_mp > 0 ? tri_mp_xyz : NULL,
        c_mp > 0 ? tri_mp_valid : NULL,
        tri_anc_xyz,
        tri_anc_conf,
        NULL, 0, NULL, 0
    };
    dv_track_output_t out;
    memset(&out, 0, sizeof(out));
    if (dv_track_stereo(prof, &inp, &out) != 0) {
        printf("{\"ok\":false,\"cmd\":\"frame\",\"error\":\"track_failed\",\"triangulated_mp468\":%d,\"triangulated_anchors\":%d}\n",
               c_mp, c_anc);
        fflush(stdout);
        return;
    }
    double t2 = dv_now_ms();

    dv_aim_safety_t aim;
    dv_compute_aim_safety(&out, out.anchors_cam_mm[tgt], &aim);

    printf("{\"ok\":true,\"cmd\":\"frame\",\"regime\":\"%s\",\"yaw_deg\":%.5f,\"pitch_deg\":%.5f,\"roll_deg\":%.5f,"
           "\"oblique_deg\":%.5f,\"off_axis_deg\":%.5f,\"bearing_deg\":%.5f,",
           regime_name(out.regime), out.yaw_deg, out.pitch_deg, out.roll_deg,
           out.oblique_deg, out.off_axis_deg, out.bearing_deg);
    printf("\"R\":[[%.7f,%.7f,%.7f],[%.7f,%.7f,%.7f],[%.7f,%.7f,%.7f]],\"t_mm\":[%.5f,%.5f,%.5f],",
           out.R[0], out.R[1], out.R[2], out.R[3], out.R[4], out.R[5], out.R[6], out.R[7], out.R[8],
           out.t_mm[0], out.t_mm[1], out.t_mm[2]);
    printf("\"neck_rotvec\":[%.6f,%.6f,%.6f],\"triangulated_mp468\":%d,\"triangulated_anchors\":%d,\"reproj_rmse_px\":%.4f,",
           out.neck_rotvec[0], out.neck_rotvec[1], out.neck_rotvec[2], c_mp, c_anc,
           rcnt ? sqrt(rsq / (double)rcnt) : 0.0);
    printf("\"eye_keepout_cam_mm\":[[%.4f,%.4f,%.4f,%.4f],[%.4f,%.4f,%.4f,%.4f]],",
           out.eye_keepout_cam_mm[0][0], out.eye_keepout_cam_mm[0][1], out.eye_keepout_cam_mm[0][2], out.eye_keepout_cam_mm[0][3],
           out.eye_keepout_cam_mm[1][0], out.eye_keepout_cam_mm[1][1], out.eye_keepout_cam_mm[1][2], out.eye_keepout_cam_mm[1][3]);
    printf("\"target\":\"%s\",\"aim\":{\"target_cam_mm\":[%.4f,%.4f,%.4f],\"world_mm\":[%.4f,%.4f,%.4f],"
           "\"aim_yaw_deg\":%.4f,\"aim_pitch_deg\":%.4f,\"eye_clearance_mm\":%.4f,\"safety\":\"%s\"},",
           dv_anchor_name(tgt),
           aim.target_cam_mm[0], aim.target_cam_mm[1], aim.target_cam_mm[2],
           aim.world_mm[0], aim.world_mm[1], aim.world_mm[2],
           aim.aim_yaw_deg, aim.aim_pitch_deg, aim.eye_clearance_mm, dv_safety_name(aim.safety_code));
    printf("\"anchors_cam_mm\":{");
    for (int a = 0; a < DV_NUM_ANCHORS; ++a) {
        printf("\"%s\":[%.4f,%.4f,%.4f]%s", dv_anchor_name(a),
               out.anchors_cam_mm[a][0], out.anchors_cam_mm[a][1], out.anchors_cam_mm[a][2],
               (a + 1 < DV_NUM_ANCHORS) ? "," : "");
    }
    printf("},\"triangulate_ms\":%.4f,\"track_ms\":%.4f,\"total_ms\":%.4f}\n",
           t1 - t0, t2 - t1, t2 - t0);
    fflush(stdout);
}

static int run_serve_stdio_mode(const char *calib_path, const char *profile_path) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    dv_stereo_calib_t calib;
    if (dv_stereo_calib_load(calib_path, &calib) != 0) {
        fprintf(stderr, "Failed to load DVSC calib %s\n", calib_path);
        return 2;
    }
    dv_head_profile_t prof;
    if (dv_head_profile_load(profile_path, &prof) != 0) {
        fprintf(stderr, "Failed to load DVHP profile %s\n", profile_path);
        return 3;
    }
    char *line = (char *)malloc(DV_SERVE_LINE_BYTES);
    if (!line) { dv_head_profile_free(&prof); return 4; }
    int active_target = DV_ANC_NECK_FRONT;

    while (fgets(line, DV_SERVE_LINE_BYTES, stdin)) {
        size_t len = strlen(line);
        if (len + 1 == DV_SERVE_LINE_BYTES && line[len - 1] != '\n') {
            int ch;
            while ((ch = fgetc(stdin)) != EOF && ch != '\n') {}
            serve_err("line", "line_too_long");
            continue;
        }
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ')) line[--len] = '\0';
        char *s = line;
        while (*s == ' ' || *s == '\t') ++s;
        if (*s == '\0') continue;

        if (strcmp(s, "PING") == 0) {
            printf("{\"ok\":true,\"cmd\":\"ping\",\"subject_id\":\"%s\",\"num_vertices\":%u,\"w0\":%u,\"h0\":%u,"
                   "\"w1\":%u,\"h1\":%u,\"target\":\"%s\",\"peak_rss_kb\":%ld}\n",
                   prof.subject_id, prof.num_vertices, calib.w0, calib.h0, calib.w1, calib.h1,
                   dv_anchor_name(active_target), get_peak_rss_kb());
            fflush(stdout);
        } else if (strncmp(s, "TARGET", 6) == 0 && (s[6] == ' ' || s[6] == '\0')) {
            char *name = s + 6;
            while (*name == ' ') ++name;
            int idx = dv_anchor_index_from_name(name);
            if (idx < 0) {
                serve_err("target", "unknown_target");
            } else {
                active_target = idx;
                printf("{\"ok\":true,\"cmd\":\"target\",\"target\":\"%s\",\"target_idx\":%d}\n", dv_anchor_name(idx), idx);
                fflush(stdout);
            }
        } else if (strncmp(s, "FRAME", 5) == 0 && (s[5] == ' ' || s[5] == '\0')) {
            serve_handle_frame(&calib, &prof, s + 5, active_target);
        } else if (strcmp(s, "QUIT") == 0) {
            printf("{\"ok\":true,\"cmd\":\"quit\"}\n");
            fflush(stdout);
            free(line);
            dv_head_profile_free(&prof);
            return 0;
        } else {
            printf("{\"ok\":false,\"error\":\"unknown_command\"}\n");
            fflush(stdout);
        }
    }
    free(line);
    dv_head_profile_free(&prof);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "--serve-stdio") == 0) {
        return run_serve_stdio_mode(argv[2], argv[3]);
    }
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        int iters = (argc >= 4) ? atoi(argv[3]) : 50;
        if (iters < 1) iters = 1;
        return run_bench_mode(argv[2], iters);
    }
    if (argc >= 4 && strcmp(argv[1], "--verify") == 0) {
        return run_verify_mode(argv[2], argv[3]);
    }
    if (argc >= 5 && strcmp(argv[1], "--enroll") == 0) {
        const char *subj = (argc >= 6) ? argv[5] : "edge_subject";
        return run_enroll_mode(argv[2], argv[3], argv[4], subj);
    }
    if (argc >= 5 && strcmp(argv[1], "--track2d") == 0) {
        return run_track2d_mode(argv[2], argv[3], argv[4]);
    }
    fprintf(stderr,
            "Usage:\n"
            "  %s --bench <profile.bin> [iters]\n"
            "  %s --verify <profile.bin> <observations.dvob>\n"
            "  %s --enroll <basis.dvhb> <observations.dvob> <out_profile.bin> [subject_id]\n"
            "  %s --track2d <calib.dvsc> <profile.bin> <pixels2d.dv2d>\n"
            "  %s --serve-stdio <calib.dvsc> <profile.bin>\n",
            argv[0], argv[0], argv[0], argv[0], argv[0]);
    return 1;
}
