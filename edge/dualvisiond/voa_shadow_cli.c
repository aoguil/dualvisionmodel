#include "voa_shadow.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_d_or_null(double v) {
    if (isfinite(v)) {
        printf("%.6f", v);
    } else {
        printf("null");
    }
}

/*
 * Offline diagnostic CLI for RV1126B Shadow VOA module (stdin TSV -> stdout JSONL).
 * Zero hardware access, zero UART, zero control side effects.
 *
 * Usage:
 *   rv1126b_voa_shadow_cli --mode mac-baseline
 *     TSV columns per line:
 *       act_yaw act_pitch has_target tx ty tz has_prev prev_yaw prev_pitch was_db
 *
 *   rv1126b_voa_shadow_cli --mode shadow [--target 6|12] [--disabled] [--missing-emitter-dir]
 *                          [--emitter-dir dx dy dz] [--yaw-zero deg] [--pitch-zero deg]
 *     TSV columns per line:
 *       frame_seq target_id point_source tx ty tz cam0_ts cam1_ts eval_ts frame_sem
 *       n_ang [ang0_ts ang0_sem ang0_yaw ang0_pitch ang0_ok] [ang1_ts ang1_sem ang1_yaw ang1_pitch ang1_ok]
 */
int main(int argc, char **argv) {
    const char *mode = "shadow";
    dv_voa_shadow_config_t cfg;
    dv_voa_cad_t cad;
    dv_voa_shadow_config_default(&cfg);
    dv_voa_cad_v56_test_default(&cad);
    cfg.enabled = true; /* CLI explicitly enables shadow eval unless --disabled passed */

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            cfg.target_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--disabled") == 0) {
            cfg.enabled = false;
        } else if (strcmp(argv[i], "--explicit-cad-v56") == 0) {
            /* Explicit test/fixture CAD opt-in; without this, CAD_NOT_EXPLICIT blocks candidates */
            cad.explicit_cad_loaded = true;
        } else if (strcmp(argv[i], "--missing-emitter-dir") == 0) {
            cad.explicit_cad_loaded = true;
            cad.has_emitter_dir = false;
        } else if (strcmp(argv[i], "--missing-emitter-origin") == 0) {
            cad.explicit_cad_loaded = true;
            cad.has_emitter_origin = false;
        } else if (strcmp(argv[i], "--emitter-dir") == 0 && i + 3 < argc) {
            cad.explicit_cad_loaded = true;
            cad.has_emitter_dir = true;
            cad.emitter_dir_panel[0] = atof(argv[++i]);
            cad.emitter_dir_panel[1] = atof(argv[++i]);
            cad.emitter_dir_panel[2] = atof(argv[++i]);
        } else if (strcmp(argv[i], "--yaw-zero") == 0 && i + 1 < argc) {
            cad.yaw_zero_deg = atof(argv[++i]);
        } else if (strcmp(argv[i], "--pitch-zero") == 0 && i + 1 < argc) {
            cad.pitch_zero_deg = atof(argv[++i]);
        }
    }

    char line[2048];
    if (strcmp(mode, "mac-baseline") == 0) {
        dv_voa_mac_baseline_cfg_t mcfg;
        dv_voa_mac_baseline_cfg_default(&mcfg);
        while (fgets(line, sizeof(line), stdin)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            double act_y = 0, act_p = 0, tx = 0, ty = 0, tz = 0, py = 0, pp = 0;
            int has_t = 0, has_p = 0, was_db = 0;
            if (sscanf(line, "%lf %lf %d %lf %lf %lf %d %lf %lf %d",
                       &act_y, &act_p, &has_t, &tx, &ty, &tz, &has_p, &py, &pp, &was_db) < 10) {
                continue;
            }
            double tgt[3] = {tx, ty, tz};
            dv_voa_mac_baseline_out_t out;
            dv_voa_mac_baseline_step(&mcfg, act_y, act_p, has_t != 0, tgt,
                                     has_p != 0, py, pp, was_db != 0, &out);
            printf("{\"state\":\"%s\",\"cmd_yaw_deg\":%.2f,\"cmd_pitch_deg\":%.2f,\"err_yaw_deg\":",
                   out.state, out.cmd_yaw_deg, out.cmd_pitch_deg);
            if (out.has_err) {
                printf("%.2f,\"err_pitch_deg\":%.2f}\n", out.err_yaw_deg, out.err_pitch_deg);
            } else {
                printf("null,\"err_pitch_deg\":null}\n");
            }
        }
        return 0;
    }

    dv_voa_shadow_state_t st;
    dv_voa_shadow_state_init(&st);
    while (fgets(line, sizeof(line), stdin)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        dv_voa_shadow_input_t in;
        memset(&in, 0, sizeof(in));
        uint32_t seq = 0;
        uint64_t c0_ts = 0, c1_ts = 0, ev_ts = 0;
        int tgt_id = 0, psrc = 0, fsem = 0, nang = 0;
        double tx = 0, ty = 0, tz = 0;
        uint64_t a0_ts = 0, a1_ts = 0;
        int a0_sem = 0, a0_ok = 0, a1_sem = 0, a1_ok = 0;
        double a0_y = 0, a0_p = 0, a1_y = 0, a1_p = 0;

        int parsed = sscanf(
            line,
            "%" SCNu32 " %d %d %lf %lf %lf %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d "
            "%" SCNu64 " %d %lf %lf %d %" SCNu64 " %d %lf %lf %d",
            &seq, &tgt_id, &psrc, &tx, &ty, &tz, &c0_ts, &c1_ts, &ev_ts, &fsem, &nang,
            &a0_ts, &a0_sem, &a0_y, &a0_p, &a0_ok,
            &a1_ts, &a1_sem, &a1_y, &a1_p, &a1_ok
        );
        if (parsed < 11) continue;

        in.frame_seq = seq;
        in.target_id = tgt_id;
        in.point_source = (uint8_t)psrc;
        in.target_xyz_cam0_mm[0] = tx;
        in.target_xyz_cam0_mm[1] = ty;
        in.target_xyz_cam0_mm[2] = tz;
        in.cam0_ts_us = c0_ts;
        in.cam1_ts_us = c1_ts;
        in.eval_ts_us = ev_ts;
        in.frame_ts_semantics = (dv_voa_ts_semantics_t)fsem;
        in.angle_sample_count = 0;
        if (nang >= 1 && parsed >= 16) {
            in.angle_samples[0].timestamp_us = a0_ts;
            in.angle_samples[0].ts_semantics = (dv_voa_ts_semantics_t)a0_sem;
            in.angle_samples[0].yaw_deg = a0_y;
            in.angle_samples[0].pitch_deg = a0_p;
            in.angle_samples[0].link_ok = a0_ok != 0;
            in.angle_sample_count = 1;
        }
        if (nang >= 2 && parsed >= 21) {
            in.angle_samples[1].timestamp_us = a1_ts;
            in.angle_samples[1].ts_semantics = (dv_voa_ts_semantics_t)a1_sem;
            in.angle_samples[1].yaw_deg = a1_y;
            in.angle_samples[1].pitch_deg = a1_p;
            in.angle_samples[1].link_ok = a1_ok != 0;
            in.angle_sample_count = 2;
        }

        dv_voa_shadow_result_t res;
        dv_voa_shadow_eval(&st, &cfg, &cad, &in, &res);

        char rej_str[256];
        dv_voa_reject_mask_to_str(res.reject_mask, rej_str, sizeof(rej_str));
        printf("{\"frame_seq\":%u,\"target_id\":%d,\"point_source\":%u,\"valid\":%s,\"status\":\"%s\","
               "\"reject_reasons\":\"%s\",\"pair_skew_ms\":",
               res.frame_seq, res.target_id, (unsigned)res.point_source,
               res.valid ? "true" : "false", dv_voa_status_to_str(res.status), rej_str);
        print_d_or_null(res.pair_skew_ms);
        printf(",\"angle_skew_ms\":");
        print_d_or_null(res.angle_skew_ms);
        printf(",\"inter_exposure_rot_deg\":");
        print_d_or_null(res.inter_exposure_rot_deg);
        printf(",\"compute_us\":%.3f,\"optical_err_yaw_deg\":", res.compute_us);
        print_d_or_null(res.optical_err_yaw_deg);
        printf(",\"optical_err_pitch_deg\":");
        print_d_or_null(res.optical_err_pitch_deg);
        printf(",\"candidate_yaw_deg\":");
        print_d_or_null(res.candidate_yaw_deg);
        printf(",\"candidate_pitch_deg\":");
        print_d_or_null(res.candidate_pitch_deg);
        printf(",\"aim_residual_mm\":");
        print_d_or_null(res.aim_residual_mm);
        printf("}\n");
    }
    return 0;
}
