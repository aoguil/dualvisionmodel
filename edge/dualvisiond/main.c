#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <sched.h>
#endif

#include "detector_ops.h"
#include "ear_neck_preview.h"
#include "aa55_follow.h"
#include "follow_filter.h"
#include "dv_types.h"
#include "http_server.h"
#include "voa_preview.h"
#include "virtual_spot.h"
#include "tracker_core.h"
#include "v4l2_stereo.h"

#define DV_PREVIEW_W 480
#define DV_PREVIEW_H 270

static volatile sig_atomic_t g_stop = 0;

static void dv_on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

typedef struct dv_target_mailbox {
    pthread_mutex_t mu;
    bool dirty;
    uint8_t target_id;
} dv_target_mailbox_t;

static void dv_on_http_target_change(uint8_t target_id, void *user_ctx) {
    dv_target_mailbox_t *mb = (dv_target_mailbox_t *)user_ctx;
    if (!mb) {
        return;
    }
    pthread_mutex_lock(&mb->mu);
    mb->target_id = target_id;
    mb->dirty = true;
    pthread_mutex_unlock(&mb->mu);
}

static void dv_on_http_aa55_manual(const dv_aa55_manual_req_t *req, void *user_ctx) {
    aa55_link *follow = (aa55_link *)user_ctx;
    if (!follow || !req) {
        return;
    }
    aa55_manual_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.active = req->active;
    cmd.motor_on = req->motor_on;
    cmd.red_on = req->red_on;
    cmd.ir_on = req->ir_on;
    cmd.yaw_deg = req->yaw_deg;
    cmd.pitch_deg = req->pitch_deg;
    cmd.red_ma = req->red_ma;
    cmd.ir_ma = req->ir_ma;
    aa55_set_manual(follow, &cmd);
}

static void dv_on_http_aa55_light(const dv_aa55_light_req_t *req, void *user_ctx) {
    aa55_link *follow = (aa55_link *)user_ctx;
    if (!follow || !req) {
        return;
    }
    aa55_light_cmd_t cmd;
    memset(&cmd, 0, sizeof(cmd));
    cmd.active = req->active;
    cmd.red_on = req->red_on;
    cmd.ir_on = req->ir_on;
    cmd.ir_ma = req->ir_ma;
    aa55_set_light_manual(follow, &cmd);
}

static bool dv_on_http_cam_exposure(int cam_idx, int exposure, int gain,
                                    int *out_exp, int *out_gain, void *user_ctx) {
    dv_stereo_cam_t *cam = (dv_stereo_cam_t *)user_ctx;
    if (!cam) {
        return false;
    }
    return dv_stereo_set_exposure(cam, cam_idx, exposure, gain, out_exp, out_gain);
}

typedef struct dv_vspot_cb_ctx {
    dv_vspot_follower_t *follower;
    aa55_link *aa;
} dv_vspot_cb_ctx_t;

static bool dv_on_http_vspot_follow(const char *action, int target_idx,
                                    dv_vspot_follow_status_t *out, void *user_ctx) {
    dv_vspot_cb_ctx_t *ctx = (dv_vspot_cb_ctx_t *)user_ctx;
    if (!ctx || !ctx->follower || !action) {
        return false;
    }
    if (strcmp(action, "start") == 0) {
        return dv_vspot_follow_start(ctx->follower, target_idx, out);
    }
    if (strcmp(action, "stop") == 0) {
        dv_vspot_follow_stop(ctx->follower, ctx->aa, out);
        return true;
    }
    if (strcmp(action, "target") == 0) {
        return dv_vspot_follow_set_target(ctx->follower, target_idx, out);
    }
    return false;
}

static double dv_signed_delta_ms(uint64_t a_us, uint64_t b_us) {
    if (a_us >= b_us) {
        return (double)(a_us - b_us) / 1000.0;
    }
    return -(double)(b_us - a_us) / 1000.0;
}

static uint64_t dv_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

static void dv_sleep_us(uint64_t usec) {
    struct timespec ts;
    ts.tv_sec = (time_t)(usec / UINT64_C(1000000));
    ts.tv_nsec = (long)((usec % UINT64_C(1000000)) * UINT64_C(1000));
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR && !g_stop) {
    }
}

static void dv_copy_str(char *dst, size_t cap, const char *src) {
    if (!dst || cap == 0) {
        return;
    }
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1u;
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

static const char *dv_state_str(int state) {
    switch (state) {
        case DV_STATE_SEARCHING:   return "SEARCHING";
        case DV_STATE_ACQUIRING:   return "ACQUIRING";
        case DV_STATE_LOCKED:      return "LOCKED";
        case DV_STATE_SOFT_3D:     return "SOFT_3D";
        case DV_STATE_JUMP_REJECT: return "JUMP_REJECT";
        default:                   return "UNKNOWN";
    }
}

static void dv_send_safe_hold(dv_stm32_uart_t *uart, uint32_t seq, uint64_t now_us, bool park) {
    if (!uart) {
        return;
    }
    gb01_frame_t f;
    memset(&f, 0, sizeof(f));
    f.seq = seq;
    f.timestamp_ms = (uint32_t)(now_us / UINT64_C(1000));
    f.flags = (uint8_t)(GB01_FLAG_HOLD | (park ? GB01_FLAG_PARK : 0u));
    f.watchdog_ms = 60u;
    uint8_t wire[GB01_FRAME_BYTES];
    gb01_encode(&f, wire);
    (void)dv_stm32_send_gb01(uart, wire);
}

static void dv_repack_gb01_seq_and_wd(uint8_t wire[GB01_FRAME_BYTES],
                                       uint32_t seq, uint64_t now_us,
                                       uint8_t watchdog_ms) {
    gb01_frame_t pkt;
    if (!gb01_decode(wire, GB01_FRAME_BYTES, &pkt)) {
        memset(&pkt, 0, sizeof(pkt));
        pkt.flags = GB01_FLAG_HOLD;
    }
    pkt.seq = seq;
    pkt.timestamp_ms = (uint32_t)(now_us / UINT64_C(1000));
    pkt.watchdog_ms = watchdog_ms;
    gb01_encode(&pkt, wire);
}

static void dv_publish_fault_status(dv_http_server_t *http, aa55_link *follow, uint64_t seq, uint64_t now_us,
                                    uint8_t target_id, uint32_t reason_mask,
                                    const char *det_name) {
    dv_status_snapshot_t fault;
    memset(&fault, 0, sizeof(fault));
    aa55_update_safety(follow,true,reason_mask,0,false);
    aa55_get_telemetry(follow,&fault.aa55);
    fault.seq = seq;
    fault.timestamp_us = now_us;
    fault.track_state = DV_STATE_SEARCHING;
    fault.target_id = target_id;
    fault.nir25.frame_id = (uint32_t)seq;
    fault.nir25.target_id = target_id;
    fault.nir25.safety.cutoff_laser = true;
    fault.nir25.safety.cutoff_reasons = reason_mask;
    fault.gimbal_flags = GB01_FLAG_HOLD;
    dv_copy_str(fault.detector_name, sizeof(fault.detector_name), det_name ? det_name : "rknn");
    dv_http_publish_status(http, &fault);
}

/* Recording is an opt-in, file-only visual enrollment path. These are the
 * detector observations before tracker fitting, projection, or filtering. */
static FILE *dv_open_head_log(const char *path, const nir25_calibration_t *cal,
                              int flip0, int flip1) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        return NULL;
    }
    FILE *log = fdopen(fd, "w");
    if (!log) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }
    fprintf(log, "{\"version\":1,\"source\":\"rknn_facemesh_v2_fp16\","
                 "\"calib_crc32\":\"%08" PRIx32 "\",\"sizes\":[[%u,%u],[%u,%u]],"
                 "\"flip_180\":[%d,%d]}\n",
            cal->crc32, cal->w0, cal->h0, cal->w1, cal->h1, flip0, flip1);
    return log;
}

static void dv_log_head_view(FILE *log, const dv_raw10_view_t *raw,
                             const dv_view_landmarks_t *lm) {
    fprintf(log, "{\"seq\":%" PRIu32 ",\"timestamp_us\":%" PRIu64 ",\"points\":[",
            raw->seq, raw->timestamp_us);
    /* The detector directly observes P0 through P14. */
    for (unsigned i = 0; i < NIR25_P15_LEFT_TRAGUS; ++i) {
        if (i != 0u) {
            fputc(',', log);
        }
        double u = lm->pts25_uv[i][0], v = lm->pts25_uv[i][1];
        double conf = lm->pts25_conf[i], glare = lm->pts25_glare[i];
        if (lm->face_ok && isfinite(u) && isfinite(v) && isfinite(conf) && isfinite(glare)) {
            fprintf(log, "[%.9g,%.9g,%.9g,%.9g]", u, v, conf, glare);
        } else {
            fputs("null", log);
        }
    }
    fputs("]}", log);
}

static bool dv_log_head_pair(FILE *log, const dv_stereo_pair_t *pair,
                             const dv_view_landmarks_t *lm0, const dv_view_landmarks_t *lm1) {
    fprintf(log, "{\"pair_seq\":%" PRIu64 ",\"views\":[", pair->pair_seq);
    dv_log_head_view(log, &pair->cam0, lm0);
    fputc(',', log);
    dv_log_head_view(log, &pair->cam1, lm1);
    fputs("]}\n", log);
    return !ferror(log);
}

static void dv_fill_mock_landmarks(dv_view_landmarks_t *lm,
                                   int w, int h, double phase,
                                   double shift_x, bool used_det,
                                   uint64_t ts_us) {
    memset(lm, 0, sizeof(*lm));
    lm->face_ok = true;
    lm->used_full_detector = used_det;
    lm->face_score = 0.96f;
    lm->image_w = w;
    lm->image_h = h;
    lm->timestamp_us = ts_us;

    double cx = (double)w * 0.5 + shift_x + sin(phase) * (double)w * 0.03;
    double cy = (double)h * 0.48 + cos(phase * 0.7) * (double)h * 0.02;
    double s = (double)h * 0.22;

    static const double rel[NIR25_POINT_COUNT][2] = {
        {-0.18, -0.22}, {-0.40, -0.22}, { 0.18, -0.22}, { 0.40, -0.22},
        { 0.00, -0.24}, { 0.00, -0.10}, { 0.00,  0.04}, {-0.16,  0.06},
        { 0.16,  0.06}, {-0.24,  0.28}, { 0.24,  0.28}, { 0.00,  0.22},
        { 0.00,  0.54}, {-0.46,  0.04}, { 0.46,  0.04}, {-0.66, -0.02},
        {-0.68, -0.26}, { 0.66, -0.02}, { 0.68, -0.26}, { 0.00,  0.96},
        { 0.00,  0.76}, {-0.28,  0.74}, { 0.28,  0.74}, {-0.46,  0.94},
        { 0.46,  0.94}
    };

    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        lm->pts25_uv[i][0] = cx + rel[i][0] * s;
        lm->pts25_uv[i][1] = cy + rel[i][1] * s;
        lm->pts25_conf[i] = 0.92;
        lm->pts25_glare[i] = 1.0;
    }

    lm->used_roi.valid = true;
    lm->used_roi.cx = (float)cx;
    lm->used_roi.cy = (float)cy;
    lm->used_roi.size = (float)(s * 2.2);
    lm->next_roi_hint = lm->used_roi;
}

static void dv_fill_mock_snapshot(dv_status_snapshot_t *snap,
                                  const dv_view_landmarks_t *lm0,
                                  const dv_view_landmarks_t *lm1,
                                  uint64_t seq, uint64_t now_us,
                                  uint8_t target_id, double phase,
                                  const char *profile_name,
                                  const dv_stage_timing_t *timing,
                                  double fps) {
    memset(snap, 0, sizeof(*snap));
    snap->seq = seq;
    snap->timestamp_us = now_us;
    snap->fps = fps;
    snap->sync_delta_ms = 0.8 + 0.3 * fabs(sin(phase));
    snap->track_state = (seq < DV_REQUIRED_LOCK_FRAMES) ? DV_STATE_ACQUIRING : DV_STATE_LOCKED;
    snap->target_id = target_id;
    snap->cam0_face_ok = lm0->face_ok;
    snap->cam1_face_ok = lm1->face_ok;
    snap->cam0_obs_mask = (UINT32_C(1) << NIR25_POINT_COUNT) - 1;
    snap->cam1_obs_mask = (UINT32_C(1) << NIR25_POINT_COUNT) - 1;
    snap->cam0_used_det = lm0->used_full_detector;
    snap->cam1_used_det = lm1->used_full_detector;
    snap->cam0_w = lm0->image_w;
    snap->cam0_h = lm0->image_h;
    snap->cam1_w = lm1->image_w;
    snap->cam1_h = lm1->image_h;
    snap->head_pose_valid = true;
    snap->yaw_deg = 6.5 * sin(phase);
    snap->pitch_deg = 3.0 * cos(phase * 0.7);
    snap->roll_deg = 1.2 * sin(phase * 0.5);

    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        snap->cam0_uv[i][0] = lm0->pts25_uv[i][0];
        snap->cam0_uv[i][1] = lm0->pts25_uv[i][1];
        snap->cam0_conf[i] = lm0->pts25_conf[i];
        snap->cam0_obs_uv[i][0] = snap->cam0_uv[i][0];
        snap->cam0_obs_uv[i][1] = snap->cam0_uv[i][1];
        snap->cam0_obs_conf[i] = snap->cam0_conf[i];
        snap->cam0_src[i] = DV_DISPLAY_OBSERVED;
        snap->cam1_uv[i][0] = lm1->pts25_uv[i][0];
        snap->cam1_uv[i][1] = lm1->pts25_uv[i][1];
        snap->cam1_conf[i] = lm1->pts25_conf[i];
        snap->cam1_obs_uv[i][0] = snap->cam1_uv[i][0];
        snap->cam1_obs_uv[i][1] = snap->cam1_uv[i][1];
        snap->cam1_obs_conf[i] = snap->cam1_conf[i];
        snap->cam1_src[i] = DV_DISPLAY_OBSERVED;

        snap->nir25.points[i].xyz_cam0_mm[0] = (lm0->pts25_uv[i][0] - (double)lm0->image_w * 0.5) * 0.25;
        snap->nir25.points[i].xyz_cam0_mm[1] = (lm0->pts25_uv[i][1] - (double)lm0->image_h * 0.5) * 0.25;
        snap->nir25.points[i].xyz_cam0_mm[2] = 500.0;
        snap->nir25.points[i].source = NIR25_SOURCE_TRIANGULATED;
    }

    snap->nir25.frame_id = (uint32_t)seq;
    snap->nir25.target_id = target_id;
    snap->nir25.target.valid = (target_id != NIR25_TARGET_NONE);
    snap->nir25.target.center_cam0_mm[0] = 12.0 * sin(phase);
    snap->nir25.target.center_cam0_mm[1] = 18.0;
    snap->nir25.target.center_cam0_mm[2] = 500.0;
    snap->nir25.target.normal_cam0[0] = 0.0;
    snap->nir25.target.normal_cam0[1] = 0.0;
    snap->nir25.target.normal_cam0[2] = -1.0;

    nir25_safety_result_t *sf = &snap->nir25.safety;
    sf->cutoff_laser = (target_id == NIR25_TARGET_NONE || seq < DV_REQUIRED_LOCK_FRAMES);
    sf->cutoff_reasons = sf->cutoff_laser ? NIR25_CUTOFF_TARGET_UNAVAILABLE : NIR25_CUTOFF_NONE;
    sf->skull_common_count = (uint8_t)NIR25_SKULL_COUNT;
    sf->reproj_valid = true;
    sf->reproj_rmse_px = 0.85;
    sf->eye_spheres_valid = true;
    sf->left_eye_center_cam0_mm[0] = -32.0 + 8.0 * sin(phase);
    sf->left_eye_center_cam0_mm[1] = -24.0;
    sf->left_eye_center_cam0_mm[2] = 513.0;
    sf->right_eye_center_cam0_mm[0] = 32.0 + 8.0 * sin(phase);
    sf->right_eye_center_cam0_mm[1] = -24.0;
    sf->right_eye_center_cam0_mm[2] = 513.0;
    sf->eye_safe_radius_mm = 40.0;
    sf->incidence_valid = true;
    sf->incidence_deg = 8.4;

    snap->gimbal_pan_mdeg = (int32_t)(sin(phase) * 1800.0);
    snap->gimbal_tilt_mdeg = (int32_t)(cos(phase * 0.7) * 900.0);
    snap->gimbal_flags = sf->cutoff_laser ? GB01_FLAG_HOLD : GB01_FLAG_LASER_ENABLE;
    snap->personal_template_active = false;
    dv_copy_str(snap->active_profile, sizeof(snap->active_profile), profile_name);
    dv_copy_str(snap->detector_name, sizeof(snap->detector_name), "mock_detector");
    snap->timing = *timing;
}

static void dv_render_mock_preview(uint8_t *rgb, int w, int h, int cam_idx, uint64_t seq) {
    int bar_x = (int)((seq * 4u) % (uint64_t)w);
    for (int y = 0; y < h; ++y) {
        uint8_t *row = rgb + (size_t)y * (size_t)w * 3u;
        for (int x = 0; x < w; ++x) {
            uint8_t base_r = (uint8_t)(16 + (x * 40) / w);
            uint8_t base_g = (uint8_t)(22 + (y * 44) / h);
            uint8_t base_b = (uint8_t)(cam_idx == 0 ? 48 : 34);
            if ((x % 40) == 0 || (y % 40) == 0) {
                base_r = (uint8_t)(base_r + 18);
                base_g = (uint8_t)(base_g + 18);
                base_b = (uint8_t)(base_b + 24);
            }
            if (x >= bar_x && x < bar_x + 4) {
                base_r = 40;
                base_g = 180;
                base_b = 240;
            }
            row[x * 3 + 0] = base_r;
            row[x * 3 + 1] = base_g;
            row[x * 3 + 2] = base_b;
        }
    }
}

static void dv_print_usage(const char *prog) {
    printf(
        "Usage: %s [options]\n"
        "  --cam0-dev PATH       CAM0 V4L2 device (default /dev/video1)\n"
        "  --cam0-subdev PATH    CAM0 sensor subdev (default /dev/v4l-subdev10)\n"
        "  --cam0-flip 0|1       CAM0 180-deg flip (default 0)\n"
        "  --cam0-exp N          CAM0 exposure (default 1200)\n"
        "  --cam0-gain N         CAM0 analogue gain (default 256)\n"
        "  --cam0-vblank N       CAM0 vertical blanking (default 0)\n"
        "  --cam1-dev PATH       CAM1 V4L2 device (default /dev/video12)\n"
        "  --cam1-subdev PATH    CAM1 sensor subdev (default /dev/v4l-subdev5)\n"
        "  --cam1-flip 0|1       CAM1 180-deg flip (default 1)\n"
        "  --cam1-exp N          CAM1 exposure (default 480)\n"
        "  --cam1-gain N         CAM1 analogue gain (default 64)\n"
        "  --cam1-vblank N       CAM1 vertical blanking (600, AA55 45)\n"
        "  --cam1-imx415-bin30   GB12 1920x1080, verify IMX415 timing before cam0\n"
        "  --cam1-i2c-bus N      IMX415 bus (default 4)\n"
        "  --cam1-delay-us N     STREAMON delay 0..33333 us (0, AA55 16000)\n"
        "  --cam0-ircut-gpios A,B Cam0 IR-cut H-bridge GPIOs (default 184,185)\n"
        "  --cam1-ircut-gpios A,B Cam1 IR-cut H-bridge GPIOs (default disabled)\n"
        "  --calib PATH          Stereo calibration DVSC (default /userdata/dualvision/stereo.dvsc)\n"
        "  --optical-axis PATH   Calibrated NIR optical-axis JSON (default /userdata/dualvision/optical_axis.json if present)\n"
        "  --skull PATH          Optional personal skull_template.json\n"
        "  --profile NAME        Profile display name (default default)\n"
        "  --det-model PATH      RetinaFace RKNN path\n"
        "  --mesh-model PATH     FaceMesh RKNN path\n"
        "  --uart PATH           Legacy GB01 output only\n"
        "  --follow-uart PATH    AA55 115200 8N1, disabled motors by default\n"
        "  --web-dark-follow     Start disarmed; requires signed AA55 v1.2 with lights disabled\n"
        "  --yaw-only         Debug Yaw only, echo Pitch feedback, no light (requires --follow-signs and --aa55-v12)\n"
        "  --follow-signs XY     Enable AA55 follow, +/- for image right and up\n"
        "  --aa55-v12            Extended current frames (default zero current)\n"
        "  --aa55-red-ma N       RED setpoint, capped at 1000 mA\n"
        "  --aa55-ir-ma N        IR setpoint, capped at 1500 mA\n"
        "  --aa55-red-ind        RED indicator flag when RED permitted\n"
        "  --aa55-auto-dist-lut  Both channels by distance, excludes fixed mA\n"
        "  Current requires --aa55-v12, --follow-signs, CLI --target and all gates.\n"
        "  --uart-baud N         STM32 UART baud (default 115200)\n"
        "  --port N              HTTP server port (default 8765)\n"
        "  --bind ADDR           HTTP bind address (default 0.0.0.0)\n"
        "  --max-sync-ms F       Max stereo sync skew ms (default 25.0)\n"
        "  --max-frames N        Optional frame cap for benchmarks/tests (default 0 = infinite)\n"
        "  --record-head PATH    Record raw stereo FaceMesh V2 FP16 observations to a new local JSONL\n"
        "                        file. Recorder mode has no HTTP or UART and uses the generic template.\n"
        "  --trial-dir DIR       Opt-in private directory enabling HTTP head-profile trial recording\n"
        "                        and native paired RAW10 snapshot endpoints on the running daemon.\n"
        "  --target N            Initial target id 0..9 (default 0)\n"
        "  --rt-prio N           Optional Linux SCHED_FIFO priority 1..99\n"
        "  --voa-headless-diag   Read-only numeric VOA evaluation without image encoding\n"
        "  --voa-headless-log PATH  Write bounded numeric JSONL (optional)\n"
        "  --voa-headless-max-records N  JSONL record limit (default 2000, max 100000)\n"
        "  --vspot-pitch-diag PATH  Opt-in bounded Pitch calc/UART correlation JSONL (default off)\n"
        "  --vspot-pitch-diag-max N Pitch diag record limit (default 2000, max 20000)\n"
        "  --mock-mode           Run synthetic 30fps loop without V4L2/RKNN hardware\n"
        "  -h, --help            Show this help\n",
        prog);
}

static bool dv_parse_int(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || v < INT_MIN || v > INT_MAX || end == s || *end != '\0') {
        return false;
    }
    *out = (int)v;
    return true;
}

static bool dv_parse_double(const char *s, double *out) {
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

typedef struct dv_cam1_worker {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv_req;
    pthread_cond_t cv_done;
    bool started;
    bool stop;
    bool busy;
    const dv_detector_ops_t *ops;
    void *ctx;
    const dv_raw10_view_t *raw;
    const dv_roi_box_t *hint;
    bool force;
    dv_view_landmarks_t *lm;
    dv_detect_timing_t *dt;
    int rc;
    double ms;
} dv_cam1_worker_t;

static void *dv_cam1_worker_main(void *arg) {
    dv_cam1_worker_t *w = (dv_cam1_worker_t *)arg;
    pthread_mutex_lock(&w->mu);
    for (;;) {
        while (!w->busy && !w->stop) {
            pthread_cond_wait(&w->cv_req, &w->mu);
        }
        if (w->stop) {
            break;
        }
        const dv_raw10_view_t *raw = w->raw;
        const dv_roi_box_t *hint = w->hint;
        bool force = w->force;
        dv_view_landmarks_t *lm = w->lm;
        dv_detect_timing_t *dt = w->dt;
        pthread_mutex_unlock(&w->mu);

        uint64_t t0 = dv_now_us();
        int rc = w->ops->detect_raw10(w->ctx, raw, hint, force, lm, dt);
        uint64_t t1 = dv_now_us();

        pthread_mutex_lock(&w->mu);
        w->rc = rc;
        w->ms = (double)(t1 - t0) / 1000.0;
        w->busy = false;
        pthread_cond_signal(&w->cv_done);
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}

static void dv_write_voa_headless_jsonl_line(FILE *fp,
                                             const dv_voa_preview_t *p,
                                             uint64_t *written,
                                             uint64_t max_records) {
    if (!fp || !p || !written || *written >= max_records) {
        return;
    }
    fprintf(fp,
            "{\"session_id\":\"%s\",\"status_seq\":%" PRIu64 ",\"stereo_pair_id\":%" PRIu64
            ",\"cam0_v4l2_seq\":%" PRIu32 ",\"cam1_v4l2_seq\":%" PRIu32
            ",\"pair_fresh\":%s,\"held\":%s,\"synthetic\":%s"
            ",\"p6_source\":%u,\"p6_valid\":%s,\"p6_cam0_mm\":",
            p->session_id[0] ? p->session_id : "unknown",
            p->status_seq, p->stereo_pair_id, p->cam0_v4l2_seq, p->cam1_v4l2_seq,
            p->pair_fresh ? "true" : "false",
            p->held ? "true" : "false",
            p->is_synthetic ? "true" : "false",
            (unsigned)p->p6_source,
            p->p6_valid ? "true" : "false");
    if (p->p6_valid) {
        fprintf(fp, "[%.3f,%.3f,%.3f]", p->p6_cam0_mm[0], p->p6_cam0_mm[1], p->p6_cam0_mm[2]);
    } else {
        fputs("null", fp);
    }
    fprintf(fp, ",\"follow_ray_valid\":%s,\"follow_ray_dir_cam0\":",
            p->follow_ray_valid ? "true" : "false");
    if (p->follow_ray_valid) {
        fprintf(fp, "[%.6f,%.6f,%.6f]",
                p->follow_ray_dir_cam0[0], p->follow_ray_dir_cam0[1], p->follow_ray_dir_cam0[2]);
    } else {
        fputs("null", fp);
    }
    fprintf(fp, ",\"follow_hit_valid\":%s,\"follow_hit_cam0_mm\":",
            p->follow_hit_valid ? "true" : "false");
    if (p->follow_hit_valid) {
        fprintf(fp, "[%.3f,%.3f,%.3f],\"follow_hit_p6_offset_mm\":%.3f",
                p->follow_hit_cam0_mm[0], p->follow_hit_cam0_mm[1], p->follow_hit_cam0_mm[2],
                p->follow_hit_p6_offset_mm);
    } else {
        fputs("null,\"follow_hit_p6_offset_mm\":null", fp);
    }
    fprintf(fp,
            ",\"follow_invalid_reason\":\"%s\",\"pred_spot_valid\":%s,\"invalid_reason\":\"%s\"}\n",
            dv_voa_preview_reason_str(p->follow_invalid_reason),
            p->pred_spot_valid ? "true" : "false",
            dv_voa_preview_reason_str(p->invalid_reason));
    fflush(fp);
    (*written)++;
}

int main(int argc, char **argv) {
    dv_cam_cfg_t cam0_cfg;
    dv_cam_cfg_t cam1_cfg;
    dv_detector_cfg_t det_cfg;
    dv_tracker_cfg_t trk_cfg;
    dv_http_cfg_t http_cfg;

    memset(&cam0_cfg, 0, sizeof(cam0_cfg));
    memset(&cam1_cfg, 0, sizeof(cam1_cfg));
    memset(&det_cfg, 0, sizeof(det_cfg));
    memset(&trk_cfg, 0, sizeof(trk_cfg));
    memset(&http_cfg, 0, sizeof(http_cfg));

    dv_copy_str(cam0_cfg.video_dev, sizeof(cam0_cfg.video_dev), "/dev/video1");
    dv_copy_str(cam0_cfg.subdev, sizeof(cam0_cfg.subdev), "/dev/v4l-subdev10");
    cam0_cfg.bayer_phase = -1;
    cam0_cfg.flip_180 = 0;
    cam0_cfg.exposure = 1600;
    cam0_cfg.gain = 512;
    cam0_cfg.vertical_blanking = 0;

    dv_copy_str(cam1_cfg.video_dev, sizeof(cam1_cfg.video_dev), "/dev/video12");
    dv_copy_str(cam1_cfg.subdev, sizeof(cam1_cfg.subdev), "/dev/v4l-subdev5");
    cam1_cfg.bayer_phase = -1;
    cam1_cfg.flip_180 = 1;
    cam1_cfg.exposure = 480;
    cam1_cfg.gain = 64;
    cam1_cfg.vertical_blanking = 600;
    cam1_cfg.imx415_i2c_bus = 4;

    dv_copy_str(det_cfg.det_model_path, sizeof(det_cfg.det_model_path),
                "/userdata/dualvision/models/RetinaFace_mobile320.rknn");
    dv_copy_str(det_cfg.mesh_model_path, sizeof(det_cfg.mesh_model_path),
                "/userdata/dualvision/models/facemesh.rknn");
    dv_copy_str(det_cfg.rknn_lib_path, sizeof(det_cfg.rknn_lib_path),
                "/oem/usr/lib/librknnrt.so");
    det_cfg.det_score_thresh = 0.45f;
    det_cfg.det_nms_thresh = 0.40f;
    det_cfg.mesh_flag_thresh = 0.10f;
    det_cfg.use_fp16_pass_through = true;
    det_cfg.det_gray_input = true;

    dv_copy_str(trk_cfg.calib_dvsc_path, sizeof(trk_cfg.calib_dvsc_path),
                "/userdata/dualvision/stereo.dvsc");
    trk_cfg.profile_name[0] = '\0';
    trk_cfg.max_epipolar_px = 5.0;
    trk_cfg.min_ray_angle_deg = 1.5;
    trk_cfg.min_confidence = 0.35;
    trk_cfg.max_pair_skew_ms = 25.0;
    trk_cfg.max_frame_age_ms = 80.0;
    trk_cfg.spot_reff_mm = NIR25_DEFAULT_SPOT_REFF_MM;
    trk_cfg.post_eval_delay_s = 0.035;
    trk_cfg.live_rmse_limit_px = 15.0;
    trk_cfg.initial_target_id = NIR25_TARGET_NONE;
    trk_cfg.beam_verified = false;
    trk_cfg.det_refresh_hz = 2.0;

    dv_copy_str(http_cfg.bind_host, sizeof(http_cfg.bind_host), "0.0.0.0");
    http_cfg.port = 8765;

    char uart_path[DV_MAX_PATH_LEN];
    uart_path[0] = '\0';
    int uart_baud = 115200;
    bool custom_vblank=false,custom_delay=false,custom_cam1_exp=false,custom_cam1_gain=false;
    const char *follow_path=NULL, *follow_signs=NULL;
    aa55_link *follow=NULL;
    aa55_options aa={0};
    bool fixed_ma=false;
    double max_sync_ms = 25.0;
    uint64_t max_frames = 0;
    const bool profile_frames = getenv("DV_PROFILE_FRAMES") != NULL;
    const char *head_log_path = NULL;
    bool mock_mode = false;
    int rt_prio = 0;
    dv_voa_preview_cfg_t voa_prev_cfg = dv_voa_preview_cfg_default();
    const char *voa_headless_log_path = NULL;
    uint64_t voa_headless_max_records = 2000u;
    FILE *voa_headless_log_fp = NULL;
    uint64_t voa_headless_written = 0u;
    const char *vspot_pitch_diag_path = NULL;
    size_t vspot_pitch_diag_max = 2000u;
    char optical_axis_path[256];
    dv_copy_str(optical_axis_path, sizeof(optical_axis_path),
                "/userdata/dualvision/optical_axis.json");
    bool explicit_optical_axis = false;
    dv_vspot_pitch_diag_t vspot_pitch_diag;
    memset(&vspot_pitch_diag, 0, sizeof(vspot_pitch_diag));

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            dv_print_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--mock-mode") == 0 || strcmp(arg, "--mock-cam") == 0) {
            mock_mode = true;
        } else if (!strcmp(arg, "--cam1-imx415-bin30")) {
            cam1_cfg.imx415_bin30=true;
        } else if (!strcmp(arg, "--web-dark-follow")) {
            aa.web_dark=true;
        } else if (!strcmp(arg, "--yaw-only")) {
            aa.yaw_only=true;
        } else if (!strcmp(arg, "--aa55-v12")) {
            aa.v12=true;
        } else if (!strcmp(arg, "--aa55-red-ind")) {
            aa.red_ind=true;
        } else if (!strcmp(arg, "--aa55-auto-dist-lut")) {
            aa.auto_dist_lut=true;
        } else if (!strcmp(arg, "--voa-telemetry-diag")) {
            http_cfg.voa_telemetry_enabled = true;
            aa.voa_telemetry_history = true;
        } else if (!strcmp(arg, "--voa-preview")) {
            voa_prev_cfg.enabled = true;
            http_cfg.voa_preview_enabled = true;
        } else if (!strcmp(arg, "--voa-preview-sync")) {
            http_cfg.voa_preview_sync = true;
        } else if (!strcmp(arg, "--voa-preview-cad-v56")) {
            voa_prev_cfg.cad = dv_voa_preview_cad_v56_panel();
        } else if (!strcmp(arg, "--voa-headless-diag")) {
            voa_prev_cfg.enabled = true;
            http_cfg.voa_headless_diag = true;
        } else if (i + 1 >= argc) {
            fprintf(stderr, "[dualvisiond] missing value for %s\n", arg);
            return 2;
        } else {
            const char *val = argv[++i];
            int iv = 0;
            double dv = 0.0;
            if (strcmp(arg, "--cam0-dev") == 0) {
                dv_copy_str(cam0_cfg.video_dev, sizeof(cam0_cfg.video_dev), val);
            } else if (strcmp(arg, "--cam0-subdev") == 0) {
                dv_copy_str(cam0_cfg.subdev, sizeof(cam0_cfg.subdev), val);
            } else if (strcmp(arg, "--cam0-flip") == 0 && dv_parse_int(val, &iv)) {
                cam0_cfg.flip_180 = iv ? 1 : 0;
            } else if (strcmp(arg, "--cam0-exp") == 0 && dv_parse_int(val, &iv)) {
                cam0_cfg.exposure = iv;
            } else if (strcmp(arg, "--cam0-gain") == 0 && dv_parse_int(val, &iv)) {
                cam0_cfg.gain = iv;
            } else if (strcmp(arg, "--cam0-vblank") == 0 && dv_parse_int(val, &iv)) {
                cam0_cfg.vertical_blanking = iv;
            } else if (strcmp(arg, "--cam1-dev") == 0) {
                dv_copy_str(cam1_cfg.video_dev, sizeof(cam1_cfg.video_dev), val);
            } else if (strcmp(arg, "--cam1-subdev") == 0) {
                dv_copy_str(cam1_cfg.subdev, sizeof(cam1_cfg.subdev), val);
            } else if (strcmp(arg, "--cam1-flip") == 0 && dv_parse_int(val, &iv)) {
                cam1_cfg.flip_180 = iv ? 1 : 0;
            } else if (strcmp(arg, "--cam1-exp") == 0 && dv_parse_int(val, &iv)) {
                custom_cam1_exp = true;
                cam1_cfg.exposure = iv;
            } else if (strcmp(arg, "--cam1-gain") == 0 && dv_parse_int(val, &iv)) {
                custom_cam1_gain = true;
                cam1_cfg.gain = iv;
            } else if (strcmp(arg, "--cam1-vblank") == 0 && dv_parse_int(val, &iv)) {
                custom_vblank=true;
                cam1_cfg.vertical_blanking = iv;
            } else if (strcmp(arg, "--cam1-delay-us") == 0 && dv_parse_int(val, &iv) && iv>=0 && iv<=33333) {
                custom_delay=true;
                cam1_cfg.start_delay_us=iv;
            } else if (strcmp(arg, "--cam0-ircut-gpios") == 0 || strcmp(arg, "--cam1-ircut-gpios") == 0) {
                int cidx = (arg[5] == '1') ? 1 : 0;
                int ga = -1, gb = -1;
                if (sscanf(val, "%d,%d", &ga, &gb) == 2) {
                    if (!http_cfg.has_ircut_gpio_cfg) {
                        http_cfg.has_ircut_gpio_cfg = true;
                        http_cfg.ircut_gpio[0][0] = 184; http_cfg.ircut_gpio[0][1] = 185;
                        http_cfg.ircut_gpio[1][0] = -1;  http_cfg.ircut_gpio[1][1] = -1;
                    }
                    http_cfg.ircut_gpio[cidx][0] = ga;
                    http_cfg.ircut_gpio[cidx][1] = gb;
                }
            } else if (strcmp(arg, "--calib") == 0) {
                dv_copy_str(trk_cfg.calib_dvsc_path, sizeof(trk_cfg.calib_dvsc_path), val);
            } else if (strcmp(arg, "--optical-axis") == 0) {
                dv_copy_str(optical_axis_path, sizeof(optical_axis_path), val);
                explicit_optical_axis = true;
            } else if (strcmp(arg, "--skull") == 0) {
                dv_copy_str(trk_cfg.skull_json_path, sizeof(trk_cfg.skull_json_path), val);
            } else if (strcmp(arg, "--profile") == 0) {
                dv_copy_str(trk_cfg.profile_name, sizeof(trk_cfg.profile_name), val);
            } else if (strcmp(arg, "--det-model") == 0) {
                dv_copy_str(det_cfg.det_model_path, sizeof(det_cfg.det_model_path), val);
            } else if (strcmp(arg, "--mesh-model") == 0) {
                dv_copy_str(det_cfg.mesh_model_path, sizeof(det_cfg.mesh_model_path), val);
            } else if (!strcmp(arg,"--cam1-i2c-bus") && dv_parse_int(val,&iv) && iv>=0) {
                cam1_cfg.imx415_i2c_bus=iv;
            } else if (!strcmp(arg,"--aa55-red-ma") && dv_parse_int(val,&iv) && iv>=0) {
                aa.red_ma=iv;
                fixed_ma=true;
            } else if (!strcmp(arg,"--aa55-ir-ma") && dv_parse_int(val,&iv) && iv>=0) {
                aa.ir_ma=iv;
                fixed_ma=true;
            } else if (strcmp(arg, "--follow-uart") == 0) {
                follow_path=val;
            } else if (strcmp(arg, "--follow-signs") == 0) {
                follow_signs=val;
            } else if (strcmp(arg, "--uart") == 0) {
                dv_copy_str(uart_path, sizeof(uart_path), val);
            } else if (strcmp(arg, "--uart-baud") == 0 && dv_parse_int(val, &iv) && iv > 0) {
                uart_baud = iv;
            } else if (strcmp(arg, "--port") == 0 && dv_parse_int(val, &iv) && iv >= 0 && iv <= 65535) {
                http_cfg.port = iv;
            } else if (strcmp(arg, "--bind") == 0) {
                dv_copy_str(http_cfg.bind_host, sizeof(http_cfg.bind_host), val);
            } else if (strcmp(arg, "--max-sync-ms") == 0 && dv_parse_double(val, &dv) && dv > 0.0) {
                max_sync_ms = dv;
                trk_cfg.max_pair_skew_ms = dv;
            } else if (strcmp(arg, "--max-frames") == 0 && dv_parse_int(val, &iv) && iv >= 0) {
                max_frames = (uint64_t)iv;
            } else if (strcmp(arg, "--record-head") == 0 && val[0] != '\0') {
                head_log_path = val;
            } else if (strcmp(arg, "--voa-headless-log") == 0 && val[0] != '\0') {
                voa_headless_log_path = val;
            } else if (strcmp(arg, "--voa-headless-max-records") == 0 && dv_parse_int(val, &iv) && iv > 0 && iv <= 100000) {
                voa_headless_max_records = (uint64_t)iv;
            } else if (strcmp(arg, "--vspot-pitch-diag") == 0 && val[0] != '\0') {
                vspot_pitch_diag_path = val;
            } else if (strcmp(arg, "--vspot-pitch-diag-max") == 0 && dv_parse_int(val, &iv) && iv > 0 && iv <= 20000) {
                vspot_pitch_diag_max = (size_t)iv;
            } else if (strcmp(arg, "--trial-dir") == 0 && val[0] != '\0') {
                dv_copy_str(http_cfg.trial_dir, sizeof(http_cfg.trial_dir), val);
            } else if (strcmp(arg, "--target") == 0 && dv_parse_int(val, &iv) && iv >= 0 && iv <= 9) {
                trk_cfg.initial_target_id = (uint8_t)iv;
            } else if (strcmp(arg, "--rt-prio") == 0 && dv_parse_int(val, &iv) && iv >= 0 && iv <= 99) {
                rt_prio = iv;
            } else {
                fprintf(stderr, "[dualvisiond] invalid option or value: %s %s\n", arg, val);
                return 2;
            }
        }
    }

    if ((aa.web_dark && (!aa.v12 || !follow_signs || aa.yaw_only || fixed_ma ||
                         aa.red_ind || aa.auto_dist_lut)) ||
        (aa.yaw_only && (!aa.v12 || !follow_signs || fixed_ma || aa.red_ind || aa.auto_dist_lut)) ||
        (aa.v12 && !follow_path) ||
        ((fixed_ma || aa.red_ind || aa.auto_dist_lut) && (!aa.v12 || !follow_signs)) ||
        (fixed_ma && aa.auto_dist_lut) ||
        (follow_signs && (!follow_path || strlen(follow_signs)!=2 ||
                          strspn(follow_signs,"+-")!=2)) ||
        (follow_path && (mock_mode || uart_path[0] || head_log_path || uart_baud!=115200))) {
        fprintf(stderr,"Invalid AA55 options or incompatible mode\n");
        return 2;
    }
    if (follow_path) {
        trk_cfg.max_epipolar_px=4.;
        trk_cfg.measured_roi_only=true;
        if(!custom_vblank) cam1_cfg.vertical_blanking=45;
        if(!custom_delay) cam1_cfg.start_delay_us=16000;
        cam0_cfg.borrow_raw=cam1_cfg.borrow_raw=true;
    }
    if (cam1_cfg.imx415_bin30) {
        cam1_cfg.width=1920;
        cam1_cfg.height=1080;
        cam1_cfg.bayer_phase=DV_BAYER_GB10;
        cam1_cfg.raw_bits=12;
        cam1_cfg.vertical_blanking=0;
        if (!custom_delay) cam1_cfg.start_delay_us=0;
        /* IMX415 analogue_gain is in 0.3 dB steps (0 = 1x); never inherit GC2093 gain=64 (+19.2 dB). */
        if (!custom_cam1_exp) cam1_cfg.exposure=1500;
        if (!custom_cam1_gain) cam1_cfg.gain=0;
    }
    if (voa_prev_cfg.enabled &&
        (follow_path || uart_path[0] || follow_signs || aa.web_dark || aa.yaw_only || aa.v12 ||
         fixed_ma || aa.red_ind || aa.auto_dist_lut)) {
        fprintf(stderr,
                "[dualvisiond] --voa-preview / --voa-headless-diag is strictly read-only and forbids UART/AA55/motor/light options\n");
        return 2;
    }
    if (http_cfg.voa_headless_diag &&
        (http_cfg.voa_preview_enabled || http_cfg.voa_preview_sync || head_log_path ||
         http_cfg.trial_dir[0])) {
        fprintf(stderr, "[dualvisiond] --voa-headless-diag requires numeric-only operation\n");
        return 2;
    }
    if (voa_headless_log_path && !http_cfg.voa_headless_diag) {
        fprintf(stderr, "[dualvisiond] --voa-headless-log requires --voa-headless-diag\n");
        return 2;
    }
    if (head_log_path && (mock_mode || uart_path[0] || trk_cfg.skull_json_path[0])) {
        fprintf(stderr, "[dualvisiond] --record-head requires real cameras and excludes --uart and --skull\n");
        return 2;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = dv_on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    if (rt_prio > 0) {
#ifdef __linux__
        struct sched_param sp;
        memset(&sp, 0, sizeof(sp));
        sp.sched_priority = rt_prio;
        if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
            fprintf(stderr, "[dualvisiond] warn: SCHED_FIFO prio %d failed (%s); continuing normally\n",
                    rt_prio, strerror(errno));
        }
#else
        fprintf(stderr, "[dualvisiond] warn: --rt-prio %d ignored on non-Linux host\n", rt_prio);
#endif
    }

    dv_target_mailbox_t mailbox;
    pthread_mutex_init(&mailbox.mu, NULL);
    mailbox.dirty = false;
    mailbox.target_id = trk_cfg.initial_target_id;
    http_cfg.target_read_only = aa.v12 || voa_prev_cfg.enabled;
    http_cfg.voa_raw_to_rgb_fn = dv_raw10_extract_preview_rgb;
    http_cfg.on_target_change = dv_on_http_target_change;
    http_cfg.user_ctx = &mailbox;

    dv_stereo_cam_t *stereo = NULL;
    const dv_detector_ops_t *det_ops = NULL;
    void *det_ctx = NULL;
    void *det_ctx1 = NULL;
    dv_cam1_worker_t cam1_w;
    memset(&cam1_w, 0, sizeof(cam1_w));
    dv_tracker_t *tracker = NULL, *motion = NULL;
    follow_filter filter = {0};
    dv_vspot_follower_t vspot_follower;
    dv_vspot_follow_init(&vspot_follower, NULL);
    dv_vspot_cb_ctx_t vspot_cb_ctx = {&vspot_follower, NULL};
    dv_stm32_uart_t *uart = NULL;
    dv_http_server_t *http = NULL;
    FILE *head_log = NULL;
    uint8_t *preview0 = (uint8_t *)malloc((size_t)DV_PREVIEW_W * (size_t)DV_PREVIEW_H * 3u);
    uint8_t *preview1 = (uint8_t *)malloc((size_t)DV_PREVIEW_W * (size_t)DV_PREVIEW_H * 3u);
    nir25_calibration_t dvsc_cal;
    memset(&dvsc_cal, 0, sizeof(dvsc_cal));
    bool have_dvsc_cal = false;
    bool checked_live_dims = false;
    double last_age_ms = 0.0;
    int exit_code = 0;
    uint64_t frame_count = 0;
    uint64_t status_seq = 0;
    char session_id[32];
    snprintf(session_id, sizeof(session_id), "dv-%u-%" PRIx64, (unsigned)getpid(), dv_now_us());
    uint32_t gb01_seq = 0;
    uint64_t last_pair_us = 0;
    dv_status_snapshot_t last_snap;
    memset(&last_snap, 0, sizeof(last_snap));
    bool has_last_snap = false;
    bool last_cutoff = true;
    uint8_t last_gb01_frame[GB01_FRAME_BYTES];
    memset(last_gb01_frame, 0, sizeof(last_gb01_frame));
    bool has_last_gb01 = false;

    if (!preview0 || !preview1) {
        fprintf(stderr, "[dualvisiond] out of memory allocating preview buffers\n");
        exit_code = 1;
        goto cleanup;
    }

    if (!mock_mode) {
        stereo = dv_stereo_open(&cam0_cfg, &cam1_cfg, follow_path ? fmin(20.,max_sync_ms) : max_sync_ms);
        if (!stereo) {
            fprintf(stderr, "[dualvisiond] failed to open stereo V4L2 cameras (%s, %s)\n",
                    cam0_cfg.video_dev, cam1_cfg.video_dev);
            exit_code = 3;
            goto cleanup;
        }

        det_ops = dv_rknn_detector_ops();
        if (!det_ops || !det_ops->init || det_ops->init(&det_ctx, &det_cfg) != 0) {
            fprintf(stderr, "[dualvisiond] failed to initialize RKNN detector\n");
            exit_code = 4;
            goto cleanup;
        }
        if (det_ops->self_check) {
            char err_buf[256];
            err_buf[0] = '\0';
            if (det_ops->self_check(det_ctx, err_buf, sizeof(err_buf)) != 0) {
                fprintf(stderr, "[dualvisiond] detector self_check failed: %s\n", err_buf);
                exit_code = 4;
                goto cleanup;
            }
        }
        if (det_ops->init(&det_ctx1, &det_cfg) == 0) {
            pthread_mutex_init(&cam1_w.mu, NULL);
            pthread_cond_init(&cam1_w.cv_req, NULL);
            pthread_cond_init(&cam1_w.cv_done, NULL);
            cam1_w.ops = det_ops;
            cam1_w.ctx = det_ctx1;
            if (pthread_create(&cam1_w.th, NULL, dv_cam1_worker_main, &cam1_w) == 0) {
                cam1_w.started = true;
            } else {
                pthread_mutex_destroy(&cam1_w.mu);
                pthread_cond_destroy(&cam1_w.cv_req);
                pthread_cond_destroy(&cam1_w.cv_done);
                det_ops->destroy(det_ctx1);
                det_ctx1 = NULL;
            }
        } else {
            det_ctx1 = NULL;
        }
    }

    tracker = dv_tracker_create(&trk_cfg);
    if (!tracker && !mock_mode) {
        fprintf(stderr, "[dualvisiond] failed to create tracker (calib=%s)\n",
                trk_cfg.calib_dvsc_path);
        exit_code = 5;
        goto cleanup;
    }
    if (tracker && trk_cfg.skull_json_path[0] != '\0') {
        if (!dv_tracker_load_skull_json(tracker, trk_cfg.skull_json_path, trk_cfg.profile_name)) {
            fprintf(stderr, "[dualvisiond] warn: failed to load skull template %s\n",
                    trk_cfg.skull_json_path);
        }
    }

    if (uart_path[0] != '\0') {
        if (mock_mode && strncmp(uart_path, "/dev/tty", 8) == 0) {
            fprintf(stderr, "[dualvisiond] safety: refusing real hardware UART %s in --mock-mode\n",
                    uart_path);
        } else {
            uart = dv_stm32_open(uart_path, uart_baud);
            if (!uart) {
                fprintf(stderr, "[dualvisiond] warn: failed to open STM32 UART %s @ %d; continuing without UART\n",
                        uart_path, uart_baud);
            }
        }
    }

    if (!head_log_path) {
        http = dv_http_start(&http_cfg);
        if (!http) {
            fprintf(stderr, "[dualvisiond] failed to start HTTP server on %s:%d\n",
                    http_cfg.bind_host, http_cfg.port);
            exit_code = 6;
            goto cleanup;
        }
    }

    if (trk_cfg.calib_dvsc_path[0]) {
        have_dvsc_cal = nir25_calibration_load(trk_cfg.calib_dvsc_path, &dvsc_cal);
    }
    if (optical_axis_path[0] != '\0') {
        dv_vspot_optical_axis_t oa;
        char oa_err[192];
        if (dv_vspot_load_optical_axis_json(optical_axis_path,
                                            have_dvsc_cal ? &dvsc_cal : NULL,
                                            &oa, oa_err, sizeof(oa_err))) {
            dv_vspot_set_optical_axis(&oa);
            dv_vspot_follow_apply_optical_axis(&vspot_follower, &oa);
            fprintf(stderr,
                    "[dualvisiond] optical-axis loaded (%s): origin=[%.2f,%.2f,%.2f]mm "
                    "dir=[%.5f,%.5f,%.5f] calib_id=%s session=%s verdict=%s\n",
                    optical_axis_path,
                    oa.ray_origin_cam0_mm[0], oa.ray_origin_cam0_mm[1], oa.ray_origin_cam0_mm[2],
                    oa.ray_dir_cam0[0], oa.ray_dir_cam0[1], oa.ray_dir_cam0[2],
                    oa.calib_id[0] ? oa.calib_id : "n/a",
                    oa.session_id[0] ? oa.session_id : "n/a",
                    oa.verdict[0] ? oa.verdict : "n/a");
        } else if (explicit_optical_axis || access(optical_axis_path, R_OK) == 0) {
            fprintf(stderr,
                    "[dualvisiond] warn: optical-axis rejected (%s: %s); keeping v56 CAD proxy\n",
                    optical_axis_path, oa_err[0] ? oa_err : "invalid");
        }
    }
    if (follow_path) {
        const double *t=dvsc_cal.T_mm;
        double baseline=hypot(hypot(t[0],t[1]),t[2]);
        if (!have_dvsc_cal || !(baseline>=20 && baseline<=120) ||
            !(motion=dv_tracker_create(&trk_cfg)) ||
            (trk_cfg.skull_json_path[0] &&
             !dv_tracker_load_skull_json(motion,trk_cfg.skull_json_path,trk_cfg.profile_name)) ||
            !(follow=aa55_start_configured(follow_path,follow_signs,aa))) {
            fprintf(stderr,"AA55 startup failed (check stereo baseline and tty)\n");
            exit_code=10;
            goto cleanup;
        }
        if (aa.yaw_only) fprintf(stderr,"AA55 Yaw-only debug: Pitch feedback echo, light disabled\n");
        fprintf(stderr,"AA55 %s signs=%s\n",follow_path,follow_signs?follow_signs:"monitor");
        if (http) {
            dv_http_set_follow_control(http, aa55_web_control, follow);
            if (!aa.web_dark) {
                dv_http_set_aa55_manual(http, dv_on_http_aa55_manual, follow);
                dv_http_set_aa55_light(http, dv_on_http_aa55_light, follow);
            }
        }
    }
    vspot_cb_ctx.aa = follow;
    if (vspot_pitch_diag_path) {
        if (!dv_vspot_pitch_diag_init(&vspot_pitch_diag, vspot_pitch_diag_path, vspot_pitch_diag_max)) {
            fprintf(stderr, "[dualvisiond] failed to init --vspot-pitch-diag %s\n", vspot_pitch_diag_path);
            exit_code = 6;
            goto cleanup;
        }
        dv_vspot_pitch_diag_attach(&vspot_follower, &vspot_pitch_diag, follow);
    }
    if (http && !voa_prev_cfg.enabled) {
        dv_http_set_vspot_follow(http, dv_on_http_vspot_follow, &vspot_cb_ctx);
    }
    if (http && http_cfg.trial_dir[0] != '\0') {
        dv_trial_caps_t tcaps;
        memset(&tcaps, 0, sizeof(tcaps));
        tcaps.enabled = true;
        tcaps.has_calib = have_dvsc_cal;
        tcaps.v2_fp16_active = mock_mode
            ? true
            : (det_ops && det_ops->uses_v2_fp16 && det_ops->uses_v2_fp16(det_ctx));
        if (have_dvsc_cal) {
            tcaps.calib_crc32 = dvsc_cal.crc32;
            tcaps.w0 = dvsc_cal.w0;
            tcaps.h0 = dvsc_cal.h0;
            tcaps.w1 = dvsc_cal.w1;
            tcaps.h1 = dvsc_cal.h1;
        } else {
            tcaps.w0 = 1280u;
            tcaps.h0 = 720u;
            tcaps.w1 = 1280u;
            tcaps.h1 = 720u;
        }
        tcaps.flip_180[0] = cam0_cfg.flip_180;
        tcaps.flip_180[1] = cam1_cfg.flip_180;
        tcaps.bayer_phase[0] = (cam0_cfg.bayer_phase >= 0) ? cam0_cfg.bayer_phase : DV_BAYER_BG10;
        tcaps.bayer_phase[1] = (cam1_cfg.bayer_phase >= 0) ? cam1_cfg.bayer_phase : DV_BAYER_RG10;
        tcaps.cam_exp[0] = cam0_cfg.exposure;
        tcaps.cam_exp[1] = cam1_cfg.exposure;
        tcaps.cam_gain[0] = cam0_cfg.gain;
        tcaps.cam_gain[1] = cam1_cfg.gain;
        tcaps.stream_gen = dv_now_us() | UINT64_C(1);
        dv_http_trial_set_caps(http, &tcaps);
    }
    if (http && stereo) {
        dv_http_set_cam_exposure(http, dv_on_http_cam_exposure, stereo);
    }
    if (head_log_path) {
        if (!have_dvsc_cal || !det_ops->uses_v2_fp16 || !det_ops->uses_v2_fp16(det_ctx)) {
            fprintf(stderr, "[dualvisiond] head recording requires DVSC calibration and active FaceMesh V2 FP16\n");
            exit_code = 9;
            goto cleanup;
        }
        head_log = dv_open_head_log(head_log_path, &dvsc_cal, cam0_cfg.flip_180, cam1_cfg.flip_180);
        if (!head_log) {
            fprintf(stderr, "[dualvisiond] could not create head recording: %s\n", strerror(errno));
            exit_code = 9;
            goto cleanup;
        }
    }

    printf("============================================================\n");
    printf(" dualvisiond (RV1126B Standalone C99 Daemon)\n");
    printf(" mode    : %s\n", mock_mode ? "MOCK (30fps synthetic)" : "HARDWARE (V4L2 + RKNN)");
    printf(" cam0    : %s (subdev=%s flip=%d exp=%d gain=%d vblank=%d)\n",
           cam0_cfg.video_dev, cam0_cfg.subdev, cam0_cfg.flip_180, cam0_cfg.exposure,
           cam0_cfg.gain, cam0_cfg.vertical_blanking);
    printf(" cam1    : %s (subdev=%s flip=%d exp=%d gain=%d vblank=%d)\n",
           cam1_cfg.video_dev, cam1_cfg.subdev, cam1_cfg.flip_180, cam1_cfg.exposure,
           cam1_cfg.gain, cam1_cfg.vertical_blanking);
    if (have_dvsc_cal) {
        printf(" calib   : %s (tracker=%s, dvsc=%ux%u/%ux%u crc=0x%08x)\n",
               trk_cfg.calib_dvsc_path, tracker ? "ready" : "mock-fallback",
               dvsc_cal.w0, dvsc_cal.h0, dvsc_cal.w1, dvsc_cal.h1, dvsc_cal.crc32);
    } else {
        printf(" calib   : %s (tracker=%s)\n", trk_cfg.calib_dvsc_path, tracker ? "ready" : "mock-fallback");
    }
    printf(" uart    : %s\n", follow ? follow_path : (uart ? uart_path : "disabled"));
    if (head_log) {
        printf(" recorder: FaceMesh V2 FP16 (native stereo points)\n");
    } else {
        printf(" thin-ui : http://%s:%d/\n", http_cfg.bind_host, dv_http_bound_port(http));
    }
    printf("============================================================\n");
    fflush(stdout);

    uint64_t last_loop_us = dv_now_us();
    uint64_t last_log_us = last_loop_us;
    uint64_t win_frames = 0;
    uint64_t win_det_skips = 0;
    double ema_fps = 0.0;
    uint8_t active_target_id = trk_cfg.initial_target_id;
    dv_detect_timing_t last_dt0, last_dt1;
    memset(&last_dt0, 0, sizeof(last_dt0));
    memset(&last_dt1, 0, sizeof(last_dt1));

    if (voa_headless_log_path) {
        voa_headless_log_fp = fopen(voa_headless_log_path, "w");
        if (!voa_headless_log_fp) {
            fprintf(stderr, "[dualvisiond] failed to open --voa-headless-log %s: %s\n",
                    voa_headless_log_path, strerror(errno));
            exit_code = 6;
            goto cleanup;
        }
    }

    bool headless_capture_lost = false;
    while (!g_stop && (max_frames == 0 || frame_count < max_frames)) {
        uint64_t t_loop_start = dv_now_us();

        pthread_mutex_lock(&mailbox.mu);
        if (mailbox.dirty) {
            active_target_id = mailbox.target_id;
            mailbox.dirty = false;
            if (tracker) {
                dv_tracker_set_target(tracker, active_target_id);
            }
        }
        pthread_mutex_unlock(&mailbox.mu);

        dv_stage_timing_t timing;
        memset(&timing, 0, sizeof(timing));
        dv_status_snapshot_t snap;
        memset(&snap, 0, sizeof(snap));
        uint8_t gb01_frame[GB01_FRAME_BYTES];
        memset(gb01_frame, 0, sizeof(gb01_frame));
        bool have_gb01 = false;

        if (mock_mode) {
            uint64_t target_period_us = UINT64_C(33333);
            uint64_t elapsed = t_loop_start - last_loop_us;
            if (frame_count > 0 && elapsed < target_period_us) {
                dv_sleep_us(target_period_us - elapsed);
            }
            uint64_t t_cap_end = dv_now_us();
            timing.capture_ms = (double)(t_cap_end - t_loop_start) / 1000.0;
            last_loop_us = t_cap_end;

            double phase = (double)frame_count * 0.08;
            bool used_det = (frame_count % 15u) == 0u;
            dv_view_landmarks_t lm0, lm1;
            dv_fill_mock_landmarks(&lm0, 1280, 720, phase, -10.0, used_det, t_cap_end);
            dv_fill_mock_landmarks(&lm1, 1280, 720, phase,  10.0, used_det, t_cap_end);
            timing.cam0_infer_ms = used_det ? 8.5 : 3.2;
            timing.cam1_infer_ms = used_det ? 8.4 : 3.1;

            uint64_t t_n25_start = dv_now_us();
            if (tracker) {
                dv_tracker_step(tracker, &lm0, &lm1, t_n25_start, 0.9, "mock_detector",
                                &timing, &snap, gb01_frame);
                have_gb01 = true;
            } else {
                double inst_fps = 30.0;
                ema_fps = (ema_fps <= 0.0) ? inst_fps : (0.85 * ema_fps + 0.15 * inst_fps);
                timing.nir25_ms = 0.25;
                timing.loop_total_ms = timing.capture_ms + timing.cam0_infer_ms +
                                       timing.cam1_infer_ms + timing.nir25_ms;
                dv_fill_mock_snapshot(&snap, &lm0, &lm1, frame_count + 1u, t_n25_start,
                                      active_target_id, phase, trk_cfg.profile_name,
                                      &timing, ema_fps);
            }
            uint64_t t_n25_end = dv_now_us();
            if (tracker) {
                snap.timing.nir25_ms = (double)(t_n25_end - t_n25_start) / 1000.0;
            }
            snap.seq = ++status_seq;
            snap.nir25.frame_id = (uint32_t)snap.seq;
            dv_copy_str(snap.session_id, sizeof(snap.session_id), session_id);
            snap.session_epoch = 1u;
            snap.stereo_pair_id = frame_count + 1u;
            snap.pair_fresh = true;
            snap.held = false;
            snap.tracker_start_ts_us = t_n25_start;
            snap.eval_ts_us = t_n25_end;
            snap.eval_clock_monotonic = true;
            snap.calib_loaded = have_dvsc_cal;
            snap.calib_crc32 = have_dvsc_cal ? dvsc_cal.crc32 : 0u;
            snap.cam0_ts.width = lm0.image_w;
            snap.cam0_ts.height = lm0.image_h;
            snap.cam0_ts.v4l2_seq = (uint32_t)snap.stereo_pair_id;
            snap.cam0_ts.raw_v4l2_ts_us = lm0.timestamp_us;
            snap.cam0_ts.normalized_ts_us = lm0.timestamp_us;
            snap.cam0_ts.ts_source = (uint8_t)DV_TS_SRC_MOCK_SYNTHETIC;
            snap.cam0_ts.clock_domain_monotonic = true;
            snap.cam0_ts.dqbuf_fallback = false;
            snap.cam0_ts.ts_replaced = false;
            snap.cam0_ts.replace_reason = (uint8_t)DV_TS_REPL_NONE;
            snap.cam1_ts.width = lm1.image_w;
            snap.cam1_ts.height = lm1.image_h;
            snap.cam1_ts.v4l2_seq = (uint32_t)snap.stereo_pair_id;
            snap.cam1_ts.raw_v4l2_ts_us = lm1.timestamp_us;
            snap.cam1_ts.normalized_ts_us = lm1.timestamp_us;
            snap.cam1_ts.ts_source = (uint8_t)DV_TS_SRC_MOCK_SYNTHETIC;
            snap.cam1_ts.clock_domain_monotonic = true;
            snap.cam1_ts.dqbuf_fallback = false;
            snap.cam1_ts.ts_replaced = false;
            snap.cam1_ts.replace_reason = (uint8_t)DV_TS_REPL_NONE;
            snap.signed_sync_delta_ms =
                dv_signed_delta_ms(snap.cam0_ts.normalized_ts_us, snap.cam1_ts.normalized_ts_us);

            if (uart && have_gb01) {
                uint64_t t_g0 = dv_now_us();
                dv_repack_gb01_seq_and_wd(gb01_frame, ++gb01_seq, t_g0, 120u);
                int tx_rc = g_stop ? -1 : dv_stm32_send_gb01(uart, gb01_frame);
                if (tx_rc != 0) {
                    dv_send_safe_hold(uart, ++gb01_seq, t_g0, g_stop != 0);
                    snap.nir25.safety.cutoff_laser = true;
                    snap.nir25.safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_INPUT;
                    snap.gimbal_flags = (uint8_t)((snap.gimbal_flags & ~GB01_FLAG_LASER_ENABLE) | GB01_FLAG_HOLD);
                }
                snap.timing.gimbal_ms = (double)(dv_now_us() - t_g0) / 1000.0;
            }

            dv_http_publish_status(http, &snap);

            /* In mock mode, populate a synthetic 3D face mesh centered near the v56 ray
             * so both /api/virtual-spot/state and /api/voa/preview exercise full 3D ray-surface math. */
            if (snap.nir25.points[NIR25_P6_NOSE_TIP].source == NIR25_SOURCE_MISSING || voa_prev_cfg.enabled) {
                double fx_c = 22.0 + 16.0 * sin(phase);
                double fy_c = 2.0 + 6.0 * cos(phase * 0.7);
                double fz_c = 560.0;
                static const double rel3d[15][3] = {
                    {-18, -22,  10}, {-42, -22,  16}, { 18, -22,  10}, { 42, -22,  16},
                    {  0, -24,   6}, {  0, -10,  -4}, {  0,   4, -14}, {-16,   6,   2},
                    { 16,   6,   2}, {-24,  28,   8}, { 24,  28,   8}, {  0,  22,   0},
                    {  0,  52,   6}, {-46,   4,  18}, { 46,   4,  18}
                };
                for (unsigned i = 0; i < 15u; ++i) {
                    snap.nir25.points[i].xyz_cam0_mm[0] = fx_c + rel3d[i][0];
                    snap.nir25.points[i].xyz_cam0_mm[1] = fy_c + rel3d[i][1];
                    snap.nir25.points[i].xyz_cam0_mm[2] = fz_c + rel3d[i][2];
                    snap.nir25.points[i].source = NIR25_SOURCE_TRIANGULATED;
                }
                if (have_dvsc_cal) {
                    snap.cam0_w = (int)dvsc_cal.w0;
                    snap.cam0_h = (int)dvsc_cal.h0;
                    snap.cam1_w = (int)dvsc_cal.w1;
                    snap.cam1_h = (int)dvsc_cal.h1;
                }
            }

            {
                dv_vspot_eval_result_t vs_ev;
                dv_vspot_follow_status_t vs_fl;
                if (!voa_prev_cfg.enabled) {
                    dv_vspot_follow_step(&vspot_follower, &snap, have_dvsc_cal ? &dvsc_cal : NULL, t_n25_end, NULL);
                }
                dv_vspot_eval(&snap, have_dvsc_cal ? &dvsc_cal : NULL, &vs_ev);
                dv_vspot_follow_get_status(&vspot_follower, &vs_fl);
                dv_http_publish_vspot(http, &vs_ev, &vs_fl, have_dvsc_cal ? &dvsc_cal : NULL);
            }

            if (voa_prev_cfg.enabled) {
                bool mock_drop_window = http_cfg.voa_headless_diag && (getenv("DV_VOA_MOCK_DROP_PHASE") != NULL) &&
                                        (snap.seq >= 25u && snap.seq <= 34u);
                if (mock_drop_window) {
                    snap.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_MISSING;
                    snap.cam0_face_ok = false;
                    snap.cam1_face_ok = false;
                } else {
                    snap.cam0_face_ok = true;
                    snap.cam1_face_ok = true;
                }
                dv_voa_preview_t voa_prev;
                dv_voa_preview_eval(&voa_prev_cfg, have_dvsc_cal ? &dvsc_cal : NULL, &snap, &voa_prev);
                if (http_cfg.voa_preview_enabled) {
                    dv_render_mock_preview(preview0, DV_PREVIEW_W, DV_PREVIEW_H, 0, snap.seq);
                    dv_render_mock_preview(preview1, DV_PREVIEW_W, DV_PREVIEW_H, 1, snap.seq);
                    dv_http_publish_voa_preview(http, &voa_prev,
                                                preview0, DV_PREVIEW_W, DV_PREVIEW_H,
                                                preview1, DV_PREVIEW_W, DV_PREVIEW_H);
                }
                if (http_cfg.voa_headless_diag) {
                    dv_http_publish_voa_numeric(http, &voa_prev);
                    dv_write_voa_headless_jsonl_line(voa_headless_log_fp, &voa_prev,
                                                     &voa_headless_written, voa_headless_max_records);
                }
            }

            if (dv_http_preview_requested(http, t_n25_end)) {
                dv_render_mock_preview(preview0, DV_PREVIEW_W, DV_PREVIEW_H, 0, snap.seq);
                dv_render_mock_preview(preview1, DV_PREVIEW_W, DV_PREVIEW_H, 1, snap.seq);
                dv_http_publish_preview_rgb(http, 0, preview0, DV_PREVIEW_W, DV_PREVIEW_H, snap.seq);
                dv_http_publish_preview_rgb(http, 1, preview1, DV_PREVIEW_W, DV_PREVIEW_H, snap.seq);
            }
        } else {
            dv_stereo_pair_t pair;
            memset(&pair, 0, sizeof(pair));
            /* 20 ms tick keeps GB01 deadman & UI fed while tracking actual frame age
             * against the 80 ms laser cutoff and 170 ms display-only drop grace. */
            int pr = dv_stereo_poll_pair(stereo, 20, &pair);
            if (pr == 0) {
                uint64_t t_to = dv_now_us();
                bool within_laser_age = (last_pair_us > 0) && (t_to >= last_pair_us) &&
                                        ((t_to - last_pair_us) <= UINT64_C(80000));
                bool within_disp_grace = (last_pair_us > 0) && (t_to >= last_pair_us) &&
                                         ((t_to - last_pair_us) <= UINT64_C(170000));
                if (uart) {
                    if (!g_stop && within_laser_age && !last_cutoff && has_last_gb01) {
                        uint8_t hb[GB01_FRAME_BYTES];
                        memcpy(hb, last_gb01_frame, sizeof(hb));
                        dv_repack_gb01_seq_and_wd(hb, ++gb01_seq, t_to, 120u);
                        if (dv_stm32_send_gb01(uart, hb) != 0) {
                            dv_send_safe_hold(uart, ++gb01_seq, t_to, false);
                            last_cutoff = true;
                        }
                    } else {
                        dv_send_safe_hold(uart, ++gb01_seq, t_to, g_stop != 0);
                    }
                }
                if (has_last_snap && within_disp_grace) {
                    dv_status_snapshot_t grace_snap = last_snap;
                    grace_snap.seq = ++status_seq;
                    grace_snap.timestamp_us = t_to;
                    grace_snap.nir25.frame_id = (uint32_t)grace_snap.seq;
                    /* Explicit held/not-fresh flags: incremented status_seq MUST NOT look like a new pair */
                    grace_snap.pair_fresh = false;
                    grace_snap.held = true;
                    grace_snap.eval_ts_us = t_to;
                    grace_snap.eval_clock_monotonic = true;
                    /* No new pair arrived: the overlay is retained, not a
                     * current detection. Never present it as a fresh face. */
                    grace_snap.cam0_face_ok = false;
                    grace_snap.cam1_face_ok = false;
                    grace_snap.cam0_hold = true;
                    grace_snap.cam1_hold = true;
                    grace_snap.cam0_obs_mask = 0;
                    grace_snap.cam1_obs_mask = 0;
                    memset(grace_snap.cam0_obs_uv, 0, sizeof(grace_snap.cam0_obs_uv));
                    memset(grace_snap.cam0_obs_conf, 0, sizeof(grace_snap.cam0_obs_conf));
                    memset(grace_snap.cam1_obs_uv, 0, sizeof(grace_snap.cam1_obs_uv));
                    memset(grace_snap.cam1_obs_conf, 0, sizeof(grace_snap.cam1_obs_conf));
                    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
                        grace_snap.cam0_src[i] = grace_snap.cam0_conf[i] > 0 ?
                                                 DV_DISPLAY_HELD : DV_DISPLAY_MISSING;
                        grace_snap.cam1_src[i] = grace_snap.cam1_conf[i] > 0 ?
                                                 DV_DISPLAY_HELD : DV_DISPLAY_MISSING;
                    }
                    if (!within_laser_age) {
                        grace_snap.nir25.safety.cutoff_laser = true;
                        grace_snap.nir25.safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_TIMESTAMP;
                        grace_snap.gimbal_flags = (uint8_t)((grace_snap.gimbal_flags & ~GB01_FLAG_LASER_ENABLE) | GB01_FLAG_HOLD);
                        last_cutoff = true;
                    }
                    if (!within_laser_age)
                        aa55_update_safety(follow,true,NIR25_CUTOFF_INVALID_TIMESTAMP,0,false);
                    aa55_get_telemetry(follow,&grace_snap.aa55);
                    dv_http_publish_status(http, &grace_snap);
                    if (http_cfg.voa_preview_enabled) {
                        dv_voa_preview_t voa_prev;
                        dv_voa_preview_eval(&voa_prev_cfg, have_dvsc_cal ? &dvsc_cal : NULL, &grace_snap, &voa_prev);
                        dv_http_publish_voa_preview(http, &voa_prev, NULL, 0, 0, NULL, 0, 0);
                    }
                } else {
                    last_cutoff = true;
                    dv_publish_fault_status(http, follow, ++status_seq, t_to, active_target_id,
                                            NIR25_CUTOFF_INVALID_TIMESTAMP,
                                            det_ops ? det_ops->name : "rknn");
                }
                if (http_cfg.voa_headless_diag && has_last_snap && !headless_capture_lost) {
                    dv_status_snapshot_t lost_snap = last_snap;
                    lost_snap.seq = status_seq;
                    lost_snap.pair_fresh = false;
                    lost_snap.held = true;
                    dv_voa_preview_t voa_prev;
                    dv_voa_preview_eval(&voa_prev_cfg, have_dvsc_cal ? &dvsc_cal : NULL, &lost_snap, &voa_prev);
                    dv_http_publish_voa_numeric(http, &voa_prev);
                    dv_write_voa_headless_jsonl_line(voa_headless_log_fp, &voa_prev,
                                                     &voa_headless_written, voa_headless_max_records);
                    headless_capture_lost = true;
                }
                dv_http_trial_on_idle(http, t_to);
                continue;
            }
            if (pr < 0) {
                uint64_t t_err = dv_now_us();
                fprintf(stderr, "[dualvisiond] fatal V4L2 poll error; stopping\n");
                dv_send_safe_hold(uart, ++gb01_seq, t_err, true);
                dv_publish_fault_status(http, follow, ++status_seq, t_err, active_target_id,
                                        NIR25_CUTOFF_INVALID_INPUT,
                                        det_ops ? det_ops->name : "rknn");
                exit_code = 7;
                break;
            }
            headless_capture_lost = false;
            uint64_t t_cap_end = dv_now_us();
            timing.capture_ms = (double)(t_cap_end - t_loop_start) / 1000.0;

            if (!checked_live_dims) {
                checked_live_dims = true;
                printf("[dualvisiond] live capture dims: cam0=%dx%d cam1=%dx%d\n",
                       pair.cam0.width, pair.cam0.height, pair.cam1.width, pair.cam1.height);
                fflush(stdout);
                if (have_dvsc_cal &&
                    ((uint32_t)pair.cam0.width != dvsc_cal.w0 ||
                     (uint32_t)pair.cam0.height != dvsc_cal.h0 ||
                     (uint32_t)pair.cam1.width != dvsc_cal.w1 ||
                     (uint32_t)pair.cam1.height != dvsc_cal.h1)) {
                    fprintf(stderr,
                            "[dualvisiond] FATAL: calibration dims (%ux%u / %ux%u) != live V4L2 (%dx%d / %dx%d)\n",
                            dvsc_cal.w0, dvsc_cal.h0, dvsc_cal.w1, dvsc_cal.h1,
                            pair.cam0.width, pair.cam0.height, pair.cam1.width, pair.cam1.height);
                    exit_code = 8;
                    break;
                }
            }

            dv_roi_box_t hint0, hint1;
            bool force0 = false, force1 = false;
            dv_tracker_next_hints(tracker, t_cap_end, &hint0, &force0, &hint1, &force1);

            dv_view_landmarks_t lm0, lm1;
            dv_detect_timing_t dt0, dt1;
            memset(&lm0, 0, sizeof(lm0));
            memset(&lm1, 0, sizeof(lm1));
            memset(&dt0, 0, sizeof(dt0));
            memset(&dt1, 0, sizeof(dt1));

            uint64_t t_c0_start = dv_now_us();
            bool need_follow_crop = follow && !hint1.valid && (pair.pair_seq % 5 == 0);
            bool run_parallel = false;
            (void)need_follow_crop;
            int rc0 = 0;
            int rc1 = 0;
            if (run_parallel) {
                pthread_mutex_lock(&cam1_w.mu);
                cam1_w.raw = &pair.cam1;
                cam1_w.hint = &hint1;
                cam1_w.force = force1;
                cam1_w.lm = &lm1;
                cam1_w.dt = &dt1;
                cam1_w.busy = true;
                pthread_cond_signal(&cam1_w.cv_req);
                pthread_mutex_unlock(&cam1_w.mu);
            }
            rc0 = det_ops->detect_raw10(det_ctx, &pair.cam0, &hint0, force0, &lm0, &dt0);
            if (rc0 != 0) {
                memset(&lm0, 0, sizeof(lm0));
                lm0.image_w = pair.cam0.width;
                lm0.image_h = pair.cam0.height;
                lm0.timestamp_us = pair.cam0.timestamp_us;
            }
            uint64_t t_c0_end = dv_now_us();
            timing.cam0_infer_ms = (double)(t_c0_end - t_c0_start) / 1000.0;

            uint64_t t_c1_end = t_c0_end;
            if (run_parallel) {
                pthread_mutex_lock(&cam1_w.mu);
                while (cam1_w.busy) {
                    pthread_cond_wait(&cam1_w.cv_done, &cam1_w.mu);
                }
                rc1 = cam1_w.rc;
                timing.cam1_infer_ms = cam1_w.ms;
                pthread_mutex_unlock(&cam1_w.mu);
                t_c1_end = dv_now_us();
            } else {
                uint64_t t_c1_start = t_c0_end;
                if (follow && !hint1.valid && lm0.face_ok && pair.pair_seq%5==0 &&
                    follow_crop(&dvsc_cal,lm0.next_roi_hint,&hint1))
                    force1=false;
                rc1 = det_ops->detect_raw10(det_ctx, &pair.cam1, &hint1, force1, &lm1, &dt1);
                t_c1_end = dv_now_us();
                timing.cam1_infer_ms = (double)(t_c1_end - t_c1_start) / 1000.0;
            }
            if (rc1 != 0) {
                memset(&lm1, 0, sizeof(lm1));
                lm1.image_w = pair.cam1.width;
                lm1.image_h = pair.cam1.height;
                lm1.timestamp_us = pair.cam1.timestamp_us;
            }
            timing.inference_ms = (double)(t_c1_end - t_c0_start) / 1000.0;
            last_dt0 = dt0;
            last_dt1 = dt1;

            bool v2_active = (det_ops && det_ops->uses_v2_fp16 && det_ops->uses_v2_fp16(det_ctx));
            if (head_log) {
                if (!v2_active) {
                    fprintf(stderr, "[dualvisiond] FaceMesh V2 FP16 became unavailable; stopping head recording\n");
                    exit_code = 9;
                    break;
                }
                if (!dv_log_head_pair(head_log, &pair, &lm0, &lm1)) {
                    fprintf(stderr, "[dualvisiond] failed to write head recording\n");
                    exit_code = 9;
                    break;
                }
            }
            if (http) {
                dv_http_trial_on_pair(http, pair.pair_seq, &pair.cam0, &pair.cam1,
                                      pair.sync_delta_ms, &lm0, &lm1, v2_active, t_c1_end);
            }

            uint64_t t_n25_start = t_c1_end;
            uint64_t eval_oldest = pair.cam0.timestamp_us < pair.cam1.timestamp_us
                                       ? pair.cam0.timestamp_us
                                       : pair.cam1.timestamp_us;
            timing.capture_age_ms = (eval_oldest > 0 && t_cap_end >= eval_oldest)
                                        ? (double)(t_cap_end - eval_oldest) / 1000.0
                                        : 0.0;
            timing.frame_age_ms = (eval_oldest > 0 && t_n25_start >= eval_oldest)
                                      ? (double)(t_n25_start - eval_oldest) / 1000.0
                                      : 0.0;
            dv_tracker_step(tracker, &lm0, &lm1, t_n25_start, pair.sync_delta_ms,
                            det_ops->name ? det_ops->name : "rknn",
                            &timing, &snap, gb01_frame);
            if (rc0 != 0 || rc1 != 0 || g_stop) {
                snap.nir25.safety.cutoff_laser = true;
                snap.nir25.safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_INPUT;
                snap.gimbal_flags = (uint8_t)((snap.gimbal_flags & ~GB01_FLAG_LASER_ENABLE) | GB01_FLAG_HOLD);
            }
            if (follow) {
                dv_view_landmarks_t views[2]={lm0,lm1};
                dv_status_snapshot_t camera={0};
                bool valid=!rc0 && !rc1 && pair.sync_delta_ms<=20 &&
                    snap.track_state!=DV_STATE_JUMP_REJECT &&
                    !(snap.nir25.safety.cutoff_reasons &
                      (NIR25_CUTOFF_INVALID_INPUT|NIR25_CUTOFF_NONFINITE_INPUT));
                follow_filter_step(&filter, views, dvsc_cal.K0[0], dvsc_cal.K1[0], valid);
                dv_tracker_step(motion, &views[0], &views[1], t_n25_start,
                                pair.sync_delta_ms, "camera", &timing, &camera, NULL);
                if (!valid) camera=snap;
                /* No session planner in dualvisiond. Never infer DOSE from face presence. */
                aa55_update_safety(follow, snap.nir25.safety.cutoff_laser || !valid ||
                                   !snap.nir25.target.valid || !active_target_id || g_stop,
                                   snap.nir25.safety.cutoff_reasons,
                                   snap.nir25.target.center_cam0_mm[2], false);
                aa55_observe(follow, (g_stop || rc0 || rc1) ? NULL : &camera,
                             &lm0, &lm1, &dvsc_cal);
                aa55_get_telemetry(follow, &snap.aa55);
            }
            if (!rc0) {
                dv_add_preview(&lm0,snap.cam0_uv,snap.cam0_conf,&snap.preview_mask[0]);
                for (unsigned i = 15; i < NIR25_POINT_COUNT; ++i)
                    if (snap.preview_mask[0] & (1u << i))
                        snap.cam0_src[i] = DV_DISPLAY_TEMPLATE;
            }
            if (!rc1) {
                dv_add_preview(&lm1,snap.cam1_uv,snap.cam1_conf,&snap.preview_mask[1]);
                for (unsigned i = 15; i < NIR25_POINT_COUNT; ++i)
                    if (snap.preview_mask[1] & (1u << i))
                        snap.cam1_src[i] = DV_DISPLAY_TEMPLATE;
            }
            uint64_t t_n25_end = dv_now_us();
            if (profile_frames) {
                printf("DVPERF %llu %llu %llu %llu %llu %d %d %d %d %d\n",
                       (unsigned long long)pair.cam0.timestamp_us,
                       (unsigned long long)pair.cam1.timestamp_us,
                       (unsigned long long)t_cap_end, (unsigned long long)t_c1_end,
                       (unsigned long long)t_n25_end, rc0 == 0 && lm0.face_ok,
                       rc1 == 0 && lm1.face_ok, lm0.used_full_detector,
                       lm1.used_full_detector, snap.track_state);
            }
            snap.timing.nir25_ms = (double)(t_n25_end - t_n25_start) / 1000.0;
            snap.seq = ++status_seq;
            snap.nir25.frame_id = (uint32_t)snap.seq;
            dv_copy_str(snap.session_id, sizeof(snap.session_id), session_id);
            snap.session_epoch = 1u;
            snap.stereo_pair_id = pair.pair_seq;
            snap.pair_fresh = true;
            snap.held = false;
            snap.tracker_start_ts_us = t_n25_start;
            snap.eval_ts_us = t_n25_end;
            snap.eval_clock_monotonic = true;
            snap.calib_loaded = have_dvsc_cal;
            snap.calib_crc32 = have_dvsc_cal ? dvsc_cal.crc32 : 0u;
            snap.cam0_ts = pair.cam0.ts_meta;
            snap.cam1_ts = pair.cam1.ts_meta;
            if (snap.cam0_ts.normalized_ts_us == 0u) {
                snap.cam0_ts.normalized_ts_us = pair.cam0.timestamp_us;
                snap.cam0_ts.v4l2_seq = pair.cam0.seq;
                snap.cam0_ts.width = pair.cam0.width;
                snap.cam0_ts.height = pair.cam0.height;
                snap.cam0_ts.flip_180 = pair.cam0.flip_180;
                snap.cam0_ts.raw_bits = pair.cam0.raw_bits;
            }
            if (snap.cam1_ts.normalized_ts_us == 0u) {
                snap.cam1_ts.normalized_ts_us = pair.cam1.timestamp_us;
                snap.cam1_ts.v4l2_seq = pair.cam1.seq;
                snap.cam1_ts.width = pair.cam1.width;
                snap.cam1_ts.height = pair.cam1.height;
                snap.cam1_ts.flip_180 = pair.cam1.flip_180;
                snap.cam1_ts.raw_bits = pair.cam1.raw_bits;
            }
            snap.signed_sync_delta_ms =
                dv_signed_delta_ms(snap.cam0_ts.normalized_ts_us, snap.cam1_ts.normalized_ts_us);

            if (uart) {
                uint64_t t_g0 = dv_now_us();
                if (g_stop || rc0 != 0 || rc1 != 0) {
                    dv_send_safe_hold(uart, ++gb01_seq, t_g0, g_stop != 0);
                } else {
                    dv_repack_gb01_seq_and_wd(gb01_frame, ++gb01_seq, t_g0, 120u);
                    if (dv_stm32_send_gb01(uart, gb01_frame) != 0) {
                        fprintf(stderr, "[dualvisiond] warn: STM32 UART send failed\n");
                        dv_send_safe_hold(uart, ++gb01_seq, t_g0, false);
                        snap.nir25.safety.cutoff_laser = true;
                        snap.nir25.safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_INPUT;
                        snap.gimbal_flags = (uint8_t)((snap.gimbal_flags & ~GB01_FLAG_LASER_ENABLE) | GB01_FLAG_HOLD);
                    }
                }
                snap.timing.gimbal_ms = (double)(dv_now_us() - t_g0) / 1000.0;
            }

            uint64_t t_done = dv_now_us();
            snap.timing.loop_total_ms = (double)(t_done - t_loop_start) / 1000.0;
            if (last_loop_us > 0 && t_done > last_loop_us) {
                double inst_fps = 1000000.0 / (double)(t_done - last_loop_us);
                ema_fps = (ema_fps <= 0.0) ? inst_fps : (0.85 * ema_fps + 0.15 * inst_fps);
                if (snap.fps <= 0.0 || !isfinite(snap.fps)) {
                    snap.fps = ema_fps;
                }
            }
            last_loop_us = t_done;

            uint64_t pair_oldest = pair.cam0.timestamp_us < pair.cam1.timestamp_us
                                       ? pair.cam0.timestamp_us
                                       : pair.cam1.timestamp_us;
            if (pair_oldest == 0 || pair_oldest > t_cap_end) {
                pair_oldest = t_cap_end;
            }
            last_pair_us = pair_oldest;
            last_age_ms = (t_done >= pair_oldest) ? ((double)(t_done - pair_oldest) / 1000.0) : 0.0;
            last_snap = snap;
            has_last_snap = true;
            last_cutoff = snap.nir25.safety.cutoff_laser || (rc0 != 0) || (rc1 != 0) || g_stop;
            if (!last_cutoff) {
                memcpy(last_gb01_frame, gb01_frame, sizeof(last_gb01_frame));
                has_last_gb01 = true;
            } else {
                has_last_gb01 = false;
            }

            dv_http_publish_status(http, &snap);
            if (!voa_prev_cfg.enabled) {
                dv_vspot_follow_step(&vspot_follower, &snap, have_dvsc_cal ? &dvsc_cal : NULL, t_done, follow);
            }
            {
                dv_vspot_eval_result_t vs_ev;
                dv_vspot_follow_status_t vs_fl;
                dv_vspot_eval(&snap, have_dvsc_cal ? &dvsc_cal : NULL, &vs_ev);
                dv_vspot_follow_get_status(&vspot_follower, &vs_fl);
                dv_http_publish_vspot(http, &vs_ev, &vs_fl, have_dvsc_cal ? &dvsc_cal : NULL);
            }

            if (voa_prev_cfg.enabled) {
                dv_voa_preview_t voa_prev;
                dv_voa_preview_eval(&voa_prev_cfg, have_dvsc_cal ? &dvsc_cal : NULL, &snap, &voa_prev);
                if (http_cfg.voa_preview_enabled) {
                    dv_http_publish_voa_preview_raw(http, &voa_prev,
                                                    &pair.cam0, &pair.cam1,
                                                    DV_PREVIEW_W, DV_PREVIEW_H);
                }
                if (http_cfg.voa_headless_diag) {
                    dv_http_publish_voa_numeric(http, &voa_prev);
                    dv_write_voa_headless_jsonl_line(voa_headless_log_fp, &voa_prev,
                                                     &voa_headless_written, voa_headless_max_records);
                }
            }

            if (dv_http_preview_requested(http, t_done)) {
                if (dv_raw10_extract_preview_rgb(&pair.cam0, DV_PREVIEW_W, DV_PREVIEW_H, preview0) == 0) {
                    dv_http_publish_preview_rgb(http, 0, preview0, DV_PREVIEW_W, DV_PREVIEW_H, snap.seq);
                }
                if (dv_raw10_extract_preview_rgb(&pair.cam1, DV_PREVIEW_W, DV_PREVIEW_H, preview1) == 0) {
                    dv_http_publish_preview_rgb(http, 1, preview1, DV_PREVIEW_W, DV_PREVIEW_H, snap.seq);
                }
            }
        }

        ++frame_count;
        ++win_frames;
        if (!snap.cam0_used_det && !snap.cam1_used_det) {
            ++win_det_skips;
        }

        uint64_t now_us = dv_now_us();
        if (now_us - last_log_us >= UINT64_C(1000000)) {
            double det_skip_pct = win_frames ? (100.0 * (double)win_det_skips / (double)win_frames) : 0.0;
            double rmse = (snap.nir25.safety.reproj_valid && isfinite(snap.nir25.safety.reproj_rmse_px))
                          ? snap.nir25.safety.reproj_rmse_px : -1.0;
            dv_stereo_stats_t st;
            memset(&st, 0, sizeof(st));
            if (stereo) {
                dv_stereo_get_stats(stereo, &st);
            }
            printf("[dualvisiond] seq=%" PRIu64 " fps=%.1f sync_ms=%.2f age_ms=%.1f state=%s rmse=%.2f cutoff=%s "
                   "cam0_ms=%.2f(r=%.1f,d=%.1f,m=%.1f) cam1_ms=%.2f(r=%.1f,d=%.1f,m=%.1f) nir25_ms=%.2f det_skip=%.0f%% "
                   "pairs=%" PRIu64 " drops=%" PRIu64 " to=%" PRIu64 "\n",
                   snap.seq, snap.fps, snap.sync_delta_ms, last_age_ms, dv_state_str(snap.track_state),
                   rmse, snap.nir25.safety.cutoff_laser ? "YES" : "NO",
                   snap.timing.cam0_infer_ms, last_dt0.raw_to_roi_ms, last_dt0.det_ms, last_dt0.mesh_ms,
                   snap.timing.cam1_infer_ms, last_dt1.raw_to_roi_ms, last_dt1.det_ms, last_dt1.mesh_ms,
                   snap.timing.nir25_ms, det_skip_pct,
                   st.pairs_emitted, st.sync_drops, st.poll_timeouts);
            fflush(stdout);
            last_log_us = now_us;
            win_frames = 0;
            win_det_skips = 0;
        }
    }

cleanup:
    if (http) {
        dv_http_set_follow_control(http, NULL, NULL);
        dv_http_set_aa55_manual(http, NULL, NULL);
        dv_http_set_aa55_light(http, NULL, NULL);
        dv_http_set_cam_exposure(http, NULL, NULL);
        dv_http_set_vspot_follow(http, NULL, NULL);
    }
    dv_vspot_follow_destroy(&vspot_follower, follow);
    fprintf(stderr, "[dualvisiond] shutdown: stopping aa55...\n");
    fflush(stderr);
    aa55_stop(follow);
    if (vspot_pitch_diag.enabled) {
        if (!dv_vspot_pitch_diag_flush_and_destroy(&vspot_pitch_diag)) {
            fprintf(stderr, "[dualvisiond] warn: failed to flush --vspot-pitch-diag %s\n",
                    vspot_pitch_diag_path ? vspot_pitch_diag_path : "");
        }
    }
    dv_send_safe_hold(uart, ++gb01_seq, dv_now_us(), true);
    /* Close V4L2 streams promptly before HTTP/RKNN teardown so rkcif never
     * stalls on un-dequeued DMA buffers during shutdown. */
    fprintf(stderr, "[dualvisiond] shutdown: closing stereo streams...\n");
    fflush(stderr);
    dv_stereo_close(stereo);
    stereo = NULL;
    if (voa_headless_log_fp) {
        fclose(voa_headless_log_fp);
    }
    if (head_log) {
        if (exit_code == 0) {
            fprintf(head_log, "{\"recorded_pairs\":%" PRIu64 "}\n", frame_count);
        }
        if (fclose(head_log) != 0 && exit_code == 0) {
            fprintf(stderr, "[dualvisiond] failed to close head recording\n");
            exit_code = 9;
        }
    }
    fprintf(stderr, "[dualvisiond] shutdown: stopping http & rknn...\n");
    fflush(stderr);
    dv_http_stop(http);
    dv_stm32_close(uart);
    dv_tracker_destroy(motion);
    dv_tracker_destroy(tracker);
    if (cam1_w.started) {
        pthread_mutex_lock(&cam1_w.mu);
        cam1_w.stop = true;
        pthread_cond_signal(&cam1_w.cv_req);
        pthread_mutex_unlock(&cam1_w.mu);
        pthread_join(cam1_w.th, NULL);
        pthread_mutex_destroy(&cam1_w.mu);
        pthread_cond_destroy(&cam1_w.cv_req);
        pthread_cond_destroy(&cam1_w.cv_done);
    }
    if (det_ops && det_ops->destroy && det_ctx1) {
        det_ops->destroy(det_ctx1);
    }
    if (det_ops && det_ops->destroy && det_ctx) {
        det_ops->destroy(det_ctx);
    }
    free(preview0);
    free(preview1);
    pthread_mutex_destroy(&mailbox.mu);
    fprintf(stderr, "[dualvisiond] shutdown: done (rc=%d)\n", exit_code);
    fflush(stderr);
    return exit_code;
}
