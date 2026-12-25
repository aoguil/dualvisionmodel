#ifndef DV_HTTP_SERVER_H
#define DV_HTTP_SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "dv_types.h"
#include "voa_preview.h"
#include "virtual_spot.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dv_http_server dv_http_server_t;

typedef bool (*dv_follow_control_fn)(void *, const char *, uint32_t);
void dv_http_set_follow_control(dv_http_server_t *, dv_follow_control_fn, void *);

typedef void (*dv_target_change_fn)(uint8_t target_id, void *user_ctx);

typedef struct dv_aa55_manual_req {
    bool active;
    bool motor_on;
    bool red_on;
    bool ir_on;
    double yaw_deg;
    double pitch_deg;
    int red_ma;
    int ir_ma;
} dv_aa55_manual_req_t;

typedef void (*dv_aa55_manual_fn)(const dv_aa55_manual_req_t *req, void *user_ctx);

typedef struct dv_aa55_light_req {
    bool active;
    bool red_on;
    bool ir_on;
    int ir_ma;
} dv_aa55_light_req_t;

typedef void (*dv_aa55_light_fn)(const dv_aa55_light_req_t *req, void *user_ctx);

typedef bool (*dv_cam_exposure_fn)(int cam_idx, int exposure, int gain,
                                   int *out_exp, int *out_gain, void *user_ctx);

typedef bool (*dv_vspot_follow_action_fn)(const char *action, int target_idx,
                                          dv_vspot_follow_status_t *out, void *user_ctx);

typedef int (*dv_voa_raw_to_rgb_fn)(const dv_raw10_view_t *raw, int dst_w, int dst_h, uint8_t *dst_rgb);

typedef struct dv_http_cfg {
    char bind_host[64];               /* e.g. "0.0.0.0" or "127.0.0.1" */
    int port;                         /* e.g. 8765 (0 = ephemeral port for unit tests) */
    dv_target_change_fn on_target_change;
    void *user_ctx;
    char trial_dir[DV_MAX_PATH_LEN];  /* opt-in private dir for head-profile trial API; empty = disabled */
    bool target_read_only;
    bool voa_telemetry_enabled;       /* Opt-in read-only GET /api/voa/telemetry; default false */
    bool voa_preview_enabled;         /* Opt-in read-only GET /api/voa/preview*; default false */
    bool voa_preview_sync;            /* Debug/A-B toggle: true = sync encode on vision thread; default false (async) */
    bool voa_headless_diag;           /* Opt-in headless numeric-only VOA diag (zero JPEG encode); default false */
    dv_voa_raw_to_rgb_fn voa_raw_to_rgb_fn; /* Optional RAW->RGB extractor for async worker */
    bool has_ircut_gpio_cfg;          /* If false, defaults to cam0=(184,185), cam1=(-1,-1) */
    int ircut_gpio[2][2];             /* [cam_idx][0=pinA, 1=pinB], <0 = unconfigured */
} dv_http_cfg_t;

typedef struct dv_trial_caps {
    bool enabled;
    bool v2_fp16_active;
    bool has_calib;
    uint32_t calib_crc32;
    uint32_t w0;
    uint32_t h0;
    uint32_t w1;
    uint32_t h1;
    int flip_180[2];
    int bayer_phase[2];
    int cam_exp[2];
    int cam_gain[2];
    uint64_t stream_gen;
} dv_trial_caps_t;

/* Starts lightweight background POSIX socket HTTP server.
 * Endpoints:
 *   GET  /                           -> standalone thin HTML/JS UI (no 4K skin microscope)
 *   GET  /api/status                 -> latest JSON snapshot (25-pt, safety, eye spheres, timing)
 *   POST /api/target                 -> {"target_id": 1..9}
 *   GET  /api/preview/cam0           -> on-demand BMP/PPM/JPEG preview frame
 *   GET  /api/preview/cam1           -> on-demand BMP/PPM/JPEG preview frame
 *   GET  /api/trial/status           -> head-profile trial recorder & snapshot state
 *   POST /api/trial/record/start     -> opt-in exclusive bounded V2 FP16 JSONL recording
 *   POST /api/trial/record/mark      -> mark real pair_seq moving-phase boundary (holdout)
 *   POST /api/trial/record/stop      -> seal or cancel active trial recording
 *   GET  /api/trial/record/file      -> download sealed trial JSONL (no-store)
 *   POST /api/trial/snapshot         -> arm single synchronized native RAW10 pair capture
 *   GET  /api/trial/snapshot/manifest-> download sealed snapshot manifest JSON (no-store)
 *   GET  /api/trial/snapshot/raw     -> download sealed native RAW10 camera buffer (no-store)
 */
dv_http_server_t *dv_http_start(const dv_http_cfg_t *cfg);
int dv_http_bound_port(const dv_http_server_t *srv);

/* Returns true if any browser requested preview within the last ~2 seconds.
 * When false, main loop skips preview demosaic completely (0 ms idle cost).
 */
bool dv_http_preview_requested(const dv_http_server_t *srv, uint64_t now_us);

void dv_http_publish_status(dv_http_server_t *srv, const dv_status_snapshot_t *snap);
void dv_http_publish_preview_rgb(dv_http_server_t *srv,
                                 int cam_idx,
                                 const uint8_t *rgb,
                                 int width,
                                 int height,
                                 uint64_t seq);

/* Atomically publishes board-computed VOA preview overlay + paired cam0/cam1 RGB frames
 * from the exact same stereo pair (async bounded 2-slot worker by default, sync if cfg.voa_preview_sync).
 * No-op when cfg.voa_preview_enabled == false. */
void dv_http_publish_voa_preview(dv_http_server_t *srv,
                                 const dv_voa_preview_t *preview,
                                 const uint8_t *rgb0, int w0, int h0,
                                 const uint8_t *rgb1, int w1, int h1);

/* Submits a paired RAW10/RAW12 frame pair + overlay for off-thread RAW->RGB and JPEG encoding.
 * Copies raw bytes into a worker-owned buffer (never touches V4L2 memory after return). */
void dv_http_publish_voa_preview_raw(dv_http_server_t *srv,
                                     const dv_voa_preview_t *preview,
                                     const dv_raw10_view_t *cam0,
                                     const dv_raw10_view_t *cam1,
                                     int preview_w, int preview_h);

/* Publishes pure-numeric board-computed VOA result in headless diagnostic mode
 * (zero RGB conversion, zero JPEG encoding, bounded in-memory numeric ring).
 * No-op when cfg.voa_headless_diag == false. */
void dv_http_publish_voa_numeric(dv_http_server_t *srv,
                                 const dv_voa_preview_t *preview);

/* Opt-in head-profile trial hooks called by the single camera owner loop.
 * dv_http_trial_on_pair() must be called while cam0/cam1 RAW10 buffers are still valid
 * (before the next dv_stereo_poll_pair()). Snapshot RAW10 buffers are copied immediately
 * into a bounded background writer slot so the vision thread never blocks on disk I/O.
 */
void dv_http_trial_set_caps(dv_http_server_t *srv, const dv_trial_caps_t *caps);
void dv_http_trial_on_pair(dv_http_server_t *srv,
                           uint64_t pair_seq,
                           const dv_raw10_view_t *cam0,
                           const dv_raw10_view_t *cam1,
                           double sync_delta_ms,
                           const dv_view_landmarks_t *lm0,
                           const dv_view_landmarks_t *lm1,
                           bool v2_fp16_active,
                           uint64_t now_us);
void dv_http_trial_on_idle(dv_http_server_t *srv, uint64_t now_us);

/* Thread-safe registration of manual AA55 motor/light override callback.
 * Pass cb=NULL before destroying the backing aa55_link. */
void dv_http_set_aa55_manual(dv_http_server_t *srv, dv_aa55_manual_fn cb, void *user_ctx);
void dv_http_set_aa55_light(dv_http_server_t *srv, dv_aa55_light_fn cb, void *user_ctx);
void dv_http_set_cam_exposure(dv_http_server_t *srv, dv_cam_exposure_fn cb, void *user_ctx);

/* Thread-safe registration & publishing for 100% board-computed virtual-spot HTTP endpoints.
 * Passing cb=NULL immediately rejects new follow requests and blocks until all already-entered
 * HTTP follow callbacks finish, so the caller can safely destroy the follower and aa55_link. */
void dv_http_set_vspot_follow(dv_http_server_t *srv, dv_vspot_follow_action_fn cb, void *user_ctx);
void dv_http_publish_vspot(dv_http_server_t *srv,
                           const dv_vspot_eval_result_t *eval,
                           const dv_vspot_follow_status_t *follow_st,
                           const nir25_calibration_t *calib_opt);

void dv_http_stop(dv_http_server_t *srv);

#ifdef __cplusplus
}
#endif

#endif /* DV_HTTP_SERVER_H */
