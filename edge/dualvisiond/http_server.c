#define _POSIX_C_SOURCE 200809L

#include "http_server.h"
#include "thin_ui.h"
#include "portal_ui.h"
#include "motion_ui.h"
#include "dv_jpeg.h"

#ifdef DV_HTTP_TEST_VSPOT_PRE_CALL_HOOK
extern void dv_http_test_vspot_pre_call_hook(void);
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define DV_HTTP_PREVIEW_TTL_US       UINT64_C(2000000)
#define DV_HTTP_MAX_REQ_BYTES        (64u * 1024u)
#define DV_HTTP_BACKLOG              64
/* 6 workers matches the browser's per-origin connection cap: two preview
 * streams + /api/status polling fit with headroom. Preview frames are now
 * encoded off the vision thread into a JPEG pool of 8 x 64 KB per camera
 * (< 1 MB total) instead of the old 8 x 389 KB BMP pool (~6.2 MB). */
#define DV_HTTP_WORKERS              6
#define DV_HTTP_QUEUE_CAP            64
#define DV_HTTP_PREVIEW_POOL_SLOTS   8
#if DV_HTTP_PREVIEW_POOL_SLOTS < (DV_HTTP_WORKERS + 2)
#error "DV_HTTP_PREVIEW_POOL_SLOTS must be >= DV_HTTP_WORKERS + 2 (readers + active + encoding slot)"
#endif
#define DV_HTTP_JPEG_QUALITY         75
#define DV_HTTP_JPEG_SLOT_INIT       (32u * 1024u)
#define DV_HTTP_JPEG_SLOT_MAX        (64u * 1024u)
#define DV_HTTP_JPEG_WAIT_MS         250
#define DV_HTTP_IO_TIMEOUT_MS        2000
#define DV_HTTP_KEEPALIVE_IDLE_MS    1500
#define DV_HTTP_KEEPALIVE_MAX_REQS   200
#define DV_HTTP_POLL_SLICE_MS        100
#define DV_HTTP_SEND_CHUNK_BYTES     65536u
#define DV_HTTP_SNDBUF_BYTES         (512 * 1024)

#define DV_TRIAL_REC_IDLE            0
#define DV_TRIAL_REC_RECORDING       1
#define DV_TRIAL_REC_SEALING         2
#define DV_TRIAL_REC_SEALED          3
#define DV_TRIAL_REC_ABORTED         4
#define DV_TRIAL_REC_ERROR           5

#define DV_TRIAL_MARK_NONE           0
#define DV_TRIAL_MARK_ARMED          1
#define DV_TRIAL_MARK_MARKED         2

#define DV_TRIAL_SNAP_IDLE           0
#define DV_TRIAL_SNAP_ARMED          1
#define DV_TRIAL_SNAP_WRITING        2
#define DV_TRIAL_SNAP_READY          3
#define DV_TRIAL_SNAP_ERROR          4

#define DV_TRIAL_DEFAULT_MAX_PAIRS   3600u
#define DV_TRIAL_LIMIT_MAX_PAIRS     18000u
#define DV_TRIAL_DEFAULT_MAX_DUR_S   120u
#define DV_TRIAL_LIMIT_MAX_DUR_S     600u
#define DV_TRIAL_DEFAULT_MAX_BYTES   (32u * 1024u * 1024u)
#define DV_TRIAL_LIMIT_MAX_BYTES     (64u * 1024u * 1024u)
#define DV_TRIAL_MAX_RAW10_BYTES     (16u * 1024u * 1024u)

typedef struct dv_trial_rec {
    int state;
    char session_id[64];
    char kind[24];
    char tmp_path[512];
    char final_path[512];
    char error_msg[128];
    FILE *fp;
    uint64_t started_after_pair_seq;
    uint64_t first_pair_seq;
    uint64_t last_pair_seq;
    uint64_t recorded_pairs;
    uint64_t bytes_written;
    uint64_t max_pairs;
    uint64_t max_bytes;
    uint64_t max_duration_us;
    uint64_t start_mono_us;
    bool has_last_cam[2];
    uint32_t last_cam_seq[2];
    uint64_t last_cam_ts[2];
    int mark_state;
    uint64_t mark_requested_after_pair_seq;
    uint64_t move_start_pair_seq;
    uint64_t stationary_end_pair_seq;
} dv_trial_rec_t;

typedef struct dv_trial_snap {
    int state;
    char snapshot_id[64];
    char error_msg[128];
    uint64_t armed_after_pair_seq;
    uint64_t pair_seq;
    double sync_delta_ms;
    uint32_t cam_seq[2];
    uint64_t cam_ts_us[2];
    int width[2];
    int height[2];
    int stride[2];
    int bayer_phase[2];
    int flip_180[2];
    size_t raw_len[2];
    uint8_t *raw_buf[2];
    size_t raw_cap[2];
    bool has_work;
} dv_trial_snap_t;

typedef struct dv_preview_buf {
    uint8_t *data;
    size_t cap;
    size_t len;
    int width;
    int height;
    uint64_t seq;
    int refcnt;
    bool valid;
} dv_preview_buf_t;

typedef struct dv_preview_cam {
    /* Latest encoded JPEG frames, swapped atomically by the encoder thread. */
    dv_preview_buf_t pool[DV_HTTP_PREVIEW_POOL_SLOTS];
    dv_preview_buf_t *active;
    /* Latest raw RGB888 frame. dv_http_publish_preview_rgb() only memcpy()s
     * into this staging slot (vision thread stays at < 0.2 ms); the dedicated
     * preview-encoder thread copies it out and encodes the JPEG. */
    uint8_t *stage_rgb;
    size_t stage_cap;
    int stage_w;
    int stage_h;
    uint64_t stage_seq;
    bool stage_valid;
    uint64_t stage_gen;       /* bumped on every publish */
    uint64_t encoded_gen;     /* last generation picked up by the encoder */
} dv_preview_cam_t;

typedef struct dv_voa_prev_job {
    bool occupied;
    uint64_t gen;
    dv_voa_preview_t preview;
    bool is_raw;
    int preview_w;
    int preview_h;
    /* Owned stable buffers (either RAW copies or RGB copies) */
    uint8_t *buf[2];
    size_t len[2];
    size_t cap[2];
    dv_raw10_view_t raw_meta[2]; /* data pointer patched to buf[c] inside worker */
    int rgb_w[2];
    int rgb_h[2];
} dv_voa_prev_job_t;

typedef struct dv_voa_prev_stats {
    uint64_t submitted_pairs;
    uint64_t published_pairs;
    uint64_t dropped_pending;
    uint64_t discarded_stale;
    uint64_t encode_failures;
    uint64_t last_submit_copy_us;
    uint64_t max_submit_copy_us;
    uint64_t last_encode_us;
    uint64_t max_encode_us;
} dv_voa_prev_stats_t;

#define DV_VOA_HEADLESS_RING_CAP 256u

typedef struct dv_voa_headless_rec {
    char session_id[32];
    uint64_t status_seq;
    uint64_t stereo_pair_id;
    uint32_t cam0_v4l2_seq;
    uint32_t cam1_v4l2_seq;
    bool pair_fresh;
    bool held;
    bool is_synthetic;
    uint8_t p6_source;
    bool p6_valid;
    double p6_cam0_mm[3];
    bool follow_ray_valid;
    double follow_ray_dir_cam0[3];
    bool follow_hit_valid;
    double follow_hit_cam0_mm[3];
    double follow_hit_p6_offset_mm;
    uint8_t follow_invalid_reason;
    bool pred_spot_valid;
    uint8_t invalid_reason;
} dv_voa_headless_rec_t;

typedef struct dv_voa_headless_stats {
    uint64_t evaluated_pairs;
    uint64_t fresh_p6_pairs;
    uint64_t follow_ray_valid_pairs;
    uint64_t follow_hit_valid_pairs;
    uint64_t invalid_pairs;
    uint64_t drop_events;
    uint64_t recover_events;
    uint64_t last_pair_id;
    bool prev_follow_valid;
    bool has_prev;
} dv_voa_headless_stats_t;

struct dv_http_server {
    dv_http_cfg_t cfg;
    int listen_fd;
    int bound_port;
    int wake_pipe[2];
    pthread_t thread;
    bool thread_started;
    pthread_t workers[DV_HTTP_WORKERS];
    int workers_started;
    pthread_mutex_t *mu;          /* protects snapshot, last_preview_req_us, preview[], enc_stop */
    pthread_mutex_t queue_mu;     /* protects q_fds, q_head, q_tail, q_count, stop */
    bool queue_mu_init;
    pthread_cond_t queue_cv;
    bool queue_cv_init;
    pthread_cond_t preview_cv;    /* signals new staging frame / active JPEG swap / shutdown */
    bool preview_cv_init;
    pthread_t preview_enc_thread;
    bool preview_enc_started;
    bool enc_stop;                /* protected by mu */
    int q_fds[DV_HTTP_QUEUE_CAP];
    int q_head;
    int q_tail;
    int q_count;
    bool stop;
    dv_status_snapshot_t snapshot;
    uint64_t last_preview_req_us;
    dv_preview_cam_t preview[2];
    pthread_mutex_t trial_mu;
    bool trial_mu_init;
    pthread_cond_t trial_snap_cv;
    bool trial_snap_cv_init;
    pthread_t trial_snap_thread;
    bool trial_snap_started;
    bool trial_snap_stop;
    dv_trial_caps_t trial_caps;
    uint64_t trial_latest_pair_seq;
    dv_trial_rec_t trial_rec;
    dv_trial_snap_t trial_snap;
    dv_follow_control_fn follow_control;
    void *follow_ctx;
    dv_aa55_manual_fn aa55_manual_cb;
    void *aa55_manual_ctx;
    dv_aa55_light_fn aa55_light_cb;
    void *aa55_light_ctx;
    dv_cam_exposure_fn cam_exposure_cb;
    void *cam_exposure_ctx;
    pthread_mutex_t ircut_mu;
    bool ircut_mu_init;
    int ircut_gpio[2][2];
    char ircut_state[2][16];
    dv_vspot_follow_action_fn vspot_follow_cb;
    void *vspot_follow_ctx;
    pthread_cond_t vspot_cb_cv;
    bool vspot_cb_cv_init;
    uint32_t vspot_cb_inflight;
    bool vspot_cb_closing;
    dv_vspot_eval_result_t vspot_eval;
    dv_vspot_follow_status_t vspot_follow_st;
    bool vspot_has_eval;
    bool vspot_has_calib;
    double vspot_baseline_mm;
    /* Atomic same-pair read-only VOA preview bundle (overlay + paired JPEGs) */
    dv_voa_preview_t voa_preview;
    bool voa_preview_valid;
    uint8_t *voa_prev_jpeg[2];
    size_t voa_prev_jpeg_len[2];
    size_t voa_prev_jpeg_cap[2];
    char voa_prev_img_session[32];
    uint64_t voa_prev_img_pair_id;
    uint32_t voa_prev_img_cam_seq[2];
    bool voa_prev_has_images;
    /* Bounded 2-slot async worker state (1 pending + 1 in-flight, latest-only) */
    pthread_cond_t voa_prev_cv;
    bool voa_prev_cv_init;
    pthread_t voa_prev_thread;
    bool voa_prev_thread_started;
    bool voa_prev_stop;
    uint64_t voa_prev_submit_gen;
    uint64_t voa_prev_min_valid_gen;      /* Whole-package invalidation watermark (held/session/fail) */
    uint64_t voa_prev_min_spot_gen;       /* Fixed CAD spot invalidation watermark */
    uint64_t voa_prev_min_follow_ray_gen; /* Software follow ray invalidation watermark */
    uint64_t voa_prev_min_follow_hit_gen; /* Software follow hit invalidation watermark */
    char voa_prev_active_session[32];
    dv_voa_prev_job_t voa_prev_pending;
    dv_voa_prev_job_t voa_prev_inflight;
    dv_voa_prev_stats_t voa_prev_stats;
    /* Headless pure-numeric diagnostic ring (zero JPEG encode) */
    dv_voa_headless_stats_t voa_headless_stats;
    dv_voa_headless_rec_t voa_headless_ring[DV_VOA_HEADLESS_RING_CAP];
    uint32_t voa_headless_head;
    uint32_t voa_headless_count;
};

typedef struct dv_sb {
    char *data;
    size_t len;
    size_t cap;
    bool oom;
} dv_sb_t;

static bool dv_sysfs_write_str(const char *path, const char *val) {
    int fd = open(path, O_WRONLY);
    if (fd < 0) return false;
    size_t len = strlen(val);
    ssize_t wr = write(fd, val, len);
    close(fd);
    return wr == (ssize_t)len;
}

static bool dv_ircut_export_out(int gpio) {
    char dir_path[96];
    snprintf(dir_path, sizeof(dir_path), "/sys/class/gpio/gpio%d/direction", gpio);
    if (access(dir_path, F_OK) != 0) {
        char num[16];
        snprintf(num, sizeof(num), "%d", gpio);
        (void)dv_sysfs_write_str("/sys/class/gpio/export", num);
    }
    return dv_sysfs_write_str(dir_path, "out");
}

/* H-bridge magnetic-latch IR-cut pulse (verified on XIAOYU 50IPC V10):
 *   filter (滤除红外 / block NIR): A=1, B=0 -> hold 200ms -> A=0 (idle 0,0)
 *   pass   (不滤除红外 / pass NIR): A=0, B=1 -> hold 200ms -> A=1 (idle 1,1) */
static bool dv_ircut_switch_gpio(int gpio_a, int gpio_b, bool pass_ir, bool *out_simulated) {
    if (out_simulated) *out_simulated = false;
    if (gpio_a < 0 || gpio_b < 0) return false;
    if (access("/sys/class/gpio/export", W_OK) != 0) {
        if (out_simulated) *out_simulated = true;
        return true;
    }
    if (!dv_ircut_export_out(gpio_a) || !dv_ircut_export_out(gpio_b)) {
        return false;
    }
    char path_a[96], path_b[96];
    snprintf(path_a, sizeof(path_a), "/sys/class/gpio/gpio%d/value", gpio_a);
    snprintf(path_b, sizeof(path_b), "/sys/class/gpio/gpio%d/value", gpio_b);

    struct timespec hold = {0, 200L * 1000L * 1000L}; /* 200 ms pulse */
    bool ok = true;
    if (!pass_ir) {
        /* 滤除红外 (filter IN) */
        ok = ok && dv_sysfs_write_str(path_a, "1");
        ok = ok && dv_sysfs_write_str(path_b, "0");
        nanosleep(&hold, NULL);
        ok = ok && dv_sysfs_write_str(path_a, "0");
    } else {
        /* 不滤除红外 (pass NIR) */
        ok = ok && dv_sysfs_write_str(path_a, "0");
        ok = ok && dv_sysfs_write_str(path_b, "1");
        nanosleep(&hold, NULL);
        ok = ok && dv_sysfs_write_str(path_a, "1");
    }
    return ok;
}

static uint64_t dv_http_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

static void dv_abs_deadline_ms(struct timespec *ts, int ms) {
    (void)clock_gettime(CLOCK_REALTIME, ts);
    ts->tv_sec += ms / 1000;
    ts->tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts->tv_nsec >= 1000000000L) {
        ts->tv_sec += 1;
        ts->tv_nsec -= 1000000000L;
    }
}

static bool dv_sb_reserve(dv_sb_t *sb, size_t extra) {
    if (sb->oom) {
        return false;
    }
    if (sb->len + extra + 1u <= sb->cap) {
        return true;
    }
    size_t next_cap = sb->cap ? sb->cap * 2u : 8192u;
    while (next_cap < sb->len + extra + 1u) {
        next_cap *= 2u;
    }
    char *p = (char *)realloc(sb->data, next_cap);
    if (!p) {
        sb->oom = true;
        return false;
    }
    sb->data = p;
    sb->cap = next_cap;
    return true;
}

static void dv_sb_append_mem(dv_sb_t *sb, const char *s, size_t n) {
    if (!dv_sb_reserve(sb, n)) {
        return;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void dv_sb_append_str(dv_sb_t *sb, const char *s) {
    dv_sb_append_mem(sb, s, strlen(s));
}

static void dv_sb_append_fmt(dv_sb_t *sb, const char *fmt, ...) {
    if (sb->oom) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    char tmp[128];
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) {
        return;
    }
    if ((size_t)n < sizeof(tmp)) {
        dv_sb_append_mem(sb, tmp, (size_t)n);
        return;
    }
    if (!dv_sb_reserve(sb, (size_t)n)) {
        return;
    }
    va_start(ap, fmt);
    int written = vsnprintf(sb->data + sb->len, sb->cap - sb->len, fmt, ap);
    va_end(ap);
    if (written > 0) {
        sb->len += (size_t)written;
    }
}

static void dv_sb_append_double(dv_sb_t *sb, double v) {
    if (!isfinite(v)) {
        dv_sb_append_str(sb, "null");
        return;
    }
    if (v == 0.0) {
        v = 0.0; /* normalize -0.0 */
    }
    dv_sb_append_fmt(sb, "%.10g", v);
}

static void dv_sb_append_vec3(dv_sb_t *sb, const double v[3]) {
    dv_sb_append_str(sb, "[");
    dv_sb_append_double(sb, v[0]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, v[1]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, v[2]);
    dv_sb_append_str(sb, "]");
}

static void dv_sb_append_json_str(dv_sb_t *sb, const char *s) {
    dv_sb_append_str(sb, "\"");
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            unsigned char c = *p;
            if (c == '"') {
                dv_sb_append_str(sb, "\\\"");
            } else if (c == '\\') {
                dv_sb_append_str(sb, "\\\\");
            } else if (c == '\b') {
                dv_sb_append_str(sb, "\\b");
            } else if (c == '\f') {
                dv_sb_append_str(sb, "\\f");
            } else if (c == '\n') {
                dv_sb_append_str(sb, "\\n");
            } else if (c == '\r') {
                dv_sb_append_str(sb, "\\r");
            } else if (c == '\t') {
                dv_sb_append_str(sb, "\\t");
            } else if (c < 0x20u) {
                dv_sb_append_fmt(sb, "\\u%04x", (unsigned)c);
            } else {
                char ch = (char)c;
                dv_sb_append_mem(sb, &ch, 1u);
            }
        }
    }
    dv_sb_append_str(sb, "\"");
}

static const char *dv_track_state_name(int state) {
    switch (state) {
        case DV_STATE_SEARCHING:   return "SEARCHING";
        case DV_STATE_ACQUIRING:   return "ACQUIRING";
        case DV_STATE_LOCKED:      return "LOCKED";
        case DV_STATE_SOFT_3D:     return "SOFT_3D";
        case DV_STATE_JUMP_REJECT: return "JUMP_REJECT";
        default:                   return "UNKNOWN";
    }
}

static const char *dv_bool_str(bool v) {
    return v ? "true" : "false";
}

static const char *dv_v4l2_ts_source_str(uint8_t src) {
    switch (src) {
        case DV_TS_SRC_V4L2_MONOTONIC_SOE: return "v4l2_monotonic_soe";
        case DV_TS_SRC_V4L2_MONOTONIC_EOF: return "v4l2_monotonic_eof";
        case DV_TS_SRC_V4L2_MONOTONIC_UNSPECIFIED: return "v4l2_monotonic_unspecified";
        case DV_TS_SRC_DQBUF_FALLBACK: return "dqbuf_fallback";
        case DV_TS_SRC_MOCK_SYNTHETIC: return "mock_synthetic";
        default: return "unknown";
    }
}

static const char *dv_ts_replace_reason_str(uint8_t reason) {
    switch (reason) {
        case DV_TS_REPL_NONE: return "none";
        case DV_TS_REPL_DQBUF_OUT_OF_DOMAIN: return "dqbuf_out_of_domain";
        case DV_TS_REPL_NON_MONOTONIC_BUMP: return "non_monotonic_bump";
        case DV_TS_REPL_FUTURE_CLAMP: return "future_clamp";
        case DV_TS_REPL_MISSING_RAW_TS: return "missing_raw_ts";
        default: return "unknown";
    }
}

static void dv_append_cam_ts_json(dv_sb_t *sb, const dv_cam_ts_meta_t *c) {
    const uint32_t ts_type_mask = 0x0000e000u; /* V4L2_BUF_FLAG_TIMESTAMP_MASK */
    const uint32_t ts_src_mask = 0x00070000u;  /* V4L2_BUF_FLAG_TSTAMP_SRC_MASK */
    dv_sb_append_fmt(
        sb,
        "{\"width\":%d,\"height\":%d,\"flip_180\":%d,\"raw_bits\":%d,\"imx415_bin30\":%s,"
        "\"v4l2_seq\":%" PRIu32 ",\"raw_v4l2_ts_us\":%" PRIu64 ",\"normalized_ts_us\":%" PRIu64 ","
        "\"v4l2_flags\":%" PRIu32 ",\"v4l2_ts_type_flag\":%" PRIu32 ",\"v4l2_ts_src_flag\":%" PRIu32 ","
        "\"ts_source\":\"%s\",\"clock_domain\":\"%s\",\"dqbuf_fallback\":%s,"
        "\"ts_replaced\":%s,\"replace_reason\":\"%s\"}",
        c->width, c->height, c->flip_180, c->raw_bits, dv_bool_str(c->imx415_bin30),
        c->v4l2_seq, c->raw_v4l2_ts_us, c->normalized_ts_us,
        c->v4l2_flags, (c->v4l2_flags & ts_type_mask), (c->v4l2_flags & ts_src_mask),
        dv_v4l2_ts_source_str(c->ts_source),
        c->clock_domain_monotonic ? "CLOCK_MONOTONIC" : "unknown",
        dv_bool_str(c->dqbuf_fallback),
        dv_bool_str(c->ts_replaced),
        dv_ts_replace_reason_str(c->replace_reason)
    );
}

static void dv_format_voa_preview_json(const dv_voa_preview_t *p,
                                       bool has_images,
                                       const char *img_sid,
                                       uint64_t img_pair_id,
                                       uint32_t img_c0_seq,
                                       uint32_t img_c1_seq,
                                       bool sync_mode,
                                       const dv_voa_prev_stats_t *st,
                                       dv_sb_t *sb) {
    const char *sid = p->session_id[0] ? p->session_id : "unknown";
    const char *isid = (img_sid && img_sid[0]) ? img_sid : "unknown";
    dv_sb_append_str(sb, "{\"schema\":\"dv_voa_preview_v1\",\"schema_version\":1,\"read_only\":true,"
                         "\"motor_control_available\":false,\"uart_open\":false,\"session_id\":");
    dv_sb_append_json_str(sb, sid);
    dv_sb_append_fmt(
        sb,
        ",\"status_seq\":%" PRIu64 ",\"stereo_pair_id\":%" PRIu64
        ",\"cam0_v4l2_seq\":%" PRIu32 ",\"cam1_v4l2_seq\":%" PRIu32
        ",\"pair_fresh\":%s,\"held\":%s,\"synthetic\":%s,\"calib_loaded\":%s,\"calib_crc32\":",
        p->status_seq, p->stereo_pair_id, p->cam0_v4l2_seq, p->cam1_v4l2_seq,
        dv_bool_str(p->pair_fresh), dv_bool_str(p->held),
        dv_bool_str(p->is_synthetic), dv_bool_str(p->calib_loaded));
    if (p->calib_loaded) {
        dv_sb_append_fmt(sb, "\"0x%08" PRIx32 "\"", p->calib_crc32);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_fmt(sb, ",\"cam0_size\":[%d,%d],\"cam1_size\":[%d,%d],\"cad_label\":",
                     p->cam0_w, p->cam0_h, p->cam1_w, p->cam1_h);
    dv_sb_append_json_str(sb, p->cad_label);
    dv_sb_append_fmt(sb, ",\"p6_source\":%u,\"p6_valid\":%s,\"p6_cam0_mm\":",
                     (unsigned)p->p6_source, dv_bool_str(p->p6_valid));
    if (p->p6_valid) {
        dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"p6_uv0\":[%.2f,%.2f],\"p6_uv1\":[%.2f,%.2f]",
                         p->p6_cam0_mm[0], p->p6_cam0_mm[1], p->p6_cam0_mm[2],
                         p->p6_uv0[0], p->p6_uv0[1], p->p6_uv1[0], p->p6_uv1[1]);
    } else {
        dv_sb_append_str(sb, "null,\"p6_uv0\":null,\"p6_uv1\":null");
    }
    dv_sb_append_fmt(sb, ",\"cad_ref_valid\":%s,\"cad_ref_cam0_mm\":", dv_bool_str(p->cad_ref_valid));
    if (p->cad_ref_valid) {
        dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"cad_ref_uv0\":[%.2f,%.2f],\"cad_ref_uv1\":[%.2f,%.2f]",
                         p->cad_ref_cam0_mm[0], p->cad_ref_cam0_mm[1], p->cad_ref_cam0_mm[2],
                         p->cad_ref_uv0[0], p->cad_ref_uv0[1], p->cad_ref_uv1[0], p->cad_ref_uv1[1]);
    } else {
        dv_sb_append_str(sb, "null,\"cad_ref_uv0\":null,\"cad_ref_uv1\":null");
    }
    dv_sb_append_fmt(sb, ",\"pred_spot_valid\":%s,\"pred_spot_cam0_mm\":", dv_bool_str(p->pred_spot_valid));
    if (p->pred_spot_valid) {
        dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"pred_spot_uv0\":[%.2f,%.2f],\"pred_spot_uv1\":[%.2f,%.2f],\"pred_spot_t_mm\":%.3f",
                         p->pred_spot_cam0_mm[0], p->pred_spot_cam0_mm[1], p->pred_spot_cam0_mm[2],
                         p->pred_spot_uv0[0], p->pred_spot_uv0[1], p->pred_spot_uv1[0], p->pred_spot_uv1[1],
                         p->pred_spot_t_mm);
    } else {
        dv_sb_append_str(sb, "null,\"pred_spot_uv0\":null,\"pred_spot_uv1\":null,\"pred_spot_t_mm\":null");
    }
    dv_sb_append_fmt(sb, ",\"follow_ray_valid\":%s,\"follow_ray_origin_cam0_mm\":",
                     dv_bool_str(p->follow_ray_valid));
    if (p->follow_ray_valid) {
        dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"follow_ray_dir_cam0\":[%.6f,%.6f,%.6f],\"follow_p6_dist_mm\":%.3f",
                         p->follow_ray_origin_cam0_mm[0], p->follow_ray_origin_cam0_mm[1],
                         p->follow_ray_origin_cam0_mm[2],
                         p->follow_ray_dir_cam0[0], p->follow_ray_dir_cam0[1], p->follow_ray_dir_cam0[2],
                         p->follow_p6_dist_mm);
        if (p->follow_ray_start_uv_valid) {
            dv_sb_append_fmt(sb, ",\"follow_ray_start_uv0\":[%.2f,%.2f],\"follow_ray_start_uv1\":[%.2f,%.2f]",
                             p->follow_ray_start_uv0[0], p->follow_ray_start_uv0[1],
                             p->follow_ray_start_uv1[0], p->follow_ray_start_uv1[1]);
        } else {
            dv_sb_append_str(sb, ",\"follow_ray_start_uv0\":null,\"follow_ray_start_uv1\":null");
        }
    } else {
        dv_sb_append_str(sb, "null,\"follow_ray_dir_cam0\":null,\"follow_p6_dist_mm\":null,"
                             "\"follow_ray_start_uv0\":null,\"follow_ray_start_uv1\":null");
    }
    dv_sb_append_fmt(sb, ",\"follow_hit_valid\":%s,\"follow_hit_cam0_mm\":",
                     dv_bool_str(p->follow_hit_valid));
    if (p->follow_hit_valid) {
        dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"follow_hit_uv0\":[%.2f,%.2f],\"follow_hit_uv1\":[%.2f,%.2f],"
                             "\"follow_hit_t_mm\":%.3f,\"follow_hit_p6_offset_mm\":%.3f",
                         p->follow_hit_cam0_mm[0], p->follow_hit_cam0_mm[1], p->follow_hit_cam0_mm[2],
                         p->follow_hit_uv0[0], p->follow_hit_uv0[1],
                         p->follow_hit_uv1[0], p->follow_hit_uv1[1],
                         p->follow_hit_t_mm, p->follow_hit_p6_offset_mm);
    } else {
        dv_sb_append_str(sb, "null,\"follow_hit_uv0\":null,\"follow_hit_uv1\":null,"
                             "\"follow_hit_t_mm\":null,\"follow_hit_p6_offset_mm\":null");
    }
    dv_sb_append_fmt(sb, ",\"follow_invalid_reason\":\"%s\"",
                     dv_voa_preview_reason_str(p->follow_invalid_reason));
    dv_sb_append_fmt(
        sb,
        ",\"valid_surface_tris\":%" PRIu32 ",\"depth_rejected_tris\":%" PRIu32
        ",\"invalid_reason\":\"%s\",\"image_binding\":{\"available\":%s,\"session_id\":",
        p->valid_surface_tris, p->depth_rejected_tris,
        dv_voa_preview_reason_str(p->invalid_reason),
        dv_bool_str(has_images));
    dv_sb_append_json_str(sb, isid);
    dv_sb_append_fmt(
        sb,
        ",\"stereo_pair_id\":%" PRIu64 ",\"cam0_v4l2_seq\":%" PRIu32 ",\"cam1_v4l2_seq\":%" PRIu32 "},"
        "\"async_stats\":{\"mode\":\"%s\",\"submitted_pairs\":%" PRIu64 ",\"published_pairs\":%" PRIu64
        ",\"dropped_pending\":%" PRIu64 ",\"discarded_stale\":%" PRIu64 ",\"encode_failures\":%" PRIu64
        ",\"last_submit_copy_us\":%" PRIu64 ",\"max_submit_copy_us\":%" PRIu64
        ",\"last_encode_us\":%" PRIu64 ",\"max_encode_us\":%" PRIu64 "}}",
        img_pair_id, img_c0_seq, img_c1_seq,
        sync_mode ? "sync" : "async",
        st ? st->submitted_pairs : 0u,
        st ? st->published_pairs : 0u,
        st ? st->dropped_pending : 0u,
        st ? st->discarded_stale : 0u,
        st ? st->encode_failures : 0u,
        st ? st->last_submit_copy_us : 0u,
        st ? st->max_submit_copy_us : 0u,
        st ? st->last_encode_us : 0u,
        st ? st->max_encode_us : 0u);
}

static void dv_format_voa_headless_json(const dv_voa_headless_stats_t *st,
                                        const dv_voa_headless_rec_t *recs,
                                        uint32_t count,
                                        dv_sb_t *sb) {
    dv_sb_append_fmt(
        sb,
        "{\"schema\":\"dv_voa_headless_diag_v1\",\"schema_version\":1,\"read_only\":true,"
        "\"headless_numeric_only\":true,\"jpeg_encoding\":false,\"motor_control_available\":false,\"uart_open\":false,"
        "\"ring_capacity\":%u,\"ring_count\":%u,"
        "\"stats\":{\"evaluated_pairs\":%" PRIu64 ",\"fresh_p6_pairs\":%" PRIu64
        ",\"follow_ray_valid_pairs\":%" PRIu64 ",\"follow_hit_valid_pairs\":%" PRIu64
        ",\"invalid_pairs\":%" PRIu64 ",\"drop_events\":%" PRIu64
        ",\"recover_events\":%" PRIu64 ",\"last_pair_id\":%" PRIu64 "},\"records\":[",
        (unsigned)DV_VOA_HEADLESS_RING_CAP, (unsigned)count,
        st->evaluated_pairs, st->fresh_p6_pairs,
        st->follow_ray_valid_pairs, st->follow_hit_valid_pairs,
        st->invalid_pairs, st->drop_events,
        st->recover_events, st->last_pair_id);
    for (uint32_t i = 0; i < count; ++i) {
        const dv_voa_headless_rec_t *r = &recs[i];
        dv_sb_append_fmt(sb, "%s{\"session_id\":", i ? "," : "");
        dv_sb_append_json_str(sb, r->session_id[0] ? r->session_id : "unknown");
        dv_sb_append_fmt(
            sb,
            ",\"status_seq\":%" PRIu64 ",\"stereo_pair_id\":%" PRIu64
            ",\"cam0_v4l2_seq\":%" PRIu32 ",\"cam1_v4l2_seq\":%" PRIu32
            ",\"pair_fresh\":%s,\"held\":%s,\"synthetic\":%s"
            ",\"p6_source\":%u,\"p6_valid\":%s,\"p6_cam0_mm\":",
            r->status_seq, r->stereo_pair_id, r->cam0_v4l2_seq, r->cam1_v4l2_seq,
            dv_bool_str(r->pair_fresh), dv_bool_str(r->held), dv_bool_str(r->is_synthetic),
            (unsigned)r->p6_source, dv_bool_str(r->p6_valid));
        if (r->p6_valid) {
            dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f]", r->p6_cam0_mm[0], r->p6_cam0_mm[1], r->p6_cam0_mm[2]);
        } else {
            dv_sb_append_str(sb, "null");
        }
        dv_sb_append_fmt(sb, ",\"follow_ray_valid\":%s,\"follow_ray_dir_cam0\":", dv_bool_str(r->follow_ray_valid));
        if (r->follow_ray_valid) {
            dv_sb_append_fmt(sb, "[%.6f,%.6f,%.6f]",
                             r->follow_ray_dir_cam0[0], r->follow_ray_dir_cam0[1], r->follow_ray_dir_cam0[2]);
        } else {
            dv_sb_append_str(sb, "null");
        }
        dv_sb_append_fmt(sb, ",\"follow_hit_valid\":%s,\"follow_hit_cam0_mm\":", dv_bool_str(r->follow_hit_valid));
        if (r->follow_hit_valid) {
            dv_sb_append_fmt(sb, "[%.3f,%.3f,%.3f],\"follow_hit_p6_offset_mm\":%.3f",
                             r->follow_hit_cam0_mm[0], r->follow_hit_cam0_mm[1], r->follow_hit_cam0_mm[2],
                             r->follow_hit_p6_offset_mm);
        } else {
            dv_sb_append_str(sb, "null,\"follow_hit_p6_offset_mm\":null");
        }
        dv_sb_append_fmt(sb, ",\"follow_invalid_reason\":\"%s\",\"pred_spot_valid\":%s,\"invalid_reason\":\"%s\"}",
                         dv_voa_preview_reason_str(r->follow_invalid_reason),
                         dv_bool_str(r->pred_spot_valid),
                         dv_voa_preview_reason_str(r->invalid_reason));
    }
    dv_sb_append_str(sb, "]}");
}

static void dv_format_voa_telemetry_json(const dv_status_snapshot_t *s, dv_sb_t *sb) {
    const char *sid = s->session_id[0] ? s->session_id : "unknown";
    dv_sb_append_str(sb, "{\"schema\":\"dv_voa_telemetry_snapshot_v1\",\"schema_version\":1,\"session_id\":");
    dv_sb_append_json_str(sb, sid);
    dv_sb_append_fmt(
        sb,
        ",\"session_epoch\":%" PRIu32 ",\"status_seq\":%" PRIu64 ",\"stereo_pair_id\":%" PRIu64
        ",\"pair_fresh\":%s,\"held\":%s,\"tracker_start_ts_us\":%" PRIu64 ",\"eval_ts_us\":",
        s->session_epoch, s->seq, s->stereo_pair_id,
        dv_bool_str(s->pair_fresh), dv_bool_str(s->held), s->tracker_start_ts_us
    );
    if (s->eval_ts_us > 0u) {
        dv_sb_append_fmt(sb, "%" PRIu64, s->eval_ts_us);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_fmt(
        sb,
        ",\"eval_clock_domain\":\"%s\",\"calib_loaded\":%s,\"calib_crc32\":",
        (s->eval_ts_us > 0u && s->eval_clock_monotonic) ? "CLOCK_MONOTONIC" : "unknown",
        dv_bool_str(s->calib_loaded)
    );
    if (s->calib_loaded) {
        dv_sb_append_fmt(sb, "\"0x%08" PRIx32 "\"", s->calib_crc32);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, ",\"cam0\":");
    dv_append_cam_ts_json(sb, &s->cam0_ts);
    dv_sb_append_str(sb, ",\"cam1\":");
    dv_append_cam_ts_json(sb, &s->cam1_ts);
    dv_sb_append_str(sb, ",\"signed_sync_delta_ms\":");
    dv_sb_append_double(sb, s->signed_sync_delta_ms);

    /* Same-frame P6 (nose tip) and P12 (chin tip) 3D coords and source flags */
    dv_sb_append_str(sb, ",\"targets\":{\"P6\":{\"xyz_mm\":[");
    dv_sb_append_double(sb, s->nir25.points[6].xyz_cam0_mm[0]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, s->nir25.points[6].xyz_cam0_mm[1]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, s->nir25.points[6].xyz_cam0_mm[2]);
    dv_sb_append_fmt(sb, "],\"source\":%u},\"P12\":{\"xyz_mm\":[", (unsigned)s->nir25.points[6].source);
    dv_sb_append_double(sb, s->nir25.points[12].xyz_cam0_mm[0]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, s->nir25.points[12].xyz_cam0_mm[1]);
    dv_sb_append_str(sb, ",");
    dv_sb_append_double(sb, s->nir25.points[12].xyz_cam0_mm[2]);
    dv_sb_append_fmt(sb, "],\"source\":%u}}", (unsigned)s->nir25.points[12].source);

    /* AA55 raw readback ring history: rx_ts_us strictly separated from encoder_sample_ts_us */
    const dv_aa55_telemetry_t *u = &s->aa55;
    uint32_t win_us = u->rx_history_window_us ? u->rx_history_window_us : DV_AA55_HIST_RETENTION_US;
    uint32_t min_iv = u->rx_history_min_interval_us ? u->rx_history_min_interval_us : DV_AA55_HIST_MIN_INTERVAL_US;
    dv_sb_append_fmt(
        sb,
        ",\"aa55_readbacks\":{\"rx_clock_domain\":\"CLOCK_MONOTONIC\","
        "\"rx_ts_source\":\"uart_rx_monotonic\","
        "\"encoder_sample_ts_source\":\"absent_in_protocol\","
        "\"encoder_sample_clock_domain\":null,"
        "\"link_ok\":%s,\"history_policy\":{\"capacity\":%u,\"retention_window_us\":%" PRIu32
        ",\"min_interval_us\":%" PRIu32 ",\"retained_count\":%u},\"samples\":[",
        dv_bool_str(u->link_ok), (unsigned)DV_AA55_HIST_CAP,
        win_us, min_iv, (unsigned)u->rx_history_count
    );
    uint8_t n = u->rx_history_count <= DV_AA55_HIST_CAP ? u->rx_history_count : (uint8_t)DV_AA55_HIST_CAP;
    for (uint8_t i = 0; i < n; ++i) {
        const dv_aa55_rx_sample_t *rs = &u->rx_history[i];
        dv_sb_append_fmt(sb, "%s{\"session_id\":", i ? "," : "");
        dv_sb_append_json_str(sb, sid);
        dv_sb_append_fmt(sb, ",\"rx_ts_us\":%" PRIu64 ",\"encoder_sample_ts_us\":", rs->rx_ts_us);
        if (rs->has_encoder_sample_ts) {
            dv_sb_append_fmt(sb, "%" PRIu64, rs->encoder_sample_ts_us);
        } else {
            dv_sb_append_str(sb, "null");
        }
        dv_sb_append_fmt(
            sb,
            ",\"rx_seq\":%" PRIu32 ",\"act_yaw_deg\":%.1f,\"act_pitch_deg\":%.1f,\"link_ok\":%s}",
            rs->rx_seq, rs->act_yaw_deg, rs->act_pitch_deg, dv_bool_str(rs->link_ok)
        );
    }
    dv_sb_append_str(sb, "]}}");
}

static void dv_append_vspot_follow_json(dv_sb_t *sb, const dv_vspot_follow_status_t *fl) {
    dv_sb_append_fmt(sb, "{\"active\":%s,\"state\":", dv_bool_str(fl->active));
    dv_sb_append_json_str(sb, fl->state[0] ? fl->state : "IDLE");
    dv_sb_append_fmt(sb, ",\"target_idx\":%d,\"target_label\":", fl->target_idx);
    dv_sb_append_json_str(sb, dv_vspot_landmark_label(fl->target_idx));
    dv_sb_append_fmt(sb, ",\"zero_light_enforced\":%s,\"err_yaw_deg\":",
                     dv_bool_str(fl->zero_light_enforced));
    if (fl->has_err && isfinite(fl->err_yaw_deg)) {
        dv_sb_append_fmt(sb, "%.2f", fl->err_yaw_deg);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, ",\"err_pitch_deg\":");
    if (fl->has_err && isfinite(fl->err_pitch_deg)) {
        dv_sb_append_fmt(sb, "%.2f", fl->err_pitch_deg);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, ",\"cmd_yaw_deg\":");
    if (fl->has_cmd && isfinite(fl->cmd_yaw_deg)) {
        dv_sb_append_fmt(sb, "%.2f", fl->cmd_yaw_deg);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, ",\"cmd_pitch_deg\":");
    if (fl->has_cmd && isfinite(fl->cmd_pitch_deg)) {
        dv_sb_append_fmt(sb, "%.2f", fl->cmd_pitch_deg);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, ",\"target_source\":");
    dv_sb_append_json_str(sb, fl->target_source[0] ? fl->target_source : "none");
    dv_sb_append_str(sb, ",\"last_error\":");
    if (fl->last_error[0] != '\0') {
        dv_sb_append_json_str(sb, fl->last_error);
    } else {
        dv_sb_append_str(sb, "null");
    }
    dv_sb_append_str(sb, "}");
}

static void dv_format_vspot_state_json(const dv_status_snapshot_t *s,
                                       const dv_vspot_eval_result_t *ev,
                                       const dv_vspot_follow_status_t *fl,
                                       bool has_calib,
                                       double baseline_mm,
                                       dv_sb_t *sb) {
    dv_sb_append_str(sb,
        "{\"ok\":true,\"compute_owner\":\"board\","
        "\"readonly_notice\":\"\xe6\x9d\xbf\xe7\xab\xaf\xe7\x8b\xac\xe7\xab\x8b\xe8\xbf\x90\xe7\xae\x97 \xc2\xb7 \xe5\xbc\xba\xe5\x88\xb6\xe6\x97\xa0\xe5\x85\x89 RED=0/IR=0\","
        "\"approximation_badge\":\"CAD \xe8\xbf\x91\xe4\xbc\xbc\xe5\x85\x89\xe8\xbd\xb4 (v56 \xe6\x9c\xba\xe6\xa2\xb0\xe4\xbb\xa3\xe7\x90\x86 \xc2\xb7 \xe6\x9d\xbf\xe7\xab\xaf\xe8\xae\xa1\xe7\xae\x97)\","
        "\"seq\":");
    dv_sb_append_fmt(sb, "%" PRIu64 ",\"fps\":%.1f,\"sync_delta_ms\":%.2f,\"track_state\":",
                     s->seq,
                     isfinite(s->fps) ? s->fps : 0.0,
                     isfinite(s->sync_delta_ms) ? s->sync_delta_ms : 0.0);
    dv_sb_append_json_str(sb, dv_track_state_name(s->track_state));
    dv_sb_append_fmt(sb,
                     ",\"cam0_face_ok\":%s,\"cam1_face_ok\":%s"
                     ",\"cam0_size\":[%d,%d],\"cam1_size\":[%d,%d]",
                     dv_bool_str(s->cam0_face_ok),
                     dv_bool_str(s->cam1_face_ok),
                     s->cam0_w > 0 ? s->cam0_w : 3840,
                     s->cam0_h > 0 ? s->cam0_h : 2160,
                     s->cam1_w > 0 ? s->cam1_w : 1920,
                     s->cam1_h > 0 ? s->cam1_h : 1080);

    dv_sb_append_str(sb, ",\"cam0_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam0_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam0_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"cam1_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam1_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam1_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"points_3d\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        const nir25_solved_point_t *p = &s->nir25.points[i];
        dv_sb_append_str(sb, "{\"xyz_mm\":[");
        dv_sb_append_double(sb, p->xyz_cam0_mm[0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, p->xyz_cam0_mm[1]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, p->xyz_cam0_mm[2]);
        dv_sb_append_fmt(sb, "],\"source\":%u}", (unsigned)p->source);
    }

    size_t n_tris = 0u;
    const uint8_t (*tris)[3] = dv_vspot_triangles(&n_tris);
    dv_sb_append_str(sb, "],\"triangles\":[");
    for (size_t i = 0; i < n_tris; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_fmt(sb, "[%u,%u,%u]", (unsigned)tris[i][0], (unsigned)tris[i][1], (unsigned)tris[i][2]);
    }
    dv_sb_append_str(sb, "],\"calib\":");
    if (has_calib && isfinite(baseline_mm)) {
        dv_sb_append_fmt(sb, "{\"baseline_mm\":%.3f,\"stereo_rms_px\":0.0}", baseline_mm);
    } else {
        dv_sb_append_str(sb, "null");
    }

    dv_sb_append_fmt(sb,
        ",\"stereo_face_distance\":{\"method\":\"stereo_triangulation_cam0_z\",\"valid_face_points\":%d",
        ev->valid_face_points);
    if (ev->has_face_z) {
        dv_sb_append_fmt(sb,
            ",\"face_z_mm\":%.1f,\"face_z_cm\":%.1f,\"face_euclid_mm\":%.1f,\"face_euclid_cm\":%.1f",
            ev->face_z_mm, ev->face_z_mm / 10.0,
            ev->face_euclid_mm, ev->face_euclid_mm / 10.0);
    } else {
        dv_sb_append_str(sb, ",\"face_z_mm\":null,\"face_z_cm\":null,\"face_euclid_mm\":null,\"face_euclid_cm\":null");
    }
    if (ev->has_p6_z) {
        dv_sb_append_fmt(sb, ",\"p6_z_mm\":%.1f,\"p6_z_cm\":%.1f", ev->p6_z_mm, ev->p6_z_mm / 10.0);
    } else {
        dv_sb_append_str(sb, ",\"p6_z_mm\":null,\"p6_z_cm\":null");
    }
    if (ev->has_p12_z) {
        dv_sb_append_fmt(sb, ",\"p12_z_mm\":%.1f,\"p12_z_cm\":%.1f}", ev->p12_z_mm, ev->p12_z_mm / 10.0);
    } else {
        dv_sb_append_str(sb, ",\"p12_z_mm\":null,\"p12_z_cm\":null}");
    }

    dv_sb_append_fmt(sb,
        ",\"aa55\":{\"link_ok\":%s,\"act_yaw_deg\":%.2f,\"act_pitch_deg\":%.2f,\"status_ts_us\":%" PRIu64
        ",\"cmd_red_on\":%s,\"cmd_ir_on\":%s,\"cmd_ir_ma\":%u,\"act_ir_ma\":%u,\"light_manual_active\":%s"
        ",\"v13_homing_valid\":%s,\"homing_state\":%u,\"status_flags\":%u"
        ",\"frame_ref_established\":%s,\"home_epoch\":%u,\"encoder_sample_ts_ms\":%" PRIu32 "}",
        dv_bool_str(s->aa55.link_ok),
        isfinite(s->aa55.act_yaw_deg) ? s->aa55.act_yaw_deg : 0.0,
        isfinite(s->aa55.act_pitch_deg) ? s->aa55.act_pitch_deg : 0.0,
        s->aa55.status_ts_us,
        dv_bool_str(s->aa55.cmd_red_on),
        dv_bool_str(s->aa55.cmd_ir_on),
        s->aa55.cmd_ir_ma,
        s->aa55.act_ir_ma,
        dv_bool_str(s->aa55.light_manual_active),
        dv_bool_str(s->aa55.v13_homing_valid),
        (unsigned)s->aa55.homing_state,
        (unsigned)s->aa55.status_flags,
        dv_bool_str(s->aa55.frame_ref_established),
        (unsigned)s->aa55.home_epoch,
        s->aa55.encoder_sample_ts_ms);

    dv_vspot_optical_axis_t active_oa;
    dv_vspot_get_optical_axis(&active_oa);
    dv_sb_append_fmt(sb, ",\"virtual_spot\":{\"ok\":%s,\"status\":", dv_bool_str(ev->ok));
    dv_sb_append_json_str(sb, ev->status[0] ? ev->status : "NO_SURFACE");
    dv_sb_append_str(sb, ",\"approximation_label\":");
    dv_sb_append_json_str(sb, active_oa.calibrated ? "calibrated_optical_axis" : "v56_cad_proxy_uncalibrated_optics");
    dv_sb_append_str(sb, ",\"axis_source\":");
    dv_sb_append_json_str(sb, active_oa.source[0] ? active_oa.source : "cad_proxy_v56");
    dv_sb_append_str(sb, ",\"axis_calib_id\":");
    dv_sb_append_json_str(sb, active_oa.calib_id);
    dv_sb_append_str(sb, ",\"axis_verdict\":");
    dv_sb_append_json_str(sb, active_oa.verdict);
    dv_sb_append_str(sb, ",\"mesh_mode\":");
    dv_sb_append_json_str(sb, ev->mesh_mode[0] ? ev->mesh_mode : "none");
    dv_sb_append_fmt(sb,
        ",\"valid_triangle_count\":%d"
        ",\"ray_origin_cam0_mm\":[%.2f,%.2f,%.2f]"
        ",\"ray_dir_cam0\":[%.4f,%.4f,%.4f]",
        ev->valid_triangle_count,
        ev->ray_origin_cam0_mm[0], ev->ray_origin_cam0_mm[1], ev->ray_origin_cam0_mm[2],
        ev->ray_dir_cam0[0], ev->ray_dir_cam0[1], ev->ray_dir_cam0[2]);

    if (ev->ok) {
        dv_sb_append_fmt(sb, ",\"spot_cam0_mm\":[%.2f,%.2f,%.2f]",
                         ev->spot_cam0_mm[0], ev->spot_cam0_mm[1], ev->spot_cam0_mm[2]);
        if (ev->has_spot_base) {
            dv_sb_append_fmt(sb, ",\"spot_base_mm\":[%.2f,%.2f,%.2f]",
                             ev->spot_base_mm[0], ev->spot_base_mm[1], ev->spot_base_mm[2]);
        } else {
            dv_sb_append_str(sb, ",\"spot_base_mm\":null");
        }
        dv_sb_append_fmt(sb, ",\"forward_distance_mm\":%.2f", ev->forward_distance_mm);
        if (ev->has_hit_tri) {
            dv_sb_append_fmt(sb, ",\"hit_triangle_indices\":[%d,%d,%d],\"hit_triangle_labels\":[",
                             ev->hit_tri[0], ev->hit_tri[1], ev->hit_tri[2]);
            dv_sb_append_json_str(sb, dv_vspot_landmark_label(ev->hit_tri[0]));
            dv_sb_append_str(sb, ",");
            dv_sb_append_json_str(sb, dv_vspot_landmark_label(ev->hit_tri[1]));
            dv_sb_append_str(sb, ",");
            dv_sb_append_json_str(sb, dv_vspot_landmark_label(ev->hit_tri[2]));
            dv_sb_append_str(sb, "]");
        } else {
            dv_sb_append_str(sb, ",\"hit_triangle_indices\":null,\"hit_triangle_labels\":null");
        }
        if (ev->nearest_landmark_idx >= 0) {
            dv_sb_append_fmt(sb, ",\"nearest_landmark_idx\":%d,\"nearest_landmark_label\":",
                             ev->nearest_landmark_idx);
            dv_sb_append_json_str(sb, dv_vspot_landmark_label(ev->nearest_landmark_idx));
            dv_sb_append_fmt(sb, ",\"nearest_landmark_dist_mm\":%.2f", ev->nearest_landmark_dist_mm);
        } else {
            dv_sb_append_str(sb, ",\"nearest_landmark_idx\":null,\"nearest_landmark_label\":null,\"nearest_landmark_dist_mm\":null");
        }
        if (ev->has_dist_p12) {
            dv_sb_append_fmt(sb, ",\"dist_to_p12_mm\":%.2f", ev->dist_to_p12_mm);
        } else {
            dv_sb_append_str(sb, ",\"dist_to_p12_mm\":null");
        }
        if (ev->has_dist_p6) {
            dv_sb_append_fmt(sb, ",\"dist_to_p6_mm\":%.2f", ev->dist_to_p6_mm);
        } else {
            dv_sb_append_str(sb, ",\"dist_to_p6_mm\":null");
        }
        if (ev->has_spot_uv) {
            dv_sb_append_fmt(sb, ",\"spot_cam0_uv\":[%.2f,%.2f],\"spot_cam1_uv\":[%.2f,%.2f]",
                             ev->spot_cam0_uv[0], ev->spot_cam0_uv[1],
                             ev->spot_cam1_uv[0], ev->spot_cam1_uv[1]);
        } else {
            dv_sb_append_str(sb, ",\"spot_cam0_uv\":null,\"spot_cam1_uv\":null");
        }
    } else {
        dv_sb_append_str(sb,
            ",\"spot_cam0_mm\":null,\"spot_base_mm\":null,\"forward_distance_mm\":null"
            ",\"hit_triangle_indices\":null,\"hit_triangle_labels\":null"
            ",\"nearest_landmark_idx\":null,\"nearest_landmark_label\":null,\"nearest_landmark_dist_mm\":null"
            ",\"dist_to_p12_mm\":null,\"dist_to_p6_mm\":null"
            ",\"spot_cam0_uv\":null,\"spot_cam1_uv\":null");
    }

    dv_sb_append_fmt(sb, ",\"ray_ref_z_mm\":%.1f", ev->ray_ref_z_mm);
    if (ev->has_ray_ref_uv) {
        dv_sb_append_fmt(sb, ",\"ray_ref_cam0_uv\":[%.2f,%.2f],\"ray_ref_cam1_uv\":[%.2f,%.2f]",
                         ev->ray_ref_cam0_uv[0], ev->ray_ref_cam0_uv[1],
                         ev->ray_ref_cam1_uv[0], ev->ray_ref_cam1_uv[1]);
    } else {
        dv_sb_append_str(sb, ",\"ray_ref_cam0_uv\":null,\"ray_ref_cam1_uv\":null");
    }
    dv_sb_append_fmt(sb, ",\"valid_3d_point_count\":%d},\"follow\":", ev->valid_3d_point_count);
    dv_append_vspot_follow_json(sb, fl);
    dv_sb_append_str(sb, "}");
}

static void dv_format_status_json(const dv_status_snapshot_t *s, dv_sb_t *sb) {
    dv_sb_append_fmt(sb,
        "{\"seq\":%" PRIu64
        ",\"timestamp_us\":%" PRIu64
        ",\"fps\":",
        s->seq, s->timestamp_us);
    dv_sb_append_double(sb, s->fps);
    dv_sb_append_str(sb, ",\"sync_delta_ms\":");
    dv_sb_append_double(sb, s->sync_delta_ms);

    dv_sb_append_str(sb, ",\"track_state\":");
    dv_sb_append_json_str(sb, dv_track_state_name(s->track_state));
    dv_sb_append_fmt(sb,
        ",\"track_state_id\":%d"
        ",\"target_id\":%u"
        ",\"cam0_face_ok\":%s"
        ",\"cam1_face_ok\":%s"
        ",\"cam0_hold\":%s"
        ",\"cam1_hold\":%s"
        ",\"cam0_obs_mask\":%u"
        ",\"cam1_obs_mask\":%u"
        ",\"cam0_used_det\":%s"
        ",\"cam1_used_det\":%s"
        ",\"cam0_size\":[%d,%d]"
        ",\"cam1_size\":[%d,%d]",
        s->track_state,
        (unsigned)s->target_id,
        dv_bool_str(s->cam0_face_ok),
        dv_bool_str(s->cam1_face_ok),
        dv_bool_str(s->cam0_hold),
        dv_bool_str(s->cam1_hold),
        (unsigned)s->cam0_obs_mask,
        (unsigned)s->cam1_obs_mask,
        dv_bool_str(s->cam0_used_det),
        dv_bool_str(s->cam1_used_det),
        s->cam0_w, s->cam0_h,
        s->cam1_w, s->cam1_h);

    dv_sb_append_fmt(sb, ",\"head_pose\":{\"valid\":%s,\"yaw_deg\":",
                     dv_bool_str(s->head_pose_valid));
    dv_sb_append_double(sb, s->yaw_deg);
    dv_sb_append_str(sb, ",\"pitch_deg\":");
    dv_sb_append_double(sb, s->pitch_deg);
    dv_sb_append_str(sb, ",\"roll_deg\":");
    dv_sb_append_double(sb, s->roll_deg);
    dv_sb_append_str(sb, "}");

    dv_sb_append_fmt(sb, ",\"preview_mask\":[%u,%u]", s->preview_mask[0], s->preview_mask[1]);
    dv_sb_append_str(sb, ",\"cam0_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam0_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam0_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"cam0_conf\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam0_conf[i]);
    }
    dv_sb_append_str(sb, "],\"cam1_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam1_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam1_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"cam1_conf\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam1_conf[i]);
    }
    dv_sb_append_str(sb, "],\"cam0_src\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_fmt(sb, "%u", (unsigned)s->cam0_src[i]);
    }
    dv_sb_append_str(sb, "],\"cam1_src\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_fmt(sb, "%u", (unsigned)s->cam1_src[i]);
    }
    dv_sb_append_str(sb, "],\"cam0_obs_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam0_obs_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam0_obs_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"cam0_obs_conf\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam0_obs_conf[i]);
    }
    dv_sb_append_str(sb, "],\"cam1_obs_uv\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "[");
        dv_sb_append_double(sb, s->cam1_obs_uv[i][0]);
        dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam1_obs_uv[i][1]);
        dv_sb_append_str(sb, "]");
    }
    dv_sb_append_str(sb, "],\"cam1_obs_conf\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_double(sb, s->cam1_obs_conf[i]);
    }

    dv_sb_append_str(sb, "],\"points_3d\":[");
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (i) dv_sb_append_str(sb, ",");
        dv_sb_append_str(sb, "{\"xyz_mm\":");
        dv_sb_append_vec3(sb, s->nir25.points[i].xyz_cam0_mm);
        dv_sb_append_fmt(sb, ",\"source\":%u}", (unsigned)s->nir25.points[i].source);
    }

    const nir25_safety_result_t *sf = &s->nir25.safety;
    dv_sb_append_fmt(sb,
        "],\"safety\":{\"cutoff_laser\":%s"
        ",\"cutoff_reasons\":%" PRIu32
        ",\"guidance_flags\":%" PRIu32
        ",\"skull_common_count\":%u"
        ",\"reproj_valid\":%s"
        ",\"reproj_rmse_px\":",
        dv_bool_str(sf->cutoff_laser),
        sf->cutoff_reasons,
        sf->guidance_flags,
        (unsigned)sf->skull_common_count,
        dv_bool_str(sf->reproj_valid));
    dv_sb_append_double(sb, sf->reproj_rmse_px);
    dv_sb_append_fmt(sb, ",\"eye_spheres_valid\":%s,\"left_eye_mm\":",
                     dv_bool_str(sf->eye_spheres_valid));
    dv_sb_append_vec3(sb, sf->left_eye_center_cam0_mm);
    dv_sb_append_str(sb, ",\"right_eye_mm\":");
    dv_sb_append_vec3(sb, sf->right_eye_center_cam0_mm);
    dv_sb_append_str(sb, ",\"eye_safe_radius_mm\":");
    dv_sb_append_double(sb, sf->eye_safe_radius_mm);
    dv_sb_append_fmt(sb, ",\"incidence_valid\":%s,\"incidence_deg\":",
                     dv_bool_str(sf->incidence_valid));
    dv_sb_append_double(sb, sf->incidence_deg);
    dv_sb_append_str(sb, "}");

    const nir25_target_geometry_t *tg = &s->nir25.target;
    dv_sb_append_fmt(sb, ",\"target\":{\"valid\":%s,\"center_mm\":",
                     dv_bool_str(tg->valid));
    dv_sb_append_vec3(sb, tg->center_cam0_mm);
    dv_sb_append_str(sb, ",\"normal\":");
    dv_sb_append_vec3(sb, tg->normal_cam0);
    dv_sb_append_str(sb, "}");

    dv_sb_append_fmt(sb,
        ",\"gimbal\":{\"pan_mdeg\":%" PRId32 ",\"tilt_mdeg\":%" PRId32 ",\"flags\":%u}",
        s->gimbal_pan_mdeg, s->gimbal_tilt_mdeg, (unsigned)s->gimbal_flags);

    const dv_aa55_telemetry_t *u = &s->aa55;
    dv_sb_append_fmt(sb,
        ",\"aa55\":{\"enabled\":%s,\"link_ok\":%s,\"armed\":%s,\"motor_on\":%s,"
        "\"web_dark\":%s,\"dark_ready\":%s,\"dark_fault\":%s,\"control_epoch\":%" PRIu32 ","
        "\"v12_ima_mode\":%s,\"last_ctl\":%u,\"cmd_yaw_deg\":%.1f,\"cmd_pitch_deg\":%.1f,"
        "\"act_yaw_deg\":%.1f,\"act_pitch_deg\":%.1f,\"cmd_red_ma\":%u,\"cmd_ir_ma\":%u,"
        "\"act_red_ma\":%u,\"act_ir_ma\":%u,\"cmd_red_on\":%s,\"cmd_ir_on\":%s,\"light_manual_active\":%s,"
        "\"current_valid\":%s,\"batt_valid\":%s,\"vbatt_mv\":%u,\"soc_pct\":%u,"
        "\"status_ts_us\":%" PRIu64 ",\"tx_frames\":%" PRIu32 ",\"rx_status_frames\":%" PRIu32 ",\"rx_batt_frames\":%" PRIu32
        ",\"rx_crc_errors\":%" PRIu32 ",\"tx_timeouts\":%" PRIu32 ",\"safety_mask\":%" PRIu32
        ",\"v13_homing_valid\":%s,\"homing_state\":%u,\"status_flags\":%u"
        ",\"frame_ref_established\":%s,\"home_epoch\":%u,\"encoder_sample_ts_ms\":%" PRIu32 "}",
        dv_bool_str(u->enabled), dv_bool_str(u->link_ok), dv_bool_str(u->armed),
        dv_bool_str(u->motor_on), dv_bool_str(u->web_dark), dv_bool_str(u->dark_ready),
        dv_bool_str(u->dark_fault), u->control_epoch, dv_bool_str(u->v12_ima_mode), u->last_ctl,
        u->cmd_yaw_deg, u->cmd_pitch_deg, u->act_yaw_deg, u->act_pitch_deg,
        u->cmd_red_ma, u->cmd_ir_ma, u->act_red_ma, u->act_ir_ma,
        dv_bool_str(u->cmd_red_on), dv_bool_str(u->cmd_ir_on), dv_bool_str(u->light_manual_active),
        dv_bool_str(u->current_valid), dv_bool_str(u->batt_valid),
        u->vbatt_mv, u->soc_pct, u->status_ts_us, u->tx_frames, u->rx_status_frames, u->rx_batt_frames,
        u->rx_crc_errors, u->tx_timeouts, u->safety_mask,
        dv_bool_str(u->v13_homing_valid), (unsigned)u->homing_state, (unsigned)u->status_flags,
        dv_bool_str(u->frame_ref_established), (unsigned)u->home_epoch, u->encoder_sample_ts_ms);

    dv_sb_append_fmt(sb, ",\"profile\":{\"active\":%s,\"name\":",
                     dv_bool_str(s->personal_template_active));
    dv_sb_append_json_str(sb, s->active_profile);
    dv_sb_append_str(sb, "},\"detector_name\":");
    dv_sb_append_json_str(sb, s->detector_name);

    dv_sb_append_str(sb, ",\"timing\":{\"capture_ms\":");
    dv_sb_append_double(sb, s->timing.capture_ms);
    dv_sb_append_str(sb, ",\"capture_age_ms\":");
    dv_sb_append_double(sb, s->timing.capture_age_ms);
    dv_sb_append_str(sb, ",\"cam0_infer_ms\":");
    dv_sb_append_double(sb, s->timing.cam0_infer_ms);
    dv_sb_append_str(sb, ",\"cam1_infer_ms\":");
    dv_sb_append_double(sb, s->timing.cam1_infer_ms);
    dv_sb_append_str(sb, ",\"inference_ms\":");
    dv_sb_append_double(sb, s->timing.inference_ms);
    dv_sb_append_str(sb, ",\"frame_age_ms\":");
    dv_sb_append_double(sb, s->timing.frame_age_ms);
    dv_sb_append_str(sb, ",\"nir25_ms\":");
    dv_sb_append_double(sb, s->timing.nir25_ms);
    dv_sb_append_str(sb, ",\"gimbal_ms\":");
    dv_sb_append_double(sb, s->timing.gimbal_ms);
    dv_sb_append_str(sb, ",\"loop_total_ms\":");
    dv_sb_append_double(sb, s->timing.loop_total_ms);
    dv_sb_append_str(sb, "}}");
}

static void dv_put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void dv_put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Encodes packed RGB888 into a caller-provided bottom-up 24-bit BMP buffer.
 * Used only for the backward-compatible on-demand `?fmt=bmp` preview path. */
static bool dv_encode_rgb_into_bmp(uint8_t *bmp,
                                   size_t bmp_cap,
                                   const uint8_t *rgb,
                                   int w,
                                   int h,
                                   size_t *out_len) {
    if (!bmp || !rgb || !out_len || w <= 0 || h <= 0) {
        return false;
    }
    size_t row_bytes = (((size_t)w * 3u + 3u) / 4u) * 4u;
    size_t img_bytes = row_bytes * (size_t)h;
    size_t total_bytes = 54u + img_bytes;
    if (bmp_cap < total_bytes) {
        return false;
    }

    memset(bmp, 0, 54u);

    /* BITMAPFILEHEADER (14 bytes) */
    bmp[0] = 'B';
    bmp[1] = 'M';
    dv_put_le32(bmp + 2, (uint32_t)total_bytes);
    dv_put_le32(bmp + 10, 54u);

    /* BITMAPINFOHEADER (40 bytes) */
    dv_put_le32(bmp + 14, 40u);
    dv_put_le32(bmp + 18, (uint32_t)w);
    dv_put_le32(bmp + 22, (uint32_t)h);
    dv_put_le16(bmp + 26, 1u);   /* planes */
    dv_put_le16(bmp + 28, 24u);  /* bpp */
    dv_put_le32(bmp + 30, 0u);   /* BI_RGB (uncompressed) */
    dv_put_le32(bmp + 34, (uint32_t)img_bytes);
    dv_put_le32(bmp + 38, 2835u);
    dv_put_le32(bmp + 42, 2835u);

    size_t src_stride = (size_t)w * 3u;
    size_t pad = row_bytes - src_stride;
    for (int y = 0; y < h; ++y) {
        const uint8_t *src = rgb + (size_t)(h - 1 - y) * src_stride;
        uint8_t *dst = bmp + 54u + (size_t)y * row_bytes;
        int x = 0;
        for (; x + 4 <= w; x += 4) {
            dst[0]  = src[2];  dst[1]  = src[1];  dst[2]  = src[0];
            dst[3]  = src[5];  dst[4]  = src[4];  dst[5]  = src[3];
            dst[6]  = src[8];  dst[7]  = src[7];  dst[8]  = src[6];
            dst[9]  = src[11]; dst[10] = src[10]; dst[11] = src[9];
            src += 12;
            dst += 12;
        }
        for (; x < w; ++x) {
            dst[0] = src[2]; /* B */
            dst[1] = src[1]; /* G */
            dst[2] = src[0]; /* R */
            src += 3;
            dst += 3;
        }
        for (size_t p = 0; p < pad; ++p) {
            dst[p] = 0;
        }
    }

    *out_len = total_bytes;
    return true;
}

static bool dv_server_stopping(dv_http_server_t *srv) {
    if (!srv) {
        return false;
    }
    pthread_mutex_lock(&srv->queue_mu);
    bool stopping = srv->stop;
    pthread_mutex_unlock(&srv->queue_mu);
    return stopping;
}

static bool dv_server_stopping_or_busy(dv_http_server_t *srv, bool check_busy) {
    pthread_mutex_lock(&srv->queue_mu);
    bool res = srv->stop || (check_busy && srv->q_count > 0);
    pthread_mutex_unlock(&srv->queue_mu);
    return res;
}

/* Waits until fd is writable in short slices so dv_http_stop() aborts stalled
 * sends promptly instead of waiting out the full 2 s I/O deadline. */
static int dv_wait_writable(dv_http_server_t *srv, int fd, uint64_t deadline_us) {
    for (;;) {
        uint64_t now_us = dv_http_now_us();
        if (now_us >= deadline_us || dv_server_stopping(srv)) {
            return -1;
        }
        int rem_ms = (int)((deadline_us - now_us + UINT64_C(999)) / UINT64_C(1000));
        if (rem_ms > DV_HTTP_POLL_SLICE_MS) {
            rem_ms = DV_HTTP_POLL_SLICE_MS;
        }
        if (rem_ms < 1) {
            rem_ms = 1;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, rem_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (pr > 0) {
            return (pfd.revents & POLLOUT) ? 0 : -1;
        }
        /* Slice elapsed: re-check deadline and stop flag. */
    }
}

static int dv_send_all(dv_http_server_t *srv, int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    uint64_t deadline_us = dv_http_now_us() + (uint64_t)DV_HTTP_IO_TIMEOUT_MS * UINT64_C(1000);
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > DV_HTTP_SEND_CHUNK_BYTES) {
            chunk = DV_HTTP_SEND_CHUNK_BYTES;
        }
        ssize_t n = send(fd, p + off, chunk, flags);
        if (n > 0) {
            off += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (dv_wait_writable(srv, fd, deadline_us) == 0) {
                continue;
            }
        }
        return -1;
    }
    return 0;
}

static int dv_send_response(dv_http_server_t *srv, int fd, int status, const char *reason,
                            const char *content_type, const char *extra_hdr,
                            const void *body, size_t body_len,
                            size_t content_len_override, bool keep_alive) {
    char hdr[1024];
    size_t clen = body ? body_len : content_len_override;
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Cache-Control: no-store\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "%s"
                     "Connection: %s\r\n"
                     "%s\r\n",
                     status, reason, content_type, clen,
                     extra_hdr ? extra_hdr : "",
                     keep_alive ? "keep-alive" : "close",
                     keep_alive ? "Keep-Alive: timeout=2, max=200\r\n" : "");
    if (n <= 0 || (size_t)n >= sizeof(hdr)) {
        return -1;
    }
    size_t hdr_len = (size_t)n;
    if (!body || body_len == 0) {
        return dv_send_all(srv, fd, hdr, hdr_len);
    }

    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    size_t hdr_off = 0;
    size_t body_off = 0;
    const uint8_t *bptr = (const uint8_t *)body;
    uint64_t deadline_us = dv_http_now_us() + (uint64_t)DV_HTTP_IO_TIMEOUT_MS * UINT64_C(1000);
    while (hdr_off < hdr_len) {
        struct iovec iov[2];
        iov[0].iov_base = (void *)(hdr + hdr_off);
        iov[0].iov_len = hdr_len - hdr_off;
        size_t first_body = body_len - body_off;
        if (first_body > DV_HTTP_SEND_CHUNK_BYTES) {
            first_body = DV_HTTP_SEND_CHUNK_BYTES;
        }
        iov[1].iov_base = (void *)(uintptr_t)(bptr + body_off);
        iov[1].iov_len = first_body;

        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = iov;
        msg.msg_iovlen = 2;

        ssize_t sent = sendmsg(fd, &msg, flags);
        if (sent > 0) {
            size_t u = (size_t)sent;
            size_t hdr_rem = hdr_len - hdr_off;
            if (u <= hdr_rem) {
                hdr_off += u;
            } else {
                hdr_off = hdr_len;
                body_off += (u - hdr_rem);
            }
            continue;
        }
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (dv_wait_writable(srv, fd, deadline_us) == 0) {
                continue;
            }
        }
        return -1;
    }
    if (body_off < body_len) {
        return dv_send_all(srv, fd, bptr + body_off, body_len - body_off);
    }
    return 0;
}

static bool dv_parse_target_id_json(const char *body, int *out_tid) {
    if (!body || !out_tid) {
        return false;
    }
    const char *key = strstr(body, "\"target_id\"");
    if (!key) {
        return false;
    }
    const char *p = key + strlen("\"target_id\"");
    while (*p && isspace((unsigned char)*p)) {
        ++p;
    }
    if (*p != ':') {
        return false;
    }
    ++p;
    while (*p && isspace((unsigned char)*p)) {
        ++p;
    }
    if (!isdigit((unsigned char)*p)) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    long val = strtol(p, &end, 10);
    if (errno != 0 || end == p || val < 0 || val > 9) {
        return false;
    }
    if (*end != '\0' && !isspace((unsigned char)*end) && *end != ',' && *end != '}') {
        return false;
    }
    *out_tid = (int)val;
    return true;
}

static bool dv_trial_valid_id(const char *s) {
    if (!s || s[0] == '\0') {
        return false;
    }
    size_t n = 0;
    for (const char *p = s; *p; ++p) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '_' || c == '-')) {
            return false;
        }
        if (++n > 48u) {
            return false;
        }
    }
    return true;
}

static const char *dv_json_find_value(const char *body, const char *key_name) {
    if (!body || !key_name) {
        return NULL;
    }
    char needle[64];
    int n = snprintf(needle, sizeof(needle), "\"%s\"", key_name);
    if (n <= 0 || (size_t)n >= sizeof(needle)) {
        return NULL;
    }
    const char *k = strstr(body, needle);
    if (!k) {
        return NULL;
    }
    const char *p = k + (size_t)n;
    while (*p && isspace((unsigned char)*p)) {
        ++p;
    }
    if (*p != ':') {
        return NULL;
    }
    ++p;
    while (*p && isspace((unsigned char)*p)) {
        ++p;
    }
    return p;
}

static bool dv_json_get_string(const char *body, const char *key_name, char *out, size_t cap) {
    if (!out || cap == 0) {
        return false;
    }
    const char *p = dv_json_find_value(body, key_name);
    if (!p || *p != '"') {
        return false;
    }
    ++p;
    size_t len = 0;
    while (*p && *p != '"') {
        if (*p == '\\') {
            return false;
        }
        if (len + 1u >= cap) {
            return false;
        }
        out[len++] = *p++;
    }
    if (*p != '"') {
        return false;
    }
    out[len] = '\0';
    return true;
}

static bool dv_json_get_u64(const char *body, const char *key_name, uint64_t *out) {
    if (!out) {
        return false;
    }
    const char *p = dv_json_find_value(body, key_name);
    if (!p || !isdigit((unsigned char)*p)) {
        return false;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(p, &end, 10);
    if (errno != 0 || end == p) {
        return false;
    }
    if (*end != '\0' && !isspace((unsigned char)*end) && *end != ',' && *end != '}') {
        return false;
    }
    *out = (uint64_t)v;
    return true;
}

static bool dv_json_get_bool(const char *body, const char *key_name, bool *out) {
    if (!out) {
        return false;
    }
    const char *p = dv_json_find_value(body, key_name);
    if (!p) {
        return false;
    }
    if (strncmp(p, "true", 4) == 0) {
        *out = true;
        return true;
    }
    if (strncmp(p, "false", 5) == 0) {
        *out = false;
        return true;
    }
    return false;
}

static bool dv_json_get_double(const char *body, const char *key_name, double *out) {
    if (!out) {
        return false;
    }
    const char *p = dv_json_find_value(body, key_name);
    if (!p) {
        return false;
    }
    errno = 0;
    char *end = NULL;
    double v = strtod(p, &end);
    if (errno != 0 || end == p || !isfinite(v)) {
        return false;
    }
    if (*end != '\0' && !isspace((unsigned char)*end) && *end != ',' && *end != '}') {
        return false;
    }
    *out = v;
    return true;
}

static bool dv_query_get_param(const char *query, const char *key, char *out, size_t cap) {
    if (!query || !key || !out || cap == 0) {
        return false;
    }
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t seg_len = amp ? (size_t)(amp - p) : strlen(p);
        if (seg_len > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            size_t vlen = seg_len - klen - 1u;
            if (vlen + 1u > cap) {
                return false;
            }
            memcpy(out, p + klen + 1u, vlen);
            out[vlen] = '\0';
            return true;
        }
        if (!amp) {
            break;
        }
        p = amp + 1;
    }
    return false;
}

static const char *dv_trial_rec_state_str(int s) {
    switch (s) {
        case DV_TRIAL_REC_IDLE:      return "idle";
        case DV_TRIAL_REC_RECORDING: return "recording";
        case DV_TRIAL_REC_SEALING:   return "sealing";
        case DV_TRIAL_REC_SEALED:    return "sealed";
        case DV_TRIAL_REC_ABORTED:   return "aborted";
        case DV_TRIAL_REC_ERROR:     return "error";
        default:                     return "error";
    }
}

static const char *dv_trial_mark_state_str(int s) {
    switch (s) {
        case DV_TRIAL_MARK_NONE:   return "none";
        case DV_TRIAL_MARK_ARMED:  return "armed";
        case DV_TRIAL_MARK_MARKED: return "marked";
        default:                   return "none";
    }
}

static const char *dv_trial_snap_state_str(int s) {
    switch (s) {
        case DV_TRIAL_SNAP_IDLE:    return "idle";
        case DV_TRIAL_SNAP_ARMED:   return "armed";
        case DV_TRIAL_SNAP_WRITING: return "writing";
        case DV_TRIAL_SNAP_READY:   return "ready";
        case DV_TRIAL_SNAP_ERROR:   return "error";
        default:                    return "error";
    }
}

static const char *dv_bayer_phase_str(int p) {
    switch (p) {
        case DV_BAYER_RG10: return "RG10";
        case DV_BAYER_BG10: return "BG10";
        case DV_BAYER_GB10: return "GB10";
        case DV_BAYER_GR10: return "GR10";
        default:            return "BG10";
    }
}

static void dv_trial_copy_str(char *dst, size_t cap, const char *src) {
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

static bool dv_trial_write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n > 0) {
            off += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return false;
    }
    return true;
}

static bool dv_trial_write_file_atomic(const char *final_path, const void *buf, size_t len) {
    char tmp[576];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", final_path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) {
        return false;
    }
    (void)unlink(tmp);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        return false;
    }
    bool ok = dv_trial_write_all_fd(fd, buf, len);
    if (ok && fsync(fd) != 0) {
        ok = false;
    }
    if (close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        (void)unlink(tmp);
        return false;
    }
    if (rename(tmp, final_path) != 0) {
        (void)unlink(tmp);
        return false;
    }
    return true;
}

/* Seal or abort a detached recording FILE outside trial_mu so vision loop never stalls on fsync. */
static bool dv_trial_finish_detached_file(FILE *fp, const char *tmp_path, const char *final_path,
                                          uint64_t recorded_pairs, bool seal) {
    if (!fp) {
        return false;
    }
    bool ok = true;
    if (seal) {
        if (fprintf(fp, "{\"recorded_pairs\":%" PRIu64 "}\n", recorded_pairs) < 0) {
            ok = false;
        }
        if (ok && fflush(fp) != 0) {
            ok = false;
        }
        int fd = fileno(fp);
        if (ok && fd >= 0 && fsync(fd) != 0) {
            ok = false;
        }
    }
    if (fclose(fp) != 0) {
        ok = false;
    }
    if (seal && ok) {
        if (rename(tmp_path, final_path) != 0) {
            (void)unlink(tmp_path);
            return false;
        }
        return true;
    }
    (void)unlink(tmp_path);
    return false;
}

static void dv_trial_format_status_json(dv_http_server_t *srv, dv_sb_t *sb) {
    dv_trial_caps_t caps;
    uint64_t latest_pair_seq;
    dv_trial_rec_t rec;
    dv_trial_snap_t snap;

    pthread_mutex_lock(&srv->trial_mu);
    caps = srv->trial_caps;
    latest_pair_seq = srv->trial_latest_pair_seq;
    rec = srv->trial_rec;
    snap = srv->trial_snap;
    pthread_mutex_unlock(&srv->trial_mu);

    char crc_str[16];
    if (caps.has_calib) {
        snprintf(crc_str, sizeof(crc_str), "%08" PRIx32, caps.calib_crc32);
    } else {
        crc_str[0] = '\0';
    }

    bool rec_active = (rec.state == DV_TRIAL_REC_RECORDING || rec.state == DV_TRIAL_REC_SEALING);
    char buf[2048];
    int n = snprintf(
        buf, sizeof(buf),
        "{\"ok\":true,\"enabled\":%s,\"v2_fp16_active\":%s,\"has_calib\":%s,"
        "\"calib_crc32\":\"%s\",\"sizes\":[[%u,%u],[%u,%u]],\"flip_180\":[%d,%d],"
        "\"bayer_phase\":[\"%s\",\"%s\"],\"stream_gen\":%" PRIu64 ",\"latest_pair_seq\":%" PRIu64 ","
        "\"recording\":{\"active\":%s,\"state\":\"%s\",\"kind\":\"%s\",\"session_id\":\"%s\","
        "\"started_after_pair_seq\":%" PRIu64 ",\"first_pair_seq\":%" PRIu64 ",\"last_pair_seq\":%" PRIu64 ","
        "\"recorded_pairs\":%" PRIu64 ",\"bytes_written\":%" PRIu64 ","
        "\"mark_state\":\"%s\",\"mark_requested_after_pair_seq\":%" PRIu64 ","
        "\"move_start_pair_seq\":%" PRIu64 ",\"stationary_end_pair_seq\":%" PRIu64 ","
        "\"error\":\"%s\"},"
        "\"snapshot\":{\"state\":\"%s\",\"snapshot_id\":\"%s\",\"pair_seq\":%" PRIu64 ","
        "\"sync_delta_ms\":%.3f,\"cam0_seq\":%" PRIu32 ",\"cam1_seq\":%" PRIu32 ","
        "\"cam0_ts_us\":%" PRIu64 ",\"cam1_ts_us\":%" PRIu64 ","
        "\"sizes\":[[%d,%d],[%d,%d]],\"error\":\"%s\"}}",
        caps.enabled ? "true" : "false",
        caps.v2_fp16_active ? "true" : "false",
        caps.has_calib ? "true" : "false",
        crc_str,
        caps.w0, caps.h0, caps.w1, caps.h1,
        caps.flip_180[0], caps.flip_180[1],
        dv_bayer_phase_str(caps.bayer_phase[0]),
        dv_bayer_phase_str(caps.bayer_phase[1]),
        caps.stream_gen,
        latest_pair_seq,
        rec_active ? "true" : "false",
        dv_trial_rec_state_str(rec.state),
        rec.kind,
        rec.session_id,
        rec.started_after_pair_seq,
        rec.first_pair_seq,
        rec.last_pair_seq,
        rec.recorded_pairs,
        rec.bytes_written,
        dv_trial_mark_state_str(rec.mark_state),
        rec.mark_requested_after_pair_seq,
        rec.move_start_pair_seq,
        rec.stationary_end_pair_seq,
        rec.error_msg,
        dv_trial_snap_state_str(snap.state),
        snap.snapshot_id,
        snap.pair_seq,
        isfinite(snap.sync_delta_ms) ? snap.sync_delta_ms : 0.0,
        snap.cam_seq[0], snap.cam_seq[1],
        snap.cam_ts_us[0], snap.cam_ts_us[1],
        snap.width[0], snap.height[0], snap.width[1], snap.height[1],
        snap.error_msg);
    if (n > 0) {
        size_t len = (size_t)n;
        if (len >= sizeof(buf)) {
            len = sizeof(buf) - 1u;
        }
        dv_sb_append_mem(sb, buf, len);
    }
}

static int dv_send_file_no_store(dv_http_server_t *srv, int cfd, const char *path,
                                 const char *content_type, bool is_head, bool use_ka) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const char *nf = "{\"ok\":false,\"error\":\"not found\"}";
        return dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                NULL, nf, strlen(nf), 0, use_ka);
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        const char *nf = "{\"ok\":false,\"error\":\"not found\"}";
        return dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                NULL, nf, strlen(nf), 0, use_ka);
    }
    size_t fsize = (size_t)st.st_size;
    int rc = dv_send_response(srv, cfd, 200, "OK", content_type, NULL,
                              NULL, 0, fsize, use_ka);
    if (rc != 0 || is_head || fsize == 0) {
        close(fd);
        return rc;
    }
    uint8_t chunk[32768];
    size_t sent = 0;
    while (sent < fsize) {
        size_t to_read = fsize - sent;
        if (to_read > sizeof(chunk)) {
            to_read = sizeof(chunk);
        }
        ssize_t r = read(fd, chunk, to_read);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            rc = -1;
            break;
        }
        if (r == 0) {
            rc = -1;
            break;
        }
        if (dv_send_all(srv, cfd, chunk, (size_t)r) != 0) {
            rc = -1;
            break;
        }
        sent += (size_t)r;
    }
    close(fd);
    return rc;
}

static void *dv_trial_snap_writer_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    for (;;) {
        pthread_mutex_lock(&srv->trial_mu);
        while (!srv->trial_snap_stop && !srv->trial_snap.has_work) {
            pthread_cond_wait(&srv->trial_snap_cv, &srv->trial_mu);
        }
        if (srv->trial_snap_stop) {
            pthread_mutex_unlock(&srv->trial_mu);
            break;
        }
        /* Extract job metadata; buffers stay exclusively owned by writer while state == WRITING. */
        char snap_id[64];
        dv_trial_copy_str(snap_id, sizeof(snap_id), srv->trial_snap.snapshot_id);
        char trial_dir[DV_MAX_PATH_LEN];
        dv_trial_copy_str(trial_dir, sizeof(trial_dir), srv->cfg.trial_dir);
        dv_trial_caps_t caps = srv->trial_caps;
        uint64_t pair_seq = srv->trial_snap.pair_seq;
        double sync_delta_ms = srv->trial_snap.sync_delta_ms;
        uint32_t cam_seq[2] = {srv->trial_snap.cam_seq[0], srv->trial_snap.cam_seq[1]};
        uint64_t cam_ts[2] = {srv->trial_snap.cam_ts_us[0], srv->trial_snap.cam_ts_us[1]};
        int width[2] = {srv->trial_snap.width[0], srv->trial_snap.width[1]};
        int height[2] = {srv->trial_snap.height[0], srv->trial_snap.height[1]};
        int stride[2] = {srv->trial_snap.stride[0], srv->trial_snap.stride[1]};
        int bayer[2] = {srv->trial_snap.bayer_phase[0], srv->trial_snap.bayer_phase[1]};
        int flip[2] = {srv->trial_snap.flip_180[0], srv->trial_snap.flip_180[1]};
        size_t raw_len[2] = {srv->trial_snap.raw_len[0], srv->trial_snap.raw_len[1]};
        const uint8_t *raw_ptr[2] = {srv->trial_snap.raw_buf[0], srv->trial_snap.raw_buf[1]};
        pthread_mutex_unlock(&srv->trial_mu);

        bool ok = true;
        char err[128];
        err[0] = '\0';

        char snap_dir[512];
        char p_cam0[576], p_cam1[576], p_manifest[576];
        int dn = snprintf(snap_dir, sizeof(snap_dir), "%s/snap_%s", trial_dir, snap_id);
        if (dn <= 0 || (size_t)dn >= sizeof(snap_dir)) {
            ok = false;
            dv_trial_copy_str(err, sizeof(err), "snapshot_path_too_long");
        }
        if (ok) {
            (void)mkdir(trial_dir, 0700);
            if (mkdir(snap_dir, 0700) != 0 && errno != EEXIST) {
                ok = false;
                dv_trial_copy_str(err, sizeof(err), "mkdir_failed");
            }
        }
        if (ok) {
            snprintf(p_cam0, sizeof(p_cam0), "%s/cam0.raw10", snap_dir);
            snprintf(p_cam1, sizeof(p_cam1), "%s/cam1.raw10", snap_dir);
            snprintf(p_manifest, sizeof(p_manifest), "%s/manifest.json", snap_dir);
            if (!dv_trial_write_file_atomic(p_cam0, raw_ptr[0], raw_len[0]) ||
                !dv_trial_write_file_atomic(p_cam1, raw_ptr[1], raw_len[1])) {
                ok = false;
                dv_trial_copy_str(err, sizeof(err), "raw10_write_failed");
            }
        }
        if (ok) {
            char crc_str[16];
            if (caps.has_calib) {
                snprintf(crc_str, sizeof(crc_str), "%08" PRIx32, caps.calib_crc32);
            } else {
                crc_str[0] = '\0';
            }
            char manifest[1024];
            int mn = snprintf(
                manifest, sizeof(manifest),
                "{\"version\":1,\"snapshot_id\":\"%s\",\"pair_seq\":%" PRIu64 ","
                "\"stream_gen\":%" PRIu64 ",\"calib_crc32\":\"%s\",\"sync_delta_ms\":%.4f,"
                "\"cams\":["
                "{\"cam\":0,\"seq\":%" PRIu32 ",\"timestamp_us\":%" PRIu64 ","
                "\"width\":%d,\"height\":%d,\"stride\":%d,\"bayer_phase\":\"%s\","
                "\"flip_180\":%d,\"exposure\":%d,\"gain\":%d,\"data_bytes\":%zu},"
                "{\"cam\":1,\"seq\":%" PRIu32 ",\"timestamp_us\":%" PRIu64 ","
                "\"width\":%d,\"height\":%d,\"stride\":%d,\"bayer_phase\":\"%s\","
                "\"flip_180\":%d,\"exposure\":%d,\"gain\":%d,\"data_bytes\":%zu}]}\n",
                snap_id, pair_seq, caps.stream_gen, crc_str,
                isfinite(sync_delta_ms) ? sync_delta_ms : 0.0,
                cam_seq[0], cam_ts[0], width[0], height[0], stride[0],
                dv_bayer_phase_str(bayer[0]), flip[0], caps.cam_exp[0], caps.cam_gain[0], raw_len[0],
                cam_seq[1], cam_ts[1], width[1], height[1], stride[1],
                dv_bayer_phase_str(bayer[1]), flip[1], caps.cam_exp[1], caps.cam_gain[1], raw_len[1]);
            if (mn <= 0 || (size_t)mn >= sizeof(manifest) ||
                !dv_trial_write_file_atomic(p_manifest, manifest, (size_t)mn)) {
                ok = false;
                dv_trial_copy_str(err, sizeof(err), "manifest_write_failed");
            }
        }

        pthread_mutex_lock(&srv->trial_mu);
        srv->trial_snap.has_work = false;
        if (ok) {
            srv->trial_snap.state = DV_TRIAL_SNAP_READY;
            srv->trial_snap.error_msg[0] = '\0';
        } else {
            srv->trial_snap.state = DV_TRIAL_SNAP_ERROR;
            dv_trial_copy_str(srv->trial_snap.error_msg, sizeof(srv->trial_snap.error_msg), err);
        }
        pthread_mutex_unlock(&srv->trial_mu);
    }
    return NULL;
}

static int dv_ci_prefix(const char *line, const char *prefix) {
    while (*prefix) {
        if (tolower((unsigned char)*line) != tolower((unsigned char)*prefix)) {
            return 0;
        }
        ++line;
        ++prefix;
    }
    return 1;
}

static bool dv_ci_contains(const char *s, size_t slen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || nlen > slen) {
        return false;
    }
    for (size_t i = 0; i + nlen <= slen; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            if (tolower((unsigned char)s[i + j]) != tolower((unsigned char)needle[j])) {
                break;
            }
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

static void dv_handle_client(dv_http_server_t *srv, int cfd, char *req, dv_sb_t *sb) {
    /* On macOS/BSD, accept() inherits O_NONBLOCK from listen_fd; clear it so
     * SO_RCVTIMEO / SO_SNDTIMEO control blocking reads and writes cleanly.
     */
    int cflags = fcntl(cfd, F_GETFL, 0);
    if (cflags >= 0 && (cflags & O_NONBLOCK)) {
        (void)fcntl(cfd, F_SETFL, cflags & ~O_NONBLOCK);
    }
    struct timeval tv;
    tv.tv_sec = DV_HTTP_IO_TIMEOUT_MS / 1000;
    tv.tv_usec = (DV_HTTP_IO_TIMEOUT_MS % 1000) * 1000;
    (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int sndbuf = DV_HTTP_SNDBUF_BYTES;
    (void)setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
#ifdef SO_NOSIGPIPE
    (void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    size_t got = 0;
    req[0] = '\0';
    int reqs_served = 0;

    for (;;) {
        const char *hdr_end = NULL;
        size_t content_len = 0;
        size_t hdr_len = 0;
        bool parsed_hdr = false;
        bool hdr_conn_close = false;
        bool hdr_conn_ka = false, follow_header = false;

        int idle_timeout_ms = (reqs_served == 0) ? DV_HTTP_IO_TIMEOUT_MS : DV_HTTP_KEEPALIVE_IDLE_MS;
        int poll_slice_ms = (reqs_served == 0) ? 100 : 25;
        uint64_t recv_deadline_us = dv_http_now_us() + (uint64_t)idle_timeout_ms * UINT64_C(1000);

        for (;;) {
            if (!parsed_hdr && got >= 4u) {
                hdr_end = strstr(req, "\r\n\r\n");
                if (hdr_end) {
                    parsed_hdr = true;
                    hdr_len = (size_t)(hdr_end - req) + 4u;
                    const char *line = req;
                    while (line < hdr_end) {
                        const char *eol = strstr(line, "\r\n");
                        if (!eol || eol > hdr_end) {
                            break;
                        }
                        if ((size_t)(eol-line)==strlen("X-DV-Follow: 1") && dv_ci_prefix(line,"X-DV-Follow: 1"))
                            follow_header=true;
                        if (dv_ci_prefix(line, "content-length:")) {
                            const char *v = line + strlen("content-length:");
                            while (v < eol && (*v == ' ' || *v == '\t')) {
                                ++v;
                            }
                            long cl = strtol(v, NULL, 10);
                            if (cl > 0) {
                                content_len = (size_t)cl;
                            }
                        } else if (dv_ci_prefix(line, "connection:")) {
                            const char *v = line + strlen("connection:");
                            size_t vlen = (size_t)(eol - v);
                            if (dv_ci_contains(v, vlen, "close")) {
                                hdr_conn_close = true;
                            } else if (dv_ci_contains(v, vlen, "keep-alive")) {
                                hdr_conn_ka = true;
                            }
                        }
                        line = eol + 2;
                    }
                    if (hdr_len + content_len > DV_HTTP_MAX_REQ_BYTES) {
                        const char *err = "{\"ok\":false,\"error\":\"payload too large\"}";
                        (void)dv_send_response(srv, cfd,413, "Payload Too Large", "application/json",
                                               NULL, err, strlen(err), 0, false);
                        return;
                    }
                }
            }
            if (parsed_hdr && got >= hdr_len + content_len) {
                break;
            }
            if (got >= DV_HTTP_MAX_REQ_BYTES) {
                return;
            }

            uint64_t now_us = dv_http_now_us();
            if (now_us >= recv_deadline_us) {
                return;
            }
            int rem_ms = (int)((recv_deadline_us - now_us + UINT64_C(999)) / UINT64_C(1000));
            int wait_ms = rem_ms < poll_slice_ms ? rem_ms : poll_slice_ms;
            if (wait_ms < 1) {
                wait_ms = 1;
            }
            struct pollfd rpfd;
            rpfd.fd = cfd;
            rpfd.events = POLLIN;
            rpfd.revents = 0;
            int pr = poll(&rpfd, 1, wait_ms);
            if (pr < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return;
            }
            if (pr == 0) {
                /* Yield idle keep-alive sockets immediately if another client is waiting. */
                if (dv_server_stopping_or_busy(srv, reqs_served > 0 && got == 0)) {
                    return;
                }
                continue;
            }
            ssize_t n = recv(cfd, req + got, DV_HTTP_MAX_REQ_BYTES - got, 0);
            if (n <= 0) {
                if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                    continue;
                }
                return;
            }
            got += (size_t)n;
            req[got] = '\0';
        }

        if (!parsed_hdr) {
            return;
        }

        size_t total_req_len = hdr_len + content_len;
        char saved_ch = req[total_req_len];
        req[total_req_len] = '\0';

        char method[16];
        char raw_path[256];
        char proto[16];
        method[0] = '\0';
        raw_path[0] = '\0';
        proto[0] = '\0';
        int nfields = sscanf(req, "%15s %255s %15s", method, raw_path, proto);
        if (nfields < 2) {
            const char *err = "{\"ok\":false,\"error\":\"bad request\"}";
            (void)dv_send_response(srv, cfd,400, "Bad Request", "application/json",
                                   NULL, err, strlen(err), 0, false);
            return;
        }

        bool client_wants_ka = (nfields >= 3 && strcmp(proto, "HTTP/1.1") == 0);
        if (hdr_conn_close) {
            client_wants_ka = false;
        } else if (hdr_conn_ka) {
            client_wants_ka = true;
        }
        bool use_ka = client_wants_ka &&
                      (reqs_served + 1 < DV_HTTP_KEEPALIVE_MAX_REQS) &&
                      !dv_server_stopping_or_busy(srv, true);

        char *qmark = strchr(raw_path, '?');
        const char *query = "";
        if (qmark) {
            *qmark = '\0';
            query = qmark + 1;
        }

        int send_rc = 0;
        bool is_head = (strcmp(method, "HEAD") == 0);
        bool is_get = (strcmp(method, "GET") == 0);

        if (strcmp(method, "OPTIONS") == 0) {
            send_rc = dv_send_response(srv, cfd,204, "No Content", "text/plain",
                                       "Access-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\n"
                                       "Access-Control-Allow-Headers: Content-Type\r\n",
                                       NULL, 0, 0, use_ka);
        } else if ((srv->cfg.voa_preview_enabled || srv->cfg.voa_headless_diag) && strcmp(method, "POST") == 0) {
            const char *err = "{\"ok\":false,\"error\":\"read-only voa diagnostic/preview mode: write/capture/record/control POST forbidden\"}";
            send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                       NULL, err, strlen(err), 0, use_ka);
        } else if ((is_get || is_head) &&
                   (strcmp(raw_path, "/") == 0 || strcmp(raw_path, "/index.html") == 0)) {
            size_t ui_len = strlen(DV_PORTAL_UI_HTML);
            send_rc = dv_send_response(srv, cfd, 200, "OK", "text/html; charset=utf-8", NULL,
                                       is_head ? NULL : DV_PORTAL_UI_HTML,
                                       is_head ? 0 : ui_len, ui_len, use_ka);
        } else if ((is_get || is_head) &&
                   (strcmp(raw_path, "/manual") == 0 || strcmp(raw_path, "/manual/") == 0)) {
            size_t ui_len = strlen(DV_THIN_UI_HTML);
            send_rc = dv_send_response(srv, cfd, 200, "OK", "text/html; charset=utf-8", NULL,
                                       is_head ? NULL : DV_THIN_UI_HTML,
                                       is_head ? 0 : ui_len, ui_len, use_ka);
        } else if ((is_get || is_head) &&
                   (!strcmp(raw_path, "/motion") || !strcmp(raw_path, "/motion/"))) {
            size_t len = sizeof(DV_MOTION_HTML) - 1;
            send_rc = dv_send_response(srv, cfd, 200, "OK", "text/html; charset=utf-8",
                                       NULL, is_head ? NULL : DV_MOTION_HTML,
                                       is_head ? 0 : len, len, use_ka);
        } else if ((is_get || is_head) && strcmp(raw_path, "/api/health") == 0) {
            const char *body = "{\"ok\":true,\"service\":\"dualvisiond\"}";
            size_t blen = strlen(body);
            send_rc = dv_send_response(srv, cfd,200, "OK", "application/json", NULL,
                                       is_head ? NULL : body,
                                       is_head ? 0 : blen, blen, use_ka);
        } else if (is_get && strcmp(raw_path, "/api/voa/headless") == 0) {
            if (!srv->cfg.voa_headless_diag) {
                const char *err = "{\"ok\":false,\"error\":\"voa headless diagnostic disabled\"}";
                send_rc = dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                dv_voa_headless_stats_t hst;
                dv_voa_headless_rec_t *copy = NULL;
                uint32_t cnt = 0;
                pthread_mutex_lock(srv->mu);
                hst = srv->voa_headless_stats;
                cnt = srv->voa_headless_count;
                if (cnt > 0u) {
                    copy = (dv_voa_headless_rec_t *)malloc((size_t)cnt * sizeof(dv_voa_headless_rec_t));
                    if (copy) {
                        uint32_t start = (srv->voa_headless_head + DV_VOA_HEADLESS_RING_CAP - cnt) %
                                         DV_VOA_HEADLESS_RING_CAP;
                        for (uint32_t i = 0; i < cnt; ++i) {
                            copy[i] = srv->voa_headless_ring[(start + i) % DV_VOA_HEADLESS_RING_CAP];
                        }
                    } else {
                        cnt = 0;
                    }
                }
                pthread_mutex_unlock(srv->mu);

                sb->len = 0;
                sb->oom = false;
                dv_format_voa_headless_json(&hst, copy, cnt, sb);
                free(copy);
                if (sb->oom || !sb->data) {
                    const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, false);
                    use_ka = false;
                } else {
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                               sb->data, sb->len, 0, use_ka);
                }
            }
        } else if (is_get && strcmp(raw_path, "/api/voa/preview") == 0) {
            if (!srv->cfg.voa_preview_enabled && !srv->cfg.voa_headless_diag) {
                const char *err = "{\"ok\":false,\"error\":\"voa preview disabled\"}";
                send_rc = dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                dv_voa_preview_t prev;
                dv_voa_prev_stats_t vstats;
                bool has_img = false;
                char img_sid[32] = {0};
                uint64_t img_pair = 0;
                uint32_t img_c0 = 0, img_c1 = 0;
                pthread_mutex_lock(srv->mu);
                prev = srv->voa_preview;
                vstats = srv->voa_prev_stats;
                has_img = srv->voa_prev_has_images;
                memcpy(img_sid, srv->voa_prev_img_session, sizeof(img_sid));
                img_pair = srv->voa_prev_img_pair_id;
                img_c0 = srv->voa_prev_img_cam_seq[0];
                img_c1 = srv->voa_prev_img_cam_seq[1];
                pthread_mutex_unlock(srv->mu);

                sb->len = 0;
                sb->oom = false;
                dv_format_voa_preview_json(&prev, has_img, img_sid, img_pair, img_c0, img_c1,
                                           srv->cfg.voa_preview_sync, &vstats, sb);
                if (sb->oom || !sb->data) {
                    const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, false);
                    use_ka = false;
                } else {
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                               sb->data, sb->len, 0, use_ka);
                }
            }
        } else if (is_get && (strcmp(raw_path, "/api/voa/preview/frame/0") == 0 ||
                              strcmp(raw_path, "/api/voa/preview/frame/1") == 0)) {
            if (!srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"voa preview disabled\"}";
                send_rc = dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                int cam_idx = (raw_path[strlen(raw_path) - 1] == '1') ? 1 : 0;
                uint8_t *copy = NULL;
                size_t len = 0;
                char img_sid[32] = {0};
                uint64_t img_pair = 0;
                uint32_t img_c0 = 0, img_c1 = 0;
                pthread_mutex_lock(srv->mu);
                if (srv->voa_prev_has_images && srv->voa_prev_jpeg[cam_idx] && srv->voa_prev_jpeg_len[cam_idx] > 0) {
                    len = srv->voa_prev_jpeg_len[cam_idx];
                    copy = (uint8_t *)malloc(len);
                    if (copy) {
                        memcpy(copy, srv->voa_prev_jpeg[cam_idx], len);
                        memcpy(img_sid, srv->voa_prev_img_session, sizeof(img_sid));
                        img_pair = srv->voa_prev_img_pair_id;
                        img_c0 = srv->voa_prev_img_cam_seq[0];
                        img_c1 = srv->voa_prev_img_cam_seq[1];
                    }
                }
                pthread_mutex_unlock(srv->mu);
                if (!copy || len == 0) {
                    const char *err = "{\"ok\":false,\"error\":\"no paired preview frame yet\"}";
                    send_rc = dv_send_response(srv, cfd, 503, "Service Unavailable", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    char extra[256];
                    snprintf(extra, sizeof(extra),
                             "X-DV-Session-Id: %s\r\nX-DV-Pair-Id: %" PRIu64 "\r\n"
                             "X-DV-Cam0-Seq: %" PRIu32 "\r\nX-DV-Cam1-Seq: %" PRIu32 "\r\n",
                             img_sid[0] ? img_sid : "unknown", img_pair, img_c0, img_c1);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "image/jpeg", extra,
                                               copy, len, 0, use_ka);
                    free(copy);
                }
            }
        } else if (is_get && strcmp(raw_path, "/api/voa/telemetry") == 0) {
            if (!srv->cfg.voa_telemetry_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"voa telemetry diagnostic disabled\"}";
                send_rc = dv_send_response(srv, cfd, 404, "Not Found", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                dv_status_snapshot_t snap;
                pthread_mutex_lock(srv->mu);
                snap = srv->snapshot;
                pthread_mutex_unlock(srv->mu);

                sb->len = 0;
                sb->oom = false;
                dv_format_voa_telemetry_json(&snap, sb);
                if (sb->oom || !sb->data) {
                    const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, false);
                    use_ka = false;
                } else {
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                               sb->data, sb->len, 0, use_ka);
                }
            }
        } else if (is_get && strcmp(raw_path, "/api/status") == 0) {
            dv_status_snapshot_t snap;
            pthread_mutex_lock(srv->mu);
            snap = srv->snapshot;
            pthread_mutex_unlock(srv->mu);

            sb->len = 0;
            sb->oom = false;
            dv_format_status_json(&snap, sb);
            if (sb->oom || !sb->data) {
                const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                send_rc = dv_send_response(srv, cfd,500, "Internal Server Error", "application/json",
                                           NULL, err, strlen(err), 0, false);
                use_ka = false;
            } else {
                send_rc = dv_send_response(srv, cfd,200, "OK", "application/json", NULL,
                                           sb->data, sb->len, 0, use_ka);
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/target") == 0) {
            const char *body = req + hdr_len;
            int tid = -1;
            if (srv->cfg.target_read_only || srv->cfg.voa_preview_enabled) {
                const char *err = srv->cfg.voa_preview_enabled
                    ? "{\"ok\":false,\"error\":\"read-only voa preview mode: target control forbidden\"}"
                    : "{\"ok\":false,\"error\":\"CLI target locked\"}";
                send_rc = dv_send_response(srv,cfd,403,"Forbidden","application/json",
                                           NULL,err,strlen(err),0,use_ka);
            } else if (!dv_parse_target_id_json(body, &tid)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid target_id (expected 0..9)\"}";
                send_rc = dv_send_response(srv, cfd,400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                pthread_mutex_lock(srv->mu);
                srv->snapshot.target_id = (uint8_t)tid;
                dv_target_change_fn cb = srv->cfg.on_target_change;
                void *cb_ctx = srv->cfg.user_ctx;
                pthread_mutex_unlock(srv->mu);

                if (cb) {
                    cb((uint8_t)tid, cb_ctx);
                }
                char resp[64];
                int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"target_id\":%d}", tid);
                send_rc = dv_send_response(srv, cfd,200, "OK", "application/json", NULL,
                                           resp, (size_t)rn, 0, use_ka);
            }
        } else if (!strcmp(method,"POST") && !strcmp(raw_path,"/api/aa55/follow")) {
            if (srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa preview mode: motion control forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
            /* Custom header excluded from CORS preflight. Allow plain stop beacons. */
            const char *body=req+hdr_len;
            bool stop=content_len==4 && !memcmp(body,"stop",4);
            char action[6]={0}, extra;
            uint32_t epoch=0;
            bool valid=stop || (follow_header && content_len<=16 && strlen(body)==content_len &&
                sscanf(body,"%5[a-z]:%10" SCNu32 "%c",action,&epoch,&extra)==2 &&
                (!strcmp(action,"start") || !strcmp(action,"keep")));
            pthread_mutex_lock(srv->mu);
            bool ok=valid && (srv->follow_control ?
                srv->follow_control(srv->follow_ctx,stop?"stop":action,epoch) : stop);
            pthread_mutex_unlock(srv->mu);
            const char *reply=ok?"{\"ok\":true}":"{\"ok\":false}";
            send_rc=dv_send_response(srv,cfd,ok?200:409,ok?"OK":"Conflict","application/json",
                                     NULL,reply,strlen(reply),0,use_ka);
            }
        } else if (is_get && strcmp(raw_path, "/api/virtual-spot/state") == 0) {
            dv_status_snapshot_t snap_copy;
            dv_vspot_eval_result_t ev_copy;
            dv_vspot_follow_status_t fl_copy;
            bool has_calib = false;
            double baseline_mm = 0.0;
            pthread_mutex_lock(srv->mu);
            snap_copy = srv->snapshot;
            if (srv->vspot_has_eval) {
                ev_copy = srv->vspot_eval;
            } else {
                dv_vspot_optical_axis_t active_oa;
                dv_vspot_get_optical_axis(&active_oa);
                memset(&ev_copy, 0, sizeof(ev_copy));
                ev_copy.nearest_landmark_idx = -1;
                snprintf(ev_copy.status, sizeof(ev_copy.status), "NO_SURFACE");
                snprintf(ev_copy.mesh_mode, sizeof(ev_copy.mesh_mode), "none");
                memcpy(ev_copy.ray_origin_cam0_mm, active_oa.ray_origin_cam0_mm, sizeof(ev_copy.ray_origin_cam0_mm));
                memcpy(ev_copy.ray_dir_cam0, active_oa.ray_dir_cam0, sizeof(ev_copy.ray_dir_cam0));
                ev_copy.ray_ref_z_mm = 500.0;
            }
            fl_copy = srv->vspot_follow_st;
            if (!fl_copy.state[0]) {
                snprintf(fl_copy.state, sizeof(fl_copy.state), "IDLE");
                fl_copy.target_idx = 6;
                fl_copy.zero_light_enforced = true;
                snprintf(fl_copy.target_source, sizeof(fl_copy.target_source), "none");
            }
            has_calib = srv->vspot_has_calib;
            baseline_mm = srv->vspot_baseline_mm;
            pthread_mutex_unlock(srv->mu);

            dv_sb_t sb = {NULL, 0, 0, false};
            dv_format_vspot_state_json(&snap_copy, &ev_copy, &fl_copy, has_calib, baseline_mm, &sb);
            if (sb.oom || !sb.data) {
                const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                           NULL, sb.data, sb.len, 0, use_ka);
            }
            free(sb.data);
        } else if (strcmp(method, "POST") == 0 &&
                   (strcmp(raw_path, "/api/virtual-spot/follow/start") == 0 ||
                    strcmp(raw_path, "/api/virtual-spot/follow/stop") == 0 ||
                    strcmp(raw_path, "/api/virtual-spot/follow/target") == 0)) {
            if (srv->cfg.voa_preview_enabled || srv->cfg.voa_headless_diag) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa mode: virtual-spot follow forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                const char *sub = raw_path + strlen("/api/virtual-spot/follow/");
                const char *body = req + hdr_len;
                int target_idx = -1;
                double td = 0.0;
                if (dv_json_get_double(body, "target_idx", &td) && isfinite(td)) {
                    target_idx = (int)lround(td);
                } else if (strcmp(sub, "target") == 0) {
                    target_idx = 6;
                }

                pthread_mutex_lock(srv->mu);
                dv_vspot_follow_action_fn vcb = srv->vspot_cb_closing ? NULL : srv->vspot_follow_cb;
                void *vctx = srv->vspot_follow_ctx;
                if (vcb) {
                    srv->vspot_cb_inflight++;
                }
                pthread_mutex_unlock(srv->mu);

                if (!vcb) {
                    const char *err = "{\"ok\":false,\"error\":\"virtual-spot follower unavailable or shutting down\"}";
                    send_rc = dv_send_response(srv, cfd, 503, "Service Unavailable", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
#ifdef DV_HTTP_TEST_VSPOT_PRE_CALL_HOOK
                    dv_http_test_vspot_pre_call_hook();
#endif
                    dv_vspot_follow_status_t st;
                    memset(&st, 0, sizeof(st));
                    bool ok = vcb(sub, target_idx, &st, vctx);

                    pthread_mutex_lock(srv->mu);
                    if (ok) {
                        srv->vspot_follow_st = st;
                    }
                    if (srv->vspot_cb_inflight > 0u) {
                        srv->vspot_cb_inflight--;
                    }
                    if (srv->vspot_cb_inflight == 0u && srv->vspot_cb_cv_init) {
                        pthread_cond_broadcast(&srv->vspot_cb_cv);
                    }
                    pthread_mutex_unlock(srv->mu);

                    if (ok) {
                        dv_sb_t sb = {NULL, 0, 0, false};
                        dv_append_vspot_follow_json(&sb, &st);
                        if (sb.oom || !sb.data) {
                            const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                            send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                                       NULL, err, strlen(err), 0, use_ka);
                        } else {
                            send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                                       NULL, sb.data, sb.len, 0, use_ka);
                        }
                        free(sb.data);
                    } else {
                        const char *err = "{\"ok\":false,\"error\":\"unsupported target_idx or invalid action\"}";
                        send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                                   NULL, err, strlen(err), 0, use_ka);
                    }
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/aa55/manual") == 0) {
            if (srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa preview mode: manual control forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
            const char *body = req + hdr_len;
            dv_aa55_manual_req_t mreq;
            memset(&mreq, 0, sizeof(mreq));
            (void)dv_json_get_bool(body, "active", &mreq.active);
            (void)dv_json_get_bool(body, "motor_on", &mreq.motor_on);
            (void)dv_json_get_bool(body, "red_on", &mreq.red_on);
            (void)dv_json_get_bool(body, "ir_on", &mreq.ir_on);
            double dv = 0.0;
            if (dv_json_get_double(body, "yaw_deg", &dv)) mreq.yaw_deg = dv;
            if (dv_json_get_double(body, "pitch_deg", &dv)) mreq.pitch_deg = dv;
            if (dv_json_get_double(body, "red_ma", &dv)) mreq.red_ma = (int)lround(dv);
            if (dv_json_get_double(body, "ir_ma", &dv)) mreq.ir_ma = (int)lround(dv);

            pthread_mutex_lock(srv->mu);
            dv_aa55_manual_fn mcb = srv->aa55_manual_cb;
            void *mctx = srv->aa55_manual_ctx;
            if (mcb) {
                mcb(&mreq, mctx);
            }
            pthread_mutex_unlock(srv->mu);

            if (!mcb) {
                const char *err = "{\"ok\":false,\"error\":\"aa55 uart not attached\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                char resp[192];
                int rn = snprintf(resp, sizeof(resp),
                                  "{\"ok\":true,\"active\":%s,\"motor_on\":%s,\"yaw_deg\":%.1f,\"pitch_deg\":%.1f,\"red_on\":%s,\"red_ma\":0,\"ir_on\":%s,\"ir_ma\":%d}",
                                  mreq.active ? "true" : "false",
                                  mreq.motor_on ? "true" : "false",
                                  mreq.yaw_deg, mreq.pitch_deg,
                                  (mreq.active && mreq.red_on) ? "true" : "false",
                                  (mreq.active && mreq.ir_on && mreq.ir_ma > 0) ? "true" : "false",
                                  (mreq.active && mreq.ir_on && mreq.ir_ma > 0) ? mreq.ir_ma : 0);
                send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                           resp, (size_t)rn, 0, use_ka);
            }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/aa55/light") == 0) {
            if (srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa preview mode: light control forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                const char *body = req + hdr_len;
                dv_aa55_light_req_t lreq;
                memset(&lreq, 0, sizeof(lreq));
                (void)dv_json_get_bool(body, "active", &lreq.active);
                (void)dv_json_get_bool(body, "red_on", &lreq.red_on);
                (void)dv_json_get_bool(body, "ir_on", &lreq.ir_on);
                double dv = 0.0;
                if (dv_json_get_double(body, "ir_ma", &dv)) lreq.ir_ma = (int)lround(dv);
                if (lreq.ir_ma < 0) lreq.ir_ma = 0;
                if (lreq.ir_ma > 1500) lreq.ir_ma = 1500;
                if (lreq.ir_ma == 0) lreq.ir_on = false;

                pthread_mutex_lock(srv->mu);
                dv_aa55_light_fn lcb = srv->aa55_light_cb;
                void *lctx = srv->aa55_light_ctx;
                if (lcb) {
                    lcb(&lreq, lctx);
                }
                pthread_mutex_unlock(srv->mu);

                if (!lcb) {
                    const char *err = "{\"ok\":false,\"error\":\"aa55 uart not attached\"}";
                    send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    char resp[192];
                    int rn = snprintf(resp, sizeof(resp),
                                      "{\"ok\":true,\"mode\":\"manual\",\"active\":%s,\"red_on\":%s,\"ir_on\":%s,\"ir_ma\":%d}",
                                      lreq.active ? "true" : "false",
                                      (lreq.active && lreq.red_on) ? "true" : "false",
                                      (lreq.active && lreq.ir_on && lreq.ir_ma > 0) ? "true" : "false",
                                      (lreq.active && lreq.ir_on && lreq.ir_ma > 0) ? lreq.ir_ma : 0);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                               resp, (size_t)rn, 0, use_ka);
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/camera/exposure") == 0) {
            if (srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa preview mode: camera exposure control forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                const char *body = req + hdr_len;
                double dv = 0.0;
                int cam_idx = -1, req_exp = -1, req_gain = -1;
                if (dv_json_get_double(body, "cam", &dv)) cam_idx = (int)lround(dv);
                if (dv_json_get_double(body, "exposure", &dv)) req_exp = (int)lround(dv);
                if (dv_json_get_double(body, "gain", &dv)) req_gain = (int)lround(dv);
                if (cam_idx != 0 && cam_idx != 1) {
                    const char *err = "{\"ok\":false,\"error\":\"invalid cam (expected 0 or 1)\"}";
                    send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    pthread_mutex_lock(srv->mu);
                    dv_cam_exposure_fn ccb = srv->cam_exposure_cb;
                    void *cctx = srv->cam_exposure_ctx;
                    pthread_mutex_unlock(srv->mu);
                    int out_exp = req_exp, out_gain = req_gain;
                    if (!ccb) {
                        const char *err = "{\"ok\":false,\"error\":\"camera exposure control unavailable\"}";
                        send_rc = dv_send_response(srv, cfd, 503, "Service Unavailable", "application/json",
                                                   NULL, err, strlen(err), 0, use_ka);
                    } else if (!ccb(cam_idx, req_exp, req_gain, &out_exp, &out_gain, cctx)) {
                        const char *err = "{\"ok\":false,\"error\":\"failed to apply subdev exposure/gain\"}";
                        send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                                   NULL, err, strlen(err), 0, use_ka);
                    } else {
                        pthread_mutex_lock(&srv->trial_mu);
                        srv->trial_caps.cam_exp[cam_idx] = out_exp;
                        srv->trial_caps.cam_gain[cam_idx] = out_gain;
                        pthread_mutex_unlock(&srv->trial_mu);
                        char resp[128];
                        int rn = snprintf(resp, sizeof(resp),
                                          "{\"ok\":true,\"cam\":%d,\"exposure\":%d,\"gain\":%d}",
                                          cam_idx, out_exp, out_gain);
                        send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                                   resp, (size_t)rn, 0, use_ka);
                    }
                }
            }
        } else if (is_get && strcmp(raw_path, "/api/camera/ircut") == 0) {
            int g0a, g0b, g1a, g1b;
            char s0[16], s1[16];
            pthread_mutex_lock(&srv->ircut_mu);
            g0a = srv->ircut_gpio[0][0]; g0b = srv->ircut_gpio[0][1];
            g1a = srv->ircut_gpio[1][0]; g1b = srv->ircut_gpio[1][1];
            snprintf(s0, sizeof(s0), "%s", srv->ircut_state[0]);
            snprintf(s1, sizeof(s1), "%s", srv->ircut_state[1]);
            pthread_mutex_unlock(&srv->ircut_mu);
            char resp[256];
            int rn = snprintf(resp, sizeof(resp),
                "{\"ok\":true,\"cam0\":{\"configured\":%s,\"gpios\":[%d,%d],\"state\":\"%s\"},"
                "\"cam1\":{\"configured\":%s,\"gpios\":[%d,%d],\"state\":\"%s\"}}",
                (g0a >= 0 && g0b >= 0) ? "true" : "false", g0a, g0b, s0,
                (g1a >= 0 && g1b >= 0) ? "true" : "false", g1a, g1b, s1);
            send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                       resp, (size_t)rn, 0, use_ka);
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/camera/ircut") == 0) {
            if (srv->cfg.voa_preview_enabled) {
                const char *err = "{\"ok\":false,\"error\":\"read-only voa preview mode: ircut control forbidden\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                const char *body = req + hdr_len;
                double dv = 0.0;
                int cam_idx = -1;
                if (dv_json_get_double(body, "cam", &dv)) cam_idx = (int)lround(dv);
                bool is_pass = false, is_filter = false;
                if (strstr(body, "\"pass\"") != NULL || strstr(body, "\"white\"") != NULL ||
                    strstr(body, "\"night\"") != NULL || strstr(body, "\"open\"") != NULL) {
                    is_pass = true;
                } else if (strstr(body, "\"filter\"") != NULL || strstr(body, "\"block\"") != NULL ||
                           strstr(body, "\"black\"") != NULL || strstr(body, "\"day\"") != NULL ||
                           strstr(body, "\"close\"") != NULL) {
                    is_filter = true;
                }
                if ((cam_idx != 0 && cam_idx != 1) || (!is_pass && !is_filter)) {
                    const char *err = "{\"ok\":false,\"error\":\"expected cam (0|1) and mode (filter|pass)\"}";
                    send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    pthread_mutex_lock(&srv->ircut_mu);
                    int ga = srv->ircut_gpio[cam_idx][0];
                    int gb = srv->ircut_gpio[cam_idx][1];
                    if (ga < 0 || gb < 0) {
                        pthread_mutex_unlock(&srv->ircut_mu);
                        char err[160];
                        int en = snprintf(err, sizeof(err),
                                          "{\"ok\":false,\"error\":\"cam%d ircut gpio not configured (pass --cam%d-ircut-gpios A,B)\"}",
                                          cam_idx, cam_idx);
                        send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                                   NULL, err, (size_t)en, 0, use_ka);
                    } else {
                        bool sim = false;
                        bool ok = dv_ircut_switch_gpio(ga, gb, is_pass, &sim);
                        if (ok) {
                            snprintf(srv->ircut_state[cam_idx], sizeof(srv->ircut_state[cam_idx]),
                                     "%s", is_pass ? "pass" : "filter");
                        }
                        pthread_mutex_unlock(&srv->ircut_mu);
                        if (!ok) {
                            const char *err = "{\"ok\":false,\"error\":\"gpio sysfs write failed\"}";
                            send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                                       NULL, err, strlen(err), 0, use_ka);
                        } else {
                            char resp[192];
                            int rn = snprintf(resp, sizeof(resp),
                                              "{\"ok\":true,\"cam\":%d,\"mode\":\"%s\",\"gpios\":[%d,%d],\"simulated\":%s}",
                                              cam_idx, is_pass ? "pass" : "filter", ga, gb,
                                              sim ? "true" : "false");
                            send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                                       resp, (size_t)rn, 0, use_ka);
                        }
                    }
                }
            }
        } else if ((is_get || is_head) &&
                   (strcmp(raw_path, "/api/preview/cam0") == 0 ||
                    strcmp(raw_path, "/api/preview/cam1") == 0)) {
            int cam_idx = (raw_path[strlen(raw_path) - 1] == '1') ? 1 : 0;
            bool want_bmp = dv_ci_contains(query, strlen(query), "fmt=bmp");
            dv_preview_cam_t *cam = &srv->preview[cam_idx];
            int fail_status = 0;
            const char *fail_msg = NULL;

            pthread_mutex_lock(srv->mu);
            uint64_t req_now_us = dv_http_now_us();
            if (req_now_us > srv->last_preview_req_us) {
                srv->last_preview_req_us = req_now_us;
            }

            if (want_bmp) {
                /* Backward-compatible path: encode BMP on demand from the raw
                 * staging copy so the vision thread never touches BMP again. */
                if (!cam->stage_valid || !cam->stage_rgb) {
                    fail_status = 503;
                    fail_msg = "{\"ok\":false,\"error\":\"no preview frame published yet\"}";
                    pthread_mutex_unlock(srv->mu);
                } else {
                    int w = cam->stage_w;
                    int h = cam->stage_h;
                    uint64_t seq = cam->stage_seq;
                    size_t rgb_bytes = (size_t)w * (size_t)h * 3u;
                    uint8_t *rgb_copy = (uint8_t *)malloc(rgb_bytes);
                    if (!rgb_copy) {
                        fail_status = 500;
                        fail_msg = "{\"ok\":false,\"error\":\"oom\"}";
                        pthread_mutex_unlock(srv->mu);
                    } else {
                        memcpy(rgb_copy, cam->stage_rgb, rgb_bytes);
                        pthread_mutex_unlock(srv->mu);

                        size_t row_bytes = (((size_t)w * 3u + 3u) / 4u) * 4u;
                        size_t bmp_cap = 54u + row_bytes * (size_t)h;
                        uint8_t *bmp = (uint8_t *)malloc(bmp_cap);
                        size_t bmp_len = 0;
                        bool bmp_ok = bmp &&
                            dv_encode_rgb_into_bmp(bmp, bmp_cap, rgb_copy, w, h, &bmp_len);
                        free(rgb_copy);
                        if (!bmp_ok) {
                            free(bmp);
                            fail_status = 500;
                            fail_msg = "{\"ok\":false,\"error\":\"bmp encode failed\"}";
                        } else {
                            char extra[192];
                            snprintf(extra, sizeof(extra),
                                     "X-DV-Seq: %" PRIu64 "\r\n"
                                     "X-Frame-Seq: %" PRIu64 "\r\n"
                                     "Access-Control-Expose-Headers: X-DV-Seq, X-Frame-Seq\r\n",
                                     seq, seq);
                            send_rc = dv_send_response(srv, cfd,200, "OK", "image/bmp", extra,
                                                       is_head ? NULL : bmp,
                                                       is_head ? 0 : bmp_len, bmp_len, use_ka);
                            free(bmp);
                        }
                    }
                }
            } else {
                /* Default path: async-encoded JPEG. Wait briefly for the
                 * encoder to catch up with the latest published seq so a GET
                 * right after a publish always returns that exact frame. */
                bool have_stage = cam->stage_valid && cam->stage_rgb != NULL;
                if (!have_stage &&
                    (!cam->active || !cam->active->valid || cam->active->len == 0)) {
                    fail_status = 503;
                    fail_msg = "{\"ok\":false,\"error\":\"no preview frame published yet\"}";
                    pthread_mutex_unlock(srv->mu);
                } else {
                    uint64_t want_seq = cam->stage_seq;
                    struct timespec deadline;
                    dv_abs_deadline_ms(&deadline, DV_HTTP_JPEG_WAIT_MS);
                    while (!srv->enc_stop) {
                        dv_preview_buf_t *cur = cam->active;
                        if (cur && cur->valid && cur->len > 0 &&
                            (!have_stage || cur->seq >= want_seq)) {
                            break;
                        }
                        if (pthread_cond_timedwait(&srv->preview_cv, srv->mu, &deadline) != 0) {
                            break;
                        }
                    }
                    dv_preview_buf_t *cur = cam->active;
                    if (cur && cur->valid && cur->data && cur->len > 0) {
                        cur->refcnt++;
                        const uint8_t *jpeg = cur->data;
                        size_t jpeg_len = cur->len;
                        uint64_t seq = cur->seq;
                        pthread_mutex_unlock(srv->mu);

                        char extra[192];
                        snprintf(extra, sizeof(extra),
                                 "X-DV-Seq: %" PRIu64 "\r\n"
                                 "X-Frame-Seq: %" PRIu64 "\r\n"
                                 "Access-Control-Expose-Headers: X-DV-Seq, X-Frame-Seq\r\n",
                                 seq, seq);
                        send_rc = dv_send_response(srv, cfd,200, "OK", "image/jpeg", extra,
                                                   is_head ? NULL : jpeg,
                                                   is_head ? 0 : jpeg_len, jpeg_len, use_ka);
                        pthread_mutex_lock(srv->mu);
                        cur->refcnt--;
                        pthread_mutex_unlock(srv->mu);
                    } else {
                        fail_status = 503;
                        fail_msg = "{\"ok\":false,\"error\":\"no preview frame published yet\"}";
                        pthread_mutex_unlock(srv->mu);
                    }
                }
            }

            if (fail_status != 0) {
                send_rc = dv_send_response(srv, cfd, fail_status,
                                           fail_status == 503 ? "Service Unavailable"
                                                              : "Internal Server Error",
                                           "application/json", NULL,
                                           fail_msg, strlen(fail_msg), 0, use_ka);
            }
        } else if (is_get && strcmp(raw_path, "/api/trial/status") == 0) {
            sb->len = 0;
            sb->oom = false;
            dv_trial_format_status_json(srv, sb);
            if (sb->oom || !sb->data) {
                const char *err = "{\"ok\":false,\"error\":\"oom\"}";
                send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                           NULL, err, strlen(err), 0, false);
                use_ka = false;
            } else {
                send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json", NULL,
                                           sb->data, sb->len, 0, use_ka);
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/trial/record/start") == 0) {
            const char *body = req + hdr_len;
            char sid[64], kind[24];
            uint64_t max_pairs = DV_TRIAL_DEFAULT_MAX_PAIRS;
            uint64_t max_dur_s = DV_TRIAL_DEFAULT_MAX_DUR_S;
            uint64_t max_bytes = DV_TRIAL_DEFAULT_MAX_BYTES;
            if (!dv_json_get_string(body, "session_id", sid, sizeof(sid)) || !dv_trial_valid_id(sid) ||
                !dv_json_get_string(body, "kind", kind, sizeof(kind)) ||
                (strcmp(kind, "enrollment") != 0 && strcmp(kind, "holdout") != 0)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid session_id or kind\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                (void)dv_json_get_u64(body, "max_pairs", &max_pairs);
                (void)dv_json_get_u64(body, "max_duration_s", &max_dur_s);
                (void)dv_json_get_u64(body, "max_bytes", &max_bytes);
                if (max_pairs == 0 || max_pairs > DV_TRIAL_LIMIT_MAX_PAIRS) {
                    max_pairs = DV_TRIAL_LIMIT_MAX_PAIRS;
                }
                if (max_dur_s == 0 || max_dur_s > DV_TRIAL_LIMIT_MAX_DUR_S) {
                    max_dur_s = DV_TRIAL_LIMIT_MAX_DUR_S;
                }
                if (max_bytes < 4096u) {
                    max_bytes = 4096u;
                }
                if (max_bytes > DV_TRIAL_LIMIT_MAX_BYTES) {
                    max_bytes = DV_TRIAL_LIMIT_MAX_BYTES;
                }

                int http_code = 200;
                const char *http_reason = "OK";
                const char *err_json = NULL;

                pthread_mutex_lock(&srv->trial_mu);
                if (!srv->trial_caps.enabled || srv->cfg.trial_dir[0] == '\0') {
                    http_code = 403;
                    http_reason = "Forbidden";
                    err_json = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                } else if (!srv->trial_caps.has_calib || !srv->trial_caps.v2_fp16_active) {
                    http_code = 503;
                    http_reason = "Service Unavailable";
                    err_json = "{\"ok\":false,\"error\":\"requires DVSC calibration and active FaceMesh V2 FP16\"}";
                } else if (srv->trial_rec.state == DV_TRIAL_REC_RECORDING ||
                           srv->trial_rec.state == DV_TRIAL_REC_SEALING) {
                    if (strcmp(srv->trial_rec.session_id, sid) == 0 &&
                        strcmp(srv->trial_rec.kind, kind) == 0) {
                        /* Idempotent start for the same active session. */
                        http_code = 200;
                    } else {
                        http_code = 409;
                        http_reason = "Conflict";
                        err_json = "{\"ok\":false,\"error\":\"another trial recording is already active\"}";
                    }
                } else {
                    (void)mkdir(srv->cfg.trial_dir, 0700);
                    char tmp_path[512], final_path[512];
                    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/rec_%s.jsonl.tmp",
                                      srv->cfg.trial_dir, sid);
                    int fn = snprintf(final_path, sizeof(final_path), "%s/rec_%s.jsonl",
                                      srv->cfg.trial_dir, sid);
                    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path) ||
                        fn <= 0 || (size_t)fn >= sizeof(final_path)) {
                        http_code = 500;
                        http_reason = "Internal Server Error";
                        err_json = "{\"ok\":false,\"error\":\"recording path too long\"}";
                    } else {
                        (void)unlink(tmp_path);
                        int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                        FILE *fp = (fd >= 0) ? fdopen(fd, "w") : NULL;
                        if (!fp) {
                            if (fd >= 0) {
                                close(fd);
                            }
                            http_code = 500;
                            http_reason = "Internal Server Error";
                            err_json = "{\"ok\":false,\"error\":\"failed to create recording file\"}";
                        } else {
                            int hn = fprintf(
                                fp,
                                "{\"version\":1,\"source\":\"rknn_facemesh_v2_fp16\","
                                "\"calib_crc32\":\"%08" PRIx32 "\",\"sizes\":[[%u,%u],[%u,%u]],"
                                "\"flip_180\":[%d,%d],\"stream_gen\":%" PRIu64 "}\n",
                                srv->trial_caps.calib_crc32,
                                srv->trial_caps.w0, srv->trial_caps.h0,
                                srv->trial_caps.w1, srv->trial_caps.h1,
                                srv->trial_caps.flip_180[0], srv->trial_caps.flip_180[1],
                                srv->trial_caps.stream_gen);
                            if (hn < 0 || fflush(fp) != 0) {
                                fclose(fp);
                                (void)unlink(tmp_path);
                                http_code = 500;
                                http_reason = "Internal Server Error";
                                err_json = "{\"ok\":false,\"error\":\"failed to write recording header\"}";
                            } else {
                                memset(&srv->trial_rec, 0, sizeof(srv->trial_rec));
                                srv->trial_rec.state = DV_TRIAL_REC_RECORDING;
                                dv_trial_copy_str(srv->trial_rec.session_id, sizeof(srv->trial_rec.session_id), sid);
                                dv_trial_copy_str(srv->trial_rec.kind, sizeof(srv->trial_rec.kind), kind);
                                dv_trial_copy_str(srv->trial_rec.tmp_path, sizeof(srv->trial_rec.tmp_path), tmp_path);
                                dv_trial_copy_str(srv->trial_rec.final_path, sizeof(srv->trial_rec.final_path), final_path);
                                srv->trial_rec.fp = fp;
                                srv->trial_rec.started_after_pair_seq = srv->trial_latest_pair_seq;
                                srv->trial_rec.bytes_written = (uint64_t)hn;
                                srv->trial_rec.max_pairs = max_pairs;
                                srv->trial_rec.max_bytes = max_bytes;
                                srv->trial_rec.max_duration_us = max_dur_s * UINT64_C(1000000);
                                srv->trial_rec.start_mono_us = dv_http_now_us();
                                srv->trial_rec.mark_state = DV_TRIAL_MARK_NONE;
                            }
                        }
                    }
                }
                pthread_mutex_unlock(&srv->trial_mu);

                if (err_json) {
                    send_rc = dv_send_response(srv, cfd, http_code, http_reason, "application/json",
                                               NULL, err_json, strlen(err_json), 0, use_ka);
                } else {
                    sb->len = 0;
                    sb->oom = false;
                    dv_trial_format_status_json(srv, sb);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                               NULL, sb->data, sb->len, 0, use_ka);
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/trial/record/mark") == 0) {
            const char *body = req + hdr_len;
            char sid[64];
            if (!dv_json_get_string(body, "session_id", sid, sizeof(sid)) || !dv_trial_valid_id(sid)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid session_id\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                int http_code = 200;
                const char *http_reason = "OK";
                const char *err_json = NULL;
                pthread_mutex_lock(&srv->trial_mu);
                if (!srv->trial_caps.enabled) {
                    http_code = 403;
                    http_reason = "Forbidden";
                    err_json = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                } else if (srv->trial_rec.state != DV_TRIAL_REC_RECORDING ||
                           strcmp(srv->trial_rec.session_id, sid) != 0 ||
                           strcmp(srv->trial_rec.kind, "holdout") != 0) {
                    http_code = 409;
                    http_reason = "Conflict";
                    err_json = "{\"ok\":false,\"error\":\"no matching active holdout recording\"}";
                } else if (srv->trial_rec.mark_state == DV_TRIAL_MARK_NONE) {
                    srv->trial_rec.mark_state = DV_TRIAL_MARK_ARMED;
                    srv->trial_rec.mark_requested_after_pair_seq = srv->trial_latest_pair_seq;
                }
                pthread_mutex_unlock(&srv->trial_mu);

                if (err_json) {
                    send_rc = dv_send_response(srv, cfd, http_code, http_reason, "application/json",
                                               NULL, err_json, strlen(err_json), 0, use_ka);
                } else {
                    sb->len = 0;
                    sb->oom = false;
                    dv_trial_format_status_json(srv, sb);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                               NULL, sb->data, sb->len, 0, use_ka);
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/trial/record/stop") == 0) {
            const char *body = req + hdr_len;
            char sid[64];
            bool cancel = false;
            (void)dv_json_get_bool(body, "cancel", &cancel);
            if (!dv_json_get_string(body, "session_id", sid, sizeof(sid)) || !dv_trial_valid_id(sid)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid session_id\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                int http_code = 200;
                const char *http_reason = "OK";
                const char *err_json = NULL;
                FILE *detach_fp = NULL;
                char tmp_path[512], final_path[512];
                uint64_t rec_pairs = 0;
                tmp_path[0] = '\0';
                final_path[0] = '\0';

                pthread_mutex_lock(&srv->trial_mu);
                if (!srv->trial_caps.enabled) {
                    http_code = 403;
                    http_reason = "Forbidden";
                    err_json = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                } else if (srv->trial_rec.state == DV_TRIAL_REC_RECORDING) {
                    if (strcmp(srv->trial_rec.session_id, sid) != 0) {
                        http_code = 409;
                        http_reason = "Conflict";
                        err_json = "{\"ok\":false,\"error\":\"active recording belongs to another session\"}";
                    } else {
                        detach_fp = srv->trial_rec.fp;
                        srv->trial_rec.fp = NULL;
                        dv_trial_copy_str(tmp_path, sizeof(tmp_path), srv->trial_rec.tmp_path);
                        dv_trial_copy_str(final_path, sizeof(final_path), srv->trial_rec.final_path);
                        rec_pairs = srv->trial_rec.recorded_pairs;
                        srv->trial_rec.state = DV_TRIAL_REC_SEALING;
                    }
                } else if (strcmp(srv->trial_rec.session_id, sid) == 0 &&
                           (srv->trial_rec.state == DV_TRIAL_REC_SEALED ||
                            srv->trial_rec.state == DV_TRIAL_REC_ABORTED ||
                            srv->trial_rec.state == DV_TRIAL_REC_ERROR)) {
                    /* Idempotent stop on an already finished session. */
                    http_code = 200;
                } else if (srv->trial_rec.state == DV_TRIAL_REC_SEALING) {
                    http_code = 409;
                    http_reason = "Conflict";
                    err_json = "{\"ok\":false,\"error\":\"recording is currently sealing\"}";
                } else {
                    http_code = 409;
                    http_reason = "Conflict";
                    err_json = "{\"ok\":false,\"error\":\"no matching trial recording\"}";
                }
                pthread_mutex_unlock(&srv->trial_mu);

                if (detach_fp) {
                    bool ok = dv_trial_finish_detached_file(detach_fp, tmp_path, final_path,
                                                            rec_pairs, !cancel);
                    pthread_mutex_lock(&srv->trial_mu);
                    if (cancel) {
                        srv->trial_rec.state = DV_TRIAL_REC_ABORTED;
                        dv_trial_copy_str(srv->trial_rec.error_msg, sizeof(srv->trial_rec.error_msg), "cancelled");
                    } else if (ok) {
                        srv->trial_rec.state = DV_TRIAL_REC_SEALED;
                        srv->trial_rec.error_msg[0] = '\0';
                    } else {
                        srv->trial_rec.state = DV_TRIAL_REC_ERROR;
                        dv_trial_copy_str(srv->trial_rec.error_msg, sizeof(srv->trial_rec.error_msg), "seal_failed");
                    }
                    pthread_mutex_unlock(&srv->trial_mu);
                }

                if (err_json) {
                    send_rc = dv_send_response(srv, cfd, http_code, http_reason, "application/json",
                                               NULL, err_json, strlen(err_json), 0, use_ka);
                } else {
                    sb->len = 0;
                    sb->oom = false;
                    dv_trial_format_status_json(srv, sb);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                               NULL, sb->data, sb->len, 0, use_ka);
                }
            }
        } else if ((is_get || is_head) && strcmp(raw_path, "/api/trial/record/file") == 0) {
            char sid[64];
            if (!srv->trial_caps.enabled || srv->cfg.trial_dir[0] == '\0') {
                const char *err = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else if (!dv_query_get_param(query, "session_id", sid, sizeof(sid)) || !dv_trial_valid_id(sid)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid session_id\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                char fpath[512];
                int n = snprintf(fpath, sizeof(fpath), "%s/rec_%s.jsonl", srv->cfg.trial_dir, sid);
                if (n <= 0 || (size_t)n >= sizeof(fpath)) {
                    const char *err = "{\"ok\":false,\"error\":\"path too long\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    send_rc = dv_send_file_no_store(srv, cfd, fpath, "application/x-ndjson", is_head, use_ka);
                }
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/trial/snapshot") == 0) {
            const char *body = req + hdr_len;
            char snap_id[64];
            if (!dv_json_get_string(body, "snapshot_id", snap_id, sizeof(snap_id)) || !dv_trial_valid_id(snap_id)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid snapshot_id\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                int http_code = 200;
                const char *http_reason = "OK";
                const char *err_json = NULL;

                pthread_mutex_lock(&srv->trial_mu);
                if (!srv->trial_caps.enabled || srv->cfg.trial_dir[0] == '\0') {
                    http_code = 403;
                    http_reason = "Forbidden";
                    err_json = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                } else if (srv->trial_snap.state == DV_TRIAL_SNAP_ARMED ||
                           srv->trial_snap.state == DV_TRIAL_SNAP_WRITING) {
                    if (strcmp(srv->trial_snap.snapshot_id, snap_id) == 0) {
                        http_code = 200;
                    } else {
                        http_code = 409;
                        http_reason = "Conflict";
                        err_json = "{\"ok\":false,\"error\":\"another snapshot is already in progress\"}";
                    }
                } else if (srv->trial_snap.state == DV_TRIAL_SNAP_READY &&
                           strcmp(srv->trial_snap.snapshot_id, snap_id) == 0) {
                    http_code = 200;
                } else {
                    srv->trial_snap.state = DV_TRIAL_SNAP_ARMED;
                    dv_trial_copy_str(srv->trial_snap.snapshot_id, sizeof(srv->trial_snap.snapshot_id), snap_id);
                    srv->trial_snap.error_msg[0] = '\0';
                    srv->trial_snap.armed_after_pair_seq = srv->trial_latest_pair_seq;
                    srv->trial_snap.pair_seq = 0;
                    srv->trial_snap.sync_delta_ms = 0.0;
                    srv->trial_snap.cam_seq[0] = 0;
                    srv->trial_snap.cam_seq[1] = 0;
                    srv->trial_snap.cam_ts_us[0] = 0;
                    srv->trial_snap.cam_ts_us[1] = 0;
                    srv->trial_snap.width[0] = 0;
                    srv->trial_snap.height[0] = 0;
                    srv->trial_snap.width[1] = 0;
                    srv->trial_snap.height[1] = 0;
                }
                pthread_mutex_unlock(&srv->trial_mu);

                if (err_json) {
                    send_rc = dv_send_response(srv, cfd, http_code, http_reason, "application/json",
                                               NULL, err_json, strlen(err_json), 0, use_ka);
                } else {
                    sb->len = 0;
                    sb->oom = false;
                    dv_trial_format_status_json(srv, sb);
                    send_rc = dv_send_response(srv, cfd, 200, "OK", "application/json",
                                               NULL, sb->data, sb->len, 0, use_ka);
                }
            }
        } else if ((is_get || is_head) && strcmp(raw_path, "/api/trial/snapshot/manifest") == 0) {
            char snap_id[64];
            if (!srv->trial_caps.enabled || srv->cfg.trial_dir[0] == '\0') {
                const char *err = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else if (!dv_query_get_param(query, "snapshot_id", snap_id, sizeof(snap_id)) || !dv_trial_valid_id(snap_id)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid snapshot_id\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                char fpath[512];
                int n = snprintf(fpath, sizeof(fpath), "%s/snap_%s/manifest.json", srv->cfg.trial_dir, snap_id);
                if (n <= 0 || (size_t)n >= sizeof(fpath)) {
                    const char *err = "{\"ok\":false,\"error\":\"path too long\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    send_rc = dv_send_file_no_store(srv, cfd, fpath, "application/json", is_head, use_ka);
                }
            }
        } else if ((is_get || is_head) && strcmp(raw_path, "/api/trial/snapshot/raw") == 0) {
            char snap_id[64], cam_s[8];
            if (!srv->trial_caps.enabled || srv->cfg.trial_dir[0] == '\0') {
                const char *err = "{\"ok\":false,\"error\":\"trial API is disabled\"}";
                send_rc = dv_send_response(srv, cfd, 403, "Forbidden", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else if (!dv_query_get_param(query, "snapshot_id", snap_id, sizeof(snap_id)) ||
                       !dv_trial_valid_id(snap_id) ||
                       !dv_query_get_param(query, "cam", cam_s, sizeof(cam_s)) ||
                       (strcmp(cam_s, "0") != 0 && strcmp(cam_s, "1") != 0)) {
                const char *err = "{\"ok\":false,\"error\":\"invalid snapshot_id or cam\"}";
                send_rc = dv_send_response(srv, cfd, 400, "Bad Request", "application/json",
                                           NULL, err, strlen(err), 0, use_ka);
            } else {
                char fpath[512];
                int n = snprintf(fpath, sizeof(fpath), "%s/snap_%s/cam%s.raw10",
                                 srv->cfg.trial_dir, snap_id, cam_s);
                if (n <= 0 || (size_t)n >= sizeof(fpath)) {
                    const char *err = "{\"ok\":false,\"error\":\"path too long\"}";
                    send_rc = dv_send_response(srv, cfd, 500, "Internal Server Error", "application/json",
                                               NULL, err, strlen(err), 0, use_ka);
                } else {
                    send_rc = dv_send_file_no_store(srv, cfd, fpath, "application/octet-stream", is_head, use_ka);
                }
            }
        } else {
            const char *not_found = "{\"ok\":false,\"error\":\"not found\"}";
            send_rc = dv_send_response(srv, cfd,404, "Not Found", "application/json",
                                       NULL, not_found, strlen(not_found), 0, use_ka);
        }

        req[total_req_len] = saved_ch;

        if (send_rc != 0 || !use_ka) {
            break;
        }
        reqs_served++;
        size_t leftover = got - total_req_len;
        if (leftover > 0) {
            memmove(req, req + total_req_len, leftover);
        }
        got = leftover;
        req[got] = '\0';
    }
}

static void *dv_http_worker_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    char *req_buf = (char *)malloc(DV_HTTP_MAX_REQ_BYTES + 1u);
    dv_sb_t sb;
    memset(&sb, 0, sizeof(sb));

    for (;;) {
        pthread_mutex_lock(&srv->queue_mu);
        while (!srv->stop && srv->q_count == 0) {
            pthread_cond_wait(&srv->queue_cv, &srv->queue_mu);
        }
        if (srv->stop || srv->q_count == 0) {
            pthread_mutex_unlock(&srv->queue_mu);
            break;
        }
        int cfd = srv->q_fds[srv->q_head];
        srv->q_head = (srv->q_head + 1) % DV_HTTP_QUEUE_CAP;
        srv->q_count--;
        pthread_mutex_unlock(&srv->queue_mu);

        if (req_buf) {
            dv_handle_client(srv, cfd, req_buf, &sb);
        }
        close(cfd);
    }

    free(sb.data);
    free(req_buf);
    return NULL;
}

static void *dv_http_thread_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    struct pollfd pfds[2];
    pfds[0].fd = srv->listen_fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = srv->wake_pipe[0];
    pfds[1].events = POLLIN;

    for (;;) {
        pfds[0].revents = 0;
        pfds[1].revents = 0;
        int pr = poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }

        pthread_mutex_lock(&srv->queue_mu);
        bool should_stop = srv->stop;
        pthread_mutex_unlock(&srv->queue_mu);
        if (should_stop || (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            break;
        }

        if (pfds[0].revents & POLLIN) {
            for (;;) {
                int cfd = accept(srv->listen_fd, NULL, NULL);
                if (cfd < 0) {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) {
                        break;
                    }
                    if (errno == EINTR) {
                        continue;
                    }
                    break;
                }
                pthread_mutex_lock(&srv->queue_mu);
                if (!srv->stop && srv->q_count < DV_HTTP_QUEUE_CAP) {
                    srv->q_fds[srv->q_tail] = cfd;
                    srv->q_tail = (srv->q_tail + 1) % DV_HTTP_QUEUE_CAP;
                    srv->q_count++;
                    pthread_cond_signal(&srv->queue_cv);
                    pthread_mutex_unlock(&srv->queue_mu);
                } else {
                    pthread_mutex_unlock(&srv->queue_mu);
                    close(cfd);
                }
            }
        }
    }
    return NULL;
}

static void dv_set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

static bool dv_preview_enc_abort(void *ctx) {
    dv_http_server_t *srv = (dv_http_server_t *)ctx;
    pthread_mutex_lock(srv->mu);
    bool stop = srv->enc_stop;
    pthread_mutex_unlock(srv->mu);
    return stop;
}

/* Encodes one staged frame into a free JPEG pool slot and atomically swaps it
 * in as the camera's active frame. Runs only on the preview-encoder thread. */
static void dv_preview_enc_one(dv_http_server_t *srv, int cam_idx,
                               const uint8_t *rgb, int w, int h, uint64_t seq) {
    dv_preview_cam_t *cam = &srv->preview[cam_idx];

    dv_preview_buf_t *slot = NULL;
    pthread_mutex_lock(srv->mu);
    if (!srv->enc_stop) {
        for (int i = 0; i < DV_HTTP_PREVIEW_POOL_SLOTS; ++i) {
            if (cam->pool[i].refcnt == 0) {
                slot = &cam->pool[i];
                slot->refcnt = 1;
                slot->valid = false;
                break;
            }
        }
    }
    pthread_mutex_unlock(srv->mu);
    if (!slot) {
        return; /* every slot is referenced by an in-flight response */
    }

    if (slot->cap < DV_HTTP_JPEG_SLOT_INIT) {
        uint8_t *p = (uint8_t *)realloc(slot->data, DV_HTTP_JPEG_SLOT_INIT);
        if (!p) {
            pthread_mutex_lock(srv->mu);
            slot->refcnt--;
            pthread_mutex_unlock(srv->mu);
            return;
        }
        slot->data = p;
        slot->cap = DV_HTTP_JPEG_SLOT_INIT;
    }

    size_t out_len = 0;
    bool ok = dv_jpeg_encode_rgb(rgb, w, h, DV_HTTP_JPEG_QUALITY,
                                 slot->data, slot->cap, &out_len,
                                 dv_preview_enc_abort, srv);
    if (!ok && slot->cap < DV_HTTP_JPEG_SLOT_MAX) {
        /* A busy scene may exceed the initial slot; grow once to the hard cap. */
        pthread_mutex_lock(srv->mu);
        bool stopping = srv->enc_stop;
        pthread_mutex_unlock(srv->mu);
        if (!stopping) {
            uint8_t *p = (uint8_t *)realloc(slot->data, DV_HTTP_JPEG_SLOT_MAX);
            if (p) {
                slot->data = p;
                slot->cap = DV_HTTP_JPEG_SLOT_MAX;
                ok = dv_jpeg_encode_rgb(rgb, w, h, DV_HTTP_JPEG_QUALITY,
                                        slot->data, slot->cap, &out_len,
                                        dv_preview_enc_abort, srv);
            }
        }
    }

    pthread_mutex_lock(srv->mu);
    if (ok) {
        dv_preview_buf_t *prev = cam->active;
        slot->len = out_len;
        slot->width = w;
        slot->height = h;
        slot->seq = seq;
        slot->valid = true;
        cam->active = slot; /* writer's refcnt=1 becomes the active reference */
        if (prev) {
            prev->refcnt--;
        }
        pthread_cond_broadcast(&srv->preview_cv);
    } else {
        slot->refcnt--;
    }
    pthread_mutex_unlock(srv->mu);
}

/* Dedicated background preview encoder. Coalesces frames: it always encodes
 * the latest staged RGB for each camera and drops intermediate generations. */
static void *dv_preview_encoder_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    uint8_t *work[2] = {NULL, NULL};
    size_t work_cap[2] = {0u, 0u};
    int next_cam = 0;

    for (;;) {
        int cam_idx = -1;
        int w = 0;
        int h = 0;
        uint64_t seq = 0;

        pthread_mutex_lock(srv->mu);
        for (;;) {
            if (srv->enc_stop) {
                break;
            }
            for (int i = 0; i < 2; ++i) {
                int c = (next_cam + i) & 1;
                dv_preview_cam_t *cam = &srv->preview[c];
                if (cam->stage_valid && cam->stage_gen > cam->encoded_gen) {
                    cam_idx = c;
                    break;
                }
            }
            if (cam_idx >= 0) {
                break;
            }
            pthread_cond_wait(&srv->preview_cv, srv->mu);
        }
        if (srv->enc_stop || cam_idx < 0) {
            pthread_mutex_unlock(srv->mu);
            break;
        }

        dv_preview_cam_t *cam = &srv->preview[cam_idx];
        size_t need = (size_t)cam->stage_w * (size_t)cam->stage_h * 3u;
        if (work_cap[cam_idx] < need) {
            uint8_t *p = (uint8_t *)realloc(work[cam_idx], need);
            if (!p) {
                cam->encoded_gen = cam->stage_gen; /* drop frame, keep serving */
                pthread_mutex_unlock(srv->mu);
                next_cam = cam_idx ^ 1;
                continue;
            }
            work[cam_idx] = p;
            work_cap[cam_idx] = need;
        }
        memcpy(work[cam_idx], cam->stage_rgb, need);
        w = cam->stage_w;
        h = cam->stage_h;
        seq = cam->stage_seq;
        cam->encoded_gen = cam->stage_gen;
        pthread_mutex_unlock(srv->mu);
        next_cam = cam_idx ^ 1;

        dv_preview_enc_one(srv, cam_idx, work[cam_idx], w, h, seq);
    }

    free(work[0]);
    free(work[1]);
    return NULL;
}

static void *dv_voa_preview_worker_main(void *arg);

dv_http_server_t *dv_http_start(const dv_http_cfg_t *cfg) {
    dv_http_server_t *srv = (dv_http_server_t *)calloc(1, sizeof(*srv));
    if (!srv) {
        return NULL;
    }
    srv->listen_fd = -1;
    srv->wake_pipe[0] = -1;
    srv->wake_pipe[1] = -1;

    if (cfg) {
        srv->cfg = *cfg;
    }
    if (srv->cfg.bind_host[0] == '\0') {
        snprintf(srv->cfg.bind_host, sizeof(srv->cfg.bind_host), "0.0.0.0");
    }

    /* Fail-closed initial snapshot before any tracker frame is published. */
    srv->snapshot.track_state = DV_STATE_SEARCHING;
    srv->snapshot.nir25.safety.cutoff_laser = true;
    snprintf(srv->snapshot.active_profile, sizeof(srv->snapshot.active_profile), "default");

    srv->mu = (pthread_mutex_t *)malloc(sizeof(*srv->mu));
    if (!srv->mu || pthread_mutex_init(srv->mu, NULL) != 0) {
        free(srv->mu);
        free(srv);
        return NULL;
    }
    if (pthread_mutex_init(&srv->queue_mu, NULL) != 0) {
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        free(srv);
        return NULL;
    }
    srv->queue_mu_init = true;
    if (pthread_mutex_init(&srv->ircut_mu, NULL) == 0) {
        srv->ircut_mu_init = true;
    }
    if (srv->cfg.has_ircut_gpio_cfg) {
        memcpy(srv->ircut_gpio, srv->cfg.ircut_gpio, sizeof(srv->ircut_gpio));
    } else {
        srv->ircut_gpio[0][0] = 184;
        srv->ircut_gpio[0][1] = 185;
        srv->ircut_gpio[1][0] = -1;
        srv->ircut_gpio[1][1] = -1;
    }
    snprintf(srv->ircut_state[0], sizeof(srv->ircut_state[0]),
             (srv->ircut_gpio[0][0] >= 0 && srv->ircut_gpio[0][1] >= 0) ? "unknown" : "unconfigured");
    snprintf(srv->ircut_state[1], sizeof(srv->ircut_state[1]),
             (srv->ircut_gpio[1][0] >= 0 && srv->ircut_gpio[1][1] >= 0) ? "unknown" : "unconfigured");
    if (pthread_cond_init(&srv->queue_cv, NULL) != 0) {
        pthread_mutex_destroy(&srv->queue_mu);
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        free(srv);
        return NULL;
    }
    srv->queue_cv_init = true;
    if (pthread_cond_init(&srv->preview_cv, NULL) != 0) {
        pthread_cond_destroy(&srv->queue_cv);
        srv->queue_cv_init = false;
        pthread_mutex_destroy(&srv->queue_mu);
        srv->queue_mu_init = false;
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        free(srv);
        return NULL;
    }
    srv->preview_cv_init = true;

    if (pthread_cond_init(&srv->voa_prev_cv, NULL) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->voa_prev_cv_init = true;

    if (pthread_cond_init(&srv->vspot_cb_cv, NULL) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->vspot_cb_cv_init = true;

    if (pthread_mutex_init(&srv->trial_mu, NULL) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->trial_mu_init = true;
    if (pthread_cond_init(&srv->trial_snap_cv, NULL) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->trial_snap_cv_init = true;
    if (srv->cfg.trial_dir[0] != '\0') {
        srv->trial_caps.enabled = true;
        srv->trial_caps.stream_gen = dv_http_now_us() | UINT64_C(1);
    }

    if (pipe(srv->wake_pipe) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    dv_set_nonblock(srv->wake_pipe[0]);
    dv_set_nonblock(srv->wake_pipe[1]);

    srv->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv->listen_fd < 0) {
        dv_http_stop(srv);
        return NULL;
    }

    int yes = 1;
    (void)setsockopt(srv->listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)(srv->cfg.port >= 0 ? srv->cfg.port : 0));
    if (strcmp(srv->cfg.bind_host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, srv->cfg.bind_host, &addr.sin_addr) != 1) {
        dv_http_stop(srv);
        return NULL;
    }

    if (bind(srv->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 ||
        listen(srv->listen_fd, DV_HTTP_BACKLOG) < 0) {
        dv_http_stop(srv);
        return NULL;
    }

    struct sockaddr_in bound;
    socklen_t bound_len = (socklen_t)sizeof(bound);
    if (getsockname(srv->listen_fd, (struct sockaddr *)&bound, &bound_len) == 0) {
        srv->bound_port = (int)ntohs(bound.sin_port);
    } else {
        srv->bound_port = srv->cfg.port;
    }
    dv_set_nonblock(srv->listen_fd);

    for (int i = 0; i < DV_HTTP_WORKERS; ++i) {
        if (pthread_create(&srv->workers[i], NULL, dv_http_worker_main, srv) != 0) {
            dv_http_stop(srv);
            return NULL;
        }
        srv->workers_started++;
    }

    if (pthread_create(&srv->preview_enc_thread, NULL, dv_preview_encoder_main, srv) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->preview_enc_started = true;

    if (pthread_create(&srv->trial_snap_thread, NULL, dv_trial_snap_writer_main, srv) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->trial_snap_started = true;

    if (srv->cfg.voa_preview_enabled && !srv->cfg.voa_preview_sync) {
        if (pthread_create(&srv->voa_prev_thread, NULL, dv_voa_preview_worker_main, srv) != 0) {
            dv_http_stop(srv);
            return NULL;
        }
        srv->voa_prev_thread_started = true;
    }

    if (pthread_create(&srv->thread, NULL, dv_http_thread_main, srv) != 0) {
        dv_http_stop(srv);
        return NULL;
    }
    srv->thread_started = true;
    return srv;
}

int dv_http_bound_port(const dv_http_server_t *srv) {
    return srv ? srv->bound_port : -1;
}

bool dv_http_preview_requested(const dv_http_server_t *srv, uint64_t now_us) {
    if (!srv || !srv->mu || srv->cfg.voa_headless_diag) {
        return false;
    }
    pthread_mutex_lock(srv->mu);
    uint64_t last_req = srv->last_preview_req_us;
    pthread_mutex_unlock(srv->mu);

    if (last_req == 0) {
        return false;
    }
    if (now_us == 0) {
        now_us = dv_http_now_us();
    }
    if (now_us >= last_req) {
        return (now_us - last_req) <= DV_HTTP_PREVIEW_TTL_US;
    }
    return (last_req - now_us) <= DV_HTTP_PREVIEW_TTL_US;
}

void dv_http_publish_status(dv_http_server_t *srv, const dv_status_snapshot_t *snap) {
    if (!srv || !snap || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    srv->snapshot = *snap;
    pthread_mutex_unlock(srv->mu);
}

void dv_http_set_vspot_follow(dv_http_server_t *srv, dv_vspot_follow_action_fn cb, void *user_ctx) {
    if (!srv || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    if (!cb) {
        /* Reject new follow requests immediately, then drain all already-entered
         * HTTP follow callbacks before returning so caller can safely free resources. */
        srv->vspot_cb_closing = true;
        srv->vspot_follow_cb = NULL;
        srv->vspot_follow_ctx = NULL;
        while (srv->vspot_cb_inflight > 0u && srv->vspot_cb_cv_init) {
            pthread_cond_wait(&srv->vspot_cb_cv, srv->mu);
        }
    } else {
        srv->vspot_follow_cb = cb;
        srv->vspot_follow_ctx = user_ctx;
        srv->vspot_cb_closing = false;
    }
    pthread_mutex_unlock(srv->mu);
}

void dv_http_publish_vspot(dv_http_server_t *srv,
                           const dv_vspot_eval_result_t *eval,
                           const dv_vspot_follow_status_t *follow_st,
                           const nir25_calibration_t *calib_opt) {
    if (!srv || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    if (eval) {
        srv->vspot_eval = *eval;
        srv->vspot_has_eval = true;
    }
    if (follow_st) {
        srv->vspot_follow_st = *follow_st;
    }
    if (calib_opt) {
        const double *t = calib_opt->T_mm;
        srv->vspot_has_calib = true;
        srv->vspot_baseline_mm = hypot(hypot(t[0], t[1]), t[2]);
    } else {
        srv->vspot_has_calib = false;
        srv->vspot_baseline_mm = 0.0;
    }
    pthread_mutex_unlock(srv->mu);
}

void dv_http_publish_preview_rgb(dv_http_server_t *srv,
                                 int cam_idx,
                                 const uint8_t *rgb,
                                 int width,
                                 int height,
                                 uint64_t seq) {
    if (!srv || !srv->mu || !srv->preview_cv_init || !rgb ||
        (cam_idx != 0 && cam_idx != 1)) {
        return;
    }
    if (width <= 0 || height <= 0 ||
        width > (int)DV_PREVIEW_MAX_W || height > (int)DV_PREVIEW_MAX_H) {
        return;
    }

    /* Vision-thread fast path: copy the RGB frame into the staging slot and
     * wake the encoder. JPEG/BMP encoding never happens on this thread. */
    size_t need = (size_t)width * (size_t)height * 3u;
    pthread_mutex_lock(srv->mu);
    dv_preview_cam_t *cam = &srv->preview[cam_idx];
    if (cam->stage_cap < need) {
        uint8_t *p = (uint8_t *)realloc(cam->stage_rgb, need);
        if (!p) {
            pthread_mutex_unlock(srv->mu);
            return;
        }
        cam->stage_rgb = p;
        cam->stage_cap = need;
    }
    memcpy(cam->stage_rgb, rgb, need);
    cam->stage_w = width;
    cam->stage_h = height;
    cam->stage_seq = seq;
    cam->stage_valid = true;
    cam->stage_gen++;
    /* Broadcast, not signal: the same condvar also parks HTTP workers waiting
     * for a fresh JPEG, and a signal could wake a worker instead of the
     * encoder, leaving the encoder asleep until the next publish. */
    pthread_cond_broadcast(&srv->preview_cv);
    pthread_mutex_unlock(srv->mu);
}

void dv_http_trial_set_caps(dv_http_server_t *srv, const dv_trial_caps_t *caps) {
    if (!srv || !srv->trial_mu_init || !caps) {
        return;
    }
    pthread_mutex_lock(&srv->trial_mu);
    uint64_t existing_gen = srv->trial_caps.stream_gen;
    srv->trial_caps = *caps;
    if (srv->cfg.trial_dir[0] == '\0') {
        srv->trial_caps.enabled = false;
    }
    if (srv->trial_caps.stream_gen == 0) {
        srv->trial_caps.stream_gen = existing_gen ? existing_gen : (dv_http_now_us() | UINT64_C(1));
    }
    pthread_mutex_unlock(&srv->trial_mu);
}

static size_t dv_trial_format_pair_line(char *out, size_t cap,
                                        uint64_t pair_seq,
                                        uint64_t stream_gen,
                                        const dv_raw10_view_t *cam0,
                                        const dv_raw10_view_t *cam1,
                                        const dv_view_landmarks_t *lm0,
                                        const dv_view_landmarks_t *lm1) {
    size_t pos = 0;
    int n = snprintf(out + pos, cap - pos, "{\"pair_seq\":%" PRIu64 ",\"views\":[", pair_seq);
    if (n <= 0 || (size_t)n >= cap - pos) {
        return 0;
    }
    pos += (size_t)n;

    const dv_raw10_view_t *raws[2] = {cam0, cam1};
    const dv_view_landmarks_t *lms[2] = {lm0, lm1};
    for (int c = 0; c < 2; ++c) {
        if (c != 0) {
            if (pos + 1u >= cap) {
                return 0;
            }
            out[pos++] = ',';
        }
        n = snprintf(out + pos, cap - pos,
                     "{\"seq\":%" PRIu32 ",\"timestamp_us\":%" PRIu64 ",\"stream_gen\":%" PRIu64 ",\"points\":[",
                     raws[c]->seq, raws[c]->timestamp_us, stream_gen);
        if (n <= 0 || (size_t)n >= cap - pos) {
            return 0;
        }
        pos += (size_t)n;

        const dv_view_landmarks_t *lm = lms[c];
        for (unsigned i = 0; i < NIR25_P15_LEFT_TRAGUS; ++i) {
            if (i != 0u) {
                if (pos + 1u >= cap) {
                    return 0;
                }
                out[pos++] = ',';
            }
            double u = lm ? lm->pts25_uv[i][0] : 0.0;
            double v = lm ? lm->pts25_uv[i][1] : 0.0;
            double conf = lm ? lm->pts25_conf[i] : 0.0;
            double glare = lm ? lm->pts25_glare[i] : 0.0;
            if (lm && lm->face_ok && isfinite(u) && isfinite(v) && isfinite(conf) && isfinite(glare)) {
                n = snprintf(out + pos, cap - pos, "[%.9g,%.9g,%.9g,%.9g]", u, v, conf, glare);
            } else {
                n = snprintf(out + pos, cap - pos, "null");
            }
            if (n <= 0 || (size_t)n >= cap - pos) {
                return 0;
            }
            pos += (size_t)n;
        }
        n = snprintf(out + pos, cap - pos, "]}");
        if (n <= 0 || (size_t)n >= cap - pos) {
            return 0;
        }
        pos += (size_t)n;
    }

    n = snprintf(out + pos, cap - pos, "]}\n");
    if (n <= 0 || (size_t)n >= cap - pos) {
        return 0;
    }
    pos += (size_t)n;
    return pos;
}

void dv_http_trial_on_pair(dv_http_server_t *srv,
                           uint64_t pair_seq,
                           const dv_raw10_view_t *cam0,
                           const dv_raw10_view_t *cam1,
                           double sync_delta_ms,
                           const dv_view_landmarks_t *lm0,
                           const dv_view_landmarks_t *lm1,
                           bool v2_fp16_active,
                           uint64_t now_us) {
    if (!srv || !srv->trial_mu_init || !cam0 || !cam1) {
        return;
    }
    if (now_us == 0) {
        now_us = dv_http_now_us();
    }

    FILE *detach_fp = NULL;
    bool detach_seal = false;
    char detach_tmp[512], detach_final[512];
    uint64_t detach_pairs = 0;
    char detach_err[128];
    detach_tmp[0] = '\0';
    detach_final[0] = '\0';
    detach_err[0] = '\0';

    pthread_mutex_lock(&srv->trial_mu);
    srv->trial_latest_pair_seq = pair_seq;
    srv->trial_caps.v2_fp16_active = v2_fp16_active;
    if (cam0->bayer_phase >= 0) {
        srv->trial_caps.bayer_phase[0] = cam0->bayer_phase;
    }
    if (cam1->bayer_phase >= 0) {
        srv->trial_caps.bayer_phase[1] = cam1->bayer_phase;
    }

    /* 1. Active recording path */
    if (srv->trial_rec.state == DV_TRIAL_REC_RECORDING &&
        pair_seq > srv->trial_rec.started_after_pair_seq) {
        if (!v2_fp16_active) {
            detach_fp = srv->trial_rec.fp;
            srv->trial_rec.fp = NULL;
            detach_seal = false;
            dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
            dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
            detach_pairs = srv->trial_rec.recorded_pairs;
            dv_trial_copy_str(detach_err, sizeof(detach_err), "v2_fp16_unavailable");
            srv->trial_rec.state = DV_TRIAL_REC_SEALING;
        } else {
            bool dup0 = srv->trial_rec.has_last_cam[0] &&
                        cam0->seq == srv->trial_rec.last_cam_seq[0] &&
                        cam0->timestamp_us == srv->trial_rec.last_cam_ts[0];
            bool dup1 = srv->trial_rec.has_last_cam[1] &&
                        cam1->seq == srv->trial_rec.last_cam_seq[1] &&
                        cam1->timestamp_us == srv->trial_rec.last_cam_ts[1];
            bool dur_exceeded = (now_us >= srv->trial_rec.start_mono_us) &&
                                ((now_us - srv->trial_rec.start_mono_us) >= srv->trial_rec.max_duration_us);
            if (dur_exceeded || srv->trial_rec.recorded_pairs >= srv->trial_rec.max_pairs) {
                detach_fp = srv->trial_rec.fp;
                srv->trial_rec.fp = NULL;
                detach_seal = true;
                dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
                dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
                detach_pairs = srv->trial_rec.recorded_pairs;
                srv->trial_rec.state = DV_TRIAL_REC_SEALING;
            } else if (!dup0 && !dup1 && srv->trial_rec.fp) {
                char line[4096];
                size_t llen = dv_trial_format_pair_line(
                    line, sizeof(line), pair_seq, srv->trial_caps.stream_gen,
                    cam0, cam1, lm0, lm1);
                if (llen == 0) {
                    detach_fp = srv->trial_rec.fp;
                    srv->trial_rec.fp = NULL;
                    detach_seal = false;
                    dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
                    dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
                    detach_pairs = srv->trial_rec.recorded_pairs;
                    dv_trial_copy_str(detach_err, sizeof(detach_err), "format_overflow");
                    srv->trial_rec.state = DV_TRIAL_REC_SEALING;
                } else if (srv->trial_rec.bytes_written + llen + 64u > srv->trial_rec.max_bytes) {
                    detach_fp = srv->trial_rec.fp;
                    srv->trial_rec.fp = NULL;
                    detach_seal = true;
                    dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
                    dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
                    detach_pairs = srv->trial_rec.recorded_pairs;
                    srv->trial_rec.state = DV_TRIAL_REC_SEALING;
                } else if (fwrite(line, 1u, llen, srv->trial_rec.fp) != llen || ferror(srv->trial_rec.fp)) {
                    detach_fp = srv->trial_rec.fp;
                    srv->trial_rec.fp = NULL;
                    detach_seal = false;
                    dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
                    dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
                    detach_pairs = srv->trial_rec.recorded_pairs;
                    dv_trial_copy_str(detach_err, sizeof(detach_err), "write_failed");
                    srv->trial_rec.state = DV_TRIAL_REC_SEALING;
                } else {
                    if (srv->trial_rec.mark_state == DV_TRIAL_MARK_ARMED &&
                        pair_seq > srv->trial_rec.mark_requested_after_pair_seq) {
                        if (srv->trial_rec.recorded_pairs > 0) {
                            srv->trial_rec.stationary_end_pair_seq = srv->trial_rec.last_pair_seq;
                        }
                        srv->trial_rec.move_start_pair_seq = pair_seq;
                        srv->trial_rec.mark_state = DV_TRIAL_MARK_MARKED;
                    }
                    if (srv->trial_rec.recorded_pairs == 0) {
                        srv->trial_rec.first_pair_seq = pair_seq;
                    }
                    srv->trial_rec.last_pair_seq = pair_seq;
                    srv->trial_rec.recorded_pairs++;
                    srv->trial_rec.bytes_written += llen;
                    srv->trial_rec.has_last_cam[0] = true;
                    srv->trial_rec.last_cam_seq[0] = cam0->seq;
                    srv->trial_rec.last_cam_ts[0] = cam0->timestamp_us;
                    srv->trial_rec.has_last_cam[1] = true;
                    srv->trial_rec.last_cam_seq[1] = cam1->seq;
                    srv->trial_rec.last_cam_ts[1] = cam1->timestamp_us;

                    if (srv->trial_rec.recorded_pairs >= srv->trial_rec.max_pairs) {
                        detach_fp = srv->trial_rec.fp;
                        srv->trial_rec.fp = NULL;
                        detach_seal = true;
                        dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
                        dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
                        detach_pairs = srv->trial_rec.recorded_pairs;
                        srv->trial_rec.state = DV_TRIAL_REC_SEALING;
                    }
                }
            }
        }
    }

    /* 2. Armed single-pair native RAW10 snapshot path (copy before next dv_stereo_poll_pair) */
    if (srv->trial_snap.state == DV_TRIAL_SNAP_ARMED &&
        pair_seq > srv->trial_snap.armed_after_pair_seq) {
        bool dims_ok = true;
        if (srv->trial_caps.has_calib) {
            dims_ok = ((uint32_t)cam0->width == srv->trial_caps.w0 &&
                       (uint32_t)cam0->height == srv->trial_caps.h0 &&
                       (uint32_t)cam1->width == srv->trial_caps.w1 &&
                       (uint32_t)cam1->height == srv->trial_caps.h1);
        }
        if (!dims_ok) {
            srv->trial_snap.state = DV_TRIAL_SNAP_ERROR;
            dv_trial_copy_str(srv->trial_snap.error_msg, sizeof(srv->trial_snap.error_msg), "calibration_size_mismatch");
        } else if (!cam0->data || !cam1->data ||
                   cam0->data_bytes == 0 || cam1->data_bytes == 0 ||
                   cam0->data_bytes > DV_TRIAL_MAX_RAW10_BYTES ||
                   cam1->data_bytes > DV_TRIAL_MAX_RAW10_BYTES) {
            srv->trial_snap.state = DV_TRIAL_SNAP_ERROR;
            dv_trial_copy_str(srv->trial_snap.error_msg, sizeof(srv->trial_snap.error_msg), "invalid_raw10_buffer");
        } else {
            const dv_raw10_view_t *views[2] = {cam0, cam1};
            bool alloc_ok = true;
            for (int c = 0; c < 2; ++c) {
                if (srv->trial_snap.raw_cap[c] < views[c]->data_bytes) {
                    uint8_t *p = (uint8_t *)realloc(srv->trial_snap.raw_buf[c], views[c]->data_bytes);
                    if (!p) {
                        alloc_ok = false;
                        break;
                    }
                    srv->trial_snap.raw_buf[c] = p;
                    srv->trial_snap.raw_cap[c] = views[c]->data_bytes;
                }
            }
            if (!alloc_ok) {
                srv->trial_snap.state = DV_TRIAL_SNAP_ERROR;
                dv_trial_copy_str(srv->trial_snap.error_msg, sizeof(srv->trial_snap.error_msg), "oom");
            } else {
                for (int c = 0; c < 2; ++c) {
                    memcpy(srv->trial_snap.raw_buf[c], views[c]->data, views[c]->data_bytes);
                    srv->trial_snap.raw_len[c] = views[c]->data_bytes;
                    srv->trial_snap.cam_seq[c] = views[c]->seq;
                    srv->trial_snap.cam_ts_us[c] = views[c]->timestamp_us;
                    srv->trial_snap.width[c] = views[c]->width;
                    srv->trial_snap.height[c] = views[c]->height;
                    srv->trial_snap.stride[c] = views[c]->stride;
                    srv->trial_snap.bayer_phase[c] = views[c]->bayer_phase;
                    srv->trial_snap.flip_180[c] = views[c]->flip_180;
                }
                srv->trial_snap.pair_seq = pair_seq;
                srv->trial_snap.sync_delta_ms = sync_delta_ms;
                srv->trial_snap.state = DV_TRIAL_SNAP_WRITING;
                srv->trial_snap.has_work = true;
                pthread_cond_signal(&srv->trial_snap_cv);
            }
        }
    }
    pthread_mutex_unlock(&srv->trial_mu);

    if (detach_fp) {
        bool ok = dv_trial_finish_detached_file(detach_fp, detach_tmp, detach_final,
                                                detach_pairs, detach_seal);
        pthread_mutex_lock(&srv->trial_mu);
        if (detach_seal && ok) {
            srv->trial_rec.state = DV_TRIAL_REC_SEALED;
            srv->trial_rec.error_msg[0] = '\0';
        } else {
            srv->trial_rec.state = DV_TRIAL_REC_ERROR;
            dv_trial_copy_str(srv->trial_rec.error_msg, sizeof(srv->trial_rec.error_msg),
                              detach_err[0] ? detach_err : "seal_failed");
        }
        pthread_mutex_unlock(&srv->trial_mu);
    }
}

void dv_http_trial_on_idle(dv_http_server_t *srv, uint64_t now_us) {
    if (!srv || !srv->trial_mu_init) {
        return;
    }
    if (now_us == 0) {
        now_us = dv_http_now_us();
    }
    FILE *detach_fp = NULL;
    char detach_tmp[512], detach_final[512];
    uint64_t detach_pairs = 0;
    detach_tmp[0] = '\0';
    detach_final[0] = '\0';

    pthread_mutex_lock(&srv->trial_mu);
    if (srv->trial_rec.state == DV_TRIAL_REC_RECORDING &&
        now_us >= srv->trial_rec.start_mono_us &&
        (now_us - srv->trial_rec.start_mono_us) >= srv->trial_rec.max_duration_us) {
        detach_fp = srv->trial_rec.fp;
        srv->trial_rec.fp = NULL;
        dv_trial_copy_str(detach_tmp, sizeof(detach_tmp), srv->trial_rec.tmp_path);
        dv_trial_copy_str(detach_final, sizeof(detach_final), srv->trial_rec.final_path);
        detach_pairs = srv->trial_rec.recorded_pairs;
        srv->trial_rec.state = DV_TRIAL_REC_SEALING;
    }
    pthread_mutex_unlock(&srv->trial_mu);

    if (detach_fp) {
        bool ok = dv_trial_finish_detached_file(detach_fp, detach_tmp, detach_final,
                                                detach_pairs, true);
        pthread_mutex_lock(&srv->trial_mu);
        if (ok) {
            srv->trial_rec.state = DV_TRIAL_REC_SEALED;
            srv->trial_rec.error_msg[0] = '\0';
        } else {
            srv->trial_rec.state = DV_TRIAL_REC_ERROR;
            dv_trial_copy_str(srv->trial_rec.error_msg, sizeof(srv->trial_rec.error_msg), "seal_failed");
        }
        pthread_mutex_unlock(&srv->trial_mu);
    }
}

void dv_http_set_follow_control(dv_http_server_t *srv, dv_follow_control_fn cb, void *ctx) {
    pthread_mutex_lock(srv->mu);
    srv->follow_control=cb;
    srv->follow_ctx=ctx;
    pthread_mutex_unlock(srv->mu);
}

void dv_http_set_aa55_manual(dv_http_server_t *srv, dv_aa55_manual_fn cb, void *user_ctx) {
    if (!srv || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    srv->aa55_manual_cb = cb;
    srv->aa55_manual_ctx = user_ctx;
    pthread_mutex_unlock(srv->mu);
}

void dv_http_set_aa55_light(dv_http_server_t *srv, dv_aa55_light_fn cb, void *user_ctx) {
    if (!srv || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    srv->aa55_light_cb = cb;
    srv->aa55_light_ctx = user_ctx;
    pthread_mutex_unlock(srv->mu);
}

void dv_http_set_cam_exposure(dv_http_server_t *srv, dv_cam_exposure_fn cb, void *user_ctx) {
    if (!srv || !srv->mu) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    srv->cam_exposure_cb = cb;
    srv->cam_exposure_ctx = user_ctx;
    pthread_mutex_unlock(srv->mu);
}

static void dv_voa_prev_job_free(dv_voa_prev_job_t *j) {
    if (!j) return;
    free(j->buf[0]); j->buf[0] = NULL;
    free(j->buf[1]); j->buf[1] = NULL;
    j->len[0] = j->len[1] = 0;
    j->cap[0] = j->cap[1] = 0;
    j->occupied = false;
}

static bool dv_voa_prev_ensure_buf(uint8_t **ptr, size_t *cap, size_t need) {
    if (need == 0) return false;
    if (*ptr && *cap >= need) return true;
    uint8_t *nb = (uint8_t *)realloc(*ptr, need);
    if (!nb) return false;
    *ptr = nb;
    *cap = need;
    return true;
}

static bool dv_voa_prev_encode_pair(dv_http_server_t *srv,
                                    const dv_voa_prev_job_t *job,
                                    uint8_t **work_rgb0, size_t *work_rgb0_cap,
                                    uint8_t **work_rgb1, size_t *work_rgb1_cap,
                                    uint8_t **out_j0, size_t *out_l0,
                                    uint8_t **out_j1, size_t *out_l1) {
    *out_j0 = NULL; *out_j1 = NULL;
    *out_l0 = 0; *out_l1 = 0;

    /* Optional deterministic test hooks (offline regression only) */
    const char *delay_env = getenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    if (delay_env && delay_env[0]) {
        long ms = strtol(delay_env, NULL, 10);
        if (ms > 0 && ms <= 500) {
            struct timespec ts = {ms / 1000L, (ms % 1000L) * 1000000L};
            nanosleep(&ts, NULL);
        }
    }
    const char *fail_env = getenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");
    int fail_cam = (fail_env && (fail_env[0] == '0' || fail_env[0] == '1')) ? (fail_env[0] - '0') : -1;

    const uint8_t *rgb[2] = {NULL, NULL};
    int w[2] = {0, 0}, h[2] = {0, 0};

    if (job->is_raw) {
        if (!srv->cfg.voa_raw_to_rgb_fn || job->preview_w <= 0 || job->preview_h <= 0) {
            return false;
        }
        size_t rgb_bytes = (size_t)job->preview_w * (size_t)job->preview_h * 3u;
        if (!dv_voa_prev_ensure_buf(work_rgb0, work_rgb0_cap, rgb_bytes) ||
            !dv_voa_prev_ensure_buf(work_rgb1, work_rgb1_cap, rgb_bytes)) {
            return false;
        }
        uint8_t *dsts[2] = {*work_rgb0, *work_rgb1};
        for (int c = 0; c < 2; ++c) {
            if (fail_cam == c) return false;
            dv_raw10_view_t view = job->raw_meta[c];
            view.data = job->buf[c];
            view.data_bytes = job->len[c];
            if (!view.data || view.data_bytes == 0) return false;
            if (srv->cfg.voa_raw_to_rgb_fn(&view, job->preview_w, job->preview_h, dsts[c]) != 0) {
                return false;
            }
            rgb[c] = dsts[c];
            w[c] = job->preview_w;
            h[c] = job->preview_h;
        }
    } else {
        for (int c = 0; c < 2; ++c) {
            if (fail_cam == c) return false;
            rgb[c] = job->buf[c];
            w[c] = job->rgb_w[c];
            h[c] = job->rgb_h[c];
            if (!rgb[c] || w[c] <= 0 || h[c] <= 0) return false;
        }
    }

    size_t cap0 = (size_t)w[0] * (size_t)h[0] + 16384u;
    size_t cap1 = (size_t)w[1] * (size_t)h[1] + 16384u;
    uint8_t *j0 = (uint8_t *)malloc(cap0);
    uint8_t *j1 = (uint8_t *)malloc(cap1);
    size_t l0 = 0, l1 = 0;
    bool ok = (j0 && j1 &&
               dv_jpeg_encode_rgb(rgb[0], w[0], h[0], DV_HTTP_JPEG_QUALITY, j0, cap0, &l0, NULL, NULL) &&
               dv_jpeg_encode_rgb(rgb[1], w[1], h[1], DV_HTTP_JPEG_QUALITY, j1, cap1, &l1, NULL, NULL) &&
               l0 > 0 && l1 > 0);
    if (!ok) {
        free(j0);
        free(j1);
        return false;
    }
    *out_j0 = j0; *out_l0 = l0;
    *out_j1 = j1; *out_l1 = l1;
    return true;
}

static void *dv_voa_preview_worker_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    uint8_t *work_rgb0 = NULL, *work_rgb1 = NULL;
    size_t work_rgb0_cap = 0, work_rgb1_cap = 0;

    for (;;) {
        pthread_mutex_lock(srv->mu);
        while (!srv->voa_prev_stop && !srv->voa_prev_pending.occupied) {
            pthread_cond_wait(&srv->voa_prev_cv, srv->mu);
        }
        if (srv->voa_prev_stop) {
            pthread_mutex_unlock(srv->mu);
            break;
        }
        /* O(1) pointer swap: move pending -> inflight, recycle inflight buffers to pending */
        dv_voa_prev_job_t tmp = srv->voa_prev_inflight;
        srv->voa_prev_inflight = srv->voa_prev_pending;
        srv->voa_prev_pending = tmp;
        srv->voa_prev_pending.occupied = false;
        srv->voa_prev_inflight.occupied = true;
        pthread_mutex_unlock(srv->mu);

        uint64_t t_enc0 = dv_http_now_us();
        uint8_t *j0 = NULL, *j1 = NULL;
        size_t l0 = 0, l1 = 0;
        bool ok = dv_voa_prev_encode_pair(srv, &srv->voa_prev_inflight,
                                          &work_rgb0, &work_rgb0_cap,
                                          &work_rgb1, &work_rgb1_cap,
                                          &j0, &l0, &j1, &l1);
        uint64_t enc_us = dv_http_now_us() - t_enc0;

        pthread_mutex_lock(srv->mu);
        srv->voa_prev_stats.last_encode_us = enc_us;
        if (enc_us > srv->voa_prev_stats.max_encode_us) {
            srv->voa_prev_stats.max_encode_us = enc_us;
        }
        bool pkg_stale = srv->voa_prev_stop ||
                         (srv->voa_prev_inflight.gen < srv->voa_prev_min_valid_gen) ||
                         (strcmp(srv->voa_prev_inflight.preview.session_id, srv->voa_prev_active_session) != 0);
        bool fixed_spot_stale = srv->voa_prev_inflight.preview.pred_spot_valid &&
                                (srv->voa_prev_inflight.gen < srv->voa_prev_min_spot_gen);
        bool follow_ray_stale = srv->voa_prev_inflight.preview.follow_ray_valid &&
                                (srv->voa_prev_inflight.gen < srv->voa_prev_min_follow_ray_gen);
        bool follow_hit_stale = srv->voa_prev_inflight.preview.follow_hit_valid &&
                                (srv->voa_prev_inflight.gen < srv->voa_prev_min_follow_hit_gen);
        bool spot_stale = fixed_spot_stale || follow_ray_stale || follow_hit_stale;
        if (!ok) {
            srv->voa_prev_stats.encode_failures++;
            free(j0);
            free(j1);
            if (!pkg_stale) {
                /* Whole-package invalidation on single-cam/dual encode failure */
                srv->voa_prev_min_valid_gen = srv->voa_prev_inflight.gen;
                srv->voa_prev_min_spot_gen = srv->voa_prev_inflight.gen;
                srv->voa_prev_min_follow_ray_gen = srv->voa_prev_inflight.gen;
                srv->voa_prev_min_follow_hit_gen = srv->voa_prev_inflight.gen;
                srv->voa_preview = srv->voa_prev_inflight.preview;
                srv->voa_preview.pred_spot_valid = false;
                memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
                memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
                memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
                srv->voa_preview.follow_ray_valid = false;
                srv->voa_preview.follow_ray_start_uv_valid = false;
                srv->voa_preview.follow_hit_valid = false;
                memset(srv->voa_preview.follow_hit_cam0_mm, 0, sizeof(srv->voa_preview.follow_hit_cam0_mm));
                memset(srv->voa_preview.follow_hit_uv0, 0, sizeof(srv->voa_preview.follow_hit_uv0));
                memset(srv->voa_preview.follow_hit_uv1, 0, sizeof(srv->voa_preview.follow_hit_uv1));
                srv->voa_preview_valid = true;
                srv->voa_prev_has_images = false;
            }
        } else if (pkg_stale || spot_stale) {
            /* Discard either a whole-package stale job OR a late valid-spot job that
             * would otherwise resurrect an old predicted spot after a drop/no-hit. */
            srv->voa_prev_stats.discarded_stale++;
            free(j0);
            free(j1);
        } else {
            /* Atomic same-pair publish: overlay + both JPEGs swapped together */
            srv->voa_preview = srv->voa_prev_inflight.preview;
            srv->voa_preview_valid = true;
            free(srv->voa_prev_jpeg[0]);
            free(srv->voa_prev_jpeg[1]);
            srv->voa_prev_jpeg[0] = j0;
            srv->voa_prev_jpeg[1] = j1;
            srv->voa_prev_jpeg_len[0] = l0;
            srv->voa_prev_jpeg_len[1] = l1;
            srv->voa_prev_jpeg_cap[0] = l0;
            srv->voa_prev_jpeg_cap[1] = l1;
            memcpy(srv->voa_prev_img_session, srv->voa_prev_inflight.preview.session_id,
                   sizeof(srv->voa_prev_img_session));
            srv->voa_prev_img_pair_id = srv->voa_prev_inflight.preview.stereo_pair_id;
            srv->voa_prev_img_cam_seq[0] = srv->voa_prev_inflight.preview.cam0_v4l2_seq;
            srv->voa_prev_img_cam_seq[1] = srv->voa_prev_inflight.preview.cam1_v4l2_seq;
            srv->voa_prev_has_images = true;
            srv->voa_prev_stats.published_pairs++;
        }
        srv->voa_prev_inflight.occupied = false;
        pthread_mutex_unlock(srv->mu);
    }

    free(work_rgb0);
    free(work_rgb1);
    return NULL;
}

static void dv_voa_prev_submit_common(dv_http_server_t *srv,
                                      const dv_voa_preview_t *preview,
                                      bool is_raw,
                                      const dv_raw10_view_t *raw0, const dv_raw10_view_t *raw1,
                                      int preview_w, int preview_h,
                                      const uint8_t *rgb0, int w0, int h0,
                                      const uint8_t *rgb1, int w1, int h1) {
    if (!srv || !srv->mu || !preview || !srv->cfg.voa_preview_enabled) {
        return;
    }

    bool have_src = is_raw
        ? (raw0 && raw1 && raw0->data && raw1->data && raw0->data_bytes > 0 && raw1->data_bytes > 0)
        : (rgb0 && rgb1 && w0 > 0 && h0 > 0 && w1 > 0 && h1 > 0);
    bool is_held_or_stale = preview->held || !preview->pair_fresh || !have_src;

    /* Synchronous A/B fallback path (when --voa-preview-sync is explicitly set) */
    if (srv->cfg.voa_preview_sync) {
        uint64_t t0 = dv_http_now_us();
        if (is_held_or_stale) {
            pthread_mutex_lock(srv->mu);
            srv->voa_preview = *preview;
            srv->voa_preview.pred_spot_valid = false;
            srv->voa_preview.follow_ray_valid = false;
            srv->voa_preview.follow_ray_start_uv_valid = false;
            srv->voa_preview.follow_hit_valid = false;
            srv->voa_preview_valid = true;
            srv->voa_prev_has_images = false;
            pthread_mutex_unlock(srv->mu);
            return;
        }
        if (!preview->pred_spot_valid || !preview->follow_ray_valid || !preview->follow_hit_valid) {
            /* Only clear old valid overlay & image binding on valid -> invalid transition;
             * if ONLY fixed CAD pred_spot dropped while live paired images & software follow ray
             * remain valid, clear ONLY pred_spot in-place so paired images & follow ray stay live. */
            pthread_mutex_lock(srv->mu);
            bool dropped_fixed = srv->voa_preview.pred_spot_valid && !preview->pred_spot_valid;
            bool dropped_follow =
                (srv->voa_preview.follow_ray_valid && !preview->follow_ray_valid) ||
                (srv->voa_preview.follow_hit_valid && !preview->follow_hit_valid);
            if (dropped_fixed && !dropped_follow &&
                srv->voa_preview.follow_ray_valid && preview->follow_ray_valid &&
                srv->voa_prev_has_images) {
                srv->voa_preview.pred_spot_valid = false;
                memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
                memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
                memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
                srv->voa_preview.pred_spot_t_mm = 0.0;
                srv->voa_preview.invalid_reason = preview->invalid_reason;
            } else if (dropped_fixed || dropped_follow) {
                srv->voa_preview = *preview;
                if (!preview->pred_spot_valid) {
                    memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
                    memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
                    memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
                }
                if (!preview->follow_hit_valid) {
                    memset(srv->voa_preview.follow_hit_cam0_mm, 0, sizeof(srv->voa_preview.follow_hit_cam0_mm));
                    memset(srv->voa_preview.follow_hit_uv0, 0, sizeof(srv->voa_preview.follow_hit_uv0));
                    memset(srv->voa_preview.follow_hit_uv1, 0, sizeof(srv->voa_preview.follow_hit_uv1));
                }
                srv->voa_preview_valid = true;
                srv->voa_prev_has_images = false;
            }
            pthread_mutex_unlock(srv->mu);
        }
        dv_voa_prev_job_t tmp;
        memset(&tmp, 0, sizeof(tmp));
        tmp.preview = *preview;
        tmp.is_raw = is_raw;
        tmp.preview_w = preview_w;
        tmp.preview_h = preview_h;
        if (is_raw) {
            tmp.raw_meta[0] = *raw0; tmp.raw_meta[1] = *raw1;
            tmp.buf[0] = (uint8_t *)raw0->data; tmp.len[0] = raw0->data_bytes;
            tmp.buf[1] = (uint8_t *)raw1->data; tmp.len[1] = raw1->data_bytes;
        } else {
            tmp.buf[0] = (uint8_t *)rgb0; tmp.rgb_w[0] = w0; tmp.rgb_h[0] = h0;
            tmp.buf[1] = (uint8_t *)rgb1; tmp.rgb_w[1] = w1; tmp.rgb_h[1] = h1;
        }
        uint8_t *w0b = NULL, *w1b = NULL, *j0 = NULL, *j1 = NULL;
        size_t w0c = 0, w1c = 0, l0 = 0, l1 = 0;
        bool ok = dv_voa_prev_encode_pair(srv, &tmp, &w0b, &w0c, &w1b, &w1c, &j0, &l0, &j1, &l1);
        free(w0b); free(w1b);
        uint64_t enc_us = dv_http_now_us() - t0;

        pthread_mutex_lock(srv->mu);
        srv->voa_prev_stats.submitted_pairs++;
        srv->voa_prev_stats.last_encode_us = enc_us;
        if (enc_us > srv->voa_prev_stats.max_encode_us) srv->voa_prev_stats.max_encode_us = enc_us;
        if (ok) {
            srv->voa_preview = *preview;
            srv->voa_preview_valid = true;
            free(srv->voa_prev_jpeg[0]); free(srv->voa_prev_jpeg[1]);
            srv->voa_prev_jpeg[0] = j0; srv->voa_prev_jpeg[1] = j1;
            srv->voa_prev_jpeg_len[0] = l0; srv->voa_prev_jpeg_len[1] = l1;
            srv->voa_prev_jpeg_cap[0] = l0; srv->voa_prev_jpeg_cap[1] = l1;
            memcpy(srv->voa_prev_img_session, preview->session_id, sizeof(srv->voa_prev_img_session));
            srv->voa_prev_img_pair_id = preview->stereo_pair_id;
            srv->voa_prev_img_cam_seq[0] = preview->cam0_v4l2_seq;
            srv->voa_prev_img_cam_seq[1] = preview->cam1_v4l2_seq;
            srv->voa_prev_has_images = true;
            srv->voa_prev_stats.published_pairs++;
        } else {
            srv->voa_prev_stats.encode_failures++;
            /* Atomically invalidate old snapshot on sync encode failure */
            srv->voa_preview = *preview;
            srv->voa_preview.pred_spot_valid = false;
            memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
            memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
            memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
            srv->voa_preview.follow_ray_valid = false;
            srv->voa_preview.follow_ray_start_uv_valid = false;
            srv->voa_preview.follow_hit_valid = false;
            memset(srv->voa_preview.follow_hit_cam0_mm, 0, sizeof(srv->voa_preview.follow_hit_cam0_mm));
            memset(srv->voa_preview.follow_hit_uv0, 0, sizeof(srv->voa_preview.follow_hit_uv0));
            memset(srv->voa_preview.follow_hit_uv1, 0, sizeof(srv->voa_preview.follow_hit_uv1));
            srv->voa_preview_valid = true;
            srv->voa_prev_has_images = false;
        }
        pthread_mutex_unlock(srv->mu);
        return;
    }

    /* Async bounded 2-slot path (1 in-flight + 1 pending latest-only) */
    uint64_t t_sub0 = dv_http_now_us();
    pthread_mutex_lock(srv->mu);

    bool session_changed = (srv->voa_prev_active_session[0] != '\0' &&
                            strcmp(srv->voa_prev_active_session, preview->session_id) != 0);
    if (srv->voa_prev_active_session[0] == '\0' || session_changed) {
        memcpy(srv->voa_prev_active_session, preview->session_id, sizeof(srv->voa_prev_active_session));
    }

    uint64_t gen = ++srv->voa_prev_submit_gen;

    /* Whole-package invalidation on held/stale/stream-drop or session change:
     * bump all watermarks and drop pending. */
    if (is_held_or_stale || session_changed) {
        srv->voa_prev_min_valid_gen = gen;
        srv->voa_prev_min_spot_gen = gen;
        srv->voa_prev_min_follow_ray_gen = gen;
        srv->voa_prev_min_follow_hit_gen = gen;
        if (srv->voa_prev_pending.occupied) {
            srv->voa_prev_pending.occupied = false;
            srv->voa_prev_stats.dropped_pending++;
        }
        srv->voa_preview = *preview;
        srv->voa_preview.pred_spot_valid = false;
        srv->voa_preview.follow_ray_valid = false;
        srv->voa_preview.follow_ray_start_uv_valid = false;
        srv->voa_preview.follow_hit_valid = false;
        srv->voa_preview_valid = true;
        srv->voa_prev_has_images = false;
        pthread_mutex_unlock(srv->mu);
        return;
    }

    if (!preview->pred_spot_valid) {
        srv->voa_prev_min_spot_gen = gen;
    }
    if (!preview->follow_ray_valid) {
        srv->voa_prev_min_follow_ray_gen = gen;
    }
    if (!preview->follow_hit_valid) {
        srv->voa_prev_min_follow_hit_gen = gen;
    }
    /* Separate spot/ray clearing from whole-package image-dropping:
     * If ONLY fixed CAD pred_spot dropped while live paired images & software follow ray
     * remain valid, clear ONLY pred_spot in-place so paired images & follow ray stay live;
     * otherwise clear live overlay & old image binding on valid -> invalid transition. */
    bool dropped_fixed = srv->voa_preview.pred_spot_valid && !preview->pred_spot_valid;
    bool dropped_follow =
        (srv->voa_preview.follow_ray_valid && !preview->follow_ray_valid) ||
        (srv->voa_preview.follow_hit_valid && !preview->follow_hit_valid);
    if (dropped_fixed && !dropped_follow &&
        srv->voa_preview.follow_ray_valid && preview->follow_ray_valid &&
        srv->voa_prev_has_images) {
        srv->voa_preview.pred_spot_valid = false;
        memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
        memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
        memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
        srv->voa_preview.pred_spot_t_mm = 0.0;
        srv->voa_preview.invalid_reason = preview->invalid_reason;
    } else if (dropped_fixed || dropped_follow) {
        srv->voa_preview = *preview;
        if (!preview->pred_spot_valid) {
            memset(srv->voa_preview.pred_spot_cam0_mm, 0, sizeof(srv->voa_preview.pred_spot_cam0_mm));
            memset(srv->voa_preview.pred_spot_uv0, 0, sizeof(srv->voa_preview.pred_spot_uv0));
            memset(srv->voa_preview.pred_spot_uv1, 0, sizeof(srv->voa_preview.pred_spot_uv1));
        }
        if (!preview->follow_hit_valid) {
            memset(srv->voa_preview.follow_hit_cam0_mm, 0, sizeof(srv->voa_preview.follow_hit_cam0_mm));
            memset(srv->voa_preview.follow_hit_uv0, 0, sizeof(srv->voa_preview.follow_hit_uv0));
            memset(srv->voa_preview.follow_hit_uv1, 0, sizeof(srv->voa_preview.follow_hit_uv1));
        }
        srv->voa_preview_valid = true;
        srv->voa_prev_has_images = false;
    }

    size_t sz0 = is_raw ? raw0->data_bytes : ((size_t)w0 * (size_t)h0 * 3u);
    size_t sz1 = is_raw ? raw1->data_bytes : ((size_t)w1 * (size_t)h1 * 3u);
    if (!dv_voa_prev_ensure_buf(&srv->voa_prev_pending.buf[0], &srv->voa_prev_pending.cap[0], sz0) ||
        !dv_voa_prev_ensure_buf(&srv->voa_prev_pending.buf[1], &srv->voa_prev_pending.cap[1], sz1)) {
        srv->voa_prev_stats.encode_failures++;
        srv->voa_prev_min_valid_gen = gen;
        srv->voa_prev_min_spot_gen = gen;
        srv->voa_prev_min_follow_ray_gen = gen;
        srv->voa_prev_min_follow_hit_gen = gen;
        srv->voa_preview = *preview;
        srv->voa_preview.pred_spot_valid = false;
        srv->voa_preview.follow_ray_valid = false;
        srv->voa_preview.follow_ray_start_uv_valid = false;
        srv->voa_preview.follow_hit_valid = false;
        srv->voa_preview_valid = true;
        srv->voa_prev_has_images = false;
        pthread_mutex_unlock(srv->mu);
        return;
    }

    if (srv->voa_prev_pending.occupied) {
        srv->voa_prev_stats.dropped_pending++;
    }
    memcpy(srv->voa_prev_pending.buf[0], is_raw ? raw0->data : rgb0, sz0);
    memcpy(srv->voa_prev_pending.buf[1], is_raw ? raw1->data : rgb1, sz1);
    srv->voa_prev_pending.len[0] = sz0;
    srv->voa_prev_pending.len[1] = sz1;
    srv->voa_prev_pending.gen = gen;
    srv->voa_prev_pending.preview = *preview;
    srv->voa_prev_pending.is_raw = is_raw;
    srv->voa_prev_pending.preview_w = preview_w;
    srv->voa_prev_pending.preview_h = preview_h;
    if (is_raw) {
        srv->voa_prev_pending.raw_meta[0] = *raw0;
        srv->voa_prev_pending.raw_meta[0].data = NULL; /* never retain V4L2 pointer */
        srv->voa_prev_pending.raw_meta[1] = *raw1;
        srv->voa_prev_pending.raw_meta[1].data = NULL;
    } else {
        srv->voa_prev_pending.rgb_w[0] = w0; srv->voa_prev_pending.rgb_h[0] = h0;
        srv->voa_prev_pending.rgb_w[1] = w1; srv->voa_prev_pending.rgb_h[1] = h1;
    }
    srv->voa_prev_pending.occupied = true;
    srv->voa_prev_stats.submitted_pairs++;

    uint64_t copy_us = dv_http_now_us() - t_sub0;
    srv->voa_prev_stats.last_submit_copy_us = copy_us;
    if (copy_us > srv->voa_prev_stats.max_submit_copy_us) {
        srv->voa_prev_stats.max_submit_copy_us = copy_us;
    }

    pthread_cond_signal(&srv->voa_prev_cv);
    pthread_mutex_unlock(srv->mu);
}

void dv_http_publish_voa_preview(dv_http_server_t *srv,
                                 const dv_voa_preview_t *preview,
                                 const uint8_t *rgb0, int w0, int h0,
                                 const uint8_t *rgb1, int w1, int h1) {
    dv_voa_prev_submit_common(srv, preview, false, NULL, NULL, 0, 0, rgb0, w0, h0, rgb1, w1, h1);
}

void dv_http_publish_voa_preview_raw(dv_http_server_t *srv,
                                     const dv_voa_preview_t *preview,
                                     const dv_raw10_view_t *cam0,
                                     const dv_raw10_view_t *cam1,
                                     int preview_w, int preview_h) {
    dv_voa_prev_submit_common(srv, preview, true, cam0, cam1, preview_w, preview_h, NULL, 0, 0, NULL, 0, 0);
}

void dv_http_publish_voa_numeric(dv_http_server_t *srv,
                                 const dv_voa_preview_t *preview) {
    if (!srv || !srv->mu || !preview || !srv->cfg.voa_headless_diag) {
        return;
    }
    pthread_mutex_lock(srv->mu);
    srv->voa_preview = *preview;
    srv->voa_preview_valid = true;
    srv->voa_prev_has_images = false;

    dv_voa_headless_stats_t *st = &srv->voa_headless_stats;
    if (preview->pair_fresh && !preview->held) {
        st->evaluated_pairs++;
        st->last_pair_id = preview->stereo_pair_id;
        st->fresh_p6_pairs += preview->p6_valid;
        st->follow_ray_valid_pairs += preview->follow_ray_valid;
        st->follow_hit_valid_pairs += preview->follow_hit_valid;
        st->invalid_pairs += !preview->follow_ray_valid;
    }
    if (st->has_prev) {
        if (st->prev_follow_valid && !preview->follow_ray_valid) {
            st->drop_events++;
        } else if (!st->prev_follow_valid && preview->follow_ray_valid) {
            st->recover_events++;
        }
    }
    st->prev_follow_valid = preview->follow_ray_valid;
    st->has_prev = true;

    dv_voa_headless_rec_t *r = &srv->voa_headless_ring[srv->voa_headless_head];
    memset(r, 0, sizeof(*r));
    memcpy(r->session_id, preview->session_id, sizeof(r->session_id));
    r->status_seq = preview->status_seq;
    r->stereo_pair_id = preview->stereo_pair_id;
    r->cam0_v4l2_seq = preview->cam0_v4l2_seq;
    r->cam1_v4l2_seq = preview->cam1_v4l2_seq;
    r->pair_fresh = preview->pair_fresh;
    r->held = preview->held;
    r->is_synthetic = preview->is_synthetic;
    r->p6_source = preview->p6_source;
    r->p6_valid = preview->p6_valid;
    memcpy(r->p6_cam0_mm, preview->p6_cam0_mm, sizeof(r->p6_cam0_mm));
    r->follow_ray_valid = preview->follow_ray_valid;
    memcpy(r->follow_ray_dir_cam0, preview->follow_ray_dir_cam0, sizeof(r->follow_ray_dir_cam0));
    r->follow_hit_valid = preview->follow_hit_valid;
    memcpy(r->follow_hit_cam0_mm, preview->follow_hit_cam0_mm, sizeof(r->follow_hit_cam0_mm));
    r->follow_hit_p6_offset_mm = preview->follow_hit_p6_offset_mm;
    r->follow_invalid_reason = preview->follow_invalid_reason;
    r->pred_spot_valid = preview->pred_spot_valid;
    r->invalid_reason = preview->invalid_reason;
    srv->voa_headless_head = (srv->voa_headless_head + 1u) % DV_VOA_HEADLESS_RING_CAP;
    if (srv->voa_headless_count < DV_VOA_HEADLESS_RING_CAP) {
        srv->voa_headless_count++;
    }
    pthread_mutex_unlock(srv->mu);
}

void dv_http_stop(dv_http_server_t *srv) {
    if (!srv) {
        return;
    }
    if (srv->queue_mu_init) {
        pthread_mutex_lock(&srv->queue_mu);
        srv->stop = true;
        if (srv->queue_cv_init) {
            pthread_cond_broadcast(&srv->queue_cv);
        }
        pthread_mutex_unlock(&srv->queue_mu);
    }
    /* Wake the preview encoder and any worker waiting for a fresh JPEG so the
     * shutdown path never waits out DV_HTTP_JPEG_WAIT_MS. */
    if (srv->mu && srv->preview_cv_init) {
        pthread_mutex_lock(srv->mu);
        srv->vspot_cb_closing = true;
        srv->vspot_follow_cb = NULL;
        srv->vspot_follow_ctx = NULL;
        srv->enc_stop = true;
        pthread_cond_broadcast(&srv->preview_cv);
        if (srv->voa_prev_cv_init) {
            srv->voa_prev_stop = true;
            pthread_cond_broadcast(&srv->voa_prev_cv);
        }
        pthread_mutex_unlock(srv->mu);
    }
    if (srv->wake_pipe[1] >= 0) {
        char b = 1;
        ssize_t ignored = write(srv->wake_pipe[1], &b, 1u);
        (void)ignored;
    }
    if (srv->thread_started) {
        pthread_join(srv->thread, NULL);
        srv->thread_started = false;
    }
    if (srv->preview_enc_started) {
        pthread_join(srv->preview_enc_thread, NULL);
        srv->preview_enc_started = false;
    }
    if (srv->voa_prev_thread_started) {
        pthread_join(srv->voa_prev_thread, NULL);
        srv->voa_prev_thread_started = false;
    }
    if (srv->trial_mu_init && srv->trial_snap_cv_init) {
        pthread_mutex_lock(&srv->trial_mu);
        srv->trial_snap_stop = true;
        pthread_cond_broadcast(&srv->trial_snap_cv);
        pthread_mutex_unlock(&srv->trial_mu);
    }
    if (srv->trial_snap_started) {
        pthread_join(srv->trial_snap_thread, NULL);
        srv->trial_snap_started = false;
    }
    if (srv->queue_mu_init && srv->queue_cv_init) {
        pthread_mutex_lock(&srv->queue_mu);
        pthread_cond_broadcast(&srv->queue_cv);
        pthread_mutex_unlock(&srv->queue_mu);
    }
    for (int i = 0; i < srv->workers_started; ++i) {
        pthread_join(srv->workers[i], NULL);
    }
    srv->workers_started = 0;
    while (srv->q_count > 0) {
        int cfd = srv->q_fds[srv->q_head];
        srv->q_head = (srv->q_head + 1) % DV_HTTP_QUEUE_CAP;
        srv->q_count--;
        if (cfd >= 0) {
            close(cfd);
        }
    }
    if (srv->ircut_mu_init) {
        pthread_mutex_destroy(&srv->ircut_mu);
        srv->ircut_mu_init = false;
    }
    if (srv->listen_fd >= 0) {
        close(srv->listen_fd);
        srv->listen_fd = -1;
    }
    if (srv->wake_pipe[0] >= 0) {
        close(srv->wake_pipe[0]);
        srv->wake_pipe[0] = -1;
    }
    if (srv->wake_pipe[1] >= 0) {
        close(srv->wake_pipe[1]);
        srv->wake_pipe[1] = -1;
    }
    for (int c = 0; c < 2; ++c) {
        srv->preview[c].active = NULL;
        for (int i = 0; i < DV_HTTP_PREVIEW_POOL_SLOTS; ++i) {
            free(srv->preview[c].pool[i].data);
            srv->preview[c].pool[i].data = NULL;
        }
        free(srv->preview[c].stage_rgb);
        srv->preview[c].stage_rgb = NULL;
        srv->preview[c].stage_cap = 0;
        free(srv->voa_prev_jpeg[c]);
        srv->voa_prev_jpeg[c] = NULL;
        srv->voa_prev_jpeg_len[c] = 0;
        srv->voa_prev_jpeg_cap[c] = 0;
    }
    if (srv->preview_cv_init) {
        pthread_cond_destroy(&srv->preview_cv);
        srv->preview_cv_init = false;
    }
    dv_voa_prev_job_free(&srv->voa_prev_pending);
    dv_voa_prev_job_free(&srv->voa_prev_inflight);
    if (srv->voa_prev_cv_init) {
        pthread_cond_destroy(&srv->voa_prev_cv);
        srv->voa_prev_cv_init = false;
    }
    if (srv->vspot_cb_cv_init) {
        pthread_cond_destroy(&srv->vspot_cb_cv);
        srv->vspot_cb_cv_init = false;
    }
    if (srv->trial_mu_init) {
        if (srv->trial_rec.fp) {
            fclose(srv->trial_rec.fp);
            srv->trial_rec.fp = NULL;
            if (srv->trial_rec.tmp_path[0] != '\0') {
                (void)unlink(srv->trial_rec.tmp_path);
            }
        }
        free(srv->trial_snap.raw_buf[0]);
        free(srv->trial_snap.raw_buf[1]);
        srv->trial_snap.raw_buf[0] = NULL;
        srv->trial_snap.raw_buf[1] = NULL;
    }
    if (srv->trial_snap_cv_init) {
        pthread_cond_destroy(&srv->trial_snap_cv);
        srv->trial_snap_cv_init = false;
    }
    if (srv->trial_mu_init) {
        pthread_mutex_destroy(&srv->trial_mu);
        srv->trial_mu_init = false;
    }
    if (srv->queue_cv_init) {
        pthread_cond_destroy(&srv->queue_cv);
        srv->queue_cv_init = false;
    }
    if (srv->queue_mu_init) {
        pthread_mutex_destroy(&srv->queue_mu);
        srv->queue_mu_init = false;
    }
    if (srv->mu) {
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        srv->mu = NULL;
    }
    free(srv);
}
