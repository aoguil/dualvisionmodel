#define _POSIX_C_SOURCE 200809L

#include "http_server.h"
#include "thin_ui.h"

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
};

typedef struct dv_sb {
    char *data;
    size_t len;
    size_t cap;
    bool oom;
} dv_sb_t;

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
        ",\"cam0_used_det\":%s"
        ",\"cam1_used_det\":%s"
        ",\"cam0_size\":[%d,%d]"
        ",\"cam1_size\":[%d,%d]",
        s->track_state,
        (unsigned)s->target_id,
        dv_bool_str(s->cam0_face_ok),
        dv_bool_str(s->cam1_face_ok),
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

    dv_sb_append_fmt(sb, ",\"profile\":{\"active\":%s,\"name\":",
                     dv_bool_str(s->personal_template_active));
    dv_sb_append_json_str(sb, s->active_profile);
    dv_sb_append_str(sb, "},\"detector_name\":");
    dv_sb_append_json_str(sb, s->detector_name);

    dv_sb_append_str(sb, ",\"timing\":{\"capture_ms\":");
    dv_sb_append_double(sb, s->timing.capture_ms);
    dv_sb_append_str(sb, ",\"cam0_infer_ms\":");
    dv_sb_append_double(sb, s->timing.cam0_infer_ms);
    dv_sb_append_str(sb, ",\"cam1_infer_ms\":");
    dv_sb_append_double(sb, s->timing.cam1_infer_ms);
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

/* ==================================================================== */
/* Zero-dependency baseline JPEG encoder                                */
/*   JFIF APP0, Annex-K quant tables scaled to q=75, SOF0 4:2:0 YCbCr,  */
/*   standard Annex-K Huffman tables, integer Loeffler/AAN 8x8 FDCT.    */
/* ==================================================================== */

static const uint8_t dv_jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

/* JPEG Annex-K base luminance quantization table (natural order). */
static const uint8_t dv_jpeg_qt_luma_base[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
};

/* JPEG Annex-K base chrominance quantization table (natural order). */
static const uint8_t dv_jpeg_qt_chroma_base[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

/* Standard Annex-K Huffman tables: bits[1..16] = code count per length. */
static const uint8_t dv_jpeg_dc_luma_bits[17] = {
    0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0
};
static const uint8_t dv_jpeg_dc_luma_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
static const uint8_t dv_jpeg_dc_chroma_bits[17] = {
    0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0
};
static const uint8_t dv_jpeg_dc_chroma_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
static const uint8_t dv_jpeg_ac_luma_bits[17] = {
    0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d
};
static const uint8_t dv_jpeg_ac_luma_vals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};
static const uint8_t dv_jpeg_ac_chroma_bits[17] = {
    0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77
};
static const uint8_t dv_jpeg_ac_chroma_vals[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

typedef struct dv_jpeg_huff {
    uint16_t code[256];
    uint8_t size[256];
} dv_jpeg_huff_t;

typedef struct dv_jpeg_bw {
    uint8_t *buf;
    size_t cap;
    size_t len;
    uint32_t acc;
    int nbits;
    bool overflow;
} dv_jpeg_bw_t;

typedef bool (*dv_jpeg_abort_fn)(void *ctx);

static void dv_jpeg_raw_u8(dv_jpeg_bw_t *bw, uint8_t v) {
    if (bw->len >= bw->cap) {
        bw->overflow = true;
        return;
    }
    bw->buf[bw->len++] = v;
}

static void dv_jpeg_raw_u16(dv_jpeg_bw_t *bw, uint16_t v) {
    dv_jpeg_raw_u8(bw, (uint8_t)(v >> 8));
    dv_jpeg_raw_u8(bw, (uint8_t)(v & 0xFFu));
}

/* Entropy-coded bytes must be byte-stuffed after every 0xFF. */
static void dv_jpeg_entropy_u8(dv_jpeg_bw_t *bw, uint8_t v) {
    dv_jpeg_raw_u8(bw, v);
    if (v == 0xFFu) {
        dv_jpeg_raw_u8(bw, 0x00u);
    }
}

static void dv_jpeg_write_bits(dv_jpeg_bw_t *bw, uint32_t code, int nbits) {
    if (nbits <= 0) {
        return;
    }
    bw->acc = (bw->acc << nbits) | (code & ((UINT32_C(1) << nbits) - 1u));
    bw->nbits += nbits;
    while (bw->nbits >= 8) {
        dv_jpeg_entropy_u8(bw, (uint8_t)((bw->acc >> (bw->nbits - 8)) & 0xFFu));
        bw->nbits -= 8;
    }
}

static void dv_jpeg_flush_bits(dv_jpeg_bw_t *bw) {
    if (bw->nbits > 0) {
        int pad = 8 - bw->nbits;
        dv_jpeg_write_bits(bw, (UINT32_C(1) << pad) - 1u, pad);
    }
}

static void dv_jpeg_build_huff(dv_jpeg_huff_t *h,
                               const uint8_t bits[17],
                               const uint8_t *vals,
                               int nvals) {
    memset(h, 0, sizeof(*h));
    int code = 0;
    int k = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int i = 0; i < (int)bits[len]; ++i) {
            if (k < nvals) {
                h->code[vals[k]] = (uint16_t)code;
                h->size[vals[k]] = (uint8_t)len;
                ++k;
            }
            ++code;
        }
        code <<= 1;
    }
}

/* Integer Loeffler-Ligtenberg-Moschytz (LL&M) forward DCT, 11 multiplies per
 * 1-D pass. Input: centered samples [-128,127]. Output: true DCT scaled by 8. */
#define DV_FDCT_CONST_BITS       13
#define DV_FDCT_PASS1_BITS       2
#define DV_FDCT_FIX_0_298631336  2446   /* FIX(0.298631336) */
#define DV_FDCT_FIX_0_390180644  3196   /* FIX(0.390180644) */
#define DV_FDCT_FIX_0_541196100  4433   /* FIX(0.541196100) */
#define DV_FDCT_FIX_0_899976223  7373   /* FIX(0.899976223) */
#define DV_FDCT_FIX_1_175875602  9633   /* FIX(1.175875602) */
#define DV_FDCT_FIX_1_306562965 10703   /* FIX(1.306562965) */
#define DV_FDCT_FIX_1_501321110 12299   /* FIX(1.501321110) */
#define DV_FDCT_FIX_1_961570560 16069   /* FIX(1.961570560) */
#define DV_FDCT_FIX_2_053119869 16819   /* FIX(2.053119869) */
#define DV_FDCT_FIX_2_562915447 20995   /* FIX(2.562915447) */
#define DV_FDCT_FIX_3_072711026 25172   /* FIX(3.072711026) */

static int32_t dv_fdct_descale(int32_t x, int n) {
    return (x + (INT32_C(1) << (n - 1))) >> n;
}

static void dv_fdct_8x8(int16_t blk[64]) {
    int32_t tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7;
    int32_t tmp10, tmp11, tmp12, tmp13;
    int32_t z1, z2, z3, z4, z5;

    /* Pass 1: rows. */
    for (int i = 0; i < 8; ++i) {
        int16_t *p = blk + i * 8;
        tmp0 = (int32_t)p[0] + p[7];
        tmp7 = (int32_t)p[0] - p[7];
        tmp1 = (int32_t)p[1] + p[6];
        tmp6 = (int32_t)p[1] - p[6];
        tmp2 = (int32_t)p[2] + p[5];
        tmp5 = (int32_t)p[2] - p[5];
        tmp3 = (int32_t)p[3] + p[4];
        tmp4 = (int32_t)p[3] - p[4];

        tmp10 = tmp0 + tmp3;
        tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2;
        tmp12 = tmp1 - tmp2;

        p[0] = (int16_t)((tmp10 + tmp11) << DV_FDCT_PASS1_BITS);
        p[4] = (int16_t)((tmp10 - tmp11) << DV_FDCT_PASS1_BITS);

        /* Even rotator: sqrt(2) * (c2*e2 +/- c6*e3). */
        z1 = tmp13 * DV_FDCT_FIX_1_306562965 + tmp12 * DV_FDCT_FIX_0_541196100;
        z2 = tmp13 * DV_FDCT_FIX_0_541196100 - tmp12 * DV_FDCT_FIX_1_306562965;
        p[2] = (int16_t)dv_fdct_descale(z1, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[6] = (int16_t)dv_fdct_descale(z2, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);

        /* Odd part per LL&M figure 8 (cK = cos(K*pi/16)). */
        z1 = tmp4 + tmp7;
        z2 = tmp5 + tmp6;
        z3 = tmp4 + tmp6;
        z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * DV_FDCT_FIX_1_175875602; /* sqrt(2) * c3 */

        tmp4 = tmp4 * DV_FDCT_FIX_0_298631336;
        tmp5 = tmp5 * DV_FDCT_FIX_2_053119869;
        tmp6 = tmp6 * DV_FDCT_FIX_3_072711026;
        tmp7 = tmp7 * DV_FDCT_FIX_1_501321110;
        z1 = z1 * -DV_FDCT_FIX_0_899976223;
        z2 = z2 * -DV_FDCT_FIX_2_562915447;
        z3 = z3 * -DV_FDCT_FIX_1_961570560;
        z4 = z4 * -DV_FDCT_FIX_0_390180644;

        z3 += z5;
        z4 += z5;

        p[7] = (int16_t)dv_fdct_descale(tmp4 + z1 + z3, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[5] = (int16_t)dv_fdct_descale(tmp5 + z2 + z4, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[3] = (int16_t)dv_fdct_descale(tmp6 + z2 + z3, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[1] = (int16_t)dv_fdct_descale(tmp7 + z1 + z4, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
    }

    /* Pass 2: columns. */
    for (int i = 0; i < 8; ++i) {
        int16_t *p = blk + i;
        tmp0 = (int32_t)p[0] + p[56];
        tmp7 = (int32_t)p[0] - p[56];
        tmp1 = (int32_t)p[8] + p[48];
        tmp6 = (int32_t)p[8] - p[48];
        tmp2 = (int32_t)p[16] + p[40];
        tmp5 = (int32_t)p[16] - p[40];
        tmp3 = (int32_t)p[24] + p[32];
        tmp4 = (int32_t)p[24] - p[32];

        tmp10 = tmp0 + tmp3;
        tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2;
        tmp12 = tmp1 - tmp2;

        p[0] = (int16_t)dv_fdct_descale(tmp10 + tmp11, DV_FDCT_PASS1_BITS);
        p[32] = (int16_t)dv_fdct_descale(tmp10 - tmp11, DV_FDCT_PASS1_BITS);

        z1 = tmp13 * DV_FDCT_FIX_1_306562965 + tmp12 * DV_FDCT_FIX_0_541196100;
        z2 = tmp13 * DV_FDCT_FIX_0_541196100 - tmp12 * DV_FDCT_FIX_1_306562965;
        p[16] = (int16_t)dv_fdct_descale(z1, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[48] = (int16_t)dv_fdct_descale(z2, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);

        z1 = tmp4 + tmp7;
        z2 = tmp5 + tmp6;
        z3 = tmp4 + tmp6;
        z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * DV_FDCT_FIX_1_175875602;

        tmp4 = tmp4 * DV_FDCT_FIX_0_298631336;
        tmp5 = tmp5 * DV_FDCT_FIX_2_053119869;
        tmp6 = tmp6 * DV_FDCT_FIX_3_072711026;
        tmp7 = tmp7 * DV_FDCT_FIX_1_501321110;
        z1 = z1 * -DV_FDCT_FIX_0_899976223;
        z2 = z2 * -DV_FDCT_FIX_2_562915447;
        z3 = z3 * -DV_FDCT_FIX_1_961570560;
        z4 = z4 * -DV_FDCT_FIX_0_390180644;

        z3 += z5;
        z4 += z5;

        p[56] = (int16_t)dv_fdct_descale(tmp4 + z1 + z3, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[40] = (int16_t)dv_fdct_descale(tmp5 + z2 + z4, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[24] = (int16_t)dv_fdct_descale(tmp6 + z2 + z3, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[8] = (int16_t)dv_fdct_descale(tmp7 + z1 + z4, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
    }
}

static void dv_jpeg_build_qtables(int quality, int qt_luma[64], int qt_chroma[64]) {
    if (quality < 1) {
        quality = 1;
    } else if (quality > 100) {
        quality = 100;
    }
    int scale = (quality < 50) ? (5000 / quality) : (200 - quality * 2);
    for (int i = 0; i < 64; ++i) {
        int l = ((int)dv_jpeg_qt_luma_base[i] * scale + 50) / 100;
        int c = ((int)dv_jpeg_qt_chroma_base[i] * scale + 50) / 100;
        if (l < 1) l = 1;
        if (l > 255) l = 255;
        if (c < 1) c = 1;
        if (c > 255) c = 255;
        qt_luma[i] = l;
        qt_chroma[i] = c;
    }
}

static int dv_jpeg_bit_len(int v) {
    int n = 0;
    while (v) {
        ++n;
        v >>= 1;
    }
    return n;
}

static void dv_jpeg_emit_amp(dv_jpeg_bw_t *bw, int v, int nbits) {
    if (nbits <= 0) {
        return;
    }
    if (v < 0) {
        v += (1 << nbits) - 1;
    }
    dv_jpeg_write_bits(bw, (uint32_t)v, nbits);
}

static int dv_jpeg_quantize(int coef, int q) {
    int div = q * 8; /* integer FDCT output is scaled up by 8 */
    if (coef < 0) {
        return -((-coef + div / 2) / div);
    }
    return (coef + div / 2) / div;
}

static void dv_jpeg_encode_block(dv_jpeg_bw_t *bw,
                                 const dv_jpeg_huff_t *dc,
                                 const dv_jpeg_huff_t *ac,
                                 const int16_t blk[64],
                                 const int qt[64],
                                 int *prev_dc) {
    int q[64];
    for (int i = 0; i < 64; ++i) {
        q[i] = dv_jpeg_quantize(blk[i], qt[i]);
    }

    int diff = q[0] - *prev_dc;
    *prev_dc = q[0];
    int cat = dv_jpeg_bit_len(diff < 0 ? -diff : diff);
    dv_jpeg_write_bits(bw, dc->code[cat], dc->size[cat]);
    dv_jpeg_emit_amp(bw, diff, cat);

    int run = 0;
    for (int k = 1; k < 64; ++k) {
        int val = q[dv_jpeg_zigzag[k]];
        if (val == 0) {
            ++run;
            continue;
        }
        while (run > 15) {
            dv_jpeg_write_bits(bw, ac->code[0xF0], ac->size[0xF0]);
            run -= 16;
        }
        cat = dv_jpeg_bit_len(val < 0 ? -val : val);
        int sym = (run << 4) | cat;
        dv_jpeg_write_bits(bw, ac->code[sym], ac->size[sym]);
        dv_jpeg_emit_amp(bw, val, cat);
        run = 0;
    }
    if (run > 0) {
        dv_jpeg_write_bits(bw, ac->code[0x00], ac->size[0x00]);
    }
}

static void dv_jpeg_write_dht(dv_jpeg_bw_t *bw, uint8_t class_id,
                              const uint8_t bits[17], const uint8_t *vals, int nvals) {
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xC4);
    dv_jpeg_raw_u16(bw, (uint16_t)(2 + 1 + 16 + nvals));
    dv_jpeg_raw_u8(bw, class_id);
    for (int i = 1; i <= 16; ++i) {
        dv_jpeg_raw_u8(bw, bits[i]);
    }
    for (int i = 0; i < nvals; ++i) {
        dv_jpeg_raw_u8(bw, vals[i]);
    }
}

/* Encodes packed RGB888 as a baseline 4:2:0 JFIF JPEG into dst.
 * Returns false on invalid input, buffer overflow, or cooperative abort. */
static bool dv_jpeg_encode_rgb(const uint8_t *rgb, int w, int h, int quality,
                               uint8_t *dst, size_t dst_cap, size_t *out_len,
                               dv_jpeg_abort_fn abort_fn, void *abort_ctx) {
    if (!rgb || !dst || !out_len || w <= 0 || h <= 0) {
        return false;
    }
    *out_len = 0;

    int qt_luma[64];
    int qt_chroma[64];
    dv_jpeg_build_qtables(quality, qt_luma, qt_chroma);

    dv_jpeg_huff_t dc_luma, ac_luma, dc_chroma, ac_chroma;
    dv_jpeg_build_huff(&dc_luma, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_build_huff(&ac_luma, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);
    dv_jpeg_build_huff(&dc_chroma, dv_jpeg_dc_chroma_bits, dv_jpeg_dc_chroma_vals, 12);
    dv_jpeg_build_huff(&ac_chroma, dv_jpeg_ac_chroma_bits, dv_jpeg_ac_chroma_vals, 162);

    dv_jpeg_bw_t bw;
    memset(&bw, 0, sizeof(bw));
    bw.buf = dst;
    bw.cap = dst_cap;

    /* SOI + JFIF APP0. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD8);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xE0);
    dv_jpeg_raw_u16(&bw, 16);
    dv_jpeg_raw_u8(&bw, 'J');
    dv_jpeg_raw_u8(&bw, 'F');
    dv_jpeg_raw_u8(&bw, 'I');
    dv_jpeg_raw_u8(&bw, 'F');
    dv_jpeg_raw_u8(&bw, 0x00);
    dv_jpeg_raw_u8(&bw, 1); /* major */
    dv_jpeg_raw_u8(&bw, 1); /* minor */
    dv_jpeg_raw_u8(&bw, 0); /* density units */
    dv_jpeg_raw_u16(&bw, 1);
    dv_jpeg_raw_u16(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u8(&bw, 0);

    /* DQT: luminance table 0, chrominance table 1. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xDB);
    dv_jpeg_raw_u16(&bw, 2 + 65 + 65);
    dv_jpeg_raw_u8(&bw, 0x00);
    for (int i = 0; i < 64; ++i) {
        dv_jpeg_raw_u8(&bw, (uint8_t)qt_luma[dv_jpeg_zigzag[i]]);
    }
    dv_jpeg_raw_u8(&bw, 0x01);
    for (int i = 0; i < 64; ++i) {
        dv_jpeg_raw_u8(&bw, (uint8_t)qt_chroma[dv_jpeg_zigzag[i]]);
    }

    /* SOF0: 8-bit, 3 components, Y 2x2, Cb/Cr 1x1 (4:2:0). */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xC0);
    dv_jpeg_raw_u16(&bw, 17);
    dv_jpeg_raw_u8(&bw, 8);
    dv_jpeg_raw_u16(&bw, (uint16_t)h);
    dv_jpeg_raw_u16(&bw, (uint16_t)w);
    dv_jpeg_raw_u8(&bw, 3);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0x22);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u8(&bw, 2);
    dv_jpeg_raw_u8(&bw, 0x11);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 3);
    dv_jpeg_raw_u8(&bw, 0x11);
    dv_jpeg_raw_u8(&bw, 1);

    /* DHT: standard Annex-K tables. */
    dv_jpeg_write_dht(&bw, 0x00, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_write_dht(&bw, 0x10, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);
    dv_jpeg_write_dht(&bw, 0x01, dv_jpeg_dc_chroma_bits, dv_jpeg_dc_chroma_vals, 12);
    dv_jpeg_write_dht(&bw, 0x11, dv_jpeg_ac_chroma_bits, dv_jpeg_ac_chroma_vals, 162);

    /* SOS. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xDA);
    dv_jpeg_raw_u16(&bw, 12);
    dv_jpeg_raw_u8(&bw, 3);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0x00);
    dv_jpeg_raw_u8(&bw, 2);
    dv_jpeg_raw_u8(&bw, 0x11);
    dv_jpeg_raw_u8(&bw, 3);
    dv_jpeg_raw_u8(&bw, 0x11);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u8(&bw, 63);
    dv_jpeg_raw_u8(&bw, 0);

    if (bw.overflow) {
        return false;
    }

    int prev_dc[3] = {0, 0, 0};
    int mcu_w = (w + 15) / 16;
    int mcu_h = (h + 15) / 16;
    int16_t yblk[4][64];
    int16_t cbblk[64];
    int16_t crblk[64];

    for (int my = 0; my < mcu_h; ++my) {
        if (abort_fn && (my & 3) == 0 && abort_fn(abort_ctx)) {
            return false;
        }
        for (int mx = 0; mx < mcu_w; ++mx) {
            memset(cbblk, 0, sizeof(cbblk));
            memset(crblk, 0, sizeof(crblk));

            for (int yy = 0; yy < 16; ++yy) {
                int sy = my * 16 + yy;
                if (sy >= h) {
                    sy = h - 1;
                }
                const uint8_t *row = rgb + (size_t)sy * (size_t)w * 3u;
                for (int xx = 0; xx < 16; ++xx) {
                    int sx = mx * 16 + xx;
                    if (sx >= w) {
                        sx = w - 1;
                    }
                    const uint8_t *px = row + (size_t)sx * 3u;
                    int r = px[0];
                    int g = px[1];
                    int b = px[2];
                    int yv = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
                    int cbv = (-11059 * r - 21709 * g + 32768 * b + 8421376) >> 16;
                    int crv = (32768 * r - 27439 * g - 5329 * b + 8421376) >> 16;
                    if (yv < 0) yv = 0; else if (yv > 255) yv = 255;
                    if (cbv < 0) cbv = 0; else if (cbv > 255) cbv = 255;
                    if (crv < 0) crv = 0; else if (crv > 255) crv = 255;

                    int bi = ((yy >> 3) << 1) | (xx >> 3);
                    int bo = (yy & 7) * 8 + (xx & 7);
                    yblk[bi][bo] = (int16_t)(yv - 128);
                    int ci = (yy >> 1) * 8 + (xx >> 1);
                    cbblk[ci] = (int16_t)(cbblk[ci] + cbv);
                    crblk[ci] = (int16_t)(crblk[ci] + crv);
                }
            }
            for (int i = 0; i < 64; ++i) {
                /* 2x2 chroma average, then level-shift to signed samples. */
                cbblk[i] = (int16_t)(((cbblk[i] + 2) >> 2) - 128);
                crblk[i] = (int16_t)(((crblk[i] + 2) >> 2) - 128);
            }

            for (int bi = 0; bi < 4; ++bi) {
                dv_fdct_8x8(yblk[bi]);
                dv_jpeg_encode_block(&bw, &dc_luma, &ac_luma, yblk[bi], qt_luma, &prev_dc[0]);
            }
            dv_fdct_8x8(cbblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, cbblk, qt_chroma, &prev_dc[1]);
            dv_fdct_8x8(crblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, crblk, qt_chroma, &prev_dc[2]);

            if (bw.overflow) {
                return false;
            }
        }
    }

    dv_jpeg_flush_bits(&bw);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD9); /* EOI */
    if (bw.overflow) {
        return false;
    }
    *out_len = bw.len;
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
        bool hdr_conn_ka = false;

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
        } else if ((is_get || is_head) &&
                   (strcmp(raw_path, "/") == 0 || strcmp(raw_path, "/index.html") == 0)) {
            size_t ui_len = strlen(DV_THIN_UI_HTML);
            send_rc = dv_send_response(srv, cfd,200, "OK", "text/html; charset=utf-8", NULL,
                                       is_head ? NULL : DV_THIN_UI_HTML,
                                       is_head ? 0 : ui_len, ui_len, use_ka);
        } else if ((is_get || is_head) && strcmp(raw_path, "/api/health") == 0) {
            const char *body = "{\"ok\":true,\"service\":\"dualvisiond\"}";
            size_t blen = strlen(body);
            send_rc = dv_send_response(srv, cfd,200, "OK", "application/json", NULL,
                                       is_head ? NULL : body,
                                       is_head ? 0 : blen, blen, use_ka);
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
            if (!dv_parse_target_id_json(body, &tid)) {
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
    if (!srv || !srv->mu) {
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
        srv->enc_stop = true;
        pthread_cond_broadcast(&srv->preview_cv);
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
    }
    if (srv->preview_cv_init) {
        pthread_cond_destroy(&srv->preview_cv);
        srv->preview_cv_init = false;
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
