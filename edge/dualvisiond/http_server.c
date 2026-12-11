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
#include <time.h>
#include <unistd.h>

#define DV_HTTP_PREVIEW_TTL_US UINT64_C(2000000)
#define DV_HTTP_MAX_REQ_BYTES  (64u * 1024u)
#define DV_HTTP_BACKLOG        32
#define DV_HTTP_WORKERS        4
#define DV_HTTP_QUEUE_CAP      32
#define DV_HTTP_IO_TIMEOUT_MS  2000
#define DV_HTTP_SNDBUF_BYTES   (512 * 1024)

typedef struct dv_preview_slot {
    uint8_t *rgb;
    size_t cap;
    int width;
    int height;
    uint64_t seq;
    bool valid;
} dv_preview_slot_t;

struct dv_http_server {
    dv_http_cfg_t cfg;
    int listen_fd;
    int bound_port;
    int wake_pipe[2];
    pthread_t thread;
    bool thread_started;
    pthread_t workers[DV_HTTP_WORKERS];
    int workers_started;
    pthread_mutex_t *mu;
    pthread_cond_t queue_cv;
    bool queue_cv_init;
    int q_fds[DV_HTTP_QUEUE_CAP];
    int q_head;
    int q_tail;
    int q_count;
    bool stop;
    dv_status_snapshot_t snapshot;
    uint64_t last_preview_req_us;
    dv_preview_slot_t preview[2];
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

static bool dv_sb_reserve(dv_sb_t *sb, size_t extra) {
    if (sb->oom) {
        return false;
    }
    if (sb->len + extra + 1u <= sb->cap) {
        return true;
    }
    size_t next_cap = sb->cap ? sb->cap * 2u : 4096u;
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

/* Encodes packed RGB888 into a standard bottom-up 24-bit uncompressed BMP. */
static uint8_t *dv_encode_rgb_to_bmp(const uint8_t *rgb, int w, int h, size_t *out_len) {
    if (!rgb || w <= 0 || h <= 0 || !out_len) {
        return NULL;
    }
    size_t row_bytes = (((size_t)w * 3u + 3u) / 4u) * 4u;
    size_t img_bytes = row_bytes * (size_t)h;
    size_t total_bytes = 54u + img_bytes;

    uint8_t *bmp = (uint8_t *)malloc(total_bytes);
    if (!bmp) {
        return NULL;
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

    size_t pad = row_bytes - (size_t)w * 3u;
    for (int y = 0; y < h; ++y) {
        const uint8_t *src = rgb + (size_t)(h - 1 - y) * (size_t)w * 3u;
        uint8_t *dst = bmp + 54u + (size_t)y * row_bytes;
        for (int x = 0; x < w; ++x) {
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
    return bmp;
}

static int dv_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    uint64_t deadline_us = dv_http_now_us() + (uint64_t)DV_HTTP_IO_TIMEOUT_MS * UINT64_C(1000);
    while (off < len) {
        ssize_t n = send(fd, p + off, len - off, flags);
        if (n > 0) {
            off += (size_t)n;
            continue;
        }
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            uint64_t now_us = dv_http_now_us();
            if (now_us >= deadline_us) {
                return -1;
            }
            int rem_ms = (int)((deadline_us - now_us + UINT64_C(999)) / UINT64_C(1000));
            if (rem_ms < 1) {
                rem_ms = 1;
            }
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            pfd.revents = 0;
            int pr = poll(&pfd, 1, rem_ms);
            if (pr < 0 && errno == EINTR) {
                continue;
            }
            if (pr > 0 && (pfd.revents & POLLOUT)) {
                continue;
            }
        }
        return -1;
    }
    return 0;
}

static void dv_send_response(int fd, int status, const char *reason,
                             const char *content_type, const char *extra_hdr,
                             const void *body, size_t body_len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Cache-Control: no-store\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "%s"
                     "Connection: close\r\n\r\n",
                     status, reason, content_type, body_len,
                     extra_hdr ? extra_hdr : "");
    if (n <= 0 || (size_t)n >= sizeof(hdr)) {
        return;
    }
    if (dv_send_all(fd, hdr, (size_t)n) == 0 && body && body_len > 0) {
        (void)dv_send_all(fd, body, body_len);
    }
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

static void dv_handle_client(dv_http_server_t *srv, int cfd) {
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

    char *req = (char *)malloc(DV_HTTP_MAX_REQ_BYTES + 1u);
    if (!req) {
        return;
    }

    size_t got = 0;
    const char *hdr_end = NULL;
    size_t content_len = 0;
    size_t hdr_len = 0;
    uint64_t recv_deadline_us = dv_http_now_us() + (uint64_t)DV_HTTP_IO_TIMEOUT_MS * UINT64_C(1000);

    while (got < DV_HTTP_MAX_REQ_BYTES) {
        uint64_t now_us = dv_http_now_us();
        if (now_us >= recv_deadline_us) {
            break;
        }
        int rem_ms = (int)((recv_deadline_us - now_us + UINT64_C(999)) / UINT64_C(1000));
        int wait_ms = rem_ms < 200 ? rem_ms : 200;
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
            break;
        }
        if (pr == 0) {
            pthread_mutex_lock(srv->mu);
            bool stopping = srv->stop;
            pthread_mutex_unlock(srv->mu);
            if (stopping) {
                break;
            }
            continue;
        }
        ssize_t n = recv(cfd, req + got, DV_HTTP_MAX_REQ_BYTES - got, 0);
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
                continue;
            }
            break;
        }
        got += (size_t)n;
        req[got] = '\0';

        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                hdr_len = (size_t)(hdr_end - req) + 4u;
                const char *line = req;
                while (line < hdr_end) {
                    const char *eol = strstr(line, "\r\n");
                    if (!eol || eol > hdr_end) {
                        break;
                    }
                    if (dv_ci_prefix(line, "content-length:")) {
                        const char *v = line + strlen("content-length:");
                        while (*v == ' ' || *v == '\t') {
                            ++v;
                        }
                        long cl = strtol(v, NULL, 10);
                        if (cl > 0) {
                            content_len = (size_t)cl;
                        }
                    }
                    line = eol + 2;
                }
                if (hdr_len + content_len > DV_HTTP_MAX_REQ_BYTES) {
                    const char *err = "{\"ok\":false,\"error\":\"payload too large\"}";
                    dv_send_response(cfd, 413, "Payload Too Large", "application/json",
                                     NULL, err, strlen(err));
                    free(req);
                    return;
                }
            }
        }
        if (hdr_end && got >= hdr_len + content_len) {
            break;
        }
    }

    if (!hdr_end) {
        free(req);
        return;
    }

    char method[16];
    char raw_path[256];
    method[0] = '\0';
    raw_path[0] = '\0';
    if (sscanf(req, "%15s %255s", method, raw_path) != 2) {
        const char *err = "{\"ok\":false,\"error\":\"bad request\"}";
        dv_send_response(cfd, 400, "Bad Request", "application/json", NULL, err, strlen(err));
        free(req);
        return;
    }

    char *qmark = strchr(raw_path, '?');
    if (qmark) {
        *qmark = '\0';
    }

    if (strcmp(method, "OPTIONS") == 0) {
        dv_send_response(cfd, 204, "No Content", "text/plain",
                         "Access-Control-Allow-Methods: GET, HEAD, POST, OPTIONS\r\n"
                         "Access-Control-Allow-Headers: Content-Type\r\n",
                         NULL, 0);
        free(req);
        return;
    }

    bool is_head = (strcmp(method, "HEAD") == 0);
    if ((strcmp(method, "GET") == 0 || is_head) &&
        (strcmp(raw_path, "/") == 0 || strcmp(raw_path, "/index.html") == 0)) {
        dv_send_response(cfd, 200, "OK", "text/html; charset=utf-8", NULL,
                         is_head ? NULL : DV_THIN_UI_HTML, strlen(DV_THIN_UI_HTML));
        free(req);
        return;
    }

    if ((strcmp(method, "GET") == 0 || is_head) && strcmp(raw_path, "/api/health") == 0) {
        const char *body = "{\"ok\":true,\"service\":\"dualvisiond\"}";
        dv_send_response(cfd, 200, "OK", "application/json", NULL,
                         is_head ? NULL : body, strlen(body));
        free(req);
        return;
    }

    if (strcmp(method, "GET") == 0 && strcmp(raw_path, "/api/status") == 0) {
        dv_status_snapshot_t snap;
        pthread_mutex_lock(srv->mu);
        snap = srv->snapshot;
        pthread_mutex_unlock(srv->mu);

        dv_sb_t sb;
        memset(&sb, 0, sizeof(sb));
        dv_format_status_json(&snap, &sb);
        if (sb.oom || !sb.data) {
            const char *err = "{\"ok\":false,\"error\":\"oom\"}";
            dv_send_response(cfd, 500, "Internal Server Error", "application/json",
                             NULL, err, strlen(err));
        } else {
            dv_send_response(cfd, 200, "OK", "application/json", NULL, sb.data, sb.len);
        }
        free(sb.data);
        free(req);
        return;
    }

    if (strcmp(method, "POST") == 0 && strcmp(raw_path, "/api/target") == 0) {
        const char *body = req + hdr_len;
        int tid = -1;
        if (!dv_parse_target_id_json(body, &tid)) {
            const char *err = "{\"ok\":false,\"error\":\"invalid target_id (expected 0..9)\"}";
            dv_send_response(cfd, 400, "Bad Request", "application/json", NULL, err, strlen(err));
            free(req);
            return;
        }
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
        dv_send_response(cfd, 200, "OK", "application/json", NULL, resp, (size_t)rn);
        free(req);
        return;
    }

    if (strcmp(method, "GET") == 0 &&
        (strcmp(raw_path, "/api/preview/cam0") == 0 ||
         strcmp(raw_path, "/api/preview/cam1") == 0)) {
        int cam_idx = (raw_path[strlen(raw_path) - 1] == '1') ? 1 : 0;
        uint8_t *rgb_copy = NULL;
        int w = 0, h = 0;
        uint64_t seq = 0;
        bool has_frame = false;

        pthread_mutex_lock(srv->mu);
        uint64_t req_now_us = dv_http_now_us();
        if (req_now_us > srv->last_preview_req_us) {
            srv->last_preview_req_us = req_now_us;
        }
        dv_preview_slot_t *slot = &srv->preview[cam_idx];
        if (slot->valid && slot->rgb && slot->width > 0 && slot->height > 0) {
            size_t nbytes = (size_t)slot->width * (size_t)slot->height * 3u;
            rgb_copy = (uint8_t *)malloc(nbytes);
            if (rgb_copy) {
                memcpy(rgb_copy, slot->rgb, nbytes);
                w = slot->width;
                h = slot->height;
                seq = slot->seq;
                has_frame = true;
            }
        }
        pthread_mutex_unlock(srv->mu);

        if (!has_frame || !rgb_copy) {
            free(rgb_copy);
            const char *err = "{\"ok\":false,\"error\":\"no preview frame published yet\"}";
            dv_send_response(cfd, 503, "Service Unavailable", "application/json",
                             NULL, err, strlen(err));
            free(req);
            return;
        }

        size_t bmp_len = 0;
        uint8_t *bmp = dv_encode_rgb_to_bmp(rgb_copy, w, h, &bmp_len);
        free(rgb_copy);
        if (!bmp) {
            const char *err = "{\"ok\":false,\"error\":\"bmp encode failed\"}";
            dv_send_response(cfd, 500, "Internal Server Error", "application/json",
                             NULL, err, strlen(err));
            free(req);
            return;
        }

        char extra[64];
        snprintf(extra, sizeof(extra), "X-Frame-Seq: %" PRIu64 "\r\n", seq);
        dv_send_response(cfd, 200, "OK", "image/bmp", extra, bmp, bmp_len);
        free(bmp);
        free(req);
        return;
    }

    const char *not_found = "{\"ok\":false,\"error\":\"not found\"}";
    dv_send_response(cfd, 404, "Not Found", "application/json",
                     NULL, not_found, strlen(not_found));
    free(req);
}

static void *dv_http_worker_main(void *arg) {
    dv_http_server_t *srv = (dv_http_server_t *)arg;
    for (;;) {
        pthread_mutex_lock(srv->mu);
        while (!srv->stop && srv->q_count == 0) {
            pthread_cond_wait(&srv->queue_cv, srv->mu);
        }
        if (srv->stop || srv->q_count == 0) {
            pthread_mutex_unlock(srv->mu);
            break;
        }
        int cfd = srv->q_fds[srv->q_head];
        srv->q_head = (srv->q_head + 1) % DV_HTTP_QUEUE_CAP;
        srv->q_count--;
        pthread_mutex_unlock(srv->mu);

        dv_handle_client(srv, cfd);
        close(cfd);
    }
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

        pthread_mutex_lock(srv->mu);
        bool should_stop = srv->stop;
        pthread_mutex_unlock(srv->mu);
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
                pthread_mutex_lock(srv->mu);
                if (!srv->stop && srv->q_count < DV_HTTP_QUEUE_CAP) {
                    srv->q_fds[srv->q_tail] = cfd;
                    srv->q_tail = (srv->q_tail + 1) % DV_HTTP_QUEUE_CAP;
                    srv->q_count++;
                    pthread_cond_signal(&srv->queue_cv);
                    pthread_mutex_unlock(srv->mu);
                } else {
                    pthread_mutex_unlock(srv->mu);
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
    if (pthread_cond_init(&srv->queue_cv, NULL) != 0) {
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        free(srv);
        return NULL;
    }
    srv->queue_cv_init = true;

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
    if (!srv || !srv->mu || !rgb || (cam_idx != 0 && cam_idx != 1)) {
        return;
    }
    if (width <= 0 || height <= 0 ||
        width > (int)DV_PREVIEW_MAX_W || height > (int)DV_PREVIEW_MAX_H) {
        return;
    }
    size_t nbytes = (size_t)width * (size_t)height * 3u;

    pthread_mutex_lock(srv->mu);
    dv_preview_slot_t *slot = &srv->preview[cam_idx];
    if (slot->cap < nbytes) {
        uint8_t *buf = (uint8_t *)realloc(slot->rgb, nbytes);
        if (!buf) {
            pthread_mutex_unlock(srv->mu);
            return;
        }
        slot->rgb = buf;
        slot->cap = nbytes;
    }
    memcpy(slot->rgb, rgb, nbytes);
    slot->width = width;
    slot->height = height;
    slot->seq = seq;
    slot->valid = true;
    pthread_mutex_unlock(srv->mu);
}

void dv_http_stop(dv_http_server_t *srv) {
    if (!srv) {
        return;
    }
    if (srv->mu) {
        pthread_mutex_lock(srv->mu);
        srv->stop = true;
        if (srv->queue_cv_init) {
            pthread_cond_broadcast(&srv->queue_cv);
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
    if (srv->mu && srv->queue_cv_init) {
        pthread_mutex_lock(srv->mu);
        pthread_cond_broadcast(&srv->queue_cv);
        pthread_mutex_unlock(srv->mu);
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
    free(srv->preview[0].rgb);
    free(srv->preview[1].rgb);
    if (srv->queue_cv_init) {
        pthread_cond_destroy(&srv->queue_cv);
        srv->queue_cv_init = false;
    }
    if (srv->mu) {
        pthread_mutex_destroy(srv->mu);
        free(srv->mu);
        srv->mu = NULL;
    }
    free(srv);
}
