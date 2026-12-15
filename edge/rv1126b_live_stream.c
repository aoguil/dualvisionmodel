#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <time.h>

#include "dv_jpeg.h"

#define NUM_BUFS 3
/* DVL5 carries two baseline 4:2:0 color JPEGs; 256 KiB per view is far above q75 size. */
#define DV_JPEG_CAP (256u * 1024u)
#define DV_JPEG_QUALITY 75
#define MAGIC0 'D'
#define MAGIC1 'V'
#define MAGIC2 'L'
/* Empirically verified upright on RV1126B XIAOYU 50IPC V10 (fov_verify vs hw_check_ssh):
 * both cam0_sc530ai and cam1_gc2093 require post-demosaic 180-deg flip to match upright orientation. */
#define CAM0_DEFAULT_FLIP 1
#define CAM1_DEFAULT_FLIP 1

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

typedef struct cam_dev {
    int fd;
    int width;
    int height;
    int stride;
    int is_bg10; /* 0=RG10, 1=BG10, 2=GB10, 3=GR10 */
    int flip_180;
    int scale;
    int out_w;
    int out_h;
    void *bufs[NUM_BUFS];
    size_t buf_lens[NUM_BUFS];
    const uint8_t *latest_raw; /* borrowed from DQBUF until cam_release */
    uint32_t held_index;
    unsigned dq, bad, gap, sync_drop;
    uint32_t last_dq_seq;
    size_t raw_size;
    uint64_t latest_ts_us;
    uint32_t latest_seq;
    int has_frame;
} cam_dev_t;

static int xioctl(int fd, unsigned long req, void *arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR && !g_stop);
    return r;
}

static int fourcc_to_bayer_phase(uint32_t pixfmt) {
    if (pixfmt == v4l2_fourcc('R', 'G', '1', '0')) return 0;
    if (pixfmt == v4l2_fourcc('B', 'G', '1', '0')) return 1;
    if (pixfmt == v4l2_fourcc('G', 'B', '1', '0')) return 2;
    if (pixfmt == v4l2_fourcc('G', 'R', '1', '0')) return 3;
    return -1;
}

static uint32_t bayer_phase_to_fourcc(int phase) {
    switch (phase) {
        case 1: return v4l2_fourcc('B', 'G', '1', '0');
        case 2: return v4l2_fourcc('G', 'B', '1', '0');
        case 3: return v4l2_fourcc('G', 'R', '1', '0');
        default: return v4l2_fourcc('R', 'G', '1', '0');
    }
}

static int cam_open(cam_dev_t *c, const char *dev_path, int w, int h, int stride, int default_phase, int flip_180, int scale) {
    memset(c, 0, sizeof(*c));
    c->fd = open(dev_path, O_RDWR | O_NONBLOCK);
    if (c->fd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    int phase = default_phase;
    struct v4l2_format gfmt;
    memset(&gfmt, 0, sizeof(gfmt));
    gfmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (xioctl(c->fd, VIDIOC_G_FMT, &gfmt) == 0) {
        int probed_phase = fourcc_to_bayer_phase(gfmt.fmt.pix_mp.pixelformat);
        if (gfmt.fmt.pix_mp.width >= 320 && gfmt.fmt.pix_mp.width <= 8192 &&
            (gfmt.fmt.pix_mp.width % 4) == 0 &&
            gfmt.fmt.pix_mp.height >= 240 && gfmt.fmt.pix_mp.height <= 6144 &&
            probed_phase >= 0) {
            w = (int)gfmt.fmt.pix_mp.width;
            h = (int)gfmt.fmt.pix_mp.height;
            phase = probed_phase;
            int min_bpl = (w * 5) / 4;
            int bpl = (int)gfmt.fmt.pix_mp.plane_fmt[0].bytesperline;
            stride = (bpl >= min_bpl) ? bpl : ((min_bpl + 255) & ~255);
        }
    }

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = (uint32_t)w;
    fmt.fmt.pix_mp.height = (uint32_t)h;
    fmt.fmt.pix_mp.pixelformat = bayer_phase_to_fourcc(phase);
    fmt.fmt.pix_mp.num_planes = 1;
    if (xioctl(c->fd, VIDIOC_S_FMT, &fmt) < 0) {
        fprintf(stderr, "VIDIOC_S_FMT(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }
    if (fmt.fmt.pix_mp.width < 320 || fmt.fmt.pix_mp.width > 8192 ||
        fmt.fmt.pix_mp.height < 240 || fmt.fmt.pix_mp.height > 6144 || fmt.fmt.pix_mp.width % 4) {
        fprintf(stderr, "Unsupported capture dimensions on %s\n", dev_path);
        return -1;
    }
    {
        w = (int)fmt.fmt.pix_mp.width;
        h = (int)fmt.fmt.pix_mp.height;
        int min_bpl = (w * 5) / 4;
        int bpl = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
        if (bpl >= min_bpl) stride = bpl;
        int confirmed_phase = fourcc_to_bayer_phase(fmt.fmt.pix_mp.pixelformat);
        if (confirmed_phase >= 0) phase = confirmed_phase;
    }

    if (stride < w * 5 / 4 || stride > 65536) return -1;
    c->width = w;
    c->height = h;
    c->stride = stride;
    c->is_bg10 = phase;
    c->flip_180 = flip_180;
    c->scale = scale;
    c->out_w = (w / scale) & ~1;
    c->out_h = (h / scale) & ~1;
    c->raw_size = (size_t)h * (size_t)stride;


    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = NUM_BUFS;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(c->fd, VIDIOC_REQBUFS, &req) < 0 || (req.count < 2 || req.count > NUM_BUFS)) {
        fprintf(stderr, "VIDIOC_REQBUFS(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    for (uint32_t i = 0; i < req.count; ++i) {
        struct v4l2_plane plane;
        struct v4l2_buffer buf;
        memset(&plane, 0, sizeof(plane));
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        buf.m.planes = &plane;
        buf.length = 1;
        if (xioctl(c->fd, VIDIOC_QUERYBUF, &buf) < 0) return -1;
        c->buf_lens[i] = plane.length;
        c->bufs[i] = mmap(NULL, plane.length, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd, plane.m.mem_offset);
        if (c->bufs[i] == MAP_FAILED) return -1;
        if (xioctl(c->fd, VIDIOC_QBUF, &buf) < 0) return -1;
    }


    return 0;
}

static void cam_close(cam_dev_t *c) {
    if (c->fd >= 0) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        xioctl(c->fd, VIDIOC_STREAMOFF, &type);
        for (int i = 0; i < NUM_BUFS; ++i) {
            if (c->bufs[i] && c->bufs[i] != MAP_FAILED) munmap(c->bufs[i], c->buf_lens[i]);
        }
        close(c->fd);
        c->fd = -1;
    }

    c->latest_raw = NULL;
}

static int cam_release(cam_dev_t *c) {
    struct v4l2_plane plane = {.length = (uint32_t)c->buf_lens[c->held_index]};
    struct v4l2_buffer buf = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE,
                              .memory = V4L2_MEMORY_MMAP, .index = c->held_index, .length = 1};
    buf.m.planes = &plane;
    c->has_frame = 0;
    c->latest_raw = NULL;
    return xioctl(c->fd, VIDIOC_QBUF, &buf);
}

static int cam_grab(cam_dev_t *c) {
    struct v4l2_plane plane;
    struct v4l2_buffer buf;
    memset(&plane, 0, sizeof(plane));
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.m.planes = &plane;
    buf.length = 1;
    if (xioctl(c->fd, VIDIOC_DQBUF, &buf) < 0) {
        if (errno == EAGAIN) return 0;
        return -1;
    }
    if (buf.index >= NUM_BUFS) return -1;
    uint32_t diff = buf.sequence - c->last_dq_seq;
    /* Unsigned wrap from UINT32_MAX to zero is a forward step. Do not
       advance the sequence watermark for duplicates or backwards frames. */
    int forward = !c->dq || (diff && diff < UINT32_C(0x80000000));
    if (forward) {
        if (c->dq && diff > 1) c->gap += diff - 1;
        c->last_dq_seq = buf.sequence;
    }
    ++c->dq;
    uint64_t ts = (uint64_t)buf.timestamp.tv_sec * UINT64_C(1000000) + (uint64_t)buf.timestamp.tv_usec;
    if (forward && ts > c->latest_ts_us && !(buf.flags & V4L2_BUF_FLAG_ERROR) && plane.data_offset <= plane.bytesused &&
        plane.bytesused <= c->buf_lens[buf.index] &&
        plane.bytesused - plane.data_offset >= c->raw_size) {
        c->held_index = buf.index;
        c->latest_raw = (const uint8_t *)c->bufs[buf.index] + plane.data_offset;
        c->latest_ts_us = ts;
        c->latest_seq = buf.sequence;
        c->has_frame = 1;
        return 1;
    }
    ++c->bad;
    return xioctl(c->fd, VIDIOC_QBUF, &buf);
}

/* Two adjacent pixels start on bit 0 or bit 20 of a packed LE40 group. */
static unsigned bayer_pair(const uint8_t *row, int sx) {
    const uint8_t *g = row + (size_t)(sx >> 2) * 5;
    if (sx & 2)
        return ((unsigned)g[2] >> 4) | ((unsigned)g[3] << 4) | ((unsigned)g[4] << 12);
    return (unsigned)g[0] | ((unsigned)g[1] << 8) | (((unsigned)g[2] & 15) << 16);
}

static void bayer_rgb(const cam_dev_t *c, const uint8_t *r0, const uint8_t *r1,
                      int sx, unsigned rgb[3]) {
    unsigned top = bayer_pair(r0, sx), bottom = bayer_pair(r1, sx);
    unsigned p00 = top & 1023, p01 = top >> 10;
    unsigned p10 = bottom & 1023, p11 = bottom >> 10;
    switch (c->is_bg10) {
        case 1: /* BG10: B G / G R */
            rgb[0] = p11;
            rgb[1] = (p01 + p10) >> 1;
            rgb[2] = p00;
            break;
        case 2: /* GB10: G B / R G */
            rgb[0] = p10;
            rgb[1] = (p00 + p11) >> 1;
            rgb[2] = p01;
            break;
        case 3: /* GR10: G R / B G */
            rgb[0] = p01;
            rgb[1] = (p00 + p11) >> 1;
            rgb[2] = p10;
            break;
        default: /* RG10: R G / G B */
            rgb[0] = p00;
            rgb[1] = (p01 + p10) >> 1;
            rgb[2] = p11;
            break;
    }
}

/* Fast 4x4 LE40 Bayer -> I420 (YUV420p) downsample: 50% smaller than RGB24 */
static void downsample_raw10(const cam_dev_t *c, uint8_t *out, int y_only) {
    const int ow = c->out_w;
    const int oh = c->out_h;
    const int stride = c->stride;
    const int step = c->scale;
    const int bl = 64;

    unsigned sums[3] = {0}, samples = 0, peak = 128;
    for (int oy = 0; oy < oh; oy += 8) {
        const uint8_t *r0 = c->latest_raw + (size_t)(oy * step) * (size_t)stride;
        for (int ox = 0; ox < ow; ox += 7) {
            unsigned rgb[3];
            bayer_rgb(c, r0, r0 + stride, ox * step, rgb);
            for (int ch = 0; ch < 3; ++ch) {
                if (rgb[ch] > peak) peak = rgb[ch];
                if (rgb[ch] > bl) sums[ch] += rgb[ch] - bl;
            }
            ++samples;
        }
    }
    double gain = fmin(5.5, fmax(1.0, 900.0 / (peak - bl)));
    double mean = (sums[0] + sums[1] + sums[2]) / 3.0;
    uint8_t lut[3][1024];
    for (int ch = 0; ch < 3; ++ch) {
        double balance = fmin(2.0, fmax(0.5, (mean + samples) / (sums[ch] + samples)));
        for (int i = 0; i < 1024; ++i) {
            double v = fmin(1.0, fmax(0.0, (i - bl) * gain * balance / 959.0));
            lut[ch][i] = (uint8_t)(pow(v, 1.0 / 2.2) * 255.0 + 0.5);
        }
    }

    uint8_t *u_plane = y_only ? out : out + (size_t)ow * (size_t)oh;
    uint8_t *v_plane = y_only ? out : u_plane + ((size_t)(ow / 2) * (size_t)(oh / 2));

    for (int oy = 0; oy < oh; ++oy) {
        int sy = oy * step;
        const uint8_t *r0 = c->latest_raw + (size_t)sy * (size_t)stride;
        const uint8_t *r1 = r0 + (size_t)stride;
        int dst_y = c->flip_180 ? (oh - 1 - oy) : oy;
        uint8_t *y_row = out + (size_t)dst_y * (size_t)ow;
        int do_uv = !y_only && (oy & 1) == 0;

        for (int ox = 0; ox < ow; ++ox) {
            unsigned rgb[3];
            bayer_rgb(c, r0, r1, ox * step, rgb);
            int R = lut[0][rgb[0]], G = lut[1][rgb[1]], B = lut[2][rgb[2]];
            int dst_x = c->flip_180 ? (ow - 1 - ox) : ox;
            int Y = (77 * R + 150 * G + 29 * B) >> 8;
            y_row[dst_x] = (uint8_t)(Y > 255 ? 255 : Y);
            if (do_uv && ((ox & 1) == 0)) {
                size_t uv_index = (size_t)(dst_y >> 1) * (size_t)(ow >> 1) + (dst_x >> 1);
                int U = ((-43 * R - 85 * G + 128 * B) >> 8) + 128;
                int V = ((128 * R - 107 * G - 21 * B) >> 8) + 128;
                u_plane[uv_index] = (uint8_t)(U < 0 ? 0 : (U > 255 ? 255 : U));
                v_plane[uv_index] = (uint8_t)(V < 0 ? 0 : (V > 255 ? 255 : V));
            }
        }
    }
}

static void downsample_raw10_to_i420(const cam_dev_t *c, uint8_t *out) {
    downsample_raw10(c, out, 0);
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < n) {
        if (g_stop) return -1;
        ssize_t w = write(fd, p + off, n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR && !g_stop) continue;
            if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                struct pollfd dst = {fd, POLLOUT, 0};
                int ready = poll(&dst, 1, 5000);
                if (ready > 0 && (dst.revents & POLLOUT)) continue;
                if (!ready) errno = ETIMEDOUT;
            }
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int resolve_flip(int setting, const char *subdev, int fallback) {
    if (setting >= 0) return setting;
    int fd = open(subdev, O_RDONLY);
    if (fd < 0) return fallback;
    struct v4l2_control h = {.id = V4L2_CID_HFLIP}, v = {.id = V4L2_CID_VFLIP};
    int rc = xioctl(fd, VIDIOC_G_CTRL, &h);
    int vr = xioctl(fd, VIDIOC_G_CTRL, &v);
    close(fd);
    if (rc < 0 || (vr == 0 && h.value != v.value)) return fallback;
    return !h.value;
}

static void put_le(uint8_t *out, uint64_t value, unsigned size) {
    for (unsigned i = 0; i < size; ++i)
        out[i] = (uint8_t)(value >> (8 * i));
}

static uint64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)ts.tv_nsec / 1000;
}

typedef struct jpeg_job {
    const uint8_t *i420;
    int w, h;
    uint8_t *dst;
    size_t cap;
    size_t len;
    bool ok;
} jpeg_job_t;

static void *jpeg_encode_job(void *arg) {
    jpeg_job_t *job = (jpeg_job_t *)arg;
    const size_t y_len = (size_t)job->w * (size_t)job->h;
    const size_t uv_len = (size_t)(job->w / 2) * (size_t)(job->h / 2);
    const uint8_t *y = job->i420;
    const uint8_t *u = y + y_len;
    const uint8_t *v = u + uv_len;
    job->ok = dv_jpeg_encode_i420(y, u, v, job->w, job->h, DV_JPEG_QUALITY,
                                  job->dst, job->cap, &job->len, NULL, NULL);
    return NULL;
}

static int capture(cam_dev_t *cam0, cam_dev_t *cam1, int out_fd, unsigned max_fps,
                   int extended, int y_only, int jpeg, unsigned burst, unsigned max_mib,
                   unsigned warmup) {
    const size_t header = jpeg ? 68 : (extended ? 60 : 28);
    size_t len0 = (size_t)cam0->out_w * cam0->out_h;
    size_t len1 = (size_t)cam1->out_w * cam1->out_h;
    if (!y_only) { len0 += len0 / 2; len1 += len1 / 2; }
    const size_t packet = jpeg ? header + 2 * DV_JPEG_CAP : header + len0 + len1;
    const size_t slots = burst ? burst : 1;
    if (jpeg && burst) {
        fprintf(stderr, "DVL5 JPEG mode does not support burst capture\n");
        return 4;
    }
    if (!packet || slots > ((size_t)max_mib << 20) / packet) {
        fprintf(stderr, "Capture exceeds %u MiB (%zu packets of %zu bytes)\n", max_mib, slots, packet);
        return 4;
    }
    uint8_t *storage = jpeg ? NULL : malloc(packet * slots);
    uint8_t *yuv0 = jpeg ? malloc(len0) : NULL;
    uint8_t *yuv1 = jpeg ? malloc(len1) : NULL;
    uint8_t *jpeg_out = jpeg ? malloc(packet) : NULL;
    if ((!jpeg && !storage) || (jpeg && (!yuv0 || !yuv1 || !jpeg_out))) {
        perror("capture buffer");
        free(storage); free(yuv0); free(yuv1); free(jpeg_out);
        return 4;
    }
    /* Prefault the bounded burst buffer before either sensor starts. */
    if (burst) for (size_t k = 0; k < packet * slots; k += 4096) ((volatile uint8_t *)storage)[k] = 0;
    int status = 0;
    unsigned paired = 0, throttled = 0, produced = 0, written = 0;
    unsigned warmup_rem = warmup, warmup_gap0 = 0, warmup_gap1 = 0;
    uint64_t first0 = 0, first1 = 0, last0 = 0, last1 = 0;
    const uint64_t period = UINT64_C(1000000) / max_fps;
    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    uint64_t start = monotonic_us();
    uint64_t progress = start;
    if (xioctl(cam0->fd, VIDIOC_STREAMON, &type) < 0 || xioctl(cam1->fd, VIDIOC_STREAMON, &type) < 0) {
        perror("VIDIOC_STREAMON"); status = 8;
    }
    while (!status && !g_stop && (!burst || produced < burst)) {
        uint64_t now = monotonic_us();
        if (burst && (now - progress > 3000000 || now - start > 3000000 + 2 * period * (burst + warmup_rem))) {
            fprintf(stderr, "Timed out collecting stereo burst\n"); status = 9; break;
        }
        /* FIFO matching: hold at most one mapped buffer per camera and drop
           only the older half of an out-of-window pair. During cold-start
           warmup before the slower sensor produces its first frame, keep
           draining the faster sensor so its V4L2 ring does not overflow. */
        int drain0 = warmup_rem && !cam1->dq;
        int drain1 = warmup_rem && !cam0->dq;
        struct pollfd fds[2] = {{(!cam0->has_frame || drain0) ? cam0->fd : -1, POLLIN, 0},
                                {(!cam1->has_frame || drain1) ? cam1->fd : -1, POLLIN, 0}};
        int ready = poll(fds, 2, 250);
        if (ready < 0 && errno == EINTR) continue;
        if (ready < 0 || ((fds[0].revents | fds[1].revents) & (POLLERR | POLLHUP | POLLNVAL))) {
            fprintf(stderr, "Camera poll failed\n"); status = 8; break;
        }
        if ((fds[0].revents & POLLIN) && cam0->has_frame && cam_release(cam0) < 0) {
            perror("Camera requeue"); status = 8; break;
        }
        if ((fds[1].revents & POLLIN) && cam1->has_frame && cam_release(cam1) < 0) {
            perror("Camera requeue"); status = 8; break;
        }
        if (((fds[0].revents & POLLIN) && cam_grab(cam0) < 0) ||
            ((fds[1].revents & POLLIN) && cam_grab(cam1) < 0)) {
            perror("Camera dequeue"); status = 8; break;
        }
        if (!cam0->has_frame || !cam1->has_frame) continue;
        const uint64_t t0 = cam0->latest_ts_us, t1 = cam1->latest_ts_us;
        const uint64_t dt = t0 > t1 ? t0 - t1 : t1 - t0;
        if (dt > 20000) {
            cam_dev_t *older = t0 < t1 ? cam0 : cam1;
            ++older->sync_drop;
            if (cam_release(older) < 0) { perror("Camera requeue"); status = 8; }
            continue;
        }
        if (warmup_rem) {
            if (cam_release(cam0) < 0 || cam_release(cam1) < 0) {
                perror("Camera requeue"); status = 8; break;
            }
            progress = monotonic_us();
            if (--warmup_rem == 0) {
                warmup_gap0 = cam0->gap;
                warmup_gap1 = cam1->gap;
                cam0->dq = cam1->dq = cam0->bad = cam1->bad = 0;
                cam0->gap = cam1->gap = cam0->sync_drop = cam1->sync_drop = 0;
                start = progress;
            }
            continue;
        }
        ++paired;
        if (produced && t0 - last0 < period - 4000) {
            ++throttled;
            if (cam_release(cam0) < 0 || cam_release(cam1) < 0) { perror("Camera requeue"); status = 8; }
            continue;
        }
        uint8_t *hdr = jpeg ? jpeg_out : storage + (burst ? packet * produced : 0);
        uint8_t *frame0 = jpeg ? yuv0 : hdr + header;
        uint8_t *frame1 = jpeg ? yuv1 : frame0 + len0;
        memcpy(hdr, jpeg ? "DVL5" : y_only ? "DVL4" : extended ? "DVL3" : "DVL2", 4);
        const uint32_t vals[] = {cam0->out_w, cam0->out_h, cam1->out_w, cam1->out_h, (uint32_t)dt, cam0->latest_seq};
        for (unsigned i = 0; i < 6; ++i) put_le(hdr + 4 + 4*i, vals[i], 4);
        if (extended || jpeg) {
            put_le(hdr + 28, t0, 8); put_le(hdr + 36, t1, 8);
            put_le(hdr + 44, cam0->width, 4); put_le(hdr + 48, cam0->height, 4);
            put_le(hdr + 52, cam1->width, 4); put_le(hdr + 56, cam1->height, 4);
        }
        if (y_only) downsample_raw10(cam0, frame0, 1);
        else downsample_raw10_to_i420(cam0, frame0);
        if (cam_release(cam0) < 0) { perror("Camera requeue"); status = 8; break; }
        if (y_only) downsample_raw10(cam1, frame1, 1);
        else downsample_raw10_to_i420(cam1, frame1);
        if (cam_release(cam1) < 0) { perror("Camera requeue"); status = 8; break; }
        size_t payload = packet;
        if (jpeg) {
            jpeg_job_t job0 = {frame0, cam0->out_w, cam0->out_h,
                               hdr + header, DV_JPEG_CAP, 0, false};
            jpeg_job_t job1 = {frame1, cam1->out_w, cam1->out_h,
                               hdr + header + DV_JPEG_CAP, DV_JPEG_CAP, 0, false};
            pthread_t thread;
            int spawned = pthread_create(&thread, NULL, jpeg_encode_job, &job0) == 0;
            jpeg_encode_job(&job1);
            if (spawned) pthread_join(thread, NULL);
            else jpeg_encode_job(&job0);
            if (!job0.ok || !job1.ok) {
                fprintf(stderr, "JPEG encode failed\n");
                status = 12;
                break;
            }
            put_le(hdr + 60, job0.len, 4);
            put_le(hdr + 64, job1.len, 4);
            /* The encoder slots are fixed-size; close the gap so the wire
               payload is exactly header + jpeg0 + jpeg1. */
            memmove(hdr + header + job0.len, hdr + header + DV_JPEG_CAP, job1.len);
            payload = header + job0.len + job1.len;
        }
        if (!produced) { first0 = t0; first1 = t1; }
        last0 = t0; last1 = t1;
        ++produced;
        progress = monotonic_us();
        if (!burst) {
            if (write_all(out_fd, hdr, payload) != 0) { perror("Stream write"); status = 10; break; }
            ++written;
        }
    }
    uint64_t elapsed = monotonic_us() - start;
    cam_close(cam0); cam_close(cam1);
    if (burst && !status) {
        if (produced != burst || g_stop) status = 11;
        else {
            int flags = fcntl(out_fd, F_GETFL);
            if (flags < 0 || fcntl(out_fd, F_SETFL, flags | O_NONBLOCK) < 0) {
                perror("Burst nonblocking output"); status = 10;
            } else {
                while (written < produced) {
                    if (write_all(out_fd, storage + packet * written, packet) < 0) {
                        perror("Burst write"); status = 10; break;
                    }
                    ++written;
                }
                fcntl(out_fd, F_SETFL, flags);
            }
        }
    }
    fprintf(stderr, "LIVE_STATS dq0=%u dq1=%u bad0=%u bad1=%u gap0=%u gap1=%u "
            "sync_drop0=%u sync_drop1=%u paired=%u throttled=%u produced=%u written=%u "
            "span0_us=%llu span1_us=%llu capture_us=%llu status=%d "
            "warmup_pairs=%u warmup_gap0=%u warmup_gap1=%u\n",
            cam0->dq, cam1->dq, cam0->bad, cam1->bad, cam0->gap, cam1->gap,
            cam0->sync_drop, cam1->sync_drop, paired, throttled, produced, written,
            (unsigned long long)(last0-first0), (unsigned long long)(last1-first1),
            (unsigned long long)elapsed, status,
            warmup - warmup_rem, warmup_gap0, warmup_gap1);
    free(storage);
    free(yuv0);
    free(yuv1);
    free(jpeg_out);
    return status;
}

int main(int argc, char **argv) {
    long args[] = {30, 0, 4, CAM0_DEFAULT_FLIP, CAM1_DEFAULT_FLIP, 0, 96, 0, 0};
    int valid_args = 1;
    for (int i = 1; i < argc && i <= 10; ++i) {
        if (i == 6) continue;
        char *end;
        errno = 0;
        args[i <= 5 ? i-1 : i-2] = strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end) valid_args = 0;
    }
    int y_only = argc >= 7 && (strcmp(argv[6], "DVL3Y8") == 0 || strcmp(argv[6], "Y8") == 0);
    int jpeg = argc >= 7 && strcmp(argv[6], "DVL5") == 0;
    int extended = y_only || jpeg || (argc >= 7 && strcmp(argv[6], "DVL3") == 0);
    if (!valid_args || argc > 11 || args[5] < 0 || args[5] > 65535 || args[6] < 1 || args[6] > 300 ||
        args[7] < 0 || args[7] > 300 || (argc >= 7 && !extended) ||
        (args[2] != 2 && args[2] != 4 && args[2] != 6 && args[2] != 8) ||
        (argc >= 11 && args[8] != 2 && args[8] != 4 && args[8] != 6 && args[8] != 8) ||
        args[3] < -1 || args[3] > 1 || args[4] < -1 || args[4] > 1 || args[1] < 0 || args[1] > 65535) {
        fprintf(stderr, "Usage: %s [max_fps] [tcp_port] [2|4|6|8] [-1|0|1] [-1|0|1] [DVL3|DVL3Y8|Y8|DVL5] [burst_pairs=0] [max_mib=96,1..300] [warmup_pairs=0] [cam1_scale=cam0_scale 2|4|6|8]\n", argv[0]);
        return 1;
    }
    unsigned max_fps = args[0] < 1 ? 1 : args[0] > 60 ? 60 : (unsigned)args[0];
    int tcp_port = (int)args[1]; /* 0 = stdout, >0 = listen on TCP port */
    int scale = (int)args[2], flip0 = (int)args[3], flip1 = (int)args[4];
    /* Optional per-camera scale: the heterogeneous sensors need different
       downsample factors to fit the same 30 fps budget. */
    int scale1 = argc >= 11 ? (int)args[8] : scale;

    struct sigaction action = {.sa_handler = on_sig};
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    sigaction(SIGPIPE, &action, NULL);

    cam_dev_t cam0, cam1;
    if (cam_open(&cam0, "/dev/video1", 2880, 1616, 3840, 1, resolve_flip(flip0, "/dev/v4l-subdev10", CAM0_DEFAULT_FLIP), scale) != 0) {
        cam_close(&cam0);
        return 2;
    }
    if (cam_open(&cam1, "/dev/video12", 1920, 1080, 2560, 0, resolve_flip(flip1, "/dev/v4l-subdev5", CAM1_DEFAULT_FLIP), scale1) != 0) {
        cam_close(&cam0);
        cam_close(&cam1);
        return 3;
    }

    int out_fd = STDOUT_FILENO;
    int srv_fd = -1;
    if (tcp_port > 0) {
        srv_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) { cam_close(&cam0); cam_close(&cam1); return 5; }
        int yes = 1;
        setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons((uint16_t)tcp_port);
        if (bind(srv_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0 || listen(srv_fd, 1) < 0) {
            close(srv_fd); cam_close(&cam0); cam_close(&cam1); return 6;
        }
        printf("READY %d\n", tcp_port);
        fflush(stdout);
        struct pollfd listener = {srv_fd, POLLIN, 0};
        if (args[5] && poll(&listener, 1, 10000) <= 0) {
            fprintf(stderr, "Burst client did not connect\n");
            close(srv_fd); cam_close(&cam0); cam_close(&cam1); return 7;
        }
        out_fd = accept(srv_fd, NULL, NULL);
        close(srv_fd);
        srv_fd = -1;
        if (out_fd < 0) { cam_close(&cam0); cam_close(&cam1); return 7;
        }
        int sndbuf = 262144;
        struct timeval timeout = {.tv_sec = 1};
        setsockopt(out_fd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
        setsockopt(out_fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        int nodelay = 1;
        setsockopt(out_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    }

    int status = capture(&cam0, &cam1, out_fd, max_fps, extended, y_only, jpeg,
                         (unsigned)args[5], (unsigned)args[6], (unsigned)args[7]);
    if (out_fd != STDOUT_FILENO) close(out_fd);
    if (cam0.fd >= 0) cam_close(&cam0);
    if (cam1.fd >= 0) cam_close(&cam1);
    return status;
}
