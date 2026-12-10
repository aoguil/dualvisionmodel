#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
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

#define NUM_BUFS 3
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
    uint8_t *latest_raw;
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
    if (fmt.fmt.pix_mp.width >= 320 && fmt.fmt.pix_mp.height >= 240 && (fmt.fmt.pix_mp.width % 4) == 0) {
        w = (int)fmt.fmt.pix_mp.width;
        h = (int)fmt.fmt.pix_mp.height;
        int min_bpl = (w * 5) / 4;
        int bpl = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
        if (bpl >= min_bpl) stride = bpl;
        int confirmed_phase = fourcc_to_bayer_phase(fmt.fmt.pix_mp.pixelformat);
        if (confirmed_phase >= 0) phase = confirmed_phase;
    }

    c->width = w;
    c->height = h;
    c->stride = stride;
    c->is_bg10 = phase;
    c->flip_180 = flip_180;
    c->scale = scale;
    c->out_w = (w / scale) & ~1;
    c->out_h = (h / scale) & ~1;
    c->raw_size = (size_t)h * (size_t)stride;
    c->latest_raw = (uint8_t *)malloc(c->raw_size);
    if (!c->latest_raw) return -1;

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

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (xioctl(c->fd, VIDIOC_STREAMON, &type) < 0) {
        fprintf(stderr, "VIDIOC_STREAMON(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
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
    free(c->latest_raw);
    c->latest_raw = NULL;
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
    if (!(buf.flags & V4L2_BUF_FLAG_ERROR) && plane.data_offset <= plane.bytesused &&
        plane.bytesused <= c->buf_lens[buf.index] &&
        plane.bytesused - plane.data_offset >= c->raw_size) {
        memcpy(c->latest_raw, (const uint8_t *)c->bufs[buf.index] + plane.data_offset, c->raw_size);
        c->latest_ts_us = (uint64_t)buf.timestamp.tv_sec * UINT64_C(1000000) + (uint64_t)buf.timestamp.tv_usec;
        c->latest_seq = buf.sequence;
        c->has_frame = 1;
    }
    if (xioctl(c->fd, VIDIOC_QBUF, &buf) < 0) return -1;
    return 1;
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
        ssize_t w = write(fd, p + off, n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR && !g_stop) continue;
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

int main(int argc, char **argv) {
    long args[] = {15, 0, 4, CAM0_DEFAULT_FLIP, CAM1_DEFAULT_FLIP};
    int valid_args = 1;
    for (int i = 1; i < argc && i <= 5; ++i) {
        char *end;
        errno = 0;
        args[i-1] = strtol(argv[i], &end, 10);
        if (errno || end == argv[i] || *end) valid_args = 0;
    }
    int y_only = argc == 7 && (strcmp(argv[6], "DVL3Y8") == 0 || strcmp(argv[6], "Y8") == 0);
    int extended = y_only || (argc == 7 && strcmp(argv[6], "DVL3") == 0);
    if (!valid_args || argc > 7 || (argc == 7 && !extended) || (args[2] != 2 && args[2] != 4) ||
        args[3] < -1 || args[3] > 1 || args[4] < -1 || args[4] > 1 || args[1] < 0 || args[1] > 65535) {
        fprintf(stderr, "Usage: %s [max_fps] [tcp_port] [2|4] [-1|0|1] [-1|0|1] [DVL3|DVL3Y8|Y8]\n", argv[0]);
        return 1;
    }
    unsigned max_fps = args[0] < 1 ? 1 : args[0] > 60 ? 60 : (unsigned)args[0];
    int tcp_port = (int)args[1]; /* 0 = stdout, >0 = listen on TCP port */
    int scale = (int)args[2], flip0 = (int)args[3], flip1 = (int)args[4];
    uint64_t min_period_us = UINT64_C(1000000) / max_fps;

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
    if (cam_open(&cam1, "/dev/video12", 1920, 1080, 2560, 0, resolve_flip(flip1, "/dev/v4l-subdev5", CAM1_DEFAULT_FLIP), scale) != 0) {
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

    size_t yuv0_len = (size_t)cam0.out_w * (size_t)cam0.out_h;
    size_t yuv1_len = (size_t)cam1.out_w * (size_t)cam1.out_h;
    if (!y_only) {
        yuv0_len = yuv0_len * 3 / 2;
        yuv1_len = yuv1_len * 3 / 2;
    }
    uint8_t *yuv0 = (uint8_t *)malloc(yuv0_len);
    uint8_t *yuv1 = (uint8_t *)malloc(yuv1_len);
    if (!yuv0 || !yuv1) {
        if (out_fd != STDOUT_FILENO) close(out_fd);
        if (srv_fd >= 0) close(srv_fd);
        cam_close(&cam0); cam_close(&cam1);
        free(yuv0); free(yuv1);
        return 4;
    }

    uint64_t last_sent_us = 0;
    struct pollfd pfds[2] = {
        {cam0.fd, POLLIN, 0},
        {cam1.fd, POLLIN, 0},
    };

    while (!g_stop) {
        int pr = poll(pfds, 2, 500);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if ((pfds[0].revents | pfds[1].revents) & (POLLERR | POLLHUP | POLLNVAL)) break;
        int grabbed = 0;
        if (pfds[0].revents & POLLIN)
            while (!g_stop && (grabbed = cam_grab(&cam0)) > 0) {}
        if (grabbed < 0) break;
        if (pfds[1].revents & POLLIN)
            while (!g_stop && (grabbed = cam_grab(&cam1)) > 0) {}
        if (grabbed < 0 || g_stop) break;

        if (cam0.has_frame && cam1.has_frame) {
            uint64_t t0 = cam0.latest_ts_us, t1 = cam1.latest_ts_us;
            uint64_t dt_sync = t0 > t1 ? t0 - t1 : t1 - t0;
            if (dt_sync <= 20000 && t0 > last_sent_us && t0 - last_sent_us >= min_period_us - 4000) {
                last_sent_us = t0;
                cam0.has_frame = cam1.has_frame = 0;
                if (y_only) {
                    downsample_raw10(&cam0, yuv0, 1);
                    downsample_raw10(&cam1, yuv1, 1);
                } else {
                    downsample_raw10_to_i420(&cam0, yuv0);
                    downsample_raw10_to_i420(&cam1, yuv1);
                }

                /* DVL3 adds metadata to DVL2. DVL4 uses the DVL3 layout with Y8 payloads. */
                uint8_t hdr[60] = {MAGIC0, MAGIC1, MAGIC2, y_only ? '4' : (extended ? '3' : '2')};
                uint32_t vals[] = {
                    (uint32_t)cam0.out_w, (uint32_t)cam0.out_h,
                    (uint32_t)cam1.out_w, (uint32_t)cam1.out_h,
                    (uint32_t)dt_sync, cam0.latest_seq
                };
                for (unsigned i = 0; i < 6; ++i) put_le(hdr + 4 + 4*i, vals[i], 4);
                if (extended) {
                    put_le(hdr + 28, t0, 8);
                    put_le(hdr + 36, t1, 8);
                    put_le(hdr + 44, (uint32_t)cam0.width, 4);
                    put_le(hdr + 48, (uint32_t)cam0.height, 4);
                    put_le(hdr + 52, (uint32_t)cam1.width, 4);
                    put_le(hdr + 56, (uint32_t)cam1.height, 4);
                }

                if (write_all(out_fd, hdr, extended ? sizeof(hdr) : 28) != 0) break;
                if (write_all(out_fd, yuv0, yuv0_len) != 0) break;
                if (write_all(out_fd, yuv1, yuv1_len) != 0) break;
            }
        }
    }

    free(yuv0);
    free(yuv1);
    if (out_fd != STDOUT_FILENO) close(out_fd);
    if (srv_fd >= 0) close(srv_fd);
    cam_close(&cam0);
    cam_close(&cam1);
    return 0;
}
