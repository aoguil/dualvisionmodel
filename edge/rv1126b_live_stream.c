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
#include <unistd.h>

#define NUM_BUFS 3
#define MAGIC0 'D'
#define MAGIC1 'V'
#define MAGIC2 'L'
#define MAGIC3 '2'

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
    int is_bg10;
    int flip_180;
    int scale;
    int out_w;
    int out_h;
    void *bufs[NUM_BUFS];
    size_t buf_lens[NUM_BUFS];
    uint8_t *latest_raw;
    size_t raw_size;
    double latest_ts_ms;
    uint32_t latest_seq;
    int has_frame;
} cam_dev_t;

static int xioctl(int fd, unsigned long req, void *arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

static int cam_open(cam_dev_t *c, const char *dev_path, int w, int h, int stride, int is_bg10, int flip_180, int scale) {
    memset(c, 0, sizeof(*c));
    c->fd = open(dev_path, O_RDWR | O_NONBLOCK);
    if (c->fd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }
    c->width = w;
    c->height = h;
    c->stride = stride;
    c->is_bg10 = is_bg10;
    c->flip_180 = flip_180;
    c->scale = scale;
    c->out_w = (w / scale) & ~1;
    c->out_h = (h / scale) & ~1;
    c->raw_size = (size_t)h * (size_t)stride;
    c->latest_raw = (uint8_t *)malloc(c->raw_size);
    if (!c->latest_raw) return -1;

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = (uint32_t)w;
    fmt.fmt.pix_mp.height = (uint32_t)h;
    fmt.fmt.pix_mp.pixelformat = is_bg10 ? v4l2_fourcc('B', 'G', '1', '0') : v4l2_fourcc('R', 'G', '1', '0');
    fmt.fmt.pix_mp.num_planes = 1;
    if (xioctl(c->fd, VIDIOC_S_FMT, &fmt) < 0) {
        fprintf(stderr, "VIDIOC_S_FMT(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = NUM_BUFS;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(c->fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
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
    size_t copy_len = plane.bytesused < c->raw_size ? plane.bytesused : c->raw_size;
    memcpy(c->latest_raw, c->bufs[buf.index], copy_len);
    c->latest_ts_ms = (double)buf.timestamp.tv_sec * 1000.0 + (double)buf.timestamp.tv_usec * 1e-3;
    c->latest_seq = buf.sequence;
    c->has_frame = 1;
    if (xioctl(c->fd, VIDIOC_QBUF, &buf) < 0) return -1;
    return 1;
}

/* Fast 4x4 LE40 Bayer -> I420 (YUV420p) downsample: 50% smaller than RGB24 */
static void downsample_raw10_to_i420(const cam_dev_t *c, uint8_t *i420_out) {
    const int ow = c->out_w;
    const int oh = c->out_h;
    const int stride = c->stride;
    const int step = c->scale;
    const int bl = 64;

    int max_v = 128;
    for (int oy = 0; oy < oh; oy += 8) {
        const uint8_t *r0 = c->latest_raw + (size_t)(oy * step) * (size_t)stride;
        for (int ox = 0; ox < ow; ox += 8) {
            int x_grp = (ox * step) >> 2;
            const uint8_t *g = r0 + (size_t)x_grp * 5;
            int p0 = (int)g[0] | (((int)g[1] & 0x03) << 8);
            if (p0 > max_v) max_v = p0;
        }
    }
    double gain = 900.0 / (double)(max_v > bl + 20 ? (max_v - bl) : 20);
    if (gain > 5.5) gain = 5.5;
    if (gain < 1.0) gain = 1.0;

    uint8_t lut[1024];
    for (int i = 0; i < 1024; ++i) {
        double v = ((double)(i - bl) * gain) / 959.0;
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        int u = (int)(pow(v, 1.0 / 2.2) * 255.0 + 0.5);
        lut[i] = (uint8_t)(u > 255 ? 255 : (u < 0 ? 0 : u));
    }

    uint8_t *y_plane = i420_out;
    uint8_t *u_plane = i420_out + (size_t)ow * (size_t)oh;
    uint8_t *v_plane = u_plane + ((size_t)(ow / 2) * (size_t)(oh / 2));

    for (int oy = 0; oy < oh; ++oy) {
        int sy = oy * step;
        const uint8_t *r0 = c->latest_raw + (size_t)sy * (size_t)stride;
        const uint8_t *r1 = r0 + (size_t)stride;
        int dst_y = c->flip_180 ? (oh - 1 - oy) : oy;
        uint8_t *y_row = y_plane + (size_t)dst_y * (size_t)ow;
        int do_uv = ((dst_y & 1) == 0);
        uint8_t *u_row = u_plane + (size_t)(dst_y >> 1) * (size_t)(ow >> 1);
        uint8_t *v_row = v_plane + (size_t)(dst_y >> 1) * (size_t)(ow >> 1);

        for (int ox = 0; ox < ow; ++ox) {
            int x_grp = (ox * step) >> 2;
            const uint8_t *g0 = r0 + (size_t)x_grp * 5;
            const uint8_t *g1 = r1 + (size_t)x_grp * 5;
            int p00 = (int)g0[0] | (((int)g0[1] & 0x03) << 8);
            int p01 = ((int)g0[1] >> 2) | (((int)g0[2] & 0x0F) << 6);
            int p10 = (int)g1[0] | (((int)g1[1] & 0x03) << 8);
            int p11 = ((int)g1[1] >> 2) | (((int)g1[2] & 0x0F) << 6);
            int R, G, B;
            if (c->is_bg10) {
                B = lut[p00 & 1023];
                G = lut[((p01 + p10) >> 1) & 1023];
                R = lut[p11 & 1023];
            } else {
                R = lut[p00 & 1023];
                G = lut[((p01 + p10) >> 1) & 1023];
                B = lut[p11 & 1023];
            }
            int dst_x = c->flip_180 ? (ow - 1 - ox) : ox;
            int Y = (77 * R + 150 * G + 29 * B) >> 8;
            y_row[dst_x] = (uint8_t)(Y > 255 ? 255 : Y);
            if (do_uv && ((dst_x & 1) == 0)) {
                int U = ((-43 * R - 85 * G + 128 * B) >> 8) + 128;
                int V = ((128 * R - 107 * G - 21 * B) >> 8) + 128;
                u_row[dst_x >> 1] = (uint8_t)(U < 0 ? 0 : (U > 255 ? 255 : U));
                v_row[dst_x >> 1] = (uint8_t)(V < 0 ? 0 : (V > 255 ? 255 : V));
            }
        }
    }
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

int main(int argc, char **argv) {
    int max_fps = (argc >= 2) ? atoi(argv[1]) : 15;
    int tcp_port = (argc >= 3) ? atoi(argv[2]) : 0; /* 0 = stdout, >0 = listen on TCP port */
    if (max_fps < 1) max_fps = 1;
    if (max_fps > 30) max_fps = 30;
    double min_period_ms = 1000.0 / (double)max_fps;

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGPIPE, on_sig);

    cam_dev_t cam0, cam1;
    if (cam_open(&cam0, "/dev/video1", 2880, 1616, 3840, 1, 1, 4) != 0) {
        cam_close(&cam0);
        return 2;
    }
    if (cam_open(&cam1, "/dev/video12", 1920, 1080, 2560, 0, 1, 4) != 0) {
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
        if (out_fd < 0) {
            close(srv_fd); cam_close(&cam0); cam_close(&cam1); return 7;
        }
        int nodelay = 1;
        setsockopt(out_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    }

    size_t yuv0_len = ((size_t)cam0.out_w * (size_t)cam0.out_h * 3) / 2;
    size_t yuv1_len = ((size_t)cam1.out_w * (size_t)cam1.out_h * 3) / 2;
    uint8_t *yuv0 = (uint8_t *)malloc(yuv0_len);
    uint8_t *yuv1 = (uint8_t *)malloc(yuv1_len);
    if (!yuv0 || !yuv1) {
        if (out_fd != STDOUT_FILENO) close(out_fd);
        if (srv_fd >= 0) close(srv_fd);
        cam_close(&cam0); cam_close(&cam1);
        free(yuv0); free(yuv1);
        return 4;
    }

    double last_sent_ms = 0.0;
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
        if (pfds[0].revents & POLLIN) cam_grab(&cam0);
        if (pfds[1].revents & POLLIN) cam_grab(&cam1);

        if (cam0.has_frame && cam1.has_frame) {
            double dt_sync = fabs(cam0.latest_ts_ms - cam1.latest_ts_ms);
            if (dt_sync <= 20.0 && (cam0.latest_ts_ms - last_sent_ms) >= min_period_ms - 4.0) {
                last_sent_ms = cam0.latest_ts_ms;
                downsample_raw10_to_i420(&cam0, yuv0);
                downsample_raw10_to_i420(&cam1, yuv1);

                uint8_t hdr[28];
                hdr[0] = MAGIC0; hdr[1] = MAGIC1; hdr[2] = MAGIC2; hdr[3] = MAGIC3;
                uint32_t vals[6] = {
                    (uint32_t)cam0.out_w, (uint32_t)cam0.out_h,
                    (uint32_t)cam1.out_w, (uint32_t)cam1.out_h,
                    (uint32_t)(dt_sync * 1000.0 + 0.5), cam0.latest_seq
                };
                memcpy(hdr + 4, vals, 24);

                if (write_all(out_fd, hdr, 28) != 0) break;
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
