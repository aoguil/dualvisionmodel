#define _POSIX_C_SOURCE 200809L

#include "v4l2_stereo.h"

#include <stdlib.h>
#include <string.h>

#ifdef __linux__

#include <errno.h>
#include <fcntl.h>
#include <linux/v4l2-controls.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define DV_V4L2_NUM_BUFS 4u
/* Bound the drain loop so a driver that instantly refills re-queued buffers
 * cannot keep this call spinning; any leftovers are drained on the next poll. */
#define DV_V4L2_MAX_DRAIN 8u
#define DV_V4L2_DEFAULT_CAM0_DEV "/dev/video1"
#define DV_V4L2_DEFAULT_CAM1_DEV "/dev/video12"
#define DV_V4L2_DEFAULT_MAX_SYNC_MS 25.0
#define DV_V4L2_MAX_TS_DRIFT_US UINT64_C(500000)

typedef struct dv_v4l2_dev {
    int fd;
    int width;
    int height;
    int stride;
    int bayer_phase;
    int flip_180;
    uint32_t buf_count;
    void *mmap_bufs[DV_V4L2_NUM_BUFS];
    size_t mmap_lens[DV_V4L2_NUM_BUFS];
    uint8_t *raw_bufs[2];
    size_t raw_size;
    int write_idx;
    int read_idx;
    uint64_t latest_ts_us;
    uint32_t latest_seq;
    bool has_fresh;
    bool ts_fallback_warned;
} dv_v4l2_dev_t;

struct dv_stereo_cam {
    dv_v4l2_dev_t cam0;
    dv_v4l2_dev_t cam1;
    double max_sync_ms;
    uint64_t pair_seq;
    dv_stereo_stats_t stats;
};

static uint64_t dv_monotonic_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

static int dv_xioctl(int fd, unsigned long req, void *arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

static int dv_fourcc_to_bayer_phase(uint32_t pixfmt) {
    if (pixfmt == v4l2_fourcc('R', 'G', '1', '0')) return DV_BAYER_RG10;
    if (pixfmt == v4l2_fourcc('B', 'G', '1', '0')) return DV_BAYER_BG10;
    if (pixfmt == v4l2_fourcc('G', 'B', '1', '0')) return DV_BAYER_GB10;
    if (pixfmt == v4l2_fourcc('G', 'R', '1', '0')) return DV_BAYER_GR10;
    return -1;
}

static uint32_t dv_bayer_phase_to_fourcc(int phase) {
    switch (phase) {
        case DV_BAYER_BG10: return v4l2_fourcc('B', 'G', '1', '0');
        case DV_BAYER_GB10: return v4l2_fourcc('G', 'B', '1', '0');
        case DV_BAYER_GR10: return v4l2_fourcc('G', 'R', '1', '0');
        case DV_BAYER_RG10:
        default:            return v4l2_fourcc('R', 'G', '1', '0');
    }
}

static void dv_apply_one_subdev_ctrl(int fd, uint32_t id, int32_t value,
                                     const char *ctrl_name, const char *subdev) {
    struct v4l2_control ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.id = id;
    ctrl.value = value;
    if (dv_xioctl(fd, VIDIOC_S_CTRL, &ctrl) == 0) {
        return;
    }

    struct v4l2_ext_control ext_ctrl;
    struct v4l2_ext_controls ext_ctrls;
    memset(&ext_ctrl, 0, sizeof(ext_ctrl));
    memset(&ext_ctrls, 0, sizeof(ext_ctrls));
    ext_ctrl.id = id;
    ext_ctrl.value = value;
    ext_ctrls.which = V4L2_CTRL_WHICH_CUR_VAL;
    ext_ctrls.count = 1;
    ext_ctrls.controls = &ext_ctrl;
    if (dv_xioctl(fd, VIDIOC_S_EXT_CTRLS, &ext_ctrls) != 0) {
        fprintf(stderr, "[v4l2_stereo] warn: %s set %s=%d failed: %s\n",
                subdev, ctrl_name, (int)value, strerror(errno));
    }
}

static void dv_apply_subdev_controls(const dv_cam_cfg_t *cfg) {
    if (!cfg || cfg->subdev[0] == '\0') {
        return;
    }
    if (cfg->exposure <= 0 && cfg->gain <= 0 && cfg->vertical_blanking <= 0) {
        return;
    }
    int sfd = open(cfg->subdev, O_RDWR);
    if (sfd < 0) {
        fprintf(stderr, "[v4l2_stereo] warn: open subdev(%s) failed: %s\n",
                cfg->subdev, strerror(errno));
        return;
    }
    if (cfg->vertical_blanking > 0) {
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_VBLANK, (int32_t)cfg->vertical_blanking,
                                 "vertical_blanking", cfg->subdev);
    }
    if (cfg->exposure > 0) {
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_EXPOSURE, (int32_t)cfg->exposure,
                                 "exposure", cfg->subdev);
    }
    if (cfg->gain > 0) {
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_ANALOGUE_GAIN, (int32_t)cfg->gain,
                                 "analogue_gain", cfg->subdev);
    }
    close(sfd);
}

static void dv_v4l2_dev_close(dv_v4l2_dev_t *dev) {
    if (!dev) {
        return;
    }
    if (dev->fd >= 0) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        (void)dv_xioctl(dev->fd, VIDIOC_STREAMOFF, &type);
        for (uint32_t i = 0; i < DV_V4L2_NUM_BUFS; ++i) {
            if (dev->mmap_bufs[i] && dev->mmap_bufs[i] != MAP_FAILED) {
                munmap(dev->mmap_bufs[i], dev->mmap_lens[i]);
                dev->mmap_bufs[i] = NULL;
                dev->mmap_lens[i] = 0;
            }
        }
        close(dev->fd);
        dev->fd = -1;
    }
    free(dev->raw_bufs[0]);
    free(dev->raw_bufs[1]);
    dev->raw_bufs[0] = NULL;
    dev->raw_bufs[1] = NULL;
}

static int dv_v4l2_dev_open(dv_v4l2_dev_t *dev, const dv_cam_cfg_t *cfg,
                            const char *fallback_dev, int fallback_w,
                            int fallback_h, int fallback_phase) {
    memset(dev, 0, sizeof(*dev));
    dev->fd = -1;

    const char *dev_path = (cfg && cfg->video_dev[0] != '\0') ? cfg->video_dev : fallback_dev;
    dev->fd = open(dev_path, O_RDWR | O_NONBLOCK);
    if (dev->fd < 0) {
        fprintf(stderr, "[v4l2_stereo] open(%s) failed: %s\n", dev_path, strerror(errno));
        return -1;
    }

    int w = (cfg && cfg->width > 0) ? cfg->width : fallback_w;
    int h = (cfg && cfg->height > 0) ? cfg->height : fallback_h;
    int phase = (cfg && cfg->bayer_phase >= 0) ? cfg->bayer_phase : fallback_phase;
    int min_bpl = (w * 5) / 4;
    int stride = (min_bpl + 255) & ~255;

    bool need_probe = (!cfg || cfg->width <= 0 || cfg->height <= 0 || cfg->bayer_phase < 0);
    if (need_probe) {
        struct v4l2_format gfmt;
        memset(&gfmt, 0, sizeof(gfmt));
        gfmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        if (dv_xioctl(dev->fd, VIDIOC_G_FMT, &gfmt) == 0) {
            int probed_phase = dv_fourcc_to_bayer_phase(gfmt.fmt.pix_mp.pixelformat);
            if (gfmt.fmt.pix_mp.width >= 320u && gfmt.fmt.pix_mp.width <= 8192u &&
                (gfmt.fmt.pix_mp.width % 4u) == 0u &&
                gfmt.fmt.pix_mp.height >= 240u && gfmt.fmt.pix_mp.height <= 6144u) {
                if (!cfg || cfg->width <= 0) {
                    w = (int)gfmt.fmt.pix_mp.width;
                }
                if (!cfg || cfg->height <= 0) {
                    h = (int)gfmt.fmt.pix_mp.height;
                }
                if ((!cfg || cfg->bayer_phase < 0) && probed_phase >= 0) {
                    phase = probed_phase;
                }
                min_bpl = (w * 5) / 4;
                int bpl = (int)gfmt.fmt.pix_mp.plane_fmt[0].bytesperline;
                stride = (bpl >= min_bpl) ? bpl : ((min_bpl + 255) & ~255);
            }
        }
    }

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = (uint32_t)w;
    fmt.fmt.pix_mp.height = (uint32_t)h;
    fmt.fmt.pix_mp.pixelformat = dv_bayer_phase_to_fourcc(phase);
    fmt.fmt.pix_mp.num_planes = 1;
    if (dv_xioctl(dev->fd, VIDIOC_S_FMT, &fmt) < 0) {
        fprintf(stderr, "[v4l2_stereo] VIDIOC_S_FMT(%s) failed: %s\n", dev_path, strerror(errno));
        dv_v4l2_dev_close(dev);
        return -1;
    }

    if (fmt.fmt.pix_mp.width >= 320u && fmt.fmt.pix_mp.height >= 240u &&
        (fmt.fmt.pix_mp.width % 4u) == 0u) {
        w = (int)fmt.fmt.pix_mp.width;
        h = (int)fmt.fmt.pix_mp.height;
        min_bpl = (w * 5) / 4;
        int bpl = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
        stride = (bpl >= min_bpl) ? bpl : ((min_bpl + 255) & ~255);
        int confirmed_phase = dv_fourcc_to_bayer_phase(fmt.fmt.pix_mp.pixelformat);
        if (confirmed_phase >= 0) {
            phase = confirmed_phase;
        }
    }

    dev->width = w;
    dev->height = h;
    dev->stride = stride;
    dev->bayer_phase = phase;
    dev->flip_180 = (cfg && cfg->flip_180) ? 1 : 0;
    dev->raw_size = (size_t)h * (size_t)stride;
    dev->write_idx = 0;
    dev->read_idx = 1;

    dev->raw_bufs[0] = (uint8_t *)malloc(dev->raw_size);
    dev->raw_bufs[1] = (uint8_t *)malloc(dev->raw_size);
    if (!dev->raw_bufs[0] || !dev->raw_bufs[1]) {
        fprintf(stderr, "[v4l2_stereo] out of memory for %s (%zu bytes x2)\n",
                dev_path, dev->raw_size);
        dv_v4l2_dev_close(dev);
        return -1;
    }

    /* Apply sensor subdev controls before STREAMON (VBLANK in particular). */
    dv_apply_subdev_controls(cfg);

    struct v4l2_requestbuffers req;
    memset(&req, 0, sizeof(req));
    req.count = DV_V4L2_NUM_BUFS;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    req.memory = V4L2_MEMORY_MMAP;
    if (dv_xioctl(dev->fd, VIDIOC_REQBUFS, &req) < 0 ||
        req.count < 2u || req.count > DV_V4L2_NUM_BUFS) {
        fprintf(stderr, "[v4l2_stereo] VIDIOC_REQBUFS(%s) failed: %s\n",
                dev_path, strerror(errno));
        dv_v4l2_dev_close(dev);
        return -1;
    }
    dev->buf_count = req.count;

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
        if (dv_xioctl(dev->fd, VIDIOC_QUERYBUF, &buf) < 0) {
            fprintf(stderr, "[v4l2_stereo] VIDIOC_QUERYBUF(%s, %u) failed: %s\n",
                    dev_path, i, strerror(errno));
            dv_v4l2_dev_close(dev);
            return -1;
        }
        dev->mmap_lens[i] = plane.length;
        dev->mmap_bufs[i] = mmap(NULL, plane.length, PROT_READ | PROT_WRITE,
                                 MAP_SHARED, dev->fd, plane.m.mem_offset);
        if (dev->mmap_bufs[i] == MAP_FAILED) {
            fprintf(stderr, "[v4l2_stereo] mmap(%s, %u) failed: %s\n",
                    dev_path, i, strerror(errno));
            dev->mmap_bufs[i] = NULL;
            dv_v4l2_dev_close(dev);
            return -1;
        }
        if (dv_xioctl(dev->fd, VIDIOC_QBUF, &buf) < 0) {
            fprintf(stderr, "[v4l2_stereo] VIDIOC_QBUF(%s, %u) failed: %s\n",
                    dev_path, i, strerror(errno));
            dv_v4l2_dev_close(dev);
            return -1;
        }
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    if (dv_xioctl(dev->fd, VIDIOC_STREAMON, &type) < 0) {
        fprintf(stderr, "[v4l2_stereo] VIDIOC_STREAMON(%s) failed: %s\n",
                dev_path, strerror(errno));
        dv_v4l2_dev_close(dev);
        return -1;
    }

    return 0;
}

/* Validates V4L2 buffer timestamp against CLOCK_MONOTONIC (now_us).
 * If the driver does not advertise V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC, or if
 * buf->timestamp is non-positive, ahead of now_us, or drifted by >= 500 ms
 * (e.g. CLOCK_REALTIME or CLOCK_BOOTTIME divergence), falls back to now_us
 * captured immediately at VIDIOC_DQBUF so nir25 age/skew checks stay valid.
 */
static uint64_t dv_normalize_v4l2_ts_us(dv_v4l2_dev_t *dev,
                                        const struct v4l2_buffer *buf,
                                        uint64_t now_us) {
    uint64_t ts_us = now_us;
    uint32_t ts_type = buf->flags & V4L2_BUF_FLAG_TIMESTAMP_MASK;
    bool used_v4l2 = false;

    if (ts_type == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC &&
        buf->timestamp.tv_sec >= 0 &&
        buf->timestamp.tv_usec >= 0 &&
        buf->timestamp.tv_usec < 1000000) {
        uint64_t buf_ts_us = (uint64_t)buf->timestamp.tv_sec * UINT64_C(1000000) +
                             (uint64_t)buf->timestamp.tv_usec;
        if (buf_ts_us > 0 &&
            buf_ts_us <= now_us &&
            (now_us - buf_ts_us) < DV_V4L2_MAX_TS_DRIFT_US) {
            ts_us = buf_ts_us;
            used_v4l2 = true;
        }
    }

    if (!used_v4l2 && !dev->ts_fallback_warned) {
        dev->ts_fallback_warned = true;
        fprintf(stderr,
                "[v4l2_stereo] warn: normalizing out-of-domain V4L2 timestamp "
                "(ts_type=0x%x tv=%lld.%06lld now_us=%llu) to CLOCK_MONOTONIC\n",
                (unsigned)ts_type,
                (long long)buf->timestamp.tv_sec,
                (long long)buf->timestamp.tv_usec,
                (unsigned long long)now_us);
    }

    if (dev->latest_ts_us > 0 && ts_us <= dev->latest_ts_us) {
        ts_us = (now_us > dev->latest_ts_us) ? now_us : dev->latest_ts_us;
    }
    if (ts_us > now_us) {
        ts_us = now_us;
    }
    return ts_us;
}

static int dv_v4l2_qbuf(dv_v4l2_dev_t *dev, uint32_t index) {
    struct v4l2_plane plane;
    struct v4l2_buffer buf;
    memset(&plane, 0, sizeof(plane));
    memset(&buf, 0, sizeof(buf));
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = index;
    buf.m.planes = &plane;
    buf.length = 1;
    return dv_xioctl(dev->fd, VIDIOC_QBUF, &buf);
}

/* Drains queued buffers on dev so we never accumulate latency. The newest
 * valid RAW10 frame stays dequeued (held by us) until the queue runs dry;
 * superseded frames are re-queued without copying (a 4K frame is ~10.5 MB),
 * so exactly one memcpy reaches raw_bufs[write_idx] per drain.
 * Returns number of valid frames drained (>=0), or -1 on fatal error.
 * Every error path re-queues any held buffer so no V4L2 buffer leaks.
 */
static int dv_v4l2_drain_latest(dv_v4l2_dev_t *dev, uint64_t *frame_counter) {
    int drained = 0;
    bool have_pending = false;
    uint32_t pending_idx = 0;
    uint32_t pending_off = 0;
    uint64_t pending_ts = 0;
    uint32_t pending_seq = 0;

    for (unsigned iter = 0; iter < DV_V4L2_MAX_DRAIN; ++iter) {
        struct v4l2_plane plane;
        struct v4l2_buffer buf;
        memset(&plane, 0, sizeof(plane));
        memset(&buf, 0, sizeof(buf));
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.m.planes = &plane;
        buf.length = 1;

        if (dv_xioctl(dev->fd, VIDIOC_DQBUF, &buf) < 0) {
            if (errno == EAGAIN) {
                break;
            }
            if (have_pending) {
                (void)dv_v4l2_qbuf(dev, pending_idx);
            }
            return -1;
        }
        uint64_t dq_now_us = dv_monotonic_us();
        if (buf.index >= dev->buf_count) {
            if (have_pending) {
                (void)dv_v4l2_qbuf(dev, pending_idx);
            }
            return -1;
        }

        if (!(buf.flags & V4L2_BUF_FLAG_ERROR) &&
            plane.data_offset <= plane.bytesused &&
            plane.bytesused <= dev->mmap_lens[buf.index] &&
            (plane.bytesused - plane.data_offset) >= dev->raw_size) {
            /* A newer valid frame supersedes the held one: hand it straight
             * back to the driver without copying and hold the newer buffer. */
            if (have_pending && dv_v4l2_qbuf(dev, pending_idx) < 0) {
                (void)dv_v4l2_qbuf(dev, buf.index);
                return -1;
            }
            have_pending = true;
            pending_idx = buf.index;
            pending_off = plane.data_offset;
            pending_ts = dv_normalize_v4l2_ts_us(dev, &buf, dq_now_us);
            pending_seq = buf.sequence;
            ++drained;
            if (frame_counter) {
                ++(*frame_counter);
            }
        } else if (dv_xioctl(dev->fd, VIDIOC_QBUF, &buf) < 0) {
            if (have_pending) {
                (void)dv_v4l2_qbuf(dev, pending_idx);
            }
            return -1;
        }
    }

    if (have_pending) {
        memcpy(dev->raw_bufs[dev->write_idx],
               (const uint8_t *)dev->mmap_bufs[pending_idx] + pending_off,
               dev->raw_size);
        dev->latest_ts_us = pending_ts;
        dev->latest_seq = pending_seq;
        dev->has_fresh = true;
        if (dv_v4l2_qbuf(dev, pending_idx) < 0) {
            return -1;
        }
    }
    return drained;
}

static void dv_populate_view(const dv_v4l2_dev_t *dev, dv_raw10_view_t *view) {
    view->data = dev->raw_bufs[dev->read_idx];
    view->data_bytes = dev->raw_size;
    view->width = dev->width;
    view->height = dev->height;
    view->stride = dev->stride;
    view->bayer_phase = dev->bayer_phase;
    view->flip_180 = dev->flip_180;
    view->timestamp_us = dev->latest_ts_us;
    view->seq = dev->latest_seq;
}

dv_stereo_cam_t *dv_stereo_open(const dv_cam_cfg_t *cam0_cfg,
                                const dv_cam_cfg_t *cam1_cfg,
                                double max_sync_ms) {
    dv_stereo_cam_t *cam = (dv_stereo_cam_t *)calloc(1, sizeof(*cam));
    if (!cam) {
        return NULL;
    }
    cam->cam0.fd = -1;
    cam->cam1.fd = -1;
    cam->max_sync_ms = (max_sync_ms > 0.0) ? max_sync_ms : DV_V4L2_DEFAULT_MAX_SYNC_MS;

    if (dv_v4l2_dev_open(&cam->cam0, cam0_cfg, DV_V4L2_DEFAULT_CAM0_DEV,
                         2880, 1616, DV_BAYER_BG10) != 0) {
        dv_stereo_close(cam);
        return NULL;
    }
    if (dv_v4l2_dev_open(&cam->cam1, cam1_cfg, DV_V4L2_DEFAULT_CAM1_DEV,
                         1920, 1080, DV_BAYER_RG10) != 0) {
        dv_stereo_close(cam);
        return NULL;
    }
    return cam;
}

int dv_stereo_poll_pair(dv_stereo_cam_t *cam, int timeout_ms, dv_stereo_pair_t *out_pair) {
    if (!cam || !out_pair || cam->cam0.fd < 0 || cam->cam1.fd < 0) {
        return -1;
    }

    uint64_t deadline_us = 0;
    if (timeout_ms >= 0) {
        deadline_us = dv_monotonic_us() + (uint64_t)timeout_ms * UINT64_C(1000);
    }

    struct pollfd pfds[2];
    pfds[0].fd = cam->cam0.fd;
    pfds[0].events = POLLIN;
    pfds[1].fd = cam->cam1.fd;
    pfds[1].events = POLLIN;

    for (;;) {
        int rem_ms = -1;
        if (timeout_ms >= 0) {
            uint64_t now_us = dv_monotonic_us();
            if (now_us >= deadline_us) {
                ++cam->stats.poll_timeouts;
                return 0;
            }
            uint64_t rem_us = deadline_us - now_us;
            rem_ms = (int)((rem_us + 999u) / 1000u);
            if (rem_ms < 1) {
                rem_ms = 1;
            }
        }

        pfds[0].revents = 0;
        pfds[1].revents = 0;
        int pr = poll(pfds, 2, rem_ms);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (pr == 0) {
            ++cam->stats.poll_timeouts;
            return 0;
        }
        if ((pfds[0].revents | pfds[1].revents) & (POLLERR | POLLHUP | POLLNVAL)) {
            return -1;
        }

        if (pfds[0].revents & POLLIN) {
            if (dv_v4l2_drain_latest(&cam->cam0, &cam->stats.cam0_frames) < 0) {
                return -1;
            }
        }
        if (pfds[1].revents & POLLIN) {
            if (dv_v4l2_drain_latest(&cam->cam1, &cam->stats.cam1_frames) < 0) {
                return -1;
            }
        }

        if (cam->cam0.has_fresh && cam->cam1.has_fresh) {
            uint64_t emit_now_us = dv_monotonic_us();
            if (cam->cam0.latest_ts_us > emit_now_us) {
                cam->cam0.latest_ts_us = emit_now_us;
            }
            if (cam->cam1.latest_ts_us > emit_now_us) {
                cam->cam1.latest_ts_us = emit_now_us;
            }
            uint64_t t0 = cam->cam0.latest_ts_us;
            uint64_t t1 = cam->cam1.latest_ts_us;
            uint64_t dt_us = (t0 >= t1) ? (t0 - t1) : (t1 - t0);
            double dt_ms = (double)dt_us / 1000.0;

            if (dt_ms <= cam->max_sync_ms) {
                cam->cam0.read_idx = cam->cam0.write_idx;
                cam->cam0.write_idx ^= 1;
                cam->cam1.read_idx = cam->cam1.write_idx;
                cam->cam1.write_idx ^= 1;
                cam->cam0.has_fresh = false;
                cam->cam1.has_fresh = false;

                dv_populate_view(&cam->cam0, &out_pair->cam0);
                dv_populate_view(&cam->cam1, &out_pair->cam1);
                out_pair->sync_delta_ms = dt_ms;
                out_pair->pair_seq = ++cam->pair_seq;
                ++cam->stats.pairs_emitted;
                return 1;
            }

            /* Pair exceeded max_sync_ms: drop the older frame and wait for a fresh match. */
            ++cam->stats.sync_drops;
            if (t0 < t1) {
                cam->cam0.has_fresh = false;
            } else {
                cam->cam1.has_fresh = false;
            }
        }
    }
}

void dv_stereo_get_stats(const dv_stereo_cam_t *cam, dv_stereo_stats_t *out_stats) {
    if (!out_stats) {
        return;
    }
    if (!cam) {
        memset(out_stats, 0, sizeof(*out_stats));
        return;
    }
    *out_stats = cam->stats;
}

void dv_stereo_close(dv_stereo_cam_t *cam) {
    if (!cam) {
        return;
    }
    dv_v4l2_dev_close(&cam->cam0);
    dv_v4l2_dev_close(&cam->cam1);
    free(cam);
}

#else /* !__linux__ (macOS / non-Linux host builds) */

struct dv_stereo_cam {
    dv_stereo_stats_t stats;
};

dv_stereo_cam_t *dv_stereo_open(const dv_cam_cfg_t *cam0_cfg,
                                const dv_cam_cfg_t *cam1_cfg,
                                double max_sync_ms) {
    (void)cam0_cfg;
    (void)cam1_cfg;
    (void)max_sync_ms;
    return NULL;
}

int dv_stereo_poll_pair(dv_stereo_cam_t *cam, int timeout_ms, dv_stereo_pair_t *out_pair) {
    (void)cam;
    (void)timeout_ms;
    (void)out_pair;
    return -1;
}

void dv_stereo_get_stats(const dv_stereo_cam_t *cam, dv_stereo_stats_t *out_stats) {
    if (!out_stats) {
        return;
    }
    if (!cam) {
        memset(out_stats, 0, sizeof(*out_stats));
        return;
    }
    *out_stats = cam->stats;
}

void dv_stereo_close(dv_stereo_cam_t *cam) {
    free(cam);
}

#endif /* __linux__ */
