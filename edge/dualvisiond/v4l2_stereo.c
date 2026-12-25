#define _POSIX_C_SOURCE 200809L

#include "v4l2_stereo.h"

#include <stdlib.h>
#include <string.h>

#ifdef __linux__

#include <errno.h>
#include <fcntl.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>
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
    int stride, raw_bits;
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
    dv_cam_ts_meta_t latest_ts_meta;
    bool imx415_bin30;
    bool has_fresh;
    bool borrow_raw;
    bool streaming;
    const uint8_t *held;
    uint32_t held_idx;
    bool ts_fallback_warned;
} dv_v4l2_dev_t;

struct dv_stereo_cam {
    dv_v4l2_dev_t cam0;
    dv_v4l2_dev_t cam1;
    dv_cam_cfg_t cam_cfg[2];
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

static const uint32_t raw12_formats[] = {
    V4L2_PIX_FMT_SRGGB12, V4L2_PIX_FMT_SBGGR12,
    V4L2_PIX_FMT_SGBRG12, V4L2_PIX_FMT_SGRBG12
};

static int raw12_phase(uint32_t fmt) {
    /* Linux spells SGRBG12 BA12. Also accept the vendor GR12 alias. */
    if (fmt == v4l2_fourcc('G', 'R', '1', '2')) return DV_BAYER_GR10;
    for (int i = 0; i < 4; ++i) if (fmt == raw12_formats[i]) return i;
    return -1;
}

static int dv_fourcc_to_bayer_phase(uint32_t pixfmt) {
    if (raw12_phase(pixfmt) >= 0) return raw12_phase(pixfmt);
    if (pixfmt == v4l2_fourcc('R', 'G', '1', '0')) return DV_BAYER_RG10;
    if (pixfmt == v4l2_fourcc('B', 'G', '1', '0')) return DV_BAYER_BG10;
    if (pixfmt == v4l2_fourcc('G', 'B', '1', '0')) return DV_BAYER_GB10;
    if (pixfmt == V4L2_PIX_FMT_SGRBG10 || pixfmt == v4l2_fourcc('G', 'R', '1', '0')) return DV_BAYER_GR10;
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
    const bool apply_gain = cfg->gain > 0 || (cfg->imx415_bin30 && cfg->gain == 0);
    if (cfg->exposure <= 0 && !apply_gain && cfg->vertical_blanking <= 0) {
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
    if (apply_gain) {
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_ANALOGUE_GAIN, (int32_t)cfg->gain,
                                 "analogue_gain", cfg->subdev);
    }
    close(sfd);
}

static int dv_v4l2_qbuf(dv_v4l2_dev_t *dev, uint32_t index);

static void dv_v4l2_dev_close(dv_v4l2_dev_t *dev) {
    if (!dev) {
        return;
    }
    if (dev->fd >= 0) {
        bool streamoff_ok = true;
        if (dev->streaming) {
            if (dev->borrow_raw && dev->held) {
                if (dv_v4l2_qbuf(dev, dev->held_idx) < 0) {
                    fprintf(stderr, "[v4l2_stereo] warn: re-QBUF held idx=%u before STREAMOFF failed: %s\n",
                            dev->held_idx, strerror(errno));
                }
                dev->held = NULL;
            }
            enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
            if (dv_xioctl(dev->fd, VIDIOC_STREAMOFF, &type) < 0) {
                fprintf(stderr, "[v4l2_stereo] warn: VIDIOC_STREAMOFF failed: %s\n", strerror(errno));
                streamoff_ok = false;
            }
            dev->streaming = false;
        }
        if (streamoff_ok) {
            for (uint32_t i = 0; i < DV_V4L2_NUM_BUFS; ++i) {
                if (dev->mmap_bufs[i] && dev->mmap_bufs[i] != MAP_FAILED) {
                    munmap(dev->mmap_bufs[i], dev->mmap_lens[i]);
                    dev->mmap_bufs[i] = NULL;
                    dev->mmap_lens[i] = 0;
                }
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
    int bits = cfg && cfg->raw_bits ? cfg->raw_bits : 10;
    uint32_t probed = 0;
    bool need_probe = (!cfg || !cfg->raw_bits || cfg->width <= 0 || cfg->height <= 0 || cfg->bayer_phase < 0);
    if (need_probe) {
        struct v4l2_format gfmt;
        memset(&gfmt, 0, sizeof(gfmt));
        gfmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        if (dv_xioctl(dev->fd, VIDIOC_G_FMT, &gfmt) == 0) {
            probed = gfmt.fmt.pix_mp.pixelformat;
            int probed_phase = dv_fourcc_to_bayer_phase(probed);
            if ((!cfg || !cfg->raw_bits) && raw12_phase(probed) >= 0) bits = 12;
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
            }
        }
    }

    struct v4l2_format fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = (uint32_t)w;
    fmt.fmt.pix_mp.height = (uint32_t)h;
    if ((unsigned)phase > DV_BAYER_GR10 || (bits != 10 && bits != 12)) {
        dv_v4l2_dev_close(dev);
        return -1;
    }
    fmt.fmt.pix_mp.pixelformat = bits == 12 ?
        (raw12_phase(probed) == phase ? probed : raw12_formats[phase]) :
        dv_bayer_phase_to_fourcc(phase);
    fmt.fmt.pix_mp.num_planes = 1;
    if (dv_xioctl(dev->fd, VIDIOC_S_FMT, &fmt) < 0) {
        fprintf(stderr, "[v4l2_stereo] VIDIOC_S_FMT(%s) failed: %s\n", dev_path, strerror(errno));
        dv_v4l2_dev_close(dev);
        return -1;
    }

    w = (int)fmt.fmt.pix_mp.width;
    h = (int)fmt.fmt.pix_mp.height;
    uint32_t actual = fmt.fmt.pix_mp.pixelformat;
    phase = dv_fourcc_to_bayer_phase(actual);
    if (w < 320 || w > 8192 || w % 4 || h < 240 || h > 6144 ||
        phase < 0 || (raw12_phase(actual) >= 0) != (bits == 12) ||
        (cfg && cfg->imx415_bin30 && (w != 1920 || h != 1080 || bits != 12))) {
        fprintf(stderr, "[v4l2_stereo] unexpected format %08x %dx%d on %s\n", actual, w, h, dev_path);
        dv_v4l2_dev_close(dev);
        return -1;
    }
    int min_bpl = bits == 12 ? w * 2 : w * 5 / 4;
    int stride = (int)fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
    if (bits == 12 && stride < min_bpl) {
        dv_v4l2_dev_close(dev);
        return -1;
    }
    if (stride < min_bpl) stride = (min_bpl + 255) & ~255;
    if ((size_t)stride > SIZE_MAX / (size_t)h) {
        dv_v4l2_dev_close(dev);
        return -1;
    }
    dev->raw_bits = bits;
    dev->width = w;
    dev->height = h;
    dev->stride = stride;
    dev->bayer_phase = phase;
    dev->flip_180 = (cfg && cfg->flip_180) ? 1 : 0;
    dev->imx415_bin30 = (cfg && cfg->imx415_bin30) ? true : false;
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
    dev->borrow_raw = cfg && cfg->borrow_raw && req.count>=4;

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
    if (cfg && cfg->start_delay_us>0 && cfg->start_delay_us<33334) {
        struct timespec delay={0, cfg->start_delay_us*1000L};
        while(nanosleep(&delay,&delay)<0 && errno==EINTR) {}
    }
    if (dv_xioctl(dev->fd, VIDIOC_STREAMON, &type) < 0) {
        fprintf(stderr, "[v4l2_stereo] VIDIOC_STREAMON(%s) failed: %s\n",
                dev_path, strerror(errno));
        dv_v4l2_dev_close(dev);
        return -1;
    }
    dev->streaming = true;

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
                                        uint64_t now_us,
                                        dv_cam_ts_meta_t *meta_out) {
    uint64_t ts_us = now_us;
    uint64_t raw_buf_ts_us = 0;
    uint32_t ts_type = buf->flags & V4L2_BUF_FLAG_TIMESTAMP_MASK;
    uint32_t ts_src = buf->flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK;
    bool used_v4l2 = false;

    if (buf->timestamp.tv_sec >= 0 &&
        buf->timestamp.tv_usec >= 0 &&
        buf->timestamp.tv_usec < 1000000) {
        raw_buf_ts_us = (uint64_t)buf->timestamp.tv_sec * UINT64_C(1000000) +
                        (uint64_t)buf->timestamp.tv_usec;
    }

    if (ts_type == V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC && raw_buf_ts_us > 0) {
        if (raw_buf_ts_us <= now_us &&
            (now_us - raw_buf_ts_us) < DV_V4L2_MAX_TS_DRIFT_US) {
            ts_us = raw_buf_ts_us;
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

    uint8_t repl_reason = (uint8_t)DV_TS_REPL_NONE;
    if (!used_v4l2) {
        repl_reason = (raw_buf_ts_us == 0u) ? (uint8_t)DV_TS_REPL_MISSING_RAW_TS
                                            : (uint8_t)DV_TS_REPL_DQBUF_OUT_OF_DOMAIN;
    }

    if (dev->latest_ts_us > 0 && ts_us <= dev->latest_ts_us) {
        ts_us = (now_us > dev->latest_ts_us) ? now_us : dev->latest_ts_us;
        if (repl_reason == (uint8_t)DV_TS_REPL_NONE) {
            repl_reason = (uint8_t)DV_TS_REPL_NON_MONOTONIC_BUMP;
        }
    }
    if (ts_us > now_us) {
        ts_us = now_us;
        if (repl_reason == (uint8_t)DV_TS_REPL_NONE) {
            repl_reason = (uint8_t)DV_TS_REPL_FUTURE_CLAMP;
        }
    }

    if (meta_out) {
        memset(meta_out, 0, sizeof(*meta_out));
        meta_out->raw_v4l2_ts_us = raw_buf_ts_us;
        meta_out->normalized_ts_us = ts_us;
        meta_out->v4l2_flags = buf->flags;
        meta_out->v4l2_seq = buf->sequence;
        meta_out->clock_domain_monotonic = true;
        meta_out->dqbuf_fallback = !used_v4l2;
        meta_out->ts_replaced = (!used_v4l2) || (ts_us != raw_buf_ts_us);
        meta_out->replace_reason = meta_out->ts_replaced ? repl_reason : (uint8_t)DV_TS_REPL_NONE;
        if (!used_v4l2) {
            meta_out->ts_source = (uint8_t)DV_TS_SRC_DQBUF_FALLBACK;
        } else if (ts_src == V4L2_BUF_FLAG_TSTAMP_SRC_SOE) {
            meta_out->ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_SOE;
        } else if (ts_src == V4L2_BUF_FLAG_TSTAMP_SRC_EOF) {
            meta_out->ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_EOF;
        } else {
            meta_out->ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_UNSPECIFIED;
        }
        meta_out->width = dev->width;
        meta_out->height = dev->height;
        meta_out->flip_180 = dev->flip_180;
        meta_out->raw_bits = dev->raw_bits;
        meta_out->imx415_bin30 = dev->imx415_bin30;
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
 * valid Bayer frame stays dequeued (held by us) until the queue runs dry;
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
    dv_cam_ts_meta_t pending_meta;
    memset(&pending_meta, 0, sizeof(pending_meta));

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
            pending_ts = dv_normalize_v4l2_ts_us(dev, &buf, dq_now_us, &pending_meta);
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
        const uint8_t *src=(const uint8_t *)dev->mmap_bufs[pending_idx]+pending_off;
        if(dev->borrow_raw) {
            /* A fresh but not yet matched image may be superseded. */
            if(dev->held && dv_v4l2_qbuf(dev,dev->held_idx)<0) {
                (void)dv_v4l2_qbuf(dev,pending_idx);
                return -1;
            }
            dev->held=src;
            dev->held_idx=pending_idx;
        } else {
            memcpy(dev->raw_bufs[dev->write_idx],src,dev->raw_size);
        }
        dev->latest_ts_us = pending_ts;
        dev->latest_seq = pending_seq;
        dev->latest_ts_meta = pending_meta;
        dev->has_fresh = true;
        if (!dev->borrow_raw && dv_v4l2_qbuf(dev, pending_idx) < 0) {
            return -1;
        }
    }
    return drained;
}

static void dv_populate_view(const dv_v4l2_dev_t *dev, dv_raw10_view_t *view) {
    view->data = dev->borrow_raw ? dev->held : dev->raw_bufs[dev->read_idx];
    view->data_bytes = dev->raw_size;
    view->width = dev->width;
    view->height = dev->height;
    view->stride = dev->stride;
    view->raw_bits = dev->raw_bits;
    view->bayer_phase = dev->bayer_phase;
    view->flip_180 = dev->flip_180;
    view->timestamp_us = dev->latest_ts_us;
    view->seq = dev->latest_seq;
    view->ts_meta = dev->latest_ts_meta;
}

static int imx415_reg(int fd, uint16_t reg, uint8_t *value, bool read_reg) {
    uint8_t data[3] = {reg >> 8, reg & 255, *value};
    struct i2c_msg msgs[] = {
        {.addr=0x37, .len=read_reg ? 2 : 3, .buf=data},
        {.addr=0x37, .flags=I2C_M_RD, .len=1, .buf=value}
    };
    struct i2c_rdwr_ioctl_data tx = {.msgs=msgs, .nmsgs=read_reg ? 2u : 1u};
    return dv_xioctl(fd, I2C_RDWR, &tx) == (int)tx.nmsgs ? 0 : -1;
}

static int dv_apply_imx415_bin30_i2c(int i2c_bus) {
    char path[48];
    snprintf(path, sizeof(path), "/dev/i2c-%d", i2c_bus);
    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    int rc = -1;
    const uint16_t regs[] = {0x3024, 0x3025, 0x3028, 0x3029};
    uint8_t expected[] = {0xca, 0x08, 0x4c, 0x04};
    uint8_t hold = 1, release = 0, actual = 0;
    if (ioctl(fd, I2C_SLAVE_FORCE, 0x37) < 0) goto done;
    rc = imx415_reg(fd, 0x3001, &hold, false);
    for (int i = 0; !rc && i < 4; ++i)
        rc = imx415_reg(fd, regs[i], &expected[i], false);
    /* Always attempt to release REGHOLD after a partial write. */
    if (imx415_reg(fd, 0x3001, &release, false)) rc = -1;
    for (int i = 0; !rc && i < 4; ++i)
        if (imx415_reg(fd, regs[i], &actual, true) || actual != expected[i]) rc = -1;
done:
    close(fd);
    return rc;
}

static void imx415_wait_ms(long ms) {
    struct timespec delay = {ms / 1000L, (ms % 1000L) * 1000000L};
    while (nanosleep(&delay, &delay) < 0 && errno == EINTR) {}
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

    bool bin30 = cam1_cfg && cam1_cfg->imx415_bin30;
    if (bin30) {
        dv_cam_cfg_t imx = *cam1_cfg;
        imx.raw_bits = 12;
        if (dv_v4l2_dev_open(&cam->cam1, &imx, DV_V4L2_DEFAULT_CAM1_DEV,
                             1920, 1080, DV_BAYER_GB10)) {
            dv_stereo_close(cam);
            return NULL;
        }
        /* Match proven test_dualcam_drop.sh settle windows so IMX415 finishes
         * initial streaming and latches REGHOLD VMAX=2250/HMAX=1100 (65.6 MPix/s)
         * across multiple VSYNCs before GC8613 (259.2 MPix/s) starts on shared rkcif. */
        imx415_wait_ms(500);
        if (dv_apply_imx415_bin30_i2c(imx.imx415_i2c_bus)) {
            fprintf(stderr, "IMX415 timing verification failed on i2c-%d, cam0 inhibited\n",
                    imx.imx415_i2c_bus);
            dv_stereo_close(cam);
            return NULL;
        }
        imx415_wait_ms(400);
    }
    if (dv_v4l2_dev_open(&cam->cam0, cam0_cfg, DV_V4L2_DEFAULT_CAM0_DEV,
                         2880, 1616, DV_BAYER_BG10) != 0) {
        dv_stereo_close(cam);
        return NULL;
    }
    if (!bin30 && dv_v4l2_dev_open(&cam->cam1, cam1_cfg, DV_V4L2_DEFAULT_CAM1_DEV,
                         1920, 1080, DV_BAYER_RG10) != 0) {
        dv_stereo_close(cam);
        return NULL;
    }
    if (cam0_cfg) cam->cam_cfg[0] = *cam0_cfg;
    if (cam1_cfg) cam->cam_cfg[1] = *cam1_cfg;
    return cam;
}

int dv_stereo_poll_pair(dv_stereo_cam_t *cam, int timeout_ms, dv_stereo_pair_t *out_pair) {
    if (!cam || !out_pair || cam->cam0.fd < 0 || cam->cam1.fd < 0) {
        return -1;
    }

    /* A delivered view expires at this call. An unmatched view survives
       poll timeouts until it is paired or replaced by a newer buffer. */
    dv_v4l2_dev_t *both[]={&cam->cam0,&cam->cam1};
    for(int i=0;i<2;i++) {
        dv_v4l2_dev_t *d=both[i];
        if(d->held && !d->has_fresh) {
            if(dv_v4l2_qbuf(d,d->held_idx)<0) return -1;
            d->held=NULL;
        }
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

bool dv_stereo_set_exposure(dv_stereo_cam_t *cam, int cam_idx, int exposure, int gain,
                            int *out_exp, int *out_gain) {
    if (!cam || (cam_idx != 0 && cam_idx != 1)) {
        return false;
    }
    dv_cam_cfg_t *cfg = &cam->cam_cfg[cam_idx];
    if (cfg->subdev[0] == '\0') {
        return false;
    }
    int sfd = open(cfg->subdev, O_RDWR);
    if (sfd < 0) {
        fprintf(stderr, "[v4l2_stereo] warn: open subdev(%s) failed: %s\n",
                cfg->subdev, strerror(errno));
        return false;
    }
    if (exposure > 0) {
        int clamped_exp = exposure;
        if (clamped_exp < 4) clamped_exp = 4;
        if (clamped_exp > 4000) clamped_exp = 4000;
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_EXPOSURE, (int32_t)clamped_exp,
                                 "exposure", cfg->subdev);
        cfg->exposure = clamped_exp;
    }
    if (gain >= 0) {
        int clamped_gain = gain;
        if (clamped_gain > 4096) clamped_gain = 4096;
        dv_apply_one_subdev_ctrl(sfd, V4L2_CID_ANALOGUE_GAIN, (int32_t)clamped_gain,
                                 "analogue_gain", cfg->subdev);
        cfg->gain = clamped_gain;
    }
    close(sfd);
    if (out_exp) *out_exp = cfg->exposure;
    if (out_gain) *out_gain = cfg->gain;
    return true;
}

void dv_stereo_close(dv_stereo_cam_t *cam) {
    if (!cam) {
        return;
    }
    bool both_open = (cam->cam0.fd >= 0 && cam->cam1.fd >= 0);
    dv_v4l2_dev_close(&cam->cam0);
    if (both_open) {
        /* Stagger dual-rkcif STREAMOFF (GC8613 -> 250ms -> IMX415) so VICAP
         * finishes draining CSI0 before tearing down CSI1. */
        struct timespec delay = {0, 250000000};
        while (nanosleep(&delay, &delay) < 0 && errno == EINTR) {}
    }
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

bool dv_stereo_set_exposure(dv_stereo_cam_t *cam, int cam_idx, int exposure, int gain,
                            int *out_exp, int *out_gain) {
    (void)cam;
    (void)cam_idx;
    if (out_exp) *out_exp = exposure;
    if (out_gain) *out_gain = gain;
    return false;
}

void dv_stereo_close(dv_stereo_cam_t *cam) {
    free(cam);
}

#endif /* __linux__ */
