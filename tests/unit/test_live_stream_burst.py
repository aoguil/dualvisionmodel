"""Native tests of the production DVL loop with synthetic V4L2 buffers only."""
from pathlib import Path
import struct
import subprocess

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "edge/rv1126b_live_stream.c"
HEADER = struct.Struct("<4s6I2Q4I")


@pytest.fixture(scope="module")
def burst_cli(tmp_path_factory):
    build = tmp_path_factory.mktemp("dvl-burst")
    code = SOURCE.read_text()
    # Replace Linux camera I/O and the clock. Keep the actual dequeue checks,
    # pairing, packing, buffer management, CLI and stdout export on the host.
    prefix = code[:code.index("static int xioctl")].replace("#include <linux/videodev2.h>", "")
    io = r"""
#include <assert.h>
enum v4l2_buf_type { V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE };
enum { V4L2_MEMORY_MMAP, VIDIOC_STREAMON, VIDIOC_QBUF, VIDIOC_DQBUF, V4L2_BUF_FLAG_ERROR=4 };
struct v4l2_plane { uint32_t length, data_offset, bytesused; };
struct v4l2_buffer {
    int type, memory, length;
    unsigned index, sequence, flags;
    struct timeval timestamp;
    struct { struct v4l2_plane *planes; } m;
};
static uint64_t clock_us;
static unsigned next[2], held[2], closed;
static uint8_t raw[2][80];
static int resolve_flip(int value, const char *dev, int fallback) {
    (void)dev; return value < 0 ? fallback : value;
}
static int cam_open(cam_dev_t *c, const char *dev, int w, int h, int stride, int phase, int flip, int scale) {
    (void)w; (void)h; (void)stride; (void)phase;
    memset(c,0,sizeof(*c));
    c->fd = !strcmp(dev, "/dev/video12");
    c->width = c->height = 8; c->stride = 10; c->raw_size = 80;
    c->out_w = c->out_h = 8 / scale; c->scale = scale; c->flip_180 = flip;
    c->bufs[0] = raw[c->fd]; c->buf_lens[0] = 80;
    return 0;
}
static void cam_close(cam_dev_t *c) { assert(c->fd>=0); c->fd=-1; ++closed; }
static int xioctl(int fd,unsigned long req,void *arg) {
    if(req == VIDIOC_STREAMON) return 0;
    struct v4l2_buffer *b=arg;
    if(req == VIDIOC_QBUF) { assert(held[fd]); held[fd]=0; return 0; }
    assert(!held[fd]); held[fd]=1;
    unsigned n=next[fd]++;
    b->sequence = n + 50;
    if(getenv("REPEAT") && fd==1 && n==1) --b->sequence;
    if(getenv("WRAP")) b->sequence=n-1;
    b->m.planes->bytesused = 80;
    uint64_t t = 1000000 + (uint64_t)n * 1000000 / 30 + 9000 * fd;
    if(getenv("DELAY_CAM1") && fd==1) t += 4 * 1000000 / 30;
    if(getenv("MISMATCH") && fd==0) {
        if(n == 0) b->flags = V4L2_BUF_FLAG_ERROR;
        if(n >= 2) { ++b->sequence; t += 33333; }
    }
    b->timestamp.tv_sec = t/1000000; b->timestamp.tv_usec = t%1000000;
    memset(raw[fd], 96 + n%90, 80);
    return 0;
}
static int fake_poll(struct pollfd *fds, nfds_t count,int timeout) {
    if (count == 1) return poll(fds,count,timeout);
    clock_us += 33333;
    if(getenv("STALL")) return 0;
    if(getenv("BREAK") && next[0] == 2) { fds[0].revents=POLLERR; return 1; }
    if(getenv("DELAY_CAM1") && next[0] < 4) {
        if(fds[0].fd>=0) { fds[0].revents=POLLIN; return 1; }
        return 0;
    }
    for(int i=0;i<2;++i) if(fds[i].fd>=0) fds[i].revents=POLLIN;
    return 2;
}
static ssize_t checked_write(int fd,const void *p,size_t n) {
    if(!getenv("STREAM")) assert(closed == 2);
    if(getenv("FAIL_WRITE")) { errno = EPIPE; return -1; }
    return write(fd,p,n);
}
#define poll fake_poll
#define write checked_write
"""
    harness = build / "burst.c"
    harness.write_text(prefix + io +
                       code[code.index("static int cam_release"):code.index("static int resolve_flip")] +
                       code[code.index("typedef struct jpeg_job"):code.index("static int capture(")] +
                       code[code.index("static void put_le"):code.index("static uint64_t monotonic_us")] +
                       "static uint64_t monotonic_us(void) { return clock_us; }\n" +
                       code[code.index("static int capture("):])
    exe = build / "burst"
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", harness,
                    str(SOURCE.parent / "dv_jpeg.c"), "-I", str(SOURCE.parent),
                    "-lm", "-pthread", "-o", exe], check=True)
    return exe


def run_burst(exe, n=300, fmt="DVL3", cap=96, fps=30, fault=None, warmup=0):
    argv = [exe, str(fps), "0", "4", "-1", "-1", fmt, str(n), str(cap)]
    if warmup:
        argv.append(str(warmup))
    return subprocess.run(argv, capture_output=True, timeout=5,
                          env={fault: "1"} if fault else {})


@pytest.mark.parametrize("fmt,magic,size", [("DVL3", b"DVL3", 12), ("Y8", b"DVL4", 8)])
def test_300_stereo_pairs(burst_cli, fmt, magic, size):
    result = run_burst(burst_cli, fmt=fmt)
    assert result.returncode == 0, result.stderr
    assert len(result.stdout) == 300 * (HEADER.size + size)
    for i in range(300):
        t = 1_000_000 + i * 1_000_000 // 30
        assert HEADER.unpack_from(result.stdout, i*(HEADER.size+size)) == (
            magic, 2, 2, 2, 2, 9000, i+50, t, t+9000, 8, 8, 8, 8)
    assert b"paired=300 throttled=0 produced=300 written=300 span0_us=9966666 span1_us=9966666" in result.stderr


def test_pairing_and_rate_control(burst_cli):
    result = run_burst(burst_cli, n=5, fault="MISMATCH")
    assert result.returncode == 0, result.stderr
    assert b"bad0=1 bad1=0 gap0=1 gap1=0 sync_drop0=0 sync_drop1=2" in result.stderr
    assert [HEADER.unpack_from(result.stdout, i*72)[6] for i in range(5)] == [51,53,54,55,56]
    result = run_burst(burst_cli, n=5, fault="REPEAT")
    assert result.returncode == 0 and b"bad1=1" in result.stderr
    result = run_burst(burst_cli, n=5, fault="WRAP")
    assert result.returncode == 0 and b"bad0=0 bad1=0 gap0=0 gap1=0" in result.stderr
    result = run_burst(burst_cli, n=5, fps=15)
    assert result.returncode == 0
    assert b"paired=9 throttled=4 produced=5 written=5" in result.stderr


def test_warmup_absorbs_cold_start_skew(burst_cli):
    result = run_burst(burst_cli, n=20, fault="DELAY_CAM1", warmup=5)
    assert result.returncode == 0, result.stderr
    assert b"dq0=20 dq1=20 bad0=0 bad1=0 gap0=0 gap1=0 sync_drop0=0 sync_drop1=0 paired=20 throttled=0 produced=20 written=20" in result.stderr
    assert b"warmup_pairs=5 warmup_gap0=0 warmup_gap1=0" in result.stderr


@pytest.mark.parametrize("kwargs,status", [
    ({"cap": 301}, 1), ({"cap": 1, "n": 20000}, 4),
    ({"fault": "BREAK"}, 8), ({"fault": "STALL"}, 9), ({"fault": "FAIL_WRITE"}, 10),
])
def test_failed_burst(burst_cli, kwargs, status):
    result = run_burst(burst_cli, **kwargs)
    assert result.returncode == status, result.stderr
    assert not result.stdout


def test_dvl5_streams_color_jpeg(burst_cli):
    proc = subprocess.Popen(
        [burst_cli, "30", "0", "4", "-1", "-1", "DVL5", "0", "96"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={"STREAM": "1"},
    )
    try:
        assert proc.stdout is not None
        hdr = proc.stdout.read(HEADER.size + 8)
        assert len(hdr) == HEADER.size + 8
        magic, w0, h0, w1, h1 = struct.unpack_from("<4s4I", hdr, 0)
        j0, j1 = struct.unpack_from("<2I", hdr, HEADER.size)
        assert (magic, w0, h0, w1, h1) == (b"DVL5", 2, 2, 2, 2)
        jpg0 = proc.stdout.read(j0)
        jpg1 = proc.stdout.read(j1)
        assert len(jpg0) == j0 and len(jpg1) == j1
        for jpg in (jpg0, jpg1):
            assert jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9"
            sof0 = jpg.index(b"\xff\xc0")
            # SOF0 payload: length(2), precision(1), height(2), width(2), Nf(1)
            assert jpg[sof0 + 9] == 3
    finally:
        proc.terminate()
        proc.wait(timeout=5)
