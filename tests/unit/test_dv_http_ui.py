"""Offline compilation, HTTP/JSON, async JPEG/BMP preview, and thin-UI tests for dualvisiond Lane C."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest


ROOT = Path(__file__).resolve().parents[2]
EDGE_DIR = ROOT / "edge"
DV_DIR = EDGE_DIR / "dualvisiond"

HOST_CC = [
    "clang", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
    f"-I{EDGE_DIR}",
]
ARM_CC = [
    "zig", "cc", "-target", "arm-linux-gnueabihf.2.31",
    "-mcpu=cortex_a53+neon+vfp4",
    "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
    f"-I{EDGE_DIR}",
]

HARNESS_C = r"""
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dualvisiond/http_server.h"
#include "dualvisiond/v4l2_stereo.h"
#include "gimbal/gb01.h"

typedef struct cb_state {
    pthread_mutex_t mu;
    int count;
    int last_target;
} cb_state_t;

static void on_target(uint8_t tid, void *ctx) {
    cb_state_t *st = (cb_state_t *)ctx;
    pthread_mutex_lock(&st->mu);
    st->count++;
    st->last_target = (int)tid;
    pthread_mutex_unlock(&st->mu);
}

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

int main(void) {
    cb_state_t st;
    pthread_mutex_init(&st.mu, NULL);
    st.count = 0;
    st.last_target = -1;

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.on_target_change = on_target;
    cfg.user_ctx = &st;

    dv_http_server_t *srv = dv_http_start(&cfg);
    if (!srv) {
        fprintf(stderr, "dv_http_start failed\n");
        return 1;
    }

    printf("PORT %d\n", dv_http_bound_port(srv));
    fflush(stdout);

    char line[256];
    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "QUIT", 4) == 0) {
            break;
        } else if (strncmp(line, "PUBLISH_SAMPLE", 14) == 0) {
            dv_status_snapshot_t snap;
            memset(&snap, 0, sizeof(snap));
            snap.seq = 42u;
            snap.timestamp_us = now_us();
            snap.fps = 29.75;
            snap.sync_delta_ms = 1.25;
            snap.track_state = DV_STATE_LOCKED;
            snap.target_id = NIR25_TARGET_NASOLABIAL_LEFT;
            snap.cam0_face_ok = true;
            snap.cam1_face_ok = true;
            snap.cam0_obs_mask = 0x7fffu;
            snap.cam1_obs_mask = 0x0001u;
            snap.cam0_src[12] = 2;
            snap.cam0_src[15] = 3;
            snap.cam1_src[12] = 4;
            snap.cam0_obs_uv[12][0] = 11.5;
            snap.cam0_obs_uv[12][1] = 22.5;
            snap.cam0_obs_conf[12] = 0.75;
            snap.cam1_obs_conf[12] = 0.0;
            snap.cam0_used_det = false;
            snap.cam1_used_det = true;
            snap.cam0_w = 2880;
            snap.cam0_h = 1616;
            snap.cam1_w = 1920;
            snap.cam1_h = 1080;
            snap.head_pose_valid = true;
            snap.yaw_deg = (double)NAN;      /* intentional NaN */
            snap.pitch_deg = -4.5;
            snap.roll_deg = (double)INFINITY; /* intentional +Inf */

            for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
                snap.cam0_uv[i][0] = 500.0 + (double)i * 10.0;
                snap.cam0_uv[i][1] = 300.0 + (double)i * 5.0;
                snap.cam0_conf[i] = 0.9;
                snap.cam1_uv[i][0] = 400.0 + (double)i * 8.0;
                snap.cam1_uv[i][1] = 250.0 + (double)i * 4.0;
                snap.cam1_conf[i] = 0.85;
                snap.nir25.points[i].xyz_cam0_mm[0] = (double)i - 12.0;
                snap.nir25.points[i].xyz_cam0_mm[1] = (double)i * 0.5;
                snap.nir25.points[i].xyz_cam0_mm[2] = 500.0;
                snap.nir25.points[i].source = NIR25_SOURCE_TRIANGULATED;
            }
            snap.cam0_uv[24][0] = -(double)INFINITY;
            snap.nir25.points[24].xyz_cam0_mm[2] = (double)NAN;

            snap.nir25.frame_id = 42u;
            snap.nir25.target_id = NIR25_TARGET_NASOLABIAL_LEFT;
            snap.nir25.target.valid = true;
            snap.nir25.target.center_cam0_mm[0] = 10.5;
            snap.nir25.target.center_cam0_mm[1] = 20.25;
            snap.nir25.target.center_cam0_mm[2] = 502.0;
            snap.nir25.target.normal_cam0[0] = 0.0;
            snap.nir25.target.normal_cam0[1] = 0.0;
            snap.nir25.target.normal_cam0[2] = -1.0;

            snap.nir25.safety.cutoff_laser = false;
            snap.nir25.safety.cutoff_reasons = NIR25_CUTOFF_NONE;
            snap.nir25.safety.guidance_flags = NIR25_GUIDANCE_PROFILE_MODEL_EYE;
            snap.nir25.safety.skull_common_count = 17u;
            snap.nir25.safety.reproj_valid = true;
            snap.nir25.safety.reproj_rmse_px = (double)NAN; /* intentional NaN */
            snap.nir25.safety.eye_spheres_valid = true;
            snap.nir25.safety.left_eye_center_cam0_mm[0] = -31.0;
            snap.nir25.safety.left_eye_center_cam0_mm[1] = -22.0;
            snap.nir25.safety.left_eye_center_cam0_mm[2] = 510.0;
            snap.nir25.safety.right_eye_center_cam0_mm[0] = 31.0;
            snap.nir25.safety.right_eye_center_cam0_mm[1] = -22.0;
            snap.nir25.safety.right_eye_center_cam0_mm[2] = 510.0;
            snap.nir25.safety.eye_safe_radius_mm = 40.5;
            snap.nir25.safety.incidence_valid = true;
            snap.nir25.safety.incidence_deg = (double)INFINITY;

            snap.aa55 = (dv_aa55_telemetry_t){
                .enabled=true, .link_ok=true, .armed=true, .v12_ima_mode=true,
                .last_ctl=33, .act_pitch_deg=-2.3, .cmd_yaw_deg=4.5, .tx_frames=42,
                .batt_valid=true, .vbatt_mv=12100, .soc_pct=90, .safety_mask=0x100000
            };
            snap.gimbal_pan_mdeg = -1250;
            snap.gimbal_tilt_mdeg = 640;
            snap.gimbal_flags = GB01_FLAG_LASER_ENABLE;
            snap.personal_template_active = true;
            snprintf(snap.active_profile, sizeof(snap.active_profile), "alice \"v1\"\\ok");
            snprintf(snap.detector_name, sizeof(snap.detector_name), "rknn_retina_mesh");
            snap.timing.capture_ms = 2.1;
            snap.timing.cam0_infer_ms = 7.4;
            snap.timing.cam1_infer_ms = 7.2;
            snap.timing.nir25_ms = 0.4;
            snap.timing.gimbal_ms = 0.2;
            snap.timing.loop_total_ms = 17.3;

            dv_http_publish_status(srv, &snap);
            printf("OK\n");
            fflush(stdout);
        } else if (strncmp(line, "PUBLISH_PREVIEW", 15) == 0) {
            int cam_idx = 0, w = 0, h = 0;
            unsigned long long seq = 0;
            if (sscanf(line + 15, "%d %d %d %llu", &cam_idx, &w, &h, &seq) == 4) {
                size_t nbytes = (size_t)w * (size_t)h * 3u;
                uint8_t *rgb = (uint8_t *)calloc(1, nbytes);
                if (rgb) {
                    /* Deterministic gradient + exact corner markers */
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            size_t off = ((size_t)y * (size_t)w + (size_t)x) * 3u;
                            rgb[off + 0] = (uint8_t)((x * 3) & 255);
                            rgb[off + 1] = (uint8_t)((y * 5) & 255);
                            rgb[off + 2] = (uint8_t)(cam_idx ? 200 : 100);
                        }
                    }
                    /* Top-left (0,0) = RGB(250, 120, 40) */
                    rgb[0] = 250; rgb[1] = 120; rgb[2] = 40;
                    /* Bottom-right (w-1, h-1) = RGB(10, 200, 90) */
                    size_t br = ((size_t)(h - 1) * (size_t)w + (size_t)(w - 1)) * 3u;
                    rgb[br + 0] = 10; rgb[br + 1] = 200; rgb[br + 2] = 90;

                    dv_http_publish_preview_rgb(srv, cam_idx, rgb, w, h, (uint64_t)seq);
                    free(rgb);
                }
            }
            printf("OK\n");
            fflush(stdout);
        } else if (strncmp(line, "PUBLISH_TIMED", 13) == 0) {
            int cam_idx = 0, w = 0, h = 0;
            unsigned long long seq = 0;
            if (sscanf(line + 13, "%d %d %d %llu", &cam_idx, &w, &h, &seq) == 4) {
                size_t nbytes = (size_t)w * (size_t)h * 3u;
                uint8_t *rgb = (uint8_t *)malloc(nbytes);
                if (rgb) {
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            size_t off = ((size_t)y * (size_t)w + (size_t)x) * 3u;
                            rgb[off + 0] = (uint8_t)((x * 3) & 255);
                            rgb[off + 1] = (uint8_t)((y * 5) & 255);
                            rgb[off + 2] = (uint8_t)(cam_idx ? 200 : 100);
                        }
                    }
                    rgb[0] = 250; rgb[1] = 120; rgb[2] = 40;
                    size_t br = ((size_t)(h - 1) * (size_t)w + (size_t)(w - 1)) * 3u;
                    rgb[br + 0] = 10; rgb[br + 1] = 200; rgb[br + 2] = 90;

                    uint64_t t0 = now_us();
                    dv_http_publish_preview_rgb(srv, cam_idx, rgb, w, h, (uint64_t)seq);
                    uint64_t t1 = now_us();
                    printf("PUBLISH_NS %llu\n", (unsigned long long)((t1 - t0) * 1000ull));
                    free(rgb);
                }
            }
            fflush(stdout);
        } else if (strncmp(line, "CHECK_PREVIEW_REQ", 17) == 0) {
            unsigned long long offset_us = 0;
            sscanf(line + 17, "%llu", &offset_us);
            bool req = dv_http_preview_requested(srv, now_us() + (uint64_t)offset_us);
            printf("PREVIEW_REQ %d\n", req ? 1 : 0);
            fflush(stdout);
        } else if (strncmp(line, "GET_LAST_TARGET", 15) == 0) {
            pthread_mutex_lock(&st.mu);
            int c = st.count;
            int t = st.last_target;
            pthread_mutex_unlock(&st.mu);
            printf("LAST_TARGET %d %d\n", c, t);
            fflush(stdout);
        } else if (strncmp(line, "TEST_V4L2_STUB", 14) == 0) {
            dv_stereo_cam_t *cam = dv_stereo_open(NULL, NULL, 25.0);
            dv_stereo_pair_t pair;
            int pr = dv_stereo_poll_pair(cam, 10, &pair);
            dv_stereo_stats_t stats;
            memset(&stats, 0xFF, sizeof(stats));
            dv_stereo_get_stats(cam, &stats);
            dv_stereo_close(cam);
            printf("V4L2_STUB %d %d %llu\n", cam == NULL ? 1 : 0, pr,
                   (unsigned long long)stats.pairs_emitted);
            fflush(stdout);
        } else if (strncmp(line, "STOP_TIMED", 10) == 0) {
            /* Times dv_http_stop() itself (encoder join included), then exits
             * without calling dv_http_stop() a second time. */
            uint64_t t0 = now_us();
            dv_http_stop(srv);
            uint64_t t1 = now_us();
            printf("STOP_NS %llu\n", (unsigned long long)((t1 - t0) * 1000ull));
            fflush(stdout);
            pthread_mutex_destroy(&st.mu);
            return 0;
        }
    }

    dv_http_stop(srv);
    pthread_mutex_destroy(&st.mu);
    return 0;
}
"""


def _compile_checked(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compile failed: {' '.join(map(str, cmd))}\nstderr:\n{res.stderr}"
    assert res.stderr.strip() == "", f"Unexpected compiler warnings:\n{res.stderr}"


@pytest.mark.parametrize("compiler_name,cc", [("host_clang", HOST_CC), ("armv7_zig", ARM_CC)])
def test_zero_warning_compile_all_lane_c_sources(tmp_path, compiler_name, cc):
    """All Lane C C99 sources compile with 0 warnings on both Host Clang and RV1126B ARMv7."""
    for src in (DV_DIR / "v4l2_stereo.c", DV_DIR / "http_server.c",
                DV_DIR / "main.c", EDGE_DIR / "dv_jpeg.c"):
        obj = tmp_path / f"{compiler_name}_{src.name}.o"
        _compile_checked([*cc, "-c", str(src), "-o", str(obj)])
        assert obj.exists() and obj.stat().st_size > 0


class HttpHarness:
    """Live harness handle; unpacks as (base_url, cmd) for existing tests."""

    def __init__(self, base_url: str, cmd, bin_path: Path):
        self.base_url = base_url
        self.cmd = cmd
        self.bin_path = bin_path

    def __iter__(self):
        return iter((self.base_url, self.cmd))


def _spawn_harness(bin_path: Path):
    proc = subprocess.Popen(
        [str(bin_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    port_line = proc.stdout.readline().strip()
    assert port_line.startswith("PORT "), f"Unexpected startup line: {port_line!r}"
    port = int(port_line.split()[1])
    assert 1 <= port <= 65535
    return proc, port


@pytest.fixture(scope="module")
def http_harness(tmp_path_factory):
    build = tmp_path_factory.mktemp("dv-http-harness")
    harness_src = build / "harness.c"
    harness_bin = build / "harness"
    harness_src.write_text(HARNESS_C, encoding="utf-8")

    _compile_checked([
        *HOST_CC,
        str(harness_src),
        str(DV_DIR / "http_server.c"),
        str(DV_DIR / "v4l2_stereo.c"),
        str(EDGE_DIR / "dv_jpeg.c"),
        "-lm",
        "-o",
        str(harness_bin),
    ])

    proc, port = _spawn_harness(harness_bin)

    def cmd(text: str) -> str:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    yield HttpHarness(f"http://127.0.0.1:{port}", cmd, harness_bin)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    rc = proc.wait(timeout=5)
    stderr_out = proc.stderr.read()
    assert rc == 0, f"Harness exited with rc={rc}, stderr={stderr_out}"


def _http_get(url: str):
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _http_head(url: str):
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _http_post_json(url: str, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _raw_http_get(host: str, port: int, path: str, timeout: float = 5.0):
    """Minimal Connection: close GET; returns (status, lower-cased headers, body, elapsed_ms)."""
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    t0 = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(req)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    raw = b"".join(chunks)
    head, sep, body = raw.partition(b"\r\n\r\n")
    assert sep, "malformed HTTP response (no header terminator)"
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    return status, headers, body, elapsed_ms


def _recv_http_response(sock):
    """Reads exactly one HTTP/1.1 response from a persistent socket (no EOF wait)."""
    sock.settimeout(3.0)
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise AssertionError("connection closed before response headers")
        data += chunk
    head, _, rest = data.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    body_len = int(headers.get("content-length", "0"))
    body = rest
    while len(body) < body_len:
        chunk = sock.recv(65536)
        if not chunk:
            break
        body += chunk
    return status, headers, body[:body_len]


def test_health_endpoint(http_harness):
    base_url, _ = http_harness
    status, headers, body = _http_get(f"{base_url}/api/health")
    assert status == 200
    assert "application/json" in headers.get("Content-Type", "")
    assert json.loads(body.decode("utf-8")) == {"ok": True, "service": "dualvisiond"}


def test_motion_standalone_bundle(http_harness):
    base_url, _ = http_harness
    assert b'href="/motion"' in _http_get(base_url + "/")[2]
    subprocess.run(["python3", str(DV_DIR / "motion/embed.py"), "--check"], check=True)
    for path in ("/motion", "/motion/"):
        status, headers, body = _http_get(base_url + path)
        assert status == 200 and "text/html" in headers["Content-Type"]
        assert b"<!--METRICS-->" not in body and b"<!--RECORDER-->" not in body
        for name in ("metrics.js", "recorder.js"):
            assert (DV_DIR / "motion" / name).read_bytes() in body
        assert b"/api/aa55" not in body and b"/api/target" not in body
        request = urllib.request.Request(base_url + path, method="HEAD")
        with urllib.request.urlopen(request, timeout=3) as response:
            assert int(response.headers["Content-Length"]) == len(body)
            assert not response.read()


def test_thin_ui_html_zero_cdn_valid_js_and_no_skin_microscope(http_harness, tmp_path):
    base_url, _ = http_harness
    status, headers, body = _http_get(f"{base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")

    # Core dual-camera 25-pt tracking thin UI controls
    assert "<canvas" in html
    assert "AA55 UART 双向状态" in html
    panel = html.split("AA55 UART 双向状态", 1)[1].split('class="card"', 1)[0]
    assert "aa-mask" in panel and "<button" not in panel and "<input" not in panel
    assert "/api/aa55/manual" in html
    assert "mc-estop" in html
    for axis, step in (("pitch", "0.01"), ("yaw", "0.5")):
        assert f'step="{step}"' in html.split(f'id="mc-{axis}"', 1)[1].split(">", 1)[0]
    assert "mcPitch.value).toFixed(2)" in html
    assert "/api/status" in html
    assert "/api/preview/cam" in html
    assert "/api/target" in html
    assert "Pause Preview" in html
    assert "LASER ARMED" in html and "CUTOFF" in html

    # Zero CDN / external network references
    lower = html.lower()
    for forbidden_cdn in ("http://", "https://", "cdn.", "unpkg", "jsdelivr", "cdnjs"):
        assert forbidden_cdn not in lower, f"Thin UI must be zero-CDN, found {forbidden_cdn!r}"

    # CRITICAL PRODUCT SCOPE (User Decision 3): NO 4K skin detail microscope!
    for forbidden_scope in (
        "microscope",
        "skin detail",
        "skin_detail",
        "skin-detail",
        "4k skin",
        "dermatoscope",
        "skin_roi",
    ):
        assert forbidden_scope not in lower, f"Forbidden scope string found in thin UI: {forbidden_scope!r}"

    # Extract embedded <script> block and syntax-check with node --check
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert len(scripts) == 1
    js_file = tmp_path / "thin_ui_check.js"
    js_file.write_text(scripts[0], encoding="utf-8")
    res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
    assert res.returncode == 0, f"Embedded JS failed node --check:\n{res.stderr}"


def test_status_json_schema_and_nan_safety(http_harness):
    base_url, cmd = http_harness
    assert cmd("PUBLISH_SAMPLE") == "OK"

    status, headers, body = _http_get(f"{base_url}/api/status")
    assert status == 200
    assert "application/json" in headers.get("Content-Type", "")

    # Strict RFC-8259 parse (rejects bare NaN/Infinity tokens)
    data = json.loads(body.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    assert data["seq"] == 42
    uart = data["aa55"]
    assert uart["enabled"] and uart["link_ok"] and uart["armed"] and uart["v12_ima_mode"]
    assert uart["tx_frames"] == 42 and uart["last_ctl"] == 33
    assert uart["act_pitch_deg"] == -2.3 and uart["cmd_yaw_deg"] == 4.5
    assert uart["batt_valid"] and uart["vbatt_mv"] == 12100 and uart["soc_pct"] == 90
    assert uart["safety_mask"] == 0x100000
    assert data["fps"] == pytest.approx(29.75)
    assert data["sync_delta_ms"] == pytest.approx(1.25)
    assert data["track_state"] == "LOCKED"
    assert data["track_state_id"] == 2
    assert data["target_id"] == 1
    assert data["cam0_face_ok"] is True
    assert data["cam1_face_ok"] is True
    assert data["cam0_hold"] is False and data["cam1_hold"] is False
    assert data["cam0_obs_mask"] == 0x7fff and data["cam1_obs_mask"] == 1
    assert len(data["cam0_src"]) == 25 and len(data["cam1_src"]) == 25
    assert data["cam0_src"][12] == 2 and data["cam0_src"][15] == 3
    assert data["cam1_src"][12] == 4
    assert len(data["cam0_obs_uv"]) == 25 and len(data["cam1_obs_uv"]) == 25
    assert data["cam0_obs_uv"][12] == [pytest.approx(11.5), pytest.approx(22.5)]
    assert len(data["cam0_obs_conf"]) == 25 and len(data["cam1_obs_conf"]) == 25
    assert data["cam0_obs_conf"][12] == pytest.approx(0.75)
    assert data["cam1_obs_conf"][12] == 0.0
    assert data["cam0_used_det"] is False
    assert data["cam1_used_det"] is True
    assert data["cam0_size"] == [2880, 1616]
    assert data["cam1_size"] == [1920, 1080]

    # NaN / Inf values must serialize as JSON null
    hp = data["head_pose"]
    assert hp["valid"] is True
    assert hp["yaw_deg"] is None
    assert hp["pitch_deg"] == pytest.approx(-4.5)
    assert hp["roll_deg"] is None

    assert len(data["cam0_uv"]) == 25
    assert len(data["cam1_uv"]) == 25
    assert data["cam0_uv"][0] == [pytest.approx(500.0), pytest.approx(300.0)]
    assert data["cam0_uv"][24][0] is None

    assert len(data["points_3d"]) == 25
    assert data["points_3d"][0]["source"] == 1
    assert len(data["points_3d"][0]["xyz_mm"]) == 3
    assert data["points_3d"][24]["xyz_mm"][2] is None

    sf = data["safety"]
    assert sf["cutoff_laser"] is False
    assert sf["cutoff_reasons"] == 0
    assert sf["guidance_flags"] == 2
    assert sf["skull_common_count"] == 17
    assert sf["reproj_valid"] is True
    assert sf["reproj_rmse_px"] is None
    assert sf["eye_spheres_valid"] is True
    assert sf["left_eye_mm"] == [pytest.approx(-31.0), pytest.approx(-22.0), pytest.approx(510.0)]
    assert sf["right_eye_mm"] == [pytest.approx(31.0), pytest.approx(-22.0), pytest.approx(510.0)]
    assert sf["eye_safe_radius_mm"] == pytest.approx(40.5)
    assert sf["incidence_valid"] is True
    assert sf["incidence_deg"] is None

    assert data["target"]["valid"] is True
    assert data["target"]["center_mm"] == [pytest.approx(10.5), pytest.approx(20.25), pytest.approx(502.0)]
    assert data["target"]["normal"] == [pytest.approx(0.0), pytest.approx(0.0), pytest.approx(-1.0)]

    assert data["gimbal"] == {"pan_mdeg": -1250, "tilt_mdeg": 640, "flags": 1}
    assert data["profile"] == {"active": True, "name": 'alice "v1"\\ok'}
    assert data["detector_name"] == "rknn_retina_mesh"
    assert set(data["timing"].keys()) == {
        "capture_ms", "capture_age_ms", "cam0_infer_ms", "cam1_infer_ms",
        "inference_ms", "frame_age_ms", "nir25_ms", "gimbal_ms", "loop_total_ms",
    }


def test_post_target_callback_and_validation(http_harness):
    base_url, cmd = http_harness

    status, _, body = _http_post_json(f"{base_url}/api/target", {"target_id": 2})
    assert status == 200
    assert json.loads(body.decode("utf-8")) == {"ok": True, "target_id": 2}
    assert cmd("GET_LAST_TARGET") == "LAST_TARGET 1 2"

    # Status immediately reflects updated target_id
    st_code, _, st_body = _http_get(f"{base_url}/api/status")
    assert st_code == 200
    assert json.loads(st_body.decode("utf-8"))["target_id"] == 2

    # Valid target 0 (None/Safe)
    status, _, body = _http_post_json(f"{base_url}/api/target", {"target_id": 0})
    assert status == 200
    assert json.loads(body.decode("utf-8")) == {"ok": True, "target_id": 0}
    assert cmd("GET_LAST_TARGET") == "LAST_TARGET 2 0"

    # Invalid target_id rejected with 400
    for bad in ({"target_id": 10}, {"target_id": -1}, {"other": 2}):
        bad_code, _, _ = _http_post_json(f"{base_url}/api/target", bad)
        assert bad_code == 400


def test_preview_bmp_and_ondemand_request_flag(http_harness):
    base_url, cmd = http_harness

    # Before any preview endpoint is touched, preview is NOT requested (0 ms idle cost)
    assert cmd("CHECK_PREVIEW_REQ 0") == "PREVIEW_REQ 0"

    # Requesting cam0 before publish returns 503 AND flips dv_http_preview_requested -> true
    status, _, _ = _http_get(f"{base_url}/api/preview/cam0")
    assert status == 503
    assert cmd("CHECK_PREVIEW_REQ 0") == "PREVIEW_REQ 1"
    # After 2.5 seconds (simulated via offset_us), flag expires back to false
    assert cmd("CHECK_PREVIEW_REQ 2500000") == "PREVIEW_REQ 0"

    # Publish non-4-aligned width (65x37) on cam0 to test BMP row padding, and 64x36 on cam1
    assert cmd("PUBLISH_PREVIEW 0 65 37 101") == "OK"
    assert cmd("PUBLISH_PREVIEW 1 64 36 102") == "OK"

    # Default preview format is now async JPEG for odd/non-aligned dimensions too.
    status, headers, jpeg = _http_get(f"{base_url}/api/preview/cam0?t=123456")
    assert status == 200
    assert "image/jpeg" in headers.get("Content-Type", "")
    assert headers.get("X-Frame-Seq") == "101"
    assert headers.get("X-DV-Seq") == "101"
    assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (37, 65, 3)

    # Explicit ?fmt=bmp keeps the legacy 24-bit BMP path (row padding included).
    status, headers, bmp = _http_get(f"{base_url}/api/preview/cam0?fmt=bmp&t=123456")
    assert status == 200
    assert "image/bmp" in headers.get("Content-Type", "")
    assert headers.get("X-Frame-Seq") == "101"
    assert bmp[:2] == b"BM"

    file_size, _, _, data_off = struct.unpack("<IHHI", bmp[2:14])
    dib_size, w, h, planes, bpp, comp, img_size = struct.unpack("<IiiHHII", bmp[14:38])
    row_bytes = ((65 * 3 + 3) // 4) * 4  # 196
    assert data_off == 54
    assert dib_size == 40
    assert (w, h, planes, bpp, comp) == (65, 37, 1, 24, 0)
    assert img_size == row_bytes * 37
    assert file_size == len(bmp) == 54 + img_size

    # Bottom-up BMP: top-left (0,0) is at row index (h - 1), BGR = (40, 120, 250)
    tl_off = 54 + (37 - 1) * row_bytes
    assert tuple(bmp[tl_off:tl_off + 3]) == (40, 120, 250)
    # Bottom-right (w-1, h-1) is at row index 0, col w-1, BGR = (90, 200, 10)
    br_off = 54 + (65 - 1) * 3
    assert tuple(bmp[br_off:br_off + 3]) == (90, 200, 10)
    # Row padding byte is 0
    assert bmp[54 + 65 * 3] == 0

    status1, headers1, bmp1 = _http_get(f"{base_url}/api/preview/cam1?fmt=bmp")
    assert status1 == 200
    assert "image/bmp" in headers1.get("Content-Type", "")
    assert bmp1[:2] == b"BM"
    _, w1, h1 = struct.unpack("<Iii", bmp1[14:26])
    assert (w1, h1) == (64, 36)


def test_not_found_and_macos_v4l2_stub(http_harness):
    base_url, cmd = http_harness
    status, _, _ = _http_get(f"{base_url}/api/nonexistent")
    assert status == 404
    assert cmd("TEST_V4L2_STUB") == "V4L2_STUB 1 -1 0"


def test_thin_ui_atomic_double_buffering_layout_and_raf(http_harness):
    """Verify atomic offscreen double-buffering, 60 Hz rAF interpolation, and anti-clip layout."""
    base_url, _ = http_harness
    status, _, body = _http_get(f"{base_url}/")
    assert status == 200
    html = body.decode("utf-8")

    # Anti-clip right sidebar & anti-reflow two-row stage-bar layout invariants
    assert "minmax(0,1fr) 368px" in html
    assert "overflow-x:hidden" in html
    assert "min-width:0" in html
    assert ".stage-bar{display:flex;flex-direction:column;" in html
    assert ".stage-left{display:flex;flex-wrap:nowrap;" in html
    assert ".pill.pose{min-width:184px;" in html
    assert 'id="badge-pose" class="pill pose"' in html

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert len(scripts) == 1
    js = scripts[0]

    # Must NEVER mutate active display image .src in-place (root cause of black flash)
    assert "imgs[idx].src" not in js
    assert "displayImgs[idx].src" not in js
    assert "const displayImgs = [null, null]" in js
    assert "const nextImg = new Image()" in js
    assert "nextImg.decode" in js
    assert "nextImg.naturalWidth > 0" in js
    assert "displayImgs[idx] = nextImg" in js

    # drawCam must NOT wipe canvas to #06090f before drawImage when a valid frame exists
    draw_match = re.search(r"function drawCam\(idx\)\{(.*?)\n  \}\n", js, flags=re.DOTALL)
    assert draw_match is not None
    draw_body = draw_match.group(1)
    assert draw_body.index("ctx.drawImage(") < draw_body.index("ctx.fillRect(0, 0, w, h)")

    # 60 Hz requestAnimationFrame landmark interpolation with snap threshold
    assert "requestAnimationFrame(animLoop)" in js
    assert "LERP_ALPHA" in js
    assert "SNAP_JUMP_PX" in js


def test_head_root_and_health_endpoints(http_harness):
    """HEAD / and HEAD /api/health return 200 OK with full Content-Length and empty body."""
    base_url, _ = http_harness

    get_status, _, get_body = _http_get(f"{base_url}/")
    assert get_status == 200

    for path in ("/", "/index.html"):
        h_status, h_headers, h_body = _http_head(f"{base_url}{path}")
        assert h_status == 200
        assert "text/html" in h_headers.get("Content-Type", "")
        assert int(h_headers.get("Content-Length", "0")) == len(get_body)
        assert h_body == b""

    gh_status, _, gh_body = _http_get(f"{base_url}/api/health")
    assert gh_status == 200
    hh_status, hh_headers, hh_body = _http_head(f"{base_url}/api/health")
    assert hh_status == 200
    assert "application/json" in hh_headers.get("Content-Type", "")
    assert int(hh_headers.get("Content-Length", "0")) == len(gh_body)
    assert hh_body == b""


def test_concurrent_full_bmp_preview_and_status_nonblocking(http_harness):
    """Concurrent 480x270 legacy BMP previews and /api/status succeed cleanly even
    with an idle preconnect socket."""
    base_url, cmd = http_harness
    assert cmd("PUBLISH_SAMPLE") == "OK"
    assert cmd("PUBLISH_PREVIEW 0 480 270 501") == "OK"
    assert cmd("PUBLISH_PREVIEW 1 480 270 502") == "OK"

    parsed = urllib.parse.urlparse(base_url)
    idle_sock = socket.create_connection((parsed.hostname, parsed.port), timeout=2)
    try:
        t0 = time.monotonic()

        def fetch_cam(cam_idx: int):
            st, hdrs, bmp = _http_get(f"{base_url}/api/preview/cam{cam_idx}?fmt=bmp&t={cam_idx}")
            assert st == 200
            assert "image/bmp" in hdrs.get("Content-Type", "")
            assert bmp[:2] == b"BM"
            expected_size = 54 + 480 * 3 * 270
            file_size = struct.unpack("<I", bmp[2:6])[0]
            assert file_size == len(bmp) == expected_size
            return len(bmp)

        def fetch_status():
            st, _, raw = _http_get(f"{base_url}/api/status")
            assert st == 200
            return json.loads(raw.decode("utf-8"))["seq"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [
                pool.submit(fetch_cam, 0),
                pool.submit(fetch_cam, 1),
                pool.submit(fetch_status),
                pool.submit(fetch_cam, 0),
                pool.submit(fetch_cam, 1),
                pool.submit(fetch_status),
            ]
            results = [f.result(timeout=5) for f in futs]

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert results[0] == 54 + 480 * 3 * 270
        assert results[1] == 54 + 480 * 3 * 270
        assert results[2] == 42
        # Must NOT block behind the idle preconnect socket's 2000 ms timeout
        assert elapsed_ms < 1000.0, f"Concurrent requests stalled behind idle socket ({elapsed_ms:.1f} ms)"
    finally:
        idle_sock.close()


def test_preview_x_dv_seq_header_and_localhost_latency(http_harness):
    """Default JPEG previews carry X-DV-Seq for the exact published frame and serve
    in < 15 ms median on localhost; ?fmt=bmp keeps the legacy BMP contract."""
    base_url, cmd = http_harness
    parsed = urllib.parse.urlparse(base_url)
    host, port = parsed.hostname, parsed.port

    assert cmd("PUBLISH_PREVIEW 0 480 270 777") == "OK"
    assert cmd("PUBLISH_PREVIEW 1 480 270 778") == "OK"

    for cam_idx, expected_seq in ((0, 777), (1, 778)):
        # Default: image/jpeg with matching seq headers.
        status, headers, jpeg, _ = _raw_http_get(host, port, f"/api/preview/cam{cam_idx}")
        assert status == 200
        assert headers.get("x-dv-seq") == str(expected_seq)
        assert headers.get("x-frame-seq") == str(expected_seq)
        expose = headers.get("access-control-expose-headers", "").lower()
        assert "x-dv-seq" in expose and "x-frame-seq" in expose
        assert headers.get("cache-control", "").lower() == "no-store"
        assert "image/jpeg" in headers.get("content-type", "")
        assert int(headers["content-length"]) == len(jpeg)
        assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
        assert len(jpeg) < 45 * 1024

        # Backward-compatible ?fmt=bmp still serves the exact 24-bit BMP.
        b_status, b_headers, bmp, _ = _raw_http_get(
            host, port, f"/api/preview/cam{cam_idx}?fmt=bmp"
        )
        assert b_status == 200
        assert b_headers.get("x-dv-seq") == str(expected_seq)
        assert b_headers.get("x-frame-seq") == str(expected_seq)
        assert "image/bmp" in b_headers.get("content-type", "")
        assert int(b_headers["content-length"]) == len(bmp)
        assert bmp[:2] == b"BM"
        dib_size, w, h, planes, bpp = struct.unpack("<IiiHH", bmp[14:30])
        assert (dib_size, w, h, planes, bpp) == (40, 480, 270, 1, 24)
        assert len(bmp) == 54 + 480 * 3 * 270

    # Warm the loopback path, then measure request -> full-body latency.
    for _ in range(3):
        warm_status, _, _, _ = _raw_http_get(host, port, "/api/preview/cam0")
        assert warm_status == 200
    samples = []
    for _ in range(9):
        status, headers, jpeg, elapsed_ms = _raw_http_get(host, port, "/api/preview/cam0")
        assert status == 200
        assert headers.get("x-dv-seq") == "777"
        assert jpeg[:2] == b"\xff\xd8" and len(jpeg) < 45 * 1024
        samples.append(elapsed_ms)
    samples.sort()
    median_ms = samples[len(samples) // 2]
    assert median_ms < 15.0, (
        f"localhost JPEG preview median {median_ms:.2f} ms exceeds 15 ms: {samples}"
    )

    # The on-demand BMP fallback must stay responsive too (encoded per request
    # from the raw staging copy, never on the vision thread).
    bmp_samples = []
    for _ in range(5):
        b_status, _, bmp, elapsed_ms = _raw_http_get(
            host, port, "/api/preview/cam0?fmt=bmp"
        )
        assert b_status == 200 and len(bmp) == 54 + 480 * 3 * 270
        bmp_samples.append(elapsed_ms)
    bmp_samples.sort()
    bmp_median_ms = bmp_samples[len(bmp_samples) // 2]
    assert bmp_median_ms < 50.0, (
        f"localhost on-demand BMP median {bmp_median_ms:.2f} ms too slow: {bmp_samples}"
    )


def test_concurrent_eight_request_burst_zero_errors(http_harness):
    """An 8-request burst of /api/status + both preview endpoints succeeds with 0 errors."""
    base_url, cmd = http_harness
    parsed = urllib.parse.urlparse(base_url)
    host, port = parsed.hostname, parsed.port

    assert cmd("PUBLISH_SAMPLE") == "OK"
    assert cmd("PUBLISH_PREVIEW 0 480 270 901") == "OK"
    assert cmd("PUBLISH_PREVIEW 1 480 270 902") == "OK"

    paths = [
        "/api/status",
        "/api/preview/cam0",
        "/api/preview/cam1",
        "/api/status",
        "/api/preview/cam0",
        "/api/preview/cam1?fmt=bmp",
        "/api/status",
        "/api/preview/cam0?fmt=bmp",
    ]
    expected_bmp_len = 54 + 480 * 3 * 270

    def fetch(path: str) -> float:
        status, headers, body, elapsed_ms = _raw_http_get(host, port, path)
        assert status == 200, f"{path} -> HTTP {status}"
        if path == "/api/status":
            assert json.loads(body.decode("utf-8"))["seq"] == 42
            return elapsed_ms
        is_cam0 = "cam0" in path
        assert headers.get("x-dv-seq") == ("901" if is_cam0 else "902")
        if "fmt=bmp" in path:
            assert "image/bmp" in headers.get("content-type", "")
            assert body[:2] == b"BM" and len(body) == expected_bmp_len
        else:
            assert "image/jpeg" in headers.get("content-type", "")
            assert body[:2] == b"\xff\xd8" and body[-2:] == b"\xff\xd9"
            assert len(body) < 45 * 1024
        return elapsed_ms

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, path) for path in paths]
        latencies = sorted(f.result(timeout=10) for f in futures)

    assert len(latencies) == 8
    median_ms = (latencies[3] + latencies[4]) / 2.0
    assert median_ms < 50.0, f"burst median {median_ms:.2f} ms too slow: {latencies}"
    assert latencies[-1] < 500.0, f"burst tail latency too slow: {latencies}"


def test_thin_ui_x_dv_seq_sync_ring_deadband_and_smoothing(http_harness, tmp_path):
    """Thin UI keeps atomic double buffering while syncing overlays to X-DV-Seq,
    with a 0.45 px micro-deadband, dark halo, and 3-level smoothing toggle."""
    base_url, _ = http_harness
    status, _, body = _http_get(f"{base_url}/")
    assert status == 200
    html = body.decode("utf-8")

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
    assert len(scripts) == 1
    js = scripts[0]

    # Preview pipeline is format-agnostic (default JPEG and legacy BMP both flow
    # through blob() -> createImageBitmap/Image): no hardcoded BMP MIME or
    # fmt=bmp request anywhere in the thin UI.
    assert "image/bmp" not in html.lower()
    assert "fmt=bmp" not in js

    # fetch() -> X-DV-Seq -> blob() -> createImageBitmap() atomic swap with a
    # decode() fallback that never mutates the active display image's .src.
    assert "fetch(url, {cache: 'no-store'})" in js
    assert "X-DV-Seq" in js and "X-Frame-Seq" in js
    assert "resp.headers.get" in js
    assert "resp.blob()" in js
    assert "createImageBitmap(blob)" in js
    assert "nextImg.decode" in js
    assert "displayImgs[idx] = bmp" in js
    assert "displayImgs[idx] = nextImg" in js
    assert "imgs[idx].src" not in js
    assert "displayImgs[idx].src" not in js

    # 12-deep status ring keyed by seq, matched against the decoded preview seq.
    assert "STATUS_RING_MAX = 12" in js
    assert "pushStatusSnapshot" in js and "statusForCam" in js
    assert "previewSeq[idx]" in js
    assert "Math.abs(seq - targetSeq)" in js

    # 0.45 px micro-deadband, Mac-style dark stroke halo, and smoothing toggle.
    assert "MICRO_DEADBAND_PX = 0.45" in js
    assert "Math.hypot(dx, dy) >= MICRO_DEADBAND_PX" in js
    assert "rgba(6,9,15,0.8)" in js
    assert "SMOOTH_MODES = {silky: 0.22, balanced: 0.38, raw: 1.0}" in js
    for label in ("丝滑", "均衡", "原始"):
        assert label in html
    for button_id in ("sm-silky", "sm-balanced", "sm-raw"):
        assert f'id="{button_id}"' in html

    js_file = tmp_path / "thin_ui_sync_check.js"
    js_file.write_text(js, encoding="utf-8")
    res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
    assert res.returncode == 0, f"Embedded JS failed node --check:\n{res.stderr}"


def test_keepalive_idle_connections_do_not_stall_shutdown(http_harness):
    """dv_http_stop() must abort idle keep-alive and silent preconnect sockets promptly."""
    proc, port = _spawn_harness(http_harness.bin_path)
    sockets = []
    try:
        keepalive = socket.create_connection(("127.0.0.1", port), timeout=3)
        sockets.append(keepalive)
        keepalive.sendall(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        status, headers, body = _recv_http_response(keepalive)
        assert status == 200
        assert headers.get("connection", "").lower() == "keep-alive"
        assert body == b'{"ok":true,"service":"dualvisiond"}'

        # A speculative preconnect that never sends a request must not pin a worker.
        idle = socket.create_connection(("127.0.0.1", port), timeout=3)
        sockets.append(idle)
        time.sleep(0.05)

        t0 = time.perf_counter()
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert rc == 0
        assert elapsed_ms < 750.0, f"dv_http_stop stalled on idle sockets: {elapsed_ms:.1f} ms"
    finally:
        for sock in sockets:
            try:
                sock.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_main_mock_mode_end_to_end(tmp_path):
    """Link main.c with Lane A/B stubs and run dualvisiond --mock-mode --max-frames 5."""
    stubs_c = tmp_path / "lane_ab_stubs.c"
    stubs_c.write_text(
        """
#include "dualvisiond/detector_ops.h"
#include "dualvisiond/tracker_core.h"

const dv_detector_ops_t *dv_rknn_detector_ops(void) { return NULL; }
int dv_raw10_extract_preview_rgb(const dv_raw10_view_t *r, int w, int h, uint8_t *dst) {
    (void)r; (void)w; (void)h; (void)dst; return -1;
}
dv_tracker_t *dv_tracker_create(const dv_tracker_cfg_t *cfg) { (void)cfg; return NULL; }
void dv_tracker_destroy(dv_tracker_t *t) { (void)t; }
void dv_tracker_set_target(dv_tracker_t *t, uint8_t tid) { (void)t; (void)tid; }
bool dv_tracker_load_skull_json(dv_tracker_t *t, const char *p, const char *n) {
    (void)t; (void)p; (void)n; return false;
}
void dv_tracker_next_hints(const dv_tracker_t *t, uint64_t now, dv_roi_box_t *h0,
                           bool *f0, dv_roi_box_t *h1, bool *f1) {
    (void)t; (void)now; (void)h0; (void)f0; (void)h1; (void)f1;
}
void dv_tracker_step(dv_tracker_t *t, const dv_view_landmarks_t *c0, const dv_view_landmarks_t *c1,
                     uint64_t ts, double skew, const char *det, const dv_stage_timing_t *tm,
                     dv_status_snapshot_t *snap, uint8_t gb[GB01_FRAME_BYTES]) {
    (void)t; (void)c0; (void)c1; (void)ts; (void)skew; (void)det; (void)tm; (void)snap; (void)gb;
}
dv_stm32_uart_t *dv_stm32_open(const char *path, int baud) { (void)path; (void)baud; return NULL; }
int dv_stm32_send_gb01(dv_stm32_uart_t *u, const uint8_t f[GB01_FRAME_BYTES]) {
    (void)u; (void)f; return 0;
}
void dv_stm32_close(dv_stm32_uart_t *u) { (void)u; }
bool nir25_calibration_load(const char *path, nir25_calibration_t *out) {
    (void)path; (void)out; return false;
}
""",
        encoding="utf-8",
    )
    daemon_bin = tmp_path / "dualvisiond_mock"
    _compile_checked([
        *HOST_CC,
        str(DV_DIR / "main.c"),
        str(DV_DIR / "aa55_follow.c"),
        str(DV_DIR / "voa_preview.c"),
        str(DV_DIR / "voa_shadow.c"),
        str(DV_DIR / "virtual_spot.c"),
        str(DV_DIR / "http_server.c"),
        str(DV_DIR / "v4l2_stereo.c"),
        str(EDGE_DIR / "dv_jpeg.c"),
        str(ROOT / "edge" / "gimbal" / "gb01.c"),
        str(stubs_c),
        "-lm",
        "-o",
        str(daemon_bin),
    ])

    res = subprocess.run(
        [
            str(daemon_bin),
            "--mock-mode",
            "--bind", "127.0.0.1",
            "--port", "0",
            "--max-frames", "5",
            "--target", "2",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0, f"dualvisiond mock failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert "dualvisiond (RV1126B Standalone C99 Daemon)" in res.stdout
    assert "MOCK (30fps synthetic)" in res.stdout
    assert "http://127.0.0.1:" in res.stdout


def test_preview_default_jpeg_quality_size_color_and_latency(http_harness):
    """Default /api/preview/camN serves a standard 4:2:0 baseline JPEG that decodes
    to the exact 480x270 frame with MAE < 12, weighs < 45 KB, matches X-DV-Seq,
    and answers in < 15 ms median on localhost."""
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    base_url, cmd = http_harness
    parsed = urllib.parse.urlparse(base_url)
    host, port = parsed.hostname, parsed.port

    w, h = 480, 270
    yy, xx = np.mgrid[0:h, 0:w]
    assert cmd(f"PUBLISH_PREVIEW 0 {w} {h} 6001") == "OK"
    assert cmd(f"PUBLISH_PREVIEW 1 {w} {h} 6002") == "OK"

    for cam_idx, expected_seq in ((0, 6001), (1, 6002)):
        status, headers, jpeg, _ = _raw_http_get(
            host, port, f"/api/preview/cam{cam_idx}"
        )
        assert status == 200
        assert "image/jpeg" in headers.get("content-type", "")
        assert headers.get("x-dv-seq") == str(expected_seq)
        assert headers.get("x-frame-seq") == str(expected_seq)
        expose = headers.get("access-control-expose-headers", "").lower()
        assert "x-dv-seq" in expose and "x-frame-seq" in expose
        assert headers.get("cache-control", "").lower() == "no-store"
        assert int(headers["content-length"]) == len(jpeg)

        # Standard JFIF baseline JPEG container: SOI, APP0/JFIF, DQT, SOF0,
        # DHT, SOS, EOI. Entropy-coded bytes are stuffed, so marker scans are safe.
        assert jpeg[:2] == b"\xff\xd8", "missing JPEG SOI"
        assert jpeg[-2:] == b"\xff\xd9", "missing JPEG EOI"
        assert jpeg[2:4] == b"\xff\xe0" and jpeg[6:11] == b"JFIF\x00"
        assert b"\xff\xdb" in jpeg, "missing DQT"
        assert b"\xff\xc0" in jpeg, "missing baseline SOF0"
        assert b"\xff\xc4" in jpeg, "missing DHT"
        assert b"\xff\xda" in jpeg, "missing SOS"

        # 388 KB BMP -> < 45 KB JPEG for the same frame.
        assert len(jpeg) < 45 * 1024, f"JPEG {len(jpeg)} bytes exceeds 45 KB"

        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None, "cv2.imdecode rejected the JPEG"
        assert img.shape == (h, w, 3), f"decoded shape {img.shape} != {(h, w, 3)}"

        # Reconstruct the synthetic pattern in OpenCV BGR order and require
        # accurate colors (mean absolute error < 12 per channel).
        ref = np.empty((h, w, 3), dtype=np.uint8)
        ref[:, :, 0] = 200 if cam_idx else 100  # B
        ref[:, :, 1] = (yy * 5) & 255           # G
        ref[:, :, 2] = (xx * 3) & 255           # R
        mae = float(
            np.abs(img.astype(np.int16) - ref.astype(np.int16)).mean()
        )
        assert mae < 12.0, f"cam{cam_idx} JPEG color MAE {mae:.2f} >= 12"

    # Warm the loopback path, then measure request -> full-body latency.
    for _ in range(3):
        warm_status, _, _, _ = _raw_http_get(host, port, "/api/preview/cam0")
        assert warm_status == 200
    samples = []
    for _ in range(9):
        status, headers, jpeg, elapsed_ms = _raw_http_get(
            host, port, "/api/preview/cam0"
        )
        assert status == 200 and headers.get("x-dv-seq") == "6001"
        samples.append(elapsed_ms)
    samples.sort()
    median_ms = samples[len(samples) // 2]
    assert median_ms < 15.0, (
        f"localhost JPEG preview median {median_ms:.2f} ms exceeds 15 ms: {samples}"
    )


def test_preview_bmp_backward_compat_exact_bytes_and_seq(http_harness):
    """GET /api/preview/camN?fmt=bmp keeps the legacy contract: a valid
    388,854-byte 24-bit bottom-up BMP with the published X-DV-Seq."""
    base_url, cmd = http_harness
    parsed = urllib.parse.urlparse(base_url)
    host, port = parsed.hostname, parsed.port

    w, h = 480, 270
    expected_bytes = 54 + w * 3 * h
    assert expected_bytes == 388854  # exactly the legacy BMP size
    assert cmd(f"PUBLISH_PREVIEW 0 {w} {h} 7001") == "OK"
    assert cmd(f"PUBLISH_PREVIEW 1 {w} {h} 7002") == "OK"

    for cam_idx, expected_seq, path in (
        (0, 7001, "/api/preview/cam0?fmt=bmp"),
        (1, 7002, "/api/preview/cam1?t=9&fmt=bmp"),
    ):
        status, headers, bmp, _ = _raw_http_get(host, port, path)
        assert status == 200
        assert "image/bmp" in headers.get("content-type", "")
        assert headers.get("x-dv-seq") == str(expected_seq)
        assert headers.get("x-frame-seq") == str(expected_seq)
        assert int(headers["content-length"]) == len(bmp) == expected_bytes

        file_size, _, _, data_off = struct.unpack("<IHHI", bmp[2:14])
        dib_size, bw, bh, planes, bpp, comp, img_size = struct.unpack(
            "<IiiHHII", bmp[14:38]
        )
        assert (file_size, data_off) == (expected_bytes, 54)
        assert (dib_size, bw, bh, planes, bpp, comp) == (40, w, h, 1, 24, 0)
        assert img_size == w * 3 * h

        # Exact 24-bit bottom-up pixels: (0,0) marker and (w-1,h-1) marker.
        row_bytes = w * 3
        tl_off = 54 + (h - 1) * row_bytes
        assert tuple(bmp[tl_off:tl_off + 3]) == (40, 120, 250)
        br_off = 54 + (w - 1) * 3
        assert tuple(bmp[br_off:br_off + 3]) == (90, 200, 10)


def test_async_preview_publish_nonblocking_burst_and_stop_latency(http_harness):
    """dv_http_publish_preview_rgb() only stages + signals the encoder
    (median < 0.2 ms, never a synchronous JPEG/BMP encode), an 8-request burst
    of mixed JPEG/BMP/status succeeds, and dv_http_stop() joins the encoder in
    < 250 ms."""
    parsed = urllib.parse.urlparse(http_harness.base_url)
    host = parsed.hostname
    proc, port = _spawn_harness(http_harness.bin_path)

    def cmd(text: str) -> str:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    try:
        # Five timed 480x270 publishes; a synchronous encode would cost
        # milliseconds, so a sub-0.2 ms median proves the vision thread only
        # copies into the staging slot.
        publish_ns = []
        for i in range(5):
            line = cmd(f"PUBLISH_TIMED 0 480 270 {8000 + i}")
            assert line.startswith("PUBLISH_NS "), line
            publish_ns.append(int(line.split()[1]))
        publish_ns.sort()
        median_ns = publish_ns[len(publish_ns) // 2]
        assert median_ns < 200_000, (
            f"publish median {median_ns} ns >= 0.2 ms: JPEG encoded on vision thread?"
        )
        assert publish_ns[-1] < 5_000_000, f"publish tail {publish_ns[-1]} ns"

        line = cmd("PUBLISH_TIMED 1 480 270 8100")
        assert line.startswith("PUBLISH_NS "), line

        paths = [
            "/api/status",
            "/api/preview/cam0",
            "/api/preview/cam1",
            "/api/preview/cam0?fmt=bmp",
            "/api/preview/cam1?fmt=bmp",
            "/api/status",
            "/api/preview/cam0",
            "/api/preview/cam1",
        ]

        def fetch(path: str):
            status, headers, body, elapsed_ms = _raw_http_get(host, port, path)
            assert status == 200, f"{path} -> HTTP {status}"
            if path == "/api/status":
                return elapsed_ms
            is_cam0 = "cam0" in path
            assert headers.get("x-dv-seq") == ("8004" if is_cam0 else "8100")
            if "fmt=bmp" in path:
                assert "image/bmp" in headers.get("content-type", "")
                assert body[:2] == b"BM" and len(body) == 54 + 480 * 3 * 270
            else:
                assert "image/jpeg" in headers.get("content-type", "")
                assert body[:2] == b"\xff\xd8" and body[-2:] == b"\xff\xd9"
                assert len(body) < 45 * 1024
            return elapsed_ms

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(fetch, path) for path in paths]
            latencies = sorted(f.result(timeout=10) for f in futures)
        assert len(latencies) == 8

        line = cmd("STOP_TIMED")
        assert line.startswith("STOP_NS "), line
        stop_ns = int(line.split()[1])
        rc = proc.wait(timeout=5)
        stderr_out = proc.stderr.read()
        assert rc == 0, f"harness rc={rc}, stderr={stderr_out}"
        assert stop_ns < 250_000_000, (
            f"dv_http_stop took {stop_ns / 1e6:.1f} ms (encoder join too slow)"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_thread_sanitizer_async_preview_no_races(tmp_path, http_harness):
    """Best-effort TSan run: concurrent publishes, JPEG/BMP preview fetches and
    shutdown must report zero ThreadSanitizer races (skipped if TSan is
    unavailable in the host toolchain)."""
    harness_src = tmp_path / "harness_tsan.c"
    harness_src.write_text(HARNESS_C, encoding="utf-8")
    tsan_bin = tmp_path / "harness_tsan"
    compile_res = subprocess.run(
        [
            *HOST_CC,
            "-O1",
            "-g",
            "-fsanitize=thread",
            str(harness_src),
            str(DV_DIR / "http_server.c"),
            str(DV_DIR / "v4l2_stereo.c"),
            str(EDGE_DIR / "dv_jpeg.c"),
            "-lm",
            "-o",
            str(tsan_bin),
        ],
        capture_output=True,
        text=True,
    )
    if compile_res.returncode != 0:
        pytest.skip(f"ThreadSanitizer unavailable: {compile_res.stderr.strip()[:300]}")

    proc, port = _spawn_harness(tsan_bin)

    def cmd(text: str) -> str:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    try:
        for i in range(4):
            assert cmd(f"PUBLISH_PREVIEW 0 480 270 {9000 + i}") == "OK"
            assert cmd(f"PUBLISH_PREVIEW 1 480 270 {9100 + i}") == "OK"

        paths = [
            "/api/preview/cam0",
            "/api/preview/cam1",
            "/api/preview/cam0?fmt=bmp",
            "/api/preview/cam1?fmt=bmp",
            "/api/preview/cam0",
            "/api/status",
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [
                pool.submit(_raw_http_get, "127.0.0.1", port, path) for path in paths
            ]
            results = [f.result(timeout=30) for f in futures]
        assert all(status == 200 for status, _, _, _ in results)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=30)
        stderr_out = proc.stderr.read()
        assert rc == 0, f"TSan harness rc={rc}, stderr={stderr_out[:2000]}"
        assert "ThreadSanitizer" not in stderr_out, (
            f"ThreadSanitizer reported races:\n{stderr_out[:4000]}"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

