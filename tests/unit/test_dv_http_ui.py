"""Offline compilation, HTTP/JSON, BMP preview, and thin-UI tests for dualvisiond Lane C."""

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
    for src in ("v4l2_stereo.c", "http_server.c", "main.c"):
        obj = tmp_path / f"{compiler_name}_{src}.o"
        _compile_checked([*cc, "-c", str(DV_DIR / src), "-o", str(obj)])
        assert obj.exists() and obj.stat().st_size > 0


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
        "-lm",
        "-o",
        str(harness_bin),
    ])

    proc = subprocess.Popen(
        [str(harness_bin)],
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

    def cmd(text: str) -> str:
        proc.stdin.write(text + "\n")
        proc.stdin.flush()
        return proc.stdout.readline().strip()

    yield f"http://127.0.0.1:{port}", cmd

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


def test_health_endpoint(http_harness):
    base_url, _ = http_harness
    status, headers, body = _http_get(f"{base_url}/api/health")
    assert status == 200
    assert "application/json" in headers.get("Content-Type", "")
    assert json.loads(body.decode("utf-8")) == {"ok": True, "service": "dualvisiond"}


def test_thin_ui_html_zero_cdn_valid_js_and_no_skin_microscope(http_harness, tmp_path):
    base_url, _ = http_harness
    status, headers, body = _http_get(f"{base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    html = body.decode("utf-8")

    # Core dual-camera 25-pt tracking thin UI controls
    assert "<canvas" in html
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
    assert data["fps"] == pytest.approx(29.75)
    assert data["sync_delta_ms"] == pytest.approx(1.25)
    assert data["track_state"] == "LOCKED"
    assert data["track_state_id"] == 2
    assert data["target_id"] == 1
    assert data["cam0_face_ok"] is True
    assert data["cam1_face_ok"] is True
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
        "capture_ms", "cam0_infer_ms", "cam1_infer_ms",
        "nir25_ms", "gimbal_ms", "loop_total_ms",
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

    status, headers, bmp = _http_get(f"{base_url}/api/preview/cam0?t=123456")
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

    status1, headers1, bmp1 = _http_get(f"{base_url}/api/preview/cam1")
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

    # Anti-clip right sidebar layout invariants
    assert "minmax(0,1fr) 368px" in html
    assert "overflow-x:hidden" in html
    assert "min-width:0" in html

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
    """Concurrent 480x270 BMP previews and /api/status succeed cleanly even with an idle preconnect socket."""
    base_url, cmd = http_harness
    assert cmd("PUBLISH_SAMPLE") == "OK"
    assert cmd("PUBLISH_PREVIEW 0 480 270 501") == "OK"
    assert cmd("PUBLISH_PREVIEW 1 480 270 502") == "OK"

    parsed = urllib.parse.urlparse(base_url)
    idle_sock = socket.create_connection((parsed.hostname, parsed.port), timeout=2)
    try:
        t0 = time.monotonic()

        def fetch_cam(cam_idx: int):
            st, hdrs, bmp = _http_get(f"{base_url}/api/preview/cam{cam_idx}?t={cam_idx}")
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
""",
        encoding="utf-8",
    )
    daemon_bin = tmp_path / "dualvisiond_mock"
    _compile_checked([
        *HOST_CC,
        str(DV_DIR / "main.c"),
        str(DV_DIR / "http_server.c"),
        str(DV_DIR / "v4l2_stereo.c"),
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

