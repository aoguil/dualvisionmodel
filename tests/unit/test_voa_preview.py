"""Offline regression suite for board-side `voa_preview` & Mac read-only `/voa-preview` view.

Verifies:
1. Default OFF (404) & strict server-level read-only enforcement (forbids UART/AA55 CLI options
   and rejects POST /api/aa55/manual, /api/aa55/follow, /api/target with 403).
2. Exact same-pair binding across JSON overlay and cam0/cam1 JPEG headers (session_id,
   stereo_pair_id, cam0_v4l2_seq, cam1_v4l2_seq), plus fail-closed clearing on mismatch.
3. C99 `dv_voa_preview_eval` geometry & fail-closed clearing: valid hit vs held frame,
   template-filled P6, missing P6, no valid surface, depth discontinuity, no forward
   intersection, and unconfigured CAD (never carrying over old hit or substituting CAD ref).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from dualvision.voa_preview_html import fetch_board_voa_preview_state, render_voa_preview_html

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_DAEMON = REPO_ROOT / "artifacts" / "edge_build" / "host" / "dualvisiond"
CALIB_DVSC = REPO_ROOT / "captures" / "stereo.dvsc"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout_s: float = 4.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.05)
    raise AssertionError(f"Host mock daemon on port {port} did not become healthy")


def _http_post_status(url: str, body: bytes) -> int:
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1.0) as r:
            return int(r.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_voa_preview_default_off_and_server_level_read_only():
    assert HOST_DAEMON.is_file(), f"Missing host daemon binary: {HOST_DAEMON}"
    assert CALIB_DVSC.is_file(), f"Missing calibration DVSC: {CALIB_DVSC}"

    # 1. Default OFF: /api/voa/preview* MUST return 404
    port_off = _free_port()
    p_off = subprocess.Popen(
        [str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC), "--port", str(port_off)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port_off)
        for path in ("/api/voa/preview", "/api/voa/preview/frame/0", "/api/voa/preview/frame/1"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port_off}{path}", timeout=1.0)
            assert exc.value.code == 404
    finally:
        p_off.terminate()
        p_off.wait(timeout=3.0)

    # 2. Server-level CLI mutual exclusion: --voa-preview MUST refuse UART / AA55 / motor flags
    for bad_args in (
        ["--voa-preview", "--follow-uart", "/dev/null"],
        ["--voa-preview", "--uart", "/dev/null"],
        ["--voa-preview", "--follow-uart", "/dev/null", "--follow-signs", "+-"],
    ):
        res = subprocess.run(
            [str(HOST_DAEMON), *bad_args],
            capture_output=True, text=True, timeout=3.0,
        )
        assert res.returncode != 0, f"Expected non-zero exit for {bad_args}"

    # 3. Server-level HTTP read-only: when --voa-preview is ON, all control POST endpoints return 403
    port_on = _free_port()
    p_on = subprocess.Popen(
        [
            str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC),
            "--voa-preview", "--voa-preview-cad-v56", "--port", str(port_on),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port_on)
        base = f"http://127.0.0.1:{port_on}"
        assert _http_post_status(f"{base}/api/aa55/manual", b'{"active":true,"motor_on":true}') == 403
        assert _http_post_status(f"{base}/api/aa55/follow", b"stop") == 403
        assert _http_post_status(f"{base}/api/target", b'{"target_id":1}') == 403

        # Wait for first preview frame
        state = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = fetch_board_voa_preview_state(base)
            if st.get("frame_binding_ok") and st.get("pred_spot_valid"):
                state = st
                break
            time.sleep(0.06)
        assert state is not None, "Did not receive bound valid VOA preview frame"
        assert state["schema"] == "dv_voa_preview_v1"
        assert state["read_only"] is True
        assert state["motor_control_available"] is False
        assert state["uart_open"] is False
        assert state["synthetic"] is True
        for forbidden in ("target_yaw_deg", "target_pitch_deg", "cmd_yaw_deg", "cmd_pitch_deg"):
            assert forbidden not in state
        assert state["p6_valid"] is True
        assert state["cad_ref_valid"] is True
        assert state["pred_spot_valid"] is True
        assert state["follow_ray_valid"] is True
        assert state["follow_hit_valid"] is True
        assert state["follow_invalid_reason"] == "NONE"
        assert state["invalid_reason"] == "NONE"
        assert state["cam0_jpeg_b64"] and state["cam1_jpeg_b64"]
        # P6, CAD Ref, and Fixed Pred Spot must be distinct coordinates
        assert state["p6_cam0_mm"] != state["pred_spot_cam0_mm"]
        assert state["cad_ref_cam0_mm"] != state["pred_spot_cam0_mm"]
    finally:
        p_on.terminate()
        p_on.wait(timeout=3.0)


def test_same_pair_binding_mismatch_clears_overlay_and_html_is_read_only():
    # Simulate mismatched cam1 seq header -> MUST fail closed and clear pred_spot
    fake_json = json.dumps({
        "schema": "dv_voa_preview_v1",
        "schema_version": 1,
        "read_only": True,
        "motor_control_available": False,
        "uart_open": False,
        "session_id": "dv-test-01",
        "status_seq": 10,
        "stereo_pair_id": 10,
        "cam0_v4l2_seq": 100,
        "cam1_v4l2_seq": 200,
        "pair_fresh": True,
        "held": False,
        "p6_source": 1,
        "p6_valid": True,
        "p6_cam0_mm": [20.0, 2.0, 546.0],
        "p6_uv0": [1900.0, 1080.0],
        "p6_uv1": [960.0, 540.0],
        "cad_ref_valid": True,
        "cad_ref_cam0_mm": [27.5, 3.1, 546.0],
        "cad_ref_uv0": [1950.0, 1085.0],
        "cad_ref_uv1": [980.0, 542.0],
        "pred_spot_valid": True,
        "pred_spot_cam0_mm": [27.5, 3.1, 553.0],
        "pred_spot_uv0": [1948.0, 1084.0],
        "pred_spot_uv1": [979.0, 541.0],
        "invalid_reason": "NONE",
        "image_binding": {"available": True, "session_id": "dv-test-01", "stereo_pair_id": 10, "cam0_v4l2_seq": 100, "cam1_v4l2_seq": 200},
    }).encode("utf-8")

    def mismatch_fetcher(url: str, timeout: float):
        if url.endswith("/api/voa/preview"):
            return 200, fake_json, {}
        if url.endswith("/frame/0"):
            return 200, b"\xff\xd8\xff\xd9", {
                "X-DV-Session-Id": "dv-test-01", "X-DV-Pair-Id": "10",
                "X-DV-Cam0-Seq": "100", "X-DV-Cam1-Seq": "200",
            }
        # cam1 has stale seq 199 instead of 200!
        return 200, b"\xff\xd8\xff\xd9", {
            "X-DV-Session-Id": "dv-test-01", "X-DV-Pair-Id": "10",
            "X-DV-Cam0-Seq": "100", "X-DV-Cam1-Seq": "199",
        }

    st = fetch_board_voa_preview_state("http://mock", max_retries=1, fetcher=mismatch_fetcher)
    assert st["frame_binding_ok"] is False
    assert st["invalid_reason"] == "PAIR_BINDING_MISMATCH"
    assert st["pred_spot_valid"] is False
    assert st["pred_spot_cam0_mm"] is None
    assert st["pred_spot_uv0"] is None and st["pred_spot_uv1"] is None
    assert st["follow_ray_valid"] is False
    assert st["follow_hit_valid"] is False
    assert st["follow_hit_cam0_mm"] is None

    # Verify read-only HTML has no motion control calls or buttons and separates all 3 layers
    html = render_voa_preview_html()
    assert "/api/virtual-spot/follow" not in html
    assert "/api/aa55/" not in html
    assert "POST" not in html
    assert "CAD Ref" in html and "Fixed Spot" in html and "Follow Hit" in html and "P6" in html
    assert "软件预测，非真实光斑" in html


def test_c99_voa_preview_geometry_and_fail_closed_cases(tmp_path: Path):
    """Compile and run direct C99 unit tests on `voa_preview.c` covering all invalidation gates."""
    harness_c = tmp_path / "test_voa_preview_harness.c"
    harness_bin = tmp_path / "test_voa_preview_harness"
    harness_c.write_text(
        r'''
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "dualvisiond/voa_preview.h"

static void make_valid_snap(dv_status_snapshot_t *s, uint64_t seq, uint64_t pair_id) {
    memset(s, 0, sizeof(*s));
    snprintf(s->session_id, sizeof(s->session_id), "dv-unit-01");
    s->seq = seq;
    s->stereo_pair_id = pair_id;
    s->pair_fresh = true;
    s->held = false;
    s->calib_loaded = true;
    s->calib_crc32 = 0x3ace55b1u;
    s->cam0_face_ok = true;
    s->cam1_face_ok = true;
    s->cam0_w = 3840; s->cam0_h = 2160;
    s->cam1_w = 1920; s->cam1_h = 1080;
    s->cam0_ts.v4l2_seq = (uint32_t)(100 + pair_id);
    s->cam1_ts.v4l2_seq = (uint32_t)(200 + pair_id);

    static const double rel3d[15][3] = {
        {-18, -22,  10}, {-42, -22,  16}, { 18, -22,  10}, { 42, -22,  16},
        {  0, -24,   6}, {  0, -10,  -4}, {  0,   4, -14}, {-16,   6,   2},
        { 16,   6,   2}, {-24,  28,   8}, { 24,  28,   8}, {  0,  22,   0},
        {  0,  52,   6}, {-46,   4,  18}, { 46,   4,  18}
    };
    for (unsigned i = 0; i < 15u; ++i) {
        s->nir25.points[i].xyz_cam0_mm[0] = 22.0 + rel3d[i][0];
        s->nir25.points[i].xyz_cam0_mm[1] =  2.0 + rel3d[i][1];
        s->nir25.points[i].xyz_cam0_mm[2] = 560.0 + rel3d[i][2];
        s->nir25.points[i].source = NIR25_SOURCE_TRIANGULATED;
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    nir25_calibration_t cal;
    assert(nir25_calibration_load(argv[1], &cal));

    dv_voa_preview_cfg_t cfg = dv_voa_preview_cfg_default();
    dv_status_snapshot_t s;
    dv_voa_preview_t out;

    /* 1. Default disabled */
    make_valid_snap(&s, 1, 1);
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_DISABLED);
    assert(!out.follow_ray_valid && !out.follow_hit_valid && out.follow_invalid_reason == DV_VOA_PREV_INVALID_DISABLED);

    /* 2. Enabled without explicit CAD -> CAD_UNCONFIGURED */
    cfg.enabled = true;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_CAD_UNCONFIGURED);
    assert(!out.follow_ray_valid && !out.follow_hit_valid && out.follow_invalid_reason == DV_VOA_PREV_INVALID_CAD_UNCONFIGURED);

    /* 3. Valid real stereo P6 + valid surface -> valid fixed hit AND valid software follow ray/hit */
    cfg.cad = dv_voa_preview_cad_v56_panel();
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && out.pred_spot_valid);
    assert(out.follow_ray_valid && out.follow_ray_start_uv_valid && out.follow_hit_valid);
    assert(out.invalid_reason == DV_VOA_PREV_OK && out.follow_invalid_reason == DV_VOA_PREV_OK);
    assert(out.valid_surface_tris > 0);
    assert(fabs(out.pred_spot_cam0_mm[2] - out.p6_cam0_mm[2]) > 0.5);
    assert(out.follow_hit_p6_offset_mm < 1e-3);

    /* 4. Held frame (status_seq increments, held=true, pair_fresh=false) -> MUST clear old pred_spot & follow ray! */
    make_valid_snap(&s, 2, 1);
    s.held = true; s.pair_fresh = false;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.pred_spot_cam0_mm[2] == 0.0);
    assert(!out.follow_ray_valid && !out.follow_hit_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_FRAME_HELD);
    assert(out.follow_invalid_reason == DV_VOA_PREV_INVALID_FRAME_HELD);

    /* 5. Template-filled P6 (source == 2) -> P6_TEMPLATE_FILLED, both pred_spot and follow ray cleared */
    make_valid_snap(&s, 3, 2);
    s.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_TEMPLATE_FILLED;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED);
    assert(!out.follow_ray_valid && !out.follow_hit_valid && out.follow_invalid_reason == DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED);

    /* 6. Missing P6 (source == 0) -> P6_NOT_STEREO */
    make_valid_snap(&s, 4, 3);
    s.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_MISSING;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_P6_NOT_STEREO);
    assert(!out.follow_ray_valid && !out.follow_hit_valid && out.follow_invalid_reason == DV_VOA_PREV_INVALID_P6_NOT_STEREO);

    /* 7. No valid surface (only P6 triangulated) -> follow_ray valid, follow_hit NULL (NEVER substitutes P6!) */
    make_valid_snap(&s, 5, 4);
    for (unsigned i = 0; i < 15u; ++i) {
        if (i != NIR25_P6_NOSE_TIP) s.nir25.points[i].source = NIR25_SOURCE_MISSING;
    }
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && !out.pred_spot_valid);
    assert(out.follow_ray_valid && !out.follow_hit_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_NO_VALID_SURFACE);
    assert(out.follow_invalid_reason == DV_VOA_PREV_INVALID_NO_VALID_SURFACE);

    /* 8. Depth discontinuity (all non-P6 vertices jumped +90 mm) -> DEPTH_DISCONTINUITY, follow_hit NULL */
    make_valid_snap(&s, 6, 5);
    for (unsigned i = 0; i < 15u; ++i) {
        if (i != NIR25_P6_NOSE_TIP) s.nir25.points[i].xyz_cam0_mm[2] += 90.0;
    }
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.depth_rejected_tris > 0);
    assert(out.follow_ray_valid && !out.follow_hit_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY);
    assert(out.follow_invalid_reason == DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY);

    /* 9. Face shifted +250 mm off fixed CAD axis -> fixed CAD misses, software follow ray STILL hits P6! */
    make_valid_snap(&s, 7, 6);
    for (unsigned i = 0; i < 15u; ++i) s.nir25.points[i].xyz_cam0_mm[0] += 250.0;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && !out.pred_spot_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);
    assert(out.follow_ray_valid && out.follow_hit_valid && out.follow_invalid_reason == DV_VOA_PREV_OK);

    /* 10. Occluding triangle placed in front of P6 along follow ray -> first hit MUST be distinct from P6! */
    make_valid_snap(&s, 8, 7);
    /* Pull triangle {4, 0, 5} forward in front of P6 (P6 is at (22, 6, 546)) */
    s.nir25.points[4].xyz_cam0_mm[0] = 22.0; s.nir25.points[4].xyz_cam0_mm[1] = -8.0; s.nir25.points[4].xyz_cam0_mm[2] = 526.0;
    s.nir25.points[0].xyz_cam0_mm[0] =  6.0; s.nir25.points[0].xyz_cam0_mm[1] = 18.0; s.nir25.points[0].xyz_cam0_mm[2] = 526.0;
    s.nir25.points[5].xyz_cam0_mm[0] = 38.0; s.nir25.points[5].xyz_cam0_mm[1] = 18.0; s.nir25.points[5].xyz_cam0_mm[2] = 526.0;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.follow_ray_valid && out.follow_hit_valid);
    assert(out.follow_hit_p6_offset_mm > 15.0);
    assert(out.follow_hit_t_mm < out.follow_p6_dist_mm - 15.0);

    /* 11. Backward fixed CAD ray dir (0, 0, -1) -> fixed CAD misses, software follow ray still points to P6 */
    make_valid_snap(&s, 9, 8);
    cfg.cad.emitter_dir_cam0[2] = -1.0;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);
    assert(out.follow_ray_valid && out.follow_hit_valid);

    printf("ALL_C99_VOA_PREVIEW_TESTS_OK\n");
    return 0;
}
'''
    )
    edge_dir = REPO_ROOT / "edge"
    subprocess.run(
        [
            "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{edge_dir}",
            str(harness_c),
            str(edge_dir / "dualvisiond" / "voa_preview.c"),
            str(edge_dir / "nir25" / "core.c"),
            str(edge_dir / "nir25" / "wire.c"),
            str(edge_dir / "nir25" / "stereo.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
    )
    res = subprocess.run([str(harness_bin), str(CALIB_DVSC)], capture_output=True, text=True, check=True)
    assert "ALL_C99_VOA_PREVIEW_TESTS_OK" in res.stdout


def test_preview_forbids_write_capture_record_while_normal_mode_unchanged(tmp_path: Path):
    """Prove ONLY preview mode blocks write/capture/record POST endpoints; normal mode stays intact."""
    trial_norm = tmp_path / "trial_normal"
    trial_prev = tmp_path / "trial_preview"
    trial_norm.mkdir()
    trial_prev.mkdir()

    # 1. Preview mode: ALL write/capture/record/control POSTs MUST return 403
    port_prev = _free_port()
    p_prev = subprocess.Popen(
        [
            str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC),
            "--trial-dir", str(trial_prev),
            "--voa-preview", "--voa-preview-cad-v56",
            "--port", str(port_prev),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port_prev)
        base_p = f"http://127.0.0.1:{port_prev}"
        write_endpoints = [
            ("/api/trial/snapshot", b'{"snapshot_id":"snap_blocked"}'),
            ("/api/trial/record/start", b'{"session_id":"rec_blocked"}'),
            ("/api/trial/record/mark", b'{"state":"move_start"}'),
            ("/api/trial/record/stop", b'{"action":"seal"}'),
            ("/api/target", b'{"target_id":2}'),
            ("/api/aa55/manual", b'{"active":true,"motor_on":true}'),
            ("/api/aa55/follow", b"stop"),
        ]
        for ep, body in write_endpoints:
            assert _http_post_status(f"{base_p}{ep}", body) == 403, f"Preview mode failed to block POST {ep}"
        assert list(trial_prev.iterdir()) == [], "Preview mode must not write anything into trial_dir"
    finally:
        p_prev.terminate()
        p_prev.wait(timeout=3.0)

    # 2. Normal mode (no --voa-preview): existing endpoints MUST NOT return 403
    port_norm = _free_port()
    p_norm = subprocess.Popen(
        [
            str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC),
            "--trial-dir", str(trial_norm),
            "--port", str(port_norm),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_health(port_norm)
        base_n = f"http://127.0.0.1:{port_norm}"
        assert _http_post_status(f"{base_n}/api/target", b'{"target_id":2}') == 200
        for ep, body in (
            ("/api/trial/snapshot", b'{"snapshot_id":"snap_norm"}'),
            ("/api/trial/record/start", b'{"session_id":"rec_norm"}'),
            ("/api/trial/record/mark", b'{"state":"move_start"}'),
            ("/api/trial/record/stop", b'{"action":"cancel"}'),
        ):
            code = _http_post_status(f"{base_n}{ep}", body)
            assert code != 403, f"Normal mode unexpectedly returned 403 for POST {ep}"
    finally:
        p_norm.terminate()
        p_norm.wait(timeout=3.0)


def test_browser_js_clears_stale_state_and_rejects_late_old_images(tmp_path: Path):
    """Execute the actual <script> from render_voa_preview_html() in Node to verify browser-layer behavior."""
    html = render_voa_preview_html()
    start = html.index("<script>") + len("<script>")
    end = html.index("</script>")
    page_js = html[start:end]

    runner = tmp_path / "browser_regression.mjs"
    runner.write_text(
        r'''
import assert from "node:assert/strict";

function makeCanvas(id) {
  const ops = [];
  const ctx = {
    clearRect: (...a) => ops.push(["clearRect", ...a]),
    drawImage: (...a) => ops.push(["drawImage", ...a]),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    fillText: (txt, ...a) => ops.push(["fillText", txt, ...a]),
    beginPath: () => {},
    closePath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    arc: () => {},
    stroke: () => {},
    fill: () => {},
    save: () => {},
    restore: () => {},
    setLineDash: () => {},
  };
  return { id, width: 640, height: 360, ops, getContext: () => ctx };
}

const elems = {
  cv0: makeCanvas("cv0"),
  cv1: makeCanvas("cv1"),
  "badge-status": { className: "", textContent: "" },
  "badge-synthetic": { style: { display: "none" }, textContent: "合成演示" },
  "lbl-p6": { textContent: "" },
  "leg-p6": { textContent: "" },
  "m-bind": { textContent: "" },
  "m-p6": { textContent: "" },
  "m-fixed": { textContent: "" },
  "m-follow": { textContent: "" },
  "m-reason": { textContent: "" },
  "c0-seq": { textContent: "" },
  "c1-seq": { textContent: "" },
};

globalThis.window = { __VOA_PREVIEW_NO_AUTO_POLL__: true };
globalThis.document = { getElementById: (id) => elems[id] };

const createdImages = [];
globalThis.Image = class FakeImage {
  constructor() {
    this.onload = null;
    this.onerror = null;
    this._src = "";
    createdImages.push(this);
  }
  set src(v) { this._src = v; }
  get src() { return this._src; }
};

let nextFetchImpl = null;
globalThis.fetch = async (...args) => nextFetchImpl(...args);

''' + page_js + r'''

function validPayload(pairId, synthetic) {
  return {
    ok: true,
    read_only: true,
    synthetic,
    frame_binding_ok: true,
    session_id: "dv-js-01",
    stereo_pair_id: pairId,
    cam0_v4l2_seq: 100 + pairId,
    cam1_v4l2_seq: 200 + pairId,
    cam0_size: [3840, 2160],
    cam1_size: [1920, 1080],
    p6_source: 1,
    p6_valid: true,
    p6_cam0_mm: [22.0, 12.0, 546.0],
    p6_uv0: [1900, 1080],
    p6_uv1: [960, 540],
    cad_ref_valid: true,
    cad_ref_cam0_mm: [27.5, 3.1, 546.0],
    cad_ref_uv0: [1950, 1085],
    cad_ref_uv1: [980, 542],
    pred_spot_valid: true,
    pred_spot_cam0_mm: [27.5, 3.1, 558.0],
    pred_spot_uv0: [1948, 1084],
    pred_spot_uv1: [979, 541],
    follow_ray_valid: true,
    follow_ray_start_uv0: [1920, 1060],
    follow_ray_start_uv1: [968, 530],
    follow_hit_valid: true,
    follow_hit_cam0_mm: [22.0, 12.0, 546.0],
    follow_hit_uv0: [1900, 1080],
    follow_hit_uv1: [960, 540],
    follow_hit_p6_offset_mm: 0.0,
    follow_invalid_reason: "NONE",
    valid_surface_tris: 18,
    depth_rejected_tris: 0,
    invalid_reason: "NONE",
    cam0_jpeg_b64: "AAAA",
    cam1_jpeg_b64: "BBBB",
  };
}

function drewFixedSpot(cv) {
  return cv.ops.some((op) => op[0] === "fillText" && op[1] === "Fixed Spot");
}
function drewFollowHit(cv) {
  return cv.ops.some((op) => op[0] === "fillText" && String(op[1]).startsWith("Follow Hit"));
}

// 1. Valid synthetic frame -> shows 合成演示 and never claims 真实双目
nextFetchImpl = async () => ({ ok: true, status: 200, json: async () => validPayload(1, true) });
await pollOnce();
assert.equal(createdImages.length, 2);
createdImages[0].onload();
createdImages[1].onload();
assert.equal(elems["badge-synthetic"].style.display, "inline-block");
assert.ok(elems["lbl-p6"].textContent.includes("合成演示"));
assert.ok(!elems["lbl-p6"].textContent.includes("真实双目"));
assert.ok(drewFixedSpot(elems.cv0) && drewFixedSpot(elems.cv1));
assert.ok(drewFollowHit(elems.cv0) && drewFollowHit(elems.cv1));

// 2. Poll network failure -> clears BOTH canvases and ALL stale metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
nextFetchImpl = async () => { throw new Error("network down"); };
await pollOnce();
assert.ok(elems["badge-status"].textContent.includes("POLL_NETWORK_ERROR"));
assert.equal(elems["m-fixed"].textContent, "null (已清空)");
assert.equal(elems["m-follow"].textContent, "null (已清空)");
assert.equal(elems["m-bind"].textContent, "-- (已清空)");
assert.equal(elems["m-p6"].textContent, "-- (已清空)");
assert.ok(!drewFixedSpot(elems.cv0) && !drewFollowHit(elems.cv0));

// 3. Single JPEG decode failure (cam1 onerror) -> clears BOTH canvases and metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
createdImages.length = 0;
nextFetchImpl = async () => ({ ok: true, status: 200, json: async () => validPayload(2, false) });
await pollOnce();
createdImages[0].onload();
createdImages[1].onerror();
assert.ok(elems["badge-status"].textContent.includes("JPEG_DECODE_FAILED_CAM1"));
assert.equal(elems["m-fixed"].textContent, "null (已清空)");
assert.equal(elems["m-follow"].textContent, "null (已清空)");
assert.ok(!drewFixedSpot(elems.cv0) && !drewFollowHit(elems.cv0));

// 4. Frame-pair mismatch -> clears BOTH canvases and metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
nextFetchImpl = async () => ({
  ok: true, status: 200,
  json: async () => ({ ...validPayload(3, false), frame_binding_ok: false, invalid_reason: "PAIR_BINDING_MISMATCH" }),
});
await pollOnce();
assert.ok(elems["badge-status"].textContent.includes("PAIR_BINDING_MISMATCH"));
assert.equal(elems["m-fixed"].textContent, "null (已清空)");
assert.equal(elems["m-follow"].textContent, "null (已清空)");
assert.ok(!drewFixedSpot(elems.cv0) && !drewFollowHit(elems.cv0));

// 5. Generation guard: late old images from gen A MUST NOT paint back after gen B cleared!
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
createdImages.length = 0;
nextFetchImpl = async () => ({ ok: true, status: 200, json: async () => validPayload(10, false) });
await pollOnce();
const staleImg0 = createdImages[0], staleImg1 = createdImages[1];
// Before stale images load, a newer poll fails and clears the UI
nextFetchImpl = async () => ({ ok: false, status: 503, json: async () => ({}) });
await pollOnce();
assert.ok(elems["badge-status"].textContent.includes("POLL_HTTP_503"));
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
// Now the late old images finish loading -> MUST BE IGNORED!
staleImg0.onload();
staleImg1.onload();
assert.equal(elems.cv0.ops.length, 0, "Late old cam0 image painted over cleared canvas!");
assert.equal(elems.cv1.ops.length, 0, "Late old cam1 image painted over cleared canvas!");
assert.equal(elems["m-fixed"].textContent, "null (已清空)");
assert.equal(elems["m-follow"].textContent, "null (已清空)");
assert.ok(!elems["m-bind"].textContent.includes("pair=10"));

console.log("BROWSER_JS_REGRESSIONS_OK");
''',
        encoding="utf-8",
    )
    res = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)
    assert "BROWSER_JS_REGRESSIONS_OK" in res.stdout


def test_async_slow_encode_pending_overwrite_and_clean_inflight_shutdown():
    """Verify slow background JPEG encode does NOT block tracker, overwrites 1 pending slot,
    preserves exact same-pair binding, and shuts down cleanly with in-flight work."""
    env = dict(os.environ)
    env["DV_VOA_PREVIEW_TEST_DELAY_MS"] = "80"

    def run_mode(extra_flags: list[str]) -> dict:
        port = _free_port()
        proc = subprocess.Popen(
            [
                str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC),
                "--voa-preview", "--voa-preview-cad-v56", *extra_flags,
                "--port", str(port),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
        try:
            _wait_health(port)
            base = f"http://127.0.0.1:{port}"
            t0 = time.monotonic()
            seen_pairs = set()
            seen_status_seqs = set()
            bound_ok = 0
            bound_fail = 0
            last_stats = {}
            while time.monotonic() - t0 < 1.5:
                st = fetch_board_voa_preview_state(base, timeout=1.5, max_retries=2)
                if st.get("frame_binding_ok"):
                    bound_ok += 1
                    seen_pairs.add(st.get("stereo_pair_id"))
                elif st.get("binding_reason") != "NO_PAIRED_IMAGES":
                    bound_fail += 1
                if isinstance(st.get("async_stats"), dict):
                    last_stats = st["async_stats"]
                with urllib.request.urlopen(f"{base}/api/status", timeout=1.0) as r:
                    sd = json.loads(r.read().decode("utf-8"))
                    seen_status_seqs.add(sd.get("seq"))
                time.sleep(0.05)
            elapsed = time.monotonic() - t0
            return {
                "elapsed_s": elapsed,
                "status_seqs": sorted(s for s in seen_status_seqs if s),
                "unique_web_pairs": len(seen_pairs),
                "bound_ok": bound_ok,
                "bound_fail": bound_fail,
                "async_stats": last_stats,
            }
        finally:
            # Terminate while an 80ms background encode may be in-flight -> must exit cleanly
            proc.terminate()
            rc = proc.wait(timeout=3.0)
            assert rc in (0, -15), f"Unexpected exit code on in-flight shutdown: {rc}"

    res_async = run_mode([])
    res_sync = run_mode(["--voa-preview-sync"])

    ast = res_async["async_stats"]
    sst = res_sync["async_stats"]
    assert ast.get("mode") == "async"
    assert sst.get("mode") == "sync"
    assert res_async["bound_ok"] > 0 and res_async["bound_fail"] == 0
    assert ast["dropped_pending"] > 0, f"Expected pending slot overwrites under 80ms slow encode: {ast}"
    assert ast["submitted_pairs"] > ast["published_pairs"] >= 5
    # Async tracker output must be dramatically faster than sync under 80ms encode delay
    async_tracker_frames = res_async["status_seqs"][-1] - res_async["status_seqs"][0]
    sync_tracker_frames = res_sync["status_seqs"][-1] - res_sync["status_seqs"][0]
    assert async_tracker_frames > sync_tracker_frames * 1.6, (
        f"Async tracker ({async_tracker_frames}) should not be blocked like sync ({sync_tracker_frames})"
    )


def test_async_single_cam_encode_failure_publishes_nothing():
    """Verify single-camera encode failure NEVER publishes a partial/mismatched pair."""
    env = dict(os.environ)
    env["DV_VOA_PREVIEW_TEST_FAIL_CAM"] = "1"
    port = _free_port()
    proc = subprocess.Popen(
        [
            str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC),
            "--voa-preview", "--voa-preview-cad-v56", "--port", str(port),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    try:
        _wait_health(port)
        time.sleep(0.35)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/voa/preview", timeout=1.0) as r:
            d = json.loads(r.read().decode("utf-8"))
        assert d["async_stats"]["encode_failures"] > 0
        assert d["async_stats"]["published_pairs"] == 0
        assert d["image_binding"]["available"] is False
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/voa/preview/frame/0", timeout=1.0)
        assert exc.value.code == 503
    finally:
        proc.terminate()
        proc.wait(timeout=3.0)


def test_async_held_drop_clears_immediately_and_discards_late_inflight_job(tmp_path: Path):
    """Direct C99 test: late background encode finishing after a held/drop clear MUST be discarded."""
    harness_c = tmp_path / "test_async_stale_discard.c"
    harness_bin = tmp_path / "test_async_stale_discard"
    harness_c.write_text(
        r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "dualvisiond/http_server.h"

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000L, (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

int main(void) {
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "120", 1);

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = false;

    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);

    uint8_t rgb[64 * 36 * 3];
    memset(rgb, 96, sizeof(rgb));

    /* 1. Submit valid pair 1 (starts 120ms background encode) */
    dv_voa_preview_t p1;
    memset(&p1, 0, sizeof(p1));
    snprintf(p1.session_id, sizeof(p1.session_id), "dv-async-test");
    p1.status_seq = 1;
    p1.stereo_pair_id = 1;
    p1.cam0_v4l2_seq = 101;
    p1.cam1_v4l2_seq = 201;
    p1.pair_fresh = true;
    p1.held = false;
    p1.pred_spot_valid = true;
    p1.pred_spot_cam0_mm[2] = 550.0;
    dv_http_publish_voa_preview(srv, &p1, rgb, 64, 36, rgb, 64, 36);

    /* 2. Wait 25ms so worker picks up pair 1 into inflight, then send held/drop clear */
    sleep_ms(25);
    dv_voa_preview_t p_drop;
    memset(&p_drop, 0, sizeof(p_drop));
    snprintf(p_drop.session_id, sizeof(p_drop.session_id), "dv-async-test");
    p_drop.status_seq = 2;
    p_drop.stereo_pair_id = 1;
    p_drop.pair_fresh = false;
    p_drop.held = true;
    p_drop.pred_spot_valid = false;
    p_drop.invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_FRAME_HELD;
    dv_http_publish_voa_preview(srv, &p_drop, NULL, 0, 0, NULL, 0, 0);

    /* 3. Wait 160ms so late pair 1 finishes encoding; verify it was DISCARDED via HTTP */
    sleep_ms(160);
    int port = dv_http_bound_port(srv);
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "curl -sS http://127.0.0.1:%d/api/voa/preview", port);
    FILE *fp = popen(cmd, "r");
    assert(fp != NULL);
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    buf[n] = '\0';
    pclose(fp);

    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"available\":false") != NULL);
    assert(strstr(buf, "\"published_pairs\":0") != NULL);
    assert(strstr(buf, "\"discarded_stale\":1") != NULL);

    /* 4. Submit another pair and immediately stop while in-flight -> clean teardown */
    p1.status_seq = 3;
    p1.stereo_pair_id = 2;
    dv_http_publish_voa_preview(srv, &p1, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(15);
    dv_http_stop(srv);
    printf("ASYNC_STALE_DISCARD_AND_SHUTDOWN_OK\n");
    return 0;
}
'''
    )
    edge_dir = REPO_ROOT / "edge"
    subprocess.run(
        [
            "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
            f"-I{edge_dir}",
            str(harness_c),
            str(edge_dir / "dualvisiond" / "http_server.c"),
            str(edge_dir / "dualvisiond" / "v4l2_stereo.c"),
            str(edge_dir / "dv_jpeg.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
    )
    res = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=True)
    assert "ASYNC_STALE_DISCARD_AND_SHUTDOWN_OK" in res.stdout


def test_sync_and_async_valid_to_invalid_transitions_never_retain_stale_spot_or_mix_images(tmp_path: Path):
    """Cover BOTH sync and async modes for valid -> (single-cam fail / no-hit / P6 drop).
    Verifies:
    - Old pred_spot never lingers;
    - When new paired images are not ready yet, old images are atomically invalidated
      (new status is NEVER paired with old images);
    - Late in-flight valid jobs cannot repaint pred_spot back.
    """
    harness_c = tmp_path / "test_invalidation_transitions.c"
    harness_bin = tmp_path / "test_invalidation_transitions"
    harness_c.write_text(
        r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "dualvisiond/http_server.h"

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000L, (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

static void fetch_preview(int port, char *buf, size_t cap) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "curl -sS http://127.0.0.1:%d/api/voa/preview", port);
    FILE *fp = popen(cmd, "r");
    assert(fp != NULL);
    size_t n = fread(buf, 1, cap - 1, fp);
    buf[n] = '\0';
    pclose(fp);
}

static dv_voa_preview_t make_prev(uint64_t seq, uint64_t pair, bool valid_spot, uint8_t reason) {
    dv_voa_preview_t p;
    memset(&p, 0, sizeof(p));
    snprintf(p.session_id, sizeof(p.session_id), "dv-inv-test");
    p.status_seq = seq;
    p.stereo_pair_id = pair;
    p.cam0_v4l2_seq = (uint32_t)(100 + pair);
    p.cam1_v4l2_seq = (uint32_t)(200 + pair);
    p.pair_fresh = (reason != (uint8_t)DV_VOA_PREV_INVALID_FRAME_HELD);
    p.held = (reason == (uint8_t)DV_VOA_PREV_INVALID_FRAME_HELD);
    p.pred_spot_valid = valid_spot;
    if (valid_spot) {
        p.pred_spot_cam0_mm[0] = 27.5;
        p.pred_spot_cam0_mm[1] = 3.1;
        p.pred_spot_cam0_mm[2] = 555.0;
        p.pred_spot_uv0[0] = 1900.0; p.pred_spot_uv0[1] = 1080.0;
        p.pred_spot_uv1[0] = 960.0;  p.pred_spot_uv1[1] = 540.0;
    }
    p.invalid_reason = reason;
    return p;
}

static void run_case(bool sync_mode) {
    uint8_t rgb[64 * 36 * 3];
    memset(rgb, 80, sizeof(rgb));
    char buf[4096];

    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = sync_mode;
    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);

    /* Case A: Valid pair 1 -> Pair 2 single-cam encode failure */
    dv_voa_preview_t p1 = make_prev(1, 1, true, (uint8_t)DV_VOA_PREV_OK);
    dv_http_publish_voa_preview(srv, &p1, rgb, 64, 36, rgb, 64, 36);
    if (!sync_mode) sleep_ms(40);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);

    setenv("DV_VOA_PREVIEW_TEST_FAIL_CAM", "1", 1);
    dv_voa_preview_t p2 = make_prev(2, 2, true, (uint8_t)DV_VOA_PREV_OK);
    dv_http_publish_voa_preview(srv, &p2, rgb, 64, 36, rgb, 64, 36);
    if (!sync_mode) sleep_ms(40);
    fetch_preview(port, buf, sizeof(buf));
    /* Old pred_spot & old images MUST be invalidated on encode failure */
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"available\":false") != NULL);
    assert(strstr(buf, "\"encode_failures\":1") != NULL);
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    /* Case B: Valid pair 3 -> Pair 4 NO_FORWARD_INTERSECTION (no mixed new status + old images!) */
    dv_voa_preview_t p3 = make_prev(3, 3, true, (uint8_t)DV_VOA_PREV_OK);
    dv_http_publish_voa_preview(srv, &p3, rgb, 64, 36, rgb, 64, 36);
    if (!sync_mode) sleep_ms(40);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);

    if (!sync_mode) setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "100", 1);
    dv_voa_preview_t p4 = make_prev(4, 4, false, (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);
    dv_http_publish_voa_preview(srv, &p4, rgb, 64, 36, rgb, 64, 36);
    if (!sync_mode) {
        /* Immediately before pair 4 finishes encoding: old images MUST be invalidated (available=false) */
        sleep_ms(15);
        fetch_preview(port, buf, sizeof(buf));
        assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
        assert(strstr(buf, "\"invalid_reason\":\"NO_FORWARD_INTERSECTION\"") != NULL);
        assert(strstr(buf, "\"available\":false") != NULL);
        /* After pair 4 finishes encoding: available=true with pair 4's own images, pred_spot still false */
        sleep_ms(140);
    }
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"invalid_reason\":\"NO_FORWARD_INTERSECTION\"") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-inv-test\",\"stereo_pair_id\":4") != NULL);

    /* Case C (Async late-job guard + target recovery):
     * 1) Valid pair 5 in-flight -> Pair 6 P6_NOT_STEREO arrives -> late pair 5 discarded, pair 6 publishes with pred_spot=false!
     * 2) Consecutive no-hit pairs (7, 8, 9, 10) under slow 70ms encode -> MUST keep publishing paired images with zero stale discards!
     * 3) Target returns on pair 11 (valid) -> restores pred_spot=true ONLY with pair 11's own images! */
    if (!sync_mode) {
        setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "120", 1);
        dv_voa_preview_t p5 = make_prev(5, 5, true, (uint8_t)DV_VOA_PREV_OK);
        dv_http_publish_voa_preview(srv, &p5, rgb, 64, 36, rgb, 64, 36);
        sleep_ms(20); /* pair 5 now in-flight */
        dv_voa_preview_t p6 = make_prev(6, 6, false, (uint8_t)DV_VOA_PREV_INVALID_P6_NOT_STEREO);
        dv_http_publish_voa_preview(srv, &p6, rgb, 64, 36, rgb, 64, 36);
        /* Wait for both pair 5 (late valid -> discarded) and pair 6 (no-hit -> published) */
        sleep_ms(280);
        fetch_preview(port, buf, sizeof(buf));
        assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
        assert(strstr(buf, "\"invalid_reason\":\"P6_NOT_STEREO\"") != NULL);
        assert(strstr(buf, "\"discarded_stale\":1") != NULL);
        assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-inv-test\",\"stereo_pair_id\":6") != NULL);

        /* Consecutive fresh no-hit pairs (7..10) under 65ms slow encode: MUST publish paired images with 0 extra stale discards */
        setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "65", 1);
        for (uint64_t k = 7; k <= 10; ++k) {
            dv_voa_preview_t pk = make_prev(k, k, false, (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);
            dv_http_publish_voa_preview(srv, &pk, rgb, 64, 36, rgb, 64, 36);
            sleep_ms(40);
        }
        sleep_ms(160);
        fetch_preview(port, buf, sizeof(buf));
        assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
        assert(strstr(buf, "\"available\":true") != NULL);
        assert(strstr(buf, "\"discarded_stale\":1") != NULL); /* still 1! consecutive no-hit pairs were NOT canceled */
        assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-inv-test\",\"stereo_pair_id\":10") != NULL);

        /* Target returns on pair 11: restores pred_spot_valid=true ONLY with pair 11's own paired images */
        dv_voa_preview_t p11 = make_prev(11, 11, true, (uint8_t)DV_VOA_PREV_OK);
        dv_http_publish_voa_preview(srv, &p11, rgb, 64, 36, rgb, 64, 36);
        sleep_ms(120);
        fetch_preview(port, buf, sizeof(buf));
        assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);
        assert(strstr(buf, "\"available\":true") != NULL);
        assert(strstr(buf, "\"stereo_pair_id\":11") != NULL);
        assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-inv-test\",\"stereo_pair_id\":11") != NULL);
    }

    dv_http_stop(srv);
}

typedef struct sync_pub_arg {
    dv_http_server_t *srv;
    dv_voa_preview_t prev;
    uint8_t rgb[64 * 36 * 3];
} sync_pub_arg_t;

static void *sync_pub_thread(void *arg) {
    sync_pub_arg_t *a = (sync_pub_arg_t *)arg;
    dv_http_publish_voa_preview(a->srv, &a->prev, a->rgb, 64, 36, a->rgb, 64, 36);
    return NULL;
}

static void run_sync_concurrent_pre_clear_case(void) {
    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = true;
    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);
    char buf[4096];

    sync_pub_arg_t arg;
    memset(&arg, 0, sizeof(arg));
    arg.srv = srv;
    memset(arg.rgb, 90, sizeof(arg.rgb));

    /* 1. Publish valid pair 1 */
    arg.prev = make_prev(1, 1, true, (uint8_t)DV_VOA_PREV_OK);
    dv_http_publish_voa_preview(srv, &arg.prev, arg.rgb, 64, 36, arg.rgb, 64, 36);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);

    /* 2. Submit invalid pair 2 with slow 160ms sync encode on a worker thread */
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "160", 1);
    arg.prev = make_prev(2, 2, false, (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);
    pthread_t th;
    assert(pthread_create(&th, NULL, sync_pub_thread, &arg) == 0);

    /* 3. Mid-encode concurrent GET MUST see available=false & pred_spot_valid=false */
    sleep_ms(30);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"available\":false") != NULL);
    assert(strstr(buf, "\"invalid_reason\":\"NO_FORWARD_INTERSECTION\"") != NULL);

    /* 4. After slow sync encode completes: pair 2 published with pred_spot_valid=false (old overlay never restored) */
    pthread_join(th, NULL);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"invalid_reason\":\"NO_FORWARD_INTERSECTION\"") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-inv-test\",\"stereo_pair_id\":2") != NULL);

    dv_http_stop(srv);
}

int main(void) {
    run_case(true);   /* sync */
    run_case(false);  /* async */
    run_sync_concurrent_pre_clear_case();
    printf("SYNC_AND_ASYNC_INVALIDATION_OK\n");
    return 0;
}
'''
    )
    edge_dir = REPO_ROOT / "edge"
    subprocess.run(
        [
            "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
            f"-I{edge_dir}",
            str(harness_c),
            str(edge_dir / "dualvisiond" / "http_server.c"),
            str(edge_dir / "dualvisiond" / "v4l2_stereo.c"),
            str(edge_dir / "dv_jpeg.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
    )
    res = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=True)
    assert "SYNC_AND_ASYNC_INVALIDATION_OK" in res.stdout


def test_software_follow_ray_async_drop_no_resurrection_and_new_pair_recovery(tmp_path: Path):
    """Verify software follow ray async lifecycle:
    1. Consecutive live follow frames (pred_spot_valid=false, follow_ray_valid=true, follow_hit_valid=true)
       publish smoothly without self-cancellation.
    2. P6 drop while a valid follow frame is slow-encoding immediately clears live overlay and discards
       the late follow job (never resurrects old follow ray/hit).
    3. Target return recovers ONLY with the new pair's images and overlay.
    """
    harness_c = tmp_path / "test_follow_ray_async.c"
    harness_bin = tmp_path / "test_follow_ray_async"
    harness_c.write_text(
        r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dualvisiond/http_server.h"

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000L, (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

static void fetch_preview(int port, char *buf, size_t cap) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "curl -sS http://127.0.0.1:%d/api/voa/preview", port);
    FILE *fp = popen(cmd, "r");
    assert(fp != NULL);
    size_t n = fread(buf, 1, cap - 1, fp);
    buf[n] = '\0';
    pclose(fp);
}

static dv_voa_preview_t make_follow_prev(uint64_t seq, uint64_t pair, bool follow_ok, bool hit_ok) {
    dv_voa_preview_t p;
    memset(&p, 0, sizeof(p));
    snprintf(p.session_id, sizeof(p.session_id), "dv-follow-async");
    p.status_seq = seq;
    p.stereo_pair_id = pair;
    p.cam0_v4l2_seq = (uint32_t)(100 + pair);
    p.cam1_v4l2_seq = (uint32_t)(200 + pair);
    p.pair_fresh = true;
    p.held = false;
    /* Fixed CAD misses face while software follow tracks P6 */
    p.pred_spot_valid = false;
    p.invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
    p.follow_ray_valid = follow_ok;
    p.follow_hit_valid = follow_ok && hit_ok;
    if (follow_ok) {
        p.p6_valid = true;
        p.p6_source = 1;
        p.p6_cam0_mm[0] = 120.0; p.p6_cam0_mm[1] = 10.0; p.p6_cam0_mm[2] = 540.0;
        p.follow_ray_origin_cam0_mm[0] = 27.5; p.follow_ray_origin_cam0_mm[1] = 3.1; p.follow_ray_origin_cam0_mm[2] = -2.4;
        p.follow_ray_dir_cam0[0] = 0.168; p.follow_ray_dir_cam0[1] = 0.012; p.follow_ray_dir_cam0[2] = 0.985;
        p.follow_p6_dist_mm = 550.0;
        if (hit_ok) {
            p.follow_hit_cam0_mm[0] = 120.0; p.follow_hit_cam0_mm[1] = 10.0; p.follow_hit_cam0_mm[2] = 540.0;
            p.follow_hit_t_mm = 550.0;
            p.follow_invalid_reason = (uint8_t)DV_VOA_PREV_OK;
        } else {
            p.follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_VALID_SURFACE;
        }
    } else {
        p.follow_invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_P6_NOT_STEREO;
    }
    return p;
}

int main(void) {
    uint8_t rgb[64 * 36 * 3];
    memset(rgb, 72, sizeof(rgb));
    char buf[4096];

    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = false;
    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);

    /* 1. Consecutive live follow frames (pred_spot=false, follow_ray=true, follow_hit=true)
     * MUST NOT cancel each other! */
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "45", 1);
    for (uint64_t k = 1; k <= 3; ++k) {
        dv_voa_preview_t pk = make_follow_prev(k, k, true, true);
        dv_http_publish_voa_preview(srv, &pk, rgb, 64, 36, rgb, 64, 36);
        sleep_ms(60);
    }
    sleep_ms(60);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"discarded_stale\":0") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":3") != NULL);

    /* 2. Start slow encode on valid follow pair 4, then drop P6 on pair 5 -> immediate clear + discard pair 4 */
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "120", 1);
    dv_voa_preview_t p4 = make_follow_prev(4, 4, true, true);
    dv_http_publish_voa_preview(srv, &p4, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(25);
    dv_voa_preview_t p5 = make_follow_prev(5, 5, false, false);
    dv_http_publish_voa_preview(srv, &p5, rgb, 64, 36, rgb, 64, 36);

    /* Immediately cleared */
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"follow_ray_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":false") != NULL);
    assert(strstr(buf, "\"available\":false") != NULL);

    /* After pair 4's slow encode finishes: pair 4 was discarded, pair 5 published with follow=false */
    sleep_ms(260);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"follow_ray_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":false") != NULL);
    assert(strstr(buf, "\"discarded_stale\":1") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":5") != NULL);

    /* 3. Target returns on pair 6 -> recovers ONLY with pair 6 */
    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    dv_voa_preview_t p6 = make_follow_prev(6, 6, true, true);
    dv_http_publish_voa_preview(srv, &p6, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(60);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":6") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-follow-async\",\"stereo_pair_id\":6") != NULL);

    dv_http_stop(srv);
    printf("FOLLOW_RAY_ASYNC_LIFECYCLE_OK\n");
    return 0;
}
'''
    )
    edge_dir = REPO_ROOT / "edge"
    subprocess.run(
        [
            "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
            f"-I{edge_dir}",
            str(harness_c),
            str(edge_dir / "dualvisiond" / "http_server.c"),
            str(edge_dir / "dualvisiond" / "v4l2_stereo.c"),
            str(edge_dir / "dv_jpeg.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
    )
    res = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=True)
    assert "FOLLOW_RAY_ASYNC_LIFECYCLE_OK" in res.stdout


def test_slow_encode_alternating_fixed_spot_keeps_images_and_follow_ray_live(tmp_path: Path):
    """Under slow encoding, alternating fixed CAD spot hit/miss while P6 & software follow ray
    stay continuously valid MUST:
    - Clear ONLY the invalid fixed CAD spot (pred_spot_valid=false);
    - Keep same-pair dual images (available=true) and valid follow ray/hit live;
    - Never allow a late-arriving old fixed CAD spot to resurrect.
    """
    harness_c = tmp_path / "test_alt_fixed_spot.c"
    harness_bin = tmp_path / "test_alt_fixed_spot"
    harness_c.write_text(
        r'''
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dualvisiond/http_server.h"

static void sleep_ms(long ms) {
    struct timespec ts = {ms / 1000L, (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

static void fetch_preview(int port, char *buf, size_t cap) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "curl -sS http://127.0.0.1:%d/api/voa/preview", port);
    FILE *fp = popen(cmd, "r");
    assert(fp != NULL);
    size_t n = fread(buf, 1, cap - 1, fp);
    buf[n] = '\0';
    pclose(fp);
}

static dv_voa_preview_t make_alt_prev(uint64_t pair, bool fixed_hit) {
    dv_voa_preview_t p;
    memset(&p, 0, sizeof(p));
    snprintf(p.session_id, sizeof(p.session_id), "dv-alt-fixed");
    p.status_seq = pair;
    p.stereo_pair_id = pair;
    p.cam0_v4l2_seq = (uint32_t)(100 + pair);
    p.cam1_v4l2_seq = (uint32_t)(200 + pair);
    p.pair_fresh = true;
    p.held = false;
    p.p6_valid = true;
    p.p6_source = 1;
    p.p6_cam0_mm[0] = 35.0; p.p6_cam0_mm[1] = 4.0; p.p6_cam0_mm[2] = 550.0;
    p.pred_spot_valid = fixed_hit;
    if (fixed_hit) {
        p.pred_spot_cam0_mm[0] = 27.5; p.pred_spot_cam0_mm[1] = 3.1; p.pred_spot_cam0_mm[2] = 556.0;
        p.pred_spot_uv0[0] = 1920.0; p.pred_spot_uv0[1] = 1080.0;
        p.pred_spot_uv1[0] = 960.0;  p.pred_spot_uv1[1] = 540.0;
        p.pred_spot_t_mm = 558.4;
        p.invalid_reason = (uint8_t)DV_VOA_PREV_OK;
    } else {
        p.invalid_reason = (uint8_t)DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION;
    }
    /* P6 & software follow ray stay continuously valid across all pairs */
    p.follow_ray_valid = true;
    p.follow_hit_valid = true;
    p.follow_ray_origin_cam0_mm[0] = 27.5; p.follow_ray_origin_cam0_mm[1] = 3.1; p.follow_ray_origin_cam0_mm[2] = -2.4;
    p.follow_ray_dir_cam0[0] = 0.0136; p.follow_ray_dir_cam0[1] = 0.0016; p.follow_ray_dir_cam0[2] = 0.9999;
    p.follow_p6_dist_mm = 552.5;
    p.follow_hit_cam0_mm[0] = 35.0; p.follow_hit_cam0_mm[1] = 4.0; p.follow_hit_cam0_mm[2] = 550.0;
    p.follow_hit_t_mm = 552.5;
    p.follow_invalid_reason = (uint8_t)DV_VOA_PREV_OK;
    return p;
}

typedef struct sync_arg {
    dv_http_server_t *srv;
    dv_voa_preview_t prev;
    uint8_t rgb[64 * 36 * 3];
} sync_arg_t;

static void *sync_worker(void *arg) {
    sync_arg_t *a = (sync_arg_t *)arg;
    dv_http_publish_voa_preview(a->srv, &a->prev, a->rgb, 64, 36, a->rgb, 64, 36);
    return NULL;
}

static void run_async_test(void) {
    uint8_t rgb[64 * 36 * 3];
    memset(rgb, 88, sizeof(rgb));
    char buf[4096];

    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = false;
    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);

    /* 1. Publish Pair 1 (fixed hit + follow valid) */
    dv_voa_preview_t p1 = make_alt_prev(1, true);
    dv_http_publish_voa_preview(srv, &p1, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(40);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);

    /* 2. Slow encode: Pair 2 (fixed hit) enters inflight, then Pair 3 (fixed miss, follow valid) arrives */
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "110", 1);
    dv_voa_preview_t p2 = make_alt_prev(2, true);
    dv_http_publish_voa_preview(srv, &p2, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(25);
    dv_voa_preview_t p3 = make_alt_prev(3, false);
    dv_http_publish_voa_preview(srv, &p3, rgb, 64, 36, rgb, 64, 36);

    /* Immediately after Pair 3 submits: ONLY fixed spot is cleared; Pair 1 images & follow ray STAY LIVE! */
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":1") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-alt-fixed\",\"stereo_pair_id\":1") != NULL);

    /* Wait for late Pair 2 to finish -> MUST be discarded (no fixed spot resurrection); images & follow stay live */
    sleep_ms(115);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"discarded_stale\":1") != NULL);

    /* Wait for Pair 3 to finish -> Pair 3 published with fixed=false, follow=true, available=true */
    sleep_ms(140);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":3") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-alt-fixed\",\"stereo_pair_id\":3") != NULL);

    /* 3. Alternate again: Pair 4 (fixed hit) -> Pair 5 (fixed miss) */
    dv_voa_preview_t p4 = make_alt_prev(4, true);
    dv_http_publish_voa_preview(srv, &p4, rgb, 64, 36, rgb, 64, 36);
    sleep_ms(140);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":4") != NULL);

    dv_voa_preview_t p5 = make_alt_prev(5, false);
    dv_http_publish_voa_preview(srv, &p5, rgb, 64, 36, rgb, 64, 36);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":4") != NULL);

    dv_http_stop(srv);
}

static void run_sync_test(void) {
    unsetenv("DV_VOA_PREVIEW_TEST_DELAY_MS");
    unsetenv("DV_VOA_PREVIEW_TEST_FAIL_CAM");

    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    cfg.voa_preview_enabled = true;
    cfg.voa_preview_sync = true;
    dv_http_server_t *srv = dv_http_start(&cfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);
    char buf[4096];

    sync_arg_t arg;
    memset(&arg, 0, sizeof(arg));
    arg.srv = srv;
    memset(arg.rgb, 92, sizeof(arg.rgb));

    /* Pair 1: fixed hit + follow valid */
    arg.prev = make_alt_prev(1, true);
    dv_http_publish_voa_preview(srv, &arg.prev, arg.rgb, 64, 36, arg.rgb, 64, 36);

    /* Pair 2: fixed miss + follow valid under slow 140ms sync encode */
    setenv("DV_VOA_PREVIEW_TEST_DELAY_MS", "140", 1);
    arg.prev = make_alt_prev(2, false);
    pthread_t th;
    assert(pthread_create(&th, NULL, sync_worker, &arg) == 0);

    sleep_ms(30);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":1") != NULL);
    assert(strstr(buf, "\"image_binding\":{\"available\":true,\"session_id\":\"dv-alt-fixed\",\"stereo_pair_id\":1") != NULL);

    pthread_join(th, NULL);
    fetch_preview(port, buf, sizeof(buf));
    assert(strstr(buf, "\"pred_spot_valid\":false") != NULL);
    assert(strstr(buf, "\"follow_ray_valid\":true") != NULL);
    assert(strstr(buf, "\"follow_hit_valid\":true") != NULL);
    assert(strstr(buf, "\"available\":true") != NULL);
    assert(strstr(buf, "\"stereo_pair_id\":2") != NULL);

    dv_http_stop(srv);
}

int main(void) {
    run_async_test();
    run_sync_test();
    printf("ALT_FIXED_SPOT_REGRESSION_OK\n");
    return 0;
}
'''
    )
    edge_dir = REPO_ROOT / "edge"
    subprocess.run(
        [
            "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
            f"-I{edge_dir}",
            str(harness_c),
            str(edge_dir / "dualvisiond" / "http_server.c"),
            str(edge_dir / "dualvisiond" / "v4l2_stereo.c"),
            str(edge_dir / "dv_jpeg.c"),
            "-lm", "-o", str(harness_bin),
        ],
        check=True,
    )
    res = subprocess.run([str(harness_bin)], capture_output=True, text=True, check=True)
    assert "ALT_FIXED_SPOT_REGRESSION_OK" in res.stdout





