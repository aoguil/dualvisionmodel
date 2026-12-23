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
        assert state["invalid_reason"] == "NONE"
        assert state["cam0_jpeg_b64"] and state["cam1_jpeg_b64"]
        # P6, CAD Ref, and Pred Spot must be distinct coordinates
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

    # Verify read-only HTML has no motion control calls or buttons
    html = render_voa_preview_html()
    assert "/api/virtual-spot/follow" not in html
    assert "/api/aa55/" not in html
    assert "POST" not in html
    assert "CAD Ref" in html and "Pred Spot" in html and "P6" in html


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

    /* 2. Enabled without explicit CAD -> CAD_UNCONFIGURED */
    cfg.enabled = true;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_CAD_UNCONFIGURED);

    /* 3. Valid real stereo P6 + valid surface -> valid hit distinct from P6 & CAD ref */
    cfg.cad = dv_voa_preview_cad_v56_panel();
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && out.pred_spot_valid);
    assert(out.invalid_reason == DV_VOA_PREV_OK);
    assert(out.valid_surface_tris > 0);
    assert(fabs(out.pred_spot_cam0_mm[2] - out.p6_cam0_mm[2]) > 0.5);

    /* 4. Held frame (status_seq increments, held=true, pair_fresh=false) -> MUST clear old pred_spot! */
    make_valid_snap(&s, 2, 1);
    s.held = true; s.pair_fresh = false;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.pred_spot_cam0_mm[2] == 0.0);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_FRAME_HELD);

    /* 5. Template-filled P6 (source == 2) -> P6_TEMPLATE_FILLED, pred_spot cleared */
    make_valid_snap(&s, 3, 2);
    s.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_TEMPLATE_FILLED;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED);

    /* 6. Missing P6 (source == 0) -> P6_NOT_STEREO */
    make_valid_snap(&s, 4, 3);
    s.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_MISSING;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_P6_NOT_STEREO);

    /* 7. No valid surface (only P6 triangulated) -> NO_VALID_SURFACE; cad_ref valid, pred_spot NULL */
    make_valid_snap(&s, 5, 4);
    for (unsigned i = 0; i < 15u; ++i) {
        if (i != NIR25_P6_NOSE_TIP) s.nir25.points[i].source = NIR25_SOURCE_MISSING;
    }
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && !out.pred_spot_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_NO_VALID_SURFACE);

    /* 8. Depth discontinuity (all non-P6 vertices jumped +90 mm) -> DEPTH_DISCONTINUITY */
    make_valid_snap(&s, 6, 5);
    for (unsigned i = 0; i < 15u; ++i) {
        if (i != NIR25_P6_NOSE_TIP) s.nir25.points[i].xyz_cam0_mm[2] += 90.0;
    }
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.depth_rejected_tris > 0);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY);

    /* 9. No forward intersection (face shifted far right +250 mm) -> NO_FORWARD_INTERSECTION */
    make_valid_snap(&s, 7, 6);
    for (unsigned i = 0; i < 15u; ++i) s.nir25.points[i].xyz_cam0_mm[0] += 250.0;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(out.p6_valid && out.cad_ref_valid && !out.pred_spot_valid);
    assert(out.invalid_reason == DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);

    /* 10. Backward ray dir (0, 0, -1) -> NO_FORWARD_INTERSECTION */
    make_valid_snap(&s, 8, 7);
    cfg.cad.emitter_dir_cam0[2] = -1.0;
    dv_voa_preview_eval(&cfg, &cal, &s, &out);
    assert(!out.pred_spot_valid && out.invalid_reason == DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION);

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
  "m-ref": { textContent: "" },
  "m-spot": { textContent: "" },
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
    valid_surface_tris: 18,
    depth_rejected_tris: 0,
    invalid_reason: "NONE",
    cam0_jpeg_b64: "AAAA",
    cam1_jpeg_b64: "BBBB",
  };
}

function drewPredSpot(cv) {
  return cv.ops.some((op) => op[0] === "fillText" && op[1] === "Pred Spot");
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
assert.ok(drewPredSpot(elems.cv0) && drewPredSpot(elems.cv1));

// 2. Poll network failure -> clears BOTH canvases and ALL stale metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
nextFetchImpl = async () => { throw new Error("network down"); };
await pollOnce();
assert.ok(elems["badge-status"].textContent.includes("POLL_NETWORK_ERROR"));
assert.equal(elems["m-spot"].textContent, "null (已清空)");
assert.equal(elems["m-bind"].textContent, "-- (已清空)");
assert.equal(elems["m-p6"].textContent, "-- (已清空)");
assert.ok(!drewPredSpot(elems.cv0) && !drewPredSpot(elems.cv1));

// 3. Single JPEG decode failure (cam1 onerror) -> clears BOTH canvases and metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
createdImages.length = 0;
nextFetchImpl = async () => ({ ok: true, status: 200, json: async () => validPayload(2, false) });
await pollOnce();
createdImages[0].onload();
createdImages[1].onerror();
assert.ok(elems["badge-status"].textContent.includes("JPEG_DECODE_FAILED_CAM1"));
assert.equal(elems["m-spot"].textContent, "null (已清空)");
assert.ok(!drewPredSpot(elems.cv0) && !drewPredSpot(elems.cv1));

// 4. Frame-pair mismatch -> clears BOTH canvases and metrics
elems.cv0.ops.length = 0; elems.cv1.ops.length = 0;
nextFetchImpl = async () => ({
  ok: true, status: 200,
  json: async () => ({ ...validPayload(3, false), frame_binding_ok: false, invalid_reason: "PAIR_BINDING_MISMATCH" }),
});
await pollOnce();
assert.ok(elems["badge-status"].textContent.includes("PAIR_BINDING_MISMATCH"));
assert.equal(elems["m-spot"].textContent, "null (已清空)");
assert.ok(!drewPredSpot(elems.cv0) && !drewPredSpot(elems.cv1));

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
assert.equal(elems["m-spot"].textContent, "null (已清空)");
assert.ok(!elems["m-bind"].textContent.includes("pair=10"));

console.log("BROWSER_JS_REGRESSIONS_OK");
''',
        encoding="utf-8",
    )
    res = subprocess.run(["node", str(runner)], capture_output=True, text=True, check=True)
    assert "BROWSER_JS_REGRESSIONS_OK" in res.stdout

