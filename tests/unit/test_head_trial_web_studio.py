"""Comprehensive C daemon + Python Web Studio tests for the Head Profile Trial workflow."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from dualvision.calibration import (
    CameraIntrinsics,
    StereoCalibration,
    epipolar_matrices,
    save_calibration,
    save_calibration_bin,
)
from dualvision.capture import (
    CameraFrame,
    StereoFramePair,
    demosaic_and_normalize_raw10,
    pack_rkcif_raw10,
    unpack_rkcif_raw10,
)
from dualvision.head_profile_trial import run_head_profile_trial
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.head_trial_studio import HeadTrialManager
from dualvision.personal_skull import (
    DEFAULT_SKULL_TEMPLATE,
    POSE_BINS,
    StereoSkullObservation,
    enroll_personal_skull,
)
from dualvision.web_studio import StudioSession, create_studio_server

ROOT = Path(__file__).resolve().parents[2]
EDGE_DIR = ROOT / "edge"
DV_DIR = EDGE_DIR / "dualvisiond"

HOST_CC = [
    "clang", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread",
    f"-I{EDGE_DIR}",
]

TRIAL_HARNESS_C = r"""
#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dualvisiond/http_server.h"

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

static void pack_pattern_raw10(uint8_t *dst, int w, int h, int stride, uint16_t base_val, bool mark_top_left) {
    memset(dst, 0, (size_t)h * (size_t)stride);
    for (int y = 0; y < h; ++y) {
        uint8_t *row = dst + (size_t)y * (size_t)stride;
        for (int x = 0; x < w; x += 4) {
            uint16_t p[4];
            for (int k = 0; k < 4; ++k) {
                int xx = x + k;
                bool bright = mark_top_left ? (xx < w / 4 && y < h / 4) : (xx >= (3 * w) / 4 && y >= (3 * h) / 4);
                p[k] = bright ? 920u : (uint16_t)((base_val + (xx & 31) + (y & 31)) & 1023u);
            }
            size_t off = (size_t)(x / 4) * 5u;
            row[off + 0] = (uint8_t)(p[0] & 0xFFu);
            row[off + 1] = (uint8_t)(((p[0] >> 8) & 0x03u) | ((p[1] & 0x3Fu) << 2));
            row[off + 2] = (uint8_t)(((p[1] >> 6) & 0x0Fu) | ((p[2] & 0x0Fu) << 4));
            row[off + 3] = (uint8_t)(((p[2] >> 4) & 0x3Fu) | ((p[3] & 0x03u) << 6));
            row[off + 4] = (uint8_t)((p[3] >> 2) & 0xFFu);
        }
    }
}

int main(int argc, char **argv) {
    dv_http_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.bind_host, sizeof(cfg.bind_host), "127.0.0.1");
    cfg.port = 0;
    if (argc > 1 && argv[1][0] != '\0') {
        snprintf(cfg.trial_dir, sizeof(cfg.trial_dir), "%s", argv[1]);
    }

    dv_http_server_t *srv = dv_http_start(&cfg);
    if (!srv) {
        fprintf(stderr, "dv_http_start failed\n");
        return 1;
    }

    const int w0 = 64, h0 = 48, stride0 = 256;
    const int w1 = 48, h1 = 36, stride1 = 256;
    uint8_t *raw0 = (uint8_t *)malloc((size_t)h0 * (size_t)stride0);
    uint8_t *raw1 = (uint8_t *)malloc((size_t)h1 * (size_t)stride1);
    uint8_t *prev0 = (uint8_t *)calloc(160u * 90u * 3u, 1u);
    uint8_t *prev1 = (uint8_t *)calloc(160u * 90u * 3u, 1u);

    if (cfg.trial_dir[0] != '\0') {
        dv_trial_caps_t caps;
        memset(&caps, 0, sizeof(caps));
        caps.enabled = true;
        caps.v2_fp16_active = true;
        caps.has_calib = true;
        caps.calib_crc32 = 0x1234abcdU;
        caps.w0 = (uint32_t)w0;
        caps.h0 = (uint32_t)h0;
        caps.w1 = (uint32_t)w1;
        caps.h1 = (uint32_t)h1;
        caps.flip_180[0] = 0;
        caps.flip_180[1] = 1;
        caps.bayer_phase[0] = DV_BAYER_BG10;
        caps.bayer_phase[1] = DV_BAYER_RG10;
        caps.stream_gen = 777u;
        dv_http_trial_set_caps(srv, &caps);
    }

    printf("PORT %d\n", dv_http_bound_port(srv));
    fflush(stdout);

    uint64_t pair_seq = 0;
    uint32_t cam_seq = 100;
    uint64_t base_ts = 10000000ULL;
    char line[256];
    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "QUIT", 4) == 0) {
            break;
        } else if (strncmp(line, "PAIR", 4) == 0) {
            int v2_ok = 1;
            (void)sscanf(line + 4, "%d", &v2_ok);
            pair_seq++;
            cam_seq++;
            base_ts += 33333ULL;

            /* cam0 has bright marker in top-left (upright flip=0);
             * cam1 has bright marker in bottom-right (sensor upside-down flip=1 -> top-left after 180 flip!). */
            pack_pattern_raw10(raw0, w0, h0, stride0, 120u, true);
            pack_pattern_raw10(raw1, w1, h1, stride1, 140u, false);

            dv_raw10_view_t v0, v1;
            memset(&v0, 0, sizeof(v0));
            memset(&v1, 0, sizeof(v1));
            v0.data = raw0; v0.data_bytes = (size_t)h0 * (size_t)stride0;
            v0.width = w0; v0.height = h0; v0.stride = stride0;
            v0.bayer_phase = DV_BAYER_BG10; v0.flip_180 = 0;
            v0.timestamp_us = base_ts; v0.seq = cam_seq;

            v1.data = raw1; v1.data_bytes = (size_t)h1 * (size_t)stride1;
            v1.width = w1; v1.height = h1; v1.stride = stride1;
            v1.bayer_phase = DV_BAYER_RG10; v1.flip_180 = 1;
            v1.timestamp_us = base_ts + 500ULL; v1.seq = cam_seq + 1000u;

            dv_view_landmarks_t lm0, lm1;
            memset(&lm0, 0, sizeof(lm0));
            memset(&lm1, 0, sizeof(lm1));
            lm0.face_ok = true; lm0.image_w = w0; lm0.image_h = h0;
            lm1.face_ok = true; lm1.image_w = w1; lm1.image_h = h1;
            for (unsigned i = 0; i < 15u; ++i) {
                lm0.pts25_uv[i][0] = 10.0 + (double)i * 2.0;
                lm0.pts25_uv[i][1] = 12.0 + (double)i * 1.5;
                lm0.pts25_conf[i] = 0.9; lm0.pts25_glare[i] = 0.95;
                lm1.pts25_uv[i][0] = 8.0 + (double)i * 1.5;
                lm1.pts25_uv[i][1] = 10.0 + (double)i * 1.0;
                lm1.pts25_conf[i] = 0.9; lm1.pts25_glare[i] = 0.95;
            }

            dv_http_trial_on_pair(srv, pair_seq, &v0, &v1, 0.5, &lm0, &lm1, v2_ok != 0, now_us());
            memset(prev0, (int)((pair_seq * 23u) & 255u), 160u * 90u * 3u);
            memset(prev1, (int)((pair_seq * 41u) & 255u), 160u * 90u * 3u);
            dv_http_publish_preview_rgb(srv, 0, prev0, 160, 90, pair_seq);
            dv_http_publish_preview_rgb(srv, 1, prev1, 160, 90, pair_seq);
            printf("OK PAIR %llu\n", (unsigned long long)pair_seq);
            fflush(stdout);
        } else if (strncmp(line, "IDLE_FUTURE", 11) == 0) {
            dv_http_trial_on_idle(srv, now_us() + UINT64_C(600000000));
            printf("OK IDLE\n");
            fflush(stdout);
        }
    }

    dv_http_stop(srv);
    free(raw0);
    free(raw1);
    free(prev0);
    free(prev1);
    return 0;
}
"""


def _http_json(url: str, *, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except Exception:
            return exc.code, {"error": raw}


def test_daemon_c_trial_recording_marking_snapshot_and_fault_isolation(tmp_path: Path) -> None:
    harness_c = tmp_path / "trial_harness.c"
    harness_bin = tmp_path / "trial_harness"
    harness_c.write_text(TRIAL_HARNESS_C, encoding="utf-8")
    subprocess.run(
        [*HOST_CC, str(harness_c), str(DV_DIR / "http_server.c"), str(DV_DIR.parent / "dv_jpeg.c"),
         "-o", str(harness_bin), "-lm"],
        check=True,
    )

    # 1. Default disabled mode (no trial_dir) rejects trial mutation with 403
    proc_disabled = subprocess.Popen(
        [str(harness_bin)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        port_line = proc_disabled.stdout.readline().strip()
        assert port_line.startswith("PORT ")
        durl = f"http://127.0.0.1:{int(port_line.split()[1])}"
        code, st = _http_json(f"{durl}/api/trial/status")
        assert code == 200 and st["enabled"] is False
        code, _ = _http_json(
            f"{durl}/api/trial/record/start",
            method="POST",
            body={"session_id": "s1", "kind": "enrollment"},
        )
        assert code == 403
    finally:
        proc_disabled.stdin.write("QUIT\n")
        proc_disabled.stdin.flush()
        proc_disabled.wait(timeout=5)

    # 2. Opt-in trial_dir mode: full recording, conflict, idempotency, mark, snapshot, V2 fallback, idle timeout
    trial_dir = tmp_path / "daemon_trials"
    proc = subprocess.Popen(
        [str(harness_bin), str(trial_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        port_line = proc.stdout.readline().strip()
        assert port_line.startswith("PORT ")
        base = f"http://127.0.0.1:{int(port_line.split()[1])}"

        def emit_pair(v2_ok: int = 1) -> int:
            proc.stdin.write(f"PAIR {v2_ok}\n")
            proc.stdin.flush()
            ack = proc.stdout.readline().strip()
            assert ack.startswith("OK PAIR "), ack
            return int(ack.split()[2])

        # Emit pre-start pair #1 (must NOT appear in recording!)
        p1 = emit_pair(1)
        assert p1 == 1

        # Start holdout recording
        code, st = _http_json(
            f"{base}/api/trial/record/start",
            method="POST",
            body={"session_id": "hld_01", "kind": "holdout", "max_pairs": 50, "max_duration_s": 60},
        )
        assert code == 200
        assert st["recording"]["state"] == "recording"
        assert st["recording"]["started_after_pair_seq"] == 1

        # Idempotent retry for same session_id -> 200
        code, _ = _http_json(
            f"{base}/api/trial/record/start",
            method="POST",
            body={"session_id": "hld_01", "kind": "holdout"},
        )
        assert code == 200

        # Competing session_id -> 409 Conflict
        code, _ = _http_json(
            f"{base}/api/trial/record/start",
            method="POST",
            body={"session_id": "other_02", "kind": "enrollment"},
        )
        assert code == 409

        # Stationary frames: pair #2, #3, #4
        assert emit_pair(1) == 2
        assert emit_pair(1) == 3
        assert emit_pair(1) == 4

        # Dual preview stays alive and advances during recording!
        with urllib.request.urlopen(f"{base}/api/preview/cam0", timeout=5) as r0:
            assert r0.status == 200
            assert r0.read()[:2] == b"\xff\xd8"
            assert int(r0.headers.get("X-DV-Seq", "0")) >= 4

        # Mark moving-phase boundary AFTER pair #4
        code, mst = _http_json(f"{base}/api/trial/record/mark", method="POST", body={"session_id": "hld_01"})
        assert code == 200
        assert mst["recording"]["mark_state"] == "armed"

        # Moving frames: pair #5, #6 -> pair #5 becomes move_start_pair_seq, pair #4 becomes stationary_end_pair_seq!
        assert emit_pair(1) == 5
        assert emit_pair(1) == 6

        code, sst = _http_json(f"{base}/api/trial/record/stop", method="POST", body={"session_id": "hld_01"})
        assert code == 200
        rec = sst["recording"]
        assert rec["state"] == "sealed"
        assert rec["first_pair_seq"] == 2
        assert rec["last_pair_seq"] == 6
        assert rec["stationary_end_pair_seq"] == 4
        assert rec["move_start_pair_seq"] == 5
        assert rec["recorded_pairs"] == 5

        # Download sealed JSONL and verify header, pair_seqs (2..6), and footer
        with urllib.request.urlopen(f"{base}/api/trial/record/file?session_id=hld_01", timeout=5) as rf:
            assert rf.status == 200
            assert "no-store" in (rf.headers.get("Cache-Control") or "")
            lines = [json.loads(ln) for ln in rf.read().decode("utf-8").splitlines() if ln.strip()]
        assert lines[0]["calib_crc32"] == "1234abcd"
        assert [r["pair_seq"] for r in lines[1:-1]] == [2, 3, 4, 5, 6]
        assert lines[-1] == {"recorded_pairs": 5}

        # Native paired RAW10 snapshot with asymmetric target & flip_180=[0, 1]
        code, _ = _http_json(f"{base}/api/trial/snapshot", method="POST", body={"snapshot_id": "snap_01"})
        assert code == 200
        p7 = emit_pair(1)
        assert p7 == 7

        for _ in range(40):
            _, st = _http_json(f"{base}/api/trial/status")
            if st["snapshot"]["state"] == "ready":
                break
            time.sleep(0.02)
        assert st["snapshot"]["state"] == "ready"
        assert st["snapshot"]["pair_seq"] == 7

        _, manifest = _http_json(f"{base}/api/trial/snapshot/manifest?snapshot_id=snap_01")
        assert manifest["pair_seq"] == 7
        assert manifest["calib_crc32"] == "1234abcd"
        for cidx in (0, 1):
            cmeta = manifest["cams"][cidx]
            with urllib.request.urlopen(
                f"{base}/api/trial/snapshot/raw?snapshot_id=snap_01&cam={cidx}", timeout=5
            ) as rr:
                raw_bytes = rr.read()
            assert len(raw_bytes) == cmeta["data_bytes"]
            raw10 = unpack_rkcif_raw10(raw_bytes, width=cmeta["width"], height=cmeta["height"], stride=cmeta["stride"])
            bgr = demosaic_and_normalize_raw10(
                raw10,
                pixelformat=cmeta["bayer_phase"],
                flip="hv" if cmeta["flip_180"] else "none",
                auto_wb=False,
                auto_exposure=False,
                gamma=1.0,
            )
            assert bgr.shape == (cmeta["height"], cmeta["width"], 3)
            # Both cameras must have the bright asymmetric marker in the TOP-LEFT quadrant after flip!
            h, w = bgr.shape[:2]
            tl = float(bgr[: h // 4, : w // 4].mean())
            br = float(bgr[(3 * h) // 4 :, (3 * w) // 4 :].mean())
            assert tl > br + 40.0, f"cam{cidx} orientation mismatch: tl={tl}, br={br}"

        # V2 FP16 fallback injection mid-recording aborts cleanly & does NOT publish sealed file
        code, _ = _http_json(
            f"{base}/api/trial/record/start",
            method="POST",
            body={"session_id": "v2_drop", "kind": "enrollment"},
        )
        assert code == 200
        emit_pair(1)
        emit_pair(0)  # V2 FP16 dropped!
        _, st = _http_json(f"{base}/api/trial/status")
        assert st["recording"]["state"] == "error"
        assert st["recording"]["error"] == "v2_fp16_unavailable"
        code, _ = _http_json(f"{base}/api/trial/record/file?session_id=v2_drop")
        assert code == 404

        # Preview still works after recording error (fault isolation!)
        emit_pair(1)
        with urllib.request.urlopen(f"{base}/api/preview/cam1", timeout=5) as r1:
            assert r1.status == 200
            assert r1.read()[:2] == b"\xff\xd8"

        # Idle timeout seals recording even when V4L2 produces no new frames
        code, _ = _http_json(
            f"{base}/api/trial/record/start",
            method="POST",
            body={"session_id": "idle_cap", "kind": "enrollment", "max_duration_s": 5},
        )
        assert code == 200
        emit_pair(1)
        proc.stdin.write("IDLE_FUTURE\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "OK IDLE"
        _, st = _http_json(f"{base}/api/trial/status")
        assert st["recording"]["state"] == "sealed"
        assert st["recording"]["recorded_pairs"] == 1
    finally:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=5)


def _build_synthetic_scene(*, bins=POSE_BINS, frames_per_bin=4, seed=404):
    distortion = np.array([-0.04, 0.01, 0.0, 0.0, 0.0])
    k0 = np.array([[1240., 0., 720.], [0., 1230., 540.], [0., 0., 1.]])
    k1 = np.array([[870., 0., 480.], [0., 865., 360.], [0., 0., 1.]])
    cam0 = CameraIntrinsics("cam0", (1440, 1080), k0, distortion, 0.)
    cam1 = CameraIntrinsics("cam1", (960, 720), k1, distortion, 0.)
    rotation = cv2.Rodrigues(np.deg2rad([0., 1.5, 0.]))[0]
    translation = np.array([-44.9, 0., 0.])
    e, f = epipolar_matrices(k0, k1, rotation, translation)
    calibration = StereoCalibration(cam0, cam1, rotation, translation, e, f, 44.9, 0., 0.)
    skull = DEFAULT_SKULL_TEMPLATE.copy()
    skull[13, 2] += 2.2
    poses = dict(front=(0., 0.), left=(44., 0.), right=(-44., 0.), up=(0., 18.), down=(0., -18.))
    rng = np.random.default_rng(seed)
    observations = []
    for name in bins:
        for k in range(frames_per_bin):
            yaw, pitch = poses[name]
            yaw += (k - 1) * 0.8
            r_yaw = cv2.Rodrigues(np.deg2rad([0., -yaw, 0.]))[0]
            r_pitch = cv2.Rodrigues(np.deg2rad([pitch, 0., 0.]))[0]
            r = r_yaw @ r_pitch @ np.diag([1., -1., -1.])
            xyz0 = skull @ r.T + [k * 3. - 4., -8., 520. + k * 12.]
            xyz1 = xyz0 @ rotation.T + translation
            zero = np.zeros(3)
            px0 = cv2.projectPoints(xyz0, zero, zero, k0, distortion)[0].reshape(19, 2) + rng.normal(0., 0.3, (19, 2))
            px1 = cv2.projectPoints(xyz1, zero, zero, k1, distortion)[0].reshape(19, 2) + rng.normal(0., 0.3, (19, 2))
            vis = np.arange(19) < 15
            observations.append(
                StereoSkullObservation(
                    len(observations), float(len(observations)), px0, px1, vis,
                    vis.astype(float), vis.astype(float), xyz0, vis,
                    vis0_mask=vis, vis1_mask=vis,
                )
            )
    return calibration, observations


def _obs_to_jsonl(observations, *, calib_crc32: str, sizes: list[list[int]], start_pair: int, start_seq: int, start_us: int) -> str:
    header = {
        "version": 1,
        "source": "rknn_facemesh_v2_fp16",
        "calib_crc32": calib_crc32,
        "sizes": sizes,
        "flip_180": [0, 1],
        "stream_gen": 9001,
    }
    lines = [json.dumps(header)]
    for idx, obs in enumerate(observations):
        pair_seq = start_pair + idx
        views = []
        for c, pixels in enumerate((obs.obs0_px, obs.obs1_px)):
            pts = [[float(u), float(v), 0.92, 0.95] for u, v in pixels[:15]]
            views.append({
                "seq": start_seq + idx + c * 10000,
                "timestamp_us": start_us + idx * 33333 + c * 600,
                "stream_gen": 9001,
                "points": pts,
            })
        lines.append(json.dumps({"pair_seq": pair_seq, "views": views}))
    lines.append(json.dumps({"recorded_pairs": len(observations)}))
    return "\n".join(lines) + "\n"


def test_head_profile_trial_rejects_single_camera_frame_reuse(tmp_path: Path) -> None:
    calib, enroll = _build_synthetic_scene(frames_per_bin=3, seed=11)
    _, holdout = _build_synthetic_scene(frames_per_bin=2, seed=22)
    dvsc = save_calibration_bin(calib, tmp_path / "stereo.dvsc")
    crc = f"{int.from_bytes(dvsc.read_bytes()[24:28], 'little'):08x}"
    sizes = [list(calib.cam0.resolution), list(calib.cam1.resolution)]

    enroll_p = tmp_path / "enroll.jsonl"
    holdout_p = tmp_path / "holdout.jsonl"
    enroll_txt = _obs_to_jsonl(enroll, calib_crc32=crc, sizes=sizes, start_pair=1, start_seq=10, start_us=1_000_000)
    enroll_p.write_text(enroll_txt, encoding="utf-8")

    # Corrupt holdout so ONLY cam0 of pair 1 reuses cam0 from enrollment pair 1 (cam1 is fresh!)
    h_lines = [json.loads(ln) for ln in _obs_to_jsonl(
        holdout, calib_crc32=crc, sizes=sizes, start_pair=100, start_seq=500, start_us=9_000_000
    ).splitlines()]
    e_first = json.loads(enroll_txt.splitlines()[1])
    h_lines[1]["views"][0]["seq"] = e_first["views"][0]["seq"]
    h_lines[1]["views"][0]["timestamp_us"] = e_first["views"][0]["timestamp_us"]
    holdout_p.write_text("\n".join(json.dumps(x) for x in h_lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="share camera frames"):
        run_head_profile_trial(
            enrollment_log=enroll_p,
            holdout_log=holdout_p,
            calibration_path=dvsc,
            old_template=None,
            output_dir=tmp_path / "out",
        )


def test_head_trial_studio_full_workflow_and_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build synthetic dataset with matching stereo calibration for both trial + 3D head/neck mesh!
    ds = generate_synthetic_multiview_dataset(seed=73)
    calib = ds.calibration
    captures_dir = tmp_path / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    calib_json = captures_dir / "stereo.json"
    save_calibration(calib, calib_json)
    calib_dvsc = save_calibration_bin(calib, captures_dir / "stereo.dvsc")
    crc = f"{int.from_bytes(calib_dvsc.read_bytes()[24:28], 'little'):08x}"
    sizes = [list(calib.cam0.resolution), list(calib.cam1.resolution)]

    # Seed an existing formal profile to verify it is NEVER modified or overwritten!
    enroll_personal_skull(
        [DEFAULT_SKULL_TEMPLATE],
        [np.ones(19, dtype=bool)],
        subject_id="me_01",
        output_root=captures_dir,
    )
    active_file = captures_dir / "profiles" / "active.json"
    tpl_file = captures_dir / "profiles" / "me_01" / "skull_template.json"
    active_before = active_file.read_bytes()
    tpl_before = tpl_file.read_bytes()

    # Build V2 FP16 observations compatible with `calib`
    def make_obs_for_calib(bins, frames_per_bin, seed):
        rng = np.random.default_rng(seed)
        skull = DEFAULT_SKULL_TEMPLATE.copy()
        skull[13, 2] += 2.0
        poses = dict(front=(0., 0.), left=(44., 0.), right=(-44., 0.), up=(0., 18.), down=(0., -18.))
        out = []
        for name in bins:
            for k in range(frames_per_bin):
                yaw, pitch = poses[name]
                yaw += (k - 1) * 0.7
                r = (
                    cv2.Rodrigues(np.deg2rad([0., -yaw, 0.]))[0]
                    @ cv2.Rodrigues(np.deg2rad([pitch, 0., 0.]))[0]
                    @ np.diag([1., -1., -1.])
                )
                xyz0 = skull @ r.T + [k * 2. - 2., -5., 530. + k * 8.]
                xyz1 = xyz0 @ calib.R.T + calib.T_mm.reshape(3)
                z = np.zeros(3)
                px0 = cv2.projectPoints(xyz0, z, z, calib.cam0.K, calib.cam0.dist_coeffs)[0].reshape(19, 2) + rng.normal(0., 0.25, (19, 2))
                px1 = cv2.projectPoints(xyz1, z, z, calib.cam1.K, calib.cam1.dist_coeffs)[0].reshape(19, 2) + rng.normal(0., 0.25, (19, 2))
                vis = np.arange(19) < 15
                out.append(StereoSkullObservation(len(out), float(len(out)), px0, px1, vis, vis.astype(float), vis.astype(float), xyz0, vis, vis0_mask=vis, vis1_mask=vis))
        return out

    # Enrollment split across 2 clips: clip1 misses up/down, clip2 supplements up/down!
    enroll_clip1 = make_obs_for_calib(("front", "left", "right"), 3, 101)
    enroll_clip2 = make_obs_for_calib(("up", "down"), 3, 102)
    holdout_obs = make_obs_for_calib(("front", "left", "right", "up", "down"), 2, 103)

    # Prepare textured packed LE40 RAW10 bytes matching calib native sizes for snapshot
    w0, h0 = calib.cam0.resolution
    w1, h1 = calib.cam1.resolution
    raw10_0_u16 = (
        np.linspace(220, 760, h0, dtype=np.uint16)[:, None]
        + (np.linspace(0, 180, w0, dtype=np.uint16)[None, :] // 2)
    ).clip(0, 1023)
    raw10_1_u16 = (
        np.linspace(240, 740, h1, dtype=np.uint16)[:, None]
        + (np.linspace(0, 190, w1, dtype=np.uint16)[None, :] // 2)
    ).clip(0, 1023)
    raw0_bytes = pack_rkcif_raw10(raw10_0_u16)
    raw1_bytes = pack_rkcif_raw10(raw10_1_u16)
    stride0 = len(raw0_bytes) // h0
    stride1 = len(raw1_bytes) // h1

    # Mock single-owner board daemon HTTP server implementing the exact C daemon contract
    daemon_state = {
        "preview_seq": 10,
        "latest_pair_seq": 10,
        "enroll_calls": 0,
        "recording": {"active": False, "state": "idle", "kind": "", "session_id": "", "mark_state": "none"},
        "files": {},
        "snapshots": {},
        "last_snapshot": {"state": "idle", "snapshot_id": ""},
    }
    _, jpg_prev = cv2.imencode(".jpg", np.full((90, 160, 3), 90, dtype=np.uint8))
    jpg_bytes = jpg_prev.tobytes()

    class _MockDaemonHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, obj, code=200):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path in ("/api/preview/cam0", "/api/preview/cam1"):
                daemon_state["preview_seq"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-DV-Seq", str(daemon_state["preview_seq"]))
                self.end_headers()
                self.wfile.write(jpg_bytes)
                return
            if path == "/api/status":
                self._json({
                    "seq": daemon_state["preview_seq"],
                    "fps": 30.0,
                    "sync_delta_ms": 0.6,
                    "cam0_face_ok": True,
                    "cam1_face_ok": True,
                    "head_pose_valid": True,
                    "yaw_deg": 2.0,
                    "pitch_deg": -1.0,
                    "roll_deg": 0.0,
                    "track_state": "LOCKED",
                    "detector_name": "rknn_facemesh_v2_fp16",
                })
                return
            if path == "/api/trial/status":
                self._json({
                    "ok": True,
                    "enabled": True,
                    "v2_fp16_active": True,
                    "has_calib": True,
                    "calib_crc32": crc,
                    "sizes": sizes,
                    "flip_180": [0, 1],
                    "bayer_phase": ["BG10", "RG10"],
                    "stream_gen": 9001,
                    "latest_pair_seq": daemon_state["latest_pair_seq"],
                    "recording": daemon_state["recording"],
                    "snapshot": daemon_state["last_snapshot"],
                })
                return
            if path == "/api/trial/record/file":
                sid = query.split("session_id=", 1)[1].split("&")[0]
                content = daemon_state["files"].get(sid)
                if content is None:
                    self._json({"ok": False, "error": "not found"}, 404)
                    return
                b = content.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
                return
            if path == "/api/trial/snapshot/manifest":
                sid = query.split("snapshot_id=", 1)[1].split("&")[0]
                m = daemon_state["snapshots"].get(sid)
                if not m:
                    self._json({"ok": False, "error": "not found"}, 404)
                    return
                self._json(m)
                return
            if path == "/api/trial/snapshot/raw":
                params = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
                raw = raw0_bytes if params.get("cam") == "0" else raw1_bytes
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._json({"ok": False, "error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/trial/record/start":
                if daemon_state["recording"]["active"]:
                    self._json({"ok": False, "error": "already recording"}, 409)
                    return
                sid = body["session_id"]
                kind = body["kind"]
                daemon_state["recording"] = {
                    "active": True,
                    "state": "recording",
                    "kind": kind,
                    "session_id": sid,
                    "first_pair_seq": 0,
                    "last_pair_seq": 0,
                    "recorded_pairs": 0,
                    "mark_state": "none",
                    "move_start_pair_seq": 0,
                    "stationary_end_pair_seq": 0,
                    "error": "",
                }
                self._json({"ok": True, "calib_crc32": crc, "recording": daemon_state["recording"]})
                return
            if self.path == "/api/trial/record/mark":
                rec = daemon_state["recording"]
                rec["mark_state"] = "marked"
                rec["stationary_end_pair_seq"] = 304
                rec["move_start_pair_seq"] = 305
                self._json({"ok": True, "recording": rec})
                return
            if self.path == "/api/trial/record/stop":
                rec = daemon_state["recording"]
                sid = body["session_id"]
                kind = rec["kind"]
                if body.get("cancel"):
                    rec["active"] = False
                    rec["state"] = "aborted"
                    self._json({"ok": True, "recording": rec})
                    return
                if kind == "enrollment":
                    daemon_state["enroll_calls"] += 1
                    if daemon_state["enroll_calls"] == 1:
                        obs = enroll_clip1
                        start_p, start_s, start_t = 101, 1001, 2_000_000
                    else:
                        obs = enroll_clip2
                        start_p, start_s, start_t = 201, 2001, 5_000_000
                else:
                    obs = holdout_obs
                    start_p, start_s, start_t = 301, 3001, 10_000_000
                txt = _obs_to_jsonl(obs, calib_crc32=crc, sizes=sizes, start_pair=start_p, start_seq=start_s, start_us=start_t)
                daemon_state["files"][sid] = txt
                rec["active"] = False
                rec["state"] = "sealed"
                rec["first_pair_seq"] = start_p
                rec["last_pair_seq"] = start_p + len(obs) - 1
                rec["recorded_pairs"] = len(obs)
                daemon_state["latest_pair_seq"] = rec["last_pair_seq"]
                self._json({"ok": True, "recording": rec})
                return
            if self.path == "/api/trial/snapshot":
                snap_id = body["snapshot_id"]
                daemon_state["latest_pair_seq"] += 1
                pseq = daemon_state["latest_pair_seq"]
                manifest = {
                    "version": 1,
                    "snapshot_id": snap_id,
                    "pair_seq": pseq,
                    "stream_gen": 9001,
                    "calib_crc32": crc,
                    "sync_delta_ms": 0.45,
                    "cams": [
                        {"cam": 0, "seq": pseq + 100, "timestamp_us": 15_000_000 + pseq * 33333,
                         "width": w0, "height": h0, "stride": stride0, "bayer_phase": "BG10", "flip_180": 0, "data_bytes": len(raw0_bytes)},
                        {"cam": 1, "seq": pseq + 200, "timestamp_us": 15_000_500 + pseq * 33333,
                         "width": w1, "height": h1, "stride": stride1, "bayer_phase": "RG10", "flip_180": 1, "data_bytes": len(raw1_bytes)},
                    ],
                }
                daemon_state["snapshots"][snap_id] = manifest
                daemon_state["last_snapshot"] = {"state": "ready", "snapshot_id": snap_id, "pair_seq": pseq}
                self._json({"ok": True, "snapshot": daemon_state["last_snapshot"]})
                return
            self._json({"ok": False, "error": "unknown"}, 404)

    mock_daemon = ThreadingHTTPServer(("127.0.0.1", 0), _MockDaemonHandler)
    daemon_port = mock_daemon.server_address[1]
    daemon_thread = threading.Thread(target=mock_daemon.serve_forever, daemon=True)
    daemon_thread.start()

    # Fake detector & monkeypatched multiview observation extractor (with toggleable failure to test mesh retry!)
    fail_mesh_once = {"flag": True}

    def _fake_extract(pairs, cal, **kwargs):
        if fail_mesh_once["flag"]:
            fail_mesh_once["flag"] = False
            raise RuntimeError("injected_mesh_failure")
        return [ds.observations[0]]

    monkeypatch.setattr("dualvision.head_trial_studio.extract_multiview_observations", _fake_extract)

    class _UnusedSource:
        serial = "should_never_open"

        def __enter__(self):
            raise AssertionError("Head Trial must NOT open competing Studio capture source!")

        def __exit__(self, *args):
            return None

    class _FakeDet:
        def close(self):
            return None

    session = StudioSession(
        source_factory=_UnusedSource,
        transport_label="ssh:192.168.0.23",
        board_dir=tmp_path / "board",
        calib_path=calib_json,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=Path("artifacts/acceptance/head_neck_demo"),
        daemon_url=f"http://127.0.0.1:{daemon_port}",
    )
    session._detector = _FakeDet()  # type: ignore[assignment]
    initial_active_model = session.active_model_id

    server, studio_url = create_studio_server(session, port=0)
    sthread = threading.Thread(target=server.serve_forever, daemon=True)
    sthread.start()

    try:
        # 1. Verify Studio home page has /head-trial entry + single <script> + node --check
        with urllib.request.urlopen(studio_url, timeout=5) as r:
            home_html = r.read().decode("utf-8")
            assert 'href="/head-trial"' in home_html
            assert "头模试录" in home_html
            assert len(re.findall(r"<script[^>]*>(.*?)</script>", home_html, flags=re.S)) == 1

        # 2. Verify dedicated /head-trial page HTML, zero external scripts, and node --check
        with urllib.request.urlopen(f"{studio_url}head-trial", timeout=5) as r:
            assert r.status == 200
            assert "no-store" in (r.headers.get("Cache-Control") or "")
            ht_html = r.read().decode("utf-8")
            assert "头模试录 &amp; 三模板对比" in ht_html
            assert "标记开始转头" in ht_html
            assert "3D 头颈网格（可拖动旋转）" in ht_html
            assert not re.search(r'<script[^>]+src=["\']https?://', ht_html, flags=re.I)

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", ht_html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "head_trial_spa.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 3. Verify read-only dual preview proxy forwards X-DV-Seq & no-store
        with urllib.request.urlopen(f"{studio_url}api/head-trial/preview/cam0", timeout=5) as r:
            assert r.status == 200
            assert r.read()[:2] == b"\xff\xd8"
            assert int(r.headers.get("X-DV-Seq", "0")) > 10
            assert "no-store" in (r.headers.get("Cache-Control") or "")

        # 4. Create trial -> private 0700 directory
        code, trial = _http_json(f"{studio_url}api/head-trial/trials", method="POST", body={})
        assert code == 200
        tid = trial["trial_id"]
        assert (captures_dir / "head_trials" / tid).is_dir()

        # 5. Enrollment Clip 1 (misses up/down) -> Supplement Clip 2 (fills up/down)
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/enrollment/start", method="POST", body={"request_id": "req_e1"})
        assert code == 200
        # Duplicate request_id is idempotent
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/enrollment/start", method="POST", body={"request_id": "req_e1"})
        assert code == 200
        # Cannot start holdout while enrollment is recording -> 409
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/holdout/start", method="POST", body={})
        assert code == 409

        code, trial = _http_json(f"{studio_url}api/head-trial/{tid}/enrollment/stop", method="POST", body={"cancel": False})
        assert code == 200
        assert trial["enrollment"]["ready"] is False
        assert set(trial["enrollment"]["missing_poses"]) == {"up", "down"}

        # Supplement only missing bins
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/enrollment/start", method="POST", body={"request_id": "req_e2"})
        assert code == 200
        code, trial = _http_json(f"{studio_url}api/head-trial/{tid}/enrollment/stop", method="POST", body={"cancel": False})
        assert code == 200
        assert trial["enrollment"]["ready"] is True
        assert trial["enrollment"]["missing_poses"] == []
        assert all(trial["enrollment"]["counts_by_pose"][p] >= 2 for p in POSE_BINS)

        # 6. Capture native paired RAW10 mesh snapshot
        code, trial = _http_json(
            f"{studio_url}api/head-trial/{tid}/mesh-pairs/capture",
            method="POST",
            body={"pose_hint": "front", "request_id": "req_s1"},
        )
        assert code == 200
        assert len(trial["mesh_pairs"]) == 1
        snap_info = trial["mesh_pairs"][0]
        assert snap_info["cam0_size"] == [w0, h0]
        assert snap_info["cam1_size"] == [w1, h1]
        with urllib.request.urlopen(f"{studio_url}{snap_info['thumb_cam0_url'].lstrip('/')}", timeout=5) as rt:
            assert rt.status == 200
            assert rt.read()[:2] == b"\xff\xd8"

        # 7. Independent Holdout Recording with real pair_seq stationary mark
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/holdout/start", method="POST", body={"request_id": "req_h1"})
        assert code == 200
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/holdout/mark", method="POST", body={})
        assert code == 200
        code, trial = _http_json(f"{studio_url}api/head-trial/{tid}/holdout/stop", method="POST", body={"cancel": False})
        assert code == 200
        assert trial["holdout"]["ready"] is True
        assert trial["holdout"]["stationary_valid"] is True
        assert trial["holdout"]["stationary_pair_range"] == [301, 304]

        # 8. Run isolated three-template comparison job
        code, _ = _http_json(
            f"{studio_url}api/head-trial/{tid}/compare",
            method="POST",
            body={"existing_template_id": "me_01"},
        )
        assert code == 200
        for _ in range(100):
            _, trial = _http_json(f"{studio_url}api/head-trial/{tid}")
            if trial["compare_job"]["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert trial["compare_job"]["status"] == "done", trial["compare_job"]
        rep = trial["compare_job"]["report"]
        assert set(rep["templates"]) == {"generic", "existing", "candidate"}
        assert rep["paired_holdout_pairs"] == len(holdout_obs)
        assert rep["templates"]["candidate"]["stationary_steps"]["step_count"] == 3

        # 9. Run independent 3D head/neck mesh job: first fails -> comparison stays intact -> retry succeeds!
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/reconstruct", method="POST", body={})
        assert code == 200
        for _ in range(80):
            _, trial = _http_json(f"{studio_url}api/head-trial/{tid}")
            if trial["mesh_job"]["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert trial["mesh_job"]["status"] == "error"
        assert "injected_mesh_failure" in trial["mesh_job"]["error"]
        assert trial["compare_job"]["status"] == "done"

        # Independent retry succeeds
        code, _ = _http_json(f"{studio_url}api/head-trial/{tid}/reconstruct", method="POST", body={})
        assert code == 200
        for _ in range(100):
            _, trial = _http_json(f"{studio_url}api/head-trial/{tid}")
            if trial["mesh_job"]["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        assert trial["mesh_job"]["status"] == "done", trial["mesh_job"]
        viewer_url = trial["mesh_job"]["viewer_url"]
        assert viewer_url == f"/api/head-trial/{tid}/viewer"

        # Private trial viewer serves valid 11,248-vertex rotatable 3D mesh with no-store
        with urllib.request.urlopen(f"{studio_url}{viewer_url.lstrip('/')}", timeout=5) as rv:
            assert rv.status == 200
            assert "no-store" in (rv.headers.get("Cache-Control") or "")
            vhtml = rv.read().decode("utf-8")
            m = re.search(r'<script id="dv-scene-data" type="application/json">(.*?)</script>', vhtml, flags=re.S)
            assert m is not None
            scene = json.loads(m.group(1).replace("<\\/", "/").replace("<\\!--", "<!--"))
            assert scene["num_vertices"] == 11248
            assert scene["vertex_colors_b64"] is not None

        # 10. Verify STRICT ISOLATION from formal profiles, public models, active_model_id, and global job!
        assert active_file.read_bytes() == active_before
        assert tpl_file.read_bytes() == tpl_before
        assert session.active_model_id == initial_active_model
        assert session._job["status"] == "idle"
        assert not (tmp_path / "outputs").exists() or not list((tmp_path / "outputs").iterdir())
        _, st_pub = _http_json(f"{studio_url}api/status")
        assert all(tid not in str(m.get("id", "")) for m in st_pub.get("models", []))
    finally:
        server.shutdown()
        server.server_close()
        sthread.join(timeout=2)
        session.close()
        mock_daemon.shutdown()
        mock_daemon.server_close()
        daemon_thread.join(timeout=2)


def test_head_trial_crash_recovery_marks_interrupted(tmp_path: Path) -> None:
    captures = tmp_path / "captures"
    mgr = HeadTrialManager(
        captures_dir=captures,
        calib_bin_path=captures / "stereo.dvsc",
        profiles_dir=captures / "profiles",
        detector_getter=lambda: None,
    )
    t = mgr.create_trial()
    tid = t["trial_id"]

    # Simulate an abrupt crash mid-recording and mid-job
    spath = captures / "head_trials" / tid / "state.json"
    st = json.loads(spath.read_text(encoding="utf-8"))
    st["recording"]["status"] = "recording"
    st["recording"]["kind"] = "enrollment"
    st["compare_job"]["status"] = "running"
    st["mesh_job"]["status"] = "running"
    spath.write_text(json.dumps(st), encoding="utf-8")

    # Restart manager -> automatically transitions unsealed recording & jobs to interrupted
    mgr2 = HeadTrialManager(
        captures_dir=captures,
        calib_bin_path=captures / "stereo.dvsc",
        profiles_dir=captures / "profiles",
        detector_getter=lambda: None,
    )
    recovered = mgr2.get_trial(tid)
    assert recovered["recording"]["status"] == "interrupted"
    assert recovered["compare_job"]["status"] == "interrupted"
    assert recovered["mesh_job"]["status"] == "interrupted"
