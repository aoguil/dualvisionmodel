"""Offline host and RV1126B build checks and tracker contract tests."""

import binascii
import ctypes as ct
import errno
import json
import os
from pathlib import Path
import pty
import struct
import subprocess

import numpy as np
import pytest

from dualvision.gimbal_control import FastFollowKalman3D
from dualvision.nir25_live import OneEuroFilter
from test_nir25_edge_core import StereoFixture, skull, points, yaw  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
VEC = ct.c_double * 3
PACKET = ct.c_uint8 * 24

HARNESS = r"""
#include "dualvisiond/tracker_core.h"

#include <stdio.h>
#include <string.h>

dv_tracker_t *fixture_create(const char *calib, const char *profile, bool verified,
                             double live_rmse_limit_px)
{
    dv_tracker_cfg_t cfg = {
        .initial_target_id = NIR25_TARGET_NECK_FRONT,
        .hand_eye_valid = true,
        .beam_verified = verified,
        .live_rmse_limit_px = live_rmse_limit_px,
        .hand_eye = {
            .rotation_cam0_gimbal = {{1,0,0}, {0,1,0}, {0,0,1}},
            .translation_cam0_mm = {0,140,0}
        }
    };
    snprintf(cfg.calib_dvsc_path, sizeof(cfg.calib_dvsc_path), "%s", calib);
    snprintf(cfg.skull_json_path, sizeof(cfg.skull_json_path), "%s", profile);
    snprintf(cfg.profile_name, sizeof(cfg.profile_name), "default");
    return dv_tracker_create(&cfg);
}

void fixture_step(dv_tracker_t *t, const double *uv, const int dims[4],
                  const uint64_t times[3], unsigned frame, unsigned occlusion,
                  bool full_det, uint32_t missing, double stats[28],
                  uint8_t packet[GB01_FRAME_BYTES], double *display, char *profile)
{
    dv_view_landmarks_t cams[2] = {
        {.image_w = dims[0], .image_h = dims[1]},
        {.image_w = dims[2], .image_h = dims[3]}
    };
    for (unsigned cam = 0; cam < 2; ++cam) {
        dv_view_landmarks_t *v = &cams[cam];
        v->timestamp_us = times[cam];
        v->face_ok = !(occlusion == 1 && cam == 1) && occlusion != 3 &&
                     !(occlusion == 4 && cam == 0);
#ifndef BASELINE
        if (occlusion == 5 && cam == 1)
            v->face_evidence = DV_FACE_MULTIPLE;
        else if (occlusion == 6 && cam == 0)
            v->face_evidence = DV_FACE_MESH;
        else if (full_det)
            v->face_evidence = v->face_ok ? DV_FACE_SINGLE : DV_FACE_NONE;
#endif
        v->used_full_detector = full_det;
        v->next_roi_hint = (dv_roi_box_t){true, 600 + 2*frame, 350, 250, 0};
        if (occlusion == 7 && cam == 1)
            v->next_roi_hint.cx += 300;
        memcpy(v->pts25_uv, uv + cam*2*NIR25_POINT_COUNT, sizeof(v->pts25_uv));
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
            v->pts25_conf[i] = (missing & (UINT32_C(1) << i)) ? 0 : 0.95;
            v->pts25_glare[i] = (occlusion == 2 && cam == 1 && i < 4) ? 0 : 0.9;
        }
    }
    dv_status_snapshot_t s;
    dv_tracker_step(t, &cams[0], &cams[1], times[2], 0.01, "fixture", NULL, &s, packet);
    stats[0] = s.track_state;
    stats[1] = s.nir25.safety.cutoff_laser;
    stats[2] = s.nir25.safety.cutoff_reasons;
    stats[3] = s.personal_template_active;
    stats[4] = s.nir25.safety.reproj_rmse_px;
    stats[5] = s.head_pose_valid;
    stats[6] = s.yaw_deg;
    stats[7] = s.pitch_deg;
    stats[8] = s.roll_deg;
    stats[9] = s.fps;
    stats[10] = s.nir25.safety.skull_common_count;
    stats[11] = s.cam0_face_ok;
    stats[12] = s.cam1_face_ok;
    stats[13] = s.cam0_hold;
    stats[14] = s.cam1_hold;
    stats[15] = s.cam0_src[12];
    stats[16] = s.cam1_src[12];
    stats[17] = s.cam0_obs_mask;
    stats[18] = s.cam1_obs_mask;
    stats[19] = s.cam0_src[15];
    stats[20] = s.cam1_src[15];
    stats[21] = s.cam0_src[6];
    stats[22] = s.cam1_src[6];
    stats[23] = s.cam0_obs_conf[12];
    stats[24] = s.cam1_obs_conf[12];
    stats[25] = s.cam0_obs_uv[12][0];
    stats[26] = s.cam1_obs_uv[12][0];
    stats[27] = 0;
    for (unsigned j = 0; j < NIR25_POINT_COUNT; ++j)
        stats[27] += s.nir25.points[j].source == NIR25_SOURCE_TRIANGULATED;
    memcpy(display, s.cam0_uv, sizeof(s.cam0_uv));
    memcpy(display + 2*NIR25_POINT_COUNT, s.cam1_uv, sizeof(s.cam1_uv));
    memcpy(profile, s.active_profile, sizeof(s.active_profile));
}

int fixture_hints(dv_tracker_t *t, uint64_t ts, float hints[2])
{
    bool force0, force1;
    dv_roi_box_t roi0, roi1;
    dv_tracker_next_hints(t, ts, &roi0, &force0, &roi1, &force1);
    hints[0] = roi0.valid ? roi0.cx : -1;
    hints[1] = roi1.valid ? roi1.cx : -1;
    return force0 + 2*force1;
}
"""


class OneEuro(ct.Structure):
    _fields_ = [
        ("min_cutoff", ct.c_double), ("beta", ct.c_double),
        ("derivative_cutoff", ct.c_double), ("initialized", ct.c_bool),
        ("prev", VEC), ("value", VEC), ("velocity", VEC), ("last_ts_s", ct.c_double),
    ]


class Kalman(ct.Structure):
    _fields_ = [
        ("initialized", ct.c_bool), ("x", ct.c_double * 6),
        ("P", (ct.c_double * 6) * 6), ("process_var", ct.c_double),
        ("meas_var", ct.c_double), ("last_ts_s", ct.c_double),
    ]


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("dv-tracker-build")
    (path / "fixture.c").write_text(HARNESS)
    return path


def compile_core(compiler, build_dir, name, root=ROOT):
    output = build_dir / name
    sources = [
        "dualvisiond/tracker_core.c", "dualvisiond/stm32_uart.c",
        "nir25/core.c", "nir25/stereo.c", "nir25/wire.c", "nir25/json.c", "gimbal/gb01.c",
    ]
    result = subprocess.run([
        *compiler, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
        "-I", root / "edge", build_dir / "fixture.c",
        *(root / "edge" / path for path in sources), "-lm", "-o", output,
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return output


@pytest.fixture(scope="module")
def host(build_dir):
    return compile_core(["clang"], build_dir, "tracker-host.so")


def test_host_build(host):
    assert host.is_file()


def test_arm_build(build_dir):
    arm = compile_core([
        "zig", "cc", "-target", "arm-linux-gnueabihf.2.31", "-mcpu=cortex_a53+neon+vfp4",
    ], build_dir, "tracker-arm.so")
    header = arm.read_bytes()[:52]
    assert header[:7] == b"\x7fELF\x01\x01\x01"
    assert struct.unpack_from("<H", header, 18)[0] == 40
    assert struct.unpack_from("<I", header, 36)[0] & 0x400


@pytest.fixture(scope="module")
def lib(host):
    return load_tracker(host)


class HomingHint(ct.Structure):
    _fields_ = [("camera", ct.c_uint64), ("attitude", ct.c_uint64),
                ("yaw", ct.c_double), ("pitch", ct.c_double),
                ("epoch", ct.c_uint64), ("ttl", ct.c_uint64),
                ("base_yaw", ct.c_double), ("base_pitch", ct.c_double)]


class BootPlan(ct.Structure):
    _fields_ = [
        ("plan", ct.c_int), ("phase", ct.c_int), ("reason", ct.c_int),
        ("valid", ct.c_bool), ("saved", ct.c_bool), ("trips", ct.c_uint),
        ("epoch", ct.c_uint64), ("start", ct.c_uint64), ("ready", ct.c_uint64),
        ("complete", ct.c_uint64), ("timeout", ct.c_uint64),
        ("yaw_min", ct.c_double), ("yaw_max", ct.c_double),
        ("pitch_min", ct.c_double), ("pitch_max", ct.c_double), ("hint", HomingHint),
    ]


WAIT, RELOCK, LOOK, PATROL, STOP = range(5)


def boot_plan(lib, handle, now, current=False):
    out = BootPlan()
    lib.dv_tracker_boot_recovery_plan(handle, now, current, ct.byref(out))
    return out


def load_tracker(host, baseline=False):
    lib = ct.CDLL(str(host), use_errno=True)
    dptr, fptr, ptr = ct.POINTER(ct.c_double), ct.POINTER(ct.c_float), ct.c_void_p
    signatures = {
        "dv_one_euro_init": (None, ct.POINTER(OneEuro), *([ct.c_double] * 3)),
        "dv_one_euro_update": (ct.c_bool, ct.POINTER(OneEuro), dptr, ct.c_double, dptr),
        "dv_kalman3d_init": (None, ct.POINTER(Kalman), ct.c_double, ct.c_double),
        "dv_kalman3d_update": (None, ct.POINTER(Kalman), dptr, ct.c_double, dptr, dptr),
        "dv_kalman3d_predict": (ct.c_bool, ct.POINTER(Kalman), ct.c_double, dptr),
        "fixture_create": (ptr, ct.c_char_p, ct.c_char_p, ct.c_bool, ct.c_double),
        "fixture_step": (None, ptr, dptr, ct.POINTER(ct.c_int), ct.POINTER(ct.c_uint64),
                         ct.c_uint, ct.c_uint, ct.c_bool, ct.c_uint32, dptr,
                         ct.POINTER(ct.c_uint8), dptr, ct.POINTER(ct.c_char)),
        "fixture_hints": (ct.c_int, ptr, ct.c_uint64, fptr),
        "dv_tracker_destroy": (None, ptr),
        "dv_tracker_load_skull_json": (ct.c_bool, ptr, ct.c_char_p, ct.c_char_p),
        "dv_tracker_clear_personal_skull": (None, ptr),
        "dv_stm32_open": (ptr, ct.c_char_p, ct.c_int),
        "dv_stm32_send_gb01": (ct.c_int, ptr, ct.POINTER(ct.c_uint8)),
        "dv_stm32_close": (None, ptr),
    }
    if not baseline:
        signatures.update({
            "dv_tracker_wide_camera": (ct.c_int, ptr),
            "dv_tracker_homing_start": (ct.c_uint64, ptr, ct.c_uint64),
            "dv_tracker_homing_camera_ready": (None, ptr, ct.c_uint64, ct.c_uint64),
            "dv_tracker_homing_complete_epoch": (None, ptr, ct.c_uint64, ct.c_uint64),
            "dv_tracker_homing_observe_attitude_ex": (
                None, ptr, ct.c_uint64, ct.c_uint64, ct.c_int, ct.c_bool,
                ct.c_double, ct.c_double, ct.c_bool),
            "dv_tracker_boot_recovery_plan": (
                None, ptr, ct.c_uint64, ct.c_bool, ct.POINTER(BootPlan)),
            "dv_tracker_patrol_begin": (None, ptr, ct.c_uint64, ct.c_uint64),
            "dv_tracker_patrol_finished": (None, ptr, ct.c_uint64),
            "dv_tracker_homing_complete": (None, ptr, ct.c_uint64),
            "dv_tracker_homing_observe_attitude": (None, ptr, ct.c_uint64, ct.c_double,
                                                    ct.c_double, ct.c_bool),
            "dv_tracker_get_homing_hint": (ct.c_bool, ptr, ct.POINTER(HomingHint)),
        })
    for name, (returns, *args) in signatures.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = returns, args
    return lib


def test_one_euro_python_parity(lib):
    c, out = OneEuro(), VEC()
    lib.dv_one_euro_init(ct.byref(c), 0.8, 8, 1.5)
    py = OneEuroFilter()
    for i in range(50):
        ts = i / 30 + (0.47 if i >= 27 else 0)
        if i == 15:
            ts = 14 / 30
        xyz = VEC(np.sin(i / 8), np.cos(i / 5), 500 + 0.13*i*i)
        assert lib.dv_one_euro_update(ct.byref(c), xyz, ts, out)
        np.testing.assert_allclose(out, py.update(xyz, ts), atol=1e-9, rtol=0)
    assert not lib.dv_one_euro_update(ct.byref(c), None, 3, out)
    assert not c.initialized


def test_kalman_python_parity_and_reset(lib):
    c, pos, vel, lead = Kalman(), VEC(), VEC(), VEC()
    lib.dv_kalman3d_init(ct.byref(c), 4500**2, 1.5**2)
    py = FastFollowKalman3D()
    motion = np.array([120, -80, 30])
    for i in range(50):
        ts = i / 30
        xyz = np.array([20, 10, 500]) + ts * motion
        lib.dv_kalman3d_update(ct.byref(c), VEC(*xyz), ts, pos, vel)
        np.testing.assert_allclose(pos, py.update(xyz, ts), atol=1e-9, rtol=0)
        assert lib.dv_kalman3d_predict(ct.byref(c), 0.1, lead)
        np.testing.assert_allclose(lead, py.predict(0.1), atol=1e-9, rtol=0)
    np.testing.assert_allclose(vel, motion, atol=0.001, rtol=0)
    lib.dv_kalman3d_update(ct.byref(c), VEC(1, 2, 3), 2.5, pos, vel)
    assert list(pos) == [1, 2, 3]
    assert list(vel) == [0, 0, 0]
    lib.dv_kalman3d_update(ct.byref(c), VEC(float("nan"), 1, 2), 2.6, pos, vel)
    assert not lib.dv_kalman3d_predict(ct.byref(c), 0.02, lead)


@pytest.fixture
def calibration(tmp_path):
    return StereoFixture(tmp_path / "stereo.dvsc")


@pytest.fixture
def profile(tmp_path, skull):
    path = tmp_path / "skull_template.json"
    path.write_text(json.dumps({
        "schema_version": 1, "subject_id": "fixture", "method": "legacy_3d_median",
        "frames_used": 10, "points_mm": skull.tolist(),
        "diagnostics": {"residuals": [1.2, None], "method": "example"},
    }))
    return path


@pytest.fixture
def tracker(lib, calibration):
    alive = []

    def create(verified=True, profile=None, live_rmse_limit_px=0, *, booted=True):
        handle = lib.fixture_create(os.fsencode(calibration.path),
                                    os.fsencode(profile) if profile else b"", verified,
                                    live_rmse_limit_px)
        assert handle
        if booted:
            lib.dv_tracker_homing_start(handle, 1)
            lib.dv_tracker_homing_complete(handle, 2)
        alive.append(handle)
        return handle

    yield create
    for handle in alive:
        lib.dv_tracker_destroy(handle)


def sample(lib, handle, calibration, xyz, i, *, occlusion=0, full_det=False):
    uv = np.stack([calibration.project(xyz, cam) for cam in range(2)])
    stats, packet, _, _ = step_uv(lib, handle, calibration, uv, i,
                                  occlusion=occlusion, full_det=full_det)
    return stats, packet


def step_uv(lib, handle, calibration, uv, i, *, occlusion=0, full_det=False,
            missing=(), times=None):
    ts = 1_000_000 + 32_000*i
    dims = (ct.c_int * 4)(*calibration.dims[0], *calibration.dims[1])
    clocks = (ct.c_uint64 * 3)(*(times if times is not None else (ts, ts + 10, ts + 100)))
    stats, packet = (ct.c_double * 28)(), PACKET()
    display, profile = np.empty((2, 25, 2)), ct.create_string_buffer(256)
    lib.fixture_step(handle, uv.ctypes.data_as(ct.POINTER(ct.c_double)), dims, clocks,
                     i, occlusion, full_det, sum(1 << point for point in missing),
                     stats, packet, display.ctypes.data_as(ct.POINTER(ct.c_double)), profile)
    return list(stats), bytes(packet), display, profile.value.decode()


def test_skull_json_transaction(lib, tracker, profile, calibration, points, tmp_path):
    handle = tracker(profile=profile)
    stats, _ = sample(lib, handle, calibration, points, 0)
    assert stats[3] == 1
    corrupt = tmp_path / "corrupt.json"
    payload = json.loads(profile.read_text())
    variants = [profile.read_text() + " junk"]
    for value in (float("nan"), float("inf"), "1"):
        payload["points_mm"][0][0] = value
        variants.append(json.dumps(payload))
    payload["points_mm"] = payload["points_mm"][:-1]
    variants.append(json.dumps(payload))
    for i, variant in enumerate(variants, 1):
        corrupt.write_text(variant)
        assert not lib.dv_tracker_load_skull_json(handle, os.fsencode(corrupt), b"broken")
        stats, _ = sample(lib, handle, calibration, points, i)
        assert stats[3] == 1
        assert stats[4] < 1e-7
    assert stats[0] == 2
    lib.dv_tracker_clear_personal_skull(handle)
    stats, _ = sample(lib, handle, calibration, points, 6)
    assert stats[3] == 0
    assert stats[0] == 1


@pytest.mark.parametrize("verified", [True, False])
def test_lock_refresh_occlusion_and_reacquire(lib, tracker, calibration, points, verified):
    handle = tracker(verified)
    hints = (ct.c_float * 2)()
    assert lib.fixture_hints(handle, 1_000_000, hints) == 3
    for i in range(5):
        stats, packet = sample(lib, handle, calibration, points, i, full_det=(i == 0))
        assert stats[0] == (1 if i < 4 else 2)
        assert bool(packet[20] & 1) == (verified and i == 4), stats
        assert bool(int(stats[2]) & (1 << 4)) == (not verified)
        assert stats[5] == 1
        np.testing.assert_allclose(stats[6:9], 0, atol=1e-5)
    assert stats[9] == pytest.approx(31.25)
    assert lib.fixture_hints(handle, 1_160_000, hints) == 0
    assert list(hints) == pytest.approx([610, 610], abs=0.001)
    # Keep the ROI fresh while the full-detector timestamp remains unchanged.
    for i in range(5, 16):
        sample(lib, handle, calibration, points, i)
    # A stable LOCKED lock with a valid hint now refreshes RetinaFace at
    # 0.5 Hz instead of 2 Hz; the 2 s boundary is covered separately.
    assert lib.fixture_hints(handle, 1_499_999, hints) == 0
    assert lib.fixture_hints(handle, 1_500_000, hints) == 0
    assert lib.fixture_hints(handle, 1_500_010, hints) == 0

    stats, packet = sample(lib, handle, calibration, points, 16, occlusion=2)
    assert stats[:2] == [4, 1]
    assert packet[20] == 2
    assert lib.fixture_hints(handle, 1_530_000, hints) == 3
    for i in range(17, 22):
        stats, packet = sample(lib, handle, calibration, points, i, full_det=(i == 17))
        assert stats[0] == (2 if i == 21 else 1)
    stats, packet = sample(lib, handle, calibration, points, 22, occlusion=1)
    assert stats[:2] == [4, 1]
    assert packet[20] == 2


def test_centroid_jump_stops_immediately(lib, tracker, calibration, points):
    handle = tracker()
    for i in range(5):
        stats, packet = sample(lib, handle, calibration, points, i)
    assert stats[0] == 2 and packet[20] == 1
    stats, packet = sample(lib, handle, calibration, points + [0, 0, 130], 5)
    assert stats[:2] == [4, 1]
    assert packet[20] == 2


def test_visual_soft_3d_keeps_four_pixel_cutoff(lib, tracker, calibration, points):
    handle = tracker()
    for i in range(5):
        stats, packet = sample(lib, handle, calibration, points, i, full_det=i == 0)
    assert stats[0] == 2 and packet[20] == 1
    warped = points.copy()
    warped[6:15:2, 1] += 20
    stats, packet = sample(lib, handle, calibration, warped, 5)
    assert stats[:2] == [3, 1]
    assert int(stats[2]) & (1 << 2)
    assert stats[4] > 4
    assert packet[20] == 2
    hints = (ct.c_float * 2)()
    assert lib.fixture_hints(handle, 1_170_000, hints) == 0


def test_display_jitter_and_immediate_face_loss(lib, tracker, calibration, points):
    handle = tracker()
    uv = np.stack([calibration.project(points, cam) for cam in range(2)])
    raw, filtered = [], []
    for i in range(80):
        jitter = np.array([[3., -3.], [-3., 3.]])[:, None, :] * (-1)**i
        current = uv + jitter
        ts = 1_000_000 + 48_780*i
        stats, packet, display, _ = step_uv(
            lib, handle, calibration, current, i, times=(ts, ts + 10, ts + 100)
        )
        if i >= 10:
            raw.append(current[:, 6])
            filtered.append(display[:, 6])
    assert stats[1] == 0 and packet[20] == 1
    assert np.all(np.std(filtered, axis=0) < 0.4 * np.std(raw, axis=0))

    held = display.copy()
    ts += 48_780
    stats, packet, display, _ = step_uv(
        lib, handle, calibration, uv, 80, occlusion=1, times=(ts, ts + 10, ts + 100)
    )
    # Laser safety is immediate (0-frame lag) while the display holds the
    # last smoothed cam1 overlay for up to three missing frames. The held
    # overlay is provenance-marked, not a current-frame detection.
    assert stats[:2] == [4, 1] and packet[20] == 2
    assert stats[12] == 0 and stats[14] == 1
    assert stats[15] in (1, 2) and stats[16] == 4
    np.testing.assert_array_equal(display[1], held[1])
    ts += 48_780
    _, _, display, _ = step_uv(
        lib, handle, calibration, uv + 3, 81, times=(ts, ts + 10, ts + 100)
    )
    # cam1 returns inside the grace window: the cascade resumes from the held
    # values instead of resetting and snapping to the new raw observation.
    moved = np.linalg.norm(display[1][24] - held[1][24])
    assert 0 < moved < 3
    assert np.linalg.norm(display[1][24] - (uv[1][24] + 3)) > 0

    moved = uv + 3
    moved[:, 24, 0] += 90
    ts += 48_780
    _, _, display, _ = step_uv(
        lib, handle, calibration, moved, 82, times=(ts, ts + 10, ts + 100)
    )
    # The two cascaded poles take the edge off a single-frame 90 px step
    # without snapping all the way to it.
    residual = np.abs(display[:, 24, 0] - moved[:, 24, 0])
    assert np.all(residual > 0) and np.all(residual < 75), residual

    moved[:, 24, 0] -= 350
    ts += 48_780
    _, _, display, _ = step_uv(
        lib, handle, calibration, moved, 83, times=(ts, ts + 10, ts + 100)
    )
    np.testing.assert_allclose(display[:, 24], moved[:, 24], atol=1e-10)


def test_display_cascade_deadband_and_fast_turn(lib, tracker, calibration, points):
    handle = tracker()
    uv = np.stack([calibration.project(points, cam) for cam in range(2)])
    ts = 1_000_000
    for i in range(5):
        stats, packet, _, _ = step_uv(
            lib, handle, calibration, uv, i, full_det=(i == 0),
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
    assert stats[0] == 2 and stats[1] == 0 and packet[20] == 1

    # Stationary ±4 px alternating micro-jitter must be flattened by the two
    # cascaded normalized One-Euro stages plus the stationary deadband.
    raw, filtered = [], []
    for i in range(5, 45):
        jitter = np.array([4., -4.])[None, None, :] * (-1)**i
        current = uv + jitter
        stats, _, display, _ = step_uv(
            lib, handle, calibration, current, i, times=(ts, ts + 10, ts + 100)
        )
        ts += 48_780
        if i >= 15:
            raw.append(current[:, 24, 0])
            filtered.append(display[:, 24, 0])
    assert stats[0] == 2 and stats[1] == 0
    raw_std, display_std = np.std(raw, axis=0), np.std(filtered, axis=0)
    assert np.all(display_std < 0.8), display_std
    assert np.all(display_std < 0.2 * raw_std), (display_std, raw_std)

    # A real 80 px head turn must break the deadband immediately: beta opens
    # and the two cascaded poles cover > 55 px (70%) within four frames,
    # reaching 90% within the 12-frame envelope at this cadence.
    turned = uv + np.array([80.0, 0.0])
    response = []
    for i in range(45, 61):
        stats, _, display, _ = step_uv(
            lib, handle, calibration, turned, i, times=(ts, ts + 10, ts + 100)
        )
        ts += 48_780
        response.append(display[:, 24, 0] - uv[:, 24, 0])
    response = np.asarray(response)
    assert stats[0] == 3  # SOFT_3D while the fit absorbs the fast transient.
    assert np.all(response[3] > 52), response[3]
    assert np.all(response[11] > 70), response[11]
    assert np.all(np.diff(response, axis=0) >= -1e-9), response


def test_display_hold_grace_keeps_laser_immediate(lib, tracker, calibration, points):
    handle = tracker()
    uv = np.stack([calibration.project(points, cam) for cam in range(2)])
    ts = 1_000_000
    for i in range(5):
        stats, packet, display, _ = step_uv(
            lib, handle, calibration, uv, i, full_det=(i == 0),
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
    assert stats[0] == 2 and packet[20] == 1
    assert stats[23] > 0 and stats[24] > 0
    assert stats[25] == pytest.approx(uv[0][12][0])
    assert stats[26] == pytest.approx(uv[1][12][0])
    held = display.copy()

    # First missing frame: laser and GB01 hold fail closed on frame 1 while
    # the display keeps the last smoothed overlay. cam1_face_ok is false
    # (no current detection); cam1_hold and src=HELD mark the retained copy.
    stats, packet, display, _ = step_uv(
        lib, handle, calibration, uv, 5, occlusion=1, times=(ts, ts + 10, ts + 100)
    )
    ts += 48_780
    assert stats[0] == 4 and stats[1] == 1
    assert packet[20] == 2 and not packet[20] & 1
    assert stats[12] == 0 and stats[14] == 1 and stats[16] == 4
    assert stats[23] > 0 and stats[24] == 0 and stats[26] == 0
    np.testing.assert_array_equal(display[1], held[1])

    # Second missing frame stays in the hold window.
    stats, packet, display, _ = step_uv(
        lib, handle, calibration, uv, 6, occlusion=1, times=(ts, ts + 10, ts + 100)
    )
    ts += 48_780
    assert stats[1] == 1 and packet[20] == 2
    assert stats[12] == 0 and stats[14] == 1 and stats[16] == 4
    np.testing.assert_array_equal(display[1], held[1])

    # cam1 returns inside the window with a 6 px offset: the preserved
    # cascade resumes smoothly instead of snapping to the new observation.
    stats, _, display, _ = step_uv(
        lib, handle, calibration, uv + 6, 7, times=(ts, ts + 10, ts + 100)
    )
    ts += 48_780
    assert stats[12] == 1 and stats[14] == 0 and stats[16] in (1, 2)
    assert stats[24] > 0 and stats[26] == pytest.approx(uv[1][12][0] + 6)
    moved = np.linalg.norm(display[1][24] - held[1][24])
    assert 0 < moved < 6, moved
    last = display.copy()

    # Four consecutive missing frames exceed the grace window: the display
    # clears cam1 exactly on miss == 4 and the filters reset.
    for frame, expected_hold in ((8, 1), (9, 1), (10, 1), (11, 0)):
        stats, packet, display, _ = step_uv(
            lib, handle, calibration, uv, frame, occlusion=1,
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
        assert stats[1] == 1 and packet[20] == 2
        assert stats[12] == 0 and stats[14] == expected_hold, (frame, stats[14])
        if expected_hold:
            np.testing.assert_array_equal(display[1], last[1])
            assert stats[16] == 4
        else:
            np.testing.assert_array_equal(display[1], 0)
            assert stats[16] == 0

    # Reacquire after the clear reinitializes the cascade exactly.
    stats, _, display, _ = step_uv(
        lib, handle, calibration, uv, 12, times=(ts, ts + 10, ts + 100)
    )
    assert stats[12] == 1 and stats[14] == 0 and stats[16] in (1, 2)
    np.testing.assert_allclose(display[1][24], uv[1][24], atol=1e-10)


def test_display_provenance_separates_observed_template_and_held(
        lib, tracker, calibration, points, profile):
    personal = profile.parent / "me_01" / profile.name
    personal.parent.mkdir()
    personal.write_bytes(profile.read_bytes())
    handle = tracker(profile=personal)
    xyz = (points - [0, 0, 500]) @ yaw(25).T + [0, 0, 500]
    uv = np.stack([calibration.project(xyz, cam) for cam in range(2)])
    missing = set(range(15, 25))  # Ears are template-filled; neck has no observation.
    ts = 1_000_000
    for i in range(5):
        stats, _, display, _ = step_uv(
            lib, handle, calibration, uv, i, missing=missing, full_det=(i == 0),
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
    assert stats[0] == 2 and stats[11] == 1 and stats[12] == 1
    assert stats[13] == 0 and stats[14] == 0
    assert stats[17] == stats[18] == (1 << 15) - 1  # Current raw observations.
    assert stats[15] in (1, 2) and stats[16] in (1, 2)  # P12 observed / skull blend.
    assert stats[19] == 3 and stats[20] == 3  # P15 template projection.
    assert stats[23] > 0 and stats[24] > 0
    assert stats[25] == pytest.approx(uv[0][12][0])
    assert stats[26] == pytest.approx(uv[1][12][0])
    assert np.all(display[:, 15:19] > 0)

    # Single-camera dropout: cam0 remains a current observation (2D/observed),
    # cam1 is held with HELD provenance and no current raw observation.
    stats, _, display, _ = step_uv(
        lib, handle, calibration, uv, 5, occlusion=1, missing=missing,
        times=(ts, ts + 10, ts + 100),
    )
    assert stats[11] == 1 and stats[12] == 0
    assert stats[13] == 0 and stats[14] == 1
    assert stats[17] == (1 << 15) - 1 and stats[18] == 0
    assert stats[15] == 1 and stats[16] == 4
    assert stats[20] == 4  # The held template ear is still marked held.
    assert stats[23] > 0 and stats[24] == 0 and stats[26] == 0


def test_rigid_skull_3d_blend_and_projected_ears(lib, tracker, calibration, points, profile):
    personal = profile.parent / "me_01" / profile.name
    personal.parent.mkdir()
    personal.write_bytes(profile.read_bytes())
    handle = tracker(profile=personal)
    xyz = (points - [0, 0, 500]) @ yaw(25).T + [0, 0, 500]
    uv = np.stack([calibration.project(xyz, cam) for cam in range(2)])
    missing = set(range(15, 19))  # Ears are template-filled by the rigid skull.
    ts = 1_000_000
    for i in range(5):
        stats, packet, display, _ = step_uv(
            lib, handle, calibration, uv, i, missing=missing, full_det=(i == 0),
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
    assert stats[0] == 2 and stats[1] == 0 and stats[5] == 1
    assert abs(stats[6]) > 22  # Side profile: higher 3D weight.
    assert np.all(display[:, 15:19] > 0)
    np.testing.assert_allclose(display[:, 15:19], uv[:, 15:19], atol=4)

    # A 12 px single-view nose-tip excursion is pulled toward the rigid 3D
    # reprojection instead of passing straight through to the canvas. The fit
    # stays valid enough for SOFT_3D (rmse <= 12) and the display blend.
    noisy = uv.copy()
    noisy[1, 6, 0] += 12
    for i in range(5, 16):
        stats, _, display, _ = step_uv(
            lib, handle, calibration, noisy, i, missing=missing,
            times=(ts, ts + 10, ts + 100),
        )
        ts += 48_780
    assert stats[0] == 3 and int(stats[2]) & (1 << 2)
    clean = uv[1, 6]
    raw_error = np.linalg.norm(noisy[1, 6] - clean)
    display_error = np.linalg.norm(display[1, 6] - clean)
    assert display_error < 0.75 * raw_error, (display_error, raw_error)


def test_locked_refresh_gate_is_half_hertz(lib, tracker, calibration, points):
    handle = tracker()
    hints = (ct.c_float * 2)()
    for i in range(5):
        sample(lib, handle, calibration, points, i, full_det=(i == 0))
    assert lib.fixture_hints(handle, 1_160_000, hints) == 0
    for i in range(5, 62):
        sample(lib, handle, calibration, points, i)
    # LOCKED with a fresh valid hint: no refresh before 2 s, then each
    # camera forces one as its own detector timestamp crosses the boundary
    # (cam1's capture stamp trails cam0's by 10 us).
    assert lib.fixture_hints(handle, 2_999_999, hints) == 0
    assert lib.fixture_hints(handle, 3_000_000, hints) == 1
    assert lib.fixture_hints(handle, 3_000_010, hints) == 3


def test_sparse_skull_pose_and_projected_ears(lib, tracker, calibration, points, profile):
    personal = profile.parent / "me_01" / profile.name
    personal.parent.mkdir()
    personal.write_bytes(profile.read_bytes())
    handle = tracker(profile=personal)
    xyz = (points - [0, 0, 500]) @ yaw(17).T + [0, 0, 500]
    uv = np.stack([calibration.project(xyz, cam) for cam in range(2)])
    visible_skull = {0, 2, 6, 12}
    missing = set(range(19)) - visible_skull
    stats, _, display, label = step_uv(lib, handle, calibration, uv, 0, missing=missing)
    assert label == "me_01"
    assert stats[10] == 4 and stats[5] == 1
    np.testing.assert_allclose(stats[6:9], [-17, 0, 0], atol=1e-5)
    np.testing.assert_allclose(display[:, 15:19], uv[:, 15:19], atol=1e-5)


def test_monotonic_timestamps_and_genuine_age_cutoff(lib, tracker, calibration, points):
    handle = tracker()
    uv = np.stack([calibration.project(points, cam) for cam in range(2)])
    for i in range(5):
        ts = 1_000_000 + i*48_780
        skew = 25_000 if i % 2 else 0
        stats, packet, _, _ = step_uv(
            lib, handle, calibration, uv, i, full_det=(i == 0),
            times=(ts + skew, ts + 25_000 - skew, ts + 79_000),
        )
        assert not int(stats[2]) & (1 << 5)
    assert stats[0] == 2 and packet[20] == 1

    stats, packet, _, _ = step_uv(
        lib, handle, calibration, uv, 5, times=(ts + 1, ts + 25_000, ts + 79_001)
    )
    assert int(stats[2]) & (1 << 5)  # Repeated cam1 with valid skew and age.
    assert stats[1] == 1 and packet[20] == 2

    ts += 48_780
    stats, packet, _, _ = step_uv(
        lib, handle, calibration, uv, 6, times=(ts, ts + 25_000, ts + 80_001)
    )
    assert stats[:2] == [3, 1] and packet[20] == 2
    assert int(stats[2]) & (1 << 5)
    assert stats[5] == 1
    hints = (ct.c_float * 2)()
    assert lib.fixture_hints(handle, ts + 80_001, hints) == 0

    for i, times in enumerate([
        (ts + 48_780, ts + 73_781, ts + 100_000),  # 25.001 ms skew, valid age.
        (ts + 125_000, ts + 125_001, ts + 125_000),  # Future cam1.
    ], start=7):
        stats, packet, _, _ = step_uv(lib, handle, calibration, uv, i, times=times)
        assert int(stats[2]) & (1 << 5)
        assert stats[1] == 1 and packet[20] == 2


def test_4k_1080p_soft_fit_retains_roi(lib, tracker, calibration, points):
    calibration.K[0][:2] *= 3
    calibration.dims = ((3840, 2160), (1920, 1080))
    calibration.write_calibration()
    handle = tracker(live_rmse_limit_px=8)
    for i in range(5):
        stats, packet = sample(lib, handle, calibration, points, i, full_det=(i == 0))
    assert stats[0] == 2 and packet[20] == 1

    hints = (ct.c_float * 2)()
    for i in range(5, 15):
        warped = points.copy()
        warped[6:15:2, 1] += 4.5 + (i % 3)*1.5
        uv = np.stack([calibration.project(warped, cam) for cam in range(2)])
        stats, packet, _, _ = step_uv(lib, handle, calibration, uv, i, missing=(6, i % 4))
        assert 5 <= stats[4] <= 12, stats
        assert stats[:2] == [3, 1] and packet[20] == 2
        assert int(stats[2]) & (1 << 2)
        assert stats[5] == 1 and np.isfinite(stats[6:9]).all()
        assert lib.fixture_hints(handle, 1_000_000 + 32_000*i + 1_000, hints) == 0


@pytest.mark.parametrize("transport,baud", [("file", 921600), ("fifo", 460800), ("pty", 115200)])
def test_uart_writes_exact_gb01(lib, tracker, calibration, points, tmp_path, transport, baud):
    _, packet = sample(lib, tracker(), calibration, points, 0)
    assert packet[:4] == b"GB01"
    assert len(packet) == 24
    assert int.from_bytes(packet[22:], "little") == binascii.crc_hqx(packet[:22], 0xffff)
    path = tmp_path / "uart"
    reader = slave = None
    if transport == "file":
        path.touch()
    elif transport == "fifo":
        os.mkfifo(path)
        reader = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    else:
        reader, slave = pty.openpty()
        path = Path(os.ttyname(slave))

    try:
        uart = lib.dv_stm32_open(os.fsencode(path), baud)
        assert uart, os.strerror(ct.get_errno())
        try:
            assert lib.dv_stm32_send_gb01(uart, PACKET.from_buffer_copy(packet)) == 0
            assert (os.read(reader, 25) if reader is not None else path.read_bytes()) == packet
            if transport == "fifo":
                os.close(reader)
                reader = None
                assert lib.dv_stm32_send_gb01(uart, PACKET.from_buffer_copy(packet)) == -1
                assert ct.get_errno() == errno.EPIPE
        finally:
            lib.dv_stm32_close(uart)
    finally:
        for fd in (reader, slave):
            if fd is not None:
                os.close(fd)


def search_hints(lib, handle, ts):
    hints = (ct.c_float * 2)()
    force = lib.fixture_hints(handle, ts, hints)
    return force, list(hints)


@pytest.mark.parametrize("wide", [0, 1, -1])
def test_recovery_optics(lib, tracker, calibration, points, wide):
    if wide < 0:
        calibration.dist = (np.zeros(5), np.zeros(5))
        calibration.K[1][:2] = calibration.K[0][:2] * 1.5
    else:
        calibration.K[1-wide][:2, :2] *= 1.45
    calibration.write_calibration()
    handle = tracker()
    assert lib.dv_tracker_wide_camera(handle) == wide
    for i in range(5):
        stats, _ = sample(lib, handle, calibration, points, i, full_det=True)
    assert stats[0] == 2
    moved = points + [12, 0, 0]
    lost = 4 if wide == 1 else 1
    stats, packet = sample(lib, handle, calibration, moved, 5, occlusion=lost, full_det=True)
    assert stats[1] and packet[20] == 2 and stats[27] == 0
    force, hints = search_hints(lib, handle, 1_161_000)
    assert force == 3
    if wide < 0:
        assert hints == [-1, -1]
        return
    assert hints[wide] == -1
    # A lateral translation in the wide optical plane preserves its Z.
    delta = np.array([12., 0, 0])
    if wide:
        delta = delta @ calibration.R
    sample(lib, handle, calibration, points + delta, 6, occlusion=lost, full_det=True)
    _, hints = search_hints(lib, handle, 1_193_000)
    expected = calibration.project(points + delta, 1-wide) - calibration.project(points, 1-wide)
    assert hints[1-wide] == pytest.approx(608 + expected[0, 0], abs=0.001)
    uv = np.stack([calibration.project(points, j) for j in range(2)])
    uv[wide, 0, 0] = 1
    step_uv(lib, handle, calibration, uv, 7, occlusion=lost, full_det=True)
    assert search_hints(lib, handle, 1_225_000) == (3, [-1, -1])


@pytest.mark.parametrize("offset,source,reference,valid,event,reason", [
    (25_000, 2, True, True, 0, 0), (-25_000, 2, True, True, 0, 0),
    (25_001, 2, True, True, 0, 9), (-25_001, 2, True, True, 0, 9),
    (0, 1, True, True, 0, 6), (0, 2, False, True, 0, 7),
    (0, 2, True, False, 0, 8), (0, 2, True, True, 5, 3),
    (0, 2, True, True, 6, 3), (0, 2, True, True, 7, 5),
])
def test_homing_session(lib, tracker, calibration, points, offset, source, reference,
                        valid, event, reason):
    wide = 1 if event in (5, 7) else 0
    calibration.K[1-wide][:2, :2] *= 1.45
    calibration.write_calibration()
    handle = tracker(booted=False)
    uv = np.stack([calibration.project(points, j) for j in range(2)])
    epoch = lib.dv_tracker_homing_start(handle, 900_000)
    lib.dv_tracker_homing_camera_ready(handle, epoch, 1_000_000)
    for i in range(2):
        ts = 1_000_000 + i*32_000
        lib.dv_tracker_homing_observe_attitude_ex(
            handle, epoch, ts + offset, source, reference, 3, 20, valid)
        stats, packet, *_ = step_uv(lib, handle, calibration, uv, i, full_det=True,
                                    times=(ts, ts, ts+26_000), occlusion=event if i else 0)
        assert stats[:2] == [0, 1] and packet[20] == 2 and not stats[27]
        if not i:
            assert not boot_plan(lib, handle, ts+26_000).valid
    lib.dv_tracker_homing_complete_epoch(handle, epoch, 1_060_000)
    plan = boot_plan(lib, handle, 1_060_000)
    assert plan.reason == reason and plan.valid == (reason == 0)
    assert lib.dv_tracker_get_homing_hint(handle, None) == plan.valid
    assert lib.dv_tracker_homing_start(handle, 1_061_000) == epoch + 1
    assert not lib.dv_tracker_get_homing_hint(handle, None)
    lib.dv_tracker_homing_complete_epoch(handle, epoch, 1_062_000)
    assert boot_plan(lib, handle, 1_063_000).plan == WAIT


@pytest.mark.parametrize("scenario", [
    "early_seen", "cam_late", "missing_home_complete", "remembered_walked_away",
])
def test_synthetic_boot_replay(lib, tracker, calibration, points, scenario):
    calibration.K[1][:2, :2] *= 1.45
    calibration.write_calibration()
    handle = tracker(verified=False, booted=False)
    uv = np.stack([calibration.project(points, j) for j in range(2)])

    def frame(i, event=0):
        ts = 1_000_000 + i*32_000
        lib.dv_tracker_homing_observe_attitude_ex(handle, epoch, ts, 2, True, 0, 20, True)
        stats, packet, *_ = step_uv(lib, handle, calibration, uv, i,
                                    full_det=True, occlusion=event)
        assert stats[1] and packet[20] == 2
        return stats[0]

    epoch = lib.dv_tracker_homing_start(handle, 980_000)
    assert sample(lib, handle, calibration, points, -1, full_det=True)[0][:2] == [0, 1]
    late = scenario == "cam_late"
    for i in range(4):
        if i == (3 if late else 0):
            lib.dv_tracker_homing_camera_ready(handle, epoch, 1_000_000 + i*32_000)
        assert frame(i, 3 if i == 3 else 0) == 0
    if scenario == "missing_home_complete":
        for i in range(160, 168):
            assert frame(i) == 0
            assert boot_plan(lib, handle, 1_000_100 + i*32_000, True).plan == WAIT
        return

    lib.dv_tracker_homing_complete_epoch(handle, epoch, 1_110_000)
    assert frame(4, 3) == 0
    plan = boot_plan(lib, handle, 1_128_100)
    assert (plan.epoch, plan.start, plan.complete) == (epoch, 980_000, 1_110_000)
    assert plan.ready == (1_096_000 if late else 1_000_000)
    if late:
        assert plan.plan == PATROL and plan.trips == 1 and not plan.valid and not plan.saved
        lib.dv_tracker_patrol_begin(handle, epoch, 1_130_000)
        lib.dv_tracker_patrol_finished(handle, epoch)
        assert boot_plan(lib, handle, 1_150_000).plan == STOP
        return

    assert plan.plan == LOOK and plan.saved and plan.valid and not plan.trips
    hint = plan.hint
    assert (hint.camera, hint.attitude, hint.epoch) == (1_064_000, 1_064_000, epoch)
    assert -140 <= hint.base_yaw <= 140 and 1 <= hint.base_pitch <= 60
    assert hint.base_yaw != 0
    assert boot_plan(lib, handle, hint.camera + hint.ttl + 1).plan == PATROL
    if scenario == "early_seen":
        for i in range(5, 10):
            assert frame(i) == (2 if i == 9 else 1)
            assert boot_plan(lib, handle, 1_000_100 + i*32_000, True).plan == RELOCK
        return

    assert frame(5, 5) == 0
    assert boot_plan(lib, handle, 1_160_100, True).plan != RELOCK
    start = 1_161_000
    lib.dv_tracker_patrol_begin(handle, epoch, start)
    plan = boot_plan(lib, handle, start)
    assert plan.plan == PATROL and plan.trips == 1 and not plan.saved
    assert (plan.yaw_min, plan.yaw_max, plan.pitch_min, plan.pitch_max) == (-140, 140, 1, 60)
    for i in range(6, 16):
        assert frame(i, 3 if i % 2 else 5) == 0
    lib.dv_tracker_patrol_begin(handle, epoch, start+500_000)
    assert boot_plan(lib, handle, start+plan.timeout-1).timeout == 1
    assert boot_plan(lib, handle, start+plan.timeout).plan == STOP
    assert boot_plan(lib, handle, start+2*plan.timeout).plan == STOP
    for i in range(320, 326):
        assert frame(i) == 0


@pytest.mark.parametrize("fault,reason", [
    ("duplicate", 4), ("aged", 4), ("legacy", 6), ("reused", 6),
    ("yaw", 10), ("pitch", 10), ("epoch", 13),
])
def test_boot_invalidates_saved_direction(lib, tracker, calibration, points, fault, reason):
    calibration.K[1][:2, :2] *= 1.45
    calibration.write_calibration()
    handle = tracker(booted=False)
    epoch = lib.dv_tracker_homing_start(handle, 900_000)
    lib.dv_tracker_homing_camera_ready(handle, epoch, 1_000_000)
    uv = np.stack([calibration.project(points, j) for j in range(2)])
    for i in range(2):
        ts = 1_000_000 + i*32_000
        lib.dv_tracker_homing_observe_attitude_ex(handle, epoch, ts, 2, True, 0, 20, True)
        sample(lib, handle, calibration, points, i, full_det=True)
    assert boot_plan(lib, handle, ts+100).valid
    capture = ts if fault == "duplicate" else ts+16_000
    if fault == "legacy":
        lib.dv_tracker_homing_observe_attitude(handle, capture, 0, 20, True)
    elif fault != "reused":
        lib.dv_tracker_homing_observe_attitude_ex(
            handle, epoch + (fault == "epoch"), ts+16_000, 2, True,
            -150 if fault == "yaw" else 0, 75 if fault == "pitch" else 20, True)
    now = ts + (100_000 if fault == "aged" else 17_000)
    step_uv(lib, handle, calibration, uv, 2, full_det=True, times=(capture, capture, now))
    plan = boot_plan(lib, handle, now)
    assert not plan.valid and plan.reason == reason


def test_recovery_consecutive_fresh_pair(lib, tracker, calibration, points):
    handle = tracker(verified=False)
    uv = np.stack([calibration.project(points, j) for j in range(2)])
    lib.dv_tracker_homing_start(handle, 900_000)
    lib.dv_tracker_homing_complete(handle, 1_000_000)
    for timestamps in [(999_999, 1_000_000), (1_000_001, 999_999)]:
        result = step_uv(lib, handle, calibration, uv, 0, times=(*timestamps, max(timestamps)+100))
        assert result[0][:2] == [0, 1]
    for i, event in enumerate([6, 0, 0, 7, 0, 0, 7, 0], start=1):
        stats, _ = sample(lib, handle, calibration, points, i, occlusion=event, full_det=True)
        assert stats[0] == (0 if event else 1)
        force, hints = search_hints(lib, handle, 1_000_100 + i*32_000)
        assert force == (3 if event else 0)
        assert hints == ([-1, -1] if event else [600 + 2*i]*2)
    stats, *_ = step_uv(lib, handle, calibration, uv, 9, full_det=True,
                        times=(1_256_000, 1_260_000, 1_260_100))
    assert stats[0] != 2 and int(stats[2]) & (1 << 5)
    for i in range(10, 15):
        stats, _ = sample(lib, handle, calibration, points, i, full_det=True)
        assert stats[0] == (2 if i == 14 else 1)


@pytest.fixture(scope="module")
def baseline_tracker(build_dir):
    # Build the actual pinned sources with the same harness. No checkout or network.
    revision = "49ed8846a3464d8e4b432172deb9a540935ce2d9"
    if subprocess.run(["git", "cat-file", "-e", revision], cwd=ROOT).returncode:
        pytest.skip("offline A/B requires the pinned baseline commit")
    root = build_dir / "baseline"
    root.mkdir()
    archive = subprocess.check_output(["git", "archive", revision, "edge"], cwd=ROOT)
    subprocess.run(["tar", "-xf", "-", "-C", root], input=archive, check=True)
    return load_tracker(compile_core(["clang", "-DBASELINE"], build_dir, "before.so", root),
                        baseline=True)


@pytest.mark.parametrize("scenario", ["tele", "both", "multiple", "prehome"])
def test_synthetic_replay_ab(lib, baseline_tracker, calibration, points, scenario):
    """Count false lock transitions and latency from first eligible capture (32 ms period)."""
    calibration.K[1][:2, :2] *= 1.45
    calibration.write_calibration()
    uv = np.stack([calibration.project(points, cam) for cam in range(2)])
    # Both libraries receive identical UVs, timestamps, face flags and events.
    # The old ABI cannot represent ambiguity or the home-complete event.
    events = []
    if scenario == "prehome":
        for i in range(5):
            ts = 960_000 + i*8_000
            events.append((0, (ts, ts+10, 1_000_000 + i*1_000), "reject"))
        first = 1_000_000
    else:
        events.extend((0, None, "warmup") for _ in range(5))
        if scenario == "multiple":
            events.append((3, None, "loss"))  # enter SEARCHING before ambiguous candidates
        event = {"tele": 1, "both": 3, "multiple": 5}[scenario]
        events.extend((event, None, "reject") for _ in range(6 if event != 1 else 2))
        first = 1_000_000 + len(events)*32_000
    for i in range(5):
        ts = first + i*32_000
        events.append((0, (ts, ts+10, ts+5_000), "eligible"))

    for before, api in [(True, baseline_tracker), (False, lib)]:
        handle = api.fixture_create(os.fsencode(calibration.path), b"", True, 0)
        assert handle
        try:
            if not before:
                api.dv_tracker_homing_start(handle, 900_000)
                api.dv_tracker_homing_complete(handle, 1_000_000)
            false_locks, invalid_lock, latency = 0, False, None
            for i, (event, times, phase) in enumerate(events):
                stats, packet, *_ = step_uv(api, handle, calibration, uv, i, full_det=True,
                                            times=times, occlusion=event)
                locked = stats[0] == 2
                if phase == "warmup" and i == 4:
                    assert locked
                if phase == "loss":
                    assert not locked and stats[1]
                if phase == "reject":
                    false_locks += int(locked and not invalid_lock)
                    invalid_lock = locked
                    if not before:
                        assert not locked and stats[1] and packet[20] == 2
                        if scenario in ("multiple", "prehome"):
                            assert stats[0] == 0 and not stats[27]
                    if i == 5 and scenario in ("both", "tele"):
                        force, hints = search_hints(api, handle, 1_277_999)
                        assert force == 3
                        assert hints == ([-1, -1] if before else
                                         [608, 608] if scenario == "both" else [-1, 608])
                        assert search_hints(api, handle, 1_278_000) == (3, [-1, -1])
                if phase == "eligible" and locked and latency is None:
                    latency = ((times[0]-first)//32_000 + 1, (times[0]-first)//1000)
            unsafe = before and scenario in ("multiple", "prehome")
            assert false_locks == int(unsafe)
            assert latency == ((1, 0) if unsafe else (5, 128))
            print(scenario, "synthetic", "before" if before else "after", false_locks, latency)
        finally:
            api.dv_tracker_destroy(handle)
