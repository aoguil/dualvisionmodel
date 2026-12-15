"""Synthetic ground-truth, degraded-scenario, and baseline stability tests for edge/nir25/core.c."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from dualvision.calibration import (
    CameraIntrinsics,
    StereoCalibration,
    epipolar_matrices,
    load_calibration_bin,
    save_calibration_bin,
)
from dualvision.personal_skull import DEFAULT_SKULL_TEMPLATE, load_personal_skull

ROOT = Path(__file__).resolve().parents[2]
CHECKSET_DIR = ROOT / "outputs/motion_diagnosis/checkset"
LIVE355_PATH = CHECKSET_DIR / "live355.json"
CANDIDATE_DVSC = CHECKSET_DIR / "candidate_30p3.dvsc"
ME01_PATH = ROOT / "captures/profiles/me_01/skull_template.json"

_HARNESS_C = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "nir25/nir25.h"
#include "nir25/core.c"
#include "nir25/stereo.c"

int eval_fit_case(const char *dvsc_path,
                  const double tmpl[NIR25_SKULL_COUNT][3],
                  int use_personal,
                  const double uv0[15][2],
                  const double uv1[15][2],
                  const int valid[15],
                  double *out_legacy_rmse,
                  double *out_final_rmse,
                  double *out_fit_points_out,
                  double *out_fit_axes_out,
                  int *out_refined_used,
                  int *out_common_count,
                  uint32_t *out_cutoff_reasons) {
    nir25_calibration_t cal;
    if (!nir25_calibration_load(dvsc_path, &cal)) {
        return -1;
    }
    nir25_session_t s;
    nir25_init(&s, NULL, NULL);
    nir25_configure(&s, &cal, false, 5.0, 1.5);
    if (use_personal && !nir25_session_set_template(&s, tmpl)) {
        return -2;
    }

    nir25_frame_input_t in;
    memset(&in, 0, sizeof(in));
    in.frame_id = 1u;
    in.calibration_crc32 = cal.crc32;
    in.target_id = NIR25_TARGET_NONE;
    in.cam0.timestamp_us = 100000u;
    in.cam0.width_px = cal.w0;
    in.cam0.height_px = cal.h0;
    in.cam1.timestamp_us = 100000u;
    in.cam1.width_px = cal.w1;
    in.cam1.height_px = cal.h1;
    for (int i = 0; i < 15; ++i) {
        if (valid[i]) {
            in.cam0.points[i] = (nir25_observation_2d_t){uv0[i][0], uv0[i][1], 0.99, 1.0};
            in.cam1.points[i] = (nir25_observation_2d_t){uv1[i][0], uv1[i][1], 0.99, 1.0};
        }
    }
    in.gate.eval_timestamp_us = 110000u;
    in.gate.max_pair_skew_us = 25000u;
    in.gate.max_frame_age_us = 80000u;
    in.gate.min_confidence = 0.35;
    in.gate.spot_reff_mm = 25.0;
    in.gate.post_eval_delay_s = 0.035;
    in.gate.eyelid_clearance_mm = 2.0;
    in.gate.beam_direction_cam0[2] = 1.0;

    nir25_frame_result_t r_full;
    nir25_evaluate(&s, &in, &r_full);
    *out_cutoff_reasons = r_full.safety.cutoff_reasons;
    *out_common_count = (int)r_full.safety.skull_common_count;
    if (r_full.safety.skull_common_count < NIR25_MIN_SKULL_COMMON_POINTS) {
        return 1;
    }

    skull_fit fit;
    double legacy_rmse = 0.0;
    if (!fit_skull(&s, &r_full, &fit) ||
        !skull_rmse(&s.calibration, &in, &r_full, &fit, &legacy_rmse)) {
        return 2;
    }
    skull_fit before = fit;
    double final_rmse = legacy_rmse;
    if (use_personal) {
        refine_metric_skull(&s, &in, &r_full, &fit, &final_rmse);
    }
    *out_legacy_rmse = legacy_rmse;
    *out_final_rmse = final_rmse;
    *out_refined_used = (memcmp(&before, &fit, sizeof(fit)) != 0) ? 1 : 0;
    if (out_fit_points_out) {
        for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
            out_fit_points_out[3u * i + 0u] = fit.points[i].x;
            out_fit_points_out[3u * i + 1u] = fit.points[i].y;
            out_fit_points_out[3u * i + 2u] = fit.points[i].z;
        }
    }
    if (out_fit_axes_out) {
        for (unsigned col = 0; col < 3u; ++col) {
            out_fit_axes_out[0u * 3u + col] = fit.axes[col].x;
            out_fit_axes_out[1u * 3u + col] = fit.axes[col].y;
            out_fit_axes_out[2u * 3u + col] = fit.axes[col].z;
        }
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def core_fit_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    build_dir = tmp_path_factory.mktemp("nir25_fit_stability")
    src_path = build_dir / "fit_harness.c"
    lib_path = build_dir / "libfit_harness.so"
    src_path.write_text(_HARNESS_C, encoding="utf-8")
    subprocess.run(
        [
            os.environ.get("CC", "cc"),
            "-shared",
            "-fPIC",
            "-O2",
            "-std=c99",
            "-I",
            str(ROOT / "edge"),
            str(src_path),
            str(ROOT / "edge/nir25/wire.c"),
            "-lm",
            "-o",
            str(lib_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(lib_path))
    lib.eval_fit_case.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.eval_fit_case.restype = ctypes.c_int
    return lib


def _synthetic_rig() -> StereoCalibration:
    k0 = np.array([[2663.0, 0.0, 1812.0], [0.0, 2664.0, 1060.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    k1 = np.array([[2048.0, 0.0, 959.5], [0.0, 2051.0, 539.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam0 = CameraIntrinsics("cam0", (3840, 2160), k0, np.array([-0.38, 0.25, 0.0, 0.0, 0.0]), 0.2)
    cam1 = CameraIntrinsics("cam1", (1920, 1080), k1, np.array([-0.46, 0.10, 0.0, 0.0, 0.0]), 0.2)
    R, _ = cv2.Rodrigues(np.deg2rad(np.array([-3.35, 1.25, -0.05], dtype=np.float64)))
    T = np.array([-55.03, 1.40, -1.90], dtype=np.float64)
    E, F = epipolar_matrices(k0, k1, R, T)
    return StereoCalibration(cam0, cam1, R, T, E, F, float(np.linalg.norm(T)), 0.3, 0.2)


def _project_pair(cal: StereoCalibration, pts3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(3, dtype=np.float64)
    rvec, _ = cv2.Rodrigues(cal.R)
    p0, _ = cv2.projectPoints(pts3d, zero, zero, cal.cam0.K, cal.cam0.dist_coeffs)
    p1, _ = cv2.projectPoints(pts3d, rvec, cal.T_mm, cal.cam1.K, cal.cam1.dist_coeffs)
    return p0.reshape(-1, 2), p1.reshape(-1, 2)


def _run_core_fit(
    lib: ctypes.CDLL,
    dvsc_path: Path,
    template: np.ndarray,
    uv0: np.ndarray,
    uv1: np.ndarray,
    valid: np.ndarray,
    *,
    use_personal: bool = True,
) -> dict[str, object]:
    tmpl_c = np.ascontiguousarray(template, dtype=np.float64)
    uv0_c = np.ascontiguousarray(uv0[:15], dtype=np.float64)
    uv1_c = np.ascontiguousarray(uv1[:15], dtype=np.float64)
    valid_c = np.ascontiguousarray(valid[:15], dtype=np.int32)
    fit_pts = np.zeros((19, 3), dtype=np.float64)
    fit_axes = np.zeros((3, 3), dtype=np.float64)
    legacy_rmse = ctypes.c_double(0.0)
    final_rmse = ctypes.c_double(0.0)
    refined = ctypes.c_int(0)
    common = ctypes.c_int(0)
    reasons = ctypes.c_uint32(0)

    rc = lib.eval_fit_case(
        str(dvsc_path).encode("utf-8"),
        tmpl_c.ctypes.data,
        1 if use_personal else 0,
        uv0_c.ctypes.data,
        uv1_c.ctypes.data,
        valid_c.ctypes.data,
        ctypes.byref(legacy_rmse),
        ctypes.byref(final_rmse),
        fit_pts.ctypes.data,
        fit_axes.ctypes.data,
        ctypes.byref(refined),
        ctypes.byref(common),
        ctypes.byref(reasons),
    )
    return {
        "rc": rc,
        "legacy_rmse": legacy_rmse.value,
        "final_rmse": final_rmse.value,
        "fit_points": fit_pts,
        "fit_axes": fit_axes,
        "refined_used": bool(refined.value),
        "common": common.value,
        "cutoff_reasons": reasons.value,
    }


def _rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    rel = R_est @ R_gt.T
    cos_a = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


@pytest.mark.parametrize(
    "euler_deg",
    [(0.0, 0.0, 0.0), (0.0, 40.0, 0.0), (-30.0, 15.0, 12.0), (15.0, -35.0, -10.0)],
)
def test_clean_synthetic_ground_truth_recovers_exact_pose(
    core_fit_lib: ctypes.CDLL, tmp_path: Path, euler_deg: tuple[float, float, float]
):
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    R_pose, _ = cv2.Rodrigues(np.deg2rad(np.array(euler_deg, dtype=np.float64)))
    R_gt = R_pose @ np.diag([1.0, -1.0, -1.0])
    t_gt = np.array([12.0, -18.0, 500.0], dtype=np.float64)
    pts_gt = tmpl[:15] @ R_gt.T + t_gt
    uv0, uv1 = _project_pair(cal, pts_gt)

    res = _run_core_fit(core_fit_lib, dvsc, tmpl, uv0, uv1, np.ones(15, dtype=np.int32))
    assert res["rc"] == 0
    assert res["common"] == 15
    assert res["final_rmse"] < 1e-6
    assert _rotation_error_deg(res["fit_axes"], R_gt) < 1e-4
    assert np.max(np.linalg.norm(res["fit_points"][:15] - pts_gt, axis=1)) < 1e-3


def test_noisy_stereo_refine_metric_beats_3d_umeyama_and_passes_gate(
    core_fit_lib: ctypes.CDLL, tmp_path: Path
):
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    R_pose, _ = cv2.Rodrigues(np.deg2rad(np.array([-15.0, 30.0, 5.0])))
    R_gt = R_pose @ np.diag([1.0, -1.0, -1.0])
    t_gt = np.array([0.0, 0.0, 500.0])
    pts_gt = tmpl[:15] @ R_gt.T + t_gt
    uv0_gt, uv1_gt = _project_pair(cal, pts_gt)

    rng = np.random.default_rng(2026)
    legacy_rmses, final_rmses, rot_errs = [], [], []
    for _ in range(25):
        u0 = uv0_gt + rng.normal(0.0, 1.5, uv0_gt.shape)
        u1 = uv1_gt + rng.normal(0.0, 0.75, uv1_gt.shape)
        res = _run_core_fit(core_fit_lib, dvsc, tmpl, u0, u1, np.ones(15, dtype=np.int32))
        assert res["rc"] == 0
        assert res["refined_used"]
        legacy_rmses.append(res["legacy_rmse"])
        final_rmses.append(res["final_rmse"])
        rot_errs.append(_rotation_error_deg(res["fit_axes"], R_gt))

    assert np.median(final_rmses) < 0.7 * np.median(legacy_rmses)
    assert np.max(final_rmses) < 3.0
    assert np.median(rot_errs) < 1.0


def test_disparity_z_outlier_recovers_rigid_pose_and_preserves_unweighted_rmse_gate(
    core_fit_lib: ctypes.CDLL, tmp_path: Path
):
    """A 35 px horizontal disparity error has ~0 epipolar error (creates ~120 mm Z spike).

    refine_metric_skull must recover the true rigid pose from corrupted 3D Umeyama
    while keeping the full unweighted skull_rmse above 4.0 px (fail-closed safety).
    """
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    R_gt = np.diag([1.0, -1.0, -1.0])
    t_gt = np.array([0.0, 0.0, 500.0])
    pts_gt = tmpl[:15] @ R_gt.T + t_gt
    uv0, uv1 = _project_pair(cal, pts_gt)
    uv1_bad = uv1.copy()
    uv1_bad[3, 0] += 35.0  # P3 right outer eye horizontal disparity outlier

    res = _run_core_fit(core_fit_lib, dvsc, tmpl, uv0, uv1_bad, np.ones(15, dtype=np.int32))
    assert res["rc"] == 0
    assert res["refined_used"]
    assert res["legacy_rmse"] > 15.0
    assert res["final_rmse"] < 0.35 * res["legacy_rmse"]
    # Safety gate must still trip REPROJ_RMSE_TOO_HIGH (bit 2 = 0x4) on the real outlier
    assert res["final_rmse"] > 4.0
    assert (res["cutoff_reasons"] & (1 << 2)) != 0
    # Rigid upper-face pose itself stays accurate
    assert _rotation_error_deg(res["fit_axes"], R_gt) < 0.5


def test_mouth_expression_preserves_upper_face_and_trips_safety_gate(
    core_fit_lib: ctypes.CDLL, tmp_path: Path
):
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    R_gt = np.diag([1.0, -1.0, -1.0])
    t_gt = np.array([0.0, 0.0, 500.0])
    pts_gt = tmpl[:15] @ R_gt.T + t_gt
    pts_expr = pts_gt.copy()
    pts_expr[9:13, 1] += 10.0  # 10 mm mouth/chin drop
    uv0, uv1 = _project_pair(cal, pts_expr)

    res = _run_core_fit(core_fit_lib, dvsc, tmpl, uv0, uv1, np.ones(15, dtype=np.int32))
    assert res["rc"] == 0
    assert res["refined_used"]
    # Rigid upper face P0..P8 remains locked within 1.5 mm of ground truth
    upper_err = np.max(np.linalg.norm(res["fit_points"][:9] - pts_gt[:9], axis=1))
    assert upper_err < 1.5
    # Unweighted skull_rmse still reflects real P9..P12 error and trips safety gate
    assert res["final_rmse"] > 4.0
    assert (res["cutoff_reasons"] & (1 << 2)) != 0


def test_degraded_partial_skull_and_insufficient_points_behavior(
    core_fit_lib: ctypes.CDLL, tmp_path: Path
):
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    R_pose, _ = cv2.Rodrigues(np.deg2rad(np.array([0.0, 45.0, 0.0])))
    R_gt = R_pose @ np.diag([1.0, -1.0, -1.0])
    pts_gt = tmpl[:15] @ R_gt.T + np.array([0.0, 0.0, 500.0])
    uv0_gt, uv1_gt = _project_pair(cal, pts_gt)
    rng = np.random.default_rng(7)

    # 4 near-planar eye corners + 1 px noise must stay finite and converge cleanly
    mask4 = np.zeros(15, dtype=np.int32)
    mask4[:4] = 1
    for _ in range(15):
        u0 = uv0_gt + rng.normal(0.0, 1.0, uv0_gt.shape)
        u1 = uv1_gt + rng.normal(0.0, 0.5, uv1_gt.shape)
        res = _run_core_fit(core_fit_lib, dvsc, tmpl, u0, u1, mask4)
        assert res["rc"] == 0
        assert np.isfinite(res["final_rmse"])
        assert res["final_rmse"] < 2.5

    # Only 3 points must fail closed with NIR25_CUTOFF_TOO_FEW_SKULL_POINTS (bit 1 = 0x2)
    mask3 = np.zeros(15, dtype=np.int32)
    mask3[:3] = 1
    res3 = _run_core_fit(core_fit_lib, dvsc, tmpl, uv0_gt, uv1_gt, mask3)
    assert res3["rc"] == 1
    assert (res3["cutoff_reasons"] & (1 << 1)) != 0


def test_stale_template_scale_mismatch_reproduces_over_4px_floor(
    core_fit_lib: ctypes.CDLL, tmp_path: Path
):
    """Reproduces the me_01 stale-template mechanism: 3.5% scale + 3 mm shape mismatch
    exceeds the 4.0 px gate even with zero observation noise and exact stereo calibration."""
    cal = _synthetic_rig()
    dvsc = save_calibration_bin(cal, tmp_path / "rig.dvsc")
    tmpl_true = np.asarray(DEFAULT_SKULL_TEMPLATE, dtype=np.float64)
    rng = np.random.default_rng(99)
    tmpl_stale = tmpl_true * 1.035 + rng.normal(0.0, 2.5, tmpl_true.shape)
    R_gt = np.diag([1.0, -1.0, -1.0])
    pts_gt = tmpl_true[:15] @ R_gt.T + np.array([0.0, 0.0, 500.0])
    uv0, uv1 = _project_pair(cal, pts_gt)

    res = _run_core_fit(core_fit_lib, dvsc, tmpl_stale, uv0, uv1, np.ones(15, dtype=np.int32))
    assert res["rc"] == 0
    assert res["final_rmse"] > 4.0
    assert (res["cutoff_reasons"] & (1 << 2)) != 0


def test_live355_baseline_reproduction_with_exact_c99_core(core_fit_lib: ctypes.CDLL):
    if not (LIVE355_PATH.is_file() and CANDIDATE_DVSC.is_file() and ME01_PATH.is_file()):
        pytest.skip("Checkset live355 baseline fixtures not present")

    cal = load_calibration_bin(CANDIDATE_DVSC)
    me01 = np.asarray(load_personal_skull(ME01_PATH)["points_mm"], dtype=np.float64)
    samples = json.loads(LIVE355_PATH.read_text(encoding="utf-8"))["samples"]

    board_rmses, leg_rmses, fin_rmses = [], [], []
    accepted = 0
    for s in samples:
        sf = s.get("safety", {})
        if not sf.get("reproj_valid"):
            continue
        pts = s["points_3d"][:15]
        valid = np.array([1 if p["source"] == 1 else 0 for p in pts], dtype=np.int32)
        if int(valid.sum()) < 4:
            continue
        xyz = np.array([p["xyz_mm"] for p in pts], dtype=np.float64)
        uv0, uv1 = _project_pair(cal, xyz)
        res = _run_core_fit(core_fit_lib, CANDIDATE_DVSC, me01, uv0, uv1, valid)
        assert res["rc"] == 0
        assert np.isfinite(res["final_rmse"])
        board_rmses.append(float(sf["reproj_rmse_px"]))
        leg_rmses.append(float(res["legacy_rmse"]))
        fin_rmses.append(float(res["final_rmse"]))
        accepted += int(res["refined_used"])

    assert len(fin_rmses) == 279
    # Exact C99 core.c reproduces the ~6.31 px baseline (within 0.5 px of raw-2D board median)
    assert abs(float(np.median(fin_rmses)) - float(np.median(board_rmses))) < 0.5
    # refine_metric_skull substantially outperforms raw 3D Umeyama fit_skull (~9.7 px -> ~6.0 px)
    assert float(np.median(fin_rmses)) < float(np.median(leg_rmses)) - 2.5
    assert accepted > 200
