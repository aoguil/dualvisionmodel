"""Unit and CLI tests for 50 cm heterogeneous sparse DLT, closed-loop calibration, and R-channel glare suppression."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from dualvision.calibration import (
    DEFAULT_BOARD,
    CameraIntrinsics,
    StereoCalibration,
    calibrate_stereo_from_pairs,
    epipolar_matrices,
    save_calibration,
    save_calibration_bin,
)
from dualvision.glare_weight import (
    compute_glare_weight_map,
    compute_point_glare_weights,
    triangulate_observations_2d,
    triangulate_sparse_points_weighted,
)
from dualvision.spec_25pt import POINT_COUNT, Observation2D
from dualvision.triangulation import project_cam0_points

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "verify_stereo_50cm.py"


def _load_verify_module():
    spec = importlib.util.spec_from_file_location("verify_stereo_50cm", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_stereo_50cm"] = module
    spec.loader.exec_module(module)
    return module


def _make_wide_distortion_hetero_calib(baseline_mm: float = 68.0) -> StereoCalibration:
    """Heterogeneous 2880x1616 + 1920x1080 rig with strong radial & tangential distortion."""
    cam0 = CameraIntrinsics(
        name="cam0_sc530ai",
        resolution=(2880, 1616),
        K=np.array([[2180.0, 0.0, 1452.0], [0.0, 2174.0, 804.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.array([-0.155, 0.058, 0.0018, -0.0014, -0.018], dtype=np.float64),
        reproj_rms_px=0.0,
    )
    cam1 = CameraIntrinsics(
        name="cam1_gc2093",
        resolution=(1920, 1080),
        K=np.array([[1510.0, 0.0, 954.0], [0.0, 1506.0, 544.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.array([0.112, -0.042, -0.0015, 0.0012, 0.012], dtype=np.float64),
        reproj_rms_px=0.0,
    )
    R = cv2.Rodrigues(np.deg2rad(np.array([0.8, 5.2, -0.6], dtype=np.float64)))[0]
    raw_t = np.array([-1.0, 0.02, 0.04], dtype=np.float64)
    T_mm = raw_t * (baseline_mm / float(np.linalg.norm(raw_t)))
    E, F = epipolar_matrices(cam0.K, cam1.K, R, T_mm)
    calib = StereoCalibration(
        cam0=cam0,
        cam1=cam1,
        R=R,
        T_mm=T_mm,
        E=E,
        F=F,
        baseline_mm=float(np.linalg.norm(T_mm)),
        stereo_rms_px=0.0,
        epipolar_median_px=0.0,
        pairs_used=0,
        source_mode="unit_test",
    )
    calib.validate()
    return calib


def test_heterogeneous_wide_distortion_50cm_sparse_dlt_accuracy() -> None:
    """Scenario 1: 2880x1616 + 1920x1080 with strong Brown-Conrady distortion & subpixel noise at 500 mm."""
    calib = _make_wide_distortion_hetero_calib(baseline_mm=68.0)
    rng = np.random.default_rng(101)

    xs = np.linspace(-180.0, 170.0, 6)
    ys = np.linspace(-130.0, 130.0, 6)
    gx, gy = np.meshgrid(xs, ys)
    gz = 500.0 + rng.uniform(-35.0, 35.0, size=gx.size)
    pts_gt = np.column_stack((gx.ravel(), gy.ravel(), gz))

    ideal0, ideal1 = project_cam0_points(pts_gt, calib)
    obs0 = ideal0 + rng.normal(0.0, 0.22, size=ideal0.shape)
    obs1 = ideal1 + rng.normal(0.0, 0.22, size=ideal1.shape)

    for refine_flag in (False, True):
        res = triangulate_sparse_points_weighted(obs0, obs1, calib, refine=refine_flag)
        assert res.points_cam0_mm.shape == pts_gt.shape
        assert bool(np.all(res.valid_mask))
        euclid = np.linalg.norm(res.points_cam0_mm - pts_gt, axis=1)
        euclid_rmse = float(np.sqrt(np.mean(euclid ** 2)))
        reproj_rmse = float(np.sqrt(np.mean(res.reproj_err_px ** 2)))
        assert euclid_rmse <= 3.0, f"refine={refine_flag} RMSE {euclid_rmse:.3f} mm > 3.0 mm"
        assert float(np.max(euclid)) <= 3.0
        assert reproj_rmse < 0.6


def test_closed_loop_calibrate_stereo_from_pairs_at_50cm() -> None:
    """Scenario 2: Estimate (K0,D0),(K1,D1),(R,T) via calibrate_stereo_from_pairs and verify 50 cm 3D & distances."""
    mod = _load_verify_module()
    calib_gt = mod.make_heterogeneous_50cm_rig(baseline_mm=72.0)
    calib_pairs = mod.synthesize_calibration_pairs(calib_gt, count=12, seed=77)
    calib_est = calibrate_stereo_from_pairs(calib_pairs, DEFAULT_BOARD)
    calib_est.validate()

    assert calib_est.cam0.resolution == (2880, 1616)
    assert calib_est.cam1.resolution == (1920, 1080)
    assert abs(calib_est.baseline_mm - calib_gt.baseline_mm) < 1.0

    pts_gt = mod.build_50cm_anatomical_test_points(target_distance_mm=500.0)
    rng = np.random.default_rng(88)
    p0_ideal, p1_ideal = project_cam0_points(pts_gt, calib_gt)
    obs0 = p0_ideal + rng.normal(0.0, 0.18, size=p0_ideal.shape)
    obs1 = p1_ideal + rng.normal(0.0, 0.18, size=p1_ideal.shape)

    tri = triangulate_sparse_points_weighted(obs0, obs1, calib_est)
    assert bool(np.all(tri.valid_mask))

    euclid = np.linalg.norm(tri.points_cam0_mm - pts_gt, axis=1)
    euclid_rmse = float(np.sqrt(np.mean(euclid ** 2)))
    assert euclid_rmse <= 3.0

    idx_i, idx_j = np.triu_indices(len(pts_gt), k=1)
    dist_pred = np.linalg.norm(tri.points_cam0_mm[idx_i] - tri.points_cam0_mm[idx_j], axis=1)
    dist_true = np.linalg.norm(pts_gt[idx_i] - pts_gt[idx_j], axis=1)
    dist_rmse = float(np.sqrt(np.mean((dist_pred - dist_true) ** 2)))
    assert dist_rmse <= 3.0


def test_r_channel_saturation_and_local_red_glare_suppression() -> None:
    """Scenario 3: Full-frame R=255 and localized alar/mouth red glare spots suppress weights to 0 without flyers."""
    mod = _load_verify_module()
    calib = mod.make_heterogeneous_50cm_rig(baseline_mm=75.0)
    pts_gt = mod.build_50cm_anatomical_test_points(target_distance_mm=500.0)
    rng = np.random.default_rng(303)
    obs0, obs1 = project_cam0_points(pts_gt, calib)
    obs0 = obs0 + rng.normal(0.0, 0.15, size=obs0.shape)
    obs1 = obs1 + rng.normal(0.0, 0.15, size=obs1.shape)

    w0, h0 = calib.cam0.resolution
    w1, h1 = calib.cam1.resolution

    # 3a: Normal bright skin & white paper are NOT falsely suppressed, grayscale works too
    skin_img0 = np.full((h0, w0, 3), (144, 174, 224), dtype=np.uint8)
    clean_img1 = np.full((h1, w1, 3), (245, 245, 245), dtype=np.uint8)
    assert np.allclose(compute_point_glare_weights(skin_img0, obs0), 1.0)
    assert np.allclose(compute_point_glare_weights(clean_img1, obs1), 1.0)

    gray_img = np.full((120, 160), 180, dtype=np.uint8)
    gray_img[50:60, 70:80] = 255
    gray_w = compute_point_glare_weights(gray_img, np.array([[75.0, 55.0], [20.0, 20.0]]))
    assert gray_w[0] == 0.0 and gray_w[1] == 1.0

    # 3b: Single-camera full R-channel saturation (R=255) blocks all 25 points cleanly
    full_red_cam1 = np.zeros((h1, w1, 3), dtype=np.uint8)
    full_red_cam1[:, :, 2] = 255
    assert float(np.max(compute_glare_weight_map(full_red_cam1))) == 0.0
    gw1_full = compute_point_glare_weights(full_red_cam1, obs1)
    assert np.all(gw1_full == 0.0)
    tri_full_sat = triangulate_sparse_points_weighted(
        obs0, obs1, calib, glare_weights0=np.ones(len(pts_gt)), glare_weights1=gw1_full
    )
    assert not bool(np.any(tri_full_sat.valid_mask))
    assert np.all(tri_full_sat.points_cam0_mm == 0.0)

    # 3c: Localized red glare spots on P7/P8 (alar) and P9/P10 (mouth corners) with severe disparity pull
    img0 = skin_img0.copy()
    img1 = skin_img1 = np.full((h1, w1, 3), (144, 174, 224), dtype=np.uint8)
    obs0_glare = obs0.copy()
    obs1_glare = obs1.copy()

    # P7 (left alar) saturated R=255 in cam0; P9 (left mouth) strong unsaturated red R=242 in cam0
    obs0_glare[7] += np.array([28.0, 0.0])  # horizontal epipolar-aligned flyer pull!
    obs0_glare[9] += np.array([-24.0, 0.0])
    mod.paint_red_glare_spot(img0, obs0_glare[7], core_radius_px=9, peak_bgr=(40, 50, 255))
    mod.paint_red_glare_spot(img0, obs0_glare[9], core_radius_px=9, peak_bgr=(45, 60, 242))

    # P8 (right alar) & P10 (right mouth) glared in cam1
    obs1_glare[8] += np.array([-26.0, 0.0])
    obs1_glare[10] += np.array([22.0, 0.0])
    mod.paint_red_glare_spot(img1, obs1_glare[8], core_radius_px=9, peak_bgr=(30, 40, 255))
    mod.paint_red_glare_spot(img1, obs1_glare[10], core_radius_px=9, peak_bgr=(255, 255, 255))

    # Verify smooth transition exists around localized spot in weight map
    wmap0 = compute_glare_weight_map(img0)
    assert float(wmap0.min()) == 0.0 and float(wmap0.max()) == 1.0
    assert bool(np.any((wmap0 > 0.0) & (wmap0 < 1.0)))

    # Without glare suppression, horizontal disparity pull creates huge >40 mm depth flyers
    tri_unsuppressed = triangulate_sparse_points_weighted(obs0_glare, obs1_glare, calib)
    flyer_errs = np.linalg.norm(tri_unsuppressed.points_cam0_mm[[7, 8, 9, 10]] - pts_gt[[7, 8, 9, 10]], axis=1)
    assert float(np.max(flyer_errs)) > 30.0

    # With glare suppression, contaminated points are strictly rejected (weight=0, valid=False)
    gw0 = compute_point_glare_weights(img0, obs0_glare)
    gw1 = compute_point_glare_weights(img1, obs1_glare)
    assert np.all(gw0[[7, 9]] == 0.0)
    assert np.all(gw1[[8, 10]] == 0.0)

    tri_safe = triangulate_sparse_points_weighted(
        obs0_glare, obs1_glare, calib, glare_weights0=gw0, glare_weights1=gw1, min_confidence=0.5
    )
    contaminated = [7, 8, 9, 10]
    clean = [i for i in range(len(pts_gt)) if i not in contaminated]
    assert not bool(np.any(tri_safe.valid_mask[contaminated]))
    assert np.all(tri_safe.points_cam0_mm[contaminated] == 0.0)

    assert bool(np.all(tri_safe.valid_mask[clean]))
    clean_euclid = np.linalg.norm(tri_safe.points_cam0_mm[clean] - pts_gt[clean], axis=1)
    assert float(np.sqrt(np.mean(clean_euclid ** 2))) <= 3.0


def test_degenerate_and_invalid_inputs_safely_rejected() -> None:
    """Scenario 4: Non-finite coords, out-of-bounds pixels, low weights, negative depth, and parallel rays."""
    calib = _make_wide_distortion_hetero_calib(baseline_mm=70.0)
    good_pt = np.array([[0.0, 0.0, 500.0]], dtype=np.float64)
    g0, g1 = project_cam0_points(good_pt, calib)

    # Parallel rays (same normalized ray direction in cam0 and cam1 -> 0 intersection angle)
    ray_cam0 = np.array([0.02, -0.01, 1.0], dtype=np.float64)
    ray_cam1 = calib.R @ ray_cam0
    par0, _ = cv2.projectPoints(ray_cam0.reshape(1, 3) * 1000.0, np.zeros(3), np.zeros(3), calib.cam0.K, calib.cam0.dist_coeffs)
    par1, _ = cv2.projectPoints(ray_cam1.reshape(1, 3) * 1000.0, np.zeros(3), np.zeros(3), calib.cam1.K, calib.cam1.dist_coeffs)

    # Behind camera / negative depth ray pair (reversed disparity so rays intersect at Z < 0)
    behind_pt = np.array([[0.0, 0.0, -500.0]], dtype=np.float64)
    # Construct image coordinates matching -X/Z in cam0 and -(R X + T)/Z1 in cam1:
    xc1_behind = calib.R @ behind_pt[0] + calib.T_mm
    neg_n0 = behind_pt[0, :2] / behind_pt[0, 2]
    neg_n1 = xc1_behind[:2] / xc1_behind[2]
    neg0 = np.array([[calib.cam0.K[0, 0] * neg_n0[0] + calib.cam0.K[0, 2], calib.cam0.K[1, 1] * neg_n0[1] + calib.cam0.K[1, 2]]])
    neg1 = np.array([[calib.cam1.K[0, 0] * neg_n1[0] + calib.cam1.K[0, 2], calib.cam1.K[1, 1] * neg_n1[1] + calib.cam1.K[1, 2]]])

    p0 = np.vstack([
        g0,                                 # 0: valid 500 mm point
        [[np.nan, 400.0]],                  # 1: NaN u0
        [[500.0, np.inf]],                  # 2: Inf v0
        [[-0.5, 400.0]],                    # 3: negative out-of-bounds u0
        [[2880.0, 400.0]],                  # 4: >= width out-of-bounds u0
        g0,                                 # 5: out-of-bounds in cam1
        par0.reshape(1, 2),                 # 6: parallel rays (angle ~ 0 deg)
        neg0,                               # 7: negative depth intersection (Z < 0)
        g0,                                 # 8: large vertical epipolar error
        g0,                                 # 9: effective weight below min_confidence
        g0,                                 # 10: NaN confidence
    ])
    p1 = np.vstack([
        g1,                                 # 0: valid
        g1,                                 # 1: NaN in p0
        g1,                                 # 2: Inf in p0
        g1,                                 # 3: OOB in p0
        g1,                                 # 4: OOB in p0
        [[900.0, 1080.0]],                  # 5: >= height out-of-bounds v1
        par1.reshape(1, 2),                 # 6: parallel rays
        neg1,                               # 7: negative depth
        g1 + np.array([[0.0, 20.0]]),       # 8: epipolar violation
        g1,                                 # 9: low weight
        g1,                                 # 10: NaN confidence
    ])
    conf0 = np.ones(len(p0), dtype=np.float64)
    conf0[9] = 0.8
    conf0[10] = np.nan
    gw0 = np.ones(len(p0), dtype=np.float64)
    gw0[9] = 0.5  # effective_w = 0.4 < min_confidence=0.5

    img0_dummy = np.full((1616, 2880, 3), 120, dtype=np.uint8)
    pt_gw_chk = compute_point_glare_weights(img0_dummy, p0[:5])
    assert pt_gw_chk[0] == 1.0
    assert np.all(pt_gw_chk[1:5] == 0.0)

    with np.errstate(all="raise"):
        res = triangulate_sparse_points_weighted(
            p0, p1, calib, confidence0=conf0, glare_weights0=gw0, min_confidence=0.5
        )

    assert bool(res.valid_mask[0]) is True
    assert not bool(np.any(res.valid_mask[1:]))
    assert np.all(res.points_cam0_mm[1:] == 0.0)
    assert np.isfinite(res.points_cam0_mm).all()
    assert np.isfinite(res.effective_weights).all()
    assert np.isfinite(res.reproj_err_px).all()
    assert np.isfinite(res.epipolar_err_px).all()
    assert float(np.linalg.norm(res.points_cam0_mm[0] - good_pt[0])) < 0.05

    # Empty N=0 array
    empty_res = triangulate_sparse_points_weighted(np.empty((0, 2)), np.empty((0, 2)), calib)
    assert empty_res.points_cam0_mm.shape == (0, 3)
    assert empty_res.valid_mask.shape == (0,)

    with pytest.raises(ValueError):
        triangulate_sparse_points_weighted(g0, g1, calib, min_confidence=0.0)
    with pytest.raises(ValueError):
        compute_glare_weight_map(np.zeros((10, 10), dtype=np.float32))


def test_asymmetric_glare_transition_weights_and_observation2d_contract() -> None:
    """Verify sqrt(w) asymmetric weighting favors clean camera and aligns with 25-pt Observation2D."""
    calib = _make_wide_distortion_hetero_calib(baseline_mm=75.0)
    pts_gt = np.linspace([-40.0, -30.0, 485.0], [40.0, 35.0, 515.0], POINT_COUNT)
    p0_clean, p1_clean = project_cam0_points(pts_gt, calib)

    # Perturb vertical (orthogonal-to-epipolar) coordinate in cam1 within epipolar gate (~1.8 px)
    p1_noisy = p1_clean.copy()
    p1_noisy[:, 1] += 1.6

    equal_w = triangulate_sparse_points_weighted(
        p0_clean, p1_noisy, calib, glare_weights0=np.ones(POINT_COUNT), glare_weights1=np.ones(POINT_COUNT)
    )
    downweighted_cam1 = triangulate_sparse_points_weighted(
        p0_clean, p1_noisy, calib, glare_weights0=np.ones(POINT_COUNT), glare_weights1=np.full(POINT_COUNT, 0.52)
    )
    assert bool(np.all(equal_w.valid_mask)) and bool(np.all(downweighted_cam1.valid_mask))
    # Downweighting noisy cam1 keeps reconstructed points strictly closer to clean cam0's ray
    assert float(np.mean(downweighted_cam1.reproj_err_px[:, 0])) < float(np.mean(equal_w.reproj_err_px[:, 0]))

    # Verify 25-slot Observation2D sequence handling with missing slot (P16) and glared slot (P7)
    obs0 = []
    obs1 = []
    for idx in range(POINT_COUNT):
        if idx == 16:
            obs0.append(Observation2D(0.0, 0.0, 0.0, 0.0))
            obs1.append(Observation2D(0.0, 0.0, 0.0, 0.0))
        elif idx == 7:
            obs0.append(Observation2D(float(p0_clean[idx, 0]), float(p0_clean[idx, 1]), 0.95, 0.0))
            obs1.append(Observation2D(float(p1_clean[idx, 0]), float(p1_clean[idx, 1]), 0.95, 1.0))
        else:
            obs0.append(Observation2D(float(p0_clean[idx, 0]), float(p0_clean[idx, 1]), 0.95, 1.0))
            obs1.append(Observation2D(float(p1_clean[idx, 0]), float(p1_clean[idx, 1]), 0.95, 1.0))

    res25 = triangulate_observations_2d(obs0, obs1, calib, min_confidence=0.5)
    assert res25.points_cam0_mm.shape == (POINT_COUNT, 3)
    assert not bool(res25.valid_mask[16])
    assert not bool(res25.valid_mask[7])
    valid_other = [i for i in range(POINT_COUNT) if i not in (7, 16)]
    assert bool(np.all(res25.valid_mask[valid_other]))
    assert float(np.max(np.linalg.norm(res25.points_cam0_mm[valid_other] - pts_gt[valid_other], axis=1))) < 0.05


def test_verify_stereo_50cm_cli_end_to_end(tmp_path: Path) -> None:
    """Scenario 5: Subprocess CLI verification for both synthetic and fixture (.dvsc/.json) modes."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    out_synth = tmp_path / "synthetic_report.json"
    proc_synth = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--mode", "synthetic", "--output", str(out_synth)],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_synth.returncode == 0, f"stderr={proc_synth.stderr}"
    report = json.loads(proc_synth.stdout)
    assert out_synth.is_file()
    assert json.loads(out_synth.read_text(encoding="utf-8")) == report

    required_keys = {
        "mode",
        "target_distance_mm",
        "axis_mae_mm",
        "axis_rmse_mm",
        "euclidean_mean_mm",
        "euclidean_rmse_mm",
        "euclidean_p95_mm",
        "euclidean_max_mm",
        "reproj_rmse_px",
        "glare_rejected_count",
        "threshold_mm",
        "passed",
    }
    assert required_keys.issubset(report.keys())
    assert set(report["axis_mae_mm"].keys()) == {"x", "y", "z"}
    assert set(report["axis_rmse_mm"].keys()) == {"x", "y", "z"}
    assert report["mode"] == "synthetic"
    assert report["passed"] is True
    assert report["threshold_mm"] == pytest.approx(3.0)
    assert report["euclidean_rmse_mm"] <= 3.0
    assert report["glare_rejected_count"] == 3

    # Also verify fixture mode with saved .dvsc binary calibration and 50 cm board image pair
    mod = _load_verify_module()
    calib_gt = mod.make_heterogeneous_50cm_rig(baseline_mm=75.0)
    dvsc_path = tmp_path / "stereo.dvsc"
    json_path = tmp_path / "stereo.json"
    save_calibration_bin(calib_gt, dvsc_path)
    save_calibration(calib_gt, json_path)

    fixture_dir = tmp_path / "board_50cm"
    fixture_dir.mkdir()
    board_center = np.array([7 * 35.0 * 0.5, 5 * 35.0 * 0.5, 0.0], dtype=np.float64)
    R_board = cv2.Rodrigues(np.deg2rad(np.array([6.0, -8.0, 3.0])))[0]
    t_board = np.array([0.0, 0.0, 500.0], dtype=np.float64) - R_board @ board_center
    pair, _ = mod.render_distorted_charuco_pair(calib_gt, R_board, t_board, pair_id=0)
    assert cv2.imwrite(str(fixture_dir / "cam0_0000.png"), pair.cam0.image_bgr)
    assert cv2.imwrite(str(fixture_dir / "cam1_0000.png"), pair.cam1.image_bgr)

    out_fix = tmp_path / "fixture_report.json"
    proc_fix = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--mode",
            "fixture",
            "--calib",
            str(dvsc_path),
            "--input-dir",
            str(fixture_dir),
            "--output",
            str(out_fix),
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_fix.returncode == 0, f"stderr={proc_fix.stderr}"
    fix_report = json.loads(proc_fix.stdout)
    assert fix_report["mode"] == "fixture"
    assert fix_report["passed"] is True
    assert fix_report["euclidean_rmse_mm"] <= 3.0
    assert fix_report["pairwise_distance_rmse_mm"] <= 3.0

    # Verify non-zero exit code when threshold is intentionally tighter than noise floor
    proc_fail = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--mode",
            "synthetic",
            "--calib",
            str(json_path),
            "--noise-std-px",
            "0.35",
            "--threshold-mm",
            "0.01",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc_fail.returncode != 0
    fail_report = json.loads(proc_fail.stdout)
    assert fail_report["passed"] is False
