"""Synthetic & offline unit tests for scripts/diagnose_motion_stereo.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_motion_stereo as diag  # noqa: E402
from dualvision.calibration import (  # noqa: E402
    CameraIntrinsics,
    StereoCalibration,
    epipolar_matrices,
    save_calibration_bin,
)


def _synthetic_rig(
    *,
    T_mm: tuple[float, float, float] = (-55.0, -0.5, -1.0),
    R_deg: tuple[float, float, float] = (-1.2, 0.7, -0.25),
    dist0: tuple[float, ...] = (-0.38, 0.25, 0.0, 0.0, 0.0),
    dist1: tuple[float, ...] = (-0.46, 0.10, 0.0, 0.0, 0.0),
) -> StereoCalibration:
    k0 = np.array([[2660.0, 0.0, 1820.0], [0.0, 2660.0, 1060.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    k1 = np.array([[2050.0, 0.0, 959.5], [0.0, 2050.0, 539.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam0 = CameraIntrinsics("cam0", (3840, 2160), k0, np.array(dist0, dtype=np.float64), 0.2)
    cam1 = CameraIntrinsics("cam1", (1920, 1080), k1, np.array(dist1, dtype=np.float64), 0.2)
    R, _ = cv2.Rodrigues(np.deg2rad(np.array(R_deg, dtype=np.float64)))
    T = np.array(T_mm, dtype=np.float64)
    E, F = epipolar_matrices(k0, k1, R, T)
    return StereoCalibration(cam0, cam1, R, T, E, F, float(np.linalg.norm(T)), 0.2, 0.1)


def _project_points(cal: StereoCalibration, pts_cam0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(3, dtype=np.float64)
    uv0, _ = cv2.projectPoints(pts_cam0, zero, zero, cal.cam0.K, cal.cam0.dist_coeffs)
    rvec, _ = cv2.Rodrigues(cal.R)
    uv1, _ = cv2.projectPoints(pts_cam0, rvec, cal.T_mm, cal.cam1.K, cal.cam1.dist_coeffs)
    return uv0.reshape(-1, 2), uv1.reshape(-1, 2)


def _synthetic_3d_cloud(n: int = 180, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-120.0, 180.0, size=n)
    ys = rng.uniform(-90.0, 110.0, size=n)
    zs = rng.uniform(420.0, 780.0, size=n)
    return np.column_stack((xs, ys, zs))


def test_clean_synthetic_rig_zero_epipolar_and_accurate_depth():
    cal = _synthetic_rig()
    pts = _synthetic_3d_cloud()
    uv0, uv1 = _project_points(cal, pts)

    ev = diag.evaluate_calibration_on_points(cal, uv0, uv1)
    assert ev["sampson_median_px"] < 1e-4
    assert ev["sampson_p90_px"] < 1e-4
    assert ev["pct_positive_z"] == pytest.approx(100.0)
    assert ev["depth_median_mm"] == pytest.approx(float(np.median(pts[:, 2])), abs=0.05)

    sweep = diag.sweep_orientation_modes(cal, uv0, uv1)
    assert sweep[0]["cam0_mode"] == "none"
    assert sweep[0]["cam1_mode"] == "none"
    assert sweep[0]["sampson_median_px"] < 1e-4
    assert sweep[0]["pct_positive_z"] == pytest.approx(100.0)
    # Every non-identity orientation must have clear epipolar error (>0.5 px) or lose cheirality (<90% Z>0)
    for alt in sweep[1:]:
        assert alt["sampson_median_px"] > 0.5 or alt["pct_positive_z"] < 90.0


def test_orientation_sweep_detects_cam1_rot180_mismatch():
    cal = _synthetic_rig()
    pts = _synthetic_3d_cloud()
    uv0, uv1_true = _project_points(cal, pts)
    w1, h1 = cal.cam1.resolution
    uv1_wrong = diag.apply_uv_orientation(uv1_true, w1, h1, "rot180")

    ev_raw = diag.evaluate_calibration_on_points(cal, uv0, uv1_wrong)
    assert ev_raw["sampson_median_px"] > 50.0

    sweep = diag.sweep_orientation_modes(cal, uv0, uv1_wrong)
    assert sweep[0]["cam0_mode"] == "none"
    assert sweep[0]["cam1_mode"] == "rot180"
    assert sweep[0]["sampson_median_px"] < 1e-4
    assert sweep[0]["pct_positive_z"] == pytest.approx(100.0)


def test_opposite_tx_sign_produces_negative_depth_and_large_sampson():
    cal_true = _synthetic_rig(T_mm=(-55.0, -0.5, -1.0))
    cal_old_wrong_sign = _synthetic_rig(T_mm=(+55.0, +8.0, +0.5), R_deg=(-0.6, 1.75, 0.44))
    pts = _synthetic_3d_cloud()
    uv0, uv1 = _project_points(cal_true, pts)

    ev = diag.evaluate_calibration_on_points(cal_old_wrong_sign, uv0, uv1)
    assert ev["sampson_median_px"] > 30.0
    assert ev["pct_positive_z"] == pytest.approx(0.0)
    assert ev["depth_median_mm"] < 0.0


def test_rigid_pitch_roll_shift_reproduces_70px_error_and_distinguishes_from_dty():
    cal_board = _synthetic_rig(T_mm=(-55.0, -0.5, -1.0), R_deg=(-1.2, 0.7, -0.25))
    # Simulate a physical ~2.2 deg pitch + ~1.0 deg roll shift between board capture and runtime
    dR_true, _ = cv2.Rodrigues(np.deg2rad(np.array([-2.2, 0.0, 1.0])))
    R_runtime = dR_true @ cal_board.R
    E_rt, F_rt = epipolar_matrices(cal_board.cam0.K, cal_board.cam1.K, R_runtime, cal_board.T_mm)
    cal_runtime = StereoCalibration(
        cal_board.cam0, cal_board.cam1, R_runtime, cal_board.T_mm, E_rt, F_rt, cal_board.baseline_mm, 0.2, 0.1
    )

    pts_board = _synthetic_3d_cloud(n=150, seed=1)
    pts_motion = _synthetic_3d_cloud(n=220, seed=2)
    bu0, bu1 = _project_points(cal_board, pts_board)
    mu0, mu1 = _project_points(cal_runtime, pts_motion)

    # Under board calibration, runtime data shows ~70px Sampson error with 100% positive Z
    ev = diag.evaluate_calibration_on_points(cal_board, mu0, mu1)
    assert 55.0 < ev["sampson_median_px"] < 95.0
    assert ev["pct_positive_z"] == pytest.approx(100.0)

    # Model-free raw pixel shift inside board bbox detects the large vertical offset
    shift = diag.compare_raw_pixel_shift(bu0, bu1, mu0, mu1)
    assert shift["overlap_count"] > 50
    assert shift["dv1_median_px"] > 60.0

    # Diagnostic perturbation probe recovers dR accurately while dTy leaves depth-dependent error
    probe = diag.diagnostic_perturbation_probe(cal_board, mu0, mu1)
    rd = probe["rigid_rotation_delta"]
    ty = probe["vertical_baseline_delta"]
    assert rd["sampson_median_px"] < 0.05
    assert rd["dR_deg_xyz"][0] == pytest.approx(-2.2, abs=0.05)
    assert rd["dR_deg_xyz"][2] == pytest.approx(1.0, abs=0.05)
    assert ty["sampson_p90_px"] > 10.0 * rd["sampson_p90_px"]


def test_vertical_baseline_shift_distinguished_from_pure_rotation():
    cal_board = _synthetic_rig(T_mm=(-55.0, 0.0, 0.0), R_deg=(0.0, 0.0, 0.0))
    cal_shifted_ty = _synthetic_rig(T_mm=(-55.0, +25.0, 0.0), R_deg=(0.0, 0.0, 0.0))
    pts = _synthetic_3d_cloud(n=240, seed=9)
    uv0, uv1 = _project_points(cal_shifted_ty, pts)

    probe = diag.diagnostic_perturbation_probe(cal_board, uv0, uv1)
    assert probe["vertical_baseline_delta"]["sampson_median_px"] < 0.05
    assert probe["vertical_baseline_delta"]["dTy_mm"] == pytest.approx(25.0, abs=0.2)
    assert probe["cam1_vertical_shift"]["sampson_p90_px"] > 15.0


def test_cli_json_end_to_end_and_readonly_on_dvsc(tmp_path: Path):
    cal_new = _synthetic_rig(T_mm=(-55.0, -0.5, -1.0), R_deg=(-1.2, 0.7, -0.25))
    cal_old = _synthetic_rig(T_mm=(+55.0, +8.0, +0.5), R_deg=(-0.6, 1.75, 0.44))
    new_dvsc = save_calibration_bin(cal_new, tmp_path / "new.dvsc")
    old_dvsc = save_calibration_bin(cal_old, tmp_path / "old.dvsc")
    new_before = new_dvsc.read_bytes()
    old_before = old_dvsc.read_bytes()

    # Create a 5-frame stationary synthetic motion status JSON
    pts15 = _synthetic_3d_cloud(n=15, seed=42)
    uv0, uv1 = _project_points(cal_new, pts15)
    samples = []
    for i in range(5):
        samples.append(
            {
                "t_rel_ms": i * 33.0,
                "status": {
                    "seq": 100 + i,
                    "timestamp_us": (1000 + i * 33) * 1000,
                    "sync_delta_ms": 4.5,
                    "cam0_face_ok": True,
                    "cam1_face_ok": True,
                    "cam0_size": [3840, 2160],
                    "cam1_size": [1920, 1080],
                    "cam0_uv": uv0.tolist() + [[0.0, 0.0]] * 10,
                    "cam0_conf": [0.99] * 15 + [0.0] * 10,
                    "cam1_uv": uv1.tolist() + [[0.0, 0.0]] * 10,
                    "cam1_conf": [0.99] * 15 + [0.0] * 10,
                    "safety": {"skull_common_count": 0},
                },
            }
        )
    motion_json = tmp_path / "motion.json"
    motion_json.write_text(json.dumps({"format": "dualvision-motion-status", "samples": samples}), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/diagnose_motion_stereo.py"),
            "--motion",
            str(motion_json),
            "--old-dvsc",
            str(old_dvsc),
            "--new-dvsc",
            str(new_dvsc),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["motion"]["total_frames"] == 5
    assert out["calibrations"]["new"]["all_points"]["sampson_median_px"] < 1e-4
    assert out["calibrations"]["old"]["all_points"]["pct_positive_z"] == pytest.approx(0.0)
    assert new_dvsc.read_bytes() == new_before
    assert old_dvsc.read_bytes() == old_before
