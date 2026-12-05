#!/usr/bin/env python3
"""Offline 50 cm heterogeneous stereo sparse DLT & R-channel glare verification CLI."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dualvision.calibration import (  # noqa: E402
    DEFAULT_BOARD,
    CameraIntrinsics,
    StereoCalibration,
    _board_detector,
    calibrate_stereo_from_pairs,
    epipolar_matrices,
    load_calibration,
    load_calibration_bin,
)
from dualvision.capture import CameraFrame, FixtureFrameSource, StereoFramePair  # noqa: E402
from dualvision.glare_weight import (  # noqa: E402
    compute_point_glare_weights,
    triangulate_sparse_points_weighted,
)
from dualvision.triangulation import project_cam0_points  # noqa: E402


@dataclass(frozen=True)
class SyntheticRigSpec:
    """Heterogeneous RV1126B-like stereo rig (2880x1616 + 1920x1080) with distortion."""

    calib_gt: StereoCalibration


def make_heterogeneous_50cm_rig(
    *,
    baseline_mm: float = 75.0,
    euler_deg: tuple[float, float, float] = (0.5, 5.5, -0.4),
) -> StereoCalibration:
    """Build ground-truth heterogeneous stereo calibration with radial+tangential distortion."""
    if not np.isfinite(baseline_mm) or baseline_mm <= 10.0:
        raise ValueError(f"baseline_mm must be > 10 mm, got {baseline_mm}")
    cam0 = CameraIntrinsics(
        name="cam0_sc530ai",
        resolution=(2880, 1616),
        K=np.array([[2220.0, 0.0, 1446.0], [0.0, 2215.0, 812.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.array([-0.085, 0.032, 0.0008, -0.0006, -0.010], dtype=np.float64),
        reproj_rms_px=0.0,
    )
    cam1 = CameraIntrinsics(
        name="cam1_gc2093",
        resolution=(1920, 1080),
        K=np.array([[1545.0, 0.0, 965.0], [0.0, 1542.0, 536.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        dist_coeffs=np.array([-0.065, 0.024, -0.0007, 0.0005, -0.008], dtype=np.float64),
        reproj_rms_px=0.0,
    )
    rx, ry, rz = np.deg2rad(euler_deg)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]])
    R = Ry @ Rx @ Rz

    raw_dir = np.array([-1.0, 0.016, 0.033], dtype=np.float64)
    T_mm = raw_dir * (float(baseline_mm) / float(np.linalg.norm(raw_dir)))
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
        source_mode="synthetic_gt",
    )
    calib.validate()
    return calib


def _undistort_grid_rays(
    ug: np.ndarray,
    vg: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    iters: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    xd = (ug - K[0, 2]) / K[0, 0]
    yd = (vg - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2, k3 = (float(D[i]) for i in range(5))
    x = xd.copy()
    y = yd.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        r4 = r2 * r2
        rad = 1.0 + k1 * r2 + k2 * r4 + k3 * (r4 * r2)
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (xd - dx) / rad
        y = (yd - dy) / rad
    return x, y


def _build_charuco_texture(board_config: Mapping[str, Any] | None = None, sq_px: int = 140) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = DEFAULT_BOARD | dict(board_config or {})
    cols, rows = int(cfg["cols"]), int(cfg["rows"])
    square_mm = float(cfg["square_mm"])
    marker_mm = float(cfg["marker_mm"])
    dict_id = getattr(cv2.aruco, str(cfg["dictionary"]))
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard((cols, rows), square_mm, marker_mm, dictionary)
    board.setLegacyPattern(bool(cfg.get("legacy_pattern", False)))
    raw_tex = board.generateImage((cols * sq_px, rows * sq_px), marginSize=0, borderBits=1)
    tex = np.clip(np.rint(15.0 + (raw_tex.astype(np.float64) / 255.0) * 227.0), 0, 255).astype(np.uint8)
    return tex, cfg


def render_distorted_charuco_pair(
    calib_gt: StereoCalibration,
    R_board_to_cam0: np.ndarray,
    t_board_in_cam0_mm: np.ndarray,
    *,
    board_tex: np.ndarray | None = None,
    board_config: Mapping[str, Any] | None = None,
    pair_id: int = 0,
    sync_delta_ms: float = 2.0,
) -> tuple[StereoFramePair, np.ndarray]:
    """Render a synchronized distorted ChArUco stereo pair and return true 3D corners in ``cam0``."""
    if board_tex is None or board_config is None:
        board_tex, cfg = _build_charuco_texture(board_config)
    else:
        cfg = DEFAULT_BOARD | dict(board_config)

    cols, rows = int(cfg["cols"]), int(cfg["rows"])
    square_mm = float(cfg["square_mm"])
    board_w_mm = cols * square_mm
    board_h_mm = rows * square_mm
    margin_mm = 18.0

    corners_local = np.array(
        [[(i + 1) * square_mm, (j + 1) * square_mm, 0.0] for j in range(rows - 1) for i in range(cols - 1)],
        dtype=np.float64,
    )
    corners_cam0 = (R_board_to_cam0 @ corners_local.T).T + t_board_in_cam0_mm.reshape(1, 3)

    outer_local = np.array(
        [
            [-margin_mm, -margin_mm, 0.0],
            [board_w_mm + margin_mm, -margin_mm, 0.0],
            [board_w_mm + margin_mm, board_h_mm + margin_mm, 0.0],
            [-margin_mm, board_h_mm + margin_mm, 0.0],
        ],
        dtype=np.float64,
    )
    outer_cam0 = (R_board_to_cam0 @ outer_local.T).T + t_board_in_cam0_mm.reshape(1, 3)
    outer_px0, outer_px1 = project_cam0_points(outer_cam0, calib_gt)

    tex_h, tex_w = board_tex.shape
    tex_f = board_tex.astype(np.float64)
    rendered_imgs: list[np.ndarray] = []

    views = (
        (calib_gt.cam0, outer_px0, R_board_to_cam0, t_board_in_cam0_mm.reshape(3)),
        (
            calib_gt.cam1,
            outer_px1,
            calib_gt.R @ R_board_to_cam0,
            calib_gt.R @ t_board_in_cam0_mm.reshape(3) + calib_gt.T_mm.reshape(3),
        ),
    )

    for camera, outer_px, R_bc, t_bc in views:
        w_img, h_img = camera.resolution
        bg_row = np.linspace(112, 148, h_img, dtype=np.uint8)[:, None]
        gray_img = np.broadcast_to(bg_row, (h_img, w_img)).copy()

        x_min = max(0, int(math.floor(float(outer_px[:, 0].min()))) - 16)
        x_max = min(w_img, int(math.ceil(float(outer_px[:, 0].max()))) + 16)
        y_min = max(0, int(math.floor(float(outer_px[:, 1].min()))) - 16)
        y_max = min(h_img, int(math.ceil(float(outer_px[:, 1].max()))) + 16)

        if x_max > x_min and y_max > y_min:
            n_cam = R_bc[:, 2]
            d_plane = float(np.dot(n_cam, t_bc))
            u_axis = R_bc[:, 0]
            v_axis = R_bc[:, 1]

            us = np.arange(x_min, x_max, dtype=np.float64)
            vs = np.arange(y_min, y_max, dtype=np.float64)
            ug, vg = np.meshgrid(us, vs)
            xr, yr = _undistort_grid_rays(ug, vg, camera.K, camera.dist_coeffs)
            denom = n_cam[0] * xr + n_cam[1] * yr + n_cam[2]
            valid_ray = np.abs(denom) > 1e-6
            z_hit = np.where(valid_ray, d_plane / np.where(valid_ray, denom, 1.0), -1.0)

            px = xr * z_hit - t_bc[0]
            py = yr * z_hit - t_bc[1]
            pz = z_hit - t_bc[2]
            bx = u_axis[0] * px + u_axis[1] * py + u_axis[2] * pz
            by = v_axis[0] * px + v_axis[1] * py + v_axis[2] * pz

            in_paper = (
                (z_hit > 50.0)
                & (bx >= -margin_mm)
                & (bx <= board_w_mm + margin_mm)
                & (by >= -margin_mm)
                & (by <= board_h_mm + margin_mm)
            )
            in_board = (
                (z_hit > 50.0)
                & (bx >= 0.0)
                & (bx < board_w_mm)
                & (by >= 0.0)
                & (by < board_h_mm)
            )

            patch = gray_img[y_min:y_max, x_min:x_max]
            patch[in_paper] = 242

            tx = np.clip((bx[in_board] / board_w_mm) * tex_w - 0.5, 0.0, tex_w - 1.001)
            ty = np.clip((by[in_board] / board_h_mm) * tex_h - 0.5, 0.0, tex_h - 1.001)
            x0_i = np.floor(tx).astype(np.int32)
            y0_i = np.floor(ty).astype(np.int32)
            fx = tx - x0_i
            fy = ty - y0_i
            sampled = (
                tex_f[y0_i, x0_i] * (1.0 - fx) * (1.0 - fy)
                + tex_f[y0_i, x0_i + 1] * fx * (1.0 - fy)
                + tex_f[y0_i + 1, x0_i] * (1.0 - fx) * fy
                + tex_f[y0_i + 1, x0_i + 1] * fx * fy
            )
            patch[in_board] = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)

        bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
        rendered_imgs.append(bgr)

    ts0 = 1000.0 + pair_id * 33.333
    ts1 = ts0 + sync_delta_ms
    pair = StereoFramePair(
        pair_id=pair_id,
        cam0=CameraFrame(calib_gt.cam0.name, rendered_imgs[0], ts0, pair_id),
        cam1=CameraFrame(calib_gt.cam1.name, rendered_imgs[1], ts1, pair_id),
        sync_delta_ms=abs(sync_delta_ms),
        source_mode="synthetic_calib",
    )
    return pair, corners_cam0


def synthesize_calibration_pairs(
    calib_gt: StereoCalibration,
    *,
    count: int = 14,
    seed: int = 2026,
    board_config: Mapping[str, Any] | None = None,
) -> list[StereoFramePair]:
    """Generate well-conditioned multi-pose ChArUco stereo pairs spanning shared FOV and tilts."""
    if count < 4:
        raise ValueError(f"Need at least 4 synthetic calibration poses, got {count}")
    tex, cfg = _build_charuco_texture(board_config)
    cols, rows = int(cfg["cols"]), int(cfg["rows"])
    square_mm = float(cfg["square_mm"])
    board_center_local = np.array([cols * square_mm * 0.5, rows * square_mm * 0.5, 0.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    anchor_poses = [
        (0.0, 0.0, 500.0, 0.0, 0.0, 0.0),
        (-110.0, -70.0, 460.0, 22.0, -24.0, 6.0),
        (95.0, -65.0, 470.0, 20.0, 24.0, -7.0),
        (-105.0, 75.0, 480.0, -22.0, -22.0, -8.0),
        (95.0, 75.0, 490.0, -20.0, 25.0, 8.0),
        (0.0, -85.0, 410.0, 26.0, 5.0, -12.0),
        (10.0, 85.0, 420.0, -26.0, -6.0, 11.0),
        (-125.0, 5.0, 540.0, 4.0, -28.0, 14.0),
        (115.0, -5.0, 550.0, -5.0, 28.0, -14.0),
        (-60.0, -45.0, 610.0, 18.0, 20.0, 16.0),
        (65.0, 50.0, 620.0, -19.0, -21.0, -15.0),
        (0.0, 0.0, 390.0, -14.0, 16.0, 4.0),
    ]

    pairs: list[StereoFramePair] = []
    for idx in range(count):
        if idx < len(anchor_poses):
            cx, cy, cz, ax, ay, az = anchor_poses[idx]
        else:
            cx = float(rng.uniform(-115.0, 105.0))
            cy = float(rng.uniform(-80.0, 80.0))
            cz = float(rng.uniform(400.0, 620.0))
            ax = float(rng.uniform(-25.0, 25.0))
            ay = float(rng.uniform(-26.0, 26.0))
            az = float(rng.uniform(-16.0, 16.0))
        rx, ry, rz = np.deg2rad((ax, ay, az))
        R_bc = (
            cv2.Rodrigues(np.array([0.0, ry, 0.0]))[0]
            @ cv2.Rodrigues(np.array([rx, 0.0, 0.0]))[0]
            @ cv2.Rodrigues(np.array([0.0, 0.0, rz]))[0]
        )
        t_bc = np.array([cx, cy, cz], dtype=np.float64) - R_bc @ board_center_local
        pair, _ = render_distorted_charuco_pair(
            calib_gt,
            R_bc,
            t_bc,
            board_tex=tex,
            board_config=cfg,
            pair_id=idx,
        )
        pairs.append(pair)
    return pairs


def build_50cm_anatomical_test_points(target_distance_mm: float = 500.0) -> np.ndarray:
    """Generate 25 realistic head/ear/neck 3D points (mm) centered around ``target_distance_mm``."""
    z0 = float(target_distance_mm)
    offsets = np.array(
        [
            # P0..P3: inner/outer canthi
            [18.0, -32.0, -14.0],
            [46.0, -34.0, -4.0],
            [-18.0, -32.0, -14.0],
            [-46.0, -34.0, -4.0],
            # P4..P8: nasion, bridge, nose tip, alar edges
            [0.0, -36.0, -20.0],
            [0.0, -18.0, -30.0],
            [0.0, -2.0, -38.0],
            [17.0, 2.0, -20.0],
            [-17.0, 2.0, -20.0],
            # P9..P14: mouth corners, upper lip, chin, zygomatic
            [25.0, 28.0, -18.0],
            [-25.0, 28.0, -18.0],
            [0.0, 22.0, -26.0],
            [0.0, 62.0, -16.0],
            [56.0, -6.0, 2.0],
            [-56.0, -6.0, 2.0],
            # P15..P18: left/right tragus & upper helix
            [78.0, -4.0, 34.0],
            [80.0, -32.0, 38.0],
            [-78.0, -4.0, 34.0],
            [-80.0, -32.0, 38.0],
            # P19..P24: sternal notch, anterior neck, lateral neck, neck-shoulder
            [0.0, 128.0, 18.0],
            [0.0, 92.0, 8.0],
            [42.0, 86.0, 26.0],
            [-42.0, 86.0, 26.0],
            [86.0, 124.0, 36.0],
            [-86.0, 124.0, 36.0],
        ],
        dtype=np.float64,
    )
    mean_dz = float(np.mean(offsets[:, 2]))
    pts = offsets.copy()
    pts[:, 2] = z0 + (offsets[:, 2] - mean_dz)
    return pts


def paint_red_glare_spot(
    image_bgr: np.ndarray,
    center_uv_px: Sequence[float],
    *,
    core_radius_px: int = 9,
    halo_sigma_px: float = 7.0,
    peak_bgr: tuple[int, int, int] = (45, 55, 255),
) -> np.ndarray:
    """Overlay a realistic NIR / red LED saturated glare spot onto ``image_bgr`` in-place."""
    h, w = image_bgr.shape[:2]
    cu, cv_y = float(center_uv_px[0]), float(center_uv_px[1])
    span = int(math.ceil(core_radius_px + 3.0 * halo_sigma_px)) + 2
    x0 = max(0, int(math.floor(cu)) - span)
    x1 = min(w, int(math.ceil(cu)) + span + 1)
    y0 = max(0, int(math.floor(cv_y)) - span)
    y1 = min(h, int(math.ceil(cv_y)) + span + 1)
    if x1 <= x0 or y1 <= y0:
        return image_bgr

    ug, vg = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    dist = np.hypot(ug - cu, vg - cv_y)
    excess = np.maximum(0.0, dist - float(core_radius_px))
    alpha = np.exp(-0.5 * (excess / max(halo_sigma_px, 1e-6)) ** 2)

    patch = image_bgr[y0:y1, x0:x1].astype(np.float64)
    target = np.asarray(peak_bgr, dtype=np.float64).reshape(1, 1, 3)
    blended = patch * (1.0 - alpha[:, :, None]) + target * alpha[:, :, None]
    image_bgr[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return image_bgr


def _load_any_calibration(path: Path) -> StereoCalibration:
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file does not exist: {path}")
    raw_head = path.read_bytes()[:4]
    if path.suffix.lower() in {".dvsc", ".bin"} or raw_head == b"DVSC":
        return load_calibration_bin(path)
    return load_calibration(path)


def _pairwise_distance_errors_mm(pred_xyz: np.ndarray, ref_xyz: np.ndarray) -> np.ndarray:
    if len(pred_xyz) < 2:
        return np.zeros(0, dtype=np.float64)
    idx_i, idx_j = np.triu_indices(len(pred_xyz), k=1)
    d_pred = np.linalg.norm(pred_xyz[idx_i] - pred_xyz[idx_j], axis=1)
    d_ref = np.linalg.norm(ref_xyz[idx_i] - ref_xyz[idx_j], axis=1)
    return np.abs(d_pred - d_ref)


def _fit_rigid_se3_kabsch(source_mm: np.ndarray, target_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit pure metric SE(3) (unit scale s=1) mapping ``source_mm`` onto ``target_mm``."""
    src_mean = np.mean(source_mm, axis=0)
    dst_mean = np.mean(target_mm, axis=0)
    src_c = source_mm - src_mean
    dst_c = target_mm - dst_mean
    cov = dst_c.T @ src_c
    u_mat, _, vt_mat = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(u_mat @ vt_mat) >= 0.0 else -1.0
    R_fit = u_mat @ np.diag([1.0, 1.0, det_sign]) @ vt_mat
    t_fit = dst_mean - R_fit @ src_mean
    return R_fit, t_fit


def _summarize_3d_errors(
    diff_xyz_mm: np.ndarray,
    reproj_pairs_px: np.ndarray,
    pairwise_err_mm: np.ndarray,
) -> dict[str, Any]:
    abs_xyz = np.abs(diff_xyz_mm)
    axis_mae = np.mean(abs_xyz, axis=0)
    axis_rmse = np.sqrt(np.mean(diff_xyz_mm ** 2, axis=0))
    euclid = np.linalg.norm(diff_xyz_mm, axis=1)
    reproj_rmse = float(np.sqrt(np.mean(reproj_pairs_px ** 2))) if reproj_pairs_px.size else 0.0
    pw_mae = float(np.mean(pairwise_err_mm)) if pairwise_err_mm.size else 0.0
    pw_rmse = float(np.sqrt(np.mean(pairwise_err_mm ** 2))) if pairwise_err_mm.size else 0.0
    pw_max = float(np.max(pairwise_err_mm)) if pairwise_err_mm.size else 0.0
    return {
        "axis_mae_mm": {
            "x": round(float(axis_mae[0]), 4),
            "y": round(float(axis_mae[1]), 4),
            "z": round(float(axis_mae[2]), 4),
        },
        "axis_rmse_mm": {
            "x": round(float(axis_rmse[0]), 4),
            "y": round(float(axis_rmse[1]), 4),
            "z": round(float(axis_rmse[2]), 4),
        },
        "euclidean_mean_mm": round(float(np.mean(euclid)), 4),
        "euclidean_rmse_mm": round(float(np.sqrt(np.mean(euclid ** 2))), 4),
        "euclidean_p95_mm": round(float(np.percentile(euclid, 95)), 4),
        "euclidean_max_mm": round(float(np.max(euclid)), 4),
        "reproj_rmse_px": round(reproj_rmse, 4),
        "pairwise_distance_mae_mm": round(pw_mae, 4),
        "pairwise_distance_rmse_mm": round(pw_rmse, 4),
        "pairwise_distance_max_mm": round(pw_max, 4),
    }


def run_synthetic_verification(
    *,
    calib_path: Path | None = None,
    calib_source: str = "board-pairs",
    target_distance_mm: float = 500.0,
    baseline_mm: float = 75.0,
    noise_std_px: float = 0.20,
    calib_pairs: int = 14,
    glare_point_count: int = 3,
    threshold_mm: float = 3.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run offline synthetic heterogeneous stereo 50 cm sparse DLT + glare rejection verification."""
    if not np.isfinite(target_distance_mm) or target_distance_mm <= 100.0:
        raise ValueError(f"target_distance_mm must be > 100 mm, got {target_distance_mm}")
    if not np.isfinite(noise_std_px) or noise_std_px < 0.0:
        raise ValueError(f"noise_std_px must be >= 0, got {noise_std_px}")
    if not np.isfinite(threshold_mm) or threshold_mm <= 0.0:
        raise ValueError(f"threshold_mm must be > 0, got {threshold_mm}")

    calib_gt = make_heterogeneous_50cm_rig(baseline_mm=baseline_mm)
    if calib_path is not None:
        calib_used = _load_any_calibration(calib_path)
        calib_label = "file"
    elif calib_source == "board-pairs":
        pairs = synthesize_calibration_pairs(calib_gt, count=calib_pairs, seed=seed)
        calib_used = calibrate_stereo_from_pairs(pairs, DEFAULT_BOARD)
        calib_label = "board-pairs"
    elif calib_source == "oracle":
        calib_used = calib_gt
        calib_label = "oracle"
    else:
        raise ValueError(f"Unsupported calib_source: {calib_source}")

    points_gt_mm = build_50cm_anatomical_test_points(target_distance_mm=target_distance_mm)
    n_total = len(points_gt_mm)
    if not (0 <= glare_point_count < n_total):
        raise ValueError(f"glare_point_count must be in [0, {n_total - 1}], got {glare_point_count}")

    ideal0_px, ideal1_px = project_cam0_points(points_gt_mm, calib_gt)
    rng = np.random.default_rng(seed + 99)
    obs0_px = ideal0_px + rng.normal(0.0, noise_std_px, size=ideal0_px.shape)
    obs1_px = ideal1_px + rng.normal(0.0, noise_std_px, size=ideal1_px.shape)

    w0, h0 = calib_gt.cam0.resolution
    w1, h1 = calib_gt.cam1.resolution
    # Base skin-like unsaturated BGR canvas
    img0_bgr = np.full((h0, w0, 3), (138, 166, 206), dtype=np.uint8)
    img1_bgr = np.full((h1, w1, 3), (138, 166, 206), dtype=np.uint8)

    candidate_glare_indices = [7, 9, 8, 10, 6, 11]
    glare_indices = candidate_glare_indices[:glare_point_count]
    for k, pt_idx in enumerate(glare_indices):
        if k % 2 == 0:
            paint_red_glare_spot(img0_bgr, obs0_px[pt_idx], core_radius_px=10, halo_sigma_px=7.0)
            # Corrupt the glared observation to simulate red-spot centroid pull if not suppressed
            obs0_px[pt_idx] = obs0_px[pt_idx] + np.array([18.0, -6.0])
            paint_red_glare_spot(img0_bgr, obs0_px[pt_idx], core_radius_px=10, halo_sigma_px=7.0)
        else:
            paint_red_glare_spot(img1_bgr, obs1_px[pt_idx], core_radius_px=10, halo_sigma_px=7.0)
            obs1_px[pt_idx] = obs1_px[pt_idx] + np.array([-16.0, 5.0])
            paint_red_glare_spot(img1_bgr, obs1_px[pt_idx], core_radius_px=10, halo_sigma_px=7.0)

    gw0 = compute_point_glare_weights(img0_bgr, obs0_px)
    gw1 = compute_point_glare_weights(img1_bgr, obs1_px)
    tri = triangulate_sparse_points_weighted(
        obs0_px,
        obs1_px,
        calib_used,
        glare_weights0=gw0,
        glare_weights1=gw1,
        min_confidence=0.5,
    )

    glare_mask_low = (tri.effective_weights[:, 0] < 0.5) | (tri.effective_weights[:, 1] < 0.5)
    glare_rejected_count = int(np.sum(glare_mask_low & (~tri.valid_mask)))

    expected_clean_mask = np.ones(n_total, dtype=bool)
    expected_clean_mask[glare_indices] = False

    valid_idx = np.flatnonzero(tri.valid_mask)
    if valid_idx.size < 4:
        raise RuntimeError(f"Too few valid triangulated points ({valid_idx.size}/{n_total})")

    pred_valid = tri.points_cam0_mm[valid_idx]
    gt_valid = points_gt_mm[valid_idx]
    diff_xyz = pred_valid - gt_valid
    pw_err = _pairwise_distance_errors_mm(pred_valid, gt_valid)
    metrics = _summarize_3d_errors(diff_xyz, tri.reproj_err_px[valid_idx], pw_err)

    all_glare_blocked = all(not bool(tri.valid_mask[i]) for i in glare_indices)
    all_clean_solved = bool(np.all(tri.valid_mask[expected_clean_mask]))
    passed = bool(
        all_glare_blocked
        and all_clean_solved
        and glare_rejected_count == glare_point_count
        and metrics["euclidean_rmse_mm"] <= threshold_mm
        and metrics["pairwise_distance_rmse_mm"] <= threshold_mm
        and metrics["reproj_rmse_px"] <= 4.0
    )

    return {
        "mode": "synthetic",
        "target_distance_mm": round(float(target_distance_mm), 3),
        "measured_mean_z_mm": round(float(np.mean(pred_valid[:, 2])), 4),
        **metrics,
        "glare_rejected_count": glare_rejected_count,
        "valid_point_count": int(valid_idx.size),
        "total_point_count": int(n_total),
        "threshold_mm": float(threshold_mm),
        "passed": passed,
        "calibration_summary": {
            "calib_source": calib_label,
            "cam0_resolution": list(calib_used.cam0.resolution),
            "cam1_resolution": list(calib_used.cam1.resolution),
            "baseline_mm": round(float(calib_used.baseline_mm), 4),
            "stereo_rms_px": round(float(calib_used.stereo_rms_px), 4),
        },
    }


def run_fixture_verification(
    *,
    calib_path: Path,
    input_dir: Path,
    board_config: Mapping[str, Any] | None = None,
    target_distance_mm: float = 500.0,
    threshold_mm: float = 3.0,
    max_sync_delta_ms: float = 17.0,
) -> dict[str, Any]:
    """Verify 50 cm sparse DLT metric accuracy on calibration board stereo image pairs."""
    if not np.isfinite(threshold_mm) or threshold_mm <= 0.0:
        raise ValueError(f"threshold_mm must be > 0, got {threshold_mm}")
    calib = _load_any_calibration(calib_path)

    manifest_board: dict[str, Any] = {}
    manifest_path = Path(input_dir) / "manifest.json"
    if manifest_path.is_file():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(manifest_data, dict) and isinstance(manifest_data.get("board"), dict):
            manifest_board = dict(manifest_data["board"])

    merged_board = DEFAULT_BOARD | manifest_board | dict(board_config or {})
    pattern_mm, detect_fn = _board_detector(merged_board)

    source = FixtureFrameSource(input_dir, loop=False)
    all_diffs_xyz: list[np.ndarray] = []
    all_reproj_px: list[np.ndarray] = []
    all_pairwise_err: list[np.ndarray] = []
    all_z_mm: list[np.ndarray] = []
    glare_rejected_total = 0
    valid_points_total = 0
    total_points_seen = 0
    pairs_evaluated = 0

    for _ in range(len(source)):
        pair = source.capture_pair(max_sync_delta_ms=max_sync_delta_ms)
        calib.validate_pair(pair)
        gray0 = cv2.cvtColor(pair.cam0.image_bgr, cv2.COLOR_BGR2GRAY)
        gray1 = cv2.cvtColor(pair.cam1.image_bgr, cv2.COLOR_BGR2GRAY)
        ids0, pts0 = detect_fn(gray0)
        ids1, pts1 = detect_fn(gray1)
        shared, i0, i1 = np.intersect1d(ids0, ids1, assume_unique=True, return_indices=True)
        if len(shared) < 4:
            continue

        uv0 = pts0[i0].astype(np.float64)
        uv1 = pts1[i1].astype(np.float64)
        board_pts_mm = pattern_mm[shared].astype(np.float64)
        total_points_seen += len(shared)

        gw0 = compute_point_glare_weights(pair.cam0.image_bgr, uv0)
        gw1 = compute_point_glare_weights(pair.cam1.image_bgr, uv1)
        tri = triangulate_sparse_points_weighted(
            uv0,
            uv1,
            calib,
            glare_weights0=gw0,
            glare_weights1=gw1,
            min_confidence=0.5,
        )

        glare_low = (tri.effective_weights[:, 0] < 0.5) | (tri.effective_weights[:, 1] < 0.5)
        glare_rejected_total += int(np.sum(glare_low & (~tri.valid_mask)))

        v_idx = np.flatnonzero(tri.valid_mask)
        if v_idx.size < 4:
            continue

        pred_3d = tri.points_cam0_mm[v_idx]
        ref_board_3d = board_pts_mm[v_idx]
        R_fit, t_fit = _fit_rigid_se3_kabsch(ref_board_3d, pred_3d)
        aligned_board_cam0 = (R_fit @ ref_board_3d.T).T + t_fit.reshape(1, 3)

        all_diffs_xyz.append(pred_3d - aligned_board_cam0)
        all_reproj_px.append(tri.reproj_err_px[v_idx])
        all_pairwise_err.append(_pairwise_distance_errors_mm(pred_3d, ref_board_3d))
        all_z_mm.append(pred_3d[:, 2])
        valid_points_total += int(v_idx.size)
        pairs_evaluated += 1

    if pairs_evaluated == 0 or valid_points_total < 4:
        raise RuntimeError(f"No valid calibration board pairs (>=4 shared corners) found in {input_dir}")

    diffs_cat = np.vstack(all_diffs_xyz)
    reproj_cat = np.vstack(all_reproj_px)
    pw_cat = np.concatenate(all_pairwise_err) if all_pairwise_err else np.zeros(0, dtype=np.float64)
    z_cat = np.concatenate(all_z_mm)
    metrics = _summarize_3d_errors(diffs_cat, reproj_cat, pw_cat)

    passed = bool(
        metrics["euclidean_rmse_mm"] <= threshold_mm
        and metrics["pairwise_distance_rmse_mm"] <= threshold_mm
        and metrics["reproj_rmse_px"] <= 4.0
    )

    return {
        "mode": "fixture",
        "target_distance_mm": round(float(target_distance_mm), 3),
        "measured_mean_z_mm": round(float(np.mean(z_cat)), 4),
        **metrics,
        "glare_rejected_count": int(glare_rejected_total),
        "valid_point_count": int(valid_points_total),
        "total_point_count": int(total_points_seen),
        "pairs_evaluated": int(pairs_evaluated),
        "threshold_mm": float(threshold_mm),
        "passed": passed,
        "calibration_summary": {
            "calib_source": str(calib_path),
            "cam0_resolution": list(calib.cam0.resolution),
            "cam1_resolution": list(calib.cam1.resolution),
            "baseline_mm": round(float(calib.baseline_mm), 4),
            "stereo_rms_px": round(float(calib.stereo_rms_px), 4),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "fixture"), default="synthetic")
    parser.add_argument("--calib", type=Path, default=None, help="Stereo calibration file (.json or .dvsc)")
    parser.add_argument(
        "--calib-source",
        choices=("board-pairs", "oracle"),
        default="board-pairs",
        help="Calibration source for synthetic mode when --calib is omitted",
    )
    parser.add_argument("--input-dir", type=Path, default=None, help="Fixture directory for --mode fixture")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--target-distance-mm", type=float, default=500.0)
    parser.add_argument("--baseline-mm", type=float, default=75.0)
    parser.add_argument("--noise-std-px", type=float, default=0.20)
    parser.add_argument("--calib-pairs", type=int, default=14)
    parser.add_argument("--glare-point-count", type=int, default=3)
    parser.add_argument("--threshold-mm", type=float, default=3.0)
    parser.add_argument("--max-sync-delta-ms", type=float, default=17.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--board-type", choices=("charuco", "chessboard"), default=None)
    parser.add_argument("--board-cols", type=int, default=None)
    parser.add_argument("--board-rows", type=int, default=None)
    parser.add_argument("--square-mm", type=float, default=None)
    parser.add_argument("--marker-mm", type=float, default=None)
    parser.add_argument("--aruco-dict", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.mode == "fixture":
        if args.calib is None or args.input_dir is None:
            parser.error("--mode fixture requires both --calib and --input-dir")

    board_overrides: dict[str, Any] = {}
    if args.board_type is not None:
        board_overrides["type"] = args.board_type
    if args.board_cols is not None:
        board_overrides["cols"] = args.board_cols
    if args.board_rows is not None:
        board_overrides["rows"] = args.board_rows
    if args.square_mm is not None:
        board_overrides["square_mm"] = args.square_mm
    if args.marker_mm is not None:
        board_overrides["marker_mm"] = args.marker_mm
    if args.aruco_dict is not None:
        board_overrides["dictionary"] = args.aruco_dict

    try:
        if args.mode == "synthetic":
            report = run_synthetic_verification(
                calib_path=args.calib,
                calib_source=args.calib_source,
                target_distance_mm=args.target_distance_mm,
                baseline_mm=args.baseline_mm,
                noise_std_px=args.noise_std_px,
                calib_pairs=args.calib_pairs,
                glare_point_count=args.glare_point_count,
                threshold_mm=args.threshold_mm,
                seed=args.seed,
            )
        else:
            report = run_fixture_verification(
                calib_path=args.calib,
                input_dir=args.input_dir,
                board_config=board_overrides or None,
                target_distance_mm=args.target_distance_mm,
                threshold_mm=args.threshold_mm,
                max_sync_delta_ms=args.max_sync_delta_ms,
            )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
        err_payload = {
            "mode": args.mode,
            "passed": False,
            "error": str(exc),
        }
        print(json.dumps(err_payload, indent=2, allow_nan=False), file=sys.stderr)
        return 1

    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
