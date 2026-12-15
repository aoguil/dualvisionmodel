#!/usr/bin/env python3
"""Offline stereo calibration geometry diagnostics for motion status recordings.

Diagnostic-only tool: inspects DVSC calibrations, optional ChArUco board captures,
and recorded /api/status motion logs to isolate orientation flips, baseline sign
errors, rigid extrinsic shifts, distortion/coverage degradation, and motion/sync
effects. Never modifies calibration files or solves calibration from face points.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from dualvision.calibration import (
    StereoCalibration,
    _board_detector,
    epipolar_matrices,
    load_calibration_bin,
    sampson_errors_px,
    undistort_pixels,
)

ORIENTATION_MODES = ("none", "rot180", "flip_x", "flip_y")


def apply_uv_orientation(uv: np.ndarray, width: int, height: int, mode: str) -> np.ndarray:
    """Transform pixel coordinates (N, 2) under an axis flip or 180-degree rotation."""
    pts = np.asarray(uv, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 2).copy()
    u = pts[:, 0].copy()
    v = pts[:, 1].copy()
    if mode == "none":
        return np.column_stack((u, v))
    if mode == "rot180":
        return np.column_stack(((width - 1.0) - u, (height - 1.0) - v))
    if mode == "flip_x":
        return np.column_stack(((width - 1.0) - u, v))
    if mode == "flip_y":
        return np.column_stack((u, (height - 1.0) - v))
    raise ValueError(f"Unsupported orientation mode: {mode!r}")


def triangulate_depths_cam0(
    cal: StereoCalibration, uv0: np.ndarray, uv1: np.ndarray
) -> np.ndarray:
    """Compute midpoint-ray triangulated depths Z (mm) in cam0 coordinates."""
    if len(uv0) == 0:
        return np.empty(0, dtype=np.float64)
    n0 = undistort_pixels(uv0, cal.cam0, normalized=True)
    n1 = undistort_pixels(uv1, cal.cam1, normalized=True)
    R = np.asarray(cal.R, dtype=np.float64)
    T = np.asarray(cal.T_mm, dtype=np.float64).reshape(3)
    c1 = -R.T @ T

    r0 = np.column_stack((n0, np.ones(len(n0), dtype=np.float64)))
    r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    r1_local = np.column_stack((n1, np.ones(len(n1), dtype=np.float64)))
    r1 = r1_local @ R  # R^T @ r1_local^T transposed
    r1 /= np.linalg.norm(r1, axis=1, keepdims=True)

    dot = np.einsum("ij,ij->i", r0, r1)
    denom = 1.0 - dot * dot
    b0 = r0 @ c1
    b1 = r1 @ c1
    safe = np.abs(denom) > 1e-12
    z = np.full(len(uv0), np.nan, dtype=np.float64)
    if np.any(safe):
        t0 = (b0[safe] - dot[safe] * b1[safe]) / denom[safe]
        t1 = (dot[safe] * b0[safe] - b1[safe]) / denom[safe]
        p0 = t0[:, None] * r0[safe]
        p1 = c1[None, :] + t1[:, None] * r1[safe]
        z[safe] = 0.5 * (p0[:, 2] + p1[:, 2])
    return z


def inspect_calibration_metadata(
    cal: StereoCalibration, dvsc_path: Path | None = None
) -> dict[str, Any]:
    """Summarize intrinsics, distortion, extrinsics, and principal-point offsets."""
    crc_hex = None
    if dvsc_path is not None and dvsc_path.is_file():
        raw = dvsc_path.read_bytes()
        if len(raw) >= 28:
            crc_hex = f"{struct.unpack_from('<I', raw, 24)[0]:08x}"
    rvec_deg = np.degrees(cv2.Rodrigues(np.asarray(cal.R, dtype=np.float64))[0].ravel())
    w0, h0 = cal.cam0.resolution
    w1, h1 = cal.cam1.resolution
    return {
        "path": str(dvsc_path) if dvsc_path is not None else None,
        "crc32": crc_hex,
        "cam0": {
            "resolution": [int(w0), int(h0)],
            "fx": float(cal.cam0.K[0, 0]),
            "fy": float(cal.cam0.K[1, 1]),
            "cx": float(cal.cam0.K[0, 2]),
            "cy": float(cal.cam0.K[1, 2]),
            "cx_offset_px": float(cal.cam0.K[0, 2] - (w0 - 1.0) * 0.5),
            "cy_offset_px": float(cal.cam0.K[1, 2] - (h0 - 1.0) * 0.5),
            "dist_coeffs": [float(x) for x in cal.cam0.dist_coeffs],
        },
        "cam1": {
            "resolution": [int(w1), int(h1)],
            "fx": float(cal.cam1.K[0, 0]),
            "fy": float(cal.cam1.K[1, 1]),
            "cx": float(cal.cam1.K[0, 2]),
            "cy": float(cal.cam1.K[1, 2]),
            "cx_offset_px": float(cal.cam1.K[0, 2] - (w1 - 1.0) * 0.5),
            "cy_offset_px": float(cal.cam1.K[1, 2] - (h1 - 1.0) * 0.5),
            "dist_coeffs": [float(x) for x in cal.cam1.dist_coeffs],
        },
        "baseline_mm": float(cal.baseline_mm),
        "T_mm": [float(x) for x in np.asarray(cal.T_mm, dtype=np.float64).ravel()],
        "R_deg_xyz": [float(x) for x in rvec_deg],
        "rot_angle_deg": float(np.linalg.norm(rvec_deg)),
    }


def load_motion_status_points(
    path: Path,
    *,
    min_conf: float = 0.35,
    max_landmark: int = 15,
    in_bounds_only: bool = True,
) -> dict[str, Any]:
    """Load paired 2D landmarks and frame statistics from a motion status JSON log."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        statuses = [item["status"] if isinstance(item, dict) and "status" in item else item for item in raw]
    elif isinstance(raw, dict):
        rows = raw.get("samples") or raw.get("frames") or raw.get("statuses") or []
        statuses = [item["status"] if isinstance(item, dict) and "status" in item else item for item in rows]
    else:
        raise ValueError(f"Unsupported motion JSON structure in {path}")

    frame_records: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]] = []
    triangulated_frames = 0
    both_face_frames = 0
    sync_deltas: list[float] = []
    cam0_size = None
    cam1_size = None

    for s in statuses:
        if not isinstance(s, dict):
            continue
        if cam0_size is None and isinstance(s.get("cam0_size"), list) and len(s["cam0_size"]) == 2:
            cam0_size = (int(s["cam0_size"][0]), int(s["cam0_size"][1]))
        if cam1_size is None and isinstance(s.get("cam1_size"), list) and len(s["cam1_size"]) == 2:
            cam1_size = (int(s["cam1_size"][0]), int(s["cam1_size"][1]))
        safety = s.get("safety") or {}
        if int(safety.get("skull_common_count") or 0) > 0:
            triangulated_frames += 1
        sd = s.get("sync_delta_ms")
        if isinstance(sd, (int, float)) and np.isfinite(sd):
            sync_deltas.append(float(sd))
        if not (s.get("cam0_face_ok") and s.get("cam1_face_ok")):
            continue
        both_face_frames += 1
        uv0_raw = s.get("cam0_uv")
        uv1_raw = s.get("cam1_uv")
        c0_raw = s.get("cam0_conf")
        c1_raw = s.get("cam1_conf")
        if not (uv0_raw and uv1_raw and c0_raw and c1_raw):
            continue
        n = min(max_landmark, len(uv0_raw), len(uv1_raw), len(c0_raw), len(c1_raw))
        if n <= 0:
            continue
        u0 = np.asarray(uv0_raw[:n], dtype=np.float64)
        u1 = np.asarray(uv1_raw[:n], dtype=np.float64)
        c0 = np.asarray(c0_raw[:n], dtype=np.float64)
        c1 = np.asarray(c1_raw[:n], dtype=np.float64)
        mask = (
            np.isfinite(u0).all(axis=1)
            & np.isfinite(u1).all(axis=1)
            & np.isfinite(c0)
            & np.isfinite(c1)
            & (c0 >= min_conf)
            & (c1 >= min_conf)
        )
        if in_bounds_only and cam0_size is not None and cam1_size is not None:
            mask &= (
                (u0[:, 0] >= 0.0) & (u0[:, 0] < cam0_size[0])
                & (u0[:, 1] >= 0.0) & (u0[:, 1] < cam0_size[1])
                & (u1[:, 0] >= 0.0) & (u1[:, 0] < cam1_size[0])
                & (u1[:, 1] >= 0.0) & (u1[:, 1] < cam1_size[1])
            )
        if np.any(mask):
            frame_records.append((int(s.get("seq", -1)), float(sd or 0.0), u0, u1, mask))

    frame_speeds = np.full(len(frame_records), np.inf, dtype=np.float64)
    for k in range(1, len(frame_records)):
        common = frame_records[k][4] & frame_records[k - 1][4]
        if int(common.sum()) >= 4:
            delta = frame_records[k][2][common] - frame_records[k - 1][2][common]
            frame_speeds[k] = float(np.median(np.hypot(delta[:, 0], delta[:, 1])))

    uv0_list: list[np.ndarray] = []
    uv1_list: list[np.ndarray] = []
    lm_idx_list: list[np.ndarray] = []
    speed_list: list[np.ndarray] = []
    seq_list: list[np.ndarray] = []
    for k, (seq, _sd, u0, u1, mask) in enumerate(frame_records):
        idxs = np.flatnonzero(mask)
        uv0_list.append(u0[idxs])
        uv1_list.append(u1[idxs])
        lm_idx_list.append(idxs)
        speed_list.append(np.full(len(idxs), frame_speeds[k], dtype=np.float64))
        seq_list.append(np.full(len(idxs), seq, dtype=np.int64))

    uv0 = np.vstack(uv0_list) if uv0_list else np.empty((0, 2), dtype=np.float64)
    uv1 = np.vstack(uv1_list) if uv1_list else np.empty((0, 2), dtype=np.float64)
    lm_idx = np.concatenate(lm_idx_list) if lm_idx_list else np.empty(0, dtype=np.int64)
    pt_speeds = np.concatenate(speed_list) if speed_list else np.empty(0, dtype=np.float64)
    pt_seqs = np.concatenate(seq_list) if seq_list else np.empty(0, dtype=np.int64)

    return {
        "path": str(path),
        "total_frames": len(statuses),
        "both_face_frames": both_face_frames,
        "triangulated_frames": triangulated_frames,
        "cam0_size": list(cam0_size) if cam0_size else None,
        "cam1_size": list(cam1_size) if cam1_size else None,
        "sync_delta_ms": {
            "min": float(np.min(sync_deltas)) if sync_deltas else None,
            "median": float(np.median(sync_deltas)) if sync_deltas else None,
            "max": float(np.max(sync_deltas)) if sync_deltas else None,
        },
        "note": "status cam0_uv/cam1_uv are display-filtered overlay points, not raw detector observations",
        "uv0": uv0,
        "uv1": uv1,
        "landmark_idx": lm_idx,
        "point_speeds_px": pt_speeds,
        "point_seqs": pt_seqs,
    }


def evaluate_calibration_on_points(
    cal: StereoCalibration,
    uv0: np.ndarray,
    uv1: np.ndarray,
    *,
    cam0_mode: str = "none",
    cam1_mode: str = "none",
) -> dict[str, Any]:
    """Evaluate Sampson error, triangulated depth sign, and normalized ray residual."""
    if len(uv0) == 0:
        return {
            "count": 0,
            "cam0_mode": cam0_mode,
            "cam1_mode": cam1_mode,
            "sampson_median_px": None,
            "sampson_p90_px": None,
            "depth_median_mm": None,
            "pct_positive_z": None,
            "dx_norm_median": None,
            "dy_cam1_px_median": None,
            "dy_cam1_px_iqr": None,
        }
    w0, h0 = cal.cam0.resolution
    w1, h1 = cal.cam1.resolution
    u0 = apply_uv_orientation(uv0, w0, h0, cam0_mode)
    u1 = apply_uv_orientation(uv1, w1, h1, cam1_mode)
    p0 = undistort_pixels(u0, cal.cam0)
    p1 = undistort_pixels(u1, cal.cam1)
    sampson = sampson_errors_px(cal.F, p0, p1)
    zs = triangulate_depths_cam0(cal, u0, u1)
    finite_z = zs[np.isfinite(zs)]

    n0 = undistort_pixels(u0, cal.cam0, normalized=True)
    n1 = undistort_pixels(u1, cal.cam1, normalized=True)
    r0_in_1 = (cal.R @ np.column_stack((n0, np.ones(len(n0)))).T).T
    r0_in_1 = r0_in_1[:, :2] / r0_in_1[:, 2:3]
    dx = n1[:, 0] - r0_in_1[:, 0]
    dy_px = (n1[:, 1] - r0_in_1[:, 1]) * float(cal.cam1.K[1, 1])

    return {
        "count": int(len(uv0)),
        "cam0_mode": cam0_mode,
        "cam1_mode": cam1_mode,
        "sampson_median_px": float(np.median(sampson)),
        "sampson_p90_px": float(np.percentile(sampson, 90)),
        "depth_median_mm": float(np.median(finite_z)) if len(finite_z) else None,
        "pct_positive_z": float(np.mean(finite_z > 0.0) * 100.0) if len(finite_z) else None,
        "dx_norm_median": float(np.median(dx)),
        "dy_cam1_px_median": float(np.median(dy_px)),
        "dy_cam1_px_iqr": float(np.percentile(dy_px, 75) - np.percentile(dy_px, 25)),
    }


def sweep_orientation_modes(
    cal: StereoCalibration, uv0: np.ndarray, uv1: np.ndarray, *, max_points: int = 2000
) -> list[dict[str, Any]]:
    """Evaluate all 16 (cam0_mode x cam1_mode) orientation combinations."""
    if len(uv0) > max_points:
        step = max(1, len(uv0) // max_points)
        uv0 = uv0[::step]
        uv1 = uv1[::step]
    results = []
    for m0 in ORIENTATION_MODES:
        for m1 in ORIENTATION_MODES:
            results.append(evaluate_calibration_on_points(cal, uv0, uv1, cam0_mode=m0, cam1_mode=m1))
    results.sort(key=lambda r: float("inf") if r["sampson_median_px"] is None else r["sampson_median_px"])
    return results


def evaluate_board_capture(
    board_dir: Path, cal: StereoCalibration, board_config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Verify ChArUco board detections, coverage, and epipolar residuals."""
    grid, detect = _board_detector(board_config)
    cam0_files = sorted(board_dir.glob("cam0_*.png"))
    pairs_summary: list[dict[str, Any]] = []
    all_u0: list[np.ndarray] = []
    all_u1: list[np.ndarray] = []
    w0, h0 = cal.cam0.resolution
    w1, h1 = cal.cam1.resolution

    for p0_path in cam0_files:
        suffix = p0_path.name.replace("cam0_", "", 1)
        p1_path = board_dir / f"cam1_{suffix}"
        if not p1_path.is_file():
            continue
        im0 = cv2.imread(str(p0_path))
        im1 = cv2.imread(str(p1_path))
        if im0 is None or im1 is None:
            continue
        ids0, c0 = detect(cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY))
        ids1, c1 = detect(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY))
        m0 = {int(cid): pt for cid, pt in zip(ids0, c0)}
        m1 = {int(cid): pt for cid, pt in zip(ids1, c1)}
        common = sorted(set(m0) & set(m1))
        if not common:
            pairs_summary.append({"pair": suffix, "common": 0, "sampson_median_px": None})
            continue
        u0 = np.array([m0[k] for k in common], dtype=np.float64)
        u1 = np.array([m1[k] for k in common], dtype=np.float64)
        all_u0.append(u0)
        all_u1.append(u1)
        sp = sampson_errors_px(cal.F, undistort_pixels(u0, cal.cam0), undistort_pixels(u1, cal.cam1))
        z0 = None
        if len(ids0) >= 6:
            ok, _rvec, tvec = cv2.solvePnP(grid[ids0], c0, cal.cam0.K, cal.cam0.dist_coeffs)
            if ok and np.isfinite(tvec).all():
                z0 = float(tvec[2, 0])
        pairs_summary.append(
            {
                "pair": suffix,
                "common": len(common),
                "sampson_median_px": float(np.median(sp)),
                "pnp_z0_mm": z0,
            }
        )

    bu0 = np.vstack(all_u0) if all_u0 else np.empty((0, 2), dtype=np.float64)
    bu1 = np.vstack(all_u1) if all_u1 else np.empty((0, 2), dtype=np.float64)
    coverage = None
    if len(bu0):
        coverage = {
            "total_corners": int(len(bu0)),
            "cam0_u_range": [float(bu0[:, 0].min()), float(bu0[:, 0].max())],
            "cam0_v_range": [float(bu0[:, 1].min()), float(bu0[:, 1].max())],
            "cam0_width_pct": float((bu0[:, 0].max() - bu0[:, 0].min()) / w0 * 100.0),
            "cam0_height_pct": float((bu0[:, 1].max() - bu0[:, 1].min()) / h0 * 100.0),
            "cam1_u_range": [float(bu1[:, 0].min()), float(bu1[:, 0].max())],
            "cam1_v_range": [float(bu1[:, 1].min()), float(bu1[:, 1].max())],
            "cam1_width_pct": float((bu1[:, 0].max() - bu1[:, 0].min()) / w1 * 100.0),
            "cam1_height_pct": float((bu1[:, 1].max() - bu1[:, 1].min()) / h1 * 100.0),
        }
    return {
        "board_dir": str(board_dir),
        "pairs": pairs_summary,
        "coverage": coverage,
        "board_u0": bu0,
        "board_u1": bu1,
    }


def compare_raw_pixel_shift(
    board_u0: np.ndarray,
    board_u1: np.ndarray,
    motion_u0: np.ndarray,
    motion_u1: np.ndarray,
) -> dict[str, Any]:
    """Model-free comparison of raw pixel map (u0,v0)->(u1,v1) inside the board bbox."""
    if len(board_u0) < 6 or len(motion_u0) == 0:
        return {"overlap_count": 0}
    ab = np.column_stack((np.ones(len(board_u0)), board_u0[:, 0], board_u0[:, 1]))
    cv1_b, *_ = np.linalg.lstsq(ab, board_u1[:, 1], rcond=None)
    cu1_b, *_ = np.linalg.lstsq(ab, board_u1[:, 0], rcond=None)
    board_v1_std = float(np.std(board_u1[:, 1] - ab @ cv1_b))

    in_box = (
        (motion_u0[:, 0] >= board_u0[:, 0].min())
        & (motion_u0[:, 0] <= board_u0[:, 0].max())
        & (motion_u0[:, 1] >= board_u0[:, 1].min())
        & (motion_u0[:, 1] <= board_u0[:, 1].max())
    )
    if not np.any(in_box):
        return {
            "overlap_count": 0,
            "board_v1_affine": [float(x) for x in cv1_b],
            "board_v1_resid_std_px": board_v1_std,
        }
    am = np.column_stack((np.ones(int(in_box.sum())), motion_u0[in_box, 0], motion_u0[in_box, 1]))
    diff_v1 = motion_u1[in_box, 1] - (am @ cv1_b)
    diff_u1 = motion_u1[in_box, 0] - (am @ cu1_b)
    cv1_m, *_ = np.linalg.lstsq(am, motion_u1[in_box, 1], rcond=None)
    return {
        "overlap_count": int(in_box.sum()),
        "board_v1_affine": [float(x) for x in cv1_b],
        "board_v1_resid_std_px": board_v1_std,
        "motion_v1_affine": [float(x) for x in cv1_m],
        "dv1_median_px": float(np.median(diff_v1)),
        "dv1_p10_px": float(np.percentile(diff_v1, 10)),
        "dv1_p90_px": float(np.percentile(diff_v1, 90)),
        "du1_median_px": float(np.median(diff_u1)),
    }


def diagnostic_perturbation_probe(
    cal: StereoCalibration, uv0: np.ndarray, uv1: np.ndarray, *, max_points: int = 2000
) -> dict[str, Any]:
    """Probe single geometric perturbation hypotheses for root-cause attribution only.

    Does NOT produce or persist a calibration. Compares:
      - baseline (cal as-is)
      - no_distortion (dist=0)
      - R_transpose (R^T)
      - rigid_rotation_delta (dR on R, keeping K/dist/T fixed)
      - cam1_vertical_shift (dv1 pixel shift in cam1)
      - vertical_baseline_delta (dTy on T_mm, keeping K/dist/R fixed)
    """
    if len(uv0) < 6:
        return {"count": int(len(uv0))}
    if len(uv0) > max_points:
        step = max(1, len(uv0) // max_points)
        uv0 = uv0[::step]
        uv1 = uv1[::step]
    p0 = undistort_pixels(uv0, cal.cam0)
    p1 = undistort_pixels(uv1, cal.cam1)
    base_sp = sampson_errors_px(cal.F, p0, p1)
    nodist_sp = sampson_errors_px(cal.F, uv0, uv1)
    t_vec = np.asarray(cal.T_mm, dtype=np.float64).ravel()
    _, f_rt = epipolar_matrices(cal.cam0.K, cal.cam1.K, cal.R.T, t_vec)
    rt_sp = sampson_errors_px(f_rt, p0, p1)

    def _rot_res(rvec: np.ndarray) -> np.ndarray:
        dr, _ = cv2.Rodrigues(rvec)
        _, f_try = epipolar_matrices(cal.cam0.K, cal.cam1.K, dr @ cal.R, t_vec)
        return sampson_errors_px(f_try, p0, p1)

    sol_r = least_squares(_rot_res, np.zeros(3), loss="huber", f_scale=3.0)
    dr_mat, _ = cv2.Rodrigues(sol_r.x)
    _, f_r = epipolar_matrices(cal.cam0.K, cal.cam1.K, dr_mat @ cal.R, t_vec)
    r_sp = sampson_errors_px(f_r, p0, p1)

    def _dv_res(dv: np.ndarray) -> np.ndarray:
        u1s = uv1.copy()
        u1s[:, 1] += dv[0]
        return sampson_errors_px(cal.F, p0, undistort_pixels(u1s, cal.cam1))

    sol_dv = least_squares(_dv_res, np.array([0.0]), loss="huber", f_scale=3.0)
    u1_dv = uv1.copy()
    u1_dv[:, 1] += sol_dv.x[0]
    dv_sp = sampson_errors_px(cal.F, p0, undistort_pixels(u1_dv, cal.cam1))

    def _ty_res(dty: np.ndarray) -> np.ndarray:
        t_try = np.asarray(cal.T_mm, dtype=np.float64).ravel().copy()
        t_try[1] += dty[0]
        _, f_try = epipolar_matrices(cal.cam0.K, cal.cam1.K, cal.R, t_try)
        return sampson_errors_px(f_try, p0, p1)

    sol_ty = least_squares(_ty_res, np.array([0.0]), loss="huber", f_scale=3.0)
    t_try = np.asarray(cal.T_mm, dtype=np.float64).ravel().copy()
    t_try[1] += sol_ty.x[0]
    _, f_ty = epipolar_matrices(cal.cam0.K, cal.cam1.K, cal.R, t_try)
    ty_sp = sampson_errors_px(f_ty, p0, p1)

    return {
        "count": int(len(uv0)),
        "baseline": {"sampson_median_px": float(np.median(base_sp)), "sampson_p90_px": float(np.percentile(base_sp, 90))},
        "no_distortion": {"sampson_median_px": float(np.median(nodist_sp)), "sampson_p90_px": float(np.percentile(nodist_sp, 90))},
        "R_transpose": {"sampson_median_px": float(np.median(rt_sp)), "sampson_p90_px": float(np.percentile(rt_sp, 90))},
        "rigid_rotation_delta": {
            "dR_deg_xyz": [float(x) for x in np.degrees(sol_r.x)],
            "sampson_median_px": float(np.median(r_sp)),
            "sampson_p90_px": float(np.percentile(r_sp, 90)),
        },
        "cam1_vertical_shift": {
            "dv1_px": float(sol_dv.x[0]),
            "sampson_median_px": float(np.median(dv_sp)),
            "sampson_p90_px": float(np.percentile(dv_sp, 90)),
        },
        "vertical_baseline_delta": {
            "dTy_mm": float(sol_ty.x[0]),
            "sampson_median_px": float(np.median(ty_sp)),
            "sampson_p90_px": float(np.percentile(ty_sp, 90)),
        },
    }


def run_diagnosis(
    motion_path: Path,
    calibrations: list[tuple[str, Path]],
    board_dir: Path | None = None,
    *,
    stationary_speed_px: float = 2.0,
) -> dict[str, Any]:
    """Run complete read-only stereo calibration geometry diagnosis."""
    motion = load_motion_status_points(motion_path)
    uv0 = motion["uv0"]
    uv1 = motion["uv1"]
    st_mask = motion["point_speeds_px"] < stationary_speed_px

    report: dict[str, Any] = {
        "motion": {
            k: v
            for k, v in motion.items()
            if k not in ("uv0", "uv1", "landmark_idx", "point_speeds_px", "point_seqs")
        },
        "point_counts": {
            "all_in_bounds": int(len(uv0)),
            "stationary": int(st_mask.sum()),
        },
        "calibrations": {},
        "board_comparison": None,
    }

    loaded_cals: dict[str, StereoCalibration] = {}
    for name, path in calibrations:
        cal = load_calibration_bin(path)
        loaded_cals[name] = cal
        meta = inspect_calibration_metadata(cal, path)
        eval_all = evaluate_calibration_on_points(cal, uv0, uv1)
        eval_st = evaluate_calibration_on_points(cal, uv0[st_mask], uv1[st_mask]) if np.any(st_mask) else None
        orient_sweep = sweep_orientation_modes(cal, uv0, uv1)
        probe_pts0 = uv0[st_mask] if int(st_mask.sum()) >= 30 else uv0
        probe_pts1 = uv1[st_mask] if int(st_mask.sum()) >= 30 else uv1
        probe = diagnostic_perturbation_probe(cal, probe_pts0, probe_pts1)
        report["calibrations"][name] = {
            "metadata": meta,
            "all_points": eval_all,
            "stationary_points": eval_st,
            "orientation_top3": orient_sweep[:3],
            "perturbation_probe": probe,
        }

    if board_dir is not None and board_dir.is_dir() and loaded_cals:
        ref_name = calibrations[-1][0]
        ref_cal = loaded_cals[ref_name]
        b_eval = evaluate_board_capture(board_dir, ref_cal)
        raw_shift = compare_raw_pixel_shift(b_eval["board_u0"], b_eval["board_u1"], uv0, uv1)
        in_board = np.zeros(len(uv0), dtype=bool)
        if len(b_eval["board_u0"]) and len(uv0):
            in_board = (
                (uv0[:, 0] >= b_eval["board_u0"][:, 0].min())
                & (uv0[:, 0] <= b_eval["board_u0"][:, 0].max())
                & (uv0[:, 1] >= b_eval["board_u0"][:, 1].min())
                & (uv0[:, 1] <= b_eval["board_u0"][:, 1].max())
            )
        report["board_comparison"] = {
            "reference_calibration": ref_name,
            "board_dir": b_eval["board_dir"],
            "pairs": b_eval["pairs"],
            "coverage": b_eval["coverage"],
            "raw_pixel_shift": raw_shift,
            "motion_in_board_bbox": evaluate_calibration_on_points(ref_cal, uv0[in_board], uv1[in_board])
            if np.any(in_board)
            else None,
            "motion_out_board_bbox": evaluate_calibration_on_points(ref_cal, uv0[~in_board], uv1[~in_board])
            if np.any(~in_board)
            else None,
        }

    return report


def _format_text(report: dict[str, Any]) -> str:
    lines: list[str] = []
    m = report["motion"]
    lines.append(
        f"Motion log: {m['path']} | frames={m['total_frames']} both_face={m['both_face_frames']} "
        f"triangulated={m['triangulated_frames']} sync_ms_med={m['sync_delta_ms']['median']}"
    )
    lines.append(
        f"  Points: all_in_bounds={report['point_counts']['all_in_bounds']} "
        f"stationary={report['point_counts']['stationary']} ({m['note']})"
    )
    for name, c in report["calibrations"].items():
        meta = c["metadata"]
        ap = c["all_points"]
        sp = c["stationary_points"]
        pr = c["perturbation_probe"]
        lines.append(
            f"\nCalibration [{name}] crc={meta['crc32']} B={meta['baseline_mm']:.2f}mm "
            f"T={np.round(meta['T_mm'], 2).tolist()} R_deg={np.round(meta['R_deg_xyz'], 3).tolist()}"
        )
        lines.append(
            f"  all: sampson med={ap['sampson_median_px']:.2f}px p90={ap['sampson_p90_px']:.2f}px "
            f"Z_med={ap['depth_median_mm']:.1f}mm (Z>0: {ap['pct_positive_z']:.1f}%) "
            f"dy_cam1={ap['dy_cam1_px_median']:+.2f}px"
        )
        if sp and sp["count"]:
            lines.append(
                f"  stationary: sampson med={sp['sampson_median_px']:.2f}px p90={sp['sampson_p90_px']:.2f}px"
            )
        top = c["orientation_top3"][0]
        lines.append(
            f"  best orientation: cam0={top['cam0_mode']} cam1={top['cam1_mode']} "
            f"sampson med={top['sampson_median_px']:.2f}px Z>0={top['pct_positive_z']:.1f}%"
        )
        if "rigid_rotation_delta" in pr:
            rd = pr["rigid_rotation_delta"]
            dv = pr["cam1_vertical_shift"]
            ty = pr["vertical_baseline_delta"]
            lines.append(
                f"  probe dR={np.round(rd['dR_deg_xyz'], 3).tolist()}deg -> med={rd['sampson_median_px']:.2f}px p90={rd['sampson_p90_px']:.2f}px"
            )
            lines.append(
                f"  probe dv1={dv['dv1_px']:+.2f}px -> med={dv['sampson_median_px']:.2f}px p90={dv['sampson_p90_px']:.2f}px"
            )
            lines.append(
                f"  probe dTy={ty['dTy_mm']:+.2f}mm -> med={ty['sampson_median_px']:.2f}px p90={ty['sampson_p90_px']:.2f}px"
            )
    bc = report.get("board_comparison")
    if bc:
        cov = bc["coverage"]
        rs = bc["raw_pixel_shift"]
        lines.append(f"\nBoard comparison [{bc['reference_calibration']}] dir={bc['board_dir']}")
        if cov:
            lines.append(
                f"  coverage: corners={cov['total_corners']} "
                f"cam0={cov['cam0_width_pct']:.1f}%x{cov['cam0_height_pct']:.1f}% "
                f"cam1={cov['cam1_width_pct']:.1f}%x{cov['cam1_height_pct']:.1f}%"
            )
        if rs.get("overlap_count"):
            lines.append(
                f"  raw pixel shift inside board bbox (n={rs['overlap_count']}): "
                f"dv1_med={rs['dv1_median_px']:+.2f}px [p10={rs['dv1_p10_px']:+.2f}, p90={rs['dv1_p90_px']:+.2f}] "
                f"du1_med={rs['du1_median_px']:+.2f}px"
            )
        if bc["motion_in_board_bbox"]:
            ib = bc["motion_in_board_bbox"]
            lines.append(
                f"  motion in_board_bbox (n={ib['count']}): sampson med={ib['sampson_median_px']:.2f}px"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", type=Path, required=True, help="Recorded motion status JSON path")
    parser.add_argument("--old-dvsc", type=Path, help="Optional old board DVSC calibration path")
    parser.add_argument("--new-dvsc", type=Path, required=True, help="New/candidate DVSC calibration path")
    parser.add_argument("--board-dir", type=Path, help="Optional ChArUco board capture directory")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    cals: list[tuple[str, Path]] = []
    if args.old_dvsc is not None:
        cals.append(("old", args.old_dvsc))
    cals.append(("new", args.new_dvsc))
    report = run_diagnosis(args.motion, cals, board_dir=args.board_dir)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
