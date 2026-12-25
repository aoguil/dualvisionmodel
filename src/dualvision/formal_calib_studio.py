"""Formal Stereo Calibration Web Wizard backend (non-invasive, isolated from production).

Hard safety invariants:
1. Never overwrites production calibration files (captures/stereo.json / stereo.dvsc) or board files.
2. Never stops factory services, never restarts dualvisiond, never switches exclusive capture,
   and never sends motor, light, or UART commands.
3. Never uses browser preview JPEGs or upscaled low-resolution frames as calibration inputs.
4. Enforces strict whole-pair isolation between fit and independent validation (holdout) groups.
5. Keeps offline demo sessions/exports strictly separate from real capture directories.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np

from .calibration import (
    DEFAULT_BOARD,
    CameraIntrinsics,
    StereoCalibration,
    _board_detector,
    calibrate_stereo_from_pairs,
    epipolar_matrices,
    load_calibration,
    load_calibration_bin,
    sampson_errors_px,
    save_calibration,
    save_calibration_bin,
    undistort_pixels,
)
from .capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    CameraFrame,
    StereoFramePair,
    demosaic_and_normalize_raw10,
    estimate_raw10_black_level,
    unpack_rkcif_raw10,
    unpack_rkcif_raw12,
)

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

FORMAL_THRESHOLDS: dict[str, Any] = {
    "target_fit_pairs": 15,
    "min_fit_pairs": 12,
    "target_val_pairs": 6,
    "min_val_pairs": 6,
    "min_distance_bands": 2,
    "min_shared_corners": 6,
    "max_sync_delta_ms": 20.0,
    "max_reproj_rms_px": 4.0,
    "max_sampson_med_px": 2.0,
    "max_square_err_mm": 1.0,
    "max_edge_rmse_mm": 3.0,
    "max_physical_depth_err_mm": 3.0,
    "dup_cam0_px": 18.0,
    "dup_cam1_px": 10.0,
}

# Distance bands (mm) & tilt bands (deg) for live coverage guidance
NEAR_MAX_MM = 430.0
MID_MAX_MM = 570.0
TILT_FRONTAL_MAX_DEG = 10.0
TILT_MID_MAX_DEG = 22.0


class FormalCalibError(RuntimeError):
    """Domain error with explicit HTTP status code."""

    def __init__(self, message: str, status_code: int = 400, code: str = "bad_request") -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = code


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _crc32_dvsc(path: Path) -> str | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) < 28:
        return None
    return f"{struct.unpack_from('<I', raw, 24)[0]:08x}"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def _encode_jpeg(img_bgr: np.ndarray, *, max_width: int = 960, quality: int = 84) -> bytes:
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img_bgr = cv2.resize(img_bgr, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _detect_charuco_multiscale(img_bgr: np.ndarray, board_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Detect 7x5 ChArUco corners robustly across native 4K/1080p images."""
    _, detect = _board_detector(board_cfg)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scales = (1.0, 0.5) if max(w, h) >= 1600 else (1.0,)
    best_ids = np.empty(0, dtype=np.int32)
    best_pts = np.empty((0, 2), dtype=np.float32)

    planes = (gray, img_bgr[:, :, 1], img_bgr[:, :, 2])
    for plane in planes:
        for scale in scales:
            scaled = plane if scale == 1.0 else cv2.resize(plane, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            for candidate in (scaled, cv2.equalizeHist(scaled)):
                ids, pts = detect(candidate)
                if len(ids) > len(best_ids):
                    best_ids = ids.astype(np.int32)
                    if scale == 1.0:
                        best_pts = pts.astype(np.float32)
                    else:
                        best_pts = ((pts.astype(np.float32) + 0.5) / float(scale) - 0.5).astype(np.float32)
                if len(best_ids) >= 24:
                    return best_ids, best_pts
    return best_ids, best_pts


def _draw_corner_overlay(
    img_bgr: np.ndarray,
    ids: np.ndarray,
    pts: np.ndarray,
    shared_ids: set[int],
    label: str,
) -> np.ndarray:
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    r = max(4, int(round(w / 240.0)))
    thick = max(2, int(round(w / 640.0)))
    if len(pts) >= 3:
        hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.int32))
        cv2.polylines(vis, [hull], True, (240, 210, 60), thick, cv2.LINE_AA)
    for cid, pt in zip(ids.tolist(), pts.tolist()):
        x, y = int(round(pt[0])), int(round(pt[1]))
        color = (70, 235, 160) if int(cid) in shared_ids else (60, 170, 255)
        cv2.circle(vis, (x, y), r, color, -1, cv2.LINE_AA)
        cv2.circle(vis, (x, y), r + 1, (10, 16, 24), max(1, thick - 1), cv2.LINE_AA)
    cv2.rectangle(vis, (12, 12), (min(w - 12, 540), 58), (12, 18, 28), -1)
    cv2.putText(
        vis,
        f"{label} | corners={len(ids)} shared={len(shared_ids)}",
        (24, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (235, 244, 252),
        2,
        cv2.LINE_AA,
    )
    return vis


def _estimate_framing_guidance(
    obj_shared: np.ndarray,
    pts0_shared: np.ndarray,
    size0: tuple[int, int],
    *,
    nominal_fx_ratio: float = 0.72,
) -> dict[str, Any]:
    """Coarse monocular pose/position estimate strictly for live coverage guidance (NOT ground truth)."""
    w0, h0 = size0
    fx = float(w0) * nominal_fx_ratio
    K_nom = np.array([[fx, 0.0, (w0 - 1.0) * 0.5], [0.0, fx, (h0 - 1.0) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist0 = np.zeros(5, dtype=np.float64)
    z_est = None
    tilt_deg = None
    if len(obj_shared) >= 6:
        ok, rvec, tvec = cv2.solvePnP(obj_shared.astype(np.float64), pts0_shared.astype(np.float64), K_nom, dist0)
        if ok and np.isfinite(tvec).all() and float(tvec[2, 0]) > 50.0:
            z_est = float(tvec[2, 0])
            R, _ = cv2.Rodrigues(rvec)
            tilt_deg = float(np.degrees(np.arccos(np.clip(abs(float(R[2, 2])), 0.0, 1.0))))
    cx_norm = float(np.mean(pts0_shared[:, 0]) / max(w0, 1)) if len(pts0_shared) else 0.5
    cy_norm = float(np.mean(pts0_shared[:, 1]) / max(h0, 1)) if len(pts0_shared) else 0.5
    col = 0 if cx_norm < 0.36 else (2 if cx_norm > 0.64 else 1)
    row = 0 if cy_norm < 0.36 else (2 if cy_norm > 0.64 else 1)
    grid_cell = row * 3 + col

    if z_est is None:
        dist_band = "unknown"
    elif z_est < NEAR_MAX_MM:
        dist_band = "near"
    elif z_est <= MID_MAX_MM:
        dist_band = "mid"
    else:
        dist_band = "far"

    if tilt_deg is None:
        tilt_band = "unknown"
    elif tilt_deg < TILT_FRONTAL_MAX_DEG:
        tilt_band = "frontal"
    elif tilt_deg < TILT_MID_MAX_DEG:
        tilt_band = "mid_tilt"
    else:
        tilt_band = "steep_tilt"

    cov_x = float((np.max(pts0_shared[:, 0]) - np.min(pts0_shared[:, 0])) / max(w0, 1)) if len(pts0_shared) else 0.0
    cov_y = float((np.max(pts0_shared[:, 1]) - np.min(pts0_shared[:, 1])) / max(h0, 1)) if len(pts0_shared) else 0.0

    return {
        "coarse_z_mm": round(z_est, 1) if z_est is not None else None,
        "distance_band": dist_band,
        "coarse_tilt_deg": round(tilt_deg, 1) if tilt_deg is not None else None,
        "tilt_band": tilt_band,
        "center_norm": [round(cx_norm, 3), round(cy_norm, 3)],
        "grid_cell": int(grid_cell),
        "bbox_coverage_norm": [round(cov_x, 3), round(cov_y, 3)],
    }


# ---------------------------------------------------------------------------
# Offline Demo Rig (deterministic, synthetic 7x5 ChArUco stereo pairs)
# ---------------------------------------------------------------------------

class _OfflineDemoRig:
    """Fast deterministic synthetic stereo rig for end-to-end offline demonstration & tests."""

    def __init__(self, square_mm: float = 31.1) -> None:
        self.square_mm = float(square_mm)
        self.marker_mm = round(self.square_mm * 26.0 / 35.0, 4)
        self.board_cfg = {
            "type": "charuco",
            "cols": 7,
            "rows": 5,
            "square_mm": self.square_mm,
            "marker_mm": self.marker_mm,
            "dictionary": "DICT_5X5_100",
            "legacy_pattern": False,
        }
        # Compact native heterogeneous sizes for instant interactive demo rendering
        cam0 = CameraIntrinsics(
            name="demo_cam0_1280x720",
            resolution=(1280, 720),
            K=np.array([[920.0, 0.0, 642.0], [0.0, 918.0, 358.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            dist_coeffs=np.array([-0.11, 0.04, 0.0, 0.0, 0.0], dtype=np.float64),
            reproj_rms_px=0.0,
        )
        cam1 = CameraIntrinsics(
            name="demo_cam1_960x540",
            resolution=(960, 540),
            K=np.array([[760.0, 0.0, 478.0], [0.0, 759.0, 271.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            dist_coeffs=np.array([-0.09, 0.03, 0.0, 0.0, 0.0], dtype=np.float64),
            reproj_rms_px=0.0,
        )
        rx, ry, rz = np.deg2rad((-1.8, 1.4, -0.3))
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
        R = Ry @ Rx @ Rz
        T = np.array([-56.0, 1.2, -1.5], dtype=np.float64)
        E, F = epipolar_matrices(cam0.K, cam1.K, R, T)
        self.calib_gt = StereoCalibration(
            cam0=cam0,
            cam1=cam1,
            R=R,
            T_mm=T,
            E=E,
            F=F,
            baseline_mm=float(np.linalg.norm(T)),
            stereo_rms_px=0.0,
            epipolar_median_px=0.0,
            pairs_used=0,
            source_mode="offline_demo_synthetic",
        )
        self.calib_gt.validate()
        self._board_tex = self._build_texture()
        # 16 diverse fit poses: (cx_mm, cy_mm, z_mm, rx_deg, ry_deg, rz_deg)
        self.fit_poses: list[tuple[float, float, float, float, float, float]] = [
            # Near (370-415 mm) x 5
            (-10.0, -5.0, 385.0, 2.0, -2.0, 0.0),
            (-65.0, -35.0, 395.0, 16.0, 14.0, -5.0),
            (60.0, -30.0, 390.0, -14.0, -18.0, 6.0),
            (-50.0, 40.0, 405.0, 24.0, 10.0, -10.0),
            (55.0, 35.0, 410.0, -22.0, 16.0, 8.0),
            # Mid (480-545 mm) x 6
            (0.0, 0.0, 500.0, 1.0, 1.0, 0.0),
            (-95.0, -55.0, 510.0, 18.0, -22.0, 9.0),
            (95.0, -50.0, 515.0, -18.0, 22.0, -9.0),
            (-90.0, 55.0, 520.0, 26.0, 12.0, 12.0),
            (90.0, 55.0, 525.0, -25.0, -14.0, -11.0),
            (15.0, -50.0, 535.0, 14.0, 26.0, -6.0),
            # Far (610-690 mm) x 5
            (0.0, 0.0, 635.0, -4.0, 4.0, 2.0),
            (-120.0, -60.0, 645.0, 15.0, 24.0, -8.0),
            (120.0, -55.0, 650.0, -16.0, -24.0, 8.0),
            (-110.0, 65.0, 665.0, 25.0, -15.0, 14.0),
            (115.0, 60.0, 680.0, -24.0, 18.0, -12.0),
        ]
        # 6 independent validation poses (distinct from fit_poses) across near / mid / far
        self.val_poses: list[tuple[float, float, float, float, float, float]] = [
            (-20.0, 10.0, 392.0, 6.0, -8.0, 3.0),
            (35.0, -18.0, 412.0, -17.0, 14.0, -4.0),
            (-25.0, -15.0, 505.0, 5.0, 9.0, -2.0),
            (40.0, 25.0, 532.0, 21.0, -16.0, 7.0),
            (-35.0, 15.0, 625.0, -8.0, -12.0, 5.0),
            (45.0, -22.0, 668.0, 19.0, 15.0, -6.0),
        ]
        self._seq = 1000

    def _build_texture(self, sq_px: int = 120) -> np.ndarray:
        cols, rows = 7, 5
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        b = cv2.aruco.CharucoBoard((cols, rows), self.square_mm, self.marker_mm, d)
        b.setLegacyPattern(False)
        raw = b.generateImage((cols * sq_px, rows * sq_px), marginSize=0, borderBits=1)
        # Mild anti-clipping levels similar to real screen
        return np.clip(np.rint(18.0 + (raw.astype(np.float64) / 255.0) * 222.0), 0, 255).astype(np.uint8)

    def render_pose(
        self,
        pose: tuple[float, float, float, float, float, float],
        *,
        sync_delta_ms: float = 3.2,
    ) -> tuple[StereoFramePair, dict[str, Any]]:
        cx, cy, cz, rx_d, ry_d, rz_d = pose
        cols, rows = 7, 5
        bw = cols * self.square_mm
        bh = rows * self.square_mm
        rx, ry, rz = np.deg2rad((rx_d, ry_d, rz_d))
        Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
        Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
        Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
        R_bc0 = Rz @ Ry @ Rx
        # Center the board at (cx, cy, cz) in cam0 optical-center frame
        center_local = np.array([bw * 0.5, bh * 0.5, 0.0], dtype=np.float64)
        t_bc0 = np.array([cx, cy, cz], dtype=np.float64) - R_bc0 @ center_local

        tex_h, tex_w = self._board_tex.shape
        margin_mm = 12.0
        outer_local = np.array(
            [
                [-margin_mm, -margin_mm, 0.0],
                [bw + margin_mm, -margin_mm, 0.0],
                [bw + margin_mm, bh + margin_mm, 0.0],
                [-margin_mm, bh + margin_mm, 0.0],
            ],
            dtype=np.float64,
        )

        # Render board into each camera via inverse homography + radial distortion warp
        imgs: list[np.ndarray] = []
        views = (
            (self.calib_gt.cam0, R_bc0, t_bc0),
            (self.calib_gt.cam1, self.calib_gt.R @ R_bc0, self.calib_gt.R @ t_bc0 + self.calib_gt.T_mm),
        )
        for cam, R_bc, t_bc in views:
            w, h = cam.resolution
            canvas = np.full((h, w), 126, dtype=np.uint8)
            # Project corners into undistorted camera coordinates for fast exact warp + distortion map
            rvec, _ = cv2.Rodrigues(R_bc)
            outer_px = cv2.projectPoints(outer_local, rvec, t_bc.reshape(3, 1), cam.K, cam.dist_coeffs)[0].reshape(-1, 2)
            x0 = max(0, int(math.floor(float(outer_px[:, 0].min()))) - 12)
            x1 = min(w, int(math.ceil(float(outer_px[:, 0].max()))) + 12)
            y0 = max(0, int(math.floor(float(outer_px[:, 1].min()))) - 12)
            y1 = min(h, int(math.ceil(float(outer_px[:, 1].max()))) + 12)
            if x1 > x0 and y1 > y0:
                xs = np.arange(x0, x1, dtype=np.float64)
                ys = np.arange(y0, y1, dtype=np.float64)
                ug, vg = np.meshgrid(xs, ys)
                # Iterative undistort pixels -> normalized rays
                pts_flat = np.column_stack((ug.ravel(), vg.ravel()))
                norm_xy = undistort_pixels(pts_flat, cam, normalized=True)
                rays = np.column_stack((norm_xy, np.ones(len(norm_xy), dtype=np.float64)))
                n_cam = R_bc[:, 2]
                d_plane = float(np.dot(n_cam, t_bc))
                denom = rays @ n_cam
                valid = np.abs(denom) > 1e-6
                t_hit = np.where(valid, d_plane / np.where(valid, denom, 1.0), -1.0)
                hit = rays * t_hit[:, None]
                rel = hit - t_bc[None, :]
                u_mm = rel @ R_bc[:, 0]
                v_mm = rel @ R_bc[:, 1]
                inside_margin = (
                    (t_hit > 0.0)
                    & (u_mm >= -margin_mm) & (u_mm <= bw + margin_mm)
                    & (v_mm >= -margin_mm) & (v_mm <= bh + margin_mm)
                )
                inside_tex = inside_margin & (u_mm >= 0.0) & (u_mm < bw) & (v_mm >= 0.0) & (v_mm < bh)
                ph, pw = y1 - y0, x1 - x0
                patch = np.full((ph, pw), 126, dtype=np.uint8)
                patch[inside_margin.reshape(ph, pw)] = 236
                if np.any(inside_tex):
                    tx_full = np.clip((u_mm / bw) * (tex_w - 1), 0, tex_w - 1).astype(np.float32).reshape(ph, pw)
                    ty_full = np.clip((v_mm / bh) * (tex_h - 1), 0, tex_h - 1).astype(np.float32).reshape(ph, pw)
                    remapped = cv2.remap(
                        self._board_tex,
                        tx_full,
                        ty_full,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    mask2d = inside_tex.reshape(ph, pw)
                    patch[mask2d] = remapped[mask2d]
                canvas[y0:y1, x0:x1] = patch
            imgs.append(cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR))

        self._seq += 1
        now_us = int(time.monotonic() * 1_000_000)
        t0_us = now_us - int(round(sync_delta_ms * 1000.0))
        t1_us = now_us
        pair = StereoFramePair(
            pair_id=self._seq,
            cam0=CameraFrame(
                sensor_id=self.calib_gt.cam0.name,
                image_bgr=imgs[0],
                timestamp_ms=t0_us / 1000.0,
                frame_index=self._seq,
                raw_metadata={
                    "native_raw": True,
                    "offline_demo": True,
                    "flip_180": 0,
                    "crop": "无裁切（离线演示原生）",
                    "timestamp_us": t0_us,
                    "timestamp_source": "offline_demo_monotonic",
                },
            ),
            cam1=CameraFrame(
                sensor_id=self.calib_gt.cam1.name,
                image_bgr=imgs[1],
                timestamp_ms=t1_us / 1000.0,
                frame_index=self._seq,
                raw_metadata={
                    "native_raw": True,
                    "offline_demo": True,
                    "flip_180": 1,
                    "crop": "无裁切（离线演示原生）",
                    "timestamp_us": t1_us,
                    "timestamp_source": "offline_demo_monotonic",
                },
            ),
            sync_delta_ms=float(sync_delta_ms),
            source_mode="offline_demo_synthetic",
        )
        truth = {
            "true_z_cam0_mm": round(float(cz), 2),
            "true_center_cam0_mm": [round(float(cx), 2), round(float(cy), 2), round(float(cz), 2)],
            "true_square_mm": self.square_mm,
        }
        return pair, truth


# ---------------------------------------------------------------------------
# Formal Calibration Controller
# ---------------------------------------------------------------------------

class FormalCalibStudio:
    """Stateful, disk-persisted Formal Stereo Calibration wizard controller."""

    def __init__(
        self,
        *,
        captures_root: Path,
        outputs_root: Path,
        prod_calib_json: Path,
        prod_calib_dvsc: Path,
        daemon_url: str | None = None,
    ) -> None:
        self.captures_root = Path(captures_root)
        self.outputs_root = Path(outputs_root)
        self.prod_calib_json = Path(prod_calib_json)
        self.prod_calib_dvsc = Path(prod_calib_dvsc)

        self.real_sessions_root = self.captures_root / "formal_calib_sessions"
        self.demo_sessions_root = self.captures_root / "formal_calib_demo_sessions"
        self.real_exports_root = self.outputs_root / "formal_calib_exports"
        self.demo_exports_root = self.outputs_root / "formal_calib_demo_exports"

        self._lock = threading.RLock()
        self._daemon_url: str = (daemon_url or "").strip().rstrip("/")
        self._snap_slot = 0
        self._last_probe_seq: int | None = None
        self._last_probe_ts: float = 0.0
        self._demo_rigs: dict[float, _OfflineDemoRig] = {}
        self._demo_preview_idx = 0
        self._overlay_cache: dict[str, bytes] = {}
        self._preview_conns: dict[int, tuple[str, http.client.HTTPConnection]] = {}
        self._preview_locks = (threading.Lock(), threading.Lock())

    @property
    def daemon_url(self) -> str:
        return self._daemon_url

    def set_daemon_url(self, url: str) -> dict[str, Any]:
        cleaned = (url or "").strip().rstrip("/")
        if cleaned and not re.match(r"^https?://[A-Za-z0-9._:\[\]-]+$", cleaned):
            raise FormalCalibError("无效的板端地址格式（仅支持 http://host:port）", 400, "invalid_url")
        with self._lock:
            self._daemon_url = cleaned
            self._last_probe_seq = None
        return {"daemon_url": self._daemon_url}

    def _get_demo_rig(self, square_mm: float = 31.1) -> _OfflineDemoRig:
        key = round(float(square_mm), 4)
        rig = self._demo_rigs.get(key)
        if rig is None:
            rig = _OfflineDemoRig(square_mm=key)
            self._demo_rigs[key] = rig
        return rig

    def _sessions_root(self, mode: str) -> Path:
        if mode == "offline_demo":
            return self.demo_sessions_root
        if mode == "live":
            return self.real_sessions_root
        raise FormalCalibError(f"不支持的模式: {mode}", 400, "invalid_mode")

    def _exports_root(self, mode: str) -> Path:
        return self.demo_exports_root if mode == "offline_demo" else self.real_exports_root

    def _find_session_dir(self, session_id: str) -> tuple[Path, str]:
        if not _SESSION_ID_RE.match(session_id or ""):
            raise FormalCalibError(f"非法会话 ID: {session_id!r}", 400, "invalid_session_id")
        for mode, root in (("live", self.real_sessions_root), ("offline_demo", self.demo_sessions_root)):
            cand = root / session_id
            if (cand / "session.json").is_file():
                return cand, mode
        raise FormalCalibError(f"找不到标定会话: {session_id}", 404, "not_found")

    def _load_session(self, session_id: str) -> tuple[Path, dict[str, Any]]:
        sdir, _ = self._find_session_dir(session_id)
        data = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
        return sdir, data

    def _save_session(self, sdir: Path, data: dict[str, Any]) -> None:
        data["updated_utc"] = _utc_now_iso()
        _write_json_atomic(sdir / "session.json", data)

    def _production_digests(self) -> dict[str, Any]:
        return {
            "stereo_json_path": str(self.prod_calib_json),
            "stereo_json_sha256": _sha256_file(self.prod_calib_json),
            "stereo_dvsc_path": str(self.prod_calib_dvsc),
            "stereo_dvsc_sha256": _sha256_file(self.prod_calib_dvsc),
            "stereo_dvsc_crc32": _crc32_dvsc(self.prod_calib_dvsc),
        }

    # ------------------------------------------------------------------
    # Step 1: Non-invasive live probe & preview
    # ------------------------------------------------------------------
    def probe_source(self, *, mode: str = "live", daemon_url: str | None = None) -> dict[str, Any]:
        if mode == "offline_demo":
            rig = self._get_demo_rig(31.1)
            self._demo_preview_idx += 1
            return {
                "mode": "offline_demo",
                "offline_demo_banner": "离线演示模式：使用本地合成 7×5 ChArUco 双目原图，写入独立演示目录，绝不代表实机验收。",
                "daemon_url": "",
                "connected": True,
                "blocked": False,
                "block_reason": None,
                "manual_confirmation_needed": [],
                "raw_capture_available": True,
                "raw_capture_method": "offline_demo_synthetic_native",
                "frames_updating": True,
                "latest_pair_seq": 1000 + self._demo_preview_idx,
                "fps": 30.0,
                "sync_delta_ms": 3.2,
                "timestamp_source": "offline_demo_monotonic",
                "safety": {
                    "light_off": True,
                    "motor_stationary": True,
                    "uart_tx_blocked_by_wizard": True,
                    "note": "离线演示：光源关、电机不动、不发 UART。",
                },
                "cams": [
                    {
                        "index": 0,
                        "id": "CAM0 (demo_cam0)",
                        "resolution": list(rig.calib_gt.cam0.resolution),
                        "flip_180": 0,
                        "crop": "无裁切（离线演示原生）",
                        "bayer_phase": "SYNTH_RGB",
                    },
                    {
                        "index": 1,
                        "id": "CAM1 (demo_cam1)",
                        "resolution": list(rig.calib_gt.cam1.resolution),
                        "flip_180": 1,
                        "crop": "无裁切（离线演示原生）",
                        "bayer_phase": "SYNTH_RGB",
                    },
                ],
                "production_calib": self._production_digests(),
            }

        base = (daemon_url if daemon_url is not None else self._daemon_url).strip().rstrip("/")
        if not base:
            return {
                "mode": "live",
                "daemon_url": "",
                "connected": False,
                "blocked": True,
                "block_reason": "未配置板端 dualvisiond 地址（例如 http://192.168.10.103:8765），无法非侵入获取双目原图。",
                "manual_confirmation_needed": [
                    "确认板端 dualvisiond 已在运行且提供 /api/trial/snapshot 非侵入快照接口；",
                    "若板端当前由原厂 rkipc 占用，本向导绝不自动停服务或接管，请现场人工确认后再手动切换。",
                ],
                "raw_capture_available": False,
                "frames_updating": False,
                "safety": {"light_off": None, "motor_stationary": None, "uart_tx_blocked_by_wizard": True},
                "cams": [],
                "production_calib": self._production_digests(),
            }

        try:
            with urllib.request.urlopen(f"{base}/api/trial/status", timeout=2.5) as r:
                trial_st = json.loads(r.read().decode("utf-8"))
        except Exception as exc:
            return {
                "mode": "live",
                "daemon_url": base,
                "connected": False,
                "blocked": True,
                "block_reason": f"无法非侵入连接板端快照接口 {base}/api/trial/status：{exc}",
                "manual_confirmation_needed": [
                    "检查网线直连与板端 dualvisiond 是否在线；",
                    "如仅原厂服务在运行、需停 rkipc 才能切至 dualvisiond，请现场人工确认并自行切换，本向导不会自动接管或重启板端服务。",
                ],
                "raw_capture_available": False,
                "frames_updating": False,
                "safety": {"light_off": None, "motor_stationary": None, "uart_tx_blocked_by_wizard": True},
                "cams": [],
                "production_calib": self._production_digests(),
            }

        live_st: dict[str, Any] = {}
        try:
            with urllib.request.urlopen(f"{base}/api/status", timeout=2.5) as r:
                live_st = json.loads(r.read().decode("utf-8"))
        except Exception:
            live_st = {}

        sizes = trial_st.get("sizes") or [[0, 0], [0, 0]]
        flips = trial_st.get("flip_180") or [0, 0]
        bayers = trial_st.get("bayer_phase") or ["unknown", "unknown"]
        seq = int(trial_st.get("latest_pair_seq") or 0)
        enabled = bool(trial_st.get("enabled"))

        with self._lock:
            updating = (self._last_probe_seq is not None and seq > self._last_probe_seq) or (
                self._last_probe_seq is None and seq > 0 and float(live_st.get("fps") or 0.0) > 1.0
            )
            self._last_probe_seq = seq
            self._last_probe_ts = time.monotonic()

        aa55 = live_st.get("aa55") or {}
        safety_obj = live_st.get("safety") or {}
        motor_on = bool(aa55.get("motor_on", False))
        cmd_red = int(aa55.get("cmd_red_ma", 0) or 0)
        cmd_ir = int(aa55.get("cmd_ir_ma", 0) or 0)
        cutoff_laser = bool(safety_obj.get("cutoff_laser", True))
        light_off = (cmd_red == 0 and cmd_ir == 0 and cutoff_laser)
        motor_stationary = not motor_on

        blocked = not (bool(trial_st.get("ok")) and enabled and sizes[0][0] > 0 and sizes[1][0] > 0)
        block_reason = None
        manual_actions: list[str] = []
        if blocked:
            block_reason = "板端 /api/trial/status 未启用原图快照能力（enabled=false 或尺寸为 0）；浏览器预览 JPEG 不可用于标定。"
            manual_actions = [
                "确认板端 dualvisiond 启动参数包含 --trial-dir 且双摄已正常出流；",
                "本向导不自动重启板端服务，也不接管独占采集。",
            ]

        return {
            "mode": "live",
            "daemon_url": base,
            "connected": True,
            "blocked": blocked,
            "block_reason": block_reason,
            "manual_confirmation_needed": manual_actions,
            "raw_capture_available": not blocked,
            "raw_capture_method": "dualvisiond_trial_snapshot_raw",
            "frames_updating": bool(updating),
            "latest_pair_seq": seq,
            "fps": round(float(live_st.get("fps") or 0.0), 2),
            "sync_delta_ms": round(float(live_st.get("sync_delta_ms") or 0.0), 3),
            "timestamp_source": "V4L2 CLOCK_MONOTONIC (dualvisiond v4l2_stereo)",
            "board_loaded_calib_crc32": trial_st.get("calib_crc32"),
            "safety": {
                "light_off": light_off,
                "motor_stationary": motor_stationary,
                "cmd_red_ma": cmd_red,
                "cmd_ir_ma": cmd_ir,
                "cutoff_laser": cutoff_laser,
                "motor_on": motor_on,
                "uart_tx_blocked_by_wizard": True,
                "note": "只读探测：向导绝不启光、不动电机、不发 UART 指令。",
            },
            "cams": [
                {
                    "index": 0,
                    "id": "CAM0 (/dev/video1 · GC8613)",
                    "resolution": list(sizes[0]),
                    "flip_180": int(flips[0]),
                    "crop": "无裁切（原生全幅）",
                    "bayer_phase": str(bayers[0]),
                },
                {
                    "index": 1,
                    "id": "CAM1 (/dev/video12 · IMX415)",
                    "resolution": list(sizes[1]),
                    "flip_180": int(flips[1]),
                    "crop": "硬件 2×2 Binning（原生全幅）" if list(sizes[1]) == [1920, 1080] else "无裁切（原生全幅）",
                    "bayer_phase": str(bayers[1]),
                },
            ],
            "production_calib": self._production_digests(),
        }

    def proxy_preview(self, cam_idx: int, *, mode: str = "live", daemon_url: str | None = None) -> tuple[bytes, str, dict[str, str]]:
        if cam_idx not in (0, 1):
            raise FormalCalibError("cam_idx must be 0 or 1", 400)
        if mode == "offline_demo":
            rig = self._get_demo_rig(31.1)
            pose = rig.fit_poses[self._demo_preview_idx % len(rig.fit_poses)]
            pair, _ = rig.render_pose(pose)
            img = (pair.cam0.image_bgr if cam_idx == 0 else pair.cam1.image_bgr).copy()
            cv2.rectangle(img, (8, 8), (430, 44), (48, 28, 12), -1)
            cv2.putText(
                img,
                f"OFFLINE DEMO · CAM{cam_idx} PREVIEW ONLY",
                (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (110, 215, 255),
                2,
                cv2.LINE_AA,
            )
            return _encode_jpeg(img, max_width=640, quality=78), "image/jpeg", {
                "X-Formal-Calib-Preview-Only": "1",
                "X-DV-Seq": str(pair.pair_id),
            }

        base = (daemon_url if daemon_url is not None else self._daemon_url).strip().rstrip("/")
        if not base:
            raise FormalCalibError("未配置板端地址，无法拉取预览", 503, "no_daemon")
        parsed = urllib.parse.urlsplit(base)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with self._preview_locks[cam_idx]:
            for attempt in range(2):
                cached = self._preview_conns.get(cam_idx)
                conn = cached[1] if (cached and cached[0] == base) else None
                if conn is None:
                    if cached is not None:
                        try:
                            cached[1].close()
                        except Exception:
                            pass
                    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
                    conn = cls(host, port, timeout=2.5)
                    self._preview_conns[cam_idx] = (base, conn)
                try:
                    conn.request("GET", f"/api/preview/cam{cam_idx}", headers={"Connection": "keep-alive"})
                    resp = conn.getresponse()
                    data = resp.read()
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    ctype = resp.getheader("Content-Type", "image/jpeg")
                    seq = resp.getheader("X-DV-Seq") or resp.getheader("X-Frame-Seq") or ""
                    return data, ctype, {
                        "X-Formal-Calib-Preview-Only": "1",
                        "X-DV-Seq": seq,
                    }
                except Exception as exc:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._preview_conns.pop(cam_idx, None)
                    if attempt == 1:
                        raise FormalCalibError(f"拉取预览失败（不影响原图隔离）：{exc}", 503, "preview_unavailable") from exc
        raise FormalCalibError("拉取预览失败", 503, "preview_unavailable")

    # ------------------------------------------------------------------
    # Session management (create / list / get / resume)
    # ------------------------------------------------------------------
    def list_sessions(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for mode, root in (("live", self.real_sessions_root), ("offline_demo", self.demo_sessions_root)):
            if not root.is_dir():
                continue
            for cand in sorted(root.iterdir(), reverse=True):
                sp = cand / "session.json"
                if not sp.is_file():
                    continue
                try:
                    d = json.loads(sp.read_text(encoding="utf-8"))
                    items.append({
                        "session_id": d["session_id"],
                        "mode": d["mode"],
                        "created_utc": d.get("created_utc"),
                        "updated_utc": d.get("updated_utc"),
                        "square_mm": d.get("config", {}).get("square_mm"),
                        "rig_note": d.get("config", {}).get("rig_note"),
                        "test_shot_passed": bool(d.get("test_shot_passed", False)),
                        "fit_count": len(d.get("fit_pairs", [])),
                        "val_count": len(d.get("val_pairs", [])),
                        "candidate_count": len(d.get("candidates", [])),
                        "latest_verdict": (d.get("latest_validation") or {}).get("verdict"),
                    })
                except Exception:
                    continue
        items.sort(key=lambda x: str(x.get("updated_utc") or ""), reverse=True)
        return {"sessions": items}

    def create_session(self, body: dict[str, Any]) -> dict[str, Any]:
        mode = str(body.get("mode") or "live").strip()
        if mode not in ("live", "offline_demo"):
            raise FormalCalibError("mode 必须为 live 或 offline_demo", 400, "invalid_mode")

        # Measured ChArUco square_mm is mandatory and NEVER defaulted from history!
        raw_sq = body.get("square_mm")
        if raw_sq is None or str(raw_sq).strip() == "":
            raise FormalCalibError("请先实测并输入本次 7×5 ChArUco 格宽（mm），不默认沿用历史格宽", 400, "missing_square_mm")
        try:
            sq = float(raw_sq)
        except (TypeError, ValueError) as exc:
            raise FormalCalibError("格宽必须为有效正数（mm）", 400, "invalid_square_mm") from exc
        if not math.isfinite(sq) or not (5.0 <= sq <= 150.0):
            raise FormalCalibError("格宽超出合理范围（5.0–150.0 mm），请复核连续 5 格 ÷ 5 的实测值", 400, "invalid_square_mm")

        horiz_5 = body.get("horiz_5_mm")
        vert_5 = body.get("vert_5_mm")
        if horiz_5 is not None and vert_5 is not None and str(horiz_5).strip() != "" and str(vert_5).strip() != "":
            h5, v5 = float(horiz_5), float(vert_5)
            if abs(h5 - v5) / 5.0 > 0.35:
                raise FormalCalibError(
                    f"横竖 5 格实测不一致（横 {h5:.2f} mm vs 竖 {v5:.2f} mm，单格差 {abs(h5 - v5)/5.0:.2f} mm > 0.35 mm），请检查屏幕缩放或长宽比",
                    400,
                    "anisotropic_board",
                )

        datum_label = str(body.get("distance_datum") or "").strip()
        if not datum_label:
            raise FormalCalibError("请填写量距起点说明（例如：未对齐基准 / 镜头前缘 / cam0光心）", 400, "missing_datum")
        datum_aligned = bool(body.get("datum_aligned_to_cam0", False))
        datum_offset_mm = body.get("datum_offset_to_cam0_mm")
        if datum_aligned:
            if datum_offset_mm is None or str(datum_offset_mm).strip() == "":
                raise FormalCalibError("已勾选基准对齐 cam0 光心时，必须填写已核定的偏移量（mm，可为 0）", 400, "missing_datum_offset")
            datum_offset_mm = float(datum_offset_mm)
            if not math.isfinite(datum_offset_mm):
                raise FormalCalibError("基准偏移量必须为有限数值", 400, "invalid_datum_offset")
        else:
            datum_offset_mm = None

        rig_note = str(body.get("rig_note") or "").strip()
        if not rig_note:
            raise FormalCalibError("请填写本次机位备注（便于后续追溯固定机位与标定板介质）", 400, "missing_rig_note")

        daemon_url = str(body.get("daemon_url") or self._daemon_url).strip().rstrip("/")
        if mode == "live" and daemon_url:
            self.set_daemon_url(daemon_url)

        prefix = "demo" if mode == "offline_demo" else "calib"
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        session_id = f"{prefix}_{ts_tag}_{uuid.uuid4().hex[:6]}"
        sdir = self._sessions_root(mode) / session_id
        (sdir / "fit").mkdir(parents=True, exist_ok=True)
        (sdir / "val").mkdir(parents=True, exist_ok=True)
        (sdir / "test_shots").mkdir(parents=True, exist_ok=True)
        (sdir / "candidates").mkdir(parents=True, exist_ok=True)

        marker_mm = round(sq * 26.0 / 35.0, 4)
        session_data: dict[str, Any] = {
            "schema": "formal_stereo_calib_session_v1",
            "session_id": session_id,
            "mode": mode,
            "is_offline_demo": mode == "offline_demo",
            "created_utc": _utc_now_iso(),
            "updated_utc": _utc_now_iso(),
            "session_dir": str(sdir),
            "config": {
                "board": {
                    "type": "charuco",
                    "cols": 7,
                    "rows": 5,
                    "square_mm": round(sq, 4),
                    "marker_mm": marker_mm,
                    "dictionary": "DICT_5X5_100",
                    "legacy_pattern": False,
                },
                "square_mm": round(sq, 4),
                "marker_mm": marker_mm,
                "horiz_5_mm": float(horiz_5) if horiz_5 not in (None, "") else None,
                "vert_5_mm": float(vert_5) if vert_5 not in (None, "") else None,
                "distance_datum": datum_label,
                "datum_aligned_to_cam0": datum_aligned,
                "datum_offset_to_cam0_mm": datum_offset_mm,
                "rig_note": rig_note,
                "daemon_url": daemon_url if mode == "live" else "",
                "thresholds": dict(FORMAL_THRESHOLDS),
            },
            "test_shot_passed": False,
            "last_test_shot": None,
            "fit_pairs": [],
            "val_pairs": [],
            "rejected_log": [],
            "candidates": [],
            "latest_validation": None,
            "exports": [],
            "demo_cursors": {"fit": 0, "val": 0, "test": 0},
            "production_calib_at_start": self._production_digests(),
        }
        self._save_session(sdir, session_data)
        return self._decorate_session(session_data)

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            _, data = self._load_session(session_id)
            return self._decorate_session(data)

    def _coverage_summary(self, pairs: list[dict[str, Any]], target_count: int, min_count: int) -> dict[str, Any]:
        dist = {"near": 0, "mid": 0, "far": 0, "unknown": 0}
        tilt = {"frontal": 0, "mid_tilt": 0, "steep_tilt": 0, "unknown": 0}
        grid = [0] * 9
        for p in pairs:
            g = p.get("guidance") or {}
            db = str(g.get("distance_band") or "unknown")
            tb = str(g.get("tilt_band") or "unknown")
            dist[db] = dist.get(db, 0) + 1
            tilt[tb] = tilt.get(tb, 0) + 1
            cell = g.get("grid_cell")
            if isinstance(cell, int) and 0 <= cell < 9:
                grid[cell] += 1
        bands_covered = sum(1 for k in ("near", "mid", "far") if dist[k] > 0)
        grid_cells_covered = sum(1 for c in grid if c > 0)
        return {
            "count": len(pairs),
            "target_count": target_count,
            "min_count": min_count,
            "ready": len(pairs) >= min_count,
            "distance_bands": dist,
            "distance_bands_covered": bands_covered,
            "tilt_bands": tilt,
            "grid_3x3": grid,
            "grid_cells_covered": grid_cells_covered,
        }

    def _decorate_session(self, data: dict[str, Any]) -> dict[str, Any]:
        out = dict(data)
        out["fit_coverage"] = self._coverage_summary(
            data.get("fit_pairs", []),
            FORMAL_THRESHOLDS["target_fit_pairs"],
            FORMAL_THRESHOLDS["min_fit_pairs"],
        )
        out["val_coverage"] = self._coverage_summary(
            data.get("val_pairs", []),
            FORMAL_THRESHOLDS["target_val_pairs"],
            FORMAL_THRESHOLDS["min_val_pairs"],
        )
        out["production_calib_now"] = self._production_digests()
        return out

    # ------------------------------------------------------------------
    # Raw pair acquisition (Live non-invasive OR Offline demo)
    # ------------------------------------------------------------------
    def _grab_live_native_raw(self, daemon_url: str) -> tuple[str, StereoFramePair | None, dict[str, Any], str]:
        """Returns (status_code, pair_or_None, meta, message).

        status_code in {"clear_ok", "missing_metadata", "raw_unavailable"}.
        """
        base = daemon_url.strip().rstrip("/")
        if not base:
            return "raw_unavailable", None, {}, "未配置板端 dualvisiond 地址，原图不可取（不自动接管）。"

        def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
            raw = json.dumps(payload).encode("utf-8") if payload is not None else None
            req = urllib.request.Request(
                f"{base}{path}",
                data=raw,
                headers={"Content-Type": "application/json"} if raw is not None else {},
                method="POST" if raw is not None else "GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        def _http_bytes(path: str, timeout: float = 15.0) -> bytes:
            with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as resp:
                return resp.read()

        with self._lock:
            self._snap_slot = (self._snap_slot + 1) % 2
            snap_id = f"formal_calib_{self._snap_slot}"

        try:
            _http_json("/api/trial/snapshot", {"snapshot_id": snap_id}, timeout=5.0)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                st = _http_json("/api/trial/status", timeout=3.0)
                snap = (st or {}).get("snapshot") or {}
                state = str(snap.get("state") or "")
                if state == "ready" and str(snap.get("snapshot_id") or "") == snap_id:
                    break
                if state == "error":
                    return "raw_unavailable", None, {"snapshot": snap}, f"板端快照报错：{snap.get('error') or 'unknown'}"
                time.sleep(0.05)
            else:
                return "raw_unavailable", None, {}, "等待板端原生全分辨快照超时（断流或被占用，未计入样本）。"

            qs = urllib.parse.urlencode({"snapshot_id": snap_id})
            manifest = _http_json(f"/api/trial/snapshot/manifest?{qs}", timeout=5.0)
        except Exception as exc:
            return "raw_unavailable", None, {}, f"原图快照链路不可用（未自动停服务/未切换独占）：{exc}"

        cams = manifest.get("cams")
        pair_seq = manifest.get("pair_seq")
        sync_ms = manifest.get("sync_delta_ms")
        if not isinstance(cams, list) or len(cams) < 2 or pair_seq is None or sync_ms is None:
            return "missing_metadata", None, {"manifest": manifest}, "快照清单缺少 pair_seq / sync_delta_ms / 双路元数据，拒绝采纳。"

        meta_issues: list[str] = []
        frames: list[CameraFrame] = []
        cam_metas: list[dict[str, Any]] = []
        for idx in (0, 1):
            cm = cams[idx]
            w = int(cm.get("width") or 0)
            h = int(cm.get("height") or 0)
            stride = int(cm.get("stride") or 0)
            ts_us = cm.get("timestamp_us")
            seq = cm.get("seq")
            bayer = cm.get("bayer_phase")
            flip_180 = cm.get("flip_180")
            if w <= 0 or h <= 0 or stride <= 0 or ts_us in (None, 0) or seq is None or bayer is None or flip_180 is None:
                meta_issues.append(f"CAM{idx} 缺少尺寸/时间戳/帧号/Bayer/翻转元数据")
                continue
            try:
                raw_qs = urllib.parse.urlencode({"snapshot_id": snap_id, "cam": str(idx)})
                raw_bytes = _http_bytes(f"/api/trial/snapshot/raw?{raw_qs}", timeout=15.0)
            except Exception as exc:
                return "raw_unavailable", None, {"manifest": manifest}, f"下载 CAM{idx} 原图失败：{exc}"

            expected_min = h * stride
            if len(raw_bytes) < expected_min:
                return "raw_unavailable", None, {"manifest": manifest}, f"CAM{idx} 原图字节不完整（{len(raw_bytes)} < {expected_min}）"

            is_raw12 = stride >= w * 2
            if is_raw12:
                raw10 = unpack_rkcif_raw12(raw_bytes, w, h, stride=stride)
                bl = 48.0
            else:
                raw10 = unpack_rkcif_raw10(raw_bytes, w, h, stride=stride)
                bl = estimate_raw10_black_level(raw10, "auto")
            bgr = demosaic_and_normalize_raw10(
                raw10,
                str(bayer),
                flip="180" if int(flip_180) else "none",
                auto_wb=True,
                gamma=2.2,
                auto_exposure=True,
                black_level=bl,
            )
            if (bgr.shape[1], bgr.shape[0]) != (w, h):
                return "raw_unavailable", None, {"manifest": manifest}, f"CAM{idx} 解码尺寸与原生声明不一致"
            sensor_id = CAM0_DEFAULTS["sensor_id"] if idx == 0 else ("cam1_imx415" if is_raw12 else CAM1_DEFAULTS["sensor_id"])
            cmeta = {
                "native_raw": True,
                "width": w,
                "height": h,
                "stride": stride,
                "raw_bits": 12 if is_raw12 else 10,
                "bayer_phase": str(bayer),
                "flip_180": int(flip_180),
                "crop": "硬件 2×2 Binning（原生全幅）" if (idx == 1 and w == 1920 and h == 1080) else "无裁切（原生全幅）",
                "seq": int(seq),
                "timestamp_us": int(ts_us),
                "timestamp_source": "V4L2 CLOCK_MONOTONIC (dualvisiond)",
            }
            cam_metas.append(cmeta)
            frames.append(
                CameraFrame(
                    sensor_id=sensor_id,
                    image_bgr=bgr,
                    timestamp_ms=float(ts_us) / 1000.0,
                    frame_index=int(seq),
                    raw_metadata=cmeta,
                )
            )

        if meta_issues:
            return "missing_metadata", None, {"manifest": manifest, "issues": meta_issues}, "；".join(meta_issues)

        sync_f = float(sync_ms)
        if not math.isfinite(sync_f) or sync_f < 0.0:
            return "missing_metadata", None, {"manifest": manifest}, "同步差非有限数，拒绝采纳。"

        pair = StereoFramePair(
            pair_id=int(pair_seq),
            cam0=frames[0],
            cam1=frames[1],
            sync_delta_ms=sync_f,
            source_mode="dualvisiond_snapshot",
        )
        info = {
            "pair_seq": int(pair_seq),
            "sync_delta_ms": round(sync_f, 3),
            "timestamp_source": "V4L2 CLOCK_MONOTONIC (dualvisiond)",
            "cams": cam_metas,
            "is_native_raw": True,
        }
        return "clear_ok", pair, info, "已取得双路原生原图与完整同步元数据"

    def _grab_demo_pair(
        self,
        data: dict[str, Any],
        *,
        group: str,
        fault: str = "none",
    ) -> tuple[str, StereoFramePair | None, dict[str, Any], str, dict[str, Any] | None]:
        """Acquire a synthetic offline demo pair with optional deterministic fault injection."""
        if fault == "stream_drop":
            return "raw_unavailable", None, {"fault": fault}, "【离线演示故障注入】模拟板端断流/快照超时：原图不可取，未计入样本。", None

        sq = float(data["config"]["square_mm"])
        rig = self._get_demo_rig(sq)
        cursors = data.setdefault("demo_cursors", {"fit": 0, "val": 0, "test": 0})
        if group == "val":
            idx = int(cursors.get("val", 0))
            pose = rig.val_poses[idx % len(rig.val_poses)]
            next_cursor = idx + 1
        elif group == "fit":
            idx = int(cursors.get("fit", 0))
            pose = rig.fit_poses[idx % len(rig.fit_poses)]
            next_cursor = idx + 1
        else:
            idx = int(cursors.get("test", 0))
            pose = rig.fit_poses[0] if idx == 0 else rig.fit_poses[min(idx, len(rig.fit_poses) - 1)]
            next_cursor = idx + 1

        if fault == "duplicate_pose" and group in ("fit", "val"):
            existing = data.get(f"{group}_pairs", [])
            if existing:
                # Reuse the previous pose cursor to force an identical pose
                prev_idx = max(0, int(cursors.get(group, 1)) - 1)
                pose = (rig.val_poses if group == "val" else rig.fit_poses)[prev_idx % (len(rig.val_poses) if group == "val" else len(rig.fit_poses))]
                next_cursor = int(cursors.get(group, 0))

        sync_ms = 34.5 if fault == "skew_mismatch" else 3.2
        pair, truth = rig.render_pose(pose, sync_delta_ms=sync_ms)

        if fault == "low_corners":
            # Black out most of cam1 so shared corners < 6
            pair.cam1.image_bgr[:, :] = 40

        if fault == "missing_metadata":
            info = {
                "pair_seq": pair.pair_id,
                "sync_delta_ms": None,
                "timestamp_source": None,
                "cams": [
                    {"width": pair.cam0.image_bgr.shape[1], "height": pair.cam0.image_bgr.shape[0], "seq": pair.cam0.frame_index, "timestamp_us": None, "flip_180": 0},
                    {"width": pair.cam1.image_bgr.shape[1], "height": pair.cam1.image_bgr.shape[0], "seq": pair.cam1.frame_index, "timestamp_us": None, "flip_180": 1},
                ],
                "is_native_raw": True,
                "fault": fault,
            }
            return "missing_metadata", pair, info, "【离线演示故障注入】模拟缺时间戳与同步差元数据：拒绝采纳。", truth

        if fault == "none":
            cursors[group] = next_cursor

        info = {
            "pair_seq": pair.pair_id,
            "sync_delta_ms": round(float(pair.sync_delta_ms), 3),
            "timestamp_source": "offline_demo_monotonic",
            "cams": [
                {
                    "native_raw": True,
                    "width": int(pair.cam0.image_bgr.shape[1]),
                    "height": int(pair.cam0.image_bgr.shape[0]),
                    "raw_bits": 8,
                    "bayer_phase": "SYNTH_RGB",
                    "flip_180": 0,
                    "crop": "无裁切（离线演示原生）",
                    "seq": int(pair.cam0.frame_index),
                    "timestamp_us": int(pair.cam0.raw_metadata["timestamp_us"]),
                    "timestamp_source": "offline_demo_monotonic",
                },
                {
                    "native_raw": True,
                    "width": int(pair.cam1.image_bgr.shape[1]),
                    "height": int(pair.cam1.image_bgr.shape[0]),
                    "raw_bits": 8,
                    "bayer_phase": "SYNTH_RGB",
                    "flip_180": 1,
                    "crop": "无裁切（离线演示原生）",
                    "seq": int(pair.cam1.frame_index),
                    "timestamp_us": int(pair.cam1.raw_metadata["timestamp_us"]),
                    "timestamp_source": "offline_demo_monotonic",
                },
            ],
            "is_native_raw": True,
            "offline_demo": True,
        }
        return "clear_ok", pair, info, "离线演示合成原图已生成", truth

    # ------------------------------------------------------------------
    # Step 2: Test Shot (试拍一对)
    # ------------------------------------------------------------------
    def run_test_shot(self, session_id: str, *, fault: str = "none") -> dict[str, Any]:
        with self._lock:
            sdir, data = self._load_session(session_id)
            mode = data["mode"]
            board_cfg = data["config"]["board"]
            max_sync = float(FORMAL_THRESHOLDS["max_sync_delta_ms"])
            min_shared = int(FORMAL_THRESHOLDS["min_shared_corners"])

            if mode == "offline_demo":
                grab_status, pair, info, msg, _ = self._grab_demo_pair(data, group="test", fault=fault)
            else:
                grab_status, pair, info, msg = self._grab_live_native_raw(data["config"].get("daemon_url") or self._daemon_url)

            result: dict[str, Any] = {
                "timestamp_utc": _utc_now_iso(),
                "diagnostic_status": grab_status,  # clear_ok | missing_metadata | raw_unavailable
                "passed": False,
                "message": msg,
                "pair_seq": info.get("pair_seq"),
                "sync_delta_ms": info.get("sync_delta_ms"),
                "timestamp_source": info.get("timestamp_source"),
                "cams": info.get("cams", []),
                "cam0_corners": 0,
                "cam1_corners": 0,
                "shared_corners": 0,
                "guidance": None,
                "cam0_overlay_url": None,
                "cam1_overlay_url": None,
            }

            if pair is not None:
                id0, pt0 = _detect_charuco_multiscale(pair.cam0.image_bgr, board_cfg)
                id1, pt1 = _detect_charuco_multiscale(pair.cam1.image_bgr, board_cfg)
                shared, i0, i1 = np.intersect1d(id0, id1, assume_unique=True, return_indices=True)
                shared_set = set(int(x) for x in shared.tolist())
                vis0 = _draw_corner_overlay(pair.cam0.image_bgr, id0, pt0, shared_set, "CAM0 TEST")
                vis1 = _draw_corner_overlay(pair.cam1.image_bgr, id1, pt1, shared_set, "CAM1 TEST")
                k0 = f"{session_id}_test_cam0"
                k1 = f"{session_id}_test_cam1"
                self._overlay_cache[k0] = _encode_jpeg(vis0, max_width=840, quality=84)
                self._overlay_cache[k1] = _encode_jpeg(vis1, max_width=840, quality=84)
                # Persist latest test shot overlay on disk so session reload shows it too
                (sdir / "test_shots" / "last_cam0.jpg").write_bytes(self._overlay_cache[k0])
                (sdir / "test_shots" / "last_cam1.jpg").write_bytes(self._overlay_cache[k1])

                result["cam0_corners"] = int(len(id0))
                result["cam1_corners"] = int(len(id1))
                result["shared_corners"] = int(len(shared))
                result["cam0_overlay_url"] = f"/api/formal-calib/sessions/{session_id}/image/test_cam0?t={int(time.time()*1000)}"
                result["cam1_overlay_url"] = f"/api/formal-calib/sessions/{session_id}/image/test_cam1?t={int(time.time()*1000)}"

                if len(shared) >= min_shared:
                    pattern, _ = _board_detector(board_cfg)
                    result["guidance"] = _estimate_framing_guidance(
                        pattern[shared],
                        pt0[i0],
                        (pair.cam0.image_bgr.shape[1], pair.cam0.image_bgr.shape[0]),
                    )

                if grab_status == "clear_ok":
                    sync_val = float(info["sync_delta_ms"])
                    if sync_val > max_sync:
                        result["diagnostic_status"] = "missing_metadata"
                        result["message"] = f"同步差过大（{sync_val:.2f} ms > {max_sync:.1f} ms），请检查帧率/消隐相位，试拍未通过。"
                    elif len(shared) < min_shared:
                        result["diagnostic_status"] = "clear_ok"
                        result["passed"] = False
                        result["message"] = f"原图与元数据正常，但共同角点不足（{len(shared)} < {min_shared}），请把 7×5 标定板移入双目共视区后重试。"
                    else:
                        result["diagnostic_status"] = "clear_ok"
                        result["passed"] = True
                        result["message"] = f"试拍合格 ✓（清楚可用）：共同角点 {len(shared)}/24，同步差 {sync_val:.2f} ms，可进入第 3 步正式采集。"

            data["last_test_shot"] = result
            if result["passed"]:
                data["test_shot_passed"] = True
            self._save_session(sdir, data)
            return {"test_shot": result, "session": self._decorate_session(data)}

    # ------------------------------------------------------------------
    # Step 3: Formal Capture (Fit group & Validation group, strictly isolated)
    # ------------------------------------------------------------------
    def _is_duplicate_pose(
        self,
        existing_pairs: list[dict[str, Any]],
        pair_seq: int,
        shared_ids: np.ndarray,
        pt0_shared: np.ndarray,
        pt1_shared: np.ndarray,
    ) -> str | None:
        id_map0 = {int(k): pt0_shared[i] for i, k in enumerate(shared_ids.tolist())}
        id_map1 = {int(k): pt1_shared[i] for i, k in enumerate(shared_ids.tolist())}
        for prev in existing_pairs:
            if int(prev.get("pair_seq", -1)) == int(pair_seq):
                return f"与已有样本 {prev['pair_id']} 帧号相同（#{pair_seq}），请勿重复连拍"
            prev_ids = prev.get("shared_ids") or []
            prev_p0 = prev.get("pts0_shared") or []
            prev_p1 = prev.get("pts1_shared") or []
            common = [i for i, cid in enumerate(prev_ids) if int(cid) in id_map0]
            if len(common) >= 6:
                d0 = [float(np.linalg.norm(np.asarray(prev_p0[i]) - id_map0[int(prev_ids[i])])) for i in common]
                d1 = [float(np.linalg.norm(np.asarray(prev_p1[i]) - id_map1[int(prev_ids[i])])) for i in common]
                if max(d0) < FORMAL_THRESHOLDS["dup_cam0_px"] and max(d1) < FORMAL_THRESHOLDS["dup_cam1_px"]:
                    return (
                        f"与已有样本 {prev['pair_id']} 姿态过于接近（最大位移 cam0={max(d0):.1f}px, cam1={max(d1):.1f}px），"
                        "请换不同距离、倾角或画面位置后再拍"
                    )
        return None

    def capture_group_pair(
        self,
        session_id: str,
        *,
        group: str,
        ruler_distance_mm: float | None = None,
        ruler_datum_note: str | None = None,
        ruler_datum_aligned_cam0: bool | None = None,
        ruler_datum_offset_mm: float | None = None,
        fault: str = "none",
    ) -> dict[str, Any]:
        if group not in ("fit", "val"):
            raise FormalCalibError("group 必须为 fit 或 val", 400, "invalid_group")

        with self._lock:
            sdir, data = self._load_session(session_id)
            if not data.get("test_shot_passed"):
                raise FormalCalibError("试拍尚未通过，禁止进入正式采集。请先在第 2 步完成「试拍一对」并确认清楚可用。", 409, "test_shot_required")

            mode = data["mode"]
            board_cfg = data["config"]["board"]
            max_sync = float(FORMAL_THRESHOLDS["max_sync_delta_ms"])
            min_shared = int(FORMAL_THRESHOLDS["min_shared_corners"])

            truth: dict[str, Any] | None = None
            if mode == "offline_demo":
                grab_status, pair, info, msg, truth = self._grab_demo_pair(data, group=group, fault=fault)
            else:
                grab_status, pair, info, msg = self._grab_live_native_raw(data["config"].get("daemon_url") or self._daemon_url)

            def _reject(reason_code: str, reason_msg: str) -> dict[str, Any]:
                rec = {
                    "timestamp_utc": _utc_now_iso(),
                    "group": group,
                    "reason_code": reason_code,
                    "reason": reason_msg,
                    "pair_seq": info.get("pair_seq"),
                    "sync_delta_ms": info.get("sync_delta_ms"),
                }
                data.setdefault("rejected_log", []).insert(0, rec)
                data["rejected_log"] = data["rejected_log"][:40]
                self._save_session(sdir, data)
                return {"accepted": False, "reason_code": reason_code, "message": reason_msg, "session": self._decorate_session(data)}

            if grab_status != "clear_ok" or pair is None:
                return _reject(grab_status, msg)

            sync_val = float(info["sync_delta_ms"])
            if sync_val > max_sync:
                return _reject("sync_skew_exceeded", f"同步差超限（{sync_val:.2f} ms > {max_sync:.1f} ms），拒绝采纳，未增加计数。")

            id0, pt0 = _detect_charuco_multiscale(pair.cam0.image_bgr, board_cfg)
            id1, pt1 = _detect_charuco_multiscale(pair.cam1.image_bgr, board_cfg)
            shared, i0, i1 = np.intersect1d(id0, id1, assume_unique=True, return_indices=True)
            if len(shared) < min_shared:
                return _reject("insufficient_corners", f"共同角点不足（{len(shared)} < {min_shared}；cam0={len(id0)}, cam1={len(id1)}），未计入样本。")

            pattern, _ = _board_detector(board_cfg)
            if np.linalg.matrix_rank(pattern[shared, :2] - pattern[shared[0], :2]) < 2:
                return _reject("collinear_corners", "共同角点共线退化，无法约束平面姿态，未计入样本。")

            # Anti-duplicate check against BOTH groups so a val pair can never duplicate a fit pair!
            all_existing = list(data.get("fit_pairs", [])) + list(data.get("val_pairs", []))
            dup_msg = self._is_duplicate_pose(all_existing, int(info["pair_seq"]), shared, pt0[i0], pt1[i1])
            if dup_msg is not None:
                return _reject("duplicate_pose", dup_msg)

            group_list = data[f"{group}_pairs"]
            idx_num = len(group_list) + 1
            pair_uid = f"{group}_{idx_num:03d}_{uuid.uuid4().hex[:4]}"
            gdir = sdir / group
            c0_name = f"{pair_uid}_cam0.png"
            c1_name = f"{pair_uid}_cam1.png"
            ov0_name = f"{pair_uid}_cam0_overlay.jpg"
            ov1_name = f"{pair_uid}_cam1_overlay.jpg"

            if not cv2.imwrite(str(gdir / c0_name), pair.cam0.image_bgr):
                raise FormalCalibError("保存 cam0 原图 PNG 失败", 500)
            if not cv2.imwrite(str(gdir / c1_name), pair.cam1.image_bgr):
                raise FormalCalibError("保存 cam1 原图 PNG 失败", 500)

            shared_set = set(int(x) for x in shared.tolist())
            vis0 = _draw_corner_overlay(pair.cam0.image_bgr, id0, pt0, shared_set, f"{group.upper()} #{idx_num} CAM0")
            vis1 = _draw_corner_overlay(pair.cam1.image_bgr, id1, pt1, shared_set, f"{group.upper()} #{idx_num} CAM1")
            (gdir / ov0_name).write_bytes(_encode_jpeg(vis0, max_width=840, quality=84))
            (gdir / ov1_name).write_bytes(_encode_jpeg(vis1, max_width=840, quality=84))

            guidance = _estimate_framing_guidance(
                pattern[shared],
                pt0[i0],
                (pair.cam0.image_bgr.shape[1], pair.cam0.image_bgr.shape[0]),
            )

            # Ruler fields (validation group only)
            ruler_entry: dict[str, Any] | None = None
            if group == "val":
                use_aligned = (
                    bool(ruler_datum_aligned_cam0)
                    if ruler_datum_aligned_cam0 is not None
                    else bool(data["config"].get("datum_aligned_to_cam0", False))
                )
                use_offset = (
                    float(ruler_datum_offset_mm)
                    if ruler_datum_offset_mm is not None
                    else data["config"].get("datum_offset_to_cam0_mm")
                )
                use_note = (
                    str(ruler_datum_note).strip()
                    if ruler_datum_note is not None and str(ruler_datum_note).strip()
                    else str(data["config"].get("distance_datum") or "")
                )
                # In offline demo mode, if caller didn't supply a manual ruler value, leave it None unless supplied
                r_dist = float(ruler_distance_mm) if ruler_distance_mm is not None else None
                ruler_entry = {
                    "ruler_distance_mm": r_dist,
                    "datum_note": use_note,
                    "datum_aligned_to_cam0": use_aligned,
                    "datum_offset_to_cam0_mm": float(use_offset) if (use_aligned and use_offset is not None) else None,
                    "demo_true_z_cam0_mm": truth.get("true_z_cam0_mm") if truth else None,
                }

            pair_rec: dict[str, Any] = {
                "pair_id": pair_uid,
                "group": group,
                "order": idx_num,
                "captured_utc": _utc_now_iso(),
                "source_mode": pair.source_mode,
                "pair_seq": int(info["pair_seq"]),
                "sync_delta_ms": round(sync_val, 3),
                "timestamp_source": info.get("timestamp_source"),
                "cams": info.get("cams", []),
                "cam0_file": f"{group}/{c0_name}",
                "cam1_file": f"{group}/{c1_name}",
                "cam0_sha256": _sha256_file(gdir / c0_name),
                "cam1_sha256": _sha256_file(gdir / c1_name),
                "cam0_overlay_url": f"/api/formal-calib/sessions/{session_id}/image/{group}/{ov0_name}",
                "cam1_overlay_url": f"/api/formal-calib/sessions/{session_id}/image/{group}/{ov1_name}",
                "cam0_corners": int(len(id0)),
                "cam1_corners": int(len(id1)),
                "shared_corners": int(len(shared)),
                "shared_ids": [int(x) for x in shared.tolist()],
                "pts0_shared": [[round(float(x), 3), round(float(y), 3)] for x, y in pt0[i0].tolist()],
                "pts1_shared": [[round(float(x), 3), round(float(y), 3)] for x, y in pt1[i1].tolist()],
                "guidance": guidance,
                "ruler": ruler_entry,
            }
            group_list.append(pair_rec)
            self._write_group_manifest(sdir, group, group_list)
            self._save_session(sdir, data)
            return {
                "accepted": True,
                "pair": pair_rec,
                "message": f"已保存至「{'拟合组' if group == 'fit' else '独立验收组'}」第 {len(group_list)} 对（共视角点 {len(shared)}，同步差 {sync_val:.2f} ms）。",
                "session": self._decorate_session(data),
            }

    def update_val_pair_ruler(self, session_id: str, pair_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            sdir, data = self._load_session(session_id)
            target = next((p for p in data.get("val_pairs", []) if p["pair_id"] == pair_id), None)
            if target is None:
                raise FormalCalibError(f"仅独立验收组样本支持填写尺量，未找到：{pair_id}", 404, "not_found")
            raw_d = body.get("ruler_distance_mm")
            r_dist = float(raw_d) if raw_d not in (None, "") else None
            if r_dist is not None and (not math.isfinite(r_dist) or r_dist <= 0):
                raise FormalCalibError("尺量距离必须为正数（mm）", 400)
            aligned = bool(body.get("datum_aligned_to_cam0", False))
            raw_off = body.get("datum_offset_to_cam0_mm")
            off = float(raw_off) if (aligned and raw_off not in (None, "")) else (0.0 if aligned else None)
            note = str(body.get("datum_note") or (target.get("ruler") or {}).get("datum_note") or "").strip()
            existing_truth = (target.get("ruler") or {}).get("demo_true_z_cam0_mm")
            target["ruler"] = {
                "ruler_distance_mm": r_dist,
                "datum_note": note,
                "datum_aligned_to_cam0": aligned,
                "datum_offset_to_cam0_mm": off,
                "demo_true_z_cam0_mm": existing_truth,
            }
            self._write_group_manifest(sdir, "val", data["val_pairs"])
            self._save_session(sdir, data)
            return {"pair": target, "session": self._decorate_session(data)}

    def delete_pair(self, session_id: str, group: str, pair_id: str) -> dict[str, Any]:
        if group not in ("fit", "val"):
            raise FormalCalibError("group 必须为 fit 或 val", 400)
        with self._lock:
            sdir, data = self._load_session(session_id)
            key = f"{group}_pairs"
            before = len(data[key])
            kept = []
            removed = None
            for p in data[key]:
                if p["pair_id"] == pair_id:
                    removed = p
                else:
                    kept.append(p)
            if removed is None or len(kept) == before:
                raise FormalCalibError(f"未找到样本 {pair_id}", 404)
            for rel in (removed.get("cam0_file"), removed.get("cam1_file")):
                if rel:
                    fp = sdir / rel
                    if fp.is_file():
                        fp.unlink()
            for idx, p in enumerate(kept, start=1):
                p["order"] = idx
            data[key] = kept
            self._write_group_manifest(sdir, group, kept)
            self._save_session(sdir, data)
            return {"deleted": pair_id, "session": self._decorate_session(data)}

    def _write_group_manifest(self, sdir: Path, group: str, pairs: list[dict[str, Any]]) -> None:
        manifest = {
            "schema": "formal_calib_group_manifest_v1",
            "group": group,
            "updated_utc": _utc_now_iso(),
            "pair_count": len(pairs),
            "pairs": [
                {
                    "pair_id": p["pair_id"],
                    "pair_seq": p["pair_seq"],
                    "source_mode": p["source_mode"],
                    "sync_delta_ms": p["sync_delta_ms"],
                    "timestamp_source": p["timestamp_source"],
                    "cam0_file": p["cam0_file"],
                    "cam1_file": p["cam1_file"],
                    "cam0_sha256": p["cam0_sha256"],
                    "cam1_sha256": p["cam1_sha256"],
                    "cams": p["cams"],
                    "shared_corners": p["shared_corners"],
                    "guidance": p["guidance"],
                    "ruler": p.get("ruler"),
                }
                for p in pairs
            ],
        }
        _write_json_atomic(sdir / group / "manifest.json", manifest)

    # ------------------------------------------------------------------
    # Step 4A: Generate Candidate (Fit group ONLY, NEVER touches production!)
    # ------------------------------------------------------------------
    def _load_pair_images(self, sdir: Path, rec: dict[str, Any]) -> StereoFramePair:
        i0 = cv2.imread(str(sdir / rec["cam0_file"]), cv2.IMREAD_COLOR)
        i1 = cv2.imread(str(sdir / rec["cam1_file"]), cv2.IMREAD_COLOR)
        if i0 is None or i1 is None:
            raise FormalCalibError(f"无法读取样本原图：{rec['pair_id']}", 500)
        cm0 = rec["cams"][0]
        cm1 = rec["cams"][1]
        return StereoFramePair(
            pair_id=int(rec["pair_seq"]),
            cam0=CameraFrame("cam0", i0, float(cm0["timestamp_us"]) / 1000.0, int(cm0["seq"]), cm0),
            cam1=CameraFrame("cam1", i1, float(cm1["timestamp_us"]) / 1000.0, int(cm1["seq"]), cm1),
            sync_delta_ms=float(rec["sync_delta_ms"]),
            source_mode=str(rec["source_mode"]),
        )

    def fit_candidate(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            sdir, data = self._load_session(session_id)
            fit_recs = list(data.get("fit_pairs", []))
            val_recs = list(data.get("val_pairs", []))
            fit_ids = {p["pair_id"] for p in fit_recs}
            val_ids = {p["pair_id"] for p in val_recs}
            # Hard assertion: validation frames NEVER enter fitting, tuning, or filtering!
            assert fit_ids.isdisjoint(val_ids), "CRITICAL: fit and val pair IDs overlapped!"
            fit_seqs = {int(p["pair_seq"]) for p in fit_recs}
            val_seqs = {int(p["pair_seq"]) for p in val_recs}
            assert fit_seqs.isdisjoint(val_seqs), "CRITICAL: fit and val frame seqs overlapped!"

            if len(fit_recs) < 3:
                raise FormalCalibError(
                    f"拟合组样本不足（当前 {len(fit_recs)} 对，至少需 3 对才能求解，正式验收要求 ≥ {FORMAL_THRESHOLDS['min_fit_pairs']} 对）。",
                    400,
                    "too_few_fit_pairs",
                )

            board_cfg = dict(data["config"]["board"])
            pairs = [self._load_pair_images(sdir, r) for r in fit_recs]
            max_sync = float(FORMAL_THRESHOLDS["max_sync_delta_ms"])
            try:
                calib = calibrate_stereo_from_pairs(pairs, board_cfg, max_sync_delta_ms=max_sync)
            except Exception as exc:
                raise FormalCalibError(f"双目拟合失败：{exc}", 400, "fit_failed") from exc

            version = f"v{len(data.get('candidates', [])) + 1:02d}_{datetime.now(timezone.utc).strftime('%H%M%S')}"
            cdir = sdir / "candidates" / version
            cdir.mkdir(parents=True, exist_ok=True)
            cand_json = cdir / "candidate.json"
            cand_dvsc = cdir / "candidate.dvsc"
            save_calibration(calib, cand_json)
            save_calibration_bin(calib, cand_dvsc)

            r_deg = np.degrees(cv2.Rodrigues(np.asarray(calib.R, dtype=np.float64))[0].ravel())
            cand_meta: dict[str, Any] = {
                "version": version,
                "created_utc": _utc_now_iso(),
                "fit_pair_ids": [p["pair_id"] for p in fit_recs],
                "fit_pairs_submitted": len(fit_recs),
                "fit_pairs_used": int(calib.pairs_used),
                "square_mm": float(board_cfg["square_mm"]),
                "marker_mm": float(board_cfg["marker_mm"]),
                "baseline_mm": round(float(calib.baseline_mm), 3),
                "T_mm": [round(float(x), 3) for x in calib.T_mm.tolist()],
                "R_deg": [round(float(x), 3) for x in r_deg.tolist()],
                "cam0_fx_fy": [round(float(calib.cam0.K[0, 0]), 2), round(float(calib.cam0.K[1, 1]), 2)],
                "cam1_fx_fy": [round(float(calib.cam1.K[0, 0]), 2), round(float(calib.cam1.K[1, 1]), 2)],
                "fit_stereo_rms_px": round(float(calib.stereo_rms_px), 3),
                "fit_epipolar_median_px": round(float(calib.epipolar_median_px), 3),
                "dvsc_crc32": _crc32_dvsc(cand_dvsc),
                "dvsc_sha256": _sha256_file(cand_dvsc),
                "candidate_json_rel": f"candidates/{version}/candidate.json",
                "candidate_dvsc_rel": f"candidates/{version}/candidate.dvsc",
                "auto_adopted": False,
            }
            _write_json_atomic(cdir / "fit_summary.json", cand_meta)
            data.setdefault("candidates", []).append(cand_meta)
            self._save_session(sdir, data)
            return {
                "candidate": cand_meta,
                "session": self._decorate_session(data),
            }

    # ------------------------------------------------------------------
    # Step 4B: Independent Validation (Val group ONLY, strict holdout!)
    # ------------------------------------------------------------------
    def validate_candidate(self, session_id: str, candidate_version: str | None = None) -> dict[str, Any]:
        with self._lock:
            sdir, data = self._load_session(session_id)
            cands = data.get("candidates", [])
            if not cands:
                raise FormalCalibError("请先点击「生成候选」再执行独立验收。", 400, "no_candidate")
            cand = (
                next((c for c in cands if c["version"] == candidate_version), None)
                if candidate_version
                else cands[-1]
            )
            if cand is None:
                raise FormalCalibError(f"找不到候选版本：{candidate_version}", 404, "candidate_not_found")

            val_recs = list(data.get("val_pairs", []))
            fit_ids = set(cand["fit_pair_ids"])
            val_ids = {p["pair_id"] for p in val_recs}
            # Enforce strict zero overlap between fit and validation groups
            if not fit_ids.isdisjoint(val_ids):
                raise FormalCalibError("检测到拟合组与验收组样本重叠，拒绝验收！", 500, "leakage_detected")

            calib = load_calibration_bin(sdir / cand["candidate_dvsc_rel"])
            board_cfg = dict(data["config"]["board"])
            square_mm = float(board_cfg["square_mm"])
            pattern, _ = _board_detector(board_cfg)

            per_pair: list[dict[str, Any]] = []
            for rec in val_recs:
                sh = np.asarray(rec["shared_ids"], dtype=np.int32)
                u0 = np.asarray(rec["pts0_shared"], dtype=np.float64)
                u1 = np.asarray(rec["pts1_shared"], dtype=np.float64)
                obj_mm = pattern[sh].astype(np.float64)

                # Linear DLT triangulation in cam0 optical-center frame
                x0 = undistort_pixels(u0, calib.cam0, normalized=True)
                x1 = undistort_pixels(u1, calib.cam1, normalized=True)
                P0 = np.eye(3, 4, dtype=np.float64)
                P1 = np.hstack([np.asarray(calib.R, dtype=np.float64), np.asarray(calib.T_mm, dtype=np.float64).reshape(3, 1)])
                X4 = cv2.triangulatePoints(P0, P1, x0.T, x1.T)
                X = (X4[:3] / X4[3]).T

                rvec0 = np.zeros((3, 1), dtype=np.float64)
                tvec0 = np.zeros((3, 1), dtype=np.float64)
                rvec1, _ = cv2.Rodrigues(np.asarray(calib.R, dtype=np.float64))
                tvec1 = np.asarray(calib.T_mm, dtype=np.float64).reshape(3, 1)

                proj0 = cv2.projectPoints(X, rvec0, tvec0, calib.cam0.K, calib.cam0.dist_coeffs)[0].reshape(-1, 2)
                proj1 = cv2.projectPoints(X, rvec1, tvec1, calib.cam1.K, calib.cam1.dist_coeffs)[0].reshape(-1, 2)
                reproj0_rms = float(np.sqrt(np.mean(np.sum((proj0 - u0) ** 2, axis=1))))
                reproj1_rms = float(np.sqrt(np.mean(np.sum((proj1 - u1) ** 2, axis=1))))
                samp = sampson_errors_px(calib.F, undistort_pixels(u0, calib.cam0), undistort_pixels(u1, calib.cam1))

                # Adjacent ChArUco square edge lengths vs independently measured square_mm
                dmat = np.linalg.norm(obj_mm[:, None, :] - obj_mm[None, :, :], axis=-1)
                ii, jj = np.where(np.triu(np.isclose(dmat, square_mm, atol=0.15)))
                edges = np.linalg.norm(X[ii] - X[jj], axis=1) if len(ii) else np.empty(0, dtype=np.float64)
                edge_err = edges - square_mm

                z_tri_med = float(np.median(X[:, 2]))
                band = "near" if z_tri_med < NEAR_MAX_MM else ("mid" if z_tri_med <= MID_MAX_MM else "far")

                # Physical ruler depth error: ONLY reported when ruler_distance_mm is provided AND datum is aligned to cam0!
                ruler = rec.get("ruler") or {}
                r_dist = ruler.get("ruler_distance_mm")
                r_aligned = bool(ruler.get("datum_aligned_to_cam0", False))
                r_offset = ruler.get("datum_offset_to_cam0_mm")
                phys_depth_err_mm: float | None = None
                phys_ref_z_mm: float | None = None
                if r_dist is not None and r_aligned and r_offset is not None:
                    phys_ref_z_mm = float(r_dist) + float(r_offset)
                    phys_depth_err_mm = z_tri_med - phys_ref_z_mm
                    phys_depth_note = f"已对齐 cam0 光心（尺量 {float(r_dist):.1f} + 偏移 {float(r_offset):+.1f} = {phys_ref_z_mm:.1f} mm）"
                elif r_dist is not None and not r_aligned:
                    phys_depth_note = "已填尺量但量距基准未对齐 cam0 光心，不报物理深度误差（不以单目 PnP 当真值）"
                else:
                    phys_depth_note = "未填写独立尺量或未对齐基准，不报物理深度误差（不以单目 PnP 当真值）"

                per_pair.append({
                    "pair_id": rec["pair_id"],
                    "pair_seq": rec["pair_seq"],
                    "distance_band": band,
                    "shared_corners": int(len(sh)),
                    "n_edges": int(len(edges)),
                    "z_tri_med_mm": round(z_tri_med, 2),
                    "edge_med_mm": round(float(np.median(edges)), 3) if len(edges) else None,
                    "edge_err_med_mm": round(float(np.median(edge_err)), 3) if len(edges) else None,
                    "edge_err_rmse_mm": round(float(np.sqrt(np.mean(edge_err ** 2))), 3) if len(edges) else None,
                    "edge_err_pct": round(float(100.0 * np.median(edge_err) / square_mm), 2) if len(edges) else None,
                    "reproj0_rms_px": round(reproj0_rms, 3),
                    "reproj1_rms_px": round(reproj1_rms, 3),
                    "sampson_med_px": round(float(np.median(samp)), 3),
                    "sampson_p90_px": round(float(np.percentile(samp, 90)), 3),
                    "physical_ref_z_mm": round(phys_ref_z_mm, 2) if phys_ref_z_mm is not None else None,
                    "physical_depth_err_mm": round(phys_depth_err_mm, 2) if phys_depth_err_mm is not None else None,
                    "physical_depth_note": phys_depth_note,
                })

            # Group summary by distance band
            by_band: list[dict[str, Any]] = []
            for band_key, band_label in (("near", "近距 (<430 mm)"), ("mid", "中距 (430–570 mm)"), ("far", "远距 (>570 mm)")):
                rows = [r for r in per_pair if r["distance_band"] == band_key]
                if not rows:
                    continue
                d_errs = [r["physical_depth_err_mm"] for r in rows if r["physical_depth_err_mm"] is not None]
                e_errs = [r["edge_err_med_mm"] for r in rows if r["edge_err_med_mm"] is not None]
                e_rmses = [r["edge_err_rmse_mm"] for r in rows if r["edge_err_rmse_mm"] is not None]
                by_band.append({
                    "band": band_key,
                    "label": band_label,
                    "n_pairs": len(rows),
                    "z_tri_med_mm": round(float(np.median([r["z_tri_med_mm"] for r in rows])), 2),
                    "reproj0_rms_med_px": round(float(np.median([r["reproj0_rms_px"] for r in rows])), 3),
                    "reproj1_rms_med_px": round(float(np.median([r["reproj1_rms_px"] for r in rows])), 3),
                    "sampson_med_px": round(float(np.median([r["sampson_med_px"] for r in rows])), 3),
                    "edge_err_med_mm": round(float(np.median(e_errs)), 3) if e_errs else None,
                    "edge_err_rmse_med_mm": round(float(np.median(e_rmses)), 3) if e_rmses else None,
                    "physical_depth_aligned_count": len(d_errs),
                    "physical_depth_err_med_mm": round(float(np.median(d_errs)), 2) if d_errs else None,
                    "physical_depth_note": (
                        f"已对齐 {len(d_errs)}/{len(rows)} 对"
                        if d_errs
                        else "未对齐量距基准，不报物理深度误差（不以单目 PnP 当真值）"
                    ),
                })

            # Verdict & explicit gate breakdown
            th = FORMAL_THRESHOLDS
            missing_reasons: list[str] = []
            fail_reasons: list[str] = []

            if int(cand["fit_pairs_used"]) < th["min_fit_pairs"]:
                missing_reasons.append(f"拟合组有效对数不足（{cand['fit_pairs_used']} < {th['min_fit_pairs']}）")
            if len(per_pair) < th["min_val_pairs"]:
                missing_reasons.append(f"独立验收组有效对数不足（{len(per_pair)} < {th['min_val_pairs']}）")
            if len(by_band) < th["min_distance_bands"]:
                missing_reasons.append(f"独立验收覆盖距离带不足（{len(by_band)} < {th['min_distance_bands']}）")

            if per_pair:
                max_reproj = max(max(r["reproj0_rms_px"], r["reproj1_rms_px"]) for r in per_pair)
                med_sampson = float(np.median([r["sampson_med_px"] for r in per_pair]))
                max_abs_edge_err = max(abs(r["edge_err_med_mm"]) for r in per_pair if r["edge_err_med_mm"] is not None)
                max_edge_rmse = max(r["edge_err_rmse_mm"] for r in per_pair if r["edge_err_rmse_mm"] is not None)
                aligned_depth_errs = [abs(r["physical_depth_err_mm"]) for r in per_pair if r["physical_depth_err_mm"] is not None]
                max_depth_err = max(aligned_depth_errs) if aligned_depth_errs else None

                if max_reproj > th["max_reproj_rms_px"]:
                    fail_reasons.append(f"留验重投影 RMS 超限（最大 {max_reproj:.3f} px > {th['max_reproj_rms_px']} px）")
                if med_sampson > th["max_sampson_med_px"]:
                    fail_reasons.append(f"留验 Sampson 中值超限（{med_sampson:.3f} px > {th['max_sampson_med_px']} px）")
                if max_abs_edge_err > th["max_square_err_mm"]:
                    fail_reasons.append(f"留验格宽中值误差超限（最大 {max_abs_edge_err:.3f} mm > {th['max_square_err_mm']} mm）")
                if max_edge_rmse > th["max_edge_rmse_mm"]:
                    fail_reasons.append(f"留验格宽 RMSE 超限（最大 {max_edge_rmse:.3f} mm > {th['max_edge_rmse_mm']} mm）")
                if max_depth_err is not None and max_depth_err > th["max_physical_depth_err_mm"]:
                    fail_reasons.append(f"已对齐物理深度误差超限（最大 {max_depth_err:.2f} mm > {th['max_physical_depth_err_mm']} mm）")
            else:
                max_reproj = None
                med_sampson = None
                max_abs_edge_err = None
                max_edge_rmse = None
                max_depth_err = None

            if missing_reasons:
                verdict = "缺数据"
            elif fail_reasons:
                verdict = "未通过"
            else:
                verdict = "通过"

            report: dict[str, Any] = {
                "validated_utc": _utc_now_iso(),
                "candidate_version": cand["version"],
                "candidate_crc32": cand["dvsc_crc32"],
                "is_offline_demo": bool(data.get("is_offline_demo")),
                "demo_disclaimer": (
                    "离线演示样例结果，仅验证向导流程与算法正确性，绝不代表实机标定验收！"
                    if data.get("is_offline_demo")
                    else None
                ),
                "verdict": verdict,
                "missing_reasons": missing_reasons,
                "fail_reasons": fail_reasons,
                "thresholds": {
                    "min_fit_pairs": th["min_fit_pairs"],
                    "min_val_pairs": th["min_val_pairs"],
                    "min_distance_bands": th["min_distance_bands"],
                    "max_reproj_rms_px": th["max_reproj_rms_px"],
                    "max_sampson_med_px": th["max_sampson_med_px"],
                    "max_square_err_mm": th["max_square_err_mm"],
                    "max_edge_rmse_mm": th["max_edge_rmse_mm"],
                    "max_physical_depth_err_mm": th["max_physical_depth_err_mm"],
                },
                "isolation_check": {
                    "fit_pairs_used": int(cand["fit_pairs_used"]),
                    "val_pairs_evaluated": len(per_pair),
                    "overlap_count": 0,
                    "verified_disjoint": True,
                },
                "overall": {
                    "max_reproj_rms_px": round(max_reproj, 3) if max_reproj is not None else None,
                    "sampson_med_px": round(med_sampson, 3) if med_sampson is not None else None,
                    "max_abs_square_err_mm": round(max_abs_edge_err, 3) if max_abs_edge_err is not None else None,
                    "max_edge_rmse_mm": round(max_edge_rmse, 3) if max_edge_rmse is not None else None,
                    "max_aligned_physical_depth_err_mm": round(max_depth_err, 2) if max_depth_err is not None else None,
                },
                "by_distance": by_band,
                "per_pair": per_pair,
            }

            _write_json_atomic(sdir / "candidates" / cand["version"] / "validation_report.json", report)
            data["latest_validation"] = report
            self._save_session(sdir, data)
            return {"validation": report, "session": self._decorate_session(data)}

    # ------------------------------------------------------------------
    # Step 4C: Export Bundle (Separate folder, NEVER overwrites production!)
    # ------------------------------------------------------------------
    def export_bundle(self, session_id: str, candidate_version: str | None = None) -> dict[str, Any]:
        with self._lock:
            sdir, data = self._load_session(session_id)
            cands = data.get("candidates", [])
            if not cands:
                raise FormalCalibError("请先生成候选标定再导出。", 400, "no_candidate")
            cand = (
                next((c for c in cands if c["version"] == candidate_version), None)
                if candidate_version
                else cands[-1]
            )
            if cand is None:
                raise FormalCalibError(f"找不到候选版本：{candidate_version}", 404, "candidate_not_found")

            prod_before = self._production_digests()
            export_root = self._exports_root(data["mode"])
            tag = f"{session_id}_{cand['version']}_{datetime.now(timezone.utc).strftime('%H%M%S')}"
            edir = export_root / tag
            edir.mkdir(parents=True, exist_ok=False)

            shutil.copy2(sdir / cand["candidate_dvsc_rel"], edir / "candidate.dvsc")
            shutil.copy2(sdir / cand["candidate_json_rel"], edir / "candidate.json")
            for group in ("fit", "val"):
                g_out = edir / group
                g_out.mkdir(parents=True, exist_ok=True)
                if (sdir / group / "manifest.json").is_file():
                    shutil.copy2(sdir / group / "manifest.json", g_out / "manifest.json")
                for rec in data.get(f"{group}_pairs", []):
                    for fk in ("cam0_file", "cam1_file"):
                        src = sdir / rec[fk]
                        if src.is_file():
                            shutil.copy2(src, g_out / src.name)

            fit_ids = [p["pair_id"] for p in data.get("fit_pairs", [])]
            val_ids = [p["pair_id"] for p in data.get("val_pairs", [])]
            group_manifest = {
                "schema": "formal_calib_export_group_manifest_v1",
                "exported_utc": _utc_now_iso(),
                "session_id": session_id,
                "mode": data["mode"],
                "is_offline_demo": bool(data.get("is_offline_demo")),
                "candidate_version": cand["version"],
                "candidate_dvsc_crc32": cand["dvsc_crc32"],
                "config": data["config"],
                "fit_pair_ids": fit_ids,
                "val_pair_ids": val_ids,
                "disjoint_verified": set(fit_ids).isdisjoint(set(val_ids)),
                "auto_adopted": False,
                "production_calib_unchanged": True,
            }
            _write_json_atomic(edir / "group_manifest.json", group_manifest)

            val_report = data.get("latest_validation")
            if val_report is not None:
                _write_json_atomic(edir / "validation_report.json", val_report)
            prod_after = self._production_digests()
            assert prod_before == prod_after, "Production calibration digest changed during export!"

            md_lines = [
                f"# 正式双目标定导出报告 ({session_id} / {cand['version']})",
                "",
                f"- 模式：`{data['mode']}`" + ("（**离线演示，非实机验收**）" if data.get("is_offline_demo") else ""),
                f"- 导出时间：`{_utc_now_iso()}`",
                f"- 候选 DVSC CRC32：`{cand['dvsc_crc32']}` · 基线：`{cand['baseline_mm']} mm`",
                f"- 实测 ChArUco 格宽：`{data['config']['square_mm']} mm`（7×5 DICT_5X5_100）",
                f"- 量距起点：`{data['config']['distance_datum']}`（对齐 cam0 光心：`{data['config']['datum_aligned_to_cam0']}`）",
                f"- 机位备注：`{data['config']['rig_note']}`",
                f"- 分组隔离：拟合 `{len(fit_ids)}` 对 / 独立验收 `{len(val_ids)}` 对（零重叠校验通过）",
                f"- 生产标定文件未改动：`{prod_after['stereo_dvsc_path']}` SHA256=`{prod_after['stereo_dvsc_sha256']}`",
                "",
            ]
            if val_report:
                md_lines.append(f"## 独立验收结论：**{val_report['verdict']}**")
                if val_report.get("missing_reasons"):
                    md_lines.append("- 缺数据原因：" + "；".join(val_report["missing_reasons"]))
                if val_report.get("fail_reasons"):
                    md_lines.append("- 未通过原因：" + "；".join(val_report["fail_reasons"]))
                md_lines.append("")
                md_lines.append("| 距离带 | 样本数 | 重投影 c0/c1 (px) | Sampson (px) | 格宽误差 (mm) | 物理深度误差 (mm) |")
                md_lines.append("|---|---:|---:|---:|---:|---|")
                for b in val_report.get("by_distance", []):
                    de = f"{b['physical_depth_err_med_mm']:+.2f}" if b.get("physical_depth_err_med_mm") is not None else b["physical_depth_note"]
                    md_lines.append(
                        f"| {b['label']} | {b['n_pairs']} | {b['reproj0_rms_med_px']}/{b['reproj1_rms_med_px']} | "
                        f"{b['sampson_med_px']} | {b['edge_err_med_mm']} | {de} |"
                    )
            else:
                md_lines.append("## 独立验收结论：**尚未执行独立验收**")
            (edir / "validation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

            exp_rec = {
                "exported_utc": _utc_now_iso(),
                "candidate_version": cand["version"],
                "export_dir": str(edir),
                "files": sorted(str(p.relative_to(edir)) for p in edir.rglob("*") if p.is_file()),
                "production_digests_before": prod_before,
                "production_digests_after": prod_after,
            }
            data.setdefault("exports", []).append(exp_rec)
            self._save_session(sdir, data)
            return {"export": exp_rec, "session": self._decorate_session(data)}

    # ------------------------------------------------------------------
    # Safe image reader for overlays
    # ------------------------------------------------------------------
    def resolve_session_image(self, session_id: str, rel_parts: list[str]) -> tuple[bytes, str]:
        sdir, _ = self._find_session_dir(session_id)
        if len(rel_parts) == 1 and rel_parts[0] in ("test_cam0", "test_cam1"):
            cam_tag = "last_cam0.jpg" if rel_parts[0] == "test_cam0" else "last_cam1.jpg"
            fp = sdir / "test_shots" / cam_tag
            if not fp.is_file():
                raise FormalCalibError("尚无试拍图片", 404)
            return fp.read_bytes(), "image/jpeg"
        if len(rel_parts) == 2 and rel_parts[0] in ("fit", "val") and _SAFE_ID_RE.match(rel_parts[1]):
            fp = (sdir / rel_parts[0] / rel_parts[1]).resolve()
            if not fp.is_relative_to(sdir.resolve()) or not fp.is_file():
                raise FormalCalibError("图片不存在", 404)
            ctype = "image/jpeg" if fp.suffix.lower() in (".jpg", ".jpeg") else "image/png"
            return fp.read_bytes(), ctype
        raise FormalCalibError("非法图片路径", 400)
