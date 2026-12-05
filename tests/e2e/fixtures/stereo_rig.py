"""Deterministic asymmetric sc530ai + gc2093 stereo rig & textured 3D head generator.

Pure numpy + PIL core (with optional cv2 acceleration if installed) so that all
fixture generation runs both in standalone /usr/bin/python3 and inside .venv.
Never imports src/dualvision/.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .canonical_assets_e2e import (
    CANONICAL_MM,
    EYE_L_POLY_IDX,
    EYE_R_POLY_IDX,
    FACE_OVAL_RING,
    LEFT_EYEBROW_IDX,
    LIPS_INNER_IDX,
    LIPS_OUTER_IDX,
    NOSTRIL_IDX,
    OBJ_TRIANGLES,
    RIGHT_EYEBROW_IDX,
    compute_model5,
)

# Exact 7x7 binary grids (5x5 payload + 1px black border) for cv2.aruco.DICT_5X5_100 IDs 0..16
_DICT_5X5_100_GRIDS: List[List[List[int]]] = [
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 0, 0], [0, 1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 1, 0, 1, 1, 1, 0], [0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 1, 1, 1, 1, 0], [0, 1, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 1, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 1, 0], [0, 0, 0, 1, 1, 1, 0], [0, 1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 1, 1, 0], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 0, 1, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 1, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0, 0], [0, 0, 0, 1, 0, 1, 0], [0, 1, 0, 1, 1, 0, 0], [0, 1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 1, 0], [0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1, 0], [0, 1, 1, 0, 0, 1, 0], [0, 1, 1, 1, 1, 1, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 0], [0, 0, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 1, 1, 0], [0, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 1, 1, 0], [0, 0, 1, 0, 0, 1, 0], [0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
]


def _rodrigues_from_euler(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Ry @ Rx @ Rz


def euler_from_R_oracle(R: np.ndarray) -> Tuple[float, float, float]:
    """Exact FacePose._euler(R) formula from facetracking/face_pose.py."""
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy < 1e-6:
        return (
            0.0,
            math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2]))),
            0.0,
        )
    return (
        math.degrees(math.atan2(-float(R[2, 0]), sy)),
        math.degrees(math.atan2(float(R[2, 1]), float(R[2, 2]))),
        math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))),
    )


def face_angles_oracle(R: np.ndarray, t_mm: np.ndarray) -> Dict[str, float]:
    """Exact FacePose._face_angles(R, t) formula -> {yaw, off, obl, bear} deg."""
    t = np.asarray(t_mm, dtype=np.float64).reshape(3)
    yaw, _, _ = euler_from_R_oracle(R)
    off = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
    n = float(np.linalg.norm(t))
    if n < 1e-6:
        return {"yaw": yaw, "off": off, "obl": 0.0, "bear": 0.0}
    cos_o = -(float(R[0, 2]) * t[0] + float(R[1, 2]) * t[1] + float(R[2, 2]) * t[2]) / n
    obl = math.degrees(math.acos(max(-1.0, min(1.0, cos_o))))
    bear = math.degrees(math.atan2(float(t[0]), float(t[2])))
    return {"yaw": yaw, "off": off, "obl": obl, "bear": bear}


@dataclass(frozen=True)
class RigSpec:
    """Default asymmetric sc530ai (2880x1616) + gc2093 (1920x1080) stereo rig."""

    cam0_name: str = "cam0_sc530ai"
    cam0_size: Tuple[int, int] = (2880, 1616)  # (W, H)
    K0: np.ndarray = field(
        default_factory=lambda: np.array(
            [[2200.0, 0.0, 1440.0], [0.0, 2200.0, 808.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    )
    D0: np.ndarray = field(default_factory=lambda: np.array([-0.04, 0.02, 0.0, 0.0, 0.0], dtype=np.float64))

    cam1_name: str = "cam1_gc2093"
    cam1_size: Tuple[int, int] = (1920, 1080)  # (W, H)
    K1: np.ndarray = field(
        default_factory=lambda: np.array(
            [[1550.0, 0.0, 960.0], [0.0, 1550.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
    )
    D1: np.ndarray = field(default_factory=lambda: np.array([0.03, -0.02, 0.0, 0.0, 0.0], dtype=np.float64))

    R_01: np.ndarray = field(default_factory=lambda: _rodrigues_from_euler(0.0, -4.0, 0.0))
    T_01_mm: np.ndarray = field(default_factory=lambda: np.array([-100.0, 1.5, 4.0], dtype=np.float64))

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T_01_mm))

    def cam_params(self, cam_idx: int) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray]:
        if cam_idx == 0:
            return self.cam0_size, self.K0, self.D0
        if cam_idx == 1:
            return self.cam1_size, self.K1, self.D1
        raise ValueError(f"Invalid cam_idx={cam_idx}")

    def transform_cam0_to_cam(self, pts_cam0_mm: np.ndarray, cam_idx: int) -> np.ndarray:
        p = np.asarray(pts_cam0_mm, dtype=np.float64).reshape(-1, 3)
        if cam_idx == 0:
            return p
        if cam_idx == 1:
            return (self.R_01 @ p.T).T + self.T_01_mm.reshape(1, 3)
        raise ValueError(f"Invalid cam_idx={cam_idx}")

    def project_points(
        self, pts_cam0_mm: np.ndarray, cam_idx: int = 0, apply_distortion: bool = True
    ) -> np.ndarray:
        """Project 3D points in cam0 coordinates (mm) into cam0 or cam1 pixels."""
        _, K, D = self.cam_params(cam_idx)
        p_cam = self.transform_cam0_to_cam(pts_cam0_mm, cam_idx)
        z = np.maximum(p_cam[:, 2], 1e-6)
        xn = p_cam[:, 0] / z
        yn = p_cam[:, 1] / z
        if apply_distortion:
            k1, k2, p1, p2, k3 = (float(D[i]) if i < len(D) else 0.0 for i in range(5))
            r2 = xn * xn + yn * yn
            r4 = r2 * r2
            r6 = r4 * r2
            rad = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        else:
            xd, yd = xn, yn
        u = K[0, 0] * xd + K[0, 2]
        v = K[1, 1] * yd + K[1, 2]
        return np.stack([u, v], axis=-1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cam0": {
                "name": self.cam0_name,
                "resolution": list(self.cam0_size),
                "K": self.K0.tolist(),
                "dist_coeffs": self.D0.tolist(),
            },
            "cam1": {
                "name": self.cam1_name,
                "resolution": list(self.cam1_size),
                "K": self.K1.tolist(),
                "dist_coeffs": self.D1.tolist(),
            },
            "R_01": self.R_01.tolist(),
            "T_01_mm": self.T_01_mm.tolist(),
            "baseline_mm": self.baseline_mm,
        }


def undistort_normalized_rays(
    u: np.ndarray, v: np.ndarray, K: np.ndarray, D: np.ndarray, iters: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """Invert Brown-Conrady distortion model via fixed-point iteration in pure numpy."""
    xd = (u - K[0, 2]) / K[0, 0]
    yd = (v - K[1, 2]) / K[1, 1]
    k1, k2, p1, p2, k3 = (float(D[i]) if i < len(D) else 0.0 for i in range(5))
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


def make_charuco_board_image(
    cols: int = 7,
    rows: int = 5,
    square_px: int = 120,
    marker_px: int = 89,
) -> np.ndarray:
    """Create crisp grayscale (H, W) uint8 7x5 ChArUco board matching OpenCV DICT_5X5_100."""
    board_w = cols * square_px
    board_h = rows * square_px
    board = np.full((board_h, board_w), 245, dtype=np.uint8)
    marker_id = 0
    pad = (square_px - marker_px) // 2
    for r in range(rows):
        y0 = r * square_px
        for c in range(cols):
            x0 = c * square_px
            if (r + c) % 2 == 0:
                board[y0 : y0 + square_px, x0 : x0 + square_px] = 15
            else:
                if marker_id < len(_DICT_5X5_100_GRIDS):
                    grid = _DICT_5X5_100_GRIDS[marker_id]
                    cell = marker_px / 7.0
                    for gy in range(7):
                        py0 = y0 + pad + int(round(gy * cell))
                        py1 = y0 + pad + int(round((gy + 1) * cell))
                        for gx in range(7):
                            px0 = x0 + pad + int(round(gx * cell))
                            px1 = x0 + pad + int(round((gx + 1) * cell))
                            val = 245 if grid[gy][gx] else 15
                            board[py0:py1, px0:px1] = val
                marker_id += 1
    return board


def render_charuco_view(
    rig: RigSpec,
    cam_idx: int,
    R_board_to_cam0: np.ndarray,
    t_board_in_cam0_mm: np.ndarray,
    square_mm: float = 35.0,
    marker_mm: float = 26.0,
    cols: int = 7,
    rows: int = 5,
    margin_mm: float = 20.0,
    board_tex: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render distorted ChArUco board view via ray-plane intersection + exact (K, D).

    Returns (bgr_uint8_img, corners_2d_cam_px (24, 2)).
    """
    (W, H), K, D = rig.cam_params(cam_idx)
    if board_tex is None:
        sq_px = 120
        mk_px = int(round(sq_px * (marker_mm / square_mm)))
        board_tex = make_charuco_board_image(cols=cols, rows=rows, square_px=sq_px, marker_px=mk_px)

    board_w_mm = cols * square_mm
    board_h_mm = rows * square_mm
    # 3D inner corners matching cv2.aruco.CharucoBoard: (i+1)*sq, (j+1)*sq, 0 for j in 0..rows-2, i in 0..cols-2
    corners_local = np.array(
        [[(i + 1) * square_mm, (j + 1) * square_mm, 0.0] for j in range(rows - 1) for i in range(cols - 1)],
        dtype=np.float64,
    )
    corners_cam0 = (R_board_to_cam0 @ corners_local.T).T + t_board_in_cam0_mm.reshape(1, 3)
    corners_2d = rig.project_points(corners_cam0, cam_idx=cam_idx, apply_distortion=True)

    # Outer paper quad for tight bounding box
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
    outer_px = rig.project_points(outer_cam0, cam_idx=cam_idx, apply_distortion=True)

    x_min = max(0, int(math.floor(outer_px[:, 0].min())) - 12)
    x_max = min(W, int(math.ceil(outer_px[:, 0].max())) + 12)
    y_min = max(0, int(math.floor(outer_px[:, 1].min())) - 12)
    y_max = min(H, int(math.ceil(outer_px[:, 1].max())) + 12)

    # Studio background gradient
    bg_y = np.linspace(110, 150, H, dtype=np.uint8)[:, None]
    img = np.broadcast_to(bg_y, (H, W)).copy()
    img = np.stack([img, img, img], axis=-1)

    if x_max <= x_min or y_max <= y_min:
        return img, corners_2d

    # Transform board plane into target camera coordinates
    if cam_idx == 0:
        R_bc = R_board_to_cam0
        t_bc = t_board_in_cam0_mm.reshape(3)
    else:
        R_bc = rig.R_01 @ R_board_to_cam0
        t_bc = rig.R_01 @ t_board_in_cam0_mm.reshape(3) + rig.T_01_mm.reshape(3)

    # Plane equation in target camera: n · P = d
    n_cam = R_bc[:, 2]
    d_plane = float(np.dot(n_cam, t_bc))
    u_axis = R_bc[:, 0]
    v_axis = R_bc[:, 1]

    us = np.arange(x_min, x_max, dtype=np.float64)
    vs = np.arange(y_min, y_max, dtype=np.float64)
    ug, vg = np.meshgrid(us, vs)
    xr, yr = undistort_normalized_rays(ug, vg, K, D)
    denom = n_cam[0] * xr + n_cam[1] * yr + n_cam[2]
    valid_ray = np.abs(denom) > 1e-6
    z_hit = np.where(valid_ray, d_plane / np.where(valid_ray, denom, 1.0), -1.0)
    P_x = xr * z_hit - t_bc[0]
    P_y = yr * z_hit - t_bc[1]
    P_z = z_hit - t_bc[2]

    bx = u_axis[0] * P_x + u_axis[1] * P_y + u_axis[2] * P_z
    by = v_axis[0] * P_x + v_axis[1] * P_y + v_axis[2] * P_z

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

    tex_h, tex_w = board_tex.shape
    patch = img[y_min:y_max, x_min:x_max]
    patch[in_paper] = [245, 245, 245]

    tx = np.clip((bx[in_board] / board_w_mm) * (tex_w - 1), 0, tex_w - 1.001)
    ty = np.clip((by[in_board] / board_h_mm) * (tex_h - 1), 0, tex_h - 1.001)
    x0_i = np.floor(tx).astype(np.int32)
    y0_i = np.floor(ty).astype(np.int32)
    fx = tx - x0_i
    fy = ty - y0_i
    val = (
        board_tex[y0_i, x0_i] * (1.0 - fx) * (1.0 - fy)
        + board_tex[y0_i, x0_i + 1] * fx * (1.0 - fy)
        + board_tex[y0_i + 1, x0_i] * (1.0 - fx) * fy
        + board_tex[y0_i + 1, x0_i + 1] * fx * fy
    )
    v_u8 = np.clip(np.round(val), 0, 255).astype(np.uint8)
    patch[in_board] = np.stack([v_u8, v_u8, v_u8], axis=-1)
    return img, corners_2d


def generate_calibration_sequence(
    public_dir: Path,
    private_gt_path: Optional[Path] = None,
    rig: Optional[RigSpec] = None,
    count: int = 14,
    seed: int = 42,
    square_mm: float = 35.0,
    marker_mm: float = 26.0,
    cols: int = 7,
    rows: int = 5,
    sync_delta_ms: float = 2.5,
) -> Dict[str, Any]:
    """Generate asymmetric multi-pose ChArUco stereo calibration sequence."""
    if rig is None:
        rig = RigSpec()
    public_dir = Path(public_dir)
    public_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    board_tex = make_charuco_board_image(cols=cols, rows=rows, square_px=120, marker_px=89)
    board_w_mm = cols * square_mm
    board_h_mm = rows * square_mm

    corners_3d_local = np.array(
        [[(i + 1) * square_mm, (j + 1) * square_mm, 0.0] for j in range(rows - 1) for i in range(cols - 1)],
        dtype=np.float64,
    )

    pairs_manifest: List[Dict[str, Any]] = []
    gt_frames: List[Dict[str, Any]] = []

    for idx in range(count):
        # Spread poses across FOV, depth, and tilt angles so K0, K1, R, T are well-conditioned
        ang_y = float(rng.uniform(-24.0, 24.0))
        ang_x = float(rng.uniform(-18.0, 18.0))
        ang_z = float(rng.uniform(-14.0, 14.0))
        R_bc = _rodrigues_from_euler(ang_x, ang_y, ang_z)
        cx_mm = float(rng.uniform(-90.0, 40.0))
        cy_mm = float(rng.uniform(-65.0, 65.0))
        cz_mm = float(rng.uniform(440.0, 680.0))
        board_center_local = np.array([board_w_mm * 0.5, board_h_mm * 0.5, 0.0], dtype=np.float64)
        t_bc = np.array([cx_mm, cy_mm, cz_mm], dtype=np.float64) - R_bc @ board_center_local

        img0_bgr, c0 = render_charuco_view(
            rig, 0, R_bc, t_bc, square_mm=square_mm, marker_mm=marker_mm, cols=cols, rows=rows, board_tex=board_tex
        )
        img1_bgr, c1 = render_charuco_view(
            rig, 1, R_bc, t_bc, square_mm=square_mm, marker_mm=marker_mm, cols=cols, rows=rows, board_tex=board_tex
        )

        f0 = f"cam0_calib_{idx:04d}.png"
        f1 = f"cam1_calib_{idx:04d}.png"
        Image.fromarray(img0_bgr[:, :, ::-1]).save(public_dir / f0)
        Image.fromarray(img1_bgr[:, :, ::-1]).save(public_dir / f1)

        ts0 = 1000.0 + idx * 33.333
        ts1 = ts0 + (sync_delta_ms if idx % 2 == 0 else -sync_delta_ms)
        pairs_manifest.append(
            {
                "pair_id": idx,
                "cam0_path": f0,
                "cam1_path": f1,
                "cam0_timestamp_ms": round(ts0, 3),
                "cam1_timestamp_ms": round(ts1, 3),
                "sync_delta_ms": round(abs(ts0 - ts1), 3),
            }
        )
        gt_frames.append(
            {
                "pair_id": idx,
                "R_board_to_cam0": R_bc.tolist(),
                "t_board_in_cam0_mm": t_bc.tolist(),
                "corners_3d_cam0_mm": ((R_bc @ corners_3d_local.T).T + t_bc.reshape(1, 3)).tolist(),
                "corners_2d_cam0_px": c0.tolist(),
                "corners_2d_cam1_px": c1.tolist(),
            }
        )

    manifest = {
        "schema": "dualvision_calib_fixture_v1",
        "board": {
            "type": "charuco",
            "cols": cols,
            "rows": rows,
            "square_mm": square_mm,
            "marker_mm": marker_mm,
            "dictionary": "DICT_5X5_100",
        },
        "sensors": {
            "cam0": {"sensor_id": rig.cam0_name, "width": rig.cam0_size[0], "height": rig.cam0_size[1]},
            "cam1": {"sensor_id": rig.cam1_name, "width": rig.cam1_size[0], "height": rig.cam1_size[1]},
        },
        "pairs": pairs_manifest,
    }
    (public_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    gt_payload = {
        "rig": rig.to_dict(),
        "board": manifest["board"],
        "frames": gt_frames,
    }
    if private_gt_path is not None:
        private_gt_path = Path(private_gt_path)
        private_gt_path.parent.mkdir(parents=True, exist_ok=True)
        private_gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


@dataclass(frozen=True)
class HeadScenarioSpec:
    name: str
    eye_span_mm: float = 86.6
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    t_cam0_mm: Tuple[float, float, float] = (-20.0, 0.0, 480.0)
    chin_offset_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    cam1_cheek_occlusion: bool = False
    sync_delta_ms: float = 3.0
    seed: int = 101


def build_personalized_canonical_mm(spec: HeadScenarioSpec) -> np.ndarray:
    """Create ground-truth personalized 468-pt mesh in exact canonical head frame."""
    scale = float(spec.eye_span_mm) / 86.600
    pts = CANONICAL_MM.astype(np.float64) * scale
    if any(abs(v) > 1e-6 for v in spec.chin_offset_mm):
        # Smoothly apply localized jaw/chin offset weighted by -Y below nose
        w = np.clip((-pts[:, 1]) / (80.6 * scale), 0.0, 1.0) ** 1.5
        pts = pts + w[:, None] * np.asarray(spec.chin_offset_mm, dtype=np.float64)[None, :]
    # Ensure exact origin at vertex 1
    pts = pts - pts[1:2, :]
    return pts.astype(np.float32)


def _studio_background(W: int, H: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    vig = 1.0 - 0.18 * (xx * xx + (yy - 0.45) ** 2)
    base_r = np.clip(185.0 * vig - 22.0 * yy, 60, 235)
    base_g = np.clip(192.0 * vig - 20.0 * yy, 60, 235)
    base_b = np.clip(204.0 * vig - 18.0 * yy, 65, 240)
    rgb = np.stack([base_r, base_g, base_b], axis=-1)
    # Subtle deterministic texture so SGBM / background is non-flat
    noise = rng.normal(0.0, 2.5, size=(H // 4, W // 4, 1)).astype(np.float32)
    noise_full = np.repeat(np.repeat(noise, 4, axis=0), 4, axis=1)[:H, :W, :]
    rgb = np.clip(rgb + noise_full, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def render_head_view(
    rig: RigSpec,
    cam_idx: int,
    pts_cam0_mm: np.ndarray,
    R_head: np.ndarray,
    t_head_mm: np.ndarray,
    scale: float,
    seed: int = 101,
    cheek_occlusion: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render textured 3D human head onto cam0 or cam1 image; returns (bgr_uint8, pts_2d_px)."""
    (W, H), _, _ = rig.cam_params(cam_idx)
    pts_cam = rig.transform_cam0_to_cam(pts_cam0_mm, cam_idx)
    pts_2d = rig.project_points(pts_cam0_mm, cam_idx=cam_idx, apply_distortion=True)

    img = _studio_background(W, H, seed=seed + cam_idx * 77)
    draw = ImageDraw.Draw(img, "RGB")

    # 1. Neck & shoulders silhouette behind head
    neck_local = np.array(
        [
            [-48.0 * scale, -70.0 * scale, -75.0 * scale],
            [48.0 * scale, -70.0 * scale, -75.0 * scale],
            [62.0 * scale, -185.0 * scale, -85.0 * scale],
            [-62.0 * scale, -185.0 * scale, -85.0 * scale],
        ],
        dtype=np.float64,
    )
    neck_cam0 = (R_head @ neck_local.T).T + t_head_mm.reshape(1, 3)
    neck_2d = rig.project_points(neck_cam0, cam_idx=cam_idx, apply_distortion=True)
    draw.polygon([tuple(p) for p in neck_2d], fill=(182, 134, 108))

    # 2. Cranium & hair volume (ellipse behind canonical face oval)
    cranium_ring_local = []
    for a in np.linspace(0, 2 * math.pi, 32, endpoint=False):
        rx = 84.0 * scale * math.cos(a)
        ry = (108.0 * math.sin(a) + 12.0) * scale
        rz = -75.0 * scale
        cranium_ring_local.append([rx, ry, rz])
    cranium_cam0 = (R_head @ np.asarray(cranium_ring_local).T).T + t_head_mm.reshape(1, 3)
    cranium_2d = rig.project_points(cranium_cam0, cam_idx=cam_idx, apply_distortion=True)
    draw.polygon([tuple(p) for p in cranium_2d], fill=(38, 30, 26))

    # Upper forehead skin extension above vertex 10
    fh_local = np.array(
        [
            [-58.0 * scale, 52.0 * scale, -52.0 * scale],
            [-40.0 * scale, 104.0 * scale, -44.0 * scale],
            [0.0, 114.0 * scale, -40.0 * scale],
            [40.0 * scale, 104.0 * scale, -44.0 * scale],
            [58.0 * scale, 52.0 * scale, -52.0 * scale],
            [0.0, 45.0 * scale, -12.0 * scale],
        ],
        dtype=np.float64,
    )
    fh_cam0 = (R_head @ fh_local.T).T + t_head_mm.reshape(1, 3)
    fh_2d = rig.project_points(fh_cam0, cam_idx=cam_idx, apply_distortion=True)
    draw.polygon([tuple(p) for p in fh_2d], fill=(208, 160, 132))

    # 3. Painter's z-sorted 898 OBJ triangles with Lambertian shading
    tris = OBJ_TRIANGLES
    v0 = pts_cam[tris[:, 0]]
    v1 = pts_cam[tris[:, 1]]
    v2 = pts_cam[tris[:, 2]]
    centroids_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-8
    fn_unit = fn / fn_norm
    # Make sure outward normal points toward camera (-Z) for lighting
    view_dir = -((v0 + v1 + v2) / 3.0)
    view_dir = view_dir / (np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-8)
    flip = np.sum(fn_unit * view_dir, axis=1, keepdims=True) < 0
    fn_unit = np.where(flip, -fn_unit, fn_unit)

    light_dir = np.array([-0.22, -0.30, -0.93], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.clip(np.sum(fn_unit * light_dir[None, :], axis=1), 0.18, 1.0)

    order = np.argsort(-centroids_z)  # back to front
    base_skin = np.array([224.0, 174.0, 144.0])
    for ti in order:
        ia, ib, ic = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        shade = 0.50 + 0.50 * float(lambert[ti])
        col = tuple(int(max(0, min(255, round(base_skin[c] * shade)))) for c in range(3))
        poly = [
            (float(pts_2d[ia, 0]), float(pts_2d[ia, 1])),
            (float(pts_2d[ib, 0]), float(pts_2d[ib, 1])),
            (float(pts_2d[ic, 0]), float(pts_2d[ic, 1])),
        ]
        draw.polygon(poly, fill=col)

    # 4. Facial feature overlays (eyebrows, sclera/iris/pupil, lips, nostrils)
    def _poly_pts(idxs: Sequence[int]) -> List[Tuple[float, float]]:
        return [(float(pts_2d[i, 0]), float(pts_2d[i, 1])) for i in idxs]

    draw.polygon(_poly_pts(RIGHT_EYEBROW_IDX), fill=(42, 30, 24))
    draw.polygon(_poly_pts(LEFT_EYEBROW_IDX), fill=(42, 30, 24))

    for eye_poly, eye_inner in ((EYE_R_POLY_IDX, (33, 133, 159, 145)), (EYE_L_POLY_IDX, (362, 263, 386, 374))):
        ep = _poly_pts(eye_poly)
        draw.polygon(ep, fill=(242, 240, 238), outline=(70, 50, 42))
        ex = float(np.mean([pts_2d[i, 0] for i in eye_inner]))
        ey = float(np.mean([pts_2d[i, 1] for i in eye_inner]))
        w_eye = max(3.0, abs(float(pts_2d[eye_inner[1], 0] - pts_2d[eye_inner[0], 0])) * 0.24)
        draw.ellipse((ex - w_eye, ey - w_eye, ex + w_eye, ey + w_eye), fill=(52, 38, 28))
        pr = w_eye * 0.48
        draw.ellipse((ex - pr, ey - pr, ex + pr, ey + pr), fill=(12, 10, 10))

    draw.polygon(_poly_pts(LIPS_OUTER_IDX), fill=(176, 86, 86))
    draw.polygon(_poly_pts(LIPS_INNER_IDX), fill=(72, 28, 30))

    # Nostrils
    for ni in (98, 327):
        nx, ny = float(pts_2d[ni, 0]), float(pts_2d[ni, 1])
        r_n = max(2.5, 4.5 * (W / 1920.0))
        draw.ellipse((nx - r_n, ny - r_n * 0.7, nx + r_n, ny + r_n * 0.7), fill=(68, 42, 36))

    # Optional partial cheek occlusion in cam1
    if cheek_occlusion and cam_idx == 1:
        cx_occ = float(pts_2d[454, 0])
        cy_occ = float(pts_2d[454, 1])
        mx_occ = float(pts_2d[291, 0])
        draw.rectangle(
            (min(cx_occ, mx_occ) - 10, cy_occ - 80, max(cx_occ, mx_occ) + 90, cy_occ + 140),
            fill=(45, 52, 60),
        )

    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    rgb_arr = np.asarray(img, dtype=np.uint8)
    bgr_arr = rgb_arr[:, :, ::-1].copy()
    return bgr_arr, pts_2d


def generate_head_sequence(
    public_dir: Path,
    private_gt_path: Optional[Path] = None,
    spec: Optional[HeadScenarioSpec] = None,
    rig: Optional[RigSpec] = None,
    count: int = 3,
) -> Dict[str, Any]:
    """Generate deterministic dual-view textured 3D head stereo sequence."""
    if rig is None:
        rig = RigSpec()
    if spec is None:
        spec = HeadScenarioSpec(name="generic_86mm")
    public_dir = Path(public_dir)
    public_dir.mkdir(parents=True, exist_ok=True)

    canonical_gt = build_personalized_canonical_mm(spec)
    scale = float(spec.eye_span_mm) / 86.600
    R_canon_euler = _rodrigues_from_euler(spec.pitch_deg, spec.yaw_deg, spec.roll_deg)
    R_head = np.diag([1.0, -1.0, -1.0]) @ R_canon_euler
    t_head = np.asarray(spec.t_cam0_mm, dtype=np.float64)
    pts_cam0 = (R_head @ canonical_gt.astype(np.float64).T).T + t_head.reshape(1, 3)

    pairs_manifest: List[Dict[str, Any]] = []
    gt_frames: List[Dict[str, Any]] = []
    for idx in range(count):
        img0_bgr, pts0_2d = render_head_view(
            rig, 0, pts_cam0, R_head, t_head, scale=scale, seed=spec.seed + idx, cheek_occlusion=False
        )
        img1_bgr, pts1_2d = render_head_view(
            rig,
            1,
            pts_cam0,
            R_head,
            t_head,
            scale=scale,
            seed=spec.seed + idx,
            cheek_occlusion=spec.cam1_cheek_occlusion,
        )
        f0 = f"cam0_head_{idx:04d}.png"
        f1 = f"cam1_head_{idx:04d}.png"
        Image.fromarray(img0_bgr[:, :, ::-1]).save(public_dir / f0)
        Image.fromarray(img1_bgr[:, :, ::-1]).save(public_dir / f1)

        ts0 = 2000.0 + idx * 33.333
        ts1 = ts0 + spec.sync_delta_ms
        pairs_manifest.append(
            {
                "pair_id": idx,
                "cam0_path": f0,
                "cam1_path": f1,
                "cam0_timestamp_ms": round(ts0, 3),
                "cam1_timestamp_ms": round(ts1, 3),
                "sync_delta_ms": round(abs(ts0 - ts1), 3),
            }
        )
        gt_frames.append(
            {
                "pair_id": idx,
                "pts_2d_cam0_px": pts0_2d.tolist(),
                "pts_2d_cam1_px": pts1_2d.tolist(),
            }
        )

    manifest = {
        "schema": "dualvision_head_fixture_v1",
        "scenario": spec.name,
        "sensors": {
            "cam0": {"sensor_id": rig.cam0_name, "width": rig.cam0_size[0], "height": rig.cam0_size[1]},
            "cam1": {"sensor_id": rig.cam1_name, "width": rig.cam1_size[0], "height": rig.cam1_size[1]},
        },
        "pairs": pairs_manifest,
    }
    (public_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    angles = face_angles_oracle(R_head, t_head)
    euler = euler_from_R_oracle(R_head)
    gt_payload = {
        "scenario": spec.name,
        "rig": rig.to_dict(),
        "eye_span_mm_gt": float(np.linalg.norm(canonical_gt[33] - canonical_gt[263])),
        "canonical_mm_gt": canonical_gt.tolist(),
        "vertices_cam0_mm_gt": pts_cam0.tolist(),
        "R_gt": R_head.tolist(),
        "t_mm_gt": t_head.tolist(),
        "euler_deg_gt": list(euler),
        "angles_deg_gt": angles,
        "model5_gt": compute_model5(canonical_gt).tolist(),
        "cam1_cheek_occlusion": spec.cam1_cheek_occlusion,
        "frames": gt_frames,
    }
    if private_gt_path is not None:
        private_gt_path = Path(private_gt_path)
        private_gt_path.parent.mkdir(parents=True, exist_ok=True)
        private_gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return gt_payload


def write_simulated_observations(path: Path, fixture_dir: Path, truth: Dict[str, Any], seed: int = 4) -> Path:
    """Write only simulated native 2D sensor readings, with independent pixel noise."""
    manifest = json.loads((fixture_dir / "manifest.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    keys = ("cam0", "cam1")
    sizes = [[manifest["sensors"][k]["width"], manifest["sensors"][k]["height"]] for k in keys]
    records = []
    for event, expected in zip(manifest["pairs"], truth["frames"], strict=True):
        record = {"pair_id": event["pair_id"], "timestamps_ms": [event[f"{k}_timestamp_ms"] for k in keys]}
        for key in keys:
            ideal = np.asarray(expected[f"pts_2d_{key}_px"], dtype=np.float64)
            measured = ideal + rng.normal(0.0, 0.18, ideal.shape)
            record[key] = {"points_px": measured.tolist(), "confidence": np.ones(468).tolist()}
        records.append(record)
    observations = {"schema": "dualvision_landmark_observations_v1", "resolutions": sizes, "pairs": records}
    path.write_text(json.dumps(observations), encoding="utf-8")
    return path


def _pack_mipi_raw10(bayer_10bit: np.ndarray) -> bytes:
    """Pack (H, W) uint16 10-bit values (W % 4 == 0) into MIPI CSI-2 RAW10 bytes (H*W*10/8)."""
    H, W = bayer_10bit.shape
    if W % 4 != 0:
        raise ValueError(f"Width must be divisible by 4 for RAW10 packing, got {W}")
    vals = np.clip(bayer_10bit, 0, 1023).astype(np.uint16).reshape(H, W // 4, 4)
    out = np.empty((H, W // 4, 5), dtype=np.uint8)
    out[:, :, 0] = (vals[:, :, 0] >> 2) & 0xFF
    out[:, :, 1] = (vals[:, :, 1] >> 2) & 0xFF
    out[:, :, 2] = (vals[:, :, 2] >> 2) & 0xFF
    out[:, :, 3] = (vals[:, :, 3] >> 2) & 0xFF
    out[:, :, 4] = (
        (vals[:, :, 0] & 0x03)
        | ((vals[:, :, 1] & 0x03) << 2)
        | ((vals[:, :, 2] & 0x03) << 4)
        | ((vals[:, :, 3] & 0x03) << 6)
    ).astype(np.uint8)
    return out.tobytes()


def encode_raw_bayer_pair(
    cam0_bgr_upright: np.ndarray,
    cam1_bgr_upright: np.ndarray,
) -> Dict[str, Any]:
    """Encode upright BGR frames into RV1126B sensor-native BG10 (hflip=1,vflip=1) & RG10 (upright).

    Returns dict with raw10_bytes (exact W*H*10//8 bytes) and sensor orientation metadata.
    """
    # sc530ai: hflip=1, vflip=1 -> raw sensor buffer is 180-deg rotated relative to upright image
    sc_sensor_bgr = cam0_bgr_upright[::-1, ::-1, :]
    h0, w0, _ = sc_sensor_bgr.shape
    sc_10 = (sc_sensor_bgr.astype(np.uint16) << 2)
    bayer0 = np.zeros((h0, w0), dtype=np.uint16)
    # BGGR Bayer: (0,0)=B, (0,1)=G, (1,0)=G, (1,1)=R
    bayer0[0::2, 0::2] = sc_10[0::2, 0::2, 0]
    bayer0[0::2, 1::2] = sc_10[0::2, 1::2, 1]
    bayer0[1::2, 0::2] = sc_10[1::2, 0::2, 1]
    bayer0[1::2, 1::2] = sc_10[1::2, 1::2, 2]

    # gc2093: hflip=0, vflip=0 -> upright RGGB Bayer
    gc_10 = (cam1_bgr_upright.astype(np.uint16) << 2)
    h1, w1, _ = cam1_bgr_upright.shape
    bayer1 = np.zeros((h1, w1), dtype=np.uint16)
    # RGGB Bayer: (0,0)=R, (0,1)=G, (1,0)=G, (1,1)=B
    bayer1[0::2, 0::2] = gc_10[0::2, 0::2, 2]
    bayer1[0::2, 1::2] = gc_10[0::2, 1::2, 1]
    bayer1[1::2, 0::2] = gc_10[1::2, 0::2, 1]
    bayer1[1::2, 1::2] = gc_10[1::2, 1::2, 0]

    return {
        "cam0_bg10_bytes": _pack_mipi_raw10(bayer0),
        "cam0_shape": (h0, w0),
        "cam0_format": "BG10",
        "cam0_hflip": 1,
        "cam0_vflip": 1,
        "cam1_rg10_bytes": _pack_mipi_raw10(bayer1),
        "cam1_shape": (h1, w1),
        "cam1_format": "RG10",
        "cam1_hflip": 0,
        "cam1_vflip": 0,
    }
