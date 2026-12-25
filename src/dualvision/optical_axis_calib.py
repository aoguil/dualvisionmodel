"""Real NIR Optical Axis Calibration (v1) — Pure Geometry, QC, Fitting & Validation.

Hard safety & scope invariants:
1. Static optical axis calibration ONLY — NOT stereo calibration and NOT #4 eye-zone safety certification.
2. Pure offline / host computation: never touches hardware, UART, motors, light emitters, or board configs.
3. Never accepts browser preview JPEGs or mismatched camera/resolution frames.
4. Never mixes independent validation stations into the 3D axis fit.
5. Never emits a formal PASS when target offset is unknown / temporary preset is used, or when no error
   threshold is configured (reports numeric errors only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .calibration import CameraIntrinsics, StereoCalibration, load_calibration

ARUCO_DICT_MAP: dict[str, int] = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}

DEFAULT_PLACEMENT_HINTS_MM: tuple[float, ...] = (500.0, 700.0, 900.0)


@dataclass
class TargetBoardConfig:
    """ChArUco optical-axis target board configuration.

    plane_offset_mm convention:
        Signed distance (mm) from the ChArUco pattern plane to the actual NIR receiver plane
        along the board normal pointing TOWARD the camera (+n_toward_cam).
        Example: a matte paper sheet mounted 0.5 mm in front of a screen glass -> +0.5 mm.
        For a formal rigid board, 0.0 is valid ONLY when coplanar_verified=True.
    """

    preset_id: str = "screen_matte_paper"
    display_name: str = "屏幕 + 中央哑光纸（临时粗测靶）"
    dictionary: str = "DICT_5X5_100"
    squares_x: int = 9
    squares_y: int = 6
    square_mm: float = 25.0
    marker_mm: float = 18.75
    # Normalized receiver zone [x0, y0, x1, y1] in board coordinates [0, 1] x [0, 1]
    receiver_zone_norm: tuple[float, float, float, float] = (0.24, 0.24, 0.76, 0.76)
    plane_offset_mm: float | None = None
    plane_offset_known: bool = False
    coplanar_verified: bool = False
    is_temporary: bool = True
    notes: str = "MacBook 屏幕显示 ChArUco + 中央贴哑光纸，四角露出完整标记；偏移未知时仅作粗测。"

    @property
    def formal_pass_allowed(self) -> bool:
        if self.is_temporary:
            return False
        if not self.plane_offset_known or self.plane_offset_mm is None:
            return False
        if abs(float(self.plane_offset_mm)) < 1e-9 and not self.coplanar_verified:
            return False
        return True

    @property
    def effective_offset_mm(self) -> float:
        return 0.0 if self.plane_offset_mm is None else float(self.plane_offset_mm)

    def validate(self) -> None:
        if self.dictionary not in ARUCO_DICT_MAP:
            raise ValueError(f"Unsupported ArUco dictionary: {self.dictionary}")
        if self.squares_x < 4 or self.squares_y < 4:
            raise ValueError("Board must have at least 4x4 squares")
        if self.square_mm <= 0.0 or self.marker_mm <= 0.0 or self.marker_mm >= self.square_mm:
            raise ValueError("Invalid square_mm / marker_mm dimensions")
        x0, y0, x1, y1 = self.receiver_zone_norm
        if not (0.05 <= x0 < x1 <= 0.95 and 0.05 <= y0 < y1 <= 0.95):
            raise ValueError("receiver_zone_norm must satisfy 0.05 <= x0 < x1 <= 0.95 and 0.05 <= y0 < y1 <= 0.95")
        if self.plane_offset_mm is not None and not math.isfinite(float(self.plane_offset_mm)):
            raise ValueError("plane_offset_mm must be finite")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["receiver_zone_norm"] = list(self.receiver_zone_norm)
        d["formal_pass_allowed"] = self.formal_pass_allowed
        d["effective_offset_mm"] = self.effective_offset_mm
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TargetBoardConfig":
        preset_id = str(raw.get("preset_id") or "screen_matte_paper")
        base = get_target_preset(preset_id)
        rz = raw.get("receiver_zone_norm", base.receiver_zone_norm)
        if not isinstance(rz, (list, tuple)) or len(rz) != 4:
            raise ValueError("receiver_zone_norm must be a 4-element list [x0, y0, x1, y1]")
        po = raw.get("plane_offset_mm", base.plane_offset_mm)
        po_val = None if (po is None or po == "") else float(po)
        cfg = cls(
            preset_id=preset_id,
            display_name=str(raw.get("display_name") or base.display_name),
            dictionary=str(raw.get("dictionary") or base.dictionary),
            squares_x=int(raw.get("squares_x", base.squares_x)),
            squares_y=int(raw.get("squares_y", base.squares_y)),
            square_mm=float(raw.get("square_mm", base.square_mm)),
            marker_mm=float(raw.get("marker_mm", base.marker_mm)),
            receiver_zone_norm=(float(rz[0]), float(rz[1]), float(rz[2]), float(rz[3])),
            plane_offset_mm=po_val,
            plane_offset_known=bool(raw.get("plane_offset_known", base.plane_offset_known)),
            coplanar_verified=bool(raw.get("coplanar_verified", base.coplanar_verified)),
            is_temporary=bool(raw.get("is_temporary", base.is_temporary)),
            notes=str(raw.get("notes", base.notes)),
        )
        cfg.validate()
        return cfg


def get_target_preset(preset_id: str) -> TargetBoardConfig:
    if preset_id == "formal_rigid_board":
        return TargetBoardConfig(
            preset_id="formal_rigid_board",
            display_name="正式硬板（四周标记 + 中央留白）",
            dictionary="DICT_5X5_100",
            squares_x=7,
            squares_y=5,
            square_mm=40.0,
            marker_mm=30.0,
            receiver_zone_norm=(0.18, 0.22, 0.82, 0.78),
            plane_offset_mm=0.0,
            plane_offset_known=True,
            coplanar_verified=True,
            is_temporary=False,
            notes="正式硬质靶板（默认 7×5），四周保留完整 ChArUco 标记，中央为哑光留白接光区；两面共面核实后偏移可填 0。",
        )
    return TargetBoardConfig(
        preset_id="screen_matte_paper",
        display_name="屏幕 + 中央哑光纸（临时粗测靶）",
        dictionary="DICT_5X5_100",
        squares_x=7,
        squares_y=5,
        square_mm=40.0,
        marker_mm=30.0,
        receiver_zone_norm=(0.18, 0.22, 0.82, 0.78),
        plane_offset_mm=None,
        plane_offset_known=False,
        coplanar_verified=False,
        is_temporary=True,
        notes="屏幕显示 7×5 ChArUco、中央贴哑光纸、四周露出完整标记；偏移未知时标记为粗测，不可出正式通过。",
    )


def list_target_presets() -> list[dict[str, Any]]:
    return [
        get_target_preset("screen_matte_paper").to_dict(),
        get_target_preset("formal_rigid_board").to_dict(),
    ]


@dataclass
class FrameMetadata:
    """Traceable observation metadata for an off/on image frame."""

    camera_id: str  # "cam0" or "cam1"
    width: int
    height: int
    frame_seq: int | None = None
    timestamp_us: int | None = None
    flip_180: int = 0
    crop_rect: tuple[int, int, int, int] | None = None  # (x, y, w, h) or None for full frame
    calib_id: str | None = None
    exposure: float | None = None
    gain: float | None = None
    source_kind: str = "imported_image"  # "raw_snapshot" | "imported_image" | "synthetic" | "preview_jpeg"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["crop_rect"] = list(self.crop_rect) if self.crop_rect is not None else None
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FrameMetadata":
        cr = raw.get("crop_rect")
        crop_tuple = None
        if isinstance(cr, (list, tuple)) and len(cr) == 4:
            crop_tuple = (int(cr[0]), int(cr[1]), int(cr[2]), int(cr[3]))
        return cls(
            camera_id=str(raw.get("camera_id") or ""),
            width=int(raw.get("width") or 0),
            height=int(raw.get("height") or 0),
            frame_seq=None if raw.get("frame_seq") is None else int(raw["frame_seq"]),
            timestamp_us=None if raw.get("timestamp_us") is None else int(raw["timestamp_us"]),
            flip_180=int(raw.get("flip_180") or 0),
            crop_rect=crop_tuple,
            calib_id=None if not raw.get("calib_id") else str(raw["calib_id"]),
            exposure=None if raw.get("exposure") is None else float(raw["exposure"]),
            gain=None if raw.get("gain") is None else float(raw["gain"]),
            source_kind=str(raw.get("source_kind") or "imported_image"),
        )


@dataclass
class QualityConfig:
    """Configurable QC thresholds for ChArUco pose and NIR spot extraction."""

    min_markers: int = 4
    min_charuco_corners: int = 8
    min_corner_quadrants: int = 4  # Require all 4 outer corner regions by default
    max_board_reproj_px: float = 2.0
    max_off_on_corner_shift_px: float = 1.2
    max_off_on_median_shift_px: float = 0.6
    min_spot_peak_diff: float = 10.0
    min_spot_snr: float = 5.0
    min_spot_area_px: int = 12
    max_spot_area_px: int = 250000
    sat_pixel_level: int = 254
    max_sat_pixels: int = 25
    max_sat_fraction: float = 0.15
    boundary_margin_px: float = 4.0
    min_fit_stations: int = 3
    min_fit_depth_span_mm: float = 150.0


def build_charuco_board(cfg: TargetBoardConfig) -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.CharucoDetector]:
    cfg.validate()
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[cfg.dictionary])
    board = cv2.aruco.CharucoBoard(
        (cfg.squares_x, cfg.squares_y),
        float(cfg.square_mm),
        float(cfg.marker_mm),
        aruco_dict,
    )
    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det_params.minMarkerPerimeterRate = 0.015
    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = True
    detector = cv2.aruco.CharucoDetector(board, charuco_params, det_params)
    return board, detector


def calibration_fingerprint(calib_path: Path | None, calib: StereoCalibration) -> str:
    if calib_path is not None and calib_path.is_file():
        return hashlib.sha256(calib_path.read_bytes()).hexdigest()[:12]
    payload = json.dumps(
        {
            "c0": calib.cam0.K.tolist(),
            "c1": calib.cam1.K.tolist(),
            "R": calib.R.tolist(),
            "T": calib.T_mm.tolist(),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _get_cam_intrinsics(calib: StereoCalibration, camera_id: str) -> CameraIntrinsics:
    if camera_id == "cam0":
        return calib.cam0
    if camera_id == "cam1":
        return calib.cam1
    raise ValueError(f"Unknown camera_id: {camera_id!r} (expected 'cam0' or 'cam1')")


def verify_stereo_extrinsics(calib: StereoCalibration) -> tuple[bool, str]:
    R = np.asarray(calib.R, dtype=np.float64)
    T = np.asarray(calib.T_mm, dtype=np.float64).reshape(3)
    if R.shape != (3, 3) or not np.isfinite(R).all() or not np.isfinite(T).all():
        return False, "extrinsics_non_finite"
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
        return False, "extrinsics_R_not_SO3"
    baseline = float(np.linalg.norm(T))
    if baseline < 5.0 or baseline > 500.0:
        return False, f"extrinsics_baseline_out_of_range({baseline:.2f}mm)"
    return True, "ok"


def transform_point_between_cameras(
    pt_mm: np.ndarray,
    src_cam: str,
    dst_cam: str,
    calib: StereoCalibration,
) -> np.ndarray:
    """Transform a 3D point from src_cam frame to dst_cam frame using stereo extrinsics.

    DualVision stereo convention: p_cam1 = R @ p_cam0 + T_mm.
    """
    p = np.asarray(pt_mm, dtype=np.float64).reshape(3)
    if src_cam == dst_cam:
        return p.copy()
    R = np.asarray(calib.R, dtype=np.float64)
    T = np.asarray(calib.T_mm, dtype=np.float64).reshape(3)
    if src_cam == "cam0" and dst_cam == "cam1":
        return R @ p + T
    if src_cam == "cam1" and dst_cam == "cam0":
        return R.T @ (p - T)
    raise ValueError(f"Unsupported camera transform {src_cam} -> {dst_cam}")


def transform_vector_between_cameras(
    vec: np.ndarray,
    src_cam: str,
    dst_cam: str,
    calib: StereoCalibration,
) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(3)
    if src_cam == dst_cam:
        return v.copy()
    R = np.asarray(calib.R, dtype=np.float64)
    if src_cam == "cam0" and dst_cam == "cam1":
        return R @ v
    if src_cam == "cam1" and dst_cam == "cam0":
        return R.T @ v
    raise ValueError(f"Unsupported vector transform {src_cam} -> {dst_cam}")


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def validate_frame_against_calibration(
    img: np.ndarray,
    meta: FrameMetadata,
    expected_camera_id: str,
    calib: StereoCalibration,
    expected_calib_id: str | None = None,
) -> list[str]:
    """Return list of hard rejection reasons for a single frame."""
    reasons: list[str] = []
    if meta.source_kind == "preview_jpeg":
        reasons.append("preview_jpeg_forbidden")
    if meta.camera_id != expected_camera_id:
        reasons.append(f"camera_id_mismatch(got={meta.camera_id},expected={expected_camera_id})")
    if expected_calib_id and meta.calib_id and meta.calib_id != expected_calib_id:
        reasons.append(f"calib_id_mismatch(got={meta.calib_id},expected={expected_calib_id})")
    try:
        intr = _get_cam_intrinsics(calib, expected_camera_id)
    except ValueError:
        reasons.append(f"invalid_camera_id({expected_camera_id})")
        return reasons
    h, w = int(img.shape[0]), int(img.shape[1])
    if meta.width > 0 and meta.height > 0 and (meta.width != w or meta.height != h):
        reasons.append(f"meta_dims_mismatch(meta={meta.width}x{meta.height},img={w}x{h})")
    exp_w, exp_h = int(intr.resolution[0]), int(intr.resolution[1])
    if w != exp_w or h != exp_h:
        reasons.append(f"calib_resolution_mismatch(img={w}x{h},calib={exp_w}x{exp_h})")
    if meta.crop_rect is not None:
        cx, cy, cw, ch = meta.crop_rect
        if (cx, cy, cw, ch) != (0, 0, exp_w, exp_h):
            reasons.append(f"unmapped_crop_rect({cx},{cy},{cw},{ch})")
    return reasons


def detect_charuco_and_pose(
    img: np.ndarray,
    board_cfg: TargetBoardConfig,
    intr: CameraIntrinsics,
    qc: QualityConfig,
) -> dict[str, Any]:
    """Detect ChArUco markers/corners, verify 4-corner-region coverage, and solve board 6-DoF pose.

    Supports both full ChArUco saddle corners AND perimeter ArUco marker corners (when central matte
    paper occludes the inner chessboard saddle corners while leaving the 4 outer corner regions visible).
    """
    gray = _to_gray(img)
    board, detector = build_charuco_board(board_cfg)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    # Also run direct ArucoDetector so perimeter markers are never lost when central paper covers inner saddles
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[board_cfg.dictionary])
    dp = cv2.aruco.DetectorParameters()
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dp.minMarkerPerimeterRate = 0.015
    raw_mc, raw_mids, _ = cv2.aruco.ArucoDetector(aruco_dict, dp).detectMarkers(gray)

    board_ids_list = [int(x) for x in np.asarray(board.getIds()).reshape(-1)]
    board_obj_list = board.getObjPoints()
    id_to_obj = {bid: np.asarray(obj, dtype=np.float64).reshape(4, 3) for bid, obj in zip(board_ids_list, board_obj_list)}

    valid_markers: list[tuple[int, np.ndarray]] = []
    if raw_mids is not None and raw_mc is not None:
        for mid_arr, mc in zip(raw_mids.reshape(-1), raw_mc):
            mid = int(mid_arr)
            if mid in id_to_obj:
                valid_markers.append((mid, mc.reshape(4, 2).astype(np.float64)))
    elif marker_ids is not None and marker_corners is not None:
        for mid_arr, mc in zip(marker_ids.reshape(-1), marker_corners):
            mid = int(mid_arr)
            if mid in id_to_obj:
                valid_markers.append((mid, mc.reshape(4, 2).astype(np.float64)))

    n_markers = len(valid_markers)
    n_saddle_corners = 0 if charuco_ids is None else int(len(charuco_ids))

    board_w_mm = board_cfg.squares_x * board_cfg.square_mm
    board_h_mm = board_cfg.squares_y * board_cfg.square_mm
    all_chess_pts = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    use_marker_corners = n_saddle_corners < qc.min_charuco_corners
    quadrants_hit: set[str] = set()
    corner_pts_2d: dict[int, tuple[float, float]] = {}
    obj_pts_list: list[np.ndarray] = []
    img_pts_list: list[np.ndarray] = []

    if not use_marker_corners and charuco_ids is not None and charuco_corners is not None:
        for cid_arr, pt_arr in zip(charuco_ids.reshape(-1), charuco_corners.reshape(-1, 2)):
            cid = int(cid_arr)
            corner_pts_2d[cid] = (float(pt_arr[0]), float(pt_arr[1]))
            bx, by = float(all_chess_pts[cid][0]), float(all_chess_pts[cid][1])
            qx = "L" if bx < board_w_mm * 0.5 else "R"
            qy = "T" if by < board_h_mm * 0.5 else "B"
            quadrants_hit.add(qy + qx)
        matched_obj, matched_img = board.matchImagePoints(charuco_corners, charuco_ids)
        if matched_obj is not None and matched_img is not None:
            obj_pts_list.append(matched_obj.reshape(-1, 3).astype(np.float64))
            img_pts_list.append(matched_img.reshape(-1, 2).astype(np.float64))
    else:
        for mid, mc in valid_markers:
            obj4 = id_to_obj[mid]
            obj_pts_list.append(obj4)
            img_pts_list.append(mc)
            for k in range(4):
                corner_pts_2d[10000 + mid * 4 + k] = (float(mc[k, 0]), float(mc[k, 1]))
                bx, by = float(obj4[k, 0]), float(obj4[k, 1])
                qx = "L" if bx < board_w_mm * 0.5 else "R"
                qy = "T" if by < board_h_mm * 0.5 else "B"
                quadrants_hit.add(qy + qx)

    n_corners = len(corner_pts_2d)
    reasons: list[str] = []
    if n_markers < qc.min_markers:
        reasons.append(f"insufficient_markers({n_markers}<{qc.min_markers})")
    if n_corners < qc.min_charuco_corners:
        reasons.append(f"insufficient_charuco_corners({n_corners}<{qc.min_charuco_corners})")
    if len(quadrants_hit) < qc.min_corner_quadrants:
        missing = sorted({"TL", "TR", "BL", "BR"} - quadrants_hit)
        reasons.append(f"corner_quadrants_incomplete(hit={len(quadrants_hit)},missing={','.join(missing)})")

    marker_list = [
        {"id": mid, "corners": [[float(p[0]), float(p[1])] for p in mc]}
        for mid, mc in valid_markers
    ]

    result: dict[str, Any] = {
        "ok": False,
        "reasons": reasons,
        "n_markers": n_markers,
        "n_corners": n_corners,
        "quadrants_hit": sorted(quadrants_hit),
        "markers": marker_list,
        "charuco_corners": corner_pts_2d,
        "reproj_rmse_px": None,
        "rvec": None,
        "tvec_mm": None,
        "board_origin_cam_mm": None,
        "board_x_cam": None,
        "board_y_cam": None,
        "board_n_toward_cam": None,
        "receiver_plane_point_cam_mm": None,
        "receiver_zone_3d_cam_mm": None,
    }
    if reasons or not obj_pts_list:
        return result

    obj_pts = np.vstack(obj_pts_list).astype(np.float64)
    img_pts = np.vstack(img_pts_list).astype(np.float64)
    if len(obj_pts) < qc.min_charuco_corners:
        result["reasons"].append("charuco_match_image_points_failed")
        return result

    ok_pnp, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        intr.K,
        intr.dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok_pnp:
        result["reasons"].append("solvepnp_failed")
        return result
    rvec, tvec = cv2.solvePnPRefineLM(obj_pts, img_pts, intr.K, intr.dist_coeffs, rvec, tvec)

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, intr.K, intr.dist_coeffs)
    errs = np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)
    reproj_rmse = float(np.sqrt(np.mean(errs ** 2)))
    result["reproj_rmse_px"] = reproj_rmse

    tvec_flat = tvec.reshape(3).astype(np.float64)
    if not np.isfinite(tvec_flat).all() or tvec_flat[2] < 100.0 or tvec_flat[2] > 5000.0:
        result["reasons"].append(f"board_depth_out_of_range({tvec_flat[2]:.1f}mm)")
        return result
    eff_max_reproj = max(qc.max_board_reproj_px, float(gray.shape[1]) * 0.0016)
    if reproj_rmse > eff_max_reproj:
        result["reasons"].append(f"board_reproj_too_high({reproj_rmse:.2f}px>{eff_max_reproj:.2f}px)")
        return result

    R_cb, _ = cv2.Rodrigues(rvec)
    bx_cam = R_cb[:, 0] / np.linalg.norm(R_cb[:, 0])
    by_cam = R_cb[:, 1] / np.linalg.norm(R_cb[:, 1])
    bz_cam = R_cb[:, 2] / np.linalg.norm(R_cb[:, 2])
    # Orient normal TOWARD the camera (dot(n, -tvec) > 0)
    n_toward_cam = bz_cam if float(np.dot(bz_cam, -tvec_flat)) > 0.0 else -bz_cam

    # Actual receiver plane = pattern plane shifted by plane_offset_mm along n_toward_cam
    offset_mm = board_cfg.effective_offset_mm
    p_recv = tvec_flat + offset_mm * n_toward_cam

    # Receiver zone 4 corners in 3D on the actual receiver plane
    x0, y0, x1, y1 = board_cfg.receiver_zone_norm
    rz_board = np.array(
        [
            [x0 * board_w_mm, y0 * board_h_mm, 0.0],
            [x1 * board_w_mm, y0 * board_h_mm, 0.0],
            [x1 * board_w_mm, y1 * board_h_mm, 0.0],
            [x0 * board_w_mm, y1 * board_h_mm, 0.0],
        ],
        dtype=np.float64,
    )
    rz_cam = (R_cb @ rz_board.T).T + tvec_flat.reshape(1, 3) + offset_mm * n_toward_cam.reshape(1, 3)

    result.update(
        {
            "ok": True,
            "rvec": rvec.reshape(3).tolist(),
            "tvec_mm": tvec_flat.tolist(),
            "board_origin_cam_mm": tvec_flat.tolist(),
            "board_x_cam": bx_cam.tolist(),
            "board_y_cam": by_cam.tolist(),
            "board_n_toward_cam": n_toward_cam.tolist(),
            "receiver_plane_point_cam_mm": p_recv.tolist(),
            "receiver_zone_3d_cam_mm": rz_cam.tolist(),
        }
    )
    return result


def check_off_on_board_stability(
    off_corners: dict[int, tuple[float, float]],
    on_corners: dict[int, tuple[float, float]],
    qc: QualityConfig,
    *,
    img_width: int = 1280,
) -> dict[str, Any]:
    """Compare shared ChArUco/ArUco corners between OFF and ON frames to reject target movement."""
    shared = sorted(set(off_corners.keys()) & set(on_corners.keys()))
    if len(shared) < qc.min_charuco_corners:
        return {
            "ok": False,
            "shared_corners": len(shared),
            "max_shift_px": None,
            "median_shift_px": None,
            "reason": f"insufficient_shared_corners_off_on({len(shared)}<{qc.min_charuco_corners})",
        }
    shifts = [
        math.hypot(on_corners[cid][0] - off_corners[cid][0], on_corners[cid][1] - off_corners[cid][1])
        for cid in shared
    ]
    max_shift = float(max(shifts))
    med_shift = float(np.median(shifts))
    res_scale = max(1.0, float(img_width) / 1280.0)
    max_thr = qc.max_off_on_corner_shift_px * res_scale
    med_thr = qc.max_off_on_median_shift_px * res_scale
    if max_shift > max_thr or med_shift > med_thr:
        return {
            "ok": False,
            "shared_corners": len(shared),
            "max_shift_px": max_shift,
            "median_shift_px": med_shift,
            "reason": (
                f"board_moved_between_off_on(max={max_shift:.2f}px>{max_thr:.1f}px,med={med_shift:.2f}px>{med_thr:.1f}px)"
            ),
        }
    return {
        "ok": True,
        "shared_corners": len(shared),
        "max_shift_px": max_shift,
        "median_shift_px": med_shift,
        "reason": "ok",
    }


def detect_nir_spot(
    off_img: np.ndarray,
    on_img: np.ndarray,
    receiver_poly_px: np.ndarray,
    qc: QualityConfig,
    *,
    off_scale: float = 1.0,
) -> dict[str, Any]:
    """Detect NIR laser spot on (on - off*off_scale) inside projected receiver zone with saturation & clipping QC."""
    off_g = _to_gray(off_img)
    on_g = _to_gray(on_img)
    h, w = on_g.shape[:2]
    poly = np.asarray(receiver_poly_px, dtype=np.float64).reshape(-1, 2)
    poly_i32 = np.round(poly).astype(np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly_i32, 255)
    zone_pixels = int(np.count_nonzero(mask))
    if zone_pixels < 100:
        return {"ok": False, "reasons": ["receiver_zone_too_small_in_image"], "receiver_poly_px": poly.tolist()}

    scale = max(0.0, float(off_scale))
    diff = np.clip(on_g.astype(np.float32) - off_g.astype(np.float32) * scale, 0.0, 255.0)

    # Erode receiver mask slightly inward to exclude glossy tape / screen-bezel specular glare at the paper edge
    poly_h = float(np.max(poly[:, 1]) - np.min(poly[:, 1]))
    poly_w = float(np.max(poly[:, 0]) - np.min(poly[:, 0]))
    erode_px = max(6, int(round(min(poly_h, poly_w) * 0.04)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    inner_mask = cv2.erode(mask, ker)
    search_mask = inner_mask if int(np.count_nonzero(inner_mask)) >= 100 else mask

    # Mild Gaussian smoothing suppresses 1-2px hot pixels / tape glints while preserving the diffuse NIR spot
    diff_smooth = cv2.GaussianBlur(diff, (0, 0), sigmaX=2.5, sigmaY=2.5)
    zone_vals = diff_smooth[search_mask > 0]
    # Estimate background from the dark lower quartile so a large diffuse spot covering >50% of
    # the matte paper (e.g. at 700-900 mm) does not contaminate bg_med / bg_sigma.
    q25 = float(np.percentile(zone_vals, 25))
    bg_sample = zone_vals[zone_vals <= q25]
    bg_med = float(np.percentile(zone_vals, 10))
    bg_mad = float(np.median(np.abs(bg_sample - np.median(bg_sample)))) if bg_sample.size > 0 else 0.0
    bg_sigma = max(1.0, 1.4826 * bg_mad)
    peak_diff = float(np.max(zone_vals))
    snr = (peak_diff - bg_med) / bg_sigma

    reasons: list[str] = []
    if peak_diff < qc.min_spot_peak_diff:
        reasons.append(f"spot_too_weak(peak_diff={peak_diff:.1f}<{qc.min_spot_peak_diff:.1f})")
    if snr < qc.min_spot_snr:
        reasons.append(f"spot_low_snr(snr={snr:.1f}<{qc.min_spot_snr:.1f})")
    if reasons:
        return {
            "ok": False,
            "reasons": reasons,
            "peak_diff": peak_diff,
            "snr": snr,
            "receiver_poly_px": poly.tolist(),
        }

    # Threshold at 60% of peak above background (interior-estimated so border tape glare does not
    # inflate peak_diff or bridge into the diffuse beam core), then segment on the FULL receiver
    # mask so truly truncated spots still touch the boundary and fail QC.
    thr = max(bg_med + 4.0 * bg_sigma, bg_med + 0.60 * (peak_diff - bg_med))
    bw = ((diff_smooth >= thr) & (mask > 0)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            "ok": False,
            "reasons": ["spot_contour_not_found"],
            "peak_diff": peak_diff,
            "snr": snr,
            "receiver_poly_px": poly.tolist(),
        }

    # Pick contour with highest integrated diff energy
    best_cnt = None
    best_energy = -1.0
    best_blob_mask = None
    for cnt in contours:
        cmask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cmask, [cnt], -1, 255, thickness=-1)
        energy = float(np.sum(diff[cmask > 0]))
        if energy > best_energy:
            best_energy = energy
            best_cnt = cnt
            best_blob_mask = cmask

    assert best_cnt is not None and best_blob_mask is not None
    area_px = int(np.count_nonzero(best_blob_mask))
    if area_px < qc.min_spot_area_px:
        reasons.append(f"spot_area_too_small({area_px}<{qc.min_spot_area_px})")
    if area_px > qc.max_spot_area_px:
        reasons.append(f"spot_area_too_large({area_px}>{qc.max_spot_area_px})")

    # Saturation check on raw ON image inside the spot blob
    on_blob = on_g[best_blob_mask > 0]
    sat_pixels = int(np.count_nonzero(on_blob >= qc.sat_pixel_level))
    sat_fraction = float(sat_pixels) / float(max(1, area_px))
    if sat_pixels > qc.max_sat_pixels or sat_fraction > qc.max_sat_fraction:
        reasons.append(f"spot_overexposed_saturated(sat_px={sat_pixels},frac={sat_fraction:.2f})")

    # Truncation / boundary-clipping check (distance from spot contour to receiver polygon and image edge)
    cnt_pts = best_cnt.reshape(-1, 2).astype(np.float64)
    min_poly_dist = min(
        float(cv2.pointPolygonTest(poly.astype(np.float32), (float(pt[0]), float(pt[1])), True))
        for pt in cnt_pts
    )
    min_img_edge = float(
        min(
            np.min(cnt_pts[:, 0]),
            np.min(cnt_pts[:, 1]),
            (w - 1) - np.max(cnt_pts[:, 0]),
            (h - 1) - np.max(cnt_pts[:, 1]),
        )
    )
    if min_poly_dist < qc.boundary_margin_px or min_img_edge < qc.boundary_margin_px:
        reasons.append(
            f"spot_truncated_at_boundary(zone_margin={min_poly_dist:.1f}px,edge_margin={min_img_edge:.1f}px)"
        )

    # Intensity-weighted subpixel centroid on background-subtracted diff inside blob
    ys, xs = np.nonzero(best_blob_mask > 0)
    weights = np.clip(diff[ys, xs] - bg_med, 0.0, None).astype(np.float64)
    w_sum = float(np.sum(weights))
    if w_sum <= 1e-6:
        reasons.append("spot_zero_weight_centroid")
        u_c, v_c = float(np.mean(xs)), float(np.mean(ys))
    else:
        u_c = float(np.sum(xs * weights) / w_sum)
        v_c = float(np.sum(ys * weights) / w_sum)

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "center_px": [u_c, v_c],
        "contour_px": [[float(p[0]), float(p[1])] for p in cnt_pts],
        "receiver_poly_px": poly.tolist(),
        "area_px": area_px,
        "peak_diff": peak_diff,
        "snr": snr,
        "sat_pixels": sat_pixels,
        "sat_fraction": sat_fraction,
        "zone_margin_px": min_poly_dist,
        "edge_margin_px": min_img_edge,
    }


def intersect_pixel_ray_with_plane(
    uv_px: Sequence[float],
    intr: CameraIntrinsics,
    plane_point_cam_mm: Sequence[float],
    plane_normal_cam: Sequence[float],
) -> np.ndarray:
    """Intersect undistorted camera pixel ray with a 3D plane in the same camera frame."""
    pt_uv = np.array([[[float(uv_px[0]), float(uv_px[1])]]], dtype=np.float64)
    undist = cv2.undistortPoints(pt_uv, intr.K, intr.dist_coeffs).reshape(2)
    ray = np.array([undist[0], undist[1], 1.0], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    p0 = np.asarray(plane_point_cam_mm, dtype=np.float64).reshape(3)
    n = np.asarray(plane_normal_cam, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    denom = float(np.dot(ray, n))
    if abs(denom) < 1e-7:
        raise ValueError("Ray is parallel to receiver plane")
    s = float(np.dot(p0, n)) / denom
    if s <= 0.0:
        raise ValueError(f"Ray-plane intersection behind camera (s={s:.2f}mm)")
    return s * ray


def analyze_station_pair(
    *,
    station_id: str,
    role: str,
    off_img: np.ndarray,
    on_img: np.ndarray,
    off_meta: FrameMetadata,
    on_meta: FrameMetadata,
    board_cfg: TargetBoardConfig,
    calib: StereoCalibration,
    calib_id: str,
    pose_camera: str = "cam0",
    spot_camera: str = "cam0",
    pose_off_img: np.ndarray | None = None,
    pose_on_img: np.ndarray | None = None,
    pose_off_meta: FrameMetadata | None = None,
    pose_on_meta: FrameMetadata | None = None,
    placement_hint_mm: float | None = None,
    qc: QualityConfig | None = None,
) -> dict[str, Any]:
    """Full QC + ChArUco pose + NIR spot 3D intersection for a single target station."""
    qc = qc or QualityConfig()
    if role not in ("fit", "validation"):
        raise ValueError(f"role must be 'fit' or 'validation', got {role!r}")

    reasons: list[str] = []
    # Validate stereo extrinsics if pose_camera != spot_camera or output needs cam0 transform
    if pose_camera != spot_camera or spot_camera != "cam0":
        ext_ok, ext_reason = verify_stereo_extrinsics(calib)
        if not ext_ok:
            reasons.append(f"unverified_extrinsics({ext_reason})")

    # Validate spot off/on frames
    reasons.extend(validate_frame_against_calibration(off_img, off_meta, spot_camera, calib, calib_id))
    reasons.extend(validate_frame_against_calibration(on_img, on_meta, spot_camera, calib, calib_id))
    if off_meta.flip_180 != on_meta.flip_180:
        reasons.append("off_on_flip_mismatch")

    # Select pose frames (same as spot frames if pose_camera == spot_camera, unless a dedicated
    # high-exposure pose_on_img was provided by auto-exposure bracketing).
    if pose_camera == spot_camera:
        p_off_img = off_img
        p_on_img = pose_on_img if pose_on_img is not None else on_img
    else:
        if pose_off_img is None or pose_off_meta is None:
            reasons.append("missing_pose_camera_off_frame")
            return _rejected_station(station_id, role, placement_hint_mm, reasons, off_meta, on_meta)
        reasons.extend(validate_frame_against_calibration(pose_off_img, pose_off_meta, pose_camera, calib, calib_id))
        if pose_on_img is not None and pose_on_meta is not None:
            reasons.extend(validate_frame_against_calibration(pose_on_img, pose_on_meta, pose_camera, calib, calib_id))
        p_off_img, p_on_img = pose_off_img, pose_on_img

    if reasons:
        return _rejected_station(station_id, role, placement_hint_mm, reasons, off_meta, on_meta)

    pose_intr = _get_cam_intrinsics(calib, pose_camera)
    spot_intr = _get_cam_intrinsics(calib, spot_camera)

    pose_off = detect_charuco_and_pose(p_off_img, board_cfg, pose_intr, qc)
    if not pose_off["ok"]:
        return _rejected_station(
            station_id,
            role,
            placement_hint_mm,
            list(pose_off["reasons"]),
            off_meta,
            on_meta,
            pose_qc=pose_off,
        )

    # Check board stability between OFF and ON frames
    stability = {"ok": True, "shared_corners": pose_off["n_corners"], "max_shift_px": 0.0, "median_shift_px": 0.0, "reason": "ok"}
    if p_on_img is not None:
        pose_on = detect_charuco_and_pose(p_on_img, board_cfg, pose_intr, qc)
        stability = check_off_on_board_stability(
            pose_off["charuco_corners"],
            pose_on["charuco_corners"],
            qc,
            img_width=int(pose_intr.resolution[0]),
        )
        if not stability["ok"]:
            reasons.append(str(stability["reason"]))
    else:
        reasons.append("missing_pose_on_frame_cannot_verify_stability")

    if reasons:
        return _rejected_station(
            station_id,
            role,
            placement_hint_mm,
            reasons,
            off_meta,
            on_meta,
            pose_qc=pose_off,
            stability=stability,
        )

    # Transform actual receiver plane and 4-corner receiver zone from pose_camera -> spot_camera
    p_recv_pose = np.asarray(pose_off["receiver_plane_point_cam_mm"], dtype=np.float64)
    n_recv_pose = np.asarray(pose_off["board_n_toward_cam"], dtype=np.float64)
    rz_3d_pose = np.asarray(pose_off["receiver_zone_3d_cam_mm"], dtype=np.float64)

    p_recv_spot = transform_point_between_cameras(p_recv_pose, pose_camera, spot_camera, calib)
    n_recv_spot = transform_vector_between_cameras(n_recv_pose, pose_camera, spot_camera, calib)
    n_recv_spot /= np.linalg.norm(n_recv_spot)
    rz_3d_spot = np.array(
        [transform_point_between_cameras(pt, pose_camera, spot_camera, calib) for pt in rz_3d_pose],
        dtype=np.float64,
    )

    rz_proj_spot, _ = cv2.projectPoints(
        rz_3d_spot, np.zeros(3), np.zeros(3), spot_intr.K, spot_intr.dist_coeffs
    )
    rz_poly_px = rz_proj_spot.reshape(-1, 2)

    off_scale = 1.0
    if (
        off_meta.exposure is not None
        and on_meta.exposure is not None
        and off_meta.exposure > 0.0
        and 0.0 < on_meta.exposure < off_meta.exposure * 0.98
    ):
        off_scale = float(on_meta.exposure) / float(off_meta.exposure)

    spot_res = detect_nir_spot(off_img, on_img, rz_poly_px, qc, off_scale=off_scale)
    if not spot_res["ok"]:
        return _rejected_station(
            station_id,
            role,
            placement_hint_mm,
            list(spot_res["reasons"]),
            off_meta,
            on_meta,
            pose_qc=pose_off,
            stability=stability,
            spot_qc=spot_res,
        )

    # Intersect undistorted spot ray in spot_camera with actual receiver plane
    try:
        spot_3d_spot = intersect_pixel_ray_with_plane(
            spot_res["center_px"], spot_intr, p_recv_spot, n_recv_spot
        )
    except ValueError as exc:
        return _rejected_station(
            station_id,
            role,
            placement_hint_mm,
            [f"ray_plane_intersection_failed({exc})"],
            off_meta,
            on_meta,
            pose_qc=pose_off,
            stability=stability,
            spot_qc=spot_res,
        )

    # Transform spot 3D point and board plane basis into unified cam0 optical frame
    spot_3d_cam0 = transform_point_between_cameras(spot_3d_spot, spot_camera, "cam0", calib)
    p_recv_cam0 = transform_point_between_cameras(p_recv_pose, pose_camera, "cam0", calib)
    n_recv_cam0 = transform_vector_between_cameras(n_recv_pose, pose_camera, "cam0", calib)
    n_recv_cam0 /= np.linalg.norm(n_recv_cam0)
    bx_cam0 = transform_vector_between_cameras(np.asarray(pose_off["board_x_cam"]), pose_camera, "cam0", calib)
    bx_cam0 /= np.linalg.norm(bx_cam0)
    by_cam0 = transform_vector_between_cameras(np.asarray(pose_off["board_y_cam"]), pose_camera, "cam0", calib)
    by_cam0 /= np.linalg.norm(by_cam0)

    return {
        "station_id": station_id,
        "role": role,
        "status": "ACCEPTED",
        "ok": True,
        "reasons": [],
        "placement_hint_mm": placement_hint_mm,
        "pose_camera": pose_camera,
        "spot_camera": spot_camera,
        "off_meta": off_meta.to_dict(),
        "on_meta": on_meta.to_dict(),
        "pose_qc": {
            "n_markers": pose_off["n_markers"],
            "n_corners": pose_off["n_corners"],
            "quadrants_hit": pose_off["quadrants_hit"],
            "reproj_rmse_px": pose_off["reproj_rmse_px"],
            "board_depth_mm": float(p_recv_cam0[2]),
            "markers": pose_off["markers"],
            "charuco_corners": {str(k): list(v) for k, v in pose_off["charuco_corners"].items()},
        },
        "stability_qc": stability,
        "spot_qc": spot_res,
        "spot_3d_cam0_mm": spot_3d_cam0.tolist(),
        "receiver_plane_cam0": {
            "point_mm": p_recv_cam0.tolist(),
            "normal": n_recv_cam0.tolist(),
            "axis_x": bx_cam0.tolist(),
            "axis_y": by_cam0.tolist(),
            "offset_mm": board_cfg.effective_offset_mm,
            "offset_known": board_cfg.plane_offset_known,
        },
    }


def _rejected_station(
    station_id: str,
    role: str,
    placement_hint_mm: float | None,
    reasons: list[str],
    off_meta: FrameMetadata,
    on_meta: FrameMetadata,
    *,
    pose_qc: dict[str, Any] | None = None,
    stability: dict[str, Any] | None = None,
    spot_qc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "station_id": station_id,
        "role": role,
        "status": "REJECTED_RECAPTURE",
        "ok": False,
        "reasons": reasons,
        "placement_hint_mm": placement_hint_mm,
        "off_meta": off_meta.to_dict(),
        "on_meta": on_meta.to_dict(),
        "pose_qc": None
        if pose_qc is None
        else {
            "n_markers": pose_qc.get("n_markers", 0),
            "n_corners": pose_qc.get("n_corners", 0),
            "quadrants_hit": pose_qc.get("quadrants_hit", []),
            "reproj_rmse_px": pose_qc.get("reproj_rmse_px"),
            "markers": pose_qc.get("markers", []),
            "charuco_corners": {str(k): list(v) for k, v in (pose_qc.get("charuco_corners") or {}).items()},
        },
        "stability_qc": stability,
        "spot_qc": spot_qc,
        "spot_3d_cam0_mm": None,
        "receiver_plane_cam0": None,
    }


def intersect_line_with_plane(
    line_origin_mm: Sequence[float],
    line_dir: Sequence[float],
    plane_point_mm: Sequence[float],
    plane_normal: Sequence[float],
) -> np.ndarray:
    p_l = np.asarray(line_origin_mm, dtype=np.float64).reshape(3)
    d = np.asarray(line_dir, dtype=np.float64).reshape(3)
    d = d / np.linalg.norm(d)
    p_p = np.asarray(plane_point_mm, dtype=np.float64).reshape(3)
    n = np.asarray(plane_normal, dtype=np.float64).reshape(3)
    n = n / np.linalg.norm(n)
    denom = float(np.dot(d, n))
    if abs(denom) < 1e-8:
        raise ValueError("Optical axis is parallel to validation plane")
    s = float(np.dot(p_p - p_l, n)) / denom
    return p_l + s * d


def fit_and_validate_optical_axis(
    stations: Sequence[dict[str, Any]],
    *,
    board_cfg: TargetBoardConfig,
    calib: StereoCalibration,
    calib_id: str,
    spot_camera: str = "cam0",
    error_threshold_mm: float | None = None,
    qc: QualityConfig | None = None,
) -> dict[str, Any]:
    """Fit 3D optical axis strictly from accepted 'fit' stations and evaluate on 'validation' stations."""
    qc = qc or QualityConfig()
    fit_stations = [s for s in stations if s.get("role") == "fit" and s.get("ok") and s.get("spot_3d_cam0_mm")]
    val_stations = [s for s in stations if s.get("role") == "validation" and s.get("ok") and s.get("spot_3d_cam0_mm")]

    if len(fit_stations) < qc.min_fit_stations:
        raise ValueError(f"Need at least {qc.min_fit_stations} accepted fit stations, got {len(fit_stations)}")

    pts = np.array([s["spot_3d_cam0_mm"] for s in fit_stations], dtype=np.float64)
    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    if z_span < qc.min_fit_depth_span_mm:
        raise ValueError(
            f"Fit stations depth span too narrow ({z_span:.1f}mm < {qc.min_fit_depth_span_mm:.1f}mm)"
        )

    centroid = np.mean(pts, axis=0)
    centered = pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    unit_dir = vt[0].astype(np.float64)
    unit_dir /= np.linalg.norm(unit_dir)
    # Orient beam outward (+Z forward in cam0 optical frame)
    if unit_dir[2] < 0.0:
        unit_dir = -unit_dir

    # Canonical point on axis at z = 0 plane in cam0 frame
    if abs(unit_dir[2]) > 1e-6:
        origin_z0 = centroid - (centroid[2] / unit_dir[2]) * unit_dir
    else:
        origin_z0 = centroid.copy()

    spot_intr = _get_cam_intrinsics(calib, spot_camera)

    def _eval_station(st: dict[str, Any]) -> dict[str, Any]:
        meas_cam0 = np.asarray(st["spot_3d_cam0_mm"], dtype=np.float64)
        pl = st["receiver_plane_cam0"]
        pred_cam0 = intersect_line_with_plane(origin_z0, unit_dir, pl["point_mm"], pl["normal"])
        diff_3d = pred_cam0 - meas_cam0
        # Decompose on-plane error into board local lateral (X) and vertical (Y)
        bx = np.asarray(pl["axis_x"], dtype=np.float64)
        by = np.asarray(pl["axis_y"], dtype=np.float64)
        lateral_mm = float(np.dot(diff_3d, bx))
        vertical_mm = float(np.dot(diff_3d, by))
        total_mm = float(np.linalg.norm(diff_3d))
        # Orthogonal 3D distance from measured point to fitted line
        v = meas_cam0 - centroid
        ortho_mm = float(np.linalg.norm(v - np.dot(v, unit_dir) * unit_dir))

        pred_spot_cam = transform_point_between_cameras(pred_cam0, "cam0", spot_camera, calib)
        uv_pred, _ = cv2.projectPoints(
            pred_spot_cam.reshape(1, 3), np.zeros(3), np.zeros(3), spot_intr.K, spot_intr.dist_coeffs
        )
        uv_pred_list = [float(uv_pred.reshape(2)[0]), float(uv_pred.reshape(2)[1])]
        uv_meas = st["spot_qc"]["center_px"]
        px_err = float(math.hypot(uv_pred_list[0] - uv_meas[0], uv_pred_list[1] - uv_meas[1]))
        return {
            "station_id": st["station_id"],
            "role": st["role"],
            "depth_z_mm": float(meas_cam0[2]),
            "measured_cam0_mm": meas_cam0.tolist(),
            "predicted_cam0_mm": pred_cam0.tolist(),
            "measured_px": uv_meas,
            "predicted_px": uv_pred_list,
            "pixel_error_px": px_err,
            "lateral_err_mm": lateral_mm,
            "vertical_err_mm": vertical_mm,
            "total_err_mm": total_mm,
            "ortho_residual_mm": ortho_mm,
        }

    fit_evals = [_eval_station(s) for s in fit_stations]
    val_evals = [_eval_station(s) for s in val_stations]

    fit_rms_ortho = float(np.sqrt(np.mean([e["ortho_residual_mm"] ** 2 for e in fit_evals])))
    fit_max_ortho = float(max(e["ortho_residual_mm"] for e in fit_evals))

    val_summary: dict[str, Any] = {
        "count": len(val_evals),
        "max_total_err_mm": None if not val_evals else float(max(e["total_err_mm"] for e in val_evals)),
        "rms_total_err_mm": None
        if not val_evals
        else float(np.sqrt(np.mean([e["total_err_mm"] ** 2 for e in val_evals]))),
        "max_abs_lateral_err_mm": None
        if not val_evals
        else float(max(abs(e["lateral_err_mm"]) for e in val_evals)),
        "max_abs_vertical_err_mm": None
        if not val_evals
        else float(max(abs(e["vertical_err_mm"]) for e in val_evals)),
        "error_threshold_mm": error_threshold_mm,
    }

    # Verdict strictly enforces: temporary/unknown-offset -> COARSE_ONLY; unset threshold -> NUMERIC_ONLY
    if not board_cfg.formal_pass_allowed:
        verdict = "COARSE_ONLY"
        verdict_note = "临时靶板或接光面偏移未确认，仅输出粗测结果，不可出正式通过。"
    elif not val_evals:
        verdict = "NO_VALIDATION_STATION"
        verdict_note = "缺少独立的验收靶位，仅输出拟合结果。"
    elif error_threshold_mm is None:
        verdict = "NUMERIC_ONLY"
        verdict_note = "未设置验收误差门槛，仅报告实测误差数值，不自动判通过。"
    elif val_summary["max_total_err_mm"] <= float(error_threshold_mm):
        verdict = "PASS"
        verdict_note = (
            f"独立验收最大误差 {val_summary['max_total_err_mm']:.3f} mm <= 门槛 {float(error_threshold_mm):.3f} mm。"
        )
    else:
        verdict = "FAIL"
        verdict_note = (
            f"独立验收最大误差 {val_summary['max_total_err_mm']:.3f} mm > 门槛 {float(error_threshold_mm):.3f} mm。"
        )

    return {
        "schema_version": "1.0.0",
        "scope_notice": "STATIC_OPTICAL_AXIS_CALIB_ONLY (NOT stereo calibration, NOT #4 eye-zone safety certification)",
        "coordinate_frame": "cam0_optical_rhs_mm",
        "axes_convention": "+X right, +Y down, +Z forward (optical)",
        "units": "mm",
        "direction_convention": "unit_vector_outward_z_positive",
        "calib_id": calib_id,
        "stereo_baseline_mm": float(calib.baseline_mm),
        "spot_camera": spot_camera,
        "target_board": board_cfg.to_dict(),
        "axis": {
            "point_on_axis_z0_mm": origin_z0.tolist(),
            "centroid_mm": centroid.tolist(),
            "unit_dir": unit_dir.tolist(),
        },
        "fit_station_ids": [s["station_id"] for s in fit_stations],
        "validation_station_ids": [s["station_id"] for s in val_stations],
        "fit_summary": {
            "count": len(fit_evals),
            "depth_span_mm": z_span,
            "rms_ortho_residual_mm": fit_rms_ortho,
            "max_ortho_residual_mm": fit_max_ortho,
        },
        "fit_residuals": fit_evals,
        "validation_summary": val_summary,
        "validation_results": val_evals,
        "verdict": verdict,
        "verdict_note": verdict_note,
    }


def render_station_overlay(
    on_img: np.ndarray,
    station: dict[str, Any],
    eval_item: dict[str, Any] | None = None,
    *,
    max_width: int = 1280,
) -> np.ndarray:
    """Render visual inspection overlay: markers, ChArUco corners, receiver zone, measured & predicted spot."""
    vis = cv2.cvtColor(on_img, cv2.COLOR_GRAY2BGR) if on_img.ndim == 2 else on_img.copy()
    h, w = vis.shape[:2]
    scale = min(1.0, float(max_width) / float(max(1, w)))
    if scale < 1.0:
        vis = cv2.resize(vis, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    def _pt(p: Sequence[float]) -> tuple[int, int]:
        return (int(round(float(p[0]) * scale)), int(round(float(p[1]) * scale)))

    pose_qc = station.get("pose_qc") or {}
    same_cam = (station.get("pose_camera") or "cam0") == (station.get("spot_camera") or "cam0")
    # 1. Detected ArUco markers (cyan) & 2. ChArUco corners (mint green) — only when same camera coordinates!
    if same_cam:
        for m in pose_qc.get("markers") or []:
            pts = np.array([_pt(c) for c in m["corners"]], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (255, 220, 40), 2, cv2.LINE_AA)
            cv2.putText(vis, str(m["id"]), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 80), 1, cv2.LINE_AA)

        for pt in (pose_qc.get("charuco_corners") or {}).values():
            cx, cy = _pt(pt)
            cv2.drawMarker(vis, (cx, cy), (80, 230, 140), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)

    spot_qc = station.get("spot_qc") or {}
    # 3. Projected receiver zone (blue)
    if spot_qc.get("receiver_poly_px"):
        rz_pts = np.array([_pt(p) for p in spot_qc["receiver_poly_px"]], dtype=np.int32)
        cv2.polylines(vis, [rz_pts], True, (255, 160, 40), 2, cv2.LINE_AA)

    # 4. Measured spot contour (yellow) & measured center (orange-red)
    if spot_qc.get("contour_px"):
        cnt = np.array([_pt(p) for p in spot_qc["contour_px"]], dtype=np.int32)
        cv2.polylines(vis, [cnt], True, (0, 230, 255), 2, cv2.LINE_AA)
    meas_pt = None
    if spot_qc.get("center_px"):
        meas_pt = _pt(spot_qc["center_px"])
        cv2.drawMarker(vis, meas_pt, (0, 110, 255), cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)
        cv2.putText(vis, "MEAS", (meas_pt[0] + 8, meas_pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 2, cv2.LINE_AA)

    # 5. Predicted optical axis center (bright green circle + error line)
    if eval_item and eval_item.get("predicted_px"):
        pred_pt = _pt(eval_item["predicted_px"])
        cv2.circle(vis, pred_pt, 10, (60, 255, 90), 2, cv2.LINE_AA)
        cv2.drawMarker(vis, pred_pt, (60, 255, 90), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        cv2.putText(vis, "PRED", (pred_pt[0] + 10, pred_pt[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 90), 2, cv2.LINE_AA)
        if meas_pt is not None:
            cv2.line(vis, meas_pt, pred_pt, (255, 90, 255), 2, cv2.LINE_AA)

    # Status banner
    role_tag = "FIT" if station.get("role") == "fit" else "VALIDATION (HOLDOUT)"
    st_tag = station.get("status", "UNKNOWN")
    hdr = f"{station.get('station_id','?')} [{role_tag}] {st_tag}"
    if eval_item:
        hdr += (
            f" | err: lat={eval_item['lateral_err_mm']:+.2f}mm "
            f"vert={eval_item['vertical_err_mm']:+.2f}mm tot={eval_item['total_err_mm']:.2f}mm"
        )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (15, 23, 38), -1)
    cv2.putText(vis, hdr, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 255), 1, cv2.LINE_AA)
    return vis


def render_synthetic_station_pair(
    *,
    board_cfg: TargetBoardConfig,
    calib: StereoCalibration,
    pose_camera: str,
    spot_camera: str,
    board_center_cam0_mm: Sequence[float],
    board_tilt_deg: tuple[float, float] = (0.0, 0.0),
    true_axis_origin_cam0_mm: Sequence[float] = (0.3, -26.25, 6.0),
    true_axis_dir_cam0: Sequence[float] = (0.008, -0.005, 1.0),
    true_plane_offset_mm: float | None = None,
    spot_sigma_px: float = 9.0,
    spot_peak_intensity: float = 135.0,
    occlude_quadrants: Sequence[str] = (),
    on_shift_px: tuple[float, float] = (0.0, 0.0),
    force_spot_uv_px: tuple[float, float] | None = None,
    noise_seed: int = 42,
) -> dict[str, Any]:
    """Generate realistic synthetic OFF/ON frames of a ChArUco target + central receiver + NIR spot.

    Used strictly for offline unit tests and synthetic replay verification (never pretends to be real capture).
    """
    rng = np.random.default_rng(noise_seed)
    board, _ = build_charuco_board(board_cfg)
    board_w_mm = board_cfg.squares_x * board_cfg.square_mm
    board_h_mm = board_cfg.squares_y * board_cfg.square_mm

    # Render clean high-res ChArUco texture (4 px/mm)
    tex_scale = 4
    tex_w = int(round(board_w_mm * tex_scale))
    tex_h = int(round(board_h_mm * tex_scale))
    tex = board.generateImage((tex_w, tex_h), marginSize=0, borderBits=1)

    # Overlay central matte paper / blank receiver zone
    x0, y0, x1, y1 = board_cfg.receiver_zone_norm
    rx0, ry0 = int(round(x0 * tex_w)), int(round(y0 * tex_h))
    rx1, ry1 = int(round(x1 * tex_w)), int(round(y1 * tex_h))
    cv2.rectangle(tex, (rx0, ry0), (rx1, ry1), 115, thickness=-1)
    cv2.rectangle(tex, (rx0, ry0), (rx1, ry1), 95, thickness=3)

    # Optionally occlude corner quadrants for negative testing
    for q in occlude_quadrants:
        qx0 = 0 if "L" in q else tex_w // 2
        qx1 = tex_w // 2 if "L" in q else tex_w
        qy0 = 0 if "T" in q else tex_h // 2
        qy1 = tex_h // 2 if "T" in q else tex_h
        cv2.rectangle(tex, (qx0, qy0), (qx1, qy1), 120, thickness=-1)

    # Build board pose in cam0 frame: board center at board_center_cam0_mm, facing -Z (toward camera)
    yaw_r, pitch_r = math.radians(board_tilt_deg[0]), math.radians(board_tilt_deg[1])
    Ry = np.array([[math.cos(yaw_r), 0, math.sin(yaw_r)], [0, 1, 0], [-math.sin(yaw_r), 0, math.cos(yaw_r)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(pitch_r), -math.sin(pitch_r)], [0, math.sin(pitch_r), math.cos(pitch_r)]])
    R_cb_cam0 = Ry @ Rx
    center_c0 = np.asarray(board_center_cam0_mm, dtype=np.float64).reshape(3)
    # Board local origin (0,0,0) is top-left corner; center is (board_w/2, board_h/2, 0)
    t_cb_cam0 = center_c0 - R_cb_cam0 @ np.array([board_w_mm * 0.5, board_h_mm * 0.5, 0.0])
    n_toward_cam0 = R_cb_cam0[:, 2]
    if float(np.dot(n_toward_cam0, -center_c0)) < 0.0:
        n_toward_cam0 = -n_toward_cam0

    offset_actual = board_cfg.effective_offset_mm if true_plane_offset_mm is None else float(true_plane_offset_mm)
    p_recv_cam0 = t_cb_cam0 + offset_actual * n_toward_cam0

    # True 3D intersection of optical axis with actual receiver plane
    axis_dir = np.asarray(true_axis_dir_cam0, dtype=np.float64).reshape(3)
    axis_dir /= np.linalg.norm(axis_dir)
    spot_true_cam0 = intersect_line_with_plane(true_axis_origin_cam0_mm, axis_dir, p_recv_cam0, n_toward_cam0)

    def _warp_for_cam(cam_id: str, shift_px: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        intr = _get_cam_intrinsics(calib, cam_id)
        w_img, h_img = int(intr.resolution[0]), int(intr.resolution[1])
        # Board 4 outer corners in cam0 -> target cam
        corners_b = np.array(
            [[0, 0, 0], [board_w_mm, 0, 0], [board_w_mm, board_h_mm, 0], [0, board_h_mm, 0]],
            dtype=np.float64,
        )
        corners_c0 = (R_cb_cam0 @ corners_b.T).T + t_cb_cam0.reshape(1, 3)
        corners_c = np.array(
            [transform_point_between_cameras(pt, "cam0", cam_id, calib) for pt in corners_c0],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(corners_c, np.zeros(3), np.zeros(3), intr.K, intr.dist_coeffs)
        dst_pts = proj.reshape(4, 2).astype(np.float32) + np.array(shift_px, dtype=np.float32)
        src_pts = np.array([[0, 0], [tex_w, 0], [tex_w, tex_h], [0, tex_h]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        bg = rng.normal(42.0, 2.0, size=(h_img, w_img)).clip(0, 255).astype(np.uint8)
        warped = cv2.warpPerspective(tex, H, (w_img, h_img), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(tex, 255), H, (w_img, h_img), flags=cv2.INTER_NEAREST)
        # Scale board contrast so ChArUco markers stay crisp while matte paper is ~105 (headroom for NIR spot)
        board_shaded = np.clip(warped.astype(np.float32) * 0.62 + 12.0, 0, 255).astype(np.uint8)
        out = np.where(mask > 128, board_shaded, bg)
        return out

    spot_off = _warp_for_cam(spot_camera, (0.0, 0.0))
    spot_on = _warp_for_cam(spot_camera, on_shift_px).astype(np.float32)

    # Project true 3D spot onto spot_camera and paint Gaussian NIR spot
    spot_intr = _get_cam_intrinsics(calib, spot_camera)
    spot_c = transform_point_between_cameras(spot_true_cam0, "cam0", spot_camera, calib)
    uv_true, _ = cv2.projectPoints(spot_c.reshape(1, 3), np.zeros(3), np.zeros(3), spot_intr.K, spot_intr.dist_coeffs)
    u_s, v_s = float(uv_true.reshape(2)[0]), float(uv_true.reshape(2)[1])
    if force_spot_uv_px is not None:
        u_s, v_s = float(force_spot_uv_px[0]), float(force_spot_uv_px[1])

    h_s, w_s = spot_on.shape[:2]
    rad = int(math.ceil(4.5 * spot_sigma_px))
    x_min, x_max = max(0, int(u_s) - rad), min(w_s, int(u_s) + rad + 1)
    y_min, y_max = max(0, int(v_s) - rad), min(h_s, int(v_s) + rad + 1)
    if x_max > x_min and y_max > y_min:
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
        gauss = spot_peak_intensity * np.exp(-((xx - u_s) ** 2 + (yy - v_s) ** 2) / (2.0 * spot_sigma_px ** 2))
        spot_on[y_min:y_max, x_min:x_max] += gauss
    spot_on_u8 = np.clip(spot_on, 0.0, 255.0).astype(np.uint8)

    pose_off = spot_off if pose_camera == spot_camera else _warp_for_cam(pose_camera, (0.0, 0.0))
    pose_on = spot_on_u8 if pose_camera == spot_camera else _warp_for_cam(pose_camera, on_shift_px)

    return {
        "off_img": spot_off,
        "on_img": spot_on_u8,
        "pose_off_img": pose_off,
        "pose_on_img": pose_on,
        "true_spot_cam0_mm": spot_true_cam0.tolist(),
        "true_spot_uv_px": [u_s, v_s],
    }


def select_auto_exposure_bracket(
    grab_fn: Any,
    set_exposure_fn: Any,
    *,
    receiver_poly_px: np.ndarray,
    start_exposure: int,
    min_exposure: int = 16,
    max_steps: int = 6,
    settle_fn: Any = None,
    qc: QualityConfig | None = None,
) -> dict[str, Any]:
    """Auto-step camera exposure down when NIR spot is overexposed; always restores start_exposure.

    grab_fn() -> (img: np.ndarray, meta: FrameMetadata)
    set_exposure_fn(new_exposure: int) -> int (applied exposure)
    """
    qc = qc or QualityConfig()
    poly = np.asarray(receiver_poly_px, dtype=np.float64).reshape(-1, 2)
    poly_i32 = np.round(poly).astype(np.int32)

    steps: list[dict[str, Any]] = []
    cur_exp = max(int(min_exposure), int(start_exposure))
    chosen_img = None
    chosen_meta = None
    high_exp_on_img = None
    changed_exp = False

    try:
        for step_idx in range(max(1, int(max_steps))):
            img, meta = grab_fn()
            if step_idx == 0:
                high_exp_on_img = img
            gray = _to_gray(img)
            h, w = gray.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, poly_i32, 255)
            zone_vals = gray[mask > 0]
            sat_pixels = int(np.count_nonzero(zone_vals >= qc.sat_pixel_level))
            # Check bright core area above median + 25 for fraction estimate
            bg_med = float(np.median(zone_vals)) if zone_vals.size else 0.0
            bright_px = int(np.count_nonzero(zone_vals >= max(bg_med + 25.0, 120.0)))
            sat_fraction = float(sat_pixels) / float(max(1, bright_px))
            overexposed = (sat_pixels > qc.max_sat_pixels) or (bright_px > 0 and sat_fraction > qc.max_sat_fraction)

            rec = {
                "step": step_idx,
                "exposure": int(meta.exposure if meta.exposure is not None else cur_exp),
                "sat_pixels": sat_pixels,
                "sat_fraction": round(sat_fraction, 4),
                "overexposed": bool(overexposed),
                "chosen": False,
            }
            steps.append(rec)
            chosen_img, chosen_meta = img, meta

            if not overexposed:
                rec["chosen"] = True
                break
            next_exp = max(int(min_exposure), cur_exp // 2)
            if next_exp >= cur_exp or step_idx + 1 >= max_steps:
                rec["chosen"] = True
                break
            applied = int(set_exposure_fn(next_exp))
            changed_exp = True
            cur_exp = applied if applied > 0 else next_exp
            if settle_fn is not None:
                settle_fn()
    finally:
        if changed_exp:
            try:
                set_exposure_fn(int(start_exposure))
                if settle_fn is not None:
                    settle_fn()
            except Exception:
                pass

    return {
        "ok": chosen_img is not None and not steps[-1]["overexposed"],
        "on_img": chosen_img,
        "on_meta": chosen_meta,
        "high_exp_on_img": high_exp_on_img,
        "bracket_steps": steps,
        "start_exposure": int(start_exposure),
        "final_exposure": int(steps[-1]["exposure"]) if steps else int(start_exposure),
    }
