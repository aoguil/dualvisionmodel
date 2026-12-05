"""All-angle (frontal, +/-90 deg profile, neck) 2D cues and head+neck stereo depth cloud."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from .calibration import StereoCalibration, sampson_errors_px, undistort_pixels
from .capture import StereoFramePair

DEFAULT_POSE_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets/models/pose_landmarker_lite.task"
DEFAULT_SEGMENTER_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets/models/selfie_multiclass_256x256.tflite"

# MediaPipe SelfieMulticlass class IDs
SEG_BG = 0
SEG_HAIR = 1
SEG_BODY_SKIN = 2  # neck, shoulders, exposed body skin
SEG_FACE_SKIN = 3  # front + side face + ears
SEG_CLOTHES = 4
SEG_ACCESSORIES = 5

# MediaPipe PoseLandmarker upper-body indices usable up to +/-90 deg profile
POSE_ANCHOR_INDICES: dict[str, int] = {
    "nose_tip": 0,
    "left_eye_inner": 1,
    "left_eye_outer": 3,
    "right_eye_inner": 4,
    "right_eye_outer": 6,
    "left_ear_tragus": 7,
    "right_ear_tragus": 8,
    "mouth_left": 9,
    "mouth_right": 10,
    "shoulder_left": 11,
    "shoulder_right": 12,
}


@dataclass(frozen=True)
class HeadNeckSegmentation:
    """Per-view semantic masks separating head/face/ears, neck/skin, and hair."""

    category_map: np.ndarray
    face_skin_mask: np.ndarray
    neck_body_skin_mask: np.ndarray
    hair_mask: np.ndarray
    skin_only_mask: np.ndarray
    head_neck_fg_mask: np.ndarray


@dataclass(frozen=True)
class ProfileAnchors2D:
    """2D upper-body / profile head-and-ear anchors usable even when FaceMesh drops out."""

    points_px: dict[str, tuple[float, float]]
    confidence: dict[str, float]
    detected: bool


class HeadNeckSegmenter:
    """Wraps MediaPipe SelfieMulticlass 256x256 ImageSegmenter for full head+neck foreground."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path or os.environ.get("DUALVISION_SEG_MODEL", DEFAULT_SEGMENTER_MODEL_PATH)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image segmenter model missing at {path}")
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True,
        )
        self._segmenter = vision.ImageSegmenter.create_from_options(options)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._segmenter.close()

    def __enter__(self) -> HeadNeckSegmenter:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def segment(self, image_bgr: np.ndarray) -> HeadNeckSegmentation:
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
            raise ValueError("Segmentation expects a nonempty uint8 BGR image")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            res = self._segmenter.segment(mp_image)
        cat = res.category_mask.numpy_view().copy()
        if cat.ndim == 3:
            cat = cat[:, :, 0]
        if cat.shape[:2] != image_bgr.shape[:2]:
            cat = cv2.resize(cat, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        cat = cat.astype(np.uint8)
        face = cat == SEG_FACE_SKIN
        neck = cat == SEG_BODY_SKIN
        hair = cat == SEG_HAIR
        skin = face | neck
        fg = skin | hair
        return HeadNeckSegmentation(
            category_map=cat,
            face_skin_mask=face,
            neck_body_skin_mask=neck,
            hair_mask=hair,
            skin_only_mask=skin,
            head_neck_fg_mask=fg,
        )


class ProfilePoseDetector:
    """Wraps MediaPipe PoseLandmarker Lite for 0..+/-90 deg profile ear/eye/nose/shoulder cues."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path or os.environ.get("DUALVISION_POSE_MODEL", DEFAULT_POSE_MODEL_PATH)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Pose landmarker model missing at {path}")
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
        )
        self._detector = vision.PoseLandmarker.create_from_options(options)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._detector.close()

    def __enter__(self) -> ProfilePoseDetector:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def detect_view(self, image_bgr: np.ndarray) -> ProfileAnchors2D:
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
            raise ValueError("Pose detection expects a nonempty uint8 BGR image")
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            res = self._detector.detect(mp_image)
        if not res.pose_landmarks:
            return ProfileAnchors2D({}, {}, False)
        lms = res.pose_landmarks[0]
        pts: dict[str, tuple[float, float]] = {}
        confs: dict[str, float] = {}
        for name, idx in POSE_ANCHOR_INDICES.items():
            if idx >= len(lms):
                continue
            lm = lms[idx]
            u, v = float(lm.x * width), float(lm.y * height)
            if not (0.0 <= u < width and 0.0 <= v < height):
                continue
            vis = 1.0 if lm.visibility is None else float(lm.visibility)
            pres = 1.0 if lm.presence is None else float(lm.presence)
            score = min(vis, pres)
            if score >= 0.35:
                pts[name] = (u, v)
                confs[name] = float(np.clip(score, 0.0, 1.0))
        return ProfileAnchors2D(pts, confs, len(pts) >= 3)

    def detect_pair(self, pair: StereoFramePair) -> tuple[ProfileAnchors2D, ProfileAnchors2D]:
        return self.detect_view(pair.cam0.image_bgr), self.detect_view(pair.cam1.image_bgr)


def triangulate_named_anchors(
    view0: ProfileAnchors2D,
    view1: ProfileAnchors2D,
    calib: StereoCalibration,
    *,
    max_epipolar_err_px: float = 8.0,
    min_depth_mm: float = 80.0,
    max_depth_mm: float = 1800.0,
) -> dict[str, tuple[np.ndarray, float]]:
    """Triangulate named profile/neck anchors visible in both views."""
    if not view0.detected or not view1.detected:
        return {}
    shared = [name for name in view0.points_px if name in view1.points_px]
    if not shared:
        return {}
    p0 = np.asarray([view0.points_px[n] for n in shared], dtype=np.float64)
    p1 = np.asarray([view1.points_px[n] for n in shared], dtype=np.float64)
    u0 = undistort_pixels(p0, calib.cam0, normalized=True)
    u1 = undistort_pixels(p1, calib.cam1, normalized=True)
    rays0 = np.column_stack((u0, np.ones(len(shared))))
    rays1 = np.column_stack((u1, np.ones(len(shared))))
    undist0 = (rays0 @ calib.cam0.K.T)[:, :2]
    undist1 = (rays1 @ calib.cam1.K.T)[:, :2]
    epi_err = sampson_errors_px(calib.F, undist0, undist1)
    Xw = cv2.triangulatePoints(np.eye(3, 4), np.column_stack((calib.R, calib.T_mm)), u0.T, u1.T).T
    pts = np.divide(Xw[:, :3], Xw[:, 3:], out=np.zeros_like(Xw[:, :3]), where=np.abs(Xw[:, 3:]) > 1e-12)

    out: dict[str, tuple[np.ndarray, float]] = {}
    for i, name in enumerate(shared):
        xyz = pts[i]
        if not np.isfinite(xyz).all():
            continue
        if float(epi_err[i]) > max_epipolar_err_px:
            continue
        if not (min_depth_mm < float(xyz[2]) < max_depth_mm):
            continue
        z1 = float(xyz @ calib.R[2] + calib.T_mm[2])
        if not (min_depth_mm < z1 < max_depth_mm):
            continue
        conf = float(np.sqrt(view0.confidence[name] * view1.confidence[name])) / (1.0 + (float(epi_err[i]) / max_epipolar_err_px) ** 2)
        out[name] = (xyz.astype(np.float64), conf)
    return out


def extract_head_neck_stereo_cloud(
    pair: StereoFramePair,
    rectification: dict[str, Any],
    *,
    seg0: HeadNeckSegmentation | None = None,
    depth_center_mm: float = 480.0,
    depth_half_band_mm: float = 220.0,
    max_points: int = 4500,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute left/right-consistent SGBM 3D points across the full head, ears, and neck.

    Unlike the frontal-only SGBM mask, this keeps the entire semantic head+neck
    foreground (face skin + ears + neck skin, plus optional hair), filtered by a
    plausible head depth band around ``depth_center_mm``.
    Returns ``(points_cam0_mm (M, 3), labels (M,))``.
    """
    P1, P2 = rectification["P1"], rectification["P2"]
    if abs(P2[0, 3]) <= abs(P2[1, 3]):
        return np.empty((0, 3), np.float64), np.empty((0,), np.uint8)
    width, height = rectification["virtual_size"]
    R1 = rectification["R1"]

    z_min = max(120.0, float(depth_center_mm - depth_half_band_mm))
    z_max = float(depth_center_mm + depth_half_band_mm)
    # Disparity bounds from rectified projection matrices (T_rect_x = P2[0, 3] < 0 for baseline)
    disp_a = float((P1[0, 2] - P2[0, 2]) - P2[0, 3] / z_min)
    disp_b = float((P1[0, 2] - P2[0, 2]) - P2[0, 3] / z_max)
    margin = max(8, width // 64)
    minimum = int(np.floor(min(disp_a, disp_b))) - margin
    maximum = int(np.ceil(max(disp_a, disp_b))) + margin
    span = max(32, ((maximum - minimum + 15) // 16) * 16)
    if span > width // 2:
        span = max(32, ((width // 2) // 16) * 16)

    gray0 = cv2.cvtColor(pair.cam0.image_bgr, cv2.COLOR_BGR2GRAY)
    gray1 = cv2.cvtColor(pair.cam1.image_bgr, cv2.COLOR_BGR2GRAY)
    rect0 = cv2.remap(gray0, rectification["map0_x"], rectification["map0_y"], cv2.INTER_LINEAR)
    rect1 = cv2.remap(gray1, rectification["map1_x"], rectification["map1_y"], cv2.INTER_LINEAR)

    def _run_sgbm(left: np.ndarray, right: np.ndarray, start: int) -> np.ndarray:
        matcher = cv2.StereoSGBM_create(
            minDisparity=start,
            numDisparities=span,
            blockSize=5,
            P1=200,
            P2=800,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=60,
            speckleRange=2,
        )
        return matcher.compute(left, right).astype(np.float32) / 16.0

    d0 = _run_sgbm(rect0, rect1, minimum)
    d1 = _run_sgbm(rect1, rect0, -minimum - span + 1)

    if seg0 is not None:
        cat_rect = cv2.remap(
            seg0.category_map,
            rectification["map0_x"],
            rectification["map0_y"],
            cv2.INTER_NEAREST,
        )
        fg_mask = (cat_rect == SEG_FACE_SKIN) | (cat_rect == SEG_BODY_SKIN) | (cat_rect == SEG_HAIR)
    else:
        cat_rect = np.full((height, width), SEG_FACE_SKIN, dtype=np.uint8)
        fg_mask = (rect0 > 5) & (rect0 < 252)

    y, x = np.nonzero(fg_mask & (d0 >= minimum))
    if len(x) == 0:
        return np.empty((0, 3), np.float64), np.empty((0,), np.uint8)
    vx = np.rint(x - d0[y, x]).astype(int)
    in_img = (vx >= 0) & (vx < width)
    x, y, vx = x[in_img], y[in_img], vx[in_img]
    consistent = (d1[y, vx] >= -minimum - span + 1) & (np.abs(d0[y, x] + d1[y, vx]) <= 1.25)
    x, y = x[consistent], y[consistent]
    if len(x) == 0:
        return np.empty((0, 3), np.float64), np.empty((0,), np.uint8)

    xyzd = np.column_stack((x, y, d0[y, x], np.ones(len(x)))) @ rectification["Q"].T
    valid = np.isfinite(xyzd).all(axis=1) & (xyzd[:, 3] > 0)
    pts_cam0 = (xyzd[valid, :3] / xyzd[valid, 3:]) @ R1
    labels = cat_rect[y[valid], x[valid]]

    depth_ok = (pts_cam0[:, 2] >= z_min) & (pts_cam0[:, 2] <= z_max)
    pts_cam0, labels = pts_cam0[depth_ok], labels[depth_ok]
    if len(pts_cam0) > max_points:
        step = max(1, len(pts_cam0) // max_points)
        pts_cam0 = pts_cam0[::step][:max_points]
        labels = labels[::step][:max_points]
    return pts_cam0.astype(np.float64), labels.astype(np.uint8)
