"""Deterministic asymmetric stereo benchmark with explicit simulated observations."""
from __future__ import annotations

import cv2
import numpy as np

from .calibration import CameraIntrinsics, StereoCalibration, epipolar_matrices
from .canonical_assets import CANONICAL_MM_GENERIC, CANONICAL_TRIANGLES, GENERIC_EYE_SPAN_MM
from .capture import CameraFrame, FrameSource, StereoFramePair
from .landmarks import ViewLandmarks2D, landmarks_from_pixels
from .triangulation import project_cam0_points


def make_synthetic_calibration() -> StereoCalibration:
    """Known rig with native RV1126B sensor sizes and simulated optical parameters."""
    cam0 = CameraIntrinsics(
        "cam0_sc530ai", (2880, 1616), np.array([[2200., 0., 1440.], [0., 2200., 808.], [0., 0., 1.]]),
        np.array([-0.04, 0.02, 0., 0., 0.]), 0.0,
    )
    cam1 = CameraIntrinsics(
        "cam1_gc2093", (1920, 1080), np.array([[1550., 0., 960.], [0., 1550., 540.], [0., 0., 1.]]),
        np.array([0.03, -0.02, 0., 0., 0.]), 0.0,
    )
    R = cv2.Rodrigues(np.deg2rad(np.array([0.0, -4.0, 0.0])))[0]
    T = np.array([-100.0, 1.5, 4.0])
    E, F = epipolar_matrices(cam0.K, cam1.K, R, T)
    return StereoCalibration(cam0, cam1, R, T, E, F, float(np.linalg.norm(T)), 0.0, 0.0, source_mode="synthetic")


class SyntheticFrameSource(FrameSource):
    """Render a known head and return separately simulated pixel measurements.

    This benchmark exercises the geometric stages with controlled pixel noise.
    Real image detection is exercised by the image-only fixture and ADB paths.
    """

    def __init__(self, eye_span_mm: float = 94.0, seed: int = 41):
        if not np.isfinite(eye_span_mm) or not 55 <= eye_span_mm <= 130:
            raise ValueError("Synthetic eye span must be between 55 and 130 mm")
        self.calibration = make_synthetic_calibration()
        self.canonical_mm = CANONICAL_MM_GENERIC.astype(np.float64) * (eye_span_mm / GENERIC_EYE_SPAN_MM)
        self.rotation = np.diag([1.0, -1.0, -1.0])
        self.translation_mm = np.array([-20.0, 0.0, 480.0])
        self.points_cam0_mm = self.canonical_mm @ self.rotation.T + self.translation_mm
        self._truth = project_cam0_points(self.points_cam0_mm, self.calibration)
        self._rng = np.random.default_rng(seed)
        self._index = 0
        self._texture = self._rng.uniform(-16, 16, len(CANONICAL_TRIANGLES))

    def capture_pair(self, max_sync_delta_ms: float = 17.0) -> StereoFramePair:
        if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 3.0:
            raise ValueError("Synthetic pair uses a 3 ms timestamp delta")
        i = self._index
        self._index += 1
        points_cam1 = self.points_cam0_mm @ self.calibration.R.T + self.calibration.T_mm
        time_ms = 1000 + i * (1000 / 30)
        cam0 = CameraFrame(self.calibration.cam0.name, self._render(0, self.points_cam0_mm), time_ms, i)
        cam1 = CameraFrame(self.calibration.cam1.name, self._render(1, points_cam1), time_ms + 3.0, i)
        return StereoFramePair(i, cam0, cam1, 3.0, "synthetic")

    def observations(self, pair: StereoFramePair) -> tuple[ViewLandmarks2D, ViewLandmarks2D]:
        if pair.source_mode != "synthetic":
            raise ValueError("Synthetic observations require a synthetic pair")
        views = []
        for points, frame in zip(self._truth, (pair.cam0, pair.cam1)):
            measured = points + self._rng.normal(0, 0.12, points.shape)
            views.append(landmarks_from_pixels(measured, np.ones(468), frame.image_bgr.shape[1::-1], "synthetic_projection"))
        return views[0], views[1]

    def _render(self, camera_index: int, points_cam: np.ndarray) -> np.ndarray:
        camera = (self.calibration.cam0, self.calibration.cam1)[camera_index]
        width, height = camera.resolution
        image = np.full((height, width, 3), (157, 164, 177), np.uint8)
        triangles = CANONICAL_TRIANGLES
        polygon_px = np.rint(self._truth[camera_index][triangles] * 16).astype(np.int32)
        depths = points_cam[triangles, 2].mean(axis=1)
        v = self.canonical_mm[triangles]
        normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        light = np.abs(normal @ np.array([-0.2, 0.35, 0.90])) / np.maximum(np.linalg.norm(normal, axis=1), 1e-8)
        texture = (0.63 + 0.37 * light[:, None]) * np.array([146, 174, 220]) + self._texture[:, None]
        for k in np.argsort(-depths):
            cv2.fillConvexPoly(image, polygon_px[k], tuple(float(c) for c in texture[k]), shift=4)
        return cv2.GaussianBlur(image, (3, 3), 0.6)
