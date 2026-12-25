"""Host face landmark inference in the two native upright image coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .capture import StereoFramePair


LANDMARK_COUNT = 468
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets/models/face_landmarker.task"


@dataclass(frozen=True)
class ViewLandmarks2D:
    points_px: np.ndarray
    confidence: np.ndarray
    bbox_xyxy: tuple[float, float, float, float]
    detected: bool
    detector_backend: str
    multiple_faces: bool = False

    @classmethod
    def missing(cls, backend: str, *, multiple_faces: bool = False) -> ViewLandmarks2D:
        return cls(
            np.zeros((LANDMARK_COUNT, 2), np.float32), np.zeros(LANDMARK_COUNT, np.float32),
            (0.0, 0.0, 0.0, 0.0), False, backend, multiple_faces,
        )


def landmarks_from_pixels(points_px: np.ndarray, confidence: np.ndarray, size: tuple[int, int], backend: str) -> ViewLandmarks2D:
    points = np.asarray(points_px, dtype=np.float32)
    quality = np.asarray(confidence, dtype=np.float32).copy()
    width, height = size
    if points.shape != (LANDMARK_COUNT, 2) or quality.shape != (LANDMARK_COUNT,):
        raise ValueError("A landmark view needs 468 pixel positions and confidences")
    valid = np.isfinite(points).all(axis=1) & np.isfinite(quality)
    valid &= (points >= 0).all(axis=1) & (points < (width, height)).all(axis=1)
    quality = np.where(valid, np.clip(quality, 0, 1), 0).astype(np.float32)
    if not np.any(quality > 0):
        return ViewLandmarks2D.missing(backend)
    visible = points[quality > 0]
    bbox = (*map(float, visible.min(axis=0)), *map(float, visible.max(axis=0)))
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        return ViewLandmarks2D.missing(backend)
    return ViewLandmarks2D(points, quality, bbox, True, backend)


class DualViewLandmarkDetector:
    """MediaPipe Tasks Face Landmarker. Rejects frames with ambiguous face identity."""

    backend = "mediapipe_tasks"

    def __init__(self, model_path: str | Path | None = None, *, proposal_confidence: float = .5) -> None:
        path = Path(model_path or os.environ.get("DUALVISION_FACE_MODEL", DEFAULT_MODEL_PATH)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Face Landmarker model missing at {path}; use --model or DUALVISION_FACE_MODEL")
        import mediapipe as mp

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=2,
            min_face_detection_confidence=proposal_confidence,
            min_face_presence_confidence=0.5,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._detector.close()

    def __enter__(self) -> DualViewLandmarkDetector:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def detect_view(
        self, image_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None,
    ) -> ViewLandmarks2D:
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
            raise ValueError("Face detection expects a nonempty uint8 BGR image")
        height, width = image_bgr.shape[:2]
        x0, y0, x1, y1 = roi_xyxy if roi_xyxy is not None else (0, 0, width, height)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Face ROI must lie inside the image")
        rgb = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            result = self._detector.detect(mp_image)
        if len(result.face_landmarks) > 1:
            return ViewLandmarks2D.missing(self.backend, multiple_faces=True)
        if not result.face_landmarks or len(result.face_landmarks[0]) < LANDMARK_COUNT:
            return ViewLandmarks2D.missing(self.backend)

        landmarks = result.face_landmarks[0][:LANDMARK_COUNT]
        points = np.asarray([(lm.x * (x1 - x0) + x0, lm.y * (y1 - y0) + y0) for lm in landmarks])
        # This model does not emit calibrated per-vertex visibility scores.
        # The stereo confidence is refined using cross-view geometry.
        confidence = np.ones(LANDMARK_COUNT, np.float32)
        for i, landmark in enumerate(landmarks):
            for value in (landmark.visibility, landmark.presence):
                if value is not None:
                    confidence[i] = min(confidence[i], value)
        return landmarks_from_pixels(points, confidence, (width, height), self.backend)

    def _detect_multiscale(self, image: np.ndarray) -> ViewLandmarks2D:
        first = self.detect_view(image)
        if not first.detected:
            return first
        width, height = image.shape[1::-1]
        x0, y0, x1, y1 = first.bbox_xyxy
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        span = max(x1 - x0, y1 - y0)
        views = []
        for factor in (1.4, 1.6, 1.8):
            r = span * factor / 2
            box = (max(0, int(cx - r)), max(0, int(cy - r)), min(width, int(cx + r)), min(height, int(cy + r)))
            view = self.detect_view(image, box)
            if view.detected:
                views.append(view)
        if len(views) < 2:
            return first
        samples = np.stack([v.points_px for v in views])
        points = np.median(samples, axis=0)
        spread = np.median(np.linalg.norm(samples - points, axis=2), axis=0)
        confidence = np.min([v.confidence for v in views], axis=0) / (1 + (spread / max(2.0, span / 100)) ** 2)
        return landmarks_from_pixels(points, confidence, (width, height), self.backend)

    def detect_pair(self, pair: StereoFramePair) -> tuple[ViewLandmarks2D, ViewLandmarks2D]:
        return self._detect_multiscale(pair.cam0.image_bgr), self._detect_multiscale(pair.cam1.image_bgr)


class LandmarkObservationReplay:
    """Load explicit 2D observations for fixture pairs without accessing reference 3D geometry."""

    def __init__(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "dualvision_landmark_observations_v1":
            raise ValueError("Unsupported landmark observation schema")
        self.resolutions = tuple(tuple(size) for size in data["resolutions"])
        records = data["pairs"]
        self.records = {record["pair_id"]: record for record in records}
        if not records or len(self.records) != len(records):
            raise ValueError("Observation replay requires unique stereo pair IDs")

    def detect_pair(self, pair: StereoFramePair) -> tuple[ViewLandmarks2D, ViewLandmarks2D]:
        if pair.source_mode != "fixture":
            raise ValueError("Landmark observation replay requires a fixture frame pair")
        record = self.records.get(pair.pair_id)
        if record is None:
            raise ValueError(f"Missing landmark observations for pair {pair.pair_id}")
        frames = (pair.cam0, pair.cam1)
        if tuple(f.image_bgr.shape[1::-1] for f in frames) != self.resolutions:
            raise ValueError(f"Replay resolution disagrees for pair {pair.pair_id}")
        timestamps = np.asarray(record["timestamps_ms"], np.float64)
        if timestamps.shape != (2,) or not np.allclose(timestamps, [f.timestamp_ms for f in frames], rtol=0, atol=0.001):
            raise ValueError(f"Replay timestamps disagree for pair {pair.pair_id}")
        views = []
        for key, size in zip(("cam0", "cam1"), self.resolutions):
            data = record[key]
            points, conf = np.asarray(data["points_px"]), np.asarray(data["confidence"])
            if not np.isfinite(points).all() or not np.isfinite(conf).all() or not ((conf >= 0) & (conf <= 1)).all():
                raise ValueError(f"Invalid {key} replay coordinates or confidence for pair {pair.pair_id}")
            views.append(landmarks_from_pixels(points, conf, size, "replayed_observations"))
        return views[0], views[1]


def detect_dual_view_landmarks(
    pair: StereoFramePair, detector: DualViewLandmarkDetector | None = None,
) -> tuple[ViewLandmarks2D, ViewLandmarks2D]:
    if detector is not None:
        return detector.detect_pair(pair)
    with DualViewLandmarkDetector() as default:
        return default.detect_pair(pair)
