"""Offline face identity profiles and fail-closed, per-stream matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Iterable, Protocol, runtime_checkable

import cv2
import numpy as np


_SIZE = (112, 112)
_POSES = ("front", "left", "right")
_ANCHORS = np.array([0, 1, 2, 3, 6, 9, 10])
# In image order, from the OpenCV SFace reference.
_REFERENCE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32,
)
_SWITCH_MESSAGE = "检测到新面孔，已切回安全模式"


@runtime_checkable
class FaceEmbedder(Protocol):
    backend_id: str
    version: str
    fingerprint: str
    input_size: tuple[int, int]
    embedding_dim: int

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Return a one-dimensional, unit-length float32 embedding."""
        ...


def _pose(yaw_deg: float) -> str | None:
    if not math.isfinite(yaw_deg) or abs(yaw_deg) > 60:
        return None
    if abs(yaw_deg) <= 20:
        return "front"
    return "left" if yaw_deg > 0 else "right"


def _reference(yaw_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    reference = _REFERENCE.copy()
    reference[:, 0] = 56 + (reference[:, 0] - 56) * math.cos(yaw)
    # The nose projects farther from the face plane than the eyes and mouth.
    reference[2, 0] += 12 * math.sin(yaw)
    return reference


def align_face_crop(
    image_bgr: np.ndarray,
    points_15_px: np.ndarray,
    *,
    output_size: tuple[int, int] = _SIZE,
    yaw_deg: float = 0.0,
) -> tuple[np.ndarray, float] | None:
    points = np.asarray(points_15_px, dtype=np.float32)
    if (points.ndim != 2 or points.shape[0] < 15 or points.shape[1] != 2
            or image_bgr.ndim != 3 or image_bgr.shape[2] != 3
            or image_bgr.dtype != np.uint8 or not image_bgr.size
            or _pose(yaw_deg) is None or min(output_size) <= 0):
        return None
    eyes = (points[[0, 2]] + points[[1, 3]]) * 0.5
    order = [1, 0] if eyes[0, 0] > eyes[1, 0] else [0, 1]
    anchors = np.vstack((eyes[order], points[6], points[[9, 10]][order]))
    height, width = image_bgr.shape[:2]
    observed = points[_ANCHORS]
    if (not np.isfinite(observed).all() or (observed < 0).any()
            or (observed >= [width, height]).any()
            or np.linalg.norm(anchors[1] - anchors[0]) < 8):
        return None
    target = _reference(yaw_deg)
    matrix, _ = cv2.estimateAffinePartial2D(anchors, target, method=cv2.LMEDS)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    errors = np.linalg.norm(anchors @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    residual = float(np.sqrt(np.mean(errors ** 2)))
    if residual > 5.0 or errors.max() > 8.0:
        return None
    matrix *= (np.asarray(output_size) / 112)[:, None]
    return cv2.warpAffine(image_bgr, matrix, output_size, borderMode=cv2.BORDER_REFLECT_101), residual


def _unit(vector: np.ndarray, dim: int) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (dim,) or not np.isfinite(vector).all():
        raise ValueError("Invalid face embedding")
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid face embedding norm")
    return vector / norm


def _check_crop(crop: np.ndarray) -> None:
    if crop.shape != (112, 112, 3) or crop.dtype != np.uint8:
        raise ValueError("Expected a 112 × 112 uint8 BGR face crop")


def _uniform_lbp_table() -> np.ndarray:
    codes = np.arange(256)
    bits = (codes[:, None] >> np.arange(8)) & 1
    transitions = (bits != np.roll(bits, 1, axis=1)).sum(axis=1)
    return np.where(transitions <= 2, bits.sum(axis=1), 9).astype(np.uint8)


class BuiltinLbpHogEmbedder:
    backend_id = "builtin_lbp_hog"
    version = "1"
    fingerprint = "builtin_lbp_hog:1"
    input_size = _SIZE

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._hog = cv2.HOGDescriptor((64, 64), (16, 16), (16, 16), (8, 8), 9)
        self.embedding_dim = 160 + self._hog.getDescriptorSize()
        self._lbp = _uniform_lbp_table()
        cells = np.arange(4).repeat(16)
        self._cell_offsets = 10 * (cells[:, None] * 4 + cells[None, :])

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        _check_crop(aligned_bgr)
        gray = cv2.cvtColor(cv2.resize(aligned_bgr, (64, 64), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if int(gray.max()) - int(gray.min()) < 8:
            raise ValueError("Insufficient face texture")
        gray = self._clahe.apply(gray)
        padded = np.pad(gray, 1, mode="edge")
        codes = np.zeros_like(gray)
        neighbors = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
        for bit, (row, col) in enumerate(neighbors):
            codes |= (padded[row:row + 64, col:col + 64] >= gray) * np.uint8(1 << bit)
        bins = self._cell_offsets + self._lbp[codes]
        hist = np.bincount(bins.ravel(), minlength=160).astype(np.float32).reshape(16, 10)
        hist /= np.linalg.norm(hist, axis=1, keepdims=True)
        lbp = hist.ravel() * 0.25
        hog = _unit(self._hog.compute(gray).ravel(), self.embedding_dim - 160)
        return _unit(np.concatenate((lbp * 0.5, hog)), self.embedding_dim)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class OnnxFaceEmbedder:
    """Load a local ONNX asset with the same aligned crop contract as the builtin."""

    version = "1"
    input_size = _SIZE

    def __init__(self, model_path: Path | str | None = None, *, models_dir: Path | str = "models"):
        if model_path is None:
            candidates = (Path(models_dir) / name for name in
                          ("mobilefacenet.onnx", "face_recognition_sface.onnx"))
            path = next((candidate for candidate in candidates if candidate.is_file()), None)
        else:
            path = Path(model_path)
        self._fallback = None
        self._recognizer = None
        if path is None or not path.is_file():
            self._fallback = BuiltinLbpHogEmbedder()
            self.backend_id = self._fallback.backend_id
            self.fingerprint = self._fallback.fingerprint
            self.embedding_dim = self._fallback.embedding_dim
            return
        self._sface = path.stem.startswith("face_recognition_sface")
        self.backend_id = "onnx_sface" if self._sface else "onnx_mobilefacenet"
        self.fingerprint = _sha256(path)
        try:
            import onnxruntime as ort
        except ImportError:
            if not self._sface:
                raise
            self._recognizer = cv2.FaceRecognizerSF.create(str(path), "")
        else:
            self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
        self.embedding_dim = self._infer(np.zeros((112, 112, 3), dtype=np.uint8)).size

    def _infer(self, aligned_bgr: np.ndarray) -> np.ndarray:
        if self._recognizer is not None:
            return self._recognizer.feature(aligned_bgr).ravel()
        rgb = aligned_bgr[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        # Stock SFace includes preprocessing in its graph and expects raw RGB.
        tensor = rgb if self._sface else (rgb - 127.5) / 128.0
        return self._session.run(None, {self._input_name: tensor})[0].ravel()

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        _check_crop(aligned_bgr)
        if self._fallback is not None:
            return self._fallback.embed(aligned_bgr)
        return _unit(self._infer(aligned_bgr), self.embedding_dim)


# Include virtual eye centers derived exclusively from the observed canthi.
_PAIRS = np.array([[0, 1], [2, 3], [0, 2], [7, 8], [9, 10], [13, 14],
                   [4, 5], [5, 6], [4, 11], [6, 11], [11, 12], [6, 12]])
_RATIO_COUNT = len(_PAIRS)
_GEOMETRY_SIGMA = np.array([0.08] * _RATIO_COUNT + [3.5, 3.5], dtype=np.float32)


def extract_geometry_signature(
    points_15_px: np.ndarray, valid_mask: np.ndarray, *, xyz_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    points = np.asarray(points_15_px, dtype=np.float32)
    mask = np.asarray(valid_mask, dtype=bool)
    if points.ndim != 2 or mask.ndim != 1:
        return None
    points, mask = points[:15], mask[:15]
    if points.shape != (15, 2) or mask.shape != (15,):
        return None
    observed = mask & np.isfinite(points).all(axis=1)
    signature = np.zeros(len(_GEOMETRY_SIGMA), dtype=np.float32)
    valid = np.zeros_like(signature, dtype=bool)
    valid[:_RATIO_COUNT] = observed[_PAIRS].all(axis=1)
    # Horizontal proportions use the eye span and vertical ones use face height
    # so a shared axis cancels scale and much of its foreshortening.
    eye_delta = (points[0] + points[1] - points[2] - points[3]) * 0.5
    eye_span = float(np.linalg.norm(eye_delta))
    height = float(np.linalg.norm(points[4] - points[12]))
    valid[:6] &= observed[:4].all() and eye_span > 1e-6
    valid[6:_RATIO_COUNT] &= observed[[4, 12]].all() and height > 1e-6
    indices = np.flatnonzero(valid)
    pairs = _PAIRS[indices]
    signature[indices] = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    signature[indices] /= np.where(indices < 6, eye_span, height)
    if xyz_3d is not None:
        xyz = np.asarray(xyz_3d, dtype=np.float32)
        if xyz.ndim == 2 and xyz.shape[0] >= 15 and xyz.shape[1] == 3:
            xyz = xyz[:15]
            stereo = observed & np.isfinite(xyz).all(axis=1)
            if stereo[:4].all():
                signature[-2] = np.linalg.norm((xyz[0] + xyz[1] - xyz[2] - xyz[3]) * 0.5)
                valid[-2] = signature[-2] > 0
            if stereo[[4, 12]].all():
                signature[-1] = np.linalg.norm(xyz[4] - xyz[12])
                valid[-1] = signature[-1] > 0
    valid &= np.isfinite(signature)
    signature[~valid] = 0
    return (signature, valid) if valid.any() else None


def geometry_similarity(sig_a, mask_a, sig_b, mask_b) -> float:
    shared = np.asarray(mask_a, dtype=bool) & np.asarray(mask_b, dtype=bool)
    if not shared.any():
        return 0.0
    delta = (np.asarray(sig_a)[shared] - np.asarray(sig_b)[shared]) / _GEOMETRY_SIGMA[shared]
    return float(np.exp(-0.5 * np.mean(delta ** 2)))


@dataclass(frozen=True)
class FaceIdentitySample:
    image_bgr: np.ndarray
    points_15_px: np.ndarray
    valid_mask: np.ndarray
    yaw_deg: float = 0.0
    xyz_3d: np.ndarray | None = None
    multi_face: bool = False


def _subject_dir(output_root: Path | str, subject_id: str) -> Path:
    if not isinstance(subject_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", subject_id):
        raise ValueError("Invalid subject ID")
    root = Path(output_root) / "profiles"
    directory = root / subject_id
    if root.is_symlink() or directory.is_symlink():
        raise ValueError("Invalid profile directory")
    return directory


def _observed_anchors(valid_mask: np.ndarray) -> bool:
    valid = np.asarray(valid_mask, dtype=bool)
    return valid.ndim == 1 and valid.size >= 15 and bool(valid[_ANCHORS].all())


def enroll_face_identity(
    subject_id: str,
    samples: Iterable[FaceIdentitySample],
    output_root: Path | str,
    *,
    embedder: FaceEmbedder | None = None,
    bind_skull: bool = True,
) -> dict:
    """Replace the subject's face enrollment with usable frames from this capture."""
    directory = _subject_dir(output_root, subject_id)
    backend = embedder if embedder is not None else BuiltinLbpHogEmbedder()
    if backend.input_size != _SIZE:
        raise ValueError("Face embedder must accept a 112 × 112 crop")
    buckets: dict[str, list] = {pose: [] for pose in _POSES}
    geometries = []
    for sample in samples:
        pose = _pose(sample.yaw_deg)
        if pose is None or sample.multi_face or not _observed_anchors(sample.valid_mask):
            continue
        if len(buckets[pose]) >= 6:
            continue
        aligned = align_face_crop(sample.image_bgr, sample.points_15_px, yaw_deg=sample.yaw_deg)
        if aligned is None:
            continue
        try:
            vector = _unit(backend.embed(aligned[0]), backend.embedding_dim)
        except (ValueError, cv2.error):
            continue
        buckets[pose].append(vector.tolist())
        geometry = extract_geometry_signature(sample.points_15_px, sample.valid_mask, xyz_3d=sample.xyz_3d)
        if geometry is not None:
            geometries.append(geometry)
    if not any(buckets.values()):
        raise ValueError("No usable face enrollment frames")

    signature = np.zeros(len(_GEOMETRY_SIGMA), dtype=np.float32)
    mask = np.zeros_like(signature, dtype=bool)
    if geometries:
        values, observed = map(np.stack, zip(*geometries))
        mask = observed.any(axis=0)
        for index in np.flatnonzero(mask):
            signature[index] = np.median(values[observed[:, index], index])
    payload = dict(
        schema_version=1,
        subject_id=subject_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        backend_id=backend.backend_id,
        backend_fingerprint=backend.fingerprint,
        geometry_signature=signature.tolist(),
        geometry_mask=mask.tolist(),
        pose_buckets=buckets,
    )
    skull = directory / "skull_template.json"
    if bind_skull and skull.is_file():
        payload["skull_template_sha256"] = _sha256(skull)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
            os.fchmod(handle.fileno(), 0o600)
            json.dump(payload, handle, separators=(",", ":"), allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(directory / "faceid.json")
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return payload


def load_face_identity(output_root: Path | str, subject_id: str) -> dict | None:
    """Return a validated enrollment, or None for missing or unusable profiles."""
    try:
        directory = _subject_dir(output_root, subject_id)
        path = directory / "faceid.json"
        if path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["schema_version"] != 1 or payload["subject_id"] != subject_id:
            return None
        created = datetime.fromisoformat(payload["created_at"])
        if created.utcoffset() != timezone.utc.utcoffset(created):
            return None
        if not all(isinstance(payload[key], str) and payload[key]
                   for key in ("backend_id", "backend_fingerprint")):
            return None
        if "skull_template_sha256" in payload and (
            payload["skull_template_sha256"] != _sha256(directory / "skull_template.json")
        ):
            return None
        geometry = np.asarray(payload["geometry_signature"], dtype=np.float32)
        mask = np.asarray(payload["geometry_mask"])
        if (geometry.shape != _GEOMETRY_SIGMA.shape or not np.isfinite(geometry).all()
                or mask.shape != geometry.shape or mask.dtype != np.bool_):
            return None
        buckets = payload["pose_buckets"]
        if set(buckets) != set(_POSES):
            return None
        dimension = None
        for pose in _POSES:
            exemplars = buckets[pose]
            if not isinstance(exemplars, list) or len(exemplars) > 6:
                return None
            for exemplar in exemplars:
                vector = np.asarray(exemplar, dtype=np.float32)
                if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                    return None
                if not math.isclose(float(np.linalg.norm(vector)), 1.0, abs_tol=1e-4):
                    return None
                if dimension is not None and dimension != vector.size:
                    return None
                dimension = vector.size
        return payload if dimension is not None else None
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def list_face_identities(output_root: Path | str) -> list[dict]:
    root = Path(output_root) / "profiles"
    if not root.is_dir() or root.is_symlink():
        return []
    profiles = (load_face_identity(output_root, directory.name) for directory in sorted(root.iterdir()))
    return [profile for profile in profiles if profile is not None]


@dataclass(frozen=True)
class FaceIdentityResult:
    enabled: bool
    state: str
    matched_subject_id: str | None
    confidence: float
    active_subject_id: str | None
    should_switch: bool
    should_unload: bool
    backend_id: str
    message: str

    @property
    def recommended_subject_id(self) -> str | None:
        return self.matched_subject_id if self.state == "RECOGNIZED" else None

    def to_dict(self) -> dict:
        return asdict(self)


class FaceIdentityMatcher:
    """Keep one matcher per camera stream and serialize calls on that stream."""

    def __init__(
        self,
        output_root: Path | str,
        *,
        embedder: FaceEmbedder | None = None,
        auto_recognize: bool = True,
        pinned_subject_id: str | None = None,
        geometry_threshold: float = 0.72,
        appearance_threshold: float | None = None,
        appearance_only_threshold: float | None = None,
        mismatch_threshold: float = 0.65,
        runner_up_margin: float = 0.06,
        mismatch_frames: int = 1,
    ) -> None:
        self.embedder = embedder if embedder is not None else BuiltinLbpHogEmbedder()
        builtin = self.embedder.backend_id == BuiltinLbpHogEmbedder.backend_id
        self.appearance_threshold = (0.80 if builtin else 0.72) if appearance_threshold is None else appearance_threshold
        self.appearance_only_threshold = (0.88 if builtin else 0.78) if appearance_only_threshold is None else appearance_only_threshold
        self.geometry_threshold = geometry_threshold
        self.mismatch_threshold = mismatch_threshold
        self.runner_up_margin = runner_up_margin
        if (self.embedder.input_size != _SIZE or mismatch_frames not in (1, 2)
                or not 0.72 <= geometry_threshold <= 1
                or not 0.72 <= self.appearance_threshold <= self.appearance_only_threshold <= 1
                or not 0 <= mismatch_threshold <= 1 or not 0.06 <= runner_up_margin <= 1):
            raise ValueError("Invalid face matcher configuration")
        self.mismatch_frames = mismatch_frames
        self.output_root = Path(output_root)
        self.auto_recognize = auto_recognize
        self.pinned_subject_id = pinned_subject_id
        self.active_subject_id: str | None = None
        self._timestamp = -math.inf
        self._clear_candidate()
        self._mismatches = 0
        self.reload_gallery()

    def reload_gallery(self) -> None:
        self._clear_candidate()
        self._mismatches = 0
        gallery = []
        for profile in list_face_identities(self.output_root):
            if (profile["backend_id"] != self.embedder.backend_id
                    or profile["backend_fingerprint"] != self.embedder.fingerprint):
                continue
            vectors = profile["pose_buckets"]
            exemplar = next(bucket[0] for bucket in vectors.values() if bucket)
            if len(exemplar) == self.embedder.embedding_dim:
                gallery.append(profile)
        self._subjects = [profile["subject_id"] for profile in gallery]
        self._geometry = np.asarray([p["geometry_signature"] for p in gallery], dtype=np.float32)
        self._geometry_masks = np.asarray([p["geometry_mask"] for p in gallery], dtype=bool)
        self._pose_matrices = {}
        for pose in _POSES:
            rows, starts = [], []
            for profile in gallery:
                starts.append(len(rows))
                buckets = profile["pose_buckets"]
                rows.extend(buckets[pose] or [vector for bucket in buckets.values() for vector in bucket])
            self._pose_matrices[pose] = np.asarray(rows, dtype=np.float32), np.asarray(starts, dtype=np.intp)

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since = 0.0
        self._candidate_frames = 0

    def _result(
        self, state: str, *, matched: str | None = None, confidence: float = 0.0,
        unload: bool = False, switch: bool = False, message: str = "",
    ) -> FaceIdentityResult:
        if unload:
            self.active_subject_id = None
            self._mismatches = 0
            self._clear_candidate()
        return FaceIdentityResult(
            self.auto_recognize or self.pinned_subject_id is not None, state,
            matched, confidence, self.active_subject_id, switch, unload,
            self.embedder.backend_id, message,
        )

    def _scores(self, vector, pose, geometry):
        matrix, starts = self._pose_matrices[pose]
        appearance = np.clip(np.maximum.reduceat(np.einsum("ij,j->i", matrix, vector), starts), 0, 1)
        if geometry is None:
            return appearance, appearance >= self.appearance_only_threshold
        signature, mask = geometry
        shared = mask & self._geometry_masks
        counts = shared.sum(axis=1)
        delta = (self._geometry - signature) / _GEOMETRY_SIGMA
        similarity = np.exp(-0.5 * ((delta ** 2) * shared).sum(axis=1) / np.maximum(counts, 1))
        available = counts > 0
        scores = np.where(available, 0.45 * similarity + 0.55 * appearance, appearance)
        eligible = np.where(available,
                            (similarity >= self.geometry_threshold) & (appearance >= self.appearance_threshold),
                            appearance >= self.appearance_only_threshold)
        return scores, eligible

    def observe(
        self, image_bgr: np.ndarray, points_15_px: np.ndarray, valid_mask: np.ndarray,
        *, timestamp: float, yaw_deg: float = 0.0, xyz_3d: np.ndarray | None = None,
        multi_face: bool = False,
    ) -> FaceIdentityResult:
        if multi_face:
            return self._result("AMBIGUOUS", unload=True)
        if not self.auto_recognize and self.pinned_subject_id is None:
            self._clear_candidate()
            return self._result("DISABLED", unload=self.active_subject_id is not None)
        pose = _pose(yaw_deg)
        if pose is None or not _observed_anchors(valid_mask):
            return self._result("AMBIGUOUS", unload=True)
        aligned = align_face_crop(image_bgr, points_15_px, yaw_deg=yaw_deg)
        if aligned is None or not math.isfinite(timestamp):
            return self._result("AMBIGUOUS", unload=True)
        if timestamp < self._timestamp:
            return self._result("AMBIGUOUS", unload=True)
        independent = timestamp > self._timestamp
        self._timestamp = timestamp
        if not self._subjects:
            return self._result("UNKNOWN_FACE", unload=True)

        try:
            vector = _unit(self.embedder.embed(aligned[0]), self.embedder.embedding_dim)
        except Exception:
            # Injected runtimes can raise backend-specific inference errors.
            return self._result("AMBIGUOUS", unload=True)
        geometry = extract_geometry_signature(points_15_px, valid_mask, xyz_3d=xyz_3d)
        scores, eligible = self._scores(vector, pose, geometry)
        best = int(np.argmax(scores))
        subject = self._subjects[best]
        confidence = float(scores[best])
        allowed = self.pinned_subject_id is None or self.pinned_subject_id == subject
        separated = (len(scores) == 1
                     or confidence - float(np.partition(scores, -2)[-2]) >= self.runner_up_margin)
        if eligible[best] and allowed and separated and self.active_subject_id in (None, subject):
            self._mismatches = 0
            if self.active_subject_id == subject:
                return self._result("RECOGNIZED", matched=subject, confidence=confidence)
            if self._candidate != subject:
                self._clear_candidate()
                self._candidate = subject
                self._candidate_since = timestamp
            self._candidate_frames += independent
            if self._candidate_frames >= 3 and timestamp - self._candidate_since >= 0.25:
                self.active_subject_id = subject
                return self._result("RECOGNIZED", matched=subject, confidence=confidence, switch=True)
            return self._result("VERIFYING", matched=subject, confidence=confidence)

        self._clear_candidate()
        if self.active_subject_id is not None:
            if eligible[best] and not separated:
                return self._result("AMBIGUOUS", confidence=confidence, unload=True)
            active = self.active_subject_id
            hard_mismatch = (active not in self._subjects
                             or scores[self._subjects.index(active)] < self.mismatch_threshold)
            strong_competitor = subject != active and eligible[best] and separated
            self._mismatches += independent or self.mismatch_frames == 1
            unload = (self._mismatches >= self.mismatch_frames
                      or not (hard_mismatch or strong_competitor))
            return self._result("MISMATCH", confidence=confidence, unload=unload, message=_SWITCH_MESSAGE)
        if eligible[best] and allowed:
            return self._result("AMBIGUOUS", confidence=confidence, unload=True)
        return self._result("UNKNOWN_FACE", confidence=confidence, unload=True, message=_SWITCH_MESSAGE)
