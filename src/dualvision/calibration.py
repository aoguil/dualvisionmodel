"""Metric calibration for an upright stereo pair with independent native resolutions."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Iterable, Mapping
import zlib

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .capture import StereoFramePair


@dataclass(frozen=True)
class CameraIntrinsics:
    name: str
    resolution: tuple[int, int]
    K: np.ndarray
    dist_coeffs: np.ndarray
    reproj_rms_px: float

    def validate(self) -> None:
        K, distortion = np.asarray(self.K), np.asarray(self.dist_coeffs)
        if len(self.resolution) != 2 or any(int(s) != s or s <= 0 for s in self.resolution):
            raise ValueError(f"Invalid resolution for {self.name}: {self.resolution}")
        if (
            K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], (0, 0, 1))
            or not np.allclose(K[[0, 1], [1, 0]], 0)
        ):
            raise ValueError(f"Invalid camera matrix for {self.name}")
        if distortion.shape != (5,) or not np.isfinite(distortion).all():
            raise ValueError(f"Expected 5 finite Brown–Conrady coefficients for {self.name}")
        if not np.isfinite(self.reproj_rms_px) or self.reproj_rms_px < 0:
            raise ValueError(f"Invalid reprojection RMS for {self.name}")


@dataclass(frozen=True)
class StereoCalibration:
    cam0: CameraIntrinsics
    cam1: CameraIntrinsics
    R: np.ndarray
    T_mm: np.ndarray
    E: np.ndarray
    F: np.ndarray
    baseline_mm: float
    stereo_rms_px: float
    epipolar_median_px: float
    pairs_used: int = 0
    source_mode: str | None = None

    def validate(self) -> None:
        self.cam0.validate()
        self.cam1.validate()
        R, T = np.asarray(self.R), np.asarray(self.T_mm)
        if (
            R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
        ):
            raise ValueError("Stereo R must be a proper cam0-to-cam1 rotation")
        if (
            T.shape != (3,) or not np.isfinite(T).all()
            or not np.isfinite(self.baseline_mm) or self.baseline_mm <= 1e-6
            or not np.isclose(np.linalg.norm(T), self.baseline_mm)
        ):
            raise ValueError("Stereo calibration needs a nonzero baseline consistent with T_mm")
        for label, actual, expected in zip(
            ("E", "F"), (self.E, self.F), epipolar_matrices(self.cam0.K, self.cam1.K, R, T)
        ):
            actual = np.asarray(actual)
            norm = np.linalg.norm(actual)
            if actual.shape != (3, 3) or not np.isfinite(norm) or norm == 0:
                raise ValueError(f"Invalid stereo matrix {label}")
            a, b = actual / norm, expected / np.linalg.norm(expected)
            if min(np.linalg.norm(a - b), np.linalg.norm(a + b)) > 1e-4:
                raise ValueError(f"Stereo matrix {label} is inconsistent with the camera geometry")
        diagnostics = (self.stereo_rms_px, self.epipolar_median_px)
        if not np.isfinite(diagnostics).all() or min(diagnostics) < 0 or self.pairs_used < 0:
            raise ValueError("Invalid calibration diagnostics")

    def validate_pair(self, pair: StereoFramePair) -> None:
        for camera, frame in ((self.cam0, pair.cam0), (self.cam1, pair.cam1)):
            size = frame.image_bgr.shape[1::-1]
            if size != camera.resolution:
                raise ValueError(
                    f"{frame.sensor_id} image size {size} differs from calibration {camera.resolution}"
                )


def epipolar_matrices(K0: np.ndarray, K1: np.ndarray, R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = T
    E = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ R
    F = np.linalg.inv(K1).T @ E @ np.linalg.inv(K0)
    return E, F


def sampson_errors_px(F: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Sampson distance in pixels, using undistorted native image coordinates."""
    a = np.column_stack((p0, np.ones(len(p0))))
    b = np.column_stack((p1, np.ones(len(p1))))
    lines1, lines0 = a @ np.asarray(F).T, b @ F
    numerator = np.abs(np.sum(b * lines1, axis=1))
    denominator = np.sqrt(np.sum(lines1[:, :2] ** 2 + lines0[:, :2] ** 2, axis=1))
    return np.divide(numerator, denominator, out=np.full(len(a), np.inf), where=denominator > 0)


def undistort_pixels(points: np.ndarray, camera: CameraIntrinsics, *, normalized: bool = False) -> np.ndarray:
    P = None if normalized else camera.K
    pixels = np.asarray(points, np.float64).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-9)
    if hasattr(cv2, "undistortPointsIter"):
        points = cv2.undistortPointsIter(pixels, camera.K, camera.dist_coeffs, None, P, criteria)
    else:
        points = cv2.undistortPoints(pixels, camera.K, camera.dist_coeffs, P=P, criteria=criteria)
    return points.reshape(-1, 2)


DEFAULT_BOARD: dict = {
    "type": "charuco", "cols": 7, "rows": 5, "square_mm": 35.0,
    "marker_mm": 26.0, "dictionary": "DICT_5X5_100",
}


def _board_detector(config: Mapping | None):
    cfg = DEFAULT_BOARD | dict(config or {})
    kind = cfg["type"]
    cols, rows = int(cfg["cols"]), int(cfg["rows"])
    square = float(cfg["square_mm"])
    if min(cols, rows) < 3 or not np.isfinite(square) or square <= 0:
        raise ValueError("Calibration board needs at least 3×3 and a positive square size in mm")
    if kind == "charuco":
        marker = float(cfg["marker_mm"])
        dictionary_id = getattr(cv2.aruco, str(cfg["dictionary"]), None)
        if dictionary_id is None or not 0 < marker < square:
            raise ValueError("Invalid ChArUco marker size or dictionary")
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        board = cv2.aruco.CharucoBoard((cols, rows), square, marker, dictionary)
        board.setLegacyPattern(bool(cfg.get("legacy_pattern", False)))
        aruco_params = cv2.aruco.DetectorParameters()
        aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.CharucoDetector(board, cv2.aruco.CharucoParameters(), aruco_params)

        def detect(gray):
            points, ids, _, _ = detector.detectBoard(gray)
            if points is None or ids is None:
                return np.empty(0, np.int32), np.empty((0, 2), np.float32)
            return ids.ravel(), points.reshape(-1, 2)

        return board.getChessboardCorners(), detect

    if kind == "chessboard":
        grid = np.zeros((cols * rows, 3), np.float32)
        grid[:, :2] = np.indices((cols, rows)).T.reshape(-1, 2) * square

        def detect(gray):
            ok, points = cv2.findChessboardCornersSB(gray, (cols, rows))
            if not ok:
                return np.empty(0, np.int32), np.empty((0, 2), np.float32)
            return np.arange(len(grid)), points.reshape(-1, 2)

        return grid, detect
    raise ValueError(f"Unsupported calibration board type: {kind}")


def _refine_stereo(objects, pixels0, pixels1, cameras, R, T, board_poses):
    """Robust bundle adjustment of the stereo transform and all board poses.

    Mono intrinsics stay fixed. Both projections use native pixels, with a
    Huber loss on residuals and a block-sparse Jacobian over the board poses.
    """
    x0 = np.concatenate((cv2.Rodrigues(R)[0].ravel(), T.ravel(), np.ravel(board_poses)))
    objects = [obj.astype(np.float64) for obj in objects]
    degrees = [4 * len(obj) for obj in objects]
    jacobian = lil_matrix((sum(degrees), len(x0)), dtype=np.int8)
    row = 0
    for i, size in enumerate(degrees):
        jacobian[row + size // 2:row + size, :6] = 1
        jacobian[row:row + size, 6 + 6 * i:12 + 6 * i] = 1
        row += size

    def residuals(params):
        r01, t01 = params[:3], params[3:6]
        errors = []
        for obj, p0, p1, pose in zip(objects, pixels0, pixels1, params[6:].reshape(-1, 6)):
            rb, tb = pose[:3], pose[3:]
            rb1, tb1 = cv2.composeRT(rb, tb, r01, t01)[:2]
            for points, rvec, tvec, (K, D) in zip((p0, p1), (rb, rb1), (tb, tb1), cameras):
                proj = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
                errors.append((proj - points).ravel())
        return np.concatenate(errors)

    result = least_squares(
        residuals, x0, loss="huber", f_scale=1.0, jac_sparsity=jacobian.tocsr(),
        x_scale="jac", max_nfev=80, ftol=1e-8,
    )
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun).all():
        raise ValueError("Stereo bundle adjustment did not yield finite geometry")
    rms = float(np.sqrt(np.mean(result.fun ** 2) * 2.0))
    return cv2.Rodrigues(result.x[:3])[0], result.x[3:6], rms


def _calibrate_mono_safe(objects, pixels, resolution):
    """Calibrate single camera with k3=0 & zero tangent; clamp drifted PP or exploding k2."""
    w, h = resolution
    base_flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    rms, K, D, rvs, tvs = cv2.calibrateCamera(objects, pixels, resolution, None, None, flags=base_flags)
    cx_err = abs(float(K[0, 2]) - (w - 1) * 0.5) / max(w, 1)
    cy_err = abs(float(K[1, 2]) - (h - 1) * 0.5) / max(h, 1)
    k2_blown = abs(float(D.ravel()[1])) > 0.35
    if cx_err > 0.05 or cy_err > 0.05 or k2_blown:
        k_init = np.array(
            [[float(K[0, 0]), 0.0, (w - 1) * 0.5],
             [0.0, float(K[1, 1]), (h - 1) * 0.5],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        safe_flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | base_flags
        if k2_blown:
            safe_flags |= cv2.CALIB_FIX_K2
        rms, K, D, rvs, tvs = cv2.calibrateCamera(
            objects, pixels, resolution, k_init, np.zeros(5, dtype=np.float64),
            flags=safe_flags,
        )
        # Re-check k2 after clamping principal point (fixing PP can itself cause k2 to absorb radial bias)
        if not k2_blown and abs(float(D.ravel()[1])) > 0.35:
            rms, K, D, rvs, tvs = cv2.calibrateCamera(
                objects, pixels, resolution, k_init, np.zeros(5, dtype=np.float64),
                flags=safe_flags | cv2.CALIB_FIX_K2,
            )
    return rms, K, D, rvs, tvs


def _fixed_stereo(objects, pixels0, pixels1, resolutions):
    rms0, K0, D0, rv0, tv0 = _calibrate_mono_safe(objects, pixels0, resolutions[0])
    rms1, K1, D1 = _calibrate_mono_safe(objects, pixels1, resolutions[1])[:3]
    _, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        objects, pixels0, pixels1, K0, D0, K1, D1, resolutions[0], flags=cv2.CALIB_FIX_INTRINSIC,
    )
    poses = np.column_stack((np.asarray(rv0).reshape(-1, 3), np.asarray(tv0).reshape(-1, 3)))
    R, T, rms = _refine_stereo(objects, pixels0, pixels1, ((K0, D0), (K1, D1)), R, T, poses)
    return rms0, rms1, K0, D0, K1, D1, R, T, rms


def _pair_errors(objects, pixels0, pixels1, K0, D0, K1, D1, R, T):
    errors = []
    r01 = cv2.Rodrigues(R)[0]
    for obj, p0, p1 in zip(objects, pixels0, pixels1):
        ok, rb, tb = cv2.solvePnP(obj, p0, K0, D0)
        if not ok:
            errors.append(np.inf)
            continue
        rb1, tb1 = cv2.composeRT(rb, tb, r01, T.reshape(3, 1))[:2]
        proj0 = cv2.projectPoints(obj, rb, tb, K0, D0)[0].reshape(-1, 2)
        proj1 = cv2.projectPoints(obj, rb1, tb1, K1, D1)[0].reshape(-1, 2)
        errors.append(max(np.sqrt(np.mean(np.sum((proj - pixels)**2, axis=1)))
                          for proj, pixels in ((proj0, p0), (proj1, p1))))
    return np.asarray(errors)


def _joint_stereo(objects, pixels0, pixels1, resolution, K0, D0, K1, D1, R, T, rms):
    fixed = K0, D0, K1, D1, R, T, rms
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    k2_locked = (abs(float(D0.ravel()[1])) < 1e-9 and abs(float(D1.ravel()[1])) < 1e-9)
    try:
        refined_rms, A, da, B, db, rotation, translation, _, _ = cv2.stereoCalibrate(
            objects, pixels0, pixels1, K0.copy(), D0.copy(), K1.copy(), D1.copy(), resolution,
            flags=flags | (cv2.CALIB_FIX_K2 if k2_locked else 0),
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-8),
        )
    except cv2.error:
        return fixed
    if not k2_locked and (abs(float(da.ravel()[1])) > 0.35 or abs(float(db.ravel()[1])) > 0.35):
        # Free k2 overfit small central planar board (warps outer frame edges); retry with k1-only.
        d0_k1, d1_k1 = D0.copy(), D1.copy()
        d0_k1.ravel()[1] = 0.0
        d1_k1.ravel()[1] = 0.0
        try:
            refined_rms, A, da, B, db, rotation, translation, _, _ = cv2.stereoCalibrate(
                objects, pixels0, pixels1, K0.copy(), d0_k1, K1.copy(), d1_k1, resolution,
                flags=flags | cv2.CALIB_FIX_K2,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-8),
            )
        except cv2.error:
            return fixed
    focal_ratios = np.concatenate((A.diagonal()[:2] / K0.diagonal()[:2],
                                  B.diagonal()[:2] / K1.diagonal()[:2]))
    baseline = np.linalg.norm(T)
    refined_baseline = np.linalg.norm(translation)
    if (0 <= refined_rms < rms and np.all((focal_ratios >= .5) & (focal_ratios <= 2.))
            and abs(float(da.ravel()[1])) <= 0.35 and abs(float(db.ravel()[1])) <= 0.35
            and refined_baseline > 1e-6 and .5 * baseline <= refined_baseline <= 2. * baseline
            and translation.ravel() @ T > 0
            and all(np.isfinite(item).all() for item in (A, da, B, db, rotation, translation))
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            and np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        return A, da, B, db, rotation, translation.ravel(), refined_rms
    return fixed


def calibrate_stereo_from_pairs(
    pairs: Iterable[StereoFramePair], board_config: Mapping | None = None, *,
    max_sync_delta_ms: float = 17.0, square_mm: float | None = None, marker_mm: float | None = None,
) -> StereoCalibration:
    """Calibrate from at least three synchronized, distinct shared board poses."""
    if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
        raise ValueError("Invalid maximum sync delta")
    config = DEFAULT_BOARD | dict(board_config or {})
    if square_mm is not None:
        if marker_mm is None and config["type"] == "charuco":
            marker_mm = float(config["marker_mm"]) * square_mm / float(config["square_mm"])
        config["square_mm"] = square_mm
    if marker_mm is not None:
        config["marker_mm"] = marker_mm
    pattern, detect = _board_detector(config)
    objects, pixels0, pixels1 = [], [], []
    resolutions = names = None
    modes = set()
    for pair in pairs:
        frames = pair.cam0, pair.cam1
        sizes = tuple(frame.image_bgr.shape[1::-1] for frame in frames)
        sensors = tuple(frame.sensor_id for frame in frames)
        if resolutions is None:
            resolutions, names = sizes, sensors
        if sizes != resolutions or sensors != names:
            raise ValueError("All calibration pairs must use the same sensors and native resolutions")
        if not np.isfinite(pair.sync_delta_ms) or not 0 <= pair.sync_delta_ms <= max_sync_delta_ms:
            continue
        (ids0, points0), (ids1, points1) = [
            detect(cv2.cvtColor(f.image_bgr, cv2.COLOR_BGR2GRAY)) for f in frames
        ]
        shared, i0, i1 = np.intersect1d(ids0, ids1, assume_unique=True, return_indices=True)
        if len(shared) < 6 or np.linalg.matrix_rank(pattern[shared, :2] - pattern[shared[0], :2]) < 2:
            continue
        points0, points1 = points0[i0], points1[i1]
        if any(
            np.array_equal(obj, pattern[shared]) and np.max(np.abs(old0 - points0)) < 1.0
            and np.max(np.abs(old1 - points1)) < 1.0
            for obj, old0, old1 in zip(objects, pixels0, pixels1)
        ):
            continue
        objects.append(pattern[shared].astype(np.float32))
        pixels0.append(points0.astype(np.float32))
        pixels1.append(points1.astype(np.float32))
        modes.add(pair.source_mode)
    if len(objects) < 3:
        raise ValueError(f"Need at least 3 distinct synchronized board poses with shared corners, found {len(objects)}")
    if len(modes) != 1:
        raise ValueError("Calibration pairs must all come from the same source mode")

    try:
        rms0, rms1, K0, D0, K1, D1, R, T, stereo_rms = _fixed_stereo(
            objects, pixels0, pixels1, resolutions)
        if len(objects) > 6:
            scores = _pair_errors(objects, pixels0, pixels1, K0, D0, K1, D1, R, T)
            finite = scores[np.isfinite(scores)]
            if len(finite) >= 6:
                median = np.median(finite)
                clean = scores <= max(2.5, median + 3 * np.median(np.abs(finite - median)))
                if 6 <= clean.sum() < len(objects):
                    objects, pixels0, pixels1 = (
                        [data[i] for i in np.flatnonzero(clean)] for data in (objects, pixels0, pixels1)
                    )
                    rms0, rms1, K0, D0, K1, D1, R, T, stereo_rms = _fixed_stereo(
                        objects, pixels0, pixels1, resolutions)
        K0, D0, K1, D1, R, T, stereo_rms = _joint_stereo(
            objects, pixels0, pixels1, resolutions[0], K0, D0, K1, D1, R, T, stereo_rms)
    except cv2.error as exc:
        raise ValueError(f"OpenCV could not calibrate this stereo sequence: {exc}") from exc

    cam0 = CameraIntrinsics(names[0], resolutions[0], K0, D0.ravel(), float(rms0))
    cam1 = CameraIntrinsics(names[1], resolutions[1], K1, D1.ravel(), float(rms1))
    E, F = epipolar_matrices(K0, K1, R, T)
    distances = sampson_errors_px(
        F, undistort_pixels(np.concatenate(pixels0), cam0), undistort_pixels(np.concatenate(pixels1), cam1),
    )
    calibration = StereoCalibration(
        cam0, cam1, R, T, E, F, float(np.linalg.norm(T)), stereo_rms,
        float(np.median(distances)), len(objects), modes.pop(),
    )
    calibration.validate()
    return calibration


def save_calibration_bin(calib: StereoCalibration, path: str | Path) -> Path:
    """Serialize StereoCalibration into compact CRC-verified DVSC v1 binary (420 bytes)."""
    calib.validate()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(
        np.asarray(arr, dtype="<f8").ravel().tobytes(order="C")
        for arr in (
            calib.cam0.K.reshape(9),
            calib.cam0.dist_coeffs.reshape(5),
            calib.cam1.K.reshape(9),
            calib.cam1.dist_coeffs.reshape(5),
            calib.R.reshape(9),
            calib.T_mm.reshape(3),
            calib.F.reshape(9),
        )
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = _STEREO_CALIB_HEADER.pack(
        STEREO_CALIB_MAGIC,
        STEREO_CALIB_VERSION,
        int(calib.cam0.resolution[0]),
        int(calib.cam0.resolution[1]),
        int(calib.cam1.resolution[0]),
        int(calib.cam1.resolution[1]),
        crc,
    )
    tmp = dest.with_suffix(".tmp.dvsc")
    tmp.write_bytes(header + payload)
    tmp.replace(dest)
    return dest


def load_calibration_bin(path: str | Path) -> StereoCalibration:
    """Load and CRC-validate a DVSC v1 binary stereo calibration."""
    return decode_calibration_bin(Path(path).read_bytes())


def decode_calibration_bin(raw: bytes) -> StereoCalibration:
    """Decode a single DVSC snapshot so callers can also identify the original bytes."""
    if len(raw) != _STEREO_CALIB_HEADER.size + _STEREO_CALIB_PAYLOAD_BYTES:
        raise ValueError(f"DVSC file size invalid ({len(raw)} bytes)")
    magic, version, w0, h0, w1, h1, crc_expected = _STEREO_CALIB_HEADER.unpack(raw[: _STEREO_CALIB_HEADER.size])
    if magic != STEREO_CALIB_MAGIC:
        raise ValueError(f"Invalid DVSC magic: {magic!r}")
    if version != STEREO_CALIB_VERSION:
        raise ValueError(f"Unsupported DVSC version: {version}")
    payload = raw[_STEREO_CALIB_HEADER.size :]
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc_expected:
        raise ValueError("DVSC CRC-32 mismatch")
    vals = np.frombuffer(payload, dtype="<f8").copy()
    K0 = vals[0:9].reshape(3, 3)
    dist0 = vals[9:14].reshape(5)
    K1 = vals[14:23].reshape(3, 3)
    dist1 = vals[23:28].reshape(5)
    R = vals[28:37].reshape(3, 3)
    T = vals[37:40].reshape(3)
    F = vals[40:49].reshape(3, 3)
    E, _ = epipolar_matrices(K0, K1, R, T)
    calib = StereoCalibration(
        CameraIntrinsics("cam0", (int(w0), int(h0)), K0, dist0, 0.0),
        CameraIntrinsics("cam1", (int(w1), int(h1)), K1, dist1, 0.0),
        R,
        T,
        E,
        F,
        float(np.linalg.norm(T)),
        0.0,
        0.0,
        0,
        "dvsc_bin",
    )
    calib.validate()
    return calib


STEREO_CALIB_MAGIC = b"DVSC"
STEREO_CALIB_VERSION = 1
_STEREO_CALIB_HEADER = struct.Struct("<4s6I")
_STEREO_CALIB_PAYLOAD_BYTES = 49 * 8


def save_calibration(calib: StereoCalibration, path: str | Path) -> None:
    calib.validate()

    def camera_dict(camera: CameraIntrinsics) -> dict:
        return {
            "name": camera.name, "resolution": camera.resolution, "K": camera.K.tolist(),
            "dist_coeffs": camera.dist_coeffs.tolist(), "reproj_rms_px": camera.reproj_rms_px,
        }

    data = {
        "schema_version": "1.0.0", "units": "mm", "cam0": camera_dict(calib.cam0),
        "cam1": camera_dict(calib.cam1), "R": calib.R.tolist(), "T_mm": calib.T_mm.tolist(),
        "E": calib.E.tolist(), "F": calib.F.tolist(), "baseline_mm": calib.baseline_mm,
        "stereo_rms_px": calib.stereo_rms_px, "epipolar_median_px": calib.epipolar_median_px,
        "pairs_used": calib.pairs_used, "source_mode": calib.source_mode,
    }
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_calibration(path: str | Path) -> StereoCalibration:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version", "1.0.0") != "1.0.0" or data.get("units", "mm") != "mm":
        raise ValueError("Unsupported stereo calibration schema or units")

    def camera(key: str) -> CameraIntrinsics:
        d = data[key]
        return CameraIntrinsics(
            str(d["name"]), tuple(d["resolution"]), np.asarray(d["K"], np.float64),
            np.asarray(d["dist_coeffs"], np.float64), float(d["reproj_rms_px"]),
        )

    calib = StereoCalibration(
        camera("cam0"), camera("cam1"), *(np.asarray(data[key], np.float64) for key in ("R", "T_mm", "E", "F")),
        float(data["baseline_mm"]), float(data["stereo_rms_px"]), float(data["epipolar_median_px"]),
        int(data.get("pairs_used", 0)), data.get("source_mode"),
    )
    calib.validate()
    return calib


def compute_virtual_rectification(
    calib: StereoCalibration, virtual_size: tuple[int, int] = (1920, 1080),
) -> dict:
    """Build common virtual cameras and maps directly into the two native images."""
    calib.validate()
    if len(virtual_size) != 2 or any(int(s) != s or s <= 0 for s in virtual_size):
        raise ValueError(f"Invalid virtual resolution: {virtual_size}")
    size = tuple(map(int, virtual_size))
    cameras = (calib.cam0, calib.cam1)
    K0, K1 = [np.diag([size[0] / c.resolution[0], size[1] / c.resolution[1], 1.0]) @ c.K for c in cameras]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K0, calib.cam0.dist_coeffs, K1, calib.cam1.dist_coeffs, size, calib.R, calib.T_mm.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
    )
    map0_x, map0_y = cv2.initUndistortRectifyMap(
        calib.cam0.K, calib.cam0.dist_coeffs, R1, P1, size, cv2.CV_32FC1,
    )
    map1_x, map1_y = cv2.initUndistortRectifyMap(
        calib.cam1.K, calib.cam1.dist_coeffs, R2, P2, size, cv2.CV_32FC1,
    )
    return dict(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, map0_x=map0_x, map0_y=map0_y,
                map1_x=map1_x, map1_y=map1_y, virtual_size=size)
