"""Fit a camera-frame rigid transform from measured gimbal beam hits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .gimbal_control import GimbalHandEyeCalibration


@dataclass(frozen=True)
class HandEyeCalibrationResult:
    calibration: GimbalHandEyeCalibration
    num_obs: int
    ray_miss_rmse_mm: float
    ray_miss_max_mm: float
    ray_miss_p95_mm: float
    angular_rmse_deg: float
    loo_rmse_mm: float
    passed: bool


def _finite_array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(value)
        if array.shape == shape and array.dtype.kind in "iuf":
            array = array.astype(np.float64)
            if np.isfinite(array).all():
                return array
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"Invalid {name}: expected finite numbers with shape {shape}")


def _limits(value: object, name: str) -> tuple[float, float]:
    low, high = _finite_array(value, (2,), name)
    if low >= high:
        raise ValueError(f"{name} must be strictly increasing")
    return float(low), float(high)


def _residuals(params: np.ndarray, angles: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # Vectorized solve_beam_ray for the zero-lever-arm model, with pan zero
    # absorbed by the mounting rotation.
    pan, tilt = angles.T
    if len(params) == 7:
        tilt = tilt + params[6]
    cos_tilt = np.cos(tilt)
    rays = np.column_stack((np.sin(pan) * cos_tilt, -np.sin(tilt), np.cos(pan) * cos_tilt))
    rays = Rotation.from_rotvec(params[:3]).apply(rays)
    delta = targets - params[3:6]
    depth = np.maximum(0.0, np.sum(delta * rays, axis=1))
    return (delta - depth[:, None] * rays).ravel()


def _fit(angles: np.ndarray, targets: np.ndarray, refine_offsets: bool) -> np.ndarray:
    def fit(initial: np.ndarray):
        # Scale translation relative to the angular columns at a typical
        # working distance. Optimize the soft-L1 loss on vector components.
        scale = np.ones_like(initial)
        scale[3:6] = max(1.0, np.median(np.linalg.norm(targets - initial[3:6], axis=1)))
        solution = least_squares(
            _residuals, initial, args=(angles, targets), loss="soft_l1",
            f_scale=1.0, x_scale=scale, max_nfev=500,
        )
        singular = np.linalg.svd(solution.jac * scale, compute_uv=False)
        return solution, singular[-1] / singular[0] if singular[0] else 0.0

    rigid, conditioning = fit(np.zeros(6))
    if not rigid.success or conditioning < 1e-6:
        raise ValueError("Degenerate observations or rigid calibration failed to converge")
    if refine_offsets:
        # A pan zero shift is exactly equivalent to a change in mounting
        # rotation. Tilt zero is observable only with sufficient pan diversity.
        extended, conditioning = fit(np.r_[rigid.x, 0.0])
        if extended.success and conditioning >= 1e-3:
            return extended.x
    return rigid.x


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def calibrate_gimbal_handeye(
    observations: Iterable[tuple[float, float, np.ndarray]],
    *,
    pan_limits_deg: tuple[float, float] = (-45, 45),
    tilt_limits_deg: tuple[float, float] = (-35, 35),
    refine_offsets: bool = True,
) -> HandEyeCalibrationResult:
    """Fit mounting rotation and translation from encoder angles and cam0 hits.

    The beam origin is the nominal gimbal pivot. Pan zero is fixed by convention.
    Reported errors include every measured point, including gross outliers.
    """
    pan_limits = _limits(pan_limits_deg, "pan limits")
    tilt_limits = _limits(tilt_limits_deg, "tilt limits")
    rows = list(observations)
    num_obs = len(rows)
    if num_obs < 6:
        raise ValueError("At least six calibration observations are required")
    try:
        pan, tilt, points = zip(*rows, strict=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected observations of (pan_rad, tilt_rad, target_cam0_mm)") from exc
    angles = _finite_array((pan, tilt), (2, num_obs), "observation angles").T
    targets = _finite_array(points, (num_obs, 3), "observation targets")
    params = _fit(angles, targets, refine_offsets)
    calibration = GimbalHandEyeCalibration(
        R_cam0_gimbal=Rotation.from_rotvec(params[:3]).as_matrix(),
        t_cam0_gimbal_mm=params[3:6].copy(),
        tilt_offset_rad=float(params[6]) if len(params) == 7 else 0.0,
        pan_limits_rad=tuple(np.deg2rad(pan_limits)),
        tilt_limits_rad=tuple(np.deg2rad(tilt_limits)),
    )

    misses = np.empty(num_obs)
    angular_errors = np.empty(num_obs)
    for i, (pan_rad, tilt_rad) in enumerate(angles):
        origin, ray = calibration.solve_beam_ray(pan_rad, tilt_rad)
        delta = targets[i] - origin
        depth = float(delta @ ray)
        misses[i] = np.linalg.norm(delta - max(0.0, depth) * ray)
        angular_errors[i] = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(delta, ray)), depth))

    held_out = np.empty(num_obs)
    train = np.ones(num_obs, dtype=bool)
    for i in range(num_obs):
        train[i] = False
        fold_params = _fit(angles[train], targets[train], refine_offsets)
        held_out[i] = np.linalg.norm(_residuals(fold_params, angles[i:i + 1], targets[i:i + 1]))
        train[i] = True

    miss_rmse = _rmse(misses)
    loo_rmse = _rmse(held_out)
    return HandEyeCalibrationResult(
        calibration=calibration,
        num_obs=num_obs,
        ray_miss_rmse_mm=miss_rmse,
        ray_miss_max_mm=float(np.max(misses)),
        ray_miss_p95_mm=float(np.percentile(misses, 95)),
        angular_rmse_deg=_rmse(angular_errors),
        loo_rmse_mm=loo_rmse,
        passed=num_obs >= 9 and miss_rmse <= 1.5 and loo_rmse <= 2.0,
    )


def save_gimbal_handeye(result: HandEyeCalibrationResult, path: str | Path) -> None:
    """Atomically write versioned calibration and fit metrics as JSON."""
    data = asdict(result)
    calibration = data["calibration"]
    for name in ("R_cam0_gimbal", "t_cam0_gimbal_mm", "beam_origin_gimbal_mm"):
        calibration[name] = np.asarray(calibration[name]).tolist()
    _decode_calibration(calibration)
    payload = json.dumps({"schema_version": 1, **data}, indent=2, allow_nan=False) + "\n"
    destination = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as temp:
        try:
            temp.write(payload)
            temp.close()
            os.replace(temp.name, destination)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def _decode_calibration(data: object) -> GimbalHandEyeCalibration:
    fields = set(GimbalHandEyeCalibration.__dataclass_fields__)
    if not isinstance(data, dict) or data.keys() != fields:
        raise ValueError("Invalid hand-eye calibration fields")
    rotation = _finite_array(data["R_cam0_gimbal"], (3, 3), "rotation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-6
    ):
        raise ValueError("Rotation must be orthonormal with determinant +1")
    return GimbalHandEyeCalibration(
        R_cam0_gimbal=rotation,
        t_cam0_gimbal_mm=_finite_array(data["t_cam0_gimbal_mm"], (3,), "translation"),
        pan_offset_rad=float(_finite_array(data["pan_offset_rad"], (), "pan offset")),
        tilt_offset_rad=float(_finite_array(data["tilt_offset_rad"], (), "tilt offset")),
        pan_limits_rad=_limits(data["pan_limits_rad"], "pan limits"),
        tilt_limits_rad=_limits(data["tilt_limits_rad"], "tilt limits"),
        beam_origin_gimbal_mm=_finite_array(data["beam_origin_gimbal_mm"], (3,), "beam origin"),
    )


def load_gimbal_handeye(path: str | Path) -> GimbalHandEyeCalibration:
    """Load validated gimbal ray geometry from a version 1 JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported hand-eye calibration schema version")
    result_fields = set(HandEyeCalibrationResult.__dataclass_fields__)
    if data.keys() != result_fields | {"schema_version"}:
        raise ValueError("Invalid hand-eye result fields")
    if type(data["num_obs"]) is not int or data["num_obs"] < 6 or type(data["passed"]) is not bool:
        raise ValueError("Invalid hand-eye observation count or pass status")
    for field in result_fields - {"calibration", "num_obs", "passed"}:
        if _finite_array(data[field], (), field) < 0:
            raise ValueError(f"{field} must be nonnegative")
    return _decode_calibration(data["calibration"])
