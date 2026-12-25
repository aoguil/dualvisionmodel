"""Offline visual outer loop for a rigid pan/tilt mount carrying both cameras."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from .calibration import CameraIntrinsics, undistort_pixels
from .spec_25pt import LandmarkIndex

_SOFT_FIT_FAILURES = ("insufficient_fit", "skull_rmse", "personal_pose")


@dataclass(frozen=True)
class CameraFollowConfig:
    min_confidence: float = .60
    deadband_deg: float = .35
    gain: float = .65
    max_speed_deg_s: float = 20.
    max_accel_deg_s2: float = 80.
    max_frame_age_s: float = .20
    max_encoder_age_s: float = .12
    max_frame_gap_s: float = .20
    max_nose_jump_deg: float = 8.
    reacquire_frames: int = 3
    yaw_sign: int = 1
    pitch_sign: int = 1

    def __post_init__(self):
        positive = (
            self.gain, self.max_speed_deg_s, self.max_accel_deg_s2,
            self.max_frame_age_s, self.max_encoder_age_s, self.max_frame_gap_s,
            self.max_nose_jump_deg,
        )
        if any(not _finite(value) or value <= 0 for value in positive):
            raise ValueError("Follow gains, motion limits and timeouts must be finite and positive")
        if not _finite(self.min_confidence) or not 0 < self.min_confidence <= 1:
            raise ValueError("min_confidence must be in (0, 1]")
        if not _finite(self.deadband_deg) or self.deadband_deg < 0:
            raise ValueError("deadband_deg must be finite and nonnegative")
        if type(self.reacquire_frames) is not int or self.reacquire_frames < 2:
            raise ValueError("reacquire_frames must be an integer of at least two")
        if self.yaw_sign not in (-1, 1) or self.pitch_sign not in (-1, 1):
            raise ValueError("Encoder direction signs must be +1 or -1")


@dataclass(frozen=True)
class EncoderFeedback:
    yaw_deg: float
    pitch_deg: float
    timestamp_s: float


@dataclass(frozen=True)
class CameraFollowSuggestion:
    yaw_deg: float
    pitch_deg: float


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _fresh(now, timestamp, limit):
    return _finite(timestamp) and 0 <= now - timestamp <= limit


def _view_error(state, index, camera, min_confidence):
    overlay = state.get(f"cam{index}_overlay")
    if not isinstance(overlay, Mapping) or overlay.get("render_mode") != "LIVE":
        return None
    points = overlay.get("points")
    nose_index = LandmarkIndex.P6_NOSE_TIP
    if not isinstance(points, (list, tuple)) or len(points) <= nose_index:
        return None
    nose = points[nose_index]
    if not isinstance(nose, Mapping) or nose.get("source") not in ("OBSERVED", "TRIANGULATED"):
        return None
    u, v, conf, glare = (nose.get(key) for key in ("u", "v", "conf", "glare_weight"))
    if not all(map(_finite, (u, v, conf, glare))):
        return None
    if not (0 <= u < 1 and 0 <= v < 1 and min_confidence <= conf <= 1 and 0 < glare <= 1):
        return None

    # NIR25 overlays use normalized image coordinates. Compare calibrated rays
    # through the nose and through the geometric center of each image.
    pixels = np.array([[u, v], [.5, .5]]) * camera.resolution
    x, y = undistort_pixels(pixels, camera, normalized=True).T
    angles = np.rad2deg([np.arctan(x), np.arctan2(-y, np.hypot(1., x))])
    error = angles[:, 0] - angles[:, 1]
    return error if np.isfinite(error).all() else None


class CameraFollowController:
    """Generate absolute degree suggestions for the common two-camera mount.

    Use the tracker instance's cam0/cam1 intrinsics. Pass the unmodified state
    returned by track(), its original received_at as frame_time_s, and the
    current monotonic time as now_s. Encoder timestamps use that same clock.
    Call step even when capture stalls so old data expires, using the original
    receipt time for a repeated frame. None means no new suggestion. Check
    tracking after each call to distinguish a fresh repeat from stopped or
    acquiring. The caller owns stopping motion on loss and all I/O.
    Positive yaw looks right and positive pitch looks up by default.
    Recreate the controller when intrinsics change. Call reset for a new stream.
    """

    def __init__(self, cam0: CameraIntrinsics, cam1: CameraIntrinsics,
                 config: CameraFollowConfig = CameraFollowConfig()):
        for camera in (cam0, cam1):
            camera.validate()
        self._cameras = (cam0, cam1)
        self.config = config
        self.reset()

    @property
    def tracking(self) -> bool:
        """Whether the latest step still has a valid acquired track."""
        return self._position is not None

    def reset(self) -> None:
        self._last_seq = 0
        self._last_frame_time = None
        self._last_now = None
        self._last_encoder_time = None
        self._generation = None
        self._stop()

    def _stop(self):
        self._previous_errors = None
        self._clean_frames = 0
        self._position = None
        self._velocity = np.zeros(2)
        self._last_command_time = None

    def step(self, state: Mapping | None, encoder: EncoderFeedback | None, *,
             frame_time_s: float | None, now_s: float) -> CameraFollowSuggestion | None:
        cfg = self.config
        if not _finite(now_s) or (self._last_now is not None and now_s < self._last_now):
            self._stop()
            return None
        self._last_now = now_s
        seq = state.get("seq") if isinstance(state, Mapping) else None
        if type(seq) is not int or seq <= 0 or seq < self._last_seq:
            self._stop()
            return None
        is_new = seq > self._last_seq
        previous_frame_time = self._last_frame_time
        if is_new:
            self._last_seq = seq
        if not _fresh(now_s, frame_time_s, cfg.max_frame_age_s):
            self._stop()
            return None
        if is_new:
            if previous_frame_time is not None and frame_time_s <= previous_frame_time:
                self._stop()
                return None
            self._last_frame_time = frame_time_s
        elif frame_time_s != previous_frame_time:
            self._stop()
            return None

        diag, safety = state.get("diag"), state.get("safety")
        if (
            not isinstance(diag, Mapping) or not isinstance(safety, Mapping)
            or safety.get("calibration_valid") is not True
            or state.get("tracking_state") not in ("LOCKED", "REACQUIRING", "WAITING")
            or state.get("occlusion_reason") is not None
            or not (diag.get("clean") is True or diag.get("soft_3d") is True)
            or (state.get("geometry_reject") is not None and not (
                state.get("geometry_reject") == "SOFT_3D"
                and diag.get("soft_3d") is True and diag.get("failure") in _SOFT_FIT_FAILURES
            ))
            or diag.get("face_detected") != [True, True]
            or any(state.get(f"cam{i}_face_ok") is not True
                   or state.get(f"cam{i}_occluded") is not False for i in range(2))
            or encoder is None or not _fresh(now_s, encoder.timestamp_s, cfg.max_encoder_age_s)
            or not all(map(_finite, (encoder.yaw_deg, encoder.pitch_deg)))
            or (self._last_encoder_time is not None and encoder.timestamp_s < self._last_encoder_time)
        ):
            self._stop()
            return None
        self._last_encoder_time = encoder.timestamp_s
        if not is_new:
            return None

        generation = state.get("filter_reset_epoch"), state.get("calib_sig")
        if generation != self._generation or (
            previous_frame_time is not None and frame_time_s - previous_frame_time > cfg.max_frame_gap_s
        ) or (
            self._last_command_time is not None and now_s - self._last_command_time > cfg.max_frame_gap_s
        ):
            self._stop()
        self._generation = generation

        errors = [_view_error(state, i, camera, cfg.min_confidence)
                  for i, camera in enumerate(self._cameras)]
        if any(error is None for error in errors):
            self._stop()
            return None
        errors = np.stack(errors)
        if self._previous_errors is not None and np.any(
            np.linalg.norm(errors - self._previous_errors, axis=1) > cfg.max_nose_jump_deg
        ):
            self._stop()
            return None
        self._previous_errors = errors
        self._clean_frames = min(self._clean_frames + 1, cfg.reacquire_frames)
        if self._clean_frames < cfg.reacquire_frames:
            return None

        measured = np.array([encoder.yaw_deg, encoder.pitch_deg], dtype=float)
        if self._position is None:
            # Start each run at feedback with zero commanded velocity.
            self._position = measured
        else:
            dt = now_s - self._last_command_time
            if dt <= 0:
                return None
            error = errors.mean(axis=0) * (cfg.yaw_sign, cfg.pitch_sign)
            correction = np.sign(error) * np.maximum(np.abs(error) - cfg.deadband_deg, 0.)
            goal = measured + cfg.gain * correction
            remaining = goal - self._position
            # Slow down near the goal, while honoring the acceleration limit
            # even when the goal moves or reverses between frames.
            speed = np.minimum(cfg.max_speed_deg_s, np.sqrt(2 * cfg.max_accel_deg_s2 * np.abs(remaining)))
            desired_velocity = np.clip(remaining / dt, -speed, speed)
            dv = cfg.max_accel_deg_s2 * dt
            self._velocity = np.clip(desired_velocity, self._velocity - dv, self._velocity + dv)
            self._position += self._velocity * dt
        self._last_command_time = now_s
        return CameraFollowSuggestion(*map(float, self._position))
