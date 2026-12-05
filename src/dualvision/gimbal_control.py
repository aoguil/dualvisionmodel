"""2-axis gimbal kinematics, latency-compensated 60-200 Hz fast-follow, and eye-safe supervisor.

Designed to bridge DualVision's 30-60 fps stereo 25-point tracker (`nir25_live.py`)
to a 200-1000 Hz Pan/Tilt/Galvo MCU with strict PRD v1.0 fail-closed safety:

1. Exact 6-DoF camera-to-gimbal hand-eye forward ray & inverse pan/tilt kinematics.
2. Constant-velocity 3D Kalman latency lookahead (`FastFollowKalman3D`) strictly
   gated on `tracking_state == "LOCKED"` (zero velocity / zero extrapolation on
   occlusion or jump, hard-reset on `filter_reset_epoch` changes).
3. Swept ray-to-eye-sphere slew blanking (`SLEW_EYE_BLANKING`) so the laser is
   blanked OFF whenever ANY interpolated angle along a target transition passes
   within either eye safety sphere.
4. Fixed 24-byte `GB01` binary UART/CAN wire frame with CRC16-CCITT + hardware
   deadman watchdog timeout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
from typing import Any

import numpy as np

GB01_MAGIC = b"GB01"
GB01_STRUCT = struct.Struct("<4sIQiiHBBHH")  # 4+4+8+4+4+2+1+1+2+2 = 32? wait check exact size below
# Exact 24-byte compact wire frame:
#   magic (4s) = b"GB01"
#   seq (I, uint32)
#   timestamp_ms (I, uint32)
#   pan_mdeg (i, int32)       # millidegrees
#   tilt_mdeg (i, int32)      # millidegrees
#   flags (B, uint8)          # bit0=laser_enable, bit1=hold, bit2=park
#   watchdog_ms (B, uint8)    # 1..255 ms deadman timeout on MCU
#   crc16 (H, uint16)         # CRC16-CCITT over first 22 bytes
GB01_FRAME = struct.Struct("<4sIIiiBBH")
assert GB01_FRAME.size == 24

GB01_FLAG_LASER_ENABLE = 1 << 0
GB01_FLAG_HOLD = 1 << 1
GB01_FLAG_PARK = 1 << 2


def crc16_ccitt(data: bytes) -> int:
    """Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def _unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("Cannot normalize degenerate vector")
    return v / norm


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def ray_sphere_distance_mm(origin_mm: np.ndarray, direction: np.ndarray, center_mm: np.ndarray) -> float:
    """Shortest distance from a forward half-ray (k >= 0) to a 3D point in mm."""
    o = np.asarray(origin_mm, dtype=np.float64)
    d = _unit(direction)
    c = np.asarray(center_mm, dtype=np.float64)
    delta = c - o
    k = max(0.0, float(np.dot(delta, d)))
    return float(np.linalg.norm(delta - k * d))


@dataclass(frozen=True)
class GimbalHandEyeCalibration:
    """6-DoF rigid transform from gimbal frame into cam0 frame (`P_cam0 = R_cg @ P_g + t_cg_mm`).

    Gimbal frame convention (right-handed, matching OpenCV camera frame at zero pose):
    - `+Z_g`: nominal forward beam axis when `(pan=0, tilt=0)`
    - `+X_g`: right (positive `pan` rotates `+Z_g` toward `+X_g`, i.e. `R_y(+pan)`)
    - `+Y_g`: down (positive `tilt` rotates `+Z_g` upward toward `-Y_g`, i.e. `R_x(+tilt)`)
    """

    R_cam0_gimbal: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    t_cam0_gimbal_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    pan_offset_rad: float = 0.0
    tilt_offset_rad: float = 0.0
    pan_limits_rad: tuple[float, float] = (math.radians(-45.0), math.radians(45.0))
    tilt_limits_rad: tuple[float, float] = (math.radians(-35.0), math.radians(35.0))
    beam_origin_gimbal_mm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def solve_beam_ray(self, pan_rad: float, tilt_rad: float) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics: return `(beam_origin_cam0_mm, unit_beam_dir_cam0)`."""
        p = pan_rad + self.pan_offset_rad
        t = tilt_rad + self.tilt_offset_rad
        # Yaw (around Y) then pitch (around local X) acting on [0, 0, 1]
        # dir_g = R_y(p) @ R_x(t) @ [0, 0, 1] = [sin(p)*cos(t), -sin(t), cos(p)*cos(t)]
        R_pt = _rot_y(p) @ _rot_x(t)
        dir_g = R_pt @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        orig_g = R_pt @ np.asarray(self.beam_origin_gimbal_mm, dtype=np.float64)
        R_cg = np.asarray(self.R_cam0_gimbal, dtype=np.float64)
        t_cg = np.asarray(self.t_cam0_gimbal_mm, dtype=np.float64)
        origin_cam0 = R_cg @ orig_g + t_cg
        dir_cam0 = _unit(R_cg @ dir_g)
        return origin_cam0, dir_cam0

    def solve_pan_tilt(self, target_cam0_mm: np.ndarray) -> tuple[float, float, bool]:
        """Inverse kinematics: return `(pan_rad, tilt_rad, within_limits)` aiming at `target_cam0_mm`."""
        R_cg = np.asarray(self.R_cam0_gimbal, dtype=np.float64)
        t_cg = np.asarray(self.t_cam0_gimbal_mm, dtype=np.float64)
        target_g = R_cg.T @ (np.asarray(target_cam0_mm, dtype=np.float64) - t_cg)
        if not np.isfinite(target_g).all() or float(np.linalg.norm(target_g)) < 1e-3:
            raise ValueError("Target point is degenerate or non-finite")
        # Iterate once if beam_origin_gimbal_mm is non-zero (small lever arm refinement)
        d = _unit(target_g)
        p = math.atan2(float(d[0]), float(d[2]))
        t = math.asin(max(-1.0, min(1.0, float(-d[1]))))
        if float(np.linalg.norm(self.beam_origin_gimbal_mm)) > 1e-6:
            for _ in range(3):
                orig_g = (_rot_y(p) @ _rot_x(t)) @ np.asarray(self.beam_origin_gimbal_mm, dtype=np.float64)
                d = _unit(target_g - orig_g)
                p = math.atan2(float(d[0]), float(d[2]))
                t = math.asin(max(-1.0, min(1.0, float(-d[1]))))
        pan = p - self.pan_offset_rad
        tilt = t - self.tilt_offset_rad
        within = (
            self.pan_limits_rad[0] <= pan <= self.pan_limits_rad[1]
            and self.tilt_limits_rad[0] <= tilt <= self.tilt_limits_rad[1]
        )
        pan_clamped = max(self.pan_limits_rad[0], min(self.pan_limits_rad[1], pan))
        tilt_clamped = max(self.tilt_limits_rad[0], min(self.tilt_limits_rad[1], tilt))
        return pan_clamped, tilt_clamped, within


class FastFollowKalman3D:
    """6-state Constant-Velocity 3D Kalman filter with bounded latency lookahead.

    State vector: `[x, y, z, vx, vy, vz]` in mm and mm/s (`cam0` frame).
    Strictly resets on `filter_reset_epoch` changes or occlusion freeze so
    it NEVER extrapolates a target behind an occluder.
    """

    def __init__(
        self,
        *,
        process_accel_mm_s2: float = 4500.0,
        meas_std_mm: float = 1.5,
        max_lookahead_s: float = 0.050,
        max_speed_mm_s: float = 600.0,
    ) -> None:
        self.process_accel_mm_s2 = float(process_accel_mm_s2)
        self.meas_std_mm = float(meas_std_mm)
        self.max_lookahead_s = float(max_lookahead_s)
        self.max_speed_mm_s = float(max_speed_mm_s)
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.last_ts: float | None = None
        self.last_epoch: int | None = None

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.last_ts = None

    def freeze_velocity(self) -> None:
        """Zero velocity immediately on occlusion/jump so prediction never chases."""
        if self.x is not None:
            self.x[3:6] = 0.0

    def update(self, pos_mm: np.ndarray, ts_s: float, *, epoch: int | None = None) -> np.ndarray:
        """Ingest a clean LOCKED 3D measurement and return filtered position."""
        z = np.asarray(pos_mm, dtype=np.float64).reshape(3)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite 3D position")
        if not isinstance(ts_s, (int, float)) or not math.isfinite(float(ts_s)):
            raise ValueError("Non-finite timestamp")
        ts_val = float(ts_s)
        if epoch is not None and self.last_epoch is not None and epoch != self.last_epoch:
            self.reset()
        if epoch is not None:
            self.last_epoch = int(epoch)

        if self.x is None or self.P is None or self.last_ts is None:
            self.x = np.array([z[0], z[1], z[2], 0.0, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([4.0, 4.0, 4.0, 2500.0, 2500.0, 2500.0])
            self.last_ts = ts_val
            return self.x[:3].copy()

        dt = ts_val - self.last_ts
        if not math.isfinite(dt) or dt <= 1e-6 or dt > 0.25:
            # Stale or non-monotonic timestamp -> cold re-init without velocity spike
            self.x = np.array([z[0], z[1], z[2], 0.0, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([4.0, 4.0, 4.0, 2500.0, 2500.0, 2500.0])
            self.last_ts = ts_val
            return self.x[:3].copy()

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        q = self.process_accel_mm_s2 ** 2
        q11 = 0.25 * (dt ** 4) * q
        q12 = 0.5 * (dt ** 3) * q
        q22 = (dt ** 2) * q
        Q = np.zeros((6, 6), dtype=np.float64)
        for ax in range(3):
            Q[ax, ax] = q11
            Q[ax, ax + 3] = q12
            Q[ax + 3, ax] = q12
            Q[ax + 3, ax + 3] = q22

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        H = np.zeros((3, 6), dtype=np.float64)
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = (self.meas_std_mm ** 2) * np.eye(3, dtype=np.float64)
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        # Clamp velocity magnitude to physical head speed ceiling
        v = self.x[3:6]
        speed = float(np.linalg.norm(v))
        if speed > self.max_speed_mm_s:
            self.x[3:6] = v * (self.max_speed_mm_s / speed)
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ R @ K.T
        self.last_ts = float(ts_s)
        return self.x[:3].copy()

    def predict(self, lookahead_s: float) -> np.ndarray | None:
        """Predict 3D target position `lookahead_s` ahead (clamped to `max_lookahead_s`)."""
        if self.x is None:
            return None
        tau = max(0.0, min(float(lookahead_s), self.max_lookahead_s))
        return (self.x[:3] + self.x[3:6] * tau).copy()

    @property
    def velocity_mm_s(self) -> np.ndarray:
        if self.x is None:
            return np.zeros(3, dtype=np.float64)
        return self.x[3:6].copy()


@dataclass(frozen=True)
class GimbalCommand:
    seq: int
    timestamp_ms: int
    pan_rad: float
    tilt_rad: float
    pan_vel_rad_s: float
    tilt_vel_rad_s: float
    laser_enable: bool
    hold: bool
    park: bool
    state: str
    blank_reasons: tuple[str, ...]
    min_eye_clearance_mm: float | None

    def encode_gb01(self, watchdog_ms: int = 40) -> bytes:
        flags = (
            (GB01_FLAG_LASER_ENABLE if self.laser_enable else 0)
            | (GB01_FLAG_HOLD if self.hold else 0)
            | (GB01_FLAG_PARK if self.park else 0)
        )
        pan_mdeg = int(round(math.degrees(self.pan_rad) * 1000.0))
        tilt_mdeg = int(round(math.degrees(self.tilt_rad) * 1000.0))
        wd = max(1, min(255, int(watchdog_ms)))
        body = struct.pack(
            "<4sIIiiBB",
            GB01_MAGIC,
            self.seq & 0xFFFFFFFF,
            self.timestamp_ms & 0xFFFFFFFF,
            pan_mdeg,
            tilt_mdeg,
            flags,
            wd,
        )
        crc = crc16_ccitt(body)
        return body + struct.pack("<H", crc)


def decode_gb01(frame: bytes) -> dict[str, Any]:
    """Decode and CRC-validate a 24-byte `GB01` gimbal command frame."""
    if len(frame) != GB01_FRAME.size:
        raise ValueError(f"Expected {GB01_FRAME.size} bytes, got {len(frame)}")
    magic, seq, ts_ms, pan_mdeg, tilt_mdeg, flags, wd_ms, crc = GB01_FRAME.unpack(frame)
    if magic != GB01_MAGIC:
        raise ValueError(f"Invalid GB01 magic: {magic!r}")
    expected = crc16_ccitt(frame[:-2])
    if crc != expected:
        raise ValueError(f"GB01 CRC mismatch: got 0x{crc:04x}, expected 0x{expected:04x}")
    return {
        "seq": seq,
        "timestamp_ms": ts_ms,
        "pan_rad": math.radians(pan_mdeg / 1000.0),
        "tilt_rad": math.radians(tilt_mdeg / 1000.0),
        "laser_enable": bool(flags & GB01_FLAG_LASER_ENABLE),
        "hold": bool(flags & GB01_FLAG_HOLD),
        "park": bool(flags & GB01_FLAG_PARK),
        "watchdog_ms": wd_ms,
    }


class GimbalSafetySupervisor:
    """High-rate (60-200 Hz) gimbal controller with swept eye-sphere blanking and PRD v1.0 lock.

    Enforces:
    - Frame-1 laser cut + 0 deg/s hold on ANY occlusion, jump, or non-LOCKED state.
    - Swept eye-sphere geofence: blanks laser OFF while slewing across or near eye spheres.
    - Smooth velocity & acceleration slew-rate limiting.
    - Hardware interlock gate: `laser_enable` stays False unless `hardware_interlock_ok` is True.
    """

    def __init__(
        self,
        hand_eye: GimbalHandEyeCalibration,
        *,
        max_vel_deg_s: float = 180.0,
        max_acc_deg_s2: float = 1800.0,
        lookahead_s: float = 0.030,
        slew_samples: int = 9,
        hardware_interlock_ok: bool = False,
    ) -> None:
        self.hand_eye = hand_eye
        self.max_vel_rad_s = math.radians(max_vel_deg_s)
        self.max_acc_rad_s2 = math.radians(max_acc_deg_s2)
        self.lookahead_s = float(lookahead_s)
        self.slew_samples = max(2, int(slew_samples))
        self.hardware_interlock_ok = bool(hardware_interlock_ok)
        self.kalman = FastFollowKalman3D(max_lookahead_s=max(0.050, lookahead_s))
        self.pan_rad = 0.0
        self.tilt_rad = 0.0
        self.pan_vel = 0.0
        self.tilt_vel = 0.0
        self.seq = 0
        self._last_nir_seq = -1

    def _swept_eye_clearance(
        self,
        pan0: float,
        tilt0: float,
        pan1: float,
        tilt1: float,
        eyes_mm: list[np.ndarray],
        radius_mm: float,
    ) -> tuple[bool, float | None]:
        if not eyes_mm or not math.isfinite(radius_mm) or radius_mm <= 0.0:
            return False, None
        step_rad = math.hypot(pan1 - pan0, tilt1 - tilt0)
        n = max(self.slew_samples, int(math.ceil(step_rad / math.radians(0.20))) + 1)
        half_dtheta = 0.5 * (step_rad / max(1, n - 1))
        sin_half = math.sin(min(math.pi * 0.5, half_dtheta))
        min_clearance = float("inf")
        for k in range(n):
            alpha = k / (n - 1)
            p = pan0 + alpha * (pan1 - pan0)
            t = tilt0 + alpha * (tilt1 - tilt0)
            origin, direction = self.hand_eye.solve_beam_ray(p, t)
            for eye in eyes_mm:
                dist = ray_sphere_distance_mm(origin, direction, eye)
                eye_range = float(np.linalg.norm(eye - origin))
                # Conservative continuous inter-sample chord deviation bound
                chord_margin = eye_range * sin_half
                clearance = dist - chord_margin - radius_mm
                if clearance < min_clearance:
                    min_clearance = clearance
        return (min_clearance > 0.0), min_clearance

    def _slew_step(self, target_pan: float, target_tilt: float, dt_s: float) -> tuple[float, float]:
        dt = max(1e-4, min(0.1, float(dt_s)))
        a = self.max_acc_rad_s2
        max_dv = a * dt
        out = []
        for cur, vel, tgt, limits in (
            (self.pan_rad, self.pan_vel, target_pan, self.hand_eye.pan_limits_rad),
            (self.tilt_rad, self.tilt_vel, target_tilt, self.hand_eye.tilt_limits_rad),
        ):
            lo, hi = limits
            tgt_clamped = max(lo, min(hi, tgt))
            err = tgt_clamped - cur
            # Exact discrete-time braking velocity (zero overshoot under x += v*dt, |dv| <= a*dt)
            v_brake = (-max_dv + math.sqrt(max_dv * max_dv + 8.0 * a * abs(err))) * 0.5
            v_des = math.copysign(min(self.max_vel_rad_s, v_brake), err)
            v_snap = err / dt
            if abs(v_snap) <= self.max_vel_rad_s + 1e-12 and abs(v_snap - vel) <= max_dv + 1e-12:
                new_vel = max(-self.max_vel_rad_s, min(self.max_vel_rad_s, v_snap))
                new_pos = tgt_clamped
            else:
                dv = max(-max_dv, min(max_dv, v_des - vel))
                new_vel = max(-self.max_vel_rad_s, min(self.max_vel_rad_s, vel + dv))
                new_pos = cur + new_vel * dt
            # Enforce mechanical travel bounds strictly while respecting accel bound
            if new_pos < lo or new_pos > hi:
                clamped_pos = max(lo, min(hi, new_pos))
                v_req = (clamped_pos - cur) / dt
                new_vel = max(
                    vel - max_dv,
                    min(vel + max_dv, max(-self.max_vel_rad_s, min(self.max_vel_rad_s, v_req))),
                )
                new_pos = max(lo, min(hi, cur + new_vel * dt))
            out.append((new_pos, new_vel))
        (self.pan_rad, self.pan_vel), (self.tilt_rad, self.tilt_vel) = out
        return self.pan_rad, self.tilt_rad

    def step(
        self,
        nir_state: dict[str, Any],
        *,
        now_s: float,
        dt_s: float,
        operator_enable: bool = False,
    ) -> GimbalCommand:
        """Advance the gimbal supervisor by one control tick (`dt_s`, e.g. 1/60s or 1/200s)."""
        self.seq += 1
        ts_ms = int(round(now_s * 1000.0))
        tracking_state = str(nir_state.get("tracking_state") or "WAITING")
        safety = nir_state.get("safety") or {}
        target = nir_state.get("target") or {}
        epoch = nir_state.get("filter_reset_epoch")
        nir_seq = int(nir_state.get("seq") or 0)

        blank_reasons: list[str] = []
        if tracking_state != "LOCKED":
            blank_reasons.append(f"STATE_{tracking_state}")
        if not target.get("valid"):
            blank_reasons.append("TARGET_INVALID")
        if safety.get("cutoff_laser", True) and not self.hardware_interlock_ok:
            blank_reasons.append("SAFETY_CUTOFF")
        if not self.hardware_interlock_ok:
            blank_reasons.append("HARDWARE_INTERLOCK_UNVERIFIED")
        if not operator_enable:
            blank_reasons.append("OPERATOR_DISABLED")

        # Strict PRD v1.0 occlusion/jump freeze: ZERO chase, ZERO extrapolation!
        if tracking_state != "LOCKED" or not target.get("valid"):
            self.kalman.freeze_velocity()
            if tracking_state in ("OCCLUDED_SAFE_STOP", "WAITING"):
                self.kalman.reset()
            self.pan_vel = 0.0
            self.tilt_vel = 0.0
            return GimbalCommand(
                seq=self.seq,
                timestamp_ms=ts_ms,
                pan_rad=self.pan_rad,
                tilt_rad=self.tilt_rad,
                pan_vel_rad_s=0.0,
                tilt_vel_rad_s=0.0,
                laser_enable=False,
                hold=True,
                park=(tracking_state == "WAITING"),
                state="HOLD_FROZEN" if tracking_state != "WAITING" else "PARKED",
                blank_reasons=tuple(blank_reasons),
                min_eye_clearance_mm=None,
            )

        # Ingest fresh vision frame when seq advances; otherwise propagate Kalman at 60-200 Hz
        center = np.asarray(target["center_cam0_mm"], dtype=np.float64)
        if nir_seq != self._last_nir_seq:
            self.kalman.update(center, now_s, epoch=epoch)
            self._last_nir_seq = nir_seq
        pred_target = self.kalman.predict(self.lookahead_s)
        aim_point = pred_target if pred_target is not None else center

        prev_pan, prev_tilt = self.pan_rad, self.tilt_rad
        goal_pan, goal_tilt, within_limits = self.hand_eye.solve_pan_tilt(aim_point)
        if not within_limits:
            blank_reasons.append("GIMBAL_LIMIT_CLAMPED")

        next_pan, next_tilt = self._slew_step(goal_pan, goal_tilt, dt_s)

        # Swept eye-sphere geofence along the actual step (prev -> next)
        eyes_mm: list[np.ndarray] = []
        for key in ("left_eye_center_cam0_mm", "right_eye_center_cam0_mm"):
            raw = safety.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) == 3 and all(math.isfinite(v) for v in raw):
                eyes_mm.append(np.asarray(raw, dtype=np.float64))
        radius_mm = safety.get("eye_safe_radius_mm")
        if len(eyes_mm) < 2 or radius_mm is None:
            eye_clear = False
            min_clearance = None
            blank_reasons.append("EYE_SPHERES_UNAVAILABLE")
        else:
            eye_clear, min_clearance = self._swept_eye_clearance(
                prev_pan, prev_tilt, next_pan, next_tilt, eyes_mm, float(radius_mm)
            )
            if not eye_clear:
                blank_reasons.append("SLEW_EYE_BLANKING")

        # Also blank if core safety still reports cutoff_laser=True (e.g. RMSE/incidence/intrusion)
        if safety.get("cutoff_laser", True) and "SAFETY_CUTOFF" not in blank_reasons:
            blank_reasons.append("SAFETY_CUTOFF")

        laser_ok = (len(blank_reasons) == 0) and eye_clear
        return GimbalCommand(
            seq=self.seq,
            timestamp_ms=ts_ms,
            pan_rad=next_pan,
            tilt_rad=next_tilt,
            pan_vel_rad_s=self.pan_vel,
            tilt_vel_rad_s=self.tilt_vel,
            laser_enable=laser_ok,
            hold=False,
            park=False,
            state="TRACKING_ARMED" if laser_ok else "TRACKING_BLANKED",
            blank_reasons=tuple(blank_reasons),
            min_eye_clearance_mm=min_clearance,
        )
