"""Zero-light closed-loop virtual optical axis follower for DualVision.

Uses the v56 CAD-proxy virtual optical axis in CAM0 frame and empirically verified
board 3 motor signs (yaw_sign_right=+1, pitch_sign_up=+1) to aim the virtual optical
axis smoothly onto a selected facial landmark (default: P6 nose tip).

Hard safety invariant:
- Light output is ALWAYS hardcoded OFF (red_on=False, ir_on=False, red_ma=0, ir_ma=0).
- Soft travel limits, per-tick step clamping, deadband anti-jitter, and instant E-STOP.
"""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable
import urllib.parse
import urllib.request

import cv2
import numpy as np

from .calibration import StereoCalibration, load_calibration
from .virtual_optical_axis import v56_head_cad_assembly, virtual_axis_ray_cam0

# Empirically verified on Board 3 via ±3° zero-light phase-correlation probe (2026-12-22):
#   Yaw +3°   -> scene shifts left  (dx=-10.60 px) => camera turns RIGHT => yaw_sign_right = +1
#   Pitch +3° -> scene shifts down  (dy=+12.24 px) => camera tilts UP    => pitch_sign_up  = +1
BOARD3_YAW_SIGN_RIGHT = 1
BOARD3_PITCH_SIGN_UP = 1

ALLOWED_TARGETS: dict[int, str] = {
    6: "P6 鼻尖",
    12: "P12 下巴尖",
    11: "P11 上唇中点",
    9: "P9 左嘴角",
    10: "P10 右嘴角",
    13: "P13 左颧骨",
    14: "P14 右颧骨",
    4: "P4 鼻根",
}


@dataclass(frozen=True)
class FollowConfig:
    yaw_sign_right: int = BOARD3_YAW_SIGN_RIGHT
    pitch_sign_up: int = BOARD3_PITCH_SIGN_UP
    kp: float = 1.0
    min_step_deg: float = 0.50
    deadband_enter_deg: float = 0.25
    deadband_exit_deg: float = 0.45
    max_step_deg: float = 10.0
    yaw_min_deg: float = -140.0
    yaw_max_deg: float = 140.0
    pitch_min_deg: float = 1.0
    pitch_max_deg: float = 60.0
    min_valid_z_mm: float = 200.0
    max_valid_z_mm: float = 1500.0
    tick_hz: float = 30.0


@dataclass(frozen=True)
class FollowStepResult:
    state: str  # TRACKING | DEADBAND | HOLDING
    cmd_yaw_deg: float
    cmd_pitch_deg: float
    err_yaw_deg: float | None = None
    err_pitch_deg: float | None = None
    target_cam0_mm: tuple[float, float, float] | None = None
    target_source: str = "none"  # stereo_3d | mono_depth_hold | none


def _axis_step(err: float, *, in_deadband: bool, cfg: FollowConfig) -> tuple[float, bool]:
    """Compute snappy, overshoot-free single-axis step with hysteresis deadband."""
    mag = abs(err)
    thresh = cfg.deadband_exit_deg if in_deadband else cfg.deadband_enter_deg
    if mag < thresh:
        return 0.0, True
    # Proportional gain + minimum terminal approach speed, never exceeding |err| (prevents overshoot)
    raw = max(cfg.kp * mag, min(mag, cfg.min_step_deg))
    step_mag = min(cfg.max_step_deg, raw)
    return math.copysign(step_mag, err), False


def compute_virtual_axis_aim_step(
    *,
    act_yaw_deg: float,
    act_pitch_deg: float,
    target_cam0_mm: tuple[float, float, float] | None,
    ray_origin_cam0_mm: tuple[float, float, float],
    cfg: FollowConfig,
    prev_cmd_yaw_deg: float | None = None,
    prev_cmd_pitch_deg: float | None = None,
    was_in_deadband: bool = False,
) -> FollowStepResult:
    """Pure-function single closed-loop step from CAM0 target 3D point to safe motor command."""
    base_yaw = float(prev_cmd_yaw_deg if prev_cmd_yaw_deg is not None else act_yaw_deg)
    base_pitch = float(prev_cmd_pitch_deg if prev_cmd_pitch_deg is not None else act_pitch_deg)
    base_yaw = max(cfg.yaw_min_deg, min(cfg.yaw_max_deg, base_yaw))
    base_pitch = max(cfg.pitch_min_deg, min(cfg.pitch_max_deg, base_pitch))

    if target_cam0_mm is None or len(target_cam0_mm) != 3 or not all(math.isfinite(x) for x in target_cam0_mm):
        return FollowStepResult(
            state="HOLDING",
            cmd_yaw_deg=round(base_yaw, 2),
            cmd_pitch_deg=round(base_pitch, 2),
        )

    px, py, pz = float(target_cam0_mm[0]), float(target_cam0_mm[1]), float(target_cam0_mm[2])
    ox, oy, oz = float(ray_origin_cam0_mm[0]), float(ray_origin_cam0_mm[1]), float(ray_origin_cam0_mm[2])
    dz = pz - oz
    if dz < cfg.min_valid_z_mm or dz > cfg.max_valid_z_mm:
        return FollowStepResult(
            state="HOLDING",
            cmd_yaw_deg=round(base_yaw, 2),
            cmd_pitch_deg=round(base_pitch, 2),
        )

    # In CAM0 (+X right, +Y down, +Z forward):
    # - target to the right (dx > 0) requires turning RIGHT
    # - target above (dy < 0) requires tilting UP
    err_right_deg = math.degrees(math.atan2(px - ox, dz))
    err_up_deg = math.degrees(math.atan2(-(py - oy), dz))

    err_yaw = float(cfg.yaw_sign_right) * err_right_deg
    err_pitch = float(cfg.pitch_sign_up) * err_up_deg

    step_y, db_y = _axis_step(err_yaw, in_deadband=was_in_deadband, cfg=cfg)
    step_p, db_p = _axis_step(err_pitch, in_deadband=was_in_deadband, cfg=cfg)
    if db_y and db_p:
        return FollowStepResult(
            state="DEADBAND",
            cmd_yaw_deg=round(base_yaw, 2),
            cmd_pitch_deg=round(base_pitch, 2),
            err_yaw_deg=round(err_yaw, 2),
            err_pitch_deg=round(err_pitch, 2),
            target_cam0_mm=(px, py, pz),
            target_source="stereo_3d",
        )

    # Anchor next command on actual feedback to avoid integrator windup
    next_yaw = max(cfg.yaw_min_deg, min(cfg.yaw_max_deg, float(act_yaw_deg) + step_y))
    next_pitch = max(cfg.pitch_min_deg, min(cfg.pitch_max_deg, float(act_pitch_deg) + step_p))

    return FollowStepResult(
        state="TRACKING",
        cmd_yaw_deg=round(next_yaw, 2),
        cmd_pitch_deg=round(next_pitch, 2),
        err_yaw_deg=round(err_yaw, 2),
        err_pitch_deg=round(err_pitch, 2),
        target_cam0_mm=(px, py, pz),
        target_source="stereo_3d",
    )


def build_zero_light_manual_payload(
    *,
    active: bool,
    motor_on: bool,
    yaw_deg: float,
    pitch_deg: float,
) -> dict[str, Any]:
    """Always construct a strictly zero-light manual UART payload."""
    return {
        "active": bool(active),
        "motor_on": bool(motor_on) if active else False,
        "yaw_deg": round(float(yaw_deg), 1) if active else 0.0,
        "pitch_deg": round(float(pitch_deg), 1) if active else 0.0,
        "red_on": False,
        "ir_on": False,
        "red_ma": 0,
        "ir_ma": 0,
    }


class VirtualSpotFollower:
    """Thread-safe zero-light closed-loop follower talking to board dualvisiond HTTP."""

    def __init__(
        self,
        *,
        daemon_url_getter: Callable[[], str],
        calib_path: Path,
        cfg: FollowConfig | None = None,
    ) -> None:
        self._daemon_url_getter = daemon_url_getter
        self._calib_path = Path(calib_path)
        self._cfg = cfg or FollowConfig()
        cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
        origin_c0, _ = virtual_axis_ray_cam0(cad)
        self._ray_origin = (float(origin_c0[0]), float(origin_c0[1]), float(origin_c0[2]))

        self._lock = threading.Lock()
        self._active = False
        self._target_idx = 6  # Default: P6 nose tip
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._last_z_mm: float = 520.0
        self._last_z_ts: float = 0.0
        self._last_cmd_yaw: float | None = None
        self._last_cmd_pitch: float | None = None
        self._http_conn: http.client.HTTPConnection | None = None
        self._http_host: tuple[str, int] | None = None
        self._status: dict[str, Any] = {
            "active": False,
            "state": "IDLE",
            "target_idx": 6,
            "target_label": ALLOWED_TARGETS[6],
            "zero_light_enforced": True,
            "err_yaw_deg": None,
            "err_pitch_deg": None,
            "cmd_yaw_deg": None,
            "cmd_pitch_deg": None,
            "target_source": "none",
            "last_error": None,
        }

    def set_target(self, target_idx: int) -> dict[str, Any]:
        idx = int(target_idx)
        if idx not in ALLOWED_TARGETS:
            raise ValueError(f"Unsupported target index: {idx}")
        with self._lock:
            self._target_idx = idx
            self._status["target_idx"] = idx
            self._status["target_label"] = ALLOWED_TARGETS[idx]
            return dict(self._status)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def start(self, target_idx: int | None = None) -> dict[str, Any]:
        if target_idx is not None:
            self.set_target(target_idx)
        with self._lock:
            if self._active:
                return dict(self._status)
            self._active = True
            self._stop_evt.clear()
            self._last_cmd_yaw = None
            self._last_cmd_pitch = None
            self._status.update({"active": True, "state": "STARTING", "last_error": None})
            self._thread = threading.Thread(target=self._loop, name="virtual-spot-follow", daemon=True)
            self._thread.start()
            return dict(self._status)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._active = False
            self._stop_evt.set()
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._send_release()
        with self._lock:
            self._status.update(
                {
                    "active": False,
                    "state": "IDLE",
                    "err_yaw_deg": None,
                    "err_pitch_deg": None,
                    "cmd_yaw_deg": None,
                    "cmd_pitch_deg": None,
                    "target_source": "none",
                }
            )
            return dict(self._status)

    def _http_req(self, method: str, path: str, body: bytes | None = None) -> bytes:
        base = self._daemon_url_getter().rstrip("/")
        parsed = urllib.parse.urlparse(base)
        host = parsed.hostname or "192.168.10.103"
        port = parsed.port or 80
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        for _ in range(2):
            try:
                if self._http_conn is None or self._http_host != (host, port):
                    if self._http_conn is not None:
                        try:
                            self._http_conn.close()
                        except Exception:
                            pass
                    self._http_conn = http.client.HTTPConnection(host, port, timeout=1.2)
                    self._http_host = (host, port)
                self._http_conn.request(method, path, body=body, headers=headers)
                resp = self._http_conn.getresponse()
                data = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} on {method} {path}")
                return data
            except Exception:
                if self._http_conn is not None:
                    try:
                        self._http_conn.close()
                    except Exception:
                        pass
                    self._http_conn = None
        raise RuntimeError(f"Board HTTP request failed: {method} {path}")

    def _send_manual(self, payload: dict[str, Any]) -> None:
        # Double-enforce zero light before every wire write
        payload["red_on"] = False
        payload["ir_on"] = False
        payload["red_ma"] = 0
        payload["ir_ma"] = 0
        self._http_req("POST", "/api/aa55/manual", json.dumps(payload).encode("utf-8"))

    def _send_release(self) -> None:
        try:
            self._send_manual(build_zero_light_manual_payload(active=False, motor_on=False, yaw_deg=0.0, pitch_deg=0.0))
        except Exception:
            pass

    def _resolve_target_3d(
        self,
        st: dict[str, Any],
        target_idx: int,
        calib: StereoCalibration | None,
    ) -> tuple[tuple[float, float, float] | None, str]:
        now = time.monotonic()
        pts3d = st.get("points_3d") or []
        if target_idx < len(pts3d):
            raw = pts3d[target_idx]
            xyz = raw.get("xyz_mm") if isinstance(raw, dict) else raw
            src_ok = (not isinstance(raw, dict)) or (raw.get("source", 0) != 0)
            if src_ok and isinstance(xyz, list) and len(xyz) == 3 and all(math.isfinite(v) for v in xyz):
                if self._cfg.min_valid_z_mm <= float(xyz[2]) <= self._cfg.max_valid_z_mm:
                    self._last_z_mm = 0.7 * self._last_z_mm + 0.3 * float(xyz[2]) if self._last_z_ts > 0 else float(xyz[2])
                    self._last_z_ts = now
                    return (float(xyz[0]), float(xyz[1]), float(xyz[2])), "stereo_3d"

        # Seamless fallback: if cam0 2D landmark is valid & recent stereo depth exists (< 1.5s), back-project
        cam0_uv = st.get("cam0_uv") or []
        if (
            calib is not None
            and target_idx < len(cam0_uv)
            and bool(st.get("cam0_face_ok", False))
            and (now - self._last_z_ts) < 1.5
        ):
            uv = cam0_uv[target_idx]
            if isinstance(uv, list) and len(uv) == 2 and (uv[0] > 1.0 or uv[1] > 1.0):
                pt_arr = np.array([[[float(uv[0]), float(uv[1])]]], dtype=np.float64)
                norm = cv2.undistortPoints(pt_arr, calib.cam0.K, calib.cam0.dist_coeffs).reshape(2)
                z = self._last_z_mm
                return (float(norm[0] * z), float(norm[1] * z), float(z)), "mono_depth_hold"

        return None, "none"

    def _loop(self) -> None:
        calib: StereoCalibration | None = None
        if self._calib_path.is_file():
            try:
                calib = load_calibration(self._calib_path)
            except Exception:
                calib = None
        period = 1.0 / max(2.0, self._cfg.tick_hz)

        while not self._stop_evt.is_set():
            t_start = time.monotonic()
            try:
                st = json.loads(self._http_req("GET", "/api/status").decode("utf-8"))
                aa = st.get("aa55") or {}
                if not aa.get("link_ok", False):
                    raise RuntimeError("AA55 UART link_ok=false")
                act_yaw = float(aa.get("act_yaw_deg", 0.0))
                act_pitch = float(aa.get("act_pitch_deg", 0.0))

                with self._lock:
                    target_idx = self._target_idx
                    prev_y = self._last_cmd_yaw
                    prev_p = self._last_cmd_pitch
                    was_db = self._status.get("state") == "DEADBAND"

                tgt_mm, tgt_src = self._resolve_target_3d(st, target_idx, calib)
                step = compute_virtual_axis_aim_step(
                    act_yaw_deg=act_yaw,
                    act_pitch_deg=act_pitch,
                    target_cam0_mm=tgt_mm,
                    ray_origin_cam0_mm=self._ray_origin,
                    cfg=self._cfg,
                    prev_cmd_yaw_deg=prev_y,
                    prev_cmd_pitch_deg=prev_p,
                    was_in_deadband=was_db,
                )
                payload = build_zero_light_manual_payload(
                    active=True,
                    motor_on=True,
                    yaw_deg=step.cmd_yaw_deg,
                    pitch_deg=step.cmd_pitch_deg,
                )
                self._send_manual(payload)

                with self._lock:
                    self._last_cmd_yaw = step.cmd_yaw_deg
                    self._last_cmd_pitch = step.cmd_pitch_deg
                    self._status.update(
                        {
                            "active": True,
                            "state": step.state,
                            "err_yaw_deg": step.err_yaw_deg,
                            "err_pitch_deg": step.err_pitch_deg,
                            "cmd_yaw_deg": step.cmd_yaw_deg,
                            "cmd_pitch_deg": step.cmd_pitch_deg,
                            "target_source": tgt_src,
                            "last_error": None,
                        }
                    )
            except Exception as exc:
                with self._lock:
                    self._status.update({"state": "ERROR", "last_error": str(exc)})
            elapsed = time.monotonic() - t_start
            self._stop_evt.wait(max(0.005, period - elapsed))

        self._send_release()
