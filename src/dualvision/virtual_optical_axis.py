"""Offline virtual optical axis kinematics, ray-surface intersection, and timing gate.

Pure calculation module: never touches hardware, UART, motors, or light emitters.

Coordinate conventions (right-handed, millimeters):
- Base frame (B): stationary gimbal base frame; at (yaw=0, pitch=0) axes align with
  optical convention +X right, +Y down, +Z forward.
- Panel frame (H): rotates with the gimbal head via
      R_BH(yaw, pitch) = R_y(yaw) @ R_x(+pitch)
  so positive yaw rotates +Z toward +X (right) and positive pitch rotates +Z toward -Y (up).
- CAM0 frame (C0): rigidly mounted on Panel (H) via assumed CAD transform (R_HC0, t_HC0_mm):
      p_H = R_HC0 @ p_C0 + t_HC0_mm
      p_B = R_BH(yaw, pitch) @ p_H + pivot_in_base_mm
- Virtual optical axis: rigidly mounted on Panel (H) with origin `emitter_origin_panel_mm`
  and unit direction `emitter_dir_panel` (default [0, 0, 1]).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import cv2
import numpy as np


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def panel_rotation_base_from_panel(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Return 3x3 rotation R_BH mapping Panel (H) vectors to Base (B).

    In right-handed (+X right, +Y down, +Z forward) coordinates:
    - R_y(+yaw) maps +Z -> +X (turn right)
    - R_x(+pitch) maps +Z -> -Y (tilt up)
    """
    return _rot_y(math.radians(yaw_deg)) @ _rot_x(math.radians(pitch_deg))


@dataclass(frozen=True)
class AssumedCadAssembly:
    """Assumed CAD rigid assembly parameters for offline geometric verification."""

    pivot_in_base_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # CAM0 optical center in Panel frame H (mm) and rotation R_HC0
    cam0_in_panel_mm: tuple[float, float, float] = (27.5, -12.0, 2.7)
    cam0_rot_panel_from_cam0: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    # Virtual optical axis aperture origin & direction in Panel frame H
    emitter_origin_panel_mm: tuple[float, float, float] = (0.3, -26.25, 6.0)
    emitter_dir_panel: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Mechanical/software travel limits (deg)
    yaw_limits_deg: tuple[float, float] = (-80.0, 80.0)
    pitch_limits_deg: tuple[float, float] = (-20.0, 45.0)
    assumed_cad: bool = True

    def validate(self) -> None:
        for name, arr in (
            ("pivot_in_base_mm", self.pivot_in_base_mm),
            ("cam0_in_panel_mm", self.cam0_in_panel_mm),
            ("emitter_origin_panel_mm", self.emitter_origin_panel_mm),
            ("emitter_dir_panel", self.emitter_dir_panel),
        ):
            v = np.asarray(arr, dtype=np.float64)
            if v.shape != (3,) or not np.isfinite(v).all():
                raise ValueError(f"Invalid {name}")
        R = np.asarray(self.cam0_rot_panel_from_cam0, dtype=np.float64)
        if R.shape != (3, 3) or not np.isfinite(R).all():
            raise ValueError("Invalid cam0_rot_panel_from_cam0")
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-6):
            raise ValueError("cam0_rot_panel_from_cam0 must be a proper SO(3) rotation")
        d = np.asarray(self.emitter_dir_panel, dtype=np.float64)
        if abs(float(np.linalg.norm(d)) - 1.0) > 1e-6:
            raise ValueError("emitter_dir_panel must be a unit vector")
        if not (self.yaw_limits_deg[0] < self.yaw_limits_deg[1] and self.pitch_limits_deg[0] < self.pitch_limits_deg[1]):
            raise ValueError("Invalid travel limits")


def v56_head_cad_assembly(
    *,
    base_height_mm: float = 100.0,
    neck_flange_to_pitch_mm: float = 24.0,
) -> AssumedCadAssembly:
    """Build v56 head CAD assembly in Base frame (+X right, +Y down, +Z forward).

    Derived from Fusion assembly_head v56 (pitch axis through P=(0,0,0), neck flange 24.0 mm
    below P with zero nominal yaw-pitch axis gap) + 100 mm base height.
    Note: cam0_in_panel_mm uses GC2093 front center (-27.2, -29.35, 8.4) and emitter uses
    lens_holder mouth (0.3, -26.25, 6.0) as CAD proxies; encoder zero/signs and GC8613 pupil
    remain unverified (`assumed_cad=True`).
    """
    return AssumedCadAssembly(
        pivot_in_base_mm=(0.0, -(float(base_height_mm) + float(neck_flange_to_pitch_mm)), 0.0),
        cam0_in_panel_mm=(-27.2, -29.35, 8.4),
        emitter_origin_panel_mm=(0.3, -26.25, 6.0),
        emitter_dir_panel=(0.0, 0.0, 1.0),
        assumed_cad=True,
    )


def cam0_point_to_base(
    p_cam0_mm: Sequence[float],
    yaw_deg: float,
    pitch_deg: float,
    cad: AssumedCadAssembly,
) -> np.ndarray:
    """Transform a 3D point from CAM0 frame at (yaw_deg, pitch_deg) into Base frame B."""
    p = np.asarray(p_cam0_mm, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all() or not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg)):
        raise ValueError("Non-finite point or angle")
    R_hc0 = np.asarray(cad.cam0_rot_panel_from_cam0, dtype=np.float64)
    t_hc0 = np.asarray(cad.cam0_in_panel_mm, dtype=np.float64)
    p_panel = R_hc0 @ p + t_hc0
    R_bh = panel_rotation_base_from_panel(yaw_deg, pitch_deg)
    return R_bh @ p_panel + np.asarray(cad.pivot_in_base_mm, dtype=np.float64)


def base_point_to_cam0(
    p_base_mm: Sequence[float],
    yaw_deg: float,
    pitch_deg: float,
    cad: AssumedCadAssembly,
) -> np.ndarray:
    """Inverse transform: Base frame B -> CAM0 frame at (yaw_deg, pitch_deg)."""
    p = np.asarray(p_base_mm, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all() or not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg)):
        raise ValueError("Non-finite point or angle")
    R_bh = panel_rotation_base_from_panel(yaw_deg, pitch_deg)
    p_panel = R_bh.T @ (p - np.asarray(cad.pivot_in_base_mm, dtype=np.float64))
    R_hc0 = np.asarray(cad.cam0_rot_panel_from_cam0, dtype=np.float64)
    t_hc0 = np.asarray(cad.cam0_in_panel_mm, dtype=np.float64)
    return R_hc0.T @ (p_panel - t_hc0)


def virtual_axis_ray_base(
    yaw_deg: float,
    pitch_deg: float,
    cad: AssumedCadAssembly,
) -> tuple[np.ndarray, np.ndarray]:
    """Return virtual optical axis ray (origin_base_mm, unit_dir_base) at (yaw_deg, pitch_deg)."""
    if not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg)):
        raise ValueError("Non-finite panel angle")
    R_bh = panel_rotation_base_from_panel(yaw_deg, pitch_deg)
    origin_b = R_bh @ np.asarray(cad.emitter_origin_panel_mm, dtype=np.float64) + np.asarray(
        cad.pivot_in_base_mm, dtype=np.float64
    )
    dir_b = R_bh @ np.asarray(cad.emitter_dir_panel, dtype=np.float64)
    dir_b = dir_b / float(np.linalg.norm(dir_b))
    return origin_b, dir_b


@dataclass(frozen=True)
class AimSolution:
    ok: bool
    status: str  # OK | INVALID_DATA | UNREACHABLE_DEADZONE | UNREACHABLE_BEHIND | OUT_OF_RANGE
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    forward_distance_mm: float | None = None
    residual_mm: float | None = None


def solve_panel_angles_for_target(
    target_base_mm: Sequence[float],
    cad: AssumedCadAssembly,
) -> AimSolution:
    """Solve (yaw_deg, pitch_deg) so the forward virtual optical axis passes through target_base_mm.

    Handles non-zero emitter lever-arm offset in Panel frame H.
    Explicitly flags invalid inputs, geometric deadzones, targets behind aperture, and travel limits.
    """
    p = np.asarray(target_base_mm, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all():
        return AimSolution(ok=False, status="INVALID_DATA")
    try:
        cad.validate()
    except ValueError:
        return AimSolution(ok=False, status="INVALID_DATA")

    rel = p - np.asarray(cad.pivot_in_base_mm, dtype=np.float64)
    ox, oy, oz = (float(v) for v in cad.emitter_origin_panel_mm)
    dx, dy, dz = (float(v) for v in cad.emitter_dir_panel)

    # Closed-form exact solution when emitter_dir_panel == (0, 0, 1)
    if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz - 1.0) < 1e-12:
        r_xz = math.hypot(rel[0], rel[2])
        if r_xz <= abs(ox) + 1e-9:
            return AimSolution(ok=False, status="UNREACHABLE_DEADZONE")
        yaw_rad = math.atan2(rel[0], rel[2]) - math.asin(ox / r_xz)
        # After R_y(-yaw): x' = ox, z' = +sqrt(r_xz^2 - ox^2)
        z_prime = rel[0] * math.sin(yaw_rad) + rel[2] * math.cos(yaw_rad)
        r_yz = math.hypot(rel[1], z_prime)
        if r_yz <= abs(oy) + 1e-9:
            return AimSolution(ok=False, status="UNREACHABLE_DEADZONE")
        pitch_rad = math.asin(oy / r_yz) - math.atan2(rel[1], z_prime)
        # After R_x(-pitch): y'' = oy, z'' = -rel[1]*sin(pitch) + z'*cos(pitch)
        z_double = -rel[1] * math.sin(pitch_rad) + z_prime * math.cos(pitch_rad)
        t_fwd = z_double - oz
        if t_fwd <= 1e-6:
            return AimSolution(ok=False, status="UNREACHABLE_BEHIND")
    else:
        # General unit emitter_dir_panel: initialize from nominal direction and refine via damped Gauss-Newton
        r_xz = math.hypot(rel[0], rel[2])
        if r_xz < 1e-6:
            return AimSolution(ok=False, status="UNREACHABLE_DEADZONE")
        yaw_rad = math.atan2(rel[0], rel[2])
        pitch_rad = -math.atan2(rel[1], r_xz)
        o_vec = np.array([ox, oy, oz], dtype=np.float64)
        d_vec = np.array([dx, dy, dz], dtype=np.float64)
        for _ in range(20):
            R = _rot_y(yaw_rad) @ _rot_x(pitch_rad)
            p_h = R.T @ rel
            t_cur = float(np.dot(p_h - o_vec, d_vec))
            err = (p_h - (o_vec + t_cur * d_vec))
            if float(np.linalg.norm(err)) < 1e-10:
                break
            eps = 1e-7
            R_dy = _rot_y(yaw_rad + eps) @ _rot_x(pitch_rad)
            p_dy = R_dy.T @ rel
            e_dy = (p_dy - (o_vec + float(np.dot(p_dy - o_vec, d_vec)) * d_vec) - err) / eps
            R_dp = _rot_y(yaw_rad) @ _rot_x(pitch_rad + eps)
            p_dp = R_dp.T @ rel
            e_dp = (p_dp - (o_vec + float(np.dot(p_dp - o_vec, d_vec)) * d_vec) - err) / eps
            J = np.column_stack((e_dy, e_dp))
            step, *_ = np.linalg.lstsq(J, -err, rcond=None)
            yaw_rad += float(step[0])
            pitch_rad += float(step[1])
        R = _rot_y(yaw_rad) @ _rot_x(pitch_rad)
        p_h = R.T @ rel
        t_fwd = float(np.dot(p_h - o_vec, d_vec))
        if t_fwd <= 1e-6:
            return AimSolution(ok=False, status="UNREACHABLE_BEHIND")

    # Normalize angles to [-180, 180]
    yaw_deg = math.degrees(math.atan2(math.sin(yaw_rad), math.cos(yaw_rad)))
    pitch_deg = math.degrees(math.atan2(math.sin(pitch_rad), math.cos(pitch_rad)))

    origin_b, dir_b = virtual_axis_ray_base(yaw_deg, pitch_deg, cad)
    closest = origin_b + t_fwd * dir_b
    residual = float(np.linalg.norm(closest - p))
    if not math.isfinite(residual) or residual > 1e-3:
        return AimSolution(ok=False, status="UNREACHABLE_DEADZONE", residual_mm=residual)

    if not (cad.yaw_limits_deg[0] <= yaw_deg <= cad.yaw_limits_deg[1]
            and cad.pitch_limits_deg[0] <= pitch_deg <= cad.pitch_limits_deg[1]):
        return AimSolution(
            ok=False,
            status="OUT_OF_RANGE",
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            forward_distance_mm=t_fwd,
            residual_mm=residual,
        )

    return AimSolution(
        ok=True,
        status="OK",
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        forward_distance_mm=t_fwd,
        residual_mm=residual,
    )


# ---------------------------------------------------------------------------
# Simulated surfaces & forward first-hit ray intersection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlaneSurface:
    point_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    max_radius_mm: float | None = None


@dataclass(frozen=True)
class SphereSurface:
    center_mm: tuple[float, float, float]
    radius_mm: float


@dataclass(frozen=True)
class TriangleMeshSurface:
    """Simulated surface composed of triangles: shape (M, 3, 3) in Base frame (mm)."""

    triangles_mm: np.ndarray


Surface = PlaneSurface | SphereSurface | TriangleMeshSurface


@dataclass(frozen=True)
class SpotResult:
    ok: bool
    status: str  # OK | NO_SURFACE | NO_INTERSECTION | INVALID_DATA
    spot_base_mm: tuple[float, float, float] | None = None
    t_mm: float | None = None
    surface_index: int | None = None


def _ray_triangle_t(origin: np.ndarray, direction: np.ndarray, tri: np.ndarray, eps: float = 1e-9) -> float | None:
    """Möller–Trumbore ray-triangle intersection returning strictly forward t > eps."""
    v0, v1, v2 = tri[0], tri[1], tri[2]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * float(np.dot(s, h))
    if u < -1e-9 or u > 1.0 + 1e-9:
        return None
    q = np.cross(s, e1)
    v = f * float(np.dot(direction, q))
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return None
    t = f * float(np.dot(e2, q))
    return t if t > eps else None


def intersect_virtual_axis_with_surfaces(
    origin_base_mm: Sequence[float],
    dir_base: Sequence[float],
    surfaces: Sequence[Surface] | None,
) -> SpotResult:
    """Compute the FIRST forward (t > 0) intersection of the virtual optical axis ray.

    If `surfaces` is None or empty, strictly returns status='NO_SURFACE' and spot_base_mm=None.
    """
    o = np.asarray(origin_base_mm, dtype=np.float64)
    d = np.asarray(dir_base, dtype=np.float64)
    if o.shape != (3,) or d.shape != (3,) or not (np.isfinite(o).all() and np.isfinite(d).all()):
        return SpotResult(ok=False, status="INVALID_DATA")
    dn = float(np.linalg.norm(d))
    if abs(dn - 1.0) > 1e-5:
        return SpotResult(ok=False, status="INVALID_DATA")
    d = d / dn

    if surfaces is None or len(surfaces) == 0:
        return SpotResult(ok=False, status="NO_SURFACE")

    best_t = math.inf
    best_idx: int | None = None
    eps = 1e-6

    for idx, surf in enumerate(surfaces):
        if isinstance(surf, PlaneSurface):
            p0 = np.asarray(surf.point_mm, dtype=np.float64)
            n = np.asarray(surf.normal, dtype=np.float64)
            nn = float(np.linalg.norm(n))
            if not (np.isfinite(p0).all() and np.isfinite(n).all()) or nn < 1e-9:
                return SpotResult(ok=False, status="INVALID_DATA")
            n = n / nn
            denom = float(np.dot(d, n))
            if abs(denom) > 1e-9:
                t = float(np.dot(p0 - o, n)) / denom
                if t > eps:
                    hit = o + t * d
                    if surf.max_radius_mm is None or float(np.linalg.norm(hit - p0)) <= surf.max_radius_mm + 1e-9:
                        if t < best_t:
                            best_t = t
                            best_idx = idx
        elif isinstance(surf, SphereSurface):
            c = np.asarray(surf.center_mm, dtype=np.float64)
            r = float(surf.radius_mm)
            if not np.isfinite(c).all() or not math.isfinite(r) or r <= 0:
                return SpotResult(ok=False, status="INVALID_DATA")
            oc = o - c
            b = float(np.dot(oc, d))
            disc = b * b - (float(np.dot(oc, oc)) - r * r)
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for t in (-b - sq, -b + sq):
                    if t > eps and t < best_t:
                        best_t = t
                        best_idx = idx
        elif isinstance(surf, TriangleMeshSurface):
            tris = np.asarray(surf.triangles_mm, dtype=np.float64)
            if tris.ndim != 3 or tris.shape[1:] != (3, 3) or not np.isfinite(tris).all():
                return SpotResult(ok=False, status="INVALID_DATA")
            for tri in tris:
                t = _ray_triangle_t(o, d, tri, eps=eps)
                if t is not None and t < best_t:
                    best_t = t
                    best_idx = idx
        else:
            return SpotResult(ok=False, status="INVALID_DATA")

    if not math.isfinite(best_t) or best_idx is None:
        return SpotResult(ok=False, status="NO_INTERSECTION")

    hit = o + best_t * d
    return SpotResult(
        ok=True,
        status="OK",
        spot_base_mm=(float(hit[0]), float(hit[1]), float(hit[2])),
        t_mm=float(best_t),
        surface_index=best_idx,
    )


# ---------------------------------------------------------------------------
# Exposure / Angle-Readback Timing & Inter-Exposure Rotation Gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AngleReadbackSample:
    timestamp_us: int | None
    yaw_deg: float
    pitch_deg: float


@dataclass(frozen=True)
class StereoTimingGateConfig:
    max_pair_skew_us: int = 20_000
    max_frame_age_us: int = 80_000
    max_angle_mismatch_us: int = 20_000
    max_angle_age_us: int = 70_000
    max_inter_exposure_rot_deg: float = 0.05
    require_stereo_accepted: bool = False


@dataclass(frozen=True)
class FrameGateDecision:
    accepted: bool
    reasons: tuple[str, ...]
    interpolated_yaw_deg: float | None = None
    interpolated_pitch_deg: float | None = None
    inter_exposure_rot_deg: float | None = None


def evaluate_exposure_angle_gate(
    *,
    cam0_ts_us: int | None,
    cam1_ts_us: int | None,
    eval_ts_us: int | None,
    angle_samples: Iterable[AngleReadbackSample],
    cfg: StereoTimingGateConfig = StereoTimingGateConfig(),
    stereo_accepted: bool = True,
    motion_comp_verified: bool = False,
) -> FrameGateDecision:
    """Fail-closed frame gate checking timestamps, angle freshness/alignment, and inter-exposure rotation."""
    reasons: list[str] = []

    if cfg.require_stereo_accepted and not stereo_accepted:
        reasons.append("STEREO_NOT_ACCEPTED")

    if cam0_ts_us is None or cam1_ts_us is None or eval_ts_us is None:
        reasons.append("TIMESTAMP_UNKNOWN")
        return FrameGateDecision(accepted=False, reasons=tuple(reasons))

    if cam0_ts_us <= 0 or cam1_ts_us <= 0 or eval_ts_us <= 0:
        reasons.append("TIMESTAMP_INVALID")
        return FrameGateDecision(accepted=False, reasons=tuple(reasons))

    t_old = min(cam0_ts_us, cam1_ts_us)
    t_new = max(cam0_ts_us, cam1_ts_us)
    if t_new > eval_ts_us:
        reasons.append("TIMESTAMP_FUTURE")
    if (t_new - t_old) > cfg.max_pair_skew_us:
        reasons.append("PAIR_SKEW_EXCEEDED")
    if eval_ts_us >= t_old and (eval_ts_us - t_old) > cfg.max_frame_age_us:
        reasons.append("FRAME_STALE")

    valid_samples = [
        s for s in angle_samples
        if s.timestamp_us is not None and s.timestamp_us > 0
        and math.isfinite(s.yaw_deg) and math.isfinite(s.pitch_deg)
    ]
    if not valid_samples:
        reasons.append("ANGLE_TIMESTAMP_UNKNOWN")
        return FrameGateDecision(accepted=False, reasons=tuple(reasons))

    valid_samples.sort(key=lambda s: int(s.timestamp_us))
    newest = valid_samples[-1]
    if newest.timestamp_us > eval_ts_us:
        reasons.append("ANGLE_TIMESTAMP_FUTURE")
    elif (eval_ts_us - int(newest.timestamp_us)) > cfg.max_angle_age_us:
        reasons.append("ANGLE_STALE")

    def sample_at(t_us: int) -> tuple[float, float, int]:
        # Interpolate if bracketed within max_angle_mismatch_us, else report nearest mismatch
        before = [s for s in valid_samples if int(s.timestamp_us) <= t_us]
        after = [s for s in valid_samples if int(s.timestamp_us) >= t_us]
        if before and after:
            s0, s1 = before[-1], after[0]
            t0, t1 = int(s0.timestamp_us), int(s1.timestamp_us)
            if t0 == t1:
                return s0.yaw_deg, s0.pitch_deg, 0
            span = t1 - t0
            w = (t_us - t0) / span
            yaw = s0.yaw_deg + w * (s1.yaw_deg - s0.yaw_deg)
            pitch = s0.pitch_deg + w * (s1.pitch_deg - s0.pitch_deg)
            return yaw, pitch, min(t_us - t0, t1 - t_us)
        nearest = before[-1] if before else after[0]
        return nearest.yaw_deg, nearest.pitch_deg, abs(t_us - int(nearest.timestamp_us))

    y0, p0, mis0 = sample_at(cam0_ts_us)
    y1, p1, mis1 = sample_at(cam1_ts_us)
    t_mid = (cam0_ts_us + cam1_ts_us) // 2
    ym, pm, mism = sample_at(t_mid)

    if max(mis0, mis1, mism) > cfg.max_angle_mismatch_us:
        reasons.append("ANGLE_TIME_MISMATCH")

    inter_rot = math.hypot(y1 - y0, p1 - p0)
    if inter_rot > cfg.max_inter_exposure_rot_deg and not motion_comp_verified:
        reasons.append("INTER_EXPOSURE_ROTATION_UNCOMPENSATED")

    if reasons:
        return FrameGateDecision(
            accepted=False,
            reasons=tuple(reasons),
            interpolated_yaw_deg=ym,
            interpolated_pitch_deg=pm,
            inter_exposure_rot_deg=inter_rot,
        )

    return FrameGateDecision(
        accepted=True,
        reasons=(),
        interpolated_yaw_deg=ym,
        interpolated_pitch_deg=pm,
        inter_exposure_rot_deg=inter_rot,
    )


# Canonical 25-point (P0-P24) anatomical face + neck surface mesh triangles
FACE_NECK_25PT_TRIANGLES: tuple[tuple[int, int, int], ...] = (
    # Nose bridge & mid-face
    (4, 0, 5),
    (4, 2, 5),
    (5, 0, 7),
    (5, 2, 8),
    (5, 7, 6),
    (5, 8, 6),
    (6, 7, 11),
    (6, 8, 11),
    # Cheeks & zygomatic
    (0, 1, 13),
    (0, 13, 7),
    (2, 3, 14),
    (2, 14, 8),
    (7, 13, 9),
    (7, 9, 11),
    (8, 14, 10),
    (8, 10, 11),
    # Lower face / mouth / chin
    (11, 9, 12),
    (11, 10, 12),
    (13, 15, 9),
    (9, 15, 12),
    (14, 17, 10),
    (10, 17, 12),
    # Ears / temples
    (1, 16, 15),
    (1, 15, 13),
    (3, 18, 17),
    (3, 17, 14),
    # Neck
    (12, 21, 20),
    (12, 22, 20),
    (20, 21, 19),
    (20, 22, 19),
    (21, 23, 19),
    (22, 24, 19),
    (15, 21, 12),
    (17, 22, 12),
)


def virtual_axis_ray_cam0(cad: AssumedCadAssembly) -> tuple[np.ndarray, np.ndarray]:
    """Return the virtual optical axis ray (origin_cam0_mm, unit_dir_cam0) in instantaneous CAM0 frame.

    Because both CAM0 and the light aperture are rigidly mounted on the Panel (H),
    this ray in CAM0 frame is independent of gimbal rotation angles.
    """
    cad.validate()
    R_hc0 = np.asarray(cad.cam0_rot_panel_from_cam0, dtype=np.float64)
    t_hc0 = np.asarray(cad.cam0_in_panel_mm, dtype=np.float64)
    o_h = np.asarray(cad.emitter_origin_panel_mm, dtype=np.float64)
    d_h = np.asarray(cad.emitter_dir_panel, dtype=np.float64)
    origin_c0 = R_hc0.T @ (o_h - t_hc0)
    dir_c0 = R_hc0.T @ d_h
    dir_c0 = dir_c0 / float(np.linalg.norm(dir_c0))
    return origin_c0, dir_c0


@dataclass(frozen=True)
class FaceVirtualSpotResult:
    ok: bool
    status: str  # OK | NO_SURFACE | NO_INTERSECTION | INVALID_DATA
    approximation_label: str
    valid_triangle_count: int
    mesh_mode: str = "canonical"  # canonical | delaunay_fallback | none
    ray_origin_cam0_mm: tuple[float, float, float] | None = None
    ray_dir_cam0: tuple[float, float, float] | None = None
    spot_cam0_mm: tuple[float, float, float] | None = None
    spot_base_mm: tuple[float, float, float] | None = None
    forward_distance_mm: float | None = None
    hit_triangle_indices: tuple[int, int, int] | None = None
    nearest_landmark_idx: int | None = None
    nearest_landmark_dist_mm: float | None = None
    dist_to_p12_mm: float | None = None
    dist_to_p6_mm: float | None = None


def _delaunay_triangles_xy(valid_pts: dict[int, np.ndarray]) -> list[tuple[int, int, int]]:
    """Build 2D Delaunay triangles in (X, Y) over currently valid 3D landmarks (no stale data)."""
    if len(valid_pts) < 3:
        return []
    ids = sorted(valid_pts.keys())
    xy = np.array([[float(valid_pts[i][0]), float(valid_pts[i][1])] for i in ids], dtype=np.float64)
    min_x, min_y = float(np.min(xy[:, 0])) - 50.0, float(np.min(xy[:, 1])) - 50.0
    max_x, max_y = float(np.max(xy[:, 0])) + 50.0, float(np.max(xy[:, 1])) + 50.0
    if max_x - min_x < 1.0 or max_y - min_y < 1.0:
        return []
    subdiv = cv2.Subdiv2D((min_x, min_y, max_x - min_x, max_y - min_y))
    for x, y in xy:
        subdiv.insert((float(x), float(y)))
    raw_tris = subdiv.getTriangleList()
    out: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for t in raw_tris:
        pts_t = [(float(t[0]), float(t[1])), (float(t[2]), float(t[3])), (float(t[4]), float(t[5]))]
        matched: list[int] = []
        ok = True
        for px, py in pts_t:
            d2 = (xy[:, 0] - px) ** 2 + (xy[:, 1] - py) ** 2
            j = int(np.argmin(d2))
            if float(d2[j]) > 1e-2:
                ok = False
                break
            matched.append(ids[j])
        if ok and len(set(matched)) == 3:
            key = tuple(sorted(matched))
            if key not in seen:
                seen.add(key)
                out.append((matched[0], matched[1], matched[2]))
    return out


def estimate_face_surface_virtual_spot(
    points_3d_cam0_mm: Sequence[Sequence[float]],
    cad: AssumedCadAssembly | None = None,
    *,
    act_yaw_deg: float | None = None,
    act_pitch_deg: float | None = None,
    min_valid_z_mm: float = 100.0,
) -> FaceVirtualSpotResult:
    """Intersect the CAD-proxy virtual optical axis with the 25-point triangulated face/neck surface.

    Pure calculation in CAM0 mm frame (optionally also transforms the hit spot into Base frame B
    when act_yaw_deg and act_pitch_deg are provided). Never fabricates a spot if no valid face
    surface exists or if the ray misses the face.
    """
    cfg = cad if cad is not None else v56_head_cad_assembly()
    approx_label = "v56_cad_proxy_uncalibrated_optics" if cfg.assumed_cad else "calibrated_optics"
    try:
        origin_c0, dir_c0 = virtual_axis_ray_cam0(cfg)
    except ValueError:
        return FaceVirtualSpotResult(
            ok=False,
            status="INVALID_DATA",
            approximation_label=approx_label,
            valid_triangle_count=0,
        )

    if not isinstance(points_3d_cam0_mm, Sequence) or len(points_3d_cam0_mm) < 13:
        return FaceVirtualSpotResult(
            ok=False,
            status="NO_SURFACE",
            approximation_label=approx_label,
            valid_triangle_count=0,
            ray_origin_cam0_mm=tuple(float(x) for x in origin_c0),
            ray_dir_cam0=tuple(float(x) for x in dir_c0),
        )

    valid_pts: dict[int, np.ndarray] = {}
    for idx, pt in enumerate(points_3d_cam0_mm):
        if idx >= 25:
            continue
        raw_xyz = pt.get("xyz_mm") if isinstance(pt, dict) else pt
        if isinstance(pt, dict) and pt.get("source") == 0:
            continue
        if not isinstance(raw_xyz, (Sequence, np.ndarray)) or len(raw_xyz) != 3:
            continue
        arr = np.asarray(raw_xyz, dtype=np.float64)
        if np.isfinite(arr).all() and arr[2] >= min_valid_z_mm:
            valid_pts[idx] = arr

    tri_list: list[np.ndarray] = []
    tri_ids: list[tuple[int, int, int]] = []
    for a, b, c in FACE_NECK_25PT_TRIANGLES:
        if a in valid_pts and b in valid_pts and c in valid_pts:
            pa, pb, pc = valid_pts[a], valid_pts[b], valid_pts[c]
            if float(np.linalg.norm(np.cross(pb - pa, pc - pa))) > 1e-6:
                tri_list.append(np.stack([pa, pb, pc], axis=0))
                tri_ids.append((a, b, c))

    best_t: float | None = None
    best_hit: np.ndarray | None = None
    best_tri: tuple[int, int, int] | None = None
    mesh_mode = "canonical"
    for tri, tids in zip(tri_list, tri_ids):
        res = intersect_virtual_axis_with_surfaces(
            origin_c0, dir_c0, [TriangleMeshSurface(triangles_mm=tri[None, :, :])]
        )
        if res.ok and res.t_mm is not None and res.spot_base_mm is not None:
            if best_t is None or res.t_mm < best_t:
                best_t = float(res.t_mm)
                best_hit = np.asarray(res.spot_base_mm, dtype=np.float64)
                best_tri = tids

    # If a single landmark dropped out creating a hole in canonical triangles,
    # bridge strictly across currently valid 3D landmarks via 2D Delaunay (still inside convex hull).
    if best_hit is None and len(valid_pts) >= 3:
        del_ids = _delaunay_triangles_xy(valid_pts)
        for a, b, c in del_ids:
            pa, pb, pc = valid_pts[a], valid_pts[b], valid_pts[c]
            if float(np.linalg.norm(np.cross(pb - pa, pc - pa))) <= 1e-6:
                continue
            tri = np.stack([pa, pb, pc], axis=0)
            res = intersect_virtual_axis_with_surfaces(
                origin_c0, dir_c0, [TriangleMeshSurface(triangles_mm=tri[None, :, :])]
            )
            if res.ok and res.t_mm is not None and res.spot_base_mm is not None:
                if best_t is None or res.t_mm < best_t:
                    best_t = float(res.t_mm)
                    best_hit = np.asarray(res.spot_base_mm, dtype=np.float64)
                    best_tri = (a, b, c)
                    mesh_mode = "delaunay_fallback"
        if not tri_list and del_ids:
            tri_list = [np.stack([valid_pts[a], valid_pts[b], valid_pts[c]], axis=0) for a, b, c in del_ids]

    if not tri_list:
        return FaceVirtualSpotResult(
            ok=False,
            status="NO_SURFACE",
            approximation_label=approx_label,
            valid_triangle_count=0,
            mesh_mode="none",
            ray_origin_cam0_mm=tuple(float(x) for x in origin_c0),
            ray_dir_cam0=tuple(float(x) for x in dir_c0),
        )

    if best_hit is None or best_t is None or best_tri is None:
        return FaceVirtualSpotResult(
            ok=False,
            status="NO_INTERSECTION",
            approximation_label=approx_label,
            valid_triangle_count=len(tri_list),
            mesh_mode="none",
            ray_origin_cam0_mm=tuple(float(x) for x in origin_c0),
            ray_dir_cam0=tuple(float(x) for x in dir_c0),
        )

    nearest_idx: int | None = None
    nearest_dist: float | None = None
    for idx, pt in valid_pts.items():
        d_mm = float(np.linalg.norm(best_hit - pt))
        if nearest_dist is None or d_mm < nearest_dist:
            nearest_dist = d_mm
            nearest_idx = idx

    dist_p12 = float(np.linalg.norm(best_hit - valid_pts[12])) if 12 in valid_pts else None
    dist_p6 = float(np.linalg.norm(best_hit - valid_pts[6])) if 6 in valid_pts else None

    spot_base: tuple[float, float, float] | None = None
    if act_yaw_deg is not None and act_pitch_deg is not None and math.isfinite(act_yaw_deg) and math.isfinite(act_pitch_deg):
        sb = cam0_point_to_base(best_hit, act_yaw_deg, act_pitch_deg, cfg)
        spot_base = (float(sb[0]), float(sb[1]), float(sb[2]))

    return FaceVirtualSpotResult(
        ok=True,
        status="OK",
        approximation_label=approx_label,
        valid_triangle_count=len(tri_list),
        mesh_mode=mesh_mode,
        ray_origin_cam0_mm=tuple(float(x) for x in origin_c0),
        ray_dir_cam0=tuple(float(x) for x in dir_c0),
        spot_cam0_mm=(float(best_hit[0]), float(best_hit[1]), float(best_hit[2])),
        spot_base_mm=spot_base,
        forward_distance_mm=best_t,
        hit_triangle_indices=best_tri,
        nearest_landmark_idx=nearest_idx,
        nearest_landmark_dist_mm=nearest_dist,
        dist_to_p12_mm=dist_p12,
        dist_to_p6_mm=dist_p6,
    )
