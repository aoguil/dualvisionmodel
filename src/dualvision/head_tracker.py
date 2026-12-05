"""Real-time all-angle (frontal, +/-90 deg profile, neck) 6DoF head+neck tracker for Route 1."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Mapping

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .calibration import StereoCalibration
from .canonical_assets import compute_face_angles
from .flame_head import PersonalizedHeadProfile, _apply_5joint_lbs, _rodrigues, evaluate_profile


@dataclass(frozen=True)
class TrackingState:
    """Real-time tracking output across frontal, +/-90 deg profile, and neck targets."""

    R: np.ndarray
    t_mm: np.ndarray
    neck_rotvec: np.ndarray
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    regime: str  # "frontal" | "profile_left" | "profile_right"
    eye_keepout_spheres_cam_mm: np.ndarray  # (2, 4) [cx, cy, cz, radius_mm]
    region_targets_cam_mm: dict[str, np.ndarray]
    anchors_cam_mm: dict[str, np.ndarray]
    tracking_latency_ms: float


class FullHeadTracker:
    """Pure-NumPy real-time 6DoF tracker driven by a compact PersonalizedHeadProfile (< 400 KB).

    Handles:
    - Frontal views (|yaw| <= 45 deg) using 32+ visible facial landmarks;
    - Deep side-profile views (45 < |yaw| <= 90 deg) when half the face is occluded,
      using visible eye/nose/ear/chin anchors plus optional skin surface points;
    - Neck articulation relative to the skull and AI-LED eye safety keepout sphere projection.
    """

    def __init__(self, profile: PersonalizedHeadProfile) -> None:
        self.profile = profile
        self._v_head = profile.v_personalized_mm.astype(np.float64)
        self._v_normals = profile.vertex_normals_mm.astype(np.float64)
        self._skull_idx = np.flatnonzero(profile.region_labels != 8)
        self._skull_tree = cKDTree(self._v_head[self._skull_idx])
        self._neck_idx = np.flatnonzero((profile.region_labels == 8) | (profile.lbs_weights[:, 0] > 0.15))
        self._canonical_468 = profile.canonical_mm_468.astype(np.float64)

        # Precompute target indices for AI LED regions across face, side-face, jaw, and neck
        self._region_target_anchors: dict[str, str] = {
            "forehead": "forehead_center",
            "cheek_left": "left_gonion",
            "cheek_right": "right_gonion",
            "ear_left": "left_ear_tragus",
            "ear_right": "right_ear_tragus",
            "chin": "chin_menton",
            "neck_front": "neck_front",
            "neck_left": "neck_left",
            "neck_right": "neck_right",
            "neck_back": "neck_back",
        }

    @staticmethod
    def _weighted_rigid(src: np.ndarray, dst: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)
        c0, c1 = w @ src, w @ dst
        a, b = src - c0, dst - c1
        u, s, vt = np.linalg.svd((a * w[:, None]).T @ b)
        if s[1] <= 1e-9:
            raise ValueError("Degenerate 3D observations in tracker")
        sign = np.ones(3, dtype=np.float64)
        if np.linalg.det(vt.T @ u.T) < 0:
            sign[-1] = -1.0
        R = (vt.T * sign) @ u.T
        return R, c1 - R @ c0

    def _icp_polish(
        self,
        surface_cam0_mm: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        iters: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(surface_cam0_mm) < 20:
            return R, t
        pts = surface_cam0_mm[:: max(1, len(surface_cam0_mm) // 300)][:300]
        v_sub = self._v_head[self._skull_idx]
        n_sub = self._v_normals[self._skull_idx]
        for _ in range(iters):
            pts_head = (pts - t) @ R
            dists, nn = self._skull_tree.query(pts_head)
            keep = dists <= 10.0
            if int(keep.sum()) < 16:
                break
            p_cam = pts[keep]
            q_cam = v_sub[nn[keep]] @ R.T + t
            n_cam = n_sub[nn[keep]] @ R.T
            r = np.sum(n_cam * (p_cam - q_cam), axis=1)
            huber = np.minimum(1.0, 2.5 / np.maximum(np.abs(r), 1e-6))
            A = np.column_stack((np.cross(q_cam - t, n_cam), n_cam))
            Aw = A * huber[:, None]
            step = np.linalg.solve(Aw.T @ A + 1e-3 * np.eye(6), Aw.T @ r)
            drot, dt = step[:3], step[3:]
            if np.linalg.norm(drot) > 0.2 or np.linalg.norm(dt) > 20.0:
                break
            dR, _ = cv2.Rodrigues(drot)
            R = dR @ R
            t = t + dt
        return R, t

    def _estimate_neck_rot(
        self,
        neck_cam0_mm: np.ndarray | None,
        anchor_obs: Mapping[str, tuple[np.ndarray, float]] | None,
        R: np.ndarray,
        t: np.ndarray,
    ) -> np.ndarray:
        rotvec = np.zeros(3, dtype=np.float64)
        neck_targets: list[tuple[int, np.ndarray, float]] = []
        if anchor_obs:
            for name in ("neck_front", "neck_left", "neck_right", "neck_back"):
                if name in anchor_obs and name in self.profile.profile_anchors:
                    xyz, conf = anchor_obs[name]
                    neck_targets.append((self.profile.profile_anchors[name], (np.asarray(xyz) - t) @ R, float(conf)))
        has_cloud = neck_cam0_mm is not None and len(neck_cam0_mm) >= 12
        if not neck_targets and not has_cloud:
            return rotvec

        neck_head = (
            (np.asarray(neck_cam0_mm, dtype=np.float64)[:: max(1, len(neck_cam0_mm) // 200)][:200] - t) @ R
            if has_cloud else np.empty((0, 3), dtype=np.float64)
        )
        v_neck_rest = self._v_head[self._neck_idx]
        w_neck = self.profile.lbs_weights[self._neck_idx].astype(np.float64)
        joints = self.profile.joints_mm.astype(np.float64)
        kintree = self.profile.kintree_table

        def _eval_neck_only(rv: np.ndarray) -> np.ndarray:
            v_n, _ = _apply_5joint_lbs(v_neck_rest, joints, w_neck, kintree, neck_rotvec=rv)
            R_inv = _rodrigues(-rv)
            # Translate by skull shift (nose_tip moves with R(rv), which cancels under R_inv)
            v_nose, _ = _apply_5joint_lbs(
                self._v_head[self.profile.profile_anchors["nose_tip"]:self.profile.profile_anchors["nose_tip"] + 1],
                joints,
                self.profile.lbs_weights[self.profile.profile_anchors["nose_tip"]:self.profile.profile_anchors["nose_tip"] + 1].astype(np.float64),
                kintree,
                neck_rotvec=rv,
            )
            return (v_n - v_nose[0]) @ R_inv.T

        anchor_local_targets: list[tuple[int, np.ndarray, float]] = []
        neck_idx_map = {int(v): i for i, v in enumerate(self._neck_idx.tolist())}
        for v_idx, tgt, conf in neck_targets:
            if v_idx in neck_idx_map:
                anchor_local_targets.append((neck_idx_map[v_idx], tgt, conf))

        eps = 2e-3
        for _ in range(3):
            v0 = _eval_neck_only(rotvec)
            dV = np.zeros((3, len(v0), 3), dtype=np.float64)
            for ax in range(3):
                rv = rotvec.copy()
                rv[ax] += eps
                dV[ax] = (_eval_neck_only(rv) - v0) / eps

            H = 8.0 * np.eye(3, dtype=np.float64)
            rhs = -8.0 * rotvec
            if len(neck_head) >= 12:
                dists, nn = cKDTree(v0).query(neck_head)
                keep = dists <= 18.0
                if int(keep.sum()) >= 8:
                    matched = nn[keep]
                    res = neck_head[keep] - v0[matched]
                    Js = dV[:, matched, :].transpose(1, 2, 0)
                    H += np.einsum("nji,njk->ik", Js, Js)
                    rhs += np.einsum("nji,nj->i", Js, res)
            for local_i, tgt, conf in anchor_local_targets:
                Ja = dV[:, local_i, :].T
                H += (conf * 6.0) * (Ja.T @ Ja)
                rhs += (conf * 6.0) * (Ja.T @ (tgt - v0[local_i]))
            delta = np.linalg.solve(H, rhs)
            rotvec = np.clip(rotvec + delta, -0.75, 0.75)
            if np.linalg.norm(delta) < 1e-3:
                break
        return rotvec

    def track_stereo(
        self,
        *,
        landmarks_468_cam0_mm: np.ndarray | None = None,
        landmarks_468_mask: np.ndarray | None = None,
        anchor_points_cam0_mm: Mapping[str, tuple[np.ndarray, float]] | None = None,
        skull_surface_cam0_mm: np.ndarray | None = None,
        neck_surface_cam0_mm: np.ndarray | None = None,
    ) -> TrackingState:
        """Estimate real-time 6DoF head pose, neck rotation, keepout spheres, and region targets."""
        t0 = time.perf_counter()
        src_list: list[np.ndarray] = []
        dst_list: list[np.ndarray] = []
        wt_list: list[np.ndarray] = []

        if landmarks_468_cam0_mm is not None and landmarks_468_mask is not None:
            m = np.asarray(landmarks_468_mask, dtype=bool)
            if int(m.sum()) >= 4:
                src_list.append(self._canonical_468[m])
                dst_list.append(np.asarray(landmarks_468_cam0_mm[m], dtype=np.float64))
                wt_list.append(np.ones(int(m.sum()), dtype=np.float64))

        if anchor_points_cam0_mm:
            for name, (xyz, conf) in anchor_points_cam0_mm.items():
                if name in self.profile.profile_anchors and not name.startswith("neck_"):
                    idx = self.profile.profile_anchors[name]
                    src_list.append(self._v_head[idx:idx + 1])
                    dst_list.append(np.asarray(xyz, dtype=np.float64).reshape(1, 3))
                    wt_list.append(np.array([max(0.1, float(conf)) * 2.5], dtype=np.float64))

        if not src_list:
            raise ValueError("Tracker requires at least 3 visible 3D skull landmarks or anchors")
        src = np.vstack(src_list)
        dst = np.vstack(dst_list)
        w = np.concatenate(wt_list)
        if len(src) < 3:
            raise ValueError(f"Tracker received only {len(src)} 3D correspondence(s); need >= 3")

        R, t = self._weighted_rigid(src, dst, w)
        for _ in range(3):
            err = np.linalg.norm(src @ R.T + t - dst, axis=1)
            cutoff = max(3.5, 2.0 * float(np.median(err)))
            R, t = self._weighted_rigid(src, dst, w * np.minimum(1.0, cutoff / np.maximum(err, 1e-9)))

        if skull_surface_cam0_mm is not None and len(skull_surface_cam0_mm) >= 20:
            R, t = self._icp_polish(np.asarray(skull_surface_cam0_mm, dtype=np.float64), R, t, iters=3)

        neck_rotvec = self._estimate_neck_rot(neck_surface_cam0_mm, anchor_points_cam0_mm, R, t)
        ev = evaluate_profile(self.profile, R=R, t_mm=t, neck_rotvec=neck_rotvec)

        angles = compute_face_angles(R, t)
        euler = angles.pop("euler_deg")
        yaw = float(angles["yaw"])
        pitch = float(euler[1])
        roll = float(euler[2])
        if yaw > 40.0:
            regime = "profile_left"
        elif yaw < -40.0:
            regime = "profile_right"
        else:
            regime = "frontal"

        region_targets = {
            reg_name: ev.anchors_cam_mm[anchor_name]
            for reg_name, anchor_name in self._region_target_anchors.items()
            if anchor_name in ev.anchors_cam_mm
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TrackingState(
            R=R,
            t_mm=t,
            neck_rotvec=neck_rotvec,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            regime=regime,
            eye_keepout_spheres_cam_mm=ev.eye_keepout_cam_mm,
            region_targets_cam_mm=region_targets,
            anchors_cam_mm=ev.anchors_cam_mm,
            tracking_latency_ms=latency_ms,
        )


EYE_SAFE_STOP_MM = 10.0
EYE_SAFE_WARN_MM = 30.0

_SAFETY_BGR = {
    "OK": (153, 211, 52),
    "WARN": (36, 191, 251),
    "STOP": (113, 113, 248),
}


@dataclass(frozen=True)
class AimSafetyState:
    """Aim solution + eye-safety verdict for one target point (NIR_facetracking-compatible)."""

    target_name: str
    target_cam_mm: np.ndarray
    world_mm: np.ndarray  # [x, z, -y] like gimbal_aim.py camera_to_world_axes
    aim_yaw_deg: float
    aim_pitch_deg: float
    eye_clearance_mm: float
    safety: str  # "OK" | "WARN" | "STOP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target_name,
            "target_cam_mm": [float(v) for v in self.target_cam_mm],
            "world_mm": [float(v) for v in self.world_mm],
            "aim_yaw_deg": float(self.aim_yaw_deg),
            "aim_pitch_deg": float(self.aim_pitch_deg),
            "eye_clearance_mm": float(self.eye_clearance_mm),
            "safety": self.safety,
        }


def compute_eye_safety_clearance_mm(eye_keepout_spheres_cam_mm: np.ndarray, target_cam_mm: np.ndarray) -> float:
    """Minimum distance from the camera->target ray segment to the eye keepout spheres (mm)."""
    spheres = np.asarray(eye_keepout_spheres_cam_mm, dtype=np.float64).reshape(-1, 4)
    p = np.asarray(target_cam_mm, dtype=np.float64).reshape(3)
    p_dot = float(p @ p)
    best = 1e9
    for cx, cy, cz, rad in spheres:
        c = np.array([cx, cy, cz])
        u = float(np.clip((c @ p) / p_dot, 0.0, 1.0)) if p_dot > 1e-9 else 0.0
        best = min(best, float(np.linalg.norm(u * p - c)) - float(rad))
    return float(best)


def safety_level(clearance_mm: float) -> str:
    if clearance_mm < EYE_SAFE_STOP_MM:
        return "STOP"
    if clearance_mm < EYE_SAFE_WARN_MM:
        return "WARN"
    return "OK"


def compute_aim_safety(
    state: TrackingState,
    *,
    target_name: str = "neck_front",
    target_cam_mm: np.ndarray | None = None,
) -> AimSafetyState:
    """Resolve a target, derive gimbal aim angles and the eye-safety verdict."""
    if target_cam_mm is None:
        if target_name in state.anchors_cam_mm:
            target_cam_mm = state.anchors_cam_mm[target_name]
        elif target_name in state.region_targets_cam_mm:
            target_cam_mm = state.region_targets_cam_mm[target_name]
        else:
            raise KeyError(f"Unknown aim target: {target_name}")
    tgt = np.asarray(target_cam_mm, dtype=np.float64).reshape(3)
    x, y, z = (float(v) for v in tgt)
    r_h = float(np.hypot(x, z))
    yaw = float(np.degrees(np.arctan2(x, z)))
    pitch = float(np.degrees(np.arctan2(-y, r_h)))
    clearance = compute_eye_safety_clearance_mm(state.eye_keepout_spheres_cam_mm, tgt)
    return AimSafetyState(
        target_name=target_name,
        target_cam_mm=tgt,
        world_mm=np.array([x, z, -y], dtype=np.float64),
        aim_yaw_deg=yaw,
        aim_pitch_deg=pitch,
        eye_clearance_mm=clearance,
        safety=safety_level(clearance),
    )


_OVERLAY_ANCHORS = (
    "nose_tip", "chin_menton", "left_ear_tragus", "right_ear_tragus", "left_gonion",
    "right_gonion", "neck_front", "neck_left", "neck_right", "forehead_center",
)


def _project_cam_points(points_mm: np.ndarray, calib: StereoCalibration, cam_index: int) -> tuple[np.ndarray, np.ndarray]:
    pts = np.ascontiguousarray(np.asarray(points_mm, dtype=np.float64).reshape(-1, 3))
    if cam_index == 0:
        rvec, tvec, intr = np.zeros(3), np.zeros(3), calib.cam0
        z = pts[:, 2]
    else:
        rvec, _ = cv2.Rodrigues(calib.R)
        tvec, intr = np.asarray(calib.T_mm, dtype=np.float64), calib.cam1
        z = pts @ calib.R[2] + calib.T_mm[2]
    px = cv2.projectPoints(pts, np.asarray(rvec, dtype=np.float64), tvec, intr.K, intr.dist_coeffs)[0].reshape(-1, 2)
    return px, z


def render_tracking_overlay(
    image_bgr: np.ndarray,
    *,
    eye_keepout_cam_mm: np.ndarray,
    anchors_cam_mm: Mapping[str, np.ndarray],
    aim: AimSafetyState | Mapping[str, Any],
    calib: StereoCalibration,
    cam_index: int = 0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    regime: str = "frontal",
    latency_ms: float | None = None,
) -> np.ndarray:
    """Draw eye keepout spheres, anchors, aim crosshair and a HUD onto a camera frame."""
    aim_d = aim.to_dict() if isinstance(aim, AimSafetyState) else dict(aim)
    level = str(aim_d.get("safety", "OK"))
    color = _SAFETY_BGR.get(level, _SAFETY_BGR["OK"])
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    intr = calib.cam0 if cam_index == 0 else calib.cam1
    fx = float(intr.K[0, 0])
    scale = max(1.0, w / 960.0)
    thick = max(1, int(round(2 * scale)))

    spheres = np.asarray(eye_keepout_cam_mm, dtype=np.float64).reshape(-1, 4)
    px, zc = _project_cam_points(spheres[:, :3], calib, cam_index)
    layer = vis.copy()
    for (u, v), z, rad in zip(px, zc, spheres[:, 3]):
        if z <= 1.0 or not np.isfinite([u, v]).all():
            continue
        r_px = max(2, int(round(fx * float(rad) / float(z))))
        cv2.circle(layer, (int(round(u)), int(round(v))), r_px, (60, 60, 235), -1, cv2.LINE_AA)
    vis = cv2.addWeighted(layer, 0.35, vis, 0.65, 0.0)
    for (u, v), z, rad in zip(px, zc, spheres[:, 3]):
        if z <= 1.0 or not np.isfinite([u, v]).all():
            continue
        r_px = max(2, int(round(fx * float(rad) / float(z))))
        cv2.circle(vis, (int(round(u)), int(round(v))), r_px, (60, 60, 235), thick, cv2.LINE_AA)

    names = [n for n in _OVERLAY_ANCHORS if n in anchors_cam_mm]
    if names:
        apx, az = _project_cam_points(np.stack([np.asarray(anchors_cam_mm[n]) for n in names]), calib, cam_index)
        for (u, v), z in zip(apx, az):
            if z > 1.0 and np.isfinite([u, v]).all():
                cv2.circle(vis, (int(round(u)), int(round(v))), max(2, int(round(3 * scale))), (248, 189, 56), -1, cv2.LINE_AA)

    tgt = np.asarray(aim_d["target_cam_mm"], dtype=np.float64).reshape(1, 3)
    tpx, tz = _project_cam_points(tgt, calib, cam_index)
    if tz[0] > 1.0 and np.isfinite(tpx[0]).all():
        tu, tv = int(round(tpx[0, 0])), int(round(tpx[0, 1]))
        arm = int(round(22 * scale))
        cv2.circle(vis, (tu, tv), arm // 2, color, thick + 1, cv2.LINE_AA)
        cv2.line(vis, (tu - arm, tv), (tu + arm, tv), color, thick + 1, cv2.LINE_AA)
        cv2.line(vis, (tu, tv - arm), (tu, tv + arm), color, thick + 1, cv2.LINE_AA)

    lines = [
        f"{level}  clearance {float(aim_d.get('eye_clearance_mm', 0.0)):.1f} mm  target {aim_d.get('target', '?')}",
        f"aim yaw {float(aim_d.get('aim_yaw_deg', 0.0)):+.1f}  pitch {float(aim_d.get('aim_pitch_deg', 0.0)):+.1f}",
        f"head yaw {yaw_deg:+.1f} pitch {pitch_deg:+.1f} roll {roll_deg:+.1f}  {regime}"
        + (f"  {latency_ms:.2f} ms" if latency_ms is not None else ""),
    ]
    fscale = 0.55 * scale
    line_h = int(round(24 * scale))
    bar_w = int(min(w, max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, fscale, 1)[0][0] for s in lines) + 20 * scale))
    bar = vis.copy()
    cv2.rectangle(bar, (0, 0), (bar_w, line_h * len(lines) + int(10 * scale)), (20, 14, 10), -1)
    vis = cv2.addWeighted(bar, 0.65, vis, 0.35, 0.0)
    for i, s in enumerate(lines):
        cv2.putText(vis, s, (int(10 * scale), int((i + 1) * line_h)), cv2.FONT_HERSHEY_SIMPLEX, fscale,
                    color if i == 0 else (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def project_safety_and_targets(
    state: TrackingState,
    calib: StereoCalibration,
) -> dict[str, dict[str, list[float]]]:
    """Project 3D eye keepout sphere centers and region targets into cam0/cam1 pixel planes."""
    r01, _ = cv2.Rodrigues(calib.R)
    pts_3d = [state.eye_keepout_spheres_cam_mm[0, :3], state.eye_keepout_spheres_cam_mm[1, :3]]
    names = ["eye_keepout_left", "eye_keepout_right"]
    for k, xyz in state.region_targets_cam_mm.items():
        names.append(k)
        pts_3d.append(xyz)
    arr = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    px0 = cv2.projectPoints(arr, np.zeros(3), np.zeros(3), calib.cam0.K, calib.cam0.dist_coeffs)[0].reshape(-1, 2)
    px1 = cv2.projectPoints(arr, r01, calib.T_mm, calib.cam1.K, calib.cam1.dist_coeffs)[0].reshape(-1, 2)
    return {
        "cam0_px": {n: [float(px0[i, 0]), float(px0[i, 1])] for i, n in enumerate(names)},
        "cam1_px": {n: [float(px1[i, 0]), float(px1[i, 1])] for i, n in enumerate(names)},
    }
