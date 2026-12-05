"""Multi-view (frontal + +/-90 deg profile + neck) stereo head+neck fusion and Gauss-Newton fit.

Pure NumPy + SciPy + OpenCV solver aligned with Route 1 (on-device RV1126B):
1. Registers each synchronized stereo viewpoint (frontal, left/right profile, chin-up neck)
   via facial landmarks, ear/eye/nose profile anchors, and pure-SciPy ICP.
2. Estimates per-view 3-DoF neck articulation ``neck_rotvec_k`` from segmented neck skin.
3. Solves a compact (K x K) regularized Gauss-Newton system for shape ``beta`` across
   468 facial landmarks, profile anchors, and multi-view head+ears+neck surface clouds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .calibration import StereoCalibration, compute_virtual_rectification
from .canonical_assets import NOSE_TIP_IDX, compute_face_angles, validate_canonical_frame
from .capture import StereoFramePair
from .exporter import export_head_model
from .flame_head import (
    REGION_NAMES,
    HeadBasis,
    PersonalizedHeadProfile,
    compute_vertex_normals,
    evaluate_head,
    extract_compact_profile,
    load_head_basis,
    save_head_profile_bin,
    save_head_profile_npz,
)
from .head_cues import (
    SEG_BODY_SKIN,
    SEG_FACE_SKIN,
    SEG_HAIR,
    HeadNeckSegmenter,
    ProfilePoseDetector,
    extract_head_neck_stereo_cloud,
    triangulate_named_anchors,
)
from .head_model import HeadModelResult, HeadMesh, HeadPose, fit_head_model
from .landmarks import DualViewLandmarkDetector, ViewLandmarks2D
from .triangulation import TriangulatedFace, triangulate_landmarks

# Mapping from MediaPipe PoseLandmarker anchor names -> HeadBasis profile_anchors keys
POSE_TO_BASIS_ANCHOR: dict[str, str] = {
    "nose_tip": "nose_tip",
    "left_eye_inner": "left_eye_inner",
    "left_eye_outer": "left_eye_outer",
    "right_eye_inner": "right_eye_inner",
    "right_eye_outer": "right_eye_outer",
    "left_ear_tragus": "left_ear_tragus",
    "right_ear_tragus": "right_ear_tragus",
    "mouth_left": "mouth_left",
    "mouth_right": "mouth_right",
}


@dataclass
class MultiViewObservation:
    """3D measurements extracted from a single synchronized stereo frame pair."""

    pair_id: int
    sync_delta_ms: float
    face_tri: TriangulatedFace | None = None
    anchor_points_cam0_mm: dict[str, tuple[np.ndarray, float]] = field(default_factory=dict)
    surface_cloud_cam0_mm: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    surface_labels: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.uint8))
    views_2d: tuple[ViewLandmarks2D, ViewLandmarks2D] | None = None
    estimated_yaw_deg: float = 0.0


@dataclass
class MultiViewHeadFitResult:
    """Result of multi-view head+ears+neck fitting and Route-1 compact profile baking."""

    profile: PersonalizedHeadProfile
    beta: np.ndarray
    anchor_view_index: int
    view_poses: list[tuple[np.ndarray, np.ndarray]]
    view_neck_rotvecs: list[np.ndarray]
    frontal_head_model: HeadModelResult
    region_rmse_mm: dict[str, float]
    region_support_counts: dict[str, int]
    anchor_fit_rmse_mm: float
    surface_fit_rmse_mm: float
    ear_to_nose_depth_mm: float
    fit_time_ms: float
    num_views_used: int


def _rigid_kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted SO(3) rigid alignment ``dst ≈ src @ R.T + t``."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 3:
        raise ValueError("Rigid alignment needs at least 3 3D correspondences")
    if weights is None:
        w = np.full(len(src), 1.0 / len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        w = (w / w_sum) if w_sum > 1e-12 else np.full(len(src), 1.0 / len(src), dtype=np.float64)
    c0 = w @ src
    c1 = w @ dst
    a = src - c0
    b = dst - c1
    u, s, vt = np.linalg.svd((a * w[:, None]).T @ b)
    if s[1] <= 1e-9:
        raise ValueError("Degenerate 3D point configuration for rigid pose")
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign[-1] = -1.0
    R = (vt.T * sign) @ u.T
    t = c1 - R @ c0
    return R, t


def _robust_rigid_kabsch(src: np.ndarray, dst: np.ndarray, weights: np.ndarray, iters: int = 4) -> tuple[np.ndarray, np.ndarray]:
    w = np.clip(np.asarray(weights, dtype=np.float64), 1e-4, 1.0)
    R, t = _rigid_kabsch(src, dst, w)
    for _ in range(iters):
        err = np.linalg.norm(src @ R.T + t - dst, axis=1)
        cutoff = max(3.5, 2.0 * float(np.median(err)))
        rw = w * np.minimum(1.0, cutoff / np.maximum(err, 1e-9))
        R, t = _rigid_kabsch(src, dst, rw)
    return R, t


def _estimate_pose_from_view(
    obs: MultiViewObservation,
    basis: HeadBasis,
    canonical_468: np.ndarray,
    v_head: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize 6DoF skull pose ``(R, t)`` from MP468 landmarks and/or profile anchors."""
    src_pts: list[np.ndarray] = []
    dst_pts: list[np.ndarray] = []
    wts: list[float] = []

    if obs.face_tri is not None and int(obs.face_tri.valid_mask.sum()) >= 12:
        m = obs.face_tri.valid_mask
        src_pts.append(canonical_468[m].astype(np.float64))
        dst_pts.append(obs.face_tri.points_cam0_mm[m].astype(np.float64))
        wts.append(np.clip(obs.face_tri.confidence[m].astype(np.float64), 0.05, 1.0))

    for anchor_key, (xyz, conf) in obs.anchor_points_cam0_mm.items():
        b_key = POSE_TO_BASIS_ANCHOR.get(anchor_key, anchor_key)
        if b_key in basis.profile_anchors:
            v_idx = basis.profile_anchors[b_key]
            # Anchor points (ears, nose, eyes) get extra weight to bridge profile views
            src_pts.append(v_head[v_idx:v_idx + 1].astype(np.float64))
            dst_pts.append(np.asarray(xyz, dtype=np.float64).reshape(1, 3))
            wts.append(np.array([float(np.clip(conf, 0.1, 1.0)) * 2.5], dtype=np.float64))

    if not src_pts:
        raise ValueError(f"View pair_id={obs.pair_id} has neither facial landmarks nor profile anchors")
    src = np.vstack(src_pts)
    dst = np.vstack(dst_pts)
    w = np.concatenate(wts)
    if len(src) < 3:
        raise ValueError(f"View pair_id={obs.pair_id} has only {len(src)} 3D correspondence(s); need >= 3")
    return _robust_rigid_kabsch(src, dst, w)


def _refine_pose_icp(
    obs: MultiViewObservation,
    v_head: np.ndarray,
    v_normals: np.ndarray,
    skull_mask: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    *,
    max_corr_mm: float = 12.0,
    iters: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-SciPy point-to-plane ICP over segmented head/face/ear skin (excludes hair & neck)."""
    face_pts = obs.surface_cloud_cam0_mm[obs.surface_labels == SEG_FACE_SKIN]
    if len(face_pts) < 40:
        return R, t
    if len(face_pts) > 900:
        step = max(1, len(face_pts) // 900)
        face_pts = face_pts[::step][:900]

    skull_idx = np.flatnonzero(skull_mask)
    tree = cKDTree(v_head[skull_idx])
    normals_skull = v_normals[skull_idx].astype(np.float64)
    verts_skull = v_head[skull_idx].astype(np.float64)

    for _ in range(iters):
        # Transform observed camera points to current head frame, find nearest model surface
        pts_head = (face_pts - t) @ R
        dists, nn = tree.query(pts_head)
        keep = dists <= max_corr_mm
        if int(keep.sum()) < 24:
            break
        p_cam = face_pts[keep]
        q_head = verts_skull[nn[keep]]
        n_head = normals_skull[nn[keep]]
        n_cam = n_head @ R.T
        q_cam = q_head @ R.T + t

        # Linearized point-to-plane: n_cam . (q_cam + dtheta x (q_cam - t) + dt - p_cam) = 0
        # => [ ( (q_cam - t) x n_cam )^T, n_cam^T ] [dtheta; dt] = n_cam . (p_cam - q_cam)
        r = np.sum(n_cam * (p_cam - q_cam), axis=1)
        huber = np.minimum(1.0, 3.0 / np.maximum(np.abs(r), 1e-6))
        A = np.column_stack((np.cross(q_cam - t, n_cam), n_cam))
        Aw = A * huber[:, None]
        H = Aw.T @ A + 1e-3 * np.eye(6)
        step_6 = np.linalg.solve(H, Aw.T @ r)
        drot, dt = step_6[:3], step_6[3:]
        if np.linalg.norm(drot) > 0.25 or np.linalg.norm(dt) > 25.0:
            break
        dR, _ = cv2.Rodrigues(drot)
        R = dR @ R
        t = dR @ (t - t) + t + dt
        if np.linalg.norm(drot) < 1e-4 and np.linalg.norm(dt) < 0.02:
            break
    return R, t


def _estimate_neck_rotvec(
    obs: MultiViewObservation,
    basis: HeadBasis,
    beta: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    init_rotvec: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate 3-DoF neck joint rotation ``neck_rotvec`` from segmented neck skin + neck anchors."""
    rotvec = np.zeros(3, dtype=np.float64) if init_rotvec is None else np.asarray(init_rotvec, dtype=np.float64).copy()
    neck_pts_cam = obs.surface_cloud_cam0_mm[obs.surface_labels == SEG_BODY_SKIN]
    anchor_targets: list[tuple[int, np.ndarray, float]] = []
    for name in ("neck_front", "neck_left", "neck_right", "neck_back"):
        if name in obs.anchor_points_cam0_mm and name in basis.profile_anchors:
            xyz, conf = obs.anchor_points_cam0_mm[name]
            anchor_targets.append((basis.profile_anchors[name], (np.asarray(xyz) - t) @ R, conf))

    if len(neck_pts_cam) < 20 and not anchor_targets:
        return rotvec
    if len(neck_pts_cam) > 400:
        neck_pts_cam = neck_pts_cam[:: max(1, len(neck_pts_cam) // 400)][:400]
    neck_pts_head = (neck_pts_cam - t) @ R if len(neck_pts_cam) > 0 else np.empty((0, 3), dtype=np.float64)

    neck_vert_mask = (basis.region_labels == 8) | (basis.lbs_weights[:, 0] > 0.15)
    neck_idx = np.flatnonzero(neck_vert_mask)
    if neck_idx.size < 20:
        return rotvec

    eps = 2e-3
    for _ in range(4):
        ev0 = evaluate_head(basis, beta=beta, neck_rotvec=rotvec)
        v0 = ev0.vertices_head_mm.astype(np.float64)
        J_mat = np.zeros((3, 3), dtype=np.float64)
        rhs = np.zeros(3, dtype=np.float64)

        # Finite-difference Jacobian of v_head[neck_idx] wrt neck_rotvec (fast: 3 evaluations)
        dV_dtheta = np.zeros((3, len(v0), 3), dtype=np.float64)
        for axis in range(3):
            rv_p = rotvec.copy()
            rv_p[axis] += eps
            vp = evaluate_head(basis, beta=beta, neck_rotvec=rv_p).vertices_head_mm.astype(np.float64)
            dV_dtheta[axis] = (vp - v0) / eps

        if len(neck_pts_head) >= 20:
            tree = cKDTree(v0[neck_idx])
            dists, nn = tree.query(neck_pts_head)
            keep = dists <= 18.0
            if int(keep.sum()) >= 12:
                q = neck_pts_head[keep]
                matched = neck_idx[nn[keep]]
                res = q - v0[matched]
                J_sub = dV_dtheta[:, matched, :].transpose(1, 2, 0)  # (N, 3, 3)
                huber = np.minimum(1.0, 4.0 / np.maximum(np.linalg.norm(res, axis=1), 1e-6))
                Jw = J_sub * huber[:, None, None]
                J_mat += np.einsum("nji,njk->ik", Jw, J_sub)
                rhs += np.einsum("nji,nj->i", Jw, res)

        for v_idx, target_head, conf in anchor_targets:
            res_a = target_head - v0[v_idx]
            Ja = dV_dtheta[:, v_idx, :].T  # (3, 3)
            w_a = float(conf) * 4.0
            J_mat += w_a * (Ja.T @ Ja)
            rhs += w_a * (Ja.T @ res_a)

        # Light prior regularizing excessive non-anatomical neck twists
        J_mat += 10.0 * np.eye(3)
        rhs -= 10.0 * rotvec
        delta = np.linalg.solve(J_mat, rhs)
        rotvec = np.clip(rotvec + delta, -0.75, 0.75)
        if np.linalg.norm(delta) < 1e-3:
            break
    return rotvec


def extract_multiview_observations(
    pairs: Sequence[StereoFramePair],
    calibration: StereoCalibration,
    *,
    landmark_detector: DualViewLandmarkDetector | None = None,
    pose_detector: ProfilePoseDetector | None = None,
    segmenter: HeadNeckSegmenter | None = None,
    rect_size: tuple[int, int] = (640, 360),
) -> list[MultiViewObservation]:
    """Extract landmarks, +/-90 deg profile anchors, and full head+neck stereo clouds per pair."""
    own_lm = landmark_detector is None
    own_pose = pose_detector is None
    own_seg = segmenter is None
    lm_det = landmark_detector or DualViewLandmarkDetector()
    pose_det = pose_detector or ProfilePoseDetector()
    seg_det = segmenter or HeadNeckSegmenter()
    rect = compute_virtual_rectification(calibration, rect_size)

    results: list[MultiViewObservation] = []
    try:
        for pair in pairs:
            calibration.validate_pair(pair)
            lm0, lm1 = lm_det.detect_pair(pair)
            face_tri = triangulate_landmarks(lm0, lm1, calibration)
            p0, p1 = pose_det.detect_pair(pair)
            anchors_mm = triangulate_named_anchors(p0, p1, calibration)

            seg0 = seg_det.segment(pair.cam0.image_bgr)
            depth_ests: list[float] = []
            if face_tri.valid_mask.any():
                depth_ests.append(float(np.median(face_tri.points_cam0_mm[face_tri.valid_mask, 2])))
            for xyz, _ in anchors_mm.values():
                depth_ests.append(float(xyz[2]))
            depth_center = float(np.median(depth_ests)) if depth_ests else 480.0

            cloud_mm, cloud_labels = extract_head_neck_stereo_cloud(
                pair, rect, seg0=seg0, depth_center_mm=depth_center, depth_half_band_mm=220.0
            )
            results.append(
                MultiViewObservation(
                    pair_id=pair.pair_id,
                    sync_delta_ms=pair.sync_delta_ms,
                    face_tri=face_tri,
                    anchor_points_cam0_mm=anchors_mm,
                    surface_cloud_cam0_mm=cloud_mm,
                    surface_labels=cloud_labels,
                    views_2d=(lm0, lm1),
                )
            )
    finally:
        if own_lm:
            lm_det.close()
        if own_pose:
            pose_det.close()
        if own_seg:
            seg_det.close()
    return results


def _build_frontal_head_model(
    anchor_obs: MultiViewObservation,
    profile: PersonalizedHeadProfile,
    calibration: StereoCalibration | None,
    R_anchor: np.ndarray,
    t_anchor: np.ndarray,
) -> HeadModelResult:
    """Emit a backwards-compatible HeadModelResult for NIR_facetracking exports."""
    if anchor_obs.face_tri is not None and int(anchor_obs.face_tri.valid_mask.sum()) >= 12:
        # Fit standard frontal HeadModelResult and upgrade canonical_mm with multi-view fitted MP468
        base_res = fit_head_model(anchor_obs.face_tri)
        canon = profile.canonical_mm_468.astype(np.float32)
        R = R_anchor
        t = t_anchor
        verts_cam = canon @ R.T + t
        angles = compute_face_angles(R, t)
        pose = HeadPose(R, t, angles.pop("euler_deg"), angles)
        from .canonical_assets import compute_model5, compute_normals_and_areas

        normals, area = compute_normals_and_areas(canon)
        m = base_res.triangulated_mask
        fit_rmse = float(np.sqrt(np.mean(np.sum((verts_cam[m] - anchor_obs.face_tri.points_cam0_mm[m]) ** 2, axis=1))))
        return HeadModelResult(
            canonical_mm=canon,
            vertices_cam_mm=verts_cam,
            pose=pose,
            normals=normals,
            area_mm2=area,
            model5_mm=compute_model5(canon),
            vertex_confidence=base_res.vertex_confidence,
            triangulated_mask=m,
            reproj_err_px=base_res.reproj_err_px,
            epipolar_err_px=base_res.epipolar_err_px,
            fit_rmse_mm=fit_rmse,
            mesh=HeadMesh(profile.v_personalized_mm, profile.faces, 0, 0),
        )

    # Fallback when no frontal 468 view was supplied (pure profile anchors): construct compatible HeadModelResult
    canon = profile.canonical_mm_468.astype(np.float32)
    verts_cam = canon @ R_anchor.T + t_anchor
    angles = compute_face_angles(R_anchor, t_anchor)
    pose = HeadPose(R_anchor, t_anchor, angles.pop("euler_deg"), angles)
    from .canonical_assets import PNP_IDX, compute_model5, compute_normals_and_areas

    normals, area = compute_normals_and_areas(canon)
    mask = np.zeros(468, dtype=bool)
    mask[PNP_IDX] = True
    conf = mask.astype(np.float32)
    return HeadModelResult(
        canonical_mm=canon,
        vertices_cam_mm=verts_cam,
        pose=pose,
        normals=normals,
        area_mm2=area,
        model5_mm=compute_model5(canon),
        vertex_confidence=conf,
        triangulated_mask=mask,
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
        fit_rmse_mm=0.0,
        mesh=HeadMesh(profile.v_personalized_mm, profile.faces, 0, 0),
    )


def fit_multiview_head_neck(
    observations: Sequence[MultiViewObservation],
    basis: HeadBasis | None = None,
    *,
    subject_id: str = "head_subject",
    calibration: StereoCalibration | None = None,
    max_shape_modes: int = 24,
    outer_iters: int = 7,
    reg_lambda: float = 0.15,
) -> MultiViewHeadFitResult:
    """Jointly register multi-view stereo frames and solve FLAME-compatible shape ``beta``."""
    t_start = time.perf_counter()
    if not observations:
        raise ValueError("Multi-view head fitting requires at least 1 stereo observation")
    model_basis = basis or load_head_basis()
    K = min(int(max_shape_modes), model_basis.num_shape_modes)
    beta = np.zeros(K, dtype=np.float64)

    # Precompute shapedirs Jacobian wrt nose_tip centering
    nose_idx = model_basis.profile_anchors.get("nose_tip", 0)
    S_full = model_basis.shapedirs[:, :, :K].astype(np.float64) - model_basis.shapedirs[nose_idx:nose_idx + 1, :, :K].astype(np.float64)
    if model_basis.mp468_tri_idx is not None and model_basis.mp468_bary is not None:
        S_mp468 = np.einsum(
            "ij,ijkp->ikp",
            model_basis.mp468_bary.astype(np.float64),
            S_full[model_basis.faces[model_basis.mp468_tri_idx]],
        )
    else:
        S_mp468 = np.zeros((468, 3, K), dtype=np.float64)

    skull_mask = model_basis.region_labels != 8

    # Initial poses for all viewpoints
    ev_init = evaluate_head(model_basis, beta=beta)
    view_poses: list[tuple[np.ndarray, np.ndarray]] = []
    view_necks: list[np.ndarray] = [np.zeros(3, dtype=np.float64) for _ in observations]
    for obs in observations:
        R_k, t_k = _estimate_pose_from_view(obs, model_basis, ev_init.canonical_mm_468, ev_init.vertices_head_mm)
        view_poses.append((R_k, t_k))

    # Select anchor view (prefer most valid facial landmarks, else most anchors)
    anchor_idx = max(
        range(len(observations)),
        key=lambda i: (
            int(observations[i].face_tri.valid_mask.sum()) if observations[i].face_tri is not None else 0,
            len(observations[i].anchor_points_cam0_mm),
        ),
    )

    for it in range(outer_iters):
        H = reg_lambda * np.eye(K, dtype=np.float64)
        rhs = -reg_lambda * beta

        for k_idx, obs in enumerate(observations):
            ev_k = evaluate_head(model_basis, beta=beta, neck_rotvec=view_necks[k_idx])
            v_head_k = ev_k.vertices_head_mm.astype(np.float64)
            v_norms_k = compute_vertex_normals(v_head_k, model_basis.faces).astype(np.float64)

            R_k, t_k = _estimate_pose_from_view(obs, model_basis, ev_k.canonical_mm_468, v_head_k)
            if len(obs.surface_cloud_cam0_mm) >= 40:
                R_k, t_k = _refine_pose_icp(obs, v_head_k, v_norms_k, skull_mask, R_k, t_k, iters=4)
            view_poses[k_idx] = (R_k, t_k)
            view_necks[k_idx] = _estimate_neck_rotvec(obs, model_basis, beta, R_k, t_k, view_necks[k_idx])

            # Re-evaluate with updated neck_rotvec for Jacobian accumulation
            ev_k = evaluate_head(model_basis, beta=beta, neck_rotvec=view_necks[k_idx])
            v_head_k = ev_k.vertices_head_mm.astype(np.float64)
            v_norms_k = compute_vertex_normals(v_head_k, model_basis.faces).astype(np.float64)
            R_neck, _ = cv2.Rodrigues(view_necks[k_idx])

            # 1. Frontal/semi-profile MP468 landmark constraints
            if obs.face_tri is not None and int(obs.face_tri.valid_mask.sum()) >= 12 and model_basis.mp468_tri_idx is not None:
                m = obs.face_tri.valid_mask
                obs_head = (obs.face_tri.points_cam0_mm[m] - t_k) @ R_k
                pred_head = ev_k.canonical_mm_468[m].astype(np.float64)
                res_lm = obs_head - pred_head
                err_lm = np.linalg.norm(res_lm, axis=1)
                w_lm = np.clip(obs.face_tri.confidence[m], 0.05, 1.0) * 0.25 * np.minimum(1.0, 5.0 / np.maximum(err_lm, 1e-6))
                J_lm = S_mp468[m]  # (M, 3, K)
                Jw = J_lm * w_lm[:, None, None]
                H += np.einsum("mci,mcj->ij", Jw, J_lm)
                rhs += np.einsum("mci,mc->i", Jw, res_lm)

            # 2. Named profile / ear / jaw / neck anchor constraints
            for anchor_key, (xyz, conf) in obs.anchor_points_cam0_mm.items():
                b_key = POSE_TO_BASIS_ANCHOR.get(anchor_key, anchor_key)
                if b_key not in model_basis.profile_anchors:
                    continue
                v_idx = model_basis.profile_anchors[b_key]
                obs_a = (np.asarray(xyz, dtype=np.float64) - t_k) @ R_k
                pred_a = v_head_k[v_idx]
                res_a = obs_a - pred_a
                err_a = float(np.linalg.norm(res_a))
                w_a = float(conf) * 4.5 * min(1.0, 6.0 / max(err_a, 1e-6))
                # Skull is canonical; lower neck rotates by R_neck.T relative to skull
                w_neck_part = float(model_basis.lbs_weights[v_idx, 0])
                Ja = S_full[v_idx] if w_neck_part < 0.1 else (R_neck.T @ S_full[v_idx] * w_neck_part + S_full[v_idx] * (1.0 - w_neck_part))
                H += w_a * (Ja.T @ Ja)
                rhs += w_a * (Ja.T @ res_a)

            # 3. Multi-view face/ear/neck stereo surface point-to-plane constraints (skip hair!)
            skin_mask = (obs.surface_labels == SEG_FACE_SKIN) | (obs.surface_labels == SEG_BODY_SKIN)
            pts_skin = obs.surface_cloud_cam0_mm[skin_mask]
            labels_skin = obs.surface_labels[skin_mask]
            if len(pts_skin) >= 24:
                if len(pts_skin) > 1200:
                    stride = max(1, len(pts_skin) // 1200)
                    pts_skin = pts_skin[::stride][:1200]
                    labels_skin = labels_skin[::stride][:1200]
                q_head = (pts_skin - t_k) @ R_k
                tree = cKDTree(v_head_k)
                dists, nn = tree.query(q_head)
                keep = dists <= 14.0
                if int(keep.sum()) >= 16:
                    q_k = q_head[keep]
                    nn_k = nn[keep]
                    lbl_k = labels_skin[keep]
                    n_k = v_norms_k[nn_k]
                    r_pt2pl = np.sum(n_k * (q_k - v_head_k[nn_k]), axis=1)
                    # Upweight ears/cheeks/neck skin relative to densely sampled central cheeks
                    reg_id = model_basis.region_labels[nn_k]
                    region_boost = np.where((reg_id == 5) | (reg_id == 6) | (reg_id == 8) | (lbl_k == SEG_BODY_SKIN), 3.0, 1.0)
                    w_surf = region_boost * 0.8 * np.minimum(1.0, 3.0 / np.maximum(np.abs(r_pt2pl), 1e-6))

                    w_root = model_basis.lbs_weights[nn_k, 0][:, None, None]
                    S_sel = S_full[nn_k]
                    S_eff = S_sel * (1.0 - w_root) + np.einsum("ab,nbc->nac", R_neck.T, S_sel) * w_root
                    J_surf = np.einsum("nc,nck->nk", n_k, S_eff)
                    Jw_surf = J_surf * w_surf[:, None]
                    H += Jw_surf.T @ J_surf
                    rhs += Jw_surf.T @ r_pt2pl

        delta_beta = np.linalg.solve(H, rhs)
        beta = np.clip(beta + 0.9 * delta_beta, -4.5, 4.5)
        if it >= 2 and float(np.linalg.norm(delta_beta)) < 1e-3:
            break

    # Final evaluation and region accuracy summary
    profile = extract_compact_profile(model_basis, beta, subject_id=subject_id)
    v_final = profile.v_personalized_mm.astype(np.float64)
    region_sq_errs: dict[int, list[float]] = {r: [] for r in REGION_NAMES}
    anchor_errs: list[float] = []
    surface_errs: list[float] = []

    for k_idx, obs in enumerate(observations):
        ev_k = evaluate_head(model_basis, beta=beta, neck_rotvec=view_necks[k_idx])
        v_head_k = ev_k.vertices_head_mm.astype(np.float64)
        R_k, t_k = _estimate_pose_from_view(obs, model_basis, ev_k.canonical_mm_468, v_head_k)
        if len(obs.surface_cloud_cam0_mm) >= 40:
            v_norms_k = compute_vertex_normals(v_head_k, model_basis.faces).astype(np.float64)
            R_k, t_k = _refine_pose_icp(obs, v_head_k, v_norms_k, skull_mask, R_k, t_k, iters=5)
        view_poses[k_idx] = (R_k, t_k)
        view_necks[k_idx] = _estimate_neck_rotvec(obs, model_basis, beta, R_k, t_k, view_necks[k_idx])
        ev_k = evaluate_head(model_basis, beta=beta, neck_rotvec=view_necks[k_idx])
        v_head_k = ev_k.vertices_head_mm.astype(np.float64)

        for anchor_key, (xyz, _) in obs.anchor_points_cam0_mm.items():
            b_key = POSE_TO_BASIS_ANCHOR.get(anchor_key, anchor_key)
            if b_key in model_basis.profile_anchors:
                v_idx = model_basis.profile_anchors[b_key]
                obs_a = (np.asarray(xyz, dtype=np.float64) - t_k) @ R_k
                anchor_errs.append(float(np.linalg.norm(obs_a - v_head_k[v_idx])))

        skin_mask = (obs.surface_labels == SEG_FACE_SKIN) | (obs.surface_labels == SEG_BODY_SKIN)
        pts_skin = obs.surface_cloud_cam0_mm[skin_mask]
        if len(pts_skin) > 0:
            q_head = (pts_skin - t_k) @ R_k
            dists, nn = cKDTree(v_head_k).query(q_head)
            valid = dists <= 15.0
            for d_val, v_idx in zip(dists[valid].tolist(), nn[valid].tolist()):
                surface_errs.append(d_val)
                reg = int(model_basis.region_labels[v_idx])
                region_sq_errs.setdefault(reg, []).append(d_val * d_val)

    region_rmse = {
        REGION_NAMES[r]: (float(np.sqrt(np.mean(errs))) if errs else 0.0)
        for r, errs in region_sq_errs.items()
    }
    region_counts = {REGION_NAMES[r]: len(errs) for r, errs in region_sq_errs.items()}
    anchor_rmse = float(np.sqrt(np.mean(np.square(anchor_errs)))) if anchor_errs else 0.0
    surface_rmse = float(np.sqrt(np.mean(np.square(surface_errs)))) if surface_errs else 0.0

    R_anc, t_anc = view_poses[anchor_idx]
    frontal_model = _build_frontal_head_model(observations[anchor_idx], profile, calibration, R_anc, t_anc)
    ear_z = 0.5 * (
        float(v_final[model_basis.profile_anchors["left_ear_tragus"], 2])
        + float(v_final[model_basis.profile_anchors["right_ear_tragus"], 2])
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return MultiViewHeadFitResult(
        profile=profile,
        beta=beta.astype(np.float32),
        anchor_view_index=anchor_idx,
        view_poses=view_poses,
        view_neck_rotvecs=view_necks,
        frontal_head_model=frontal_model,
        region_rmse_mm=region_rmse,
        region_support_counts=region_counts,
        anchor_fit_rmse_mm=anchor_rmse,
        surface_fit_rmse_mm=surface_rmse,
        ear_to_nose_depth_mm=abs(ear_z),
        fit_time_ms=elapsed_ms,
        num_views_used=len(observations),
    )


def export_multiview_head_bundle(
    fit: MultiViewHeadFitResult,
    output_dir: str | Path,
    *,
    subject_id: str,
    source_mode: str,
    calibration: StereoCalibration | None = None,
    observations: tuple[ViewLandmarks2D, ViewLandmarks2D] | None = None,
    pairs: Sequence[StereoFramePair] | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> Path:
    """Export both NIR-compatible 468 bundle AND RV1126B full head+neck profile + PLY + report."""
    import trimesh

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 1. Standard backwards-compatible NIR_facetracking 468 bundle
    import open3d as o3d
    from .canonical_assets import CANONICAL_MM_GENERIC, EYE_L_OUTER_IDX, EYE_R_OUTER_IDX
    from .head_model import _face_mesh_with_cap

    canon = fit.frontal_head_model.canonical_mm.astype(np.float64)
    scale = float(np.linalg.norm(canon[EYE_L_OUTER_IDX] - canon[EYE_R_OUTER_IDX]) / np.linalg.norm(
        CANONICAL_MM_GENERIC[EYE_L_OUTER_IDX] - CANONICAL_MM_GENERIC[EYE_R_OUTER_IDX]
    ))
    scaled_generic = CANONICAL_MM_GENERIC.astype(np.float64) * scale
    cap_verts, cap_faces = _face_mesh_with_cap(scaled_generic)
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        cand_c = ((1.0 - alpha) * canon + alpha * scaled_generic).astype(np.float32)
        cand_v, cand_f = _face_mesh_with_cap(cand_c)
        cand_o3d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(cand_v), o3d.utility.Vector3iVector(cand_f))
        if cand_o3d.is_watertight() and not cand_o3d.is_self_intersecting():
            cap_verts, cap_faces = cand_v, cand_f
            break

    compat_model = HeadModelResult(
        canonical_mm=fit.frontal_head_model.canonical_mm,
        vertices_cam_mm=fit.frontal_head_model.vertices_cam_mm,
        pose=fit.frontal_head_model.pose,
        normals=fit.frontal_head_model.normals,
        area_mm2=fit.frontal_head_model.area_mm2,
        model5_mm=fit.frontal_head_model.model5_mm,
        vertex_confidence=fit.frontal_head_model.vertex_confidence,
        triangulated_mask=fit.frontal_head_model.triangulated_mask,
        reproj_err_px=fit.frontal_head_model.reproj_err_px,
        epipolar_err_px=fit.frontal_head_model.epipolar_err_px,
        fit_rmse_mm=fit.frontal_head_model.fit_rmse_mm,
        mesh=HeadMesh(cap_verts, cap_faces, fit.num_views_used, int(fit.profile.num_vertices)),
    )
    compat_metrics: dict[str, Any] = {"n_stereo_pairs_used": fit.num_views_used}
    if calibration is not None and observations is not None:
        from .cli import loo_pnp_rmse
        from .triangulation import project_cam0_points

        m = compat_model.triangulated_mask
        obs_pts = [v.points_px[m] for v in observations]
        reproj = project_cam0_points(compat_model.vertices_cam_mm[m], calibration)
        errs = [float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) for a, b in zip(reproj, obs_pts)]
        compat_metrics["reproj_rmse_cam0_px"] = errs[0]
        compat_metrics["reproj_rmse_cam1_px"] = errs[1]
        compat_metrics["pnp_loo_rmse_px"] = loo_pnp_rmse(
            compat_model.canonical_mm, observations[0].points_px, m, calibration.cam0.K, calibration.cam0.dist_coeffs
        )

    export_head_model(
        compat_model,
        out,
        subject_id=subject_id,
        source_mode=source_mode,
        calibration=calibration,
        verification=compat_metrics,
        observations=observations,
    )

    # 2. Full head+ears+neck Route-1 artifacts
    profile_path = save_head_profile_npz(fit.profile, out / "head_neck_profile.npz")
    profile_bin_path = save_head_profile_bin(fit.profile, out / "head_neck_profile.bin")
    ply_path = out / "head_neck_mesh.ply"
    with TemporaryDirectory(prefix=".headneck-", dir=out) as tmp_dir:
        tmp_ply = Path(tmp_dir) / "head_neck_mesh.ply"
        mesh = trimesh.Trimesh(vertices=fit.profile.v_personalized_mm, faces=fit.profile.faces, process=False)
        mesh.export(tmp_ply, file_type="ply")
        tmp_ply.replace(ply_path)

    eye_l = fit.profile.v_personalized_mm[fit.profile.profile_anchors["left_eye_outer"]]
    eye_r = fit.profile.v_personalized_mm[fit.profile.profile_anchors["right_eye_outer"]]
    ear_l = fit.profile.v_personalized_mm[fit.profile.profile_anchors["left_ear_helix"]]
    ear_r = fit.profile.v_personalized_mm[fit.profile.profile_anchors["right_ear_helix"]]
    neck_l = fit.profile.v_personalized_mm[fit.profile.profile_anchors["neck_left"]]
    neck_r = fit.profile.v_personalized_mm[fit.profile.profile_anchors["neck_right"]]

    from .web_viewer import VIEWER_HTML_NAME, bake_multiview_vertex_colors, export_web_viewer

    colors_path = out / "head_neck_vertex_colors.npy"
    baked_colors: np.ndarray | None = None
    if pairs is not None and calibration is not None and source_mode != "synthetic":
        baked_colors = bake_multiview_vertex_colors(
            fit.profile, fit.view_poses, fit.view_neck_rotvecs, pairs, calibration
        )
    if baked_colors is not None:
        np.save(colors_path, baked_colors, allow_pickle=False)
    elif colors_path.is_file():
        colors_path.unlink()

    report = {
        "schema_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "subject_id": subject_id,
        "source_mode": source_mode,
        "basis_name": fit.profile.name,
        "topology": fit.profile.topology,
        "num_vertices": fit.profile.num_vertices,
        "num_faces": int(len(fit.profile.faces)),
        "num_views_used": fit.num_views_used,
        "viewer_html": VIEWER_HTML_NAME,
        "has_photo_texture": baked_colors is not None,
        "profile_npz_bytes": int(profile_path.stat().st_size),
        "profile_npz_sha256": sha256(profile_path.read_bytes()).hexdigest(),
        "profile_bin_bytes": int(profile_bin_path.stat().st_size),
        "profile_bin_sha256": sha256(profile_bin_path.read_bytes()).hexdigest(),
        "head_neck_ply_sha256": sha256(ply_path.read_bytes()).hexdigest(),
        "anthropometrics_full_head_mm": {
            "outer_eye_dist_mm": float(np.linalg.norm(eye_l - eye_r)),
            "ear_to_ear_width_mm": float(np.linalg.norm(ear_l - ear_r)),
            "ear_to_nose_depth_mm": fit.ear_to_nose_depth_mm,
            "neck_width_mm": float(np.linalg.norm(neck_l - neck_r)),
            "head_neck_height_mm": float(np.ptp(fit.profile.v_personalized_mm[:, 1])),
        },
        "eye_keepout_spheres_mm": np.asarray(fit.profile.eye_keepout_spheres_mm, dtype=float).tolist(),
        "fit_metrics": {
            "anchor_fit_rmse_mm": fit.anchor_fit_rmse_mm,
            "surface_fit_rmse_mm": fit.surface_fit_rmse_mm,
            "fit_time_ms": fit.fit_time_ms,
            "region_rmse_mm": fit.region_rmse_mm,
            "region_support_counts": fit.region_support_counts,
        },
        **(extra_metrics or {}),
    }
    report_path = out / "head_neck_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    export_web_viewer(out, out / VIEWER_HTML_NAME)
    return report_path


# ---------------------------------------------------------------------------
# Face ID-style 5-sector head-turn enrollment (monocular / webcam / uncalibrated)
# ---------------------------------------------------------------------------
FACEID_SECTORS: tuple[dict[str, str], ...] = (
    {"id": "center", "title": "正视前方", "instruction": "面向镜头保持自然平视，露出完整五官"},
    {"id": "left", "title": "向左转头", "instruction": "缓慢向左转头约 25°–50°，露出右脸颊与右耳"},
    {"id": "right", "title": "向右转头", "instruction": "缓慢向右转头约 25°–50°，露出左脸颊与左耳"},
    {"id": "up", "title": "微微抬头", "instruction": "缓慢抬起下巴约 15°–25°，露出下颌与颈部"},
    {"id": "down", "title": "微微低头", "instruction": "缓慢低头约 12°–20°，补充额头与颅顶过渡"},
)


def estimate_head_turn_tilt_deg(R: np.ndarray) -> tuple[float, float]:
    """Return unwrap-free (turn_deg, tilt_deg) from camera<-head rotation R.

    At frontal neutral facing the camera, ``R @ [0,0,1] = [0,0,-1]`` -> ``(0, 0)``.
    ``turn_deg > 0`` points the nose toward ``+X_cam``; ``tilt_deg > 0`` tilts chin UP.
    """
    R_arr = np.asarray(R, dtype=np.float64).reshape(3, 3)
    fwd = R_arr @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_toward_cam = -float(fwd[2])
    turn_deg = math.degrees(math.atan2(float(fwd[0]), z_toward_cam))
    tilt_deg = math.degrees(math.atan2(-float(fwd[1]), math.hypot(float(fwd[0]), z_toward_cam)))
    return float(turn_deg), float(tilt_deg)


def classify_faceid_sector(turn_deg: float, tilt_deg: float) -> str | None:
    """Map head (turn_deg, tilt_deg) to one of the 5 Face ID enrollment sectors."""
    if abs(turn_deg) <= 13.0 and abs(tilt_deg) <= 11.0:
        return "center"
    if turn_deg >= 19.0 and abs(tilt_deg) <= 24.0:
        return "left"
    if turn_deg <= -19.0 and abs(tilt_deg) <= 24.0:
        return "right"
    if tilt_deg >= 13.0 and abs(turn_deg) <= 24.0:
        return "up"
    if tilt_deg <= -11.0 and abs(turn_deg) <= 24.0:
        return "down"
    return None


def nominal_camera_matrix(width: int, height: int, fov_scale: float = 0.92) -> np.ndarray:
    """Build a reasonable pinhole intrinsic matrix for an uncalibrated webcam or single sensor."""
    f = float(fov_scale) * float(max(int(width), int(height)))
    return np.array(
        [[f, 0.0, float(width) * 0.5], [0.0, f, float(height) * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def estimate_monocular_head_pose(
    view: ViewLandmarks2D,
    width: int,
    height: int,
    *,
    K: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    canonical_468: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estimate 6DoF head pose and Face ID sector from a single 468-landmark detection."""
    if not view.detected:
        return {"detected": False}
    from .canonical_assets import CANONICAL_MM_GENERIC, PNP_IDX

    K_mat = nominal_camera_matrix(width, height) if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    canon = CANONICAL_MM_GENERIC if canonical_468 is None else np.asarray(canonical_468, dtype=np.float64)

    pts = np.asarray(view.points_px, dtype=np.float64)
    conf = np.asarray(view.confidence, dtype=np.float64)
    pnp_valid = [
        int(i)
        for i in PNP_IDX.tolist()
        if np.isfinite(pts[i]).all() and np.isfinite(conf[i]) and conf[i] > 0.0
    ]
    if len(pnp_valid) < 6:
        return {"detected": False}

    obj = np.ascontiguousarray(canon[pnp_valid], dtype=np.float64)
    img = np.ascontiguousarray(pts[pnp_valid], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K_mat, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K_mat, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"detected": False}
    try:
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K_mat, dist, rvec, tvec)
    except cv2.error:
        pass
    t_mm = np.asarray(tvec, dtype=np.float64).reshape(3)
    if not np.isfinite(t_mm).all() or t_mm[2] <= 80.0:
        return {"detected": False}
    R, _ = cv2.Rodrigues(rvec)
    proj = cv2.projectPoints(obj, rvec, tvec, K_mat, dist)[0].reshape(-1, 2)
    reproj_px = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))

    turn_deg, tilt_deg = estimate_head_turn_tilt_deg(R)
    roll_deg = float(compute_face_angles(R, t_mm)["euler_deg"][2])
    x0, y0, x1, y1 = view.bbox_xyxy
    cx = float(np.clip(0.5 * (x0 + x1) / max(float(width), 1.0), 0.0, 1.0))
    cy = float(np.clip(0.5 * (y0 + y1) / max(float(height), 1.0), 0.0, 1.0))
    span_frac = float(max(0.0, y1 - y0) / max(float(height), 1.0))

    return {
        "detected": True,
        "R": R,
        "t_mm": t_mm,
        "turn_deg": turn_deg,
        "tilt_deg": tilt_deg,
        "roll_deg": roll_deg,
        "reproj_px": reproj_px,
        "sector": classify_faceid_sector(turn_deg, tilt_deg),
        "center_norm": (cx, cy),
        "face_span_frac": span_frac,
        "K": K_mat,
    }


def fit_monocular_faceid_head_neck(
    frames_bgr: Sequence[np.ndarray],
    basis: HeadBasis | None = None,
    *,
    subject_id: str = "me_faceid",
    K: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    landmark_detector: DualViewLandmarkDetector | None = None,
    pose_detector: ProfilePoseDetector | None = None,
    source_mode: str = "webcam_faceid",
    predetected_views: Sequence[ViewLandmarks2D] | None = None,
    max_shape_modes: int = 24,
    outer_iters: int = 5,
    reg_lambda: float = 24.0,
) -> tuple[MultiViewHeadFitResult, StereoCalibration, list[StereoFramePair], tuple[ViewLandmarks2D, ViewLandmarks2D]]:
    """Fit a personalized 11,248-vertex full head+neck model from multi-view Face ID head-turn frames.

    Uses alternating PnP pose refinement + multi-view 2D reprojection Gauss-Newton on the
    exact barycentric 468-landmark shape basis (plus optional ear/jaw profile anchors), then
    returns a bundle-ready ``(MultiViewHeadFitResult, StereoCalibration, pairs, anchor_views)``
    that feeds directly into ``export_multiview_head_bundle`` with multi-view photo texture baking.
    """
    from .calibration import CameraIntrinsics, epipolar_matrices
    from .canonical_assets import PNP_IDX, compute_model5, compute_normals_and_areas
    from .capture import CameraFrame

    t_start = time.perf_counter()
    if not frames_bgr:
        raise ValueError("Face ID fitting requires at least 1 captured frame")

    h0, w0 = frames_bgr[0].shape[:2]
    K_mat = nominal_camera_matrix(w0, h0) if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).reshape(5)
    fx, fy = float(K_mat[0, 0]), float(K_mat[1, 1])

    model_basis = basis or load_head_basis()
    K_modes = min(int(max_shape_modes), model_basis.num_shape_modes)
    beta = np.zeros(K_modes, dtype=np.float64)

    nose_idx = model_basis.profile_anchors.get("nose_tip", 0)
    S_full = (
        model_basis.shapedirs[:, :, :K_modes].astype(np.float64)
        - model_basis.shapedirs[nose_idx : nose_idx + 1, :, :K_modes].astype(np.float64)
    )
    if model_basis.mp468_tri_idx is not None and model_basis.mp468_bary is not None:
        S_mp468 = np.einsum(
            "ij,ijkp->ikp",
            model_basis.mp468_bary.astype(np.float64),
            S_full[model_basis.faces[model_basis.mp468_tri_idx]],
        )
    else:
        S_mp468 = np.zeros((468, 3, K_modes), dtype=np.float64)

    own_lm = predetected_views is None and landmark_detector is None
    lm_det = None if predetected_views is not None else (landmark_detector or DualViewLandmarkDetector())
    own_pose = False
    p_det = pose_detector
    if p_det is None and predetected_views is None:
        try:
            p_det = ProfilePoseDetector()
            own_pose = True
        except (FileNotFoundError, ImportError):
            p_det = None

    views: list[ViewLandmarks2D] = []
    pose_anchors: list[dict[str, tuple[float, float, float]]] = []
    used_frames: list[np.ndarray] = []
    try:
        for idx, frame in enumerate(frames_bgr):
            img = frame
            if img.shape[:2] != (h0, w0):
                img = cv2.resize(img, (w0, h0), interpolation=cv2.INTER_AREA)
            v = predetected_views[idx] if predetected_views is not None else lm_det.detect_view(img)  # type: ignore[union-attr]
            if not v.detected:
                continue
            views.append(v)
            used_frames.append(img)
            anc_map: dict[str, tuple[float, float, float]] = {}
            if p_det is not None:
                pa = p_det.detect_view(img)
                if pa.detected:
                    for name in ("left_ear_tragus", "right_ear_tragus"):
                        if name in pa.points_px and name in model_basis.profile_anchors:
                            u_a, v_a = pa.points_px[name]
                            anc_map[name] = (float(u_a), float(v_a), float(pa.confidence[name]))
            pose_anchors.append(anc_map)
    finally:
        if own_lm and lm_det is not None:
            lm_det.close()
        if own_pose and p_det is not None:
            p_det.close()

    if not views:
        raise ValueError("未在采集到的图像中检测到清晰人脸关键点，请正对镜头重新采集")

    view_poses: list[tuple[np.ndarray, np.ndarray]] = []
    view_reproj: list[float] = []
    view_turns: list[float] = []
    view_tilts: list[float] = []

    for it in range(outer_iters):
        ev = evaluate_head(model_basis, beta=beta)
        canon = ev.canonical_mm_468.astype(np.float64)
        v_head = ev.vertices_head_mm.astype(np.float64)

        cur_poses: list[tuple[np.ndarray, np.ndarray]] = []
        cur_reproj: list[float] = []
        cur_turns: list[float] = []
        cur_tilts: list[float] = []
        H = float(reg_lambda) * np.eye(K_modes, dtype=np.float64)
        rhs = -float(reg_lambda) * beta

        for v_idx, v in enumerate(views):
            pose_info = estimate_monocular_head_pose(v, w0, h0, K=K_mat, dist_coeffs=dist, canonical_468=canon)
            if not pose_info.get("detected"):
                continue
            R_k: np.ndarray = pose_info["R"]
            t_k: np.ndarray = pose_info["t_mm"]
            turn_k: float = float(pose_info["turn_deg"])
            tilt_k: float = float(pose_info["tilt_deg"])
            cur_poses.append((R_k, t_k))
            cur_reproj.append(float(pose_info["reproj_px"]))
            cur_turns.append(turn_k)
            cur_tilts.append(tilt_k)

            pts_obs = np.asarray(v.points_px, dtype=np.float64)
            conf_obs = np.asarray(v.confidence, dtype=np.float64)
            vis = np.isfinite(pts_obs).all(axis=1) & np.isfinite(conf_obs) & (conf_obs > 0.05)
            # Filter occluded far-side facial landmarks on turned poses
            if turn_k > 25.0:
                vis &= canon[:, 0] >= -15.0
            elif turn_k < -25.0:
                vis &= canon[:, 0] <= 15.0
            sel = np.flatnonzero(vis)
            if len(sel) >= 12:
                p_cam = canon[sel] @ R_k.T + t_k  # (M, 3)
                z = np.maximum(p_cam[:, 2], 50.0)
                rvec_k, _ = cv2.Rodrigues(R_k)
                pred_uv = cv2.projectPoints(canon[sel], rvec_k, t_k, K_mat, dist)[0].reshape(-1, 2)
                res_uv = pts_obs[sel] - pred_uv  # (M, 2)
                err_px = np.linalg.norm(res_uv, axis=1)
                huber = np.minimum(1.0, 4.0 / np.maximum(err_px, 1e-6))
                w_lm = np.clip(conf_obs[sel], 0.1, 1.0) * huber * 0.35

                # Perspective Jacobian d(u,v)/dp_cam: (M, 2, 3)
                J_proj = np.zeros((len(sel), 2, 3), dtype=np.float64)
                J_proj[:, 0, 0] = fx / z
                J_proj[:, 0, 2] = -fx * p_cam[:, 0] / (z * z)
                J_proj[:, 1, 1] = fy / z
                J_proj[:, 1, 2] = -fy * p_cam[:, 1] / (z * z)
                # d(p_cam)/d(beta) = R_k @ S_mp468[sel] -> (M, 3, K)
                dpc_db = np.einsum("ab,mbk->mak", R_k, S_mp468[sel])
                J_uv = np.einsum("mcb,mbk->mck", J_proj, dpc_db)  # (M, 2, K)
                Jw = J_uv * w_lm[:, None, None]
                H += np.einsum("mci,mcj->ij", Jw, J_uv)
                rhs += np.einsum("mci,mc->i", Jw, res_uv)

            # Optional ear anchors from ProfilePoseDetector
            for anc_name, (u_a, v_a, c_a) in pose_anchors[v_idx].items():
                if (turn_k > 20.0 and anc_name == "right_ear_tragus") or (
                    turn_k < -20.0 and anc_name == "left_ear_tragus"
                ):
                    continue
                vi = model_basis.profile_anchors[anc_name]
                p_a = R_k @ v_head[vi] + t_k
                if p_a[2] <= 80.0:
                    continue
                rvec_k, _ = cv2.Rodrigues(R_k)
                pred_a = cv2.projectPoints(v_head[vi : vi + 1], rvec_k, t_k, K_mat, dist)[0].reshape(2)
                res_a = np.array([u_a - pred_a[0], v_a - pred_a[1]], dtype=np.float64)
                err_a = float(np.linalg.norm(res_a))
                w_a = float(c_a) * 0.25 * min(1.0, 8.0 / max(err_a, 1e-6))
                J_p = np.array(
                    [[fx / p_a[2], 0.0, -fx * p_a[0] / (p_a[2] ** 2)],
                     [0.0, fy / p_a[2], -fy * p_a[1] / (p_a[2] ** 2)]],
                    dtype=np.float64,
                )
                Ja = J_p @ (R_k @ S_full[vi])  # (2, K)
                H += w_a * (Ja.T @ Ja)
                rhs += w_a * (Ja.T @ res_a)

        if not cur_poses:
            raise ValueError("未能解算任何有效的人脸 3D 姿态，请保证光线充足并正对镜头")
        view_poses, view_reproj, view_turns, view_tilts = cur_poses, cur_reproj, cur_turns, cur_tilts
        delta = np.linalg.solve(H, rhs)
        beta = np.clip(beta + 0.85 * delta, -2.5, 2.5)
        if it >= 2 and float(np.linalg.norm(delta)) < 1e-3:
            break

    profile = extract_compact_profile(model_basis, beta, subject_id=subject_id)
    canon_final = profile.canonical_mm_468.astype(np.float64)
    final_poses: list[tuple[np.ndarray, np.ndarray]] = []
    final_frames: list[np.ndarray] = []
    final_views: list[ViewLandmarks2D] = []
    final_reproj: list[float] = []
    final_scores: list[float] = []
    for img, v in zip(used_frames, views):
        pi = estimate_monocular_head_pose(v, w0, h0, K=K_mat, dist_coeffs=dist, canonical_468=canon_final)
        if not pi.get("detected"):
            continue
        final_poses.append((pi["R"], pi["t_mm"]))
        final_frames.append(img)
        final_views.append(v)
        final_reproj.append(float(pi["reproj_px"]))
        final_scores.append(abs(float(pi["turn_deg"])) + abs(float(pi["tilt_deg"])))

    if not final_poses:
        raise ValueError("最终姿态精修失败，请重新采集")

    anchor_idx = int(np.argmin(final_scores))
    R_anc, t_anc = final_poses[anchor_idx]
    canon32 = profile.canonical_mm_468.astype(np.float32)
    verts_cam = canon32 @ R_anc.T + t_anc
    angles = compute_face_angles(R_anc, t_anc)
    pose_obj = HeadPose(R_anc, t_anc, angles.pop("euler_deg"), angles)
    normals, area = compute_normals_and_areas(canon32)
    mask = np.zeros(468, dtype=bool)
    mask[PNP_IDX] = True
    mean_reproj = float(np.mean(final_reproj))
    reproj_arr = np.full((468, 2), mean_reproj, dtype=np.float32)
    frontal_model = HeadModelResult(
        canonical_mm=canon32,
        vertices_cam_mm=verts_cam,
        pose=pose_obj,
        normals=normals,
        area_mm2=area,
        model5_mm=compute_model5(canon32),
        vertex_confidence=np.clip(final_views[anchor_idx].confidence.astype(np.float32), 0.0, 1.0),
        triangulated_mask=mask,
        reproj_err_px=reproj_arr,
        epipolar_err_px=np.zeros(468, dtype=np.float32),
        fit_rmse_mm=mean_reproj,
        mesh=HeadMesh(profile.v_personalized_mm, profile.faces, 0, 0),
    )

    v_final = profile.v_personalized_mm.astype(np.float64)
    ear_z = 0.5 * (
        float(v_final[model_basis.profile_anchors["left_ear_tragus"], 2])
        + float(v_final[model_basis.profile_anchors["right_ear_tragus"], 2])
    )
    view_necks = [np.zeros(3, dtype=np.float64) for _ in final_poses]
    fit_res = MultiViewHeadFitResult(
        profile=profile,
        beta=beta.astype(np.float32),
        anchor_view_index=anchor_idx,
        view_poses=final_poses,
        view_neck_rotvecs=view_necks,
        frontal_head_model=frontal_model,
        region_rmse_mm={REGION_NAMES[r]: 0.0 for r in REGION_NAMES},
        region_support_counts={REGION_NAMES[r]: 0 for r in REGION_NAMES},
        anchor_fit_rmse_mm=mean_reproj,
        surface_fit_rmse_mm=mean_reproj,
        ear_to_nose_depth_mm=abs(ear_z),
        fit_time_ms=(time.perf_counter() - t_start) * 1000.0,
        num_views_used=len(final_poses),
    )

    # Build single-cam StereoCalibration wrapper + dummy cam1 pairs for export_multiview_head_bundle
    cam0_intr = CameraIntrinsics("cam0_faceid", (w0, h0), K_mat, dist, mean_reproj)
    cam1_intr = CameraIntrinsics("cam1_dummy", (16, 16), nominal_camera_matrix(16, 16), np.zeros(5), 0.0)
    R_id = np.eye(3, dtype=np.float64)
    T_nom = np.array([-80.0, 0.0, 0.0], dtype=np.float64)
    E, F = epipolar_matrices(cam0_intr.K, cam1_intr.K, R_id, T_nom)
    calib_wrap = StereoCalibration(
        cam0_intr, cam1_intr, R_id, T_nom, E, F, 80.0, mean_reproj, 0.0, pairs_used=len(final_poses), source_mode=source_mode
    )
    blank_cam1 = np.zeros((16, 16, 3), dtype=np.uint8)
    pairs: list[StereoFramePair] = []
    for i, img in enumerate(final_frames):
        pairs.append(
            StereoFramePair(
                pair_id=i,
                cam0=CameraFrame("cam0_faceid", img, float(i) * 200.0, i, {}),
                cam1=CameraFrame("cam1_dummy", blank_cam1, float(i) * 200.0, i, {}),
                sync_delta_ms=0.0,
                source_mode=source_mode,
            )
        )
    anchor_v = final_views[anchor_idx]
    return fit_res, calib_wrap, pairs, (anchor_v, anchor_v)
