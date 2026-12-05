"""Deterministic multi-view (frontal + +/-80 deg profile + chin-up neck) synthetic benchmark."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .calibration import StereoCalibration, epipolar_matrices, CameraIntrinsics
from .canonical_assets import CANONICAL_TRIANGLES
from .flame_head import HeadBasis, evaluate_head, load_head_basis
from .head_cues import SEG_BODY_SKIN, SEG_FACE_SKIN
from .head_multiview import MultiViewObservation
from .landmarks import LANDMARK_COUNT, ViewLandmarks2D, landmarks_from_pixels
from .triangulation import TriangulatedFace, project_cam0_points


def make_scheme_a_calibration(baseline_mm: float = 82.0) -> StereoCalibration:
    """Scheme A head-mounted stereo rig: cam0_sc530ai + cam1_gc2093 flanking lens_holder."""
    cam0 = CameraIntrinsics(
        "cam0_sc530ai",
        (2880, 1616),
        np.array([[2200.0, 0.0, 1440.0], [0.0, 2200.0, 808.0], [0.0, 0.0, 1.0]]),
        np.array([-0.04, 0.02, 0.0, 0.0, 0.0]),
        0.0,
    )
    cam1 = CameraIntrinsics(
        "cam1_gc2093",
        (1920, 1080),
        np.array([[1550.0, 0.0, 960.0], [0.0, 1550.0, 540.0], [0.0, 0.0, 1.0]]),
        np.array([0.03, -0.02, 0.0, 0.0, 0.0]),
        0.0,
    )
    R = cv2.Rodrigues(np.deg2rad(np.array([0.0, -4.0, 0.0])))[0]
    T = np.array([-float(baseline_mm), 1.0, 3.0], dtype=np.float64)
    E, F = epipolar_matrices(cam0.K, cam1.K, R, T)
    return StereoCalibration(cam0, cam1, R, T, E, F, float(np.linalg.norm(T)), 0.0, 0.0, source_mode="synthetic")


@dataclass(frozen=True)
class SyntheticViewTruth:
    """Ground-truth per-view pose, neck articulation, and tracking targets."""

    pair_id: int
    yaw_deg: float
    pitch_deg: float
    neck_rotvec: np.ndarray
    R: np.ndarray
    t_mm: np.ndarray
    eye_keepout_cam_mm: np.ndarray
    anchors_cam_mm: dict[str, np.ndarray]
    landmarks_468_cam0_mm: np.ndarray
    landmarks_468_visible: np.ndarray
    skull_surface_cam0_mm: np.ndarray
    neck_surface_cam0_mm: np.ndarray


@dataclass(frozen=True)
class SyntheticMultiViewDataset:
    """Complete deterministic multi-view head+neck synthetic scan & ground truth."""

    calibration: StereoCalibration
    basis: HeadBasis
    true_beta: np.ndarray
    true_v_head_mm: np.ndarray
    true_canonical_468_mm: np.ndarray
    true_eye_keepout_head_mm: np.ndarray
    observations: list[MultiViewObservation]
    view_truths: list[SyntheticViewTruth]
    anchor_views_2d: tuple[ViewLandmarks2D, ViewLandmarks2D]


def _head_rotation(yaw_deg: float, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """OpenCV camera-facing head rotation matching ``compute_face_angles`` contract.

    At ``(0, 0, 0)``, head faces camera (`f_cam = R @ [0, 0, 1] = [0, 0, -1]`,
    head `+Y` maps to camera `-Y` up, head `+X` maps to camera `+X`).
    Positive yaw turns nose toward `+X` (subject's left / camera right).
    """
    R_base = np.diag([1.0, -1.0, -1.0])
    # Head-local yaw around +Y: yaw > 0 rotates +Z nose toward +X_cam -> negative Y_head rot or check f_cam
    # In head frame +Z = nose, +X = left, +Y = up; R_base maps +X->+X_cam, +Y->-Y_cam, +Z->-Z_cam.
    # For yaw_deg > 0, compute_face_angles measures f_cam[0] > 0 -> R_yaw rotates nose +Z toward +X.
    # Ry(theta) * [0, 0, 1] = [sin(theta), 0, cos(theta)].
    ry, _ = cv2.Rodrigues(np.array([0.0, np.deg2rad(-yaw_deg), 0.0]))
    rx, _ = cv2.Rodrigues(np.array([np.deg2rad(pitch_deg), 0.0, 0.0]))
    rz, _ = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(roll_deg)]))
    return R_base @ (rz @ rx @ ry)


def generate_synthetic_multiview_dataset(
    basis: HeadBasis | None = None,
    *,
    seed: int = 41,
    pixel_noise_px: float = 0.15,
    surface_noise_mm: float = 0.35,
) -> SyntheticMultiViewDataset:
    """Create a 5-view multi-angle stereo scan (0, -60, +60, -80 profile, +20 chin-up neck)."""
    model_basis = basis or load_head_basis()
    calib = make_scheme_a_calibration()
    rng = np.random.default_rng(seed)

    K = model_basis.num_shape_modes
    true_beta = np.zeros(K, dtype=np.float64)
    # Excite global head/neck scale + cheek/jaw/ear/neck modes for strong ground-truth personalization
    true_beta[: min(8, K)] = np.array([1.6, -1.1, 0.9, -0.7, 0.8, -0.6, 0.5, -0.4])[: min(8, K)]

    ev_neutral = evaluate_head(model_basis, beta=true_beta)
    true_v_head = ev_neutral.vertices_head_mm.astype(np.float64)
    true_canon_468 = ev_neutral.canonical_mm_468.astype(np.float64)

    # Viewpoint specs: (yaw_deg, pitch_deg, roll_deg, neck_rotvec, depth_mm, drop_face_mesh)
    view_specs = [
        (0.0, 0.0, 0.0, np.array([0.0, 0.0, 0.0]), 480.0, False),
        (-58.0, 3.0, 2.0, np.array([0.02, -0.18, 0.0]), 495.0, False),
        (58.0, -3.0, -2.0, np.array([-0.02, 0.18, 0.0]), 495.0, False),
        (-80.0, 4.0, 0.0, np.array([0.05, -0.22, 0.0]), 505.0, True),   # extreme profile: FaceMesh fails!
        (12.0, -20.0, 0.0, np.array([0.22, 0.04, 0.0]), 475.0, False),  # chin-up neck exposure!
    ]

    observations: list[MultiViewObservation] = []
    truths: list[SyntheticViewTruth] = []
    anchor_views_2d: tuple[ViewLandmarks2D, ViewLandmarks2D] | None = None

    for pair_id, (yaw, pitch, roll, neck_rv, z_depth, drop_mesh) in enumerate(view_specs):
        R = _head_rotation(yaw, pitch, roll)
        t = np.array([float(rng.normal(0.0, 8.0)), float(rng.normal(0.0, 6.0)), float(z_depth)], dtype=np.float64)
        ev_k = evaluate_head(model_basis, beta=true_beta, R=R, t_mm=t, neck_rotvec=neck_rv)
        v_cam = ev_k.vertices_cam_mm.astype(np.float64)
        lm_cam = (ev_k.canonical_mm_468.astype(np.float64) @ R.T) + t

        # Determine visible facial landmarks based on forward normal facing camera (-Z)
        # Vertex normal in cam0 is n_head @ R.T; visible if z-component < -0.15
        v_norms_cam = ev_k.vertices_head_mm.astype(np.float64)
        from .flame_head import compute_vertex_normals

        normals_head = compute_vertex_normals(ev_k.vertices_head_mm, model_basis.faces).astype(np.float64)
        normals_cam = normals_head @ R.T
        front_facing = normals_cam[:, 2] < -0.12

        # Facial landmark visibility from yaw angle
        mp_vis = np.ones(LANDMARK_COUNT, dtype=bool)
        if drop_mesh:
            mp_vis[:] = False
        elif yaw < -40.0:
            mp_vis = ev_k.canonical_mm_468[:, 0] <= 12.0
        elif yaw > 40.0:
            mp_vis = ev_k.canonical_mm_468[:, 0] >= -12.0

        face_tri: TriangulatedFace | None = None
        views_2d: tuple[ViewLandmarks2D, ViewLandmarks2D] | None = None
        if mp_vis.any():
            noisy_lm = lm_cam + rng.normal(0.0, surface_noise_mm * 0.5, lm_cam.shape)
            px0, px1 = project_cam0_points(noisy_lm, calib)
            px0 += rng.normal(0.0, pixel_noise_px, px0.shape)
            px1 += rng.normal(0.0, pixel_noise_px, px1.shape)
            conf_arr = np.where(mp_vis, 0.95, 0.0).astype(np.float32)
            v0 = landmarks_from_pixels(px0, conf_arr, calib.cam0.resolution, "synthetic_projection")
            v1 = landmarks_from_pixels(px1, conf_arr, calib.cam1.resolution, "synthetic_projection")
            views_2d = (v0, v1)
            if pair_id == 0:
                anchor_views_2d = views_2d
            face_tri = TriangulatedFace(
                points_cam0_mm=np.where(mp_vis[:, None], noisy_lm, 0.0),
                valid_mask=mp_vis,
                confidence=conf_arr,
                reproj_err_px=np.full((LANDMARK_COUNT, 2), pixel_noise_px, dtype=np.float32),
                epipolar_err_px=np.full(LANDMARK_COUNT, pixel_noise_px * 0.8, dtype=np.float32),
            )

        # Profile / ear / jaw / neck anchors visible from this yaw angle
        anchor_obs: dict[str, tuple[np.ndarray, float]] = {}
        for name, xyz in ev_k.anchors_cam_mm.items():
            # Occlude far ear / far cheek at steep profile
            if yaw < -35.0 and ("left_" in name or name == "neck_left"):
                continue
            if yaw > 35.0 and ("right_" in name or name == "neck_right"):
                continue
            if abs(yaw) < 55.0 and name in ("occiput", "neck_back"):
                continue
            if pitch > -5.0 and name == "neck_back":
                continue
            noisy_a = np.asarray(xyz, dtype=np.float64) + rng.normal(0.0, surface_noise_mm, 3)
            anchor_obs[name] = (noisy_a, 0.92)

        # Segmented stereo surface cloud (front/side face/ears + neck)
        skull_visible = front_facing & (model_basis.region_labels != 8)
        neck_visible = front_facing & (model_basis.region_labels == 8)
        skull_idx = np.flatnonzero(skull_visible)
        neck_idx = np.flatnonzero(neck_visible)
        if len(skull_idx) > 900:
            skull_idx = skull_idx[rng.choice(len(skull_idx), size=900, replace=False)]
        if len(neck_idx) > 350:
            neck_idx = neck_idx[rng.choice(len(neck_idx), size=350, replace=False)]

        skull_pts = v_cam[skull_idx] + rng.normal(0.0, surface_noise_mm, (len(skull_idx), 3))
        neck_pts = v_cam[neck_idx] + rng.normal(0.0, surface_noise_mm, (len(neck_idx), 3))
        cloud = np.vstack((skull_pts, neck_pts))
        labels = np.concatenate(
            (np.full(len(skull_pts), SEG_FACE_SKIN, dtype=np.uint8), np.full(len(neck_pts), SEG_BODY_SKIN, dtype=np.uint8))
        )

        observations.append(
            MultiViewObservation(
                pair_id=pair_id,
                sync_delta_ms=3.0,
                face_tri=face_tri,
                anchor_points_cam0_mm=anchor_obs,
                surface_cloud_cam0_mm=cloud,
                surface_labels=labels,
                views_2d=views_2d,
                estimated_yaw_deg=yaw,
            )
        )
        truths.append(
            SyntheticViewTruth(
                pair_id=pair_id,
                yaw_deg=yaw,
                pitch_deg=pitch,
                neck_rotvec=neck_rv.astype(np.float64),
                R=R,
                t_mm=t,
                eye_keepout_cam_mm=ev_k.eye_keepout_cam_mm.astype(np.float64),
                anchors_cam_mm={k: v.astype(np.float64) for k, v in ev_k.anchors_cam_mm.items()},
                landmarks_468_cam0_mm=lm_cam,
                landmarks_468_visible=mp_vis,
                skull_surface_cam0_mm=skull_pts,
                neck_surface_cam0_mm=neck_pts,
            )
        )

    assert anchor_views_2d is not None
    return SyntheticMultiViewDataset(
        calibration=calib,
        basis=model_basis,
        true_beta=true_beta,
        true_v_head_mm=true_v_head,
        true_canonical_468_mm=true_canon_468,
        true_eye_keepout_head_mm=ev_neutral.eye_keepout_head_mm.astype(np.float64),
        observations=observations,
        view_truths=truths,
        anchor_views_2d=anchor_views_2d,
    )
