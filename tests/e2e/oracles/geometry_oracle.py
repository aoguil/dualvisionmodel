"""Geometric, metric scale, pose, normal, area, and epipolar/PnP verification oracle.

Never imports src/dualvision/.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ..fixtures.canonical_assets_e2e import PNP_IDX, compute_model5
from ..fixtures.stereo_rig import euler_from_R_oracle, face_angles_oracle


def validate_canonical_signs_and_bounds(canonical_mm: np.ndarray) -> None:
    """Assert gen_canonical_table.py coordinate frame origin, signs, and human bounds."""
    v = np.asarray(canonical_mm, dtype=np.float64)
    if v.shape != (468, 3) or not np.isfinite(v).all():
        raise AssertionError(f"canonical_mm invalid shape/values: {v.shape}")

    nose_err = float(np.linalg.norm(v[1]))
    if nose_err > 1e-3:
        raise AssertionError(f"Origin vertex 1 (nose tip) != [0,0,0]: ||v[1]|| = {nose_err:.4f} mm")

    if not (v[33, 0] < 0.0 < v[263, 0]):
        raise AssertionError(f"X axis eye sign violated: v[33,0]={v[33,0]:.2f}, v[263,0]={v[263,0]:.2f}")
    if not (v[10, 1] > v[152, 1]):
        raise AssertionError(f"Y axis up sign violated: v[10,1]={v[10,1]:.2f} <= v[152,1]={v[152,1]:.2f}")
    if not (v[1, 2] > v[152, 2] and v[1, 2] > v[234, 2]):
        raise AssertionError(
            f"Z axis toward-camera violated: v[1,2]={v[1,2]:.2f}, v[152,2]={v[152,2]:.2f}, v[234,2]={v[234,2]:.2f}"
        )
    if not (v[61, 0] < 0.0 < v[291, 0]):
        raise AssertionError(f"Mouth corner X sign violated: v[61,0]={v[61,0]:.2f}, v[291,0]={v[291,0]:.2f}")
    if not (v[133, 0] < 0.0 < v[362, 0]):
        raise AssertionError(f"Inner eye X sign violated: v[133,0]={v[133,0]:.2f}, v[362,0]={v[362,0]:.2f}")
    if not (v[234, 0] < 0.0 < v[454, 0]):
        raise AssertionError(f"Cheek X sign violated: v[234,0]={v[234,0]:.2f}, v[454,0]={v[454,0]:.2f}")

    eye_span = float(np.linalg.norm(v[33] - v[263]))
    if not (55.0 <= eye_span <= 130.0):
        raise AssertionError(f"Implausible outer eye span dist(33,263) = {eye_span:.2f} mm")
    nose_chin = float(np.linalg.norm(v[1] - v[152]))
    if not (50.0 <= nose_chin <= 130.0):
        raise AssertionError(f"Implausible nose-to-chin dist(1,152) = {nose_chin:.2f} mm")


def validate_metric_scale_recovery(
    canonical_mm: np.ndarray, gt_eye_span_mm: float, tol_mm: float = 3.0
) -> float:
    """Verify true metric outer-eye span recovery (not clamped to generic 86.6 mm)."""
    v = np.asarray(canonical_mm, dtype=np.float64)
    measured = float(np.linalg.norm(v[33] - v[263]))
    if abs(measured - gt_eye_span_mm) > tol_mm:
        raise AssertionError(
            f"Metric eye span {measured:.2f} mm differs from GT {gt_eye_span_mm:.2f} mm by > {tol_mm:.2f} mm"
        )
    return measured


def validate_pose_and_angles(
    canonical_mm: np.ndarray,
    vertices_cam_mm: np.ndarray,
    R: np.ndarray,
    t_mm: np.ndarray,
    angles_deg: Optional[Dict[str, float]] = None,
    euler_deg: Optional[Tuple[float, float, float]] = None,
    max_rigid_err_mm: float = 0.05,
    max_angle_err_deg: float = 0.1,
) -> None:
    """Verify rigid transform consistency, SO(3) orthogonality, depth, and FacePose angles."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t_mm = np.asarray(t_mm, dtype=np.float64).reshape(3)
    if not (np.isfinite(R).all() and np.isfinite(t_mm).all()):
        raise AssertionError("Non-finite R or t_mm")

    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-4 or abs(det_r - 1.0) > 1e-4:
        raise AssertionError(f"R not in SO(3): ortho_err={ortho_err:.2e}, det={det_r:.6f}")
    if t_mm[2] <= 80.0:
        raise AssertionError(f"Pose depth t_mm[2]={t_mm[2]:.2f} mm <= 80.0 mm")

    pred_cam = (R @ np.asarray(canonical_mm, dtype=np.float64).T).T + t_mm.reshape(1, 3)
    rigid_err = float(np.max(np.linalg.norm(pred_cam - np.asarray(vertices_cam_mm, dtype=np.float64), axis=1)))
    if rigid_err > max_rigid_err_mm:
        raise AssertionError(
            f"Max rigid transform error ||R @ canonical + t - vertices_cam|| = {rigid_err:.4f} mm > {max_rigid_err_mm}"
        )

    exp_angles = face_angles_oracle(R, t_mm)
    if angles_deg is not None:
        for k in ("yaw", "off", "obl", "bear"):
            if abs(float(angles_deg[k]) - exp_angles[k]) > max_angle_err_deg:
                raise AssertionError(
                    f"angles_deg[{k}]={angles_deg[k]:.3f} != oracle {exp_angles[k]:.3f}"
                )

    exp_euler = euler_from_R_oracle(R)
    if euler_deg is not None:
        for idx, name in enumerate(("yaw", "pitch", "roll")):
            # Handle +/-180 wraparound for pitch
            diff = abs(float(euler_deg[idx]) - exp_euler[idx])
            diff = min(diff, abs(diff - 360.0), abs(diff + 360.0))
            if diff > max_angle_err_deg:
                raise AssertionError(
                    f"euler_deg[{name}]={euler_deg[idx]:.3f} != oracle {exp_euler[idx]:.3f}"
                )


def validate_normals_areas_model5(
    canonical_mm: np.ndarray,
    normals: np.ndarray,
    area_mm2: np.ndarray,
    model5_mm: np.ndarray,
) -> None:
    """Validate unit outward normals, dual barycentric areas, and 5-pt MODEL5 formula."""
    n = np.asarray(normals, dtype=np.float64)
    if n.shape != (468, 3) or not np.isfinite(n).all():
        raise AssertionError(f"Invalid normals shape/values: {n.shape}")
    norms = np.linalg.norm(n, axis=1)
    max_unit_err = float(np.max(np.abs(norms - 1.0)))
    if max_unit_err > 1e-3:
        raise AssertionError(f"Normals not unit length: max |norm - 1| = {max_unit_err:.4e}")

    if n[1, 2] <= 0.7:
        raise AssertionError(f"Nose normal[1,2]={n[1,2]:.3f} <= 0.7 (expected outward +Z)")
    if n[10, 2] <= 0.0:
        raise AssertionError(f"Forehead normal[10,2]={n[10,2]:.3f} <= 0")
    if n[234, 0] >= 0.0:
        raise AssertionError(f"Right cheek normal[234,0]={n[234,0]:.3f} >= 0 (expected < 0)")
    if n[454, 0] <= 0.0:
        raise AssertionError(f"Left cheek normal[454,0]={n[454,0]:.3f} <= 0 (expected > 0)")

    area = np.asarray(area_mm2, dtype=np.float64)
    if area.shape != (468,) or not np.isfinite(area).all() or np.any(area <= 0.0):
        raise AssertionError("area_mm2 must be finite and strictly positive for all 468 vertices")
    total_area = float(np.sum(area))
    med_area = float(np.median(area))
    if not (18000.0 <= total_area <= 55000.0):
        raise AssertionError(f"Total facial surface area {total_area:.1f} mm^2 outside [18000, 55000]")
    if not (15.0 <= med_area <= 110.0):
        raise AssertionError(f"Median vertex area {med_area:.2f} mm^2 outside [15, 110]")

    exp_m5 = compute_model5(canonical_mm).astype(np.float64)
    m5 = np.asarray(model5_mm, dtype=np.float64)
    if m5.shape != (5, 3) or float(np.max(np.abs(m5 - exp_m5))) > 1e-2:
        raise AssertionError("model5_mm does not match oblique_det formula on canonical_mm")
    if not (m5[3, 0] < 0.0 < m5[4, 0]):
        raise AssertionError(f"MODEL5 mouth corners X sign violated: {m5[3,0]:.2f}, {m5[4,0]:.2f}")


def sampson_epipolar_errors(F: np.ndarray, pts0: np.ndarray, pts1: np.ndarray) -> np.ndarray:
    """Compute per-point Sampson epipolar distance (px) given fundamental matrix F (cam0 -> cam1)."""
    p0 = np.asarray(pts0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    x0 = np.concatenate([p0, np.ones((len(p0), 1))], axis=1)
    x1 = np.concatenate([p1, np.ones((len(p1), 1))], axis=1)
    Fx0 = (F @ x0.T).T
    Ftx1 = (F.T @ x1.T).T
    num = np.sum(x1 * Fx0, axis=1)
    denom = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2
    return np.abs(num) / np.sqrt(np.maximum(denom, 1e-12))


def compute_loo_pnp_rmse(
    canonical_mm: np.ndarray,
    pts_2d_px: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> float:
    """Leave-One-Out 32-pt PnP RMSE (px) mirroring tools/verify_template_shape.py --loo."""
    import cv2  # Requires opencv inside .venv

    canon = np.asarray(canonical_mm, dtype=np.float64)
    pts2d = np.asarray(pts_2d_px, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)

    errs = []
    obj_all = canon[PNP_IDX]
    img_all = pts2d[PNP_IDX]
    for hold in range(len(PNP_IDX)):
        mask = np.ones(len(PNP_IDX), dtype=bool)
        mask[hold] = False
        obj_tr = np.ascontiguousarray(obj_all[mask], dtype=np.float64)
        img_tr = np.ascontiguousarray(img_all[mask], dtype=np.float64)
        und = cv2.undistortPoints(img_tr.reshape(-1, 1, 2), K, D, P=K)
        ok, rvec, tvec = cv2.solvePnP(obj_tr, und, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise AssertionError(f"LOO solvePnP failed at hold={hold}")
        rvec, tvec = cv2.solvePnPRefineLM(obj_tr, img_tr.reshape(-1, 1, 2), K, D, rvec, tvec)
        proj, _ = cv2.projectPoints(obj_all[hold : hold + 1], rvec, tvec, K, D)
        errs.append(float(np.linalg.norm(proj.reshape(2) - img_all[hold])))
    return float(np.sqrt(np.mean(np.square(errs))))
