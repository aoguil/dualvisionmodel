"""Metric DLT and robust two-view reprojection refinement in the cam0 frame."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import CameraIntrinsics, StereoCalibration, sampson_errors_px, undistort_pixels
from .landmarks import LANDMARK_COUNT, ViewLandmarks2D


@dataclass(frozen=True)
class TriangulatedFace:
    points_cam0_mm: np.ndarray
    valid_mask: np.ndarray
    confidence: np.ndarray
    reproj_err_px: np.ndarray
    epipolar_err_px: np.ndarray


def project_cam0_points(points: np.ndarray, calib: StereoCalibration) -> tuple[np.ndarray, np.ndarray]:
    """Project a set of cam0-frame points to the two distorted native image planes."""
    obj = np.asarray(points, np.float64).reshape(-1, 3)
    r01 = cv2.Rodrigues(calib.R)[0]
    return (
        cv2.projectPoints(obj, np.zeros(3), np.zeros(3), calib.cam0.K, calib.cam0.dist_coeffs)[0].reshape(-1, 2),
        cv2.projectPoints(obj, r01, calib.T_mm, calib.cam1.K, calib.cam1.dist_coeffs)[0].reshape(-1, 2),
    )


def _residuals_and_jacobian(points, observations, calib, rvec1):
    residuals, jacobians = [], []
    views = ((calib.cam0, np.zeros(3), np.zeros(3), np.eye(3)), (calib.cam1, rvec1, calib.T_mm, calib.R))
    for observed, (camera, rvec, tvec, R) in zip(observations, views):
        projected, jac = cv2.projectPoints(points, rvec, tvec, camera.K, camera.dist_coeffs)
        residuals.append(projected.reshape(-1, 2) - observed)
        jacobians.append(jac[:, 3:6].reshape(-1, 2, 3) @ R)
    return np.column_stack(residuals), np.concatenate(jacobians, axis=1)


def _refine_points(points, observations, calib, weights, huber_px):
    """Independent Huber IRLS reprojection fits, batched over the triangulated vertices."""
    rot1 = cv2.Rodrigues(calib.R)[0]
    for _ in range(10):
        residuals, jac = _residuals_and_jacobian(points, observations, calib, rot1)
        huber = np.minimum(1.0, huber_px / np.maximum(np.abs(residuals), 1e-12))
        weighted_jt = (jac * (huber * weights)[:, :, None]).transpose(0, 2, 1)
        hessian = weighted_jt @ jac + 1e-8 * np.eye(3)
        gradient = (weighted_jt @ residuals[..., None])
        update = np.linalg.solve(hessian, gradient).squeeze(axis=2)
        # Leave substantial outliers for geometric rejection without taking a step through either camera.
        length = np.linalg.norm(update, axis=1)
        points -= update * np.minimum(1.0, 0.1 * points[:, 2] / np.maximum(length, 1e-12))[:, None]
        if float(np.max(length)) < 1e-6:
            break
    return points


def _usable_view(view: ViewLandmarks2D, camera: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(view.points_px, dtype=np.float64)
    confidence = np.asarray(view.confidence, dtype=np.float64)
    if points.shape != (LANDMARK_COUNT, 2) or confidence.shape != (LANDMARK_COUNT,):
        raise ValueError("Triangulation requires two views with 468 landmarks each")
    inside = (points >= 0).all(axis=1) & (points < camera.resolution).all(axis=1)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence) & (confidence > 0) & inside
    return points, np.clip(confidence, 0, 1), valid


def triangulate_landmarks(
    view0: ViewLandmarks2D, view1: ViewLandmarks2D, calib: StereoCalibration, *,
    max_epipolar_err_px: float = 4.0, max_reproj_err_px: float = 4.0,
    min_depth_mm: float = 50.0, min_ray_angle_deg: float = 0.25, huber_px: float = 1.0,
) -> TriangulatedFace:
    """Triangulate matching indices and reject poor pairs before metric head fitting.

    Rejected points and unavailable diagnostics are zero-filled. The validity
    mask distinguishes them from observations with zero reprojection error.
    """
    calib.validate()
    limits = (max_epipolar_err_px, max_reproj_err_px, min_depth_mm, min_ray_angle_deg, huber_px)
    if not np.isfinite(limits).all() or min(limits) <= 0 or min_ray_angle_deg >= 90:
        raise ValueError("Invalid triangulation thresholds")
    result = TriangulatedFace(
        np.zeros((LANDMARK_COUNT, 3), np.float64), np.zeros(LANDMARK_COUNT, bool),
        np.zeros(LANDMARK_COUNT, np.float32), np.zeros((LANDMARK_COUNT, 2), np.float32),
        np.zeros(LANDMARK_COUNT, np.float32),
    )
    if not view0.detected or not view1.detected:
        return result
    p0, c0, ok0 = _usable_view(view0, calib.cam0)
    p1, c1, ok1 = _usable_view(view1, calib.cam1)
    idx = np.flatnonzero(ok0 & ok1)
    if idx.size == 0:
        return result

    u0, u1 = undistort_pixels(p0[idx], calib.cam0, normalized=True), undistort_pixels(p1[idx], calib.cam1, normalized=True)
    finite = np.isfinite(u0).all(axis=1) & np.isfinite(u1).all(axis=1)
    idx, u0, u1 = idx[finite], u0[finite], u1[finite]
    if idx.size == 0:
        return result
    rays0, rays1 = np.column_stack((u0, np.ones(len(idx)))), np.column_stack((u1, np.ones(len(idx))))
    undist0, undist1 = (rays0 @ calib.cam0.K.T)[:, :2], (rays1 @ calib.cam1.K.T)[:, :2]
    errors = sampson_errors_px(calib.F, undist0, undist1)
    result.epipolar_err_px[idx] = np.where(np.isfinite(errors), errors, 0)
    rays1_cam0 = rays1 @ calib.R
    angle_sine = np.linalg.norm(np.cross(rays0, rays1_cam0), axis=1) / (
        np.linalg.norm(rays0, axis=1) * np.linalg.norm(rays1_cam0, axis=1)
    )
    gate = (errors <= max_epipolar_err_px) & (angle_sine >= np.sin(np.deg2rad(min_ray_angle_deg)))
    idx = idx[gate]
    if idx.size == 0:
        return result

    Xw = cv2.triangulatePoints(np.eye(3, 4), np.column_stack((calib.R, calib.T_mm)), u0[gate].T, u1[gate].T).T
    points = np.divide(Xw[:, :3], Xw[:, 3:], out=np.zeros_like(Xw[:, :3]), where=np.abs(Xw[:, 3:]) > 1e-12)

    def valid_depths(xyz: np.ndarray) -> np.ndarray:
        return (
            np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > min_depth_mm)
            & (xyz @ calib.R[2] + calib.T_mm[2] > min_depth_mm)
        )

    forward = valid_depths(points)
    idx, points = idx[forward], points[forward]
    if idx.size == 0:
        return result
    weights = np.repeat(np.column_stack((c0[idx], c1[idx])), 2, axis=1)
    points = _refine_points(points, (p0[idx], p1[idx]), calib, weights, huber_px)
    pred0, pred1 = project_cam0_points(points, calib)
    reproj = np.column_stack((np.linalg.norm(pred0 - p0[idx], axis=1), np.linalg.norm(pred1 - p1[idx], axis=1)))
    result.reproj_err_px[idx] = np.where(np.isfinite(reproj), reproj, 0)
    valid = valid_depths(points) & (reproj <= max_reproj_err_px).all(axis=1)
    chosen = idx[valid]
    result.points_cam0_mm[chosen] = points[valid]
    result.valid_mask[chosen] = True
    error_weight = 1.0 / (1.0 + (result.epipolar_err_px[chosen] / max_epipolar_err_px) ** 2)
    result.confidence[chosen] = np.sqrt(c0[chosen] * c1[chosen]) * error_weight
    return result
