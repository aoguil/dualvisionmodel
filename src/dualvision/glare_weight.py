"""Single-view R-channel red/NIR glare suppression and weighted sparse DLT."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .calibration import CameraIntrinsics, StereoCalibration, sampson_errors_px, undistort_pixels
from .spec_25pt import Observation2D
from .triangulation import project_cam0_points


@dataclass(frozen=True)
class SparseTriangulationResult:
    """Generic N-point weighted sparse DLT triangulation output in ``cam0`` (mm)."""

    points_cam0_mm: np.ndarray
    valid_mask: np.ndarray
    effective_weights: np.ndarray
    reproj_err_px: np.ndarray
    epipolar_err_px: np.ndarray


def _validate_image_input(image_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(image_bgr)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got dtype {arr.dtype}")
    if arr.ndim == 2:
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D image, got shape {arr.shape}")
        return arr, False
    if arr.ndim == 3 and arr.shape[2] == 1:
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected non-empty image, got shape {arr.shape}")
        return arr[:, :, 0], False
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected non-empty BGR image, got shape {arr.shape}")
        return arr, True
    raise ValueError(f"Expected BGR (H, W, 3) or grayscale (H, W) uint8 image, got shape {arr.shape}")


def compute_glare_weight_map(
    image_bgr: np.ndarray,
    *,
    r_sat_threshold: int = 250,
    red_dominance_margin: float = 35.0,
    dilate_radius_px: int = 3,
    soft_falloff_px: float = 6.0,
) -> np.ndarray:
    """Compute per-pixel glare suppression weights in ``[0.0, 1.0]``.

    Detects R-channel saturation (``R >= r_sat_threshold``) and strong local
    red/NIR glare spots (elevated R significantly exceeding G and B), expands
    the zero-weight core by ``dilate_radius_px`` to protect local keypoint/corner
    gradients from bloom edges, and smoothly restores weights to ``1.0`` over
    ``soft_falloff_px``. Single-channel grayscale images are also supported.
    """
    arr, is_bgr = _validate_image_input(image_bgr)
    if isinstance(r_sat_threshold, bool) or not np.isfinite(r_sat_threshold) or not (1 <= int(r_sat_threshold) <= 255):
        raise ValueError(f"r_sat_threshold must be in [1, 255], got {r_sat_threshold}")
    if not np.isfinite(red_dominance_margin) or red_dominance_margin < 0.0:
        raise ValueError(f"red_dominance_margin must be finite and >= 0, got {red_dominance_margin}")
    if isinstance(dilate_radius_px, bool) or int(dilate_radius_px) < 0:
        raise ValueError(f"dilate_radius_px must be >= 0, got {dilate_radius_px}")
    if not np.isfinite(soft_falloff_px) or soft_falloff_px < 0.0:
        raise ValueError(f"soft_falloff_px must be finite and >= 0, got {soft_falloff_px}")

    sat_thr = float(int(r_sat_threshold))
    dilate_r = int(dilate_radius_px)
    falloff = float(soft_falloff_px)
    h, w = arr.shape[:2]

    if is_bgr:
        b_f = arr[:, :, 0].astype(np.float64)
        g_f = arr[:, :, 1].astype(np.float64)
        r_f = arr[:, :, 2].astype(np.float64)
        r_sat = r_f >= sat_thr
        r_dom_floor = max(0.0, sat_thr - 20.0)
        gb_max = np.maximum(g_f, b_f)
        red_dom = (r_f >= r_dom_floor) & ((r_f - gb_max) >= float(red_dominance_margin))
        core_mask = r_sat | red_dom
    else:
        gray_f = arr.astype(np.float64)
        core_mask = gray_f >= sat_thr

    if not np.any(core_mask):
        return np.ones((h, w), dtype=np.float64)
    if np.all(core_mask):
        return np.zeros((h, w), dtype=np.float64)

    contaminated = core_mask.astype(np.uint8)
    if dilate_r > 0:
        ksize = 2 * dilate_r + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        contaminated = cv2.dilate(contaminated, kernel, iterations=1)

    if np.all(contaminated > 0):
        return np.zeros((h, w), dtype=np.float64)
    if falloff <= 0.0:
        return np.where(contaminated > 0, 0.0, 1.0).astype(np.float64)

    free_u8 = np.where(contaminated > 0, 0, 1).astype(np.uint8)
    dist_px = cv2.distanceTransform(free_u8, cv2.DIST_L2, 5).astype(np.float64)
    t = np.clip(dist_px / falloff, 0.0, 1.0)
    weights = t * t * (3.0 - 2.0 * t)
    weights[contaminated > 0] = 0.0
    return np.clip(weights, 0.0, 1.0)


def compute_point_glare_weights(
    image_bgr: np.ndarray,
    points_uv_px: np.ndarray,
    *,
    patch_radius_px: int = 4,
    r_sat_threshold: int = 250,
    red_dominance_margin: float = 35.0,
    dilate_radius_px: int = 3,
    soft_falloff_px: float = 6.0,
    weight_map: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate per-point glare weights ``(N,)`` in ``[0.0, 1.0]`` for pixel observations.

    Non-finite coordinates, out-of-bounds coordinates, or points whose center or
    ``patch_radius_px`` neighborhood touches a red-glare / saturated region are
    assigned ``0.0``. Uncontaminated regions receive ``1.0`` (or continuous
    weights in ``(0.0, 1.0)`` along the outer falloff band).
    """
    arr, _ = _validate_image_input(image_bgr)
    pts = np.asarray(points_uv_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points_uv_px must have shape (N, 2), got {pts.shape}")
    if isinstance(patch_radius_px, bool) or int(patch_radius_px) < 0:
        raise ValueError(f"patch_radius_px must be >= 0, got {patch_radius_px}")

    n_pts = pts.shape[0]
    if n_pts == 0:
        return np.empty(0, dtype=np.float64)

    h, w = arr.shape[:2]
    if weight_map is None:
        wmap = compute_glare_weight_map(
            arr,
            r_sat_threshold=r_sat_threshold,
            red_dominance_margin=red_dominance_margin,
            dilate_radius_px=dilate_radius_px,
            soft_falloff_px=soft_falloff_px,
        )
    else:
        wmap = np.asarray(weight_map, dtype=np.float64)
        if wmap.shape != (h, w) or not np.isfinite(wmap).all():
            raise ValueError(f"weight_map must be finite with shape {(h, w)}, got {wmap.shape}")
        wmap = np.clip(wmap, 0.0, 1.0)

    radius = int(patch_radius_px)
    out = np.zeros(n_pts, dtype=np.float64)
    for idx in range(n_pts):
        u, v = float(pts[idx, 0]), float(pts[idx, 1])
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        if u < 0.0 or u >= float(w) or v < 0.0 or v >= float(h):
            continue
        u0 = max(0, int(np.floor(u)) - radius)
        u1 = min(w, int(np.ceil(u)) + radius + 1)
        v0 = max(0, int(np.floor(v)) - radius)
        v1 = min(h, int(np.ceil(v)) + radius + 1)
        if u1 <= u0 or v1 <= v0:
            continue
        out[idx] = float(np.min(wmap[v0:v1, u0:u1]))
    return np.clip(out, 0.0, 1.0)


def _prepare_view_weights(
    points_uv_px: np.ndarray,
    camera: CameraIntrinsics,
    confidence: np.ndarray | None,
    glare_weights: np.ndarray | None,
    image_bgr: np.ndarray | None,
    min_confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_pts = points_uv_px.shape[0]
    if confidence is None:
        conf = np.ones(n_pts, dtype=np.float64)
    else:
        conf = np.asarray(confidence, dtype=np.float64)
        if conf.shape != (n_pts,):
            raise ValueError(f"Expected confidence shape {(n_pts,)}, got {conf.shape}")

    if glare_weights is None:
        if image_bgr is not None:
            glare = compute_point_glare_weights(image_bgr, points_uv_px)
        else:
            glare = np.ones(n_pts, dtype=np.float64)
    else:
        glare = np.asarray(glare_weights, dtype=np.float64)
        if glare.shape != (n_pts,):
            raise ValueError(f"Expected glare_weights shape {(n_pts,)}, got {glare.shape}")

    finite_c = np.isfinite(conf)
    finite_g = np.isfinite(glare)
    c_safe = np.where(finite_c, conf, -1.0)
    g_safe = np.where(finite_g, glare, -1.0)
    finite_cg = finite_c & finite_g & (c_safe >= 0.0) & (g_safe >= 0.0)
    effective_w = np.where(finite_cg, np.clip(c_safe, 0.0, 1.0) * np.clip(g_safe, 0.0, 1.0), 0.0)

    finite_uv = np.isfinite(points_uv_px).all(axis=1)
    w_px, h_px = float(camera.resolution[0]), float(camera.resolution[1])
    inside = np.zeros(n_pts, dtype=bool)
    if np.any(finite_uv):
        uv_f = points_uv_px[finite_uv]
        inside[finite_uv] = (
            (uv_f[:, 0] >= 0.0)
            & (uv_f[:, 0] < w_px)
            & (uv_f[:, 1] >= 0.0)
            & (uv_f[:, 1] < h_px)
        )

    usable = inside & finite_cg & (effective_w >= min_confidence)
    return points_uv_px, effective_w, usable


def _solve_weighted_dlt_batch(
    u0_norm: np.ndarray,
    u1_norm: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    R: np.ndarray,
    T_mm: np.ndarray,
) -> np.ndarray:
    """Solve ``sqrt(w)``-weighted sparse DLT for ``[I | 0]`` and ``[R | T]``."""
    count = u0_norm.shape[0]
    col_scale = max(float(np.linalg.norm(T_mm)) * 5.0, 500.0)
    inv_s = 1.0 / col_scale

    A = np.zeros((count, 4, 4), dtype=np.float64)
    A[:, 0, 0] = -1.0
    A[:, 0, 2] = u0_norm[:, 0]
    A[:, 1, 1] = -1.0
    A[:, 1, 2] = u0_norm[:, 1]

    A[:, 2, :3] = u1_norm[:, 0:1] * R[2:3, :] - R[0:1, :]
    A[:, 2, 3] = (u1_norm[:, 0] * T_mm[2] - T_mm[0]) * inv_s
    A[:, 3, :3] = u1_norm[:, 1:2] * R[2:3, :] - R[1:2, :]
    A[:, 3, 3] = (u1_norm[:, 1] * T_mm[2] - T_mm[1]) * inv_s

    row_norms = np.linalg.norm(A, axis=2, keepdims=True)
    A = np.divide(A, row_norms, out=np.zeros_like(A), where=row_norms > 1e-12)

    sqrt_w0 = np.sqrt(w0)[:, None, None]
    sqrt_w1 = np.sqrt(w1)[:, None, None]
    A[:, 0:2, :] *= sqrt_w0
    A[:, 2:4, :] *= sqrt_w1

    _, s_vals, vt = np.linalg.svd(A)
    v_last = vt[:, 3, :]
    w_hom = v_last[:, 3] * inv_s
    well_posed = (np.abs(w_hom) > 1e-12) & (s_vals[:, 2] > 1e-12 * np.maximum(s_vals[:, 0], 1e-12))
    points = np.full((count, 3), np.nan, dtype=np.float64)
    if np.any(well_posed):
        points[well_posed] = v_last[well_posed, :3] / w_hom[well_posed, None]
    return points


def _refine_points_weighted(
    points: np.ndarray,
    observations: tuple[np.ndarray, np.ndarray],
    calib: StereoCalibration,
    weights_4: np.ndarray,
    huber_px: float,
) -> np.ndarray:
    """Weighted Huber IRLS native-pixel reprojection refinement in ``cam0`` frame."""
    pts = points.copy()
    rot1 = cv2.Rodrigues(calib.R)[0]
    views = (
        (calib.cam0, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)),
        (calib.cam1, rot1, calib.T_mm, calib.R),
    )
    eye3 = 1e-8 * np.eye(3, dtype=np.float64)
    for _ in range(10):
        residuals_list = []
        jacobians_list = []
        for observed, (camera, rvec, tvec, R_view) in zip(observations, views):
            projected, jac = cv2.projectPoints(pts, rvec, tvec, camera.K, camera.dist_coeffs)
            residuals_list.append(projected.reshape(-1, 2) - observed)
            jacobians_list.append(jac[:, 3:6].reshape(-1, 2, 3) @ R_view)
        residuals = np.column_stack(residuals_list)
        jac_all = np.concatenate(jacobians_list, axis=1)
        if not (np.isfinite(residuals).all() and np.isfinite(jac_all).all()):
            break
        huber = np.minimum(1.0, huber_px / np.maximum(np.abs(residuals), 1e-12))
        weighted_jt = (jac_all * (huber * weights_4)[:, :, None]).transpose(0, 2, 1)
        hessian = weighted_jt @ jac_all + eye3
        gradient = weighted_jt @ residuals[..., None]
        update = np.linalg.solve(hessian, gradient).squeeze(axis=2)
        if not np.isfinite(update).all():
            break
        length = np.linalg.norm(update, axis=1)
        scale = np.minimum(1.0, 0.1 * np.maximum(pts[:, 2], 1.0) / np.maximum(length, 1e-12))
        pts = pts - update * scale[:, None]
        if float(np.max(length)) < 1e-6:
            break
    return pts


def triangulate_sparse_points_weighted(
    points0_uv_px: np.ndarray,
    points1_uv_px: np.ndarray,
    calib: StereoCalibration,
    *,
    confidence0: np.ndarray | None = None,
    confidence1: np.ndarray | None = None,
    glare_weights0: np.ndarray | None = None,
    glare_weights1: np.ndarray | None = None,
    image0_bgr: np.ndarray | None = None,
    image1_bgr: np.ndarray | None = None,
    min_confidence: float = 0.5,
    max_epipolar_err_px: float = 4.0,
    max_reproj_err_px: float = 4.0,
    min_depth_mm: float = 50.0,
    min_ray_angle_deg: float = 0.25,
    refine: bool = True,
    huber_px: float = 1.0,
) -> SparseTriangulationResult:
    """Triangulate ``N`` sparse stereo point pairs with ``SPEC_25PT_NIR`` glare gating.

    Effective weights follow ``w = confidence * glare_weight`` in ``[0, 1]``.
    Any point where either view fails ``w >= min_confidence``, falls outside its
    native image bounds, has non-finite inputs, violates epipolar / ray-angle /
    positive-depth checks, or exceeds ``max_reproj_err_px`` in native distorted
    pixels is rejected (``valid_mask=False``, ``points_cam0_mm=[0, 0, 0]``).
    """
    calib.validate()
    if not np.isfinite(min_confidence) or not (0.0 < min_confidence <= 1.0):
        raise ValueError(f"min_confidence must be in (0, 1], got {min_confidence}")
    limits = (max_epipolar_err_px, max_reproj_err_px, min_depth_mm, min_ray_angle_deg, huber_px)
    if not np.isfinite(limits).all() or min(limits) <= 0.0 or min_ray_angle_deg >= 90.0:
        raise ValueError("Invalid triangulation thresholds")

    p0 = np.asarray(points0_uv_px, dtype=np.float64)
    p1 = np.asarray(points1_uv_px, dtype=np.float64)
    if p0.ndim != 2 or p0.shape[1] != 2 or p1.shape != p0.shape:
        raise ValueError(f"Expected matching (N, 2) point arrays, got {p0.shape} and {p1.shape}")

    n_pts = p0.shape[0]
    points_out = np.zeros((n_pts, 3), dtype=np.float64)
    valid_out = np.zeros(n_pts, dtype=bool)
    reproj_out = np.zeros((n_pts, 2), dtype=np.float64)
    epipolar_out = np.zeros(n_pts, dtype=np.float64)

    if n_pts == 0:
        return SparseTriangulationResult(
            points_cam0_mm=points_out,
            valid_mask=valid_out,
            effective_weights=np.zeros((0, 2), dtype=np.float64),
            reproj_err_px=reproj_out,
            epipolar_err_px=epipolar_out,
        )

    p0, w0, ok0 = _prepare_view_weights(p0, calib.cam0, confidence0, glare_weights0, image0_bgr, min_confidence)
    p1, w1, ok1 = _prepare_view_weights(p1, calib.cam1, confidence1, glare_weights1, image1_bgr, min_confidence)
    effective_weights = np.column_stack((w0, w1))

    idx = np.flatnonzero(ok0 & ok1)
    if idx.size == 0:
        return SparseTriangulationResult(
            points_cam0_mm=points_out,
            valid_mask=valid_out,
            effective_weights=effective_weights,
            reproj_err_px=reproj_out,
            epipolar_err_px=epipolar_out,
        )

    u0 = undistort_pixels(p0[idx], calib.cam0, normalized=True)
    u1 = undistort_pixels(p1[idx], calib.cam1, normalized=True)
    finite_u = np.isfinite(u0).all(axis=1) & np.isfinite(u1).all(axis=1)
    idx, u0, u1 = idx[finite_u], u0[finite_u], u1[finite_u]
    if idx.size == 0:
        return SparseTriangulationResult(
            points_cam0_mm=points_out,
            valid_mask=valid_out,
            effective_weights=effective_weights,
            reproj_err_px=reproj_out,
            epipolar_err_px=epipolar_out,
        )

    rays0 = np.column_stack((u0, np.ones(len(idx), dtype=np.float64)))
    rays1 = np.column_stack((u1, np.ones(len(idx), dtype=np.float64)))
    undist0 = (rays0 @ calib.cam0.K.T)[:, :2]
    undist1 = (rays1 @ calib.cam1.K.T)[:, :2]
    epi_errors = sampson_errors_px(calib.F, undist0, undist1)
    epipolar_out[idx] = np.where(np.isfinite(epi_errors), epi_errors, 0.0)

    rays1_cam0 = rays1 @ calib.R
    denom = np.linalg.norm(rays0, axis=1) * np.linalg.norm(rays1_cam0, axis=1)
    angle_sine = np.divide(
        np.linalg.norm(np.cross(rays0, rays1_cam0), axis=1),
        denom,
        out=np.zeros(len(idx), dtype=np.float64),
        where=denom > 1e-12,
    )
    min_sine = float(np.sin(np.deg2rad(min_ray_angle_deg)))
    gate = np.isfinite(epi_errors) & (epi_errors <= max_epipolar_err_px) & (angle_sine >= min_sine)
    idx, u0, u1 = idx[gate], u0[gate], u1[gate]
    if idx.size == 0:
        return SparseTriangulationResult(
            points_cam0_mm=points_out,
            valid_mask=valid_out,
            effective_weights=effective_weights,
            reproj_err_px=reproj_out,
            epipolar_err_px=epipolar_out,
        )

    points = _solve_weighted_dlt_batch(u0, u1, w0[idx], w1[idx], calib.R, calib.T_mm)

    def _valid_depths(xyz: np.ndarray) -> np.ndarray:
        finite_xyz = np.isfinite(xyz).all(axis=1)
        ok = np.zeros(len(xyz), dtype=bool)
        if np.any(finite_xyz):
            pts_f = xyz[finite_xyz]
            ok[finite_xyz] = (pts_f[:, 2] > min_depth_mm) & (pts_f @ calib.R[2] + calib.T_mm[2] > min_depth_mm)
        return ok

    forward = _valid_depths(points)
    idx, points = idx[forward], points[forward]
    if idx.size == 0:
        return SparseTriangulationResult(
            points_cam0_mm=points_out,
            valid_mask=valid_out,
            effective_weights=effective_weights,
            reproj_err_px=reproj_out,
            epipolar_err_px=epipolar_out,
        )

    if refine:
        weights_4 = np.repeat(np.column_stack((w0[idx], w1[idx])), 2, axis=1)
        points = _refine_points_weighted(points, (p0[idx], p1[idx]), calib, weights_4, huber_px)

    pred0, pred1 = project_cam0_points(points, calib)
    reproj = np.column_stack((
        np.linalg.norm(pred0 - p0[idx], axis=1),
        np.linalg.norm(pred1 - p1[idx], axis=1),
    ))
    reproj_out[idx] = np.where(np.isfinite(reproj), reproj, 0.0)

    final_ok = _valid_depths(points) & np.isfinite(reproj).all(axis=1) & (reproj <= max_reproj_err_px).all(axis=1)
    chosen = idx[final_ok]
    points_out[chosen] = points[final_ok]
    valid_out[chosen] = True

    return SparseTriangulationResult(
        points_cam0_mm=points_out,
        valid_mask=valid_out,
        effective_weights=effective_weights,
        reproj_err_px=reproj_out,
        epipolar_err_px=epipolar_out,
    )


def triangulate_observations_2d(
    obs0: Sequence[Observation2D],
    obs1: Sequence[Observation2D],
    calib: StereoCalibration,
    *,
    image0_bgr: np.ndarray | None = None,
    image1_bgr: np.ndarray | None = None,
    min_confidence: float = 0.5,
    max_epipolar_err_px: float = 4.0,
    max_reproj_err_px: float = 4.0,
    min_depth_mm: float = 50.0,
    min_ray_angle_deg: float = 0.25,
    refine: bool = True,
    huber_px: float = 1.0,
) -> SparseTriangulationResult:
    """Triangulate paired ``Observation2D`` sequences under ``SPEC_25PT_NIR`` rules."""
    if len(obs0) != len(obs1):
        raise ValueError(f"Mismatched Observation2D lengths: {len(obs0)} vs {len(obs1)}")
    n_pts = len(obs0)
    if n_pts == 0:
        return triangulate_sparse_points_weighted(
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            calib,
            min_confidence=min_confidence,
            max_epipolar_err_px=max_epipolar_err_px,
            max_reproj_err_px=max_reproj_err_px,
            min_depth_mm=min_depth_mm,
            min_ray_angle_deg=min_ray_angle_deg,
            refine=refine,
            huber_px=huber_px,
        )

    p0 = np.array([[o.u_px, o.v_px] for o in obs0], dtype=np.float64)
    p1 = np.array([[o.u_px, o.v_px] for o in obs1], dtype=np.float64)
    c0 = np.array([o.confidence for o in obs0], dtype=np.float64)
    c1 = np.array([o.confidence for o in obs1], dtype=np.float64)
    g0 = np.array([o.glare_weight for o in obs0], dtype=np.float64)
    g1 = np.array([o.glare_weight for o in obs1], dtype=np.float64)

    if image0_bgr is not None:
        g0 = np.minimum(g0, compute_point_glare_weights(image0_bgr, p0))
    if image1_bgr is not None:
        g1 = np.minimum(g1, compute_point_glare_weights(image1_bgr, p1))

    return triangulate_sparse_points_weighted(
        p0,
        p1,
        calib,
        confidence0=c0,
        confidence1=c1,
        glare_weights0=g0,
        glare_weights1=g1,
        min_confidence=min_confidence,
        max_epipolar_err_px=max_epipolar_err_px,
        max_reproj_err_px=max_reproj_err_px,
        min_depth_mm=min_depth_mm,
        min_ray_angle_deg=min_ray_angle_deg,
        refine=refine,
        huber_px=huber_px,
    )

