"""Fit metric face shape and complete a triangle mesh around the observed surface."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .calibration import StereoCalibration
from .canonical_assets import (
    CANONICAL_MM_GENERIC, CANONICAL_TRIANGLES, FACE_OVAL_RING, NOSE_TIP_IDX,
    TESSELATION_UNDIRECTED, compute_face_angles, compute_model5, compute_normals_and_areas,
    validate_canonical_frame,
)
from .capture import StereoFramePair
from .triangulation import TriangulatedFace


@dataclass(frozen=True)
class HeadPose:
    R: np.ndarray
    t_mm: np.ndarray
    euler_deg: tuple[float, float, float]
    angles_deg: dict[str, float]


@dataclass(frozen=True)
class HeadMesh:
    vertices: np.ndarray
    faces: np.ndarray
    stereo_cloud_points: int
    stereo_supported_vertices: int


@dataclass(frozen=True)
class HeadModelResult:
    canonical_mm: np.ndarray
    vertices_cam_mm: np.ndarray
    pose: HeadPose
    normals: np.ndarray
    area_mm2: np.ndarray
    model5_mm: np.ndarray
    vertex_confidence: np.ndarray
    triangulated_mask: np.ndarray
    reproj_err_px: np.ndarray
    epipolar_err_px: np.ndarray
    fit_rmse_mm: float
    mesh: HeadMesh


def _weighted_similarity(template: np.ndarray, points: np.ndarray, weights: np.ndarray):
    """Umeyama fit with a proper rotation and free positive metric scale."""
    w = weights / weights.sum()
    center0, center1 = w @ template, w @ points
    a, b = template - center0, points - center1
    u, singular, vt = np.linalg.svd((a * w[:, None]).T @ b)
    if singular[1] <= 1e-9:
        raise ValueError("3D observations are too degenerate for a head pose")
    sign = np.ones(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign[-1] = -1
    R = (vt.T * sign) @ u.T
    scale = float(singular @ sign / np.sum(w * np.sum(a * a, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Could not recover a positive head scale")
    return R, center1 - scale * (R @ center0), scale


@lru_cache(maxsize=1)
def _shape_regularizer():
    a, b = TESSELATION_UNDIRECTED.astype(int).T
    adj = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(468, 468)).tocsr()
    I = eye(468, format="csr")
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    laplacian = I - diags(1 / np.maximum(degrees, 1)) @ adj
    return 0.45 * (laplacian.T @ laplacian) + 0.08 * I


def _face_mesh_with_cap(canonical: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extend the exact MediaPipe oval with a scaled posterior head prior."""
    import trimesh

    front, triangles = trimesh.remesh.subdivide(canonical.astype(np.float64), CANONICAL_TRIANGLES.astype(np.int32))
    edges = trimesh.geometry.faces_to_edges(triangles)
    boundary = edges[trimesh.grouping.group_rows(np.sort(edges, axis=1), require_count=1)]
    successor = dict(boundary)
    oval = [int(FACE_OVAL_RING[0])]
    for _ in range(len(boundary) - 1):
        oval.append(successor[oval[-1]])

    width = len(oval)
    outline = front[oval]
    center = (outline.max(axis=0) + outline.min(axis=0)) * 0.5
    apex = center - np.array([0.0, 0.0, 0.77 * np.ptp(outline[:, 0])])
    vertices, faces = [front], [triangles]
    previous = np.array(oval)
    # Sew nested rings to the subdivided face boundary in the opposite winding.
    for level, angle in enumerate(np.linspace(0, np.pi / 2, 8)[1:-1]):
        ring = center + (outline - center) * np.cos(angle)
        ring[:, 2] = outline[:, 2] + (apex[2] - outline[:, 2]) * np.sin(angle)
        current = len(front) + level * width + np.arange(width)
        end = np.roll(previous, -1)
        faces.extend((np.column_stack((end, previous, current)), np.column_stack((end, current, np.roll(current, -1)))))
        vertices.append(ring)
        previous = current

    apex_idx = len(front) + (len(vertices) - 1) * width
    faces.append(np.column_stack((np.roll(previous, -1), previous, np.full(width, apex_idx))))
    vertices.append(apex[None, :])
    # Trimesh's PLY writer stores float32 coordinates. Check dense adjustments at that precision.
    return np.vstack(vertices).astype(np.float32), np.vstack(faces)


def _stereo_surface(pair: StereoFramePair, rectification: dict, points_cam0: np.ndarray) -> np.ndarray:
    """Return left/right-consistent SGBM points inside the projected face hull."""
    P1, P2 = rectification["P1"], rectification["P2"]
    if abs(P2[0, 3]) <= abs(P2[1, 3]):
        return np.empty((0, 3))  # SGBM searches along rows.
    width, height = rectification["virtual_size"]
    rotation = rectification["R1"]
    points_rect = points_cam0 @ rotation.T
    points_rect = points_rect[points_rect[:, 2] > 0]
    if len(points_rect) < 3:
        return np.empty((0, 3))
    projected = points_rect @ P1[:, :3].T
    region = projected[:, :2] / projected[:, 2:]
    disparity_guess = (P1[0, 2] - P2[0, 2]) - P2[0, 3] / points_rect[:, 2]
    margin = max(8, width // 80)
    minimum = int(np.floor(disparity_guess.min())) - margin
    maximum = int(np.ceil(disparity_guess.max())) + margin
    span = max(16, (maximum - minimum + 15) // 16 * 16)
    if max(abs(minimum), abs(minimum + span)) >= width - 8 or span > width // 2:
        return np.empty((0, 3))

    images = []
    for i, frame in enumerate((pair.cam0, pair.cam1)):
        gray = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2GRAY)
        images.append(cv2.remap(gray, rectification[f"map{i}_x"], rectification[f"map{i}_y"], cv2.INTER_LINEAR))

    def disparity(left, right, start):
        matcher = cv2.StereoSGBM_create(
            minDisparity=start, numDisparities=span, blockSize=5, P1=200, P2=800,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=75, speckleRange=2,
        )
        return matcher.compute(left, right).astype(np.float32) / 16

    d0 = disparity(*images, minimum)
    d1 = disparity(*reversed(images), -minimum - span + 1)
    mask = np.zeros((height, width), np.uint8)
    hull = cv2.convexHull(np.rint(region).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    y, x = np.nonzero((mask != 0) & (d0 >= minimum))
    vx = np.rint(x - d0[y, x]).astype(int)
    in_image = (vx >= 0) & (vx < width)
    x, y, vx = x[in_image], y[in_image], vx[in_image]
    consistent = (d1[y, vx] >= -minimum - span + 1) & (np.abs(d0[y, x] + d1[y, vx]) <= 1.0)
    y, x = y[consistent], x[consistent]
    xyzd = np.column_stack((x, y, d0[y, x], np.ones(len(x)))) @ rectification["Q"].T
    valid = np.isfinite(xyzd).all(axis=1) & (xyzd[:, 3] > 0)
    return (xyzd[valid, :3] / xyzd[valid, 3:]) @ rotation


def _mesh(canonical, pose, stereo_pair, rectification, points_cam0) -> HeadMesh:
    vertices, faces = _face_mesh_with_cap(canonical)
    if stereo_pair is None:
        return HeadMesh(vertices, faces, 0, 0)
    surface = _stereo_surface(stereo_pair, rectification, points_cam0)
    if len(surface) < 32:
        return HeadMesh(vertices, faces, len(surface), 0)

    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((surface - pose.t_mm) @ pose.R))
    cloud = cloud.voxel_down_sample(voxel_size=1.0)
    local = np.asarray(cloud.points)
    adjustable = vertices[468:]
    distances, nearest = cKDTree(local).query(adjustable, k=3)
    supported = distances[:, -1] < 4.0
    if not supported.any():
        return HeadMesh(vertices, faces, len(surface), 0)
    targets = local[nearest[supported]].mean(axis=1)
    blend = (1.0 - distances[supported, -1] / 4.0) * 0.5
    reference = adjustable[supported].copy()
    displacement = (targets - reference) * blend[:, None]
    for strength in (1.0, 0.5, 0.25):
        adjustable[supported] = reference + strength * displacement
        candidate = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
        if not candidate.is_self_intersecting():
            return HeadMesh(vertices, faces, len(surface), int(supported.sum()))
    adjustable[supported] = reference
    return HeadMesh(vertices, faces, len(surface), 0)


def fit_head_model(
    triangulated: TriangulatedFace, *, stereo_pair: StereoFramePair | None = None,
    rectification: dict | None = None, calibration: StereoCalibration | None = None,
) -> HeadModelResult:
    """Fit pose, recover metric shape, and complete unobserved vertices using the mesh prior."""
    if (stereo_pair is None) != (rectification is None):
        raise ValueError("Dense stereo needs both a frame pair and its virtual rectification")
    if stereo_pair is not None and calibration is not None:
        calibration.validate_pair(stereo_pair)
    xyz = np.asarray(triangulated.points_cam0_mm, np.float64)
    mask = np.asarray(triangulated.valid_mask, dtype=bool)
    confidence = np.asarray(triangulated.confidence, np.float64)
    if xyz.shape != (468, 3) or mask.shape != (468,) or confidence.shape != (468,):
        raise ValueError("Head fitting requires 468 triangulated landmarks")
    mask = mask & np.isfinite(xyz).all(axis=1) & np.isfinite(confidence) & (confidence > 0) & (xyz[:, 2] > 50)
    if mask.sum() < 12:
        raise ValueError(f"Need at least 12 reliable 3D landmarks, found {mask.sum()}")
    prior = CANONICAL_MM_GENERIC.astype(np.float64)
    target, base = xyz[mask], prior[mask]
    weights = np.clip(confidence[mask], 0.0, 1.0)
    robust = weights
    for _ in range(5):
        R, t, scale = _weighted_similarity(base, target, robust)
        errors = np.linalg.norm((base * scale) @ R.T + t - target, axis=1)
        cutoff = max(3.0, float(np.median(errors) * 2.0))
        robust = weights * np.minimum(1.0, cutoff / np.maximum(errors, 1e-12))

    local_offset = (target - t) @ R - base * scale
    # Very large disagreement signals an incorrect correspondence rather than a new face shape.
    shape_weight = robust / (1 + (errors / max(6.0, 0.12 * 86.6 * scale)) ** 2)
    displacement = np.zeros_like(prior)
    displacement[mask] = local_offset * shape_weight[:, None]
    data_weights = np.zeros(468)
    data_weights[mask] = shape_weight
    correction = spsolve((diags(data_weights) + _shape_regularizer()).tocsc(), displacement)
    head = prior * scale + correction
    t = t + R @ head[NOSE_TIP_IDX]
    canonical = (head - head[NOSE_TIP_IDX]).astype(np.float32)
    frame_check = validate_canonical_frame(canonical)
    if not frame_check["ok"]:
        raise ValueError(f"Recovered head violates canonical axes: {', '.join(frame_check['errors'])}")
    vertices = canonical @ R.T + t
    if np.min(vertices[:, 2]) <= 50:
        raise ValueError("Recovered head lies outside the valid camera depth range")
    angles = compute_face_angles(R, t)
    pose = HeadPose(R, t, angles.pop("euler_deg"), angles)
    normals, area = compute_normals_and_areas(canonical)
    fit_rmse = float(np.sqrt(np.mean(np.sum((vertices[mask] - target) ** 2, axis=1))))
    mesh = _mesh(canonical, pose, stereo_pair, rectification, vertices[mask])
    return HeadModelResult(
        canonical, vertices, pose, normals, area, compute_model5(canonical),
        np.where(mask, np.clip(confidence, 0, 1), 0).astype(np.float32), mask,
        np.asarray(triangulated.reproj_err_px, np.float32), np.asarray(triangulated.epipolar_err_px, np.float32),
        fit_rmse, mesh,
    )
