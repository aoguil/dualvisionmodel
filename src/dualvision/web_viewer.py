"""Offline interactive HTML5 + WebGL 3D web viewer for scanned head/neck models."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Sequence
import webbrowser

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .flame_head import (
    EDGE_ANCHOR_NAMES,
    REGION_NAMES,
    PersonalizedHeadProfile,
    compute_vertex_normals,
    evaluate_profile,
    load_head_basis,
    load_head_profile_bin,
    load_head_profile_npz,
)

if TYPE_CHECKING:
    from .calibration import StereoCalibration
    from .capture import StereoFramePair

VIEWER_HTML_NAME = "head_viewer.html"

REGION_DISPLAY: dict[int, tuple[str, str, list[float]]] = {
    0: ("face_front", "面部正面", [0.91, 0.72, 0.62]),
    1: ("forehead", "额头", [0.95, 0.80, 0.45]),
    2: ("cheek_left", "左脸颊", [0.45, 0.78, 0.65]),
    3: ("cheek_right", "右脸颊", [0.36, 0.68, 0.85]),
    4: ("jaw_chin", "下颌 / 下巴", [0.92, 0.56, 0.42]),
    5: ("ear_left", "左耳", [0.78, 0.52, 0.88]),
    6: ("ear_right", "右耳", [0.60, 0.58, 0.94]),
    7: ("cranium_back", "后脑 / 颅顶", [0.56, 0.64, 0.74]),
    8: ("neck", "颈部", [0.38, 0.82, 0.82]),
    9: ("eye_keepout_left", "左眼安全区", [0.96, 0.28, 0.36]),
    10: ("eye_keepout_right", "右眼安全区", [0.96, 0.44, 0.24]),
}

ANCHOR_LABELS_ZH: dict[str, str] = {
    "nose_tip": "鼻尖",
    "left_eye_outer": "左外眼角",
    "right_eye_outer": "右外眼角",
    "left_eye_inner": "左内眼角",
    "right_eye_inner": "右内眼角",
    "chin_menton": "下巴颏点",
    "mouth_left": "左嘴角",
    "mouth_right": "右嘴角",
    "left_gonion": "左下颌角",
    "right_gonion": "右下颌角",
    "left_ear_helix": "左耳廓",
    "right_ear_helix": "右耳廓",
    "left_ear_tragus": "左耳屏",
    "right_ear_tragus": "右耳屏",
    "forehead_center": "额头中心",
    "crown": "头顶",
    "occiput": "后枕部",
    "neck_front": "颈前部",
    "neck_left": "左颈侧",
    "neck_right": "右颈侧",
    "neck_back": "后颈部",
    "mouth_poi": "嘴部瞄准点",
    "cheek_left": "左颧骨",
    "cheek_right": "右颧骨",
}

_FACE468_ANCHOR_MAP: tuple[tuple[str, int], ...] = (
    ("nose_tip", 1),
    ("right_eye_outer", 33),
    ("left_eye_outer", 263),
    ("right_eye_inner", 133),
    ("left_eye_inner", 362),
    ("chin_menton", 152),
    ("forehead_center", 10),
    ("mouth_poi", 13),
    ("cheek_right", 234),
    ("cheek_left", 454),
)


@dataclass
class _LoadedMeshSource:
    mode: str
    vertices_mm: np.ndarray
    faces: np.ndarray
    region_labels: np.ndarray | None
    vertex_colors: np.ndarray | None
    landmarks_468: np.ndarray | None
    anchors: list[dict[str, Any]]
    eye_spheres_mm: list[list[float]]
    meta: dict[str, Any]
    anthropometrics_mm: dict[str, Any]
    metrics: dict[str, Any]


def _project_and_sample_rgb_view(
    v_cam: np.ndarray,
    n_cam: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray,
    image_bgr: np.ndarray,
    cam_weight: float,
    color_sum: np.ndarray,
    weight_sum: np.ndarray,
) -> None:
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.size == 0:
        return
    if float(np.std(image_bgr)) <= 5.0:
        return
    h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    v_cam64 = np.asarray(v_cam, dtype=np.float64)
    n_cam64 = np.asarray(n_cam, dtype=np.float64)
    z = v_cam64[:, 2]
    v_norm = np.linalg.norm(v_cam64, axis=1)
    safe_dist = np.maximum(v_norm, 1e-6)
    view_dir = -v_cam64 / safe_dist[:, None]
    cos_theta = np.sum(n_cam64 * view_dir, axis=1)
    front_mask = (z > 50.0) & (cos_theta > 0.18)
    idx_front = np.flatnonzero(front_mask)
    if len(idx_front) == 0:
        return

    uv, _ = cv2.projectPoints(
        v_cam64[idx_front],
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(dist_coeffs, dtype=np.float64),
    )
    uv = uv.reshape(-1, 2)
    u = uv[:, 0]
    v = uv[:, 1]
    in_bounds = (
        np.isfinite(u)
        & np.isfinite(v)
        & (u >= 1.0)
        & (u <= float(w - 2))
        & (v >= 1.0)
        & (v <= float(h - 2))
    )
    idx_in = idx_front[in_bounds]
    if len(idx_in) == 0:
        return
    u_in = u[in_bounds]
    v_in = v[in_bounds]
    z_in = z[idx_in]

    # Coarse Z-buffer occlusion test prevents back surfaces from sampling front pixels
    cell = max(4, w // 320)
    gx = np.clip((u_in // cell).astype(np.int32), 0, max(1, (w // cell) + 1))
    gy = np.clip((v_in // cell).astype(np.int32), 0, max(1, (h // cell) + 1))
    grid_w = int(w // cell) + 2
    cell_key = gy * grid_w + gx
    min_z_per_cell: dict[int, float] = {}
    for ck, zv in zip(cell_key.tolist(), z_in.tolist()):
        prev = min_z_per_cell.get(ck)
        if prev is None or zv < prev:
            min_z_per_cell[ck] = zv
    min_z_arr = np.fromiter((min_z_per_cell[ck] for ck in cell_key.tolist()), dtype=np.float64, count=len(idx_in))
    vis_mask = z_in <= (min_z_arr + 18.0)
    idx_vis = idx_in[vis_mask]
    if len(idx_vis) == 0:
        return

    u_v = u_in[vis_mask]
    v_v = v_in[vis_mask]
    x0 = np.floor(u_v).astype(np.int32)
    y0 = np.floor(v_v).astype(np.int32)
    fx = (u_v - x0)[:, None]
    fy = (v_v - y0)[:, None]

    c00 = image_bgr[y0, x0].astype(np.float64)
    c10 = image_bgr[y0, x0 + 1].astype(np.float64)
    c01 = image_bgr[y0 + 1, x0].astype(np.float64)
    c11 = image_bgr[y0 + 1, x0 + 1].astype(np.float64)
    bgr_sampled = (
        c00 * (1.0 - fx) * (1.0 - fy)
        + c10 * fx * (1.0 - fy)
        + c01 * (1.0 - fx) * fy
        + c11 * fx * fy
    )
    rgb_sampled = bgr_sampled[:, ::-1]
    weights = float(cam_weight) * (cos_theta[idx_vis] ** 3)
    color_sum[idx_vis] += rgb_sampled * weights[:, None]
    weight_sum[idx_vis] += weights


def _finalize_baked_colors(
    vertices_mm: np.ndarray,
    color_sum: np.ndarray,
    weight_sum: np.ndarray,
) -> np.ndarray | None:
    seen = weight_sum > 1e-4
    seen_count = int(seen.sum())
    if seen_count < 16:
        return None
    n_verts = int(len(vertices_mm))
    rgb = np.empty((n_verts, 3), dtype=np.float64)
    rgb[seen] = color_sum[seen] / weight_sum[seen, None]

    if seen_count < n_verts:
        k = min(8, seen_count)
        tree = cKDTree(np.asarray(vertices_mm[seen], dtype=np.float64))
        dists, nn = tree.query(np.asarray(vertices_mm[~seen], dtype=np.float64), k=k)
        if k == 1:
            dists = dists[:, None]
            nn = nn[:, None]
        inv_w = 1.0 / np.maximum(dists, 1.0)
        inv_w /= np.sum(inv_w, axis=1, keepdims=True)
        seen_rgb = rgb[seen]
        nn_rgb = np.sum(seen_rgb[nn] * inv_w[:, :, None], axis=1)
        neutral_skin = np.array([175.0, 145.0, 130.0], dtype=np.float64)
        rgb[~seen] = 0.78 * nn_rgb + 0.22 * neutral_skin

    return np.clip(np.round(rgb), 0.0, 255.0).astype(np.uint8)


def bake_multiview_vertex_colors(
    profile: PersonalizedHeadProfile,
    view_poses: Sequence[tuple[np.ndarray, np.ndarray]],
    view_neck_rotvecs: Sequence[np.ndarray],
    pairs: Sequence[StereoFramePair],
    calibration: StereoCalibration,
) -> np.ndarray | None:
    """Project real cam0+cam1 multi-view photos onto PersonalizedHeadProfile vertices as uint8 RGB."""
    n_verts = int(profile.num_vertices)
    color_sum = np.zeros((n_verts, 3), dtype=np.float64)
    weight_sum = np.zeros(n_verts, dtype=np.float64)
    R_01 = np.asarray(calibration.R, dtype=np.float64)
    T_01 = np.asarray(calibration.T_mm, dtype=np.float64).reshape(1, 3)

    for (R_k, t_k), neck_k, pair in zip(view_poses, view_neck_rotvecs, pairs):
        if pair.source_mode == "synthetic":
            continue
        img0 = pair.cam0.image_bgr
        img1 = pair.cam1.image_bgr
        has0 = img0 is not None and img0.ndim == 3 and img0.size > 0 and float(np.std(img0)) > 5.0
        has1 = img1 is not None and img1.ndim == 3 and img1.size > 0 and float(np.std(img1)) > 5.0
        if not (has0 or has1):
            continue
        ev = evaluate_profile(profile, R=R_k, t_mm=t_k, neck_rotvec=neck_k)
        v_cam0 = ev.vertices_cam_mm.astype(np.float64)
        n_cam0 = compute_vertex_normals(v_cam0, profile.faces).astype(np.float64)
        if has0:
            _project_and_sample_rgb_view(
                v_cam0, n_cam0, calibration.cam0.K, calibration.cam0.dist_coeffs, img0, 1.0, color_sum, weight_sum
            )
        if has1:
            v_cam1 = v_cam0 @ R_01.T + T_01
            n_cam1 = n_cam0 @ R_01.T
            _project_and_sample_rgb_view(
                v_cam1, n_cam1, calibration.cam1.K, calibration.cam1.dist_coeffs, img1, 0.72, color_sum, weight_sum
            )
    return _finalize_baked_colors(profile.v_personalized_mm, color_sum, weight_sum)


def bake_single_view_vertex_colors(
    vertices_canonical_mm: np.ndarray,
    faces: np.ndarray,
    R: np.ndarray,
    t_mm: np.ndarray,
    pair: StereoFramePair,
    calibration: StereoCalibration,
) -> np.ndarray | None:
    """Project a single synchronized cam0+cam1 photo pair onto head mesh vertices as uint8 RGB."""
    if pair.source_mode == "synthetic":
        return None
    img0 = pair.cam0.image_bgr
    img1 = pair.cam1.image_bgr
    has0 = img0 is not None and img0.ndim == 3 and img0.size > 0 and float(np.std(img0)) > 5.0
    has1 = img1 is not None and img1.ndim == 3 and img1.size > 0 and float(np.std(img1)) > 5.0
    if not (has0 or has1):
        return None
    verts = np.asarray(vertices_canonical_mm, dtype=np.float64)
    n_verts = int(len(verts))
    color_sum = np.zeros((n_verts, 3), dtype=np.float64)
    weight_sum = np.zeros(n_verts, dtype=np.float64)

    R_pose = np.asarray(R, dtype=np.float64)
    t_pose = np.asarray(t_mm, dtype=np.float64).reshape(1, 3)
    v_cam0 = verts @ R_pose.T + t_pose
    n_cam0 = compute_vertex_normals(v_cam0, faces).astype(np.float64)

    if has0:
        _project_and_sample_rgb_view(
            v_cam0, n_cam0, calibration.cam0.K, calibration.cam0.dist_coeffs, img0, 1.0, color_sum, weight_sum
        )
    if has1:
        R_01 = np.asarray(calibration.R, dtype=np.float64)
        T_01 = np.asarray(calibration.T_mm, dtype=np.float64).reshape(1, 3)
        v_cam1 = v_cam0 @ R_01.T + T_01
        n_cam1 = n_cam0 @ R_01.T
        _project_and_sample_rgb_view(
            v_cam1, n_cam1, calibration.cam1.K, calibration.cam1.dist_coeffs, img1, 0.72, color_sum, weight_sum
        )
    return _finalize_baked_colors(verts, color_sum, weight_sum)


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_ply_mesh(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load_mesh(ply_path, process=False)
    if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        raise ValueError(f"Expected triangle mesh in {ply_path}")
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError(f"Invalid vertex array in {ply_path}: {verts.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"Invalid triangle faces in {ply_path}: {faces.shape}")
    return verts, faces


def _resolve_bin_faces(bin_path: Path, num_vertices: int) -> np.ndarray:
    directory = bin_path.parent
    head_neck_ply = directory / "head_neck_mesh.ply"
    if head_neck_ply.is_file():
        ply_verts, ply_faces = _load_ply_mesh(head_neck_ply)
        if len(ply_verts) == num_vertices:
            return ply_faces
    npz_path = directory / "head_neck_profile.npz"
    if npz_path.is_file():
        profile = load_head_profile_npz(npz_path)
        if profile.num_vertices == num_vertices:
            return np.asarray(profile.faces, dtype=np.int64)
    basis = load_head_basis()
    if basis.num_vertices == num_vertices:
        return np.asarray(basis.faces, dtype=np.int64)
    raise ValueError(
        f"Cannot resolve triangle faces for {bin_path} (num_vertices={num_vertices}); "
        "provide matching head_neck_mesh.ply or head_neck_profile.npz"
    )


def _format_profile_anchors(vertices_mm: np.ndarray, anchor_map: dict[str, int]) -> list[dict[str, Any]]:
    anchors: list[dict[str, Any]] = []
    n_verts = len(vertices_mm)
    for name in EDGE_ANCHOR_NAMES:
        idx = anchor_map.get(name)
        if idx is None or not (0 <= int(idx) < n_verts):
            continue
        xyz = vertices_mm[int(idx)]
        anchors.append(
            {
                "name": name,
                "label": ANCHOR_LABELS_ZH.get(name, name),
                "vertex_idx": int(idx),
                "xyz_mm": [round(float(xyz[0]), 2), round(float(xyz[1]), 2), round(float(xyz[2]), 2)],
            }
        )
    for name, idx in anchor_map.items():
        if name in EDGE_ANCHOR_NAMES or not (0 <= int(idx) < n_verts):
            continue
        xyz = vertices_mm[int(idx)]
        anchors.append(
            {
                "name": name,
                "label": ANCHOR_LABELS_ZH.get(name, name),
                "vertex_idx": int(idx),
                "xyz_mm": [round(float(xyz[0]), 2), round(float(xyz[1]), 2), round(float(xyz[2]), 2)],
            }
        )
    return anchors


def _anchors_from_468(landmarks_468: np.ndarray | None) -> list[dict[str, Any]]:
    if landmarks_468 is None or landmarks_468.shape != (468, 3):
        return []
    anchors: list[dict[str, Any]] = []
    for name, idx in _FACE468_ANCHOR_MAP:
        xyz = landmarks_468[idx]
        if not np.isfinite(xyz).all():
            continue
        anchors.append(
            {
                "name": name,
                "label": ANCHOR_LABELS_ZH.get(name, name),
                "vertex_idx": int(idx),
                "xyz_mm": [round(float(xyz[0]), 2), round(float(xyz[1]), 2), round(float(xyz[2]), 2)],
            }
        )
    return anchors


def _load_optional_vertex_colors(path: Path, expected_vertices: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    arr = np.load(path, allow_pickle=False)
    if arr.shape != (expected_vertices, 3):
        return None
    return np.asarray(arr, dtype=np.uint8)


def _load_head_neck_dir(directory: Path) -> _LoadedMeshSource:
    report = _read_json_if_exists(directory / "head_neck_report.json")
    npz_path = directory / "head_neck_profile.npz"
    bin_path = directory / "head_neck_profile.bin"
    ply_path = directory / "head_neck_mesh.ply"

    if npz_path.is_file():
        profile = load_head_profile_npz(npz_path)
        verts = np.asarray(profile.v_personalized_mm, dtype=np.float32)
        faces = np.asarray(profile.faces, dtype=np.int64)
        regions = np.asarray(profile.region_labels, dtype=np.uint8)
        anchors = _format_profile_anchors(verts, profile.profile_anchors)
        eye_spheres = np.asarray(profile.eye_keepout_spheres_mm, dtype=float).tolist()
        canon_468 = np.asarray(profile.canonical_mm_468, dtype=np.float32)
        meta = {
            "subject_id": report.get("subject_id", profile.subject_id),
            "source_mode": report.get("source_mode", "bundle"),
            "basis_name": report.get("basis_name", profile.name),
            "topology": report.get("topology", profile.topology),
            "num_views_used": report.get("num_views_used"),
            "created_utc": report.get("created_utc"),
        }
    elif bin_path.is_file():
        data = load_head_profile_bin(bin_path)
        verts = np.asarray(data["v_personalized_mm"], dtype=np.float32)
        faces = _resolve_bin_faces(bin_path, len(verts))
        regions = np.asarray(data["region_labels"], dtype=np.uint8)
        anchors = _format_profile_anchors(verts, data["profile_anchors"])
        eye_spheres = np.asarray(data["eye_keepout_spheres_mm"], dtype=float).tolist()
        canon_468 = np.asarray(data["canonical_mm_468"], dtype=np.float32)
        meta = {
            "subject_id": report.get("subject_id", data["subject_id"]),
            "source_mode": report.get("source_mode", "dvhp_bin"),
            "basis_name": report.get("basis_name", "dvhp_v1"),
            "topology": report.get("topology", "head_neck"),
            "num_views_used": report.get("num_views_used"),
            "created_utc": report.get("created_utc"),
        }
    else:
        verts, faces = _load_ply_mesh(ply_path)
        regions = None
        anchors = []
        eye_spheres = report.get("eye_keepout_spheres_mm", [])
        canon_468 = None
        meta = {
            "subject_id": report.get("subject_id", directory.name),
            "source_mode": report.get("source_mode", "ply"),
            "basis_name": report.get("basis_name", "head_neck_mesh"),
            "topology": report.get("topology", "mesh"),
            "num_views_used": report.get("num_views_used"),
            "created_utc": report.get("created_utc"),
        }

    return _LoadedMeshSource(
        mode="head_neck",
        vertices_mm=verts,
        faces=faces,
        region_labels=regions,
        vertex_colors=_load_optional_vertex_colors(directory / "head_neck_vertex_colors.npy", len(verts)),
        landmarks_468=canon_468,
        anchors=anchors,
        eye_spheres_mm=eye_spheres,
        meta=meta,
        anthropometrics_mm=report.get("anthropometrics_full_head_mm", {}),
        metrics=report.get("fit_metrics", {}),
    )


def _load_face_dir(directory: Path) -> _LoadedMeshSource:
    verts, faces = _load_ply_mesh(directory / "head_mesh.ply")
    doc = _read_json_if_exists(directory / "head_model.json")
    npz_path = directory / "head_landmarks_468.npz"
    canon_468: np.ndarray | None = None
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as archive:
            if "canonical_mm" in archive:
                canon_468 = np.asarray(archive["canonical_mm"], dtype=np.float32)
    elif "head_model" in doc and "canonical_mm" in doc["head_model"]:
        canon_468 = np.asarray(doc["head_model"]["canonical_mm"], dtype=np.float32)

    raw_anthro = doc.get("anthropometrics_mm", {})
    anthro = {
        k: v for k, v in raw_anthro.items() if isinstance(v, (int, float))
    }
    meta = {
        "subject_id": doc.get("subject_id", directory.name),
        "source_mode": doc.get("source_mode", "face_bundle"),
        "basis_name": doc.get("head_model", {}).get("posterior_surface", "mediapipe_468"),
        "topology": doc.get("head_model", {}).get("topology", "mediapipe_468"),
        "num_views_used": doc.get("verification", {}).get("n_stereo_pairs_used"),
        "created_utc": doc.get("created_utc"),
    }
    return _LoadedMeshSource(
        mode="face_head",
        vertices_mm=verts,
        faces=faces,
        region_labels=None,
        vertex_colors=_load_optional_vertex_colors(directory / "head_vertex_colors.npy", len(verts)),
        landmarks_468=canon_468,
        anchors=_anchors_from_468(canon_468),
        eye_spheres_mm=[],
        meta=meta,
        anthropometrics_mm=anthro,
        metrics=doc.get("verification", {}),
    )


def _load_direct_file(file_path: Path) -> _LoadedMeshSource:
    suffix = file_path.suffix.lower()
    if suffix == ".npz":
        profile = load_head_profile_npz(file_path)
        verts = np.asarray(profile.v_personalized_mm, dtype=np.float32)
        return _LoadedMeshSource(
            mode="head_neck",
            vertices_mm=verts,
            faces=np.asarray(profile.faces, dtype=np.int64),
            region_labels=np.asarray(profile.region_labels, dtype=np.uint8),
            vertex_colors=_load_optional_vertex_colors(file_path.parent / "head_neck_vertex_colors.npy", len(verts)),
            landmarks_468=np.asarray(profile.canonical_mm_468, dtype=np.float32),
            anchors=_format_profile_anchors(verts, profile.profile_anchors),
            eye_spheres_mm=np.asarray(profile.eye_keepout_spheres_mm, dtype=float).tolist(),
            meta={
                "subject_id": profile.subject_id,
                "source_mode": "npz",
                "basis_name": profile.name,
                "topology": profile.topology,
                "num_views_used": None,
                "created_utc": None,
            },
            anthropometrics_mm={},
            metrics={},
        )
    if suffix == ".bin":
        data = load_head_profile_bin(file_path)
        verts = np.asarray(data["v_personalized_mm"], dtype=np.float32)
        return _LoadedMeshSource(
            mode="head_neck",
            vertices_mm=verts,
            faces=_resolve_bin_faces(file_path, len(verts)),
            region_labels=np.asarray(data["region_labels"], dtype=np.uint8),
            vertex_colors=_load_optional_vertex_colors(file_path.parent / "head_neck_vertex_colors.npy", len(verts)),
            landmarks_468=np.asarray(data["canonical_mm_468"], dtype=np.float32),
            anchors=_format_profile_anchors(verts, data["profile_anchors"]),
            eye_spheres_mm=np.asarray(data["eye_keepout_spheres_mm"], dtype=float).tolist(),
            meta={
                "subject_id": data["subject_id"],
                "source_mode": "dvhp_bin",
                "basis_name": "dvhp_v1",
                "topology": "head_neck",
                "num_views_used": None,
                "created_utc": None,
            },
            anthropometrics_mm={},
            metrics={},
        )
    if suffix == ".ply":
        verts, faces = _load_ply_mesh(file_path)
        return _LoadedMeshSource(
            mode="mesh",
            vertices_mm=verts,
            faces=faces,
            region_labels=None,
            vertex_colors=None,
            landmarks_468=None,
            anchors=[],
            eye_spheres_mm=[],
            meta={
                "subject_id": file_path.stem,
                "source_mode": "ply",
                "basis_name": file_path.name,
                "topology": "triangle_mesh",
                "num_views_used": None,
                "created_utc": None,
            },
            anthropometrics_mm={},
            metrics={},
        )
    raise ValueError(f"Unsupported 3D viewer input file: {file_path} (expected directory or .ply/.npz/.bin)")


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _build_scene_dict(src: _LoadedMeshSource) -> dict[str, Any]:
    verts = np.asarray(src.vertices_mm, dtype="<f4")
    faces_i64 = np.asarray(src.faces, dtype=np.int64)
    n_verts = int(verts.shape[0])
    n_faces = int(faces_i64.shape[0])

    if verts.ndim != 2 or verts.shape[1] != 3 or n_verts <= 0:
        raise ValueError(f"Invalid vertices shape: {verts.shape}")
    if not np.isfinite(verts).all():
        raise ValueError("Mesh contains NaN or Inf vertices")
    if faces_i64.ndim != 2 or faces_i64.shape[1] != 3 or n_faces <= 0:
        raise ValueError(f"Invalid faces shape: {faces_i64.shape}")
    if int(faces_i64.min()) < 0 or int(faces_i64.max()) >= n_verts:
        raise ValueError(f"Triangle index out of bounds [0, {n_verts})")

    index_bits = 16 if n_verts <= 65535 else 32
    faces_arr = faces_i64.astype("<u2" if index_bits == 16 else "<u4", copy=False)

    bbox_min = verts.min(axis=0).astype(float)
    bbox_max = verts.max(axis=0).astype(float)
    bbox_span = bbox_max - bbox_min
    center = 0.5 * (bbox_min + bbox_max)
    radius = float(np.linalg.norm(verts.astype(np.float64) - center, axis=1).max())
    radius = max(radius, 10.0)

    regions_b64: str | None = None
    region_entries: list[dict[str, Any]] = []
    if src.region_labels is not None:
        reg = np.asarray(src.region_labels, dtype="|u1").reshape(-1)
        if len(reg) != n_verts:
            raise ValueError(f"region_labels length {len(reg)} != vertex count {n_verts}")
        regions_b64 = base64.b64encode(reg.tobytes(order="C")).decode("ascii")
        unique_ids = set(int(x) for x in np.unique(reg).tolist())
        for rid in sorted(REGION_NAMES):
            if rid in unique_ids or rid in REGION_DISPLAY:
                key, zh_label, rgb = REGION_DISPLAY[rid]
                region_entries.append(
                    {
                        "id": rid,
                        "key": key,
                        "label": zh_label,
                        "color": rgb,
                        "count": int(np.sum(reg == rid)),
                    }
                )

    vertex_colors_b64: str | None = None
    if src.vertex_colors is not None:
        vc = np.asarray(src.vertex_colors, dtype="|u1").reshape(n_verts, 3)
        vertex_colors_b64 = base64.b64encode(vc.tobytes(order="C")).decode("ascii")

    landmarks_b64: str | None = None
    if src.landmarks_468 is not None:
        lm = np.asarray(src.landmarks_468, dtype="<f4").reshape(468, 3)
        if np.isfinite(lm).all():
            landmarks_b64 = base64.b64encode(lm.tobytes(order="C")).decode("ascii")

    return _sanitize_json_value(
        {
            "schema_version": "1.0.0",
            "mode": src.mode,
            "num_vertices": n_verts,
            "num_faces": n_faces,
            "index_bits": index_bits,
            "bbox_min_mm": [round(float(x), 2) for x in bbox_min],
            "bbox_max_mm": [round(float(x), 2) for x in bbox_max],
            "bbox_span_mm": [round(float(x), 2) for x in bbox_span],
            "center_mm": [round(float(x), 3) for x in center],
            "radius_mm": round(radius, 3),
            "vertices_b64": base64.b64encode(verts.tobytes(order="C")).decode("ascii"),
            "faces_b64": base64.b64encode(faces_arr.tobytes(order="C")).decode("ascii"),
            "region_labels_b64": regions_b64,
            "vertex_colors_b64": vertex_colors_b64,
            "landmarks_468_b64": landmarks_b64,
            "regions": region_entries,
            "anchors": src.anchors,
            "eye_spheres_mm": src.eye_spheres_mm,
            "meta": src.meta,
            "anthropometrics_mm": src.anthropometrics_mm,
            "metrics": src.metrics,
        }
    )


def load_viewer_scene(source_path: str | Path) -> dict[str, Any]:
    """Load a reconstructed head/face bundle or mesh file into a viewer scene dictionary."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"3D viewer input does not exist: {path}")

    if path.is_dir():
        has_head_neck = any(
            (path / name).is_file()
            for name in ("head_neck_profile.npz", "head_neck_profile.bin", "head_neck_mesh.ply")
        )
        if has_head_neck:
            src = _load_head_neck_dir(path)
        elif (path / "head_mesh.ply").is_file():
            src = _load_face_dir(path)
        else:
            raise ValueError(
                f"No reconstructed 3D mesh found in {path} "
                "(expected head_neck_profile.npz, head_neck_mesh.ply, or head_mesh.ply)"
            )
    else:
        src = _load_direct_file(path)
    return _build_scene_dict(src)


@lru_cache(maxsize=1)
def _html_template() -> str:
    return _VIEWER_HTML_TEMPLATE


def render_viewer_html(scene: dict[str, Any]) -> str:
    """Render a completely offline, self-contained HTML5 + WebGL1 3D head viewer."""
    payload = json.dumps(scene, ensure_ascii=False, allow_nan=False)
    safe_json = payload.replace("</", "<\\/").replace("<!--", "<\\!--")
    subject_id = str(scene.get("meta", {}).get("subject_id") or "subject")
    safe_title = f"DualVision 3D 头部模型查看器 - {subject_id}"
    return (
        _html_template()
        .replace("__PAGE_TITLE__", safe_title.replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__SCENE_JSON__", safe_json)
    )


def export_web_viewer(
    source_path: str | Path,
    output_html: str | Path | None = None,
) -> Path:
    """Export an offline self-contained head_viewer.html for a scan bundle or mesh file."""
    src = Path(source_path)
    dest = (
        Path(output_html)
        if output_html is not None
        else (src / VIEWER_HTML_NAME if src.is_dir() else src.with_suffix(".html"))
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    scene = load_viewer_scene(src)
    html_text = render_viewer_html(scene)
    with TemporaryDirectory(prefix=".dv-viewer-", dir=dest.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / dest.name
        tmp_path.write_text(html_text, encoding="utf-8")
        tmp_path.replace(dest)
    return dest


def create_viewer_server(
    source_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    html_path: Path | None = None,
    port_fallback: bool = True,
) -> tuple[ThreadingHTTPServer, str, Path]:
    """Create a local ThreadingHTTPServer serving the 3D web viewer and metadata API."""
    src = Path(source_path)
    resolved_html = export_web_viewer(src, html_path)
    html_bytes = resolved_html.read_bytes()
    scene = load_viewer_scene(src)
    meta_scene = {
        k: v
        for k, v in scene.items()
        if k not in ("vertices_b64", "faces_b64", "region_labels_b64", "landmarks_468_b64")
    }
    meta_bytes = (json.dumps(meta_scene, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    class _ViewerRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            if route in ("/", f"/{VIEWER_HTML_NAME}", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if route == "/api/scene.json":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(meta_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(meta_bytes)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    try:
        server = ThreadingHTTPServer((host, int(port)), _ViewerRequestHandler)
    except OSError:
        if not port_fallback or int(port) == 0:
            raise
        server = ThreadingHTTPServer((host, 0), _ViewerRequestHandler)

    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    return server, url, resolved_html


def serve_web_viewer(
    source_path: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    html_path: Path | None = None,
) -> None:
    """Export the HTML viewer, start a local HTTP server, and optionally open a browser."""
    server, url, resolved_html = create_viewer_server(
        source_path, host=host, port=port, html_path=html_path
    )
    print(f"DualVision 3D Web Viewer: {url}")
    print(f"Offline HTML artifact:    {resolved_html}")
    print("按 Ctrl+C 停止本地预览服务器。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


_VIEWER_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg0: #0b111b;
    --bg1: #111a28;
    --panel: rgba(15, 23, 36, 0.88);
    --border: rgba(148, 163, 184, 0.18);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent2: #22d3ee;
    --danger: #f87171;
    --ok: #34d399;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: radial-gradient(circle at 38% 28%, #1a2840 0%, var(--bg1) 48%, var(--bg0) 100%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif;
    user-select: none;
  }
  #app {
    position: relative;
    width: 100%;
    height: 100%;
    display: flex;
  }
  #stage-wrap {
    position: relative;
    flex: 1 1 auto;
    height: 100%;
    overflow: hidden;
  }
  #gl-canvas, #hud-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }
  #hud-canvas {
    pointer-events: none;
  }
  .topbar {
    position: absolute;
    top: 14px;
    left: 14px;
    right: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    pointer-events: none;
    z-index: 10;
  }
  .pill-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    background: var(--panel);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 6px 10px;
    pointer-events: auto;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  }
  .brand {
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.3px;
    color: #f8fafc;
    margin-right: 6px;
  }
  .badge {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.32);
  }
  button.btn {
    appearance: none;
    border: 1px solid var(--border);
    background: rgba(30, 41, 59, 0.72);
    color: var(--text);
    font-size: 12px;
    padding: 5px 10px;
    border-radius: 8px;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
  }
  button.btn:hover {
    background: rgba(51, 65, 85, 0.9);
    border-color: rgba(148, 163, 184, 0.4);
  }
  button.btn:active {
    transform: translateY(1px);
  }
  button.btn.active {
    background: rgba(56, 189, 248, 0.22);
    border-color: var(--accent);
    color: #f0f9ff;
  }
  button.btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
  .bottombar {
    position: absolute;
    left: 14px;
    bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    pointer-events: none;
    z-index: 10;
  }
  .hint-pill {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 11px;
    color: var(--muted);
    pointer-events: auto;
  }
  #sidebar {
    width: 332px;
    max-width: 88vw;
    height: 100%;
    background: var(--panel);
    backdrop-filter: blur(14px);
    border-left: 1px solid var(--border);
    padding: 16px;
    overflow-y: auto;
    z-index: 20;
    transition: margin-right 0.2s ease, opacity 0.2s ease;
    font-size: 12px;
    line-height: 1.5;
  }
  #sidebar.collapsed {
    margin-right: -332px;
    opacity: 0;
    pointer-events: none;
  }
  .sec-title {
    margin: 14px 0 8px;
    padding-bottom: 4px;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-weight: 700;
    color: var(--accent2);
    letter-spacing: 0.4px;
  }
  .sec-title:first-child { margin-top: 0; }
  .kv-grid {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 4px 10px;
  }
  .kv-k { color: var(--muted); }
  .kv-v { color: #f8fafc; font-variant-numeric: tabular-nums; text-align: right; }
  .legend-list {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 8px;
  }
  .legend-item {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--text);
  }
  .swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    flex-shrink: 0;
    border: 1px solid rgba(255,255,255,0.25);
  }
  #tooltip {
    position: absolute;
    display: none;
    pointer-events: none;
    z-index: 30;
    background: rgba(15, 23, 42, 0.94);
    border: 1px solid rgba(56, 189, 248, 0.55);
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 11px;
    color: #f8fafc;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45);
    white-space: nowrap;
  }
  #webgl-error {
    display: none;
    position: absolute;
    inset: 0;
    align-items: center;
    justify-content: center;
    background: rgba(11, 17, 27, 0.96);
    z-index: 50;
    padding: 24px;
    text-align: center;
  }
</style>
</head>
<body>
<div id="app">
  <div id="stage-wrap">
    <canvas id="gl-canvas"></canvas>
    <canvas id="hud-canvas"></canvas>

    <div class="topbar">
      <div class="pill-group">
        <span class="brand">DualVision 3D</span>
        <span id="badge-subject" class="badge">加载中...</span>
        <span id="badge-mesh" class="badge">-</span>
      </div>
      <div class="pill-group">
        <button class="btn" id="btn-preset-front">正面 0°</button>
        <button class="btn" id="btn-preset-right">右侧 -90°</button>
        <button class="btn" id="btn-preset-left">左侧 +90°</button>
        <button class="btn" id="btn-preset-back">背面 180°</button>
        <button class="btn" id="btn-preset-neck">颈部仰视</button>
        <button class="btn" id="btn-preset-top">俯视</button>
      </div>
      <div class="pill-group">
        <button class="btn" id="btn-mode-photo">真人贴图</button>
        <button class="btn" id="btn-mode-sculpt">肤质光影</button>
        <button class="btn" id="btn-mode-regions">解剖分区</button>
        <button class="btn" id="btn-mode-normals">法线贴图</button>
        <button class="btn" id="btn-toggle-wire">网格线</button>
        <button class="btn" id="btn-toggle-anchors">关键锚点</button>
        <button class="btn" id="btn-toggle-eyes">眼球安全区</button>
        <button class="btn" id="btn-toggle-lm468">468点云</button>
        <button class="btn" id="btn-toggle-grid">坐标网格</button>
        <button class="btn" id="btn-toggle-spin">自动旋转</button>
        <button class="btn" id="btn-snapshot">导出PNG</button>
        <button class="btn active" id="btn-toggle-panel">参数面板</button>
      </div>
    </div>

    <div class="bottombar">
      <div class="hint-pill">
        鼠标左键：360° 旋转 · 右键 / Shift+左键：平移 · 滚轮 / 双指：缩放 · 双击：复位正面 · 悬停锚点查看三维坐标 (mm)
      </div>
    </div>

    <div id="tooltip"></div>
    <div id="webgl-error">
      <div>
        <h3>浏览器未启用 WebGL</h3>
        <p style="color:#94a3b8;">请使用 Chrome / Safari / Edge / Firefox 打开本页面以查看交互式 3D 头部网格。</p>
      </div>
    </div>
  </div>

  <aside id="sidebar">
    <div class="sec-title">模型概览</div>
    <div id="sec-meta" class="kv-grid"></div>

    <div class="sec-title">人体测量尺寸 (mm)</div>
    <div id="sec-anthro" class="kv-grid"></div>

    <div class="sec-title">重建与对齐误差</div>
    <div id="sec-metrics" class="kv-grid"></div>

    <div id="sec-regions-wrap" style="display:none;">
      <div class="sec-title">解剖分区图例</div>
      <div id="sec-regions" class="legend-list"></div>
    </div>
  </aside>
</div>

<script id="dv-scene-data" type="application/json">__SCENE_JSON__</script>
<script>
(function () {
  "use strict";

  var rawEl = document.getElementById("dv-scene-data");
  var scene = JSON.parse(rawEl ? rawEl.textContent : "{}");

  function decodeB64Bytes(b64) {
    if (!b64) return null;
    var bin = atob(b64);
    var len = bin.length;
    var u8 = new Uint8Array(len);
    for (var i = 0; i < len; i++) {
      u8[i] = bin.charCodeAt(i);
    }
    return u8;
  }

  function b64ToFloat32(b64) {
    var u8 = decodeB64Bytes(b64);
    if (!u8) return null;
    var dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    var count = u8.byteLength / 4;
    var out = new Float32Array(count);
    for (var i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }

  function b64ToIndices(b64, bits) {
    var u8 = decodeB64Bytes(b64);
    if (!u8) return null;
    var dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (bits === 32) {
      var c32 = u8.byteLength / 4;
      var o32 = new Uint32Array(c32);
      for (var i = 0; i < c32; i++) o32[i] = dv.getUint32(i * 4, true);
      return o32;
    }
    var c16 = u8.byteLength / 2;
    var o16 = new Uint16Array(c16);
    for (var j = 0; j < c16; j++) o16[j] = dv.getUint16(j * 2, true);
    return o16;
  }

  var positions = b64ToFloat32(scene.vertices_b64);
  var faces = b64ToIndices(scene.faces_b64, scene.index_bits || 16);
  var regionLabelsU8 = decodeB64Bytes(scene.region_labels_b64);
  var vertexColorsU8 = decodeB64Bytes(scene.vertex_colors_b64);
  var landmarks468 = b64ToFloat32(scene.landmarks_468_b64);

  var V = scene.num_vertices || (positions ? positions.length / 3 : 0);
  var F = scene.num_faces || (faces ? faces.length / 3 : 0);

  function computeNormals(pos, idx, numVerts, numFaces) {
    var norms = new Float32Array(numVerts * 3);
    for (var f = 0; f < numFaces; f++) {
      var i0 = idx[f * 3];
      var i1 = idx[f * 3 + 1];
      var i2 = idx[f * 3 + 2];
      var x0 = pos[i0 * 3], y0 = pos[i0 * 3 + 1], z0 = pos[i0 * 3 + 2];
      var x1 = pos[i1 * 3], y1 = pos[i1 * 3 + 1], z1 = pos[i1 * 3 + 2];
      var x2 = pos[i2 * 3], y2 = pos[i2 * 3 + 1], z2 = pos[i2 * 3 + 2];
      var ax = x1 - x0, ay = y1 - y0, az = z1 - z0;
      var bx = x2 - x0, by = y2 - y0, bz = z2 - z0;
      var nx = ay * bz - az * by;
      var ny = az * bx - ax * bz;
      var nz = ax * by - ay * bx;
      norms[i0 * 3] += nx; norms[i0 * 3 + 1] += ny; norms[i0 * 3 + 2] += nz;
      norms[i1 * 3] += nx; norms[i1 * 3 + 1] += ny; norms[i1 * 3 + 2] += nz;
      norms[i2 * 3] += nx; norms[i2 * 3 + 1] += ny; norms[i2 * 3 + 2] += nz;
    }
    for (var v = 0; v < numVerts; v++) {
      var k = v * 3;
      var len = Math.hypot(norms[k], norms[k + 1], norms[k + 2]);
      if (len > 1e-8) {
        norms[k] /= len; norms[k + 1] /= len; norms[k + 2] /= len;
      } else {
        norms[k + 2] = 1.0;
      }
    }
    return norms;
  }

  function buildWireframeVertices(pos, idx, numVerts, numFaces) {
    var seen = new Set();
    var edgeList = [];
    for (var f = 0; f < numFaces; f++) {
      var tri = [idx[f * 3], idx[f * 3 + 1], idx[f * 3 + 2]];
      for (var e = 0; e < 3; e++) {
        var a = tri[e];
        var b = tri[(e + 1) % 3];
        var lo = a < b ? a : b;
        var hi = a < b ? b : a;
        var key = lo * numVerts + hi;
        if (!seen.has(key)) {
          seen.add(key);
          edgeList.push(lo, hi);
        }
      }
    }
    var out = new Float32Array(edgeList.length * 3);
    for (var i = 0; i < edgeList.length; i++) {
      var vi = edgeList[i] * 3;
      out[i * 3] = pos[vi];
      out[i * 3 + 1] = pos[vi + 1];
      out[i * 3 + 2] = pos[vi + 2];
    }
    return out;
  }

  function buildUvSphereMesh(cx, cy, cz, radius, segU, segV) {
    var verts = [];
    var idx = [];
    for (var iy = 0; iy <= segV; iy++) {
      var v = iy / segV;
      var phi = v * Math.PI;
      var sp = Math.sin(phi);
      var cp = Math.cos(phi);
      for (var ix = 0; ix <= segU; ix++) {
        var u = ix / segU;
        var theta = u * Math.PI * 2.0;
        var nx = sp * Math.cos(theta);
        var ny = cp;
        var nz = sp * Math.sin(theta);
        verts.push(cx + radius * nx, cy + radius * ny, cz + radius * nz, nx, ny, nz);
      }
    }
    for (var jy = 0; jy < segV; jy++) {
      for (var jx = 0; jx < segU; jx++) {
        var a = jy * (segU + 1) + jx;
        var b = a + segU + 1;
        idx.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }
    return {
      verts: new Float32Array(verts),
      indices: new Uint16Array(idx),
    };
  }

  function buildFloorGrid(center, bboxMin, radius) {
    var step = 50.0;
    var half = Math.ceil((radius * 1.4) / step) * step;
    var y = (bboxMin ? bboxMin[1] : -radius) - 4.0;
    var cx = Math.round((center ? center[0] : 0) / step) * step;
    var cz = Math.round((center ? center[2] : 0) / step) * step;
    var pts = [];
    for (var x = cx - half; x <= cx + half + 0.1; x += step) {
      pts.push(x, y, cz - half, x, y, cz + half);
    }
    for (var z = cz - half; z <= cz + half + 0.1; z += step) {
      pts.push(cx - half, y, z, cx + half, y, z);
    }
    return new Float32Array(pts);
  }

  // Math helpers (column-major mat4)
  function norm3(v) {
    var l = Math.hypot(v[0], v[1], v[2]) || 1.0;
    return [v[0] / l, v[1] / l, v[2] / l];
  }
  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }
  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  function mat4Perspective(fovyRad, aspect, near, far) {
    var g = 1.0 / Math.tan(fovyRad * 0.5);
    var nf = 1.0 / (near - far);
    var m = new Float32Array(16);
    m[0] = g / aspect;
    m[5] = g;
    m[10] = (far + near) * nf;
    m[11] = -1.0;
    m[14] = 2.0 * far * near * nf;
    return m;
  }
  function mat4LookAt(eye, target, up) {
    var f = norm3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    var s = norm3(cross3(f, up));
    var u = cross3(s, f);
    var m = new Float32Array(16);
    m[0] = s[0]; m[1] = u[0]; m[2] = -f[0]; m[3] = 0;
    m[4] = s[1]; m[5] = u[1]; m[6] = -f[1]; m[7] = 0;
    m[8] = s[2]; m[9] = u[2]; m[10] = -f[2]; m[11] = 0;
    m[12] = -dot3(s, eye);
    m[13] = -dot3(u, eye);
    m[14] = dot3(f, eye);
    m[15] = 1.0;
    return m;
  }
  function mat4Mul(a, b) {
    var out = new Float32Array(16);
    for (var col = 0; col < 4; col++) {
      for (var row = 0; row < 4; row++) {
        out[col * 4 + row] =
          a[row] * b[col * 4] +
          a[4 + row] * b[col * 4 + 1] +
          a[8 + row] * b[col * 4 + 2] +
          a[12 + row] * b[col * 4 + 3];
      }
    }
    return out;
  }
  function projectPoint(mvp, p, w, h) {
    var x = p[0], y = p[1], z = p[2];
    var cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
    var cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
    var cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
    var cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
    if (cw <= 1e-4) return null;
    var ndcX = cx / cw;
    var ndcY = cy / cw;
    var ndcZ = cz / cw;
    if (ndcZ < -1.05 || ndcZ > 1.05) return null;
    return {
      x: (ndcX * 0.5 + 0.5) * w,
      y: (0.5 - ndcY * 0.5) * h,
      depth: ndcZ,
    };
  }

  // Populate sidebar
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function addRows(containerId, rows) {
    var el = document.getElementById(containerId);
    if (!el) return;
    if (!rows.length) {
      el.innerHTML = '<div class="kv-k">暂无数据</div><div class="kv-v">-</div>';
      return;
    }
    el.innerHTML = rows.map(function (r) {
      return '<div class="kv-k">' + esc(r[0]) + '</div><div class="kv-v">' + esc(r[1]) + '</div>';
    }).join("");
  }

  var meta = scene.meta || {};
  document.getElementById("badge-subject").textContent = "被试: " + (meta.subject_id || "未知");
  document.getElementById("badge-mesh").textContent = V.toLocaleString() + " 顶点 / " + F.toLocaleString() + " 三角面";

  var span = scene.bbox_span_mm || [0, 0, 0];
  addRows("sec-meta", [
    ["模式", scene.mode === "head_neck" ? "全头+双耳+颈部" : (scene.mode === "face_head" ? "单帧头部" : "三维网格")],
    ["采集来源", meta.source_mode || "-"],
    ["基底 / 拓扑", (meta.basis_name || "-") + " / " + (meta.topology || "-")],
    ["多视角数", meta.num_views_used != null ? String(meta.num_views_used) : "-"],
    ["顶点数 / 面数", V + " / " + F],
    ["包围盒 (W×H×D)", span[0].toFixed(1) + " × " + span[1].toFixed(1) + " × " + span[2].toFixed(1) + " mm"],
  ]);

  var anthro = scene.anthropometrics_mm || {};
  var anthroNames = {
    outer_eye_dist_mm: "双外眼角间距",
    outer_eye_dist_33_263: "双外眼角间距",
    inner_eye_dist_133_362: "双内眼角间距",
    ear_to_ear_width_mm: "耳对耳头宽",
    ear_to_nose_depth_mm: "耳至鼻尖深度",
    neck_width_mm: "颈部宽度",
    head_neck_height_mm: "头颈总高",
    nose_to_chin_1_152: "鼻尖至下巴",
    cheek_width_234_454: "双颧宽度",
  };
  var anthroRows = [];
  Object.keys(anthro).forEach(function (k) {
    if (typeof anthro[k] === "number") {
      anthroRows.push([anthroNames[k] || k, anthro[k].toFixed(2) + " mm"]);
    }
  });
  addRows("sec-anthro", anthroRows);

  var metrics = scene.metrics || {};
  var metricNames = {
    surface_fit_rmse_mm: "三维表面拟合 RMSE",
    anchor_fit_rmse_mm: "关键锚点拟合 RMSE",
    fit_rmse_mm: "网格拟合 RMSE",
    reproj_rmse_cam0_px: "Cam0 重投影 RMSE",
    reproj_rmse_cam1_px: "Cam1 重投影 RMSE",
    epipolar_err_median_px: "对极线中位误差",
    pnp_loo_rmse_px: "PnP 留一重投影",
    fit_time_ms: "拟合耗时",
  };
  var metricRows = [];
  Object.keys(metricNames).forEach(function (k) {
    if (typeof metrics[k] === "number") {
      var unit = k.endsWith("_mm") ? " mm" : (k.endsWith("_px") ? " px" : (k.endsWith("_ms") ? " ms" : ""));
      metricRows.push([metricNames[k], metrics[k].toFixed(3) + unit]);
    }
  });
  var regRmse = metrics.region_rmse_mm || {};
  var regMap = {};
  (scene.regions || []).forEach(function (r) { regMap[r.key] = r.label; });
  Object.keys(regRmse).forEach(function (k) {
    if (typeof regRmse[k] === "number") {
      metricRows.push([(regMap[k] || k) + " RMSE", regRmse[k].toFixed(3) + " mm"]);
    }
  });
  addRows("sec-metrics", metricRows);

  if (scene.regions && scene.regions.length && regionLabelsU8) {
    document.getElementById("sec-regions-wrap").style.display = "block";
    document.getElementById("sec-regions").innerHTML = scene.regions.map(function (r) {
      var rgb = r.color.map(function (c) { return Math.round(c * 255); }).join(",");
      return '<div class="legend-item"><span class="swatch" style="background:rgb(' + rgb + ');"></span><span>' +
        esc(r.label) + ' (' + r.count + ')</span></div>';
    }).join("");
  }

  // WebGL setup
  var stageWrap = document.getElementById("stage-wrap");
  var glCanvas = document.getElementById("gl-canvas");
  var hudCanvas = document.getElementById("hud-canvas");
  var hudCtx = hudCanvas.getContext("2d");

  var gl = glCanvas.getContext("webgl", { antialias: true, preserveDrawingBuffer: true }) ||
           glCanvas.getContext("experimental-webgl", { antialias: true, preserveDrawingBuffer: true });
  if (!gl) {
    document.getElementById("webgl-error").style.display = "flex";
    return;
  }
  var uintExt = gl.getExtension("OES_element_index_uint");

  function compileShader(type, src) {
    var sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }
  function createProgram(vsSrc, fsSrc) {
    var prog = gl.createProgram();
    gl.attachShader(prog, compileShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(prog, compileShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  var meshVS = [
    "attribute vec3 aPos;",
    "attribute vec3 aNormal;",
    "attribute float aRegion;",
    "attribute vec3 aColor;",
    "uniform mat4 uMVP;",
    "varying vec3 vPos;",
    "varying vec3 vNormal;",
    "varying float vRegion;",
    "varying vec3 vColor;",
    "void main() {",
    "  vPos = aPos;",
    "  vNormal = aNormal;",
    "  vRegion = aRegion;",
    "  vColor = aColor;",
    "  gl_Position = uMVP * vec4(aPos, 1.0);",
    "}"
  ].join("\n");

  var meshFS = [
    "precision mediump float;",
    "varying vec3 vPos;",
    "varying vec3 vNormal;",
    "varying float vRegion;",
    "varying vec3 vColor;",
    "uniform int uMode;",
    "uniform vec3 uEye;",
    "uniform vec3 uRegionColors[11];",
    "vec3 pickRegionColor(float rf) {",
    "  int idx = int(rf + 0.5);",
    "  for (int i = 0; i < 11; i++) {",
    "    if (i == idx) return uRegionColors[i];",
    "  }",
    "  return vec3(0.86, 0.72, 0.63);",
    "}",
    "void main() {",
    "  vec3 N = normalize(vNormal);",
    "  if (!gl_FrontFacing) N = -N;",
    "  vec3 V = normalize(uEye - vPos);",
    "  if (uMode == 2) {",
    "    gl_FragColor = vec4(N * 0.5 + 0.5, 1.0);",
    "    return;",
    "  }",
    "  vec3 L1 = normalize(vec3(0.45, 0.65, 0.75));",
    "  vec3 L2 = normalize(vec3(-0.75, 0.20, 0.35));",
    "  vec3 L3 = normalize(vec3(0.10, -0.35, -0.88));",
    "  float d1 = max(dot(N, L1), 0.0);",
    "  float d2 = max(dot(N, L2), 0.0);",
    "  float d3 = max(dot(N, L3), 0.0);",
    "  float hemi = 0.5 + 0.5 * N.y;",
    "  vec3 H1 = normalize(L1 + V);",
    "  float spec = pow(max(dot(N, H1), 0.0), 42.0) * 0.22;",
    "  if (uMode == 3) {",
    "    vec3 tex = clamp(vColor, 0.0, 1.0);",
    "    vec3 lit = tex * (0.76 + 0.24 * d1 + 0.10 * d2 + 0.08 * hemi) + vec3(spec * 0.30);",
    "    gl_FragColor = vec4(min(lit, vec3(1.0)), 1.0);",
    "    return;",
    "  }",
    "  vec3 baseColor = (uMode == 1) ? pickRegionColor(vRegion) : vec3(0.87, 0.74, 0.65);",
    "  vec3 ambient = mix(vec3(0.14, 0.17, 0.22), vec3(0.28, 0.26, 0.25), hemi);",
    "  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.16;",
    "  vec3 col = baseColor * (ambient + vec3(0.76) * d1 + vec3(0.26, 0.32, 0.42) * d2 + vec3(0.22, 0.30, 0.38) * d3) + vec3(spec) + vec3(0.35, 0.65, 0.95) * rim;",
    "  gl_FragColor = vec4(min(col, vec3(1.0)), 1.0);",
    "}"
  ].join("\n");

  var lineVS = [
    "attribute vec3 aPos;",
    "uniform mat4 uMVP;",
    "void main() {",
    "  gl_Position = uMVP * vec4(aPos, 1.0);",
    "}"
  ].join("\n");
  var lineFS = [
    "precision mediump float;",
    "uniform vec4 uColor;",
    "void main() { gl_FragColor = uColor; }"
  ].join("\n");

  var sphereVS = [
    "attribute vec3 aPos;",
    "attribute vec3 aNormal;",
    "uniform mat4 uMVP;",
    "varying vec3 vPos;",
    "varying vec3 vNormal;",
    "void main() {",
    "  vPos = aPos;",
    "  vNormal = aNormal;",
    "  gl_Position = uMVP * vec4(aPos, 1.0);",
    "}"
  ].join("\n");
  var sphereFS = [
    "precision mediump float;",
    "varying vec3 vPos;",
    "varying vec3 vNormal;",
    "uniform vec3 uEye;",
    "void main() {",
    "  vec3 N = normalize(vNormal);",
    "  vec3 V = normalize(uEye - vPos);",
    "  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 1.6);",
    "  vec3 col = mix(vec3(0.95, 0.22, 0.28), vec3(1.0, 0.55, 0.45), fresnel);",
    "  gl_FragColor = vec4(col, 0.18 + 0.36 * fresnel);",
    "}"
  ].join("\n");

  var meshProg = createProgram(meshVS, meshFS);
  var lineProg = createProgram(lineVS, lineFS);
  var sphereProg = createProgram(sphereVS, sphereFS);

  var normals = computeNormals(positions, faces, V, F);
  var regionFloats = new Float32Array(V);
  if (regionLabelsU8) {
    for (var ri = 0; ri < V; ri++) regionFloats[ri] = regionLabelsU8[ri];
  }
  var colorBytes = new Uint8Array(V * 3);
  if (vertexColorsU8 && vertexColorsU8.length === V * 3) {
    colorBytes.set(vertexColorsU8);
  } else {
    for (var ci = 0; ci < V; ci++) {
      colorBytes[ci * 3] = 222;
      colorBytes[ci * 3 + 1] = 189;
      colorBytes[ci * 3 + 2] = 166;
    }
  }
  var wireVerts = buildWireframeVertices(positions, faces, V, F);
  var gridVerts = buildFloorGrid(scene.center_mm, scene.bbox_min_mm, scene.radius_mm || 170.0);
  var c0 = scene.center_mm || [0, 0, 0];
  var axLen = (scene.radius_mm || 150.0) * 0.42;
  var axisX = new Float32Array([c0[0], c0[1], c0[2], c0[0] + axLen, c0[1], c0[2]]);
  var axisY = new Float32Array([c0[0], c0[1], c0[2], c0[0], c0[1] + axLen, c0[2]]);
  var axisZ = new Float32Array([c0[0], c0[1], c0[2], c0[0], c0[1], c0[2] + axLen]);

  function makeBuf(target, data) {
    var b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return b;
  }

  var posBuf = makeBuf(gl.ARRAY_BUFFER, positions);
  var normBuf = makeBuf(gl.ARRAY_BUFFER, normals);
  var regBuf = makeBuf(gl.ARRAY_BUFFER, regionFloats);
  var colorBuf = makeBuf(gl.ARRAY_BUFFER, colorBytes);
  var idxBuf = makeBuf(gl.ELEMENT_ARRAY_BUFFER, faces);
  var wireBuf = makeBuf(gl.ARRAY_BUFFER, wireVerts);
  var gridBuf = makeBuf(gl.ARRAY_BUFFER, gridVerts);
  var axXBuf = makeBuf(gl.ARRAY_BUFFER, axisX);
  var axYBuf = makeBuf(gl.ARRAY_BUFFER, axisY);
  var axZBuf = makeBuf(gl.ARRAY_BUFFER, axisZ);

  var eyeSphereMeshes = (scene.eye_spheres_mm || []).map(function (s) {
    var m = buildUvSphereMesh(s[0], s[1], s[2], s[3], 24, 16);
    return {
      vBuf: makeBuf(gl.ARRAY_BUFFER, m.verts),
      iBuf: makeBuf(gl.ELEMENT_ARRAY_BUFFER, m.indices),
      count: m.indices.length,
    };
  });

  var regionPalette = new Float32Array(11 * 3);
  for (var rp = 0; rp < 11; rp++) {
    regionPalette[rp * 3] = 0.87;
    regionPalette[rp * 3 + 1] = 0.74;
    regionPalette[rp * 3 + 2] = 0.65;
  }
  (scene.regions || []).forEach(function (r) {
    if (r.id >= 0 && r.id < 11 && r.color) {
      regionPalette[r.id * 3] = r.color[0];
      regionPalette[r.id * 3 + 1] = r.color[1];
      regionPalette[r.id * 3 + 2] = r.color[2];
    }
  });

  // Viewer interactive state
  var radiusMm = scene.radius_mm || 170.0;
  var defaultTarget = (scene.center_mm || [0, 0, 0]).slice();
  var state = {
    mode: (vertexColorsU8 && vertexColorsU8.length === V * 3) ? 3 : (regionLabelsU8 ? 1 : 0), // 0=sculpt, 1=regions, 2=normals, 3=photo
    showWire: false,
    showAnchors: (scene.anchors || []).length > 0,
    showEyes: eyeSphereMeshes.length > 0,
    showLm468: !!(landmarks468 && !regionLabelsU8 && !vertexColorsU8),
    showGrid: true,
    autoSpin: false,
    yaw: 0.0,
    pitch: 0.05,
    dist: radiusMm * 2.95,
    target: defaultTarget.slice(),
    hoverAnchor: null,
  };

  function syncButtons() {
    var hasPhoto = !!(vertexColorsU8 && vertexColorsU8.length === V * 3);
    var photoBtn = document.getElementById("btn-mode-photo");
    photoBtn.disabled = !hasPhoto;
    photoBtn.classList.toggle("active", state.mode === 3);
    document.getElementById("btn-mode-sculpt").classList.toggle("active", state.mode === 0);
    var regBtn = document.getElementById("btn-mode-regions");
    regBtn.disabled = !regionLabelsU8;
    regBtn.classList.toggle("active", state.mode === 1);
    document.getElementById("btn-mode-normals").classList.toggle("active", state.mode === 2);

    document.getElementById("btn-toggle-wire").classList.toggle("active", state.showWire);
    var ancBtn = document.getElementById("btn-toggle-anchors");
    ancBtn.disabled = !(scene.anchors || []).length;
    ancBtn.classList.toggle("active", state.showAnchors);

    var eyeBtn = document.getElementById("btn-toggle-eyes");
    eyeBtn.disabled = !eyeSphereMeshes.length;
    eyeBtn.classList.toggle("active", state.showEyes);

    var lmBtn = document.getElementById("btn-toggle-lm468");
    lmBtn.disabled = !landmarks468;
    lmBtn.classList.toggle("active", state.showLm468);

    document.getElementById("btn-toggle-grid").classList.toggle("active", state.showGrid);
    document.getElementById("btn-toggle-spin").classList.toggle("active", state.autoSpin);
  }

  function setPreset(yaw, pitch) {
    state.autoSpin = false;
    state.yaw = yaw;
    state.pitch = pitch;
    state.dist = radiusMm * 2.95;
    state.target = defaultTarget.slice();
    syncButtons();
  }

  document.getElementById("btn-preset-front").onclick = function () { setPreset(0.0, 0.04); };
  document.getElementById("btn-preset-right").onclick = function () { setPreset(-Math.PI * 0.5, 0.04); };
  document.getElementById("btn-preset-left").onclick = function () { setPreset(Math.PI * 0.5, 0.04); };
  document.getElementById("btn-preset-back").onclick = function () { setPreset(Math.PI, 0.04); };
  document.getElementById("btn-preset-neck").onclick = function () { setPreset(0.18, -0.56); };
  document.getElementById("btn-preset-top").onclick = function () { setPreset(0.0, 1.32); };

  document.getElementById("btn-mode-photo").onclick = function () { if (vertexColorsU8) { state.mode = 3; syncButtons(); } };
  document.getElementById("btn-mode-sculpt").onclick = function () { state.mode = 0; syncButtons(); };
  document.getElementById("btn-mode-regions").onclick = function () { if (regionLabelsU8) { state.mode = 1; syncButtons(); } };
  document.getElementById("btn-mode-normals").onclick = function () { state.mode = 2; syncButtons(); };
  document.getElementById("btn-toggle-wire").onclick = function () { state.showWire = !state.showWire; syncButtons(); };
  document.getElementById("btn-toggle-anchors").onclick = function () { state.showAnchors = !state.showAnchors; syncButtons(); };
  document.getElementById("btn-toggle-eyes").onclick = function () { state.showEyes = !state.showEyes; syncButtons(); };
  document.getElementById("btn-toggle-lm468").onclick = function () { state.showLm468 = !state.showLm468; syncButtons(); };
  document.getElementById("btn-toggle-grid").onclick = function () { state.showGrid = !state.showGrid; syncButtons(); };
  document.getElementById("btn-toggle-spin").onclick = function () { state.autoSpin = !state.autoSpin; syncButtons(); };

  var panelBtn = document.getElementById("btn-toggle-panel");
  var sidebar = document.getElementById("sidebar");
  panelBtn.onclick = function () {
    sidebar.classList.toggle("collapsed");
    panelBtn.classList.toggle("active", !sidebar.classList.contains("collapsed"));
    setTimeout(resizeCanvases, 210);
  };

  document.getElementById("btn-snapshot").onclick = function () {
    renderFrame();
    var out = document.createElement("canvas");
    out.width = glCanvas.width;
    out.height = glCanvas.height;
    var octx = out.getContext("2d");
    octx.drawImage(glCanvas, 0, 0);
    octx.drawImage(hudCanvas, 0, 0);
    var a = document.createElement("a");
    a.href = out.toDataURL("image/png");
    a.download = (meta.subject_id || "head_3d") + "_preview.png";
    a.click();
  };

  // Pointer orbit/pan/zoom + anchor hover
  var dragMode = null;
  var lastX = 0, lastY = 0;
  var pinchDist = 0;
  var projectedAnchors = [];
  var tooltip = document.getElementById("tooltip");

  glCanvas.addEventListener("contextmenu", function (e) { e.preventDefault(); });
  glCanvas.addEventListener("dblclick", function () { setPreset(0.0, 0.04); });
  glCanvas.addEventListener("mousedown", function (e) {
    state.autoSpin = false;
    syncButtons();
    dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    lastX = e.clientX;
    lastY = e.clientY;
  });
  window.addEventListener("mouseup", function () { dragMode = null; });
  window.addEventListener("mousemove", function (e) {
    var rect = glCanvas.getBoundingClientRect();
    var mx = e.clientX - rect.left;
    var my = e.clientY - rect.top;

    if (dragMode) {
      var dx = e.clientX - lastX;
      var dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (dragMode === "orbit") {
        state.yaw -= dx * 0.0085;
        state.pitch = Math.max(-1.52, Math.min(1.52, state.pitch + dy * 0.0085));
      } else {
        var scale = state.dist * 0.0014;
        var sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
        var sp = Math.sin(state.pitch), cp = Math.cos(state.pitch);
        var right = [cy, 0, -sy];
        var upVec = [-sp * sy, cp, -sp * cy];
        state.target[0] -= (dx * right[0] - dy * upVec[0]) * scale;
        state.target[1] -= (dx * right[1] - dy * upVec[1]) * scale;
        state.target[2] -= (dx * right[2] - dy * upVec[2]) * scale;
      }
      tooltip.style.display = "none";
      return;
    }

    // Hover hit test for anchors
    var best = null;
    var bestD2 = 144;
    for (var i = 0; i < projectedAnchors.length; i++) {
      var pa = projectedAnchors[i];
      var d2 = (pa.x - mx) * (pa.x - mx) + (pa.y - my) * (pa.y - my);
      if (d2 < bestD2) {
        bestD2 = d2;
        best = pa;
      }
    }
    state.hoverAnchor = best ? best.anchor.name : null;
    if (best) {
      var c = best.anchor.xyz_mm;
      tooltip.style.display = "block";
      tooltip.style.left = Math.min(rect.width - 190, mx + 14) + "px";
      tooltip.style.top = Math.max(60, my - 16) + "px";
      tooltip.textContent = best.anchor.label + " (" + best.anchor.name + "): [" +
        c[0].toFixed(1) + ", " + c[1].toFixed(1) + ", " + c[2].toFixed(1) + "] mm";
    } else {
      tooltip.style.display = "none";
    }
  });

  glCanvas.addEventListener("wheel", function (e) {
    e.preventDefault();
    var factor = Math.exp(e.deltaY * 0.0012);
    state.dist = Math.max(radiusMm * 0.6, Math.min(radiusMm * 12.0, state.dist * factor));
  }, { passive: false });

  glCanvas.addEventListener("touchstart", function (e) {
    state.autoSpin = false;
    syncButtons();
    if (e.touches.length === 1) {
      lastX = e.touches[0].clientX;
      lastY = e.touches[0].clientY;
    } else if (e.touches.length === 2) {
      pinchDist = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
    }
  }, { passive: true });

  glCanvas.addEventListener("touchmove", function (e) {
    e.preventDefault();
    if (e.touches.length === 1) {
      var dx = e.touches[0].clientX - lastX;
      var dy = e.touches[0].clientY - lastY;
      lastX = e.touches[0].clientX;
      lastY = e.touches[0].clientY;
      state.yaw -= dx * 0.009;
      state.pitch = Math.max(-1.52, Math.min(1.52, state.pitch + dy * 0.009));
    } else if (e.touches.length === 2) {
      var nd = Math.hypot(
        e.touches[0].clientX - e.touches[1].clientX,
        e.touches[0].clientY - e.touches[1].clientY
      );
      if (pinchDist > 1) {
        state.dist = Math.max(radiusMm * 0.6, Math.min(radiusMm * 12.0, state.dist * (pinchDist / nd)));
      }
      pinchDist = nd;
    }
  }, { passive: false });

  var cssW = 800, cssH = 600, dpr = 1;
  function resizeCanvases() {
    var rect = stageWrap.getBoundingClientRect();
    cssW = Math.max(100, Math.round(rect.width));
    cssH = Math.max(100, Math.round(rect.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    glCanvas.width = Math.round(cssW * dpr);
    glCanvas.height = Math.round(cssH * dpr);
    hudCanvas.width = Math.round(cssW * dpr);
    hudCanvas.height = Math.round(cssH * dpr);
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
  }
  window.addEventListener("resize", resizeCanvases);
  resizeCanvases();
  syncButtons();

  function drawLineArray(buf, vertCount, mvp, color) {
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "uMVP"), false, mvp);
    gl.uniform4f(gl.getUniformLocation(lineProg, "uColor"), color[0], color[1], color[2], color[3]);
    var loc = gl.getAttribLocation(lineProg, "aPos");
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, vertCount);
    gl.disableVertexAttribArray(loc);
  }

  function renderFrame() {
    var cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    var sy = Math.sin(state.yaw), cy = Math.cos(state.yaw);
    var eye = [
      state.target[0] + state.dist * cp * sy,
      state.target[1] + state.dist * sp,
      state.target[2] + state.dist * cp * cy,
    ];
    var near = Math.max(2.0, state.dist - radiusMm * 4.5);
    var far = state.dist + radiusMm * 6.0;
    var proj = mat4Perspective((38.0 * Math.PI) / 180.0, cssW / Math.max(1, cssH), near, far);
    var view = mat4LookAt(eye, state.target, [0, 1, 0]);
    var mvp = mat4Mul(proj, view);

    gl.clearColor(0.0, 0.0, 0.0, 0.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.CULL_FACE);

    if (state.showGrid) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      drawLineArray(gridBuf, gridVerts.length / 3, mvp, [0.35, 0.45, 0.62, 0.38]);
      drawLineArray(axXBuf, 2, mvp, [0.95, 0.32, 0.32, 0.92]);
      drawLineArray(axYBuf, 2, mvp, [0.32, 0.92, 0.48, 0.92]);
      drawLineArray(axZBuf, 2, mvp, [0.32, 0.68, 0.98, 0.92]);
      gl.disable(gl.BLEND);
    }

    // Main mesh
    gl.useProgram(meshProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, "uMVP"), false, mvp);
    gl.uniform1i(gl.getUniformLocation(meshProg, "uMode"), state.mode);
    gl.uniform3f(gl.getUniformLocation(meshProg, "uEye"), eye[0], eye[1], eye[2]);
    gl.uniform3fv(gl.getUniformLocation(meshProg, "uRegionColors"), regionPalette);

    var pLoc = gl.getAttribLocation(meshProg, "aPos");
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.enableVertexAttribArray(pLoc);
    gl.vertexAttribPointer(pLoc, 3, gl.FLOAT, false, 0, 0);

    var nLoc = gl.getAttribLocation(meshProg, "aNormal");
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.enableVertexAttribArray(nLoc);
    gl.vertexAttribPointer(nLoc, 3, gl.FLOAT, false, 0, 0);

    var rLoc = gl.getAttribLocation(meshProg, "aRegion");
    if (rLoc >= 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, regBuf);
      gl.enableVertexAttribArray(rLoc);
      gl.vertexAttribPointer(rLoc, 1, gl.FLOAT, false, 0, 0);
    }

    var cLoc = gl.getAttribLocation(meshProg, "aColor");
    if (cLoc >= 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
      gl.enableVertexAttribArray(cLoc);
      gl.vertexAttribPointer(cLoc, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    }

    if (state.showWire) {
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1.0, 1.0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    var idxType = (scene.index_bits === 32 && uintExt) ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
    gl.drawElements(gl.TRIANGLES, faces.length, idxType, 0);
    if (state.showWire) {
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }
    gl.disableVertexAttribArray(pLoc);
    gl.disableVertexAttribArray(nLoc);
    if (rLoc >= 0) gl.disableVertexAttribArray(rLoc);
    if (cLoc >= 0) gl.disableVertexAttribArray(cLoc);

    if (state.showWire) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      drawLineArray(wireBuf, wireVerts.length / 3, mvp, [0.06, 0.12, 0.22, 0.55]);
      gl.disable(gl.BLEND);
    }

    // Translucent eyeball keepout spheres
    if (state.showEyes && eyeSphereMeshes.length) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(sphereProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(sphereProg, "uMVP"), false, mvp);
      gl.uniform3f(gl.getUniformLocation(sphereProg, "uEye"), eye[0], eye[1], eye[2]);
      var spLoc = gl.getAttribLocation(sphereProg, "aPos");
      var snLoc = gl.getAttribLocation(sphereProg, "aNormal");
      eyeSphereMeshes.forEach(function (em) {
        gl.bindBuffer(gl.ARRAY_BUFFER, em.vBuf);
        gl.enableVertexAttribArray(spLoc);
        gl.vertexAttribPointer(spLoc, 3, gl.FLOAT, false, 24, 0);
        gl.enableVertexAttribArray(snLoc);
        gl.vertexAttribPointer(snLoc, 3, gl.FLOAT, false, 24, 12);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, em.iBuf);
        gl.drawElements(gl.TRIANGLES, em.count, gl.UNSIGNED_SHORT, 0);
      });
      gl.disableVertexAttribArray(spLoc);
      gl.disableVertexAttribArray(snLoc);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 2D HUD Canvas overlay
    hudCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    hudCtx.clearRect(0, 0, cssW, cssH);

    if (state.showLm468 && landmarks468) {
      hudCtx.fillStyle = "rgba(56, 189, 248, 0.72)";
      for (var li = 0; li < 468; li++) {
        var pr = projectPoint(mvp, [
          landmarks468[li * 3],
          landmarks468[li * 3 + 1],
          landmarks468[li * 3 + 2],
        ], cssW, cssH);
        if (pr) {
          hudCtx.beginPath();
          hudCtx.arc(pr.x, pr.y, 1.7, 0, Math.PI * 2);
          hudCtx.fill();
        }
      }
    }

    projectedAnchors = [];
    if (state.showAnchors && scene.anchors && scene.anchors.length) {
      hudCtx.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
      var labelBoxes = [];
      scene.anchors.forEach(function (anc) {
        var pt = projectPoint(mvp, anc.xyz_mm, cssW, cssH);
        if (!pt) return;
        projectedAnchors.push({ x: pt.x, y: pt.y, anchor: anc });

        var isHover = state.hoverAnchor === anc.name;
        hudCtx.beginPath();
        hudCtx.arc(pt.x, pt.y, isHover ? 5.0 : 3.5, 0, Math.PI * 2);
        hudCtx.fillStyle = isHover ? "#fde047" : "#22d3ee";
        hudCtx.fill();
        hudCtx.lineWidth = 1.2;
        hudCtx.strokeStyle = "#0f172a";
        hudCtx.stroke();

        var tw = hudCtx.measureText(anc.label).width + 10;
        var bx = pt.x + 7;
        var by = pt.y - 10;
        var collides = labelBoxes.some(function (b) {
          return Math.abs(b.x - bx) < (b.w + tw) * 0.5 && Math.abs(b.y - by) < 16;
        });
        if (!collides || isHover) {
          labelBoxes.push({ x: bx, y: by, w: tw });
          hudCtx.fillStyle = isHover ? "rgba(15, 23, 42, 0.94)" : "rgba(15, 23, 42, 0.74)";
          hudCtx.fillRect(bx, by - 9, tw, 16);
          hudCtx.fillStyle = isHover ? "#fef08a" : "#e2e8f0";
          hudCtx.fillText(anc.label, bx + 5, by + 3);
        }
      });
    }
  }

  function tick() {
    if (state.autoSpin) {
      state.yaw += 0.008;
    }
    renderFrame();
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""
