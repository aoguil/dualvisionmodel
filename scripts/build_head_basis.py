#!/usr/bin/env python3
"""Build an MIT-licensed FLAME-compatible full head+ears+neck basis from USC-ICT/ICT-FaceKit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dualvision.canonical_assets import CANONICAL_MM_GENERIC, NOSE_TIP_IDX, validate_canonical_frame

ICT_BASE_URL = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel"
DEFAULT_CACHE_DIR = REPO_ROOT / "artifacts" / ".ict_cache"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "assets" / "models" / "ict_head_neck_basis.npz"
OUTER_VERTEX_LIMIT = 11248  # Face [0:9408] + outer Head & Neck [9409:11247]


def _download_if_missing(filename: str, cache_dir: Path) -> Path:
    dest = cache_dir / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{ICT_BASE_URL}/{filename}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} fetching {url}")
        tmp.write_bytes(resp.read())
    tmp.replace(dest)
    return dest


def _parse_neutral_obj(obj_path: Path) -> tuple[np.ndarray, dict[str, list[list[int]]]]:
    verts: list[list[float]] = []
    faces_by_mat: dict[str, list[list[int]]] = {}
    mat = "default"
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("usemtl "):
                mat = line.split()[1].strip()
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                faces_by_mat.setdefault(mat, []).append(idx)
    return np.asarray(verts, dtype=np.float64), faces_by_mat


def _parse_obj_vertices(obj_path: Path, count: int) -> np.ndarray:
    verts: list[list[float]] = []
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(verts) == count:
                    break
    arr = np.asarray(verts, dtype=np.float64)
    if arr.shape != (count, 3):
        raise ValueError(f"{obj_path.name} expected at least {count} vertices, got {arr.shape}")
    return arr


def _triangulate_outer_faces(faces_by_mat: dict[str, list[list[int]]], limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Return triangulated outer head+neck faces and boolean face-material mask."""
    tris: list[list[int]] = []
    is_face_tri: list[bool] = []
    for mat_name in ("M_Face", "M_BackHead"):
        for poly in faces_by_mat.get(mat_name, []):
            if any(v >= limit for v in poly):
                continue
            if len(poly) == 3:
                tris.append(poly)
                is_face_tri.append(mat_name == "M_Face")
            elif len(poly) == 4:
                a, b, c, d = poly
                tris.append([a, b, c])
                tris.append([a, c, d])
                is_face_tri.append(mat_name == "M_Face")
                is_face_tri.append(mat_name == "M_Face")
            else:
                for k in range(1, len(poly) - 1):
                    tris.append([poly[0], poly[k], poly[k + 1]])
                    is_face_tri.append(mat_name == "M_Face")
    faces = np.asarray(tris, dtype=np.int32)
    return faces, np.asarray(is_face_tri, dtype=bool)


def _compute_eye_keepout_spheres(
    verts_mm: np.ndarray, faces_by_mat: dict[str, list[list[int]]], origin_mm: np.ndarray
) -> np.ndarray:
    spheres = []
    for mat in ("M_ScleraRight", "M_ScleraLeft"):  # keep [left_eye, right_eye] order explicitly below
        used = sorted({i for f in faces_by_mat[mat] for i in f})
        pts = verts_mm[used] - origin_mm
        center = pts.mean(axis=0)
        radius = float(np.quantile(np.linalg.norm(pts - center, axis=1), 0.95)) + 3.0
        spheres.append([float(center[0]), float(center[1]), float(center[2]), radius])
    # Return [left_eye (x>0), right_eye (x<0)]
    s_right, s_left = spheres
    if s_left[0] < s_right[0]:
        s_left, s_right = s_right, s_left
    return np.asarray([s_left, s_right], dtype=np.float32)


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c0, c1 = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - c0, dst - c1
    u, s, vt = np.linalg.svd((a.T @ b) / len(src))
    sign = np.ones(3)
    if np.linalg.det(vt.T @ u.T) < 0:
        sign[-1] = -1.0
    R = (vt.T * sign) @ u.T
    scale = float((s @ sign) / np.mean(np.sum(a * a, axis=1)))
    return R, c1 - scale * (R @ c0), scale


def _project_mp468_to_surface(
    v_mm: np.ndarray, faces: np.ndarray, face_vert_mask: np.ndarray, ibug68: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align MediaPipe 468 canonical points onto ICT face and store exact triangle barycentrics."""
    # Shared landmark pairs: (MediaPipe index, iBUG68 index)
    pairs = [
        (1, 30),     # nose tip
        (33, 36),    # right eye outer
        (133, 39),   # right eye inner
        (362, 42),   # left eye inner
        (263, 45),   # left eye outer
        (61, 48),    # mouth right
        (291, 54),   # mouth left
        (152, 8),    # chin
        (234, 0),    # right temple/cheek
        (454, 16),   # left temple/cheek
    ]
    mp_pts = np.asarray([CANONICAL_MM_GENERIC[m] for m, _ in pairs], dtype=np.float64)
    ict_pts = np.asarray([v_mm[ibug68[i]] for _, i in pairs], dtype=np.float64)
    # Sanity check mouth corner sign conventions before fitting
    if ict_pts[5, 0] >= ict_pts[6, 0]:
        raise RuntimeError(f"Unexpected iBUG68 mouth L/R X signs: {ict_pts[5]} vs {ict_pts[6]}")

    R, t, scale = _umeyama_similarity(mp_pts, ict_pts)
    mp_aligned = (CANONICAL_MM_GENERIC.astype(np.float64) * scale) @ R.T + t

    # Restrict projection targets to front M_Face triangles so eyes/lips don't snap onto back of head
    front_face_mask = np.all(face_vert_mask[faces], axis=1)
    front_face_indices = np.flatnonzero(front_face_mask)
    front_faces = faces[front_face_indices]
    tri_centroids = v_mm[front_faces].mean(axis=1)
    _, cand_tris = cKDTree(tri_centroids).query(mp_aligned, k=min(24, len(front_faces)))

    best_tri = np.zeros(len(mp_aligned), dtype=np.int32)
    best_bary = np.zeros((len(mp_aligned), 3), dtype=np.float32)
    best_dists = np.full(len(mp_aligned), np.inf, dtype=np.float64)

    for q_idx, p in enumerate(mp_aligned):
        for local_t in cand_tris[q_idx]:
            f_idx = int(front_face_indices[int(local_t)])
            a, b, c = v_mm[faces[f_idx]]
            ab, ac, ap = b - a, c - a, p - a
            d1, d2 = float(ab @ ap), float(ac @ ap)
            if d1 <= 0.0 and d2 <= 0.0:
                u, v, w = 1.0, 0.0, 0.0
            else:
                bp = p - b
                d3, d4 = float(ab @ bp), float(ac @ bp)
                if d3 >= 0.0 and d4 <= d3:
                    u, v, w = 0.0, 1.0, 0.0
                else:
                    vc = d1 * d4 - d3 * d2
                    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                        v = d1 / max(d1 - d3, 1e-12)
                        u, w = 1.0 - v, 0.0
                    else:
                        cp = p - c
                        d5, d6 = float(ab @ cp), float(ac @ cp)
                        if d6 >= 0.0 and d5 <= d6:
                            u, v, w = 0.0, 0.0, 1.0
                        else:
                            vb = d5 * d2 - d1 * d6
                            if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                                w = d2 / max(d2 - d6, 1e-12)
                                u, v = 1.0 - w, 0.0
                            else:
                                va = d3 * d6 - d5 * d4
                                if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                                    w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
                                    v, u = 1.0 - w, 0.0
                                else:
                                    denom = 1.0 / max(va + vb + vc, 1e-12)
                                    v = vb * denom
                                    w = vc * denom
                                    u = 1.0 - v - w
            proj = u * a + v * b + w * c
            dist = float(np.linalg.norm(p - proj))
            if dist < best_dists[q_idx]:
                best_dists[q_idx] = dist
                best_tri[q_idx] = f_idx
                best_bary[q_idx] = (u, v, w)

    reproj = np.einsum("ij,ijk->ik", best_bary, v_mm[faces[best_tri]])
    mean_dist = float(np.mean(best_dists))
    if mean_dist > 5.0:
        raise RuntimeError(f"MP468 projection error too large: {mean_dist:.2f} mm")
    return best_tri, best_bary, float(np.linalg.norm(reproj - mp_aligned, axis=1).mean())


def _select_anchor(v_mm: np.ndarray, mask: np.ndarray, score: np.ndarray) -> int:
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        raise RuntimeError("Empty candidate mask while picking anatomical anchor")
    return int(candidates[int(np.argmax(score[candidates]))])


def _build_anchors_and_regions(
    v_mm: np.ndarray, ibug68: np.ndarray, eye_spheres: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    n_verts = len(v_mm)
    x, y, z = v_mm[:, 0], v_mm[:, 1], v_mm[:, 2]

    chin_y = float(v_mm[ibug68[8], 1])
    eye_y = float(0.5 * (v_mm[ibug68[36], 1] + v_mm[ibug68[45], 1]))
    nose_z = float(v_mm[ibug68[30], 2])
    eye_z = float(0.5 * (v_mm[ibug68[36], 2] + v_mm[ibug68[45], 2]))

    neck_band = (y < chin_y - 35.0) & (y > chin_y - 95.0)
    anchors: dict[str, int] = {
        "nose_tip": int(ibug68[30]),
        "right_eye_outer": int(ibug68[36]),
        "right_eye_inner": int(ibug68[39]),
        "left_eye_inner": int(ibug68[42]),
        "left_eye_outer": int(ibug68[45]),
        "mouth_right": int(ibug68[48]),
        "mouth_left": int(ibug68[54]),
        "chin_menton": int(ibug68[8]),
        "right_gonion": int(ibug68[4]),
        "left_gonion": int(ibug68[12]),
        "left_ear_helix": _select_anchor(v_mm, (x > 72.0) & (y > -35.0) & (y < 65.0) & (z < eye_z - 35.0), x),
        "right_ear_helix": _select_anchor(v_mm, (x < -72.0) & (y > -35.0) & (y < 65.0) & (z < eye_z - 35.0), -x),
        "left_ear_tragus": _select_anchor(v_mm, (x > 70.0) & (y > -20.0) & (y < 35.0) & (z < eye_z - 35.0), z + 0.25 * x),
        "right_ear_tragus": _select_anchor(v_mm, (x < -70.0) & (y > -20.0) & (y < 35.0) & (z < eye_z - 35.0), z - 0.25 * x),
        "forehead_center": _select_anchor(v_mm, (np.abs(x) < 12.0) & (y > eye_y + 20.0) & (y < eye_y + 65.0), z - np.abs(x)),
        "crown": _select_anchor(v_mm, np.ones(n_verts, dtype=bool), y - 0.1 * np.abs(x)),
        "occiput": _select_anchor(v_mm, (y > -30.0) & (y < 75.0), -z - 0.2 * np.abs(x)),
        "neck_front": _select_anchor(v_mm, neck_band & (np.abs(x) < 25.0), z - 0.5 * np.abs(x)),
        "neck_left": _select_anchor(v_mm, neck_band & (x > 25.0), x - 0.3 * np.abs(y - (chin_y - 60.0))),
        "neck_right": _select_anchor(v_mm, neck_band & (x < -25.0), -x - 0.3 * np.abs(y - (chin_y - 60.0))),
        "neck_back": _select_anchor(v_mm, neck_band & (np.abs(x) < 25.0), -z - 0.5 * np.abs(x)),
    }

    # Semantic region labels (uint8):
    # 0=face_front, 1=forehead, 2=cheek_left, 3=cheek_right, 4=jaw_chin,
    # 5=ear_left, 6=ear_right, 7=cranium_back, 8=neck, 9=eye_keepout_left, 10=eye_keepout_right
    regions = np.zeros(n_verts, dtype=np.uint8)
    back_mask = z < (eye_z - 90.0)
    regions[back_mask] = 7
    neck_cut_y = chin_y - 16.0 + 0.18 * np.maximum(0.0, -z - 120.0)
    neck_mask = y < neck_cut_y
    regions[neck_mask] = 8
    ear_l_mask = (~neck_mask) & (x > 70.0) & (y > -35.0) & (y < 62.0) & (z < eye_z - 35.0)
    ear_r_mask = (~neck_mask) & (x < -70.0) & (y > -35.0) & (y < 62.0) & (z < eye_z - 35.0)
    regions[ear_l_mask] = 5
    regions[ear_r_mask] = 6
    forehead_mask = (~neck_mask) & (~back_mask) & (y > eye_y + 12.0) & (z > eye_z - 55.0)
    regions[forehead_mask] = 1
    jaw_mask = (~neck_mask) & (~ear_l_mask) & (~ear_r_mask) & (y < -28.0) & (z > eye_z - 75.0)
    regions[jaw_mask] = 4
    cheek_l_mask = (~neck_mask) & (~ear_l_mask) & (~forehead_mask) & (~jaw_mask) & (x > 34.0) & (z > eye_z - 65.0) & (z <= nose_z - 25.0)
    cheek_r_mask = (~neck_mask) & (~ear_r_mask) & (~forehead_mask) & (~jaw_mask) & (x < -34.0) & (z > eye_z - 65.0) & (z <= nose_z - 25.0)
    regions[cheek_l_mask] = 2
    regions[cheek_r_mask] = 3
    d_eye_l = np.linalg.norm(v_mm - eye_spheres[0, :3], axis=1)
    d_eye_r = np.linalg.norm(v_mm - eye_spheres[1, :3], axis=1)
    regions[(d_eye_l < eye_spheres[0, 3] + 8.0) & (z > eye_z - 10.0)] = 9
    regions[(d_eye_r < eye_spheres[1, 3] + 8.0) & (z > eye_z - 10.0)] = 10
    return regions, anchors


def _build_5joint_rig(v_mm: np.ndarray, anchors: dict[str, int], eye_spheres: np.ndarray):
    """Create FLAME-compatible 5-joint LBS rig: 0=root, 1=neck, 2=jaw, 3=left_eye, 4=right_eye."""
    n_verts = len(v_mm)
    chin = v_mm[anchors["chin_menton"]]
    neck_mid = 0.5 * (v_mm[anchors["neck_front"]] + v_mm[anchors["neck_back"]])
    root_pos = np.array([0.0, 15.0, float(neck_mid[2])], dtype=np.float64)
    neck_pos = np.array([0.0, float(neck_mid[1]) + 15.0, float(neck_mid[2])], dtype=np.float64)
    jaw_pos = np.array([0.0, float(v_mm[anchors["left_ear_tragus"], 1]) - 15.0, float(v_mm[anchors["left_ear_tragus"], 2]) + 15.0], dtype=np.float64)
    eye_l_pos = eye_spheres[0, :3].astype(np.float64)
    eye_r_pos = eye_spheres[1, :3].astype(np.float64)
    joints = np.vstack([root_pos, neck_pos, jaw_pos, eye_l_pos, eye_r_pos])

    kintree = np.array([[-1, 0, 1, 1, 1], [0, 1, 2, 3, 4]], dtype=np.int32)

    y, z, x = v_mm[:, 1], v_mm[:, 2], v_mm[:, 0]
    neck_transition_y = neck_pos[1] + 0.12 * (-z - 110.0)
    w_skull = 1.0 / (1.0 + np.exp(-(y - neck_transition_y) / 14.0))
    w_root = 1.0 - w_skull

    mouth_y = 0.5 * (v_mm[anchors["mouth_left"], 1] + v_mm[anchors["mouth_right"], 1])
    jaw_z = 0.5 * (v_mm[anchors["left_gonion"], 2] + v_mm[anchors["right_gonion"], 2])
    in_jaw_y = 1.0 / (1.0 + np.exp((y - (mouth_y - 10.0)) / 8.0))
    above_neck = 1.0 / (1.0 + np.exp(-(y - (chin[1] - 25.0)) / 10.0))
    in_jaw_z = 1.0 / (1.0 + np.exp(-(z - (jaw_z - 5.0)) / 10.0))
    in_jaw_x = np.exp(-0.5 * (x / 52.0) ** 4)
    raw_jaw = np.clip(w_skull * in_jaw_y * above_neck * in_jaw_z * in_jaw_x * 0.85, 0.0, 0.85)

    lbs_weights = np.zeros((n_verts, 5), dtype=np.float32)
    lbs_weights[:, 0] = w_root.astype(np.float32)
    lbs_weights[:, 2] = raw_jaw.astype(np.float32)
    lbs_weights[:, 1] = np.maximum(0.0, w_skull - raw_jaw).astype(np.float32)
    lbs_weights /= np.sum(lbs_weights, axis=1, keepdims=True)

    # Bilinear/bilateral surface regressors placing interior joints at exact anatomical axes
    j_reg = np.zeros((5, n_verts), dtype=np.float32)
    j_reg[0, [anchors["neck_front"], anchors["neck_back"], anchors["neck_left"], anchors["neck_right"]]] = 0.25
    j_reg[1, [anchors["neck_front"], anchors["neck_back"], anchors["left_gonion"], anchors["right_gonion"]]] = 0.25
    j_reg[2, [anchors["left_ear_tragus"], anchors["right_ear_tragus"]]] = 0.50
    j_reg[3, [anchors["left_eye_inner"], anchors["left_eye_outer"]]] = 0.45
    j_reg[3, anchors["left_ear_tragus"]] = 0.10
    j_reg[4, [anchors["right_eye_inner"], anchors["right_eye_outer"]]] = 0.45
    j_reg[4, anchors["right_ear_tragus"]] = 0.10
    joints = (j_reg @ v_mm).astype(np.float64)

    return joints.astype(np.float32), j_reg, lbs_weights, kintree


def build_basis(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    num_modes: int = 24,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed_files = ["generic_neutral_mesh.obj", "vertex_indices.json"] + [
        f"identity{i:03d}.obj" for i in range(num_modes)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda fn: _download_if_missing(fn, cache_dir), needed_files))
    neutral_path, vi_path = paths[0], paths[1]
    id_paths = paths[2:]

    verts_cm, faces_by_mat = _parse_neutral_obj(neutral_path)
    vi = json.loads(vi_path.read_text(encoding="utf-8"))
    ibug68 = np.asarray(vi["idx_to_landmark_verts"], dtype=np.int32)
    if ibug68.shape != (68,) or int(ibug68.max()) >= OUTER_VERTEX_LIMIT:
        raise RuntimeError(f"Unexpected ICT-FaceKit iBUG68 indices: max={ibug68.max()}")

    verts_mm_raw = verts_cm * 10.0  # ICT-FaceKit is authored in cm -> convert strictly to mm
    nose_idx = int(ibug68[30])
    origin_mm = verts_mm_raw[nose_idx].copy()

    outer_mm = (verts_mm_raw[:OUTER_VERTEX_LIMIT] - origin_mm).astype(np.float64)
    faces, is_face_tri = _triangulate_outer_faces(faces_by_mat, OUTER_VERTEX_LIMIT)
    eye_spheres = _compute_eye_keepout_spheres(verts_mm_raw, faces_by_mat, origin_mm)

    # Verify scale & axis contract
    eye_span = float(np.linalg.norm(outer_mm[ibug68[36]] - outer_mm[ibug68[45]]))
    v_span = float(outer_mm[:, 1].max() - outer_mm[:, 1].min())
    if not (65.0 <= eye_span <= 115.0) or v_span < 220.0:
        raise RuntimeError(f"Unexpected outer mesh scale: eye_span={eye_span:.2f} mm, height={v_span:.2f} mm")
    if outer_mm[ibug68[45], 0] <= 0.0 or outer_mm[ibug68[36], 0] >= 0.0:
        raise RuntimeError("Left/right eye X sign convention mismatch")

    # Build identity PCA shape basis (all vertices translated by same neutral origin or per-identity nose tip)
    shapedirs = np.zeros((OUTER_VERTEX_LIMIT, 3, num_modes), dtype=np.float32)
    for k, id_path in enumerate(id_paths):
        v_id_mm = _parse_obj_vertices(id_path, OUTER_VERTEX_LIMIT) * 10.0
        # Keep nose tip centered at [0, 0, 0] for consistent canonical alignment
        v_id_centered = v_id_mm - v_id_mm[nose_idx]
        shapedirs[:, :, k] = (v_id_centered - outer_mm).astype(np.float32)

    face_vert_mask = np.zeros(OUTER_VERTEX_LIMIT, dtype=bool)
    face_vert_mask[:9409] = True
    mp468_tri_idx, mp468_bary, mp468_err = _project_mp468_to_surface(outer_mm, faces, face_vert_mask, ibug68)

    # Verify projected MP468 canonical frame passes validate_canonical_frame
    mp468_pts = np.einsum("ij,ijk->ik", mp468_bary, outer_mm[faces[mp468_tri_idx]])
    mp468_pts = (mp468_pts - mp468_pts[NOSE_TIP_IDX]).astype(np.float32)
    frame_ok = validate_canonical_frame(mp468_pts)
    if not frame_ok["ok"]:
        raise RuntimeError(f"Mapped MP468 failed canonical validation: {frame_ok['errors']}")

    region_labels, anchors = _build_anchors_and_regions(outer_mm, ibug68, eye_spheres)
    joints_mm, j_reg, lbs_weights, kintree = _build_5joint_rig(outer_mm, anchors, eye_spheres)

    anchor_names = np.asarray(list(anchors.keys()))
    anchor_indices = np.asarray(list(anchors.values()), dtype=np.int32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_out,
        name=np.asarray("ict_head_neck_v1"),
        topology=np.asarray("ict_head_neck"),
        v_template_mm=outer_mm.astype(np.float32),
        faces=faces.astype(np.int32),
        shapedirs=shapedirs,
        joints_template_mm=joints_mm,
        J_regressor=j_reg,
        lbs_weights=lbs_weights,
        kintree_table=kintree,
        region_labels=region_labels,
        anchor_names=anchor_names,
        anchor_indices=anchor_indices,
        ibug68_idx=ibug68,
        mp468_tri_idx=mp468_tri_idx,
        mp468_bary=mp468_bary,
        eye_keepout_spheres_mm=eye_spheres,
        is_face_tri=is_face_tri,
    )
    tmp_out.replace(output_path)

    sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
    summary = {
        "output": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "sha256": sha,
        "vertices": int(OUTER_VERTEX_LIMIT),
        "faces": int(len(faces)),
        "shape_modes": int(num_modes),
        "eye_span_mm": round(eye_span, 3),
        "height_mm": round(v_span, 3),
        "bbox_min_mm": np.round(outer_mm.min(axis=0), 2).tolist(),
        "bbox_max_mm": np.round(outer_mm.max(axis=0), 2).tolist(),
        "mp468_surface_fit_mean_mm": round(mp468_err, 3),
        "eye_keepout_spheres_mm": np.round(eye_spheres, 2).tolist(),
        "region_counts": {int(r): int((region_labels == r).sum()) for r in np.unique(region_labels)},
        "anchors_mm": {k: np.round(outer_mm[v], 2).tolist() for k, v in anchors.items()},
    }
    print(json.dumps(summary, indent=2))
    return output_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--modes", type=int, default=24)
    args = ap.parse_args()
    build_basis(args.output, args.cache_dir, args.modes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
