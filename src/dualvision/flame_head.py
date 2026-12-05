"""Pure-NumPy FLAME-compatible full head+ears+neck parametric & LBS model engine.

Zero PyTorch, zero chumpy, and zero Open3D runtime dependencies so the forward
kinematics, profile evaluation, and Gauss-Newton enrollment kernels map directly
to Route 1 on-device RV1126B deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import pickle
import struct
from typing import Any
import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .canonical_assets import CANONICAL_MM_GENERIC, NOSE_TIP_IDX, validate_canonical_frame

DEFAULT_HEAD_BASIS_PATH = Path(__file__).resolve().parents[2] / "assets/models/ict_head_neck_basis.npz"
EDGE_PROFILE_MAGIC = b"DVHP"
EDGE_PROFILE_VERSION = 1
EDGE_ANCHOR_NAMES: tuple[str, ...] = (
    "nose_tip",
    "left_eye_outer",
    "right_eye_outer",
    "left_eye_inner",
    "right_eye_inner",
    "chin_menton",
    "mouth_left",
    "mouth_right",
    "left_gonion",
    "right_gonion",
    "left_ear_helix",
    "right_ear_helix",
    "left_ear_tragus",
    "right_ear_tragus",
    "forehead_center",
    "crown",
    "occiput",
    "neck_front",
    "neck_left",
    "neck_right",
    "neck_back",
)
_EDGE_HEADER_STRUCT = struct.Struct("<4s7I32s")
EDGE_BASIS_MAGIC = b"DVHB"
EDGE_BASIS_VERSION = 1
_EDGE_BASIS_HEADER_STRUCT = struct.Struct("<4s11I16s")

REGION_NAMES: dict[int, str] = {
    0: "face_front",
    1: "forehead",
    2: "cheek_left",
    3: "cheek_right",
    4: "jaw_chin",
    5: "ear_left",
    6: "ear_right",
    7: "cranium_back",
    8: "neck",
    9: "eye_keepout_left",
    10: "eye_keepout_right",
}


class _ChumpyStub:
    """Minimal unpickling proxy for chumpy objects inside official FLAME .pkl files."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._data: Any = None
        if args:
            self._data = args[0]

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            for key in ("x", "r", "a", "_data"):
                if key in state and state[key] is not None:
                    self._data = state[key]
                    return
            self._data = state
        elif isinstance(state, (tuple, list)) and state:
            self._data = state[0]
        else:
            self._data = state

    def to_array(self) -> np.ndarray:
        val = self._data
        while isinstance(val, _ChumpyStub):
            val = val.to_array()
        return np.asarray(val)


class _FlameSafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy"):
            return _ChumpyStub
        return super().find_class(module, name)


def _unwrap_array(value: Any) -> np.ndarray:
    if isinstance(value, _ChumpyStub):
        return value.to_array()
    if hasattr(value, "toarray"):
        return np.asarray(value.toarray())
    return np.asarray(value)


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    if float(np.dot(rv, rv)) < 1e-16:
        return np.eye(3, dtype=np.float64)
    R, _ = cv2.Rodrigues(rv)
    return R


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute per-vertex area-weighted unit outward normals."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    vert_n = np.zeros_like(v)
    np.add.at(vert_n, f[:, 0], face_n)
    np.add.at(vert_n, f[:, 1], face_n)
    np.add.at(vert_n, f[:, 2], face_n)
    norms = np.linalg.norm(vert_n, axis=1, keepdims=True)
    return np.divide(vert_n, np.maximum(norms, 1e-8), out=np.zeros_like(vert_n), where=norms > 0).astype(np.float32)


@dataclass(frozen=True)
class HeadBasis:
    """Parametric full head+ears+neck basis with 5-joint LBS rig and anatomical anchors."""

    name: str
    topology: str
    v_template_mm: np.ndarray
    faces: np.ndarray
    shapedirs: np.ndarray
    joints_template_mm: np.ndarray
    J_regressor: np.ndarray
    lbs_weights: np.ndarray
    kintree_table: np.ndarray
    region_labels: np.ndarray
    profile_anchors: dict[str, int]
    ibug68_idx: np.ndarray | None
    mp468_tri_idx: np.ndarray | None
    mp468_bary: np.ndarray | None
    eye_keepout_spheres_mm: np.ndarray
    is_face_tri: np.ndarray | None = None

    @property
    def num_vertices(self) -> int:
        return int(self.v_template_mm.shape[0])

    @property
    def num_shape_modes(self) -> int:
        return int(self.shapedirs.shape[2])


@dataclass(frozen=True)
class EvaluatedHead:
    """Evaluated articulated head+neck geometry in head-local and camera frames."""

    vertices_head_mm: np.ndarray
    vertices_cam_mm: np.ndarray
    joints_head_mm: np.ndarray
    joints_cam_mm: np.ndarray
    canonical_mm_468: np.ndarray
    anchors_head_mm: dict[str, np.ndarray]
    anchors_cam_mm: dict[str, np.ndarray]
    eye_keepout_head_mm: np.ndarray
    eye_keepout_cam_mm: np.ndarray


@dataclass(frozen=True)
class PersonalizedHeadProfile:
    """Compact user-specific head+ears+neck model (< 400 KB) for edge 30 FPS tracking."""

    name: str
    topology: str
    subject_id: str
    v_personalized_mm: np.ndarray
    faces: np.ndarray
    joints_mm: np.ndarray
    lbs_weights: np.ndarray
    kintree_table: np.ndarray
    region_labels: np.ndarray
    profile_anchors: dict[str, int]
    ibug68_idx: np.ndarray | None
    mp468_tri_idx: np.ndarray | None
    mp468_bary: np.ndarray | None
    canonical_mm_468: np.ndarray
    eye_keepout_spheres_mm: np.ndarray
    beta: np.ndarray
    vertex_normals_mm: np.ndarray

    @property
    def num_vertices(self) -> int:
        return int(self.v_personalized_mm.shape[0])


def _extract_mp468_from_mesh(
    vertices_mm: np.ndarray,
    faces: np.ndarray,
    mp468_tri_idx: np.ndarray | None,
    mp468_bary: np.ndarray | None,
) -> np.ndarray:
    if mp468_tri_idx is None or mp468_bary is None:
        pts = CANONICAL_MM_GENERIC.astype(np.float32).copy()
        return pts
    tri_verts = vertices_mm[faces[mp468_tri_idx]]
    pts = np.einsum("ij,ijk->ik", mp468_bary, tri_verts).astype(np.float64)
    pts = pts - pts[NOSE_TIP_IDX]
    return pts.astype(np.float32)


def _apply_5joint_lbs(
    v_shaped: np.ndarray,
    joints: np.ndarray,
    lbs_weights: np.ndarray,
    kintree_table: np.ndarray,
    neck_rotvec: np.ndarray | None = None,
    jaw_rotvec: np.ndarray | None = None,
    left_eye_rotvec: np.ndarray | None = None,
    right_eye_rotvec: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply FLAME 5-joint forward kinematics + linear blend skinning."""
    local_rotvecs = [
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64) if neck_rotvec is None else np.asarray(neck_rotvec, np.float64).reshape(3),
        np.zeros(3, dtype=np.float64) if jaw_rotvec is None else np.asarray(jaw_rotvec, np.float64).reshape(3),
        np.zeros(3, dtype=np.float64) if left_eye_rotvec is None else np.asarray(left_eye_rotvec, np.float64).reshape(3),
        np.zeros(3, dtype=np.float64) if right_eye_rotvec is None else np.asarray(right_eye_rotvec, np.float64).reshape(3),
    ]
    n_joints = min(5, int(joints.shape[0]))
    parents = kintree_table[0]

    transforms = np.zeros((n_joints, 4, 4), dtype=np.float64)
    for j in range(n_joints):
        Rj = _rodrigues(local_rotvecs[j])
        p = int(parents[j])
        if j == 0 or p < 0 or p >= j:
            T_rel = np.eye(4, dtype=np.float64)
            T_rel[:3, :3] = Rj
            T_rel[:3, 3] = joints[j]
            transforms[j] = T_rel
        else:
            T_rel = np.eye(4, dtype=np.float64)
            T_rel[:3, :3] = Rj
            T_rel[:3, 3] = joints[j] - joints[p]
            transforms[j] = transforms[p] @ T_rel

    joints_posed = transforms[:, :3, 3].copy()
    # Subtract rest-pose joint offset per SMPL/FLAME LBS convention
    skin_mats = np.zeros_like(transforms)
    for j in range(n_joints):
        T_inv = np.eye(4, dtype=np.float64)
        T_inv[:3, 3] = -joints[j]
        skin_mats[j] = transforms[j] @ T_inv

    W = np.asarray(lbs_weights[:, :n_joints], dtype=np.float64)
    blended = np.einsum("vj,jkl->vkl", W, skin_mats)
    v_hom = np.column_stack((v_shaped, np.ones(len(v_shaped), dtype=np.float64)))
    v_posed = np.einsum("vkl,vl->vk", blended, v_hom)[:, :3]
    return v_posed, joints_posed


def evaluate_head(
    basis: HeadBasis,
    *,
    beta: np.ndarray | None = None,
    R: np.ndarray | None = None,
    t_mm: np.ndarray | None = None,
    neck_rotvec: np.ndarray | None = None,
    jaw_rotvec: np.ndarray | None = None,
) -> EvaluatedHead:
    """Evaluate parametric head+neck geometry for shape ``beta`` and optional articulation/pose."""
    v = basis.v_template_mm.astype(np.float64).copy()
    if beta is not None:
        b = np.asarray(beta, dtype=np.float64).reshape(-1)
        k = min(len(b), basis.num_shape_modes)
        if k > 0:
            v = v + np.tensordot(basis.shapedirs[:, :, :k].astype(np.float64), b[:k], axes=([2], [0]))

    joints = (basis.J_regressor.astype(np.float64) @ v) if basis.J_regressor.shape[1] == len(v) else basis.joints_template_mm.astype(np.float64)
    v_head, joints_head = _apply_5joint_lbs(
        v, joints, basis.lbs_weights, basis.kintree_table,
        neck_rotvec=neck_rotvec, jaw_rotvec=jaw_rotvec,
    )

    # Keep the skull fixed in canonical axes so (R, t_mm) always represents the true
    # 6DoF skull pose while neck_rotvec articulates the lower neck relative to the skull.
    if neck_rotvec is not None:
        R_neck_inv = _rodrigues(-np.asarray(neck_rotvec, dtype=np.float64).reshape(3))
        v_head = v_head @ R_neck_inv.T
        joints_head = joints_head @ R_neck_inv.T

    nose_idx = basis.profile_anchors.get("nose_tip")
    if nose_idx is not None and 0 <= nose_idx < len(v_head):
        shift = v_head[nose_idx].copy()
        v_head = v_head - shift
        joints_head = joints_head - shift
    else:
        shift = np.zeros(3, dtype=np.float64)

    # Keep eye keepout spheres coupled with head joints (joints 3 and 4)
    spheres_head = basis.eye_keepout_spheres_mm.astype(np.float64).copy()
    if len(joints_head) >= 5:
        spheres_head[0, :3] = joints_head[3]
        spheres_head[1, :3] = joints_head[4]
    else:
        spheres_head[:, :3] -= shift

    R_mat = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)
    t_vec = np.zeros(3, dtype=np.float64) if t_mm is None else np.asarray(t_mm, dtype=np.float64).reshape(3)

    v_cam = v_head @ R_mat.T + t_vec
    joints_cam = joints_head @ R_mat.T + t_vec
    spheres_cam = spheres_head.copy()
    spheres_cam[:, :3] = spheres_head[:, :3] @ R_mat.T + t_vec

    canonical_468 = _extract_mp468_from_mesh(v_head, basis.faces, basis.mp468_tri_idx, basis.mp468_bary)
    anchors_head = {k: v_head[idx].astype(np.float32) for k, idx in basis.profile_anchors.items()}
    anchors_cam = {k: v_cam[idx].astype(np.float32) for k, idx in basis.profile_anchors.items()}

    return EvaluatedHead(
        vertices_head_mm=v_head.astype(np.float32),
        vertices_cam_mm=v_cam.astype(np.float32),
        joints_head_mm=joints_head.astype(np.float32),
        joints_cam_mm=joints_cam.astype(np.float32),
        canonical_mm_468=canonical_468,
        anchors_head_mm=anchors_head,
        anchors_cam_mm=anchors_cam,
        eye_keepout_head_mm=spheres_head.astype(np.float32),
        eye_keepout_cam_mm=spheres_cam.astype(np.float32),
    )


def evaluate_profile(
    profile: PersonalizedHeadProfile,
    *,
    R: np.ndarray | None = None,
    t_mm: np.ndarray | None = None,
    neck_rotvec: np.ndarray | None = None,
    jaw_rotvec: np.ndarray | None = None,
) -> EvaluatedHead:
    """Fast edge forward pass using a pre-fitted PersonalizedHeadProfile."""
    v = profile.v_personalized_mm.astype(np.float64)
    joints = profile.joints_mm.astype(np.float64)
    v_head, joints_head = _apply_5joint_lbs(
        v, joints, profile.lbs_weights, profile.kintree_table,
        neck_rotvec=neck_rotvec, jaw_rotvec=jaw_rotvec,
    )
    if neck_rotvec is not None:
        R_neck_inv = _rodrigues(-np.asarray(neck_rotvec, dtype=np.float64).reshape(3))
        v_head = v_head @ R_neck_inv.T
        joints_head = joints_head @ R_neck_inv.T
    nose_idx = profile.profile_anchors.get("nose_tip")
    if nose_idx is not None and 0 <= nose_idx < len(v_head):
        shift = v_head[nose_idx].copy()
        v_head = v_head - shift
        joints_head = joints_head - shift

    spheres_head = profile.eye_keepout_spheres_mm.astype(np.float64).copy()
    if len(joints_head) >= 5:
        spheres_head[0, :3] = joints_head[3]
        spheres_head[1, :3] = joints_head[4]

    R_mat = np.eye(3, dtype=np.float64) if R is None else np.asarray(R, dtype=np.float64)
    t_vec = np.zeros(3, dtype=np.float64) if t_mm is None else np.asarray(t_mm, dtype=np.float64).reshape(3)
    v_cam = v_head @ R_mat.T + t_vec
    joints_cam = joints_head @ R_mat.T + t_vec
    spheres_cam = spheres_head.copy()
    spheres_cam[:, :3] = spheres_head[:, :3] @ R_mat.T + t_vec

    if profile.mp468_tri_idx is not None and profile.mp468_bary is not None:
        canonical_468 = _extract_mp468_from_mesh(v_head, profile.faces, profile.mp468_tri_idx, profile.mp468_bary)
    else:
        canonical_468 = profile.canonical_mm_468

    anchors_head = {k: v_head[idx].astype(np.float32) for k, idx in profile.profile_anchors.items()}
    anchors_cam = {k: v_cam[idx].astype(np.float32) for k, idx in profile.profile_anchors.items()}
    return EvaluatedHead(
        vertices_head_mm=v_head.astype(np.float32),
        vertices_cam_mm=v_cam.astype(np.float32),
        joints_head_mm=joints_head.astype(np.float32),
        joints_cam_mm=joints_cam.astype(np.float32),
        canonical_mm_468=canonical_468,
        anchors_head_mm=anchors_head,
        anchors_cam_mm=anchors_cam,
        eye_keepout_head_mm=spheres_head.astype(np.float32),
        eye_keepout_cam_mm=spheres_cam.astype(np.float32),
    )


def extract_compact_profile(
    basis: HeadBasis,
    beta: np.ndarray,
    *,
    subject_id: str,
) -> PersonalizedHeadProfile:
    """Bake fitted shape beta into a compact (< 400 KB) RV1126B-ready head+neck profile."""
    ev = evaluate_head(basis, beta=beta)
    normals = compute_vertex_normals(ev.vertices_head_mm, basis.faces)
    return PersonalizedHeadProfile(
        name=basis.name,
        topology=basis.topology,
        subject_id=subject_id,
        v_personalized_mm=ev.vertices_head_mm,
        faces=basis.faces.astype(np.int32),
        joints_mm=ev.joints_head_mm,
        lbs_weights=basis.lbs_weights.astype(np.float32),
        kintree_table=basis.kintree_table.astype(np.int32),
        region_labels=basis.region_labels.astype(np.uint8),
        profile_anchors=dict(basis.profile_anchors),
        ibug68_idx=None if basis.ibug68_idx is None else basis.ibug68_idx.astype(np.int32),
        mp468_tri_idx=None if basis.mp468_tri_idx is None else basis.mp468_tri_idx.astype(np.int32),
        mp468_bary=None if basis.mp468_bary is None else basis.mp468_bary.astype(np.float32),
        canonical_mm_468=ev.canonical_mm_468,
        eye_keepout_spheres_mm=ev.eye_keepout_head_mm,
        beta=np.asarray(beta, dtype=np.float32).reshape(-1),
        vertex_normals_mm=normals,
    )


def save_head_profile_npz(profile: PersonalizedHeadProfile, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    anchor_names = np.asarray(list(profile.profile_anchors.keys()))
    anchor_indices = np.asarray(list(profile.profile_anchors.values()), dtype=np.int32)
    payload: dict[str, Any] = {
        "name": np.asarray(profile.name),
        "topology": np.asarray(profile.topology),
        "subject_id": np.asarray(profile.subject_id),
        "v_personalized_mm": profile.v_personalized_mm.astype(np.float32),
        "faces": profile.faces.astype(np.uint16) if len(profile.v_personalized_mm) < 65535 else profile.faces.astype(np.int32),
        "joints_mm": profile.joints_mm.astype(np.float32),
        "lbs_weights": np.clip(np.round(profile.lbs_weights * 65535.0), 0, 65535).astype(np.uint16),
        "kintree_table": profile.kintree_table.astype(np.int16),
        "region_labels": profile.region_labels.astype(np.uint8),
        "anchor_names": anchor_names,
        "anchor_indices": anchor_indices,
        "canonical_mm_468": profile.canonical_mm_468.astype(np.float32),
        "eye_keepout_spheres_mm": profile.eye_keepout_spheres_mm.astype(np.float32),
        "beta": profile.beta.astype(np.float32),
        "vertex_normals_mm": profile.vertex_normals_mm.astype(np.float16),
    }
    if profile.ibug68_idx is not None:
        payload["ibug68_idx"] = profile.ibug68_idx.astype(np.int32)
    if profile.mp468_tri_idx is not None and profile.mp468_bary is not None:
        payload["mp468_tri_idx"] = profile.mp468_tri_idx.astype(np.int32)
        payload["mp468_bary"] = profile.mp468_bary.astype(np.float32)

    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(dest)
    return dest


def load_head_profile_npz(path: str | Path) -> PersonalizedHeadProfile:
    p = Path(path)
    with np.load(p, allow_pickle=False) as d:
        anchor_names = [str(x) for x in d["anchor_names"].tolist()]
        anchor_indices = [int(x) for x in d["anchor_indices"].tolist()]
        lbs_raw = d["lbs_weights"]
        if lbs_raw.dtype == np.uint16:
            lbs = lbs_raw.astype(np.float32) / 65535.0
            lbs /= np.maximum(lbs.sum(axis=1, keepdims=True), 1e-6)
        else:
            lbs = lbs_raw.astype(np.float32)
        return PersonalizedHeadProfile(
            name=str(d["name"].item()),
            topology=str(d["topology"].item()),
            subject_id=str(d["subject_id"].item()),
            v_personalized_mm=d["v_personalized_mm"].astype(np.float32),
            faces=d["faces"].astype(np.int32),
            joints_mm=d["joints_mm"].astype(np.float32),
            lbs_weights=lbs.astype(np.float32),
            kintree_table=d["kintree_table"].astype(np.int32),
            region_labels=d["region_labels"].astype(np.uint8),
            profile_anchors=dict(zip(anchor_names, anchor_indices)),
            ibug68_idx=d["ibug68_idx"].astype(np.int32) if "ibug68_idx" in d else None,
            mp468_tri_idx=d["mp468_tri_idx"].astype(np.int32) if "mp468_tri_idx" in d else None,
            mp468_bary=d["mp468_bary"].astype(np.float32) if "mp468_bary" in d else None,
            canonical_mm_468=d["canonical_mm_468"].astype(np.float32),
            eye_keepout_spheres_mm=d["eye_keepout_spheres_mm"].astype(np.float32),
            beta=d["beta"].astype(np.float32),
            vertex_normals_mm=d["vertex_normals_mm"].astype(np.float32),
        )


def save_head_profile_bin(profile: PersonalizedHeadProfile, path: str | Path) -> Path:
    """Serialize a PersonalizedHeadProfile into the zero-dependency DVHP v1 binary format."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n_verts = int(profile.num_vertices)
    if n_verts <= 0:
        raise ValueError("Cannot serialize empty profile")

    joints = np.asarray(profile.joints_mm, dtype="<f4").reshape(5, 3)
    kintree_parent = np.asarray(profile.kintree_table[0, :5], dtype="<i4").reshape(5)
    spheres = np.asarray(profile.eye_keepout_spheres_mm, dtype="<f4").reshape(2, 4)
    anchor_idx = np.asarray(
        [int(profile.profile_anchors.get(name, -1)) for name in EDGE_ANCHOR_NAMES],
        dtype="<i4",
    ).reshape(len(EDGE_ANCHOR_NAMES))
    canon_468 = np.asarray(profile.canonical_mm_468, dtype="<f4").reshape(468, 3)
    v_pers = np.asarray(profile.v_personalized_mm, dtype="<f4").reshape(n_verts, 3)
    v_norm = np.asarray(profile.vertex_normals_mm, dtype="<f4").reshape(n_verts, 3)
    lbs_w = np.asarray(profile.lbs_weights[:, :5], dtype="<f4").reshape(n_verts, 5)
    reg_lbl = np.asarray(profile.region_labels, dtype="|u1").reshape(n_verts)

    payload = b"".join(
        arr.tobytes(order="C")
        for arr in (
            joints,
            kintree_parent,
            spheres,
            anchor_idx,
            canon_468,
            v_pers,
            v_norm,
            lbs_w,
            reg_lbl,
        )
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    subj_bytes = profile.subject_id.encode("utf-8", errors="ignore")[:32]
    header = _EDGE_HEADER_STRUCT.pack(
        EDGE_PROFILE_MAGIC,
        EDGE_PROFILE_VERSION,
        n_verts,
        5,
        len(EDGE_ANCHOR_NAMES),
        468,
        0,
        crc,
        subj_bytes,
    )
    tmp = dest.with_suffix(".tmp.bin")
    tmp.write_bytes(header + payload)
    tmp.replace(dest)
    return dest


def load_head_profile_bin(path: str | Path) -> dict[str, Any]:
    """Load and CRC-validate a DVHP v1 binary edge head profile."""
    raw = Path(path).read_bytes()
    if len(raw) < _EDGE_HEADER_STRUCT.size:
        raise ValueError(f"DVHP profile truncated ({len(raw)} bytes)")
    magic, version, n_verts, n_joints, n_anchors, n_mp468, flags, crc_expected, subj_raw = _EDGE_HEADER_STRUCT.unpack(
        raw[: _EDGE_HEADER_STRUCT.size]
    )
    if magic != EDGE_PROFILE_MAGIC:
        raise ValueError(f"Invalid DVHP magic: {magic!r}")
    if version != EDGE_PROFILE_VERSION:
        raise ValueError(f"Unsupported DVHP version: {version}")
    if n_joints != 5 or n_anchors != len(EDGE_ANCHOR_NAMES) or n_mp468 != 468 or n_verts <= 0:
        raise ValueError(
            f"Unsupported DVHP dimensions: V={n_verts}, J={n_joints}, A={n_anchors}, MP={n_mp468}"
        )

    payload = raw[_EDGE_HEADER_STRUCT.size :]
    expected_payload = (
        5 * 3 * 4
        + 5 * 4
        + 2 * 4 * 4
        + n_anchors * 4
        + n_mp468 * 3 * 4
        + n_verts * (3 * 4 + 3 * 4 + 5 * 4 + 1)
    )
    if len(payload) != expected_payload:
        raise ValueError(f"DVHP payload size mismatch: got {len(payload)}, expected {expected_payload}")
    crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_actual != crc_expected:
        raise ValueError(f"DVHP CRC-32 mismatch: expected 0x{crc_expected:08x}, got 0x{crc_actual:08x}")

    mv = memoryview(payload)
    off = 0

    def take(count: int, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        dt = np.dtype(dtype)
        nbytes = count * dt.itemsize
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dt).reshape(shape).copy()
        off += nbytes
        return arr

    joints_mm = take(5 * 3, "<f4", (5, 3))
    kintree_parent = take(5, "<i4", (5,))
    eye_spheres = take(2 * 4, "<f4", (2, 4))
    anchor_idx = take(n_anchors, "<i4", (n_anchors,))
    canon_468 = take(n_mp468 * 3, "<f4", (n_mp468, 3))
    v_pers = take(n_verts * 3, "<f4", (n_verts, 3))
    v_norm = take(n_verts * 3, "<f4", (n_verts, 3))
    lbs_w = take(n_verts * 5, "<f4", (n_verts, 5))
    region_labels = take(n_verts, "|u1", (n_verts,))

    profile_anchors = {
        name: int(anchor_idx[i])
        for i, name in enumerate(EDGE_ANCHOR_NAMES)
        if int(anchor_idx[i]) >= 0
    }
    subject_id = subj_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return {
        "version": int(version),
        "subject_id": subject_id,
        "num_vertices": int(n_verts),
        "num_joints": int(n_joints),
        "num_anchors": int(n_anchors),
        "num_mp468": int(n_mp468),
        "flags": int(flags),
        "crc32": int(crc_actual),
        "joints_mm": joints_mm,
        "kintree_parent": kintree_parent,
        "eye_keepout_spheres_mm": eye_spheres,
        "anchor_vertex_idx": anchor_idx,
        "profile_anchors": profile_anchors,
        "canonical_mm_468": canon_468,
        "v_personalized_mm": v_pers,
        "vertex_normals_mm": v_norm,
        "lbs_weights": lbs_w,
        "region_labels": region_labels,
    }


def save_head_basis_bin(basis: HeadBasis, path: str | Path, *, max_shape_modes: int | None = None) -> Path:
    """Serialize HeadBasis into uncompressed CRC-32-verified DVHB v1 binary for on-device enrollment."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n_verts = int(basis.num_vertices)
    n_faces = int(len(basis.faces))
    n_modes = int(basis.num_shape_modes if max_shape_modes is None else min(int(max_shape_modes), basis.num_shape_modes))
    if n_verts <= 0 or n_faces <= 0 or n_modes <= 0:
        raise ValueError("Cannot serialize empty HeadBasis")

    joints = np.asarray(basis.joints_template_mm, dtype="<f4").reshape(5, 3)
    kintree_parent = np.asarray(basis.kintree_table[0, :5], dtype="<i4").reshape(5)
    spheres = np.asarray(basis.eye_keepout_spheres_mm, dtype="<f4").reshape(2, 4)
    anchor_idx = np.asarray(
        [int(basis.profile_anchors.get(name, -1)) for name in EDGE_ANCHOR_NAMES],
        dtype="<i4",
    ).reshape(len(EDGE_ANCHOR_NAMES))

    j_reg = np.asarray(basis.J_regressor, dtype=np.float64)
    nz_r, nz_c = np.nonzero(np.abs(j_reg) > 1e-9)
    j_reg_joint = np.asarray(nz_r, dtype="<i4")
    j_reg_vert = np.asarray(nz_c, dtype="<i4")
    j_reg_weight = np.asarray(j_reg[nz_r, nz_c], dtype="<f4")
    nnz = int(len(j_reg_joint))

    if basis.mp468_tri_idx is not None and basis.mp468_bary is not None:
        mp468_tri = np.asarray(basis.mp468_tri_idx, dtype="<i4").reshape(468)
        mp468_bary = np.asarray(basis.mp468_bary, dtype="<f4").reshape(468, 3)
    else:
        mp468_tri = np.full(468, -1, dtype="<i4")
        mp468_bary = np.zeros((468, 3), dtype="<f4")

    faces = np.asarray(basis.faces, dtype="<i4").reshape(n_faces, 3)
    v_tpl = np.asarray(basis.v_template_mm, dtype="<f4").reshape(n_verts, 3)
    shapedirs = np.asarray(basis.shapedirs[:, :, :n_modes], dtype="<f4").reshape(n_verts, 3, n_modes)
    lbs_w = np.asarray(basis.lbs_weights[:, :5], dtype="<f4").reshape(n_verts, 5)
    reg_lbl = np.asarray(basis.region_labels, dtype="|u1").reshape(n_verts)

    payload = b"".join(
        arr.tobytes(order="C")
        for arr in (
            joints,
            kintree_parent,
            spheres,
            anchor_idx,
            j_reg_joint,
            j_reg_vert,
            j_reg_weight,
            mp468_tri,
            mp468_bary,
            faces,
            v_tpl,
            shapedirs,
            lbs_w,
            reg_lbl,
        )
    )
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    name_bytes = basis.name.encode("utf-8", errors="ignore")[:16]
    header = _EDGE_BASIS_HEADER_STRUCT.pack(
        EDGE_BASIS_MAGIC,
        EDGE_BASIS_VERSION,
        n_verts,
        n_faces,
        n_modes,
        5,
        len(EDGE_ANCHOR_NAMES),
        468,
        nnz,
        0,
        crc,
        0,
        name_bytes,
    )
    tmp = dest.with_suffix(".tmp.dvhb")
    tmp.write_bytes(header + payload)
    tmp.replace(dest)
    return dest


def load_head_basis_bin(path: str | Path) -> dict[str, Any]:
    """Load and CRC-validate a DVHB v1 binary edge head basis."""
    raw = Path(path).read_bytes()
    if len(raw) < _EDGE_BASIS_HEADER_STRUCT.size:
        raise ValueError(f"DVHB basis truncated ({len(raw)} bytes)")
    (
        magic,
        version,
        n_verts,
        n_faces,
        n_modes,
        n_joints,
        n_anchors,
        n_mp468,
        nnz,
        flags,
        crc_expected,
        _reserved,
        name_raw,
    ) = _EDGE_BASIS_HEADER_STRUCT.unpack(raw[: _EDGE_BASIS_HEADER_STRUCT.size])
    if magic != EDGE_BASIS_MAGIC:
        raise ValueError(f"Invalid DVHB magic: {magic!r}")
    if version != EDGE_BASIS_VERSION:
        raise ValueError(f"Unsupported DVHB version: {version}")
    if n_joints != 5 or n_anchors != len(EDGE_ANCHOR_NAMES) or n_mp468 != 468 or min(n_verts, n_faces, n_modes) <= 0:
        raise ValueError(f"Unsupported DVHB dimensions: V={n_verts}, F={n_faces}, K={n_modes}")

    payload = raw[_EDGE_BASIS_HEADER_STRUCT.size :]
    expected_payload = (
        5 * 3 * 4
        + 5 * 4
        + 2 * 4 * 4
        + n_anchors * 4
        + nnz * 12
        + n_mp468 * 4
        + n_mp468 * 3 * 4
        + n_faces * 3 * 4
        + n_verts * 3 * 4
        + n_verts * 3 * n_modes * 4
        + n_verts * 5 * 4
        + n_verts
    )
    if len(payload) != expected_payload:
        raise ValueError(f"DVHB payload size mismatch: got {len(payload)}, expected {expected_payload}")
    crc_actual = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_actual != crc_expected:
        raise ValueError(f"DVHB CRC-32 mismatch: expected 0x{crc_expected:08x}, got 0x{crc_actual:08x}")

    mv = memoryview(payload)
    off = 0

    def take(count: int, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        dt = np.dtype(dtype)
        nbytes = count * dt.itemsize
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dt).reshape(shape).copy()
        off += nbytes
        return arr

    joints_tpl = take(5 * 3, "<f4", (5, 3))
    kintree_parent = take(5, "<i4", (5,))
    eye_spheres = take(2 * 4, "<f4", (2, 4))
    anchor_idx = take(n_anchors, "<i4", (n_anchors,))
    j_joint = take(nnz, "<i4", (nnz,))
    j_vert = take(nnz, "<i4", (nnz,))
    j_weight = take(nnz, "<f4", (nnz,))
    mp468_tri = take(n_mp468, "<i4", (n_mp468,))
    mp468_bary = take(n_mp468 * 3, "<f4", (n_mp468, 3))
    faces = take(n_faces * 3, "<i4", (n_faces, 3))
    v_tpl = take(n_verts * 3, "<f4", (n_verts, 3))
    shapedirs = take(n_verts * 3 * n_modes, "<f4", (n_verts, 3, n_modes))
    lbs_w = take(n_verts * 5, "<f4", (n_verts, 5))
    region_labels = take(n_verts, "|u1", (n_verts,))

    j_reg = np.zeros((5, n_verts), dtype=np.float32)
    if nnz > 0:
        j_reg[j_joint, j_vert] = j_weight
    return {
        "name": name_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace"),
        "version": int(version),
        "num_vertices": int(n_verts),
        "num_faces": int(n_faces),
        "num_shape_modes": int(n_modes),
        "j_reg_nnz": int(nnz),
        "flags": int(flags),
        "crc32": int(crc_actual),
        "joints_template_mm": joints_tpl,
        "kintree_parent": kintree_parent,
        "eye_keepout_spheres_mm": eye_spheres,
        "anchor_vertex_idx": anchor_idx,
        "J_regressor": j_reg,
        "mp468_tri_idx": mp468_tri,
        "mp468_bary": mp468_bary,
        "faces": faces,
        "v_template_mm": v_tpl,
        "shapedirs": shapedirs,
        "lbs_weights": lbs_w,
        "region_labels": region_labels,
    }


def _load_compiled_npz_basis(path: Path) -> HeadBasis:
    with np.load(path, allow_pickle=False) as d:
        anchor_names = [str(x) for x in d["anchor_names"].tolist()]
        anchor_indices = [int(x) for x in d["anchor_indices"].tolist()]
        return HeadBasis(
            name=str(d["name"].item()),
            topology=str(d["topology"].item()),
            v_template_mm=d["v_template_mm"].astype(np.float32),
            faces=d["faces"].astype(np.int32),
            shapedirs=d["shapedirs"].astype(np.float32),
            joints_template_mm=d["joints_template_mm"].astype(np.float32),
            J_regressor=d["J_regressor"].astype(np.float32),
            lbs_weights=d["lbs_weights"].astype(np.float32),
            kintree_table=d["kintree_table"].astype(np.int32),
            region_labels=d["region_labels"].astype(np.uint8),
            profile_anchors=dict(zip(anchor_names, anchor_indices)),
            ibug68_idx=d["ibug68_idx"].astype(np.int32) if "ibug68_idx" in d else None,
            mp468_tri_idx=d["mp468_tri_idx"].astype(np.int32) if "mp468_tri_idx" in d else None,
            mp468_bary=d["mp468_bary"].astype(np.float32) if "mp468_bary" in d else None,
            eye_keepout_spheres_mm=d["eye_keepout_spheres_mm"].astype(np.float32),
            is_face_tri=d["is_face_tri"].astype(bool) if "is_face_tri" in d else None,
        )


def _build_geometric_anchors_and_mp468(
    v_mm: np.ndarray, faces: np.ndarray, joints_mm: np.ndarray
) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Infer anchors, semantic regions, eye keepout spheres, and MP468 mapping from FLAME geometry."""
    x, y, z = v_mm[:, 0], v_mm[:, 1], v_mm[:, 2]
    eye_l = joints_mm[3] if len(joints_mm) >= 5 else np.array([32.0, 35.0, -35.0])
    eye_r = joints_mm[4] if len(joints_mm) >= 5 else np.array([-32.0, 35.0, -35.0])
    if eye_l[0] < eye_r[0]:
        eye_l, eye_r = eye_r, eye_l
    eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
    eye_z = float(0.5 * (eye_l[2] + eye_r[2]))

    def pick(mask: np.ndarray, score: np.ndarray) -> int:
        cand = np.flatnonzero(mask)
        if cand.size == 0:
            return int(np.argmax(score))
        return int(cand[int(np.argmax(score[cand]))])

    nose_tip = pick((np.abs(x) < 12.0) & (y < eye_y - 10.0) & (y > eye_y - 65.0), z - 0.8 * np.abs(x))
    origin = v_mm[nose_tip].copy()
    v_mm = v_mm - origin
    joints_mm = joints_mm - origin
    eye_l = eye_l - origin
    eye_r = eye_r - origin
    x, y, z = v_mm[:, 0], v_mm[:, 1], v_mm[:, 2]
    eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
    eye_z = float(0.5 * (eye_l[2] + eye_r[2]))

    chin = pick((np.abs(x) < 16.0) & (y < -45.0) & (y > -110.0) & (z > -60.0), z - 0.5 * y)
    chin_y = float(v_mm[chin, 1])

    anchors = {
        "nose_tip": nose_tip,
        "left_eye_outer": int(np.argmin(np.linalg.norm(v_mm - (eye_l + np.array([15.0, 0.0, 12.0])), axis=1))),
        "right_eye_outer": int(np.argmin(np.linalg.norm(v_mm - (eye_r + np.array([-15.0, 0.0, 12.0])), axis=1))),
        "left_eye_inner": int(np.argmin(np.linalg.norm(v_mm - (eye_l + np.array([-13.0, 0.0, 14.0])), axis=1))),
        "right_eye_inner": int(np.argmin(np.linalg.norm(v_mm - (eye_r + np.array([13.0, 0.0, 14.0])), axis=1))),
        "chin_menton": chin,
        "mouth_left": int(np.argmin(np.linalg.norm(v_mm - np.array([25.0, 0.5 * chin_y, -15.0]), axis=1))),
        "mouth_right": int(np.argmin(np.linalg.norm(v_mm - np.array([-25.0, 0.5 * chin_y, -15.0]), axis=1))),
        "left_gonion": pick((x > 45.0) & (y < -25.0) & (y > chin_y - 10.0) & (z < eye_z - 10.0), x - 0.2 * y),
        "right_gonion": pick((x < -45.0) & (y < -25.0) & (y > chin_y - 10.0) & (z < eye_z - 10.0), -x - 0.2 * y),
        "left_ear_helix": pick((x > 60.0) & (y > -30.0) & (y < 60.0) & (z < eye_z - 30.0), x),
        "right_ear_helix": pick((x < -60.0) & (y > -30.0) & (y < 60.0) & (z < eye_z - 30.0), -x),
        "left_ear_tragus": pick((x > 58.0) & (y > -20.0) & (y < 35.0) & (z < eye_z - 30.0), z + 0.3 * x),
        "right_ear_tragus": pick((x < -58.0) & (y > -20.0) & (y < 35.0) & (z < eye_z - 30.0), z - 0.3 * x),
        "forehead_center": pick((np.abs(x) < 12.0) & (y > eye_y + 20.0) & (y < eye_y + 65.0), z - np.abs(x)),
        "crown": int(np.argmax(y)),
        "occiput": int(np.argmin(z)),
        "neck_front": pick((y < chin_y - 30.0) & (np.abs(x) < 25.0), z - np.abs(x)),
        "neck_left": pick((y < chin_y - 30.0) & (x > 20.0), x),
        "neck_right": pick((y < chin_y - 30.0) & (x < -20.0), -x),
        "neck_back": pick((y < chin_y - 30.0) & (np.abs(x) < 25.0), -z - np.abs(x)),
    }

    regions = np.zeros(len(v_mm), dtype=np.uint8)
    back_mask = z < (eye_z - 85.0)
    regions[back_mask] = 7
    neck_mask = y < (chin_y - 16.0 + 0.18 * np.maximum(0.0, eye_z - z - 70.0))
    regions[neck_mask] = 8
    regions[(~neck_mask) & (x > 62.0) & (y > -35.0) & (y < 52.0) & (z < eye_z - 30.0)] = 5
    regions[(~neck_mask) & (x < -62.0) & (y > -35.0) & (y < 52.0) & (z < eye_z - 30.0)] = 6
    regions[(~neck_mask) & (~back_mask) & (y > eye_y + 12.0) & (z > eye_z - 55.0)] = 1
    regions[(~neck_mask) & (y < -28.0) & (z > eye_z - 75.0) & (np.abs(x) <= 62.0)] = 4
    regions[(~neck_mask) & (x > 34.0) & (x <= 62.0) & (y >= -28.0) & (y <= eye_y + 12.0) & (z > eye_z - 65.0) & (z <= -25.0)] = 2
    regions[(~neck_mask) & (x < -34.0) & (x >= -62.0) & (y >= -28.0) & (y <= eye_y + 12.0) & (z > eye_z - 65.0) & (z <= -25.0)] = 3

    eye_spheres = np.array(
        [
            [float(eye_l[0]), float(eye_l[1]), float(eye_l[2]), 15.0],
            [float(eye_r[0]), float(eye_r[1]), float(eye_r[2]), 15.0],
        ],
        dtype=np.float32,
    )
    regions[(np.linalg.norm(v_mm - eye_l, axis=1) < 22.0) & (z > eye_z - 10.0)] = 9
    regions[(np.linalg.norm(v_mm - eye_r, axis=1) < 22.0) & (z > eye_z - 10.0)] = 10

    # Map CANONICAL_MM_GENERIC to nearest triangles on front face using eye/nose scale
    eye_dist_flame = float(np.linalg.norm(v_mm[anchors["left_eye_outer"]] - v_mm[anchors["right_eye_outer"]]))
    eye_dist_mp = float(np.linalg.norm(CANONICAL_MM_GENERIC[263] - CANONICAL_MM_GENERIC[33]))
    scale = eye_dist_flame / max(eye_dist_mp, 1e-6)
    mp_scaled = CANONICAL_MM_GENERIC.astype(np.float64) * scale
    front_tri_mask = np.all(v_mm[faces, 2] > eye_z - 45.0, axis=1)
    if not np.any(front_tri_mask):
        front_tri_mask = np.ones(len(faces), dtype=bool)
    front_faces = faces[front_tri_mask]
    # Fast vertex-triangle mapping for MP468 without trimesh dependency
    centers = v_mm[front_faces].mean(axis=1)
    _, nn_tri = cKDTree(centers).query(mp_scaled)
    tri_idx = np.flatnonzero(front_tri_mask)[nn_tri].astype(np.int32)
    tri_v = v_mm[faces[tri_idx]]
    # Barycentric coordinates in triangle plane
    v0, v1, v2 = tri_v[:, 0], tri_v[:, 1], tri_v[:, 2]
    e0, e1 = v1 - v0, v2 - v0
    d00 = np.sum(e0 * e0, axis=1)
    d01 = np.sum(e0 * e1, axis=1)
    d11 = np.sum(e1 * e1, axis=1)
    vp = mp_scaled - v0
    d20 = np.sum(vp * e0, axis=1)
    d21 = np.sum(vp * e1, axis=1)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-12)
    b1 = (d11 * d20 - d01 * d21) / denom
    b2 = (d00 * d21 - d01 * d20) / denom
    b0 = 1.0 - b1 - b2
    bary = np.clip(np.column_stack((b0, b1, b2)), 0.0, 1.0)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-8)

    return anchors, regions, eye_spheres, tri_idx, bary.astype(np.float32), v_mm, joints_mm


def _load_flame_pkl_basis(path: Path, max_shape_modes: int = 50) -> HeadBasis:
    raw_bytes = path.read_bytes()
    data = _FlameSafeUnpickler(io.BytesIO(raw_bytes), encoding="latin1").load()
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict inside FLAME pickle {path}, got {type(data).__name__}")

    v_tpl = _unwrap_array(data["v_template"]).astype(np.float64)
    faces = _unwrap_array(data.get("f", data.get("faces"))).astype(np.int32)
    shapedirs = _unwrap_array(data["shapedirs"]).astype(np.float64)
    j_reg = _unwrap_array(data["J_regressor"]).astype(np.float64)
    lbs_weights = _unwrap_array(data["weights"]).astype(np.float64)
    kintree = np.asarray(data["kintree_table"], dtype=np.int64)
    kintree = np.where(kintree > 2**31 - 1, -1, kintree).astype(np.int32)

    if v_tpl.ndim != 2 or v_tpl.shape[1] != 3:
        raise ValueError(f"Invalid FLAME v_template shape: {v_tpl.shape}")
    scale_to_mm = 1000.0 if float(np.ptp(v_tpl[:, 1])) < 2.0 else 1.0
    v_mm = v_tpl * scale_to_mm
    n_modes = min(int(max_shape_modes), int(shapedirs.shape[2]))
    shapedirs_mm = shapedirs[:, :, :n_modes] * scale_to_mm

    joints_mm = (j_reg @ v_mm) if j_reg.shape[1] == len(v_mm) else np.zeros((5, 3), dtype=np.float64)
    # Build orthonormal right-handed frame from eye joints (+X = subject left) and neck->head (+Y = up)
    if joints_mm.shape[0] >= 5:
        ex = joints_mm[3] - joints_mm[4]
        x_axis = ex / max(float(np.linalg.norm(ex)), 1e-8)
        up_raw = 0.5 * (joints_mm[3] + joints_mm[4]) - joints_mm[1]
        up_proj = up_raw - np.dot(up_raw, x_axis) * x_axis
        y_axis = up_proj / max(float(np.linalg.norm(up_proj)), 1e-8)
        z_axis = np.cross(x_axis, y_axis)
        # Ensure +Z points toward face front (same half-space as eye center relative to head center)
        eye_mid = 0.5 * (joints_mm[3] + joints_mm[4])
        if np.dot(eye_mid - v_mm.mean(axis=0), z_axis) < 0:
            x_axis = -x_axis
            z_axis = np.cross(x_axis, y_axis)
        R_align = np.vstack((x_axis, y_axis, z_axis))
        v_mm = v_mm @ R_align.T
        joints_mm = joints_mm @ R_align.T
        shapedirs_mm = np.einsum("ij,vkj->vki", R_align, shapedirs_mm.transpose(0, 2, 1)).transpose(0, 2, 1)

    anchors, regions, eye_spheres, mp_tri, mp_bary, v_centered, joints_centered = _build_geometric_anchors_and_mp468(
        v_mm, faces, joints_mm
    )
    return HeadBasis(
        name=path.stem,
        topology=f"flame_{len(v_centered)}",
        v_template_mm=v_centered.astype(np.float32),
        faces=faces,
        shapedirs=shapedirs_mm.astype(np.float32),
        joints_template_mm=joints_centered.astype(np.float32),
        J_regressor=j_reg.astype(np.float32),
        lbs_weights=lbs_weights.astype(np.float32),
        kintree_table=kintree[:2, :5],
        region_labels=regions,
        profile_anchors=anchors,
        ibug68_idx=None,
        mp468_tri_idx=mp_tri,
        mp468_bary=mp_bary,
        eye_keepout_spheres_mm=eye_spheres,
    )


def load_head_basis(path: str | Path | None = None, *, max_shape_modes: int = 50) -> HeadBasis:
    """Load the MIT ICT-FaceKit head+neck basis (.npz) or an official FLAME .pkl model."""
    resolved = DEFAULT_HEAD_BASIS_PATH if path is None else Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Head basis not found at {resolved}. Run scripts/build_head_basis.py or pass --basis path."
        )
    suffix = resolved.suffix.lower()
    if suffix == ".npz":
        return _load_compiled_npz_basis(resolved)
    if suffix == ".pkl":
        return _load_flame_pkl_basis(resolved, max_shape_modes=max_shape_modes)
    raise ValueError(f"Unsupported head basis extension {resolved.suffix!r}; expected .npz or .pkl")
