"""Schema & artifact-format oracle for dualvisionmodel output bundles.

Validates head_model.json, head_landmarks_468.npz, canonical_face_mm_personalized.py,
and head_mesh.ply without importing src/dualvision/.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
from typing import Any, Dict, Optional, Tuple
import uuid

import numpy as np

from ..fixtures.canonical_assets_e2e import PNP_IDX, TESSELATION

REQUIRED_JSON_KEYS = (
    "schema_version",
    "subject_id",
    "created_utc",
    "source_mode",
    "coordinate_frame",
    "sensors",
    "pose",
    "head_model",
    "anthropometrics_mm",
    "poi",
    "artifacts",
    "verification",
)

REQUIRED_NPZ_SPEC: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {
    "canonical_mm": ((468, 3), np.dtype(np.float32)),
    "vertices_cam_mm": ((468, 3), np.dtype(np.float32)),
    "normals": ((468, 3), np.dtype(np.float32)),
    "area_mm2": ((468,), np.dtype(np.float32)),
    "vertex_conf": ((468,), np.dtype(np.float32)),
    "reproj_err_px": ((468, 2), np.dtype(np.float32)),
    "model5_mm": ((5, 3), np.dtype(np.float32)),
    "pnp_idx": ((32,), np.dtype(np.int32)),
    "tesselation": ((2556, 2), np.dtype(np.uint16)),
}


def validate_head_model_json(json_path: Path) -> Dict[str, Any]:
    """Validate head_model.json schema and return parsed dict."""
    json_path = Path(json_path)
    if not json_path.is_file():
        raise AssertionError(f"Missing head_model.json: {json_path}")
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise AssertionError("head_model.json root must be a JSON object")

    missing = [k for k in REQUIRED_JSON_KEYS if k not in doc]
    if missing:
        raise AssertionError(f"head_model.json missing required keys: {missing}")
    if doc["schema_version"] != "1.0.0":
        raise AssertionError(f"Unexpected schema_version: {doc['schema_version']!r}")

    cf = doc["coordinate_frame"]
    if not isinstance(cf, dict) or cf.get("origin_vertex") != 1 or cf.get("units") != "mm":
        raise AssertionError(f"Invalid coordinate_frame contract: {cf!r}")

    pose = doc["pose"]
    if not isinstance(pose, dict):
        raise AssertionError("pose must be a dict")
    R = np.asarray(pose.get("R"), dtype=np.float64)
    t_mm = np.asarray(pose.get("t_mm"), dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        raise AssertionError(f"Invalid pose.R shape/values: {R.shape}")
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det_r = float(np.linalg.det(R))
    if ortho_err > 1e-4 or abs(det_r - 1.0) > 1e-4:
        raise AssertionError(f"pose.R not in SO(3): ortho_err={ortho_err:.2e}, det={det_r:.6f}")
    if t_mm.shape != (3,) or not np.isfinite(t_mm).all():
        raise AssertionError(f"Invalid pose.t_mm shape/values: {t_mm.shape}")
    if float(t_mm[2]) <= 80.0:
        raise AssertionError(f"Pose depth pose.t_mm[2]={t_mm[2]:.2f} mm <= 80.0 mm")
    if "depth_mm" not in pose:
        raise AssertionError("pose missing depth_mm")
    depth_mm = float(pose["depth_mm"])
    if not np.isfinite(depth_mm) or abs(depth_mm - float(t_mm[2])) > 0.1:
        raise AssertionError(
            f"pose.depth_mm={depth_mm} inconsistent with pose.t_mm[2]={t_mm[2]:.3f}"
        )
    angles = pose.get("angles_deg")
    if not isinstance(angles, dict) or not {"yaw", "off", "obl", "bear"}.issubset(angles.keys()):
        raise AssertionError(f"pose.angles_deg missing keys: {angles!r}")
    for k in ("yaw", "off", "obl", "bear"):
        if not np.isfinite(float(angles[k])):
            raise AssertionError(f"pose.angles_deg[{k}] is non-finite: {angles[k]}")

    anthro = doc["anthropometrics_mm"]
    if not isinstance(anthro, dict) or "outer_eye_dist_33_263" not in anthro:
        raise AssertionError(f"Missing anthropometrics_mm.outer_eye_dist_33_263: {anthro!r}")
    eye_dist = float(anthro["outer_eye_dist_33_263"])
    if not (55.0 <= eye_dist <= 130.0):
        raise AssertionError(f"Implausible outer_eye_dist_33_263={eye_dist:.2f} mm")

    poi = doc["poi"]
    if not isinstance(poi, dict) or "default_idx" not in poi:
        raise AssertionError(f"Invalid poi dict: {poi!r}")
    poi_idx = int(poi["default_idx"])
    if not (0 <= poi_idx < 468):
        raise AssertionError(f"poi.default_idx out of range [0, 468): {poi_idx}")
    poi_canon = np.asarray(poi.get("canonical_mm"), dtype=np.float64)
    poi_cam = np.asarray(poi.get("cam0_mm"), dtype=np.float64)
    if poi_canon.shape != (3,) or not np.isfinite(poi_canon).all():
        raise AssertionError(f"Invalid poi.canonical_mm shape/values: {poi_canon.shape}")
    if poi_cam.shape != (3,) or not np.isfinite(poi_cam).all():
        raise AssertionError(f"Invalid poi.cam0_mm shape/values: {poi_cam.shape}")

    return doc


def validate_landmarks_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    """Validate all 9 keys, exact shapes, exact dtypes, and finite values in head_landmarks_468.npz."""
    npz_path = Path(npz_path)
    if not npz_path.is_file():
        raise AssertionError(f"Missing head_landmarks_468.npz: {npz_path}")

    out: Dict[str, np.ndarray] = {}
    with np.load(npz_path) as data:
        missing = [k for k in REQUIRED_NPZ_SPEC if k not in data.files]
        if missing:
            raise AssertionError(f"head_landmarks_468.npz missing keys: {missing}")
        for key, (exp_shape, exp_dtype) in REQUIRED_NPZ_SPEC.items():
            arr = data[key].copy()
            if arr.shape != exp_shape:
                raise AssertionError(f"{key} shape {arr.shape} != {exp_shape}")
            if arr.dtype != exp_dtype:
                raise AssertionError(f"{key} dtype {arr.dtype} != {exp_dtype}")
            if np.issubdtype(exp_dtype, np.floating) and not np.isfinite(arr).all():
                raise AssertionError(f"{key} contains NaN or Inf")
            out[key] = arr

    if not np.array_equal(out["pnp_idx"], PNP_IDX):
        raise AssertionError("pnp_idx does not match exact 32-landmark oracle order")
    tess = out["tesselation"]
    if tess.min() < 0 or tess.max() >= 468:
        raise AssertionError("tesselation contains out-of-range landmark indices")
    if np.any(tess[:, 0] == tess[:, 1]):
        raise AssertionError("tesselation contains self-loops")
    if {tuple(sorted((int(a), int(b)))) for a, b in tess} != {
        tuple(sorted((int(a), int(b)))) for a, b in TESSELATION
    }:
        raise AssertionError("tesselation edge set differs from MediaPipe 2556-edge oracle")

    return out


def validate_personalized_py(
    py_path: Path, expected_npz: Optional[Dict[str, np.ndarray]] = None
) -> Any:
    """Import canonical_face_mm_personalized.py in isolation and verify NIR_facetracking API."""
    py_path = Path(py_path)
    if not py_path.is_file():
        raise AssertionError(f"Missing canonical_face_mm_personalized.py: {py_path}")

    mod_name = f"_e2e_canon_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise AssertionError(f"Cannot load module spec from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for sym in ("CANONICAL_MM", "TESSELATION", "MODEL5", "PNP_IDX", "offset_of"):
        if not hasattr(mod, sym):
            raise AssertionError(f"canonical_face_mm_personalized.py missing symbol: {sym}")

    canon = np.asarray(mod.CANONICAL_MM)
    if canon.shape != (468, 3) or canon.dtype != np.float32 or not np.isfinite(canon).all():
        raise AssertionError(f"Invalid CANONICAL_MM in .py: {canon.shape} {canon.dtype}")

    off1 = np.asarray(mod.offset_of(1))
    if off1.shape != (3,) or np.linalg.norm(off1) > 1e-4:
        raise AssertionError(f"offset_of(1) expected [0,0,0], got {off1}")

    try:
        mod.offset_of(468)
    except IndexError:
        pass
    else:
        raise AssertionError("offset_of(468) must raise IndexError")

    try:
        mod.offset_of("not_an_index")
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("offset_of('not_an_index') must raise ValueError/TypeError")

    if expected_npz is not None:
        if not np.allclose(canon, expected_npz["canonical_mm"], atol=1e-1):
            raise AssertionError("CANONICAL_MM in .py disagrees with .npz beyond 0.1mm quantization")
        if not np.allclose(np.asarray(mod.MODEL5), expected_npz["model5_mm"], atol=0.15):
            raise AssertionError("MODEL5 in .py disagrees with .npz")
        if not np.array_equal(np.asarray(mod.PNP_IDX, dtype=np.int32), expected_npz["pnp_idx"]):
            raise AssertionError("PNP_IDX in .py disagrees with .npz")
        if np.asarray(mod.TESSELATION).shape != (2556, 2):
            raise AssertionError("TESSELATION shape in .py != (2556, 2)")

    return mod


def _parse_ply_pure_python(ply_path: Path) -> Tuple[np.ndarray, int]:
    """Pure-Python ASCII & binary_little_endian PLY reader fallback."""
    raw = ply_path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise AssertionError(f"Invalid PLY missing end_header: {ply_path}")

    header_lines = raw[:idx].decode("ascii", errors="replace").splitlines()
    body = raw[idx + len(marker) :]
    fmt = "ascii"
    n_verts = 0
    n_faces = 0
    cur_elem = None
    vert_props: list[str] = []
    for line in header_lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            cur_elem = parts[1]
            if cur_elem == "vertex":
                n_verts = int(parts[2])
            elif cur_elem == "face":
                n_faces = int(parts[2])
        elif parts[0] == "property" and cur_elem == "vertex":
            vert_props.append(parts[1])

    if fmt == "ascii":
        lines = body.decode("ascii", errors="replace").splitlines()
        verts = []
        for ln in lines[:n_verts]:
            vals = ln.split()
            verts.append([float(vals[0]), float(vals[1]), float(vals[2])])
        return np.asarray(verts, dtype=np.float64), n_faces
    if fmt == "binary_little_endian":
        type_map = {
            "char": ("b", 1), "int8": ("b", 1),
            "uchar": ("B", 1), "uint8": ("B", 1),
            "short": ("h", 2), "int16": ("h", 2),
            "ushort": ("H", 2), "uint16": ("H", 2),
            "int": ("i", 4), "int32": ("i", 4),
            "uint": ("I", 4), "uint32": ("I", 4),
            "float": ("f", 4), "float32": ("f", 4),
            "double": ("d", 8), "float64": ("d", 8),
        }
        fmt_chars = "<" + "".join(type_map[p][0] for p in vert_props)
        stride = sum(type_map[p][1] for p in vert_props)
        verts = np.empty((n_verts, 3), dtype=np.float64)
        for i in range(n_verts):
            unpacked = struct.unpack_from(fmt_chars, body, i * stride)
            verts[i] = unpacked[:3]
        return verts, n_faces
    raise AssertionError(f"Unsupported PLY format: {fmt}")


def validate_ply_mesh(
    ply_path: Path,
    canonical_mm: Optional[np.ndarray] = None,
    max_landmark_dist_mm: float = 3.0,
    max_p95_dist_mm: float = 8.0,
    within_dist_mm: float = 5.0,
    min_within_ratio: float = 0.90,
) -> Tuple[np.ndarray, int]:
    """Validate head_mesh.ply vertex/face counts, finite bounds, and landmark coverage."""
    ply_path = Path(ply_path)
    if not ply_path.is_file():
        raise AssertionError(f"Missing head_mesh.ply: {ply_path}")

    verts: Optional[np.ndarray] = None
    n_faces = 0
    try:
        import trimesh  # type: ignore

        mesh = trimesh.load(str(ply_path), process=False)
        if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            n_faces = int(len(mesh.faces))
    except ImportError:
        pass

    if verts is None:
        verts, n_faces = _parse_ply_pure_python(ply_path)

    if len(verts) < 468:
        raise AssertionError(f"head_mesh.ply has {len(verts)} vertices (< 468)")
    if n_faces < 700:
        raise AssertionError(f"head_mesh.ply has {n_faces} faces (< 700)")
    if not np.isfinite(verts).all():
        raise AssertionError("head_mesh.ply contains NaN or Inf vertices")

    spans = verts.max(axis=0) - verts.min(axis=0)
    if np.any(spans < 40.0) or np.any(spans > 450.0):
        raise AssertionError(f"Implausible head_mesh.ply bounding spans (mm): {spans.tolist()}")

    if canonical_mm is not None:
        # Vectorized nearest-vertex distance check for all 468 landmarks
        c = np.asarray(canonical_mm, dtype=np.float64)
        # Compute in chunks if dense mesh is large
        min_dists = np.empty((len(c),), dtype=np.float64)
        chunk = 128
        for start in range(0, len(c), chunk):
            sub = c[start : start + chunk]
            d2 = np.sum((sub[:, None, :] - verts[None, :, :]) ** 2, axis=-1)
            min_dists[start : start + chunk] = np.sqrt(d2.min(axis=1))
        med_dist = float(np.median(min_dists))
        if med_dist > max_landmark_dist_mm:
            raise AssertionError(
                f"Median landmark-to-mesh distance {med_dist:.2f} mm > {max_landmark_dist_mm:.2f} mm"
            )
        p95_dist = float(np.percentile(min_dists, 95))
        if p95_dist > max_p95_dist_mm:
            raise AssertionError(
                f"P95 landmark-to-mesh distance {p95_dist:.2f} mm > {max_p95_dist_mm:.2f} mm"
            )
        within_ratio = float(np.mean(min_dists <= within_dist_mm))
        if within_ratio < min_within_ratio:
            raise AssertionError(
                f"Landmark mesh coverage {within_ratio:.1%} within {within_dist_mm:.1f} mm < {min_within_ratio:.0%}"
            )

    return verts, n_faces


def validate_output_bundle(out_dir: Path) -> Dict[str, Any]:
    """Run all 4 artifact schema & cross-artifact consistency checks on out_dir."""
    out_dir = Path(out_dir)
    doc = validate_head_model_json(out_dir / "head_model.json")
    npz = validate_landmarks_npz(out_dir / "head_landmarks_468.npz")
    mod = validate_personalized_py(out_dir / "canonical_face_mm_personalized.py", expected_npz=npz)
    verts, n_faces = validate_ply_mesh(out_dir / "head_mesh.ply", canonical_mm=npz["canonical_mm"])

    # Cross-artifact JSON <-> NPZ <-> PLY consistency checks
    canon = np.asarray(npz["canonical_mm"], dtype=np.float64)
    verts_cam = np.asarray(npz["vertices_cam_mm"], dtype=np.float64)
    R = np.asarray(doc["pose"]["R"], dtype=np.float64)
    t_mm = np.asarray(doc["pose"]["t_mm"], dtype=np.float64)

    pred_cam = (R @ canon.T).T + t_mm.reshape(1, 3)
    rigid_err = float(np.max(np.linalg.norm(pred_cam - verts_cam, axis=1)))
    if rigid_err > 0.05:
        raise AssertionError(
            f"JSON pose (R, t_mm) disagrees with NPZ vertices_cam_mm: max_err={rigid_err:.4f} mm > 0.05 mm"
        )

    depth_diff = abs(float(doc["pose"]["depth_mm"]) - float(verts_cam[1, 2]))
    if depth_diff > 0.1:
        raise AssertionError(
            f"JSON pose.depth_mm={doc['pose']['depth_mm']} disagrees with NPZ vertices_cam_mm[1,2]={verts_cam[1, 2]:.3f}"
        )

    anthro = doc["anthropometrics_mm"]
    exp_outer = float(np.linalg.norm(canon[33] - canon[263]))
    if abs(float(anthro["outer_eye_dist_33_263"]) - exp_outer) > 0.2:
        raise AssertionError(
            f"JSON anthropometrics_mm.outer_eye_dist_33_263={anthro['outer_eye_dist_33_263']} "
            f"disagrees with NPZ {exp_outer:.3f} mm"
        )
    for key, (ia, ib) in {
        "inner_eye_dist_133_362": (133, 362),
        "cheek_width_234_454": (234, 454),
        "mouth_width_61_291": (61, 291),
        "nose_chin_1_152": (1, 152),
    }.items():
        if key in anthro:
            exp_val = float(np.linalg.norm(canon[ia] - canon[ib]))
            if abs(float(anthro[key]) - exp_val) > 0.5:
                raise AssertionError(
                    f"JSON anthropometrics_mm.{key}={anthro[key]} disagrees with NPZ {exp_val:.3f} mm"
                )

    poi = doc["poi"]
    poi_idx = int(poi["default_idx"])
    if not np.allclose(np.asarray(poi["canonical_mm"], dtype=np.float64), canon[poi_idx], atol=0.1):
        raise AssertionError(
            f"JSON poi.canonical_mm={poi['canonical_mm']} disagrees with NPZ canonical_mm[{poi_idx}]={canon[poi_idx].tolist()}"
        )
    if not np.allclose(np.asarray(poi["cam0_mm"], dtype=np.float64), verts_cam[poi_idx], atol=0.1):
        raise AssertionError(
            f"JSON poi.cam0_mm={poi['cam0_mm']} disagrees with NPZ vertices_cam_mm[{poi_idx}]={verts_cam[poi_idx].tolist()}"
        )

    hm = doc["head_model"]
    if isinstance(hm, dict):
        if "num_landmarks" in hm and int(hm["num_landmarks"]) != 468:
            raise AssertionError(f"JSON head_model.num_landmarks={hm['num_landmarks']} != 468")
        if "mesh_vertices" in hm and int(hm["mesh_vertices"]) != len(verts):
            raise AssertionError(
                f"JSON head_model.mesh_vertices={hm['mesh_vertices']} != PLY vertex count {len(verts)}"
            )
        if "mesh_faces" in hm and int(hm["mesh_faces"]) != n_faces:
            raise AssertionError(
                f"JSON head_model.mesh_faces={hm['mesh_faces']} != PLY face count {n_faces}"
            )

    return {"json": doc, "npz": npz, "py_module": mod, "ply_vertices": verts, "ply_faces": n_faces}
