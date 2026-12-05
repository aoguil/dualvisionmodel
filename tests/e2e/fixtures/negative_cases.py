"""Negative, degenerate, and planted-defect fixture generators for E2E & oracle testing.

Never imports src/dualvision/.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from .canonical_assets_e2e import (
    AREA_MM2_ORACLE,
    NORMALS_ORACLE,
    OBJ_TRIANGLES,
    PNP_IDX,
    TESSELATION,
    compute_model5,
)
from .stereo_rig import (
    HeadScenarioSpec,
    RigSpec,
    _rodrigues_from_euler,
    build_personalized_canonical_mm,
    euler_from_R_oracle,
    face_angles_oracle,
    generate_head_sequence,
)


def generate_unsynced_pair(
    public_dir: Path, delta_ms: float = 25.0, rig: Optional[RigSpec] = None
) -> Path:
    """Create a fixture pair whose timestamp delta exceeds max_sync_delta_ms (17.0 ms)."""
    spec = HeadScenarioSpec(name="unsynced_pair", sync_delta_ms=delta_ms)
    generate_head_sequence(public_dir, private_gt_path=None, spec=spec, rig=rig, count=1)
    return Path(public_dir)


def generate_malformed_calib_json(path: Path, mode: str = "truncated") -> Path:
    """Create malformed or schema-broken calibration JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "truncated":
        path.write_text('{"cam0": {"K": [[2200, 0', encoding="utf-8")
    elif mode == "missing_keys":
        path.write_text(json.dumps({"cam0": {"resolution": [2880, 1616]}}), encoding="utf-8")
    else:
        path.write_text("not json at all", encoding="utf-8")
    return path


def generate_blank_no_face_pair(
    public_dir: Path, rig: Optional[RigSpec] = None, black: bool = True
) -> Path:
    """Create blank stereo pair with zero faces for negative landmark/modeling tests."""
    if rig is None:
        rig = RigSpec()
    public_dir = Path(public_dir)
    public_dir.mkdir(parents=True, exist_ok=True)
    val = 0 if black else 128
    w0, h0 = rig.cam0_size
    w1, h1 = rig.cam1_size
    Image.fromarray(np.full((h0, w0, 3), val, dtype=np.uint8)).save(public_dir / "cam0_blank_0000.png")
    Image.fromarray(np.full((h1, w1, 3), val, dtype=np.uint8)).save(public_dir / "cam1_blank_0000.png")
    manifest = {
        "schema": "dualvision_head_fixture_v1",
        "scenario": "blank_no_face",
        "sensors": {
            "cam0": {"sensor_id": rig.cam0_name, "width": w0, "height": h0},
            "cam1": {"sensor_id": rig.cam1_name, "width": w1, "height": h1},
        },
        "pairs": [
            {
                "pair_id": 0,
                "cam0_path": "cam0_blank_0000.png",
                "cam1_path": "cam1_blank_0000.png",
                "cam0_timestamp_ms": 1000.0,
                "cam1_timestamp_ms": 1002.0,
                "sync_delta_ms": 2.0,
            }
        ],
    }
    (public_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return public_dir


def generate_single_view_face_pair(public_dir: Path, rig: Optional[RigSpec] = None) -> Path:
    """Create pair where cam0 contains a face and cam1 is solid black."""
    if rig is None:
        rig = RigSpec()
    public_dir = Path(public_dir)
    generate_head_sequence(public_dir, spec=HeadScenarioSpec(name="single_view"), rig=rig, count=1)
    w1, h1 = rig.cam1_size
    Image.fromarray(np.zeros((h1, w1, 3), dtype=np.uint8)).save(public_dir / "cam1_head_0000.png")
    return public_dir


def generate_corrupt_bayer_buffer(expected_bytes: int = 2880 * 1616 * 10 // 8, truncate_by: int = 1024) -> bytes:
    """Return truncated raw Bayer buffer with invalid byte length."""
    return b"\x55" * max(0, expected_bytes - truncate_by)


def _write_ascii_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    for v in vertices:
        lines.append(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
    for f in faces:
        lines.append(f"3 {int(f[0])} {int(f[1])} {int(f[2])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_personalized_py(
    path: Path,
    canonical_mm: np.ndarray,
    model5_mm: np.ndarray,
    tesselation: np.ndarray,
    pnp_idx: np.ndarray,
) -> None:
    arr_i16 = np.round(canonical_mm / 0.1).astype("<i2")
    b64_c = base64.b64encode(arr_i16.tobytes()).decode("ascii")
    b64_t = base64.b64encode(np.ascontiguousarray(tesselation, dtype="<u2").tobytes()).decode("ascii")
    code = f'''"""Synthetic personalized canonical_face_mm module for E2E oracle testing."""
import base64 as _b64
import numpy as np

_STEP = 0.1
CANONICAL_MM = (
    np.frombuffer(_b64.b64decode("{b64_c}"), dtype="<i2")
    .reshape(468, 3)
    .astype(np.float32) * _STEP
)
TESSELATION = np.frombuffer(_b64.b64decode("{b64_t}"), dtype="<u2").reshape(2556, 2)
PNP_IDX = np.array({pnp_idx.tolist()}, dtype=np.int32)
MODEL5 = np.array({model5_mm.tolist()}, dtype=np.float32)


def offset_of(lm):
    return CANONICAL_MM[int(lm)]
'''
    path.write_text(code, encoding="utf-8")


def create_reference_output_bundle(
    out_dir: Path,
    spec: Optional[HeadScenarioSpec] = None,
    subject_id: str = "oracle_ref",
) -> Path:
    """Build a valid reference 4-file output bundle for oracle self-test & negative mutation tests."""
    if spec is None:
        spec = HeadScenarioSpec(name="generic_86mm")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    canonical_mm = build_personalized_canonical_mm(spec)
    scale = float(spec.eye_span_mm) / 86.600
    R = np.diag([1.0, -1.0, -1.0]) @ _rodrigues_from_euler(
        spec.pitch_deg, spec.yaw_deg, spec.roll_deg
    )
    t_mm = np.asarray(spec.t_cam0_mm, dtype=np.float64)
    vertices_cam_mm = ((R @ canonical_mm.astype(np.float64).T).T + t_mm.reshape(1, 3)).astype(np.float32)

    normals = NORMALS_ORACLE.copy()
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    area_mm2 = (AREA_MM2_ORACLE * (scale * scale)).astype(np.float32)
    vertex_conf = np.full((468,), 0.99, dtype=np.float32)
    reproj_err_px = np.full((468, 2), 0.25, dtype=np.float32)
    model5_mm = compute_model5(canonical_mm)

    np.savez(
        out_dir / "head_landmarks_468.npz",
        canonical_mm=canonical_mm.astype(np.float32),
        vertices_cam_mm=vertices_cam_mm,
        normals=normals.astype(np.float32),
        area_mm2=area_mm2,
        vertex_conf=vertex_conf,
        reproj_err_px=reproj_err_px,
        model5_mm=model5_mm.astype(np.float32),
        pnp_idx=PNP_IDX.astype(np.int32),
        tesselation=TESSELATION.astype(np.uint16),
    )

    _write_personalized_py(
        out_dir / "canonical_face_mm_personalized.py",
        canonical_mm,
        model5_mm,
        TESSELATION,
        PNP_IDX,
    )
    _write_ascii_ply(out_dir / "head_mesh.ply", canonical_mm, OBJ_TRIANGLES)

    euler = euler_from_R_oracle(R)
    angles = face_angles_oracle(R, t_mm)
    eye_span = float(np.linalg.norm(canonical_mm[33] - canonical_mm[263]))
    inner_eye_span = float(np.linalg.norm(canonical_mm[133] - canonical_mm[362]))
    cheek_width = float(np.linalg.norm(canonical_mm[234] - canonical_mm[454]))
    mouth_width = float(np.linalg.norm(canonical_mm[61] - canonical_mm[291]))
    nose_chin = float(np.linalg.norm(canonical_mm[1] - canonical_mm[152]))

    doc: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "subject_id": subject_id,
        "created_utc": "2026-11-28T14:00:00Z",
        "source_mode": "synthetic",
        "coordinate_frame": {
            "name": "mediapipe_canonical_mm",
            "origin_vertex": 1,
            "units": "mm",
            "handedness": "right_handed",
            "axes": {"+X": "image_right", "+Y": "up", "+Z": "toward_camera"},
        },
        "sensors": {
            "cam0": {"sensor_id": "cam0_sc530ai", "resolution": [2880, 1616]},
            "cam1": {"sensor_id": "cam1_gc2093", "resolution": [1920, 1080]},
        },
        "pose": {
            "R": R.tolist(),
            "t_mm": t_mm.tolist(),
            "depth_mm": float(t_mm[2]),
            "euler_deg": list(euler),
            "angles_deg": angles,
        },
        "head_model": {
            "num_landmarks": 468,
            "valid_landmarks": 468,
            "mesh_vertices": 468,
            "mesh_faces": int(len(OBJ_TRIANGLES)),
        },
        "anthropometrics_mm": {
            "outer_eye_dist_33_263": eye_span,
            "inner_eye_dist_133_362": inner_eye_span,
            "cheek_width_234_454": cheek_width,
            "mouth_width_61_291": mouth_width,
            "nose_chin_1_152": nose_chin,
        },
        "poi": {
            "default_idx": 13,
            "canonical_mm": canonical_mm[13].tolist(),
            "cam0_mm": vertices_cam_mm[13].tolist(),
        },
        "artifacts": {
            "json": "head_model.json",
            "npz": "head_landmarks_468.npz",
            "canonical_py": "canonical_face_mm_personalized.py",
            "mesh_ply": "head_mesh.ply",
        },
        "verification": {
            "reproj_rmse_cam0_px": 0.25,
            "reproj_rmse_cam1_px": 0.25,
            "epipolar_err_median_px": 0.15,
            "pnp_loo_rmse_px": 0.30,
            "fit_rmse_mm": 0.10,
            "mesh_valid_vertex_ratio": 1.0,
        },
    }
    (out_dir / "head_model.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_dir


def _mutate_npz(out_dir: Path, mutator) -> None:
    npz_path = Path(out_dir) / "head_landmarks_468.npz"
    with np.load(npz_path) as data:
        d = {k: data[k].copy() for k in data.files}
    mutator(d)
    np.savez(npz_path, **d)


def plant_bundle_defect(out_dir: Path, defect: str) -> Path:
    """Inject an explicit contract violation into an existing output bundle directory."""
    out_dir = Path(out_dir)
    json_path = out_dir / "head_model.json"
    doc = json.loads(json_path.read_text(encoding="utf-8"))

    if defect == "wrong_schema_version":
        doc["schema_version"] = "0.0.1-broken"
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "missing_pose_key":
        del doc["pose"]
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "swapped_x_axis":
        def _m(d):
            d["canonical_mm"][:, 0] = -d["canonical_mm"][:, 0]
            d["model5_mm"] = compute_model5(d["canonical_mm"])
        _mutate_npz(out_dir, _m)
    elif defect == "nonzero_nose_origin":
        def _m(d):
            d["canonical_mm"][1] = np.array([3.5, -2.5, 2.5], dtype=np.float32)
        _mutate_npz(out_dir, _m)
    elif defect == "impossible_eyespan_250mm":
        def _m(d):
            d["canonical_mm"][:] *= np.float32(250.0 / 86.6)
            d["model5_mm"] = compute_model5(d["canonical_mm"])
        _mutate_npz(out_dir, _m)
        doc["anthropometrics_mm"]["outer_eye_dist_33_263"] = 250.0
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "swapped_mouth_corners_61_291":
        def _m(d):
            tmp61 = d["canonical_mm"][61].copy()
            d["canonical_mm"][61] = d["canonical_mm"][291]
            d["canonical_mm"][291] = tmp61
            d["model5_mm"] = compute_model5(d["canonical_mm"])
        _mutate_npz(out_dir, _m)
    elif defect == "unnormalized_normals":
        def _m(d):
            d["normals"][:] *= np.float32(0.5)
        _mutate_npz(out_dir, _m)
    elif defect == "inward_normals":
        def _m(d):
            d["normals"][:] = -d["normals"][:]
        _mutate_npz(out_dir, _m)
    elif defect == "bad_normals_dtype_int16":
        def _m(d):
            d["normals"] = (d["normals"] * 10000.0).astype(np.int16)
        _mutate_npz(out_dir, _m)
    elif defect == "json_anthro_desync":
        doc["anthropometrics_mm"]["outer_eye_dist_33_263"] = 115.0
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "json_poi_desync":
        doc["poi"]["canonical_mm"] = [99.0, 99.0, 99.0]
        doc["poi"]["cam0_mm"] = [99.0, 99.0, 99.0]
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "json_pose_depth_desync":
        doc["pose"]["depth_mm"] = -123.0
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "reflection_R_det_minus1":
        R_bad = np.array(doc["pose"]["R"], dtype=np.float64)
        R_bad[:, 0] *= -1.0
        doc["pose"]["R"] = R_bad.tolist()
        json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    elif defect == "ply_half_corrupted":
        with np.load(out_dir / "head_landmarks_468.npz") as data:
            corrupted_verts = data["canonical_mm"].astype(np.float64).copy()
        # Shift 200 (< 50%) vertices by +25 mm in Z so median distance stays <= 3 mm while p95 > 8 mm
        corrupted_verts[:200, 2] += 25.0
        _write_ascii_ply(out_dir / "head_mesh.ply", corrupted_verts, OBJ_TRIANGLES)
    elif defect == "malformed_json":
        json_path.write_text("{broken json", encoding="utf-8")
    else:
        raise ValueError(f"Unknown defect type: {defect}")
    return out_dir
