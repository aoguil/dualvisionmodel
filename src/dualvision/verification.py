"""Quantitative verification of a model bundle without running its Python file."""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .calibration import CameraIntrinsics, StereoCalibration, epipolar_matrices
from .canonical_assets import PNP_IDX, TESSELATION, compute_face_angles, compute_model5, compute_normals_and_areas, validate_canonical_frame
from .cli import loo_pnp_rmse
from .exporter import ARTIFACTS, COORDINATE_FRAME, MODEL_JSON
from .triangulation import project_cam0_points


_ARRAYS = {
    "canonical_mm": ((468, 3), np.float32), "vertices_cam_mm": ((468, 3), np.float32),
    "normals": ((468, 3), np.float32), "area_mm2": ((468,), np.float32),
    "vertex_conf": ((468,), np.float32), "reproj_err_px": ((468, 2), np.float32),
    "model5_mm": ((5, 3), np.float32), "pnp_idx": ((32,), np.int32), "tesselation": ((2556, 2), np.uint16),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_template(path: Path) -> dict[str, np.ndarray]:
    template = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tables = {}
    for node in template.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"CANONICAL_MM", "TESSELATION", "MODEL5", "PNP_IDX"}:
                _require(isinstance(node.value, ast.Call) and len(node.value.args) == 1, f"Invalid template {name}")
                tables[name] = np.asarray(ast.literal_eval(node.value.args[0]))
    _require(any(isinstance(node, ast.FunctionDef) and node.name == "offset_of" for node in template.body),
             "Template is missing offset_of")
    return tables


def _reconstruct_calibration(sensors: dict) -> StereoCalibration:
    cameras = [CameraIntrinsics(c["name"], tuple(c["resolution"]), np.asarray(c["K"]), np.asarray(c["dist_coeffs"]), 0.0)
               for c in (sensors["cam0"], sensors["cam1"])]
    x = sensors["stereo_extrinsics_cam0_to_cam1"]
    R, T = np.asarray(x["R"]), np.asarray(x["T_mm"])
    E, F = epipolar_matrices(cameras[0].K, cameras[1].K, R, T)
    result = StereoCalibration(*cameras, R, T, E, F, float(x["baseline_mm"]), float(x["calib_rms_px"]),
                               float(x["calib_epipolar_median_px"]))
    result.validate()
    return result


def verify_bundle(directory: str | Path, *, require_benchmark_accuracy: bool = False) -> dict:
    """Check the bundle, recompute calibrated image errors, and optionally enforce benchmark limits."""
    import open3d as o3d
    import trimesh

    directory = Path(directory)
    model_path = directory / MODEL_JSON
    doc = json.loads(model_path.read_text(encoding="utf-8"))
    _require(doc["schema_version"] == "1.0.0", "Unexpected head_model schema_version")
    _require(doc["source_mode"] in {"synthetic", "fixture", "adb_vicap_raw", "adb_isp", "ssh_vicap_raw"}, "Unknown source_mode")
    cf = doc["coordinate_frame"]
    axes = cf["axes"]
    if "+X" in axes:
        axes = dict(x=axes["+X"], y=axes["+Y"], z=axes["+Z"])
        if axes["x"] == "image_right":
            axes["x"] = "image_right_subject_left"
    _require(cf["name"] == COORDINATE_FRAME["name"] and cf["units"] == "mm" and cf["handedness"] == "right_handed"
             and cf.get("origin_vertex_idx", cf.get("origin_vertex")) == 1 and axes == COORDINATE_FRAME["axes"],
             "Invalid canonical frame, axes, origin, or units")

    with np.load(directory / ARTIFACTS["landmarks_468_npz"], allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in _ARRAYS}
        pixels = archive["observations_px"] if "observations_px" in archive else None
    for key, (shape, dtype) in _ARRAYS.items():
        a = arrays[key]
        _require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(), f"Invalid {key} shape, dtype or values")

    canonical, points, normals = (arrays[key] for key in ("canonical_mm", "vertices_cam_mm", "normals"))
    geom = validate_canonical_frame(canonical)
    _require(geom["ok"], f"Invalid canonical coordinates {geom['errors']}")
    eye_span = geom["outer_eye_dist_33_263_mm"]
    _require(55 <= eye_span <= 130, f"Implausible outer-eye span {eye_span:.3f} mm")
    expected_normals, _ = compute_normals_and_areas(canonical)
    _require(np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-3)
             and np.median(np.sum(normals * expected_normals, axis=1)) > 0.8 and normals[1, 2] > 0,
             "Invalid outward unit normals")
    _require((arrays["area_mm2"] > 0).all(), "Dual areas must be positive")
    _require(((0 <= arrays["vertex_conf"]) & (arrays["vertex_conf"] <= 1)).all(), "Confidence outside [0, 1]")
    _require(np.array_equal(arrays["pnp_idx"], PNP_IDX) and np.array_equal(arrays["tesselation"], TESSELATION),
             "Landmark indices or tesselation differ from NIR contract")
    _require(np.allclose(arrays["model5_mm"], compute_model5(canonical), atol=1e-3), "MODEL5 disagrees with canonical table")

    p = doc["pose"]
    R, t = np.asarray(p["R"]), np.asarray(p["t_mm"])
    _require(R.shape == (3, 3) and np.allclose(R.T @ R, np.eye(3), atol=1e-5)
             and np.isclose(np.linalg.det(R), 1.0, atol=1e-5), "Pose rotation is not in SO(3)")
    _require(t.shape == (3,) and np.isfinite(t).all() and t[2] > 80 and np.isclose(p["depth_mm"], t[2], atol=1e-3),
             "Pose translation or depth is invalid")
    _require(np.allclose(canonical @ R.T + t, points, atol=1e-3), "Camera and canonical coordinates disagree with pose")
    angles = compute_face_angles(R, t)
    _require(np.allclose(p["euler_deg"], angles.pop("euler_deg"), atol=1e-3)
             and all(np.isclose(p["angles_deg"][k], v, atol=1e-3) for k, v in angles.items()),
             "Pose angles differ from the OpenCV coordinate contract")
    anthropometrics = doc["anthropometrics_mm"]
    for key, i, j in (("outer_eye_dist_33_263", 33, 263), ("inner_eye_dist_133_362", 133, 362),
                      ("cheek_width_234_454", 234, 454), ("nose_to_chin_1_152", 1, 152)):
        _require(np.isclose(anthropometrics[key], np.linalg.norm(canonical[i] - canonical[j]), atol=1e-3),
                 f"Anthropometric measurement {key} differs from the template")
    hm = doc["head_model"]
    _require(hm["num_vertices"] == 468 and hm["topology"] == "mediapipe_468" and hm["origin_vertex"] == 1,
             "Invalid head model topology")
    _require(np.allclose(hm["canonical_mm"], canonical, atol=1e-4) and np.allclose(hm["vertices_cam_mm"], points, atol=1e-4)
             and np.allclose(hm["vertex_confidence"], arrays["vertex_conf"], atol=1e-5)
             and np.isclose(hm["eye_span_mm"], eye_span, atol=1e-3), "JSON landmark data disagrees with NPZ")
    stored_mask = np.asarray(hm["triangulated_mask"])
    _require(stored_mask.shape == (468,) and stored_mask.dtype == bool and np.array_equal(stored_mask, arrays["vertex_conf"] > 0),
             "Invalid triangulation mask or confidence")
    poi = doc["poi"]
    idx = int(poi["default_idx"])
    _require(0 <= idx < len(canonical) and poi["idx"] == idx and np.allclose(poi["canonical_mm"], canonical[idx], atol=1e-3)
             and np.allclose(poi["cam0_mm"], points[idx], atol=1e-3) and np.allclose(poi["xyz_cam_mm"], points[idx], atol=1e-3)
             and np.allclose(poi["rel_nose_mm"], points[idx] - t, atol=1e-3), "Inconsistent POI coordinates")
    _require(doc["artifacts"] == ARTIFACTS, "Unexpected bundle artifact paths")
    for name in ARTIFACTS.values():
        digest = sha256((directory / name).read_bytes()).hexdigest()
        _require(digest == doc["artifact_sha256"][name], f"Artifact hash differs for {name}")
    py = _read_template(directory / ARTIFACTS["canonical_table_py"])
    for key, name in (("canonical_mm", "CANONICAL_MM"), ("model5_mm", "MODEL5"), ("pnp_idx", "PNP_IDX"), ("tesselation", "TESSELATION")):
        _require(name in py and np.array_equal(py[name].astype(arrays[key].dtype), arrays[key]), f"Template {name} differs from NPZ")

    mesh = trimesh.load_mesh(directory / ARTIFACTS["head_mesh_ply"], process=False)
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    _require(len(verts) >= 468 and len(faces) >= 700 and verts.shape[1] == 3 and faces.shape[1] == 3
             and np.isfinite(verts).all() and faces.min() >= 0 and faces.max() < len(verts)
             and mesh.is_winding_consistent and mesh.is_watertight and mesh.volume > 0,
             "PLY is not a valid closed triangle surface")
    mesh_o3d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    _require(mesh_o3d.is_watertight(), "PLY fails the Open3D manifold or self-intersection check")
    _require(len(verts) == hm["mesh_vertices"] and len(faces) == hm["mesh_faces"], "PLY counts disagree with JSON")
    distances = cKDTree(verts).query(canonical)[0]
    coverage = float(np.mean(distances <= 5.0))
    metrics = doc["verification"]
    _require(coverage >= 0.90 and np.quantile(distances, 0.95) <= 8.0 and np.isclose(coverage, metrics["mesh_valid_vertex_ratio"]),
             "Insufficient mesh coverage at the canonical landmarks")
    _require(metrics["valid_stereo_landmarks"] == stored_mask.sum(), "Invalid stereo landmark count")

    if pixels is not None:
        _require(pixels.shape == (2, 468, 2) and pixels.dtype == np.float32 and np.isfinite(pixels).all(),
                 "Invalid stored native pixel observations")
        calib = _reconstruct_calibration(doc["sensors"])
        predictions = project_cam0_points(points[stored_mask], calib)
        for i, predicted in enumerate(predictions):
            error = np.sqrt(np.mean(np.sum((predicted - pixels[i, stored_mask]) ** 2, axis=1)))
            _require(np.isclose(error, metrics[f"reproj_rmse_cam{i}_px"], atol=0.002), "Reprojection RMS does not match stored observations")
        loo = loo_pnp_rmse(canonical, pixels[0], stored_mask, calib.cam0.K, calib.cam0.dist_coeffs)
        reported_loo = metrics["pnp_loo_rmse_px"]
        _require((loo is None and reported_loo is None) or
                 (loo is not None and reported_loo is not None and np.isclose(loo, reported_loo, atol=0.002)),
                 "Leave-one-out PnP RMS does not match stored observations")
    if require_benchmark_accuracy:
        _require(pixels is not None, "Benchmark verification requires pixel observations")
        limits = {"reproj_rmse_cam0_px": 1.5, "reproj_rmse_cam1_px": 1.5,
                  "epipolar_err_median_px": 1.0, "pnp_loo_rmse_px": 1.5, "fit_rmse_mm": 2.0}
        for key, limit in limits.items():
            _require(metrics[key] is not None and 0 <= metrics[key] < limit, f"{key}={metrics[key]} exceeds benchmark limit {limit}")
        if doc["source_mode"] == "synthetic":
            _require(metrics["synthetic_triangulation_median_error_mm"] < 1.0 and metrics["synthetic_eye_span_error_mm"] < 2.0,
                     "Synthetic metric error exceeds benchmark tolerance")
    return {"status": "PASS", "source_mode": doc["source_mode"], "model_path": str(model_path),
            "eye_span_mm": eye_span, "mesh_vertices": len(verts), "mesh_faces": len(faces), "metrics": metrics}
