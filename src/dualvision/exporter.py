"""Write the metric head model bundle and the standalone NIR template module."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from .calibration import StereoCalibration
from .canonical_assets import DEFAULT_POI_IDX, NOSE_TIP_IDX, PNP_IDX, TESSELATION, validate_canonical_frame
from .head_model import HeadModelResult
from .landmarks import ViewLandmarks2D

if TYPE_CHECKING:
    from .capture import StereoFramePair


ARTIFACTS = {
    "landmarks_468_npz": "head_landmarks_468.npz",
    "canonical_table_py": "canonical_face_mm_personalized.py",
    "head_mesh_ply": "head_mesh.ply",
}
MODEL_JSON = "head_model.json"
COORDINATE_FRAME = {
    "name": "mediapipe_canonical_mm", "origin_vertex_idx": 1, "origin_vertex": 1,
    "origin_semantic": "nose_tip", "axes": {"x": "image_right_subject_left", "y": "up", "z": "toward_camera"},
    "handedness": "right_handed", "units": "mm",
}


def _template_source(model: HeadModelResult) -> str:
    tables = {
        "CANONICAL_MM": model.canonical_mm, "TESSELATION": TESSELATION,
        "MODEL5": model.model5_mm, "PNP_IDX": PNP_IDX,
    }
    source = ['"""Personalized MediaPipe 468 template in head-local millimeters."""',
              "from operator import index", "import numpy as np", ""]
    for name, table in tables.items():
        rows = ",\n".join(f"    {row!r}" for row in table.tolist())
        source.append(f"{name} = np.array([\n{rows},\n], dtype=np.{table.dtype.name})")
        source.append(f"{name}.setflags(write=False)\n")
    source.extend([
        "def offset_of(lm):", '    """Return the head-local mm offset of a MediaPipe index."""',
        "    idx = index(lm)", "    if not 0 <= idx < 468:",
        '        raise IndexError(f"Landmark index {idx} outside [0, 468)")',
        "    return CANONICAL_MM[idx]", "",
    ])
    return "\n".join(source)


def _sensors(calibration: StereoCalibration | None) -> dict:
    if calibration is None:
        return {"cam0": None, "cam1": None, "stereo_extrinsics_cam0_to_cam1": None}
    calibration.validate()
    sensors = {
        key: {"name": camera.name, "resolution": camera.resolution, "K": camera.K.tolist(),
              "dist_coeffs": camera.dist_coeffs.tolist()}
        for key, camera in (("cam0", calibration.cam0), ("cam1", calibration.cam1))
    }
    sensors["stereo_extrinsics_cam0_to_cam1"] = {
        "R": calibration.R.tolist(), "T_mm": calibration.T_mm.tolist(), "baseline_mm": calibration.baseline_mm,
        "calib_rms_px": calibration.stereo_rms_px, "calib_epipolar_median_px": calibration.epipolar_median_px,
        "calibration_pairs_used": calibration.pairs_used, "calibration_source": calibration.source_mode,
    }
    return sensors


def export_head_model(
    model: HeadModelResult, output_dir: str | Path, *, subject_id: str,
    source_mode: str, calibration: StereoCalibration | None = None,
    verification: dict | None = None, observations: tuple[ViewLandmarks2D, ViewLandmarks2D] | None = None,
    pair: StereoFramePair | None = None,
) -> Path:
    import trimesh

    if not subject_id.strip() or source_mode not in {"synthetic", "fixture", "adb_vicap_raw", "adb_isp", "ssh_vicap_raw"}:
        raise ValueError("Export needs a subject ID and valid source mode")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    canonical, pose, mask = model.canonical_mm, model.pose, model.triangulated_mask
    geom = validate_canonical_frame(canonical)
    if not geom["ok"]:
        raise ValueError(f"Invalid canonical mesh: {geom['errors']}")
    present_err = model.reproj_err_px[mask]
    roi_dist = cKDTree_distances(model.mesh.vertices, canonical)
    metrics = {
        "n_stereo_pairs_used": 1, "max_sync_delta_ms": None,
        "reproj_rmse_cam0_px": float(np.sqrt(np.mean(present_err[:, 0] ** 2))),
        "reproj_rmse_cam1_px": float(np.sqrt(np.mean(present_err[:, 1] ** 2))),
        "epipolar_err_median_px": float(np.median(model.epipolar_err_px[mask])), "fit_rmse_mm": model.fit_rmse_mm,
        "pnp_loo_rmse_px": None, "valid_stereo_landmarks": int(mask.sum()),
        "mesh_valid_vertex_ratio": float(np.mean(roi_dist <= 5.0)),
        "sgbm_consistent_points": model.mesh.stereo_cloud_points,
        "mesh_vertices_with_stereo_support": model.mesh.stereo_supported_vertices,
    }
    metrics.update(verification or {})
    poi = DEFAULT_POI_IDX
    xyz = model.vertices_cam_mm[poi]
    document = {
        "schema_version": "1.0.0", "subject_id": subject_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_mode": source_mode, "coordinate_frame": COORDINATE_FRAME, "sensors": _sensors(calibration),
        "pose": {
            "R": pose.R.tolist(), "t_mm": pose.t_mm.tolist(), "depth_mm": float(pose.t_mm[2]),
            "euler_deg": pose.euler_deg, "angles_deg": pose.angles_deg, "ok": True,
        },
        "head_model": {
            "num_vertices": 468, "topology": "mediapipe_468", "origin_vertex": NOSE_TIP_IDX,
            "eye_span_mm": geom["outer_eye_dist_33_263_mm"], "canonical_mm": canonical.tolist(),
            "vertices_cam_mm": model.vertices_cam_mm.tolist(), "vertex_confidence": model.vertex_confidence.tolist(),
            "triangulated_mask": mask.tolist(), "mesh_vertices": len(model.mesh.vertices),
            "mesh_faces": len(model.mesh.faces), "posterior_surface": "scaled_oval_prior",
        },
        "anthropometrics_mm": {
            "outer_eye_dist_33_263": geom["outer_eye_dist_33_263_mm"], "inner_eye_dist_133_362": geom["inner_eye_dist_133_362_mm"],
            "nose_to_chin_1_152": geom["nose_to_chin_1_152_mm"], "cheek_width_234_454": geom["cheek_width_234_454_mm"],
            "head_bbox_mm": {"min": geom["bbox_min_mm"], "max": geom["bbox_max_mm"]},
        },
        "poi": {
            "idx": poi, "default_idx": poi, "name": "mouth", "xyz_cam_mm": xyz.tolist(), "cam0_mm": xyz.tolist(),
            "canonical_mm": canonical[poi].tolist(), "rel_nose_mm": (xyz - pose.t_mm).tolist(),
        },
        "artifacts": ARTIFACTS, "verification": metrics,
    }
    arrays = {
        "canonical_mm": canonical, "vertices_cam_mm": model.vertices_cam_mm.astype(np.float32),
        "normals": model.normals, "area_mm2": model.area_mm2, "vertex_conf": model.vertex_confidence,
        "reproj_err_px": model.reproj_err_px, "model5_mm": model.model5_mm,
        "pnp_idx": PNP_IDX, "tesselation": TESSELATION,
    }
    if observations is not None:
        arrays["observations_px"] = np.stack([np.where(np.isfinite(v.points_px), v.points_px, 0) for v in observations])

    # Serialize before replacing any output. The JSON goes last and fingerprints the other files.
    with TemporaryDirectory(prefix=".dualvision-", dir=output) as staging_dir:
        staged = Path(staging_dir)
        np.savez_compressed(staged / ARTIFACTS["landmarks_468_npz"], **arrays)
        (staged / ARTIFACTS["canonical_table_py"]).write_text(_template_source(model), encoding="utf-8")
        mesh = trimesh.Trimesh(vertices=model.mesh.vertices, faces=model.mesh.faces, process=False)
        mesh.export(staged / ARTIFACTS["head_mesh_ply"], file_type="ply")
        document["artifact_sha256"] = {name: sha256((staged / name).read_bytes()).hexdigest() for name in ARTIFACTS.values()}
        (staged / MODEL_JSON).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in (*ARTIFACTS.values(), MODEL_JSON):
            (staged / name).replace(output / name)
    from .web_viewer import VIEWER_HTML_NAME, bake_single_view_vertex_colors, export_web_viewer

    colors_path = output / "head_vertex_colors.npy"
    if pair is not None and calibration is not None and source_mode != "synthetic":
        baked = bake_single_view_vertex_colors(
            model.mesh.vertices, model.mesh.faces, pose.R, pose.t_mm, pair, calibration
        )
        if baked is not None:
            np.save(colors_path, baked, allow_pickle=False)
        elif colors_path.is_file():
            colors_path.unlink()
    elif colors_path.is_file():
        colors_path.unlink()

    export_web_viewer(output, output / VIEWER_HTML_NAME)
    return output / MODEL_JSON


def cKDTree_distances(points: np.ndarray, queries: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    return cKDTree(points).query(queries)[0]
