#!/usr/bin/env python3
"""Verify model artifacts and optionally rerun the RV1126B dual-camera hardware check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2

from check_rv1126b_dualcam import run_hw_check
from dualvision.canonical_assets import validate_canonical_frame
from dualvision.capture import DEFAULT_ADB_SERIAL, DEFAULT_SSH_USER
from dualvision.cli import head_model_parser, modeling_parser, run_head_model_cmd, run_model
from dualvision.flame_head import load_head_profile_bin, load_head_profile_npz
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.head_tracker import FullHeadTracker, project_safety_and_targets
from dualvision.nir_compat import verify_nir_consumer
from dualvision.verification import verify_bundle


def _verify_head_neck_bundle(destination: Path) -> dict:
    import numpy as np
    import open3d as o3d

    profile_path = destination / "head_neck_profile.npz"
    profile_bin_path = destination / "head_neck_profile.bin"
    ply_path = destination / "head_neck_mesh.ply"
    report_path = destination / "head_neck_report.json"
    for p in (profile_path, profile_bin_path, ply_path, report_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing head+neck deliverable: {p}")

    profile_bytes = profile_path.stat().st_size
    profile_bin_bytes = profile_bin_path.stat().st_size
    if profile_bytes >= 512 * 1024:
        raise ValueError(f"head_neck_profile.npz too large for Route-1 edge budget: {profile_bytes} bytes")
    profile = load_head_profile_npz(profile_path)
    parsed_bin = load_head_profile_bin(profile_bin_path)
    if parsed_bin["num_vertices"] != profile.num_vertices:
        raise ValueError(
            f"DVHP binary vertex mismatch: bin={parsed_bin['num_vertices']}, npz={profile.num_vertices}"
        )
    if not np.isfinite(profile.v_personalized_mm).all() or not np.isfinite(profile.lbs_weights).all():
        raise ValueError("Non-finite values in head_neck_profile.npz")
    if not np.allclose(profile.lbs_weights.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError("LBS weights do not sum to 1.0")
    canon_chk = validate_canonical_frame(profile.canonical_mm_468)
    if not canon_chk["ok"]:
        raise ValueError(f"Profile canonical_mm_468 failed frame contract: {canon_chk['errors']}")

    mesh_o3d = o3d.io.read_triangle_mesh(str(ply_path))
    verts = np.asarray(mesh_o3d.vertices)
    if len(verts) < 4000 or len(mesh_o3d.triangles) < 7000:
        raise ValueError(f"Unexpected head_neck_mesh.ply complexity: {len(verts)} verts, {len(mesh_o3d.triangles)} tris")
    if not mesh_o3d.is_edge_manifold() or not mesh_o3d.is_vertex_manifold():
        raise ValueError("head_neck_mesh.ply failed Open3D manifold check")
    height_mm = float(np.ptp(verts[:, 1]))
    width_mm = float(np.ptp(verts[:, 0]))
    depth_mm = float(np.ptp(verts[:, 2]))
    if height_mm < 220.0 or width_mm < 130.0 or depth_mm < 150.0:
        raise ValueError(f"head_neck_mesh.ply extent too small for full head+neck: {width_mm:.1f}x{height_mm:.1f}x{depth_mm:.1f} mm")

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    fit_metrics = rep["fit_metrics"]
    if fit_metrics["surface_fit_rmse_mm"] > 2.5:
        raise ValueError(f"Surface fit RMSE too high: {fit_metrics['surface_fit_rmse_mm']:.3f} mm")

    # Exercise all-angle tracking across frontal, +/-58 deg, -80 deg profile (no FaceMesh), and +20 deg neck
    ds = generate_synthetic_multiview_dataset()
    tracker = FullHeadTracker(profile)
    per_view = []
    for obs, truth in zip(ds.observations, ds.view_truths):
        st = tracker.track_stereo(
            landmarks_468_cam0_mm=obs.face_tri.points_cam0_mm if obs.face_tri else None,
            landmarks_468_mask=obs.face_tri.valid_mask if obs.face_tri else None,
            anchor_points_cam0_mm=obs.anchor_points_cam0_mm,
            skull_surface_cam0_mm=truth.skull_surface_cam0_mm,
            neck_surface_cam0_mm=truth.neck_surface_cam0_mm,
        )
        proj = project_safety_and_targets(st, ds.calibration)
        if len(proj["cam0_px"]) < 6 or len(proj["cam1_px"]) < 6:
            raise ValueError("Missing projected safety/target outputs")
        rot_err_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(st.R @ truth.R.T) - 1.0) * 0.5, -1.0, 1.0))))
        eye_err_mm = float(np.max(np.linalg.norm(st.eye_keepout_spheres_cam_mm[:, :3] - truth.eye_keepout_cam_mm[:, :3], axis=1)))
        neck_err_mm = float(np.linalg.norm(st.region_targets_cam_mm["neck_front"] - truth.anchors_cam_mm["neck_front"]))
        if rot_err_deg >= 2.5 or eye_err_mm >= 3.0 or neck_err_mm >= 5.5:
            raise ValueError(
                f"View {truth.pair_id} (yaw={truth.yaw_deg}) tracking outside limit: "
                f"rot={rot_err_deg:.2f}deg, eye={eye_err_mm:.2f}mm, neck={neck_err_mm:.2f}mm"
            )
        per_view.append({
            "pair_id": truth.pair_id,
            "true_yaw_deg": truth.yaw_deg,
            "regime": st.regime,
            "rot_err_deg": round(rot_err_deg, 3),
            "eye_keepout_err_mm": round(eye_err_mm, 3),
            "neck_target_err_mm": round(neck_err_mm, 3),
            "latency_ms": round(st.tracking_latency_ms, 3),
        })

    return {
        "status": "PASS",
        "profile_npz_bytes": profile_bytes,
        "profile_bin_bytes": profile_bin_bytes,
        "mesh_vertices": int(len(verts)),
        "mesh_faces": int(len(mesh_o3d.triangles)),
        "mesh_bbox_span_mm": [round(width_mm, 2), round(height_mm, 2), round(depth_mm, 2)],
        "fit_metrics": fit_metrics,
        "all_angle_tracking": per_view,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "bundle", "live", "all", "head-neck"), default="synthetic")
    parser.add_argument("--output-dir", type=Path, help="existing bundle directory for synthetic, bundle or all mode")
    parser.add_argument("--hardware-dir", type=Path, help="directory for live hardware images and diagnostics")
    parser.add_argument("--nir-dir", type=Path, help="trusted local facemesh_v2 source for read-only NIR compatibility checks")
    parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--ssh-host", help="Run live hardware check over Wi-Fi/LAN SSH instead of USB ADB")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--ssh", default="ssh")
    args = parser.parse_args()
    if args.mode == "bundle" and args.output_dir is None:
        parser.error("--mode bundle requires --output-dir")
    if args.mode == "live" and args.nir_dir is not None:
        parser.error("--nir-dir requires a model validation mode")
    workspace_artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    workspace_artifacts.mkdir(exist_ok=True)
    report = {}
    try:
        with TemporaryDirectory(dir=workspace_artifacts, prefix=".verify-") as temp:
            if args.mode == "head-neck":
                destination = args.output_dir
                if destination is None:
                    destination = Path(temp) / "head_neck"
                    run_head_model_cmd(head_model_parser().parse_args(["--source", "synthetic-multiview", "--output-dir", str(destination)]))
                report["model"] = verify_bundle(destination, require_benchmark_accuracy=False)
                report["head_neck"] = _verify_head_neck_bundle(destination)
                if args.nir_dir is not None:
                    report["nir_consumer"] = verify_nir_consumer(destination, args.nir_dir)
                if args.output_dir is None:
                    del report["model"]["model_path"]
            elif args.mode in {"synthetic", "bundle", "all"}:
                destination = args.output_dir
                if destination is None:
                    destination = Path(temp) / "synthetic"
                    run_model(modeling_parser().parse_args(["--source", "synthetic", "--output-dir", str(destination)]))
                report["model"] = verify_bundle(destination, require_benchmark_accuracy=args.mode != "bundle")
                if args.nir_dir is not None:
                    report["nir_consumer"] = verify_nir_consumer(destination, args.nir_dir)
                if args.output_dir is None:
                    del report["model"]["model_path"]
            if args.mode in {"live", "all"}:
                hardware_dir = args.hardware_dir or args.output_dir if args.mode == "live" else args.hardware_dir
                hardware = run_hw_check(
                    args.serial,
                    args.adb,
                    hardware_dir or Path(temp) / "hardware",
                    ssh_host=args.ssh_host,
                    ssh_user=args.ssh_user,
                    ssh_port=args.ssh_port,
                    ssh_key=args.ssh_key,
                    ssh_bin=args.ssh,
                )
                report["hardware"] = {
                    k: hardware[k] for k in ("checked_utc", "transport", "checks", "post_health", "sync_summary_ms")
                }
                if not hardware["checks"]["all_passed"]:
                    raise ValueError("Live RV1126B hardware check failed")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, SyntaxError, cv2.error) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc), **report}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps({"status": "PASS", **report}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
