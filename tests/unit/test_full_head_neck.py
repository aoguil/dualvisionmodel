"""Tests for Route-1 full head+ears+neck FLAME-compatible modeling and all-angle tracking."""
from __future__ import annotations

import io
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

from dualvision.canonical_assets import validate_canonical_frame
from dualvision.cli import main as cli_main
from dualvision.flame_head import (
    evaluate_head,
    evaluate_profile,
    extract_compact_profile,
    load_head_basis,
    load_head_profile_npz,
    save_head_profile_npz,
)
from dualvision.head_cues import HeadNeckSegmenter, ProfilePoseDetector
from dualvision.head_multiview import export_multiview_head_bundle, fit_multiview_head_neck
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.head_tracker import FullHeadTracker, project_safety_and_targets
from dualvision.verification import verify_bundle


def test_ict_head_neck_basis_anatomy_and_keepout_spheres() -> None:
    basis = load_head_basis()
    assert basis.topology == "ict_head_neck"
    assert basis.num_vertices == 11248
    assert basis.num_shape_modes == 24
    assert np.allclose(basis.lbs_weights.sum(axis=1), 1.0, atol=1e-4)

    ev = evaluate_head(basis)
    assert np.allclose(ev.anchors_head_mm["nose_tip"], [0.0, 0.0, 0.0], atol=1e-4)
    assert ev.anchors_head_mm["left_eye_outer"][0] > 35.0
    assert ev.anchors_head_mm["right_eye_outer"][0] < -35.0
    assert ev.anchors_head_mm["left_ear_helix"][0] > 75.0
    assert ev.anchors_head_mm["right_ear_helix"][0] < -75.0
    assert ev.anchors_head_mm["neck_front"][1] < -100.0
    assert ev.anchors_head_mm["crown"][1] > 120.0
    assert ev.anchors_head_mm["occiput"][2] < -180.0

    # Eyeball keepout spheres must flank midline symmetrically with ~15-30 mm radius
    spheres = ev.eye_keepout_head_mm
    assert spheres.shape == (2, 4)
    assert spheres[0, 0] > 20.0 and spheres[1, 0] < -20.0
    assert spheres[0, 3] > 14.0 and spheres[1, 3] > 14.0

    # Neck and ear semantic regions must be populated
    assert int((basis.region_labels == 5).sum()) > 100  # ear_left
    assert int((basis.region_labels == 6).sum()) > 100  # ear_right
    assert int((basis.region_labels == 8).sum()) > 500  # neck
    assert validate_canonical_frame(ev.canonical_mm_468)["ok"] is True


def test_5joint_lbs_neck_and_jaw_articulation() -> None:
    basis = load_head_basis()
    ev0 = evaluate_head(basis)
    ev_neck = evaluate_head(basis, neck_rotvec=np.array([0.0, np.deg2rad(25.0), 0.0]))

    # Skull remains canonical while neck bends relative to skull
    forehead_delta = np.linalg.norm(ev_neck.anchors_head_mm["forehead_center"] - ev0.anchors_head_mm["forehead_center"])
    neck_front_delta = np.linalg.norm(ev_neck.anchors_head_mm["neck_front"] - ev0.anchors_head_mm["neck_front"])
    neck_left_delta = np.linalg.norm(ev_neck.anchors_head_mm["neck_left"] - ev0.anchors_head_mm["neck_left"])
    assert forehead_delta < 1.0
    assert neck_front_delta > 3.0
    assert neck_left_delta > 25.0

    # Jaw opening drops chin while keeping forehead fixed
    ev_jaw = evaluate_head(basis, jaw_rotvec=np.array([np.deg2rad(15.0), 0.0, 0.0]))
    chin_drop = float(ev0.anchors_head_mm["chin_menton"][1] - ev_jaw.anchors_head_mm["chin_menton"][1])
    assert chin_drop > 5.0


class _MockChumpyArray:
    """Fake chumpy object pickled inside FLAME .pkl files."""

    def __init__(self, arr: np.ndarray) -> None:
        self.x = arr


def test_official_flame_pkl_dropin_loader_without_chumpy(tmp_path: Path) -> None:
    ict = load_head_basis()
    # Package ICT geometry into an official-format FLAME .pkl (meters, chumpy-wrapped arrays)
    v_meters = ict.v_template_mm / 1000.0
    s_meters = ict.shapedirs[:, :, :10] / 1000.0
    payload = {
        "v_template": _MockChumpyArray(v_meters),
        "f": ict.faces,
        "shapedirs": _MockChumpyArray(s_meters),
        "J_regressor": ict.J_regressor,
        "weights": ict.lbs_weights,
        "kintree_table": np.where(ict.kintree_table < 0, 4294967295, ict.kintree_table).astype(np.uint32),
    }

    # Force protocol=0 ASCII class reference starting with "chumpy." in pickle stream
    buf = io.BytesIO()
    pickle.dump(payload, buf, protocol=0)
    mod_bytes = _MockChumpyArray.__module__.encode("ascii")
    raw = buf.getvalue().replace(mod_bytes, b"chumpy.ch").replace(b"_MockChumpyArray", b"Ch")
    pkl_path = tmp_path / "generic_model.pkl"
    pkl_path.write_bytes(raw)

    loaded = load_head_basis(pkl_path)
    assert loaded.num_vertices == ict.num_vertices
    assert loaded.num_shape_modes == 10
    ev = evaluate_head(loaded)
    assert np.ptp(ev.vertices_head_mm[:, 1]) > 250.0
    assert validate_canonical_frame(ev.canonical_mm_468)["ok"] is True


def test_multiview_head_neck_fitting_and_all_angle_tracking(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=7)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="test_subj")
    assert fit.surface_fit_rmse_mm < 2.0
    assert fit.region_rmse_mm["ear_left"] < 2.0
    assert fit.region_rmse_mm["ear_right"] < 2.0
    assert fit.region_rmse_mm["neck"] < 2.5

    profile_path = save_head_profile_npz(fit.profile, tmp_path / "head_neck_profile.npz")
    assert profile_path.stat().st_size < 400 * 1024
    reloaded = load_head_profile_npz(profile_path)
    assert np.allclose(reloaded.v_personalized_mm, fit.profile.v_personalized_mm, atol=1e-4)

    tracker = FullHeadTracker(reloaded)
    for obs, truth in zip(ds.observations, ds.view_truths):
        st = tracker.track_stereo(
            landmarks_468_cam0_mm=obs.face_tri.points_cam0_mm if obs.face_tri else None,
            landmarks_468_mask=obs.face_tri.valid_mask if obs.face_tri else None,
            anchor_points_cam0_mm=obs.anchor_points_cam0_mm,
            skull_surface_cam0_mm=truth.skull_surface_cam0_mm,
            neck_surface_cam0_mm=truth.neck_surface_cam0_mm,
        )
        rot_err_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(st.R @ truth.R.T) - 1.0) * 0.5, -1.0, 1.0))))
        eye_err_mm = float(np.max(np.linalg.norm(st.eye_keepout_spheres_cam_mm[:, :3] - truth.eye_keepout_cam_mm[:, :3], axis=1)))
        neck_err_mm = float(np.linalg.norm(st.region_targets_cam_mm["neck_front"] - truth.anchors_cam_mm["neck_front"]))
        assert rot_err_deg < 2.5
        assert eye_err_mm < 3.0
        assert neck_err_mm < 5.5
        proj = project_safety_and_targets(st, ds.calibration)
        assert "eye_keepout_left" in proj["cam0_px"] and "neck_front" in proj["cam1_px"]

    out_dir = tmp_path / "bundle"
    report_path = export_multiview_head_bundle(
        fit, out_dir, subject_id="test_subj", source_mode="synthetic", calibration=ds.calibration,
        observations=ds.anchor_views_2d,
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["profile_npz_bytes"] < 400 * 1024
    assert verify_bundle(out_dir, require_benchmark_accuracy=False)["status"] == "PASS"


def test_head_cues_edge_models_instantiate_and_cli_head_model(tmp_path: Path) -> None:
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    with HeadNeckSegmenter() as seg, ProfilePoseDetector() as pose:
        s = seg.segment(blank)
        assert s.category_map.shape == (128, 128)
        p = pose.detect_view(blank)
        assert p.detected is False

    out_dir = tmp_path / "cli_head"
    rc = cli_main(["head-model", "--source", "synthetic-multiview", "--subject-id", "cli_test", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "head_neck_profile.npz").is_file()
    assert (out_dir / "head_neck_mesh.ply").is_file()
    assert (out_dir / "head_neck_report.json").is_file()
    assert (out_dir / "head_model.json").is_file()
