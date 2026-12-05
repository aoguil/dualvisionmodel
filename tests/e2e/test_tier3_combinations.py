"""Tier 3: Pairwise Cross-Feature Integration E2E Tests (10 tests: T3-01..T3-10)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from .conftest import ARTIFACTS_DIR, DOCS_DIR, run_cli
from .fixtures.stereo_rig import (
    HeadScenarioSpec,
    RigSpec,
    build_personalized_canonical_mm,
    generate_calibration_sequence,
    generate_head_sequence,
    write_simulated_observations,
)
from .oracles.facetracking_oracle import (
    evaluate_gimbal_eye_safety_oracle,
    solve_pnp_32_and_5_oracle,
)
from .oracles.geometry_oracle import (
    validate_canonical_signs_and_bounds,
    validate_normals_areas_model5,
    validate_pose_and_angles,
)
from .oracles.schema_oracle import validate_output_bundle, validate_ply_mesh

pytestmark = pytest.mark.usefixtures("require_sut")


def test_t3_01_capture_to_calibration_and_rectification(tmp_path: Path) -> None:
    """T3-01 (F3 -> F4): FixtureFrameSource ChArUco pairs -> stereo calibration & rectification."""
    from dualvision.calibration import calibrate_stereo_from_pairs, compute_virtual_rectification
    from dualvision.capture import FixtureFrameSource

    cal_dir = tmp_path / "t3_cal"
    gt = generate_calibration_sequence(cal_dir, count=14, seed=101)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        pairs = src.capture_sequence(count=14, max_sync_delta_ms=17.0)
    calib = calibrate_stereo_from_pairs(pairs, board_config=gt["board"])
    assert calib.stereo_rms_px < 1.0
    assert calib.epipolar_median_px < 1.0
    rect = compute_virtual_rectification(calib, virtual_size=(1920, 1080))
    assert rect["map0_x"].shape == (1080, 1920) and rect["map1_x"].shape == (1080, 1920)


def test_t3_02_calibration_to_landmarks_and_triangulation(tmp_path: Path) -> None:
    """T3-02 (F4 -> F5): Calibrated asymmetric stereo rig + head sequence -> TriangulatedFace."""
    from dualvision.calibration import calibrate_stereo_from_pairs
    from dualvision.capture import FixtureFrameSource
    from dualvision.landmarks import detect_dual_view_landmarks
    from dualvision.triangulation import triangulate_landmarks

    cal_dir = tmp_path / "t3_02_cal"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=77)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])

    head_dir = tmp_path / "t3_02_head"
    generate_head_sequence(head_dir, spec=HeadScenarioSpec("t3_02", eye_span_mm=86.6), count=1)
    with FixtureFrameSource(head_dir, loop=False) as src:
        pair = src.capture_pair()
    v0, v1 = detect_dual_view_landmarks(pair)
    assert v0.detected and v1.detected
    tri = triangulate_landmarks(v0, v1, calib)
    assert int(tri.valid_mask.sum()) >= 400
    assert float(np.median(tri.reproj_err_px[tri.valid_mask])) < 1.5
    assert float(np.median(tri.epipolar_err_px[tri.valid_mask])) < 1.0


def test_t3_03_raw_bayer_capture_to_upright_landmark_detection() -> None:
    """T3-03 (F3 -> F5): BG10 (hflip=1,vflip=1) + RG10 raw demosaic/flip -> upright 2D landmarks."""
    from dualvision.capture import (
        CameraFrame,
        StereoFramePair,
        demosaic_and_normalize_raw10,
        pack_rkcif_raw10,
        unpack_rkcif_raw10,
    )
    from dualvision.landmarks import detect_dual_view_landmarks
    from .fixtures.stereo_rig import render_head_view

    rig = RigSpec()
    spec = HeadScenarioSpec("t3_03", eye_span_mm=86.6)
    canon = build_personalized_canonical_mm(spec).astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0])
    t = np.array([-15.0, 0.0, 480.0])
    pts_cam0 = (R @ canon.T).T + t[None, :]
    bgr0_up, _ = render_head_view(rig, 0, pts_cam0, R, t, scale=1.0, seed=55)
    bgr1_up, _ = render_head_view(rig, 1, pts_cam0, R, t, scale=1.0, seed=55)

    # Simulate sc530ai BG10 flipped (180 deg) + gc2093 RG10 upright
    b0_flip = bgr0_up[::-1, ::-1, :]
    h0, w0, _ = b0_flip.shape
    raw0 = np.zeros((h0, w0), dtype=np.uint16)
    raw0[0::2, 0::2] = b0_flip[0::2, 0::2, 0].astype(np.uint16) << 2
    raw0[0::2, 1::2] = b0_flip[0::2, 1::2, 1].astype(np.uint16) << 2
    raw0[1::2, 0::2] = b0_flip[1::2, 0::2, 1].astype(np.uint16) << 2
    raw0[1::2, 1::2] = b0_flip[1::2, 1::2, 2].astype(np.uint16) << 2

    h1, w1, _ = bgr1_up.shape
    raw1 = np.zeros((h1, w1), dtype=np.uint16)
    raw1[0::2, 0::2] = bgr1_up[0::2, 0::2, 2].astype(np.uint16) << 2
    raw1[0::2, 1::2] = bgr1_up[0::2, 1::2, 1].astype(np.uint16) << 2
    raw1[1::2, 0::2] = bgr1_up[1::2, 0::2, 1].astype(np.uint16) << 2
    raw1[1::2, 1::2] = bgr1_up[1::2, 1::2, 0].astype(np.uint16) << 2

    u0 = unpack_rkcif_raw10(pack_rkcif_raw10(raw0), width=w0, height=h0)
    u1 = unpack_rkcif_raw10(pack_rkcif_raw10(raw1), width=w1, height=h1)
    norm0 = demosaic_and_normalize_raw10(u0, "BG10", flip="hv")
    norm1 = demosaic_and_normalize_raw10(u1, "RG10", flip="none")

    pair = StereoFramePair(
        pair_id=0,
        cam0=CameraFrame("cam0_sc530ai", norm0, 1000.0, 0),
        cam1=CameraFrame("cam1_gc2093", norm1, 1001.0, 0),
        sync_delta_ms=1.0,
        source_mode="fixture",
    )
    v0, v1 = detect_dual_view_landmarks(pair)
    assert v0.detected and v1.detected
    # Forehead 10 must be above chin 152 in image Y, eye 33 left of eye 263 in image X
    assert v0.points_px[10, 1] < v0.points_px[152, 1]
    assert v0.points_px[33, 0] < v0.points_px[263, 0]
    assert v1.points_px[10, 1] < v1.points_px[152, 1]


def test_t3_04_triangulation_to_head_model_with_masked_noise() -> None:
    """T3-04 (F5 -> F6): TriangulatedFace with 20% masked/noisy landmarks -> full HeadModelResult."""
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    spec = HeadScenarioSpec("t3_04", eye_span_mm=94.0)
    canon_gt = build_personalized_canonical_mm(spec).astype(np.float64)
    R_gt = np.diag([1.0, -1.0, -1.0])
    t_gt = np.array([-10.0, 0.0, 490.0])
    pts_cam = (R_gt @ canon_gt.T).T + t_gt[None, :]
    rng = np.random.default_rng(19)
    noisy = pts_cam + rng.normal(0.0, 0.25, size=pts_cam.shape)
    valid = np.ones(468, dtype=bool)
    mask_idxs = rng.choice(np.arange(468), size=94, replace=False)
    valid[mask_idxs] = False
    valid[[1, 33, 263, 10, 152, 61, 291]] = True

    tri = TriangulatedFace(
        points_cam0_mm=noisy,
        valid_mask=valid,
        confidence=np.where(valid, 0.95, 0.0).astype(np.float32),
        reproj_err_px=np.full((468, 2), 0.3, dtype=np.float32),
        epipolar_err_px=np.full(468, 0.2, dtype=np.float32),
    )
    model = fit_head_model(tri)
    validate_canonical_signs_and_bounds(model.canonical_mm)
    validate_normals_areas_model5(model.canonical_mm, model.normals, model.area_mm2, model.model5_mm)
    validate_pose_and_angles(model.canonical_mm, model.vertices_cam_mm, model.pose.R, model.pose.t_mm)
    unmasked_err = np.linalg.norm(model.canonical_mm[valid] - canon_gt[valid], axis=1)
    assert float(np.median(unmasked_err)) <= 2.0


def test_t3_05_rectification_plus_head_model_dense_mesh_alignment(tmp_path: Path) -> None:
    """T3-05 (F4 + F6 -> Dense PLY): Virtual rectification + stereo head -> dense PLY within 3mm."""
    from dualvision.calibration import CameraIntrinsics, StereoCalibration, compute_virtual_rectification
    from dualvision.capture import FixtureFrameSource
    from dualvision.exporter import export_head_model
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    rig = RigSpec()
    c0 = CameraIntrinsics("cam0_sc530ai", rig.cam0_size, rig.K0.copy(), rig.D0.copy(), 0.1)
    c1 = CameraIntrinsics("cam1_gc2093", rig.cam1_size, rig.K1.copy(), rig.D1.copy(), 0.1)
    T = rig.T_01_mm.copy()
    tx = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]], dtype=np.float64)
    E = tx @ rig.R_01
    F = np.linalg.inv(rig.K1).T @ E @ np.linalg.inv(rig.K0)
    calib = StereoCalibration(c0, c1, rig.R_01.copy(), T, E, F, rig.baseline_mm, 0.1, 0.1)

    hdir = tmp_path / "dense_head"
    gt = generate_head_sequence(hdir, tmp_path / "dense_gt.json", spec=HeadScenarioSpec("dense"), rig=rig, count=1)
    with FixtureFrameSource(hdir, loop=False) as src:
        pair = src.capture_pair()
    rect = compute_virtual_rectification(calib, virtual_size=(1920, 1080))
    pts_cam = np.asarray(gt["vertices_cam0_mm_gt"], dtype=np.float64)
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    model = fit_head_model(tri, stereo_pair=pair, rectification=rect)
    out_dir = tmp_path / "dense_out"
    export_head_model(model, out_dir, subject_id="dense", source_mode="fixture")
    validate_ply_mesh(out_dir / "head_mesh.ply", canonical_mm=model.canonical_mm, max_landmark_dist_mm=3.0)


def test_t3_06_head_model_to_exporter_4_artifact_equivalence(tmp_path: Path) -> None:
    """T3-06 (F6 -> F7): HeadModelResult -> export_head_model -> reload preserves numerical equivalence."""
    from dualvision.exporter import export_head_model
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    canon = build_personalized_canonical_mm(HeadScenarioSpec("t3_06", eye_span_mm=91.5)).astype(np.float64)
    pts_cam = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([5.0, -5.0, 470.0])
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.full((468, 2), 0.2, dtype=np.float32),
        epipolar_err_px=np.full(468, 0.1, dtype=np.float32),
    )
    model = fit_head_model(tri)
    out_dir = tmp_path / "t3_06_out"
    export_head_model(model, out_dir, subject_id="t3_06", source_mode="synthetic")
    bundle = validate_output_bundle(out_dir)
    assert np.allclose(bundle["npz"]["canonical_mm"], model.canonical_mm, atol=1e-4)
    assert np.allclose(bundle["npz"]["normals"], model.normals, atol=1e-4)
    assert np.allclose(bundle["npz"]["area_mm2"], model.area_mm2, atol=1e-4)


def test_t3_07_exported_personalized_py_to_facetracking_5pt_32pt_pnp(tmp_path: Path) -> None:
    """T3-07 (F7 -> F2/facetracking): personalized .py -> FacePose 32-pt & oblique_det 5-pt agree on GT 2D."""
    from dualvision.calibration import calibrate_stereo_from_pairs, save_calibration
    from dualvision.capture import FixtureFrameSource

    rig = RigSpec()
    cal_dir = tmp_path / "t3_07_cal"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=82)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])
    cal_path = tmp_path / "calib_t3_07.json"
    save_calibration(calib, cal_path)

    head_dir = tmp_path / "t3_07_head"
    spec = HeadScenarioSpec("gt_96mm_t307", eye_span_mm=96.0, t_cam0_mm=(-15.0, 0.0, 490.0), seed=802)
    gt_head = generate_head_sequence(head_dir, tmp_path / "gt_t3_07.json", spec=spec, rig=rig, count=1)
    observations = write_simulated_observations(tmp_path / "t3_07_pixels.json", head_dir, gt_head)

    out_dir = tmp_path / "t3_07"
    res = run_cli(
        "scripts/run_dualvision.py",
        [
            "--source", "fixture",
            "--input-dir", str(head_dir),
            "--calib", str(cal_path),
            "--observations", str(observations),
            "--output-dir", str(out_dir),
            "--subject-id", "t3_07",
        ],
    )
    assert res.returncode == 0, res.stderr
    bundle = validate_output_bundle(out_dir)
    canon_py = np.asarray(bundle["py_module"].CANONICAL_MM, dtype=np.float64)
    pts2d_cam0 = np.asarray(gt_head["frames"][0]["pts_2d_cam0_px"], dtype=np.float64)
    pnp = solve_pnp_32_and_5_oracle(canon_py, pts2d_cam0, rig.K0, rig.D0, poi=13)
    assert pnp["poi_diff_mm"] <= 2.0
    assert pnp["obl_diff_deg"] <= 2.0
    assert pnp["rmse32_px"] < 2.0
    assert abs(float(pnp["t32_mm"][2]) - 490.0) <= 15.0


def test_t3_08_exported_bundle_to_gimbal_aim_eye_safety(tmp_path: Path) -> None:
    """T3-08 (F7 -> gimbal_aim): exported bundle triggers OK on mouth poi=13 & STOP on eye 33/263."""
    out_dir = tmp_path / "t3_08"
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "t3_08"])
    assert res.returncode == 0, res.stderr
    bundle = validate_output_bundle(out_dir)
    canon = bundle["npz"]["canonical_mm"]
    R = bundle["json"]["pose"]["R"]
    t_mm = bundle["json"]["pose"]["t_mm"]
    rig = RigSpec()
    ok_mouth = evaluate_gimbal_eye_safety_oracle(canon, R, t_mm, rig.K0, target_idx=13)
    stop_r = evaluate_gimbal_eye_safety_oracle(canon, R, t_mm, rig.K0, target_idx=33)
    stop_l = evaluate_gimbal_eye_safety_oracle(canon, R, t_mm, rig.K0, target_idx=263)
    assert ok_mouth["level"] in ("OK", "WARN") and ok_mouth["min_edge_cm"] > 1.0
    assert stop_r["level"] == "STOP" and stop_l["level"] == "STOP"


def test_t3_09_run_dualvision_output_passes_verify_e2e_cli(tmp_path: Path) -> None:
    """T3-09 (F7 -> F8): run_dualvision.py output passed directly to verify_e2e.py."""
    out_dir = tmp_path / "t3_09"
    r1 = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "t3_09"])
    assert r1.returncode == 0, r1.stderr
    r2 = run_cli("scripts/verify_e2e.py", ["--mode", "synthetic", "--output-dir", str(out_dir)])
    assert r2.returncode == 0, f"verify_e2e failed:\n{r2.stdout}\n{r2.stderr}"


def test_t3_10_saved_hw_check_artifacts_and_docs_consistency() -> None:
    """T3-10 (F3/Hardware -> F8): saved RV1126B hw_check artifacts match HARDWARE_VERIFICATION.md."""
    hw_dir = ARTIFACTS_DIR / "hw_check"
    assert hw_dir.is_dir()
    hw_doc = (DOCS_DIR / "HARDWARE_VERIFICATION.md").read_text(encoding="utf-8")
    assert "sc530ai" in hw_doc and "gc2093" in hw_doc
    report_path = hw_dir / "hw_check_report.json"
    if not report_path.is_file():
        candidates = sorted(hw_dir.glob("*.json"))
        assert candidates, f"Missing hw_check_report.json or diagnostic JSON in {hw_dir}"
        report_path = candidates[0]
    data = json.loads(report_path.read_text(encoding="utf-8"))
    text_dump = json.dumps(data).lower()
    assert "sc530ai" in text_dump and "gc2093" in text_dump
    assert data["checks"]["all_passed"] is True
    assert float(data["sync_summary_ms"]["max_ms"]) <= 17.0
    assert data["post_health"]["vpss_runtime_status"] != "error"
    assert len(data["pairs"]) >= 1
    assert data["pairs"][0]["cam0"]["image_stats"]["shape"][:2] in ([1616, 2880], [1620, 2880])
    assert data["pairs"][0]["cam1"]["image_stats"]["shape"][:2] == [1080, 1920]
