"""Tier 1: Feature Functional & Contract E2E Tests (40 tests: 5 per feature F1..F8).

All tests are opaque-box against public APIs, CLI entrypoints, and disk artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict

import numpy as np
import pytest

from .conftest import (
    ARTIFACTS_DIR,
    DOCS_DIR,
    PROJECT_ROOT,
    require_live_adb_allowed,
    run_cli,
)
from .fixtures.canonical_assets_e2e import CANONICAL_MM as ORACLE_CANONICAL_MM
from .fixtures.canonical_assets_e2e import MODEL5 as ORACLE_MODEL5
from .fixtures.canonical_assets_e2e import PNP_IDX as ORACLE_PNP_IDX
from .fixtures.canonical_assets_e2e import TESSELATION as ORACLE_TESSELATION
from .fixtures.stereo_rig import (
    HeadScenarioSpec,
    RigSpec,
    build_personalized_canonical_mm,
    generate_calibration_sequence,
    generate_head_sequence,
)
from .oracles.facetracking_oracle import (
    evaluate_gimbal_eye_safety_oracle,
    solve_pnp_32_and_5_oracle,
    verify_facetracking_unmodified,
)
from .oracles.geometry_oracle import (
    compute_loo_pnp_rmse,
    sampson_epipolar_errors,
    validate_canonical_signs_and_bounds,
    validate_metric_scale_recovery,
    validate_normals_areas_model5,
    validate_pose_and_angles,
)
from .oracles.schema_oracle import (
    validate_head_model_json,
    validate_landmarks_npz,
    validate_output_bundle,
    validate_personalized_py,
    validate_ply_mesh,
)

pytestmark = pytest.mark.usefixtures("require_sut")


# ---------------------------------------------------------------------------
# F1: Research, Background & Interface Docs (5 cases)
# ---------------------------------------------------------------------------


def test_t1_f1_01_required_docs_exist_and_nonempty() -> None:
    required = [
        DOCS_DIR / "RESEARCH_AND_BACKGROUND.md",
        DOCS_DIR / "INTERFACE_SPEC.md",
        DOCS_DIR / "HARDWARE_VERIFICATION.md",
        PROJECT_ROOT / "README.md",
    ]
    for path in required:
        assert path.is_file(), f"Missing required documentation file: {path}"
        assert path.stat().st_size > 1000, f"Documentation file unexpectedly small (<1KB): {path}"


def test_t1_f1_02_research_doc_contains_history_and_github_urls() -> None:
    text = (DOCS_DIR / "RESEARCH_AND_BACKGROUND.md").read_text(encoding="utf-8")
    for token in ("sc530ai", "gc2093", "3e3544311e0fa78f"):
        assert token in text, f"RESEARCH_AND_BACKGROUND.md missing expected context token: {token}"
    assert any(k in text.lower() for k in ("sc450ai", "sc235hai", "imx415", "4 个摄像头", "four camera")), (
        "RESEARCH_AND_BACKGROUND.md missing 4-camera Codex history context"
    )
    github_urls = set(re.findall(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", text))
    assert len(github_urls) >= 5, f"Expected >= 5 distinct GitHub URLs, found {len(github_urls)}"


def test_t1_f1_03_interface_doc_defines_all_4_artifacts_and_facetracking_contract() -> None:
    text = (DOCS_DIR / "INTERFACE_SPEC.md").read_text(encoding="utf-8")
    for token in (
        "head_model.json",
        "head_landmarks_468.npz",
        "canonical_face_mm_personalized.py",
        "head_mesh.ply",
        "CANONICAL_MM",
        "PNP_IDX",
        "MODEL5",
        "NORMALS",
        "AREA_MM2",
        "TESSELATION",
    ):
        assert token in text, f"INTERFACE_SPEC.md missing required contract symbol/artifact: {token}"
    assert "mediapipe_canonical_mm" in text or "canonical" in text.lower()


def test_t1_f1_04_hardware_verification_doc_records_live_adb_results() -> None:
    text = (DOCS_DIR / "HARDWARE_VERIFICATION.md").read_text(encoding="utf-8")
    for token in ("3e3544311e0fa78f", "sc530ai", "gc2093", "1920x1080"):
        assert token in text, f"HARDWARE_VERIFICATION.md missing hardware token: {token}"
    assert "2880x1616" in text or "2880x1620" in text
    assert "30" in text and "ms" in text.lower()


def test_t1_f1_05_readme_documents_reproducible_cli_commands() -> None:
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "run_dualvision.py" in text
    assert "verify_e2e.py" in text


# ---------------------------------------------------------------------------
# F2: Host Environment & canonical_assets.py (5 cases)
# ---------------------------------------------------------------------------


def test_t1_f2_01_runtime_packages_importable() -> None:
    import cv2  # noqa: F401
    import dualvision  # noqa: F401
    import mediapipe  # noqa: F401
    import numpy  # noqa: F401
    import onnxruntime  # noqa: F401
    import open3d  # noqa: F401
    import scipy  # noqa: F401
    import trimesh  # noqa: F401


def _canon_generic(mod: Any) -> np.ndarray:
    if hasattr(mod, "CANONICAL_MM_GENERIC"):
        return mod.CANONICAL_MM_GENERIC
    return mod.CANONICAL_MM


def _model5_generic(mod: Any) -> np.ndarray:
    if hasattr(mod, "MODEL5_GENERIC"):
        return mod.MODEL5_GENERIC
    return mod.MODEL5


def test_t1_f2_02_canonical_mm_matches_facetracking_oracle() -> None:
    import dualvision.canonical_assets as ca

    arr = np.asarray(_canon_generic(ca))
    assert arr.shape == (468, 3)
    assert arr.dtype == np.float32
    assert np.allclose(arr, ORACLE_CANONICAL_MM, atol=1e-4)


def test_t1_f2_03_pnp_idx_and_model5_match_oracle() -> None:
    import dualvision.canonical_assets as ca

    assert list(ca.PNP_IDX) == ORACLE_PNP_IDX.tolist()
    m5 = np.asarray(_model5_generic(ca))
    assert m5.shape == (5, 3)
    assert np.allclose(m5, ORACLE_MODEL5, atol=1e-4)


def test_t1_f2_04_tesselation_matches_oracle() -> None:
    from dualvision.canonical_assets import TESSELATION

    tess = np.asarray(TESSELATION)
    assert tess.shape == (2556, 2)
    assert tess.dtype == np.uint16
    assert tess.min() >= 0 and tess.max() < 468
    sut_edges = {tuple(sorted((int(a), int(b)))) for a, b in tess}
    ora_edges = {tuple(sorted((int(a), int(b)))) for a, b in ORACLE_TESSELATION}
    assert sut_edges == ora_edges


def test_t1_f2_05_canonical_template_signs_and_eye_span() -> None:
    import dualvision.canonical_assets as ca

    canon = _canon_generic(ca)
    validate_canonical_signs_and_bounds(canon)
    span = float(np.linalg.norm(canon[33] - canon[263]))
    assert abs(span - 86.6) <= 0.05


# ---------------------------------------------------------------------------
# F3: RV1126B Dual-Cam Capture & Sync Bridge (5 cases)
# ---------------------------------------------------------------------------


def test_t1_f3_01_synthetic_frame_source_pair_contract(tmp_path: Path) -> None:
    from dualvision import capture as cap_mod

    if hasattr(cap_mod, "SyntheticFrameSource"):
        src = cap_mod.SyntheticFrameSource()
    else:
        fixture_dir = tmp_path / "synth_src"
        generate_head_sequence(fixture_dir, spec=HeadScenarioSpec("f3_synth"), count=1)
        src = cap_mod.FixtureFrameSource(fixture_dir)

    pair = src.capture_pair(max_sync_delta_ms=17.0)
    assert pair.cam0.sensor_id == "cam0_sc530ai"
    assert pair.cam1.sensor_id == "cam1_gc2093"
    assert pair.cam0.image_bgr.dtype == np.uint8 and pair.cam0.image_bgr.shape in ((1616, 2880, 3), (1620, 2880, 3))
    assert pair.cam1.image_bgr.dtype == np.uint8 and pair.cam1.image_bgr.shape == (1080, 1920, 3)
    assert pair.sync_delta_ms <= 17.0


def test_t1_f3_02_fixture_frame_source_sequence_order_and_sync(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource

    fdir = tmp_path / "seq_fixture"
    generate_head_sequence(fdir, spec=HeadScenarioSpec("seq3", sync_delta_ms=4.5), count=3)
    with FixtureFrameSource(fdir, loop=False) as src:
        pairs = src.capture_sequence(count=3, max_sync_delta_ms=17.0)
    assert len(pairs) == 3
    indices = [p.cam0.frame_index for p in pairs]
    assert indices == sorted(indices)
    for p in pairs:
        expected_dt = abs(p.cam0.timestamp_ms - p.cam1.timestamp_ms)
        assert abs(p.sync_delta_ms - expected_dt) < 1e-6
        assert p.sync_delta_ms <= 17.0


def test_t1_f3_03_raw_bayer_bg10_rg10_demosaic_and_flip_normalization() -> None:
    from dualvision.capture import demosaic_and_normalize_raw10, pack_rkcif_raw10, unpack_rkcif_raw10

    # Create asymmetric upright scene (bright red patch in top-left, dark blue in bottom-right)
    h0, w0 = 256, 320
    upright = np.full((h0, w0, 3), 200, dtype=np.uint16)
    upright[:64, :80, :] = [40, 40, 900]  # BGR red in top-left
    # Simulate 180-deg flipped BG10 sensor buffer (hflip=1, vflip=1)
    flipped = upright[::-1, ::-1, :]
    bayer_bg = np.zeros((h0, w0), dtype=np.uint16)
    bayer_bg[0::2, 0::2] = flipped[0::2, 0::2, 0]
    bayer_bg[0::2, 1::2] = flipped[0::2, 1::2, 1]
    bayer_bg[1::2, 0::2] = flipped[1::2, 0::2, 1]
    bayer_bg[1::2, 1::2] = flipped[1::2, 1::2, 2]

    packed = pack_rkcif_raw10(bayer_bg)
    unpacked = unpack_rkcif_raw10(packed, width=w0, height=h0)
    bgr = demosaic_and_normalize_raw10(unpacked, pixelformat="BG10", flip="hv")
    assert bgr.dtype == np.uint8 and bgr.shape == (h0, w0, 3)
    assert bgr[:40, :40, 2].mean() > bgr[:40, :40, 0].mean()  # top-left restored to red
    assert bgr.mean() > 0


def test_t1_f3_04_check_rv1126b_dualcam_help_and_saved_hw_artifacts() -> None:
    res = run_cli("scripts/check_rv1126b_dualcam.py", ["--help"], timeout_s=30)
    assert res.returncode == 0, res.stderr
    hw_dir = ARTIFACTS_DIR / "hw_check"
    assert hw_dir.is_dir(), f"Missing {hw_dir}"
    files = list(hw_dir.iterdir())
    assert any(f.stat().st_size > 0 for f in files), "artifacts/hw_check/ has no non-empty diagnostic files"


@pytest.mark.live_adb
def test_t1_f3_05_live_adb_capture_and_vpss_health(tmp_path: Path) -> None:
    require_live_adb_allowed()
    out_dir = tmp_path / "live_hw"
    res = run_cli("scripts/check_rv1126b_dualcam.py", ["--output-dir", str(out_dir)], timeout_s=90)
    assert res.returncode == 0, f"Live ADB hardware check failed:\n{res.stdout}\n{res.stderr}"
    report_path = out_dir / "hw_check_report.json"
    assert report_path.is_file(), f"Missing {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["checks"]["all_passed"] is True
    assert report["post_health"]["vpss_runtime_status"] != "error"
    assert float(report["sync_summary_ms"]["max_ms"]) <= 17.0
    assert len(report["pairs"]) >= 1
    assert report["pairs"][0]["cam0"]["image_stats"]["shape"][:2] in ([1616, 2880], [1620, 2880])
    assert report["pairs"][0]["cam1"]["image_stats"]["shape"][:2] == [1080, 1920]


# ---------------------------------------------------------------------------
# F4: Heterogeneous Stereo Calibration (5 cases)
# ---------------------------------------------------------------------------


def _run_synthetic_calibration(tmp_path: Path, count: int = 14):
    from dualvision.calibration import calibrate_stereo_from_pairs
    from dualvision.capture import FixtureFrameSource

    rig = RigSpec()
    cal_dir = tmp_path / "calib_seq"
    gt = generate_calibration_sequence(cal_dir, tmp_path / "calib_gt.json", rig=rig, count=count, seed=42)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        pairs = src.capture_sequence(count=count, max_sync_delta_ms=17.0)
    calib = calibrate_stereo_from_pairs(pairs, board_config=gt["board"])
    return rig, gt, calib


def test_t1_f4_01_asymmetric_stereo_calibration_accuracy(tmp_path: Path) -> None:
    rig, _, calib = _run_synthetic_calibration(tmp_path)
    assert calib.cam0.resolution == rig.cam0_size
    assert calib.cam1.resolution == rig.cam1_size
    fx0_err = abs(calib.cam0.K[0, 0] - rig.K0[0, 0]) / rig.K0[0, 0]
    fx1_err = abs(calib.cam1.K[0, 0] - rig.K1[0, 0]) / rig.K1[0, 0]
    assert fx0_err <= 0.025, f"cam0 fx error {fx0_err:.3%} > 2.5%"
    assert fx1_err <= 0.025, f"cam1 fx error {fx1_err:.3%} > 2.5%"
    assert abs(calib.baseline_mm - rig.baseline_mm) <= 2.0
    trace_val = np.clip((np.trace(calib.R @ rig.R_01.T) - 1.0) * 0.5, -1.0, 1.0)
    rot_err_deg = float(np.degrees(np.arccos(trace_val)))
    assert rot_err_deg <= 0.5, f"Rotation error {rot_err_deg:.3f} deg > 0.5 deg"


def test_t1_f4_02_calibration_rms_and_epipolar_errors(tmp_path: Path) -> None:
    _, _, calib = _run_synthetic_calibration(tmp_path)
    assert calib.stereo_rms_px < 1.0
    assert calib.epipolar_median_px < 1.0


def test_t1_f4_03_calibration_json_roundtrip(tmp_path: Path) -> None:
    from dualvision.calibration import load_calibration, save_calibration

    _, _, calib = _run_synthetic_calibration(tmp_path)
    cal_path = tmp_path / "stereo_calib.json"
    save_calibration(calib, cal_path)
    loaded = load_calibration(cal_path)
    assert np.allclose(loaded.cam0.K, calib.cam0.K, atol=1e-9)
    assert np.allclose(loaded.cam1.K, calib.cam1.K, atol=1e-9)
    assert np.allclose(loaded.cam0.dist_coeffs, calib.cam0.dist_coeffs, atol=1e-9)
    assert np.allclose(loaded.cam1.dist_coeffs, calib.cam1.dist_coeffs, atol=1e-9)
    assert np.allclose(loaded.R, calib.R, atol=1e-9)
    assert np.allclose(loaded.T_mm, calib.T_mm, atol=1e-9)
    assert np.allclose(loaded.E, calib.E, atol=1e-9)
    assert np.allclose(loaded.F, calib.F, atol=1e-9)
    assert abs(loaded.baseline_mm - calib.baseline_mm) < 1e-9


def test_t1_f4_04_virtual_rectification_contracts(tmp_path: Path) -> None:
    import cv2
    from dualvision.calibration import compute_virtual_rectification

    rig, gt, calib = _run_synthetic_calibration(tmp_path)
    rect = compute_virtual_rectification(calib, virtual_size=(1920, 1080))
    for k in ("R1", "R2", "P1", "P2", "Q", "map0_x", "map0_y", "map1_x", "map1_y", "virtual_size"):
        assert k in rect, f"Rectification dict missing key: {k}"
    assert rect["map0_x"].shape == (1080, 1920)
    assert rect["map1_x"].shape == (1080, 1920)
    assert np.allclose(rect["R1"] @ rect["R1"].T, np.eye(3), atol=1e-5)
    assert np.allclose(rect["R2"] @ rect["R2"].T, np.eye(3), atol=1e-5)

    pts0 = np.asarray(gt["frames"][0]["corners_2d_cam0_px"], dtype=np.float64).reshape(-1, 1, 2)
    pts1 = np.asarray(gt["frames"][0]["corners_2d_cam1_px"], dtype=np.float64).reshape(-1, 1, 2)
    u0 = cv2.undistortPoints(pts0, calib.cam0.K, calib.cam0.dist_coeffs, R=rect["R1"], P=rect["P1"]).reshape(-1, 2)
    u1 = cv2.undistortPoints(pts1, calib.cam1.K, calib.cam1.dist_coeffs, R=rect["R2"], P=rect["P2"]).reshape(-1, 2)
    assert float(np.median(np.abs(u0[:, 1] - u1[:, 1]))) < 0.8


def test_t1_f4_05_fundamental_matrix_sampson_and_essential_rank2(tmp_path: Path) -> None:
    _, gt, calib = _run_synthetic_calibration(tmp_path)
    p0 = np.asarray(gt["frames"][0]["corners_2d_cam0_px"], dtype=np.float64)
    p1 = np.asarray(gt["frames"][0]["corners_2d_cam1_px"], dtype=np.float64)
    sampson = sampson_epipolar_errors(calib.F, p0, p1)
    assert float(np.median(sampson)) < 1.0
    _, sv, _ = np.linalg.svd(calib.E)
    assert abs(sv[0] - sv[1]) / max(sv[0], 1e-9) < 1e-3
    assert sv[2] < 1e-4


# ---------------------------------------------------------------------------
# F5: Dual-View Landmarks & 3D Triangulation (5 cases)
# ---------------------------------------------------------------------------


def _make_rig_calibration():
    from dualvision.calibration import CameraIntrinsics, StereoCalibration
    import cv2

    rig = RigSpec()
    c0 = CameraIntrinsics("cam0_sc530ai", rig.cam0_size, rig.K0.copy(), rig.D0.copy(), 0.1)
    c1 = CameraIntrinsics("cam1_gc2093", rig.cam1_size, rig.K1.copy(), rig.D1.copy(), 0.1)
    T = rig.T_01_mm.copy()
    tx = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]], dtype=np.float64)
    E = tx @ rig.R_01
    F = np.linalg.inv(rig.K1).T @ E @ np.linalg.inv(rig.K0)
    return rig, StereoCalibration(c0, c1, rig.R_01.copy(), T, E, F, rig.baseline_mm, 0.1, 0.1)


def test_t1_f5_01_dual_view_landmark_detection_on_synthetic_head(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource
    from dualvision.landmarks import detect_dual_view_landmarks

    hdir = tmp_path / "head_det"
    generate_head_sequence(hdir, spec=HeadScenarioSpec("generic_86mm"), count=1)
    with FixtureFrameSource(hdir, loop=False) as src:
        pair = src.capture_pair()
    view0, view1 = detect_dual_view_landmarks(pair)
    for view, (W, H) in ((view0, (2880, 1616)), (view1, (1920, 1080))):
        assert view.detected is True
        assert view.points_px.shape == (468, 2) and view.points_px.dtype == np.float32
        assert view.confidence.shape == (468,) and view.confidence.dtype == np.float32
        assert float(view.confidence.min()) >= 0.0 and float(view.confidence.max()) <= 1.0
        x0, y0, x1, y1 = view.bbox_xyxy
        assert 0.0 <= x0 < x1 <= W and 0.0 <= y0 < y1 <= H


def test_t1_f5_02_triangulation_3d_accuracy_with_noisy_2d() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    spec = HeadScenarioSpec("noisy_tri", eye_span_mm=86.6, t_cam0_mm=(-15.0, 0.0, 480.0))
    canon = build_personalized_canonical_mm(spec).astype(np.float64)
    R = np.diag([1.0, -1.0, -1.0])
    pts_gt = (R @ canon.T).T + np.asarray(spec.t_cam0_mm)[None, :]
    rng = np.random.default_rng(11)
    p0 = rig.project_points(pts_gt, 0) + rng.normal(0.0, 0.4, size=(468, 2))
    p1 = rig.project_points(pts_gt, 1) + rng.normal(0.0, 0.4, size=(468, 2))
    v0 = ViewLandmarks2D(p0.astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(p1.astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")

    tri = triangulate_landmarks(v0, v1, calib)
    assert tri.points_cam0_mm.shape == (468, 3) and tri.points_cam0_mm.dtype == np.float64
    assert int(tri.valid_mask.sum()) >= 400
    err_3d = np.linalg.norm(tri.points_cam0_mm[tri.valid_mask] - pts_gt[tri.valid_mask], axis=1)
    assert float(np.median(err_3d)) <= 1.5


def test_t1_f5_03_triangulation_reprojection_error_bounds() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    canon = build_personalized_canonical_mm(HeadScenarioSpec("reproj")).astype(np.float64)
    pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 480.0])
    v0 = ViewLandmarks2D(rig.project_points(pts_gt, 0).astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(rig.project_points(pts_gt, 1).astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
    tri = triangulate_landmarks(v0, v1, calib)
    assert tri.reproj_err_px.shape == (468, 2) and tri.reproj_err_px.dtype == np.float32
    assert float(np.median(tri.reproj_err_px[tri.valid_mask, 0])) <= 1.5
    assert float(np.median(tri.reproj_err_px[tri.valid_mask, 1])) <= 1.5


def test_t1_f5_04_triangulation_epipolar_error_bounds() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    canon = build_personalized_canonical_mm(HeadScenarioSpec("epip")).astype(np.float64)
    pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 480.0])
    v0 = ViewLandmarks2D(rig.project_points(pts_gt, 0).astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(rig.project_points(pts_gt, 1).astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
    tri = triangulate_landmarks(v0, v1, calib)
    assert tri.epipolar_err_px.shape == (468,) and tri.epipolar_err_px.dtype == np.float32
    assert float(np.median(tri.epipolar_err_px[tri.valid_mask])) <= 1.0


def test_t1_f5_05_triangulation_preserves_multi_scale_eye_span() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    for span in (73.61, 99.59):
        canon = build_personalized_canonical_mm(HeadScenarioSpec(f"s_{span}", eye_span_mm=span)).astype(np.float64)
        pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 450.0])
        v0 = ViewLandmarks2D(rig.project_points(pts_gt, 0).astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
        v1 = ViewLandmarks2D(rig.project_points(pts_gt, 1).astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
        tri = triangulate_landmarks(v0, v1, calib)
        measured = float(np.linalg.norm(tri.points_cam0_mm[33] - tri.points_cam0_mm[263]))
        assert abs(measured - span) <= 2.0


# ---------------------------------------------------------------------------
# F6: Metric 3D Head Model & Dense Mesh Fitting (5 cases)
# ---------------------------------------------------------------------------


def _build_head_model_from_spec(spec: HeadScenarioSpec):
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    canon = build_personalized_canonical_mm(spec).astype(np.float64)
    from .fixtures.stereo_rig import _rodrigues_from_euler

    R_gt = np.diag([1.0, -1.0, -1.0]) @ _rodrigues_from_euler(spec.pitch_deg, spec.yaw_deg, spec.roll_deg)
    t_gt = np.asarray(spec.t_cam0_mm, dtype=np.float64)
    pts_cam = (R_gt @ canon.T).T + t_gt[None, :]
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.full((468, 2), 0.2, dtype=np.float32),
        epipolar_err_px=np.full(468, 0.1, dtype=np.float32),
    )
    return canon, R_gt, t_gt, fit_head_model(tri)


def test_t1_f6_01_head_model_canonical_signs_and_origin() -> None:
    _, _, _, model = _build_head_model_from_spec(HeadScenarioSpec("f6_signs"))
    validate_canonical_signs_and_bounds(model.canonical_mm)


def test_t1_f6_02_head_model_pose_and_angles_oracle() -> None:
    _, _, _, model = _build_head_model_from_spec(HeadScenarioSpec("f6_pose"))
    validate_pose_and_angles(
        model.canonical_mm,
        model.vertices_cam_mm,
        model.pose.R,
        model.pose.t_mm,
        angles_deg=model.pose.angles_deg,
        euler_deg=model.pose.euler_deg,
    )
    assert np.allclose(model.pose.R, np.diag([1.0, -1.0, -1.0]), atol=1e-2)


def test_t1_f6_03_head_model_preserves_personalized_scale_and_shape() -> None:
    spec = HeadScenarioSpec("f6_112", eye_span_mm=96.99, chin_offset_mm=(0.0, -5.0, 0.0))
    canon_gt, _, _, model = _build_head_model_from_spec(spec)
    validate_metric_scale_recovery(model.canonical_mm, gt_eye_span_mm=96.99, tol_mm=2.0)
    rmse = float(np.sqrt(np.mean(np.sum((model.canonical_mm - canon_gt) ** 2, axis=1))))
    assert rmse < 2.0, f"Personalized 3D shape RMSE {rmse:.3f} mm >= 2.0 mm"


def test_t1_f6_04_normals_area_and_model5_contracts() -> None:
    _, _, _, model = _build_head_model_from_spec(HeadScenarioSpec("f6_geom"))
    validate_normals_areas_model5(model.canonical_mm, model.normals, model.area_mm2, model.model5_mm)


def test_t1_f6_05_dense_ply_mesh_validity_and_coverage(tmp_path: Path) -> None:
    from dualvision.exporter import export_head_model

    _, _, _, model = _build_head_model_from_spec(HeadScenarioSpec("f6_ply"))
    out_dir = tmp_path / "f6_export"
    export_head_model(model, out_dir, subject_id="f6_ply", source_mode="synthetic")
    validate_ply_mesh(out_dir / "head_mesh.ply", canonical_mm=model.canonical_mm, max_landmark_dist_mm=3.0)


# ---------------------------------------------------------------------------
# F7: Exporters, Synthetic Rig & E2E CLI (5 cases)
# ---------------------------------------------------------------------------


def test_t1_f7_01_run_dualvision_synthetic_cli_creates_all_4_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    res = run_cli(
        "scripts/run_dualvision.py",
        ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "test_s1"],
    )
    assert res.returncode == 0, f"run_dualvision.py failed:\n{res.stdout}\n{res.stderr}"
    for name in ("head_model.json", "head_landmarks_468.npz", "canonical_face_mm_personalized.py", "head_mesh.ply"):
        assert (out_dir / name).is_file(), f"Missing exported artifact: {out_dir / name}"


def test_t1_f7_02_exported_head_model_json_schema(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_json"
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "s_json"])
    assert res.returncode == 0, res.stderr
    doc = validate_head_model_json(out_dir / "head_model.json")
    assert doc["subject_id"] == "s_json"


def test_t1_f7_03_exported_head_landmarks_npz_schema(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_npz"
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "s_npz"])
    assert res.returncode == 0, res.stderr
    validate_landmarks_npz(out_dir / "head_landmarks_468.npz")


def test_t1_f7_04_exported_personalized_py_dropin_api(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_py"
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "s_py"])
    assert res.returncode == 0, res.stderr
    npz = validate_landmarks_npz(out_dir / "head_landmarks_468.npz")
    validate_personalized_py(out_dir / "canonical_face_mm_personalized.py", expected_npz=npz)


def test_t1_f7_05_synthetic_cli_reproducibility(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    r1 = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_a), "--subject-id", "repro"])
    r2 = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_b), "--subject-id", "repro"])
    assert r1.returncode == 0 and r2.returncode == 0
    b1 = validate_output_bundle(out_a)
    b2 = validate_output_bundle(out_b)
    diff = float(np.max(np.abs(b1["npz"]["canonical_mm"] - b2["npz"]["canonical_mm"])))
    assert diff < 1e-4, f"Non-reproducible CANONICAL_MM diff={diff:.4e} mm"


# ---------------------------------------------------------------------------
# F8: Opaque-Box Verification CLI & facetracking Compatibility (5 cases)
# ---------------------------------------------------------------------------


def test_t1_f8_01_verify_e2e_synthetic_cli_passes_with_structured_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "verify_out"
    r_run = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "v1"])
    assert r_run.returncode == 0, r_run.stderr
    r_ver = run_cli("scripts/verify_e2e.py", ["--mode", "synthetic", "--output-dir", str(out_dir)])
    assert r_ver.returncode == 0, f"verify_e2e.py failed:\n{r_ver.stdout}\n{r_ver.stderr}"
    # Output must contain structured JSON or quantitative metrics
    assert "{" in r_ver.stdout or "PASS" in r_ver.stdout.upper()


def _run_calibrated_96mm_fixture(tmp_path: Path, subject_id: str) -> tuple[RigSpec, Dict[str, Any], Dict[str, Any]]:
    from dualvision.calibration import calibrate_stereo_from_pairs, save_calibration
    from dualvision.capture import FixtureFrameSource
    from .fixtures.stereo_rig import write_simulated_observations

    rig = RigSpec()
    cal_dir = tmp_path / "cal_96"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=82)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])
    cal_path = tmp_path / "calib_96.json"
    save_calibration(calib, cal_path)

    head_dir = tmp_path / "head_96"
    spec = HeadScenarioSpec("gt_96mm", eye_span_mm=96.0, t_cam0_mm=(-15.0, 0.0, 490.0), seed=802)
    gt_head = generate_head_sequence(head_dir, tmp_path / "gt_head_96.json", spec=spec, rig=rig, count=1)
    observations = write_simulated_observations(tmp_path / "head_96_pixels.json", head_dir, gt_head)

    out_dir = tmp_path / f"out_{subject_id}"
    r_run = run_cli(
        "scripts/run_dualvision.py",
        [
            "--source", "fixture",
            "--input-dir", str(head_dir),
            "--calib", str(cal_path),
            "--observations", str(observations),
            "--output-dir", str(out_dir),
            "--subject-id", subject_id,
        ],
    )
    assert r_run.returncode == 0, f"run_dualvision.py failed:\n{r_run.stdout}\n{r_run.stderr}"
    bundle = validate_output_bundle(out_dir)
    return rig, gt_head, bundle


def test_t1_f8_02_downstream_pnp_facepose_and_oblique_det_oracle(tmp_path: Path) -> None:
    rig, gt_head, bundle = _run_calibrated_96mm_fixture(tmp_path, subject_id="pnp_96")
    canon = bundle["npz"]["canonical_mm"]
    pts2d_cam0 = np.asarray(gt_head["frames"][0]["pts_2d_cam0_px"], dtype=np.float64)
    res = solve_pnp_32_and_5_oracle(canon, pts2d_cam0, rig.K0, rig.D0, poi=13)
    res_gen = solve_pnp_32_and_5_oracle(ORACLE_CANONICAL_MM, pts2d_cam0, rig.K0, rig.D0, poi=13)
    pers_depth_err = abs(float(res["t32_mm"][2]) - 490.0)
    gen_depth_err = abs(float(res_gen["t32_mm"][2]) - 490.0)
    assert pers_depth_err <= 15.0, f"Personalized PnP depth error {pers_depth_err:.2f} mm > 15.0 mm"
    assert pers_depth_err < gen_depth_err * 0.5, (
        f"Personalized depth err {pers_depth_err:.2f} mm not < 0.5 * generic {gen_depth_err:.2f} mm"
    )
    assert res["rmse32_px"] < 2.0
    assert res["poi_diff_mm"] <= 2.0
    assert res["obl_diff_deg"] <= 2.0


def test_t1_f8_03_downstream_gimbal_aim_eye_safety_oracle(tmp_path: Path) -> None:
    out_dir = tmp_path / "gimbal_compat"
    r_run = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "gimbal"])
    assert r_run.returncode == 0, r_run.stderr
    bundle = validate_output_bundle(out_dir)
    canon = bundle["npz"]["canonical_mm"]
    R = bundle["json"]["pose"]["R"]
    t_mm = bundle["json"]["pose"]["t_mm"]
    rig = RigSpec()
    mouth_safe = evaluate_gimbal_eye_safety_oracle(canon, R, t_mm, rig.K0, target_idx=13)
    assert mouth_safe["level"] in ("OK", "WARN") and mouth_safe["min_edge_cm"] > 1.0
    eye_safe = evaluate_gimbal_eye_safety_oracle(canon, R, t_mm, rig.K0, target_idx=33)
    assert eye_safe["level"] == "STOP"


def test_t1_f8_04_leave_one_out_pnp_residual_oracle(tmp_path: Path) -> None:
    rig, gt_head, bundle = _run_calibrated_96mm_fixture(tmp_path, subject_id="loo_96")
    canon = bundle["npz"]["canonical_mm"]
    pts2d_cam0 = np.asarray(gt_head["frames"][0]["pts_2d_cam0_px"], dtype=np.float64)
    loo_rmse = compute_loo_pnp_rmse(canon, pts2d_cam0, rig.K0, rig.D0)
    assert loo_rmse < 2.0


def test_t1_f8_05_facetracking_directory_immutability(
    tmp_path: Path, facetracking_baseline: Dict[str, Any]
) -> None:
    out_dir = tmp_path / "immut_check"
    r_run = run_cli(
        "scripts/run_dualvision.py",
        ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "immut"],
    )
    assert r_run.returncode == 0, r_run.stderr
    r_ver = run_cli("scripts/verify_e2e.py", ["--mode", "synthetic", "--output-dir", str(out_dir)])
    assert r_ver.returncode == 0, r_ver.stderr
    verify_facetracking_unmodified(facetracking_baseline)
