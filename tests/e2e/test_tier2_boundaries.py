"""Tier 2: Boundary, Error & Degenerate Input E2E Tests (40 tests: 5 per feature F1..F8)."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pytest

from .conftest import DOCS_DIR, PROJECT_ROOT, run_cli
from .fixtures.negative_cases import (
    create_reference_output_bundle,
    generate_blank_no_face_pair,
    generate_corrupt_bayer_buffer,
    generate_malformed_calib_json,
    generate_single_view_face_pair,
    generate_unsynced_pair,
    plant_bundle_defect,
)
from .fixtures.stereo_rig import (
    HeadScenarioSpec,
    RigSpec,
    build_personalized_canonical_mm,
    generate_calibration_sequence,
)
from .oracles.geometry_oracle import validate_pose_and_angles
from .oracles.schema_oracle import validate_personalized_py, validate_ply_mesh

pytestmark = pytest.mark.usefixtures("require_sut")


def _make_rig_calibration():
    from dualvision.calibration import CameraIntrinsics, StereoCalibration

    rig = RigSpec()
    c0 = CameraIntrinsics("cam0_sc530ai", rig.cam0_size, rig.K0.copy(), rig.D0.copy(), 0.1)
    c1 = CameraIntrinsics("cam1_gc2093", rig.cam1_size, rig.K1.copy(), rig.D1.copy(), 0.1)
    T = rig.T_01_mm.copy()
    tx = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]], dtype=np.float64)
    E = tx @ rig.R_01
    F = np.linalg.inv(rig.K1).T @ E @ np.linalg.inv(rig.K0)
    return rig, StereoCalibration(c0, c1, rig.R_01.copy(), T, E, F, rig.baseline_mm, 0.1, 0.1)


# ---------------------------------------------------------------------------
# F1: Documentation Hygiene & Contract Warnings (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f1_01_no_broken_local_links_in_docs() -> None:
    link_re = re.compile(r"\[[^\]]+\]\(([^)#]+)\)")
    for md in sorted(DOCS_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            if not resolved.exists():
                resolved = (PROJECT_ROOT / target).resolve()
            assert resolved.exists(), f"Broken relative link in {md.name}: {target}"


def test_t2_f1_02_no_placeholder_markers_in_docs() -> None:
    bad_markers = ("TODO", "TBD", "FIXME", "<placeholder>")
    for md in sorted(DOCS_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for marker in bad_markers:
            assert marker not in text, f"Found placeholder {marker!r} in {md.name}"


def test_t2_f1_03_research_doc_distinguishes_noncommercial_vs_permissive_licenses() -> None:
    text = (DOCS_DIR / "RESEARCH_AND_BACKGROUND.md").read_text(encoding="utf-8").lower()
    assert any(k in text for k in ("apache", "mit", "bsd")), "Missing permissive license discussion"
    assert any(k in text for k in ("non-commercial", "noncommercial", "flame", "insightface", "gpl")), (
        "Missing non-commercial / restricted license distinction"
    )


def test_t2_f1_04_interface_doc_warns_against_86mm_clamping_and_61_291_convention() -> None:
    text = (DOCS_DIR / "INTERFACE_SPEC.md").read_text(encoding="utf-8")
    segments = [
        seg.lower()
        for seg in re.split(r"\n(?=\s*[-*#|]|\s*\d+\.)|\n\s*\n|(?<=[.!?])\s+", text)
        if seg.strip()
    ]
    segs_86 = [s for s in segments if "86.6" in s]
    assert segs_86, "INTERFACE_SPEC.md missing 86.6 mm reference"
    assert any(
        any(
            w in s
            for w in (
                "not",
                "never",
                "without",
                "clamp",
                "rescal",
                "forc",
                "true metric",
                "measured",
                "personaliz",
            )
        )
        for s in segs_86
    ), "INTERFACE_SPEC.md mentions 86.6 without non-clamping / true-metric wording"

    segs_61 = [s for s in segments if re.search(r"\b61\b", s)]
    segs_291 = [s for s in segments if re.search(r"\b291\b", s)]
    assert segs_61 and any(
        ("-x" in s or "< 0" in s or "image left" in s or "image-left" in s) for s in segs_61
    ), "INTERFACE_SPEC.md missing -X / image-left convention for vertex 61"
    assert segs_291 and any(
        ("+x" in s or "> 0" in s or "image right" in s or "image-right" in s) for s in segs_291
    ), "INTERFACE_SPEC.md missing +X / image-right convention for vertex 291"


def test_t2_f1_05_hardware_doc_documents_vpss_lockup_and_flip_asymmetry() -> None:
    text = (DOCS_DIR / "HARDWARE_VERIFICATION.md").read_text(encoding="utf-8")
    assert "21d20000.vpss" in text or "rkvpss" in text.lower()
    assert "-22" in text or "pm" in text.lower()
    assert "flip" in text.lower()


# ---------------------------------------------------------------------------
# F2: canonical_assets Boundary & Integrity Checks (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f2_01_offset_of_out_of_range_raises_index_error() -> None:
    from dualvision.canonical_assets import offset_of

    with pytest.raises(IndexError):
        offset_of(468)
    with pytest.raises(IndexError):
        offset_of(-469)


def test_t2_f2_02_offset_of_non_integer_raises_error() -> None:
    from dualvision.canonical_assets import offset_of

    with pytest.raises((ValueError, TypeError)):
        offset_of("invalid")
    with pytest.raises((ValueError, TypeError)):
        offset_of(None)


def _canon_generic(mod: Any) -> np.ndarray:
    if hasattr(mod, "CANONICAL_MM_GENERIC"):
        return mod.CANONICAL_MM_GENERIC
    return mod.CANONICAL_MM


def test_t2_f2_03_canonical_mm_finite_and_distinct_anchors() -> None:
    import dualvision.canonical_assets as ca

    canon = _canon_generic(ca)
    assert np.isfinite(canon).all()
    assert not np.allclose(canon[33], canon[263])
    assert not np.allclose(canon[1], canon[152])


def test_t2_f2_04_tesselation_zero_self_loops_and_in_bounds() -> None:
    from dualvision.canonical_assets import TESSELATION

    tess = np.asarray(TESSELATION)
    assert np.all(tess[:, 0] != tess[:, 1])
    assert tess.min() >= 0 and tess.max() < 468


def test_t2_f2_05_pnp_idx_unique_32_indices_in_range() -> None:
    from dualvision.canonical_assets import PNP_IDX

    idx = [int(i) for i in PNP_IDX]
    assert len(idx) == 32
    assert len(set(idx)) == 32
    assert min(idx) >= 0 and max(idx) < 468


# ---------------------------------------------------------------------------
# F3: Capture & Sync Error Handling (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f3_01_fixture_source_missing_dir_raises_file_not_found(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource

    with pytest.raises(FileNotFoundError):
        FixtureFrameSource(tmp_path / "does_not_exist")


def test_t2_f3_02_fixture_source_empty_or_mismatched_dir_raises(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource

    empty_dir = tmp_path / "empty_fix"
    empty_dir.mkdir()
    with pytest.raises((ValueError, FileNotFoundError)):
        FixtureFrameSource(empty_dir)

    mismatch_dir = tmp_path / "mismatch_fix"
    mismatch_dir.mkdir()
    (mismatch_dir / "cam0_0000.png").write_bytes(b"png")
    with pytest.raises((ValueError, FileNotFoundError)):
        FixtureFrameSource(mismatch_dir)


def test_t2_f3_03_unsynced_pair_exceeding_17ms_is_rejected(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource

    unsynced = generate_unsynced_pair(tmp_path / "unsynced", delta_ms=25.0)
    with FixtureFrameSource(unsynced, loop=False) as src:
        with pytest.raises((RuntimeError, ValueError)):
            src.capture_pair(max_sync_delta_ms=17.0)


def test_t2_f3_04_corrupt_truncated_raw_bayer_raises_value_error() -> None:
    from dualvision.capture import unpack_rkcif_raw10

    bad_buf = generate_corrupt_bayer_buffer(expected_bytes=2880 * 1616 * 10 // 8, truncate_by=1024)
    with pytest.raises(ValueError):
        unpack_rkcif_raw10(bad_buf, width=2880, height=1616, stride=3600)


def test_t2_f3_05_capture_sequence_non_positive_count_raises_value_error(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource

    fdir = generate_blank_no_face_pair(tmp_path / "blank_seq")
    with FixtureFrameSource(fdir) as src:
        for bad_count in (0, -3):
            with pytest.raises(ValueError):
                src.capture_sequence(bad_count)


# ---------------------------------------------------------------------------
# F4: Calibration Boundary & Degenerate Cases (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f4_01_fewer_than_3_calib_pairs_raises_value_error(tmp_path: Path) -> None:
    from dualvision.calibration import calibrate_stereo_from_pairs
    from dualvision.capture import FixtureFrameSource

    cal_dir = tmp_path / "cal2"
    gt = generate_calibration_sequence(cal_dir, count=2, seed=9)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        pairs = src.capture_sequence(count=2)
    with pytest.raises(ValueError):
        calibrate_stereo_from_pairs(pairs, board_config=gt["board"])


def test_t2_f4_02_degenerate_blank_calib_pairs_fail_cleanly(tmp_path: Path) -> None:
    from dualvision.calibration import calibrate_stereo_from_pairs
    from dualvision.capture import FixtureFrameSource

    blank_dir = generate_blank_no_face_pair(tmp_path / "blank_cal")
    with FixtureFrameSource(blank_dir, loop=True) as src:
        pairs = src.capture_sequence(count=4)
    with pytest.raises((ValueError, RuntimeError)):
        calibrate_stereo_from_pairs(pairs)


def test_t2_f4_03_corrupted_calibration_json_raises_error(tmp_path: Path) -> None:
    from dualvision.calibration import load_calibration

    for mode in ("truncated", "missing_keys", "garbage"):
        bad_json = generate_malformed_calib_json(tmp_path / f"bad_{mode}.json", mode=mode)
        with pytest.raises((ValueError, KeyError, TypeError, json.JSONDecodeError)):
            load_calibration(bad_json)


def test_t2_f4_04_zero_baseline_calibration_rejected() -> None:
    from dualvision.calibration import CameraIntrinsics, StereoCalibration, compute_virtual_rectification

    rig = RigSpec()
    c0 = CameraIntrinsics("cam0_sc530ai", rig.cam0_size, rig.K0.copy(), rig.D0.copy(), 0.1)
    c1 = CameraIntrinsics("cam1_gc2093", rig.cam1_size, rig.K1.copy(), rig.D1.copy(), 0.1)
    zero_calib = StereoCalibration(
        c0, c1, np.eye(3), np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3)), 0.0, 0.1, 0.1
    )
    with pytest.raises(ValueError):
        compute_virtual_rectification(zero_calib, virtual_size=(1920, 1080))


def test_t2_f4_05_virtual_rectification_invalid_size_raises_value_error() -> None:
    from dualvision.calibration import compute_virtual_rectification

    _, calib = _make_rig_calibration()
    for bad_size in ((0, 0), (-640, 480), (1920, 0)):
        with pytest.raises(ValueError):
            compute_virtual_rectification(calib, virtual_size=bad_size)


# ---------------------------------------------------------------------------
# F5: Landmarks & Triangulation Boundary Cases (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f5_01_blank_images_return_detected_false_and_zero_valid(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource
    from dualvision.landmarks import detect_dual_view_landmarks
    from dualvision.triangulation import triangulate_landmarks

    _, calib = _make_rig_calibration()
    bdir = generate_blank_no_face_pair(tmp_path / "blank_f5")
    with FixtureFrameSource(bdir, loop=False) as src:
        pair = src.capture_pair()
    v0, v1 = detect_dual_view_landmarks(pair)
    assert v0.detected is False and v1.detected is False
    tri = triangulate_landmarks(v0, v1, calib)
    assert int(tri.valid_mask.sum()) == 0


def test_t2_f5_02_single_view_face_cannot_triangulate(tmp_path: Path) -> None:
    from dualvision.capture import FixtureFrameSource
    from dualvision.landmarks import detect_dual_view_landmarks
    from dualvision.triangulation import triangulate_landmarks

    _, calib = _make_rig_calibration()
    sdir = generate_single_view_face_pair(tmp_path / "single_f5")
    with FixtureFrameSource(sdir, loop=False) as src:
        pair = src.capture_pair()
    v0, v1 = detect_dual_view_landmarks(pair)
    assert v1.detected is False
    tri = triangulate_landmarks(v0, v1, calib)
    assert int(tri.valid_mask.sum()) == 0


def test_t2_f5_03_outlier_landmarks_gated_out_while_preserving_inliers() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    canon = build_personalized_canonical_mm(HeadScenarioSpec("outlier")).astype(np.float64)
    pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 480.0])
    p0 = rig.project_points(pts_gt, 0)
    p1 = rig.project_points(pts_gt, 1)
    outlier_idxs = [10, 50, 120, 234, 400]
    p1[outlier_idxs] += np.array([0.0, 25.0])  # large vertical epipolar violation

    v0 = ViewLandmarks2D(p0.astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(p1.astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
    tri = triangulate_landmarks(v0, v1, calib)
    for oi in outlier_idxs:
        assert not tri.valid_mask[oi], f"25px outlier landmark {oi} was not masked out"
    assert int(tri.valid_mask.sum()) >= 440
    assert float(np.median(tri.reproj_err_px[tri.valid_mask])) <= 1.5


def test_t2_f5_04_points_behind_camera_are_masked_invalid() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    canon = build_personalized_canonical_mm(HeadScenarioSpec("behind")).astype(np.float64)
    pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 480.0])
    p0 = rig.project_points(pts_gt, 0)
    p1 = rig.project_points(pts_gt, 1)
    # Invert disparity at indices [152, 199] to force negative depth triangulation
    p1[152, 0] = p0[152, 0] + 600.0
    p1[199, 0] = p0[199, 0] + 600.0
    v0 = ViewLandmarks2D(p0.astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(p1.astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
    tri = triangulate_landmarks(v0, v1, calib)
    assert not tri.valid_mask[152] and not tri.valid_mask[199]


def test_t2_f5_05_nan_inf_2d_inputs_do_not_corrupt_valid_outputs() -> None:
    from dualvision.landmarks import ViewLandmarks2D
    from dualvision.triangulation import triangulate_landmarks

    rig, calib = _make_rig_calibration()
    canon = build_personalized_canonical_mm(HeadScenarioSpec("nan_in")).astype(np.float64)
    pts_gt = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([-10.0, 0.0, 480.0])
    p0 = rig.project_points(pts_gt, 0)
    p1 = rig.project_points(pts_gt, 1)
    p0[234] = [np.nan, np.inf]
    p1[454] = [-np.inf, np.nan]
    v0 = ViewLandmarks2D(p0.astype(np.float32), np.ones(468, np.float32), (0, 0, 2880, 1616), True, "oracle_2d")
    v1 = ViewLandmarks2D(p1.astype(np.float32), np.ones(468, np.float32), (0, 0, 1920, 1080), True, "oracle_2d")
    tri = triangulate_landmarks(v0, v1, calib)
    assert not tri.valid_mask[234] and not tri.valid_mask[454]
    assert np.isfinite(tri.points_cam0_mm[tri.valid_mask]).all()


# ---------------------------------------------------------------------------
# F6: Head Model Boundary & Degenerate Cases (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f6_01_partial_35pct_occlusion_completes_finitely_with_prior() -> None:
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    spec = HeadScenarioSpec("occ35", yaw_deg=42.0)
    canon_gt = build_personalized_canonical_mm(spec).astype(np.float64)
    from .fixtures.stereo_rig import _rodrigues_from_euler

    R_gt = np.diag([1.0, -1.0, -1.0]) @ _rodrigues_from_euler(0.0, 42.0, 0.0)
    t_gt = np.array([0.0, 0.0, 500.0])
    pts_cam = (R_gt @ canon_gt.T).T + t_gt[None, :]
    valid = canon_gt[:, 0] > -20.0  # mask ~35% of right cheek/jaw
    assert int((~valid).sum()) >= 120
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=valid,
        confidence=np.where(valid, 1.0, 0.0).astype(np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    model = fit_head_model(tri)
    assert np.isfinite(model.canonical_mm).all()
    core_err = np.linalg.norm(model.canonical_mm[[1, 33, 263, 13]] - canon_gt[[1, 33, 263, 13]], axis=1)
    assert float(core_err.max()) <= 3.0


def test_t2_f6_02_too_few_valid_landmarks_raises_value_error() -> None:
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    valid = np.zeros(468, dtype=bool)
    valid[:3] = True
    tri = TriangulatedFace(
        points_cam0_mm=np.zeros((468, 3), dtype=np.float64),
        valid_mask=valid,
        confidence=np.zeros(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    with pytest.raises(ValueError):
        fit_head_model(tri)


def test_t2_f6_03_collinear_points_do_not_produce_reflection() -> None:
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    # Rank-1 collinear 3D line -> must fail cleanly or enforce det(R) > 0 (never det(R) == -1)
    pts = np.zeros((468, 3), dtype=np.float64)
    pts[:, 0] = np.linspace(-50.0, 50.0, 468)
    pts[:, 2] = 500.0
    tri = TriangulatedFace(
        points_cam0_mm=pts,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    try:
        model = fit_head_model(tri)
        assert float(np.linalg.det(model.pose.R)) > 0.0
    except ValueError:
        pass


def test_t2_f6_04_extreme_oblique_pose_matches_face_angles_formula() -> None:
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace
    from .fixtures.stereo_rig import _rodrigues_from_euler

    spec = HeadScenarioSpec("obl55", yaw_deg=55.0, t_cam0_mm=(-135.0, 0.0, 500.0))
    canon = build_personalized_canonical_mm(spec).astype(np.float64)
    R_gt = np.diag([1.0, -1.0, -1.0]) @ _rodrigues_from_euler(0.0, 55.0, 0.0)
    t_gt = np.asarray(spec.t_cam0_mm, dtype=np.float64)
    pts_cam = (R_gt @ canon.T).T + t_gt[None, :]
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    model = fit_head_model(tri)
    validate_pose_and_angles(
        model.canonical_mm,
        model.vertices_cam_mm,
        model.pose.R,
        model.pose.t_mm,
        angles_deg=model.pose.angles_deg,
        euler_deg=model.pose.euler_deg,
    )
    assert model.pose.angles_deg["off"] > 45.0


def test_t2_f6_05_gimbal_lock_yaw_89_9_deg_remains_finite() -> None:
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace
    from .fixtures.stereo_rig import _rodrigues_from_euler

    canon = build_personalized_canonical_mm(HeadScenarioSpec("gimbal_lock")).astype(np.float64)
    R_gt = np.diag([1.0, -1.0, -1.0]) @ _rodrigues_from_euler(0.0, 89.9, 0.0)
    t_gt = np.array([0.0, 0.0, 500.0])
    pts_cam = (R_gt @ canon.T).T + t_gt[None, :]
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    model = fit_head_model(tri)
    assert np.isfinite(model.pose.euler_deg).all()
    assert np.isfinite(model.normals).all()
    assert np.isfinite(model.area_mm2).all()


# ---------------------------------------------------------------------------
# F7: CLI & Exporter Error Handling (5 cases)
# ---------------------------------------------------------------------------


def test_t2_f7_01_run_dualvision_fixture_without_input_dir_exits_nonzero(tmp_path: Path) -> None:
    res = run_cli("scripts/run_dualvision.py", ["--source", "fixture", "--output-dir", str(tmp_path / "out")])
    assert res.returncode != 0


def test_t2_f7_02_run_dualvision_unknown_source_exits_nonzero(tmp_path: Path) -> None:
    res = run_cli("scripts/run_dualvision.py", ["--source", "invalid_source_xyz", "--output-dir", str(tmp_path / "out")])
    assert res.returncode != 0


def test_t2_f7_03_run_dualvision_file_as_output_dir_exits_nonzero(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file", encoding="utf-8")
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(blocker)])
    assert res.returncode != 0


def test_t2_f7_04_exported_personalized_py_offset_of_bounds_error(tmp_path: Path) -> None:
    out_dir = tmp_path / "py_bounds"
    res = run_cli("scripts/run_dualvision.py", ["--source", "synthetic", "--output-dir", str(out_dir)])
    assert res.returncode == 0, res.stderr
    mod = validate_personalized_py(out_dir / "canonical_face_mm_personalized.py")
    with pytest.raises(IndexError):
        mod.offset_of(468)


def test_t2_f7_05_ply_exporter_sparse_only_input_produces_valid_mesh(tmp_path: Path) -> None:
    from dualvision.exporter import export_head_model
    from dualvision.head_model import fit_head_model
    from dualvision.triangulation import TriangulatedFace

    canon = build_personalized_canonical_mm(HeadScenarioSpec("sparse_ply")).astype(np.float64)
    pts_cam = (np.diag([1.0, -1.0, -1.0]) @ canon.T).T + np.array([0.0, 0.0, 480.0])
    tri = TriangulatedFace(
        points_cam0_mm=pts_cam,
        valid_mask=np.ones(468, dtype=bool),
        confidence=np.ones(468, dtype=np.float32),
        reproj_err_px=np.zeros((468, 2), dtype=np.float32),
        epipolar_err_px=np.zeros(468, dtype=np.float32),
    )
    model = fit_head_model(tri)  # No dense stereo depth points provided
    out_dir = tmp_path / "sparse_export"
    export_head_model(model, out_dir, subject_id="sparse", source_mode="synthetic")
    validate_ply_mesh(out_dir / "head_mesh.ply", canonical_mm=model.canonical_mm)


# ---------------------------------------------------------------------------
# F8: verify_e2e.py Negative Discrimination (5 cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_schema_version",
        "swapped_x_axis",
        "nonzero_nose_origin",
        "impossible_eyespan_250mm",
        "inward_normals",
    ],
    ids=[
        "t2_f8_01_corrupted_json_schema",
        "t2_f8_02_swapped_x_axis",
        "t2_f8_03_nonzero_nose_origin",
        "t2_f8_04_impossible_250mm_eyespan",
        "t2_f8_05_inward_normals",
    ],
)
def test_t2_f8_verify_e2e_rejects_corrupted_output_bundle(tmp_path: Path, defect: str) -> None:
    bdir = tmp_path / f"bad_{defect}"
    create_reference_output_bundle(bdir)
    plant_bundle_defect(bdir, defect)
    res = run_cli("scripts/verify_e2e.py", ["--mode", "synthetic", "--output-dir", str(bdir)])
    assert res.returncode != 0, (
        f"verify_e2e.py vacuously exited 0 on planted defect {defect!r}!\nstdout:\n{res.stdout}"
    )
