"""Tier 4: Full End-to-End Application Scenario Tests (6 scenarios: T4-01..T4-06)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from .conftest import DOCS_DIR, PROJECT_ROOT, require_live_adb_allowed, run_cli
from .fixtures.canonical_assets_e2e import CANONICAL_MM as GENERIC_CANONICAL_MM
from .fixtures.stereo_rig import (
    HeadScenarioSpec,
    RigSpec,
    generate_calibration_sequence,
    generate_head_sequence,
    write_simulated_observations,
)
from .oracles.facetracking_oracle import (
    solve_pnp_32_and_5_oracle,
    verify_facetracking_unmodified,
)
from .oracles.geometry_oracle import (
    compute_loo_pnp_rmse,
    validate_canonical_signs_and_bounds,
    validate_metric_scale_recovery,
    validate_normals_areas_model5,
    validate_pose_and_angles,
)
from .oracles.schema_oracle import validate_output_bundle

pytestmark = pytest.mark.usefixtures("require_sut")


def test_t4_01_full_synthetic_e2e_reproduction_and_metrics(tmp_path: Path) -> None:
    """T4-01: Single-command run_dualvision.py --source synthetic -> verify_e2e.py + full oracle audit."""
    out_dir = tmp_path / "t4_01_out"
    r_run = run_cli(
        "scripts/run_dualvision.py",
        ["--source", "synthetic", "--output-dir", str(out_dir), "--subject-id", "e2e_synth_std"],
    )
    assert r_run.returncode == 0, f"run_dualvision.py failed:\n{r_run.stdout}\n{r_run.stderr}"

    r_ver = run_cli("scripts/verify_e2e.py", ["--mode", "synthetic", "--output-dir", str(out_dir)])
    assert r_ver.returncode == 0, f"verify_e2e.py failed:\n{r_ver.stdout}\n{r_ver.stderr}"

    bundle = validate_output_bundle(out_dir)
    doc = bundle["json"]
    npz = bundle["npz"]
    validate_canonical_signs_and_bounds(npz["canonical_mm"])
    validate_pose_and_angles(
        npz["canonical_mm"],
        npz["vertices_cam_mm"],
        doc["pose"]["R"],
        doc["pose"]["t_mm"],
        angles_deg=doc["pose"]["angles_deg"],
        euler_deg=doc["pose"]["euler_deg"],
    )
    validate_normals_areas_model5(npz["canonical_mm"], npz["normals"], npz["area_mm2"], npz["model5_mm"])

    ver = doc["verification"]
    assert ver["reproj_rmse_cam0_px"] < 1.5
    assert ver["reproj_rmse_cam1_px"] < 1.5
    assert ver["epipolar_err_median_px"] < 1.0
    assert ver["pnp_loo_rmse_px"] < 1.5
    assert ver["fit_rmse_mm"] < 2.0
    assert ver["mesh_valid_vertex_ratio"] >= 0.90


def test_t4_02_scale_recovery_superiority_vs_generic_86mm_template(tmp_path: Path) -> None:
    """T4-02: Scaled 100.0 mm subject at Z=500 mm recovers true scale & depth vs generic 86.6 mm."""
    from dualvision.calibration import calibrate_stereo_from_pairs, save_calibration
    from dualvision.capture import FixtureFrameSource

    rig = RigSpec()
    cal_dir = tmp_path / "cal_100"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=31)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])
    cal_path = tmp_path / "calib_100.json"
    save_calibration(calib, cal_path)

    head_dir = tmp_path / "head_100"
    gt_head_path = tmp_path / "gt_head_100.json"
    spec = HeadScenarioSpec(name="wide_100mm", eye_span_mm=100.0, t_cam0_mm=(-15.0, 0.0, 500.0), seed=303)
    gt_head = generate_head_sequence(head_dir, gt_head_path, spec=spec, rig=rig, count=1)
    observations = write_simulated_observations(tmp_path / "head_100_pixels.json", head_dir, gt_head)

    out_dir = tmp_path / "out_100"
    r_run = run_cli(
        "scripts/run_dualvision.py",
        [
            "--source", "fixture",
            "--input-dir", str(head_dir),
            "--calib", str(cal_path),
            "--observations", str(observations),
            "--output-dir", str(out_dir),
            "--subject-id", "wide_100",
        ],
    )
    assert r_run.returncode == 0, f"run_dualvision.py failed:\n{r_run.stdout}\n{r_run.stderr}"

    bundle = validate_output_bundle(out_dir)
    canon_pers = bundle["npz"]["canonical_mm"]
    measured_span = validate_metric_scale_recovery(canon_pers, gt_eye_span_mm=100.0, tol_mm=3.5)
    assert abs(measured_span - 86.6) > 6.0, "Personalized scale collapsed toward generic 86.6 mm!"

    depth_mm = float(bundle["json"]["pose"]["t_mm"][2])
    assert abs(depth_mm - 500.0) <= 10.0, f"Recovered depth {depth_mm:.1f} mm deviates from GT 500.0 mm"

    # Compare LOO/PnP depth vs generic 86.6 mm template on ground-truth 2D projection
    pts2d_cam0 = np.asarray(gt_head["frames"][0]["pts_2d_cam0_px"], dtype=np.float64)
    pnp_pers = solve_pnp_32_and_5_oracle(canon_pers, pts2d_cam0, rig.K0, rig.D0, poi=13)
    pnp_gen = solve_pnp_32_and_5_oracle(GENERIC_CANONICAL_MM, pts2d_cam0, rig.K0, rig.D0, poi=13)
    pers_depth_err = abs(float(pnp_pers["t32_mm"][2]) - 500.0)
    gen_depth_err = abs(float(pnp_gen["t32_mm"][2]) - 500.0)
    assert pers_depth_err < gen_depth_err * 0.5, (
        f"Personalized depth err {pers_depth_err:.1f}mm not markedly better than generic {gen_depth_err:.1f}mm"
    )
    loo_pers = compute_loo_pnp_rmse(canon_pers, pts2d_cam0, rig.K0, rig.D0)
    assert loo_pers < 2.0


def test_t4_03_oblique_pose_and_partial_occlusion_e2e(tmp_path: Path) -> None:
    """T4-03: Oblique pose (yaw=+30, pitch=-10, bear=+10) + cam1 cheek occlusion."""
    from dualvision.calibration import calibrate_stereo_from_pairs, save_calibration
    from dualvision.capture import FixtureFrameSource

    rig = RigSpec()
    cal_dir = tmp_path / "cal_obl"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=41)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])
    cal_path = tmp_path / "calib_obl.json"
    save_calibration(calib, cal_path)

    # t_x ≈ +88 mm at Z=500 mm gives bear ≈ +10 deg
    spec = HeadScenarioSpec(
        name="oblique_30deg_occ",
        eye_span_mm=86.6,
        yaw_deg=30.0,
        pitch_deg=-10.0,
        roll_deg=0.0,
        t_cam0_mm=(88.2, 0.0, 500.0),
        cam1_cheek_occlusion=True,
        seed=404,
    )
    head_dir = tmp_path / "head_obl"
    gt_head = generate_head_sequence(head_dir, tmp_path / "gt_obl.json", spec=spec, rig=rig, count=1)

    out_dir = tmp_path / "out_obl"
    r_run = run_cli(
        "scripts/run_dualvision.py",
        [
            "--source", "fixture",
            "--input-dir", str(head_dir),
            "--calib", str(cal_path),
            "--output-dir", str(out_dir),
            "--subject-id", "obl_30",
        ],
    )
    assert r_run.returncode == 0, f"run_dualvision.py failed:\n{r_run.stdout}\n{r_run.stderr}"

    bundle = validate_output_bundle(out_dir)
    canon = bundle["npz"]["canonical_mm"]
    canon_gt = np.asarray(gt_head["canonical_mm_gt"], dtype=np.float64)
    assert np.isfinite(canon).all()
    validate_canonical_signs_and_bounds(canon)
    validate_normals_areas_model5(
        canon,
        bundle["npz"]["normals"],
        bundle["npz"]["area_mm2"],
        bundle["npz"]["model5_mm"],
    )
    # Explicit occluded-cheek completion checks (cam1_cheek_occlusion masks vertices 454 & 291)
    assert canon[454, 0] > 0.0 and canon[454, 2] < canon[1, 2]
    assert float(np.linalg.norm(canon[454] - canon_gt[454])) <= 12.0
    assert float(np.linalg.norm(canon[291] - canon_gt[291])) <= 10.0
    angles = bundle["json"]["pose"]["angles_deg"]
    gt_angles = gt_head["angles_deg_gt"]
    for key in ("off", "obl", "bear"):
        assert abs(float(angles[key]) - float(gt_angles[key])) <= 4.0, (
            f"Oblique angle {key}={angles[key]:.2f} differs from GT {gt_angles[key]:.2f}"
        )

    pts2d_cam0 = np.asarray(gt_head["frames"][0]["pts_2d_cam0_px"], dtype=np.float64)
    pnp = solve_pnp_32_and_5_oracle(canon, pts2d_cam0, rig.K0, rig.D0, poi=13)
    assert pnp["obl_diff_deg"] <= 2.5


def test_t4_04_fixture_replay_determinism_e2e(tmp_path: Path) -> None:
    """T4-04: Repeated run_dualvision.py --source fixture runs produce identical CANONICAL_MM."""
    from dualvision.calibration import calibrate_stereo_from_pairs, save_calibration
    from dualvision.capture import FixtureFrameSource

    cal_dir = tmp_path / "cal_rep"
    gt_cal = generate_calibration_sequence(cal_dir, count=14, seed=52)
    with FixtureFrameSource(cal_dir, loop=False) as src:
        cal_pairs = src.capture_sequence(count=14)
    calib = calibrate_stereo_from_pairs(cal_pairs, board_config=gt_cal["board"])
    cal_path = tmp_path / "calib_rep.json"
    save_calibration(calib, cal_path)

    head_dir = tmp_path / "head_rep"
    generate_head_sequence(head_dir, spec=HeadScenarioSpec("rep_86"), count=2)

    out1 = tmp_path / "out_rep1"
    out2 = tmp_path / "out_rep2"
    for out in (out1, out2):
        r = run_cli(
            "scripts/run_dualvision.py",
            [
                "--source", "fixture",
                "--input-dir", str(head_dir),
                "--calib", str(cal_path),
                "--output-dir", str(out),
                "--subject-id", "rep",
            ],
        )
        assert r.returncode == 0, r.stderr

    b1 = validate_output_bundle(out1)
    b2 = validate_output_bundle(out2)
    diff = float(np.max(np.abs(b1["npz"]["canonical_mm"] - b2["npz"]["canonical_mm"])))
    assert diff < 1e-4
    r_ver = run_cli("scripts/verify_e2e.py", ["--mode", "bundle", "--output-dir", str(out1)])
    assert r_ver.returncode == 0, r_ver.stderr


@pytest.mark.live_adb
def test_t4_05_live_rv1126b_adb_hardware_and_sync_e2e(tmp_path: Path) -> None:
    """T4-05: Live RV1126B ADB simultaneous sc530ai + gc2093 dual-cam sync check."""
    require_live_adb_allowed()
    hw_out = tmp_path / "t4_hw_check"
    res = run_cli("scripts/check_rv1126b_dualcam.py", ["--output-dir", str(hw_out)], timeout_s=90)
    assert res.returncode == 0, f"Live RV1126B check failed:\n{res.stdout}\n{res.stderr}"
    report_path = hw_out / "hw_check_report.json"
    assert report_path.is_file(), f"Missing {report_path}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["checks"]["all_passed"] is True
    assert report["post_health"]["vpss_runtime_status"] != "error"
    assert float(report["sync_summary_ms"]["max_ms"]) <= 17.0
    assert len(report["pairs"]) >= 1
    assert report["pairs"][0]["cam0"]["image_stats"]["shape"][:2] in ([1616, 2880], [1620, 2880])
    assert report["pairs"][0]["cam1"]["image_stats"]["shape"][:2] == [1080, 1920]
    r_ver = run_cli("scripts/verify_e2e.py", ["--mode", "live"], timeout_s=90)
    assert r_ver.returncode == 0, f"verify_e2e --mode live failed:\n{r_ver.stdout}\n{r_ver.stderr}"


def test_t4_06_boundary_and_traceability_audit(facetracking_baseline: Dict[str, Any]) -> None:
    """T4-06: Verify /Users/aog/Desktop/facetracking untouched & traceability docs complete."""
    verify_facetracking_unmodified(facetracking_baseline)
    for name in ("RESEARCH_AND_BACKGROUND.md", "INTERFACE_SPEC.md", "HARDWARE_VERIFICATION.md"):
        p = DOCS_DIR / name
        assert p.is_file() and p.stat().st_size > 1000
    assert (PROJECT_ROOT / "README.md").is_file()
