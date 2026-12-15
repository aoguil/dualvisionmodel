"""Offline tests for scripts/check_motion_stability.py."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/check_motion_stability.py"
BASELINE = ROOT / "outputs/motion_diagnosis/checkset/live355.json"

_spec = importlib.util.spec_from_file_location("check_motion_stability", SCRIPT)
stability = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(stability)


def _make_points(*, four_valid: bool = True, overrides: dict[int, int] | None = None):
    points = []
    for index in range(25):
        if index < 4:
            source = 1 if four_valid else 0
        else:
            source = 1 if index < 15 else 0
        if overrides and index in overrides:
            source = overrides[index]
        xyz = [float(index), float(index * 2), 500.0 + index] if source in (1, 2) else [0.0, 0.0, 0.0]
        points.append({"xyz_mm": xyz, "source": source})
    return points


def _make_status(
    seq: int = 1,
    *,
    timestamp_us: int | None = None,
    state: str = "LOCKED",
    rmse: float = 1.0,
    reproj_valid: bool = True,
    reasons: int = 0,
    four_valid: bool = True,
    point_overrides: dict[int, int] | None = None,
    pose_valid: bool = True,
    yaw: float = 1.0,
    pitch: float = -2.0,
    roll: float = 0.5,
    timing: dict[str, object] | None = None,
    target_valid: bool = True,
    eye_spheres_valid: bool = True,
    incidence_valid: bool = True,
    skull_common: int | None = None,
    cam0_face_ok: bool = True,
    cam1_face_ok: bool = True,
    cutoff_laser: bool | None = None,
    sync_delta_ms: float = 5.0,
    fps: float = 20.0,
):
    points = _make_points(four_valid=four_valid, overrides=point_overrides)
    measured = sum(
        1
        for point in points
        if point["source"] == 1 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in point["xyz_mm"])
    )
    if skull_common is None:
        skull_common = measured
    if cutoff_laser is None:
        cutoff_laser = bool(reasons)
    if timestamp_us is None:
        timestamp_us = 1_000_000 + 1000 * seq
    if timing is None:
        timing = {
            "capture_ms": 8.0,
            "cam0_infer_ms": 15.0,
            "cam1_infer_ms": 14.0,
            "nir25_ms": 0.5,
            "gimbal_ms": 0.05,
            "loop_total_ms": 40.0,
        }
    return {
        "seq": seq,
        "timestamp_us": timestamp_us,
        "fps": fps,
        "sync_delta_ms": sync_delta_ms,
        "track_state": state,
        "target_id": 7,
        "cam0_face_ok": cam0_face_ok,
        "cam1_face_ok": cam1_face_ok,
        "cam0_uv": [[float(i), float(i)] for i in range(25)],
        "cam0_conf": [0.99] * 25,
        "cam1_uv": [[float(i + 100), float(i)] for i in range(25)],
        "cam1_conf": [0.99] * 25,
        "points_3d": points,
        "safety": {
            "cutoff_laser": cutoff_laser,
            "cutoff_reasons": reasons,
            "guidance_flags": 0,
            "skull_common_count": skull_common,
            "reproj_valid": reproj_valid,
            "reproj_rmse_px": rmse if reproj_valid else 0.0,
            "eye_spheres_valid": eye_spheres_valid,
            "left_eye_mm": [0.0, 0.0, 0.0],
            "right_eye_mm": [0.0, 0.0, 0.0],
            "eye_safe_radius_mm": 0.0,
            "incidence_valid": incidence_valid,
            "incidence_deg": 0.0,
        },
        "target": {"valid": target_valid, "center_mm": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]},
        "head_pose": {
            "valid": pose_valid,
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "roll_deg": roll,
        },
        "timing": dict(timing),
    }


def _write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _analyze_list(tmp_path: Path, statuses: list[dict[str, object]], name: str = "status.json"):
    path = _write_json(tmp_path / name, statuses)
    return stability.analyze_file(path)


@pytest.fixture(scope="module")
def baseline_report():
    assert BASELINE.is_file(), f"missing baseline status file: {BASELINE}"
    return stability.analyze_file(BASELINE)


def test_baseline_live355_report_matches_recorded_facts(baseline_report):
    report = baseline_report
    assert report["format"] == "direct_status"
    assert report["metadata"]["calib_crc32"] == "ca0dff6f"
    assert report["metadata"]["sizes"] == [[3840, 2160], [1920, 1080]]
    assert report["sample_count"] == {
        "raw": 291,
        "unique": 291,
        "duplicates_removed": 0,
        "skipped_invalid": 0,
    }
    assert report["duration_ms"] == pytest.approx(15025.377)

    states = report["states"]
    assert states["counts"]["SOFT_3D"] == 279
    assert states["counts"]["JUMP_REJECT"] == 6
    assert states["counts"]["SEARCHING"] == 5
    assert states["counts"]["ACQUIRING"] == 1
    assert states["counts"]["LOCKED"] == 0
    assert states["longest_locked_run"] == 0
    assert states["longest_soft_3d_run"] == 92
    assert states["locked_pct"] == 0.0

    validity = report["validity"]
    assert validity["position_valid"]["count"] == 200
    assert validity["position_valid"]["pct"] == pytest.approx(200 / 291 * 100)
    assert validity["four_eye_corners_valid"]["count"] == 200
    assert validity["measured_frames"]["count"] == 286
    assert validity["reproj_valid"]["count"] == 279
    assert validity["pose_valid"]["count"] == 275
    assert validity["eye_spheres_valid"]["count"] == 56
    assert validity["incidence_valid"]["count"] == 0
    assert validity["target_valid"]["count"] == 0
    assert validity["cutoff_laser"]["count"] == 291
    assert validity["both_face_ok"]["count"] == 291

    rmse = report["rmse"]
    assert rmse["valid_count"] == 279
    assert rmse["invalid_count"] == 12
    assert rmse["over_limit_count"] == 277
    assert rmse["blocking_count"] == 289
    assert rmse["quantiles"]["p50"] == pytest.approx(6.307664472)
    assert rmse["quantiles"]["p95"] == pytest.approx(12.826334961)

    blockers = report["same_frame_blockers"]
    assert blockers["counts"]["rmse_bad"]["count"] == 289
    assert blockers["counts"]["time_error"]["count"] == 220
    assert blockers["counts"]["four_eye_corners_valid"]["count"] == 200
    assert blockers["counts"]["reproj_invalid"]["count"] == 12
    assert blockers["counts"]["rmse_over_limit"]["count"] == 277
    intersections = blockers["intersections"]
    assert intersections["rmse_bad_and_time_error"] == 219
    assert intersections["rmse_bad_and_four_eye_corners_valid"] == 199
    assert intersections["time_error_and_four_eye_corners_valid"] == 144
    assert intersections["rmse_bad_and_time_error_and_four_eye_corners_valid"] == 144
    assert intersections["rmse_bad_or_time_error"] == 290
    assert intersections["rmse_bad_or_time_error_or_four_eye_corners_invalid"] == 290
    assert intersections["all_three_clear"] == 1
    assert blockers["combinations"][
        "rmse_bad=true,time_error=true,four_eye_corners_valid=true"
    ] == 144

    points = report["measured_points"]
    assert points["source_counts"] == {
        "missing": 3570,
        "triangulated": 3685,
        "template_filled": 20,
        "other": 0,
    }
    assert points["total_points"] == 7275
    assert points["measured_total"] == 3685
    assert points["measured_frames"]["count"] == 286
    assert points["per_frame"]["p50"] == 14.0
    assert points["per_frame"]["p95"] == 15.0
    assert points["per_frame"]["min"] == 0.0
    assert points["per_frame"]["max"] == 15.0
    assert points["skull_common_count_mismatch_frames"] == 0

    continuity = report["frame_continuity"]
    assert continuity["seq"]["gap_events"] == 0
    assert continuity["seq"]["missing_frames"] == 0
    assert continuity["seq"]["max_gap"] == 1
    assert continuity["seq"]["backward_events"] == 0
    assert continuity["timestamps"]["non_monotonic_events"] == 0
    assert continuity["timestamps"]["delta_ms"]["p50"] == pytest.approx(51.3565)
    assert continuity["timestamps"]["delta_ms"]["max"] == pytest.approx(70.979)

    pose = report["pose"]
    assert pose["valid"]["count"] == 275
    assert pose["yaw_deg"]["p50"] == pytest.approx(10.39490592)
    assert pose["pitch_deg"]["p50"] == pytest.approx(-7.930232335)
    assert pose["roll_deg"]["p50"] == pytest.approx(2.981577499)

    timing = report["timing"]["fields"]
    assert timing["capture_ms"]["present"] == 291
    assert timing["capture_ms"]["quantiles"]["p50"] == pytest.approx(8.667)
    for key in ("frame_age_ms", "capture_age_ms", "inference_ms"):
        assert timing[key]["present"] == 0
        assert timing[key]["quantiles"]["count"] == 0
        assert timing[key]["quantiles"]["p50"] is None
    assert "optional_timing_absent=frame_age_ms,capture_age_ms,inference_ms" in report["warnings"]


def test_display_points_are_never_used_or_treated_as_measurements(tmp_path):
    statuses = [
        _make_status(seq=10, state="LOCKED", rmse=2.0),
        _make_status(seq=11, state="SOFT_3D", rmse=5.0, reasons=0x20),
    ]
    base = _analyze_list(tmp_path, statuses, "base.json")

    mutated = copy.deepcopy(statuses)
    for status in mutated:
        status["cam0_uv"] = [[99999.0, -99999.0] for _ in range(25)]
        status["cam1_uv"] = [[-12345.0, 54321.0] for _ in range(25)]
        status["cam0_conf"] = [0.0] * 25
        status["cam1_conf"] = [1.0] * 25
    changed = _analyze_list(tmp_path, mutated, "mutated.json")
    for report in (base, changed):
        report.pop("file", None)
    assert changed == base

    # With display points present but no raw points_3d, nothing is inferred.
    no_points = _make_status(seq=12)
    no_points.pop("points_3d")
    report = _analyze_list(tmp_path, [no_points], "no_points.json")
    assert report["validity"]["position_valid"]["count"] == 0
    assert report["validity"]["measured_frames"]["count"] == 0
    assert report["measured_points"]["measured_total"] == 0
    assert report["measured_points"]["source_counts"]["triangulated"] == 0
    assert "missing_points_3d_frames=1" in report["warnings"]


def test_nested_download_format_and_duplicate_seq_deduplication(tmp_path):
    first = _make_status(seq=10, state="LOCKED", rmse=2.0)
    second = _make_status(seq=11, state="LOCKED", rmse=2.0)
    nested = {
        "format": "dualvision-motion-status",
        "version": 1,
        "preview_only": True,
        "started_at": "2026-12-15T10:00:00Z",
        "samples": [
            {"t_rel_ms": 0.0, "wall_ms": 100, "wall_iso": "2026-12-15T10:00:00Z", "status": first},
            {"t_rel_ms": 5.0, "wall_ms": 105, "wall_iso": "2026-12-15T10:00:00Z", "status": first},
            {"t_rel_ms": 10.0, "wall_ms": 110, "wall_iso": "2026-12-15T10:00:00Z", "status": second},
        ],
    }
    path = _write_json(tmp_path / "download.json", nested)
    loaded = stability.load_status_samples(path)
    assert loaded["format"] == "download_nested"
    report = stability.analyze_loaded(loaded)
    assert report["sample_count"] == {
        "raw": 3,
        "unique": 2,
        "duplicates_removed": 1,
        "skipped_invalid": 0,
    }
    assert report["states"]["counts"]["LOCKED"] == 2
    assert report["states"]["longest_locked_run"] == 2
    assert report["metadata"]["format"] == "dualvision-motion-status"
    assert report["metadata"]["version"] == 1
    assert "duplicate_seq_removed=1" in report["warnings"]

    # Direct {"meta": ..., "samples": [status, ...]} and raw list forms both work.
    direct_meta = {"meta": {"calib_crc32": "deadbeef"}, "samples": [first, second]}
    direct_path = _write_json(tmp_path / "direct.json", direct_meta)
    direct_loaded = stability.load_status_samples(direct_path)
    assert direct_loaded["format"] == "direct_status"
    assert direct_loaded["metadata"]["calib_crc32"] == "deadbeef"
    direct_report = stability.analyze_loaded(direct_loaded)
    assert direct_report["sample_count"]["unique"] == 2
    assert direct_report["states"]["longest_locked_run"] == 2

    list_path = _write_json(tmp_path / "list.json", [first, second])
    list_loaded = stability.load_status_samples(list_path)
    assert list_loaded["format"] == "direct_status"
    assert list_loaded["raw_count"] == 2


def test_same_frame_blocker_intersections_are_not_cross_frame(tmp_path):
    statuses = [
        _make_status(seq=1, state="SOFT_3D", rmse=5.0, reproj_valid=True, reasons=0, four_valid=True),
        _make_status(seq=2, state="SOFT_3D", rmse=1.0, reproj_valid=True, reasons=0x20, four_valid=False),
        _make_status(
            seq=3,
            state="SOFT_3D",
            rmse=0.0,
            reproj_valid=False,
            reasons=0,
            four_valid=True,
            eye_spheres_valid=False,
        ),
        _make_status(seq=4, state="LOCKED", rmse=3.0, reproj_valid=True, reasons=0, four_valid=True),
    ]
    report = _analyze_list(tmp_path, statuses)
    blockers = report["same_frame_blockers"]
    assert blockers["counts"]["rmse_bad"]["count"] == 2
    assert blockers["counts"]["rmse_over_limit"]["count"] == 1
    assert blockers["counts"]["reproj_invalid"]["count"] == 1
    assert blockers["counts"]["time_error"]["count"] == 1
    assert blockers["counts"]["four_eye_corners_valid"]["count"] == 3
    assert blockers["intersections"]["rmse_bad_and_time_error"] == 0
    assert blockers["intersections"]["rmse_bad_and_four_eye_corners_valid"] == 2
    assert blockers["intersections"]["time_error_and_four_eye_corners_valid"] == 0
    assert blockers["intersections"]["rmse_bad_and_time_error_and_four_eye_corners_valid"] == 0
    assert blockers["intersections"]["rmse_bad_or_time_error_or_four_eye_corners_invalid"] == 3
    assert blockers["intersections"]["all_three_clear"] == 1
    combinations = blockers["combinations"]
    assert combinations["rmse_bad=true,time_error=false,four_eye_corners_valid=true"] == 2
    assert combinations["rmse_bad=false,time_error=true,four_eye_corners_valid=false"] == 1
    assert combinations["rmse_bad=false,time_error=false,four_eye_corners_valid=true"] == 1
    other = blockers["other_blockers"]
    assert other["eye_spheres_invalid"]["count"] == 1
    assert other["eye_spheres_invalid"]["with_rmse_bad"] == 1
    assert other["eye_spheres_invalid"]["with_time_error"] == 0
    assert other["eye_spheres_invalid"]["with_four_eye_corners_valid"] == 1

    assert report["states"]["counts"]["SOFT_3D"] == 3
    assert report["states"]["counts"]["LOCKED"] == 1
    assert report["states"]["longest_soft_3d_run"] == 3
    assert report["states"]["longest_locked_run"] == 1
    assert report["states"]["longest_locked_or_soft_3d_run"] == 4
    assert report["rmse"]["valid_count"] == 3
    assert report["rmse"]["invalid_count"] == 1
    assert report["rmse"]["quantiles"]["p50"] == pytest.approx(3.0)


def test_optional_timing_fields_and_quantiles(tmp_path):
    statuses = [
        _make_status(
            seq=10 + index,
            timing={
                "capture_ms": 8.0 + index,
                "frame_age_ms": 10.0 + 10.0 * index,
                "capture_age_ms": 5.0 + 10.0 * index,
                "inference_ms": 2.0 + 2.0 * index,
            },
        )
        for index in range(4)
    ]
    report = _analyze_list(tmp_path, statuses)
    fields = report["timing"]["fields"]
    assert fields["frame_age_ms"]["present"] == 4
    assert fields["frame_age_ms"]["quantiles"]["p50"] == pytest.approx(25.0)
    assert fields["capture_age_ms"]["present"] == 4
    assert fields["capture_age_ms"]["quantiles"]["p50"] == pytest.approx(20.0)
    assert fields["inference_ms"]["present"] == 4
    assert fields["inference_ms"]["quantiles"]["p50"] == pytest.approx(5.0)
    assert fields["capture_ms"]["present"] == 4
    assert fields["capture_ms"]["quantiles"]["p50"] == pytest.approx(9.5)
    assert not any("optional_timing_absent" in warning for warning in report["warnings"])


def test_sequence_gaps_backward_seq_and_locked_run_breaks(tmp_path):
    statuses = [
        _make_status(seq=10, timestamp_us=1_000_000, state="LOCKED"),
        _make_status(seq=11, timestamp_us=1_001_000, state="LOCKED"),
        _make_status(seq=11, timestamp_us=1_002_000, state="LOCKED"),  # duplicate, removed
        _make_status(seq=14, timestamp_us=1_003_000, state="LOCKED"),  # gap: 12,13 missing
        _make_status(seq=15, timestamp_us=1_004_000, state="LOCKED"),
        _make_status(seq=13, timestamp_us=1_005_000, state="LOCKED"),  # backward seq
        _make_status(seq=16, timestamp_us=1_006_000, state="SOFT_3D"),  # gap from 13
        _make_status(seq=17, timestamp_us=1_007_000, state="SOFT_3D"),
        _make_status(seq=18, timestamp_us=1_008_000, state="SEARCHING"),
        _make_status(seq=19, timestamp_us=1_009_000, state="LOCKED"),
        _make_status(seq=20, timestamp_us=1_010_000, state="LOCKED"),
    ]
    report = _analyze_list(tmp_path, statuses)
    assert report["sample_count"]["raw"] == 11
    assert report["sample_count"]["unique"] == 10
    assert report["sample_count"]["duplicates_removed"] == 1
    seq = report["frame_continuity"]["seq"]
    assert seq["gap_events"] == 2
    assert seq["missing_frames"] == 4
    assert seq["max_gap"] == 3
    assert seq["backward_events"] == 1
    assert report["states"]["counts"]["LOCKED"] == 7
    assert report["states"]["longest_locked_run"] == 2
    assert report["states"]["longest_soft_3d_run"] == 2
    assert report["states"]["longest_locked_or_soft_3d_run"] == 2
    assert "duplicate_seq_removed=1" in report["warnings"]
    assert "backward_seq_events=1" in report["warnings"]

    # Non-monotonic timestamps are reported and also break a consecutive run.
    bad_time = _analyze_list(
        tmp_path,
        [
            _make_status(seq=1, timestamp_us=1_000_000, state="LOCKED"),
            _make_status(seq=2, timestamp_us=999_000, state="LOCKED"),
        ],
        "bad_time.json",
    )
    assert bad_time["frame_continuity"]["timestamps"]["non_monotonic_events"] == 1
    assert bad_time["duration_ms"] is None
    assert bad_time["states"]["longest_locked_run"] == 1
    assert "non_monotonic_timestamps=1" in bad_time["warnings"]


def test_measured_points_sources_and_pose_validity(tmp_path):
    status = _make_status(
        seq=1,
        point_overrides={4: 2, 5: 0, 15: 1, 16: 1},
        pose_valid=False,
    )
    report = _analyze_list(tmp_path, [status])
    points = report["measured_points"]
    assert points["source_counts"]["template_filled"] == 1
    assert points["source_counts"]["missing"] == 9  # default P15..P24 (10) - P15/P16 + P5
    assert points["source_counts"]["triangulated"] == 15  # P0..P14 - P4/P5 + P15/P16
    assert points["measured_total"] == 15
    assert points["measured_frames"]["count"] == 1
    assert points["per_frame"]["p50"] == 15.0
    assert points["four_eye_corners_valid"]["count"] == 1
    assert report["pose"]["valid"]["count"] == 0
    assert report["pose"]["yaw_deg"]["count"] == 0
    assert report["same_frame_blockers"]["counts"]["pose_invalid"]["count"] == 1


def test_cli_json_envelope_and_baseline_comparison(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--json", str(BASELINE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "motion-stability-report/v1"
    assert envelope["definitions"]["display_points"]
    assert len(envelope["reports"]) == 1
    assert envelope["reports"][0]["states"]["counts"]["SOFT_3D"] == 279
    assert "comparisons" not in envelope

    baseline_frames = [
        _make_status(seq=1, state="SOFT_3D", rmse=6.0, reasons=0, four_valid=True),
        _make_status(seq=2, state="SOFT_3D", rmse=6.0, reasons=0, four_valid=True),
    ]
    new_frames = [
        _make_status(
            seq=1,
            state="LOCKED",
            rmse=2.0,
            reasons=0,
            four_valid=True,
            timing={
                "capture_ms": 7.0,
                "frame_age_ms": 20.0,
                "capture_age_ms": 10.0,
                "inference_ms": 5.0,
            },
        ),
        _make_status(
            seq=2,
            state="LOCKED",
            rmse=2.0,
            reasons=0,
            four_valid=True,
            timing={
                "capture_ms": 7.0,
                "frame_age_ms": 22.0,
                "capture_age_ms": 12.0,
                "inference_ms": 6.0,
            },
        ),
    ]
    baseline_path = _write_json(tmp_path / "baseline.json", baseline_frames)
    new_path = _write_json(tmp_path / "new.json", new_frames)

    for args in (
        ["--json", str(baseline_path), str(new_path)],
        ["--json", "--baseline", str(baseline_path), str(new_path)],
    ):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert len(data["reports"]) == 2 if "--baseline" not in args else len(data["reports"]) == 1
        assert len(data["comparisons"]) == 1
        comparison = data["comparisons"][0]
        assert comparison["delta"]["locked_pct"] == pytest.approx(100.0)
        assert comparison["delta"]["longest_locked_run"] == pytest.approx(2.0)
        assert comparison["delta"]["rmse_p50_px"] == pytest.approx(-4.0)
        assert comparison["delta"]["all_three_clear"] == pytest.approx(2.0)
        assert comparison["delta"]["optional_timing_present"]["frame_age_ms"] == pytest.approx(2.0)

    text = subprocess.run(
        [sys.executable, str(SCRIPT), str(baseline_path), str(new_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert text.returncode == 0, text.stderr
    assert "对照" in text.stdout
    assert "LOCKED" in text.stdout

    bad = _write_json(tmp_path / "bad.json", {"not": "a status"})
    failed = subprocess.run(
        [sys.executable, str(SCRIPT), "--json", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode != 0
    assert "error:" in failed.stderr
