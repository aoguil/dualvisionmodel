"""Tests for Route-1 RV1126B binary formats (DVHP/DVSC/DVHB), C99 enroll/track/safety runtime, RKNN prep, and guided CLI."""
from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from dualvision.calibration import (
    STEREO_CALIB_MAGIC,
    load_calibration_bin,
    save_calibration_bin,
)
from dualvision.capture import CameraFrame, StereoFramePair
from dualvision.cli import main as cli_main
from dualvision.flame_head import (
    EDGE_ANCHOR_NAMES,
    EDGE_BASIS_MAGIC,
    EDGE_PROFILE_MAGIC,
    load_head_basis,
    load_head_basis_bin,
    load_head_profile_bin,
    save_head_basis_bin,
    save_head_profile_bin,
)
from dualvision.head_multiview import fit_multiview_head_neck
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.head_tracker import FullHeadTracker

_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str):
    path = _ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dvhp_binary_profile_roundtrip_and_crc_validation(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=13)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="dvhp_subj")
    bin_path = save_head_profile_bin(fit.profile, tmp_path / "profile.bin")
    assert bin_path.is_file()
    raw = bytearray(bin_path.read_bytes())
    assert raw[:4] == EDGE_PROFILE_MAGIC

    parsed = load_head_profile_bin(bin_path)
    assert parsed["subject_id"] == "dvhp_subj"
    assert parsed["num_vertices"] == fit.profile.num_vertices
    assert parsed["num_anchors"] == len(EDGE_ANCHOR_NAMES)
    assert np.allclose(parsed["v_personalized_mm"], fit.profile.v_personalized_mm, atol=1e-6)
    assert np.allclose(parsed["lbs_weights"], fit.profile.lbs_weights, atol=1e-6)
    assert np.allclose(parsed["canonical_mm_468"], fit.profile.canonical_mm_468, atol=1e-6)
    assert np.array_equal(parsed["region_labels"], fit.profile.region_labels)
    assert parsed["profile_anchors"] == fit.profile.profile_anchors

    corrupted = tmp_path / "corrupted.bin"
    raw[-10] ^= 0x5A
    corrupted.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        load_head_profile_bin(corrupted)


def test_dvsc_and_dvhb_binary_roundtrip_and_crc_validation(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=5)
    calib_path = save_calibration_bin(ds.calibration, tmp_path / "calib.dvsc")
    raw_c = bytearray(calib_path.read_bytes())
    assert raw_c[:4] == STEREO_CALIB_MAGIC
    assert len(raw_c) == 420
    loaded_c = load_calibration_bin(calib_path)
    assert np.allclose(loaded_c.cam0.K, ds.calibration.cam0.K, atol=1e-9)
    assert np.allclose(loaded_c.R, ds.calibration.R, atol=1e-9)
    assert np.allclose(loaded_c.T_mm, ds.calibration.T_mm, atol=1e-9)

    raw_c[-5] ^= 0x3C
    bad_calib = tmp_path / "bad_calib.dvsc"
    bad_calib.write_bytes(bytes(raw_c))
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        load_calibration_bin(bad_calib)

    basis = load_head_basis()
    basis_path = save_head_basis_bin(basis, tmp_path / "basis.dvhb")
    raw_b = bytearray(basis_path.read_bytes())
    assert raw_b[:4] == EDGE_BASIS_MAGIC
    loaded_b = load_head_basis_bin(basis_path)
    assert loaded_b["num_vertices"] == basis.num_vertices
    assert loaded_b["num_faces"] == len(basis.faces)
    assert loaded_b["num_shape_modes"] == basis.num_shape_modes
    assert np.allclose(loaded_b["v_template_mm"], basis.v_template_mm, atol=1e-6)
    assert np.allclose(loaded_b["shapedirs"], basis.shapedirs, atol=1e-6)
    assert np.allclose(loaded_b["J_regressor"], basis.J_regressor, atol=1e-6)

    raw_b[-17] ^= 0xA5
    bad_basis = tmp_path / "bad_basis.dvhb"
    bad_basis.write_bytes(bytes(raw_b))
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        load_head_basis_bin(bad_basis)


def test_host_c99_runtime_matches_python_tracker_across_5_views(tmp_path: Path) -> None:
    subprocess.run(["make", "-C", str(_ROOT / "edge"), "host"], check=True)
    host_cli = _ROOT / "artifacts/edge_build/host/rv1126b_head_cli"
    assert host_cli.is_file()

    ds = generate_synthetic_multiview_dataset(seed=7)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="c99_parity")
    profile_bin = save_head_profile_bin(fit.profile, tmp_path / "c99_parity.bin")

    bench_mod = _load_script_module("bench_rv1126b_edge", "scripts/bench_rv1126b_edge.py")
    obs_bin = bench_mod.write_dvob_observations(ds.observations, ds.view_truths, tmp_path / "obs.dvob")

    verify_json = json.loads(
        subprocess.run(
            [str(host_cli), "--verify", str(profile_bin), str(obs_bin)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    tracker = FullHeadTracker(fit.profile)
    parity = bench_mod.compare_python_vs_c(verify_json, ds, tracker, enforce_limits=True)
    assert len(parity) == 5
    for row in parity:
        assert row["py_vs_c_rot_deg"] < 0.25
        assert row["py_vs_c_eye_mm"] < 0.25
        assert row["py_vs_c_neck_mm"] < 0.5
        assert row["neck_front_eye_clearance_mm"] > 60.0

    view_m80 = next(r for r in parity if abs(r["true_yaw_deg"] + 80.0) < 1e-3)
    assert view_m80["regime_c"] == "profile_right"
    assert view_m80["truth_rot_err_deg"] < 2.0


def test_host_c99_on_device_enroll_and_track2d_end_to_end(tmp_path: Path) -> None:
    subprocess.run(["make", "-C", str(_ROOT / "edge"), "host"], check=True)
    host_cli = _ROOT / "artifacts/edge_build/host/rv1126b_head_cli"

    ds = generate_synthetic_multiview_dataset(seed=41)
    bench_mod = _load_script_module("bench_rv1126b_edge", "scripts/bench_rv1126b_edge.py")
    basis_bin = save_head_basis_bin(ds.basis, tmp_path / "basis.dvhb")
    calib_bin = save_calibration_bin(ds.calibration, tmp_path / "scheme_a.dvsc")
    obs_bin = bench_mod.write_dvob_observations(ds.observations, ds.view_truths, tmp_path / "obs.dvob")
    pix2d_bin = bench_mod.write_dv2d_observations(ds.observations, ds.calibration, tmp_path / "pix2d.dv2d")
    enrolled_bin = tmp_path / "enrolled.bin"

    enroll_json = json.loads(
        subprocess.run(
            [str(host_cli), "--enroll", str(basis_bin), str(obs_bin), str(enrolled_bin), "c99_subj"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert enroll_json["surface_fit_rmse_mm"] < 2.0
    parsed = load_head_profile_bin(enrolled_bin)
    assert parsed["subject_id"] == "c99_subj"

    verify_json = json.loads(
        subprocess.run(
            [str(host_cli), "--verify", str(enrolled_bin), str(obs_bin)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    bench_mod.verify_views_vs_truth(verify_json, ds, "unit_c99_enrolled")

    track2d_json = json.loads(
        subprocess.run(
            [str(host_cli), "--track2d", str(calib_bin), str(enrolled_bin), str(pix2d_bin)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    rows = bench_mod.verify_views_vs_truth(track2d_json, ds, "unit_c99_track2d", require_safety=True)
    assert len(rows) == 5
    for row in rows:
        assert row["reproj_rmse_px"] < 0.5


def test_prepare_rknn_models_extraction_and_manifest(tmp_path: Path) -> None:
    prep_mod = _load_script_module("prepare_rknn_models", "scripts/prepare_rknn_models.py")
    manifest_path = prep_mod.prepare_rknn_models(out_dir=tmp_path / "edge_models")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["target_platform"] == "rv1126b"
    assert Path(manifest["head_basis_dvhb"]["path"]).is_file()
    models = manifest["models"]
    assert set(models.keys()) == {"pose_detector", "pose_landmarks", "selfie_multiclass"}
    assert models["pose_detector"]["inputs"][0]["shape"] == [1, 224, 224, 3]
    assert models["pose_landmarks"]["inputs"][0]["shape"] == [1, 256, 256, 3]
    assert models["pose_landmarks"]["rknn_config"]["std_values"] == [[255.0, 255.0, 255.0]]
    assert models["selfie_multiclass"]["inputs"][0]["shape"] == [1, 256, 256, 3]
    assert models["selfie_multiclass"]["outputs"][0]["shape"] == [1, 256, 256, 6]
    for entry in models.values():
        assert Path(entry["tflite_path"]).is_file()


def test_cli_calibrate_bin_output_and_guided_capture_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = generate_synthetic_multiview_dataset(seed=3)
    calib_json = tmp_path / "stereo.json"
    calib_bin = tmp_path / "stereo.dvsc"

    # Mock calibration directory loader to verify CLI --bin-output export cleanly
    monkeypatch.setattr("dualvision.cli._calibrate_directory", lambda *_args, **_kwargs: ds.calibration)
    rc_cal = cli_main([
        "calibrate",
        "--input-dir", str(tmp_path),
        "--output", str(calib_json),
        "--bin-output", str(calib_bin),
    ])
    assert rc_cal == 0
    assert calib_json.is_file() and calib_bin.is_file()
    assert load_calibration_bin(calib_bin).baseline_mm == pytest.approx(ds.calibration.baseline_mm, abs=1e-6)

    # Mock guided ChArUco capture: reject first blank frame, accept second valid ChArUco frame
    board_cfg_path = _ROOT / "artifacts/acceptance/calibration_target/board.json"
    cfg = json.loads(board_cfg_path.read_text(encoding="utf-8"))
    board_img = cv2.aruco.CharucoBoard(
        (cfg["cols"], cfg["rows"]),
        cfg["square_mm"],
        cfg["marker_mm"],
        cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"])),
    ).generateImage((640, 480), marginSize=30)
    board_bgr = cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR)
    blank_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

    class _FakeSshSource:
        serial = "ssh:root@mock"
        TRANSPORT_NAME = "ssh"

        def __init__(self, **_kwargs) -> None:
            self._n = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def capture_pair(self, _max_sync: float) -> StereoFramePair:
            img = blank_bgr if self._n == 0 else board_bgr
            self._n += 1
            return StereoFramePair(
                pair_id=0,
                cam0=CameraFrame("cam0_sc530ai", img.copy(), 100.0, self._n),
                cam1=CameraFrame("cam1_gc2093", img.copy(), 102.0, self._n),
                sync_delta_ms=2.0,
                source_mode="ssh_vicap_raw",
            )

    monkeypatch.setattr("dualvision.cli.RV1126BSshFrameSource", _FakeSshSource)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    cap_dir = tmp_path / "guided_cap"
    rc_cap = cli_main([
        "capture",
        "--ssh-host", "192.168.0.23",
        "--guided",
        "--board-config", str(board_cfg_path),
        "--pairs", "1",
        "--output-dir", str(cap_dir),
    ])
    assert rc_cap == 0
    manifest = json.loads((cap_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["pairs"]) == 1
    assert (cap_dir / "cam0_0000.png").is_file()
