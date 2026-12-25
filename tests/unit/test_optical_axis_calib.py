"""Offline unit & HTTP integration tests for Real NIR Optical Axis Calibration (v1)."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import threading
import urllib.request

import cv2
import numpy as np
import pytest

from dualvision.calibration import CameraIntrinsics, StereoCalibration, epipolar_matrices, save_calibration
from dualvision.optical_axis_calib import (
    FrameMetadata,
    QualityConfig,
    TargetBoardConfig,
    analyze_station_pair,
    calibration_fingerprint,
    detect_charuco_and_pose,
    fit_and_validate_optical_axis,
    get_target_preset,
    render_station_overlay,
    render_synthetic_station_pair,
    select_auto_exposure_bracket,
)
from dualvision.web_studio import StudioSession, create_studio_server


def _make_test_stereo_calib() -> StereoCalibration:
    """Create a realistic dual-camera stereo calibration (cam0 wide 1280x720, cam1 tele 960x540) for fast tests."""
    k0 = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    k1 = np.array([[1050.0, 0.0, 480.0], [0.0, 1050.0, 270.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d0 = np.zeros((5,), dtype=np.float64)
    d1 = np.zeros((5,), dtype=np.float64)
    ang = math.radians(-1.5)
    R = np.array(
        [[math.cos(ang), 0.0, math.sin(ang)], [0.0, 1.0, 0.0], [-math.sin(ang), 0.0, math.cos(ang)]],
        dtype=np.float64,
    )
    T = np.array([-55.6, 0.8, 1.2], dtype=np.float64)
    E, F = epipolar_matrices(k0, k1, R, T)
    return StereoCalibration(
        cam0=CameraIntrinsics(name="cam0", resolution=(1280, 720), K=k0, dist_coeffs=d0, reproj_rms_px=0.2),
        cam1=CameraIntrinsics(name="cam1", resolution=(960, 540), K=k1, dist_coeffs=d1, reproj_rms_px=0.2),
        R=R,
        T_mm=T,
        E=E,
        F=F,
        baseline_mm=float(np.linalg.norm(T)),
        stereo_rms_px=0.31,
        epipolar_median_px=0.12,
        pairs_used=12,
    )


def _meta(calib: StereoCalibration, cam_id: str, cid: str, seq: int = 1, source_kind: str = "synthetic") -> FrameMetadata:
    intr = calib.cam0 if cam_id == "cam0" else calib.cam1
    return FrameMetadata(
        camera_id=cam_id,
        width=int(intr.resolution[0]),
        height=int(intr.resolution[1]),
        frame_seq=seq,
        timestamp_us=seq * 33_333,
        calib_id=cid,
        source_kind=source_kind,
    )


def test_corner_quadrants_preserved_and_insufficient_markers_rejected() -> None:
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    cfg = get_target_preset("screen_matte_paper")

    # 1. All 4 corner regions visible (central matte paper covers middle) -> ACCEPTED
    syn_ok = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[10.0, -10.0, 650.0],
        noise_seed=11,
    )
    st_ok = analyze_station_pair(
        station_id="ok_4corners",
        role="fit",
        off_img=syn_ok["off_img"],
        on_img=syn_ok["on_img"],
        off_meta=_meta(calib, "cam0", cid, 10),
        on_meta=_meta(calib, "cam0", cid, 11),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_ok["ok"] is True
    assert set(st_ok["pose_qc"]["quadrants_hit"]) == {"TL", "TR", "BL", "BR"}
    assert st_ok["pose_qc"]["n_markers"] >= 4
    assert st_ok["pose_qc"]["n_corners"] >= 8

    # 2. Occlude two top corner quadrants -> REJECTED
    syn_bad = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[10.0, -10.0, 650.0],
        occlude_quadrants=("TL", "TR"),
        noise_seed=12,
    )
    st_bad = analyze_station_pair(
        station_id="missing_corners",
        role="fit",
        off_img=syn_bad["off_img"],
        on_img=syn_bad["on_img"],
        off_meta=_meta(calib, "cam0", cid, 12),
        on_meta=_meta(calib, "cam0", cid, 13),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_bad["ok"] is False
    assert st_bad["status"] == "REJECTED_RECAPTURE"
    assert any("corner_quadrants_incomplete" in r or "insufficient" in r for r in st_bad["reasons"])


def test_nonzero_offset_vs_formal_zero_offset_and_coarse_guard() -> None:
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    true_origin = np.array([15.0, -12.0, 0.0], dtype=np.float64)
    true_dir = np.array([0.014, -0.009, 1.0], dtype=np.float64)
    true_dir /= np.linalg.norm(true_dir)

    # A. Non-zero known receiver offset (+6.0 mm toward camera) on tilted board -> exact recovery
    cfg_nonzero = TargetBoardConfig.from_dict(
        {
            "preset_id": "formal_rigid_board",
            "plane_offset_mm": 6.0,
            "plane_offset_known": True,
            "coplanar_verified": False,
            "is_temporary": False,
        }
    )
    assert cfg_nonzero.formal_pass_allowed is True

    stations = []
    for stid, role, center, tilt, seed in [
        ("fit_500", "fit", [22.0, -16.0, 500.0], (8.0, -6.0), 21),
        ("fit_700", "fit", [25.0, -18.0, 700.0], (-7.0, 5.0), 22),
        ("fit_1000", "fit", [30.0, -21.0, 1000.0], (5.0, 6.0), 23),
        ("val_820", "validation", [27.0, -19.0, 820.0], (-6.0, -4.0), 24),
    ]:
        syn = render_synthetic_station_pair(
            board_cfg=cfg_nonzero,
            calib=calib,
            pose_camera="cam0",
            spot_camera="cam0",
            board_center_cam0_mm=center,
            board_tilt_deg=tilt,
            true_axis_origin_cam0_mm=true_origin,
            true_axis_dir_cam0=true_dir,
            true_plane_offset_mm=6.0,
            noise_seed=seed,
        )
        st = analyze_station_pair(
            station_id=stid,
            role=role,
            off_img=syn["off_img"],
            on_img=syn["on_img"],
            off_meta=_meta(calib, "cam0", cid, seed),
            on_meta=_meta(calib, "cam0", cid, seed + 1),
            board_cfg=cfg_nonzero,
            calib=calib,
            calib_id=cid,
        )
        assert st["ok"], st["reasons"]
        stations.append(st)

    sol_num = fit_and_validate_optical_axis(
        stations, board_cfg=cfg_nonzero, calib=calib, calib_id=cid, error_threshold_mm=None
    )
    assert sol_num["verdict"] == "NUMERIC_ONLY"
    assert sol_num["validation_summary"]["max_total_err_mm"] < 0.5

    sol_pass = fit_and_validate_optical_axis(
        stations, board_cfg=cfg_nonzero, calib=calib, calib_id=cid, error_threshold_mm=1.0
    )
    assert sol_pass["verdict"] == "PASS"

    # B. Temporary screen+matte paper preset with unknown offset -> MUST be COARSE_ONLY, never formal PASS
    cfg_temp = get_target_preset("screen_matte_paper")
    assert cfg_temp.formal_pass_allowed is False
    sol_coarse = fit_and_validate_optical_axis(
        stations, board_cfg=cfg_temp, calib=calib, calib_id=cid, error_threshold_mm=5.0
    )
    assert sol_coarse["verdict"] == "COARSE_ONLY"

    # C. Formal rigid board with 0.0 offset but coplanar_verified=False -> also cannot formally pass
    cfg_unverified_zero = TargetBoardConfig.from_dict(
        {
            "preset_id": "formal_rigid_board",
            "plane_offset_mm": 0.0,
            "plane_offset_known": True,
            "coplanar_verified": False,
            "is_temporary": False,
        }
    )
    assert cfg_unverified_zero.formal_pass_allowed is False


def test_camera_mapping_resolution_preview_and_extrinsics_rejected() -> None:
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    cfg = get_target_preset("formal_rigid_board")

    syn = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam1",
        board_center_cam0_mm=[-10.0, -12.0, 750.0],
        board_tilt_deg=(3.0, -2.0),
        true_axis_origin_cam0_mm=[-8.0, -10.0, 0.0],
        true_axis_dir_cam0=[0.0, 0.0, 1.0],
        noise_seed=31,
    )

    # 1. Valid cross-camera (pose=cam0, spot=cam1) with verified extrinsics -> ACCEPTED and accurate
    st_cross = analyze_station_pair(
        station_id="cross_ok",
        role="fit",
        off_img=syn["off_img"],
        on_img=syn["on_img"],
        off_meta=_meta(calib, "cam1", cid, 1),
        on_meta=_meta(calib, "cam1", cid, 2),
        pose_off_img=syn["pose_off_img"],
        pose_on_img=syn["pose_on_img"],
        pose_off_meta=_meta(calib, "cam0", cid, 1),
        pose_on_meta=_meta(calib, "cam0", cid, 2),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
        pose_camera="cam0",
        spot_camera="cam1",
    )
    assert st_cross["ok"], st_cross["reasons"]
    err_3d = float(np.linalg.norm(np.array(st_cross["spot_3d_cam0_mm"]) - np.array(syn["true_spot_cam0_mm"])))
    assert err_3d < 0.8

    # 2. Wrong camera_id mapping -> REJECTED
    st_wrong_cam = analyze_station_pair(
        station_id="wrong_cam",
        role="fit",
        off_img=syn["off_img"],
        on_img=syn["on_img"],
        off_meta=_meta(calib, "cam0", cid, 1),  # mismatched!
        on_meta=_meta(calib, "cam1", cid, 2),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
        pose_camera="cam1",
        spot_camera="cam1",
    )
    assert st_wrong_cam["ok"] is False
    assert any("camera_id_mismatch" in r for r in st_wrong_cam["reasons"])

    # 3. Browser preview JPEG -> REJECTED
    st_prev = analyze_station_pair(
        station_id="preview_rej",
        role="fit",
        off_img=syn["pose_off_img"],
        on_img=syn["pose_on_img"],
        off_meta=_meta(calib, "cam0", cid, 1, source_kind="preview_jpeg"),
        on_meta=_meta(calib, "cam0", cid, 2, source_kind="preview_jpeg"),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_prev["ok"] is False
    assert any("preview_jpeg_forbidden" in r for r in st_prev["reasons"])

    # 4. Unverified / corrupted extrinsics for cross-camera -> REJECTED
    bad_calib = replace(_make_test_stereo_calib(), R=np.zeros((3, 3), dtype=np.float64))
    st_bad_ext = analyze_station_pair(
        station_id="bad_ext",
        role="fit",
        off_img=syn["off_img"],
        on_img=syn["on_img"],
        off_meta=_meta(bad_calib, "cam1", cid, 1),
        on_meta=_meta(bad_calib, "cam1", cid, 2),
        pose_off_img=syn["pose_off_img"],
        pose_on_img=syn["pose_on_img"],
        pose_off_meta=_meta(bad_calib, "cam0", cid, 1),
        pose_on_meta=_meta(bad_calib, "cam0", cid, 2),
        board_cfg=cfg,
        calib=bad_calib,
        calib_id=cid,
        pose_camera="cam0",
        spot_camera="cam1",
    )
    assert st_bad_ext["ok"] is False
    assert any("unverified_extrinsics" in r for r in st_bad_ext["reasons"])


def test_overexposure_truncation_and_board_motion_rejected() -> None:
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    cfg = get_target_preset("formal_rigid_board")

    # 1. Overexposed / saturated spot -> REJECTED
    syn_sat = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[10.0, -10.0, 650.0],
        spot_sigma_px=12.0,
        spot_peak_intensity=320.0,
        noise_seed=41,
    )
    st_sat = analyze_station_pair(
        station_id="sat",
        role="fit",
        off_img=syn_sat["off_img"],
        on_img=syn_sat["on_img"],
        off_meta=_meta(calib, "cam0", cid, 1),
        on_meta=_meta(calib, "cam0", cid, 2),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_sat["ok"] is False
    assert any("spot_overexposed_saturated" in r for r in st_sat["reasons"])

    # 2. Truncated spot touching receiver-zone boundary -> REJECTED
    # Place spot right on the right edge of the receiver zone (x1=0.82 -> ~89.6mm from center on 7x5 40mm board)
    syn_base = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[0.0, 0.0, 650.0],
        true_axis_origin_cam0_mm=[87.0, 0.0, 0.0],  # shifts spot right onto receiver boundary!
        true_axis_dir_cam0=[0.0, 0.0, 1.0],
        spot_sigma_px=10.0,
        spot_peak_intensity=135.0,
        noise_seed=42,
    )
    st_trunc = analyze_station_pair(
        station_id="trunc",
        role="fit",
        off_img=syn_base["off_img"],
        on_img=syn_base["on_img"],
        off_meta=_meta(calib, "cam0", cid, 3),
        on_meta=_meta(calib, "cam0", cid, 4),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_trunc["ok"] is False
    assert any("spot_truncated_at_boundary" in r for r in st_trunc["reasons"])

    # 3. Board moved between OFF and ON frames -> REJECTED
    syn_move = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[10.0, -10.0, 650.0],
        on_shift_px=(4.5, 2.5),
        noise_seed=43,
    )
    st_move = analyze_station_pair(
        station_id="moved",
        role="fit",
        off_img=syn_move["off_img"],
        on_img=syn_move["on_img"],
        off_meta=_meta(calib, "cam0", cid, 5),
        on_meta=_meta(calib, "cam0", cid, 6),
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st_move["ok"] is False
    assert any("board_moved_between_off_on" in r for r in st_move["reasons"])


def test_synthetic_axis_recovery_and_validation_strictly_excluded_from_fit() -> None:
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    cfg = get_target_preset("formal_rigid_board")

    true_origin = np.array([18.5, -14.0, 0.0], dtype=np.float64)
    true_dir = np.array([0.015, -0.011, 1.0], dtype=np.float64)
    true_dir /= np.linalg.norm(true_dir)

    stations = []
    for stid, role, center, tilt, seed in [
        ("fit_500", "fit", [26.0, -19.0, 500.0], (4.0, -3.0), 51),
        ("fit_700", "fit", [29.0, -21.0, 700.0], (-4.0, 4.0), 52),
        ("fit_900", "fit", [32.0, -24.0, 900.0], (3.0, 3.0), 53),
        ("val_600", "validation", [27.5, -20.0, 600.0], (-4.0, -3.0), 54),
    ]:
        syn = render_synthetic_station_pair(
            board_cfg=cfg,
            calib=calib,
            pose_camera="cam0",
            spot_camera="cam0",
            board_center_cam0_mm=center,
            board_tilt_deg=tilt,
            true_axis_origin_cam0_mm=true_origin,
            true_axis_dir_cam0=true_dir,
            noise_seed=seed,
        )
        st = analyze_station_pair(
            station_id=stid,
            role=role,
            off_img=syn["off_img"],
            on_img=syn["on_img"],
            off_meta=_meta(calib, "cam0", cid, seed),
            on_meta=_meta(calib, "cam0", cid, seed + 1),
            board_cfg=cfg,
            calib=calib,
            calib_id=cid,
        )
        assert st["ok"], st["reasons"]
        stations.append(st)

    sol_clean = fit_and_validate_optical_axis(
        stations, board_cfg=cfg, calib=calib, calib_id=cid, error_threshold_mm=1.0
    )
    assert sol_clean["verdict"] == "PASS"
    assert sol_clean["fit_station_ids"] == ["fit_500", "fit_700", "fit_900"]
    assert sol_clean["validation_station_ids"] == ["val_600"]

    rec_origin = np.array(sol_clean["axis"]["point_on_axis_z0_mm"])
    rec_dir = np.array(sol_clean["axis"]["unit_dir"])
    ang_err_deg = math.degrees(math.acos(np.clip(float(np.dot(rec_dir, true_dir)), -1.0, 1.0)))
    assert ang_err_deg < 0.08
    assert float(np.linalg.norm(rec_origin - true_origin)) < 0.8
    assert sol_clean["validation_summary"]["max_total_err_mm"] < 0.5

    # Perturb ONLY the validation station's 3D spot by +10 mm along board X:
    # fitted axis MUST remain bit-for-bit identical while validation error jumps ~10 mm!
    stations_perturbed = json.loads(json.dumps(stations))
    val_st = [s for s in stations_perturbed if s["role"] == "validation"][0]
    bx = np.array(val_st["receiver_plane_cam0"]["axis_x"])
    val_st["spot_3d_cam0_mm"] = (np.array(val_st["spot_3d_cam0_mm"]) + 10.0 * bx).tolist()

    sol_pert = fit_and_validate_optical_axis(
        stations_perturbed, board_cfg=cfg, calib=calib, calib_id=cid, error_threshold_mm=1.0
    )
    assert np.allclose(sol_pert["axis"]["point_on_axis_z0_mm"], sol_clean["axis"]["point_on_axis_z0_mm"], atol=1e-12)
    assert np.allclose(sol_pert["axis"]["unit_dir"], sol_clean["axis"]["unit_dir"], atol=1e-12)
    assert sol_pert["validation_results"][0]["total_err_mm"] > 9.0
    assert sol_pert["verdict"] == "FAIL"

    # Overlay rendering smoke check
    syn_last = render_synthetic_station_pair(
        board_cfg=cfg, calib=calib, pose_camera="cam0", spot_camera="cam0", board_center_cam0_mm=[31.0, -23.0, 820.0]
    )
    ov = render_station_overlay(syn_last["on_img"], stations[-1], eval_item=sol_clean["validation_results"][0])
    assert ov.ndim == 3 and ov.shape[2] == 3 and ov.shape[1] <= 1280


def test_web_studio_optical_axis_both_presets_e2e_and_no_light_controls(tmp_path: Path) -> None:
    """End-to-end Web Studio HTTP test for BOTH presets (① Screen+MattePaper & ② FormalRigidBoard)."""
    calib = _make_test_stereo_calib()
    calib_path = tmp_path / "stereo.json"
    save_calibration(calib, calib_path)
    calib_before = calib_path.read_bytes()

    session = StudioSession(
        source_factory=lambda: None,
        captures_dir=tmp_path / "captures",
        outputs_dir=tmp_path / "outputs",
        calib_path=calib_path,
    )
    server, base_url = create_studio_server(session, host="127.0.0.1", port=0, port_fallback=False)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _req(method: str, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    try:
        # 1. Page HTML loads cleanly, has scope banner, and ZERO light-on / motor control endpoints
        st, ctype, raw_html = _req("GET", "/optical-axis")
        assert st == 200 and "text/html" in ctype
        html = raw_html.decode("utf-8")
        assert "不是双目标定" in html
        assert "眼区安全认证" in html
        assert "/api/aa55/light" not in html
        assert "/api/aa55/manual" not in html

        # 2. Preset ①: screen_matte_paper -> synthetic replay -> COARSE_ONLY (cannot formally pass)
        st, _, raw = _req(
            "POST",
            "/api/optical-axis/sessions",
            {"preset_id": "screen_matte_paper", "pose_camera": "cam0", "spot_camera": "cam0", "error_threshold_mm": 5.0},
        )
        assert st == 200
        sid1 = json.loads(raw)["session"]["session_id"]
        st, _, raw_r1 = _req("POST", f"/api/optical-axis/sessions/{sid1}/synthetic-replay", {})
        assert st == 200
        r1 = json.loads(raw_r1)
        assert r1["solution"]["verdict"] == "COARSE_ONLY"
        assert len(r1["solution"]["fit_station_ids"]) == 3
        assert len(r1["solution"]["validation_station_ids"]) == 1

        # 3. Preset ②: formal_rigid_board -> synthetic replay -> NUMERIC_ONLY when threshold unset, PASS when set
        st, _, raw = _req(
            "POST",
            "/api/optical-axis/sessions",
            {"preset_id": "formal_rigid_board", "pose_camera": "cam0", "spot_camera": "cam0", "error_threshold_mm": None},
        )
        assert st == 200
        sid2 = json.loads(raw)["session"]["session_id"]
        st, _, raw_r2 = _req("POST", f"/api/optical-axis/sessions/{sid2}/synthetic-replay", {})
        assert st == 200
        r2 = json.loads(raw_r2)
        assert r2["solution"]["verdict"] == "NUMERIC_ONLY"
        assert r2["solution"]["validation_summary"]["max_total_err_mm"] < 0.8

        # Update threshold -> solve -> PASS
        st, _, _ = _req("POST", f"/api/optical-axis/sessions/{sid2}/config", {"error_threshold_mm": 1.5})
        assert st == 200
        st, _, raw_r2p = _req("POST", f"/api/optical-axis/sessions/{sid2}/solve", {})
        assert st == 200
        assert json.loads(raw_r2p)["solution"]["verdict"] == "PASS"

        # 4. Overlay PNG & Export JSON (must never auto-apply or touch stereo.json)
        st, ctype, png_b = _req("GET", f"/api/optical-axis/sessions/{sid2}/stations/val_600/overlay.png")
        assert st == 200 and "image/png" in ctype and png_b[:8] == b"\x89PNG\r\n\x1a\n"

        st, _, exp_raw = _req("GET", f"/api/optical-axis/sessions/{sid2}/export")
        assert st == 200
        exp = json.loads(exp_raw)
        assert exp["auto_apply_to_board"] is False
        assert calib_path.read_bytes() == calib_before
    finally:
        server.shutdown()
        server.server_close()
        session.close()


def test_auto_exposure_bracketing_recovers_overexposed_spot_and_restores_exposure() -> None:
    """Verify auto-exposure bracketing halves exposure until unsaturated, restores exposure, and solves 3D spot."""
    calib = _make_test_stereo_calib()
    cid = calibration_fingerprint(None, calib)
    cfg = get_target_preset("formal_rigid_board")

    # High-exposure OFF frame (exposure=1200)
    syn_off = render_synthetic_station_pair(
        board_cfg=cfg,
        calib=calib,
        pose_camera="cam0",
        spot_camera="cam0",
        board_center_cam0_mm=[15.0, -10.0, 400.0],
        true_axis_origin_cam0_mm=[15.0, -10.0, 0.0],
        true_axis_dir_cam0=[0.0, 0.0, 1.0],
        spot_peak_intensity=120.0,
        noise_seed=71,
    )
    off_img = syn_off["off_img"]
    off_meta = _meta(calib, "cam0", cid, 1)
    off_meta.exposure = 1200.0

    pose_qc = detect_charuco_and_pose(off_img, cfg, calib.cam0, QualityConfig())
    assert pose_qc["ok"]
    rz_proj, _ = cv2.projectPoints(
        np.asarray(pose_qc["receiver_zone_3d_cam_mm"], dtype=np.float64),
        np.zeros(3),
        np.zeros(3),
        calib.cam0.K,
        calib.cam0.dist_coeffs,
    )

    state = {"exp": 1200, "history": []}

    def _set_exp(new_exp: int) -> int:
        state["exp"] = int(new_exp)
        state["history"].append(int(new_exp))
        return state["exp"]

    def _grab():
        cur_exp = state["exp"]
        ratio = cur_exp / 1200.0
        # Simulate sensor linear response: at exp=1200 spot peak=480 (saturated!), at exp=300 peak=120 (clean!)
        syn_on = render_synthetic_station_pair(
            board_cfg=cfg,
            calib=calib,
            pose_camera="cam0",
            spot_camera="cam0",
            board_center_cam0_mm=[15.0, -10.0, 400.0],
            true_axis_origin_cam0_mm=[15.0, -10.0, 0.0],
            true_axis_dir_cam0=[0.0, 0.0, 1.0],
            spot_peak_intensity=480.0 * ratio,
            noise_seed=72,
        )
        # Scale board background proportionally to exposure too (just like a real camera!)
        on_scaled = np.clip(syn_on["off_img"].astype(np.float32) * ratio, 0.0, 255.0)
        spot_delta = np.clip(syn_on["on_img"].astype(np.float32) - syn_on["off_img"].astype(np.float32), 0.0, 255.0)
        on_img = np.clip(on_scaled + spot_delta, 0.0, 255.0).astype(np.uint8)
        m = _meta(calib, "cam0", cid, 2)
        m.exposure = float(cur_exp)
        return on_img, m

    br = select_auto_exposure_bracket(
        grab_fn=_grab,
        set_exposure_fn=_set_exp,
        receiver_poly_px=rz_proj.reshape(-1, 2),
        start_exposure=1200,
        min_exposure=16,
        max_steps=6,
    )
    assert br["ok"] is True
    assert br["final_exposure"] < 1200
    assert len(br["bracket_steps"]) >= 2
    assert br["bracket_steps"][0]["overexposed"] is True
    assert br["bracket_steps"][-1]["overexposed"] is False
    # Exposure MUST be restored back to start_exposure (1200) in finally!
    assert state["exp"] == 1200
    assert state["history"][-1] == 1200

    # Full station analysis pairing high-exp OFF (1200) + low-exp ON + high-exp ON for stability check
    st = analyze_station_pair(
        station_id="auto_exp_400",
        role="fit",
        off_img=off_img,
        on_img=br["on_img"],
        off_meta=off_meta,
        on_meta=br["on_meta"],
        pose_on_img=br["high_exp_on_img"],
        board_cfg=cfg,
        calib=calib,
        calib_id=cid,
    )
    assert st["ok"] is True, st["reasons"]
    err_3d = float(np.linalg.norm(np.array(st["spot_3d_cam0_mm"]) - np.array(syn_off["true_spot_cam0_mm"])))
    assert err_3d < 0.6
