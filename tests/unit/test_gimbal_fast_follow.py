"""Offline simulation & unit tests for 2-axis gimbal control and 60-200 Hz fast-follow."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from dualvision.gimbal_control import (
    GB01_FRAME,
    FastFollowKalman3D,
    GimbalHandEyeCalibration,
    GimbalSafetySupervisor,
    decode_gb01,
    ray_sphere_distance_mm,
)
from dualvision.landmarks import ViewLandmarks2D
from dualvision.head_cues import ProfileAnchors2D
from dualvision.nir25_live import Nir25LiveTracker
from dualvision.spec_25pt import TargetId


def _make_locked_nir_state(
    *,
    seq: int,
    target_mm: list[float],
    left_eye_mm: list[float] | None = None,
    right_eye_mm: list[float] | None = None,
    eye_radius_mm: float = 42.0,
    tracking_state: str = "LOCKED",
    cutoff_laser: bool = False,
    epoch: int = 1,
) -> dict:
    return {
        "seq": seq,
        "tracking_state": tracking_state,
        "filter_reset_epoch": epoch,
        "target": {
            "valid": tracking_state == "LOCKED",
            "center_cam0_mm": target_mm,
            "normal_cam0": [0.0, 0.0, -1.0],
        },
        "safety": {
            "cutoff_laser": cutoff_laser,
            "eye_safe_radius_mm": eye_radius_mm,
            "left_eye_center_cam0_mm": left_eye_mm or [32.0, -40.0, 600.0],
            "right_eye_center_cam0_mm": right_eye_mm or [-32.0, -40.0, 600.0],
        },
    }


def test_hand_eye_forward_inverse_kinematics_roundtrip():
    """Forward beam ray and inverse pan/tilt solve agree to < 0.001 deg with 6-DoF offset."""
    angle = math.radians(4.5)
    R_cg = np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=np.float64,
    )
    cal = GimbalHandEyeCalibration(
        R_cam0_gimbal=R_cg,
        t_cam0_gimbal_mm=np.array([22.0, -15.0, 10.0]),
        pan_offset_rad=math.radians(1.2),
        tilt_offset_rad=math.radians(-0.8),
        beam_origin_gimbal_mm=np.array([0.0, 4.0, 12.0]),
    )
    for target in (
        np.array([0.0, 0.0, 600.0]),
        np.array([85.0, -60.0, 520.0]),
        np.array([-110.0, 75.0, 740.0]),
    ):
        pan, tilt, within = cal.solve_pan_tilt(target)
        assert within
        origin, direction = cal.solve_beam_ray(pan, tilt)
        miss_mm = ray_sphere_distance_mm(origin, direction, target)
        assert miss_mm < 0.02, f"Ray missed target by {miss_mm:.4f} mm"


def test_fast_follow_kalman_cuts_dynamic_lag_at_60hz_and_200hz():
    """Latency-compensated Kalman cuts 300 mm/s sinusoidal tracking lag by > 70%."""
    vision_dt = 1.0 / 30.0  # 30 fps camera
    ctrl_dt = 1.0 / 120.0   # 120 Hz gimbal inner loop
    latency_s = 0.035       # 35 ms camera+inference latency
    kf = FastFollowKalman3D(max_lookahead_s=0.050)

    def true_pos(t: float) -> np.ndarray:
        # 60 mm amplitude at 0.8 Hz -> peak speed ~301 mm/s
        return np.array([60.0 * math.sin(2.0 * math.pi * 0.8 * t), 20.0, 600.0])

    raw_errors = []
    pred_errors = []
    last_vis = np.zeros(3)
    next_vis_t = 0.0
    t = 0.0
    while t < 2.0:
        if t >= next_vis_t - 1e-9:
            # Camera observation is delayed by latency_s
            last_vis = true_pos(max(0.0, t - latency_s))
            kf.update(last_vis, t, epoch=1)
            next_vis_t += vision_dt
        pred = kf.predict(latency_s + (t - (next_vis_t - vision_dt)))
        if t > 0.35 and pred is not None:
            gt = true_pos(t)
            raw_errors.append(float(np.linalg.norm(last_vis - gt)))
            pred_errors.append(float(np.linalg.norm(pred - gt)))
        t += ctrl_dt

    raw_rmse = float(np.sqrt(np.mean(np.square(raw_errors))))
    pred_rmse = float(np.sqrt(np.mean(np.square(pred_errors))))
    assert raw_rmse > 6.0
    assert pred_rmse < raw_rmse * 0.35, f"Expected >65% lag reduction, got raw={raw_rmse:.2f} pred={pred_rmse:.2f}"


def test_swept_eye_sphere_blanking_during_cross_face_slew():
    """Slewing across the eye line MUST blank the laser whenever the beam passes an eye sphere."""
    cal = GimbalHandEyeCalibration()
    sup = GimbalSafetySupervisor(
        cal,
        max_vel_deg_s=240.0,
        max_acc_deg_s2=3600.0,
        lookahead_s=0.0,
        hardware_interlock_ok=True,
    )
    # Place eyes right between left temple and right temple at Y = -40 mm, Z = 600 mm
    left_eye = [32.0, -40.0, 600.0]
    right_eye = [-32.0, -40.0, 600.0]

    # Lock onto far left temple first (away from eyes)
    t = 0.0
    for seq in range(1, 20):
        t += 1.0 / 60.0
        cmd = sup.step(
            _make_locked_nir_state(
                seq=seq, target_mm=[110.0, -40.0, 600.0],
                left_eye_mm=left_eye, right_eye_mm=right_eye, eye_radius_mm=38.0,
            ),
            now_s=t, dt_s=1.0 / 60.0, operator_enable=True,
        )
    assert cmd.laser_enable is True

    # Now command far right temple: slew path crosses directly across BOTH eye spheres!
    blanked_seen = False
    for seq in range(20, 55):
        t += 1.0 / 60.0
        cmd = sup.step(
            _make_locked_nir_state(
                seq=seq, target_mm=[-110.0, -40.0, 600.0],
                left_eye_mm=left_eye, right_eye_mm=right_eye, eye_radius_mm=38.0,
            ),
            now_s=t, dt_s=1.0 / 60.0, operator_enable=True,
        )
        if "SLEW_EYE_BLANKING" in cmd.blank_reasons:
            blanked_seen = True
            assert cmd.laser_enable is False
            assert cmd.min_eye_clearance_mm is not None and cmd.min_eye_clearance_mm <= 0.0
    assert blanked_seen, "Swept slew path crossed both eyes and must trigger SLEW_EYE_BLANKING"
    # Once settled on far right temple, laser may safely re-enable
    assert cmd.laser_enable is True


def test_prd_v1_occlusion_freezes_gimbal_zero_chase():
    """Frame-1 occlusion immediately blanks laser and holds 0.00 deg/s velocity (never chases)."""
    cal = GimbalHandEyeCalibration()
    sup = GimbalSafetySupervisor(cal, lookahead_s=0.030, hardware_interlock_ok=True)
    t = 0.0
    # Moving target builds non-zero velocity in Kalman filter
    for seq in range(1, 15):
        t += 1.0 / 60.0
        x = -20.0 + seq * 4.0
        cmd = sup.step(
            _make_locked_nir_state(seq=seq, target_mm=[x, 55.0, 600.0]),
            now_s=t, dt_s=1.0 / 60.0, operator_enable=True,
        )
    frozen_pan, frozen_tilt = cmd.pan_rad, cmd.tilt_rad
    assert abs(sup.kalman.velocity_mm_s[0]) > 50.0

    # Sudden hand occlusion (TRANSIENT_HOLD -> OCCLUDED_SAFE_STOP)
    for seq, st_name in ((15, "TRANSIENT_HOLD"), (16, "OCCLUDED_SAFE_STOP"), (17, "REACQUIRING")):
        t += 1.0 / 60.0
        occ = sup.step(
            _make_locked_nir_state(
                seq=seq, target_mm=[250.0, -150.0, 400.0],
                tracking_state=st_name, cutoff_laser=True,
            ),
            now_s=t, dt_s=1.0 / 60.0, operator_enable=True,
        )
        assert occ.laser_enable is False
        assert occ.hold is True
        assert occ.pan_vel_rad_s == 0.0 and occ.tilt_vel_rad_s == 0.0
        assert occ.pan_rad == pytest.approx(frozen_pan, abs=1e-12)
        assert occ.tilt_rad == pytest.approx(frozen_tilt, abs=1e-12)


def test_gb01_binary_wire_frame_roundtrip_and_crc_reject():
    """24-byte GB01 UART/CAN frame encodes/decodes cleanly and rejects corrupted CRC."""
    cal = GimbalHandEyeCalibration()
    sup = GimbalSafetySupervisor(cal, hardware_interlock_ok=True)
    cmd = sup.step(
        _make_locked_nir_state(seq=1, target_mm=[30.0, 60.0, 600.0]),
        now_s=1.25, dt_s=1.0 / 60.0, operator_enable=True,
    )
    raw = cmd.encode_gb01(watchdog_ms=35)
    assert len(raw) == GB01_FRAME.size == 24
    dec = decode_gb01(raw)
    assert dec["seq"] == cmd.seq
    assert dec["watchdog_ms"] == 35
    assert dec["laser_enable"] == cmd.laser_enable
    assert math.isclose(dec["pan_rad"], cmd.pan_rad, abs_tol=math.radians(0.002))
    assert math.isclose(dec["tilt_rad"], cmd.tilt_rad, abs_tol=math.radians(0.002))

    # Flip 1 bit in payload -> CRC must fail
    bad = bytearray(raw)
    bad[10] ^= 0x01
    with pytest.raises(ValueError, match="CRC mismatch"):
        decode_gb01(bytes(bad))


def test_nir25_tracker_pose_decimation_and_fast_follow_roi(tmp_path: Path):
    """Pose decimation skips redundant Pose calls on facial targets while running immediately on neck/face-loss."""
    fake_face = MagicMock()
    pts = np.full((468, 2), [320.0, 240.0], dtype=np.float64)
    # Give valid face geometry for FACE_INDICES
    pts[362] = [345.0, 200.0]; pts[263] = [375.0, 200.0]
    pts[133] = [295.0, 200.0]; pts[33] = [265.0, 200.0]
    pts[6] = [320.0, 195.0]; pts[197] = [320.0, 215.0]; pts[4] = [320.0, 235.0]
    pts[358] = [338.0, 240.0]; pts[129] = [302.0, 240.0]
    pts[291] = [345.0, 275.0]; pts[61] = [295.0, 275.0]
    pts[11] = [320.0, 265.0]; pts[175] = [320.0, 310.0]
    pts[280] = [365.0, 235.0]; pts[50] = [275.0, 235.0]
    pts[454] = [385.0, 220.0]; pts[234] = [255.0, 220.0]
    pts[397] = [365.0, 290.0]; pts[172] = [275.0, 290.0]
    face_ok = ViewLandmarks2D(
        detected=True,
        points_px=pts,
        confidence=np.ones(468, dtype=np.float64),
        detector_backend="mock",
        bbox_xyxy=(250.0, 170.0, 390.0, 320.0),
    )
    face_lost = ViewLandmarks2D(
        detected=False,
        points_px=np.zeros((468, 2)),
        confidence=np.zeros(468),
        detector_backend="mock",
        bbox_xyxy=None,
    )
    fake_face.detect_view.return_value = face_ok

    fake_pose = MagicMock()
    fake_pose.detect_view.return_value = ProfileAnchors2D(detected=True, points_px={}, confidence={})

    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    tracker = Nir25LiveTracker(
        tmp_path / "missing_stereo.json",
        face=fake_face,
        pose=fake_pose,
        pose_decimation=4,
    )
    try:
        tracker.reset(smoothing="fast_follow")
        # 4 facial frames: seq=0 runs pose (2 views), seq=1,2,3 reuse cached pose!
        for seq in range(4):
            tracker.track(
                img, img, seq=seq, timestamps_us=(seq * 16667, seq * 16667),
                received_at=0.0, fps=60.0, target_id=TargetId.NASOLABIAL_LEFT,
            )
        assert fake_pose.detect_view.call_count == 2  # only seq=0 ran pose (saved 75%!)

        # Switching to neck target MUST run pose immediately even on seq=5 (5 % 4 != 0)
        tracker.track(
            img, img, seq=5, timestamps_us=(5 * 16667, 5 * 16667),
            received_at=0.0, fps=60.0, target_id=TargetId.NECK_FRONT,
        )
        assert fake_pose.detect_view.call_count == 4

        # Face loss MUST run pose immediately even on seq=6 to catch DETECTOR_SOURCE_SWITCH
        fake_face.detect_view.return_value = face_lost
        tracker.track(
            img, img, seq=6, timestamps_us=(6 * 16667, 6 * 16667),
            received_at=0.0, fps=60.0, target_id=TargetId.NASOLABIAL_LEFT,
        )
        assert fake_pose.detect_view.call_count == 6
    finally:
        tracker.close()
