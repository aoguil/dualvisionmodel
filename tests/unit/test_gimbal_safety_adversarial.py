"""Adversarial regression tests using synthetic observations and control ticks."""

import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualvision.gimbal_control import (
    FastFollowKalman3D,
    GimbalHandEyeCalibration,
    GimbalSafetySupervisor,
    ray_sphere_distance_mm,
)
from dualvision.gimbal_handeye import (
    calibrate_gimbal_handeye,
    load_gimbal_handeye,
    save_gimbal_handeye,
)


def _scan(mount, repeats=1):
    observations = []
    for _ in range(repeats):
        for depth in (300, 500, 700):
            for pan in np.deg2rad(np.linspace(-30, 30, 5)):
                for tilt in np.deg2rad(np.linspace(-24, 24, 5)):
                    origin, direction = mount.solve_beam_ray(pan, tilt)
                    observations.append((pan, tilt, origin + depth * direction))
    return observations


@pytest.fixture(scope="module")
def mount():
    return GimbalHandEyeCalibration(
        R_cam0_gimbal=Rotation.from_euler("yxz", [5, -3, 2], degrees=True).as_matrix(),
        t_cam0_gimbal_mm=np.array([28.0, -18.0, 15.0]),
    )


@pytest.fixture(scope="module")
def exact_fit(mount):
    return calibrate_gimbal_handeye(_scan(mount))


def test_exact_recovery(mount, exact_fit):
    assert exact_fit.passed
    assert exact_fit.num_obs == 75
    assert exact_fit.ray_miss_rmse_mm < 0.01
    assert exact_fit.loo_rmse_mm < 0.01
    assert exact_fit.angular_rmse_deg < 0.001
    np.testing.assert_allclose(exact_fit.calibration.t_cam0_gimbal_mm, mount.t_cam0_gimbal_mm, atol=0.01)
    np.testing.assert_allclose(exact_fit.calibration.R_cam0_gimbal, mount.R_cam0_gimbal, atol=1e-5)
    assert np.linalg.det(exact_fit.calibration.R_cam0_gimbal) == pytest.approx(1)


def test_refine_observable_tilt_and_absorb_pan(mount):
    shifted = GimbalHandEyeCalibration(
        mount.R_cam0_gimbal, mount.t_cam0_gimbal_mm,
        pan_offset_rad=0.025, tilt_offset_rad=-0.04,
    )
    result = calibrate_gimbal_handeye(_scan(shifted))
    assert result.calibration.tilt_offset_rad == pytest.approx(-0.04, abs=1e-6)
    assert result.calibration.pan_offset_rad == 0.0
    assert result.ray_miss_max_mm < 0.01


def test_fixed_offsets(mount):
    result = calibrate_gimbal_handeye(_scan(mount), refine_offsets=False)
    assert result.calibration.pan_offset_rad == result.calibration.tilt_offset_rad == 0.0
    assert result.passed


def test_robust_noisy_recovery(mount):
    rng = np.random.default_rng(251)
    # Enough independent reads for the full-sample RMSE to retain the
    # transverse outlier and still meet the acceptance threshold.
    noisy = [
        (pan, tilt, point + rng.normal(0, 0.5, 3))
        for pan, tilt, point in _scan(mount, repeats=6)
    ]
    pan, tilt, point = noisy[87]
    _, ray = mount.solve_beam_ray(pan, tilt)
    transverse = np.cross(ray, [0, 1, 0])
    noisy[87] = pan, tilt, point + 25 * transverse / np.linalg.norm(transverse)
    result = calibrate_gimbal_handeye(noisy)
    assert result.passed
    assert result.ray_miss_rmse_mm < 1.5
    assert result.loo_rmse_mm < 2.0
    assert result.ray_miss_p95_mm < 1.5
    assert result.ray_miss_max_mm > 24
    np.testing.assert_allclose(result.calibration.t_cam0_gimbal_mm, mount.t_cam0_gimbal_mm, atol=0.2)
    np.testing.assert_allclose(result.calibration.R_cam0_gimbal, mount.R_cam0_gimbal, atol=5e-4)


def test_outlier_counts_in_acceptance_on_single_scan(mount):
    observations = _scan(mount)
    pan, tilt, point = observations[37]
    _, ray = mount.solve_beam_ray(pan, tilt)
    transverse = np.cross(ray, [0, 1, 0])
    observations[37] = pan, tilt, point + 25 * transverse / np.linalg.norm(transverse)
    result = calibrate_gimbal_handeye(observations)
    assert result.ray_miss_p95_mm < 0.1
    assert result.ray_miss_rmse_mm > 1.5
    assert result.loo_rmse_mm > 2.0
    assert not result.passed


def test_tilt_refinement_falls_back_when_pan_is_fixed(mount):
    observations = [(pan, tilt, point) for pan, tilt, point in _scan(mount) if pan == 0]
    result = calibrate_gimbal_handeye(observations)
    assert result.calibration.tilt_offset_rad == 0
    assert result.passed


def test_small_scan_cannot_pass_count_gate(mount):
    data = _scan(mount)
    result = calibrate_gimbal_handeye([data[i] for i in (0, 4, 20, 24, 50, 54, 70, 74)])
    assert result.ray_miss_rmse_mm < 0.01
    assert not result.passed


@pytest.mark.parametrize("count", [0, 5, 10])
def test_short_or_degenerate_scan(count):
    with pytest.raises(ValueError):
        calibrate_gimbal_handeye([(0, 0, [0, 0, 300])] * count)


def test_json_ray_round_trip(tmp_path, exact_fit):
    path = tmp_path / "handeye.json"
    save_gimbal_handeye(exact_fit, path)
    loaded = load_gimbal_handeye(path)
    for pan, tilt in [(0, 0), (0.23, -0.43), (-0.61, 0.49)]:
        actual = loaded.solve_beam_ray(pan, tilt)
        expected = exact_fit.calibration.solve_beam_ray(pan, tilt)
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-6, rtol=0)
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-9, rtol=0)


@pytest.mark.parametrize(("field", "value"), [
    ("R_cam0_gimbal", [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ("R_cam0_gimbal", [[1, 0, 0], [1, 1, 0], [0, 0, 1]]),
    ("t_cam0_gimbal_mm", [0, float("nan"), 0]),
    ("pan_limits_rad", [1, -1]),
    ("tilt_offset_rad", "0"),
])
def test_json_rejects_invalid_geometry(tmp_path, exact_fit, field, value):
    path = tmp_path / "handeye.json"
    save_gimbal_handeye(exact_fit, path)
    payload = json.loads(path.read_text())
    payload["calibration"][field] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_gimbal_handeye(path)


@pytest.mark.parametrize(("field", "value"), [
    ("schema_version", 2),
    ("loo_rmse_mm", float("inf")),
    ("passed", 1),
])
def test_json_rejects_invalid_result_metadata(tmp_path, exact_fit, field, value):
    path = tmp_path / "handeye.json"
    save_gimbal_handeye(exact_fit, path)
    payload = json.loads(path.read_text())
    payload[field] = value
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_gimbal_handeye(path)


def _state(seq, point=(0, 0, 500), *, tracking="LOCKED", epoch=1, **safety):
    return {
        "seq": seq,
        "tracking_state": tracking,
        "filter_reset_epoch": epoch,
        "target": {"valid": True, "center_cam0_mm": point},
        "safety": {
            "cutoff_laser": False,
            "left_eye_center_cam0_mm": [-150, -350, 500],
            "right_eye_center_cam0_mm": [150, -350, 500],
            "eye_safe_radius_mm": 25,
            **safety,
        },
    }


def _tick(ctrl, state, dt=0.01):
    return ctrl.step(state, now_s=state["seq"] * dt, dt_s=dt, operator_enable=True)


@pytest.mark.parametrize("tracking", ["TRANSIENT_HOLD", "OCCLUDED_SAFE_STOP"])
def test_full_speed_occlusion_stops_both_axes_on_frame_one(tracking):
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    for i in range(1, 11):
        before = _tick(ctrl, _state(i, (275 + i * 2, -275 - i * 2, 500)))
    assert before.laser_enable
    assert before.pan_vel_rad_s == pytest.approx(math.radians(180))
    assert before.tilt_vel_rad_s == pytest.approx(math.radians(180))
    for i in range(11, 31):
        command = _tick(ctrl, _state(i, (-350, 350, 500), tracking=tracking))
        assert command.laser_enable is False and command.hold
        assert command.pan_vel_rad_s == command.tilt_vel_rad_s == 0
        assert command.pan_rad == before.pan_rad
        assert command.tilt_rad == before.tilt_rad


@pytest.mark.parametrize("tracking", ["TRANSIENT_HOLD", "OCCLUDED_SAFE_STOP"])
def test_new_epoch_discards_old_motion_on_first_reacquired_frame(tracking):
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    for i in range(1, 12):
        _tick(ctrl, _state(i, (i * 4, 0, 500)))
    assert np.linalg.norm(ctrl.kalman.velocity_mm_s) > 0
    _tick(ctrl, _state(12, tracking=tracking))
    reacquired = (-250, 65, 500)
    _tick(ctrl, _state(13, reacquired, epoch=2))
    np.testing.assert_array_equal(ctrl.kalman.velocity_mm_s, np.zeros(3))
    np.testing.assert_array_equal(ctrl.kalman.predict(0.05), reacquired)


@pytest.mark.parametrize("eye", ["left", "right"])
@pytest.mark.parametrize("slope", [-0.8, 0.6, 1.0])
@pytest.mark.parametrize("margin", [-0.5, 5.0])
def test_diagonal_swept_sphere_grazing(eye, slope, margin):
    hand_eye = GimbalHandEyeCalibration()
    ctrl = GimbalSafetySupervisor(hand_eye, hardware_interlock_ok=True)
    radius = 25.0
    center = np.array([0.24 if eye == "right" else -0.24, 0.07])
    half_step = np.array([0.08, 0.08 * slope])
    start, end = center - half_step, center + half_step
    ctrl.pan_rad, ctrl.tilt_rad = start
    ctrl.pan_vel, ctrl.tilt_vel = (end - start) / 0.1
    _, mid_ray = hand_eye.solve_beam_ray(*center)
    _, ahead = hand_eye.solve_beam_ray(*(center + 1e-5 * half_step))
    normal = np.cross(mid_ray, ahead)
    sphere = 650 * mid_ray + (radius + margin) * normal / np.linalg.norm(normal)
    for pose in (start, end):
        assert ray_sphere_distance_mm(*hand_eye.solve_beam_ray(*pose), sphere) > radius
    _, end_ray = hand_eye.solve_beam_ray(*end)
    result = _tick(
        ctrl, _state(1, 650 * end_ray, **{f"{eye}_eye_center_cam0_mm": sphere.tolist()}), dt=0.1
    )
    np.testing.assert_allclose((result.pan_rad, result.tilt_rad), end, atol=1e-12)
    assert (result.min_eye_clearance_mm <= 0) == (margin < 0)
    assert ("SLEW_EYE_BLANKING" in result.blank_reasons) == (margin < 0)
    assert result.laser_enable is (margin > 0)


def test_hardware_interlock_alone_blocks_clear_locked_frame():
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    assert _tick(ctrl, _state(1)).laser_enable
    ctrl.hardware_interlock_ok = False
    command = _tick(ctrl, _state(2))
    assert command.min_eye_clearance_mm > 300
    assert command.blank_reasons == ("HARDWARE_INTERLOCK_UNVERIFIED",)
    assert command.laser_enable is False


def test_seventy_degree_target_clamps_and_stays_blanked():
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    _, ray = ctrl.hand_eye.solve_beam_ray(math.radians(70), 0)
    for i in range(1, 100):
        command = _tick(ctrl, _state(i, 500 * ray))
        assert "GIMBAL_LIMIT_CLAMPED" in command.blank_reasons
        assert command.laser_enable is False
    assert command.pan_rad == pytest.approx(math.radians(45))


@pytest.mark.parametrize("eye", ["left", "right"])
@pytest.mark.parametrize("bad", [None, [0, float("nan"), 500], [0, 0, float("inf")]])
def test_missing_or_nonfinite_eye_alone_disables_laser(eye, bad):
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    result = _tick(ctrl, _state(1, **{f"{eye}_eye_center_cam0_mm": bad}))
    assert result.laser_enable is False
    assert result.blank_reasons == ("EYE_SPHERES_UNAVAILABLE",)


def test_kalman_rejects_nan_measurement_without_corrupting_state():
    filt = FastFollowKalman3D()
    filt.update([10, 0, 500], 1)
    with pytest.raises(ValueError, match="Non-finite"):
        filt.update([float("nan"), 0, 500], 1.01)
    np.testing.assert_array_equal(filt.predict(0.05), [10, 0, 500])
    assert filt.last_ts == 1


def test_kalman_clamps_speed_and_lookahead():
    filt = FastFollowKalman3D(max_speed_mm_s=350, max_lookahead_s=0.025)
    filt.update([0, 0, 500], 1)
    filt.update([1000, -1000, 4000], 1.05)
    assert np.linalg.norm(filt.velocity_mm_s) == pytest.approx(350)
    np.testing.assert_array_equal(filt.predict(100), filt.predict(0.025))
    np.testing.assert_array_equal(filt.predict(-0.1), filt.predict(0))


@pytest.mark.parametrize("timestamp", [1.1, 0.9, 1.351])
def test_kalman_cold_resets_on_duplicate_reordered_or_stale_timestamp(timestamp):
    filt = FastFollowKalman3D()
    filt.update([0, 0, 500], 1)
    filt.update([50, 0, 500], 1.1)
    assert np.linalg.norm(filt.velocity_mm_s) > 0
    np.testing.assert_array_equal(filt.update([-100, 0, 500], timestamp), [-100, 0, 500])
    np.testing.assert_array_equal(filt.velocity_mm_s, np.zeros(3))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="NaN timestamp propagates into Kalman state")
def test_kalman_rejects_nan_timestamp_without_corrupting_state():
    filt = FastFollowKalman3D()
    filt.update([0, 0, 500], 1)
    try:
        filt.update([100, 0, 500], float("nan"))
    except ValueError:
        pass
    np.testing.assert_array_equal(filt.predict(0.05), [0, 0, 500])
    assert filt.last_ts == 1


def _rapid_reversal(hz):
    ctrl = GimbalSafetySupervisor(GimbalHandEyeCalibration(), hardware_interlock_ok=True)
    dt = 1 / hz
    for i in range(1, 3 * hz + 1):
        elapsed = (i - 1) * dt
        displacement = 400 * (elapsed if elapsed <= 1 else 2 - elapsed)
        point = (0.8 * displacement, -0.6 * displacement, 150)
        yield _tick(ctrl, _state(i, point), dt=dt)


@pytest.mark.parametrize("hz", [60, 200])
def test_rapid_reversal_respects_velocity_bound(hz):
    for command in _rapid_reversal(hz):
        assert max(abs(command.pan_vel_rad_s), abs(command.tilt_vel_rad_s)) <= math.radians(180) + 1e-12


@pytest.mark.parametrize("hz", [
    60,
    pytest.param(200, marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="Integrated slew overshoots mechanical limits"
    )),
])
def test_rapid_reversal_stays_within_mechanical_limits(hz):
    positions = np.array([(c.pan_rad, c.tilt_rad) for c in _rapid_reversal(hz)])
    assert max(positions[:, 0]) > math.radians(44)
    assert positions[-1, 0] < math.radians(-44)
    assert (np.max(np.abs(positions), axis=0) <= np.deg2rad([45, 35]) + 1e-12).all()


@pytest.mark.parametrize("hz", [60, 200])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Slew snap bypasses the acceleration bound")
def test_rapid_reversal_respects_acceleration_bound(hz):
    velocities = [(0, 0)] + [(c.pan_vel_rad_s, c.tilt_vel_rad_s) for c in _rapid_reversal(hz)]
    acceleration = hz * np.diff(velocities, axis=0)
    assert np.max(np.abs(acceleration)) <= math.radians(1800) + 1e-9


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Discrete eye sweep misses between-sample grazing")
def test_swept_eye_grazing_between_default_samples_blanks():
    calibration = GimbalHandEyeCalibration()
    ctrl = GimbalSafetySupervisor(calibration, hardware_interlock_ok=True)
    start = np.array([-0.08, -0.08])
    end = -start
    ctrl.pan_rad, ctrl.tilt_rad = start
    ctrl.pan_vel, ctrl.tilt_vel = (end - start) / 0.1
    pose = start + (end - start) * (4.5 / 8)
    _, crossing = calibration.solve_beam_ray(*pose)
    _, nearby = calibration.solve_beam_ray(*(pose + 1e-6))
    normal = np.cross(crossing, nearby)
    eye = 650 * crossing + 24.5 * normal / np.linalg.norm(normal)
    assert ray_sphere_distance_mm(*calibration.solve_beam_ray(*pose), eye) < 25
    _, goal = calibration.solve_beam_ray(*end)
    result = _tick(ctrl, _state(1, 650 * goal, left_eye_center_cam0_mm=eye.tolist()), dt=0.1)
    np.testing.assert_allclose((result.pan_rad, result.tilt_rad), end, atol=1e-12)
    assert result.laser_enable is False
    assert "SLEW_EYE_BLANKING" in result.blank_reasons
