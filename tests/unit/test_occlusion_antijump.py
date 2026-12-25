from dataclasses import replace
import time

import cv2
import numpy as np
import pytest

from dualvision.head_cues import ProfileAnchors2D
from dualvision.landmarks import ViewLandmarks2D
from dualvision.nir25_live import FACE_INDICES, Nir25LiveTracker, nominal_calibration
from dualvision.personal_skull import (
    DEFAULT_SKULL_TEMPLATE, StereoSkullObservation, clear_active_personal_skull,
    enroll_personal_skull, enroll_personal_skull_stereo_ba, list_personal_skulls,
    load_active_personal_skull,
)
from dualvision.spec_25pt import TargetId
from test_nir25_live_studio import _scene, cli


@pytest.fixture
def live(tmp_path, cli):
    images, face, pose, skull = _scene(nominal_calibration())
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose)
    seq = 0

    def frame(target_id=TargetId.NASOLABIAL_LEFT, interval_us=67_000):
        nonlocal seq, timestamp
        seq += 1
        timestamp += interval_us
        return tracker.track(*images, seq=seq, timestamps_us=(timestamp, timestamp + 700),
                             received_at=time.monotonic(), fps=15, target_id=target_id)

    timestamp = 1_000_000
    try:
        yield tracker, frame, face, pose, skull
    finally:
        tracker.close()


def _lock(frame, target_id=TargetId.NASOLABIAL_LEFT):
    for count in range(1, 6):
        state = frame(target_id)
        assert state["reacquire_progress"]["clean_frames"] == count
    assert state["tracking_state"] == "LOCKED"
    return state


def _assert_safe(state):
    assert state["target"]["valid"] is False
    assert state["safety"]["cutoff_laser"] is True
    assert state["cam0_overlay"]["target"] is state["cam1_overlay"]["target"] is None
    assert state["cam0_overlay"]["eye_spheres"] == state["cam1_overlay"]["eye_spheres"] == []


def test_hand_occlusion_and_recovery(live):
    tracker, frame, face, pose, _ = live
    locked = _lock(frame)
    saved_faces = face.views[:]
    face.views[:] = [ViewLandmarks2D.missing("fixture")] * 2
    finger = {"left_eye_inner": (30, 20), "right_eye_inner": (32, 20), "nose_tip": (31, 22)}
    pose.views[:] = [ProfileAnchors2D(finger, dict.fromkeys(finger, 1.), True)] * 2
    state = frame()
    _assert_safe(state)
    assert state["tracking_state"] == "OCCLUDED_SAFE_STOP"
    assert state["occlusion_reason"] == "DETECTOR_SOURCE_SWITCH"
    assert state["cam0_occluded"] and state["cam1_occluded"]
    assert tracker.snapshot_3d_skull_observation() is None
    for key in ("cam0_overlay", "cam1_overlay"):
        assert state[key]["render_mode"] == "BLANK"
        assert state[key]["points"] == []
    face.views[:] = saved_faces
    for count in range(1, 6):
        state = frame()
        assert state["filter_reset_epoch"] == locked["filter_reset_epoch"] + 1
        assert state["reacquire_progress"] == {"clean_frames": count, "required_frames": 5}
        if count < 5:
            assert state["tracking_state"] == "REACQUIRING"
            _assert_safe(state)
    assert state["tracking_state"] == "LOCKED"
    xyz, mask = tracker.snapshot_3d_skull_observation()
    assert xyz.shape == (19, 3)
    assert mask.sum() == 15


@pytest.mark.parametrize("scale,offset", [(.7, 0), (1., 50)])
def test_raw_2d_jump_does_not_mutate_filters(live, scale, offset):
    tracker, frame, face, _, _ = live
    locked = _lock(frame)
    rois, speed = tracker.rois[:], tracker.speed
    filters = (*tracker.observation_filters[0], *tracker.observation_filters[1],
               *tracker.overlay_filters[0], *tracker.overlay_filters[1], *tracker.spatial_filters)
    timestamps = [flt.timestamp for flt in filters]
    baselines = [ratio.copy() for ratio in tracker.ratio_baselines]
    for i, view in enumerate(face.views):
        center = view.points_px[FACE_INDICES[4]]
        face.views[i] = replace(view, points_px=center + scale * (view.points_px - center) + [offset, 0])
    state = frame()
    _assert_safe(state)
    assert state["occlusion_reason"] == "TRACKING_JUMP_REJECTED"
    assert state["tracking_state"] == ("OCCLUDED_SAFE_STOP" if scale < 1 else "TRANSIENT_HOLD")
    if offset:
        assert state["cam0_overlay"]["render_mode"] == "GHOST_HOLD"
        assert state["cam0_overlay"]["points"] == locked["cam0_overlay"]["points"]
        assert frame(interval_us=131_000)["tracking_state"] == "OCCLUDED_SAFE_STOP"
    assert [flt.timestamp for flt in filters] == timestamps
    assert tracker.rois == rois and tracker.speed == speed
    np.testing.assert_equal(tracker.ratio_baselines, baselines)


def test_waiting_state_never_deadlocks_after_scale_shift(live):
    tracker, frame, face, _, _ = live
    _lock(frame)
    # Simulate entering WAITING with stale close-up previous_metrics, then sitting back (0.65x scale)
    tracker.tracking_state = "WAITING"
    for i, view in enumerate(face.views):
        center = view.points_px[FACE_INDICES[4]]
        face.views[i] = replace(view, points_px=center + 0.65 * (view.points_px - center))
    state = frame()
    assert state["cam0_face_ok"] and state["cam1_face_ok"]
    assert state["cam0_overlay"]["render_mode"] == "LIVE"
    assert state["cam1_overlay"]["render_mode"] == "LIVE"
    assert sum(p is not None for p in state["cam0_overlay"]["points"]) >= 15
    assert sum(p is not None for p in state["cam1_overlay"]["points"]) >= 15


def test_small_global_rmse_does_not_hide_target_residuals(live):
    _, frame, face, _, _ = live
    _lock(frame)
    for view, offset in zip(face.views, (2.5, 1.5)):
        # Resized detector images are 1/4 of native resolution.
        view.points_px[[FACE_INDICES[i] for i in (7, 9, 13)], 0] += [offset, -offset, offset]
    state = frame()
    assert state["safety"]["reproj_rmse_px"] < 4.
    assert state["occlusion_reason"] == "TRACKING_JUMP_REJECTED"
    assert state["tracking_state"] == "TRANSIENT_HOLD"
    _assert_safe(state)


def test_single_camera_occlusion_preserves_only_healthy_reference(live):
    _, frame, face, _, _ = live
    _lock(frame)
    face.views[1] = ViewLandmarks2D.missing("fixture")
    state = frame()
    _assert_safe(state)
    assert state["tracking_state"] == "OCCLUDED_SAFE_STOP"
    assert state["cam0_overlay"]["render_mode"] == "LIVE"
    assert any(state["cam0_overlay"]["points"])
    assert state["cam1_overlay"]["render_mode"] == "BLANK"
    assert state["cam1_overlay"]["points"] == []


def test_genuine_steep_profile_never_publishes_target_or_eyes(live):
    tracker, frame, face, pose, _ = live
    _lock(frame)
    for yaw in range(2, 62, 2):
        _, scene_face, scene_pose, _ = _scene(tracker.calibration, yaw)
        face.views[:], pose.views[:] = scene_face.views, scene_pose.views
        state = frame()
    assert state["occlusion_reason"] == "STEEP_PROFILE_TURN"
    _assert_safe(state)
    face.views[:] = [ViewLandmarks2D.missing("fixture")] * 2
    state = frame()
    assert state["occlusion_reason"] == "STEEP_PROFILE_TURN"
    _assert_safe(state)
    state = frame(interval_us=150_000)
    assert state["occlusion_reason"] == "OCCLUSION_DETECTED"


@pytest.mark.parametrize("target", [TargetId.NECK_FRONT, TargetId.NECK_LEFT, TargetId.NECK_RIGHT])
def test_cropped_shoulder_remains_stereo_consistent(live, target):
    tracker, frame, _, pose, skull = live
    pose.views[1].points_px["shoulder_left"] = (200, 269)
    state = _lock(frame, target)
    assert state["target"]["valid"]
    for idx in range(19, 25):
        solved = state["points_mm"][idx]
        xyz = solved["xyz_cam0_mm"]
        assert solved["source"] == "TRIANGULATED"
        assert abs(xyz[2] - skull[12, 2]) < 60.
        for view in range(2):
            overlay = state[f"cam{view}_overlay"]["points"][idx]
            np.testing.assert_allclose([overlay["u"], overlay["v"]], tracker._project(view, xyz)[0],
                                       atol=1e-7)


def test_missing_shoulders_leave_lower_neck_unobserved(live):
    _, frame, _, pose, _ = live
    for view in pose.views:
        del view.points_px["shoulder_left"]
        del view.points_px["shoulder_right"]
    state = _lock(frame, TargetId.NECK_FRONT)
    assert not state["target"]["valid"]
    assert all(state["points_mm"][i] is None for i in (19, 20, 23, 24))
    assert all(state["points_mm"][i] is not None for i in (21, 22))


def test_personal_skull_enrollment_and_lifecycle(tmp_path):
    template = DEFAULT_SKULL_TEMPLATE * [1.1, 1.05, 1.05]
    mask = np.arange(19) < 15
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    frames = [template, template @ rotation + [100., 35., 600.], template + [0., 0., 600.]]
    frames[-1][7, 2] += 35.
    profile = enroll_personal_skull(frames, [mask] * len(frames), subject_id="custom",
                                    output_root=tmp_path, calib_sig="abcd")
    assert profile["frames_used"] == 2
    assert profile["intra_spread_mm"] < .01
    np.testing.assert_allclose(profile["points_mm"], template, atol=.01)
    assert load_active_personal_skull(tmp_path) == profile
    assert list_personal_skulls(tmp_path) == [profile]
    clear_active_personal_skull(tmp_path)
    assert load_active_personal_skull(tmp_path) is None
    assert list_personal_skulls(tmp_path) == [profile]


def _make_stereo_ba_observations(calibration, true_skull, yaws_deg, *, noise_px=0.3, z_skew_3d_mm=17.0, seed=7):
    rng = np.random.default_rng(seed)
    obs_list = []
    K0, d0 = calibration.cam0.K, calibration.cam0.dist_coeffs
    K1, d1 = calibration.cam1.K, calibration.cam1.dist_coeffs
    R_s, T_s = calibration.R, calibration.T_mm.reshape(3)
    zero3 = np.zeros(3, dtype=np.float64)
    for k, yaw in enumerate(yaws_deg):
        R_front = np.diag([1.0, -1.0, -1.0])
        R_yaw, _ = cv2.Rodrigues(np.deg2rad([0.0, float(yaw), 0.0]))
        R_pose = R_yaw @ R_front
        t_pose = np.array([float(k * 2.0 - 5.0), -15.0 + float(k), 560.0 + float(k * 4.0)])
        pts_c0 = true_skull @ R_pose.T + t_pose
        pts_c1 = pts_c0 @ R_s.T + T_s
        p0, _ = cv2.projectPoints(pts_c0, zero3, zero3, K0, d0)
        p1, _ = cv2.projectPoints(pts_c1, zero3, zero3, K1, d1)
        obs0 = p0.reshape(19, 2) + rng.normal(0.0, noise_px, size=(19, 2))
        obs1 = p1.reshape(19, 2) + rng.normal(0.0, noise_px, size=(19, 2))
        valid = np.arange(19) < 15
        xyz_skewed = pts_c0.copy()
        xyz_skewed[13, 2] += z_skew_3d_mm
        xyz_skewed[1, 2] += z_skew_3d_mm
        obs_list.append(
            StereoSkullObservation(
                seq=k + 1,
                timestamp=10.0 + k * 0.15,
                obs0_px=obs0,
                obs1_px=obs1,
                valid_mask=valid,
                conf0=np.where(valid, 0.95, 0.0),
                conf1=np.where(valid, 0.95, 0.0),
                xyz_3d=xyz_skewed,
                triangulated_mask=valid.copy(),
                yaw_deg=float(yaw),
            )
        )
    return obs_list


def test_stereo_2d_ba_enrollment_eliminates_z_skew_and_preserves_symmetry(tmp_path):
    calib = nominal_calibration()
    true_skull = DEFAULT_SKULL_TEMPLATE * [1.06, 1.03, 1.04]
    true_skull[13, 2] += 1.2  # realistic mild human facial asymmetry
    obs = _make_stereo_ba_observations(calib, true_skull, [-12, -6, 0, 5, 10, 14], noise_px=0.25, z_skew_3d_mm=17.0)

    # Even when initialized from a severely Z-skewed template (17 mm), 2D-BA eliminates the skew.
    skewed_init = DEFAULT_SKULL_TEMPLATE.copy()
    skewed_init[13, 2] += 17.0
    skewed_init[1, 2] += 17.0

    profile = enroll_personal_skull_stereo_ba(
        obs, calib, subject_id="ba_me", output_root=tmp_path,
        calib_sig="deadbeef", init_template=skewed_init,
    )
    assert profile["method"] == "stereo_2d_ba"
    assert profile["frames_used"] == 6
    assert profile["calib_sig"] == "deadbeef"
    assert profile["fit_rmse_px"] < 2.0
    assert profile["pose_span_deg"] > 15.0
    pts = np.asarray(profile["points_mm"], dtype=float)
    for l_idx, r_idx in ((0, 2), (1, 3), (7, 8), (9, 10), (13, 14)):
        assert abs(pts[l_idx, 2] - pts[r_idx, 2]) < 3.5
    assert load_active_personal_skull(tmp_path) == profile


def test_stereo_2d_ba_enrollment_rejects_high_rmse(tmp_path):
    calib = nominal_calibration()
    obs = _make_stereo_ba_observations(calib, DEFAULT_SKULL_TEMPLATE.copy(), [-8, -2, 4, 10], noise_px=0.2)
    rng = np.random.default_rng(99)
    for item in obs:
        item.obs1_px[:15] += rng.normal(0.0, 28.0, size=(15, 2))
    with pytest.raises(ValueError, match="RMSE|skew|bounds"):
        enroll_personal_skull_stereo_ba(
            obs, calib, subject_id="bad_me", output_root=tmp_path, max_fit_rmse_px=5.5,
        )


def test_tracker_reload_template_and_se3_parity(live, tmp_path):
    tracker, frame, face, pose, _ = live
    _lock(frame)
    obs_list = []
    for _ in range(4):
        frame()
        snap = tracker.snapshot_skull_observation()
        assert snap is not None
        assert snap.obs0_px.shape == (19, 2)
        assert snap.valid_mask[:15].sum() >= 10
        obs_list.append(snap)

    profile = enroll_personal_skull_stereo_ba(
        obs_list, tracker.calibration, subject_id="ba_live",
        output_root=tmp_path, calib_sig=tracker.calib_sig,
    )
    tpl_path = tmp_path / "profiles" / "ba_live" / "skull_template.json"
    orig_face, orig_pose = tracker.face, tracker.pose
    loaded = tracker.reload_template(tpl_path)
    assert loaded is True
    assert tracker.face is orig_face
    assert tracker.pose is orig_pose
    assert tracker.personal_profile["subject_id"] == "ba_live"
    assert tracker.personal_profile["method"] == "stereo_2d_ba"
    assert tracker.personal_profile["fit_rmse_px"] == profile["fit_rmse_px"]
    assert tracker.personal_profile["calib_sig"] == tracker.calib_sig

    state = _lock(frame)
    assert state["tracking_state"] == "LOCKED"
    assert state["target"]["valid"] is True

    cleared = tracker.reload_template(None)
    assert cleared is False
    assert tracker.personal_profile is None
    assert tracker.face is orig_face
