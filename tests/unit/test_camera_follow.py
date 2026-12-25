import math

import numpy as np
import pytest

from dualvision.calibration import CameraIntrinsics
from dualvision.camera_follow import (
    CameraFollowConfig, CameraFollowController, CameraFollowSuggestion, EncoderFeedback,
)
from dualvision.nir25_live import unavailable_state
from dualvision.spec_25pt import LandmarkIndex


NOSE = LandmarkIndex.P6_NOSE_TIP
CENTER = (.5, .5)
OFFSET = (.70, .60)


def camera(name, width, height, fx, fy, cx=None, cy=None):
    K = np.array([[fx, 0, width / 2 if cx is None else cx],
                  [0, fy, height / 2 if cy is None else cy], [0, 0, 1.]])
    return CameraIntrinsics(name, (width, height), K, np.zeros(5), 0.)


def live(seq, uv0=OFFSET, uv1=OFFSET):
    state = unavailable_state(
        seq=seq, calibration_mode="measured", calib_sig="test",
        tracking_state="LOCKED", cam0_face_ok=True, cam1_face_ok=True,
        diag=dict(clean=True, soft_3d=False, face_detected=[True, True]),
    )
    state["safety"]["calibration_valid"] = True
    # Studio also publishes an invalid-calibration cutoff for the emission path.
    state["safety"]["cutoff_reasons_list"] = ["INVALID_CALIBRATION"]
    for i, (u, v) in enumerate((uv0, uv1)):
        points = [None] * 25
        points[NOSE] = dict(u=u, v=v, conf=.95, glare_weight=1.,
                            source=("TRIANGULATED" if i else "OBSERVED"))
        state[f"cam{i}_overlay"] = dict(points=points, render_mode="LIVE")
    return state


def tick(controller, state, *, frame_time=None, now=None, encoder=None):
    now = 1 + state["seq"] * .04 if now is None else now
    return controller.step(
        state, encoder or EncoderFeedback(12., -7., now),
        frame_time_s=now if frame_time is None else frame_time, now_s=now,
    )


@pytest.fixture
def controller():
    return CameraFollowController(camera("cam0", 800, 600, 800, 600),
                                  camera("cam1", 640, 360, 640, 360))


def test_two_rays_with_distinct_intrinsics_and_encoder_base():
    cfg = CameraFollowConfig(deadband_deg=0., gain=1., reacquire_frames=2,
                             max_speed_deg_s=2000., max_accel_deg_s2=100_000., pitch_sign=-1)
    controller = CameraFollowController(camera("cam0", 800, 600, 800, 600),
                                       camera("cam1", 640, 360, 320, 180), cfg)
    frame = lambda seq: live(seq, (.6, .6), (.65, .65))
    assert tick(controller, frame(1)) is None
    assert tick(controller, frame(2)) == CameraFollowSuggestion(12., -7.)
    result = tick(controller, frame(3), encoder=EncoderFeedback(13., -6., 1.12))
    yaw = np.rad2deg(np.mean(np.arctan([.1, .3])))
    pitch = np.rad2deg(np.mean(np.arctan2([.1, .3], np.hypot(1., [.1, .3]))))
    assert result.yaw_deg == pytest.approx(13. + yaw)
    assert result.pitch_deg == pytest.approx(-6. + pitch)


def test_deadband_at_image_center_with_off_center_principal_points():
    controller = CameraFollowController(camera("cam0", 800, 600, 800, 600, 375, 323),
                                       camera("cam1", 640, 360, 320, 180, 305, 192))
    for seq in range(1, 8):
        result = tick(controller, live(seq, (.501, .499), CENTER))
    assert result == CameraFollowSuggestion(12., -7.)


def test_motion_limits_through_reversal(controller):
    history = []
    for seq in range(1, 61):
        offset = OFFSET if seq < 30 else (.65, .55)
        enc = EncoderFeedback(12. if seq < 30 else -15., -7., 1 + seq * .04)
        cmd = tick(controller, live(seq, offset, offset), encoder=enc)
        if cmd:
            history.append((cmd.yaw_deg, cmd.pitch_deg))
    vel = np.diff(history, axis=0) / .04
    accel = np.diff(np.vstack(([0., 0.], vel)), axis=0) / .04
    assert abs(vel).max() == pytest.approx(controller.config.max_speed_deg_s)
    assert abs(accel).max() == pytest.approx(controller.config.max_accel_deg_s2)
    assert vel[4, 0] > 0 and vel[4, 1] < 0
    assert vel[-1, 0] < 0


@pytest.mark.parametrize("fault", [
    "jump", "ghost", "occlusion", "missing", "template", "glare", "confidence",
    "nan", "stale_frame", "stale_feedback", "future_feedback", "geometry_jump",
    "lost", "invalid_calibration",
])
def test_fault_stops_and_requires_three_new_clean_frames(controller, fault):
    for seq in range(1, 5):
        result = tick(controller, live(seq))
    assert result.yaw_deg > 12.
    state, kwargs = live(5), {}
    overlay = state["cam1_overlay"]
    point = overlay["points"][NOSE]
    if fault == "jump":
        point["u"] = .3
    elif fault == "ghost":
        overlay["render_mode"] = "GHOST_HOLD"
    elif fault == "occlusion":
        state["cam1_occluded"] = True
    elif fault == "missing":
        overlay["points"][NOSE] = None
    elif fault == "template":
        point["source"] = "TEMPLATE_FILLED"
    elif fault == "glare":
        point["glare_weight"] = 0.
    elif fault == "confidence":
        point["conf"] = .35
    elif fault == "nan":
        point["v"] = math.nan
    elif fault == "stale_frame":
        kwargs["frame_time"] = .95
    elif fault in ("stale_feedback", "future_feedback"):
        kwargs["encoder"] = EncoderFeedback(12., -7., 1.05 if fault == "stale_feedback" else 1.25)
    elif fault == "geometry_jump":
        state.update(geometry_reject="SOFT_3D", diag=dict(
            soft_3d=True, failure="head_motion", face_detected=[True, True]))
    elif fault == "lost":
        state["diag"]["face_detected"][1] = False
    else:
        state["safety"]["calibration_valid"] = False
    assert tick(controller, state, **kwargs) is None
    assert not controller.tracking
    assert tick(controller, live(6)) is None
    assert tick(controller, live(7)) is None
    assert tick(controller, live(8), encoder=EncoderFeedback(5., 6., 1.32)) == CameraFollowSuggestion(5., 6.)


def test_duplicate_gap_and_epoch_reset(controller):
    state = live(1)
    assert tick(controller, state) is None
    assert tick(controller, state) is None
    assert tick(controller, live(2)) is None
    assert tick(controller, live(3)) == CameraFollowSuggestion(12., -7.)
    assert tick(controller, live(3), frame_time=1.12, now=1.13) is None
    assert controller.tracking
    assert tick(controller, live(3), frame_time=1.12, now=1.35) is None
    assert not controller.tracking
    for seq in range(4, 9):
        state = live(seq)
        state["filter_reset_epoch"] = int(seq >= 6)
        result = tick(controller, state, now=1.36 + (seq - 4) * .04)
        assert (result is not None) == (seq == 8)


def test_2d_valid_with_soft_fit_failure(controller):
    for seq in range(1, 4):
        state = live(seq)
        state.update(
            tracking_state="WAITING", geometry_reject="SOFT_3D",
            diag=dict(clean=False, soft_3d=True, failure="insufficient_fit", face_detected=[True, True]),
        )
        result = tick(controller, state)
    assert result == CameraFollowSuggestion(12., -7.)
