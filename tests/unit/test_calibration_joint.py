import cv2
import numpy as np
import pytest

from dualvision import calibration as calibration_module
from dualvision.calibration import calibrate_stereo_from_pairs
from dualvision.capture import CameraFrame, StereoFramePair


@pytest.fixture
def synthetic_board(monkeypatch):
    """Produce independent planar observations while testing the real OpenCV solvers."""
    pattern = np.zeros((35, 3), np.float32)
    pattern[:, :2] = np.indices((7, 5)).T.reshape(-1, 2) * 11.87
    rng = np.random.default_rng(25)
    K0 = np.array([[910., 0, 315.], [0, 900., 244.], [0, 0, 1.]])
    K1 = np.array([[700., 0, 320.], [0, 695., 236.], [0, 0, 1.]])
    rig_rotation = np.array([.01, .04, -.015])
    rig_translation = np.array([-44., .4, .1])
    distortion = np.array([-.05, .01, 0., 0., 0.])
    pairs, detections, settings = [], {}, []
    for i in range(12):
        rv0 = rng.uniform(-.4, .4, 3)
        tv0 = rng.uniform([-60., -50., 265.], [30., 25., 420.])
        rv1, tv1 = cv2.composeRT(rv0, tv0, rig_rotation, rig_translation)[:2]
        frames = []
        for j, (r, t, K) in enumerate(zip((rv0, rv1), (tv0, tv1), (K0, K1))):
            color = 2 * i + j
            points = cv2.projectPoints(pattern, r, t, K, distortion)[0].reshape(-1, 2)
            detections[color] = (points + rng.normal(0., .12, points.shape)).astype(np.float32)
            frames.append(CameraFrame(f"cam{j}", np.full((480, 640, 3), color, np.uint8),
                                      i * 50. + j, i, {}))
        pairs.append(StereoFramePair(i, *frames, 1., "synthetic"))

    def board_detector(config):
        settings.append(config.copy())
        geometry = pattern * (config["square_mm"] / 11.87)
        return geometry, lambda image: (np.arange(len(pattern)), detections[int(image[0, 0])])

    monkeypatch.setattr(calibration_module, "_board_detector", board_detector)
    return pairs, detections, settings, np.linalg.norm(rig_translation)


def test_board_size_override_controls_metric_scale(synthetic_board):
    pairs, _, settings, baseline = synthetic_board
    measured = calibrate_stereo_from_pairs(pairs, square_mm=11.87, marker_mm=8.82)
    default = calibrate_stereo_from_pairs(pairs)
    assert settings[0]["square_mm"] == 11.87 and settings[0]["marker_mm"] == 8.82
    assert measured.baseline_mm == pytest.approx(baseline, abs=1.)
    assert default.baseline_mm / measured.baseline_mm == pytest.approx(35. / 11.87, rel=.001)


def test_outlier_pair_is_dropped_and_refit(synthetic_board):
    pairs, detections, _, baseline = synthetic_board
    detections[23] += [0., 35.]
    measured = calibrate_stereo_from_pairs(pairs, square_mm=11.87, marker_mm=8.82)
    assert measured.pairs_used == len(pairs) - 1
    assert measured.baseline_mm == pytest.approx(baseline, abs=1.)
    assert measured.stereo_rms_px < .3


def test_joint_refinement_promotes_only_physically_sane_improvement(synthetic_board, monkeypatch):
    pairs, _, _, _ = synthetic_board
    fixed = calibration_module._fixed_stereo
    captured = {}

    def capture_fixed(*args):
        result = fixed(*args)
        captured["fixed"] = result
        return result

    original = cv2.stereoCalibrate
    expected_flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
                      | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)

    def capture_joint(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs["flags"] == expected_flags:
            captured["joint"] = result
        return result

    monkeypatch.setattr(calibration_module, "_fixed_stereo", capture_fixed)
    monkeypatch.setattr(cv2, "stereoCalibrate", capture_joint)
    measured = calibrate_stereo_from_pairs(pairs, square_mm=11.87, marker_mm=8.82)
    assert captured["joint"][0] < captured["fixed"][-1]
    assert measured.stereo_rms_px == captured["joint"][0]
    np.testing.assert_array_equal(measured.cam0.K, captured["joint"][1])

    def invalid_joint(*args, **kwargs):
        result = capture_joint(*args, **kwargs)
        if kwargs["flags"] != expected_flags:
            return result
        rms, K0, *rest = result
        K0 = K0.copy()
        K0[0, 0] *= 5.
        return (rms, K0, *rest)

    monkeypatch.setattr(cv2, "stereoCalibrate", invalid_joint)
    measured = calibrate_stereo_from_pairs(pairs, square_mm=11.87, marker_mm=8.82)
    assert measured.stereo_rms_px == captured["fixed"][-1]
    np.testing.assert_array_equal(measured.cam0.K, captured["fixed"][2])
