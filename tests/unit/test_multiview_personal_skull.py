import json

import cv2
import numpy as np
import pytest

from dualvision.calibration import CameraIntrinsics, StereoCalibration, epipolar_matrices, save_calibration_bin
from dualvision.head_profile_trial import run_head_profile_trial
from dualvision.personal_skull import (
    DEFAULT_SKULL_TEMPLATE,
    POSE_BINS,
    StereoSkullObservation,
    classify_pose_bin,
    enroll_personal_skull,
    enroll_personal_skull_multiview_ba,
    load_active_personal_skull,
    load_personal_skull,
    select_active_personal_skull,
)


def _scene(*, bins=POSE_BINS, noise_px=0.32, cam1_extra_noise_px=0.0, frames_per_bin=5,
           sparse_profile=True, seed=376):
    distortion = np.array([-0.04, 0.01, 0.0, 0.0, 0.0])
    k0 = np.array([[1240., 0., 720.], [0., 1230., 540.], [0., 0., 1.]])
    k1 = np.array([[870., 0., 480.], [0., 865., 360.], [0., 0., 1.]])
    cam0 = CameraIntrinsics("cam0", (1440, 1080), k0, distortion, 0.)
    cam1 = CameraIntrinsics("cam1", (960, 720), k1, distortion, 0.)
    rotation = cv2.Rodrigues(np.deg2rad([0., 1.5, 0.]))[0]
    translation = np.array([-44.9, 0., 0.])
    e, f = epipolar_matrices(k0, k1, rotation, translation)
    calibration = StereoCalibration(cam0, cam1, rotation, translation, e, f, 44.9, 0., 0.)
    skull = DEFAULT_SKULL_TEMPLATE.copy()
    skull[13, 2] += 2.5
    skull[15:, 0] += [8., -8., -8., 8.]
    skull[15:, 2] += [8., -8., 8., -8.]
    poses = dict(front=(0., 0.), left=(45., 0.), right=(-45., 0.),
                 up=(0., 18.), down=(0., -18.))
    rng = np.random.default_rng(seed)
    observations = []
    for name in bins:
        for k in range(frames_per_bin):
            yaw, pitch = poses[name]
            yaw += k - 2
            r_yaw = cv2.Rodrigues(np.deg2rad([0., -yaw, 0.]))[0]
            r_pitch = cv2.Rodrigues(np.deg2rad([pitch, 0., 0.]))[0]
            r = r_yaw @ r_pitch @ np.diag([1., -1., -1.])
            xyz0 = skull @ r.T + [k * 4. - 8., -10., 530. + k * 17.]
            xyz1 = xyz0 @ rotation.T + translation
            zero = np.zeros(3)
            pixels0 = cv2.projectPoints(xyz0, zero, zero, k0, distortion)[0].reshape(19, 2)
            pixels1 = cv2.projectPoints(xyz1, zero, zero, k1, distortion)[0].reshape(19, 2)
            pixels0 += rng.normal(0., noise_px, pixels0.shape)
            pixels1 += rng.normal(0., noise_px, pixels1.shape)
            pixels1[:, 0] += rng.normal(0., 0.5, 19)
            pixels1 += rng.normal(0., cam1_extra_noise_px, pixels1.shape)
            vis0 = np.arange(19) < 15
            vis1 = vis0.copy()
            if sparse_profile and name in ("left", "right"):
                near = [0, 7, 13, 15, 16] if name == "left" else [2, 8, 14, 17, 18]
                vis0 = np.isin(np.arange(19), [4, 6, 12, *near])
                vis1 = np.isin(np.arange(19), [5, 6, 12, *near[1:]])
            if sparse_profile and k == 1 and name in ("left", "right"):
                vis0[:] = False  # Exercise cam1-only PnP and subsequent cam0 pose conversion.
            pixels0[~vis0] = 10_000.
            pixels1[~vis1] = -10_000.
            common = vis0 & vis1
            xyz0[13, 2] += 17.  # Triangulated Z skew must never drive template fitting.
            observations.append(StereoSkullObservation(
                len(observations), float(len(observations)), pixels0, pixels1,
                common, vis0.astype(float), vis1.astype(float), xyz0, common,
                vis0_mask=vis0 if name in ("left", "right") else None,
                vis1_mask=vis1 if name in ("left", "right") else None,
            ))
    return calibration, skull, observations


def _seed_profile(root, subject_id):
    return enroll_personal_skull([DEFAULT_SKULL_TEMPLATE], [np.ones(19, dtype=bool)],
                                 subject_id=subject_id, output_root=root)


def test_multiview_recovers_asymmetric_head_and_observed_ears(tmp_path):
    calibration, skull, observations = _scene()
    profile = enroll_personal_skull_multiview_ba(
        observations, calibration, subject_id="me_01", output_root=tmp_path, calib_sig="44.9",
    )
    distances = np.linalg.norm(np.asarray(profile["points_mm"]) - skull, axis=1)
    assert np.all(distances < 3.0), distances
    assert profile["fit_rmse_px"] < 2.5
    report = profile["multiview_report"]
    assert report["blind_holdout_rmse_px"] < 3.0
    assert report["frontal_rmse_px"] < 3.0
    assert report["profile_rmse_px"] < 3.0
    assert report["bin_counts"] == dict.fromkeys(POSE_BINS, 5)
    assert report["training_frames"] == 20
    assert report["holdout_frames"] == 5
    assert report["point_observation_counts"][15:] == [4] * 4
    assert profile["side_anchors_calibrated"] is True
    assert profile["bins_filled"] == 5
    assert profile["grade"] == "A"
    assert profile["method"] == "multiview_2d_ba"
    path = tmp_path / "profiles" / "me_01" / "skull_template.json"
    assert path.stat().st_size < 32768
    assert load_personal_skull(path) == profile


def test_head_profile_trial_uses_independent_frames_and_preserves_active_profile(tmp_path):
    _seed_profile(tmp_path, "me_01")
    old_template = tmp_path / "profiles" / "me_01" / "skull_template.json"
    active = tmp_path / "profiles" / "active.json"
    before = active.read_bytes(), old_template.read_bytes()
    calib, _, enrollment = _scene(sparse_profile=False)
    _, _, holdout = _scene(sparse_profile=False, frames_per_bin=3, seed=781)
    calibration = save_calibration_bin(calib, tmp_path / "stereo.dvsc")
    signature = f"{int.from_bytes(calibration.read_bytes()[24:28], 'little'):08x}"

    def write_recording(path, observations, start_us, *, missing_last=False):
        records = [{"version": 1, "source": "rknn_facemesh_v2_fp16", "calib_crc32": signature,
                    "sizes": [[1440, 1080], [960, 720]], "flip_180": [0, 1]}]
        for i, obs in enumerate(observations, 1):
            views = []
            for camera, pixels in enumerate((obs.obs0_px, obs.obs1_px)):
                points = [[float(u), float(v), 0.9, 0.9] for u, v in pixels[:15]]
                if missing_last and i == len(observations) and camera == 1:
                    points = [None] * 15
                views.append({"seq": i, "timestamp_us": start_us + i * 40000 + camera * 1000,
                              "points": points})
            records.append({"pair_seq": i, "views": views})
        records.append({"recorded_pairs": len(observations)})
        path.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")

    train_path, test_path = tmp_path / "enrollment.jsonl", tmp_path / "holdout.jsonl"
    write_recording(train_path, enrollment, 1000000)
    write_recording(test_path, holdout, 6000000, missing_last=True)
    result_dir = tmp_path / "trial"
    args = dict(enrollment_log=train_path, calibration_path=calibration, old_template=old_template)
    with pytest.raises(ValueError, match="share camera frames"):
        run_head_profile_trial(**args, holdout_log=train_path, output_dir=result_dir)
    assert not result_dir.exists()
    report = run_head_profile_trial(**args, holdout_log=test_path, output_dir=result_dir,
                                    stationary_pairs=(1, 3))
    assert report["paired_holdout_pairs"] == len(holdout) - 1
    assert report["enrollment_pairs_by_pose"] == dict.fromkeys(POSE_BINS, 5)
    assert report["candidate_observed_points"][15:] == [0] * 4
    assert set(report["templates"]) == {"generic", "existing", "candidate"}
    for metrics in report["templates"].values():
        assert metrics["unavailable_pair_rate"] == pytest.approx(1 / len(holdout))
        assert metrics["stationary_steps"]["step_count"] == 2
    assert (result_dir / "candidate.json").exists()
    assert (result_dir / "head_profile_trial.json").exists()
    assert (active.read_bytes(), old_template.read_bytes()) == before


def test_multiview_requires_profile_bins_and_preserves_active_profile(tmp_path):
    prior = _seed_profile(tmp_path, "me_01")
    calibration, _, observations = _scene(bins=("front", "up"))
    active = tmp_path / "profiles" / "active.json"
    original = active.read_bytes()
    with pytest.raises(ValueError, match="front, left and right"):
        enroll_personal_skull_multiview_ba(
            observations, calibration, subject_id="me_01", output_root=tmp_path,
        )
    assert active.read_bytes() == original
    assert load_active_personal_skull(tmp_path) == prior


def test_holdout_pixels_do_not_change_the_template(tmp_path):
    calibration, _, observations = _scene(bins=("front", "left", "right"), frames_per_bin=3)
    clean = enroll_personal_skull_multiview_ba(
        observations, calibration, subject_id="clean", output_root=tmp_path,
    )
    # The last front frame is held out, with its bin determined by cam0 PnP.
    observations[2].obs1_px[6, 0] += 12.
    modified = enroll_personal_skull_multiview_ba(
        observations, calibration, subject_id="modified", output_root=tmp_path,
    )
    np.testing.assert_array_equal(clean["points_mm"], modified["points_mm"])
    assert (modified["multiview_report"]["blind_holdout_rmse_px"]
            > clean["multiview_report"]["blind_holdout_rmse_px"])


def test_multiview_rejects_bad_observations_and_preserves_active_profile(tmp_path):
    prior = _seed_profile(tmp_path, "me_01")
    calibration, _, observations = _scene(bins=("front", "left", "right"),
                                          cam1_extra_noise_px=23., frames_per_bin=3)
    active = tmp_path / "profiles" / "active.json"
    original = active.read_bytes()
    with pytest.raises(ValueError, match="RMSE|skew|bounds"):
        enroll_personal_skull_multiview_ba(
            observations, calibration, subject_id="me_01", output_root=tmp_path,
        )
    assert active.read_bytes() == original
    assert load_active_personal_skull(tmp_path) == prior


def test_select_active_profile_switches_and_preserves_on_error(tmp_path):
    first = _seed_profile(tmp_path, "me_01")
    second = _seed_profile(tmp_path, "user_02")
    assert select_active_personal_skull(tmp_path, "me_01") == first
    assert load_active_personal_skull(tmp_path) == first
    assert select_active_personal_skull(tmp_path, "user_02") == second
    assert load_active_personal_skull(tmp_path) == second
    root = tmp_path / "profiles"
    active = root / "active.json"
    original = active.read_bytes()
    with pytest.raises(FileNotFoundError):
        select_active_personal_skull(tmp_path, "missing")
    with pytest.raises(ValueError):
        select_active_personal_skull(tmp_path, "../user_02")
    (root / "me_01" / "skull_template.json").write_text('{"schema_version": 1}')
    with pytest.raises(ValueError):
        select_active_personal_skull(tmp_path, "me_01")
    assert active.read_bytes() == original


@pytest.mark.parametrize(("yaw", "pitch", "expected"), [
    (None, 0., None), (0., None, "front"), (15., 15., "front"),
    (22., 0., "left"), (-22., 0., "right"), (68., 0., "left"), (-68., 0., "right"),
    (18., 14., "up"), (-18., -14., "down"), (17., 0., None), (69., 20., None),
])
def test_classify_pose_bin_boundaries(yaw, pitch, expected):
    assert classify_pose_bin(yaw, pitch) == expected
