"""Offline verification of the NI25 capture, evaluator and Studio paths."""
from pathlib import Path
import json
import re
import subprocess
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from dualvision.calibration import save_calibration, save_calibration_bin
from dualvision.capture import CameraFrame, StereoFramePair
from dualvision.head_cues import ProfileAnchors2D
from dualvision.landmarks import ViewLandmarks2D
from dualvision.local_tracks import PatchFrame
from dualvision.nir25_live import (
    FACE_INDICES, PROFILE_POINTS, Nir25LiveTracker, OneEuroFilter, PointSource, nominal_calibration,
)
from dualvision.personal_skull import enroll_personal_skull
from dualvision.web_studio import StudioSession, create_studio_server

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    build = tmp_path_factory.mktemp("live-build")
    subprocess.run(["make", "-C", str(ROOT / "edge"), f"BUILD_DIR={build}", "host"], check=True)
    return build / "host/rv1126b_nir25_cli"


def test_live_bayer_flip_and_host_arm_build(tmp_path):
    source = ROOT / "edge/rv1126b_live_stream.c"
    for target in ("aarch64-linux-gnu", "arm-linux-gnueabihf.2.31"):
        subprocess.run(["zig", "cc", "-target", target, "-std=c99", "-Wall", "-Wextra", "-Werror",
                        source, ROOT / "edge/dv_jpeg.c", "-lm", "-o", tmp_path / target], check=True)

    # Exercise the original conversion code natively without opening V4L2 devices.
    code = source.read_text()
    definitions = code[code.index("#define NUM_BUFS"):code.index("static volatile")]
    camera = code[code.index("typedef struct cam_dev"):code.index("static int xioctl")]
    convert = code[code.index("static unsigned bayer_pair"):code.index("static int write_all")]
    harness = tmp_path / "bayer.c"
    harness.write_text("#include <assert.h>\n#include <math.h>\n#include <stdint.h>\n#include <stddef.h>\n"
                       + definitions + camera + convert + r"""
static void pack(uint8_t *p, const unsigned values[4]) {
    uint64_t group = 0;
    for (int i = 0; i < 4; ++i) group |= (uint64_t)values[i] << (10*i);
    for (int i = 0; i < 5; ++i) p[i] = (uint8_t)(group >> (8*i));
}
int main(void) {
    assert(CAM0_DEFAULT_FLIP == 1 && CAM1_DEFAULT_FLIP == 1);
    uint8_t raw[40], normal[6], flipped[6];
    for (int row = 0; row < 4; ++row)
        pack(raw + row*5, row & 1 ? (unsigned[]){310,400,720,960} :
                                    (unsigned[]){420,300,820,700});
    cam_dev_t cam = {.latest_raw=raw, .stride=5, .scale=2, .out_w=2, .out_h=2};
    unsigned rgb[3];
    bayer_rgb(&cam, raw, raw+5, 2, rgb);
    assert(rgb[0] == 820 && rgb[1] == 710 && rgb[2] == 960);
    cam.is_bg10 = 1;
    bayer_rgb(&cam, raw, raw+5, 2, rgb);
    assert(rgb[0] == 960 && rgb[1] == 710 && rgb[2] == 820);
    downsample_raw10_to_i420(&cam, normal);
    cam.flip_180 = 1;
    downsample_raw10_to_i420(&cam, flipped);
    assert(normal[0] < normal[1]);
    for (int i = 0; i < 4; ++i) assert(normal[i] == flipped[3-i]);
    assert(normal[4] == flipped[4] && normal[5] == flipped[5]);
    return 0;
}
""")
    executable = tmp_path / "bayer"
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", harness,
                    "-lm", "-o", executable], check=True)
    subprocess.run([executable], check=True)


def test_one_euro_jitter_step_and_reacquisition():
    rng = np.random.default_rng(82)
    samples = rng.normal(0, .6, 600)
    filter_ = OneEuroFilter()
    filtered = np.array([filter_.update([p/2880, 0], i/60)[0]*2880 for i, p in enumerate(samples)])
    assert np.var(filtered[60:]) < .25 * np.var(samples[60:])
    assert np.std(filtered[60:]) < .3
    jump = [filter_.update([.5, .25], i/60) for i in range(600, 606)]
    np.testing.assert_allclose(jump[-1], [.5, .25], atol=.025)
    assert filter_.update(None, 10.2) is None
    np.testing.assert_array_equal(filter_.update([.8, .7], 10.22), [.8, .7])


def _scene(calibration, yaw_deg=0.):
    rows = re.findall(r"^    \{([^{}]+)\}, /\* P\d+ \*/",
                      (ROOT / "edge/nir25/nir25_skull_template.h").read_text(), re.M)
    skull = np.array([[float(x) for x in row.split(",")] for row in rows])
    skull *= [1, -1, -1]
    skull = skull @ cv2.Rodrigues(np.deg2rad([0., yaw_deg, 0.]))[0].T
    skull += [0, -18, 620]
    landmarks, poses, images = [], [], []
    for i, cam in enumerate((calibration.cam0, calibration.cam1)):
        w, h = (720, 404) if i == 0 else (480, 270)

        def project(xyz):
            xyz = np.asarray(xyz)
            if i:
                xyz = xyz @ calibration.R.T + calibration.T_mm.reshape(3)
            uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.K, cam.dist_coeffs)
            return uv.reshape(-1, 2) * (np.array([w, h]) / cam.resolution)

        uv = project(skull)
        center = uv[4]
        points = np.tile(center, (468, 1))
        points[list(FACE_INDICES)] = uv[:15]
        points[[454, 234]] = uv[[15, 17]]
        points[[397, 172]] = project([[43., 76., 625.], [-43., 76., 625.]])
        lo, hi = points.min(axis=0), points.max(axis=0)
        landmarks.append(ViewLandmarks2D(points, np.ones(468), (*lo, *hi), True, "fixture"))
        keys = ["left_ear_tragus", "right_ear_tragus", "shoulder_left", "shoulder_right"]
        anchors = dict(zip(keys, [*uv[[15,17]], *project([[136., 162., 655.], [-136., 162., 655.]])]))
        poses.append(ProfileAnchors2D(anchors, dict.fromkeys(keys, 1.), True))
        y, x = np.mgrid[:h, :w]
        img = np.stack((45 + x%30, 65 + y%20, 90 + (y+x)%15), axis=2).astype(np.uint8)
        cv2.ellipse(img, tuple(uv[:15].mean(axis=0).astype(int)),
                    (int(np.ptp(uv[:15,0])*.68), int(np.ptp(uv[:15,1])*.83)),
                    0, 0, 360, (133,169,206), -1)
        for pt in uv:
            cv2.circle(img, tuple(pt.astype(int)), 3, (60,93,132), -1)
        images.append(img)
    return images, _Face(landmarks), _Pose(poses), skull


class _Face:
    def __init__(self, views):
        self.views = views
        self.rois = []

    def detect_view(self, image, roi_xyxy=None):
        self.rois.append(roi_xyxy)
        return self.views[int(image.shape[1] == 480)]


class _Pose:
    def __init__(self, views):
        self.views = views

    def detect_view(self, image):
        return self.views[int(image.shape[1] == 480)]


@pytest.mark.parametrize("yaw", [-45., 0., 45.])
def test_personal_pose_resists_mouth_motion(tmp_path, cli, yaw):
    images, face, pose, skull = _scene(nominal_calibration(), yaw)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose)
    try:
        views = [tracker._observations(i, image) for i, image in enumerate(images)]
        mask = np.arange(19) < 15
        moved = skull.copy()
        moved[9:13, 1] += 8.
        for i, view in enumerate(views):
            view.points[:15] = tracker._project(i, moved[:15])
        _, rotation, _ = tracker._fit(moved, mask)
        fitted, _, _ = tracker._fit_se3_2d(views, mask, rotation, moved[mask].mean(axis=0))
        rigid = [*range(9), 13, 14]
        error = fitted[rigid] - skull[rigid]
        assert np.max(np.linalg.norm(error[:, :2], axis=1)) < 1.
        assert np.max(np.abs(error[:, 2])) < 4.
        for i, cam in enumerate((tracker.calibration.cam0, tracker.calibration.cam1)):
            predicted = tracker._project(i, fitted[rigid])
            delta = (predicted - views[i].points[rigid]) * cam.resolution
            assert np.max(np.linalg.norm(delta, axis=1)) < 2.
    finally:
        tracker.close()


@pytest.mark.parametrize("yaw", [-45., 45.])
def test_lip_motion_needs_independent_stereo_support(tmp_path, cli, yaw):
    images, face, pose, skull = _scene(nominal_calibration(), yaw)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose)
    try:
        views = [tracker._observations(i, im) for i, im in enumerate(images)]
        mask = np.arange(19) < 15
        _, rotation, _ = tracker._fit(skull, mask)
        moved = skull.copy()
        moved[9:12] += 6 * rotation[1]
        for i, view in enumerate(views):
            view.points[:15] = tracker._project(i, moved[:15])
        predicted, paired, offsets = tracker._lip_motion(skull, rotation, views, moved, mask)
        assert paired.all()
        np.testing.assert_allclose(offsets, 6., atol=.1)
        np.testing.assert_allclose(predicted[9:12], moved[9:12], atol=.1)
        np.testing.assert_array_equal(predicted[12:], skull[12:])
        # An isolated moving corner cannot provide its own deformation evidence.
        mask[10:12] = False
        _, paired, offsets = tracker._lip_motion(skull, rotation, views, moved, mask)
        assert paired.tolist() == [True, False, False]
        assert not offsets.any()
        # Even perfect epipolar agreement cannot rescue a wrong disparity.
        moved[9, 2] += 60.
        for i, view in enumerate(views):
            view.points[9] = tracker._project(i, moved[9])[0]
        _, paired, offsets = tracker._lip_motion(skull, rotation, views, moved, mask)
        assert not paired.any() and not offsets.any()
    finally:
        tracker.close()


def test_parallel_pose_runs_once_per_due_view_and_drains_errors(tmp_path, cli, monkeypatch):
    images, face, pose, _ = _scene(nominal_calibration())
    barrier = threading.Barrier(4, timeout=5)
    pose_calls = []

    class Face:
        def detect_view(self, image, roi=None):
            if roi is None:
                barrier.wait()
            return face.detect_view(image, roi)

        def close(self):
            pass

    class Pose:
        def detect_view(self, image):
            pose_calls.append(image.shape[1])
            barrier.wait()
            if image is images[0] and len(pose_calls) > 2:
                raise RuntimeError("pose failed")
            return pose.detect_view(image)

        def close(self):
            pass

    monkeypatch.setattr("dualvision.nir25_live.DualViewLandmarkDetector", Face)
    monkeypatch.setattr("dualvision.nir25_live.ProfilePoseDetector", Pose)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, pose_decimation=4)

    def track(seq):
        ts = 1000000 + seq * 34000
        return tracker.track(*images, seq=seq, timestamps_us=(ts, ts+700),
                             received_at=time.monotonic(), fps=30)

    try:
        track(1)
        track(2)
        assert sorted(pose_calls) == [480, 720]
        tracker.reset()
        with pytest.raises(RuntimeError, match="pose failed"):
            track(4)
        assert tracker._last_poses == [None, None]
        assert sorted(pose_calls) == [480, 480, 720, 720]
    finally:
        tracker.close()


def test_patch_flow_tracks_translation_and_rejects_gaps():
    rng = np.random.default_rng(470)
    texture = rng.integers(0, 255, (160, 200), dtype=np.uint8)
    pts = np.float32([[40, 50], [90, 90], [140, 60], [70, 110]])
    old = PatchFrame(texture, pts, np.array([True, True, False, True]), 100000)
    current = PatchFrame(np.roll(texture, 3, axis=1), pts + [4., 0.],
                         np.array([True, False, True, True]), 134000)
    refined, matched = current.follow(old)
    assert matched.tolist() == [True, False, False, True]
    np.testing.assert_allclose(refined[matched], pts[matched] + [3.5, 0.], atol=.1)
    np.testing.assert_array_equal(refined[~matched], current.points[~matched])
    for stamp in (100000, 90000, 210000):
        current.timestamp_us = stamp
        assert not current.follow(old)[1].any()
    current.timestamp_us = 134000
    current.gray.fill(0)
    assert not current.follow(old)[1].any()


def test_partial_profile_tracks_visible_points_without_filling_occlusion(tmp_path, cli):
    calibration = nominal_calibration()
    save_calibration(calibration, tmp_path / "stereo.json")
    _, face, pose, skull = _scene(calibration)
    enroll_personal_skull([skull], [np.ones(19, bool)], subject_id="test", output_root=tmp_path)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose,
                               template_path=tmp_path / "profiles/test/skull_template.json")
    try:
        hidden = [2, 3, 8, 10, 14]
        for seq in range(1, 16):
            images, current, body, _ = _scene(calibration, 30. + seq * .5)
            face.views, pose.views = current.views, body.views
            for view in face.views:
                view.confidence[[FACE_INDICES[j] for j in hidden]] = 0.
            stamp = 1000000 + seq * 34000
            state = tracker.track(*images, seq=seq, timestamps_us=(stamp, stamp+700),
                                  received_at=time.monotonic(), fps=30)
            assert not set(hidden).intersection(state["diag"]["local_ids"])
            assert state["safety"]["cutoff_laser"]
            if seq >= 5:
                assert state["tracking_state"] == "LOCKED", str(state["diag"])
        assert state["diag"]["local_stable"]
        face.views = [ViewLandmarks2D.missing("fixture", multiple_faces=True)] * 2
        state = tracker.track(*images, seq=16, timestamps_us=(stamp+34000, stamp+34700),
                              received_at=time.monotonic(), fps=30)
        assert not state["diag"]["local_ids"] and not state["diag"]["local_frames"]
        assert not state["target"]["valid"]
    finally:
        tracker.close()


def test_lip_retry_keeps_unreliable_points_and_glare_excluded():
    images, face, _, _ = _scene(nominal_calibration(), 45.)
    raw = face.views[0].points_px[list(FACE_INDICES)].copy()
    # Force the profile check and construct a second, colocated detection.
    raw[6] = raw[:2].mean(axis=0)
    face.views[0].points_px[FACE_INDICES[6]] = raw[6]
    face.views[0].points_px[list(FACE_INDICES[7:15])] += 2.
    face.views[0].confidence[FACE_INDICES[11]] = .1
    original = raw.copy()
    confidence, glare = np.ones(15), np.ones(15)
    glare[10] = 0.
    Nir25LiveTracker._refine_lower_face(face, images[0], raw, confidence, glare, 120., raw[6])
    np.testing.assert_allclose(raw[9], original[9] + 1.)
    np.testing.assert_array_equal(raw[10:12], original[10:12])
    assert glare[10] == 0.
    np.testing.assert_array_equal(raw[:7], original[:7])
    np.testing.assert_allclose(raw[[7, 8, 13, 14]], original[[7, 8, 13, 14]] + 1.)


def test_lip_compensation_is_preview_only(tmp_path, cli):
    images, face, pose, skull = _scene(nominal_calibration())
    enroll_personal_skull([skull], [np.ones(19, bool)], subject_id="test", output_root=tmp_path)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose,
                               template_path=tmp_path / "profiles/test/skull_template.json")
    try:
        for i, view in enumerate(face.views):
            uv = tracker._project(i, skull[9:12] + [0., 4., 0.])
            view.points_px[list(FACE_INDICES[9:12])] = np.asarray(uv) * images[i].shape[1::-1]
        for seq in range(1, 6):
            ts = 1000000 + seq * 34000
            state = tracker.track(*images, seq=seq, timestamps_us=(ts, ts + 700),
                                  received_at=time.monotonic(), fps=30)
        assert state["tracking_state"] == "LOCKED"
        assert state["diag"]["rigid_anchor_failed"]
        assert state["safety"]["reproj_rmse_px"] > 4.
        assert not state["target"]["valid"] and state["safety"]["cutoff_laser"]
        for key in ("cam0_overlay", "cam1_overlay"):
            assert state[key]["target"] is None
    finally:
        tracker.close()


def test_unmatched_lip_not_published_or_enrolled(tmp_path, cli):
    images, face, pose, skull = _scene(nominal_calibration())
    save_calibration(nominal_calibration(), tmp_path / "stereo.json")
    enroll_personal_skull([skull], [np.ones(19, bool)], subject_id="test", output_root=tmp_path)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose,
                               template_path=tmp_path / "profiles/test/skull_template.json")
    try:
        face.views[1].points_px[FACE_INDICES[9], 1] += 6.
        for seq in range(1, 9):
            ts = 1000000 + seq * 34000
            state = tracker.track(*images, seq=seq, timestamps_us=(ts, ts+700),
                                  received_at=time.monotonic(), fps=30)
            assert state["tracking_state"] != "LOCKED"
            assert 9 not in state["diag"]["local_ids"]
        assert state["diag"]["local_stable"]
        assert state["diag"]["failure"] == "lip_correspondence"
        assert not state["diag"]["lip_paired"][0]
        assert state["points_mm"][9] is None
        assert not state["target"]["valid"] and state["safety"]["cutoff_laser"]
        snapshot = tracker.snapshot_skull_observation()
        assert not snapshot.valid_mask[9] and not snapshot.triangulated_mask[9]
        assert not snapshot.vis0_mask[9] and not snapshot.vis1_mask[9]
        snapshot.vis0_mask[9] = True
        assert not tracker.snapshot_skull_observation().vis0_mask[9]
        assert np.isnan(snapshot.xyz_3d[9]).all()
    finally:
        tracker.close()


def test_profile_retry_stops_on_ambiguous_crop():
    tracker = Nir25LiveTracker.__new__(Nir25LiveTracker)
    detector = _Face([ViewLandmarks2D.missing("fixture", multiple_faces=True)] * 2)
    tracker._profile_detectors = [detector, None]
    pose = ProfileAnchors2D({"nose_tip": (2., 269.)}, {"nose_tip": .9}, True)
    image = np.zeros((270, 480, 3), dtype=np.uint8)
    noise = np.random.default_rng(22).integers(0, 256, image.shape, dtype=np.uint8)
    for empty in (image, noise):
        assert not tracker._recover_profile(0, empty, pose).detected
    assert not detector.rois
    image[:, :240] = 100
    assert tracker._recover_profile(0, image, pose).multiple_faces
    assert len(detector.rois) == 1
    x0, y0, x1, y1 = detector.rois[0]
    assert 0 <= x0 < x1 <= 480 and 0 <= y0 < y1 <= 270
    assert x1 - x0 == y1 - y0


def test_eye_diagnostic_matches_native_c_gate(tmp_path, cli):
    cal = nominal_calibration()
    images, face, pose, _ = _scene(cal)
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face, pose=pose)
    try:
        views = [tracker._observations(i, image) for i, image in enumerate(images)]
        # Rectified pair with unequal focal lengths. The old sum of norms
        # incorrectly reported the second point below the 4 px threshold.
        ratio = cal.cam1.K[1, 1] / cal.cam0.K[1, 1]
        views[1].points[:2, 1] += np.array([3.8, 4.2]) * np.hypot(1, ratio) / cal.cam1.resolution[1]
        views[0].glare[2] = .4
        views[1].points[3, 0] = 1.
        stats = tracker._epipolar_stats(views)
        assert stats["eye_px"] == [3.8, 4.2, None, None]
        _, sources, *_ = tracker._evaluate(
            views, 1, (1000000, 1000700), time.monotonic(),
            (cal.cam0.resolution, cal.cam1.resolution), 7, 25.)
        assert (sources[:4] == PointSource.TRIANGULATED).tolist() == [True, False, False, False]
    finally:
        tracker.close()


@pytest.mark.parametrize("format_", ["none", "dvsc", "json"])
def test_live_tracker_end_to_end(tmp_path, cli, format_):
    path = tmp_path / "stereo.json"
    calibration = nominal_calibration()
    if format_ == "dvsc":
        save_calibration_bin(calibration, path.with_suffix(".dvsc"))
    elif format_ == "json":
        save_calibration(calibration, path)
    images, face, pose, skull = _scene(calibration)
    tracker = Nir25LiveTracker(path, executable=cli, face=face, pose=pose)
    try:
        for seq in range(1, 6):
            now = time.monotonic()
            t0 = 1_000_000 + seq * 34_000
            state = tracker.track(*images, seq=seq, timestamps_us=(t0,t0+700),
                                  received_at=now, fps=30, target_id=7)
        assert state["calibration_mode"] == ("nominal_preview" if format_ == "none" else "measured")
        assert state["safety"]["cutoff_laser"] is True
        assert state["tracking_state"] == "LOCKED"
        assert state["diag"]["eye_sources"] == ["TRIANGULATED"] * 4
        assert state["diag"]["failure"] is None
        assert state["reacquire_progress"] == {"clean_frames": 5, "required_frames": 5}
        assert state["baseline_mm"] == calibration.baseline_mm
        assert state["personal_profile"] is None
        assert state["safety"]["calibration_valid"] is (format_ != "none")
        assert state["safety"]["interlock_verified"] is False
        assert "INVALID_CALIBRATION" in state["safety"]["cutoff_reasons_list"]
        assert all(state["points_mm"])
        point = state["points_mm"][13]
        np.testing.assert_allclose(point["xyz_cam0_mm"], skull[13], atol=.01)
        assert point["source"] == "TRIANGULATED"
        assert state["safety"]["skull_common_count"] >= 15
        assert state["safety"]["eye_safe_radius_mm"] > 25
        assert face.rois[:2] == [None, None] and all(face.rois[2:])
        for view in ("cam0_overlay", "cam1_overlay"):
            assert state[view]["render_mode"] == "LIVE"
            assert all(state[view]["points"])
            for i in range(15, 19):
                assert state[view]["points"][i]["source"] == "TEMPLATE_FILLED"
            assert all(len(sphere) == 48 for sphere in state[view]["eye_spheres"])
            assert len(state[view]["eye_spheres"]) == 2
            assert len(state[view]["target"]) == 2

        u, v = face.views[0].points_px[280].astype(int)
        images[0][v-2:v+3, u-2:u+3, 2] = 255
        state = tracker.track(*images, seq=6, timestamps_us=(t0+34_000,t0+34_700),
                              received_at=time.monotonic(), fps=30, target_id=7)
        assert state["cam0_overlay"]["points"][13]["glare_weight"] == 0
        assert state["points_mm"][13]["source"] == "TEMPLATE_FILLED"
    finally:
        tracker.close()


def test_roi_loss_and_profile_fallback(tmp_path, cli):
    images, face, pose, _ = _scene(nominal_calibration())
    profile = []
    for face_view, pose_view in zip(face.views, pose.views):
        points = dict(pose_view.points_px)
        points.update({name: face_view.points_px[FACE_INDICES[i]] for i, name in PROFILE_POINTS.items()})
        profile.append(ProfileAnchors2D(points, dict.fromkeys(points, 1.), True))
    tracker = Nir25LiveTracker(tmp_path/"stereo.json", executable=cli, face=face, pose=_Pose(profile))
    try:
        for seq in range(1, 6):
            timestamp = 1_000_000 + seq * 34_000
            tracker.track(*images, seq=seq, timestamps_us=(timestamp, timestamp+700),
                          received_at=time.monotonic(), fps=30)
        face.rois.clear()
        face.views = [ViewLandmarks2D.missing("fixture")] * 2
        state = tracker.track(*images, seq=6, timestamps_us=(1_204_000,1_204_700),
                              received_at=time.monotonic(), fps=30)
        assert face.rois[0] is not None and face.rois[1] is None
        assert face.rois[2] is not None and face.rois[3] is None
        assert state["tracking_state"] == "OCCLUDED_SAFE_STOP"
        assert state["occlusion_reason"] == "DETECTOR_SOURCE_SWITCH"
        assert state["diag"]["failure"] == "face_missing"
        assert state["diag"]["eye_sources"] == [None] * 4
        assert state["safety"]["skull_common_count"] == 0
        assert state["cam0_overlay"]["points"] == state["cam1_overlay"]["points"] == []
        assert state["target"]["valid"] is False
    finally:
        tracker.close()


def test_personal_template_cli_negotiation(tmp_path, cli):
    images, face, pose, skull = _scene(nominal_calibration())
    skull[15:, 0] *= 1.10
    enroll_personal_skull([skull], [np.ones(19, bool)], subject_id="test",
                          output_root=tmp_path)
    template = tmp_path / "profiles/test/skull_template.json"
    help_result = subprocess.run([cli, "--help"], capture_output=True)
    supports_template = b"--template" in help_result.stdout + help_result.stderr
    tracker = Nir25LiveTracker(tmp_path / "stereo.json", executable=cli, face=face,
                               pose=pose, template_path=template)
    try:
        for seq in range(1, 6):
            ts = 1_000_000 + 34_000 * seq
            state = tracker.track(*images, seq=seq, timestamps_us=(ts, ts + 700),
                                  received_at=time.monotonic(), fps=30)
        assert state["tracking_state"] == "LOCKED"
        if supports_template:
            assert state["personal_profile"] == {
                "subject_id": "test", "frames_used": 1, "template_path": str(template),
            }
            np.testing.assert_allclose(state["points_mm"][16]["xyz_cam0_mm"], skull[16], atol=.01)
        else:
            assert state["personal_profile"] is None
            assert abs(state["points_mm"][16]["xyz_cam0_mm"][0] - skull[16, 0]) > 5.
    finally:
        tracker.close()


def test_nir25_http_with_latest_pair(tmp_path, cli, monkeypatch):
    import dualvision.web_studio as studio

    images, face, pose, _ = _scene(nominal_calibration())

    class Source:
        seq = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def capture_pair(self, max_sync_ms):
            self.seq += 1
            time.sleep(.034)
            ts = time.monotonic() * 1000
            frames = [CameraFrame(f"cam{i}", image, ts + i*.7, self.seq, {})
                      for i, image in enumerate(images)]
            return StereoFramePair(self.seq, *frames, .7, "fixture")

    def tracker(path):
        instance = Nir25LiveTracker(path, executable=cli, face=face, pose=pose)
        # The fixture models operate on resized frames, while the captured fixture
        # has the same known optical geometry as the nominal native images.
        track = instance.track
        def with_native_size(*args, **kwargs):
            kwargs.pop("native_sizes")
            return track(*args, **kwargs)
        instance.track = with_native_size
        return instance

    monkeypatch.setattr(studio, "Nir25LiveTracker", tracker)
    session = StudioSession(source_factory=Source, calib_path=tmp_path/"stereo.json")
    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(route, payload=None):
        kwargs = {} if payload is None else dict(data=json.dumps(payload).encode(), method="POST")
        with urlopen(Request(url + "api/live/" + route, **kwargs), timeout=5) as response:
            return json.load(response)

    try:
        assert request("nir25")["safety"]["cutoff_laser"]
        with pytest.raises(HTTPError, match="400"):
            request("nir25/config", {"target_id": 10})
        assert request("nir25/config", {"target_id": 7, "spot_reff_mm": 15})["config"]["target_id"] == 7
        assert request("start", {"max_duration_s": 8})["running"]
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            state = request("nir25")
            assert "error" not in state, state.get("error")
            if state["tracking_state"] == "LOCKED":
                break
            time.sleep(.05)
        assert state["seq"] > 0
        assert state["target_id"] == 7
        assert state["safety"]["eye_safe_radius_mm"] >= 27
        assert state["safety"]["cutoff_laser"] is True
        previous_seq = state["seq"]
        assert request("nir25/config", {"target_id": 3, "smoothing": "fast", "reset": True})["config"]["smoothing"] == "fast"
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            state = request("nir25")
            if state["seq"] > previous_seq and state.get("target_id") == 3:
                break
            time.sleep(.05)
        assert state["seq"] > previous_seq and state["target_id"] == 3
        assert not request("stop", {})["running"]
        assert request("nir25")["seq"] == 0
    finally:
        server.shutdown()
        server.server_close()
        session.close()
        thread.join()
