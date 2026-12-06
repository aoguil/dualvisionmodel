"""Native C99 coverage for personal-template eye protection at wide yaw."""

from dataclasses import replace

import numpy as np
import pytest

from dualvision import spec_25pt as spec
from test_nir25_safety_adversarial import (
    NECK,
    Reason,
    Source,
    StereoFixture,
    Target,
    bits,
    cli,
    cos_limit,
    edit_obs,
    evaluate,
    hide,
    personal_template,
    skull,
    stereo,
    with_beam,
    yaw,
)


def profile_frame(stereo, skull, angle, anchor_count=8, *, target=Target.NECK_FRONT,
                  degenerate=False):
    pose = yaw(angle) @ np.diag([1, -1, -1])
    head = skull @ pose.T + [10, 0, 650]
    near, alar, mouth, cheek = ((0, 7, 9, 13) if angle > 0 else (2, 8, 10, 14))
    anchors = [near, near + 1, 4, 5, 6, alar, mouth, cheek][:anchor_count]
    if degenerate:
        head[anchors] = np.column_stack((np.linspace(-30, 30, anchor_count),
                                        np.zeros(anchor_count), np.full(anchor_count, 650)))
    frame = stereo.frame(np.vstack((head, NECK)), target)
    hidden = set(range(spec.SKULL_COUNT)) - set(anchors)
    return hide(hide(frame, "cam0", hidden), "cam1", hidden), head, pose, 2 - near


def base_radius(frame):
    gate = frame.gate
    age_s = (gate.eval_timestamp_us - frame.cam0.timestamp_us) / 1_000_000
    return spec.EYE_BASE_RADIUS_MM + gate.spot_reff_mm + (
        gate.head_speed_mm_s * (age_s + gate.post_eval_delay_s)
    )


def eye_centers(result):
    return np.array([result.safety.left_eye_center_cam0_mm,
                     result.safety.right_eye_center_cam0_mm])


def grazing_frame(frame, eyes, eye_index, radius):
    eye = eyes[eye_index]
    # Offset away from the other eye in the plane perpendicular to the ray.
    outward = eye[:2] - eyes[1 - eye_index, :2]
    origin = np.r_[eye[:2] + radius * outward / np.linalg.norm(outward), 0]
    return with_beam(frame, origin, [0, 0, 1])


@pytest.mark.parametrize(("angle", "anchor_count"),
                         [(-70, 8), (-60, 7), (60, 7), (70, 8), (70, 6)])
def test_profile_metric_fit_and_grazing_ray(cli, skull, personal_template, tmp_path,
                                           angle, anchor_count):
    stereo = StereoFixture(tmp_path / "profile.dvsc")
    stereo.K = (stereo.K[0], stereo.K[0])
    stereo.dist = (np.zeros(5), np.zeros(5))
    stereo.R, stereo.T = np.eye(3), np.array([-45.0, 0, 0])
    stereo.crc = stereo.write_calibration()
    frame, head, pose, far = profile_frame(stereo, skull, angle, anchor_count)
    # Opposite horizontal displacements perturb depth while preserving epipolar alignment.
    for cam, sign in (("cam0", 1), ("cam1", -1)):
        frame = edit_obs(frame, cam, [4], lambda obs: replace(obs, u_px=obs.u_px + sign * 0.3))
    result = evaluate(cli, stereo, frame, template=personal_template)
    generic = evaluate(cli, stereo, frame)
    safety = result.safety
    assert safety.skull_common_count == anchor_count
    assert safety.reproj_valid
    assert 0 < safety.reproj_rmse_px < min(4, generic.safety.reproj_rmse_px)
    assert safety.eye_spheres_valid
    assert safety.guidance_flags & spec.GuidanceFlag.PROFILE_MODEL_EYE
    radius = base_radius(frame)
    assert safety.eye_safe_radius_mm == radius + max(8, 2.5 * safety.reproj_rmse_px)
    for i in (far, far + 1):
        assert result.points[i].source == Source.TEMPLATE_FILLED
        np.testing.assert_allclose(result.points[i].xyz_cam0_mm, head[i], atol=1.5)
    far_corners = np.array([result.points[i].xyz_cam0_mm for i in (far, far + 1)])
    assert np.linalg.norm(far_corners[1] - far_corners[0]) == pytest.approx(
        np.linalg.norm(skull[far + 1] - skull[far]), abs=1e-10, rel=0
    )
    near = 2 - far
    assert all(result.points[i].source == Source.TRIANGULATED for i in (near, near + 1))
    expected_eyes = head[:4].reshape(2, 2, 3).mean(axis=1) - 13 * pose[:, 2]
    eyes = eye_centers(result)
    np.testing.assert_allclose(eyes, expected_eyes, atol=1.5)

    guarded = grazing_frame(frame, eyes, far // 2, radius + 5)
    guarded_safety = evaluate(cli, stereo, guarded, template=personal_template).safety
    assert guarded_safety.cutoff_laser
    assert guarded_safety.cutoff_reasons & Reason.EYE_SPHERE_INTRUSION
    near_graze = grazing_frame(frame, eyes, near // 2, radius + 5)
    near_safety = evaluate(cli, stereo, near_graze, template=personal_template).safety
    assert not near_safety.cutoff_reasons & Reason.EYE_SPHERE_INTRUSION


def test_frontal_personal_template_keeps_base_radius(cli, stereo, skull, personal_template):
    head = skull @ np.diag([1, -1, -1]) + [0, 0, 650]
    frame = stereo.frame(np.vstack((head, NECK)))
    result = evaluate(cli, stereo, frame, template=personal_template)
    assert all(point.source == Source.TRIANGULATED for point in result.points[:4])
    assert result.safety.eye_spheres_valid
    assert not result.safety.guidance_flags & spec.GuidanceFlag.PROFILE_MODEL_EYE
    assert bits(result.safety.eye_safe_radius_mm) == bits(base_radius(frame))


def test_generic_profile_keeps_legacy_radius_bits_and_grazing_rule(cli, stereo, skull):
    frame, _, _, far = profile_frame(stereo, skull, -70)
    result = evaluate(cli, stereo, frame)
    safety = result.safety
    assert result.points[far].source == Source.TEMPLATE_FILLED
    assert safety.eye_spheres_valid
    assert not safety.guidance_flags & spec.GuidanceFlag.PROFILE_MODEL_EYE
    radius = base_radius(frame)
    assert bits(safety.eye_safe_radius_mm) == bits(radius)
    for clearance, expected in ((-1, True), (5, False)):
        grazing = grazing_frame(frame, eye_centers(result), far // 2, radius + clearance)
        actual = evaluate(cli, stereo, grazing).safety.cutoff_reasons
        assert bool(actual & Reason.EYE_SPHERE_INTRUSION) == expected


@pytest.mark.parametrize(("target", "angle"),
                         [(Target.NASOLABIAL_LEFT, 70), (Target.NASOLABIAL_RIGHT, -70)])
def test_nasolabial_clearance_uses_projected_eye_radius(cli, stereo, skull, personal_template,
                                                        target, angle):
    frame, _, pose, far = profile_frame(stereo, skull, angle, target=target)
    frame = replace(frame, gate=replace(frame.gate, spot_reff_mm=25))
    result = evaluate(cli, stereo, frame, template=personal_template)
    legacy = evaluate(cli, stereo, frame)
    assert legacy.target.valid and result.target.valid
    up = pose[:, 1]
    eye_y = eye_centers(result) @ up
    eye_y[far // 2] -= result.safety.eye_safe_radius_mm - base_radius(frame)
    gate = frame.gate
    ceiling = (min(eye_y) - base_radius(frame) - gate.eyelid_clearance_mm
               - gate.spot_reff_mm * (1 / cos_limit() - 1))
    assert np.dot(up, result.target.center_cam0_mm) == pytest.approx(ceiling)
    assert np.dot(up, legacy.target.center_cam0_mm) > ceiling


@pytest.mark.parametrize(("case", "reason"), [
    ("three", Reason.TOO_FEW_SKULL_POINTS),
    ("collinear", Reason.INVALID_SKULL_FIT),
    ("high_rmse", Reason.REPROJ_RMSE_TOO_HIGH),
])
def test_unreliable_profile_fails_closed(cli, stereo, skull, personal_template, case, reason):
    frame, _, _, far = profile_frame(stereo, skull, 70, 3 if case == "three" else 8,
                                     degenerate=case == "collinear")
    if case == "high_rmse":
        frame, *_ = profile_frame(stereo, skull * [1.8, 0.75, 1.0], 70)
    result = evaluate(cli, stereo, frame, template=personal_template)
    safety = result.safety
    assert safety.cutoff_laser
    assert safety.cutoff_reasons & reason
    assert not safety.eye_spheres_valid
    assert not safety.guidance_flags & spec.GuidanceFlag.PROFILE_MODEL_EYE
    assert all(result.points[i].source == Source.MISSING for i in (far, far + 1))
    if case == "high_rmse":
        assert safety.reproj_valid and safety.reproj_rmse_px > 4
