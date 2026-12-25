import hashlib
from pathlib import Path
import stat
import sys
from time import perf_counter_ns
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dualvision.face_identity import (
    BuiltinLbpHogEmbedder,
    FaceEmbedder,
    FaceIdentityMatcher,
    FaceIdentitySample,
    OnnxFaceEmbedder,
    align_face_crop,
    enroll_face_identity,
    extract_geometry_signature,
    geometry_similarity,
    list_face_identities,
    load_face_identity,
)


def _face(person=0, yaw=0.0, exposure=0.0):
    # Anatomical left is camera-right. All 15 points are observed.
    points = np.array([
        [68, 51.5], [79, 51.5], [44, 51.7], [33, 51.7], [56, 56],
        [56, 64], [56, 71.7], [63, 76], [49, 76], [70.7, 92.2],
        [41.5, 92.4], [56, 86], [56, 105], [82, 77], [30, 77],
    ], dtype=np.float32)
    if person:
        points[[0, 2], 0] += [-4, 4]
        points[[1, 3], 0] += [4, -4]
        points[[7, 8], 0] += [7, -7]
        points[[13, 14], 0] += [9, -9]
        points[[4, 11, 12], 1] -= [6, 8, 3]
    yy, xx = np.mgrid[:112, :112]
    if person:
        texture = 120 + 30 * np.cos(yy * (0.35 + person * 0.01)) + 12 * np.cos(xx * 0.07)
    else:
        texture = 120 + 30 * np.cos(xx * 0.36) + 12 * np.cos(yy * 0.07)
    gray = texture.astype(np.uint8)
    for point in [points[:2].mean(0), points[2:4].mean(0)]:
        cv2.ellipse(gray, tuple(np.rint(point).astype(int)), (8, 4), 0, 0, 360, 60, -1)
    cv2.ellipse(gray, (56, 72), (6, 5), 0, 0, 360, 155, -1)
    cv2.ellipse(gray, (56, 92), (15, 3), 0, 0, 360, 65, -1)
    if yaw:
        cos_yaw = np.cos(np.deg2rad(yaw))
        shift = 56 * (1 - cos_yaw)
        gray = cv2.warpAffine(gray, np.array([[cos_yaw, 0, shift], [0, 1, 0]]),
                              (112, 112), borderMode=cv2.BORDER_REFLECT_101)
        points[:, 0] = points[:, 0] * cos_yaw + shift
        points[6, 0] += 12 * np.sin(np.deg2rad(yaw))
    if exposure:
        gamma_adjusted = (gray.astype(np.float32) / 255) ** (1 + exposure) * 255
        gray = np.clip((gamma_adjusted - 127.5) * (1 + exposure) + 127.5, 0, 255).astype(np.uint8)
    return FaceIdentitySample(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), points, np.ones(15, dtype=bool), yaw)


def _observe(matcher, sample, time, **kwargs):
    return matcher.observe(sample.image_bgr, sample.points_15_px, sample.valid_mask,
                           timestamp=time, yaw_deg=sample.yaw_deg, **kwargs)


def _activate(matcher, sample):
    assert _observe(matcher, sample, 0).state == "VERIFYING"
    assert _observe(matcher, sample, 0.12).state == "VERIFYING"
    result = _observe(matcher, sample, 0.25)
    assert result.state == "RECOGNIZED"
    return result


@pytest.mark.parametrize("exposure", [-0.4, 0.4])
def test_same_person_recognizes_after_pose_and_exposure_change(tmp_path, exposure):
    enroll_face_identity("alice", [_face()], tmp_path)
    matcher = FaceIdentityMatcher(tmp_path)
    assert _observe(matcher, _face(), 0).state == "VERIFYING"
    assert _observe(matcher, _face(yaw=11, exposure=exposure), 0.125).state == "VERIFYING"
    assert _observe(matcher, _face(yaw=11, exposure=exposure), 0.125).state == "VERIFYING"
    result = _observe(matcher, _face(yaw=-12, exposure=exposure), 0.25)
    assert result.state == "RECOGNIZED"
    assert result.confidence > 0.90
    assert result.should_switch and not result.should_unload
    assert result.recommended_subject_id == "alice"
    assert result.to_dict()["active_subject_id"] == "alice"


def test_impostor_never_activates(tmp_path):
    enroll_face_identity("alice", [_face()], tmp_path)
    matcher = FaceIdentityMatcher(tmp_path)
    for time in (0.0, 0.2, 0.4, 0.6):
        result = _observe(matcher, _face(1), time)
        assert result.state == "UNKNOWN_FACE"
        assert result.recommended_subject_id is None
    matcher = FaceIdentityMatcher(tmp_path)
    _activate(matcher, _face())
    # Reused timestamps cannot advance activation but still trigger safety drops.
    result = _observe(matcher, _face(1), 0.25)
    assert result.state == "MISMATCH" and result.should_unload


@pytest.mark.parametrize("mismatch_frames", [1, 2])
def test_active_person_switch_safety_drop(tmp_path, mismatch_frames):
    enroll_face_identity("alice", [_face()], tmp_path)
    enroll_face_identity("bob", [_face(1)], tmp_path)
    matcher = FaceIdentityMatcher(tmp_path, mismatch_frames=mismatch_frames)
    _activate(matcher, _face())
    result = _observe(matcher, _face(1), 0.30)
    assert result.state == "MISMATCH"
    if mismatch_frames == 2:
        assert not result.should_unload
        assert not _observe(matcher, _face(1), 0.30).should_unload
        result = _observe(matcher, _face(1), 0.35)
    assert result.should_unload and not result.should_switch
    assert result.active_subject_id is None
    assert result.message == "检测到新面孔，已切回安全模式"
    assert _observe(matcher, _face(1), 0.40).state == "VERIFYING"


@pytest.mark.parametrize("occlusion", [False, True])
def test_multi_face_or_occlusion_unloads(tmp_path, occlusion):
    face = _face()
    enroll_face_identity("alice", [face], tmp_path)
    matcher = FaceIdentityMatcher(tmp_path)
    _activate(matcher, face)
    if occlusion:
        face.valid_mask[6] = False
    result = _observe(matcher, face, 0.30, multi_face=not occlusion)
    assert result.state == "AMBIGUOUS"
    assert result.should_unload


def test_pinned_verifies_and_corrupt_profile_is_skipped(tmp_path):
    enroll_face_identity("alice", [_face()], tmp_path)
    enroll_face_identity("bob", [_face(1)], tmp_path)
    broken = tmp_path / "profiles" / "broken"
    broken.mkdir()
    (broken / "faceid.json").write_text('{"invalid":[]}')
    matcher = FaceIdentityMatcher(tmp_path, pinned_subject_id="alice", auto_recognize=False)
    _activate(matcher, _face())
    assert _observe(matcher, _face(1), 0.3).should_unload
    assert _observe(matcher, _face(1), 0.5).state == "UNKNOWN_FACE"
    assert [profile["subject_id"] for profile in list_face_identities(tmp_path)] == ["alice", "bob"]


def test_runner_up_margin_applies_to_pinned_selection(tmp_path):
    for subject in ("alice", "bob"):
        enroll_face_identity(subject, [_face()], tmp_path)
    matcher = FaceIdentityMatcher(tmp_path, pinned_subject_id="alice")
    for time in (0.0, 0.2, 0.4):
        result = _observe(matcher, _face(), time)
        assert result.state == "AMBIGUOUS" and result.should_unload


def test_geometry_scale_mask_and_stereo():
    face = _face()
    xyz = np.column_stack((face.points_15_px, np.zeros(15)))
    signature, mask = extract_geometry_signature(face.points_15_px, face.valid_mask, xyz_3d=xyz)
    face.valid_mask[7] = False
    scaled, scaled_mask = extract_geometry_signature(face.points_15_px * 3 + 72, face.valid_mask)
    assert mask[-2:].all() and not scaled_mask[-2:].any()
    assert not scaled_mask[3]
    assert geometry_similarity(signature, mask, scaled, scaled_mask) == pytest.approx(1)
    changed = signature.copy()
    changed[-2:] += 3.5
    stereo_only = np.arange(len(mask)) >= len(mask) - 2
    assert geometry_similarity(signature, stereo_only, changed, stereo_only) == pytest.approx(np.exp(-0.5))


def test_persistence_binding_permissions_and_pose_cap(tmp_path):
    directory = tmp_path / "profiles" / "alice"
    directory.mkdir(parents=True)
    skull = directory / "skull_template.json"
    skull.write_text("{}")
    faces = [_face(yaw=yaw) for yaw in (0, 25, -25, 61)]
    profile = enroll_face_identity("alice", faces * 8, tmp_path)
    assert {pose: len(vectors) for pose, vectors in profile["pose_buckets"].items()} == {
        "front": 6, "left": 6, "right": 6,
    }
    assert stat.S_IMODE((directory / "faceid.json").stat().st_mode) == 0o600
    assert load_face_identity(tmp_path, "alice") == profile
    skull.write_text('{"changed":true}')
    assert load_face_identity(tmp_path, "alice") is None


@pytest.mark.parametrize("sface", [False, True])
def test_onnx_discovery_preprocessing_and_builtin_fallback(tmp_path, monkeypatch, sface):
    fallback = OnnxFaceEmbedder(models_dir=tmp_path)
    assert isinstance(fallback, FaceEmbedder)
    assert fallback.backend_id == BuiltinLbpHogEmbedder.backend_id
    model = tmp_path / ("face_recognition_sface.onnx" if sface else "mobilefacenet.onnx")
    model.write_bytes(b"local-test-model")
    tensors = []

    class Session:
        def __init__(self, path, providers):
            assert Path(path) == model
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="crop")]

        def run(self, outputs, inputs):
            tensors.append(inputs["crop"])
            return [np.array([[3.0, 4.0]], dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=Session))
    backend = OnnxFaceEmbedder(models_dir=tmp_path)
    crop = np.full((112, 112, 3), [1, 128, 255], dtype=np.uint8)
    embedding = backend.embed(crop)
    assert backend.fingerprint == hashlib.sha256(model.read_bytes()).hexdigest()
    assert tensors[-1].shape == (1, 3, 112, 112)
    rgb = np.array([255, 128, 1])
    np.testing.assert_allclose(tensors[-1][0, :, 0, 0], rgb if sface else (rgb - 127.5) / 128)
    assert embedding.dtype == np.float32
    np.testing.assert_allclose(embedding, [0.6, 0.8])


def test_alignment_rejects_high_residual():
    face = _face()
    face.points_15_px[6] += [27, -12]
    assert align_face_crop(face.image_bgr, face.points_15_px) is None


def test_warmed_observe_p95_against_32_profiles(tmp_path):
    for person in range(32):
        views = [_face(person, yaw=yaw) for yaw in (0, 25, -25)]
        profile = enroll_face_identity(f"subject_{person}", views * 6, tmp_path)
        assert all(len(bucket) == 6 for bucket in profile["pose_buckets"].values())
    assert len(list_face_identities(tmp_path)) == 32
    matcher = FaceIdentityMatcher(tmp_path)
    sample = _face()
    for index in range(20):
        _observe(matcher, sample, index * 0.02)
    timings_ms = []
    for index in range(250):
        start = perf_counter_ns()
        _observe(matcher, sample, 1 + index * 0.02)
        timings_ms.append((perf_counter_ns() - start) / 1_000_000)
    p95_ms = float(np.percentile(timings_ms, 95))
    print(f"32-profile warmed observe p95: {p95_ms:.3f} ms")
    assert p95_ms < 5

    crop, _ = align_face_crop(sample.image_bgr, sample.points_15_px)
    embedding_timings_ms = []
    for _ in range(250):
        start = perf_counter_ns()
        matcher.embedder.embed(crop)
        embedding_timings_ms.append((perf_counter_ns() - start) / 1_000_000)
    print(f"Builtin warmed embedding p95: {np.percentile(embedding_timings_ms, 95):.3f} ms")
