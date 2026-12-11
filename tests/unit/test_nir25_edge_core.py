"""Offline interoperability and safety gates for the RV1126B NI25 core."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
import pytest
from scipy.optimize import least_squares

from dualvision import spec_25pt as spec
from dualvision.nir25_live import FACE_INDICES

ROOT = Path(__file__).resolve().parents[2]
EDGE = ROOT / "edge"
CORE = EDGE / "nir25"
HEADER = struct.Struct("<4sIIII")
RESULT_SAFETY = struct.Struct("<?IIB?d?7d?d")
IDENTITY = np.eye(3)
NECK = np.array([
    [0, 170, 580], [0, 110, 560], [35, 120, 565], [-35, 120, 565],
    [55, 185, 585], [-55, 185, 585],
])
MISSING = spec.Observation2D(0, 0, 0, 0)
Reason = spec.CutoffReason
Source = spec.PointSource
Target = spec.TargetId


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    build = tmp_path_factory.mktemp("nir25-build")
    subprocess.run(["make", "-C", str(EDGE), f"BUILD_DIR={build}", "all"], check=True)
    return build / "host/rv1126b_nir25_cli"


def test_build_architecture_cpp_and_native_latency(cli, tmp_path):
    arm = cli.parents[1] / "rv1126b/rv1126b_nir25_cli"
    header = arm.read_bytes()[:52]
    assert header[:7] == b"\x7fELF\x01\x01\x01"
    assert struct.unpack_from("<H", header, 18)[0] == 40  # EM_ARM
    assert struct.unpack_from("<I", header, 36)[0] & 0x400  # hard-float ABI

    cpp = tmp_path / "cpp"
    subprocess.run([
        "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-x", "c++",
        "-I", str(EDGE), *map(str, sorted(CORE.glob("*.c"))), "-lm", "-o", str(cpp),
    ], check=True)
    for binary in (cli, cpp):
        bench = json.loads(subprocess.check_output([binary, "--bench", "2000"]))
        assert bench["iterations"] == 2000
        assert 0 < bench["min_ns"] <= bench["mean_ns"] < 2_000_000
        assert bench["mean_ns"] <= bench["max_ns"]


@pytest.fixture(scope="module")
def skull():
    rows = re.findall(r"^    \{([^{}]+)\}, /\* P\d+ \*/", (CORE / "nir25_skull_template.h").read_text(), re.M)
    return np.array([[float(x) for x in row.split(",")] for row in rows])


def test_template_reproducibility_and_anatomical_frame(skull, tmp_path):
    generated = tmp_path / "nir25_skull_template.h"
    subprocess.run([sys.executable, CORE / "gen_skull_template.py", "--output", generated], check=True)
    assert generated.read_bytes() == (CORE / generated.name).read_bytes()
    assert skull.shape == (19, 3)
    np.testing.assert_array_equal(skull[4], [0, 0, 0])
    assert skull[6, 2] > 0
    left = skull[[0, 1, 7, 9, 13, 15, 16]]
    right = skull[[2, 3, 8, 10, 14, 17, 18]]
    assert (left[:, 0] > 0).all() and (right[:, 0] < 0).all()
    np.testing.assert_allclose(left, right * [-1, 1, 1], atol=0.1)
    assert 65 < np.linalg.norm(skull[1] - skull[3]) < 115
    assert 70 < np.linalg.norm(skull[12]) < 130
    np.testing.assert_allclose(skull[:2].mean(0)[1:], skull[2:4].mean(0)[1:], atol=0.1)
    assert skull[12, 1] < 0 and abs(skull[12, 2]) < 1e-9

    with np.load(ROOT / "assets/models/ict_head_neck_basis.npz") as mesh:
        vertices = mesh["v_template_mm"]
        ids = list(FACE_INDICES)
        triangles = mesh["faces"][mesh["mp468_tri_idx"][ids]]
        face = np.einsum("ij,ijk->ik", mesh["mp468_bary"][ids], vertices[triangles].astype(float))
    face -= face[4].copy()
    x = face[:2].mean(0) - face[2:4].mean(0)
    x /= np.linalg.norm(x)
    y = -face[12] + x * (x @ face[12])
    y /= np.linalg.norm(y)
    expected = face @ np.array([x, y, np.cross(x, y)]).T
    expected[12, 0] = 0  # The ICT chin is just over the centerline tolerance.
    np.testing.assert_allclose(skull[:15], expected, atol=0.1)


def yaw(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rodrigues(w):
    """Rotation matrix from an axis-angle vector, as update_pose() applies it."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta)*kx + (1 - np.cos(theta))*(kx @ kx)


def similarity_fit(template, observed):
    """Umeyama similarity fit mirroring fit_skull() (scale + rotation)."""
    sc, pc = template - template.mean(0), observed - observed.mean(0)
    u, singular, vh = np.linalg.svd(pc.T @ sc)
    correction = np.diag([1, 1, np.linalg.det(u @ vh)])
    scale = float(singular @ np.diag(correction)) / np.sum(sc**2)
    rotation = u @ correction @ vh
    return (scale*sc) @ rotation.T + observed.mean(0), rotation


def refine_metric_pose(stereo, template, observed, uv, axes0, weights=None):
    """NumPy mirror of refine_metric_skull()'s rigid metric Gauss-Newton fit.

    weights=None is the legacy unweighted L2 objective; passing the anatomical
    weights reproduces the Huber quadratic branch when every residual is
    inside the 4 px knee.
    """
    centered = template - template.mean(0)
    center0 = observed.mean(0)
    rows = np.ones(len(template)) if weights is None else np.asarray(weights, dtype=float)

    def residuals(p):
        rotation = rodrigues(p[:3]) @ axes0
        points = center0 + p[3:] + centered @ rotation.T
        scale = np.sqrt(np.repeat(rows, 2))
        return np.concatenate([scale*(stereo.project(points, cam) - uv[cam]).ravel()
                               for cam in range(2)])

    fit = least_squares(residuals, np.zeros(6), method="lm",
                        xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=3000)
    rotation = rodrigues(fit.x[:3]) @ axes0
    return center0 + fit.x[3:], rotation, np.sqrt(np.mean(fit.fun**2))


def eye_centers(observed, rotation):
    """Eye-sphere centers from the triangulated canthi and the fitted axes."""
    recess = 13*rotation[:, 2]
    return np.array([observed[:2].mean(0) - recess, observed[2:4].mean(0) - recess])


class StereoFixture:
    def __init__(self, path):
        self.path = path
        self.K = (
            np.array([[822, 2, 642], [0, 800, 370], [0, 0, 1.]]),
            np.array([[1194, 0, 944], [0, 1220, 532], [0, 0, 1.]]),
        )
        self.dist = (
            np.array([0.04, -0.018, 0.001, -0.002, 0.003]),
            np.array([-0.08, 0.03, -0.002, 0.001, -0.001]),
        )
        self.R, self.T = yaw(3), np.array([-72, 2, 1.])
        self.dims = ((1280, 720), (1920, 1080))
        self.crc = self.write_calibration()

    def write_calibration(self, *, path=None, rotation=None, fundamental=None, distortion=None):
        r = self.R if rotation is None else rotation
        x, y, z = self.T
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        f = np.linalg.inv(self.K[1]).T @ cross @ r @ np.linalg.inv(self.K[0])
        if fundamental is not None:
            f = fundamental
        d0 = self.dist[0] if distortion is None else distortion
        payload = b"".join(np.asarray(a, dtype="<f8").tobytes()
                           for a in (self.K[0], d0, self.K[1], self.dist[1], r, self.T, f))
        crc = zlib.crc32(payload)
        data = struct.pack("<4s6I", b"DVSC", 1, *self.dims[0], *self.dims[1], crc)
        (path or self.path).write_bytes(data + payload)
        return crc

    def project(self, xyz, cam):
        p = xyz if cam == 0 else xyz @ self.R.T + self.T
        x, y = (p[..., :2] / p[..., 2:]).T
        k1, k2, p1, p2, k3 = self.dist[cam]
        r2 = x*x + y*y
        radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
        distorted = np.stack((
            x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
            y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y,
            np.ones_like(x),
        ), axis=-1)
        return (distorted @ self.K[cam].T)[..., :2]

    def frame(self, points, target=Target.NECK_FRONT, *, frame_id=10):
        time = 1_000_000 + 1000*frame_id
        views = []
        for cam in range(2):
            uv = self.project(points, cam)
            obs = tuple(spec.Observation2D(*map(float, p), 0.95, 0.9) for p in uv)
            views.append(spec.ViewObservation(time + 10*cam, *self.dims[cam], obs))
        gate = spec.GateInput(time + 100, 50, 500, 0.5, 5, 20, 0.002, 2,
                              (0, 140, 0), (0, 0, 1))
        return spec.FrameInput(frame_id, self.crc, target, *views, gate)


@pytest.fixture
def stereo(tmp_path):
    return StereoFixture(tmp_path / "heterogeneous.dvsc")


@pytest.fixture
def points(skull):
    return np.vstack((skull @ np.diag([1.07, -1.07, -1.07]) + [0, 0, 500], NECK))


def encode(frame):
    payload = struct.pack("<IIB", frame.frame_id, frame.calibration_crc32, frame.target_id)
    for view in (frame.cam0, frame.cam1):
        payload += struct.pack("<QII", view.timestamp_us, view.width_px, view.height_px)
        payload += b"".join(struct.pack("<4d", o.u_px, o.v_px, o.confidence, o.glare_weight)
                            for o in view.points)
    g = frame.gate
    payload += struct.pack("<3Q11d", g.eval_timestamp_us, g.max_pair_skew_us, g.max_frame_age_us,
                           g.min_confidence, g.spot_reff_mm, g.head_speed_mm_s, g.post_eval_delay_s,
                           g.eyelid_clearance_mm, *g.beam_origin_cam0_mm, *g.beam_direction_cam0)
    assert len(payload) == spec.WIRE_INPUT_BYTES
    return HEADER.pack(spec.WIRE_MAGIC, spec.NIR25_CONTRACT_VERSION, spec.MessageKind.FRAME_INPUT,
                       len(payload), zlib.crc32(payload)) + payload


def decode(record):
    assert len(record) == spec.WIRE_HEADER_BYTES + spec.WIRE_RESULT_BYTES
    payload = record[HEADER.size:]
    assert HEADER.unpack_from(record) == (spec.WIRE_MAGIC, spec.NIR25_CONTRACT_VERSION,
                                         spec.MessageKind.FRAME_RESULT, len(payload), zlib.crc32(payload))
    frame_id, target_id = struct.unpack_from("<IB", payload)
    points = []
    offset = 5
    for _ in range(spec.POINT_COUNT):
        x, y, z, source = struct.unpack_from("<3dB", payload, offset)
        points.append(spec.SolvedPoint((x, y, z), Source(source)))
        offset += 25
    valid, *vectors = struct.unpack_from("<?6d", payload, offset)
    target = spec.TargetGeometry(valid, tuple(vectors[:3]), tuple(vectors[3:]))
    cutoff, mask, flags, count, reproj, rmse, eye_valid, *rest = RESULT_SAFETY.unpack_from(payload, offset + 49)
    assert offset + 49 + RESULT_SAFETY.size == len(payload)
    safety = spec.SafetyResult(cutoff, Reason(mask), spec.GuidanceFlag(flags), count, reproj, rmse,
                               eye_valid, tuple(rest[:3]), tuple(rest[3:6]), *rest[6:])
    assert safety.cutoff_laser == bool(safety.cutoff_reasons)
    return spec.FrameResult(frame_id, Target(target_id), tuple(points), target, safety)


def evaluate(cli, stereo, *frames, path=None):
    output = subprocess.check_output([cli, "--calib", path or stereo.path], input=b"".join(map(encode, frames)))
    size = spec.WIRE_HEADER_BYTES + spec.WIRE_RESULT_BYTES
    assert len(output) == len(frames)*size
    results = [decode(output[i:i + size]) for i in range(0, len(output), size)]
    return results[0] if len(results) == 1 else results


def edit_obs(frame, cam, indices, edit):
    view = getattr(frame, cam)
    slots = list(view.points)
    for i in indices:
        slots[i] = edit(slots[i])
    return replace(frame, **{cam: replace(view, points=tuple(slots))})


def hide(frame, cam, indices):
    return edit_obs(frame, cam, indices, lambda _: MISSING)


def check_reason(result, reason):
    assert result.safety.cutoff_laser
    assert result.safety.cutoff_reasons & reason


def test_clean_frame_and_json_wire_interoperability(cli, stereo, points):
    frame = stereo.frame(points)
    result = evaluate(cli, stereo, frame)
    assert result.frame_id == frame.frame_id and result.target_id == frame.target_id
    assert not result.safety.cutoff_laser
    assert result.safety.skull_common_count == 19
    assert result.safety.reproj_valid and result.safety.reproj_rmse_px < 1e-7
    assert result.safety.eye_spheres_valid and result.safety.incidence_valid
    assert [p.source for p in result.points] == [Source.TRIANGULATED]*25
    np.testing.assert_allclose([p.xyz_cam0_mm for p in result.points], points, atol=1e-6)
    np.testing.assert_allclose(result.safety.left_eye_center_cam0_mm,
                               points[:2].mean(0) + [0, 0, 13], atol=1e-6)
    np.testing.assert_allclose(result.safety.right_eye_center_cam0_mm,
                               points[2:4].mean(0) + [0, 0, 13], atol=1e-6)
    assert result.safety.eye_safe_radius_mm == pytest.approx(15 + 5 + 20*(0.002 + 100e-6))

    emitted = [frame, stereo.frame(points, frame_id=11)]
    messages = [dict(payload=asdict(item), message_kind=1, contract_version=1) for item in emitted]
    json_input = (json.dumps(messages[0], indent=2) + json.dumps(messages[1])).encode()
    output = subprocess.check_output([cli, "--json", "--calib", stereo.path], input=json_input)
    for line, expected in zip(output.splitlines(), evaluate(cli, stereo, *emitted), strict=True):
        assert json.loads(line) == {
            "contract_version": 1, "message_kind": 2, "payload": json.loads(json.dumps(asdict(expected))),
        }

    bad_json = json.dumps(messages[0]).replace('"message_kind": 1', '"message_kind": 1, "message_kind": 1')
    rejected = subprocess.run([cli, "--json", "--calib", stereo.path], input=bad_json.encode(), capture_output=True)
    assert rejected.returncode == 1 and rejected.stdout == b""
    for bad_offset in (0, 4, 8, 12, 16, 20, 1772):
        record = bytearray(encode(frame))
        record[bad_offset] ^= 2
        rejected = subprocess.run([cli, "--calib", stereo.path], input=record, capture_output=True)
        assert rejected.returncode == 1 and rejected.stdout == b""
    with subprocess.Popen([cli, "--calib", stereo.path], stdin=subprocess.PIPE,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        process.stdin.write(HEADER.pack(b"NI25", 2, 1, spec.WIRE_INPUT_BYTES, 0))
        process.stdin.flush()
        try:
            assert process.wait(timeout=2) == 1
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("file_format", ["json", "text"])
def test_personal_template_stream_and_bench(cli, stereo, skull, tmp_path, file_format):
    personal = skull * [1.12, 0.85, 1.35]
    head = personal @ (yaw(20) @ np.diag([1, -1, -1])).T + [0, 0, 500]
    frame = hide(stereo.frame(np.vstack((head, NECK))), "cam1", [17])
    baseline = evaluate(cli, stereo, frame)
    assert baseline.safety.reproj_valid and baseline.safety.reproj_rmse_px > 0.5
    template = tmp_path / "skull_template"
    if file_format == "json":
        template.write_text(json.dumps({
            "schema_version": 1, "subject_id": 'test "points_mm"',
            "points_mm": personal.tolist(), "intra_spread_mm": 0.3,
        }, indent=2))
    else:
        np.savetxt(template, personal)

    record = subprocess.check_output(
        [cli, "--stream-bin", "--calib", stereo.path, "--template", template],
        input=encode(frame),
    )
    result = decode(record)
    assert result.safety.reproj_valid and result.safety.reproj_rmse_px < 0.5
    assert result.points[17].source == Source.TEMPLATE_FILLED
    np.testing.assert_allclose(result.points[17].xyz_cam0_mm, head[17], atol=1e-6)
    bench = json.loads(subprocess.check_output([cli, "--template", template, "--bench", "2"]))
    assert bench["iterations"] == 2


def test_explicit_builtin_template_preserves_wire_output(cli, stereo, points, skull, tmp_path):
    template = tmp_path / "builtin.txt"
    np.savetxt(template, skull)
    frame = hide(stereo.frame(points), "cam1", [17])
    command = [cli, "--calib", stereo.path]
    implicit = subprocess.check_output(command, input=encode(frame))
    explicit = subprocess.check_output([*command, "--template", template], input=encode(frame))
    assert explicit == implicit


def test_malformed_personal_templates_fail_cleanly(cli, skull, tmp_path):
    path = tmp_path / "template"
    entries = skull.tolist()
    collinear = np.column_stack((skull[:, 0], np.zeros((19, 2))))
    invalid_templates = [
        json.dumps({"points_mm": entries[:-1]}),
        json.dumps({"points_mm": entries + [entries[0]]}),
        json.dumps({"points_mm": [[1, 2, 3, 4], *entries[1:]]}),
        json.dumps({"points_mm": entries}).replace('], [', '] [', 1),
        json.dumps({"points_mm": entries}) + " trailing",
        json.dumps({"points_mm": [[1, 2, float("nan")], *entries[1:]]}),
        json.dumps({"points_mm": (skull * 0.1).tolist()}),
        json.dumps({"points_mm": collinear.tolist()}),
        " ".join(map(str, skull.flat)) + " 0",
    ]
    for invalid in [None, *invalid_templates]:
        if invalid is not None:
            path.write_text(invalid)
        result = subprocess.run([cli, "--stream-bin", "--template", path], input=b"",
                                capture_output=True)
        assert result.returncode == 1 and not result.stdout
        assert b"Skull template failed validation" in result.stderr


@pytest.mark.parametrize("angle", [0, 66])
def test_sim3_occlusion_and_independent_neck(cli, stereo, skull, angle):
    head = skull @ (yaw(angle) @ np.diag([1.13, -1.13, -1.13])).T + [0, 0, 500]
    neck = (NECK - [0, 140, 570]) @ yaw(-61).T + [22, 140, 570]
    frame = stereo.frame(np.vstack((head, neck)))
    frame = hide(frame, "cam1", [2, 17, 23])
    frame = edit_obs(frame, "cam0", [3, 18], lambda o: replace(o, glare_weight=0))
    result = evaluate(cli, stereo, frame)
    assert result.safety.skull_common_count == 15
    assert result.safety.reproj_valid and result.safety.reproj_rmse_px < 1e-6
    for i, point in enumerate(result.points):
        if i == 23:
            assert point == spec.SolvedPoint((0, 0, 0), Source.MISSING)
        else:
            expected = Source.TEMPLATE_FILLED if i in {2, 3, 17, 18} else Source.TRIANGULATED
            assert point.source == expected
            np.testing.assert_allclose(point.xyz_cam0_mm, head[i] if i < 19 else neck[i-19], atol=1e-5)
    check_reason(result, Reason.TARGET_UNAVAILABLE)


def test_four_vs_three_and_degenerate_covariance(cli, stereo, points):
    frame = stereo.frame(points)
    left = {0, 1, 4, 9}
    four = hide(frame, "cam0", set(range(19)) - left)
    fitted = evaluate(cli, stereo, four)
    assert fitted.safety.skull_common_count == 4
    assert fitted.safety.reproj_valid and not fitted.safety.cutoff_laser

    three = evaluate(cli, stereo, hide(four, "cam0", [9]))
    assert three.safety.skull_common_count == 3
    check_reason(three, Reason.TOO_FEW_SKULL_POINTS)
    assert not three.safety.reproj_valid and three.safety.reproj_rmse_px == 0
    assert three.target.valid and three.points[19].source == Source.TRIANGULATED

    linear = points.copy()
    linear[:19] = np.array([[x, 0, 520] for x in np.linspace(-90, 90, 19)])
    degenerate = evaluate(cli, stereo, stereo.frame(linear))
    check_reason(degenerate, Reason.INVALID_SKULL_FIT)
    assert degenerate.safety.skull_common_count == 19
    assert not degenerate.safety.reproj_valid


def test_rmse_keeps_outliers_in_denominator(cli, stereo, skull, points):
    shifted = points.copy()
    shifted[12] += [60, -45, 20]
    frame = hide(stereo.frame(shifted), "cam0", [16])
    result = evaluate(cli, stereo, frame)
    check_reason(result, Reason.REPROJ_RMSE_TOO_HIGH)
    used = np.array([i for i in range(19) if i != 16])
    assert result.safety.skull_common_count == len(used)
    assert result.safety.reproj_valid and result.points[16].source == Source.MISSING
    assert result.points[12].source == Source.TRIANGULATED

    s, p = skull[used], shifted[used]
    sc, pc = s - s.mean(0), p - p.mean(0)
    u, singular, vh = np.linalg.svd(pc.T @ sc)
    correction = np.diag([1, 1, np.linalg.det(u @ vh)])
    scale = (singular @ np.diag(correction)) / np.sum(sc**2)
    fitted = (scale*sc) @ (u @ correction @ vh).T + p.mean(0)
    expected = np.sqrt(sum(np.sum((stereo.project(fitted, cam) - stereo.project(p, cam))**2)
                           for cam in range(2))/(2*len(used)))
    assert result.safety.reproj_rmse_px == pytest.approx(expected, abs=1e-7)


def evaluate_with_template(cli, stereo, frame, template):
    record = subprocess.check_output(
        [cli, "--stream-bin", "--calib", str(stereo.path), "--template", str(template)],
        input=encode(frame),
    )
    return decode(record)


def test_huber_upper_face_rigid_fit_keeps_pose_and_fails_closed(cli, stereo, skull, tmp_path):
    personal = skull * [1.12, 0.85, 1.35]
    rotation = yaw(20) @ np.diag([1, -1, -1])
    head = personal @ rotation.T + [0, 0, 500]
    points = np.vstack((head, NECK))
    frame = stereo.frame(points)
    # Mouth corners, upper lip and chin articulate 18 px in both views, as an
    # expression or tracker outlier would; the rigid upper face does not move.
    for index in range(9, 13):
        for cam in ("cam0", "cam1"):
            frame = edit_obs(frame, cam, [index], lambda o: replace(o, u_px=o.u_px + 18))

    template = tmp_path / "personal.txt"
    np.savetxt(template, personal)
    result = evaluate_with_template(cli, stereo, frame, template)
    assert result.safety.reproj_valid and result.safety.skull_common_count == 19
    assert [p.source for p in result.points[:19]] == [Source.TRIANGULATED]*19
    # The unweighted safety contract stays honest: the expression outliers
    # still dominate the reported RMSE and cut the laser off.
    check_reason(result, Reason.REPROJ_RMSE_TOO_HIGH)
    assert result.safety.reproj_rmse_px > 4.0

    observed = np.array([p.xyz_cam0_mm for p in result.points[:19]])
    uv = tuple(np.array([(o.u_px, o.v_px) for o in view.points[:19]])
               for view in (frame.cam0, frame.cam1))
    truth = eye_centers(np.array(head), rotation)
    solved = np.array([result.safety.left_eye_center_cam0_mm,
                       result.safety.right_eye_center_cam0_mm])
    rigid_error = np.abs(solved - truth).max()
    axis_error = np.linalg.norm((head[:2].mean(0) - solved[0])/13 - rotation[:, 2])

    _, initial_rotation = similarity_fit(personal, observed)
    _, unweighted_rotation, unweighted_rmse = refine_metric_pose(
        stereo, personal, observed, uv, initial_rotation)
    unweighted_error = np.abs(eye_centers(observed, unweighted_rotation) - truth).max()

    # The robust fit locks the rigid upper face (P0-P8) onto the personal
    # skull instead of tilting toward the articulated mouth landmarks.
    assert rigid_error < 0.05
    assert axis_error < 5e-3
    assert unweighted_error > 0.15
    assert unweighted_error > 5*rigid_error
    # And the reported error is the strict unweighted RMSE of the refined
    # pose, so it sits above the outlier-fitting L2 optimum and fails closed.
    assert result.safety.reproj_rmse_px > unweighted_rmse + 2.0


def test_huber_clean_frame_matches_weighted_l2_and_converges_fast(cli, stereo, skull, tmp_path):
    personal = skull * [1.12, 0.85, 1.35]
    enrolled = personal + np.random.default_rng(7).normal(0, 0.4, personal.shape)
    rotation = yaw(20) @ np.diag([1, -1, -1])
    head = personal @ rotation.T + [0, 0, 500]
    points = np.vstack((head, NECK))
    template = tmp_path / "enrolled.txt"
    np.savetxt(template, enrolled)

    frame = stereo.frame(points)
    result = evaluate_with_template(cli, stereo, frame, template)
    assert not result.safety.cutoff_laser and result.safety.reproj_valid
    assert 0 < result.safety.reproj_rmse_px < 1.0

    observed = np.array([p.xyz_cam0_mm for p in result.points[:19]])
    uv = tuple(np.array([(o.u_px, o.v_px) for o in view.points[:19]])
               for view in (frame.cam0, frame.cam1))
    _, initial_rotation = similarity_fit(enrolled, observed)
    weights = np.array([0.25 if 9 <= i <= 12 else 1.0 for i in range(19)])
    weighted_center, weighted_rotation, _ = refine_metric_pose(
        stereo, enrolled, observed, uv, initial_rotation, weights)
    _, unweighted_rotation, _ = refine_metric_pose(
        stereo, enrolled, observed, uv, initial_rotation)
    weighted_eyes = eye_centers(observed, weighted_rotation)
    unweighted_eyes = eye_centers(observed, unweighted_rotation)
    solved = np.array([result.safety.left_eye_center_cam0_mm,
                       result.safety.right_eye_center_cam0_mm])

    # Every residual is inside the 4 px Huber knee, so the quadratic branch is
    # exactly the weighted L2 objective and matches the native fit.
    residual = np.concatenate([
        np.linalg.norm(stereo.project(weighted_center + (enrolled - enrolled.mean(0)) @
                                      weighted_rotation.T, cam) - uv[cam], axis=1)
        for cam in range(2)])
    assert residual.max() < 4.0
    np.testing.assert_allclose(solved, weighted_eyes, atol=1e-3)
    assert np.abs(solved - unweighted_eyes).max() < 0.05

    # Refinement convergence budget: the differential cost of the personal
    # template over plain frames stays far below 0.5 ms per frame.
    frames = [stereo.frame(points, frame_id=10 + i) for i in range(300)]
    wire = b"".join(map(encode, frames))
    base = [cli, "--stream-bin", "--calib", str(stereo.path)]

    def best_seconds(command):
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            subprocess.check_output(command, input=wire)
            best = min(best, time.perf_counter() - start)
        return best

    plain = best_seconds(base)
    refined = best_seconds([*base, "--template", str(template)])
    assert (refined - plain)/len(frames) < 0.5e-3


def test_weighted_dlt_and_neck_pixel_rejection(cli, stereo, points):
    frame = stereo.frame(points)
    frame = replace(frame, gate=replace(frame.gate, min_confidence=0.04))
    frame = edit_obs(frame, "cam0", [6, 20], lambda o: replace(o, confidence=0.06, v_px=o.v_px + 4.6))
    result = evaluate(cli, stereo, frame)
    assert result.points[20] == spec.SolvedPoint((0, 0, 0), Source.MISSING)
    assert result.safety.skull_common_count == 19
    check_reason(result, Reason.TARGET_UNAVAILABLE)
    solved = result.points[6]
    assert solved.source == Source.TRIANGULATED

    # Independently invert the Brown–Conrady projection, then run NumPy SVD.
    projections = (np.column_stack((IDENTITY, np.zeros(3))), np.column_stack((stereo.R, stereo.T)))
    matrix = []
    for cam, view in enumerate((frame.cam0, frame.cam1)):
        o = view.points[6]
        xd, yd, _ = np.linalg.solve(stereo.K[cam], [o.u_px, o.v_px, 1])
        x, y = xd, yd
        k1, k2, p1, p2, k3 = stereo.dist[cam]
        for _ in range(20):
            r2 = x*x + y*y
            scale = 1 + ((k3*r2 + k2)*r2 + k1)*r2
            x, y = ((xd - 2*p1*x*y - p2*(r2 + 2*x*x))/scale,
                    (yd - p1*(r2 + 2*y*y) - 2*p2*x*y)/scale)
        p = projections[cam]
        w = np.sqrt(o.confidence*o.glare_weight)
        matrix.extend((w*(x*p[2] - p[0]), w*(y*p[2] - p[1])))
    h = np.linalg.svd(matrix)[2][-1]
    np.testing.assert_allclose(solved.xyz_cam0_mm, h[:3]/h[3], atol=1e-7)


@pytest.mark.parametrize("target", list(Target)[1:])
def test_target_table(cli, stereo, points, target):
    r = evaluate(cli, stereo, stereo.frame(points, target))
    assert r.target.valid
    a, b, c = {
        Target.NASOLABIAL_LEFT: (7, 9, 13), Target.NASOLABIAL_RIGHT: (8, 10, 14),
        Target.MOUTH_CORNER_LEFT: (9, 11, 13), Target.MOUTH_CORNER_RIGHT: (10, 11, 14),
        Target.EAR_LEFT: (15, 16, 13), Target.EAR_RIGHT: (17, 18, 14),
        Target.NECK_FRONT: (19, 20, 19), Target.NECK_LEFT: (21, 23, 20),
        Target.NECK_RIGHT: (22, 24, 20),
    }[target]
    left_side = target in (Target.EAR_LEFT, Target.NECK_LEFT)
    right_side = target in (Target.EAR_RIGHT, Target.NECK_RIGHT)
    ref = [1, 0, 0] if left_side else [-1, 0, 0] if right_side else [0, 0, -1]
    if target == Target.NECK_FRONT:
        n = np.cross(points[23] - points[24], points[20] - points[19])
    else:
        n = np.cross(points[b] - points[a], points[c] - points[a])
    n = np.sign(n @ ref)*n/np.linalg.norm(n)
    center = points[a] if target in (Target.MOUTH_CORNER_LEFT, Target.MOUTH_CORNER_RIGHT) else (
        points[a] + points[b])/2
    np.testing.assert_allclose(r.target.center_cam0_mm, center, atol=1e-7)
    np.testing.assert_allclose(r.target.normal_cam0, n, atol=1e-8)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_in_zero_weight_or_gate_cuts_off(cli, stereo, points, value):
    frame = stereo.frame(points)
    bad = edit_obs(frame, "cam0", [17], lambda o: replace(o, confidence=0, u_px=value))
    check_reason(evaluate(cli, stereo, bad), Reason.NONFINITE_INPUT)
    bad = replace(frame, gate=replace(frame.gate, beam_origin_cam0_mm=(value, 0, 0)))
    result = evaluate(cli, stereo, bad)
    check_reason(result, Reason.NONFINITE_INPUT)
    assert result.safety.eye_spheres_valid and not result.safety.incidence_valid


def test_invalid_calibration_file_crc_size_and_in_memory_geometry(cli, stereo, points, tmp_path):
    frame = stereo.frame(points)
    check_reason(evaluate(cli, stereo, replace(frame, calibration_crc32=frame.calibration_crc32 ^ 1)),
                 Reason.INVALID_CALIBRATION)
    wrong_size = replace(frame, cam1=replace(frame.cam1, width_px=1280))
    check_reason(evaluate(cli, stereo, wrong_size), Reason.INVALID_CALIBRATION)

    invalid = tmp_path / "invalid.dvsc"
    for changes in (
        {"rotation": np.diag([1, -1, 1])}, {"rotation": 1.01*IDENTITY},
        {"fundamental": IDENTITY}, {"distortion": [0, 0, 0, 0, np.nan]},
    ):
        crc = stereo.write_calibration(path=invalid, **changes)
        result = evaluate(cli, stereo, replace(frame, calibration_crc32=crc), path=invalid)
        check_reason(result, Reason.INVALID_CALIBRATION)

    data = stereo.path.read_bytes()
    assert len(data) == 420 and zlib.crc32(data[28:]) == frame.calibration_crc32
    invalid.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    check_reason(evaluate(cli, stereo, frame, path=invalid), Reason.INVALID_CALIBRATION)
    invalid.write_bytes(data + b"\0")
    check_reason(evaluate(cli, stereo, frame, path=invalid), Reason.INVALID_CALIBRATION)


def test_time_limits_replay_and_bad_input(cli, stereo, points):
    frame = stereo.frame(points)
    next_frame = stereo.frame(points, frame_id=11)
    first, replay, second = evaluate(cli, stereo, frame, frame, next_frame)
    assert not first.safety.cutoff_laser and not second.safety.cutoff_laser
    check_reason(replay, Reason.INVALID_TIMESTAMP)

    for gate in (
        replace(frame.gate, eval_timestamp_us=0), replace(frame.gate, max_frame_age_us=99),
        replace(frame.gate, max_pair_skew_us=9), replace(frame.gate, max_frame_age_us=0),
        replace(frame.gate, eval_timestamp_us=spec.MAX_TIMESTAMP_US + 1),
    ):
        check_reason(evaluate(cli, stereo, replace(frame, gate=gate)), Reason.INVALID_TIMESTAMP)

    for bad in (
        replace(frame, target_id=255),
        replace(frame, gate=replace(frame.gate, beam_direction_cam0=(0, 0, 1.000002))),
        replace(frame, gate=replace(frame.gate, post_eval_delay_s=0)),
        edit_obs(frame, "cam1", [2], lambda o: replace(o, glare_weight=1.001)),
    ):
        result = evaluate(cli, stereo, bad)
        check_reason(result, Reason.INVALID_INPUT)
        assert result.target_id == (Target.NONE if bad.target_id == 255 else frame.target_id)


def with_beam(frame, origin, direction):
    return replace(frame, gate=replace(frame.gate, beam_origin_cam0_mm=tuple(map(float, origin)),
                                       beam_direction_cam0=tuple(map(float, direction))))


def test_eye_sphere_tangency_crossing_origins_and_planned_ray(cli, stereo, points):
    frame = stereo.frame(points, Target.NONE)
    frame = replace(frame, gate=replace(frame.gate, head_speed_mm_s=0))
    measured = evaluate(cli, stereo, frame).safety
    eye = np.array(measured.left_eye_center_cam0_mm)
    radius = measured.eye_safe_radius_mm
    for offset, violates in ((0, True), (-0.01, True), (0.01, False)):
        origin = eye + [-radius - offset, 0, -100]
        frame_with_beam = with_beam(frame, origin, [0, 0, 1])
        r = evaluate(cli, stereo, frame_with_beam)
        assert bool(r.safety.cutoff_reasons & Reason.EYE_SPHERE_INTRUSION) == violates
    inside = evaluate(cli, stereo, with_beam(frame, eye, [0, 0, -1]))
    check_reason(inside, Reason.EYE_SPHERE_INTRUSION)

    frame = replace(frame, target_id=Target.NECK_FRONT)
    center = np.array(evaluate(cli, stereo, frame).target.center_cam0_mm)
    origin = eye + 2*(eye - center)
    actual = (origin - eye)/np.linalg.norm(origin - eye)
    check_reason(evaluate(cli, stereo, with_beam(frame, origin, actual)), Reason.EYE_SPHERE_INTRUSION)


def test_incidence_and_nasolabial_offset_or_unavailable(cli, stereo, points):
    frame = stereo.frame(points)
    reference = evaluate(cli, stereo, frame).target
    center, normal = np.array(reference.center_cam0_mm), np.array(reference.normal_cam0)
    origin = center + 300*normal
    tangent = np.cross(normal, [0, 1, 0])
    tangent /= np.linalg.norm(tangent)
    for angle in (34.9, 35.1, 120):
        phi = np.deg2rad(angle)
        r = evaluate(cli, stereo, with_beam(frame, origin, -np.cos(phi)*normal + np.sin(phi)*tangent))
        assert r.safety.incidence_valid and r.safety.incidence_deg == pytest.approx(angle, abs=1e-8)
        if angle > 35:
            check_reason(r, Reason.INCIDENCE_TOO_LARGE)
            assert r.safety.guidance_flags == spec.GuidanceFlag.TURN_HEAD
        else:
            assert not r.safety.cutoff_laser and not r.safety.guidance_flags

    fold = stereo.frame(points, Target.NASOLABIAL_LEFT)
    fold = replace(fold, gate=replace(fold.gate, eyelid_clearance_mm=48))
    result = evaluate(cli, stereo, fold)
    assert result.target.valid
    up = np.array([0, -1, 0])
    s = result.safety
    dt = 100e-6 + fold.gate.post_eval_delay_s
    y_max = min(up @ s.left_eye_center_cam0_mm, up @ s.right_eye_center_cam0_mm)
    y_max -= 15 + fold.gate.head_speed_mm_s*dt + 5/np.cos(np.deg2rad(35)) + 48
    a, m = points[[7, 9]]
    lam = max(0.5, (up @ a - y_max)/(up @ (a - m)))
    assert 0.5 < lam <= 1
    np.testing.assert_allclose(result.target.center_cam0_mm, a + lam*(m - a), atol=1e-7)
    unavailable = evaluate(cli, stereo, replace(fold, gate=replace(fold.gate, eyelid_clearance_mm=100)))
    check_reason(unavailable, Reason.TARGET_UNAVAILABLE)
    assert unavailable.target == spec.TargetGeometry(False, (0, 0, 0), (0, 0, 0))


def test_native_cutoff_callback_and_session_reset(cli, stereo, points, tmp_path):
    del cli  # Build through the normal targets before compiling the integration probe.
    frame = stereo.frame(points)
    wire, probe = tmp_path / "input.ni25", tmp_path / "probe"
    wire.write_bytes(encode(frame))
    source = r'''
#include "nir25.h"
#include <assert.h>
#include <stdio.h>

typedef struct trace {
    unsigned calls;
    bool cutoff;
    uint32_t reasons;
    uint32_t id;
} trace;

static void on_cutoff(bool cutoff, uint32_t reasons, uint32_t frame_id, void *ctx) {
    trace *value = ctx;
    ++value->calls;
    value->cutoff = cutoff;
    value->reasons = reasons;
    value->id = frame_id;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    trace value = {0, false, 0, 0};
    nir25_session_t s;
    nir25_calibration_t c;
    nir25_init(&s, on_cutoff, &value);
    assert(value.calls == 1 && value.cutoff);
    assert(nir25_calibration_load(argv[1], &c));
    assert(nir25_configure(&s, &c, true, 4, 0.25));
    assert(value.calls == 2 && value.cutoff);
    uint8_t input[NIR25_INPUT_RECORD_BYTES], output[NIR25_RESULT_RECORD_BYTES];
    FILE *wire = fopen(argv[2], "rb");
    assert(wire && fread(input, 1, sizeof(input), wire) == sizeof(input));
    fclose(wire);
    assert(nir25_evaluate_record(&s, input, sizeof(input), output));
    assert(value.calls == 3 && !value.cutoff && !value.reasons && value.id == 10);
    assert(nir25_evaluate_record(&s, input, sizeof(input), output));
    assert(value.calls == 4 && value.cutoff && (value.reasons & NIR25_CUTOFF_INVALID_TIMESTAMP));
    nir25_reset(&s);
    assert(value.calls == 5 && value.cutoff);
    assert(nir25_evaluate_record(&s, input, sizeof(input), output));
    assert(value.calls == 6 && !value.cutoff);
    input[20] ^= 1;
    assert(!nir25_evaluate_record(&s, input, sizeof(input), output));
    assert(value.calls == 7 && value.cutoff && value.id == 0);
    assert(value.reasons == NIR25_CUTOFF_INVALID_INPUT);
    c.R[0] = -c.R[0];
    assert(!nir25_configure(&s, &c, true, 4, 0.25));
    assert(value.calls == 8 && value.cutoff);
}
'''
    subprocess.run([
        "cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(EDGE), "-I", str(CORE),
        "-x", "c", "-", *(str(CORE / n) for n in ("core.c", "stereo.c", "wire.c")),
        "-lm", "-o", str(probe),
    ], input=source, text=True, check=True)
    subprocess.run([probe, stereo.path, wire], check=True)
