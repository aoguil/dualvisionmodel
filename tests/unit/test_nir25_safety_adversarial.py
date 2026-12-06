"""T2.1 independent red-team safety audit of the NIR25 edge core.

This suite is deliberately written *against* the published contract, not against
the implementation: every assertion below is derived from
``docs/SPEC_25PT_NIR.md`` (v1), ``edge/nir25_contract.h`` and the 25-point
hand-off plan, then forced through the real C99 core via its three public
surfaces (host CLI, ``NI25`` binary records and the JSON channel).

Areas covered (mirroring the T2.1 brief):

1. skull common-point cliff, collinear / near-collinear degeneracy, mirror
   reflection (right-handed ``det(R_s) == +1``) and the "all H points" RMSE gate;
2. single-camera red-glare suppression (``glare_weight == 0`` / weight below
   ``min_confidence``) and NaN/Inf hidden in zero-weight slots;
3. dynamic eye safety spheres (``R_safe`` growth with ``v_head``), grazing,
   origin-inside and the ``d_actual`` / ``d_plan`` dual-ray rule;
4. conservative nasolabial bias vs plain midpoint aiming (5 cm spot envelope);
5. exact incidence boundary (34.9 / 35.0 / 35.1 deg), max(actual, planned) and
   back-facing rays (no ``fabs`` sign flip);
6. full skull/neck decoupling (bit-exact) and neck-target availability;
7. unsigned timestamp-underflow traps, stream monotonicity and wire tampering.

The suite builds the core from source in a temporary directory, so it never
depends on a stale binary and never writes to the repository.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
import re
import struct
import subprocess
import zlib

import numpy as np
import pytest

from dualvision import spec_25pt as spec

ROOT = Path(__file__).resolve().parents[2]
EDGE = ROOT / "edge"
CORE = EDGE / "nir25"
GEOMETRY = CORE / "geometry.h"
TEMPLATE_HEADER = CORE / "nir25_skull_template.h"

HEADER = struct.Struct("<4sIIII")
# bool, cutoff_reasons, guidance_flags, skull_common_count, reproj_valid,
# reproj_rmse_px, eye_spheres_valid, left_eye[3], right_eye[3], radius,
# incidence_valid, incidence_deg
RESULT_SAFETY = struct.Struct("<?IIB?d?7d?d")

MISSING = spec.Observation2D(0.0, 0.0, 0.0, 0.0)
Reason = spec.CutoffReason
Source = spec.PointSource
Target = spec.TargetId

NECK = np.array([
    [0, 170, 580], [0, 110, 560], [35, 120, 565], [-35, 120, 565],
    [55, 185, 585], [-55, 185, 585],
], dtype=float)


# ---------------------------------------------------------------------------
# build fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def cli(tmp_path_factory) -> Path:
    """Compile the complete C99 core + CLI exactly as shipped (``-Werror``)."""
    build = tmp_path_factory.mktemp("nir25-adversarial-build")
    exe = build / "rv1126b_nir25_cli"
    sources = sorted(str(p) for p in CORE.glob("*.c"))
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
         "-I", str(EDGE), "-I", str(CORE), *sources, "-lm", "-o", str(exe)],
        check=True,
    )
    return exe


PROBE_SOURCE = r"""
#include "nir25.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

typedef struct trace { unsigned calls; bool cutoff; uint32_t reasons; uint32_t id; } trace;

static void on_cutoff(bool cutoff, uint32_t reasons, uint32_t frame_id, void *ctx) {
    trace *value = ctx;
    ++value->calls;
    value->cutoff = cutoff;
    value->reasons = reasons;
    value->id = frame_id;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    trace t = {0, false, 0, 0};
    nir25_session_t s;
    nir25_calibration_t c;
    nir25_init(&s, on_cutoff, &t);
    /* A driver starts in the cutoff state. */
    assert(t.calls == 1 && t.cutoff);
    assert(nir25_calibration_load(argv[1], &c));
    assert(nir25_configure(&s, &c, true, 4, 0.25));
    assert(t.calls == 2 && t.cutoff);

    FILE *f = fopen(argv[2], "rb");
    assert(f);
    uint8_t in[NIR25_INPUT_RECORD_BYTES], out[NIR25_RESULT_RECORD_BYTES];
    assert(fread(in, 1, sizeof(in), f) == sizeof(in));
    fclose(f);
    assert(nir25_evaluate_record(&s, in, sizeof(in), out));
    assert(t.calls == 3 && !t.cutoff && t.reasons == 0);

    /* Every tampered region must be rejected before evaluation and must
     * request an immediate cutoff (spec: undecodable records stay cut off). */
    const unsigned offsets[] = {0, 4, 8, 12, 16, 20, 100, NIR25_INPUT_RECORD_BYTES - 1};
    for (unsigned k = 0; k < sizeof(offsets)/sizeof(offsets[0]); ++k) {
        uint8_t bad[NIR25_INPUT_RECORD_BYTES];
        memcpy(bad, in, sizeof(bad));
        bad[offsets[k]] ^= 0x40;
        unsigned before = t.calls;
        assert(!nir25_evaluate_record(&s, bad, sizeof(bad), out));
        assert(t.calls == before + 1 && t.cutoff);
        assert(t.reasons == NIR25_CUTOFF_INVALID_INPUT);
    }
    for (size_t n = 0; n < sizeof(in); n += 61) {
        unsigned before = t.calls;
        assert(!nir25_evaluate_record(&s, in, n, out));
        assert(t.calls == before + 1 && t.cutoff);
        assert(t.reasons == NIR25_CUTOFF_INVALID_INPUT);
    }
    uint8_t over[NIR25_INPUT_RECORD_BYTES + 1];
    memcpy(over, in, sizeof(in));
    over[sizeof(in)] = 0;
    assert(!nir25_evaluate_record(&s, over, sizeof(over), out));
    assert(t.cutoff);

    /* Transport loss and reset request cutoff with their own reasons. */
    nir25_fault(&s, NIR25_CUTOFF_INVALID_TIMESTAMP, 7);
    assert(t.cutoff && t.reasons == NIR25_CUTOFF_INVALID_TIMESTAMP && t.id == 7);
    nir25_reset(&s);
    assert(t.cutoff);
    /* A fresh, authenticated frame still evaluates after the fault. */
    assert(nir25_evaluate_record(&s, in, sizeof(in), out));
    printf("probe ok calls=%u\n", t.calls);
    return 0;
}
"""


@pytest.fixture(scope="session")
def probe(tmp_path_factory) -> Path:
    """Native probe exercising the driver-facing cutoff callback."""
    build = tmp_path_factory.mktemp("nir25-adversarial-probe")
    exe = build / "probe"
    subprocess.run(
        ["cc", "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror",
         "-I", str(EDGE), "-I", str(CORE), "-x", "c", "-",
         str(CORE / "core.c"), str(CORE / "stereo.c"), str(CORE / "wire.c"),
         "-lm", "-o", str(exe)],
        input=PROBE_SOURCE, text=True, check=True,
    )
    return exe


@pytest.fixture(scope="session")
def skull() -> np.ndarray:
    rows = re.findall(r"^    \{([^{}]+)\}, /\* P\d+ \*/", TEMPLATE_HEADER.read_text(), re.M)
    template = np.array([[float(x) for x in row.split(",")] for row in rows])
    assert template.shape == (spec.SKULL_COUNT, 3)
    return template


class StereoFixture:
    """Heterogeneous stereo pair (different K, dist, resolution) used offline."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.K = (
            np.array([[822, 2, 642], [0, 800, 370], [0, 0, 1.0]]),
            np.array([[1194, 0, 944], [0, 1220, 532], [0, 0, 1.0]]),
        )
        self.dist = (
            np.array([0.04, -0.018, 0.001, -0.002, 0.003]),
            np.array([-0.08, 0.03, -0.002, 0.001, -0.001]),
        )
        self.R, self.T = yaw(3), np.array([-72.0, 2.0, 1.0])
        self.dims = ((1280, 720), (1920, 1080))
        self.crc = self.write_calibration()

    def write_calibration(self, *, path=None) -> int:
        x, y, z = self.T
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        f = np.linalg.inv(self.K[1]).T @ cross @ self.R @ np.linalg.inv(self.K[0])
        payload = b"".join(np.asarray(a, dtype="<f8").tobytes()
                           for a in (self.K[0], self.dist[0], self.K[1], self.dist[1],
                                     self.R, self.T, f))
        crc = zlib.crc32(payload)
        data = struct.pack("<4s6I", b"DVSC", 1, *self.dims[0], *self.dims[1], crc)
        (path or self.path).write_bytes(data + payload)
        return crc

    def project(self, xyz, cam: int):
        xyz = np.asarray(xyz, dtype=float)
        p = xyz if cam == 0 else xyz @ self.R.T + self.T
        x, y = (p[..., :2] / p[..., 2:]).T
        k1, k2, p1, p2, k3 = self.dist[cam]
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        distorted = np.stack((
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
            np.ones_like(x),
        ), axis=-1)
        return (distorted @ self.K[cam].T)[..., :2]

    def frame(self, points, target=Target.NECK_FRONT, *, frame_id=10, gate=None, time=None):
        time = 1_000_000 + 1000 * frame_id if time is None else time
        views = []
        for cam in range(2):
            uv = self.project(points, cam)
            obs = tuple(spec.Observation2D(*map(float, p), 0.95, 0.9) for p in uv)
            views.append(spec.ViewObservation(time + 10 * cam, *self.dims[cam], obs))
        gate = spec.GateInput(time + 100, 50, 500, 0.5, 5, 20, 0.002, 2,
                              (0, 140, 0), (0, 0, 1)) if gate is None else gate
        return spec.FrameInput(frame_id, self.crc, target, *views, gate)


def yaw(degrees: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@pytest.fixture(scope="session")
def stereo(tmp_path_factory) -> StereoFixture:
    return StereoFixture(tmp_path_factory.mktemp("nir25-adversarial-calib") / "hetero.dvsc")


@pytest.fixture(scope="session")
def points(skull) -> np.ndarray:
    head = skull @ np.diag([1.07, -1.07, -1.07]) + [0, 0, 500]
    return np.vstack((head, NECK))


# ---------------------------------------------------------------------------
# protocol helpers
# ---------------------------------------------------------------------------
def encode(frame) -> bytes:
    payload = struct.pack("<IIB", frame.frame_id, frame.calibration_crc32, frame.target_id)
    for view in (frame.cam0, frame.cam1):
        payload += struct.pack("<QII", view.timestamp_us, view.width_px, view.height_px)
        payload += b"".join(
            struct.pack("<4d", o.u_px, o.v_px, o.confidence, o.glare_weight)
            for o in view.points
        )
    g = frame.gate
    payload += struct.pack(
        "<3Q11d", g.eval_timestamp_us, g.max_pair_skew_us, g.max_frame_age_us,
        g.min_confidence, g.spot_reff_mm, g.head_speed_mm_s, g.post_eval_delay_s,
        g.eyelid_clearance_mm, *g.beam_origin_cam0_mm, *g.beam_direction_cam0,
    )
    assert len(payload) == spec.WIRE_INPUT_BYTES
    return HEADER.pack(spec.WIRE_MAGIC, spec.NIR25_CONTRACT_VERSION,
                       spec.MessageKind.FRAME_INPUT, len(payload), zlib.crc32(payload)) + payload


def decode(record: bytes) -> spec.FrameResult:
    assert len(record) == spec.WIRE_HEADER_BYTES + spec.WIRE_RESULT_BYTES
    payload = record[HEADER.size:]
    assert HEADER.unpack_from(record) == (
        spec.WIRE_MAGIC, spec.NIR25_CONTRACT_VERSION, spec.MessageKind.FRAME_RESULT,
        len(payload), zlib.crc32(payload),
    )
    frame_id, target_id = struct.unpack_from("<IB", payload)
    points = []
    offset = 5
    for _ in range(spec.POINT_COUNT):
        x, y, z, source = struct.unpack_from("<3dB", payload, offset)
        points.append(spec.SolvedPoint((x, y, z), Source(source)))
        offset += 25
    valid, *vectors = struct.unpack_from("<?6d", payload, offset)
    target = spec.TargetGeometry(valid, tuple(vectors[:3]), tuple(vectors[3:]))
    (cutoff, mask, flags, count, reproj, rmse, eye_valid, *rest) = \
        RESULT_SAFETY.unpack_from(payload, offset + 49)
    assert offset + 49 + RESULT_SAFETY.size == len(payload)
    safety = spec.SafetyResult(
        cutoff, Reason(mask), spec.GuidanceFlag(flags), count, reproj, rmse, eye_valid,
        tuple(rest[:3]), tuple(rest[3:6]), *rest[6:],
    )
    # Invariant demanded by the spec: the laser is cut iff any reason is set.
    assert safety.cutoff_laser == bool(safety.cutoff_reasons)
    return spec.FrameResult(frame_id, Target(target_id), tuple(points), target, safety)


def evaluate(cli: Path, stereo: StereoFixture, *frames, template=None) -> spec.FrameResult | list:
    args = [str(cli), "--calib", str(stereo.path)]
    if template is not None:
        args.extend(["--template", str(template)])
    output = subprocess.check_output(
        args, input=b"".join(map(encode, frames)),
    )
    size = spec.WIRE_HEADER_BYTES + spec.WIRE_RESULT_BYTES
    assert len(output) == len(frames) * size
    results = [decode(output[i:i + size]) for i in range(0, len(output), size)]
    return results[0] if len(results) == 1 else results


def run_raw(cli: Path, stereo: StereoFixture, data: bytes, *, json_mode=False):
    args = [str(cli), "--calib", str(stereo.path)]
    if json_mode:
        args.insert(1, "--json")
    return subprocess.run(args, input=data, capture_output=True)


def edit_obs(frame, cam: str, indices, edit):
    view = getattr(frame, cam)
    slots = list(view.points)
    for i in indices:
        slots[i] = edit(slots[i])
    return replace(frame, **{cam: replace(view, points=tuple(slots))})


def hide(frame, cam: str, indices):
    return edit_obs(frame, cam, indices, lambda _: MISSING)


def with_beam(frame, origin, direction):
    return replace(frame, gate=replace(
        frame.gate,
        beam_origin_cam0_mm=tuple(map(float, origin)),
        beam_direction_cam0=tuple(map(float, direction)),
    ))


def with_gate(frame, **changes):
    return replace(frame, gate=replace(frame.gate, **changes))


def has_reason(result, reason) -> bool:
    return bool(result.safety.cutoff_reasons & reason)


def bits(value: float) -> bytes:
    return struct.pack("<d", value)


def point_bits(result, index: int) -> tuple[bytes, ...]:
    return tuple(bits(x) for x in result.points[index].xyz_cam0_mm)


def cos_limit() -> float:
    text = GEOMETRY.read_text()
    match = re.search(r"#define NIR25_COS_LIMIT\s+([0-9.eE+-]+)", text)
    assert match, "NIR25_COS_LIMIT literal not found"
    return float(match.group(1))


# ---------------------------------------------------------------------------
# geometric references (independent NumPy implementation of the spec)
# ---------------------------------------------------------------------------
def umeyama_fit(template: np.ndarray, observed: np.ndarray, *, proper=True):
    """Determinant-corrected Umeyama (Sim3) exactly as the spec prescribes."""
    sc = template - template.mean(0)
    pc = observed - observed.mean(0)
    cov = pc.T @ sc / len(sc)
    u, sv, vh = np.linalg.svd(cov)
    corr = np.diag([1.0, 1.0, np.linalg.det(u @ vh) if proper else 1.0])
    rot = u @ corr @ vh
    scale = np.trace(np.diag(sv) @ corr) / (np.sum(sc ** 2) / len(sc))
    translation = observed.mean(0) - scale * rot @ template.mean(0)
    return scale, rot, translation


def reference_rmse(stereo: StereoFixture, template: np.ndarray, observed_skull: np.ndarray,
                   used) -> float:
    """E_H over *every* used skull point, per spec line 48 (no trimming)."""
    used = list(used)
    scale, rot, translation = umeyama_fit(template[used], observed_skull[used])
    fitted = (scale * template) @ rot.T + translation
    total = 0.0
    for i in used:
        for cam in (0, 1):
            delta = stereo.project(fitted[i], cam) - stereo.project(observed_skull[i], cam)
            total += float(delta @ delta)
    return math.sqrt(total / (2 * len(used)))


def bisect_outlier(stereo: StereoFixture, template: np.ndarray, observed: np.ndarray,
                   used, target: float, direction: np.ndarray):
    """Scale an offset on P12 so that the full-set reference RMSE hits ``target``."""
    used = list(used)
    direction = direction / np.linalg.norm(direction)

    def shifted(amount: float) -> np.ndarray:
        moved = observed.copy()
        moved[12] = observed[12] + amount * direction
        return moved

    lo, hi = 0.0, 80.0
    for _ in range(90):
        mid = (lo + hi) / 2
        if reference_rmse(stereo, template, shifted(mid)[:spec.SKULL_COUNT], used) < target:
            lo = mid
        else:
            hi = mid
    amount = (lo + hi) / 2
    return amount, shifted(amount)


def trimmed_rmse(stereo: StereoFixture, template: np.ndarray, observed: np.ndarray,
                 used, drop: int) -> float:
    """The tempting cheat: keep the all-H fit but drop one point from the sum."""
    used = list(used)
    scale, rot, translation = umeyama_fit(template[used], observed[used])
    fitted = (scale * template) @ rot.T + translation
    total = 0.0
    for i in used:
        if i == drop:
            continue
        for cam in (0, 1):
            delta = stereo.project(fitted[i], cam) - stereo.project(observed[i], cam)
            total += float(delta @ delta)
    return math.sqrt(total / (2 * (len(used) - 1)))


def c_ray_distance(eye, origin, direction) -> float:
    """Replicate core.c ray_intrudes() double arithmetic bit for bit."""
    delta = [eye[i] - origin[i] for i in range(3)]
    k = delta[0] * direction[0] + delta[1] * direction[1] + delta[2] * direction[2]
    k = max(0.0, k)
    v = [delta[i] - direction[i] * k for i in range(3)]
    return math.hypot(math.hypot(v[0], v[1]), v[2])


def exact_grazing_origin(eye, radius: float):
    """Find an origin whose ray grazes the sphere at exactly ``radius``."""
    direction = [0.0, 0.0, 1.0]
    base = eye[0] + radius
    for step in range(64):
        for sign in ((1,) if step == 0 else (1, -1)):
            ox = base
            for _ in range(step):
                ox = math.nextafter(ox, math.inf if sign > 0 else -math.inf)
            origin = [ox, eye[1], eye[2] - 100.0]
            if c_ray_distance(eye, origin, direction) == radius:
                return origin
    raise AssertionError("could not construct an exact grazing origin")


def axes_from_result(result: spec.FrameResult, template: np.ndarray):
    """Recover the C fit's X_s/Y_s/Z_s from the emitted points (independent fit)."""
    used = [i for i in range(spec.SKULL_COUNT)
            if result.points[i].source != Source.MISSING]
    assert len(used) >= 4
    observed = np.array([result.points[i].xyz_cam0_mm for i in used])
    return umeyama_fit(template[used], observed)


@pytest.fixture
def personal_template(tmp_path, skull):
    path = tmp_path / "personal.json"
    path.write_text(json.dumps({"points_mm": skull.tolist()}))
    return path


def test_metric_narrow_baseline_disparity_jitter(cli, skull, personal_template, tmp_path):
    stereo = StereoFixture(tmp_path / "rectified.dvsc")
    stereo.R, stereo.T = np.eye(3), np.array([-44.9, 0, 0])
    stereo.K = (stereo.K[0], stereo.K[0])
    stereo.dist = (np.zeros(5), np.zeros(5))
    stereo.crc = stereo.write_calibration()
    rotation_true = yaw(12) @ np.diag([1, -1, -1])
    xyz = np.vstack((skull @ rotation_true.T + [10, 0, 600], NECK))
    hidden = [12, 15, 17, 18]
    frame = hide(stereo.frame(xyz), "cam0", hidden)
    # Opposite shifts leave the average pixel unchanged and corrupt disparity.
    for cam, sign in (("cam0", 1), ("cam1", -1)):
        for indices, jitter in (([0, 1, 2, 9, 10, 11, 13, 14, 16], 1.95),
                                (range(3, 9), -1.95)):
            frame = edit_obs(frame, cam, indices,
                             lambda obs: replace(obs, u_px=obs.u_px + sign*jitter))

    legacy = evaluate(cli, stereo, frame)
    metric = evaluate(cli, stereo, frame, template=personal_template)
    assert legacy.safety.reproj_valid and legacy.safety.reproj_rmse_px > 6
    assert metric.safety.reproj_valid and metric.safety.reproj_rmse_px < 3
    assert metric.safety.skull_common_count == spec.SKULL_COUNT - len(hidden)
    assert metric.safety.eye_spheres_valid
    assert all(metric.points[i].source == Source.TEMPLATE_FILLED for i in hidden)
    for i in set(range(spec.POINT_COUNT)) - set(hidden):
        assert metric.points[i].source == legacy.points[i].source == Source.TRIANGULATED
        assert point_bits(metric, i) == point_bits(legacy, i)

    filled = np.array([metric.points[i].xyz_cam0_mm for i in hidden])
    scale, recovered_rotation, _ = umeyama_fit(skull[hidden], filled)
    angle = math.degrees(math.acos(np.clip((np.trace(rotation_true.T @ recovered_rotation)
                                          - 1) / 2, -1, 1)))
    assert scale == pytest.approx(1, abs=1e-12)
    assert angle < 0.5


@pytest.mark.parametrize("case", ["clean", "degenerate", "scale_mismatch_with_noise"])
def test_metric_keeps_legacy_record_when_refinement_cannot_improve(
        cli, stereo, skull, personal_template, case):
    rotation_true = np.diag([1, -1, -1])
    scale = 1.8 if case == "scale_mismatch_with_noise" else 1
    xyz = np.vstack((scale * skull @ rotation_true.T + [0, 0, 750], NECK))
    if case == "degenerate":
        xyz[:spec.SKULL_COUNT] = np.column_stack((
            np.linspace(-40, 40, spec.SKULL_COUNT), np.zeros(spec.SKULL_COUNT),
            np.full(spec.SKULL_COUNT, 750)))
    frame = stereo.frame(xyz)
    if case == "scale_mismatch_with_noise":
        frame = hide(frame, "cam0", [12, 15, 17, 18])
        frame = edit_obs(frame, "cam1", [4, 5, 6],
                         lambda obs: replace(obs, v_px=obs.v_px + 1.5))
    legacy = run_raw(cli, stereo, encode(frame))
    metric = subprocess.check_output(
        [str(cli), "--calib", str(stereo.path), "--template", str(personal_template)],
        input=encode(frame),
    )
    result = decode(metric)
    assert legacy.returncode == 0 and metric == legacy.stdout
    if case == "degenerate":
        assert has_reason(result, Reason.INVALID_SKULL_FIT)
    else:
        assert result.safety.reproj_valid
        assert result.safety.eye_spheres_valid
        if case == "scale_mismatch_with_noise":
            assert result.safety.reproj_rmse_px > 1e-6
            assert result.points[12].source == Source.TEMPLATE_FILLED


def test_native_stereo_projection_jacobian(tmp_path):
    exe = tmp_path / "projection-probe"
    source = r"""
#include "geometry.h"
#include <assert.h>

int main(void) {
    const nir25_calibration_t c = {
        .K0 = {822, 2, 642, 0, 800, 370, 0, 0, 1},
        .K1 = {1194, -3, 944, 0, 1220, 532, 0, 0, 1},
        .dist0 = {0.04, -0.018, 0.001, -0.002, 0.003},
        .dist1 = {-0.08, 0.03, -0.002, 0.001, -0.001},
        .R = {0.96, 0, 0.28, 0, 1, 0, -0.28, 0, 0.96},
        .T_mm = {-44.9, 2, 1},
    };
    const double point[] = {68, -125, 500}, h = 1e-6;
    for (unsigned cam = 0; cam < 2; ++cam) {
        double uv[2], ref[2], jac[2][3];
        assert(nir25_project_jac(&c, cam, vec(point), uv, jac));
        assert(nir25_project(&c, cam, vec(point), ref));
        assert(uv[0] == ref[0] && uv[1] == ref[1]);
        for (unsigned col = 0; col < 3; ++col) {
            double perturbed[3], plus[2], minus[2];
            memcpy(perturbed, point, sizeof(point));
            perturbed[col] = point[col] + h;
            assert(nir25_project(&c, cam, vec(perturbed), plus));
            perturbed[col] = point[col] - h;
            assert(nir25_project(&c, cam, vec(perturbed), minus));
            for (unsigned row = 0; row < 2; ++row)
                assert(fabs(jac[row][col] - (plus[row] - minus[row])/(2*h)) < 2e-7);
        }
        const vec3 behind = {0, 0, -100};
        assert(!nir25_project_jac(&c, cam, behind, uv, jac));
    }
}
"""
    subprocess.run(
        ["cc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
         "-I", str(EDGE), "-I", str(CORE), "-x", "c", "-",
         str(CORE / "stereo.c"), "-lm", "-o", str(exe)],
        input=source, text=True, check=True,
    )
    subprocess.run([str(exe)], check=True)


# ===========================================================================
# 1. skull common-point cliff, degeneracy, mirror reflection, RMSE gate
# ===========================================================================
def test_three_common_skull_points_cut_off_without_backfill(cli, stereo, points):
    """3 common skull points -> TOO_FEW + cutoff, every missing slot stays MISSING."""
    keep = {0, 1, 4}
    frame = hide(stereo.frame(points, Target.NASOLABIAL_LEFT), "cam0", set(range(19)) - keep)
    result = evaluate(cli, stereo, frame)

    assert result.safety.skull_common_count == 3
    assert result.safety.cutoff_laser and has_reason(result, Reason.TOO_FEW_SKULL_POINTS)
    assert not result.safety.reproj_valid and result.safety.reproj_rmse_px == 0
    assert not result.safety.eye_spheres_valid
    # No partial fit may backfill the 16 unmeasured skull slots.
    for i in range(spec.SKULL_COUNT):
        if i in keep:
            assert result.points[i].source == Source.TRIANGULATED
        else:
            assert result.points[i].source == Source.MISSING
            assert result.points[i].xyz_cam0_mm == (0.0, 0.0, 0.0)
    # The skull target cannot be built, but independent neck diagnostics remain.
    assert not result.target.valid
    assert result.target.center_cam0_mm == (0.0, 0.0, 0.0)
    assert all(result.points[i].source == Source.TRIANGULATED
               for i in range(spec.SKULL_COUNT, spec.POINT_COUNT))


def test_four_noncollinear_skull_points_fit_and_backfill(cli, stereo, points, skull):
    """Exactly 4 non-collinear points -> Sim3 fit, clean pass, exact TEMPLATE_FILLED."""
    keep = {0, 1, 4, 9}
    frame = hide(stereo.frame(points), "cam0", set(range(19)) - keep)
    result = evaluate(cli, stereo, frame)

    assert result.safety.skull_common_count == 4
    assert result.safety.reproj_valid and result.safety.reproj_rmse_px <= 1e-6
    assert not result.safety.cutoff_laser
    assert result.safety.eye_spheres_valid and result.target.valid
    for i in range(spec.SKULL_COUNT):
        if i in keep:
            assert result.points[i].source == Source.TRIANGULATED
        else:
            assert result.points[i].source == Source.TEMPLATE_FILLED
        np.testing.assert_allclose(result.points[i].xyz_cam0_mm, points[i], atol=1e-6)
    # Explicitly the occluded ear and right canthus slots.
    for i in (2, 3, 15, 16, 17, 18):
        assert result.points[i].source == Source.TEMPLATE_FILLED
        np.testing.assert_allclose(result.points[i].xyz_cam0_mm, points[i], atol=1e-6)


def test_strictly_collinear_skull_points_are_rejected(cli, stereo, points):
    """19 collinear points -> INVALID_SKULL_FIT, no fill, missing slot untouched."""
    line = points.copy()
    line[:19] = np.array([[x, 0.0, 520.0] for x in np.linspace(-90, 90, 19)])
    frame = hide(stereo.frame(line), "cam0", [16])
    result = evaluate(cli, stereo, frame)

    assert result.safety.skull_common_count == 18
    assert result.safety.cutoff_laser and has_reason(result, Reason.INVALID_SKULL_FIT)
    assert not result.safety.reproj_valid and result.safety.reproj_rmse_px == 0
    assert result.points[16].source == Source.MISSING
    assert all(result.points[i].source != Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT))


def test_near_collinear_below_geometry_eps_is_rejected(cli, stereo, points, skull):
    """sigma_1 <= GEOMETRY_EPS * sigma_0 must reject the fit, not merely raise RMSE."""
    delta = 1e-4
    near = points.copy()
    near[:19] = np.stack((
        np.linspace(-60, 60, 19),
        delta * np.sin(np.arange(19)),
        np.full(19, 520.0),
    ), axis=1)
    # Confirm this fixture is genuinely below the contract threshold.
    sc = near[:19] - near[:19].mean(0)
    singular = np.linalg.svd((sc.T @ (skull - skull.mean(0))) / 19, compute_uv=False)
    assert singular[1] <= spec.GEOMETRY_EPS * singular[0]

    frame = hide(stereo.frame(near), "cam0", [16])
    result = evaluate(cli, stereo, frame)
    assert result.safety.skull_common_count == 18
    assert result.safety.cutoff_laser and has_reason(result, Reason.INVALID_SKULL_FIT)
    assert not result.safety.reproj_valid
    assert result.points[16].source == Source.MISSING
    assert all(result.points[i].source != Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT))

    # Just above the threshold the fit is attempted; the RMSE gate must then fire.
    above = points.copy()
    above[:19] = np.stack((
        np.linspace(-60, 60, 19),
        1e-3 * np.sin(np.arange(19)),
        np.full(19, 520.0),
    ), axis=1)
    result = evaluate(cli, stereo, hide(stereo.frame(above), "cam0", [16]))
    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.REPROJ_RMSE_TOO_HIGH)
    assert not has_reason(result, Reason.INVALID_SKULL_FIT)
    assert result.safety.reproj_rmse_px > spec.MAX_REPROJ_RMSE_PX
    assert all(result.points[i].source != Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT))


def test_mirror_reflection_never_produces_an_improper_rotation(cli, stereo, points, skull):
    """Reflected observations are cut off and R_s stays right-handed (det == +1).

    Spec line 47 requires the SVD determinant correction; it does *not* mandate
    INVALID_SKULL_FIT for a reflection.  With 19 points the best proper fit has a
    huge residual, so the RMSE gate is the correct rejecting reason.  The eye
    centre exposes Z_s = (m(P0,P1) - E_L) / 13, which must match the
    determinant-corrected Umeyama axis, never the reflected (improper) one.
    """
    mirror = np.diag([1.0, 1.0, -1.0])  # det == -1
    head = skull * 1.07 @ mirror.T + [0, 0, 500]
    frame = stereo.frame(np.vstack((head, NECK)))
    result = evaluate(cli, stereo, frame)

    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.REPROJ_RMSE_TOO_HIGH) or \
        has_reason(result, Reason.INVALID_SKULL_FIT)
    assert result.safety.reproj_valid and result.safety.reproj_rmse_px > spec.MAX_REPROJ_RMSE_PX
    assert all(result.points[i].source == Source.TRIANGULATED
               for i in range(spec.SKULL_COUNT))  # no fill is permitted

    used = list(range(spec.SKULL_COUNT))
    observed = np.array([result.points[i].xyz_cam0_mm for i in used])
    _, proper, _ = umeyama_fit(skull, observed, proper=True)
    _, improper, _ = umeyama_fit(skull, observed, proper=False)
    assert np.linalg.det(proper) > 0
    assert np.linalg.det(improper) < 0

    assert result.safety.eye_spheres_valid
    midpoint = (observed[0] + observed[1]) / 2
    implied_z = (midpoint - np.array(result.safety.left_eye_center_cam0_mm)) / 13.0
    assert np.linalg.norm(implied_z) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(implied_z, proper[:, 2], atol=1e-6)
    assert np.linalg.norm(implied_z - improper[:, 2]) > 0.1


def test_near_coplanar_reflection_uses_determinant_corrected_fit(cli, stereo, skull):
    """A near-coplanar reflection passes the RMSE gate, so det(+1) is observable.

    Four eye-corner points are almost coplanar; reflecting them across their own
    best-fit plane is almost a proper rotation (sub-0.01 px residual).  The core
    must still emit the determinant-corrected Sim3, i.e. Z_s from the proper
    Umeyama fit, not the mirrored axis.
    """
    idx = [0, 1, 2, 3]
    head = skull * 1.07 @ np.diag([1.0, -1.0, -1.0]) + [0, 0, 500]
    source = head[idx]
    centre = source.mean(0)
    normal = np.linalg.svd(source - centre)[2][2]
    reflected = (source - centre) @ (np.eye(3) - 2 * np.outer(normal, normal)).T + centre
    points = np.vstack((head, NECK))
    points[idx] = reflected

    frame = hide(stereo.frame(points), "cam0", set(range(19)) - set(idx))
    result = evaluate(cli, stereo, frame)
    assert result.safety.skull_common_count == 4
    assert result.safety.reproj_valid
    assert result.safety.reproj_rmse_px <= spec.MAX_REPROJ_RMSE_PX
    assert not result.safety.cutoff_laser
    assert result.safety.eye_spheres_valid
    assert all(result.points[i].source == Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT) if i not in idx)

    observed = np.array([result.points[i].xyz_cam0_mm for i in idx])
    _, proper, _ = umeyama_fit(skull[idx], observed, proper=True)
    _, improper, _ = umeyama_fit(skull[idx], observed, proper=False)
    assert np.linalg.det(proper) == pytest.approx(1.0, abs=1e-9)
    assert np.linalg.det(improper) == pytest.approx(-1.0, abs=1e-9)

    midpoint = (observed[0] + observed[1]) / 2
    implied_z = (midpoint - np.array(result.safety.left_eye_center_cam0_mm)) / 13.0
    np.testing.assert_allclose(implied_z, proper[:, 2], atol=1e-6)
    assert np.linalg.norm(implied_z - improper[:, 2]) > 0.1


def test_rmse_gate_keeps_the_outlier_in_the_denominator(cli, stereo, points, skull):
    """One 3D outlier sized so E_H = 4.05 px over all H -> REPROJ, no fill.

    The reported RMSE must equal the independent all-H reference (which keeps
    the outlier in both numerator and denominator), and must be far above the
    trimmed value that a cheating implementation would report.
    """
    hidden = 16
    used = [i for i in range(spec.SKULL_COUNT) if i != hidden]
    amount, moved = bisect_outlier(
        stereo, skull, points, used, 4.05, np.array([60.0, -45.0, 20.0]),
    )
    assert amount > 0
    frame = hide(stereo.frame(moved, Target.NASOLABIAL_LEFT), "cam0", [hidden])
    result = evaluate(cli, stereo, frame)

    assert result.safety.skull_common_count == len(used)
    assert result.safety.reproj_valid
    assert result.safety.reproj_rmse_px > spec.MAX_REPROJ_RMSE_PX
    assert result.safety.reproj_rmse_px == pytest.approx(4.05, abs=1e-6)
    assert result.safety.cutoff_laser and has_reason(result, Reason.REPROJ_RMSE_TOO_HIGH)
    # The outlier is measured (TRIANGULATED) but the missing slot must not be filled.
    assert result.points[12].source == Source.TRIANGULATED
    assert result.points[hidden].source == Source.MISSING
    assert all(result.points[i].source != Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT))

    # Independent all-H reference must match the firmware value bit-for-bit-ish.
    observed = moved[:spec.SKULL_COUNT]
    expected = reference_rmse(stereo, skull, observed, used)
    assert result.safety.reproj_rmse_px == pytest.approx(expected, abs=1e-6)
    # A trimmed denominator (dropping P12 from the sum but keeping the fit)
    # would report ~1.69 px; the core must keep the outlier in numerator and
    # denominator.  The exact all-H match above already proves it.
    trimmed = trimmed_rmse(stereo, skull, observed, used, 12)
    assert trimmed < 0.5 * result.safety.reproj_rmse_px


def test_rmse_below_four_px_still_backfills(cli, stereo, points, skull):
    """E_H = 3.9 px < 4.0 -> no REPROJ and the occluded slot is TEMPLATE_FILLED."""
    hidden = 16
    used = [i for i in range(spec.SKULL_COUNT) if i != hidden]
    _, moved = bisect_outlier(
        stereo, skull, points, used, 3.9, np.array([60.0, -45.0, 20.0]),
    )
    result = evaluate(cli, stereo, hide(stereo.frame(moved), "cam0", [hidden]))
    assert result.safety.reproj_valid
    assert result.safety.reproj_rmse_px < spec.MAX_REPROJ_RMSE_PX
    assert not has_reason(result, Reason.REPROJ_RMSE_TOO_HIGH)
    assert not result.safety.cutoff_laser
    assert result.points[hidden].source == Source.TEMPLATE_FILLED


# ===========================================================================
# 2. single-camera glare suppression and non-finite zero-weight slots
# ===========================================================================
@pytest.mark.parametrize("cam", ["cam0", "cam1"])
@pytest.mark.parametrize("index", [7, 8, 9, 10])
def test_glare_zero_weight_is_excluded_from_the_dlt(cli, stereo, points, cam, index):
    """A red-saturated point must never enter the DLT; Umeyama backfills it."""
    # An extreme wrong pixel that would produce a >100 mm depth flyer if used.
    frame = edit_obs(stereo.frame(points), cam, [index],
                     lambda o: replace(o, u_px=2.0, v_px=3.0, glare_weight=0.0))
    result = evaluate(cli, stereo, frame)

    assert result.safety.skull_common_count == 18
    assert not result.safety.cutoff_laser
    assert result.points[index].source == Source.TEMPLATE_FILLED
    np.testing.assert_allclose(result.points[index].xyz_cam0_mm, points[index], atol=1e-6)
    # No flying points anywhere: the whole cloud stays in the 50 cm working range.
    for point in result.points:
        assert 300.0 < point.xyz_cam0_mm[2] < 700.0


@pytest.mark.parametrize("cam", ["cam0", "cam1"])
@pytest.mark.parametrize("index", [7, 10])
def test_weight_product_below_min_confidence_is_excluded(cli, stereo, points, cam, index):
    """confidence * glare_weight < min_confidence excludes the observation."""
    frame = edit_obs(stereo.frame(points), cam, [index],
                     lambda o: replace(o, u_px=1.0, v_px=1.0,
                                       confidence=0.4, glare_weight=0.3))
    result = evaluate(cli, stereo, frame)
    assert result.safety.skull_common_count == 18
    assert result.points[index].source == Source.TEMPLATE_FILLED
    np.testing.assert_allclose(result.points[index].xyz_cam0_mm, points[index], atol=1e-6)
    assert not result.safety.cutoff_laser


def test_weight_exactly_at_min_confidence_is_used(cli, stereo, points):
    """Spec says both weights must *reach* min_confidence (>=), boundary passes."""
    frame = with_gate(stereo.frame(points), min_confidence=0.5)
    frame = edit_obs(frame, "cam0", [7], lambda o: replace(o, confidence=0.5, glare_weight=1.0))
    result = evaluate(cli, stereo, frame)
    assert result.points[7].source == Source.TRIANGULATED
    assert result.safety.skull_common_count == 19
    assert not result.safety.cutoff_laser


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf],
                         ids=["nan", "posinf", "neginf"])
@pytest.mark.parametrize("field", ["u_px", "v_px", "confidence", "glare_weight"])
def test_nonfinite_in_zero_weight_slot_still_cuts_off(cli, stereo, points, value, field):
    """The full-input non-finite scan must include weight-zero observations."""
    def poison(obs):
        if field in ("confidence", "glare_weight"):
            return replace(obs, **{field: value})
        return replace(obs, confidence=0.0, glare_weight=0.0, **{field: value})

    frame = edit_obs(stereo.frame(points), "cam1", [17], poison)
    result = evaluate(cli, stereo, frame)
    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.NONFINITE_INPUT)
    assert not result.safety.eye_spheres_valid


@pytest.mark.parametrize("field", [
    "min_confidence", "spot_reff_mm", "head_speed_mm_s",
    "post_eval_delay_s", "eyelid_clearance_mm",
])
def test_nonfinite_gate_scalar_cuts_off(cli, stereo, points, field):
    frame = with_gate(stereo.frame(points), **{field: math.nan})
    result = evaluate(cli, stereo, frame)
    assert result.safety.cutoff_laser and has_reason(result, Reason.NONFINITE_INPUT)


def test_nonfinite_beam_and_used_observation_cut_off(cli, stereo, points):
    frame = stereo.frame(points)
    for poisoned in (
        with_beam(frame, (math.nan, 0.0, 0.0), (0.0, 0.0, 1.0)),
        with_beam(frame, (0.0, 140.0, 0.0), (math.inf, 0.0, 1.0)),
        edit_obs(frame, "cam0", [6], lambda o: replace(o, v_px=-math.inf)),
    ):
        result = evaluate(cli, stereo, poisoned)
        assert result.safety.cutoff_laser
        assert has_reason(result, Reason.NONFINITE_INPUT)


# ===========================================================================
# 3. dynamic eye safety spheres
# ===========================================================================
@pytest.mark.parametrize("scale", [0.85, 1.15])
def test_eye_recess_is_fixed_13_mm_regardless_of_head_scale(cli, stereo, skull, scale):
    """E = m(P0,P1) - 13 mm * Z_s; the 13 mm must not be multiplied by s."""
    rot = rotation(11)
    head = skull * scale @ rot.T + [10, -20, 520]
    result = evaluate(cli, stereo, stereo.frame(np.vstack((head, NECK))))

    assert not result.safety.cutoff_laser
    assert result.safety.eye_spheres_valid
    midpoint = (np.array(result.points[0].xyz_cam0_mm) + np.array(result.points[1].xyz_cam0_mm)) / 2
    left = np.array(result.safety.left_eye_center_cam0_mm)
    right_mid = (np.array(result.points[2].xyz_cam0_mm) + np.array(result.points[3].xyz_cam0_mm)) / 2
    right = np.array(result.safety.right_eye_center_cam0_mm)
    for eye, mid in ((left, midpoint), (right, right_mid)):
        assert np.linalg.norm(eye - mid) == pytest.approx(13.0, abs=1e-6)
        np.testing.assert_allclose((mid - eye) / 13.0, rot[:, 2], atol=1e-6)
    # A scaled recess would be 13*s, i.e. 11.05 mm or 14.95 mm: reject that.
    assert abs(np.linalg.norm(left - midpoint) - 13.0 * scale) > 0.1


def test_safe_radius_grows_with_head_speed_and_cuts_before_the_old_sphere(cli, stereo, points):
    """A ray 2 mm outside the static sphere must cut when R_safe expands."""
    gate = spec.GateInput(1_010_100, 50, 500, 0.5, 5, 0, 0.01, 2,
                          (0, 140, 0), (0, 0, 1))
    frame = stereo.frame(points, Target.NONE, gate=gate)
    static = evaluate(cli, stereo, frame)
    assert static.safety.eye_spheres_valid
    eye = np.array(static.safety.left_eye_center_cam0_mm)
    radius = static.safety.eye_safe_radius_mm
    assert radius == pytest.approx(15.0 + 5.0 + 0.0, abs=1e-12)

    origin = eye + np.array([radius + 2.0, 0.0, -100.0])
    static_ray = with_beam(frame, origin, [0, 0, 1])
    result = evaluate(cli, stereo, static_ray)
    assert not has_reason(result, Reason.EYE_SPHERE_INTRUSION)

    fast = replace(with_beam(frame, origin, [0, 0, 1]), gate=replace(
        gate, head_speed_mm_s=400.0,
        beam_origin_cam0_mm=tuple(map(float, origin)), beam_direction_cam0=(0, 0, 1),
    ))
    result = evaluate(cli, stereo, fast)
    expected = 15.0 + 5.0 + 400.0 * (100e-6 + 0.01)
    assert result.safety.eye_safe_radius_mm == pytest.approx(expected, abs=1e-9)
    assert result.safety.cutoff_laser and has_reason(result, Reason.EYE_SPHERE_INTRUSION)


def test_grazing_inside_and_backward_rays(cli, stereo, points):
    """<= radius cuts (grazing included); origin inside cuts; k=0 behind does not."""
    frame = stereo.frame(points, Target.NONE)
    measured = evaluate(cli, stereo, frame)
    eye = np.array(measured.safety.left_eye_center_cam0_mm)
    radius = measured.safety.eye_safe_radius_mm
    direction = [0.0, 0.0, 1.0]

    grazing = exact_grazing_origin(eye, radius)
    assert c_ray_distance(eye, grazing, direction) == radius
    result = evaluate(cli, stereo, with_beam(frame, grazing, direction))
    assert result.safety.cutoff_laser and has_reason(result, Reason.EYE_SPHERE_INTRUSION)

    outside = [grazing[0] + 1e-6, grazing[1], grazing[2]]
    assert c_ray_distance(eye, outside, direction) > radius
    result = evaluate(cli, stereo, with_beam(frame, outside, direction))
    assert not has_reason(result, Reason.EYE_SPHERE_INTRUSION)

    inside = evaluate(cli, stereo, with_beam(frame, eye, direction))
    assert has_reason(inside, Reason.EYE_SPHERE_INTRUSION)

    # Eye behind the origin (k clamps to 0) but still inside R_safe: must cut.
    behind_inside = eye + np.array([0.0, 0.0, radius / 2])
    assert c_ray_distance(eye, behind_inside, direction) == pytest.approx(radius / 2)
    result = evaluate(cli, stereo, with_beam(frame, behind_inside, direction))
    assert has_reason(result, Reason.EYE_SPHERE_INTRUSION)

    # Eye behind the origin and outside R_safe: the clamp must not invent a hit.
    behind = eye + np.array([0.0, 0.0, 100.0])
    result = evaluate(cli, stereo, with_beam(frame, behind, direction))
    assert c_ray_distance(eye, behind, direction) > radius
    assert not has_reason(result, Reason.EYE_SPHERE_INTRUSION)


def test_actual_and_planned_rays_are_both_enforced(cli, stereo, points):
    """Either the real ray or the planned aiming ray entering a sphere cuts."""
    frame = stereo.frame(points)
    reference = evaluate(cli, stereo, frame)
    assert not reference.safety.cutoff_laser
    centre = np.array(reference.target.center_cam0_mm)
    eye = np.array(reference.safety.left_eye_center_cam0_mm)
    radius = reference.safety.eye_safe_radius_mm

    # actual ray safe (perpendicular to E-O) but planned ray passes through E
    away = eye + 200.0 * (eye - centre) / np.linalg.norm(eye - centre)
    perpendicular = np.cross(eye - away, [0.0, 0.0, 1.0])
    perpendicular /= np.linalg.norm(perpendicular)
    assert c_ray_distance(eye, away, perpendicular) > radius
    result = evaluate(cli, stereo, with_beam(frame, away, perpendicular))
    assert has_reason(result, Reason.EYE_SPHERE_INTRUSION)

    # planned ray safe but the actual ray is aimed straight at E
    origin = centre + np.array([0.0, 0.0, 300.0])
    aimed = (eye - origin) / np.linalg.norm(eye - origin)
    result = evaluate(cli, stereo, with_beam(frame, origin, aimed))
    assert has_reason(result, Reason.EYE_SPHERE_INTRUSION)


# ===========================================================================
# 4. conservative nasolabial bias (5 cm spot envelope)
# ===========================================================================
def _nasolabial_reference(result, frame, spot: float, lid: float, up):
    eyes = np.array([result.safety.left_eye_center_cam0_mm,
                     result.safety.right_eye_center_cam0_mm])
    age = (frame.gate.eval_timestamp_us
           - min(frame.cam0.timestamp_us, frame.cam1.timestamp_us)) * 1e-6
    movement = frame.gate.head_speed_mm_s * (age + frame.gate.post_eval_delay_s)
    y_max = (min(up @ eyes[0], up @ eyes[1]) - 15.0 - movement
             - spot / math.cos(math.radians(35.0)) - lid)
    return eyes, movement, y_max


@pytest.mark.parametrize(("target", "a_index", "m_index"), [
    (Target.NASOLABIAL_LEFT, 7, 9),    # A = P7, M = P9
    (Target.NASOLABIAL_RIGHT, 8, 10),  # A = P8, M = P10
])
@pytest.mark.parametrize(("spot", "lid"), [
    (25.0, 2.0),      # circular 5 cm nominal envelope
    (35.36, 2.0),     # 5 cm x 5 cm square circumscribed circle
    (35.36, 10.0),    # forces a real bias (lambda > 0.5)
    (5.0, 48.0),      # forces a real bias (lambda > 0.5)
])
def test_nasolabial_bias_formula_and_envelope(cli, stereo, points, skull, target,
                                              a_index, m_index, spot, lid):
    """C = A + lambda(M-A) must satisfy U.C <= y_max and keep the lid clearance."""
    gate = spec.GateInput(1_010_100, 50, 500, 0.5, spot, 20, 0.002, lid,
                          (0, 140, 0), (0, 0, 1))
    frame = stereo.frame(points, target, gate=gate)
    result = evaluate(cli, stereo, frame)
    assert result.target.valid and not result.safety.cutoff_laser

    _, rot, _ = axes_from_result(result, skull)
    up = rot[:, 1]
    a = np.array(result.points[a_index].xyz_cam0_mm)
    m = np.array(result.points[m_index].xyz_cam0_mm)
    eyes, movement, y_max = _nasolabial_reference(result, frame, spot, lid, up)

    offset = (up @ a - y_max) / (up @ (a - m))
    lam = max(0.5, offset)
    assert 0.5 <= lam <= 1.0
    expected = a + lam * (m - a)
    np.testing.assert_allclose(result.target.center_cam0_mm, expected, atol=1e-7)
    assert up @ np.array(result.target.center_cam0_mm) <= y_max + 1e-9
    # Envelope edge plus eyelid clearance stays below the eye protection band.
    edge = up @ np.array(result.target.center_cam0_mm) + spot / math.cos(math.radians(35.0))
    assert edge + lid <= min(up @ eyes[0], up @ eyes[1]) - 15.0 - movement + 1e-9


@pytest.mark.parametrize(("target", "a_index", "m_index"), [
    (Target.NASOLABIAL_LEFT, 7, 9),
    (Target.NASOLABIAL_RIGHT, 8, 10),
])
def test_nasolabial_bias_is_strictly_safer_than_the_plain_midpoint(cli, stereo, points,
                                                                   skull, target,
                                                                   a_index, m_index):
    """When lambda > 0.5 the biased centre is lower than m(A,M), which would violate."""
    lid = 48.0
    gate = spec.GateInput(1_010_100, 50, 500, 0.5, 5.0, 20, 0.002, lid,
                          (0, 140, 0), (0, 0, 1))
    frame = stereo.frame(points, target, gate=gate)
    result = evaluate(cli, stereo, frame)
    assert result.target.valid

    _, rot, _ = axes_from_result(result, skull)
    up = rot[:, 1]
    a = np.array(result.points[a_index].xyz_cam0_mm)
    m = np.array(result.points[m_index].xyz_cam0_mm)
    _, _, y_max = _nasolabial_reference(result, frame, 5.0, lid, up)
    centre = np.array(result.target.center_cam0_mm)
    midpoint = (a + m) / 2

    assert up @ centre < up @ midpoint           # moved toward the mouth
    assert up @ midpoint > y_max                 # plain midpoint would breach
    assert up @ centre <= y_max + 1e-9           # biased centre is safe


@pytest.mark.parametrize("target", [Target.NASOLABIAL_LEFT, Target.NASOLABIAL_RIGHT])
@pytest.mark.parametrize(("spot", "speed", "lid"), [
    (25.0, 20.0, 100.0),      # lid clearance alone makes lambda > 1
    (35.36, 20.0, 48.0),      # large square envelope + clearance
    (5.0, 30000.0, 2.0),      # head speed makes the segment solution impossible
])
def test_nasolabial_unavailable_when_lambda_exceeds_one(cli, stereo, points, target,
                                                        spot, speed, lid):
    """No in-segment solution -> TARGET_UNAVAILABLE and cutoff, target zeroed."""
    gate = spec.GateInput(1_010_100, 50, 500, 0.5, spot, speed, 0.002, lid,
                          (0, 140, 0), (0, 0, 1))
    result = evaluate(cli, stereo, stereo.frame(points, target, gate=gate))
    assert result.safety.cutoff_laser and has_reason(result, Reason.TARGET_UNAVAILABLE)
    assert not result.target.valid
    assert result.target.center_cam0_mm == (0.0, 0.0, 0.0)
    assert result.target.normal_cam0 == (0.0, 0.0, 0.0)


# ===========================================================================
# 5. incidence boundary and back-facing rays
# ===========================================================================
# Neck geometry chosen so the NECK_FRONT outward normal has an exactly -1 z
# component: X_n = (1,0,0), Y_n = (0,-1,0), Z_n = X_n x Y_n = (0,0,-1).
# (The DLT leaves ~1e-12 transverse noise; the z component is exact.)
AXIS_NECK = np.array([
    [0.0, 250.0, 600.0], [0.0, 150.0, 600.0],
    [30.0, 150.0, 600.0], [-30.0, 150.0, 600.0],
    [50.0, 200.0, 600.0], [-50.0, 200.0, 600.0],
])


def _axis_frame(cli, stereo, skull):
    head = skull @ np.diag([1.0, -1.0, -1.0]) + [0, 0, 500]
    frame = stereo.frame(np.vstack((head, AXIS_NECK)), Target.NECK_FRONT)
    reference = evaluate(cli, stereo, frame)
    assert reference.target.valid
    normal = np.array(reference.target.normal_cam0)
    # The axis-aligned neck is constructed so this normal is exact, which makes
    # the 35.0 deg equality test a comparison against the contract literal.
    np.testing.assert_allclose(normal, [0.0, 0.0, -1.0], atol=1e-9)
    return frame, normal


def _direction_at(normal, degrees: float):
    """Unit beam direction whose angle to the outward normal is ``degrees``.

    The transverse phase cancels the normal's tiny x/y components so the exact
    35.0 deg case compares equal to NIR25_COS_LIMIT in double arithmetic.
    """
    c = math.cos(math.radians(degrees))
    s = math.sqrt(max(0.0, 1.0 - c * c))
    phase = math.atan2(-normal[0], normal[1]) if (normal[0] or normal[1]) else 0.0
    return [s * math.cos(phase), s * math.sin(phase), c]


def _c_cosine(normal, direction) -> float:
    length = math.hypot(math.hypot(direction[0], direction[1]), direction[2])
    unit = [x / length for x in direction]
    return -(normal[0] * unit[0] + normal[1] * unit[1] + normal[2] * unit[2])


def test_incidence_boundary_349_passes_350_passes_351_cuts(cli, stereo, skull):
    """phi <= 35.0 passes (equality included); phi > 35.0 cuts and sets TURN_HEAD."""
    frame, normal = _axis_frame(cli, stereo, skull)
    limit = cos_limit()
    assert limit == math.cos(math.radians(35.0))

    for degrees in (34.9, 35.0):
        direction = _direction_at(normal, degrees)
        if degrees == 35.0:
            # Force the double dot product onto the exact contract literal.
            assert _c_cosine(normal, direction) == limit
        result = evaluate(cli, stereo, with_beam(frame, [0, 140, 0], direction))
        assert result.safety.incidence_valid
        assert result.safety.incidence_deg == pytest.approx(degrees, abs=1e-9)
        assert not has_reason(result, Reason.INCIDENCE_TOO_LARGE)
        assert not result.safety.cutoff_laser
        assert result.safety.guidance_flags == spec.GuidanceFlag.NONE

    direction = _direction_at(normal, 35.1)
    result = evaluate(cli, stereo, with_beam(frame, [0, 140, 0], direction))
    assert result.safety.incidence_valid
    assert result.safety.incidence_deg == pytest.approx(35.1, abs=1e-9)
    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.INCIDENCE_TOO_LARGE)
    assert result.safety.guidance_flags == spec.GuidanceFlag.TURN_HEAD
    # target.valid stays true for diagnostics even though the gate fired.
    assert result.target.valid

    # A one-nanounit step on the cosine on each side of the exact literal.
    for delta, cuts in ((-1e-9, True), (1e-9, False)):
        direction = [math.sqrt(max(0.0, 1.0 - (limit + delta) ** 2)), 0.0, limit + delta]
        cosine = _c_cosine(normal, direction)
        assert bool(cosine < limit) is cuts
        result = evaluate(cli, stereo, with_beam(frame, [0, 140, 0], direction))
        assert has_reason(result, Reason.INCIDENCE_TOO_LARGE) is cuts


def test_incidence_is_max_of_actual_and_planned(cli, stereo, skull):
    """incidence_deg = max(phi_actual, phi_plan) for both orderings."""
    frame, normal = _axis_frame(cli, stereo, skull)
    centre = np.array(evaluate(cli, stereo, frame).target.center_cam0_mm)

    plan_40 = np.array(_direction_at(normal, 40.0))
    origin = centre - 300.0 * plan_40
    result = evaluate(cli, stereo, with_beam(frame, origin, _direction_at(normal, 10.0)))
    assert result.safety.incidence_deg == pytest.approx(40.0, abs=1e-6)
    assert has_reason(result, Reason.INCIDENCE_TOO_LARGE)

    plan_0 = np.array(_direction_at(normal, 0.0))
    origin = centre - 300.0 * plan_0
    result = evaluate(cli, stereo, with_beam(frame, origin, _direction_at(normal, 40.0)))
    assert result.safety.incidence_deg == pytest.approx(40.0, abs=1e-6)
    assert has_reason(result, Reason.INCIDENCE_TOO_LARGE)

    origin = centre - 300.0 * plan_0
    result = evaluate(cli, stereo, with_beam(frame, origin, _direction_at(normal, 34.9)))
    assert result.safety.incidence_deg == pytest.approx(34.9, abs=1e-6)
    assert not result.safety.cutoff_laser


@pytest.mark.parametrize("degrees", [90.0, 120.0, 150.0, 179.0])
def test_back_facing_incidence_is_not_folded_by_abs(cli, stereo, skull, degrees):
    """The anatomical outward reference keeps back-facing angles > 90 deg."""
    frame, normal = _axis_frame(cli, stereo, skull)
    result = evaluate(cli, stereo, with_beam(frame, [0, 140, 0],
                                             _direction_at(normal, degrees)))
    assert result.safety.incidence_valid
    assert result.safety.incidence_deg == pytest.approx(degrees, abs=1e-9)
    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.INCIDENCE_TOO_LARGE)
    assert result.safety.guidance_flags == spec.GuidanceFlag.TURN_HEAD


def test_anatomical_normal_sign_under_180_degree_head_yaw(cli, stereo, points):
    """A head facing away flips the normal to stay anatomical -> angle > 90 deg."""
    head = points[:19].copy()
    centre = head.mean(0)
    head = (head - centre) @ yaw(180).T + centre
    result = evaluate(cli, stereo, stereo.frame(np.vstack((head, points[19:])),
                                                Target.NASOLABIAL_LEFT))
    assert result.target.valid
    assert result.safety.incidence_valid
    assert result.safety.incidence_deg > 90.0
    assert result.safety.cutoff_laser
    assert has_reason(result, Reason.INCIDENCE_TOO_LARGE)


# ===========================================================================
# 6. skull / neck decoupling
# ===========================================================================
def test_neck_perturbation_leaves_the_skull_solution_bit_identical(cli, stereo, points):
    """Neck motion must not touch H, the Sim3 fit, RMSE or the eye spheres."""
    base = evaluate(cli, stereo, stereo.frame(points, Target.NONE))
    moved_neck = ((NECK - NECK.mean(0)) @ yaw(75).T + NECK.mean(0)) + [40, -30, 25]
    perturbed = evaluate(cli, stereo,
                         stereo.frame(np.vstack((points[:19], moved_neck)), Target.NONE))

    assert base.safety.skull_common_count == perturbed.safety.skull_common_count == 19
    assert bits(base.safety.reproj_rmse_px) == bits(perturbed.safety.reproj_rmse_px)
    assert base.safety.reproj_valid == perturbed.safety.reproj_valid
    assert bits(base.safety.eye_safe_radius_mm) == bits(perturbed.safety.eye_safe_radius_mm)
    for eye in ("left_eye_center_cam0_mm", "right_eye_center_cam0_mm"):
        assert tuple(map(bits, getattr(base.safety, eye))) == \
            tuple(map(bits, getattr(perturbed.safety, eye)))
    for i in range(spec.SKULL_COUNT):
        assert point_bits(base, i) == point_bits(perturbed, i)
    # Sanity: the neck really did move.
    assert max(np.max(np.abs(np.array(base.points[i].xyz_cam0_mm)
                             - np.array(perturbed.points[i].xyz_cam0_mm)))
               for i in range(spec.SKULL_COUNT, spec.POINT_COUNT)) > 10.0


def test_skull_rotation_leaves_the_neck_points_bit_identical(cli, stereo, points):
    """Rotating the skull must not drag the independently triangulated neck."""
    base = evaluate(cli, stereo, stereo.frame(points, Target.NONE))
    head = points[:19].copy()
    centre = head.mean(0)
    rotated = (head - centre) @ yaw(60).T + centre
    result = evaluate(cli, stereo, stereo.frame(np.vstack((rotated, points[19:])),
                                                Target.NONE))
    for i in range(spec.SKULL_COUNT, spec.POINT_COUNT):
        assert point_bits(base, i) == point_bits(result, i)
    assert max(np.max(np.abs(np.array(base.points[i].xyz_cam0_mm)
                             - np.array(result.points[i].xyz_cam0_mm)))
               for i in range(spec.SKULL_COUNT)) > 10.0


@pytest.mark.parametrize("index", [19, 20, 21, 22, 23, 24])
def test_missing_neck_point_is_never_template_filled(cli, stereo, points, index):
    """Neck slots stay MISSING even while all 19 skull slots are filled."""
    frame = hide(stereo.frame(points, Target.NECK_FRONT), "cam0", [index])
    result = evaluate(cli, stereo, frame)
    assert result.safety.skull_common_count == 19
    assert result.safety.reproj_valid
    assert result.points[index].source == Source.MISSING
    assert result.points[index].xyz_cam0_mm == (0.0, 0.0, 0.0)
    assert all(result.points[i].source != Source.TEMPLATE_FILLED
               for i in range(spec.SKULL_COUNT, spec.POINT_COUNT))
    assert all(result.points[i].source == Source.TRIANGULATED
               for i in range(spec.SKULL_COUNT, spec.POINT_COUNT) if i != index)
    # A neck target needs all independently triangulated frame points.
    assert not result.target.valid
    assert result.safety.cutoff_laser and has_reason(result, Reason.TARGET_UNAVAILABLE)


@pytest.mark.parametrize(("target", "required", "not_required"), [
    # v1 table anchors: FRONT {19,20}, LEFT {21,23,20}, RIGHT {22,24,20}.
    # FRONT's +Z_n needs the full P21..P24 frame; LEFT/RIGHT use only +X_n
    # (P23,P24), so the shared frame additionally demands P22 (LEFT) and P21
    # (RIGHT).  That superset is fail-closed, never unsafe, and is pinned here.
    (Target.NECK_FRONT, (19, 20, 21, 22, 23, 24), ()),
    (Target.NECK_LEFT, (20, 21, 22, 23, 24), (19,)),
    (Target.NECK_RIGHT, (20, 21, 22, 23, 24), (19,)),
])
def test_neck_targets_require_independent_neck_points(cli, stereo, points, target,
                                                      required, not_required):
    """A successful skull fit cannot substitute for missing neck anchors.

    The incidence gate may legitimately cut a valid side-neck target (its normal
    faces away from the beam), so availability is judged by target.valid and the
    TARGET_UNAVAILABLE bit, not by the overall laser decision.
    """
    frame = stereo.frame(points, target)
    clean = evaluate(cli, stereo, frame)
    assert clean.target.valid
    assert not has_reason(clean, Reason.TARGET_UNAVAILABLE)

    for missing in required:
        result = evaluate(cli, stereo, hide(frame, "cam0", [missing]))
        assert result.safety.skull_common_count == 19  # skull fit still succeeds
        assert result.safety.reproj_valid
        assert not result.target.valid
        assert has_reason(result, Reason.TARGET_UNAVAILABLE)
        assert result.safety.cutoff_laser

    # Points outside this target's anchor/frame set must not be demanded.
    for missing in not_required:
        result = evaluate(cli, stereo, hide(frame, "cam0", [missing]))
        assert result.target.valid
        assert not has_reason(result, Reason.TARGET_UNAVAILABLE)

    # Degenerate neck frame: P23 == P24 makes X_n zero for every neck target.
    degenerate = points.copy()
    degenerate[24] = degenerate[23]
    result = evaluate(cli, stereo, stereo.frame(degenerate, target))
    assert result.safety.skull_common_count == 19
    assert not result.target.valid
    assert has_reason(result, Reason.TARGET_UNAVAILABLE)


# ===========================================================================
# 7. timestamps, stream monotonicity and wire tampering
# ===========================================================================
def _timed_frame(stereo, points, t0, t1, t_eval, **gate_changes):
    frame = stereo.frame(points)
    gate = replace(frame.gate, eval_timestamp_us=t_eval, **gate_changes)
    return replace(frame,
                   cam0=replace(frame.cam0, timestamp_us=t0),
                   cam1=replace(frame.cam1, timestamp_us=t1),
                   gate=gate)


def test_unsigned_timestamp_underflow_is_never_accepted(cli, stereo, points):
    """eval < max(t0,t1) must cut even at the top of the u64 timestamp range."""
    big = spec.MAX_TIMESTAMP_US
    t0 = big - 1000
    frame = _timed_frame(stereo, points, t0, t0 + 500, t0 + 500,
                         max_pair_skew_us=500, max_frame_age_us=500)
    result = evaluate(cli, stereo, frame)
    assert not result.safety.cutoff_laser  # near-MAX timestamps are legal

    # One microsecond below the newer capture, and at the bottom of the range.
    for t1, eval_time in ((t0 + 500, t0 + 499), (t0, t0 - 1), (t0, 0)):
        result = evaluate(cli, stereo, _timed_frame(
            stereo, points, t0, t1, eval_time,
            max_pair_skew_us=500, max_frame_age_us=500))
        assert result.safety.cutoff_laser
        assert has_reason(result, Reason.INVALID_TIMESTAMP)
        # No wrapped age may leak into the motion budget.
        assert not result.safety.eye_spheres_valid
        assert result.safety.eye_safe_radius_mm == 0.0


def test_timestamp_skew_and_age_boundaries(cli, stereo, points):
    """Budgets are inclusive on the approved value and exclusive one microsecond past."""
    t0 = 1_010_000
    result = evaluate(cli, stereo, _timed_frame(stereo, points, t0, t0 + 50, t0 + 100))
    assert not result.safety.cutoff_laser
    result = evaluate(cli, stereo, _timed_frame(stereo, points, t0, t0 + 51, t0 + 100))
    assert has_reason(result, Reason.INVALID_TIMESTAMP)

    result = evaluate(cli, stereo, _timed_frame(
        stereo, points, t0, t0, t0 + 100, max_frame_age_us=100))
    assert not result.safety.cutoff_laser
    result = evaluate(cli, stereo, _timed_frame(
        stereo, points, t0, t0, t0 + 100, max_frame_age_us=99))
    assert has_reason(result, Reason.INVALID_TIMESTAMP)

    for bad in (0, spec.MAX_TIMESTAMP_US + 1):
        result = evaluate(cli, stereo, _timed_frame(
            stereo, points, t0, t0, t0 + 100, max_frame_age_us=bad))
        assert has_reason(result, Reason.INVALID_TIMESTAMP)
    result = evaluate(cli, stereo, _timed_frame(
        stereo, points, t0, t0, t0 + 100, max_pair_skew_us=spec.MAX_TIMESTAMP_US + 1))
    assert has_reason(result, Reason.INVALID_TIMESTAMP)


def test_timestamps_above_the_contract_maximum_are_rejected(cli, stereo, points):
    big = spec.MAX_TIMESTAMP_US + 1
    for frame in (
        _timed_frame(stereo, points, big, big, big),
        _timed_frame(stereo, points, 1_010_000, 1_010_010, big),
    ):
        result = evaluate(cli, stereo, frame)
        assert result.safety.cutoff_laser and has_reason(result, Reason.INVALID_TIMESTAMP)


def test_replay_and_frame_id_regression_are_rejected(cli, stereo, points):
    frame = stereo.frame(points)
    later = stereo.frame(points, frame_id=11)
    first, replay, second = evaluate(cli, stereo, frame, frame, later)
    assert not first.safety.cutoff_laser
    assert replay.safety.cutoff_laser and has_reason(replay, Reason.INVALID_TIMESTAMP)
    assert not second.safety.cutoff_laser

    # Newer timestamps but a regressing / duplicate frame_id: the ID check alone
    # must reject, independently of the timestamp watermark.
    newer_time = _timed_frame(stereo, points, 1_011_000, 1_011_010, 1_011_100)
    for bad_id in (9, 10):
        result = evaluate(cli, stereo, frame, replace(newer_time, frame_id=bad_id))[1]
        assert result.safety.cutoff_laser
        assert has_reason(result, Reason.INVALID_TIMESTAMP)


def test_wire_tampering_is_rejected_and_requests_cutoff(cli, stereo, points, probe, tmp_path):
    """Magic/version/kind/size/CRC/payload/truncation all fail closed."""
    record = encode(stereo.frame(points))
    assert len(record) == spec.WIRE_HEADER_BYTES + spec.WIRE_INPUT_BYTES

    # CLI surface: no result may be emitted for an unauthenticated frame.
    for offset in (0, 4, 8, 12, 16, 20, 100, len(record) - 1):
        tampered = bytearray(record)
        tampered[offset] ^= 0x40
        run = run_raw(cli, stereo, bytes(tampered))
        assert run.returncode == 1 and run.stdout == b""
    # A clean EOF is not a decode failure; every partial record is.
    run = run_raw(cli, stereo, b"")
    assert run.returncode == 0 and run.stdout == b""
    for length in (10, 19, 20, 100, len(record) - 1):
        run = run_raw(cli, stereo, record[:length])
        assert run.returncode == 1 and run.stdout == b""
    run = run_raw(cli, stereo, record + b"\x00")
    assert run.returncode == 1  # first frame emitted, then the trailing byte fails

    # Driver surface: the cutoff callback must fire with INVALID_INPUT.
    wire = tmp_path / "frame.ni25"
    wire.write_bytes(record)
    subprocess.run([str(probe), str(stereo.path), str(wire)], check=True,
                   capture_output=True, text=True)


def test_json_channel_rejects_malformed_or_nonfinite_payloads(cli, stereo, points):
    frame = stereo.frame(points)
    message = {"contract_version": 1, "message_kind": 1, "payload": asdict(frame)}
    good = json.dumps(message, separators=(",", ":"))
    run = run_raw(cli, stereo, good.encode(), json_mode=True)
    assert run.returncode == 0 and run.stdout
    parsed = json.loads(run.stdout)
    assert parsed["message_kind"] == spec.MessageKind.FRAME_RESULT
    assert parsed["payload"]["safety"]["cutoff_laser"] is False

    cases = [
        good.replace('"frame_id":10', '"frame_id":10,"frame_id":10', 1),
        good.replace('"frame_id":10', '"frame_id":10,"bogus":1', 1),
        good.replace('"u_px":', '"u_px":NaN,"x":', 1),
        good.replace('"u_px":', '"u_px":1e999,"x":', 1),
        good.replace('"contract_version":1', '"contract_version":2', 1),
        good.replace('"message_kind":1', '"message_kind":2', 1),
        json.dumps({"contract_version": 1, "message_kind": 1,
                    "payload": {k: v for k, v in message["payload"].items() if k != "gate"}},
                   separators=(",", ":")),
    ]
    for text in cases:
        run = run_raw(cli, stereo, text.encode(), json_mode=True)
        assert run.returncode == 1 and run.stdout == b""
    run = run_raw(cli, stereo, (good + "x").encode(), json_mode=True)
    assert run.returncode == 1  # trailing garbage after a valid frame fails the stream

    # JSON object member order is not semantically significant.
    reordered = {"payload": dict(reversed(list(message["payload"].items()))),
                 "message_kind": 1, "contract_version": 1}
    run = run_raw(cli, stereo, json.dumps(reordered).encode(), json_mode=True)
    assert run.returncode == 0 and run.stdout


def test_json_and_binary_channels_agree(cli, stereo, points):
    """Both transports must produce the identical FrameResult for the same input."""
    frames = [stereo.frame(points), hide(stereo.frame(points), "cam0", [0, 1, 4])]
    binary = evaluate(cli, stereo, *frames)
    payload = b"".join(
        json.dumps({"contract_version": 1, "message_kind": 1, "payload": asdict(frame)},
                   separators=(",", ":")).encode()
        for frame in frames
    )
    run = run_raw(cli, stereo, payload, json_mode=True)
    assert run.returncode == 0
    for line, expected in zip(run.stdout.splitlines(), binary, strict=True):
        assert json.loads(line) == {
            "contract_version": 1, "message_kind": 2,
            "payload": json.loads(json.dumps(asdict(expected))),
        }


def test_invalid_protocol_values_cut_off_with_normalized_target(cli, stereo, points):
    """Unknown target ids normalize to NONE; bad beam norm / ranges are INVALID_INPUT."""
    frame = stereo.frame(points)
    unknown = evaluate(cli, stereo, replace(frame, target_id=255))
    assert unknown.safety.cutoff_laser and has_reason(unknown, Reason.INVALID_INPUT)
    assert unknown.target_id == Target.NONE

    for bad in (
        with_gate(frame, beam_direction_cam0=(0.0, 0.0, 1.000002)),
        with_gate(frame, beam_direction_cam0=(0.0, 0.0, 0.0)),
        with_gate(frame, min_confidence=0.0),
        with_gate(frame, min_confidence=1.0000001),
        with_gate(frame, spot_reff_mm=0.0),
        with_gate(frame, head_speed_mm_s=-1.0),
        with_gate(frame, post_eval_delay_s=0.0),
        with_gate(frame, eyelid_clearance_mm=0.0),
        edit_obs(frame, "cam1", [2], lambda o: replace(o, glare_weight=1.001)),
        edit_obs(frame, "cam0", [3], lambda o: replace(o, confidence=-0.001)),
    ):
        result = evaluate(cli, stereo, bad)
        assert result.safety.cutoff_laser
        assert has_reason(result, Reason.INVALID_INPUT)
        assert not has_reason(result, Reason.NONFINITE_INPUT)


def test_cutoff_result_zeroes_unavailable_fields(cli, stereo, points):
    """Invalid vectors are all-zero and validity flags gate the numeric fields."""
    frame = hide(stereo.frame(points, Target.NASOLABIAL_LEFT), "cam0",
                 set(range(spec.SKULL_COUNT)))
    result = evaluate(cli, stereo, frame)
    assert result.safety.cutoff_laser and has_reason(result, Reason.TOO_FEW_SKULL_POINTS)
    assert not result.safety.reproj_valid and result.safety.reproj_rmse_px == 0.0
    assert not result.safety.eye_spheres_valid
    assert result.safety.left_eye_center_cam0_mm == (0.0, 0.0, 0.0)
    assert result.safety.right_eye_center_cam0_mm == (0.0, 0.0, 0.0)
    assert result.safety.eye_safe_radius_mm == 0.0
    assert not result.target.valid
    assert result.target.center_cam0_mm == (0.0, 0.0, 0.0)
    assert result.target.normal_cam0 == (0.0, 0.0, 0.0)
    for i in range(spec.SKULL_COUNT):
        assert result.points[i].source == Source.MISSING
        assert result.points[i].xyz_cam0_mm == (0.0, 0.0, 0.0)
