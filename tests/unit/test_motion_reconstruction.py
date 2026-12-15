"""Offline C-path regression for motion 3D reconstruction and timestamps.

The browser motion page records /api/status verbatim.  These tests exercise the
same NI25 C code path that dualvisiond uses (wire decode -> nir25_evaluate ->
wire/JSON serialization) without touching a board, camera, or calibration file
in the repository.
"""

from dataclasses import replace
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from dualvision import spec_25pt as spec
from test_nir25_edge_core import StereoFixture, decode, encode, points, skull  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
EDGE = ROOT / "edge"
CORE = EDGE / "nir25"
Reason = spec.CutoffReason
Source = spec.PointSource
WIRE_RECORD_BYTES = spec.WIRE_HEADER_BYTES + spec.WIRE_RESULT_BYTES

PROBE_SOURCE = r"""
#include "nir25.h"
#include "nir25/json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc != 4) {
        fputs("usage: probe CALIB VERIFIED --wire|--json\n", stderr);
        return 2;
    }
    const bool verified = atoi(argv[2]) != 0;
    const bool json = strcmp(argv[3], "--json") == 0;
    if (!json && strcmp(argv[3], "--wire") != 0) {
        fputs("unknown output mode\n", stderr);
        return 2;
    }

    nir25_calibration_t calibration;
    if (!nir25_calibration_load(argv[1], &calibration)) {
        fputs("calibration load failed\n", stderr);
        return 3;
    }

    nir25_session_t session;
    nir25_init(&session, NULL, NULL);
    (void)nir25_configure(&session, &calibration, verified, 4.0, 0.25);

    uint8_t input[NIR25_INPUT_RECORD_BYTES];
    uint8_t output[NIR25_RESULT_RECORD_BYTES];
    while (fread(input, 1, sizeof(input), stdin) == sizeof(input)) {
        nir25_frame_input_t frame;
        if (!nir25_decode_input(input, sizeof(input), &frame)) {
            fputs("input decode failed\n", stderr);
            return 4;
        }
        nir25_frame_result_t result;
        nir25_evaluate(&session, &frame, &result);
        if (json) {
            if (!nir25_json_write(stdout, &result)) {
                return 5;
            }
        } else {
            nir25_encode_result(&result, output);
            if (fwrite(output, 1, sizeof(output), stdout) != sizeof(output)) {
                return 5;
            }
        }
    }
    return ferror(stdin) ? 6 : 0;
}
"""


@pytest.fixture(scope="module")
def nir25_probe(tmp_path_factory):
    build = tmp_path_factory.mktemp("motion-reconstruction-probe")
    source = build / "probe.c"
    source.write_text(PROBE_SOURCE, encoding="utf-8")
    binary = build / "nir25_probe"
    command = [
        "cc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
        "-I", str(EDGE), "-I", str(CORE),
        str(source),
        *(str(CORE / name) for name in ("core.c", "stereo.c", "wire.c", "json.c")),
        "-lm", "-o", str(binary),
    ]
    built = subprocess.run(command, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    assert built.stderr == ""
    return binary


@pytest.fixture
def stereo(tmp_path):
    return StereoFixture(tmp_path / "heterogeneous.dvsc")


def run_probe(probe, stereo, frames, *, verified=True, mode="--wire"):
    payload = b"".join(encode(frame) for frame in frames)
    completed = subprocess.run(
        [str(probe), str(stereo.path), "1" if verified else "0", mode],
        input=payload, capture_output=True,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    if mode == "--wire":
        assert len(completed.stdout) == len(frames) * WIRE_RECORD_BYTES
        return [
            decode(completed.stdout[offset:offset + WIRE_RECORD_BYTES])
            for offset in range(0, len(completed.stdout), WIRE_RECORD_BYTES)
        ]
    lines = completed.stdout.decode("utf-8").splitlines()
    assert len(lines) == len(frames)
    return [json.loads(line) for line in lines]


def solved_xyz(result):
    return np.array([point.xyz_cam0_mm for point in result.points])


def assert_ground_truth_points(result, truth):
    assert [point.source for point in result.points] == [Source.TRIANGULATED] * spec.POINT_COUNT
    np.testing.assert_allclose(solved_xyz(result), truth, atol=1e-6, rtol=0.0)


def test_known_geometry_triangulates_ground_truth(nir25_probe, stereo, points):
    frame = stereo.frame(points)
    result, = run_probe(nir25_probe, stereo, [frame])

    assert not result.safety.cutoff_laser
    assert result.safety.cutoff_reasons == Reason.NONE
    assert result.safety.skull_common_count == 19
    assert result.safety.reproj_valid
    assert result.safety.eye_spheres_valid
    assert result.safety.incidence_valid
    assert result.target.valid
    assert_ground_truth_points(result, points)


def test_unverified_beam_keeps_triangulated_points(nir25_probe, stereo, points):
    """Live dualvisiond always passes beam_verified=false (reason 0x10)."""
    frame = stereo.frame(points)
    result, = run_probe(nir25_probe, stereo, [frame], verified=False)

    assert result.safety.cutoff_laser
    assert result.safety.cutoff_reasons & Reason.INVALID_CALIBRATION
    assert not (result.safety.cutoff_reasons & Reason.TOO_FEW_SKULL_POINTS)
    assert result.safety.skull_common_count == 19
    assert result.safety.reproj_valid
    assert_ground_truth_points(result, points)


def test_invalid_timestamp_keeps_points_in_wire_and_json(nir25_probe, stereo, points):
    first = stereo.frame(points, frame_id=10)
    replay = first
    wire = run_probe(nir25_probe, stereo, [first, replay])
    assert not wire[0].safety.cutoff_laser
    bad = wire[1]
    assert bad.safety.cutoff_laser
    assert bad.safety.cutoff_reasons & Reason.INVALID_TIMESTAMP
    assert not (bad.safety.cutoff_reasons & Reason.TOO_FEW_SKULL_POINTS)
    assert bad.safety.skull_common_count == 19
    assert bad.safety.reproj_valid
    assert_ground_truth_points(bad, points)

    json_results = run_probe(nir25_probe, stereo, [first, replay], mode="--json")
    payload = json_results[1]["payload"]
    assert payload["safety"]["cutoff_laser"] is True
    assert payload["safety"]["cutoff_reasons"] & int(Reason.INVALID_TIMESTAMP)
    assert payload["safety"]["skull_common_count"] == 19
    assert payload["safety"]["reproj_valid"] is True
    assert [point["source"] for point in payload["points"]] == [int(Source.TRIANGULATED)] * 25
    np.testing.assert_allclose(
        [point["xyz_cam0_mm"] for point in payload["points"]], points, atol=1e-6, rtol=0.0
    )


@pytest.mark.parametrize(
    "label",
    ("replay", "eval_before_capture", "pair_skew", "frame_age", "timestamp_overflow"),
)
def test_timestamp_anomalies_only_add_cutoff_reason(nir25_probe, stereo, points, label):
    first = stereo.frame(points, frame_id=10)
    good = stereo.frame(points, frame_id=11)
    if label == "replay":
        bad = first
    elif label == "eval_before_capture":
        bad = replace(good, gate=replace(good.gate, eval_timestamp_us=good.cam0.timestamp_us - 1))
    elif label == "pair_skew":
        bad = replace(good, gate=replace(good.gate, max_pair_skew_us=9))
    elif label == "frame_age":
        bad = replace(good, gate=replace(good.gate, max_frame_age_us=99))
    else:
        bad = replace(
            good,
            cam0=replace(good.cam0, timestamp_us=spec.MAX_TIMESTAMP_US + 1),
        )

    first_result, bad_result = run_probe(nir25_probe, stereo, [first, bad])
    assert not first_result.safety.cutoff_laser
    assert bad_result.safety.cutoff_laser
    assert bad_result.safety.cutoff_reasons & Reason.INVALID_TIMESTAMP
    assert not (bad_result.safety.cutoff_reasons & Reason.TOO_FEW_SKULL_POINTS)
    assert bad_result.safety.skull_common_count == 19
    assert bad_result.safety.reproj_valid
    assert_ground_truth_points(bad_result, points)


def test_epipolar_mismatch_zeroes_points_with_valid_timestamps(nir25_probe, stereo, points):
    """A geometry mismatch reproduces the all-MISSING signature, not a time error."""
    frame = stereo.frame(points)
    shifted_observations = tuple(
        replace(observation, v_px=observation.v_px + 80.0)
        for observation in frame.cam1.points
    )
    shifted = replace(frame, cam1=replace(frame.cam1, points=shifted_observations))

    result, = run_probe(nir25_probe, stereo, [shifted])
    assert not (result.safety.cutoff_reasons & Reason.INVALID_TIMESTAMP)
    assert result.safety.skull_common_count == 0
    assert result.safety.cutoff_reasons & Reason.TOO_FEW_SKULL_POINTS
    assert all(point.source == Source.MISSING for point in result.points)
    np.testing.assert_array_equal(solved_xyz(result), np.zeros((spec.POINT_COUNT, 3)))
