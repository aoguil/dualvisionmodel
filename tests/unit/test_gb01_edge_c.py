"""Offline wire and watchdog checks for the native GB01 core."""

import ctypes as ct
import itertools
import json
import math
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from dualvision.gimbal_control import (
    GimbalCommand,
    GimbalHandEyeCalibration,
    GimbalSafetySupervisor,
    crc16_ccitt,
)


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cli(tmp_path_factory):
    build = tmp_path_factory.mktemp("gb01-build")
    binary = build / "host/rv1126b_gb01_cli"
    subprocess.run(
        ["make", "-C", ROOT / "edge", f"BUILD_DIR={build}", binary],
        check=True,
    )
    return binary


def test_python_c99_wire_parity(cli):
    frames = []
    expected = []
    for flags in itertools.product((False, True), repeat=3):
        laser, hold, park = flags
        seq = len(frames)
        pan, tilt = [(0, 0), (2147483647, -2147483648), (-43210, 34567)][seq % 3]
        timestamp = 0xFFFFFFFF + seq
        command = GimbalCommand(
            seq=seq, timestamp_ms=timestamp,
            pan_rad=math.radians(pan / 1000), tilt_rad=math.radians(tilt / 1000),
            pan_vel_rad_s=0, tilt_vel_rad_s=0, laser_enable=laser, hold=hold,
            park=park, state="test", blank_reasons=(), min_eye_clearance_mm=None,
        )
        timeout = [0, 40, 300][seq % 3]
        frame = command.encode_gb01(watchdog_ms=timeout)
        result = {
            "seq": seq,
            "timestamp_ms": timestamp & 0xFFFFFFFF,
            "pan_mdeg": pan,
            "tilt_mdeg": tilt,
            "flags": laser | (hold << 1) | (park << 2),
            "watchdog_ms": max(1, min(255, timeout)),
            "encoded_hex": frame.hex(),
        }
        assert json.loads(subprocess.check_output([cli, "--verify-hex", frame.hex()])) == result
        frames.append(frame)
        expected.append(result)

    decoded = subprocess.check_output([cli, "--verify-stdin"], input=b"".join(frames))
    assert [json.loads(line) for line in decoded.splitlines()] == expected


def test_verify_rejects_bad_length_magic_and_crc(cli):
    body = struct.pack("<4sIIiiBB", b"GB01", 1, 2, -3, 4, 1, 40)
    frame = body + struct.pack("<H", crc16_ccitt(body))
    bad_magic = b"GB02" + body[4:]
    for invalid in (
        frame[:-1],
        frame + b"\x00",
        bad_magic + struct.pack("<H", crc16_ccitt(bad_magic)),
        frame[:-1] + bytes([frame[-1] ^ 1]),
    ):
        result = subprocess.run([cli, "--verify-hex", invalid.hex()], capture_output=True)
        assert result.returncode == 1 and not result.stdout
    partial = subprocess.run([cli, "--verify-stdin"], input=frame[:-1], capture_output=True)
    assert partial.returncode == 1 and not partial.stdout


def test_c99_selftest_and_bench(cli):
    assert json.loads(subprocess.check_output([cli, "--selftest"])) == {"selftest": "ok"}
    bench = json.loads(subprocess.check_output([cli, "--bench", "10000"]))
    assert bench["iterations"] == bench["safe_count"] == 10000
    assert 0 < bench["mean_us"] < 50


def test_sampled_sweep_matches_python_hand_eye(tmp_path):
    library = tmp_path / "gb01.so"
    subprocess.run([
        "clang", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-shared",
        "-fPIC", ROOT / "edge/gimbal/gb01.c", "-lm", "-o", library,
    ], check=True)

    vec3 = ct.c_double * 3
    mat3 = vec3 * 3

    class HandEye(ct.Structure):
        _fields_ = [
            ("rotation", mat3),
            ("translation", vec3),
            ("beam_origin", vec3),
            ("pan_offset", ct.c_double),
            ("tilt_offset", ct.c_double),
        ]

    class Eye(ct.Structure):
        _fields_ = [("center", vec3)]

    swept = ct.CDLL(str(library)).gb01_swept_eye_safe
    swept.restype = ct.c_bool
    swept.argtypes = [
        ct.POINTER(HandEye), *([ct.c_double] * 4), ct.POINTER(Eye),
        ct.c_size_t, ct.c_double, ct.c_uint, ct.POINTER(ct.c_double),
    ]
    calibration = GimbalHandEyeCalibration(
        R_cam0_gimbal=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        t_cam0_gimbal_mm=np.array([10, -15, 20]),
        beam_origin_gimbal_mm=np.array([5, 7, 11]),
        pan_offset_rad=0.05, tilt_offset_rad=-0.03,
    )
    c_calibration = HandEye(
        mat3(*(vec3(*row) for row in calibration.R_cam0_gimbal)),
        vec3(*calibration.t_cam0_gimbal_mm),
        vec3(*calibration.beam_origin_gimbal_mm),
        calibration.pan_offset_rad, calibration.tilt_offset_rad,
    )
    supervisor = GimbalSafetySupervisor(calibration, slew_samples=9)
    origin, direction = calibration.solve_beam_ray(0, 0.03)
    eyes = [origin + 500 * direction, np.array([80, 70, 500])]
    c_eyes = (Eye * 2)(*(Eye(vec3(*eye)) for eye in eyes))
    for angles, expected_safe in [((-0.15, 0.1, 0.15, -0.04), False),
                                  ((-0.15, 0.4, 0.15, 0.3), True)]:
        safe, expected_clearance = supervisor._swept_eye_clearance(*angles, eyes, 15)
        clearance = ct.c_double()
        assert swept(ct.byref(c_calibration), *angles, c_eyes, 2, 15, 9,
                     ct.byref(clearance)) is safe is expected_safe
        assert clearance.value == pytest.approx(expected_clearance, abs=1e-10)
