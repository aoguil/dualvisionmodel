"""Unit tests for Phase 0 T0.2: raw10 black-level subtraction, exposure config loading, and CLI flags."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from dualvision.capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    RV1126BAdbFrameSource,
    RV1126BSshFrameSource,
    demosaic_and_normalize_raw10,
    estimate_raw10_black_level,
    load_exposure_config,
)
from dualvision.cli import (
    _resolve_exposure_kwargs,
    head_model_parser,
    modeling_parser,
)


def test_black_level_subtraction_eliminates_dark_pedestal_gray_fog() -> None:
    """Synthetic raw10 input sitting near sensor black pedestal (64) must not blow up into ~165 gray fog."""
    rng = np.random.default_rng(42)
    # Emulate SC530AI dark pedestal from hw_check_report.json (mean ~66, min ~54, small read noise)
    dark_pedestal = np.clip(64 + rng.integers(-4, 6, size=(128, 128)), 0, 1023).astype(np.uint16)

    # Without black-level subtraction, software AE + gamma lifts the 64 pedestal to ~160+ gray fog
    foggy = demosaic_and_normalize_raw10(
        dark_pedestal, "BG10", auto_wb=True, auto_exposure=True, gamma=2.2, black_level=0.0
    )
    assert foggy.mean() > 120.0

    # With black_level=64.0 (the new CAM0/CAM1 default), dark pedestal stays near true black (< 25)
    clean_fixed = demosaic_and_normalize_raw10(
        dark_pedestal, "BG10", auto_wb=True, auto_exposure=True, gamma=2.2, black_level=64.0
    )
    assert clean_fixed.mean() < 25.0

    # With structured scene above pedestal (64 background + 420 bright target), contrast expands cleanly
    scene = dark_pedestal.copy()
    scene[32:96, 32:96] = 420
    out_scene = demosaic_and_normalize_raw10(
        scene, "BG10", auto_wb=False, auto_exposure=False, gamma=2.2, black_level=64.0
    )
    bg_mean = float(out_scene[:20, :20].mean())
    fg_mean = float(out_scene[44:84, 44:84].mean())
    assert bg_mean < 15.0
    assert fg_mean > 140.0
    assert float(out_scene.std()) > 45.0


def test_auto_black_level_estimation_clamps_to_pedestal() -> None:
    bright_scene = np.full((128, 128), 320, dtype=np.uint16)
    # Bright scene with no dark pixels must not subtract > 64 and crush midtones
    assert estimate_raw10_black_level(bright_scene, "auto") == pytest.approx(64.0)

    low_pedestal = np.full((128, 128), 52, dtype=np.uint16)
    assert estimate_raw10_black_level(low_pedestal, "auto") == pytest.approx(52.0)
    assert CAM0_DEFAULTS["black_level"] == 64.0
    assert CAM1_DEFAULTS["black_level"] == 64.0


def test_exposure_config_and_cli_passthrough(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exposure.json"
    cfg_file.write_text(
        json.dumps({"cam0_exposure": 1200, "cam0_gain": 192, "cam1_exposure": 900, "cam1_gain": 96}),
        encoding="utf-8",
    )
    loaded = load_exposure_config(cfg_file)
    assert loaded == {"cam0_exposure": 1200, "cam0_gain": 192, "cam1_exposure": 900, "cam1_gain": 96}

    # CLI flags override JSON file values when both are present
    args = head_model_parser().parse_args(
        [
            "--source", "live-ssh",
            "--ssh-host", "192.168.0.23",
            "--calib", "captures/stereo.json",
            "--output-dir", str(tmp_path / "out"),
            "--exposure-config", str(cfg_file),
            "--cam0-exposure", "1500",
        ]
    )
    resolved = _resolve_exposure_kwargs(args)
    assert resolved == {"cam0_exposure": 1500, "cam0_gain": 192, "cam1_exposure": 900, "cam1_gain": 96}

    # Verify modeling_parser also accepts exposure flags and passes into RV1126B sources
    m_args = modeling_parser().parse_args(
        [
            "--source", "live-adb",
            "--calib", "captures/stereo.json",
            "--output-dir", str(tmp_path / "out2"),
            "--cam0-exposure", "1100",
            "--cam0-gain", "160",
            "--cam1-exposure", "800",
            "--cam1-gain", "128",
        ]
    )
    m_kw = _resolve_exposure_kwargs(m_args, default_path=tmp_path / "nonexistent.json")
    src = RV1126BAdbFrameSource(serial="test", **m_kw)
    cmds = src.build_safe_subdev_ctrl_cmds(src.cam0_exposure, src.cam0_gain, src.cam1_exposure, src.cam1_gain)
    assert "exposure=1100" in cmds[0] and "analogue_gain=160" in cmds[0]
    assert "exposure=800" in cmds[1] and "analogue_gain=128" in cmds[1]

    ssh_src = RV1126BSshFrameSource(host="192.168.0.23", **m_kw)
    assert ssh_src.cam0_exposure == 1100 and ssh_src.cam1_gain == 128


def test_tune_exposure_scoring_prefers_detected_unsaturated_face() -> None:
    spec = importlib.util.spec_from_file_location("tune_exposure", Path("scripts/tune_exposure.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tune_exposure"] = mod
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    good_img = np.clip(130 + rng.normal(0, 38, size=(240, 320, 3)), 5, 240).astype(np.uint8)
    sat_img = np.full((240, 320, 3), 255, dtype=np.uint8)

    q_good = mod.evaluate_frame_quality(good_img, {"raw10_mean": 240.0, "raw10_max": 920, "black_level": 64.0}, None)
    q_sat = mod.evaluate_frame_quality(sat_img, {"raw10_mean": 1010.0, "raw10_max": 1023, "black_level": 64.0}, None)
    assert q_good["sat_pct"] < 1.0
    assert q_good["roi_std"] > 25.0
    assert q_good["score"] > q_sat["score"]


def test_hold_capture_session_stops_and_restores_rkipc_once_and_on_error() -> None:
    from unittest.mock import patch
    from dualvision.capture import RV1126BAdbFrameSource

    src = RV1126BAdbFrameSource(stream_skip=1, capture_margin=2, auto_wb=False, auto_exposure=False)
    frame0_bytes = CAM0_DEFAULTS["height"] * CAM0_DEFAULTS["stride"]
    frame1_bytes = CAM1_DEFAULTS["height"] * CAM1_DEFAULTS["stride"]
    stream_count = 3
    vpss_states = iter(["active", "suspended", "active", "active", "suspended", "active"])
    shell_calls: list[str] = []

    class FakeProc:
        def __init__(self, stdout: str = "", returncode: int = 0) -> None:
            self.stdout = stdout
            self.stderr = ""
            self.returncode = returncode

    def fake_shell(shell_cmd: str, check: bool = True, timeout: float | None = None) -> FakeProc:
        shell_calls.append(shell_cmd)
        if "printf 'locked" in shell_cmd:
            return FakeProc("locked\n")
        if "printf 'released" in shell_cmd:
            return FakeProc("released\n")
        if "printf 'cleared" in shell_cmd:
            return FakeProc("cleared\n")
        if "runtime_status" in shell_cmd:
            return FakeProc(next(vpss_states))
        if "ps | grep '[r]kipc'" in shell_cmd:
            return FakeProc("1234 root 400m S /oem/usr/bin/rkipc\n")
        if "cat /tmp/cam0.log" in shell_cmd:
            return FakeProc("\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame0_bytes} ts: {10.0 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            ))
        if "cat /tmp/cam1.log" in shell_cmd:
            return FakeProc("\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame1_bytes} ts: {10.005 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            ))
        if "wc -c /tmp/cam0.raw" in shell_cmd:
            return FakeProc(f"{stream_count * frame0_bytes} /tmp/cam0.raw\n")
        if "wc -c /tmp/cam1.raw" in shell_cmd:
            return FakeProc(f"{stream_count * frame1_bytes} /tmp/cam1.raw\n")
        return FakeProc("")

    def fake_pull(remote_path: str, local_path: Path, timeout: float | None = None) -> bytes:
        return (b"\x20" * (stream_count * frame0_bytes)) if "cam0" in remote_path else (b"\x30" * (stream_count * frame1_bytes))

    with (
        patch.object(src, "_run_adb_shell", side_effect=fake_shell),
        patch.object(src, "_pull_file", side_effect=fake_pull),
        patch("dualvision.capture.time.sleep", return_value=None),
    ):
        with src.hold_capture_session(max_duration_s=30.0) as sess:
            p1 = sess.capture_pair(capture_margin=2)
            p2 = sess.capture_pair(capture_margin=2)
            assert p1.cam0.image_bgr.shape == (1616, 2880, 3)
            assert p2.cam1.image_bgr.shape == (1080, 1920, 3)
            assert sess.burst_count == 2

    assert sum("RkLunch-stop.sh" in c for c in shell_calls) == 1
    assert sum("start-stop-daemon" in c for c in shell_calls) == 1

    # Verify rkipc is restored even if a burst raises mid-session
    shell_calls.clear()
    with (
        patch.object(src, "_run_adb_shell", side_effect=fake_shell),
        patch.object(src, "_pull_file", side_effect=RuntimeError("boom")),
        patch("dualvision.capture.time.sleep", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            with src.hold_capture_session(max_duration_s=30.0) as sess:
                sess.capture_pair(capture_margin=2)

    assert sum("RkLunch-stop.sh" in c for c in shell_calls) == 1
    assert sum("start-stop-daemon" in c for c in shell_calls) == 1
