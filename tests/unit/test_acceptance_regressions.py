"""Regression tests for replay provenance and capture recovery at process boundaries."""
from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from dualvision.capture import FixtureFrameSource, RV1126BAdbFrameSource, pack_rkcif_raw10
from dualvision.landmarks import LandmarkObservationReplay


def test_relative_fixture_without_manifest_and_replay_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    directory = Path("fixture")
    directory.mkdir()
    image = np.zeros((40, 60, 3), np.uint8)
    for camera in ("cam0", "cam1"):
        assert cv2.imwrite(str(directory / f"{camera}_0000.png"), image)
    pair = FixtureFrameSource(directory, loop=False).capture_pair()
    assert pair.cam0.image_bgr.shape == image.shape

    points = np.linspace([10.0, 10.0], [25.0, 25.0], 468).tolist()
    view = {"points_px": points, "confidence": [1.0] * 468}
    data = {"schema": "dualvision_landmark_observations_v1", "resolutions": [[60, 40], [60, 40]],
            "pairs": [{"pair_id": 0, "timestamps_ms": [0.0, 0.0], "cam0": view, "cam1": view}]}
    path = directory / "observations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    replay = LandmarkObservationReplay(path)
    assert all(v.detected for v in replay.detect_pair(pair))
    pair.cam1.timestamp_ms += 33.3
    with pytest.raises(ValueError, match="timestamps disagree"):
        replay.detect_pair(pair)


def test_bayer_rejects_overflow_before_casting() -> None:
    with pytest.raises(ValueError, match="1023"):
        pack_rkcif_raw10(np.full((2, 4), 65536, np.int32))


def test_capture_busy_board_does_not_stop_existing_process(monkeypatch: pytest.MonkeyPatch) -> None:
    source = RV1126BAdbFrameSource()
    responses = iter((CompletedProcess([], 0, "locked\n", ""), CompletedProcess([], 0, "/tmp/cam0.raw\n", ""),
                      CompletedProcess([], 0, "released\n", "")))
    shell = Mock(side_effect=lambda *_args, **_kwargs: next(responses))
    stop = Mock()
    monkeypatch.setattr(source, "_run_adb_shell", shell)
    monkeypatch.setattr(source, "stop_rkipc_safely", stop)
    with pytest.raises(RuntimeError, match="existing capture files"):
        source.capture_pair()
    stop.assert_not_called()
    assert shell.call_args.args[0].startswith("rm -f /tmp/dualvision_capture.lock")


def test_capture_claim_requires_remote_success_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    source = RV1126BAdbFrameSource()
    shell = Mock(return_value=CompletedProcess([], 0, "", "File exists"))
    monkeypatch.setattr(source, "_run_adb_shell", shell)
    with pytest.raises(RuntimeError, match="capture lock"):
        source.capture_pair()
    shell.assert_called_once()


def test_restore_attempted_when_rkipc_stop_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    source = RV1126BAdbFrameSource()
    responses = (CompletedProcess([], 0, "locked\n", ""), CompletedProcess([], 0, "", ""),
                 CompletedProcess([], 0, "released\n", ""))
    shell = Mock(side_effect=responses)
    restore = Mock(return_value={"rkipc_running_after": True})
    monkeypatch.setattr(source, "_run_adb_shell", shell)
    monkeypatch.setattr(source, "is_rkipc_running", Mock(side_effect=[True, False]))
    monkeypatch.setattr(source, "stop_rkipc_safely", Mock(side_effect=RuntimeError("VPSS suspend timeout")))
    monkeypatch.setattr(source, "start_rkipc_persistently", restore)
    with pytest.raises(RuntimeError, match="VPSS suspend timeout"):
        source.capture_pair()
    restore.assert_called_once()
    assert shell.call_args.args[0].startswith("rm -f /tmp/dualvision_capture.lock")
