"""In-memory DVL3 transport. No cameras, sockets, SSH or live hardware required."""
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import select
import socket
import struct
import subprocess
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from dualvision import web_studio as studio


def test_live_rate_measures_pairs_instead_of_sequence_distance():
    rate = studio._LiveRate()
    assert rate.sample(1.0) == 0
    for n in range(1, 32):
        assert rate.sample(1.0 + n / 30) == 30
    assert rate.sample(0.0) == 0
    assert rate.sample(0.1) == 10


def test_slow_preview_does_not_block_dvl3_or_invent_capture_times(tmp_path, monkeypatch):
    entered = threading.Event()
    resume = threading.Event()
    packet_bytes = 60 + 2 * 8 * 8 * 3 // 2
    stream = BytesIO(b"".join(
        struct.pack("<4s6I2Q4I", b"DVL3", 8, 8, 8, 8, 4150, 7 + i * 2,
                    2_000_000 + i * 66_667, 1_995_850 + i * 66_667, 320, 320, 320, 320)
        + bytes([128]) * (packet_bytes-60) for i in range(4)))
    commands = []

    class FakeSource:
        host = "fixture"

        def _ssh_base(self):
            return ["fake"]

        def hold_capture_session(self, **kwargs):
            return nullcontext(self)

        def _run_adb_shell(self, *args, **kwargs):
            return SimpleNamespace(stdout="")

    class FakeSocket:
        def recv_into(self, buf, length):
            if stream.tell() == packet_bytes:
                assert entered.wait(2)
            if stream.tell() == 4 * packet_bytes:
                session._live_stop.wait(3)
                return 0
            return stream.readinto(buf[:min(23, length)])

        def close(self):
            pass

    def fake_process(command, **kwargs):
        commands.append(command[-1])
        return SimpleNamespace(stdout=BytesIO(b"READY 18765\n"), terminate=lambda: None,
                               wait=lambda timeout: None)

    def encode(image, **kwargs):
        entered.set()
        assert resume.wait(3)
        return b"jpeg"

    fake_module = tmp_path / "src" / "dualvision" / "web_studio.py"
    binary = tmp_path / "artifacts/edge_build/rv1126b/rv1126b_live_stream"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake")
    monkeypatch.setattr(studio, "__file__", str(fake_module))
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: FakeSocket())
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="4"))
    monkeypatch.setattr(subprocess, "Popen", fake_process)
    monkeypatch.setattr(select, "select", lambda *args: ([True], [], []))
    monkeypatch.setattr(studio, "_encode_preview_jpeg", encode)
    session = studio.StudioSession(source_factory=lambda: nullcontext(FakeSource()), board_dir=tmp_path/"board",
                                   calib_path=tmp_path/"stereo.json", scans_dir=tmp_path/"scans",
                                   outputs_dir=tmp_path/"out", demo_dir=tmp_path/"demo")
    session.set_live_mode("calib")
    monkeypatch.setattr(session, "_detect_board_corners", lambda pair: (np.empty((0, 2)), np.empty((0, 2)), 0))
    try:
        session.start_live_stream(max_duration_s=5)
        with session._live_cond:
            assert session._live_cond.wait_for(lambda: session._live_seq == 4, 2), session._live_telemetry
        st = session.get_live_status()
        assert " 30 18765 6 " in commands[0]
        assert commands[0].endswith("DVL5 0 96 0 4")
        assert st["pair_fps"] == 15.0
        assert st["source_seq"] == 13
        assert st["preview_seq"] == 0 and st["preview_fps"] == 0
        assert st["receive_fps"] == st["fps"]
        snap = session._snapshot_live_pair()
        assert snap.cam0.timestamp_ms == pytest.approx(2200.001)
        assert snap.cam1.timestamp_ms == pytest.approx(2195.851)
        resume.set()
        with session._live_cond:
            assert session._live_cond.wait_for(lambda: session._live_telemetry["preview_seq"] == 4, 2)
        assert session._image_cache["live_cam0"] == session._image_cache["live_cam1"] == b"jpeg"
    finally:
        resume.set()
        session.close()


def test_dvl5_luma_jpeg_passthrough_and_capture_timestamps(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    w0, h0, w1, h1 = 320, 180, 160, 90
    jpg0 = cv2.imencode(".jpg", np.full((h0, w0), 96, np.uint8))[1].tobytes()
    jpg1 = cv2.imencode(".jpg", np.full((h1, w1), 128, np.uint8))[1].tobytes()
    packets = []
    for i in range(2):
        packets.append(
            struct.pack("<4s6I2Q4I2I", b"DVL5", w0, h0, w1, h1, 15000, 40 + i,
                        5_000_000 + i * 33_333, 4_985_000 + i * 33_333,
                        3840, 2160, 1920, 1080, len(jpg0), len(jpg1))
            + jpg0 + jpg1)
    stream = BytesIO(b"".join(packets))
    hold = threading.Event()
    commands = []

    class FakeSource:
        host = "fixture"

        def _ssh_base(self):
            return ["fake"]

        def hold_capture_session(self, **kwargs):
            return nullcontext(self)

        def _run_adb_shell(self, *args, **kwargs):
            return SimpleNamespace(stdout="")

    class FakeSocket:
        def recv_into(self, buf, length):
            if stream.tell() == sum(len(p) for p in packets):
                hold.wait(3)
            return stream.readinto(buf[:min(17, length)])

        def close(self):
            pass

    def fake_process(command, **kwargs):
        commands.append(command[-1])
        return SimpleNamespace(stdout=BytesIO(b"READY 18765\n"), terminate=lambda: None,
                               wait=lambda timeout: None)

    fake_module = tmp_path / "src" / "dualvision" / "web_studio.py"
    binary = tmp_path / "artifacts/edge_build/rv1126b/rv1126b_live_stream"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake")
    monkeypatch.setattr(studio, "__file__", str(fake_module))
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: FakeSocket())
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="4"))
    monkeypatch.setattr(subprocess, "Popen", fake_process)
    monkeypatch.setattr(select, "select", lambda *args: ([True], [], []))
    session = studio.StudioSession(source_factory=lambda: nullcontext(FakeSource()), board_dir=tmp_path/"board",
                                   calib_path=tmp_path/"stereo.json", scans_dir=tmp_path/"scans",
                                   outputs_dir=tmp_path/"out", demo_dir=tmp_path/"demo")
    session.set_live_mode("calib")
    monkeypatch.setattr(session, "_detect_board_corners", lambda pair: (np.empty((0, 2)), np.empty((0, 2)), 0))
    try:
        session.start_live_stream(max_duration_s=5)
        with session._live_cond:
            assert session._live_cond.wait_for(lambda: session._live_seq == 2, 2), session._live_telemetry
        st = session.get_live_status()
        assert st["protocol"] == "DVL5"
        assert st["pair_fps"] == 30.0
        assert st["preview_seq"] == 2
        assert st["preview_fps"] > 0
        assert session._image_cache["live_cam0"] == jpg0
        assert session._image_cache["live_cam1"] == jpg1
        with session._live_cond:
            live = session._live_latest_frames
        assert live is not None
        assert live[1].shape[:2] == (h0, w0)
        assert live[2].shape[:2] == (h1, w1)
        assert live[6][0] == pytest.approx(5_033_333, abs=1)
    finally:
        hold.set()
        session.close()
