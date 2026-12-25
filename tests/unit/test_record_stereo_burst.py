"""Run the capture wrapper against a local fake SSH endpoint."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "burst", Path(__file__).resolve().parents[2] / "scripts/record_stereo_burst.py")
burst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(burst)


class FakeSource:
    active = False
    cleaned = False

    def _ssh_base(self):
        return ["fake-ssh"]

    @contextmanager
    def hold_capture_session(self, **kwargs):
        self.active = True
        try:
            yield
        finally:
            self.active = False

    def _run_adb_shell(self, cmd, **kwargs):
        if cmd.startswith("rm -f /tmp/dvl3-"):
            self.cleaned = True
        return SimpleNamespace(stdout="MemAvailable: 500000 kB")


@pytest.mark.parametrize("mode", ["valid", "short", "failed"])
def test_burst(tmp_path, monkeypatch, mode):
    from check_stereo_rate import HEADER
    source = FakeSource()
    exe = tmp_path / "binary"
    exe.write_bytes(b"burst_pairs=")
    dest = tmp_path / "clip"

    def run(cmd, **kwargs):
        if "input" in kwargs:
            return
        assert source.active and cmd[-1].endswith("30 0 4 0 1 DVL3 90 84 10")
        if mode == "failed":
            return SimpleNamespace(returncode=9)
        stream = kwargs["stdout"]
        for i in range(90 if mode == "valid" else 89):
            t = 100000 + round(i * 1e6 / 30)
            stream.write(HEADER.pack(b"DVL3", 960,540,480,270,9000,i,t,t+9000,3840,2160,1920,1080))
            stream.seek(burst.PAIR_SIZE - HEADER.size, 1)
        stream.truncate()
        kwargs["stderr"].write(
            b"LIVE_STATS dq0=90 dq1=90 bad0=0 bad1=0 gap0=0 gap1=0 sync_drop0=0 sync_drop1=0 "
            b"paired=90 throttled=0 produced=90 written=90 span0_us=2966667 span1_us=2966667 "
            b"capture_us=3000000 status=0\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(burst.subprocess, "run", run)
    if mode == "valid":
        assert burst.record(source, dest, 90, binary=exe)["passed"]
        assert dest.stat().st_mode & 0o777 == 0o600
        with pytest.raises(FileExistsError):
            burst.record(source, dest, 90, binary=exe)
    else:
        with pytest.raises(ValueError if mode == "short" else RuntimeError):
            burst.record(source, dest, 90, binary=exe)
        assert not dest.exists()
    assert source.cleaned and not source.active
