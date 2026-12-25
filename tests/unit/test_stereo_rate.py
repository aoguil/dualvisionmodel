"""Synthetic binary streams only. Never use device access in this suite."""
import importlib.util
from pathlib import Path
import struct

import pytest


spec = importlib.util.spec_from_file_location(
    "rate", Path(__file__).resolve().parents[2] / "scripts/check_stereo_rate.py")
rate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rate)


def stream(tmp_path, n=90, *, magic=b"DVL3", step=1, start=0, skew=9800, repeat_right=False):
    path = tmp_path / "stream"
    with path.open("wb") as f:
        for i in range(n):
            t = 1_000_000 + round(i*step*1e6/30)
            u = t+skew if not (repeat_right and i==1) else 1_000_000+skew
            f.write(struct.pack("<4s6I2Q4I",magic,4,4,2,2,abs(t-u),
                                (start+i*step) % 2**32,t,u,16,16,8,8))
            f.write(bytes(30 if magic == b"DVL3" else 20))
    return path


@pytest.mark.parametrize("magic", [b"DVL3", b"DVL4"])
def test_nominal_and_wrap(tmp_path, magic):
    path = stream(tmp_path,1800,magic=magic,start=2**32-12)
    info = rate.check_stream(path)
    assert info['passed'] and info["missing_sequences"] == 0
    assert info["pair_fps"] == pytest.approx(30)
    assert info["stages"] is None


def test_short_and_sparse(tmp_path):
    path = stream(tmp_path)
    assert rate.check_stream(path)["reasons"] == ["insufficient_pairs"]
    assert rate.check_stream(path,min_pairs=90)["passed"]
    assert rate.check_stream(stream(tmp_path,300),min_seconds=10)["passed"]
    info = rate.check_stream(stream(tmp_path,step=10),min_pairs=90)
    assert not info["passed"] and info["missing_sequences"] == 89*9
    assert info["source_fps_estimate"] == pytest.approx(30)
    assert info["pair_fps"] == pytest.approx(3)
    assert info["largest_missing_run"] == 9


def test_sync_and_stalled_cam1(tmp_path):
    info = rate.check_stream(stream(tmp_path,skew=20_001),min_pairs=90)
    assert info["reasons"] == ["stereo_skew"]
    info = rate.check_stream(stream(tmp_path,repeat_right=True),min_pairs=90)
    assert "cam1_nonmonotonic_timestamp" in info["reasons"]


@pytest.mark.parametrize("size", [0, 1, 59, 61, 89, 91])
def test_truncation(tmp_path, size):
    path = stream(tmp_path)
    path.write_bytes(path.read_bytes()[:size])
    with pytest.raises(ValueError):
        rate.check_stream(path)


def test_stats(tmp_path):
    path = stream(tmp_path)
    log = tmp_path / "log"
    text = ("LIVE_STATS dq0=90 dq1=90 bad0=0 bad1=0 gap0=0 gap1=0 sync_drop0=0 "
            "sync_drop1=0 paired=90 throttled=0 produced=90 written=90 "
            "span0_us=2966667 span1_us=2966667 capture_us=3000000 status=0\n")
    log.write_text(text)
    info = rate.check_stream(path,stats=log,min_pairs=90)
    assert info["passed"] and info["stages"]["capture_loop_pairs_per_s"] == 30
    log.write_text(text.replace("dq0=90","dq0=91").replace("gap1=0","gap1=3").replace("sync_drop0=0","sync_drop0=1")
                   .replace("written=90","written=89"))
    info = rate.check_stream(path,stats=log,min_pairs=90)
    assert set(info["reasons"]) == {"gap1","sync_drop0","write_loss","record_count_mismatch"}
    log.write_text("LIVE_STATS status=0")
    with pytest.raises(ValueError):
        rate.check_stream(path,stats=log)
