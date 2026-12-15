"""Run native AA55 handshake, fault and inhibit cases on a Linux PTY."""
from pathlib import Path
import os
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_camera_only_gate(tmp_path):
    binary = tmp_path / "gate"
    subprocess.run([os.environ.get("CC","cc"), "-Iedge", "-std=c99", "-Wall",
                    "-Wextra", "-Werror", "tests/aa55_gate.c", "-pthread", "-lm",
                    "-o", binary], cwd=ROOT, check=True)
    subprocess.run([binary], check=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /dev/pts fixture")
@pytest.mark.parametrize("mode", ["monitor", "faults", "limit"])
def test_follow_link(tmp_path, mode):
    for name, sources in [
        ("peer", ["tests/aa55_pty.c"]),
        ("fixture", ["tests/aa55_fixture.c", "edge/dualvisiond/aa55_follow.c"]),
    ]:
        subprocess.run([os.environ.get("CC","cc"), "-Iedge", "-std=c99", "-Wall",
                        "-Wextra", "-Werror", *sources, "-pthread", "-lm", "-o",
                        tmp_path/name], cwd=ROOT, check=True)
    with subprocess.Popen([tmp_path/"peer", mode], stdout=subprocess.PIPE, text=True) as peer:
        try:
            path = peer.stdout.readline().strip()
            assert path.startswith("/dev/pts/")
            subprocess.run([tmp_path/"fixture", path, "monitor" if mode=="monitor" else "-+"],
                           check=True, timeout=8)
            summary = peer.communicate(timeout=3)[0]
            assert peer.returncode==0 and "last=0" in summary
            if mode in ("monitor","limit"):
                assert "enabled=0 moved=0" in summary
        finally:
            if peer.poll() is None:
                peer.kill()
