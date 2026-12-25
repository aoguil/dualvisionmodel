"""Local C99 fixtures. UART is a private pseudo-terminal on macOS and Linux."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize(("fixture", "source"), [
    ("raw12_fixture", "raw10_roi"), ("aa55_bidirectional", "aa55_follow"),
])
def test_board3(tmp_path, fixture, source):
    binary = tmp_path / fixture
    libs = ["-lutil"] if sys.platform.startswith("linux") else []
    subprocess.run([
        os.getenv("CC", "cc"), "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
        "-Iedge", f"tests/{fixture}.c", f"edge/dualvisiond/{source}.c",
        "-pthread", "-lm", *libs, "-o", binary,
    ], cwd=Path(__file__).resolve().parents[2], check=True)
    subprocess.run([binary], check=True, timeout=12)
