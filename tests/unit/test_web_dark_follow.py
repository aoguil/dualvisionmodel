"""Exercise the C state machine without opening any hardware."""
from pathlib import Path
import os
import subprocess


def test_web_dark_follow(tmp_path):
    root = Path(__file__).resolve().parents[2]
    exe = tmp_path / "web_dark"
    subprocess.run([os.environ.get("CC", "cc"), "-Iedge", "-std=c99", "-Wall",
                    "-Wextra", "-Werror", "tests/aa55_web_dark.c", "-pthread",
                    "-lm", "-o", exe], cwd=root, check=True)
    subprocess.run([exe], timeout=5, check=True)
