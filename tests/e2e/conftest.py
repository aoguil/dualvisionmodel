"""Shared E2E fixtures, CLI runner, and strict non-vacuous SUT readiness gate."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import pytest

from .oracles.facetracking_oracle import snapshot_facetracking_state

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
SRC_DIR = PROJECT_ROOT / "src"
DOCS_DIR = PROJECT_ROOT / "docs"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FACETRACKING_ROOT = Path("/Users/aog/Desktop/facetracking")
FACETRACKING_REPO = FACETRACKING_ROOT / "NIR_facetracking"

REQUIRED_SUT_SCRIPTS = (
    SCRIPTS_DIR / "run_dualvision.py",
    SCRIPTS_DIR / "verify_e2e.py",
    SCRIPTS_DIR / "check_rv1126b_dualcam.py",
)

REQUIRED_SUT_MODULES = (
    "dualvision",
    "dualvision.canonical_assets",
    "dualvision.capture",
    "dualvision.calibration",
    "dualvision.landmarks",
    "dualvision.triangulation",
    "dualvision.head_model",
    "dualvision.exporter",
    "dualvision.synthetic",
    "dualvision.cli",
    "cv2",
    "mediapipe",
    "scipy",
    "numpy",
    "open3d",
    "trimesh",
    "onnxruntime",
)


def is_harness_only() -> bool:
    return os.environ.get("DUALVISION_E2E_HARNESS_ONLY") == "1"


def is_offline_hardware_skip_allowed() -> bool:
    return os.environ.get("DUALVISION_OFFLINE") == "1"


def require_sut_ready() -> None:
    """Anti-vacuous SUT gate for Tiers 1-4.

    Skips ONLY when DUALVISION_E2E_HARNESS_ONLY == '1'.
    Otherwise, any missing SUT script, src/dualvision module, or .venv dependency FAILS loudly.
    """
    if is_harness_only():
        pytest.skip("DUALVISION_E2E_HARNESS_ONLY=1: skipping SUT execution tests")

    missing_paths = [str(p) for p in (SRC_DIR / "dualvision", *REQUIRED_SUT_SCRIPTS) if not p.exists()]
    if missing_paths:
        pytest.fail(
            "Strict E2E mode (DUALVISION_E2E_HARNESS_ONLY != 1): missing SUT deliverables:\n  "
            + "\n  ".join(missing_paths)
        )

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    missing_mods: List[str] = []
    for mod in REQUIRED_SUT_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            missing_mods.append(f"{mod} ({type(exc).__name__}: {exc})")
    if missing_mods:
        pytest.fail(
            "Strict E2E mode (DUALVISION_E2E_HARNESS_ONLY != 1): missing runtime/SUT imports:\n  "
            + "\n  ".join(missing_mods)
        )


def require_live_adb_allowed() -> None:
    """For live RV1126B ADB tests (T1-F3-05, T4-05), allow skip only if DUALVISION_OFFLINE == '1'."""
    require_sut_ready()
    if is_offline_hardware_skip_allowed():
        pytest.skip("DUALVISION_OFFLINE=1: live RV1126B ADB check skipped")


def run_cli(
    script_rel_path: str,
    args: Sequence[str] = (),
    timeout_s: int = 180,
    env_overrides: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a workspace Python CLI script in a clean subprocess from PROJECT_ROOT."""
    script_path = PROJECT_ROOT / script_rel_path
    if not script_path.is_file():
        pytest.fail(f"Missing CLI script: {script_path}")

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(PROJECT_ROOT), str(SRC_DIR)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    if env_overrides:
        env.update(env_overrides)

    cmd = [sys.executable, str(script_path), *args]
    return subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "live_adb: requires connected RV1126B ADB device 3e3544311e0fa78f")


@pytest.fixture(scope="session", autouse=True)
def facetracking_baseline() -> Dict[str, Any]:
    """Capture /Users/aog/Desktop/facetracking baseline at session start before any SUT code runs."""
    return snapshot_facetracking_state()


@pytest.fixture
def require_sut() -> None:
    """Fixture used by Tiers 1-4 test modules to enforce strict SUT readiness."""
    require_sut_ready()
