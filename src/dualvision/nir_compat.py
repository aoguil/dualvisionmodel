"""Read-only compatibility check against the installed NIR facemesh_v2 reader."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

import cv2
import numpy as np

from .canonical_assets import PNP_IDX
from .exporter import ARTIFACTS


def _load_source(name: str, path: Path) -> tuple[ModuleType, str]:
    source = path.read_bytes()
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module, sha256(source).hexdigest()


def verify_nir_consumer(bundle: Path, nir_dir: Path) -> dict:
    """Use the real FacePose and oblique_det implementations on an isolated template.

    This check uses the NIR consumer's own calibrated camera model and a known
    virtual pose, so it exercises the same template with a different camera.
    Neither the external checkout nor an attached device is modified.
    """
    with np.load(bundle / ARTIFACTS["landmarks_468_npz"], allow_pickle=False) as archive:
        canonical = archive["canonical_mm"]
        model5 = archive["model5_mm"]
    canonical_module = ModuleType("canonical_face_mm")
    canonical_module.CANONICAL_MM = canonical
    previous = sys.modules.get(canonical_module.__name__)
    sys.modules[canonical_module.__name__] = canonical_module
    try:
        pose_reader, pose_hash = _load_source("_dualvision_nir_face_pose", nir_dir / "face_pose.py")
        oblique, oblique_hash = _load_source("_dualvision_nir_oblique_det", nir_dir / "oblique_det.py")
    finally:
        if previous is None:
            del sys.modules[canonical_module.__name__]
        else:
            sys.modules[canonical_module.__name__] = previous
    if not np.array_equal(pose_reader.PNP_IDX, PNP_IDX) or not np.allclose(oblique.MODEL5, model5, atol=1e-4):
        raise ValueError("The installed NIR reader uses different 468-point or MODEL5 indices")

    width, height = 1920, 1080
    tracker = pose_reader.FacePose(poi_file=None)
    K = oblique.camera_matrix(width, height)
    d = np.asarray(oblique.DIST_COEFFS, np.float64)
    R = np.diag([1.0, -1.0, -1.0]) @ cv2.Rodrigues(np.deg2rad(np.array([5.0, 18.0, -4.0])))[0]
    rvec = cv2.Rodrigues(R)[0]
    t = np.array([37.0, -12.0, 520.0])
    pixels = cv2.projectPoints(canonical, rvec, t, K, d)[0].reshape(-1, 2)
    pixels5 = cv2.projectPoints(model5, rvec, t, K, d)[0].reshape(-1, 2)
    if not tracker.update(pixels, width, height):
        raise ValueError(f"NIR FacePose rejected the personalized template: {tracker.last_err}")
    result = oblique.kps_to_oblique(pixels5, width, height)
    if not result["ok"]:
        raise ValueError("NIR oblique_det rejected the personalized MODEL5")
    index = pose_reader.DEFAULT_POI
    poi32 = tracker.xyz_mm(index)
    poi5 = oblique.point_cam_mm(result["R"], result["t"], index)
    checks = {
        "pnp32_reprojection_px": float(tracker.resid_px),
        "pnp5_reprojection_px": float(result["res_px"]),
        "pnp32_depth_error_mm": abs(float(tracker.depth_mm - t[2])),
        "pnp5_depth_error_mm": abs(float(result["depth_mm"] - t[2])),
        "pnp5_vs_pnp32_poi_delta_mm": float(np.linalg.norm(poi32 - poi5)),
        "pnp5_vs_pnp32_obliquity_delta_deg": abs(float(tracker.angles[2] - result["obl"])),
    }
    if any(not np.isfinite(v) or v > 0.1 for v in checks.values()):
        raise ValueError(f"Installed NIR reader disagrees with the known-pose template check: {checks}")
    return {"status": "PASS", "source": "known_virtual_pose_with_nir_intrinsics", **checks,
            "source_sha256": {"face_pose.py": pose_hash, "oblique_det.py": oblique_hash}}
