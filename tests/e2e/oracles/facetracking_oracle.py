"""Downstream NIR_facetracking compatibility & read-only immutability oracle.

Verifies exact 1:1 compatibility with FacePose (32-pt PnP), oblique_det (5-pt PnP),
gimbal_aim (eye safety geometry), and zero modifications to /Users/aog/Desktop/facetracking.
Never imports src/dualvision/.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..fixtures.canonical_assets_e2e import PNP_IDX, compute_model5
from ..fixtures.stereo_rig import face_angles_oracle

FACETRACKING_ROOT = Path("/Users/aog/Desktop/facetracking")
FACETRACKING_REPO = FACETRACKING_ROOT / "NIR_facetracking"

# Exact gimbal_aim.py safety constants
EYE_RADIUS_CM = 1.2
EYE_D1_MARGIN_CM = 0.5
SAFE_STOP_CM = 1.0
SAFE_BUFFER_CM = 3.0
SPOT_HALF_ANGLE_DEG = 2.0
EYE_L_IDX = 263
EYE_R_IDX = 33
EYE_L_IN_IDX = 362
EYE_R_IN_IDX = 133


def solve_pnp_32_and_5_oracle(
    canonical_mm: np.ndarray,
    pts_2d_px: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    poi: int = 13,
) -> Dict[str, Any]:
    """Run FacePose (32-pt SQPNP+RefineLM) and oblique_det (5-pt SQPNP) and compare."""
    import cv2

    canon = np.asarray(canonical_mm, dtype=np.float64)
    pts2d = np.asarray(pts_2d_px, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)

    # 32-pt FacePose PnP
    obj32 = np.ascontiguousarray(canon[PNP_IDX], dtype=np.float64)
    img32 = np.ascontiguousarray(pts2d[PNP_IDX], dtype=np.float64)
    und32 = cv2.undistortPoints(img32.reshape(-1, 1, 2), K, D, P=K)
    ok32, rvec32, tvec32 = cv2.solvePnP(obj32, und32, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok32:
        raise AssertionError("32-pt SQPNP failed")
    rvec32, tvec32 = cv2.solvePnPRefineLM(obj32, img32.reshape(-1, 1, 2), K, D, rvec32, tvec32)
    R32, _ = cv2.Rodrigues(rvec32)
    t32 = tvec32.reshape(3)
    proj32, _ = cv2.projectPoints(obj32, rvec32, tvec32, K, D)
    rmse32 = float(np.sqrt(np.mean(np.sum((proj32.reshape(-1, 2) - img32) ** 2, axis=1))))

    # 5-pt oblique_det PnP (no RefineLM, matching oblique_det.py)
    model5 = compute_model5(canon).astype(np.float64)
    kps5 = np.array(
        [
            pts2d[[33, 133, 159, 145]].mean(axis=0),
            pts2d[[362, 263, 386, 374]].mean(axis=0),
            pts2d[4],
            pts2d[61],
            pts2d[291],
        ],
        dtype=np.float64,
    )
    und5 = cv2.undistortPoints(kps5.reshape(-1, 1, 2), K, D, P=K)
    ok5, rvec5, tvec5 = cv2.solvePnP(model5, und5, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok5:
        raise AssertionError("5-pt SQPNP failed")
    R5, _ = cv2.Rodrigues(rvec5)
    t5 = tvec5.reshape(3)

    poi32 = R32 @ canon[poi] + t32
    poi5 = R5 @ canon[poi] + t5
    ang32 = face_angles_oracle(R32, t32)
    ang5 = face_angles_oracle(R5, t5)

    return {
        "R32": R32,
        "t32_mm": t32,
        "rmse32_px": rmse32,
        "poi32_mm": poi32,
        "obl32_deg": ang32["obl"],
        "R5": R5,
        "t5_mm": t5,
        "poi5_mm": poi5,
        "obl5_deg": ang5["obl"],
        "poi_diff_mm": float(np.linalg.norm(poi32 - poi5)),
        "obl_diff_deg": abs(ang32["obl"] - ang5["obl"]),
    }


def evaluate_gimbal_eye_safety_oracle(
    canonical_mm: np.ndarray,
    R: np.ndarray,
    t_mm: np.ndarray,
    K: np.ndarray,
    target_idx: int = 13,
) -> Dict[str, Any]:
    """Mirror gimbal_aim.py eye_safe_circles & evaluate_eye_safety math."""
    canon = np.asarray(canonical_mm, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(t_mm, dtype=np.float64).reshape(3)

    eye_l_mm = R @ canon[EYE_L_IDX] + t
    eye_r_mm = R @ canon[EYE_R_IDX] + t
    depth_cm = float(0.5 * (eye_l_mm[2] + eye_r_mm[2])) / 10.0
    if depth_cm <= 5.0:
        raise AssertionError(f"gimbal_aim depth_cm={depth_cm:.2f} <= 5.0 cm")
    f_px = float(K[0, 0])
    px_per_cm = f_px / depth_cm
    if not (np.isfinite(px_per_cm) and px_per_cm > 0.0):
        raise AssertionError(f"Invalid px_per_cm={px_per_cm}")

    q_cam_mm = R @ canon[target_idx] + t
    spot_cm = q_cam_mm / 10.0
    dist_cm = max(float(np.linalg.norm(spot_cm)), 5.0)
    spot_half = dist_cm * math.tan(math.radians(SPOT_HALF_ANGLE_DEG))
    eyes_cm = [eye_l_mm / 10.0, eye_r_mm / 10.0]
    min_edge_cm = min(float(np.linalg.norm(c - spot_cm)) - EYE_RADIUS_CM - spot_half for c in eyes_cm)

    if min_edge_cm < SAFE_STOP_CM:
        level = "STOP"
    elif min_edge_cm < SAFE_BUFFER_CM:
        level = "WARN"
    else:
        level = "OK"

    # Light-world axes conversion: [x_cam, z_cam, -y_cam]
    world_mm = np.array([q_cam_mm[0], q_cam_mm[2], -q_cam_mm[1]], dtype=np.float64)
    return {
        "level": level,
        "min_edge_cm": min_edge_cm,
        "depth_cm": depth_cm,
        "px_per_cm": px_per_cm,
        "q_cam_mm": q_cam_mm,
        "world_mm": world_mm,
    }


def snapshot_facetracking_state() -> Dict[str, Any]:
    """Capture git status, facemesh_v2 stats, and full non-.git tree stats (read-only)."""
    res = subprocess.run(
        ["git", "-C", str(FACETRACKING_REPO), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    )
    fm_dir = FACETRACKING_REPO / "facemesh_v2"
    files: Dict[str, Tuple[int, int]] = {}
    if fm_dir.is_dir():
        for p in sorted(fm_dir.glob("*.py")):
            st = p.stat()
            files[p.name] = (st.st_mtime_ns, st.st_size)

    tree_stats: Dict[str, Tuple[int, int]] = {}
    if FACETRACKING_ROOT.is_dir():
        for p in sorted(FACETRACKING_ROOT.rglob("*")):
            if ".git" in p.parts:
                continue
            if p.is_file() or p.is_symlink():
                st = p.lstat()
                tree_stats[str(p.relative_to(FACETRACKING_ROOT))] = (st.st_mtime_ns, st.st_size)

    return {
        "git_returncode": res.returncode,
        "git_status_short": res.stdout.strip(),
        "py_stats": files,
        "tree_stats": tree_stats,
    }


def verify_facetracking_unmodified(baseline: Optional[Dict[str, Any]] = None) -> None:
    """Assert /Users/aog/Desktop/facetracking has zero new mutations."""
    cur = snapshot_facetracking_state()
    if cur["git_returncode"] != 0:
        raise AssertionError(f"git status failed on {FACETRACKING_REPO}")
    for line in cur["git_status_short"].splitlines():
        if "facemesh_v2/" in line:
            raise AssertionError(f"facetracking facemesh_v2/ has dirty git entry: {line!r}")
    if baseline is not None:
        if cur["git_status_short"] != baseline["git_status_short"]:
            raise AssertionError(
                f"facetracking git status changed! before={baseline['git_status_short']!r}, after={cur['git_status_short']!r}"
            )
        if cur["py_stats"] != baseline["py_stats"]:
            raise AssertionError("facetracking/facemesh_v2/*.py mtime or size changed!")
        if "tree_stats" in baseline and cur["tree_stats"] != baseline["tree_stats"]:
            before_keys = set(baseline["tree_stats"])
            after_keys = set(cur["tree_stats"])
            added = sorted(after_keys - before_keys)
            removed = sorted(before_keys - after_keys)
            modified = sorted(
                k for k in (before_keys & after_keys) if cur["tree_stats"][k] != baseline["tree_stats"][k]
            )
            raise AssertionError(
                f"facetracking tree_stats changed! added={added[:5]}, removed={removed[:5]}, modified={modified[:5]}"
            )
