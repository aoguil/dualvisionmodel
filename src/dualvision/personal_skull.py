"""Canonical millimetre-scale skull enrollment and local profile storage."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .calibration import StereoCalibration

PROFILE_DIR_NAME = "profiles"
POSE_BINS = ("front", "left", "right", "up", "down")
_TEMPLATE_FILE = "skull_template.json"
_ACTIVE_FILE = "active.json"
_SYMMETRIC_PAIRS = ((0, 2), (1, 3), (7, 8), (9, 10), (13, 14))
_MULTIVIEW_PAIRS = _SYMMETRIC_PAIRS + ((15, 17), (16, 18))
_MIDLINE_INDICES = (4, 5, 6, 11, 12)
_ZERO3 = np.zeros(3, dtype=np.float64)


@dataclass
class StereoSkullObservation:
    """Unfiltered stereo 2D pixel + optional 3D observation for skull enrollment."""

    seq: int
    timestamp: float
    obs0_px: np.ndarray
    obs1_px: np.ndarray
    valid_mask: np.ndarray
    conf0: np.ndarray
    conf1: np.ndarray
    xyz_3d: np.ndarray
    triangulated_mask: np.ndarray
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    vis0_mask: np.ndarray | None = None
    vis1_mask: np.ndarray | None = None


def classify_pose_bin(yaw_deg: float | None, pitch_deg: float | None = None) -> str | None:
    """Classify a pose, resolving overlaps in POSE_BINS order."""
    if yaw_deg is None or not np.isfinite(yaw_deg):
        return None
    if pitch_deg is not None and not np.isfinite(pitch_deg):
        return None
    if abs(yaw_deg) <= 15 and (pitch_deg is None or abs(pitch_deg) <= 15):
        return "front"
    if 22 <= yaw_deg <= 68:
        return "left"
    if -68 <= yaw_deg <= -22:
        return "right"
    if pitch_deg is not None and abs(yaw_deg) <= 25:
        if pitch_deg >= 14:
            return "up"
        if pitch_deg <= -14:
            return "down"
    return None

# Packaged fallback for deployments that omit the C source tree.
_PACKAGED_TEMPLATE = np.array([
    (17.599074878617, 6.383763316892, -16.188306180834),
    (44.273436223298, 6.190696993295, -19.105929635043),
    (-17.598168386800, 6.383729267452, -16.188308464841),
    (-44.272745354625, 6.190731042735, -19.105927351036),
    (0.000000000000, 0.000000000000, 0.000000000000),
    (-0.000026532046, -6.621535699393, 5.770780018920),
    (-0.000093956874, -24.831429924049, 20.638299792684),
    (17.408216790651, -29.132031727458, -3.812407301370),
    (-17.407963371484, -29.131879433693, -3.812277693113),
    (22.306498331776, -65.646430932710, -8.128701363300),
    (-22.306302265673, -65.646467027942, -8.128947894049),
    (-0.000005629690, -53.585081377385, 8.864298587301),
    (0.000000000000, -107.280703266181, -0.000000000000),
    (46.117377257267, -26.534897220253, -16.796028453813),
    (-46.116519770858, -26.534858384944, -16.796180107930),
    (70.176054891634, -32.004270973306, -60.019792867394),
    (91.966089122021, -11.945561572323, -122.830032490930),
    (-70.175339759498, -32.004384528519, -60.020568450499),
    (-91.964712266712, -11.945710386671, -122.831048894240),
])


def _default_template():
    header = Path(__file__).resolve().parents[2] / "edge/nir25/nir25_skull_template.h"
    try:
        # Match the in-tree evaluator, including builds from older source revisions.
        rows = re.findall(r"^    \{([^{}]+)\}, /\* P\d+ \*/", header.read_text(), re.M)
        points = np.array([[float(value) for value in row.split(",")] for row in rows])
        if points.shape == (19, 3) and np.isfinite(points).all():
            return points
    except (OSError, ValueError):
        pass
    return _PACKAGED_TEMPLATE


DEFAULT_SKULL_TEMPLATE = _default_template()
DEFAULT_SKULL_TEMPLATE.setflags(write=False)


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Degenerate skull axes")
    return vector / length


def _observed_canonical(points, valid, fallback):
    points = np.asarray(points, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if points.shape != (19, 3) or valid.shape != (19,):
        raise ValueError("Expected 19 three-dimensional skull points and a 19-point mask")
    valid = valid & np.isfinite(points).all(axis=1)
    if valid[:15].sum() < 10:
        raise ValueError("Need at least 10 usable facial points")
    if valid[[0, 1, 2, 3, 4, 12]].all():
        x = _unit(points[:2].mean(axis=0) - points[2:4].mean(axis=0))
        up = points[4] - points[12]
        y = _unit(up - (up @ x) * x)
        local = (points - points[4]) @ np.column_stack((x, y, np.cross(x, y)))
    else:
        # Partial frames use an SE(3) fit from the available facial anchors.
        reference = fallback[:15][valid[:15]]
        measured = points[:15][valid[:15]]
        reference_mean, measured_mean = reference.mean(axis=0), measured.mean(axis=0)
        cov = (measured - measured_mean).T @ (reference - reference_mean)
        u, singular, vt = np.linalg.svd(cov)
        if singular[1] < 1e-6:
            raise ValueError("Facial points do not constrain skull orientation")
        u[:, -1] *= np.linalg.det(u @ vt)
        rotation = u @ vt
        origin = points[4] if valid[4] else measured_mean - reference_mean @ rotation.T
        local = (points - origin) @ rotation
    local[~valid] = np.nan
    for ear, cheek, sign in ((slice(15, 17), 13, 1), (slice(17, 19), 14, -1)):
        lateral = sign * local[cheek, 0] if valid[cheek] else 0.
        ear_points = local[ear]
        unreliable = ((sign * ear_points[:, 0] <= lateral) | (ear_points[:, 2] >= 0)
                      | (np.linalg.norm(ear_points, axis=1) > 1.55 * np.linalg.norm(fallback[ear], axis=1)))
        ear_points[unreliable] = np.nan
    return local


def _fill_missing(local, fallback):
    facial = np.flatnonzero(np.isfinite(local[:15]).all(axis=1))
    first, second = np.triu_indices(len(facial), 1)
    measured = np.linalg.norm(local[facial[first]] - local[facial[second]], axis=1)
    reference = np.linalg.norm(fallback[facial[first]] - fallback[facial[second]], axis=1)
    usable = reference > 1e-6
    if not usable.any():
        raise ValueError("Invalid fallback facial geometry")
    scale = np.median(measured[usable] / reference[usable])
    vertical = scale
    if np.isfinite(local[[0, 1, 2, 3, 12]]).all():
        vertical = np.linalg.norm(local[12] - local[:4].mean(axis=0))
        vertical /= np.linalg.norm(fallback[12] - fallback[:4].mean(axis=0))
    lateral = scale
    for pair in ([13, 14], [1, 3]):
        if np.isfinite(local[pair]).all():
            lateral = abs(np.diff(local[pair, 0])[0] / np.diff(fallback[pair, 0])[0])
            break
    if not np.isfinite(vertical + lateral) or min(vertical, lateral) <= 0:
        raise ValueError("Invalid anatomical skull scale")
    return np.where(np.isfinite(local), local, fallback * [lateral, vertical, vertical])


def canonicalize_skull_points(points_19x3_mm: np.ndarray, valid_mask: np.ndarray,
                              fallback_template: np.ndarray) -> np.ndarray:
    """Use the anatomical eye and chin axes to align a metric observation."""
    fallback = np.asarray(fallback_template, dtype=float)
    if fallback.shape != (19, 3) or not np.isfinite(fallback).all():
        raise ValueError("Invalid fallback skull template")
    return _fill_missing(_observed_canonical(points_19x3_mm, valid_mask, fallback), fallback)


def _validate_anatomy(points, *, multiview=False):
    if not (
        points.shape == (19, 3) and np.isfinite(points).all()
        and 50 <= np.linalg.norm(points[1] - points[3]) <= 125
        and 65 <= np.linalg.norm(points[6] - points[12]) <= 140
    ):
        raise ValueError("Skull points fall outside the enrollment anatomy bounds")
    if multiview:
        eye_axis = points[:2].mean(axis=0) - points[2:4].mean(axis=0)
        forward = np.cross(eye_axis, points[4] - points[12])
        if not 48 <= np.linalg.norm(eye_axis) <= 80 or (points[6] - points[4]) @ forward <= 0:
            raise ValueError("Skull points fall outside the IPD or handedness bounds")
        max_z_skew = max(abs(points[left, 2] - points[right, 2])
                        for left, right in _MULTIVIEW_PAIRS)
        if max_z_skew > 8:
            raise ValueError(f"Mirrored skull Z skew too large ({max_z_skew:.2f} mm > 8.0 mm)")


def _subject_dir(root, subject_id):
    if not isinstance(subject_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", subject_id):
        raise ValueError("Invalid skull subject identifier")
    return root / subject_id


def _write_json(path, payload, *, max_bytes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            if max_bytes is not None and temporary.stat().st_size >= max_bytes:
                raise ValueError("Skull profile exceeds the RV1126B template size limit")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def enroll_personal_skull(frames_3d: list[np.ndarray], valid_masks: list[np.ndarray], *,
                         subject_id: str, output_root: Path, calib_sig: str = "") -> dict:
    """Persist the robust median of clean, rigidly aligned skull observations."""
    root = Path(output_root) / PROFILE_DIR_NAME
    directory = _subject_dir(root, subject_id)
    if len(frames_3d) == 0 or len(frames_3d) != len(valid_masks):
        raise ValueError("Provide at least one skull observation and one mask per frame")
    aligned = []
    for frame, mask in zip(frames_3d, valid_masks):
        try:
            local = _observed_canonical(frame, mask, DEFAULT_SKULL_TEMPLATE)
        except ValueError:
            continue
        aligned.append(local)
    if not aligned:
        raise ValueError("No usable skull observations")
    aligned = np.stack(aligned)
    # Missing landmarks never vote for a synthetic fallback coordinate.
    median = np.ma.median(np.ma.masked_invalid(aligned), axis=0).filled(np.nan)
    distances = np.linalg.norm(aligned - median, axis=2)
    deviation = np.nanmax(distances[:, :15], axis=1)
    kept = aligned[deviation <= 20.]
    if not len(kept):
        raise ValueError("Skull observations disagree by more than 20 mm")
    points = np.ma.median(np.ma.masked_invalid(kept), axis=0).filled(np.nan)
    # The coordinate-wise consensus may shift the measured eye/chin axes slightly.
    points = canonicalize_skull_points(points, np.isfinite(points).all(axis=1), DEFAULT_SKULL_TEMPLATE)
    _validate_anatomy(points)
    payload = dict(schema_version=1, subject_id=subject_id, method="legacy_3d_median",
                   frames_used=len(kept), calib_sig=calib_sig,
                   created_at=datetime.now(timezone.utc).isoformat(),
                   points_mm=points.tolist(), intra_spread_mm=float(np.nanmedian(
                       np.linalg.norm(kept[:, :15] - points[:15], axis=2))))
    _write_json(directory / _TEMPLATE_FILE, payload)
    _write_json(root / _ACTIVE_FILE, {"subject_id": subject_id})
    return payload


def _extract_stereo_obs(obs) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(obs, dict):
        obs0 = np.asarray(obs["obs0_px"], dtype=np.float64)
        obs1 = np.asarray(obs["obs1_px"], dtype=np.float64)
        valid = np.asarray(obs["valid_mask"], dtype=bool)
        xyz = np.asarray(obs.get("xyz_3d", np.full((19, 3), np.nan)), dtype=np.float64)
        tri = np.asarray(obs.get("triangulated_mask", np.zeros(19, dtype=bool)), dtype=bool)
    else:
        obs0 = np.asarray(obs.obs0_px, dtype=np.float64)
        obs1 = np.asarray(obs.obs1_px, dtype=np.float64)
        valid = np.asarray(obs.valid_mask, dtype=bool)
        xyz = np.asarray(obs.xyz_3d, dtype=np.float64)
        tri = np.asarray(obs.triangulated_mask, dtype=bool)
    if obs0.shape != (19, 2) or obs1.shape != (19, 2) or valid.shape != (19,):
        raise ValueError("Expected (19, 2) pixel observations and (19,) valid_mask")
    if xyz.shape != (19, 3):
        xyz = np.full((19, 3), np.nan, dtype=np.float64)
    if tri.shape != (19,):
        tri = np.zeros(19, dtype=bool)
    return obs0, obs1, valid, xyz, tri


def _init_pnp_pose(
    tmpl_15: np.ndarray,
    obs0_15: np.ndarray,
    idx: np.ndarray,
    K0: np.ndarray,
    dist0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    obj = np.ascontiguousarray(tmpl_15[idx], dtype=np.float64)
    img = np.ascontiguousarray(obs0_15[idx], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K0, dist0, flags=cv2.SOLVEPNP_EPNP)
    if ok and np.isfinite(rvec).all() and np.isfinite(tvec).all() and 50.0 < float(tvec.ravel()[2]) < 2500.0:
        ok2, rvec2, tvec2 = cv2.solvePnP(
            obj, img, K0, dist0, rvec=rvec, tvec=tvec,
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok2 and np.isfinite(rvec2).all() and np.isfinite(tvec2).all() and 50.0 < float(tvec2.ravel()[2]) < 2500.0:
            return rvec2.reshape(3), tvec2.reshape(3)
        return rvec.reshape(3), tvec.reshape(3)
    # Frontal fallback guess (R = diag(1, -1, -1), Z = 600 mm)
    r_guess = np.array([np.pi, 0.0, 0.0], dtype=np.float64)
    t_guess = np.array([0.0, 0.0, 600.0], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        obj, img, K0, dist0, rvec=r_guess, tvec=t_guess,
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if ok and np.isfinite(rvec).all() and np.isfinite(tvec).all() and 50.0 < float(tvec.ravel()[2]) < 2500.0:
        return rvec.reshape(3), tvec.reshape(3)
    return None


def _fit_stereo_se3_pose(
    tmpl_15: np.ndarray,
    obs0_15: np.ndarray,
    obs1_15: np.ndarray,
    idx: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    K0: np.ndarray,
    dist0: np.ndarray,
    K1: np.ndarray,
    dist1: np.ndarray,
    R_s: np.ndarray,
    T_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refine 6-DoF SE(3) pose (scale=1) against stereo 2D pixels; return (rvec, tvec, err_px)."""
    pts_obj = tmpl_15[idx]
    o0 = obs0_15[idx]
    o1 = obs1_15[idx]

    def res_fn(p: np.ndarray) -> np.ndarray:
        R_k, _ = cv2.Rodrigues(p[:3])
        c0 = pts_obj @ R_k.T + p[3:6]
        c1 = c0 @ R_s.T + T_s
        if np.any(c0[:, 2] <= 1.0) or np.any(c1[:, 2] <= 1.0):
            return np.full(len(idx) * 4, 1e3, dtype=np.float64)
        p0, _ = cv2.projectPoints(c0, _ZERO3, _ZERO3, K0, dist0)
        p1, _ = cv2.projectPoints(c1, _ZERO3, _ZERO3, K1, dist1)
        return np.concatenate([(p0.reshape(-1, 2) - o0).ravel(), (p1.reshape(-1, 2) - o1).ravel()])

    sol = least_squares(res_fn, np.concatenate([rvec_init, tvec_init]), method="lm", max_nfev=30)
    rvec = sol.x[:3]
    tvec = sol.x[3:6]
    R_k, _ = cv2.Rodrigues(rvec)
    c0 = pts_obj @ R_k.T + tvec
    c1 = c0 @ R_s.T + T_s
    p0, _ = cv2.projectPoints(c0, _ZERO3, _ZERO3, K0, dist0)
    p1, _ = cv2.projectPoints(c1, _ZERO3, _ZERO3, K1, dist1)
    d0 = np.linalg.norm(p0.reshape(-1, 2) - o0, axis=1)
    d1 = np.linalg.norm(p1.reshape(-1, 2) - o1, axis=1)
    return rvec, tvec, np.concatenate([d0, d1])


def enroll_personal_skull_stereo_ba(
    observations: list[StereoSkullObservation],
    calibration,
    *,
    subject_id: str,
    output_root: Path,
    calib_sig: str = "",
    init_template: np.ndarray | None = None,
    max_fit_rmse_px: float = 5.5,
) -> dict:
    """Jointly optimize canonical 15-pt personal skull + per-frame SE(3) poses in stereo 2D pixels."""
    root = Path(output_root) / PROFILE_DIR_NAME
    directory = _subject_dir(root, subject_id)

    if init_template is not None:
        tmpl0 = np.asarray(init_template, dtype=np.float64)[:15].copy()
        if tmpl0.shape != (15, 3) or not np.isfinite(tmpl0).all():
            raise ValueError("Invalid init_template for stereo 2D-BA enrollment")
    else:
        tmpl0 = DEFAULT_SKULL_TEMPLATE[:15].copy()

    K0 = np.asarray(calibration.cam0.K, dtype=np.float64)
    dist0 = np.asarray(calibration.cam0.dist_coeffs, dtype=np.float64)
    K1 = np.asarray(calibration.cam1.K, dtype=np.float64)
    dist1 = np.asarray(calibration.cam1.dist_coeffs, dtype=np.float64)
    R_s = np.asarray(calibration.R, dtype=np.float64)
    T_s = np.asarray(calibration.T_mm, dtype=np.float64).reshape(3)

    usable = []
    for raw in observations:
        try:
            obs0, obs1, valid, xyz, tri = _extract_stereo_obs(raw)
        except (KeyError, TypeError, ValueError):
            continue
        valid_15 = valid[:15] & np.isfinite(obs0[:15]).all(axis=1) & np.isfinite(obs1[:15]).all(axis=1)
        idx = np.flatnonzero(valid_15)
        if len(idx) < 10:
            continue
        pose = _init_pnp_pose(tmpl0, obs0[:15], idx, K0, dist0)
        if pose is None:
            continue
        usable.append((obs0[:15], obs1[:15], idx, pose[0], pose[1], xyz[:15], tri[:15]))

    if len(usable) < 3:
        raise ValueError(f"Need at least 3 usable stereo skull observations (got {len(usable)})")

    n_frames = len(usable)
    n_data = sum(len(item[2]) * 4 for item in usable)
    n_gauge = 45
    n_sym = len(_SYMMETRIC_PAIRS) * 3 + len(_MIDLINE_INDICES)
    n_res = n_data + n_gauge + n_sym
    n_params = 6 * n_frames + 45

    sym_w = max(1.0, float(np.sqrt(n_frames / 2.0))) / 3.0
    gauge_w = 0.35

    sparsity = lil_matrix((n_res, n_params), dtype=int)
    row = 0
    for k, (_, _, idx, _, _, _, _) in enumerate(usable):
        p_col = 6 * k
        for pt in idx:
            t_col = 6 * n_frames + 3 * int(pt)
            sparsity[row : row + 4, p_col : p_col + 6] = 1
            sparsity[row : row + 4, t_col : t_col + 3] = 1
            row += 4
    for i in range(45):
        sparsity[row + i, 6 * n_frames + i] = 1
    row += 45
    for l_idx, r_idx in _SYMMETRIC_PAIRS:
        lc = 6 * n_frames + 3 * l_idx
        rc = 6 * n_frames + 3 * r_idx
        for axis in range(3):
            sparsity[row + axis, lc + axis] = 1
            sparsity[row + axis, rc + axis] = 1
        row += 3
    for m_idx in _MIDLINE_INDICES:
        sparsity[row, 6 * n_frames + 3 * m_idx] = 1
        row += 1

    x0 = np.zeros(n_params, dtype=np.float64)
    for k, (_, _, _, rvec, tvec, _, _) in enumerate(usable):
        x0[6 * k : 6 * k + 3] = rvec
        x0[6 * k + 3 : 6 * k + 6] = tvec

    def residuals(x: np.ndarray) -> np.ndarray:
        delta = x[6 * n_frames :].reshape(15, 3)
        tmpl = tmpl0 + delta
        out = np.empty(n_res, dtype=np.float64)
        cursor = 0
        for k, (obs0_15, obs1_15, idx, _, _, _, _) in enumerate(usable):
            rvec = x[6 * k : 6 * k + 3]
            tvec = x[6 * k + 3 : 6 * k + 6]
            R_k, _ = cv2.Rodrigues(rvec)
            pts_c0 = tmpl[idx] @ R_k.T + tvec
            pts_c1 = pts_c0 @ R_s.T + T_s
            n_k = len(idx) * 4
            if np.any(pts_c0[:, 2] <= 1.0) or np.any(pts_c1[:, 2] <= 1.0):
                out[cursor : cursor + n_k] = 1e3
            else:
                p0, _ = cv2.projectPoints(pts_c0, _ZERO3, _ZERO3, K0, dist0)
                p1, _ = cv2.projectPoints(pts_c1, _ZERO3, _ZERO3, K1, dist1)
                d0 = p0.reshape(-1, 2) - obs0_15[idx]
                d1 = p1.reshape(-1, 2) - obs1_15[idx]
                block = np.hstack([d0, d1]).ravel()
                out[cursor : cursor + n_k] = block
            cursor += n_k
        out[cursor : cursor + 45] = gauge_w * delta.ravel()
        cursor += 45
        for l_idx, r_idx in _SYMMETRIC_PAIRS:
            out[cursor] = sym_w * (tmpl[l_idx, 0] + tmpl[r_idx, 0])
            out[cursor + 1] = sym_w * (tmpl[l_idx, 1] - tmpl[r_idx, 1])
            out[cursor + 2] = sym_w * (tmpl[l_idx, 2] - tmpl[r_idx, 2])
            cursor += 3
        for m_idx in _MIDLINE_INDICES:
            out[cursor] = sym_w * tmpl[m_idx, 0]
            cursor += 1
        return out

    result = least_squares(
        residuals,
        x0,
        jac_sparsity=sparsity,
        loss="soft_l1",
        f_scale=4.0,
        max_nfev=100,
    )
    tmpl_opt = tmpl0 + result.x[6 * n_frames :].reshape(15, 3)

    opt_19 = np.full((19, 3), np.nan, dtype=np.float64)
    opt_19[:15] = tmpl_opt
    valid_19 = np.zeros(19, dtype=bool)
    valid_19[:15] = True
    points = canonicalize_skull_points(opt_19, valid_19, DEFAULT_SKULL_TEMPLATE)
    _validate_anatomy(points)

    max_z_skew = max(abs(float(points[l_idx, 2] - points[r_idx, 2])) for l_idx, r_idx in _SYMMETRIC_PAIRS)
    if max_z_skew > 8.0:
        raise ValueError(f"Mirrored facial Z skew too large ({max_z_skew:.2f} mm > 8.0 mm)")

    # Re-fit each frame's 6-DoF SE(3) pose cleanly against canonical points[:15] at scale=1.0
    all_err_px = []
    yaws_deg = []
    spread_mm_samples = []
    focal0 = float(np.mean(np.diag(K0)[:2]))
    for obs0_15, obs1_15, idx, _, _, xyz_15, tri_15 in usable:
        pose = _init_pnp_pose(points[:15], obs0_15, idx, K0, dist0)
        if pose is None:
            continue
        rvec, tvec, errs = _fit_stereo_se3_pose(
            points[:15], obs0_15, obs1_15, idx, pose[0], pose[1],
            K0, dist0, K1, dist1, R_s, T_s,
        )
        all_err_px.append(errs)
        R_k, _ = cv2.Rodrigues(rvec)
        forward = R_k[:, 2]
        yaws_deg.append(float(np.degrees(np.arctan2(forward[0], -forward[2]))))
        tri_valid = tri_15 & np.isfinite(xyz_15).all(axis=1)
        if int(tri_valid.sum()) >= 6:
            local_3d = (xyz_15[tri_valid] - tvec) @ R_k
            spread_mm_samples.append(np.linalg.norm(local_3d - points[:15][tri_valid], axis=1))
        else:
            z_med = max(250.0, float(tvec[2]))
            spread_mm_samples.append(errs * (z_med / max(1.0, focal0)))

    if not all_err_px:
        raise ValueError("Failed to re-fit canonical personal skull poses")
    flat_errs = np.concatenate(all_err_px)
    fit_rmse_px = float(np.sqrt(np.mean(flat_errs ** 2)))
    if not np.isfinite(fit_rmse_px) or fit_rmse_px > float(max_fit_rmse_px):
        raise ValueError(
            f"Stereo 2D-BA fit RMSE {fit_rmse_px:.2f} px exceeds limit {float(max_fit_rmse_px):.2f} px"
        )
    intra_spread_mm = float(np.median(np.concatenate(spread_mm_samples))) if spread_mm_samples else 0.0
    pose_span_deg = float(max(yaws_deg) - min(yaws_deg)) if len(yaws_deg) >= 2 else 0.0

    payload = dict(
        schema_version=1,
        subject_id=subject_id,
        method="stereo_2d_ba",
        frames_used=n_frames,
        calib_sig=calib_sig,
        fit_rmse_px=round(fit_rmse_px, 4),
        intra_spread_mm=round(intra_spread_mm, 4),
        pose_span_deg=round(pose_span_deg, 2),
        created_at=datetime.now(timezone.utc).isoformat(),
        points_mm=points.tolist(),
    )
    _write_json(directory / _TEMPLATE_FILE, payload)
    _write_json(root / _ACTIVE_FILE, {"subject_id": subject_id})
    return payload


@dataclass(frozen=True)
class _MultiviewFrame:
    pixels: tuple[np.ndarray, np.ndarray]
    indices: tuple[np.ndarray, np.ndarray]
    pose: np.ndarray
    pose_bin: str | None
    xyz: np.ndarray
    triangulated: np.ndarray


def _multiview_pose(points, pixels, indices, cameras, rotation, translation):
    for camera in sorted(range(2), key=lambda i: len(indices[i]), reverse=True):
        if len(indices[camera]) < 4:
            break
        try:
            pose = _init_pnp_pose(points, pixels[camera], indices[camera], *cameras[camera])
        except cv2.error:
            continue
        if pose is not None:
            rvec, tvec = pose
            if camera == 1:
                rvec = cv2.Rodrigues(rotation.T @ cv2.Rodrigues(rvec)[0])[0].ravel()
                tvec = rotation.T @ (tvec - translation)
            return np.r_[rvec, tvec]

    # If visibility is split between cameras, seed PnP with cam1 rays
    # transferred to cam0 at nominal depth. Stereo refinement uses native pixels.
    if max(map(len, indices)) < 4:
        idx0, idx1 = indices
        rays = cv2.undistortPoints(pixels[1][idx1], *cameras[1]).reshape(-1, 2)
        approx_c0 = (600 * np.column_stack((rays, np.ones(len(rays)))) - translation) @ rotation
        transferred = cv2.projectPoints(approx_c0, _ZERO3, _ZERO3, *cameras[0])[0]
        combined = pixels[0].copy()
        combined[idx1] = transferred.reshape(-1, 2)
        combined[idx0] = pixels[0][idx0]
        try:
            pose = _init_pnp_pose(points, combined, np.union1d(idx0, idx1), *cameras[0])
        except cv2.error:
            return None
        if pose is not None:
            return np.r_[pose[0], pose[1]]
    return None


def _multiview_angles(rvec):
    forward = cv2.Rodrigues(rvec)[0][:, 2]
    yaw = np.degrees(np.arctan2(forward[0], -forward[2]))
    pitch = np.degrees(np.arctan2(forward[1], np.hypot(forward[0], forward[2])))
    return float(yaw), float(pitch)


def _stereo_pixel_residual(points, pose, pixels, indices, cameras, rotation, translation):
    xyz0 = points @ cv2.Rodrigues(pose[:3])[0].T + pose[3:]
    xyz1 = xyz0 @ rotation.T + translation
    residual = []
    for xyz, obs, idx, intrinsics in zip((xyz0, xyz1), pixels, indices, cameras):
        if not len(idx):
            continue
        visible = xyz[idx]
        if (visible[:, 2] <= 1).any():
            residual.append(np.full(2 * len(idx), 1e3))
            continue
        projected = cv2.projectPoints(visible, _ZERO3, _ZERO3, *intrinsics)[0]
        residual.append((projected.reshape(-1, 2) - obs[idx]).ravel())
    return np.concatenate(residual)


def _multiview_bundle_adjust(training, initial, obs_counts, stereo):
    pose_end = 6 * len(training)
    n_data = 2 * sum(len(idx) for frame in training for idx in frame.indices)
    weights = np.full(19, 0.30)
    weights[15:] = np.where(obs_counts[15:] < 2, 0.8, 0.30)
    left, right = np.array(_MULTIVIEW_PAIRS).T
    mirror = np.array([-1., 1., 1.])
    sparsity = lil_matrix((n_data + 57 + 3 * len(left) + len(_MIDLINE_INDICES),
                           pose_end + 57), dtype=bool)
    row = 0
    for k, frame in enumerate(training):
        for idx in frame.indices:
            for point in idx:
                col = pose_end + 3 * point
                sparsity[row:row + 2, 6 * k:6 * k + 6] = True
                sparsity[row:row + 2, col:col + 3] = True
                row += 2
    for col in range(57):
        sparsity[row + col, pose_end + col] = True
    row += 57
    for l_idx, r_idx in _MULTIVIEW_PAIRS:
        for axis in range(3):
            sparsity[row, pose_end + 3 * l_idx + axis] = True
            sparsity[row, pose_end + 3 * r_idx + axis] = True
            row += 1
    for point in _MIDLINE_INDICES:
        sparsity[row, pose_end + 3 * point] = True
        row += 1

    sym_w = max(1.0, float(np.sqrt(len(training))))
    sym_axis_w = np.array([sym_w / 3.0, sym_w / 3.0, (2.0 * sym_w) / 3.0], dtype=float)

    def residuals(x):
        points = DEFAULT_SKULL_TEMPLATE + x[pose_end:].reshape(19, 3)
        data = [_stereo_pixel_residual(points, pose, frame.pixels, frame.indices, *stereo)
                for frame, pose in zip(training, x[:pose_end].reshape(-1, 6))]
        gauge = (weights[:, None] * (points - DEFAULT_SKULL_TEMPLATE)).ravel()
        symmetry = ((points[left] - points[right] * mirror) * sym_axis_w).ravel()
        midline = points[list(_MIDLINE_INDICES), 0] * (sym_w / 3.0)
        return np.concatenate([*data, gauge, symmetry, midline])

    x0 = np.concatenate([*(frame.pose for frame in training),
                         (initial - DEFAULT_SKULL_TEMPLATE).ravel()])
    result = least_squares(residuals, x0, jac_sparsity=sparsity.tocsr(),
                           loss="soft_l1", f_scale=4.0, max_nfev=120, x_scale="jac")
    return DEFAULT_SKULL_TEMPLATE + result.x[pose_end:].reshape(19, 3)


def _multiview_quality(points, frames, holdout, stereo):
    errors, blind_errors, frontal_errors, profile_errors = [], [], [], []
    spread_samples, yaws = [], []
    cameras, _, _ = stereo
    focal = np.diag(cameras[0][0])[:2].mean()
    for k, frame in enumerate(frames):
        def residual(pose):
            return _stereo_pixel_residual(points, pose, frame.pixels, frame.indices, *stereo)

        initial = _multiview_pose(points, frame.pixels, frame.indices, *stereo)
        if initial is None:
            initial = frame.pose
        fit = least_squares(residual, initial, method="lm", max_nfev=50)
        distances = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
        errors.append(distances)
        yaws.append(_multiview_angles(fit.x[:3])[0])
        if k in holdout:
            blind_errors.append(distances)
            if frame.pose_bin == "front":
                frontal_errors.append(distances)
            elif frame.pose_bin in ("left", "right"):
                profile_errors.append(distances)

        tri = frame.triangulated & np.isfinite(frame.xyz).all(axis=1)
        tri &= np.isin(np.arange(19), np.intersect1d(*frame.indices))
        if tri.sum() >= 6:
            local = (frame.xyz[tri] - fit.x[3:]) @ cv2.Rodrigues(fit.x[:3])[0]
            spread_samples.append(np.linalg.norm(local - points[tri], axis=1))
        else:
            spread_samples.append(distances * max(1., float(fit.x[5])) / focal)

    def rmse(groups):
        return float(np.sqrt(np.mean(np.concatenate(groups) ** 2))) if groups else None

    report = dict(frontal_rmse_px=rmse(frontal_errors), profile_rmse_px=rmse(profile_errors),
                  blind_holdout_rmse_px=rmse(blind_errors))
    return rmse(errors), float(np.median(np.concatenate(spread_samples))), yaws, report


def enroll_personal_skull_multiview_ba(
    observations: list[StereoSkullObservation],
    calibration: StereoCalibration,
    *,
    subject_id: str,
    output_root: Path,
    calib_sig: str = "",
    init_template: np.ndarray | None = None,
    max_fit_rmse_px: float = 5.0,
    require_profile_bins: bool = True,
    activate: bool = True,
) -> dict:
    """Enroll a metric 19-point skull from independent native-camera observations."""
    root = Path(output_root) / PROFILE_DIR_NAME
    directory = _subject_dir(root, subject_id)
    initial = DEFAULT_SKULL_TEMPLATE if init_template is None else np.asarray(init_template, dtype=float)
    if initial.shape != (19, 3) or not np.isfinite(initial).all():
        raise ValueError("Expected a finite (19, 3) init_template")
    if not np.isfinite(max_fit_rmse_px) or max_fit_rmse_px <= 0:
        raise ValueError("Expected a positive finite fit RMSE limit")

    cameras = tuple((np.asarray(cam.K, dtype=float), np.asarray(cam.dist_coeffs, dtype=float))
                    for cam in (calibration.cam0, calibration.cam1))
    stereo = (cameras, np.asarray(calibration.R, dtype=float),
              np.asarray(calibration.T_mm, dtype=float).reshape(3))
    frames = []
    bins = {name: [] for name in POSE_BINS}
    for obs in observations:
        try:
            obs0, obs1, valid, xyz, tri = _extract_stereo_obs(obs)
            pixels = (obs0, obs1)
            indices = []
            for camera, field in enumerate(("vis0_mask", "vis1_mask")):
                mask = obs.get(field) if isinstance(obs, dict) else getattr(obs, field, None)
                mask = valid if mask is None else np.asarray(mask, dtype=bool)
                if mask.shape != (19,):
                    raise ValueError("Expected a 19-point visibility mask")
                indices.append(np.flatnonzero(mask & np.isfinite(pixels[camera]).all(axis=1)))
            indices = tuple(indices)
            if len(np.union1d(*indices)) < 6:
                continue
            pose = _multiview_pose(initial, pixels, indices, *stereo)
        except (ValueError, KeyError, TypeError, cv2.error):
            continue
        if pose is None:
            continue
        if max(map(len, indices)) < 4:
            pose = least_squares(lambda p: _stereo_pixel_residual(
                initial, p, pixels, indices, *stereo), pose, method="lm", max_nfev=50).x
        yaw_k, pitch_k = _multiview_angles(pose[:3])
        pose_bin = classify_pose_bin(yaw_k, pitch_k)
        if pose_bin is not None:
            bins[pose_bin].append(len(frames))
        frames.append(_MultiviewFrame(pixels, indices, pose, pose_bin, xyz, tri))

    bin_counts = {name: len(members) for name, members in bins.items()}
    if require_profile_bins and len(frames) >= 6 and any(bin_counts[name] < 2 for name in POSE_BINS[:3]):
        # Desk-mounted cameras naturally tilt 10-25 deg in pitch and 3-10 deg in neutral yaw,
        # and live monocular EPNP vs stereo BA PnP can differ by 4-8 deg. When real left-right
        # yaw diversity exists (>= 22 deg span), compensate neutral yaw/pitch offsets cleanly.
        solved_angles = [_multiview_angles(f.pose[:3]) for f in frames]
        raw_yaws = [a[0] for a in solved_angles]
        if max(raw_yaws) - min(raw_yaws) >= 22.0:
            near_front_yaws = [y for y, _ in solved_angles if abs(y) <= 18.0]
            yaw_zero = float(np.clip(np.median(near_front_yaws), -10.0, 10.0)) if near_front_yaws else 0.0
            near_front_pitches = [p for y, p in solved_angles if abs(y - yaw_zero) <= 18.0]
            pitch_zero = float(np.median(near_front_pitches)) if near_front_pitches else 0.0
            bins = {name: [] for name in POSE_BINS}
            rebinned = []
            for k, (frame, (yk, pk)) in enumerate(zip(frames, solved_angles)):
                y_rel = yk - yaw_zero
                p_rel = pk - pitch_zero
                if abs(y_rel) <= 12.0 and abs(p_rel) <= 22.0:
                    b = "front"
                elif 12.0 < y_rel <= 75.0:
                    b = "left"
                elif -75.0 <= y_rel < -12.0:
                    b = "right"
                elif abs(y_rel) <= 25.0 and p_rel >= 10.0:
                    b = "up"
                elif abs(y_rel) <= 25.0 and p_rel <= -10.0:
                    b = "down"
                else:
                    b = None
                if b is not None:
                    bins[b].append(k)
                rebinned.append(_MultiviewFrame(frame.pixels, frame.indices, frame.pose, b, frame.xyz, frame.triangulated))
            frames = rebinned
            bin_counts = {name: len(members) for name, members in bins.items()}

    if require_profile_bins and (len(frames) < 6 or any(bin_counts[name] < 2 for name in POSE_BINS[:3])):
        solved_yaws = [_multiview_angles(f.pose[:3])[0] for f in frames] if frames else []
        yrange = f", yaw_range=[{min(solved_yaws):.1f}, {max(solved_yaws):.1f}]" if solved_yaws else ""
        raise ValueError(
            "Need at least two usable observations in each front, left and right pose bin "
            f"(got front={bin_counts['front']}, left={bin_counts['left']}, right={bin_counts['right']}{yrange})"
        )
    if len(frames) < 3:
        raise ValueError("Need at least three usable stereo skull observations")
    holdout = {members[-1] for members in bins.values() if len(members) >= 3}
    training = [frame for k, frame in enumerate(frames) if k not in holdout]
    obs_counts = np.zeros(19, dtype=int)
    for frame in training:
        obs_counts[np.union1d(*frame.indices)] += 1

    points = _multiview_bundle_adjust(training, initial, obs_counts, stereo)
    x = _unit(points[:2].mean(axis=0) - points[2:4].mean(axis=0))
    up = points[4] - points[12]
    y = _unit(up - (up @ x) * x)
    points = (points - points[4]) @ np.column_stack((x, y, np.cross(x, y)))
    for l_ear, r_ear in ((15, 17), (16, 18)):
        has_l, has_r = obs_counts[l_ear] >= 2, obs_counts[r_ear] >= 2
        if has_l and not has_r:
            points[r_ear] = points[l_ear] * np.array([-1.0, 1.0, 1.0])
        elif has_r and not has_l:
            points[l_ear] = points[r_ear] * np.array([-1.0, 1.0, 1.0])
        elif not has_l and not has_r:
            points[l_ear] = np.nan
            points[r_ear] = np.nan
    points = _fill_missing(points, DEFAULT_SKULL_TEMPLATE)
    _validate_anatomy(points, multiview=True)
    fit_rmse, spread, yaws, report = _multiview_quality(points, frames, holdout, stereo)
    if not np.isfinite(fit_rmse) or fit_rmse > max_fit_rmse_px:
        raise ValueError(f"Multiview fit RMSE {fit_rmse:.2f} px exceeds limit {max_fit_rmse_px:.2f} px")

    side_anchors = bool((obs_counts[[15, 17]] >= 2).all())
    bins_filled = sum(count > 0 for count in bin_counts.values())
    grade = "A" if fit_rmse <= 2.5 and bins_filled >= 3 and side_anchors else "B"
    report.update(bin_counts=bin_counts, training_frames=len(training),
                  holdout_frames=len(holdout), point_observation_counts=obs_counts.tolist(),
                  grade=grade)
    payload = dict(schema_version=1, subject_id=subject_id, method="multiview_2d_ba",
                   frames_used=len(training), calib_sig=calib_sig,
                   created_at=datetime.now(timezone.utc).isoformat(), points_mm=points.tolist(),
                   fit_rmse_px=round(fit_rmse, 4), intra_spread_mm=round(spread, 4),
                   pose_span_deg=round(max(yaws) - min(yaws), 2), bins_filled=bins_filled,
                   max_yaw_deg=round(max(map(abs, yaws)), 2), side_anchors_calibrated=side_anchors,
                   grade=grade, multiview_report=report)
    _write_json(directory / _TEMPLATE_FILE, payload, max_bytes=32768)
    if activate:
        _write_json(root / _ACTIVE_FILE, {"subject_id": subject_id})
    return payload


def load_personal_skull(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported skull profile schema")
    _validate_anatomy(np.asarray(payload["points_mm"], dtype=float),
                      multiview=payload.get("method") == "multiview_2d_ba")
    _subject_dir(path.parent, payload["subject_id"])
    frames = payload.get("frames_used")
    if type(frames) is not int or frames < 1:
        raise ValueError("Invalid skull profile frame count")
    return payload


def select_active_personal_skull(output_root: Path, subject_id: str) -> dict:
    """Activate an existing validated profile."""
    root = Path(output_root) / PROFILE_DIR_NAME
    path = _subject_dir(root, subject_id) / _TEMPLATE_FILE
    try:
        profile = load_personal_skull(path)
    except (TypeError, KeyError, IsADirectoryError, OverflowError) as exc:
        raise ValueError(f"Invalid skull profile for {subject_id}") from exc
    if profile["subject_id"] != subject_id:
        raise ValueError(f"Skull profile subject does not match {subject_id}")
    _write_json(root / _ACTIVE_FILE, {"subject_id": subject_id})
    return profile


def load_active_personal_skull(captures_dir: Path) -> dict | None:
    root = Path(captures_dir) / PROFILE_DIR_NAME
    try:
        active = json.loads((root / _ACTIVE_FILE).read_text(encoding="utf-8"))
        profile = load_personal_skull(_subject_dir(root, active["subject_id"]) / _TEMPLATE_FILE)
        return profile if profile["subject_id"] == active["subject_id"] else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def clear_active_personal_skull(captures_dir: Path) -> None:
    (Path(captures_dir) / PROFILE_DIR_NAME / _ACTIVE_FILE).unlink(missing_ok=True)


def list_personal_skulls(captures_dir: Path) -> list[dict]:
    profiles = []
    for path in sorted((Path(captures_dir) / PROFILE_DIR_NAME).glob(f"*/{_TEMPLATE_FILE}")):
        try:
            profile = load_personal_skull(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if profile["subject_id"] == path.parent.name:
            profiles.append(profile)
    return profiles
