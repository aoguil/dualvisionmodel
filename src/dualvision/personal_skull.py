"""Canonical millimetre-scale skull enrollment and local profile storage."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

PROFILE_DIR_NAME = "profiles"
_TEMPLATE_FILE = "skull_template.json"
_ACTIVE_FILE = "active.json"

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


def _validate_anatomy(points):
    if not (
        points.shape == (19, 3) and np.isfinite(points).all()
        and 50 <= np.linalg.norm(points[1] - points[3]) <= 125
        and 65 <= np.linalg.norm(points[6] - points[12]) <= 140
    ):
        raise ValueError("Skull points fall outside the enrollment anatomy bounds")


def _subject_dir(root, subject_id):
    if not isinstance(subject_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}", subject_id):
        raise ValueError("Invalid skull subject identifier")
    return root / subject_id


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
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
    payload = dict(schema_version=1, subject_id=subject_id, frames_used=len(kept),
                   calib_sig=calib_sig, created_at=datetime.now(timezone.utc).isoformat(),
                   points_mm=points.tolist(), intra_spread_mm=float(np.nanmedian(
                       np.linalg.norm(kept[:, :15] - points[:15], axis=2))))
    _write_json(directory / _TEMPLATE_FILE, payload)
    _write_json(root / _ACTIVE_FILE, {"subject_id": subject_id})
    return payload


def load_personal_skull(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported skull profile schema")
    _validate_anatomy(np.asarray(payload["points_mm"], dtype=float))
    _subject_dir(path.parent, payload["subject_id"])
    frames = payload.get("frames_used")
    if type(frames) is not int or frames < 1:
        raise ValueError("Invalid skull profile frame count")
    return payload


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
