"""Compare three head shapes on the same independent visual observations."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares

from .calibration import decode_calibration_bin
from .personal_skull import (
    DEFAULT_SKULL_TEMPLATE,
    POSE_BINS,
    StereoSkullObservation,
    _multiview_angles,
    _multiview_pose,
    _stereo_pixel_residual,
    _write_json,
    classify_pose_bin,
    enroll_personal_skull_multiview_ba,
    load_personal_skull,
)

_SOURCE = "rknn_facemesh_v2_fp16"
_FACE_POINTS = 15
_SKULL_POINTS = 19
_MIN_POINT_WEIGHT = 0.35


def _read_log_detailed(path: Path, signature: str, sizes: list[list[int]]):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) < 3 or not all(isinstance(item, dict) for item in records):
        raise ValueError(f"{path.name} must contain a header, frames, and a recording footer")
    header, footer = records[0], records[-1]
    if (header.get("version") != 1 or header.get("source") != _SOURCE
            or header.get("calib_crc32") != signature or header.get("sizes") != sizes):
        raise ValueError(f"{path.name} does not match the V2 FP16 recorder or selected DVSC")
    flips = header.get("flip_180")
    if not isinstance(flips, list) or len(flips) != 2 or any(flip not in (0, 1) for flip in flips):
        raise ValueError(f"{path.name} is missing its camera orientation metadata")
    header_stream_gen = header.get("stream_gen", 0)
    if type(header_stream_gen) is not int or header_stream_gen < 0:
        raise ValueError(f"{path.name} has an invalid stream_gen header")
    if footer != {"recorded_pairs": len(records) - 2}:
        raise ValueError(f"{path.name} was not closed with the expected frame count")

    observations = []
    capture_ids = set()
    cam_ids = (set(), set())
    skews_ms = []
    previous_pair = 0
    raw_pairs = records[1:-1]
    for record in raw_pairs:
        pair = record.get("pair_seq")
        views = record.get("views")
        if type(pair) is not int or pair <= previous_pair or not isinstance(views, list) or len(views) != 2:
            raise ValueError(f"{path.name} has an invalid stereo pair record")
        previous_pair = pair
        pixels, weights, valid, timestamps, sensor_ids, stream_gens = [], [], [], [], [], []
        for cam_idx, (view, (width, height)) in enumerate(zip(views, sizes)):
            if not isinstance(view, dict):
                raise ValueError(f"{path.name} has an invalid camera record")
            timestamp = view.get("timestamp_us")
            sensor_id = view.get("seq")
            sgen = view.get("stream_gen", header_stream_gen)
            points = view.get("points")
            if (type(timestamp) is not int or timestamp <= 0 or type(sensor_id) is not int
                    or sensor_id < 0 or type(sgen) is not int or sgen < 0
                    or not isinstance(points, list) or len(points) != _FACE_POINTS):
                raise ValueError(f"{path.name} has an invalid camera frame header")
            cam_key = (sgen, sensor_id, timestamp)
            if cam_key in cam_ids[cam_idx]:
                raise ValueError(f"{path.name} repeats a camera frame on cam{cam_idx}")
            cam_ids[cam_idx].add(cam_key)
            values = np.asarray([[np.nan, np.nan, 0., 0.] if point is None else point
                                 for point in points], dtype=np.float64)
            if values.shape != (_FACE_POINTS, 4) or not np.isfinite(values[:, 2:]).all():
                raise ValueError(f"{path.name} has invalid per-point confidence data")
            if ((values[:, 2:] < 0) | (values[:, 2:] > 1)).any():
                raise ValueError(f"{path.name} has confidence outside [0, 1]")
            uv = np.full((_SKULL_POINTS, 2), np.nan)
            weight = np.zeros(_SKULL_POINTS)
            uv[:_FACE_POINTS] = values[:, :2]
            weight[:_FACE_POINTS] = values[:, 2] * values[:, 3]
            mask = np.isfinite(uv).all(axis=1) & (weight >= _MIN_POINT_WEIGHT)
            mask &= ((uv >= 0.) & (uv < [width, height])).all(axis=1)
            pixels.append(uv)
            weights.append(weight)
            valid.append(mask)
            timestamps.append(timestamp)
            sensor_ids.append(sensor_id)
            stream_gens.append(sgen)
        identity = (*timestamps, *sensor_ids, *stream_gens)
        if identity in capture_ids:
            raise ValueError(f"{path.name} repeats a camera pair")
        capture_ids.add(identity)
        skews_ms.append(abs(timestamps[0] - timestamps[1]) / 1000.)
        observations.append(StereoSkullObservation(
            pair, min(timestamps) / 1e6, *pixels, valid[0] & valid[1], *weights,
            np.full((_SKULL_POINTS, 3), np.nan), np.zeros(_SKULL_POINTS, dtype=bool),
            vis0_mask=valid[0], vis1_mask=valid[1],
        ))
    return observations, capture_ids, cam_ids, flips, skews_ms, header, raw_pairs


def _read_log(path: Path, signature: str, sizes: list[list[int]]):
    observations, capture_ids, _, flips, skews_ms, _, _ = _read_log_detailed(path, signature, sizes)
    return observations, capture_ids, flips, skews_ms


def _classify_enrollment_bins(observations, stereo):
    by_pose = {name: [] for name in POSE_BINS}
    usable_pairs = 0
    for obs in observations:
        indices = tuple(np.flatnonzero(mask) for mask in (obs.vis0_mask, obs.vis1_mask))
        if np.count_nonzero(obs.valid_mask) < 6:
            continue
        pose = _multiview_pose(DEFAULT_SKULL_TEMPLATE, (obs.obs0_px, obs.obs1_px), indices, *stereo)
        if pose is None:
            continue
        usable_pairs += 1
        name = classify_pose_bin(*_multiview_angles(pose[:3]))
        if name is not None:
            by_pose[name].append(obs)
    counts = {name: len(frames) for name, frames in by_pose.items()}
    return by_pose, counts, usable_pairs


def _select_enrollment_frames(observations, stereo):
    by_pose, counts, _ = _classify_enrollment_bins(observations, stereo)
    missing = [name for name, count in counts.items() if count < 2]
    if missing:
        raise ValueError(f"Need at least two usable enrollment pairs in each pose. Missing coverage: {', '.join(missing)}")
    # Bound the fit cost and avoid letting a long frontal pause dominate the shape.
    selected = [frames[i] for frames in by_pose.values()
                for i in np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)]
    return sorted(selected, key=lambda obs: obs.seq), counts


def inspect_enrollment_logs(log_paths: list[Path], calibration_path: Path) -> dict:
    """Inspect one or more sealed enrollment JSONL clips using the exact trial coverage rules."""
    raw = calibration_path.read_bytes()
    calib = decode_calibration_bin(raw)
    signature = f"{int.from_bytes(raw[24:28], 'little'):08x}"
    sizes = [list(cam.resolution) for cam in (calib.cam0, calib.cam1)]
    cameras = tuple((cam.K, cam.dist_coeffs) for cam in (calib.cam0, calib.cam1))
    stereo = cameras, calib.R, calib.T_mm.reshape(3)

    all_obs = []
    seen_cams = (set(), set())
    common_flips = None
    total_pairs = 0
    for path in log_paths:
        obs, _, cam_ids, flips, _, _, _ = _read_log_detailed(path, signature, sizes)
        if common_flips is None:
            common_flips = flips
        elif flips != common_flips:
            raise ValueError(f"{path.name} uses different camera orientation than earlier enrollment clips")
        if (seen_cams[0] & cam_ids[0]) or (seen_cams[1] & cam_ids[1]):
            raise ValueError(f"{path.name} shares camera frames with an earlier enrollment clip")
        seen_cams[0].update(cam_ids[0])
        seen_cams[1].update(cam_ids[1])
        all_obs.extend(obs)
        total_pairs += len(obs)

    _, counts, usable_pairs = _classify_enrollment_bins(all_obs, stereo)
    missing = [name for name, count in counts.items() if count < 2]
    return {
        "calib_crc32": signature,
        "sizes": sizes,
        "flip_180": common_flips,
        "clip_count": len(log_paths),
        "total_pairs": total_pairs,
        "usable_pairs": usable_pairs,
        "counts_by_pose": counts,
        "missing_poses": missing,
        "ready": len(missing) == 0 and total_pairs > 0,
    }


def merge_enrollment_logs(log_paths: list[Path], calibration_path: Path, output_path: Path) -> dict:
    """Validate and merge one or more sealed enrollment clips into one sealed JSONL without frame reuse."""
    if not log_paths:
        raise ValueError("At least one enrollment recording clip is required")
    raw = calibration_path.read_bytes()
    calib = decode_calibration_bin(raw)
    signature = f"{int.from_bytes(raw[24:28], 'little'):08x}"
    sizes = [list(cam.resolution) for cam in (calib.cam0, calib.cam1)]

    seen_cams = (set(), set())
    common_flips = None
    merged_records = []
    next_pair_seq = 1
    for path in log_paths:
        _, _, cam_ids, flips, _, header, raw_pairs = _read_log_detailed(path, signature, sizes)
        if common_flips is None:
            common_flips = flips
        elif flips != common_flips:
            raise ValueError(f"{path.name} uses different camera orientation than earlier enrollment clips")
        if (seen_cams[0] & cam_ids[0]) or (seen_cams[1] & cam_ids[1]):
            raise ValueError(f"{path.name} shares camera frames with an earlier enrollment clip")
        seen_cams[0].update(cam_ids[0])
        seen_cams[1].update(cam_ids[1])
        header_gen = header.get("stream_gen", 0)
        for rec in raw_pairs:
            views_copy = []
            for v in rec["views"]:
                vc = dict(v)
                if "stream_gen" not in vc and header_gen:
                    vc["stream_gen"] = header_gen
                views_copy.append(vc)
            merged_records.append({"pair_seq": next_pair_seq, "views": views_copy})
            next_pair_seq += 1

    merged_header = {
        "version": 1,
        "source": _SOURCE,
        "calib_crc32": signature,
        "sizes": sizes,
        "flip_180": common_flips,
    }
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    lines = [json.dumps(merged_header)]
    lines.extend(json.dumps(r) for r in merged_records)
    lines.append(json.dumps({"recorded_pairs": len(merged_records)}))
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output_path)
    return inspect_enrollment_logs([output_path], calibration_path)


def inspect_holdout_log(holdout_log: Path, calibration_path: Path,
                        enrollment_logs: list[Path] | None = None,
                        stationary_pairs=None) -> dict:
    """Validate a sealed holdout JSONL log and check strict zero-overlap with enrollment logs."""
    raw = calibration_path.read_bytes()
    calib = decode_calibration_bin(raw)
    signature = f"{int.from_bytes(raw[24:28], 'little'):08x}"
    sizes = [list(cam.resolution) for cam in (calib.cam0, calib.cam1)]
    holdout, _, holdout_cam_ids, holdout_flips, skews, _, _ = _read_log_detailed(holdout_log, signature, sizes)
    if enrollment_logs:
        for epath in enrollment_logs:
            _, _, enroll_cam_ids, enroll_flips, _, _, _ = _read_log_detailed(epath, signature, sizes)
            if (enroll_cam_ids[0] & holdout_cam_ids[0]) or (enroll_cam_ids[1] & holdout_cam_ids[1]):
                raise ValueError("Enrollment and holdout recordings share camera frames")
            if enroll_flips != holdout_flips:
                raise ValueError("Enrollment and holdout recordings use different camera orientations")
    first_seq = holdout[0].seq
    last_seq = holdout[-1].seq
    stationary_valid = False
    stationary_pair_count = 0
    if stationary_pairs is not None:
        first, last = stationary_pairs
        if first_seq <= first < last <= last_seq:
            stationary_valid = True
            stationary_pair_count = sum(first <= obs.seq <= last for obs in holdout)
    return {
        "calib_crc32": signature,
        "sizes": sizes,
        "flip_180": holdout_flips,
        "holdout_pairs": len(holdout),
        "first_pair_seq": first_seq,
        "last_pair_seq": last_seq,
        "timestamp_skew_ms": _percentiles(skews),
        "stationary_pair_range": list(stationary_pairs) if stationary_pairs is not None else None,
        "stationary_valid": stationary_valid,
        "stationary_pair_count": stationary_pair_count,
    }


def _fit_pose(points, obs, stereo):
    idx = np.flatnonzero(obs.valid_mask)
    if len(idx) < 6:
        return None
    pixels = (obs.obs0_px, obs.obs1_px)
    indices = (idx, idx)
    initial = _multiview_pose(points, pixels, indices, *stereo)
    if initial is None:
        return None
    fit = least_squares(lambda pose: _stereo_pixel_residual(points, pose, pixels, indices, *stereo),
                        initial, method="lm", max_nfev=50)
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.fun).all():
        return None
    camera0 = points[idx] @ cv2.Rodrigues(fit.x[:3])[0].T + fit.x[3:]
    camera1 = camera0 @ stereo[1].T + stereo[2]
    if (camera0[:, 2] <= 1.).any() or (camera1[:, 2] <= 1.).any():
        return None
    rmse = float(np.sqrt(np.mean(np.sum(fit.fun.reshape(-1, 2) ** 2, axis=1))))
    return fit.x, rmse


def _percentiles(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))} if values else None


def _stationary_metrics(frames, poses, stationary_pairs):
    if stationary_pairs is None:
        return None
    first, last = stationary_pairs
    translation_steps, rotation_steps = [], []
    for prev_obs, obs, prev_pose, pose in zip(frames, frames[1:], poses, poses[1:]):
        if not first <= prev_obs.seq < obs.seq <= last or obs.seq != prev_obs.seq + 1:
            continue
        if prev_pose is None or pose is None:
            continue
        prev, _ = prev_pose
        curr, _ = pose
        rotation = cv2.Rodrigues(curr[:3])[0] @ cv2.Rodrigues(prev[:3])[0].T
        rotation_steps.append(float(np.degrees(np.linalg.norm(cv2.Rodrigues(rotation)[0]))))
        translation_steps.append(float(np.linalg.norm(curr[3:] - prev[3:])))
    return {"step_count": len(rotation_steps), "rotation_step_deg": _percentiles(rotation_steps),
            "translation_step_mm": _percentiles(translation_steps)}


def run_head_profile_trial(*, enrollment_log: Path, holdout_log: Path, calibration_path: Path,
                           old_template: Path | None = None, output_dir: Path, stationary_pairs=None) -> dict:
    """Fit a trial template and compare it without activating any profile."""
    if output_dir.exists():
        raise FileExistsError(f"Trial output already exists: {output_dir}")
    raw = calibration_path.read_bytes()
    calib = decode_calibration_bin(raw)
    signature = f"{int.from_bytes(raw[24:28], 'little'):08x}"
    sizes = [list(cam.resolution) for cam in (calib.cam0, calib.cam1)]
    enrollment, enroll_ids, enroll_cam_ids, enroll_flips, _, _, _ = _read_log_detailed(enrollment_log, signature, sizes)
    holdout, holdout_ids, holdout_cam_ids, holdout_flips, skews, _, _ = _read_log_detailed(holdout_log, signature, sizes)
    if (enroll_ids & holdout_ids) or (enroll_cam_ids[0] & holdout_cam_ids[0]) or (enroll_cam_ids[1] & holdout_cam_ids[1]):
        raise ValueError("Enrollment and holdout recordings share camera frames")
    if enroll_flips != holdout_flips:
        raise ValueError("Enrollment and holdout recordings use different camera orientations")
    if stationary_pairs is not None:
        first, last = stationary_pairs
        if not holdout[0].seq <= first < last <= holdout[-1].seq:
            raise ValueError("The stationary pair range must span at least two holdout pairs")

    old = load_personal_skull(old_template) if old_template is not None else None
    cameras = tuple((cam.K, cam.dist_coeffs) for cam in (calib.cam0, calib.cam1))
    stereo = cameras, calib.R, calib.T_mm.reshape(3)
    training, counts = _select_enrollment_frames(enrollment, stereo)
    with TemporaryDirectory(prefix="dv-head-trial-") as staging:
        candidate = enroll_personal_skull_multiview_ba(
            training, calib, subject_id="candidate", output_root=Path(staging),
            calib_sig=signature, activate=False,
        )

    templates = {"generic": DEFAULT_SKULL_TEMPLATE}
    if old is not None:
        templates["existing"] = np.asarray(old["points_mm"])
    templates["candidate"] = np.asarray(candidate["points_mm"])
    fits = {name: [_fit_pose(points, obs, stereo) for obs in holdout] for name, points in templates.items()}
    paired_indices = [i for i in range(len(holdout)) if all(fit[i] is not None for fit in fits.values())]
    if not paired_indices:
        raise ValueError("No holdout frames could be fit by all templates")
    paired_indices_set = set(paired_indices)
    holdout_bins = [classify_pose_bin(*_multiview_angles(fit[0][:3])) if fit is not None else None
                    for fit in fits["generic"]]
    counts_by_pose = {pose: sum(holdout_bins[i] == pose for i in paired_indices) for pose in POSE_BINS}
    results = {}
    for name, fit in fits.items():
        fitted_count = sum(item is not None for item in fit)
        results[name] = {
            "fitted_pairs": fitted_count,
            "unavailable_pair_rate": 1. - fitted_count / len(holdout),
            "paired_rmse_px": _percentiles([fit[i][1] for i in paired_indices]),
            "paired_rmse_px_by_pose": {pose: _percentiles([fit[i][1] for i in paired_indices
                                                           if holdout_bins[i] == pose]) for pose in POSE_BINS},
            "stationary_steps": _stationary_metrics(holdout, [item if i in paired_indices_set else None
                                                              for i, item in enumerate(fit)], stationary_pairs),
        }
    report = {
        "source": _SOURCE,
        "calib_crc32": signature,
        "existing_template_present": old is not None,
        "existing_template_calib_crc_matches": (old.get("calib_sig") == signature) if old is not None else None,
        "enrollment_pairs_by_pose": counts,
        "selected_enrollment_pairs": len(training),
        "candidate_observed_points": candidate["multiview_report"]["point_observation_counts"],
        "holdout_pairs": len(holdout),
        "holdout_normalized_timestamp_skew_ms": _percentiles(skews),
        "paired_holdout_pairs": len(paired_indices),
        "paired_holdout_pairs_by_pose": counts_by_pose,
        "stationary_pair_range": list(stationary_pairs) if stationary_pairs is not None else None,
        "templates": results,
    }
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_json(output_dir / "candidate.json", candidate)
    _write_json(output_dir / "head_profile_trial.json", report)
    return report
