#!/usr/bin/env python3
"""Read-only stability report for DualVision /api/status motion recordings.

Supports both direct status recordings (for example
``outputs/motion_diagnosis/checkset/live355.json``: ``meta`` plus a ``samples``
list of status objects) and browser status downloads
(``format: dualvision-motion-status`` with ``samples[].status``).

The report deliberately uses only raw status measurements: ``points_3d``
sources/coordinates, ``safety``, ``target``, ``head_pose``, ``timing``,
``seq`` and ``timestamp_us``.  It never uses ``cam0_uv`` / ``cam1_uv`` or any
other display-filtered point, and it never infers ground truth from display
points.  This is a diagnostic script only: it does not change, bypass, or
reconfigure any production safety gate or threshold.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

SCHEMA = "motion-stability-report/v1"
RMSE_LIMIT_PX = 4.0
MIN_SKULL_COMMON_POINTS = 4
INVALID_TIMESTAMP_BIT = 0x20
TRIANGULATED_SOURCE = 1
TEMPLATE_FILLED_SOURCE = 2
MISSING_SOURCE = 0
OPTIONAL_TIMING_FIELDS = ("frame_age_ms", "capture_age_ms", "inference_ms")
TIMING_KEYS_KNOWN = (
    "capture_ms",
    "cam0_infer_ms",
    "cam1_infer_ms",
    "nir25_ms",
    "gimbal_ms",
    "loop_total_ms",
)

DEFINITIONS = {
    "position_valid": (
        "P0..P3 (four eye corners) all have points_3d source==1 (TRIANGULATED) "
        "and finite xyz_mm; same as four_eye_corners_valid. Denominator is unique "
        "status samples (duplicate seq removed)."
    ),
    "four_eye_corners_valid": (
        "Alias of position_valid: P0..P3 are all source==1 with finite xyz_mm."
    ),
    "measured_points": (
        "Per frame, count of points_3d entries with source==1 and finite xyz_mm. "
        "source==2 template-filled points and source==0 missing points are not "
        "counted as measured."
    ),
    "rmse_bad": (
        "safety.reproj_valid is not true, finite reproj_rmse_px is missing, or "
        "reproj_rmse_px > 4.0 (the NI25 REPROJ_RMSE_TOO_HIGH threshold; diagnostic "
        "reference only)."
    ),
    "time_error": (
        "safety.cutoff_reasons has bit 0x20 (INVALID_TIMESTAMP) on the same status "
        "sample."
    ),
    "locked": (
        "track_state == 'LOCKED'. Consecutive runs require adjacent unique status "
        "samples with no seq gap and non-decreasing timestamp; a gap breaks a run."
    ),
    "soft_3d": "track_state == 'SOFT_3D'.",
    "frame_gap": (
        "seq difference > 1 between adjacent unique samples; missing_frames is "
        "sum(diff - 1) and max_gap is the largest adjacent seq difference."
    ),
    "optional_timing": (
        "s.timing.frame_age_ms (evaluation minus earliest capture), "
        "s.timing.capture_age_ms (dequeue minus earliest capture), and "
        "s.timing.inference_ms (dequeue to evaluation) are reported only when "
        "present; they are never synthesized."
    ),
    "display_points": (
        "cam0_uv/cam1_uv and other display-filtered fields are ignored; no "
        "ground truth is inferred from display points."
    ),
}


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _num(value: Any) -> float | None:
    return float(value) if _is_number(value) else None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _pct(count: int, total: int) -> float:
    return (100.0 * count / total) if total else 0.0


def _percentile(ordered: list[float], q: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def summarize(values: Iterable[Any]) -> dict[str, Any]:
    """Return count/min/percentiles/max/mean for finite numeric values."""
    ordered = sorted(float(v) for v in values if _is_number(v))
    if not ordered:
        return {
            "count": 0,
            "min": None,
            "p5": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p5": _percentile(ordered, 5),
        "p50": _percentile(ordered, 50),
        "p90": _percentile(ordered, 90),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _rate(count: int, total: int) -> dict[str, Any]:
    return {"count": int(count), "pct": _pct(count, total)}


def _looks_like_status(value: dict[str, Any]) -> bool:
    return any(
        key in value
        for key in ("seq", "timestamp_us", "track_state", "points_3d", "safety")
    )


def _extract_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any]:
    """Flatten useful metadata while preserving nested download fields."""
    metadata: dict[str, Any] = {}
    nested = raw_metadata.get("meta")
    if isinstance(nested, dict):
        metadata.update(nested)
    for key, value in raw_metadata.items():
        if key != "meta":
            metadata[key] = value
    return metadata


def load_status_samples(path: Path | str) -> dict[str, Any]:
    """Load direct status snapshots or nested browser status downloads.

    Duplicate ``seq`` samples (browser polling can repeat a device snapshot)
    are removed, keeping the first occurrence.  Samples without a numeric seq
    are retained in order.
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
        raw_metadata: dict[str, Any] = {}
        format_name = "direct_status"
    elif isinstance(raw, dict):
        if isinstance(raw.get("samples"), list):
            items = raw["samples"]
        elif isinstance(raw.get("frames"), list):
            items = raw["frames"]
        elif isinstance(raw.get("statuses"), list):
            items = raw["statuses"]
        elif _looks_like_status(raw):
            items = [raw]
        else:
            raise ValueError(
                f"{path}: expected a status list or an object with samples/frames/statuses"
            )
        raw_metadata = {
            key: value
            for key, value in raw.items()
            if key not in ("samples", "frames", "statuses")
        }
        wrapped = any(
            isinstance(item, dict) and isinstance(item.get("status"), dict)
            for item in items
        )
        if raw.get("format") == "dualvision-motion-status" or wrapped:
            format_name = "download_nested"
        else:
            format_name = "direct_status"
    else:
        raise ValueError(f"{path}: unsupported JSON root {type(raw).__name__}")

    statuses: list[dict[str, Any]] = []
    seen_seq: set[int] = set()
    duplicates_removed = 0
    skipped_invalid = 0
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("status"), dict):
            status = item["status"]
        elif isinstance(item, dict):
            status = item
        else:
            skipped_invalid += 1
            continue
        seq = _as_int(status.get("seq"))
        if seq is not None:
            if seq in seen_seq:
                duplicates_removed += 1
                continue
            seen_seq.add(seq)
        statuses.append(status)

    return {
        "path": str(path),
        "format": format_name,
        "metadata": _extract_metadata(raw_metadata),
        "raw_count": len(items),
        "statuses": statuses,
        "duplicates_removed": duplicates_removed,
        "skipped_invalid": skipped_invalid,
    }


def _safety(status: dict[str, Any]) -> dict[str, Any]:
    safety = status.get("safety")
    return safety if isinstance(safety, dict) else {}


def _finite_xyz(point: Any) -> tuple[float, float, float] | None:
    if not isinstance(point, dict):
        return None
    xyz = point.get("xyz_mm")
    if not isinstance(xyz, list) or len(xyz) < 3:
        return None
    values = [_num(xyz[0]), _num(xyz[1]), _num(xyz[2])]
    if any(value is None for value in values):
        return None
    return values[0], values[1], values[2]  # type: ignore[return-value]


def _four_eye_corners_valid(status: dict[str, Any]) -> bool:
    points = status.get("points_3d")
    if not isinstance(points, list) or len(points) < 4:
        return False
    for index in range(4):
        point = points[index]
        if not isinstance(point, dict):
            return False
        if _as_int(point.get("source")) != TRIANGULATED_SOURCE:
            return False
        if _finite_xyz(point) is None:
            return False
    return True


def _measured_points(status: dict[str, Any]) -> int | None:
    points = status.get("points_3d")
    if not isinstance(points, list):
        return None
    count = 0
    for point in points:
        if (
            isinstance(point, dict)
            and _as_int(point.get("source")) == TRIANGULATED_SOURCE
            and _finite_xyz(point) is not None
        ):
            count += 1
    return count


def _pose(status: dict[str, Any]) -> tuple[float, float, float] | None:
    head_pose = status.get("head_pose")
    if not isinstance(head_pose, dict) or head_pose.get("valid") is not True:
        return None
    values = [_num(head_pose.get(key)) for key in ("yaw_deg", "pitch_deg", "roll_deg")]
    if any(value is None for value in values):
        return None
    return values[0], values[1], values[2]  # type: ignore[return-value]


def _reproj(status: dict[str, Any]) -> tuple[bool, float | None]:
    safety = _safety(status)
    valid_flag = safety.get("reproj_valid") is True
    rmse = _num(safety.get("reproj_rmse_px"))
    if valid_flag and rmse is not None and rmse >= 0.0:
        return True, rmse
    return False, None


def _source_bucket(value: Any) -> str:
    source = _as_int(value)
    if source == MISSING_SOURCE:
        return "missing"
    if source == TRIANGULATED_SOURCE:
        return "triangulated"
    if source == TEMPLATE_FILLED_SOURCE:
        return "template_filled"
    return "other"


def analyze_loaded(loaded: dict[str, Any]) -> dict[str, Any]:
    statuses = loaded["statuses"]
    total = len(statuses)

    state_counts: Counter[str] = Counter({"LOCKED": 0, "SOFT_3D": 0})
    longest_runs: dict[str, int] = {"LOCKED": 0, "SOFT_3D": 0}
    current_state: str | None = None
    current_run = 0
    longest_locked_or_soft = 0
    current_locked_or_soft = 0
    previous_seq: int | None = None
    previous_ts: float | None = None

    four_valid: list[bool] = []
    reproj_valid_list: list[bool] = []
    rmse_over_list: list[bool] = []
    rmse_bad_list: list[bool] = []
    time_error_list: list[bool] = []
    eye_valid_list: list[bool] = []
    incidence_valid_list: list[bool] = []
    target_valid_list: list[bool] = []
    pose_valid_list: list[bool] = []
    low_support_list: list[bool] = []
    cutoff_list: list[bool] = []
    both_face_list: list[bool] = []

    rmse_values: list[float] = []
    measured_counts: list[int] = []
    skull_counts: list[int] = []
    yaw_values: list[float] = []
    pitch_values: list[float] = []
    roll_values: list[float] = []
    sync_values: list[float] = []
    fps_values: list[float] = []
    timestamp_values: list[float] = []
    timing_values: defaultdict[str, list[float]] = defaultdict(list)
    source_counts: Counter[str] = Counter()
    skull_mismatch_frames = 0
    missing_points_frames = 0
    missing_safety_frames = 0
    missing_timestamp_frames = 0
    missing_seq_frames = 0

    for status in statuses:
        state = status.get("track_state")
        state = state if isinstance(state, str) and state else "UNKNOWN"
        state_counts[state] += 1

        seq = _as_int(status.get("seq"))
        timestamp_us = _num(status.get("timestamp_us"))
        contiguous = True
        if previous_seq is not None and seq is not None and seq != previous_seq + 1:
            contiguous = False
        if previous_ts is not None and timestamp_us is not None and timestamp_us <= previous_ts:
            contiguous = False
        if state == current_state and contiguous:
            current_run += 1
        else:
            current_run = 1
        current_state = state
        longest_runs[state] = max(longest_runs.get(state, 0), current_run)

        if state in ("LOCKED", "SOFT_3D") and (current_locked_or_soft > 0 and contiguous):
            current_locked_or_soft += 1
        elif state in ("LOCKED", "SOFT_3D"):
            current_locked_or_soft = 1
        else:
            current_locked_or_soft = 0
        longest_locked_or_soft = max(longest_locked_or_soft, current_locked_or_soft)

        previous_seq = seq
        previous_ts = timestamp_us

        if seq is None:
            missing_seq_frames += 1
        if timestamp_us is None:
            missing_timestamp_frames += 1
        else:
            timestamp_values.append(timestamp_us)

        safety = _safety(status)
        if not isinstance(status.get("safety"), dict):
            missing_safety_frames += 1
        reasons = _as_int(safety.get("cutoff_reasons"))
        reasons = reasons if reasons is not None else 0
        time_error = bool(reasons & INVALID_TIMESTAMP_BIT)
        cutoff = safety.get("cutoff_laser") is True

        reproj_valid, rmse = _reproj(status)
        rmse_over = bool(reproj_valid and rmse is not None and rmse > RMSE_LIMIT_PX)
        rmse_bad = (not reproj_valid) or rmse_over
        if reproj_valid and rmse is not None:
            rmse_values.append(rmse)

        four = _four_eye_corners_valid(status)
        four_valid.append(four)
        reproj_valid_list.append(reproj_valid)
        rmse_over_list.append(rmse_over)
        rmse_bad_list.append(rmse_bad)
        time_error_list.append(time_error)
        eye_valid = safety.get("eye_spheres_valid") is True
        incidence_valid = safety.get("incidence_valid") is True
        target = status.get("target")
        target_valid = isinstance(target, dict) and target.get("valid") is True
        eye_valid_list.append(eye_valid)
        incidence_valid_list.append(incidence_valid)
        target_valid_list.append(target_valid)

        pose = _pose(status)
        pose_valid = pose is not None
        pose_valid_list.append(pose_valid)
        if pose is not None:
            yaw_values.append(pose[0])
            pitch_values.append(pose[1])
            roll_values.append(pose[2])

        skull = _as_int(safety.get("skull_common_count"))
        if skull is not None:
            skull_counts.append(skull)
        low_support = skull is None or skull < MIN_SKULL_COMMON_POINTS
        low_support_list.append(low_support)
        cutoff_list.append(cutoff)
        both_face_list.append(
            status.get("cam0_face_ok") is True and status.get("cam1_face_ok") is True
        )

        measured = _measured_points(status)
        if measured is None:
            missing_points_frames += 1
        else:
            measured_counts.append(measured)
            if skull is not None and measured != skull:
                skull_mismatch_frames += 1
        points = status.get("points_3d")
        if isinstance(points, list):
            for point in points:
                if isinstance(point, dict):
                    source_counts[_source_bucket(point.get("source"))] += 1
                else:
                    source_counts["other"] += 1

        sync = _num(status.get("sync_delta_ms"))
        if sync is not None:
            sync_values.append(sync)
        fps = _num(status.get("fps"))
        if fps is not None:
            fps_values.append(fps)

        timing = status.get("timing")
        if isinstance(timing, dict):
            for key, value in timing.items():
                if _is_number(value):
                    timing_values[str(key)].append(float(value))

    reproj_invalid_list = [not value for value in reproj_valid_list]

    # Sequence continuity and timestamp continuity.
    gap_events = 0
    missing_frames = 0
    max_gap: int | None = None
    backward_events = 0
    previous: int | None = None
    for status in statuses:
        seq = _as_int(status.get("seq"))
        if seq is None:
            previous = None
            continue
        if previous is not None:
            diff = seq - previous
            if max_gap is None or diff > max_gap:
                max_gap = diff
            if diff > 1:
                gap_events += 1
                missing_frames += diff - 1
            elif diff <= 0:
                backward_events += 1
        previous = seq

    timestamp_deltas_ms: list[float] = []
    non_monotonic_events = 0
    previous_ts_value: float | None = None
    for value in timestamp_values:
        if previous_ts_value is not None:
            delta_ms = (value - previous_ts_value) / 1000.0
            timestamp_deltas_ms.append(delta_ms)
            if delta_ms <= 0.0:
                non_monotonic_events += 1
        previous_ts_value = value

    duration_ms: float | None = None
    if len(timestamp_values) >= 2:
        span = (timestamp_values[-1] - timestamp_values[0]) / 1000.0
        if span >= 0.0:
            duration_ms = span

    state_pct = {state: _pct(count, total) for state, count in sorted(state_counts.items())}
    locked_count = state_counts.get("LOCKED", 0)
    soft_count = state_counts.get("SOFT_3D", 0)

    def count_true(values: list[bool]) -> int:
        return sum(1 for value in values if value)

    def count_and(*lists: list[bool]) -> int:
        return sum(1 for values in zip(*lists) if all(values))

    four_invalid = [not value for value in four_valid]
    rmse_bad_and_time = count_and(rmse_bad_list, time_error_list)
    rmse_bad_and_four = count_and(rmse_bad_list, four_valid)
    time_and_four = count_and(time_error_list, four_valid)
    triple = count_and(rmse_bad_list, time_error_list, four_valid)
    all_clear = sum(
        1 for rmse_bad, time_error, four in zip(rmse_bad_list, time_error_list, four_valid)
        if not rmse_bad and not time_error and four
    )
    any_core = sum(
        1 for rmse_bad, time_error, four in zip(rmse_bad_list, time_error_list, four_valid)
        if rmse_bad or time_error or not four
    )
    combinations: dict[str, int] = {}
    for rmse_bad in (False, True):
        for time_error in (False, True):
            for four in (False, True):
                key = (
                    f"rmse_bad={str(rmse_bad).lower()},"
                    f"time_error={str(time_error).lower()},"
                    f"four_eye_corners_valid={str(four).lower()}"
                )
                combinations[key] = sum(
                    1
                    for r, t, f in zip(rmse_bad_list, time_error_list, four_valid)
                    if r is rmse_bad and t is time_error and f is four
                )

    condition_lists: dict[str, list[bool]] = {
        "rmse_bad": rmse_bad_list,
        "reproj_invalid": reproj_invalid_list,
        "rmse_over_limit": rmse_over_list,
        "time_error": time_error_list,
        "four_eye_corners_valid": four_valid,
        "four_eye_corners_invalid": four_invalid,
        "eye_spheres_invalid": [not value for value in eye_valid_list],
        "incidence_invalid": [not value for value in incidence_valid_list],
        "target_invalid": [not value for value in target_valid_list],
        "low_skull_support": low_support_list,
        "pose_invalid": [not value for value in pose_valid_list],
        "cutoff_laser": cutoff_list,
    }
    condition_counts = {
        name: _rate(count_true(values), total)
        for name, values in condition_lists.items()
    }
    other_names = (
        "reproj_invalid",
        "eye_spheres_invalid",
        "incidence_invalid",
        "target_invalid",
        "low_skull_support",
        "pose_invalid",
        "cutoff_laser",
        "four_eye_corners_invalid",
    )
    other_blockers: dict[str, Any] = {}
    for name in other_names:
        values = condition_lists[name]
        other_blockers[name] = {
            "count": count_true(values),
            "pct": _pct(count_true(values), total),
            "with_rmse_bad": count_and(values, rmse_bad_list),
            "with_time_error": count_and(values, time_error_list),
            "with_four_eye_corners_valid": count_and(values, four_valid),
            "with_rmse_bad_and_time_error": count_and(values, rmse_bad_list, time_error_list),
            "with_rmse_bad_and_time_error_and_four_eye_corners_valid": count_and(
                values, rmse_bad_list, time_error_list, four_valid
            ),
        }

    timing_fields: dict[str, Any] = {}
    for key in sorted(set(TIMING_KEYS_KNOWN) | set(OPTIONAL_TIMING_FIELDS) | set(timing_values)):
        values = timing_values.get(key, [])
        timing_fields[key] = {
            "present": len(values),
            "pct": _pct(len(values), total),
            "quantiles": summarize(values),
        }

    warnings: list[str] = []
    if not statuses:
        warnings.append("no_status_samples")
    if loaded["skipped_invalid"]:
        warnings.append(f"skipped_invalid_samples={loaded['skipped_invalid']}")
    if loaded["duplicates_removed"]:
        warnings.append(f"duplicate_seq_removed={loaded['duplicates_removed']}")
    absent_optional = [key for key in OPTIONAL_TIMING_FIELDS if not timing_values.get(key)]
    if absent_optional:
        warnings.append("optional_timing_absent=" + ",".join(absent_optional))
    if missing_points_frames:
        warnings.append(f"missing_points_3d_frames={missing_points_frames}")
    if missing_safety_frames:
        warnings.append(f"missing_safety_frames={missing_safety_frames}")
    if missing_timestamp_frames:
        warnings.append(f"missing_timestamp_frames={missing_timestamp_frames}")
    if missing_seq_frames:
        warnings.append(f"missing_seq_frames={missing_seq_frames}")
    if non_monotonic_events:
        warnings.append(f"non_monotonic_timestamps={non_monotonic_events}")
    if backward_events:
        warnings.append(f"backward_seq_events={backward_events}")
    if skull_mismatch_frames:
        warnings.append(f"skull_common_count_mismatch_frames={skull_mismatch_frames}")

    validity = {
        "position_valid": _rate(count_true(four_valid), total),
        "four_eye_corners_valid": _rate(count_true(four_valid), total),
        "measured_frames": _rate(sum(1 for count in measured_counts if count > 0), total),
        "reproj_valid": _rate(count_true(reproj_valid_list), total),
        "pose_valid": _rate(count_true(pose_valid_list), total),
        "eye_spheres_valid": _rate(count_true(eye_valid_list), total),
        "incidence_valid": _rate(count_true(incidence_valid_list), total),
        "target_valid": _rate(count_true(target_valid_list), total),
        "both_face_ok": _rate(count_true(both_face_list), total),
        "cutoff_laser": _rate(count_true(cutoff_list), total),
        "locked": _rate(locked_count, total),
        "soft_3d": _rate(soft_count, total),
    }

    return {
        "file": loaded["path"],
        "format": loaded["format"],
        "metadata": loaded["metadata"],
        "sample_count": {
            "raw": loaded["raw_count"],
            "unique": total,
            "duplicates_removed": loaded["duplicates_removed"],
            "skipped_invalid": loaded["skipped_invalid"],
        },
        "duration_ms": duration_ms,
        "states": {
            "counts": dict(sorted(state_counts.items())),
            "pct": state_pct,
            "longest_runs": dict(sorted(longest_runs.items())),
            "locked_frames": locked_count,
            "locked_pct": _pct(locked_count, total),
            "soft_3d_frames": soft_count,
            "soft_3d_pct": _pct(soft_count, total),
            "longest_locked_run": longest_runs.get("LOCKED", 0),
            "longest_soft_3d_run": longest_runs.get("SOFT_3D", 0),
            "longest_locked_or_soft_3d_run": longest_locked_or_soft,
        },
        "validity": validity,
        "rmse": {
            "limit_px": RMSE_LIMIT_PX,
            "valid_count": count_true(reproj_valid_list),
            "invalid_count": total - count_true(reproj_valid_list),
            "over_limit_count": count_true(rmse_over_list),
            "over_limit_pct": _pct(count_true(rmse_over_list), total),
            "blocking_count": count_true(rmse_bad_list),
            "blocking_pct": _pct(count_true(rmse_bad_list), total),
            "quantiles": summarize(rmse_values),
        },
        "same_frame_blockers": {
            "thresholds": {
                "rmse_limit_px": RMSE_LIMIT_PX,
                "min_skull_common_points": MIN_SKULL_COMMON_POINTS,
            },
            "counts": condition_counts,
            "intersections": {
                "rmse_bad_and_time_error": rmse_bad_and_time,
                "rmse_bad_and_four_eye_corners_valid": rmse_bad_and_four,
                "time_error_and_four_eye_corners_valid": time_and_four,
                "rmse_bad_and_time_error_and_four_eye_corners_valid": triple,
                "rmse_bad_or_time_error": sum(
                    1 for r, t in zip(rmse_bad_list, time_error_list) if r or t
                ),
                "rmse_bad_or_time_error_or_four_eye_corners_invalid": any_core,
                "all_three_clear": all_clear,
                "rmse_over_limit_and_time_error": count_and(rmse_over_list, time_error_list),
                "reproj_invalid_and_time_error": count_and(reproj_invalid_list, time_error_list),
                "time_error_and_four_eye_corners_invalid": count_and(time_error_list, four_invalid),
                "rmse_bad_and_four_eye_corners_invalid": count_and(rmse_bad_list, four_invalid),
            },
            "combinations": combinations,
            "other_blockers": other_blockers,
        },
        "frame_continuity": {
            "seq": {
                "available": total - missing_seq_frames,
                "missing": missing_seq_frames,
                "gap_events": gap_events,
                "missing_frames": missing_frames,
                "max_gap": max_gap,
                "backward_events": backward_events,
            },
            "timestamps": {
                "available": total - missing_timestamp_frames,
                "missing": missing_timestamp_frames,
                "non_monotonic_events": non_monotonic_events,
                "delta_ms": summarize(timestamp_deltas_ms),
            },
        },
        "pose": {
            "valid": _rate(count_true(pose_valid_list), total),
            "yaw_deg": summarize(yaw_values),
            "pitch_deg": summarize(pitch_values),
            "roll_deg": summarize(roll_values),
        },
        "measured_points": {
            "source_counts": {
                "missing": source_counts.get("missing", 0),
                "triangulated": source_counts.get("triangulated", 0),
                "template_filled": source_counts.get("template_filled", 0),
                "other": source_counts.get("other", 0),
            },
            "total_points": sum(source_counts.values()),
            "measured_total": sum(measured_counts),
            "measured_frames": _rate(sum(1 for count in measured_counts if count > 0), total),
            "per_frame": summarize(measured_counts),
            "skull_common_count": summarize(skull_counts),
            "four_eye_corners_valid": _rate(count_true(four_valid), total),
            "skull_common_count_mismatch_frames": skull_mismatch_frames,
        },
        "timing": {
            "fields": timing_fields,
            "optional_expected": list(OPTIONAL_TIMING_FIELDS),
        },
        "sync_delta_ms": summarize(sync_values),
        "fps": summarize(fps_values),
        "warnings": warnings,
    }


def analyze_file(path: Path | str) -> dict[str, Any]:
    return analyze_loaded(load_status_samples(path))


def _comparison_metrics(report: dict[str, Any]) -> dict[str, Any]:
    validity = report["validity"]
    states = report["states"]
    rmse = report["rmse"]
    blockers = report["same_frame_blockers"]
    continuity = report["frame_continuity"]
    timing = report["timing"]["fields"]
    return {
        "frames": report["sample_count"]["unique"],
        "position_valid_pct": validity["position_valid"]["pct"],
        "four_eye_corners_valid_pct": validity["four_eye_corners_valid"]["pct"],
        "measured_frames_pct": validity["measured_frames"]["pct"],
        "reproj_valid_pct": validity["reproj_valid"]["pct"],
        "pose_valid_pct": validity["pose_valid"]["pct"],
        "locked_pct": states["locked_pct"],
        "longest_locked_run": states["longest_locked_run"],
        "soft_3d_pct": states["soft_3d_pct"],
        "longest_soft_3d_run": states["longest_soft_3d_run"],
        "rmse_valid_count": rmse["valid_count"],
        "rmse_p50_px": rmse["quantiles"]["p50"],
        "rmse_p95_px": rmse["quantiles"]["p95"],
        "rmse_over_limit_pct": rmse["over_limit_pct"],
        "rmse_blocking_pct": rmse["blocking_pct"],
        "time_error_pct": blockers["counts"]["time_error"]["pct"],
        "rmse_bad_and_time_error": blockers["intersections"]["rmse_bad_and_time_error"],
        "rmse_bad_and_time_error_and_four_eye_corners_valid": blockers["intersections"][
            "rmse_bad_and_time_error_and_four_eye_corners_valid"
        ],
        "all_three_clear": blockers["intersections"]["all_three_clear"],
        "seq_gap_events": continuity["seq"]["gap_events"],
        "missing_frames": continuity["seq"]["missing_frames"],
        "duplicates_removed": report["sample_count"]["duplicates_removed"],
        "optional_timing_present": {
            key: timing[key]["present"] for key in OPTIONAL_TIMING_FIELDS
        },
    }


def _delta_value(baseline: Any, new: Any) -> Any:
    if isinstance(baseline, dict) and isinstance(new, dict):
        return {
            key: _delta_value(baseline.get(key), new.get(key))
            for key in sorted(set(baseline) | set(new))
        }
    if _is_number(baseline) and _is_number(new):
        return float(new) - float(baseline)
    return None


def compare_reports(baseline: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    baseline_metrics = _comparison_metrics(baseline)
    new_metrics = _comparison_metrics(new)
    return {
        "baseline_file": baseline["file"],
        "file": new["file"],
        "baseline": baseline_metrics,
        "new": new_metrics,
        "delta": {
            key: _delta_value(baseline_metrics.get(key), new_metrics.get(key))
            for key in sorted(set(baseline_metrics) | set(new_metrics))
        },
    }


def _fmt_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_rate(rate: dict[str, Any], total: int) -> str:
    return f"{rate['count']}/{total} ({_fmt_number(rate['pct'], 2)}%)"


def format_report(report: dict[str, Any]) -> str:
    total = report["sample_count"]["unique"]
    lines = [f"=== {report['file']} ==="]
    lines.append(
        f"格式={report['format']} 原始样本={report['sample_count']['raw']} "
        f"去重后={total} 重复seq={report['sample_count']['duplicates_removed']} "
        f"无效跳过={report['sample_count']['skipped_invalid']} "
        f"时长={_fmt_number(report['duration_ms'], 1)}ms"
    )
    metadata = report["metadata"]
    interesting = {
        key: metadata[key]
        for key in ("calib_crc32", "sizes", "flip_180", "bayer_phase", "version", "preview_only")
        if key in metadata
    }
    if interesting:
        lines.append("元数据: " + json.dumps(interesting, ensure_ascii=False, sort_keys=True))
    states = report["states"]
    state_text = ", ".join(
        f"{state}={count} ({_fmt_number(states['pct'][state], 2)}%)"
        for state, count in states["counts"].items()
    )
    lines.append(
        f"状态: {state_text}; LOCKED连续最长={states['longest_locked_run']} "
        f"SOFT_3D连续最长={states['longest_soft_3d_run']} "
        f"LOCKED或SOFT_3D连续最长={states['longest_locked_or_soft_3d_run']}"
    )
    validity = report["validity"]
    lines.append(
        "有效率: "
        f"位置(P0-P3)={_fmt_rate(validity['position_valid'], total)}; "
        f"实测帧={_fmt_rate(validity['measured_frames'], total)}; "
        f"重投影有效={_fmt_rate(validity['reproj_valid'], total)}; "
        f"姿态有效={_fmt_rate(validity['pose_valid'], total)}; "
        f"眼安全球={_fmt_rate(validity['eye_spheres_valid'], total)}; "
        f"入射角={_fmt_rate(validity['incidence_valid'], total)}; "
        f"目标={_fmt_rate(validity['target_valid'], total)}; "
        f"断光={_fmt_rate(validity['cutoff_laser'], total)}"
    )
    rmse = report["rmse"]
    q = rmse["quantiles"]
    lines.append(
        f"RMSE(有效n={rmse['valid_count']}, 门限{rmse['limit_px']}px): "
        f"p50={_fmt_number(q['p50'])} p90={_fmt_number(q['p90'])} "
        f"p95={_fmt_number(q['p95'])} p99={_fmt_number(q['p99'])} "
        f"max={_fmt_number(q['max'])}; 超限={rmse['over_limit_count']} "
        f"({_fmt_number(rmse['over_limit_pct'], 2)}%) 无效={rmse['invalid_count']} "
        f"阻塞={rmse['blocking_count']} ({_fmt_number(rmse['blocking_pct'], 2)}%)"
    )
    blockers = report["same_frame_blockers"]
    inter = blockers["intersections"]
    lines.append(
        "同帧阻塞: "
        f"rmse_bad={_fmt_rate(blockers['counts']['rmse_bad'], total)} "
        f"time_error={_fmt_rate(blockers['counts']['time_error'], total)} "
        f"four_eye_corners_valid={_fmt_rate(blockers['counts']['four_eye_corners_valid'], total)}; "
        f"rmse&time={inter['rmse_bad_and_time_error']} "
        f"rmse&four={inter['rmse_bad_and_four_eye_corners_valid']} "
        f"time&four={inter['time_error_and_four_eye_corners_valid']} "
        f"rmse&time&four={inter['rmse_bad_and_time_error_and_four_eye_corners_valid']} "
        f"全清={inter['all_three_clear']} 任一阻塞={inter['rmse_bad_or_time_error_or_four_eye_corners_invalid']}"
    )
    other = blockers["other_blockers"]
    lines.append(
        "其他阻塞: "
        + ", ".join(
            f"{name}={other[name]['count']} "
            f"(rmse&{other[name]['with_rmse_bad']}, time&{other[name]['with_time_error']}, "
            f"four&{other[name]['with_four_eye_corners_valid']})"
            for name in (
                "eye_spheres_invalid",
                "incidence_invalid",
                "target_invalid",
                "low_skull_support",
                "pose_invalid",
                "reproj_invalid",
            )
        )
    )
    continuity = report["frame_continuity"]
    seq = continuity["seq"]
    ts = continuity["timestamps"]
    lines.append(
        f"跳帧/时间: seq缺号事件={seq['gap_events']} 缺失帧={seq['missing_frames']} "
        f"max_gap={seq['max_gap']} 回退={seq['backward_events']} "
        f"时间戳非单调={ts['non_monotonic_events']} "
        f"delta_ms p50={_fmt_number(ts['delta_ms']['p50'])} "
        f"p95={_fmt_number(ts['delta_ms']['p95'])} max={_fmt_number(ts['delta_ms']['max'])}"
    )
    pose = report["pose"]
    lines.append(
        f"姿态(有效={_fmt_rate(pose['valid'], total)}): "
        f"yaw p5/p50/p95={_fmt_number(pose['yaw_deg']['p5'])}/"
        f"{_fmt_number(pose['yaw_deg']['p50'])}/{_fmt_number(pose['yaw_deg']['p95'])} "
        f"pitch={_fmt_number(pose['pitch_deg']['p5'])}/"
        f"{_fmt_number(pose['pitch_deg']['p50'])}/{_fmt_number(pose['pitch_deg']['p95'])} "
        f"roll={_fmt_number(pose['roll_deg']['p5'])}/"
        f"{_fmt_number(pose['roll_deg']['p50'])}/{_fmt_number(pose['roll_deg']['p95'])}"
    )
    points = report["measured_points"]
    lines.append(
        f"实测点: source(missing={points['source_counts']['missing']}, "
        f"triangulated={points['source_counts']['triangulated']}, "
        f"template_filled={points['source_counts']['template_filled']}, "
        f"other={points['source_counts']['other']}); 总实测={points['measured_total']}; "
        f"每帧p50={_fmt_number(points['per_frame']['p50'], 1)} "
        f"p95={_fmt_number(points['per_frame']['p95'], 1)} "
        f"min/max={_fmt_number(points['per_frame']['min'], 1)}/"
        f"{_fmt_number(points['per_frame']['max'], 1)}; "
        f"四眼角有效={_fmt_rate(points['four_eye_corners_valid'], total)}"
    )
    timing = report["timing"]["fields"]
    timing_parts = []
    for key in (
        "capture_ms",
        "cam0_infer_ms",
        "cam1_infer_ms",
        "nir25_ms",
        "loop_total_ms",
        "frame_age_ms",
        "capture_age_ms",
        "inference_ms",
    ):
        field = timing[key]
        timing_parts.append(
            f"{key}:present={field['present']},p50={_fmt_number(field['quantiles']['p50'])},"
            f"p95={_fmt_number(field['quantiles']['p95'])}"
        )
    lines.append("时序: " + "; ".join(timing_parts))
    if report["warnings"]:
        lines.append("提示: " + "; ".join(report["warnings"]))
    return "\n".join(lines)


def format_comparison(comparison: dict[str, Any]) -> str:
    delta = comparison["delta"]
    lines = [
        f"--- 对照: {comparison['file']} vs {comparison['baseline_file']} ---"
    ]
    for key in (
        "position_valid_pct",
        "measured_frames_pct",
        "reproj_valid_pct",
        "pose_valid_pct",
        "locked_pct",
        "longest_locked_run",
        "soft_3d_pct",
        "longest_soft_3d_run",
        "rmse_valid_count",
        "rmse_p50_px",
        "rmse_p95_px",
        "rmse_over_limit_pct",
        "time_error_pct",
        "rmse_bad_and_time_error",
        "rmse_bad_and_time_error_and_four_eye_corners_valid",
        "all_three_clear",
        "seq_gap_events",
        "missing_frames",
        "duplicates_removed",
    ):
        base = comparison["baseline"].get(key)
        new = comparison["new"].get(key)
        change = delta.get(key)
        lines.append(
            f"{key}: {_fmt_number(base)} -> {_fmt_number(new)} "
            f"(delta {_fmt_number(change)})"
        )
    optional = comparison["new"].get("optional_timing_present", {})
    if optional:
        lines.append(
            "optional_timing_present(new): "
            + ", ".join(f"{key}={value}" for key, value in optional.items())
        )
    return "\n".join(lines)


def build_envelope(files: list[Path], baseline_path: Path | None = None) -> dict[str, Any]:
    reports = [analyze_file(path) for path in files]
    envelope: dict[str, Any] = {
        "schema": SCHEMA,
        "definitions": DEFINITIONS,
        "reports": reports,
    }
    comparisons: list[dict[str, Any]] = []
    if baseline_path is not None:
        baseline = analyze_file(baseline_path)
        envelope["baseline"] = baseline
        comparisons = [compare_reports(baseline, report) for report in reports]
    elif len(reports) > 1:
        baseline = reports[0]
        envelope["baseline"] = baseline
        comparisons = [compare_reports(baseline, report) for report in reports[1:]]
    if comparisons:
        envelope["comparisons"] = comparisons
    return envelope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only motion status stability report; supports direct status "
            "JSON and dualvision-motion-status downloads."
        )
    )
    parser.add_argument("files", nargs="+", type=Path, help="status JSON file(s)")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="optional baseline JSON; if omitted and multiple files are given, first file is baseline",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON report envelope")
    args = parser.parse_args(argv)
    try:
        envelope = build_envelope(args.files, args.baseline)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(envelope, ensure_ascii=False, indent=2))
        return 0
    printed: set[str] = set()
    if "baseline" in envelope:
        baseline = envelope["baseline"]
        print(format_report(baseline))
        printed.add(baseline["file"])
    for report in envelope["reports"]:
        if report["file"] not in printed:
            print(format_report(report))
            printed.add(report["file"])
    for comparison in envelope.get("comparisons", []):
        print(format_comparison(comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
