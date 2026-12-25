"""Replay DVL3 pairs offline. Counts first failures, not live latency or 3D accuracy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from check_stereo_rate import HEADER, _headers
from dualvision.nir25_live import Nir25LiveTracker


def pairs(path):
    # Validate shape, skew and payload lengths before decoding.
    count = 0
    for magic, *_ in _headers(path):
        if magic != "DVL3":
            raise ValueError("expected DVL3 I420 recording")
        count += 1
    if not count:
        raise ValueError("empty recording")
    with path.open("rb") as stream:
        for _ in range(count):
            _, w, h, x, y, _, seq, a, b, *native = HEADER.unpack(stream.read(HEADER.size))
            images = []
            for width, height in ((w, h), (x, y)):
                data = stream.read(width * height * 3 // 2)
                yuv = np.frombuffer(data, np.uint8).reshape(height * 3 // 2, width)
                images.append(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420))
            yield seq, (a, b), (native[:2], native[2:]), images


def replay(path, tracker):
    failures, sources, states = Counter(), Counter(), Counter()
    detections = dict(cam0=0, cam1=0, both=0)
    times = {"all": [], "both_detected": []}
    lips = {f"P{i}": dict(triangulated=0, paired=0, compensated=0) for i in range(9, 12)}
    streak = longest = 0
    longest_local = stable_local = 0
    local_counts = [0] * 15
    for seq, timestamps, sizes, images in pairs(path):
        start = time.monotonic()
        state = tracker.track(*images, seq=seq, timestamps_us=timestamps, native_sizes=sizes,
                              received_at=start, fps=30)
        elapsed_ms = (time.monotonic() - start) * 1000
        times["all"].append(elapsed_ms)
        diag = state["diag"]
        longest_local = max(longest_local, diag["local_frames"])
        stable_local += int(diag["local_stable"])
        for index in diag["local_ids"]:
            local_counts[index] += 1
        for j, counts in enumerate(lips.values()):
            for key, field in (("triangulated", "lip_triangulated"), ("paired", "lip_paired"),
                               ("compensated", "lip_shift_mm")):
                if field in diag:
                    counts[key] += int(bool(diag[field][j]))
        seen0, seen1 = diag["face_detected"]
        if seen0 and seen1:
            times["both_detected"].append(elapsed_ms)
        detections["cam0"] += int(seen0)
        detections["cam1"] += int(seen1)
        detections["both"] += int(seen0 and seen1)
        states[state["tracking_state"]] += 1
        sources.update(source or "NOT_EVALUATED" for source in diag["eye_sources"])
        streak = streak + 1 if diag["clean"] else 0
        longest = max(longest, streak)
        if not diag["clean"]:
            failures[diag["failure"] or "unknown"] += 1
    processing_ms = {
        group: dict(zip(("p50", "p95"), np.percentile(samples, [50, 95]).round(2).tolist()))
        if samples else None for group, samples in times.items()
    }
    return dict(recording=path.name, pairs=sum(states.values()), states=states,
                processing_ms=processing_ms,
                face_detections=detections, first_failure=failures, eye_sources=sources,
                lips=lips, longest_clean_run=longest, longest_local_run=longest_local,
                local_stable_frames=stable_local, local_matches=local_counts,
                calibration=tracker.calib_sig, personal=bool(tracker.personal_profile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("captures/stereo.json"))
    parser.add_argument("--template", type=Path)
    parser.add_argument("--executable", type=Path)
    args = parser.parse_args()
    for recording in args.recordings:
        tracker = Nir25LiveTracker(args.calibration, executable=args.executable,
                                   template_path=args.template, anchor_px_cap=15.)
        try:
            if tracker.calibration_mode != "measured":
                parser.error("a measured stereo calibration is required")
            if args.template and not tracker.personal_profile:
                parser.error("could not load the requested personal template")
            print(json.dumps(replay(recording, tracker)))
        finally:
            tracker.close()
