#!/usr/bin/env python3
"""Audit saved DVL3 (I420) or DVL4 (Y8) files. Never opens a camera.

PASS covers the recorded sample at device timestamps only. A burst can be
buffered before transfer. Host receive, rendering and inference rates require
their own clocks. Without LIVE_STATS, stage-specific losses are unknown.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import struct
import sys

HEADER = struct.Struct("<4s6I2Q4I")
RATE = 30
STATS_KEYS = ("dq0 dq1 bad0 bad1 gap0 gap1 sync_drop0 sync_drop1 paired "
              "throttled produced written span0_us span1_us capture_us status").split()


def _headers(path):
    """Skip payloads without decoding pixels, including for multi-GB files."""
    with Path(path).open("rb") as f:
        end = f.seek(0, 2)
        f.seek(0)
        layout = None
        while f.tell() < end:
            offset = f.tell()
            data = f.read(HEADER.size)
            if len(data) != HEADER.size:
                raise ValueError(f"partial header at byte {offset}")
            tag, w, h, x, y, skew, seq, t, u, *native = HEADER.unpack(data)
            if tag not in (b"DVL3", b"DVL4"):
                raise ValueError(f"invalid stream magic at byte {offset}")
            if any(not 0 < a <= b <= 8192 or (a | b) & 1
                   for a, b in zip((w,h,x,y), native)):
                raise ValueError(f"invalid dimensions at byte {offset}")
            current = (tag,w,h,x,y,*native)
            if layout is not None and current != layout:
                raise ValueError(f"format changed at byte {offset}")
            layout = current
            if abs(t-u) != skew:
                raise ValueError(f"skew does not match timestamps at byte {offset}")
            pixels = w*h + x*y
            if f.seek(pixels * 3 // 2 if tag == b"DVL3" else pixels, 1) > end:
                raise ValueError(f"partial payload at byte {offset}")
            yield tag.decode(), seq, t, u, skew


def _stats(path):
    rows = [line.split()[1:] for line in Path(path).read_text(errors="replace").splitlines()
            if line.startswith("LIVE_STATS ")]
    if len(rows) != 1:
        raise ValueError("expected one LIVE_STATS line from the same burst")
    fields = dict(field.split("=",1) for field in rows[0])
    if any(k not in fields for k in STATS_KEYS):
        raise ValueError("incomplete LIVE_STATS")
    stats = {k: int(fields[k]) for k in STATS_KEYS}
    if any(v < 0 for k,v in stats.items() if k != "status"):
        raise ValueError("negative LIVE_STATS counter")
    return stats


def _fps(intervals, span_us):
    return intervals * 1e6 / span_us if intervals and span_us > 0 else None


def check_stream(path, *, stats=None, min_seconds=60.0, min_pairs=None,
                 min_fps=29.97, max_skew_ms=20.0):
    """Check a fixed-size 30 Hz sample. min_pairs overrides min_seconds."""
    if not (math.isfinite(min_seconds) and min_seconds > 0 and
            0 < min_fps <= RATE and math.isfinite(max_skew_ms) and max_skew_ms >= 0):
        raise ValueError("invalid rate, duration or skew threshold")
    required = max(2, math.ceil(min_seconds*RATE)) if min_pairs is None else min_pairs
    if not isinstance(required, int) or required < 2:
        raise ValueError("min_pairs must be at least two")
    reasons = []
    skews = []
    gaps = seq_errors = max_gap = 0
    max_intervals = [0,0]
    reused = [0,0]
    first = last = prev = None
    for magic, seq, t, u, skew in _headers(path):
        if first is None:
            first = (t,u)
        else:
            # V4L2 sequence is uint32. A reset/replay isn't a 4G-frame loss.
            step = (seq-prev) & 0xffffffff
            if not 0 < step < 2**31:
                seq_errors += 1
            else:
                gaps += step-1
                max_gap = max(max_gap, step-1)
            for i, stamp in enumerate((t,u)):
                delta = stamp-last[i]
                reused[i] += int(delta <= 0)
                max_intervals[i] = max(max_intervals[i], delta)
        skews.append(skew)
        prev, last = seq, (t,u)
    n = len(skews)
    if not n:
        raise ValueError("empty stream")
    spans = [b-a for a,b in zip(first,last)]
    rates = [_fps(n-1,s) for s in spans]
    if n < required:
        reasons.append("insufficient_pairs")
    if gaps:
        reasons.append("cam0_sequence_gaps")
    if seq_errors:
        reasons.append("cam0_sequence_repeat_or_reset")
    for i in range(2):
        if reused[i]:
            reasons.append(f"cam{i}_nonmonotonic_timestamp")
        if rates[i] is None or not min_fps <= rates[i] <= 30.03:
            reasons.append(f"cam{i}_output_rate")
        if max_intervals[i] > 50_000:
            reasons.append(f"cam{i}_long_interval")
    if max(skews) > max_skew_ms*1000:
        reasons.append("stereo_skew")
    stages = None
    if stats is not None:
        stages = s = _stats(stats)
        if s["status"]:
            reasons.append("streamer_status")
        for key in ("bad0","bad1","gap0","gap1","sync_drop0","sync_drop1","throttled"):
            if s[key]:
                reasons.append(key)
        if s["paired"]-s["throttled"] != s["produced"]:
            reasons.append("pair_to_production_mismatch")
        if s["produced"] != s["written"]:
            reasons.append("write_loss")
        if s["written"] != n:
            reasons.append("record_count_mismatch")
        for i in range(2):
            accounted = s["paired"] + s[f"bad{i}"] + s[f"sync_drop{i}"]
            if s[f"dq{i}"] != accounted or s[f"span{i}_us"] != spans[i]:
                reasons.append(f"cam{i}_counter_mismatch")
        if not s["capture_us"]:
            reasons.append("missing_capture_time")
        else:
            s["capture_loop_pairs_per_s"] = s["produced"]*1e6/s["capture_us"]
    skews.sort()
    return dict(passed=not reasons, reasons=reasons, protocol=magic, pairs=n,
                required_pairs=required, duration_s=spans[0]/1e6, pair_fps=rates[0],
                cam1_fps=rates[1], source_fps_estimate=None if seq_errors else _fps(n-1+gaps,spans[0]),
                missing_sequences=gaps, largest_missing_run=max_gap,
                sequence_errors=seq_errors, nonmonotonic_timestamps=reused,
                max_interval_ms=max(max_intervals)/1000, skew_median_ms=statistics.median(skews)/1000,
                skew_p95_ms=skews[math.ceil(.95*n)-1]/1000, max_skew_ms=max(skews)/1000,
                stages=stages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--stats",type=Path,help="same burst stderr log with one LIVE_STATS line")
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--min-seconds",type=float,default=60.,help="sample size in 30 Hz seconds (default 1800 pairs)")
    duration.add_argument("--min-pairs",type=int,help="short burst check, e.g. 90 for 3 s")
    p.add_argument("--min-fps",type=float,default=29.97)
    p.add_argument("--max-skew-ms",type=float,default=20.)
    try:
        result = check_stream(**vars(p.parse_args()))
    except (ValueError, OSError) as exc:
        print(json.dumps({"passed":False,"error":str(exc)}),file=sys.stderr)
        return 2
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
