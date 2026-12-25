"""Read-only live verification of board 3 angle-readback timestamp alignment & VOA pure computation.

Strictly read-only: only performs HTTP GET /api/status. Never sends motor, light, or UART commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.request

import numpy as np

from dualvision.virtual_optical_axis import (
    AngleReadbackSample,
    StereoTimingGateConfig,
    cam0_point_to_base,
    evaluate_exposure_angle_gate,
    solve_panel_angles_for_target,
    v56_head_cad_assembly,
)


def fetch_status(base_url: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/status", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://192.168.10.103:8765")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--interval", type=float, default=0.04)
    ap.add_argument("--out", default="outputs/voa_live_readonly/latest_check.json")
    args = ap.parse_args()

    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    gate_cfg = StereoTimingGateConfig(
        max_pair_skew_us=20_000,
        max_frame_age_us=120_000,
        max_angle_mismatch_us=35_000,
        max_angle_age_us=70_000,
        max_inter_exposure_rot_deg=0.05,
        require_stereo_accepted=True,
    )

    samples: list[dict] = []
    angle_history: list[AngleReadbackSample] = []
    seen_angle_ts: set[int] = set()
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.duration:
        try:
            d = fetch_status(args.url)
        except Exception as exc:
            samples.append({"error": str(exc)})
            time.sleep(args.interval)
            continue

        aa = d.get("aa55") or {}
        ang_ts = aa.get("status_ts_us")
        if bool(aa.get("link_ok", False)) and isinstance(ang_ts, int) and ang_ts > 0 and ang_ts not in seen_angle_ts:
            seen_angle_ts.add(ang_ts)
            angle_history.append(
                AngleReadbackSample(
                    timestamp_us=ang_ts,
                    yaw_deg=float(aa.get("act_yaw_deg", 0.0)),
                    pitch_deg=float(aa.get("act_pitch_deg", 0.0)),
                )
            )
        samples.append(d)
        time.sleep(args.interval)

    angle_history.sort(key=lambda s: int(s.timestamp_us or 0))

    # Deduplicate by frame seq
    unique_frames: list[dict] = []
    seen_seq: set[int] = set()
    for d in samples:
        if "seq" not in d:
            continue
        seq = int(d["seq"])
        if seq not in seen_seq:
            seen_seq.add(seq)
            unique_frames.append(d)

    clock_diffs_ms: list[float] = []
    sync_deltas_ms: list[float] = []
    yaws: list[float] = []
    pitches: list[float] = []
    gate_accepted = 0
    gate_reject_reasons: dict[str, int] = {}
    p12_base_pts: list[np.ndarray] = []
    p6_base_pts: list[np.ndarray] = []
    p12_aim_yaws: list[float] = []
    p12_aim_pitches: list[float] = []
    p12_aim_statuses: dict[str, int] = {}

    for d in unique_frames:
        ts_us = int(d.get("timestamp_us") or 0)
        sync_ms = float(d.get("sync_delta_ms") or 0.0)
        sync_deltas_ms.append(sync_ms)
        aa = d.get("aa55") or {}
        ang_ts = int(aa.get("status_ts_us") or 0)
        if ts_us > 0 and ang_ts > 0:
            clock_diffs_ms.append((ang_ts - ts_us) / 1000.0)
        yaws.append(float(aa.get("act_yaw_deg", 0.0)))
        pitches.append(float(aa.get("act_pitch_deg", 0.0)))

        # cam0_ts_us ~ ts_us, cam1_ts_us ~ ts_us - sync_delta_us (symmetric conservative bound)
        skew_us = int(round(abs(sync_ms) * 1000.0))
        cam0_ts = ts_us
        cam1_ts = max(0, ts_us - skew_us)
        eval_ts = max(ts_us, ang_ts) if ang_ts > 0 else ts_us
        causal_angles = [s for s in angle_history if s.timestamp_us is not None and s.timestamp_us <= eval_ts]

        gate = evaluate_exposure_angle_gate(
            cam0_ts_us=cam0_ts,
            cam1_ts_us=cam1_ts,
            eval_ts_us=eval_ts,
            angle_samples=causal_angles,
            cfg=gate_cfg,
            stereo_accepted=True,
            motion_comp_verified=False,
        )
        if gate.accepted:
            gate_accepted += 1
        else:
            for r in gate.reasons:
                gate_reject_reasons[r] = gate_reject_reasons.get(r, 0) + 1

        pts3d = d.get("points_3d")
        if gate.accepted and isinstance(pts3d, list) and len(pts3d) >= 13:
            yaw_d = float(aa.get("act_yaw_deg", 0.0))
            pitch_d = float(aa.get("act_pitch_deg", 0.0))
            raw6 = pts3d[6].get("xyz_mm") if isinstance(pts3d[6], dict) else pts3d[6]
            raw12 = pts3d[12].get("xyz_mm") if isinstance(pts3d[12], dict) else pts3d[12]
            if isinstance(raw6, list) and len(raw6) == 3 and all(np.isfinite(raw6)) and raw6[2] > 100.0:
                p6_base_pts.append(cam0_point_to_base(raw6, yaw_d, pitch_d, cad))
            if isinstance(raw12, list) and len(raw12) == 3 and all(np.isfinite(raw12)) and raw12[2] > 100.0:
                p12_b = cam0_point_to_base(raw12, yaw_d, pitch_d, cad)
                p12_base_pts.append(p12_b)
                sol = solve_panel_angles_for_target(p12_b, cad)
                p12_aim_statuses[sol.status] = p12_aim_statuses.get(sol.status, 0) + 1
                if sol.ok and sol.yaw_deg is not None and sol.pitch_deg is not None:
                    p12_aim_yaws.append(sol.yaw_deg)
                    p12_aim_pitches.append(sol.pitch_deg)

    def _stats(vals: list[float]) -> dict | None:
        if not vals:
            return None
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "min": round(float(np.min(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "max": round(float(np.max(arr)), 3),
            "std": round(float(np.std(arr)), 3),
        }

    def _pts_stats(pts: list[np.ndarray]) -> dict | None:
        if not pts:
            return None
        M = np.stack(pts, axis=0)
        return {
            "n": int(len(M)),
            "median_mm": [round(float(x), 2) for x in np.median(M, axis=0)],
            "std_mm": [round(float(x), 2) for x in np.std(M, axis=0)],
        }

    summary = {
        "board_url": args.url,
        "duration_s": args.duration,
        "unique_frames": len(unique_frames),
        "unique_angle_samples": len(angle_history),
        "clock_domain_aligned": bool(clock_diffs_ms and abs(float(np.median(clock_diffs_ms))) < 500.0),
        "angle_minus_frame_ts_ms": _stats(clock_diffs_ms),
        "sync_delta_ms": _stats(sync_deltas_ms),
        "act_yaw_deg": _stats(yaws),
        "act_pitch_deg": _stats(pitches),
        "gate_accepted_frames": gate_accepted,
        "gate_rejected_frames": len(unique_frames) - gate_accepted,
        "gate_reject_reasons": gate_reject_reasons,
        "p6_base_mm": _pts_stats(p6_base_pts),
        "p12_base_mm": _pts_stats(p12_base_pts),
        "p12_voa_aim_statuses": p12_aim_statuses,
        "p12_voa_aim_yaw_deg": _stats(p12_aim_yaws),
        "p12_voa_aim_pitch_deg": _stats(p12_aim_pitches),
        "cad_note": "v56_head_cad_assembly(base=100mm, neck=24mm); GC8613 pupil & encoder zero/sign still unverified.",
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
