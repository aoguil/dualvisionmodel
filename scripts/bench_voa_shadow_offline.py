"""Offline C99 Shadow VOA throughput/latency benchmark & closed-loop delay simulation.

NOTE:
- Runs exclusively on the local host (macOS arm64). Host compute timings are NOT claimed as
  RV1126B on-board performance.
- Closed-loop overshoot / settling / jitter comparison is a clearly labeled synthetic simulation;
  it does not replace on-board hardware verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np

from dualvision.virtual_optical_axis import base_point_to_cam0, v56_head_cad_assembly
from dualvision.virtual_spot_follow import FollowConfig, compute_virtual_axis_aim_step

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_CLI = REPO_ROOT / "artifacts" / "edge_build" / "host" / "rv1126b_voa_shadow_cli"


def bench_c99_shadow(n_frames: int = 2000) -> dict:
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    rng = np.random.default_rng(42)
    lines: list[str] = []
    seq = 1
    for i in range(n_frames):
        t_c0 = 5_000_000_000_000 + i * 33_333  # > UINT32_MAX to exercise 64-bit timestamps
        t_c1 = t_c0 + 8_000
        t_ev = t_c0 + 20_000
        # Inject realistic mix: 80% valid fresh stereo (bracketing 2 angle samples), 20% fault cases
        mod = i % 20
        cur_seq = seq
        src = 1
        fsem = 2
        a0_ts = t_c0 - 3_000
        a1_ts = t_c1 + 3_000
        a_sem = 2
        a_ok = 1
        n_ang = 2
        if mod == 16:
            src = 2  # template-filled
            seq += 1
        elif mod == 17:
            t_c1 = t_c0 + 25_000  # pair skew > 20 ms
            a1_ts = t_c1 + 3_000
            t_ev = t_c1 + 5_000
            seq += 1
        elif mod == 18:
            n_ang = 1  # single angle readback -> ANGLE_COVERAGE_INSUFFICIENT
            a0_ts = t_c0 + 4_000
            seq += 1
        elif mod == 19:
            cur_seq = max(1, seq - 1)  # duplicate frame
        else:
            seq += 1

        yaw = 10.0 * math.sin(i * 0.03)
        pitch = 18.0 + 5.0 * math.cos(i * 0.02)
        p_base = (40.0 * math.sin(i * 0.05), -250.0 + 25.0 * math.cos(i * 0.04), 520.0 + 40.0 * math.sin(i * 0.01))
        p_c0 = base_point_to_cam0(p_base, yaw, pitch, cad) + rng.normal(0.0, 0.3, size=3)
        ang_tail = f"{a0_ts} {a_sem} {yaw:.6f} {pitch:.6f} {a_ok}"
        if n_ang == 2:
            ang_tail += f" {a1_ts} {a_sem} {yaw:.6f} {pitch:.6f} {a_ok}"
        lines.append(
            f"{cur_seq} 6 {src} {p_c0[0]:.6f} {p_c0[1]:.6f} {p_c0[2]:.6f} "
            f"{t_c0} {t_c1} {t_ev} {fsem} {n_ang} {ang_tail}"
        )

    proc = subprocess.run(
        [str(HOST_CLI), "--mode", "shadow", "--explicit-cad-v56", "--target", "6"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    rows = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    valid_cnt = sum(1 for r in rows if r["valid"])
    rej_counts: dict[str, int] = {}
    lat_us = np.array([float(r["compute_us"]) for r in rows], dtype=np.float64)
    for r in rows:
        if not r["valid"]:
            k = r["reject_reasons"]
            rej_counts[k] = rej_counts.get(k, 0) + 1

    return {
        "platform": f"{platform.system()} {platform.machine()} (HOST ONLY, NOT RV1126B)",
        "samples": len(rows),
        "valid_frames": valid_cnt,
        "valid_rate_pct": round(100.0 * valid_cnt / max(1, len(rows)), 2),
        "rejected_frames": len(rows) - valid_cnt,
        "reject_rate_pct": round(100.0 * (len(rows) - valid_cnt) / max(1, len(rows)), 2),
        "reject_breakdown": rej_counts,
        "compute_us_median": round(float(np.median(lat_us)), 3),
        "compute_us_p95": round(float(np.percentile(lat_us, 95)), 3),
        "compute_us_max": round(float(np.max(lat_us)), 3),
    }


def simulate_step_response(
    *,
    mode: str,
    delay_ticks: int,
    tau_s: float = 0.045,
    max_slew_deg_s: float = 90.0,
    dt_s: float = 1.0 / 30.0,
    steps: int = 120,
    noise_std_deg: float = 0.12,
) -> dict:
    """Synthetic 1D step-response simulation comparing Mac act_angle+old_err vs capture-latched aim."""
    rng = np.random.default_rng(7)
    cfg = FollowConfig()
    target_world = 15.0  # +15 deg step from 0 deg
    act = 0.0
    cmd = 0.0
    was_db = False
    hist_act = [0.0] * (delay_ticks + 1)
    traj: list[float] = []

    for k in range(steps):
        # Vision observes error at t - delay_ticks
        act_at_cap = hist_act[0]
        err_at_cap = (target_world - act_at_cap) + float(rng.normal(0.0, noise_std_deg))
        if mode == "mac_baseline":
            # Current Mac path: anchors on act(now) + err(t_capture) with kp=1.0
            mag = abs(err_at_cap)
            thresh = cfg.deadband_exit_deg if was_db else cfg.deadband_enter_deg
            if mag < thresh:
                was_db = True
            else:
                was_db = False
                step = min(cfg.max_step_deg, max(cfg.kp * mag, min(mag, cfg.min_step_deg)))
                cmd = max(-55.0, min(55.0, act + math.copysign(step, err_at_cap)))
        else:
            # Capture-latched absolute target: act(t_capture) + err(t_capture) with hysteresis deadband
            mag = abs(err_at_cap)
            thresh = cfg.deadband_exit_deg if was_db else cfg.deadband_enter_deg
            if mag < thresh:
                was_db = True
            else:
                was_db = False
                cand_abs = max(-55.0, min(55.0, act_at_cap + err_at_cap))
                delta = cand_abs - cmd
                cmd = cmd + max(-cfg.max_step_deg, min(cfg.max_step_deg, 0.85 * delta))

        # 1st-order slew-limited gimbal plant
        vel = (cmd - act) / tau_s
        vel = max(-max_slew_deg_s, min(max_slew_deg_s, vel))
        act += vel * dt_s
        hist_act.pop(0)
        hist_act.append(act)
        traj.append(act)

    arr = np.array(traj, dtype=np.float64)
    overshoot = max(0.0, float(np.max(arr) - target_world))
    # Settling time: first step after which |act - target| <= 0.5 deg continuously
    settle_ms = None
    for idx in range(len(arr)):
        if np.all(np.abs(arr[idx:] - target_world) <= 0.5):
            settle_ms = round(idx * dt_s * 1000.0, 1)
            break
    steady_jitter = round(float(np.std(arr[-30:])), 3)
    return {
        "mode": mode,
        "delay_ms": round(delay_ticks * dt_s * 1000.0, 1),
        "overshoot_deg": round(overshoot, 3),
        "settling_time_0p5deg_ms": settle_ms,
        "steady_jitter_std_deg": steady_jitter,
    }


def main() -> int:
    bench = bench_c99_shadow(2000)
    sim = {
        "disclaimer": "SYNTHETIC SIMULATION ONLY (1st-order plant tau=45ms, slew=90deg/s, 30Hz, noise=0.12deg, +15deg step).",
        "mac_baseline_100ms_delay": simulate_step_response(mode="mac_baseline", delay_ticks=3),
        "board_capture_latched_33ms_delay": simulate_step_response(mode="board_capture_latched", delay_ticks=1),
    }
    report = {"host_benchmark": bench, "closed_loop_simulation": sim}
    out = REPO_ROOT / "outputs" / "voa_shadow_bench" / "offline_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
