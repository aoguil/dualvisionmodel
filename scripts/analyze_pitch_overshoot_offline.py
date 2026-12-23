#!/usr/bin/env python3
"""Offline A/B comparison for Pitch overshoot & hunting after upward target step-and-stop.

Tests two hypotheses on the exact same "target moves up (+12 deg) -> stops" input:
  Hypothesis A: Delayed frame visual error err(t_cam) is added to newer readback act(t_rx),
                causing repeated compensation, overshoot, and hunting reversals.
  Hypothesis B: Switching P6 source (triangulated <-> template_filled <-> mono_depth_hold)
                injects signed err_pitch jumps / sign flips.

Compares:
  1. Current board C99 algorithm (calling compiled `dv_voa_mac_baseline_step` directly)
  2. Strict same-frame attitude alignment ("只用可信同帧姿态，无法对齐就不出新候选")
     - 2a: Verified monotonic exposure & encoder timestamps available
     - 2b: Unverified timestamps (e.g. current board dqbuf_fallback) -> fail-closed (0 candidates)
  3. Combined Hypothesis A + B (source switching) under current vs strict aligned + real-stereo-only

Note: Synthetic offline comparison demonstrates mechanism plausibility only; it does NOT
prove on-board root cause without paired on-board Pitch diagnostic capture.
"""
from __future__ import annotations

import ctypes
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class MacBaselineCfg(ctypes.Structure):
    _fields_ = [
        ("yaw_sign_right", ctypes.c_int),
        ("pitch_sign_up", ctypes.c_int),
        ("kp", ctypes.c_double),
        ("min_step_deg", ctypes.c_double),
        ("deadband_enter_deg", ctypes.c_double),
        ("deadband_exit_deg", ctypes.c_double),
        ("max_step_deg", ctypes.c_double),
        ("yaw_min_deg", ctypes.c_double),
        ("yaw_max_deg", ctypes.c_double),
        ("pitch_min_deg", ctypes.c_double),
        ("pitch_max_deg", ctypes.c_double),
        ("min_valid_z_mm", ctypes.c_double),
        ("max_valid_z_mm", ctypes.c_double),
        ("ray_origin_cam0_mm", ctypes.c_double * 3),
    ]


class MacBaselineOut(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_char * 16),
        ("cmd_yaw_deg", ctypes.c_double),
        ("cmd_pitch_deg", ctypes.c_double),
        ("has_err", ctypes.c_bool),
        ("err_yaw_deg", ctypes.c_double),
        ("err_pitch_deg", ctypes.c_double),
    ]


def _load_c99_voa_lib(tmp_dir: Path) -> ctypes.CDLL:
    so_path = tmp_dir / "libvoa_shadow_cmp.so"
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(REPO_ROOT / "edge"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
            "-lm",
            "-o",
            str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.dv_voa_mac_baseline_cfg_default.argtypes = [ctypes.POINTER(MacBaselineCfg)]
    lib.dv_voa_mac_baseline_cfg_default.restype = None
    lib.dv_voa_mac_baseline_step.argtypes = [
        ctypes.POINTER(MacBaselineCfg),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_bool,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_bool,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_bool,
        ctypes.POINTER(MacBaselineOut),
    ]
    lib.dv_voa_mac_baseline_step.restype = None
    return lib


@dataclass
class SimResult:
    name: str
    steady_target_deg: float
    first_overshoot_stage: str
    first_overshoot_calc_ms: float | None
    first_overshoot_uart_ms: float | None
    first_overshoot_act_ms: float | None
    peak_calc_deg: float
    peak_uart_deg: float
    peak_act_deg: float
    overshoot_calc_deg: float
    overshoot_act_deg: float
    calc_reversals: int
    uart_reversals: int
    act_reversals: int
    err_sign_flips: int
    emitted_candidates: int
    final_act_deg: float
    settled_within_0p5_deg: bool


def _target_pitch_profile(t_s: float) -> float:
    """Identical input: hold 20.0 deg for 0.10 s, move up +12.0 deg over 0.30 s, stop at 32.0 deg."""
    if t_s < 0.10:
        return 20.0
    if t_s < 0.40:
        u = (t_s - 0.10) / 0.30
        return 20.0 + 12.0 * u
    return 32.0


def _source_schedule(frame_idx: int, inject_switches: bool) -> tuple[str, float]:
    """Return (source_name, pitch_bias_deg) for Hypothesis B source-switching test."""
    if not inject_switches:
        return "triangulated", 0.0
    # During climb & right after stopping (frames 8..32), alternate stereo drops to
    # template_filled (+1.6 deg nose bias) and mono_depth_hold (-1.4 deg depth-lag/hold bias).
    if frame_idx in (10, 11, 16, 17, 23, 24):
        return "template_filled", +1.6
    if frame_idx in (13, 14, 19, 20, 26, 27):
        return "mono_depth_hold", -1.4
    return "triangulated", 0.0


def _count_reversals(vals: list[float], eps: float = 0.15) -> int:
    """Count direction reversals in a scalar trajectory ignoring tiny noise < eps."""
    last_dir = 0
    revs = 0
    anchor = vals[0] if vals else 0.0
    for v in vals[1:]:
        diff = v - anchor
        if abs(diff) < eps:
            continue
        cur_dir = 1 if diff > 0 else -1
        if last_dir != 0 and cur_dir != last_dir:
            revs += 1
        last_dir = cur_dir
        anchor = v
    return revs


def _count_sign_flips(errs: list[float], eps: float = 0.25) -> int:
    last_s = 0
    flips = 0
    for e in errs:
        if abs(e) < eps:
            continue
        s = 1 if e > 0 else -1
        if last_s != 0 and s != last_s:
            flips += 1
        last_s = s
    return flips


def run_sim(
    lib: ctypes.CDLL,
    *,
    name: str,
    mode: str,  # "current" | "aligned_verified" | "aligned_unverified_ts" | "aligned_verified_stereo_only"
    inject_source_switches: bool,
    vision_delay_ms: float = 65.0,
    uart_delay_ms: float = 20.0,
) -> SimResult:
    cfg = MacBaselineCfg()
    lib.dv_voa_mac_baseline_cfg_default(ctypes.byref(cfg))
    out = MacBaselineOut()

    dt_ms = 1.0  # 1 kHz plant integration
    total_ms = 2000
    frame_period_ms = 33  # ~30 Hz vision
    uart_period_ms = 33   # ~30 Hz AA55 UART

    act_pitch = 20.0
    act_vel = 0.0
    max_vel = 60.0  # deg/s STM32 pitch servo
    tau_s = 0.045   # 45 ms servo time constant

    # History of true gimbal pitch at 1 ms resolution (for camera exposure & attitude interpolation)
    pitch_hist: list[float] = [act_pitch] * (total_ms + 1)
    # Pending frames: (t_ready_ms, t_exp_ms, frame_idx, src_name, err_pitch_obs_deg)
    pending_frames: list[tuple[int, int, int, str, float]] = []
    # Pending UART wire commands: (t_apply_ms, uart_pitch_deg)
    pending_uart_wire: list[tuple[int, float]] = []

    latest_manual_pitch = 20.0
    manual_has_cmd = False
    active_motor_target = 20.0
    prev_cmd_pitch = 20.0
    has_prev_cmd = False
    was_db = False

    calc_series: list[tuple[int, float]] = []
    uart_series: list[tuple[int, float]] = []
    act_series: list[tuple[int, float]] = []
    err_series: list[float] = []
    emitted_candidates = 0

    frame_idx = 0
    steady_target = 32.0
    overshoot_eps = 0.15  # deg above 32.0 steady target

    for t_ms in range(total_ms + 1):
        pitch_hist[t_ms] = act_pitch
        t_s = t_ms / 1000.0

        # 1. Camera exposure every 33 ms
        if t_ms % frame_period_ms == 0:
            true_tgt_pitch = _target_pitch_profile(t_s)
            src_name, src_bias = _source_schedule(frame_idx, inject_source_switches)
            err_obs = (true_tgt_pitch - act_pitch) + src_bias
            t_ready = t_ms + int(round(vision_delay_ms))
            pending_frames.append((t_ready, t_ms, frame_idx, src_name, err_obs))
            frame_idx += 1

        # 2. Vision inference completes -> RV computes target pitch
        while pending_frames and pending_frames[0][0] <= t_ms:
            _, t_exp_ms, _, src_name, err_obs = pending_frames.pop(0)
            err_series.append(err_obs)

            # Construct synthetic 3D target in CAM0 frame matching err_obs at dz=500 mm
            dz = 500.0
            py = cfg.ray_origin_cam0_mm[1] - dz * math.tan(math.radians(err_obs))
            tgt_arr = (ctypes.c_double * 3)(cfg.ray_origin_cam0_mm[0], py, cfg.ray_origin_cam0_mm[2] + dz)

            # Determine base attitude & gate according to mode
            can_emit = True
            if mode == "current":
                # Current board behavior: uses latest readback act_pitch at t_ms (t_rx_latest),
                # NOT attitude at t_exp_ms! Also accepts template_filled & mono_depth_hold.
                rx_idx = max(0, t_ms - 10)  # ~10 ms UART rx age
                base_pitch = pitch_hist[rx_idx]
            elif mode == "aligned_unverified_ts":
                # Fail-closed: without verified monotonic exposure & encoder sample timestamps,
                # emit NO new candidate (do not guess fixed ms offset).
                can_emit = False
                base_pitch = act_pitch
            elif mode == "aligned_verified":
                # Use exact attitude at frame exposure time t_exp_ms
                base_pitch = pitch_hist[t_exp_ms]
            elif mode == "aligned_verified_stereo_only":
                # Same-frame attitude AND strictly real stereo triangulated P6
                if src_name != "triangulated":
                    can_emit = False
                base_pitch = pitch_hist[t_exp_ms]
            else:
                raise ValueError(mode)

            if can_emit:
                lib.dv_voa_mac_baseline_step(
                    ctypes.byref(cfg),
                    0.0,
                    base_pitch,
                    True,
                    tgt_arr,
                    has_prev_cmd,
                    0.0,
                    prev_cmd_pitch,
                    was_db,
                    ctypes.byref(out),
                )
                calc_p = float(out.cmd_pitch_deg)
                was_db = out.state.decode("ascii") == "DEADBAND"
                has_prev_cmd = True
                prev_cmd_pitch = calc_p
                latest_manual_pitch = calc_p
                manual_has_cmd = True
                emitted_candidates += 1
                calc_series.append((t_ms, calc_p))
            else:
                # Hold previous command without issuing a new candidate
                calc_series.append((t_ms, prev_cmd_pitch))

        # 3. AA55 UART 30 Hz TX tick (quantizes to 0.1 deg)
        if t_ms % uart_period_ms == 0 and manual_has_cmd:
            q_pitch = round(latest_manual_pitch * 10.0) / 10.0
            uart_series.append((t_ms, q_pitch))
            pending_uart_wire.append((t_ms + int(round(uart_delay_ms)), q_pitch))

        # 4. STM32 applies received UART command
        while pending_uart_wire and pending_uart_wire[0][0] <= t_ms:
            _, applied_p = pending_uart_wire.pop(0)
            active_motor_target = applied_p

        # 5. Plant step (velocity-limited 1st-order pitch servo)
        err_m = active_motor_target - act_pitch
        des_vel = max(-max_vel, min(max_vel, err_m / tau_s))
        act_vel += (des_vel - act_vel) * (dt_ms / 1000.0) / 0.025
        act_pitch += act_vel * (dt_ms / 1000.0)
        act_series.append((t_ms, act_pitch))

    def _first_over(series: list[tuple[int, float]]) -> float | None:
        for tm, val in series:
            if val > steady_target + overshoot_eps:
                return float(tm)
        return None

    t_over_calc = _first_over(calc_series)
    t_over_uart = _first_over(uart_series)
    t_over_act = _first_over(act_series)

    stages = [
        ("rv_calc_pitch", t_over_calc),
        ("uart_quantized_pitch", t_over_uart),
        ("stm32_act_pitch", t_over_act),
    ]
    valid_stages = [(s, t) for s, t in stages if t is not None]
    first_stage = min(valid_stages, key=lambda x: x[1])[0] if valid_stages else "none"

    calc_vals = [v for _, v in calc_series] or [20.0]
    uart_vals = [v for _, v in uart_series] or [20.0]
    act_vals = [v for _, v in act_series]

    return SimResult(
        name=name,
        steady_target_deg=steady_target,
        first_overshoot_stage=first_stage,
        first_overshoot_calc_ms=t_over_calc,
        first_overshoot_uart_ms=t_over_uart,
        first_overshoot_act_ms=t_over_act,
        peak_calc_deg=round(max(calc_vals), 2),
        peak_uart_deg=round(max(uart_vals), 2),
        peak_act_deg=round(max(act_vals), 2),
        overshoot_calc_deg=round(max(0.0, max(calc_vals) - steady_target), 2),
        overshoot_act_deg=round(max(0.0, max(act_vals) - steady_target), 2),
        calc_reversals=_count_reversals(calc_vals),
        uart_reversals=_count_reversals(uart_vals),
        act_reversals=_count_reversals(act_vals),
        err_sign_flips=_count_sign_flips(err_series),
        emitted_candidates=emitted_candidates,
        final_act_deg=round(act_vals[-1], 2),
        settled_within_0p5_deg=abs(act_vals[-1] - steady_target) <= 0.5,
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="dv-pitch-cmp-") as td:
        lib = _load_c99_voa_lib(Path(td))
        runs = [
            # Hypothesis A only (clean stereo P6, no source switches)
            run_sim(lib, name="A1_current_board_delayed_rx", mode="current", inject_source_switches=False),
            run_sim(lib, name="A2_strict_aligned_attitude", mode="aligned_verified", inject_source_switches=False),
            run_sim(lib, name="A3_strict_unverified_ts_fail_closed", mode="aligned_unverified_ts", inject_source_switches=False),
            # Hypothesis B combined (same upward-and-stop + P6 source switches)
            run_sim(lib, name="B1_current_board_with_source_switch", mode="current", inject_source_switches=True),
            run_sim(lib, name="B2_aligned_attitude_with_source_switch", mode="aligned_verified", inject_source_switches=True),
            run_sim(lib, name="B3_aligned_attitude_stereo_only", mode="aligned_verified_stereo_only", inject_source_switches=True),
        ]
        print(json.dumps([r.__dict__ for r in runs], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
