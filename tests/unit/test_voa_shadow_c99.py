"""Dual-track offline verification for RV1126B C99 Shadow VOA module.

Track A: Exact numerical parity against current Mac `virtual_spot_follow.py` baseline
         (worktree HEAD 62c5d3e: kp=1.0, min_step=0.50, deadband=0.25/0.45, max_step=10.0).
Track B: Independent gold-standard suite for CAD optical axis kinematics, explicit CAD loading,
         64-bit (> UINT32_MAX) timestamp parsing, strict dual-exposure attitude coverage,
         freshness/semantics gating, occlusion recovery, and tilted emitter solver.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from dualvision.virtual_optical_axis import (
    AssumedCadAssembly,
    base_point_to_cam0,
    solve_panel_angles_for_target,
    v56_head_cad_assembly,
)
from dualvision.virtual_spot_follow import FollowConfig, compute_virtual_axis_aim_step

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_CLI = REPO_ROOT / "artifacts" / "edge_build" / "host" / "rv1126b_voa_shadow_cli"


@pytest.fixture(scope="module", autouse=True)
def _always_rebuild_host_cli() -> Path:
    """Always invoke make so tests never silently execute a stale pre-existing binary."""
    subprocess.run(
        ["make", "-C", str(REPO_ROOT / "edge"), "../artifacts/edge_build/host/rv1126b_voa_shadow_cli"],
        check=True,
    )
    assert HOST_CLI.is_file()
    return HOST_CLI


def _run_cli(args: list[str], lines: list[str]) -> list[dict]:
    proc = subprocess.run(
        [str(HOST_CLI), *args],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Track A: Mac Baseline Numerical Parity
# ---------------------------------------------------------------------------

def test_track_a_mac_baseline_exact_parity():
    cfg = FollowConfig()
    # Confirm we are testing current worktree parameters (NOT outdated 0.45)
    assert cfg.kp == pytest.approx(1.0)
    assert cfg.min_step_deg == pytest.approx(0.50)
    assert cfg.deadband_enter_deg == pytest.approx(0.25)
    assert cfg.deadband_exit_deg == pytest.approx(0.45)
    assert cfg.max_step_deg == pytest.approx(10.0)

    ray_origin = (27.5, 3.1, -2.4)
    cases = [
        (10.0, 20.0, (27.5, 3.1, 500.0), (10.0, 20.0), False),                 # centered -> DEADBAND
        (10.0, 20.0, (27.5 + 3.0, 3.1 - 3.0, 500.0), (10.0, 20.0), True),      # 0.34 deg < exit 0.45 -> DEADBAND
        (10.0, 20.0, (27.5 + 5.0, 3.1 - 5.0, 500.0), (10.0, 20.0), True),      # 0.57 deg > exit 0.45 -> TRACKING
        (10.0, 20.0, (27.5 + 3.5, 3.1, 500.0), (10.0, 20.0), False),           # 0.40 deg -> terminal min_step clamp
        (10.0, 20.0, (27.5 + 60.0, 3.1 - 45.0, 500.0), (10.0, 20.0), False),   # right + up
        (10.0, 20.0, (27.5 - 70.0, 3.1 + 50.0, 620.0), (10.0, 20.0), False),   # left + down
        (10.0, 20.0, (27.5 + 250.0, 3.1 - 250.0, 450.0), (10.0, 20.0), False), # max_step=10.0 clamp
        (52.0, 39.0, (27.5 + 200.0, 3.1 - 200.0, 500.0), (52.0, 39.0), False), # soft upper limits 55 / 42
        (-52.0, 4.0, (27.5 - 200.0, 3.1 + 200.0, 500.0), (-52.0, 4.0), False),  # soft lower limits -55 / 2
        (12.0, 22.0, None, (12.5, 22.5), False),                               # missing target -> HOLDING
        (12.0, 22.0, (27.5, 3.1, 100.0), (12.5, 22.5), False),                 # z < min_valid_z -> HOLDING
        (12.0, 22.0, (27.5, 3.1, 1800.0), (12.5, 22.5), False),                # z > max_valid_z -> HOLDING
    ]

    tsv_lines = []
    py_outputs = []
    for act_y, act_p, tgt, prev, was_db in cases:
        py_res = compute_virtual_axis_aim_step(
            act_yaw_deg=act_y,
            act_pitch_deg=act_p,
            target_cam0_mm=tgt,
            ray_origin_cam0_mm=ray_origin,
            cfg=cfg,
            prev_cmd_yaw_deg=prev[0] if prev else None,
            prev_cmd_pitch_deg=prev[1] if prev else None,
            was_in_deadband=was_db,
        )
        py_outputs.append(py_res)
        has_t = 1 if tgt is not None else 0
        tx, ty, tz = tgt if tgt is not None else (0.0, 0.0, 0.0)
        has_p = 1 if prev is not None else 0
        py_y, py_p = prev if prev is not None else (0.0, 0.0)
        tsv_lines.append(
            f"{act_y:.6f} {act_p:.6f} {has_t} {tx:.6f} {ty:.6f} {tz:.6f} {has_p} {py_y:.6f} {py_p:.6f} {int(was_db)}"
        )

    c_outputs = _run_cli(["--mode", "mac-baseline"], tsv_lines)
    assert len(c_outputs) == len(py_outputs)

    for idx, (py_r, c_r) in enumerate(zip(py_outputs, c_outputs)):
        assert c_r["state"] == py_r.state, f"case {idx}: state mismatch"
        assert c_r["cmd_yaw_deg"] == pytest.approx(py_r.cmd_yaw_deg, abs=1e-4), f"case {idx}: cmd_yaw"
        assert c_r["cmd_pitch_deg"] == pytest.approx(py_r.cmd_pitch_deg, abs=1e-4), f"case {idx}: cmd_pitch"
        if py_r.err_yaw_deg is None:
            assert c_r["err_yaw_deg"] is None and c_r["err_pitch_deg"] is None
        else:
            assert c_r["err_yaw_deg"] == pytest.approx(py_r.err_yaw_deg, abs=1e-4)
            assert c_r["err_pitch_deg"] == pytest.approx(py_r.err_pitch_deg, abs=1e-4)


# ---------------------------------------------------------------------------
# Track B: Independent Gold-Standard Suite for New C99 Shadow Module
# ---------------------------------------------------------------------------

def _bracketing_angles(t_c0: int, t_c1: int, yaw: float, pitch: float) -> list[tuple[int, int, float, float, int]]:
    t_old = min(t_c0, t_c1)
    t_new = max(t_c0, t_c1)
    return [
        (t_old - 3_000, 2, yaw, pitch, 1),
        (t_new + 3_000, 2, yaw, pitch, 1),
    ]


def _shadow_line(
    seq: int,
    xyz: tuple[float, float, float],
    *,
    target_id: int = 6,
    source: int = 1,
    cam0_ts: int = 1_010_000,
    cam1_ts: int = 1_015_000,
    eval_ts: int = 1_030_000,
    frame_sem: int = 2,
    angles: list[tuple[int, int, float, float, int]] | None = None,
) -> str:
    angs = angles if angles is not None else _bracketing_angles(cam0_ts, cam1_ts, 10.0, 20.0)
    parts = [
        f"{seq}", f"{target_id}", f"{source}",
        f"{xyz[0]:.6f}", f"{xyz[1]:.6f}", f"{xyz[2]:.6f}",
        f"{cam0_ts}", f"{cam1_ts}", f"{eval_ts}", f"{frame_sem}", f"{len(angs)}",
    ]
    for a_ts, a_sem, a_y, a_p, a_ok in angs[:2]:
        parts.extend([f"{a_ts}", f"{a_sem}", f"{a_y:.6f}", f"{a_p:.6f}", f"{a_ok}"])
    return " ".join(parts)


def test_track_b_disabled_explicit_cad_and_missing_emitter_dir():
    # 1. Shadow disabled -> never outputs candidate angles
    res_dis = _run_cli(["--mode", "shadow", "--disabled"], [_shadow_line(1, (27.5, 3.1, 500.0))])[0]
    assert res_dis["valid"] is False
    assert res_dis["status"] == "DISABLED"
    assert "DISABLED" in res_dis["reject_reasons"]
    assert res_dis["candidate_yaw_deg"] is None and res_dis["candidate_pitch_deg"] is None

    # 2. No explicit CAD loaded -> MUST reject (default +Z / 0-zeros are test-only, never formal candidates)
    res_no_explicit = _run_cli(["--mode", "shadow"], [_shadow_line(1, (27.5, 3.1, 500.0))])[0]
    assert res_no_explicit["valid"] is False
    assert res_no_explicit["status"] == "REJECTED"
    assert "CAD_NOT_EXPLICIT" in res_no_explicit["reject_reasons"]
    assert res_no_explicit["candidate_yaw_deg"] is None

    # 3. Missing CAD emitter_dir -> MUST reject, NEVER silently substitute camera +Z
    res_nodir = _run_cli(["--mode", "shadow", "--missing-emitter-dir"], [_shadow_line(1, (27.5, 3.1, 500.0))])[0]
    assert res_nodir["valid"] is False
    assert res_nodir["status"] == "REJECTED"
    assert "CAD_MISSING_EMITTER_DIR" in res_nodir["reject_reasons"]
    assert res_nodir["candidate_yaw_deg"] is None


def test_track_b_uint64_timestamps_above_uint32_max():
    """Regression: 64-bit monotonic us timestamps (> UINT32_MAX = 4,294,967,295 us ~71.5 min uptime)."""
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    p_base = (35.0, -245.0, 530.0)
    p_c0 = base_point_to_cam0(p_base, 12.0, 19.0, cad)
    gold = solve_panel_angles_for_target(p_base, cad)
    assert gold.ok and gold.yaw_deg is not None and gold.pitch_deg is not None

    t0 = 5_000_000_000_000  # >> UINT32_MAX (4_294_967_295)
    t1 = t0 + 8_500
    t_ev = t1 + 12_000
    out = _run_cli(
        ["--mode", "shadow", "--explicit-cad-v56", "--target", "6"],
        [
            _shadow_line(
                100,
                (float(p_c0[0]), float(p_c0[1]), float(p_c0[2])),
                cam0_ts=t0,
                cam1_ts=t1,
                eval_ts=t_ev,
                angles=[(t0 - 4_000, 2, 12.0, 19.0, 1), (t1 + 4_000, 2, 12.0, 19.0, 1)],
            )
        ],
    )[0]
    assert out["valid"] is True and out["status"] == "VALID"
    assert out["pair_skew_ms"] == pytest.approx(8.5, abs=1e-4)
    assert out["angle_skew_ms"] == pytest.approx(12.5, abs=1e-3)
    assert out["candidate_yaw_deg"] == pytest.approx(gold.yaw_deg, abs=1e-4)
    assert out["candidate_pitch_deg"] == pytest.approx(gold.pitch_deg, abs=1e-4)


def test_track_b_dual_exposure_attitude_coverage_required():
    """Single angle readback or non-bracketing samples MUST NOT claim zero inter-exposure rotation."""
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    p_c0 = base_point_to_cam0((40.0, -250.0, 550.0), 8.0, 18.0, cad)
    xyz = (float(p_c0[0]), float(p_c0[1]), float(p_c0[2]))

    stream = [
        # 1. Only ONE angle sample while cam0_ts != cam1_ts -> REJECTED (ANGLE_COVERAGE_INSUFFICIENT)
        _shadow_line(
            1, xyz, cam0_ts=1_000_000, cam1_ts=1_008_000, eval_ts=1_020_000,
            angles=[(1_004_000, 2, 8.0, 18.0, 1)],
        ),
        # 2. TWO samples, but BOTH before cam1_ts (not bracketing [1_000_000, 1_008_000]) -> REJECTED
        _shadow_line(
            2, xyz, cam0_ts=1_040_000, cam1_ts=1_048_000, eval_ts=1_060_000,
            angles=[(1_035_000, 2, 8.0, 18.0, 1), (1_042_000, 2, 8.0, 18.0, 1)],
        ),
        # 3. TWO samples, BOTH after cam0_ts (not bracketing [1_080_000, 1_088_000]) -> REJECTED
        _shadow_line(
            3, xyz, cam0_ts=1_080_000, cam1_ts=1_088_000, eval_ts=1_100_000,
            angles=[(1_084_000, 2, 8.0, 18.0, 1), (1_092_000, 2, 8.0, 18.0, 1)],
        ),
        # 4. TWO samples properly bracketing [1_120_000, 1_128_000] with stationary gimbal -> VALID
        _shadow_line(
            4, xyz, cam0_ts=1_120_000, cam1_ts=1_128_000, eval_ts=1_140_000,
            angles=[(1_116_000, 2, 8.0, 18.0, 1), (1_132_000, 2, 8.0, 18.0, 1)],
        ),
    ]
    out = _run_cli(["--mode", "shadow", "--explicit-cad-v56", "--target", "6"], stream)
    for i in (0, 1, 2):
        assert out[i]["valid"] is False
        assert "ANGLE_COVERAGE_INSUFFICIENT" in out[i]["reject_reasons"]
        assert out[i]["inter_exposure_rot_deg"] is None
        assert out[i]["candidate_yaw_deg"] is None
    assert out[3]["valid"] is True and out[3]["inter_exposure_rot_deg"] == pytest.approx(0.0, abs=1e-6)


def test_track_b_fixed_target_invariance_and_near_far_motion():
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    p_base_fixed = np.array([65.0, -240.0, 540.0], dtype=np.float64)
    gold = solve_panel_angles_for_target(p_base_fixed, cad)
    assert gold.ok and gold.yaw_deg is not None and gold.pitch_deg is not None

    poses = [(-15.0, 10.0), (0.0, 15.0), (12.0, 22.0), (20.0, 8.0), (-8.0, 28.0), (6.0, 18.0)]
    lines = []
    for idx, (y_d, p_d) in enumerate(poses, start=1):
        p_c0 = base_point_to_cam0(p_base_fixed, y_d, p_d, cad)
        t_base = 1_000_000 + idx * 40_000
        lines.append(
            _shadow_line(
                idx,
                (float(p_c0[0]), float(p_c0[1]), float(p_c0[2])),
                cam0_ts=t_base,
                cam1_ts=t_base + 5_000,
                eval_ts=t_base + 15_000,
                angles=_bracketing_angles(t_base, t_base + 5_000, y_d, p_d),
            )
        )

    out = _run_cli(["--mode", "shadow", "--explicit-cad-v56", "--target", "6"], lines)
    assert len(out) == len(poses)
    for r in out:
        assert r["valid"] is True and r["status"] == "VALID"
        assert r["candidate_yaw_deg"] == pytest.approx(gold.yaw_deg, abs=1e-4)
        assert r["candidate_pitch_deg"] == pytest.approx(gold.pitch_deg, abs=1e-4)
        assert r["aim_residual_mm"] < 1e-6

    motion_targets_base = [
        (0.0, -220.0, 320.0),    # near
        (0.0, -320.0, 1100.0),   # far
        (160.0, -260.0, 550.0),  # right
        (-160.0, -260.0, 550.0), # left
        (20.0, -340.0, 520.0),   # up
        (20.0, -180.0, 520.0),   # down
    ]
    m_lines = []
    for idx, pb in enumerate(motion_targets_base, start=1):
        p_c0 = base_point_to_cam0(pb, 5.0, 16.0, cad)
        t_base = 2_000_000 + idx * 40_000
        m_lines.append(
            _shadow_line(
                idx,
                (float(p_c0[0]), float(p_c0[1]), float(p_c0[2])),
                target_id=12,
                cam0_ts=t_base,
                cam1_ts=t_base + 4_000,
                eval_ts=t_base + 12_000,
                angles=_bracketing_angles(t_base, t_base + 4_000, 5.0, 16.0),
            )
        )
    m_out = _run_cli(["--mode", "shadow", "--explicit-cad-v56", "--target", "12"], m_lines)
    for pb, r in zip(motion_targets_base, m_out):
        g = solve_panel_angles_for_target(pb, cad)
        assert g.ok and r["valid"] is True
        assert r["candidate_yaw_deg"] == pytest.approx(g.yaw_deg, abs=1e-4)
        assert r["candidate_pitch_deg"] == pytest.approx(g.pitch_deg, abs=1e-4)


def test_track_b_freshness_occlusion_recovery_and_fail_closed_gates():
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    p_valid = base_point_to_cam0((40.0, -250.0, 550.0), 8.0, 18.0, cad)
    xyz = (float(p_valid[0]), float(p_valid[1]), float(p_valid[2]))

    stream = [
        # 1. Valid fresh triangulated frame with bracketing angles
        _shadow_line(10, xyz, cam0_ts=1_000_000, cam1_ts=1_005_000, eval_ts=1_015_000, angles=_bracketing_angles(1_000_000, 1_005_000, 8.0, 18.0)),
        # 2. Duplicate frame_seq=10 -> REJECTED (DUPLICATE_FRAME)
        _shadow_line(10, xyz, cam0_ts=1_040_000, cam1_ts=1_045_000, eval_ts=1_055_000, angles=_bracketing_angles(1_040_000, 1_045_000, 8.0, 18.0)),
        # 3. Occlusion: template-filled source=2 -> REJECTED (NOT_STEREO_OBS), no stale hold
        _shadow_line(11, xyz, source=2, cam0_ts=1_080_000, cam1_ts=1_085_000, eval_ts=1_095_000, angles=_bracketing_angles(1_080_000, 1_085_000, 8.0, 18.0)),
        # 4. Occlusion: missing source=0 -> REJECTED (NOT_STEREO_OBS)
        _shadow_line(12, (0.0, 0.0, 0.0), source=0, cam0_ts=1_120_000, cam1_ts=1_125_000, eval_ts=1_135_000, angles=_bracketing_angles(1_120_000, 1_125_000, 8.0, 18.0)),
        # 5. Stale frame (age 200 ms > 120 ms) -> REJECTED (FRAME_STALE)
        _shadow_line(13, xyz, cam0_ts=1_160_000, cam1_ts=1_165_000, eval_ts=1_360_000, angles=_bracketing_angles(1_160_000, 1_165_000, 8.0, 18.0)),
        # 6. Pair skew > 20 ms -> REJECTED (PAIR_SKEW)
        _shadow_line(14, xyz, cam0_ts=1_400_000, cam1_ts=1_430_000, eval_ts=1_440_000, angles=_bracketing_angles(1_400_000, 1_430_000, 8.0, 18.0)),
        # 7. Angle timestamp mismatch (> 35 ms) -> REJECTED (ANGLE_TIME_MISMATCH)
        _shadow_line(15, xyz, cam0_ts=1_500_000, cam1_ts=1_505_000, eval_ts=1_515_000, angles=[(1_450_000, 2, 8.0, 18.0, 1), (1_510_000, 2, 8.0, 18.0, 1)]),
        # 8. Receive-time-only frame timestamp -> REJECTED (RECEIVE_TIME_NOT_EXPOSURE)
        _shadow_line(16, xyz, frame_sem=1, cam0_ts=1_540_000, cam1_ts=1_545_000, eval_ts=1_555_000, angles=_bracketing_angles(1_540_000, 1_545_000, 8.0, 18.0)),
        # 9. Inter-exposure panel rotation (50 deg/s over 5 ms = 0.25 deg > 0.05 deg) -> REJECTED
        _shadow_line(
            17, xyz, cam0_ts=1_605_000, cam1_ts=1_610_000, eval_ts=1_625_000,
            angles=[(1_600_000, 2, 8.0, 18.0, 1), (1_620_000, 2, 9.0, 18.0, 1)],
        ),
        # 10. Wrong target_id (12 while configured for 6) -> REJECTED (INVALID_TARGET)
        _shadow_line(18, xyz, target_id=12, cam0_ts=1_660_000, cam1_ts=1_665_000, eval_ts=1_675_000, angles=_bracketing_angles(1_660_000, 1_665_000, 8.0, 18.0)),
        # 11. Recovery on fresh triangulated frame -> VALID immediately!
        _shadow_line(19, xyz, cam0_ts=1_700_000, cam1_ts=1_705_000, eval_ts=1_715_000, angles=_bracketing_angles(1_700_000, 1_705_000, 8.0, 18.0)),
    ]

    out = _run_cli(["--mode", "shadow", "--explicit-cad-v56", "--target", "6"], stream)
    assert out[0]["valid"] is True
    assert not out[1]["valid"] and "DUPLICATE_FRAME" in out[1]["reject_reasons"] and out[1]["candidate_yaw_deg"] is None
    assert not out[2]["valid"] and "NOT_STEREO_OBS" in out[2]["reject_reasons"] and out[2]["candidate_yaw_deg"] is None
    assert not out[3]["valid"] and "NOT_STEREO_OBS" in out[3]["reject_reasons"]
    assert not out[4]["valid"] and "FRAME_STALE" in out[4]["reject_reasons"]
    assert not out[5]["valid"] and "PAIR_SKEW" in out[5]["reject_reasons"]
    assert not out[6]["valid"] and "ANGLE_TIME_MISMATCH" in out[6]["reject_reasons"]
    assert not out[7]["valid"] and "RECEIVE_TIME_NOT_EXPOSURE" in out[7]["reject_reasons"]
    assert not out[8]["valid"] and "INTER_EXPOSURE_ROT" in out[8]["reject_reasons"]
    assert not out[9]["valid"] and "INVALID_TARGET" in out[9]["reject_reasons"]
    assert out[10]["valid"] is True and out[10]["candidate_yaw_deg"] == pytest.approx(out[0]["candidate_yaw_deg"], abs=1e-6)


def test_track_b_tilted_emitter_and_encoder_zero_offsets():
    raw_dir = np.array([0.03, -0.02, 1.0], dtype=np.float64)
    unit_dir = tuple(float(x) for x in (raw_dir / np.linalg.norm(raw_dir)))
    cad = AssumedCadAssembly(
        pivot_in_base_mm=(0.0, -124.0, 0.0),
        cam0_in_panel_mm=(-27.2, -29.35, 8.4),
        emitter_origin_panel_mm=(0.3, -26.25, 6.0),
        emitter_dir_panel=unit_dir,
    )
    yaw_zero, pitch_zero = 2.5, -1.5
    act_yaw_enc, act_pitch_enc = 12.5, 16.5  # mech = (10.0, 18.0)
    p_base = (55.0, -260.0, 560.0)
    p_c0 = base_point_to_cam0(p_base, act_yaw_enc - yaw_zero, act_pitch_enc - pitch_zero, cad)
    gold = solve_panel_angles_for_target(p_base, cad)
    assert gold.ok and gold.yaw_deg is not None and gold.pitch_deg is not None

    out = _run_cli(
        [
            "--mode", "shadow", "--target", "6",
            "--emitter-dir", f"{unit_dir[0]:.12f}", f"{unit_dir[1]:.12f}", f"{unit_dir[2]:.12f}",
            "--yaw-zero", f"{yaw_zero}", "--pitch-zero", f"{pitch_zero}",
        ],
        [
            _shadow_line(
                1,
                (float(p_c0[0]), float(p_c0[1]), float(p_c0[2])),
                angles=_bracketing_angles(1_010_000, 1_015_000, act_yaw_enc, act_pitch_enc),
            )
        ],
    )[0]
    assert out["valid"] is True
    assert out["candidate_yaw_deg"] == pytest.approx(gold.yaw_deg + yaw_zero, abs=1e-4)
    assert out["candidate_pitch_deg"] == pytest.approx(gold.pitch_deg + pitch_zero, abs=1e-4)
    assert out["aim_residual_mm"] < 1e-6
