from __future__ import annotations

import pytest

from dualvision.virtual_spot_follow import (
    FollowConfig,
    build_zero_light_manual_payload,
    compute_virtual_axis_aim_step,
)

RAY_ORIGIN = (27.5, 3.1, -2.4)


def test_follow_step_direction_matches_verified_board3_signs():
    cfg = FollowConfig()
    # Target 50 mm RIGHT of optical axis (+X) and 50 mm ABOVE (-Y) at Z=500 mm
    step = compute_virtual_axis_aim_step(
        act_yaw_deg=10.0,
        act_pitch_deg=20.0,
        target_cam0_mm=(RAY_ORIGIN[0] + 50.0, RAY_ORIGIN[1] - 50.0, 500.0),
        ray_origin_cam0_mm=RAY_ORIGIN,
        cfg=cfg,
    )
    assert step.state == "TRACKING"
    assert step.err_yaw_deg is not None and step.err_yaw_deg > 5.0
    assert step.err_pitch_deg is not None and step.err_pitch_deg > 5.0
    # Positive yaw turns RIGHT, positive pitch tilts UP
    assert step.cmd_yaw_deg > 10.0
    assert step.cmd_pitch_deg > 20.0
    # Clamped by max_step_deg
    assert step.cmd_yaw_deg <= 10.0 + cfg.max_step_deg + 1e-6
    assert step.cmd_pitch_deg <= 20.0 + cfg.max_step_deg + 1e-6


def test_follow_step_deadband_suppresses_micro_jitter():
    cfg = FollowConfig(deadband_enter_deg=0.35, deadband_exit_deg=0.55)
    # 1 mm offset at 500 mm is ~0.11 deg -> strictly inside deadband
    step = compute_virtual_axis_aim_step(
        act_yaw_deg=15.0,
        act_pitch_deg=22.0,
        target_cam0_mm=(RAY_ORIGIN[0] + 1.0, RAY_ORIGIN[1] - 1.0, 500.0),
        ray_origin_cam0_mm=RAY_ORIGIN,
        cfg=cfg,
        prev_cmd_yaw_deg=15.0,
        prev_cmd_pitch_deg=22.0,
    )
    assert step.state == "DEADBAND"
    assert step.cmd_yaw_deg == pytest.approx(15.0)
    assert step.cmd_pitch_deg == pytest.approx(22.0)

    # Terminal approach speed: 0.45 deg error takes at least min_step_deg (0.35) without overshooting
    near = compute_virtual_axis_aim_step(
        act_yaw_deg=15.0,
        act_pitch_deg=22.0,
        target_cam0_mm=(RAY_ORIGIN[0] + 4.0, RAY_ORIGIN[1], 500.0),  # ~0.46 deg
        ray_origin_cam0_mm=RAY_ORIGIN,
        cfg=cfg,
        was_in_deadband=False,
    )
    assert near.state == "TRACKING"
    assert 15.34 <= near.cmd_yaw_deg <= 15.47


def test_follow_step_holds_on_missing_target_and_respects_soft_limits():
    cfg = FollowConfig(yaw_min_deg=-55.0, yaw_max_deg=55.0, pitch_min_deg=2.0, pitch_max_deg=42.0)
    hold = compute_virtual_axis_aim_step(
        act_yaw_deg=12.0,
        act_pitch_deg=24.0,
        target_cam0_mm=None,
        ray_origin_cam0_mm=RAY_ORIGIN,
        cfg=cfg,
        prev_cmd_yaw_deg=12.5,
        prev_cmd_pitch_deg=24.5,
    )
    assert hold.state == "HOLDING"
    assert hold.cmd_yaw_deg == pytest.approx(12.5)
    assert hold.cmd_pitch_deg == pytest.approx(24.5)

    # Soft travel limit clamping near upper pitch limit
    clamped = compute_virtual_axis_aim_step(
        act_yaw_deg=54.5,
        act_pitch_deg=41.8,
        target_cam0_mm=(RAY_ORIGIN[0] + 200.0, RAY_ORIGIN[1] - 200.0, 500.0),
        ray_origin_cam0_mm=RAY_ORIGIN,
        cfg=cfg,
    )
    assert clamped.cmd_yaw_deg <= 55.0
    assert clamped.cmd_pitch_deg <= 42.0


def test_zero_light_payload_hardcoded():
    p_on = build_zero_light_manual_payload(active=True, motor_on=True, yaw_deg=12.34, pitch_deg=25.67)
    assert p_on["active"] is True and p_on["motor_on"] is True
    assert p_on["red_on"] is False and p_on["ir_on"] is False
    assert p_on["red_ma"] == 0 and p_on["ir_ma"] == 0

    p_off = build_zero_light_manual_payload(active=False, motor_on=True, yaw_deg=12.34, pitch_deg=25.67)
    assert p_off["active"] is False and p_off["motor_on"] is False
    assert p_off["red_ma"] == 0 and p_off["ir_ma"] == 0
