"""Unit tests for the RV1126B <-> STM32G4 UART v1.1/v1.2 bridge and geared Pitch compensation."""

from __future__ import annotations

import math
import struct

from dualvision.gimbal_control import GimbalCommand
from dualvision.stm32_bridge import (
    CMD_BATT,
    CMD_CTRL,
    CMD_STATUS,
    CTL_BIT_DOSE,
    CTL_BIT_IMA,
    CTL_BIT_IR,
    CTL_BIT_RED,
    CTL_BIT_START,
    DualMotorProfile,
    PitchBacklashCompensator,
    command_to_stm32_frame,
    crc8_stm32,
    pack_stm32_ctrl,
    parse_stm32_frames,
)


def test_stm32_ctrl_v11_and_v12_wire_format_and_crc8():
    # v1.1 duty frame (LEN=7, total 12 bytes)
    f11 = pack_stm32_ctrl(
        yaw_deg=-12.3,
        pitch_deg=8.5,
        motor_on=True,
        red_on=True,
        ir_on=True,
        red_duty=80,
        ir_duty=90,
        dose_active=True,
    )
    assert len(f11) == 12
    assert f11[:4] == bytes([0xAA, 0x55, CMD_CTRL, 7])
    red_d, ir_d, pitch_x10, yaw_x10, ctl = struct.unpack_from("<BBhhB", f11, 4)
    assert (red_d, ir_d, pitch_x10, yaw_x10) == (80, 90, 85, -123)
    assert ctl == (CTL_BIT_START | CTL_BIT_RED | CTL_BIT_IR | CTL_BIT_DOSE)
    assert f11[-1] == crc8_stm32(f11[:-1])

    # v1.2 current-loop frame (LEN=11, total 16 bytes)
    f12 = pack_stm32_ctrl(
        yaw_deg=15.0,
        pitch_deg=-6.0,
        motor_on=True,
        red_on=True,
        ir_on=False,
        ima_mode=True,
        red_ma=750,
        ir_ma=1200,  # ir_on=False must clamp ir_ma to 0!
    )
    assert len(f12) == 16
    assert f12[:4] == bytes([0xAA, 0x55, CMD_CTRL, 11])
    _, _, pitch_x10, yaw_x10, ctl, r_ma, i_ma = struct.unpack_from("<BBhhBHH", f12, 4)
    assert (pitch_x10, yaw_x10, r_ma, i_ma) == (-60, 150, 750, 0)
    assert ctl == (CTL_BIT_START | CTL_BIT_RED | CTL_BIT_IMA)
    assert f12[-1] == crc8_stm32(f12[:-1])


def test_parse_stm32_status_and_battery_with_interleaved_logs():
    body_st = struct.pack("<BBBBhhHH", 0xAA, 0x55, CMD_STATUS, 8, -125, 42, 600, 950)
    f_st = body_st + bytes([crc8_stm32(body_st)])
    body_bt = struct.pack("<BBBBHBB", 0xAA, 0x55, CMD_BATT, 4, 11850, 82, 0)
    f_bt = body_bt + bytes([crc8_stm32(body_bt)])

    stream = b"[STM] boot ok\n" + f_st + b"dbg" + f_bt
    frames, text, consumed = parse_stm32_frames(stream)
    assert consumed == len(stream)
    assert b"[STM] boot ok" in text
    assert len(frames) == 2
    assert frames[0]["cmd"] == CMD_STATUS
    assert frames[0]["yaw_deg"] == -12.5
    assert frames[0]["pitch_deg"] == 4.2
    assert frames[0]["red_ma"] == 600 and frames[0]["ir_ma"] == 950
    assert frames[1]["cmd"] == CMD_BATT
    assert frames[1]["vbatt_mv"] == 11850 and frames[1]["soc_pct"] == 82


def test_command_to_stm32_forces_both_leds_off_on_occlusion_and_compensates_pitch_backlash():
    prof = DualMotorProfile(yaw_limits_deg=(-35.0, 35.0), pitch_limits_deg=(-20.0, 20.0), pitch_backlash_deg=0.8)
    comp = PitchBacklashCompensator(backlash_deg=0.8)

    # First armed command moving pitch upward (+5 -> +10 deg): adds +0.4 deg backlash feedforward
    cmd1 = GimbalCommand(
        seq=1, timestamp_ms=100, pan_rad=math.radians(10.0), tilt_rad=math.radians(5.0),
        pan_vel_rad_s=0.0, tilt_vel_rad_s=0.0, laser_enable=True, hold=False, park=False,
        state="TRACKING_ARMED", blank_reasons=(), min_eye_clearance_mm=20.0,
    )
    _ = command_to_stm32_frame(cmd1, profile=prof, backlash=comp, red_requested=True, ir_requested=True)
    cmd2 = GimbalCommand(
        seq=2, timestamp_ms=116, pan_rad=math.radians(10.0), tilt_rad=math.radians(10.0),
        pan_vel_rad_s=0.0, tilt_vel_rad_s=0.0, laser_enable=True, hold=False, park=False,
        state="TRACKING_ARMED", blank_reasons=(), min_eye_clearance_mm=20.0,
    )
    f_up = command_to_stm32_frame(cmd2, profile=prof, backlash=comp, red_requested=True, ir_requested=True)
    _, _, pitch_up_x10, yaw_x10, ctl_up = struct.unpack_from("<BBhhB", f_up, 4)
    assert pitch_up_x10 == 104  # 10.0 + 0.4 deg gear backlash feedforward
    assert yaw_x10 == -100      # yaw_sign = -1.0
    assert ctl_up & (CTL_BIT_RED | CTL_BIT_IR) == (CTL_BIT_RED | CTL_BIT_IR)

    # Occlusion HOLD command: BOTH RED & IR MUST be forced OFF even though user requested them!
    cmd_occ = GimbalCommand(
        seq=3, timestamp_ms=132, pan_rad=math.radians(10.0), tilt_rad=math.radians(10.0),
        pan_vel_rad_s=0.0, tilt_vel_rad_s=0.0, laser_enable=False, hold=True, park=False,
        state="HOLD_FROZEN", blank_reasons=("STATE_OCCLUDED_SAFE_STOP",), min_eye_clearance_mm=None,
    )
    f_occ = command_to_stm32_frame(cmd_occ, profile=prof, backlash=comp, red_requested=True, ir_requested=True)
    red_d, ir_d, _, _, ctl_occ = struct.unpack_from("<BBhhB", f_occ, 4)
    assert red_d == 0 and ir_d == 0
    assert (ctl_occ & (CTL_BIT_RED | CTL_BIT_IR)) == 0
    assert (ctl_occ & CTL_BIT_START) == CTL_BIT_START  # motor stays energized in HOLD
