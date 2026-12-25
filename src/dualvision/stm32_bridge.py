"""Native RV1126B <-> STM32G4 UART v1.1/v1.2 bridge for GM402010 Yaw + Geared 1806 Pitch.

Matches the verified STM32G4 driver-board UART protocol (`/dev/ttyS0 @ 115200`):
  Frame: 0xAA 0x55 | CMD(1) | LEN(1) | PAYLOAD(LEN) | CRC8 (poly=0x07, init=0)
  - CMD 0x01 (RV1126B -> STM32G4):
      LEN=7  (v1.1 duty):    RED_duty(u8), IR_duty(u8), Pitch_x10(i16 LE), Yaw_x10(i16 LE), Ctl(u8)
      LEN=11 (v1.2 current): + RED_mA(u16 LE), IR_mA(u16 LE) with Ctl bit5=1
  - CMD 0x81 (STM32G4 -> RV1126B):
      LEN=4  (v1.1):         Yaw_x10(i16 LE), Pitch_x10(i16 LE)
      LEN=8  (v1.2):         + RED_mA(u16 LE), IR_mA(u16 LE)

Mechanical specialization for the LEDdesign v3 hardware:
  - Yaw axis:   GM402010 direct-drive hollow-shaft BLDC (`±35°` mechanical envelope)
  - Pitch axis: 1806 BLDC with reduction gear (`±20°` mechanical envelope)
    * Supports split-axis max velocity / acceleration limits
    * Supports directional backlash compensation (`pitch_backlash_deg`) on reversals
    * Enforces fail-closed RED+IR OFF on any occlusion, jump, or eye-sphere intrusion
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any

from .gimbal_control import GimbalCommand

FRAME_HDR1 = 0xAA
FRAME_HDR2 = 0x55
CMD_CTRL = 0x01
CMD_STATUS = 0x81
CMD_BATT = 0x82

CTL_BIT_START = 0x01
CTL_BIT_RED = 0x02
CTL_BIT_IR = 0x04
CTL_BIT_RED_IND = 0x08
CTL_BIT_DOSE = 0x10
CTL_BIT_IMA = 0x20

YAW_USER_LIMIT_DEG = 60.0
PITCH_USER_LIMIT_DEG = 60.0
RED_MAX_MA = 1000
IR_MAX_MA = 1500


def crc8_stm32(data: bytes) -> int:
    """CRC-8 poly 0x07, init 0x00 covering [0xAA, 0x55, CMD, LEN, PAYLOAD...]."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


@dataclass(frozen=True)
class DualMotorProfile:
    """Asymmetric axis limits reflecting GM402010 direct-drive Yaw + geared 1806 Pitch."""

    yaw_limits_deg: tuple[float, float] = (-35.0, 35.0)
    pitch_limits_deg: tuple[float, float] = (-20.0, 20.0)
    yaw_max_vel_deg_s: float = 240.0
    pitch_max_vel_deg_s: float = 95.0      # Lower due to 1806 reduction gear
    yaw_max_acc_deg_s2: float = 2400.0
    pitch_max_acc_deg_s2: float = 950.0
    pitch_gear_ratio: float = 4.0          # Placeholder until CAD gear teeth verified
    pitch_backlash_deg: float = 0.0        # Measured bi-directional backlash in degrees
    yaw_sign: float = -1.0                 # Image-right (+X) -> negative user yaw in STM32 convention
    pitch_sign: float = 1.0


class PitchBacklashCompensator:
    """Directional gear-backlash feedforward compensator for the geared 1806 Pitch axis.

    Adds `+0.5 * backlash_deg` when moving in the positive direction and
    `-0.5 * backlash_deg` when moving in the negative direction, with a small
    deadband to prevent micro-chatter around steady targets.
    """

    def __init__(self, backlash_deg: float = 0.0, deadband_deg: float = 0.08) -> None:
        if backlash_deg < 0.0 or not math.isfinite(backlash_deg):
            raise ValueError("backlash_deg must be finite and >= 0")
        self.backlash_deg = float(backlash_deg)
        self.deadband_deg = max(0.0, float(deadband_deg))
        self._last_cmd_deg: float | None = None
        self._direction: int = 0  # +1, -1, or 0 (uninitialized)

    def reset(self) -> None:
        self._last_cmd_deg = None
        self._direction = 0

    def apply(self, target_pitch_deg: float) -> float:
        if self.backlash_deg <= 1e-6:
            self._last_cmd_deg = float(target_pitch_deg)
            return float(target_pitch_deg)
        if self._last_cmd_deg is not None:
            delta = float(target_pitch_deg) - self._last_cmd_deg
            if delta > self.deadband_deg:
                self._direction = 1
            elif delta < -self.deadband_deg:
                self._direction = -1
        self._last_cmd_deg = float(target_pitch_deg)
        return float(target_pitch_deg) + 0.5 * self.backlash_deg * self._direction


def pack_stm32_ctrl(
    *,
    yaw_deg: float,
    pitch_deg: float,
    motor_on: bool,
    red_on: bool,
    ir_on: bool,
    red_duty: int = 0,
    ir_duty: int = 0,
    red_ind: bool = False,
    dose_active: bool = False,
    ima_mode: bool = False,
    red_ma: int = 0,
    ir_ma: int = 0,
) -> bytes:
    """Pack an STM32G4 CMD 0x01 control frame (v1.1 LEN=7 or v1.2 LEN=11)."""
    yaw_clamped = max(-YAW_USER_LIMIT_DEG, min(YAW_USER_LIMIT_DEG, float(yaw_deg)))
    pitch_clamped = max(-PITCH_USER_LIMIT_DEG, min(PITCH_USER_LIMIT_DEG, float(pitch_deg)))
    yaw_x10 = int(round(yaw_clamped * 10.0))
    pitch_x10 = int(round(pitch_clamped * 10.0))
    red_d = max(0, min(100, int(red_duty)))
    ir_d = max(0, min(100, int(ir_duty)))

    ctl = CTL_BIT_START if motor_on else 0
    if red_on:
        ctl |= CTL_BIT_RED
        if red_ind:
            ctl |= CTL_BIT_RED_IND
    if ir_on:
        ctl |= CTL_BIT_IR
    if dose_active:
        ctl |= CTL_BIT_DOSE

    if ima_mode:
        ctl |= CTL_BIT_IMA
        r_ma = max(0, min(RED_MAX_MA, int(red_ma))) if red_on else 0
        i_ma = max(0, min(IR_MAX_MA, int(ir_ma))) if ir_on else 0
        payload = struct.pack("<BBhhBHH", red_d, ir_d, pitch_x10, yaw_x10, ctl, r_ma, i_ma)
    else:
        payload = struct.pack("<BBhhB", red_d, ir_d, pitch_x10, yaw_x10, ctl)

    head = struct.pack("<BBBB", FRAME_HDR1, FRAME_HDR2, CMD_CTRL, len(payload))
    body = head + payload
    return body + bytes([crc8_stm32(body)])


def parse_stm32_frames(rx_buf: bytes) -> tuple[list[dict[str, Any]], bytes, int]:
    """Extract CRC8-verified STM32G4 frames from a byte stream (tolerating interleaved logs)."""
    frames: list[dict[str, Any]] = []
    text = bytearray()
    i = 0
    last = 0
    hdr = bytes([FRAME_HDR1, FRAME_HDR2])
    while True:
        j = rx_buf.find(hdr, i)
        if j < 0 or j + 4 > len(rx_buf):
            break
        cmd = rx_buf[j + 2]
        ln = rx_buf[j + 3]
        total = 4 + ln + 1
        if j + total > len(rx_buf):
            break
        raw = rx_buf[j : j + total]
        if crc8_stm32(raw[:-1]) == raw[-1]:
            text.extend(rx_buf[last:j])
            payload = raw[4:-1]
            parsed: dict[str, Any] = {"cmd": cmd, "len": ln, "raw": raw}
            if cmd == CMD_STATUS and ln in (4, 8):
                yaw_x10, pitch_x10 = struct.unpack_from("<hh", payload, 0)
                parsed["yaw_deg"] = yaw_x10 / 10.0
                parsed["pitch_deg"] = pitch_x10 / 10.0
                if ln == 8:
                    red_ma, ir_ma = struct.unpack_from("<HH", payload, 4)
                    parsed["red_ma"] = red_ma
                    parsed["ir_ma"] = ir_ma
            elif cmd == CMD_BATT and ln == 4:
                vbatt_mv, soc, _ = struct.unpack_from("<HBB", payload, 0)
                parsed["vbatt_mv"] = vbatt_mv
                parsed["soc_pct"] = soc
            frames.append(parsed)
            last = j + total
            i = last
        else:
            i = j + 2
    return frames, bytes(text), last


def command_to_stm32_frame(
    cmd: GimbalCommand,
    *,
    profile: DualMotorProfile | None = None,
    backlash: PitchBacklashCompensator | None = None,
    red_requested: bool = False,
    ir_requested: bool = False,
    red_duty: int = 100,
    ir_duty: int = 100,
    dose_active: bool = False,
    ima_mode: bool = False,
    red_ma: int = 0,
    ir_ma: int = 0,
) -> bytes:
    """Convert a safety-gated `GimbalCommand` into an STM32G4 CMD 0x01 UART frame.

    Safety invariant: whenever `cmd.laser_enable` is False (occlusion, jump, eye-sphere
    slew blanking, interlock unverified, or hold/park), BOTH RED and IR enable bits are
    unconditionally forced OFF (0) regardless of user intent.
    """
    prof = profile or DualMotorProfile()
    yaw_deg = math.degrees(cmd.pan_rad) * prof.yaw_sign
    pitch_deg = math.degrees(cmd.tilt_rad) * prof.pitch_sign
    yaw_deg = max(prof.yaw_limits_deg[0], min(prof.yaw_limits_deg[1], yaw_deg))
    pitch_deg = max(prof.pitch_limits_deg[0], min(prof.pitch_limits_deg[1], pitch_deg))
    if backlash is not None and not cmd.hold:
        pitch_deg = backlash.apply(pitch_deg)
        pitch_deg = max(prof.pitch_limits_deg[0], min(prof.pitch_limits_deg[1], pitch_deg))

    emit_allowed = bool(cmd.laser_enable and not cmd.hold and not cmd.park)
    red_on = bool(emit_allowed and red_requested)
    ir_on = bool(emit_allowed and ir_requested)
    motor_on = not cmd.park

    return pack_stm32_ctrl(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        motor_on=motor_on,
        red_on=red_on,
        ir_on=ir_on,
        red_duty=red_duty if red_on else 0,
        ir_duty=ir_duty if ir_on else 0,
        dose_active=dose_active,
        ima_mode=ima_mode,
        red_ma=red_ma if red_on else 0,
        ir_ma=ir_ma if ir_on else 0,
    )
