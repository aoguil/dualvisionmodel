"""In-memory, motor-only STM32 v1.1 simulator. No hardware transport."""
import math
import struct

from .stm32_bridge import crc8_stm32, pack_stm32_ctrl, parse_stm32_frames


class MotorBoard:
    """Angles in degrees. Dynamics and stop semantics are simulation assumptions."""

    def __init__(self):
        self.angles = (0., 0.)
        self.target = self.angles
        self.enabled = False
        self.buffer = bytearray()
        self.last_good = -math.inf
        self.rejected = 0

    def receive(self, chunk, now):
        self.buffer.extend(chunk)
        while len(self.buffer) >= 12:
            if self.buffer[:4] != b'\xaa\x55\x01\x07':
                del self.buffer[0]
                continue
            frame = self.buffer[:12]
            if crc8_stm32(frame[:-1]) != frame[-1]:
                self.rejected += 1
                del self.buffer[0]
                continue
            del self.buffer[:12]
            red, ir, pitch, yaw, ctl = struct.unpack('<BBhhB', frame[4:-1])
            if red or ir or ctl not in (0, 1) or abs(yaw)>350 or abs(pitch)>200:
                self.enabled = False
                self.rejected += 1
                continue
            self.enabled = bool(ctl)
            self.last_good = now
            self.target = (yaw/10, pitch/10)

    def tick(self, now, dt):
        if now-self.last_good >= .1:
            self.enabled = False
        if self.enabled:
            def move(pos, goal, speed):
                delta = (goal-pos) * (1-math.exp(-dt/.045))
                return pos + max(-speed*dt, min(speed*dt, delta))
            self.angles = tuple(map(move, self.angles, self.target, (65., 42.)))
        raw = b'\xaa\x55\x81\x04' + struct.pack('<hh', *(round(a*10) for a in self.angles))
        return raw + bytes([crc8_stm32(raw)])


class Loopback:
    def __init__(self):
        self.board = MotorBoard()
        self.feedback = None
        self.stamp = None
        self.errors = 0

    def step(self, now, dt, yaw, pitch, enable, fault=''):
        if not all(map(math.isfinite, (yaw, pitch))) or abs(yaw)>35 or abs(pitch)>20:
            yaw = pitch = 0.
            enable = False
        tx = pack_stm32_ctrl(yaw_deg=yaw, pitch_deg=pitch, motor_on=enable,
                             red_on=False, ir_on=False)
        if fault != 'disconnect':
            self.board.receive(tx[:5], now)
            self.board.receive(tx[5:], now)
        rx = self.board.tick(now, dt)
        if fault == 'crc':
            rx = rx[:-1] + bytes([rx[-1]^1])
        if fault == 'disconnect':
            tx = rx = b''
        frames, _, used = parse_stm32_frames(rx)
        if frames and used == len(rx) and frames[0]['cmd']==129 and frames[0]['len']==4:
            self.feedback = (frames[0]['yaw_deg'], frames[0]['pitch_deg'])
            self.stamp = now
        else:
            self.errors += 1
        return tx.hex(' '), rx.hex(' ')
