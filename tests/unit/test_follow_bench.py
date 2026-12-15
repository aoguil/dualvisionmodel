import os
import select
import sys

import pytest

from scripts.follow_bench import Bench
from dualvision.sim_uart import MotorBoard
from dualvision.stm32_bridge import pack_stm32_ctrl, parse_stm32_frames


@pytest.mark.parametrize("goal", [(12,6),(-10,-4),(0,0)])
def test_closed_loop(goal):
    b = Bench()
    for _ in range(90):
        s = b.tick(*goal)
        tx = bytes.fromhex(s['tx'])
        assert tx[4:6] == bytes(2) and tx[10] in (0,1)
    assert s['active'] and max(map(abs,s['error'])) < .6
    assert s['errors'] == 0


@pytest.mark.parametrize("fault", ["hide","crc","disconnect"])
def test_stop_and_reacquire(fault):
    b = Bench()
    for _ in range(12):
        s = b.tick(12,4)
    assert s['active']
    for i in range(8):
        s = b.tick(12,4,fault)
        if fault == "hide" or i>=4:
            assert not s['active']
    pos = s['actual']
    for _ in range(10):
        assert b.tick(-8,2,fault)['actual'] == pos
    for _ in range(2):
        assert not b.tick(-8,2)['active']
    for _ in range(90):
        s = b.tick(-8,2)
    assert s['active'] and max(map(abs,s['error']))<.6


@pytest.mark.skipif(sys.platform=='win32', reason="POSIX pseudo terminal")
def test_uart_pty():
    import tty
    master, slave = os.openpty()
    def read(fd, count):
        data = b''
        while len(data)<count:
            assert select.select([fd],[],[],1)[0]
            chunk = os.read(fd,count-len(data))
            assert chunk
            data += chunk
        return data
    try:
        tty.setraw(slave)
        b = MotorBoard()
        tx = pack_stm32_ctrl(yaw_deg=-4,pitch_deg=2,motor_on=True,red_on=False,ir_on=False)
        os.write(slave,b'noise'+tx[:-1]+bytes([tx[-1]^1])+tx)
        b.receive(read(master,19),0.)
        assert not b.enabled
        b.receive(read(master,10),0.)
        assert b.enabled and b.target == (-4,2) and b.rejected==1
        os.write(master,b.tick(.03,.03))
        frames,_,used = parse_stm32_frames(read(slave,9))
        assert used==9 and frames[0]['yaw_deg']<0<frames[0]['pitch_deg']
        b.tick(.12,.03)
        assert not b.enabled
    finally:
        os.close(master)
        os.close(slave)
