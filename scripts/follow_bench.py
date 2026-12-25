"""Local display relay for the RV1126B loopback. Bench is an offline test fixture."""
import subprocess
import select
import sys
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import mimetypes
from pathlib import Path
import secrets

import numpy as np

from dualvision.calibration import CameraIntrinsics
from dualvision.camera_follow import CameraFollowController, CameraFollowConfig, EncoderFeedback
from dualvision.sim_uart import Loopback


class Bench:
    def __init__(self):
        self.link = Loopback()
        K = np.array([[800.,0,480],[0,800.,270],[0,0,1]])
        self.controller = CameraFollowController(*[
            CameraIntrinsics(name,(960,540),K,np.zeros(5),0.) for name in ('cam0','cam1')
        ], config=CameraFollowConfig(yaw_sign=-1))
        self.seq = 0

    def tick(self, x, y, fault=''):
        self.seq += 1
        dt = 1/30
        now = self.seq*dt
        link = self.link
        yaw, pitch = link.board.angles
        err = (x+yaw, y-pitch)
        dx, dy = map(math.radians,err)
        state = dict(seq=self.seq, tracking_state='LOCKED', diag=dict(clean=fault!='hide', face_detected=[fault!='hide']*2),
                     safety=dict(calibration_valid=True))
        for i in (0,1):
            # Parallel synthetic cameras, 44.28 mm apart at 500 mm.
            u = .5 + 800/960*(math.tan(dx)+(1-2*i)*22.14/500)
            v = .5 - 800/540*math.tan(dy)/math.cos(dx)
            nose = dict(u=u,v=v,conf=.95,glare_weight=1.,source='OBSERVED')
            state[f'cam{i}_overlay'] = dict(render_mode='LIVE',points=[None]*6+[nose])
            state[f'cam{i}_face_ok'] = fault != 'hide'
            state[f'cam{i}_occluded'] = fault == 'hide'
        enc = EncoderFeedback(*link.feedback,link.stamp) if link.feedback is not None else None
        cmd = self.controller.step(state,enc,frame_time_s=now,now_s=now)
        target = (cmd.yaw_deg,cmd.pitch_deg) if cmd else link.feedback or (0.,0.)
        tx,rx = link.step(now,dt,*target,cmd is not None,fault)
        actual = link.board.angles
        return dict(seq=self.seq,tx=tx,rx=rx,errors=link.errors,feedback=link.feedback,
                    actual=actual,active=link.board.enabled,goal=[x,y],
                    error=[x+actual[0],y-actual[1]],fault=fault)


root = Path(__file__).resolve().parents[1]/'outputs'
assets = {name:root/'fusion_twin'/name for name in ('three.min.js','mesh.bin','model.json')}
assets.update({'':root/'follow_bench'/'index.html','face.js':root/'follow_review'/'face.js'})
sessions = OrderedDict()


class Board:
    def __init__(self):
        self.proc = subprocess.Popen(
            ['ssh','-T','-oBatchMode=yes','-oStrictHostKeyChecking=yes','-oConnectTimeout=4',
             '-i',str(Path.home()/'.ssh/rv1126b_ed25519'),'root@192.168.10.103',sys.argv[1]],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def tick(self,x,y,fault):
        mode = ('','hide','crc','disconnect').index(fault)
        self.proc.stdin.write(f'{x} {y} {mode}\n'.encode())
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout],[],[],5)[0]:
            raise TimeoutError
        return dict(json.loads(self.proc.stdout.readline()),fault=fault)

    def close(self):
        self.proc.terminate()
        self.proc.wait()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        path = assets.get(self.path[1:])
        if not path:
            return self.send_error(404)
        self.reply(path.read_bytes(),mimetypes.guess_type(path)[0] or 'application/octet-stream')

    def reply(self,data,mime):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        try:
            length = int(self.headers['Content-Length'])
            if self.path != '/step' or not 0<length<=512:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            x,y = map(float,data['target'])
            fault = data['fault']
            if not (abs(x)<=24 and abs(y)<=12 and fault in ('','hide','crc','disconnect')):
                raise ValueError
            key = data.get('id')
            if key not in sessions:
                key = secrets.token_hex(12)
                if len(sessions)>=4:
                    sessions.popitem(last=False)[1].close()
                sessions[key] = Board()
            sessions.move_to_end(key)
        except (ValueError,TypeError,KeyError,OverflowError):
            return self.send_error(400)
        try:
            result = sessions[key].tick(x,y,fault)
        except (OSError,ValueError):
            sessions.pop(key).close()
            return self.send_error(503)
        self.reply(json.dumps(dict(id=key,**result)).encode(),'application/json')


if __name__ == '__main__':
    if len(sys.argv)!=2:
        sys.exit("Pass board path to the follow_loopback executable")
    try:
        HTTPServer(('127.0.0.1',8791),Handler).serve_forever()
    finally:
        for board in sessions.values():
            board.close()
