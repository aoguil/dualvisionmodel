"""Recover a linkage from the saved Fusion joint graphics, not the solver definitions."""
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import zipfile

import numpy as np


def scene(archive, prefix, suffix="/DefaultScene/world"):
    member, = [n for n in archive.namelist() if n.startswith(prefix) and n.endswith('.f3d')]
    with zipfile.ZipFile(io.BytesIO(archive.read(member))) as doc:
        info, = [i for i in doc.infolist() if i.filename.endswith(suffix)]
        if info.compress_type != 93:
            return doc.read(info)
        f = doc.fp
        f.seek(info.header_offset + 26)
        f.read(sum(struct.unpack('<HH', f.read(4))))
        data = subprocess.check_output(['zstd', '-dq'], input=f.read(info.compress_size))
        if zipfile.crc32(data) != info.CRC:
            raise ValueError('Corrupt scene')
        return data


def frames(data):
    result = []
    last = None
    for match in re.finditer(rb'(?:[a-zA-Z]\0){5,}', data):
        name = match.group().decode('utf-16le')
        if name == 'TransformAttribute':
            last = np.frombuffer(data, '<f4', 16, match.end()+5).reshape(4, 4).T.astype(float)
        if name == 'JointClientType':
            if last is None or not np.allclose(last[:3,:3].T @ last[:3,:3], np.eye(3), atol=1e-5):
                raise ValueError('Unknown joint graphics format')
            last[:3,3] *= 10
            result.append(dict(offset=match.start(), matrix=last.tolist()))
        if name.endswith('ClientType'):
            last = None
    return result


def solve(base, head):
    def xyz(rows):
        return np.array([row['matrix'] for row in rows])[:,:3,3]
    b, h = xyz(base), xyz(head)
    # Matched axial seats and housing corners, specific to this saved revision.
    if len(b)!=43 or len(h)!=24 or base[21]['offset']!=305682:
        raise ValueError('Recheck correspondence for this revision')
    local = h[[4,5,8,9]]
    world = b[[21,22,25,26]]
    u, _, vt = np.linalg.svd((local-local.mean(0)).T @ (world-world.mean(0)))
    R = vt.T @ u.T
    if np.linalg.det(R)<0:
        vt[-1] *= -1
        R = vt.T @ u.T
    p = world.mean(0)-R @ local.mean(0)
    dist = np.linalg.norm((h @ R.T+p)[:,None]-b,axis=2)
    matches = np.argwhere(dist<0.01)
    print("Joint graphics matched", len(matches))
    if len(matches)<9 or len(set(matches[:,1]))!=len(matches):
        raise ValueError('Insufficient matching frames')
    yaw = b[7]-b[6]
    yaw /= np.linalg.norm(yaw)
    pitch = R[:,0]
    normal = np.cross(yaw,pitch)
    return dict(unit='mm',source='assembly_base_v3.f3z / OGS JointClientType',
                status='Derived from graphics. No verified joint limits or encoder zero.',
                base=base, head=head, pairs=matches.tolist(),
                maxError=float(dist[tuple(matches.T)].max()), rotation=R.tolist(),
                yaw=dict(point=b[6].tolist(),axis=yaw.tolist()),
                pitch=dict(point=p.tolist(),axis=pitch.tolist()),
                axisGap=abs(float((p-b[6]) @ normal/np.linalg.norm(normal))))


