"""Assemble the v38 mechanical subset using archived transform records."""
import json
from pathlib import Path
import zipfile
import numpy as np
from fusion_joint_model import scene, frames, solve

out=Path('outputs/fusion_twin')
with zipfile.ZipFile(Path.home()/'Desktop/LEDdesign/assembly_base_v3.f3z') as archive:
    graph=json.loads(archive.read('DesignDescription.json'))['designDescription']['designGraphs'][0]
    specs={x['id']-595000:x for x in graph['designObjects']}
    assert specs[748]['version']==38 and specs[761]['version']==31
    model=solve(*(frames(scene(archive,k)) for k in ('624da4','4790f6')))
    raw=scene(archive,"624da4","FusionDesignSegmentType1/BulkStream.dat")

def matrix(end):
    a=np.frombuffer(raw,'<f8',16,end-120).reshape(4,4).copy()
    a[:3,3]*=10
    assert np.allclose(a[3],[0,0,0,1]) and np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-7)
    return a

H=matrix(1705156)
assert np.allclose(H[:3,:3],model['rotation'],atol=1e-6)
assert np.linalg.norm(H[:3,3]-model['pitch']['point'])<.001
assert np.allclose(matrix(1538675)[:3,1],H[:3,0],atol=1e-6)
model.update(headFrame=H.tolist(),sourceVersion='assembly_base_v3 v38 / assembly_head v31',parts=[])
# These part-to-record associations and moving groups are inferred, not solver constraints.
assignments=[
 (749,'base',1732451),(776,'base',1732451),(760,'base',1732451),
 (754,'yaw',570482),(775,'yaw',1538675),(759,'yaw',343790),
 (774,'pitch',1719936),(766,'pitch',1720989),(763,'pitch',1705156),
 (770,'pitch',1705156),(769,'pitch',1705156),(765,'pitch',1719234),
 (767,'pitch',1720638),(773,'pitch',1720287)]
with (out/'mesh.bin').open('wb') as file:
    for key,group,record in assignments:
        body,=json.loads(Path(f'outputs/fusion_twin_source/595{key}.json').read_text())
        xyz=np.array(body['vertices']).reshape(-1,3)*10
        indices=np.array(body['indices'],dtype='<u4')
        assert indices.max()<len(xyz) and len(indices)%3==0
        M=matrix(record)
        v=xyz@M[:3,:3].T+M[:3,3]
        model['parts'].append(dict(id=key,name=specs[key]['friendlyName'],group=group,
            record=record,transform=M.tolist(),size=(np.diff(body['bounds'],axis=0)[0]*10).tolist(),
            offset=file.tell(),vertices=len(v),indices=len(indices)))
        file.write(v.astype('<f4').tobytes())
        file.write(indices.tobytes())
(out/'model.json').write_text(json.dumps(model,indent=2))
