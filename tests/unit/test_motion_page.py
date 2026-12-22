"""Offline checks for the board motion page. No camera or HTTP server required."""
from pathlib import Path
import re
import shutil
import subprocess

import pytest


PAGE = Path(__file__).resolve().parents[2] / "edge/dualvisiond/motion/index.html"


def test_motion_template_contract():
    html = PAGE.read_text(encoding="utf-8")
    assert html.count("<!--METRICS-->") == html.count("<!--RECORDER-->") == 1
    assert html.index("<!--METRICS-->") < html.index("<!--RECORDER-->") < html.index("<script>")
    assert 'href="/"' in html and 'id="recorder"' in html
    assert html.count('width="640" height="360"') == 2
    assert html.index('id="cam1"') < html.index('id="cam0"')
    assert "https:" not in html and "http:" not in html
    assert "POST" not in html and "/api/aa55" not in html


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for offline JS checks")
def test_motion_poll_and_render():
    html = PAGE.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    harness = r"""
const assert = require('node:assert/strict');
const elements = new Map(), pushed = [], requests = [], timers = [];
let now = 10000, expire, status, frame = 10, calls = 0;
Date.now = () => now;
global.setInterval = fn => { expire = fn; };
global.setTimeout = (fn,ms) => { if(ms<2000) timers.push(fn); };
global.clearTimeout = () => {};
function element(id) {
  const arcs = [];
  const ctx = new Proxy({
    arc(x,y,r){ arcs.push([x,y,r]); },
    clearRect(){ arcs.length = 0; }
  }, {get:(obj,k) => obj[k] || (() => {})});
  return {id, dataset:{}, arcs, width:640, height:360, clientWidth:220, clientHeight:68,
          getContext:()=>ctx, appendChild(){}, setAttribute(){}};
}
const get = id => {
  if(!elements.has(id)) elements.set(id,element(id));
  return elements.get(id);
};
global.document = {getElementById:get, createElement:element};
global.window = {
  addEventListener(){},
  MotionRecorder:{mount(el,canvases){
    assert.equal(el.id,'recorder');
    assert.deepEqual(canvases.map(c=>c.id),['cam0','cam1']);
    return {push:s=>pushed.push(s)};
  }},
  MotionMetrics:{sample(s){ calls++; return s.metrics; },summarize(a){return {frames:a.length};}}
};
const sample = seq => ({
  seq, metrics:{seq,t:seq*100,x:0,y:2,z:500,yaw:null,pitch:0,roll:1,count:12,rms:0,skew:1,fps:20},
  cam0_face_ok:true,cam0_size:[1280,720],cam0_uv:[[640,360],[0,0],[null,2]],cam0_conf:[1,0,1],
  cam1_face_ok:false,cam1_size:[640,360],cam1_uv:[[2,3]],cam1_conf:[1]
});
status = sample(10);
status.aa55={link_ok:true,cmd_yaw_deg:80,act_yaw_deg:-82.5,cmd_pitch_deg:1,act_pitch_deg:1};
global.createImageBitmap = async () => ({close(){}});
global.fetch = async (url,opts) => {
  requests.push([url,opts.method || 'GET']);
  return {ok:true, json:async()=>status, blob:async()=>({}),
          headers:{get:k=>k==='X-DV-Seq'?String(frame):null}};
};
const drain = () => new Promise(resolve=>setImmediate(resolve));
async function tick(){
  const batch = timers.splice(0);
  assert.equal(batch.length,3);
  batch.forEach(fn=>fn()); await drain();
}
"""
    checks = r"""
(async()=>{
  await drain();
  assert.equal(get('yaw-margin').textContent,'超出跟随范围 2.5°');
  assert.ok(get('stm-act').textContent.includes('-82.5°'));
  assert.deepEqual(requests,[['/api/status','GET'],['/api/preview/cam0','GET'],['/api/preview/cam1','GET']]);
  assert.equal(pushed[0],status);
  assert.equal(get('x').textContent,'0.0');
  assert.equal(get('yaw').textContent,'—');
  assert.equal(get('rms').textContent,'0.00');
  assert.deepEqual(get('cam0').arcs,[[320,180,3]]);
  assert.deepEqual(get('cam1').arcs,[]);
  frame=11; await tick();
  assert.equal(calls,1);
  assert.deepEqual(get('cam0').arcs,[]);
  status=sample(11); await tick();
  assert.deepEqual(get('cam0').arcs,[[320,180,3]]);
  assert.equal(pushed.length,2);
  get('pause').onclick();
  status=sample(12); frame=12;
  const before=requests.length;
  await tick();
  assert.equal(requests.length,before);
  assert.equal(pushed.length,2);
  get('pause').onclick(); await tick();
  assert.equal(pushed[2],status);
  now+=2500; expire(); await tick();
  assert.deepEqual(get('cam0').arcs,[]);
  assert.equal(get('x').textContent,'—');
  assert.equal(pushed.length,3);
  status=sample(1); frame=1; await tick();
  assert.equal(pushed[3],status);
  assert.equal(get('frame').textContent,'帧 1');
  for(const [seq,on,yaw] of [[2,true,49],[3,false,48],[4,false,39],[5,true,40]]) {
    status={...sample(seq),timestamp_us:seq*50000,track_state:'SEARCHING',
      aa55:{link_ok:true,motor_on:on,act_yaw_deg:yaw}};
    await tick();
  }
  assert.match(get('off-log').textContent,/帧 3 · 仅 CAM0 · SEARCHING · Yaw 48.0° → 39.0° · 100 ms · 已恢复/);
  get('pause').onclick(); get('pause').onclick();
  status={...sample(6),timestamp_us:300000,aa55:{link_ok:true,motor_on:false}};
  await tick();
  assert.equal(get('off-count').textContent,'本页捕获 1 次失能');
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
    subprocess.run(["node", "-"], input=harness + script + checks, text=True, check=True, timeout=10)
