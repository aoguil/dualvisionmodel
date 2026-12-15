"""Offline tests for the browser motion recorder module.

These tests do not touch hardware or the network. They check the static contract
of ``edge/dualvisiond/motion/recorder.js`` and execute it in Node with a small
fake DOM / canvas / MediaRecorder harness.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
RECORDER = ROOT / "edge" / "dualvisiond" / "motion" / "recorder.js"
NODE = shutil.which("node")


def test_recorder_static_contract():
    text = RECORDER.read_text(encoding="utf-8")

    assert "window.MotionRecorder" in text
    assert "function mount" in text
    assert "push: push" in text
    assert "destroy: destroy" in text
    assert "MediaRecorder" in text
    assert "captureStream" in text
    assert "URL.createObjectURL" in text
    assert "revokeObjectURL" in text
    assert "video/mp4" in text and "video/webm" in text
    assert "开始录像" in text
    assert "停止录像" in text
    assert "下载视频" in text
    assert "下载状态 JSON" in text
    assert "导入本地视频" in text
    assert "标清预览录像" in text
    assert "非原始同步数据" in text
    assert "不上传" in text
    assert "maxVideoBytes" in text
    assert "maxStatusBytes" in text
    assert "maxSamples" in text
    assert "pagehide" in text
    assert "clearInterval" in text and "clearTimeout" in text

    lowered = text.lower()
    for forbidden in (
        "http://",
        "https://",
        "//cdn",
        "fetch(",
        "xmlhttprequest",
        "websocket",
        "sendbeacon",
        "navigator.sendbeacon",
        "import(",
    ):
        assert forbidden not in lowered, f"recorder.js must stay offline/self-contained: {forbidden}"

    if NODE is not None:
        subprocess.run([NODE, "--check", str(RECORDER)], check=True, capture_output=True, text=True)


HARNESS = r"""
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const code = fs.readFileSync(process.argv[2], 'utf8');

function makeTimers() {
  let nextId = 1;
  const intervals = new Map();
  const timeouts = new Map();
  return {
    setInterval(fn, ms) {
      const id = nextId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearInterval(id) { intervals.delete(id); },
    setTimeout(fn, ms) {
      const id = nextId++;
      timeouts.set(id, { fn, ms });
      return id;
    },
    clearTimeout(id) { timeouts.delete(id); },
    tickIntervals() {
      for (const entry of Array.from(intervals.entries())) {
        entry[1].fn();
      }
    },
    runTimeouts() {
      for (const entry of Array.from(timeouts.entries())) {
        timeouts.delete(entry[0]);
        entry[1].fn();
      }
    },
    counts() { return { intervals: intervals.size, timeouts: timeouts.size }; }
  };
}

function makeCtx() {
  const calls = [];
  return {
    calls,
    fillStyle: '',
    font: '',
    textAlign: '',
    textBaseline: '',
    fillRect: function () { calls.push(['fillRect'].concat(Array.from(arguments))); },
    drawImage: function () { calls.push(['drawImage'].concat(Array.from(arguments))); },
    fillText: function () { calls.push(['fillText'].concat(Array.from(arguments))); }
  };
}

class FakeElement {
  constructor(tag, doc) {
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.style = {};
    this.className = '';
    this.textContent = '';
    this.hidden = false;
    this.disabled = false;
    this.listeners = Object.create(null);
    this._env = doc && doc._env;
  }
  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    child.parentNode = null;
    return child;
  }
  setAttribute(k, v) {
    this.attributes[k] = String(v);
    if (k === 'id') this.id = String(v);
  }
  getAttribute(k) {
    return Object.prototype.hasOwnProperty.call(this.attributes, k) ? this.attributes[k] : null;
  }
  removeAttribute(k) {
    delete this.attributes[k];
    if (k === 'src') this.src = '';
  }
  addEventListener(type, fn) {
    (this.listeners[type] || (this.listeners[type] = [])).push(fn);
  }
  removeEventListener(type, fn) {
    if (this.listeners[type]) {
      this.listeners[type] = this.listeners[type].filter((f) => f !== fn);
    }
  }
  dispatch(type, ev) {
    const event = ev || { type: type, target: this };
    for (const fn of (this.listeners[type] || []).slice()) fn(event);
  }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'A' && this._env) {
      this._env.downloads.push({ href: this.href, download: this.download });
    }
    this.dispatch('click', { type: 'click', target: this });
  }
  pause() { this.paused = (this.paused || 0) + 1; }
  load() { this.loaded = (this.loaded || 0) + 1; }
}

class FakeCanvas extends FakeElement {
  constructor(doc) {
    super('canvas', doc);
    this.width = 0;
    this.height = 0;
    this._ctx = null;
    this._captureCalls = [];
    this._trackStopCount = 0;
    this._requestFrameCount = 0;
  }
  getContext(kind) {
    if (kind !== '2d') return null;
    if (!this._ctx) this._ctx = makeCtx();
    return this._ctx;
  }
  captureStream(fps) {
    if (this._env && this._env.captureStreamThrows) throw new Error('captureStream denied');
    this._captureCalls.push(fps);
    const self = this;
    const track = {
      stop() { self._trackStopCount++; },
      requestFrame() { self._requestFrameCount++; }
    };
    const stream = {
      getTracks() { return [track]; },
      getVideoTracks() { return [track]; }
    };
    if (this._env) this._env.streams.push(stream);
    return stream;
  }
}

function makeDocument(env) {
  const doc = { _env: env, body: null, documentElement: null };
  doc.createElement = function (tag) {
    tag = String(tag).toLowerCase();
    if (tag === 'canvas') return new FakeCanvas(doc);
    return new FakeElement(tag, doc);
  };
  doc.body = new FakeElement('body', doc);
  doc.documentElement = doc.body;
  return doc;
}

function makeURL(env) {
  let next = 1;
  const created = [];
  const revoked = [];
  env.urls = { created: created, revoked: revoked };
  return {
    createObjectURL(blob) {
      const url = 'blob:fake-' + (next++);
      created.push({ url: url, blob: blob, size: blob && blob.size, type: blob && blob.type });
      return url;
    },
    revokeObjectURL(url) { revoked.push(url); }
  };
}

function makeMediaRecorder(env) {
  class FakeMediaRecorder {
    static isTypeSupported(mime) {
      return env.supportedMimes.indexOf(mime) >= 0;
    }
    constructor(stream, options) {
      if (env.mediaRecorderCtorThrows) throw new Error('constructor failed');
      this.stream = stream;
      this.options = options || {};
      this.mimeType = (options && options.mimeType) || env.defaultMime || 'video/webm';
      this.state = 'inactive';
      this.ondataavailable = null;
      this.onstop = null;
      this.onerror = null;
      env.recorders.push(this);
    }
    start(timeslice) {
      if (env.mediaRecorderStartThrows) throw new Error('start failed');
      this.state = 'recording';
      this.timeslice = timeslice;
    }
    emitData(size) {
      const data = new Blob([new Uint8Array(Math.max(0, size))], { type: this.mimeType });
      if (typeof this.ondataavailable === 'function') {
        this.ondataavailable({ data: data });
      }
    }
    stop() {
      if (this.state === 'inactive') return;
      this.state = 'inactive';
      const finalSize = typeof env.stopChunkSize === 'number' ? env.stopChunkSize : 16;
      if (finalSize > 0) this.emitData(finalSize);
      if (typeof this.onstop === 'function') this.onstop({});
    }
  }
  return FakeMediaRecorder;
}

function makeEnv(options) {
  options = options || {};
  const env = {
    clock: 0,
    recorders: [],
    streams: [],
    downloads: [],
    windowListeners: Object.create(null),
    supportedMimes: options.supportedMimes || ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'],
    stopChunkSize: options.stopChunkSize,
    captureStreamThrows: !!options.captureStreamThrows,
    mediaRecorderCtorThrows: !!options.mediaRecorderCtorThrows,
    mediaRecorderStartThrows: !!options.mediaRecorderStartThrows,
    defaultMime: options.defaultMime
  };
  env.timers = makeTimers();
  const doc = makeDocument(env);
  const container = doc.createElement('div');
  const c0 = doc.createElement('canvas');
  c0.width = 640;
  c0.height = 360;
  const c1 = doc.createElement('canvas');
  c1.width = 640;
  c1.height = 360;
  container.appendChild(c0);
  container.appendChild(c1);
  const URL = options.noURL ? undefined : makeURL(env);
  const MR = options.noMediaRecorder ? undefined : makeMediaRecorder(env);
  const sandbox = {
    console: console,
    document: doc,
    performance: { now: () => env.clock },
    Blob: options.noBlob ? undefined : Blob,
    URL: URL,
    MediaRecorder: MR,
    setTimeout: env.timers.setTimeout,
    clearTimeout: env.timers.clearTimeout,
    setInterval: env.timers.setInterval,
    clearInterval: env.timers.clearInterval,
    addEventListener: function (type, fn) {
      (env.windowListeners[type] || (env.windowListeners[type] = [])).push(fn);
    },
    removeEventListener: function (type, fn) {
      if (env.windowListeners[type]) {
        env.windowListeners[type] = env.windowListeners[type].filter((f) => f !== fn);
      }
    }
  };
  const context = vm.createContext(sandbox);
  context.window = context;
  context.globalThis = context;
  vm.runInContext(code, context, { filename: 'recorder.js' });
  return { env: env, context: context, doc: doc, container: container, c0: c0, c1: c1 };
}

function walk(node, fn) {
  if (!node) return;
  fn(node);
  for (const child of (node.children || [])) walk(child, fn);
}

function findAll(root, pred) {
  const out = [];
  walk(root, (e) => { if (pred(e)) out.push(e); });
  return out;
}

function byAction(root, action) {
  return findAll(root, (e) => e.getAttribute && e.getAttribute('data-action') === action)[0];
}

function byClass(root, cls) {
  return findAll(root, (e) => typeof e.className === 'string' &&
    e.className.split(/\s+/).indexOf(cls) >= 0)[0];
}

function byTag(root, tag) {
  return findAll(root, (e) => e.tagName === tag.toUpperCase())[0];
}

function mount(envPack, options) {
  return envPack.context.MotionRecorder.mount(envPack.container, [envPack.c0, envPack.c1], options);
}

function status(seq) {
  return {
    seq: seq,
    timestamp_us: 1000000 + seq * 33333,
    fps: 30,
    sync_delta_ms: 1.25,
    track_state: 'LOCKED',
    cam0_face_ok: true,
    cam1_face_ok: true,
    safety: { cutoff_laser: false },
    target: { valid: true },
    head_pose: { valid: true, yaw_deg: 1.5, pitch_deg: -2.0, roll_deg: 0.0 }
  };
}

function blobRecordFor(env, url) {
  return env.urls.created.find((x) => x.url === url);
}

async function scenarioNormal() {
  const p = makeEnv();
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  assert.ok(root, 'root UI created');
  const style = byTag(root, 'style');
  assert.ok(style.textContent.indexOf('.dv-motion-root') >= 0);
  assert.ok(style.textContent.indexOf('http') < 0);
  const startBtn = byAction(root, 'start');
  const stopBtn = byAction(root, 'stop');
  const dlVideoBtn = byAction(root, 'download-video');
  const dlJsonBtn = byAction(root, 'download-json');
  const importInput = byAction(root, 'import-video');
  const videoEl = byTag(root, 'video');
  const timerEl = byClass(root, 'dv-motion-timer');
  const telemetryEl = byClass(root, 'dv-motion-telemetry');
  const statusEl = byClass(root, 'dv-motion-status');
  const noteEl = byClass(root, 'dv-motion-note');
  assert.equal(startBtn.textContent, '开始录像');
  assert.equal(stopBtn.textContent, '停止录像');
  assert.equal(stopBtn.disabled, true);
  assert.equal(dlVideoBtn.disabled, true);
  assert.equal(dlJsonBtn.disabled, true);
  assert.equal(importInput.getAttribute('accept'), 'video/*');
  assert.ok(noteEl.textContent.indexOf('非原始同步数据') >= 0);
  assert.equal(videoEl.hidden, true);

  api.push(status(1));
  assert.ok(telemetryEl.textContent.indexOf('seq 1') >= 0);
  assert.ok(telemetryEl.textContent.indexOf('LOCKED') >= 0);
  assert.equal(api.getState().sampleCount, 0);

  startBtn.click();
  assert.equal(api.getState().recording, true);
  assert.equal(startBtn.disabled, true);
  assert.equal(stopBtn.disabled, false);
  assert.equal(p.env.recorders.length, 1);
  const rec = p.env.recorders[0];
  assert.equal(rec.options.mimeType, 'video/webm;codecs=vp9');
  assert.equal(p.env.recorders[0].timeslice, 1000);
  const composite = byClass(root, 'dv-motion-composite');
  assert.deepEqual(composite._captureCalls, [15]);
  const drawCalls = composite._ctx.calls.filter((c) => c[0] === 'drawImage');
  assert.equal(drawCalls.length, 2);
  assert.equal(drawCalls[0][1], p.c0);
  assert.equal(drawCalls[1][1], p.c1);
  assert.equal(drawCalls[0][6], 640);
  assert.equal(drawCalls[1][6], 0);
  assert.equal(drawCalls[0][8], 640);
  assert.equal(drawCalls[0][9], 360);
  assert.ok(byClass(root, 'dv-motion-badge').textContent.indexOf('录像中') >= 0);
  assert.ok(statusEl.textContent.indexOf('标清预览') >= 0);

  p.env.clock = 1250;
  p.env.timers.tickIntervals();
  assert.equal(timerEl.textContent, '00:01.2');

  api.push(status(2));
  api.push(status(3));
  assert.equal(api.getState().sampleCount, 2);
  rec.emitData(100);
  assert.equal(api.getState().videoBytes, 100);
  stopBtn.click();

  assert.equal(api.getState().recording, false);
  assert.equal(api.getState().finalized, true);
  assert.equal(api.getState().videoAvailable, true);
  assert.equal(api.getState().videoBytes, 116);
  assert.equal(composite._trackStopCount, 1);
  assert.equal(dlVideoBtn.disabled, false);
  assert.equal(dlJsonBtn.disabled, false);
  assert.equal(videoEl.hidden, false);
  assert.ok(videoEl.src.indexOf('blob:fake-') === 0);
  assert.ok(byClass(root, 'dv-motion-badge').textContent.indexOf('已保存') >= 0);
  assert.equal(p.env.timers.counts().intervals, 0);

  dlJsonBtn.click();
  const jsonDl = p.env.downloads[p.env.downloads.length - 1];
  assert.ok(/^dualvision-motion-status-\d{8}-\d{6}\.json$/.test(jsonDl.download));
  const jsonRec = blobRecordFor(p.env, jsonDl.href);
  assert.ok(jsonRec && jsonRec.blob);
  const payload = JSON.parse(await jsonRec.blob.text());
  assert.equal(payload.format, 'dualvision-motion-status');
  assert.equal(payload.preview_only, true);
  assert.ok(payload.note.indexOf('非原始同步数据') >= 0);
  assert.equal(payload.samples.length, 2);
  assert.equal(payload.samples[0].status.seq, 2);
  assert.equal(payload.samples[1].status.seq, 3);
  assert.equal(typeof payload.samples[0].t_rel_ms, 'number');
  assert.equal(typeof payload.samples[0].wall_ms, 'number');
  assert.equal(payload.video.available, true);
  assert.ok(payload.video.mime.indexOf('webm') >= 0);
  assert.equal(payload.video.width, 1280);
  assert.equal(payload.video.height, 360);
  assert.equal(payload.video.fps, 15);
  assert.equal(payload.video.bytes, 116);
  assert.equal(payload.limits.max_samples, 3600);

  dlVideoBtn.click();
  const videoDl = p.env.downloads[p.env.downloads.length - 1];
  assert.ok(/^dualvision-motion-preview-\d{8}-\d{6}\.webm$/.test(videoDl.download));
  const videoRec = blobRecordFor(p.env, videoDl.href);
  assert.ok(videoRec && videoRec.blob);
  assert.equal(videoRec.size, 116);
  assert.ok(videoRec.type.indexOf('webm') >= 0);

  // Imported local video playback replaces the recorded playback URL.
  const recordedUrl = videoEl.src;
  importInput.files = [{ size: 123, type: 'video/mp4', name: 'local.mp4' }];
  importInput.dispatch('change', { target: importInput });
  assert.notEqual(videoEl.src, recordedUrl);
  assert.ok(p.env.urls.revoked.indexOf(recordedUrl) >= 0);
  assert.ok(statusEl.textContent.indexOf('本地视频已加载') >= 0);
  assert.equal(importInput.value, '');

  // Oversized import is rejected and does not replace playback.
  const beforeOversize = videoEl.src;
  importInput.files = [{ size: 200 * 1024 * 1024, type: 'video/mp4', name: 'huge.mp4' }];
  importInput.dispatch('change', { target: importInput });
  assert.equal(videoEl.src, beforeOversize);
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('超过上限') >= 0);

  api.destroy();
  assert.equal(root.parentNode, null);
  assert.ok(p.container.children.indexOf(p.c0) >= 0);
  assert.ok(p.container.children.indexOf(p.c1) >= 0);
  assert.equal(p.container.__dvMotionRecorder, undefined);
  assert.equal(p.env.urls.revoked.length, p.env.urls.created.length);
  assert.equal(p.env.timers.counts().intervals, 0);
  assert.equal(p.env.timers.counts().timeouts, 0);
  assert.equal(p.env.windowListeners.pagehide.length, 0);
  assert.equal(p.env.windowListeners.beforeunload.length, 0);
  assert.equal(api.push(status(9)), false);
}

function scenarioSafariMime() {
  const p = makeEnv({ supportedMimes: ['video/mp4;codecs=avc1.42E01E'] });
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  assert.equal(p.env.recorders.length, 1);
  assert.equal(p.env.recorders[0].options.mimeType, 'video/mp4;codecs=avc1.42E01E');
  byAction(root, 'stop').click();
  assert.equal(api.getState().videoMime, 'video/mp4;codecs=avc1.42E01E');
  byAction(root, 'download-video').click();
  const dl = p.env.downloads[p.env.downloads.length - 1];
  assert.ok(/\.mp4$/.test(dl.download));
  const rec = blobRecordFor(p.env, dl.href);
  assert.ok(rec.type.indexOf('mp4') >= 0);
  api.destroy();
}

function scenarioNoMediaRecorder() {
  const p = makeEnv({ noMediaRecorder: true });
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  const warningEl = byClass(root, 'dv-motion-warning');
  byAction(root, 'start').click();
  assert.equal(api.getState().recording, true);
  assert.equal(api.getState().videoState, 'unavailable');
  assert.equal(warningEl.hidden, false);
  assert.ok(warningEl.textContent.indexOf('不支持画布录像') >= 0);
  api.push(status(4));
  byAction(root, 'stop').click();
  assert.equal(api.getState().finalized, true);
  assert.equal(api.getState().videoAvailable, false);
  assert.equal(byAction(root, 'download-video').disabled, true);
  assert.equal(byAction(root, 'download-json').disabled, false);
  byAction(root, 'download-json').click();
  const dl = p.env.downloads[p.env.downloads.length - 1];
  const rec = blobRecordFor(p.env, dl.href);
  assert.ok(rec && rec.blob);
  api.destroy();
}

function scenarioStartThrows() {
  const p = makeEnv({ mediaRecorderStartThrows: true });
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  assert.equal(api.getState().recording, true);
  assert.equal(api.getState().videoState, 'failed');
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('视频录像启动失败') >= 0);
  assert.equal(p.c0._trackStopCount, 0); // source canvases are not captured streams
  // The capture stream belongs to the composite canvas, not the source canvases.
  const composite = byClass(root, 'dv-motion-composite');
  assert.equal(composite._trackStopCount, 1);
  api.push(status(5));
  byAction(root, 'stop').click();
  assert.equal(api.getState().videoAvailable, false);
  assert.equal(byAction(root, 'download-json').disabled, false);
  api.destroy();
}

function scenarioVideoMemoryLimit() {
  const p = makeEnv({ stopChunkSize: 0 });
  const api = mount(p, { maxVideoBytes: 100 });
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  const rec = p.env.recorders[0];
  rec.emitData(60);
  assert.equal(api.getState().videoBytes, 60);
  rec.emitData(60);
  assert.equal(api.getState().recording, false);
  assert.equal(api.getState().finalized, true);
  assert.equal(api.getState().videoBytes, 60);
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('内存上限') >= 0);
  assert.equal(byAction(root, 'download-video').disabled, false);
  assert.equal(byAction(root, 'download-json').disabled, false);
  api.destroy();
}

function scenarioSampleMemoryLimit() {
  const p = makeEnv();
  const api = mount(p, { maxSamples: 2 });
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  api.push(status(1));
  api.push(status(2));
  api.push(status(3));
  assert.equal(api.getState().recording, false);
  assert.equal(api.getState().finalized, true);
  assert.equal(api.getState().sampleCount, 2);
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('状态样本达到上限') >= 0);
  api.destroy();
}

function scenarioStatusBytesLimit() {
  const p = makeEnv();
  const api = mount(p, { maxStatusBytes: 64 });
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  api.push(status(1));
  assert.equal(api.getState().recording, false);
  assert.equal(api.getState().sampleCount, 0);
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('状态 JSON 达到内存上限') >= 0);
  api.destroy();
}

function scenarioCaptureStreamThrows() {
  const p = makeEnv({ captureStreamThrows: true });
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  assert.equal(api.getState().recording, true);
  assert.equal(api.getState().videoState, 'failed');
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('视频录像启动失败') >= 0);
  api.push(status(7));
  byAction(root, 'stop').click();
  assert.equal(api.getState().finalized, true);
  assert.equal(api.getState().videoAvailable, false);
  assert.equal(byAction(root, 'download-json').disabled, false);
  api.destroy();
}

function scenarioTimeLimit() {
  const p = makeEnv();
  const api = mount(p, { maxRecordMs: 1000 });
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  p.env.clock = 1500;
  p.env.timers.tickIntervals();
  assert.equal(api.getState().recording, false);
  assert.equal(api.getState().finalized, true);
  assert.equal(byClass(root, 'dv-motion-timer').textContent, '00:01.5');
  assert.ok(byClass(root, 'dv-motion-warning').textContent.indexOf('时长上限') >= 0);
  api.destroy();
}

function scenarioDestroyWhileRecording() {
  const p = makeEnv();
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  byAction(root, 'start').click();
  const rec = p.env.recorders[0];
  rec.emitData(50);
  const composite = byClass(root, 'dv-motion-composite');
  api.destroy();
  assert.equal(rec.state, 'inactive');
  assert.equal(composite._trackStopCount, 1);
  assert.equal(root.parentNode, null);
  assert.ok(p.container.children.indexOf(p.c0) >= 0);
  assert.equal(p.env.timers.counts().intervals, 0);
  assert.equal(p.env.timers.counts().timeouts, 0);
  assert.equal(api.getState().state, 'destroyed');
  assert.equal(api.push(status(8)), false);
}

function scenarioInvalidInputs() {
  const p = makeEnv();
  assert.throws(() => p.context.MotionRecorder.mount(null, []), /容器元素/);
  const api = mount(p);
  const root = byClass(p.container, 'dv-motion-root');
  assert.equal(api.push(null), false);
  assert.equal(api.push(undefined), false);
  assert.equal(api.push('not json'), false);
  assert.ok(byClass(root, 'dv-motion-telemetry').textContent.indexOf('收到无效状态') >= 0);
  assert.equal(api.push(JSON.stringify(status(6))), true);
  assert.ok(byClass(root, 'dv-motion-telemetry').textContent.indexOf('seq 6') >= 0);
  api.destroy();
}

async function main() {
  await scenarioNormal();
  scenarioSafariMime();
  scenarioNoMediaRecorder();
  scenarioStartThrows();
  scenarioVideoMemoryLimit();
  scenarioSampleMemoryLimit();
  scenarioStatusBytesLimit();
  scenarioCaptureStreamThrows();
  scenarioTimeLimit();
  scenarioDestroyWhileRecording();
  scenarioInvalidInputs();
  console.log(JSON.stringify({ ok: true, scenarios: 11 }));
}

main().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
"""


@pytest.mark.skipif(NODE is None, reason="node binary not available on PATH")
def test_recorder_runtime_offline(tmp_path: Path):
    harness = tmp_path / "motion_recorder_harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    result = subprocess.run(
        [NODE, str(harness), str(RECORDER)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"Node harness failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload == {"ok": True, "scenarios": 11}
