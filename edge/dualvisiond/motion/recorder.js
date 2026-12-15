/* DualVision motion recorder UI + local preview video/status capture.
 *
 * Browser-only, zero dependencies, no network uploads. The host page creates
 * two preview canvases and calls:
 *   const recorder = window.MotionRecorder.mount(container, [canvas0, canvas1]);
 *   recorder.push(statusFromApiStatus);
 *
 * The recorded video is a side-by-side standard-definition composite of the
 * two preview canvases, NOT the raw synchronized camera data.
 */
(function (root) {
  'use strict';

  if (!root) return;

  var VERSION = '1.0.0';
  var REC_WIDTH = 1280;
  var REC_HEIGHT = 360;
  var CELL_WIDTH = REC_WIDTH / 2;
  var REC_FPS = 15;
  var VIDEO_BPS = 1200000;
  var DEFAULT_OPTIONS = {
    maxVideoBytes: 48 * 1024 * 1024,
    maxStatusBytes: 8 * 1024 * 1024,
    maxSamples: 3600,
    maxRecordMs: 5 * 60 * 1000,
    maxImportBytes: 128 * 1024 * 1024,
    fps: REC_FPS,
    videoBitsPerSecond: VIDEO_BPS
  };

  var CSS = [
    '.dv-motion-root{--dv-bg:#0b111b;--dv-panel:#111a28;--dv-panel2:#0d1522;--dv-border:#26364f;',
    '--dv-text:#e6edf7;--dv-muted:#8fa2bd;--dv-accent:#38bdf8;--dv-ok:#22c55e;--dv-warn:#f59e0b;',
    '--dv-bad:#ef4444;position:relative;background:var(--dv-bg);color:var(--dv-text);',
    'border:1px solid var(--dv-border);border-radius:12px;padding:12px 14px;margin:12px 0;',
    'font:13px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans SC",system-ui,sans-serif;',
    'box-sizing:border-box;max-width:100%;}',
    '.dv-motion-root *{box-sizing:border-box;}',
    '.dv-motion-root [hidden]{display:none!important;}',
    '.dv-motion-head{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:6px;}',
    '.dv-motion-title{display:flex;align-items:center;gap:8px;font-size:14px;font-weight:700;color:#f1f5f9;}',
    '.dv-motion-badge{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:11px;',
    'font-weight:600;border:1px solid var(--dv-border);background:#162032;color:#cbd5e1;white-space:nowrap;}',
    '.dv-motion-badge.rec{background:rgba(239,68,68,.15);border-color:rgba(239,68,68,.55);color:#fca5a5;}',
    '.dv-motion-badge.warn{background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.5);color:#fcd34d;}',
    '.dv-motion-badge.ok{background:rgba(34,197,94,.14);border-color:rgba(34,197,94,.5);color:#86efac;}',
    '.dv-motion-timer{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:20px;font-weight:700;',
    'color:#e2e8f0;font-variant-numeric:tabular-nums;letter-spacing:.5px;}',
    '.dv-motion-note{font-size:11.5px;color:#fcd34d;background:rgba(245,158,11,.08);border:1px solid rgba(245,158,11,.28);',
    'border-radius:7px;padding:6px 9px;margin-bottom:9px;line-height:1.45;}',
    '.dv-motion-actions{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin-bottom:8px;}',
    '.dv-motion-root button{background:#172234;color:var(--dv-text);border:1px solid var(--dv-border);border-radius:7px;',
    'padding:6px 11px;cursor:pointer;font:12px inherit;white-space:nowrap;transition:all .12s;}',
    '.dv-motion-root button:hover:not(:disabled){background:#203049;border-color:#354e73;}',
    '.dv-motion-root button:disabled{opacity:.42;cursor:not-allowed;}',
    '.dv-motion-root button.dv-motion-primary{background:#0369a1;border-color:#38bdf8;color:#fff;font-weight:600;}',
    '.dv-motion-root button.dv-motion-stop{background:rgba(239,68,68,.16);border-color:#b91c1c;color:#fca5a5;}',
    '.dv-motion-import{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--dv-muted);',
    'border:1px solid var(--dv-border);border-radius:7px;padding:5px 8px;background:var(--dv-panel2);}',
    '.dv-motion-import input{max-width:170px;color:#cbd5e1;font-size:11px;}',
    '.dv-motion-status{font-size:12px;color:#cbd5e1;margin:4px 0;}',
    '.dv-motion-telemetry{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#9fb3ce;',
    'background:var(--dv-panel2);border:1px solid var(--dv-border);border-radius:7px;padding:5px 8px;margin:5px 0;',
    'overflow-wrap:anywhere;}',
    '.dv-motion-limits{font-size:10.5px;color:#7c8fa9;margin-top:4px;font-variant-numeric:tabular-nums;}',
    '.dv-motion-warning{margin:7px 0;padding:6px 9px;border-radius:7px;background:rgba(245,158,11,.12);',
    'border:1px solid rgba(245,158,11,.45);color:#fcd34d;font-size:11.5px;line-height:1.45;}',
    '.dv-motion-playback{margin-top:9px;padding-top:8px;border-top:1px solid #1b283d;}',
    '.dv-motion-video{display:block;width:100%;max-height:360px;background:#000;border:1px solid var(--dv-border);',
    'border-radius:8px;margin-bottom:6px;}',
    '.dv-motion-playback-empty{font-size:11.5px;color:#7c8fa9;padding:6px 0;}',
    '.dv-motion-composite{position:absolute;left:-9999px;top:0;width:1280px;height:360px;pointer-events:none;}'
  ].join('\n');

  function getGlobal(name) {
    if (root && root[name] !== undefined) return root[name];
    if (typeof globalThis !== 'undefined' && globalThis[name] !== undefined) return globalThis[name];
    return undefined;
  }

  function isFiniteNumber(v) {
    return typeof v === 'number' && v === v && v !== Infinity && v !== -Infinity;
  }

  function nowMs() {
    var perf = getGlobal('performance');
    if (perf && typeof perf.now === 'function') {
      try { return perf.now(); } catch (_e) {}
    }
    return Date.now();
  }

  function pad2(n) {
    return n < 10 ? '0' + n : String(n);
  }

  function formatDuration(ms) {
    var totalTenths = Math.floor(Math.max(0, ms) / 100);
    var tenths = totalTenths % 10;
    var totalSeconds = Math.floor(totalTenths / 10);
    var sec = totalSeconds % 60;
    var min = Math.floor(totalSeconds / 60);
    return pad2(min) + ':' + pad2(sec) + '.' + tenths;
  }

  function formatBytes(n) {
    n = Number(n) || 0;
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
    return (n / 1024 / 1024).toFixed(2) + ' MB';
  }

  function isoTime(ms) {
    var D = getGlobal('Date');
    if (!D) return '';
    try { return new D(ms).toISOString(); } catch (_e) { return ''; }
  }

  function fileStamp(ms) {
    var D = getGlobal('Date');
    if (!D) return '00000000-000000';
    var d;
    try { d = new D(ms); } catch (_e) { return '00000000-000000'; }
    return '' + d.getFullYear() + pad2(d.getMonth() + 1) + pad2(d.getDate()) + '-' +
      pad2(d.getHours()) + pad2(d.getMinutes()) + pad2(d.getSeconds());
  }

  function mergeOptions(input) {
    var out = {};
    var k;
    for (k in DEFAULT_OPTIONS) {
      if (Object.prototype.hasOwnProperty.call(DEFAULT_OPTIONS, k)) out[k] = DEFAULT_OPTIONS[k];
    }
    if (input && typeof input === 'object') {
      for (k in DEFAULT_OPTIONS) {
        if (Object.prototype.hasOwnProperty.call(DEFAULT_OPTIONS, k) &&
            isFiniteNumber(input[k]) && input[k] > 0) {
          out[k] = input[k];
        }
      }
    }
    out.maxVideoBytes = Math.max(64, Math.floor(out.maxVideoBytes));
    out.maxStatusBytes = Math.max(64, Math.floor(out.maxStatusBytes));
    out.maxSamples = Math.max(1, Math.floor(out.maxSamples));
    out.maxRecordMs = Math.max(50, Math.floor(out.maxRecordMs));
    out.maxImportBytes = Math.max(64, Math.floor(out.maxImportBytes));
    out.fps = Math.max(1, Math.min(30, Math.floor(out.fps)));
    out.videoBitsPerSecond = Math.max(100000, Math.floor(out.videoBitsPerSecond));
    return out;
  }

  function normalizeStatus(raw) {
    var v = raw;
    if (typeof v === 'string') {
      try { v = JSON.parse(v); } catch (_e) { return null; }
    }
    if (!v || typeof v !== 'object' || Array.isArray(v)) return null;
    return v;
  }

  function cloneStatus(raw) {
    var text;
    try { text = JSON.stringify(raw); } catch (_e) { return null; }
    if (typeof text !== 'string' || text.length === 0) return null;
    try {
      return { value: JSON.parse(text), chars: text.length };
    } catch (_e) {
      return null;
    }
  }

  function makeElement(doc, tag, className, text) {
    var el = doc.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function setAttr(el, name, value) {
    if (el && typeof el.setAttribute === 'function') el.setAttribute(name, value);
  }

  function setText(el, text) {
    if (el && el.textContent !== text) el.textContent = text;
  }

  function mount(container, canvases, options) {
    if (!container || typeof container.appendChild !== 'function') {
      throw new Error('MotionRecorder.mount 需要有效的容器元素');
    }
    var doc = root.document || getGlobal('document');
    if (!doc || typeof doc.createElement !== 'function') {
      throw new Error('MotionRecorder.mount 需要有效的 document');
    }
    var cfg = mergeOptions(options);
    var list = Array.isArray(canvases) ? canvases : [];
    var srcCanvases = [list[0] || null, list[1] || null];

    var BlobCtor = getGlobal('Blob');
    var URLApi = getGlobal('URL');
    var setIntervalFn = getGlobal('setInterval');
    var clearIntervalFn = getGlobal('clearInterval');
    var setTimeoutFn = getGlobal('setTimeout');
    var clearTimeoutFn = getGlobal('clearTimeout');

    var rootEl = makeElement(doc, 'section', 'dv-motion-root');
    setAttr(rootEl, 'data-dv-motion-root', '1');
    var styleEl = makeElement(doc, 'style');
    styleEl.textContent = CSS;
    rootEl.appendChild(styleEl);

    var headEl = makeElement(doc, 'div', 'dv-motion-head');
    var titleWrap = makeElement(doc, 'div', 'dv-motion-title');
    var titleEl = makeElement(doc, 'span', '', '运动录像');
    var badgeEl = makeElement(doc, 'span', 'dv-motion-badge', '待机');
    titleWrap.appendChild(titleEl);
    titleWrap.appendChild(badgeEl);
    var timerEl = makeElement(doc, 'div', 'dv-motion-timer', '00:00.0');
    headEl.appendChild(titleWrap);
    headEl.appendChild(timerEl);
    rootEl.appendChild(headEl);

    var noteEl = makeElement(doc, 'div', 'dv-motion-note',
      '标清预览录像（双画布并排合成），非原始同步数据；仅保存在本机浏览器，不上传服务器。');
    rootEl.appendChild(noteEl);

    var actionsEl = makeElement(doc, 'div', 'dv-motion-actions');
    var startBtn = makeElement(doc, 'button', 'dv-motion-primary', '开始录像');
    startBtn.type = 'button';
    setAttr(startBtn, 'type', 'button');
    setAttr(startBtn, 'data-action', 'start');
    var stopBtn = makeElement(doc, 'button', 'dv-motion-stop', '停止录像');
    stopBtn.type = 'button';
    setAttr(stopBtn, 'type', 'button');
    setAttr(stopBtn, 'data-action', 'stop');
    stopBtn.disabled = true;
    var dlVideoBtn = makeElement(doc, 'button', '', '下载视频');
    dlVideoBtn.type = 'button';
    setAttr(dlVideoBtn, 'type', 'button');
    setAttr(dlVideoBtn, 'data-action', 'download-video');
    dlVideoBtn.disabled = true;
    var dlJsonBtn = makeElement(doc, 'button', '', '下载状态 JSON');
    dlJsonBtn.type = 'button';
    setAttr(dlJsonBtn, 'type', 'button');
    setAttr(dlJsonBtn, 'data-action', 'download-json');
    dlJsonBtn.disabled = true;
    var importLabel = makeElement(doc, 'label', 'dv-motion-import', '导入本地视频');
    var importInput = makeElement(doc, 'input');
    importInput.type = 'file';
    setAttr(importInput, 'type', 'file');
    setAttr(importInput, 'accept', 'video/*');
    setAttr(importInput, 'data-action', 'import-video');
    importLabel.appendChild(importInput);
    actionsEl.appendChild(startBtn);
    actionsEl.appendChild(stopBtn);
    actionsEl.appendChild(dlVideoBtn);
    actionsEl.appendChild(dlJsonBtn);
    actionsEl.appendChild(importLabel);
    rootEl.appendChild(actionsEl);

    var statusEl = makeElement(doc, 'div', 'dv-motion-status', '待机 · 点击“开始录像”');
    statusEl.setAttribute('aria-live', 'polite');
    rootEl.appendChild(statusEl);

    var telemetryEl = makeElement(doc, 'div', 'dv-motion-telemetry', '遥测：等待 /api/status');
    rootEl.appendChild(telemetryEl);

    var limitsEl = makeElement(doc, 'div', 'dv-motion-limits', '');
    rootEl.appendChild(limitsEl);

    var warningEl = makeElement(doc, 'div', 'dv-motion-warning', '');
    warningEl.hidden = true;
    rootEl.appendChild(warningEl);

    var playbackEl = makeElement(doc, 'div', 'dv-motion-playback');
    var videoEl = makeElement(doc, 'video', 'dv-motion-video');
    videoEl.controls = true;
    videoEl.playsInline = true;
    videoEl.preload = 'metadata';
    setAttr(videoEl, 'controls', '');
    setAttr(videoEl, 'playsinline', '');
    setAttr(videoEl, 'preload', 'metadata');
    videoEl.hidden = true;
    var playbackEmptyEl = makeElement(doc, 'div', 'dv-motion-playback-empty', '暂无本地视频');
    playbackEl.appendChild(videoEl);
    playbackEl.appendChild(playbackEmptyEl);
    rootEl.appendChild(playbackEl);

    var compositeCanvas = makeElement(doc, 'canvas', 'dv-motion-composite');
    compositeCanvas.width = REC_WIDTH;
    compositeCanvas.height = REC_HEIGHT;
    setAttr(compositeCanvas, 'width', String(REC_WIDTH));
    setAttr(compositeCanvas, 'height', String(REC_HEIGHT));
    rootEl.appendChild(compositeCanvas);

    container.appendChild(rootEl);

    var compositeCtx = null;
    try {
      compositeCtx = typeof compositeCanvas.getContext === 'function' ? compositeCanvas.getContext('2d') : null;
    } catch (_e) {
      compositeCtx = null;
    }

    var state = 'idle';
    var destroyed = false;
    var recording = false;
    var stopPending = false;
    var sessionFinalized = false;
    var hasSession = false;
    var startedPerf = 0;
    var startedWall = 0;
    var endedPerf = 0;
    var endedWall = 0;
    var finalDurationMs = 0;
    var samples = [];
    var statusBytes = 0;
    var videoChunks = [];
    var videoBytes = 0;
    var videoMime = '';
    var videoBlob = null;
    var videoRecorder = null;
    var videoStream = null;
    var videoTrack = null;
    var videoState = 'idle';
    var videoErrorWarned = false;
    var warningText = '';
    var timerId = null;
    var drawTimerId = null;
    var pendingTimeouts = [];
    var objectUrls = [];
    var playbackUrl = null;
    var playbackKind = '';
    var pageHideHandler = null;
    var beforeUnloadHandler = null;
    var latestStatus = null;

    function capabilities() {
      var MR = getGlobal('MediaRecorder');
      var missing = '';
      if (!MR) missing = '无 MediaRecorder';
      else if (!compositeCanvas || typeof compositeCanvas.captureStream !== 'function') missing = '无 canvas.captureStream';
      else if (!compositeCtx) missing = '无 2D 画布';
      else if (!BlobCtor) missing = '无 Blob';
      else if (!URLApi || typeof URLApi.createObjectURL !== 'function') missing = '无 URL.createObjectURL';
      var mime = '';
      var hasCheck = MR && typeof MR.isTypeSupported === 'function';
      var candidates = [
        'video/mp4;codecs=avc1.42E01E',
        'video/mp4;codecs=avc1.4D401E',
        'video/mp4',
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm'
      ];
      if (MR && hasCheck) {
        for (var i = 0; i < candidates.length; i++) {
          try {
            if (MR.isTypeSupported(candidates[i])) { mime = candidates[i]; break; }
          } catch (_e) {}
        }
      }
      return {
        videoSupported: !missing && (!hasCheck || !!mime),
        missing: missing,
        mimeType: mime
      };
    }

    var cap = capabilities();

    function trackUrl(url) {
      if (url) objectUrls.push(url);
    }

    function revokeUrl(url) {
      if (!url) return;
      var idx = objectUrls.indexOf(url);
      if (idx >= 0) objectUrls.splice(idx, 1);
      if (URLApi && typeof URLApi.revokeObjectURL === 'function') {
        try { URLApi.revokeObjectURL(url); } catch (_e) {}
      }
    }

    function revokeAllUrls() {
      var copy = objectUrls.slice();
      objectUrls = [];
      for (var i = 0; i < copy.length; i++) {
        if (URLApi && typeof URLApi.revokeObjectURL === 'function') {
          try { URLApi.revokeObjectURL(copy[i]); } catch (_e) {}
        }
      }
    }

    function scheduleTimeout(fn, ms) {
      if (typeof setTimeoutFn !== 'function') return null;
      var id = setTimeoutFn(function () {
        var idx = pendingTimeouts.indexOf(id);
        if (idx >= 0) pendingTimeouts.splice(idx, 1);
        try { fn(); } catch (_e) {}
      }, ms);
      pendingTimeouts.push(id);
      return id;
    }

    function clearScheduledTimeouts() {
      if (typeof clearTimeoutFn === 'function') {
        for (var i = 0; i < pendingTimeouts.length; i++) {
          try { clearTimeoutFn(pendingTimeouts[i]); } catch (_e) {}
        }
      }
      pendingTimeouts = [];
    }

    function clearTimers() {
      if (timerId !== null && typeof clearIntervalFn === 'function') {
        try { clearIntervalFn(timerId); } catch (_e) {}
      }
      if (drawTimerId !== null && typeof clearIntervalFn === 'function') {
        try { clearIntervalFn(drawTimerId); } catch (_e) {}
      }
      timerId = null;
      drawTimerId = null;
      clearScheduledTimeouts();
    }

    function stopStream() {
      if (videoStream && typeof videoStream.getTracks === 'function') {
        try {
          var tracks = videoStream.getTracks() || [];
          for (var i = 0; i < tracks.length; i++) {
            if (tracks[i] && typeof tracks[i].stop === 'function') tracks[i].stop();
          }
        } catch (_e) {}
      }
      videoStream = null;
      videoTrack = null;
    }

    function setBadge(text, tone) {
      if (!badgeEl) return;
      badgeEl.textContent = text;
      badgeEl.className = 'dv-motion-badge' + (tone ? ' ' + tone : '');
    }

    function setStatus(text) {
      setText(statusEl, text);
    }

    function setWarning(msg) {
      warningText = msg || '';
      if (warningEl) {
        warningEl.textContent = warningText;
        warningEl.hidden = !warningText;
      }
    }

    function clearWarning() {
      setWarning('');
    }

    function updateTimer() {
      var elapsed;
      if (recording) elapsed = Math.max(0, nowMs() - startedPerf);
      else elapsed = Math.max(0, finalDurationMs || 0);
      setText(timerEl, formatDuration(elapsed));
    }

    function updateMemory() {
      if (!limitsEl) return;
      limitsEl.textContent = '内存：视频 ' + formatBytes(videoBytes) + ' / ' + formatBytes(cfg.maxVideoBytes) +
        ' · 状态 ' + samples.length + ' 条 / ' + formatBytes(statusBytes) +
        '（上限 ' + formatBytes(cfg.maxStatusBytes) + '）';
    }

    function updateControls() {
      if (!startBtn) return;
      var busy = recording || stopPending;
      startBtn.disabled = destroyed || busy;
      stopBtn.disabled = destroyed || !recording;
      dlVideoBtn.disabled = destroyed || !videoBlob;
      dlJsonBtn.disabled = destroyed || !hasSession;
      updateMemory();
    }

    function updatePlaybackEmpty() {
      if (!playbackEmptyEl || !videoEl) return;
      playbackEmptyEl.hidden = !videoEl.hidden;
    }

    function drawComposite() {
      if (!compositeCtx) return false;
      var ctx = compositeCtx;
      var w = compositeCanvas.width || REC_WIDTH;
      var h = compositeCanvas.height || REC_HEIGHT;
      ctx.fillStyle = '#06090f';
      ctx.fillRect(0, 0, w, h);
      var cellW = Math.floor(w / 2);
      for (var i = 0; i < 2; i++) {
        var x = (1 - i) * cellW; // Match the live page: CAM1 left, CAM0 right.
        ctx.fillStyle = '#0b111c';
        ctx.fillRect(x, 0, cellW, h);
        var src = srcCanvases[i];
        var drew = false;
        if (src) {
          try {
            var sw = Number(src.width) || 0;
            var sh = Number(src.height) || 0;
            if (sw > 0 && sh > 0) {
              var scale = Math.min(cellW / sw, h / sh);
              var dw = sw * scale;
              var dh = sh * scale;
              var dx = x + (cellW - dw) / 2;
              var dy = (h - dh) / 2;
              ctx.drawImage(src, 0, 0, sw, sh, dx, dy, dw, dh);
              drew = true;
            }
          } catch (_e) {
            drew = false;
          }
        }
        if (!drew) {
          ctx.fillStyle = '#94a3b8';
          ctx.font = '14px sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          if (typeof ctx.fillText === 'function') ctx.fillText('CAM' + i + ' 暂无画面', x + cellW / 2, h / 2);
        }
        ctx.fillStyle = 'rgba(9,13,20,0.72)';
        ctx.fillRect(x + 8, 8, 126, 24);
        ctx.fillStyle = '#e6edf7';
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        if (typeof ctx.fillText === 'function') ctx.fillText('CAM' + i + ' · 标清预览', x + 16, 20);
      }
      ctx.fillStyle = '#1f2d42';
      ctx.fillRect(cellW - 1, 0, 2, h);
      ctx.fillStyle = 'rgba(9,13,20,0.72)';
      ctx.fillRect(w - 286, h - 28, 278, 22);
      ctx.fillStyle = '#e6edf7';
      ctx.font = '12px sans-serif';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      if (typeof ctx.fillText === 'function') {
        var label = '标清预览录像 · 非原始同步数据';
        if (recording) label += ' · ' + formatDuration(nowMs() - startedPerf);
        ctx.fillText(label, w - 14, h - 17);
      }
      return true;
    }

    function chooseMime(MR) {
      var candidates = [
        'video/mp4;codecs=avc1.42E01E',
        'video/mp4;codecs=avc1.4D401E',
        'video/mp4',
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm'
      ];
      if (MR && typeof MR.isTypeSupported === 'function') {
        for (var i = 0; i < candidates.length; i++) {
          try {
            if (MR.isTypeSupported(candidates[i])) return candidates[i];
          } catch (_e) {}
        }
        return '';
      }
      return '';
    }

    function createRecorder(stream) {
      var MR = getGlobal('MediaRecorder');
      if (!MR) throw new Error('MediaRecorder 不可用');
      var mime = chooseMime(MR);
      var opts = { videoBitsPerSecond: cfg.videoBitsPerSecond };
      if (mime) opts.mimeType = mime;
      try {
        return new MR(stream, opts);
      } catch (err) {
        try {
          return new MR(stream);
        } catch (_err2) {
          throw err;
        }
      }
    }

    function onRecorderData(ev) {
      if (!ev || !ev.data || sessionFinalized) return;
      var size = Number(ev.data.size) || 0;
      if (size <= 0) return;
      if (videoBytes + size > cfg.maxVideoBytes) {
        setWarning('视频数据达到内存上限（' + formatBytes(cfg.maxVideoBytes) + '），已自动停止并保留此前内容。');
        if (recording) stopRecording('video-memory-limit');
        return;
      }
      videoChunks.push(ev.data);
      videoBytes += size;
      updateMemory();
    }

    function onRecorderError(ev) {
      var msg = '';
      if (ev && ev.error && ev.error.message) msg = ev.error.message;
      else if (ev && ev.message) msg = ev.message;
      setWarning('视频录像错误' + (msg ? '：' + msg : '') + '，已保留状态 JSON。');
      videoState = 'failed';
      if (recording) {
        stopRecording('video-error');
      } else if (!sessionFinalized) {
        finalizeVideoAndSession();
      }
    }

    function startVideo() {
      if (!cap.videoSupported) {
        videoState = 'unavailable';
        setWarning('当前浏览器不支持画布录像（' + (cap.missing || 'MediaRecorder/captureStream 不可用') +
          '），本次仅记录状态 JSON。');
        return;
      }
      var stream = null;
      try {
        drawComposite();
        try {
          stream = compositeCanvas.captureStream(cfg.fps);
        } catch (_e1) {
          stream = compositeCanvas.captureStream();
        }
        if (!stream || typeof stream.getTracks !== 'function') throw new Error('captureStream 返回无效流');
        videoStream = stream;
        if (typeof stream.getVideoTracks === 'function') {
          var vts = stream.getVideoTracks();
          if (vts && vts.length) videoTrack = vts[0];
        }
        if (!videoTrack && typeof stream.getTracks === 'function') {
          var allTracks = stream.getTracks();
          if (allTracks && allTracks.length) videoTrack = allTracks[0];
        }
        var rec = createRecorder(stream);
        videoRecorder = rec;
        videoMime = rec.mimeType || cap.mimeType || '';
        rec.ondataavailable = onRecorderData;
        rec.onerror = onRecorderError;
        rec.onstop = function () {
          if (!sessionFinalized) finalizeVideoAndSession();
        };
        try {
          rec.start(1000);
        } catch (_startErr) {
          rec.start();
        }
        videoState = 'recording';
        videoErrorWarned = false;
      } catch (err) {
        stopStream();
        if (videoRecorder) {
          videoRecorder.ondataavailable = null;
          videoRecorder.onerror = null;
          videoRecorder.onstop = null;
          videoRecorder = null;
        }
        videoState = 'failed';
        setWarning('视频录像启动失败，已降级为仅记录状态 JSON：' +
          (err && err.message ? err.message : String(err)));
      }
    }

    function startTimers() {
      if (typeof setIntervalFn === 'function') {
        timerId = setIntervalFn(function () {
          if (!recording || destroyed) return;
          updateTimer();
          if (nowMs() - startedPerf >= cfg.maxRecordMs) {
            setWarning('达到单次录像时长上限，已自动停止。');
            stopRecording('time-limit');
          }
        }, 100);
        if (videoState === 'recording') {
          var drawMs = Math.max(33, Math.round(1000 / cfg.fps));
          drawTimerId = setIntervalFn(function () {
            if (!recording || destroyed) return;
            try {
              drawComposite();
              if (videoTrack && typeof videoTrack.requestFrame === 'function') {
                try { videoTrack.requestFrame(); } catch (_e) {}
              }
            } catch (err) {
              if (!videoErrorWarned) {
                videoErrorWarned = true;
                setWarning('合成画面异常：' + (err && err.message ? err.message : String(err)));
              }
            }
          }, drawMs);
        }
      }
    }

    function stopStreamAndRecorder() {
      if (videoRecorder) {
        videoRecorder.ondataavailable = null;
        videoRecorder.onerror = null;
        videoRecorder.onstop = null;
        videoRecorder = null;
      }
      stopStream();
    }

    function videoFilename() {
      var ext = videoMime.indexOf('mp4') >= 0 ? 'mp4' : 'webm';
      return 'dualvision-motion-preview-' + fileStamp(startedWall) + '.' + ext;
    }

    function statusFilename() {
      return 'dualvision-motion-status-' + fileStamp(startedWall || Date.now()) + '.json';
    }

    function setPlaybackFromBlob(blob, kind) {
      if (!URLApi || typeof URLApi.createObjectURL !== 'function') {
        setWarning('浏览器不支持本地对象 URL，无法回放视频。');
        return;
      }
      try {
        var url = URLApi.createObjectURL(blob);
        trackUrl(url);
        if (playbackUrl) revokeUrl(playbackUrl);
        playbackUrl = url;
        playbackKind = kind;
        videoEl.src = url;
        videoEl.hidden = false;
        playbackEmptyEl.hidden = true;
        if (typeof videoEl.load === 'function') {
          try { videoEl.load(); } catch (_e) {}
        }
      } catch (err) {
        setWarning('本地视频回放不可用：' + (err && err.message ? err.message : String(err)));
      }
    }

    function clearPlayback() {
      if (playbackUrl) {
        revokeUrl(playbackUrl);
        playbackUrl = null;
      }
      playbackKind = '';
      if (videoEl) {
        if (typeof videoEl.pause === 'function') { try { videoEl.pause(); } catch (_e) {} }
        if (typeof videoEl.removeAttribute === 'function') {
          try { videoEl.removeAttribute('src'); } catch (_e) {}
        } else {
          videoEl.src = '';
        }
        videoEl.hidden = true;
      }
      if (playbackEmptyEl) playbackEmptyEl.hidden = false;
    }

    function clearRecordedVideo() {
      if (playbackKind === 'recorded') clearPlayback();
      videoChunks = [];
      videoBytes = 0;
      videoMime = '';
      videoBlob = null;
      videoState = 'idle';
      videoErrorWarned = false;
    }

    function finalizeVideoAndSession() {
      if (sessionFinalized) return;
      sessionFinalized = true;
      stopPending = false;
      clearTimers();
      if (videoRecorder) {
        videoRecorder.ondataavailable = null;
        videoRecorder.onerror = null;
        videoRecorder.onstop = null;
        videoRecorder = null;
      }
      stopStream();
      if (!endedPerf) {
        endedPerf = nowMs();
        finalDurationMs = Math.max(0, endedPerf - startedPerf);
      }
      if (!endedWall) endedWall = Date.now();
      if (videoChunks.length > 0 && BlobCtor) {
        var type = videoMime || (videoChunks[0] && videoChunks[0].type) || '';
        try {
          videoBlob = type ? new BlobCtor(videoChunks, { type: type }) : new BlobCtor(videoChunks);
        } catch (_e1) {
          try { videoBlob = new BlobCtor(videoChunks); } catch (_e2) { videoBlob = null; }
        }
        if (videoBlob) {
          if (typeof videoBlob.size === 'number' && videoBlob.size > 0) videoBytes = videoBlob.size;
          if (!videoMime && videoBlob.type) videoMime = videoBlob.type;
          videoState = 'ready';
          if (!destroyed) setPlaybackFromBlob(videoBlob, 'recorded');
        }
      }
      videoChunks = [];
      if (!videoBlob && videoState !== 'unavailable' && videoState !== 'failed') {
        videoState = 'empty';
        if (!warningText) setWarning('未获得视频数据，可下载带时间戳的状态 JSON。');
      }
      hasSession = true;
      state = 'idle';
      updateTimer();
      updateControls();
      updatePlaybackEmpty();
      if (destroyed) return;
      if (videoBlob) {
        setBadge('已保存', 'ok');
        setStatus('已保存：标清预览视频与带时间戳状态 JSON 仅在本机，可下载或回放。');
      } else {
        setBadge(videoState === 'unavailable' || videoState === 'failed' ? '仅状态 JSON' : '已停止', 'warn');
        setStatus('已停止：未生成视频，可下载带时间戳的状态 JSON。');
      }
    }

    function stopRecording(reason) {
      if (!recording) return false;
      recording = false;
      endedPerf = nowMs();
      endedWall = Date.now();
      finalDurationMs = Math.max(0, endedPerf - startedPerf);
      if (timerId !== null && typeof clearIntervalFn === 'function') {
        try { clearIntervalFn(timerId); } catch (_e) {}
      }
      if (drawTimerId !== null && typeof clearIntervalFn === 'function') {
        try { clearIntervalFn(drawTimerId); } catch (_e) {}
      }
      timerId = null;
      drawTimerId = null;
      updateTimer();
      stopPending = true;
      state = 'stopping';
      updateControls();
      setBadge('保存中', 'warn');
      setStatus('正在停止并保存…');
      var rec = videoRecorder;
      if (rec && rec.state !== 'inactive') {
        scheduleTimeout(function () {
          if (stopPending && !sessionFinalized) finalizeVideoAndSession();
        }, 1800);
        try {
          rec.stop();
        } catch (_e) {
          finalizeVideoAndSession();
        }
      } else {
        finalizeVideoAndSession();
      }
      return true;
    }

    function buildStatusPayload() {
      var ended = endedWall || Date.now();
      return {
        format: 'dualvision-motion-status',
        version: 1,
        preview_only: true,
        note: '标清预览录像非原始同步数据；状态为浏览器接收的 /api/status 快照，仅本机保存，未上传。',
        started_at: isoTime(startedWall),
        ended_at: isoTime(ended),
        duration_ms: Math.round(finalDurationMs || 0),
        video: {
          available: !!videoBlob,
          mime: videoMime || '',
          width: REC_WIDTH,
          height: REC_HEIGHT,
          fps: cfg.fps,
          bytes: videoBytes,
          filename: videoBlob ? videoFilename() : null,
          state: videoState,
          warning: warningText || ''
        },
        limits: {
          max_video_bytes: cfg.maxVideoBytes,
          max_status_bytes: cfg.maxStatusBytes,
          max_samples: cfg.maxSamples
        },
        samples: samples
      };
    }

    function downloadBlob(blob, filename) {
      if (!blob) return false;
      if (!URLApi || typeof URLApi.createObjectURL !== 'function') {
        setWarning('浏览器不支持本地下载。');
        return false;
      }
      var url = null;
      try {
        url = URLApi.createObjectURL(blob);
        trackUrl(url);
        var a = doc.createElement('a');
        a.href = url;
        a.download = filename;
        if (a.style) a.style.display = 'none';
        var host = doc.body || doc.documentElement || rootEl;
        if (host && typeof host.appendChild === 'function') host.appendChild(a);
        if (typeof a.click === 'function') a.click();
        if (a.parentNode && typeof a.parentNode.removeChild === 'function') a.parentNode.removeChild(a);
        scheduleTimeout(function () { revokeUrl(url); }, 1000);
        return true;
      } catch (err) {
        if (url) revokeUrl(url);
        setWarning('下载失败：' + (err && err.message ? err.message : String(err)));
        return false;
      }
    }

    function downloadVideo() {
      if (!videoBlob) return false;
      return downloadBlob(videoBlob, videoFilename());
    }

    function downloadStatus() {
      if (!hasSession) return false;
      if (!BlobCtor) {
        setWarning('浏览器不支持 Blob，无法下载状态 JSON。');
        return false;
      }
      var text;
      try { text = JSON.stringify(buildStatusPayload(), null, 2); }
      catch (_e) { text = JSON.stringify({ error: '状态序列化失败' }); }
      var blob;
      try { blob = new BlobCtor([text], { type: 'application/json' }); }
      catch (_e2) { setWarning('状态 JSON 生成失败。'); return false; }
      return downloadBlob(blob, statusFilename());
    }

    function importVideoFile(file) {
      if (!file) return false;
      var size = Number(file.size) || 0;
      if (size > cfg.maxImportBytes) {
        setWarning('导入视频超过上限（' + formatBytes(cfg.maxImportBytes) + '），未加载。');
        return false;
      }
      if (!URLApi || typeof URLApi.createObjectURL !== 'function') {
        setWarning('浏览器不支持本地视频回放。');
        return false;
      }
      try {
        var url = URLApi.createObjectURL(file);
        trackUrl(url);
        if (playbackUrl) revokeUrl(playbackUrl);
        playbackUrl = url;
        playbackKind = 'imported';
        videoEl.src = url;
        videoEl.hidden = false;
        playbackEmptyEl.hidden = true;
        if (typeof videoEl.load === 'function') {
          try { videoEl.load(); } catch (_e) {}
        }
        setStatus('本地视频已加载：' + (file.name || '未命名') + '（仅浏览器本地回放，不上传）。');
        return true;
      } catch (err) {
        setWarning('导入视频失败：' + (err && err.message ? err.message : String(err)));
        return false;
      }
    }

    function addSample(raw) {
      if (!recording) return;
      if (samples.length >= cfg.maxSamples) {
        setWarning('状态样本达到上限（' + cfg.maxSamples + ' 条），已自动停止并保留此前内容。');
        stopRecording('status-sample-limit');
        return;
      }
      var cloned = cloneStatus(raw);
      if (!cloned) return;
      var est = cloned.chars * 2 + 96;
      if (statusBytes + est > cfg.maxStatusBytes) {
        setWarning('状态 JSON 达到内存上限（' + formatBytes(cfg.maxStatusBytes) + '），已自动停止并保留此前内容。');
        stopRecording('status-memory-limit');
        return;
      }
      var t = nowMs();
      var wall = Date.now();
      samples.push({
        t_rel_ms: Math.round((t - startedPerf) * 10) / 10,
        wall_ms: wall,
        wall_iso: isoTime(wall),
        status: cloned.value
      });
      statusBytes += est;
      updateMemory();
    }

    function updateTelemetry(s) {
      if (!s || typeof s !== 'object') {
        setText(telemetryEl, '遥测：等待 /api/status');
        return;
      }
      var seq = isFiniteNumber(s.seq) ? String(s.seq) : '--';
      var track = typeof s.track_state === 'string' ? s.track_state : '--';
      var fps = isFiniteNumber(s.fps) ? s.fps.toFixed(1) : '--';
      var sync = isFiniteNumber(s.sync_delta_ms) ? s.sync_delta_ms.toFixed(2) : '--';
      var face0 = s.cam0_face_ok === true ? 'CAM0✓' : (s.cam0_face_ok === false ? 'CAM0✗' : 'CAM0--');
      var face1 = s.cam1_face_ok === true ? 'CAM1✓' : (s.cam1_face_ok === false ? 'CAM1✗' : 'CAM1--');
      var cutoff = s.safety && typeof s.safety.cutoff_laser === 'boolean'
        ? (s.safety.cutoff_laser ? '断光' : '通过') : '--';
      var target = s.target && typeof s.target.valid === 'boolean'
        ? (s.target.valid ? '有效' : '无效') : '--';
      var pose = '--';
      if (s.head_pose && s.head_pose.valid === true &&
          isFiniteNumber(s.head_pose.yaw_deg) && isFiniteNumber(s.head_pose.pitch_deg)) {
        pose = s.head_pose.yaw_deg.toFixed(1) + '°/' + s.head_pose.pitch_deg.toFixed(1) + '°';
      }
      setText(telemetryEl, '遥测：seq ' + seq + ' · ' + track + ' · ' + fps + ' fps · 同步 ' + sync +
        ' ms · 人脸 ' + face0 + '/' + face1 + ' · 安全 ' + cutoff + ' · 靶点 ' + target +
        (pose !== '--' ? ' · 姿态 ' + pose : ''));
    }

    function push(raw) {
      if (destroyed) return false;
      var s = normalizeStatus(raw);
      if (!s) {
        setText(telemetryEl, '遥测：收到无效状态');
        return false;
      }
      latestStatus = s;
      updateTelemetry(s);
      if (recording) addSample(s);
      return true;
    }

    function start() {
      if (destroyed || recording || stopPending) return false;
      clearWarning();
      clearRecordedVideo();
      samples = [];
      statusBytes = 0;
      videoChunks = [];
      videoBytes = 0;
      videoMime = '';
      videoBlob = null;
      videoState = 'idle';
      videoErrorWarned = false;
      startedPerf = nowMs();
      startedWall = Date.now();
      endedPerf = 0;
      endedWall = 0;
      finalDurationMs = 0;
      sessionFinalized = false;
      stopPending = false;
      hasSession = false;
      recording = true;
      state = 'recording';
      updateTimer();
      updateMemory();
      updateControls();
      startVideo();
      startTimers();
      if (videoState === 'recording') {
        setBadge('录像中', 'rec');
        setStatus('录像中：双画布并排合成标清预览视频，并记录带时间戳的状态 JSON。');
      } else {
        setBadge('仅状态 JSON', 'warn');
        setStatus('录像中（视频降级）：仅记录带时间戳的状态 JSON。');
      }
      updateControls();
      return true;
    }

    function onImportChange(ev) {
      var input = (ev && ev.target) || importInput;
      var file = input && input.files && input.files[0] ? input.files[0] : null;
      if (file) importVideoFile(file);
      try { if (input) input.value = ''; } catch (_e) {}
    }

    function onPageHide() {
      if (destroyed) return;
      if (recording) stopRecording('pagehide');
      else if (stopPending) finalizeVideoAndSession();
      else stopStream();
    }

    function onBeforeUnload() {
      if (destroyed) return;
      if (recording) stopRecording('beforeunload');
    }

    function onStartClick() { start(); }
    function onStopClick() { stopRecording('user'); }
    function onDownloadVideoClick() { downloadVideo(); }
    function onDownloadStatusClick() { downloadStatus(); }

    startBtn.addEventListener('click', onStartClick);
    stopBtn.addEventListener('click', onStopClick);
    dlVideoBtn.addEventListener('click', onDownloadVideoClick);
    dlJsonBtn.addEventListener('click', onDownloadStatusClick);
    importInput.addEventListener('change', onImportChange);
    if (typeof root.addEventListener === 'function') {
      pageHideHandler = onPageHide;
      beforeUnloadHandler = onBeforeUnload;
      root.addEventListener('pagehide', pageHideHandler);
      root.addEventListener('beforeunload', beforeUnloadHandler);
    }

    function getState() {
      return {
        version: VERSION,
        state: state,
        recording: recording,
        stopPending: stopPending,
        finalized: sessionFinalized,
        hasSession: hasSession,
        sampleCount: samples.length,
        statusBytes: statusBytes,
        videoState: videoState,
        videoBytes: videoBytes,
        videoMime: videoMime,
        videoAvailable: !!videoBlob,
        videoCapabilities: cap,
        playbackKind: playbackKind,
        playbackUrl: playbackUrl,
        warning: warningText
      };
    }

    function destroy() {
      if (destroyed) return;
      destroyed = true;
      recording = false;
      stopPending = false;
      sessionFinalized = true;
      state = 'destroyed';
      clearTimers();
      if (videoRecorder) {
        videoRecorder.ondataavailable = null;
        videoRecorder.onerror = null;
        videoRecorder.onstop = null;
        try {
          if (videoRecorder.state !== 'inactive' && typeof videoRecorder.stop === 'function') {
            videoRecorder.stop();
          }
        } catch (_e) {}
        videoRecorder = null;
      }
      stopStream();
      revokeAllUrls();
      playbackUrl = null;
      playbackKind = '';
      if (videoEl) {
        if (typeof videoEl.pause === 'function') { try { videoEl.pause(); } catch (_e) {} }
        if (typeof videoEl.removeAttribute === 'function') {
          try { videoEl.removeAttribute('src'); } catch (_e) {}
        } else {
          videoEl.src = '';
        }
      }
      try { startBtn.removeEventListener('click', onStartClick); } catch (_e) {}
      try { stopBtn.removeEventListener('click', onStopClick); } catch (_e) {}
      try { dlVideoBtn.removeEventListener('click', onDownloadVideoClick); } catch (_e) {}
      try { dlJsonBtn.removeEventListener('click', onDownloadStatusClick); } catch (_e) {}
      try { importInput.removeEventListener('change', onImportChange); } catch (_e) {}
      if (pageHideHandler && typeof root.removeEventListener === 'function') {
        try { root.removeEventListener('pagehide', pageHideHandler); } catch (_e) {}
      }
      if (beforeUnloadHandler && typeof root.removeEventListener === 'function') {
        try { root.removeEventListener('beforeunload', beforeUnloadHandler); } catch (_e) {}
      }
      if (rootEl.parentNode && typeof rootEl.parentNode.removeChild === 'function') {
        rootEl.parentNode.removeChild(rootEl);
      }
      if (container.__dvMotionRecorder === api) {
        try { delete container.__dvMotionRecorder; } catch (_e) { container.__dvMotionRecorder = null; }
      }
      samples = [];
      videoChunks = [];
      videoBlob = null;
      statusBytes = 0;
      videoBytes = 0;
    }

    var api = {
      push: push,
      start: start,
      stop: function () { return stopRecording('api'); },
      destroy: destroy,
      getState: getState,
      version: VERSION
    };
    container.__dvMotionRecorder = api;
    return api;
  }

  var api = {
    mount: mount,
    version: VERSION,
    defaults: DEFAULT_OPTIONS
  };
  if (typeof window !== 'undefined') {
    window.MotionRecorder = api;
  } else if (typeof globalThis !== 'undefined') {
    globalThis.MotionRecorder = api;
  }
  root.MotionRecorder = api;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
