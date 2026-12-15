"""Self-contained offline HTML/CSS/JS SPA for the DualVision Head Profile Trial page."""
from __future__ import annotations

HEAD_TRIAL_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DualVision 头模试录 &amp; 三模板对比</title>
<style>
  :root {
    --canvas: #020617;
    --surface: #0b1120;
    --panel: #0f172a;
    --elevated: #162033;
    --border: #1e293b;
    --border-strong: #334155;
    --ink: #f8fafc;
    --muted: #94a3b8;
    --dim: #64748b;
    --cyan: #22d3ee;
    --green: #34d399;
    --amber: #fbbf24;
    --violet: #a78bfa;
    --rose: #fb7185;
    --font-sans: -apple-system, BlinkMacSystemFont, "PingFang SC", "SF Pro Display", "Segoe UI", sans-serif;
    --font-mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, Consolas, monospace;
    --radius-sm: 6px;
    --radius-md: 10px;
    --radius-lg: 14px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--canvas); color: var(--ink);
    font-family: var(--font-sans); font-size: 13.5px; line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  a { color: var(--cyan); text-decoration: none; }

  header {
    position: sticky; top: 0; z-index: 30;
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; flex-wrap: wrap;
    padding: 10px 18px;
    background: rgba(11, 17, 32, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .brand-mark {
    width: 28px; height: 28px; border-radius: 8px;
    background: linear-gradient(135deg, rgba(34,211,238,0.18), rgba(52,211,153,0.18));
    border: 1px solid rgba(34,211,238,0.35);
    display: grid; place-items: center;
  }
  header h1 { margin: 0; font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }
  .hdr-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

  .chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    background: var(--panel); border: 1px solid var(--border-strong);
    font-size: 12px; color: var(--muted); white-space: nowrap;
  }
  .chip.ok { border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.10); color: #d1fae5; }
  .chip.warn { border-color: rgba(251,191,36,0.45); background: rgba(251,191,36,0.10); color: #fef3c7; }
  .chip.danger { border-color: rgba(251,113,133,0.50); background: rgba(251,113,133,0.12); color: #ffe4e6; }
  .chip.cyan { border-color: rgba(34,211,238,0.45); background: rgba(34,211,238,0.10); color: #cffafe; }
  .led { width: 8px; height: 8px; border-radius: 50%; background: var(--dim); display: inline-block; }
  .led.green { background: var(--green); box-shadow: 0 0 8px rgba(52,211,153,0.7); }
  .led.amber { background: var(--amber); box-shadow: 0 0 8px rgba(251,191,36,0.6); }
  .led.rose { background: var(--rose); box-shadow: 0 0 8px rgba(251,113,133,0.7); }
  .led.cyan { background: var(--cyan); box-shadow: 0 0 8px rgba(34,211,238,0.7); }

  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    padding: 7px 13px; border-radius: var(--radius-sm);
    border: 1px solid var(--border-strong); background: var(--elevated);
    color: var(--ink); font-size: 12.5px; font-weight: 500;
    cursor: pointer; transition: background 0.14s, border-color 0.14s, opacity 0.14s;
    white-space: nowrap;
  }
  .btn:hover:not(:disabled) { background: #1e2d45; border-color: #475569; }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-lg { padding: 10px 16px; font-size: 13.5px; font-weight: 600; width: 100%; }
  .btn-cyan { background: rgba(34,211,238,0.16); border-color: rgba(34,211,238,0.55); color: #cffafe; }
  .btn-cyan:hover:not(:disabled) { background: rgba(34,211,238,0.26); }
  .btn-green { background: rgba(52,211,153,0.16); border-color: rgba(52,211,153,0.55); color: #d1fae5; }
  .btn-green:hover:not(:disabled) { background: rgba(52,211,153,0.26); }
  .btn-amber { background: rgba(251,191,36,0.16); border-color: rgba(251,191,36,0.55); color: #fef3c7; }
  .btn-amber:hover:not(:disabled) { background: rgba(251,191,36,0.26); }
  .btn-rose { background: rgba(251,113,133,0.16); border-color: rgba(251,113,133,0.55); color: #ffe4e6; }
  .btn-rose:hover:not(:disabled) { background: rgba(251,113,133,0.26); }
  .btn-ghost {
    padding: 6px 11px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: transparent;
    color: var(--muted); font-size: 12px; cursor: pointer;
  }
  .btn-ghost:hover:not(:disabled) { color: var(--ink); border-color: var(--border-strong); background: var(--panel); }

  input[type="text"], input[type="url"], select {
    background: var(--canvas); color: var(--ink);
    border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
    padding: 6px 10px; font-size: 12.5px; font-family: inherit;
  }
  input[type="text"]:focus, input[type="url"]:focus, select:focus {
    outline: none; border-color: var(--cyan);
  }

  main {
    max-width: 1520px; margin: 0 auto; padding: 16px 18px 40px;
    display: flex; flex-direction: column; gap: 16px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 14px 16px;
  }
  .card-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; flex-wrap: wrap; margin-bottom: 10px;
  }
  .card-title { margin: 0; font-size: 14.5px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .step-badge {
    width: 22px; height: 22px; border-radius: 50%;
    display: inline-grid; place-items: center;
    background: rgba(34,211,238,0.16); border: 1px solid rgba(34,211,238,0.5);
    color: var(--cyan); font-size: 12px; font-weight: 700;
  }
  .step-badge.done { background: rgba(52,211,153,0.2); border-color: rgba(52,211,153,0.6); color: var(--green); }

  .config-bar {
    display: none; flex-wrap: wrap; gap: 10px; align-items: flex-end;
    padding: 12px 14px; background: var(--panel);
    border: 1px solid var(--border-strong); border-radius: var(--radius-md);
  }
  .config-bar.open { display: flex; }
  .field { display: flex; flex-direction: column; gap: 4px; min-width: 210px; flex: 1; }
  .field label { font-size: 11.5px; color: var(--muted); }

  .workspace-grid {
    display: grid; grid-template-columns: minmax(0, 1.32fr) minmax(360px, 0.95fr);
    gap: 16px; align-items: start;
  }
  @media (max-width: 1120px) {
    .workspace-grid { grid-template-columns: 1fr; }
  }

  .stage-col, .rail-col { display: flex; flex-direction: column; gap: 14px; }

  .cam-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px;
  }
  .cam-grid.solo-0 { grid-template-columns: 1fr; }
  .cam-grid.solo-0 .cam-box[data-cam="1"] { display: none; }
  .cam-grid.solo-1 { grid-template-columns: 1fr; }
  .cam-grid.solo-1 .cam-box[data-cam="0"] { display: none; }

  .cam-box {
    position: relative; aspect-ratio: 16 / 9;
    background: #030712; border: 1px solid var(--border);
    border-radius: var(--radius-md); overflow: hidden;
  }
  .cam-box img, .cam-box video {
    position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: contain; display: none;
  }
  .cam-box img.visible, .cam-box video.visible { display: block; }
  .cam-box.mirrored img, .cam-box.mirrored video { transform: scaleX(-1); }
  .cam-tag {
    position: absolute; top: 8px; left: 8px; z-index: 3;
    padding: 3px 8px; border-radius: 6px;
    background: rgba(2, 6, 23, 0.78); border: 1px solid var(--border-strong);
    font-size: 11.5px; color: var(--ink);
  }
  .cam-seq {
    position: absolute; top: 8px; right: 8px; z-index: 3;
    padding: 3px 8px; border-radius: 6px;
    background: rgba(2, 6, 23, 0.78); border: 1px solid var(--border);
    font-size: 11px; color: var(--muted);
  }
  .cam-seq.stale { border-color: rgba(251,191,36,0.6); color: var(--amber); }
  .cam-empty {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 4px;
    color: var(--dim); font-size: 12px; text-align: center; padding: 12px;
  }

  .hud-strip {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    justify-content: space-between; margin-top: 10px;
    padding-top: 10px; border-top: 1px solid var(--border);
  }

  .notice {
    padding: 9px 12px; border-radius: var(--radius-md);
    border: 1px solid var(--border-strong); background: var(--panel);
    color: var(--muted); font-size: 12.5px;
  }
  .notice strong { color: var(--ink); display: block; margin-bottom: 2px; }
  .notice.ok { border-color: rgba(52,211,153,0.45); background: rgba(52,211,153,0.09); color: #d1fae5; }
  .notice.warn { border-color: rgba(251,191,36,0.45); background: rgba(251,191,36,0.09); color: #fef3c7; }
  .notice.danger { border-color: rgba(251,113,133,0.5); background: rgba(251,113,133,0.11); color: #ffe4e6; }
  .notice.info { border-color: rgba(34,211,238,0.45); background: rgba(34,211,238,0.09); color: #cffafe; }

  .pose-grid {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px;
  }
  @media (max-width: 640px) {
    .pose-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .pose-pill {
    padding: 8px 6px; border-radius: var(--radius-md);
    border: 1px solid var(--border-strong); background: var(--panel);
    text-align: center; display: flex; flex-direction: column; gap: 3px;
    transition: border-color 0.15s, background 0.15s;
  }
  .pose-pill .p-name { font-size: 12px; font-weight: 600; color: var(--ink); }
  .pose-pill .p-cnt { font-size: 12px; color: var(--muted); }
  .pose-pill.pass { border-color: rgba(52,211,153,0.6); background: rgba(52,211,153,0.12); }
  .pose-pill.pass .p-cnt { color: var(--green); }
  .pose-pill.short { border-color: rgba(251,191,36,0.55); background: rgba(251,191,36,0.10); }
  .pose-pill.short .p-cnt { color: var(--amber); }
  .pose-pill.live-hit { box-shadow: 0 0 0 2px rgba(34,211,238,0.7); border-color: var(--cyan); }

  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }

  .mesh-pair-list {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 10px; margin-top: 10px;
  }
  .mesh-pair-card {
    background: var(--panel); border: 1px solid var(--border-strong);
    border-radius: var(--radius-md); padding: 8px;
    display: flex; flex-direction: column; gap: 6px;
  }
  .mesh-pair-thumbs { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .mesh-pair-thumbs img {
    width: 100%; aspect-ratio: 4 / 3; object-fit: cover;
    border-radius: 5px; background: #030712; border: 1px solid var(--border);
  }
  .mesh-pair-meta {
    font-size: 11px; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
  }

  .results-grid {
    display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(360px, 1fr);
    gap: 16px; align-items: stretch;
  }
  @media (max-width: 1160px) {
    .results-grid { grid-template-columns: 1fr; }
  }

  .cmp-table-wrap { overflow-x: auto; }
  table.cmp-table {
    width: 100%; border-collapse: collapse; font-size: 12.5px;
  }
  table.cmp-table th, table.cmp-table td {
    padding: 8px 10px; border-bottom: 1px solid var(--border);
    text-align: left; vertical-align: middle;
  }
  table.cmp-table th {
    background: var(--panel); color: var(--muted); font-weight: 600;
    font-size: 12px; position: sticky; top: 0;
  }
  table.cmp-table td.val { font-family: var(--font-mono); color: var(--ink); }
  table.cmp-table td.empty-bin { color: var(--amber); font-style: italic; }
  table.cmp-table tr.section-row td {
    background: rgba(30,41,59,0.45); color: var(--cyan);
    font-weight: 600; font-size: 11.5px; letter-spacing: 0.3px;
  }

  .viewer-box {
    display: flex; flex-direction: column; gap: 10px; height: 100%;
  }
  .viewer-frame-wrap {
    position: relative; flex: 1; min-height: 430px;
    border-radius: var(--radius-md); overflow: hidden;
    border: 1px solid var(--border-strong); background: #030712;
  }
  .viewer-frame-wrap iframe {
    width: 100%; height: 100%; min-height: 430px; border: 0; display: block;
  }
  .viewer-placeholder {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 8px;
    padding: 20px; text-align: center; color: var(--muted);
  }

  .stat-row {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px;
  }
  .stat-tile {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: var(--radius-sm); padding: 8px 10px;
  }
  .stat-tile span { display: block; font-size: 11px; color: var(--dim); }
  .stat-tile strong { font-size: 13px; color: var(--ink); }

  .seg-group {
    display: inline-flex; background: var(--panel); border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm); padding: 2px; gap: 2px;
  }
  .seg-btn {
    border: 0; background: transparent; color: var(--muted);
    padding: 4px 9px; border-radius: 4px; font-size: 11.5px; cursor: pointer;
  }
  .seg-btn.active { background: var(--elevated); color: var(--ink); }
  .toggle-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 9px; border-radius: var(--radius-sm);
    background: var(--panel); border: 1px solid var(--border);
    font-size: 12px; color: var(--muted); cursor: pointer;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-mark" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
        <circle cx="5" cy="8" r="3.1" stroke="#22D3EE" stroke-width="1.5"/>
        <circle cx="11" cy="8" r="3.1" stroke="#34D399" stroke-width="1.5"/>
      </svg>
    </div>
    <h1>头模试录 &amp; 三模板对比</h1>
    <span class="chip cyan">隔离试录 · 不改正式档案</span>
    <span class="chip" id="hdr-daemon-chip"><i class="led" id="hdr-daemon-led"></i><span id="hdr-daemon-text">检测板端中…</span></span>
    <span class="chip" id="hdr-v2-chip">V2 FP16: —</span>
    <span class="chip" id="hdr-calib-chip">DVSC: —</span>
    <span class="chip" id="hdr-transport-chip">预览: JPEG</span>
  </div>
  <div class="hdr-right">
    <select id="trial-select" aria-label="选择试录会话"></select>
    <button type="button" class="btn btn-cyan" id="btn-new-trial">新建试录</button>
    <button type="button" class="btn-ghost" id="btn-toggle-cfg">板端地址 / WebRTC</button>
    <a class="btn-ghost" href="/">← 返回工作台</a>
  </div>
</header>

<main>
  <!-- Daemon & WebRTC Transport Config Strip -->
  <section id="config-bar" class="config-bar" aria-label="板端与预览配置">
    <div class="field">
      <label for="cfg-daemon-url">单拥有者板端 daemon 地址（HTTP）</label>
      <input type="url" id="cfg-daemon-url" placeholder="http://192.168.0.23:8765" />
    </div>
    <div class="field">
      <label for="cfg-rtc-cam0">左目 WebRTC (WHEP URL，留空自动用双路 JPEG 预览)</label>
      <input type="url" id="cfg-rtc-cam0" placeholder="可选：http://192.168.0.23:8889/cam0/whep" />
    </div>
    <div class="field">
      <label for="cfg-rtc-cam1">右目 WebRTC (WHEP URL，留空自动用双路 JPEG 预览)</label>
      <input type="url" id="cfg-rtc-cam1" placeholder="可选：http://192.168.0.23:8889/cam1/whep" />
    </div>
    <button type="button" class="btn btn-cyan" id="btn-save-cfg">保存并连接</button>
  </section>

  <!-- Daemon Status Banner (shown when board needs update / disconnected) -->
  <div id="daemon-banner" class="notice warn" style="display:none;"></div>

  <!-- Main Capture & Guided Workflow -->
  <section class="workspace-grid">
    <!-- Left Column: Dual Preview Stage + Native Mesh Capture -->
    <div class="stage-col">
      <div class="card">
        <div class="card-head">
          <h2 class="card-title">双路实时取景（单拥有者共享只读预览）</h2>
          <div class="btn-row">
            <div class="seg-group" role="group" aria-label="画面布局">
              <button type="button" class="seg-btn active" data-layout="dual">双目</button>
              <button type="button" class="seg-btn" data-layout="solo-0">左目</button>
              <button type="button" class="seg-btn" data-layout="solo-1">右目</button>
            </div>
            <label class="toggle-pill"><input type="checkbox" id="chk-mirror" /> 镜像</label>
            <button type="button" class="btn btn-cyan" id="btn-preview-toggle">开启预览</button>
          </div>
        </div>

        <div id="ht-cam-grid" class="cam-grid">
          <div class="cam-box" id="ht-cam-box-0" data-cam="0">
            <span class="cam-tag">CAM0 · 左目</span>
            <span class="cam-seq mono" id="ht-seq-0">seq —</span>
            <img id="ht-prev-0" alt="CAM0 preview" />
            <video id="ht-rtc-0" autoplay playsinline muted></video>
            <div class="cam-empty" id="ht-empty-0">
              <strong>CAM0 预览待机</strong>
              <span>点击「开启预览」连接板端单拥有者画面</span>
            </div>
          </div>
          <div class="cam-box" id="ht-cam-box-1" data-cam="1">
            <span class="cam-tag">CAM1 · 右目</span>
            <span class="cam-seq mono" id="ht-seq-1">seq —</span>
            <img id="ht-prev-1" alt="CAM1 preview" />
            <video id="ht-rtc-1" autoplay playsinline muted></video>
            <div class="cam-empty" id="ht-empty-1">
              <strong>CAM1 预览待机</strong>
              <span>仅用于取景对准；录制与网格使用原生同步帧</span>
            </div>
          </div>
        </div>

        <div class="hud-strip">
          <div class="btn-row">
            <span class="chip mono" id="hud-fps">FPS — · 同步 — ms</span>
            <span class="chip" id="hud-faces">人脸: CAM0 — / CAM1 —</span>
            <span class="chip cyan mono" id="hud-pose">偏航 —° / 俯仰 —°</span>
            <span class="chip" id="hud-live-bin">实时姿态估算: —</span>
          </div>
          <span class="mono" style="font-size:11px; color:var(--dim);" id="hud-pair-seq">pair_seq —</span>
        </div>
        <div style="font-size:11.5px; color:var(--dim); margin-top:8px;">
          注：480×270 预览流仅供取景与实时估算；录入覆盖验收以板端封口后的原生 FaceMesh V2 FP16 记录为准，3D 网格图像由板端直接复制同步原分辨率 RAW10 并按标定方向解码。
        </div>
      </div>

      <!-- Native Paired RAW10 Snapshot Capture for 3D Mesh -->
      <div class="card">
        <div class="card-head">
          <h2 class="card-title">同步原分辨率双目抓拍（供 3D 头颈网格重建）</h2>
          <span class="chip mono" id="mesh-pairs-count">已抓拍 0 组原图</span>
        </div>
        <div class="btn-row" style="justify-content:space-between;">
          <div class="btn-row">
            <label class="toggle-pill" style="cursor:default;">
              姿态标签
              <select id="snap-pose-hint" style="background:transparent;border:0;padding:0 4px;">
                <option value="front">正面 0°</option>
                <option value="left">左转 +45°</option>
                <option value="right">右转 -45°</option>
                <option value="up">抬头 +15°</option>
                <option value="down">低头 -15°</option>
              </select>
            </label>
            <button type="button" class="btn btn-cyan" id="btn-capture-mesh-pair">抓取同步原图（RAW10）</button>
          </div>
          <span style="font-size:12px; color:var(--muted);">建议至少抓拍正面 + 左右侧脸各 1 组；网格失败时可随时补拍并单独重试</span>
        </div>
        <div id="snap-msg" class="notice" style="margin-top:10px; display:none;"></div>
        <div id="mesh-pair-list" class="mesh-pair-list"></div>
      </div>
    </div>

    <!-- Right Column: 3-Step Guided Rail -->
    <aside class="rail-col">
      <!-- STEP 1: Enrollment Recording -->
      <div class="card" id="card-step-1">
        <div class="card-head">
          <h2 class="card-title"><span class="step-badge" id="badge-step-1">1</span>跟着网页录入（5 姿态覆盖）</h2>
          <span class="chip mono" id="enroll-summary-chip">0/5 档达标</span>
        </div>
        <div id="enroll-pose-grid" class="pose-grid">
          <div class="pose-pill" data-bin="front"><span class="p-name">正面 0°</span><span class="p-cnt mono" id="cnt-front">0 / ≥2</span></div>
          <div class="pose-pill" data-bin="left"><span class="p-name">左转 +45°</span><span class="p-cnt mono" id="cnt-left">0 / ≥2</span></div>
          <div class="pose-pill" data-bin="right"><span class="p-name">右转 -45°</span><span class="p-cnt mono" id="cnt-right">0 / ≥2</span></div>
          <div class="pose-pill" data-bin="up"><span class="p-name">抬头 +15°</span><span class="p-cnt mono" id="cnt-up">0 / ≥2</span></div>
          <div class="pose-pill" data-bin="down"><span class="p-name">低头 -15°</span><span class="p-cnt mono" id="cnt-down">0 / ≥2</span></div>
        </div>
        <div id="enroll-guide-box" class="notice info" style="margin-top:10px;">
          <strong>准备录入</strong>
          点击下方「开始录入录制」，依次缓慢完成正面、左转、右转、抬头、低头。封片后按原生坐标与置信度×glare≥0.35 验收，哪一档不足只补录那一档。
        </div>
        <div class="btn-row" style="margin-top:10px;">
          <button type="button" class="btn btn-cyan" id="btn-enroll-start" style="flex:1;">开始录入录制</button>
          <button type="button" class="btn btn-green" id="btn-enroll-stop" style="flex:1; display:none;">结束并验收录入</button>
          <button type="button" class="btn btn-rose" id="btn-enroll-cancel" style="display:none;">取消</button>
          <button type="button" class="btn-ghost" id="btn-enroll-reset">清空重录</button>
        </div>
        <div class="mono" style="font-size:11.5px; color:var(--dim); margin-top:8px;" id="enroll-meta">
          片段: 0 · 原始双目对: 0 · 有效对: 0
        </div>
      </div>

      <!-- STEP 2: Independent Holdout Recording -->
      <div class="card" id="card-step-2">
        <div class="card-head">
          <h2 class="card-title"><span class="step-badge" id="badge-step-2">2</span>另录独立验证段（静止 → 转头）</h2>
          <span class="chip" id="holdout-summary-chip">待录制</span>
        </div>
        <div id="holdout-guide-box" class="notice">
          <strong>操作顺序</strong>
          1. 录入封口后点击「开始录验证段」并先保持头部完全静止 2~3 秒；<br/>
          2. 点击「标记开始转头」（板端锁定真实 pair_seq 切点）后再缓慢多角度转头；<br/>
          3. 点击「结束并验收验证段」，严格校验与录入段零重叠帧。
        </div>
        <div class="btn-row" style="margin-top:10px;">
          <button type="button" class="btn btn-cyan" id="btn-holdout-start" style="flex:1;">开始录验证段（先静止）</button>
          <button type="button" class="btn btn-amber" id="btn-holdout-mark" style="flex:1; display:none;">标记开始转头</button>
          <button type="button" class="btn btn-green" id="btn-holdout-stop" style="flex:1; display:none;">结束并验收</button>
          <button type="button" class="btn btn-rose" id="btn-holdout-cancel" style="display:none;">取消</button>
          <button type="button" class="btn-ghost" id="btn-holdout-reset">重录验证段</button>
        </div>
        <div class="mono" style="font-size:11.5px; color:var(--dim); margin-top:8px;" id="holdout-meta">
          留出帧数: 0 · 静止切点: 未标记
        </div>
      </div>

      <!-- STEP 3: Independent Compare & Mesh Jobs -->
      <div class="card" id="card-step-3">
        <div class="card-head">
          <h2 class="card-title"><span class="step-badge" id="badge-step-3">3</span>生成对比报告 &amp; 3D 网格</h2>
          <span class="chip" id="jobs-summary-chip">独立作业</span>
        </div>
        <div style="display:flex; flex-direction:column; gap:8px;">
          <div class="field" style="min-width:0;">
            <label for="existing-tpl-select">参与对比的现有个人模板（只读，不会激活或覆盖）</label>
            <select id="existing-tpl-select">
              <option value="__none__">无现有个人模板（仅对比通用 vs 候选）</option>
            </select>
          </div>
          <div class="btn-row">
            <button type="button" class="btn btn-green" id="btn-run-compare" style="flex:1;">运行三模板对比</button>
            <button type="button" class="btn btn-cyan" id="btn-run-mesh" style="flex:1;">重建 3D 头颈网格</button>
          </div>
          <div id="jobs-msg" class="notice" style="display:none;"></div>
        </div>
      </div>
    </aside>
  </section>

  <!-- Bottom Results Area (Same Page: 3-Template Comparison Table + Rotatable 3D Head/Neck Viewer) -->
  <section class="results-grid">
    <!-- Three-Template Comparison Report -->
    <div class="card">
      <div class="card-head">
        <h2 class="card-title">三模板同帧验证对比（通用 / 现有 / 候选）</h2>
        <div class="btn-row">
          <span class="chip mono" id="cmp-denom-chip">配对分母: —</span>
          <button type="button" class="btn-ghost" id="btn-retry-compare">重跑对比</button>
        </div>
      </div>
      <div id="cmp-alerts" style="display:flex; flex-direction:column; gap:8px; margin-bottom:10px;"></div>
      <div id="cmp-empty" class="notice">
        完成第 1 步录入验收与第 2 步独立留出录制后，点击「运行三模板对比」即可在此并排查看通用模板、现有个人模板与候选模板在完全相同验证帧上的误差与静止抖动。
      </div>
      <div id="cmp-table-wrap" class="cmp-table-wrap" style="display:none;">
        <table class="cmp-table">
          <thead>
            <tr>
              <th style="width:31%;">验证指标</th>
              <th style="width:23%;">通用模板 (Generic)</th>
              <th style="width:23%;">现有个人 (Existing)</th>
              <th style="width:23%;">本次候选 (Candidate)</th>
            </tr>
          </thead>
          <tbody id="cmp-tbody"></tbody>
        </table>
      </div>
    </div>

    <!-- Interactive Rotatable 3D Head & Neck Viewer -->
    <div class="card viewer-box">
      <div class="card-head">
        <h2 class="card-title">3D 头颈网格（可拖动旋转）</h2>
        <div class="btn-row">
          <button type="button" class="btn-ghost" id="btn-retry-mesh">单独重试网格</button>
          <a class="btn-ghost" id="link-mesh-full" href="#" target="_blank" rel="noopener" style="display:none;">新标签打开</a>
        </div>
      </div>
      <div class="stat-row" id="mesh-metrics-row" style="display:none;">
        <div class="stat-tile"><span>参与视角</span><strong class="mono" id="mesh-m-views">—</strong></div>
        <div class="stat-tile"><span>表面拟合 RMSE</span><strong class="mono" id="mesh-m-surf">— mm</strong></div>
        <div class="stat-tile"><span>锚点拟合 RMSE</span><strong class="mono" id="mesh-m-anch">— mm</strong></div>
      </div>
      <div id="mesh-error-banner" class="notice danger" style="display:none;"></div>
      <div class="viewer-frame-wrap">
        <iframe id="ht-viewer-frame" title="Head Profile Trial 3D Viewer" src="about:blank"></iframe>
        <div id="viewer-placeholder" class="viewer-placeholder">
          <strong style="color:var(--ink);">3D 头颈网格待生成</strong>
          <span>先在上方「抓取同步原图（RAW10）」至少拍 1 组原生双目图像，再点击「重建 3D 头颈网格」。产物仅保存在本试录私有目录中。</span>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var esc = function (s) {
    return String(s === undefined || s === null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  };
  var fmtNum = function (v, d) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(d === undefined ? 2 : d) : "—";
  };
  var fmtPct = function (v) {
    return typeof v === "number" && Number.isFinite(v) ? (v * 100).toFixed(1) + "%" : "—";
  };
  var fmtP50P95 = function (obj, unit, d) {
    if (!obj || typeof obj.p50 !== "number") return null;
    return fmtNum(obj.p50, d) + " / " + fmtNum(obj.p95, d) + (unit ? (" " + unit) : "");
  };

  var POSE_BINS = ["front", "left", "right", "up", "down"];
  var POSE_CN = {
    front: "正面 0°",
    left: "左转 +45°",
    right: "右转 -45°",
    up: "抬头 +15°",
    down: "低头 -15°",
  };
  var POSE_ACTION_HINT = {
    front: "请正对镜头保持自然平视（正面 0°）",
    left: "请缓慢向左转头约 45°（露出右侧脸）",
    right: "请缓慢向右转头约 45°（露出左侧脸）",
    up: "请微微抬头约 15°~20°",
    down: "请微微低头约 15°~20°",
  };

  async function apiGet(url, timeoutMs) {
    var ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, timeoutMs || 4000) : null;
    try {
      var opts = { cache: "no-store" };
      if (ctrl) opts.signal = ctrl.signal;
      var r = await fetch(url, opts);
      var data = await r.json();
      if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
      return data;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  async function apiPost(url, payload) {
    var r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    var data = await r.json();
    if (!r.ok) {
      var err = new Error(data.error || ("HTTP " + r.status));
      err.status = r.status;
      throw err;
    }
    return data;
  }

  function newReqId(prefix) {
    return (prefix || "req") + "_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  }

  var state = {
    trialId: null,
    trial: null,
    daemon: null,
    previewOn: false,
    previewAbort: false,
    blobUrls: [null, null],
    lastSeq: ["", ""],
    sameSeqTicks: [0, 0],
    rtcPeers: [null, null],
    loadedViewerUrl: "",
    busyAction: false,
  };

  function getUrlTrialId() {
    var params = new URLSearchParams(window.location.search);
    return params.get("trial") || "";
  }
  function setUrlTrialId(tid) {
    if (!tid) return;
    var url = new URL(window.location.href);
    url.searchParams.set("trial", tid);
    window.history.replaceState(null, "", url.toString());
  }

  /* Layout & Mirror Controls */
  document.querySelectorAll(".seg-btn[data-layout]").forEach(function (btn) {
    btn.onclick = function () {
      document.querySelectorAll(".seg-btn[data-layout]").forEach(function (b) { b.classList.remove("active"); });
      btn.classList.add("active");
      var grid = $("ht-cam-grid");
      grid.className = "cam-grid" + (btn.dataset.layout === "dual" ? "" : (" " + btn.dataset.layout));
    };
  });
  $("chk-mirror").onchange = function () {
    var on = $("chk-mirror").checked;
    $("ht-cam-box-0").classList.toggle("mirrored", on);
    $("ht-cam-box-1").classList.toggle("mirrored", on);
  };
  $("btn-toggle-cfg").onclick = function () {
    $("config-bar").classList.toggle("open");
  };

  /* Dual Preview Transport (WebRTC WHEP target + JPEG fallback with X-DV-Seq freshness) */
  function stopWebRtc() {
    for (var i = 0; i < 2; i++) {
      if (state.rtcPeers[i]) {
        try { state.rtcPeers[i].close(); } catch (e) {}
        state.rtcPeers[i] = null;
      }
      var vid = $("ht-rtc-" + i);
      if (vid) {
        vid.srcObject = null;
        vid.classList.remove("visible");
      }
    }
  }

  async function tryStartWebRtcOne(camIdx, whepUrl) {
    if (!whepUrl || typeof RTCPeerConnection === "undefined") return false;
    var pc = new RTCPeerConnection({ iceServers: [] });
    state.rtcPeers[camIdx] = pc;
    pc.addTransceiver("video", { direction: "recvonly" });
    var vid = $("ht-rtc-" + camIdx);
    pc.ontrack = function (ev) {
      if (ev.streams && ev.streams[0]) {
        vid.srcObject = ev.streams[0];
        vid.classList.add("visible");
        $("ht-prev-" + camIdx).classList.remove("visible");
        $("ht-empty-" + camIdx).style.display = "none";
        $("ht-seq-" + camIdx).textContent = "WebRTC";
        $("ht-seq-" + camIdx).classList.remove("stale");
      }
    };
    var offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    var resp = await fetch(whepUrl, {
      method: "POST",
      headers: { "Content-Type": "application/sdp" },
      body: pc.localDescription.sdp,
    });
    if (!resp.ok) throw new Error("WHEP HTTP " + resp.status);
    var answerSdp = await resp.text();
    await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
    return true;
  }

  async function pollPreviewCam(camIdx) {
    while (state.previewOn && !state.previewAbort) {
      try {
        var r = await fetch("/api/head-trial/preview/cam" + camIdx + "?t=" + Date.now(), { cache: "no-store" });
        if (r.ok) {
          var seq = r.headers.get("X-DV-Seq") || "";
          var blob = await r.blob();
          if (state.blobUrls[camIdx]) {
            URL.revokeObjectURL(state.blobUrls[camIdx]);
          }
          var nextUrl = URL.createObjectURL(blob);
          state.blobUrls[camIdx] = nextUrl;
          var img = $("ht-prev-" + camIdx);
          img.src = nextUrl;
          img.classList.add("visible");
          $("ht-empty-" + camIdx).style.display = "none";

          var seqEl = $("ht-seq-" + camIdx);
          if (seq && seq === state.lastSeq[camIdx]) {
            state.sameSeqTicks[camIdx]++;
          } else {
            state.lastSeq[camIdx] = seq;
            state.sameSeqTicks[camIdx] = 0;
          }
          var stale = state.sameSeqTicks[camIdx] >= 8;
          seqEl.textContent = (seq ? ("seq #" + seq) : "live") + (stale ? " · 停滞" : "");
          seqEl.classList.toggle("stale", stale);
        }
      } catch (e) {
        $("ht-seq-" + camIdx).textContent = "断连";
        $("ht-seq-" + camIdx).classList.add("stale");
      }
      await new Promise(function (res) { setTimeout(res, 110); });
    }
  }

  async function startPreview() {
    if (state.previewOn) return;
    state.previewOn = true;
    state.previewAbort = false;
    $("btn-preview-toggle").textContent = "暂停预览";
    $("btn-preview-toggle").className = "btn btn-amber";

    var d = state.daemon || {};
    var rtcOk = false;
    if (d.webrtc_cam0_url && d.webrtc_cam1_url) {
      try {
        await Promise.all([
          tryStartWebRtcOne(0, d.webrtc_cam0_url),
          tryStartWebRtcOne(1, d.webrtc_cam1_url),
        ]);
        rtcOk = true;
        $("hdr-transport-chip").textContent = "预览: WebRTC";
        $("hdr-transport-chip").className = "chip ok";
      } catch (e) {
        stopWebRtc();
        rtcOk = false;
      }
    }
    if (!rtcOk) {
      $("hdr-transport-chip").textContent = "预览: 双路 JPEG";
      $("hdr-transport-chip").className = "chip cyan";
      pollPreviewCam(0);
      pollPreviewCam(1);
    }
  }

  function stopPreview() {
    state.previewOn = false;
    state.previewAbort = true;
    stopWebRtc();
    $("btn-preview-toggle").textContent = "开启预览";
    $("btn-preview-toggle").className = "btn btn-cyan";
    for (var i = 0; i < 2; i++) {
      $("ht-prev-" + i).classList.remove("visible");
      $("ht-empty-" + i).style.display = "flex";
      $("ht-seq-" + i).textContent = "seq —";
      $("ht-seq-" + i).classList.remove("stale");
    }
  }
  $("btn-preview-toggle").onclick = function () {
    if (state.previewOn) stopPreview();
    else startPreview();
  };

  /* Render Daemon Status */
  function renderDaemon(d) {
    state.daemon = d;
    if (!d) return;
    var connected = !!d.connected;
    $("hdr-daemon-led").className = "led " + (connected ? (d.trial_api_enabled ? "green" : "amber") : "rose");
    $("hdr-daemon-text").textContent = connected
      ? (d.trial_api_enabled ? "板端已连接" : "板端已连接（试录未开启）")
      : "板端未连接";
    $("hdr-daemon-chip").className = "chip " + (connected ? (d.trial_api_enabled ? "ok" : "warn") : "danger");

    $("hdr-v2-chip").textContent = "V2 FP16: " + (d.v2_fp16_active ? "就绪" : "不可用");
    $("hdr-v2-chip").className = "chip " + (d.v2_fp16_active ? "ok" : "warn");

    var crc = d.local_calib_crc32 || "";
    $("hdr-calib-chip").textContent = crc
      ? ("DVSC " + crc + (connected ? (d.calib_matches_daemon ? " ✓" : " ⚠不符") : ""))
      : "缺少 DVSC";
    $("hdr-calib-chip").className = "chip " + (crc ? (connected && d.trial_api_enabled && !d.calib_matches_daemon ? "danger" : "ok") : "danger");

    var banner = $("daemon-banner");
    if (d.error) {
      banner.className = "notice " + (connected ? "warn" : "danger");
      banner.innerHTML = "<strong>" + (connected ? "板端试录接口未启用" : "板端连接提示") + "</strong>" + esc(d.error);
      banner.style.display = "block";
    } else if (connected && !d.trial_api_enabled) {
      banner.className = "notice warn";
      banner.innerHTML = "<strong>板端试录接口未开启</strong>请在板端启动 <code>dualvisiond</code> 时加上 <code>--trial-dir /userdata/dualvision/trial_tmp</code>。";
      banner.style.display = "block";
    } else {
      banner.style.display = "none";
    }

    if (!state.previewOn) {
      $("hdr-transport-chip").textContent = d.preview_transport === "webrtc" ? "预览: WebRTC 就绪" : "预览: 双路 JPEG";
    }

    var dt = d.daemon_trial || {};
    $("hud-pair-seq").textContent = "pair_seq #" + (dt.latest_pair_seq || 0);

    var live = d.live;
    if (live) {
      $("hud-fps").textContent = "FPS " + fmtNum(live.fps, 1) + " · 同步 " + fmtNum(live.sync_delta_ms, 2) + " ms";
      $("hud-faces").textContent = "人脸: CAM0 " + (live.cam0_face_ok ? "✓" : "—") + " / CAM1 " + (live.cam1_face_ok ? "✓" : "—");
      $("hud-faces").className = "chip " + (live.cam0_face_ok && live.cam1_face_ok ? "ok" : "");
      $("hud-pose").textContent = "偏航 " + fmtNum(live.yaw_deg, 1) + "° / 俯仰 " + fmtNum(live.pitch_deg, 1) + "°";
      $("hud-live-bin").textContent = "实时姿态估算: " + (live.estimated_pose_label || "—");
      $("hud-live-bin").className = "chip " + (live.estimated_pose_bin ? "cyan" : "");
      POSE_BINS.forEach(function (b) {
        var el = document.querySelector('#enroll-pose-grid .pose-pill[data-bin="' + b + '"]');
        if (el) el.classList.toggle("live-hit", live.estimated_pose_bin === b);
      });
    } else {
      $("hud-fps").textContent = "FPS — · 同步 — ms";
      $("hud-faces").textContent = "人脸: CAM0 — / CAM1 —";
      $("hud-pose").textContent = "偏航 —° / 俯仰 —°";
      $("hud-live-bin").textContent = "实时姿态估算: —";
    }
  }

  /* Render Trial State */
  function renderTrial(t) {
    state.trial = t;
    if (!t) return;
    state.trialId = t.trial_id;
    setUrlTrialId(t.trial_id);

    var rec = t.recording || {};
    var isRecEnroll = rec.status === "recording" && rec.kind === "enrollment";
    var isRecHoldout = rec.status === "recording" && rec.kind === "holdout";
    var anyRec = rec.status === "recording";

    /* Step 1: Enrollment */
    var enr = t.enrollment || {};
    var counts = enr.counts_by_pose || {};
    var missing = enr.missing_poses || [];
    var passedBins = 0;
    POSE_BINS.forEach(function (b) {
      var c = Number(counts[b] || 0);
      var ok = c >= 2;
      if (ok) passedBins++;
      $("cnt-" + b).textContent = c + " / ≥2";
      var pill = document.querySelector('#enroll-pose-grid .pose-pill[data-bin="' + b + '"]');
      if (pill) {
        pill.classList.toggle("pass", ok);
        pill.classList.toggle("short", !ok && (enr.clips || []).length > 0);
      }
    });
    $("badge-step-1").classList.toggle("done", !!enr.ready);
    $("enroll-summary-chip").textContent = passedBins + "/5 档达标";
    $("enroll-summary-chip").className = "chip mono " + (enr.ready ? "ok" : ((enr.clips || []).length > 0 ? "warn" : ""));

    var enrGuide = $("enroll-guide-box");
    if (isRecEnroll) {
      enrGuide.className = "notice warn";
      var nextBin = missing.length ? missing[0] : "front";
      enrGuide.innerHTML = "<strong>正在录入录制（已录 " + (rec.recorded_pairs || 0) + " 对）</strong>" +
        esc(POSE_ACTION_HINT[nextBin] || "请依次完成五个姿态") + "；完成后点击「结束并验收录入」。";
    } else if (rec.status === "interrupted" && rec.kind === "enrollment") {
      enrGuide.className = "notice danger";
      enrGuide.innerHTML = "<strong>上次录入已中断</strong>" + esc(rec.error || "请重新录制");
    } else if (enr.last_error) {
      enrGuide.className = "notice danger";
      enrGuide.innerHTML = "<strong>录入验收未通过</strong>" + esc(enr.last_error);
    } else if (enr.ready) {
      enrGuide.className = "notice ok";
      enrGuide.innerHTML = "<strong>5 个姿态全部达标 ✓</strong>每个姿态均已通过原生坐标与置信度×glare≥0.35 验收，可进入第 2 步录制独立留出验证段。";
    } else if ((enr.clips || []).length > 0 && missing.length > 0) {
      enrGuide.className = "notice warn";
      var missNames = missing.map(function (b) { return POSE_CN[b] || b; }).join("、");
      enrGuide.innerHTML = "<strong>缺少姿态：" + esc(missNames) + "</strong>无需重录已达标姿态，点击「仅补录不足姿态」补采缺少的方向即可。";
    } else {
      enrGuide.className = "notice info";
      enrGuide.innerHTML = "<strong>准备录入</strong>点击「开始录入录制」，缓慢完成正面、左转、右转、抬头、低头五个姿态。";
    }

    $("btn-enroll-start").style.display = isRecEnroll ? "none" : "inline-flex";
    $("btn-enroll-start").textContent = ((enr.clips || []).length > 0 && missing.length > 0)
      ? "仅补录不足姿态" : ((enr.clips || []).length > 0 ? "追加录入片段" : "开始录入录制");
    $("btn-enroll-start").disabled = anyRec || state.busyAction;
    $("btn-enroll-stop").style.display = isRecEnroll ? "inline-flex" : "none";
    $("btn-enroll-stop").disabled = state.busyAction;
    $("btn-enroll-cancel").style.display = isRecEnroll ? "inline-flex" : "none";
    $("btn-enroll-reset").disabled = anyRec || !(enr.clips || []).length || state.busyAction;
    $("enroll-meta").textContent = "片段: " + (enr.clips || []).length +
      " · 原始双目对: " + (enr.total_pairs || 0) +
      " · 有效对: " + (enr.usable_pairs || 0);

    /* Step 2: Holdout */
    var hld = t.holdout || {};
    $("badge-step-2").classList.toggle("done", !!hld.ready);
    $("holdout-summary-chip").textContent = isRecHoldout
      ? ("录制中 · " + (rec.recorded_pairs || 0) + " 对")
      : (hld.ready ? ("已验收 · " + hld.holdout_pairs + " 对") : "待录制");
    $("holdout-summary-chip").className = "chip " + (isRecHoldout ? "warn" : (hld.ready ? "ok" : ""));

    var hldGuide = $("holdout-guide-box");
    if (isRecHoldout) {
      if (rec.mark_state === "none") {
        hldGuide.className = "notice warn";
        hldGuide.innerHTML = "<strong>阶段 A：保持完全静止（已录 " + (rec.recorded_pairs || 0) + " 对）</strong>" +
          "请保持头部不动约 2~3 秒，然后点击「标记开始转头」。";
      } else {
        hldGuide.className = "notice info";
        hldGuide.innerHTML = "<strong>阶段 B：已标记转头切点（pair_seq #" + (rec.move_start_pair_seq || "等待新帧") + "）</strong>" +
          "请缓慢向正面、左、右、上、下各角度转动头部，随后点击「结束并验收」。";
      }
    } else if (rec.status === "interrupted" && rec.kind === "holdout") {
      hldGuide.className = "notice danger";
      hldGuide.innerHTML = "<strong>上次留出录制已中断</strong>" + esc(rec.error || "请点击重录验证段");
    } else if (hld.last_error) {
      hldGuide.className = "notice danger";
      hldGuide.innerHTML = "<strong>留出验证未通过</strong>" + esc(hld.last_error);
    } else if (hld.ready) {
      hldGuide.className = "notice ok";
      var statTxt = hld.stationary_valid
        ? ("静止段 pair_seq [" + hld.stationary_pair_range[0] + " .. " + hld.stationary_pair_range[1] + "]（" + hld.stationary_pair_count + " 对）")
        : "未标记有效静止段（将跳过静止抖动指标）";
      hldGuide.innerHTML = "<strong>独立留出验证段已验收 ✓（零重叠帧）</strong>" + esc(statTxt);
    } else {
      hldGuide.className = "notice";
      hldGuide.innerHTML = "<strong>操作顺序</strong>1. 录入封口后点击「开始录验证段」并保持静止 2~3 秒；2. 点击「标记开始转头」后再多角度转头；3. 结束验收。";
    }

    $("btn-holdout-start").style.display = isRecHoldout ? "none" : "inline-flex";
    $("btn-holdout-start").disabled = anyRec || !(enr.clips || []).length || state.busyAction;
    $("btn-holdout-mark").style.display = (isRecHoldout && rec.mark_state === "none") ? "inline-flex" : "none";
    $("btn-holdout-mark").disabled = state.busyAction;
    $("btn-holdout-stop").style.display = isRecHoldout ? "inline-flex" : "none";
    $("btn-holdout-stop").disabled = state.busyAction;
    $("btn-holdout-cancel").style.display = isRecHoldout ? "inline-flex" : "none";
    $("btn-holdout-reset").disabled = anyRec || !hld.ready || state.busyAction;
    $("holdout-meta").textContent = "留出帧数: " + (hld.holdout_pairs || 0) +
      " · 静止切点: " + (hld.stationary_valid && hld.stationary_pair_range
        ? ("[" + hld.stationary_pair_range[0] + ".." + hld.stationary_pair_range[1] + "]")
        : (isRecHoldout && rec.mark_state !== "none" ? ("已打点 #" + (rec.move_start_pair_seq || "待落盘")) : "未标记"));

    /* Native Mesh Pairs */
    var pairs = t.mesh_pairs || [];
    $("mesh-pairs-count").textContent = "已抓拍 " + pairs.length + " 组原图";
    $("mesh-pairs-count").className = "chip mono " + (pairs.length > 0 ? "ok" : "");
    $("btn-capture-mesh-pair").disabled = state.busyAction;
    var listEl = $("mesh-pair-list");
    if (!pairs.length) {
      listEl.innerHTML = '<div style="grid-column:1/-1; font-size:12px; color:var(--dim);">尚未抓取原分辨率双目图像。点击上方「抓取同步原图（RAW10）」即可从板端复制同步原图。</div>';
    } else {
      listEl.innerHTML = pairs.map(function (p) {
        var s0 = p.cam0_size ? (p.cam0_size[0] + "×" + p.cam0_size[1]) : "";
        var s1 = p.cam1_size ? (p.cam1_size[0] + "×" + p.cam1_size[1]) : "";
        return '<div class="mesh-pair-card">' +
          '<div class="mesh-pair-thumbs">' +
            '<img src="' + esc(p.thumb_cam0_url) + '" alt="cam0" loading="lazy" />' +
            '<img src="' + esc(p.thumb_cam1_url) + '" alt="cam1" loading="lazy" />' +
          '</div>' +
          '<div class="mesh-pair-meta">' +
            '<span class="mono">#' + esc(p.pair_seq) + ' · ' + esc(POSE_CN[p.pose_hint] || p.pose_hint || "原图") + '</span>' +
            '<button type="button" class="btn-ghost" data-del-snap="' + esc(p.snapshot_id) + '" style="padding:2px 6px;font-size:11px;">删除</button>' +
          '</div>' +
          '<div class="mono" style="font-size:10.5px;color:var(--dim);">' + esc(s0) + ' / ' + esc(s1) + ' · Δ' + fmtNum(p.sync_delta_ms, 2) + 'ms</div>' +
        '</div>';
      }).join("");
      listEl.querySelectorAll("button[data-del-snap]").forEach(function (btn) {
        btn.onclick = function () { deleteMeshPair(btn.getAttribute("data-del-snap")); };
      });
    }

    /* Existing Templates Selector */
    var sel = $("existing-tpl-select");
    var tpls = t.existing_templates || [];
    var curVal = t.existing_template_id || "__none__";
    var htmlOpts = '<option value="__none__">无现有个人模板（仅对比通用 vs 候选）</option>' +
      tpls.map(function (item) {
        var tag = item.calib_crc_matches ? "CRC✓" : "标定不符⚠";
        var act = item.is_active ? " · 当前激活" : "";
        return '<option value="' + esc(item.subject_id) + '">' +
          esc(item.subject_id + " (" + tag + act + ")") + '</option>';
      }).join("");
    if (sel.innerHTML !== htmlOpts) sel.innerHTML = htmlOpts;
    sel.value = curVal;

    /* Step 3 Jobs */
    var cmp = t.compare_job || {};
    var msh = t.mesh_job || {};
    $("badge-step-3").classList.toggle("done", cmp.status === "done" && msh.status === "done");
    $("btn-run-compare").disabled = anyRec || !enr.ready || !hld.ready || cmp.status === "running" || state.busyAction;
    $("btn-run-compare").textContent = cmp.status === "running" ? "对比计算中…" : (cmp.status === "done" ? "重新计算对比" : "运行三模板对比");
    $("btn-retry-compare").disabled = $("btn-run-compare").disabled;

    $("btn-run-mesh").disabled = !pairs.length || msh.status === "running" || state.busyAction;
    $("btn-run-mesh").textContent = msh.status === "running" ? "3D 网格重建中…" : (msh.status === "done" ? "重新重建网格" : "重建 3D 头颈网格");
    $("btn-retry-mesh").disabled = $("btn-run-mesh").disabled;

    var jobStatusTxt = "对比: " + (cmp.status || "idle") + " · 网格: " + (msh.status || "idle");
    $("jobs-summary-chip").textContent = jobStatusTxt;
    $("jobs-summary-chip").className = "chip mono " + (
      (cmp.status === "running" || msh.status === "running") ? "warn"
      : (cmp.status === "error" || msh.status === "error" || cmp.status === "interrupted" || msh.status === "interrupted") ? "danger"
      : (cmp.status === "done" ? "ok" : "")
    );

    renderComparison(cmp);
    renderMeshViewer(msh);
  }

  function renderComparison(cmp) {
    var alertsEl = $("cmp-alerts");
    alertsEl.innerHTML = "";
    var emptyEl = $("cmp-empty");
    var tableWrap = $("cmp-table-wrap");

    if (!cmp || cmp.status === "idle") {
      $("cmp-denom-chip").textContent = "配对分母: —";
      emptyEl.style.display = "block";
      tableWrap.style.display = "none";
      return;
    }
    if (cmp.status === "running") {
      $("cmp-denom-chip").textContent = "计算中…";
      alertsEl.innerHTML = '<div class="notice warn"><strong>正在拟合候选模板并比较留出验证帧…</strong>三模板将严格在共同成功帧上对齐评估，不修改任何正式档案。</div>';
      emptyEl.style.display = "none";
      tableWrap.style.display = "none";
      return;
    }
    if (cmp.status === "error" || cmp.status === "interrupted" || !cmp.report) {
      $("cmp-denom-chip").textContent = "对比失败（不排名）";
      $("cmp-denom-chip").className = "chip danger";
      alertsEl.innerHTML = '<div class="notice danger"><strong>对比未能完成（不进行排名）</strong>' +
        esc(cmp.error || "无共同可拟合验证帧或作业中断，请检查留出段后重试。") + '</div>';
      emptyEl.style.display = "none";
      tableWrap.style.display = "none";
      return;
    }

    var rep = cmp.report;
    $("cmp-denom-chip").textContent = "同帧配对分母: " + rep.paired_holdout_pairs + " / " + rep.holdout_pairs + " 帧";
    $("cmp-denom-chip").className = "chip ok mono";

    var alertHtml = [];
    if (rep.existing_template_present === false) {
      alertHtml.push('<div class="notice warn"><strong>未指定现有个人模板</strong>本次仅并排对比通用模板与候选模板。</div>');
    } else if (rep.existing_template_calib_crc_matches === false) {
      alertHtml.push('<div class="notice warn"><strong>现有个人模板标定不符</strong>旧模板记录的 DVSC CRC 与当前标定 (' + esc(rep.calib_crc32) + ') 不一致，请谨慎解读旧模板误差。</div>');
    }
    var byPoseCounts = rep.paired_holdout_pairs_by_pose || {};
    var emptyBins = POSE_BINS.filter(function (b) { return !(byPoseCounts[b] > 0); });
    if (emptyBins.length) {
      alertHtml.push('<div class="notice warn"><strong>验证段存在空分档</strong>以下姿态在共同成功帧中为 0 帧：' +
        esc(emptyBins.map(function (b) { return POSE_CN[b]; }).join("、")) + '。</div>');
    }
    var gTpl = (rep.templates || {}).generic || {};
    if (!gTpl.stationary_steps || !(gTpl.stationary_steps.step_count > 0)) {
      alertHtml.push('<div class="notice"><strong>无有效静止相邻帧</strong>本次留出段未标记静止切点或静止段内无连续共同成功帧，静止抖动列已标明。</div>');
    }
    alertsEl.innerHTML = alertHtml.join("");

    var tpls = rep.templates || {};
    var cols = ["generic", "existing", "candidate"];

    function cellMetric(name, getter, emptyText) {
      var obj = tpls[name];
      if (!obj) return '<td class="empty-bin">未提供</td>';
      var val = getter(obj);
      if (val === null || val === undefined) {
        return '<td class="empty-bin">' + esc(emptyText || "—") + '</td>';
      }
      return '<td class="val">' + esc(val) + '</td>';
    }

    var rows = [];
    rows.push('<tr class="section-row"><td colspan="4">总体同帧重投影误差（基于共同成功的 ' + esc(rep.paired_holdout_pairs) + ' 帧）</td></tr>');
    rows.push('<tr><td>总体 P50 / P95 (px)</td>' +
      cols.map(function (c) { return cellMetric(c, function (o) { return fmtP50P95(o.paired_rmse_px, "px", 2); }, "—"); }).join("") + '</tr>');
    rows.push('<tr><td>各自掉帧率 / 成功帧数</td>' +
      cols.map(function (c) {
        return cellMetric(c, function (o) {
          return fmtPct(o.unavailable_pair_rate) + " (" + o.fitted_pairs + "/" + rep.holdout_pairs + ")";
        }, "—");
      }).join("") + '</tr>');

    rows.push('<tr class="section-row"><td colspan="4">分姿态同帧重投影误差 P50 / P95 (px)</td></tr>');
    POSE_BINS.forEach(function (b) {
      var cnt = Number(byPoseCounts[b] || 0);
      rows.push('<tr><td>' + esc(POSE_CN[b]) + ' <span class="mono" style="color:var(--dim);">(' + cnt + ' 帧)</span></td>' +
        cols.map(function (c) {
          return cellMetric(c, function (o) {
            return fmtP50P95((o.paired_rmse_px_by_pose || {})[b], "px", 2);
          }, "空分档");
        }).join("") + '</tr>');
    });

    rows.push('<tr class="section-row"><td colspan="4">静止段相邻帧姿态步长抖动' +
      (rep.stationary_pair_range ? ('（pair_seq ' + rep.stationary_pair_range[0] + '–' + rep.stationary_pair_range[1] + '）') : '') +
      '</td></tr>');
    rows.push('<tr><td>旋转步长 P50 / P95 (°)</td>' +
      cols.map(function (c) {
        return cellMetric(c, function (o) {
          return o.stationary_steps && o.stationary_steps.step_count > 0
            ? fmtP50P95(o.stationary_steps.rotation_step_deg, "°", 3) : null;
        }, "无有效静止相邻帧");
      }).join("") + '</tr>');
    rows.push('<tr><td>平移步长 P50 / P95 (mm)</td>' +
      cols.map(function (c) {
        return cellMetric(c, function (o) {
          return o.stationary_steps && o.stationary_steps.step_count > 0
            ? fmtP50P95(o.stationary_steps.translation_step_mm, "mm", 3) : null;
        }, "无有效静止相邻帧");
      }).join("") + '</tr>');
    rows.push('<tr><td>有效相邻帧步数</td>' +
      cols.map(function (c) {
        return cellMetric(c, function (o) {
          return o.stationary_steps ? (String(o.stationary_steps.step_count) + " 步") : null;
        }, "无有效静止相邻帧");
      }).join("") + '</tr>');

    $("cmp-tbody").innerHTML = rows.join("");
    emptyEl.style.display = "none";
    tableWrap.style.display = "block";
  }

  function renderMeshViewer(msh) {
    var errEl = $("mesh-error-banner");
    var metricsRow = $("mesh-metrics-row");
    var ph = $("viewer-placeholder");
    var frame = $("ht-viewer-frame");
    var link = $("link-mesh-full");

    if (!msh || msh.status === "idle") {
      errEl.style.display = "none";
      metricsRow.style.display = "none";
      link.style.display = "none";
      ph.style.display = "flex";
      ph.innerHTML = '<strong style="color:var(--ink);">3D 头颈网格待生成</strong><span>先在上方抓取同步原分辨率双目图像，再点击「重建 3D 头颈网格」。</span>';
      if (state.loadedViewerUrl) {
        frame.src = "about:blank";
        state.loadedViewerUrl = "";
      }
      return;
    }
    if (msh.status === "running") {
      errEl.style.display = "none";
      metricsRow.style.display = "none";
      link.style.display = "none";
      ph.style.display = "flex";
      ph.innerHTML = '<strong style="color:var(--cyan);">正在从原分辨率双目图像重建 3D 头颈网格…</strong><span>完成后可直接在此拖动旋转查看，不影响三模板对比报告。</span>';
      return;
    }
    if (msh.status === "error" || msh.status === "interrupted" || !msh.viewer_url) {
      errEl.style.display = "block";
      errEl.innerHTML = '<strong>3D 网格重建失败（不影响对比结果）</strong>' + esc(msh.error || "请检查原图后点击「单独重试网格」或补拍原图。");
      metricsRow.style.display = "none";
      link.style.display = "none";
      ph.style.display = "flex";
      ph.innerHTML = '<strong style="color:var(--rose);">本次网格未生成</strong><span>可点击右上角「单独重试网格」或补充拍摄正面/侧脸原图后重试。</span>';
      return;
    }

    errEl.style.display = "none";
    ph.style.display = "none";
    var sum = msh.summary || {};
    metricsRow.style.display = "grid";
    $("mesh-m-views").textContent = (sum.views_used || "—") + " / " + (sum.pairs_input || "—");
    $("mesh-m-surf").textContent = fmtNum(sum.surface_fit_rmse_mm, 2) + " mm";
    $("mesh-m-anch").textContent = fmtNum(sum.anchor_fit_rmse_mm, 2) + " mm";

    var urlWithBust = msh.viewer_url + "?v=" + encodeURIComponent(msh.finished_at || "1");
    link.href = msh.viewer_url;
    link.style.display = "inline-flex";
    if (state.loadedViewerUrl !== urlWithBust) {
      state.loadedViewerUrl = urlWithBust;
      frame.src = urlWithBust;
    }
  }

  /* API Actions */
  function showJobsMsg(cls, text) {
    var el = $("jobs-msg");
    if (!text) { el.style.display = "none"; return; }
    el.className = "notice " + cls;
    el.textContent = text;
    el.style.display = "block";
  }
  function showSnapMsg(cls, text) {
    var el = $("snap-msg");
    if (!text) { el.style.display = "none"; return; }
    el.className = "notice " + cls;
    el.textContent = text;
    el.style.display = "block";
  }

  async function refreshTrialList() {
    var data = await apiGet("/api/head-trial/trials", 4000);
    var trials = data.trials || [];
    var sel = $("trial-select");
    sel.innerHTML = trials.map(function (t) {
      var tag = t.compare_status === "done" ? "✓" : (t.recording_status === "recording" ? "●" : "");
      return '<option value="' + esc(t.trial_id) + '">' + esc((tag ? tag + " " : "") + "试录 " + t.trial_id.slice(0, 8) + " (" + (t.created_at || "").slice(11, 19) + ")") + '</option>';
    }).join("");
    if (state.trialId) sel.value = state.trialId;
    return trials;
  }

  async function loadTrial(tid) {
    var t = await apiGet("/api/head-trial/" + encodeURIComponent(tid), 4000);
    renderTrial(t);
    var sel = $("trial-select");
    if (sel) sel.value = t.trial_id;
  }

  async function createNewTrial() {
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/trials", {});
      state.loadedViewerUrl = "";
      $("ht-viewer-frame").src = "about:blank";
      renderTrial(t);
      await refreshTrialList();
      showJobsMsg("", "");
      showSnapMsg("", "");
    } catch (e) {
      showJobsMsg("danger", "新建试录失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  }

  async function deleteMeshPair(snapId) {
    if (!state.trialId) return;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/mesh-pairs/delete", { snapshot_id: snapId });
      renderTrial(t);
    } catch (e) {
      showSnapMsg("danger", "删除原图失败：" + e.message);
    }
  }

  $("btn-new-trial").onclick = createNewTrial;
  $("trial-select").onchange = function () {
    var tid = $("trial-select").value;
    if (tid) {
      state.loadedViewerUrl = "";
      $("ht-viewer-frame").src = "about:blank";
      loadTrial(tid).catch(function (e) { showJobsMsg("danger", e.message); });
    }
  };

  $("btn-save-cfg").onclick = async function () {
    try {
      var cfg = await apiPost("/api/head-trial/config", {
        daemon_url: $("cfg-daemon-url").value.trim(),
        webrtc_cam0_url: $("cfg-rtc-cam0").value.trim(),
        webrtc_cam1_url: $("cfg-rtc-cam1").value.trim(),
      });
      $("cfg-daemon-url").value = cfg.daemon_url || "";
      $("cfg-rtc-cam0").value = cfg.webrtc_cam0_url || "";
      $("cfg-rtc-cam1").value = cfg.webrtc_cam1_url || "";
      var ov = await apiGet("/api/head-trial/daemon", 3000);
      renderDaemon(ov);
      if (state.previewOn) {
        stopPreview();
        startPreview();
      }
      $("config-bar").classList.remove("open");
    } catch (e) {
      showJobsMsg("danger", "保存板端配置失败：" + e.message);
    }
  };

  $("btn-enroll-start").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/enrollment/start", {
        request_id: newReqId("enr"),
      });
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "开始录入失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-enroll-stop").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/enrollment/stop", { cancel: false });
      renderTrial(t);
      refreshTrialList().catch(function () {});
    } catch (e) {
      showJobsMsg("danger", "结束录入失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-enroll-cancel").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/enrollment/stop", { cancel: true });
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "取消录入失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-enroll-reset").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/enrollment/reset", {});
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "清空录入失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };

  $("btn-holdout-start").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/holdout/start", {
        request_id: newReqId("hld"),
      });
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "开始录验证段失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-holdout-mark").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/holdout/mark", {});
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "标记开始转头失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-holdout-stop").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/holdout/stop", { cancel: false });
      renderTrial(t);
      refreshTrialList().catch(function () {});
    } catch (e) {
      showJobsMsg("danger", "结束验证段失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-holdout-cancel").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/holdout/stop", { cancel: true });
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "取消验证段失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };
  $("btn-holdout-reset").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/holdout/reset", {});
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "重录验证段失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };

  $("btn-capture-mesh-pair").onclick = async function () {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    showSnapMsg("warn", "正在通知板端复制同步原分辨率 RAW10 并解码验证…");
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/mesh-pairs/capture", {
        pose_hint: $("snap-pose-hint").value || "front",
        request_id: newReqId("snp"),
      });
      renderTrial(t);
      showSnapMsg("ok", "同步原分辨率双目图像已入库 ✓（共 " + (t.mesh_pairs || []).length + " 组）");
    } catch (e) {
      showSnapMsg("danger", "抓取原图失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  };

  async function triggerCompare() {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    showJobsMsg("", "");
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/compare", {
        existing_template_id: $("existing-tpl-select").value || "__none__",
      });
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "启动三模板对比失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  }
  async function triggerMesh() {
    if (!state.trialId || state.busyAction) return;
    state.busyAction = true;
    showJobsMsg("", "");
    try {
      var t = await apiPost("/api/head-trial/" + encodeURIComponent(state.trialId) + "/reconstruct", {});
      renderTrial(t);
    } catch (e) {
      showJobsMsg("danger", "启动 3D 网格重建失败：" + e.message);
    } finally {
      state.busyAction = false;
      if (state.trial) renderTrial(state.trial);
    }
  }
  $("btn-run-compare").onclick = triggerCompare;
  $("btn-retry-compare").onclick = triggerCompare;
  $("btn-run-mesh").onclick = triggerMesh;
  $("btn-retry-mesh").onclick = triggerMesh;

  /* Background Status Poller (resumes automatically on page refresh) */
  async function pollTick() {
    try {
      var ov = await apiGet("/api/head-trial/daemon", 2500);
      renderDaemon(ov);
    } catch (e) {}
    if (state.trialId) {
      try {
        var t = await apiGet("/api/head-trial/" + encodeURIComponent(state.trialId), 3000);
        renderTrial(t);
      } catch (e) {}
    }
  }

  async function init() {
    try {
      var cfg = await apiGet("/api/head-trial/config", 3000);
      $("cfg-daemon-url").value = cfg.daemon_url || "";
      $("cfg-rtc-cam0").value = cfg.webrtc_cam0_url || "";
      $("cfg-rtc-cam1").value = cfg.webrtc_cam1_url || "";
    } catch (e) {}

    try {
      var ov = await apiGet("/api/head-trial/daemon", 3000);
      renderDaemon(ov);
    } catch (e) {}

    var trials = [];
    try {
      trials = await refreshTrialList();
    } catch (e) {}

    var wantId = getUrlTrialId();
    if (wantId && trials.some(function (x) { return x.trial_id === wantId; })) {
      await loadTrial(wantId);
    } else if (trials.length > 0) {
      await loadTrial(trials[0].trial_id);
    } else {
      await createNewTrial();
    }

    setInterval(pollTick, 900);
  }

  init().catch(function (err) {
    showJobsMsg("danger", "初始化头模试录页失败：" + err.message);
  });
})();
</script>
</body>
</html>
"""
