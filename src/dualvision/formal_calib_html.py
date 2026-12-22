"""Self-contained HTML/CSS/JS UI for the Formal Stereo Calibration Web Wizard (/formal-calib).

Zero external CDN dependencies. Strict client/server separation:
- Preview JPEGs are framing-only and never counted as calibration samples.
- Every shot, fit, validation, and export requires explicit operator click.
- No auto-capture, no auto-adoption, no one-click deploy, no light/motor/UART controls.
"""
from __future__ import annotations


def render_formal_calib_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>DualVision · 正式双目标定向导</title>
<style>
:root{
  --bg:#091019; --card:#101a28; --card2:#152234; --line:#26374d;
  --ink:#edf4fc; --muted:#93a7be; --mint:#4ce3b6; --cyan:#59c9ff;
  --amber:#ffbe5c; --red:#ff6b72; --purple:#b794ff;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",sans-serif;font-variant-numeric:tabular-nums}
a{color:var(--cyan);text-decoration:none}
a:hover{text-decoration:underline}
.topbar{position:sticky;top:0;z-index:20;background:rgba(9,16,25,.94);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px}
.brand h1{margin:0;font-size:18px;letter-spacing:.02em}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line);background:var(--card2);color:var(--muted)}
.pill.safe{border-color:#265f4f;color:var(--mint);background:#0d2823}
.pill.demo{border-color:#7c4d14;color:var(--amber);background:#2d1d09}
.pill.err{border-color:#74262c;color:var(--red);background:#2c1015}
.pill.ok{border-color:#265f4f;color:var(--mint);background:#0d2823}
.demo-ribbon{display:none;background:linear-gradient(90deg,#4c2b07,#633708);color:#ffe4b5;border-bottom:1px solid #9e5f14;padding:8px 20px;font-size:13px;font-weight:600;text-align:center}
.demo-ribbon.show{display:block}
main{max-width:1420px;margin:0 auto;padding:18px 20px 56px}
.stepper{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:18px}
.step-tab{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px;cursor:pointer;display:flex;align-items:center;gap:10px;color:var(--muted);text-align:left;font:inherit}
.step-tab.active{border-color:var(--cyan);background:#12253a;color:var(--ink)}
.step-tab.done{border-color:#296c5a;color:var(--mint)}
.step-tab:disabled{opacity:.45;cursor:not-allowed}
.step-num{width:26px;height:26px;border-radius:50%;background:var(--card2);border:1px solid var(--line);display:inline-flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;flex-shrink:0}
.step-tab.active .step-num{background:var(--cyan);color:#041522;border-color:var(--cyan)}
.step-tab.done .step-num{background:var(--mint);color:#04221a;border-color:var(--mint)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin-bottom:16px}
.panel h2{margin:0 0 12px;font-size:16px;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.panel h3{margin:0 0 8px;font-size:14px;color:var(--cyan)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.cam-card{background:#0b1320;border:1px solid var(--line);border-radius:12px;overflow:hidden}
.cam-hdr{padding:8px 12px;display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:12px;color:var(--muted);border-bottom:1px solid var(--line);flex-wrap:wrap}
.cam-hdr strong{color:var(--ink)}
.cam-img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#050910;display:block}
.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.between{justify-content:space-between}
.field{display:flex;flex-direction:column;gap:5px;margin-bottom:12px}
.field label{font-size:12px;color:var(--muted);font-weight:600}
input[type="text"],input[type="number"],select{background:#0b1320;border:1px solid var(--line);color:var(--ink);border-radius:8px;padding:8px 10px;font:inherit;width:100%}
input:focus,select:focus{outline:none;border-color:var(--cyan)}
.btn{background:#1b2c42;border:1px solid #354c68;color:var(--ink);border-radius:9px;padding:9px 15px;font:inherit;font-weight:600;cursor:pointer;display:inline-flex;align-items:center;gap:6px}
.btn:hover:not(:disabled){border-color:var(--cyan);color:#fff}
.btn:disabled{opacity:.42;cursor:not-allowed}
.btn-primary{background:#175c82;border-color:var(--cyan);color:#fff}
.btn-green{background:#145c47;border-color:var(--mint);color:#e9fff8}
.btn-amber{background:#5e3b0c;border-color:var(--amber);color:#fff5e0}
.btn-red{background:#5c1821;border-color:var(--red);color:#ffecef}
.btn-sm{padding:5px 10px;font-size:12px}
.notice{border-radius:10px;padding:11px 14px;border:1px solid var(--line);background:#0c1624;margin:10px 0;font-size:13px}
.notice.ok{border-color:#266d58;background:#0c261f;color:#c9ffee}
.notice.warn{border-color:#8a5a18;background:#291c09;color:#ffe6bd}
.notice.err{border-color:#8a2c34;background:#2b1015;color:#ffd2d6}
.kv-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:10px 0}
.kv{background:#0b1320;border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.kv small{display:block;color:var(--muted);font-size:11px}
.kv strong{font-size:15px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.group-switch{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}
.group-btn{border:2px solid var(--line);background:#0c1522;color:var(--muted);border-radius:12px;padding:12px 14px;cursor:pointer;text-align:left;font:inherit}
.group-btn.active-fit{border-color:var(--cyan);background:#10273e;color:var(--ink)}
.group-btn.active-val{border-color:var(--purple);background:#20163b;color:var(--ink)}
.fov-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;max-width:210px}
.fov-cell{aspect-ratio:1.35;border-radius:6px;background:#0b1320;border:1px solid var(--line);display:flex;align-items:center;justify-content:center;font-family:ui-monospace,monospace;font-size:13px;font-weight:700;color:var(--muted)}
.fov-cell.hit{background:#123830;border-color:var(--mint);color:var(--mint)}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--muted);font-weight:600;background:#0c1522}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.verdict-box{padding:16px;border-radius:12px;border:2px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;margin:12px 0}
.verdict-box.pass{border-color:var(--mint);background:#0a2a21}
.verdict-box.fail{border-color:var(--red);background:#2e0f15}
.verdict-box.missing{border-color:var(--amber);background:#2c1d08}
.verdict-title{font-size:24px;font-weight:800}
.step-section{display:none}
.step-section.active{display:block}
.pair-list{max-height:280px;overflow:auto;border:1px solid var(--line);border-radius:10px}
.pair-item{padding:8px 12px;border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;gap:8px;cursor:pointer;font-size:12px}
.pair-item:hover{background:#132336}
.pair-item:last-child{border-bottom:0}
.modal-bg{display:none;position:fixed;inset:0;background:rgba(4,8,14,.78);z-index:50;align-items:center;justify-content:center;padding:18px}
.modal-bg.open{display:flex}
.modal{background:var(--card);border:1px solid var(--line);border-radius:14px;max-width:980px;width:100%;max-height:92vh;overflow:auto;padding:18px}
@media(max-width:900px){
  .stepper,.grid2,.grid3,.group-switch{grid-template-columns:1fr}
}
</style>
</head>
<body>
<div class="topbar">
  <div class="brand">
    <a href="/" class="btn btn-sm">← Mac Studio</a>
    <h1>正式双目标定向导</h1>
    <span id="badge-mode" class="pill">实机非侵入</span>
    <span id="badge-session" class="pill">未建会话</span>
  </div>
  <div class="row">
    <span class="pill safe">光源关 · 电机不动 · 不发 UART · 隔离生产标定 · 无一键部署</span>
  </div>
</div>
<div id="demo-ribbon" class="demo-ribbon">
  离线演示模式：当前使用本地合成 7×5 ChArUco 原图，数据写入独立演示目录（captures/formal_calib_demo_sessions/），绝不改写生产标定，且不代表实机验收！
</div>

<main>
  <div class="stepper" role="tablist">
    <button class="step-tab active" id="tab-1" onclick="goStep(1)"><span class="step-num">1</span><div><strong>准备</strong><div style="font-size:11px">预览 · 实测格宽 · 基准</div></div></button>
    <button class="step-tab" id="tab-2" onclick="goStep(2)" disabled><span class="step-num">2</span><div><strong>试拍一对</strong><div style="font-size:11px">原图角点 · 同步与元数据</div></div></button>
    <button class="step-tab" id="tab-3" onclick="goStep(3)" disabled><span class="step-num">3</span><div><strong>正式采集</strong><div style="font-size:11px">拟合组 / 独立验收组</div></div></button>
    <button class="step-tab" id="tab-4" onclick="goStep(4)" disabled><span class="step-num">4</span><div><strong>计算·验收·导出</strong><div style="font-size:11px">候选 · 留验 · 另存导出</div></div></button>
  </div>

  <!-- STEP 1: PREPARE -->
  <section id="step-1" class="step-section active">
    <div class="panel">
      <h2>
        <span>第 1 步【准备】：非侵入探测、实时预览与本次实测参数</span>
        <div class="row">
          <button class="btn btn-sm btn-primary" id="btn-mode-live" onclick="setSourceMode('live')">实机非侵入模式</button>
          <button class="btn btn-sm btn-amber" id="btn-mode-demo" onclick="setSourceMode('offline_demo')">离线演示模式</button>
        </div>
      </h2>

      <div id="live-url-row" class="row" style="margin-bottom:10px">
        <div style="flex:1;min-width:260px">
          <input type="text" id="inp-daemon-url" placeholder="http://192.168.10.103:8765" />
        </div>
        <button class="btn btn-sm" onclick="applyDaemonUrl()">探测板端状态（只读非侵入）</button>
        <button class="btn btn-sm" id="btn-toggle-prev" onclick="togglePreview()">暂停预览刷新</button>
      </div>

      <div id="probe-block-box" class="notice err" style="display:none"></div>
      <div id="probe-ok-box" class="notice ok" style="display:none"></div>

      <div class="kv-grid" id="probe-kv">
        <div class="kv"><small>帧更新状态</small><strong id="pv-updating">—</strong></div>
        <div class="kv"><small>原图快照可用</small><strong id="pv-raw-ok">—</strong></div>
        <div class="kv"><small>最新帧号 / 同步差</small><strong id="pv-seq-sync">—</strong></div>
        <div class="kv"><small>光源与电机状态</small><strong id="pv-safety">—</strong></div>
      </div>

      <div class="grid2" style="margin-top:12px">
        <div class="cam-card">
          <div class="cam-hdr"><strong id="cam0-title">CAM0</strong><span id="cam0-meta">等待探测…</span></div>
          <img id="prev-img-0" class="cam-img" alt="CAM0 实时预览（仅取景，不计采样）" />
        </div>
        <div class="cam-card">
          <div class="cam-hdr"><strong id="cam1-title">CAM1</strong><span id="cam1-meta">等待探测…</span></div>
          <img id="prev-img-1" class="cam-img" alt="CAM1 实时预览（仅取景，不计采样）" />
        </div>
      </div>
      <div class="notice" style="margin-top:10px">
        <strong>取景与原图分离原则：</strong>上方实时预览 JPEG 仅用于对准取景，<strong>刷新不记作采样，绝不作为标定原图</strong>；第 2、3 步每次点击拍摄均从板端 <code>/api/trial/snapshot</code> 非侵入拉取原生 RAW10/RAW12 原图与同步清单。
      </div>
    </div>

    <div class="grid2">
      <div class="panel">
        <h2>新建正式标定会话（必须手填本次实测参数）</h2>
        <div class="notice warn">
          <strong>7×5 ChArUco（DICT_5X5_100）实测提示：</strong>请用直尺或游标卡尺在当前显示/打印介质上<strong>横向量连续 5 格总长 ÷ 5</strong>，再<strong>纵向量连续 5 格总长 ÷ 5</strong>，确认横竖一致后再填入下方；本页<strong>不默认沿用历史格宽</strong>。
        </div>
        <div class="grid2">
          <div class="field">
            <label>辅助测量：横向连续 5 格总长 (mm，选填)</label>
            <input type="number" step="0.01" id="inp-h5" placeholder="例如 155.50" oninput="calcFiveGrid()" />
          </div>
          <div class="field">
            <label>辅助测量：纵向连续 5 格总长 (mm，选填)</label>
            <input type="number" step="0.01" id="inp-v5" placeholder="例如 155.50" oninput="calcFiveGrid()" />
          </div>
        </div>
        <div id="five-grid-hint" style="font-size:12px;color:var(--muted);margin:-6px 0 10px">输入横竖 5 格可自动核算均格宽与等比性。</div>

        <div class="field">
          <label>本次实测单格格宽 square_mm (mm，必填，无默认值)</label>
          <input type="number" step="0.001" id="inp-square-mm" placeholder="请实测后输入，如 31.10" />
        </div>

        <div class="field">
          <label>量距起点定义（必填）</label>
          <input type="text" id="inp-datum" placeholder="例如：镜头前缘（未对齐 cam0 光心） / cam0 光心（已核定偏移）" />
        </div>

        <div class="row" style="margin-bottom:12px">
          <label style="display:flex;align-items:center;gap:6px;cursor:pointer;font-size:13px">
            <input type="checkbox" id="chk-datum-aligned" onchange="toggleDatumOffset()" />
            量距基准已核定对齐到 <code>cam0</code> 光心坐标系
          </label>
        </div>
        <div class="field" id="datum-offset-wrap" style="display:none">
          <label>量距起点到 cam0 光心已核定偏移量 (mm，Z_cam0 = 尺量 + 偏移)</label>
          <input type="number" step="0.1" id="inp-datum-offset" placeholder="例如 0 或 -12.5" />
        </div>

        <div class="field">
          <label>机位与标定板备注（必填）</label>
          <input type="text" id="inp-rig-note" placeholder="例如：3号板 GC8613+IMX415 固定支架 · MBA15 全屏 40%亮度" />
        </div>

        <div id="create-err" class="notice err" style="display:none"></div>
        <button class="btn btn-green" id="btn-create-session" onclick="createSession()">创建会话并进入第 2 步【试拍一对】 →</button>
      </div>

      <div class="panel">
        <h2>
          <span>继续未完成会话</span>
          <button class="btn btn-sm" onclick="refreshSessions()">刷新列表</button>
        </h2>
        <div id="session-list" class="pair-list" style="max-height:390px">
          <div style="padding:14px;color:var(--muted)">加载中…</div>
        </div>
        <div class="notice" style="margin-top:12px;font-size:12px">
          <strong>生产标定文件保护：</strong><br />
          <span class="mono" id="prod-digest-info">检查中…</span>
        </div>
      </div>
    </div>
  </section>

  <!-- STEP 2: TEST SHOT -->
  <section id="step-2" class="step-section">
    <div class="panel">
      <h2>
        <span>第 2 步【试拍一对】：验证原图、角点覆盖、帧号与时间戳同步</span>
        <div class="row">
          <select id="sel-test-fault" style="width:auto;display:none">
            <option value="none">离线演示：正常原图</option>
            <option value="stream_drop">故障注入：断流 / 原图不可取</option>
            <option value="missing_metadata">故障注入：缺时间戳/同步元数据</option>
            <option value="skew_mismatch">故障注入：同步差超限 (34.5 ms)</option>
            <option value="low_corners">故障注入：共同角点不足 (&lt;6)</option>
          </select>
          <button class="btn btn-primary" id="btn-test-shot" onclick="doTestShot()">拍一对原图自检</button>
          <button class="btn btn-green" id="btn-goto-step3" onclick="goStep(3)" disabled>试拍已通过，进入第 3 步【正式采集】 →</button>
        </div>
      </h2>
      <div class="notice">
        将 7×5 ChArUco 标定板置于双目共视区中心后点击「拍一对原图自检」。<strong>失败不加计数，试拍未通过无法解锁第 3 步正式采集。</strong>
      </div>
      <div id="test-status-box" class="notice" style="display:none"></div>
      <div class="kv-grid" id="test-kv">
        <div class="kv"><small>原图诊断分类</small><strong id="ts-diag">—</strong></div>
        <div class="kv"><small>共同角点 / 左 / 右</small><strong id="ts-corners">—</strong></div>
        <div class="kv"><small>配对帧号 (pair / c0 / c1)</small><strong id="ts-seq">—</strong></div>
        <div class="kv"><small>同步差 (门限 ≤20 ms)</small><strong id="ts-skew">—</strong></div>
        <div class="kv"><small>两路时间戳 (ms)</small><strong id="ts-ts">—</strong></div>
        <div class="kv"><small>时间戳来源</small><strong id="ts-src">—</strong></div>
      </div>
      <div class="grid2" style="margin-top:12px">
        <div class="cam-card">
          <div class="cam-hdr"><strong>试拍原图叠加 · CAM0</strong><span>绿点=共视角点 · 蓝点=单路</span></div>
          <img id="test-img-0" class="cam-img" alt="CAM0 试拍原图角点" />
        </div>
        <div class="cam-card">
          <div class="cam-hdr"><strong>试拍原图叠加 · CAM1</strong><span>绿点=共视角点 · 蓝点=单路</span></div>
          <img id="test-img-1" class="cam-img" alt="CAM1 试拍原图角点" />
        </div>
      </div>
    </div>
  </section>

  <!-- STEP 3: FORMAL CAPTURE -->
  <section id="step-3" class="step-section">
    <div class="panel">
      <h2>
        <span>第 3 步【正式采集】：分组隔离采样（每次点击触发，严禁重复连拍）</span>
        <div class="row">
          <button class="btn btn-green" onclick="goStep(4)">前往第 4 步【计算·验收·导出】 →</button>
        </div>
      </h2>

      <div class="group-switch">
        <button class="group-btn active-fit" id="btn-grp-fit" onclick="selectCaptureGroup('fit')">
          <div class="row between"><strong>模式 A：拟合组（Fit）</strong><span class="pill ok" id="fit-count-pill">0 / 15</span></div>
          <div style="font-size:12px;margin-top:4px">目标约 15 对不同姿态（至少 12 对），覆盖近/中/远、多种倾角与九宫格画面位置。</div>
        </button>
        <button class="group-btn" id="btn-grp-val" onclick="selectCaptureGroup('val')">
          <div class="row between"><strong>模式 B：独立验收组（Holdout / Val）</strong><span class="pill" id="val-count-pill">0 / 6</span></div>
          <div style="font-size:12px;margin-top:4px">另留约 6 对整对隔离，绝不进入拟合、调参或离群筛选；可选填独立物理尺量与基准。</div>
        </button>
      </div>

      <div id="val-ruler-box" class="panel" style="background:#14122a;border-color:#45357a;display:none;margin-bottom:12px">
        <h3>独立验收组 · 本对物理尺量（可选；未对齐基准时第 4 步不报物理深度误差）</h3>
        <div class="grid3">
          <div class="field" style="margin:0">
            <label>本次独立尺量距离 (mm，选填)</label>
            <input type="number" step="0.1" id="inp-val-ruler" placeholder="留空表示不报物理深度" />
          </div>
          <div class="field" style="margin:0">
            <label>量距基准说明</label>
            <input type="text" id="inp-val-datum" placeholder="继承会话量距起点" />
          </div>
          <div class="field" style="margin:0">
            <label>基准到 cam0 光心偏移 (mm)</label>
            <div class="row">
              <input type="checkbox" id="chk-val-aligned" />
              <input type="number" step="0.1" id="inp-val-offset" placeholder="已对齐时填" style="flex:1" />
            </div>
          </div>
        </div>
      </div>

      <div class="row" style="margin-bottom:12px">
        <select id="sel-cap-fault" style="width:auto;display:none">
          <option value="none">离线演示：正常新姿态</option>
          <option value="duplicate_pose">故障注入：重复姿态拦截</option>
          <option value="stream_drop">故障注入：断流 / 原图不可取</option>
          <option value="skew_mismatch">故障注入：同步差超限 (34.5 ms)</option>
          <option value="missing_metadata">故障注入：缺元数据</option>
          <option value="low_corners">故障注入：共同角点不足</option>
        </select>
        <button class="btn btn-primary" id="btn-capture-pair" onclick="captureFormalPair()" style="font-size:15px;padding:11px 22px">
          拍下一对原图 → 加入「拟合组」
        </button>
        <span style="font-size:12px;color:var(--muted)">所有拍摄由你手动点击触发，无自动连拍，失败不增加有效对数。</span>
      </div>

      <div id="cap-feedback" class="notice" style="display:none"></div>

      <div class="grid2" style="margin-bottom:14px">
        <div class="cam-card">
          <div class="cam-hdr"><strong>实时取景 · CAM0</strong><span>仅取景对准，不计采样</span></div>
          <img id="cap-prev-0" class="cam-img" alt="CAM0 实时取景" />
        </div>
        <div class="cam-card">
          <div class="cam-hdr"><strong>实时取景 · CAM1</strong><span>仅取景对准，不计采样</span></div>
          <img id="cap-prev-1" class="cam-img" alt="CAM1 实时取景" />
        </div>
      </div>

      <div class="grid3">
        <div class="kv">
          <small>当前组距离带覆盖（粗估取景引导，非真值）</small>
          <div id="cov-dist" style="margin-top:6px;font-size:13px">—</div>
        </div>
        <div class="kv">
          <small>当前组倾角覆盖（正对 / 中倾 / 大倾）</small>
          <div id="cov-tilt" style="margin-top:6px;font-size:13px">—</div>
        </div>
        <div class="kv">
          <small>当前组 3×3 画面位置覆盖</small>
          <div id="cov-grid" class="fov-grid" style="margin-top:6px"></div>
        </div>
      </div>
    </div>

    <div class="grid2">
      <div class="panel">
        <h2><span>拟合组已采样本（点击回看原图与角点）</span><span class="pill" id="fit-list-count">0 对</span></h2>
        <div id="fit-pair-list" class="pair-list"></div>
      </div>
      <div class="panel">
        <h2><span>独立验收组已采样本（严禁进入拟合）</span><span class="pill" id="val-list-count">0 对</span></h2>
        <div id="val-pair-list" class="pair-list"></div>
      </div>
    </div>

    <div class="panel">
      <h2>最近拒绝记录（失败均未计入有效样本）</h2>
      <div id="reject-log" style="font-size:12px;color:var(--muted)">暂无拒绝记录。</div>
    </div>
  </section>

  <!-- STEP 4: FIT, VALIDATE, EXPORT -->
  <section id="step-4" class="step-section">
    <div class="panel">
      <h2>第 4 步【计算、独立验收与另存导出】（不自动采纳 · 不覆盖生产标定 · 无一键部署）</h2>
      <div class="row" style="margin-bottom:14px">
        <button class="btn btn-primary" id="btn-fit" onclick="runFitCandidate()">① 生成候选（仅用拟合组）</button>
        <button class="btn btn-green" id="btn-validate" onclick="runIndependentValidate()">② 独立验收（仅用独立验收组）</button>
        <button class="btn btn-amber" id="btn-export" onclick="runExportBundle()">③ 另存导出候选、原图、清单与报告</button>
      </div>
      <div id="step4-msg" class="notice" style="display:none"></div>

      <div id="candidate-summary" class="kv-grid">
        <div class="kv"><small>最新候选版本 / CRC32</small><strong id="c-ver">—</strong></div>
        <div class="kv"><small>拟合样本数（有效/提交）</small><strong id="c-fit-n">—</strong></div>
        <div class="kv"><small>估计基线 B (mm)</small><strong id="c-base">—</strong></div>
        <div class="kv"><small>拟合 Stereo RMS (px)</small><strong id="c-rms">—</strong></div>
        <div class="kv"><small>自动采纳状态</small><strong style="color:var(--mint)">已关闭（仅写候选）</strong></div>
      </div>

      <div id="verdict-wrap" style="display:none">
        <div id="verdict-box" class="verdict-box">
          <div>
            <div style="font-size:12px;color:var(--muted)">独立验收结论</div>
            <div id="verdict-title" class="verdict-title">—</div>
            <div id="verdict-reasons" style="font-size:13px;margin-top:4px"></div>
          </div>
          <div style="text-align:right;font-size:12px" id="verdict-isolation"></div>
        </div>
        <div id="verdict-demo-note" class="notice warn" style="display:none"></div>

        <h3>采用门槛</h3>
        <div id="threshold-line" class="notice" style="font-size:12px"></div>

        <h3>逐距离带独立验收指标</h3>
        <table>
          <thead>
            <tr>
              <th>距离带</th>
              <th>样本数</th>
              <th>重投影 c0 / c1 (px)</th>
              <th>Sampson 中值 (px)</th>
              <th>相对实测格宽误差 (mm)</th>
              <th>物理深度误差（仅对齐基准时报告）</th>
            </tr>
          </thead>
          <tbody id="val-band-tbody"></tbody>
        </table>

        <h3 style="margin-top:16px">逐对留验明细</h3>
        <table>
          <thead>
            <tr>
              <th>样本 ID</th>
              <th>距离带</th>
              <th>角点</th>
              <th>Z_tri 诊断读数 (mm)</th>
              <th>重建格宽 / 误差 (mm)</th>
              <th>重投影 c0/c1 (px)</th>
              <th>物理深度状态</th>
            </tr>
          </thead>
          <tbody id="val-pair-tbody"></tbody>
        </table>
      </div>

      <div id="export-box" class="notice ok" style="display:none;margin-top:14px"></div>
      <div class="notice" style="margin-top:12px;font-size:12px">
        <strong>生产标定文件不变校验（始终隔离）：</strong>
        <div id="prod-check-step4" class="mono" style="margin-top:4px">—</div>
      </div>
    </div>
  </section>
</main>

<!-- Pair Review Modal -->
<div class="modal-bg" id="pair-modal" onclick="if(event.target===this)closeModal()">
  <div class="modal">
    <div class="row between" style="margin-bottom:10px">
      <h2 id="modal-title" style="margin:0;font-size:16px">样本回看</h2>
      <div class="row">
        <button class="btn btn-sm btn-red" id="modal-delete-btn">删除此对</button>
        <button class="btn btn-sm" onclick="closeModal()">关闭</button>
      </div>
    </div>
    <div id="modal-meta" class="notice" style="font-size:12px"></div>
    <div class="grid2">
      <div class="cam-card"><div class="cam-hdr"><strong>CAM0 原图角点</strong></div><img id="modal-img-0" class="cam-img" /></div>
      <div class="cam-card"><div class="cam-hdr"><strong>CAM1 原图角点</strong></div><img id="modal-img-1" class="cam-img" /></div>
    </div>
    <div id="modal-ruler-edit" style="display:none;margin-top:12px" class="panel">
      <h3>补充 / 修改该独立验收对的物理尺量</h3>
      <div class="grid3">
        <div class="field"><label>尺量距离 (mm)</label><input type="number" step="0.1" id="m-ruler-dist" /></div>
        <div class="field"><label>量距基准</label><input type="text" id="m-ruler-datum" /></div>
        <div class="field"><label>基准对齐偏移 (mm)</label><div class="row"><input type="checkbox" id="m-ruler-aligned" /><input type="number" step="0.1" id="m-ruler-offset" style="flex:1" /></div></div>
      </div>
      <button class="btn btn-sm btn-primary" id="modal-save-ruler-btn">保存尺量备注</button>
    </div>
  </div>
</div>

<script>
(function(){
  'use strict';
  var $ = function(id){ return document.getElementById(id); };
  var sourceMode = 'live';
  var currentStep = 1;
  var currentGroup = 'fit';
  var currentSession = null;
  var previewOn = true;
  var previewEpoch = 0;
  var previewBusy = [false, false];
  var previewBlobs = [null, null];
  var probeTimer = null;
  var busy = false;

  async function apiGet(url){
    var r = await fetch(url, {cache: 'no-store'});
    var j = await r.json().catch(function(){ return {error: 'HTTP ' + r.status}; });
    if(!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }
  async function apiPost(url, body){
    var r = await fetch(url, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body || {})
    });
    var j = await r.json().catch(function(){ return {error: 'HTTP ' + r.status}; });
    if(!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    return j;
  }

  window.calcFiveGrid = function(){
    var h = parseFloat($('inp-h5').value);
    var v = parseFloat($('inp-v5').value);
    var hint = $('five-grid-hint');
    if(Number.isFinite(h) && h > 0 && Number.isFinite(v) && v > 0){
      var avg = ((h + v) / 10.0);
      var diff = Math.abs(h - v) / 5.0;
      $('inp-square-mm').value = avg.toFixed(3);
      if(diff > 0.35){
        hint.style.color = '#ff6b72';
        hint.textContent = '警告：横竖单格差 ' + diff.toFixed(2) + ' mm（>0.35 mm），请检查屏幕拉伸或缩放比例！';
      } else {
        hint.style.color = '#4ce3b6';
        hint.textContent = '已按横竖 5 格换算单格宽 = ' + avg.toFixed(3) + ' mm（横竖单格差 ' + diff.toFixed(3) + ' mm）';
      }
    } else if(Number.isFinite(h) && h > 0){
      $('inp-square-mm').value = (h / 5.0).toFixed(3);
      hint.style.color = '#ffbe5c';
      hint.textContent = '已按横向 5 格 ÷ 5 = ' + (h/5.0).toFixed(3) + ' mm，建议同时量纵向 5 格复核！';
    }
  };

  window.toggleDatumOffset = function(){
    $('datum-offset-wrap').style.display = $('chk-datum-aligned').checked ? 'block' : 'none';
  };

  window.setSourceMode = function(mode){
    sourceMode = mode;
    $('btn-mode-live').className = 'btn btn-sm ' + (mode === 'live' ? 'btn-primary' : '');
    $('btn-mode-demo').className = 'btn btn-sm ' + (mode === 'offline_demo' ? 'btn-amber' : '');
    $('live-url-row').style.display = mode === 'live' ? 'flex' : 'none';
    $('demo-ribbon').classList.toggle('show', mode === 'offline_demo');
    $('badge-mode').textContent = mode === 'offline_demo' ? '离线演示' : '实机非侵入';
    $('badge-mode').className = 'pill ' + (mode === 'offline_demo' ? 'demo' : 'ok');
    $('sel-test-fault').style.display = mode === 'offline_demo' ? 'inline-block' : 'none';
    $('sel-cap-fault').style.display = mode === 'offline_demo' ? 'inline-block' : 'none';
    if(mode === 'offline_demo'){
      if(!$('inp-datum').value) $('inp-datum').value = '离线演示：未对齐 cam0 光心（可按需勾选对齐测试）';
      if(!$('inp-rig-note').value) $('inp-rig-note').value = '离线演示合成 7×5 ChArUco 双目样例';
    }
    pollProbe();
    refreshPreviewOnce();
  };

  window.applyDaemonUrl = async function(){
    var u = $('inp-daemon-url').value.trim();
    try{
      await apiPost('/api/formal-calib/config', {daemon_url: u});
      await pollProbe();
      refreshPreviewOnce();
    }catch(e){
      $('probe-block-box').style.display = 'block';
      $('probe-block-box').textContent = '设置地址失败：' + e.message;
    }
  };

  window.togglePreview = function(){
    previewOn = !previewOn;
    $('btn-toggle-prev').textContent = previewOn ? '暂停预览刷新' : '恢复预览刷新';
    if(previewOn) kickPreviewLoops();
  };

  async function pollProbe(){
    try{
      var url = '/api/formal-calib/probe?mode=' + encodeURIComponent(sourceMode);
      var p = await apiGet(url);
      if(sourceMode === 'live' && p.daemon_url && !$('inp-daemon-url').value){
        $('inp-daemon-url').value = p.daemon_url;
      }
      $('pv-updating').textContent = p.frames_updating ? '更新中 ✓' : (p.connected ? '未检测到帧号推进' : '未连接');
      $('pv-updating').style.color = p.frames_updating ? '#4ce3b6' : '#ffbe5c';
      $('pv-raw-ok').textContent = p.raw_capture_available ? '可用 ✓（非侵入原图）' : '不可用 ✕';
      $('pv-raw-ok').style.color = p.raw_capture_available ? '#4ce3b6' : '#ff6b72';
      $('pv-seq-sync').textContent = p.connected ? ('#' + p.latest_pair_seq + ' · ' + (p.sync_delta_ms ?? '—') + ' ms') : '—';
      var sf = p.safety || {};
      $('pv-safety').textContent = (sf.light_off === true ? '光源关 ✓' : (sf.light_off === false ? '光源非关!' : '未知')) + ' · ' +
        (sf.motor_stationary === true ? '电机静止 ✓' : (sf.motor_stationary === false ? '电机使能!' : '未知'));
      $('pv-safety').style.color = (sf.light_off === true && sf.motor_stationary === true) ? '#4ce3b6' : '#ffbe5c';

      if(p.blocked){
        $('probe-ok-box').style.display = 'none';
        $('probe-block-box').style.display = 'block';
        var acts = (p.manual_confirmation_needed || []).map(function(x){ return '<li>' + x + '</li>'; }).join('');
        $('probe-block-box').innerHTML = '<strong>实机原图采集受阻（本向导不自动接管/不停服务）：</strong>' + p.block_reason + (acts ? '<ul style="margin:6px 0 0 18px">' + acts + '</ul>' : '');
      } else {
        $('probe-block-box').style.display = 'none';
        $('probe-ok-box').style.display = 'block';
        $('probe-ok-box').textContent = (p.mode === 'offline_demo' ? p.offline_demo_banner : ('已非侵入连接 ' + p.daemon_url + '（不中断原运行链）· 时间源：' + p.timestamp_source));
      }

      if(Array.isArray(p.cams) && p.cams.length >= 2){
        for(var i=0;i<2;i++){
          var c = p.cams[i];
          $('cam'+i+'-title').textContent = c.id;
          $('cam'+i+'-meta').textContent = c.resolution[0] + '×' + c.resolution[1] + ' · flip180=' + c.flip_180 + ' · ' + c.crop + ' · ' + c.bayer_phase;
        }
      }
      if(p.production_calib){
        renderProdDigests(p.production_calib, p.production_calib);
      }
    }catch(e){
      $('probe-block-box').style.display = 'block';
      $('probe-block-box').textContent = '探测接口异常：' + e.message;
    }
  }

  function renderProdDigests(startD, nowD){
    var d = nowD || startD;
    if(!d) return;
    var unchanged = !startD || (startD.stereo_dvsc_sha256 === d.stereo_dvsc_sha256 && startD.stereo_json_sha256 === d.stereo_json_sha256);
    var txt = 'stereo.dvsc CRC=' + (d.stereo_dvsc_crc32 || '无') + ' SHA256=' + (d.stereo_dvsc_sha256 ? d.stereo_dvsc_sha256.slice(0,16) + '…' : '无') +
      ' | stereo.json SHA256=' + (d.stereo_json_sha256 ? d.stereo_json_sha256.slice(0,16) + '…' : '无') +
      (unchanged ? ' 【前后一致 ✓】' : ' 【检测到外部变动】');
    $('prod-digest-info').textContent = txt;
    $('prod-check-step4').textContent = txt;
  }

  function refreshPreviewOnce(){
    kickPreviewLoops();
  }

  function kickPreviewLoops(){
    previewEpoch++;
    var ep = previewEpoch;
    [0, 1].forEach(function(cam){ pumpPreviewCam(cam, ep); });
  }

  async function pumpPreviewCam(cam, ep){
    if(ep !== previewEpoch) return;
    if(!previewOn || document.hidden || (currentStep !== 1 && currentStep !== 3)){
      setTimeout(function(){ pumpPreviewCam(cam, ep); }, 250);
      return;
    }
    if(previewBusy[cam]) return;
    previewBusy[cam] = true;
    var mode = currentSession ? currentSession.mode : sourceMode;
    var t0 = performance.now();
    try{
      var r = await fetch('/api/formal-calib/preview/cam' + cam + '?mode=' + encodeURIComponent(mode) + '&t=' + Date.now(), {cache: 'no-store'});
      if(r.ok && ep === previewEpoch){
        var blob = await r.blob();
        var url = URL.createObjectURL(blob);
        var el = currentStep === 1 ? $('prev-img-' + cam) : $('cap-prev-' + cam);
        if(el){
          el.src = url;
          if(previewBlobs[cam]) URL.revokeObjectURL(previewBlobs[cam]);
          previewBlobs[cam] = url;
        } else {
          URL.revokeObjectURL(url);
        }
      }
    }catch(e){
      // Quietly back off on transient preview error
    }finally{
      previewBusy[cam] = false;
    }
    if(ep !== previewEpoch) return;
    var targetMs = (mode === 'offline_demo') ? 450 : 66;
    var elapsed = performance.now() - t0;
    var delay = Math.max(10, targetMs - elapsed);
    setTimeout(function(){ pumpPreviewCam(cam, ep); }, delay);
  }

  window.goStep = function(step){
    if(step >= 2 && !currentSession) return;
    if(step >= 3 && (!currentSession || !currentSession.test_shot_passed)) return;
    currentStep = step;
    for(var i=1;i<=4;i++){
      $('step-'+i).classList.toggle('active', i === step);
      $('tab-'+i).classList.toggle('active', i === step);
    }
    refreshPreviewOnce();
  };

  function syncStepper(){
    var hasS = !!currentSession;
    var testOk = hasS && !!currentSession.test_shot_passed;
    $('tab-2').disabled = !hasS;
    $('tab-3').disabled = !testOk;
    $('tab-4').disabled = !testOk;
    $('tab-1').classList.toggle('done', hasS);
    $('tab-2').classList.toggle('done', testOk);
    $('tab-3').classList.toggle('done', hasS && (currentSession.fit_coverage.count >= 12) && (currentSession.val_coverage.count >= 6));
    $('btn-goto-step3').disabled = !testOk;
  }

  window.refreshSessions = async function(){
    try{
      var j = await apiGet('/api/formal-calib/sessions');
      var el = $('session-list');
      if(!j.sessions || !j.sessions.length){
        el.innerHTML = '<div style="padding:14px;color:var(--muted)">暂无历史标定会话。</div>';
        return;
      }
      el.innerHTML = j.sessions.map(function(s){
        var tag = s.mode === 'offline_demo' ? '<span class="pill demo">离线演示</span>' : '<span class="pill ok">实机</span>';
        var v = s.latest_verdict ? (' · 验收:' + s.latest_verdict) : '';
        return '<div class="pair-item" onclick="resumeSession(\'' + s.session_id + '\')">' +
          '<div><div>' + tag + ' <strong class="mono">' + s.session_id + '</strong></div>' +
          '<div style="color:var(--muted);margin-top:2px">格宽 ' + s.square_mm + ' mm · 拟合 ' + s.fit_count + ' / 验收 ' + s.val_count + v + ' · ' + (s.rig_note || '') + '</div></div>' +
          '<button class="btn btn-sm">继续</button></div>';
      }).join('');
    }catch(e){
      $('session-list').innerHTML = '<div style="padding:14px;color:#ff6b72">加载失败：' + e.message + '</div>';
    }
  };

  window.createSession = async function(){
    $('create-err').style.display = 'none';
    try{
      var payload = {
        mode: sourceMode,
        daemon_url: $('inp-daemon-url').value.trim(),
        square_mm: $('inp-square-mm').value.trim(),
        horiz_5_mm: $('inp-h5').value.trim() || null,
        vert_5_mm: $('inp-v5').value.trim() || null,
        distance_datum: $('inp-datum').value.trim(),
        datum_aligned_to_cam0: $('chk-datum-aligned').checked,
        datum_offset_to_cam0_mm: $('chk-datum-aligned').checked ? $('inp-datum-offset').value.trim() : null,
        rig_note: $('inp-rig-note').value.trim()
      };
      var s = await apiPost('/api/formal-calib/sessions', payload);
      applySession(s);
      refreshSessions();
      goStep(2);
    }catch(e){
      $('create-err').style.display = 'block';
      $('create-err').textContent = e.message;
    }
  };

  window.resumeSession = async function(sid){
    try{
      var s = await apiGet('/api/formal-calib/sessions/' + encodeURIComponent(sid));
      setSourceMode(s.mode);
      applySession(s);
      if(s.latest_validation || (s.candidates && s.candidates.length)) goStep(4);
      else if(s.test_shot_passed) goStep(3);
      else goStep(2);
    }catch(e){
      alert('恢复会话失败：' + e.message);
    }
  };

  function applySession(s){
    currentSession = s;
    $('badge-session').textContent = s.session_id + ' (' + s.config.square_mm + ' mm)';
    $('demo-ribbon').classList.toggle('show', s.mode === 'offline_demo');
    $('sel-test-fault').style.display = s.mode === 'offline_demo' ? 'inline-block' : 'none';
    $('sel-cap-fault').style.display = s.mode === 'offline_demo' ? 'inline-block' : 'none';
    syncStepper();
    renderProdDigests(s.production_calib_at_start, s.production_calib_now);
    if(s.last_test_shot) renderTestShot(s.last_test_shot);
    renderCaptureState();
    renderStep4State();
  }

  function renderTestShot(ts){
    var box = $('test-status-box');
    box.style.display = 'block';
    var map = {
      clear_ok: ts.passed ? ['清楚可用（试拍合格 ✓）', 'ok'] : ['清楚可用（角点不足，未合格）', 'warn'],
      missing_metadata: ['缺元数据 / 同步超限', 'warn'],
      raw_unavailable: ['原图不可取（受阻/断流）', 'err']
    };
    var info = map[ts.diagnostic_status] || [ts.diagnostic_status, 'warn'];
    box.className = 'notice ' + info[1];
    box.innerHTML = '<strong>' + info[0] + '：</strong>' + ts.message;
    $('ts-diag').textContent = info[0];
    $('ts-corners').textContent = ts.shared_corners + ' / ' + ts.cam0_corners + ' / ' + ts.cam1_corners;
    var c0 = (ts.cams && ts.cams[0]) || {};
    var c1 = (ts.cams && ts.cams[1]) || {};
    $('ts-seq').textContent = (ts.pair_seq ?? '—') + ' / ' + (c0.seq ?? '—') + ' / ' + (c1.seq ?? '—');
    $('ts-skew').textContent = ts.sync_delta_ms !== null && ts.sync_delta_ms !== undefined ? (ts.sync_delta_ms + ' ms') : '缺失';
    var t0 = c0.timestamp_us ? (c0.timestamp_us / 1000).toFixed(1) : '缺失';
    var t1 = c1.timestamp_us ? (c1.timestamp_us / 1000).toFixed(1) : '缺失';
    $('ts-ts').textContent = t0 + ' / ' + t1;
    $('ts-src').textContent = ts.timestamp_source || '未知';
    if(ts.cam0_overlay_url) $('test-img-0').src = ts.cam0_overlay_url;
    if(ts.cam1_overlay_url) $('test-img-1').src = ts.cam1_overlay_url;
  }

  window.doTestShot = async function(){
    if(!currentSession || busy) return;
    busy = true;
    $('btn-test-shot').disabled = true;
    try{
      var fault = currentSession.mode === 'offline_demo' ? $('sel-test-fault').value : 'none';
      var res = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/test-shot', {fault: fault});
      applySession(res.session);
      renderTestShot(res.test_shot);
    }catch(e){
      $('test-status-box').style.display = 'block';
      $('test-status-box').className = 'notice err';
      $('test-status-box').textContent = '试拍请求异常：' + e.message;
    }finally{
      busy = false;
      $('btn-test-shot').disabled = false;
    }
  };

  window.selectCaptureGroup = function(g){
    currentGroup = g;
    $('btn-grp-fit').className = 'group-btn' + (g === 'fit' ? ' active-fit' : '');
    $('btn-grp-val').className = 'group-btn' + (g === 'val' ? ' active-val' : '');
    $('val-ruler-box').style.display = g === 'val' ? 'block' : 'none';
    $('btn-capture-pair').textContent = g === 'fit' ? '拍下一对原图 → 加入「拟合组」' : '拍下一对原图 → 加入「独立验收组」';
    renderCaptureState();
  };

  function renderCaptureState(){
    if(!currentSession) return;
    var fc = currentSession.fit_coverage;
    var vc = currentSession.val_coverage;
    $('fit-count-pill').textContent = fc.count + ' / ' + fc.target_count + ' (下限 ' + fc.min_count + ')';
    $('val-count-pill').textContent = vc.count + ' / ' + vc.target_count + ' (下限 ' + vc.min_count + ')';
    $('fit-list-count').textContent = fc.count + ' 对';
    $('val-list-count').textContent = vc.count + ' 对';

    var cov = currentGroup === 'fit' ? fc : vc;
    $('cov-dist').innerHTML =
      '近 (&lt;430mm): <b>' + cov.distance_bands.near + '</b> · ' +
      '中 (430–570mm): <b>' + cov.distance_bands.mid + '</b> · ' +
      '远 (&gt;570mm): <b>' + cov.distance_bands.far + '</b>';
    $('cov-tilt').innerHTML =
      '正对 (&lt;10°): <b>' + cov.tilt_bands.frontal + '</b> · ' +
      '中倾 (10–22°): <b>' + cov.tilt_bands.mid_tilt + '</b> · ' +
      '大倾 (&gt;22°): <b>' + cov.tilt_bands.steep_tilt + '</b>';
    var gHtml = '';
    for(var i=0;i<9;i++){
      var n = cov.grid_3x3[i] || 0;
      gHtml += '<div class="fov-cell' + (n > 0 ? ' hit' : '') + '">' + n + '</div>';
    }
    $('cov-grid').innerHTML = gHtml;

    renderPairList('fit', currentSession.fit_pairs || [], $('fit-pair-list'));
    renderPairList('val', currentSession.val_pairs || [], $('val-pair-list'));

    var rejs = currentSession.rejected_log || [];
    $('reject-log').innerHTML = rejs.length
      ? rejs.slice(0, 8).map(function(r){ return '<div>• [' + r.group + '] <b>' + r.reason_code + '</b>: ' + r.reason + '</div>'; }).join('')
      : '暂无拒绝记录。';
  }

  function renderPairList(group, list, container){
    if(!list.length){
      container.innerHTML = '<div style="padding:12px;color:var(--muted)">尚未采集样本。</div>';
      return;
    }
    container.innerHTML = list.map(function(p){
      var g = p.guidance || {};
      var rStr = '';
      if(group === 'val' && p.ruler && p.ruler.ruler_distance_mm != null){
        rStr = ' · 尺量 ' + p.ruler.ruler_distance_mm + 'mm' + (p.ruler.datum_aligned_to_cam0 ? '(已对齐)' : '(未对齐)');
      }
      return '<div class="pair-item" onclick="openPairModal(\'' + group + '\',\'' + p.pair_id + '\')">' +
        '<div><strong>#' + p.order + ' ' + p.pair_id + '</strong> · 角点 ' + p.shared_corners + ' · 同步 ' + p.sync_delta_ms + 'ms · ' + (g.distance_band || '?') + '/' + (g.tilt_band || '?') + rStr + '</div>' +
        '<span style="color:var(--cyan)">回看</span></div>';
    }).join('');
  }

  window.captureFormalPair = async function(){
    if(!currentSession || busy) return;
    busy = true;
    $('btn-capture-pair').disabled = true;
    try{
      var payload = {
        group: currentGroup,
        fault: currentSession.mode === 'offline_demo' ? $('sel-cap-fault').value : 'none'
      };
      if(currentGroup === 'val'){
        var rd = $('inp-val-ruler').value.trim();
        if(rd !== '') payload.ruler_distance_mm = parseFloat(rd);
        var dn = $('inp-val-datum').value.trim();
        if(dn !== '') payload.ruler_datum_note = dn;
        payload.ruler_datum_aligned_cam0 = $('chk-val-aligned').checked;
        var off = $('inp-val-offset').value.trim();
        if($('chk-val-aligned').checked && off !== '') payload.ruler_datum_offset_mm = parseFloat(off);
      }
      var res = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/capture', payload);
      applySession(res.session);
      var fb = $('cap-feedback');
      fb.style.display = 'block';
      fb.className = 'notice ' + (res.accepted ? 'ok' : 'err');
      fb.textContent = res.message;
    }catch(e){
      var fb2 = $('cap-feedback');
      fb2.style.display = 'block';
      fb2.className = 'notice err';
      fb2.textContent = '采集失败（未增加计数）：' + e.message;
    }finally{
      busy = false;
      $('btn-capture-pair').disabled = false;
    }
  };

  window.openPairModal = function(group, pairId){
    if(!currentSession) return;
    var list = group === 'fit' ? currentSession.fit_pairs : currentSession.val_pairs;
    var p = list.find(function(x){ return x.pair_id === pairId; });
    if(!p) return;
    $('modal-title').textContent = (group === 'fit' ? '拟合组' : '独立验收组') + ' · ' + p.pair_id;
    $('modal-meta').textContent = '帧号 #' + p.pair_seq + ' | 同步差 ' + p.sync_delta_ms + ' ms | 时间源 ' + p.timestamp_source +
      ' | 共视角点 ' + p.shared_corners + ' (c0=' + p.cam0_corners + ', c1=' + p.cam1_corners + ') | 粗估区域 ' +
      (p.guidance ? (p.guidance.distance_band + ' / ' + p.guidance.tilt_band + ' / 格' + p.guidance.grid_cell) : '—');
    $('modal-img-0').src = p.cam0_overlay_url;
    $('modal-img-1').src = p.cam1_overlay_url;
    $('modal-delete-btn').onclick = async function(){
      if(!confirm('确定删除该对原图样本？')) return;
      var r = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/delete-pair', {group: group, pair_id: pairId});
      applySession(r.session);
      closeModal();
    };
    if(group === 'val'){
      $('modal-ruler-edit').style.display = 'block';
      var ru = p.ruler || {};
      $('m-ruler-dist').value = ru.ruler_distance_mm != null ? ru.ruler_distance_mm : '';
      $('m-ruler-datum').value = ru.datum_note || '';
      $('m-ruler-aligned').checked = !!ru.datum_aligned_to_cam0;
      $('m-ruler-offset').value = ru.datum_offset_to_cam0_mm != null ? ru.datum_offset_to_cam0_mm : '';
      $('modal-save-ruler-btn').onclick = async function(){
        try{
          var r = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/val-ruler', {
            pair_id: pairId,
            ruler_distance_mm: $('m-ruler-dist').value.trim() || null,
            datum_note: $('m-ruler-datum').value.trim(),
            datum_aligned_to_cam0: $('m-ruler-aligned').checked,
            datum_offset_to_cam0_mm: $('m-ruler-offset').value.trim() || null
          });
          applySession(r.session);
          closeModal();
        }catch(e){ alert(e.message); }
      };
    } else {
      $('modal-ruler-edit').style.display = 'none';
    }
    $('pair-modal').classList.add('open');
  };

  window.closeModal = function(){ $('pair-modal').classList.remove('open'); };

  function renderStep4State(){
    if(!currentSession) return;
    var cands = currentSession.candidates || [];
    var c = cands.length ? cands[cands.length - 1] : null;
    $('c-ver').textContent = c ? (c.version + ' / ' + c.dvsc_crc32) : '尚未生成';
    $('c-fit-n').textContent = c ? (c.fit_pairs_used + ' / ' + c.fit_pairs_submitted) : '—';
    $('c-base').textContent = c ? (c.baseline_mm + ' mm') : '—';
    $('c-rms').textContent = c ? (c.fit_stereo_rms_px + ' px') : '—';

    var v = currentSession.latest_validation;
    if(!v){
      $('verdict-wrap').style.display = 'none';
      return;
    }
    $('verdict-wrap').style.display = 'block';
    var cls = v.verdict === '通过' ? 'pass' : (v.verdict === '未通过' ? 'fail' : 'missing');
    $('verdict-box').className = 'verdict-box ' + cls;
    $('verdict-title').textContent = v.verdict + (v.is_offline_demo ? '（仅离线演示）' : '');
    var reasons = [].concat(v.missing_reasons || [], v.fail_reasons || []);
    $('verdict-reasons').textContent = reasons.length ? reasons.join('；') : '数据量、多距离覆盖与独立留验指标均满足门槛。';
    $('verdict-isolation').innerHTML = '候选 ' + v.candidate_version + ' (CRC ' + v.candidate_crc32 + ')<br />拟合 ' +
      v.isolation_check.fit_pairs_used + ' 对 · 验收 ' + v.isolation_check.val_pairs_evaluated + ' 对 · 重叠 ' + v.isolation_check.overlap_count;

    if(v.demo_disclaimer){
      $('verdict-demo-note').style.display = 'block';
      $('verdict-demo-note').textContent = v.demo_disclaimer;
    } else {
      $('verdict-demo-note').style.display = 'none';
    }

    var th = v.thresholds;
    $('threshold-line').textContent = '拟合有效对 ≥ ' + th.min_fit_pairs + ' · 验收有效对 ≥ ' + th.min_val_pairs +
      ' · 距离带 ≥ ' + th.min_distance_bands + ' · 留验重投影 RMS ≤ ' + th.max_reproj_rms_px + ' px · Sampson ≤ ' + th.max_sampson_med_px +
      ' px · 格宽中值误差 ≤ ' + th.max_square_err_mm + ' mm (RMSE ≤ ' + th.max_edge_rmse_mm + ' mm) · 对齐后物理深度误差 ≤ ' + th.max_physical_depth_err_mm + ' mm';

    $('val-band-tbody').innerHTML = (v.by_distance || []).map(function(b){
      var de = b.physical_depth_err_med_mm !== null && b.physical_depth_err_med_mm !== undefined
        ? ((b.physical_depth_err_med_mm >= 0 ? '+' : '') + b.physical_depth_err_med_mm + ' mm（' + b.physical_depth_note + '）')
        : b.physical_depth_note;
      return '<tr><td>' + b.label + '</td><td>' + b.n_pairs + '</td><td class="mono">' +
        b.reproj0_rms_med_px + ' / ' + b.reproj1_rms_med_px + '</td><td class="mono">' + b.sampson_med_px +
        '</td><td class="mono">' + (b.edge_err_med_mm != null ? ((b.edge_err_med_mm >= 0 ? '+' : '') + b.edge_err_med_mm + ' (RMSE ' + b.edge_err_rmse_med_mm + ')') : '—') +
        '</td><td>' + de + '</td></tr>';
    }).join('') || '<tr><td colspan="6" style="color:var(--muted)">暂无独立验收样本。</td></tr>';

    $('val-pair-tbody').innerHTML = (v.per_pair || []).map(function(r){
      var pe = r.physical_depth_err_mm !== null && r.physical_depth_err_mm !== undefined
        ? ((r.physical_depth_err_mm >= 0 ? '+' : '') + r.physical_depth_err_mm + ' mm · ' + r.physical_depth_note)
        : r.physical_depth_note;
      return '<tr><td class="mono">' + r.pair_id + '</td><td>' + r.distance_band + '</td><td>' + r.shared_corners +
        '</td><td class="mono">' + r.z_tri_med_mm + '</td><td class="mono">' + (r.edge_med_mm ?? '—') + ' (' +
        (r.edge_err_med_mm != null ? ((r.edge_err_med_mm >= 0 ? '+' : '') + r.edge_err_med_mm) : '—') + ')</td><td class="mono">' +
        r.reproj0_rms_px + ' / ' + r.reproj1_rms_px + '</td><td>' + pe + '</td></tr>';
    }).join('');
  }

  window.runFitCandidate = async function(){
    if(!currentSession || busy) return;
    busy = true;
    $('btn-fit').disabled = true;
    try{
      var res = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/fit', {});
      applySession(res.session);
      $('step4-msg').style.display = 'block';
      $('step4-msg').className = 'notice ok';
      $('step4-msg').textContent = '已生成候选 ' + res.candidate.version + '（CRC ' + res.candidate.dvsc_crc32 + '，基线 ' + res.candidate.baseline_mm + ' mm），未自动采纳，未改写生产标定。';
    }catch(e){
      $('step4-msg').style.display = 'block';
      $('step4-msg').className = 'notice err';
      $('step4-msg').textContent = '生成候选失败：' + e.message;
    }finally{
      busy = false;
      $('btn-fit').disabled = false;
    }
  };

  window.runIndependentValidate = async function(){
    if(!currentSession || busy) return;
    busy = true;
    $('btn-validate').disabled = true;
    try{
      var res = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/validate', {});
      applySession(res.session);
      $('step4-msg').style.display = 'block';
      $('step4-msg').className = 'notice ' + (res.validation.verdict === '通过' ? 'ok' : (res.validation.verdict === '缺数据' ? 'warn' : 'err'));
      $('step4-msg').textContent = '独立验收完成：' + res.validation.verdict;
    }catch(e){
      $('step4-msg').style.display = 'block';
      $('step4-msg').className = 'notice err';
      $('step4-msg').textContent = '独立验收失败：' + e.message;
    }finally{
      busy = false;
      $('btn-validate').disabled = false;
    }
  };

  window.runExportBundle = async function(){
    if(!currentSession || busy) return;
    busy = true;
    $('btn-export').disabled = true;
    try{
      var res = await apiPost('/api/formal-calib/sessions/' + encodeURIComponent(currentSession.session_id) + '/export', {});
      applySession(res.session);
      $('export-box').style.display = 'block';
      $('export-box').innerHTML = '<strong>已另存导出（未覆盖旧标定，无自动部署）：</strong><div class="mono" style="margin-top:4px">' +
        res.export.export_dir + '</div><div style="font-size:12px;margin-top:4px">包含 ' + res.export.files.length +
        ' 个文件（candidate.dvsc / candidate.json / fit+val 原图与清单 / group_manifest.json / validation_report.json & .md）。</div>';
    }catch(e){
      $('step4-msg').style.display = 'block';
      $('step4-msg').className = 'notice err';
      $('step4-msg').textContent = '导出失败：' + e.message;
    }finally{
      busy = false;
      $('btn-export').disabled = false;
    }
  };

  // Init
  pollProbe();
  refreshSessions();
  kickPreviewLoops();
  probeTimer = setInterval(function(){ if(currentStep === 1) pollProbe(); }, 3000);
})();
</script>
</body>
</html>
"""
