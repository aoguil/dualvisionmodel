"""Unified navigation bar and portal homepage for DualVision Web Studio & RV1126B."""

from __future__ import annotations

import re
from urllib.parse import urlparse


def _normalize_base(url: str, fallback: str) -> str:
    raw = (url or "").strip().rstrip("/")
    if not raw:
        return fallback
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        return fallback
    return f"{parsed.scheme}://{parsed.netloc}"


def build_unified_nav_css() -> str:
    return """<style id="dv-unav-css">
.dv-unav{position:sticky;top:0;z-index:9999;display:flex;align-items:center;gap:6px;flex-wrap:wrap;
  padding:8px 14px;background:#0b1220;border-bottom:1px solid #1e293b;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;
  font-size:12px;color:#e2e8f0;box-sizing:border-box}
.dv-unav *{box-sizing:border-box}
.dv-unav-brand{font-weight:800;font-size:13px;color:#38bdf8;letter-spacing:.3px;margin-right:6px;text-decoration:none}
.dv-unav a.dv-tab{display:inline-flex;align-items:center;gap:4px;padding:5px 10px;border-radius:7px;
  color:#cbd5e1;text-decoration:none;border:1px solid transparent;transition:all .12s;white-space:nowrap}
.dv-unav a.dv-tab:hover{background:#172554;color:#fff;border-color:#1d4ed8}
.dv-unav a.dv-tab.active{background:#1d4ed8;color:#fff;border-color:#3b82f6;font-weight:700}
.dv-unav-dd{position:relative;display:inline-block}
.dv-unav-dd summary{list-style:none;cursor:pointer;padding:5px 10px;border-radius:7px;color:#94a3b8;
  border:1px solid #334155;background:#0f172a;user-select:none;white-space:nowrap}
.dv-unav-dd summary::-webkit-details-marker{display:none}
.dv-unav-dd[open] summary,.dv-unav-dd summary:hover{color:#e2e8f0;border-color:#64748b;background:#1e293b}
.dv-unav-menu{position:absolute;top:calc(100% + 6px);left:0;min-width:230px;background:#0f172a;
  border:1px solid #334155;border-radius:10px;padding:6px;box-shadow:0 12px 32px rgba(0,0,0,.55);
  display:flex;flex-direction:column;gap:3px;z-index:10000}
.dv-unav-menu a{display:block;padding:7px 10px;border-radius:6px;color:#cbd5e1;text-decoration:none;font-size:12px}
.dv-unav-menu a:hover{background:#1e293b;color:#fff}
.dv-unav-menu .sub{display:block;font-size:10px;color:#64748b;margin-top:2px}
.dv-unav-host{margin-left:auto;font-size:11px;color:#94a3b8;padding:3px 9px;border-radius:999px;
  border:1px solid #1e293b;background:#111c32;white-space:nowrap}
</style>"""


def build_unified_nav_bar(active_key: str, *, board_url: str = "http://192.168.10.103:8765") -> str:
    burl = _normalize_base(board_url, "http://192.168.10.103:8765")
    tabs = [
        ("home", "🏠 总目录", "/"),
        ("virtual_spot", "🎯 虚拟光点 & 追随", "/virtual-spot"),
        ("manual", "🕹️ 手动控电机 / 灯 / IR-CUT", f"{burl}/manual"),
        ("formal_calib", "📐 双目标定", "/formal-calib"),
        ("optical_axis", "🔦 光轴标定", "/optical-axis"),
    ]
    tab_html = []
    for key, label, href in tabs:
        cls = "dv-tab active" if key == active_key else "dv-tab"
        tab_html.append(f'<a class="{cls}" href="{href}">{label}</a>')
    adv_active = " style=\"color:#93c5fd;border-color:#2563eb\"" if active_key in ("legacy_studio", "head_trial", "voa_preview", "motion") else ""
    return (
        '<nav class="dv-unav" aria-label="DualVision 导航">'
        '<a class="dv-unav-brand" href="/">DualVision</a>'
        + "".join(tab_html)
        + f'<details class="dv-unav-dd"><summary{adv_active}>🛠️ 开发者 / 进阶 ▾</summary>'
        + '<div class="dv-unav-menu">'
        + '<a href="/legacy-studio">🧊 旧版 3D 扫描工作台<span class="sub">多相机采集 / 皮肤 3D 重建 / Viewer</span></a>'
        + '<a href="/head-trial">🧪 头型模板录包试验<span class="sub">早期头型靶点录包与离线对比</span></a>'
        + '<a href="/voa-preview">👁️ VOA 只读预览<span class="sub">板端 Shadow 虚拟光轴只读诊断</span></a>'
        + f'<a href="{burl}/motion">⚙️ 板端运动学精简调试<span class="sub">RV1126B 原始 /motion 调试页</span></a>'
        + '</div></details>'
        + f'<span class="dv-unav-host">Mac Studio · 板端 {urlparse(burl).netloc}</span>'
        + '</nav>'
    )


def inject_unified_navbar(html_text: str, active_key: str, *, board_url: str = "http://192.168.10.103:8765") -> str:
    """Inject the unified top navigation bar right after <body> in any HTML page."""
    if 'class="dv-unav"' in html_text:
        return html_text
    css = build_unified_nav_css()
    nav = build_unified_nav_bar(active_key, board_url=board_url)
    out = html_text
    if "</head>" in out:
        out = out.replace("</head>", css + "\n</head>", 1)
    else:
        out = css + "\n" + out
    m = re.search(r"<body[^>]*>", out, flags=re.IGNORECASE)
    if m:
        pos = m.end()
        out = out[:pos] + "\n" + nav + "\n" + out[pos:]
    else:
        out = nav + "\n" + out
    return out


def render_portal_html(*, board_url: str = "http://192.168.10.103:8765") -> str:
    burl = _normalize_base(board_url, "http://192.168.10.103:8765")
    bhost = urlparse(burl).netloc
    css = build_unified_nav_css()
    nav = build_unified_nav_bar("home", board_url=burl)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DualVision 总目录</title>
{css}
<style>
  body{{margin:0;background:#070d19;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;min-height:100vh}}
  .wrap{{max-width:1100px;margin:0 auto;padding:24px 18px 40px}}
  .hero{{display:flex;justify-content:space-between;align-items:flex-end;gap:14px;flex-wrap:wrap;margin-bottom:20px}}
  .hero h1{{margin:0;font-size:22px;font-weight:800;letter-spacing:.2px}}
  .hero p{{margin:6px 0 0;color:#94a3b8;font-size:13px}}
  .status-pill{{display:inline-flex;align-items:center;gap:8px;padding:7px 12px;border-radius:999px;background:#0f172a;border:1px solid #1e293b;font-size:12px;color:#cbd5e1}}
  .dot{{width:8px;height:8px;border-radius:50%;background:#64748b}}
  .dot.ok{{background:#22c55e;box-shadow:0 0 8px #22c55e}}
  .dot.err{{background:#ef4444}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}}
  .card{{display:flex;flex-direction:column;gap:8px;padding:18px;border-radius:14px;background:#0f172a;border:1px solid #1e293b;text-decoration:none;color:#e2e8f0;transition:transform .12s,border-color .12s,background .12s}}
  .card:hover{{transform:translateY(-2px);border-color:#3b82f6;background:#132038}}
  .card .ic{{font-size:24px;line-height:1}}
  .card .ttl{{font-size:16px;font-weight:700;color:#f8fafc}}
  .card .desc{{font-size:12px;color:#94a3b8;line-height:1.55;flex:1}}
  .card .tag{{display:inline-block;align-self:flex-start;font-size:11px;padding:2px 8px;border-radius:999px;background:#172554;color:#93c5fd;border:1px solid #1d4ed8}}
  .card .tag.board{{background:#14532d;color:#86efac;border-color:#15803d}}
  .adv{{margin-top:24px;background:#0b1220;border:1px solid #1e293b;border-radius:12px;padding:12px 16px}}
  .adv summary{{cursor:pointer;font-size:13px;font-weight:700;color:#94a3b8;user-select:none}}
  .adv-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;margin-top:12px}}
  .adv-link{{display:block;padding:10px 12px;border-radius:9px;background:#0f172a;border:1px solid #1e293b;text-decoration:none;color:#cbd5e1;font-size:12px}}
  .adv-link:hover{{border-color:#64748b;color:#fff}}
  .adv-link small{{display:block;color:#64748b;margin-top:3px;font-size:11px}}
</style>
</head>
<body>
{nav}
<div class="wrap">
  <div class="hero">
    <div>
      <h1>DualVision 控制台总目录</h1>
      <p>无论通过 <code>127.0.0.1:8765</code> 还是板端 <code>{bhost}</code> 访问，首页与顶部导航栏完全一致。</p>
    </div>
    <div class="status-pill" id="board-st"><span class="dot" id="board-dot"></span><span id="board-txt">正在检测板端状态...</span></div>
  </div>

  <div class="grid">
    <a class="card" href="/virtual-spot">
      <div class="ic">🎯</div>
      <div class="ttl">虚拟光点 &amp; 人脸追随</div>
      <div class="desc">实时查看实测近红外光轴在人脸 3D 网格上的落点，切换 P6 / P12 靶点，一键开启或停止无光自动追随。</div>
      <span class="tag">核心运行页</span>
    </a>

    <a class="card" href="{burl}/manual">
      <div class="ic">🕹️</div>
      <div class="ttl">手动控电机 / 灯 / IR-CUT</div>
      <div class="desc">板端直出：手动调节 Yaw / Pitch 电机角度、独立开关 RED 红光与 IR 电流 (0~1500 mA)、切换 IR-CUT 滤除/不滤除红外。</div>
      <span class="tag board">板端直出 · 离 Mac 可用</span>
    </a>

    <a class="card" href="/formal-calib">
      <div class="ic">📐</div>
      <div class="ttl">双目相机标定</div>
      <div class="desc">ChArUco 双摄标定向导：采图质检、重投影与垂直对极误差验收、生成双目内参外参文件。</div>
      <span class="tag">标定工具</span>
    </a>

    <a class="card" href="/optical-axis">
      <div class="ic">🔦</div>
      <div class="ttl">近红外光轴标定</div>
      <div class="desc">多距离实拍（50 / 70 / 90 cm 拟合 + 60 cm 独立验收），自动防过曝抓帧并拟合 3D 近红外光轴。</div>
      <span class="tag">标定工具</span>
    </a>
  </div>

  <details class="adv">
    <summary>🛠️ 开发者 / 进阶页面（历史工程页，已归档保留）</summary>
    <div class="adv-grid">
      <a class="adv-link" href="/legacy-studio">🧊 旧版 3D 扫描工作台<small>原 / 首页：多相机采集、皮肤 3D 重建与模型 Viewer</small></a>
      <a class="adv-link" href="/head-trial">🧪 头型模板录包试验<small>/head-trial：头型靶点录包与离线对比</small></a>
      <a class="adv-link" href="/voa-preview">👁️ VOA 只读预览<small>/voa-preview：板端 Shadow 虚拟光轴只读诊断</small></a>
      <a class="adv-link" href="{burl}/motion">⚙️ 板端运动学精简调试<small>{bhost}/motion：早期运动学调试页</small></a>
    </div>
  </details>
</div>
<script>
(function(){{
  const dot = document.getElementById('board-dot');
  const txt = document.getElementById('board-txt');
  async function check(){{
    try{{
      const r = await fetch('/api/virtual-spot/state', {{cache:'no-store'}});
      if(!r.ok) throw new Error('HTTP ' + r.status);
      const d = await r.json();
      const vs = d.virtual_spot || {{}};
      const ax = vs.axis_source === 'calibrated' ? ('实测光轴 ' + (vs.axis_calib_id || '')) : 'CAD 代理光轴';
      dot.className = 'dot ok';
      txt.textContent = '板端在线 · ' + ax;
    }}catch(_e){{
      dot.className = 'dot err';
      txt.textContent = '板端未连接（{bhost}）';
    }}
  }}
  check();
  setInterval(check, 5000);
}})();
</script>
</body>
</html>"""
