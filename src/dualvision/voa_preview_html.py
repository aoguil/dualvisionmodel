"""Pure read-only Mac preview UI for board-computed `GET /api/voa/preview`.

Strict guarantees:
- Mac performs ZERO optical-axis, ray-surface, or projection calculations.
- Verifies exact same-pair binding across JSON overlay + cam0 JPEG + cam1 JPEG via
  (session_id, stereo_pair_id, cam0_v4l2_seq, cam1_v4l2_seq). Any mismatch clears the overlay.
- Frontend uses a monotonic poll generation token so late-arriving old images can NEVER
  paint stale points back onto the canvas; poll error, either JPEG decode error, or pair
  mismatch immediately clears both canvases AND all metric fields.
- Synthetic (`--mock-mode`) data is explicitly labeled "合成演示" and never labeled as real stereo.
- Read-only UI: no follow/motor/UART buttons, no POST calls.
"""
from __future__ import annotations

import base64
import json
from typing import Any
import urllib.error
import urllib.request


def _binding_tuple_from_json(d: dict[str, Any]) -> tuple[str, int, int, int]:
    return (
        str(d.get("session_id") or ""),
        int(d.get("stereo_pair_id") or 0),
        int(d.get("cam0_v4l2_seq") or 0),
        int(d.get("cam1_v4l2_seq") or 0),
    )


def _binding_tuple_from_headers(headers: Any) -> tuple[str, int, int, int]:
    def _h(name: str) -> str:
        return str(headers.get(name) or "").strip()

    try:
        return (
            _h("X-DV-Session-Id"),
            int(_h("X-DV-Pair-Id") or "0"),
            int(_h("X-DV-Cam0-Seq") or "0"),
            int(_h("X-DV-Cam1-Seq") or "0"),
        )
    except ValueError:
        return ("", 0, 0, 0)


def _http_get_bytes(url: str, timeout: float = 1.5) -> tuple[int, bytes, dict[str, str]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        hdrs = {k: v for k, v in resp.headers.items()}
        return int(resp.status), resp.read(), hdrs


def fetch_board_voa_preview_state(
    daemon_url: str,
    *,
    timeout: float = 1.5,
    max_retries: int = 2,
    fetcher: Any = None,
) -> dict[str, Any]:
    """Fetch board-computed VOA preview JSON + paired JPEGs and enforce exact pair binding.

    `fetcher` is an optional injectable `(url, timeout) -> (status, bytes, headers)` for offline tests.
    """
    get_fn = fetcher or _http_get_bytes
    base = daemon_url.rstrip("/")

    last_err = "unknown"
    for _ in range(max(1, max_retries)):
        try:
            st_j, raw_j, _ = get_fn(f"{base}/api/voa/preview", timeout)
            if st_j != 200:
                return {
                    "ok": False,
                    "read_only": True,
                    "motor_control_available": False,
                    "synthetic": False,
                    "frame_binding_ok": False,
                    "binding_reason": f"BOARD_PREVIEW_HTTP_{st_j}",
                    "pred_spot_valid": False,
                    "pred_spot_cam0_mm": None,
                    "pred_spot_uv0": None,
                    "pred_spot_uv1": None,
                    "follow_ray_valid": False,
                    "follow_hit_valid": False,
                    "follow_hit_cam0_mm": None,
                    "follow_hit_uv0": None,
                    "follow_hit_uv1": None,
                    "follow_invalid_reason": "PREVIEW_DISABLED_OR_UNAVAILABLE",
                    "invalid_reason": "PREVIEW_DISABLED_OR_UNAVAILABLE",
                }
            data: dict[str, Any] = json.loads(raw_j.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return {
                "ok": False,
                "read_only": True,
                "motor_control_available": False,
                "synthetic": False,
                "frame_binding_ok": False,
                "binding_reason": f"BOARD_PREVIEW_HTTP_{exc.code}",
                "pred_spot_valid": False,
                "pred_spot_cam0_mm": None,
                "pred_spot_uv0": None,
                "pred_spot_uv1": None,
                "follow_ray_valid": False,
                "follow_hit_valid": False,
                "follow_hit_cam0_mm": None,
                "follow_hit_uv0": None,
                "follow_hit_uv1": None,
                "follow_invalid_reason": "PREVIEW_DISABLED_OR_UNAVAILABLE",
                "invalid_reason": "PREVIEW_DISABLED_OR_UNAVAILABLE",
            }
        except Exception as exc:
            last_err = str(exc)
            continue

        for forbidden in ("target_yaw_deg", "target_pitch_deg", "cmd_yaw_deg", "cmd_pitch_deg"):
            data.pop(forbidden, None)

        json_bind = _binding_tuple_from_json(data)
        img_info = data.get("image_binding") or {}
        if not bool(img_info.get("available")):
            return {
                **data,
                "ok": True,
                "read_only": True,
                "motor_control_available": False,
                "synthetic": bool(data.get("synthetic")),
                "frame_binding_ok": False,
                "binding_reason": "NO_PAIRED_IMAGES",
                "pred_spot_valid": False,
                "pred_spot_cam0_mm": None,
                "pred_spot_uv0": None,
                "pred_spot_uv1": None,
                "follow_ray_valid": False,
                "follow_hit_valid": False,
                "follow_hit_cam0_mm": None,
                "follow_hit_uv0": None,
                "follow_hit_uv1": None,
                "cam0_jpeg_b64": None,
                "cam1_jpeg_b64": None,
            }

        try:
            st0, b0, h0 = get_fn(f"{base}/api/voa/preview/frame/0", timeout)
            st1, b1, h1 = get_fn(f"{base}/api/voa/preview/frame/1", timeout)
        except Exception as exc:
            last_err = str(exc)
            continue

        if st0 != 200 or st1 != 200:
            last_err = f"frame_http_{st0}_{st1}"
            continue

        bind0 = _binding_tuple_from_headers(h0)
        bind1 = _binding_tuple_from_headers(h1)
        exact_match = (
            json_bind[0] != ""
            and json_bind[1] > 0
            and json_bind == bind0
            and json_bind == bind1
        )
        if exact_match:
            is_fresh = bool(data.get("pair_fresh")) and not bool(data.get("held"))
            if not is_fresh:
                data["pred_spot_valid"] = False
                data["pred_spot_cam0_mm"] = None
                data["pred_spot_uv0"] = None
                data["pred_spot_uv1"] = None
                data["follow_ray_valid"] = False
                data["follow_ray_start_uv0"] = None
                data["follow_ray_start_uv1"] = None
                data["follow_hit_valid"] = False
                data["follow_hit_cam0_mm"] = None
                data["follow_hit_uv0"] = None
                data["follow_hit_uv1"] = None
                if data.get("invalid_reason") in (None, "NONE"):
                    data["invalid_reason"] = "FRAME_HELD"
                if data.get("follow_invalid_reason") in (None, "NONE"):
                    data["follow_invalid_reason"] = "FRAME_HELD"
            return {
                **data,
                "ok": True,
                "read_only": True,
                "motor_control_available": False,
                "synthetic": bool(data.get("synthetic")),
                "frame_binding_ok": True,
                "binding_reason": "MATCHED",
                "cam0_jpeg_b64": base64.b64encode(b0).decode("ascii"),
                "cam1_jpeg_b64": base64.b64encode(b1).decode("ascii"),
            }
        last_err = f"PAIR_BINDING_MISMATCH(json={json_bind},cam0={bind0},cam1={bind1})"

    return {
        "ok": False,
        "read_only": True,
        "motor_control_available": False,
        "synthetic": False,
        "frame_binding_ok": False,
        "binding_reason": last_err,
        "pred_spot_valid": False,
        "pred_spot_cam0_mm": None,
        "pred_spot_uv0": None,
        "pred_spot_uv1": None,
        "follow_ray_valid": False,
        "follow_ray_start_uv0": None,
        "follow_ray_start_uv1": None,
        "follow_hit_valid": False,
        "follow_hit_cam0_mm": None,
        "follow_hit_uv0": None,
        "follow_hit_uv1": None,
        "follow_invalid_reason": "PAIR_BINDING_MISMATCH",
        "p6_valid": False,
        "p6_uv0": None,
        "p6_uv1": None,
        "cad_ref_valid": False,
        "cad_ref_uv0": None,
        "cad_ref_uv1": None,
        "invalid_reason": "PAIR_BINDING_MISMATCH",
        "cam0_jpeg_b64": None,
        "cam1_jpeg_b64": None,
    }


def render_voa_preview_html() -> str:
    """Pure read-only HTML/JS viewer: displays board-computed overlay & paired images only."""
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>板端实时虚拟光点只读预览 (VOA Preview · Read-Only)</title>
<style>
  body { margin:0; background:#0b1020; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  .banner { background:#1e293b; border-bottom:1px solid #334155; padding:10px 18px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  .title { font-size:16px; font-weight:700; color:#f8fafc; }
  .pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .pill-ro { background:#0f766e; color:#ccfbf1; }
  .pill-ok { background:#166534; color:#dcfce7; }
  .pill-bad { background:#991b1b; color:#fee2e2; }
  .pill-warn { background:#92400e; color:#fef3c7; }
  .pill-syn { background:#b45309; color:#fef3c7; }
  .meta { padding:10px 18px; display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:8px; background:#0f172a; border-bottom:1px solid #1e293b; font-size:12px; }
  .card { background:#111827; border:1px solid #1f2937; border-radius:8px; padding:8px 10px; }
  .card b { color:#94a3b8; display:block; font-size:11px; margin-bottom:2px; }
  .views { display:grid; grid-template-columns:1fr 1fr; gap:12px; padding:12px 18px; }
  .panel { background:#111827; border:1px solid #1f2937; border-radius:10px; overflow:hidden; }
  .panel-hdr { padding:7px 12px; background:#1e293b; font-size:12px; display:flex; justify-content:space-between; }
  canvas { width:100%; height:auto; display:block; background:#020617; }
  .legend { padding:8px 18px 16px; font-size:12px; display:flex; flex-wrap:wrap; gap:18px; color:#cbd5e1; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }
</style>
</head>
<body>
<div class="banner">
  <div class="title">板端实时虚拟光点只读预览（板端计算 · Mac 仅绘制）</div>
  <div>
    <span class="pill pill-ro">只读模式 · 禁用串口与运动控制</span>
    <span class="pill pill-warn">软件预测，非真实光斑 · 非电机目标角</span>
    <span id="badge-synthetic" class="pill pill-syn" style="display:none">合成演示</span>
    <span id="badge-status" class="pill pill-bad">等待数据...</span>
  </div>
</div>

<div class="meta">
  <div class="card"><b>同帧对绑定 (Session / Pair / V4L2 Seq)</b><span id="m-bind">--</span></div>
  <div class="card"><b id="lbl-p6">P6 鼻尖目标</b><span id="m-p6">--</span></div>
  <div class="card"><b>固定 CAD 光轴 (参考 / 固定落点)</b><span id="m-fixed">--</span></div>
  <div class="card"><b>软件跟随光轴 (软件预测，非真实光斑)</b><span id="m-follow">--</span></div>
  <div class="card"><b>表面面片 / 失效原因</b><span id="m-reason">--</span></div>
</div>

<div class="views">
  <div class="panel">
    <div class="panel-hdr"><span>CAM0 (主摄 4K 坐标投影)</span><span id="c0-seq">seq=--</span></div>
    <canvas id="cv0" width="640" height="360"></canvas>
  </div>
  <div class="panel">
    <div class="panel-hdr"><span>CAM1 (副摄 1080p 坐标投影)</span><span id="c1-seq">seq=--</span></div>
    <canvas id="cv1" width="640" height="360"></canvas>
  </div>
</div>

<div class="legend">
  <span><i class="dot" style="background:#22d3ee"></i><span id="leg-p6">P6 鼻尖目标点</span></span>
  <span><i class="dot" style="border:2px dashed #facc15;background:transparent"></i>固定 CAD 参考点（仅参考，非落点）</span>
  <span><i class="dot" style="background:#f43f5e"></i>固定 CAD 预测落点（软件预测，非真实光斑）</span>
  <span><i class="dot" style="background:#22c55e"></i>软件跟随光轴 &amp; 首交点（软件预测，非真实光斑 / 非电机目标角；无交点时留空）</span>
</div>

<script>
const cv0 = document.getElementById('cv0'), ctx0 = cv0.getContext('2d');
const cv1 = document.getElementById('cv1'), ctx1 = cv1.getContext('2d');
let pollGen = 0;

function clearCanvas(ctx, cv, msg) {
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = 'rgba(153,27,27,0.82)';
  ctx.fillRect(10, 10, 340, 28);
  ctx.fillStyle = '#fee2e2';
  ctx.font = 'bold 13px sans-serif';
  ctx.fillText(msg || '无效/失配：已清空叠层', 18, 29);
}

function clearAll(reason) {
  const badge = document.getElementById('badge-status');
  badge.className = 'pill pill-bad';
  badge.textContent = '已清空: ' + (reason || 'INVALID');
  const synBadge = document.getElementById('badge-synthetic');
  if (synBadge) synBadge.style.display = 'none';
  document.getElementById('m-bind').textContent = '-- (已清空)';
  document.getElementById('m-p6').textContent = '-- (已清空)';
  document.getElementById('m-fixed').textContent = 'null (已清空)';
  document.getElementById('m-follow').textContent = 'null (已清空)';
  document.getElementById('m-reason').textContent = reason || 'INVALID';
  document.getElementById('c0-seq').textContent = 'seq=--';
  document.getElementById('c1-seq').textContent = 'seq=--';
  clearCanvas(ctx0, cv0, '已清空: ' + (reason || 'INVALID'));
  clearCanvas(ctx1, cv1, '已清空: ' + (reason || 'INVALID'));
}

function drawView(ctx, cv, img, size, d, camIdx) {
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (img) {
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
  }
  if (!d || !d.frame_binding_ok || !size || size[0] <= 0 || size[1] <= 0) {
    clearCanvas(ctx, cv, '帧对未匹配或无效：已清空叠层');
    return;
  }
  const sx = cv.width / size[0], sy = cv.height / size[1];
  const p6 = camIdx === 0 ? d.p6_uv0 : d.p6_uv1;
  const ref = camIdx === 0 ? d.cad_ref_uv0 : d.cad_ref_uv1;
  const spot = camIdx === 0 ? d.pred_spot_uv0 : d.pred_spot_uv1;
  const fStart = camIdx === 0 ? d.follow_ray_start_uv0 : d.follow_ray_start_uv1;
  const fHit = camIdx === 0 ? d.follow_hit_uv0 : d.follow_hit_uv1;

  /* 1. Fixed CAD optical axis (reference + fixed predicted spot) */
  if (d.cad_ref_valid && ref) {
    const x = ref[0] * sx, y = ref[1] * sy;
    ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
    ctx.fillStyle = '#facc15'; ctx.font = 'bold 12px monospace'; ctx.fillText('CAD Ref', x + 13, y + 4);
  }
  if (d.pred_spot_valid && spot) {
    const x = spot[0] * sx, y = spot[1] * sy;
    ctx.strokeStyle = '#f43f5e'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#f43f5e'; ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
    ctx.font = 'bold 12px monospace'; ctx.fillText('Fixed Spot', x + 11, y - 6);
  }

  /* 2. Software follow virtual ray + first forward surface hit (never substitutes P6) */
  if (d.follow_ray_valid && fStart) {
    const x0 = fStart[0] * sx, y0 = fStart[1] * sy;
    const endUv = (d.follow_hit_valid && fHit) ? fHit : (d.p6_valid ? p6 : null);
    if (endUv) {
      const x1 = endUv[0] * sx, y1 = endUv[1] * sy;
      ctx.save();
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      if (!d.follow_hit_valid) ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
    }
  }
  if (d.follow_hit_valid && fHit) {
    const x = fHit[0] * sx, y = fHit[1] * sy;
    ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x, y - 8); ctx.lineTo(x + 8, y); ctx.lineTo(x, y + 8); ctx.lineTo(x - 8, y); ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = '#22c55e'; ctx.font = 'bold 12px monospace';
    const off = typeof d.follow_hit_p6_offset_mm === 'number' ? d.follow_hit_p6_offset_mm : 0;
    ctx.fillText(off > 2.0 ? `Follow Hit (d=${off.toFixed(1)}mm)` : 'Follow Hit', x + 11, y + 14);
  }

  /* 3. P6 nose-tip target (strictly same-frame stereo) */
  if (d.p6_valid && p6) {
    const x = p6[0] * sx, y = p6[1] * sy;
    ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x - 8, y); ctx.lineTo(x + 8, y); ctx.moveTo(x, y - 8); ctx.lineTo(x, y + 8); ctx.stroke();
    ctx.fillStyle = '#22d3ee'; ctx.font = 'bold 12px monospace';
    ctx.fillText(d.synthetic ? 'P6(合成)' : 'P6', x + 10, y - 4);
  }
}

function updateMetrics(d) {
  const isSyn = !!d.synthetic;
  const synBadge = document.getElementById('badge-synthetic');
  if (synBadge) synBadge.style.display = isSyn ? 'inline-block' : 'none';
  document.getElementById('lbl-p6').textContent = isSyn ? 'P6 鼻尖点（合成演示）' : 'P6 鼻尖目标（当帧真实双目）';
  document.getElementById('leg-p6').textContent = isSyn ? 'P6 鼻尖点（合成演示，非真实双目）' : 'P6 鼻尖目标点（当帧真实双目）';

  const badge = document.getElementById('badge-status');
  if (d.frame_binding_ok && (d.follow_hit_valid || d.pred_spot_valid)) {
    badge.className = isSyn ? 'pill pill-syn' : 'pill pill-ok';
    badge.textContent = isSyn ? '合成演示 · 同帧对已匹配' : '同帧对已匹配 · 软件预测有效';
  } else if (d.frame_binding_ok && d.follow_ray_valid) {
    badge.className = 'pill pill-warn';
    badge.textContent = '同帧对已匹配 · 跟随射线有效(无表面交点)';
  } else {
    badge.className = 'pill pill-bad';
    badge.textContent = '无效: ' + (d.follow_invalid_reason || d.invalid_reason || d.binding_reason || 'UNKNOWN');
  }
  document.getElementById('m-bind').textContent =
    `${d.session_id || '--'} | pair=${d.stereo_pair_id ?? '--'} | c0=${d.cam0_v4l2_seq ?? '--'} c1=${d.cam1_v4l2_seq ?? '--'} | bind=${d.frame_binding_ok}`;
  document.getElementById('m-p6').textContent =
    d.p6_valid && d.p6_cam0_mm ? `src=${d.p6_source} (${d.p6_cam0_mm.map(v=>v.toFixed(1)).join(', ')}) mm` : `无效 (src=${d.p6_source ?? '--'})`;
  const refTxt = d.cad_ref_valid && d.cad_ref_cam0_mm ? `ref=(${d.cad_ref_cam0_mm.map(v=>v.toFixed(1)).join(',')})` : 'ref=无';
  const spotTxt = d.pred_spot_valid && d.pred_spot_cam0_mm ? `spot=(${d.pred_spot_cam0_mm.map(v=>v.toFixed(1)).join(',')})` : 'spot=null';
  document.getElementById('m-fixed').textContent = `${refTxt} | ${spotTxt}`;
  if (d.follow_hit_valid && d.follow_hit_cam0_mm) {
    const off = typeof d.follow_hit_p6_offset_mm === 'number' ? d.follow_hit_p6_offset_mm.toFixed(1) : '--';
    document.getElementById('m-follow').textContent =
      `hit=(${d.follow_hit_cam0_mm.map(v=>v.toFixed(1)).join(', ')}) mm | ΔP6=${off}mm`;
  } else if (d.follow_ray_valid) {
    document.getElementById('m-follow').textContent =
      `ray有效 · hit=null (${d.follow_invalid_reason || 'NO_HIT'}，不拿P6冒充)`;
  } else {
    document.getElementById('m-follow').textContent = 'null (已清空)';
  }
  document.getElementById('m-reason').textContent =
    `tris=${d.valid_surface_tris ?? 0} rej=${d.depth_rejected_tris ?? 0} | fixed=${d.invalid_reason || '--'} follow=${d.follow_invalid_reason || '--'}`;
  document.getElementById('c0-seq').textContent = `pair=${d.stereo_pair_id ?? '--'} seq=${d.cam0_v4l2_seq ?? '--'}`;
  document.getElementById('c1-seq').textContent = `pair=${d.stereo_pair_id ?? '--'} seq=${d.cam1_v4l2_seq ?? '--'}`;
}

async function pollOnce() {
  const gen = ++pollGen;
  let d;
  try {
    const r = await fetch('/api/voa-preview/state', { cache: 'no-store' });
    if (gen !== pollGen) return;
    if (!r || !r.ok) {
      clearAll('POLL_HTTP_' + (r ? r.status : 'ERR'));
      return;
    }
    d = await r.json();
    if (gen !== pollGen) return;
  } catch (e) {
    if (gen !== pollGen) return;
    clearAll('POLL_NETWORK_ERROR');
    return;
  }

  if (!d || !d.frame_binding_ok || !d.cam0_jpeg_b64 || !d.cam1_jpeg_b64) {
    clearAll((d && (d.invalid_reason || d.binding_reason)) || 'PAIR_BINDING_MISMATCH');
    return;
  }

  const i0 = new Image(), i1 = new Image();
  let ok0 = false, ok1 = false, failed = false;
  function maybeCommit() {
    if (gen !== pollGen || failed) return;
    if (ok0 && ok1) {
      updateMetrics(d);
      drawView(ctx0, cv0, i0, d.cam0_size, d, 0);
      drawView(ctx1, cv1, i1, d.cam1_size, d, 1);
    }
  }
  function onDecodeFail(tag) {
    if (gen !== pollGen || failed) return;
    failed = true;
    clearAll('JPEG_DECODE_FAILED_' + tag);
  }
  i0.onload = () => { ok0 = true; maybeCommit(); };
  i1.onload = () => { ok1 = true; maybeCommit(); };
  i0.onerror = () => onDecodeFail('CAM0');
  i1.onerror = () => onDecodeFail('CAM1');
  i0.src = 'data:image/jpeg;base64,' + d.cam0_jpeg_b64;
  i1.src = 'data:image/jpeg;base64,' + d.cam1_jpeg_b64;
}

if (typeof window === 'undefined' || !window.__VOA_PREVIEW_NO_AUTO_POLL__) {
  (async function loop() {
    await pollOnce();
    setTimeout(loop, 120);
  })();
}
</script>
</body>
</html>
"""
