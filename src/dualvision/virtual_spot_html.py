"""Read-only Live Virtual Optical Spot (CAD-proxy approximation) viewer & backend state helper.

Pure calculation & visualization only:
- Never sends motor, light, or UART commands.
- Never modifies calibration files or board services.
- Explicitly labels the virtual optical axis as a v56 CAD mechanical proxy until optical calibration.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

import cv2
import numpy as np

from .calibration import load_calibration
from .spec_25pt import LandmarkIndex
from .virtual_optical_axis import (
    FACE_NECK_25PT_TRIANGLES,
    estimate_face_surface_virtual_spot,
    v56_head_cad_assembly,
)

_LANDMARK_LABELS: dict[int, str] = {
    int(LandmarkIndex.P0_LEFT_INNER_CANTHUS): "P0 左内眼角",
    int(LandmarkIndex.P1_LEFT_OUTER_CANTHUS): "P1 左外眼角",
    int(LandmarkIndex.P2_RIGHT_INNER_CANTHUS): "P2 右内眼角",
    int(LandmarkIndex.P3_RIGHT_OUTER_CANTHUS): "P3 右外眼角",
    int(LandmarkIndex.P4_NASION): "P4 鼻根",
    int(LandmarkIndex.P5_NASAL_BRIDGE_MIDPOINT): "P5 鼻梁中点",
    int(LandmarkIndex.P6_NOSE_TIP): "P6 鼻尖",
    int(LandmarkIndex.P7_LEFT_ALAR_OUTER_EDGE): "P7 左鼻翼",
    int(LandmarkIndex.P8_RIGHT_ALAR_OUTER_EDGE): "P8 右鼻翼",
    int(LandmarkIndex.P9_LEFT_MOUTH_CORNER): "P9 左嘴角",
    int(LandmarkIndex.P10_RIGHT_MOUTH_CORNER): "P10 右嘴角",
    int(LandmarkIndex.P11_UPPER_LIP_MIDPOINT): "P11 上唇中点",
    int(LandmarkIndex.P12_CHIN_TIP): "P12 下巴尖",
    int(LandmarkIndex.P13_LEFT_ZYGOMATIC_PROMINENCE): "P13 左颧骨",
    int(LandmarkIndex.P14_RIGHT_ZYGOMATIC_PROMINENCE): "P14 右颧骨",
    int(LandmarkIndex.P15_LEFT_TRAGUS): "P15 左耳屏",
    int(LandmarkIndex.P16_LEFT_UPPER_HELIX): "P16 左耳上缘",
    int(LandmarkIndex.P17_RIGHT_TRAGUS): "P17 右耳屏",
    int(LandmarkIndex.P18_RIGHT_UPPER_HELIX): "P18 右耳上缘",
    int(LandmarkIndex.P19_STERNAL_NOTCH): "P19 胸骨切迹",
    int(LandmarkIndex.P20_ANTERIOR_NECK_MIDPOINT): "P20 颈前中点",
    int(LandmarkIndex.P21_LEFT_UPPER_LATERAL_NECK): "P21 左上颈侧",
    int(LandmarkIndex.P22_RIGHT_UPPER_LATERAL_NECK): "P22 右上颈侧",
    int(LandmarkIndex.P23_LEFT_NECK_SHOULDER_JUNCTION): "P23 左颈肩交界",
    int(LandmarkIndex.P24_RIGHT_NECK_SHOULDER_JUNCTION): "P24 右颈肩交界",
}


def _project_point_stereo(pt_cam0_mm: tuple[float, float, float], calib) -> tuple[list[float] | None, list[float] | None]:
    arr = np.asarray(pt_cam0_mm, dtype=np.float64).reshape(1, 1, 3)
    if not np.isfinite(arr).all() or arr[0, 0, 2] <= 10.0:
        return None, None
    uv0, _ = cv2.projectPoints(arr, np.zeros(3), np.zeros(3), calib.cam0.K, calib.cam0.dist_coeffs)
    rvec1, _ = cv2.Rodrigues(calib.R)
    tvec1 = np.asarray(calib.T_mm, dtype=np.float64).reshape(3, 1)
    uv1, _ = cv2.projectPoints(arr, rvec1, tvec1, calib.cam1.K, calib.cam1.dist_coeffs)
    p0 = [round(float(uv0[0, 0, 0]), 2), round(float(uv0[0, 0, 1]), 2)]
    p1 = [round(float(uv1[0, 0, 0]), 2), round(float(uv1[0, 0, 1]), 2)]
    return p0, p1


def compute_live_virtual_spot_state(
    daemon_url: str,
    calib_path: Path,
    *,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Fetch live board /api/status (read-only GET) and compute CAD-proxy virtual spot on face."""
    base = daemon_url.rstrip("/")
    with urllib.request.urlopen(f"{base}/api/status", timeout=timeout) as resp:
        st = json.loads(resp.read().decode("utf-8"))

    aa = st.get("aa55") or {}
    act_yaw = aa.get("act_yaw_deg")
    act_pitch = aa.get("act_pitch_deg")
    pts3d = st.get("points_3d") or []

    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    res = estimate_face_surface_virtual_spot(
        pts3d,
        cad,
        act_yaw_deg=float(act_yaw) if act_yaw is not None else None,
        act_pitch_deg=float(act_pitch) if act_pitch is not None else None,
    )

    spot_uv0: list[float] | None = None
    spot_uv1: list[float] | None = None
    ray_ref_uv0: list[float] | None = None
    ray_ref_uv1: list[float] | None = None
    valid_z = [
        float((p.get("xyz_mm") if isinstance(p, dict) else p)[2])
        for p in pts3d
        if (isinstance(p, dict) and p.get("source", 0) != 0 and len(p.get("xyz_mm", [])) == 3 and p["xyz_mm"][2] > 100.0)
        or (isinstance(p, list) and len(p) == 3 and p[2] > 100.0)
    ]
    face_pts_3d = [
        np.asarray(p.get("xyz_mm") if isinstance(p, dict) else p, dtype=np.float64)
        for i, p in enumerate(pts3d[:19])
        if (isinstance(p, dict) and p.get("source", 0) != 0 and len(p.get("xyz_mm", [])) == 3 and p["xyz_mm"][2] > 100.0)
        or (isinstance(p, list) and len(p) == 3 and p[2] > 100.0)
    ]
    face_z_mm = float(np.median([p[2] for p in face_pts_3d])) if face_pts_3d else None
    face_euclid_mm = float(np.median([float(np.linalg.norm(p)) for p in face_pts_3d])) if face_pts_3d else None

    def _pt_z(idx: int) -> float | None:
        if idx >= len(pts3d):
            return None
        p = pts3d[idx]
        if isinstance(p, dict):
            if p.get("source", 0) == 0:
                return None
            xyz = p.get("xyz_mm")
        else:
            xyz = p
        if isinstance(xyz, list) and len(xyz) == 3 and np.isfinite(xyz).all() and float(xyz[2]) > 100.0:
            return float(xyz[2])
        return None

    p6_z_mm = _pt_z(6)
    p12_z_mm = _pt_z(12)
    ref_z_mm = face_z_mm if face_z_mm is not None else (float(np.median(valid_z)) if valid_z else 500.0)
    calib_summary: dict[str, Any] | None = None
    if calib_path.is_file():
        calib = load_calibration(calib_path)
        calib_summary = {
            "baseline_mm": round(float(calib.baseline_mm), 3),
            "stereo_rms_px": round(float(calib.stereo_rms_px), 3),
        }
        if res.ray_origin_cam0_mm is not None and res.ray_dir_cam0 is not None:
            o = np.asarray(res.ray_origin_cam0_mm, dtype=np.float64)
            d_vec = np.asarray(res.ray_dir_cam0, dtype=np.float64)
            ref_pt = tuple(float(x) for x in (o + max(100.0, ref_z_mm - o[2]) * d_vec))
            ray_ref_uv0, ray_ref_uv1 = _project_point_stereo(ref_pt, calib)
        if res.ok and res.spot_cam0_mm is not None:
            spot_uv0, spot_uv1 = _project_point_stereo(res.spot_cam0_mm, calib)

    hit_tri_labels: list[str] | None = None
    if res.hit_triangle_indices is not None:
        hit_tri_labels = [_LANDMARK_LABELS.get(i, f"P{i}") for i in res.hit_triangle_indices]

    nearest_label = (
        _LANDMARK_LABELS.get(res.nearest_landmark_idx, f"P{res.nearest_landmark_idx}")
        if res.nearest_landmark_idx is not None
        else None
    )

    return {
        "ok": True,
        "compute_owner": "mac_fallback",
        "readonly_notice": "纯计算只读 · 不开光 · 不动电机 · 不发 UART 指令",
        "approximation_badge": "CAD 近似光轴 (v56 机械代理 · 未做光学标定)",
        "seq": st.get("seq"),
        "fps": round(float(st.get("fps") or 0.0), 1),
        "sync_delta_ms": round(float(st.get("sync_delta_ms") or 0.0), 2),
        "track_state": st.get("track_state"),
        "cam0_size": st.get("cam0_size") or [3840, 2160],
        "cam1_size": st.get("cam1_size") or [1920, 1080],
        "cam0_uv": st.get("cam0_uv") or [],
        "cam1_uv": st.get("cam1_uv") or [],
        "points_3d": pts3d,
        "triangles": [list(t) for t in FACE_NECK_25PT_TRIANGLES],
        "calib": calib_summary,
        "stereo_face_distance": {
            "method": "stereo_triangulation_cam0_z",
            "valid_face_points": len(face_pts_3d),
            "face_z_mm": round(face_z_mm, 1) if face_z_mm is not None else None,
            "face_z_cm": round(face_z_mm / 10.0, 1) if face_z_mm is not None else None,
            "face_euclid_mm": round(face_euclid_mm, 1) if face_euclid_mm is not None else None,
            "face_euclid_cm": round(face_euclid_mm / 10.0, 1) if face_euclid_mm is not None else None,
            "p6_z_mm": round(p6_z_mm, 1) if p6_z_mm is not None else None,
            "p6_z_cm": round(p6_z_mm / 10.0, 1) if p6_z_mm is not None else None,
            "p12_z_mm": round(p12_z_mm, 1) if p12_z_mm is not None else None,
            "p12_z_cm": round(p12_z_mm / 10.0, 1) if p12_z_mm is not None else None,
        },
        "aa55": {
            "link_ok": bool(aa.get("link_ok", False)),
            "act_yaw_deg": act_yaw,
            "act_pitch_deg": act_pitch,
            "status_ts_us": aa.get("status_ts_us"),
        },
        "virtual_spot": {
            "ok": res.ok,
            "status": res.status,
            "approximation_label": res.approximation_label,
            "mesh_mode": res.mesh_mode,
            "valid_triangle_count": res.valid_triangle_count,
            "ray_origin_cam0_mm": [round(x, 2) for x in res.ray_origin_cam0_mm] if res.ray_origin_cam0_mm else None,
            "ray_dir_cam0": [round(x, 4) for x in res.ray_dir_cam0] if res.ray_dir_cam0 else None,
            "spot_cam0_mm": [round(x, 2) for x in res.spot_cam0_mm] if res.spot_cam0_mm else None,
            "spot_base_mm": [round(x, 2) for x in res.spot_base_mm] if res.spot_base_mm else None,
            "forward_distance_mm": round(res.forward_distance_mm, 2) if res.forward_distance_mm is not None else None,
            "hit_triangle_indices": list(res.hit_triangle_indices) if res.hit_triangle_indices else None,
            "hit_triangle_labels": hit_tri_labels,
            "nearest_landmark_idx": res.nearest_landmark_idx,
            "nearest_landmark_label": nearest_label,
            "nearest_landmark_dist_mm": round(res.nearest_landmark_dist_mm, 2)
            if res.nearest_landmark_dist_mm is not None
            else None,
            "dist_to_p12_mm": round(res.dist_to_p12_mm, 2) if res.dist_to_p12_mm is not None else None,
            "dist_to_p6_mm": round(res.dist_to_p6_mm, 2) if res.dist_to_p6_mm is not None else None,
            "spot_cam0_uv": spot_uv0,
            "spot_cam1_uv": spot_uv1,
            "ray_ref_z_mm": round(ref_z_mm, 1),
            "ray_ref_cam0_uv": ray_ref_uv0,
            "ray_ref_cam1_uv": ray_ref_uv1,
            "valid_3d_point_count": len(valid_z),
        },
    }


def fetch_board_virtual_spot_state(
    daemon_url: str,
    *,
    timeout: float = 1.5,
) -> dict[str, Any] | None:
    """Fetch 100% board-computed /api/virtual-spot/state (zero Mac calculation).

    Returns None only if the daemon returns HTTP 404 (legacy binary without board virtual-spot).
    """
    base = daemon_url.rstrip("/")
    req = urllib.request.Request(f"{base}/api/virtual-spot/state", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                data.setdefault("compute_owner", "board")
                return data
            return None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def proxy_board_virtual_spot_follow(
    daemon_url: str,
    action: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 1.5,
) -> tuple[int, dict[str, Any]] | None:
    """Proxy POST /api/virtual-spot/follow/{start,stop,target} directly to board dualvisiond.

    Returns None only if the daemon returns HTTP 404 (legacy binary).
    """
    base = daemon_url.rstrip("/")
    raw = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/virtual-spot/follow/{action}",
        data=raw,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except Exception:
            payload = {"ok": False, "error": f"HTTP {exc.code}"}
        return int(exc.code), payload


def render_virtual_spot_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>DualVision · 实时虚拟光点 (CAD 近似)</title>
<style>
  :root {
    --bg: #0c1017; --card: #151c27; --border: #253042; --text: #e6edf7;
    --muted: #8ea0b8; --cyan: #22d3ee; --pink: #f43f5e; --mint: #34d399; --amber: #fbbf24;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 18px; border-bottom: 1px solid var(--border); background: #101621; }
  .title { font-size: 16px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 12px; padding: 3px 9px; border-radius: 999px; font-weight: 600; }
  .badge-amber { background: rgba(251,191,36,0.16); color: var(--amber); border: 1px solid rgba(251,191,36,0.45); }
  .badge-mint { background: rgba(52,211,153,0.14); color: var(--mint); border: 1px solid rgba(52,211,153,0.4); }
  .main { padding: 14px 18px; display: grid; gap: 14px; }
  .views { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 960px) { .views { grid-template-columns: 1fr; } }
  .view-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
  .view-head { padding: 8px 12px; font-size: 13px; color: var(--muted); display: flex; justify-content: space-between; border-bottom: 1px solid var(--border); }
  .stage { position: relative; width: 100%; aspect-ratio: 16 / 9; background: #05070b; }
  .stage img, .stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
  .hud { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .label { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .val { font-size: 19px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .ok { color: var(--mint); }
  .miss { color: var(--amber); }
  .err { color: var(--pink); }
  a.nav { color: var(--cyan); text-decoration: none; font-size: 13px; }
  .ctrl-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; }
  select, button { font: inherit; font-size: 13px; border-radius: 8px; border: 1px solid var(--border); padding: 7px 12px; color: var(--text); background: #0e141f; cursor: pointer; }
  .btn-start { background: rgba(52,211,153,0.18); border-color: rgba(52,211,153,0.55); color: var(--mint); font-weight: 700; }
  .btn-stop { background: rgba(251,191,36,0.16); border-color: rgba(251,191,36,0.55); color: var(--amber); font-weight: 700; }
  .btn-estop { background: rgba(244,63,94,0.22); border-color: rgba(244,63,94,0.7); color: #ff8095; font-weight: 700; }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>实时虚拟光点 3D 落点 & 无光跟随</span>
    <span id="compute-badge" class="badge badge-mint">板端独立运算 · 网页仅显示</span>
    <span class="badge badge-amber">CAD 近似光轴 (v56 · +1/+1)</span>
    <span class="badge badge-mint">强制无光 · RED=0 / IR=0</span>
  </div>
  <div style="display:flex; gap:14px; align-items:center;">
    <a class="nav" href="/voa-preview">VOA 只读预览</a>
    <a class="nav" href="/formal-calib">正式双目标定</a>
    <a class="nav" href="/">主控制台</a>
  </div>
</header>

<div class="main">
  <div class="ctrl-bar">
    <span style="font-size:13px; color:var(--muted);">跟随靶点：</span>
    <select id="sel-target">
      <option value="6" selected>P6 鼻尖（默认）</option>
      <option value="12">P12 下巴尖</option>
      <option value="11">P11 上唇中点</option>
      <option value="9">P9 左嘴角</option>
      <option value="10">P10 右嘴角</option>
      <option value="13">P13 左颧骨</option>
      <option value="14">P14 右颧骨</option>
      <option value="4">P4 鼻根</option>
    </select>
    <button id="btn-follow-start" class="btn-start">开启无光跟随</button>
    <button id="btn-follow-stop" class="btn-stop">停止跟随</button>
    <button id="btn-estop" class="btn-estop">急停 (Esc)</button>
    <span id="follow-pill" class="badge badge-amber" style="margin-left:auto;">未开启 (IDLE)</span>
    <span style="font-size:12px; color:var(--muted);">提示：开启跟随时请关闭其他 8765 手动页防抢控</span>
  </div>
  <div class="views">
    <div class="view-card">
      <div class="view-head"><span>CAM0 · GC8613 (3840×2160)</span><span id="c0-info">—</span></div>
      <div class="stage">
        <img id="img0" alt="cam0" />
        <canvas id="cv0"></canvas>
      </div>
    </div>
    <div class="view-card">
      <div class="view-head"><span>CAM1 · IMX415 (1920×1080)</span><span id="c1-info">—</span></div>
      <div class="stage">
        <img id="img1" alt="cam1" />
        <canvas id="cv1"></canvas>
      </div>
    </div>
  </div>

  <div class="hud">
    <div class="card" style="border-color: rgba(34,211,238,0.45);">
      <div class="label">双目测距 · 脸部到设备距离 (CAM0 光心)</div>
      <div class="val" id="face-dist" style="color:var(--cyan);">—</div>
      <div class="sub" id="face-dist-sub">纯双目三角化 · 等待人脸进入双目视野</div>
    </div>
    <div class="card">
      <div class="label">虚拟光点状态</div>
      <div class="val" id="spot-status">连接中…</div>
      <div class="sub" id="spot-tri">命中面片：—</div>
    </div>
    <div class="card">
      <div class="label">脸上 3D 坐标 (CAM0 系, mm)</div>
      <div class="val" id="spot-xyz">—</div>
      <div class="sub" id="spot-dist">沿光轴前向距离：—</div>
    </div>
    <div class="card">
      <div class="label">距关键靶点误差 (mm)</div>
      <div class="val" id="spot-deltas">—</div>
      <div class="sub" id="spot-nearest">最近关键点：—</div>
    </div>
    <div class="card">
      <div class="label">流与角度回读 (只读)</div>
      <div class="val" id="stream-meta">—</div>
      <div class="sub" id="angle-meta">—</div>
    </div>
  </div>
</div>

<script>
const img0 = document.getElementById('img0');
const img1 = document.getElementById('img1');
const cv0 = document.getElementById('cv0');
const cv1 = document.getElementById('cv1');
let latestState = null;

function startPreviewLoop(imgEl, url) {
  let active = true;
  async function tick() {
    if (!active) return;
    try {
      const resp = await fetch(url + '?t=' + Date.now(), { cache: 'no-store' });
      if (resp.ok) {
        const blob = await resp.blob();
        const objUrl = URL.createObjectURL(blob);
        const prev = imgEl.dataset.objUrl;
        imgEl.onload = () => { if (prev) URL.revokeObjectURL(prev); };
        imgEl.dataset.objUrl = objUrl;
        imgEl.src = objUrl;
      }
    } catch (_) {}
    setTimeout(tick, 55);
  }
  tick();
}

function drawOverlay(canvas, size, ptsUv, triangles, spotUv, rayRefUv, targetIdx = 6, p12Idx = 12, p6Idx = 6) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!size || size.length < 2) return;
  const sx = w / size[0], sy = h / size[1];

  // Always draw faint dashed amber crosshair showing where the CAD optical axis points at face depth
  if (Array.isArray(rayRefUv) && rayRefUv.length === 2) {
    const rx = rayRefUv[0] * sx, ry = rayRefUv[1] * sy;
    ctx.save();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.78)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(rx, ry, 10, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(rx - 16, ry); ctx.lineTo(rx + 16, ry);
    ctx.moveTo(rx, ry - 16); ctx.lineTo(rx, ry + 16);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(251, 191, 36, 0.9)';
    ctx.font = '11px monospace';
    if (!spotUv) ctx.fillText('光轴指向(未落脸上)', rx + 13, ry + 4);
    ctx.restore();
  }

  // Subtle face surface wireframe
  if (Array.isArray(ptsUv) && Array.isArray(triangles)) {
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.28)';
    ctx.lineWidth = 1;
    for (const [a, b, c] of triangles) {
      const pa = ptsUv[a], pb = ptsUv[b], pc = ptsUv[c];
      if (!pa || !pb || !pc) continue;
      if ((pa[0] === 0 && pa[1] === 0) || (pb[0] === 0 && pb[1] === 0) || (pc[0] === 0 && pc[1] === 0)) continue;
      ctx.beginPath();
      ctx.moveTo(pa[0] * sx, pa[1] * sy);
      ctx.lineTo(pb[0] * sx, pb[1] * sy);
      ctx.lineTo(pc[0] * sx, pc[1] * sy);
      ctx.closePath();
      ctx.stroke();
    }
    // Draw all valid observed/template landmarks subtly, then highlight P6, P12, and selected target
    for (let i = 0; i < ptsUv.length; i++) {
      const p = ptsUv[i];
      if (!p || (p[0] <= 0 && p[1] <= 0)) continue;
      ctx.fillStyle = 'rgba(34, 211, 238, 0.72)';
      ctx.beginPath();
      ctx.arc(p[0] * sx, p[1] * sy, 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
    for (const [idx, color, tag] of [[p6Idx, '#34d399', 'P6'], [p12Idx, '#fbbf24', 'P12']]) {
      const p = ptsUv[idx];
      if (p && (p[0] > 0 || p[1] > 0)) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(p[0] * sx, p[1] * sy, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = '11px monospace';
        ctx.fillText(tag, p[0] * sx + 6, p[1] * sy - 4);
      }
    }
    if (Number.isInteger(targetIdx) && ptsUv[targetIdx]) {
      const tp = ptsUv[targetIdx];
      if (tp && (tp[0] > 0 || tp[1] > 0)) {
        ctx.strokeStyle = '#34d399';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(tp[0] * sx, tp[1] * sy, 8, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  // Draw Virtual Optical Spot crosshair only when hit OK
  if (Array.isArray(spotUv) && spotUv.length === 2) {
    const x = spotUv[0] * sx, y = spotUv[1] * sy;
    ctx.strokeStyle = '#f43f5e';
    ctx.fillStyle = 'rgba(244, 63, 94, 0.28)';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(x, y, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x - 18, y); ctx.lineTo(x + 18, y);
    ctx.moveTo(x, y - 18); ctx.lineTo(x, y + 18);
    ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 12px monospace';
    ctx.fillText('虚拟光点 (CAD近似)', x + 15, y - 8);
  }
}

async function pollState() {
  try {
    const resp = await fetch('/api/virtual-spot/state', { cache: 'no-store' });
    const d = await resp.json();
    latestState = d;
    const vs = d.virtual_spot || {};
    const fd = d.stereo_face_distance || {};
    const fdEl = document.getElementById('face-dist');
    const fdSub = document.getElementById('face-dist-sub');
    if (fd.face_z_cm != null) {
      fdEl.textContent = `${fd.face_z_cm.toFixed(1)} cm (${Math.round(fd.face_z_mm)} mm)`;
      const p6s = fd.p6_z_cm != null ? `鼻尖 P6: ${fd.p6_z_cm.toFixed(1)} cm` : '鼻尖 P6: —';
      const p12s = fd.p12_z_cm != null ? `下巴 P12: ${fd.p12_z_cm.toFixed(1)} cm` : '下巴 P12: —';
      fdSub.textContent = `${p6s} · ${p12s} · 直线 ${fd.face_euclid_cm.toFixed(1)} cm (${fd.valid_face_points}/19 点)`;
    } else {
      fdEl.textContent = '—';
      fdSub.textContent = '纯双目三角化 · 等待人脸进入双目视野';
    }
    const stEl = document.getElementById('spot-status');
    if (vs.ok) {
      stEl.textContent = '命中人脸表面';
      stEl.className = 'val ok';
    } else {
      stEl.textContent = vs.status === 'NO_INTERSECTION' ? '光轴未落到脸上' : (vs.status || '无有效人脸曲面');
      stEl.className = 'val miss';
    }
    document.getElementById('spot-tri').textContent = vs.hit_triangle_labels
      ? ('命中面片：' + vs.hit_triangle_labels.join(' - '))
      : ('有效面片数：' + (vs.valid_triangle_count ?? 0));

    document.getElementById('spot-xyz').textContent = vs.spot_cam0_mm
      ? (`X=${vs.spot_cam0_mm[0].toFixed(1)}  Y=${vs.spot_cam0_mm[1].toFixed(1)}  Z=${vs.spot_cam0_mm[2].toFixed(1)}`)
      : '—';
    document.getElementById('spot-dist').textContent = vs.forward_distance_mm != null
      ? (`沿光轴前向距离：${vs.forward_distance_mm.toFixed(1)} mm`)
      : '沿光轴前向距离：—';

    const p12 = vs.dist_to_p12_mm != null ? `P12 ${vs.dist_to_p12_mm.toFixed(1)}` : 'P12 —';
    const p6 = vs.dist_to_p6_mm != null ? `P6 ${vs.dist_to_p6_mm.toFixed(1)}` : 'P6 —';
    document.getElementById('spot-deltas').textContent = `${p12} · ${p6} mm`;
    document.getElementById('spot-nearest').textContent = vs.nearest_landmark_label
      ? (`最近点：${vs.nearest_landmark_label} (${vs.nearest_landmark_dist_mm.toFixed(1)} mm)`)
      : '最近关键点：—';

    document.getElementById('stream-meta').textContent = `${d.track_state || '—'} · ${d.fps ?? '—'} fps`;
    const cbEl = document.getElementById('compute-badge');
    if (cbEl) {
      if (d.compute_owner === 'board') {
        cbEl.textContent = '板端独立运算 · 网页仅显示';
        cbEl.className = 'badge badge-mint';
      } else {
        cbEl.textContent = 'Mac 兼容回退模式';
        cbEl.className = 'badge badge-amber';
      }
    }
    const aa = d.aa55 || {};
    const fl = d.follow || {};
    const flPill = document.getElementById('follow-pill');
    if (fl.state === 'ERROR') {
      flPill.textContent = `跟随异常 · ${fl.last_error || '请检查板端串口 --follow-uart'}`;
      flPill.className = 'badge badge-amber';
    } else if (fl.active) {
      const srcTag = fl.target_source && fl.target_source !== 'none' ? ` · ${fl.target_source}` : '';
      flPill.textContent = `板端无光跟随中 · ${fl.state || 'TRACKING'} (${fl.target_label || 'P6'}${srcTag})`;
      flPill.className = 'badge badge-mint';
    } else {
      flPill.textContent = `未开启 (${fl.state || 'IDLE'})`;
      flPill.className = 'badge badge-amber';
    }
    const errTxt = (fl.err_yaw_deg != null && fl.err_pitch_deg != null)
      ? ` · err=(${fl.err_yaw_deg >= 0 ? '+' : ''}${fl.err_yaw_deg}°, ${fl.err_pitch_deg >= 0 ? '+' : ''}${fl.err_pitch_deg}°)`
      : '';
    document.getElementById('angle-meta').textContent = `yaw=${aa.act_yaw_deg ?? '—'}° pitch=${aa.act_pitch_deg ?? '—'}°${errTxt}`;
    document.getElementById('c0-info').textContent = vs.spot_cam0_uv ? `spot=(${vs.spot_cam0_uv[0]}, ${vs.spot_cam0_uv[1]})` : 'no hit';
    document.getElementById('c1-info').textContent = vs.spot_cam1_uv ? `spot=(${vs.spot_cam1_uv[0]}, ${vs.spot_cam1_uv[1]})` : 'no hit';

    const tgtIdx = Number.isInteger(fl.target_idx) ? fl.target_idx : parseInt(document.getElementById('sel-target').value, 10);
    drawOverlay(cv0, d.cam0_size, d.cam0_uv, d.triangles, vs.spot_cam0_uv, vs.ray_ref_cam0_uv, tgtIdx);
    drawOverlay(cv1, d.cam1_size, d.cam1_uv, d.triangles, vs.spot_cam1_uv, vs.ray_ref_cam1_uv, tgtIdx);
  } catch (e) {
    const stEl = document.getElementById('spot-status');
    stEl.textContent = '连接异常';
    stEl.className = 'val err';
  }
  setTimeout(pollState, 80);
}

async function apiPost(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const data = await r.json();
  if (!r.ok && data && data.error) {
    const flPill = document.getElementById('follow-pill');
    if (flPill) {
      flPill.textContent = `操作被拒绝 · ${data.error}`;
      flPill.className = 'badge badge-amber';
    }
  }
  return data;
}
document.getElementById('btn-follow-start').addEventListener('click', () => {
  const idx = parseInt(document.getElementById('sel-target').value, 10);
  apiPost('/api/virtual-spot/follow/start', { target_idx: idx });
});
document.getElementById('btn-follow-stop').addEventListener('click', () => {
  apiPost('/api/virtual-spot/follow/stop', {});
});
document.getElementById('btn-estop').addEventListener('click', () => {
  apiPost('/api/virtual-spot/follow/stop', {});
});
document.getElementById('sel-target').addEventListener('change', (e) => {
  apiPost('/api/virtual-spot/follow/target', { target_idx: parseInt(e.target.value, 10) });
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') apiPost('/api/virtual-spot/follow/stop', {});
});

startPreviewLoop(img0, '/api/formal-calib/preview/cam0');
startPreviewLoop(img1, '/api/formal-calib/preview/cam1');
pollState();
</script>
</body>
</html>
"""
