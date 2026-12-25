"""Offline local Web Studio for operating live RV1126B dual cameras and viewing 3D scans."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import struct
from tempfile import NamedTemporaryFile, TemporaryDirectory
import threading
import time
import traceback
from typing import Any, Callable
from urllib.parse import unquote
import uuid
import webbrowser

import cv2
import numpy as np

from .calibration import (
    _board_detector,
    calibrate_stereo_from_pairs,
    compute_virtual_rectification,
    load_calibration,
    load_calibration_bin,
    save_calibration,
    save_calibration_bin,
)
from .capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    CameraFrame,
    FixtureFrameSource,
    StereoFramePair,
    demosaic_and_normalize_raw10,
    estimate_raw10_black_level,
    load_exposure_config,
    unpack_rkcif_raw10,
    unpack_rkcif_raw12,
)
from .edge_bridge import (
    deploy_edge_bundle_ssh,
    load_calibration_any,
    load_profile_any,
    run_synthetic_tracking,
    stage_edge_bundle,
    track_stereo_pair,
)
from .exporter import export_head_model
from .flame_head import EDGE_ANCHOR_NAMES, load_head_basis
from .formal_calib_html import render_formal_calib_html
from .formal_calib_studio import FormalCalibError, FormalCalibStudio
from .portal_nav import inject_unified_navbar, render_portal_html
from .optical_axis_studio import (
    OpticalAxisError,
    OpticalAxisStudio,
    render_optical_axis_html,
)
from .virtual_spot_follow import VirtualSpotFollower
from .virtual_spot_html import (
    compute_live_virtual_spot_state,
    fetch_board_virtual_spot_state,
    proxy_board_virtual_spot_follow,
    render_virtual_spot_html,
)
from .voa_preview_html import fetch_board_voa_preview_state, render_voa_preview_html
from .gimbal_control import (
    GimbalCommand,
    GimbalHandEyeCalibration,
    GimbalSafetySupervisor,
)
from .head_model import fit_head_model
from .head_tracker import render_tracking_overlay
from .head_multiview import (
    FACEID_SECTORS,
    estimate_monocular_head_pose,
    export_multiview_head_bundle,
    extract_multiview_observations,
    fit_monocular_faceid_head_neck,
    fit_multiview_head_neck,
)
from .landmarks import DualViewLandmarkDetector
from .nir25_live import NATIVE_SIZES, Nir25LiveTracker, unavailable_state
from .personal_skull import (
    StereoSkullObservation,
    clear_active_personal_skull,
    enroll_personal_skull,
    enroll_personal_skull_stereo_ba,
    load_active_personal_skull,
)

try:
    from .personal_skull import enroll_personal_skull_multiview_ba
except ImportError:
    enroll_personal_skull_multiview_ba = None  # type: ignore[assignment]

try:
    from .personal_skull import select_active_personal_skull
except ImportError:
    select_active_personal_skull = None  # type: ignore[assignment]

try:
    from .personal_skull import classify_pose_bin
except ImportError:
    classify_pose_bin = None  # type: ignore[assignment]

try:
    from . import face_identity as _face_identity_mod
except ImportError:
    _face_identity_mod = None
from .spec_25pt import CutoffReason, TargetId
from .triangulation import project_cam0_points, triangulate_landmarks
from .web_viewer import VIEWER_HTML_NAME, export_web_viewer
from .head_trial_html import HEAD_TRIAL_HTML_TEMPLATE
from .head_trial_studio import (
    HeadTrialManager,
    TrialConflictError,
    TrialNotFoundError,
    TrialUnavailableError,
)

try:
    from . import skin_detail  # type: ignore[attr-defined]
except ImportError:
    skin_detail = None

STUDIO_POSE_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "slot": 0,
        "title": "正面 0°",
        "instruction": "正视双目摄像头，保持自然平视，露出额头与下巴（必拍）",
    },
    {
        "slot": 1,
        "title": "向右转头 ~50°",
        "instruction": "向右转动头部约 50°，露出左侧脸颊、左耳廓与下颌线",
    },
    {
        "slot": 2,
        "title": "向左转头 ~50°",
        "instruction": "向左转动头部约 50°，露出右侧脸颊、右耳廓与下颌线",
    },
    {
        "slot": 3,
        "title": "大侧脸 ~75°",
        "instruction": "大幅度侧颜约 75°，补充耳后与颅侧三维轮廓",
    },
    {
        "slot": 4,
        "title": "微微抬头 ~20°",
        "instruction": "微微抬起下巴约 20°，充分拍摄下巴下方与正面/侧面颈部",
    },
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")

_ENROLL_BIN_ORDER: tuple[str, ...] = ("front", "left", "right", "up", "down")
_ENROLL_BIN_TARGETS: dict[str, int] = {
    "front": 3,
    "left": 3,
    "right": 3,
    "up": 2,
    "down": 2,
}
_ENROLL_CORE_BINS: tuple[str, ...] = ("front", "left", "right")
_ENROLL_BIN_HINTS: dict[str, str] = {
    "front": "请正对双目镜头（正面 0°），保持自然平视",
    "left": "请缓慢转头露出左侧脸（约 +45°）",
    "right": "请缓慢转头露出右侧脸（约 -45°）",
    "up": "请微微抬头（约 +15°~20°），露出下巴下方",
    "down": "请微微低头（约 -15°~20°），露出额头上方",
}
_ENROLL_MIN_SAMPLE_INTERVAL_S: float = 0.12
_MODERN_ENROLL_METHODS: tuple[str, ...] = ("stereo_2d_ba", "multiview_2d_ba", "multiview_stereo_2d_ba")


def _validate_subject_id(raw: Any, default: str = "me_01") -> str:
    if raw is None:
        return default
    if not isinstance(raw, str):
        raise ValueError("subject_id must be a string")
    stripped = raw.strip()
    if not stripped:
        return default
    if not _SAFE_ID_RE.match(stripped):
        raise ValueError(f"Invalid subject_id: {raw!r} (allowed: A-Z, a-z, 0-9, _, -, max 48 chars)")
    return stripped


def _classify_pose_bin(yaw_deg: float | None, pitch_deg: float | None = None) -> str | None:
    if yaw_deg is None or not math.isfinite(float(yaw_deg)):
        return None
    yaw = float(yaw_deg)
    pitch = float(pitch_deg) if (pitch_deg is not None and math.isfinite(float(pitch_deg))) else 0.0
    if classify_pose_bin is not None:
        try:
            res = classify_pose_bin(yaw, pitch)
            if isinstance(res, str) and res in _ENROLL_BIN_TARGETS:
                return res
            if res is None:
                return None
        except TypeError:
            try:
                res = classify_pose_bin(yaw)
                if isinstance(res, str) and res in _ENROLL_BIN_TARGETS:
                    return res
            except Exception:
                pass
        except Exception:
            pass
    if yaw >= 22.0:
        return "left"
    if yaw <= -22.0:
        return "right"
    if abs(yaw) <= 20.0 and pitch >= 12.0:
        return "up"
    if abs(yaw) <= 20.0 and pitch <= -12.0:
        return "down"
    if abs(yaw) <= 15.0 and abs(pitch) <= 12.0:
        return "front"
    return None


def _pose_decimation_for_smoothing(smoothing: str) -> int:
    if smoothing == "fast_follow":
        return 4
    if smoothing == "fast":
        return 2
    return 1


def _sanitize_subject_id(raw: str | None, default: str = "me_01") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_-")
    if not cleaned:
        return default
    return cleaned[:48]


def _encode_preview_jpeg(
    image_bgr: np.ndarray, *, max_width: int = 960, quality: int = 84
) -> bytes:
    h, w = image_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        resized = cv2.resize(
            image_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = image_bgr
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG preview")
    return bytes(buf)


def _draw_overlays(
    image_bgr: np.ndarray,
    *,
    board_corners: np.ndarray | None = None,
    face_points_px: np.ndarray | None = None,
    face_detected: bool = False,
) -> np.ndarray:
    vis = image_bgr.copy()
    if board_corners is not None and len(board_corners) > 0:
        pts = np.round(board_corners).astype(np.int32)
        for p in pts:
            cv2.circle(vis, (int(p[0]), int(p[1])), 7, (52, 211, 153), 2, cv2.LINE_AA)
    if face_detected and face_points_px is not None:
        pts_f = face_points_px
        valid = np.isfinite(pts_f).all(axis=1)
        for p in pts_f[valid][::3]:
            cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 3, (56, 189, 248), -1, cv2.LINE_AA)
    return vis


_SKIN_PNG_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")
_SKIN_BRACKET_MULTIPLIERS: tuple[float, ...] = (0.6, 1.0, 1.8)
_SKIN_EXPOSURE_LIMITS: dict[str, tuple[int, int, int]] = {
    "cam0_exposure": (16, 3300, 1200),
    "cam0_gain": (32, 1024, 192),
    "cam1_exposure": (16, 2200, 900),
    "cam1_gain": (32, 1024, 96),
}
_SKIN_FEATURES_UM: tuple[tuple[str, float], ...] = (
    ("粗大毛孔", 250.0),
    ("细小毛孔", 100.0),
    ("干纹细纹", 150.0),
    ("色斑痘印", 400.0),
)


def _sanitize_skin_filename(raw_name: str | None) -> str | None:
    if not raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name or "\x00" in raw_name:
        return None
    if Path(raw_name).name != raw_name:
        return None
    if not _SKIN_PNG_NAME_RE.match(raw_name):
        return None
    return raw_name


def _clamp_exposure_param(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    lo, hi, _ = _SKIN_EXPOSURE_LIMITS[name]
    return int(max(lo, min(hi, int(value))))


def _apply_source_exposure_overrides(
    source: Any,
    *,
    cam0_exposure: int | None = None,
    cam0_gain: int | None = None,
    cam1_exposure: int | None = None,
    cam1_gain: int | None = None,
    demosaic: str = "ea",
) -> None:
    """Safely apply sensor exposure/gain/demosaic overrides if supported by source."""
    overrides = {
        "cam0_exposure": _clamp_exposure_param("cam0_exposure", cam0_exposure),
        "cam0_gain": _clamp_exposure_param("cam0_gain", cam0_gain),
        "cam1_exposure": _clamp_exposure_param("cam1_exposure", cam1_exposure),
        "cam1_gain": _clamp_exposure_param("cam1_gain", cam1_gain),
    }
    apply_fn = getattr(source, "apply_sensor_exposure", None)
    if callable(apply_fn):
        try:
            apply_fn(**overrides)
        except TypeError:
            params = inspect.signature(apply_fn).parameters
            filtered = {k: v for k, v in overrides.items() if k in params}
            apply_fn(**filtered)
    else:
        for attr, val in overrides.items():
            if val is not None and hasattr(source, attr):
                setattr(source, attr, val)
    if hasattr(source, "demosaic_method"):
        setattr(source, "demosaic_method", demosaic)


def _build_skin_images_map(report: dict[str, Any], capture_dir: Path | None) -> dict[str, Any]:
    """Convert artifact paths/basenames in a skin detail report into safe /api/skin/image/ URLs."""
    artifacts = report.get("artifacts") if isinstance(report, dict) else None
    artifacts = artifacts if isinstance(artifacts, dict) else {}

    def _to_url(raw_val: Any, fallback_name: str | None = None) -> str | None:
        cand = str(raw_val).strip() if raw_val else (fallback_name or "")
        if not cand:
            return None
        fname = _sanitize_skin_filename(Path(cand).name)
        if fname is None:
            return None
        if capture_dir is not None and not (capture_dir / fname).is_file():
            if fallback_name:
                fb = _sanitize_skin_filename(fallback_name)
                if fb and (capture_dir / fb).is_file():
                    return f"/api/skin/image/{fb}"
            return None
        return f"/api/skin/image/{fname}"

    def _map_crops(obj: Any) -> Any:
        if isinstance(obj, dict):
            mapped: dict[str, Any] = {}
            for k, v in obj.items():
                if isinstance(v, (dict, list)):
                    mapped[str(k)] = _map_crops(v)
                else:
                    url = _to_url(v)
                    if url is not None:
                        mapped[str(k)] = url
            return mapped
        if isinstance(obj, list):
            out_list: list[Any] = []
            for v in obj:
                if isinstance(v, (dict, list)):
                    out_list.append(_map_crops(v))
                else:
                    url = _to_url(v)
                    if url is not None:
                        out_list.append(url)
            return out_list
        return {}

    return {
        "cam0_full": _to_url(artifacts.get("cam0_full"), "cam0_full.png"),
        "cam1_full": _to_url(artifacts.get("cam1_full"), "cam1_full.png"),
        "comparison_sheet": _to_url(artifacts.get("comparison_sheet"), "skin_microscope_sheet.png"),
        "roi_crops": _map_crops(artifacts.get("roi_crops", {})),
    }


def _fallback_analyze_skin_pair(
    cam0_bgr: np.ndarray,
    cam1_bgr: np.ndarray,
    *,
    calib: Any = None,
    cam0_meta: dict[str, Any] | None = None,
    cam1_meta: dict[str, Any] | None = None,
    output_dir: str | Path,
    label: str = "skin_test",
    demosaic_method: str = "ea",
) -> dict[str, Any]:
    """Compact offline fallback matching dualvision_skin_detail_v1 when skin_detail.py is absent."""
    del cam0_meta, cam1_meta
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    distance_mm: float | None = 500.0 if calib is not None else None
    fx_map: dict[str, float | None] = {"cam0": None, "cam1": None}
    if calib is not None:
        try:
            fx_map["cam0"] = float(calib.cam0.K[0, 0])
            fx_map["cam1"] = float(calib.cam1.K[0, 0])
        except Exception:
            fx_map = {"cam0": None, "cam1": None}

    def _analyze_one(cam_key: str, img_bgr: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        h, w = img_bgr.shape[:2]
        full_name = f"{cam_key}_full.png"
        if not cv2.imwrite(str(out_path / full_name), img_bgr):
            raise RuntimeError(f"Failed writing {full_name}")

        # Central ROI (~25% width/height, clamped to at least 64 px)
        rw = max(min(w, 64), min(w, int(round(w * 0.25))))
        rh = max(min(h, 64), min(h, int(round(h * 0.25))))
        x0 = max(0, (w - rw) // 2)
        y0 = max(0, (h - rh) // 2)
        x1 = min(w, x0 + rw)
        y1 = min(h, y0 + rh)
        roi_bgr = img_bgr[y0:y1, x0:x1]
        roi_name = f"{cam_key}_roi_center.png"
        cv2.imwrite(str(out_path / roi_name), roi_bgr)

        # Exposure stats on downsampled full frame for speed
        sub = img_bgr[::2, ::2] if (h >= 512 and w >= 512) else img_bgr
        luma = (
            0.114 * sub[:, :, 0].astype(np.float32)
            + 0.587 * sub[:, :, 1].astype(np.float32)
            + 0.299 * sub[:, :, 2].astype(np.float32)
        )
        clip_pct = float(np.mean(np.max(sub, axis=2) >= 252) * 100.0)
        exposure_stats = {
            "luma_mean": round(float(np.mean(luma)), 2),
            "luma_p50": round(float(np.percentile(luma, 50)), 2),
            "luma_p99": round(float(np.percentile(luma, 99)), 2),
            "clip_pct": round(clip_pct, 3),
        }

        # Focus sharpness & texture on ROI
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        tenengrad = float(np.mean(gx * gx + gy * gy))
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(lap.var())
        if lap_var >= 180.0:
            verdict = "锐利"
        elif lap_var >= 60.0:
            verdict = "良好"
        elif lap_var >= 20.0:
            verdict = "偏软"
        else:
            verdict = "失焦/平滑"

        blur = cv2.GaussianBlur(gray, (9, 9), 2.0)
        hp = gray - blur
        mean_gray = float(np.mean(gray))
        pore_contrast = float(np.std(hp) / max(mean_gray, 1.0) * 100.0)
        roi_clip_pct = float(np.mean(np.max(roi_bgr, axis=2) >= 252) * 100.0)
        noise_est = float(np.std(lap) / np.sqrt(6.0))
        snr_db = float(20.0 * np.log10(max(mean_gray, 1.0) / max(noise_est, 0.5)))

        fx = fx_map.get(cam_key)
        if fx is not None and fx > 1.0 and distance_mm is not None:
            um_per_px: float | None = round(float(distance_mm * 1000.0 / fx), 1)
            px_per_mm: float | None = round(float(fx / distance_mm), 2)
        else:
            um_per_px = None
            px_per_mm = None

        cam_report = {
            "resolution": [int(w), int(h)],
            "face_detected": False,
            "um_per_px": um_per_px,
            "px_per_mm": px_per_mm,
            "focus_score": {
                "tenengrad": round(tenengrad, 2),
                "laplacian_var": round(lap_var, 2),
                "verdict": verdict,
            },
            "skin_texture": {
                "pore_contrast": round(pore_contrast, 2),
                "highlight_clip_pct": round(roi_clip_pct, 3),
                "snr_db": round(snr_db, 2),
            },
            "exposure_stats": exposure_stats,
            "rois": {
                "center": {
                    "bbox": [int(x0), int(y0), int(x1), int(y1)],
                    "crop": roi_name,
                }
            },
        }
        return cam_report, roi_bgr

    cam0_rep, roi0 = _analyze_one("cam0", cam0_bgr)
    cam1_rep, roi1 = _analyze_one("cam1", cam1_bgr)

    # Render side-by-side microscope comparison sheet (preview top + zoomed ROI bottom)
    panel_w, top_h, bot_h, pad = 640, 360, 320, 12
    sheet_w = panel_w * 2 + pad * 3
    sheet_h = top_h + bot_h + pad * 3 + 36
    sheet = np.full((sheet_h, sheet_w, 3), 18, dtype=np.uint8)

    def _fit_panel(img: np.ndarray, tw: int, th: int, interp: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        scale = min(tw / float(max(1, iw)), th / float(max(1, ih)))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
        box = np.full((th, tw, 3), 8, dtype=np.uint8)
        ox, oy = (tw - nw) // 2, (th - nh) // 2
        box[oy : oy + nh, ox : ox + nw] = resized
        return box

    for idx, (cam_key, full_img, roi_img, rep) in enumerate(
        (("cam0", cam0_bgr, roi0, cam0_rep), ("cam1", cam1_bgr, roi1, cam1_rep))
    ):
        px = pad + idx * (panel_w + pad)
        py_top = pad + 28
        py_bot = py_top + top_h + pad
        sheet[py_top : py_top + top_h, px : px + panel_w] = _fit_panel(full_img, panel_w, top_h, cv2.INTER_AREA)
        sheet[py_bot : py_bot + bot_h, px : px + panel_w] = _fit_panel(roi_img, panel_w, bot_h, cv2.INTER_NEAREST)
        u_txt = f"{rep['um_per_px']} um/px" if rep["um_per_px"] is not None else "uncalibrated"
        hdr = f"{cam_key.upper()} {rep['resolution'][0]}x{rep['resolution'][1]} | {u_txt} | Ten={rep['focus_score']['tenengrad']:.0f}"
        cv2.putText(sheet, hdr, (px + 6, pad + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 240, 250), 1, cv2.LINE_AA)
        cv2.putText(
            sheet,
            f"{cam_key.upper()} 1:1 Microscope Zoom | SNR={rep['skin_texture']['snr_db']:.1f}dB Clip={rep['exposure_stats']['clip_pct']:.1f}%",
            (px + 6, py_bot + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (56, 211, 238),
            1,
            cv2.LINE_AA,
        )

    sheet_name = "skin_microscope_sheet.png"
    if not cv2.imwrite(str(out_path / sheet_name), sheet):
        raise RuntimeError(f"Failed writing {sheet_name}")

    u0, u1 = cam0_rep["um_per_px"], cam1_rep["um_per_px"]
    if u0 is not None and u1 is not None:
        finer_cam: str | None = "cam0" if u0 <= u1 else "cam1"
        best_um: float | None = min(u0, u1)
    elif u0 is not None:
        finer_cam, best_um = "cam0", u0
    elif u1 is not None:
        finer_cam, best_um = "cam1", u1
    else:
        finer_cam, best_um = None, None

    t0 = float(cam0_rep["focus_score"]["tenengrad"])
    t1 = float(cam1_rep["focus_score"]["tenengrad"])
    sharper_cam = "cam0" if t0 >= t1 else "cam1"

    resolvable_features: list[dict[str, Any]] = []
    for feat_name, feat_um in _SKIN_FEATURES_UM:
        c0_ok = bool(u0 is not None and (u0 * 2.0) <= feat_um)
        c1_ok = bool(u1 is not None and (u1 * 2.0) <= feat_um)
        if best_um is not None and (best_um * 2.0) <= feat_um:
            status = "resolvable"
            ok_flag = True
        elif best_um is not None and (best_um * 1.3) <= feat_um:
            status = "marginal"
            ok_flag = False
        else:
            status = "unresolvable"
            ok_flag = False
        resolvable_features.append(
            {
                "name": feat_name,
                "feature": feat_name,
                "size_um": feat_um,
                "cam0": c0_ok,
                "cam1": c1_ok,
                "resolvable": ok_flag,
                "status": status,
            }
        )

    if best_um is not None and distance_mm is not None:
        summary_cn = (
            f"工作距约 {distance_mm:.0f} mm：CAM0={u0} μm/px，CAM1={u1} μm/px"
            f"（{finer_cam.upper() if finer_cam else '—'} 空间精度更高，{sharper_cam.upper()} 锐度更佳）。"
        )
    else:
        summary_cn = (
            f"已完成满分辨率抓拍（未加载双目标定，暂不换算 μm/px）；"
            f"{sharper_cam.upper()} 锐度更高（Tenengrad={max(t0, t1):.1f}）。"
        )

    return {
        "schema": "dualvision_skin_detail_v1",
        "label": label,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "demosaic_method": demosaic_method,
        "distance_mm": distance_mm,
        "cameras": {"cam0": cam0_rep, "cam1": cam1_rep},
        "comparison": {
            "finer_um_per_px_cam": finer_cam,
            "sharper_cam": sharper_cam,
            "summary_cn": summary_cn,
            "resolvable_features": resolvable_features,
        },
        "artifacts": {
            "cam0_full": "cam0_full.png",
            "cam1_full": "cam1_full.png",
            "comparison_sheet": sheet_name,
            "roi_crops": {
                "cam0_center": "cam0_roi_center.png",
                "cam1_center": "cam1_roi_center.png",
            },
        },
    }


def _extract_report_sharpness_and_clip(report: dict[str, Any]) -> tuple[float, float]:
    cams = report.get("cameras") if isinstance(report, dict) else {}
    cams = cams if isinstance(cams, dict) else {}
    ten_vals: list[float] = []
    clip_vals: list[float] = []
    for k in ("cam0", "cam1"):
        c = cams.get(k)
        if not isinstance(c, dict):
            continue
        fs = c.get("focus_score") or {}
        es = c.get("exposure_stats") or {}
        if isinstance(fs, dict) and isinstance(fs.get("tenengrad"), (int, float)):
            ten_vals.append(float(fs["tenengrad"]))
        if isinstance(es, dict) and isinstance(es.get("clip_pct"), (int, float)):
            clip_vals.append(float(es["clip_pct"]))
    sharpness = float(sum(ten_vals) / len(ten_vals)) if ten_vals else 0.0
    clip_pct = float(max(clip_vals)) if clip_vals else 0.0
    return sharpness, clip_pct


def _select_best_bracket_index(step_items: list[dict[str, Any]]) -> tuple[int, dict[str, Any] | None]:
    """Select optimal bracket capture via skin_detail.compare_bracket_reports or sharpness/clip fallback."""
    extra_cmp: dict[str, Any] | None = None
    reports = [item["report"] for item in step_items]
    cmp_fn = getattr(skin_detail, "compare_bracket_reports", None) if skin_detail is not None else None
    if callable(cmp_fn):
        try:
            cmp_res = cmp_fn(reports)
            if isinstance(cmp_res, int) and 0 <= cmp_res < len(step_items):
                return cmp_res, {"source": "skin_detail.compare_bracket_reports", "best_index": cmp_res}
            if isinstance(cmp_res, dict):
                extra_cmp = dict(cmp_res)
                for idx_key in ("best_index", "winner_index", "selected_index"):
                    val = cmp_res.get(idx_key)
                    if isinstance(val, int) and 0 <= val < len(step_items):
                        return val, extra_cmp
                best_lbl = cmp_res.get("best_label") or cmp_res.get("winner_label")
                if best_lbl is not None:
                    for i, rep in enumerate(reports):
                        if rep.get("label") == best_lbl:
                            return i, extra_cmp
                best_rep = cmp_res.get("best_report")
                if isinstance(best_rep, dict):
                    for i, rep in enumerate(reports):
                        if rep is best_rep or (best_rep.get("label") and rep.get("label") == best_rep.get("label")):
                            return i, extra_cmp
        except Exception:
            extra_cmp = None

    # Built-in fallback: highest sharpness with clip_pct < 5%, else lowest clip_pct
    scored: list[tuple[int, float, float]] = []
    for i, rep in enumerate(reports):
        sharp, clip = _extract_report_sharpness_and_clip(rep)
        scored.append((i, sharp, clip))
    valid = [s for s in scored if s[2] < 5.0]
    if valid:
        best_idx = max(valid, key=lambda s: (s[1], -s[2]))[0]
    else:
        best_idx = min(scored, key=lambda s: (s[2], -s[1]))[0]
    return best_idx, extra_cmp


class _LiveRate:
    """Observed stream cadence over at most 30 intervals. Never infer from frame IDs."""

    def __init__(self) -> None:
        self.times: deque[float] = deque(maxlen=31)

    def sample(self, seconds: float) -> float:
        if self.times and seconds <= self.times[-1]:
            self.times.clear()
        self.times.append(seconds)
        if len(self.times) < 2:
            return 0.0
        return round((len(self.times) - 1) / (seconds - self.times[0]), 2)


class StudioSession:
    """Thread-safe controller backing the RV1126B Dual-Camera Web Studio."""

    def __init__(
        self,
        *,
        source_factory: Callable[[], Any],
        transport_label: str = "ssh:192.168.0.23",
        board_dir: str | Path = "captures/board",
        calib_path: str | Path = "captures/stereo.json",
        scans_dir: str | Path = "captures/scans",
        outputs_dir: str | Path = "outputs",
        board_config_path: str | Path = "artifacts/acceptance/calibration_target/board.json",
        charuco_pdf_path: str | Path = "artifacts/acceptance/calibration_target/charuco_7x5_A4.pdf",
        demo_dir: str | Path = "artifacts/acceptance/head_neck_demo",
        profiles_dir: str | Path | None = None,
        captures_dir: str | Path | None = None,
        max_sync_ms: float = 16.7,
        daemon_url: str | None = None,
        webrtc_cam0_url: str = "",
        webrtc_cam1_url: str = "",
    ) -> None:
        self.source_factory = source_factory
        self.transport_label = transport_label
        self.board_dir = Path(board_dir)
        self.calib_path = Path(calib_path)
        self.calib_bin_path = self.calib_path.with_suffix(".dvsc")
        self.scans_dir = Path(scans_dir)
        self.outputs_dir = Path(outputs_dir)
        self.board_config_path = Path(board_config_path)
        self.charuco_pdf_path = Path(charuco_pdf_path)
        self.demo_dir = Path(demo_dir)
        self.captures_dir = Path(captures_dir) if captures_dir is not None else self.calib_path.parent
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else (self.calib_path.parent / "profiles")
        self.max_sync_ms = float(max_sync_ms)

        self.capture_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._detector: DualViewLandmarkDetector | None = None
        self._image_cache: dict[str, bytes] = {}
        self._job: dict[str, Any] = {"status": "idle", "message": "就绪"}
        self._live_stop = threading.Event()
        self._live_thread: threading.Thread | None = None
        self._live_cond = threading.Condition()
        self._live_seq: int = 0
        self._live_telemetry: dict[str, Any] = {"running": False}
        self._live_mode: str = "track"
        self._live_latest_frames: tuple[
            int, np.ndarray, np.ndarray, float, tuple[int, int], tuple[int, int], tuple[int, int]
        ] | None = None
        self._calib_live_corners: dict[str, Any] = {
            "cam0_corners": 0, "cam1_corners": 0, "shared_corners": 0, "pts0_norm": [], "pts1_norm": [],
        }
        self._calib_cache_sig: tuple[float, float] = (-2.0, -2.0)
        self._calib_cache_summary: dict[str, Any] | None = None
        self._calib_crc_cache_sig: tuple[float, float] = (-2.0, -2.0)
        self._calib_crc_cache_val: str = ""
        self._nir25_state = unavailable_state()
        self._nir25_config = {"target_id": 1, "spot_reff_mm": 25., "smoothing": "balanced"}
        self._nir25_generation = 0
        self._nir25_updated = 0.
        self._nir25_tracker: Nir25LiveTracker | None = None
        self._nir25_tracker_calib_sig: tuple[Any, ...] = (-1.0, -1.0, "", -1.0)
        self._enroll_lock = threading.Lock()
        self._enroll_session: dict[str, Any] | None = None
        self._faceid_auto_recognize: bool = True
        self._gimbal_lock = threading.Lock()
        self._gimbal = GimbalSafetySupervisor(
            GimbalHandEyeCalibration(),
            hardware_interlock_ok=False,
        )
        self._gimbal_last_ts: float | None = None
        self._gimbal_cmd: GimbalCommand = self._gimbal.step(
            self._nir25_state,
            now_s=time.monotonic(),
            dt_s=1.0 / 60.0,
            operator_enable=False,
        )
        self._gimbal_state: dict[str, Any] = self._format_gimbal_state(
            self._gimbal_cmd, smoothing=str(self._nir25_config["smoothing"])
        )
        self.active_model_id: str | None = "demo" if self.demo_dir.is_dir() else None
        self._skin_latest_dir: Path | None = None
        self._skin_latest_report: dict[str, Any] | None = None
        self._skin_latest_capture_id: str | None = None
        self._skin_latest_bracket_summary: dict[str, Any] | None = None
        self._camera_names_lock = threading.Lock()
        self._cam_detected_names: dict[str, str | None] = {"cam0": None, "cam1": None}
        self._cam_native_sizes: dict[str, list[int] | None] = {"cam0": None, "cam1": None}
        self._cam_custom_names: dict[str, str | None] = {"cam0": None, "cam1": None}
        self._cam_probed_once = False
        self._load_camera_names_disk()
        self._discover_latest_skin_capture()
        self._daemon_url: str | None = (
            daemon_url.rstrip("/") if isinstance(daemon_url, str) and daemon_url.strip() else None
        )
        self._daemon_snap_slot: int = 0
        self._daemon_snap_lock = threading.Lock()
        self.head_trial = HeadTrialManager(
            captures_dir=self.captures_dir,
            calib_bin_path=self.calib_bin_path,
            profiles_dir=self.profiles_dir,
            detector_getter=self._get_detector,
            daemon_url=daemon_url,
            transport_label=self.transport_label,
            webrtc_cam0_url=webrtc_cam0_url,
            webrtc_cam1_url=webrtc_cam1_url,
        )
        self.formal_calib = FormalCalibStudio(
            captures_root=self.captures_dir,
            outputs_root=self.outputs_dir,
            prod_calib_json=self.calib_path,
            prod_calib_dvsc=self.calib_bin_path,
            daemon_url=daemon_url,
        )
        self.optical_axis = OpticalAxisStudio(
            sessions_root=self.captures_dir / "optical_axis_sessions",
            calib_path=self.calib_path,
            daemon_url=daemon_url,
        )
        self.virtual_spot_follower = VirtualSpotFollower(
            daemon_url_getter=lambda: self.formal_calib.daemon_url or "http://192.168.10.103:8765",
            calib_path=self.calib_path,
        )

    def close(self) -> None:
        try:
            self.virtual_spot_follower.stop()
        except Exception:
            pass
        self.stop_live_stream()
        if self._nir25_tracker is not None:
            try:
                self._nir25_tracker.close()
            except Exception:
                pass
            self._nir25_tracker = None
        with self._detector_lock:
            if self._detector is not None:
                self._detector.close()
                self._detector = None

    def _calib_file_signature(self) -> tuple[float, float]:
        t_json = self.calib_path.stat().st_mtime if self.calib_path.is_file() else -1.0
        t_bin = self.calib_bin_path.stat().st_mtime if self.calib_bin_path.is_file() else -1.0
        return (t_json, t_bin)

    def _get_cached_calib_summary(self) -> tuple[str, dict[str, Any] | None]:
        file_sig = self._calib_file_signature()
        sig_str = f"{file_sig[0]:.6f}:{file_sig[1]:.6f}"
        if file_sig != self._calib_cache_sig:
            summary: dict[str, Any] | None = None
            if self.calib_path.is_file():
                try:
                    cal = load_calibration(self.calib_path)
                    summary = {
                        "calib_path": str(self.calib_path),
                        "baseline_mm": round(float(cal.baseline_mm), 2),
                        "stereo_rms_px": round(float(cal.stereo_rms_px), 3),
                        "epipolar_median_px": round(float(cal.epipolar_median_px), 3),
                        "pairs_used": int(cal.pairs_used),
                        "source_mode": cal.source_mode,
                    }
                except Exception as exc:
                    summary = {"error": str(exc)}
            self._calib_cache_sig = file_sig
            self._calib_cache_summary = summary
        return sig_str, (dict(self._calib_cache_summary) if self._calib_cache_summary is not None else None)

    def _current_calib_sig(self) -> str:
        tracker = self._nir25_tracker
        if tracker is not None and getattr(tracker, "calib_sig", ""):
            return str(tracker.calib_sig)
        file_sig = self._calib_file_signature()
        if file_sig != self._calib_crc_cache_sig:
            crc_hex = ""
            try:
                if self.calib_bin_path.is_file():
                    raw = self.calib_bin_path.read_bytes()
                    if len(raw) >= 28:
                        crc_hex = f"{struct.unpack_from('<I', raw, 24)[0]:08x}"
                elif self.calib_path.is_file():
                    cal = load_calibration(self.calib_path)
                    with TemporaryDirectory(prefix="dualvision-crc-") as tmp:
                        dvsc = save_calibration_bin(cal, Path(tmp) / "stereo.dvsc")
                        crc_hex = f"{struct.unpack_from('<I', dvsc.read_bytes(), 24)[0]:08x}"
            except Exception:
                crc_hex = ""
            self._calib_crc_cache_sig = file_sig
            self._calib_crc_cache_val = crc_hex
        return self._calib_crc_cache_val

    def _active_profile_template_path(self) -> Path | None:
        active = load_active_personal_skull(self.profiles_dir.parent)
        if isinstance(active, dict):
            sid = active.get("subject_id")
            if sid:
                cand = self.profiles_dir / str(sid) / "skull_template.json"
                if cand.is_file():
                    return cand
        return None

    def _calib_signature(self) -> tuple[Any, ...]:
        t_json, t_bin = self._calib_file_signature()
        tpl = self._active_profile_template_path()
        tpl_str = str(tpl) if tpl is not None else ""
        tpl_mtime = tpl.stat().st_mtime if tpl is not None and tpl.is_file() else -1.0
        return (t_json, t_bin, tpl_str, tpl_mtime)

    def _get_or_reload_nir25_tracker(self) -> Nir25LiveTracker:
        sig = self._calib_signature()
        if self._nir25_tracker is None or sig != self._nir25_tracker_calib_sig:
            tpl = self._active_profile_template_path()
            if (
                self._nir25_tracker is not None
                and sig[:2] == self._nir25_tracker_calib_sig[:2]
                and hasattr(self._nir25_tracker, "reload_template")
            ):
                self._nir25_tracker.reload_template(tpl)
                self._nir25_tracker_calib_sig = sig
                return self._nir25_tracker
            if self._nir25_tracker is not None:
                try:
                    self._nir25_tracker.close()
                except Exception:
                    pass
                self._nir25_tracker = None
            decimation = _pose_decimation_for_smoothing(str(self._nir25_config.get("smoothing", "balanced")))
            init_params = inspect.signature(Nir25LiveTracker.__init__).parameters
            kwargs: dict[str, Any] = {}
            if "template_path" in init_params:
                kwargs["template_path"] = tpl
            if "pose_decimation" in init_params:
                kwargs["pose_decimation"] = decimation
            if "live_rmse_limit" in init_params:
                kwargs["live_rmse_limit"] = 15.0
            if "anchor_px_cap" in init_params:
                kwargs["anchor_px_cap"] = 15.0
            self._nir25_tracker = Nir25LiveTracker(self.calib_path, **kwargs)
            self._nir25_tracker.pose_decimation = decimation
            if hasattr(self._nir25_tracker, "set_faceid_auto"):
                try:
                    self._nir25_tracker.set_faceid_auto(self._faceid_auto_recognize)
                except Exception:
                    pass
            self._nir25_tracker_calib_sig = sig
        return self._nir25_tracker

    def _invalidate_nir25_template(self) -> None:
        with self._live_cond:
            prev = self._nir25_tracker_calib_sig
            self._nir25_tracker_calib_sig = (prev[0], prev[1], "", -1.0)
            self._nir25_generation += 1
            self._live_cond.notify_all()

    def _set_image_cache(self, key: str, data: bytes) -> None:
        self._image_cache[key] = data
        if len(self._image_cache) > 48:
            pinned = {"live_cam0", "live_cam1", "preview_cam0", "preview_cam1", "track_cam0", "track_cam1"}
            for old_key in list(self._image_cache.keys()):
                if len(self._image_cache) <= 36:
                    break
                if old_key not in pinned and old_key != key:
                    self._image_cache.pop(old_key, None)

    def set_live_mode(self, mode: str) -> dict[str, Any]:
        mode_clean = str(mode or "track").strip().lower()
        if mode_clean not in ("track", "calib"):
            raise ValueError(f"Unsupported live mode: {mode!r}")
        with self._live_cond:
            self._live_mode = mode_clean
            self._live_cond.notify_all()
        return {"mode": mode_clean}

    def _get_detector(self) -> DualViewLandmarkDetector:
        with self._detector_lock:
            if self._detector is None:
                self._detector = DualViewLandmarkDetector()
            return self._detector

    def _board_cfg(self) -> dict[str, Any] | None:
        if self.board_config_path.is_file():
            return json.loads(self.board_config_path.read_text(encoding="utf-8"))
        return None

    def _detect_board_corners(
        self, pair: StereoFramePair
    ) -> tuple[np.ndarray, np.ndarray, int]:
        cfg = self._board_cfg()
        if cfg is None:
            return np.empty((0, 2)), np.empty((0, 2)), 0
        _, detect = _board_detector(cfg)
        ids0, pts0 = detect(cv2.cvtColor(pair.cam0.image_bgr, cv2.COLOR_BGR2GRAY))
        ids1, pts1 = detect(cv2.cvtColor(pair.cam1.image_bgr, cv2.COLOR_BGR2GRAY))
        shared = int(len(np.intersect1d(ids0, ids1)))
        return pts0, pts1, shared

    def _append_board_pair(self, pair: StereoFramePair, serial: str) -> int:
        self.board_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = self.board_dir / "manifest.json"
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if data.get("schema") != "dualvision_capture_v1":
                raise ValueError(f"Unexpected capture manifest schema in {manifest_path}")
            if data.get("adb_serial") != serial:
                data["adb_serial"] = serial
        else:
            data = {"schema": "dualvision_capture_v1", "adb_serial": serial, "pairs": []}
        records: list[dict[str, Any]] = data["pairs"]
        next_id = max((int(r["pair_id"]) for r in records), default=-1) + 1
        with TemporaryDirectory(dir=self.board_dir, prefix=".studio-board-") as tmp:
            staged = Path(tmp)
            record: dict[str, Any] = {
                "pair_id": next_id,
                "source_mode": pair.source_mode,
                "sync_delta_ms": float(pair.sync_delta_ms),
            }
            for key, frame in (("cam0", pair.cam0), ("cam1", pair.cam1)):
                name = f"{key}_{next_id:04d}.png"
                if not cv2.imwrite(str(staged / name), frame.image_bgr):
                    raise RuntimeError(f"Could not write {name}")
                record[f"{key}_path"] = name
                record[f"{key}_timestamp_ms"] = float(frame.timestamp_ms)
                record[f"{key}_frame_index"] = int(frame.frame_index)
            records.append(record)
            (staged / manifest_path.name).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for file in staged.iterdir():
                if file != staged / manifest_path.name:
                    file.replace(self.board_dir / file.name)
            (staged / manifest_path.name).replace(manifest_path)
        return len(records)

    def reset_calib_pairs(self, *, last_only: bool = False) -> dict[str, Any]:
        manifest_path = self.board_dir / "manifest.json"
        if not manifest_path.is_file():
            return {"board_pairs_count": 0}
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        records: list[dict[str, Any]] = data.get("pairs", [])
        if last_only:
            if records:
                removed = records.pop()
                for key in ("cam0_path", "cam1_path"):
                    if key in removed:
                        p = self.board_dir / removed[key]
                        if p.is_file():
                            p.unlink()
        else:
            for rec in records:
                for key in ("cam0_path", "cam1_path"):
                    if key in rec:
                        p = self.board_dir / rec[key]
                        if p.is_file():
                            p.unlink()
            records.clear()
        manifest_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return {"board_pairs_count": len(records)}

    def _board_pairs_count(self) -> int:
        manifest_path = self.board_dir / "manifest.json"
        if not manifest_path.is_file():
            return 0
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return len(data.get("pairs", []))

    def _scan_dir(self, subject_id: str) -> Path:
        sid = _sanitize_subject_id(subject_id)
        return self.scans_dir / sid

    def _load_slot_meta(self, subject_id: str) -> dict[str, Any]:
        meta_path = self._scan_dir(subject_id) / "slot_meta.json"
        if meta_path.is_file():
            return json.loads(meta_path.read_text(encoding="utf-8"))
        return {"subject_id": _sanitize_subject_id(subject_id), "slots": {}}

    def _save_slot_meta(self, subject_id: str, data: dict[str, Any]) -> None:
        sdir = self._scan_dir(subject_id)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "slot_meta.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    def _list_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        if self.outputs_dir.is_dir():
            for child in sorted(self.outputs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if not child.is_dir() or not _SAFE_ID_RE.match(child.name):
                    continue
                if any(
                    (child / f).is_file()
                    for f in (VIEWER_HTML_NAME, "head_neck_profile.npz", "head_mesh.ply")
                ):
                    report = {}
                    rp = child / "head_neck_report.json"
                    mj = child / "head_model.json"
                    if rp.is_file():
                        report = json.loads(rp.read_text(encoding="utf-8"))
                    elif mj.is_file():
                        report = json.loads(mj.read_text(encoding="utf-8"))
                    models.append(
                        {
                            "id": child.name,
                            "label": f"{child.name}（真实重建{' · 真人贴图' if report.get('has_photo_texture') else ''}）",
                            "viewer_url": f"/viewer/{child.name}",
                            "has_photo_texture": bool(report.get("has_photo_texture")),
                        }
                    )
        if self.demo_dir.is_dir() and (
            (self.demo_dir / VIEWER_HTML_NAME).is_file()
            or (self.demo_dir / "head_neck_profile.npz").is_file()
        ):
            models.append(
                {
                    "id": "demo",
                    "label": "demo（标准头颈+安全球示例模型）",
                    "viewer_url": "/viewer/demo",
                    "has_photo_texture": False,
                }
            )
        return models

    def get_status(self, subject_id: str | None = None) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        calib_summary: dict[str, Any] | None = None
        if self.calib_path.is_file():
            try:
                cal = load_calibration(self.calib_path)
                calib_summary = {
                    "calib_path": str(self.calib_path),
                    "baseline_mm": round(float(cal.baseline_mm), 2),
                    "stereo_rms_px": round(float(cal.stereo_rms_px), 3),
                    "epipolar_median_px": round(float(cal.epipolar_median_px), 3),
                    "pairs_used": int(cal.pairs_used),
                    "source_mode": cal.source_mode,
                }
            except Exception as exc:
                calib_summary = {"error": str(exc)}

        slot_meta = self._load_slot_meta(sid).get("slots", {})
        slots: list[dict[str, Any]] = []
        for prompt in STUDIO_POSE_PROMPTS:
            k = str(prompt["slot"])
            info = slot_meta.get(k)
            cam0_png = self._scan_dir(sid) / f"slot_{k}_cam0.png"
            cam1_png = self._scan_dir(sid) / f"slot_{k}_cam1.png"
            captured = bool(info and cam0_png.is_file() and cam1_png.is_file())
            slots.append(
                {
                    **prompt,
                    "captured": captured,
                    "cam0_face_ok": bool(info.get("cam0_face_ok")) if info else False,
                    "cam1_face_ok": bool(info.get("cam1_face_ok")) if info else False,
                    "sync_delta_ms": info.get("sync_delta_ms") if info else None,
                    "cam0_url": f"/api/image/scan_{sid}_slot{k}_cam0" if captured else None,
                    "cam1_url": f"/api/image/scan_{sid}_slot{k}_cam1" if captured else None,
                }
            )

        models = self._list_models()
        active_id = self.active_model_id
        if active_id is None and models:
            active_id = models[0]["id"]

        with self._state_lock:
            job_copy = dict(self._job)

        return {
            "transport": self.transport_label,
            "subject_id": sid,
            "board_pairs_count": self._board_pairs_count(),
            "calibrated": calib_summary is not None and "error" not in calib_summary,
            "calibration": calib_summary,
            "slots": slots,
            "captured_slots_count": sum(1 for s in slots if s["captured"]),
            "models": models,
            "active_model_id": active_id,
            "job": job_copy,
        }

    def _capture_pair_from_daemon(self) -> tuple[StereoFramePair, str]:
        """Capture a native full-resolution synchronized stereo pair via dualvisiond /api/trial/snapshot."""
        import urllib.parse
        import urllib.request

        base = self._daemon_url
        if not base:
            raise RuntimeError("daemon_url is not configured")

        with self._daemon_snap_lock:
            self._daemon_snap_slot = (self._daemon_snap_slot + 1) % 2
            snap_id = f"calib_slot_{self._daemon_snap_slot}"

            def _http_json(path: str, payload: dict[str, Any] | None = None, timeout: float = 5.0) -> dict[str, Any]:
                data = json.dumps(payload).encode("utf-8") if payload is not None else None
                req = urllib.request.Request(
                    f"{base}{path}",
                    data=data,
                    headers={"Content-Type": "application/json"} if data is not None else {},
                    method="POST" if data is not None else "GET",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            def _http_bytes(path: str, timeout: float = 15.0) -> bytes:
                with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as resp:
                    return resp.read()

            _http_json("/api/trial/snapshot", {"snapshot_id": snap_id}, timeout=5.0)
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                st = _http_json("/api/trial/status", timeout=3.0)
                snap = st.get("snapshot") if isinstance(st, dict) else None
                state = str((snap or {}).get("state") or "")
                if state == "ready" and str((snap or {}).get("snapshot_id") or "") == snap_id:
                    break
                if state == "error":
                    raise RuntimeError(f"Board snapshot failed: {(snap or {}).get('error') or 'unknown'}")
                time.sleep(0.05)
            else:
                raise TimeoutError("Timed out waiting for dualvisiond native full-res snapshot")

            qs = urllib.parse.urlencode({"snapshot_id": snap_id})
            manifest = _http_json(f"/api/trial/snapshot/manifest?{qs}", timeout=5.0)
            cams_meta = manifest.get("cams")
            if not isinstance(cams_meta, list) or len(cams_meta) < 2:
                raise RuntimeError("Invalid snapshot manifest from dualvisiond")

            frames: list[CameraFrame] = []
            for idx in (0, 1):
                cm = cams_meta[idx]
                w = int(cm["width"])
                h = int(cm["height"])
                stride = int(cm["stride"])
                bayer = str(cm.get("bayer_phase") or ("RG10" if idx == 0 else "GB10"))
                flip_mode = "180" if int(cm.get("flip_180", 0)) else "none"
                raw_qs = urllib.parse.urlencode({"snapshot_id": snap_id, "cam": str(idx)})
                raw_bytes = _http_bytes(f"/api/trial/snapshot/raw?{raw_qs}", timeout=15.0)
                is_raw12 = stride >= w * 2
                if is_raw12:
                    raw10 = unpack_rkcif_raw12(raw_bytes, w, h, stride=stride)
                    bl = 48.0
                else:
                    raw10 = unpack_rkcif_raw10(raw_bytes, w, h, stride=stride)
                    bl = estimate_raw10_black_level(raw10, "auto")
                bgr = demosaic_and_normalize_raw10(
                    raw10,
                    bayer,
                    flip=flip_mode,
                    auto_wb=True,
                    gamma=2.2,
                    auto_exposure=True,
                    black_level=bl,
                )
                sensor_id = (
                    CAM0_DEFAULTS["sensor_id"]
                    if idx == 0
                    else ("cam1_imx415" if is_raw12 else CAM1_DEFAULTS["sensor_id"])
                )
                frames.append(
                    CameraFrame(
                        sensor_id=sensor_id,
                        image_bgr=bgr,
                        timestamp_ms=float(cm.get("timestamp_us", 0)) / 1000.0,
                        frame_index=int(cm.get("seq", manifest.get("pair_seq", 0))),
                        raw_metadata={
                            "from_daemon_snapshot": True,
                            "bayer_phase": bayer,
                            "raw_bits": 12 if is_raw12 else 10,
                            "flip_180": int(cm.get("flip_180", 0)),
                        },
                    )
                )

            pair = StereoFramePair(
                pair_id=int(manifest.get("pair_seq", 0)),
                cam0=frames[0],
                cam1=frames[1],
                sync_delta_ms=float(manifest.get("sync_delta_ms", 0.0)),
                source_mode="dualvisiond_snapshot",
            )
            return pair, f"daemon:{base}"

    def _capture_one_pair(self) -> tuple[StereoFramePair, str]:
        if self._daemon_url:
            return self._capture_pair_from_daemon()
        self.stop_live_stream()
        with self.capture_lock:
            with self.source_factory() as source:
                pair = source.capture_pair(self.max_sync_ms)
                serial = str(getattr(source, "serial", self.transport_label))
                return pair, serial

    def capture_preview(self) -> dict[str, Any]:
        pair, _ = self._capture_one_pair()
        pts0, pts1, shared = self._detect_board_corners(pair)
        lm0, lm1 = self._get_detector().detect_pair(pair)
        vis0 = _draw_overlays(
            pair.cam0.image_bgr,
            board_corners=pts0,
            face_points_px=lm0.points_px,
            face_detected=lm0.detected,
        )
        vis1 = _draw_overlays(
            pair.cam1.image_bgr,
            board_corners=pts1,
            face_points_px=lm1.points_px,
            face_detected=lm1.detected,
        )
        self._image_cache["preview_cam0"] = _encode_preview_jpeg(vis0)
        self._image_cache["preview_cam1"] = _encode_preview_jpeg(vis1)
        return {
            "sync_delta_ms": round(float(pair.sync_delta_ms), 2),
            "cam0_corners": int(len(pts0)),
            "cam1_corners": int(len(pts1)),
            "shared_corners": int(shared),
            "cam0_face_ok": bool(lm0.detected),
            "cam1_face_ok": bool(lm1.detected),
            "cam0_url": "/api/image/preview_cam0",
            "cam1_url": "/api/image/preview_cam1",
        }


    def get_live_status(self) -> dict[str, Any]:
        calib_sig, calib_summary = self._get_cached_calib_summary()
        with self._live_cond:
            return {
                **self._live_telemetry,
                "mode": self._live_mode,
                "calib_corners": dict(self._calib_live_corners),
                "calib_sig": calib_sig,
                "calibrated": calib_summary is not None and "error" not in calib_summary,
                "calibration": calib_summary,
            }

    def _format_gimbal_state(
        self, cmd: GimbalCommand, *, smoothing: str | None = None
    ) -> dict[str, Any]:
        mode = str(smoothing if smoothing is not None else self._nir25_config.get("smoothing", "balanced"))
        decimation = _pose_decimation_for_smoothing(mode)
        return {
            "pan_deg": round(math.degrees(cmd.pan_rad), 3),
            "tilt_deg": round(math.degrees(cmd.tilt_rad), 3),
            "pan_vel_deg_s": round(math.degrees(cmd.pan_vel_rad_s), 2),
            "tilt_vel_deg_s": round(math.degrees(cmd.tilt_vel_rad_s), 2),
            "state": cmd.state,
            "laser_enable": bool(cmd.laser_enable),
            "hold": bool(cmd.hold),
            "min_eye_clearance_mm": (
                round(float(cmd.min_eye_clearance_mm), 2)
                if cmd.min_eye_clearance_mm is not None and math.isfinite(cmd.min_eye_clearance_mm)
                else None
            ),
            "blank_reasons": list(cmd.blank_reasons),
            "gb01_hex": cmd.encode_gb01().hex(),
            "fast_follow_active": mode == "fast_follow",
            "pose_decimation": decimation,
        }

    def _step_gimbal(
        self, nir_state: dict[str, Any], *, now_s: float | None = None
    ) -> dict[str, Any]:
        ts = time.monotonic() if now_s is None else float(now_s)
        smoothing = str(self._nir25_config.get("smoothing", "balanced"))
        with self._gimbal_lock:
            if self._gimbal_last_ts is None:
                dt_s = 1.0 / 60.0
            else:
                dt_s = max(1e-3, min(0.1, ts - self._gimbal_last_ts))
            self._gimbal_last_ts = ts
            self._gimbal_cmd = self._gimbal.step(
                nir_state, now_s=ts, dt_s=dt_s, operator_enable=False
            )
            self._gimbal_state = self._format_gimbal_state(
                self._gimbal_cmd, smoothing=smoothing
            )
            return dict(self._gimbal_state)

    def get_gimbal_state(self) -> dict[str, Any]:
        with self._live_cond:
            smoothing = str(self._nir25_config.get("smoothing", "balanced"))
            stale = bool(
                not self._nir25_state["seq"]
                or not self._live_telemetry.get("running", False)
                or (time.monotonic() - self._nir25_updated > 1.2)
            )
        with self._gimbal_lock:
            if stale and self._gimbal_cmd.state != "PARKED":
                ts = time.monotonic()
                self._gimbal_last_ts = ts
                self._gimbal_cmd = self._gimbal.step(
                    unavailable_state(),
                    now_s=ts,
                    dt_s=1.0 / 60.0,
                    operator_enable=False,
                )
            self._gimbal_state = self._format_gimbal_state(
                self._gimbal_cmd, smoothing=smoothing
            )
            return dict(self._gimbal_state)

    def get_nir25_state(self) -> dict[str, Any]:
        with self._live_cond:
            state = self._nir25_state
            config = dict(self._nir25_config)
            if state["seq"] and (not self._live_telemetry["running"] or time.monotonic() - self._nir25_updated > 1.2):
                state = unavailable_state()
        return {**state, "config": config, "gimbal": self.get_gimbal_state()}

    def configure_nir25(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) - {"target_id", "spot_reff_mm", "smoothing", "reset"}:
            raise ValueError("Invalid NI25 configuration keys")
        with self._live_cond:
            config = {**self._nir25_config, **{k: v for k, v in body.items() if k != "reset"}}
            target, spot, smoothing = (config[k] for k in ("target_id", "spot_reff_mm", "smoothing"))
            if type(target) is not int or target not in {int(t) for t in TargetId}:
                raise ValueError("target_id must be an integer from 0 to 9")
            if type(spot) not in (int, float) or spot not in (15., 25.):
                raise ValueError("spot_reff_mm must be 15 or 25")
            if smoothing not in ("smooth", "balanced", "fast", "fast_follow") or type(body.get("reset", False)) is not bool:
                raise ValueError("Invalid smoothing or reset value")
            decimation = _pose_decimation_for_smoothing(smoothing)
            if config != self._nir25_config or body.get("reset"):
                self._nir25_config = config
                self._nir25_generation += 1
                self._nir25_state = unavailable_state()
                if self._nir25_tracker is not None:
                    self._nir25_tracker.pose_decimation = decimation
                self._live_cond.notify_all()
            return {
                "config": dict(config),
                "pose_decimation": decimation,
                "fast_follow_active": smoothing == "fast_follow",
            }

    def start_live_stream(self, *, max_duration_s: float = 3600.0) -> dict[str, Any]:
        def _live_worker() -> None:
            import select
            import shlex
            import struct
            import subprocess
            import time as _time

            latest = None
            finished = False
            preview_passthrough = False
            pair_rate, receive_rate, preview_rate = _LiveRate(), _LiveRate(), _LiveRate()

            def _run_preview() -> None:
                # A slow JPEG encoder may skip stale pairs, never block socket reads.
                processed = -1
                while True:
                    with self._live_cond:
                        self._live_cond.wait_for(
                            lambda: finished or self._live_stop.is_set()
                            or (latest is not None and latest[0] != processed))
                        if finished or self._live_stop.is_set():
                            return
                        processed, frames = latest[:2]
                        if preview_passthrough:
                            # DVL5 already carries board-encoded JPEGs; reuse them.
                            continue
                    try:
                        jpg0, jpg1 = (_encode_preview_jpeg(img, max_width=860, quality=76) for img in frames)
                    except Exception as exc:
                        with self._live_cond:
                            if not finished:
                                self._live_telemetry["preview_error"] = str(exc)
                                self._live_telemetry["preview_fps"] = 0.0
                        continue
                    with self._live_cond:
                        if finished or self._live_stop.is_set():
                            return
                        self._image_cache.update(live_cam0=jpg0, live_cam1=jpg1)
                        self._live_telemetry.pop("preview_error", None)
                        self._live_telemetry.update(
                            preview_seq=processed, preview_fps=preview_rate.sample(_time.monotonic()))
                        self._live_cond.notify_all()

            def _run_tracker() -> None:
                processed, generation = -1, -1
                last_calib_ts = 0.0
                try:
                    while True:
                        with self._live_cond:
                            self._live_cond.wait_for(
                                lambda: finished or self._live_stop.is_set()
                                or (latest is not None and latest[0] != processed))
                            if finished or self._live_stop.is_set():
                                return
                            seq, frames, timestamps, dimensions, received_at, fps = latest
                            config = dict(self._nir25_config)
                            revision = self._nir25_generation
                            live_mode = self._live_mode
                        processed = seq
                        if live_mode == "calib":
                            now_t = _time.monotonic()
                            if now_t - last_calib_ts < 0.16:
                                continue
                            last_calib_ts = now_t
                            bgr0, bgr1 = frames
                            h0, w0 = bgr0.shape[:2]
                            h1, w1 = bgr1.shape[:2]
                            tmp_pair = StereoFramePair(
                                pair_id=seq,
                                cam0=CameraFrame(CAM0_DEFAULTS["sensor_id"], bgr0, 0.0, seq, {}),
                                cam1=CameraFrame(CAM1_DEFAULTS["sensor_id"], bgr1, 0.0, seq, {}),
                                sync_delta_ms=0.0,
                                source_mode="live_preview",
                            )
                            pts0, pts1, shared = self._detect_board_corners(tmp_pair)
                            pts0_n = (pts0 / np.array([max(1, w0), max(1, h0)], dtype=np.float64)).tolist() if len(pts0) else []
                            pts1_n = (pts1 / np.array([max(1, w1), max(1, h1)], dtype=np.float64)).tolist() if len(pts1) else []
                            with self._live_cond:
                                self._calib_live_corners = {
                                    "cam0_corners": int(len(pts0)),
                                    "cam1_corners": int(len(pts1)),
                                    "shared_corners": int(shared),
                                    "pts0_norm": pts0_n,
                                    "pts1_norm": pts1_n,
                                }
                                self._live_telemetry = {
                                    **self._live_telemetry,
                                    "cam0_corners": int(len(pts0)),
                                    "cam1_corners": int(len(pts1)),
                                    "shared_corners": int(shared),
                                }
                            continue

                        tracker = self._get_or_reload_nir25_tracker()
                        smoothing = config.pop("smoothing")
                        if revision != generation:
                            tracker.pose_decimation = _pose_decimation_for_smoothing(smoothing)
                            tracker.reset(smoothing)
                            generation = revision
                        state = tracker.track(
                            *frames, seq=seq, timestamps_us=timestamps, received_at=received_at,
                            fps=fps, native_sizes=dimensions, **config)
                        self._step_gimbal(state, now_s=received_at)
                        self._ingest_multiview_enrollment_tick(
                            tracker, state, frames[0], now_s=received_at
                        )
                        with self._live_cond:
                            if not finished and not self._live_stop.is_set() and revision == self._nir25_generation:
                                self._nir25_state = state
                                self._nir25_updated = received_at
                except Exception as exc:
                    with self._live_cond:
                        if not finished and not self._live_stop.is_set():
                            self._nir25_state = unavailable_state(CutoffReason.INVALID_INPUT, error=str(exc))

            tracking = threading.Thread(target=_run_tracker, name="studio-nir25", daemon=True)
            tracking.start()
            preview = threading.Thread(target=_run_preview, name="studio-preview", daemon=True)
            preview.start()

            def _set_stage(msg: str) -> None:
                with self._live_cond:
                    if not self._live_stop.is_set():
                        self._live_telemetry = {**self._live_telemetry, "running": True, "stage": msg, "message": msg}
                        self._live_cond.notify_all()

            def _publish_frames(bgr0, bgr1, sync_ms, timestamps, dimensions, source_seq, protocol, jpegs=None):
                nonlocal latest, preview_passthrough
                t_now = _time.monotonic()
                fps = receive_rate.sample(t_now)
                # DVL2 has no capture clock. Its timestamp is only a host-side estimate.
                pair_fps = None if protocol == "DVL2" else pair_rate.sample(timestamps[0] / 1e6)
                with self._live_cond:
                    self._live_seq += 1
                    latest = (self._live_seq, (bgr0, bgr1), timestamps, dimensions, t_now, fps)
                    if jpegs is not None:
                        preview_passthrough = True
                        self._image_cache.update(live_cam0=jpegs[0], live_cam1=jpegs[1])
                        self._live_telemetry = {
                            **self._live_telemetry,
                            "preview_seq": self._live_seq,
                            "preview_fps": preview_rate.sample(t_now),
                            "preview_error": None,
                        }
                    self._live_latest_frames = (self._live_seq, bgr0, bgr1, float(sync_ms), dimensions[0], dimensions[1], timestamps)
                    nw0, nh0 = int(dimensions[0][0]), int(dimensions[0][1])
                    nw1, nh1 = int(dimensions[1][0]), int(dimensions[1][1])
                    self._update_detected_camera_info(
                        cam0_size=[nw0, nh0],
                        cam1_size=[nw1, nh1],
                    )
                    cam_info = self.get_camera_names(probe=False)
                    self._live_telemetry = {
                        "running": True, "seq": self._live_seq, "fps": fps,
                        "source_seq": source_seq, "timestamps_us": timestamps, "protocol": protocol,
                        "pair_fps": pair_fps, "receive_fps": fps,
                        "preview_seq": self._live_telemetry.get("preview_seq", 0),
                        "preview_fps": self._live_telemetry.get("preview_fps", 0.0),
                        "preview_error": self._live_telemetry.get("preview_error"),
                        "sync_delta_ms": round(float(sync_ms), 2),
                        "stage": "双目实时流已就绪",
                        "cam0_corners": int(self._calib_live_corners["cam0_corners"]),
                        "cam1_corners": int(self._calib_live_corners["cam1_corners"]),
                        "shared_corners": int(self._calib_live_corners["shared_corners"]),
                        "cam0_face_ok": any(self._nir25_state["cam0_overlay"]["points"]),
                        "cam1_face_ok": any(self._nir25_state["cam1_overlay"]["points"]),
                        "cam0_sensor": cam_info["cam0_name"],
                        "cam1_sensor": cam_info["cam1_name"],
                        "cam0_native_size": [nw0, nh0],
                        "cam1_native_size": [nw1, nh1],
                    }
                    self._live_cond.notify_all()

            try:
                if self._daemon_url:
                    import http.client
                    import urllib.parse

                    parsed_u = urllib.parse.urlparse(self._daemon_url)
                    d_host = parsed_u.hostname or "127.0.0.1"
                    d_port = parsed_u.port or (443 if parsed_u.scheme == "https" else 80)
                    _set_stage(f"1/2 正在连接板端双摄守护进程 ({d_host}:{d_port})...")
                    conn = http.client.HTTPConnection(d_host, d_port, timeout=4.0)
                    try:
                        conn.request("GET", "/api/status", headers={"Connection": "keep-alive"})
                        r_st = conn.getresponse()
                        st_raw = r_st.read()
                        if r_st.status != 200:
                            raise RuntimeError(f"dualvisiond /api/status HTTP {r_st.status}")
                        st0 = json.loads(st_raw.decode("utf-8"))
                        sz0 = st0.get("cam0_size") or [3840, 2160]
                        sz1 = st0.get("cam1_size") or [1920, 1080]
                        native_dims = ((int(sz0[0]), int(sz0[1])), (int(sz1[0]), int(sz1[1])))
                        self._update_detected_camera_info(
                            cam0_detected="GC8613" if native_dims[0] == (3840, 2160) else None,
                            cam1_detected="IMX415" if native_dims[1] == (1920, 1080) else None,
                            cam0_size=list(native_dims[0]),
                            cam1_size=list(native_dims[1]),
                        )
                        _set_stage("2/2 已接入板端 30fps 双摄预览流")
                        deadline = _time.monotonic() + max_duration_s
                        frame_idx = 0
                        last_status_t = _time.monotonic()
                        sync_ms = float(st0.get("sync_delta_ms", 0.0))
                        while not self._live_stop.is_set() and _time.monotonic() < deadline:
                            try:
                                now_m = _time.monotonic()
                                if now_m - last_status_t >= 1.0:
                                    conn.request("GET", "/api/status", headers={"Connection": "keep-alive"})
                                    rs = conn.getresponse()
                                    body_s = rs.read()
                                    if rs.status == 200:
                                        sd = json.loads(body_s.decode("utf-8"))
                                        sync_ms = float(sd.get("sync_delta_ms", sync_ms))
                                    last_status_t = now_m

                                conn.request("GET", f"/api/preview/cam0?t={frame_idx}", headers={"Connection": "keep-alive"})
                                r0 = conn.getresponse()
                                b0 = r0.read()
                                conn.request("GET", f"/api/preview/cam1?t={frame_idx}", headers={"Connection": "keep-alive"})
                                r1 = conn.getresponse()
                                b1 = r1.read()
                                if r0.status == 200 and r1.status == 200 and b0 and b1:
                                    img0 = cv2.imdecode(np.frombuffer(b0, dtype=np.uint8), cv2.IMREAD_COLOR)
                                    img1 = cv2.imdecode(np.frombuffer(b1, dtype=np.uint8), cv2.IMREAD_COLOR)
                                    if img0 is not None and img1 is not None:
                                        ts_us = int(_time.monotonic() * 1_000_000)
                                        _publish_frames(
                                            img0, img1, sync_ms,
                                            (ts_us, ts_us), native_dims, frame_idx, "dualvisiond_http",
                                        )
                                        frame_idx += 1
                                        _time.sleep(0.03)
                                        continue
                                _time.sleep(0.05)
                            except (OSError, http.client.HTTPException):
                                try:
                                    conn.close()
                                except Exception:
                                    pass
                                if self._live_stop.is_set():
                                    break
                                _time.sleep(0.2)
                                conn = http.client.HTTPConnection(d_host, d_port, timeout=4.0)
                    finally:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    return
                with self.capture_lock:
                    with self.source_factory() as source:
                        hold_fn = getattr(source, "hold_capture_session", None)
                        live_bin = Path(__file__).resolve().parents[2] / "artifacts/edge_build/rv1126b/rv1126b_live_stream"
                        ssh_base_fn = getattr(source, "_ssh_base", None)

                        if callable(hold_fn) and callable(ssh_base_fn) and live_bin.is_file():
                            _set_stage("1/3 正在安全切换板端相机通道（约 3 秒）...")
                            with hold_fn(max_duration_s=max_duration_s):
                                base = ssh_base_fn()
                                remote_bin = "/tmp/rv1126b_live_stream"
                                bin_bytes = live_bin.read_bytes()
                                _set_stage("2/3 正在启动有线双摄推流...")
                                chk = subprocess.run(
                                    [*base, f"[ -x {shlex.quote(remote_bin)} ] && wc -c < {shlex.quote(remote_bin)} || echo 0"],
                                    capture_output=True, text=True, timeout=5.0, check=False,
                                )
                                remote_sz = int(chk.stdout.strip()) if chk.returncode == 0 and chk.stdout.strip().isdigit() else 0
                                if remote_sz != len(bin_bytes):
                                    up = subprocess.run(
                                        [*base, f"cat > {shlex.quote(remote_bin)} && chmod +x {shlex.quote(remote_bin)}"],
                                        input=bin_bytes,
                                        capture_output=True,
                                        timeout=20.0,
                                        check=False,
                                    )
                                    if up.returncode != 0:
                                        raise RuntimeError(f"Upload live streamer failed: {up.stderr.decode(errors='replace')}")
                                import socket as _socket

                                def _recv_exact(sock: _socket.socket, n: int) -> bytearray | None:
                                    buf = bytearray(n)
                                    mv = memoryview(buf)
                                    off = 0
                                    while off < n:
                                        r = sock.recv_into(mv[off:], n - off)
                                        if r <= 0:
                                            return None
                                        off += r
                                    return buf

                                tcp_port = 18765
                                cam_meta = self.get_camera_names(probe=True)
                                flip0_arg = 0 if (
                                    str(cam_meta.get("cam0_detected") or "").upper() == "GC8613"
                                    or cam_meta.get("cam0_native_size") == [3840, 2160]
                                ) else 1
                                # DVL5 = color 4:2:0 JPEG: cam0 scale 6 (640x360), cam1 scale 4
                                # (480x270). Raw DVL3 needs 29 MB/s at 30 fps, above the
                                # 100BASE-TX direct link; DVL5 needs ~1.5-2 MB/s. cam1 keeps
                                # 480x270 because stereo depth is built from its native
                                # pixels: 320x180 nearly doubles the landmark error.
                                proc = subprocess.Popen(
                                    [*base, f"{shlex.quote(remote_bin)} 30 {tcp_port} 6 {flip0_arg} 1 DVL5 0 96 0 4"],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL,
                                )
                                sock: _socket.socket | None = None
                                try:
                                    assert proc.stdout is not None
                                    startup_deadline = _time.monotonic() + 10
                                    while not self._live_stop.is_set() and _time.monotonic() < startup_deadline:
                                        if select.select([proc.stdout], [], [], .2)[0]:
                                            break
                                    else:
                                        raise TimeoutError("Timed out waiting for live streamer")
                                    ready_line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
                                    if ready_line != f"READY {tcp_port}":
                                        raise RuntimeError(f"Live streamer failed to start: {ready_line!r}")
                                    sock = _socket.create_connection((str(source.host), tcp_port), timeout=5.0)
                                    deadline = _time.monotonic() + max_duration_s
                                    while not self._live_stop.is_set() and _time.monotonic() < deadline:
                                        hdr = _recv_exact(sock, 28)
                                        if hdr is None:
                                            break
                                        magic = bytes(hdr[:4])
                                        w0, h0, w1, h1, sync_us, _seq = struct.unpack("<6I", hdr[4:])
                                        jpegs = None
                                        if magic == b"DVL5":
                                            extension = _recv_exact(sock, 32)
                                            if extension is None:
                                                break
                                            t0, t1, nw0, nh0, nw1, nh1 = struct.unpack("<2Q4I", extension)
                                            lengths = _recv_exact(sock, 8)
                                            if lengths is None:
                                                break
                                            j0, j1 = struct.unpack("<2I", lengths)
                                            if not (0 < j0 <= (1 << 20) and 0 < j1 <= (1 << 20)):
                                                raise ValueError("Invalid DVL5 JPEG length")
                                            b0 = _recv_exact(sock, j0)
                                            b1 = _recv_exact(sock, j1)
                                            if b0 is None or b1 is None:
                                                break
                                            bgr0 = cv2.imdecode(np.frombuffer(b0, dtype=np.uint8), cv2.IMREAD_COLOR)
                                            bgr1 = cv2.imdecode(np.frombuffer(b1, dtype=np.uint8), cv2.IMREAD_COLOR)
                                            if (bgr0 is None or bgr1 is None
                                                    or bgr0.shape[:2] != (h0, w0)
                                                    or bgr1.shape[:2] != (h1, w1)):
                                                raise ValueError("Invalid DVL5 JPEG frame")
                                            dimensions = ((nw0, nh0), (nw1, nh1))
                                            jpegs = (bytes(b0), bytes(b1))
                                        elif magic == b"DVL3":
                                            extension = _recv_exact(sock, 32)
                                            if extension is None:
                                                break
                                            t0, t1, nw0, nh0, nw1, nh1 = struct.unpack("<2Q4I", extension)
                                            dimensions = ((nw0, nh0), (nw1, nh1))
                                        elif magic == b"DVL2":
                                            t0 = _time.monotonic_ns() // 1000
                                            t1 = t0 - sync_us
                                            dimensions = NATIVE_SIZES
                                        else:
                                            raise ValueError("Unknown live stream protocol")
                                        if any(
                                            limit < 320 or limit > 8192 or limit % 2
                                            for limit in (*dimensions[0], *dimensions[1])
                                        ) or any(
                                            d <= 0 or d > limit or d % 2
                                            for d, limit in zip((w0, h0, w1, h1), (*dimensions[0], *dimensions[1]))
                                        ):
                                            raise ValueError("Invalid DVL stream dimensions")
                                        if jpegs is None:
                                            n0 = (w0 * h0 * 3) // 2
                                            n1 = (w1 * h1 * 3) // 2
                                            b0 = _recv_exact(sock, n0)
                                            b1 = _recv_exact(sock, n1)
                                            if b0 is None or b1 is None:
                                                break
                                            yuv0 = np.frombuffer(b0, dtype=np.uint8).reshape((h0 * 3) // 2, w0)
                                            yuv1 = np.frombuffer(b1, dtype=np.uint8).reshape((h1 * 3) // 2, w1)
                                            bgr0 = cv2.cvtColor(yuv0, cv2.COLOR_YUV2BGR_I420)
                                            bgr1 = cv2.cvtColor(yuv1, cv2.COLOR_YUV2BGR_I420)
                                        _publish_frames(bgr0, bgr1, sync_us / 1000.0, (t0, t1),
                                                        dimensions, _seq, magic.decode("ascii"), jpegs=jpegs)
                                finally:
                                    if sock is not None:
                                        try:
                                            sock.close()
                                        except Exception:
                                            pass
                                    try:
                                        proc.terminate()
                                        proc.wait(timeout=2.0)
                                    except Exception:
                                        try:
                                            proc.kill()
                                            proc.wait(timeout=2.0)
                                        except Exception:
                                            pass
                                    source._run_adb_shell("pkill -INT rv1126b_live_stream 2>/dev/null || true", check=False)
                        else:
                            if callable(hold_fn):
                                ctx = hold_fn(max_duration_s=max_duration_s)
                            else:
                                from contextlib import nullcontext
                                ctx = nullcontext(source)
                            with ctx as sess:
                                deadline = _time.monotonic() + max_duration_s
                                while not self._live_stop.is_set() and _time.monotonic() < deadline:
                                    pair = sess.capture_pair(self.max_sync_ms)
                                    frames = (pair.cam0, pair.cam1)
                                    timestamps = tuple(max(0, round(f.timestamp_ms * 1000)) for f in frames)
                                    dimensions = tuple((f.image_bgr.shape[1], f.image_bgr.shape[0]) for f in frames)
                                    _publish_frames(*(f.image_bgr for f in frames), pair.sync_delta_ms,
                                                    timestamps, dimensions, pair.cam0.frame_index, "capture_pair")
            except Exception as exc:
                with self._live_cond:
                    self._live_telemetry = {"running": False, "error": str(exc), "seq": self._live_seq}
                    self._live_cond.notify_all()
            finally:
                with self._live_cond:
                    finished = True
                    self._live_latest_frames = None
                    self._nir25_state = unavailable_state()
                    if self._live_telemetry.get("running"):
                        self._live_telemetry = {**self._live_telemetry, "running": False}
                    self._live_cond.notify_all()
                tracking.join(timeout=2)
                preview.join(timeout=2)

        with self._live_cond:
            if self._live_thread is not None and self._live_thread.is_alive():
                return dict(self._live_telemetry)
            self._live_stop.clear()
            self._nir25_state = unavailable_state()
            self._image_cache.pop("live_cam0", None)
            self._image_cache.pop("live_cam1", None)
            self._live_telemetry = {"running": True, "seq": self._live_seq, "preview_seq": 0, "message": "正在连接 RV1126B 启动高速双目流..."}
            self._live_thread = threading.Thread(target=_live_worker, name="studio-video", daemon=True)
            self._live_thread.start()
            return dict(self._live_telemetry)

    def stop_live_stream(self) -> dict[str, Any]:
        with self._live_cond:
            self._live_stop.set()
            self._nir25_state = unavailable_state()
            self._live_cond.notify_all()
            t = self._live_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=12.0)
        with self._live_cond:
            self._live_telemetry = {**self._live_telemetry, "running": False}
            return dict(self._live_telemetry)

    def capture_calib_pose(self, *, min_shared_corners: int = 6, force: bool = False) -> dict[str, Any]:
        if self._daemon_url:
            pair, serial = self._capture_pair_from_daemon()
        else:
            # Never upscale low-resolution live preview frames into calibration samples.
            pair = self._snapshot_live_pair("live_calib", allow_upscale=False)
            if pair is None:
                pair, serial = self._capture_one_pair()
            else:
                serial = self.transport_label
        pts0, pts1, shared = self._detect_board_corners(pair)
        vis0 = _draw_overlays(pair.cam0.image_bgr, board_corners=pts0)
        vis1 = _draw_overlays(pair.cam1.image_bgr, board_corners=pts1)
        self._image_cache["preview_cam0"] = _encode_preview_jpeg(vis0)
        self._image_cache["preview_cam1"] = _encode_preview_jpeg(vis1)

        accepted = (shared >= min_shared_corners) or bool(force)
        count = self._board_pairs_count()
        if accepted:
            count = self._append_board_pair(pair, serial)
            msg = f"已采纳第 {count} 组标定板姿态（共视角点 {shared}）"
        else:
            msg = f"共视角点不足（{shared} < {min_shared_corners}），请调整标定板角度使双目均能完整看到棋盘格后重拍"
        return {
            "accepted": accepted,
            "sync_delta_ms": round(float(pair.sync_delta_ms), 2),
            "cam0_corners": int(len(pts0)),
            "cam1_corners": int(len(pts1)),
            "shared_corners": int(shared),
            "board_pairs_count": int(count),
            "cam0_url": "/api/image/preview_cam0",
            "cam1_url": "/api/image/preview_cam1",
            "message": msg,
        }

    def run_calibration(
        self,
        *,
        square_mm: float | None = None,
        marker_mm: float | None = None,
    ) -> dict[str, Any]:
        base_cfg = self._board_cfg()
        cfg: dict[str, Any] = dict(base_cfg) if base_cfg is not None else {
            "type": "charuco",
            "cols": 7,
            "rows": 5,
            "square_mm": 35.0,
            "marker_mm": 26.0,
            "dictionary": "DICT_5X5_100",
        }
        if square_mm is not None:
            sq = float(square_mm)
            if not np.isfinite(sq) or sq <= 0.0:
                raise ValueError("square_mm must be a positive finite number")
            cfg["square_mm"] = sq
            if marker_mm is None:
                cfg["marker_mm"] = round(sq * 26.0 / 35.0, 4)
        if marker_mm is not None:
            mk = float(marker_mm)
            if not np.isfinite(mk) or mk <= 0.0 or mk >= float(cfg["square_mm"]):
                raise ValueError("marker_mm must be positive and smaller than square_mm")
            cfg["marker_mm"] = mk

        calib_sync_ms = max(float(self.max_sync_ms), 20.5)
        with FixtureFrameSource(self.board_dir, loop=False) as source:
            calib = calibrate_stereo_from_pairs(
                (source.capture_pair(calib_sync_ms) for _ in range(len(source))),
                cfg,
                max_sync_delta_ms=calib_sync_ms,
            )
        self.calib_path.parent.mkdir(parents=True, exist_ok=True)
        save_calibration(calib, self.calib_path)
        save_calibration_bin(calib, self.calib_bin_path)
        self._calib_cache_sig = (-2.0, -2.0)
        with self._live_cond:
            self._nir25_tracker_calib_sig = (-1.0, -1.0, "", -1.0)
            self._nir25_generation += 1
            self._live_cond.notify_all()
        return {
            "calib_path": str(self.calib_path),
            "calib_bin_path": str(self.calib_bin_path),
            "baseline_mm": round(float(calib.baseline_mm), 2),
            "stereo_rms_px": round(float(calib.stereo_rms_px), 3),
            "epipolar_median_px": round(float(calib.epipolar_median_px), 3),
            "pairs_used": int(calib.pairs_used),
            "square_mm": round(float(cfg["square_mm"]), 3),
            "marker_mm": round(float(cfg["marker_mm"]), 3),
        }

    def _snapshot_live_pair(
        self,
        source_mode: str = "live_scan",
        *,
        allow_upscale: bool = True,
    ) -> StereoFramePair | None:
        live_snap = None
        with self._live_cond:
            if self._live_telemetry.get("running") and self._live_latest_frames is not None:
                live_snap = self._live_latest_frames
        if live_snap is None:
            return None
        seq, bgr0_s, bgr1_s, sync_ms, native0, native1, timestamps = live_snap
        is_native0 = (bgr0_s.shape[1], bgr0_s.shape[0]) == native0
        is_native1 = (bgr1_s.shape[1], bgr1_s.shape[0]) == native1
        if not allow_upscale and (not is_native0 or not is_native1):
            return None
        img0 = bgr0_s.copy() if is_native0 else cv2.resize(bgr0_s, native0, interpolation=cv2.INTER_CUBIC)
        img1 = bgr1_s.copy() if is_native1 else cv2.resize(bgr1_s, native1, interpolation=cv2.INTER_CUBIC)
        return StereoFramePair(
            pair_id=seq,
            cam0=CameraFrame(CAM0_DEFAULTS["sensor_id"], img0, timestamps[0] / 1000, seq, {"from_live": True}),
            cam1=CameraFrame(CAM1_DEFAULTS["sensor_id"], img1, timestamps[1] / 1000, seq, {"from_live": True}),
            sync_delta_ms=float(sync_ms),
            source_mode=source_mode,
        )

    def capture_scan_slot(self, subject_id: str, slot_idx: int) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        if not (0 <= int(slot_idx) < len(STUDIO_POSE_PROMPTS)):
            raise ValueError(f"slot_idx must be in 0..{len(STUDIO_POSE_PROMPTS) - 1}")
        pair = self._snapshot_live_pair("live_scan")
        if pair is None:
            pair, _ = self._capture_one_pair()
        lm0, lm1 = self._get_detector().detect_pair(pair)

        sdir = self._scan_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        cam0_path = sdir / f"slot_{slot_idx}_cam0.png"
        cam1_path = sdir / f"slot_{slot_idx}_cam1.png"
        if not cv2.imwrite(str(cam0_path), pair.cam0.image_bgr):
            raise RuntimeError(f"Failed writing {cam0_path}")
        if not cv2.imwrite(str(cam1_path), pair.cam1.image_bgr):
            raise RuntimeError(f"Failed writing {cam1_path}")

        vis0 = _draw_overlays(pair.cam0.image_bgr, face_points_px=lm0.points_px, face_detected=lm0.detected)
        vis1 = _draw_overlays(pair.cam1.image_bgr, face_points_px=lm1.points_px, face_detected=lm1.detected)
        key0 = f"scan_{sid}_slot{slot_idx}_cam0"
        key1 = f"scan_{sid}_slot{slot_idx}_cam1"
        self._set_image_cache(key0, _encode_preview_jpeg(vis0, max_width=720, quality=82))
        self._set_image_cache(key1, _encode_preview_jpeg(vis1, max_width=720, quality=82))

        meta = self._load_slot_meta(sid)
        meta.setdefault("slots", {})[str(slot_idx)] = {
            "slot": int(slot_idx),
            "source_mode": pair.source_mode,
            "sync_delta_ms": float(pair.sync_delta_ms),
            "cam0_sensor_id": pair.cam0.sensor_id,
            "cam1_sensor_id": pair.cam1.sensor_id,
            "cam0_timestamp_ms": float(pair.cam0.timestamp_ms),
            "cam1_timestamp_ms": float(pair.cam1.timestamp_ms),
            "cam0_frame_index": int(pair.cam0.frame_index),
            "cam1_frame_index": int(pair.cam1.frame_index),
            "cam0_face_ok": bool(lm0.detected),
            "cam1_face_ok": bool(lm1.detected),
            "captured_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._save_slot_meta(sid, meta)
        return {
            "subject_id": sid,
            "slot": int(slot_idx),
            "sync_delta_ms": round(float(pair.sync_delta_ms), 2),
            "cam0_face_ok": bool(lm0.detected),
            "cam1_face_ok": bool(lm1.detected),
            "cam0_url": f"/api/image/{key0}",
            "cam1_url": f"/api/image/{key1}",
        }

    def clear_scan(self, subject_id: str, slot_idx: int | None = None) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        sdir = self._scan_dir(sid)
        meta = self._load_slot_meta(sid)
        slots_dict: dict[str, Any] = meta.get("slots", {})
        targets = [int(slot_idx)] if slot_idx is not None else [p["slot"] for p in STUDIO_POSE_PROMPTS]
        for k in targets:
            slots_dict.pop(str(k), None)
            for cam in ("cam0", "cam1"):
                p = sdir / f"slot_{k}_{cam}.png"
                if p.is_file():
                    p.unlink()
                self._image_cache.pop(f"scan_{sid}_slot{k}_{cam}", None)
        self._save_slot_meta(sid, meta)
        return {"subject_id": sid, "remaining_slots": len(slots_dict)}

    def get_image_bytes(self, key: str) -> bytes | None:
        if key in self._image_cache:
            return self._image_cache[key]
        m = re.match(r"^scan_([A-Za-z0-9_-]{1,48})_slot([0-4])_(cam0|cam1)$", key)
        if m:
            sid, slot_s, cam = m.groups()
            png_path = self._scan_dir(sid) / f"slot_{slot_s}_{cam}.png"
            if png_path.is_file():
                img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
                if img is not None:
                    jpg = _encode_preview_jpeg(img, max_width=720, quality=82)
                    self._image_cache[key] = jpg
                    return jpg
        m_fi = re.match(r"^faceid_([A-Za-z0-9_-]{1,48})_(center|left|right|up|down)$", key)
        if m_fi:
            sid, sec = m_fi.groups()
            png_path = self._faceid_dir(sid) / f"{sec}.png"
            if png_path.is_file():
                img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
                if img is not None:
                    jpg = _encode_preview_jpeg(img, max_width=480, quality=82)
                    self._image_cache[key] = jpg
                    return jpg
        return None

    def _load_saved_scan_pairs(self, subject_id: str) -> list[StereoFramePair]:
        sid = _sanitize_subject_id(subject_id)
        sdir = self._scan_dir(sid)
        meta = self._load_slot_meta(sid).get("slots", {})
        pairs: list[StereoFramePair] = []
        for idx_k in sorted(int(k) for k in meta):
            info = meta[str(idx_k)]
            img0 = cv2.imread(str(sdir / f"slot_{idx_k}_cam0.png"), cv2.IMREAD_COLOR)
            img1 = cv2.imread(str(sdir / f"slot_{idx_k}_cam1.png"), cv2.IMREAD_COLOR)
            if img0 is None or img1 is None:
                continue
            f0 = CameraFrame(
                sensor_id=str(info.get("cam0_sensor_id", CAM0_DEFAULTS["sensor_id"])),
                image_bgr=img0,
                timestamp_ms=float(info.get("cam0_timestamp_ms", idx_k * 100.0)),
                frame_index=int(info.get("cam0_frame_index", idx_k)),
                raw_metadata={},
            )
            f1 = CameraFrame(
                sensor_id=str(info.get("cam1_sensor_id", CAM1_DEFAULTS["sensor_id"])),
                image_bgr=img1,
                timestamp_ms=float(info.get("cam1_timestamp_ms", idx_k * 100.0)),
                frame_index=int(info.get("cam1_frame_index", idx_k)),
                raw_metadata={},
            )
            pairs.append(
                StereoFramePair(
                    pair_id=len(pairs),
                    cam0=f0,
                    cam1=f1,
                    sync_delta_ms=float(info.get("sync_delta_ms", 0.0)),
                    source_mode=str(info.get("source_mode", "ssh_vicap_raw")),
                )
            )
        return pairs

    def start_reconstruct(self, subject_id: str, mode: str = "head_neck") -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        if not self.calib_path.is_file():
            raise ValueError("尚未完成双目标定，请先在「实时双目 & 标定」页完成标定")
        pairs = self._load_saved_scan_pairs(sid)
        if not pairs:
            raise ValueError("请先至少拍摄正面（或任意 1 组）双目图像再开始重建")

        with self._state_lock:
            if self._job.get("status") == "running":
                raise RuntimeError("当前已有 3D 重建任务在运行，请稍候")
            self._job = {
                "status": "running",
                "subject_id": sid,
                "mode": mode,
                "message": f"正在处理 {len(pairs)} 组双目视角，进行三维对齐与真人贴图烘焙...",
            }

        def _worker() -> None:
            try:
                calib = load_calibration(self.calib_path)
                out_dir = self.outputs_dir / sid
                out_dir.mkdir(parents=True, exist_ok=True)
                det = self._get_detector()

                if mode == "face_only":
                    best = None
                    for p in pairs:
                        calib.validate_pair(p)
                        views = det.detect_pair(p)
                        tri = triangulate_landmarks(*views, calib)
                        n_valid = int(tri.valid_mask.sum())
                        if n_valid < 12:
                            continue
                        qual = (n_valid, -float(np.median(tri.reproj_err_px[tri.valid_mask])))
                        if best is None or qual > best[0]:
                            best = qual, p, views, tri
                    if best is None:
                        raise ValueError("未能在所拍照片中双目同时检测到足够人脸关键点，请正对双目摄像头重新拍摄正面姿态")
                    _, best_pair, views, tri = best
                    rect = compute_virtual_rectification(calib, (960, 540))
                    model = fit_head_model(tri, stereo_pair=best_pair, rectification=rect, calibration=calib)
                    mask = model.triangulated_mask
                    obs = [v.points_px[mask] for v in views]
                    reproj = project_cam0_points(model.vertices_cam_mm[mask], calib)
                    errs = [float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) for a, b in zip(reproj, obs)]
                    export_head_model(
                        model,
                        out_dir,
                        subject_id=sid,
                        source_mode=best_pair.source_mode,
                        calibration=calib,
                        verification={"reproj_rmse_cam0_px": errs[0], "reproj_rmse_cam1_px": errs[1]},
                        observations=views,
                        pair=best_pair,
                    )
                    summary = {"mode": "face_only", "fit_rmse_mm": round(float(model.fit_rmse_mm), 3)}
                else:
                    basis = load_head_basis()
                    observations = extract_multiview_observations(
                        pairs, calib, landmark_detector=det
                    )
                    fit = fit_multiview_head_neck(
                        observations, basis, subject_id=sid, calibration=calib
                    )
                    anchor_views = observations[fit.anchor_view_index].views_2d
                    export_multiview_head_bundle(
                        fit,
                        out_dir,
                        subject_id=sid,
                        source_mode=pairs[0].source_mode,
                        calibration=calib,
                        observations=anchor_views,
                        pairs=pairs,
                    )
                    summary = {
                        "mode": "head_neck",
                        "views_used": fit.num_views_used,
                        "surface_fit_rmse_mm": round(float(fit.surface_fit_rmse_mm), 3),
                        "anchor_fit_rmse_mm": round(float(fit.anchor_fit_rmse_mm), 3),
                    }

                self.active_model_id = sid
                with self._state_lock:
                    self._job = {
                        "status": "done",
                        "subject_id": sid,
                        "mode": mode,
                        "viewer_url": f"/viewer/{sid}",
                        "summary": summary,
                        "message": f"3D 重建完成！（{sid}）正在加载真人贴图 3D 网页视图...",
                    }
            except Exception as exc:
                with self._state_lock:
                    self._job = {
                        "status": "error",
                        "subject_id": sid,
                        "mode": mode,
                        "message": f"重建失败: {exc}",
                        "detail": traceback.format_exc(limit=4),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "subject_id": sid, "mode": mode}

    # ------------------------------------------------------------------
    # Tracking + board deployment
    # ------------------------------------------------------------------
    def resolve_model_dir(self, model_id: str) -> Path | None:
        if not _SAFE_ID_RE.match(model_id or ""):
            return None
        target_dir = self.demo_dir if model_id == "demo" else (self.outputs_dir / model_id)
        return target_dir if target_dir.is_dir() else None

    def track_preview_frame(
        self,
        model_id: str,
        *,
        target: str = "neck_front",
        backend: str = "auto",
        synthetic_view: int | None = None,
    ) -> dict[str, Any]:
        if target not in EDGE_ANCHOR_NAMES:
            raise ValueError(f"Unknown aim target: {target}")
        if backend not in ("auto", "python", "edge-host"):
            raise ValueError(f"Unsupported backend for Studio: {backend}")
        model_dir = self.resolve_model_dir(model_id)
        profile = None
        if model_dir is not None:
            try:
                profile = load_profile_any(model_dir)
            except (FileNotFoundError, ValueError):
                profile = None

        if synthetic_view is not None:
            view = int(synthetic_view)
            if not (0 <= view <= 4):
                raise ValueError("synthetic_view must be in 0..4")
            run = run_synthetic_tracking(
                profile=profile, backend=backend, target=target, views=[view], render=True
            )
            res = run["results"][0]
            f0, f1 = run["frames"][view]
            source = "synthetic"
        else:
            if profile is None:
                raise ValueError("所选模型没有可用的 head_neck_profile，请先完成「完整头部+颈部」建模")
            if not self.calib_path.is_file():
                raise ValueError("尚未完成双目标定，请先在「实时双目 & 标定」页完成标定")
            calib = load_calibration_any(self.calib_path)
            pair, _ = self._capture_one_pair()
            res = track_stereo_pair(
                pair, calib, profile, target=target, backend=backend, landmark_detector=self._get_detector()
            )
            frames = []
            for cam_index, frame in enumerate((pair.cam0, pair.cam1)):
                frames.append(
                    render_tracking_overlay(
                        frame.image_bgr,
                        eye_keepout_cam_mm=np.asarray(res["eye_keepout_cam_mm"]),
                        anchors_cam_mm={k: np.asarray(v) for k, v in res["anchors_cam_mm"].items()},
                        aim=res["aim"],
                        calib=calib,
                        cam_index=cam_index,
                        yaw_deg=res["yaw_deg"],
                        pitch_deg=res["pitch_deg"],
                        roll_deg=res["roll_deg"],
                        regime=res["regime"],
                        latency_ms=res["latency_ms"],
                    )
                )
            f0, f1 = frames
            source = "live"
        self._image_cache["track_cam0"] = _encode_preview_jpeg(f0)
        self._image_cache["track_cam1"] = _encode_preview_jpeg(f1)
        out = {
            "source": source,
            "model_id": model_id,
            "target": target,
            "backend": res["backend"],
            "regime": res["regime"],
            "yaw_deg": round(float(res["yaw_deg"]), 2),
            "pitch_deg": round(float(res["pitch_deg"]), 2),
            "roll_deg": round(float(res["roll_deg"]), 2),
            "aim": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["aim"].items()
                    if k not in ("target_cam_mm", "world_mm")},
            "world_mm": [round(float(v), 2) for v in res["aim"]["world_mm"]],
            "triangulated_mp468": res["triangulated_mp468"],
            "triangulated_anchors": res["triangulated_anchors"],
            "latency_ms": round(float(res["latency_ms"]), 3),
            "cam0_url": "/api/image/track_cam0",
            "cam1_url": "/api/image/track_cam1",
        }
        if "truth" in res:
            out["truth"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["truth"].items()}
            out["view_label"] = res.get("view_label")
        return out

    def deploy_model(
        self,
        model_id: str,
        *,
        stage_only: bool = True,
        ssh_host: str | None = None,
        remote_dir: str = "/userdata/dualvision",
        include_basis: bool = False,
    ) -> dict[str, Any]:
        model_dir = self.resolve_model_dir(model_id)
        if model_dir is None:
            raise ValueError(f"未找到模型: {model_id}")
        stage_dir = model_dir / "edge_bundle"
        with TemporaryDirectory(prefix="dualvision_deploy_") as tmp:
            if self.calib_path.is_file():
                calib_src: Path = self.calib_path
            elif model_id == "demo":
                from .head_synthetic import make_scheme_a_calibration

                calib_src = Path(tmp) / "demo_calibration.json"
                save_calibration(make_scheme_a_calibration(), calib_src)
            else:
                raise ValueError("尚未完成双目标定，无法打包部署（需要 stereo 标定文件）")
            manifest = stage_edge_bundle(
                calib_path=calib_src,
                profile_path=model_dir,
                output_dir=stage_dir,
                include_basis=include_basis,
            )
        result: dict[str, Any] = {
            "staged": {
                "stage_dir": str(stage_dir),
                "subject_id": manifest["subject_id"],
                "files": [{"path": f["path"], "size_bytes": f["size_bytes"]} for f in manifest["files"]],
            }
        }
        if not stage_only:
            host = ssh_host
            if not host and self.transport_label.startswith("ssh:"):
                host = self.transport_label.split(":", 1)[1]
            if not host:
                raise ValueError("需要 SSH 主机地址才能部署到 RV1126B")
            result["deployed"] = deploy_edge_bundle_ssh(stage_dir, ssh_host=host, remote_dir=remote_dir)
        return result

    # ------------------------------------------------------------------
    # Face ID-style 5-sector head-turn auto-enrollment (webcam + RV1126B)
    # ------------------------------------------------------------------
    def _faceid_dir(self, subject_id: str) -> Path:
        sid = _sanitize_subject_id(subject_id)
        return self.scans_dir / f"{sid}_faceid"

    def _load_faceid_meta(self, subject_id: str) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        mpath = self._faceid_dir(sid) / "faceid_meta.json"
        if mpath.is_file():
            return json.loads(mpath.read_text(encoding="utf-8"))
        return {"subject_id": sid, "sectors": {}}

    def _save_faceid_meta(self, subject_id: str, data: dict[str, Any]) -> None:
        sdir = self._faceid_dir(subject_id)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "faceid_meta.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    def faceid_status(self, subject_id: str | None = None) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        sdir = self._faceid_dir(sid)
        meta = self._load_faceid_meta(sid).get("sectors", {})
        sectors_out: list[dict[str, Any]] = []
        captured_ids: list[str] = []
        remaining_prompts: list[str] = []
        for spec in FACEID_SECTORS:
            sec_id = spec["id"]
            info = meta.get(sec_id)
            png_ok = (sdir / f"{sec_id}.png").is_file()
            done = bool(info and png_ok)
            if done:
                captured_ids.append(sec_id)
            else:
                remaining_prompts.append(f"【{spec['title']}】{spec['instruction']}")
            sectors_out.append(
                {
                    **spec,
                    "captured": done,
                    "turn_deg": info.get("turn_deg") if info else None,
                    "tilt_deg": info.get("tilt_deg") if info else None,
                    "source": info.get("source") if info else None,
                    "thumb_url": f"/api/image/faceid_{sid}_{sec_id}" if done else None,
                }
            )
        complete = len(captured_ids) == len(FACEID_SECTORS)
        next_prompt = (
            "5 个方向已全部点亮！可以立即生成你的 3D 人头模型"
            if complete
            else f"下一步请：{remaining_prompts[0]}"
        )
        return {
            "subject_id": sid,
            "sectors": sectors_out,
            "captured_sectors": captured_ids,
            "captured_count": len(captured_ids),
            "total_sectors": len(FACEID_SECTORS),
            "complete": complete,
            "next_prompt": next_prompt,
        }

    def _record_faceid_sector(
        self,
        sid: str,
        sector: str,
        img0: np.ndarray,
        pose: dict[str, Any],
        *,
        source: str,
        img1: np.ndarray | None = None,
        sync_delta_ms: float = 0.0,
    ) -> None:
        sdir = self._faceid_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(sdir / f"{sector}.png"), img0):
            raise RuntimeError(f"Failed writing Face ID frame {sector}.png")
        if img1 is not None:
            cv2.imwrite(str(sdir / f"{sector}_cam1.png"), img1)
        key = f"faceid_{sid}_{sector}"
        self._image_cache[key] = _encode_preview_jpeg(img0, max_width=480, quality=82)
        meta = self._load_faceid_meta(sid)
        meta.setdefault("sectors", {})[sector] = {
            "sector": sector,
            "source": source,
            "has_cam1": img1 is not None,
            "sync_delta_ms": float(sync_delta_ms),
            "turn_deg": round(float(pose["turn_deg"]), 2),
            "tilt_deg": round(float(pose["tilt_deg"]), 2),
            "roll_deg": round(float(pose["roll_deg"]), 2),
            "reproj_px": round(float(pose["reproj_px"]), 3),
            "captured_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._save_faceid_meta(sid, meta)

    def faceid_probe_webcam(
        self,
        subject_id: str,
        image_b64: str,
        *,
        auto_capture: bool = True,
        force_sector: str | None = None,
    ) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        if not image_b64:
            raise ValueError("Missing image_b64 payload")
        raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("Could not decode webcam image")

        h, w = img.shape[:2]
        view = self._get_detector().detect_view(img)
        pose = estimate_monocular_head_pose(view, w, h)
        valid_ids = {s["id"] for s in FACEID_SECTORS}
        if force_sector is not None and force_sector not in valid_ids:
            raise ValueError(f"Unknown sector: {force_sector}")

        if not pose.get("detected"):
            st = self.faceid_status(sid)
            return {
                "detected": False,
                "auto_captured": False,
                "captured_sector": None,
                "hint": "请将面部置于圆框中央并保持光线充足",
                **st,
            }

        sector = force_sector or pose.get("sector")
        st_before = self.faceid_status(sid)
        already = set(st_before["captured_sectors"])
        captured_now: str | None = None
        if sector in valid_ids and (force_sector is not None or (auto_capture and sector not in already)):
            self._record_faceid_sector(sid, sector, img, pose, source="webcam")
            captured_now = sector

        st_after = self.faceid_status(sid)
        return {
            "detected": True,
            "turn_deg": round(float(pose["turn_deg"]), 2),
            "tilt_deg": round(float(pose["tilt_deg"]), 2),
            "roll_deg": round(float(pose["roll_deg"]), 2),
            "reproj_px": round(float(pose["reproj_px"]), 2),
            "sector": sector,
            "center_norm": [round(float(pose["center_norm"][0]), 3), round(float(pose["center_norm"][1]), 3)],
            "face_span_frac": round(float(pose["face_span_frac"]), 3),
            "auto_captured": captured_now is not None,
            "captured_sector": captured_now,
            **st_after,
        }

    def faceid_capture_rv1126b(
        self,
        subject_id: str,
        *,
        force_sector: str | None = None,
    ) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        valid_ids = {s["id"] for s in FACEID_SECTORS}
        if force_sector is not None and force_sector not in valid_ids:
            raise ValueError(f"Unknown sector: {force_sector}")
        pair, _ = self._capture_one_pair()
        img0 = pair.cam0.image_bgr
        h, w = img0.shape[:2]
        K0 = None
        dist0 = None
        if self.calib_path.is_file():
            try:
                cal = load_calibration_any(self.calib_path)
                K0, dist0 = cal.cam0.K, cal.cam0.dist_coeffs
            except Exception:
                K0 = None
        lm0 = self._get_detector().detect_view(img0)
        pose = estimate_monocular_head_pose(lm0, w, h, K=K0, dist_coeffs=dist0)
        vis0 = _draw_overlays(img0, face_points_px=lm0.points_px, face_detected=lm0.detected)
        self._image_cache["faceid_rv_live"] = _encode_preview_jpeg(vis0, max_width=800, quality=84)

        if not pose.get("detected"):
            st = self.faceid_status(sid)
            return {
                "detected": False,
                "auto_captured": False,
                "captured_sector": None,
                "live_url": "/api/image/faceid_rv_live",
                "hint": "RV1126B 画面未检出清晰正/侧脸，请面向设备镜头调整位置后重试",
                **st,
            }

        sector = force_sector or pose.get("sector")
        captured_now: str | None = None
        if sector in valid_ids:
            self._record_faceid_sector(
                sid,
                sector,
                img0,
                pose,
                source="rv1126b",
                img1=pair.cam1.image_bgr,
                sync_delta_ms=float(pair.sync_delta_ms),
            )
            captured_now = sector
        st_after = self.faceid_status(sid)
        return {
            "detected": True,
            "turn_deg": round(float(pose["turn_deg"]), 2),
            "tilt_deg": round(float(pose["tilt_deg"]), 2),
            "roll_deg": round(float(pose["roll_deg"]), 2),
            "sector": sector,
            "auto_captured": captured_now is not None,
            "captured_sector": captured_now,
            "live_url": "/api/image/faceid_rv_live",
            **st_after,
        }

    def faceid_reset(self, subject_id: str) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        sdir = self._faceid_dir(sid)
        if sdir.is_dir():
            for child in sdir.iterdir():
                if child.is_file():
                    child.unlink()
        for spec in FACEID_SECTORS:
            self._image_cache.pop(f"faceid_{sid}_{spec['id']}", None)
        return self.faceid_status(sid)

    def start_faceid_reconstruct(self, subject_id: str) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        sdir = self._faceid_dir(sid)
        meta = self._load_faceid_meta(sid).get("sectors", {})
        ordered_ids = [sp["id"] for sp in FACEID_SECTORS if (sdir / f"{sp['id']}.png").is_file()]
        if not ordered_ids:
            raise ValueError("尚未采集任何 Face ID 头部角度，请先开启摄像头转动头部采集")

        with self._state_lock:
            if self._job.get("status") == "running":
                raise RuntimeError("当前已有 3D 重建任务在运行，请稍候")
            self._job = {
                "status": "running",
                "subject_id": sid,
                "mode": "faceid_head_neck",
                "message": f"正在融合 {len(ordered_ids)} 个摇头角度，拟合 11,248 顶点全头模型并烘焙真人贴图...",
            }

        def _worker() -> None:
            try:
                out_dir = self.outputs_dir / sid
                out_dir.mkdir(parents=True, exist_ok=True)
                det = self._get_detector()
                basis = load_head_basis()

                all_stereo = self.calib_path.is_file() and all(
                    (sdir / f"{sec}_cam1.png").is_file() and meta.get(sec, {}).get("source") == "rv1126b"
                    for sec in ordered_ids
                )
                if all_stereo:
                    calib = load_calibration_any(self.calib_path)
                    pairs: list[StereoFramePair] = []
                    for idx, sec in enumerate(ordered_ids):
                        im0 = cv2.imread(str(sdir / f"{sec}.png"), cv2.IMREAD_COLOR)
                        im1 = cv2.imread(str(sdir / f"{sec}_cam1.png"), cv2.IMREAD_COLOR)
                        if im0 is None or im1 is None:
                            continue
                        pairs.append(
                            StereoFramePair(
                                pair_id=idx,
                                cam0=CameraFrame(CAM0_DEFAULTS["sensor_id"], im0, idx * 200.0, idx, {}),
                                cam1=CameraFrame(CAM1_DEFAULTS["sensor_id"], im1, idx * 200.0, idx, {}),
                                sync_delta_ms=float(meta.get(sec, {}).get("sync_delta_ms", 0.0)),
                                source_mode="rv1126b_faceid_stereo",
                            )
                        )
                    observations = extract_multiview_observations(pairs, calib, landmark_detector=det)
                    fit = fit_multiview_head_neck(observations, basis, subject_id=sid, calibration=calib)
                    anchor_views = observations[fit.anchor_view_index].views_2d
                    export_multiview_head_bundle(
                        fit,
                        out_dir,
                        subject_id=sid,
                        source_mode="rv1126b_faceid_stereo",
                        calibration=calib,
                        observations=anchor_views,
                        pairs=pairs,
                    )
                    pipeline_used = "rv1126b_calibrated_stereo"
                else:
                    frames = [
                        im
                        for sec in ordered_ids
                        if (im := cv2.imread(str(sdir / f"{sec}.png"), cv2.IMREAD_COLOR)) is not None
                    ]
                    src_tag = (
                        "rv1126b_faceid_mono"
                        if any(meta.get(sec, {}).get("source") == "rv1126b" for sec in ordered_ids)
                        else "webcam_faceid"
                    )
                    fit, calib_w, pairs_w, anchor_views_w = fit_monocular_faceid_head_neck(
                        frames,
                        basis,
                        subject_id=sid,
                        landmark_detector=det,
                        source_mode=src_tag,
                    )
                    export_multiview_head_bundle(
                        fit,
                        out_dir,
                        subject_id=sid,
                        source_mode=src_tag,
                        calibration=calib_w,
                        observations=anchor_views_w,
                        pairs=pairs_w,
                    )
                    pipeline_used = src_tag

                self.active_model_id = sid
                with self._state_lock:
                    self._job = {
                        "status": "done",
                        "subject_id": sid,
                        "mode": "faceid_head_neck",
                        "viewer_url": f"/viewer/{sid}",
                        "summary": {
                            "pipeline": pipeline_used,
                            "views_used": fit.num_views_used,
                            "reproj_or_surface_rmse": round(float(fit.surface_fit_rmse_mm), 3),
                        },
                        "message": f"Face ID 3D 人头建模完成！（{sid}）正在打开 3D 交互视图...",
                    }
            except Exception as exc:
                with self._state_lock:
                    self._job = {
                        "status": "error",
                        "subject_id": sid,
                        "mode": "faceid_head_neck",
                        "message": f"Face ID 3D 重建失败: {exc}",
                        "detail": traceback.format_exc(limit=4),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "subject_id": sid, "sectors_used": ordered_ids}

    # ------------------------------------------------------------------
    # Wave 3: Personal 3D Face Profile ("一键记住我的脸")
    # ------------------------------------------------------------------
    def _profile_viewer_url(self, subject_id: str | None) -> str | None:
        if not subject_id or not _SAFE_ID_RE.match(subject_id):
            return None
        out_dir = self.outputs_dir / subject_id
        if out_dir.is_dir() and any(
            (out_dir / f).is_file()
            for f in (VIEWER_HTML_NAME, "head_neck_profile.npz", "head_mesh.ply")
        ):
            return f"/viewer/{subject_id}"
        return None

    def _current_faceid_state(self) -> dict[str, Any]:
        with self._live_cond:
            auto = bool(self._faceid_auto_recognize)
            raw = self._nir25_state.get("faceid") if isinstance(self._nir25_state, dict) else None
        if isinstance(raw, dict):
            return {"enabled": auto, **raw}
        return {
            "enabled": auto,
            "status": "idle" if auto else "paused",
            "matched_subject_id": None,
            "confidence": None,
        }

    def _save_faceid_exemplars(
        self,
        subject_id: str,
        frames_bgr: list[np.ndarray],
        observations: list[StereoSkullObservation] | None = None,
    ) -> bool:
        if _face_identity_mod is None or not frames_bgr:
            return False
        root = self.profiles_dir.parent
        enroll_fn = getattr(_face_identity_mod, "enroll_face_identity", None)
        sample_cls = getattr(_face_identity_mod, "FaceIdentitySample", None)
        if callable(enroll_fn) and sample_cls is not None and observations:
            samples = []
            calib, _ = self._load_measured_calibration()
            native_w = float(calib.cam0.resolution[0]) if calib is not None else 2880.0
            native_h = float(calib.cam0.resolution[1]) if calib is not None else 1616.0
            for obs, img in zip(observations, frames_bgr):
                if img is None or getattr(img, "size", 0) == 0:
                    continue
                ih, iw = img.shape[:2]
                pts15 = np.asarray(obs.obs0_px[:15], dtype=np.float64).copy()
                pts15[:, 0] *= iw / max(native_w, 1.0)
                pts15[:, 1] *= ih / max(native_h, 1.0)
                vmask15 = np.asarray(obs.valid_mask[:15], dtype=bool)
                xyz15 = np.asarray(obs.xyz_3d[:15], dtype=np.float64) if obs.xyz_3d is not None else None
                samples.append(sample_cls(
                    image_bgr=img,
                    points_15_px=pts15,
                    valid_mask=vmask15,
                    yaw_deg=float(obs.yaw_deg or 0.0),
                    xyz_3d=xyz15,
                ))
            if samples:
                try:
                    enroll_fn(subject_id, samples, root)
                    if self._nir25_tracker is not None and hasattr(self._nir25_tracker, "reload_faceid_gallery"):
                        self._nir25_tracker.reload_faceid_gallery()
                    return True
                except Exception:
                    return False
        return False

    def _select_active_profile_disk(self, subject_id: str | None) -> dict[str, Any] | None:
        root = self.profiles_dir.parent
        if subject_id is None:
            clear_active_personal_skull(root)
            return None
        if select_active_personal_skull is not None:
            return select_active_personal_skull(root, subject_id)
        sid = _validate_subject_id(subject_id)
        tpl_path = self.profiles_dir / sid / "skull_template.json"
        if not tpl_path.is_file():
            raise ValueError(f"Profile not found: {sid}")
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        active_path = self.profiles_dir / "active.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.profiles_dir, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                json.dump({"subject_id": sid}, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                tmp.replace(active_path)
            finally:
                tmp.unlink(missing_ok=True)
        return load_active_personal_skull(root)

    @staticmethod
    def _empty_enroll_bins() -> dict[str, dict[str, Any]]:
        return {
            b: {"count": 0, "target": _ENROLL_BIN_TARGETS[b], "filled": False}
            for b in _ENROLL_BIN_ORDER
        }

    def _format_enroll_status(
        self, sess: dict[str, Any] | None, *, now_s: float | None = None
    ) -> dict[str, Any]:
        if sess is None:
            return {
                "active": False,
                "session_id": None,
                "subject_id": None,
                "status": "idle",
                "elapsed_s": 0.0,
                "timeout_s": 30.0,
                "live_pose": {"yaw_deg": None, "pitch_deg": None},
                "current_bin": None,
                "next_hint": None,
                "bins": self._empty_enroll_bins(),
                "bins_filled": 0,
                "can_finish_early": False,
                "auto_ready": False,
                "error": None,
            }
        now = time.monotonic() if now_s is None else float(now_s)
        elapsed_s = round(max(0.0, now - float(sess["started_at"])), 2)
        bins_pub: dict[str, dict[str, Any]] = {}
        bins_filled = 0
        for b in _ENROLL_BIN_ORDER:
            bd = sess["bins"][b]
            filled = bool(bd["filled"])
            if filled:
                bins_filled += 1
            bins_pub[b] = {
                "count": int(bd["count"]),
                "target": int(bd["target"]),
                "filled": filled,
            }
        can_finish_early = all(bins_pub[b]["filled"] for b in _ENROLL_CORE_BINS)
        auto_ready = bins_filled == len(_ENROLL_BIN_ORDER)
        if auto_ready:
            next_hint = "5 个视角已全部采集完成，正在自动生成 3D 个人档案…"
        else:
            next_bin = next((b for b in _ENROLL_BIN_ORDER if not bins_pub[b]["filled"]), "front")
            next_hint = _ENROLL_BIN_HINTS[next_bin]
            if can_finish_early:
                next_hint = f"{next_hint}（或点击下方按钮提前生成）"
        status = str(sess.get("status", "collecting"))
        active = status in ("collecting", "ready")
        return {
            "active": active,
            "session_id": sess["session_id"],
            "subject_id": sess["subject_id"],
            "status": status,
            "elapsed_s": elapsed_s,
            "timeout_s": float(sess["timeout_s"]),
            "live_pose": {
                "yaw_deg": sess["live_pose"].get("yaw_deg"),
                "pitch_deg": sess["live_pose"].get("pitch_deg"),
            },
            "current_bin": sess.get("current_bin"),
            "next_hint": next_hint,
            "bins": bins_pub,
            "bins_filled": bins_filled,
            "can_finish_early": can_finish_early,
            "auto_ready": auto_ready,
            "error": sess.get("error"),
        }

    def start_multiview_enrollment(
        self,
        subject_id: str | None = "me_01",
        *,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        sid = _validate_subject_id(subject_id, default="me_01")
        timeout_val = float(timeout_s)
        if not math.isfinite(timeout_val) or timeout_val < 5.0 or timeout_val > 180.0:
            raise ValueError("timeout_s must be between 5 and 180 seconds")
        now = time.monotonic()
        sess = {
            "session_id": f"mv_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
            "subject_id": sid,
            "status": "collecting",
            "started_at": now,
            "timeout_s": timeout_val,
            "bins": {
                b: {
                    "target": _ENROLL_BIN_TARGETS[b],
                    "count": 0,
                    "filled": False,
                    "observations": [],
                    "frames_bgr": [],
                    "last_ts": 0.0,
                }
                for b in _ENROLL_BIN_ORDER
            },
            "seen_seqs": set(),
            "last_sample_ts": 0.0,
            "pitch_zero": None,
            "live_pose": {"yaw_deg": None, "pitch_deg": None},
            "current_bin": None,
            "error": None,
        }
        with self._enroll_lock:
            self._enroll_session = sess
            pub = self._format_enroll_status(sess, now_s=now)
        return {"ok": True, **pub}

    def get_enroll_status(self, *, now_s: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_s is None else float(now_s)
        with self._enroll_lock:
            sess = self._enroll_session
            if sess is not None and sess.get("status") == "collecting":
                if (now - float(sess["started_at"])) > float(sess["timeout_s"]):
                    can_early = all(sess["bins"][b]["filled"] for b in _ENROLL_CORE_BINS)
                    if not can_early:
                        sess["status"] = "timeout"
                        sess["error"] = "多视角采集超时，请重新开始或保持面部在双目画面中央"
            return self._format_enroll_status(sess, now_s=now)

    def ingest_enrollment_observation(
        self,
        obs: StereoSkullObservation,
        *,
        cam0_bgr: np.ndarray | None = None,
        yaw_deg: float | None = None,
        pitch_deg: float | None = None,
        now_s: float | None = None,
    ) -> bool:
        now = time.monotonic() if now_s is None else float(now_s)
        with self._enroll_lock:
            sess = self._enroll_session
            if sess is None or sess.get("status") not in ("collecting", "ready"):
                return False
            if (now - float(sess["started_at"])) > float(sess["timeout_s"]):
                can_early = all(sess["bins"][b]["filled"] for b in _ENROLL_CORE_BINS)
                if not can_early:
                    sess["status"] = "timeout"
                    sess["error"] = "多视角采集超时，请重新开始"
                return False

            yaw_val = yaw_deg if yaw_deg is not None else getattr(obs, "yaw_deg", None)
            pitch_val = pitch_deg if pitch_deg is not None else getattr(obs, "pitch_deg", None)
            yaw_f = round(float(yaw_val), 1) if (yaw_val is not None and math.isfinite(float(yaw_val))) else None
            pitch_f = round(float(pitch_val), 1) if (pitch_val is not None and math.isfinite(float(pitch_val))) else None
            if yaw_f is not None and abs(yaw_f) <= 15.0 and pitch_f is not None and sess.get("pitch_zero") is None:
                sess["pitch_zero"] = float(np.clip(pitch_f, -35.0, 35.0))
            pitch_rel = (
                round(pitch_f - float(sess["pitch_zero"]), 1)
                if (pitch_f is not None and sess.get("pitch_zero") is not None)
                else pitch_f
            )
            sess["live_pose"] = {"yaw_deg": yaw_f, "pitch_deg": pitch_rel}

            bin_name = _classify_pose_bin(yaw_f, pitch_rel)
            if bin_name is None and yaw_f is not None and pitch_rel is not None and abs(yaw_f) <= 25.0:
                if pitch_rel >= 10.0:
                    bin_name = "up"
                elif pitch_rel <= -10.0:
                    bin_name = "down"
            sess["current_bin"] = bin_name
            if bin_name is None or bin_name not in sess["bins"]:
                return False
            if obs.seq in sess["seen_seqs"]:
                return False
            if sess["last_sample_ts"] > 0.0 and (now - float(sess["last_sample_ts"])) < _ENROLL_MIN_SAMPLE_INTERVAL_S:
                return False

            bd = sess["bins"][bin_name]
            if bd["count"] >= bd["target"]:
                return False

            bd["observations"].append(obs)
            bd["count"] = len(bd["observations"])
            bd["filled"] = bd["count"] >= bd["target"]
            bd["last_ts"] = now
            if cam0_bgr is not None and len(bd["frames_bgr"]) < 2:
                bd["frames_bgr"].append(cam0_bgr.copy())
            sess["seen_seqs"].add(obs.seq)
            sess["last_sample_ts"] = now
            if all(sess["bins"][b]["filled"] for b in _ENROLL_BIN_ORDER):
                sess["status"] = "ready"
            return True

    def _ingest_multiview_enrollment_tick(
        self,
        tracker: Any,
        state: dict[str, Any],
        cam0_bgr: np.ndarray | None,
        *,
        now_s: float | None = None,
    ) -> bool:
        with self._enroll_lock:
            sess = self._enroll_session
            if sess is None or sess.get("status") not in ("collecting", "ready"):
                return False
            hp = state.get("head_pose") if isinstance(state, dict) else None
            if isinstance(hp, dict):
                y_raw = hp.get("yaw_deg")
                p_raw = hp.get("pitch_deg")
                yaw_live = round(float(y_raw), 1) if isinstance(y_raw, (int, float)) and math.isfinite(y_raw) else None
                pitch_live = round(float(p_raw), 1) if isinstance(p_raw, (int, float)) and math.isfinite(p_raw) else None
                sess["live_pose"] = {"yaw_deg": yaw_live, "pitch_deg": pitch_live}
                sess["current_bin"] = _classify_pose_bin(yaw_live, pitch_live)
            else:
                yaw_live = None
                pitch_live = None
        if (
            not isinstance(state, dict)
            or not (state.get("cam0_face_ok") and state.get("cam1_face_ok"))
            or state.get("tracking_state") in ("OCCLUDED_SAFE_STOP", "TRANSIENT_HOLD")
        ):
            return False
        if tracker is None or not hasattr(tracker, "snapshot_skull_observation"):
            return False
        obs = tracker.snapshot_skull_observation()
        if obs is None:
            return False
        return self.ingest_enrollment_observation(
            obs,
            cam0_bgr=cam0_bgr,
            yaw_deg=yaw_live,
            pitch_deg=pitch_live,
            now_s=now_s,
        )

    def finish_multiview_enrollment(
        self,
        *,
        session_id: str | None = None,
        force_partial: bool = False,
    ) -> dict[str, Any]:
        with self._enroll_lock:
            sess = self._enroll_session
            if sess is None:
                raise ValueError("当前没有进行中的多视角录入会话")
            if session_id is not None and str(session_id) != str(sess["session_id"]):
                raise ValueError("session_id 与当前录入会话不匹配")
            sid = str(sess["subject_id"])
            all_obs: list[StereoSkullObservation] = []
            all_frames: list[np.ndarray] = []
            bins_by_name: dict[str, list[StereoSkullObservation]] = {}
            bins_filled = 0
            for b in _ENROLL_BIN_ORDER:
                bd = sess["bins"][b]
                if bd["filled"]:
                    bins_filled += 1
                bins_by_name[b] = list(bd["observations"])
                all_obs.extend(bd["observations"])
                all_frames.extend(bd["frames_bgr"])
            core_filled = all(sess["bins"][b]["filled"] for b in _ENROLL_CORE_BINS)

        if not core_filled:
            if not (force_partial and len(all_obs) >= 3):
                raise ValueError("请先完成「正面 / 左侧脸 / 右侧脸」3 个核心视角采集（或开启 force_partial 且不少于 3 帧）")

        calib, calib_sig_str = self._load_measured_calibration()
        if calib is None:
            raise ValueError("尚未完成双目标定，请先在第 2 步完成双目标定后再录入个人档案")

        if enroll_personal_skull_multiview_ba is not None:
            sig = inspect.signature(enroll_personal_skull_multiview_ba).parameters
            mv_kwargs: dict[str, Any] = {
                "subject_id": sid,
                "output_root": self.profiles_dir.parent,
                "calib_sig": calib_sig_str,
            }
            if "bins_by_name" in sig:
                mv_kwargs["bins_by_name"] = bins_by_name
            if "require_profile_bins" in sig:
                mv_kwargs["require_profile_bins"] = not force_partial
            if "max_fit_rmse_px" in sig:
                mv_kwargs["max_fit_rmse_px"] = 6.5
            res = enroll_personal_skull_multiview_ba(all_obs, calib, **mv_kwargs)
        else:
            res = enroll_personal_skull_stereo_ba(
                all_obs,
                calib,
                subject_id=sid,
                output_root=self.profiles_dir.parent,
                calib_sig=calib_sig_str,
            )

        yaws = [
            abs(float(getattr(o, "yaw_deg", 0.0)))
            for o in all_obs
            if getattr(o, "yaw_deg", None) is not None and math.isfinite(float(getattr(o, "yaw_deg", 0.0)))
        ]
        max_yaw_deg = res.get("max_yaw_deg")
        if max_yaw_deg is None:
            max_yaw_deg = round(max(yaws), 1) if yaws else 0.0
        else:
            max_yaw_deg = round(float(max_yaw_deg), 1)
        res_bins_filled = int(res.get("bins_filled", bins_filled))
        side_calibrated = bool(res.get("side_anchors_calibrated", core_filled))

        # Persist multiview summary metadata on skull_template.json if fallback path omitted them
        tpl_path = self.profiles_dir / sid / "skull_template.json"
        if tpl_path.is_file():
            try:
                tpl_data = json.loads(tpl_path.read_text(encoding="utf-8"))
                changed = False
                if "bins_filled" not in tpl_data:
                    tpl_data["bins_filled"] = res_bins_filled
                    changed = True
                if "max_yaw_deg" not in tpl_data:
                    tpl_data["max_yaw_deg"] = max_yaw_deg
                    changed = True
                if "side_anchors_calibrated" not in tpl_data:
                    tpl_data["side_anchors_calibrated"] = side_calibrated
                    changed = True
                if changed:
                    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=tpl_path.parent, delete=False) as stream:
                        tmp = Path(stream.name)
                        try:
                            json.dump(tpl_data, stream, ensure_ascii=False, allow_nan=False)
                            stream.flush()
                            tmp.replace(tpl_path)
                        finally:
                            tmp.unlink(missing_ok=True)
            except Exception:
                pass

        self._save_faceid_exemplars(sid, all_frames, all_obs)
        self._invalidate_nir25_template()

        with self._enroll_lock:
            self._enroll_session = None

        st_out = self.get_profile_status()
        fit_rmse_px = res.get("fit_rmse_px")
        rmse_str = f"{float(fit_rmse_px):.2f}" if isinstance(fit_rmse_px, (int, float)) else "—"
        summary_text = f"已建档：{sid} · 视角 {res_bins_filled}/5 · 重投影 {rmse_str} px · 侧脸可用 ±{max_yaw_deg:.0f}°"
        return {
            "ok": True,
            **st_out,
            "bins_filled": res_bins_filled,
            "fit_rmse_px": fit_rmse_px,
            "max_yaw_deg": max_yaw_deg,
            "summary_text": summary_text,
        }

    def cancel_multiview_enrollment(self) -> dict[str, Any]:
        with self._enroll_lock:
            prev_id = self._enroll_session["session_id"] if self._enroll_session is not None else None
            self._enroll_session = None
        return {
            "ok": True,
            "active": False,
            "status": "cancelled",
            "session_id": prev_id,
        }

    def set_faceid_auto(self, auto_recognize: bool) -> dict[str, Any]:
        if type(auto_recognize) is not bool:
            raise ValueError("auto_recognize must be a boolean")
        with self._live_cond:
            self._faceid_auto_recognize = auto_recognize
            tracker = self._nir25_tracker
        if tracker is not None and hasattr(tracker, "set_faceid_auto"):
            try:
                tracker.set_faceid_auto(auto_recognize)
            except Exception:
                pass
        return {
            "ok": True,
            "auto_recognize": auto_recognize,
            "faceid": self._current_faceid_state(),
        }

    def select_personal_profile(self, subject_id: str | None) -> dict[str, Any]:
        if subject_id is not None:
            subject_id = _validate_subject_id(subject_id)
        self._select_active_profile_disk(subject_id)
        self._invalidate_nir25_template()
        return {"ok": True, **self.get_profile_status()}

    def get_profile_status(self) -> dict[str, Any]:
        profiles: list[dict[str, Any]] = []
        if self.profiles_dir.is_dir():
            for child in sorted(self.profiles_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if not child.is_dir() or not _SAFE_ID_RE.match(child.name):
                    continue
                tpl_path = child / "skull_template.json"
                if not tpl_path.is_file():
                    continue
                try:
                    meta = json.loads(tpl_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
                created = meta.get("created_at") or meta.get("created_utc")
                p_bins = meta.get("bins_filled")
                if p_bins is None:
                    covered = meta.get("bins_covered")
                    p_bins = len(covered) if isinstance(covered, list) else 1
                p_max_yaw = meta.get("max_yaw_deg")
                if p_max_yaw is None and isinstance(meta.get("pose_span_deg"), (int, float)):
                    p_max_yaw = round(float(meta["pose_span_deg"]) / 2.0, 1)
                profiles.append(
                    {
                        "subject_id": child.name,
                        "method": meta.get("method") or "legacy_3d_median",
                        "frames_used": int(meta.get("frames_used", 0)),
                        "fit_rmse_px": meta.get("fit_rmse_px"),
                        "intra_spread_mm": meta.get("intra_spread_mm"),
                        "bins_filled": int(p_bins),
                        "max_yaw_deg": p_max_yaw,
                        "calib_sig": meta.get("calib_sig"),
                        "created_at": created,
                        "created_utc": created,
                        "viewer_url": self._profile_viewer_url(child.name),
                    }
                )

        active_tpl = self._active_profile_template_path()
        active_sid: str | None = None
        active_meta: dict[str, Any] = {}
        if active_tpl is not None and active_tpl.is_file():
            try:
                active_meta = json.loads(active_tpl.read_text(encoding="utf-8"))
            except Exception:
                active_meta = {}
            active_sid = str(active_meta.get("subject_id") or active_tpl.parent.name)

        enrolled = active_sid is not None
        current_calib_sig = self._current_calib_sig()
        method = (active_meta.get("method") or "legacy_3d_median") if enrolled else None
        fit_rmse_px = active_meta.get("fit_rmse_px") if enrolled else None
        profile_calib_sig = str(active_meta.get("calib_sig") or "") if enrolled else None
        needs_reenroll = False
        reenroll_reason: str | None = None
        if enrolled:
            if method not in _MODERN_ENROLL_METHODS:
                needs_reenroll = True
                reenroll_reason = "legacy_3d_profile"
            elif current_calib_sig and profile_calib_sig != current_calib_sig:
                needs_reenroll = True
                reenroll_reason = "calibration_changed"

        if enrolled:
            raw_bins = active_meta.get("bins_filled")
            if raw_bins is None:
                covered = active_meta.get("bins_covered")
                bins_filled = len(covered) if isinstance(covered, list) else 1
            else:
                bins_filled = int(raw_bins)
            max_yaw_deg = active_meta.get("max_yaw_deg")
            if max_yaw_deg is None and isinstance(active_meta.get("pose_span_deg"), (int, float)):
                max_yaw_deg = round(float(active_meta["pose_span_deg"]) / 2.0, 1)
            side_anchors_calibrated = bool(
                active_meta.get("side_anchors_calibrated", bins_filled >= 3)
            )
        else:
            bins_filled = 0
            max_yaw_deg = None
            side_anchors_calibrated = False

        created_active = (active_meta.get("created_at") or active_meta.get("created_utc")) if enrolled else None
        return {
            "enrolled": enrolled,
            "template_active": enrolled,
            "subject_id": active_sid,
            "method": method,
            "frames_used": int(active_meta.get("frames_used", 0)) if enrolled else 0,
            "fit_rmse_px": fit_rmse_px,
            "intra_spread_mm": active_meta.get("intra_spread_mm") if enrolled else None,
            "bins_filled": bins_filled,
            "max_yaw_deg": max_yaw_deg,
            "side_anchors_calibrated": side_anchors_calibrated,
            "auto_recognize": bool(self._faceid_auto_recognize),
            "faceid": self._current_faceid_state(),
            "enroll_session": self.get_enroll_status(),
            "calib_sig": profile_calib_sig,
            "current_calib_sig": current_calib_sig,
            "needs_reenroll": needs_reenroll,
            "reenroll_reason": reenroll_reason,
            "created_at": created_active,
            "viewer_url": self._profile_viewer_url(active_sid) if enrolled else None,
            "profiles": profiles,
        }

    def _collect_enrollment_observations(self, target_frames: int = 12) -> list[StereoSkullObservation]:
        collected: list[StereoSkullObservation] = []
        seen_seqs: set[int] = set()
        last_sample_t = 0.0
        deadline = time.monotonic() + 2.2
        while len(collected) < target_frames and time.monotonic() < deadline:
            tracker = self._nir25_tracker
            if tracker is not None and hasattr(tracker, "snapshot_skull_observation"):
                obs = tracker.snapshot_skull_observation()
                if obs is not None and obs.seq not in seen_seqs:
                    now = time.monotonic()
                    if not collected or (now - last_sample_t) >= 0.10:
                        seen_seqs.add(obs.seq)
                        collected.append(obs)
                        last_sample_t = now
            if len(collected) >= target_frames:
                break
            time.sleep(0.03)
        return collected

    def _load_measured_calibration(self):
        tracker = self._nir25_tracker
        if tracker is not None and getattr(tracker, "calibration_mode", "") == "measured":
            return tracker.calibration, str(tracker.calib_sig)
        if self.calib_bin_path.is_file():
            return load_calibration_bin(self.calib_bin_path), self._current_calib_sig()
        if self.calib_path.is_file():
            return load_calibration(self.calib_path), self._current_calib_sig()
        return None, ""

    def enroll_personal_profile(
        self,
        subject_id: str = "me_01",
        *,
        frames: int = 12,
    ) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        target_frames = max(1, min(30, int(frames)))
        observations = self._collect_enrollment_observations(target_frames)
        if not observations:
            raise ValueError("未采集到有效的双目 3D 头骨观测，请保持双摄开启、完成标定并正对镜头后重试")

        # Best-effort instant slot 0 snapshot from live stream without stopping MJPEG
        live_pair = self._snapshot_live_pair("live_enroll")
        if live_pair is not None:
            try:
                sdir = self._scan_dir(sid)
                sdir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(sdir / "slot_0_cam0.png"), live_pair.cam0.image_bgr)
                cv2.imwrite(str(sdir / "slot_0_cam1.png"), live_pair.cam1.image_bgr)
            except Exception:
                pass

        is_stereo_2d = all(
            isinstance(o, StereoSkullObservation)
            or (isinstance(o, dict) and "obs0_px" in o and "obs1_px" in o)
            for o in observations
        )
        calib, calib_sig_str = self._load_measured_calibration()

        if is_stereo_2d and calib is not None:
            res = enroll_personal_skull_stereo_ba(
                observations,
                calib,
                subject_id=sid,
                output_root=self.profiles_dir.parent,
                calib_sig=calib_sig_str,
            )
        else:
            frames_3d: list[np.ndarray] = []
            valid_masks: list[np.ndarray] = []
            for obs in observations:
                if isinstance(obs, StereoSkullObservation):
                    pts_arr = np.nan_to_num(obs.xyz_3d[:19], nan=0.0)
                    mask_arr = np.asarray(obs.triangulated_mask[:19], dtype=bool) & np.isfinite(obs.xyz_3d[:19]).all(axis=1)
                else:
                    pts_arr = np.full((19, 3), np.nan, dtype=np.float64)
                    pts = obs.get("points_mm") or []
                    for pi in range(min(19, len(pts))):
                        p = pts[pi]
                        if isinstance(p, dict):
                            xyz = p.get("xyz_cam0_mm")
                            if isinstance(xyz, (list, tuple)) and len(xyz) == 3 and all(
                                isinstance(v, (int, float)) and np.isfinite(v) for v in xyz
                            ):
                                pts_arr[pi] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                    mask_arr = np.isfinite(pts_arr).all(axis=1)
                    pts_arr = np.nan_to_num(pts_arr, nan=0.0)
                frames_3d.append(pts_arr)
                valid_masks.append(mask_arr)
            res = enroll_personal_skull(
                frames_3d,
                valid_masks,
                subject_id=sid,
                output_root=self.profiles_dir.parent,
                calib_sig=calib_sig_str,
            )

        self._invalidate_nir25_template()

        st_out = self.get_profile_status()
        return {
            "ok": True,
            **st_out,
            "subject_id": sid,
            "frames_used": int(res.get("frames_used", len(observations))),
            "intra_spread_mm": round(float(res.get("intra_spread_mm", 0.0)), 3),
            "fit_rmse_px": res.get("fit_rmse_px"),
            "method": res.get("method"),
            "template_active": True,
        }

    def clear_personal_profile(self) -> dict[str, Any]:
        clear_active_personal_skull(self.profiles_dir.parent)
        self._invalidate_nir25_template()
        return {"ok": True, **self.get_profile_status()}

    # ------------------------------------------------------------------
    # Full-Resolution Skin Detail Capture & Microscope Inspection
    # ------------------------------------------------------------------
    def _camera_names_path(self) -> Path:
        return self.captures_dir / "camera_names.json"

    @staticmethod
    def _parse_subdev_sensor_name(raw: str) -> str | None:
        text = str(raw or "").strip()
        if not text:
            return None
        first = text.split()[0]
        m = re.match(r"^m\d+_[fb]_([A-Za-z0-9_-]+)$", first)
        if m:
            return m.group(1).upper()
        if re.match(r"^[A-Za-z][A-Za-z0-9_-]{1,24}$", first):
            return first.upper()
        return None

    @staticmethod
    def _infer_sensor_name_from_size(cam_key: str, size: list[int] | tuple[int, int] | None) -> str:
        if size and len(size) == 2:
            wh = (int(size[0]), int(size[1]))
            if wh == (3840, 2160):
                return "GC8613"
            if wh == (2880, 1616):
                return "SC530AI"
            if wh == (1920, 1080):
                return "GC2093"
            return f"{wh[0]}×{wh[1]}"
        return "SC530AI" if cam_key == "cam0" else "GC2093"

    def _load_camera_names_disk(self) -> None:
        p = self._camera_names_path()
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                with self._camera_names_lock:
                    for key in ("cam0", "cam1"):
                        val = data.get(f"{key}_custom")
                        if isinstance(val, str) and val.strip():
                            self._cam_custom_names[key] = val.strip()[:48]
        except Exception:
            pass

    def _save_camera_names_disk(self) -> None:
        p = self._camera_names_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with self._camera_names_lock:
            payload = {
                "cam0_custom": self._cam_custom_names.get("cam0"),
                "cam1_custom": self._cam_custom_names.get("cam1"),
            }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _update_detected_camera_info(
        self,
        *,
        cam0_detected: str | None = None,
        cam1_detected: str | None = None,
        cam0_size: list[int] | None = None,
        cam1_size: list[int] | None = None,
    ) -> None:
        with self._camera_names_lock:
            if cam0_detected:
                self._cam_detected_names["cam0"] = str(cam0_detected).strip()[:48]
            if cam1_detected:
                self._cam_detected_names["cam1"] = str(cam1_detected).strip()[:48]
            if cam0_size and len(cam0_size) == 2:
                self._cam_native_sizes["cam0"] = [int(cam0_size[0]), int(cam0_size[1])]
            if cam1_size and len(cam1_size) == 2:
                self._cam_native_sizes["cam1"] = [int(cam1_size[0]), int(cam1_size[1])]

    def probe_board_camera_names(self) -> None:
        """Read-only subdev/format probe on RV1126B to learn active sensor model names."""
        try:
            with self.source_factory() as source:
                shell_fn = getattr(source, "_run_adb_shell", None)
                if not callable(shell_fn):
                    return
                cmd = (
                    "cat /sys/class/video4linux/v4l-subdev10/name 2>/dev/null || true; "
                    "printf '__SEP1__\\n'; "
                    "cat /sys/class/video4linux/v4l-subdev5/name 2>/dev/null || true; "
                    "printf '__SEP2__\\n'; "
                    "v4l2-ctl -d /dev/video1 --get-fmt-video 2>/dev/null | grep 'Width/Height' || true; "
                    "printf '__SEP3__\\n'; "
                    "v4l2-ctl -d /dev/video12 --get-fmt-video 2>/dev/null | grep 'Width/Height' || true"
                )
                res = shell_fn(cmd, timeout=4.0, check=False)
                out = getattr(res, "stdout", "") or ""
                if "__SEP1__" not in out or "__SEP2__" not in out or "__SEP3__" not in out:
                    return
                p0, rest = out.split("__SEP1__", 1)
                p1, rest = rest.split("__SEP2__", 1)
                f0, f1 = rest.split("__SEP3__", 1)
                d0 = self._parse_subdev_sensor_name(p0)
                d1 = self._parse_subdev_sensor_name(p1)
                m0 = re.search(r"(\d+)\s*/\s*(\d+)", f0)
                m1 = re.search(r"(\d+)\s*/\s*(\d+)", f1)
                s0 = [int(m0.group(1)), int(m0.group(2))] if m0 else None
                s1 = [int(m1.group(1)), int(m1.group(2))] if m1 else None
                self._update_detected_camera_info(
                    cam0_detected=d0, cam1_detected=d1, cam0_size=s0, cam1_size=s1
                )
        except Exception:
            pass

    def get_camera_names(self, *, probe: bool = False) -> dict[str, Any]:
        if probe and not self._cam_probed_once:
            self._cam_probed_once = True
            self.probe_board_camera_names()
        with self._camera_names_lock:
            s0 = list(self._cam_native_sizes["cam0"]) if self._cam_native_sizes["cam0"] else None
            s1 = list(self._cam_native_sizes["cam1"]) if self._cam_native_sizes["cam1"] else None
            d0 = self._cam_detected_names["cam0"] or self._infer_sensor_name_from_size("cam0", s0)
            d1 = self._cam_detected_names["cam1"] or self._infer_sensor_name_from_size("cam1", s1)
            c0 = self._cam_custom_names["cam0"]
            c1 = self._cam_custom_names["cam1"]
        return {
            "cam0_name": c0 or d0,
            "cam1_name": c1 or d1,
            "cam0_detected": d0,
            "cam1_detected": d1,
            "cam0_custom": c0,
            "cam1_custom": c1,
            "cam0_native_size": s0,
            "cam1_native_size": s1,
        }

    def set_camera_names(
        self,
        *,
        cam0_name: str | None = None,
        cam1_name: str | None = None,
    ) -> dict[str, Any]:
        with self._camera_names_lock:
            if cam0_name is not None:
                cleaned = str(cam0_name).strip()[:48]
                self._cam_custom_names["cam0"] = cleaned if cleaned else None
            if cam1_name is not None:
                cleaned = str(cam1_name).strip()[:48]
                self._cam_custom_names["cam1"] = cleaned if cleaned else None
        self._save_camera_names_disk()
        info = self.get_camera_names(probe=False)
        with self._live_cond:
            self._live_telemetry = {
                **self._live_telemetry,
                "cam0_sensor": info["cam0_name"],
                "cam1_sensor": info["cam1_name"],
            }
        return info

    def _skin_tests_root(self) -> Path:
        return self.captures_dir / "skin_tests"

    def _discover_latest_skin_capture(self) -> None:
        root = self._skin_tests_root()
        if not root.is_dir():
            return
        candidates: list[tuple[float, str, Path]] = []
        for child in root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if (child / "skin_report.json").is_file() or (child / "report.json").is_file():
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, child.name, child))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, cap_id, cap_dir in candidates:
            report_file = (
                (cap_dir / "skin_report.json")
                if (cap_dir / "skin_report.json").is_file()
                else (cap_dir / "report.json")
            )
            try:
                report = json.loads(report_file.read_text(encoding="utf-8"))
                if not isinstance(report, dict):
                    continue
                bracket_summary = None
                bs_file = cap_dir / "bracket_summary.json"
                if bs_file.is_file():
                    try:
                        bracket_summary = json.loads(bs_file.read_text(encoding="utf-8"))
                    except Exception:
                        bracket_summary = None
                with self._state_lock:
                    self._skin_latest_dir = cap_dir
                    self._skin_latest_report = report
                    self._skin_latest_capture_id = cap_id
                    self._skin_latest_bracket_summary = bracket_summary
                return
            except Exception:
                continue

    def get_skin_latest(self) -> dict[str, Any]:
        with self._state_lock:
            cap_dir = self._skin_latest_dir
            report = self._skin_latest_report
            cap_id = self._skin_latest_capture_id
            bracket_summary = self._skin_latest_bracket_summary
        if report is None or cap_dir is None or not cap_dir.is_dir():
            return {
                "available": False,
                "capture_id": None,
                "report": None,
                "images": {},
            }
        payload: dict[str, Any] = {
            "available": True,
            "capture_id": cap_id,
            "report": report,
            "images": _build_skin_images_map(report, cap_dir),
        }
        if bracket_summary is not None:
            payload["bracket_summary"] = bracket_summary
        return payload

    def get_skin_image_bytes(self, raw_filename: str) -> bytes | None:
        fname = _sanitize_skin_filename(raw_filename)
        if fname is None:
            return None
        with self._state_lock:
            latest_dir = self._skin_latest_dir
        if latest_dir is None or not latest_dir.is_dir():
            return None
        base = latest_dir.resolve()
        target = (latest_dir / fname).resolve()
        if target.parent != base or not target.is_file():
            return None
        return target.read_bytes()

    def _run_skin_analysis(
        self,
        pair: StereoFramePair,
        *,
        calib: Any,
        output_dir: Path,
        label: str,
        demosaic: str,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        if skin_detail is not None and callable(getattr(skin_detail, "analyze_skin_pair", None)):
            report = skin_detail.analyze_skin_pair(
                pair.cam0.image_bgr,
                pair.cam1.image_bgr,
                calib=calib,
                cam0_meta=pair.cam0.raw_metadata,
                cam1_meta=pair.cam1.raw_metadata,
                output_dir=output_dir,
                label=label,
                demosaic_method=demosaic,
            )
            if not isinstance(report, dict):
                raise RuntimeError("skin_detail.analyze_skin_pair returned non-dict report")
            return report
        return _fallback_analyze_skin_pair(
            pair.cam0.image_bgr,
            pair.cam1.image_bgr,
            calib=calib,
            cam0_meta=pair.cam0.raw_metadata,
            cam1_meta=pair.cam1.raw_metadata,
            output_dir=output_dir,
            label=label,
            demosaic_method=demosaic,
        )

    def capture_skin_detail(
        self,
        *,
        cam0_exposure: int | None = None,
        cam0_gain: int | None = None,
        cam1_exposure: int | None = None,
        cam1_gain: int | None = None,
        demosaic: str = "ea",
        bracket: bool = False,
        resume_live: bool = True,
    ) -> dict[str, Any]:
        demosaic_clean = str(demosaic or "ea").strip().lower()
        if demosaic_clean not in ("ea", "bilinear"):
            raise ValueError(f"Unsupported demosaic method: {demosaic!r} (expected 'ea' or 'bilinear')")

        c0_exp = _clamp_exposure_param("cam0_exposure", cam0_exposure)
        c0_gain = _clamp_exposure_param("cam0_gain", cam0_gain)
        c1_exp = _clamp_exposure_param("cam1_exposure", cam1_exposure)
        c1_gain = _clamp_exposure_param("cam1_gain", cam1_gain)

        with self._live_cond:
            was_live = bool(
                self._live_telemetry.get("running")
                or (self._live_thread is not None and self._live_thread.is_alive())
            )
        if was_live:
            self.stop_live_stream()

        calib = None
        if self.calib_path.is_file():
            try:
                calib = load_calibration(self.calib_path)
            except Exception:
                calib = None

        capture_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_dir = self._skin_tests_root() / capture_id
        out_dir.mkdir(parents=True, exist_ok=True)

        bracket_summary: dict[str, Any] | None = None
        report: dict[str, Any]

        try:
            with self.capture_lock:
                with self.source_factory() as source:
                    if not bracket:
                        _apply_source_exposure_overrides(
                            source,
                            cam0_exposure=c0_exp,
                            cam0_gain=c0_gain,
                            cam1_exposure=c1_exp,
                            cam1_gain=c1_gain,
                            demosaic=demosaic_clean,
                        )
                        pair = source.capture_pair(self.max_sync_ms)
                        report = self._run_skin_analysis(
                            pair,
                            calib=calib,
                            output_dir=out_dir,
                            label=capture_id,
                            demosaic=demosaic_clean,
                        )
                    else:
                        saved_exp = load_exposure_config(self.captures_dir / "exposure.json")
                        base_c0 = (
                            c0_exp
                            if c0_exp is not None
                            else (
                                getattr(source, "cam0_exposure", None)
                                if getattr(source, "cam0_exposure", None) is not None
                                else saved_exp.get("cam0_exposure", _SKIN_EXPOSURE_LIMITS["cam0_exposure"][2])
                            )
                        )
                        base_c1 = (
                            c1_exp
                            if c1_exp is not None
                            else (
                                getattr(source, "cam1_exposure", None)
                                if getattr(source, "cam1_exposure", None) is not None
                                else saved_exp.get("cam1_exposure", _SKIN_EXPOSURE_LIMITS["cam1_exposure"][2])
                            )
                        )
                        base_c0_val = int(base_c0 or _SKIN_EXPOSURE_LIMITS["cam0_exposure"][2])
                        base_c1_val = int(base_c1 or _SKIN_EXPOSURE_LIMITS["cam1_exposure"][2])

                        step_items: list[dict[str, Any]] = []
                        for idx, mult in enumerate(_SKIN_BRACKET_MULTIPLIERS):
                            step_c0 = _clamp_exposure_param("cam0_exposure", int(round(base_c0_val * mult)))
                            step_c1 = _clamp_exposure_param("cam1_exposure", int(round(base_c1_val * mult)))
                            _apply_source_exposure_overrides(
                                source,
                                cam0_exposure=step_c0,
                                cam0_gain=c0_gain,
                                cam1_exposure=step_c1,
                                cam1_gain=c1_gain,
                                demosaic=demosaic_clean,
                            )
                            pair = source.capture_pair(self.max_sync_ms)
                            step_label = f"{capture_id}_b{idx}_{mult:.1f}x"
                            step_dir = out_dir / f"bracket_{idx}_{mult:.1f}x"
                            step_report = self._run_skin_analysis(
                                pair,
                                calib=calib,
                                output_dir=step_dir,
                                label=step_label,
                                demosaic=demosaic_clean,
                            )
                            sharp, clip = _extract_report_sharpness_and_clip(step_report)
                            step_items.append(
                                {
                                    "index": idx,
                                    "multiplier": mult,
                                    "cam0_exposure": step_c0,
                                    "cam1_exposure": step_c1,
                                    "sharpness": round(sharp, 2),
                                    "clip_pct": round(clip, 3),
                                    "label": step_report.get("label", step_label),
                                    "dir": step_dir,
                                    "report": step_report,
                                }
                            )

                        best_idx, extra_cmp = _select_best_bracket_index(step_items)
                        winner = step_items[best_idx]
                        winner_dir: Path = winner["dir"]
                        report = winner["report"]

                        # Promote winning step PNG artifacts to top-level capture dir for /api/skin/image/<filename>
                        for png_file in winner_dir.rglob("*.png"):
                            if png_file.is_file():
                                shutil.copy2(png_file, out_dir / png_file.name)

                        bracket_summary = {
                            "multipliers": list(_SKIN_BRACKET_MULTIPLIERS),
                            "best_index": int(best_idx),
                            "best_multiplier": float(winner["multiplier"]),
                            "best_label": winner["label"],
                            "steps": [
                                {
                                    "index": it["index"],
                                    "multiplier": it["multiplier"],
                                    "cam0_exposure": it["cam0_exposure"],
                                    "cam1_exposure": it["cam1_exposure"],
                                    "sharpness": it["sharpness"],
                                    "clip_pct": it["clip_pct"],
                                    "label": it["label"],
                                    "selected": it["index"] == best_idx,
                                }
                                for it in step_items
                            ],
                        }
                        if extra_cmp is not None:
                            bracket_summary["analyzer_comparison"] = extra_cmp

            (out_dir / "skin_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if bracket_summary is not None:
                (out_dir / "bracket_summary.json").write_text(
                    json.dumps(bracket_summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )

            with self._state_lock:
                self._skin_latest_dir = out_dir
                self._skin_latest_report = report
                self._skin_latest_capture_id = capture_id
                self._skin_latest_bracket_summary = bracket_summary
        finally:
            if was_live and resume_live:
                try:
                    self.start_live_stream()
                except Exception:
                    pass

        result: dict[str, Any] = {
            "ok": True,
            "capture_id": capture_id,
            "report": report,
            "images": _build_skin_images_map(report, out_dir),
            "resumed_live": bool(was_live and resume_live),
        }
        if bracket_summary is not None:
            result["bracket_summary"] = bracket_summary
        return result

    def resolve_viewer_html(self, model_id: str) -> bytes | None:
        if not _SAFE_ID_RE.match(model_id):
            return None
        target_dir = self.demo_dir if model_id == "demo" else (self.outputs_dir / model_id)
        if not target_dir.is_dir():
            return None
        html_path = target_dir / VIEWER_HTML_NAME
        if not html_path.is_file():
            html_path = export_web_viewer(target_dir, html_path)
        return html_path.read_bytes()


def create_studio_server(
    session: StudioSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    port_fallback: bool = True,
) -> tuple[ThreadingHTTPServer, str]:
    """Create local HTTP server serving the offline DualVision Web Studio and live camera API."""
    board_url = session.formal_calib.daemon_url or "http://192.168.10.103:8765"
    portal_html_bytes = render_portal_html(board_url=board_url).encode("utf-8")
    studio_html_bytes = inject_unified_navbar(_STUDIO_HTML_TEMPLATE, "legacy_studio", board_url=board_url).encode("utf-8")
    head_trial_html_bytes = inject_unified_navbar(HEAD_TRIAL_HTML_TEMPLATE, "head_trial", board_url=board_url).encode("utf-8")
    formal_calib_html_bytes = inject_unified_navbar(render_formal_calib_html(), "formal_calib", board_url=board_url).encode("utf-8")
    optical_axis_html_bytes = inject_unified_navbar(render_optical_axis_html(), "optical_axis", board_url=board_url).encode("utf-8")
    virtual_spot_html_bytes = inject_unified_navbar(render_virtual_spot_html(), "virtual_spot", board_url=board_url).encode("utf-8")
    voa_preview_html_bytes = inject_unified_navbar(render_voa_preview_html(), "voa_preview", board_url=board_url).encode("utf-8")

    class _StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            body = self.rfile.read(min(length, 4 * 1024 * 1024))
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            path_part, _, query_part = self.path.partition("?")
            if path_part in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(portal_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(portal_html_bytes)
                return
            if path_part in ("/legacy-studio", "/legacy-studio/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(studio_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(studio_html_bytes)
                return
            if path_part in ("/manual", "/manual/"):
                target = (session.formal_calib.daemon_url or "http://192.168.10.103:8765").rstrip("/") + "/manual"
                self.send_response(HTTPStatus.FOUND)
                self.send_header("Location", target)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if path_part in ("/head-trial", "/head-trial/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(head_trial_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(head_trial_html_bytes)
                return
            if path_part in ("/formal-calib", "/formal-calib/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(formal_calib_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(formal_calib_html_bytes)
                return
            if path_part in ("/optical-axis", "/optical-axis/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(optical_axis_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(optical_axis_html_bytes)
                return
            if path_part.startswith("/api/optical-axis/"):
                try:
                    sub = path_part[len("/api/optical-axis/"):]
                    parts = [p for p in sub.split("/") if p]
                    if sub == "info":
                        self._send_json(session.optical_axis.get_info())
                        return
                    if len(parts) == 2 and parts[0] == "sessions":
                        self._send_json(session.optical_axis.get_session(parts[1]))
                        return
                    if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "export":
                        self._send_json(session.optical_axis.export_session(parts[1]))
                        return
                    if (
                        len(parts) == 5
                        and parts[0] == "sessions"
                        and parts[2] == "stations"
                        and parts[4] == "overlay.png"
                    ):
                        png_b = session.optical_axis.get_overlay_png(parts[1], parts[3])
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/png")
                        self.send_header("Content-Length", str(len(png_b)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(png_b)
                        return
                    self._send_json({"ok": False, "error": f"Unknown optical-axis route: {path_part}"}, status=404)
                except OpticalAxisError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=exc.status_code)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=500)
                return
            if path_part in ("/voa-preview", "/voa-preview/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(voa_preview_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(voa_preview_html_bytes)
                return
            if path_part == "/api/voa-preview/state":
                try:
                    daemon_url = session.formal_calib.daemon_url or "http://192.168.10.103:8765"
                    payload = fetch_board_voa_preview_state(daemon_url)
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"ok": False, "read_only": True, "error": str(exc)}, status=502)
                return
            if path_part in ("/virtual-spot", "/virtual-spot/"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(virtual_spot_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(virtual_spot_html_bytes)
                return
            if path_part == "/api/virtual-spot/state":
                try:
                    daemon_url = session.formal_calib.daemon_url or "http://192.168.10.103:8765"
                    board_payload = fetch_board_virtual_spot_state(daemon_url)
                    if board_payload is not None:
                        self._send_json(board_payload)
                        return
                    payload = compute_live_virtual_spot_state(daemon_url, session.calib_path)
                    payload["follow"] = session.virtual_spot_follower.get_status()
                    self._send_json(payload)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=502)
                return
            if path_part.startswith("/api/formal-calib/"):
                try:
                    sub = path_part[len("/api/formal-calib/"):]
                    qs_map = dict(
                        (kv.split("=", 1)[0], unquote(kv.split("=", 1)[1]))
                        for kv in query_part.split("&")
                        if "=" in kv
                    )
                    if sub == "probe":
                        self._send_json(
                            session.formal_calib.probe_source(
                                mode=qs_map.get("mode", "live"),
                                daemon_url=qs_map.get("daemon_url"),
                            )
                        )
                        return
                    if sub in ("preview/cam0", "preview/cam1"):
                        cam_idx = 0 if sub.endswith("cam0") else 1
                        img_b, ctype, hdrs = session.formal_calib.proxy_preview(
                            cam_idx,
                            mode=qs_map.get("mode", "live"),
                            daemon_url=qs_map.get("daemon_url"),
                        )
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(img_b)))
                        self.send_header("Cache-Control", "no-store")
                        for hk, hv in hdrs.items():
                            self.send_header(hk, hv)
                        self.end_headers()
                        self.wfile.write(img_b)
                        return
                    if sub == "sessions":
                        self._send_json(session.formal_calib.list_sessions())
                        return
                    parts = [p for p in sub.split("/") if p]
                    if len(parts) == 2 and parts[0] == "sessions":
                        self._send_json(session.formal_calib.get_session(parts[1]))
                        return
                    if len(parts) >= 4 and parts[0] == "sessions" and parts[2] == "image":
                        img_b, ctype = session.formal_calib.resolve_session_image(parts[1], parts[3:])
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(img_b)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(img_b)
                        return
                    self.send_error(HTTPStatus.NOT_FOUND, "Unknown formal-calib endpoint")
                except FormalCalibError as exc:
                    self._send_json({"error": str(exc), "code": exc.code}, status=exc.status_code)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            if path_part.startswith("/api/head-trial/"):
                try:
                    sub = path_part[len("/api/head-trial/"):]
                    if sub == "config":
                        self._send_json(session.head_trial.get_config())
                        return
                    if sub == "daemon":
                        self._send_json(session.head_trial.get_daemon_overview())
                        return
                    if sub == "trials":
                        self._send_json({"trials": session.head_trial.list_trials()})
                        return
                    if sub in ("preview/cam0", "preview/cam1"):
                        cam_idx = 0 if sub.endswith("cam0") else 1
                        img_bytes, ctype, extra_hdrs = session.head_trial.proxy_preview(cam_idx)
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(img_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        for hk, hv in extra_hdrs.items():
                            self.send_header(hk, hv)
                        self.end_headers()
                        self.wfile.write(img_bytes)
                        return
                    parts = [p for p in sub.split("/") if p]
                    if len(parts) == 1:
                        self._send_json(session.head_trial.get_trial(parts[0]))
                        return
                    if len(parts) == 2 and parts[1] == "viewer":
                        html_bytes = session.head_trial.resolve_trial_viewer_html(parts[0])
                        if html_bytes is None:
                            self.send_error(HTTPStatus.NOT_FOUND, "Trial 3D viewer not found")
                            return
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "text/html; charset=utf-8")
                        self.send_header("Content-Length", str(len(html_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(html_bytes)
                        return
                    if len(parts) == 4 and parts[1] == "mesh-pairs" and parts[3] in ("cam0.jpg", "cam1.jpg"):
                        cam_idx = 0 if parts[3] == "cam0.jpg" else 1
                        jpg = session.head_trial.resolve_mesh_pair_thumb(parts[0], parts[2], cam_idx)
                        if jpg is None:
                            self.send_error(HTTPStatus.NOT_FOUND, "Mesh pair thumbnail not found")
                            return
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpg)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(jpg)
                        return
                    self.send_error(HTTPStatus.NOT_FOUND, "Unknown head-trial endpoint")
                except TrialNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                except TrialConflictError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
                except TrialUnavailableError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            if path_part == "/api/status":
                subject_id = None
                for kv in query_part.split("&"):
                    if kv.startswith("subject_id="):
                        subject_id = kv.split("=", 1)[1]
                self._send_json(session.get_status(subject_id))
                return
            if path_part == "/api/faceid/status":
                subject_id = None
                for kv in query_part.split("&"):
                    if kv.startswith("subject_id="):
                        subject_id = kv.split("=", 1)[1]
                self._send_json(session.faceid_status(subject_id))
                return
            if path_part == "/api/live/nir25":
                self._send_json(session.get_nir25_state())
                return
            if path_part == "/api/live/gimbal":
                self._send_json(session.get_gimbal_state())
                return
            if path_part == "/api/profile/status":
                self._send_json(session.get_profile_status())
                return
            if path_part == "/api/profile/enroll/status":
                self._send_json(session.get_enroll_status())
                return
            if path_part == "/api/cameras/names":
                self._send_json(session.get_camera_names(probe=True))
                return
            if path_part == "/api/skin/latest":
                self._send_json(session.get_skin_latest())
                return
            if path_part.startswith("/api/skin/image/"):
                raw_name = unquote(path_part[len("/api/skin/image/"):])
                png_bytes = session.get_skin_image_bytes(raw_name)
                if png_bytes is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Skin image not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(png_bytes)
                return
            if path_part == "/api/live/status":
                self._send_json(session.get_live_status())
                return
            if path_part in ("/api/live/cam0.mjpg", "/api/live/cam1.mjpg"):
                key = "live_cam0" if "cam0" in path_part else "live_cam1"
                try:
                    self.connection.settimeout(5.0)
                except Exception:
                    pass
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with session._live_cond:
                            session._live_cond.wait_for(
                                lambda: not session._live_telemetry.get("running") or
                                session._live_telemetry.get("preview_seq", 0) > max(last_seq, 0),
                                timeout=2.0)
                            seq = session._live_telemetry.get("preview_seq", 0)
                            running = bool(session._live_telemetry.get("running", False))
                            jpg = session._image_cache.get(key)
                        if jpg is not None and seq != last_seq:
                            last_seq = seq
                            hdr = (
                                f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(hdr)
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        elif not running:
                            break
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return
            if path_part == "/api/job":
                with session._state_lock:
                    self._send_json(dict(session._job))
                return
            if path_part == "/api/charuco.pdf":
                if not session.charuco_pdf_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "ChArUco PDF not found")
                    return
                pdf = session.charuco_pdf_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(len(pdf)))
                self.end_headers()
                self.wfile.write(pdf)
                return
            if path_part.startswith("/api/image/"):
                key = path_part[len("/api/image/"):].removesuffix(".jpg")
                jpg = session.get_image_bytes(key)
                if jpg is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            if path_part.startswith("/viewer/"):
                model_id = path_part[len("/viewer/"):].strip("/")
                html_bytes = session.resolve_viewer_html(model_id)
                if html_bytes is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "3D model viewer not found")
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:  # noqa: N802
            route = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
                if route == "/api/cameras/names":
                    self._send_json(
                        session.set_camera_names(
                            cam0_name=body.get("cam0_name") if "cam0_name" in body else None,
                            cam1_name=body.get("cam1_name") if "cam1_name" in body else None,
                        )
                    )
                    return
                if route == "/api/live/nir25/config":
                    self._send_json(session.configure_nir25(body))
                    return
                if route == "/api/live/mode":
                    self._send_json(session.set_live_mode(str(body.get("mode", "track"))))
                    return
                if route == "/api/live/start":
                    self._send_json(session.start_live_stream(max_duration_s=float(body.get("max_duration_s", 3600.0))))
                    return
                if route == "/api/live/stop":
                    self._send_json(session.stop_live_stream())
                    return
                if route == "/api/preview":
                    self._send_json(session.capture_preview())
                    return
                if route == "/api/calib/capture":
                    self._send_json(
                        session.capture_calib_pose(
                            min_shared_corners=int(body.get("min_shared_corners", 6)),
                            force=bool(body.get("force", False)),
                        )
                    )
                    return
                if route == "/api/calib/reset":
                    self._send_json(session.reset_calib_pairs(last_only=bool(body.get("last_only", False))))
                    return
                if route == "/api/calib/run":
                    sq_val = body.get("square_mm")
                    mk_val = body.get("marker_mm")
                    self._send_json(
                        session.run_calibration(
                            square_mm=float(sq_val) if sq_val is not None else None,
                            marker_mm=float(mk_val) if mk_val is not None else None,
                        )
                    )
                    return
                if route == "/api/profile/enroll":
                    self._send_json(
                        session.enroll_personal_profile(
                            str(body.get("subject_id", "me_01")),
                            frames=int(body.get("frames", 12)),
                        )
                    )
                    return
                if route == "/api/profile/enroll/start":
                    self._send_json(
                        session.start_multiview_enrollment(
                            body.get("subject_id", "me_01"),
                            timeout_s=float(body.get("timeout_s", 30.0)),
                        )
                    )
                    return
                if route == "/api/profile/enroll/finish":
                    self._send_json(
                        session.finish_multiview_enrollment(
                            session_id=body.get("session_id"),
                            force_partial=bool(body.get("force_partial", False)),
                        )
                    )
                    return
                if route == "/api/profile/enroll/cancel":
                    self._send_json(session.cancel_multiview_enrollment())
                    return
                if route == "/api/profile/faceid":
                    if "auto_recognize" not in body:
                        raise ValueError("Missing required field: auto_recognize")
                    self._send_json(session.set_faceid_auto(body["auto_recognize"]))
                    return
                if route == "/api/profile/select":
                    self._send_json(session.select_personal_profile(body.get("subject_id")))
                    return
                if route == "/api/profile/clear":
                    self._send_json(session.clear_personal_profile())
                    return
                if route == "/api/skin/capture":
                    def _opt_int(val: Any) -> int | None:
                        if val is None or val == "":
                            return None
                        return int(val)

                    self._send_json(
                        session.capture_skin_detail(
                            cam0_exposure=_opt_int(body.get("cam0_exposure")),
                            cam0_gain=_opt_int(body.get("cam0_gain")),
                            cam1_exposure=_opt_int(body.get("cam1_exposure")),
                            cam1_gain=_opt_int(body.get("cam1_gain")),
                            demosaic=str(body.get("demosaic", "ea")),
                            bracket=bool(body.get("bracket", False)),
                            resume_live=bool(body.get("resume_live", True)),
                        )
                    )
                    return
                if route == "/api/scan/capture":
                    self._send_json(
                        session.capture_scan_slot(
                            str(body.get("subject_id", "me_01")),
                            int(body.get("slot", 0)),
                        )
                    )
                    return
                if route == "/api/scan/clear":
                    slot_val = body.get("slot")
                    self._send_json(
                        session.clear_scan(
                            str(body.get("subject_id", "me_01")),
                            int(slot_val) if slot_val is not None else None,
                        )
                    )
                    return
                if route == "/api/scan/reconstruct":
                    self._send_json(
                        session.start_reconstruct(
                            str(body.get("subject_id", "me_01")),
                            str(body.get("mode", "head_neck")),
                        )
                    )
                    return
                if route == "/api/track/frame":
                    sv = body.get("synthetic_view")
                    self._send_json(
                        session.track_preview_frame(
                            str(body.get("model_id", "demo")),
                            target=str(body.get("target", "neck_front")),
                            backend=str(body.get("backend", "auto")),
                            synthetic_view=int(sv) if sv is not None else None,
                        )
                    )
                    return
                if route == "/api/deploy":
                    self._send_json(
                        session.deploy_model(
                            str(body.get("model_id", "demo")),
                            stage_only=bool(body.get("stage_only", True)),
                            ssh_host=body.get("ssh_host") or None,
                            remote_dir=str(body.get("remote_dir", "/userdata/dualvision")),
                            include_basis=bool(body.get("include_basis", False)),
                        )
                    )
                    return
                if route == "/api/faceid/probe":
                    fsec = body.get("force_sector")
                    self._send_json(
                        session.faceid_probe_webcam(
                            str(body.get("subject_id", "me_01")),
                            str(body.get("image_b64", "")),
                            auto_capture=bool(body.get("auto_capture", True)),
                            force_sector=str(fsec) if fsec else None,
                        )
                    )
                    return
                if route == "/api/faceid/capture-rv1126b":
                    fsec = body.get("force_sector")
                    self._send_json(
                        session.faceid_capture_rv1126b(
                            str(body.get("subject_id", "me_01")),
                            force_sector=str(fsec) if fsec else None,
                        )
                    )
                    return
                if route == "/api/faceid/reset":
                    self._send_json(session.faceid_reset(str(body.get("subject_id", "me_01"))))
                    return
                if route == "/api/faceid/reconstruct":
                    self._send_json(session.start_faceid_reconstruct(str(body.get("subject_id", "me_01"))))
                    return
                if route.startswith("/api/head-trial/"):
                    sub = route[len("/api/head-trial/"):]
                    if sub == "config":
                        self._send_json(
                            session.head_trial.set_config(
                                daemon_url=body.get("daemon_url") if "daemon_url" in body else None,
                                webrtc_cam0_url=body.get("webrtc_cam0_url") if "webrtc_cam0_url" in body else None,
                                webrtc_cam1_url=body.get("webrtc_cam1_url") if "webrtc_cam1_url" in body else None,
                            )
                        )
                        return
                    if sub == "trials":
                        self._send_json(
                            session.head_trial.create_trial(
                                existing_template_id=body.get("existing_template_id"),
                                note=str(body.get("note", "")),
                            )
                        )
                        return
                    parts = [p for p in sub.split("/") if p]
                    if len(parts) == 3 and parts[1] == "enrollment":
                        tid, action = parts[0], parts[2]
                        if action == "start":
                            self._send_json(
                                session.head_trial.start_enrollment_recording(
                                    tid,
                                    request_id=body.get("request_id"),
                                    max_pairs=int(body.get("max_pairs", 3600)),
                                    max_duration_s=int(body.get("max_duration_s", 120)),
                                )
                            )
                            return
                        if action == "stop":
                            self._send_json(
                                session.head_trial.stop_enrollment_recording(
                                    tid, cancel=bool(body.get("cancel", False))
                                )
                            )
                            return
                        if action == "reset":
                            self._send_json(session.head_trial.reset_enrollment(tid))
                            return
                    if len(parts) == 3 and parts[1] == "holdout":
                        tid, action = parts[0], parts[2]
                        if action == "start":
                            self._send_json(
                                session.head_trial.start_holdout_recording(
                                    tid,
                                    request_id=body.get("request_id"),
                                    max_pairs=int(body.get("max_pairs", 3600)),
                                    max_duration_s=int(body.get("max_duration_s", 120)),
                                )
                            )
                            return
                        if action == "mark":
                            self._send_json(session.head_trial.mark_holdout_move_start(tid))
                            return
                        if action == "stop":
                            self._send_json(
                                session.head_trial.stop_holdout_recording(
                                    tid, cancel=bool(body.get("cancel", False))
                                )
                            )
                            return
                        if action == "reset":
                            self._send_json(session.head_trial.reset_holdout(tid))
                            return
                    if len(parts) == 3 and parts[1] == "mesh-pairs":
                        tid, action = parts[0], parts[2]
                        if action == "capture":
                            self._send_json(
                                session.head_trial.capture_mesh_pair(
                                    tid,
                                    pose_hint=str(body.get("pose_hint", "")),
                                    request_id=body.get("request_id"),
                                )
                            )
                            return
                        if action == "delete":
                            self._send_json(
                                session.head_trial.delete_mesh_pair(tid, str(body.get("snapshot_id", "")))
                            )
                            return
                    if len(parts) == 2 and parts[1] == "compare":
                        self._send_json(
                            session.head_trial.start_compare_job(
                                parts[0],
                                existing_template_id=body.get("existing_template_id"),
                            )
                        )
                        return
                    if len(parts) == 2 and parts[1] == "reconstruct":
                        self._send_json(session.head_trial.start_mesh_job(parts[0]))
                        return
                    self.send_error(HTTPStatus.NOT_FOUND, "Unknown head-trial endpoint")
                    return
                if route.startswith("/api/voa-preview"):
                    self._send_json(
                        {"ok": False, "read_only": True, "error": "read-only voa preview endpoint: POST forbidden"},
                        status=HTTPStatus.METHOD_NOT_ALLOWED,
                    )
                    return
                if route.startswith("/api/virtual-spot/follow/"):
                    sub = route[len("/api/virtual-spot/follow/"):]
                    if sub not in ("start", "stop", "target"):
                        self.send_error(HTTPStatus.NOT_FOUND, "Unknown virtual-spot follow endpoint")
                        return
                    try:
                        daemon_url = session.formal_calib.daemon_url or "http://192.168.10.103:8765"
                        proxied = proxy_board_virtual_spot_follow(daemon_url, sub, body)
                        if proxied is not None:
                            st_code, payload = proxied
                            self._send_json(payload, status=st_code)
                            return
                        if sub == "start":
                            t_idx = body.get("target_idx")
                            self._send_json(
                                session.virtual_spot_follower.start(
                                    int(t_idx) if t_idx is not None else None
                                )
                            )
                            return
                        if sub == "stop":
                            self._send_json(session.virtual_spot_follower.stop())
                            return
                        if sub == "target":
                            self._send_json(
                                session.virtual_spot_follower.set_target(int(body.get("target_idx", 6)))
                            )
                            return
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                if route.startswith("/api/optical-axis/"):
                    try:
                        sub = route[len("/api/optical-axis/"):]
                        parts = [p for p in sub.split("/") if p]
                        if sub == "sessions":
                            self._send_json(session.optical_axis.create_session(body))
                            return
                        if len(parts) == 3 and parts[0] == "sessions":
                            sid, action = parts[1], parts[2]
                            if action == "config":
                                self._send_json(session.optical_axis.update_config(sid, body))
                                return
                            if action == "stations":
                                self._send_json(session.optical_axis.add_station_from_payload(sid, body))
                                return
                            if action == "board-capture-off":
                                self._send_json(session.optical_axis.board_capture_off(sid, body))
                                return
                            if action == "board-capture-on":
                                self._send_json(session.optical_axis.board_capture_on_auto_exposure(sid, body))
                                return
                            if action == "delete-station":
                                self._send_json(session.optical_axis.delete_station(sid, str(body.get("station_id", ""))))
                                return
                            if action == "synthetic-replay":
                                self._send_json(session.optical_axis.populate_synthetic_replay(sid, body))
                                return
                            if action == "solve":
                                self._send_json(session.optical_axis.solve_session(sid))
                                return
                        self._send_json({"ok": False, "error": f"Unknown optical-axis POST route: {route}"}, status=404)
                    except OpticalAxisError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=exc.status_code)
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400)
                    return
                if route.startswith("/api/formal-calib/"):
                    sub = route[len("/api/formal-calib/"):]
                    if sub == "config":
                        self._send_json(session.formal_calib.set_daemon_url(str(body.get("daemon_url", ""))))
                        return
                    if sub == "sessions":
                        self._send_json(session.formal_calib.create_session(body))
                        return
                    parts = [p for p in sub.split("/") if p]
                    if len(parts) == 3 and parts[0] == "sessions":
                        sid, action = parts[1], parts[2]
                        if action == "test-shot":
                            self._send_json(
                                session.formal_calib.run_test_shot(
                                    sid,
                                    fault=str(body.get("fault", "none")),
                                )
                            )
                            return
                        if action == "capture":
                            self._send_json(
                                session.formal_calib.capture_group_pair(
                                    sid,
                                    group=str(body.get("group", "fit")),
                                    ruler_distance_mm=body.get("ruler_distance_mm"),
                                    ruler_datum_note=body.get("ruler_datum_note"),
                                    ruler_datum_aligned_cam0=body.get("ruler_datum_aligned_cam0"),
                                    ruler_datum_offset_mm=body.get("ruler_datum_offset_mm"),
                                    fault=str(body.get("fault", "none")),
                                )
                            )
                            return
                        if action == "delete-pair":
                            self._send_json(
                                session.formal_calib.delete_pair(
                                    sid,
                                    str(body.get("group", "")),
                                    str(body.get("pair_id", "")),
                                )
                            )
                            return
                        if action == "val-ruler":
                            self._send_json(
                                session.formal_calib.update_val_pair_ruler(
                                    sid,
                                    str(body.get("pair_id", "")),
                                    body,
                                )
                            )
                            return
                        if action == "fit":
                            self._send_json(session.formal_calib.fit_candidate(sid))
                            return
                        if action == "validate":
                            self._send_json(
                                session.formal_calib.validate_candidate(
                                    sid,
                                    candidate_version=body.get("candidate_version"),
                                )
                            )
                            return
                        if action == "export":
                            self._send_json(
                                session.formal_calib.export_bundle(
                                    sid,
                                    candidate_version=body.get("candidate_version"),
                                )
                            )
                            return
                    self.send_error(HTTPStatus.NOT_FOUND, "Unknown formal-calib endpoint")
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            except FormalCalibError as exc:
                self._send_json({"error": str(exc), "code": exc.code}, status=exc.status_code)
            except TrialNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except TrialConflictError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
            except TrialUnavailableError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    try:
        server = ThreadingHTTPServer((host, int(port)), _StudioHandler)
    except OSError:
        if not port_fallback or int(port) == 0:
            raise
        server = ThreadingHTTPServer((host, 0), _StudioHandler)

    bound_host, bound_port = server.server_address[:2]
    return server, f"http://{bound_host}:{bound_port}/"


def serve_web_studio(
    session: StudioSession,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start DualVision Live Dual-Camera Web Studio and open browser."""
    server, url = create_studio_server(session, host=host, port=port)
    print(f"DualVision Live Studio: {url}")
    print(f"Connected transport:    {session.transport_label}")
    print("按 Ctrl+C 停止控制台服务器。")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        session.close()


_STUDIO_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DualVision 实拍双目 3D 扫描工作台</title>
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
    --ease: cubic-bezier(0.2, 0, 0, 1);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--canvas);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 14px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
  button, select, input { font-family: inherit; }

  /* Header */
  header {
    position: sticky; top: 0; z-index: 30;
    height: 60px;
    padding: 0 20px;
    background: rgba(2, 6, 23, 0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  .brand {
    display: flex; align-items: center; gap: 10px; min-width: 0;
  }
  .brand-mark {
    width: 28px; height: 28px; border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--panel);
    display: grid; place-items: center; flex-shrink: 0;
  }
  .brand h1 {
    margin: 0; font-size: 15px; font-weight: 600; letter-spacing: -0.01em;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .conn-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--muted); font-size: 11px;
    font-family: var(--font-mono);
  }
  .led {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--dim); flex-shrink: 0;
  }
  .led.green { background: var(--green); box-shadow: 0 0 8px rgba(52, 211, 153, 0.65); }
  .led.amber { background: var(--amber); box-shadow: 0 0 8px rgba(251, 191, 36, 0.55); }
  .led.rose { background: var(--rose); box-shadow: 0 0 8px rgba(251, 113, 133, 0.65); }
  .led.cyan { background: var(--cyan); box-shadow: 0 0 8px rgba(34, 211, 238, 0.7); }

  /* 3-Step Guided Stepper */
  .stepper {
    display: flex; align-items: center; gap: 6px;
  }
  .step-btn {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 14px; border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface); color: var(--muted);
    font-size: 13px; font-weight: 500; cursor: pointer;
    transition: border-color 160ms var(--ease), background 160ms var(--ease), color 160ms var(--ease);
  }
  .step-btn:hover { border-color: var(--border-strong); color: var(--ink); }
  .step-btn.active {
    border-color: var(--cyan);
    background: rgba(34, 211, 238, 0.12);
    color: var(--ink);
  }
  .step-btn.done .step-num {
    background: rgba(52, 211, 153, 0.2);
    color: var(--green);
    border-color: rgba(52, 211, 153, 0.5);
  }
  .step-num {
    width: 20px; height: 20px; border-radius: 50%;
    border: 1px solid var(--border-strong);
    display: grid; place-items: center;
    font-size: 11px; font-family: var(--font-mono); font-weight: 700;
  }
  .step-btn.active .step-num {
    background: var(--cyan); color: #020617; border-color: var(--cyan);
  }
  .step-sep { width: 16px; height: 1px; background: var(--border); }

  .hdr-right { display: flex; align-items: center; gap: 8px; }
  .btn-ghost {
    padding: 6px 11px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: transparent;
    color: var(--muted); font-size: 12px; cursor: pointer;
    transition: all 160ms var(--ease);
  }
  .btn-ghost:hover, .btn-ghost.active {
    border-color: var(--border-strong); color: var(--ink); background: var(--panel);
  }

  /* Main Stage */
  main { max-width: 1600px; margin: 0 auto; padding: 18px 20px 32px; }
  .wizard-shell {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 370px;
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .wizard-shell { grid-template-columns: 1fr; }
  }

  /* Left Video Stage */
  .stage-col { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  .stage {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
  }
  .stage-bar {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    background: var(--panel);
  }
  .stage-bar-left, .stage-bar-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .live-badge {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 12px; color: var(--muted); font-family: var(--font-mono);
  }
  .seg-group {
    display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius-sm);
    overflow: hidden; background: var(--canvas);
  }
  .seg-btn {
    border: 0; background: transparent; color: var(--muted);
    padding: 5px 10px; font-size: 12px; cursor: pointer;
    transition: all 140ms var(--ease);
  }
  .seg-btn + .seg-btn { border-left: 1px solid var(--border); }
  .seg-btn.active { background: var(--elevated); color: var(--ink); }
  .toggle-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 9px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: var(--canvas);
    color: var(--muted); font-size: 12px; cursor: pointer; user-select: none;
  }
  .toggle-pill input { accent-color: var(--cyan); margin: 0; }
  .toggle-pill:hover { border-color: var(--border-strong); color: var(--ink); }

  .cam-grid {
    padding: 14px;
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
  }
  .cam-grid.solo-0 { grid-template-columns: 1fr; }
  .cam-grid.solo-0 .cam-box[data-cam="1"] { display: none; }
  .cam-grid.solo-1 { grid-template-columns: 1fr; }
  .cam-grid.solo-1 .cam-box[data-cam="0"] { display: none; }

  .cam-box {
    position: relative;
    background: #030712;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    aspect-ratio: 16 / 9;
    overflow: hidden;
    display: grid; place-items: center;
  }
  .cam-box.flash { border-color: var(--green); box-shadow: inset 0 0 0 2px var(--green); }
  .cam-box img {
    width: 100%; height: 100%; object-fit: contain; display: none;
  }
  .cam-box.mirrored img { transform: scaleX(-1); }
  .cam-box canvas {
    position: absolute; inset: 0; width: 100%; height: 100%;
  }
  .cam-tag {
    position: absolute; top: 8px; left: 8px; z-index: 2;
    padding: 3px 8px; border-radius: 4px;
    background: rgba(2, 6, 23, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.22);
    font-family: var(--font-mono); font-size: 11px; color: var(--ink);
  }
  .cam-tag.editable {
    cursor: pointer; transition: border-color 0.15s, background 0.15s;
  }
  .cam-tag.editable:hover {
    border-color: var(--cyan); background: rgba(14, 116, 144, 0.35);
  }
  .cam-corner-tag {
    position: absolute; top: 8px; right: 8px; z-index: 2;
    padding: 3px 8px; border-radius: 4px;
    background: rgba(2, 6, 23, 0.78);
    border: 1px solid rgba(52, 211, 153, 0.35);
    font-family: var(--font-mono); font-size: 11px; color: var(--green);
    display: none;
  }
  .cam-empty {
    text-align: center; padding: 20px; color: var(--dim); font-size: 13px;
  }
  .cam-empty strong { display: block; color: var(--muted); margin-bottom: 4px; font-weight: 500; }

  .legend-strip {
    padding: 10px 14px;
    border-top: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    font-size: 12px; color: var(--muted);
    background: var(--panel);
  }
  .legend-items { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .lg { display: inline-flex; align-items: center; gap: 6px; }
  .lg i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

  /* Right Guided Rail */
  .rail {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 18px;
    display: flex; flex-direction: column; gap: 16px;
  }
  .step-panel { display: none; flex-direction: column; gap: 14px; }
  .step-panel.active { display: flex; }

  .rail-title {
    margin: 0; font-size: 17px; font-weight: 600; letter-spacing: -0.01em;
  }
  .rail-desc {
    margin: 4px 0 0; font-size: 13px; color: var(--muted); line-height: 1.55;
  }

  /* Buttons */
  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    padding: 10px 16px; border-radius: var(--radius-sm);
    border: 1px solid transparent;
    font-size: 13px; font-weight: 600; cursor: pointer;
    text-decoration: none;
    transition: all 150ms var(--ease);
  }
  .btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .btn-lg { width: 100%; padding: 12px 16px; font-size: 14px; }
  .btn-cyan { background: var(--cyan); color: #020617; }
  .btn-cyan:hover:not(:disabled) { filter: brightness(1.08); }
  .btn-green { background: var(--green); color: #020617; }
  .btn-green:hover:not(:disabled) { filter: brightness(1.08); }
  .btn-rose { background: rgba(251, 113, 133, 0.16); color: var(--rose); border-color: rgba(251, 113, 133, 0.45); }
  .btn-rose:hover:not(:disabled) { background: rgba(251, 113, 133, 0.25); }
  .btn-sub { background: var(--panel); color: var(--ink); border-color: var(--border-strong); }
  .btn-sub:hover:not(:disabled) { background: var(--elevated); }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn-row > .btn { flex: 1; }

  /* Checklist & Info Boxes */
  .notice {
    padding: 12px 13px; border-radius: var(--radius-md);
    border: 1px solid var(--border); background: var(--panel);
    font-size: 13px; color: var(--muted);
  }
  .notice.ok { border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.08); color: #d1fae5; }
  .notice.info { border-color: rgba(34, 211, 238, 0.45); background: rgba(34, 211, 238, 0.09); color: #cffafe; }
  .notice.warn { border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.08); color: #fef3c7; }
  .notice.danger { border-color: rgba(251, 113, 133, 0.5); background: rgba(251, 113, 133, 0.1); color: #ffe4e6; }
  .notice strong { display: block; color: var(--ink); margin-bottom: 3px; font-size: 13px; }

  .calib-preset-box {
    padding: 10px 12px; border-radius: var(--radius-md);
    border: 1px solid var(--border); background: var(--panel);
    display: flex; flex-direction: column; gap: 7px;
  }
  .calib-preset-box label { font-size: 12px; color: var(--muted); font-weight: 500; }
  .calib-preset-box select, .calib-preset-box input[type="number"] {
    width: 100%; background: var(--canvas); color: var(--ink);
    border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
    padding: 6px 9px; font-size: 12.5px;
  }
  .calib-custom-row { display: none; align-items: center; gap: 8px; }
  .calib-custom-row.show { display: flex; }

  .profile-card {
    padding: 12px 13px; border-radius: var(--radius-md);
    border: 1px solid var(--border); background: var(--panel);
    display: flex; flex-direction: column; gap: 8px;
  }
  .profile-card.enrolled { border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.06); }
  .profile-card.warn { border-color: rgba(251, 191, 36, 0.55); background: rgba(251, 191, 36, 0.08); }
  .profile-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .profile-head strong { font-size: 13px; color: var(--ink); }
  .profile-row { display: flex; gap: 8px; align-items: center; }
  .profile-row input[type="text"] {
    width: 96px; background: var(--canvas); color: var(--ink);
    border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
    padding: 6px 8px; font-size: 12.5px;
  }
  .profile-chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 10px; border-radius: 999px;
    background: rgba(52, 211, 153, 0.14); border: 1px solid rgba(52, 211, 153, 0.45);
    color: #d1fae5; font-size: 12px; font-weight: 600;
  }
  .profile-chip.warn {
    background: rgba(251, 191, 36, 0.16); border-color: rgba(251, 191, 36, 0.55);
    color: #fef3c7;
  }
  .hud-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 8px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--canvas);
    color: var(--muted); font-size: 11px; font-weight: 600;
  }
  .hud-pill.cyan {
    border-color: rgba(34, 211, 238, 0.45);
    background: rgba(34, 211, 238, 0.10);
    color: var(--cyan);
  }
  .hud-pill.amber {
    border-color: rgba(251, 191, 36, 0.55);
    background: rgba(251, 191, 36, 0.14);
    color: var(--amber);
  }
  .faceid-bar {
    display: flex; flex-direction: column; gap: 6px;
    padding-bottom: 6px; border-bottom: 1px solid var(--border);
  }
  .faceid-badge {
    font-size: 11.5px; color: var(--muted);
    padding: 4px 8px; border-radius: var(--radius-sm);
    background: var(--canvas); border: 1px solid var(--border);
  }
  .faceid-badge.ok {
    border-color: rgba(52, 211, 153, 0.45);
    background: rgba(52, 211, 153, 0.10);
    color: #d1fae5;
  }
  .faceid-badge.warn {
    border-color: rgba(251, 191, 36, 0.50);
    background: rgba(251, 191, 36, 0.10);
    color: #fef3c7;
  }
  .user-switcher {
    display: flex; flex-wrap: wrap; gap: 5px;
  }
  .user-pill {
    padding: 3px 8px; border-radius: 999px;
    border: 1px solid var(--border-strong); background: var(--canvas);
    color: var(--muted); font-size: 11px; cursor: pointer;
    font-family: var(--font-mono);
    transition: all 140ms var(--ease);
  }
  .user-pill:hover { border-color: var(--cyan); color: var(--ink); }
  .user-pill.active {
    border-color: var(--green); background: rgba(52, 211, 153, 0.16);
    color: #d1fae5; font-weight: 600;
  }
  .user-pill.add-new {
    border-style: dashed; color: var(--cyan); font-family: var(--font-sans);
  }
  .enroll-bins {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px;
  }
  .enroll-bin-pill {
    padding: 5px 6px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: var(--canvas);
    font-size: 11px; color: var(--muted);
    display: flex; align-items: center; justify-content: space-between; gap: 4px;
  }
  .enroll-bin-pill.active {
    border-color: var(--cyan); background: rgba(34, 211, 238, 0.12); color: var(--ink);
  }
  .enroll-bin-pill.filled {
    border-color: rgba(52, 211, 153, 0.55); background: rgba(52, 211, 153, 0.14); color: #d1fae5;
  }
  .enroll-hint {
    padding: 8px 10px; border-radius: var(--radius-sm);
    background: rgba(34, 211, 238, 0.08); border: 1px solid rgba(34, 211, 238, 0.35);
    font-size: 12px; color: var(--ink);
  }

  .checklist { display: flex; flex-direction: column; gap: 8px; }
  .chk-row {
    display: flex; align-items: center; gap: 9px;
    padding: 9px 11px; border-radius: var(--radius-sm);
    background: var(--panel); border: 1px solid var(--border);
    font-size: 13px; color: var(--muted);
  }
  .chk-row.ok { border-color: rgba(52, 211, 153, 0.4); color: var(--ink); }
  .chk-icon {
    width: 18px; height: 18px; border-radius: 50%;
    border: 1px solid var(--border-strong);
    display: grid; place-items: center;
    font-size: 11px; font-family: var(--font-mono); color: var(--dim); flex-shrink: 0;
  }
  .chk-row.ok .chk-icon { background: var(--green); color: #020617; border-color: var(--green); font-weight: 700; }

  /* Calibration Stepper Details */
  .calib-rule {
    padding: 11px 12px; border-radius: var(--radius-md);
    border: 1px solid var(--border); background: var(--panel);
    font-size: 12.5px; color: var(--muted); line-height: 1.6;
  }
  .calib-rule b { color: var(--ink); }
  .prog-head {
    display: flex; align-items: baseline; justify-content: space-between;
    font-size: 12px; color: var(--muted); margin-bottom: 6px;
  }
  .prog-track {
    height: 8px; border-radius: 999px; background: var(--canvas);
    border: 1px solid var(--border); overflow: hidden;
  }
  .prog-fill {
    height: 100%; width: 0%; background: var(--cyan);
    transition: width 200ms var(--ease), background 200ms var(--ease);
  }
  .prog-fill.ready { background: var(--green); }
  .pose-cue {
    padding: 10px 12px; border-radius: var(--radius-sm);
    background: rgba(34, 211, 238, 0.08);
    border: 1px solid rgba(34, 211, 238, 0.3);
    font-size: 12.5px; color: var(--ink);
  }
  .pose-cue small { display: block; color: var(--cyan); font-family: var(--font-mono); font-size: 11px; margin-bottom: 2px; }

  /* Interactive Anatomical Target SVG */
  .target-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 12px;
  }
  .target-head {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;
    font-size: 12px; color: var(--muted);
  }
  .target-svg-wrap { display: flex; justify-content: center; margin-bottom: 10px; }
  .target-svg { width: 210px; height: 185px; overflow: visible; }
  .target-node { cursor: pointer; transition: transform 140ms var(--ease); transform-box: fill-box; transform-origin: center; }
  .target-node:hover { transform: scale(1.18); }
  .target-node circle.core { fill: var(--elevated); stroke: var(--muted); stroke-width: 1.5; }
  .target-node.active circle.core { fill: var(--cyan); stroke: #020617; stroke-width: 1.5; }
  .target-node circle.halo { fill: transparent; stroke: transparent; stroke-width: 1.5; }
  .target-node.active circle.halo { stroke: rgba(34, 211, 238, 0.55); }
  .target-pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .t-pill {
    padding: 4px 8px; border-radius: 5px;
    border: 1px solid var(--border); background: var(--canvas);
    color: var(--muted); font-size: 11.5px; cursor: pointer;
    transition: all 140ms var(--ease);
  }
  .t-pill:hover { border-color: var(--border-strong); color: var(--ink); }
  .t-pill.active { border-color: var(--cyan); background: rgba(34, 211, 238, 0.14); color: var(--ink); }

  /* Telemetry 2x2 */
  .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .metric {
    padding: 9px 10px; border-radius: var(--radius-sm);
    background: var(--panel); border: 1px solid var(--border);
  }
  .metric span { display: block; font-size: 11px; color: var(--dim); margin-bottom: 2px; }
  .metric strong { font-family: var(--font-mono); font-size: 14px; color: var(--ink); }

  /* Collapsible details */
  details {
    border: 1px solid var(--border); border-radius: var(--radius-sm);
    background: var(--panel); overflow: hidden;
  }
  summary {
    padding: 9px 11px; cursor: pointer; font-size: 12px; color: var(--muted);
    user-select: none; list-style: none;
    display: flex; align-items: center; justify-content: space-between;
  }
  summary::-webkit-details-marker { display: none; }
  summary:hover { color: var(--ink); }
  summary .details-toggle-open { display: none; }
  details[open] > summary .details-toggle-closed { display: none; }
  details[open] > summary .details-toggle-open { display: inline; }
  .details-body { padding: 0 11px 11px; border-top: 1px solid var(--border); }
  .coord-list { max-height: 220px; overflow-y: auto; margin-top: 8px; }
  .coord-row {
    display: grid; grid-template-columns: 32px 64px 48px 1fr;
    gap: 5px; padding: 4px 5px; border-radius: 4px;
    font-size: 11px; align-items: center; cursor: default;
    white-space: nowrap;
  }
  .coord-row:hover { background: var(--elevated); }
  .gimbal-badge {
    display: inline-block; padding: 2px 6px; border-radius: 4px;
    font-family: var(--font-mono); font-size: 11px; font-weight: 600;
    border: 1px solid var(--border); background: var(--canvas); color: var(--muted);
  }
  .gimbal-badge.hold { border-color: rgba(244, 63, 94, 0.55); background: rgba(244, 63, 94, 0.14); color: #fda4af; }
  .gimbal-badge.blanked { border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.14); color: #fcd34d; }
  .gimbal-badge.armed { border-color: rgba(52, 211, 153, 0.55); background: rgba(52, 211, 153, 0.14); color: #6ee7b7; }

  /* Engineer Drawer / Page */
  .eng-page { display: none; flex-direction: column; gap: 16px; }
  .eng-page.active { display: flex; }
  .wizard-shell.hidden { display: none; }
  .eng-tabs { display: flex; gap: 8px; }
  .eng-sub { display: none; flex-direction: column; gap: 12px; }
  .eng-sub.active { display: flex; }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius-md); padding: 14px;
  }
  .toolbar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .toolbar select, .toolbar input[type="text"] {
    background: var(--canvas); color: var(--ink);
    border: 1px solid var(--border-strong); border-radius: 6px;
    padding: 6px 9px; font-size: 13px;
  }
  .pose-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
  .pose-card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: var(--radius-md); padding: 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .pose-card.done { border-color: rgba(52, 211, 153, 0.5); }
  .pose-thumbs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .pose-thumb {
    aspect-ratio: 16/9; background: var(--canvas); border-radius: 5px;
    overflow: hidden; display: grid; place-items: center; font-size: 11px; color: var(--dim);
  }
  .pose-thumb img { width: 100%; height: 100%; object-fit: cover; }
  #viewer-frame {
    width: 100%; height: 68vh; border: 1px solid var(--border);
    border-radius: var(--radius-md); background: #020617;
  }
  .dual-mini { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }

  /* Collapsible Full-Resolution Skin Detail & Microscope Inspection Card */
  .skin-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    overflow: hidden;
  }
  .skin-toggle-btn {
    width: 100%;
    padding: 12px 16px;
    border: 0;
    background: var(--panel);
    color: var(--ink);
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    cursor: pointer;
    font-size: 13.5px; font-weight: 600;
    transition: background 150ms var(--ease);
  }
  .skin-toggle-btn:hover { background: var(--elevated); }
  .skin-toggle-left { display: flex; align-items: center; gap: 8px; }
  .skin-toggle-pill {
    padding: 2px 8px; border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--canvas);
    color: var(--muted); font-size: 11px; font-family: var(--font-mono); font-weight: 500;
  }
  .skin-toggle-pill.ready {
    border-color: rgba(52, 211, 153, 0.45);
    background: rgba(52, 211, 153, 0.12);
    color: var(--green);
  }
  .skin-panel-body {
    display: none;
    padding: 14px 16px 16px;
    border-top: 1px solid var(--border);
    flex-direction: column;
    gap: 12px;
  }
  .skin-panel-body.open { display: flex; }
  .skin-controls {
    display: flex; flex-wrap: wrap; align-items: flex-end; gap: 10px;
  }
  .skin-field {
    display: flex; flex-direction: column; gap: 3px;
    font-size: 11px; color: var(--muted);
  }
  .skin-field input[type="number"], .skin-field select {
    width: 92px;
    background: var(--canvas); color: var(--ink);
    border: 1px solid var(--border-strong); border-radius: var(--radius-sm);
    padding: 5px 8px; font-size: 12px; font-family: var(--font-mono);
  }
  .skin-field select { width: 118px; font-family: var(--font-sans); }
  .skin-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-left: auto; }
  .skin-summary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
  }
  .skin-badges {
    display: flex; flex-wrap: wrap; gap: 7px; align-items: center;
  }
  .skin-badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px;
    font-size: 12px; font-weight: 500;
    border: 1px solid var(--border-strong);
    background: var(--panel); color: var(--muted);
  }
  .skin-badge.ok {
    border-color: rgba(52, 211, 153, 0.5);
    background: rgba(52, 211, 153, 0.12);
    color: #d1fae5;
  }
  .skin-badge.warn {
    border-color: rgba(251, 191, 36, 0.5);
    background: rgba(251, 191, 36, 0.12);
    color: #fef3c7;
  }
  .skin-badge.no {
    border-color: rgba(148, 163, 184, 0.25);
    background: rgba(15, 23, 42, 0.7);
    color: var(--dim);
  }
  .skin-sheet-wrap {
    background: #030712;
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    overflow: hidden;
  }
  .skin-sheet-wrap img {
    display: block; width: 100%; height: auto;
  }
  .skin-links {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
  }
  .skin-bracket-bar {
    display: flex; flex-wrap: wrap; gap: 6px;
    font-size: 11.5px; font-family: var(--font-mono);
  }
  .skin-bracket-chip {
    padding: 4px 9px; border-radius: var(--radius-sm);
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  }
  .skin-bracket-chip.selected {
    border-color: rgba(34, 211, 238, 0.65);
    background: rgba(34, 211, 238, 0.12);
    color: var(--ink);
  }

  @media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="brand-mark" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
        <circle cx="5" cy="8" r="3.2" stroke="#22D3EE" stroke-width="1.5"/>
        <circle cx="11" cy="8" r="3.2" stroke="#34D399" stroke-width="1.5"/>
      </svg>
    </div>
    <h1>DualVision 实拍双目 3D 扫描工作台</h1>
    <span class="conn-chip"><i id="hdr-led" class="led"></i><span id="hdr-transport">连接中</span></span>
    <span class="conn-chip"><i id="hdr-calib-led" class="led amber"></i><span id="hdr-calib">未标定</span></span>
  </div>

  <nav class="stepper" aria-label="三步操作向导">
    <button class="step-btn active" id="step-tab-1" data-step="1"><span class="step-num">1</span>开镜头看画面</button>
    <span class="step-sep"></span>
    <button class="step-btn" id="step-tab-2" data-step="2"><span class="step-num">2</span>扫标定板解锁 3D</button>
    <span class="step-sep"></span>
    <button class="step-btn" id="step-tab-3" data-step="3"><span class="step-num">3</span>实时 25 点与安全球</button>
  </nav>

  <div class="hdr-right">
    <a class="btn-ghost" id="btn-formal-calib" href="/formal-calib" style="text-decoration:none; border-color:var(--mint); color:var(--mint);">正式双目标定</a>
    <a class="btn-ghost" id="btn-optical-axis" href="/optical-axis" style="text-decoration:none; border-color:var(--cyan); color:var(--cyan);">光轴标定</a>
    <a class="btn-ghost" id="btn-head-trial" href="/head-trial" style="text-decoration:none;">头模试录</a>
    <button class="btn-ghost" id="btn-eng-toggle">工程师工具</button>
  </div>
</header>

<main>
  <!-- Primary 3-Step Guided Wizard -->
  <section id="wizard-shell" class="wizard-shell">
    <!-- Persistent Shared Dual-Camera Stage + Collapsible Skin Detail Inspection -->
    <div class="stage-col">
    <div class="stage">
      <div class="stage-bar">
        <div class="stage-bar-left">
          <span class="live-badge"><i id="live-led" class="led"></i><span id="live-stage-text">双摄待机</span></span>
          <span class="live-badge" id="feed-stats">— fps · 同步 — ms</span>
          <span class="hud-pill mono" id="hud-pose-badge">偏航 —° / 俯仰 —°</span>
          <span class="hud-pill cyan" id="hud-track-mode">全脸 3D 锁头</span>
        </div>
        <div class="stage-bar-right">
          <div class="seg-group" role="group" aria-label="画面布局">
            <button class="seg-btn active" data-layout="dual">双目</button>
            <button class="seg-btn" data-layout="solo-0">左目</button>
            <button class="seg-btn" data-layout="solo-1">右目</button>
          </div>
          <label class="toggle-pill"><input type="checkbox" id="nir-mirror" /> 镜像</label>
          <label class="toggle-pill"><input type="checkbox" id="nir-labels" /> 点号</label>
          <button class="btn btn-sub" id="btn-top-live" style="padding:5px 12px; font-size:12px;">开启双摄</button>
        </div>
      </div>

      <div id="cam-grid" class="cam-grid">
        <div class="cam-box" id="cam-box-0" data-cam="0">
          <span class="cam-tag editable" id="cam-tag-0" title="点击修改左目摄像头名称（留空恢复自动识别）">CAM0 · 自动识别中 ✎</span>
          <span class="cam-corner-tag" id="corner-tag-0">角点 0</span>
          <img id="preview-img-0" alt="cam0 live" />
          <canvas id="nir-canvas-0" aria-hidden="true"></canvas>
          <div class="cam-empty" id="preview-empty-0">
            <strong>左目摄像头待机</strong>
            点击右侧「开启实时双摄」即可看到画面
          </div>
        </div>
        <div class="cam-box" id="cam-box-1" data-cam="1">
          <span class="cam-tag editable" id="cam-tag-1" title="点击修改右目摄像头名称（留空恢复自动识别）">CAM1 · GC2093 ✎</span>
          <span class="cam-corner-tag" id="corner-tag-1">角点 0</span>
          <img id="preview-img-1" alt="cam1 live" />
          <canvas id="nir-canvas-1" aria-hidden="true"></canvas>
          <div class="cam-empty" id="preview-empty-1">
            <strong>右目摄像头待机</strong>
            两路画面会同步启动并实时叠加标注
          </div>
        </div>
      </div>

      <div class="legend-strip">
        <div class="legend-items">
          <span class="lg"><i style="background:var(--cyan)"></i>眼鼻 P0–P8</span>
          <span class="lg"><i style="background:var(--green)"></i>口颊 P9–P14</span>
          <span class="lg"><i style="background:var(--amber)"></i>鬓角 P15–P18</span>
          <span class="lg"><i style="background:var(--violet)"></i>颈部 P19–P24</span>
          <span class="lg"><i style="background:transparent;border:1.5px dashed var(--cyan)"></i>3D 遮挡回填</span>
        </div>
        <span class="mono" style="font-size:11px; color:var(--dim);">Space 启停 · M 镜像 · L 点号</span>
      </div>
    </div>

    <!-- Collapsible Full-Resolution Skin Detail & Microscope Inspection Card -->
    <div id="skin-detail-card" class="skin-card">
      <button type="button" class="skin-toggle-btn" id="btn-skin-panel-toggle" aria-expanded="false">
        <span class="skin-toggle-left">
          <span id="skin-panel-title">满分辨率皮肤细节测试 (2880×1616)</span>
          <span id="skin-header-pill" class="skin-toggle-pill">点击展开</span>
        </span>
        <span id="skin-toggle-arrow" class="mono" style="font-size:11px; color:var(--muted);">展开 ▾</span>
      </button>
      <div id="skin-panel-body" class="skin-panel-body">
        <div class="skin-controls">
          <label class="skin-field">
            <span>CAM0 曝光</span>
            <input type="number" id="skin-cam0-exp" min="16" max="3300" step="10" placeholder="1200" />
          </label>
          <label class="skin-field">
            <span>CAM0 增益</span>
            <input type="number" id="skin-cam0-gain" min="32" max="1024" step="8" placeholder="192" />
          </label>
          <label class="skin-field">
            <span>CAM1 曝光</span>
            <input type="number" id="skin-cam1-exp" min="16" max="2200" step="10" placeholder="900" />
          </label>
          <label class="skin-field">
            <span>CAM1 增益</span>
            <input type="number" id="skin-cam1-gain" min="32" max="1024" step="8" placeholder="96" />
          </label>
          <label class="skin-field">
            <span>去马赛克</span>
            <select id="skin-demosaic">
              <option value="ea">EA 边缘自适应</option>
              <option value="bilinear">双线性插值</option>
            </select>
          </label>
          <div class="skin-actions">
            <button type="button" class="btn btn-cyan" id="btn-skin-capture">抓拍满分辨率皮肤图</button>
            <button type="button" class="btn btn-sub" id="btn-skin-bracket">3档曝光包围测试</button>
          </div>
        </div>

        <div id="skin-status-msg" class="notice">
          抓拍时会自动暂离实时预览、以原生 2880×1616 / 1920×1080 无损 PNG 采集并自动恢复双摄流。
        </div>

        <div id="skin-result-area" style="display:none; flex-direction:column; gap:12px;">
          <div id="skin-summary-banner" class="notice info">
            <strong id="skin-summary-title">皮肤显微细节报告</strong>
            <div id="skin-summary-cn">—</div>
          </div>

          <div class="skin-summary-grid">
            <div class="metric"><span>物距</span><strong id="skin-m-dist">— mm</strong></div>
            <div class="metric"><span id="skin-m-c0-label">CAM0 精度 (2880×1616)</span><strong id="skin-m-c0-um">— μm/px</strong></div>
            <div class="metric"><span id="skin-m-c1-label">CAM1 精度 (1920×1080)</span><strong id="skin-m-c1-um">— μm/px</strong></div>
            <div class="metric"><span>清晰度 / 锐度结论</span><strong id="skin-m-focus">—</strong></div>
            <div class="metric"><span>信噪比 SNR</span><strong id="skin-m-snr">— dB</strong></div>
            <div class="metric"><span>高光过曝占比</span><strong id="skin-m-clip">— %</strong></div>
          </div>

          <div id="skin-bracket-bar" class="skin-bracket-bar" style="display:none;"></div>

          <div>
            <div style="font-size:11.5px; color:var(--muted); margin-bottom:6px;">皮肤微结构可分辨能力</div>
            <div id="skin-feature-badges" class="skin-badges">
              <span class="skin-badge">粗大毛孔</span>
              <span class="skin-badge">细小毛孔</span>
              <span class="skin-badge">干纹细纹</span>
              <span class="skin-badge">色斑痘印</span>
            </div>
          </div>

          <div class="skin-sheet-wrap">
            <img id="skin-sheet-img" alt="双目皮肤细节显微镜对比图" />
          </div>

          <div class="skin-links">
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
              <a id="skin-link-cam0" class="btn btn-sub" href="/api/skin/image/cam0_full.png" target="_blank" rel="noopener">查看 CAM0 无损原图 (2880×1616)</a>
              <a id="skin-link-cam1" class="btn btn-sub" href="/api/skin/image/cam1_full.png" target="_blank" rel="noopener">查看 CAM1 无损原图 (1920×1080)</a>
              <a id="skin-link-sheet" class="btn btn-ghost" href="/api/skin/image/skin_microscope_sheet.png" target="_blank" rel="noopener">新标签打开对比图</a>
            </div>
            <span id="skin-capture-meta" class="mono" style="font-size:11px; color:var(--dim);">—</span>
          </div>
        </div>
      </div>
    </div>
    </div>

    <!-- Right-hand Step-by-Step Guided Panel -->
    <aside class="rail">
      <!-- STEP 1 -->
      <div id="step-panel-1" class="step-panel active">
        <div>
          <h2 class="rail-title">第 1 步：打开双摄，确认画面</h2>
          <p class="rail-desc">坐在两颗摄像头正前方约 50 cm 处，先打开实时画面确认左右两个镜头都能清晰、正立拍到你的脸。</p>
        </div>

        <button class="btn btn-lg btn-cyan" id="btn-live-toggle">开启实时双摄</button>

        <div id="live-message" class="notice">
          <strong>等待启动</strong>
          点击上方按钮，约 3 秒后会出现有线直连实时画面（可持续运行 1 小时不中断）。
        </div>

        <div class="checklist">
          <div class="chk-row" id="chk-stream"><span class="chk-icon">1</span>实时双路视频已连通</div>
          <div class="chk-row" id="chk-face0"><span class="chk-icon">2</span>左目（广角）已识别到人脸</div>
          <div class="chk-row" id="chk-face1"><span class="chk-icon">3</span>右目（特写）已识别到人脸</div>
        </div>

        <button class="btn btn-lg btn-green" id="btn-go-step2">画面没问题，进入第 2 步：扫标定板 →</button>
        <button class="btn btn-sub" id="btn-skip-to-3" style="width:100%;">跳过标定，先看 2D 25 点追踪</button>
      </div>

      <!-- STEP 2 -->
      <div id="step-panel-2" class="step-panel">
        <div>
          <h2 class="rail-title">第 2 步：扫标定板（解锁 3D）</h2>
          <p class="rail-desc">正式双目标定请使用独立隔离的「正式双目标定向导」（不自动采纳、不覆盖生产标定、带试拍门禁与独立验收组）。</p>
        </div>

        <a class="btn btn-lg btn-green" id="btn-open-formal-calib" href="/formal-calib" style="width:100%; text-decoration:none;">★ 打开「正式双目标定」网页向导（推荐 · 隔离生产）→</a>

        <div class="calib-rule">
          <b>操作规则（30 秒搞定）：</b><br />
          1. 点下方按钮打开棋盘格 PDF，在 <b>MacBook Air 13" 上用「全屏适应高度」显示</b>（勿选“实际大小”，亮度调至 40%–55% 防反光）；<br />
          2. 举在双摄中间（距镜头约 45–60 cm），看到画面里出现<b>绿色小圆点</b>且提示「共视 ≥ 6」就能拍；<br />
          3. 换 8~10 个不同倾斜角度拍完后，点最下方绿色按钮一键算完。
        </div>

        <a class="btn btn-sub" href="/api/charuco.pdf" target="_blank" style="width:100%;">① 打开棋盘格标定板（PDF · 请全屏显示）</a>

        <div class="calib-preset-box">
          <label for="calib-board-preset">标定板实际格宽（必须与实测一致）</label>
          <select id="calib-board-preset">
            <option value="30.24" selected>MacBook Air 13.6" (M4) 全屏 PDF（30.24 mm）</option>
            <option value="35.0">A4 纸 100% 打印（35.0 mm）</option>
            <option value="11.87">iPhone 14/15/16 Pro Max 横屏全屏（11.87 mm）</option>
            <option value="22.0">iPad 11" 横屏全屏（22.0 mm，建议尺量）</option>
            <option value="custom">自定义实测格宽（mm）</option>
          </select>
          <div id="calib-custom-wrap" class="calib-custom-row">
            <input type="number" id="calib-square-mm" step="0.01" min="5" max="200" value="30.24" placeholder="格宽 mm" />
            <span id="calib-marker-hint" class="mono" style="font-size:11px; color:var(--dim); white-space:nowrap;">码 22.46 mm</span>
          </div>
        </div>

        <div>
          <div class="prog-head">
            <span>采集进度（满 3 组可算，建议 8~10 组）</span>
            <strong class="mono" style="color:var(--ink);"><span id="calib-count">0</span> / 10</strong>
          </div>
          <div class="prog-track"><div class="prog-fill" id="calib-prog-fill"></div></div>
        </div>

        <div class="pose-cue" id="calib-pose-cue">
          <small>当前建议动作</small>
          <span id="calib-pose-text">第 1 组：把标定板正对镜头，放在左右画面都能看到的位置</span>
        </div>

        <div id="calib-live-banner" class="notice">
          <strong id="calib-corners">等待检测棋盘格...</strong>
          <span id="calib-msg">请先保持双摄开启，并将棋盘格举到镜头前</span>
        </div>

        <button class="btn btn-lg btn-cyan" id="btn-calib-cap">② 拍下当前角度（0.05 秒瞬拍）</button>

        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
          <label class="toggle-pill"><input type="checkbox" id="chk-auto-calib" /> 稳住自动连拍（已默认关闭）</label>
          <div style="display:flex; gap:6px;">
            <button class="btn-ghost" id="btn-calib-undo">撤销</button>
            <button class="btn-ghost" id="btn-calib-clear">清空</button>
          </div>
        </div>

        <button class="btn btn-lg btn-green" id="btn-calib-run" disabled>③ 一键计算双目标定</button>
        <button class="btn btn-sub" id="btn-calib-done-next" style="width:100%; display:none;">进入第 3 步：体验真实 3D 25 点追踪 →</button>
      </div>

      <!-- STEP 3 -->
      <div id="step-panel-3" class="step-panel">
        <div>
          <h2 class="rail-title">第 3 步：实时 25 点与眼部安全</h2>
          <p class="rail-desc">直接点击下方解剖图切换目标部位，画面中会实时显示 25 个特征点、眼部安全球保护罩与瞄准方向。</p>
        </div>

        <div id="profile-card" class="profile-card">
          <div class="profile-head">
            <strong>个人 3D 人脸档案</strong>
            <span id="profile-meta" class="mono" style="font-size:11px; color:var(--dim);">通用模板</span>
          </div>
          <div class="faceid-bar">
            <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
              <label class="toggle-pill" style="font-size:11.5px;">
                <input type="checkbox" id="chk-faceid-auto" checked />
                <span id="faceid-auto-label">自动刷脸认人：开启</span>
              </label>
            </div>
            <div id="faceid-hud-badge" class="faceid-badge">等待刷脸识别</div>
            <div id="profile-user-switcher" class="user-switcher"></div>
          </div>
          <div id="profile-empty-view">
            <div style="font-size:12px; color:var(--muted); margin-bottom:8px;">当前使用通用模板 · 5 视角多角度扫描建立个人 3D 头模</div>
            <div class="profile-row">
              <input type="text" id="profile-subject-input" value="me_01" aria-label="档案名称" />
              <button class="btn btn-cyan" id="btn-profile-enroll" style="flex:1; padding:7px 12px; font-size:12.5px;">一键记住我的脸</button>
            </div>
          </div>
          <div id="profile-wizard-view" style="display:none; flex-direction:column; gap:8px;">
            <div style="display:flex; align-items:center; justify-content:space-between; font-size:11.5px;">
              <strong id="enroll-wizard-title" style="color:var(--cyan);">多视角 3D 扫描向导</strong>
              <span id="enroll-pose-readout" class="mono" style="color:var(--muted);">偏航 —° / 俯仰 —°</span>
            </div>
            <div class="enroll-bins" id="enroll-bins">
              <div class="enroll-bin-pill" data-bin="front"><span>正面 0°</span><span class="mono" id="bin-cnt-front">0/3</span></div>
              <div class="enroll-bin-pill" data-bin="left"><span>左侧脸 +45°</span><span class="mono" id="bin-cnt-left">0/3</span></div>
              <div class="enroll-bin-pill" data-bin="right"><span>右侧脸 -45°</span><span class="mono" id="bin-cnt-right">0/3</span></div>
              <div class="enroll-bin-pill" data-bin="up"><span>微抬头</span><span class="mono" id="bin-cnt-up">0/2</span></div>
              <div class="enroll-bin-pill" data-bin="down"><span>微低头</span><span class="mono" id="bin-cnt-down">0/2</span></div>
            </div>
            <div id="enroll-hint" class="enroll-hint">请正对双目镜头（正面 0°），保持自然平视</div>
            <div class="btn-row" style="gap:6px;">
              <button class="btn btn-green" id="btn-enroll-early-finish" disabled style="flex:1; padding:6px 10px; font-size:12px;">仅用当前已采集视角提前生成</button>
              <button class="btn-ghost" id="btn-enroll-cancel">取消录入</button>
            </div>
          </div>
          <div id="profile-enrolled-view" style="display:none; flex-direction:column; gap:8px;">
            <span id="profile-chip" class="profile-chip">已建档：me_01 · 视角 5/5 · 重投影 — px · 侧脸可用 ±45°</span>
            <div class="btn-row" style="gap:6px;">
              <button class="btn-ghost" id="btn-profile-reenroll" style="flex:1;">重新录入</button>
              <button class="btn-ghost" id="btn-profile-clear" style="flex:1;">切回通用模板</button>
              <a class="btn-ghost" id="btn-profile-viewer" href="/viewer/demo" target="_blank" style="display:none; text-decoration:none; text-align:center;">查看 3D 模型</a>
            </div>
          </div>
          <div id="profile-msg" style="font-size:11.5px; color:var(--muted); display:none;"></div>
        </div>

        <div id="nir-status-card" class="notice danger">
          <strong id="nir-gate">安全锁已开启（等待双目画面）</strong>
          <div id="nir-human-reason">请点击上方「开启双摄」开始追踪。</div>
          <button class="btn btn-sub" id="btn-quick-calib" style="margin-top:8px; padding:6px 10px; font-size:12px; display:none;">去第 2 步完成双目标定 →</button>
        </div>

        <div class="target-box">
          <div class="target-head">
            <span>点击部位选择靶区</span>
            <strong id="nir-target-label" style="color:var(--cyan);">左法令纹</strong>
          </div>
          <div class="target-svg-wrap">
            <svg class="target-svg" viewBox="0 0 210 185" aria-label="交互式面部双耳颈部靶区图">
              <!-- Stylized minimal head, ears, neck outline -->
              <path d="M62 66 C62 28, 148 28, 148 66 C148 102, 134 128, 105 132 C76 128, 62 102, 62 66 Z" fill="#0b1120" stroke="#334155" stroke-width="1.5"/>
              <path d="M60 66 C50 66, 48 92, 60 94" fill="none" stroke="#475569" stroke-width="1.5"/>
              <path d="M150 66 C160 66, 162 92, 150 94" fill="none" stroke="#475569" stroke-width="1.5"/>
              <path d="M84 126 L78 164 M126 126 L132 164 M56 172 Q105 156 154 172" fill="none" stroke="#334155" stroke-width="1.5"/>
              <!-- Eyes keepout guide -->
              <ellipse cx="86" cy="68" rx="11" ry="6" fill="rgba(34,211,238,0.10)" stroke="#22D3EE" stroke-width="1" stroke-dasharray="2 2"/>
              <ellipse cx="124" cy="68" rx="11" ry="6" fill="rgba(34,211,238,0.10)" stroke="#22D3EE" stroke-width="1" stroke-dasharray="2 2"/>
              <path d="M105 64 L105 88 M93 106 Q105 111 117 106" fill="none" stroke="#475569" stroke-width="1.2"/>
              <!-- Clickable anatomical targets (note: subject's left is on viewer's right) -->
              <g class="target-node active" data-target="1"><circle class="halo" cx="120" cy="96" r="11"/><circle class="core" cx="120" cy="96" r="6"/><title>左法令纹</title></g>
              <g class="target-node" data-target="2"><circle class="halo" cx="90" cy="96" r="11"/><circle class="core" cx="90" cy="96" r="6"/><title>右法令纹</title></g>
              <g class="target-node" data-target="3"><circle class="halo" cx="121" cy="109" r="10"/><circle class="core" cx="121" cy="109" r="5.5"/><title>左嘴角</title></g>
              <g class="target-node" data-target="4"><circle class="halo" cx="89" cy="109" r="10"/><circle class="core" cx="89" cy="109" r="5.5"/><title>右嘴角</title></g>
              <g class="target-node" data-target="5"><circle class="halo" cx="156" cy="80" r="11"/><circle class="core" cx="156" cy="80" r="6"/><title>左鬓角</title></g>
              <g class="target-node" data-target="6"><circle class="halo" cx="54" cy="80" r="11"/><circle class="core" cx="54" cy="80" r="6"/><title>右鬓角</title></g>
              <g class="target-node" data-target="7"><circle class="halo" cx="105" cy="150" r="11"/><circle class="core" cx="105" cy="150" r="6"/><title>正颈</title></g>
              <g class="target-node" data-target="8"><circle class="halo" cx="128" cy="147" r="10"/><circle class="core" cx="128" cy="147" r="5.5"/><title>左颈</title></g>
              <g class="target-node" data-target="9"><circle class="halo" cx="82" cy="147" r="10"/><circle class="core" cx="82" cy="147" r="5.5"/><title>右颈</title></g>
            </svg>
          </div>
          <div id="nir-targets" class="target-pills"></div>
        </div>

        <div class="btn-row" style="align-items:center;">
          <label class="toggle-pill" style="flex:1; justify-content:space-between;">
            光斑
            <select id="nir-spot" style="background:transparent;color:var(--ink);border:0;font-size:12px;">
              <option value="25">5 cm</option>
              <option value="15">3 cm</option>
            </select>
          </label>
          <label class="toggle-pill" style="flex:1; justify-content:space-between;">
            丝滑度
            <select id="nir-smoothing" style="background:transparent;color:var(--ink);border:0;font-size:12px;">
              <option value="balanced">均衡</option>
              <option value="smooth">更稳</option>
              <option value="fast">更快</option>
              <option value="fast_follow">极速追随</option>
            </select>
          </label>
        </div>

        <div class="metrics">
          <div class="metric"><span>视频 / 追踪</span><strong id="m-fps">— / —</strong></div>
          <div class="metric"><span>头骨 3D 共视</span><strong id="m-common">0 / 19</strong></div>
          <div class="metric"><span>重投影误差</span><strong id="m-rmse">— px</strong></div>
          <div class="metric"><span>安全球 / 入射角</span><strong id="m-safe">—</strong></div>
        </div>

        <details id="details-coords">
          <summary><span>查看 25 点 3D 坐标（mm）</span><span class="mono" style="font-size:11px;"><span class="details-toggle-closed">展开</span><span class="details-toggle-open">收起</span></span></summary>
          <div class="details-body"><div id="nir-points" class="coord-list"></div></div>
        </details>

        <details id="details-gimbal">
          <summary><span>云台联调仿真（Pan/Tilt &amp; 安全余量）</span><span class="mono" style="font-size:11px;"><span class="details-toggle-closed">展开</span><span class="details-toggle-open">收起</span></span></summary>
          <div class="details-body" style="padding-top:8px;">
            <div class="metrics" style="gap:6px;">
              <div class="metric"><span>云台角 (Pan / Tilt)</span><strong id="gimbal-angles" class="mono">0.00° / 0.00°</strong></div>
              <div class="metric"><span>角速度</span><strong id="gimbal-vel" class="mono">0.0 / 0.0 °/s</strong></div>
              <div class="metric"><span>眼部安全球余量</span><strong id="gimbal-eye-clr" class="mono">— mm</strong></div>
              <div class="metric"><span>云台状态</span><strong id="gimbal-state"><span class="gimbal-badge">PARKED</span></strong></div>
            </div>
            <div class="mono" style="font-size:11px; color:var(--dim); margin-top:6px; word-break:break-all;">
              GB01 帧：<span id="gimbal-gb01">—</span>
            </div>
            <div id="gimbal-reasons" class="mono" style="font-size:11px; color:var(--muted); margin-top:4px;">—</div>
          </div>
        </details>

        <details>
          <summary><span>工程熔断与诊断详情</span><span class="mono" style="font-size:11px;"><span class="details-toggle-closed">展开</span><span class="details-toggle-open">收起</span></span></summary>
          <div class="details-body" style="padding-top:8px;">
            <div id="nir-reasons" class="mono" style="font-size:11px; color:var(--muted);">—</div>
            <div id="nir-telemetry" class="mono" style="font-size:11px; color:var(--dim); margin-top:4px;">—</div>
          </div>
        </details>
      </div>
    </aside>
  </section>

  <!-- Collapsed Engineer Tools (3D Face Scan, 3D Viewer, Offline 5-View Sim & Board Deploy) -->
  <section id="eng-page" class="eng-page">
    <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;">
      <div class="eng-tabs">
        <button class="btn btn-sub active" data-eng="scan">5 姿态 3D 重建扫描</button>
        <button class="btn btn-sub" data-eng="viewer">3D 模型查看器</button>
        <button class="btn btn-sub" data-eng="track">离线 5 视角仿真 &amp; 板端部署</button>
      </div>
      <button class="btn btn-cyan" id="btn-back-wizard">← 返回三步向导</button>
    </div>

    <div id="eng-scan" class="eng-sub active card">
      <div class="toolbar">
        <label>被试 ID：<input type="text" id="input-subject" value="me_01" /></label>
        <label>建模模式：
          <select id="select-mode">
            <option value="head_neck">完整头部+双耳+颈部（1~5视角）</option>
            <option value="face_only">快速单帧面部建模</option>
          </select>
        </label>
        <label class="toggle-pill"><input type="checkbox" id="chk-countdown" checked /> 拍前倒计时 2 秒</label>
        <button class="btn btn-rose" id="btn-scan-clear">清空扫描</button>
        <button class="btn btn-cyan" id="btn-reconstruct">开始双目 3D 建模</button>
      </div>
      <div id="scan-msg" class="notice" style="margin-top:10px;">至少拍摄「正面 0°」1 组即可生成 3D 面部；拍齐 5 个角度可完整重建双耳与颈部。</div>
      <div id="pose-grid" class="pose-grid" style="margin-top:12px;"></div>
    </div>

    <div id="eng-viewer" class="eng-sub card">
      <div class="toolbar" style="margin-bottom:10px;">
        <label>当前 3D 模型：<select id="model-select"></select></label>
        <button class="btn btn-sub" id="btn-refresh-models">刷新列表</button>
        <a id="link-fullscreen" class="btn btn-sub" href="/viewer/demo" target="_blank">新标签全屏打开</a>
      </div>
      <iframe id="viewer-frame" src="/viewer/demo" title="DualVision 3D Viewer"></iframe>
    </div>

    <div id="page-track" class="eng-sub card">
      <div class="toolbar">
        <label>模型：<select id="track-model"></select></label>
        <label>瞄准目标：
          <select id="track-target">
            <option value="neck_front">neck_front 颈前</option>
            <option value="forehead_center">forehead_center 额头</option>
            <option value="chin_menton">chin_menton 下巴</option>
            <option value="left_gonion">left_gonion 左下颌角</option>
            <option value="right_gonion">right_gonion 右下颌角</option>
            <option value="left_ear_tragus">left_ear_tragus 左耳屏</option>
            <option value="right_ear_tragus">right_ear_tragus 右耳屏</option>
            <option value="left_eye_outer">left_eye_outer 左眼外角</option>
          </select>
        </label>
        <label>后端：
          <select id="track-backend">
            <option value="auto">auto</option>
            <option value="edge-host">edge-host (C99)</option>
            <option value="python">python</option>
          </select>
        </label>
        <button class="btn btn-cyan" id="btn-track-live">抓取双目并追踪</button>
        <label>仿真视角：
          <select id="track-view">
            <option value="0">0° 正面</option>
            <option value="1">-58° 右侧</option>
            <option value="2">+58° 左侧</option>
            <option value="3">-80° 大侧颜</option>
            <option value="4">抬头颈部</option>
          </select>
        </label>
        <button class="btn btn-sub" id="btn-track-sim">运行仿真</button>
        <button class="btn btn-sub" id="btn-deploy-stage">打包部署包</button>
        <button class="btn btn-green" id="btn-deploy-ssh">一键部署到 RV1126B</button>
      </div>
      <div id="track-msg" class="notice" style="margin-top:10px;">用于研发验证单帧 5 视角追踪与 RV1126B 部署打包。</div>
      <div class="dual-mini" style="margin-top:12px;">
        <div class="cam-box"><span class="cam-tag">CAM0</span><img id="track-img-0" alt="track0"/><span class="cam-empty" id="track-empty-0">暂无画面</span></div>
        <div class="cam-box"><span class="cam-tag">CAM1</span><img id="track-img-1" alt="track1"/><span class="cam-empty" id="track-empty-1">暂无画面</span></div>
      </div>
      <div class="metrics" style="margin-top:12px; grid-template-columns:repeat(4,1fr);">
        <div class="metric"><span>眼部安全</span><strong id="track-safety">--</strong></div>
        <div class="metric"><span>云台瞄准</span><strong id="track-aim">--</strong></div>
        <div class="metric"><span>头部姿态</span><strong id="track-pose">--</strong></div>
        <div class="metric"><span>延迟 / 后端</span><strong id="track-latency">--</strong></div>
      </div>
    </div>
  </section>
</main>

<script>
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var esc = function (s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  };
  var num = function (v, d) {
    return typeof v === "number" && Number.isFinite(v) ? v.toFixed(d === undefined ? 1 : d) : "—";
  };

  async function apiGet(url, timeoutMs) {
    var ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, timeoutMs || 2500) : null;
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
    if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
    return data;
  }

  /* Constants & Anatomy */
  var TARGETS = [
    [0, "无靶区"], [1, "左法令纹"], [2, "右法令纹"],
    [3, "左嘴角"], [4, "右嘴角"], [5, "左鬓角"], [6, "右鬓角"],
    [7, "正颈"], [8, "左颈"], [9, "右颈"],
  ];
  var POINT_NAMES = [
    "左内眼角", "左外眼角", "右内眼角", "右外眼角", "鼻根", "鼻梁中点", "鼻尖", "左鼻翼", "右鼻翼",
    "左嘴角", "右嘴角", "上唇中点", "下巴尖", "左颧骨", "右颧骨",
    "左鬓角下", "左鬓角上", "右鬓角下", "右鬓角上",
    "锁骨窝", "前颈中点", "左颈上", "右颈上", "左颈肩", "右颈肩",
  ];
  var EDGES = [
    [0,1],[2,3],[0,4],[2,4],[4,5],[5,6],[6,7],[6,8],
    [7,9],[8,10],[9,11],[10,11],[9,12],[10,12],[9,13],[10,14],
    [15,16],[17,18],[19,20],[19,23],[19,24],[20,21],[20,22],[21,23],[22,24],
  ];
  var CALIB_POSES = [
    "第 1 组：将标定板正对两颗镜头，放在中央约 50 cm 处",
    "第 2 组：标定板稍微向左倾斜约 20°",
    "第 3 组：标定板稍微向右倾斜约 20°",
    "第 4 组：标定板稍微向后仰（上倾）约 20°",
    "第 5 组：标定板稍微向前倾（下俯）约 20°",
    "第 6 组：稍微靠近镜头一点（约 40 cm）正对拍摄",
    "第 7 组：稍微离远镜头一点（约 60 cm）正对拍摄",
    "第 8 组：把标定板移到画面偏左一点位置",
    "第 9 组：把标定板移到画面偏右一点位置",
    "第 10 组：任意换一个新角度完成最后一组！",
  ];
  function groupColor(i) {
    return i < 9 ? "#22d3ee" : i < 15 ? "#34d399" : i < 19 ? "#fbbf24" : "#a78bfa";
  }

  /* App State */
  var currentStep = 1;
  var engOpen = false;
  var liveRunning = false;
  var liveAttached = false;
  var liveGeneration = 0;
  var monitorTimer = null;
  var nirTimer = null;
  var nirFetching = false;
  var nirState = null;
  var nirDisplay = [[], []];
  var nirLastUpdate = 0;
  var lastFilterResetEpoch = null;
  var lastScreenPts = [new Array(25), new Array(25)];
  var canvasIdleCleared = false;
  var hoveredIdx = -1;
  var coordRowRefs = [];
  var lastCalibSig = null;
  var mjpegLastSeq = 0;
  var mjpegStallTicks = 0;
  var calibCorners = { cam0_corners: 0, cam1_corners: 0, shared_corners: 0, pts0_norm: [], pts1_norm: [] };
  var autoHoldStart = 0;
  var autoCooldownUntil = 0;
  var calibBusy = false;
  var boardPairs = 0;
  var isCalibrated = false;
  var currentTargetId = 1;
  var appState = { subjectId: "me_01", pollTimer: null };

  function applyCalibrationBadge(calibrated, calibObj, count) {
    isCalibrated = !!calibrated;
    $("hdr-calib-led").className = "led " + (isCalibrated ? "green" : "amber");
    if (isCalibrated && calibObj && calibObj.baseline_mm !== undefined) {
      $("hdr-calib").textContent = "已标定 · 基线 " + num(calibObj.baseline_mm, 2) + " mm";
    } else {
      $("hdr-calib").textContent = "未标定 (" + (count !== undefined ? count : boardPairs) + " 组)";
    }
    $("step-tab-2").classList.toggle("done", isCalibrated);
  }

  /* Step & Engineer Navigation */
  function setStep(step) {
    currentStep = step;
    engOpen = false;
    hoveredIdx = -1;
    $("wizard-shell").classList.remove("hidden");
    $("eng-page").classList.remove("active");
    $("btn-eng-toggle").classList.remove("active");
    [1, 2, 3].forEach(function (n) {
      $("step-tab-" + n).classList.toggle("active", n === step);
      $("step-panel-" + n).classList.toggle("active", n === step);
    });
    var mode = step === 2 ? "calib" : "track";
    $("corner-tag-0").style.display = step === 2 && liveRunning ? "block" : "none";
    $("corner-tag-1").style.display = step === 2 && liveRunning ? "block" : "none";
    apiPost("/api/live/mode", { mode: mode }).catch(function () {});
    if (step === 3) refreshProfileStatus();
  }

  [1, 2, 3].forEach(function (n) {
    $("step-tab-" + n).onclick = function () { setStep(n); };
  });
  $("btn-go-step2").onclick = function () { setStep(2); };
  $("btn-skip-to-3").onclick = function () { setStep(3); };
  $("btn-quick-calib").onclick = function () { setStep(2); };
  $("btn-calib-done-next").onclick = function () { setStep(3); };

  $("btn-eng-toggle").onclick = function () {
    engOpen = !engOpen;
    $("wizard-shell").classList.toggle("hidden", engOpen);
    $("eng-page").classList.toggle("active", engOpen);
    $("btn-eng-toggle").classList.toggle("active", engOpen);
  };
  $("btn-back-wizard").onclick = function () { setStep(currentStep); };

  document.querySelectorAll("[data-eng]").forEach(function (btn) {
    btn.onclick = function () {
      var tab = btn.getAttribute("data-eng");
      document.querySelectorAll("[data-eng]").forEach(function (b) {
        b.classList.toggle("active", b === btn);
      });
      ["scan", "viewer", "track"].forEach(function (k) {
        $(k === "track" ? "page-track" : "eng-" + k).classList.toggle("active", k === tab);
      });
    };
  });

  /* Layout & Mirror Controls */
  document.querySelectorAll("[data-layout]").forEach(function (btn) {
    btn.onclick = function () {
      var layout = btn.getAttribute("data-layout");
      document.querySelectorAll("[data-layout]").forEach(function (b) { b.classList.toggle("active", b === btn); });
      var grid = $("cam-grid");
      grid.className = "cam-grid" + (layout === "dual" ? "" : " " + layout);
    };
  });
  $("nir-mirror").onchange = function () {
    var m = $("nir-mirror").checked;
    $("cam-box-0").classList.toggle("mirrored", m);
    $("cam-box-1").classList.toggle("mirrored", m);
  };

  /* Target Picker (SVG + Pills) */
  function syncTargetUi(id) {
    currentTargetId = id;
    var found = TARGETS.find(function (t) { return t[0] === id; });
    $("nir-target-label").textContent = found ? found[1] : "无靶区";
    document.querySelectorAll(".target-node").forEach(function (g) {
      g.classList.toggle("active", Number(g.getAttribute("data-target")) === id);
    });
    document.querySelectorAll(".t-pill").forEach(function (p) {
      p.classList.toggle("active", Number(p.getAttribute("data-target")) === id);
    });
  }
  function sendNirConfig(patch) {
    apiPost("/api/live/nir25/config", patch).then(function (res) {
      if (res && res.config) {
        syncTargetUi(res.config.target_id);
        $("nir-spot").value = String(res.config.spot_reff_mm);
        $("nir-smoothing").value = res.config.smoothing;
      }
    }).catch(function () {});
  }
  $("nir-targets").innerHTML = TARGETS.map(function (t) {
    return '<button class="t-pill' + (t[0] === 1 ? " active" : "") + '" data-target="' + t[0] + '">' + t[1] + "</button>";
  }).join("");
  document.querySelectorAll(".t-pill, .target-node").forEach(function (el) {
    el.onclick = function () {
      var id = Number(el.getAttribute("data-target"));
      syncTargetUi(id);
      sendNirConfig({ target_id: id });
    };
  });
  $("nir-spot").onchange = function () { sendNirConfig({ spot_reff_mm: Number($("nir-spot").value) }); };
  $("nir-smoothing").onchange = function () { sendNirConfig({ smoothing: $("nir-smoothing").value }); };

  /* MJPEG Stream Management (Wait for seq > 0 + auto-reconnect) */
  function attachMjpeg() {
    var ts = Date.now();
    [0, 1].forEach(function (i) {
      var img = $("preview-img-" + i);
      img.onerror = function () {
        if (liveRunning && liveAttached) {
          setTimeout(function () {
            if (liveRunning) img.src = "/api/live/cam" + i + ".mjpg?t=" + Date.now();
          }, 600);
        }
      };
      img.src = "/api/live/cam" + i + ".mjpg?t=" + ts;
      img.style.display = "block";
      $("preview-empty-" + i).style.display = "none";
    });
    liveAttached = true;
  }
  function detachMjpeg() {
    liveAttached = false;
    [0, 1].forEach(function (i) {
      var img = $("preview-img-" + i);
      img.onerror = null;
      img.src = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";
      img.style.display = "none";
      $("preview-empty-" + i).style.display = "";
      $("corner-tag-" + i).style.display = "none";
    });
  }

  function updateLiveButtons(on) {
    liveRunning = on;
    canvasIdleCleared = false;
    var label = on ? "停止实时双摄" : "开启实时双摄";
    $("btn-live-toggle").textContent = label;
    $("btn-live-toggle").className = "btn btn-lg " + (on ? "btn-rose" : "btn-cyan");
    $("btn-top-live").textContent = on ? "停止双摄" : "开启双摄";
    $("btn-top-live").className = "btn " + (on ? "btn-rose" : "btn-cyan");
    $("live-led").className = "led " + (on ? "green" : "");
    $("step-tab-1").classList.toggle("done", on);
    if (!on) {
      detachMjpeg();
      nirState = null;
      nirDisplay = [[], []];
      lastScreenPts = [new Array(25), new Array(25)];
      hoveredIdx = -1;
      $("live-stage-text").textContent = "双摄待机";
      $("feed-stats").textContent = "— fps · 同步 — ms";
      $("chk-stream").classList.remove("ok");
      $("chk-face0").classList.remove("ok");
      $("chk-face1").classList.remove("ok");
      updateNirUi(null);
    }
  }

  async function startLive() {
    var gen = ++liveGeneration;
    updateLiveButtons(true);
    $("live-stage-text").textContent = "正在连接双摄...";
    $("live-message").className = "notice warn";
    $("live-message").innerHTML = "<strong>正在启动双摄（约 3 秒）</strong>1/3 正在安全切换板端相机通道，请稍候...";
    try {
      await apiPost("/api/live/mode", { mode: currentStep === 2 ? "calib" : "track" });
      await apiPost("/api/live/start", { max_duration_s: 3600 });
    } catch (e) {
      updateLiveButtons(false);
      $("live-message").className = "notice danger";
      $("live-message").innerHTML = "<strong>启动失败</strong>" + esc(e.message);
      return;
    }

    async function pollLiveStatus() {
      if (gen !== liveGeneration || !liveRunning) return;
      try {
        var st = await apiGet("/api/live/status");
        if (gen !== liveGeneration) return;
        if (!st.running) {
          updateLiveButtons(false);
          $("live-message").className = st.error ? "notice danger" : "notice";
          $("live-message").innerHTML = "<strong>双摄已停止</strong>" + esc(st.error || "可随时再次点击开启。");
          return;
        }
        if (st.calib_sig && st.calib_sig !== lastCalibSig) {
          lastCalibSig = st.calib_sig;
          applyCalibrationBadge(st.calibrated, st.calibration, boardPairs);
        }
        if (st.stage) $("live-stage-text").textContent = st.stage;
        if (st.cam0_native_size && st.cam0_native_size.length === 2) {
          applyCameraNamesUi({
            cam0_name: st.cam0_sensor,
            cam1_name: st.cam1_sensor,
            cam0_native_size: st.cam0_native_size,
            cam1_native_size: st.cam1_native_size,
          });
        }
        if (st.preview_seq > 0) {
          if (!liveAttached) {
            attachMjpeg();
            mjpegLastSeq = st.preview_seq;
            mjpegStallTicks = 0;
          } else if (st.preview_seq > mjpegLastSeq) {
            mjpegLastSeq = st.preview_seq;
            var img0 = $("preview-img-0");
            if (!img0.naturalWidth) {
              mjpegStallTicks++;
              if (mjpegStallTicks >= 8) {
                mjpegStallTicks = 0;
                attachMjpeg();
              }
            } else {
              mjpegStallTicks = 0;
            }
          }
          $("feed-stats").textContent = (st.pair_fps == null ? "配对 —" : num(st.pair_fps) + " 对/s") + " · 预览 " + num(st.preview_fps) + " fps · 同步 " + num(st.sync_delta_ms) + " ms";
          $("chk-stream").classList.add("ok");
          $("chk-face0").classList.toggle("ok", !!st.cam0_face_ok);
          $("chk-face1").classList.toggle("ok", !!st.cam1_face_ok);
          $("live-message").className = "notice ok";
          $("live-message").innerHTML = "<strong>双目画面已连通（接收 " + num(st.receive_fps) + " 对/s）</strong>确认左右两张画面清晰正立后，点击下方按钮进入下一步。";
          if (currentStep === 2 && st.calib_corners) {
            handleLiveCalibrationCorners(st.calib_corners);
          }
        } else if (st.stage) {
          $("live-message").innerHTML = "<strong>正在启动双摄</strong>" + esc(st.stage);
        }
      } catch (e) {
        // Keep polling gently on transient hiccup
      }
      if (gen === liveGeneration && liveRunning) {
        monitorTimer = setTimeout(pollLiveStatus, currentStep === 2 ? 220 : 400);
      }
    }
    clearTimeout(monitorTimer);
    monitorTimer = setTimeout(pollLiveStatus, 180);
  }

  async function stopLive() {
    ++liveGeneration;
    clearTimeout(monitorTimer);
    try { await apiPost("/api/live/stop", {}); } catch (e) {}
    updateLiveButtons(false);
    $("live-message").className = "notice";
    $("live-message").innerHTML = "<strong>双摄已停止</strong>板端已安全恢复待机，随时可重新开启。";
  }

  async function toggleLive() {
    if (liveRunning) await stopLive();
    else await startLive();
  }
  $("btn-live-toggle").onclick = toggleLive;
  $("btn-top-live").onclick = toggleLive;

  /* Live Calibration Guidance + Auto-Capture */
  function updateCalibrationProgress(count) {
    boardPairs = count;
    $("calib-count").textContent = String(count);
    var pct = Math.min(100, Math.round((count / 10) * 100));
    $("calib-prog-fill").style.width = pct + "%";
    $("calib-prog-fill").classList.toggle("ready", count >= 3);
    $("btn-calib-run").disabled = count < 3 || calibBusy;
    $("btn-calib-undo").disabled = count === 0 || calibBusy;
    $("btn-calib-clear").disabled = count === 0 || calibBusy;
    $("calib-pose-text").textContent = CALIB_POSES[Math.min(count, CALIB_POSES.length - 1)];
    if (count >= 8) {
      $("calib-pose-text").textContent = "已采集 " + count + " 组，数量已足够！现在可以直接点下方绿色按钮一键标定。";
    }
  }

  function handleLiveCalibrationCorners(c) {
    calibCorners = c;
    $("corner-tag-0").style.display = "block";
    $("corner-tag-1").style.display = "block";
    $("corner-tag-0").textContent = "角点 " + c.cam0_corners;
    $("corner-tag-1").textContent = "角点 " + c.cam1_corners;
    var banner = $("calib-live-banner");
    var now = performance.now();
    if (c.shared_corners >= 6) {
      banner.className = "notice ok";
      $("calib-corners").textContent = "已锁定棋盘格 · 共视 " + c.shared_corners + " 个角点 ✓";
      if ($("chk-auto-calib").checked && !calibBusy && boardPairs < 10 && now > autoCooldownUntil) {
        if (!autoHoldStart) autoHoldStart = now;
        var held = (now - autoHoldStart) / 1000;
        if (held >= 0.85) {
          autoHoldStart = 0;
          autoCooldownUntil = now + 2200;
          doCaptureCalibPose();
        } else {
          $("calib-msg").textContent = "稳住别动… " + (0.85 - held).toFixed(1) + " 秒后自动拍下第 " + (boardPairs + 1) + " 组";
        }
      } else {
        $("calib-msg").textContent = "角度良好！点下方「拍下当前角度」即可瞬时采纳。";
      }
    } else {
      autoHoldStart = 0;
      banner.className = "notice";
      $("calib-corners").textContent = "左目 " + c.cam0_corners + " · 右目 " + c.cam1_corners + " · 共视 " + c.shared_corners + "（需 ≥ 6）";
      if (c.cam0_corners >= 6 && c.cam1_corners < 6) {
        $("calib-msg").textContent = "左目已看到棋盘格，请把板子往右目视野中心微移一点。";
      } else if (c.cam1_corners >= 6 && c.cam0_corners < 6) {
        $("calib-msg").textContent = "右目已看到棋盘格，请稍微拉远一点让左目也能看全。";
      } else {
        $("calib-msg").textContent = "请将棋盘格平稳举到两颗镜头中间（距镜头约 40–60 cm）。";
      }
    }
  }

  async function doCaptureCalibPose() {
    if (calibBusy) return;
    calibBusy = true;
    $("btn-calib-cap").disabled = true;
    try {
      var res = await apiPost("/api/calib/capture", { min_shared_corners: 6, force: false });
      updateCalibrationProgress(res.board_pairs_count);
      if (res.accepted) {
        ["cam-box-0", "cam-box-1"].forEach(function (id) {
          $(id).classList.add("flash");
          setTimeout(function () { $(id).classList.remove("flash"); }, 320);
        });
        $("calib-live-banner").className = "notice ok";
        $("calib-corners").textContent = "已成功拍下第 " + res.board_pairs_count + " 组 ✓";
        $("calib-msg").textContent = "换下一个新角度继续，满 8~10 组后即可一键计算标定。";
      } else {
        $("calib-live-banner").className = "notice warn";
        $("calib-msg").textContent = res.message;
      }
    } catch (e) {
      $("calib-live-banner").className = "notice danger";
      $("calib-msg").textContent = "采图失败：" + e.message;
    } finally {
      calibBusy = false;
      $("btn-calib-cap").disabled = false;
      updateCalibrationProgress(boardPairs);
    }
  }
  $("btn-calib-cap").onclick = doCaptureCalibPose;

  $("btn-calib-undo").onclick = async function () {
    var r = await apiPost("/api/calib/reset", { last_only: true });
    updateCalibrationProgress(r.board_pairs_count);
  };
  $("btn-calib-clear").onclick = async function () {
    var r = await apiPost("/api/calib/reset", { last_only: false });
    updateCalibrationProgress(r.board_pairs_count);
    $("calib-msg").textContent = "已清空标定图，可重新开始采集。";
  };
  /* Step 2 Board Size Preset */
  function getSelectedBoardScale() {
    var preset = $("calib-board-preset").value;
    var sq = preset === "custom" ? Number($("calib-square-mm").value) : Number(preset);
    if (!Number.isFinite(sq) || sq <= 0) sq = 35.0;
    var mk = Number((sq * 26.0 / 35.0).toFixed(4));
    return { square_mm: sq, marker_mm: mk };
  }
  function updateCustomMarkerHint() {
    var sq = Number($("calib-square-mm").value);
    if (Number.isFinite(sq) && sq > 0) {
      $("calib-marker-hint").textContent = "码 " + (sq * 26.0 / 35.0).toFixed(2) + " mm";
    } else {
      $("calib-marker-hint").textContent = "请输入有效格宽";
    }
  }
  $("calib-board-preset").onchange = function () {
    var isCustom = $("calib-board-preset").value === "custom";
    $("calib-custom-wrap").classList.toggle("show", isCustom);
    if (!isCustom) {
      $("calib-square-mm").value = $("calib-board-preset").value;
    }
    updateCustomMarkerHint();
  };
  $("calib-square-mm").oninput = updateCustomMarkerHint;

  $("btn-calib-run").onclick = async function () {
    calibBusy = true;
    $("btn-calib-run").disabled = true;
    $("calib-live-banner").className = "notice warn";
    $("calib-corners").textContent = "正在计算双目几何标定...";
    $("calib-msg").textContent = "请稍候 2~3 秒（无需关闭实时画面）";
    try {
      var scale = getSelectedBoardScale();
      var res = await apiPost("/api/calib/run", scale);
      applyCalibrationBadge(true, res, boardPairs);
      var bl = Number(res.baseline_mm);
      var rms = Number(res.stereo_rms_px);
      if (Number.isFinite(bl) && bl >= 25 && bl <= 75 && Number.isFinite(rms) && rms <= 1.5) {
        $("calib-live-banner").className = "notice ok";
        $("calib-corners").textContent = "标定通过 ✓ · 基线 " + num(bl, 2) + " mm · 误差 " + num(rms, 2) + " px";
        $("calib-msg").textContent = "已热加载到 3D 追踪引擎（格宽 " + num(res.square_mm || scale.square_mm, 2) + " mm）。";
      } else {
        $("calib-live-banner").className = "notice warn";
        $("calib-corners").textContent = "标定已保存 · 基线数值异常警告";
        $("calib-msg").textContent = "测得基线 " + num(bl, 2) + " mm 偏离正常双目间距（35–60 mm），请核对上方标定板格宽后重新点「一键计算」（无需重拍）";
      }
      $("btn-calib-done-next").style.display = "inline-flex";
    } catch (e) {
      $("calib-live-banner").className = "notice danger";
      $("calib-corners").textContent = "标定计算未通过";
      $("calib-msg").textContent = e.message + "（建议再补拍 2~3 组不同倾斜角度的标定板）";
    } finally {
      calibBusy = false;
      updateCalibrationProgress(boardPairs);
    }
  };

  /* Wave 3 & V2: Step 3 Guided Multi-View 3D Profile + FaceID Auto-Recognition */
  var enrollPollTimer = null;
  var enrollActive = false;
  var enrollFinishing = false;
  var lastProfileStatus = null;
  var faceidAutoEnabled = true;

  function renderFaceIdBadge(faceid, autoOn) {
    var badge = $("faceid-hud-badge");
    var lbl = $("faceid-auto-label");
    var chk = $("chk-faceid-auto");
    if (typeof autoOn === "boolean") {
      faceidAutoEnabled = autoOn;
      chk.checked = autoOn;
      lbl.textContent = autoOn ? "自动刷脸认人：开启" : "自动刷脸认人：已暂停";
    }
    var fi = faceid || {};
    var matchedId = fi.matched_subject_id || fi.subject_id || null;
    if (matchedId && (fi.status === "matched" || fi.recognized === true || fi.confidence !== undefined && fi.confidence !== null)) {
      var rawConf = Number(fi.confidence);
      var pct = Number.isFinite(rawConf) ? Math.round(rawConf <= 1 ? rawConf * 100 : rawConf) : 0;
      badge.className = "faceid-badge ok";
      badge.textContent = "刷脸已识别：" + matchedId + "（置信 " + pct + "% · 3D 头模已生效）";
    } else if (fi.status === "unknown" || fi.status === "new_face" || fi.unknown_face === true) {
      badge.className = "faceid-badge warn";
      badge.textContent = "检测到新面孔 · 已切回通用安全锁（可新建档案）";
    } else if (!faceidAutoEnabled) {
      badge.className = "faceid-badge";
      badge.textContent = "自动刷脸认人：已暂停";
    } else {
      badge.className = "faceid-badge";
      badge.textContent = "等待刷脸识别";
    }
  }

  function renderUserSwitcher(profiles, activeId) {
    var wrap = $("profile-user-switcher");
    var list = Array.isArray(profiles) ? profiles : [];
    var html = list.map(function (p) {
      var sid = p.subject_id || "";
      var activeCls = sid && sid === activeId ? " active" : "";
      return '<button class="user-pill' + activeCls + '" data-select-user="' + esc(sid) + '">' + esc(sid) + "</button>";
    }).join("");
    html += '<button class="user-pill add-new" id="btn-profile-add-new">+ 新建用户档案</button>';
    wrap.innerHTML = html;
    wrap.querySelectorAll("[data-select-user]").forEach(function (btn) {
      btn.onclick = async function () {
        var targetSid = btn.getAttribute("data-select-user");
        if (!targetSid) return;
        var msg = $("profile-msg");
        try {
          var res = await apiPost("/api/profile/select", { subject_id: targetSid });
          renderProfileCard(res);
          msg.style.display = "block";
          msg.style.color = "var(--green)";
          msg.textContent = "已切换档案：" + targetSid + "（3D 头模已热加载）";
        } catch (e) {
          msg.style.display = "block";
          msg.style.color = "var(--rose)";
          msg.textContent = "切换档案失败：" + e.message;
        }
      };
    });
    var addBtn = $("btn-profile-add-new");
    if (addBtn) {
      addBtn.onclick = function () {
        stopEnrollPolling();
        enrollActive = false;
        var nextNum = list.length + 1;
        var suggested = "user_" + (nextNum < 10 ? "0" + nextNum : String(nextNum));
        $("profile-subject-input").value = suggested;
        $("profile-empty-view").style.display = "block";
        $("profile-wizard-view").style.display = "none";
        $("profile-enrolled-view").style.display = "none";
        $("profile-subject-input").focus();
      };
    }
  }

  function renderEnrollWizard(es) {
    var bins = (es && es.bins) || {};
    var curBin = es ? es.current_bin : null;
    ["front", "left", "right", "up", "down"].forEach(function (b) {
      var info = bins[b] || { count: 0, target: (b === "up" || b === "down" ? 2 : 3), filled: false };
      var cntEl = $("bin-cnt-" + b);
      if (cntEl) cntEl.textContent = info.filled ? (info.count + "/" + info.target + " ✓") : (info.count + "/" + info.target);
      var pill = document.querySelector('#enroll-bins .enroll-bin-pill[data-bin="' + b + '"]');
      if (pill) {
        pill.classList.toggle("filled", !!info.filled);
        pill.classList.toggle("active", !info.filled && curBin === b);
      }
    });
    var lp = (es && es.live_pose) || {};
    var yawTxt = typeof lp.yaw_deg === "number" ? num(lp.yaw_deg, 1) : "—";
    var pitchTxt = typeof lp.pitch_deg === "number" ? num(lp.pitch_deg, 1) : "—";
    $("enroll-pose-readout").textContent = "偏航 " + yawTxt + "° / 俯仰 " + pitchTxt + "°";
    if (es && es.next_hint) {
      $("enroll-hint").textContent = es.next_hint;
    }
    $("btn-enroll-early-finish").disabled = !(es && es.can_finish_early) || enrollFinishing;
  }

  function renderProfileCard(st) {
    if (st) lastProfileStatus = st;
    var card = $("profile-card");
    var emptyView = $("profile-empty-view");
    var wizardView = $("profile-wizard-view");
    var enrolledView = $("profile-enrolled-view");
    var meta = $("profile-meta");
    var chip = $("profile-chip");
    var btnReenroll = $("btn-profile-reenroll");
    var viewerLink = $("btn-profile-viewer");

    if (st) {
      renderFaceIdBadge(st.faceid, typeof st.auto_recognize === "boolean" ? st.auto_recognize : undefined);
      renderUserSwitcher(st.profiles || [], st.subject_id || null);
    }

    if (enrollActive) {
      card.classList.remove("enrolled");
      card.classList.remove("warn");
      emptyView.style.display = "none";
      enrolledView.style.display = "none";
      wizardView.style.display = "flex";
      meta.textContent = "多视角扫描中";
      if (st && st.enroll_session && st.enroll_session.active) {
        renderEnrollWizard(st.enroll_session);
      }
      return;
    }

    wizardView.style.display = "none";
    if (st && st.enrolled && st.subject_id) {
      var needsReenroll = !!st.needs_reenroll;
      card.classList.toggle("enrolled", !needsReenroll);
      card.classList.toggle("warn", needsReenroll);
      chip.classList.toggle("warn", needsReenroll);
      emptyView.style.display = "none";
      enrolledView.style.display = "flex";
      var binsFilled = typeof st.bins_filled === "number" ? st.bins_filled : 1;
      var rmseNum = typeof st.fit_rmse_px === "number" ? num(st.fit_rmse_px, 2) : "—";
      var yawNum = typeof st.max_yaw_deg === "number" ? num(st.max_yaw_deg, 0) : "—";
      if (needsReenroll) {
        if (st.reenroll_reason === "calibration_changed") {
          chip.textContent = "已记住：" + st.subject_id + "（双目标定已更新，建议重录）";
        } else {
          chip.textContent = "已记住：" + st.subject_id + "（旧版 3D 档案，建议升级）";
        }
        btnReenroll.className = "btn btn-cyan";
        btnReenroll.style.flex = "1";
        btnReenroll.style.padding = "6px 10px";
        btnReenroll.style.fontSize = "12px";
        btnReenroll.textContent = "重新录入（新版 2D 精修）";
      } else {
        chip.textContent = "已建档：" + st.subject_id + " · 视角 " + binsFilled + "/5 · 重投影 " + rmseNum + " px · 侧脸可用 ±" + yawNum + "°";
        btnReenroll.className = "btn-ghost";
        btnReenroll.style.flex = "1";
        btnReenroll.style.padding = "";
        btnReenroll.style.fontSize = "";
        btnReenroll.textContent = "重新录入";
      }
      $("profile-subject-input").value = st.subject_id;
      var rmseTxt = typeof st.fit_rmse_px === "number" ? (" · " + num(st.fit_rmse_px, 2) + " px") : "";
      var spreadTxt = typeof st.intra_spread_mm === "number" ? (" · 离散 " + num(st.intra_spread_mm, 2) + " mm") : "";
      meta.textContent = (st.method === "legacy_3d_median" ? "旧版 3D" : "多视角 2D 精修") + rmseTxt + spreadTxt;
      if (st.viewer_url) {
        viewerLink.href = st.viewer_url;
        viewerLink.style.display = "inline-block";
      } else {
        viewerLink.style.display = "none";
      }
    } else {
      card.classList.remove("enrolled");
      card.classList.remove("warn");
      chip.classList.remove("warn");
      emptyView.style.display = "block";
      enrolledView.style.display = "none";
      meta.textContent = "通用模板";
      viewerLink.style.display = "none";
    }
  }

  function stopEnrollPolling() {
    if (enrollPollTimer) {
      clearInterval(enrollPollTimer);
      enrollPollTimer = null;
    }
  }

  async function finishEnrollWizard(forcePartial) {
    if (enrollFinishing) return;
    enrollFinishing = true;
    stopEnrollPolling();
    var msg = $("profile-msg");
    msg.style.display = "block";
    msg.style.color = "var(--cyan)";
    msg.textContent = "正在运行多视角 2D-BA 联合优化与热加载…";
    $("btn-enroll-early-finish").disabled = true;
    try {
      var res = await apiPost("/api/profile/enroll/finish", { force_partial: !!forcePartial });
      enrollActive = false;
      renderProfileCard(res);
      msg.style.color = "var(--green)";
      msg.textContent = res.summary_text || ("已建档：" + res.subject_id + " ✓（已热加载生效）");
    } catch (e) {
      enrollActive = false;
      renderProfileCard(lastProfileStatus);
      msg.style.color = "var(--rose)";
      msg.textContent = "生成档案失败：" + e.message;
    } finally {
      enrollFinishing = false;
    }
  }

  async function cancelEnrollWizard() {
    stopEnrollPolling();
    enrollActive = false;
    enrollFinishing = false;
    try {
      await apiPost("/api/profile/enroll/cancel", {});
    } catch (e) {}
    var msg = $("profile-msg");
    msg.style.display = "block";
    msg.style.color = "var(--muted)";
    msg.textContent = "已取消多视角录入。";
    await refreshProfileStatus();
  }

  async function startEnrollWizard() {
    var sid = ($("profile-subject-input").value || "").trim() || "me_01";
    var msg = $("profile-msg");
    msg.style.display = "block";
    msg.style.color = "var(--cyan)";
    msg.textContent = "正在启动多视角 3D 扫描向导…";
    try {
      var res = await apiPost("/api/profile/enroll/start", { subject_id: sid, timeout_s: 30.0 });
      enrollActive = true;
      enrollFinishing = false;
      $("enroll-wizard-title").textContent = "多视角 3D 扫描：" + res.subject_id;
      renderProfileCard(lastProfileStatus);
      renderEnrollWizard(res);
      msg.textContent = "请按提示缓慢转动头部，系统会自动采集 5 个视角。";
      stopEnrollPolling();
      enrollPollTimer = setInterval(async function () {
        if (!enrollActive || enrollFinishing) return;
        try {
          var es = await apiGet("/api/profile/enroll/status", 2000);
          renderEnrollWizard(es);
          if (es.auto_ready) {
            await finishEnrollWizard(false);
          } else if (es.status === "timeout" || es.status === "error") {
            stopEnrollPolling();
            enrollActive = false;
            msg.style.color = "var(--rose)";
            msg.textContent = es.error || "采集超时，请重试。";
            renderProfileCard(lastProfileStatus);
          }
        } catch (e) {}
      }, 200);
    } catch (e) {
      msg.style.color = "var(--rose)";
      msg.textContent = "启动录入失败：" + e.message;
    }
  }

  async function refreshProfileStatus() {
    try {
      var st = await apiGet("/api/profile/status");
      if (st && st.enroll_session && st.enroll_session.active) {
        enrollActive = true;
      }
      renderProfileCard(st);
    } catch (e) {}
  }

  $("btn-profile-enroll").onclick = startEnrollWizard;
  $("btn-profile-reenroll").onclick = startEnrollWizard;
  $("btn-enroll-early-finish").onclick = function () { finishEnrollWizard(false); };
  $("btn-enroll-cancel").onclick = cancelEnrollWizard;
  $("chk-faceid-auto").onchange = async function () {
    var on = !!$("chk-faceid-auto").checked;
    try {
      var res = await apiPost("/api/profile/faceid", { auto_recognize: on });
      renderFaceIdBadge(res.faceid, res.auto_recognize);
    } catch (e) {
      $("chk-faceid-auto").checked = !on;
    }
  };
  $("btn-profile-clear").onclick = async function () {
    var msg = $("profile-msg");
    try {
      var res = await apiPost("/api/profile/clear", {});
      enrollActive = false;
      stopEnrollPolling();
      renderProfileCard(res);
      msg.style.display = "block";
      msg.style.color = "var(--muted)";
      msg.textContent = "已切回通用模板。";
    } catch (e) {
      msg.style.display = "block";
      msg.style.color = "var(--rose)";
      msg.textContent = "切换失败：" + e.message;
    }
  };

  /* Build 25-point coordinate drawer DOM ONCE (zero 10Hz DOM thrash, no stuck hover) */
  function initCoordRows() {
    var container = $("nir-points");
    container.innerHTML = "";
    coordRowRefs = [];
    for (var i = 0; i < 25; i++) {
      var row = document.createElement("div");
      row.className = "coord-row";
      row.setAttribute("data-pidx", String(i));
      var idSpan = document.createElement("span");
      idSpan.className = "mono";
      idSpan.style.color = groupColor(i);
      idSpan.style.fontWeight = "700";
      idSpan.textContent = "P" + i;
      var nameSpan = document.createElement("span");
      nameSpan.textContent = POINT_NAMES[i];
      var srcSpan = document.createElement("span");
      srcSpan.style.color = "var(--dim)";
      srcSpan.textContent = "仅2D";
      var xyzSpan = document.createElement("span");
      xyzSpan.className = "mono";
      xyzSpan.style.textAlign = "right";
      xyzSpan.textContent = "—";
      row.appendChild(idSpan);
      row.appendChild(nameSpan);
      row.appendChild(srcSpan);
      row.appendChild(xyzSpan);
      container.appendChild(row);
      coordRowRefs.push({ srcEl: srcSpan, xyzEl: xyzSpan });
    }
    container.addEventListener("mouseover", function (e) {
      var row = e.target && e.target.closest ? e.target.closest(".coord-row") : null;
      if (row) hoveredIdx = Number(row.getAttribute("data-pidx"));
    });
    container.addEventListener("mouseleave", function () {
      hoveredIdx = -1;
    });
    $("details-coords").addEventListener("toggle", function () {
      if (!$("details-coords").open) hoveredIdx = -1;
    });
    $("details-gimbal").addEventListener("toggle", function () {
      if (!$("details-gimbal").open) return;
      if (nirState && nirState.gimbal) {
        updateGimbalUi(nirState.gimbal);
      } else {
        apiGet("/api/live/gimbal", 2500).then(function (g) {
          if (g) updateGimbalUi(g);
        }).catch(function () {});
      }
    });
  }
  initCoordRows();

  function updateGimbalUi(g) {
    if (!g) return;
    $("gimbal-angles").textContent = num(g.pan_deg, 2) + "° / " + num(g.tilt_deg, 2) + "°";
    $("gimbal-vel").textContent = num(g.pan_vel_deg_s, 1) + " / " + num(g.tilt_vel_deg_s, 1) + " °/s";
    $("gimbal-eye-clr").textContent = (g.min_eye_clearance_mm !== null && g.min_eye_clearance_mm !== undefined)
      ? (num(g.min_eye_clearance_mm, 1) + " mm")
      : "— mm";
    var st = String(g.state || "PARKED");
    var cls = st === "HOLD_FROZEN" ? "hold" : (st === "TRACKING_BLANKED" ? "blanked" : (st === "TRACKING_ARMED" ? "armed" : ""));
    $("gimbal-state").innerHTML = '<span class="gimbal-badge ' + cls + '">' + esc(st) + "</span>";
    $("gimbal-gb01").textContent = g.gb01_hex || "—";
    var rs = g.blank_reasons || [];
    $("gimbal-reasons").textContent = rs.length ? rs.join(" · ") : "NONE";
  }

  /* Step 3: Live NIR25 Telemetry & PRD v1.0 10-Priority Honest Status Card */
  function updatePoseHud(state) {
    var poseEl = $("hud-pose-badge");
    var modeEl = $("hud-track-mode");
    if (!state || !state.seq || state._telemetry_lost) {
      poseEl.textContent = "偏航 —° / 俯仰 —°";
      modeEl.className = "hud-pill";
      modeEl.textContent = "全脸 3D 锁头";
      return;
    }
    var hp = state.head_pose || {};
    var s = state.safety || {};
    var yTxt = typeof hp.yaw_deg === "number" && Number.isFinite(hp.yaw_deg) ? num(hp.yaw_deg, 1) : "—";
    var pTxt = typeof hp.pitch_deg === "number" && Number.isFinite(hp.pitch_deg) ? num(hp.pitch_deg, 1) : "—";
    poseEl.textContent = "偏航 " + yTxt + "° / 俯仰 " + pTxt + "°";
    var isProfileWide = (hp.pose_mode === "PROFILE_WIDE_YAW") || (((s.guidance_flags || 0) & 2) !== 0);
    if (isProfileWide) {
      modeEl.className = "hud-pill amber";
      modeEl.textContent = "侧脸半脸 3D 锁头 · 安全球已扩大裕量";
    } else {
      modeEl.className = "hud-pill cyan";
      modeEl.textContent = "全脸 3D 锁头";
    }
  }

  function updateNirUi(state) {
    var card = $("nir-status-card");
    updatePoseHud(state);
    if (state && state.faceid) {
      renderFaceIdBadge(state.faceid);
    }
    if (state && state._telemetry_lost) {
      card.className = "notice danger";
      $("nir-gate").textContent = "遥测中断 · 状态未知";
      $("nir-human-reason").textContent = "超过 1.5 秒未收到追踪遥测数据，已按安全断光处理，正在尝试恢复连接…";
      updateGimbalUi({ pan_deg: 0, tilt_deg: 0, pan_vel_deg_s: 0, tilt_vel_deg_s: 0, min_eye_clearance_mm: null, state: "PARKED", gb01_hex: "—", blank_reasons: ["TELEMETRY_LOST"] });
      return;
    }
    if (state && state.error) {
      card.className = "notice danger";
      $("nir-gate").textContent = "追踪引擎异常 · 已锁定出光";
      $("nir-human-reason").textContent = String(state.error);
      $("btn-quick-calib").style.display = "none";
      return;
    }
    if (!state || !state.seq) {
      card.className = "notice";
      $("nir-gate").textContent = liveRunning ? "等待人脸进入双目画面" : "双摄未开启";
      $("nir-human-reason").textContent = liveRunning ? "请正对两颗摄像头（约 50 cm）坐好。" : "点击顶部「开启双摄」即可开始实时 25 点追踪。";
      $("btn-quick-calib").style.display = !isCalibrated ? "inline-flex" : "none";
      $("m-fps").textContent = "— / —";
      $("m-common").textContent = "0 / 19";
      $("m-rmse").textContent = "— px";
      $("m-safe").textContent = "—";
      $("nir-reasons").textContent = "—";
      $("nir-telemetry").textContent = "—";
      if (state && state.gimbal) updateGimbalUi(state.gimbal);
      return;
    }
    var s = state.safety || {};
    var reasons = s.cutoff_reasons_list || [];
    var hasReason = function (r) { return reasons.indexOf(r) >= 0; };
    var isPreview = state.calibration_mode === "nominal_preview";
    var tState = state.tracking_state || "LOCKED";
    var occReason = state.occlusion_reason || null;
    var reacq = state.reacquire_progress || { clean_frames: 0, required_frames: 5 };
    var commonCount = Number(s.skull_common_count || 0);
    var targetInvalid = currentTargetId > 0 && state.target && state.target.valid === false;
    $("btn-quick-calib").style.display = isPreview ? "inline-flex" : "none";

    if (hasReason("EYE_SPHERE_INTRUSION")) {
      card.className = "notice danger";
      $("nir-gate").textContent = "眼部安全保护已触发 · 断光锁定";
      $("nir-human-reason").textContent = "光轴接近眼部保护球，系统已立即切断出光许可。";
    } else if (tState === "OCCLUDED_SAFE_STOP" && occReason === "DETECTOR_SOURCE_SWITCH") {
      card.className = "notice danger";
      $("nir-gate").textContent = "检测到识别源异常切换 · 已停光锁定";
      $("nir-human-reason").textContent = "面部特征突然中断，为防止骨架乱跳已立即停光保护。请移开遮挡物并正对镜头。";
    } else if (tState === "OCCLUDED_SAFE_STOP" && occReason === "TRACKING_JUMP_REJECTED") {
      card.className = "notice danger";
      $("nir-gate").textContent = "检测到位置突变 · 已停光防跳保护";
      $("nir-human-reason").textContent = "关键点出现异常跳变或形变，已拒绝追踪并锁定光斑。请移开异物并保持头部稳定。";
    } else if (tState === "OCCLUDED_SAFE_STOP") {
      card.className = "notice danger";
      $("nir-gate").textContent = "检测到遮挡，已暂停追踪与出光";
      if (state.cam0_occluded && state.cam1_occluded) {
        $("nir-human-reason").textContent = "检测到手部或物体遮挡面部/双侧镜头，已立即停光。请移开遮挡物并正对镜头。";
      } else if (state.cam0_occluded) {
        $("nir-human-reason").textContent = "检测到左侧镜头（CAM0）视野被遮挡，已立即停光保护。请移开镜头前遮挡物。";
      } else if (state.cam1_occluded) {
        $("nir-human-reason").textContent = "检测到右侧镜头（CAM1）视野被遮挡，已立即停光保护。请移开镜头前遮挡物。";
      } else {
        $("nir-human-reason").textContent = "检测到面部或镜头遮挡，已立即停光保护。请移开遮挡物并正对镜头。";
      }
    } else if (tState === "TRANSIENT_HOLD") {
      card.className = "notice warn";
      $("nir-gate").textContent = "信号波动 · 已暂停出光保护";
      $("nir-human-reason").textContent = "检测到画面瞬时异常，已暂停出光并冻结位姿，正在确认画面稳定性…";
    } else if (tState === "REACQUIRING" && (reacq.clean_frames || 0) > 0) {
      card.className = "notice info";
      $("nir-gate").textContent = "正在稳定锁定 3D（" + (reacq.clean_frames || 0) + "/" + (reacq.required_frames || 5) + "）";
      $("nir-human-reason").textContent = "2D 人脸追踪正常，保持头部微稳，连续确认后将自动解锁 3D 靶点与眼部安全球。";
    } else if (occReason === "STEEP_PROFILE_TURN" || (tState === "LOCKED" && (s.guidance_flags & 1))) {
      card.className = "notice warn";
      $("nir-gate").textContent = "请回正头部（侧脸角度过大）";
      $("nir-human-reason").textContent = "当前侧脸/入射角过大" + (s.incidence_deg !== null && s.incidence_deg !== undefined ? ("（" + num(s.incidence_deg, 1) + "°）") : "") + "，请微微回正头部使照射区正对镜头。";
    } else if (isPreview) {
      card.className = "notice warn";
      $("nir-gate").textContent = "2D 追踪预览中（安全锁已开启）";
      $("nir-human-reason").textContent = "当前未加载双目标定，仅展示 2D 跟随。完成第 2 步扫标定板即可解锁 3D 与眼部安全球。";
    } else if (hasReason("REPROJ_RMSE_TOO_HIGH")) {
      card.className = "notice warn";
      $("nir-gate").textContent = "3D 拟合误差 " + num(s.reproj_rmse_px, 2) + " px（门限 4.0 px）· 出光锁定";
      $("nir-human-reason").textContent = "当前重投影误差超过安全门限，已禁止出光。建议保持正对镜头或在上方录入个人 3D 人脸档案。";
    } else if (commonCount < 4 && state.cam0_face_ok && state.cam1_face_ok) {
      card.className = "notice warn";
      $("nir-gate").textContent = "2D 人脸追踪中 · 等待双目 3D 对齐（" + commonCount + "/19）";
      $("nir-human-reason").textContent = "两路镜头均已清晰识别 2D 人脸，但当前区域双目 3D 共视点不足。请微微后坐让整张脸（含额头与双眼）完整位于两路画面中央。";
    } else if (
      hasReason("INVALID_SKULL_FIT") || hasReason("INVALID_INPUT") ||
      hasReason("NONFINITE_INPUT") || hasReason("INVALID_TIMESTAMP") ||
      s.calibration_valid === false || tState === "WAITING"
    ) {
      card.className = "notice warn";
      $("nir-gate").textContent = "3D 位姿解算未就绪 · 出光锁定";
      $("nir-human-reason").textContent = "当前头骨 3D 拟合尚未通过校验，请保持面部完整位于双目画面中央。";
    } else if (hasReason("TARGET_UNAVAILABLE") || targetInvalid) {
      card.className = "notice warn";
      $("nir-gate").textContent = "当前靶区 3D 点未凑齐 · 暂不可瞄准";
      $("nir-human-reason").textContent = "所选部位（如颈部/鬓角）当前缺少足够的双目 3D 支撑点，已自动隐藏靶区准星并锁定出光。";
    } else if (s.eye_safe_radius_mm === null || s.eye_safe_radius_mm === undefined) {
      card.className = "notice warn";
      $("nir-gate").textContent = "眼部安全球未锁定 · 出光锁定";
      $("nir-human-reason").textContent = "尚未计算出有效眼部保护球半径，系统已保持出光锁定。";
    } else if (commonCount < 8) {
      card.className = "notice warn";
      $("nir-gate").textContent = "3D 追踪中 · 共视点不足武装门槛（" + commonCount + "/19）";
      $("nir-human-reason").textContent = "当前头骨共视点少于 8 个，满足诊断观测但不满足出光许可条件，请正对镜头。";
    } else {
      card.className = "notice ok";
      $("nir-gate").textContent = "3D 追踪达标 · 安全互锁待机";
      $("nir-human-reason").textContent = "已实时锁定 " + commonCount + "/19 头骨共视点与眼部安全球（Studio 诊断模式保持软件互锁待机）。";
    }

    $("m-fps").textContent = num(state.fps, 0) + " / " + num(state.track_fps, 0) + " fps";
    $("m-common").textContent = commonCount + " / 19";
    $("m-rmse").textContent = s.reproj_rmse_px !== null && s.reproj_rmse_px !== undefined ? (num(s.reproj_rmse_px, 2) + " px") : "— px";
    $("m-safe").textContent = (s.eye_safe_radius_mm ? (num(s.eye_safe_radius_mm, 0) + " mm") : "—") + " / " + (s.incidence_deg !== null && s.incidence_deg !== undefined ? (num(s.incidence_deg, 1) + "°") : "—");
    $("nir-reasons").textContent = reasons.length ? reasons.join(" · ") : "NONE";
    $("nir-telemetry").textContent = "状态 " + tState + " · 延迟 " + num(state.latency_ms) + " ms · 同步 " + num(state.sync_delta_ms) + " ms · 头速 " + num(s.head_speed_mm_s) + " mm/s";

    // Update 25-row DOM table in place (zero DOM destruction) when opened
    if ($("details-coords").open && coordRowRefs.length === 25) {
      var pts = state.points_mm || [];
      for (var i = 0; i < 25; i++) {
        var p = pts[i];
        var ref = coordRowRefs[i];
        ref.srcEl.textContent = p ? (p.source === "TRIANGULATED" ? "实测3D" : "模板回填") : "仅2D";
        ref.xyzEl.textContent = p && p.xyz_cam0_mm ? p.xyz_cam0_mm.map(function (v) { return num(v, 1); }).join(", ") : "—";
      }
    }
    if ($("details-gimbal").open && state.gimbal) {
      updateGimbalUi(state.gimbal);
    }
  }

  /* Throttled 10 Hz NIR25 polling + Telemetry-Loss Watchdog */
  nirTimer = setInterval(async function () {
    if (!liveRunning || currentStep === 2 || engOpen) return;
    if (nirFetching) {
      if (nirLastUpdate > 0 && performance.now() - nirLastUpdate > 1500) {
        updateNirUi({ _telemetry_lost: true });
      }
      return;
    }
    nirFetching = true;
    try {
      var st = await apiGet("/api/live/nir25", 2500);
      if (liveRunning) {
        nirState = st;
        nirLastUpdate = performance.now();
        updateNirUi(st);
      }
    } catch (e) {
      if (liveRunning && nirLastUpdate > 0 && performance.now() - nirLastUpdate > 1500) {
        updateNirUi({ _telemetry_lost: true });
      }
    } finally {
      nirFetching = false;
    }
  }, 100);

  /* Direct Canvas Hover Hit-Testing (within 14 px) */
  [0, 1].forEach(function (v) {
    var cv = $("nir-canvas-" + v);
    cv.addEventListener("pointermove", function (ev) {
      if (!liveRunning || currentStep === 2 || engOpen) return;
      var rect = cv.getBoundingClientRect();
      var mx = ev.clientX - rect.left;
      var my = ev.clientY - rect.top;
      var pts = lastScreenPts[v];
      var bestIdx = -1;
      var bestD2 = 14 * 14;
      for (var i = 0; i < 25; i++) {
        var p = pts[i];
        if (!p) continue;
        var dx = p[0] - mx, dy = p[1] - my;
        var d2 = dx * dx + dy * dy;
        if (d2 <= bestD2) {
          bestD2 = d2;
          bestIdx = i;
        }
      }
      hoveredIdx = bestIdx;
    });
    cv.addEventListener("pointerleave", function () {
      hoveredIdx = -1;
    });
  });

  /* 60fps HiDPI Canvas Renderer (PRD v1.0 Anti-Jump + Adaptive Labels + Idle Short-Circuit) */
  var lastDraw = 0;
  function renderLoop(now) {
    requestAnimationFrame(renderLoop);
    if (document.hidden || engOpen) return;
    if (!liveRunning && canvasIdleCleared) return;
    var dt = Math.max(1, now - lastDraw);
    lastDraw = now;
    var alpha = 1 - Math.exp(-dt / 26);
    var mirror = $("nir-mirror").checked;
    var showLabels = $("nir-labels").checked;

    if (nirState && nirState.filter_reset_epoch !== undefined && nirState.filter_reset_epoch !== lastFilterResetEpoch) {
      nirDisplay = [[], []];
      lastFilterResetEpoch = nirState.filter_reset_epoch;
    }

    var clearedAll = !liveRunning;
    for (var view = 0; view < 2; view++) {
      var canvas = $("nir-canvas-" + view);
      var img = $("preview-img-" + view);
      var w = canvas.clientWidth, h = canvas.clientHeight;
      if (!w || !h) continue;
      var dpr = window.devicePixelRatio || 1;
      var cw = Math.round(w * dpr), ch = Math.round(h * dpr);
      if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
      var ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      lastScreenPts[view] = new Array(25);
      if (!liveRunning || !img.naturalWidth) { nirDisplay[view] = []; continue; }

      // Compute exact letterboxed image rect inside canvas
      var scale = Math.min(w / img.naturalWidth, h / img.naturalHeight);
      var rw = img.naturalWidth * scale, rh = img.naturalHeight * scale;
      var ox = (w - rw) / 2, oy = (h - rh) / 2;
      var toPx = function (u, v) { return [ox + (mirror ? 1 - u : u) * rw, oy + v * rh]; };

      // Step 2: Draw real-time ChArUco green corners!
      if (currentStep === 2) {
        var cpts = view === 0 ? calibCorners.pts0_norm : calibCorners.pts1_norm;
        if (cpts && cpts.length) {
          ctx.fillStyle = "#34d399";
          ctx.strokeStyle = "#020617";
          ctx.lineWidth = 1.5;
          for (var k = 0; k < cpts.length; k++) {
            var cp = toPx(cpts[k][0], cpts[k][1]);
            ctx.beginPath();
            ctx.arc(cp[0], cp[1], 4.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
        continue;
      }

      // Step 1 & Step 3: Draw 25-pt landmarks, eye safety spheres, target normal
      if (!nirState || now - nirLastUpdate > 1500) continue;
      var ov = view === 0 ? nirState.cam0_overlay : nirState.cam1_overlay;
      if (!ov) continue;
      var renderMode = ov.render_mode || "LIVE";
      var tState = nirState.tracking_state || "LOCKED";
      var safety = nirState.safety || {};

      // BLANK mode: 0 dots, 0 lines, 0 target, 0 eye spheres (+ accurate dark-pill badge on active stop)
      if (renderMode === "BLANK") {
        nirDisplay[view] = [];
        if (tState === "OCCLUDED_SAFE_STOP") {
          var occR = nirState.occlusion_reason || "";
          var isJumpOnly = occR === "TRACKING_JUMP_REJECTED";
          ctx.save();
          ctx.font = '600 11px "PingFang SC", sans-serif';
          var bTxt = isJumpOnly ? "信号抖动 · 重锁中" : "镜头被遮挡 · 已清空";
          var bw = ctx.measureText(bTxt).width + 14;
          var bx = Math.max(8, w - bw - 8), by = h - 30;
          ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
          ctx.strokeStyle = isJumpOnly ? "rgba(251, 191, 36, 0.85)" : "rgba(251, 113, 133, 0.85)";
          ctx.lineWidth = 1.2;
          ctx.fillRect(bx, by, bw, 22);
          ctx.strokeRect(bx, by, bw, 22);
          ctx.fillStyle = isJumpOnly ? "#fde68a" : "#ffe4e6";
          ctx.fillText(bTxt, bx + 7, by + 15);
          ctx.restore();
        }
        continue;
      }

      var disp = nirDisplay[view];
      var screenPts = new Array(25);
      if (renderMode === "GHOST_HOLD") {
        // Freeze nirDisplay[view] at last clean coordinates (ignore new ov.points)
        for (var g = 0; g < 25; g++) {
          if (disp[g]) screenPts[g] = toPx(disp[g][0], disp[g][1]);
        }
        ctx.save();
        ctx.globalAlpha = 0.45;
        ctx.strokeStyle = "#94a3b8";
        ctx.fillStyle = "#94a3b8";
        ctx.lineWidth = 1.2;
        EDGES.forEach(function (e) {
          var a = screenPts[e[0]], b = screenPts[e[1]];
          if (!a || !b) return;
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        });
        for (var gp = 0; gp < 25; gp++) {
          var gsp = screenPts[gp];
          if (!gsp) continue;
          ctx.beginPath(); ctx.arc(gsp[0], gsp[1], 2.8, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
        continue;
      }

      // LIVE mode
      if (!ov.points) continue;
      var localIds = (nirState.diag && nirState.diag.local_ids) || [];
      if (tState !== "LOCKED" && nirState.diag && nirState.diag.local_stable) {
        ctx.save();
        ctx.font = '600 11px "PingFang SC", sans-serif';
        var localText = "眼鼻局部跟踪 " + nirState.diag.local_frames + " 帧 · 3D 未锁定";
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.fillRect(8, h - 31, ctx.measureText(localText).width + 16, 23);
        ctx.fillStyle = "#bae6fd";
        ctx.fillText(localText, 16, h - 15);
        ctx.restore();
      }
      var minFaceX = Infinity, maxFaceX = -Infinity;
      for (var i = 0; i < 25; i++) {
        var pt = ov.points[i];
        if (!pt) { disp[i] = null; continue; }
        var prev = disp[i];
        var next = prev ? [prev[0] + alpha * (pt.u - prev[0]), prev[1] + alpha * (pt.v - prev[1])] : [pt.u, pt.v];
        disp[i] = next;
        var px = toPx(next[0], next[1]);
        screenPts[i] = px;
        lastScreenPts[view][i] = px;
        if (i < 19) {
          if (px[0] < minFaceX) minFaceX = px[0];
          if (px[0] > maxFaceX) maxFaceX = px[0];
        }
      }
      var faceW = maxFaceX > minFaceX ? (maxFaceX - minFaceX) : 200;
      var compactFace = faceW < 140;
      var anyOccluded = !!(nirState.cam0_occluded || nirState.cam1_occluded);
      var isLockedLive = (tState === "LOCKED") && !anyOccluded;
      var viewAlpha = isLockedLive ? 1.0 : (anyOccluded ? 0.65 : 0.88);

      // Eye safety spheres (Honest rendering: solid cyan ONLY when cutoff_laser === false && LOCKED; dashed amber "未验证" when cutoff_laser === true)
      var intruded = ((safety.cutoff_reasons) || 0) & 1;
      var spheres = ov.eye_spheres || [];
      if (isLockedLive && spheres.length > 0) {
        var isVerified = safety.cutoff_laser === false && !intruded;
        spheres.forEach(function (ring, rIdx) {
          if (!ring || ring.length < 3) return;
          ctx.save();
          ctx.beginPath();
          var cx = 0, cy = 0;
          ring.forEach(function (uv, idx) {
            var q = toPx(uv[0], uv[1]);
            cx += q[0]; cy += q[1];
            if (idx === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
          });
          ctx.closePath();
          if (intruded) {
            ctx.fillStyle = "rgba(251, 113, 133, 0.24)";
            ctx.strokeStyle = "#fb7185";
            ctx.lineWidth = 1.8;
          } else if (isVerified) {
            ctx.fillStyle = "rgba(34, 211, 238, 0.14)";
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 1.6;
          } else {
            ctx.fillStyle = "rgba(251, 191, 36, 0.10)";
            ctx.strokeStyle = "#fbbf24";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([4, 3]);
          }
          ctx.fill();
          ctx.stroke();
          ctx.setLineDash([]);
          if (!isVerified && !intruded && rIdx === 0) {
            ctx.font = '600 10px "PingFang SC", sans-serif';
            ctx.fillStyle = "#fbbf24";
            ctx.fillText("未验证", cx / ring.length - 15, cy / ring.length - 10);
          }
          ctx.restore();
        });
      }

      // High-contrast skeleton edges (dark halo under-stroke so lines stay crisp on bright skin)
      var edgeW = compactFace ? 1.2 : 1.5;
      EDGES.forEach(function (e) {
        var a = screenPts[e[0]], b = screenPts[e[1]];
        if (!a || !b) return;
        ctx.strokeStyle = "rgba(15, 23, 42, 0.80)";
        ctx.lineWidth = edgeW + 2.0;
        ctx.globalAlpha = 0.65 * viewAlpha;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        ctx.strokeStyle = groupColor(e[0]);
        ctx.lineWidth = edgeW;
        ctx.globalAlpha = 0.85 * viewAlpha;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      });
      ctx.globalAlpha = viewAlpha;

      // Target aim reticle & outward normal (ONLY in LOCKED + valid target)
      var targetAllowed = isLockedLive && (!nirState.target || nirState.target.valid !== false);
      if (targetAllowed && ov.target && ov.target.length === 2) {
        var tc = toPx(ov.target[0][0], ov.target[0][1]);
        var tn = toPx(ov.target[1][0], ov.target[1][1]);
        ctx.strokeStyle = "#fbbf24"; ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(tc[0], tc[1], 8, 0, Math.PI * 2);
        ctx.moveTo(tc[0] - 12, tc[1]); ctx.lineTo(tc[0] + 12, tc[1]);
        ctx.moveTo(tc[0], tc[1] - 12); ctx.lineTo(tc[0], tc[1] + 12);
        ctx.moveTo(tc[0], tc[1]); ctx.lineTo(tn[0], tn[1]);
        ctx.stroke();
      }

      // 25 Points + Adaptive Label Collision Avoidance
      ctx.font = compactFace ? '600 10px "JetBrains Mono", ui-monospace, monospace' : '600 11px "JetBrains Mono", ui-monospace, monospace';
      var placedBoxes = [];
      var overlaps = function (b) {
        for (var q = 0; q < placedBoxes.length; q++) {
          var o = placedBoxes[q];
          if (b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) return true;
        }
        return false;
      };
      var baseR = compactFace ? 2.8 : 3.6;
      for (var j = 0; j < 25; j++) {
        var sp = screenPts[j], raw = ov.points[j];
        if (!sp || !raw) continue;
        var col = groupColor(j);
        var hl = j === hoveredIdx;
        ctx.globalAlpha = hl ? 1.0 : viewAlpha;
        var dotR = hl ? 6.5 : (raw.source === "TEMPLATE_FILLED" ? baseR + 1.2 : baseR);
        ctx.beginPath();
        ctx.arc(sp[0], sp[1], dotR, 0, Math.PI * 2);
        if (raw.source === "TEMPLATE_FILLED") {
          ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
          ctx.lineWidth = 3.2;
          ctx.stroke();
          ctx.strokeStyle = col;
          ctx.lineWidth = hl ? 2.2 : 1.6;
          ctx.setLineDash([2.5, 2]); ctx.stroke(); ctx.setLineDash([]);
        } else {
          ctx.fillStyle = col;
          ctx.fill();
          ctx.strokeStyle = localIds.indexOf(j) >= 0 ? "#bae6fd" : "rgba(15, 23, 42, 0.90)";
          ctx.lineWidth = hl ? 2.4 : 1.6;
          ctx.stroke();
        }
        ctx.fillStyle = col; ctx.strokeStyle = col;
        ctx.lineWidth = hl ? 2.2 : 1.5;
        if (hl) {
          ctx.beginPath(); ctx.arc(sp[0], sp[1], 11, 0, Math.PI * 2); ctx.stroke();
        }
        if (!raw.glare_weight) {
          ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(sp[0] + 4, sp[1] + 4); ctx.lineTo(sp[0] + 9, sp[1] + 9);
          ctx.moveTo(sp[0] + 9, sp[1] + 4); ctx.lineTo(sp[0] + 4, sp[1] + 9);
          ctx.stroke();
        }
        if (hl || showLabels) {
          var txt = "P" + j + (hl ? " " + POINT_NAMES[j] : "");
          var tw = ctx.measureText(txt).width + 4;
          var th = 13;
          var candidates = [
            [sp[0] + 7, sp[1] - 6],
            [sp[0] - tw - 5, sp[1] - 6],
            [sp[0] + 7, sp[1] + 13],
            [sp[0] - tw - 5, sp[1] + 13],
          ];
          var chosen = null;
          for (var ci = 0; ci < candidates.length; ci++) {
            var lx = Math.max(4, Math.min(candidates[ci][0], w - tw - 4));
            var ly = Math.max(13, Math.min(candidates[ci][1], h - 4));
            var box = [lx - 1, ly - th + 2, lx + tw + 1, ly + 2];
            if (hl || !overlaps(box)) {
              chosen = [lx, ly, box];
              break;
            }
          }
          if (chosen) {
            placedBoxes.push(chosen[2]);
            ctx.strokeStyle = "rgba(2, 6, 23, 0.9)"; ctx.lineWidth = 3;
            ctx.strokeText(txt, chosen[0], chosen[1]);
            ctx.fillStyle = col;
            ctx.fillText(txt, chosen[0], chosen[1]);
          }
        }
      }
      ctx.globalAlpha = 1;
    }
    if (clearedAll) canvasIdleCleared = true;
  }
  requestAnimationFrame(renderLoop);

  /* Engineer Mode: Scan / Viewer / Track / Deploy */
  function renderPoseCards(slots) {
    var ts = Date.now();
    $("pose-grid").innerHTML = (slots || []).map(function (s) {
      var t0 = s.cam0_url ? '<img src="' + esc(s.cam0_url) + '?t=' + ts + '"/>' : "左目";
      var t1 = s.cam1_url ? '<img src="' + esc(s.cam1_url) + '?t=' + ts + '"/>' : "右目";
      return '<div class="pose-card ' + (s.captured ? "done" : "") + '">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;"><strong>' + (s.slot + 1) + ". " + esc(s.title) + '</strong><span class="mono" style="font-size:11px;color:' + (s.captured ? "var(--green)" : "var(--dim)") + ';">' + (s.captured ? "已拍 ✓" : "待拍") + "</span></div>" +
        '<div style="font-size:12px;color:var(--muted);">' + esc(s.instruction) + "</div>" +
        '<div class="pose-thumbs"><div class="pose-thumb">' + t0 + '</div><div class="pose-thumb">' + t1 + "</div></div>" +
        '<button class="btn btn-sub" data-slot="' + s.slot + '">拍摄此姿态</button></div>';
    }).join("");
    $("pose-grid").querySelectorAll("[data-slot]").forEach(function (b) {
      b.onclick = async function () {
        var slot = Number(b.getAttribute("data-slot"));
        if (liveRunning) await stopLive();
        if ($("chk-countdown").checked) {
          $("scan-msg").textContent = "倒计时 2 秒，请保持姿态...";
          await new Promise(function (r) { setTimeout(r, 2000); });
        }
        $("scan-msg").textContent = "正在抓拍姿态 #" + (slot + 1) + "...";
        try {
          await apiPost("/api/scan/capture", { subject_id: $("input-subject").value.trim() || "me_01", slot: slot });
          $("scan-msg").textContent = "姿态 #" + (slot + 1) + " 采集完成 ✓";
          await refreshStatus();
        } catch (e) {
          $("scan-msg").textContent = "抓拍失败：" + e.message;
        }
      };
    });
  }

  $("btn-scan-clear").onclick = async function () {
    await apiPost("/api/scan/clear", { subject_id: $("input-subject").value.trim() || "me_01" });
    await refreshStatus();
  };
  $("btn-reconstruct").onclick = async function () {
    var sid = $("input-subject").value.trim() || "me_01";
    await apiPost("/api/scan/reconstruct", { subject_id: sid, mode: $("select-mode").value });
    $("scan-msg").textContent = "后台 3D 重建已启动...";
    clearInterval(appState.pollTimer);
    appState.pollTimer = setInterval(async function () {
      var job = await apiGet("/api/job");
      $("scan-msg").textContent = job.message || job.status;
      if (job.status === "done" || job.status === "error") {
        clearInterval(appState.pollTimer);
        await refreshStatus();
        if (job.status === "done" && job.viewer_url) {
          $("viewer-frame").src = job.viewer_url + "?t=" + Date.now();
          $("link-fullscreen").href = job.viewer_url;
        }
      }
    }, 600);
  };
  $("btn-refresh-models").onclick = refreshStatus;
  $("model-select").onchange = function () {
    var id = $("model-select").value;
    if (id) {
      $("viewer-frame").src = "/viewer/" + encodeURIComponent(id) + "?t=" + Date.now();
      $("link-fullscreen").href = "/viewer/" + encodeURIComponent(id);
    }
  };

  async function runTrackFrame(syntheticView) {
    if (syntheticView === null && liveRunning) await stopLive();
    $("track-msg").textContent = "正在运行追踪验证...";
    try {
      var res = await apiPost("/api/track/frame", {
        model_id: $("track-model").value || "demo",
        target: $("track-target").value,
        backend: $("track-backend").value,
        synthetic_view: syntheticView,
      });
      var ts = Date.now();
      if (res.cam0_url) { $("track-img-0").src = res.cam0_url + "?t=" + ts; $("track-img-0").style.display = "block"; $("track-empty-0").style.display = "none"; }
      if (res.cam1_url) { $("track-img-1").src = res.cam1_url + "?t=" + ts; $("track-img-1").style.display = "block"; $("track-empty-1").style.display = "none"; }
      var aim = res.aim || {};
      var safetyLabel = aim.safety || (aim.eye_safe === false ? "INTRUSION" : (aim.eye_safe === true ? "SAFE" : "--"));
      $("track-safety").textContent = safetyLabel;
      $("track-aim").textContent = res.aim ? ("Y " + num(aim.aim_yaw_deg !== undefined ? aim.aim_yaw_deg : aim.yaw_deg) + "° / P " + num(aim.aim_pitch_deg !== undefined ? aim.aim_pitch_deg : aim.pitch_deg) + "°") : "--";
      $("track-pose").textContent = "Y " + num(res.yaw_deg) + "° · P " + num(res.pitch_deg) + "° · " + (res.regime || "--");
      $("track-latency").textContent = num(res.latency_ms) + " ms · " + (res.backend || "");
      $("track-msg").textContent = "追踪完成 ✓";
    } catch (e) {
      $("track-msg").textContent = "追踪失败：" + e.message;
    }
  }
  $("btn-track-live").onclick = function () { runTrackFrame(null); };
  $("btn-track-sim").onclick = function () { runTrackFrame(Number($("track-view").value)); };
  $("btn-deploy-stage").onclick = async function () {
    var r = await apiPost("/api/deploy", { model_id: $("track-model").value || "demo", stage_only: true });
    $("track-msg").textContent = "部署包已生成：" + (r.stage_dir || "ok");
  };
  $("btn-deploy-ssh").onclick = async function () {
    var r = await apiPost("/api/deploy", { model_id: $("track-model").value || "demo", stage_only: false });
    $("track-msg").textContent = "已部署到板端：" + (r.remote_dir || "ok");
  };

  /* Full-Resolution Skin Detail Capture & Microscope Inspection */
  var skinPanelOpen = false;
  var skinBusy = false;
  var CANONICAL_SKIN_FEATURES = ["粗大毛孔", "细小毛孔", "干纹细纹", "色斑痘印"];

  function setSkinPanelOpen(open) {
    skinPanelOpen = !!open;
    $("skin-panel-body").classList.toggle("open", skinPanelOpen);
    $("btn-skin-panel-toggle").setAttribute("aria-expanded", skinPanelOpen ? "true" : "false");
    $("skin-toggle-arrow").textContent = skinPanelOpen ? "收起 ▴" : "展开 ▾";
  }
  $("btn-skin-panel-toggle").onclick = function () { setSkinPanelOpen(!skinPanelOpen); };

  function readOptionalIntInput(id) {
    var raw = ($(id).value || "").trim();
    if (!raw) return null;
    var n = Number(raw);
    return Number.isFinite(n) ? Math.round(n) : null;
  }

  function renderSkinFeatureBadges(features) {
    var container = $("skin-feature-badges");
    var byName = {};
    if (Array.isArray(features)) {
      features.forEach(function (item) {
        if (typeof item === "string") {
          byName[item] = { name: item, resolvable: true, status: "resolvable" };
        } else if (item && typeof item === "object") {
          var nm = item.name || item.feature || item.label || "";
          if (nm) byName[nm] = item;
        }
      });
    }
    var ordered = [];
    CANONICAL_SKIN_FEATURES.forEach(function (nm) {
      if (byName[nm]) {
        ordered.push(byName[nm]);
        delete byName[nm];
      } else {
        ordered.push({ name: nm, resolvable: false, status: "unresolvable" });
      }
    });
    Object.keys(byName).forEach(function (k) { ordered.push(byName[k]); });

    container.innerHTML = ordered.map(function (f) {
      var nm = f.name || f.feature || f.label || "特征";
      var st = String(f.status || f.verdict || "").toLowerCase();
      var ok = f.resolvable === true || st === "resolvable" || st === "ok" || st === "pass" || st === "可分辨";
      var marginal = !ok && (st === "marginal" || st === "borderline" || st === "临界");
      var cls = ok ? "ok" : (marginal ? "warn" : "no");
      var tag = ok ? "可分辨 ✓" : (marginal ? "临界 ~" : "受限");
      var camHint = "";
      if (f.cam0 === true && f.cam1 === true) camHint = " · 双目";
      else if (f.cam0 === true) camHint = " · CAM0";
      else if (f.cam1 === true) camHint = " · CAM1";
      return '<span class="skin-badge ' + cls + '">' + esc(nm) + ' <span class="mono" style="font-size:11px;opacity:0.9;">' + tag + camHint + "</span></span>";
    }).join("");
  }

  function renderSkinReport(data) {
    if (!data || !data.report) return;
    var rep = data.report;
    var imgs = data.images || {};
    var cams = rep.cameras || {};
    var c0 = cams.cam0 || {};
    var c1 = cams.cam1 || {};
    var cmp = rep.comparison || {};
    var ts = Date.now();
    if (Array.isArray(c0.resolution) && c0.resolution.length === 2) {
      var sr0 = c0.resolution[0] + "×" + c0.resolution[1];
      if ($("skin-panel-title")) $("skin-panel-title").textContent = "满分辨率皮肤细节测试 (" + sr0 + ")";
      if ($("skin-m-c0-label")) $("skin-m-c0-label").textContent = "CAM0 精度 (" + sr0 + ")";
      if ($("skin-link-cam0")) $("skin-link-cam0").textContent = "查看 CAM0 无损原图 (" + sr0 + ")";
    }
    if (Array.isArray(c1.resolution) && c1.resolution.length === 2) {
      var sr1 = c1.resolution[0] + "×" + c1.resolution[1];
      if ($("skin-m-c1-label")) $("skin-m-c1-label").textContent = "CAM1 精度 (" + sr1 + ")";
      if ($("skin-link-cam1")) $("skin-link-cam1").textContent = "查看 CAM1 无损原图 (" + sr1 + ")";
    }

    $("skin-header-pill").textContent = "已有测试结果";
    $("skin-header-pill").classList.add("ready");
    $("skin-result-area").style.display = "flex";

    var distTxt = typeof rep.distance_mm === "number" ? (num(rep.distance_mm, 0) + " mm") : "未标定";
    var c0Um = typeof c0.um_per_px === "number" ? (num(c0.um_per_px, 1) + " μm/px") : "— μm/px";
    var c1Um = typeof c1.um_per_px === "number" ? (num(c1.um_per_px, 1) + " μm/px") : "— μm/px";
    var f0 = c0.focus_score || {};
    var f1 = c1.focus_score || {};
    var t0 = c0.skin_texture || {};
    var t1 = c1.skin_texture || {};
    var e0 = c0.exposure_stats || {};
    var e1 = c1.exposure_stats || {};

    $("skin-m-dist").textContent = distTxt;
    $("skin-m-c0-um").textContent = c0Um;
    $("skin-m-c1-um").textContent = c1Um;
    $("skin-m-focus").textContent = (f0.verdict || "—") + " / " + (f1.verdict || "—");
    $("skin-m-snr").textContent = num(t0.snr_db, 1) + " / " + num(t1.snr_db, 1) + " dB";
    $("skin-m-clip").textContent = num(e0.clip_pct, 2) + "% / " + num(e1.clip_pct, 2) + "%";

    var sharperTxt = cmp.sharper_cam ? (" · 更锐利：" + String(cmp.sharper_cam).toUpperCase()) : "";
    $("skin-summary-title").textContent = "皮肤显微细节报告（" + (data.capture_id || rep.label || "latest") + sharperTxt + "）";
    $("skin-summary-cn").textContent = cmp.summary_cn || "已完成满分辨率皮肤细节分析。";

    renderSkinFeatureBadges(cmp.resolvable_features);

    var bracketEl = $("skin-bracket-bar");
    if (data.bracket_summary && Array.isArray(data.bracket_summary.steps) && data.bracket_summary.steps.length) {
      bracketEl.style.display = "flex";
      bracketEl.innerHTML = data.bracket_summary.steps.map(function (st) {
        return '<span class="skin-bracket-chip' + (st.selected ? " selected" : "") + '">' +
          (st.selected ? "★ " : "") + st.multiplier + "x (C0=" + st.cam0_exposure + ", C1=" + st.cam1_exposure +
          " · 锐度 " + num(st.sharpness, 0) + " · 过曝 " + num(st.clip_pct, 2) + "%)</span>";
      }).join("");
    } else {
      bracketEl.style.display = "none";
      bracketEl.innerHTML = "";
    }

    var sheetUrl = imgs.comparison_sheet || "/api/skin/image/skin_microscope_sheet.png";
    var cam0Url = imgs.cam0_full || "/api/skin/image/cam0_full.png";
    var cam1Url = imgs.cam1_full || "/api/skin/image/cam1_full.png";
    $("skin-sheet-img").src = sheetUrl + "?t=" + ts;
    $("skin-link-sheet").href = sheetUrl;
    $("skin-link-cam0").href = cam0Url;
    $("skin-link-cam1").href = cam1Url;
    $("skin-capture-meta").textContent = "ID: " + (data.capture_id || rep.label || "—") + " · 去马赛克: " + (rep.demosaic_method || "ea");
  }

  async function refreshSkinLatest() {
    try {
      var st = await apiGet("/api/skin/latest", 4000);
      if (st && st.available && st.report) {
        renderSkinReport(st);
      }
    } catch (e) {}
  }

  async function runSkinCapture(isBracket) {
    if (skinBusy) return;
    skinBusy = true;
    setSkinPanelOpen(true);
    $("btn-skin-capture").disabled = true;
    $("btn-skin-bracket").disabled = true;
    var msgEl = $("skin-status-msg");
    msgEl.className = "notice warn";
    msgEl.textContent = isBracket
      ? "正在进行 3 档曝光包围满分辨率抓拍（0.6x / 1.0x / 1.8x）并自动优选，请保持面部稳定..."
      : "正在抓拍原生满分辨率无损皮肤细节图，请稍候...";
    var wasLiveUi = liveRunning;
    try {
      var payload = {
        cam0_exposure: readOptionalIntInput("skin-cam0-exp"),
        cam0_gain: readOptionalIntInput("skin-cam0-gain"),
        cam1_exposure: readOptionalIntInput("skin-cam1-exp"),
        cam1_gain: readOptionalIntInput("skin-cam1-gain"),
        demosaic: $("skin-demosaic").value || "ea",
        bracket: !!isBracket,
        resume_live: true,
      };
      var res = await apiPost("/api/skin/capture", payload);
      renderSkinReport(res);
      msgEl.className = "notice ok";
      msgEl.textContent = isBracket
        ? ("3 档曝光包围测试完成 ✓（优选倍率 " + (res.bracket_summary ? res.bracket_summary.best_multiplier : "1.0") + "x）")
        : "满分辨率皮肤细节抓拍与分析完成 ✓";
      if (wasLiveUi && res.resumed_live) {
        attachMjpeg();
      }
    } catch (e) {
      msgEl.className = "notice danger";
      msgEl.textContent = "皮肤细节抓拍失败：" + e.message;
    } finally {
      skinBusy = false;
      $("btn-skin-capture").disabled = false;
      $("btn-skin-bracket").disabled = false;
    }
  }
  $("btn-skin-capture").onclick = function () { runSkinCapture(false); };
  $("btn-skin-bracket").onclick = function () { runSkinCapture(true); };

  /* Keyboard Shortcuts */
  document.addEventListener("keydown", function (e) {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA")) return;
    if (e.code === "Space" && !engOpen) { e.preventDefault(); toggleLive(); }
    else if (e.key === "m" || e.key === "M") { $("nir-mirror").checked = !$("nir-mirror").checked; $("nir-mirror").onchange(); }
    else if (e.key === "l" || e.key === "L") { $("nir-labels").checked = !$("nir-labels").checked; }
    else if (e.key === "1") setStep(1);
    else if (e.key === "2") setStep(2);
    else if (e.key === "3") setStep(3);
  });

  var cameraNamesState = { cam0_name: "GC8613", cam1_name: "GC2093", cam0_native_size: null, cam1_native_size: null };

  function applyCameraNamesUi(info) {
    if (!info) return;
    if (info.cam0_name) cameraNamesState.cam0_name = info.cam0_name;
    if (info.cam1_name) cameraNamesState.cam1_name = info.cam1_name;
    if (Array.isArray(info.cam0_native_size) && info.cam0_native_size.length === 2) {
      cameraNamesState.cam0_native_size = info.cam0_native_size;
    }
    if (Array.isArray(info.cam1_native_size) && info.cam1_native_size.length === 2) {
      cameraNamesState.cam1_native_size = info.cam1_native_size;
    }
    var r0 = cameraNamesState.cam0_native_size ? (cameraNamesState.cam0_native_size[0] + "×" + cameraNamesState.cam0_native_size[1]) : "";
    var r1 = cameraNamesState.cam1_native_size ? (cameraNamesState.cam1_native_size[0] + "×" + cameraNamesState.cam1_native_size[1]) : "";
    if ($("cam-tag-0")) $("cam-tag-0").textContent = "CAM0 · " + cameraNamesState.cam0_name + (r0 ? (" (" + r0 + ")") : "") + " ✎";
    if ($("cam-tag-1")) $("cam-tag-1").textContent = "CAM1 · " + cameraNamesState.cam1_name + (r1 ? (" (" + r1 + ")") : "") + " ✎";
    if (r0) {
      if ($("skin-panel-title")) $("skin-panel-title").textContent = "满分辨率皮肤细节测试 (" + r0 + ")";
      if ($("skin-m-c0-label")) $("skin-m-c0-label").textContent = cameraNamesState.cam0_name + " 精度 (" + r0 + ")";
      if ($("skin-link-cam0")) $("skin-link-cam0").textContent = "查看 " + cameraNamesState.cam0_name + " 无损原图 (" + r0 + ")";
    }
    if (r1) {
      if ($("skin-m-c1-label")) $("skin-m-c1-label").textContent = cameraNamesState.cam1_name + " 精度 (" + r1 + ")";
      if ($("skin-link-cam1")) $("skin-link-cam1").textContent = "查看 " + cameraNamesState.cam1_name + " 无损原图 (" + r1 + ")";
    }
  }

  async function refreshCameraNames() {
    try {
      var info = await apiGet("/api/cameras/names", 5000);
      applyCameraNamesUi(info);
    } catch (e) {}
  }

  async function editCameraName(camIdx) {
    var key = camIdx === 0 ? "cam0_name" : "cam1_name";
    var cur = cameraNamesState[key] || "";
    var label = camIdx === 0 ? "左目 CAM0" : "右目 CAM1";
    var next = window.prompt("修改 " + label + " 摄像头显示名称（留空则恢复自动识别型号）：", cur);
    if (next === null) return;
    try {
      var payload = {};
      payload[key] = next.trim();
      var info = await apiPost("/api/cameras/names", payload);
      applyCameraNamesUi(info);
    } catch (e) {
      alert("修改名称失败：" + e.message);
    }
  }

  if ($("cam-tag-0")) $("cam-tag-0").onclick = function () { editCameraName(0); };
  if ($("cam-tag-1")) $("cam-tag-1").onclick = function () { editCameraName(1); };

  /* Initial Status Hydration */
  async function refreshStatus() {
    var sid = $("input-subject").value.trim() || "me_01";
    var st = await apiGet("/api/status?subject_id=" + encodeURIComponent(sid));
    $("hdr-led").className = "led green";
    $("hdr-transport").textContent = st.transport || "已连接";
    applyCalibrationBadge(!!st.calibrated, st.calibration, st.board_pairs_count || 0);
    updateCalibrationProgress(st.board_pairs_count || 0);
    renderPoseCards(st.slots || []);
    refreshCameraNames();
    refreshProfileStatus();
    refreshSkinLatest();

    var models = st.models || [];
    ["model-select", "track-model"].forEach(function (selId) {
      var sel = $(selId);
      var prev = sel.value;
      sel.innerHTML = models.map(function (m) {
        return '<option value="' + esc(m.id) + '">' + esc(m.label || m.id) + "</option>";
      }).join("");
      if (prev) sel.value = prev;
    });
  }

  refreshStatus().catch(function (err) {
    $("hdr-led").className = "led rose";
    $("hdr-transport").textContent = "连接异常";
    $("live-message").textContent = "无法读取工作台状态：" + err.message;
  });
  apiGet("/api/live/nir25").then(function (st) {
    if (st && st.config) {
      syncTargetUi(st.config.target_id);
      $("nir-spot").value = String(st.config.spot_reff_mm);
      $("nir-smoothing").value = st.config.smoothing;
    }
    if (st && st.gimbal) {
      updateGimbalUi(st.gimbal);
    }
  }).catch(function () {});
})();
</script>
</body>
</html>
"""
