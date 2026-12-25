"""Web Studio backend & HTML UI for Real NIR Optical Axis Calibration (v1).

Isolated from production stereo calibration and board runtime parameters:
- Sessions stored under captures/optical_axis_sessions/<session_id>/
- Never overwrites captures/stereo.{json,dvsc} or board runtime configs
- Never sends motor, light, or UART commands (no light-on button on the page!)
- Reuses existing read-only dualvisiond /api/trial/snapshot* when live bench capture is used
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
import urllib.request
import uuid
from typing import Any

import cv2
import numpy as np

from .calibration import StereoCalibration, load_calibration
from .capture import demosaic_and_normalize_raw10, unpack_rkcif_raw10, unpack_rkcif_raw12
from .optical_axis_calib import (
    DEFAULT_PLACEMENT_HINTS_MM,
    FrameMetadata,
    QualityConfig,
    TargetBoardConfig,
    analyze_station_pair,
    calibration_fingerprint,
    detect_charuco_and_pose,
    fit_and_validate_optical_axis,
    get_target_preset,
    list_target_presets,
    render_station_overlay,
    render_synthetic_station_pair,
    select_auto_exposure_bracket,
    transform_point_between_cameras,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,64}$")


class OpticalAxisError(RuntimeError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _decode_image_b64(b64_str: str) -> np.ndarray:
    if "," in b64_str and b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OpticalAxisError("Failed to decode uploaded image", 400)
    return img


class OpticalAxisStudio:
    """Session manager for standalone Real NIR Optical Axis Calibration."""

    def __init__(
        self,
        *,
        sessions_root: Path,
        calib_path: Path | None = None,
        daemon_url: str | None = None,
    ) -> None:
        self.sessions_root = Path(sessions_root)
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self.calib_path = Path(calib_path) if calib_path is not None else Path("captures/stereo.json")
        self.daemon_url = daemon_url
        self._lock = threading.RLock()

    def _load_active_calib(self, calib_path_override: str | None = None) -> tuple[StereoCalibration, str, str]:
        p = Path(calib_path_override) if calib_path_override else self.calib_path
        if not p.is_file():
            raise OpticalAxisError(f"Stereo calibration file not found: {p}", 404)
        calib = load_calibration(p)
        cid = calibration_fingerprint(p, calib)
        return calib, cid, str(p)

    def _session_dir(self, session_id: str) -> Path:
        if not _SAFE_ID_RE.match(session_id):
            raise OpticalAxisError("Invalid session_id", 400)
        return self.sessions_root / session_id

    def _load_session(self, session_id: str) -> dict[str, Any]:
        sdir = self._session_dir(session_id)
        p = sdir / "session.json"
        if not p.is_file():
            raise OpticalAxisError(f"Session not found: {session_id}", 404)
        return json.loads(p.read_text(encoding="utf-8"))

    def _save_session(self, session_id: str, data: dict[str, Any]) -> None:
        data["updated_at"] = _utc_now()
        _atomic_write_json(self._session_dir(session_id) / "session.json", data)

    def get_info(self) -> dict[str, Any]:
        calib_info: dict[str, Any] = {"loaded": False, "path": str(self.calib_path)}
        try:
            calib, cid, cpath = self._load_active_calib()
            calib_info = {
                "loaded": True,
                "path": cpath,
                "calib_id": cid,
                "baseline_mm": float(calib.baseline_mm),
                "stereo_rms_px": float(calib.stereo_rms_px),
                "cam0_resolution": list(calib.cam0.resolution),
                "cam1_resolution": list(calib.cam1.resolution),
            }
        except Exception as exc:
            calib_info["error"] = str(exc)
        return {
            "ok": True,
            "scope_notice": "静态近红外光轴标定（v1）· 非双目标定 · 非第 4 项眼区安全认证 · 无开光/电机控制",
            "presets": list_target_presets(),
            "placement_hints_mm": list(DEFAULT_PLACEMENT_HINTS_MM),
            "calibration": calib_info,
            "sessions": self.list_sessions(),
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.sessions_root.glob("*/session.json"), reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "session_id": d["session_id"],
                        "preset_id": d["board_cfg"]["preset_id"],
                        "display_name": d["board_cfg"]["display_name"],
                        "created_at": d.get("created_at"),
                        "station_count": len(d.get("stations") or []),
                        "verdict": (d.get("solution") or {}).get("verdict"),
                    }
                )
            except Exception:
                continue
        return out[:30]

    def create_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            calib, cid, cpath = self._load_active_calib(payload.get("calib_path"))
            board_raw = payload.get("board_cfg") or {"preset_id": payload.get("preset_id", "screen_matte_paper")}
            board_cfg = TargetBoardConfig.from_dict(board_raw)
            pose_camera = str(payload.get("pose_camera") or "cam0")
            spot_camera = str(payload.get("spot_camera") or "cam1")
            if pose_camera not in ("cam0", "cam1") or spot_camera not in ("cam0", "cam1"):
                raise OpticalAxisError("pose_camera and spot_camera must be 'cam0' or 'cam1'", 400)
            thr = payload.get("error_threshold_mm")
            thr_val = None if (thr is None or thr == "") else float(thr)
            if thr_val is not None and thr_val <= 0.0:
                raise OpticalAxisError("error_threshold_mm must be > 0", 400)

            sid = f"oa_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            session = {
                "session_id": sid,
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "calib_path": cpath,
                "calib_id": cid,
                "stereo_baseline_mm": float(calib.baseline_mm),
                "pose_camera": pose_camera,
                "spot_camera": spot_camera,
                "error_threshold_mm": thr_val,
                "board_cfg": board_cfg.to_dict(),
                "stations": [],
                "solution": None,
            }
            self._save_session(sid, session)
            return {"ok": True, "session": session}

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            return {"ok": True, "session": self._load_session(session_id)}

    def update_config(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            if "board_cfg" in payload:
                board_cfg = TargetBoardConfig.from_dict(payload["board_cfg"])
                session["board_cfg"] = board_cfg.to_dict()
            if "pose_camera" in payload:
                if payload["pose_camera"] not in ("cam0", "cam1"):
                    raise OpticalAxisError("Invalid pose_camera", 400)
                session["pose_camera"] = payload["pose_camera"]
            if "spot_camera" in payload:
                if payload["spot_camera"] not in ("cam0", "cam1"):
                    raise OpticalAxisError("Invalid spot_camera", 400)
                session["spot_camera"] = payload["spot_camera"]
            if "error_threshold_mm" in payload:
                thr = payload["error_threshold_mm"]
                session["error_threshold_mm"] = None if (thr is None or thr == "") else float(thr)
            session["solution"] = None
            self._save_session(session_id, session)
            return {"ok": True, "session": session}

    def add_station_images(
        self,
        session_id: str,
        *,
        station_id: str | None,
        role: str,
        off_img: np.ndarray,
        on_img: np.ndarray,
        off_meta: FrameMetadata,
        on_meta: FrameMetadata,
        pose_off_img: np.ndarray | None = None,
        pose_on_img: np.ndarray | None = None,
        pose_off_meta: FrameMetadata | None = None,
        pose_on_meta: FrameMetadata | None = None,
        placement_hint_mm: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            calib, cid, _ = self._load_active_calib(session.get("calib_path"))
            board_cfg = TargetBoardConfig.from_dict(session["board_cfg"])

            stid = station_id or f"{'fit' if role == 'fit' else 'val'}_{len(session['stations']) + 1:02d}"
            if not _SAFE_ID_RE.match(stid):
                raise OpticalAxisError("Invalid station_id", 400)

            sdir = self._session_dir(session_id) / "stations" / stid
            sdir.mkdir(parents=True, exist_ok=True)
            off_path = sdir / "off.png"
            on_path = sdir / "on.png"
            cv2.imwrite(str(off_path), off_img)
            cv2.imwrite(str(on_path), on_img)
            if pose_off_img is not None and session["pose_camera"] != session["spot_camera"]:
                cv2.imwrite(str(sdir / "pose_off.png"), pose_off_img)
            if pose_on_img is not None and session["pose_camera"] != session["spot_camera"]:
                cv2.imwrite(str(sdir / "pose_on.png"), pose_on_img)

            st_res = analyze_station_pair(
                station_id=stid,
                role=role,
                off_img=off_img,
                on_img=on_img,
                off_meta=off_meta,
                on_meta=on_meta,
                board_cfg=board_cfg,
                calib=calib,
                calib_id=cid,
                pose_camera=session["pose_camera"],
                spot_camera=session["spot_camera"],
                pose_off_img=pose_off_img,
                pose_on_img=pose_on_img,
                pose_off_meta=pose_off_meta,
                pose_on_meta=pose_on_meta,
                placement_hint_mm=placement_hint_mm,
            )
            st_res["off_image_path"] = str(off_path)
            st_res["on_image_path"] = str(on_path)

            # Save initial QC overlay (before fitting)
            overlay = render_station_overlay(on_img, st_res, eval_item=None)
            overlay_path = sdir / "overlay.png"
            cv2.imwrite(str(overlay_path), overlay)
            st_res["overlay_path"] = str(overlay_path)

            # Replace if station_id already exists, else append
            stations = [s for s in session["stations"] if s["station_id"] != stid]
            stations.append(st_res)
            session["stations"] = stations
            session["solution"] = None
            self._save_session(session_id, session)
            return {"ok": True, "station": st_res, "session": session}

    def add_station_from_payload(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        role = str(payload.get("role") or "fit")
        if role not in ("fit", "validation"):
            raise OpticalAxisError("role must be 'fit' or 'validation'", 400)
        off_b64 = payload.get("off_image_b64")
        on_b64 = payload.get("on_image_b64")
        if not off_b64 or not on_b64:
            raise OpticalAxisError("Both off_image_b64 and on_image_b64 are required", 400)
        off_img = _decode_image_b64(str(off_b64))
        on_img = _decode_image_b64(str(on_b64))
        off_meta = FrameMetadata.from_dict(payload.get("off_meta") or {})
        on_meta = FrameMetadata.from_dict(payload.get("on_meta") or {})
        pose_off_img = _decode_image_b64(str(payload["pose_off_image_b64"])) if payload.get("pose_off_image_b64") else None
        pose_on_img = _decode_image_b64(str(payload["pose_on_image_b64"])) if payload.get("pose_on_image_b64") else None
        pose_off_meta = FrameMetadata.from_dict(payload["pose_off_meta"]) if payload.get("pose_off_meta") else None
        pose_on_meta = FrameMetadata.from_dict(payload["pose_on_meta"]) if payload.get("pose_on_meta") else None
        hint = payload.get("placement_hint_mm")
        hint_val = None if (hint is None or hint == "") else float(hint)
        return self.add_station_images(
            session_id,
            station_id=payload.get("station_id"),
            role=role,
            off_img=off_img,
            on_img=on_img,
            off_meta=off_meta,
            on_meta=on_meta,
            pose_off_img=pose_off_img,
            pose_on_img=pose_on_img,
            pose_off_meta=pose_off_meta,
            pose_on_meta=pose_on_meta,
            placement_hint_mm=hint_val,
        )

    def populate_synthetic_replay(self, session_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Generate a complete 4-station synthetic replay (3 fit @ 500/700/1000mm + 1 validation @ 850mm)."""
        payload = payload or {}
        with self._lock:
            session = self._load_session(session_id)
            calib, cid, _ = self._load_active_calib(session.get("calib_path"))
            board_cfg = TargetBoardConfig.from_dict(session["board_cfg"])
            pose_cam = session["pose_camera"]
            spot_cam = session["spot_camera"]
            spot_intr = calib.cam0 if spot_cam == "cam0" else calib.cam1
            pose_intr = calib.cam0 if pose_cam == "cam0" else calib.cam1

            true_origin = payload.get("true_axis_origin_cam0_mm", [27.5, -18.0, 4.0])
            true_dir = payload.get("true_axis_dir_cam0", [0.012, -0.008, 1.0])
            # For temporary unknown-offset preset, simulate a small 1.2 mm unmeasured paper offset
            true_offset = board_cfg.effective_offset_mm if board_cfg.plane_offset_known else 1.2

            specs = [
                ("fit_500", "fit", 500.0, [26.0, -18.0, 505.0], (3.0, -2.0), 101),
                ("fit_700", "fit", 700.0, [32.0, -21.0, 705.0], (-4.0, 3.0), 102),
                ("fit_900", "fit", 900.0, [38.0, -24.0, 900.0], (3.0, 4.0), 103),
                ("val_600", "validation", 600.0, [29.0, -19.5, 600.0], (-3.0, -3.0), 104),
            ]
            for idx, (stid, role, hint, center, tilt, seed) in enumerate(specs, start=1):
                syn = render_synthetic_station_pair(
                    board_cfg=board_cfg,
                    calib=calib,
                    pose_camera=pose_cam,
                    spot_camera=spot_cam,
                    board_center_cam0_mm=center,
                    board_tilt_deg=tilt,
                    true_axis_origin_cam0_mm=true_origin,
                    true_axis_dir_cam0=true_dir,
                    true_plane_offset_mm=true_offset,
                    noise_seed=seed,
                )
                off_meta = FrameMetadata(
                    camera_id=spot_cam,
                    width=int(spot_intr.resolution[0]),
                    height=int(spot_intr.resolution[1]),
                    frame_seq=idx * 10,
                    timestamp_us=idx * 1_000_000,
                    calib_id=cid,
                    source_kind="synthetic",
                )
                on_meta = FrameMetadata(
                    camera_id=spot_cam,
                    width=int(spot_intr.resolution[0]),
                    height=int(spot_intr.resolution[1]),
                    frame_seq=idx * 10 + 1,
                    timestamp_us=idx * 1_000_000 + 40_000,
                    calib_id=cid,
                    source_kind="synthetic",
                )
                p_off_meta = None
                p_on_meta = None
                if pose_cam != spot_cam:
                    p_off_meta = FrameMetadata(
                        camera_id=pose_cam,
                        width=int(pose_intr.resolution[0]),
                        height=int(pose_intr.resolution[1]),
                        frame_seq=idx * 10,
                        timestamp_us=idx * 1_000_000,
                        calib_id=cid,
                        source_kind="synthetic",
                    )
                    p_on_meta = FrameMetadata(
                        camera_id=pose_cam,
                        width=int(pose_intr.resolution[0]),
                        height=int(pose_intr.resolution[1]),
                        frame_seq=idx * 10 + 1,
                        timestamp_us=idx * 1_000_000 + 40_000,
                        calib_id=cid,
                        source_kind="synthetic",
                    )
                self.add_station_images(
                    session_id,
                    station_id=stid,
                    role=role,
                    off_img=syn["off_img"],
                    on_img=syn["on_img"],
                    off_meta=off_meta,
                    on_meta=on_meta,
                    pose_off_img=syn["pose_off_img"] if pose_cam != spot_cam else None,
                    pose_on_img=syn["pose_on_img"] if pose_cam != spot_cam else None,
                    pose_off_meta=p_off_meta,
                    pose_on_meta=p_on_meta,
                    placement_hint_mm=hint,
                )
            return self.solve_session(session_id)

    def _board_http(self, method: str, path: str, body: dict[str, Any] | None = None) -> bytes:
        base = (self.daemon_url or "http://192.168.10.103:8765").rstrip("/")
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                return resp.read()
        except Exception as exc:
            raise OpticalAxisError(f"板端通信失败 ({base}{path}): {exc}", 502) from exc

    def _board_set_exposure(self, cam_idx: int, exposure: int) -> int:
        res = json.loads(
            self._board_http("POST", "/api/camera/exposure", {"cam": cam_idx, "exposure": int(exposure), "gain": -1})
        )
        if not res.get("ok"):
            raise OpticalAxisError(f"板端调曝光失败: {res.get('error', 'unknown')}", 502)
        return int(res.get("exposure", exposure))

    def _board_grab_raw_pair(self, calib_id: str) -> dict[str, tuple[np.ndarray, FrameMetadata]]:
        snap_id = f"oa_{uuid.uuid4().hex[:10]}"
        snap_res = json.loads(self._board_http("POST", "/api/trial/snapshot", {"snapshot_id": snap_id}))
        if not snap_res.get("ok"):
            raise OpticalAxisError(f"板端原始快照失败: {snap_res.get('error', 'trial snapshot disabled')}", 502)
        manifest = None
        for _ in range(30):
            try:
                manifest = json.loads(self._board_http("GET", f"/api/trial/snapshot/manifest?snapshot_id={snap_id}"))
                break
            except OpticalAxisError:
                time.sleep(0.05)
        if manifest is None:
            raise OpticalAxisError("等待板端快照 manifest 超时", 504)
        out: dict[str, tuple[np.ndarray, FrameMetadata]] = {}
        for cam_idx, cam_id in ((0, "cam0"), (1, "cam1")):
            cam_entry = manifest["cams"][cam_idx]
            raw_bytes = self._board_http("GET", f"/api/trial/snapshot/raw?snapshot_id={snap_id}&cam={cam_idx}")
            w, h, stride = int(cam_entry["width"]), int(cam_entry["height"]), int(cam_entry["stride"])
            phase = str(cam_entry.get("bayer_phase") or "BG10")
            if len(raw_bytes) >= stride * h and stride >= w * 2:
                raw16 = unpack_rkcif_raw12(raw_bytes, w, h, stride) >> 2
            else:
                raw16 = unpack_rkcif_raw10(raw_bytes, w, h, stride)
            flip_mode = "180" if int(cam_entry.get("flip_180") or 0) else "none"
            bgr = demosaic_and_normalize_raw10(
                raw16,
                pixelformat=phase,
                flip=flip_mode,
                auto_wb=False,
                gamma=1.0,
                auto_exposure=False,
            )
            meta = FrameMetadata(
                camera_id=cam_id,
                width=w,
                height=h,
                frame_seq=int(cam_entry.get("seq") or 0),
                timestamp_us=int(cam_entry.get("timestamp_us") or 0),
                flip_180=int(cam_entry.get("flip_180") or 0),
                calib_id=calib_id,
                exposure=None if not cam_entry.get("exposure") else float(cam_entry["exposure"]),
                gain=None if cam_entry.get("gain") is None else float(cam_entry["gain"]),
                source_kind="raw_snapshot",
            )
            out[cam_id] = (bgr, meta)
        return out

    def _board_grab_raw_frame(self, cam_id: str, calib_id: str) -> tuple[np.ndarray, FrameMetadata]:
        return self._board_grab_raw_pair(calib_id)[cam_id]

    def board_capture_off(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            calib, cid, _ = self._load_active_calib(session.get("calib_path"))
            board_cfg = TargetBoardConfig.from_dict(session["board_cfg"])
            stid = str(payload.get("station_id") or "fit_200")
            if not _SAFE_ID_RE.match(stid):
                raise OpticalAxisError("Invalid station_id", 400)
            pose_cam = session["pose_camera"]
            spot_cam = session["spot_camera"]
            pair = self._board_grab_raw_pair(cid)
            pose_img, pose_meta = pair[pose_cam]
            spot_img, spot_meta = pair[spot_cam]
            pose_intr = calib.cam0 if pose_cam == "cam0" else calib.cam1
            pose_qc = detect_charuco_and_pose(pose_img, board_cfg, pose_intr, QualityConfig())

            rz_3d_spot = None
            if pose_qc.get("receiver_zone_3d_cam_mm"):
                rz_3d_spot = [
                    transform_point_between_cameras(
                        np.asarray(pt, dtype=np.float64), pose_cam, spot_cam, calib
                    ).tolist()
                    for pt in pose_qc["receiver_zone_3d_cam_mm"]
                ]

            sdir = self._session_dir(session_id) / "stations" / stid
            sdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sdir / "staged_off.png"), spot_img)
            if pose_cam != spot_cam:
                cv2.imwrite(str(sdir / "staged_pose_off.png"), pose_img)
            _atomic_write_json(
                sdir / "staged_off_meta.json",
                {
                    "meta": spot_meta.to_dict(),
                    "pose_meta": pose_meta.to_dict(),
                    "pose_ok": bool(pose_qc["ok"]),
                    "reasons": pose_qc["reasons"],
                    "receiver_zone_3d_spot_mm": rz_3d_spot,
                },
            )
            return {
                "ok": True,
                "station_id": stid,
                "pose_camera": pose_cam,
                "spot_camera": spot_cam,
                "pose_ok": bool(pose_qc["ok"]),
                "reasons": pose_qc["reasons"],
                "n_markers": pose_qc["n_markers"],
                "n_corners": pose_qc["n_corners"],
                "exposure": spot_meta.exposure,
                "gain": spot_meta.gain,
            }

    def board_capture_on_auto_exposure(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            calib, cid, _ = self._load_active_calib(session.get("calib_path"))
            stid = str(payload.get("station_id") or "fit_200")
            role = str(payload.get("role") or "fit")
            hint = payload.get("placement_hint_mm")
            hint_val = None if (hint is None or hint == "") else float(hint)
            sdir = self._session_dir(session_id) / "stations" / stid
            off_path = sdir / "staged_off.png"
            off_meta_path = sdir / "staged_off_meta.json"
            if not off_path.is_file() or not off_meta_path.is_file():
                raise OpticalAxisError("请先点击「① 抓拍关光图 (OFF)」，再抓拍开光图", 400)
            off_img = cv2.imread(str(off_path), cv2.IMREAD_UNCHANGED)
            staged = json.loads(off_meta_path.read_text(encoding="utf-8"))
            off_meta = FrameMetadata.from_dict(staged["meta"])
            pose_off_meta = FrameMetadata.from_dict(staged["pose_meta"]) if staged.get("pose_meta") else off_meta
            pose_cam = session["pose_camera"]
            spot_cam = session["spot_camera"]
            pose_off_img = (
                cv2.imread(str(sdir / "staged_pose_off.png"), cv2.IMREAD_UNCHANGED)
                if pose_cam != spot_cam and (sdir / "staged_pose_off.png").is_file()
                else None
            )
            rz_3d = staged.get("receiver_zone_3d_spot_mm") or staged.get("receiver_zone_3d_cam_mm")
            if not rz_3d:
                raise OpticalAxisError("关光图未识别到完整四角标记，请重拍关光图", 400)

            spot_idx = 0 if spot_cam == "cam0" else 1
            spot_intr = calib.cam0 if spot_cam == "cam0" else calib.cam1
            rz_proj, _ = cv2.projectPoints(
                np.asarray(rz_3d, dtype=np.float64), np.zeros(3), np.zeros(3), spot_intr.K, spot_intr.dist_coeffs
            )
            start_exp = int(off_meta.exposure) if (off_meta.exposure and off_meta.exposure > 0) else (1500 if spot_idx == 1 else 1200)

            last_pose_pair: dict[str, Any] = {"img": None, "meta": None}

            def _grab_spot_and_pose() -> tuple[np.ndarray, FrameMetadata]:
                pair = self._board_grab_raw_pair(cid)
                last_pose_pair["img"], last_pose_pair["meta"] = pair[pose_cam]
                return pair[spot_cam]

            br = select_auto_exposure_bracket(
                grab_fn=_grab_spot_and_pose,
                set_exposure_fn=lambda e: self._board_set_exposure(spot_idx, e),
                receiver_poly_px=rz_proj.reshape(-1, 2),
                start_exposure=start_exp,
                min_exposure=16,
                max_steps=6,
                settle_fn=lambda: time.sleep(0.20),
            )
            res = self.add_station_images(
                session_id,
                station_id=stid,
                role=role,
                off_img=off_img,
                on_img=br["on_img"],
                off_meta=off_meta,
                on_meta=br["on_meta"],
                pose_off_img=pose_off_img,
                pose_on_img=last_pose_pair["img"] if pose_cam != spot_cam else br["high_exp_on_img"],
                pose_off_meta=pose_off_meta if pose_cam != spot_cam else None,
                pose_on_meta=last_pose_pair["meta"] if pose_cam != spot_cam else None,
                placement_hint_mm=hint_val,
            )
            res["bracket_steps"] = br["bracket_steps"]
            res["start_exposure"] = br["start_exposure"]
            res["final_exposure"] = br["final_exposure"]
            return res

    def delete_station(self, session_id: str, station_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            session["stations"] = [s for s in session["stations"] if s["station_id"] != station_id]
            session["solution"] = None
            self._save_session(session_id, session)
            return {"ok": True, "session": session}

    def solve_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            calib, cid, _ = self._load_active_calib(session.get("calib_path"))
            board_cfg = TargetBoardConfig.from_dict(session["board_cfg"])
            try:
                sol = fit_and_validate_optical_axis(
                    session["stations"],
                    board_cfg=board_cfg,
                    calib=calib,
                    calib_id=cid,
                    spot_camera=session["spot_camera"],
                    error_threshold_mm=session.get("error_threshold_mm"),
                )
            except ValueError as exc:
                raise OpticalAxisError(str(exc), 400) from exc

            # Re-render overlays with predicted center + error vector
            eval_map = {e["station_id"]: e for e in (sol["fit_residuals"] + sol["validation_results"])}
            for st in session["stations"]:
                on_p = st.get("on_image_path")
                ov_p = st.get("overlay_path")
                if on_p and ov_p and Path(on_p).is_file():
                    on_img = cv2.imread(on_p, cv2.IMREAD_UNCHANGED)
                    if on_img is not None:
                        ov = render_station_overlay(on_img, st, eval_item=eval_map.get(st["station_id"]))
                        cv2.imwrite(ov_p, ov)

            session["solution"] = sol
            self._save_session(session_id, session)
            return {"ok": True, "solution": sol, "session": session}

    def get_overlay_png(self, session_id: str, station_id: str) -> bytes:
        with self._lock:
            session = self._load_session(session_id)
            for st in session["stations"]:
                if st["station_id"] == station_id:
                    ov_p = st.get("overlay_path")
                    if ov_p and Path(ov_p).is_file():
                        return Path(ov_p).read_bytes()
            raise OpticalAxisError(f"Overlay not found for station {station_id}", 404)

    def export_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._load_session(session_id)
            export_obj = {
                "export_version": "1.0.0",
                "exported_at": _utc_now(),
                "scope_notice": "STATIC_OPTICAL_AXIS_CALIB_ONLY (NOT stereo calibration, NOT #4 eye-zone safety certification)",
                "auto_apply_to_board": False,
                "session": session,
            }
            out_path = self._session_dir(session_id) / "optical_axis_export.json"
            _atomic_write_json(out_path, export_obj)
            export_obj["export_path"] = str(out_path)
            return export_obj


def render_optical_axis_html() -> str:
    """Self-contained foolproof 3-step Web Studio page for Real NIR Optical Axis Calibration (v1).

    Hard UI invariants:
    - ZERO motor control or light-on buttons.
    - Explicit banner distinguishing static optical axis calib from stereo calib & #4 eye safety cert.
    - User only picks target preset + enters square size (mm) + uploads 4 guided OFF/ON station pairs
      (3 Fit + 1 Independent Validation). All engineer parameters live in a collapsed Advanced drawer.
    """
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>真实近红外光轴标定（v1） · DualVision Web Studio</title>
<style>
:root{
  --bg:#0b1120; --panel:#111a2e; --card:#15223b; --line:#233352;
  --text:#e6edf7; --muted:#93a4c3; --mint:#34d399; --cyan:#38bdf8;
  --amber:#fbbf24; --rose:#fb7185;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;font-size:13px;line-height:1.5}
a{color:var(--cyan)}
.topbar{display:flex;align-items:center;gap:10px;padding:10px 18px;background:#0e172a;border-bottom:1px solid var(--line);flex-wrap:wrap}
.topbar h1{margin:0;font-size:16px;font-weight:700}
.pill{display:inline-flex;align-items:center;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--line);background:#172540}
.pill.warn{border-color:#92400e;background:#2b1b0e;color:var(--amber)}
.pill.ok{border-color:#065f46;background:#0b2b22;color:var(--mint)}
.pill.err{border-color:#9f1239;background:#2e0f1c;color:var(--rose)}
.pill.info{border-color:#0369a1;background:#0c243a;color:var(--cyan)}
.banner{padding:8px 18px;background:#1d160b;border-bottom:1px solid #5c3a10;color:#fcd34d;font-size:12px}
.layout{display:grid;grid-template-columns:410px 1fr;gap:16px;padding:16px 18px;max-width:1600px;margin:0 auto}
@media(max-width:1080px){.layout{grid-template-columns:1fr}}
.col{display:flex;flex-direction:column;gap:12px;min-width:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.step-hdr{display:flex;align-items:center;gap:8px;margin-bottom:10px}
.step-num{width:22px;height:22px;border-radius:50%;background:#0369a1;color:#fff;font-size:12px;font-weight:700;display:inline-flex;align-items:center;justify-content:center;flex-shrink:0}
.step-hdr strong{font-size:14px}
.preset-cards{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}
.pcard{cursor:pointer;border:1.5px solid var(--line);background:#0d1629;border-radius:8px;padding:9px 10px;transition:all .15s}
.pcard:hover{border-color:#3b5998}
.pcard.active{border-color:var(--cyan);background:#0f223d}
.pcard .pt{font-weight:700;font-size:12.5px;margin-bottom:3px}
.pcard .pd{font-size:11px;color:var(--muted)}
.slot-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}
.slot{cursor:pointer;border:1.5px solid var(--line);background:#0d1629;border-radius:8px;padding:8px 10px;text-align:left;color:var(--text)}
.slot.active{border-color:var(--cyan);background:#0f223d}
.slot.done{border-color:#059669;background:#0a241d}
.slot.bad{border-color:#e11d48;background:#2a0f1b}
.slot .st-top{display:flex;justify-content:space-between;align-items:center;font-weight:700;font-size:12px}
.slot .st-sub{font-size:11px;color:var(--muted);margin-top:2px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}
label{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
input,select{background:#0b1325;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:7px 9px;font-size:13px}
input[type=file]{padding:5px;font-size:11.5px}
input[type=checkbox]{width:auto}
.chk{flex-direction:row;align-items:center;gap:6px;color:var(--text);font-size:12px}
.btn{cursor:pointer;border:1px solid var(--line);background:#1b2c4c;color:var(--text);padding:8px 12px;border-radius:7px;font-size:12.5px;font-weight:600}
.btn:hover{background:#233860}
.btn.primary{background:#0284c7;border-color:#0ea5e9;color:#fff}
.btn.mint{background:#059669;border-color:#10b981;color:#fff}
.btn.amber{background:#92400e;border-color:#d97706;color:#fff}
.btn.lg{padding:10px 14px;font-size:13.5px;width:100%}
.btn:disabled{opacity:.4;cursor:not-allowed}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
details{margin-top:8px;border:1px solid var(--line);border-radius:7px;padding:7px 10px;background:#0c1425}
summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600}
.note{font-size:11.5px;color:var(--muted)}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}
.overlay-wrap{background:#070c18;border:1px solid var(--line);border-radius:8px;min-height:360px;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative}
.overlay-wrap img{max-width:100%;height:auto;display:block}
.tab-bar{display:flex;gap:6px;align-items:center}
.tab-btn{cursor:pointer;border:1px solid var(--line);background:#0d1629;color:var(--muted);padding:4px 10px;border-radius:6px;font-size:12px;font-weight:600}
.tab-btn.active{background:#0369a1;border-color:#0ea5e9;color:#fff}
.big-res{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:12px}
.metric{background:#0c1528;border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.metric .mk{font-size:11px;color:var(--muted)}
.metric .mv{font-size:17px;font-weight:700;margin-top:3px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:7px 8px;border-bottom:1px solid #1c2a44;text-align:left}
th{color:var(--muted);font-size:11px}
.kv{display:grid;grid-template-columns:150px 1fr;gap:5px 10px;font-size:12px}
.kv .k{color:var(--muted)}
.kv .v{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
</style>
</head>
<body>
<div class="topbar">
  <h1>真实近红外光轴标定</h1>
  <span class="pill info">静态单光轴标定</span>
  <span class="pill warn">纯离线分析 · 不含开光/电机按钮</span>
  <span class="pill" id="top-calib">双目标定加载中…</span>
  <div style="margin-left:auto" class="row">
    <a class="btn" href="/" style="text-decoration:none">← 返回首页</a>
    <a class="btn" href="/formal-calib" style="text-decoration:none">双目标定</a>
  </div>
</div>

<div class="banner">
  <strong>使用提醒：</strong>固定设备、相机和光头，<strong>只移动靶板</strong>。本页仅用于静态光轴标定（<strong>不是双目标定，也不是第 4 项眼区安全认证</strong>），结果仅导出本地 JSON，不会自动改写板端参数。
</div>

<div class="layout">
  <!-- LEFT COLUMN: Simple 3-step wizard -->
  <div class="col">
    <!-- STEP 1 -->
    <div class="card">
      <div class="step-hdr">
        <span class="step-num">1</span>
        <strong>选靶板，填方格实际大小</strong>
        <span class="pill" id="preset-badge" style="margin-left:auto">临时粗测</span>
      </div>

      <div class="preset-cards">
        <div class="pcard active" id="pcard-screen" onclick="selectPreset('screen_matte_paper')">
          <div class="pt">① MacBook 屏幕 + 哑光纸</div>
          <div class="pd">中间贴纸、四角露码<br>偏移未知（仅粗测）</div>
        </div>
        <div class="pcard" id="pcard-formal" onclick="selectPreset('formal_rigid_board')">
          <div class="pt">② 正式硬质靶板</div>
          <div class="pd">四周有码、中央留白<br>共面核实后可正式验收</div>
        </div>
      </div>

      <div class="grid2" style="margin-bottom:10px">
        <label>单个 ArUco 方格边长 (mm)
          <input id="in-sq" type="number" step="0.1" value="40.0">
        </label>
        <label>验收合格门槛 (mm，可不填)
          <input id="in-thr" type="number" step="0.1" placeholder="不填则只看误差数值">
        </label>
      </div>

      <div class="row" style="margin-bottom:6px">
        <button class="btn primary" id="btn-new-session" style="flex:1">开始新标定</button>
        <button class="btn amber" id="btn-syn-replay" disabled>一键离线演示</button>
      </div>
      <div class="note" id="session-meta">点「开始新标定」后即可按步骤导入照片（其他内参、字典、相机映射均已自动配好）</div>

      <details>
        <summary>高级设置（一般不用改：字典 / 行列 / 偏移 / 相机）</summary>
        <div style="margin-top:8px;display:flex;flex-direction:column;gap:8px">
          <div class="grid3">
            <label>字典
              <select id="sel-dict">
                <option value="DICT_5X5_100">DICT_5X5_100</option>
                <option value="DICT_5X5_250">DICT_5X5_250</option>
                <option value="DICT_4X4_100">DICT_4X4_100</option>
                <option value="DICT_6X6_250">DICT_6X6_250</option>
              </select>
            </label>
            <label>列数<input id="in-sx" type="number" value="7" min="4" max="20"></label>
            <label>行数<input id="in-sy" type="number" value="5" min="4" max="20"></label>
          </div>
          <div class="grid2">
            <label>标记边长 (mm，默认 0.75×方格)<input id="in-mk" type="number" step="0.05" value="30.0"></label>
            <label>图案面→接光面偏移 (mm)<input id="in-off" type="number" step="0.1" placeholder="未知留空"></label>
          </div>
          <div class="grid2">
            <label>定位相机 (有IR-cut看靶板)<select id="sel-pose-cam"><option value="cam0" selected>cam0 (广角)</option><option value="cam1">cam1 (长焦)</option></select></label>
            <label>拍光斑相机 (无IR-cut看红外)<select id="sel-spot-cam"><option value="cam0">cam0 (广角)</option><option value="cam1" selected>cam1 (长焦)</option></select></label>
          </div>
          <div class="row">
            <label class="chk"><input id="chk-off-known" type="checkbox"> 偏移已实测</label>
            <label class="chk"><input id="chk-coplanar" type="checkbox"> 已核实共面</label>
            <label class="chk"><input id="chk-temp" type="checkbox" checked> 临时靶</label>
          </div>
        </div>
      </details>
    </div>

    <!-- STEP 2 -->
    <div class="card">
      <div class="step-hdr">
        <span class="step-num">2</span>
        <strong>按顺序上传 4 个位置的关光 / 开光图</strong>
      </div>
      <div class="note" style="margin-bottom:8px">
        前 3 个位置用来算光轴（建议摆在约 50 / 70 / 90 cm），第 4 个位置专门做独立验收（建议 60 cm，绝不参与拟合）。每个位置<strong>先拍关光图，保持靶板不动再拍开光图</strong>。
      </div>

      <div class="slot-grid" id="slot-grid">
        <button class="slot active" id="slot-fit_500" onclick="pickSlot('fit_500','fit',500)">
          <div class="st-top"><span>位置 1（拟合）</span><span id="sbadge-fit_500">待抓拍</span></div>
          <div class="st-sub">建议距光口约 50 cm (500 mm)</div>
        </button>
        <button class="slot" id="slot-fit_700" onclick="pickSlot('fit_700','fit',700)">
          <div class="st-top"><span>位置 2（拟合）</span><span id="sbadge-fit_700">待抓拍</span></div>
          <div class="st-sub">建议距光口约 70 cm (700 mm)</div>
        </button>
        <button class="slot" id="slot-fit_900" onclick="pickSlot('fit_900','fit',900)">
          <div class="st-top"><span>位置 3（拟合）</span><span id="sbadge-fit_900">待抓拍</span></div>
          <div class="st-sub">建议距光口约 90 cm (900 mm)</div>
        </button>
        <button class="slot" id="slot-val_600" onclick="pickSlot('val_600','validation',600)">
          <div class="st-top"><span>位置 4（独立验收）</span><span id="sbadge-val_600">待抓拍</span></div>
          <div class="st-sub">建议距光口约 60 cm (600 mm)</div>
        </button>
      </div>

      <div style="background:#0c1426;border:1px solid var(--line);border-radius:8px;padding:10px;margin-bottom:8px">
        <div class="row" style="justify-content:space-between;margin-bottom:8px">
          <strong id="cur-slot-title">当前：位置 1（拟合）</strong>
          <label style="flex-direction:row;align-items:center;gap:6px">大致距离(mm)
            <input id="st-hint" type="number" step="50" value="500" style="width:82px;padding:4px 6px">
          </label>
        </div>
        <div class="row" style="margin-bottom:8px">
          <button class="btn primary" id="btn-cap-off" style="flex:1" disabled>① 板端抓拍关光图 (OFF)</button>
          <button class="btn mint" id="btn-cap-on" style="flex:1" disabled>② 板端抓拍开光图 (ON · 自动防过曝)</button>
        </div>
        <details style="margin-top:0">
          <summary>或者：从电脑本地上传已有照片（离线）</summary>
          <div class="grid2" style="margin:8px 0">
            <label>① 关光图 (OFF)<input id="file-off" type="file" accept="image/png,image/jpeg"></label>
            <label>② 同位开光图 (ON)<input id="file-on" type="file" accept="image/png,image/jpeg"></label>
          </div>
          <button class="btn lg" id="btn-upload-station" disabled>上传并自动质检这个位置</button>
        </details>
      </div>
      <div class="note" id="op-msg" style="min-height:18px"></div>
    </div>

    <!-- STEP 3 -->
    <div class="card">
      <div class="step-hdr">
        <span class="step-num">3</span>
        <strong>一键算光轴 &amp; 导出结果</strong>
      </div>
      <div class="row">
        <button class="btn primary" id="btn-solve" style="flex:1" disabled>一键计算三维光轴</button>
        <button class="btn" id="btn-export" disabled>导出 JSON 报告</button>
      </div>
      <details style="margin-top:10px">
        <summary>历史标定记录</summary>
        <div id="session-list" class="note" style="margin-top:6px">加载中…</div>
      </details>
    </div>
  </div>

  <!-- RIGHT COLUMN: Overlay Visual + Plain Results -->
  <div class="col">
    <div class="card">
      <div class="step-hdr" style="justify-content:space-between;flex-wrap:wrap;gap:8px">
        <div class="tab-bar">
          <button class="tab-btn active" id="tab-live" onclick="setViewTab('live')">📹 实时摆靶画面</button>
          <button class="tab-btn" id="tab-overlay" onclick="setViewTab('overlay')">🎯 质检叠加图</button>
          <span class="note" id="view-hint" style="margin-left:4px">实时流仅用于摆靶对齐，抓拍仍取板端全分辨率 RAW 原图</span>
        </div>
        <span class="pill" id="ov-badge">实时预览 · cam0</span>
      </div>
      <div class="overlay-wrap" id="live-wrap" style="padding:8px">
        <div class="grid2" style="width:100%">
          <div>
            <div class="note" style="margin-bottom:4px">cam0 广角（看靶板四角 ChArUco）</div>
            <img id="live-cam0-img" alt="cam0 实时画面加载中…" style="width:100%;border-radius:6px;border:1px solid var(--line)">
          </div>
          <div>
            <div class="note" style="margin-bottom:4px">cam1 长焦（无 IR-cut · 看红外光斑）</div>
            <img id="live-cam1-img" alt="cam1 实时画面加载中…" style="width:100%;border-radius:6px;border:1px solid var(--line)">
          </div>
        </div>
      </div>
      <div class="overlay-wrap" id="ov-wrap" style="display:none">
        <span class="note">抓拍任意位置后，这里会自动画出四角标记、实测光斑（橙叉 MEAS）和预测光轴（绿圈 PRED）</span>
      </div>
    </div>

    <div class="card">
      <div class="step-hdr" style="justify-content:space-between">
        <strong>标定结论与独立验收误差</strong>
        <span class="pill" id="verdict-pill">未计算</span>
      </div>

      <div class="big-res">
        <div class="metric">
          <div class="mk">独立验收总误差（越小越准）</div>
          <div class="mv" id="m-val-err">--</div>
        </div>
        <div class="metric">
          <div class="mk">横向 / 纵向误差 (mm)</div>
          <div class="mv" id="m-val-xy">--</div>
        </div>
        <div class="metric">
          <div class="mk">拟合组直线残差 RMS</div>
          <div class="mv" id="m-fit-rms">--</div>
        </div>
      </div>

      <div class="note" id="out-verdict-note" style="margin-bottom:10px;color:#cbd5e1"></div>

      <table>
        <thead>
          <tr><th>位置</th><th>分组</th><th>质检状态</th><th>识别详情</th><th>操作</th></tr>
        </thead>
        <tbody id="st-tbody"><tr><td colspan="5" class="note">暂无已上传位置</td></tr></tbody>
      </table>

      <details style="margin-top:10px">
        <summary>三维光轴数值参数（cam0 光学坐标系，单位 mm）</summary>
        <div class="kv" style="margin-top:8px">
          <span class="k">坐标系约定</span><span class="v">cam0_optical_rhs_mm (+X右, +Y下, +Z前)</span>
          <span class="k">轴上一点 (Z=0, mm)</span><span class="v" id="out-origin">--</span>
          <span class="k">单位方向 (+Z出射)</span><span class="v" id="out-dir">--</span>
        </div>
      </details>
    </div>
  </div>
</div>

<script>
let INFO = null;
let CUR_PRESET = 'screen_matte_paper';
let CUR_SESSION = null;
let SELECTED_STATION = null;
let CUR_VIEW_TAB = 'live';
let LIVE_BUSY = false;
let CUR_SLOT = {id: 'fit_500', role: 'fit', hint: 500, label: '位置 1（拟合）'};

function setViewTab(tab){
  CUR_VIEW_TAB = tab;
  $('tab-live').classList.toggle('active', tab === 'live');
  $('tab-overlay').classList.toggle('active', tab === 'overlay');
  $('live-wrap').style.display = (tab === 'live') ? 'flex' : 'none';
  $('ov-wrap').style.display = (tab === 'overlay') ? 'flex' : 'none';
  if(tab === 'live'){
    const cam = (CUR_SESSION && CUR_SESSION.spot_camera) || $('sel-spot-cam').value || 'cam0';
    $('ov-badge').textContent = '实时预览 · ' + cam;
    $('view-hint').textContent = '实时流仅用于摆靶对齐，抓拍仍取板端全分辨率 RAW 原图';
  } else {
    $('ov-badge').textContent = SELECTED_STATION ? (SLOT_LABELS[SELECTED_STATION] || SELECTED_STATION) : '未选择';
    $('view-hint').textContent = '青框=四角码 · 绿叉=角点 · 橙叉 MEAS=实测光斑 · 绿圈 PRED=预测光轴';
  }
}

function pollLivePreview(){
  if(CUR_VIEW_TAB !== 'live' || document.hidden || LIVE_BUSY) return;
  const img0 = $('live-cam0-img');
  const img1 = $('live-cam1-img');
  if(!img0 || !img1) return;
  LIVE_BUSY = true;
  let done = 0;
  const fin = () => { if(++done >= 2) LIVE_BUSY = false; };
  const n0 = new Image(), n1 = new Image();
  n0.onload = () => { img0.src = n0.src; fin(); }; n0.onerror = fin;
  n1.onload = () => { img1.src = n1.src; fin(); }; n1.onerror = fin;
  const t = Date.now();
  n0.src = `/api/formal-calib/preview/cam0?mode=live&t=${t}`;
  n1.src = `/api/formal-calib/preview/cam1?mode=live&t=${t}`;
}
setInterval(pollLivePreview, 220);

const SLOT_LABELS = {
  fit_500: '位置 1（拟合）',
  fit_700: '位置 2（拟合）',
  fit_900: '位置 3（拟合）',
  val_600: '位置 4（独立验收）'
};

function $(id){ return document.getElementById(id); }

function translateReason(r){
  if(r.includes('spot_overexposed_saturated')) return '光斑过曝饱和，请调低曝光或电流重拍';
  if(r.includes('spot_truncated_at_boundary')) return '光斑贴近接光区边缘被截断，请移到中央重拍';
  if(r.includes('board_moved_between_off_on')) return '关光和开光两张图之间靶板动了，请扶稳重拍';
  if(r.includes('corner_quadrants_incomplete')) return '四角标记没拍全，请确保四个角完整入画';
  if(r.includes('insufficient_markers') || r.includes('insufficient_charuco_corners')) return '识别到的标记太少，请对焦清晰并露出四角';
  if(r.includes('camera_id_mismatch')) return '相机编号不匹配';
  if(r.includes('calib_resolution_mismatch')) return '图片分辨率与双目标定不一致（不可用缩略图）';
  if(r.includes('preview_jpeg_forbidden')) return '禁止使用网页缩略图，请用原始图';
  if(r.includes('spot_too_weak') || r.includes('spot_low_snr')) return '没看到明显光斑，请确认开光图已点亮';
  return r;
}

async function api(method, url, body){
  const opts = {method, headers:{}};
  if(body !== undefined){
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(url, opts);
  const data = await r.json();
  if(!r.ok || data.ok === false) throw new Error(data.error || ('HTTP ' + r.status));
  return data;
}

function selectPreset(presetId){
  CUR_PRESET = presetId;
  $('pcard-screen').classList.toggle('active', presetId === 'screen_matte_paper');
  $('pcard-formal').classList.toggle('active', presetId === 'formal_rigid_board');
  if(!INFO) return;
  const p = (INFO.presets || []).find(x => x.preset_id === presetId);
  if(!p) return;
  $('sel-dict').value = p.dictionary;
  $('in-sx').value = p.squares_x;
  $('in-sy').value = p.squares_y;
  $('in-sq').value = p.square_mm;
  $('in-mk').value = p.marker_mm;
  $('in-off').value = (p.plane_offset_mm === null || p.plane_offset_mm === undefined) ? '' : p.plane_offset_mm;
  $('chk-off-known').checked = !!p.plane_offset_known;
  $('chk-coplanar').checked = !!p.coplanar_verified;
  $('chk-temp').checked = !!p.is_temporary;
  const badge = $('preset-badge');
  badge.textContent = p.is_temporary ? '临时粗测' : '正式硬板';
  badge.className = 'pill ' + (p.is_temporary ? 'warn' : 'ok');
}

$('in-sq').addEventListener('input', () => {
  const sq = Number($('in-sq').value);
  if(sq > 0) $('in-mk').value = (sq * 0.75).toFixed(2);
});

function pickSlot(id, role, hint){
  CUR_SLOT = {id, role, hint, label: SLOT_LABELS[id] || id};
  document.querySelectorAll('.slot').forEach(el => el.classList.remove('active'));
  const el = $('slot-' + id);
  if(el) el.classList.add('active');
  $('cur-slot-title').textContent = '当前：' + CUR_SLOT.label;
  $('st-hint').value = hint;
  if(CUR_SESSION && (CUR_SESSION.stations || []).find(x => x.station_id === id)){
    selectOverlay(id);
  } else {
    setViewTab('live');
  }
}

function collectBoardCfg(){
  const base = (INFO.presets || []).find(x => x.preset_id === CUR_PRESET) || {};
  const offRaw = $('in-off').value.trim();
  const sq = Number($('in-sq').value);
  return {
    preset_id: CUR_PRESET,
    display_name: base.display_name || CUR_PRESET,
    dictionary: $('sel-dict').value,
    squares_x: Number($('in-sx').value),
    squares_y: Number($('in-sy').value),
    square_mm: sq,
    marker_mm: Number($('in-mk').value) || Number((sq * 0.75).toFixed(2)),
    receiver_zone_norm: base.receiver_zone_norm || [0.24, 0.24, 0.76, 0.76],
    plane_offset_mm: offRaw === '' ? null : Number(offRaw),
    plane_offset_known: $('chk-off-known').checked,
    coplanar_verified: $('chk-coplanar').checked,
    is_temporary: $('chk-temp').checked,
    notes: base.notes || ''
  };
}

function renderSession(s){
  CUR_SESSION = s;
  $('btn-syn-replay').disabled = !s;
  $('btn-cap-off').disabled = !s;
  $('btn-cap-on').disabled = !s;
  $('btn-upload-station').disabled = !s;
  $('btn-solve').disabled = !s;
  $('btn-export').disabled = !s;
  if(!s) return;

  // Sync preset UI to loaded session
  if(s.board_cfg && s.board_cfg.preset_id){
    CUR_PRESET = s.board_cfg.preset_id;
    $('pcard-screen').classList.toggle('active', CUR_PRESET === 'screen_matte_paper');
    $('pcard-formal').classList.toggle('active', CUR_PRESET === 'formal_rigid_board');
    $('in-sq').value = s.board_cfg.square_mm;
    $('in-mk').value = s.board_cfg.marker_mm;
    const badge = $('preset-badge');
    badge.textContent = s.board_cfg.is_temporary ? '临时粗测' : '正式硬板';
    badge.className = 'pill ' + (s.board_cfg.is_temporary ? 'warn' : 'ok');
  }
  $('session-meta').textContent = `当前会话：${s.session_id}（方格 ${s.board_cfg.square_mm} mm · 相机 ${s.spot_camera}）`;

  const stations = s.stations || [];
  const byId = Object.fromEntries(stations.map(x => [x.station_id, x]));
  ['fit_500','fit_700','fit_900','val_600'].forEach(id => {
    const btn = $('slot-' + id);
    const bdg = $('sbadge-' + id);
    if(!btn || !bdg) return;
    btn.classList.remove('done','bad');
    const st = byId[id];
    if(!st){ bdg.textContent = '待上传'; bdg.style.color = ''; }
    else if(st.ok){ btn.classList.add('done'); bdg.textContent = '✓ 合格'; bdg.style.color = '#34d399'; }
    else { btn.classList.add('bad'); bdg.textContent = '✗ 需重拍'; bdg.style.color = '#fb7185'; }
  });

  const tb = $('st-tbody');
  if(!stations.length){
    tb.innerHTML = '<tr><td colspan="5" class="note">暂无已上传位置</td></tr>';
  } else {
    tb.innerHTML = stations.map(st => {
      const pq = st.pose_qc || {};
      const roleTag = st.role === 'fit' ? '<span class="pill info">拟合</span>' : '<span class="pill warn">独立验收</span>';
      const statusHtml = st.ok
        ? '<span class="pill ok">✓ 合格</span>'
        : `<span class="pill err">✗ ${(st.reasons||[]).map(translateReason).join('；')}</span>`;
      const detail = st.ok ? `识别到 ${pq.n_markers} 码 / ${pq.n_corners} 角点` : '--';
      return `<tr>
        <td><strong>${SLOT_LABELS[st.station_id] || st.station_id}</strong></td>
        <td>${roleTag}</td>
        <td>${statusHtml}</td>
        <td class="note">${detail}</td>
        <td><button class="btn" style="padding:4px 8px;font-size:11px" onclick="selectOverlay('${st.station_id}')">看图</button></td>
      </tr>`;
    }).join('');
  }

  const sol = s.solution;
  if(!sol){
    $('verdict-pill').textContent = '未计算';
    $('verdict-pill').className = 'pill';
    $('m-val-err').textContent = '--';
    $('m-val-xy').textContent = '--';
    $('m-fit-rms').textContent = '--';
    $('out-verdict-note').textContent = '上传完 3 个拟合位置 + 1 个独立验收位置后，点击左侧「一键计算三维光轴」。';
    $('out-origin').textContent = '--';
    $('out-dir').textContent = '--';
  } else {
    const vMap = {
      PASS: ['通过 (PASS)', 'ok'],
      FAIL: ['超差 (FAIL)', 'err'],
      COARSE_ONLY: ['粗测完成（临时靶不可正式通过）', 'warn'],
      NUMERIC_ONLY: ['已算完（未设门槛，仅报数值）', 'info'],
      NO_VALIDATION_STATION: ['缺少独立验收位', 'warn']
    };
    const [vtxt, vcls] = vMap[sol.verdict] || [sol.verdict, ''];
    $('verdict-pill').textContent = vtxt;
    $('verdict-pill').className = 'pill ' + vcls;
    const vr = (sol.validation_results || [])[0];
    $('m-val-err').textContent = vr ? (vr.total_err_mm.toFixed(2) + ' mm') : '--';
    $('m-val-xy').textContent = vr ? (`${vr.lateral_err_mm>=0?'+':''}${vr.lateral_err_mm.toFixed(2)} / ${vr.vertical_err_mm>=0?'+':''}${vr.vertical_err_mm.toFixed(2)}`) : '--';
    $('m-fit-rms').textContent = sol.fit_summary.rms_ortho_residual_mm.toFixed(3) + ' mm';
    $('out-verdict-note').textContent = sol.verdict_note || '';
    $('out-origin').textContent = '[' + sol.axis.point_on_axis_z0_mm.map(v => v.toFixed(3)).join(', ') + '] mm';
    $('out-dir').textContent = '[' + sol.axis.unit_dir.map(v => v.toFixed(6)).join(', ') + ']';
  }

  if(stations.length && (!SELECTED_STATION || !byId[SELECTED_STATION])){
    const preferred = byId['val_600'] || stations[stations.length - 1];
    selectOverlay(preferred.station_id);
  } else if(SELECTED_STATION){
    selectOverlay(SELECTED_STATION);
  }
}

function selectOverlay(stationId){
  if(!CUR_SESSION) return;
  SELECTED_STATION = stationId;
  setViewTab('overlay');
  $('ov-badge').textContent = SLOT_LABELS[stationId] || stationId;
  const ts = Date.now();
  $('ov-wrap').innerHTML = `<img src="/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/stations/${encodeURIComponent(stationId)}/overlay.png?t=${ts}" alt="overlay">`;
}

function readFileAsDataURL(file){
  return new Promise((resolve, reject) => {
    const fr = new FileReader();
    fr.onload = () => resolve(fr.result);
    fr.onerror = reject;
    fr.readAsDataURL(file);
  });
}

async function refreshInfo(){
  INFO = await api('GET', '/api/optical-axis/info');
  const c = INFO.calibration || {};
  $('top-calib').textContent = c.loaded ? `已复用双目标定 · 基线 ${c.baseline_mm.toFixed(2)} mm` : ('未找到双目标定');
  selectPreset(CUR_PRESET);
  const sl = INFO.sessions || [];
  $('session-list').innerHTML = sl.length ? sl.map(x =>
    `<div style="margin-bottom:4px"><a href="#" onclick="loadSession('${x.session_id}');return false" class="mono">${x.session_id}</a> · ${x.preset_id} · ${x.station_count}位 ${x.verdict ? '('+x.verdict+')' : ''}</div>`
  ).join('') : '暂无历史记录';
}

async function loadSession(sid){
  const res = await api('GET', `/api/optical-axis/sessions/${encodeURIComponent(sid)}`);
  SELECTED_STATION = null;
  renderSession(res.session);
}

$('btn-new-session').addEventListener('click', async () => {
  try{
    const thrRaw = $('in-thr').value.trim();
    const res = await api('POST', '/api/optical-axis/sessions', {
      board_cfg: collectBoardCfg(),
      pose_camera: $('sel-pose-cam').value,
      spot_camera: $('sel-spot-cam').value,
      error_threshold_mm: thrRaw === '' ? null : Number(thrRaw)
    });
    SELECTED_STATION = null;
    renderSession(res.session);
    $('op-msg').textContent = '会话已建好！现在可以按顺序上传 4 个位置的照片，或点「一键离线演示」。';
    refreshInfo();
  }catch(e){ $('op-msg').textContent = '创建失败：' + e.message; }
});

$('btn-syn-replay').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  try{
    $('op-msg').textContent = '正在用离线合成图演示完整 4 位置标定…';
    const res = await api('POST', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/synthetic-replay`, {});
    SELECTED_STATION = null;
    renderSession(res.session);
    $('op-msg').textContent = '离线演示完成（合成数据，非实拍）。';
    refreshInfo();
  }catch(e){ $('op-msg').textContent = '演示失败：' + e.message; }
});

$('btn-cap-off').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  try{
    $('op-msg').textContent = `正在从板端抓拍 ${CUR_SLOT.label} 关光图…`;
    const res = await api('POST', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/board-capture-off`, {
      station_id: CUR_SLOT.id
    });
    $('op-msg').textContent = res.pose_ok
      ? `${CUR_SLOT.label} 关光图已抓好（识别 ${res.n_markers} 码 / 曝光 ${res.exposure || '--'}），请保持靶板不动、开光后点「② 板端抓拍开光图」。`
      : `关光图未过质检：${(res.reasons||[]).map(translateReason).join('；')}`;
  }catch(e){ $('op-msg').textContent = '板端抓拍关光图失败：' + e.message; }
});

$('btn-cap-on').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  try{
    $('op-msg').textContent = `正在从板端抓拍 ${CUR_SLOT.label} 开光图（如过曝会自动降曝光重拍）…`;
    const res = await api('POST', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/board-capture-on`, {
      station_id: CUR_SLOT.id,
      role: CUR_SLOT.role,
      placement_hint_mm: $('st-hint').value.trim() === '' ? null : Number($('st-hint').value)
    });
    renderSession(res.session);
    selectOverlay(res.station.station_id);
    const trace = (res.bracket_steps || []).map(x => `${x.exposure}${x.overexposed?'(过曝)':'(OK)'}`).join(' → ');
    $('op-msg').textContent = res.station.ok
      ? `${CUR_SLOT.label} 合格！自动曝光阶梯：${trace}`
      : `${CUR_SLOT.label} 需重拍（曝光阶梯 ${trace}）：${(res.station.reasons||[]).map(translateReason).join('；')}`;
  }catch(e){ $('op-msg').textContent = '板端抓拍开光图失败：' + e.message; }
});

$('btn-upload-station').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  const fOff = $('file-off').files[0];
  const fOn = $('file-on').files[0];
  if(!fOff || !fOn){ $('op-msg').textContent = '请先选好「关光图」和「同位开光图」两张照片。'; return; }
  try{
    const [bOff, bOn] = await Promise.all([readFileAsDataURL(fOff), readFileAsDataURL(fOn)]);
    const cam = CUR_SESSION.spot_camera;
    const res = await api('POST', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/stations`, {
      station_id: CUR_SLOT.id,
      role: CUR_SLOT.role,
      placement_hint_mm: $('st-hint').value.trim() === '' ? null : Number($('st-hint').value),
      off_image_b64: bOff,
      on_image_b64: bOn,
      off_meta: {camera_id: cam, calib_id: CUR_SESSION.calib_id, source_kind: 'imported_image'},
      on_meta: {camera_id: cam, calib_id: CUR_SESSION.calib_id, source_kind: 'imported_image'}
    });
    renderSession(res.session);
    selectOverlay(res.station.station_id);
    $('op-msg').textContent = res.station.ok
      ? `${CUR_SLOT.label} 质检合格！可以切到下一个位置。`
      : `${CUR_SLOT.label} 需重拍：${(res.station.reasons||[]).map(translateReason).join('；')}`;
  }catch(e){ $('op-msg').textContent = '上传失败：' + e.message; }
});

$('btn-solve').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  try{
    const res = await api('POST', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/solve`, {});
    renderSession(res.session);
    $('op-msg').textContent = '三维光轴计算完成！';
    refreshInfo();
  }catch(e){ $('op-msg').textContent = '计算失败：' + e.message; }
});

$('btn-export').addEventListener('click', async () => {
  if(!CUR_SESSION) return;
  try{
    const res = await api('GET', `/api/optical-axis/sessions/${encodeURIComponent(CUR_SESSION.session_id)}/export`);
    const blob = new Blob([JSON.stringify(res, null, 2)], {type: 'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${CUR_SESSION.session_id}_optical_axis.json`;
    a.click();
    $('op-msg').textContent = '已导出本地 JSON 报告（未覆盖板端参数）。';
  }catch(e){ $('op-msg').textContent = '导出失败：' + e.message; }
});

refreshInfo().then(() => {
  const qs = new URLSearchParams(window.location.search);
  const sid = qs.get('session');
  if(sid) loadSession(sid).catch(() => {});
}).catch(e => { $('op-msg').textContent = '初始化失败：' + e.message; });
</script>
</body>
</html>
"""
