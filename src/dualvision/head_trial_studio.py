"""Isolated Head Profile Trial Studio controller backed by the single-owner board daemon."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import threading
import time
import traceback
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np

from .calibration import StereoCalibration, decode_calibration_bin
from .capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    CameraFrame,
    StereoFramePair,
    demosaic_and_normalize_raw10,
    estimate_raw10_black_level,
    unpack_rkcif_raw10,
)
from .flame_head import load_head_basis
from .head_multiview import (
    export_multiview_head_bundle,
    extract_multiview_observations,
    fit_multiview_head_neck,
)
from .head_profile_trial import (
    inspect_enrollment_logs,
    inspect_holdout_log,
    merge_enrollment_logs,
    run_head_profile_trial,
)
from .personal_skull import POSE_BINS, classify_pose_bin, load_active_personal_skull, load_personal_skull
from .web_viewer import VIEWER_HTML_NAME, export_web_viewer

_TRIAL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,48}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
_POSE_LABELS: dict[str, str] = {
    "front": "正面 0°",
    "left": "左转 +45°",
    "right": "右转 -45°",
    "up": "抬头 +15°",
    "down": "低头 -15°",
}


class TrialConflictError(RuntimeError):
    """Raised when an exclusive recording/snapshot/job operation conflicts with an active one."""


class TrialNotFoundError(FileNotFoundError):
    """Raised when a trial ID or artifact does not exist."""


class TrialUnavailableError(RuntimeError):
    """Raised when the single-owner daemon or prerequisite calibration/model is unavailable."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_id(value: str, *, pattern: re.Pattern[str] = _SAFE_TOKEN_RE, label: str = "id") -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _chmod_private_dir(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_json_atomic_private(path: Path, payload: dict[str, Any]) -> None:
    _chmod_private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _write_bytes_atomic_private(path: Path, data: bytes) -> None:
    _chmod_private_dir(path.parent)
    tmp = path.with_suffix(path.suffix + f".{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _swap_dir_atomic(staging_dir: Path, target_dir: Path) -> None:
    """Atomically publish a private 0700 result directory."""
    try:
        os.chmod(staging_dir, 0o700)
    except OSError:
        pass
    backup = target_dir.with_name(f"{target_dir.name}.old.{uuid.uuid4().hex[:8]}")
    had_old = target_dir.exists()
    if had_old:
        os.replace(target_dir, backup)
    try:
        os.replace(staging_dir, target_dir)
    except Exception:
        if had_old and backup.exists() and not target_dir.exists():
            os.replace(backup, target_dir)
        raise
    finally:
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def _normalize_http_url(raw: str | None) -> str:
    text = (raw or "").strip().rstrip("/")
    if not text:
        return ""
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP URL: {raw!r}")
    return text


def _derive_default_daemon_url(transport_label: str) -> str:
    if transport_label.startswith("ssh:"):
        host = transport_label[4:].strip()
        if host and ":" not in host:
            return f"http://{host}:8765"
        if host:
            return f"http://{host}"
    return "http://127.0.0.1:8765"


class _DaemonHttpClient:
    """Thin HTTP client talking only to the single camera owner (`dualvisiond`)."""

    def __init__(self, base_url: str) -> None:
        self.base_url = _normalize_http_url(base_url)

    def _url(self, path: str) -> str:
        if not self.base_url:
            raise TrialUnavailableError("尚未配置板端 daemon 地址")
        return f"{self.base_url}{path}"

    def get_json(self, path: str, *, timeout: float = 2.0) -> dict[str, Any]:
        req = urllib.request.Request(self._url(path), method="GET")
        return self._do_json(req, timeout=timeout)

    def post_json(self, path: str, payload: dict[str, Any], *, timeout: float = 4.0) -> dict[str, Any]:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._url(path),
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return self._do_json(req, timeout=timeout)

    def get_bytes(self, path: str, *, timeout: float = 5.0) -> tuple[bytes, str, dict[str, str]]:
        req = urllib.request.Request(self._url(path), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
                hdrs = {k: v for k, v in resp.headers.items()}
                return data, ctype, hdrs
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            msg = detail
            try:
                parsed = json.loads(detail)
                if isinstance(parsed, dict) and parsed.get("error"):
                    msg = str(parsed["error"])
            except Exception:
                pass
            if exc.code == 409:
                raise TrialConflictError(msg or "板端采集冲突") from exc
            if exc.code == 404:
                raise TrialNotFoundError(msg or "板端文件不存在") from exc
            if exc.code in (403, 503):
                raise TrialUnavailableError(msg or f"板端服务不可用 ({exc.code})") from exc
            raise RuntimeError(f"Daemon HTTP {exc.code}: {msg}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TrialUnavailableError(f"无法连接板端 daemon ({self.base_url}): {exc}") from exc

    def _do_json(self, req: urllib.request.Request, *, timeout: float) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            msg = detail
            try:
                parsed = json.loads(detail)
                if isinstance(parsed, dict) and parsed.get("error"):
                    msg = str(parsed["error"])
            except Exception:
                pass
            if exc.code == 409:
                raise TrialConflictError(msg or "板端采集冲突") from exc
            if exc.code == 404:
                raise TrialNotFoundError(msg or "板端资源不存在") from exc
            if exc.code in (403, 503):
                raise TrialUnavailableError(msg or f"板端暂不可用 ({exc.code})") from exc
            raise RuntimeError(f"Daemon HTTP {exc.code}: {msg}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TrialUnavailableError(f"无法连接板端 daemon ({self.base_url}): {exc}") from exc


class HeadTrialManager:
    """Private, persistent, crash-recoverable controller for the Head Profile Trial page.

    Strictly isolated from formal profiles (`profiles/active.json`), public 3D models
    (`outputs/`), `StudioSession.active_model_id`, global `StudioSession._job`, and
    competing camera sources (`rkipc`/SSH capture).
    """

    def __init__(
        self,
        *,
        captures_dir: Path,
        calib_bin_path: Path,
        profiles_dir: Path,
        detector_getter: Callable[[], Any],
        daemon_url: str | None = None,
        transport_label: str = "ssh:192.168.0.23",
        webrtc_cam0_url: str = "",
        webrtc_cam1_url: str = "",
    ) -> None:
        self.captures_dir = Path(captures_dir)
        self.trials_root = self.captures_dir / "head_trials"
        _chmod_private_dir(self.trials_root)
        self.calib_bin_path = Path(calib_bin_path)
        self.profiles_dir = Path(profiles_dir)
        self._detector_getter = detector_getter

        self._lock = threading.RLock()
        self._daemon_url = _normalize_http_url(daemon_url) if daemon_url else _derive_default_daemon_url(transport_label)
        self._webrtc_cam0_url = _normalize_http_url(webrtc_cam0_url) if webrtc_cam0_url else ""
        self._webrtc_cam1_url = _normalize_http_url(webrtc_cam1_url) if webrtc_cam1_url else ""

        self._active_recording_trial_id: str | None = None
        self._active_snapshot_trial_id: str | None = None
        self._compare_threads: dict[str, threading.Thread] = {}
        self._mesh_threads: dict[str, threading.Thread] = {}
        self._idempotency_cache: dict[str, dict[str, Any]] = {}

        self._recover_interrupted_trials()

    # ------------------------------------------------------------------
    # Configuration & daemon overview
    # ------------------------------------------------------------------
    def _client(self) -> _DaemonHttpClient:
        with self._lock:
            return _DaemonHttpClient(self._daemon_url)

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "daemon_url": self._daemon_url,
                "webrtc_cam0_url": self._webrtc_cam0_url,
                "webrtc_cam1_url": self._webrtc_cam1_url,
                "preview_transport": "webrtc" if (self._webrtc_cam0_url and self._webrtc_cam1_url) else "jpeg",
                "calib_dvsc_path": str(self.calib_bin_path),
                "calib_dvsc_exists": self.calib_bin_path.is_file(),
                "calib_crc32": self._local_dvsc_crc32(),
            }

    def set_config(
        self,
        *,
        daemon_url: str | None = None,
        webrtc_cam0_url: str | None = None,
        webrtc_cam1_url: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if daemon_url is not None:
                self._daemon_url = _normalize_http_url(daemon_url)
            if webrtc_cam0_url is not None:
                self._webrtc_cam0_url = _normalize_http_url(webrtc_cam0_url) if webrtc_cam0_url.strip() else ""
            if webrtc_cam1_url is not None:
                self._webrtc_cam1_url = _normalize_http_url(webrtc_cam1_url) if webrtc_cam1_url.strip() else ""
        return self.get_config()

    def _local_dvsc_crc32(self) -> str:
        if not self.calib_bin_path.is_file():
            return ""
        try:
            raw = self.calib_bin_path.read_bytes()
            decode_calibration_bin(raw)
            return f"{int.from_bytes(raw[24:28], 'little'):08x}"
        except Exception:
            return ""

    def _load_local_dvsc(self) -> tuple[StereoCalibration, str]:
        if not self.calib_bin_path.is_file():
            raise TrialUnavailableError(f"缺少本地 DVSC 标定文件: {self.calib_bin_path}")
        raw = self.calib_bin_path.read_bytes()
        calib = decode_calibration_bin(raw)
        crc = f"{int.from_bytes(raw[24:28], 'little'):08x}"
        return calib, crc

    def list_existing_templates(self) -> list[dict[str, Any]]:
        local_crc = self._local_dvsc_crc32()
        active_id: str | None = None
        try:
            active_doc = load_active_personal_skull(self.profiles_dir.parent)
            if isinstance(active_doc, dict) and active_doc.get("subject_id"):
                active_id = str(active_doc["subject_id"])
        except Exception:
            active_id = None

        items: list[dict[str, Any]] = []
        if not self.profiles_dir.is_dir():
            return items
        for child in sorted(self.profiles_dir.iterdir()):
            tpl_path = child / "skull_template.json"
            if not child.is_dir() or not tpl_path.is_file():
                continue
            try:
                doc = load_personal_skull(tpl_path)
                sid = str(doc.get("subject_id") or child.name)
                calib_sig = str(doc.get("calib_sig") or "")
                items.append(
                    {
                        "subject_id": sid,
                        "path": str(tpl_path),
                        "calib_sig": calib_sig,
                        "calib_crc_matches": bool(local_crc and calib_sig == local_crc),
                        "is_active": sid == active_id,
                        "method": str(doc.get("method") or ""),
                        "grade": str(doc.get("grade") or ""),
                    }
                )
            except Exception:
                continue
        return items

    def _resolve_existing_template_path(self, subject_id: str | None) -> tuple[Path | None, str | None]:
        templates = self.list_existing_templates()
        if subject_id == "__none__":
            return None, None
        if subject_id:
            for item in templates:
                if item["subject_id"] == subject_id:
                    return Path(item["path"]), subject_id
            raise ValueError(f"未找到现有个人模板: {subject_id}")
        for item in templates:
            if item["is_active"]:
                return Path(item["path"]), item["subject_id"]
        if templates:
            return Path(templates[0]["path"]), templates[0]["subject_id"]
        return None, None

    def get_daemon_overview(self) -> dict[str, Any]:
        cfg = self.get_config()
        local_crc = cfg["calib_crc32"]
        result: dict[str, Any] = {
            "connected": False,
            "daemon_url": cfg["daemon_url"],
            "preview_transport": cfg["preview_transport"],
            "webrtc_cam0_url": cfg["webrtc_cam0_url"],
            "webrtc_cam1_url": cfg["webrtc_cam1_url"],
            "local_calib_crc32": local_crc,
            "local_calib_ready": bool(local_crc),
            "trial_api_enabled": False,
            "v2_fp16_active": False,
            "calib_matches_daemon": False,
            "daemon_trial": None,
            "live": None,
            "error": None,
        }
        client = self._client()
        try:
            live_st = client.get_json("/api/status", timeout=1.5)
            result["connected"] = True
            hp = live_st.get("head_pose") if isinstance(live_st.get("head_pose"), dict) else {}
            yaw = hp.get("yaw_deg", live_st.get("yaw_deg"))
            pitch = hp.get("pitch_deg", live_st.get("pitch_deg"))
            roll = hp.get("roll_deg", live_st.get("roll_deg"))
            pose_valid = bool(hp.get("valid", live_st.get("head_pose_valid", False)))
            est_bin = None
            if pose_valid and isinstance(yaw, (int, float)) and isinstance(pitch, (int, float)):
                est_bin = classify_pose_bin(float(yaw), float(pitch))
            result["live"] = {
                "seq": live_st.get("seq"),
                "fps": live_st.get("fps"),
                "sync_delta_ms": live_st.get("sync_delta_ms"),
                "cam0_face_ok": bool(live_st.get("cam0_face_ok", False)),
                "cam1_face_ok": bool(live_st.get("cam1_face_ok", False)),
                "head_pose_valid": pose_valid,
                "yaw_deg": yaw,
                "pitch_deg": pitch,
                "roll_deg": roll,
                "estimated_pose_bin": est_bin,
                "estimated_pose_label": _POSE_LABELS.get(est_bin, "过渡姿态") if est_bin else "未对齐分档",
                "track_state": live_st.get("track_state"),
                "detector_name": live_st.get("detector_name"),
            }
        except Exception as exc:
            result["live"] = None
            result["error"] = str(exc)

        try:
            trial_st = client.get_json("/api/trial/status", timeout=1.5)
            result["connected"] = True
            result["daemon_trial"] = trial_st
            result["trial_api_enabled"] = bool(trial_st.get("enabled", False))
            result["v2_fp16_active"] = bool(trial_st.get("v2_fp16_active", False))
            daemon_crc = str(trial_st.get("calib_crc32") or "")
            result["calib_matches_daemon"] = bool(local_crc and daemon_crc and local_crc == daemon_crc)
            result["error"] = None
        except TrialNotFoundError:
            if result["connected"]:
                result["error"] = "板端正在运行旧版 dualvisiond（不含 /api/trial/* 试录接口）；预览可用，录制与原图抓拍需更新板端程序并带 --trial-dir 启动。"
        except Exception as exc:
            if not result["error"]:
                result["error"] = str(exc)
        return result

    def proxy_preview(self, cam_idx: int) -> tuple[bytes, str, dict[str, str]]:
        if cam_idx not in (0, 1):
            raise ValueError("cam_idx must be 0 or 1")
        data, ctype, hdrs = self._client().get_bytes(f"/api/preview/cam{cam_idx}", timeout=2.0)
        seq = hdrs.get("X-DV-Seq") or hdrs.get("x-dv-seq") or ""
        out_hdrs = {
            "X-DV-Seq": seq,
            "X-DV-Fetched-At-Ms": str(int(time.time() * 1000)),
        }
        return data, ctype, out_hdrs

    # ------------------------------------------------------------------
    # Trial persistence & crash recovery
    # ------------------------------------------------------------------
    def _trial_dir(self, trial_id: str) -> Path:
        tid = _validate_id(trial_id, pattern=_TRIAL_ID_RE, label="trial_id")
        return self.trials_root / tid

    def _state_path(self, trial_id: str) -> Path:
        return self._trial_dir(trial_id) / "state.json"

    def _load_state(self, trial_id: str) -> dict[str, Any]:
        spath = self._state_path(trial_id)
        if not spath.is_file():
            raise TrialNotFoundError(f"试录会话不存在: {trial_id}")
        return json.loads(spath.read_text(encoding="utf-8"))

    def _save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = _utc_now_iso()
        _write_json_atomic_private(self._state_path(state["trial_id"]), state)

    def _recover_interrupted_trials(self) -> None:
        if not self.trials_root.is_dir():
            return
        for child in self.trials_root.iterdir():
            if not child.is_dir() or not _TRIAL_ID_RE.match(child.name):
                continue
            spath = child / "state.json"
            if not spath.is_file():
                continue
            try:
                state = json.loads(spath.read_text(encoding="utf-8"))
            except Exception:
                continue
            dirty = False
            rec = state.get("recording")
            if isinstance(rec, dict) and rec.get("status") in ("recording", "sealing"):
                rec["status"] = "interrupted"
                rec["error"] = "进程中断，未封口录制已标记为中断，请重新录制对应片段"
                dirty = True
            for job_key in ("compare_job", "mesh_job"):
                job = state.get(job_key)
                if isinstance(job, dict) and job.get("status") == "running":
                    job["status"] = "interrupted"
                    job["error"] = "进程中断，后台计算已标记为中断，可单独重试"
                    dirty = True
            if dirty:
                try:
                    self._save_state(state)
                except Exception:
                    pass

    def _public_state(self, state: dict[str, Any]) -> dict[str, Any]:
        out = json.loads(json.dumps(state))
        out["existing_templates"] = self.list_existing_templates()
        out["pose_bins"] = list(POSE_BINS)
        out["pose_labels"] = dict(_POSE_LABELS)
        return out

    def create_trial(
        self,
        *,
        existing_template_id: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            trial_id = uuid.uuid4().hex[:16]
            tdir = self._trial_dir(trial_id)
            _chmod_private_dir(tdir)
            _chmod_private_dir(tdir / "clips")
            _chmod_private_dir(tdir / "mesh_pairs")

            tpl_path, resolved_tpl_id = self._resolve_existing_template_path(existing_template_id)
            local_crc = self._local_dvsc_crc32()
            now = _utc_now_iso()
            state: dict[str, Any] = {
                "trial_id": trial_id,
                "created_at": now,
                "updated_at": now,
                "note": str(note or "")[:120],
                "calib_crc32": local_crc,
                "existing_template_id": resolved_tpl_id,
                "existing_template_path": str(tpl_path) if tpl_path is not None else None,
                "recording": {
                    "status": "idle",
                    "kind": None,
                    "session_id": None,
                    "started_at": None,
                    "mark_state": "none",
                    "move_start_pair_seq": 0,
                    "stationary_end_pair_seq": 0,
                    "recorded_pairs": 0,
                    "error": None,
                },
                "enrollment": {
                    "clips": [],
                    "merged_file": None,
                    "counts_by_pose": {p: 0 for p in POSE_BINS},
                    "missing_poses": list(POSE_BINS),
                    "total_pairs": 0,
                    "usable_pairs": 0,
                    "ready": False,
                    "flip_180": None,
                    "last_error": None,
                },
                "holdout": {
                    "session_id": None,
                    "file": None,
                    "holdout_pairs": 0,
                    "first_pair_seq": 0,
                    "last_pair_seq": 0,
                    "stationary_pair_range": None,
                    "stationary_valid": False,
                    "stationary_pair_count": 0,
                    "timestamp_skew_ms": None,
                    "ready": False,
                    "last_error": None,
                },
                "mesh_pairs": [],
                "compare_job": {
                    "status": "idle",
                    "started_at": None,
                    "finished_at": None,
                    "error": None,
                    "report": None,
                },
                "mesh_job": {
                    "status": "idle",
                    "started_at": None,
                    "finished_at": None,
                    "error": None,
                    "viewer_url": None,
                    "summary": None,
                },
            }
            self._save_state(state)
            return self._public_state(state)

    def list_trials(self) -> list[dict[str, Any]]:
        with self._lock:
            items: list[dict[str, Any]] = []
            if not self.trials_root.is_dir():
                return items
            for child in self.trials_root.iterdir():
                if not child.is_dir() or not _TRIAL_ID_RE.match(child.name):
                    continue
                spath = child / "state.json"
                if not spath.is_file():
                    continue
                try:
                    st = json.loads(spath.read_text(encoding="utf-8"))
                    items.append(
                        {
                            "trial_id": st["trial_id"],
                            "created_at": st.get("created_at"),
                            "updated_at": st.get("updated_at"),
                            "note": st.get("note", ""),
                            "enrollment_ready": bool(st.get("enrollment", {}).get("ready")),
                            "holdout_ready": bool(st.get("holdout", {}).get("ready")),
                            "mesh_pair_count": len(st.get("mesh_pairs", [])),
                            "compare_status": st.get("compare_job", {}).get("status", "idle"),
                            "mesh_status": st.get("mesh_job", {}).get("status", "idle"),
                            "recording_status": st.get("recording", {}).get("status", "idle"),
                        }
                    )
                except Exception:
                    continue
            items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
            return items

    def get_trial(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            rec = state.get("recording", {})
            if rec.get("status") == "recording" and rec.get("session_id"):
                # Live-sync recording progress from daemon if reachable.
                try:
                    dst = self._client().get_json("/api/trial/status", timeout=1.2)
                    drec = dst.get("recording", {})
                    if drec.get("session_id") == rec.get("session_id"):
                        rec["recorded_pairs"] = int(drec.get("recorded_pairs", 0))
                        rec["mark_state"] = str(drec.get("mark_state", rec.get("mark_state", "none")))
                        rec["move_start_pair_seq"] = int(drec.get("move_start_pair_seq", 0))
                        rec["stationary_end_pair_seq"] = int(drec.get("stationary_end_pair_seq", 0))
                        dstate = str(drec.get("state", "recording"))
                        if dstate in ("error", "aborted"):
                            rec["status"] = "interrupted"
                            rec["error"] = f"板端录制中止: {drec.get('error') or dstate}"
                            if self._active_recording_trial_id == trial_id:
                                self._active_recording_trial_id = None
                            self._save_state(state)
                except Exception:
                    pass
            return self._public_state(state)

    # ------------------------------------------------------------------
    # Enrollment recording (supports missing-bin supplement)
    # ------------------------------------------------------------------
    def start_enrollment_recording(
        self,
        trial_id: str,
        *,
        request_id: str | None = None,
        max_pairs: int = 3600,
        max_duration_s: int = 120,
    ) -> dict[str, Any]:
        with self._lock:
            if request_id and request_id in self._idempotency_cache:
                return self._public_state(self._load_state(trial_id))
            state = self._load_state(trial_id)
            if self._active_recording_trial_id and self._active_recording_trial_id != trial_id:
                raise TrialConflictError("已有其他试录会话正在录制，请先结束当前录制")
            rec = state["recording"]
            if rec.get("status") == "recording":
                if rec.get("kind") == "enrollment":
                    return self._public_state(state)
                raise TrialConflictError("当前正在录制验证段，请先结束验证录制")

            _, local_crc = self._load_local_dvsc()
            session_id = f"enr_{trial_id[:8]}_{uuid.uuid4().hex[:8]}"
            daemon_resp = self._client().post_json(
                "/api/trial/record/start",
                {
                    "session_id": session_id,
                    "kind": "enrollment",
                    "max_pairs": int(max_pairs),
                    "max_duration_s": int(max_duration_s),
                },
            )
            daemon_crc = str(daemon_resp.get("calib_crc32") or "")
            if daemon_crc != local_crc:
                # Immediately cancel on mismatch so no mismatched clip stays open.
                try:
                    self._client().post_json("/api/trial/record/stop", {"session_id": session_id, "cancel": True})
                except Exception:
                    pass
                raise ValueError(f"板端 DVSC 标定 ({daemon_crc}) 与本地 DVSC ({local_crc}) 不一致")

            state["calib_crc32"] = local_crc
            state["recording"] = {
                "status": "recording",
                "kind": "enrollment",
                "session_id": session_id,
                "started_at": _utc_now_iso(),
                "mark_state": "none",
                "move_start_pair_seq": 0,
                "stationary_end_pair_seq": 0,
                "recorded_pairs": 0,
                "error": None,
            }
            state["enrollment"]["last_error"] = None
            self._active_recording_trial_id = trial_id
            self._save_state(state)
            if request_id:
                self._idempotency_cache[request_id] = {"trial_id": trial_id, "session_id": session_id}
            return self._public_state(state)

    def stop_enrollment_recording(self, trial_id: str, *, cancel: bool = False) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            rec = state["recording"]
            session_id = rec.get("session_id")
            if rec.get("kind") != "enrollment" or not session_id:
                if rec.get("status") in ("idle", "sealed", "aborted", "interrupted"):
                    return self._public_state(state)
                raise TrialConflictError("当前没有进行中的录入录制")

            try:
                stop_resp = self._client().post_json(
                    "/api/trial/record/stop",
                    {"session_id": session_id, "cancel": bool(cancel)},
                    timeout=5.0,
                )
            finally:
                if self._active_recording_trial_id == trial_id:
                    self._active_recording_trial_id = None

            if cancel:
                state["recording"] = {
                    "status": "aborted",
                    "kind": "enrollment",
                    "session_id": session_id,
                    "started_at": rec.get("started_at"),
                    "mark_state": "none",
                    "move_start_pair_seq": 0,
                    "stationary_end_pair_seq": 0,
                    "recorded_pairs": 0,
                    "error": "已取消本次录入录制",
                }
                self._save_state(state)
                return self._public_state(state)

            drec = stop_resp.get("recording", {})
            dstate = str(drec.get("state") or "")
            if dstate != "sealed":
                err_txt = str(drec.get("error") or dstate or "未封口")
                state["recording"]["status"] = "error"
                state["recording"]["error"] = f"录入录制未正常封口: {err_txt}"
                state["enrollment"]["last_error"] = state["recording"]["error"]
                self._save_state(state)
                return self._public_state(state)

            raw_bytes, _, _ = self._client().get_bytes(
                f"/api/trial/record/file?session_id={urllib.parse.quote(session_id)}",
                timeout=10.0,
            )
            tdir = self._trial_dir(trial_id)
            clip_rel = f"clips/enroll_{session_id}.jsonl"
            clip_path = tdir / clip_rel
            _write_bytes_atomic_private(clip_path, raw_bytes)

            existing_clip_paths = [tdir / rel for rel in state["enrollment"]["clips"] if (tdir / rel).is_file()]
            candidate_clips = [*existing_clip_paths, clip_path]
            try:
                merged_path = tdir / "enrollment_merged.jsonl"
                summary = merge_enrollment_logs(candidate_clips, self.calib_bin_path, merged_path)
            except Exception as exc:
                clip_path.unlink(missing_ok=True)
                state["recording"]["status"] = "error"
                state["recording"]["error"] = f"录入验收失败: {exc}"
                state["enrollment"]["last_error"] = str(exc)
                self._save_state(state)
                return self._public_state(state)

            state["enrollment"]["clips"] = [*state["enrollment"]["clips"], clip_rel]
            state["enrollment"]["merged_file"] = "enrollment_merged.jsonl"
            state["enrollment"]["counts_by_pose"] = summary["counts_by_pose"]
            state["enrollment"]["missing_poses"] = summary["missing_poses"]
            state["enrollment"]["total_pairs"] = summary["total_pairs"]
            state["enrollment"]["usable_pairs"] = summary["usable_pairs"]
            state["enrollment"]["ready"] = bool(summary["ready"])
            state["enrollment"]["flip_180"] = summary["flip_180"]
            state["enrollment"]["last_error"] = None
            state["recording"] = {
                "status": "sealed",
                "kind": "enrollment",
                "session_id": session_id,
                "started_at": rec.get("started_at"),
                "mark_state": "none",
                "move_start_pair_seq": 0,
                "stationary_end_pair_seq": 0,
                "recorded_pairs": int(drec.get("recorded_pairs", 0)),
                "error": None,
            }
            self._save_state(state)
            return self._public_state(state)

    def reset_enrollment(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            if state["recording"].get("status") == "recording":
                raise TrialConflictError("请先停止当前录制")
            tdir = self._trial_dir(trial_id)
            for rel in state["enrollment"].get("clips", []):
                (tdir / rel).unlink(missing_ok=True)
            (tdir / "enrollment_merged.jsonl").unlink(missing_ok=True)
            state["enrollment"] = {
                "clips": [],
                "merged_file": None,
                "counts_by_pose": {p: 0 for p in POSE_BINS},
                "missing_poses": list(POSE_BINS),
                "total_pairs": 0,
                "usable_pairs": 0,
                "ready": False,
                "flip_180": None,
                "last_error": None,
            }
            self._save_state(state)
            return self._public_state(state)

    # ------------------------------------------------------------------
    # Independent holdout recording (stationary -> mark move -> move)
    # ------------------------------------------------------------------
    def start_holdout_recording(
        self,
        trial_id: str,
        *,
        request_id: str | None = None,
        max_pairs: int = 3600,
        max_duration_s: int = 120,
    ) -> dict[str, Any]:
        with self._lock:
            if request_id and request_id in self._idempotency_cache:
                return self._public_state(self._load_state(trial_id))
            state = self._load_state(trial_id)
            if self._active_recording_trial_id and self._active_recording_trial_id != trial_id:
                raise TrialConflictError("已有其他试录会话正在录制，请先结束当前录制")
            rec = state["recording"]
            if rec.get("status") == "recording":
                if rec.get("kind") == "holdout":
                    return self._public_state(state)
                raise TrialConflictError("请先结束录入录制，再单独录制留出验证段")
            if not state["enrollment"].get("clips"):
                raise ValueError("请先完成并封口录入录制，再单独录制留出验证段")

            _, local_crc = self._load_local_dvsc()
            session_id = f"hld_{trial_id[:8]}_{uuid.uuid4().hex[:8]}"
            daemon_resp = self._client().post_json(
                "/api/trial/record/start",
                {
                    "session_id": session_id,
                    "kind": "holdout",
                    "max_pairs": int(max_pairs),
                    "max_duration_s": int(max_duration_s),
                },
            )
            daemon_crc = str(daemon_resp.get("calib_crc32") or "")
            if daemon_crc != local_crc:
                try:
                    self._client().post_json("/api/trial/record/stop", {"session_id": session_id, "cancel": True})
                except Exception:
                    pass
                raise ValueError(f"板端 DVSC 标定 ({daemon_crc}) 与本地 DVSC ({local_crc}) 不一致")

            state["recording"] = {
                "status": "recording",
                "kind": "holdout",
                "session_id": session_id,
                "started_at": _utc_now_iso(),
                "mark_state": "none",
                "move_start_pair_seq": 0,
                "stationary_end_pair_seq": 0,
                "recorded_pairs": 0,
                "error": None,
            }
            state["holdout"]["last_error"] = None
            self._active_recording_trial_id = trial_id
            self._save_state(state)
            if request_id:
                self._idempotency_cache[request_id] = {"trial_id": trial_id, "session_id": session_id}
            return self._public_state(state)

    def mark_holdout_move_start(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            rec = state["recording"]
            session_id = rec.get("session_id")
            if rec.get("status") != "recording" or rec.get("kind") != "holdout" or not session_id:
                raise TrialConflictError("当前没有进行中的留出验证录制")
            resp = self._client().post_json("/api/trial/record/mark", {"session_id": session_id}, timeout=3.0)
            drec = resp.get("recording", {})
            rec["mark_state"] = str(drec.get("mark_state", "armed"))
            rec["move_start_pair_seq"] = int(drec.get("move_start_pair_seq", 0))
            rec["stationary_end_pair_seq"] = int(drec.get("stationary_end_pair_seq", 0))
            rec["recorded_pairs"] = int(drec.get("recorded_pairs", rec.get("recorded_pairs", 0)))
            self._save_state(state)
            return self._public_state(state)

    def stop_holdout_recording(self, trial_id: str, *, cancel: bool = False) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            rec = state["recording"]
            session_id = rec.get("session_id")
            if rec.get("kind") != "holdout" or not session_id:
                if rec.get("status") in ("idle", "sealed", "aborted", "interrupted"):
                    return self._public_state(state)
                raise TrialConflictError("当前没有进行中的留出验证录制")

            try:
                stop_resp = self._client().post_json(
                    "/api/trial/record/stop",
                    {"session_id": session_id, "cancel": bool(cancel)},
                    timeout=5.0,
                )
            finally:
                if self._active_recording_trial_id == trial_id:
                    self._active_recording_trial_id = None

            if cancel:
                state["recording"] = {
                    "status": "aborted",
                    "kind": "holdout",
                    "session_id": session_id,
                    "started_at": rec.get("started_at"),
                    "mark_state": "none",
                    "move_start_pair_seq": 0,
                    "stationary_end_pair_seq": 0,
                    "recorded_pairs": 0,
                    "error": "已取消本次留出验证录制",
                }
                self._save_state(state)
                return self._public_state(state)

            drec = stop_resp.get("recording", {})
            dstate = str(drec.get("state") or "")
            if dstate != "sealed":
                err_txt = str(drec.get("error") or dstate or "未封口")
                state["recording"]["status"] = "error"
                state["recording"]["error"] = f"留出录制未正常封口: {err_txt}"
                state["holdout"]["last_error"] = state["recording"]["error"]
                self._save_state(state)
                return self._public_state(state)

            raw_bytes, _, _ = self._client().get_bytes(
                f"/api/trial/record/file?session_id={urllib.parse.quote(session_id)}",
                timeout=10.0,
            )
            tdir = self._trial_dir(trial_id)
            holdout_path = tdir / "holdout.jsonl"
            tmp_holdout = tdir / f"holdout_{session_id}.tmp.jsonl"
            _write_bytes_atomic_private(tmp_holdout, raw_bytes)

            first_pair_seq = int(drec.get("first_pair_seq", 0))
            stat_end = int(drec.get("stationary_end_pair_seq", 0))
            mark_state = str(drec.get("mark_state", "none"))
            stationary_pairs = (first_pair_seq, stat_end) if (mark_state == "marked" and first_pair_seq > 0 and stat_end > first_pair_seq) else None

            enroll_paths = [tdir / rel for rel in state["enrollment"]["clips"] if (tdir / rel).is_file()]
            try:
                info = inspect_holdout_log(
                    tmp_holdout,
                    self.calib_bin_path,
                    enrollment_logs=enroll_paths,
                    stationary_pairs=stationary_pairs,
                )
            except Exception as exc:
                tmp_holdout.unlink(missing_ok=True)
                state["recording"]["status"] = "error"
                state["recording"]["error"] = f"留出验收失败: {exc}"
                state["holdout"]["last_error"] = str(exc)
                self._save_state(state)
                return self._public_state(state)

            os.replace(tmp_holdout, holdout_path)
            state["holdout"] = {
                "session_id": session_id,
                "file": "holdout.jsonl",
                "holdout_pairs": info["holdout_pairs"],
                "first_pair_seq": info["first_pair_seq"],
                "last_pair_seq": info["last_pair_seq"],
                "stationary_pair_range": info["stationary_pair_range"],
                "stationary_valid": bool(info["stationary_valid"]),
                "stationary_pair_count": int(info["stationary_pair_count"]),
                "timestamp_skew_ms": info["timestamp_skew_ms"],
                "ready": True,
                "last_error": None,
            }
            state["recording"] = {
                "status": "sealed",
                "kind": "holdout",
                "session_id": session_id,
                "started_at": rec.get("started_at"),
                "mark_state": mark_state,
                "move_start_pair_seq": int(drec.get("move_start_pair_seq", 0)),
                "stationary_end_pair_seq": stat_end,
                "recorded_pairs": int(drec.get("recorded_pairs", 0)),
                "error": None,
            }
            self._save_state(state)
            return self._public_state(state)

    def reset_holdout(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            if state["recording"].get("status") == "recording":
                raise TrialConflictError("请先停止当前录制")
            (self._trial_dir(trial_id) / "holdout.jsonl").unlink(missing_ok=True)
            state["holdout"] = {
                "session_id": None,
                "file": None,
                "holdout_pairs": 0,
                "first_pair_seq": 0,
                "last_pair_seq": 0,
                "stationary_pair_range": None,
                "stationary_valid": False,
                "stationary_pair_count": 0,
                "timestamp_skew_ms": None,
                "ready": False,
                "last_error": None,
            }
            self._save_state(state)
            return self._public_state(state)

    # ------------------------------------------------------------------
    # Native paired RAW10 snapshot capture for 3D head/neck mesh
    # ------------------------------------------------------------------
    def capture_mesh_pair(
        self,
        trial_id: str,
        *,
        pose_hint: str = "",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if request_id and request_id in self._idempotency_cache:
                return self._public_state(self._load_state(trial_id))
            state = self._load_state(trial_id)
            if self._active_snapshot_trial_id and self._active_snapshot_trial_id != trial_id:
                raise TrialConflictError("板端正在执行另一组原图抓拍，请稍候")
            calib, local_crc = self._load_local_dvsc()
            self._active_snapshot_trial_id = trial_id

        snapshot_id = f"snp_{trial_id[:8]}_{uuid.uuid4().hex[:8]}"
        try:
            client = self._client()
            client.post_json("/api/trial/snapshot", {"snapshot_id": snapshot_id}, timeout=3.0)

            deadline = time.monotonic() + 5.0
            snap_status: dict[str, Any] = {}
            while time.monotonic() < deadline:
                st = client.get_json("/api/trial/status", timeout=2.0)
                snap_status = st.get("snapshot", {})
                if snap_status.get("snapshot_id") == snapshot_id:
                    s = snap_status.get("state")
                    if s == "ready":
                        break
                    if s == "error":
                        raise RuntimeError(f"板端原图抓拍失败: {snap_status.get('error') or 'unknown'}")
                time.sleep(0.05)
            else:
                raise TrialUnavailableError("等待板端同步原图抓拍超时，请确认双摄正在出帧")

            manifest_bytes, _, _ = client.get_bytes(
                f"/api/trial/snapshot/manifest?snapshot_id={urllib.parse.quote(snapshot_id)}",
                timeout=5.0,
            )
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if str(manifest.get("calib_crc32") or "") != local_crc:
                raise ValueError(
                    f"抓拍标定校验不符: daemon={manifest.get('calib_crc32')} local={local_crc}"
                )
            cams = manifest.get("cams")
            if not isinstance(cams, list) or len(cams) != 2:
                raise ValueError("抓拍清单缺少双目相机元数据")

            expected_sizes = [tuple(calib.cam0.resolution), tuple(calib.cam1.resolution)]
            raw_blobs: list[bytes] = []
            bgr_images: list[np.ndarray] = []
            for idx, (cinfo, (ew, eh)) in enumerate(zip(cams, expected_sizes)):
                if int(cinfo.get("cam", -1)) != idx:
                    raise ValueError(f"抓拍相机顺序错误: expected cam{idx}, got {cinfo.get('cam')}")
                w, h, stride = int(cinfo["width"]), int(cinfo["height"]), int(cinfo["stride"])
                if (w, h) != (ew, eh):
                    raise ValueError(f"cam{idx} 原图尺寸 {w}x{h} 与标定 {ew}x{eh} 不一致")
                raw_b, _, _ = client.get_bytes(
                    f"/api/trial/snapshot/raw?snapshot_id={urllib.parse.quote(snapshot_id)}&cam={idx}",
                    timeout=12.0,
                )
                if len(raw_b) != int(cinfo["data_bytes"]) or len(raw_b) != h * stride:
                    raise ValueError(f"cam{idx} RAW10 字节数不匹配")
                raw10 = unpack_rkcif_raw10(raw_b, width=w, height=h, stride=stride)
                black_level = estimate_raw10_black_level(raw10, "auto")
                flip_mode = "hv" if int(cinfo.get("flip_180", 0)) else "none"
                bgr = demosaic_and_normalize_raw10(
                    raw10,
                    pixelformat=str(cinfo.get("bayer_phase", "BG10")),
                    flip=flip_mode,
                    auto_wb=True,
                    gamma=2.2,
                    auto_exposure=True,
                    black_level=black_level,
                )
                raw_blobs.append(raw_b)
                bgr_images.append(bgr)

            with self._lock:
                state = self._load_state(trial_id)
                pair_seq = int(manifest["pair_seq"])
                if any(int(p.get("pair_seq", -1)) == pair_seq for p in state["mesh_pairs"]):
                    raise ValueError(f"重复的双目原图 pair_seq={pair_seq}")

                pair_dir = self._trial_dir(trial_id) / "mesh_pairs" / snapshot_id
                staging = self._trial_dir(trial_id) / "mesh_pairs" / f".stage_{snapshot_id}"
                _chmod_private_dir(staging)
                try:
                    ok0, png0 = cv2.imencode(".png", bgr_images[0])
                    ok1, png1 = cv2.imencode(".png", bgr_images[1])
                    if not (ok0 and ok1):
                        raise RuntimeError("PNG 编码失败")
                    _write_bytes_atomic_private(staging / "cam0.png", png0.tobytes())
                    _write_bytes_atomic_private(staging / "cam1.png", png1.tobytes())
                    pair_manifest = {
                        **manifest,
                        "pose_hint": str(pose_hint or "")[:32],
                        "captured_at": _utc_now_iso(),
                    }
                    _write_json_atomic_private(staging / "manifest.json", pair_manifest)
                    _swap_dir_atomic(staging, pair_dir)
                except Exception:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise

                state["mesh_pairs"].append(
                    {
                        "snapshot_id": snapshot_id,
                        "pair_seq": pair_seq,
                        "pose_hint": str(pose_hint or "")[:32],
                        "sync_delta_ms": float(manifest.get("sync_delta_ms", 0.0)),
                        "calib_crc32": local_crc,
                        "cam0_size": [int(cams[0]["width"]), int(cams[0]["height"])],
                        "cam1_size": [int(cams[1]["width"]), int(cams[1]["height"])],
                        "cam0_seq": int(cams[0]["seq"]),
                        "cam1_seq": int(cams[1]["seq"]),
                        "cam0_ts_us": int(cams[0]["timestamp_us"]),
                        "cam1_ts_us": int(cams[1]["timestamp_us"]),
                        "captured_at": pair_manifest["captured_at"],
                        "thumb_cam0_url": f"/api/head-trial/{trial_id}/mesh-pairs/{snapshot_id}/cam0.jpg",
                        "thumb_cam1_url": f"/api/head-trial/{trial_id}/mesh-pairs/{snapshot_id}/cam1.jpg",
                    }
                )
                self._save_state(state)
                if request_id:
                    self._idempotency_cache[request_id] = {"trial_id": trial_id, "snapshot_id": snapshot_id}
                return self._public_state(state)
        finally:
            with self._lock:
                if self._active_snapshot_trial_id == trial_id:
                    self._active_snapshot_trial_id = None

    def delete_mesh_pair(self, trial_id: str, snapshot_id: str) -> dict[str, Any]:
        sid = _validate_id(snapshot_id, label="snapshot_id")
        with self._lock:
            state = self._load_state(trial_id)
            before = len(state["mesh_pairs"])
            state["mesh_pairs"] = [p for p in state["mesh_pairs"] if p.get("snapshot_id") != sid]
            if len(state["mesh_pairs"]) == before:
                raise TrialNotFoundError(f"原图组不存在: {sid}")
            pdir = self._trial_dir(trial_id) / "mesh_pairs" / sid
            shutil.rmtree(pdir, ignore_errors=True)
            self._save_state(state)
            return self._public_state(state)

    def resolve_mesh_pair_thumb(self, trial_id: str, snapshot_id: str, cam_idx: int) -> bytes | None:
        if cam_idx not in (0, 1):
            return None
        try:
            tdir = self._trial_dir(trial_id)
            sid = _validate_id(snapshot_id, label="snapshot_id")
        except ValueError:
            return None
        png_path = tdir / "mesh_pairs" / sid / f"cam{cam_idx}.png"
        if not png_path.is_file():
            return None
        img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w > 360:
            nh = max(1, int(round(h * (360.0 / float(w)))))
            img = cv2.resize(img, (360, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else None

    # ------------------------------------------------------------------
    # Isolated Comparison Job (never activates any profile!)
    # ------------------------------------------------------------------
    def start_compare_job(
        self,
        trial_id: str,
        *,
        existing_template_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            if state["compare_job"].get("status") == "running":
                raise TrialConflictError("三模板对比任务正在运行，请稍候")
            if state["recording"].get("status") == "recording":
                raise TrialConflictError("请先结束当前录制再运行对比")
            if not state["enrollment"].get("ready"):
                missing = state["enrollment"].get("missing_poses") or []
                raise ValueError(f"录入姿态尚未达标（缺少: {', '.join(missing)}），请先补录")
            if not state["holdout"].get("ready"):
                raise ValueError("尚未完成留出验证段录制，请先录验证段")

            tpl_id_arg = existing_template_id if existing_template_id is not None else state.get("existing_template_id")
            tpl_path, resolved_tpl_id = self._resolve_existing_template_path(tpl_id_arg)
            state["existing_template_id"] = resolved_tpl_id
            state["existing_template_path"] = str(tpl_path) if tpl_path is not None else None
            state["compare_job"] = {
                "status": "running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "error": None,
                "report": None,
            }
            self._save_state(state)

            tdir = self._trial_dir(trial_id)
            enroll_log = tdir / "enrollment_merged.jsonl"
            holdout_log = tdir / "holdout.jsonl"
            stat_range = state["holdout"].get("stationary_pair_range")
            stationary_pairs = tuple(stat_range) if (isinstance(stat_range, list) and len(stat_range) == 2 and state["holdout"].get("stationary_valid")) else None

        def _worker() -> None:
            staging = tdir / f".stage_compare_{uuid.uuid4().hex[:8]}"
            try:
                report = run_head_profile_trial(
                    enrollment_log=enroll_log,
                    holdout_log=holdout_log,
                    calibration_path=self.calib_bin_path,
                    old_template=tpl_path,
                    output_dir=staging,
                    stationary_pairs=stationary_pairs,
                )
                _swap_dir_atomic(staging, tdir / "compare_result")
                with self._lock:
                    st = self._load_state(trial_id)
                    st["compare_job"] = {
                        "status": "done",
                        "started_at": st["compare_job"].get("started_at"),
                        "finished_at": _utc_now_iso(),
                        "error": None,
                        "report": report,
                    }
                    self._save_state(st)
            except Exception as exc:
                shutil.rmtree(staging, ignore_errors=True)
                with self._lock:
                    st = self._load_state(trial_id)
                    st["compare_job"] = {
                        "status": "error",
                        "started_at": st["compare_job"].get("started_at"),
                        "finished_at": _utc_now_iso(),
                        "error": str(exc),
                        "detail": traceback.format_exc(limit=3),
                        "report": None,
                    }
                    self._save_state(st)

        th = threading.Thread(target=_worker, daemon=True)
        self._compare_threads[trial_id] = th
        th.start()
        return self.get_trial(trial_id)

    # ------------------------------------------------------------------
    # Independent 3D Head & Neck Mesh Job (isolated from outputs/ & viewer/)
    # ------------------------------------------------------------------
    def _load_trial_mesh_pairs(self, trial_id: str, calib: StereoCalibration, expected_crc: str) -> list[StereoFramePair]:
        tdir = self._trial_dir(trial_id)
        state = self._load_state(trial_id)
        pairs: list[StereoFramePair] = []
        for entry in state.get("mesh_pairs", []):
            sid = _validate_id(str(entry["snapshot_id"]), label="snapshot_id")
            pdir = tdir / "mesh_pairs" / sid
            mpath = pdir / "manifest.json"
            if not mpath.is_file():
                continue
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            if str(manifest.get("calib_crc32") or "") != expected_crc:
                raise ValueError(f"原图组 {sid} 的标定 CRC ({manifest.get('calib_crc32')}) 与当前 DVSC ({expected_crc}) 不一致")
            img0 = cv2.imread(str(pdir / "cam0.png"), cv2.IMREAD_COLOR)
            img1 = cv2.imread(str(pdir / "cam1.png"), cv2.IMREAD_COLOR)
            if img0 is None or img1 is None:
                continue
            cams = manifest["cams"]
            f0 = CameraFrame(
                sensor_id=CAM0_DEFAULTS["sensor_id"],
                image_bgr=img0,
                timestamp_ms=float(cams[0]["timestamp_us"]) / 1000.0,
                frame_index=int(cams[0]["seq"]),
                raw_metadata={"pair_seq": int(manifest["pair_seq"]), "snapshot_id": sid},
            )
            f1 = CameraFrame(
                sensor_id=CAM1_DEFAULTS["sensor_id"],
                image_bgr=img1,
                timestamp_ms=float(cams[1]["timestamp_us"]) / 1000.0,
                frame_index=int(cams[1]["seq"]),
                raw_metadata={"pair_seq": int(manifest["pair_seq"]), "snapshot_id": sid},
            )
            pair = StereoFramePair(
                pair_id=int(manifest["pair_seq"]),
                cam0=f0,
                cam1=f1,
                sync_delta_ms=float(manifest.get("sync_delta_ms", 0.0)),
                source_mode="ssh_vicap_raw",
            )
            calib.validate_pair(pair)
            pairs.append(pair)
        return pairs

    def start_mesh_job(self, trial_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._load_state(trial_id)
            if state["mesh_job"].get("status") == "running":
                raise TrialConflictError("3D 头颈网格重建正在运行，请稍候")
            if not state.get("mesh_pairs"):
                raise ValueError("尚未抓取原分辨率双目图像，请先至少抓取 1 组原图再重建网格")
            calib, local_crc = self._load_local_dvsc()
            pairs = self._load_trial_mesh_pairs(trial_id, calib, local_crc)
            if not pairs:
                raise ValueError("没有可用的原分辨率双目图像，请补拍原图后重试")
            state["mesh_job"] = {
                "status": "running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "error": None,
                "viewer_url": None,
                "summary": None,
            }
            self._save_state(state)
            tdir = self._trial_dir(trial_id)

        def _worker() -> None:
            staging = tdir / f".stage_mesh_{uuid.uuid4().hex[:8]}"
            _chmod_private_dir(staging)
            try:
                det = self._detector_getter()
                basis = load_head_basis()
                observations = extract_multiview_observations(pairs, calib, landmark_detector=det)
                fit = fit_multiview_head_neck(
                    observations,
                    basis,
                    subject_id=f"trial_{trial_id[:8]}",
                    calibration=calib,
                )
                anchor_views = observations[fit.anchor_view_index].views_2d
                export_multiview_head_bundle(
                    fit,
                    staging,
                    subject_id=f"trial_{trial_id[:8]}",
                    source_mode=pairs[0].source_mode,
                    calibration=calib,
                    observations=anchor_views,
                    pairs=pairs,
                )
                _swap_dir_atomic(staging, tdir / "mesh_result")
                summary = {
                    "views_used": int(fit.num_views_used),
                    "pairs_input": len(pairs),
                    "surface_fit_rmse_mm": round(float(fit.surface_fit_rmse_mm), 3),
                    "anchor_fit_rmse_mm": round(float(fit.anchor_fit_rmse_mm), 3),
                    "calib_crc32": local_crc,
                }
                with self._lock:
                    st = self._load_state(trial_id)
                    st["mesh_job"] = {
                        "status": "done",
                        "started_at": st["mesh_job"].get("started_at"),
                        "finished_at": _utc_now_iso(),
                        "error": None,
                        "viewer_url": f"/api/head-trial/{trial_id}/viewer",
                        "summary": summary,
                    }
                    self._save_state(st)
            except Exception as exc:
                shutil.rmtree(staging, ignore_errors=True)
                with self._lock:
                    st = self._load_state(trial_id)
                    st["mesh_job"] = {
                        "status": "error",
                        "started_at": st["mesh_job"].get("started_at"),
                        "finished_at": _utc_now_iso(),
                        "error": str(exc),
                        "detail": traceback.format_exc(limit=3),
                        "viewer_url": None,
                        "summary": None,
                    }
                    self._save_state(st)

        th = threading.Thread(target=_worker, daemon=True)
        self._mesh_threads[trial_id] = th
        th.start()
        return self.get_trial(trial_id)

    def resolve_trial_viewer_html(self, trial_id: str) -> bytes | None:
        try:
            tdir = self._trial_dir(trial_id)
        except ValueError:
            return None
        mesh_dir = tdir / "mesh_result"
        if not mesh_dir.is_dir():
            return None
        html_path = mesh_dir / VIEWER_HTML_NAME
        if not html_path.is_file():
            html_path = export_web_viewer(mesh_dir, html_path)
        return html_path.read_bytes()
