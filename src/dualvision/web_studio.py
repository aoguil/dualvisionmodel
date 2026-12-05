"""Offline local Web Studio for operating live RV1126B dual cameras and viewing 3D scans."""
from __future__ import annotations

from datetime import datetime, timezone
import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
import traceback
from typing import Any, Callable
import webbrowser

import cv2
import numpy as np

from .calibration import (
    _board_detector,
    calibrate_stereo_from_pairs,
    compute_virtual_rectification,
    load_calibration,
    save_calibration,
    save_calibration_bin,
)
from .capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    CameraFrame,
    FixtureFrameSource,
    StereoFramePair,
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
from .spec_25pt import CutoffReason, TargetId
from .triangulation import project_cam0_points, triangulate_landmarks
from .web_viewer import VIEWER_HTML_NAME, export_web_viewer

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
        max_sync_ms: float = 16.7,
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
        self._nir25_state = unavailable_state()
        self._nir25_config = {"target_id": 1, "spot_reff_mm": 25., "smoothing": "balanced"}
        self._nir25_generation = 0
        self._nir25_updated = 0.
        self.active_model_id: str | None = "demo" if self.demo_dir.is_dir() else None

    def close(self) -> None:
        self.stop_live_stream()
        with self._detector_lock:
            if self._detector is not None:
                self._detector.close()
                self._detector = None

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

    def _capture_one_pair(self) -> tuple[StereoFramePair, str]:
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
        with self._live_cond:
            return dict(self._live_telemetry)

    def get_nir25_state(self) -> dict[str, Any]:
        with self._live_cond:
            state = self._nir25_state
            if state["seq"] and (not self._live_telemetry["running"] or time.monotonic() - self._nir25_updated > .5):
                state = unavailable_state()
            return {**state, "config": dict(self._nir25_config)}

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
            if smoothing not in ("smooth", "balanced", "fast") or type(body.get("reset", False)) is not bool:
                raise ValueError("Invalid smoothing or reset value")
            if config != self._nir25_config or body.get("reset"):
                self._nir25_config = config
                self._nir25_generation += 1
                self._nir25_state = unavailable_state()
                self._live_cond.notify_all()
            return {"config": dict(config)}

    def start_live_stream(self, *, max_duration_s: float = 120.0) -> dict[str, Any]:
        def _live_worker() -> None:
            import select
            import shlex
            import struct
            import subprocess
            import time as _time

            latest = None
            finished = False

            def _run_tracker() -> None:
                processed, generation = -1, -1
                tracker = None
                try:
                    tracker = Nir25LiveTracker(self.calib_path)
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
                        smoothing = config.pop("smoothing")
                        if revision != generation:
                            tracker.reset(smoothing)
                            generation = revision
                        state = tracker.track(
                            *frames, seq=seq, timestamps_us=timestamps, received_at=received_at,
                            fps=fps, native_sizes=dimensions, **config)
                        processed = seq
                        with self._live_cond:
                            if not finished and not self._live_stop.is_set() and revision == self._nir25_generation:
                                self._nir25_state = state
                                self._nir25_updated = received_at
                except Exception as exc:
                    with self._live_cond:
                        if not finished and not self._live_stop.is_set():
                            self._nir25_state = unavailable_state(CutoffReason.INVALID_INPUT, error=str(exc))
                finally:
                    if tracker is not None:
                        tracker.close()

            tracking = threading.Thread(target=_run_tracker, name="studio-nir25", daemon=True)
            tracking.start()

            def _publish_frames(bgr0, bgr1, sync_ms, t_prev, timestamps, dimensions):
                nonlocal latest
                t_now = _time.monotonic()
                fps = round(1.0 / max(1e-3, t_now - t_prev), 1)
                jpg0 = _encode_preview_jpeg(bgr0, max_width=860, quality=76)
                jpg1 = _encode_preview_jpeg(bgr1, max_width=860, quality=76)
                with self._live_cond:
                    self._image_cache["live_cam0"] = jpg0
                    self._image_cache["live_cam1"] = jpg1
                    self._live_seq += 1
                    latest = (self._live_seq, (bgr0, bgr1), timestamps, dimensions, t_now, fps)
                    self._live_telemetry = {
                        "running": True, "seq": self._live_seq, "fps": fps,
                        "sync_delta_ms": round(float(sync_ms), 2),
                        "cam0_corners": 0, "cam1_corners": 0, "shared_corners": 0,
                        "cam0_face_ok": any(self._nir25_state["cam0_overlay"]["points"]),
                        "cam1_face_ok": any(self._nir25_state["cam1_overlay"]["points"]),
                    }
                    self._live_cond.notify_all()
                return t_now

            t_prev = _time.monotonic()
            try:
                with self.capture_lock:
                    with self.source_factory() as source:
                        hold_fn = getattr(source, "hold_capture_session", None)
                        live_bin = Path(__file__).resolve().parents[2] / "artifacts/edge_build/rv1126b/rv1126b_live_stream"
                        ssh_base_fn = getattr(source, "_ssh_base", None)

                        if callable(hold_fn) and callable(ssh_base_fn) and live_bin.is_file():
                            with hold_fn(max_duration_s=max_duration_s):
                                base = ssh_base_fn()
                                remote_bin = "/tmp/rv1126b_live_stream"
                                up = subprocess.run(
                                    [*base, f"cat > {shlex.quote(remote_bin)} && chmod +x {shlex.quote(remote_bin)}"],
                                    input=live_bin.read_bytes(),
                                    capture_output=True,
                                    timeout=20.0,
                                    check=False,
                                )
                                if up.returncode != 0:
                                    raise RuntimeError(f"Upload live streamer failed: {up.stderr.decode(errors='replace')}")
                                import socket as _socket

                                def _recv_exact(sock: _socket.socket, n: int) -> bytes | None:
                                    buf = bytearray(n)
                                    mv = memoryview(buf)
                                    off = 0
                                    while off < n:
                                        r = sock.recv_into(mv[off:], n - off)
                                        if r <= 0:
                                            return None
                                        off += r
                                    return bytes(buf)

                                tcp_port = 18765
                                proc = subprocess.Popen(
                                    [*base, f"{shlex.quote(remote_bin)} 15 {tcp_port} 4 1 1 DVL3"],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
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
                                        w0, h0, w1, h1, sync_us, _seq = struct.unpack("<6I", hdr[4:])
                                        if hdr[:4] == b"DVL3":
                                            extension = _recv_exact(sock, 32)
                                            if extension is None:
                                                break
                                            t0, t1, nw0, nh0, nw1, nh1 = struct.unpack("<2Q4I", extension)
                                            dimensions = ((nw0, nh0), (nw1, nh1))
                                        elif hdr[:4] == b"DVL2":
                                            t0 = _time.monotonic_ns() // 1000
                                            t1 = t0 - sync_us
                                            dimensions = NATIVE_SIZES
                                        else:
                                            raise ValueError("Unknown live stream protocol")
                                        if dimensions != NATIVE_SIZES or any(
                                            d <= 0 or d > limit or d % 2
                                            for d, limit in zip((w0, h0, w1, h1), (*dimensions[0], *dimensions[1]))
                                        ):
                                            raise ValueError("Invalid DVL stream dimensions")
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
                                        t_prev = _publish_frames(bgr0, bgr1, sync_us / 1000.0, t_prev, (t0, t1), dimensions)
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
                                    source._run_adb_shell("pkill -INT rv1126b_live_stream 2>/dev/null || true; rm -f /tmp/rv1126b_live_stream", check=False)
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
                                    t_prev = _publish_frames(*(f.image_bgr for f in frames), pair.sync_delta_ms,
                                                             t_prev, timestamps, dimensions)
            except Exception as exc:
                with self._live_cond:
                    self._live_telemetry = {"running": False, "error": str(exc), "seq": self._live_seq}
                    self._live_cond.notify_all()
            finally:
                with self._live_cond:
                    finished = True
                    self._nir25_state = unavailable_state()
                    if self._live_telemetry.get("running"):
                        self._live_telemetry = {**self._live_telemetry, "running": False}
                    self._live_cond.notify_all()
                tracking.join(timeout=2)

        with self._live_cond:
            if self._live_thread is not None and self._live_thread.is_alive():
                return dict(self._live_telemetry)
            self._live_stop.clear()
            self._nir25_state = unavailable_state()
            self._live_telemetry = {"running": True, "seq": self._live_seq, "message": "正在连接 RV1126B 启动高速双目流..."}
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
        pair, serial = self._capture_one_pair()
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

    def run_calibration(self) -> dict[str, Any]:
        cfg = self._board_cfg()
        with FixtureFrameSource(self.board_dir, loop=False) as source:
            calib = calibrate_stereo_from_pairs(
                (source.capture_pair(self.max_sync_ms) for _ in range(len(source))),
                cfg,
                max_sync_delta_ms=self.max_sync_ms,
            )
        self.calib_path.parent.mkdir(parents=True, exist_ok=True)
        save_calibration(calib, self.calib_path)
        save_calibration_bin(calib, self.calib_bin_path)
        return {
            "calib_path": str(self.calib_path),
            "calib_bin_path": str(self.calib_bin_path),
            "baseline_mm": round(float(calib.baseline_mm), 2),
            "stereo_rms_px": round(float(calib.stereo_rms_px), 3),
            "epipolar_median_px": round(float(calib.epipolar_median_px), 3),
            "pairs_used": int(calib.pairs_used),
        }

    def capture_scan_slot(self, subject_id: str, slot_idx: int) -> dict[str, Any]:
        sid = _sanitize_subject_id(subject_id)
        if not (0 <= int(slot_idx) < len(STUDIO_POSE_PROMPTS)):
            raise ValueError(f"slot_idx must be in 0..{len(STUDIO_POSE_PROMPTS) - 1}")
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
        self._image_cache[key0] = _encode_preview_jpeg(vis0, max_width=720, quality=82)
        self._image_cache[key1] = _encode_preview_jpeg(vis1, max_width=720, quality=82)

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
    studio_html_bytes = _STUDIO_HTML_TEMPLATE.encode("utf-8")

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
                self.send_header("Content-Length", str(len(studio_html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(studio_html_bytes)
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
            if path_part == "/api/live/status":
                self._send_json(session.get_live_status())
                return
            if path_part in ("/api/live/cam0.mjpg", "/api/live/cam1.mjpg"):
                key = "live_cam0" if "cam0" in path_part else "live_cam1"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with session._live_cond:
                            if session._live_seq == last_seq and session._live_telemetry.get("running", True):
                                session._live_cond.wait(timeout=2.0)
                            seq = session._live_seq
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
                        elif not running and seq == last_seq:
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
                if route == "/api/live/nir25/config":
                    self._send_json(session.configure_nir25(body))
                    return
                if route == "/api/live/start":
                    self._send_json(session.start_live_stream(max_duration_s=float(body.get("max_duration_s", 120.0))))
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
                    self._send_json(session.run_calibration())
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
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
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
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DualVision RV1126B 双目 3D 扫描工作台</title>
<style>
  :root {
    --bg: #0b111b;
    --panel: #111a2b;
    --card: #162238;
    --border: rgba(148, 163, 184, 0.20);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .title-wrap { display: flex; align-items: center; gap: 10px; }
  .title-wrap h1 { margin: 0; font-size: 16px; color: #f8fafc; }
  .pill {
    font-size: 12px;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--accent);
  }
  .pill.ok {
    background: rgba(52, 211, 153, 0.14);
    border-color: rgba(52, 211, 153, 0.4);
    color: var(--ok);
  }
  .pill.warn {
    background: rgba(251, 191, 36, 0.14);
    border-color: rgba(251, 191, 36, 0.4);
    color: var(--warn);
  }
  nav.tabs { display: flex; gap: 8px; }
  button.tab-btn {
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--text);
    padding: 7px 14px;
    border-radius: 9px;
    font-size: 13px;
    cursor: pointer;
  }
  button.tab-btn.active {
    background: rgba(56, 189, 248, 0.22);
    border-color: var(--accent);
    color: #fff;
    font-weight: 600;
  }
  main {
    flex: 1 1 auto;
    position: relative;
    overflow-y: auto;
  }
  .tab-page {
    display: none;
    height: 100%;
    padding: 16px 20px;
    overflow-y: auto;
  }
  .tab-page.active { display: block; }
  #page-viewer { padding: 0; overflow: hidden; display: none; flex-direction: column; }
  #page-viewer.active { display: flex; }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    padding: 12px 14px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 14px;
  }
  .btn-primary, .btn-sec, .btn-danger {
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 13px;
    cursor: pointer;
    color: #f8fafc;
    background: #1e293b;
  }
  .btn-primary {
    background: linear-gradient(135deg, #0284c7, #0ea5e9);
    border-color: #38bdf8;
    font-weight: 600;
  }
  .btn-danger {
    background: rgba(239, 68, 68, 0.16);
    border-color: rgba(248, 113, 113, 0.45);
    color: #fecaca;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  input[type="text"], select {
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    font-size: 13px;
  }
  .dual-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px;
    margin-bottom: 14px;
  }
  .cam-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
  }
  .cam-card h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted); }
  .cam-frame {
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #070b12;
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-size: 13px;
  }
  .cam-frame img { width: 100%; height: 100%; object-fit: contain; display: none; }
  .nir-view { position: relative; }
  .nir-view canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  .nir-view.mirror img { transform: scaleX(-1); }
  #nir-gate { font-size: 1.3rem; font-weight: 750; color: #ff8997; }
  #nir-gate.open { color: #6ee7a6; }
  #nir-reasons { color: #ffadb6; overflow-wrap: anywhere; }
  #nir-points { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 4px 14px; font-variant-numeric: tabular-nums; }
  .pose-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
  }
  .pose-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .pose-card.done { border-color: rgba(52, 211, 153, 0.55); }
  .pose-head { display: flex; justify-content: space-between; align-items: center; }
  .pose-title { font-weight: 700; font-size: 14px; color: #f8fafc; }
  .pose-desc { font-size: 12px; color: var(--muted); min-height: 32px; }
  .thumb-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }
  .thumb-box {
    aspect-ratio: 16 / 9;
    background: #070b12;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    color: #64748b;
  }
  .thumb-box img { width: 100%; height: 100%; object-fit: cover; }
  .status-box {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 13px;
    margin-bottom: 14px;
    color: #e2e8f0;
  }
  .viewer-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  #viewer-frame {
    flex: 1 1 auto;
    width: 100%;
    border: none;
    background: #0b111b;
  }
  .faceid-layout {
    display: grid;
    grid-template-columns: minmax(340px, 430px) 1fr;
    gap: 20px;
    align-items: start;
  }
  @media (max-width: 900px) { .faceid-layout { grid-template-columns: 1fr; } }
  .faceid-stage {
    background: radial-gradient(circle at 50% 45%, #16243d 0%, #090f1a 78%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 22px 18px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
  }
  .faceid-ring-wrap {
    position: relative;
    width: 320px;
    height: 320px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .faceid-viewport {
    width: 256px;
    height: 256px;
    border-radius: 50%;
    overflow: hidden;
    background: #05080f;
    position: relative;
    border: 2px solid rgba(148, 163, 184, 0.25);
    box-shadow: 0 0 36px rgba(56, 189, 248, 0.14);
  }
  #faceid-video {
    width: 100%;
    height: 100%;
    object-fit: cover;
    transform: scaleX(-1);
    display: none;
  }
  #faceid-rv-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: none;
  }
  #faceid-placeholder {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 26px;
    font-size: 13px;
    color: var(--muted);
    line-height: 1.6;
  }
  #faceid-svg {
    position: absolute;
    inset: 0;
    width: 320px;
    height: 320px;
    pointer-events: none;
  }
  .ring-arc {
    fill: none;
    stroke: rgba(148, 163, 184, 0.24);
    stroke-width: 9;
    stroke-linecap: round;
    transition: stroke 0.25s ease, filter 0.25s ease;
  }
  .ring-arc.active {
    stroke: #38bdf8;
    filter: drop-shadow(0 0 6px rgba(56, 189, 248, 0.75));
  }
  .ring-arc.done {
    stroke: #34d399;
    filter: drop-shadow(0 0 8px rgba(52, 211, 153, 0.8));
  }
  .faceid-prompt-main {
    font-size: 16px;
    font-weight: 700;
    color: #f8fafc;
    text-align: center;
    min-height: 24px;
  }
  .faceid-prompt-sub {
    font-size: 12px;
    color: var(--muted);
    text-align: center;
    min-height: 18px;
  }
  .sector-list {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 10px;
  }
  .sector-chip {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .sector-chip.done { border-color: rgba(52, 211, 153, 0.6); }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <h1>DualVision 实拍双目 3D 扫描工作台</h1>
    <span id="hdr-transport" class="pill">连接中...</span>
    <span id="hdr-calib" class="pill warn">未标定</span>
  </div>
  <nav class="tabs">
    <button class="tab-btn active" id="tab-calib">实时双目 &amp; 标定</button>
    <button class="tab-btn" id="tab-scan">2. 扫描我的脸</button>
    <button class="tab-btn" id="tab-viewer">3. 3D 网页查看</button>
    <button class="tab-btn" id="tab-track">4. 追踪 &amp; 板端部署</button>
  </nav>
</header>

<main>
  <section id="page-calib" class="tab-page active">
    <h2>实时双目 25 点安全追踪</h2>
    <div class="status-box" aria-live="polite">
      <div id="nir-gate">🔴 硬件断光 CUTOFF_LASER</div>
      <div id="nir-reasons">等待双目追踪结果</div>
      <div id="nir-telemetry"></div>
    </div>
    <div class="toolbar">
      <div id="nir-targets" role="group" aria-label="照射靶区"></div>
      <label>光斑 <select id="nir-spot"><option value="25">5 cm</option><option value="15">3 cm</option></select></label>
      <label>平滑 <select id="nir-smoothing"><option value="balanced">均衡</option><option value="smooth">稳定</option><option value="fast">灵敏</option></select></label>
      <label><input type="checkbox" id="nir-mirror"> 镜像</label>
      <label><input type="checkbox" id="nir-labels" checked> 点号</label>
    </div>
    <div class="toolbar">
      <button class="btn-primary" id="btn-live-toggle">▶ 开启连续实时视频</button>
      <button class="btn-sec" id="btn-preview">单帧抓拍预览</button>
      <a class="btn-sec" href="/api/charuco.pdf" target="_blank" style="text-decoration:none;">打开 A4 ChArUco 标定板 PDF</a>
      <button class="btn-primary" id="btn-calib-cap">采集 1 组标定板姿态 (<span id="calib-count">0</span>)</button>
      <label style="font-size:12px; color:var(--muted);">
        <input type="checkbox" id="chk-force-calib" /> 强制采纳（忽略最少6角点）
      </label>
      <button class="btn-sec" id="btn-calib-undo">撤销最后一组</button>
      <button class="btn-danger" id="btn-calib-clear">清空标定图</button>
      <button class="btn-primary" id="btn-calib-run">开始双目标定 (建议 10~15 组)</button>
    </div>
    <div id="calib-msg" class="status-box">准备就绪：将双目模组固定后，点击「拍摄实时预览」确认两路画面清晰，再手持 ChArUco 标定板采集多角度图像。</div>
    <div class="dual-grid">
      <div class="cam-card">
        <h3>左目 Cam0 (sc530ai · 2880×1616)</h3>
        <div class="cam-frame nir-view">
          <img id="preview-img-0" alt="cam0 preview" />
          <canvas id="nir-canvas-0" aria-hidden="true"></canvas>
          <span id="preview-empty-0">点击上方「拍摄实时预览」获取实时画面</span>
        </div>
      </div>
      <div class="cam-card">
        <h3>右目 Cam1 (gc2093 · 1920×1080)</h3>
        <div class="cam-frame nir-view">
          <img id="preview-img-1" alt="cam1 preview" />
          <canvas id="nir-canvas-1" aria-hidden="true"></canvas>
          <span id="preview-empty-1">点击上方「拍摄实时预览」获取实时画面</span>
        </div>
      </div>
    </div>
    <details><summary>25 点 3D 坐标（X · Y · Z mm）</summary><div id="nir-points"></div></details>
  </section>

  <section id="page-scan" class="tab-page">
    <div class="toolbar">
      <label style="font-size:13px;">被试 ID：<input type="text" id="input-subject" value="me_01" /></label>
      <label style="font-size:13px;">建模模式：
        <select id="select-mode">
          <option value="head_neck">完整头部+双耳+颈部（1~5视角通用 + 真人贴图）</option>
          <option value="face_only">快速单帧面部建模（正脸 + 真人贴图）</option>
        </select>
      </label>
      <label style="font-size:12px; color:var(--muted);">
        <input type="checkbox" id="chk-countdown" checked /> 拍摄前倒计时 2 秒（方便摆好角度）
      </label>
      <button class="btn-danger" id="btn-scan-clear">清空当前扫描照片</button>
      <button class="btn-primary" id="btn-reconstruct">🚀 开始双目 3D 建模并查看我的 3D 脸</button>
    </div>
    <div id="scan-msg" class="status-box">提示：至少拍摄「正面 0°」1 组即可生成带真人贴图的 3D 面部；拍齐 5 个角度可完整重建双耳、侧面下颌与颈部。</div>
    <div id="pose-grid" class="pose-grid"></div>
  </section>

  <section id="page-viewer" class="tab-page">
    <div class="viewer-bar">
      <span style="font-size:13px; color:var(--muted);">当前 3D 模型：</span>
      <select id="model-select"></select>
      <button class="btn-sec" id="btn-refresh-models">刷新列表</button>
      <a id="link-fullscreen" class="btn-sec" href="/viewer/demo" target="_blank" style="text-decoration:none;">新标签全屏打开</a>
      <span id="viewer-hint" style="font-size:12px; color:var(--muted);">实拍人像默认进入「真人贴图」模式，也可切换「肤质光影」/「解剖分区」</span>
    </div>
    <iframe id="viewer-frame" src="/viewer/demo" title="DualVision 3D Viewer"></iframe>
  </section>
  <section id="page-track" class="tab-page">
    <div class="toolbar">
      <label style="font-size:13px;">模型：<select id="track-model"></select></label>
      <label style="font-size:13px;">瞄准目标：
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
      <label style="font-size:13px;">后端：
        <select id="track-backend">
          <option value="auto">auto</option>
          <option value="edge-host">edge-host (C99)</option>
          <option value="python">python</option>
        </select>
      </label>
      <button class="btn-primary" id="btn-track-live">抓取双目并追踪</button>
    </div>
    <div class="toolbar">
      <label style="font-size:13px;">离线 5 视角仿真：
        <select id="track-view">
          <option value="0">0° 正面</option>
          <option value="1">-58° 右侧</option>
          <option value="2">+58° 左侧</option>
          <option value="3">-80° 大侧颜（无 FaceMesh）</option>
          <option value="4">+12° / -20° 抬头颈部</option>
        </select>
      </label>
      <button class="btn-sec" id="btn-track-sim">离线 5 视角仿真测试</button>
      <button class="btn-sec" id="btn-deploy-stage">打包 RV1126B 部署包</button>
      <button class="btn-primary" id="btn-deploy-ssh">一键部署到 RV1126B</button>
    </div>
    <div id="track-msg" class="status-box">选择模型与目标后，点击「抓取双目并追踪」或运行离线仿真；眼部安全球与瞄准十字线将叠加在双目画面上。</div>
    <div class="dual-grid">
      <div class="cam-card"><h3>Cam0 追踪叠加</h3><div class="cam-frame"><img id="track-img-0" alt="track cam0" /><span id="track-empty-0">暂无画面</span></div></div>
      <div class="cam-card"><h3>Cam1 追踪叠加</h3><div class="cam-frame"><img id="track-img-1" alt="track cam1" /><span id="track-empty-1">暂无画面</span></div></div>
    </div>
    <div class="dual-grid">
      <div class="cam-card"><h3>眼部安全</h3><div id="track-safety" style="font-size:22px;font-weight:700;">--</div><div id="track-clearance" style="color:var(--muted);font-size:13px;"></div></div>
      <div class="cam-card"><h3>云台瞄准</h3><div id="track-aim" style="font-size:14px;">--</div></div>
      <div class="cam-card"><h3>头部姿态</h3><div id="track-pose" style="font-size:14px;">--</div></div>
      <div class="cam-card"><h3>延迟 &amp; 后端</h3><div id="track-latency" style="font-size:14px;">--</div></div>
    </div>
  </section>
</main>

<script>
(function () {
  "use strict";

  var appState = {
    subjectId: "me_01",
    busy: false,
    pollTimer: null,
  };

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function showTab(name) {
    ["calib", "scan", "viewer", "track"].forEach(function (t) {
      document.getElementById("tab-" + t).classList.toggle("active", t === name);
      document.getElementById("page-" + t).classList.toggle("active", t === name);
    });
  }

  document.getElementById("tab-calib").onclick = function () { showTab("calib"); };
  document.getElementById("tab-scan").onclick = function () { showTab("scan"); };
  document.getElementById("tab-viewer").onclick = function () { showTab("viewer"); };
  document.getElementById("tab-track").onclick = function () { showTab("track"); };

  async function apiPost(url, payload) {
    var resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    var data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || ("HTTP " + resp.status));
    }
    return data;
  }

  async function apiGet(url) {
    var resp = await fetch(url);
    var data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || ("HTTP " + resp.status));
    }
    return data;
  }

  function updatePreviewImages(cam0Url, cam1Url) {
    var ts = Date.now();
    [0, 1].forEach(function (idx) {
      var u = idx === 0 ? cam0Url : cam1Url;
      var img = document.getElementById("preview-img-" + idx);
      var empty = document.getElementById("preview-empty-" + idx);
      if (u) {
        img.src = u + "?t=" + ts;
        img.style.display = "block";
        empty.style.display = "none";
      }
    });
  }

  function renderPoseCards(slots) {
    var grid = document.getElementById("pose-grid");
    var ts = Date.now();
    grid.innerHTML = slots.map(function (s) {
      var faceTag = s.captured
        ? ((s.cam0_face_ok && s.cam1_face_ok) ? '<span class="pill ok">双目人脸OK</span>' : '<span class="pill">已采轮廓</span>')
        : '<span class="pill warn">待拍摄</span>';
      var t0 = s.cam0_url ? ('<img src="' + esc(s.cam0_url) + '?t=' + ts + '" />') : "左目 Cam0";
      var t1 = s.cam1_url ? ('<img src="' + esc(s.cam1_url) + '?t=' + ts + '" />') : "右目 Cam1";
      return '<div class="pose-card ' + (s.captured ? "done" : "") + '">' +
        '<div class="pose-head"><span class="pose-title">' + (s.slot + 1) + '. ' + esc(s.title) + '</span>' + faceTag + '</div>' +
        '<div class="pose-desc">' + esc(s.instruction) + '</div>' +
        '<div class="thumb-pair"><div class="thumb-box">' + t0 + '</div><div class="thumb-box">' + t1 + '</div></div>' +
        '<div style="display:flex; gap:8px;">' +
          '<button class="btn-primary" data-cap-slot="' + s.slot + '">' + (s.captured ? "重新拍摄" : "拍摄此姿态") + '</button>' +
          '<button class="btn-sec" data-clr-slot="' + s.slot + '"' + (s.captured ? "" : " disabled") + '>清除</button>' +
        '</div>' +
      '</div>';
    }).join("");

    Array.from(grid.querySelectorAll("[data-cap-slot]")).forEach(function (btn) {
      btn.onclick = function () { captureSlot(Number(btn.getAttribute("data-cap-slot"))); };
    });
    Array.from(grid.querySelectorAll("[data-clr-slot]")).forEach(function (btn) {
      btn.onclick = function () { clearSlot(Number(btn.getAttribute("data-clr-slot"))); };
    });
  }

  function setViewerModel(modelId) {
    if (!modelId) return;
    var url = "/viewer/" + encodeURIComponent(modelId) + "?t=" + Date.now();
    var iframe = document.getElementById("viewer-frame");
    if (iframe.getAttribute("src") !== url) {
      iframe.setAttribute("src", url);
    }
    document.getElementById("link-fullscreen").setAttribute("href", "/viewer/" + encodeURIComponent(modelId));
    var sel = document.getElementById("model-select");
    if (sel.value !== modelId) sel.value = modelId;
  }

  async function refreshStatus(selectModelId) {
    appState.subjectId = document.getElementById("input-subject").value.trim() || "me_01";
    var st = await apiGet("/api/status?subject_id=" + encodeURIComponent(appState.subjectId));
    document.getElementById("hdr-transport").textContent = "设备: " + st.transport;
    var calBadge = document.getElementById("hdr-calib");
    if (st.calibrated && st.calibration) {
      calBadge.textContent = "已标定 · 基线 " + st.calibration.baseline_mm + " mm · RMS " + st.calibration.stereo_rms_px + " px";
      calBadge.className = "pill ok";
    } else {
      calBadge.textContent = "未标定（标定板 " + st.board_pairs_count + " 组）";
      calBadge.className = "pill warn";
    }
    document.getElementById("calib-count").textContent = String(st.board_pairs_count);
    renderPoseCards(st.slots || []);

    var tsel = document.getElementById("track-model");
    var tprev = tsel.value || st.active_model_id;
    tsel.innerHTML = (st.models || []).map(function (m) {
      return '<option value="' + esc(m.id) + '">' + esc(m.label) + '</option>';
    }).join("");
    if (tprev && Array.from(tsel.options).some(function (o) { return o.value === tprev; })) tsel.value = tprev;

    var sel = document.getElementById("model-select");
    var prev = selectModelId || sel.value || st.active_model_id;
    sel.innerHTML = (st.models || []).map(function (m) {
      return '<option value="' + esc(m.id) + '">' + esc(m.label) + '</option>';
    }).join("");
    if (prev && Array.from(sel.options).some(function (o) { return o.value === prev; })) {
      sel.value = prev;
      if (selectModelId) setViewerModel(selectModelId);
    } else if (sel.options.length > 0) {
      setViewerModel(sel.options[0].value);
    }
  }

  var nirState = null;
  var nirFetching = false;
  var nirRevision = 0;
  var nirDisplay = [[], []];
  var nirColors = ["#6be8ff", "#58e5a4", "#ffd17a", "#c6a3ff"];
  var nirEdges = [[0,1],[2,3],[0,4],[2,4],[4,5],[5,6],[6,7],[6,8],
                  [9,11],[11,10],[9,13],[10,14],[9,12],[10,12],[15,16],[17,18],
                  [19,20],[20,21],[20,22],[21,23],[22,24],[23,19],[24,19]];
  var nirTargetButtons = [];
  var nirTargetNames = ["无靶区","左法令纹","右法令纹","左嘴角","右嘴角","左耳","右耳","正颈","左颈","右颈"];
  nirTargetNames.forEach(function (name, i) {
    var button = document.createElement("button");
    button.className = "btn-sec";
    button.textContent = name;
    button.onclick = function () { configureNir({target_id:i}); };
    document.getElementById("nir-targets").appendChild(button);
    nirTargetButtons.push(button);
  });
  var nirCoordinates = Array.from({length:25}, function (_, i) {
    var el = document.createElement("span");
    el.textContent = "P" + i + " · —";
    document.getElementById("nir-points").appendChild(el);
    return el;
  });
  document.getElementById("nir-spot").onchange = function (event) {
    configureNir({spot_reff_mm:Number(event.target.value)});
  };
  document.getElementById("nir-smoothing").onchange = function (event) {
    configureNir({smoothing:event.target.value});
  };
  document.getElementById("nir-mirror").onchange = function (event) {
    document.querySelectorAll(".nir-view").forEach(function (el) {
      el.classList.toggle("mirror", event.target.checked);
    });
  };

  function applyNirConfig(config) {
    if (!config) return;
    nirTargetButtons.forEach(function (button, i) {
      button.className = i === config.target_id ? "btn-primary" : "btn-sec";
      button.setAttribute("aria-pressed", String(i === config.target_id));
    });
    document.getElementById("nir-spot").value = config.spot_reff_mm;
    document.getElementById("nir-smoothing").value = config.smoothing;
  }

  async function configureNir(config) {
    ++nirRevision;
    nirState = null;
    drawNirStatus(null);
    try {
      var result = await apiPost("/api/live/nir25/config", config);
      applyNirConfig(result.config);
    } catch (e) {
      document.getElementById("nir-reasons").textContent = e.message;
    }
  }

  function drawNirStatus(state) {
    var safety = state && state.safety;
    var open = safety && !safety.cutoff_laser;
    var gate = document.getElementById("nir-gate");
    gate.classList.toggle("open", Boolean(open));
    gate.textContent = open ? "🟢 允许出光 GATE OPEN" : "🔴 硬件断光 CUTOFF_LASER";
    var reasons = state && (state.error || [safety.message, ...safety.cutoff_reasons_list].filter(Boolean).join(" · "));
    document.getElementById("nir-reasons").textContent = (reasons || "等待双目追踪结果") +
      (safety && (safety.guidance_flags & 1) ? " · ⚠️ 请微调转头（入射角 > 35°）" : "");
    document.getElementById("nir-telemetry").textContent = state && state.seq ?
      state.fps + " fps 视频 · " + state.track_fps + " fps 追踪 · " + state.latency_ms + " ms 延迟 · " +
      state.sync_delta_ms + " ms 同步差 · " + (safety.reproj_rmse_px?.toFixed(2) ?? "—") +
      " px RMSE · " + safety.skull_common_count + " 头骨共视 · " + safety.head_speed_mm_s.toFixed(1) +
      " mm/s · 入射角 " + (safety.incidence_deg?.toFixed(1) ?? "—") + "°" : "";
    nirCoordinates.forEach(function (el, i) {
      var point = state && state.points_mm[i];
      el.textContent = "P" + i + " · " + (point ? point.xyz_cam0_mm.map(x => x.toFixed(1)).join(" / ") : "—");
      el.title = point?.source || "";
    });
  }

  var nirLastResponse = 0;
  setInterval(async function () {
    if (!liveRunning || nirFetching) return;
    nirFetching = true;
    var revision = nirRevision;
    try {
      var state = await apiGet("/api/live/nir25");
      if (liveRunning && revision === nirRevision) {
        nirState = state;
        nirLastResponse = performance.now();
        applyNirConfig(state.config);
        drawNirStatus(state);
      }
    } catch (e) {
      nirState = null;
      drawNirStatus(null);
    } finally {
      nirFetching = false;
    }
  }, 50);
  applyNirConfig({target_id:1, spot_reff_mm:25, smoothing:"balanced"});

  var nirDrawTime = 0;
  function drawNir(now) {
    requestAnimationFrame(drawNir);
    if (nirState && now - nirLastResponse > 500) {
      nirState = null;
      drawNirStatus(null);
    }
    var alpha = 1 - Math.exp(-Math.max(0, now - nirDrawTime) / 24);
    nirDrawTime = now;
    for (var view = 0; view < 2; view++) {
      var canvas = document.getElementById("nir-canvas-" + view);
      var img = document.getElementById("preview-img-" + view);
      var w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
      if (!w || !h) continue;
      if (canvas.width !== Math.round(w*dpr)) canvas.width = Math.round(w*dpr);
      if (canvas.height !== Math.round(h*dpr)) canvas.height = Math.round(h*dpr);
      var ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!liveRunning || !nirState || !img.naturalWidth) {
        nirDisplay[view] = [];
        continue;
      }
      var scale = Math.min(w/img.naturalWidth, h/img.naturalHeight);
      var iw = img.naturalWidth*scale, ih = img.naturalHeight*scale;
      var mirror = document.getElementById("nir-mirror").checked;
      var screen = (u,v) => [(w-iw)/2 + iw*(mirror ? 1-u : u), (h-ih)/2 + ih*v];
      var overlay = nirState["cam" + view + "_overlay"];
      var display = nirDisplay[view];
      var points = overlay.points.map(function (point, i) {
        if (!point) return display[i] = null;
        var previous = display[i];
        var u = previous ? previous.u + alpha*(point.u-previous.u) : point.u;
        var v = previous ? previous.v + alpha*(point.v-previous.v) : point.v;
        display[i] = {u:u, v:v};
        return screen(u,v);
      });
      var color = i => nirColors[i < 9 ? 0 : i < 15 ? 1 : i < 19 ? 2 : 3];
      var line = function (a,b) {
        ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      };
      ctx.lineWidth = 1.2;
      nirEdges.forEach(function (edge) {
        if (points[edge[0]] && points[edge[1]]) {
          ctx.strokeStyle = color(edge[0]) + "95";
          line(points[edge[0]],points[edge[1]]);
        }
      });
      var intrusion = nirState.safety.cutoff_reasons_list.includes("EYE_SPHERE_INTRUSION");
      overlay.eye_spheres.forEach(function (ring) {
        if (!ring || !ring.length) return;
        ctx.beginPath();
        ctx.moveTo(...screen(...ring[0]));
        ring.slice(1).forEach(uv => ctx.lineTo(...screen(...uv)));
        ctx.closePath();
        ctx.lineWidth = 2;
        ctx.strokeStyle = intrusion ? (Math.floor(now/170)%2 ? "#ff2f52" : "#fff2f4") : "#52dbff";
        ctx.fillStyle = intrusion ? "#ff284a55" : "#38bdf833";
        ctx.fill(); ctx.stroke();
      });
      if (overlay.target) {
        var c = screen(...overlay.target[0]), end = screen(...overlay.target[1]);
        ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 2;
        line([c[0]-8,c[1]],[c[0]+8,c[1]]);
        line([c[0],c[1]-8],[c[0],c[1]+8]);
        line(c,end);
        var angle = Math.atan2(end[1]-c[1],end[0]-c[0]);
        for (var sign of [-1,1]) line(end,[end[0]-7*Math.cos(angle+sign*.5),end[1]-7*Math.sin(angle+sign*.5)]);
      }
      ctx.font = "11px monospace";
      points.forEach(function (p, i) {
        if (!p) return;
        var point = overlay.points[i];
        ctx.fillStyle = ctx.strokeStyle = color(i);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(p[0],p[1],point.source === "TEMPLATE_FILLED" ? 4.5 : 3,0,2*Math.PI);
        if (point.source === "TRIANGULATED") ctx.fill();
        else {
          if (point.source === "TEMPLATE_FILLED") ctx.setLineDash([2,2]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (document.getElementById("nir-labels").checked) {
          ctx.strokeStyle = "#08131b"; ctx.lineWidth = 2.5;
          ctx.strokeText("P"+i,p[0]+5,p[1]-4); ctx.fillText("P"+i,p[0]+5,p[1]-4);
        }
        if (!point.glare_weight) {
          ctx.strokeStyle = "#ff3e59"; ctx.lineWidth = 2;
          line([p[0]+4,p[1]+4],[p[0]+9,p[1]+9]);
          line([p[0]+4,p[1]+9],[p[0]+9,p[1]+4]);
        }
      });
    }
  }
  requestAnimationFrame(drawNir);

  var liveStreamTimer = null;
  var liveRunning = false;

  function setLiveBtn(on) {
    liveRunning = on;
    if (!on) {
      ++nirRevision;
      nirState = null;
      nirDisplay = [[], []];
      drawNirStatus(null);
    }
    var btn = document.getElementById("btn-live-toggle");
    btn.textContent = on ? "⏹ 停止实时视频" : "▶ 开启连续实时视频";
    btn.className = on ? "btn-danger" : "btn-primary";
  }

  async function stopLiveIfRunning() {
    if (!liveRunning) return;
    if (liveStreamTimer) { clearInterval(liveStreamTimer); liveStreamTimer = null; }
    setLiveBtn(false);
    try { await apiPost("/api/live/stop", {}); } catch (e) {}
  }

  document.getElementById("btn-live-toggle").onclick = async function () {
    var box = document.getElementById("calib-msg");
    if (liveRunning) {
      box.textContent = "正在停止连续视频流并恢复板端服务...";
      await stopLiveIfRunning();
      box.textContent = "已停止连续视频流。";
      return;
    }
    box.textContent = "正在连接 RV1126B 启动连续双目视频流（首次停用 rkipc 约需 2~3 秒）...";
    try {
      await apiPost("/api/live/start", { max_duration_s: 120 });
      setLiveBtn(true);
      updatePreviewImages("/api/live/cam0.mjpg", "/api/live/cam1.mjpg");
      if (liveStreamTimer) clearInterval(liveStreamTimer);
      liveStreamTimer = setInterval(async function () {
        try {
          var st = await apiGet("/api/live/status");
          if (!st.running) {
            clearInterval(liveStreamTimer);
            liveStreamTimer = null;
            setLiveBtn(false);
            if (st.error) box.textContent = "视频流已停止: " + st.error;
            return;
          }
          if (st.seq > 0) {
            box.textContent = "实时双目视频流中 · 帧 #" + st.seq + " · " + (st.fps || "-") + " fps | 同步差 " +
              st.sync_delta_ms + " ms";
          }
        } catch (e) {}
      }, 450);
    } catch (err) {
      setLiveBtn(false);
      box.textContent = "启动连续视频流失败: " + err.message;
    }
  };

  document.getElementById("btn-preview").onclick = async function () {
    await stopLiveIfRunning();
    var box = document.getElementById("calib-msg");
    box.textContent = "正在通过 Wi-Fi 从 RV1126B 抓取同步双目画面...";
    try {
      var res = await apiPost("/api/preview", {});
      updatePreviewImages(res.cam0_url, res.cam1_url);
      box.textContent = "同步差 " + res.sync_delta_ms + " ms | 左目角点 " + res.cam0_corners +
        " · 右目角点 " + res.cam1_corners + " · 共视角点 " + res.shared_corners +
        " | 人脸识别: 左=" + (res.cam0_face_ok ? "OK" : "未检出") + " 右=" + (res.cam1_face_ok ? "OK" : "未检出");
    } catch (err) {
      box.textContent = "预览失败: " + err.message;
    }
  };

  document.getElementById("btn-calib-cap").onclick = async function () {
    var box = document.getElementById("calib-msg");
    var force = document.getElementById("chk-force-calib").checked;
    box.textContent = "正在采集并检测 ChArUco 标定板角点...";
    try {
      var res = await apiPost("/api/calib/capture", { force: force, min_shared_corners: 6 });
      updatePreviewImages(res.cam0_url, res.cam1_url);
      box.textContent = res.message + " (sync=" + res.sync_delta_ms + " ms)";
      await refreshStatus();
    } catch (err) {
      box.textContent = "标定图采集失败: " + err.message;
    }
  };

  document.getElementById("btn-calib-undo").onclick = async function () {
    await apiPost("/api/calib/reset", { last_only: true });
    document.getElementById("calib-msg").textContent = "已撤销最近一组标定图像。";
    await refreshStatus();
  };

  document.getElementById("btn-calib-clear").onclick = async function () {
    await apiPost("/api/calib/reset", { last_only: false });
    document.getElementById("calib-msg").textContent = "已清空标定目录。";
    await refreshStatus();
  };

  document.getElementById("btn-calib-run").onclick = async function () {
    var box = document.getElementById("calib-msg");
    box.textContent = "正在计算双目内参与外参联合光束平差（Bundle Adjustment）...";
    try {
      var res = await apiPost("/api/calib/run", {});
      box.textContent = "标定成功！基线 " + res.baseline_mm + " mm，立体 RMS " +
        res.stereo_rms_px + " px，对极中位误差 " + res.epipolar_median_px + " px（使用 " + res.pairs_used + " 组图像）。现在可切换「2. 扫描我的脸」。";
      await refreshStatus();
    } catch (err) {
      box.textContent = "标定失败: " + err.message;
    }
  };

  function sleepMs(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  async function captureSlot(slotIdx) {
    var box = document.getElementById("scan-msg");
    var sid = document.getElementById("input-subject").value.trim() || "me_01";
    if (document.getElementById("chk-countdown").checked) {
      box.textContent = "请对准姿态 " + (slotIdx + 1) + "，2 秒后自动抓取双目画面...";
      await sleepMs(1000);
      box.textContent = "请保持静止，1 秒后抓取...";
      await sleepMs(1000);
    }
    box.textContent = "正在从 RV1126B 抓取第 " + (slotIdx + 1) + " 个姿态并检测关键点...";
    try {
      var res = await apiPost("/api/scan/capture", { subject_id: sid, slot: slotIdx });
      box.textContent = "姿态 " + (slotIdx + 1) + " 已保存（同步差 " + res.sync_delta_ms +
        " ms | 左眼人脸=" + (res.cam0_face_ok ? "OK" : "侧面") + " 右眼人脸=" + (res.cam1_face_ok ? "OK" : "侧面") + "）。";
      await refreshStatus();
    } catch (err) {
      box.textContent = "采集姿态失败: " + err.message;
    }
  }

  async function clearSlot(slotIdx) {
    var sid = document.getElementById("input-subject").value.trim() || "me_01";
    await apiPost("/api/scan/clear", { subject_id: sid, slot: slotIdx });
    await refreshStatus();
  }

  document.getElementById("btn-scan-clear").onclick = async function () {
    var sid = document.getElementById("input-subject").value.trim() || "me_01";
    await apiPost("/api/scan/clear", { subject_id: sid });
    document.getElementById("scan-msg").textContent = "已清空当前被试的扫描照片。";
    await refreshStatus();
  };

  document.getElementById("btn-reconstruct").onclick = async function () {
    var sid = document.getElementById("input-subject").value.trim() || "me_01";
    var mode = document.getElementById("select-mode").value;
    var box = document.getElementById("scan-msg");
    try {
      await apiPost("/api/scan/reconstruct", { subject_id: sid, mode: mode });
      box.textContent = "后台正在计算三维点云、头部参数化拟合与真人纹理烘焙，请稍候...";
      if (appState.pollTimer) clearInterval(appState.pollTimer);
      appState.pollTimer = setInterval(async function () {
        var job = await apiGet("/api/job");
        box.textContent = job.message || job.status;
        if (job.status === "done") {
          clearInterval(appState.pollTimer);
          appState.pollTimer = null;
          await refreshStatus(job.subject_id);
          showTab("viewer");
        } else if (job.status === "error") {
          clearInterval(appState.pollTimer);
          appState.pollTimer = null;
        }
      }, 450);
    } catch (err) {
      box.textContent = "无法启动 3D 重建: " + err.message;
    }
  };

  function showTrackResult(res) {
    var ts = Date.now();
    [0, 1].forEach(function (i) {
      var img = document.getElementById("track-img-" + i);
      img.src = (i === 0 ? res.cam0_url : res.cam1_url) + "?t=" + ts;
      img.style.display = "block";
      document.getElementById("track-empty-" + i).style.display = "none";
    });
    var lvl = res.aim.safety;
    var box = document.getElementById("track-safety");
    box.textContent = lvl;
    box.style.color = lvl === "OK" ? "var(--ok)" : (lvl === "WARN" ? "var(--warn)" : "var(--err)");
    document.getElementById("track-clearance").textContent = "眼球净空 " + res.aim.eye_clearance_mm + " mm（目标 " + res.target + "）";
    document.getElementById("track-aim").textContent = "yaw " + res.aim.aim_yaw_deg + "° · pitch " + res.aim.aim_pitch_deg + "° · world [x,z,-y] = " + res.world_mm.join(", ") + " mm";
    document.getElementById("track-pose").textContent = "yaw " + res.yaw_deg + "° · pitch " + res.pitch_deg + "° · roll " + res.roll_deg + "° · " + res.regime;
    document.getElementById("track-latency").textContent = res.backend + " · " + res.latency_ms + " ms · 三角化 468 点: " + res.triangulated_mp468 + " · 锚点: " + res.triangulated_anchors;
    var extra = res.truth ? (" | 真值误差: 旋转 " + res.truth.rot_err_deg + "°, 目标 " + res.truth.target_err_mm + " mm（" + (res.view_label || "") + "）") : "";
    document.getElementById("track-msg").textContent = (res.source === "live" ? "实拍追踪完成" : "离线仿真完成") + extra;
  }

  function trackPayload(extra) {
    var p = {
      model_id: document.getElementById("track-model").value || "demo",
      target: document.getElementById("track-target").value,
      backend: document.getElementById("track-backend").value,
    };
    for (var k in extra) p[k] = extra[k];
    return p;
  }

  document.getElementById("btn-track-live").onclick = async function () {
    var box = document.getElementById("track-msg");
    box.textContent = "正在抓取双目画面并追踪...";
    try { showTrackResult(await apiPost("/api/track/frame", trackPayload({}))); }
    catch (err) { box.textContent = "追踪失败: " + err.message; }
  };

  document.getElementById("btn-track-sim").onclick = async function () {
    var box = document.getElementById("track-msg");
    box.textContent = "正在运行离线仿真...";
    try {
      var v = Number(document.getElementById("track-view").value);
      showTrackResult(await apiPost("/api/track/frame", trackPayload({ synthetic_view: v })));
    } catch (err) { box.textContent = "仿真失败: " + err.message; }
  };

  async function doDeploy(stageOnly) {
    var box = document.getElementById("track-msg");
    box.textContent = stageOnly ? "正在打包部署包..." : "正在通过 SSH 上传并校验部署包...";
    try {
      var res = await apiPost("/api/deploy", {
        model_id: document.getElementById("track-model").value || "demo",
        stage_only: stageOnly,
      });
      var msg = "部署包已生成：" + res.staged.stage_dir + "（" + res.staged.files.length + " 个文件）";
      if (res.deployed) msg += " ｜ 已部署到 " + res.deployed.ssh_host + ":" + res.deployed.remote_dir + "，板端 PING 成功";
      box.textContent = msg;
    } catch (err) { box.textContent = "部署失败: " + err.message; }
  }
  document.getElementById("btn-deploy-stage").onclick = function () { doDeploy(true); };
  document.getElementById("btn-deploy-ssh").onclick = function () { doDeploy(false); };

  document.getElementById("input-subject").onchange = function () { refreshStatus(); };
  document.getElementById("btn-refresh-models").onclick = function () { refreshStatus(); };
  document.getElementById("model-select").onchange = function (e) { setViewerModel(e.target.value); };

  refreshStatus();
})();
</script>
</body>
</html>
"""
