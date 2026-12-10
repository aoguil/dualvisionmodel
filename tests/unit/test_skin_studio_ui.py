"""Unit tests for Full-Resolution Skin Detail Capture & Microscope Inspection in Web Studio."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import types
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from dualvision.calibration import save_calibration
from dualvision.capture import CameraFrame, StereoFramePair
from dualvision.head_synthetic import make_scheme_a_calibration
import dualvision.web_studio as web_studio_mod
from dualvision.web_studio import StudioSession, create_studio_server


def _make_textured_frame(
    width: int,
    height: int,
    *,
    seed: int = 1,
    contrast: float = 28.0,
    base_luma: float = 135.0,
    blur_ksize: int = 0,
    clip_fraction: float = 0.0,
) -> np.ndarray:
    """Create a deterministic skin-like BGR image with controllable sharpness and clipping."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, contrast, size=(height, width))
    # Add fine pore-like high-frequency grid modulation
    yy, xx = np.mgrid[0:height, 0:width]
    pores = (contrast * 0.65) * np.sin(xx * 0.45) * np.sin(yy * 0.45)
    base = base_luma + noise + pores
    img = np.stack(
        [
            np.clip(base - 22.0, 0, 255),
            np.clip(base - 5.0, 0, 255),
            np.clip(base + 18.0, 0, 255),
        ],
        axis=2,
    ).astype(np.uint8)
    if blur_ksize >= 3:
        k = blur_ksize | 1
        img = cv2.GaussianBlur(img, (k, k), 0)
    if clip_fraction > 0.0:
        clip_rows = max(1, int(round(height * min(1.0, clip_fraction))))
        img[:clip_rows, :, :] = 255
    return img


def _make_pair(
    img0: np.ndarray,
    img1: np.ndarray,
    *,
    pair_id: int = 0,
    cam0_meta: dict | None = None,
    cam1_meta: dict | None = None,
) -> StereoFramePair:
    return StereoFramePair(
        pair_id=pair_id,
        cam0=CameraFrame("cam0_sc530ai", img0, float(pair_id) * 100.0, pair_id, dict(cam0_meta or {})),
        cam1=CameraFrame("cam1_gc2093", img1, float(pair_id) * 100.0 + 1.0, pair_id, dict(cam1_meta or {})),
        sync_delta_ms=1.0,
        source_mode="ssh_vicap_raw",
    )


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else (b"{}" if method == "POST" else None)
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_skin_ui_html_tokens_and_node_syntax(tmp_path: Path) -> None:
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(make_scheme_a_calibration(), calib_path)

    session = StudioSession(
        source_factory=lambda: None,
        transport_label="ssh:test_skin_ui",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )
    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")

        assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.I)

        for token in (
            "满分辨率皮肤细节测试 (2880×1616)",
            "抓拍满分辨率皮肤图",
            "3档曝光包围测试",
            "粗大毛孔",
            "细小毛孔",
            "干纹细纹",
            "色斑痘印",
            "/api/skin/capture",
            "/api/skin/latest",
            "/api/skin/image/",
            "skin_microscope_sheet.png",
            "cam0_full.png",
            "cam1_full.png",
            "skin-cam0-exp",
            "skin-cam0-gain",
            "skin-cam1-exp",
            "skin-cam1-gain",
            "skin-demosaic",
        ):
            assert token in html, f"Missing expected Skin Detail UI token: {token}"

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "studio_skin_spa.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()


def test_skin_capture_fallback_single_latest_and_image_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_studio_mod, "skin_detail", None)

    calib = make_scheme_a_calibration()
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(calib, calib_path)

    img0 = _make_textured_frame(640, 360, seed=11, contrast=32.0)
    img1 = _make_textured_frame(480, 270, seed=12, contrast=26.0)
    pair = _make_pair(img0, img1, cam0_meta={"raw10_mean": 210.0}, cam1_meta={"raw10_mean": 195.0})

    # Minimal FrameSource with NO exposure attributes (must not raise AttributeError)
    class _MinimalSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def capture_pair(self, max_sync_ms: float = 16.7):
            return pair

    session = StudioSession(
        source_factory=_MinimalSource,
        transport_label="ssh:test_skin_fallback",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )

    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Initial GET /api/skin/latest -> unavailable
        status, latest0 = _http_json(f"{url}api/skin/latest")
        assert status == 200
        assert latest0 == {"available": False, "capture_id": None, "report": None, "images": {}}

        with pytest.raises(urllib.error.HTTPError) as exc_missing:
            urllib.request.urlopen(f"{url}api/skin/image/cam0_full.png", timeout=5)
        assert exc_missing.value.code == 404

        # 2. Invalid demosaic -> HTTP 400
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            _http_json(f"{url}api/skin/capture", method="POST", payload={"demosaic": "invalid_algo"})
        assert exc_bad.value.code == 400

        # 3. Single full-res skin capture via fallback
        status, res = _http_json(
            f"{url}api/skin/capture",
            method="POST",
            payload={
                "cam0_exposure": 1200,
                "cam0_gain": 192,
                "cam1_exposure": 900,
                "cam1_gain": 96,
                "demosaic": "ea",
                "bracket": False,
                "resume_live": True,
            },
        )
        assert status == 200
        assert res["ok"] is True
        cap_id = res["capture_id"]
        assert cap_id
        rep = res["report"]
        assert rep["schema"] == "dualvision_skin_detail_v1"
        assert rep["demosaic_method"] == "ea"
        assert rep["distance_mm"] == pytest.approx(500.0)
        assert rep["cameras"]["cam0"]["resolution"] == [640, 360]
        assert rep["cameras"]["cam1"]["resolution"] == [480, 270]
        assert rep["cameras"]["cam0"]["um_per_px"] > 0
        assert rep["cameras"]["cam1"]["um_per_px"] > 0
        assert rep["cameras"]["cam0"]["px_per_mm"] > 0
        assert rep["cameras"]["cam0"]["focus_score"]["tenengrad"] > 0
        assert rep["cameras"]["cam0"]["skin_texture"]["snr_db"] > 0
        assert rep["cameras"]["cam0"]["exposure_stats"]["clip_pct"] >= 0.0
        assert rep["comparison"]["sharper_cam"] in ("cam0", "cam1")
        assert rep["comparison"]["finer_um_per_px_cam"] in ("cam0", "cam1")
        assert isinstance(rep["comparison"]["summary_cn"], str) and rep["comparison"]["summary_cn"]
        assert len(rep["comparison"]["resolvable_features"]) == 4

        # Files saved under captures/skin_tests/<capture_id>
        cap_dir = session.captures_dir / "skin_tests" / cap_id
        assert (cap_dir / "cam0_full.png").is_file()
        assert (cap_dir / "cam1_full.png").is_file()
        assert (cap_dir / "skin_microscope_sheet.png").is_file()
        assert (cap_dir / "skin_report.json").is_file()

        # 4. GET /api/skin/latest now returns the capture
        status, latest1 = _http_json(f"{url}api/skin/latest")
        assert status == 200
        assert latest1["available"] is True
        assert latest1["capture_id"] == cap_id
        assert latest1["images"]["cam0_full"] == "/api/skin/image/cam0_full.png"
        assert latest1["images"]["cam1_full"] == "/api/skin/image/cam1_full.png"
        assert latest1["images"]["comparison_sheet"] == "/api/skin/image/skin_microscope_sheet.png"

        # 5. Serve lossless PNGs from /api/skin/image/<filename>
        for name in ("cam0_full.png", "cam1_full.png", "skin_microscope_sheet.png"):
            with urllib.request.urlopen(f"{url}api/skin/image/{name}", timeout=5) as r:
                assert r.status == 200
                assert r.headers.get("Content-Type") == "image/png"
                png_data = r.read()
                assert png_data[:8] == b"\x89PNG\r\n\x1a\n"

        # 6. Path traversal & non-PNG rejection -> 404
        for bad_path in (
            "..%2Fstereo.json",
            "..%2F..%2Fstereo.json",
            "skin_report.json",
            "nonexistent.png",
            "nested%2Fcam0_full.png",
            "..%5Ccam0_full.png",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc_sec:
                urllib.request.urlopen(f"{url}api/skin/image/{bad_path}", timeout=5)
            assert exc_sec.value.code == 404, f"Expected 404 for {bad_path}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()


def test_skin_bracket_capture_exposure_clamping_and_fallback_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_studio_mod, "skin_detail", None)

    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(make_scheme_a_calibration(), calib_path)

    # 3 bracket frames:
    # Step 0 (0.6x): soft/blurred, low clip
    # Step 1 (1.0x): sharp texture, low clip -> SHOULD WIN!
    # Step 2 (1.8x): heavily clipped (> 45% highlight clip) -> rejected by clip_pct < 5%
    bracket_frames = [
        _make_pair(
            _make_textured_frame(320, 180, seed=1, contrast=10.0, base_luma=75.0, blur_ksize=9),
            _make_textured_frame(320, 180, seed=2, contrast=10.0, base_luma=75.0, blur_ksize=9),
            pair_id=0,
        ),
        _make_pair(
            _make_textured_frame(320, 180, seed=3, contrast=36.0, base_luma=135.0, blur_ksize=0),
            _make_textured_frame(320, 180, seed=4, contrast=34.0, base_luma=135.0, blur_ksize=0),
            pair_id=1,
        ),
        _make_pair(
            _make_textured_frame(320, 180, seed=5, contrast=55.0, base_luma=210.0, clip_fraction=0.45),
            _make_textured_frame(320, 180, seed=6, contrast=55.0, base_luma=210.0, clip_fraction=0.45),
            pair_id=2,
        ),
    ]
    recorded_settings: list[tuple[int, int, int, int, str]] = []

    class _ConfigurableSource:
        def __init__(self) -> None:
            self.cam0_exposure = 1000
            self.cam0_gain = 192
            self.cam1_exposure = 800
            self.cam1_gain = 96
            self.demosaic_method = "ea"
            self._idx = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def capture_pair(self, max_sync_ms: float = 16.7):
            recorded_settings.append(
                (self.cam0_exposure, self.cam0_gain, self.cam1_exposure, self.cam1_gain, self.demosaic_method)
            )
            p = bracket_frames[self._idx]
            self._idx += 1
            return p

    session = StudioSession(
        source_factory=_ConfigurableSource,
        transport_label="ssh:test_bracket",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )

    # Pass cam0_exposure=2500 so 1.8x (=4500) tests upper clamp to 3300!
    res = session.capture_skin_detail(
        cam0_exposure=2500,
        cam0_gain=200,
        cam1_exposure=1500,
        cam1_gain=120,
        demosaic="bilinear",
        bracket=True,
    )
    assert res["ok"] is True
    assert len(recorded_settings) == 3
    assert recorded_settings[0] == (1500, 200, 900, 120, "bilinear")
    assert recorded_settings[1] == (2500, 200, 1500, 120, "bilinear")
    assert recorded_settings[2] == (3300, 200, 2200, 120, "bilinear")

    bs = res["bracket_summary"]
    assert bs["multipliers"] == [0.6, 1.0, 1.8]
    assert bs["best_index"] == 1
    assert bs["best_multiplier"] == pytest.approx(1.0)
    assert len(bs["steps"]) == 3
    assert bs["steps"][1]["selected"] is True
    assert bs["steps"][2]["clip_pct"] >= 5.0
    assert res["images"]["comparison_sheet"] == "/api/skin/image/skin_microscope_sheet.png"
    assert session.get_skin_image_bytes("skin_microscope_sheet.png") is not None

    # Also verify apply_sensor_exposure hook is preferred when present
    hook_calls: list[dict] = []

    class _HookedSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def apply_sensor_exposure(self, *, cam0_exposure=None, cam0_gain=None, cam1_exposure=None, cam1_gain=None):
            hook_calls.append(
                {
                    "cam0_exposure": cam0_exposure,
                    "cam0_gain": cam0_gain,
                    "cam1_exposure": cam1_exposure,
                    "cam1_gain": cam1_gain,
                }
            )

        def capture_pair(self, max_sync_ms: float = 16.7):
            return bracket_frames[1]

    session.source_factory = _HookedSource
    session.capture_skin_detail(cam0_exposure=1100, cam0_gain=160, cam1_exposure=850, cam1_gain=96, bracket=False)
    assert hook_calls == [{"cam0_exposure": 1100, "cam0_gain": 160, "cam1_exposure": 850, "cam1_gain": 96}]


def test_skin_capture_with_worker1_skin_detail_contract_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact integration contract when Worker 1's skin_detail.py is present."""
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(make_scheme_a_calibration(), calib_path)

    analyze_calls: list[dict] = []
    compare_calls: list[list[dict]] = []

    def _stub_analyze_skin_pair(
        cam0_bgr,
        cam1_bgr,
        *,
        calib=None,
        cam0_meta=None,
        cam1_meta=None,
        output_dir=None,
        label="skin",
        demosaic_method="ea",
    ):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "cam0_full.png"), cam0_bgr)
        cv2.imwrite(str(out / "cam1_full.png"), cam1_bgr)
        cv2.imwrite(str(out / "skin_microscope_sheet.png"), cam0_bgr)
        cv2.imwrite(str(out / "cam0_cheek.png"), cam0_bgr[:64, :64])
        analyze_calls.append(
            {
                "cam0_shape": cam0_bgr.shape,
                "cam1_shape": cam1_bgr.shape,
                "has_calib": calib is not None,
                "cam0_meta": cam0_meta,
                "cam1_meta": cam1_meta,
                "output_dir": str(out),
                "label": label,
                "demosaic_method": demosaic_method,
            }
        )
        return {
            "schema": "dualvision_skin_detail_v1",
            "label": label,
            "captured_utc": "2026-12-10T09:00:00+00:00",
            "demosaic_method": demosaic_method,
            "distance_mm": 485.0,
            "cameras": {
                "cam0": {
                    "resolution": [cam0_bgr.shape[1], cam0_bgr.shape[0]],
                    "face_detected": True,
                    "um_per_px": 170.0,
                    "px_per_mm": 5.88,
                    "focus_score": {"tenengrad": 420.0, "laplacian_var": 210.0, "verdict": "锐利"},
                    "skin_texture": {"pore_contrast": 14.5, "highlight_clip_pct": 0.2, "snr_db": 31.4},
                    "exposure_stats": {"luma_mean": 132.0, "luma_p50": 130.0, "luma_p99": 220.0, "clip_pct": 0.3},
                    "rois": {"cheek": {"bbox": [0, 0, 64, 64]}},
                },
                "cam1": {
                    "resolution": [cam1_bgr.shape[1], cam1_bgr.shape[0]],
                    "face_detected": True,
                    "um_per_px": 115.0,
                    "px_per_mm": 8.70,
                    "focus_score": {"tenengrad": 510.0, "laplacian_var": 265.0, "verdict": "锐利"},
                    "skin_texture": {"pore_contrast": 17.2, "highlight_clip_pct": 0.1, "snr_db": 33.1},
                    "exposure_stats": {"luma_mean": 128.0, "luma_p50": 126.0, "luma_p99": 214.0, "clip_pct": 0.2},
                    "rois": {"cheek": {"bbox": [0, 0, 64, 64]}},
                },
            },
            "comparison": {
                "finer_um_per_px_cam": "cam1",
                "sharper_cam": "cam1",
                "summary_cn": "Worker1 skin_detail 集成报告",
                "resolvable_features": [
                    {"name": "粗大毛孔", "resolvable": True, "cam0": True, "cam1": True},
                    {"name": "细小毛孔", "resolvable": False, "cam0": False, "cam1": False},
                    {"name": "干纹细纹", "resolvable": True, "cam0": False, "cam1": True},
                    {"name": "色斑痘印", "resolvable": True, "cam0": True, "cam1": True},
                ],
            },
            "artifacts": {
                "cam0_full": str(out / "cam0_full.png"),
                "cam1_full": str(out / "cam1_full.png"),
                "comparison_sheet": str(out / "skin_microscope_sheet.png"),
                "roi_crops": {"cam0_cheek": str(out / "cam0_cheek.png")},
            },
        }

    def _stub_compare_bracket_reports(reports: list[dict]):
        compare_calls.append(reports)
        return {"best_index": 2, "reason": "stub_picked_2"}

    fake_mod = types.SimpleNamespace(
        analyze_skin_pair=_stub_analyze_skin_pair,
        compare_bracket_reports=_stub_compare_bracket_reports,
    )
    monkeypatch.setattr(web_studio_mod, "skin_detail", fake_mod)

    pair = _make_pair(
        _make_textured_frame(320, 180, seed=21),
        _make_textured_frame(240, 135, seed=22),
        cam0_meta={"raw10_mean": 230.0},
        cam1_meta={"raw10_mean": 215.0},
    )

    class _FakeSrc:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def capture_pair(self, max_sync_ms: float = 16.7):
            return pair

    session = StudioSession(
        source_factory=_FakeSrc,
        transport_label="ssh:test_w1",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )

    # Single capture delegates to skin_detail.analyze_skin_pair
    r1 = session.capture_skin_detail(demosaic="ea", bracket=False)
    assert len(analyze_calls) == 1
    assert analyze_calls[0]["has_calib"] is True
    assert analyze_calls[0]["cam0_meta"] == {"raw10_mean": 230.0}
    assert analyze_calls[0]["cam1_meta"] == {"raw10_mean": 215.0}
    assert analyze_calls[0]["demosaic_method"] == "ea"
    assert r1["report"]["comparison"]["summary_cn"] == "Worker1 skin_detail 集成报告"
    assert r1["images"]["roi_crops"]["cam0_cheek"] == "/api/skin/image/cam0_cheek.png"

    # Bracket capture calls analyze_skin_pair 3x and delegates winner selection to compare_bracket_reports
    r2 = session.capture_skin_detail(demosaic="ea", bracket=True)
    assert len(analyze_calls) == 4
    assert len(compare_calls) == 1
    assert len(compare_calls[0]) == 3
    assert r2["bracket_summary"]["best_index"] == 2
    assert r2["bracket_summary"]["analyzer_comparison"]["reason"] == "stub_picked_2"
    assert session.get_skin_image_bytes("cam0_cheek.png") is not None


def test_skin_capture_live_stream_stop_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(web_studio_mod, "skin_detail", None)

    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(make_scheme_a_calibration(), calib_path)

    pair = _make_pair(
        _make_textured_frame(320, 180, seed=31),
        _make_textured_frame(240, 135, seed=32),
    )

    class _LoopSource:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def capture_pair(self, max_sync_ms: float = 16.7):
            time.sleep(0.01)
            return pair

    # Stub tracker so live thread stays fast and fully offline
    class _DummyTracker:
        def reset(self, smoothing="balanced"):
            return None

        def track(self, *args, **kwargs):
            return web_studio_mod.unavailable_state()

        def close(self):
            return None

    session = StudioSession(
        source_factory=_LoopSource,
        transport_label="ssh:test_live_resume",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )
    monkeypatch.setattr(session, "_get_or_reload_nir25_tracker", lambda: _DummyTracker())

    try:
        session.start_live_stream(max_duration_s=30.0)
        # Wait until live stream publishes at least 1 frame
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if session.get_live_status().get("seq", 0) > 0:
                break
            time.sleep(0.02)
        assert session.get_live_status()["running"] is True

        # 1. Capture with resume_live=True stops live cleanly and restarts it
        res1 = session.capture_skin_detail(resume_live=True)
        assert res1["ok"] is True
        assert res1["resumed_live"] is True
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if session.get_live_status().get("running"):
                break
            time.sleep(0.02)
        assert session.get_live_status()["running"] is True

        # 2. Capture with resume_live=False stops live cleanly and does NOT restart it
        res2 = session.capture_skin_detail(resume_live=False)
        assert res2["ok"] is True
        assert res2["resumed_live"] is False
        assert session.get_live_status()["running"] is False
    finally:
        session.close()


def test_skin_startup_autodiscovery(tmp_path: Path) -> None:
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(make_scheme_a_calibration(), calib_path)

    skin_root = tmp_path / "captures" / "skin_tests"
    old_dir = skin_root / "20260101_000001"
    new_dir = skin_root / "20260102_000002"
    old_dir.mkdir(parents=True, exist_ok=True)
    new_dir.mkdir(parents=True, exist_ok=True)

    img_old = np.full((64, 64, 3), 60, dtype=np.uint8)
    img_new = np.full((64, 64, 3), 180, dtype=np.uint8)
    for d, lbl, im in ((old_dir, "old_cap", img_old), (new_dir, "new_cap", img_new)):
        cv2.imwrite(str(d / "cam0_full.png"), im)
        cv2.imwrite(str(d / "cam1_full.png"), im)
        cv2.imwrite(str(d / "skin_microscope_sheet.png"), im)
        (d / "skin_report.json").write_text(
            json.dumps(
                {
                    "schema": "dualvision_skin_detail_v1",
                    "label": lbl,
                    "captured_utc": "2026-12-10T09:00:00+00:00",
                    "demosaic_method": "ea",
                    "distance_mm": 500.0,
                    "cameras": {"cam0": {}, "cam1": {}},
                    "comparison": {"summary_cn": f"auto {lbl}", "resolvable_features": []},
                    "artifacts": {
                        "cam0_full": "cam0_full.png",
                        "cam1_full": "cam1_full.png",
                        "comparison_sheet": "skin_microscope_sheet.png",
                        "roi_crops": {},
                    },
                }
            ),
            encoding="utf-8",
        )

    session = StudioSession(
        source_factory=lambda: None,
        transport_label="ssh:test_autodiscover",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=tmp_path / "demo_missing",
    )
    try:
        latest = session.get_skin_latest()
        assert latest["available"] is True
        assert latest["capture_id"] == "20260102_000002"
        assert latest["report"]["label"] == "new_cap"
        png = session.get_skin_image_bytes("cam0_full.png")
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and int(decoded[0, 0, 0]) == 180
    finally:
        session.close()
