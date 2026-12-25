"""Unit tests for photo texture baking and offline Live RV1126B Web Studio."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from dualvision.calibration import save_calibration
from dualvision.capture import CameraFrame, StereoFramePair
from dualvision.exporter import export_head_model
from dualvision.gimbal_control import decode_gb01
from dualvision.head_model import fit_head_model
from dualvision.head_multiview import (
    export_multiview_head_bundle,
    fit_multiview_head_neck,
)
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.landmarks import DualViewLandmarkDetector, ViewLandmarks2D
from dualvision.personal_skull import DEFAULT_SKULL_TEMPLATE, StereoSkullObservation
from dualvision.synthetic import SyntheticFrameSource
from dualvision.triangulation import triangulate_landmarks
from dualvision.web_studio import StudioSession, create_studio_server
from dualvision.web_viewer import (
    VIEWER_HTML_NAME,
    bake_multiview_vertex_colors,
    bake_single_view_vertex_colors,
    load_viewer_scene,
)


def _render_textured_stereo_pair(
    v_cam0_mm: np.ndarray,
    calib,
    *,
    pair_id: int = 0,
    source_mode: str = "fixture",
) -> StereoFramePair:
    """Create textured non-synthetic BGR images so vertex color baking samples distinctive RGB."""
    w0, h0 = calib.cam0.resolution
    w1, h1 = calib.cam1.resolution

    y0 = np.linspace(40, 230, h0, dtype=np.uint8)[:, None]
    x0 = np.linspace(30, 220, w0, dtype=np.uint8)[None, :]
    img0 = np.stack(
        [
            np.broadcast_to(x0, (h0, w0)),
            np.broadcast_to(y0, (h0, w0)),
            np.full((h0, w0), 210, dtype=np.uint8),
        ],
        axis=2,
    ).copy()

    y1 = np.linspace(50, 220, h1, dtype=np.uint8)[:, None]
    x1 = np.linspace(40, 210, w1, dtype=np.uint8)[None, :]
    img1 = np.stack(
        [
            np.broadcast_to(x1, (h1, w1)),
            np.broadcast_to(y1, (h1, w1)),
            np.full((h1, w1), 195, dtype=np.uint8),
        ],
        axis=2,
    ).copy()

    # Stamp a distinct warm skin tone where the nose/center projects in cam0
    uv0, _ = cv2.projectPoints(
        v_cam0_mm[:100].astype(np.float64),
        np.zeros(3),
        np.zeros(3),
        calib.cam0.K,
        calib.cam0.dist_coeffs,
    )
    for pt in uv0.reshape(-1, 2):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        if 0 <= cx < w0 and 0 <= cy < h0:
            cv2.circle(img0, (cx, cy), 18, (135, 168, 224), -1)

    return StereoFramePair(
        pair_id=pair_id,
        cam0=CameraFrame(calib.cam0.name, img0, float(pair_id) * 100.0, pair_id, {}),
        cam1=CameraFrame(calib.cam1.name, img1, float(pair_id) * 100.0 + 1.0, pair_id, {}),
        sync_delta_ms=1.0,
        source_mode=source_mode,
    )


def _extract_scene_json(html_text: str) -> dict:
    m = re.search(
        r'<script id="dv-scene-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.S,
    )
    assert m is not None
    return json.loads(m.group(1).replace("<\\/", "/").replace("<\\!--", "<!--"))


def test_bake_vertex_colors_multiview_and_single_shot(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=31)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="photo_head", calibration=ds.calibration)

    R0, t0 = fit.view_poses[0]
    ev0 = ds.calibration
    pair0 = _render_textured_stereo_pair(
        (fit.profile.v_personalized_mm @ R0.T + t0),
        ev0,
        pair_id=0,
        source_mode="ssh_vicap_raw",
    )
    pairs = [pair0 for _ in fit.view_poses]

    colors = bake_multiview_vertex_colors(
        fit.profile, fit.view_poses, fit.view_neck_rotvecs, pairs, ds.calibration
    )
    assert colors is not None
    assert colors.shape == (11248, 3)
    assert colors.dtype == np.uint8
    assert float(np.std(colors)) > 5.0

    # Synthetic source mode intentionally skips baking
    syn_pair = _render_textured_stereo_pair(
        (fit.profile.v_personalized_mm @ R0.T + t0),
        ev0,
        pair_id=0,
        source_mode="synthetic",
    )
    assert (
        bake_multiview_vertex_colors(
            fit.profile, fit.view_poses, fit.view_neck_rotvecs, [syn_pair] * len(fit.view_poses), ds.calibration
        )
        is None
    )

    out_dir = tmp_path / "photo_head_bundle"
    report_path = export_multiview_head_bundle(
        fit,
        out_dir,
        subject_id="photo_head",
        source_mode="ssh_vicap_raw",
        calibration=ds.calibration,
        observations=ds.anchor_views_2d,
        pairs=pairs,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["has_photo_texture"] is True
    assert (out_dir / "head_neck_vertex_colors.npy").is_file()

    viewer_html = (out_dir / VIEWER_HTML_NAME).read_text(encoding="utf-8")
    scene = _extract_scene_json(viewer_html)
    assert scene["vertex_colors_b64"] is not None
    decoded = base64.b64decode(scene["vertex_colors_b64"])
    assert len(decoded) == 11248 * 3

    node = shutil.which("node")
    if node is not None:
        scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", viewer_html, flags=re.S)
        js_path = tmp_path / "viewer_photo.js"
        js_path.write_text(scripts[0], encoding="utf-8")
        subprocess.run([node, "--check", str(js_path)], check=True)

    # Single-shot baking check
    src = SyntheticFrameSource(eye_span_mm=92.0, seed=5)
    syn_pair_single = src.capture_pair()
    views = src.observations(syn_pair_single)
    tri = triangulate_landmarks(*views, src.calibration)
    model = fit_head_model(tri)
    real_like_single = _render_textured_stereo_pair(
        model.vertices_cam_mm, src.calibration, source_mode="ssh_vicap_raw"
    )
    single_colors = bake_single_view_vertex_colors(
        model.mesh.vertices,
        model.mesh.faces,
        model.pose.R,
        model.pose.t_mm,
        real_like_single,
        src.calibration,
    )
    assert single_colors is not None
    assert single_colors.shape == (len(model.mesh.vertices), 3)

    single_dir = tmp_path / "single_photo"
    export_head_model(
        model,
        single_dir,
        subject_id="single_photo",
        source_mode="ssh_vicap_raw",
        calibration=src.calibration,
        observations=views,
        pair=real_like_single,
    )
    assert (single_dir / "head_vertex_colors.npy").is_file()
    single_scene = load_viewer_scene(single_dir)
    assert single_scene["vertex_colors_b64"] is not None


def _draw_charuco_pair(board_cfg: dict, calib) -> StereoFramePair:
    aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board_cfg["dictionary"]))
    board = cv2.aruco.CharucoBoard(
        (int(board_cfg["cols"]), int(board_cfg["rows"])),
        float(board_cfg["square_mm"]),
        float(board_cfg["marker_mm"]),
        aruco_dict,
    )
    board_img = board.generateImage((900, 640), marginSize=40, borderBits=1)
    board_bgr = cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR)

    def _place(resolution: tuple[int, int], dx: int) -> np.ndarray:
        w, h = resolution
        canvas = np.full((h, w, 3), 240, dtype=np.uint8)
        scale = min((w * 0.6) / 900.0, (h * 0.7) / 640.0)
        bw, bh = int(round(900 * scale)), int(round(640 * scale))
        resized = cv2.resize(board_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        x0 = max(0, min(w - bw, (w - bw) // 2 + dx))
        y0 = max(0, min(h - bh, (h - bh) // 2))
        canvas[y0 : y0 + bh, x0 : x0 + bw] = resized
        return canvas

    return StereoFramePair(
        pair_id=0,
        cam0=CameraFrame(calib.cam0.name, _place(calib.cam0.resolution, 20), 100.0, 1, {}),
        cam1=CameraFrame(calib.cam1.name, _place(calib.cam1.resolution, -20), 101.0, 1, {}),
        sync_delta_ms=1.0,
        source_mode="ssh_vicap_raw",
    )


def test_web_studio_http_flow_and_node_syntax(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = generate_synthetic_multiview_dataset(seed=41)
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(ds.calibration, calib_path)

    board_cfg_path = Path("artifacts/acceptance/calibration_target/board.json")
    if not board_cfg_path.is_file():
        board_cfg_path = tmp_path / "board.json"
        board_cfg_path.write_text(
            json.dumps(
                {
                    "type": "charuco",
                    "cols": 7,
                    "rows": 5,
                    "square_mm": 35.0,
                    "marker_mm": 26.0,
                    "dictionary": "DICT_5X5_100",
                }
            ),
            encoding="utf-8",
        )
    board_cfg = json.loads(board_cfg_path.read_text(encoding="utf-8"))
    charuco_pair = _draw_charuco_pair(board_cfg, ds.calibration)

    # Second pair: textured human portrait pair using view 0 poses
    R0, t0 = ds.view_truths[0].R, ds.view_truths[0].t_mm
    v_world0 = ds.true_v_head_mm @ R0.T + t0
    face_pair = _render_textured_stereo_pair(v_world0, ds.calibration, pair_id=0, source_mode="ssh_vicap_raw")
    pairs_queue = [charuco_pair, charuco_pair, face_pair]

    class _FakeSource:
        serial = "ssh:test_board"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def capture_pair(self, max_sync_ms: float = 16.7):
            return pairs_queue.pop(0) if len(pairs_queue) > 1 else pairs_queue[0]

    class _FakeDetector:
        def detect_pair(self, pair: StereoFramePair):
            return ds.anchor_views_2d

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "dualvision.web_studio.extract_multiview_observations",
        lambda pairs, calib, **kwargs: [ds.observations[0]],
    )

    session = StudioSession(
        source_factory=_FakeSource,
        transport_label="ssh:test_board",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        board_config_path=board_cfg_path,
        demo_dir=Path("artifacts/acceptance/head_neck_demo"),
    )
    session._detector = _FakeDetector()  # type: ignore[assignment]

    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Root page & Node.js syntax check on Studio SPA
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
            studio_html = r.read().decode("utf-8")
            assert "DualVision 实拍双目 3D 扫描工作台" in studio_html
            assert 'id="page-track"' in studio_html
            assert not re.search(r'<script[^>]+src=["\']https?://', studio_html, flags=re.I)

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", studio_html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "studio_spa.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 2. ChArUco preview & calibration pair capture
        req_prev = urllib.request.Request(f"{url}api/preview", data=b"{}", method="POST")
        with urllib.request.urlopen(req_prev, timeout=5) as r:
            prev = json.loads(r.read().decode("utf-8"))
            assert prev["shared_corners"] >= 6
            assert prev["cam0_face_ok"] is True

        with urllib.request.urlopen(f"{url}api/image/preview_cam0", timeout=5) as r:
            assert r.status == 200
            assert r.read()[:2] == b"\xff\xd8"

        req_cal = urllib.request.Request(
            f"{url}api/calib/capture",
            data=json.dumps({"min_shared_corners": 6}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_cal, timeout=5) as r:
            cal_res = json.loads(r.read().decode("utf-8"))
            assert cal_res["accepted"] is True
            assert cal_res["board_pairs_count"] == 1

        # 3. Capture human scan slot 0 -> reconstruct -> fetch live /viewer/test_me
        req_scan = urllib.request.Request(
            f"{url}api/scan/capture",
            data=json.dumps({"subject_id": "test_me", "slot": 0}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_scan, timeout=5) as r:
            scan_res = json.loads(r.read().decode("utf-8"))
            assert scan_res["subject_id"] == "test_me"
            assert scan_res["slot"] == 0

        req_rec = urllib.request.Request(
            f"{url}api/scan/reconstruct",
            data=json.dumps({"subject_id": "test_me", "mode": "head_neck"}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_rec, timeout=5) as r:
            rec_res = json.loads(r.read().decode("utf-8"))
            assert rec_res["started"] is True

        job = {}
        for _ in range(80):
            with urllib.request.urlopen(f"{url}api/job", timeout=5) as r:
                job = json.loads(r.read().decode("utf-8"))
            if job.get("status") in ("done", "error"):
                break
            time.sleep(0.05)

        assert job.get("status") == "done", job
        assert job.get("viewer_url") == "/viewer/test_me"

        with urllib.request.urlopen(f"{url}viewer/test_me", timeout=5) as r:
            assert r.status == 200
            viewer_html = r.read().decode("utf-8")
            scene = _extract_scene_json(viewer_html)
            assert scene["meta"]["subject_id"] == "test_me"
            assert scene["num_vertices"] == 11248
            assert scene["vertex_colors_b64"] is not None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()


def test_web_studio_prd_v1_html_and_api_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = generate_synthetic_multiview_dataset(seed=52)
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(ds.calibration, calib_path)

    board_cfg_path = tmp_path / "board.json"
    board_cfg_path.write_text(
        json.dumps(
            {
                "type": "charuco",
                "cols": 7,
                "rows": 5,
                "square_mm": 35.0,
                "marker_mm": 26.0,
                "dictionary": "DICT_5X5_100",
            }
        ),
        encoding="utf-8",
    )

    captured_board_cfgs: list[dict] = []

    def _fake_calibrate(pairs, board_config=None, *, max_sync_delta_ms=17.0):
        captured_board_cfgs.append(dict(board_config or {}))
        return ds.calibration

    class _FakeFixtureSource:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __len__(self):
            return 0

    monkeypatch.setattr("dualvision.web_studio.calibrate_stereo_from_pairs", _fake_calibrate)
    monkeypatch.setattr("dualvision.web_studio.FixtureFrameSource", _FakeFixtureSource)

    session = StudioSession(
        source_factory=lambda: None,
        transport_label="ssh:test_lane3",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        board_config_path=board_cfg_path,
        demo_dir=tmp_path / "demo_missing",
    )

    # Seed clean synthetic 3D skull observations for /api/profile/enroll (backward-compat 3D-only dict path)
    anatomical_skull = DEFAULT_SKULL_TEMPLATE * [1.0, -1.0, -1.0] + [0.0, 0.0, 520.0]
    fake_pts = [
        {"xyz_cam0_mm": anatomical_skull[i].tolist(), "source": "TRIANGULATED"}
        if i < 19
        else {"xyz_cam0_mm": [0.0, 120.0, 520.0], "source": "TRIANGULATED"}
        for i in range(25)
    ]
    fake_obs = [
        {
            "seq": idx + 1,
            "tracking_state": "LOCKED",
            "points_mm": fake_pts,
            "safety": {"skull_common_count": 12},
        }
        for idx in range(4)
    ]
    monkeypatch.setattr(session, "_collect_enrollment_observations", lambda target_frames=8: fake_obs)

    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Verify HTML/JS contracts (PRD v1.0 occlusion strings, board presets, Wave 3 profile card, node --check)
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")

        assert "DualVision 实拍双目 3D 扫描工作台" in html
        assert 'id="page-track"' in html
        assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.I)

        # PRD v1.0 occlusion & honest safety strings
        for token in (
            "检测到遮挡",
            "render_mode",
            "GHOST_HOLD",
            "filter_reset_epoch",
            "DETECTOR_SOURCE_SWITCH",
            "TRACKING_JUMP_REJECTED",
            "镜头被遮挡 · 已清空",
            "未验证",
            "遥测中断 · 状态未知",
        ):
            assert token in html, f"Missing PRD v1.0 token: {token}"
        assert "请回正头部（共视点不足）" not in html

        # Step 2 board size presets & Step 3 personal profile card
        assert "calib-board-preset" in html
        assert "11.87" in html
        assert "标定板实际格宽" in html
        assert "一键记住我的脸" in html
        assert "/api/profile/enroll" in html
        assert "/api/profile/clear" in html

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "studio_prd_v1.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 2. GET /api/live/status exposes calib_sig & calibration
        with urllib.request.urlopen(f"{url}api/live/status", timeout=5) as r:
            live_st = json.loads(r.read().decode("utf-8"))
        assert "calib_sig" in live_st and isinstance(live_st["calib_sig"], str)
        assert live_st["calibrated"] is True
        assert live_st["calibration"]["baseline_mm"] == round(float(ds.calibration.baseline_mm), 2)

        # 3. POST /api/calib/run accepts custom square_mm & marker_mm
        req_cal_run = urllib.request.Request(
            f"{url}api/calib/run",
            data=json.dumps({"square_mm": 11.87, "marker_mm": 8.82}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_cal_run, timeout=5) as r:
            run_res = json.loads(r.read().decode("utf-8"))
        assert run_res["square_mm"] == pytest.approx(11.87, abs=1e-3)
        assert run_res["marker_mm"] == pytest.approx(8.82, abs=1e-3)
        assert captured_board_cfgs[-1]["square_mm"] == pytest.approx(11.87, abs=1e-3)
        assert captured_board_cfgs[-1]["marker_mm"] == pytest.approx(8.82, abs=1e-3)

        # 4. Personal 3D face profile lifecycle: status -> enroll -> status -> clear -> status
        with urllib.request.urlopen(f"{url}api/profile/status", timeout=5) as r:
            p0 = json.loads(r.read().decode("utf-8"))
        assert p0["enrolled"] is False
        assert p0["subject_id"] is None

        sig_before = session._calib_signature()
        req_enroll = urllib.request.Request(
            f"{url}api/profile/enroll",
            data=json.dumps({"subject_id": "alice_01", "frames": 4}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_enroll, timeout=5) as r:
            enrolled = json.loads(r.read().decode("utf-8"))
        assert enrolled["ok"] is True
        assert enrolled["enrolled"] is True
        assert enrolled["subject_id"] == "alice_01"
        assert enrolled["frames_used"] == 4
        assert enrolled["template_active"] is True
        assert (session.profiles_dir / "alice_01" / "skull_template.json").is_file()
        assert session._calib_signature() != sig_before

        with urllib.request.urlopen(f"{url}api/profile/status", timeout=5) as r:
            p1 = json.loads(r.read().decode("utf-8"))
        assert p1["enrolled"] is True
        assert p1["subject_id"] == "alice_01"
        assert p1["method"] == "legacy_3d_median"
        assert p1["needs_reenroll"] is True
        assert p1["reenroll_reason"] == "legacy_3d_profile"
        assert not (session.profiles_dir / "active_profile.json").exists()

        # 5. Stereo 2D-BA enrollment path clears legacy nudge and sets method="stereo_2d_ba"
        zero3 = np.zeros(3, dtype=np.float64)
        ba_obs = []
        for k, yaw in enumerate((-8.0, -2.0, 4.0, 10.0)):
            R_pose = cv2.Rodrigues(np.deg2rad([0.0, yaw, 0.0]))[0] @ np.diag([1.0, -1.0, -1.0])
            t_pose = np.array([0.0, -10.0, 560.0])
            c0 = DEFAULT_SKULL_TEMPLATE @ R_pose.T + t_pose
            c1 = c0 @ ds.calibration.R.T + ds.calibration.T_mm.reshape(3)
            p0_uv, _ = cv2.projectPoints(c0, zero3, zero3, ds.calibration.cam0.K, ds.calibration.cam0.dist_coeffs)
            p1_uv, _ = cv2.projectPoints(c1, zero3, zero3, ds.calibration.cam1.K, ds.calibration.cam1.dist_coeffs)
            valid15 = np.arange(19) < 15
            ba_obs.append(
                StereoSkullObservation(
                    seq=100 + k,
                    timestamp=20.0 + k * 0.15,
                    obs0_px=p0_uv.reshape(19, 2),
                    obs1_px=p1_uv.reshape(19, 2),
                    valid_mask=valid15,
                    conf0=np.where(valid15, 0.95, 0.0),
                    conf1=np.where(valid15, 0.95, 0.0),
                    xyz_3d=c0,
                    triangulated_mask=valid15.copy(),
                    yaw_deg=yaw,
                )
            )
        monkeypatch.setattr(session, "_collect_enrollment_observations", lambda target_frames=12: ba_obs)
        req_ba = urllib.request.Request(
            f"{url}api/profile/enroll",
            data=json.dumps({"subject_id": "alice_2d", "frames": 4}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_ba, timeout=5) as r:
            ba_res = json.loads(r.read().decode("utf-8"))
        assert ba_res["ok"] is True
        assert ba_res["method"] == "stereo_2d_ba"
        assert ba_res["fit_rmse_px"] < 2.0
        assert ba_res["needs_reenroll"] is False
        assert ba_res["reenroll_reason"] is None

        # Stale calib_sig triggers calibration_changed nudge
        tpl_path = session.profiles_dir / "alice_2d" / "skull_template.json"
        tpl_data = json.loads(tpl_path.read_text(encoding="utf-8"))
        tpl_data["calib_sig"] = "1700000.0:1700000.0"
        tpl_path.write_text(json.dumps(tpl_data), encoding="utf-8")
        with urllib.request.urlopen(f"{url}api/profile/status", timeout=5) as r:
            p_stale = json.loads(r.read().decode("utf-8"))
        assert p_stale["needs_reenroll"] is True
        assert p_stale["reenroll_reason"] == "calibration_changed"

        req_clear = urllib.request.Request(f"{url}api/profile/clear", data=b"{}", method="POST")
        with urllib.request.urlopen(req_clear, timeout=5) as r:
            cleared = json.loads(r.read().decode("utf-8"))
        assert cleared["ok"] is True
        assert cleared["enrolled"] is False
        assert cleared["subject_id"] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()


def test_web_studio_fast_follow_and_virtual_gimbal_telemetry(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=63)
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(ds.calibration, calib_path)

    class _DummyTracker:
        def __init__(self) -> None:
            self.pose_decimation = 1
            self.closed = False

        def close(self) -> None:
            self.closed = True

    session = StudioSession(
        source_factory=lambda: None,
        transport_label="ssh:test_gimbal",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        board_config_path=tmp_path / "board.json",
        demo_dir=tmp_path / "demo_missing",
    )
    dummy_tracker = _DummyTracker()
    session._nir25_tracker = dummy_tracker  # type: ignore[assignment]

    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. HTML contains 极速追随 and details-gimbal, preserves contracts, and passes node --check
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")

        assert "DualVision 实拍双目 3D 扫描工作台" in html
        assert 'id="page-track"' in html
        assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.I)
        assert "极速追随" in html
        assert 'id="details-gimbal"' in html
        assert "云台联调仿真（Pan/Tilt &amp; 安全余量）" in html

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "studio_gimbal.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 2. POST /api/live/nir25/config accepts fast_follow and sets pose_decimation = 4
        req_ff = urllib.request.Request(
            f"{url}api/live/nir25/config",
            data=json.dumps({"smoothing": "fast_follow"}).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req_ff, timeout=5) as r:
            cfg_ff = json.loads(r.read().decode("utf-8"))
        assert cfg_ff["config"]["smoothing"] == "fast_follow"
        assert cfg_ff["pose_decimation"] == 4
        assert cfg_ff["fast_follow_active"] is True
        assert dummy_tracker.pose_decimation == 4

        # 3. GET /api/live/gimbal returns valid fail-closed parked telemetry with decodable 48-char gb01_hex
        with urllib.request.urlopen(f"{url}api/live/gimbal", timeout=5) as r:
            g0 = json.loads(r.read().decode("utf-8"))
        assert g0["state"] == "PARKED"
        assert g0["laser_enable"] is False
        assert g0["hold"] is True
        assert g0["fast_follow_active"] is True
        assert g0["pose_decimation"] == 4
        assert g0["min_eye_clearance_mm"] is None
        assert isinstance(g0["gb01_hex"], str) and len(g0["gb01_hex"]) == 48
        decoded0 = decode_gb01(bytes.fromhex(g0["gb01_hex"]))
        assert decoded0["laser_enable"] is False
        assert decoded0["hold"] is True
        assert decoded0["park"] is True

        # 4. Live tracked LOCKED tick -> TRACKING_BLANKED (fail-closed) + valid eye clearance + embedded in /api/live/nir25
        now_t = time.monotonic()
        locked_state = {
            "seq": 10,
            "tracking_state": "LOCKED",
            "filter_reset_epoch": 1,
            "target": {"valid": True, "center_cam0_mm": [30.0, 45.0, 500.0], "normal_cam0": [0.0, 0.0, -1.0]},
            "safety": {
                "cutoff_laser": False,
                "left_eye_center_cam0_mm": [32.0, -25.0, 500.0],
                "right_eye_center_cam0_mm": [-32.0, -25.0, 500.0],
                "eye_safe_radius_mm": 35.0,
            },
        }
        with session._live_cond:
            session._live_telemetry["running"] = True
            session._nir25_state = locked_state
            session._nir25_updated = now_t
        session._step_gimbal(locked_state, now_s=now_t)

        with urllib.request.urlopen(f"{url}api/live/gimbal", timeout=5) as r:
            g1 = json.loads(r.read().decode("utf-8"))
        assert g1["state"] == "TRACKING_BLANKED"
        assert g1["laser_enable"] is False
        assert g1["hold"] is False
        assert isinstance(g1["min_eye_clearance_mm"], float)
        assert len(g1["gb01_hex"]) == 48
        decoded1 = decode_gb01(bytes.fromhex(g1["gb01_hex"]))
        assert decoded1["laser_enable"] is False

        with urllib.request.urlopen(f"{url}api/live/nir25", timeout=5) as r:
            nir_resp = json.loads(r.read().decode("utf-8"))
        assert "gimbal" in nir_resp
        assert nir_resp["gimbal"]["state"] == "TRACKING_BLANKED"
        assert nir_resp["gimbal"]["gb01_hex"] == g1["gb01_hex"]

        # 5. Occlusion freeze -> HOLD_FROZEN with zero velocity
        occ_state = {**locked_state, "seq": 11, "tracking_state": "OCCLUDED_SAFE_STOP"}
        with session._live_cond:
            session._nir25_state = occ_state
            session._nir25_updated = now_t + 0.02
        session._step_gimbal(occ_state, now_s=now_t + 0.02)
        with urllib.request.urlopen(f"{url}api/live/gimbal", timeout=5) as r:
            g2 = json.loads(r.read().decode("utf-8"))
        assert g2["state"] == "HOLD_FROZEN"
        assert g2["laser_enable"] is False
        assert g2["hold"] is True
        assert g2["pan_vel_deg_s"] == 0.0
        assert g2["tilt_vel_deg_s"] == 0.0

        # 6. Switching smoothing back adjusts pose_decimation (fast -> 2, balanced -> 1)
        for mode, expected_dec in (("fast", 2), ("balanced", 1), ("smooth", 1)):
            req_m = urllib.request.Request(
                f"{url}api/live/nir25/config",
                data=json.dumps({"smoothing": mode}).encode("utf-8"),
                method="POST",
            )
            with urllib.request.urlopen(req_m, timeout=5) as r:
                res_m = json.loads(r.read().decode("utf-8"))
            assert res_m["pose_decimation"] == expected_dec
            assert res_m["fast_follow_active"] is False
            assert dummy_tracker.pose_decimation == expected_dec
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()


def _make_synthetic_skull_obs(
    calib,
    *,
    seq: int,
    yaw_deg: float,
    pitch_deg: float = 0.0,
    ts: float = 10.0,
) -> StereoSkullObservation:
    zero3 = np.zeros(3, dtype=np.float64)
    r_mat = (
        cv2.Rodrigues(np.deg2rad([pitch_deg, yaw_deg, 0.0]))[0]
        @ np.diag([1.0, -1.0, -1.0])
    )
    t_vec = np.array([0.0, -10.0, 560.0], dtype=np.float64)
    c0 = DEFAULT_SKULL_TEMPLATE @ r_mat.T + t_vec
    c1 = c0 @ calib.R.T + calib.T_mm.reshape(3)
    p0_uv, _ = cv2.projectPoints(c0, zero3, zero3, calib.cam0.K, calib.cam0.dist_coeffs)
    p1_uv, _ = cv2.projectPoints(c1, zero3, zero3, calib.cam1.K, calib.cam1.dist_coeffs)
    valid15 = np.arange(19) < 15
    if abs(yaw_deg) >= 20.0:
        # Side profile exposes only the near-side ear (tragus + upper helix); the far ear stays occluded.
        near = 15 if c0[15, 2] < c0[17, 2] else 17
        valid15 = valid15.copy()
        valid15[[near, near + 1]] = True
    return StereoSkullObservation(
        seq=seq,
        timestamp=ts,
        obs0_px=p0_uv.reshape(19, 2),
        obs1_px=p1_uv.reshape(19, 2),
        valid_mask=valid15,
        conf0=np.where(valid15, 0.95, 0.0),
        conf1=np.where(valid15, 0.95, 0.0),
        xyz_3d=c0,
        triangulated_mask=valid15.copy(),
        yaw_deg=yaw_deg,
    )


def test_web_studio_v2_multiview_enroll_faceid_select_and_hud(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=77)
    calib_path = tmp_path / "captures" / "stereo.json"
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(ds.calibration, calib_path)

    class _DummyFaceIdTracker:
        def __init__(self) -> None:
            self.pose_decimation = 1
            self.faceid_auto_calls: list[bool] = []
            self.reloaded_templates: list[Path | None] = []

        def set_faceid_auto(self, enabled: bool) -> None:
            self.faceid_auto_calls.append(bool(enabled))

        def reload_template(self, path: Path | None) -> None:
            self.reloaded_templates.append(path)

        def close(self) -> None:
            return None

    session = StudioSession(
        source_factory=lambda: None,
        transport_label="ssh:test_v2",
        board_dir=tmp_path / "board",
        calib_path=calib_path,
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        board_config_path=tmp_path / "board.json",
        demo_dir=tmp_path / "demo_missing",
    )
    dummy_tracker = _DummyFaceIdTracker()
    session._nir25_tracker = dummy_tracker  # type: ignore[assignment]

    def _post(url_str: str, payload: dict) -> dict:
        req = urllib.request.Request(
            url_str,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(url_str: str) -> dict:
        with urllib.request.urlopen(url_str, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. HTML V2 UI & HUD contracts + node --check
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")

        for token in (
            "DualVision 实拍双目 3D 扫描工作台",
            'id="page-track"',
            'id="profile-wizard-view"',
            'id="chk-faceid-auto"',
            'id="faceid-hud-badge"',
            'id="profile-user-switcher"',
            'id="hud-pose-badge"',
            'id="hud-track-mode"',
            'id="btn-enroll-early-finish"',
            'id="btn-enroll-cancel"',
            'id="enroll-hint"',
            "一键记住我的脸",
            "仅用当前已采集视角提前生成",
            "正面 0°",
            "左侧脸 +45°",
            "右侧脸 -45°",
            "微抬头",
            "微低头",
            "自动刷脸认人：开启",
            "全脸 3D 锁头",
            "侧脸半脸 3D 锁头 · 安全球已扩大裕量",
            "刷脸已识别：",
            "检测到新面孔 · 已切回通用安全锁（可新建档案）",
            "/api/profile/enroll/start",
            "/api/profile/enroll/status",
            "/api/profile/enroll/finish",
            "/api/profile/enroll/cancel",
            "/api/profile/faceid",
            "/api/profile/select",
        ):
            assert token in html, f"Missing V2 Studio token: {token}"
        assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.I)

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "studio_v2.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 2. Invalid subject_id rejected on /api/profile/enroll/start
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            _post(f"{url}api/profile/enroll/start", {"subject_id": "../escape"})
        assert exc_bad.value.code == 400

        # 3. Start multi-view enrollment -> verify bins & initial status
        st_start = _post(f"{url}api/profile/enroll/start", {"subject_id": "me_01", "timeout_s": 30.0})
        assert st_start["ok"] is True
        assert st_start["status"] == "collecting"
        assert st_start["subject_id"] == "me_01"
        assert st_start["bins_filled"] == 0
        assert st_start["can_finish_early"] is False
        assert st_start["bins"]["front"]["target"] == 3
        assert st_start["bins"]["left"]["target"] == 3
        assert st_start["bins"]["right"]["target"] == 3
        assert st_start["bins"]["up"]["target"] == 2
        assert st_start["bins"]["down"]["target"] == 2

        # Finish before core 3 bins filled must fail with 400
        with pytest.raises(urllib.error.HTTPError) as exc_early:
            _post(f"{url}api/profile/enroll/finish", {})
        assert exc_early.value.code == 400

        # 4. Ingest frames with 120ms debounce check across front/left/right bins
        t0 = time.monotonic()
        obs_fast1 = _make_synthetic_skull_obs(ds.calibration, seq=1, yaw_deg=0.0, ts=1.0)
        obs_fast2 = _make_synthetic_skull_obs(ds.calibration, seq=2, yaw_deg=2.0, ts=1.05)
        assert session.ingest_enrollment_observation(obs_fast1, yaw_deg=0.0, pitch_deg=0.0, now_s=t0) is True
        # < 120 ms apart must be rejected
        assert session.ingest_enrollment_observation(obs_fast2, yaw_deg=2.0, pitch_deg=0.0, now_s=t0 + 0.05) is False

        seq_id = 10
        cur_t = t0 + 0.20
        dummy_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
        for yaw in (1.0, -2.0, 35.0, 40.0, 42.0, -35.0, -40.0, -42.0):
            obs = _make_synthetic_skull_obs(ds.calibration, seq=seq_id, yaw_deg=yaw, ts=cur_t)
            assert session.ingest_enrollment_observation(
                obs, cam0_bgr=dummy_bgr, yaw_deg=yaw, pitch_deg=0.0, now_s=cur_t
            ) is True
            seq_id += 1
            cur_t += 0.15

        st_mid = _get(f"{url}api/profile/enroll/status")
        assert st_mid["active"] is True
        assert st_mid["bins_filled"] == 3
        assert st_mid["can_finish_early"] is True
        assert st_mid["auto_ready"] is False
        assert st_mid["bins"]["front"]["filled"] is True
        assert st_mid["bins"]["left"]["filled"] is True
        assert st_mid["bins"]["right"]["filled"] is True
        assert isinstance(st_mid["next_hint"], str) and len(st_mid["next_hint"]) > 0

        # 5. Early finish with core 3 bins filled
        gen_before = session._nir25_generation
        fin = _post(f"{url}api/profile/enroll/finish", {"session_id": st_start["session_id"]})
        assert fin["ok"] is True
        assert fin["enrolled"] is True
        assert fin["subject_id"] == "me_01"
        assert fin["bins_filled"] == 3
        assert fin["fit_rmse_px"] < 2.0
        assert fin["max_yaw_deg"] >= 35.0
        assert "已建档：me_01" in fin["summary_text"]
        assert "视角 3/5" in fin["summary_text"]
        assert fin["needs_reenroll"] is False
        assert session._nir25_generation > gen_before

        # Additive GET /api/profile/status fields
        p_st = _get(f"{url}api/profile/status")
        assert p_st["enrolled"] is True
        assert p_st["bins_filled"] == 3
        assert p_st["max_yaw_deg"] >= 35.0
        assert p_st["side_anchors_calibrated"] is True
        assert p_st["auto_recognize"] is True
        assert isinstance(p_st["faceid"], dict)
        assert isinstance(p_st["enroll_session"], dict)
        assert p_st["enroll_session"]["active"] is False

        # 6. Start + Cancel wizard cleanly
        st_c = _post(f"{url}api/profile/enroll/start", {"subject_id": "temp_cancel"})
        assert st_c["active"] is True
        res_cancel = _post(f"{url}api/profile/enroll/cancel", {})
        assert res_cancel["ok"] is True
        assert res_cancel["active"] is False
        assert res_cancel["status"] == "cancelled"
        assert _get(f"{url}api/profile/enroll/status")["active"] is False

        # 7. FaceID auto-recognize toggle propagates to tracker
        f_off = _post(f"{url}api/profile/faceid", {"auto_recognize": False})
        assert f_off["ok"] is True
        assert f_off["auto_recognize"] is False
        assert dummy_tracker.faceid_auto_calls[-1] is False

        f_on = _post(f"{url}api/profile/faceid", {"auto_recognize": True})
        assert f_on["ok"] is True
        assert f_on["auto_recognize"] is True
        assert dummy_tracker.faceid_auto_calls[-1] is True

        # 8. Multi-user enrollment (force_partial=True) + POST /api/profile/select switching + clear
        _post(f"{url}api/profile/enroll/start", {"subject_id": "user_02"})
        t2 = time.monotonic()
        for k, yaw in enumerate((-4.0, 0.0, 4.0)):
            obs2 = _make_synthetic_skull_obs(ds.calibration, seq=200 + k, yaw_deg=yaw, ts=t2 + k * 0.2)
            assert session.ingest_enrollment_observation(obs2, yaw_deg=yaw, pitch_deg=0.0, now_s=t2 + k * 0.2) is True
        fin2 = _post(f"{url}api/profile/enroll/finish", {"force_partial": True})
        assert fin2["ok"] is True
        assert fin2["subject_id"] == "user_02"

        # Switch back to me_01
        gen_sel = session._nir25_generation
        sel1 = _post(f"{url}api/profile/select", {"subject_id": "me_01"})
        assert sel1["ok"] is True
        assert sel1["subject_id"] == "me_01"
        assert sel1["enrolled"] is True
        assert session._nir25_generation > gen_sel
        assert len(sel1["profiles"]) >= 2

        # Unknown profile returns 400
        with pytest.raises(urllib.error.HTTPError) as exc_missing:
            _post(f"{url}api/profile/select", {"subject_id": "no_such_user"})
        assert exc_missing.value.code == 400

        # Select null clears active profile
        sel_null = _post(f"{url}api/profile/select", {"subject_id": None})
        assert sel_null["ok"] is True
        assert sel_null["enrolled"] is False
        assert sel_null["subject_id"] is None
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()
