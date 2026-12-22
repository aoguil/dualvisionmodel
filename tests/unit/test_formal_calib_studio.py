"""End-to-end HTTP & persistence tests for the Formal Stereo Calibration Web Wizard."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from dualvision.calibration import save_calibration, save_calibration_bin
from dualvision.formal_calib_studio import FormalCalibStudio
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.web_studio import StudioSession, create_studio_server


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, json.loads(body) if body.startswith("{") else {"error": body}


def test_formal_calib_e2e_offline_demo_isolation_and_production_immutability(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=73)
    captures_dir = tmp_path / "captures"
    outputs_dir = tmp_path / "outputs"
    captures_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Seed production calibration files and record their SHA-256 digests BEFORE anything runs
    prod_json = captures_dir / "stereo.json"
    prod_dvsc = captures_dir / "stereo.dvsc"
    save_calibration(ds.calibration, prod_json)
    save_calibration_bin(ds.calibration, prod_dvsc)
    sha_json_before = _sha256(prod_json)
    sha_dvsc_before = _sha256(prod_dvsc)

    class _NoHardwareSource:
        serial = "none"

        def __enter__(self):
            raise AssertionError("Formal calib must never invoke exclusive SSH/ADB hardware takeover!")

        def __exit__(self, *args):
            return None

    session = StudioSession(
        source_factory=_NoHardwareSource,
        transport_label="none",
        board_dir=captures_dir / "board",
        calib_path=prod_json,
        scans_dir=captures_dir / "scans",
        outputs_dir=outputs_dir,
        captures_dir=captures_dir,
        daemon_url="",  # Deliberately empty to verify non-invasive live block reporting
    )

    # Verify capture_calib_pose refuses upscaled low-resolution live preview frames
    low_frame0 = np.zeros((270, 480, 3), dtype=np.uint8)
    low_frame1 = np.zeros((270, 480, 3), dtype=np.uint8)
    session._live_telemetry = {"running": True}
    session._live_latest_frames = (1, low_frame0, low_frame1, 2.0, (3840, 2160), (1920, 1080), (1000, 1002))
    assert session._snapshot_live_pair("live_calib", allow_upscale=False) is None

    server, base_url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Root Mac Studio links to /formal-calib and has auto-capture unchecked by default
        with urllib.request.urlopen(base_url, timeout=5) as r:
            root_html = r.read().decode("utf-8")
            assert 'href="/formal-calib"' in root_html
            assert 'id="chk-auto-calib" checked' not in root_html

        # 2. /formal-calib HTML serves cleanly, zero external CDN, valid JS syntax
        with urllib.request.urlopen(f"{base_url}formal-calib", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "正式双目标定向导" in html
            assert "离线演示" in html
            assert "横向量连续 5 格" in html
            assert not re.search(r'<script[^>]+src=["\']https?://', html, flags=re.I)

        node = shutil.which("node")
        if node is not None:
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
            assert len(scripts) == 1
            js_file = tmp_path / "formal_calib.js"
            js_file.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node, "--check", str(js_file)], check=True)

        # 3. Live probe reports explicit block without auto-takeover when daemon_url is unset
        code, probe_live = _http_json(f"{base_url}api/formal-calib/probe?mode=live")
        assert code == 200
        assert probe_live["blocked"] is True
        assert probe_live["raw_capture_available"] is False
        assert len(probe_live["manual_confirmation_needed"]) >= 1

        # 4. Offline demo probe & preview framing-only header
        code, probe_demo = _http_json(f"{base_url}api/formal-calib/probe?mode=offline_demo")
        assert code == 200 and probe_demo["mode"] == "offline_demo" and probe_demo["raw_capture_available"] is True
        with urllib.request.urlopen(f"{base_url}api/formal-calib/preview/cam0?mode=offline_demo", timeout=5) as r:
            assert r.status == 200
            assert r.headers.get("X-Formal-Calib-Preview-Only") == "1"
            assert r.read()[:2] == b"\xff\xd8"

        # 5. Session creation rejects missing square_mm and anisotropic 5-grid measurements
        code, err = _http_json(
            f"{base_url}api/formal-calib/sessions",
            {"mode": "offline_demo", "distance_datum": "未对齐", "rig_note": "demo"},
        )
        assert code == 400 and err.get("code") == "missing_square_mm"

        code, err = _http_json(
            f"{base_url}api/formal-calib/sessions",
            {
                "mode": "offline_demo",
                "square_mm": 31.1,
                "horiz_5_mm": 155.5,
                "vert_5_mm": 160.0,
                "distance_datum": "未对齐",
                "rig_note": "demo",
            },
        )
        assert code == 400 and err.get("code") == "anisotropic_board"

        # Valid offline demo session
        code, sess = _http_json(
            f"{base_url}api/formal-calib/sessions",
            {
                "mode": "offline_demo",
                "square_mm": 31.1,
                "horiz_5_mm": 155.5,
                "vert_5_mm": 155.5,
                "distance_datum": "镜头前缘（未对齐 cam0 光心）",
                "datum_aligned_to_cam0": False,
                "rig_note": "离线演示 7x5 标定测试",
            },
        )
        assert code == 200
        sid = sess["session_id"]
        assert sess["is_offline_demo"] is True
        assert "formal_calib_demo_sessions" in sess["session_dir"]
        assert not (captures_dir / "formal_calib_sessions").exists()

        # 6. Formal capture MUST be blocked before test shot passes
        code, blocked_cap = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/capture", {"group": "fit"})
        assert code == 409 and blocked_cap.get("code") == "test_shot_required"

        # 7. Test shot fault paths (clear separation: raw_unavailable / missing_metadata / low_corners)
        for fault, expected_diag in (
            ("stream_drop", "raw_unavailable"),
            ("missing_metadata", "missing_metadata"),
            ("skew_mismatch", "missing_metadata"),
            ("low_corners", "clear_ok"),
        ):
            code, ts = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/test-shot", {"fault": fault})
            assert code == 200
            assert ts["test_shot"]["diagnostic_status"] == expected_diag
            assert ts["test_shot"]["passed"] is False
            assert ts["session"]["test_shot_passed"] is False
            assert ts["session"]["fit_coverage"]["count"] == 0

        # Normal test shot passes & unlocks Step 3
        code, ts_ok = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/test-shot", {"fault": "none"})
        assert code == 200
        assert ts_ok["test_shot"]["diagnostic_status"] == "clear_ok"
        assert ts_ok["test_shot"]["passed"] is True
        assert ts_ok["test_shot"]["shared_corners"] >= 6
        assert ts_ok["session"]["test_shot_passed"] is True
        with urllib.request.urlopen(f"{base_url}{ts_ok['test_shot']['cam0_overlay_url'].lstrip('/')}", timeout=5) as r:
            assert r.status == 200 and r.read()[:2] == b"\xff\xd8"

        # 8. Capture 4 fit pairs, then verify ALL fault injections do NOT increment count
        for _ in range(4):
            code, r = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/capture", {"group": "fit"})
            assert code == 200 and r["accepted"] is True
        assert r["session"]["fit_coverage"]["count"] == 4

        for fault in ("stream_drop", "skew_mismatch", "missing_metadata", "duplicate_pose", "low_corners"):
            code, rej = _http_json(
                f"{base_url}api/formal-calib/sessions/{sid}/capture",
                {"group": "fit", "fault": fault},
            )
            assert code == 200 and rej["accepted"] is False
            assert rej["session"]["fit_coverage"]["count"] == 4

        # Preview refreshes never increment counts
        with urllib.request.urlopen(f"{base_url}api/formal-calib/preview/cam1?mode=offline_demo", timeout=5) as r:
            assert r.status == 200
        code, s_chk = _http_json(f"{base_url}api/formal-calib/sessions/{sid}")
        assert s_chk["fit_coverage"]["count"] == 4 and s_chk["val_coverage"]["count"] == 0

        # 9. Insufficient data (4 fit + 2 val) MUST return verdict == "缺数据", NEVER "通过"!
        for _ in range(2):
            code, r = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/capture", {"group": "val"})
            assert code == 200 and r["accepted"] is True
        code, fit_small = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/fit", {})
        assert code == 200 and fit_small["candidate"]["auto_adopted"] is False
        code, val_small = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/validate", {})
        assert code == 200
        assert val_small["validation"]["verdict"] == "缺数据"
        assert len(val_small["validation"]["missing_reasons"]) >= 2

        # 10. Simulate reopen/restart with a brand-new FormalCalibStudio instance
        reopened = FormalCalibStudio(
            captures_root=captures_dir,
            outputs_root=outputs_dir,
            prod_calib_json=prod_json,
            prod_calib_dvsc=prod_dvsc,
        )
        listed = reopened.list_sessions()["sessions"]
        assert any(item["session_id"] == sid for item in listed)
        restored = reopened.get_session(sid)
        assert restored["test_shot_passed"] is True
        assert restored["fit_coverage"]["count"] == 4
        assert restored["val_coverage"]["count"] == 2
        assert restored["latest_validation"]["verdict"] == "缺数据"

        # 11. Complete 14 distinct fit pairs + 6 distinct val pairs across near/mid/far
        for _ in range(10):
            code, r = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/capture", {"group": "fit"})
            assert code == 200 and r["accepted"] is True
        for _ in range(4):
            code, r = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/capture", {"group": "val"})
            assert code == 200 and r["accepted"] is True

        code, fit_full = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/fit", {})
        assert code == 200
        assert fit_full["candidate"]["fit_pairs_used"] >= 12
        assert abs(fit_full["candidate"]["baseline_mm"] - 56.0) < 1.5

        # First validate with UNALIGNED datum -> physical depth error MUST be None!
        code, val_unaligned = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/validate", {})
        assert code == 200
        vr = val_unaligned["validation"]
        assert vr["isolation_check"]["overlap_count"] == 0
        assert vr["isolation_check"]["verified_disjoint"] is True
        assert vr["is_offline_demo"] is True and vr["demo_disclaimer"]
        assert vr["verdict"] == "通过", vr
        assert all(p["physical_depth_err_mm"] is None for p in vr["per_pair"])
        assert all("不以单目 PnP 当真值" in p["physical_depth_note"] for p in vr["per_pair"])

        # Now enter aligned physical ruler depth for 2 val pairs and re-validate
        val_pairs = val_unaligned["session"]["val_pairs"]
        for vp in val_pairs[:2]:
            true_z = vp["ruler"]["demo_true_z_cam0_mm"]
            code, _ = _http_json(
                f"{base_url}api/formal-calib/sessions/{sid}/val-ruler",
                {
                    "pair_id": vp["pair_id"],
                    "ruler_distance_mm": true_z,
                    "datum_note": "cam0 光心已对齐（演示真值）",
                    "datum_aligned_to_cam0": True,
                    "datum_offset_to_cam0_mm": 0.0,
                },
            )
            assert code == 200

        code, val_aligned = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/validate", {})
        assert code == 200
        vr2 = val_aligned["validation"]
        assert vr2["verdict"] == "通过", vr2
        aligned_rows = [p for p in vr2["per_pair"] if p["physical_depth_err_mm"] is not None]
        unaligned_rows = [p for p in vr2["per_pair"] if p["physical_depth_err_mm"] is None]
        assert len(aligned_rows) == 2 and len(unaligned_rows) == 4
        assert all(abs(p["physical_depth_err_mm"]) <= 3.0 for p in aligned_rows)

        # 12. Export bundle & assert production files SHA-256 unchanged!
        code, exp = _http_json(f"{base_url}api/formal-calib/sessions/{sid}/export", {})
        assert code == 200
        edir = Path(exp["export"]["export_dir"])
        assert edir.is_dir() and "formal_calib_demo_exports" in str(edir)
        for req_file in (
            "candidate.dvsc",
            "candidate.json",
            "group_manifest.json",
            "validation_report.json",
            "validation_report.md",
            "fit/manifest.json",
            "val/manifest.json",
        ):
            assert (edir / req_file).is_file(), f"Missing exported file: {req_file}"
        gm = json.loads((edir / "group_manifest.json").read_text(encoding="utf-8"))
        assert gm["disjoint_verified"] is True
        assert gm["auto_adopted"] is False
        assert len(gm["fit_pair_ids"]) == 14 and len(gm["val_pair_ids"]) == 6

        assert _sha256(prod_json) == sha_json_before
        assert _sha256(prod_dvsc) == sha_dvsc_before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()
