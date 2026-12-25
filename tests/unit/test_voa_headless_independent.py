"""Offline verification for independent board-side headless VOA computation (no Mac client).

Proves:
1. Default OFF (404) & CLI/HTTP safety (forbids UART/AA55, blocks POST with 403, no motor angles).
2. Zero-client autonomous loop: daemon starts and runs with ZERO HTTP GETs / keepalives / webpage;
   stereo_pair_id and pure-numeric software follow results advance continuously on-board with
   ZERO dual JPEG encoding, capped cleanly by the bounded JSONL record limit.
3. Drop -> Clear -> New-Frame Recovery verified in the autonomous run (zero stale carry-over).
4. Connecting a read-only HTTP client AFTER the zero-client window confirms it only reads
   already-computed board results (evaluated_pairs >> 0 on first GET, submitted_pairs == 0 JPEGs).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_DAEMON = REPO_ROOT / "artifacts" / "edge_build" / "host" / "dualvisiond"
CALIB_DVSC = REPO_ROOT / "captures" / "stereo.dvsc"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_post_status(url: str, body: bytes) -> int:
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1.0) as r:
            return int(r.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_voa_headless_diag_default_off_and_cli_safety(tmp_path: Path):
    assert HOST_DAEMON.is_file()
    assert CALIB_DVSC.is_file()

    # 1. --voa-headless-log without --voa-headless-diag must fail
    res = subprocess.run(
        [str(HOST_DAEMON), "--mock-mode", "--voa-headless-log", str(tmp_path / "bad.jsonl")],
        capture_output=True, text=True, timeout=3.0,
    )
    assert res.returncode != 0

    # 2. --voa-headless-diag forbids UART / AA55 motor options
    for bad in (
        ["--voa-headless-diag", "--follow-uart", "/dev/null"],
        ["--voa-headless-diag", "--uart", "/dev/null"],
        ["--voa-headless-diag", "--voa-preview"],
        ["--voa-headless-diag", "--record-head", str(tmp_path / "head.jsonl")],
        ["--voa-headless-diag", "--trial-dir", str(tmp_path)],
    ):
        res = subprocess.run([str(HOST_DAEMON), *bad], capture_output=True, text=True, timeout=3.0)
        assert res.returncode != 0, f"Expected refusal for {bad}"

    # 3. Default OFF: /api/voa/headless returns 404
    port = _free_port()
    proc = subprocess.Popen(
        [str(HOST_DAEMON), "--mock-mode", "--calib", str(CALIB_DVSC), "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        time.sleep(0.35)
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/voa/headless", timeout=1.0)
        assert exc.value.code == 404
    finally:
        proc.terminate()
        proc.wait(timeout=3.0)


def test_voa_headless_runs_without_any_http_client_and_recovers_after_drop(tmp_path: Path):
    log_path = tmp_path / "headless_numeric.jsonl"
    port = _free_port()
    env = dict(os.environ)
    env["DV_VOA_MOCK_DROP_PHASE"] = "1"

    proc = subprocess.Popen(
        [
            str(HOST_DAEMON),
            "--mock-mode",
            "--calib", str(CALIB_DVSC),
            "--voa-headless-diag",
            "--voa-preview-cad-v56",
            "--voa-headless-log", str(log_path),
            "--voa-headless-max-records", "50",
            "--port", str(port),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    try:
        # Phase A: ZERO HTTP requests (no /api/health, no GET, no keepalive, no webpage)!
        deadline = time.monotonic() + 4.0
        records: list[dict] = []
        while time.monotonic() < deadline:
            if log_path.is_file():
                contents = log_path.read_text(encoding="utf-8")
                lines = contents.splitlines()
                if contents.endswith("\n") and len(lines) >= 50:
                    records = [json.loads(ln) for ln in lines]
                    break
            time.sleep(0.08)

        assert len(records) == 50, f"Expected bounded 50 headless records with zero HTTP clients, got {len(records)}"
        # Give daemon extra 0.25s to confirm log file stays strictly bounded at 50 lines
        time.sleep(0.25)
        lines_after = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines_after) == 50, "Headless log exceeded --voa-headless-max-records bound!"

        # Verify pure-numeric content, monotonic pair_id, synthetic flag, zero motor target angles
        pair_ids = [r["stereo_pair_id"] for r in records]
        assert pair_ids == sorted(pair_ids) and len(set(pair_ids)) == 50
        for r in records:
            assert r["synthetic"] is True
            for forbidden in ("target_yaw_deg", "target_pitch_deg", "cmd_yaw_deg", "cmd_pitch_deg", "cam0_jpeg_b64"):
                assert forbidden not in r

        # Verify Drop (seq 25..34) -> Immediate Clear -> New-Frame Recovery (seq 35+)
        pre_drop = [r for r in records if r["status_seq"] <= 24]
        drop_win = [r for r in records if 25 <= r["status_seq"] <= 34]
        post_drop = [r for r in records if r["status_seq"] >= 35]
        assert len(pre_drop) == 24 and all(r["follow_ray_valid"] and r["follow_hit_valid"] for r in pre_drop)
        assert len(drop_win) == 10
        for r in drop_win:
            assert r["p6_source"] == 0
            assert r["p6_valid"] is False
            assert r["follow_ray_valid"] is False
            assert r["follow_hit_valid"] is False
            assert r["p6_cam0_mm"] is None
            assert r["follow_ray_dir_cam0"] is None
            assert r["follow_hit_cam0_mm"] is None
            assert r["follow_invalid_reason"] == "P6_NOT_STEREO"
        assert len(post_drop) == 16
        assert post_drop[0]["stereo_pair_id"] > drop_win[-1]["stereo_pair_id"]
        assert all(r["follow_ray_valid"] and r["follow_hit_valid"] for r in post_drop)

        # Phase B: Connect a read-only HTTP client AFTER autonomous run — confirm it only reads
        # already-computed results and ZERO dual JPEG encodes occurred!
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/voa/headless", timeout=1.5) as resp:
            assert resp.status == 200
            hdata = json.loads(resp.read().decode("utf-8"))
        assert hdata["schema"] == "dv_voa_headless_diag_v1"
        assert hdata["read_only"] is True
        assert hdata["headless_numeric_only"] is True
        assert hdata["jpeg_encoding"] is False
        assert hdata["uart_open"] is False
        assert hdata["motor_control_available"] is False
        assert hdata["stats"]["evaluated_pairs"] >= 50
        assert hdata["stats"]["drop_events"] == 1
        assert hdata["stats"]["recover_events"] == 1
        assert 50 <= hdata["ring_count"] <= hdata["ring_capacity"]
        by_pair = {r["stereo_pair_id"]: r for r in hdata["records"]}
        assert [by_pair[pair_id] for pair_id in pair_ids] == records

        with urllib.request.urlopen(f"{base}/api/voa/preview", timeout=1.5) as resp:
            assert resp.status == 200
            pdata = json.loads(resp.read().decode("utf-8"))
        assert pdata["image_binding"]["available"] is False
        assert pdata["async_stats"]["submitted_pairs"] == 0
        assert pdata["async_stats"]["published_pairs"] == 0
        assert pdata["follow_ray_valid"] is True and pdata["follow_hit_valid"] is True

        # No JPEG frames encoded in headless mode
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/voa/preview/frame/0", timeout=1.0)
        assert exc.value.code == 404

        # Read-only enforcement: all control/write POST endpoints blocked with 403
        for ep in ("/api/aa55/manual", "/api/aa55/follow", "/api/trial/snapshot"):
            assert _http_post_status(f"{base}{ep}", b"") == 403
    finally:
        proc.terminate()
        proc.wait(timeout=3.0)
