"""Offline tests for opt-in `dv_voa_telemetry_snapshot_v1` & strict formal/test-mode audit.

NOTE: Positive tests with synthetic fixtures explicitly set `test_mode=True` and verify
`is_synthetic=True, candidate_kind="synthetic"`; they validate offline logic only and do NOT
claim on-board hardware alignment.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

import pytest

from dualvision.virtual_optical_axis import AssumedCadAssembly, base_point_to_cam0, v56_head_cad_assembly
from dualvision.voa_telemetry_audit import (
    EXPECTED_SCHEMA,
    ExpectedCameraMode,
    TelemetryAuditConfig,
    TelemetrySnapshotAuditor,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_DAEMON = REPO_ROOT / "artifacts" / "edge_build" / "host" / "dualvisiond"


@pytest.fixture(scope="module", autouse=True)
def _always_rebuild_host_daemon() -> Path:
    subprocess.run(
        ["make", "-C", str(REPO_ROOT / "edge"), "../artifacts/edge_build/host/dualvisiond"],
        check=True,
    )
    assert HOST_DAEMON.is_file()
    return HOST_DAEMON


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(port: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.8) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.08)
    raise AssertionError("Host mock dualvisiond failed to start")


def _explicit_cad() -> AssumedCadAssembly:
    return AssumedCadAssembly(
        pivot_in_base_mm=(0.0, -124.0, 0.0),
        cam0_in_panel_mm=(-27.2, -29.35, 8.4),
        emitter_origin_panel_mm=(0.3, -26.25, 6.0),
        emitter_dir_panel=(0.0, 0.0, 1.0),
        assumed_cad=False,
    )


def _make_snapshot(
    *,
    session_id: str = "dv-100-abc",
    status_seq: object = 10,
    stereo_pair_id: int = 10,
    pair_fresh: bool = True,
    held: bool = False,
    cam0_seq: int = 10,
    cam1_seq: int = 10,
    cam0_ts: int = 5_000_000_000_000,
    cam1_ts: int = 4_999_999_992_000,  # cam0 - cam1 = +8.0 ms
    c0_raw_ts: int | None = None,
    c1_raw_ts: int | None = None,
    c0_flags: int = 0x00012000,  # MONOTONIC (0x2000) | SOE (0x10000)
    c1_flags: int = 0x00012000,
    eval_ts: int | None = None,
    eval_clk: str = "CLOCK_MONOTONIC",
    c0_source: str = "v4l2_monotonic_soe",
    c1_source: str = "v4l2_monotonic_soe",
    c0_dqbuf: bool = False,
    c1_dqbuf: bool = False,
    c0_replaced: bool = False,
    c0_repl_reason: str = "none",
    calib_crc32: str | None = "0x3ace55b1",
    p6_source: int = 1,
    aa_link_ok: bool = True,
    enc_src: str = "synthetic_test_encoder_sample",
    enc_clk: str | None = "CLOCK_MONOTONIC",
    aa_samples: list[dict] | None = None,
) -> dict:
    t_old, t_new = min(cam0_ts, cam1_ts), max(cam0_ts, cam1_ts)
    cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
    p6_xyz = [float(x) for x in base_point_to_cam0((45.0, -250.0, 540.0), 10.0, 18.0, cad)]
    if eval_ts is None:
        eval_ts = t_new + 15_000
    if aa_samples is None:
        aa_samples = [
            {
                "session_id": session_id,
                "rx_ts_us": t_old - 2_000,
                "encoder_sample_ts_us": t_old - 4_000,
                "rx_seq": 100,
                "act_yaw_deg": 10.0,
                "act_pitch_deg": 18.0,
                "link_ok": True,
            },
            {
                "session_id": session_id,
                "rx_ts_us": t_new + 6_000,
                "encoder_sample_ts_us": t_new + 4_000,
                "rx_seq": 101,
                "act_yaw_deg": 10.0,
                "act_pitch_deg": 18.0,
                "link_ok": True,
            },
        ]
    return {
        "schema": EXPECTED_SCHEMA,
        "schema_version": 1,
        "session_id": session_id,
        "session_epoch": 1,
        "status_seq": status_seq,
        "stereo_pair_id": stereo_pair_id,
        "pair_fresh": pair_fresh,
        "held": held,
        "tracker_start_ts_us": t_new + 5_000,
        "eval_ts_us": eval_ts if (isinstance(eval_ts, int) and eval_ts > 0) else None,
        "eval_clock_domain": eval_clk,
        "calib_loaded": calib_crc32 is not None,
        "calib_crc32": calib_crc32,
        "cam0": {
            "width": 3840, "height": 2160, "flip_180": 0, "raw_bits": 10, "imx415_bin30": False,
            "v4l2_seq": cam0_seq,
            "raw_v4l2_ts_us": cam0_ts if c0_raw_ts is None else c0_raw_ts,
            "normalized_ts_us": cam0_ts,
            "v4l2_flags": c0_flags,
            "v4l2_ts_type_flag": c0_flags & 0x0000E000,
            "v4l2_ts_src_flag": c0_flags & 0x00070000,
            "ts_source": c0_source, "clock_domain": "CLOCK_MONOTONIC",
            "dqbuf_fallback": c0_dqbuf, "ts_replaced": c0_replaced, "replace_reason": c0_repl_reason,
        },
        "cam1": {
            "width": 1920, "height": 1080, "flip_180": 1, "raw_bits": 12, "imx415_bin30": True,
            "v4l2_seq": cam1_seq,
            "raw_v4l2_ts_us": cam1_ts if c1_raw_ts is None else c1_raw_ts,
            "normalized_ts_us": cam1_ts,
            "v4l2_flags": c1_flags,
            "v4l2_ts_type_flag": c1_flags & 0x0000E000,
            "v4l2_ts_src_flag": c1_flags & 0x00070000,
            "ts_source": c1_source, "clock_domain": "CLOCK_MONOTONIC",
            "dqbuf_fallback": c1_dqbuf, "ts_replaced": False, "replace_reason": "none",
        },
        "signed_sync_delta_ms": round((cam0_ts - cam1_ts) / 1000.0, 3),
        "targets": {
            "P6": {"xyz_mm": p6_xyz, "source": p6_source},
            "P12": {"xyz_mm": [0.0, 0.0, 0.0], "source": 0},
        },
        "aa55_readbacks": {
            "rx_clock_domain": "CLOCK_MONOTONIC",
            "rx_ts_source": "uart_rx_monotonic",
            "encoder_sample_ts_source": enc_src,
            "encoder_sample_clock_domain": enc_clk,
            "link_ok": aa_link_ok,
            "history_policy": {
                "capacity": 32,
                "retention_window_us": 300_000,
                "min_interval_us": 10_000,
                "retained_count": len(aa_samples),
            },
            "samples": aa_samples,
        },
    }


def test_diag_switch_default_off_and_explicit_on_in_host_mock_daemon():
    calib_dvsc = REPO_ROOT / "captures" / "stereo.dvsc"

    # 1. Default OFF: GET /api/voa/telemetry MUST return 404 while /api/status works normally
    port_off = _free_port()
    cmd_off = [str(HOST_DAEMON), "--mock-mode", "--port", str(port_off)]
    if calib_dvsc.is_file():
        cmd_off.extend(["--calib", str(calib_dvsc)])
    p_off = subprocess.Popen(cmd_off, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_health(port_off)
        with urllib.request.urlopen(f"http://127.0.0.1:{port_off}/api/status", timeout=1.0) as r:
            assert r.status == 200
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port_off}/api/voa/telemetry", timeout=1.0)
        assert exc.value.code == 404
    finally:
        p_off.terminate()
        p_off.wait(timeout=3.0)

    # 2. Explicit ON (--voa-telemetry-diag): GET /api/voa/telemetry returns 200 with honest fields
    port_on = _free_port()
    cmd_on = [str(HOST_DAEMON), "--mock-mode", "--voa-telemetry-diag", "--port", str(port_on)]
    if calib_dvsc.is_file():
        cmd_on.extend(["--calib", str(calib_dvsc)])
    p_on = subprocess.Popen(cmd_on, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_health(port_on)
        data = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port_on}/api/voa/telemetry", timeout=1.0) as r:
                d = json.loads(r.read().decode("utf-8"))
                if d.get("status_seq", 0) > 0:
                    data = d
                    break
            time.sleep(0.08)
        assert data is not None
        assert data["schema"] == EXPECTED_SCHEMA and data["schema_version"] == 1
        assert "publish_ts_us" not in data
        assert data["tracker_start_ts_us"] > 0 and data["eval_ts_us"] > 0
        assert data["eval_clock_domain"] == "CLOCK_MONOTONIC"
        assert data["session_id"].startswith("dv-") and data["session_epoch"] == 1
        assert data["stereo_pair_id"] >= 1 and data["pair_fresh"] is True and data["held"] is False
        if calib_dvsc.is_file():
            assert data["calib_loaded"] is True and data["calib_crc32"] == "0x3ace55b1"
        assert data["aa55_readbacks"]["encoder_sample_ts_source"] == "absent_in_protocol"
        assert data["aa55_readbacks"]["encoder_sample_clock_domain"] is None
        pol = data["aa55_readbacks"]["history_policy"]
        assert pol["capacity"] >= math.ceil(pol["retention_window_us"] / pol["min_interval_us"])
    finally:
        p_on.terminate()
        p_on.wait(timeout=3.0)


def test_formal_mode_final_gate_regressions():
    """Required 5 formal-mode regressions + 2 extra sequence/flag-mismatch regressions."""
    formal_cfg = TelemetryAuditConfig(
        target_key="P6",
        test_mode=False,
        expected_calib_crc32="0x3ace55b1",
        expected_cam0_mode=ExpectedCameraMode(3840, 2160, 0),
        expected_cam1_mode=ExpectedCameraMode(1920, 1080, 1),
    )

    # F1. Default formal mode receives synthetic sample -> rejected, no candidate
    aud1 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    r_syn = aud1.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                         enc_src="synthetic_test_encoder_sample"))
    assert not r_syn.alignable and r_syn.candidate_kind == "none" and r_syn.candidate_yaw_deg is None
    assert "SYNTHETIC_SAMPLE_IN_FORMAL_MODE" in r_syn.reasons

    # F2. Default formal mode missing explicit CAD (None or assumed_cad=True) -> rejected, no candidate
    aud2 = TelemetrySnapshotAuditor(formal_cfg, cad=None)
    r_nocad = aud2.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                           enc_src="stm32_encoder_sample_monotonic"))
    assert not r_nocad.alignable and "EXPLICIT_CAD_REQUIRED" in r_nocad.reasons and r_nocad.candidate_yaw_deg is None

    # F3. Wrong calib CRC -> rejected, no candidate
    aud3 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    r_crc = aud3.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                         calib_crc32="0xa48152d0", enc_src="stm32_encoder_sample_monotonic"))
    assert not r_crc.alignable and "CALIB_CRC_MISMATCH" in r_crc.reasons and r_crc.candidate_yaw_deg is None

    # F4. Angle sample missing session_id -> rejected, no candidate
    t0 = 5_000_000_000_000
    t1 = t0 - 8_000
    aud4 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    r_nosid = aud4.evaluate(_make_snapshot(
        status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1, cam0_ts=t0, cam1_ts=t1,
        enc_src="stm32_encoder_sample_monotonic",
        aa_samples=[
            {"rx_ts_us": t1 - 2_000, "encoder_sample_ts_us": t1 - 4_000, "rx_seq": 1, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
            {"session_id": "", "rx_ts_us": t0 + 6_000, "encoder_sample_ts_us": t0 + 4_000, "rx_seq": 2, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
        ],
    ))
    assert not r_nosid.alignable and "ANGLE_SAMPLE_SESSION_MISSING" in r_nosid.reasons and r_nosid.candidate_yaw_deg is None

    # F5. Malformed status_seq ("bad", -5, True) -> returns 不可对齐, NEVER raises!
    aud5 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    for bad_seq in ("bad_seq", -5, True, None):
        r_bad = aud5.evaluate(_make_snapshot(status_seq=bad_seq, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                             enc_src="stm32_encoder_sample_monotonic"))
        assert not r_bad.alignable and r_bad.verdict_cn == "不可对齐"
        assert "STATUS_SEQ_INVALID" in r_bad.reasons and r_bad.candidate_yaw_deg is None

    # F6 (Extra #1). stereo_pair_id advances, but cam0.v4l2_seq OR cam1.v4l2_seq did NOT advance -> rejected!
    aud6 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    r_seed = aud6.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=10, cam1_seq=20,
                                          enc_src="stm32_encoder_sample_monotonic"))
    assert r_seed.alignable is True and r_seed.candidate_kind == "formal" and r_seed.is_synthetic is False
    # stereo_pair_id advances 1->2 and cam1_seq advances 20->21, but cam0_seq stuck at 10!
    r_stale_c0 = aud6.evaluate(_make_snapshot(status_seq=2, stereo_pair_id=2, cam0_seq=10, cam1_seq=21,
                                              enc_src="stm32_encoder_sample_monotonic"))
    assert not r_stale_c0.alignable and "STALE_CAM0_SEQ" in r_stale_c0.reasons and r_stale_c0.candidate_yaw_deg is None
    # stereo_pair_id advances 2->3 and cam0_seq advances 10->11, but cam1_seq stuck at 21!
    r_stale_c1 = aud6.evaluate(_make_snapshot(status_seq=3, stereo_pair_id=3, cam0_seq=11, cam1_seq=21,
                                              enc_src="stm32_encoder_sample_monotonic"))
    assert not r_stale_c1.alignable and "STALE_CAM1_SEQ" in r_stale_c1.reasons and r_stale_c1.candidate_yaw_deg is None

    # F7 (Extra #2). Raw v4l2_flags inconsistent with claimed v4l2_monotonic_soe -> rejected!
    aud7 = TelemetrySnapshotAuditor(formal_cfg, cad=_explicit_cad())
    # Claims v4l2_monotonic_soe, but raw flags say EOF (0x00002000, missing 0x10000 SOE bit!)
    r_flag = aud7.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                          c0_source="v4l2_monotonic_soe", c0_flags=0x00002000,
                                          enc_src="stm32_encoder_sample_monotonic"))
    assert not r_flag.alignable and "V4L2_FLAGS_SOURCE_MISMATCH" in r_flag.reasons and r_flag.candidate_yaw_deg is None


def test_negative_cases_all_rejected_with_no_candidate():
    aud = TelemetrySnapshotAuditor(TelemetryAuditConfig(target_key="P6", test_mode=True))

    # N1. Mixed SOE + EOF -> 不可对齐
    r1 = aud.evaluate(_make_snapshot(status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1,
                                     c0_source="v4l2_monotonic_soe", c1_source="v4l2_monotonic_eof"))
    assert not r1.alignable and r1.verdict_cn == "不可对齐" and r1.candidate_yaw_deg is None
    assert "MIXED_SOE_EOF_SOURCES" in r1.reasons and "EOF_UNCONVERTED_TO_SOE" in r1.reasons

    # N2. Unannotated normalization replacement -> 不可对齐
    r2 = aud.evaluate(_make_snapshot(status_seq=2, stereo_pair_id=2, cam0_seq=2, cam1_seq=2,
                                     c0_raw_ts=4_999_999_990_000, c0_replaced=False, c0_repl_reason="none"))
    assert not r2.alignable and "UNANNOTATED_TS_REPLACEMENT" in r2.reasons and r2.candidate_yaw_deg is None

    # N3. Missing eval_ts_us -> 不可对齐
    r3 = aud.evaluate(_make_snapshot(status_seq=3, stereo_pair_id=3, cam0_seq=3, cam1_seq=3,
                                     eval_ts=0, eval_clk="unknown"))
    assert not r3.alignable and "EVAL_TS_MISSING" in r3.reasons and "EVAL_CLOCK_DOMAIN_UNKNOWN" in r3.reasons

    # N4. Overall AA55 link_ok=False even with valid cached samples -> 不可对齐
    r4 = aud.evaluate(_make_snapshot(status_seq=4, stereo_pair_id=4, cam0_seq=4, cam1_seq=4, aa_link_ok=False))
    assert not r4.alignable and "AA55_LINK_DOWN" in r4.reasons and r4.candidate_yaw_deg is None

    # N5. Only UART receive time -> 不可对齐
    t0 = 5_000_000_000_000
    t1 = t0 - 8_000
    r5 = aud.evaluate(_make_snapshot(
        status_seq=5, stereo_pair_id=5, cam0_seq=5, cam1_seq=5, cam0_ts=t0, cam1_ts=t1,
        enc_src="absent_in_protocol", enc_clk=None,
        aa_samples=[
            {"session_id": "dv-100-abc", "rx_ts_us": t1 - 2_000, "encoder_sample_ts_us": None, "rx_seq": 1, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
            {"session_id": "dv-100-abc", "rx_ts_us": t0 + 2_000, "encoder_sample_ts_us": None, "rx_seq": 2, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
        ],
    ))
    assert not r5.alignable and "ENCODER_SAMPLE_TS_ABSENT" in r5.reasons and r5.candidate_yaw_deg is None

    # N6. Angle history does not cover both exposures (single sample) -> 不可对齐
    r6 = aud.evaluate(_make_snapshot(
        status_seq=6, stereo_pair_id=6, cam0_seq=6, cam1_seq=6, cam0_ts=t0, cam1_ts=t1,
        aa_samples=[{"session_id": "dv-100-abc", "rx_ts_us": t0 - 3_000, "encoder_sample_ts_us": t0 - 4_000, "rx_seq": 3, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True}],
    ))
    assert not r6.alignable and "ANGLE_COVERAGE_INSUFFICIENT" in r6.reasons and r6.candidate_yaw_deg is None

    # N7. Angle bracket sample gap too large (> 45 ms) -> 不可对齐
    r7 = aud.evaluate(_make_snapshot(
        status_seq=7, stereo_pair_id=7, cam0_seq=7, cam1_seq=7, cam0_ts=t0, cam1_ts=t1, eval_ts=t0 + 25_000,
        aa_samples=[
            {"session_id": "dv-100-abc", "rx_ts_us": t1 - 25_000, "encoder_sample_ts_us": t1 - 30_000, "rx_seq": 4, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
            {"session_id": "dv-100-abc", "rx_ts_us": t0 + 22_000, "encoder_sample_ts_us": t0 + 20_000, "rx_seq": 5, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
        ],
    ))
    assert not r7.alignable and "ANGLE_SAMPLE_GAP_EXCEEDED" in r7.reasons and r7.candidate_yaw_deg is None

    # N8. status_seq increments while held=True -> 不可对齐
    r8 = aud.evaluate(_make_snapshot(status_seq=8, stereo_pair_id=7, cam0_seq=7, cam1_seq=7, pair_fresh=False, held=True))
    assert not r8.alignable and "FRAME_HELD_NOT_FRESH" in r8.reasons and r8.candidate_yaw_deg is None

    # N9. Duplicate sensor frame pair -> 不可对齐
    r9 = aud.evaluate(_make_snapshot(status_seq=9, stereo_pair_id=7, cam0_seq=7, cam1_seq=7, pair_fresh=True, held=False))
    assert not r9.alignable and "DUPLICATE_STEREO_PAIR" in r9.reasons and r9.candidate_yaw_deg is None

    # N10. Restart to new session_id with old session_id samples -> 不可对齐
    r10 = aud.evaluate(_make_snapshot(
        session_id="dv-200-new", status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1, cam0_ts=t0, cam1_ts=t1,
        aa_samples=[
            {"session_id": "dv-100-abc", "rx_ts_us": t1 - 2_000, "encoder_sample_ts_us": t1 - 4_000, "rx_seq": 10, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
            {"session_id": "dv-100-abc", "rx_ts_us": t0 + 6_000, "encoder_sample_ts_us": t0 + 4_000, "rx_seq": 11, "act_yaw_deg": 10.0, "act_pitch_deg": 18.0, "link_ok": True},
        ],
    ))
    assert not r10.alignable and r10.restarted_from_session == "dv-100-abc"
    assert "ANGLE_CROSS_SESSION_CONTAMINATION" in r10.reasons and r10.candidate_yaw_deg is None

    # N11. Template-filled point (source=2) -> 不可对齐
    r11 = aud.evaluate(_make_snapshot(
        session_id="dv-200-new", status_seq=2, stereo_pair_id=2, cam0_seq=2, cam1_seq=2, p6_source=2,
    ))
    assert not r11.alignable and "NOT_STEREO_OBS" in r11.reasons and r11.candidate_yaw_deg is None


def test_positive_synthetic_fixture_marked_synthetic_only():
    """Explicitly opt-in test_mode=True synthetic fixture (NOT formal, NOT hardware alignment)."""
    aud = TelemetrySnapshotAuditor(TelemetryAuditConfig(target_key="P6", test_mode=True))
    r_pos = aud.evaluate(_make_snapshot(session_id="dv-syn", status_seq=1, stereo_pair_id=1, cam0_seq=1, cam1_seq=1))
    assert r_pos.alignable is True and r_pos.verdict_cn == "可对齐"
    assert r_pos.is_synthetic is True and r_pos.candidate_kind == "synthetic"
    assert r_pos.signed_sync_delta_ms == pytest.approx(8.0, abs=1e-3)
    assert r_pos.candidate_yaw_deg is not None and r_pos.candidate_pitch_deg is not None

    # Negative signed delta (cam0 < cam1 by -6.5 ms) without unsigned underflow
    t_c0 = 5_000_000_040_000
    t_c1 = t_c0 + 6_500
    r_neg = aud.evaluate(_make_snapshot(
        session_id="dv-syn", status_seq=2, stereo_pair_id=2, cam0_seq=2, cam1_seq=2, cam0_ts=t_c0, cam1_ts=t_c1,
    ))
    assert r_neg.alignable is True and r_neg.is_synthetic is True and r_neg.candidate_kind == "synthetic"
    assert r_neg.signed_sync_delta_ms == pytest.approx(-6.5, abs=1e-3)
