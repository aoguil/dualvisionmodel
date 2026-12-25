"""Offline unit & integration tests for 100% board-side /api/virtual-spot/* computation & zero-light follow."""
from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dualvision.virtual_spot_html import (
    fetch_board_virtual_spot_state,
    proxy_board_virtual_spot_follow,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_DAEMON = REPO_ROOT / "artifacts" / "edge_build" / "host" / "dualvisiond"
CALIB_DVSC = REPO_ROOT / "captures" / "stereo.dvsc"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=0.5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"Daemon did not become healthy at {base_url}")


@pytest.fixture()
def built_host_daemon() -> Path:
    if not HOST_DAEMON.is_file():
        subprocess.run(["make", "-C", str(REPO_ROOT / "edge"), "host"], check=True)
    assert HOST_DAEMON.is_file()
    return HOST_DAEMON


def test_board_virtual_spot_state_and_follow_api_mock(built_host_daemon: Path) -> None:
    """Board dualvisiond serves 100% board-computed /api/virtual-spot/state & follow API."""
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(built_host_daemon),
            "--mock-mode",
            "--calib",
            str(CALIB_DVSC),
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_health(base)
        time.sleep(0.25)

        st = fetch_board_virtual_spot_state(base)
        assert st is not None
        assert st["ok"] is True
        assert st["compute_owner"] == "board"
        assert len(st["triangles"]) == 34
        assert len(st["cam0_uv"]) == 25
        assert len(st["cam1_uv"]) == 25
        assert len(st["points_3d"]) == 25
        assert st["calib"]["baseline_mm"] == pytest.approx(55.395, abs=0.5)

        fd = st["stereo_face_distance"]
        assert fd["valid_face_points"] >= 15
        assert 500.0 <= fd["face_z_mm"] <= 600.0
        assert fd["p6_z_mm"] is not None
        assert fd["p12_z_mm"] is not None

        vs = st["virtual_spot"]
        assert vs["ray_origin_cam0_mm"] == [27.5, 3.1, -2.4]
        assert vs["ray_dir_cam0"] == [0.0, 0.0, 1.0]
        assert vs["ray_ref_cam0_uv"] is not None
        assert vs["ray_ref_cam1_uv"] is not None
        assert vs["ok"] is True
        assert vs["status"] == "OK"
        assert vs["spot_cam0_uv"] is not None
        assert vs["spot_cam1_uv"] is not None

        fl = st["follow"]
        assert fl["active"] is False
        assert fl["state"] == "IDLE"
        assert fl["target_idx"] == 6
        assert fl["zero_light_enforced"] is True

        # Switch target to P12
        res_tgt = proxy_board_virtual_spot_follow(base, "target", {"target_idx": 12})
        assert res_tgt is not None
        code, body = res_tgt
        assert code == 200
        assert body["target_idx"] == 12
        assert "P12" in body["target_label"]

        # Reject invalid target index (e.g. eye P0)
        res_bad = proxy_board_virtual_spot_follow(base, "target", {"target_idx": 0})
        assert res_bad is not None
        assert res_bad[0] == 400

        # Start in mock mode (no UART attached) -> reports ERROR clearly, zero light enforced
        res_start = proxy_board_virtual_spot_follow(base, "start", {"target_idx": 12})
        assert res_start is not None
        assert res_start[0] == 200
        time.sleep(0.15)
        st2 = fetch_board_virtual_spot_state(base)
        assert st2 is not None
        assert st2["follow"]["active"] is True
        assert st2["follow"]["state"] == "ERROR"
        assert st2["follow"]["zero_light_enforced"] is True
        assert "UART" in (st2["follow"]["last_error"] or "")

        # Stop immediately returns to IDLE
        res_stop = proxy_board_virtual_spot_follow(base, "stop", {})
        assert res_stop is not None
        assert res_stop[0] == 200
        assert res_stop[1]["active"] is False
        assert res_stop[1]["state"] == "IDLE"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_board_virtual_spot_follow_forbidden_in_voa_preview_readonly(built_host_daemon: Path) -> None:
    """Read-only --voa-preview mode must reject POST /api/virtual-spot/follow/* with 403."""
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(built_host_daemon),
            "--mock-mode",
            "--calib",
            str(CALIB_DVSC),
            "--voa-preview",
            "--voa-preview-cad-v56",
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_health(base)
        time.sleep(0.2)
        res = proxy_board_virtual_spot_follow(base, "start", {"target_idx": 6})
        assert res is not None
        assert res[0] == 403
        assert res[1]["ok"] is False
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_c99_virtual_spot_follower_zero_light_and_mono_fallback(tmp_path: Path) -> None:
    """Compile and run a direct C99 test harness against virtual_spot.c + voa_shadow.c.

    Verifies:
    - Exact stereo_3d aiming step matches virtual_spot_follow.py
    - Hardcoded zero-light invariant (red_on=false, ir_on=false, red_ma=0, ir_ma=0)
    - Seamless mono_depth_hold fallback when 3D drops but cam0_uv is fresh
    - Immediate zero-light motor-off release on stop
    """
    harness_c = tmp_path / "test_vspot_harness.c"
    harness_bin = tmp_path / "test_vspot_harness"
    harness_c.write_text(
        r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dualvisiond/virtual_spot.h"

/* Stub aa55_set_manual & aa55_set_manual_tx_diag capturing every command written by dv_vspot_follow_* */
static int g_calls = 0;
static aa55_manual_cmd_t g_last;
static aa55_manual_tx_diag_fn g_tx_cb = NULL;
static void *g_tx_ctx = NULL;
static bool g_lookup_ok = false;
static double g_lookup_pitch = 20.0;
static uint64_t g_lookup_ts = 0u;

bool aa55_lookup_attitude_at(const aa55_link *l,
                             uint64_t query_ts_us,
                             uint64_t max_interp_gap_us,
                             uint64_t max_stale_us,
                             double *out_yaw_deg,
                             double *out_pitch_deg,
                             uint64_t *out_ref_ts_us) {
    (void)l; (void)query_ts_us; (void)max_interp_gap_us; (void)max_stale_us;
    if (!g_lookup_ok) return false;
    if (out_yaw_deg) *out_yaw_deg = 0.0;
    if (out_pitch_deg) *out_pitch_deg = g_lookup_pitch;
    if (out_ref_ts_us) *out_ref_ts_us = g_lookup_ts ? g_lookup_ts : query_ts_us;
    return true;
}

void aa55_set_manual_tx_diag(aa55_link *l, aa55_manual_tx_diag_fn cb, void *user_ctx) {
    (void)l;
    g_tx_cb = cb;
    g_tx_ctx = user_ctx;
}

void aa55_set_manual(aa55_link *l, const aa55_manual_cmd_t *cmd) {
    (void)l;
    g_calls++;
    if (cmd) g_last = *cmd;
    else memset(&g_last, 0, sizeof(g_last));
}

int main(void) {
    dv_vspot_follower_t f;
    dv_vspot_follow_init(&f, NULL);

    /* Non-null sentinel pointer (stub never dereferences it) */
    aa55_link *fake_aa = (aa55_link *)(uintptr_t)0x1234;

    nir25_calibration_t cal;
    memset(&cal, 0, sizeof(cal));
    cal.K0[0] = 2650.0; cal.K0[4] = 2650.0; cal.K0[2] = 1920.0; cal.K0[5] = 1080.0; cal.K0[8] = 1.0;
    cal.K1[0] = 2050.0; cal.K1[4] = 2050.0; cal.K1[2] = 960.0;  cal.K1[5] = 540.0;  cal.K1[8] = 1.0;
    cal.R[0] = 1.0; cal.R[4] = 1.0; cal.R[8] = 1.0;
    cal.T_mm[0] = -55.4;

    dv_status_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));
    snap.aa55.link_ok = true;
    snap.aa55.act_yaw_deg = 0.0;
    snap.aa55.act_pitch_deg = 20.0;
    snap.cam0_face_ok = true;
    snap.nir25.points[6].source = NIR25_SOURCE_TRIANGULATED;
    snap.nir25.points[6].xyz_cam0_mm[0] = 77.5;  /* +50 mm right of ray origin 27.5 */
    snap.nir25.points[6].xyz_cam0_mm[1] = -46.9; /* +50 mm above ray origin 3.1 */
    snap.nir25.points[6].xyz_cam0_mm[2] = 497.6; /* dz = 500.0 mm */
    snap.cam0_uv[6][0] = 2330.0;
    snap.cam0_uv[6][1] = 830.0;

    /* Disarmed: must not send any command */
    dv_vspot_follow_step(&f, &snap, &cal, 1000000u, fake_aa);
    assert(g_calls == 0);

    /* Reject eye index 0, accept P6 */
    assert(!dv_vspot_follow_start(&f, 0, NULL));
    assert(dv_vspot_follow_start(&f, 6, NULL));

    /* Stereo 3D step: atan2(50, 500) = 5.71 deg right and up */
    dv_vspot_follow_step(&f, &snap, &cal, 1000000u, fake_aa);
    assert(g_calls == 1);
    assert(g_last.active == true);
    assert(g_last.motor_on == true);
    assert(g_last.red_on == false && g_last.ir_on == false);
    assert(g_last.red_ma == 0 && g_last.ir_ma == 0);
    assert(fabs(g_last.yaw_deg - 5.71) < 0.05);
    assert(fabs(g_last.pitch_deg - 25.71) < 0.05);

    dv_vspot_follow_status_t st;
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "TRACKING") == 0);
    assert(strcmp(st.target_source, "stereo_3d") == 0);
    assert(st.zero_light_enforced == true);

    /* Drop stereo 3D -> mono_depth_hold fallback using cam0_uv + recent stereo Z:
     * Transient dropout (<150 ms) holds previous triangulated Pitch (25.71);
     * sustained telephoto loss (>=150 ms) rescues Pitch smoothly (capped at +/-4 deg/step). */
    snap.nir25.points[6].source = NIR25_SOURCE_MISSING;
    snap.cam0_uv[6][1] = 400.0; /* Huge artificial vertical shift in mono UV */
    dv_vspot_follow_step(&f, &snap, &cal, 1050000u, fake_aa);
    assert(g_calls == 2);
    assert(g_last.red_on == false && g_last.ir_on == false && g_last.red_ma == 0 && g_last.ir_ma == 0);
    assert(fabs(g_last.pitch_deg - 25.71) < 0.05);
    dv_vspot_follow_step(&f, &snap, &cal, 1500000u, fake_aa);
    assert(g_calls == 3);
    assert(fabs(g_last.pitch_deg - 24.0) < 0.05); /* 20.0 + min(+4.0, err) */
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.target_source, "mono_depth_hold") == 0);

    /* Time-aligned attitude lookup: act_pitch moved to 22.0 but camera midpoint was at 18.0 */
    snap.nir25.points[6].source = NIR25_SOURCE_TRIANGULATED;
    snap.aa55.act_pitch_deg = 22.0;
    snap.cam0_ts.normalized_ts_us = 1990000u;
    snap.cam1_ts.normalized_ts_us = 1970000u;
    g_lookup_ok = true;
    g_lookup_pitch = 18.0;
    g_lookup_ts = 1980000u;
    dv_vspot_follow_step(&f, &snap, &cal, 2000000u, fake_aa);
    assert(g_calls == 4);
    assert(fabs(g_last.pitch_deg - 23.71) < 0.05);

    /* Lost target: 0..3.5s stays HOLDING, then enters PATROL */
    snap.nir25.points[6].source = NIR25_SOURCE_MISSING;
    snap.cam0_face_ok = false;
    dv_vspot_follow_step(&f, &snap, &cal, 3000000u, fake_aa);
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "HOLDING") == 0);
    dv_vspot_follow_step(&f, &snap, &cal, 6000000u, fake_aa); /* +3.0s still HOLDING */
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "HOLDING") == 0);

    /* At +3.5s lost -> PATROL starts (since last_err_pitch was +5.71 > +3 deg, exit hint
     * selects high layer 40 deg and +1 right sweep); step 0.1s later -> Yaw sweeps right
     * and Pitch moves toward 40 deg. */
    dv_vspot_follow_step(&f, &snap, &cal, 6500000u, fake_aa);
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "PATROL") == 0);
    double yaw_p0 = g_last.yaw_deg;
    double pitch_p0 = g_last.pitch_deg;
    dv_vspot_follow_step(&f, &snap, &cal, 6600000u, fake_aa);
    assert(g_last.yaw_deg > yaw_p0 + 1.0);
    assert(fabs(g_last.pitch_deg - 40.0) < fabs(pitch_p0 - 40.0));
    assert(g_last.red_on == false && g_last.ir_on == false && g_last.red_ma == 0 && g_last.ir_ma == 0);

    /* Face reappears to the LEFT (-50 mm) and LOW (+50 mm below ray origin) -> exit left/low */
    snap.nir25.points[6].source = NIR25_SOURCE_TRIANGULATED;
    snap.nir25.points[6].xyz_cam0_mm[0] = -22.5; /* -50 mm left of 27.5 */
    snap.nir25.points[6].xyz_cam0_mm[1] = 53.1;  /* -50 mm below 3.1 */
    snap.cam0_face_ok = true;
    dv_vspot_follow_step(&f, &snap, &cal, 6700000u, fake_aa);
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "TRACKING") == 0);

    /* Lost again -> 3.5s hold -> PATROL sweeps LEFT (-1) and LOW layer (16 deg) */
    snap.nir25.points[6].source = NIR25_SOURCE_MISSING;
    snap.cam0_face_ok = false;
    dv_vspot_follow_step(&f, &snap, &cal, 7000000u, fake_aa);  /* lost_since = 7.0s */
    dv_vspot_follow_step(&f, &snap, &cal, 10500000u, fake_aa); /* +3.5s -> PATROL */
    dv_vspot_follow_get_status(&f, &st);
    assert(strcmp(st.state, "PATROL") == 0);
    double yaw_l0 = g_last.yaw_deg;
    dv_vspot_follow_step(&f, &snap, &cal, 10600000u, fake_aa);
    assert(g_last.yaw_deg < yaw_l0 - 1.0);
    assert(strcmp(st.target_source, "patrol_low") == 0);
    /* Must NOT stop at 10s; keeps sweeping until 1 full [-140,+140] round trip finishes,
     * while Pitch continuously nods between [15, 45] deg. */
    uint64_t t_pat = 10600000u;
    double min_p = 999.0, max_p = -999.0;
    int pitch_flips = 0;
    bool prev_high = false;
    for (int k = 0; k < 420; ++k) {
        t_pat += 100000u; /* +0.1s per step (max 42s at 20 deg/s) */
        dv_vspot_follow_step(&f, &snap, &cal, t_pat, fake_aa);
        dv_vspot_follow_get_status(&f, &st);
        if (strcmp(st.state, "PATROL") == 0) {
            if (g_last.pitch_deg < min_p) min_p = g_last.pitch_deg;
            if (g_last.pitch_deg > max_p) max_p = g_last.pitch_deg;
            bool is_high = (strcmp(st.target_source, "patrol_high") == 0);
            if (k > 0 && is_high != prev_high) pitch_flips++;
            prev_high = is_high;
        }
        if (k == 100) {
            /* At +10s of patrol, still actively patrolling (no premature 10s cutoff) */
            assert(strcmp(st.state, "PATROL") == 0);
        }
        if (strcmp(st.state, "IDLE") == 0) break;
    }
    assert(min_p <= 15.1 && max_p >= 44.9 && pitch_flips >= 6);
    assert(st.active == false && strcmp(st.state, "IDLE") == 0);
    assert(strcmp(st.last_error, "patrol_roundtrip_done") == 0);
    assert(g_last.active == false && g_last.motor_on == false);
    assert(g_last.red_on == false && g_last.ir_on == false && g_last.red_ma == 0 && g_last.ir_ma == 0);

    /* Re-start and verify manual stop still releases motor with zero light */
    assert(dv_vspot_follow_start(&f, 6, NULL));
    dv_vspot_follow_stop(&f, fake_aa, &st);
    assert(g_last.active == false && g_last.motor_on == false);
    assert(g_last.red_on == false && g_last.ir_on == false && g_last.red_ma == 0 && g_last.ir_ma == 0);
    assert(st.active == false && strcmp(st.state, "IDLE") == 0);

    dv_vspot_follow_destroy(&f, fake_aa);
    printf("OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(REPO_ROOT / "edge"),
            "-pthread",
            str(harness_c),
            str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
            "-lm",
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    out = subprocess.run([str(harness_bin)], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "OK"


def test_c99_pitch_diag_correlation_sources_and_capacity_cap(tmp_path: Path) -> None:
    """Verify opt-in Pitch diagnostic logger correlates calc_seq -> quantized UART TX,
    distinguishes triangulated / template_filled / mono_depth_hold / missing, marks unsent
    commands explicitly, and enforces the record capacity cap."""
    jsonl_path = tmp_path / "pitch_diag.jsonl"
    harness_c = tmp_path / "test_pitch_diag_harness.c"
    harness_bin = tmp_path / "test_pitch_diag_harness"
    harness_c.write_text(
        r"""
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "dualvisiond/virtual_spot.h"

static aa55_manual_cmd_t g_pending;
static bool g_has_pending = false;
static bool g_sent_current = false;
static aa55_manual_tx_diag_fn g_cb = NULL;
static void *g_ctx = NULL;

bool aa55_lookup_attitude_at(const aa55_link *l,
                             uint64_t query_ts_us,
                             uint64_t max_interp_gap_us,
                             uint64_t max_stale_us,
                             double *out_yaw_deg,
                             double *out_pitch_deg,
                             uint64_t *out_ref_ts_us) {
    (void)l; (void)query_ts_us; (void)max_interp_gap_us; (void)max_stale_us;
    if (out_yaw_deg) *out_yaw_deg = 0.0;
    if (out_pitch_deg) *out_pitch_deg = 20.0;
    if (out_ref_ts_us) *out_ref_ts_us = 1005000u;
    return true;
}

void aa55_set_manual_tx_diag(aa55_link *l, aa55_manual_tx_diag_fn cb, void *user_ctx) {
    (void)l;
    g_cb = cb;
    g_ctx = user_ctx;
}

void aa55_set_manual(aa55_link *l, const aa55_manual_cmd_t *cmd) {
    (void)l;
    if (g_cb && g_has_pending && g_pending.active && g_pending.diag_seq > 0u && !g_sent_current) {
        g_cb(g_pending.diag_seq, false, 0, 999999u,
             (!cmd || !cmd->active) ? "disarmed_before_tx" : "overwritten_before_tx", g_ctx);
    }
    if (!cmd || !cmd->active) {
        memset(&g_pending, 0, sizeof(g_pending));
        g_has_pending = false;
        g_sent_current = false;
    } else {
        g_pending = *cmd;
        g_has_pending = true;
        g_sent_current = false;
    }
}

static void sim_uart_tx(uint64_t tx_ts_us) {
    assert(g_has_pending && g_pending.active);
    int16_t px10 = (int16_t)lround(g_pending.pitch_deg * 10.0);
    if (g_cb && g_pending.diag_seq > 0u) {
        g_cb(g_pending.diag_seq, true, px10, tx_ts_us, NULL, g_ctx);
    }
    g_sent_current = true;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    dv_vspot_follower_t f;
    dv_vspot_follow_init(&f, NULL);
    dv_vspot_pitch_diag_t diag;
    assert(dv_vspot_pitch_diag_init(&diag, argv[1], 4u)); /* Strict cap = 4 records */

    aa55_link *fake_aa = (aa55_link *)(uintptr_t)0x1234;
    dv_vspot_pitch_diag_attach(&f, &diag, fake_aa);
    assert(dv_vspot_follow_start(&f, 6, NULL));

    nir25_calibration_t cal;
    memset(&cal, 0, sizeof(cal));
    cal.K0[0] = 2650.0; cal.K0[4] = 2650.0; cal.K0[2] = 1920.0; cal.K0[5] = 1080.0; cal.K0[8] = 1.0;

    dv_status_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));
    snap.aa55.link_ok = true;
    snap.aa55.act_pitch_deg = 20.0;
    snap.aa55.status_ts_us = 1005000u;
    snap.cam0_face_ok = true;
    snap.cam0_ts.ts_source = (uint8_t)DV_TS_SRC_DQBUF_FALLBACK;
    snap.cam0_ts.ts_replaced = true;
    snap.cam0_ts.normalized_ts_us = 950000u;
    snap.cam1_ts.ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_SOE;
    snap.cam1_ts.normalized_ts_us = 960000u;

    /* Record 1: real triangulated P6, sent over UART */
    snap.stereo_pair_id = 101u;
    snap.seq = 201u;
    snap.nir25.points[6].source = NIR25_SOURCE_TRIANGULATED;
    snap.nir25.points[6].xyz_cam0_mm[0] = 27.5;
    snap.nir25.points[6].xyz_cam0_mm[1] = -46.9;
    snap.nir25.points[6].xyz_cam0_mm[2] = 497.6;
    snap.cam0_uv[6][0] = 1920.0;
    snap.cam0_uv[6][1] = 800.0;
    dv_vspot_follow_step(&f, &snap, &cal, 1010000u, fake_aa);
    sim_uart_tx(1025000u);

    /* Record 2: template_filled P6, overwritten before UART TX */
    snap.stereo_pair_id = 102u;
    snap.seq = 202u;
    snap.nir25.points[6].source = NIR25_SOURCE_TEMPLATE_FILLED;
    snap.nir25.points[6].xyz_cam0_mm[1] = -20.0;
    dv_vspot_follow_step(&f, &snap, &cal, 1043000u, fake_aa);

    /* Record 3: missing 3D -> mono_depth_hold, sent over UART */
    snap.stereo_pair_id = 103u;
    snap.seq = 203u;
    snap.nir25.points[6].source = NIR25_SOURCE_MISSING;
    dv_vspot_follow_step(&f, &snap, &cal, 1076000u, fake_aa);
    sim_uart_tx(1090000u);

    /* Record 4: link_down -> not sent */
    snap.stereo_pair_id = 104u;
    snap.seq = 204u;
    snap.aa55.link_ok = false;
    dv_vspot_follow_step(&f, &snap, &cal, 1109000u, fake_aa);

    /* Record 5: exceeds cap=4 -> must be dropped cleanly without crash */
    snap.stereo_pair_id = 105u;
    snap.seq = 205u;
    dv_vspot_follow_step(&f, &snap, &cal, 1142000u, fake_aa);

    dv_vspot_follow_destroy(&f, fake_aa);
    assert(dv_vspot_pitch_diag_flush_and_destroy(&diag));
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(REPO_ROOT / "edge"),
            "-pthread",
            str(harness_c),
            str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
            "-lm",
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    subprocess.run([str(harness_bin), str(jsonl_path)], check=True)
    recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 4  # Capacity cap strictly enforced

    # Record 1: triangulated + sent
    r1 = recs[0]
    assert r1["calc_seq"] == 1 and r1["stereo_pair_id"] == 101
    assert r1["p6_source"] == "triangulated" and r1["p6_raw_source"] == 1
    assert r1["cam0_ts_source"] == "dqbuf_fallback" and r1["cam0_ts_replaced"] is True
    assert r1["cam1_ts_source"] == "v4l2_monotonic_soe"
    assert r1["err_pitch_deg"] == pytest.approx(5.71, abs=0.05)
    assert r1["base_act_pitch_deg"] == pytest.approx(20.0)
    assert r1["base_act_rx_ts_us"] == 1005000
    assert r1["calc_pitch_deg"] == pytest.approx(25.71, abs=0.05)
    assert r1["uart_sent"] is True
    assert r1["uart_pitch_x10"] == 257 and r1["uart_pitch_deg"] == pytest.approx(25.7)
    assert r1["uart_tx_ts_us"] == 1025000
    assert r1["not_sent_reason"] is None

    # Record 2: template_filled + overwritten before TX
    r2 = recs[1]
    assert r2["calc_seq"] == 2 and r2["p6_source"] == "template_filled"
    assert r2["uart_sent"] is False
    assert r2["not_sent_reason"] == "overwritten_before_tx"

    # Record 3: mono_depth_hold + sent
    r3 = recs[2]
    assert r3["calc_seq"] == 3 and r3["p6_source"] == "mono_depth_hold"
    assert r3["uart_sent"] is True and r3["uart_tx_ts_us"] == 1090000

    # Record 4: link_down + not sent
    r4 = recs[3]
    assert r4["calc_seq"] == 4 and r4["uart_sent"] is False
    assert r4["not_sent_reason"] == "link_down"


def test_vspot_pitch_diag_cli_opt_in_and_bounded_mock(built_host_daemon: Path, tmp_path: Path) -> None:
    """CLI --vspot-pitch-diag writes bounded numeric-only JSONL on clean shutdown."""
    diag_file = tmp_path / "cli_pitch_diag.jsonl"
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(built_host_daemon),
            "--mock-mode",
            "--calib",
            str(CALIB_DVSC),
            "--vspot-pitch-diag",
            str(diag_file),
            "--vspot-pitch-diag-max",
            "5",
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_health(base)
        res = proxy_board_virtual_spot_follow(base, "start", {"target_idx": 6})
        assert res is not None and res[0] == 200
        time.sleep(0.35)
    finally:
        proc.terminate()
        proc.wait(timeout=4)

    assert diag_file.is_file()
    recs = [json.loads(ln) for ln in diag_file.read_text(encoding="utf-8").splitlines()]
    assert 1 <= len(recs) <= 5
    for r in recs:
        assert r["uart_sent"] is False
        assert r["not_sent_reason"] == "uart_not_attached"
        assert "cam0_jpeg_b64" not in r and "image" not in r
        assert "stereo_pair_id" in r and "p6_source" in r and "cam0_ts_source" in r


def test_pty_real_aa55_calc_seq_three_cases_and_stop_race(tmp_path: Path) -> None:
    """Real POSIX PTY + real aa55_follow.c + real virtual_spot.c (ZERO stubs).

    Verifies:
    1. Exact calc_seq correlation against actual 16-byte AA55 frames written to the PTY
       (note: write() success proves bytes entered serial port, NOT STM32 execution).
    2. Log cleanly distinguishes 3 cases:
       - calc_seq=1: sent (uart_sent=true, uart_pitch_x10 matches exact wire frame)
       - calc_seq=2: overwritten before TX (uart_sent=false, not_sent_reason=overwritten_before_tx)
       - calc_seq=3: disarmed before TX (uart_sent=false, not_sent_reason=disarmed_before_tx)
    3. Multi-threaded stop-vs-in-flight stress (compiled with ThreadSanitizer):
       after dv_vspot_follow_stop() returns, ZERO in-flight calculations can write an active
       START follow frame to the PTY.
    """
    jsonl_path = tmp_path / "pty_three_cases.jsonl"
    harness_c = tmp_path / "test_pty_aa55_vspot.c"
    harness_bin = tmp_path / "test_pty_aa55_vspot"
    harness_tsan_bin = tmp_path / "test_pty_aa55_vspot_tsan"
    harness_c.write_text(
        r"""
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif

#include "dualvisiond/aa55_follow.h"
#include "dualvisiond/virtual_spot.h"

static uint64_t mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000) + (uint64_t)(ts.tv_nsec / 1000L);
}

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

static uint8_t crc8(const uint8_t *p, int n) {
    uint8_t c = 0;
    while (n--) {
        c ^= *p++;
        for (int i = 0; i < 8; ++i) c = (uint8_t)((c << 1) ^ ((c & 0x80) ? 0x07 : 0));
    }
    return c;
}

typedef struct wire_frame {
    uint64_t rx_ts_us;
    uint8_t len_field;
    int16_t pitch_x10;
    int16_t yaw_x10;
    uint8_t ctl;
    uint16_t red_ma;
    uint16_t ir_ma;
} wire_frame_t;

#define MAX_WIRE_FRAMES 4096

typedef struct peer_state {
    int master_fd;
    pthread_mutex_t mu;
    bool stop;
    int16_t act_yaw_x10;
    int16_t act_pitch_x10;
    wire_frame_t frames[MAX_WIRE_FRAMES];
    size_t count;
    size_t start_frames_seen;
} peer_state_t;

static void send_status_reply(int fd, int16_t yaw_x10, int16_t pitch_x10) {
    uint8_t r[13] = {0xAA, 0x55, 0x81, 0x08, 0};
    r[4] = (uint8_t)((uint16_t)yaw_x10 & 0xFFu);
    r[5] = (uint8_t)(((uint16_t)yaw_x10 >> 8) & 0xFFu);
    r[6] = (uint8_t)((uint16_t)pitch_x10 & 0xFFu);
    r[7] = (uint8_t)(((uint16_t)pitch_x10 >> 8) & 0xFFu);
    /* RED_mA_act = 0, IR_mA_act = 0 */
    r[12] = crc8(r, 12);
    ssize_t wr = write(fd, r, sizeof(r));
    (void)wr;
}

static void *peer_thread_main(void *arg) {
    peer_state_t *ps = (peer_state_t *)arg;
    uint8_t buf[512];
    size_t used = 0;
    for (;;) {
        pthread_mutex_lock(&ps->mu);
        bool stop = ps->stop;
        pthread_mutex_unlock(&ps->mu);
        if (stop) break;

        struct pollfd pfd = {ps->master_fd, POLLIN, 0};
        int pr = poll(&pfd, 1, 10);
        if (pr <= 0) continue;
        ssize_t n = read(ps->master_fd, buf + used, sizeof(buf) - used);
        if (n <= 0) continue;
        used += (size_t)n;
        while (used >= 5u) {
            if (buf[0] != 0xAA || buf[1] != 0x55 || buf[2] != 0x01 || (buf[3] != 7 && buf[3] != 11)) {
                memmove(buf, buf + 1, --used);
                continue;
            }
            size_t flen = (size_t)buf[3] + 5u;
            if (used < flen) break;
            if (crc8(buf, (int)flen - 1) != buf[flen - 1]) {
                memmove(buf, buf + 1, --used);
                continue;
            }
            wire_frame_t wf;
            memset(&wf, 0, sizeof(wf));
            wf.rx_ts_us = mono_us();
            wf.len_field = buf[3];
            wf.pitch_x10 = (int16_t)((uint16_t)buf[6] | ((uint16_t)buf[7] << 8));
            wf.yaw_x10 = (int16_t)((uint16_t)buf[8] | ((uint16_t)buf[9] << 8));
            wf.ctl = buf[10];
            if (buf[3] == 11) {
                wf.red_ma = (uint16_t)buf[11] | ((uint16_t)buf[12] << 8);
                wf.ir_ma = (uint16_t)buf[13] | ((uint16_t)buf[14] << 8);
            }
            int16_t ry, rp;
            pthread_mutex_lock(&ps->mu);
            if (ps->count < MAX_WIRE_FRAMES) {
                ps->frames[ps->count++] = wf;
            }
            if ((wf.ctl & 0x01u) != 0u) {
                ps->start_frames_seen++;
            }
            ry = ps->act_yaw_x10;
            rp = ps->act_pitch_x10;
            pthread_mutex_unlock(&ps->mu);

            send_status_reply(ps->master_fd, ry, rp);

            used -= flen;
            memmove(buf, buf + flen, used);
        }
    }
    return NULL;
}

static dv_status_snapshot_t make_snap(uint64_t pair_id, double err_up_deg, const dv_aa55_telemetry_t *tele) {
    dv_status_snapshot_t s;
    memset(&s, 0, sizeof(s));
    s.seq = pair_id;
    s.stereo_pair_id = pair_id;
    s.cam0_face_ok = true;
    s.cam1_face_ok = true;
    s.cam0_ts.ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_SOE;
    s.cam1_ts.ts_source = (uint8_t)DV_TS_SRC_V4L2_MONOTONIC_SOE;
    s.cam0_ts.normalized_ts_us = mono_us() - 10000u;
    s.cam1_ts.normalized_ts_us = s.cam0_ts.normalized_ts_us;
    s.aa55 = *tele;
    double dz = 500.0;
    s.nir25.points[6].source = NIR25_SOURCE_TRIANGULATED;
    s.nir25.points[6].xyz_cam0_mm[0] = 27.5;
    s.nir25.points[6].xyz_cam0_mm[1] = 3.1 - dz * tan(err_up_deg * (3.14159265358979323846 / 180.0));
    s.nir25.points[6].xyz_cam0_mm[2] = -2.4 + dz;
    return s;
}

typedef struct hammer_ctx {
    dv_vspot_follower_t *follower;
    aa55_link *aa;
    pthread_mutex_t mu;
    bool quit;
    int steps_run;
} hammer_ctx_t;

static void *hammer_thread_main(void *arg) {
    hammer_ctx_t *hc = (hammer_ctx_t *)arg;
    uint64_t pid = 1000u;
    for (;;) {
        pthread_mutex_lock(&hc->mu);
        bool q = hc->quit;
        pthread_mutex_unlock(&hc->mu);
        if (q) break;

        dv_aa55_telemetry_t tele;
        aa55_get_telemetry(hc->aa, &tele);
        dv_status_snapshot_t snap = make_snap(++pid, 6.0, &tele);
        dv_vspot_follow_step(hc->follower, &snap, NULL, mono_us(), hc->aa);
        pthread_mutex_lock(&hc->mu);
        hc->steps_run++;
        pthread_mutex_unlock(&hc->mu);
        struct timespec ts = {0, 500000L}; /* 0.5 ms */
        nanosleep(&ts, NULL);
    }
    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const char *mode = argv[1]; /* "three_cases" or "stop_race" */
    const char *jsonl_out = argv[2];

    int master_fd = -1, slave_fd = -1;
    char slave_name[128] = {0};
    assert(openpty(&master_fd, &slave_fd, slave_name, NULL, NULL) == 0);
    int flags = fcntl(master_fd, F_GETFL, 0);
    fcntl(master_fd, F_SETFL, flags | O_NONBLOCK);
    close(slave_fd);

    peer_state_t peer;
    memset(&peer, 0, sizeof(peer));
    peer.master_fd = master_fd;
    peer.act_yaw_x10 = 0;
    peer.act_pitch_x10 = 200; /* 20.0 deg */
    pthread_mutex_init(&peer.mu, NULL);
    pthread_t peer_th;
    assert(pthread_create(&peer_th, NULL, peer_thread_main, &peer) == 0);

    aa55_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.v12 = true;
    aa55_link *aa = aa55_start_configured(slave_name, NULL, opts);
    assert(aa != NULL);

    /* Wait for real AA55 link_ok over PTY */
    dv_aa55_telemetry_t tele;
    bool link_up = false;
    for (int i = 0; i < 60; ++i) {
        aa55_get_telemetry(aa, &tele);
        if (tele.link_ok) { link_up = true; break; }
        sleep_ms(10);
    }
    assert(link_up);

    dv_vspot_follower_t follower;
    dv_vspot_follow_init(&follower, NULL);

    if (strcmp(mode, "three_cases") == 0) {
        dv_vspot_pitch_diag_t diag;
        assert(dv_vspot_pitch_diag_init(&diag, jsonl_out, 64u));
        dv_vspot_pitch_diag_attach(&follower, &diag, aa);

        assert(dv_vspot_follow_start(&follower, 6, NULL));

        /* Case 1: Sent (err=+5.7 deg -> calc_pitch=25.70 -> wire pitch_x10=257) */
        aa55_get_telemetry(aa, &tele);
        dv_status_snapshot_t s1 = make_snap(101u, 5.7, &tele);
        dv_vspot_follow_step(&follower, &s1, NULL, mono_us(), aa);

        /* Wait until real aa55_follow thread writes Case 1 onto the PTY */
        bool saw_case1 = false;
        for (int i = 0; i < 100; ++i) {
            pthread_mutex_lock(&peer.mu);
            for (size_t k = 0; k < peer.count; ++k) {
                if ((peer.frames[k].ctl & 0x01u) && peer.frames[k].pitch_x10 == 257) {
                    saw_case1 = true;
                    assert(peer.frames[k].red_ma == 0 && peer.frames[k].ir_ma == 0);
                    assert((peer.frames[k].ctl & (0x02u | 0x04u)) == 0u);
                    break;
                }
            }
            pthread_mutex_unlock(&peer.mu);
            if (saw_case1) break;
            sleep_ms(2);
        }
        assert(saw_case1);

        /* Immediately inside the 33.3 ms inter-TX sleep window:
         * Case 2 (calc_seq=2, +8.3 deg -> 28.3 deg = 283) -> overwritten by Case 3
         * Case 3 (calc_seq=3, +9.9 deg -> 29.9 deg = 299) -> disarmed by stop() */
        aa55_get_telemetry(aa, &tele);
        dv_status_snapshot_t s2 = make_snap(102u, 8.3, &tele);
        dv_vspot_follow_step(&follower, &s2, NULL, mono_us(), aa);

        dv_status_snapshot_t s3 = make_snap(103u, 9.9, &tele);
        dv_vspot_follow_step(&follower, &s3, NULL, mono_us(), aa);

        dv_vspot_follow_stop(&follower, aa, NULL);
        uint64_t stop_done_us = mono_us();

        /* Let AA55 loop run 150 ms after stop to prove neither 283 nor 299 nor any START frame is sent */
        sleep_ms(150);

        pthread_mutex_lock(&peer.mu);
        for (size_t k = 0; k < peer.count; ++k) {
            const wire_frame_t *wf = &peer.frames[k];
            assert(wf->pitch_x10 != 283);
            assert(wf->pitch_x10 != 299);
            assert(wf->red_ma == 0 && wf->ir_ma == 0);
            if (wf->rx_ts_us > stop_done_us + 5000u) {
                assert((wf->ctl & 0x01u) == 0u);
            }
        }
        pthread_mutex_unlock(&peer.mu);

        dv_vspot_follow_destroy(&follower, aa);
        aa55_stop(aa);
        assert(dv_vspot_pitch_diag_flush_and_destroy(&diag));
    } else if (strcmp(mode, "stop_race") == 0) {
        hammer_ctx_t hc;
        memset(&hc, 0, sizeof(hc));
        hc.follower = &follower;
        hc.aa = aa;
        pthread_mutex_init(&hc.mu, NULL);
        pthread_t hth;
        assert(pthread_create(&hth, NULL, hammer_thread_main, &hc) == 0);

        for (int round = 0; round < 8; ++round) {
            assert(dv_vspot_follow_start(&follower, 6, NULL));
            sleep_ms(55); /* Let both hammer thread and AA55 TX thread actively write */
            dv_vspot_follow_stop(&follower, aa, NULL);
            uint64_t stop_done_us = mono_us();

            /* Hammer thread is STILL continuously calling dv_vspot_follow_step()! */
            sleep_ms(110);

            pthread_mutex_lock(&peer.mu);
            size_t bad_after_stop = 0;
            for (size_t k = 0; k < peer.count; ++k) {
                if (peer.frames[k].rx_ts_us > stop_done_us + 8000u &&
                    (peer.frames[k].ctl & 0x01u) != 0u) {
                    bad_after_stop++;
                }
            }
            /* Reset frame slice boundary by checking only frames from this window */
            peer.count = 0;
            pthread_mutex_unlock(&peer.mu);
            assert(bad_after_stop == 0u);
        }

        pthread_mutex_lock(&hc.mu);
        hc.quit = true;
        int total_steps = hc.steps_run;
        pthread_mutex_unlock(&hc.mu);
        pthread_join(hth, NULL);
        pthread_mutex_destroy(&hc.mu);
        assert(total_steps > 100);

        dv_vspot_follow_destroy(&follower, aa);
        aa55_stop(aa);
    }

    pthread_mutex_lock(&peer.mu);
    peer.stop = true;
    pthread_mutex_unlock(&peer.mu);
    pthread_join(peer_th, NULL);
    pthread_mutex_destroy(&peer.mu);
    close(master_fd);
    printf("OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    common_args = [
        "clang",
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(REPO_ROOT / "edge"),
        "-pthread",
        str(harness_c),
        str(REPO_ROOT / "edge" / "dualvisiond" / "aa55_follow.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
        "-lm",
    ]
    subprocess.run([*common_args, "-o", str(harness_bin)], check=True)
    subprocess.run([*common_args, "-fsanitize=thread", "-o", str(harness_tsan_bin)], check=True)

    # 1. Run 3-case real-PTY test and inspect JSONL
    out1 = subprocess.run([str(harness_bin), "three_cases", str(jsonl_path)], check=True, capture_output=True, text=True)
    assert out1.stdout.strip() == "OK"

    recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 3

    r_sent, r_over, r_disarm = recs
    assert r_sent["calc_seq"] == 1 and r_sent["stereo_pair_id"] == 101
    assert r_sent["uart_sent"] is True
    assert r_sent["uart_pitch_x10"] == 257
    assert r_sent["uart_pitch_deg"] == pytest.approx(25.7)
    assert r_sent["uart_tx_ts_us"] > 0
    assert r_sent["not_sent_reason"] is None

    assert r_over["calc_seq"] == 2 and r_over["stereo_pair_id"] == 102
    assert r_over["calc_pitch_deg"] == pytest.approx(28.3, abs=0.05)
    assert r_over["uart_sent"] is False
    assert r_over["uart_pitch_x10"] is None
    assert r_over["uart_tx_ts_us"] is None
    assert r_over["not_sent_reason"] == "overwritten_before_tx"

    assert r_disarm["calc_seq"] == 3 and r_disarm["stereo_pair_id"] == 103
    assert r_disarm["calc_pitch_deg"] == pytest.approx(29.9, abs=0.05)
    assert r_disarm["uart_sent"] is False
    assert r_disarm["uart_pitch_x10"] is None
    assert r_disarm["uart_tx_ts_us"] is None
    assert r_disarm["not_sent_reason"] == "disarmed_before_tx"

    # 2. Run multi-threaded stop-vs-in-flight race stress under ThreadSanitizer
    out2 = subprocess.run([str(harness_tsan_bin), "stop_race", str(tmp_path / "unused.jsonl")], check=True, capture_output=True, text=True)
    assert out2.stdout.strip() == "OK"


def test_http_vspot_shutdown_drains_pre_call_callback_no_uaf_no_hang(tmp_path: Path) -> None:
    """Deterministic concurrency regression: pause an HTTP worker AFTER grabbing vcb
    and BEFORE executing vcb, trigger shutdown concurrently, and verify under BOTH
    AddressSanitizer and ThreadSanitizer:
    - New follow requests arriving after shutdown begins are rejected (503)
    - Shutdown waits until the paused callback finishes before freeing follower & aa55
    - The paused callback never touches freed memory (heap magic + ASan)
    - Shutdown completes promptly without hanging
    """
    harness_c = tmp_path / "test_http_vspot_shutdown_race.c"
    asan_bin = tmp_path / "test_http_vspot_shutdown_asan"
    tsan_bin = tmp_path / "test_http_vspot_shutdown_tsan"
    harness_c.write_text(
        r"""
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <assert.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif

#include "dualvisiond/aa55_follow.h"
#include "dualvisiond/http_server.h"
#include "dualvisiond/virtual_spot.h"

#define CTX_MAGIC_LIVE 0x51A5E11Eu
#define CTX_MAGIC_DEAD 0xDEAD0000u

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

/* Pre-call barrier placed between grabbing vcb under srv->mu and invoking vcb() */
static pthread_mutex_t g_hook_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_hook_cv = PTHREAD_COND_INITIALIZER;
static bool g_hook_entered = false;
static bool g_hook_release = false;

void dv_http_test_vspot_pre_call_hook(void) {
    pthread_mutex_lock(&g_hook_mu);
    g_hook_entered = true;
    pthread_cond_broadcast(&g_hook_cv);
    while (!g_hook_release) {
        pthread_cond_wait(&g_hook_cv, &g_hook_mu);
    }
    pthread_mutex_unlock(&g_hook_mu);
}

typedef struct heap_cb_ctx {
    uint32_t magic;
    dv_vspot_follower_t *follower;
    aa55_link *aa;
    int cb_calls;
} heap_cb_ctx_t;

static pthread_mutex_t g_state_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_shutdown_finished = false;
static int g_cb_executed_count = 0;

static bool test_vspot_cb(const char *action, int target_idx,
                          dv_vspot_follow_status_t *out, void *user_ctx) {
    heap_cb_ctx_t *ctx = (heap_cb_ctx_t *)user_ctx;
    /* Any premature free triggers both this assertion AND AddressSanitizer heap-use-after-free. */
    assert(ctx != NULL);
    assert(ctx->magic == CTX_MAGIC_LIVE);
    assert(ctx->follower != NULL);
    assert(ctx->aa != NULL);

    bool ok = false;
    if (strcmp(action, "start") == 0) {
        ok = dv_vspot_follow_start(ctx->follower, target_idx, out);
    } else if (strcmp(action, "stop") == 0) {
        dv_vspot_follow_stop(ctx->follower, ctx->aa, out);
        ok = true;
    } else if (strcmp(action, "target") == 0) {
        ok = dv_vspot_follow_set_target(ctx->follower, target_idx, out);
    }
    /* Exercise aa55_link read to prove AA55 has not been stopped/freed yet. */
    dv_aa55_telemetry_t tele;
    aa55_get_telemetry(ctx->aa, &tele);
    assert(tele.enabled == true);

    ctx->cb_calls++;
    pthread_mutex_lock(&g_state_mu);
    g_cb_executed_count++;
    pthread_mutex_unlock(&g_state_mu);
    return ok;
}

static int http_post_vspot(int port, const char *path, const char *json_body) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);

    char req[512];
    int rn = snprintf(req, sizeof(req),
                      "POST %s HTTP/1.1\r\n"
                      "Host: 127.0.0.1:%d\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n%s",
                      path, port, strlen(json_body), json_body);
    assert(rn > 0 && (size_t)rn < sizeof(req));
    size_t sent = 0;
    while (sent < (size_t)rn) {
        ssize_t w = write(fd, req + sent, (size_t)rn - sent);
        assert(w > 0);
        sent += (size_t)w;
    }

    char resp[1024];
    size_t got = 0;
    for (;;) {
        ssize_t r = read(fd, resp + got, sizeof(resp) - 1u - got);
        if (r <= 0) break;
        got += (size_t)r;
        if (got >= sizeof(resp) - 1u) break;
    }
    resp[got] = '\0';
    close(fd);

    int status = 0;
    sscanf(resp, "HTTP/1.%*d %d", &status);
    return status;
}

typedef struct req1_args {
    int port;
    int status;
} req1_args_t;

static void *req1_thread_main(void *arg) {
    req1_args_t *a = (req1_args_t *)arg;
    a->status = http_post_vspot(a->port, "/api/virtual-spot/follow/start", "{\"target_idx\":6}");
    return NULL;
}

typedef struct shutdown_args {
    dv_http_server_t *srv;
    heap_cb_ctx_t *ctx;
} shutdown_args_t;

static void *shutdown_thread_main(void *arg) {
    shutdown_args_t *sa = (shutdown_args_t *)arg;
    /* Exact main.c cleanup sequence:
     * 1. Block new callbacks & wait for already-entered HTTP callbacks to finish.
     * 2. Destroy follower & stop/free aa55_link & free context. */
    dv_http_set_vspot_follow(sa->srv, NULL, NULL);
    dv_vspot_follow_destroy(sa->ctx->follower, sa->ctx->aa);
    aa55_stop(sa->ctx->aa);
    sa->ctx->magic = CTX_MAGIC_DEAD;
    free(sa->ctx->follower);
    free(sa->ctx);

    pthread_mutex_lock(&g_state_mu);
    g_shutdown_finished = true;
    pthread_mutex_unlock(&g_state_mu);
    return NULL;
}

int main(void) {
    int master_fd = -1, slave_fd = -1;
    char slave_name[128] = {0};
    assert(openpty(&master_fd, &slave_fd, slave_name, NULL, NULL) == 0);
    int fl = fcntl(master_fd, F_GETFL, 0);
    fcntl(master_fd, F_SETFL, fl | O_NONBLOCK);
    close(slave_fd);

    aa55_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.v12 = true;
    aa55_link *aa = aa55_start_configured(slave_name, NULL, opts);
    assert(aa != NULL);

    heap_cb_ctx_t *ctx = (heap_cb_ctx_t *)calloc(1, sizeof(heap_cb_ctx_t));
    assert(ctx != NULL);
    ctx->magic = CTX_MAGIC_LIVE;
    ctx->follower = (dv_vspot_follower_t *)calloc(1, sizeof(dv_vspot_follower_t));
    assert(ctx->follower != NULL);
    dv_vspot_follow_init(ctx->follower, NULL);
    ctx->aa = aa;

    dv_http_cfg_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    snprintf(hcfg.bind_host, sizeof(hcfg.bind_host), "127.0.0.1");
    hcfg.port = 0;
    dv_http_server_t *srv = dv_http_start(&hcfg);
    assert(srv != NULL);
    int port = dv_http_bound_port(srv);
    assert(port > 0);
    dv_http_set_vspot_follow(srv, test_vspot_cb, ctx);

    /* 1. Launch Request 1 and wait until Worker 1 has grabbed vcb & paused BEFORE executing it */
    req1_args_t r1 = {port, 0};
    pthread_t r1_th;
    assert(pthread_create(&r1_th, NULL, req1_thread_main, &r1) == 0);

    pthread_mutex_lock(&g_hook_mu);
    while (!g_hook_entered) {
        pthread_cond_wait(&g_hook_cv, &g_hook_mu);
    }
    pthread_mutex_unlock(&g_hook_mu);

    /* 2. Start concurrent shutdown while Worker 1 is parked right before calling vcb() */
    shutdown_args_t sa = {srv, ctx};
    pthread_t sd_th;
    assert(pthread_create(&sd_th, NULL, shutdown_thread_main, &sa) == 0);

    /* 3. Confirm shutdown gate immediately rejects new follow requests with 503 */
    int r2_status = 0;
    for (int i = 0; i < 50; ++i) {
        r2_status = http_post_vspot(port, "/api/virtual-spot/follow/start", "{\"target_idx\":12}");
        if (r2_status == 503) break;
        sleep_ms(5);
    }
    assert(r2_status == 503);

    /* 4. Confirm shutdown is still blocked waiting for parked Worker 1 (has NOT freed ctx/follower/aa) */
    sleep_ms(40);
    pthread_mutex_lock(&g_state_mu);
    bool finished_early = g_shutdown_finished;
    int calls_so_far = g_cb_executed_count;
    pthread_mutex_unlock(&g_state_mu);
    assert(!finished_early);
    assert(calls_so_far == 0);

    /* 5. Unblock Worker 1 -> it now executes vcb() on still-live follower & aa55 */
    pthread_mutex_lock(&g_hook_mu);
    g_hook_release = true;
    pthread_cond_broadcast(&g_hook_cv);
    pthread_mutex_unlock(&g_hook_mu);

    /* 6. Both Request 1 and Shutdown must complete cleanly without hang or UAF */
    pthread_join(r1_th, NULL);
    pthread_join(sd_th, NULL);
    assert(r1.status == 200);

    pthread_mutex_lock(&g_state_mu);
    assert(g_shutdown_finished == true);
    assert(g_cb_executed_count == 1);
    pthread_mutex_unlock(&g_state_mu);

    dv_http_stop(srv);
    close(master_fd);
    printf("OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    common_args = [
        "clang",
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DDV_HTTP_TEST_VSPOT_PRE_CALL_HOOK",
        "-I",
        str(REPO_ROOT / "edge"),
        "-pthread",
        str(harness_c),
        str(REPO_ROOT / "edge" / "dualvisiond" / "http_server.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "v4l2_stereo.c"),
        str(REPO_ROOT / "edge" / "dv_jpeg.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "aa55_follow.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
        str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
        "-lm",
    ]
    subprocess.run([*common_args, "-fsanitize=address", "-o", str(asan_bin)], check=True)
    subprocess.run([*common_args, "-fsanitize=thread", "-o", str(tsan_bin)], check=True)

    out_asan = subprocess.run([str(asan_bin)], check=True, capture_output=True, text=True, timeout=10)
    assert out_asan.stdout.strip() == "OK"

    out_tsan = subprocess.run([str(tsan_bin)], check=True, capture_output=True, text=True, timeout=10)
    assert out_tsan.stdout.strip() == "OK"


def test_aa55_v13_status_len16_and_homing_gate(tmp_path: Path) -> None:
    """Verify STM32 v1.3 CMD 0x81 LEN=16 parsing, legacy_flags isolation, and homing_state gate."""
    harness_c = tmp_path / "v13_harness.c"
    harness_bin = tmp_path / "v13_harness"
    harness_c.write_text(
        r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif
#include "dualvisiond/aa55_follow.h"
#include "dualvisiond/virtual_spot.h"

static uint8_t crc8(const uint8_t *d, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        c ^= d[i];
        for (int b = 0; b < 8; ++b) c = (c & 0x80u) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
    }
    return c;
}

static uint64_t mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

typedef struct {
    int master_fd;
    pthread_mutex_t mu;
    bool stop;
    int16_t yaw_x10;
    int16_t pitch_x10;
    uint8_t homing_state;
    uint8_t flags;
    uint8_t epoch;
    uint32_t ts_ms;
    uint8_t last_rx_ctl;
    int16_t last_rx_yaw_x10;
    int rx_count;
} v13_peer_t;

static void *peer_fn(void *arg) {
    v13_peer_t *p = (v13_peer_t *)arg;
    uint8_t rx[256];
    size_t used = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        bool stop = p->stop;
        pthread_mutex_unlock(&p->mu);
        if (stop) break;

        ssize_t n = read(p->master_fd, rx + used, sizeof(rx) - used);
        if (n > 0) {
            used += (size_t)n;
            while (used >= 4) {
                if (rx[0] == 0xAAu && rx[1] == 0x55u && rx[2] == 0x01u && (rx[3] == 7u || rx[3] == 11u)) {
                    size_t flen = 5u + rx[3];
                    if (used < flen) break;
                    if (crc8(rx, flen - 1u) == rx[flen - 1u]) {
                        int16_t rx_yaw = (int16_t)(rx[8] | (rx[9] << 8));
                        uint8_t rx_ctl = rx[10];
                        pthread_mutex_lock(&p->mu);
                        p->last_rx_ctl = rx_ctl;
                        p->last_rx_yaw_x10 = rx_yaw;
                        p->rx_count++;
                        int16_t yx = p->yaw_x10;
                        int16_t px = p->pitch_x10;
                        uint8_t hs = p->homing_state;
                        uint8_t fl = p->flags;
                        uint8_t ep = p->epoch;
                        uint32_t ts = p->ts_ms;
                        pthread_mutex_unlock(&p->mu);

                        uint8_t rep[21];
                        memset(rep, 0, sizeof(rep));
                        rep[0] = 0xAAu; rep[1] = 0x55u; rep[2] = 0x81u; rep[3] = 16u;
                        rep[4] = (uint8_t)((uint16_t)yx & 0xFFu);
                        rep[5] = (uint8_t)(((uint16_t)yx >> 8) & 0xFFu);
                        rep[6] = (uint8_t)((uint16_t)px & 0xFFu);
                        rep[7] = (uint8_t)(((uint16_t)px >> 8) & 0xFFu);
                        rep[8] = 0u;
                        rep[9] = (uint8_t)(fl & 0x03u); /* legacy_flags in RED_mA high byte */
                        rep[10] = 0u; rep[11] = 0u;     /* IR_mA = 0 */
                        rep[12] = hs;
                        rep[13] = fl;
                        rep[14] = ep;
                        rep[15] = 0u;
                        rep[16] = (uint8_t)(ts & 0xFFu);
                        rep[17] = (uint8_t)((ts >> 8) & 0xFFu);
                        rep[18] = (uint8_t)((ts >> 16) & 0xFFu);
                        rep[19] = (uint8_t)((ts >> 24) & 0xFFu);
                        rep[20] = crc8(rep, 20u);
                        ssize_t w = write(p->master_fd, rep, sizeof(rep));
                        (void)w;
                        memmove(rx, rx + flen, used - flen);
                        used -= flen;
                        continue;
                    }
                }
                memmove(rx, rx + 1, used - 1);
                used--;
            }
        } else {
            sleep_ms(2);
        }
    }
    return NULL;
}

static dv_status_snapshot_t make_snap(uint64_t pair_id, const dv_aa55_telemetry_t *tele) {
    dv_status_snapshot_t s;
    memset(&s, 0, sizeof(s));
    s.seq = pair_id;
    s.stereo_pair_id = pair_id;
    s.aa55 = *tele;
    s.cam0_ts.normalized_ts_us = mono_us();
    s.cam1_ts.normalized_ts_us = s.cam0_ts.normalized_ts_us;
    /* Target P6 shifted +5 deg right in X at Z=600mm */
    s.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_TRIANGULATED;
    s.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[0] = 27.5 + 600.0 * tan(5.0 * 3.141592653589793 / 180.0);
    s.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[1] = 3.1;
    s.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[2] = 600.0;
    return s;
}

int main(void) {
    int mfd = -1, sfd = -1;
    char sname[128] = {0};
    assert(openpty(&mfd, &sfd, sname, NULL, NULL) == 0);
    fcntl(mfd, F_SETFL, fcntl(mfd, F_GETFL, 0) | O_NONBLOCK);
    close(sfd);

    v13_peer_t peer;
    memset(&peer, 0, sizeof(peer));
    peer.master_fd = mfd;
    peer.yaw_x10 = -950;   /* -95.0 deg */
    peer.pitch_x10 = 652;  /* +65.2 deg during Pitch B-sweep */
    peer.homing_state = 1; /* HOMING */
    peer.flags = 0x06;     /* PITCH_SOFT | FRAME_REF */
    peer.epoch = 3;
    peer.ts_ms = 123456u;
    pthread_mutex_init(&peer.mu, NULL);
    pthread_t th;
    assert(pthread_create(&th, NULL, peer_fn, &peer) == 0);

    aa55_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.v12 = true;
    opts.voa_telemetry_history = true;
    aa55_link *aa = aa55_start_configured(sname, NULL, opts);
    assert(aa != NULL);

    dv_aa55_telemetry_t tele;
    bool ok = false;
    for (int i = 0; i < 60; ++i) {
        aa55_get_telemetry(aa, &tele);
        if (tele.link_ok && tele.v13_homing_valid) { ok = true; break; }
        sleep_ms(10);
    }
    assert(ok);
    assert(tele.homing_state == 1u);
    assert(tele.status_flags == 0x06u);
    assert(tele.frame_ref_established == true);
    assert(tele.home_epoch == 3u);
    assert(tele.encoder_sample_ts_ms == 123456u);
    assert(tele.act_red_ma == 0u); /* legacy_flags in payload[5] must NOT pollute act_red_ma */
    assert(tele.act_ir_ma == 0u);
    assert(fabs(tele.act_yaw_deg - (-95.0)) < 0.05);
    assert(fabs(tele.act_pitch_deg - 65.2) < 0.05);
    assert(tele.rx_history_count > 0);
    assert(tele.rx_history[tele.rx_history_count - 1].has_encoder_sample_ts == true);
    assert(tele.rx_history[tele.rx_history_count - 1].encoder_sample_ts_us == 123456000ULL);

    dv_vspot_follower_t follower;
    dv_vspot_follow_init(&follower, NULL);
    assert(dv_vspot_follow_start(&follower, NIR25_P6_NOSE_TIP, NULL));

    /* Phase 1: homing_state=1 -> must hold HOMING and keep Ctl=0 */
    dv_status_snapshot_t s1 = make_snap(1u, &tele);
    dv_vspot_follow_step(&follower, &s1, NULL, mono_us(), aa);
    dv_vspot_follow_status_t st;
    dv_vspot_follow_get_status(&follower, &st);
    assert(strcmp(st.state, "HOMING") == 0);
    sleep_ms(60);
    pthread_mutex_lock(&peer.mu);
    assert((peer.last_rx_ctl & 0x01u) == 0u);
    /* Phase 2: transition STM32 to DONE (2) at Yaw=+115.0 deg, Pitch=30.0 deg */
    peer.homing_state = 2u;
    peer.yaw_x10 = 1150;
    peer.pitch_x10 = 300;
    peer.ts_ms = 123556u;
    pthread_mutex_unlock(&peer.mu);

    bool done_seen = false;
    for (int i = 0; i < 60; ++i) {
        aa55_get_telemetry(aa, &tele);
        if (tele.homing_state == 2u && fabs(tele.act_yaw_deg - 115.0) < 0.05) {
            done_seen = true;
            break;
        }
        sleep_ms(10);
    }
    assert(done_seen);

    dv_status_snapshot_t s2 = make_snap(2u, &tele);
    dv_vspot_follow_step(&follower, &s2, NULL, mono_us(), aa);
    dv_vspot_follow_get_status(&follower, &st);
    assert(strcmp(st.state, "TRACKING") == 0);
    assert(st.cmd_yaw_deg > 115.0 && st.cmd_yaw_deg <= 140.0);
    sleep_ms(60);
    pthread_mutex_lock(&peer.mu);
    assert((peer.last_rx_ctl & 0x01u) == 0x01u);
    assert(peer.last_rx_yaw_x10 > 1150);
    /* Phase 3: homing_state=3 (FAILED) -> must enter HOMING_FAILED and release motor */
    peer.homing_state = 3u;
    peer.flags = 0x00u;
    pthread_mutex_unlock(&peer.mu);

    bool fail_seen = false;
    for (int i = 0; i < 60; ++i) {
        aa55_get_telemetry(aa, &tele);
        if (tele.homing_state == 3u) { fail_seen = true; break; }
        sleep_ms(10);
    }
    assert(fail_seen);
    assert(tele.frame_ref_established == false);

    dv_status_snapshot_t s3 = make_snap(3u, &tele);
    dv_vspot_follow_step(&follower, &s3, NULL, mono_us(), aa);
    dv_vspot_follow_get_status(&follower, &st);
    assert(strcmp(st.state, "HOMING_FAILED") == 0);
    sleep_ms(60);
    pthread_mutex_lock(&peer.mu);
    assert((peer.last_rx_ctl & 0x01u) == 0u);
    peer.stop = true;
    pthread_mutex_unlock(&peer.mu);

    dv_vspot_follow_destroy(&follower, aa);
    aa55_stop(aa);
    pthread_join(th, NULL);
    pthread_mutex_destroy(&peer.mu);
    close(mfd);
    printf("OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(REPO_ROOT / "edge"),
            "-pthread",
            str(harness_c),
            str(REPO_ROOT / "edge" / "dualvisiond" / "aa55_follow.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
            "-lm",
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    out = subprocess.run([str(harness_bin)], check=True, capture_output=True, text=True, timeout=10)
    assert out.stdout.strip() == "OK"


def test_aa55_independent_light_control_and_follow_coexistence(tmp_path: Path) -> None:
    """Verify decoupled RED (pure PB1 on/off) & IR (0..1500mA) work both in IDLE and during follow."""
    harness_c = tmp_path / "light_harness.c"
    harness_bin = tmp_path / "light_harness"
    harness_c.write_text(
        r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <util.h>
#else
#include <pty.h>
#endif
#include "dualvisiond/aa55_follow.h"
#include "dualvisiond/virtual_spot.h"

static uint8_t crc8(const uint8_t *d, size_t n) {
    uint8_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        c ^= d[i];
        for (int b = 0; b < 8; ++b) c = (c & 0x80u) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
    }
    return c;
}

static uint64_t mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void sleep_ms(int ms) {
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

typedef struct {
    int master_fd;
    pthread_mutex_t mu;
    bool stop;
    uint8_t last_ctl;
    uint16_t last_red_ma;
    uint16_t last_ir_ma;
    uint16_t act_ir_ma;
    int rx_count;
} light_peer_t;

static void *peer_fn(void *arg) {
    light_peer_t *p = (light_peer_t *)arg;
    uint8_t rx[256];
    size_t used = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        bool stop = p->stop;
        pthread_mutex_unlock(&p->mu);
        if (stop) break;
        ssize_t n = read(p->master_fd, rx + used, sizeof(rx) - used);
        if (n > 0) {
            used += (size_t)n;
            while (used >= 4) {
                if (rx[0] == 0xAAu && rx[1] == 0x55u && rx[2] == 0x01u && (rx[3] == 7u || rx[3] == 11u)) {
                    size_t flen = 5u + rx[3];
                    if (used < flen) break;
                    if (crc8(rx, flen - 1u) == rx[flen - 1u]) {
                        uint8_t ctl = rx[10];
                        uint16_t rma = (rx[3] == 11u) ? (uint16_t)(rx[11] | (rx[12] << 8)) : 0u;
                        uint16_t ima = (rx[3] == 11u) ? (uint16_t)(rx[13] | (rx[14] << 8)) : 0u;
                        pthread_mutex_lock(&p->mu);
                        p->last_ctl = ctl;
                        p->last_red_ma = rma;
                        p->last_ir_ma = ima;
                        p->act_ir_ma = (ctl & 0x04u) ? ima : 0u;
                        uint16_t rep_ir = p->act_ir_ma;
                        p->rx_count++;
                        pthread_mutex_unlock(&p->mu);

                        uint8_t rep[21];
                        memset(rep, 0, sizeof(rep));
                        rep[0] = 0xAAu; rep[1] = 0x55u; rep[2] = 0x81u; rep[3] = 16u;
                        rep[6] = 250u; rep[7] = 0u; /* pitch=25.0 deg */
                        rep[9] = 0x02u; /* PITCH_SOFT legacy flag */
                        rep[10] = (uint8_t)(rep_ir & 0xFFu);
                        rep[11] = (uint8_t)((rep_ir >> 8) & 0xFFu);
                        rep[12] = 2u;   /* HOMING_STATE_DONE */
                        rep[13] = 0x06u;
                        rep[14] = 1u;
                        rep[20] = crc8(rep, 20u);
                        ssize_t w = write(p->master_fd, rep, sizeof(rep));
                        (void)w;
                        memmove(rx, rx + flen, used - flen);
                        used -= flen;
                        continue;
                    }
                }
                memmove(rx, rx + 1, used - 1);
                used--;
            }
        } else {
            sleep_ms(2);
        }
    }
    return NULL;
}

int main(void) {
    int mfd = -1, sfd = -1;
    char sname[128] = {0};
    assert(openpty(&mfd, &sfd, sname, NULL, NULL) == 0);
    fcntl(mfd, F_SETFL, fcntl(mfd, F_GETFL, 0) | O_NONBLOCK);
    close(sfd);

    light_peer_t peer;
    memset(&peer, 0, sizeof(peer));
    peer.master_fd = mfd;
    pthread_mutex_init(&peer.mu, NULL);
    pthread_t th;
    assert(pthread_create(&th, NULL, peer_fn, &peer) == 0);

    aa55_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.v12 = true;
    aa55_link *aa = aa55_start_configured(sname, NULL, opts);
    assert(aa != NULL);

    dv_aa55_telemetry_t tele;
    bool ok = false;
    for (int i = 0; i < 60; ++i) {
        aa55_get_telemetry(aa, &tele);
        if (tele.link_ok && tele.v13_homing_valid) { ok = true; break; }
        sleep_ms(10);
    }
    assert(ok);

    /* 1. Motor IDLE + independent RED ON + IR 650 mA */
    aa55_light_cmd_t lc = {.active = true, .red_on = true, .ir_on = true, .ir_ma = 650};
    aa55_set_light_manual(aa, &lc);
    sleep_ms(90);
    aa55_get_telemetry(aa, &tele);
    pthread_mutex_lock(&peer.mu);
    assert(peer.last_ctl == (0x02u | 0x04u | 0x20u)); /* RED | IR | IMA, motor OFF */
    assert(peer.last_red_ma == 0u);
    assert(peer.last_ir_ma == 650u);
    pthread_mutex_unlock(&peer.mu);
    assert(tele.cmd_red_on == true && tele.cmd_ir_on == true);
    assert(tele.cmd_ir_ma == 650u && tele.act_ir_ma == 650u);
    assert(tele.light_manual_active == true);

    /* 2. Start virtual-spot motor follow (which passes red_on=false, ir_on=false):
     *    independent light override MUST survive while motor START bit turns ON! */
    dv_vspot_follower_t follower;
    dv_vspot_follow_init(&follower, NULL);
    assert(dv_vspot_follow_start(&follower, NIR25_P6_NOSE_TIP, NULL));
    dv_status_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));
    snap.seq = 1u; snap.stereo_pair_id = 1u; snap.aa55 = tele;
    snap.cam0_ts.normalized_ts_us = mono_us();
    snap.cam1_ts.normalized_ts_us = snap.cam0_ts.normalized_ts_us;
    snap.nir25.points[NIR25_P6_NOSE_TIP].source = NIR25_SOURCE_TRIANGULATED;
    snap.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[0] = 60.0;
    snap.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[1] = 3.1;
    snap.nir25.points[NIR25_P6_NOSE_TIP].xyz_cam0_mm[2] = 600.0;
    dv_vspot_follow_step(&follower, &snap, NULL, mono_us(), aa);
    sleep_ms(90);
    pthread_mutex_lock(&peer.mu);
    assert(peer.last_ctl == (0x01u | 0x02u | 0x04u | 0x20u)); /* START | RED | IR | IMA */
    assert(peer.last_ir_ma == 650u);
    pthread_mutex_unlock(&peer.mu);

    /* 3. Set IR = 0 mA while ir_on=true -> MUST clear CTL_BIT_IR (no STM32 0mA dim glow),
     *    while keeping RED ON and motor START ON! */
    lc.ir_ma = 0;
    aa55_set_light_manual(aa, &lc);
    sleep_ms(90);
    pthread_mutex_lock(&peer.mu);
    assert((peer.last_ctl & 0x04u) == 0u);
    assert((peer.last_ctl & 0x02u) == 0x02u);
    assert((peer.last_ctl & 0x01u) == 0x01u);
    assert(peer.last_ir_ma == 0u);
    pthread_mutex_unlock(&peer.mu);

    /* 4. Turn off light channel -> both RED and IR off while motor follow keeps running */
    aa55_light_cmd_t lc_off = {.active = false};
    aa55_set_light_manual(aa, &lc_off);
    sleep_ms(90);
    pthread_mutex_lock(&peer.mu);
    assert((peer.last_ctl & (0x02u | 0x04u)) == 0u);
    assert((peer.last_ctl & 0x01u) == 0x01u);
    peer.stop = true;
    pthread_mutex_unlock(&peer.mu);

    dv_vspot_follow_destroy(&follower, aa);
    aa55_stop(aa);
    pthread_join(th, NULL);
    pthread_mutex_destroy(&peer.mu);
    close(mfd);
    printf("OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "clang",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(REPO_ROOT / "edge"),
            "-pthread",
            str(harness_c),
            str(REPO_ROOT / "edge" / "dualvisiond" / "aa55_follow.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "virtual_spot.c"),
            str(REPO_ROOT / "edge" / "dualvisiond" / "voa_shadow.c"),
            "-lm",
            "-o",
            str(harness_bin),
        ],
        check=True,
    )
    out = subprocess.run([str(harness_bin)], check=True, capture_output=True, text=True, timeout=10)
    assert out.stdout.strip() == "OK"


