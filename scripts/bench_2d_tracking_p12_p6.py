#!/usr/bin/env python3
"""Offline 2D tracking benchmark for P12 (chin tip) vs P6 (nose tip) on real local clips.

Compiles and drives the exact C `edge/dualvisiond/tracker_core.c` pipeline
(`dv_tracker_step`) on local recorded streams without touching board services.
Strictly excludes held frames (DV_DISPLAY_HELD) and template-filled points
(DV_DISPLAY_TEMPLATE) from fresh detection counts.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HARNESS_C = r"""
#include "dualvisiond/tracker_core.h"
#include <stdio.h>
#include <string.h>

dv_tracker_t *bench_create(const char *calib_path, const char *skull_path) {
    dv_tracker_cfg_t cfg = {
        .initial_target_id = NIR25_TARGET_NONE,
        .hand_eye_valid = false,
        .beam_verified = false,
        .live_rmse_limit_px = 15.0,
        .max_pair_skew_ms = 25.0,
        .max_frame_age_ms = 80.0,
    };
    snprintf(cfg.calib_dvsc_path, sizeof(cfg.calib_dvsc_path), "%s", calib_path);
    if (skull_path && *skull_path) {
        snprintf(cfg.skull_json_path, sizeof(cfg.skull_json_path), "%s", skull_path);
    }
    snprintf(cfg.profile_name, sizeof(cfg.profile_name), "me_01");
    return dv_tracker_create(&cfg);
}

void bench_step(
    dv_tracker_t *t,
    const int dims[4],
    const uint64_t times[3],
    const int face_ok[2],
    const double *uv0_in, const double *conf0_in,
    const double *uv1_in, const double *conf1_in,
    double *disp0_out, double *disp1_out,
    uint8_t *src0_out, uint8_t *src1_out,
    int *flags_out
) {
    dv_view_landmarks_t cams[2];
    memset(cams, 0, sizeof(cams));
    for (int c = 0; c < 2; ++c) {
        cams[c].image_w = dims[c * 2];
        cams[c].image_h = dims[c * 2 + 1];
        cams[c].timestamp_us = times[c];
        cams[c].face_ok = face_ok[c] != 0;
        const double *u = (c == 0) ? uv0_in : uv1_in;
        const double *cf = (c == 0) ? conf0_in : conf1_in;
        if (cams[c].face_ok) {
            for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
                cams[c].pts25_uv[i][0] = u[2 * i];
                cams[c].pts25_uv[i][1] = u[2 * i + 1];
                cams[c].pts25_conf[i] = cf[i];
                cams[c].pts25_glare[i] = cf[i] > 0 ? 1.0 : 0.0;
            }
            cams[c].next_roi_hint = (dv_roi_box_t){true, (float)u[12], (float)u[13], 400.0f, 0.0f};
        }
    }
    dv_status_snapshot_t s;
    uint8_t pkt[GB01_FRAME_BYTES];
    double skew_ms = (times[0] >= times[1]) ? (double)(times[0] - times[1]) / 1000.0
                                            : (double)(times[1] - times[0]) / 1000.0;
    dv_tracker_step(t, &cams[0], &cams[1], times[2], skew_ms, "bench", NULL, &s, pkt);
    memcpy(disp0_out, s.cam0_uv, sizeof(s.cam0_uv));
    memcpy(disp1_out, s.cam1_uv, sizeof(s.cam1_uv));
    memcpy(src0_out, s.cam0_src, sizeof(s.cam0_src));
    memcpy(src1_out, s.cam1_src, sizeof(s.cam1_src));
    flags_out[0] = (int)s.cam0_face_ok;
    flags_out[1] = (int)s.cam1_face_ok;
    flags_out[2] = (int)s.cam0_hold;
    flags_out[3] = (int)s.cam1_hold;
    flags_out[4] = (int)s.cam0_obs_mask;
    flags_out[5] = (int)s.cam1_obs_mask;
    flags_out[6] = (int)s.track_state;
}
"""


def compile_tracker_lib(build_dir: Path) -> ct.CDLL:
    harness = build_dir / "bench_harness.c"
    harness.write_text(HARNESS_C, encoding="utf-8")
    out = build_dir / "libdv_tracker_bench.so"
    sources = [
        "dualvisiond/tracker_core.c",
        "dualvisiond/stm32_uart.c",
        "nir25/core.c",
        "nir25/stereo.c",
        "nir25/wire.c",
        "nir25/json.c",
        "gimbal/gb01.c",
    ]
    cmd = [
        "clang", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
        "-I", str(PROJECT_ROOT / "edge"),
        str(harness),
        *(str(PROJECT_ROOT / "edge" / s) for s in sources),
        "-lm", "-o", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Compile failed:\n{res.stderr}")
    lib = ct.CDLL(str(out))
    dptr = ct.POINTER(ct.c_double)
    iptr = ct.POINTER(ct.c_int)
    u64ptr = ct.POINTER(ct.c_uint64)
    u8ptr = ct.POINTER(ct.c_uint8)
    lib.bench_create.restype = ct.c_void_p
    lib.bench_create.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.dv_tracker_destroy.restype = None
    lib.dv_tracker_destroy.argtypes = [ct.c_void_p]
    lib.bench_step.restype = None
    lib.bench_step.argtypes = [
        ct.c_void_p, iptr, u64ptr, iptr,
        dptr, dptr, dptr, dptr,
        dptr, dptr, u8ptr, u8ptr, iptr,
    ]
    return lib


def run_stream(
    lib: ct.CDLL,
    calib_path: Path,
    skull_path: Path,
    frames: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    handle = lib.bench_create(str(calib_path).encode(), str(skull_path).encode())
    assert handle, "dv_tracker_create failed"
    try:
        out = []
        dims_arr = (ct.c_int * 4)(3840, 2160, 1920, 1080)
        for f in frames:
            t_us = int(f["t_us"])
            times = (ct.c_uint64 * 3)(t_us, t_us + 5000, t_us + 10000)
            face_ok = (ct.c_int * 2)(int(f["ok0"]), int(f["ok1"]))
            uv0 = np.ascontiguousarray(f["uv0"], dtype=np.float64)
            cf0 = np.ascontiguousarray(f["cf0"], dtype=np.float64)
            uv1 = np.ascontiguousarray(f["uv1"], dtype=np.float64)
            cf1 = np.ascontiguousarray(f["cf1"], dtype=np.float64)
            d0 = np.zeros((25, 2), dtype=np.float64)
            d1 = np.zeros((25, 2), dtype=np.float64)
            s0 = (ct.c_uint8 * 25)()
            s1 = (ct.c_uint8 * 25)()
            flags = (ct.c_int * 7)()
            lib.bench_step(
                handle, dims_arr, times, face_ok,
                uv0.ctypes.data_as(ct.POINTER(ct.c_double)),
                cf0.ctypes.data_as(ct.POINTER(ct.c_double)),
                uv1.ctypes.data_as(ct.POINTER(ct.c_double)),
                cf1.ctypes.data_as(ct.POINTER(ct.c_double)),
                d0.ctypes.data_as(ct.POINTER(ct.c_double)),
                d1.ctypes.data_as(ct.POINTER(ct.c_double)),
                s0, s1, flags,
            )
            out.append({
                "t_ms": t_us / 1000.0,
                "ok0": bool(flags[0]),
                "ok1": bool(flags[1]),
                "hold0": bool(flags[2]),
                "hold1": bool(flags[3]),
                "obs_mask0": int(flags[4]),
                "obs_mask1": int(flags[5]),
                "raw0": uv0.copy(),
                "raw1": uv1.copy(),
                "disp0": d0.copy(),
                "disp1": d1.copy(),
                "src0": list(s0),
                "src1": list(s1),
                "in_ok0": bool(f["ok0"]),
                "in_ok1": bool(f["ok1"]),
                "tag": f.get("tag", ""),
            })
        return out
    finally:
        lib.dv_tracker_destroy(handle)


def load_point_review_clip(clip_idx: int) -> list[dict[str, Any]]:
    txt = (PROJECT_ROOT / "outputs/point_review/frames.js").read_text(encoding="utf-8")
    clips = json.loads(txt.split("=", 1)[1].rstrip().rstrip(";"))
    clip = clips[clip_idx]
    t0_ms = float(clip[0]["time"])
    frames = []
    for k, rec in enumerate(clip):
        t_us = int(round((float(rec["time"]) - t0_ms) * 1000.0)) + 1_000_000
        uv = [np.zeros((25, 2), dtype=np.float64), np.zeros((25, 2), dtype=np.float64)]
        cf = [np.zeros(25, dtype=np.float64), np.zeros(25, dtype=np.float64)]
        ok = [False, False]
        dims = ((3840, 2160), (1920, 1080))
        for cam in (0, 1):
            v = rec["views"][cam]
            for i in range(min(15, len(v))):
                pt = v[i]
                # Exclude TEMPLATE_FILLED from fresh raw observations!
                if pt is not None and pt.get("source") in ("OBSERVED", "TRIANGULATED"):
                    uv[cam][i, 0] = float(pt["u"]) * dims[cam][0]
                    uv[cam][i, 1] = float(pt["v"]) * dims[cam][1]
                    cf[cam][i] = 0.95
                    ok[cam] = True
        frames.append({
            "t_us": t_us, "ok0": ok[0], "ok1": ok[1],
            "uv0": uv[0], "cf0": cf[0], "uv1": uv[1], "cf1": cf[1],
            "tag": f"pr{clip_idx}_{k}",
        })
    return frames


def load_live355_stream(inject_dropouts: bool = False) -> list[dict[str, Any]]:
    d = json.loads((PROJECT_ROOT / "outputs/motion_diagnosis/checkset/live355.json").read_text(encoding="utf-8"))
    samples = [x.get("status", x) for x in d["samples"]]
    t0 = int(samples[0]["timestamp_us"])
    frames = []
    # Optional deterministic 2-frame brief occlusion tests during moving segments
    # (frames 35-36 in moving window 1, and frames 210-211 in moving window 2)
    drop_set = {35, 36, 150, 151, 210, 211} if inject_dropouts else set()
    for k, s in enumerate(samples):
        t_us = int(s["timestamp_us"]) - t0 + 1_000_000
        uv0 = np.array(s["cam0_uv"], dtype=np.float64)
        cf0 = np.array(s["cam0_conf"], dtype=np.float64)
        uv1 = np.array(s["cam1_uv"], dtype=np.float64)
        cf1 = np.array(s["cam1_conf"], dtype=np.float64)
        # Only pass P0..P14 as detector observations (P15..P24 are never raw detector outputs)
        cf0[15:] = 0.0
        cf1[15:] = 0.0
        ok0 = bool(s["cam0_face_ok"]) and (k not in drop_set)
        ok1 = bool(s["cam1_face_ok"]) and (k not in drop_set)
        frames.append({
            "t_us": t_us, "ok0": ok0, "ok1": ok1,
            "uv0": uv0, "cf0": cf0, "uv1": uv1, "cf1": cf1,
            "tag": f"live355_{k}",
        })
    return frames


def load_follow_review_rescue() -> list[dict[str, Any]]:
    txt = (PROJECT_ROOT / "outputs/follow_review/rescue.js").read_text(encoding="utf-8").strip()
    j = json.loads(txt.split("=", 1)[1].rstrip(";"))
    mp_idx = [362, 263, 133, 33, 6, 197, 4, 358, 129, 291, 61, 11, 175, 280, 50]
    frames = []
    for k, rec in enumerate(j["frames"]):
        t_us = int(round(float(rec["t"]) * 1000.0)) + 1_000_000
        uv = [np.zeros((25, 2), dtype=np.float64), np.zeros((25, 2), dtype=np.float64)]
        cf = [np.zeros(25, dtype=np.float64), np.zeros(25, dtype=np.float64)]
        ok = [False, False]
        for cam, scale in ((0, 4.0), (1, 2.0)):
            arr = rec[f"uv{cam}"]
            for i, mid in enumerate(mp_idx):
                pt = arr[mid]
                if pt is not None and np.isfinite(pt[0]) and np.isfinite(pt[1]):
                    uv[cam][i, 0] = float(pt[0]) * scale
                    uv[cam][i, 1] = float(pt[1]) * scale
                    cf[cam][i] = 0.95
                    ok[cam] = True
        frames.append({
            "t_us": t_us, "ok0": ok[0], "ok1": ok[1],
            "uv0": uv[0], "cf0": cf[0], "uv1": uv[1], "cf1": cf[1],
            "tag": f"rescue_{k}",
        })
    return frames


def summarize_metrics(
    records: list[dict[str, Any]],
    cam: int,
    pid: int,
    sl: slice | None = None,
    settle_px: float = 4.0,
) -> dict[str, Any]:
    recs = records[sl] if sl is not None else records
    ok_key = f"ok{cam}"
    hold_key = f"hold{cam}"
    mask_key = f"obs_mask{cam}"
    raw_key = f"raw{cam}"
    disp_key = f"disp{cam}"
    src_key = f"src{cam}"

    n = len(recs)
    bit = 1 << pid
    # Fresh detection strictly excludes hold and template-filled (src==3 or src==4)
    fresh = np.array([bool(r[ok_key]) and bool(r[mask_key] & bit) for r in recs])
    held = np.array([bool(r[hold_key]) or r[src_key][pid] == 4 for r in recs])
    tmpl = np.array([r[src_key][pid] == 3 for r in recs])

    raw_pts = np.array([r[raw_key][pid] for r in recs], dtype=np.float64)
    disp_pts = np.array([r[disp_key][pid] for r in recs], dtype=np.float64)
    ts_ms = np.array([r["t_ms"] for r in recs], dtype=np.float64)

    # Frame-to-frame step on consecutive fresh frames
    consec = fresh[:-1] & fresh[1:]
    raw_step = np.linalg.norm(np.diff(raw_pts, axis=0), axis=1)[consec]
    disp_step = np.linalg.norm(np.diff(disp_pts, axis=0), axis=1)[consec]

    # Spatial lag relative to time-aligned fresh raw observation
    lag_px = np.linalg.norm(disp_pts[fresh] - raw_pts[fresh], axis=1)

    # Estimate temporal lag (ms) along motion direction where speed > 100 px/s
    lag_ms_list = []
    for k in range(1, n):
        if fresh[k] and fresh[k - 1]:
            dt_s = (ts_ms[k] - ts_ms[k - 1]) / 1000.0
            if 0.005 < dt_s < 0.25:
                vel = (raw_pts[k] - raw_pts[k - 1]) / dt_s
                spd = float(np.linalg.norm(vel))
                if spd >= 120.0:
                    # Positive lag means display is behind raw along motion direction
                    along = float(np.dot(raw_pts[k] - disp_pts[k], vel / spd))
                    lag_ms_list.append(1000.0 * along / spd)

    # Re-lock events: after any gap (!fresh) of >= 1 frame, measure frames & ms
    # from first fresh reappearance until ||disp - raw|| <= settle_px
    relock_frames = []
    relock_ms = []
    relock_err0 = []
    i = 1
    while i < n:
        if fresh[i] and not fresh[i - 1]:
            # Check there was a prior fresh detection (reappearance, not initial acquisition)
            if np.any(fresh[:i]):
                t_re = ts_ms[i]
                err0 = float(np.linalg.norm(disp_pts[i] - raw_pts[i]))
                relock_err0.append(err0)
                settled = None
                for j in range(i, n):
                    if not fresh[j]:
                        break
                    if float(np.linalg.norm(disp_pts[j] - raw_pts[j])) <= settle_px:
                        settled = (j - i, ts_ms[j] - t_re)
                        break
                if settled is not None:
                    relock_frames.append(settled[0])
                    relock_ms.append(settled[1])
                else:
                    relock_frames.append(-1)
                    relock_ms.append(float("nan"))
        i += 1

    return {
        "n_frames": n,
        "fresh_count": int(fresh.sum()),
        "fresh_rate_pct": round(float(100.0 * fresh.mean()), 1) if n else 0.0,
        "held_count": int(held.sum()),
        "tmpl_count": int(tmpl.sum()),
        "raw_step_med_px": round(float(np.median(raw_step)), 2) if len(raw_step) else None,
        "disp_step_med_px": round(float(np.median(disp_step)), 2) if len(disp_step) else None,
        "disp_step_p90_px": round(float(np.percentile(disp_step, 90)), 2) if len(disp_step) else None,
        "lag_med_px": round(float(np.median(lag_px)), 2) if len(lag_px) else None,
        "lag_p90_px": round(float(np.percentile(lag_px, 90)), 2) if len(lag_px) else None,
        "lag_max_px": round(float(np.max(lag_px)), 2) if len(lag_px) else None,
        "lag_med_ms": round(float(np.median(lag_ms_list)), 1) if lag_ms_list else None,
        "relock_events": len(relock_err0),
        "relock_init_err_px": [round(x, 2) for x in relock_err0],
        "relock_frames": relock_frames,
        "relock_ms": [round(x, 1) if np.isfinite(x) else None for x in relock_ms],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    calib = PROJECT_ROOT / "outputs/motion_diagnosis/checkset/candidate_30p3.dvsc"
    skull = PROJECT_ROOT / "captures/profiles/me_01/skull_template.json"

    with tempfile.TemporaryDirectory(prefix="dv-2d-bench-") as td:
        lib = compile_tracker_lib(Path(td))
        datasets = {
            "dev_live355_drop": {
                "recs": run_stream(lib, calib, skull, load_live355_stream(inject_dropouts=True)),
                "slices": {
                    "static[85:130]": slice(85, 130),
                    "moving_1[20:65]": slice(20, 65),
                    "moving_2[195:291]": slice(195, 291),
                    "all": None,
                },
            },
            "dev_point_review_clip0": {
                "recs": run_stream(lib, calib, skull, load_point_review_clip(0)),
                "slices": {
                    "all_turn_occl": None,
                    "moving[42:66]": slice(42, 66),
                    "post_1f_drop[66:90]": slice(66, 90),
                },
            },
            "holdout_point_review_clip1": {
                "recs": run_stream(lib, calib, skull, load_point_review_clip(1)),
                "slices": {"all_profile_occl": None},
            },
            "holdout_follow_rescue": {
                "recs": run_stream(lib, calib, skull, load_follow_review_rescue()),
                "slices": {"all_rescue": None},
            },
        }

    summary = {}
    for dname, cfg in datasets.items():
        summary[dname] = {}
        print(f"\n=== {dname} ===")
        for sname, sl in cfg["slices"].items():
            summary[dname][sname] = {}
            for cam in (0, 1):
                settle = 4.0 if cam == 0 else 2.0
                for pid, pname in ((12, "P12"), (6, "P6")):
                    m = summarize_metrics(cfg["recs"], cam, pid, sl, settle_px=settle)
                    key = f"cam{cam}_{pname}"
                    summary[dname][sname][key] = m
                    if cam == 0 or sname.startswith("all"):
                        print(
                            f"  {sname:20s} {key:8s}: fresh={m['fresh_count']:3d}/{m['n_frames']:3d}({m['fresh_rate_pct']:5.1f}%) "
                            f"hold={m['held_count']:2d} tmpl={m['tmpl_count']:2d} | "
                            f"step(raw/disp)={m['raw_step_med_px']}/{m['disp_step_med_px']}px | "
                            f"lag(med/p90/max)={m['lag_med_px']}/{m['lag_p90_px']}/{m['lag_max_px']}px ({m['lag_med_ms']}ms) | "
                            f"relock_ev={m['relock_events']} err0={m['relock_init_err_px'][:4]} f={m['relock_frames'][:4]} ms={m['relock_ms'][:4]}"
                        )
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
