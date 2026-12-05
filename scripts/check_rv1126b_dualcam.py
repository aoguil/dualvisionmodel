#!/usr/bin/env python3
"""Live hardware inspection & simultaneous dual-camera capture check for RV1126B."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dualvision.capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    DEFAULT_ADB_SERIAL,
    DEFAULT_SSH_USER,
    RV1126BAdbFrameSource,
    RV1126BSshFrameSource,
)


def _remote_shell(src: RV1126BAdbFrameSource, cmd: str, check: bool = False) -> str:
    proc = src._run_adb_shell(cmd, check=check, timeout=20.0)
    return proc.stdout.strip()


def _image_stats(img_bgr: np.ndarray) -> dict[str, Any]:
    ch_mean = [float(img_bgr[:, :, i].mean()) for i in range(3)]
    ch_std = [float(img_bgr[:, :, i].std()) for i in range(3)]
    return {
        "shape": list(img_bgr.shape),
        "dtype": str(img_bgr.dtype),
        "min": int(img_bgr.min()),
        "max": int(img_bgr.max()),
        "mean": float(img_bgr.mean()),
        "std": float(img_bgr.std()),
        "bgr_mean": ch_mean,
        "bgr_std": ch_std,
        "non_empty": bool(img_bgr.size > 0 and img_bgr.std() > 0.5),
        "non_saturated": bool(img_bgr.min() < 250 and img_bgr.max() > 5),
    }


def run_hw_check(
    serial: str = DEFAULT_ADB_SERIAL,
    adb_bin: str = "adb",
    output_dir: Path = Path("artifacts/hw_check"),
    count: int = 3,
    stream_skip: int = 2,
    max_sync_delta_ms: float = 16.7,
    cam0_flip: str = "hv",
    cam1_flip: str = "hv",
    ssh_host: str | None = None,
    ssh_user: str = DEFAULT_SSH_USER,
    ssh_port: int = 22,
    ssh_key: Path | str | None = None,
    ssh_bin: str = "ssh",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    if ssh_host:
        src: RV1126BAdbFrameSource = RV1126BSshFrameSource(
            host=ssh_host,
            user=ssh_user,
            port=ssh_port,
            identity_file=ssh_key,
            ssh_bin=ssh_bin,
            cam0_flip=cam0_flip,
            cam1_flip=cam1_flip,
            stream_skip=stream_skip,
            restore_rkipc=True,
        )
    else:
        src = RV1126BAdbFrameSource(
            serial=serial,
            adb_bin=adb_bin,
            cam0_flip=cam0_flip,
            cam1_flip=cam1_flip,
            stream_skip=stream_skip,
            restore_rkipc=True,
        )

    pre_vpss = _remote_shell(src, f"cat {RV1126BAdbFrameSource.VPSS_RUNTIME_STATUS_PATH}")
    pre_rkipc_ps = _remote_shell(src, "ps | grep '[r]kipc'")
    uname = _remote_shell(src, "uname -a", check=True)
    dt_model = _remote_shell(src, "tr -d '\\0' < /proc/device-tree/model", check=True)
    i2c_bus3 = _remote_shell(src, "i2cdetect -y 3")
    i2c_bus4 = _remote_shell(src, "i2cdetect -y 4")
    rkcif0_proc = _remote_shell(src, "cat /proc/rkcif-mipi-lvds")
    rkcif2_proc = _remote_shell(src, "cat /proc/rkcif-mipi-lvds2")
    fmt_cam0 = _remote_shell(src, f"v4l2-ctl -d {CAM0_DEFAULTS['device']} --get-fmt-video")
    fmt_cam1 = _remote_shell(src, f"v4l2-ctl -d {CAM1_DEFAULTS['device']} --get-fmt-video")
    ctrls_subdev10 = _remote_shell(src, f"v4l2-ctl -d {CAM0_DEFAULTS['subdev']} --list-ctrls")
    ctrls_subdev5 = _remote_shell(src, f"v4l2-ctl -d {CAM1_DEFAULTS['subdev']} --list-ctrls")

    pairs = src.capture_sequence(count=count, max_sync_delta_ms=max_sync_delta_ms)

    post_vpss = _remote_shell(src, f"cat {RV1126BAdbFrameSource.VPSS_RUNTIME_STATUS_PATH}")
    post_rkipc_ps = _remote_shell(src, "ps | grep '[r]kipc'")
    capture_paths = " ".join((src.CAPTURE_LOCK_PATH, *src.CAPTURE_FILES))
    capture_state = _remote_shell(
        src,
        f'for p in {capture_paths}; do if [ -e "$p" ]; then printf "%s\\n" "$p"; fi; done; printf "checked\\n"',
        check=True,
    ).splitlines()
    confirmed_cleanup = capture_state[-1:] == ["checked"]
    remaining_capture_paths = capture_state[:-1] if confirmed_cleanup else capture_state

    latest = pairs[-1]
    cam0_png = output_dir / "cam0_sc530ai_latest.png"
    cam1_png = output_dir / "cam1_gc2093_latest.png"
    if not cv2.imwrite(str(cam0_png), latest.cam0.image_bgr):
        raise RuntimeError(f"Failed to write {cam0_png}")
    if not cv2.imwrite(str(cam1_png), latest.cam1.image_bgr):
        raise RuntimeError(f"Failed to write {cam1_png}")

    pair_records = []
    for p in pairs:
        c0_stats = _image_stats(p.cam0.image_bgr)
        c1_stats = _image_stats(p.cam1.image_bgr)
        pair_records.append(
            {
                "pair_id": p.pair_id,
                "sync_delta_ms": p.sync_delta_ms,
                "cam0": {
                    "frame_index": p.cam0.frame_index,
                    "timestamp_ms": p.cam0.timestamp_ms,
                    "raw_metadata": p.cam0.raw_metadata,
                    "image_stats": c0_stats,
                },
                "cam1": {
                    "frame_index": p.cam1.frame_index,
                    "timestamp_ms": p.cam1.timestamp_ms,
                    "raw_metadata": p.cam1.raw_metadata,
                    "image_stats": c1_stats,
                },
            }
        )

    sync_deltas = [p.sync_delta_ms for p in pairs]
    checks = {
        "all_sync_within_limit": bool(all(d <= max_sync_delta_ms for d in sync_deltas)),
        "cam0_non_empty_non_saturated": bool(
            all(r["cam0"]["image_stats"]["non_empty"] and r["cam0"]["image_stats"]["non_saturated"] for r in pair_records)
        ),
        "cam1_non_empty_non_saturated": bool(
            all(r["cam1"]["image_stats"]["non_empty"] and r["cam1"]["image_stats"]["non_saturated"] for r in pair_records)
        ),
        "rkipc_restored_alive": bool(post_rkipc_ps),
        "vpss_restored_active": bool(post_vpss == "active"),
        "capture_files_and_lock_removed": confirmed_cleanup and not remaining_capture_paths,
    }
    checks["all_passed"] = bool(all(checks.values()))

    report = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "transport": src.TRANSPORT_NAME,
        "adb_serial": src.serial,
        "ssh_target": getattr(src, "ssh_target", None),
        "board_model": dt_model,
        "uname": uname,
        "pre_health": {
            "vpss_runtime_status": pre_vpss,
            "rkipc_ps": pre_rkipc_ps,
        },
        "post_health": {
            "vpss_runtime_status": post_vpss,
            "rkipc_ps": post_rkipc_ps,
            "remaining_capture_paths": remaining_capture_paths,
        },
        "topology": {
            "i2c_bus3": i2c_bus3,
            "i2c_bus4": i2c_bus4,
            "rkcif_mipi_lvds": rkcif0_proc,
            "rkcif_mipi_lvds2": rkcif2_proc,
            "v4l2_fmt_video1": fmt_cam0,
            "v4l2_fmt_video12": fmt_cam1,
            "ctrls_v4l_subdev10": ctrls_subdev10,
            "ctrls_v4l_subdev5": ctrls_subdev5,
        },
        "capture_diagnostics": src.last_capture_diagnostics,
        "sync_summary_ms": {
            "max_allowed_ms": max_sync_delta_ms,
            "min_ms": float(min(sync_deltas)),
            "max_ms": float(max(sync_deltas)),
            "mean_ms": float(sum(sync_deltas) / len(sync_deltas)),
        },
        "pairs": pair_records,
        "artifacts": {
            "cam0_latest_png": str(cam0_png),
            "cam1_latest_png": str(cam1_png),
        },
        "checks": checks,
    }

    report_path = output_dir / "hw_check_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Live RV1126B dual-camera hardware & sync check")
    ap.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    ap.add_argument("--adb", default="adb")
    ap.add_argument("--ssh-host", help="Run check over Wi-Fi/LAN SSH instead of USB ADB (e.g. 192.168.0.23)")
    ap.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", type=Path)
    ap.add_argument("--ssh", default="ssh")
    ap.add_argument("--output-dir", type=Path, default=Path("artifacts/hw_check"))
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--stream-skip", type=int, default=2)
    ap.add_argument("--max-sync-delta-ms", type=float, default=16.7)
    ap.add_argument("--cam0-flip", default="hv")
    ap.add_argument("--cam1-flip", default="hv")
    args = ap.parse_args()

    report = run_hw_check(
        serial=args.serial,
        adb_bin=args.adb,
        output_dir=args.output_dir,
        count=args.count,
        stream_skip=args.stream_skip,
        max_sync_delta_ms=args.max_sync_delta_ms,
        cam0_flip=args.cam0_flip,
        cam1_flip=args.cam1_flip,
        ssh_host=args.ssh_host,
        ssh_user=args.ssh_user,
        ssh_port=args.ssh_port,
        ssh_key=args.ssh_key,
        ssh_bin=args.ssh,
    )
    print(json.dumps({"sync_summary_ms": report["sync_summary_ms"], "checks": report["checks"], "post_health": report["post_health"]}, indent=2))
    return 0 if report["checks"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
