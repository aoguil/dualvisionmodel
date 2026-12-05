#!/usr/bin/env python3
"""Sweep RV1126B dual-sensor exposure/gain settings, evaluate contrast & FaceMesh detection, and write captures/exposure.json."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from dualvision.capture import (
    DEFAULT_ADB_SERIAL,
    DEFAULT_EXPOSURE_CONFIG_PATH,
    DEFAULT_SSH_USER,
    RV1126BAdbFrameSource,
    RV1126BSshFrameSource,
)
from dualvision.landmarks import DualViewLandmarkDetector

# 4 presets spanning bright desk -> normal indoor -> dim room -> late-night low light
DEFAULT_CAM0_CANDIDATES: tuple[tuple[int, int], ...] = (
    (600, 128),
    (1200, 192),
    (1600, 320),
    (1640, 576),
)
DEFAULT_CAM1_CANDIDATES: tuple[tuple[int, int], ...] = (
    (560, 64),
    (900, 96),
    (1120, 144),
    (1120, 256),
)


def evaluate_frame_quality(
    image_bgr: np.ndarray,
    raw_metadata: dict[str, Any],
    detector: DualViewLandmarkDetector | None,
) -> dict[str, Any]:
    """Compute raw mean, saturation %, ROI contrast (face bbox or center crop), and MediaPipe detection."""
    h, w = image_bgr.shape[:2]
    sat_pct = float(np.mean(image_bgr >= 252) * 100.0)
    full_std = float(image_bgr.std())
    full_mean = float(image_bgr.mean())

    face_ok = False
    face_width_px = 0.0
    roi = image_bgr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    if detector is not None:
        view = detector.detect_view(image_bgr)
        if view.detected:
            face_ok = True
            x0, y0, x1, y1 = view.bbox_xyxy
            face_width_px = float(max(0.0, x1 - x0))
            ix0 = max(0, min(w - 1, int(round(x0))))
            iy0 = max(0, min(h - 1, int(round(y0))))
            ix1 = max(ix0 + 1, min(w, int(round(x1))))
            iy1 = max(iy0 + 1, min(h, int(round(y1))))
            if (ix1 - ix0) >= 16 and (iy1 - iy0) >= 16:
                roi = image_bgr[iy0:iy1, ix0:ix1]

    roi_std = float(roi.std())
    roi_mean = float(roi.mean())
    raw_mean = float(raw_metadata.get("raw10_mean", 0.0))

    # Score candidate against T0.2 acceptance criteria:
    # 1) sat_pct < 1%, 2) face_detected, 3) roi_std > 25, 4) balanced midtone brightness (~130)
    score = min(roi_std, 65.0) - 0.35 * abs(roi_mean - 130.0)
    if face_ok:
        score += 1000.0
    if roi_std >= 25.0:
        score += 200.0
    if sat_pct >= 1.0:
        score -= 500.0 + 40.0 * sat_pct
    if raw_mean < 72.0:
        score -= 150.0

    return {
        "raw10_mean": round(raw_mean, 2),
        "raw10_max": int(raw_metadata.get("raw10_max", 0)),
        "black_level": float(raw_metadata.get("black_level", 0.0)),
        "sat_pct": round(sat_pct, 3),
        "full_mean": round(full_mean, 2),
        "full_std": round(full_std, 2),
        "roi_mean": round(roi_mean, 2),
        "roi_std": round(roi_std, 2),
        "face_detected": face_ok,
        "face_width_px": round(face_width_px, 1),
        "score": round(score, 2),
    }


def make_source(
    args: argparse.Namespace,
    *,
    cam0_exp: int,
    cam0_gain: int,
    cam1_exp: int,
    cam1_gain: int,
) -> RV1126BAdbFrameSource:
    if args.ssh_host:
        return RV1126BSshFrameSource(
            host=args.ssh_host,
            user=args.ssh_user,
            port=args.ssh_port,
            identity_file=args.ssh_key,
            ssh_bin=args.ssh,
            cam0_exposure=cam0_exp,
            cam0_gain=cam0_gain,
            cam1_exposure=cam1_exp,
            cam1_gain=cam1_gain,
            auto_exposure=not args.no_software_ae,
        )
    return RV1126BAdbFrameSource(
        serial=args.serial,
        adb_bin=args.adb,
        cam0_exposure=cam0_exp,
        cam0_gain=cam0_gain,
        cam1_exposure=cam1_exp,
        cam1_gain=cam1_gain,
        auto_exposure=not args.no_software_ae,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-host", help="RV1126B SSH host/IP (e.g. 192.168.0.23)")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--max-sync-ms", type=float, default=16.7)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXPOSURE_CONFIG_PATH)
    parser.add_argument("--preview-dir", type=Path, default=Path("artifacts/exposure_tune"))
    parser.add_argument("--no-software-ae", action="store_true", help="Disable post-demosaic software gain")
    args = parser.parse_args(argv)

    args.preview_dir.mkdir(parents=True, exist_ok=True)
    cam0_records: list[dict[str, Any]] = []
    cam1_records: list[dict[str, Any]] = []

    print("preset | cam0 (exp,gain) -> raw_mean / sat% / roi_std / face | cam1 (exp,gain) -> raw_mean / sat% / roi_std / face")
    print("-" * 116)

    with DualViewLandmarkDetector() as detector:
        for idx, ((e0, g0), (e1, g1)) in enumerate(zip(DEFAULT_CAM0_CANDIDATES, DEFAULT_CAM1_CANDIDATES)):
            with make_source(args, cam0_exp=e0, cam0_gain=g0, cam1_exp=e1, cam1_gain=g1) as src:
                pair = src.capture_pair(args.max_sync_ms)
            q0 = evaluate_frame_quality(pair.cam0.image_bgr, pair.cam0.raw_metadata, detector)
            q1 = evaluate_frame_quality(pair.cam1.image_bgr, pair.cam1.raw_metadata, detector)
            rec0 = {"preset": idx, "exposure": e0, "gain": g0, **q0}
            rec1 = {"preset": idx, "exposure": e1, "gain": g1, **q1}
            cam0_records.append(rec0)
            cam1_records.append(rec1)
            cv2.imwrite(str(args.preview_dir / f"preset{idx}_cam0_e{e0}_g{g0}.png"), pair.cam0.image_bgr)
            cv2.imwrite(str(args.preview_dir / f"preset{idx}_cam1_e{e1}_g{g1}.png"), pair.cam1.image_bgr)
            print(
                f"  #{idx}   | ({e0:4d},{g0:3d}) -> {q0['raw10_mean']:6.1f} / {q0['sat_pct']:4.2f}% / "
                f"{q0['roi_std']:5.1f} / {str(q0['face_detected']):5s} | "
                f"({e1:4d},{g1:3d}) -> {q1['raw10_mean']:6.1f} / {q1['sat_pct']:4.2f}% / "
                f"{q1['roi_std']:5.1f} / {str(q1['face_detected']):5s}"
            )

        best0 = max(cam0_records, key=lambda r: float(r["score"]))
        best1 = max(cam1_records, key=lambda r: float(r["score"]))

        # Verify combined winning pair and save latest preview images
        with make_source(
            args,
            cam0_exp=int(best0["exposure"]),
            cam0_gain=int(best0["gain"]),
            cam1_exp=int(best1["exposure"]),
            cam1_gain=int(best1["gain"]),
        ) as src:
            final_pair = src.capture_pair(args.max_sync_ms)
        final_q0 = evaluate_frame_quality(final_pair.cam0.image_bgr, final_pair.cam0.raw_metadata, detector)
        final_q1 = evaluate_frame_quality(final_pair.cam1.image_bgr, final_pair.cam1.raw_metadata, detector)
        cv2.imwrite(str(args.preview_dir / "best_cam0.png"), final_pair.cam0.image_bgr)
        cv2.imwrite(str(args.preview_dir / "best_cam1.png"), final_pair.cam1.image_bgr)

    payload = {
        "schema_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cam0_exposure": int(best0["exposure"]),
        "cam0_gain": int(best0["gain"]),
        "cam1_exposure": int(best1["exposure"]),
        "cam1_gain": int(best1["gain"]),
        "verification": {
            "sync_delta_ms": round(float(final_pair.sync_delta_ms), 3),
            "cam0": final_q0,
            "cam1": final_q1,
        },
        "sweep_cam0": cam0_records,
        "sweep_cam1": cam1_records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("-" * 116)
    print(
        f"Recommended -> cam0=({payload['cam0_exposure']}, {payload['cam0_gain']}), "
        f"cam1=({payload['cam1_exposure']}, {payload['cam1_gain']}) saved to {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
