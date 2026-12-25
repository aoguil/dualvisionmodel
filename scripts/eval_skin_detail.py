#!/usr/bin/env python3
"""Evaluate a native stereo RAW10 or PNG pair, with optional SSH capture."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dualvision.capture import (  # noqa: E402
    CAM0_DEFAULTS, CAM1_DEFAULTS, RV1126BSshFrameSource, load_exposure_config, unpack_rkcif_raw10,
)
from dualvision.edge_bridge import load_calibration_any  # noqa: E402
from dualvision.skin_detail import analyze_skin_pair, compare_bracket_reports  # noqa: E402


CAMERAS = {"cam0": CAM0_DEFAULTS, "cam1": CAM1_DEFAULTS}


class SkinDetailSshSource(RV1126BSshFrameSource):
    """Retain the existing source's selected buffers for full-precision rendering."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selected_buffers = {}

    def _pull_selected_frames(self, remote_path, *args, **kwargs):
        buffers = super()._pull_selected_frames(remote_path, *args, **kwargs)
        self.selected_buffers[Path(remote_path).stem] = buffers
        return buffers


def _load_offline(directory):
    images, raw, metadata = {}, {}, {}
    for key, defaults in CAMERAS.items():
        png = directory / f"{key}.png"
        source = directory / f"{key}.raw"
        sidecar = directory / f"{key}.json"
        meta = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else {}
        if not isinstance(meta, dict):
            raise ValueError(f"{sidecar} must contain a JSON object")
        if png.is_file():
            image = cv2.imread(str(png), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode {png}")
            images[key], raw[key] = image, None
        elif source.is_file():
            width = int(meta.get("width", defaults["width"]))
            height = int(meta.get("height", defaults["height"]))
            if min(width, height) < 1:
                raise ValueError(f"Invalid RAW dimensions for {key}")
            data = source.read_bytes()
            layout = meta.get("raw_layout", "rkcif")
            if layout == "uint16le":
                mosaic = np.frombuffer(data, dtype="<u2").reshape(height, width)
            elif layout == "rkcif":
                mosaic = unpack_rkcif_raw10(data, width, height, meta.get("stride"))
            else:
                raise ValueError(f"Unknown RAW layout {layout!r} in {sidecar}")
            meta.setdefault("auto_exposure", False)
            meta.setdefault("auto_wb", False)
            images[key], raw[key] = None, mosaic
        else:
            raise FileNotFoundError(f"Expected {png} or {source}")
        metadata[key] = meta
    return images, raw, metadata


def _exposure_tiers(args):
    saved = load_exposure_config()
    base = {f"{key}_{setting}": getattr(args, f"{key}_{setting}")
            for key in CAMERAS for setting in ("exposure", "gain")}
    base = {key: saved.get(key) if value is None else value for key, value in base.items()}
    if not args.bracket:
        return {"fullres": base}
    if any(base[f"{key}_exposure"] is None or base[f"{key}_exposure"] < 2 for key in CAMERAS):
        raise ValueError("Bracketing requires both base exposures to be at least 2, via flags or captures/exposure.json")
    tiers = {}
    for label, factor in (("low", .7), ("base", 1.0), ("high", 1.3)):
        controls = base.copy()
        for key in CAMERAS:
            value = base[f"{key}_exposure"]
            step = max(1, round(value * abs(factor - 1))) if factor != 1 else 0
            controls[f"{key}_exposure"] = value + (step if factor >= 1 else -step)
        tiers[label] = controls
    return tiers


def _capture_tiers(args):
    tiers = _exposure_tiers(args)
    first = next(iter(tiers.values()))
    captured = {}
    with SkinDetailSshSource(args.capture_ssh, identity_file=args.ssh_key,
                             auto_exposure=False, auto_wb=False, **first) as source:
        hold = getattr(source, "hold_capture_session", None)
        with hold() if callable(hold) else nullcontext(None) as session:
            for index, (label, controls) in enumerate(tiers.items()):
                for name, value in controls.items():
                    setattr(source, name, value)
                if session is not None and index > 0:
                    for command in source.build_safe_subdev_ctrl_cmds(**controls):
                        source._run_adb_shell(command)
                pair = (session or source).capture_pair()
                captured_utc = datetime.now(timezone.utc).isoformat()
                mosaics, metadata = {}, {}
                for key, defaults in CAMERAS.items():
                    frame = getattr(pair, key)
                    position = frame.raw_metadata["buffer_pos"]
                    raw_bytes = source.selected_buffers[key][position]
                    mosaics[key] = unpack_rkcif_raw10(
                        raw_bytes, defaults["width"], defaults["height"], defaults["stride"])
                    metadata[key] = {
                        **frame.raw_metadata, "pixelformat": defaults["pixelformat"],
                        "exposure": controls[f"{key}_exposure"], "gain": controls[f"{key}_gain"],
                        "auto_exposure": False, "auto_wb": False, "gamma": source.gamma,
                        "captured_utc": captured_utc, "timestamp_ms": frame.timestamp_ms,
                        "sync_delta_ms": pair.sync_delta_ms,
                    }
                captured[label] = mosaics, metadata
    return captured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input-dir", type=Path,
                      help="Directory containing cam0/cam1 PNG or Rockchip packed RAW files")
    mode.add_argument("--capture-ssh", metavar="HOST")
    parser.add_argument("--calib", type=Path, help="Stereo calibration JSON or DVSC file")
    parser.add_argument("--output-dir", type=Path, default=Path("captures/skin_detail"))
    parser.add_argument("--demosaic", choices=("ea", "bilinear"), default="ea")
    parser.add_argument("--ssh-key", type=Path)
    for key in CAMERAS:
        parser.add_argument(f"--{key}-exposure", type=int, metavar="LINES")
        parser.add_argument(f"--{key}-gain", type=int, metavar="VALUE")
    parser.add_argument("--bracket", action="store_true", help="Capture low, base, and high exposures")
    args = parser.parse_args(argv)
    if args.capture_ssh and os.getenv("DUALVISION_OFFLINE") == "1":
        parser.error("SSH capture is disabled by DUALVISION_OFFLINE=1")
    if args.input_dir and (args.bracket or args.ssh_key or any(
            getattr(args, f"{key}_{setting}") is not None
            for key in CAMERAS for setting in ("exposure", "gain"))):
        parser.error("Bracket, SSH key, and sensor controls require --capture-ssh")
    try:
        calib = load_calibration_any(args.calib) if args.calib else None
        if args.input_dir:
            images, raw, metadata = _load_offline(args.input_dir)
            captures = {"fullres": (raw, metadata)}
        else:
            images = dict.fromkeys(CAMERAS)
            captures = _capture_tiers(args)
        reports = []
        for label, (raw, metadata) in captures.items():
            dest = args.output_dir / label if args.bracket else args.output_dir
            reports.append(analyze_skin_pair(
                images["cam0"], images["cam1"], calib=calib, label=label,
                cam0_raw10=raw["cam0"], cam1_raw10=raw["cam1"],
                cam0_meta=metadata["cam0"], cam1_meta=metadata["cam1"],
                output_dir=dest, demosaic_method=args.demosaic,
            ))
            print(dest / "skin_detail_report.json")
        if args.bracket:
            dest = args.output_dir / "skin_detail_bracket.json"
            dest.write_text(json.dumps(compare_bracket_reports(reports), indent=2) + "\n", encoding="utf-8")
            print(dest)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
