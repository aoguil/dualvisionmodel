#!/usr/bin/env python3
"""Turnkey RKNN-Toolkit2 converter for Route-1 RV1126B head+neck TFLite models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MANIFEST = _ROOT / "artifacts/edge_models/model_manifest.json"


def convert_one(entry: dict, name: str, *, quant: str, dataset: Path | None, platform: str) -> int:
    """Convert one TFLite model from the prepared manifest to a .rknn binary."""
    try:
        from rknn.api import RKNN  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            "rknn-toolkit2 is not installed in this environment (expected x86_64 Linux or RV1126B RKNN SDK container).\n"
            f"Run on your RKNN-Toolkit2 v2.3.x host after executing `python scripts/prepare_rknn_models.py`.\n"
            f"Import error: {exc}",
            file=sys.stderr,
        )
        return 2

    tflite_path = Path(entry["tflite_path"])
    out_path = Path(entry["rknn_target_path"])
    if not tflite_path.is_file():
        print(f"Missing TFLite file for {name}: {tflite_path}", file=sys.stderr)
        return 1

    do_quant = quant == "i8"
    if do_quant and (dataset is None or not dataset.is_file()):
        print(f"[{name}] No calibration dataset provided; falling back to fp16")
        do_quant = False

    cfg = entry["rknn_config"]
    rknn = RKNN(verbose=True)
    try:
        rc = rknn.config(
            mean_values=cfg["mean_values"],
            std_values=cfg["std_values"],
            target_platform=platform,
        )
        if rc != 0:
            print(f"[{name}] rknn.config failed: {rc}", file=sys.stderr)
            return 1
        if rknn.load_tflite(model=str(tflite_path)) != 0:
            print(f"[{name}] rknn.load_tflite failed", file=sys.stderr)
            return 1
        build_kw = {"do_quantization": do_quant}
        if do_quant and dataset is not None:
            build_kw["dataset"] = str(dataset)
        if rknn.build(**build_kw) != 0:
            print(f"[{name}] rknn.build failed", file=sys.stderr)
            return 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if rknn.export_rknn(str(out_path)) != 0:
            print(f"[{name}] rknn.export_rknn failed", file=sys.stderr)
            return 1
        print(f"[{name}] OK -> {out_path} ({out_path.stat().st_size} bytes)")
    finally:
        rknn.release()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("pose_detector", "pose_landmarks", "selfie_multiclass", "all"),
        default="all",
    )
    parser.add_argument("--quant", choices=("i8", "fp"), default="i8")
    parser.add_argument("--dataset", type=Path, help="Calibration image list (.txt) for INT8 quantization")
    parser.add_argument("--platform", default="rv1126b")
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    if not args.manifest.is_file():
        print(f"Manifest missing: {args.manifest}. Run scripts/prepare_rknn_models.py first.", file=sys.stderr)
        return 1
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    models = manifest["models"]
    targets = list(models.keys()) if args.model == "all" else [args.model]
    for name in targets:
        rc = convert_one(models[name], name, quant=args.quant, dataset=args.dataset, platform=args.platform)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
