#!/usr/bin/env python3
"""Extract and inspect RV1126B Route-1 TFLite edge models and emit a conversion manifest."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import zipfile

from mediapipe.tasks.metadata import metadata_schema_py_generated as ms
from mediapipe.tasks.metadata import schema_py_generated as s

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from dualvision.flame_head import load_head_basis, save_head_basis_bin  # noqa: E402

_POSE_TASK_DEFAULT = _ROOT / "assets/models/pose_landmarker_lite.task"
_SELFIE_TFLITE_DEFAULT = _ROOT / "assets/models/selfie_multiclass_256x256.tflite"
_DEFAULT_OUT = _ROOT / "artifacts/edge_models"

_TFLITE_DTYPE_NAMES = {
    0: "FLOAT32",
    1: "FLOAT16",
    2: "INT32",
    3: "UINT8",
    4: "INT64",
    5: "STRING",
    6: "BOOL",
    7: "INT16",
    8: "COMPLEX64",
    9: "INT8",
    16: "FLOAT64",
    17: "COMPLEX128",
    18: "UINT64",
    22: "UINT32",
    23: "UINT16",
    24: "INT4",
}


def inspect_tflite_bytes(buf: bytes) -> dict:
    """Parse input/output tensor metadata and embedded normalization from a TFLite FlatBuffer."""
    model = s.Model.GetRootAsModel(buf, 0)
    if model.SubgraphsLength() < 1:
        raise ValueError("TFLite model has no subgraphs")
    sg = model.Subgraphs(0)

    def _tensor_list(indices: list[int]) -> list[dict]:
        out = []
        for idx in indices:
            t = sg.Tensors(idx)
            out.append(
                {
                    "name": t.Name().decode("utf-8", errors="replace"),
                    "shape": [int(t.Shape(k)) for k in range(t.ShapeLength())],
                    "dtype": _TFLITE_DTYPE_NAMES.get(int(t.Type()), f"TYPE_{int(t.Type())}"),
                }
            )
        return out

    inputs = _tensor_list([int(sg.Inputs(i)) for i in range(sg.InputsLength())])
    outputs = _tensor_list([int(sg.Outputs(i)) for i in range(sg.OutputsLength())])

    norm_mean: list[float] | None = None
    norm_std: list[float] | None = None
    for i in range(model.MetadataLength()):
        md = model.Metadata(i)
        meta_name = md.Name().decode("utf-8", errors="ignore")
        if meta_name in ("TFLITE_METADATA", "TFLITE_MODEL_METADATA"):
            mbuf = model.Buffers(md.Buffer()).DataAsNumpy().tobytes()
            mm = ms.ModelMetadata.GetRootAsModelMetadata(mbuf, 0)
            if mm.SubgraphMetadataLength() > 0:
                sgm = mm.SubgraphMetadata(0)
                if sgm.InputTensorMetadataLength() > 0:
                    tm = sgm.InputTensorMetadata(0)
                    for p in range(tm.ProcessUnitsLength()):
                        pu = tm.ProcessUnits(p)
                        if pu.OptionsType() == ms.ProcessUnitOptions.NormalizationOptions:
                            no = ms.NormalizationOptions()
                            opts = pu.Options()
                            no.Init(opts.Bytes, opts.Pos)
                            norm_mean = [float(no.Mean(k)) for k in range(no.MeanLength())]
                            norm_std = [float(no.Std(k)) for k in range(no.StdLength())]
                            break

    # Default MediaPipe TFLite vision normalization when metadata omits explicit process units
    if norm_mean is None or norm_std is None:
        norm_mean = [127.5, 127.5, 127.5]
        norm_std = [127.5, 127.5, 127.5]
    elif len(norm_mean) == 1 and len(inputs) > 0 and len(inputs[0]["shape"]) == 4:
        c = inputs[0]["shape"][-1]
        norm_mean = norm_mean * c
        norm_std = norm_std * c

    return {
        "inputs": inputs,
        "outputs": outputs,
        "mean_values": norm_mean,
        "std_values": norm_std,
    }


def prepare_rknn_models(
    *,
    pose_task: Path = _POSE_TASK_DEFAULT,
    selfie_tflite: Path = _SELFIE_TFLITE_DEFAULT,
    out_dir: Path = _DEFAULT_OUT,
) -> Path:
    """Extract sub-models from .task bundle and emit model_manifest.json for RKNN-Toolkit2."""
    if not pose_task.is_file():
        raise FileNotFoundError(f"Pose landmarker .task bundle missing: {pose_task}")
    if not selfie_tflite.is_file():
        raise FileNotFoundError(f"Selfie multiclass .tflite missing: {selfie_tflite}")

    tflite_dir = out_dir / "tflite"
    tflite_dir.mkdir(parents=True, exist_ok=True)
    rknn_dir = out_dir / "rknn"
    rknn_dir.mkdir(parents=True, exist_ok=True)

    extracted: dict[str, Path] = {}
    with zipfile.ZipFile(pose_task) as zf:
        for member in ("pose_detector.tflite", "pose_landmarks_detector.tflite"):
            if member not in zf.namelist():
                raise ValueError(f"Expected {member} inside {pose_task}, found {zf.namelist()}")
            dst = tflite_dir / member
            dst.write_bytes(zf.read(member))
            extracted[member.removesuffix(".tflite")] = dst

    selfie_dst = tflite_dir / "selfie_multiclass_256x256.tflite"
    shutil.copy2(selfie_tflite, selfie_dst)
    extracted["selfie_multiclass"] = selfie_dst

    # Recommend [0, 255] UINT8 -> normalized float conversion rules inside RKNN
    entries: dict[str, dict] = {}
    key_map = {
        "pose_detector": "pose_detector",
        "pose_landmarks_detector": "pose_landmarks",
        "selfie_multiclass": "selfie_multiclass",
    }
    for src_name, path in extracted.items():
        short_key = key_map[src_name]
        raw = path.read_bytes()
        meta = inspect_tflite_bytes(raw)
        entries[short_key] = {
            "tflite_path": str(path),
            "rknn_target_path": str(rknn_dir / f"{short_key}_rv1126b.rknn"),
            "size_bytes": len(raw),
            "sha256": sha256(raw).hexdigest(),
            "inputs": meta["inputs"],
            "outputs": meta["outputs"],
            "rknn_config": {
                "target_platform": "rv1126b",
                "mean_values": [meta["mean_values"]],
                "std_values": [meta["std_values"]],
                "recommended_quant": "i8",
            },
        }

    basis_bin_path = save_head_basis_bin(load_head_basis(), out_dir / "ict_head_neck_basis.dvhb")
    manifest = {
        "schema_version": "1.0.0",
        "target_platform": "rv1126b",
        "head_basis_dvhb": {
            "path": str(basis_bin_path),
            "size_bytes": int(basis_bin_path.stat().st_size),
            "sha256": sha256(basis_bin_path.read_bytes()).hexdigest(),
        },
        "models": entries,
    }
    manifest_path = out_dir / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-task", type=Path, default=_POSE_TASK_DEFAULT)
    parser.add_argument("--selfie-tflite", type=Path, default=_SELFIE_TFLITE_DEFAULT)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT)
    args = parser.parse_args(argv)
    manifest_path = prepare_rknn_models(
        pose_task=args.pose_task,
        selfie_tflite=args.selfie_tflite,
        out_dir=args.out_dir,
    )
    print(manifest_path.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
