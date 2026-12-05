"""Freeze the NIR25 indices and verify native and wire declarations offline."""
from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
import re
import struct
import subprocess
from typing import Annotated, get_args, get_origin, get_type_hints

import pytest

from dualvision import spec_25pt as contract

_ROOT = Path(__file__).resolve().parents[2]
_HEADER = _ROOT / "edge/nir25_contract.h"
_SPEC = _ROOT / "docs/SPEC_25PT_NIR.md"
_ENUMS = {
    contract.LandmarkIndex: ("nir25_landmark_index", "NIR25_"),
    contract.TargetId: ("nir25_target_id", "NIR25_TARGET_"),
    contract.PointSource: ("nir25_point_source", "NIR25_SOURCE_"),
    contract.CutoffReason: ("nir25_cutoff_reason", "NIR25_CUTOFF_"),
    contract.GuidanceFlag: ("nir25_guidance_flag", "NIR25_GUIDANCE_"),
    contract.MessageKind: ("nir25_message_kind", "NIR25_"),
}
_MODELS = {
    contract.Observation2D: "observation_2d",
    contract.ViewObservation: "view_observation",
    contract.GateInput: "gate_input",
    contract.FrameInput: "frame_input",
    contract.SolvedPoint: "solved_point",
    contract.TargetGeometry: "target_geometry",
    contract.SafetyResult: "safety_result",
    contract.FrameResult: "frame_result",
}
_C_TYPES = {
    bool: "bool",
    float: "double",
    contract.UInt8: "uint8_t",
    contract.UInt32: "uint32_t",
    contract.UInt64: "uint64_t",
    contract.TargetId: "uint8_t",
    contract.PointSource: "uint8_t",
    contract.CutoffReason: "uint32_t",
    contract.GuidanceFlag: "uint32_t",
    **{model: f"nir25_{name}_t" for model, name in _MODELS.items()},
}
_SCALAR_TYPES = {
    "bool": ("?", "boolean"),
    "double": ("d", "number"),
    "uint8_t": ("B", "integer"),
    "uint32_t": ("I", "integer"),
    "uint64_t": ("Q", "integer"),
}
_C_ARRAYS = {"": 1, "[3]": 3, "[NIR25_POINT_COUNT]": contract.POINT_COUNT}


def _header_declarations() -> str:
    return re.sub(r"/\*.*?\*/", "", _HEADER.read_text(), flags=re.S)


def _members(model: type) -> list[tuple[str, str, str]]:
    annotations = get_type_hints(model, include_extras=True)
    members = []
    for field in fields(model):
        annotation = annotations[field.name]
        if annotation == contract.Vec3:
            members.append(("double", field.name, "[3]"))
        elif get_origin(annotation) is Annotated and annotation not in _C_TYPES:
            array_type, count = get_args(annotation)
            item_type, end = get_args(array_type)
            assert get_origin(array_type) is tuple and end is Ellipsis
            assert count == contract.POINT_COUNT
            members.append((_C_TYPES[item_type], field.name, "[NIR25_POINT_COUNT]"))
        else:
            members.append((_C_TYPES[annotation], field.name, ""))
    return members


def test_landmark_order_groups_and_thresholds_are_frozen() -> None:
    anatomy = (
        "LEFT_INNER_CANTHUS", "LEFT_OUTER_CANTHUS", "RIGHT_INNER_CANTHUS", "RIGHT_OUTER_CANTHUS",
        "NASION", "NASAL_BRIDGE_MIDPOINT", "NOSE_TIP", "LEFT_ALAR_OUTER_EDGE", "RIGHT_ALAR_OUTER_EDGE",
        "LEFT_MOUTH_CORNER", "RIGHT_MOUTH_CORNER", "UPPER_LIP_MIDPOINT", "CHIN_TIP",
        "LEFT_ZYGOMATIC_PROMINENCE", "RIGHT_ZYGOMATIC_PROMINENCE",
        "LEFT_TRAGUS", "LEFT_UPPER_HELIX", "RIGHT_TRAGUS", "RIGHT_UPPER_HELIX",
        "STERNAL_NOTCH", "ANTERIOR_NECK_MIDPOINT", "LEFT_UPPER_LATERAL_NECK", "RIGHT_UPPER_LATERAL_NECK",
        "LEFT_NECK_SHOULDER_JUNCTION", "RIGHT_NECK_SHOULDER_JUNCTION",
    )
    expected = [(f"P{i}_{name}", i) for i, name in enumerate(anatomy)]
    assert list(contract.LandmarkIndex.__members__.items()) == expected
    spec_text = _SPEC.read_text(encoding="utf-8")
    assert [(name, int(index)) for index, name in re.findall(r"^\| P(\d+) \| `(\w+)` \|", spec_text, re.M)] == expected
    assert contract.POINT_COUNT == 25
    assert contract.SKULL_COUNT == 19
    assert contract.NECK_COUNT == 6
    assert contract.SKULL_INDICES == tuple(range(19))
    assert contract.NECK_INDICES == tuple(range(19, 25))
    assert contract.MIN_SKULL_COMMON_POINTS == 4
    assert contract.MAX_REPROJ_RMSE_PX == 4.0
    assert contract.MAX_INCIDENCE_DEG == 35.0
    assert contract.EYE_BASE_RADIUS_MM == 15.0
    assert contract.EYE_RECESS_DEPTH_MM == 13.0
    assert contract.DEFAULT_SPOT_REFF_MM == 25.0
    assert contract.NARROW_SPOT_REFF_MM == 15.0
    masks = re.findall(r"^\| `(\w+)` \| `(0x[0-9a-f]+)` \|", spec_text, re.M)
    assert [(name, int(mask, 16)) for name, mask in masks] == list(contract.CutoffReason.__members__.items())
    assert list(contract.CutoffReason) == [1 << i for i in range(10)]
    assert contract.GuidanceFlag.TURN_HEAD == 1


@pytest.mark.parametrize(("compiler", "language", "standard"), [("cc", "c", "c99"), ("c++", "c++", "c++17")])
def test_header_compiles(compiler: str, language: str, standard: str) -> None:
    subprocess.run(
        [compiler, f"-std={standard}", "-Wall", "-Wextra", "-Werror", "-x", language, "-fsyntax-only", str(_HEADER)],
        check=True,
    )


def test_compiled_c_constants_and_enums_match_python(tmp_path: Path) -> None:
    header = _header_declarations()
    groups = ("SKULL_INDICES", "NECK_INDICES")
    constants = {name: value for name, value in vars(contract).items() if name.isupper() and name not in groups}
    expected_macros = {name if name.startswith("NIR25_") else f"NIR25_{name}" for name in (*constants, *groups)}
    macros = set(re.findall(r"^#define (NIR25_\w+)\b", header, re.M))
    assert macros - {"NIR25_CONTRACT_H"} == expected_macros

    checks = []
    for name, value in constants.items():
        symbol = name if name.startswith("NIR25_") else f"NIR25_{name}"
        if isinstance(value, bytes):
            checks.append(f"assert(strcmp({symbol}, {json.dumps(value.decode('ascii'))}) == 0);")
        else:
            checks.append(f"assert({symbol} == {value!r});")

    enums = dict(re.findall(r"enum (nir25_\w+)\s*\{([^}]*)\};", header))
    assert set(enums) == {name for name, _ in _ENUMS.values()}
    for enum_type, (c_name, prefix) in _ENUMS.items():
        expected = {prefix + name: int(value) for name, value in enum_type.__members__.items()}
        assert re.findall(r"^\s*(NIR25_\w+)\s*=", enums[c_name], re.M) == list(expected)
        checks.extend(f"assert({symbol} == {value});" for symbol, value in expected.items())

    for group in groups:
        values = getattr(contract, group)
        array = group.lower()
        indices = ", ".join(map(str, values))
        checks.extend((
            f"const uint8_t {array}[] = NIR25_{group};",
            f"const uint8_t expected_{array}[] = {{ {indices} }};",
            f"assert(sizeof {array} == sizeof expected_{array});",
            f"assert(memcmp({array}, expected_{array}, sizeof {array}) == 0);",
        ))

    probe = tmp_path / "nir25_contract_probe"
    source = '\n'.join([
        '#include "nir25_contract.h"',
        '#include "nir25_contract.h"',  # Check the include guard in a real translation unit.
        '#include <assert.h>',
        '#include <string.h>',
        'int main(void) {',
        *(f'    {check}' for check in checks),
        '    return 0;',
        '}',
        '',
    ])
    subprocess.run(
        ["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-I", str(_HEADER.parent), "-x", "c", "-", "-o", str(probe)],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([str(probe)], check=True)


def test_struct_members_and_packed_wire_lengths_match_python() -> None:
    structs = dict(re.findall(r"typedef struct (nir25_\w+)\s*\{([^}]*)\}\s+\1_t;", _header_declarations()))
    assert set(structs) == {f"nir25_{name}" for name in _MODELS.values()}
    for model, name in _MODELS.items():
        members = [line.strip() for line in structs[f"nir25_{name}"].splitlines() if line.strip()]
        assert members == [f"{c_type} {member}{array};" for c_type, member, array in _members(model)]

    models_by_c_type = {_C_TYPES[model]: model for model in _MODELS}

    def packed_format(model: type) -> str:
        codes = []
        for c_type, _, array in _members(model):
            if c_type in _SCALAR_TYPES:
                code, _ = _SCALAR_TYPES[c_type]
            else:
                code = packed_format(models_by_c_type[c_type])
            codes.append(code * _C_ARRAYS[array])
        return "".join(codes)

    assert struct.calcsize("<4sIIII") == contract.WIRE_HEADER_BYTES
    spec_text = _SPEC.read_text(encoding="utf-8")
    payloads = (
        (contract.MessageKind.FRAME_INPUT, contract.FrameInput, contract.WIRE_INPUT_BYTES),
        (contract.MessageKind.FRAME_RESULT, contract.FrameResult, contract.WIRE_RESULT_BYTES),
    )
    for kind, model, length in payloads:
        assert struct.calcsize("<" + packed_format(model)) == length
        assert f"| `{kind.name}={int(kind)}` | `{model.__name__}` | {length} |" in spec_text


def test_json_schema_matches_shared_records() -> None:
    spec_text = _SPEC.read_text(encoding="utf-8")
    block = re.search(r"^```json\n(.*?)^```", spec_text, re.M | re.S)
    assert block is not None
    schema = json.loads(block[1])
    defs = schema["$defs"]
    assert schema["properties"]["contract_version"] == {"const": contract.NIR25_CONTRACT_VERSION}
    assert schema["properties"]["message_kind"]["enum"] == list(contract.MessageKind)
    assert [branch["properties"] for branch in schema["oneOf"]] == [
        {"message_kind": {"const": contract.MessageKind.FRAME_INPUT}, "payload": {"$ref": "#/$defs/frame_input"}},
        {"message_kind": {"const": contract.MessageKind.FRAME_RESULT}, "payload": {"$ref": "#/$defs/frame_result"}},
    ]
    target_ids = [int(value) for value in contract.TargetId]
    assert target_ids == list(range(defs["target_id"]["minimum"], defs["target_id"]["maximum"] + 1))
    assert defs["time_us"]["maximum"] == contract.MAX_TIMESTAMP_US
    assert defs["u32"]["maximum"] == 2**32 - 1
    safety = defs["safety_result"]["properties"]
    assert safety["skull_common_count"]["maximum"] == contract.SKULL_COUNT
    assert safety["cutoff_reasons"]["maximum"] == sum(contract.CutoffReason)
    assert safety["guidance_flags"]["maximum"] == sum(contract.GuidanceFlag)
    assert defs["solved_point"]["properties"]["source"]["enum"] == list(contract.PointSource)

    def resolve(field_schema: dict) -> dict:
        if "$ref" in field_schema:
            name = field_schema["$ref"].removeprefix("#/$defs/")
            return {**defs[name], **field_schema}
        return field_schema

    record_refs = {_C_TYPES[model]: f"#/$defs/{name}" for model, name in _MODELS.items()}
    for model, name in _MODELS.items():
        model_schema = defs[name]
        assert model_schema["type"] == "object"
        assert model_schema["additionalProperties"] is False
        members = _members(model)
        assert model_schema["required"] == [member for _, member, _ in members]
        assert list(model_schema["properties"]) == model_schema["required"]
        for c_type, member, array in members:
            definition = resolve(model_schema["properties"][member])
            if array:
                assert definition["type"] == "array"
                assert definition["minItems"] == definition["maxItems"] == _C_ARRAYS[array]
                definition = resolve(definition["items"])
            if c_type in record_refs:
                assert definition["$ref"] == record_refs[c_type]
            else:
                assert definition["type"] == _SCALAR_TYPES[c_type][1]
