"""Versioned 25-point NIR contract mirrored by ``edge/nir25_contract.h``."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Annotated

NIR25_CONTRACT_VERSION = 1
POINT_COUNT = 25
SKULL_COUNT = 19
NECK_COUNT = 6
SKULL_INDICES = tuple(range(SKULL_COUNT))
NECK_INDICES = tuple(range(SKULL_COUNT, POINT_COUNT))

MIN_SKULL_COMMON_POINTS = 4
MAX_REPROJ_RMSE_PX = 4.0
MAX_INCIDENCE_DEG = 35.0
EYE_BASE_RADIUS_MM = 15.0
EYE_RECESS_DEPTH_MM = 13.0
DEFAULT_SPOT_REFF_MM = 25.0
NARROW_SPOT_REFF_MM = 15.0
GEOMETRY_EPS = 1.0e-6
MAX_TIMESTAMP_US = (1 << 53) - 1

WIRE_MAGIC = b"NI25"
WIRE_HEADER_BYTES = 20
WIRE_INPUT_BYTES = 1753
WIRE_RESULT_BYTES = 764


class LandmarkIndex(IntEnum):
    """Anatomical sides belong to the subject, regardless of the camera view."""

    P0_LEFT_INNER_CANTHUS = 0
    P1_LEFT_OUTER_CANTHUS = 1
    P2_RIGHT_INNER_CANTHUS = 2
    P3_RIGHT_OUTER_CANTHUS = 3
    P4_NASION = 4
    P5_NASAL_BRIDGE_MIDPOINT = 5
    P6_NOSE_TIP = 6
    P7_LEFT_ALAR_OUTER_EDGE = 7
    P8_RIGHT_ALAR_OUTER_EDGE = 8
    P9_LEFT_MOUTH_CORNER = 9
    P10_RIGHT_MOUTH_CORNER = 10
    P11_UPPER_LIP_MIDPOINT = 11
    P12_CHIN_TIP = 12
    P13_LEFT_ZYGOMATIC_PROMINENCE = 13
    P14_RIGHT_ZYGOMATIC_PROMINENCE = 14
    P15_LEFT_TRAGUS = 15
    P16_LEFT_UPPER_HELIX = 16
    P17_RIGHT_TRAGUS = 17
    P18_RIGHT_UPPER_HELIX = 18
    P19_STERNAL_NOTCH = 19
    P20_ANTERIOR_NECK_MIDPOINT = 20
    P21_LEFT_UPPER_LATERAL_NECK = 21
    P22_RIGHT_UPPER_LATERAL_NECK = 22
    P23_LEFT_NECK_SHOULDER_JUNCTION = 23
    P24_RIGHT_NECK_SHOULDER_JUNCTION = 24


class TargetId(IntEnum):
    NONE = 0
    NASOLABIAL_LEFT = 1
    NASOLABIAL_RIGHT = 2
    MOUTH_CORNER_LEFT = 3
    MOUTH_CORNER_RIGHT = 4
    EAR_LEFT = 5
    EAR_RIGHT = 6
    NECK_FRONT = 7
    NECK_LEFT = 8
    NECK_RIGHT = 9


class PointSource(IntEnum):
    MISSING = 0
    TRIANGULATED = 1
    TEMPLATE_FILLED = 2


class CutoffReason(IntFlag):
    NONE = 0
    EYE_SPHERE_INTRUSION = 1 << 0
    TOO_FEW_SKULL_POINTS = 1 << 1
    REPROJ_RMSE_TOO_HIGH = 1 << 2
    NONFINITE_INPUT = 1 << 3
    INVALID_CALIBRATION = 1 << 4
    INVALID_TIMESTAMP = 1 << 5
    INVALID_INPUT = 1 << 6
    INVALID_SKULL_FIT = 1 << 7
    TARGET_UNAVAILABLE = 1 << 8
    INCIDENCE_TOO_LARGE = 1 << 9


class GuidanceFlag(IntFlag):
    NONE = 0
    TURN_HEAD = 1 << 0
    PROFILE_MODEL_EYE = 1 << 1


class MessageKind(IntEnum):
    FRAME_INPUT = 1
    FRAME_RESULT = 2


UInt8 = Annotated[int, "uint8_t"]
UInt32 = Annotated[int, "uint32_t"]
UInt64 = Annotated[int, "uint64_t"]
Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Observation2D:
    u_px: float
    v_px: float
    confidence: float
    glare_weight: float


@dataclass(frozen=True)
class ViewObservation:
    timestamp_us: UInt64
    width_px: UInt32
    height_px: UInt32
    points: Annotated[tuple[Observation2D, ...], POINT_COUNT]


@dataclass(frozen=True)
class GateInput:
    eval_timestamp_us: UInt64
    max_pair_skew_us: UInt64
    max_frame_age_us: UInt64
    min_confidence: float
    spot_reff_mm: float
    head_speed_mm_s: float
    post_eval_delay_s: float
    eyelid_clearance_mm: float
    beam_origin_cam0_mm: Vec3
    beam_direction_cam0: Vec3


@dataclass(frozen=True)
class FrameInput:
    frame_id: UInt32
    calibration_crc32: UInt32
    target_id: TargetId
    cam0: ViewObservation
    cam1: ViewObservation
    gate: GateInput


@dataclass(frozen=True)
class SolvedPoint:
    xyz_cam0_mm: Vec3
    source: PointSource


@dataclass(frozen=True)
class TargetGeometry:
    valid: bool
    center_cam0_mm: Vec3
    normal_cam0: Vec3


@dataclass(frozen=True)
class SafetyResult:
    cutoff_laser: bool
    cutoff_reasons: CutoffReason
    guidance_flags: GuidanceFlag
    skull_common_count: UInt8
    reproj_valid: bool
    reproj_rmse_px: float
    eye_spheres_valid: bool
    left_eye_center_cam0_mm: Vec3
    right_eye_center_cam0_mm: Vec3
    eye_safe_radius_mm: float
    incidence_valid: bool
    incidence_deg: float


@dataclass(frozen=True)
class FrameResult:
    frame_id: UInt32
    target_id: TargetId
    points: Annotated[tuple[SolvedPoint, ...], POINT_COUNT]
    target: TargetGeometry
    safety: SafetyResult
