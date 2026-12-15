"""Dual-camera capture, raw VICAP unpacking, timestamp pairing, and FrameSource API."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_ADB_SERIAL = "3e3544311e0fa78f"
DEFAULT_SSH_USER = "root"
DEFAULT_SSH_KEY = "~/.ssh/rv1126b_ed25519"

DEFAULT_EXPOSURE_CONFIG_PATH = Path("captures/exposure.json")

CAM0_DEFAULTS: dict[str, Any] = {
    "sensor_id": "cam0_sc530ai",
    "device": "/dev/video1",
    "subdev": "/dev/v4l-subdev10",
    "width": 2880,
    "height": 1616,
    "stride": 3840,
    "pixelformat": "BG10",
    "flip": "hv",
    "black_level": 64.0,
}

CAM1_DEFAULTS: dict[str, Any] = {
    "sensor_id": "cam1_gc2093",
    "device": "/dev/video12",
    "subdev": "/dev/v4l-subdev5",
    "width": 1920,
    "height": 1080,
    "stride": 2560,
    "pixelformat": "RG10",
    "flip": "hv",
    "black_level": 64.0,
}

_BAYER_TO_CV2: dict[str, int] = {
    "BG10": cv2.COLOR_BAYER_BGGR2BGR,
    "BGGR": cv2.COLOR_BAYER_BGGR2BGR,
    "RG10": cv2.COLOR_BAYER_RGGB2BGR,
    "RGGB": cv2.COLOR_BAYER_RGGB2BGR,
    "GB10": cv2.COLOR_BAYER_GBRG2BGR,
    "GBRG": cv2.COLOR_BAYER_GBRG2BGR,
    "GR10": cv2.COLOR_BAYER_GRBG2BGR,
    "GRBG": cv2.COLOR_BAYER_GRBG2BGR,
}

_V4L2_VERBOSE_RE = re.compile(
    r"idx:\s*(\d+)\s+seq:\s*(\d+)\s+bytesused:\s*(\d+)\s+ts:\s*(\d+\.\d+)"
)
_V4L2_WH_RE = re.compile(r"Width/Height\s*:\s*(\d+)\s*/\s*(\d+)")
_V4L2_PIXFMT_RE = re.compile(r"Pixel Format\s*:\s*'([A-Z0-9]{4})'")
_V4L2_BPL_RE = re.compile(r"Bytes per Line\s*:\s*(\d+)")


def parse_v4l2_fmt_video(output_text: str) -> dict[str, Any] | None:
    """Parse ``v4l2-ctl --get-fmt-video`` into width, height, stride, and pixelformat."""
    m_wh = _V4L2_WH_RE.search(output_text)
    if not m_wh:
        return None
    width, height = int(m_wh.group(1)), int(m_wh.group(2))
    if width < 320 or height < 240 or width % 4 != 0:
        return None
    m_pf = _V4L2_PIXFMT_RE.search(output_text)
    pixfmt = m_pf.group(1).upper() if m_pf else ""
    if pixfmt not in _BAYER_TO_CV2:
        return None
    min_bpl = (width * 5) // 4
    m_bpl = _V4L2_BPL_RE.search(output_text)
    stride = int(m_bpl.group(1)) if m_bpl else ((min_bpl + 255) // 256) * 256
    if stride < min_bpl:
        stride = ((min_bpl + 255) // 256) * 256
    return {"width": width, "height": height, "stride": stride, "pixelformat": pixfmt}


@dataclass
class CameraFrame:
    """Single camera frame in normalized upright BGR uint8 format."""

    sensor_id: str
    image_bgr: np.ndarray
    timestamp_ms: float
    frame_index: int
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StereoFramePair:
    """Timestamp-paired heterogeneous stereo frame pair."""

    pair_id: int
    cam0: CameraFrame
    cam1: CameraFrame
    sync_delta_ms: float
    source_mode: str


class FrameSource(ABC):
    """Abstract dual-camera frame source."""

    @abstractmethod
    def capture_pair(self, max_sync_delta_ms: float = 17.0) -> StereoFramePair:
        """Capture and return a single synchronized stereo frame pair."""

    def capture_sequence(
        self,
        count: int,
        max_sync_delta_ms: float = 17.0,
    ) -> list[StereoFramePair]:
        """Capture ``count`` stereo pairs."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        return [self.capture_pair(max_sync_delta_ms=max_sync_delta_ms) for _ in range(count)]

    def close(self) -> None:
        """Release any underlying resources."""

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def unpack_rkcif_raw10(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    stride: int | None = None,
) -> np.ndarray:
    """Unpack Rockchip ``rkcif`` ``compact:enable`` LE40 10-bit Bayer to ``uint16 (H, W)``.

    Four 10-bit pixels are packed contiguously across 5 bytes in little-endian
    40-bit order (``active_bytes = width * 5 // 4``), padded with trailing zero
    bytes to 256-byte row alignment (``stride``).
    """
    if width <= 0 or height <= 0 or width % 4 != 0:
        raise ValueError(f"width ({width}) must be positive multiple of 4 and height ({height}) > 0")

    active_bytes = (width * 5) // 4
    buf = memoryview(raw_bytes)
    if stride is None:
        if len(buf) % height != 0:
            raise ValueError(f"Buffer length {len(buf)} is not divisible by height {height}")
        stride = len(buf) // height

    if stride < active_bytes:
        raise ValueError(f"Stride {stride} < active row bytes {active_bytes}")
    expected_bytes = height * stride
    if len(buf) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes ({height}x{stride}), got {len(buf)}")

    rows = np.frombuffer(buf, dtype=np.uint8).reshape(height, stride)[:, :active_bytes]
    g = rows.reshape(height, width // 4, 5).astype(np.uint16)
    b0, b1, b2, b3, b4 = g[:, :, 0], g[:, :, 1], g[:, :, 2], g[:, :, 3], g[:, :, 4]

    out = np.empty((height, width), dtype=np.uint16)
    out[:, 0::4] = b0 | ((b1 & 0x03) << 8)
    out[:, 1::4] = (b1 >> 2) | ((b2 & 0x0F) << 6)
    out[:, 2::4] = (b2 >> 4) | ((b3 & 0x3F) << 4)
    out[:, 3::4] = (b3 >> 6) | (b4 << 2)
    return out


def unpack_rkcif_raw12(
    raw_bytes: bytes | bytearray | memoryview,
    width: int,
    height: int,
    stride: int | None = None,
) -> np.ndarray:
    """Unpack Rockchip ``rkcif`` ``compact:disable`` low-aligned LE16 12-bit Bayer to 10-bit ``uint16 (H, W)``.

    Each 12-bit pixel occupies 2 bytes little-endian (``[0, 4095]``) and is right-shifted
    by 2 bits into ``[0, 1023]`` so ``demosaic_and_normalize_raw10`` processes RAW10 and
    RAW12 sensors through a unified pipeline.
    """
    if width <= 0 or height <= 0 or width % 2 != 0:
        raise ValueError(f"width ({width}) must be positive even and height ({height}) > 0")
    active_bytes = width * 2
    buf = memoryview(raw_bytes)
    if stride is None:
        if len(buf) % height != 0:
            raise ValueError(f"Buffer length {len(buf)} is not divisible by height {height}")
        stride = len(buf) // height
    if stride < active_bytes:
        raise ValueError(f"Stride {stride} < active row bytes {active_bytes}")
    expected_bytes = height * stride
    if len(buf) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes ({height}x{stride}), got {len(buf)}")
    rows = np.frombuffer(buf, dtype=np.uint8).reshape(height, stride)[:, :active_bytes]
    raw12 = np.ascontiguousarray(rows).view("<u2").reshape(height, width)
    return ((raw12 & 0x0FFF) >> 2).astype(np.uint16, copy=False)


def pack_rkcif_raw10(raw10: np.ndarray, stride: int | None = None) -> bytes:
    """Pack ``uint16 (H, W)`` 10-bit values ``[0, 1023]`` into ``rkcif`` LE40 bytes."""
    arr = np.asarray(raw10)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    height, width = arr.shape
    if width % 4 != 0:
        raise ValueError(f"width ({width}) must be a multiple of 4")
    if not np.issubdtype(arr.dtype, np.integer) or arr.min(initial=0) < 0 or arr.max(initial=0) > 1023:
        raise ValueError("raw10 pixel values must be integers in [0, 1023]")
    arr = arr.astype(np.uint16, copy=False)

    active_bytes = (width * 5) // 4
    if stride is None:
        stride = ((active_bytes + 255) // 256) * 256
    if stride < active_bytes:
        raise ValueError(f"stride ({stride}) < active_bytes ({active_bytes})")

    p0 = arr[:, 0::4]
    p1 = arr[:, 1::4]
    p2 = arr[:, 2::4]
    p3 = arr[:, 3::4]

    packed = np.empty((height, width // 4, 5), dtype=np.uint8)
    packed[:, :, 0] = (p0 & 0xFF).astype(np.uint8)
    packed[:, :, 1] = (((p0 >> 8) & 0x03) | ((p1 & 0x3F) << 2)).astype(np.uint8)
    packed[:, :, 2] = (((p1 >> 6) & 0x0F) | ((p2 & 0x0F) << 4)).astype(np.uint8)
    packed[:, :, 3] = (((p2 >> 4) & 0x3F) | ((p3 & 0x03) << 6)).astype(np.uint8)
    packed[:, :, 4] = ((p3 >> 2) & 0xFF).astype(np.uint8)

    rows = np.zeros((height, stride), dtype=np.uint8)
    rows[:, :active_bytes] = packed.reshape(height, active_bytes)
    return rows.tobytes()


def apply_flip(image: np.ndarray, flip: str = "none") -> np.ndarray:
    """Apply post-demosaic orientation normalization (``none``, ``h``, ``v``, ``hv``/``180``)."""
    mode = (flip or "none").lower().strip()
    if mode == "none":
        return image
    if mode == "h":
        return cv2.flip(image, 1)
    if mode == "v":
        return cv2.flip(image, 0)
    if mode in ("hv", "vh", "180", "rot180", "rotate_180"):
        return cv2.rotate(image, cv2.ROTATE_180)
    raise ValueError(f"Unsupported flip mode {flip!r}; expected one of none, h, v, hv, 180")


def estimate_raw10_black_level(raw10: np.ndarray, black_level: float | str = 64.0) -> float:
    """Resolve 10-bit sensor black pedestal (explicit float or ``'auto'`` 0.1% dark percentile)."""
    if isinstance(black_level, str):
        mode = black_level.strip().lower()
        if mode == "auto":
            bayer = np.asarray(raw10)
            sub = bayer[::4, ::4] if bayer.ndim == 2 and bayer.shape[0] >= 64 and bayer.shape[1] >= 64 else bayer
            p01 = float(np.percentile(sub, 0.1))
            return float(np.clip(min(64.0, p01), 0.0, 128.0))
        return float(mode)
    return float(max(0.0, float(black_level)))


def load_exposure_config(path: str | Path = DEFAULT_EXPOSURE_CONFIG_PATH) -> dict[str, int | None]:
    """Load saved RV1126B sensor exposure/gain settings from JSON if present."""
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, int | None] = {}
    for k in ("cam0_exposure", "cam0_gain", "cam1_exposure", "cam1_gain"):
        if data.get(k) is not None:
            out[k] = int(data[k])
    return out


def demosaic_and_normalize_raw10(
    raw10: np.ndarray,
    pixelformat: str,
    flip: str = "none",
    auto_wb: bool = True,
    gamma: float = 2.2,
    auto_exposure: bool = True,
    black_level: float | str = 0.0,
) -> np.ndarray:
    """Demosaic 10-bit Bayer ``(H, W)`` to normalized upright ``uint8 (H, W, 3)`` BGR."""
    fmt = pixelformat.upper().strip()
    if fmt not in _BAYER_TO_CV2:
        raise ValueError(f"Unsupported Bayer pixelformat {pixelformat!r}")
    bayer = np.asarray(raw10, dtype=np.uint16)
    if bayer.ndim != 2:
        raise ValueError(f"Expected 2D raw10 array, got shape {bayer.shape}")

    # Scale 10-bit [0, 1023] -> 16-bit [0, 65472] to preserve bit precision during cvtColor
    bayer_u16 = np.clip(bayer, 0, 1023) << 6
    bgr_u16 = cv2.cvtColor(bayer_u16, _BAYER_TO_CV2[fmt])

    img = bgr_u16.astype(np.float32) / (1023.0 * 64.0)
    bl_10bit = estimate_raw10_black_level(bayer, black_level)
    if bl_10bit > 0.0:
        bl = bl_10bit / 1023.0
        img = np.clip((img - bl) / max(1e-6, 1.0 - bl), 0.0, 1.0)
    else:
        img = np.clip(img, 0.0, 1.0)

    if auto_exposure:
        sub = img[::4, ::4] if img.shape[0] >= 128 and img.shape[1] >= 128 else img
        lum = 0.114 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.299 * sub[:, :, 2]
        p995 = float(np.percentile(lum, 99.5))
        if 0.015 < p995 < 0.85:
            gain = min(6.0, 0.92 / p995)
            img = np.clip(img * gain, 0.0, 1.0)

    if auto_wb:
        sub = img[::4, ::4] if img.shape[0] >= 128 and img.shape[1] >= 128 else img
        ch_means = sub.reshape(-1, 3).mean(axis=0)
        if np.all(ch_means > 1e-4):
            gray_mean = float(ch_means.mean())
            gains = np.clip(gray_mean / ch_means, 0.4, 2.5).astype(np.float32)
            img = np.clip(img * gains[None, None, :], 0.0, 1.0)

    if gamma != 1.0 and gamma > 0.0:
        img = np.power(np.clip(img, 0.0, 1.0), 1.0 / float(gamma))

    bgr_u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    return apply_flip(bgr_u8, flip=flip)


def parse_v4l2_verbose_timestamps(
    output_text: str,
    stream_skip: int = 0,
    stream_count: int | None = None,
) -> list[dict[str, Any]]:
    """Parse ``v4l2-ctl --verbose`` frame lines, keeping saved frames ``seq >= stream_skip``."""
    all_entries: list[dict[str, Any]] = []
    for m in _V4L2_VERBOSE_RE.finditer(output_text):
        idx_val = int(m.group(1))
        seq_val = int(m.group(2))
        bytesused = int(m.group(3))
        ts_sec = float(m.group(4))
        all_entries.append(
            {
                "idx": idx_val,
                "seq": seq_val,
                "bytesused": bytesused,
                "ts_sec": ts_sec,
                "timestamp_ms": ts_sec * 1000.0,
            }
        )

    kept = [e for e in all_entries if e["seq"] >= stream_skip]
    if stream_count is not None:
        n_keep = int(stream_count)
        if n_keep <= 0:
            return []
        kept = kept[-n_keep:]
    return kept


def pair_frames_by_timestamp(
    cam0_frames: Sequence[CameraFrame],
    cam1_frames: Sequence[CameraFrame],
    max_sync_delta_ms: float = 17.0,
    source_mode: str = "adb_vicap_raw",
) -> list[StereoFramePair]:
    """One-to-one optimal nearest-timestamp pairing within ``max_sync_delta_ms``."""
    if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
        raise ValueError("max_sync_delta_ms must be finite and nonnegative")
    if not cam0_frames or not cam1_frames:
        return []

    ts0 = np.array([f.timestamp_ms for f in cam0_frames], dtype=np.float64)
    ts1 = np.array([f.timestamp_ms for f in cam1_frames], dtype=np.float64)
    if not np.isfinite(ts0).all() or not np.isfinite(ts1).all():
        raise ValueError("Frame timestamps must be finite")
    diff = np.abs(ts0[:, None] - ts1[None, :])

    # Penalize pairs exceeding max_sync_delta_ms so linear_sum_assignment avoids them
    large_penalty = float(max_sync_delta_ms) * 1000.0 + float(diff.max()) + 1e6
    cost = np.where(diff <= max_sync_delta_ms, diff, large_penalty)
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[float, int, int, float]] = []
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        dt = float(diff[r, c])
        if dt <= max_sync_delta_ms:
            matched.append((cam0_frames[r].timestamp_ms, r, c, dt))

    matched.sort(key=lambda item: item[0])
    pairs: list[StereoFramePair] = []
    for pair_id, (_, r, c, dt) in enumerate(matched):
        pairs.append(
            StereoFramePair(
                pair_id=pair_id,
                cam0=cam0_frames[r],
                cam1=cam1_frames[c],
                sync_delta_ms=dt,
                source_mode=source_mode,
            )
        )
    return pairs


class FixtureFrameSource(FrameSource):
    """Deterministic offline frame source reading paired images or raw frames from disk."""

    def __init__(
        self,
        fixture_dir: str | Path,
        loop: bool = True,
        cam0_flip: str = "none",
        cam1_flip: str = "none",
    ) -> None:
        self.fixture_dir = Path(fixture_dir)
        if not self.fixture_dir.is_dir():
            raise FileNotFoundError(f"Fixture directory does not exist: {self.fixture_dir}")
        self.loop = loop
        self.cam0_flip = cam0_flip
        self.cam1_flip = cam1_flip
        self._pairs_spec = self._discover_pairs()
        if not self._pairs_spec:
            raise ValueError(f"No stereo pairs discovered in {self.fixture_dir}")
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._pairs_spec)

    def reset(self) -> None:
        self._cursor = 0

    def _discover_pairs(self) -> list[dict[str, Any]]:
        for manifest_name in ("manifest.json", "pairs.json", "metadata.json"):
            manifest_path = self.fixture_dir / manifest_name
            if manifest_path.is_file():
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                raw_pairs = data["pairs"] if isinstance(data, dict) and "pairs" in data else data
                if not isinstance(raw_pairs, list):
                    raise ValueError(f"Expected list of pairs in {manifest_path}")
                specs: list[dict[str, Any]] = []
                for idx, entry in enumerate(raw_pairs):
                    spec = dict(entry)
                    spec.setdefault("pair_id", idx)
                    specs.append(spec)
                return specs

        cam0_dir = self.fixture_dir / "cam0"
        cam1_dir = self.fixture_dir / "cam1"
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".raw"}
        if cam0_dir.is_dir() and cam1_dir.is_dir():
            files0 = sorted(p for p in cam0_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
            files1 = sorted(p for p in cam1_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
        else:
            files0 = sorted(
                p for p in self.fixture_dir.iterdir()
                if p.is_file() and p.name.startswith("cam0") and p.suffix.lower() in exts
            )
            files1 = sorted(
                p for p in self.fixture_dir.iterdir()
                if p.is_file() and p.name.startswith("cam1") and p.suffix.lower() in exts
            )

        if len(files0) != len(files1):
            raise ValueError(
                f"Mismatched fixture pair counts in {self.fixture_dir}: {len(files0)} cam0 vs {len(files1)} cam1"
            )

        specs = []
        for idx, (f0, f1) in enumerate(zip(files0, files1)):
            ts = idx * (1000.0 / 30.0)
            specs.append(
                {
                    "pair_id": idx,
                    "cam0_path": str(f0.relative_to(self.fixture_dir)),
                    "cam1_path": str(f1.relative_to(self.fixture_dir)),
                    "cam0_timestamp_ms": ts,
                    "cam1_timestamp_ms": ts,
                }
            )
        return specs

    def _load_image(self, spec: dict[str, Any], key: str, defaults: dict[str, Any], flip_override: str) -> np.ndarray:
        path = Path(spec[f"{key}_path"])
        if not path.is_absolute():
            path = self.fixture_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Fixture frame file missing: {path}")

        if path.suffix.lower() == ".raw":
            width = int(spec.get(f"{key}_width", defaults["width"]))
            height = int(spec.get(f"{key}_height", defaults["height"]))
            stride = spec.get(f"{key}_stride", defaults["stride"])
            stride = None if stride is None else int(stride)
            pixfmt = str(spec.get(f"{key}_pixelformat", defaults["pixelformat"]))
            flip = str(spec.get(f"{key}_flip", flip_override))
            raw10 = unpack_rkcif_raw10(path.read_bytes(), width=width, height=height, stride=stride)
            return demosaic_and_normalize_raw10(raw10, pixelformat=pixfmt, flip=flip)

        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image file: {path}")
        flip = str(spec.get(f"{key}_flip", flip_override))
        return apply_flip(img, flip=flip)

    def _build_pair(self, spec: dict[str, Any]) -> StereoFramePair:
        img0 = self._load_image(spec, "cam0", CAM0_DEFAULTS, self.cam0_flip)
        img1 = self._load_image(spec, "cam1", CAM1_DEFAULTS, self.cam1_flip)
        ts0 = float(spec.get("cam0_timestamp_ms", 0.0))
        ts1 = float(spec.get("cam1_timestamp_ms", ts0))
        if not np.isfinite([ts0, ts1]).all():
            raise ValueError("Fixture timestamps must be finite")
        sync_delta = abs(ts0 - ts1)
        pair_id = int(spec.get("pair_id", 0))
        cam0 = CameraFrame(
            sensor_id="cam0_sc530ai",
            image_bgr=img0,
            timestamp_ms=ts0,
            frame_index=int(spec.get("cam0_frame_index", pair_id)),
            raw_metadata={"path": str(spec["cam0_path"]), "shape": list(img0.shape)},
        )
        cam1 = CameraFrame(
            sensor_id="cam1_gc2093",
            image_bgr=img1,
            timestamp_ms=ts1,
            frame_index=int(spec.get("cam1_frame_index", pair_id)),
            raw_metadata={"path": str(spec["cam1_path"]), "shape": list(img1.shape)},
        )
        return StereoFramePair(
            pair_id=pair_id,
            cam0=cam0,
            cam1=cam1,
            sync_delta_ms=sync_delta,
            source_mode="fixture",
        )

    def capture_pair(self, max_sync_delta_ms: float = 17.0) -> StereoFramePair:
        if self._cursor >= len(self._pairs_spec):
            if not self.loop:
                raise StopIteration("All fixture stereo pairs consumed")
            self._cursor = 0
        if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
            raise ValueError("max_sync_delta_ms must be finite and nonnegative")
        spec = self._pairs_spec[self._cursor]
        pair = self._build_pair(spec)
        if pair.sync_delta_ms > max_sync_delta_ms:
            raise RuntimeError(
                f"Fixture pair {pair.pair_id} sync_delta_ms={pair.sync_delta_ms:.3f} > {max_sync_delta_ms}"
            )
        self._cursor += 1
        return pair

    def capture_sequence(
        self,
        count: int,
        max_sync_delta_ms: float = 17.0,
    ) -> list[StereoFramePair]:
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if not self.loop and (self._cursor + count > len(self._pairs_spec)):
            raise RuntimeError(
                f"Requested {count} fixture pairs from cursor {self._cursor}, only {len(self._pairs_spec)} available"
            )
        return [self.capture_pair(max_sync_delta_ms=max_sync_delta_ms) for _ in range(count)]


class RV1126BAdbFrameSource(FrameSource):
    """Live USB-ADB dual-camera capture source for RV1126B (sc530ai + gc2093).

    Safely manages ``rkipc`` and ``21d20000.vpss`` runtime PM state, runs
    simultaneous finite ``v4l2-ctl`` VICAP capture on ``/dev/video1`` and
    ``/dev/video12``, pairs frames by nearest monotonic timestamp, demosaics
    10-bit Bayer raw frames, normalizes orientation via post-demosaic flip,
    and persistently restores ``rkipc`` via ``start-stop-daemon``.
    """

    VPSS_RUNTIME_STATUS_PATH = "/sys/devices/platform/21d20000.vpss/power/runtime_status"
    CAPTURE_LOCK_PATH = "/tmp/dualvision_capture.lock"
    CAPTURE_FILES = ("/tmp/cam0.raw", "/tmp/cam1.raw", "/tmp/cam0.log", "/tmp/cam1.log")
    SOURCE_MODE = "adb_vicap_raw"
    TRANSPORT_NAME = "adb"

    def __init__(
        self,
        serial: str = DEFAULT_ADB_SERIAL,
        adb_bin: str = "adb",
        cam0_flip: str = "hv",
        cam1_flip: str = "hv",
        stream_skip: int = 2,
        capture_margin: int = 8,
        auto_wb: bool = True,
        auto_exposure: bool = True,
        gamma: float = 2.2,
        cam0_exposure: int | None = None,
        cam0_gain: int | None = None,
        cam1_exposure: int | None = None,
        cam1_gain: int | None = None,
        cam0_black_level: float | str | None = None,
        cam1_black_level: float | str | None = None,
        restore_rkipc: bool = True,
        timeout_s: float = 30.0,
    ) -> None:
        self.serial = serial
        self.adb_bin = adb_bin
        self.cam0_flip = cam0_flip
        self.cam1_flip = cam1_flip
        self.stream_skip = int(stream_skip)
        self.capture_margin = int(capture_margin)
        if self.stream_skip < 0 or self.capture_margin < 0:
            raise ValueError("stream_skip and capture_margin must be nonnegative")
        self.auto_wb = auto_wb
        self.auto_exposure = auto_exposure
        self.gamma = float(gamma)
        self.cam0_exposure = cam0_exposure
        self.cam0_gain = cam0_gain
        self.cam1_exposure = cam1_exposure
        self.cam1_gain = cam1_gain
        self.cam0_black_level = CAM0_DEFAULTS["black_level"] if cam0_black_level is None else cam0_black_level
        self.cam1_black_level = CAM1_DEFAULTS["black_level"] if cam1_black_level is None else cam1_black_level
        self.restore_rkipc = restore_rkipc
        self.timeout_s = float(timeout_s)
        self.last_capture_diagnostics: dict[str, Any] = {}

    def _adb_base(self) -> list[str]:
        return [self.adb_bin, "-s", self.serial]

    def _run_adb_shell(self, shell_cmd: str, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        cmd = [*self._adb_base(), "shell", shell_cmd]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout or self.timeout_s,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"ADB shell failed (rc={proc.returncode}): {shell_cmd}\n"
                f"stdout={proc.stdout.strip()}\nstderr={proc.stderr.strip()}"
            )
        return proc

    def _get_remote_file_size(self, remote_path: str) -> int:
        res = self._run_adb_shell(f"wc -c {remote_path}")
        parts = res.stdout.strip().split()
        if not parts:
            raise RuntimeError(f"Empty wc -c output for {remote_path}")
        return int(parts[0])

    def _pull_file(self, remote_path: str, local_path: Path, timeout: float | None = None) -> bytes:
        cmd = [*self._adb_base(), "pull", remote_path, str(local_path)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout or self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ADB pull failed (rc={proc.returncode}): {remote_path} -> {local_path}\n"
                f"stdout={proc.stdout.strip()}\nstderr={proc.stderr.strip()}"
            )
        if not local_path.is_file():
            raise RuntimeError(f"ADB pull reported success but local file missing: {local_path}")
        return local_path.read_bytes()

    def get_vpss_runtime_status(self) -> str:
        res = self._run_adb_shell(f"cat {self.VPSS_RUNTIME_STATUS_PATH}")
        return res.stdout.strip()

    def is_rkipc_running(self) -> bool:
        res = self._run_adb_shell("ps | grep '[r]kipc'", check=False)
        return res.returncode == 0 and bool(res.stdout.strip())

    def stop_rkipc_safely(self, settle_timeout_s: float = 8.0) -> dict[str, Any]:
        """Stop ``rkipc`` via ``RkLunch-stop.sh`` and wait until VPSS PM suspends."""
        status_before = self.get_vpss_runtime_status()
        if status_before == "error":
            raise RuntimeError(
                f"{self.VPSS_RUNTIME_STATUS_PATH} is already 'error' (PM -22 lockup); reboot board first."
            )

        was_running = self.is_rkipc_running()
        if was_running:
            self._run_adb_shell("sh /oem/usr/bin/RkLunch-stop.sh")
            # Wait >= 2.0s for kernel rkvpss_stream_stop + vsys_release + PM suspend
            time.sleep(2.0)

        deadline = time.monotonic() + settle_timeout_s
        status_after = self.get_vpss_runtime_status()
        while status_after not in ("suspended", "active") and time.monotonic() < deadline:
            if status_after == "error":
                raise RuntimeError(
                    f"{self.VPSS_RUNTIME_STATUS_PATH} entered 'error' during rkipc teardown."
                )
            time.sleep(0.25)
            status_after = self.get_vpss_runtime_status()

        if was_running:
            while status_after != "suspended" and time.monotonic() < deadline:
                if status_after == "error":
                    raise RuntimeError(
                        f"{self.VPSS_RUNTIME_STATUS_PATH} entered 'error' waiting for 'suspended'."
                    )
                time.sleep(0.25)
                status_after = self.get_vpss_runtime_status()
            if status_after != "suspended":
                raise RuntimeError(
                    f"VPSS did not reach 'suspended' after RkLunch-stop.sh (status={status_after!r})"
                )

        return {
            "rkipc_was_running": was_running,
            "vpss_status_before": status_before,
            "vpss_status_after_stop": status_after,
        }

    def start_rkipc_persistently(self, verify_timeout_s: float = 8.0) -> dict[str, Any]:
        """Restart ``rkipc`` via ``start-stop-daemon`` so ADB disconnect SIGHUP cannot kill it."""
        time.sleep(1.0)
        self._run_adb_shell(
            "[ -f /etc/profile.d/RkEnv.sh ] && . /etc/profile.d/RkEnv.sh; "
            "export rt_vo_disable_vop=0; "
            "/sbin/start-stop-daemon -S -b -x /oem/usr/bin/rkipc -- -a /oem/usr/share/iqfiles"
        )
        deadline = time.monotonic() + verify_timeout_s
        time.sleep(2.5)
        running = self.is_rkipc_running()
        vpss_status = self.get_vpss_runtime_status()
        while (not running or vpss_status != "active") and time.monotonic() < deadline:
            if vpss_status == "error":
                raise RuntimeError("VPSS entered 'error' while restoring rkipc.")
            time.sleep(0.4)
            running = self.is_rkipc_running()
            vpss_status = self.get_vpss_runtime_status()

        if not running or vpss_status != "active":
            raise RuntimeError(
                f"Failed to verify healthy rkipc restore: running={running}, vpss_status={vpss_status!r}"
            )
        return {"rkipc_running_after": running, "vpss_status_after": vpss_status}

    @staticmethod
    def build_safe_subdev_ctrl_cmds(
        cam0_exposure: int | None = None,
        cam0_gain: int | None = None,
        cam1_exposure: int | None = None,
        cam1_gain: int | None = None,
    ) -> list[str]:
        """Build safe subdev exposure/gain commands (never modifies hflip/vflip)."""
        cmds: list[str] = []
        c0_parts: list[str] = []
        if cam0_exposure is not None:
            c0_parts.append(f"exposure={int(cam0_exposure)}")
        if cam0_gain is not None:
            c0_parts.append(f"analogue_gain={int(cam0_gain)}")
        if c0_parts:
            cmds.append(f"v4l2-ctl -d {CAM0_DEFAULTS['subdev']} --set-ctrl={','.join(c0_parts)}")

        c1_parts: list[str] = []
        if cam1_exposure is not None:
            c1_parts.append(f"exposure={int(cam1_exposure)}")
        if cam1_gain is not None:
            c1_parts.append(f"analogue_gain={int(cam1_gain)}")
        if c1_parts:
            cmds.append(f"v4l2-ctl -d {CAM1_DEFAULTS['subdev']} --set-ctrl={','.join(c1_parts)}")
        return cmds

    @staticmethod
    def build_simultaneous_capture_cmd(stream_skip: int, stream_count: int) -> str:
        """Build simultaneous finite VICAP capture shell command for cam0 + cam1."""
        return (
            f"v4l2-ctl -d {CAM0_DEFAULTS['device']} --stream-mmap=3 "
            f"--stream-skip={int(stream_skip)} --stream-count={int(stream_count)} "
            f"--stream-to=/tmp/cam0.raw --verbose > /tmp/cam0.log 2>&1 & P0=$!; "
            f"v4l2-ctl -d {CAM1_DEFAULTS['device']} --stream-mmap=3 "
            f"--stream-skip={int(stream_skip)} --stream-count={int(stream_count)} "
            f"--stream-to=/tmp/cam1.raw --verbose > /tmp/cam1.log 2>&1 & P1=$!; "
            "wait $P0; RC0=$?; wait $P1; RC1=$?; "
            "echo \"RC0=$RC0 RC1=$RC1\"; "
            "test $RC0 -eq 0 && test $RC1 -eq 0"
        )

    def _pull_selected_frames(
        self,
        remote_path: str,
        frame_bytes: int,
        positions: Sequence[int],
        expected_total_bytes: int,
        local_dir: Path,
        timeout: float,
    ) -> dict[int, bytes]:
        raw_bytes = self._pull_file(remote_path, local_dir / Path(remote_path).name, timeout=timeout)
        if len(raw_bytes) != expected_total_bytes:
            raise RuntimeError(
                f"{Path(remote_path).stem} raw size mismatch: expected {expected_total_bytes} B, got {len(raw_bytes)} B"
            )
        view = memoryview(raw_bytes)
        return {
            int(pos): bytes(view[int(pos) * frame_bytes:(int(pos) + 1) * frame_bytes])
            for pos in sorted(set(int(p) for p in positions))
        }

    @contextmanager
    def hold_capture_session(self, max_duration_s: float = 60.0):
        """Hold a board capture session: claim lock, stop ``rkipc`` once, set exposure, allow N bursts, restore in ``finally``."""
        if max_duration_s <= 0:
            raise ValueError(f"max_duration_s must be positive, got {max_duration_s}")
        lock = self.CAPTURE_LOCK_PATH
        capture_files = " ".join(self.CAPTURE_FILES)
        locked = self._run_adb_shell(f"(set -C; : > {lock}) && printf 'locked\\n'", check=False)
        if locked.returncode != 0 or locked.stdout.strip() != "locked":
            raise RuntimeError(f"Could not claim the board capture lock {lock}: {locked.stderr.strip()}")

        was_running = False
        stop_info: dict[str, Any] | None = None
        restore_info: dict[str, Any] = {}
        session_active = False
        try:
            busy = self._run_adb_shell(
                "ps | grep '[v]4l2-ctl' || true; "
                f"for f in {capture_files}; do "
                "if [ -e \"$f\" ]; then printf '%s\\n' \"$f\"; fi; done",
            )
            if busy.stdout.strip():
                raise RuntimeError(f"The board has active streaming or existing capture files: {busy.stdout.strip()}")

            was_running = self.is_rkipc_running()
            stop_info = self.stop_rkipc_safely()
            for ctrl_cmd in self.build_safe_subdev_ctrl_cmds(
                self.cam0_exposure, self.cam0_gain, self.cam1_exposure, self.cam1_gain
            ):
                self._run_adb_shell(ctrl_cmd)

            session = HeldCaptureSession(self, max_duration_s=max_duration_s, stop_info=stop_info)
            session_active = True
            yield session
        finally:
            cleanup_err: Exception | None = None
            try:
                if session_active:
                    cleared = self._run_adb_shell(f"rm -f {capture_files} && printf 'cleared\\n'", check=False)
                    if cleared.returncode != 0 or cleared.stdout.strip() != "cleared":
                        cleanup_err = RuntimeError("Could not verify removal of the board capture files")
            finally:
                try:
                    if self.restore_rkipc and was_running and (stop_info is not None or not self.is_rkipc_running()):
                        restore_info = self.start_rkipc_persistently()
                finally:
                    released = self._run_adb_shell(f"rm -f {lock} && printf 'released\\n'", check=False)
                    if released.returncode != 0 or released.stdout.strip() != "released":
                        if cleanup_err is None:
                            cleanup_err = RuntimeError(f"Could not verify release of board capture lock {lock}")
            if self.last_capture_diagnostics:
                self.last_capture_diagnostics["restore_info"] = restore_info
            if cleanup_err is not None:
                raise cleanup_err

    def _resolve_live_camera_specs(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Probe active V4L2 formats on /dev/video1 & /dev/video12, falling back to defaults."""
        cam0 = dict(CAM0_DEFAULTS)
        cam1 = dict(CAM1_DEFAULTS)
        try:
            probe = self._run_adb_shell(
                f"v4l2-ctl -d {cam0['device']} --get-fmt-video 2>/dev/null; "
                "printf '__CAM1_FMT__\\n'; "
                f"v4l2-ctl -d {cam1['device']} --get-fmt-video 2>/dev/null",
                check=False,
            )
            if probe.returncode == 0 and "__CAM1_FMT__" in probe.stdout:
                part0, part1 = probe.stdout.split("__CAM1_FMT__", 1)
                parsed0 = parse_v4l2_fmt_video(part0)
                parsed1 = parse_v4l2_fmt_video(part1)
                if parsed0 is not None:
                    cam0.update(parsed0)
                    if (parsed0["width"], parsed0["height"], parsed0["pixelformat"]) == (3840, 2160, "RG10"):
                        cam0["sensor_id"] = "cam0_gc8613"
                        cam0["flip"] = "none"
                    elif (parsed0["width"], parsed0["height"], parsed0["pixelformat"]) != (
                        CAM0_DEFAULTS["width"], CAM0_DEFAULTS["height"], CAM0_DEFAULTS["pixelformat"]
                    ):
                        cam0["sensor_id"] = f"cam0_{parsed0['width']}x{parsed0['height']}_{parsed0['pixelformat'].lower()}"
                if parsed1 is not None:
                    cam1.update(parsed1)
                    if (parsed1["width"], parsed1["height"], parsed1["pixelformat"]) != (
                        CAM1_DEFAULTS["width"], CAM1_DEFAULTS["height"], CAM1_DEFAULTS["pixelformat"]
                    ):
                        cam1["sensor_id"] = f"cam1_{parsed1['width']}x{parsed1['height']}_{parsed1['pixelformat'].lower()}"
        except Exception:
            pass
        return cam0, cam1

    def _burst_locked(
        self,
        count: int,
        max_sync_delta_ms: float = 17.0,
        capture_margin: int | None = None,
        stop_info: dict[str, Any] | None = None,
    ) -> list[StereoFramePair]:
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
            raise ValueError("max_sync_delta_ms must be finite and nonnegative")

        margin = self.capture_margin if capture_margin is None else int(capture_margin)
        if margin < 0:
            raise ValueError(f"capture_margin must be nonnegative, got {margin}")

        cam0_spec, cam1_spec = self._resolve_live_camera_specs()
        stream_count = count + margin
        frame0_bytes = cam0_spec["height"] * cam0_spec["stride"]
        frame1_bytes = cam1_spec["height"] * cam1_spec["stride"]
        expected0_bytes = stream_count * frame0_bytes
        expected1_bytes = stream_count * frame1_bytes

        capture_files = " ".join(self.CAPTURE_FILES)
        try:
            cap_cmd = self.build_simultaneous_capture_cmd(
                stream_skip=self.stream_skip,
                stream_count=stream_count,
            )
            self._run_adb_shell(cap_cmd, timeout=max(self.timeout_s, 15.0 + stream_count * 0.25))

            log0 = self._run_adb_shell("cat /tmp/cam0.log").stdout
            log1 = self._run_adb_shell("cat /tmp/cam1.log").stdout

            remote_size0 = self._get_remote_file_size("/tmp/cam0.raw")
            remote_size1 = self._get_remote_file_size("/tmp/cam1.raw")
            if remote_size0 != expected0_bytes:
                raise RuntimeError(
                    f"Remote /tmp/cam0.raw size mismatch: expected {expected0_bytes} B, got {remote_size0} B"
                )
            if remote_size1 != expected1_bytes:
                raise RuntimeError(
                    f"Remote /tmp/cam1.raw size mismatch: expected {expected1_bytes} B, got {remote_size1} B"
                )

            ts_entries0 = parse_v4l2_verbose_timestamps(
                log0, stream_skip=self.stream_skip, stream_count=stream_count
            )
            ts_entries1 = parse_v4l2_verbose_timestamps(
                log1, stream_skip=self.stream_skip, stream_count=stream_count
            )
            if len(ts_entries0) != stream_count or len(ts_entries1) != stream_count:
                raise RuntimeError(
                    f"Timestamp count mismatch: cam0={len(ts_entries0)}, cam1={len(ts_entries1)}, expected={stream_count}"
                )

            cam0_stubs = [
                CameraFrame(
                    sensor_id=cam0_spec["sensor_id"],
                    image_bgr=np.empty((0,), dtype=np.uint8),
                    timestamp_ms=entry["timestamp_ms"],
                    frame_index=entry["seq"],
                    raw_metadata={"buffer_pos": pos, **entry},
                )
                for pos, entry in enumerate(ts_entries0)
            ]
            cam1_stubs = [
                CameraFrame(
                    sensor_id=cam1_spec["sensor_id"],
                    image_bgr=np.empty((0,), dtype=np.uint8),
                    timestamp_ms=entry["timestamp_ms"],
                    frame_index=entry["seq"],
                    raw_metadata={"buffer_pos": pos, **entry},
                )
                for pos, entry in enumerate(ts_entries1)
            ]

            matched_stubs = pair_frames_by_timestamp(
                cam0_stubs,
                cam1_stubs,
                max_sync_delta_ms=max_sync_delta_ms,
                source_mode=self.SOURCE_MODE,
            )
            if len(matched_stubs) < count:
                raise RuntimeError(
                    f"Only matched {len(matched_stubs)}/{count} pairs within {max_sync_delta_ms} ms; "
                    f"ts0={[round(e['timestamp_ms'], 3) for e in ts_entries0]}, "
                    f"ts1={[round(e['timestamp_ms'], 3) for e in ts_entries1]}"
                )

            selected_stubs = matched_stubs[:count]
            pos0_needed = [int(p.cam0.raw_metadata["buffer_pos"]) for p in selected_stubs]
            pos1_needed = [int(p.cam1.raw_metadata["buffer_pos"]) for p in selected_stubs]

            with tempfile.TemporaryDirectory(prefix="dualvision_adb_") as local_tmp:
                tmp_dir = Path(local_tmp)
                pull_timeout = max(self.timeout_s, 60.0 + count * 15.0)
                cam0_chunks = self._pull_selected_frames(
                    "/tmp/cam0.raw",
                    frame_bytes=frame0_bytes,
                    positions=pos0_needed,
                    expected_total_bytes=expected0_bytes,
                    local_dir=tmp_dir,
                    timeout=pull_timeout,
                )
                cam1_chunks = self._pull_selected_frames(
                    "/tmp/cam1.raw",
                    frame_bytes=frame1_bytes,
                    positions=pos1_needed,
                    expected_total_bytes=expected1_bytes,
                    local_dir=tmp_dir,
                    timeout=pull_timeout,
                )
        finally:
            cleared = self._run_adb_shell(f"rm -f {capture_files} && printf 'cleared\\n'", check=False)
            if cleared.returncode != 0 or cleared.stdout.strip() != "cleared":
                raise RuntimeError("Could not verify removal of the board capture files")

        pairs: list[StereoFramePair] = []
        for out_idx, stub_pair in enumerate(selected_stubs):
            pos0 = int(stub_pair.cam0.raw_metadata["buffer_pos"])
            pos1 = int(stub_pair.cam1.raw_metadata["buffer_pos"])
            chunk0 = cam0_chunks[pos0]
            chunk1 = cam1_chunks[pos1]

            raw10_0 = unpack_rkcif_raw10(
                chunk0,
                width=cam0_spec["width"],
                height=cam0_spec["height"],
                stride=cam0_spec["stride"],
            )
            raw10_1 = unpack_rkcif_raw10(
                chunk1,
                width=cam1_spec["width"],
                height=cam1_spec["height"],
                stride=cam1_spec["stride"],
            )

            bl0 = estimate_raw10_black_level(raw10_0, self.cam0_black_level)
            bl1 = estimate_raw10_black_level(raw10_1, self.cam1_black_level)
            eff_cam0_flip = (
                cam0_spec["flip"]
                if (cam0_spec.get("sensor_id") == "cam0_gc8613" and self.cam0_flip == CAM0_DEFAULTS["flip"])
                else self.cam0_flip
            )
            bgr0 = demosaic_and_normalize_raw10(
                raw10_0,
                pixelformat=cam0_spec["pixelformat"],
                flip=eff_cam0_flip,
                auto_wb=self.auto_wb,
                gamma=self.gamma,
                auto_exposure=self.auto_exposure,
                black_level=bl0,
            )
            bgr1 = demosaic_and_normalize_raw10(
                raw10_1,
                pixelformat=cam1_spec["pixelformat"],
                flip=self.cam1_flip,
                auto_wb=self.auto_wb,
                gamma=self.gamma,
                auto_exposure=self.auto_exposure,
                black_level=bl1,
            )

            cam0_frame = CameraFrame(
                sensor_id=cam0_spec["sensor_id"],
                image_bgr=bgr0,
                timestamp_ms=stub_pair.cam0.timestamp_ms,
                frame_index=stub_pair.cam0.frame_index,
                raw_metadata={
                    **stub_pair.cam0.raw_metadata,
                    "pixelformat": cam0_spec["pixelformat"],
                    "raw10_min": int(raw10_0.min()),
                    "raw10_max": int(raw10_0.max()),
                    "raw10_mean": float(raw10_0.mean()),
                    "black_level": float(bl0),
                    "flip": eff_cam0_flip,
                },
            )
            cam1_frame = CameraFrame(
                sensor_id=cam1_spec["sensor_id"],
                image_bgr=bgr1,
                timestamp_ms=stub_pair.cam1.timestamp_ms,
                frame_index=stub_pair.cam1.frame_index,
                raw_metadata={
                    **stub_pair.cam1.raw_metadata,
                    "pixelformat": cam1_spec["pixelformat"],
                    "raw10_min": int(raw10_1.min()),
                    "raw10_max": int(raw10_1.max()),
                    "raw10_mean": float(raw10_1.mean()),
                    "black_level": float(bl1),
                    "flip": self.cam1_flip,
                },
            )
            pairs.append(
                StereoFramePair(
                    pair_id=out_idx,
                    cam0=cam0_frame,
                    cam1=cam1_frame,
                    sync_delta_ms=stub_pair.sync_delta_ms,
                    source_mode=self.SOURCE_MODE,
                )
            )

        self.last_capture_diagnostics = {
            "transport": self.TRANSPORT_NAME,
            "serial": self.serial,
            "stream_skip": self.stream_skip,
            "stream_count": stream_count,
            "stop_info": stop_info,
            "restore_info": {},
            "cam0_timestamps_ms": [e["timestamp_ms"] for e in ts_entries0],
            "cam1_timestamps_ms": [e["timestamp_ms"] for e in ts_entries1],
            "matched_sync_deltas_ms": [p.sync_delta_ms for p in pairs],
        }
        return pairs

    def capture_sequence(
        self,
        count: int,
        max_sync_delta_ms: float = 17.0,
    ) -> list[StereoFramePair]:
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        if not np.isfinite(max_sync_delta_ms) or max_sync_delta_ms < 0:
            raise ValueError("max_sync_delta_ms must be finite and nonnegative")
        with self.hold_capture_session() as sess:
            return sess.burst(count=count, max_sync_delta_ms=max_sync_delta_ms, capture_margin=self.capture_margin)

    def capture_pair(self, max_sync_delta_ms: float = 17.0) -> StereoFramePair:
        return self.capture_sequence(count=1, max_sync_delta_ms=max_sync_delta_ms)[0]


class HeldCaptureSession:
    """Active board capture session keeping ``rkipc`` stopped across multiple bursts."""

    def __init__(
        self,
        source: RV1126BAdbFrameSource,
        *,
        max_duration_s: float = 60.0,
        stop_info: dict[str, Any] | None = None,
    ) -> None:
        self._source = source
        self._deadline = time.monotonic() + float(max_duration_s)
        self._stop_info = stop_info
        self.burst_count = 0

    def remaining_s(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def burst(
        self,
        count: int = 1,
        max_sync_delta_ms: float = 17.0,
        capture_margin: int | None = 5,
    ) -> list[StereoFramePair]:
        if time.monotonic() > self._deadline:
            raise RuntimeError("Capture session max duration exceeded")
        pairs = self._source._burst_locked(
            count=count,
            max_sync_delta_ms=max_sync_delta_ms,
            capture_margin=capture_margin,
            stop_info=self._stop_info,
        )
        self.burst_count += 1
        return pairs

    def capture_pair(
        self,
        max_sync_delta_ms: float = 17.0,
        capture_margin: int | None = 5,
    ) -> StereoFramePair:
        return self.burst(count=1, max_sync_delta_ms=max_sync_delta_ms, capture_margin=capture_margin)[0]


class RV1126BSshFrameSource(RV1126BAdbFrameSource):
    """Live Wi-Fi/LAN SSH dual-camera capture source for RV1126B (sc530ai + gc2093).

    Uses the exact same board-side capture lock, ``rkipc``/VPSS safe teardown &
    ``start-stop-daemon`` restore protocol, and timestamp pairing as
    :class:`RV1126BAdbFrameSource`, while streaming only the matched raw frames
    over SSH ``dd`` to keep Wi-Fi transfers fast and SFTP-independent.
    """

    SOURCE_MODE = "ssh_vicap_raw"
    TRANSPORT_NAME = "ssh"

    def __init__(
        self,
        host: str,
        user: str | None = DEFAULT_SSH_USER,
        port: int = 22,
        identity_file: str | Path | None = None,
        ssh_bin: str = "ssh",
        connect_timeout_s: float = 5.0,
        **kwargs: Any,
    ) -> None:
        host_clean = str(host).strip()
        if not host_clean:
            raise ValueError("host must be a non-empty hostname or IP address")
        if int(port) <= 0 or int(port) > 65535:
            raise ValueError(f"port must be in 1..65535, got {port}")
        self.host = host_clean
        self.user = None if ("@" in host_clean or not user) else str(user).strip()
        self.port = int(port)
        self.ssh_bin = str(ssh_bin)
        self.connect_timeout_s = max(1, int(round(float(connect_timeout_s))))
        if identity_file is not None:
            resolved_key = Path(identity_file).expanduser()
            if not resolved_key.is_file():
                raise FileNotFoundError(f"SSH identity file does not exist: {resolved_key}")
            self.identity_file: Path | None = resolved_key
        else:
            default_key = Path(DEFAULT_SSH_KEY).expanduser()
            try:
                has_default = default_key.is_file()
            except OSError:
                has_default = False
            self.identity_file = default_key if has_default else None
        self.ssh_target = self.host if self.user is None else f"{self.user}@{self.host}"
        kwargs.pop("serial", None)
        kwargs.pop("adb_bin", None)
        super().__init__(serial=f"ssh:{self.ssh_target}", **kwargs)

    def _ssh_base(self) -> list[str]:
        cmd = [
            self.ssh_bin,
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={self.connect_timeout_s}",
            "-o", "StrictHostKeyChecking=accept-new",
        ]
        if self.port != 22:
            cmd.extend(["-p", str(self.port)])
        if self.identity_file is not None:
            cmd.extend(["-i", str(self.identity_file), "-o", "IdentitiesOnly=yes"])
        cmd.append(self.ssh_target)
        return cmd

    def _run_adb_shell(
        self,
        shell_cmd: str,
        check: bool = True,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [*self._ssh_base(), shell_cmd]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout or self.timeout_s,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"SSH command failed (rc={proc.returncode}): {shell_cmd}\n"
                f"stdout={proc.stdout.strip()}\nstderr={proc.stderr.strip()}"
            )
        return proc

    def _pull_file(self, remote_path: str, local_path: Path, timeout: float | None = None) -> bytes:
        cmd = [*self._ssh_base(), f"cat {shlex.quote(remote_path)}"]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=False,
            timeout=timeout or self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"SSH file pull failed (rc={proc.returncode}): {remote_path} -> {local_path}\n"
                f"stderr={stderr_txt}"
            )
        local_path.write_bytes(proc.stdout)
        return proc.stdout

    def _pull_selected_frames(
        self,
        remote_path: str,
        frame_bytes: int,
        positions: Sequence[int],
        expected_total_bytes: int,
        local_dir: Path,
        timeout: float,
    ) -> dict[int, bytes]:
        del expected_total_bytes, local_dir
        unique_positions = sorted(set(int(p) for p in positions))
        if not unique_positions:
            return {}
        pos_list = " ".join(str(p) for p in unique_positions)
        remote_cmd = (
            f"for p in {pos_list}; do "
            f"dd if={shlex.quote(remote_path)} bs={int(frame_bytes)} skip=$p count=1 2>/dev/null || exit 1; "
            "done"
        )
        cmd = [*self._ssh_base(), remote_cmd]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=False,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            stderr_txt = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"SSH selective frame pull failed (rc={proc.returncode}) for {remote_path}: {stderr_txt}"
            )
        expected_selected = len(unique_positions) * int(frame_bytes)
        if len(proc.stdout) != expected_selected:
            raise RuntimeError(
                f"SSH frame stream size mismatch for {remote_path}: "
                f"expected {expected_selected} B for {len(unique_positions)} frame(s), got {len(proc.stdout)} B"
            )
        view = memoryview(proc.stdout)
        return {
            pos: bytes(view[idx * frame_bytes:(idx + 1) * frame_bytes])
            for idx, pos in enumerate(unique_positions)
        }
