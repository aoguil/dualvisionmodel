"""Offline alignment audit for versioned `dv_voa_telemetry_snapshot_v1` read-only snapshots.

Strict fail-closed rules:
- Formal mode (`test_mode=False`, default) requires:
  * Explicit non-assumed CAD (`cad is not None` and `cad.assumed_cad is False`).
  * Matching `expected_calib_crc32` and optional `expected_cam0_mode` / `expected_cam1_mode`.
  * Real non-synthetic encoder sampling timestamps (`stm32_encoder_sample_monotonic`).
  * Never accepts `"synthetic_test_encoder_sample"` or test/assumed CAD in formal mode.
- Test mode (`test_mode=True`) allows explicitly marked synthetic fixtures and marks results
  `is_synthetic=True, candidate_kind="synthetic"` (never `"formal"`).
- Malformed fields never raise exceptions: they return `alignable=False, verdict_cn="不可对齐"`.
- Verifies raw `v4l2_flags` against claimed `v4l2_monotonic_soe` (`TIMESTAMP_MONOTONIC` 0x2000
  and `TSTAMP_SRC_SOE` 0x10000) rather than trusting `ts_source` alone.
- Verifies BOTH `cam0.v4l2_seq` and `cam1.v4l2_seq` strictly advance on each new pair rather
  than trusting `stereo_pair_id` alone.
- Requires every angle readback sample to carry a non-empty `session_id` matching the snapshot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .virtual_optical_axis import (
    AssumedCadAssembly,
    cam0_point_to_base,
    solve_panel_angles_for_target,
    v56_head_cad_assembly,
)

EXPECTED_SCHEMA = "dv_voa_telemetry_snapshot_v1"
EXPECTED_VERSION = 1
REQUIRED_CLOCK_DOMAIN = "CLOCK_MONOTONIC"
CREDIBLE_CAMERA_SOE_SOURCE = "v4l2_monotonic_soe"
FORMAL_ENCODER_SOURCE = "stm32_encoder_sample_monotonic"
SYNTHETIC_ENCODER_SOURCE = "synthetic_test_encoder_sample"

# Linux V4L2 buffer timestamp flag constants
V4L2_BUF_FLAG_TIMESTAMP_MASK = 0x0000E000
V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC = 0x00002000
V4L2_BUF_FLAG_TSTAMP_SRC_MASK = 0x00070000
V4L2_BUF_FLAG_TSTAMP_SRC_SOE = 0x00010000


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    return None


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _norm_crc(crc: Any) -> str | None:
    if not isinstance(crc, str) or not crc.strip():
        return None
    s = crc.strip().lower()
    if not s.startswith("0x"):
        s = "0x" + s
    return s


@dataclass(frozen=True)
class ExpectedCameraMode:
    width: int
    height: int
    flip_180: int


@dataclass(frozen=True)
class TelemetryAuditConfig:
    target_key: str = "P6"  # "P6" or "P12"
    test_mode: bool = False
    expected_calib_crc32: str | None = None
    expected_cam0_mode: ExpectedCameraMode | None = None
    expected_cam1_mode: ExpectedCameraMode | None = None
    max_pair_skew_us: int = 20_000
    max_frame_age_us: int = 120_000
    max_angle_age_us: int = 70_000
    max_angle_mismatch_us: int = 35_000
    max_sample_gap_us: int = 45_000
    max_inter_exposure_rot_deg: float = 0.05
    min_valid_z_mm: float = 200.0
    max_valid_z_mm: float = 1500.0


@dataclass(frozen=True)
class TelemetryAuditResult:
    alignable: bool
    verdict_cn: str  # "可对齐" | "不可对齐"
    candidate_kind: str  # "none" | "formal" | "synthetic"
    is_synthetic: bool
    session_id: str
    status_seq: int | None
    stereo_pair_id: int | None
    restarted_from_session: str | None
    signed_sync_delta_ms: float | None
    reasons: tuple[str, ...]
    candidate_yaw_deg: float | None = None
    candidate_pitch_deg: float | None = None


def _signed_delta_ms(a_us: int, b_us: int) -> float:
    return round((int(a_us) - int(b_us)) / 1000.0, 3)


class TelemetrySnapshotAuditor:
    """Stateful session & sensor-pair auditor for `dv_voa_telemetry_snapshot_v1` streams."""

    def __init__(
        self,
        cfg: TelemetryAuditConfig | None = None,
        cad: AssumedCadAssembly | None = None,
    ) -> None:
        self.cfg = cfg or TelemetryAuditConfig()
        self._explicit_cad_provided = cad is not None and not cad.assumed_cad
        if cad is not None:
            self.cad = cad
        elif self.cfg.test_mode:
            self.cad = v56_head_cad_assembly(base_height_mm=100.0, neck_flange_to_pitch_mm=24.0)
        else:
            self.cad = None
        self._last_session_id: str | None = None
        self._last_status_seq: int | None = None
        self._last_pair_id: int | None = None
        self._last_cam0_seq: int | None = None
        self._last_cam1_seq: int | None = None

    def _audit_camera_ts(
        self,
        cam: Any,
        tag: str,
        expected_mode: ExpectedCameraMode | None,
        reasons: list[str],
    ) -> tuple[int, int, str]:
        if not isinstance(cam, dict):
            reasons.append(f"{tag}_MALFORMED")
            return 0, 0, "unknown"

        raw_ts = _safe_int(cam.get("raw_v4l2_ts_us"))
        norm_ts = _safe_int(cam.get("normalized_ts_us"))
        v_seq = _safe_int(cam.get("v4l2_seq"))
        v_flags = _safe_int(cam.get("v4l2_flags"))
        ts_src = str(cam.get("ts_source") or "unknown")
        clk = str(cam.get("clock_domain") or "unknown")
        dq_fb = cam.get("dqbuf_fallback") is True
        replaced = cam.get("ts_replaced") is True
        repl_reason = str(cam.get("replace_reason") or "none")

        if expected_mode is not None:
            w = _safe_int(cam.get("width"))
            h = _safe_int(cam.get("height"))
            fl = _safe_int(cam.get("flip_180"))
            if (w, h, fl) != (expected_mode.width, expected_mode.height, expected_mode.flip_180):
                reasons.append(f"{tag}_MODE_MISMATCH")

        if v_seq is None or v_seq < 0:
            reasons.append(f"{tag}_SEQ_INVALID")
            v_seq = 0

        if norm_ts is None or raw_ts is None or norm_ts <= 0 or raw_ts <= 0:
            reasons.append(f"{tag}_TIMESTAMP_MISSING")
            norm_ts = 0
            raw_ts = 0

        if clk != REQUIRED_CLOCK_DOMAIN:
            reasons.append(f"{tag}_CLOCK_DOMAIN_UNTRUSTED")
        if dq_fb or ts_src == "dqbuf_fallback":
            reasons.append("DQBUF_FALLBACK_NOT_EXPOSURE")
        if raw_ts > 0 and norm_ts > 0 and raw_ts != norm_ts and (not replaced or repl_reason == "none"):
            reasons.append("UNANNOTATED_TS_REPLACEMENT")
        elif replaced:
            reasons.append("TS_REPLACED_NOT_RAW_EXPOSURE")

        if ts_src == "v4l2_monotonic_eof":
            reasons.append("EOF_UNCONVERTED_TO_SOE")
        elif ts_src == CREDIBLE_CAMERA_SOE_SOURCE:
            # Never trust ts_source label alone: verify raw v4l2_flags match MONOTONIC + SOE
            if v_flags is None or v_flags < 0:
                reasons.append("V4L2_FLAGS_SOURCE_MISMATCH")
            else:
                ts_type_bits = v_flags & V4L2_BUF_FLAG_TIMESTAMP_MASK
                ts_src_bits = v_flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK
                if ts_type_bits != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC or ts_src_bits != V4L2_BUF_FLAG_TSTAMP_SRC_SOE:
                    reasons.append("V4L2_FLAGS_SOURCE_MISMATCH")
                decl_type = _safe_int(cam.get("v4l2_ts_type_flag"))
                decl_src = _safe_int(cam.get("v4l2_ts_src_flag"))
                if (decl_type is not None and decl_type != ts_type_bits) or (decl_src is not None and decl_src != ts_src_bits):
                    reasons.append("V4L2_FLAGS_SOURCE_MISMATCH")
        elif ts_src != "dqbuf_fallback":
            reasons.append(f"{tag}_TS_SOURCE_UNVERIFIED")
        return norm_ts, v_seq, ts_src

    def evaluate(self, snap: Any) -> TelemetryAuditResult:
        if not isinstance(snap, dict):
            return TelemetryAuditResult(
                alignable=False,
                verdict_cn="不可对齐",
                candidate_kind="none",
                is_synthetic=False,
                session_id="",
                status_seq=None,
                stereo_pair_id=None,
                restarted_from_session=None,
                signed_sync_delta_ms=None,
                reasons=("SNAPSHOT_MALFORMED",),
            )

        reasons: list[str] = []
        sid_raw = snap.get("session_id")
        sid = sid_raw if isinstance(sid_raw, str) else ""
        status_seq = _safe_int(snap.get("status_seq"))
        pair_id = _safe_int(snap.get("stereo_pair_id"))

        if snap.get("schema") != EXPECTED_SCHEMA or _safe_int(snap.get("schema_version")) != EXPECTED_VERSION:
            return TelemetryAuditResult(
                alignable=False,
                verdict_cn="不可对齐",
                candidate_kind="none",
                is_synthetic=False,
                session_id=sid,
                status_seq=status_seq,
                stereo_pair_id=pair_id,
                restarted_from_session=None,
                signed_sync_delta_ms=None,
                reasons=("SCHEMA_INVALID",),
            )

        # Formal mode requires explicit non-assumed CAD & expected_calib_crc32
        used_synthetic = False
        if not self.cfg.test_mode:
            if not self._explicit_cad_provided or self.cad is None:
                reasons.append("EXPLICIT_CAD_REQUIRED")
            if _norm_crc(self.cfg.expected_calib_crc32) is None:
                reasons.append("EXPECTED_CALIB_CRC_UNCONFIGURED")
            if self.cfg.expected_cam0_mode is None or self.cfg.expected_cam1_mode is None:
                reasons.append("EXPECTED_CAM_MODE_UNCONFIGURED")
        else:
            if not self._explicit_cad_provided:
                used_synthetic = True

        if status_seq is None or status_seq <= 0:
            reasons.append("STATUS_SEQ_INVALID")

        restarted_from: str | None = None
        if not sid or sid == "unknown":
            reasons.append("SESSION_ID_MISSING")
        else:
            if self._last_session_id is not None and sid != self._last_session_id:
                restarted_from = self._last_session_id
                self._last_status_seq = None
                self._last_pair_id = None
                self._last_cam0_seq = None
                self._last_cam1_seq = None
            if status_seq is not None and status_seq > 0:
                if self._last_status_seq is not None and status_seq <= self._last_status_seq:
                    reasons.append("DUPLICATE_STATUS_SEQ")
                if self._last_status_seq is None or status_seq > self._last_status_seq:
                    self._last_status_seq = status_seq
            self._last_session_id = sid

        # Freshness vs held/grace check
        is_held = snap.get("held") is True
        is_fresh = snap.get("pair_fresh") is True
        if is_held or not is_fresh:
            reasons.append("FRAME_HELD_NOT_FRESH")

        # Calibration ID & expected CRC match
        calib_loaded = snap.get("calib_loaded") is True
        actual_crc = _norm_crc(snap.get("calib_crc32"))
        exp_crc = _norm_crc(self.cfg.expected_calib_crc32)
        if not calib_loaded or actual_crc is None:
            reasons.append("CALIB_ID_MISSING")
        elif exp_crc is not None and actual_crc != exp_crc:
            reasons.append("CALIB_CRC_MISMATCH")

        # Evaluation timestamp & clock domain (NEVER substitute current time if absent!)
        eval_ts = _safe_int(snap.get("eval_ts_us"))
        eval_clk = str(snap.get("eval_clock_domain") or "unknown")
        if eval_ts is None or eval_ts <= 0:
            reasons.append("EVAL_TS_MISSING")
            eval_ts = 0
        if eval_clk != REQUIRED_CLOCK_DOMAIN:
            reasons.append("EVAL_CLOCK_DOMAIN_UNKNOWN")

        c0_ts, c0_seq, c0_src = self._audit_camera_ts(snap.get("cam0"), "CAM0", self.cfg.expected_cam0_mode, reasons)
        c1_ts, c1_seq, c1_src = self._audit_camera_ts(snap.get("cam1"), "CAM1", self.cfg.expected_cam1_mode, reasons)
        if {c0_src, c1_src} == {"v4l2_monotonic_soe", "v4l2_monotonic_eof"}:
            reasons.append("MIXED_SOE_EOF_SOURCES")

        # Sensor pair & per-camera sequence progression (do NOT trust stereo_pair_id alone!)
        if pair_id is None or pair_id <= 0:
            reasons.append("STEREO_PAIR_ID_MISSING")
        else:
            if self._last_pair_id is not None and pair_id <= self._last_pair_id:
                reasons.append("DUPLICATE_STEREO_PAIR")
            if self._last_cam0_seq is not None and c0_seq <= self._last_cam0_seq:
                reasons.append("STALE_CAM0_SEQ")
            if self._last_cam1_seq is not None and c1_seq <= self._last_cam1_seq:
                reasons.append("STALE_CAM1_SEQ")
            if not is_held and is_fresh:
                if self._last_pair_id is None or pair_id > self._last_pair_id:
                    self._last_pair_id = pair_id
                if self._last_cam0_seq is None or c0_seq > self._last_cam0_seq:
                    self._last_cam0_seq = c0_seq
                if self._last_cam1_seq is None or c1_seq > self._last_cam1_seq:
                    self._last_cam1_seq = c1_seq

        signed_delta_ms: float | None = None
        if c0_ts > 0 and c1_ts > 0:
            signed_delta_ms = _signed_delta_ms(c0_ts, c1_ts)
            raw_signed = _safe_float(snap.get("signed_sync_delta_ms"))
            if snap.get("signed_sync_delta_ms") is not None:
                if raw_signed is None or abs(raw_signed - signed_delta_ms) > 0.05:
                    reasons.append("SIGNED_SYNC_DELTA_INCONSISTENT")
            if abs(c0_ts - c1_ts) > self.cfg.max_pair_skew_us:
                reasons.append("PAIR_SKEW_EXCEEDED")
            t_old, t_new = min(c0_ts, c1_ts), max(c0_ts, c1_ts)
            if eval_ts > 0:
                if t_new > eval_ts:
                    reasons.append("TIMESTAMP_FUTURE")
                elif (eval_ts - t_old) > self.cfg.max_frame_age_us:
                    reasons.append("FRAME_STALE")

        # Target P6/P12 real stereo check
        targets = snap.get("targets")
        tgt = targets.get(self.cfg.target_key) if isinstance(targets, dict) else None
        tgt_src = _safe_int(tgt.get("source")) if isinstance(tgt, dict) else None
        tgt_xyz_raw = tgt.get("xyz_mm") if isinstance(tgt, dict) else None
        tgt_xyz: list[float] | None = None
        if tgt_src != 1:
            reasons.append("NOT_STEREO_OBS")
        if isinstance(tgt_xyz_raw, list) and len(tgt_xyz_raw) == 3:
            parsed_xyz = [_safe_float(v) for v in tgt_xyz_raw]
            if all(v is not None for v in parsed_xyz):
                tgt_xyz = [float(v) for v in parsed_xyz if v is not None]
        if tgt_xyz is None or not (self.cfg.min_valid_z_mm <= tgt_xyz[2] <= self.cfg.max_valid_z_mm):
            reasons.append("INVALID_COORD")

        # AA55 readbacks: strict link_ok, synthetic-vs-formal gate, mandatory per-sample session_id
        aa = snap.get("aa55_readbacks")
        if not isinstance(aa, dict):
            reasons.append("AA55_MALFORMED")
            aa = {}
        if aa.get("link_ok") is not True:
            reasons.append("AA55_LINK_DOWN")

        enc_src = str(aa.get("encoder_sample_ts_source") or "absent_in_protocol")
        enc_clk = str(aa.get("encoder_sample_clock_domain") or "unknown")
        if enc_src == SYNTHETIC_ENCODER_SOURCE:
            if not self.cfg.test_mode:
                reasons.append("SYNTHETIC_SAMPLE_IN_FORMAL_MODE")
            else:
                used_synthetic = True
        elif enc_src != FORMAL_ENCODER_SOURCE:
            reasons.append("ENCODER_SAMPLE_TS_ABSENT")
        if enc_src in (FORMAL_ENCODER_SOURCE, SYNTHETIC_ENCODER_SOURCE) and enc_clk != REQUIRED_CLOCK_DOMAIN:
            reasons.append("ENCODER_CLOCK_DOMAIN_UNTRUSTED")

        raw_samples = aa.get("samples")
        if not isinstance(raw_samples, list):
            reasons.append("AA55_SAMPLES_MALFORMED")
            raw_samples = []

        valid_samples: list[tuple[int, float, float]] = []
        for s in raw_samples:
            if not isinstance(s, dict):
                reasons.append("ANGLE_SAMPLE_MALFORMED")
                continue
            s_sid_raw = s.get("session_id")
            if not isinstance(s_sid_raw, str) or not s_sid_raw.strip() or s_sid_raw == "unknown":
                reasons.append("ANGLE_SAMPLE_SESSION_MISSING")
                continue
            if sid and s_sid_raw != sid:
                reasons.append("ANGLE_CROSS_SESSION_CONTAMINATION")
                continue
            if s.get("link_ok") is not True:
                continue
            enc_ts = _safe_int(s.get("encoder_sample_ts_us"))
            yaw_f = _safe_float(s.get("act_yaw_deg"))
            pitch_f = _safe_float(s.get("act_pitch_deg"))
            if enc_ts is None or enc_ts <= 0 or yaw_f is None or pitch_f is None:
                continue
            valid_samples.append((enc_ts, yaw_f, pitch_f))

        valid_samples.sort(key=lambda item: item[0])

        matched_yaw: float | None = None
        matched_pitch: float | None = None
        if not valid_samples:
            if "ENCODER_SAMPLE_TS_ABSENT" not in reasons and "SYNTHETIC_SAMPLE_IN_FORMAL_MODE" not in reasons:
                reasons.append("ENCODER_SAMPLE_TS_ABSENT")
        elif c0_ts > 0 and c1_ts > 0:
            newest_enc_ts = valid_samples[-1][0]
            if eval_ts > 0:
                if newest_enc_ts > eval_ts:
                    reasons.append("ANGLE_TIMESTAMP_FUTURE")
                elif (eval_ts - newest_enc_ts) > self.cfg.max_angle_age_us:
                    reasons.append("ANGLE_STALE")

            t_old, t_new = min(c0_ts, c1_ts), max(c0_ts, c1_ts)
            if t_old != t_new:
                if len(valid_samples) < 2 or valid_samples[0][0] > t_old or valid_samples[-1][0] < t_new:
                    reasons.append("ANGLE_COVERAGE_INSUFFICIENT")
                else:
                    idx_lo = max(i for i, item in enumerate(valid_samples) if item[0] <= t_old)
                    idx_hi = min(i for i, item in enumerate(valid_samples) if item[0] >= t_new)
                    bracket = valid_samples[idx_lo : idx_hi + 1]
                    max_gap = max(bracket[i + 1][0] - bracket[i][0] for i in range(len(bracket) - 1))
                    if max_gap > self.cfg.max_sample_gap_us:
                        reasons.append("ANGLE_SAMPLE_GAP_EXCEEDED")

                    def _interp(t_us: int) -> tuple[float, float, int]:
                        bef = [item for item in valid_samples if item[0] <= t_us][-1]
                        aft = [item for item in valid_samples if item[0] >= t_us][0]
                        t0, t1 = bef[0], aft[0]
                        if t0 == t1:
                            return bef[1], bef[2], 0
                        w = (t_us - t0) / (t1 - t0)
                        return bef[1] + w * (aft[1] - bef[1]), bef[2] + w * (aft[2] - bef[2]), max(t_us - t0, t1 - t_us)

                    y0, p0, m0 = _interp(c0_ts)
                    y1, p1, m1 = _interp(c1_ts)
                    ym, pm, mm = _interp((c0_ts + c1_ts) // 2)
                    if max(m0, m1, mm) > self.cfg.max_angle_mismatch_us:
                        reasons.append("ANGLE_TIME_MISMATCH")
                    if math.hypot(y1 - y0, p1 - p0) > self.cfg.max_inter_exposure_rot_deg:
                        reasons.append("INTER_EXPOSURE_ROT")
                    matched_yaw, matched_pitch = ym, pm
            else:
                nearest = min(valid_samples, key=lambda item: abs(item[0] - c0_ts))
                if abs(nearest[0] - c0_ts) > self.cfg.max_angle_mismatch_us:
                    reasons.append("ANGLE_TIME_MISMATCH")
                matched_yaw, matched_pitch = nearest[1], nearest[2]

        if reasons or matched_yaw is None or matched_pitch is None or tgt_xyz is None or self.cad is None:
            return TelemetryAuditResult(
                alignable=False,
                verdict_cn="不可对齐",
                candidate_kind="none",
                is_synthetic=used_synthetic,
                session_id=sid,
                status_seq=status_seq,
                stereo_pair_id=pair_id,
                restarted_from_session=restarted_from,
                signed_sync_delta_ms=signed_delta_ms,
                reasons=tuple(dict.fromkeys(reasons)),
            )

        p_base = cam0_point_to_base(tgt_xyz, matched_yaw, matched_pitch, self.cad)
        sol = solve_panel_angles_for_target(p_base, self.cad)
        if not sol.ok or sol.yaw_deg is None or sol.pitch_deg is None:
            return TelemetryAuditResult(
                alignable=False,
                verdict_cn="不可对齐",
                candidate_kind="none",
                is_synthetic=used_synthetic,
                session_id=sid,
                status_seq=status_seq,
                stereo_pair_id=pair_id,
                restarted_from_session=restarted_from,
                signed_sync_delta_ms=signed_delta_ms,
                reasons=(f"SOLVER_{sol.status}",),
            )

        return TelemetryAuditResult(
            alignable=True,
            verdict_cn="可对齐",
            candidate_kind="synthetic" if used_synthetic else "formal",
            is_synthetic=used_synthetic,
            session_id=sid,
            status_seq=status_seq,
            stereo_pair_id=pair_id,
            restarted_from_session=restarted_from,
            signed_sync_delta_ms=signed_delta_ms,
            reasons=(),
            candidate_yaw_deg=round(float(sol.yaw_deg), 4),
            candidate_pitch_deg=round(float(sol.pitch_deg), 4),
        )
