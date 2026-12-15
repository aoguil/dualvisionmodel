"""Latest-pair stereo landmark tracking and diagnostic NI25 projections."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import time
import zlib

import cv2
import numpy as np

from .calibration import (
    CameraIntrinsics, StereoCalibration, epipolar_matrices, load_calibration,
    load_calibration_bin, save_calibration_bin, undistort_pixels,
)
from .head_cues import ProfilePoseDetector
from .landmarks import DualViewLandmarkDetector, ViewLandmarks2D
from .local_tracks import PatchFrame
from .personal_skull import (
    DEFAULT_SKULL_TEMPLATE, StereoSkullObservation, load_personal_skull,
    select_active_personal_skull,
)
from .spec_25pt import CutoffReason, GuidanceFlag, PointSource, TargetId
try:
    from .face_identity import FaceIdentityMatcher
except ImportError:
    FaceIdentityMatcher = None  # type: ignore[assignment,misc]

NATIVE_SIZES = ((2880, 1616), (1920, 1080))
# Map MediaPipe 468 indices to anatomical P0-P14:
# P7/P8 use true alar outer edges (358/129); P13/P14 match nir25_skull_template.h (280/50).
FACE_INDICES = (362, 263, 133, 33, 6, 197, 4, 358, 129, 291, 61, 11, 175, 280, 50)
PROFILE_POINTS = {
    0: "left_eye_inner", 1: "left_eye_outer", 2: "right_eye_inner",
    3: "right_eye_outer", 6: "nose_tip", 9: "mouth_left", 10: "mouth_right",
}
ROOT = Path(__file__).resolve().parents[2]
HEADER = struct.Struct("<4s4I")
RESULT_POINT = struct.Struct("<3dB")
RESULT_TARGET = struct.Struct("<B6d")
RESULT_SAFETY = struct.Struct("<BIIBBdB7dBd")

REQUIRED_FRAMES = 5
TARGET_ANCHORS = ((), (7, 9, 13), (8, 10, 14), (9, 11, 13), (10, 11, 14),
                  (15, 16, 13), (17, 18, 14), (19, 20, 23, 24), (21, 23, 20), (22, 24, 20))


@dataclass
class _View:
    points: np.ndarray
    confidence: np.ndarray
    glare: np.ndarray
    face: object
    pose: object
    roi: tuple[int, int, int, int] | None
    size: np.ndarray


@dataclass
class _FaceMetrics:
    eye_distance: float
    centroid: np.ndarray
    ratios: np.ndarray


@dataclass
class _Geometry:
    xyz: np.ndarray
    sources: np.ndarray
    centroid: np.ndarray
    scale: float
    normal: np.ndarray
    target_id: int
    timestamp: float


class OneEuroFilter:
    def __init__(self, min_cutoff=0.8, beta=8.0, derivative_cutoff=1.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    def reset(self):
        self.previous = self.value = self.velocity = self.timestamp = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def update(self, value, timestamp):
        if value is None:
            self.reset()
            return None
        value = np.asarray(value, dtype=float)
        if self.timestamp is None or timestamp <= self.timestamp or timestamp - self.timestamp > 0.4:
            self.previous = self.value = value.copy()
            self.velocity = np.zeros_like(value)
        else:
            dt = timestamp - self.timestamp
            derivative = (value - self.previous) / dt
            self.velocity += self._alpha(self.derivative_cutoff, dt) * (derivative - self.velocity)
            cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.velocity)
            self.value = self.value + self._alpha(cutoff, dt) * (value - self.value)
            self.previous = value.copy()
        self.timestamp = timestamp
        return self.value.copy()


def nominal_calibration():
    cameras = []
    for i, (w, h) in enumerate(NATIVE_SIZES):
        focal = 0.85 * w
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
        cameras.append(CameraIntrinsics(f"cam{i}", (w, h), K, np.zeros(5), 0))
    R, T = np.eye(3), np.array([-65., 0., 0.])
    E, F = epipolar_matrices(cameras[0].K, cameras[1].K, R, T)
    return StereoCalibration(*cameras, R, T, E, F, 65., 0., 0.)


def _glare(image, points, confidence):
    h, w = image.shape[:2]
    is_preview = max(w, h) <= 960
    radius = 1 if is_preview else 3
    arr = np.asarray(image)
    weights = np.ones(len(points), dtype=float)
    if arr.ndim == 3 and arr.shape[2] == 3:
        for i in np.flatnonzero(confidence):
            u, v = float(points[i, 0]), float(points[i, 1])
            if not (np.isfinite(u) and np.isfinite(v)) or u < 0 or u >= w or v < 0 or v >= h:
                weights[i] = 0.0
                continue
            x, y = int(round(u)), int(round(v))
            patch = arr[max(0, y - radius):min(h, y + radius + 1), max(0, x - radius):min(w, x + radius + 1)]
            if patch.size == 0:
                weights[i] = 0.0
                continue
            b_f = patch[:, :, 0].astype(np.float64)
            g_f = patch[:, :, 1].astype(np.float64)
            r_f = patch[:, :, 2].astype(np.float64)
            gb_max = np.maximum(g_f, b_f)
            # Suppress genuine red/NIR LED glare (strong R channel dominance) or severe R-channel clip
            # without false-triggering on single specular pixels or bright neutral white indoor lighting.
            red_glare = (r_f >= 235.0) & ((r_f - gb_max) >= 40.0)
            hard_clip_red = float(np.mean((r_f >= 253.0) & ((r_f - gb_max) >= 15.0)))
            if np.any(red_glare) or hard_clip_red >= 0.5:
                weights[i] = 0.0
        return weights
    try:
        from .glare_weight import compute_point_glare_weights
    except ImportError:
        return weights
    return np.asarray(
        compute_point_glare_weights(image, points, patch_radius_px=radius, dilate_radius_px=1, soft_falloff_px=2.0),
        dtype=float,
    )


class _Ni25Pipe:
    def __init__(self, executable, calibration_path, template_path: str | Path | None = None):
        command = [str(executable), "--calib", str(calibration_path), "--binary"]
        self.template_enabled = False
        if template_path is not None and Path(template_path).is_file():
            help_result = subprocess.run([str(executable), "--help"], capture_output=True, timeout=2)
            usage = help_result.stdout + help_result.stderr
            if b"--template" in usage:
                if b"--stream-bin" in usage:
                    command[-1] = "--stream-bin"
                command.extend(("--template", str(template_path)))
                self.template_enabled = True
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        )

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def evaluate(self, payload):
        assert self.proc.stdin is not None and self.proc.stdout is not None
        record = HEADER.pack(b"NI25", 1, 1, len(payload), zlib.crc32(payload)) + payload
        if self.proc.stdin.write(record) != len(record):
            raise RuntimeError("NI25 input pipe closed")
        size = 5 + 25 * RESULT_POINT.size + RESULT_TARGET.size + RESULT_SAFETY.size
        data = bytearray()
        deadline = time.monotonic() + 1.0
        while len(data) < HEADER.size + size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.proc.stdout], [], [], remaining)[0]:
                raise TimeoutError("NI25 result timed out")
            block = self.proc.stdout.read(HEADER.size + size - len(data))
            if not block:
                raise RuntimeError("NI25 result pipe closed")
            data.extend(block)
        magic, version, kind, length, crc = HEADER.unpack_from(data)
        result = data[HEADER.size:]
        if (magic, version, kind, length, crc) != (b"NI25", 1, 2, size, zlib.crc32(result)):
            raise RuntimeError("Invalid NI25 result record")
        return result


def _reason_names(bits):
    return [reason.name for reason in CutoffReason if reason & bits]


def unavailable_state(reason=CutoffReason.INVALID_TIMESTAMP, **fields):
    empty = dict(points=[], eye_spheres=[], target=None, render_mode="BLANK")
    state = dict(
        seq=0, fps=0, track_fps=0, latency_ms=0, calibration_mode="unavailable",
        tracking_state="WAITING", occlusion_reason=None, geometry_reject=None,
        epipolar=dict(median_px=None, count=0, pass_4px=0, pass_6px=0, eye_px=[None] * 4),
        diag=None,
        cam0_occluded=False, cam1_occluded=False,
        cam0_face_ok=False, cam1_face_ok=False,
        reacquire_progress=dict(clean_frames=0, required_frames=REQUIRED_FRAMES), filter_reset_epoch=0,
        baseline_mm=None, calib_sig=None, personal_profile=None,
        cam0_overlay=empty.copy(), cam1_overlay=empty.copy(), points_mm=[None] * 25,
        target=dict(valid=False, center_cam0_mm=[0., 0., 0.], normal_cam0=[0., 0., 1.]),
        safety=dict(cutoff_laser=True, cutoff_reasons=int(reason),
                    cutoff_reasons_list=_reason_names(reason), guidance_flags=0,
                    skull_common_count=0, reproj_rmse_px=None, eye_safe_radius_mm=None,
                    incidence_deg=None, head_speed_mm_s=0, calibration_valid=False,
                    interlock_verified=False),
    )
    state.update(fields)
    return state


class Nir25LiveTracker:
    """Own one serial stream, its models, filters, and persistent evaluator."""

    def __init__(self, calibration_path, *, executable=None, face=None, pose=None,
                 template_path: str | Path | None = None,
                 parallel_views: bool = True, pose_decimation: int = 1,
                 live_rmse_limit: float = 15.0, anchor_px_cap: float | None = None):
        self.live_rmse_limit = float(live_rmse_limit)
        self.anchor_px_cap = float(anchor_px_cap) if anchor_px_cap is not None else None
        path = Path(calibration_path)
        binary = path.with_suffix(".dvsc")
        self.calibration_mode = "measured"
        if binary.exists():
            self.calibration = load_calibration_bin(binary)
        elif path.exists():
            self.calibration = load_calibration(path)
        else:
            self.calibration = nominal_calibration()
            self.calibration_mode = "nominal_preview"
        self._calibration_path = path
        self._profiles_root = path.parent
        self.baseline_mm = self.calibration.baseline_mm
        self.personal_profile = None
        self.skull_template = DEFAULT_SKULL_TEMPLATE
        self.filter_reset_epoch = 0
        self._executable = executable or ROOT / "artifacts/edge_build/host/rv1126b_nir25_cli"
        self._faceid_auto = True
        self._last_faceid: dict | None = None
        self._last_head_pose_angles: tuple[float, float, float] | None = None
        self._faceid_matcher = None
        if FaceIdentityMatcher is not None and (self._profiles_root / "profiles").is_dir():
            try:
                self._faceid_matcher = FaceIdentityMatcher(self._profiles_root)
            except Exception:
                self._faceid_matcher = None
        self.face = face
        self.pose = pose
        self._own_face = face is None
        self._own_pose = pose is None
        self._faces = [face, face]
        self._profile_detectors = [None, None]
        self._poses = [pose, pose]
        self._pool: ThreadPoolExecutor | None = None
        self.pose_decimation = max(1, int(pose_decimation))
        self.pipe = None
        try:
            if self._own_face:
                self._faces = [
                    DualViewLandmarkDetector(),
                    DualViewLandmarkDetector() if parallel_views else None,
                ]
                if self._faces[1] is None:
                    self._faces[1] = self._faces[0]
                self.face = self._faces[0]
            if self._own_pose:
                self._poses = [
                    ProfilePoseDetector(),
                    ProfilePoseDetector() if parallel_views else None,
                ]
                if self._poses[1] is None:
                    self._poses[1] = self._poses[0]
                self.pose = self._poses[0]
            if parallel_views and self._own_face and self._own_pose:
                # Two views plus one independent pose inference per camera.
                self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nir25-view")
            with tempfile.TemporaryDirectory(prefix="dualvision-nir25-") as directory:
                # Snapshot the same verified calibration for Python and the evaluator.
                dvsc = save_calibration_bin(self.calibration, Path(directory) / "stereo.dvsc")
                self.crc = struct.unpack_from("<I", dvsc.read_bytes(), 24)[0]
                self.calib_sig = f"{self.crc:08x}"
                profile = None
                if template_path is not None and Path(template_path).is_file():
                    try:
                        profile = load_personal_skull(Path(template_path))
                    except (OSError, ValueError, TypeError, KeyError):
                        pass
                self.pipe = _Ni25Pipe(
                    self._executable, dvsc,
                    template_path=template_path if profile else None,
                )
                if profile and self.pipe.template_enabled:
                    self.skull_template = np.asarray(profile["points_mm"], dtype=float)
                    self.personal_profile = self._build_personal_profile_dict(profile, template_path)
                # Keep the snapshot alive until the child has opened it and replied.
                self.pipe.evaluate(self._empty_input())
        except BaseException:
            self.close()
            raise
        self.reset()

    @staticmethod
    def _build_personal_profile_dict(profile: dict, template_path: str | Path) -> dict:
        info = dict(
            subject_id=profile["subject_id"],
            frames_used=profile["frames_used"],
            template_path=str(template_path),
        )
        if profile.get("method") in ("stereo_2d_ba", "multiview_2d_ba") or profile.get("fit_rmse_px") is not None:
            info["method"] = profile.get("method", "stereo_2d_ba")
            info["fit_rmse_px"] = profile.get("fit_rmse_px")
            info["calib_sig"] = profile.get("calib_sig", "")
        for key in ("bins_filled", "max_yaw_deg", "side_anchors_calibrated"):
            if key in profile:
                info[key] = profile[key]
        return info

    def set_faceid_auto(self, enabled: bool) -> None:
        self._faceid_auto = bool(enabled)
        if self._faceid_matcher is not None:
            self._faceid_matcher.auto_recognize = self._faceid_auto

    def reload_faceid_gallery(self) -> None:
        if FaceIdentityMatcher is None:
            return
        if self._faceid_matcher is None and (self._profiles_root / "profiles").is_dir():
            try:
                self._faceid_matcher = FaceIdentityMatcher(self._profiles_root)
                self._faceid_matcher.auto_recognize = self._faceid_auto
            except Exception:
                self._faceid_matcher = None
        elif self._faceid_matcher is not None:
            try:
                self._faceid_matcher.reload_gallery()
            except Exception:
                pass

    def _estimate_monocular_pose(self, view: _View) -> tuple[float, float, float] | None:
        mask = (view.confidence[:15] >= .48) & np.isfinite(view.points[:15]).all(axis=1)
        if int(mask.sum()) < 6:
            return None
        cam = self.calibration.cam0
        uv = (view.points[:15][mask] * cam.resolution).astype(np.float64)
        # Use clean canonical DEFAULT_SKULL_TEMPLATE if active profile is legacy/unverified so
        # live wizard yaw/pitch agrees closely with personal_skull._multiview_angles().
        use_personal = (
            self.personal_profile is not None
            and self.personal_profile.get("method") in ("stereo_2d_ba", "multiview_2d_ba")
        )
        tmpl = self.skull_template if use_personal else DEFAULT_SKULL_TEMPLATE
        obj = np.asarray(tmpl[:15][mask], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, uv, cam.K, cam.dist_coeffs, flags=cv2.SOLVEPNP_EPNP)
        if not ok or not np.isfinite(rvec).all():
            return None
        ok_it, rvec_it, _ = cv2.solvePnP(
            obj, uv, cam.K, cam.dist_coeffs, rvec, tvec,
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if ok_it and np.isfinite(rvec_it).all():
            rvec = rvec_it
        R_mat = cv2.Rodrigues(rvec)[0]
        forward = R_mat[:, 2]
        yaw = float(np.degrees(np.arctan2(forward[0], -forward[2])))
        pitch = float(np.degrees(np.arctan2(-forward[1], np.hypot(forward[0], forward[2]))))
        roll = float(np.degrees(np.arctan2(R_mat[1, 0], R_mat[1, 1])))
        if not np.isfinite((yaw, pitch, roll)).all():
            return None
        return yaw, pitch, roll

    def reload_template(self, template_path: str | Path | None) -> bool:
        """Hot-reload only the NI25 C evaluator with a new personal skull template."""
        profile = None
        if template_path is not None and Path(template_path).is_file():
            try:
                profile = load_personal_skull(Path(template_path))
            except (OSError, ValueError, TypeError, KeyError):
                profile = None
        with tempfile.TemporaryDirectory(prefix="dualvision-nir25-") as directory:
            dvsc = save_calibration_bin(self.calibration, Path(directory) / "stereo.dvsc")
            new_pipe = _Ni25Pipe(
                self._executable, dvsc,
                template_path=template_path if profile else None,
            )
            try:
                new_pipe.evaluate(self._empty_input())
            except BaseException:
                new_pipe.close()
                raise
        old_pipe = self.pipe
        self.pipe = new_pipe
        if old_pipe is not None:
            try:
                old_pipe.close()
            except Exception:
                pass
        if profile and self.pipe.template_enabled:
            self.skull_template = np.asarray(profile["points_mm"], dtype=float)
            self.personal_profile = self._build_personal_profile_dict(profile, template_path)
        else:
            self.skull_template = DEFAULT_SKULL_TEMPLATE
            self.personal_profile = None
        self.reset()
        return bool(self.personal_profile is not None)

    def _empty_input(self):
        views = b"".join(
            struct.pack("<Q2I", 0, *cam.resolution) + bytes(800)
            for cam in (self.calibration.cam0, self.calibration.cam1)
        )
        return struct.pack("<IIB", 0, self.crc, 0) + views + struct.pack(
            "<3Q11d", 0, 20000, 500000, .5, 25, 0, .02, 2, 0, 0, 0, 0, 0, 1)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        if self._own_face:
            seen = set()
            for det in (*self._faces, *self._profile_detectors):
                if det is not None and id(det) not in seen:
                    seen.add(id(det))
                    det.close()
            self._faces = [None, None]
            self._profile_detectors = [None, None]
            self.face = None
        if self._own_pose:
            seen = set()
            for det in self._poses:
                if det is not None and id(det) not in seen:
                    seen.add(id(det))
                    det.close()
            self._poses = [None, None]
            self.pose = None

    def reset(self, smoothing="balanced"):
        self._patches = (None, None)
        self._local_run = 0
        self.rois = [None, None]
        self._roi_centers = [None, None]
        self._roi_times = [None, None]
        self._last_poses = [None, None]
        cutoff, beta = {
            "smooth": (.45, 10.),
            "balanced": (.8, 15.),
            "fast": (1.5, 20.),
            "fast_follow": (2.8, 35.),
        }[smoothing]
        self.observation_filters = [[OneEuroFilter(cutoff, beta) for _ in range(25)] for _ in range(2)]
        self.overlay_filters = [[OneEuroFilter(cutoff, beta) for _ in range(25)] for _ in range(2)]
        self.spatial_filters = [OneEuroFilter(2., .035) for _ in range(27)]
        self.speed = 0.
        self.tracking_state = "WAITING"
        self.clean_frames = 0
        self.previous_publish = None
        self.previous_geometry = None
        self.previous_metrics = [None, None]
        self.ratio_baselines = [None, None]
        self.yaws = deque(maxlen=3)
        self.profile_geometry = None
        self.profile_metrics = None
        self.profile_time = None
        self.last_clean_skull_3d = None
        self.last_skull_observation: StereoSkullObservation | None = None
        self.last_clean_overlays = None
        self.hold_time = None
        self.hold_frames = 0
        self.absent_since = None

    def _reset_filters(self):
        for filter_ in (*self.observation_filters[0], *self.observation_filters[1],
                        *self.overlay_filters[0], *self.overlay_filters[1], *self.spatial_filters):
            filter_.reset()
        self.filter_reset_epoch += 1

    def snapshot_3d_skull_observation(self):
        """Return a copy of the latest enrollable skull and its triangulation mask."""
        snapshot = self.last_clean_skull_3d
        return tuple(array.copy() for array in snapshot) if snapshot is not None else None

    def snapshot_skull_observation(self) -> StereoSkullObservation | None:
        """Return a deep copy of the latest unfiltered stereo 2D/3D skull observation."""
        obs = self.last_skull_observation
        if obs is None:
            return None
        return StereoSkullObservation(
            seq=obs.seq,
            timestamp=obs.timestamp,
            obs0_px=obs.obs0_px.copy(),
            obs1_px=obs.obs1_px.copy(),
            valid_mask=obs.valid_mask.copy(),
            conf0=obs.conf0.copy(),
            conf1=obs.conf1.copy(),
            xyz_3d=obs.xyz_3d.copy(),
            triangulated_mask=obs.triangulated_mask.copy(),
            yaw_deg=obs.yaw_deg,
            pitch_deg=obs.pitch_deg,
            vis0_mask=None if obs.vis0_mask is None else obs.vis0_mask.copy(),
            vis1_mask=None if obs.vis1_mask is None else obs.vis1_mask.copy(),
        )

    def _pose_due(self, view, target_id, seq):
        return (int(target_id) >= int(TargetId.NECK_FRONT) or self.pose_decimation <= 1
                or seq % self.pose_decimation == 0 or self._last_poses[view] is None)

    def _observations(self, view, image, *, ts=None, target_id=TargetId.NASOLABIAL_LEFT, seq=0,
                      pose_future=None):
        h, w = image.shape[:2]
        face_det = self._faces[view]
        pose_det = self._poses[view]
        old_roi = self.rois[view]
        face = face_det.detect_view(image, old_roi)
        if not face.detected and old_roi is not None and not face.multiple_faces:
            face = face_det.detect_view(image)
        if (not face.detected and self._own_face and h >= 300 and w >= 480
                and not face.multiple_faces):
            # Wide-angle cam0 (720x404) under daylight backlighting can yield a small ~75px face
            # that MediaPipe misses on full frame; retry once on a 2x-upscaled upper-center crop.
            cx0, cy0 = int(w * 0.12), 0
            cx1, cy1 = int(w * 0.88), int(h * 0.80)
            crop = image[cy0:cy1, cx0:cx1]
            if crop.size > 0:
                up_crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
                up_face = face_det.detect_view(up_crop)
                if up_face.multiple_faces:
                    face = up_face
                if up_face.detected and up_face.bbox_xyxy is not None:
                    mapped_pts = up_face.points_px * 0.5 + np.array([cx0, cy0], dtype=np.float64)
                    bx0, by0, bx1, by1 = up_face.bbox_xyxy
                    mapped_box = (
                        bx0 * 0.5 + cx0, by0 * 0.5 + cy0,
                        bx1 * 0.5 + cx0, by1 * 0.5 + cy0,
                    )
                    face = ViewLandmarks2D(
                        detected=True,
                        points_px=mapped_pts,
                        confidence=up_face.confidence,
                        detector_backend=up_face.detector_backend,
                        bbox_xyxy=mapped_box,
                    )
        if not face.detected or self._pose_due(view, target_id, seq):
            pose = pose_future.result() if pose_future is not None else pose_det.detect_view(image)
            self._last_poses[view] = pose
        else:
            pose = self._last_poses[view]
        if (self._own_face and not face.detected and min(w, h) >= 200
                and not face.multiple_faces):
            face = self._recover_profile(view, image, pose)
        points, confidence = np.zeros((25, 2)), np.zeros(25)
        roi = None
        if face.detected:
            x0, y0, x1, y1 = face.bbox_xyxy
            box_span = max(1.0, float(max(x1 - x0, y1 - y0)))
            center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float64)
            shift = np.zeros(2, dtype=np.float64)
            margin_ratio = 0.45
            prev_c = self._roi_centers[view]
            prev_t = self._roi_times[view]
            if ts is not None and prev_c is not None and prev_t is not None:
                dt = ts - prev_t
                if 0.0 < dt < 0.2:
                    delta = center - prev_c
                    speed_ratio = float(np.linalg.norm(delta)) / box_span
                    margin_ratio = min(0.72, 0.45 + 0.60 * speed_ratio)
                    shift = np.clip(delta, -0.35 * box_span, 0.35 * box_span)
            margin = margin_ratio * box_span
            roi = (max(0, int(x0 + shift[0] - margin)), max(0, int(y0 + shift[1] - margin)),
                   min(w, int(np.ceil(x1 + shift[0] + margin))), min(h, int(np.ceil(y1 + shift[1] + margin))))
            points[:15] = face.points_px[list(FACE_INDICES)]
            confidence[:15] = face.confidence[list(FACE_INDICES)]
            self._ear_observations(view, points, confidence, face, pose, x1 - x0, (w, h))

        size = np.array([w, h])
        valid = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1) & (points < size).all(axis=1)
        confidence = np.where(valid & np.isfinite(confidence), confidence, 0.)
        points = np.where(confidence[:, None] > 0, points, 0.)
        glare = np.clip(_glare(image, points, confidence), 0, 1)
        if self._own_face and face.detected and self.personal_profile is not None:
            self._refine_lower_face(face_det, image, points, confidence, glare, box_span, center)
        return _View(points / size, confidence, glare, face, pose, roi, size)

    @staticmethod
    def _refine_lower_face(detector, image, points, confidence, glare, span, center):
        """Independent per-camera scale consensus, before any stereo matching."""
        eyes = points[:4].reshape(2, 2, 2).mean(axis=1)
        widths = np.linalg.norm(eyes - points[6], axis=1)
        if widths.min() >= .8 * widths.max():
            return
        h, w = image.shape[:2]
        side = min(w, h, round(3.0 * span))
        if side < 64:
            return
        x, y = np.clip(np.rint(center - side / 2).astype(int), 0, (w-side, h-side))
        other = detector.detect_view(image, (x, y, x + side, y + side))
        if not other.detected:
            return
        # Reject a crop that found a different face. Never replace missing or
        # glare-suppressed observations, or select candidates by epipolar error.
        ids = list(FACE_INDICES)
        candidate = other.points_px[ids]
        if (not np.isfinite(candidate).all() or not np.all(other.confidence[ids[:7]] >= .48)
                or not np.all(confidence[:7] >= .48)
                or np.max(np.linalg.norm(candidate[:7] - points[:7], axis=1)) > .08 * span):
            return
        # Keep alar, lip and cheek anchors on the same pair of crop scales.
        # Mixing single-scale cheeks with averaged lips biases their relative pose.
        lower = slice(7, 15)
        quality = np.minimum(confidence[lower], other.confidence[ids[lower]])
        agree = np.linalg.norm(candidate[lower] - points[lower], axis=1) <= .08 * span
        use = agree & (quality * glare[lower] >= .48)
        if not use.any():
            return
        refined = (candidate[lower] + points[lower]) / 2
        weights = np.minimum(_glare(image, candidate[lower], quality), _glare(image, refined, quality))
        points[lower][use] = refined[use]
        confidence[lower][use] = quality[use]
        glare[lower][use] = np.minimum(glare[lower], weights)[use]

    def _recover_profile(self, view, image, pose):
        """Retry square crops. Pose proposes a search area, never a face point."""
        h, w = image.shape[:2]
        # White noise retains only ~1/16 of its variance after 4x4 averaging.
        # Avoid searching for weak proposals on blank or unstructured input.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        coarse = cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        if cv2.meanStdDev(coarse)[1].item() <= max(2., .4 * cv2.meanStdDev(gray)[1].item()):
            return ViewLandmarks2D.missing("profile_low_structure")
        detector = self._profile_detectors[view]
        if detector is None:
            # Only relax proposal generation. Keep FaceLandmarker's presence
            # check, stereo observations and all downstream gates unchanged.
            detector = DualViewLandmarkDetector(proposal_confidence=.15)
            self._profile_detectors[view] = detector
        nose = pose.points_px.get("nose_tip") if pose.detected else None
        cx, cy = w / 2, .35 * h
        if nose is not None and np.isfinite(nose).all() and 0 <= nose[0] < w and 0 <= nose[1] < h:
            cx, cy = nose
        # Cover both possible profile directions when pose is foreshortened.
        offset = .15 * h
        for x, y, scale in ((cx + offset, cy, .55), (cx - offset, cy, .85)):
            side = min(w, round(scale * h))
            left = max(0, min(w - side, round(x - side / 2)))
            top = max(0, min(h - side, round(y - side / 2)))
            result = detector.detect_view(image, (left, top, left + side, top + side))
            if result.detected or result.multiple_faces:
                break
        return result

    def _ear_observations(self, view, points, confidence, face, pose, width, size):
        """Estimate sideburn/preauricular points (P15-P18) using high-confidence Pose ears + FaceMesh sideburns."""
        axis = points[4] - points[12]
        height = np.linalg.norm(axis)
        if height < 1:
            return
        up = axis / height
        for side, i, brow, rim in (("left", 15, 454, 356), ("right", 17, 234, 127)):
            d_self = np.linalg.norm(face.points_px[brow] - points[6])
            d_opp = np.linalg.norm(face.points_px[234 if i == 15 else 454] - points[6])
            # Hide the occluded far-side sideburn during steep side turns.
            if d_opp > 1.0 and d_self < 0.55 * d_opp:
                continue
            name = side + "_ear_tragus"
            ear = pose.points_px.get(name)
            w_ear = float(pose.confidence.get(name, 0.))
            if ear is not None and np.isfinite(ear).all() and w_ear >= 0.90:
                points[i] = 0.45 * np.asarray(ear, dtype=np.float64) + 0.55 * face.points_px[brow]
                # Elevate near-side tragus confidence only when a personal multi-view template is
                # active and the near cheek is clearly exposed, keeping generic tracking untouched.
                near_side_turn = bool(
                    self.personal_profile is not None and d_opp > 1.0 and d_self >= 1.35 * d_opp
                )
                confidence[i] = 0.60 if near_side_turn else 0.42
            else:
                points[i] = face.points_px[brow]
                confidence[i] = 0.35
            p_up = points[i] + 0.18 * height * up
            points[i + 1] = 0.75 * p_up + 0.25 * face.points_px[rim]
            # The upper helix is extrapolated from face height and a temple
            # vertex. It has no independent stereo measurement, even when
            # the adjacent tragus is visible. Keep it for 2D preview only.
            confidence[i + 1] = min(.35, .85 * confidence[i])

    def _measure_view(self, view, obs):
        """Return raw roll-normalized geometry and whether a failure is severe."""
        p = obs.points * obs.size
        required = [0, 1, 2, 3, 4, 9, 10, 12]
        if not np.all(obs.confidence[required] >= .48):
            # Wide-yaw half-face branch (ONLY when a validated personal 3D template is active):
            # allow complete near-side eye + nasion/nose/chin + >= 6 total visible skull anchors.
            if self.personal_profile is not None:
                left_eye_ok = bool(np.all(obs.confidence[[0, 1]] >= .48))
                right_eye_ok = bool(np.all(obs.confidence[[2, 3]] >= .48))
                mid_ok = bool(np.all(obs.confidence[[4, 6, 12]] >= .48))
                vis_count = int(np.sum(obs.confidence[:19] >= .48))
                if (left_eye_ok or right_eye_ok) and mid_ok and vis_count >= 6:
                    height = float(np.linalg.norm(p[4] - p[12]))
                    if height < 2.0:
                        return None, False, True
                    eye_c = p[0:2].mean(axis=0) if left_eye_ok else p[2:4].mean(axis=0)
                    if (eye_c[1] >= p[12, 1]):
                        return None, False, True
                    pseudo_span = 0.58 * height
                    ratios = np.array([
                        float(np.linalg.norm(p[0] - p[1])) / pseudo_span if left_eye_ok else np.nan,
                        float(np.linalg.norm(p[2] - p[3])) / pseudo_span if right_eye_ok else np.nan,
                        height / pseudo_span,
                        np.nan,
                        np.nan,
                    ])
                    vis_idx = np.flatnonzero(obs.confidence[:15] >= .48)
                    current = _FaceMetrics(pseudo_span, p[vis_idx].mean(axis=0), ratios)
                    previous = self.previous_metrics[view]
                    if previous is None or self.tracking_state in ("WAITING", "OCCLUDED_SAFE_STOP"):
                        return current, True, False
                    scale = pseudo_span / previous.eye_distance
                    if not .75 <= scale <= 1.30:
                        return current, False, True
                    limit = max(.30 * pseudo_span, 20.0)
                    ok = (abs(scale - 1.) <= .20 and np.linalg.norm(current.centroid - previous.centroid) <= limit)
                    return current, bool(ok), False
            return None, False, False
        eye_axis = p[:2].mean(axis=0) - p[2:4].mean(axis=0)
        distance = np.linalg.norm(eye_axis)
        if distance < 1.:
            return None, False, True
        up = np.array([eye_axis[1], -eye_axis[0]]) / distance
        eyes = p[:4].mean(axis=0)
        mouth = p[9:11].mean(axis=0)
        if (eyes - mouth) @ up <= 0:
            return None, False, True
        ratios = np.array([np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[2] - p[3]),
                           np.linalg.norm(eyes - mouth),
                           *[np.linalg.norm(p[i] - eyes) if obs.confidence[i] >= .48 else np.nan
                             for i in (15, 17)]]) / distance
        if not (ratios[:3] > .05).all():
            return None, False, True
        current = _FaceMetrics(distance, p[[0, 1, 2, 3, 4, 12]].mean(axis=0), ratios)
        previous = self.previous_metrics[view]
        if (previous is None or self.ratio_baselines[view] is None
                or self.tracking_state in ("WAITING", "OCCLUDED_SAFE_STOP")):
            return current, True, False
        scale = distance / previous.eye_distance
        if not .80 <= scale <= 1.20:
            return current, False, True
        cam = (self.calibration.cam0, self.calibration.cam1)[view]
        limit = .25 * distance
        if self.previous_geometry is not None:
            xyz = self.previous_geometry.centroid
            z = ((self.calibration.R @ xyz + self.calibration.T_mm)[2] if view else xyz[2])
            focal = np.min(cam.K.diagonal()[:2] * obs.size / cam.resolution)
            if z > 0:
                limit = min(limit, 15. * focal / z)
        # During a confirmed 3D head turn (|yaw| >= 25 deg), horizontal eye span foreshortens
        # by cos(yaw) relative to the frontal baseline; skip the frontal ratio check while
        # still enforcing per-frame scale and centroid jump caps.
        turning_head = bool(self.profile_geometry is not None and self.yaws and abs(self.yaws[-1]) >= 25.)
        ratio_ok = True
        if not turning_head:
            ratio = ratios / self.ratio_baselines[view]
            known = np.isfinite(ratio)
            ratio_ok = bool(np.all((.55 <= ratio[known]) & (ratio[known] <= 1.65)))
        ok = (abs(scale - 1.) <= .18 and np.linalg.norm(current.centroid - previous.centroid) <= limit
              and ratio_ok)
        return current, bool(ok), False

    def _sampson_px(self, points):
        F = np.asarray(self.calibration.F, dtype=np.float64)
        cams = (self.calibration.cam0, self.calibration.cam1)
        p0, p1 = (np.column_stack((undistort_pixels(p * cam.resolution, cam), np.ones(len(p))))
                  for p, cam in zip(points, cams))
        l1 = p0 @ F.T
        l0 = p1 @ F
        # Match the Sampson distance in edge/nir25/stereo.c, in native pixels.
        den = np.hypot(np.hypot(l1[:, 0], l1[:, 1]), np.hypot(l0[:, 0], l0[:, 1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            dist = np.abs(np.einsum("ij,ij->i", p1, l1)) / den
        return np.where((den > 0) & np.isfinite(dist), dist, np.inf)

    def _epipolar_stats(self, views):
        """Read-only diagnostic: live stereo epipolar residuals for the 19 skull points."""
        distances = self._sampson_px([v.points[:19] for v in views])
        usable = np.isfinite(distances)
        for view in views:
            usable &= view.confidence[:19] * view.glare[:19] >= .48
            usable &= ((view.points[:19] >= 0) & (view.points[:19] < 1)).all(axis=1)
        dist = distances[usable]
        by_idx = dict(zip(np.flatnonzero(usable).tolist(), dist.tolist()))
        eye_px = [round(by_idx[i], 2) if i in by_idx else None for i in range(4)]
        return dict(median_px=round(float(np.median(dist)), 2) if dist.size else None, count=int(dist.size),
                    pass_4px=int(np.count_nonzero(dist <= 4.0)),
                    pass_6px=int(np.count_nonzero(dist <= 6.0)), eye_px=eye_px)

    def _local_tracks(self, images, views, stamps, sources):
        """Track current stereo observations without feeding history back into C."""
        patches = [PatchFrame.observe(*args) for args in zip(images, views, stamps)]
        tracks = [now.follow(old) for now, old in zip(patches, self._patches)]
        self._patches = patches
        coords = [track[0] / view.size for track, view in zip(tracks, views)]
        good = tracks[0][1] & tracks[1][1] & (sources[:15] == PointSource.TRIANGULATED)
        good &= self._sampson_px(coords) <= 4.
        for patch, track in zip(patches, tracks):
            patch.points[good] = track[0][good]
        # Require distributed support across eye and nose regions on both cameras.
        supported = good[:9].sum() >= 4 and good[:4].any() and good[4:9].any()
        self._local_run = self._local_run + 1 if supported else 0
        return {int(j): (coords[0][j], coords[1][j]) for j in np.flatnonzero(good)}

    def _triangulate(self, uv0, uv1, *, max_error=4.):
        cameras = self.calibration.cam0, self.calibration.cam1
        normalized = [undistort_pixels(np.asarray(uv) * cam.resolution, cam, normalized=True)
                      for uv, cam in zip((uv0, uv1), cameras)]
        matrix0 = np.column_stack((np.eye(3), np.zeros(3)))
        matrix1 = np.column_stack((self.calibration.R, self.calibration.T_mm))
        homogeneous = cv2.triangulatePoints(matrix0, matrix1, *[uv.T for uv in normalized])[:, 0]
        if abs(homogeneous[3]) < 1e-8:
            return None
        xyz = homogeneous[:3] / homogeneous[3]
        if not np.isfinite(xyz).all() or not 250 <= xyz[2] <= 1100:
            return None
        for i, (uv, cam) in enumerate(zip((uv0, uv1), cameras)):
            predicted = self._project(i, xyz)
            if predicted is None or np.linalg.norm((np.asarray(predicted[0]) - uv) * cam.resolution) > max_error:
                return None
        return xyz

    def _chest_plane_shoulder(self, view, uv, depth):
        cam = (self.calibration.cam0, self.calibration.cam1)[view]
        ray = np.r_[undistort_pixels(uv * cam.resolution, cam, normalized=True)[0], 1.]
        origin = np.zeros(3)
        if view:
            ray = self.calibration.R.T @ ray
            origin = -self.calibration.R.T @ self.calibration.T_mm
        if ray[2] <= 1e-8:
            return None
        return origin + (depth - origin[2]) / ray[2] * ray

    def _neck_observations(self, views):
        neck = {}
        if all(view.confidence[4] >= .48 and view.confidence[12] >= .48 for view in views):
            chin = self._triangulate(*(view.points[12] for view in views), max_error=18.)
            nasion = self._triangulate(*(view.points[4] for view in views), max_error=18.)
            if chin is not None and nasion is not None:
                up = nasion - chin
                if np.linalg.norm(up) >= 1.:
                    for i, idx in enumerate((397, 172), 21):
                        if all(view.face.confidence[idx] >= .48 for view in views):
                            jaw = self._triangulate(
                                *(view.face.points_px[idx] / view.size for view in views), max_error=18.
                            )
                            if jaw is not None:
                                point = .78 * jaw + .22 * chin - .22 * up
                                point[2] = np.clip(point[2], chin[2] - 60, chin[2] + 60)
                                neck[i] = point
                    shoulders = []
                    for name in ("shoulder_left", "shoulder_right"):
                        pixels = [view.pose.points_px.get(name) for view in views]
                        uv = [np.asarray(point) / view.size if point is not None else None
                              for view, point in zip(views, pixels)]
                        visible = [point is not None and np.isfinite(point).all()
                                   and 0 <= point[0] <= 1 and .02 <= point[1] <= .98
                                   and view.pose.confidence.get(name, 0.) >= .45
                                   for point, view in zip(uv, views)]
                        xyz = None
                        if all(visible):
                            xyz = self._triangulate(*uv, max_error=28.)
                            if xyz is None or not 250 <= xyz[2] <= 1100 or abs(xyz[2] - chin[2]) > 240:
                                # Fallback to chest-plane projection from the higher-confidence / closer view
                                best = 1 if views[1].pose.confidence.get(name, 0.) >= views[0].pose.confidence.get(name, 0.) else 0
                                xyz = self._chest_plane_shoulder(best, uv[best], chin[2] + 25.)
                        elif any(visible):
                            i = visible.index(True)
                            if uv[1-i] is None or uv[1-i][1] > .95 or views[1-i].pose.confidence.get(name, 0.) < .45:
                                xyz = self._chest_plane_shoulder(i, uv[i], chin[2] + 25.)
                        if xyz is None or not 250 <= xyz[2] <= 1100 or abs(xyz[2] - chin[2]) > 240:
                            break
                        shoulders.append(xyz)

                    if len(shoulders) == 2:
                        left, right = shoulders
                        width = np.linalg.norm(left - right)
                        if 180 <= width <= 620:
                            notch = (left + right) / 2 + min(.06 * width / np.linalg.norm(up), .25) * up
                            midpoint = (chin + notch) / 2
                            derived = {19: notch, 20: midpoint}
                            for idx, shoulder in enumerate(shoulders, 23):
                                upper = neck.get(idx - 2)
                                if upper is not None:
                                    derived[idx] = .62 * notch + .38 * shoulder + .12 * (upper - midpoint)
                                else:
                                    derived[idx] = .62 * notch + .38 * shoulder
                            neck.update({idx: point for idx, point in derived.items()
                                         if abs(point[2] - chin[2]) <= 220})
        for idx, point in neck.items():
            projections = [self._project(i, point) for i in range(2)]
            if all(uv is not None for uv in projections):
                for view, uv in zip(views, projections):
                    view.points[idx], view.confidence[idx], view.glare[idx] = uv[0], .75, 1.

        # Visual 2D neck fallback (confidence 0.35 < 0.48 so it never affects 3D/target safety gates)
        # when stereo 3D chin/nasion/shoulder triangulation was unavailable for any neck point.
        for view in views:
            if not view.face.detected:
                continue
            p = view.points * view.size
            axis = p[4] - p[12]
            fh = float(np.linalg.norm(axis))
            if fh < 1.:
                continue
            up2 = axis / fh
            for idx, jaw_lm in ((21, 397), (22, 172)):
                if view.confidence[idx] == 0 and view.face.confidence[jaw_lm] >= .48:
                    pt = (0.78 * view.face.points_px[jaw_lm] + 0.22 * p[12]) - 0.22 * fh * up2
                    if np.isfinite(pt).all() and np.all((pt >= 0) & (pt < view.size)):
                        view.points[idx], view.confidence[idx], view.glare[idx] = pt / view.size, .35, 1.
            sh_names = ("shoulder_left", "shoulder_right")
            if all(n in view.pose.points_px and view.pose.confidence.get(n, 0.) >= .45 for n in sh_names):
                left2, right2 = (np.asarray(view.pose.points_px[n], dtype=np.float64) for n in sh_names)
                notch2 = 0.5 * (left2 + right2) + min(0.06 * float(np.linalg.norm(left2 - right2)), 0.25 * fh) * up2
                mid2 = 0.5 * (p[12] + notch2)
                cand = {19: notch2, 20: mid2, 23: 0.62 * notch2 + 0.38 * left2, 24: 0.62 * notch2 + 0.38 * right2}
                for idx, pt in cand.items():
                    if view.confidence[idx] == 0 and np.isfinite(pt).all() and np.all((pt >= 0) & (pt < view.size)):
                        view.points[idx], view.confidence[idx], view.glare[idx] = pt / view.size, .35, 1.

    def _project(self, view, xyz):
        cam = (self.calibration.cam0, self.calibration.cam1)[view]
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        if view:
            xyz = xyz @ self.calibration.R.T + self.calibration.T_mm.reshape(3)
        if np.any(xyz[:, 2] <= 0):
            return None
        uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.K, cam.dist_coeffs)
        return (uv.reshape(-1, 2) / cam.resolution).tolist()

    def _sphere(self, view, center, radius):
        center = np.asarray(center)
        origin = -self.calibration.R.T @ self.calibration.T_mm.reshape(3) if view else np.zeros(3)
        axis = center - origin
        distance = np.linalg.norm(axis)
        if distance <= radius or radius <= 0:
            return None
        axis /= distance
        a = np.cross(axis, [0, 1, 0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(axis, [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(axis, a)
        angle = np.arange(48) * (2 * np.pi / 48)
        ring_center = center - (radius**2 / distance) * axis
        tangent_radius = radius * np.sqrt(1 - (radius / distance)**2)
        ring = ring_center + tangent_radius * (np.cos(angle)[:, None]*a + np.sin(angle)[:, None]*b)
        return self._project(view, ring)

    def _evaluate(self, views, seq, timestamps_us, received_at, wire_sizes, target_id, spot_reff_mm):
        payload = bytearray(struct.pack("<IIB", seq, self.crc, target_id))
        for t, (w, h), view in zip(timestamps_us, wire_sizes, views):
            payload.extend(struct.pack("<Q2I", t, w, h))
            payload.extend(np.column_stack((view.points * (w, h), view.confidence, view.glare))
                           .astype("<f8").tobytes())
        elapsed_us = max(1, round((time.monotonic() - received_at) * 1e6))
        payload.extend(struct.pack("<3Q11d", max(timestamps_us) + elapsed_us, 20000, 500000,
                                   .48, spot_reff_mm, self.speed, .02, 2., 0, 0, 0, 0, 0, 1))
        result = self.pipe.evaluate(payload)
        if struct.unpack_from("<IB", result) != (seq, target_id):
            raise RuntimeError("NI25 response does not match frame")
        rows = np.array([RESULT_POINT.unpack_from(result, 5 + i * RESULT_POINT.size) for i in range(25)])
        offset = 5 + len(rows) * RESULT_POINT.size
        valid, *target = RESULT_TARGET.unpack_from(result, offset)
        safety = RESULT_SAFETY.unpack_from(result, offset + RESULT_TARGET.size)
        return rows[:, :3], rows[:, 3].astype(int), bool(valid), np.asarray(target).reshape(2, 3), safety

    def _fit(self, xyz, mask):
        source = self.skull_template[mask]
        observed = xyz[:19][mask]
        source_mean, observed_mean = source.mean(axis=0), observed.mean(axis=0)
        a, b = source - source_mean, observed - observed_mean
        u, singular, vt = np.linalg.svd(a.T @ b)
        sign = np.linalg.det(u @ vt)
        u[:, -1] *= sign
        rotation = u @ vt
        scale = (singular[0] + singular[1] + sign * singular[2]) / np.sum(a**2)
        fit = (self.skull_template - source_mean) @ rotation * scale + observed_mean
        return fit, rotation, scale

    def _fit_se3_2d(self, views, mask, init_rot, init_centroid):
        """6-iter damped 6-DoF SE(3) (scale=1) stereo 2D pixel refinement matching C's SE(3) pose."""
        cam0, cam1 = self.calibration.cam0, self.calibration.cam1
        K0, dist0 = cam0.K, cam0.dist_coeffs
        K1, dist1 = cam1.K, cam1.dist_coeffs
        R_s = self.calibration.R
        T_s = self.calibration.T_mm.reshape(3)
        zero3 = np.zeros(3, dtype=np.float64)

        m0 = mask & (views[0].confidence[:19] >= .48) & (views[0].glare[:19] > 0)
        m1 = mask & (views[1].confidence[:19] >= .48) & (views[1].glare[:19] > 0)
        idx0 = np.flatnonzero(m0)
        idx1 = np.flatnonzero(m1)
        if len(idx0) + len(idx1) < 4:
            return None
        obs0 = views[0].points[idx0] * cam0.resolution
        obs1 = views[1].points[idx1] * cam1.resolution
        tmpl = self.skull_template

        R_col = np.asarray(init_rot, dtype=np.float64).T
        source_mean = tmpl[mask].mean(axis=0)
        tvec = np.asarray(init_centroid, dtype=np.float64) - source_mean @ init_rot
        rvec, _ = cv2.Rodrigues(R_col)
        params = np.concatenate([rvec.reshape(3), tvec.reshape(3)])

        def eval_res(p):
            R_c, _ = cv2.Rodrigues(p[:3])
            t_c = p[3:6]
            parts = []
            if len(idx0):
                c0 = tmpl[idx0] @ R_c.T + t_c
                if np.any(c0[:, 2] <= 1.0):
                    return None
                p0, _ = cv2.projectPoints(c0, zero3, zero3, K0, dist0)
                parts.append((p0.reshape(-1, 2) - obs0).ravel())
            if len(idx1):
                c1 = (tmpl[idx1] @ R_c.T + t_c) @ R_s.T + T_s
                if np.any(c1[:, 2] <= 1.0):
                    return None
                p1, _ = cv2.projectPoints(c1, zero3, zero3, K1, dist1)
                parts.append((p1.reshape(-1, 2) - obs1).ravel())
            return np.concatenate(parts)

        r = eval_res(params)
        if r is None or not np.isfinite(r).all():
            return None
        # Same radial Huber loss and articulated landmarks as metric_sse()
        # in edge/nir25/core.c. Only the pose update is weighted. The C RMSE
        # and the per-anchor checks still use all original observations.
        indices = np.concatenate((idx0, idx1))
        anatomy = np.where((indices >= 9) & (indices <= 12), .25, 1.)

        def objective(residual):
            radius = np.linalg.norm(residual.reshape(-1, 2), axis=1)
            clipped = np.minimum(radius, 4.)
            cost = float(anatomy @ (clipped * (radius - .5 * clipped)))
            weights = anatomy * (4. / np.maximum(radius, 4.))
            return cost, np.repeat(weights, 2)

        cost, weights = objective(r)
        lam = 1e-3
        eps = np.array([1e-5, 1e-5, 1e-5, 1e-2, 1e-2, 1e-2], dtype=np.float64)
        n_r = len(r)
        for _ in range(6):
            J = np.empty((n_r, 6), dtype=np.float64)
            valid_j = True
            for j in range(6):
                p_step = params.copy()
                p_step[j] += eps[j]
                r_step = eval_res(p_step)
                if r_step is None:
                    valid_j = False
                    break
                J[:, j] = (r_step - r) / eps[j]
            if not valid_j:
                break
            weighted_jt = J.T * weights
            H = weighted_jt @ J
            g = weighted_jt @ r
            diag = np.maximum(np.diag(H), 1e-6)
            try:
                step = -np.linalg.solve(H + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                break
            if not np.isfinite(step).all():
                break
            cand = params + step
            r_cand = eval_res(cand)
            if r_cand is not None and np.isfinite(r_cand).all():
                cand_cost, cand_weights = objective(r_cand)
                if cand_cost < cost:
                    params, r, cost = cand, r_cand, cand_cost
                    weights = cand_weights
                    lam = max(lam * 0.3, 1e-6)
                    if np.linalg.norm(step[:3]) < 1e-5 and np.linalg.norm(step[3:6]) < 1e-2:
                        break
                    continue
            lam = min(lam * 5.0, 1e4)

        R_c, _ = cv2.Rodrigues(params[:3])
        t_c = params[3:6]
        fit = tmpl @ R_c.T + t_c
        return fit, R_c.T, 1.0

    def _lip_motion(self, fit, rotation, views, xyz, mask):
        """Predict each lip point from OTHER paired lip points, in head-local mm.

        Only for Studio tracking. Never change C observations, target geometry,
        the rigid head pose, or the personal template. P12 moves with the jaw.
        """
        lip = fit[9:12]
        up = rotation[1]
        shifts = []
        for i, cam in enumerate((self.calibration.cam0, self.calibration.cam1)):
            # Project a one-millimetre displacement through each distorted lens.
            projection = self._project(i, np.vstack((lip, lip + up)))
            if projection is None:
                return fit, np.zeros(3, bool), np.zeros(3)
            base, raised = np.split(np.asarray(projection), 2)
            axis = (raised - base) * cam.resolution
            delta = (views[i].points[9:12] - base) * cam.resolution
            length2 = (axis * axis).sum(axis=1)
            shifts.append(np.divide((delta * axis).sum(axis=1), length2,
                                    out=np.full(3, np.nan), where=length2 > 1e-6))
        a, b = shifts
        motion = (a + b) / 2
        # Epipolar agreement alone cannot reject a wrong disparity along a ray.
        paired = mask[9:12] & (np.abs(a - b) <= 3.) & (np.abs(motion) <= 10.)
        paired &= np.linalg.norm(xyz[9:12] - lip - motion[:, None] * up, axis=1) <= 15.
        offsets = np.zeros(3)
        for j in np.flatnonzero(paired):
            others = motion[paired & (np.arange(3) != j)]
            if others.size and np.ptp(others) <= 3.:
                shared = float(others.mean())
                if shared * motion[j] > 0 and abs(shared - motion[j]) <= 3.:
                    offsets[j] = shared
        predicted = fit.copy()
        predicted[9:12] += offsets[:, None] * up
        return predicted, paired, offsets

    def _geometry_gate(self, xyz, sources, normal, target_id, views, ts, safety, diag):
        (_, reasons, _, count, reproj_valid, rmse, eye_valid, lx, ly, lz, rx, ry, rz,
         _, _, _) = safety
        hard_errors = (CutoffReason.INVALID_TIMESTAMP | CutoffReason.INVALID_INPUT
                       | CutoffReason.NONFINITE_INPUT | CutoffReason.INVALID_CALIBRATION)
        if reasons & hard_errors:
            diag["failure"] = "invalid_input"
            return None, None, False, "HARD"
        if count < 4 or not reproj_valid:
            diag["failure"] = "insufficient_fit"
            return None, None, False, "SOFT_3D"
        # Generic ICT template on an un-enrolled real person yields ~8-40 px RMSE
        # (while direct stereo reprojection is ~1.4 px). Allow diagnostic/enrollment
        # tracking up to 60 px before personal enrollment (core.c still enforces
        # REPROJ_RMSE_TOO_HIGH + cutoff_laser=True whenever rmse > 4.0 px!).
        enrolled = self.personal_profile is not None
        rmse_limit = self.live_rmse_limit if enrolled else 60.0
        if rmse > rmse_limit:
            diag["failure"] = "skull_rmse"
            return None, None, False, "SOFT_3D"
        mask = sources[:19] == PointSource.TRIANGULATED
        fit, rotation, scale = self._fit(xyz, mask)
        if enrolled:
            se3 = self._fit_se3_2d(views, mask, rotation, xyz[:19][mask].mean(axis=0))
            if se3 is None:
                diag["failure"] = "personal_pose"
                return None, None, False, "SOFT_3D"
            fit, rotation, scale = se3
        scale_lo, scale_hi = (.75, 1.25) if enrolled else (.65, 1.40)
        if not scale_lo <= scale <= scale_hi:
            diag["failure"] = "scale"
            return None, None, False, ("JUMP" if enrolled else "SOFT_3D")
        yaw = np.degrees(np.arctan2(rotation[2, 0], -rotation[2, 2]))
        pitch = float(np.degrees(np.arctan2(-rotation[2, 1], np.hypot(rotation[2, 0], rotation[2, 2]))))
        roll = float(np.degrees(np.arctan2(rotation[0, 1], rotation[1, 1])))
        self._last_head_pose_angles = (float(yaw), pitch, roll)
        current = _Geometry(xyz, sources, fit[:15].mean(axis=0), scale, normal, target_id, ts)
        anchors = TARGET_ANCHORS[target_id]
        anchor_fit = fit
        if enrolled:
            anchor_fit, paired, offsets = self._lip_motion(fit, rotation, views, xyz, mask)
            diag["lip_paired"] = paired.tolist()
            diag["lip_shift_mm"] = offsets.round(3).tolist()
        else:
            paired = mask[9:12]
        if any(9 <= j <= 11 and not paired[j - 9] for j in anchors):
            diag["failure"] = "lip_correspondence"
            return None, None, False, ("JUMP" if self.tracking_state == "LOCKED" else "SOFT_3D")
        if rmse <= self.live_rmse_limit:
            for i, view in enumerate(views):
                camera = (self.calibration.cam0, self.calibration.cam1)[i]
                facial = [idx for idx in anchors if idx < 19 and view.confidence[idx] >= .48
                          and view.glare[idx] > 0]
                if facial:
                    predicted = self._project(i, anchor_fit[facial])
                    px_cap = (
                        self.anchor_px_cap
                        if self.anchor_px_cap is not None
                        else (6.0 * max(1.0, float(camera.resolution[0]) / 2880.0))
                    )
                    if anchor_fit is not fit:
                        rigid = self._project(i, fit[facial])
                        if rigid is None or np.any(
                            np.linalg.norm((rigid - view.points[facial]) * camera.resolution, axis=1) > px_cap
                        ):
                            diag["rigid_anchor_failed"] = True
                    if predicted is None or np.any(
                        np.linalg.norm((predicted - view.points[facial]) * camera.resolution, axis=1) > px_cap
                    ):
                        diag["failure"] = "anchor_reprojection"
                        return None, None, False, ("JUMP" if self.tracking_state == "LOCKED" else "SOFT_3D")
        old = self.previous_geometry
        if old is not None and self.tracking_state != "OCCLUDED_SAFE_STOP":
            dt = ts - old.timestamp
            if dt <= 0:
                diag["failure"] = "timestamp"
                return None, None, False, "HARD"
            # Separate transverse (XY, ~0.29 mm/px) from noisy stereo depth (Z, ~3.87 mm/px at B=44 mm)
            d_cent = current.centroid - old.centroid
            xy_jump = float(np.hypot(d_cent[0], d_cent[1]))
            z_jump = abs(float(d_cent[2]))
            xy_limit = min(230. * dt, 15.)
            z_limit = max(45.0, xy_limit * 3.0)
            scale_limit = .05 if rmse <= 4.0 else .14
            jump_kind = "JUMP" if (rmse <= 4.0 and self.tracking_state == "LOCKED") else "SOFT_3D"
            if xy_jump > xy_limit or z_jump > z_limit or abs(scale / old.scale - 1.) > scale_limit:
                diag["failure"] = "head_motion"
                return None, None, False, jump_kind
            common = [i for i in anchors if sources[i] and old.sources[i]]
            if common:
                d_anc = xyz[common] - old.xyz[common]
                anc_xy = np.hypot(d_anc[:, 0], d_anc[:, 1])
                anc_z = np.abs(d_anc[:, 2])
                if np.any(anc_xy > 12.) or np.any(anc_z > (25. if rmse <= 4.0 else 48.)):
                    diag["failure"] = "anchor_motion"
                    return None, None, False, jump_kind
            if rmse <= 4.0 and old.target_id == target_id and np.any(old.normal) and np.any(normal):
                if old.normal @ normal < np.cos(np.deg2rad(15.)):
                    diag["failure"] = "normal_rotation"
                    return None, None, False, jump_kind
        ipd = np.linalg.norm([lx-rx, ly-ry, lz-rz])
        if enrolled and rmse <= self.live_rmse_limit and count >= 6:
            # Validated personal 3D template: scale eye-depth allowance physically with |yaw|,
            # and allow single directly-observed near eye when C99 projects the occluded far eye
            # with expanded safety margin (GuidanceFlag.PROFILE_MODEL_EYE).
            max_eye_dz = float(ipd * np.sin(np.deg2rad(min(abs(yaw) + 15.0, 80.0))) + 18.0)
            eyes_observed = bool(
                mask[:4].all()
                or (abs(yaw) >= 20.0 and (mask[0:2].all() or mask[2:4].all()))
            )
        else:
            max_eye_dz = 28.0 if rmse <= 4.0 else 42.0
            eyes_observed = bool(mask[:4].all())
        eyes_ok = bool(eye_valid and eyes_observed and 48. <= ipd <= 80. and abs(lz-rz) <= max_eye_dz)
        if not eyes_ok:
            diag["failure"] = (
                "eye_geometry" if not eye_valid else "eye_observation" if not eyes_observed
                else "eye_distance" if not 48. <= ipd <= 80. else "eye_depth"
            )
        # A rigid side turn can fail only the eye-depth gate. Preserve its yaw
        # evidence for the diagnostic, while withholding target and eye geometry.
        profile_evidence = bool(eye_valid and eyes_observed and 48. <= ipd <= 80. and count >= 8)
        return current, float(yaw) if profile_evidence else None, eyes_ok, None

    def _clear_profile_evidence(self):
        self.yaws.clear()
        self.profile_geometry = self.profile_metrics = self.profile_time = None

    def _record_profile_evidence(self, geometry, yaw, metrics, ts):
        if yaw is None:
            self._clear_profile_evidence()
            return
        old = self.profile_geometry
        if old is not None:
            dt = ts - old.timestamp
            stable = (0 < dt <= .2 and abs(yaw - self.yaws[-1]) <= 12.
                      and np.linalg.norm(geometry.centroid - old.centroid) <= min(230. * dt, 15.)
                      and abs(geometry.scale / old.scale - 1.) <= .05)
            for prior, metric in zip(self.profile_metrics, metrics):
                stable &= (.88 <= metric.eye_distance / prior.eye_distance <= 1.12
                           and np.linalg.norm(metric.centroid - prior.centroid) <= .25 * metric.eye_distance)
            if not stable:
                self._clear_profile_evidence()
                return
        self.yaws.append(yaw)
        self.profile_geometry, self.profile_metrics, self.profile_time = geometry, metrics, ts

    def _steep_profile(self, ts):
        if len(self.yaws) < 3 or not 0 <= ts - self.profile_time <= .130:
            return False
        recent = np.asarray(tuple(self.yaws)[-3:])
        changes = np.diff(recent)
        return bool(np.all(np.abs(recent) >= 55.) and np.all(recent * recent[0] > 0.)
                    and np.all(np.abs(changes) <= 12.)
                    and (np.all(changes >= -.25) or np.all(changes <= .25)))

    def _pose_occlusion_evidence(self, i, view):
        """Look for a collapsed eye span without using Pose nose or mouth geometry."""
        if self.profile_metrics is None:
            return False
        eyes = []
        for side in ("left", "right"):
            names = [side + "_eye_" + edge for edge in ("inner", "outer")]
            if not all(view.pose.confidence.get(name, 0.) >= .60
                       and name in view.pose.points_px for name in names):
                return False
            eyes.append(np.mean([view.pose.points_px[name] for name in names], axis=0))
        reference = self.profile_metrics[i]
        distance = np.linalg.norm(eyes[0] - eyes[1])
        return not np.isfinite(distance) or distance < .8 * reference.eye_distance

    def _accept(self, views, metrics, geometry):
        if self.tracking_state in ("WAITING", "OCCLUDED_SAFE_STOP"):
            self._reset_filters()
            self.previous_geometry = None
            self.ratio_baselines = [None, None]
            self.tracking_state = "REACQUIRING"
        self.clean_frames = min(self.clean_frames + 1, REQUIRED_FRAMES)
        if self.tracking_state == "TRANSIENT_HOLD" or self.clean_frames == REQUIRED_FRAMES:
            self.tracking_state = "LOCKED"
            self.clean_frames = REQUIRED_FRAMES
        self.hold_time = None
        self.hold_frames = 0
        self.rois = [view.roi for view in views]
        for i, view in enumerate(views):
            if view.face.detected:
                x0, y0, x1, y1 = view.face.bbox_xyxy
                self._roi_centers[i] = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float64)
                self._roi_times[i] = geometry.timestamp
        self.previous_metrics = metrics
        for i, metric in enumerate(metrics):
            if self.ratio_baselines[i] is None:
                self.ratio_baselines[i] = metric.ratios.copy()
            else:
                known = ~np.isfinite(self.ratio_baselines[i]) & np.isfinite(metric.ratios)
                self.ratio_baselines[i][known] = metric.ratios[known]
        old = self.previous_geometry
        dt = geometry.timestamp - old.timestamp if old is not None else 0.
        if 0 < dt < .4:
            velocity = np.linalg.norm(geometry.centroid - old.centroid) / dt
            self.speed = max(velocity, self.speed * np.exp(-dt / .18))
            if self.speed < .5:
                self.speed = 0.
        else:
            self.speed = 0.
        self.previous_geometry = geometry
        if self.tracking_state == "LOCKED":
            self.last_clean_skull_3d = (
                geometry.xyz[:19].copy(), geometry.sources[:19] == PointSource.TRIANGULATED)

    def _reject(self, ts, blocked, strong, both_absent, pose_evidence, *, keep_skull_obs=False):
        self.last_clean_skull_3d = None
        if not keep_skull_obs:
            self.last_skull_observation = None
        self.clean_frames = 0
        if both_absent and not pose_evidence:
            if self.absent_since is None:
                self.absent_since = ts
            if ts - self.absent_since > 3.:
                self.tracking_state = "WAITING"
                self.previous_geometry = None
                self.previous_metrics = [None, None]
                self.ratio_baselines = [None, None]
                self._clear_profile_evidence()
        else:
            self.absent_since = None
        if self.tracking_state == "WAITING":
            return
        if self.tracking_state == "LOCKED" and not strong and blocked[0] == blocked[1]:
            self.tracking_state = "TRANSIENT_HOLD"
            self.hold_time = ts
            self.hold_frames = 1
        elif (self.tracking_state == "TRANSIENT_HOLD" and not strong and blocked[0] == blocked[1]
              and self.hold_frames < 2 and 0 <= ts - self.hold_time <= .130):
            self.hold_frames += 1
        else:
            self.tracking_state = "OCCLUDED_SAFE_STOP"

    def _overlays(self, views, solutions, eyes, radius, valid, center, normal, clean, blocked, ts, tracks):
        locked = self.tracking_state == "LOCKED"
        overlays = []
        for i, view in enumerate(views):
            reference = dict(target=None, eye_spheres=[])
            if self.tracking_state == "TRANSIENT_HOLD":
                last_points = self.last_clean_overlays[i]["points"]
                overlays.append(dict(reference, points=last_points, render_mode="GHOST_HOLD"))
                continue
            if blocked[i]:
                overlays.append(dict(reference, points=[], render_mode="BLANK"))
                continue
            points = []
            for j, (uv, conf, glare, solved) in enumerate(
                    zip(view.points, view.confidence, view.glare, solutions)):
                source = solved["source"] if solved else "OBSERVED"
                observed = uv if conf and glare else None
                if j in tracks:
                    observed = tracks[j][i]
                if not clean and j >= 19:
                    observed = None
                if clean:
                    observed = self.observation_filters[i][j].update(observed, ts)
                if source == "TEMPLATE_FILLED":
                    projection = self._project(i, solved["xyz_cam0_mm"])
                    observed = projection[0] if projection else None
                if clean:
                    observed = self.overlay_filters[i][j].update(observed, ts)
                points.append(dict(u=float(observed[0]), v=float(observed[1]), conf=float(conf),
                                   glare_weight=float(glare), source=source)
                              if observed is not None and np.all((observed >= 0) & (observed <= 1)) else None)
            overlays.append(dict(reference, points=points, render_mode="LIVE"))
            if locked:
                overlays[-1]["target"] = self._project(i, [center, center + 25 * normal]) if valid else None
                overlays[-1]["eye_spheres"] = [self._sphere(i, eye, radius) for eye in eyes]
        if clean and locked:
            self.last_clean_overlays = overlays
        return overlays

    def track(self, image0, image1, *, seq, timestamps_us, received_at, fps,
              target_id=TargetId.NASOLABIAL_LEFT, spot_reff_mm=25., native_sizes=None):
        t0, t1 = timestamps_us
        ts = max(t0, t1) / 1e6
        start = time.monotonic()
        if self._pool is not None:
            images = (image0, image1)
            poses = [self._pool.submit(self._poses[i].detect_view, image)
                     if self._pose_due(i, target_id, seq) else None for i, image in enumerate(images)]
            futures = [self._pool.submit(self._observations, i, image, ts=ts, target_id=target_id,
                                         seq=seq, pose_future=poses[i]) for i, image in enumerate(images)]
            try:
                views = [future.result() for future in futures]
            except BaseException:
                # Drain this pair before a retry can reuse either detector or
                # race a stale write to the decimated pose cache.
                wait(futures + [p for p in poses if p is not None])
                self._last_poses = [None, None]
                self._patches = (None, None)
                self._local_run = 0
                raise
        else:
            views = [
                self._observations(i, image, ts=ts, target_id=target_id, seq=seq)
                for i, image in enumerate((image0, image1))
            ]
        epipolar = self._epipolar_stats(views)
        view_checks = [self._measure_view(i, view) for i, view in enumerate(views)]
        metrics, accepted, severe = zip(*view_checks)
        blocked = [not ok for ok in accepted]
        lost = [not view.face.detected for view in views]
        source_switch = any(missing and view.pose.detected for missing, view in zip(lost, views))
        reason = None
        reject_kind = None
        eyes_ok = False
        eye_sources = [None] * 4
        gate_diag = dict(failure="face_missing" if any(lost) else "view_geometry" if any(blocked) else None)
        strong = any(severe) or any(lost)
        clean = False
        soft_3d = False
        track_sources = None
        captured_skull_obs = False
        self._last_head_pose_angles = None
        count = flags = reasons = 0
        rmse = radius = incidence = None
        eyes = []
        center, normal = np.array([0., 0., 0.]), np.array([0., 0., 1.])
        solutions = [None] * 25
        valid = False
        if any(blocked):
            if any(lost):
                suspect = any(self._pose_occlusion_evidence(i, view)
                              for i, (view, missing) in enumerate(zip(views, lost)) if missing)
                if (self._steep_profile(ts) and not suspect
                        and not any(bad for bad, missing in zip(blocked, lost) if not missing)):
                    reason = "STEEP_PROFILE_TURN"
                elif source_switch and self.tracking_state == "LOCKED":
                    reason = "DETECTOR_SOURCE_SWITCH"
                else:
                    reason = "OCCLUSION_DETECTED"
            else:
                reason = "TRACKING_JUMP_REJECTED"
            if reason != "STEEP_PROFILE_TURN":
                self._clear_profile_evidence()
        else:
            self._neck_observations(views)
            dimensions = self.calibration.cam0.resolution, self.calibration.cam1.resolution
            resolution_mismatch = bool(
                native_sizes is not None and tuple(map(tuple, native_sizes)) != dimensions
            )
            xyz, sources, valid, target, safety = self._evaluate(
                views, seq, timestamps_us, received_at, native_sizes or dimensions, target_id, spot_reff_mm)
            eye_sources = [PointSource(int(source)).name for source in sources[:4]]
            gate_diag["lip_triangulated"] = (sources[9:12] == PointSource.TRIANGULATED).tolist()
            (_, reasons, flags, count, reproj_valid, reproj, eye_valid, lx, ly, lz, rx, ry, rz,
             radius, incidence_valid, incidence_angle) = safety
            geometry, yaw, eyes_ok, reject_kind = self._geometry_gate(
                xyz, sources, target[1] if valid else np.zeros(3), target_id, views, ts, safety, gate_diag)
            # A deformable preview cannot authorize a target rejected by the
            # original rigid check. Keep unmatched lips out of enrollment and 3D.
            if gate_diag.get("rigid_anchor_failed"):
                valid = False
            paired = (gate_diag.get("lip_paired", [False] * 3) if self.personal_profile is not None
                      else gate_diag["lip_triangulated"])
            sources[9:12] = np.where(paired, sources[9:12], PointSource.MISSING)
            for j, present in enumerate(paired, 9):
                if not present:
                    self.spatial_filters[j].reset()
            if resolution_mismatch:
                gate_diag["failure"] = "resolution_mismatch"
            rmse = reproj if reproj_valid else None
            incidence = incidence_angle if incidence_valid else None
            self._record_profile_evidence(geometry, yaw, metrics, ts)
            clean = geometry is not None and eyes_ok and not resolution_mismatch
            steep_turn = geometry is not None and self._steep_profile(ts)
            soft_3d = (not clean) and (not steep_turn) and (
                resolution_mismatch or reject_kind in (None, "SOFT_3D")
            )
            hard_errors = (CutoffReason.INVALID_TIMESTAMP | CutoffReason.INVALID_INPUT
                           | CutoffReason.NONFINITE_INPUT | CutoffReason.INVALID_CALIBRATION)
            if (clean or soft_3d) and not (reasons & hard_errors):
                track_sources = sources
            vis0 = (views[0].confidence[:19] >= .48) & (views[0].glare[:19] > 0)
            vis1 = (views[1].confidence[:19] >= .48) & (views[1].glare[:19] > 0)
            for visible in (vis0, vis1):
                visible[9:13] &= sources[9:13] == PointSource.TRIANGULATED
            valid_2d = vis0 & vis1
            pose_est = self._last_head_pose_angles or self._estimate_monocular_pose(views[0])
            obs_yaw = pose_est[0] if pose_est is not None else yaw
            obs_pitch = pose_est[1] if pose_est is not None else None
            if (clean or soft_3d) and not (reasons & hard_errors) and int(valid_2d[:19].sum()) >= 6:
                tri_mask = sources[:19] == PointSource.TRIANGULATED
                xyz_obs = np.where(tri_mask[:, None], xyz[:19], np.nan)
                self.last_skull_observation = StereoSkullObservation(
                    seq=int(seq),
                    timestamp=float(ts),
                    obs0_px=(views[0].points[:19] * self.calibration.cam0.resolution).copy(),
                    obs1_px=(views[1].points[:19] * self.calibration.cam1.resolution).copy(),
                    valid_mask=valid_2d.copy(),
                    conf0=views[0].confidence[:19].copy(),
                    conf1=views[1].confidence[:19].copy(),
                    xyz_3d=xyz_obs.copy(),
                    triangulated_mask=tri_mask.copy(),
                    yaw_deg=obs_yaw,
                    pitch_deg=obs_pitch,
                    vis0_mask=vis0.copy(),
                    vis1_mask=vis1.copy(),
                )
                captured_skull_obs = True
            if clean:
                self.absent_since = None
                self._accept(views, metrics, geometry)
                if self.tracking_state == "LOCKED":
                    center, normal = target if valid else (center, normal)
                    for i, source in enumerate(sources):
                        filtered = self.spatial_filters[i].update(xyz[i] if source else None, ts)
                        if source:
                            solutions[i] = dict(xyz_cam0_mm=filtered.tolist(), source=PointSource(source).name)
                    eyes = [self.spatial_filters[25+i].update(eye, ts)
                            for i, eye in enumerate(((lx, ly, lz), (rx, ry, rz)))]
            elif soft_3d:
                # Tier-1 visual continuity: BOTH 2D faces cleanly passed anti-jump/topology gates!
                # Never blank 2D dots or flash red occlusion on 3D-only gaps (missing eye canthus,
                # un-enrolled generic-template RMSE/scale mismatch, or <4 stereo common points),
                # while keeping Tier-2 laser/target/eye-sphere 100% fail-closed!
                self.absent_since = None
                self.rois = [view.roi for view in views]
                self.previous_metrics = metrics
                if geometry is not None:
                    self.previous_geometry = geometry
                if geometry is not None and count >= 8:
                    self.last_clean_skull_3d = (
                        geometry.xyz[:19].copy(), geometry.sources[:19] == PointSource.TRIANGULATED
                    )
                else:
                    self.last_clean_skull_3d = None
                for i, source in enumerate(sources):
                    if source:
                        filtered = self.spatial_filters[i].update(xyz[i], ts)
                        solutions[i] = dict(xyz_cam0_mm=filtered.tolist(), source=PointSource(source).name)
                if self.tracking_state == "OCCLUDED_SAFE_STOP":
                    self.clean_frames = 0
                    self.tracking_state = "WAITING"
                    self.previous_metrics = [None, None]
                    self.ratio_baselines = [None, None]
                    self.previous_geometry = None
                elif self.tracking_state in ("LOCKED", "REACQUIRING"):
                    self.clean_frames = 0
                    self.tracking_state = "REACQUIRING"
                reason = None
            else:
                reason = ("STEEP_PROFILE_TURN" if steep_turn else "TRACKING_JUMP_REJECTED")
                blocked = [True, True]

        if (self.tracking_state == "TRANSIENT_HOLD" and ts - self.hold_time > .130):
            self.tracking_state = "OCCLUDED_SAFE_STOP"
        if not clean and not soft_3d:
            head_evidence = any(any(name in view.pose.points_px for name in PROFILE_POINTS.values())
                                for view in views)
            self._reject(ts, blocked, strong, all(lost), head_evidence, keep_skull_obs=captured_skull_obs)
        if self.tracking_state == "WAITING" and reason != "STEEP_PROFILE_TURN":
            reason = None
        valid = bool(valid and clean and self.tracking_state == "LOCKED")
        measured = self.calibration_mode == "measured"
        dimensions = self.calibration.cam0.resolution, self.calibration.cam1.resolution
        calibration_valid = measured and tuple(map(tuple, native_sizes or dimensions)) == dimensions
        tracks = {}
        if (calibration_valid and track_sources is not None and not any(blocked)
                and self.tracking_state != "TRANSIENT_HOLD"):
            tracks = self._local_tracks((image0, image1), views, timestamps_us, track_sources)
        else:
            self._patches = (None, None)
            self._local_run = 0
        gate_diag.update(local_ids=list(tracks), local_frames=self._local_run,
                         local_stable=self._local_run >= REQUIRED_FRAMES)
        overlays = self._overlays(views, solutions, eyes, radius, valid, center, normal,
                                  clean or soft_3d, blocked, ts, tracks)
        # Studio always withholds emission because interlock and beam pose are unavailable.
        reasons |= int(CutoffReason.INVALID_CALIBRATION)
        reason_names = _reason_names(reasons)
        if reason is not None and reason != "STEEP_PROFILE_TURN":
            reason_names.append(reason)
        if 4 <= count < 8:
            reason_names.append("INSUFFICIENT_ARMED_ANCHORS")
        # Live Head Pose HUD summary (3D SE(3) when available, else monocular cam0 PnP fallback)
        pose_angles = self._last_head_pose_angles
        if pose_angles is None and views[0].face.detected:
            pose_angles = self._estimate_monocular_pose(views[0])
        yaw_deg = round(float(pose_angles[0]), 1) if pose_angles is not None else None
        pitch_deg = round(float(pose_angles[1]), 1) if pose_angles is not None else None
        roll_deg = round(float(pose_angles[2]), 1) if pose_angles is not None else None
        eye_margin_expanded = bool(flags & int(GuidanceFlag.PROFILE_MODEL_EYE))
        is_wide_yaw = bool(
            eye_margin_expanded
            or (self.personal_profile is not None and yaw_deg is not None and abs(yaw_deg) >= 25.0)
        )
        profile_side = (
            ("LEFT" if yaw_deg > 0 else "RIGHT")
            if (is_wide_yaw and yaw_deg is not None and abs(yaw_deg) >= 15.0)
            else None
        )
        head_pose = dict(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            pose_mode=("PROFILE_WIDE_YAW" if is_wide_yaw else "FRONTAL_FULL"),
            profile_side=profile_side,
            eye_margin_expanded=eye_margin_expanded,
        )

        # Offline FaceID auto-recognition (fail-closed, zero overhead when no gallery enrolled)
        faceid_payload = None
        if self._faceid_matcher is not None:
            active_sid = self.personal_profile["subject_id"] if self.personal_profile else None
            self._faceid_matcher.active_subject_id = active_sid
            if self._faceid_auto and views[0].face.detected and getattr(self._faceid_matcher, "_gallery", None):
                try:
                    pts15 = (views[0].points[:15] * views[0].size).astype(np.float64)
                    vmask15 = views[0].confidence[:15] >= .48
                    xyz15 = (
                        self.last_skull_observation.xyz_3d[:15]
                        if self.last_skull_observation is not None
                        else None
                    )
                    fid = self._faceid_matcher.observe(
                        image0, pts15, vmask15,
                        timestamp=ts,
                        yaw_deg=float(yaw_deg or 0.0),
                        xyz_3d=xyz15,
                    )
                    if fid.should_switch and fid.recommended_subject_id and fid.recommended_subject_id != active_sid:
                        tpl = self._profiles_root / "profiles" / fid.recommended_subject_id / "skull_template.json"
                        if tpl.is_file():
                            try:
                                select_active_personal_skull(self._profiles_root, fid.recommended_subject_id)
                            except Exception:
                                pass
                            self.reload_template(tpl)
                    elif fid.should_unload and self.personal_profile is not None:
                        self.reload_template(None)
                    faceid_payload = fid.to_dict()
                    self._last_faceid = faceid_payload
                except Exception:
                    faceid_payload = self._last_faceid
            else:
                faceid_payload = dict(
                    enabled=self._faceid_auto,
                    state=("MANUAL" if (not self._faceid_auto and active_sid) else "IDLE"),
                    matched_subject_id=None,
                    confidence=0.0,
                    active_subject_id=active_sid,
                )

        diag = dict(
            blocked=[bool(blocked[0]), bool(blocked[1])], clean=bool(clean),
            soft_3d=bool(soft_3d), eyes_ok=bool(eyes_ok), count=int(count),
            clean_frames=int(self.clean_frames), rej=reject_kind, eye_sources=eye_sources,
            face_detected=[bool(view.face.detected) for view in views], **gate_diag,
        )
        now = time.monotonic()
        interval = now - (self.previous_publish if self.previous_publish is not None else start)
        self.previous_publish = now
        return dict(
            seq=seq, fps=fps, track_fps=round(1 / max(interval, .001), 1),
            latency_ms=round((now-received_at)*1000, 1), sync_delta_ms=abs(t0-t1)/1000,
            calibration_mode=self.calibration_mode, target_id=int(target_id), baseline_mm=self.baseline_mm,
            calib_sig=self.calib_sig, personal_profile=self.personal_profile,
            head_pose=head_pose, faceid=faceid_payload,
            tracking_state=self.tracking_state, occlusion_reason=reason,
            geometry_reject=reject_kind, epipolar=epipolar, diag=diag,
            cam0_occluded=blocked[0], cam1_occluded=blocked[1],
            cam0_face_ok=not blocked[0], cam1_face_ok=not blocked[1],
            reacquire_progress=dict(clean_frames=self.clean_frames, required_frames=REQUIRED_FRAMES),
            filter_reset_epoch=self.filter_reset_epoch,
            points_mm=solutions, cam0_overlay=overlays[0], cam1_overlay=overlays[1],
            target=dict(valid=valid, center_cam0_mm=center.tolist(), normal_cam0=normal.tolist()),
            safety=dict(cutoff_laser=True, cutoff_reasons=reasons, cutoff_reasons_list=reason_names,
                        calibration_valid=calibration_valid,
                        interlock_verified=False,
                        message=(
                            "摄像头分辨率已变更，请在第 2 步重新标定双目"
                            if (measured and not calibration_valid)
                            else ("实时光轴与硬件互锁未验证" if measured else "未加载实测双目标定（预览模式）")
                        ),
                        guidance_flags=flags, skull_common_count=count, reproj_rmse_px=rmse,
                        eye_safe_radius_mm=radius if eyes else None,
                        left_eye_center_cam0_mm=eyes[0].tolist() if eyes else None,
                        right_eye_center_cam0_mm=eyes[1].tolist() if eyes else None,
                        incidence_deg=incidence, head_speed_mm_s=self.speed),
        )
