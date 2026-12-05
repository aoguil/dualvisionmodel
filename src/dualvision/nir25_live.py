"""Latest-pair stereo landmark tracking and diagnostic NI25 projections."""
from __future__ import annotations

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
    load_calibration_bin, save_calibration_bin,
)
from .head_cues import ProfilePoseDetector
from .landmarks import DualViewLandmarkDetector
from .spec_25pt import CutoffReason, PointSource, TargetId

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
            hard_clip_frac = float(np.mean(r_f >= 253.0))
            if np.any(red_glare) or hard_clip_frac >= 0.5:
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
    def __init__(self, executable, calibration_path):
        self.proc = subprocess.Popen(
            [str(executable), "--calib", str(calibration_path), "--binary"],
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
    empty = {"points": [None] * 25, "eye_spheres": [], "target": None}
    return dict(
        seq=0, fps=0, track_fps=0, latency_ms=0, calibration_mode="unavailable",
        cam0_overlay=empty, cam1_overlay=empty, points_mm=[None] * 25,
        safety=dict(cutoff_laser=True, cutoff_reasons=int(reason),
                    cutoff_reasons_list=_reason_names(reason), guidance_flags=0,
                    skull_common_count=0, reproj_rmse_px=None, eye_safe_radius_mm=None,
                    incidence_deg=None, head_speed_mm_s=0),
        **fields,
    )


class Nir25LiveTracker:
    """Own one serial stream, its models, filters, and persistent evaluator."""

    def __init__(self, calibration_path, *, executable=None, face=None, pose=None):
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
        self.face = face
        self.pose = pose
        self._own_face = face is None
        self._own_pose = pose is None
        self.pipe = None
        try:
            if self.face is None:
                self.face = DualViewLandmarkDetector()
            if self.pose is None:
                self.pose = ProfilePoseDetector()
            with tempfile.TemporaryDirectory(prefix="dualvision-nir25-") as directory:
                # Snapshot the same verified calibration for Python and the evaluator.
                dvsc = save_calibration_bin(self.calibration, Path(directory) / "stereo.dvsc")
                self.crc = struct.unpack_from("<I", dvsc.read_bytes(), 24)[0]
                self.pipe = _Ni25Pipe(executable or ROOT / "artifacts/edge_build/host/rv1126b_nir25_cli", dvsc)
                # Keep the snapshot alive until the child has opened it and replied.
                self.pipe.evaluate(self._empty_input())
        except BaseException:
            self.close()
            raise
        self.reset()

    def _empty_input(self):
        views = b"".join(
            struct.pack("<Q2I", 0, *cam.resolution) + bytes(800)
            for cam in (self.calibration.cam0, self.calibration.cam1)
        )
        return struct.pack("<IIB", 0, self.crc, 0) + views + struct.pack(
            "<3Q11d", 0, 20000, 500000, .5, 25, 0, .02, 2, 0, 0, 0, 0, 0, 1)

    def close(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        if self._own_face and self.face is not None:
            self.face.close()
            self.face = None
        if self._own_pose and self.pose is not None:
            self.pose.close()
            self.pose = None

    def reset(self, smoothing="balanced"):
        self.rois = [None, None]
        cutoff, beta = {"smooth": (.45, 10.), "balanced": (.8, 15.), "fast": (1.5, 20.)}[smoothing]
        self.observation_filters = [[OneEuroFilter(cutoff, beta) for _ in range(25)] for _ in range(2)]
        self.overlay_filters = [[OneEuroFilter(cutoff, beta) for _ in range(25)] for _ in range(2)]
        self.spatial_filters = [OneEuroFilter(2., .035) for _ in range(27)]
        self.speed = 0.
        self.previous_head = {}
        self.previous_time = None
        self.previous_publish = None

    def _observations(self, view, image, ts):
        h, w = image.shape[:2]
        old_roi = self.rois[view]
        face = self.face.detect_view(image, old_roi)
        if not face.detected and old_roi is not None:
            face = self.face.detect_view(image)
        pose = self.pose.detect_view(image)
        points, confidence = np.zeros((25, 2)), np.zeros(25)
        self.rois[view] = None
        if face.detected:
            x0, y0, x1, y1 = face.bbox_xyxy
            margin = 0.45 * max(x1 - x0, y1 - y0)
            self.rois[view] = (max(0, int(x0-margin)), max(0, int(y0-margin)),
                               min(w, int(np.ceil(x1+margin))), min(h, int(np.ceil(y1+margin))))
            points[:15] = face.points_px[list(FACE_INDICES)]
            confidence[:15] = face.confidence[list(FACE_INDICES)]
        else:
            for i, name in PROFILE_POINTS.items():
                if name in pose.points_px:
                    points[i], confidence[i] = pose.points_px[name], pose.confidence[name] * .8

        up = np.array([0., -1.])
        face_height = 0.
        if face.detected:
            axis = points[4] - points[12]
            face_height = np.linalg.norm(axis)
            if face_height > 1:
                up = axis / face_height
        elif confidence[6] and min(confidence[9:11]) > 0:
            axis = points[6] - points[9:11].mean(axis=0)
            length = np.linalg.norm(axis)
            if length > 1:
                up, face_height = axis / length, 2.5 * length

        for side, i, brow, rim, jaw in (("left", 15, 454, 356, 397), ("right", 17, 234, 127, 172)):
            name = side + "_ear_tragus"
            other_name = ("right" if side == "left" else "left") + "_ear_tragus"
            occluded = False
            if face.detected:
                cheek_width = np.linalg.norm(face.points_px[brow] - points[6])
                opposite_width = np.linalg.norm(face.points_px[234 if i == 15 else 454] - points[6])
                if opposite_width > 1.0 and cheek_width < 0.55 * opposite_width:
                    occluded = True
            elif name in pose.points_px and other_name in pose.points_px and confidence[6] > 0:
                # At steep profile turns (>60 deg), hide the occluded far-side ear that collapses near nose/eye.
                d_self = np.linalg.norm(np.asarray(pose.points_px[name]) - points[6])
                d_other = np.linalg.norm(np.asarray(pose.points_px[other_name]) - points[6])
                if d_other > 1.0 and d_self < 0.62 * d_other:
                    occluded = True

            if not occluded:
                if name in pose.points_px:
                    points[i], confidence[i] = pose.points_px[name], pose.confidence[name]
                    if face.detected:
                        # Blend toward preauricular contour so P15/P17 sit on the anatomical tragus (耳屏).
                        points[i] = 0.45 * points[i] + 0.55 * face.points_px[brow]
                elif face.detected:
                    points[i], confidence[i] = face.points_px[brow], 0.35
                if confidence[i] and face_height > 1:
                    points[i + 1] = points[i] + 0.18 * face_height * up
                    if face.detected:
                        points[i + 1] = 0.75 * points[i + 1] + 0.25 * face.points_px[rim]
                    confidence[i + 1] = 0.85 * confidence[i]

            if face.detected:
                neck = 21 if i == 15 else 22
                # Pull upper lateral neck inward from wide jaw corner toward anatomical neck silhouette.
                jaw_inward = 0.78 * face.points_px[jaw] + 0.22 * points[12]
                points[neck] = jaw_inward - 0.22 * face_height * up
                confidence[neck] = 0.78 * face.confidence[jaw]

        shoulders = ("shoulder_left", "shoulder_right")
        if all(name in pose.points_px for name in shoulders):
            left, right = (np.asarray(pose.points_px[name]) for name in shoulders)
            weight = min(pose.confidence[name] for name in shoulders)
            points[19] = .5 * (left + right) + min(.06 * np.linalg.norm(left - right), .25 * face_height) * up
            confidence[19] = .85 * weight
            if confidence[12] or (min(confidence[9:11]) and face_height > 1):
                chin = points[12] if confidence[12] else points[9:11].mean(axis=0) - .33 * face_height * up
                points[20] = .5 * (chin + points[19])
                confidence[20] = min(confidence[19], confidence[12] or min(confidence[9:11]))
            for i, shoulder in enumerate((left, right)):
                points[23+i] = .62 * points[19] + .38 * shoulder
                confidence[23+i] = .85 * weight
                if not confidence[21+i] and confidence[20] and confidence[15+2*i]:
                    points[21+i] = .65 * points[15+2*i] + .35 * points[23+i]
                    confidence[21+i] = .75 * min(confidence[15+2*i], weight)

        valid = np.isfinite(points).all(axis=1) & (points >= 0).all(axis=1) & (points < (w, h)).all(axis=1)
        confidence = np.where(valid, confidence, 0.)
        glare = np.clip(_glare(image, np.where(valid[:, None], points, 0), confidence), 0, 1)
        for i, filter_ in enumerate(self.observation_filters[view]):
            filtered = filter_.update(points[i] / w if confidence[i] and glare[i] else None, ts)
            if filtered is not None:
                points[i] = filtered * w
        points[confidence == 0] = 0
        return points / (w, h), confidence, glare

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

    def track(self, image0, image1, *, seq, timestamps_us, received_at, fps,
              target_id=TargetId.NASOLABIAL_LEFT, spot_reff_mm=25., native_sizes=None):
        t0, t1 = timestamps_us
        ts = max(t0, t1) / 1e6
        start = time.monotonic()
        views = [self._observations(i, image, t / 1e6)
                 for i, (image, t) in enumerate(zip((image0, image1), timestamps_us))]
        dimensions = (self.calibration.cam0.resolution, self.calibration.cam1.resolution)
        wire_sizes = native_sizes or dimensions
        payload = bytearray(struct.pack("<IIB", seq, self.crc, target_id))
        for t, (w, h), (points, conf, glare) in zip(timestamps_us, wire_sizes, views):
            payload.extend(struct.pack("<Q2I", t, w, h))
            payload.extend(np.column_stack((points * (w, h), conf, glare)).astype("<f8").tobytes())
        elapsed_us = max(1, round((time.monotonic() - received_at) * 1e6))
        payload.extend(struct.pack("<3Q11d", max(t0, t1) + elapsed_us, 20000, 500000,
                                   .48, spot_reff_mm, self.speed, .02, 2., 0, 0, 0, 0, 0, 1))
        result = self.pipe.evaluate(payload)
        if struct.unpack_from("<IB", result) != (seq, target_id):
            raise RuntimeError("NI25 response does not match frame")
        offset = 5
        solutions = []
        raw_head = {}
        for i in range(25):
            x, y, z, source = RESULT_POINT.unpack_from(result, offset)
            offset += RESULT_POINT.size
            if source == PointSource.TRIANGULATED and i in (0, 1, 2, 3, 4):
                raw_head[i] = np.array([x, y, z])
            xyz = self.spatial_filters[i].update((x, y, z) if source else None, ts)
            solutions.append(dict(xyz_cam0_mm=xyz.tolist(), source=PointSource(source).name) if xyz is not None else None)
        valid, *target_geometry = RESULT_TARGET.unpack_from(result, offset)
        offset += RESULT_TARGET.size
        (_, reasons, flags, count, reproj_valid, rmse, eye_valid, lx, ly, lz, rx, ry, rz,
         radius, incidence_valid, incidence) = RESULT_SAFETY.unpack_from(result, offset)
        eyes = []
        for i, center in enumerate(((lx, ly, lz), (rx, ry, rz))):
            pos = self.spatial_filters[25+i].update(center if eye_valid else None, ts)
            if pos is not None:
                eyes.append(pos)
                if all(index in raw_head for index in (2*i, 2*i + 1)):
                    raw_head[25+i] = np.asarray(center)
        if self.previous_time is not None and 0 < ts - self.previous_time < .4:
            dt = ts - self.previous_time
            common = raw_head.keys() & self.previous_head.keys()
            velocity = [np.linalg.norm(raw_head[i] - self.previous_head[i]) for i in common]
            sample = min(float(np.median(velocity)) / dt, 2000.0) if velocity else 0.0
            self.speed = max(sample, self.speed * np.exp(-dt / .18))
            if self.speed < 0.5:
                self.speed = 0.0
        else:
            self.speed = 0.0
        self.previous_head, self.previous_time = raw_head, ts

        overlays = []
        for i, (points, conf, glare) in enumerate(views):
            overlay = []
            for j, solved in enumerate(solutions):
                source = solved["source"] if solved else "OBSERVED"
                if source == "TEMPLATE_FILLED":
                    projection = self._project(i, solved["xyz_cam0_mm"])
                    uv = projection[0] if projection else None
                elif conf[j]:
                    uv = points[j]
                else:
                    uv = None
                uv = self.overlay_filters[i][j].update(uv, ts)
                overlay.append(dict(u=float(uv[0]), v=float(uv[1]), conf=float(conf[j]),
                                    glare_weight=float(glare[j]), source=source)
                               if uv is not None and np.all((uv >= 0) & (uv <= 1)) else None)
            center, normal = np.asarray(target_geometry).reshape(2, 3)
            target = self._project(i, [center, center + 25 * normal]) if valid else None
            overlays.append(dict(points=overlay, target=target,
                                 eye_spheres=[self._sphere(i, eye, radius) for eye in eyes]))

        # The CLI is a diagnostic evaluator. Studio has no live beam pose or hardware interlock.
        reasons |= int(CutoffReason.INVALID_CALIBRATION)
        if self.calibration_mode == "nominal_preview":
            message = "未加载实测双目标定（预览模式）"
        else:
            message = "实时光轴与硬件互锁未验证"
        now = time.monotonic()
        interval = now - (self.previous_publish if self.previous_publish is not None else start)
        self.previous_publish = now
        return dict(
            seq=seq, fps=fps, track_fps=round(1 / max(interval, .001), 1),
            latency_ms=round((now-received_at)*1000, 1), sync_delta_ms=abs(t0-t1)/1000,
            calibration_mode=self.calibration_mode, target_id=int(target_id),
            points_mm=solutions, cam0_overlay=overlays[0], cam1_overlay=overlays[1],
            target=dict(valid=bool(valid), center_cam0_mm=center.tolist(), normal_cam0=normal.tolist()),
            safety=dict(cutoff_laser=True, cutoff_reasons=reasons, cutoff_reasons_list=_reason_names(reasons),
                        message=message, guidance_flags=flags, skull_common_count=count,
                        reproj_rmse_px=rmse if reproj_valid else None,
                        eye_safe_radius_mm=radius if eye_valid else None,
                        left_eye_center_cam0_mm=eyes[0].tolist() if eyes else None,
                        right_eye_center_cam0_mm=eyes[1].tolist() if eyes else None,
                        incidence_deg=incidence if incidence_valid else None, head_speed_mm_s=self.speed),
        )
