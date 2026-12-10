"""Native-resolution stereo skin imaging and optical quality measurements."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from .calibration import StereoCalibration
from .capture import (
    CAM0_DEFAULTS, CAM1_DEFAULTS, CameraFrame, StereoFramePair,
    apply_flip, estimate_raw10_black_level,
)
from .landmarks import DualViewLandmarkDetector, ViewLandmarks2D
from .triangulation import triangulate_landmarks


_CAMERA_DEFAULTS = {"cam0": CAM0_DEFAULTS, "cam1": CAM1_DEFAULTS}
_PHASE = {"BG10": "BGGR", "RG10": "RGGB", "GB10": "GBRG", "GR10": "GRBG"}
# MediaPipe subject-relative sides. The rectangles use a small fraction of face size
# around interior landmarks rather than including the full landmark polygon.
_ROIS = {
    "forehead": ((10, 151, 9), (0.26, 0.11)),
    "left_cheek": ((425, 436, 426), (0.13, 0.10)),
    "right_cheek": ((205, 216, 206), (0.13, 0.10)),
    "nose": ((6, 197, 195), (0.08, 0.12)),
    "under_eye": ((450, 451, 452), (0.11, 0.045)),
}
_DEPTH_IDS = [6, 168, 197, 195, 205, 425]


def _raw10_statistics(raw10, pixelformat, black_level):
    raw = np.asarray(raw10)
    if (raw.ndim != 2 or min(raw.shape) < 3 or raw.dtype.kind not in "ui"
            or raw.min() < 0 or raw.max() > 1023):
        raise ValueError("Expected a RAW10 Bayer integer image at least 3×3 with values in [0, 1023]")
    phase = pixelformat.strip().upper()
    phase = _PHASE.get(phase, phase)
    if phase not in _PHASE.values():
        raise ValueError(f"Unsupported Bayer pixelformat {pixelformat!r}")
    black = estimate_raw10_black_level(raw, black_level)
    if not np.isfinite(black) or not 0 <= black < 1023:
        raise ValueError("Black level must be in [0, 1023)")
    hist = np.bincount(raw.ravel().astype(np.intp, copy=False), minlength=1024)
    cumulative = hist.cumsum()
    ranks = np.array([0.01, 0.50, 0.95, 0.99, 0.999]) * (raw.size - 1)
    lower = np.searchsorted(cumulative, np.floor(ranks), side="right")
    upper = np.searchsorted(cumulative, np.ceil(ranks), side="right")
    quantiles = lower + (ranks % 1) * (upper - lower)

    # Combine both green phases before measuring the sensor color medians.
    planes = [raw[y::2, x::2] for y in range(2) for x in range(2)]
    samples = {
        color: np.concatenate([plane.ravel()
                               for plane, channel in zip(planes, phase) if channel == color])
        for color in "RGB"
    }
    medians = {color: float(np.median(values)) for color, values in samples.items()}
    # Use same-color neighboring differences in the dark tail. Dividing the
    # pair residual by sqrt(2) estimates the per-pixel standard deviation.
    dark_differences = []
    for plane in planes:
        first = plane[::2, :-1:2].astype(np.float32)
        second = plane[::2, 1::2].astype(np.float32)
        first = first[:, :second.shape[1]]
        if first.size:
            dark = (first + second) * 0.5
            keep = dark <= np.percentile(dark, 5)
            dark_differences.append((first - second)[keep])
    noise = np.concatenate(dark_differences) if dark_differences else np.zeros(1)
    stats = {
        "black_level": black, "min": int(raw.min()), "max": int(raw.max()),
        "mean": float(hist @ np.arange(1024) / raw.size),
        **dict(zip(("p01", "p50", "p95", "p99", "p999"), map(float, quantiles))),
        "clip_10bit_pct": float(100 * hist[1015:].sum() / raw.size),
        "dark_noise_std": float(np.std(noise) / np.sqrt(2)),
        "raw_medians_rgb": medians,
    }
    return raw, phase, stats


def demosaic_raw10_hq(
    raw10: np.ndarray, pixelformat: str, *, flip: str = "hv", method: str = "ea",
    black_level: str | float = "auto", gamma: float = 2.2,
    auto_exposure: bool = True, auto_wb: bool = True,
) -> tuple[np.ndarray, dict]:
    """Render sensor RAW10 to upright BGR and retain pre-render sensor statistics."""
    if method not in ("ea", "bilinear"):
        raise ValueError("Demosaic method must be ea or bilinear")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be finite and positive")
    raw, phase, stats = _raw10_statistics(raw10, pixelformat, black_level)
    bayer = raw.astype(np.uint16) << 6
    bilinear = getattr(cv2, f"COLOR_BAYER_{phase}2BGR")
    effective = method
    if method == "ea":
        try:
            bgr = cv2.cvtColor(bayer, getattr(cv2, f"COLOR_BAYER_{phase}2BGR_EA"))
        except (cv2.error, AttributeError):
            # Preserve 10-bit source precision on OpenCV builds without 16-bit EA.
            effective = "bilinear"
            bgr = cv2.cvtColor(bayer, bilinear)
    else:
        bgr = cv2.cvtColor(bayer, bilinear)
    black = stats["black_level"]
    image = bgr.astype(np.float32)
    image *= 1.0 / 64
    image -= black
    image /= 1023 - black
    np.clip(image, 0, 1, out=image)
    gain = 1.0
    if auto_exposure:
        luma = cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY)
        p995 = float(np.percentile(luma, 99.5))
        if 0.015 < p995 < 0.85:
            gain = min(6.0, 0.92 / p995)
            image *= gain
            np.clip(image, 0, 1, out=image)
    if auto_wb:
        means = image[::4, ::4].mean(axis=(0, 1))
        if np.all(means > 1e-4):
            image *= np.clip(means.mean() / means, 0.4, 2.5)
            np.clip(image, 0, 1, out=image)
    np.power(image, 1 / gamma, out=image)
    rendered = np.rint(image * 255).astype(np.uint8)
    return apply_flip(rendered, flip), dict(stats, effective_method=effective, applied_gain=gain)


def _detect(images, detector):
    frames = [CameraFrame(key, image, 0.0, 0) for key, image in images.items()]
    pair = StereoFramePair(0, *frames, 0.0, "skin_detail")
    if detector is not None:
        return detector.detect_pair(pair)
    try:
        with DualViewLandmarkDetector() as default:
            return default.detect_pair(pair)
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        return tuple(ViewLandmarks2D.missing("mediapipe_unavailable") for _ in frames)


def _roi_boxes(image, view, use_landmarks):
    height, width = image.shape[:2]

    def bounded(center, size):
        x, y = center
        rx, ry = np.asarray(size) / 2
        return (max(0, min(width - 1, int(x - rx))), max(0, min(height - 1, int(y - ry))),
                min(width, max(1, int(np.ceil(x + rx)))), min(height, max(1, int(np.ceil(y + ry)))))

    if not use_landmarks:
        return {"central": bounded((width / 2, height / 2), (min(width * .24, 480), min(height * .24, 360)))}
    x0, y0, x1, y1 = view.bbox_xyxy
    span = np.array([x1 - x0, y1 - y0])
    boxes = {}
    for name, (indices, fraction) in _ROIS.items():
        ids = list(indices)
        if np.all(view.confidence[ids] > 0):
            box = bounded(view.points_px[ids].mean(axis=0), span * fraction)
            if min(box[2] - box[0], box[3] - box[1]) >= 4:
                boxes[name] = box
    return boxes


def _stereo_depth(calib, images, views):
    if calib is None or not all(view.detected for view in views):
        return None, {}
    # Use calibration-grid observations for the established epipolar and
    # reprojection thresholds. Report focal lengths on the actual image grids.
    reference_views = []
    focal = {}
    for (key, image), view in zip(images.items(), views):
        camera = getattr(calib, key)
        reference_views.append(replace(view, points_px=view.points_px * (
            np.asarray(camera.resolution) / image.shape[1::-1])))
        focal[key] = float(camera.K[0, 0] * image.shape[1] / camera.resolution[0])
    face = triangulate_landmarks(*reference_views, calib)
    ids = [index for index in _DEPTH_IDS if face.valid_mask[index]]
    if not ids:
        return None, {}
    return float(np.median(face.points_cam0_mm[ids, 2])), focal


def _luma_stats(gray):
    p05, p50, p95, p99 = np.percentile(gray, [5, 50, 95, 99])
    return dict(luma_mean=float(gray.mean()), luma_p05=float(p05), luma_p50=float(p50),
                luma_p95=float(p95), luma_p99=float(p99), clip_pct=float(100 * np.mean(gray >= 250)))


def _verdict(tenengrad):
    # Sobel energy measured on 8-bit rendered luma with an unnormalized 3×3 kernel.
    if tenengrad >= 180:
        return "sharp"
    return "acceptable" if tenengrad >= 50 else "soft"


def _roi_metrics(crop, um_per_px):
    luma = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = luma.astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    tenengrad = float(np.mean(dx ** 2 + dy ** 2))

    fine = cv2.GaussianBlur(gray, (0, 0), .8)
    middle = cv2.GaussianBlur(gray, (0, 0), 1.5)
    coarse = cv2.GaussianBlur(gray, (0, 0), 4)
    detail = middle - coarse
    finest = gray - fine
    # Dilate the glare mask across the DoG support to avoid counting halos.
    glare = crop.max(axis=2) >= 250
    usable = cv2.dilate(glare.astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    if usable.any():
        contrast = float(np.sqrt(np.mean(detail[usable] ** 2)))
        micro = float(np.sqrt(np.mean((gray - middle)[usable] ** 2)))
        # Pores remain dark local extrema after band-pass filtering. Keep at
        # most one detection per connected plateau in the 5×5 minimum map.
        local = cv2.erode(detail, np.ones((5, 5), np.uint8))
        pores = usable & (detail == local) & (detail < -max(1.0, 1.25 * contrast))
        count = cv2.connectedComponents(pores.astype(np.uint8))[0] - 1
        density = float(count / (usable.sum() * (um_per_px / 10000) ** 2)) if um_per_px else None
        structure = np.hypot(cv2.Sobel(coarse, -1, 1, 0), cv2.Sobel(coarse, -1, 0, 1))
        smooth = usable & (structure <= np.percentile(structure[usable], 35))
        residual = finest[smooth]
        sigma = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        snr = float(20 * np.log10(max(.5, gray[smooth].mean()) / max(float(sigma), .5)))
        hf_ratio = float(np.sum(finest[usable] ** 2) / max(1e-6, np.sum((gray - coarse)[usable] ** 2)))
    else:
        contrast = micro = hf_ratio = 0.0
        density = snr = None
    return dict(**_luma_stats(luma), tenengrad=tenengrad,
                laplacian_var=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                hf_energy_ratio=hf_ratio, edge_width_px=None, verdict=_verdict(tenengrad),
                pore_contrast=contrast, pore_density_per_cm2=density, micro_contrast_rms=micro,
                highlight_clip_pct=float(100 * glare.mean()), snr_db=snr)


def _median_metrics(rois):
    metrics = {}
    for name in ("tenengrad", "laplacian_var", "hf_energy_ratio", "edge_width_px",
                 "pore_contrast", "pore_density_per_cm2", "micro_contrast_rms", "highlight_clip_pct",
                 "snr_db", "luma_mean", "luma_p05", "luma_p50", "luma_p95", "luma_p99", "clip_pct"):
        values = [roi[name] for roi in rois.values() if roi[name] is not None]
        metrics[name] = float(np.median(values)) if values else None
    metrics["verdict"] = _verdict(metrics["tenengrad"])
    return metrics


def _comparison(cameras):
    a, b = (camera["um_per_px"] for camera in cameras.values())
    finer = None if a is None or b is None or np.isclose(a, b) else ("cam0" if a < b else "cam1")
    rois0, rois1 = (camera["rois"] for camera in cameras.values())
    shared = rois0.keys() & rois1.keys()
    sharper = None
    if shared:
        left, right = (np.median([rois[name]["tenengrad"] for name in shared]) for rois in (rois0, rois1))
        if not np.isclose(left, right):
            sharper = "cam0" if left > right else "cam1"
    features = []
    for name, size in (("coarse_pores", 200), ("fine_pores", 80), ("fine_wrinkles", 120),
                       ("pigmentation_spots", 600), ("telangiectasia", 100)):
        pixels = {key: size / cam["um_per_px"] if cam["um_per_px"] else None
                  for key, cam in cameras.items()}
        features.append(dict(feature=name, size_um=size, required_px=2.5, pixels=pixels,
                             resolvable={key: value >= 2.5 if value is not None else None
                                         for key, value in pixels.items()}))
    detail = []
    for key, camera in cameras.items():
        m = camera["metrics"]
        pitch = camera["um_per_px"]
        sampling = f"{pitch:.1f} µm/px" if pitch else "物理分辨率未知"
        verdict = {"sharp": "清晰", "acceptable": "尚可", "soft": "偏软"}[m["verdict"]]
        detail.append(f'{key} {sampling}，{verdict}（梯度能量 {m["tenengrad"]:.1f}），'
                      f'亮度中位数 {m["luma_p50"]:.1f}，高光裁切 {m["highlight_clip_pct"]:.1f}%，'
                      f'毛孔尺度对比度 {m["pore_contrast"]:.2f}')
    summary = "；".join(detail) + "。"
    fallback = [key for key, cam in cameras.items() if cam["roi_source"] == "central_heuristic"]
    if fallback:
        summary += f'{"、".join(fallback)} 使用中心区域估计。'
    return dict(finer_um_per_px_cam=finer, sharper_cam=sharper, summary_cn=summary,
                resolvable_features=features)


def _write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def _metric_label(metrics):
    return (f'Focus {metrics["tenengrad"]:.1f} | Pore contrast {metrics["pore_contrast"]:.2f}'
            f' | Highlight clip {metrics["highlight_clip_pct"]:.1f}%')


def _microscope_sheet(crops, cameras):
    names = tuple(dict.fromkeys(name for _, name in crops))
    margin, gap, header = 20, 18, 83
    caption_width = 550
    col_width = {key: max([caption_width] + [4 * crop.shape[1] + gap for (cam, _), crop in crops.items()
                                           if cam == key]) for key in cameras}
    heights = {name: header + 3 * max(crop.shape[0] for (_, roi), crop in crops.items() if roi == name)
               for name in names}
    sheet = np.full((64 + sum(heights.values()) + (len(names) + 1) * margin,
                     sum(col_width.values()) + 3 * margin, 3), (24, 22, 22), np.uint8)

    def caption(text, x, y, scale=.56):
        cv2.putText(sheet, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 238, 242), 1, cv2.LINE_AA)

    caption("Skin microscope comparison", margin, 43, .94)
    y = 64
    for name in names:
        x = margin
        for key, camera in cameras.items():
            crop = crops.get((key, name))
            caption(f'{key}  /  {name.replace("_", " ")}', x, y + 18, .69)
            if crop is not None:
                caption(_metric_label(camera["rois"][name]), x, y + 43)
                height, width = crop.shape[:2]
                zoom_x, top = x + width + gap, y + header
                caption("1:1", x, top - 8, .47)
                caption("300% nearest neighbor", zoom_x, top - 8, .47)
                sheet[top:top + height, x:x + width] = crop
                sheet[top:top + 3 * height, zoom_x:zoom_x + 3 * width] = cv2.resize(
                    crop, (3 * width, 3 * height), interpolation=cv2.INTER_NEAREST)
            else:
                caption("ROI unavailable", x, y + 43)
            x += col_width[key] + margin
        y += heights[name] + margin
    return sheet


def _write_report(output_dir, images, crops, report):
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    artifacts = report["artifacts"]
    for key, image in images.items():
        filename = f"{key}_full.png"
        _write_png(dest / filename, image)
        artifacts[key] = filename
    artifacts["roi_crops"] = {}
    for (key, name), crop in crops.items():
        filename = f"roi_{name}_{key}.png"
        _write_png(dest / filename, crop)
        artifacts["roi_crops"].setdefault(key, {})[name] = filename
    artifacts.update(microscope_sheet="skin_microscope_sheet.png",
                     comparison_sheet="skin_microscope_sheet.png",
                     report_json="skin_detail_report.json", report_md="skin_detail_report.md")
    _write_png(dest / artifacts["microscope_sheet"], _microscope_sheet(crops, report["cameras"]))
    (dest / artifacts["report_json"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [f'# Skin detail evaluation — {report["label"]}', "", report["comparison"]["summary_cn"], "",
             f'Capture time (UTC) · {report["captured_utc"]}', "",
             f'Demosaic · {report["demosaic_method"]}', ""]
    if report["distance_mm"] is not None:
        lines.extend([f'Distance · {report["distance_mm"]:.1f} mm', ""])
    lines += [
        "| Camera | ROI | Tenengrad | Laplacian variance | Pore contrast | Highlights clipped | SNR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, camera in report["cameras"].items():
        for name, m in camera["rois"].items():
            snr = "—" if m["snr_db"] is None else f'{m["snr_db"]:.1f} dB'
            lines.append(f'| {key} | {name} | {m["tenengrad"]:.1f} | {m["laplacian_var"]:.1f} | '
                         f'{m["pore_contrast"]:.2f} | {m["highlight_clip_pct"]:.2f}% | {snr} |')
    lines.extend(["", "## Feature sampling at 2.5 px", "", "| Feature | Size (µm) | cam0 | cam1 |",
                  "| --- | ---: | ---: | ---: |"])
    for feature in report["comparison"]["resolvable_features"]:
        samples = ["—" if count is None else f"{count:.2f} px" for count in feature["pixels"].values()]
        lines.append(f'| {feature["feature"]} | {feature["size_um"]} | {samples[0]} | {samples[1]} |')
    lines += ["", f'[Microscope comparison sheet]({artifacts["microscope_sheet"]})', ""]
    (dest / artifacts["report_md"]).write_text("\n".join(lines), encoding="utf-8")


def analyze_skin_pair(
    cam0_bgr: np.ndarray | None, cam1_bgr: np.ndarray | None, *,
    calib: StereoCalibration | None = None,
    cam0_raw10: np.ndarray | None = None, cam1_raw10: np.ndarray | None = None,
    cam0_meta: dict | None = None, cam1_meta: dict | None = None,
    output_dir: str | Path | None = None, label: str = "fullres",
    demosaic_method: str = "bilinear", detector=None,
) -> dict:
    """Analyze two upright BGR images or render RAW10 when a BGR image is None.

    Metadata can supply sensor format, flip, black level, gamma, auto exposure
    and white balance, or precomputed raw10_stats for an already-rendered image.
    Detector injection uses the same detect_pair protocol as the production detector.
    """
    if demosaic_method not in ("ea", "bilinear"):
        raise ValueError("Demosaic method must be ea or bilinear")
    images, cameras, crops = {}, {}, {}
    for (key, defaults), image, raw, metadata in zip(
        _CAMERA_DEFAULTS.items(), (cam0_bgr, cam1_bgr), (cam0_raw10, cam1_raw10), (cam0_meta, cam1_meta)
    ):
        metadata = dict(metadata or {})
        stats = metadata.pop("raw10_stats", None)
        if raw is not None and (image is None or stats is None):
            pixelformat = metadata.get("pixelformat", defaults["pixelformat"])
            black = metadata.get("black_level", "auto")
            if image is None:
                image, stats = demosaic_raw10_hq(
                    raw, pixelformat, method=demosaic_method,
                    flip=metadata.get("flip", defaults["flip"]), black_level=black,
                    gamma=metadata.get("gamma", 2.2), auto_exposure=metadata.get("auto_exposure", True),
                    auto_wb=metadata.get("auto_wb", True))
            else:
                _, _, stats = _raw10_statistics(raw, pixelformat, black)
                stats.update(effective_method=metadata.get("effective_method"),
                             applied_gain=metadata.get("applied_gain"))
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 1):
            raise ValueError(f"{key} needs a nonempty uint8 BGR image or a RAW10 mosaic")
        images[key] = image
        cameras[key] = dict(metadata=metadata, raw10_stats=stats, resolution=list(image.shape[1::-1]))
    captured = next((cam["metadata"]["captured_utc"] for cam in cameras.values()
                     if cam["metadata"].get("captured_utc")), datetime.now(timezone.utc).isoformat())
    views = _detect(images, detector)
    distance, focal = _stereo_depth(calib, images, views)
    for (key, image), view in zip(images.items(), views):
        regions = _roi_boxes(image, view, view.detected)
        if not regions:
            regions = _roi_boxes(image, view, False)
        fx = focal.get(key)
        pitch = distance * 1000 / fx if fx else None
        rois = {}
        for name, (x0, y0, x1, y1) in regions.items():
            crop = image[y0:y1, x0:x1]
            crops[key, name] = crop
            rois[name] = dict(bbox_xyxy=[x0, y0, x1, y1], **_roi_metrics(crop, pitch))
        agg_metrics = _median_metrics(rois)
        exp_stats = _luma_stats(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        face_bbox = list(map(float, view.bbox_xyxy)) if view.detected else None
        face_width = float(face_bbox[2] - face_bbox[0]) if face_bbox is not None else None
        cameras[key].update(
            fx_px=fx, um_per_px=pitch, px_per_mm=fx / distance if fx else None,
            detected=bool(view.detected),
            face_detected=bool(view.detected),
            face_bbox_px=face_bbox,
            face_width_px=face_width,
            detector_backend=view.detector_backend,
            roi_source="central_heuristic" if "central" in rois else "landmarks",
            rois=rois,
            metrics=agg_metrics,
            exposure=exp_stats,
            focus_score=dict(
                tenengrad=agg_metrics["tenengrad"],
                laplacian_var=agg_metrics["laplacian_var"],
                hf_energy_ratio=agg_metrics["hf_energy_ratio"],
                edge_width_px=agg_metrics["edge_width_px"],
                verdict=agg_metrics["verdict"],
            ),
            skin_texture=dict(
                pore_contrast=agg_metrics["pore_contrast"],
                pore_density_per_cm2=agg_metrics["pore_density_per_cm2"],
                micro_contrast_rms=agg_metrics["micro_contrast_rms"],
                highlight_clip_pct=agg_metrics["highlight_clip_pct"],
                snr_db=agg_metrics["snr_db"],
            ),
            exposure_stats=dict(**exp_stats, raw10_stats=stats),
        )
    report = dict(schema="dualvision_skin_detail_v1", label=label, captured_utc=captured,
                  demosaic_method=demosaic_method, distance_mm=distance, cameras=cameras,
                  comparison=_comparison(cameras), artifacts={})
    if output_dir is not None:
        _write_report(output_dir, images, crops, report)
    return report


def compare_bracket_reports(reports: list[dict]) -> dict:
    """Rank each camera independently using ROI luma, clipping, SNR, and focus."""
    if not reports:
        raise ValueError("At least one bracket report is required")
    rankings, best = {}, {}
    for key in _CAMERA_DEFAULTS:
        candidates = []
        for index, report in enumerate(reports):
            camera = report["cameras"][key]
            m = camera["metrics"]
            raw = camera.get("raw10_stats") or {}
            clipping = max(m["highlight_clip_pct"], raw.get("clip_10bit_pct", 0))
            midtone = max(0, 1 - abs(m["luma_p50"] - 145) / 145)
            snr = np.clip((m["snr_db"] or 0) / 45, 0, 1)
            sharpness = m["tenengrad"] / (m["tenengrad"] + 180)
            score = .35 * midtone + .4 * max(0, 1 - clipping / 6) + .15 * snr + .1 * sharpness
            meta = camera["metadata"]
            candidates.append(dict(label=report["label"], index=index, score=float(score),
                                   exposure=meta.get("exposure"), gain=meta.get("gain")))
        rankings[key] = sorted(candidates, key=lambda value: value["score"], reverse=True)
        best[key] = rankings[key][0]
    by_idx: dict[int, float] = {}
    for key in _CAMERA_DEFAULTS:
        for cand in rankings[key]:
            by_idx[cand["index"]] = by_idx.get(cand["index"], 0.0) + float(cand["score"])
    best_index = max(by_idx, key=lambda idx: by_idx[idx])
    return dict(rankings=rankings, best=best, best_index=int(best_index), best_label=reports[best_index]["label"])
