"""Offline tests for full-resolution stereo skin image evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from dualvision.calibration import CameraIntrinsics, StereoCalibration, epipolar_matrices
from dualvision.capture import pack_rkcif_raw10
from dualvision.landmarks import ViewLandmarks2D, landmarks_from_pixels
from dualvision.skin_detail import analyze_skin_pair, compare_bracket_reports, demosaic_raw10_hq
from dualvision.triangulation import project_cam0_points


class NoFace:
    def detect_pair(self, pair):
        return (ViewLandmarks2D.missing("synthetic"),) * 2


class KnownFace:
    def __init__(self, views):
        self.views = views

    def detect_pair(self, pair):
        return self.views


@pytest.mark.parametrize("pixfmt", ["BG10", "RG10"])
@pytest.mark.parametrize("method", ["ea", "bilinear"])
def test_raw10_demosaic(pixfmt, method):
    phase = (190, 400, 400, 700) if pixfmt == "BG10" else (700, 400, 400, 190)
    raw = np.tile(np.array(phase, dtype=np.uint16).reshape(2, 2), (24, 32))
    raw[:12] += 90
    raw[28:36, 28:36] = 1023
    options = dict(method=method, gamma=1, black_level=0, auto_exposure=False, auto_wb=False)
    normal, stats = demosaic_raw10_hq(raw, pixfmt, flip="none", **options)
    flipped, _ = demosaic_raw10_hq(raw, pixfmt, **options)
    assert normal.shape == (*raw.shape, 3)
    assert normal.dtype == np.uint8
    assert np.array_equal(flipped, normal[::-1, ::-1])
    assert normal[20, 20] == pytest.approx(np.rint(np.array([190, 400, 700]) * 255 / 1023))
    assert np.mean(normal[:12]) > np.mean(normal[-12:])
    assert stats["effective_method"] == method
    assert stats["applied_gain"] == 1
    assert stats["black_level"] == 0
    assert stats["min"] == raw.min()
    assert stats["max"] == raw.max()
    assert stats["mean"] == pytest.approx(raw.mean())
    assert stats["clip_10bit_pct"] == pytest.approx(100 * np.mean(raw >= 1015))
    assert stats["raw_medians_rgb"] == {"R": 700, "G": 400, "B": 190}
    assert [stats[name] for name in ("p01", "p50", "p95", "p99", "p999")] == pytest.approx(
        np.percentile(raw, [1, 50, 95, 99, 99.9]))
    assert stats["dark_noise_std"] >= 0


def test_16_bit_ea_failure_preserves_precision_via_bilinear(monkeypatch):
    raw = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    original = cv2.cvtColor

    def no_u16_ea(image, code):
        if code == cv2.COLOR_BAYER_BGGR2BGR_EA:
            raise cv2.error("EA uint16 unavailable")
        return original(image, code)

    monkeypatch.setattr(cv2, "cvtColor", no_u16_ea)
    fallback, stats = demosaic_raw10_hq(raw, "BG10", method="ea")
    expected, _ = demosaic_raw10_hq(raw, "BG10", method="bilinear")
    assert stats["effective_method"] == "bilinear"
    assert np.array_equal(fallback, expected)


def _skin(width, height):
    y, x = np.ogrid[:height, :width]
    # Isolated dark pores plus shallow horizontal ridges, with smooth gradients.
    pores = np.exp(-((x % 15 - 7) ** 2 + (y % 17 - 8) ** 2) / (2 * 1.6 ** 2))
    surface = 155 - 45 * pores + 7 * np.sin(y * 2 * np.pi / 13) + 5 * np.sin(x * 2 * np.pi / 123)
    return cv2.cvtColor(np.rint(surface).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def fullres():
    return _skin(2880, 1616), _skin(1920, 1080)


def test_focus_and_pore_contrast_full_resolution(fullres):
    sharp, other = fullres
    blurred = cv2.GaussianBlur(other, (0, 0), 2.6)
    report = analyze_skin_pair(sharp, blurred, detector=NoFace())
    assert report["schema"] == "dualvision_skin_detail_v1"
    assert report["distance_mm"] is None
    assert report["comparison"]["sharper_cam"] == "cam0"
    assert report["comparison"]["finer_um_per_px_cam"] is None
    for metric in ("tenengrad", "laplacian_var", "pore_contrast"):
        assert report["cameras"]["cam0"]["rois"]["central"][metric] > report["cameras"]["cam1"]["rois"]["central"][metric]
    assert report["cameras"]["cam0"]["metrics"]["pore_density_per_cm2"] is None


def test_noise_and_glare_full_resolution(fullres):
    first, second = fullres
    noise = np.random.default_rng(5).normal(0, 12, second.shape[:2])
    noisy_gray = np.rint(np.clip(second[:, :, 0] + noise, 0, 255)).astype(np.uint8)
    noisy = cv2.cvtColor(noisy_gray, cv2.COLOR_GRAY2BGR)
    report = analyze_skin_pair(first, noisy, detector=NoFace())
    assert report["cameras"]["cam0"]["metrics"]["snr_db"] > report["cameras"]["cam1"]["metrics"]["snr_db"]
    report = analyze_skin_pair(first, np.full_like(second, 255), detector=NoFace())
    overexposed = report["cameras"]["cam1"]["metrics"]
    assert overexposed["highlight_clip_pct"] == 100
    assert overexposed["pore_contrast"] == 0
    assert overexposed["snr_db"] is None


def _calibrated_face(fullres):
    c0 = CameraIntrinsics("cam0", (1440, 808), np.array([[950., 0, 720], [0, 950, 404], [0, 0, 1]]),
                          np.zeros(5), 0.0)
    c1 = CameraIntrinsics("cam1", (1920, 1080), np.array([[2600., 0, 960], [0, 2600, 540], [0, 0, 1]]),
                          np.zeros(5), 0.0)
    R, T = np.eye(3), np.array([-46., 0, 0])
    E, F = epipolar_matrices(c0.K, c1.K, R, T)
    calibration = StereoCalibration(c0, c1, R, T, E, F, 46., 0., 0.)
    xyz = np.tile([23., 0., 500.], (468, 1))
    xyz[[10, 151, 9], 1] = [-55, -46, -35]
    xyz[[425, 436, 426], :2] = [68, 10]
    xyz[[205, 216, 206], :2] = [-22, 10]
    xyz[[450, 451, 452], :2] = [65, -13]
    xyz[[6, 197, 195], 1] = [-12, 0, 5]
    xyz[[0, 1], :2] = [[-50, 71], [95, -66]]
    views = []
    projected = project_cam0_points(xyz, calibration)
    for points, camera, image in zip(projected, (c0, c1), fullres):
        size = image.shape[1::-1]
        points *= np.asarray(size) / camera.resolution
        views.append(landmarks_from_pixels(points, np.ones(468), size, "synthetic"))
    return calibration, KnownFace(views)


def test_scaled_stereo_resolution_and_artifacts(fullres, tmp_path):
    calib, detector = _calibrated_face(fullres)
    report = analyze_skin_pair(*fullres, calib=calib, detector=detector, output_dir=tmp_path)
    assert report["distance_mm"] == pytest.approx(500, rel=.02)
    assert report["comparison"]["finer_um_per_px_cam"] == "cam1"
    features = {item["feature"]: item for item in report["comparison"]["resolvable_features"]}
    assert features["pigmentation_spots"]["resolvable"] == {"cam0": False, "cam1": True}
    for key, image, fx in zip(("cam0", "cam1"), fullres, (1900, 2600)):
        camera = report["cameras"][key]
        assert camera["um_per_px"] == pytest.approx(500_000 / fx, rel=.02)
        assert camera["px_per_mm"] == pytest.approx(fx / 500, rel=.02)
        assert camera["rois"].keys() == {"forehead", "left_cheek", "right_cheek", "nose", "under_eye"}
        assert np.array_equal(cv2.imread(str(tmp_path / f"{key}_full.png")), image)
        for name, roi in camera["rois"].items():
            x0, y0, x1, y1 = roi["bbox_xyxy"]
            assert 0 <= x0 < x1 <= image.shape[1]
            assert 0 <= y0 < y1 <= image.shape[0]
            saved = cv2.imread(str(tmp_path / f"roi_{name}_{key}.png"))
            assert np.array_equal(saved, image[y0:y1, x0:x1])
            assert roi["pore_density_per_cm2"] > 0
    sheet = cv2.imread(str(tmp_path / "skin_microscope_sheet.png"))
    crop = cv2.imread(str(tmp_path / "roi_forehead_cam0.png"))
    h, w = crop.shape[:2]
    x, y = 20 + w + 18, 64 + 83
    expected_zoom = np.repeat(np.repeat(crop, 3, axis=0), 3, axis=1)
    assert np.array_equal(sheet[y:y + 3 * h, x:x + 3 * w], expected_zoom)
    assert json.loads((tmp_path / "skin_detail_report.json").read_text()) == report
    assert "Feature sampling" in (tmp_path / "skin_detail_report.md").read_text()


def test_single_detected_view_keeps_anatomical_crops(fullres):
    calib, detector = _calibrated_face(fullres)
    one_face = KnownFace((detector.views[0], ViewLandmarks2D.missing("synthetic")))
    report = analyze_skin_pair(*fullres, calib=calib, detector=one_face)
    assert report["distance_mm"] is None
    assert report["comparison"]["sharper_cam"] is None
    assert "forehead" in report["cameras"]["cam0"]["rois"]
    assert report["cameras"]["cam1"]["rois"].keys() == {"central"}


@pytest.mark.parametrize("layout", ["png", "rkcif", "uint16le"])
def test_cli_offline(layout, tmp_path):
    source, out = tmp_path / "input", tmp_path / "out"
    source.mkdir()
    image = _skin(160, 120)
    for key in ("cam0", "cam1"):
        if layout == "png":
            assert cv2.imwrite(str(source / f"{key}.png"), image)
        else:
            mosaic = image[:, :, 0].astype(np.uint16) * 4
            data = pack_rkcif_raw10(mosaic) if layout == "rkcif" else mosaic.astype("<u2").tobytes()
            (source / f"{key}.raw").write_bytes(data)
            (source / f"{key}.json").write_text(json.dumps(
                dict(width=160, height=120, raw_layout=layout)))
    script = Path(__file__).resolve().parents[2] / "scripts/eval_skin_detail.py"
    result = subprocess.run([sys.executable, str(script), "--input-dir", str(source), "--output-dir", str(out),
                             "--demosaic", "ea"], env={**os.environ, "DUALVISION_OFFLINE": "1"},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert str(out / "skin_detail_report.json") in result.stdout
    report = json.loads((out / "skin_detail_report.json").read_text())
    assert report["schema"] == "dualvision_skin_detail_v1"
    assert report["cameras"]["cam0"]["resolution"] == [160, 120]
    stats = report["cameras"]["cam0"]["raw10_stats"]
    if layout == "png":
        assert stats is None
    else:
        assert stats["applied_gain"] == 1
        assert stats["effective_method"] == "ea"


def test_bracket_ranks_each_camera_independently():
    ideal = _skin(480, 320)
    dark = np.clip(ideal.astype(np.int16) - 100, 0, 255).astype(np.uint8)
    clipped = np.full_like(ideal, 255)
    reports = [
        analyze_skin_pair(ideal, dark, label="low", detector=NoFace(),
                          cam0_meta={"exposure": 120, "gain": 10}),
        analyze_skin_pair(clipped, ideal, label="base", detector=NoFace(),
                          cam1_meta={"exposure": 250, "gain": 15}),
    ]
    bracket = compare_bracket_reports(reports)
    assert bracket["best"]["cam0"]["label"] == "low"
    assert bracket["best"]["cam0"]["exposure"] == 120
    assert bracket["best"]["cam1"]["label"] == "base"
    assert bracket["best"]["cam1"]["gain"] == 15
