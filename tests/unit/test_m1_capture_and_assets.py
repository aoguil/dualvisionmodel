"""Unit tests for Milestone 1: canonical assets, raw10 unpacking, demosaicing, and FrameSource."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

import dualvision
from dualvision.canonical_assets import (
    AREA_MM2_GENERIC,
    CANONICAL_MM_GENERIC,
    CANONICAL_TRIANGLES,
    D_IDX_GENERIC,
    D_MASK_GENERIC,
    EYE_L_IDX,
    EYE_L_OUTER_IDX,
    EYE_R_IDX,
    EYE_R_OUTER_IDX,
    FACE_OVAL_RING,
    GENERIC_EYE_SPAN_MM,
    MODEL5_DEF,
    MODEL5_GENERIC,
    NORMALS_GENERIC,
    NOSE_TIP_IDX,
    PNP_IDX,
    TESSELATION,
    TESSELATION_UNDIRECTED,
    compute_face_angles,
    compute_model5,
    compute_normals_and_areas,
    offset_of,
    validate_canonical_frame,
)
from dualvision.capture import (
    CAM0_DEFAULTS,
    CAM1_DEFAULTS,
    CameraFrame,
    FixtureFrameSource,
    RV1126BAdbFrameSource,
    RV1126BSshFrameSource,
    apply_flip,
    demosaic_and_normalize_raw10,
    pack_rkcif_raw10,
    pair_frames_by_timestamp,
    parse_v4l2_verbose_timestamps,
    unpack_rkcif_raw10,
)

NIR_FACEMESH_V2 = Path("/Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2")


def _load_ref_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_required_dependencies_and_exports_importable() -> None:
    import mediapipe
    import onnxruntime
    import open3d
    import scipy
    import trimesh

    assert hasattr(dualvision, "__version__")
    assert hasattr(mediapipe.tasks.vision, "FaceLandmarker")
    assert len(mediapipe.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION) == 2556
    assert np.__version__
    assert scipy.__version__
    assert open3d.__version__
    assert trimesh.__version__
    assert onnxruntime.__version__


def test_canonical_assets_shapes_dtypes_and_signs() -> None:
    assert CANONICAL_MM_GENERIC.shape == (468, 3)
    assert CANONICAL_MM_GENERIC.dtype == np.float32
    assert not CANONICAL_MM_GENERIC.flags.writeable

    assert CANONICAL_TRIANGLES.shape == (898, 3)
    assert CANONICAL_TRIANGLES.dtype == np.uint16
    assert TESSELATION.shape == (2556, 2)
    assert TESSELATION.dtype == np.uint16
    assert TESSELATION_UNDIRECTED.shape == (1322, 2)
    assert TESSELATION_UNDIRECTED.dtype == np.uint16

    assert PNP_IDX.shape == (32,) and PNP_IDX.dtype == np.int32
    assert FACE_OVAL_RING.shape == (36,)
    assert EYE_R_IDX.shape == (16,)
    assert EYE_L_IDX.shape == (16,)
    assert D_MASK_GENERIC.shape == (468,)
    assert D_IDX_GENERIC.shape == (197,)
    assert NORMALS_GENERIC.shape == (468, 3)
    assert AREA_MM2_GENERIC.shape == (468,)
    assert MODEL5_GENERIC.shape == (5, 3) and MODEL5_GENERIC.dtype == np.float32

    report = validate_canonical_frame(CANONICAL_MM_GENERIC)
    assert report["ok"] is True
    assert report["origin_norm_mm"] == pytest.approx(0.0, abs=1e-5)
    assert report["outer_eye_dist_33_263_mm"] == pytest.approx(GENERIC_EYE_SPAN_MM, abs=1e-3)
    assert np.allclose(offset_of(NOSE_TIP_IDX), [0.0, 0.0, 0.0], atol=1e-6)
    assert CANONICAL_MM_GENERIC[EYE_R_OUTER_IDX, 0] < 0.0 < CANONICAL_MM_GENERIC[EYE_L_OUTER_IDX, 0]

    # Verify MODEL5 mouth_left (61, x<0) vs mouth_right (291, x>0) sign convention
    assert MODEL5_DEF["mouth_left"] == 61
    assert MODEL5_DEF["mouth_right"] == 291
    assert MODEL5_GENERIC[3, 0] < 0.0
    assert MODEL5_GENERIC[4, 0] > 0.0
    assert np.allclose(compute_model5(CANONICAL_MM_GENERIC), MODEL5_GENERIC, atol=1e-6)


def test_canonical_assets_match_nir_facetracking_verbatim() -> None:
    if not NIR_FACEMESH_V2.is_dir():
        pytest.skip("Reference NIR_facetracking directory not present")

    ref_cf = _load_ref_module("ref_cf", NIR_FACEMESH_V2 / "canonical_face_mm.py")
    ref_fe = _load_ref_module("ref_fe", NIR_FACEMESH_V2 / "face_mesh_edges.py")
    ref_dp = _load_ref_module("ref_dp", NIR_FACEMESH_V2 / "dose_points.py")

    assert np.array_equal(CANONICAL_MM_GENERIC, ref_cf.CANONICAL_MM)
    assert np.array_equal(TESSELATION, ref_fe.TESSELATION)
    assert tuple(FACE_OVAL_RING.tolist()) == tuple(ref_fe.FACE_OVAL_RING)
    assert tuple(EYE_R_IDX.tolist()) == tuple(ref_fe.EYE_R_IDX)
    assert tuple(EYE_L_IDX.tolist()) == tuple(ref_fe.EYE_L_IDX)
    assert np.allclose(NORMALS_GENERIC, ref_dp.NORMALS, atol=1e-4)
    assert np.array_equal(D_MASK_GENERIC, ref_dp.D_MASK)
    assert np.array_equal(D_IDX_GENERIC, ref_dp.D_IDX)
    assert np.allclose(AREA_MM2_GENERIC, ref_dp.AREA_MM2, rtol=1e-6, atol=1e-6)

    obj_path = NIR_FACEMESH_V2 / "tools" / "data" / "canonical_face_model.obj"
    tris = []
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("f "):
            tris.append([int(tok.split("/")[0]) - 1 for tok in line.split()[1:]])
    assert np.array_equal(CANONICAL_TRIANGLES, np.asarray(tris, dtype=np.uint16))


def test_compute_normals_areas_and_face_angles() -> None:
    normals, areas = compute_normals_and_areas(CANONICAL_MM_GENERIC)
    assert normals.shape == (468, 3) and normals.dtype == np.float32
    assert areas.shape == (468,) and areas.dtype == np.float32
    norms = np.linalg.norm(normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    assert normals[NOSE_TIP_IDX, 2] > 0.5
    assert np.allclose(normals, NORMALS_GENERIC, atol=1e-4)
    assert np.allclose(areas, AREA_MM2_GENERIC, rtol=1e-5, atol=1e-5)

    R_frontal = np.diag([1.0, -1.0, -1.0])
    angles_center = compute_face_angles(R_frontal, np.array([0.0, 0.0, 500.0]))
    assert angles_center["yaw"] == pytest.approx(0.0, abs=1e-6)
    assert angles_center["off"] == pytest.approx(0.0, abs=1e-6)
    assert angles_center["obl"] == pytest.approx(0.0, abs=1e-6)
    assert angles_center["bear"] == pytest.approx(0.0, abs=1e-6)

    angles_side = compute_face_angles(R_frontal, np.array([500.0, 0.0, 500.0]))
    assert angles_side["off"] == pytest.approx(0.0, abs=1e-6)
    assert angles_side["bear"] == pytest.approx(45.0, abs=1e-5)
    assert angles_side["obl"] == pytest.approx(45.0, abs=1e-5)


def test_unpack_and_pack_rkcif_raw10_le40_roundtrip_and_padding() -> None:
    # Exact hand-checked 4-pixel -> 5-byte LE40 encoding:
    # p0=0x3FF (1023), p1=0x000 (0), p2=0x2AA (682), p3=0x155 (341)
    p = np.array([[1023, 0, 682, 341, 17, 512, 888, 42]], dtype=np.uint16)
    raw_bytes = pack_rkcif_raw10(p, stride=256)
    assert len(raw_bytes) == 256
    # Active bytes = 8 * 5 // 4 = 10; padding [10:256] must be zeros
    assert raw_bytes[10:] == b"\x00" * 246
    # Check first 5 bytes explicitly
    assert list(raw_bytes[:5]) == [0xFF, 0x03, 0xA0, 0x6A, 0x55]
    unpacked = unpack_rkcif_raw10(raw_bytes, width=8, height=1, stride=256)
    assert np.array_equal(unpacked, p)

    # Full sensor geometry strides (2880x1616 stride 3840 and 1920x1080 stride 2560)
    rng = np.random.default_rng(42)
    img0 = rng.integers(0, 1024, size=(16, 2880), dtype=np.uint16)
    packed0 = pack_rkcif_raw10(img0, stride=CAM0_DEFAULTS["stride"])
    assert len(packed0) == 16 * 3840
    assert np.array_equal(unpack_rkcif_raw10(packed0, width=2880, height=16, stride=3840), img0)

    img1 = rng.integers(0, 1024, size=(12, 1920), dtype=np.uint16)
    packed1 = pack_rkcif_raw10(img1, stride=CAM1_DEFAULTS["stride"])
    assert len(packed1) == 12 * 2560
    assert np.array_equal(unpack_rkcif_raw10(packed1, width=1920, height=12, stride=2560), img1)


def test_unpack_pack_rkcif_raw10_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        unpack_rkcif_raw10(b"\x00" * 16, width=6, height=2)
    with pytest.raises(ValueError, match="Stride"):
        unpack_rkcif_raw10(b"\x00" * 16, width=8, height=2, stride=8)
    with pytest.raises(ValueError, match="Expected"):
        unpack_rkcif_raw10(b"\x00" * 10, width=8, height=2, stride=10)
    with pytest.raises(ValueError, match="1023"):
        pack_rkcif_raw10(np.array([[1024, 0, 0, 0]], dtype=np.uint16))


def test_demosaic_bayer_channel_fidelity_and_flips() -> None:
    # Verify OpenCV Bayer mapping preserves true B / G / R channels for BG10 and RG10
    raw_bg10_blue = np.zeros((24, 24), dtype=np.uint16)
    raw_bg10_blue[0::2, 0::2] = 900  # B position in BGGR
    bgr_blue = demosaic_and_normalize_raw10(
        raw_bg10_blue, "BG10", flip="none", auto_wb=False, auto_exposure=False, gamma=1.0
    )
    interior_b = bgr_blue[4:-4, 4:-4].mean(axis=(0, 1))
    assert interior_b[0] > 200.0 and interior_b[1] < 5.0 and interior_b[2] < 5.0

    raw_bg10_red = np.zeros((24, 24), dtype=np.uint16)
    raw_bg10_red[1::2, 1::2] = 900  # R position in BGGR
    bgr_red = demosaic_and_normalize_raw10(
        raw_bg10_red, "BG10", flip="none", auto_wb=False, auto_exposure=False, gamma=1.0
    )
    interior_r = bgr_red[4:-4, 4:-4].mean(axis=(0, 1))
    assert interior_r[2] > 200.0 and interior_r[0] < 5.0 and interior_r[1] < 5.0

    raw_rg10_red = np.zeros((24, 24), dtype=np.uint16)
    raw_rg10_red[0::2, 0::2] = 900  # R position in RGGB
    bgr_rg_red = demosaic_and_normalize_raw10(
        raw_rg10_red, "RG10", flip="none", auto_wb=False, auto_exposure=False, gamma=1.0
    )
    interior_rg_r = bgr_rg_red[4:-4, 4:-4].mean(axis=(0, 1))
    assert interior_rg_r[2] > 200.0 and interior_rg_r[0] < 5.0 and interior_rg_r[1] < 5.0

    # Verify post-demosaic flips
    img = np.arange(12, dtype=np.uint8).reshape(3, 4, 1).repeat(3, axis=2)
    assert np.array_equal(apply_flip(img, "none"), img)
    assert np.array_equal(apply_flip(img, "h"), img[:, ::-1, :])
    assert np.array_equal(apply_flip(img, "v"), img[::-1, :, :])
    assert np.array_equal(apply_flip(img, "hv"), img[::-1, ::-1, :])
    assert np.array_equal(apply_flip(img, "180"), cv2.rotate(img, cv2.ROTATE_180))
    with pytest.raises(ValueError, match="Unsupported flip"):
        apply_flip(img, "diag")


def test_parse_v4l2_verbose_timestamps_and_pairing() -> None:
    verbose_log = "\n".join(
        [
            "idx: 0 seq:      0 bytesused: 6205440 ts: 1472.834880",
            "idx: 1 seq:      1 bytesused: 6205440 ts: 1472.868214 delta: 33.334 ms",
            "idx: 2 seq:      2 bytesused: 6205440 ts: 1472.901548 delta: 33.334 ms",
            "idx: 0 seq:      3 bytesused: 6205440 ts: 1472.934882 delta: 33.334 ms",
            "idx: 1 seq:      4 bytesused: 6205440 ts: 1472.968214 delta: 33.332 ms fps: 30.00",
        ]
    )
    kept = parse_v4l2_verbose_timestamps(verbose_log, stream_skip=2, stream_count=3)
    assert [e["seq"] for e in kept] == [2, 3, 4]
    assert kept[0]["timestamp_ms"] == pytest.approx(1472901.548, abs=1e-6)
    assert parse_v4l2_verbose_timestamps(verbose_log, stream_skip=2, stream_count=0) == []

    # Simulate realistic ~109.5ms startup skew between cam0 and cam1
    cam0 = [
        CameraFrame("cam0_sc530ai", np.zeros((2, 2, 3), dtype=np.uint8), t, idx)
        for idx, t in enumerate([1000.0, 1033.3, 1066.7, 1100.0, 1133.3, 1166.7], start=2)
    ]
    cam1 = [
        CameraFrame("cam1_gc2093", np.zeros((2, 2, 3), dtype=np.uint8), t, idx)
        for idx, t in enumerate([1109.5, 1142.8, 1176.2, 1209.5], start=2)
    ]
    pairs = pair_frames_by_timestamp(cam0, cam1, max_sync_delta_ms=16.7)
    assert len(pairs) == 3
    assert [(p.cam0.frame_index, p.cam1.frame_index) for p in pairs] == [(5, 2), (6, 3), (7, 4)]
    assert all(p.sync_delta_ms == pytest.approx(9.5, abs=0.05) for p in pairs)

    # Tighter threshold rejects > 5ms pairs
    assert pair_frames_by_timestamp(cam0, cam1, max_sync_delta_ms=5.0) == []


def test_fixture_frame_source_images_manifest_and_raw(tmp_path: Path) -> None:
    cam0_dir = tmp_path / "cam0"
    cam1_dir = tmp_path / "cam1"
    cam0_dir.mkdir()
    cam1_dir.mkdir()

    img0 = np.full((16, 24, 3), 120, dtype=np.uint8)
    img1 = np.full((12, 16, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(cam0_dir / "000.png"), img0)
    cv2.imwrite(str(cam1_dir / "000.png"), img1)

    with FixtureFrameSource(tmp_path, loop=False) as src:
        assert len(src) == 1
        pair = src.capture_pair()
        assert pair.cam0.image_bgr.shape == (16, 24, 3)
        assert pair.cam1.image_bgr.shape == (12, 16, 3)
        assert pair.sync_delta_ms == 0.0
        with pytest.raises(StopIteration):
            src.capture_pair()

    # Manifest with .raw LE40 files and sync threshold violation check
    raw_dir = tmp_path / "raw_manifest"
    raw_dir.mkdir()
    r0 = np.full((8, 16), 500, dtype=np.uint16)
    r1 = np.full((8, 12), 400, dtype=np.uint16)
    (raw_dir / "c0.raw").write_bytes(pack_rkcif_raw10(r0, stride=256))
    (raw_dir / "c1.raw").write_bytes(pack_rkcif_raw10(r1, stride=256))
    manifest = {
        "pairs": [
            {
                "pair_id": 0,
                "cam0_path": "c0.raw",
                "cam1_path": "c1.raw",
                "cam0_width": 16,
                "cam0_height": 8,
                "cam0_stride": 256,
                "cam1_width": 12,
                "cam1_height": 8,
                "cam1_stride": 256,
                "cam0_timestamp_ms": 100.0,
                "cam1_timestamp_ms": 125.0,
            }
        ]
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    src_raw = FixtureFrameSource(raw_dir, loop=True)
    with pytest.raises(RuntimeError, match="sync_delta_ms"):
        src_raw.capture_pair(max_sync_delta_ms=16.7)
    pair_ok = src_raw.capture_pair(max_sync_delta_ms=30.0)
    assert pair_ok.cam0.image_bgr.shape == (8, 16, 3)
    assert pair_ok.cam1.image_bgr.shape == (8, 12, 3)


def test_rv1126b_adb_source_commands_and_mocked_capture_restore() -> None:
    ctrl_cmds = RV1126BAdbFrameSource.build_safe_subdev_ctrl_cmds(
        cam0_exposure=400, cam0_gain=64, cam1_exposure=1120, cam1_gain=64
    )
    assert len(ctrl_cmds) == 2
    assert "hflip" not in " ".join(ctrl_cmds) and "vflip" not in " ".join(ctrl_cmds)
    assert "/dev/v4l-subdev10" in ctrl_cmds[0] and "/dev/v4l-subdev5" in ctrl_cmds[1]

    cap_cmd = RV1126BAdbFrameSource.build_simultaneous_capture_cmd(stream_skip=2, stream_count=9)
    assert "--stream-skip=2 --stream-count=9" in cap_cmd
    assert "/dev/video1" in cap_cmd and "/dev/video12" in cap_cmd

    # Mock full capture sequence without touching physical hardware
    src = RV1126BAdbFrameSource(stream_skip=1, capture_margin=2, auto_wb=False, auto_exposure=False)
    frame0_bytes = CAM0_DEFAULTS["height"] * CAM0_DEFAULTS["stride"]
    frame1_bytes = CAM1_DEFAULTS["height"] * CAM1_DEFAULTS["stride"]
    stream_count = 3

    shell_calls: list[str] = []
    vpss_states = iter(["active", "suspended", "active"])

    class FakeProc:
        def __init__(self, stdout: str = "", returncode: int = 0) -> None:
            self.stdout = stdout
            self.stderr = ""
            self.returncode = returncode

    def fake_shell(shell_cmd: str, check: bool = True, timeout: float | None = None) -> FakeProc:
        shell_calls.append(shell_cmd)
        if "printf 'locked" in shell_cmd:
            return FakeProc("locked\n")
        if "printf 'released" in shell_cmd:
            return FakeProc("released\n")
        if "printf 'cleared" in shell_cmd:
            return FakeProc("cleared\n")
        if "runtime_status" in shell_cmd:
            return FakeProc(next(vpss_states))
        if "ps | grep '[r]kipc'" in shell_cmd:
            return FakeProc("1234 root 400m S /oem/usr/bin/rkipc\n")
        if "cat /tmp/cam0.log" in shell_cmd:
            lines = "\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame0_bytes} ts: {10.0 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            )
            return FakeProc(lines)
        if "cat /tmp/cam1.log" in shell_cmd:
            lines = "\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame1_bytes} ts: {10.005 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            )
            return FakeProc(lines)
        if "wc -c /tmp/cam0.raw" in shell_cmd:
            return FakeProc(f"{stream_count * frame0_bytes} /tmp/cam0.raw\n")
        if "wc -c /tmp/cam1.raw" in shell_cmd:
            return FakeProc(f"{stream_count * frame1_bytes} /tmp/cam1.raw\n")
        return FakeProc("")

    fake_raw0 = b"\x20" * (stream_count * frame0_bytes)
    fake_raw1 = b"\x30" * (stream_count * frame1_bytes)

    def fake_pull(remote_path: str, local_path: Path, timeout: float | None = None) -> bytes:
        return fake_raw0 if "cam0" in remote_path else fake_raw1

    with (
        patch.object(src, "_run_adb_shell", side_effect=fake_shell),
        patch.object(src, "_pull_file", side_effect=fake_pull),
        patch("dualvision.capture.time.sleep", return_value=None),
    ):
        pair = src.capture_pair(max_sync_delta_ms=16.7)

    assert pair.source_mode == "adb_vicap_raw"
    assert pair.sync_delta_ms == pytest.approx(5.0, abs=0.05)
    assert pair.cam0.image_bgr.shape == (1616, 2880, 3)
    assert pair.cam1.image_bgr.shape == (1080, 1920, 3)
    assert any("RkLunch-stop.sh" in c for c in shell_calls)
    assert any("rm -f /tmp/cam0.raw /tmp/cam1.raw" in c for c in shell_calls)
    assert any("start-stop-daemon" in c for c in shell_calls)


def test_rv1126b_ssh_source_selective_pull_and_cli_validation(tmp_path: Path) -> None:
    key_file = tmp_path / "id_ed25519"
    key_file.write_text("dummy-key\n", encoding="utf-8")

    src = RV1126BSshFrameSource(
        host="192.168.0.23",
        user="root",
        port=2222,
        identity_file=key_file,
        stream_skip=1,
        capture_margin=2,
        auto_wb=False,
        auto_exposure=False,
    )
    assert src.ssh_target == "root@192.168.0.23"
    assert src.serial == "ssh:root@192.168.0.23"
    base = src._ssh_base()
    assert "-p" in base and "2222" in base
    assert "-i" in base and str(key_file) in base
    assert base[-1] == "root@192.168.0.23"

    frame0_bytes = CAM0_DEFAULTS["height"] * CAM0_DEFAULTS["stride"]
    frame1_bytes = CAM1_DEFAULTS["height"] * CAM1_DEFAULTS["stride"]
    stream_count = 3
    vpss_states = iter(["active", "suspended", "active"])
    ssh_cmds: list[str] = []

    class FakeProc:
        def __init__(self, stdout: str | bytes = "", returncode: int = 0) -> None:
            self.stdout = stdout
            self.stderr = "" if isinstance(stdout, str) else b""
            self.returncode = returncode

    def fake_subprocess_run(cmd: list[str], capture_output: bool = True, text: bool = False, timeout: float = 30.0, check: bool = False):
        del capture_output, timeout, check
        remote_cmd = cmd[-1]
        ssh_cmds.append(remote_cmd)
        if not text:
            if "/tmp/cam0.raw" in remote_cmd:
                assert f"bs={frame0_bytes}" in remote_cmd and "count=1" in remote_cmd
                return FakeProc(b"\x20" * frame0_bytes)
            if "/tmp/cam1.raw" in remote_cmd:
                assert f"bs={frame1_bytes}" in remote_cmd and "count=1" in remote_cmd
                return FakeProc(b"\x30" * frame1_bytes)
            raise AssertionError(f"Unexpected binary ssh cmd: {remote_cmd}")
        if "printf 'locked" in remote_cmd:
            return FakeProc("locked\n")
        if "printf 'released" in remote_cmd:
            return FakeProc("released\n")
        if "printf 'cleared" in remote_cmd:
            return FakeProc("cleared\n")
        if "runtime_status" in remote_cmd:
            return FakeProc(next(vpss_states))
        if "ps | grep '[r]kipc'" in remote_cmd:
            return FakeProc("380 root 491m S< rkipc -a /oem/usr/share/iqfiles\n")
        if "cat /tmp/cam0.log" in remote_cmd:
            lines = "\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame0_bytes} ts: {10.0 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            )
            return FakeProc(lines)
        if "cat /tmp/cam1.log" in remote_cmd:
            lines = "\n".join(
                f"idx: {i%3} seq: {i} bytesused: {frame1_bytes} ts: {10.004 + i * 0.033333:.6f}"
                for i in range(1 + stream_count)
            )
            return FakeProc(lines)
        if "wc -c /tmp/cam0.raw" in remote_cmd:
            return FakeProc(f"{stream_count * frame0_bytes} /tmp/cam0.raw\n")
        if "wc -c /tmp/cam1.raw" in remote_cmd:
            return FakeProc(f"{stream_count * frame1_bytes} /tmp/cam1.raw\n")
        return FakeProc("")

    with (
        patch("dualvision.capture.subprocess.run", side_effect=fake_subprocess_run),
        patch("dualvision.capture.time.sleep", return_value=None),
    ):
        pair = src.capture_pair(max_sync_delta_ms=16.7)

    assert pair.source_mode == "ssh_vicap_raw"
    assert pair.sync_delta_ms == pytest.approx(4.0, abs=0.05)
    assert pair.cam0.image_bgr.shape == (1616, 2880, 3)
    assert pair.cam1.image_bgr.shape == (1080, 1920, 3)
    assert src.last_capture_diagnostics["transport"] == "ssh"
    assert any("dd if=/tmp/cam0.raw" in c for c in ssh_cmds)
    assert any("dd if=/tmp/cam1.raw" in c for c in ssh_cmds)
    assert any("start-stop-daemon" in c for c in ssh_cmds)

    # CLI rejects --source live-ssh without --ssh-host
    from dualvision.cli import main as cli_main

    dummy_calib = tmp_path / "calib.json"
    dummy_calib.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="host must be"):
        RV1126BSshFrameSource(host="   ")
    assert cli_main(["--source", "live-ssh", "--output-dir", str(tmp_path / "out")]) == 1
