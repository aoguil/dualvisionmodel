"""Tests for the C99 --serve-stdio IPC bridge, unified tracking, bundle staging/deploy, CLI and Studio endpoints."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import threading
import urllib.request

import cv2
import numpy as np
import pytest

from dualvision.calibration import load_calibration_bin, save_calibration
from dualvision.cli import main as cli_main
from dualvision.edge_bridge import (
    DEFAULT_HOST_EDGE_CLI,
    EdgeTrackerClient,
    deploy_edge_bundle_ssh,
    make_temp_edge_client,
    run_synthetic_tracking,
    stage_edge_bundle,
    synthetic_view_2d,
    track_from_2d,
)
from dualvision.flame_head import load_head_profile_bin, save_head_profile_npz
from dualvision.head_multiview import fit_multiview_head_neck
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.head_tracker import (
    FullHeadTracker,
    compute_aim_safety,
    compute_eye_safety_clearance_mm,
    render_tracking_overlay,
)
from dualvision.web_studio import StudioSession, create_studio_server

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def host_cli() -> Path:
    subprocess.run(["make", "-C", str(_ROOT / "edge"), "all"], check=True, capture_output=True)
    assert DEFAULT_HOST_EDGE_CLI.is_file()
    return DEFAULT_HOST_EDGE_CLI


@pytest.fixture(scope="module")
def scenario():
    ds = generate_synthetic_multiview_dataset(seed=7)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="bridge_subj", calibration=ds.calibration)
    return ds, fit.profile


def _rot_delta_deg(a, b) -> float:
    d = np.asarray(a) @ np.asarray(b).T
    return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0))))


def test_pitch_is_the_second_euler_angle(scenario) -> None:
    ds, profile = scenario
    truth = ds.view_truths[4]  # +12 yaw / -20 pitch chin-up
    state = FullHeadTracker(profile).track_stereo(
        landmarks_468_cam0_mm=truth.landmarks_468_cam0_mm,
        landmarks_468_mask=truth.landmarks_468_visible,
        anchor_points_cam0_mm={k: (v, 0.9) for k, v in truth.anchors_cam_mm.items()},
    )
    assert abs(state.yaw_deg - 12.0) < 3.0
    assert abs(abs(state.pitch_deg) - 160.0) < 8.0  # |pitch| near 180 - 20 because R_base flips Y/Z
    assert abs(state.pitch_deg - state.yaw_deg) > 20.0


def test_eye_safety_clearance_and_levels(scenario) -> None:
    spheres = np.array([[30.0, 0.0, 500.0, 24.0], [-30.0, 0.0, 500.0, 24.0]])
    assert compute_eye_safety_clearance_mm(spheres, np.array([0.0, 120.0, 560.0])) > 30.0
    assert compute_eye_safety_clearance_mm(spheres, np.array([30.0, 0.0, 480.0])) < 0.0


def test_c99_serve_stdio_ipc_and_python_parity(host_cli: Path, scenario) -> None:
    ds, profile = scenario
    client, tmp = make_temp_edge_client(ds.calibration, profile, cli_path=host_cli)
    try:
        ping = client.ping()
        assert ping["subject_id"] == "bridge_subj" and ping["w0"] == 2880 and ping["h1"] == 1080
        assert client.set_target("left_eye_outer")["target"] == "left_eye_outer"
        with pytest.raises(ValueError):
            client.set_target("not_an_anchor")
        client.set_target("neck_front")
        tracker = FullHeadTracker(profile)
        for vi, truth in enumerate(ds.view_truths):
            v0, v1, a0, a1 = synthetic_view_2d(ds, vi, noise_px=0.18, seed=3)
            py = track_from_2d(ds.calibration, profile, view0=v0, view1=v1, anchors0=a0, anchors1=a1,
                               target="neck_front", backend="python", tracker=tracker)
            ed = track_from_2d(ds.calibration, profile, view0=v0, view1=v1, anchors0=a0, anchors1=a1,
                               target="neck_front", backend="edge-host", edge_client=client)
            assert ed["backend"] == "edge-host"
            assert _rot_delta_deg(py["R"], ed["R"]) < 0.25
            assert abs(py["pitch_deg"] - ed["pitch_deg"]) < 0.5
            assert abs(py["aim"]["eye_clearance_mm"] - ed["aim"]["eye_clearance_mm"]) < 1.0
            assert py["aim"]["safety"] == ed["aim"]["safety"] == "OK"
            assert _rot_delta_deg(ed["R"], truth.R) < 2.0
            if vi == 3:  # deep profile: FaceMesh dropped, anchors only
                assert ed["triangulated_mp468"] == 0 and ed["triangulated_anchors"] >= 6
        eye = track_from_2d(ds.calibration, profile, view0=v0, view1=v1, anchors0=a0, anchors1=a1,
                            target="left_eye_outer", backend="edge-host", edge_client=client)
        assert eye["aim"]["safety"] == "STOP"
        bad = client._request("FRAME - 1 0 999 1 2 3 4 1")
        assert bad["ok"] is False
        assert client._request("BOGUS")["error"] == "unknown_command"
    finally:
        client.close()
        tmp.cleanup()
    assert client._proc.poll() == 0


def test_stage_edge_bundle_and_mocked_ssh_deploy(host_cli: Path, scenario, tmp_path: Path) -> None:
    ds, profile = scenario
    calib_json = tmp_path / "stereo.json"
    save_calibration(ds.calibration, calib_json)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_head_profile_npz(profile, model_dir / "head_neck_profile.npz")

    manifest = stage_edge_bundle(
        calib_path=calib_json, profile_path=model_dir, output_dir=tmp_path / "bundle",
        edge_cli_path=host_cli, include_basis=True,
    )
    bundle = tmp_path / "bundle"
    assert manifest["subject_id"] == "bridge_subj"
    names = {f["path"] for f in manifest["files"]}
    assert names == {"rv1126b_head_cli", "stereo.dvsc", "head_neck_profile.bin", "ict_head_neck_basis.dvhb", "run_tracker.sh"}
    assert load_calibration_bin(bundle / "stereo.dvsc").baseline_mm == pytest.approx(ds.calibration.baseline_mm)
    assert load_head_profile_bin(bundle / "head_neck_profile.bin")["num_vertices"] == profile.num_vertices
    assert (bundle / "run_tracker.sh").stat().st_mode & 0o111
    assert (bundle / "rv1126b_head_cli").stat().st_mode & 0o111
    assert json.loads((bundle / "deploy_manifest.json").read_text())["files"] == manifest["files"]

    remote = tmp_path / "remote"
    remote.mkdir()
    calls: list[str] = []

    def fake_runner(cmd, input=None, capture_output=True, timeout=None, check=False):  # noqa: A002
        shell = cmd[-1]
        calls.append(shell)
        out = b""
        if shell.startswith("cat > "):
            (remote / Path(shell.split("> ", 1)[1].strip("'")).name).write_bytes(input)
        elif shell.startswith("wc -c <"):
            f = remote / Path(shell.split("<", 1)[1].split(";")[0].strip().strip("'")).name
            import hashlib
            out = f"{f.stat().st_size}\n{hashlib.sha256(f.read_bytes()).hexdigest()}\n".encode()
        elif "--serve-stdio" in shell:
            out = b'{"ok":true,"cmd":"ping","subject_id":"bridge_subj"}\n{"ok":true,"cmd":"quit"}\n'
        elif "--bench" in shell:
            out = b'{"track_frontal_fast_ms": 0.47}\n'
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=b"")

    report = deploy_edge_bundle_ssh(bundle, ssh_host="192.0.2.7", runner=fake_runner)
    assert report["ok"] and report["ping"]["subject_id"] == "bridge_subj"
    assert report["bench"]["track_frontal_fast_ms"] == pytest.approx(0.47)
    assert all(f["size_ok"] and f["sha256_ok"] for f in report["files"])
    assert any(c.startswith("chmod +x") for c in calls)
    assert (remote / "head_neck_profile.bin").read_bytes() == (bundle / "head_neck_profile.bin").read_bytes()

    def corrupting_runner(cmd, **kwargs):
        proc = fake_runner(cmd, **kwargs)
        if cmd[-1].startswith("wc -c <"):
            return subprocess.CompletedProcess(cmd, 0, stdout=b"1\n", stderr=b"")
        return proc

    with pytest.raises(RuntimeError, match="Remote verification failed"):
        deploy_edge_bundle_ssh(bundle, ssh_host="192.0.2.7", runner=corrupting_runner)


def test_render_tracking_overlay_draws_hud(scenario) -> None:
    ds, profile = scenario
    run = run_synthetic_tracking(profile=profile, backend="python", views=[0], render=True)
    f0, f1 = run["frames"][0]
    assert f0.shape == (1616, 2880, 3) and f1.shape == (1080, 1920, 3)
    assert int(np.abs(f0[:80, :600].astype(int) - np.linspace(28, 52, 1616)[:80, None, None]).max()) > 50  # HUD pixels
    res = run["results"][0]
    assert res["truth"]["rot_err_deg"] < 2.0 and res["aim"]["safety"] == "OK"


def test_cli_track_and_deploy_subcommands(host_cli: Path, scenario, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    ds, profile = scenario
    out_edge = tmp_path / "edge_track"
    assert cli_main(["track", "--source", "synthetic-multiview", "--backend", "edge-host", "--frames", "3",
                     "--target", "neck_front", "--output-dir", str(out_edge)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["backend"] == "edge-host" and len(data["views"]) == 3 and set(data["safety"]) == {"OK"}
    assert data["max_rot_err_deg"] < 2.5
    assert (out_edge / "tracking_report.json").is_file()
    img = cv2.imread(str(out_edge / "track_view00_cam0.png"))
    assert img is not None and img.shape[:2] == (1616, 2880)

    assert cli_main(["track", "--source", "synthetic-multiview", "--backend", "python", "--frames", "2",
                     "--target", "left_eye_outer"]) == 0
    data_py = json.loads(capsys.readouterr().out)
    assert data_py["backend"] == "python" and set(data_py["safety"]) == {"STOP"}

    calib_json = tmp_path / "stereo.json"
    save_calibration(ds.calibration, calib_json)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_head_profile_npz(profile, model_dir / "head_neck_profile.npz")
    assert cli_main(["deploy", "--model-dir", str(model_dir), "--calib", str(calib_json),
                     "--edge-cli", str(host_cli)]) == 0
    dep = json.loads(capsys.readouterr().out)
    assert (model_dir / "edge_bundle" / "deploy_manifest.json").is_file()
    assert dep["staged"]["subject_id"] == "bridge_subj" and "deployed" not in dep


def test_studio_track_and_deploy_endpoints(host_cli: Path, tmp_path: Path) -> None:
    demo_src = _ROOT / "artifacts/acceptance/head_neck_demo"
    demo = tmp_path / "demo"
    demo.mkdir()
    for name in ("head_neck_profile.npz", "head_neck_profile.bin"):
        shutil.copyfile(demo_src / name, demo / name)

    session = StudioSession(
        source_factory=lambda: None,  # type: ignore[arg-type,return-value]
        transport_label="ssh:192.0.2.7",
        board_dir=tmp_path / "board",
        calib_path=tmp_path / "missing_stereo.json",
        scans_dir=tmp_path / "scans",
        outputs_dir=tmp_path / "outputs",
        demo_dir=demo,
    )
    server, url = create_studio_server(session, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(route: str, payload: dict) -> dict:
        req = urllib.request.Request(f"{url}{route}", data=json.dumps(payload).encode(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            return json.loads(exc.read().decode())

    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            html = r.read().decode()
        assert "page-track" in html and "/api/track/frame" in html and "/api/deploy" in html

        res = post("/api/track/frame", {"model_id": "demo", "target": "neck_front", "backend": "edge-host", "synthetic_view": 3})
        assert res["source"] == "synthetic" and res["backend"] == "edge-host"
        assert res["triangulated_mp468"] == 0  # deep -80 profile without FaceMesh
        assert res["aim"]["safety"] == "OK" and res["truth"]["rot_err_deg"] < 3.0
        for cam in ("track_cam0", "track_cam1"):
            with urllib.request.urlopen(f"{url}api/image/{cam}", timeout=5) as r:
                assert r.read()[:2] == b"\xff\xd8"

        eye = post("/api/track/frame", {"model_id": "demo", "target": "left_eye_outer", "backend": "python", "synthetic_view": 0})
        assert eye["aim"]["safety"] == "STOP"

        assert "error" in post("/api/track/frame", {"model_id": "demo", "target": "bogus", "synthetic_view": 0})
        assert "error" in post("/api/track/frame", {"model_id": "demo", "target": "neck_front"})  # live without calibration

        dep = post("/api/deploy", {"model_id": "demo", "stage_only": True})
        assert dep["staged"]["subject_id"]
        assert (demo / "edge_bundle" / "deploy_manifest.json").is_file()
        assert {f["path"] for f in dep["staged"]["files"]} >= {"rv1126b_head_cli", "stereo.dvsc", "head_neck_profile.bin"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        session.close()
