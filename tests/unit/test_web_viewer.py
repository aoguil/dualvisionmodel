"""Unit tests for offline HTML5/WebGL 3D web viewer and local viewer server."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import urllib.request

import numpy as np
import pytest

from dualvision.cli import main, modeling_parser, run_model
from dualvision.head_multiview import export_multiview_head_bundle, fit_multiview_head_neck
from dualvision.head_synthetic import generate_synthetic_multiview_dataset
from dualvision.verification import verify_bundle
from dualvision.web_viewer import (
    VIEWER_HTML_NAME,
    create_viewer_server,
    export_web_viewer,
    load_viewer_scene,
    render_viewer_html,
)


def _extract_scene_json(html_text: str) -> dict:
    match = re.search(
        r'<script id="dv-scene-data" type="application/json">(.*?)</script>',
        html_text,
        flags=re.S,
    )
    assert match is not None, "Missing embedded dv-scene-data script tag"
    return json.loads(match.group(1).replace("<\\/", "/").replace("<\\!--", "<!--"))


def test_head_neck_viewer_generation_and_buffers(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=7)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="web_subj01", calibration=ds.calibration)
    out_dir = tmp_path / "head_neck_bundle"
    report_path = export_multiview_head_bundle(
        fit,
        out_dir,
        subject_id="web_subj01",
        source_mode="synthetic",
        calibration=ds.calibration,
        observations=ds.anchor_views_2d,
    )

    viewer_path = report_path.parent / VIEWER_HTML_NAME
    assert viewer_path.is_file()
    html_text = viewer_path.read_text(encoding="utf-8")

    assert not re.search(r'<script[^>]+src=["\']https?://', html_text, flags=re.I)
    assert not re.search(r'<link[^>]+href=["\']https?://', html_text, flags=re.I)

    scene = _extract_scene_json(html_text)
    assert scene["mode"] == "head_neck"
    assert scene["num_vertices"] == 11248
    assert scene["num_faces"] == 22288
    assert scene["index_bits"] == 16
    assert scene["meta"]["subject_id"] == "web_subj01"
    assert len(scene["anchors"]) == 21
    assert len(scene["eye_spheres_mm"]) == 2
    assert "surface_fit_rmse_mm" in scene["metrics"]

    verts_bytes = base64.b64decode(scene["vertices_b64"])
    faces_bytes = base64.b64decode(scene["faces_b64"])
    reg_bytes = base64.b64decode(scene["region_labels_b64"])
    lm_bytes = base64.b64decode(scene["landmarks_468_b64"])

    assert len(verts_bytes) == 11248 * 3 * 4
    assert len(faces_bytes) == 22288 * 3 * 2
    assert len(reg_bytes) == 11248
    assert len(lm_bytes) == 468 * 3 * 4

    verts = np.frombuffer(verts_bytes, dtype="<f4").reshape(11248, 3)
    assert np.isfinite(verts).all()

    report_doc = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_doc["viewer_html"] == VIEWER_HTML_NAME


def test_single_shot_run_model_writes_viewer_and_passes_verify_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "single_face"
    args = modeling_parser().parse_args(
        ["--source", "synthetic", "--subject-id", "face_web", "--output-dir", str(out_dir)]
    )
    model_json = run_model(args)
    assert model_json.is_file()
    viewer_path = out_dir / VIEWER_HTML_NAME
    assert viewer_path.is_file()

    summary = verify_bundle(out_dir)
    assert summary["eye_span_mm"] > 50.0

    scene = _extract_scene_json(viewer_path.read_text(encoding="utf-8"))
    assert scene["mode"] == "face_head"
    assert scene["meta"]["subject_id"] == "face_web"
    assert scene["landmarks_468_b64"] is not None
    assert len(scene["anchors"]) >= 8


def test_direct_ply_and_dvhp_bin_viewer_inputs(tmp_path: Path) -> None:
    ds = generate_synthetic_multiview_dataset(seed=11)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="direct_bin", calibration=ds.calibration)
    bundle_dir = tmp_path / "bundle"
    export_multiview_head_bundle(fit, bundle_dir, subject_id="direct_bin", source_mode="synthetic")

    ply_html = export_web_viewer(bundle_dir / "head_neck_mesh.ply", tmp_path / "ply_viewer.html")
    assert ply_html.is_file()
    ply_scene = load_viewer_scene(bundle_dir / "head_neck_mesh.ply")
    assert ply_scene["mode"] == "mesh"
    assert ply_scene["num_vertices"] == 11248

    isolated_bin_dir = tmp_path / "bin_only"
    isolated_bin_dir.mkdir()
    isolated_bin = isolated_bin_dir / "subject_edge.bin"
    shutil.copy2(bundle_dir / "head_neck_profile.bin", isolated_bin)
    bin_html = export_web_viewer(isolated_bin)
    assert bin_html == isolated_bin_dir / "subject_edge.html"
    assert bin_html.is_file()
    bin_scene = load_viewer_scene(isolated_bin)
    assert bin_scene["mode"] == "head_neck"
    assert bin_scene["meta"]["subject_id"] == "direct_bin"
    assert bin_scene["num_faces"] == 22288


def test_node_js_syntax_and_typed_array_decode(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node binary not available on PATH")

    ds = generate_synthetic_multiview_dataset(seed=19)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="node_chk", calibration=ds.calibration)
    bundle_dir = tmp_path / "node_bundle"
    export_multiview_head_bundle(fit, bundle_dir, subject_id="node_chk", source_mode="synthetic")

    html_text = (bundle_dir / VIEWER_HTML_NAME).read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*application/json)[^>]*>(.*?)</script>", html_text, flags=re.S)
    assert len(scripts) == 1

    js_file = tmp_path / "viewer_app.js"
    js_file.write_text(scripts[0], encoding="utf-8")
    subprocess.run([node, "--check", str(js_file)], check=True)

    probe_js = tmp_path / "decode_check.mjs"
    probe_js.write_text(
        """
import fs from 'node:fs';
const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script id="dv-scene-data" type="application\\/json">([\\s\\S]*?)<\\/script>/);
const scene = JSON.parse(m[1].replace(/<\\\\\\//g, '/'));
const vBytes = Buffer.from(scene.vertices_b64, 'base64');
const fBytes = Buffer.from(scene.faces_b64, 'base64');
const pos = new Float32Array(vBytes.buffer, vBytes.byteOffset, vBytes.byteLength / 4);
const faces = new Uint16Array(fBytes.buffer, fBytes.byteOffset, fBytes.byteLength / 2);
if (pos.length !== scene.num_vertices * 3) throw new Error('vertex length mismatch');
if (faces.length !== scene.num_faces * 3) throw new Error('face length mismatch');
for (let i = 0; i < pos.length; i++) {
  if (!Number.isFinite(pos[i])) throw new Error('non-finite vertex');
}
console.log(JSON.stringify({ok: true, verts: scene.num_vertices, faces: scene.num_faces}));
""".strip(),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [node, str(probe_js), str(bundle_dir / VIEWER_HTML_NAME)],
        check=True,
        capture_output=True,
        text=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed == {"ok": True, "verts": 11248, "faces": 22288}


def test_local_http_viewer_server_and_cli_html_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ds = generate_synthetic_multiview_dataset(seed=23)
    fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="srv_subj", calibration=ds.calibration)
    bundle_dir = tmp_path / "srv_bundle"
    export_multiview_head_bundle(fit, bundle_dir, subject_id="srv_subj", source_mode="synthetic")

    server, url, html_path = create_viewer_server(bundle_dir, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert html_path.is_file()
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "dv-scene-data" in body
        with urllib.request.urlopen(f"{url}api/scene.json", timeout=5) as api_resp:
            assert api_resp.status == 200
            api_doc = json.loads(api_resp.read().decode("utf-8"))
            assert api_doc["num_vertices"] == 11248
            assert api_doc["num_faces"] == 22288
            assert "vertices_b64" not in api_doc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    custom_html = tmp_path / "cli_out.html"
    rc = main(["view", "--input-dir", str(bundle_dir), "--output", str(custom_html), "--html-only"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert Path(captured["viewer_html"]) == custom_html
    assert captured["bytes"] > 100_000
    assert "srv_subj" in render_viewer_html(load_viewer_scene(bundle_dir))
