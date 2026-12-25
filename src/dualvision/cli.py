"""Capture, calibrate, and reconstruct from native stereo frame pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import webbrowser

import cv2
import numpy as np

from .calibration import (
    _board_detector,
    calibrate_stereo_from_pairs,
    compute_virtual_rectification,
    load_calibration,
    save_calibration,
    save_calibration_bin,
)
from .canonical_assets import PNP_IDX
from .capture import (
    DEFAULT_ADB_SERIAL,
    DEFAULT_EXPOSURE_CONFIG_PATH,
    load_exposure_config,
    DEFAULT_SSH_USER,
    FixtureFrameSource,
    RV1126BAdbFrameSource,
    RV1126BSshFrameSource,
    StereoFramePair,
)
from .edge_bridge import (
    EdgeTrackerClient,
    deploy_edge_bundle_ssh,
    load_calibration_any,
    load_profile_any,
    run_synthetic_tracking,
    stage_edge_bundle,
    track_stereo_pair,
)
from .exporter import export_head_model
from .flame_head import load_head_basis
from .head_model import fit_head_model
from .head_multiview import (
    export_multiview_head_bundle,
    extract_multiview_observations,
    fit_multiview_head_neck,
)
from .head_synthetic import generate_synthetic_multiview_dataset
from .landmarks import DualViewLandmarkDetector, LandmarkObservationReplay
from .synthetic import SyntheticFrameSource
from .triangulation import project_cam0_points, triangulate_landmarks
from .web_studio import StudioSession, serve_web_studio
from .web_viewer import VIEWER_HTML_NAME, export_web_viewer, serve_web_viewer


def _add_exposure_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cam0-exposure", type=int, help="SC530AI exposure lines (2..1645)")
    parser.add_argument("--cam0-gain", type=int, help="SC530AI analogue gain (32..9635)")
    parser.add_argument("--cam1-exposure", type=int, help="GC2093 exposure lines (1..1121)")
    parser.add_argument("--cam1-gain", type=int, help="GC2093 analogue gain (64..8192)")
    parser.add_argument(
        "--exposure-config",
        type=Path,
        help="Optional JSON file with cam0/cam1 exposure & gain (auto-loads captures/exposure.json if present)",
    )


def _resolve_exposure_kwargs(
    opts: argparse.Namespace, *, default_path: Path | None = DEFAULT_EXPOSURE_CONFIG_PATH
) -> dict[str, int]:
    cfg_path = getattr(opts, "exposure_config", None)
    if cfg_path is not None:
        if not Path(cfg_path).is_file():
            raise FileNotFoundError(f"Exposure config file does not exist: {cfg_path}")
        merged = load_exposure_config(cfg_path)
    elif default_path is not None and Path(default_path).is_file():
        merged = load_exposure_config(default_path)
    else:
        merged = {}
    out: dict[str, int] = {k: int(v) for k, v in merged.items() if v is not None}
    for k in ("cam0_exposure", "cam0_gain", "cam1_exposure", "cam1_gain"):
        val = getattr(opts, k, None)
        if val is not None:
            out[k] = int(val)
    return out


def loo_pnp_rmse(canonical: np.ndarray, pixels: np.ndarray, mask: np.ndarray, K: np.ndarray, D: np.ndarray) -> float | None:
    indices = PNP_IDX[mask[PNP_IDX]]
    if len(indices) < 8:
        return None
    obj, img = np.ascontiguousarray(canonical[indices], np.float64), np.ascontiguousarray(pixels[indices], np.float64)
    errors = []
    for i in range(len(indices)):
        keep = np.arange(len(indices)) != i
        ok, r, t = cv2.solvePnP(obj[keep], img[keep], K, D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or t[2, 0] <= 0:
            return None
        r, t = cv2.solvePnPRefineLM(obj[keep], img[keep], K, D, r, t)
        projected = cv2.projectPoints(obj[i:i + 1], r, t, K, D)[0].ravel()
        errors.append(float(np.sum((projected - img[i]) ** 2)))
    return float(np.sqrt(np.mean(errors)))


def _calibrate_directory(directory: Path, board_path: Path | None, max_sync: float):
    if board_path is None:
        manifest = directory / "manifest.json"
        config = json.loads(manifest.read_text(encoding="utf-8")).get("board") if manifest.is_file() else None
    else:
        config = json.loads(board_path.read_text(encoding="utf-8"))
    with FixtureFrameSource(directory, loop=False) as source:
        return calibrate_stereo_from_pairs(
            (source.capture_pair(max_sync) for _ in range(len(source))), config, max_sync_delta_ms=max_sync,
        )


def _capture_to_directory(pairs: list[StereoFramePair], output: Path, serial: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    data = {"schema": "dualvision_capture_v1", "adb_serial": serial, "pairs": []}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "dualvision_capture_v1" or data.get("adb_serial") != serial:
            raise ValueError("Capture directory contains a different source or RV1126B board")
    records = data["pairs"]
    next_id = max((record["pair_id"] for record in records), default=-1) + 1
    with TemporaryDirectory(dir=output, prefix=".capture-") as tmp:
        staged = Path(tmp)
        for i, pair in enumerate(pairs, start=next_id):
            record = {"pair_id": i, "source_mode": pair.source_mode, "sync_delta_ms": pair.sync_delta_ms}
            for key, frame in (("cam0", pair.cam0), ("cam1", pair.cam1)):
                name = f"{key}_{i:04d}.png"
                if (output / name).exists():
                    raise FileExistsError(f"Capture path already exists: {output / name}")
                if not cv2.imwrite(str(staged / name), frame.image_bgr):
                    raise RuntimeError(f"Could not write {name}")
                record.update({f"{key}_path": name, f"{key}_timestamp_ms": frame.timestamp_ms,
                               f"{key}_frame_index": frame.frame_index})
            records.append(record)
        (staged / path.name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for file in staged.iterdir():
            if file != staged / path.name:
                file.replace(output / file.name)
        (staged / path.name).replace(path)


_HEAD_SCAN_PROMPTS: tuple[str, ...] = (
    "正面 0°（正视双目摄像头，保持自然平视）",
    "左侧转头 ~55°（露出右脸颊、右耳廓与右侧下颌线）",
    "右侧转头 ~55°（露出左脸颊、左耳廓与左侧下颌线）",
    "大角度侧脸 ~75°（深度侧颜，重点覆盖耳后与下颌角）",
    "微微抬头 ~20°（向上微抬下巴，充分露出正面与侧面颈部）",
)


def _guided_capture_pairs(
    source,
    prompts: list[str],
    *,
    max_sync_ms: float,
    board_cfg: dict | None = None,
    require_board: bool = False,
    min_shared_corners: int = 6,
) -> list[StereoFramePair]:
    """Interactively step an operator through synchronized stereo captures."""
    detect_fn = _board_detector(board_cfg)[1] if board_cfg is not None else None
    captured: list[StereoFramePair] = []
    target_total = len(prompts)
    while len(captured) < target_total:
        idx = len(captured)
        print(f"[{idx + 1}/{target_total}] {prompts[idx]}", flush=True)
        try:
            reply = input("  按 Enter 采集此姿态（输入 q 回车提前结束）: ")
        except EOFError:
            break
        if reply.strip().lower() in ("q", "quit"):
            break
        pair = source.capture_pair(max_sync_ms)
        if detect_fn is not None:
            ids0, _ = detect_fn(cv2.cvtColor(pair.cam0.image_bgr, cv2.COLOR_BGR2GRAY))
            ids1, _ = detect_fn(cv2.cvtColor(pair.cam1.image_bgr, cv2.COLOR_BGR2GRAY))
            shared = int(len(np.intersect1d(ids0, ids1)))
            print(
                f"  sync={pair.sync_delta_ms:.2f} ms | cam0 corners={len(ids0)}, "
                f"cam1 corners={len(ids1)}, shared={shared}",
                flush=True,
            )
            if require_board and shared < min_shared_corners:
                print(
                    f"  共视有效角点不足（{shared} < {min_shared_corners}），请调整标定板角度后按 Enter 重试。",
                    flush=True,
                )
                continue
        else:
            print(f"  已采集 sync={pair.sync_delta_ms:.2f} ms", flush=True)
        captured.append(
            StereoFramePair(
                pair_id=len(captured),
                cam0=pair.cam0,
                cam1=pair.cam1,
                sync_delta_ms=pair.sync_delta_ms,
                source_mode=pair.source_mode,
            )
        )
    if not captured:
        raise ValueError("Guided capture aborted with 0 valid stereo pairs")
    return captured


def run_model(args: argparse.Namespace) -> Path:
    if args.pairs is not None and args.pairs <= 0:
        raise ValueError("--pairs must be positive")
    if not np.isfinite(args.max_sync_ms) or args.max_sync_ms < 0:
        raise ValueError("--max-sync-ms must be finite and nonnegative")
    destination = args.output_dir
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Output path is not a directory: {destination}")

    if args.observations is not None and args.source != "fixture":
        raise ValueError("--observations is only available for fixture replay")

    if args.source == "synthetic":
        if args.calib or args.calibration_dir or args.input_dir:
            raise ValueError("Synthetic mode uses its own generator and calibration")
        source = SyntheticFrameSource(args.synthetic_eye_span_mm, args.seed)
        detector = None
        calibration = source.calibration
        count = args.pairs or 1
    else:
        if args.source == "fixture" and args.input_dir is None:
            raise ValueError("--source fixture requires --input-dir")
        if args.calibration_dir:
            calibration = _calibrate_directory(args.calibration_dir, args.board_config, args.max_sync_ms)
        elif args.calib:
            calibration = load_calibration(args.calib)
        else:
            raise ValueError("Image reconstruction requires --calib or --calibration-dir from the same rig")
        if args.source in ("live-adb", "live-ssh"):
            if args.input_dir or calibration.source_mode == "synthetic":
                raise ValueError("Live capture needs calibration of the real board and no --input-dir")
            if args.source == "live-ssh":
                if not args.ssh_host:
                    raise ValueError("--source live-ssh requires --ssh-host (e.g. 192.168.0.23 or rv1126b)")
                exp_kw = _resolve_exposure_kwargs(args)
                source = RV1126BSshFrameSource(
                    host=args.ssh_host,
                    user=args.ssh_user,
                    port=args.ssh_port,
                    identity_file=args.ssh_key,
                    ssh_bin=args.ssh,
                    **exp_kw,
                )
            else:
                exp_kw = _resolve_exposure_kwargs(args)
                source = RV1126BAdbFrameSource(serial=args.serial, adb_bin=args.adb, **exp_kw)
            count = args.pairs or 3
        else:
            source = FixtureFrameSource(args.input_dir, loop=False)
            count = args.pairs or len(source)
        detector = (
            LandmarkObservationReplay(args.observations) if args.observations else DualViewLandmarkDetector(args.model)
        )

    best = None
    checked = 0
    try:
        with source:
            if isinstance(source, RV1126BAdbFrameSource):
                pairs = iter(source.capture_sequence(count, args.max_sync_ms))
            else:
                if isinstance(source, FixtureFrameSource) and count > len(source):
                    raise ValueError(f"Requested {count} pairs but only {len(source)} are available")
                pairs = (source.capture_pair(args.max_sync_ms) for _ in range(count))
            for pair in pairs:
                checked += 1
                calibration.validate_pair(pair)
                views = detector.detect_pair(pair) if detector is not None else source.observations(pair)
                tri = triangulate_landmarks(*views, calibration)
                n = int(tri.valid_mask.sum())
                if n < 12:
                    continue
                # Prefer coverage, then lower reprojection error, among candidate stereo frames.
                quality = (n, -float(np.median(tri.reproj_err_px[tri.valid_mask])))
                if best is None or quality > best[0]:
                    best = quality, pair, views, tri
    finally:
        if isinstance(detector, DualViewLandmarkDetector):
            detector.close()
    if best is None:
        raise ValueError(f"No pair with at least 12 reliable stereo landmarks among {checked} pairs; need a visible face in both views")

    _, pair, views, tri = best
    rect = None if args.no_dense else compute_virtual_rectification(calibration, (960, 540))
    model = fit_head_model(tri, stereo_pair=pair if rect is not None else None, rectification=rect, calibration=calibration)
    mask = model.triangulated_mask
    observations = [v.points_px[mask] for v in views]
    reproj = project_cam0_points(model.vertices_cam_mm[mask], calibration)
    errors = [float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1)))) for a, b in zip(reproj, observations)]
    metrics = {
        "candidate_stereo_pairs": checked, "selected_pair_id": pair.pair_id, "max_sync_delta_ms": pair.sync_delta_ms,
        "reproj_rmse_cam0_px": errors[0], "reproj_rmse_cam1_px": errors[1],
        "pnp_loo_rmse_px": loo_pnp_rmse(model.canonical_mm, views[0].points_px, mask, calibration.cam0.K, calibration.cam0.dist_coeffs),
        "detector_backend": views[0].detector_backend,
    }
    if isinstance(source, SyntheticFrameSource):
        distance_mm = np.linalg.norm(tri.points_cam0_mm[mask] - source.points_cam0_mm[mask], axis=1)
        metrics["synthetic_triangulation_median_error_mm"] = float(np.median(distance_mm))
        metrics["synthetic_triangulation_p95_error_mm"] = float(np.quantile(distance_mm, 0.95))
        metrics["synthetic_eye_span_error_mm"] = float(abs(
            np.linalg.norm(model.canonical_mm[33] - model.canonical_mm[263])
            - np.linalg.norm(source.canonical_mm[33] - source.canonical_mm[263])
        ))
    return export_head_model(
        model, destination, subject_id=args.subject_id, source_mode=pair.source_mode,
        calibration=calibration, verification=metrics, observations=views, pair=pair,
    )


def modeling_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reconstruct a metric RV1126B stereo head model")
    parser.add_argument("--source", required=True, choices=("synthetic", "fixture", "live-adb", "live-ssh"))
    parser.add_argument("--input-dir", type=Path)
    calib = parser.add_mutually_exclusive_group()
    calib.add_argument("--calib", type=Path)
    calib.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--board-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-id", default="head")
    parser.add_argument("--model", type=Path, help="MediaPipe face_landmarker.task")
    parser.add_argument("--observations", type=Path, help="explicit 468-point pixel observations for fixture replay")
    parser.add_argument("--pairs", type=int, help="candidate pairs to consider before selecting the best one")
    parser.add_argument("--synthetic-eye-span-mm", type=float, default=94.0)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-sync-ms", type=float, default=16.7)
    parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--ssh-host", help="RV1126B Wi-Fi/LAN SSH host or IP (used with --source live-ssh)")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, help="SSH private key (defaults to ~/.ssh/rv1126b_ed25519 if present)")
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--no-dense", action="store_true", help="skip SGBM and retain the landmark-driven mesh")
    parser.add_argument("--open-viewer", action="store_true", help="Open interactive 3D web viewer in browser after modeling")
    _add_exposure_args(parser)
    parser.epilog = "Use the capture or calibrate subcommand with --help to prepare a real rig."
    return parser


def head_model_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-view full head+ears+neck 3D modeling (Route 1 RV1126B)")
    parser.add_argument(
        "--source",
        required=True,
        choices=("synthetic-multiview", "fixture", "live-adb", "live-ssh"),
    )
    parser.add_argument("--basis", type=Path, help="Optional ICT .npz or official FLAME .pkl path")
    parser.add_argument("--input-dir", type=Path)
    calib = parser.add_mutually_exclusive_group()
    calib.add_argument("--calib", type=Path)
    calib.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--board-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subject-id", default="head_subject")
    parser.add_argument("--pairs", type=int, help="Number of stereo pairs for multi-view scan")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-sync-ms", type=float, default=16.7)
    parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--guided", action="store_true", help="Interactively prompt for multi-view poses")
    parser.add_argument("--save-scan-dir", type=Path, help="Optional directory to archive captured multi-view raw pairs")
    parser.add_argument("--open-viewer", action="store_true", help="Open interactive 3D web viewer in browser after modeling")
    _add_exposure_args(parser)
    return parser


def run_head_model_cmd(args: argparse.Namespace) -> Path:
    if args.pairs is not None and args.pairs <= 0:
        raise ValueError("--pairs must be positive")
    if not np.isfinite(args.max_sync_ms) or args.max_sync_ms < 0:
        raise ValueError("--max-sync-ms must be finite and nonnegative")
    destination = args.output_dir
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Output path is not a directory: {destination}")

    basis = load_head_basis(args.basis)
    if args.source == "synthetic-multiview":
        ds = generate_synthetic_multiview_dataset(basis=basis, seed=args.seed)
        fit = fit_multiview_head_neck(ds.observations, basis, subject_id=args.subject_id, calibration=ds.calibration)
        return export_multiview_head_bundle(
            fit,
            destination,
            subject_id=args.subject_id,
            source_mode="synthetic",
            calibration=ds.calibration,
            observations=ds.anchor_views_2d,
        )

    if args.source == "fixture" and args.input_dir is None:
        raise ValueError("--source fixture requires --input-dir")
    if args.calibration_dir:
        calibration = _calibrate_directory(args.calibration_dir, args.board_config, args.max_sync_ms)
    elif args.calib:
        calibration = load_calibration(args.calib)
    else:
        raise ValueError("Real/fixture multi-view head modeling requires --calib or --calibration-dir")

    if args.source == "live-ssh":
        if not args.ssh_host:
            raise ValueError("--source live-ssh requires --ssh-host")
        exp_kw = _resolve_exposure_kwargs(args)
        source: RV1126BAdbFrameSource | FixtureFrameSource = RV1126BSshFrameSource(
            host=args.ssh_host,
            user=args.ssh_user,
            port=args.ssh_port,
            identity_file=args.ssh_key,
            ssh_bin=args.ssh,
            **exp_kw,
        )
        count = args.pairs or 5
    elif args.source == "live-adb":
        exp_kw = _resolve_exposure_kwargs(args)
        source = RV1126BAdbFrameSource(serial=args.serial, adb_bin=args.adb, **exp_kw)
        count = args.pairs or 5
    else:
        source = FixtureFrameSource(args.input_dir, loop=False)
        count = args.pairs or len(source)

    with source:
        if args.guided:
            if args.source not in ("live-ssh", "live-adb"):
                raise ValueError("--guided head-model requires --source live-ssh or --source live-adb")
            prompts = [
                _HEAD_SCAN_PROMPTS[i % len(_HEAD_SCAN_PROMPTS)] for i in range(count)
            ]
            pairs = _guided_capture_pairs(source, prompts, max_sync_ms=args.max_sync_ms)
        else:
            pairs = (
                source.capture_sequence(count, args.max_sync_ms)
                if isinstance(source, RV1126BAdbFrameSource)
                else [source.capture_pair(args.max_sync_ms) for _ in range(count)]
            )
    if args.save_scan_dir is not None:
        _capture_to_directory(pairs, args.save_scan_dir, getattr(source, "serial", pairs[0].source_mode))
    observations = extract_multiview_observations(pairs, calibration)
    fit = fit_multiview_head_neck(observations, basis, subject_id=args.subject_id, calibration=calibration)
    anchor_views = observations[fit.anchor_view_index].views_2d
    return export_multiview_head_bundle(
        fit,
        destination,
        subject_id=args.subject_id,
        source_mode=pairs[0].source_mode,
        calibration=calibration,
        observations=anchor_views,
        pairs=pairs,
    )


def _add_transport_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--ssh", default="ssh")
    parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--remote-dir", default="/userdata/dualvision")


def _track_command(args: list[str]) -> dict:
    parser = argparse.ArgumentParser(description="6DoF head+neck tracking with eye-safety aiming (Python or C99 edge backend)")
    parser.add_argument("--source", choices=("synthetic-multiview", "fixture", "live-ssh", "live-adb"), default="synthetic-multiview")
    parser.add_argument("--profile", type=Path, help="Model dir, head_neck_profile.npz (or .bin with sibling .npz)")
    parser.add_argument("--calib", type=Path, help="Stereo calibration .json or .dvsc")
    parser.add_argument("--input-dir", type=Path, help="Fixture directory for --source fixture")
    parser.add_argument("--backend", choices=("auto", "python", "edge-host", "edge-ssh"), default="auto")
    parser.add_argument("--target", default="neck_front")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--max-sync-ms", type=float, default=16.7)
    parser.add_argument("--output-dir", type=Path)
    _add_transport_args(parser)
    opts = parser.parse_args(args)

    profile = load_profile_any(opts.profile) if opts.profile is not None else None
    out_dir = opts.output_dir
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    edge_client = None
    summary: dict = {"source": opts.source, "backend_requested": opts.backend, "target": opts.target}
    try:
        if opts.source == "synthetic-multiview":
            if opts.backend == "edge-ssh":
                raise ValueError("edge-ssh is only supported for fixture/live sources")
            views = list(range(opts.frames)) if opts.frames else None
            run = run_synthetic_tracking(
                profile=profile, backend=opts.backend, target=opts.target, views=views,
                seed=opts.seed, render=out_dir is not None,
            )
            results = run["results"]
            if out_dir is not None:
                for vi, (f0, f1) in run["frames"].items():
                    cv2.imwrite(str(out_dir / f"track_view{vi:02d}_cam0.png"), f0)
                    cv2.imwrite(str(out_dir / f"track_view{vi:02d}_cam1.png"), f1)
            summary["views"] = results
            summary["max_rot_err_deg"] = max(r["truth"]["rot_err_deg"] for r in results)
            summary["max_target_err_mm"] = max(r["truth"]["target_err_mm"] for r in results)
        else:
            if opts.profile is None or opts.calib is None:
                raise ValueError("--profile and --calib are required for fixture/live sources")
            calib = load_calibration_any(opts.calib)
            if opts.backend == "edge-ssh":
                if not opts.ssh_host:
                    raise ValueError("--backend edge-ssh needs --ssh-host")
                edge_client = EdgeTrackerClient(
                    ssh_host=opts.ssh_host, ssh_user=opts.ssh_user, ssh_port=opts.ssh_port,
                    ssh_key=opts.ssh_key, ssh_bin=opts.ssh, remote_dir=opts.remote_dir,
                )
            frames = opts.frames or 1
            if opts.source == "fixture":
                if opts.input_dir is None:
                    raise ValueError("--input-dir is required for --source fixture")
                with FixtureFrameSource(opts.input_dir, loop=False) as src:
                    pairs = [src.capture_pair(opts.max_sync_ms) for _ in range(min(frames, len(src)))]
            elif opts.source == "live-ssh":
                if not opts.ssh_host:
                    raise ValueError("--source live-ssh needs --ssh-host")
                with RV1126BSshFrameSource(host=opts.ssh_host, user=opts.ssh_user, port=opts.ssh_port,
                                           identity_file=opts.ssh_key, ssh_bin=opts.ssh) as src:
                    pairs = src.capture_sequence(frames, opts.max_sync_ms)
            else:
                with RV1126BAdbFrameSource(serial=opts.serial, adb_bin=opts.adb) as src:
                    pairs = src.capture_sequence(frames, opts.max_sync_ms)
            from .head_tracker import render_tracking_overlay

            results = []
            with DualViewLandmarkDetector() as lm_det:
                for i, pair in enumerate(pairs):
                    res = track_stereo_pair(pair, calib, profile, target=opts.target, backend=opts.backend,
                                            landmark_detector=lm_det, edge_client=edge_client)
                    res["view_index"] = i
                    results.append(res)
                    if out_dir is not None:
                        for cam_index, frame in enumerate((pair.cam0, pair.cam1)):
                            vis = render_tracking_overlay(
                                frame.image_bgr, eye_keepout_cam_mm=np.asarray(res["eye_keepout_cam_mm"]),
                                anchors_cam_mm={k: np.asarray(v) for k, v in res["anchors_cam_mm"].items()},
                                aim=res["aim"], calib=calib, cam_index=cam_index, yaw_deg=res["yaw_deg"],
                                pitch_deg=res["pitch_deg"], roll_deg=res["roll_deg"], regime=res["regime"],
                                latency_ms=res["latency_ms"],
                            )
                            cv2.imwrite(str(out_dir / f"track_view{i:02d}_cam{cam_index}.png"), vis)
            summary["views"] = results
    finally:
        if edge_client is not None:
            edge_client.close()
    summary["backend"] = summary["views"][0]["backend"] if summary["views"] else None
    summary["safety"] = [v["aim"]["safety"] for v in summary["views"]]
    if out_dir is not None:
        (out_dir / "tracking_report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        summary["report"] = str(out_dir / "tracking_report.json")
    return summary


def _deploy_command(args: list[str]) -> dict:
    parser = argparse.ArgumentParser(description="Stage (and optionally SSH-deploy) an RV1126B edge tracking bundle")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--edge-cli", type=Path)
    parser.add_argument("--include-basis", action="store_true")
    parser.add_argument("--no-bench", action="store_true")
    _add_transport_args(parser)
    opts = parser.parse_args(args)
    profile = opts.profile or opts.model_dir
    if profile is None:
        raise ValueError("--model-dir or --profile is required")
    out_dir = opts.output_dir or ((opts.model_dir / "edge_bundle") if opts.model_dir else Path("outputs/edge_bundle"))
    manifest = stage_edge_bundle(
        calib_path=opts.calib, profile_path=profile, output_dir=out_dir,
        edge_cli_path=opts.edge_cli, include_basis=opts.include_basis,
    )
    report: dict = {"staged": manifest}
    if opts.ssh_host:
        report["deployed"] = deploy_edge_bundle_ssh(
            out_dir, ssh_host=opts.ssh_host, ssh_user=opts.ssh_user, ssh_port=opts.ssh_port,
            ssh_key=opts.ssh_key, ssh_bin=opts.ssh, remote_dir=opts.remote_dir, verify_bench=not opts.no_bench,
        )
    return report


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "head-model":
            parsed = head_model_parser().parse_args(args[1:])
            report_path = run_head_model_cmd(parsed)
            viewer_path = report_path.parent / VIEWER_HTML_NAME
            data = json.loads(report_path.read_text(encoding="utf-8"))
            print(json.dumps({"head_neck_report": str(report_path), "viewer_html": str(viewer_path),
                              "profile_npz_bytes": data["profile_npz_bytes"],
                              "fit_metrics": data["fit_metrics"]}, indent=2))
            if parsed.open_viewer:
                webbrowser.open(viewer_path.resolve().as_uri())
        elif args and args[0] == "head-profile-trial":
            from .head_profile_trial import run_head_profile_trial

            parser = argparse.ArgumentParser(description="Compare three head templates on independent V2 stereo frames")
            parser.add_argument("--enrollment-log", type=Path, required=True)
            parser.add_argument("--holdout-log", type=Path, required=True)
            parser.add_argument("--calibration", type=Path, required=True, help="DVSC used by both recordings")
            parser.add_argument("--old-template", type=Path, required=True)
            parser.add_argument("--output-dir", type=Path, required=True, help="New local result directory")
            parser.add_argument("--stationary-pairs", type=int, nargs=2, metavar=("FIRST", "LAST"),
                                help="Inclusive holdout pair sequence range where the subject was still")
            parsed = parser.parse_args(args[1:])
            report = run_head_profile_trial(
                enrollment_log=parsed.enrollment_log, holdout_log=parsed.holdout_log,
                calibration_path=parsed.calibration, old_template=parsed.old_template,
                output_dir=parsed.output_dir, stationary_pairs=parsed.stationary_pairs,
            )
            print(json.dumps(report, indent=2, allow_nan=False))
        elif args and args[0] == "capture":
            parser = argparse.ArgumentParser(description="Append native upright RV1126B stereo pairs to a fixture directory")
            parser.add_argument("--output-dir", type=Path, required=True)
            parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
            parser.add_argument("--adb", default="adb")
            parser.add_argument("--ssh-host", help="Capture over Wi-Fi/LAN SSH instead of USB ADB (e.g. 192.168.0.23)")
            parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
            parser.add_argument("--ssh-port", type=int, default=22)
            parser.add_argument("--ssh-key", type=Path)
            parser.add_argument("--ssh", default="ssh")
            parser.add_argument("--pairs", type=int, default=1)
            parser.add_argument("--max-sync-ms", type=float, default=16.7)
            parser.add_argument("--guided", action="store_true", help="Interactive per-pose ChArUco capture with corner verification")
            parser.add_argument("--board-config", type=Path, help="ChArUco/chessboard JSON config for corner verification")
            parser.add_argument("--min-shared-corners", type=int, default=6)
            _add_exposure_args(parser)
            options = parser.parse_args(args[1:])
            exp_kw = _resolve_exposure_kwargs(options)
            if options.ssh_host:
                source: RV1126BAdbFrameSource = RV1126BSshFrameSource(
                    host=options.ssh_host,
                    user=options.ssh_user,
                    port=options.ssh_port,
                    identity_file=options.ssh_key,
                    ssh_bin=options.ssh,
                    **exp_kw,
                )
            else:
                source = RV1126BAdbFrameSource(serial=options.serial, adb_bin=options.adb, **exp_kw)
            if options.guided:
                board_cfg = (
                    json.loads(options.board_config.read_text(encoding="utf-8"))
                    if options.board_config is not None
                    else None
                )
                prompts = [f"摆放标定板第 {i + 1} 个姿态（覆盖近/远与画面四角）" for i in range(options.pairs)]
                with source:
                    pairs = _guided_capture_pairs(
                        source,
                        prompts,
                        max_sync_ms=options.max_sync_ms,
                        board_cfg=board_cfg,
                        require_board=options.board_config is not None,
                        min_shared_corners=options.min_shared_corners,
                    )
            else:
                pairs = source.capture_sequence(options.pairs, options.max_sync_ms)
            _capture_to_directory(pairs, options.output_dir, source.serial)
            print(json.dumps({"captured_pairs": len(pairs), "output_dir": str(options.output_dir),
                              "transport": source.TRANSPORT_NAME, "source_id": source.serial,
                              "max_sync_delta_ms": max(p.sync_delta_ms for p in pairs)}))
        elif args and args[0] == "calibrate":
            parser = argparse.ArgumentParser(description="Fit metric asymmetric stereo calibration from captured target pairs")
            parser.add_argument("--input-dir", type=Path, required=True)
            parser.add_argument("--board-config", type=Path)
            parser.add_argument("--output", type=Path, required=True)
            parser.add_argument("--bin-output", type=Path, help="Optional DVSC v1 binary calibration output for C99 runtime")
            parser.add_argument("--max-sync-ms", type=float, default=16.7)
            options = parser.parse_args(args[1:])
            calib = _calibrate_directory(options.input_dir, options.board_config, options.max_sync_ms)
            options.output.parent.mkdir(parents=True, exist_ok=True)
            save_calibration(calib, options.output)
            res_payload = {
                "calibration": str(options.output),
                "board_pairs_used": calib.pairs_used,
                "baseline_mm": calib.baseline_mm,
                "stereo_rms_px": calib.stereo_rms_px,
                "epipolar_median_px": calib.epipolar_median_px,
            }
            if options.bin_output is not None:
                save_calibration_bin(calib, options.bin_output)
                res_payload["calibration_bin"] = str(options.bin_output)
            print(json.dumps(res_payload))
        elif args and args[0] == "track":
            print(json.dumps(_track_command(args[1:]), indent=2, allow_nan=False))
        elif args and args[0] == "deploy":
            print(json.dumps(_deploy_command(args[1:]), indent=2, allow_nan=False))
        elif args and args[0] == "view":
            parser = argparse.ArgumentParser(
                description="Generate and/or serve an offline interactive 3D web viewer for a scanned head/neck model"
            )
            parser.add_argument("--input-dir", type=Path, required=True, help="Scan output directory or .ply/.npz/.bin file")
            parser.add_argument("--output", type=Path, help="Optional HTML output path (defaults to head_viewer.html in input dir)")
            parser.add_argument("--host", default="127.0.0.1")
            parser.add_argument("--port", type=int, default=8765)
            parser.add_argument("--no-open", action="store_true", help="Serve without launching the default browser")
            parser.add_argument("--html-only", action="store_true", help="Export offline HTML viewer and exit")
            options = parser.parse_args(args[1:])
            if options.html_only:
                html_path = export_web_viewer(options.input_dir, options.output)
                print(json.dumps({"viewer_html": str(html_path), "bytes": int(html_path.stat().st_size)}, indent=2))
            else:
                serve_web_viewer(
                    options.input_dir,
                    host=options.host,
                    port=options.port,
                    open_browser=not options.no_open,
                    html_path=options.output,
                )
        elif args and args[0] == "studio":
            parser = argparse.ArgumentParser(
                description="Launch offline DualVision Live RV1126B Dual-Camera Web Studio"
            )
            parser.add_argument("--ssh-host", default="192.168.0.23")
            parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
            parser.add_argument("--ssh-port", type=int, default=22)
            parser.add_argument("--ssh-key", type=Path)
            parser.add_argument("--ssh", default="ssh")
            parser.add_argument("--use-adb", action="store_true", help="Use USB ADB instead of Wi-Fi SSH")
            parser.add_argument("--serial", default=DEFAULT_ADB_SERIAL)
            parser.add_argument("--adb", default="adb")
            parser.add_argument(
                "--board-config",
                type=Path,
                default=Path("artifacts/acceptance/calibration_target/board.json"),
            )
            parser.add_argument("--calib", type=Path, default=Path("captures/stereo.json"))
            parser.add_argument("--board-dir", type=Path, default=Path("captures/board"))
            parser.add_argument("--scans-dir", type=Path, default=Path("captures/scans"))
            parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
            parser.add_argument("--max-sync-ms", type=float, default=16.7)
            parser.add_argument("--host", default="127.0.0.1")
            parser.add_argument("--port", type=int, default=8765)
            parser.add_argument("--daemon-url", help="Optional single-owner dualvisiond HTTP base URL for Head Profile Trial")
            parser.add_argument("--webrtc-cam0-url", default="", help="Optional WHEP URL for CAM0 WebRTC preview")
            parser.add_argument("--webrtc-cam1-url", default="", help="Optional WHEP URL for CAM1 WebRTC preview")
            parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser window")
            _add_exposure_args(parser)
            options = parser.parse_args(args[1:])
            exp_kw = _resolve_exposure_kwargs(options)
            if options.use_adb:
                source_factory = lambda: RV1126BAdbFrameSource(serial=options.serial, adb_bin=options.adb, **exp_kw)  # noqa: E731
                transport_label = f"adb:{options.serial}"
            else:
                source_factory = lambda: RV1126BSshFrameSource(  # noqa: E731
                    host=options.ssh_host,
                    user=options.ssh_user,
                    port=options.ssh_port,
                    identity_file=options.ssh_key,
                    ssh_bin=options.ssh,
                    **exp_kw,
                )
                transport_label = f"ssh:{options.ssh_host}"
            session = StudioSession(
                source_factory=source_factory,
                transport_label=transport_label,
                board_dir=options.board_dir,
                calib_path=options.calib,
                scans_dir=options.scans_dir,
                outputs_dir=options.outputs_dir,
                board_config_path=options.board_config,
                max_sync_ms=options.max_sync_ms,
                daemon_url=options.daemon_url,
                webrtc_cam0_url=options.webrtc_cam0_url,
                webrtc_cam1_url=options.webrtc_cam1_url,
            )
            serve_web_studio(
                session,
                host=options.host,
                port=options.port,
                open_browser=not options.no_open,
            )
        else:
            parsed = modeling_parser().parse_args(args)
            path = run_model(parsed)
            viewer_path = path.parent / VIEWER_HTML_NAME
            data = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps({"head_model": str(path), "viewer_html": str(viewer_path),
                              "source_mode": data["source_mode"],
                              "verification": data["verification"]}, indent=2))
            if parsed.open_viewer:
                webbrowser.open(viewer_path.resolve().as_uri())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, cv2.error) as exc:
        print(f"dualvision: {exc}", file=sys.stderr)
        return 1
    return 0
