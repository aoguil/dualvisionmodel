#!/usr/bin/env python3
"""Compile, verify C99-vs-Python parity, and benchmark full on-device RV1126B pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from dualvision.calibration import save_calibration_bin  # noqa: E402
from dualvision.capture import DEFAULT_SSH_KEY, DEFAULT_SSH_USER  # noqa: E402
from dualvision.flame_head import (  # noqa: E402
    EDGE_ANCHOR_NAMES,
    load_head_profile_npz,
    save_head_basis_bin,
    save_head_profile_bin,
)
from dualvision.head_multiview import fit_multiview_head_neck  # noqa: E402
from dualvision.head_synthetic import generate_synthetic_multiview_dataset  # noqa: E402
from dualvision.head_tracker import FullHeadTracker  # noqa: E402
from dualvision.triangulation import project_cam0_points  # noqa: E402

_REMOTE_DIR = "/tmp/dv_edge_test"
_DEFAULT_PROFILE_BIN = _ROOT / "artifacts/acceptance/head_neck_demo/head_neck_profile.bin"
_DEFAULT_PROFILE_NPZ = _ROOT / "artifacts/acceptance/head_neck_demo/head_neck_profile.npz"
_DEFAULT_BASIS_DVHB = _ROOT / "artifacts/edge_models/ict_head_neck_basis.dvhb"
_DEFAULT_OUTPUT = _ROOT / "artifacts/acceptance/rv1126b_edge/edge_bench_report.json"


def write_dvob_observations(observations: list, truths: list, dest: Path) -> Path:
    """Serialize MultiViewObservation list into the little-endian DVOB v1 binary packet."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[bytes] = [struct.pack("<4s3I", b"DVOB", 1, len(observations), 0)]
    for obs, truth in zip(observations, truths):
        has_mp = 1 if (obs.face_tri is not None and bool(obs.face_tri.valid_mask.any())) else 0
        skull = np.asarray(truth.skull_surface_cam0_mm, dtype="<f4").reshape(-1, 3)
        neck = np.asarray(truth.neck_surface_cam0_mm, dtype="<f4").reshape(-1, 3)
        chunks.append(struct.pack("<i3I", int(obs.pair_id), has_mp, len(skull), len(neck)))

        if has_mp:
            mp_valid = np.asarray(obs.face_tri.valid_mask, dtype="|u1").reshape(468)
            mp_xyz = np.asarray(obs.face_tri.points_cam0_mm, dtype="<f4").reshape(468, 3)
        else:
            mp_valid = np.zeros(468, dtype="|u1")
            mp_xyz = np.zeros((468, 3), dtype="<f4")
        chunks.append(mp_valid.tobytes(order="C"))
        chunks.append(mp_xyz.tobytes(order="C"))

        anc_conf = np.zeros(len(EDGE_ANCHOR_NAMES), dtype="<f4")
        anc_xyz = np.zeros((len(EDGE_ANCHOR_NAMES), 3), dtype="<f4")
        for idx, name in enumerate(EDGE_ANCHOR_NAMES):
            if name in obs.anchor_points_cam0_mm:
                xyz, conf = obs.anchor_points_cam0_mm[name]
                anc_conf[idx] = float(conf)
                anc_xyz[idx] = np.asarray(xyz, dtype="<f4").reshape(3)
        chunks.append(anc_conf.tobytes(order="C"))
        chunks.append(anc_xyz.tobytes(order="C"))
        if len(skull) > 0:
            chunks.append(skull.tobytes(order="C"))
        if len(neck) > 0:
            chunks.append(neck.tobytes(order="C"))

    tmp = dest.with_suffix(".tmp.dvob")
    tmp.write_bytes(b"".join(chunks))
    tmp.replace(dest)
    return dest


def write_dv2d_observations(observations: list, calibration, dest: Path, *, seed: int = 101) -> Path:
    """Serialize distorted 2D stereo pixel observations into little-endian DV2D v1 packet."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    chunks: list[bytes] = [struct.pack("<4s3I", b"DV2D", 1, len(observations), 0)]
    w0, h0 = calibration.cam0.resolution
    w1, h1 = calibration.cam1.resolution

    for obs in observations:
        has_mp = 1 if (obs.face_tri is not None and bool(obs.face_tri.valid_mask.any())) else 0
        chunks.append(struct.pack("<iI", int(obs.pair_id), has_mp))

        if has_mp:
            mp_valid = np.asarray(obs.face_tri.valid_mask, dtype="|u1").reshape(468)
            if obs.views_2d is not None:
                mp_uv0 = np.asarray(obs.views_2d[0].points_px, dtype="<f4").reshape(468, 2)
                mp_uv1 = np.asarray(obs.views_2d[1].points_px, dtype="<f4").reshape(468, 2)
            else:
                p0, p1 = project_cam0_points(obs.face_tri.points_cam0_mm, calibration)
                mp_uv0 = p0.astype("<f4").reshape(468, 2)
                mp_uv1 = p1.astype("<f4").reshape(468, 2)
        else:
            mp_valid = np.zeros(468, dtype="|u1")
            mp_uv0 = np.zeros((468, 2), dtype="<f4")
            mp_uv1 = np.zeros((468, 2), dtype="<f4")

        chunks.append(mp_valid.tobytes(order="C"))
        chunks.append(mp_uv0.tobytes(order="C"))
        chunks.append(mp_uv1.tobytes(order="C"))

        anc_conf = np.zeros(len(EDGE_ANCHOR_NAMES), dtype="<f4")
        anc_uv0 = np.zeros((len(EDGE_ANCHOR_NAMES), 2), dtype="<f4")
        anc_uv1 = np.zeros((len(EDGE_ANCHOR_NAMES), 2), dtype="<f4")
        for idx, name in enumerate(EDGE_ANCHOR_NAMES):
            if name not in obs.anchor_points_cam0_mm:
                continue
            xyz, conf = obs.anchor_points_cam0_mm[name]
            p0, p1 = project_cam0_points(np.asarray(xyz, dtype=np.float64).reshape(1, 3), calibration)
            u0 = p0[0] + rng.normal(0.0, 0.15, 2)
            u1 = p1[0] + rng.normal(0.0, 0.15, 2)
            if (0.0 <= u0[0] < w0 and 0.0 <= u0[1] < h0) and (0.0 <= u1[0] < w1 and 0.0 <= u1[1] < h1):
                anc_conf[idx] = float(conf)
                anc_uv0[idx] = u0.astype("<f4")
                anc_uv1[idx] = u1.astype("<f4")
        chunks.append(anc_conf.tobytes(order="C"))
        chunks.append(anc_uv0.tobytes(order="C"))
        chunks.append(anc_uv1.tobytes(order="C"))

    tmp = dest.with_suffix(".tmp.dv2d")
    tmp.write_bytes(b"".join(chunks))
    tmp.replace(dest)
    return dest


def _rot_err_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    cos_val = (float(np.trace(R_a @ R_b.T)) - 1.0) * 0.5
    return float(np.rad2deg(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def compare_python_vs_c(verify_json: dict, ds, py_tracker: FullHeadTracker, *, enforce_limits: bool = True) -> list[dict]:
    """Compare C99 tracking outputs view-by-view against both Python FullHeadTracker and truth."""
    c_views = {int(v["pair_id"]): v for v in verify_json["views"]}
    summary: list[dict] = []
    for obs, truth in zip(ds.observations, ds.view_truths):
        st_py = py_tracker.track_stereo(
            landmarks_468_cam0_mm=obs.face_tri.points_cam0_mm if obs.face_tri else None,
            landmarks_468_mask=obs.face_tri.valid_mask if obs.face_tri else None,
            anchor_points_cam0_mm=obs.anchor_points_cam0_mm,
            skull_surface_cam0_mm=truth.skull_surface_cam0_mm,
            neck_surface_cam0_mm=truth.neck_surface_cam0_mm,
        )
        c_v = c_views[int(truth.pair_id)]
        R_c = np.asarray(c_v["R"], dtype=np.float64)
        eye_c = np.asarray(c_v["eye_keepout_cam_mm"], dtype=np.float64)
        neck_c = np.asarray(c_v["anchors_cam_mm"]["neck_front"], dtype=np.float64)

        truth_rot_err = _rot_err_deg(R_c, truth.R)
        truth_eye_err = float(np.max(np.linalg.norm(eye_c[:, :3] - truth.eye_keepout_cam_mm[:, :3], axis=1)))
        truth_neck_err = float(np.linalg.norm(neck_c - truth.anchors_cam_mm["neck_front"]))

        py_rot_delta = _rot_err_deg(R_c, st_py.R)
        py_eye_delta = float(np.max(np.linalg.norm(eye_c[:, :3] - st_py.eye_keepout_spheres_cam_mm[:, :3], axis=1)))
        py_neck_delta = float(np.linalg.norm(neck_c - st_py.region_targets_cam_mm["neck_front"]))

        if enforce_limits:
            if truth_rot_err >= 2.5 or truth_eye_err >= 3.0 or truth_neck_err >= 5.5:
                raise ValueError(
                    f"C99 vs truth out of range on view {truth.pair_id}: "
                    f"rot={truth_rot_err:.3f}deg eye={truth_eye_err:.3f}mm neck={truth_neck_err:.3f}mm"
                )
            if py_rot_delta >= 0.25 or py_eye_delta >= 0.5 or py_neck_delta >= 0.5:
                raise ValueError(
                    f"C99 vs Python parity exceeded on view {truth.pair_id}: "
                    f"rot={py_rot_delta:.3f}deg eye={py_eye_delta:.3f}mm neck={py_neck_delta:.3f}mm"
                )

        summary.append(
            {
                "pair_id": int(truth.pair_id),
                "true_yaw_deg": float(truth.yaw_deg),
                "regime_c": c_v["regime"],
                "c_latency_ms": float(c_v["latency_ms"]),
                "py_latency_ms": round(float(st_py.tracking_latency_ms), 4),
                "truth_rot_err_deg": round(truth_rot_err, 4),
                "truth_eye_keepout_err_mm": round(truth_eye_err, 4),
                "truth_neck_target_err_mm": round(truth_neck_err, 4),
                "py_vs_c_rot_deg": round(py_rot_delta, 4),
                "py_vs_c_eye_mm": round(py_eye_delta, 4),
                "py_vs_c_neck_mm": round(py_neck_delta, 4),
                "neck_front_eye_clearance_mm": float(c_v["neck_front_eye_clearance_mm"]),
                "ear_right_eye_clearance_mm": float(c_v["ear_right_eye_clearance_mm"]),
            }
        )
    return summary


def verify_views_vs_truth(views_json: dict, ds, label: str, *, require_safety: bool = False) -> list[dict]:
    """Validate C99 tracking accuracy (from --verify on locally enrolled profile or --track2d) against truth."""
    c_views = {int(v["pair_id"]): v for v in views_json["views"]}
    rows: list[dict] = []
    for truth in ds.view_truths:
        c_v = c_views[int(truth.pair_id)]
        R_c = np.asarray(c_v["R"], dtype=np.float64)
        eye_c = np.asarray(c_v["eye_keepout_cam_mm"], dtype=np.float64)
        neck_c = np.asarray(c_v["anchors_cam_mm"]["neck_front"], dtype=np.float64)
        rot_err = _rot_err_deg(R_c, truth.R)
        eye_err = float(np.max(np.linalg.norm(eye_c[:, :3] - truth.eye_keepout_cam_mm[:, :3], axis=1)))
        neck_err = float(np.linalg.norm(neck_c - truth.anchors_cam_mm["neck_front"]))
        if rot_err >= 2.5 or eye_err >= 3.0 or neck_err >= 5.5:
            raise ValueError(
                f"{label} truth error out of limits on view {truth.pair_id}: "
                f"rot={rot_err:.3f}deg eye={eye_err:.3f}mm neck={neck_err:.3f}mm"
            )
        if require_safety:
            sf = c_v["safety"]
            if sf["neck_front"]["level"] != "OK":
                raise ValueError(f"{label} expected neck_front=OK on view {truth.pair_id}, got {sf['neck_front']}")
            if sf["left_eye_outer"]["level"] != "STOP":
                raise ValueError(f"{label} expected left_eye_outer=STOP on view {truth.pair_id}, got {sf['left_eye_outer']}")
        row = {
            "pair_id": int(truth.pair_id),
            "true_yaw_deg": float(truth.yaw_deg),
            "regime": c_v["regime"],
            "rot_err_deg": round(rot_err, 4),
            "eye_keepout_err_mm": round(eye_err, 4),
            "neck_target_err_mm": round(neck_err, 4),
        }
        for key in ("latency_ms", "triangulate_ms", "track_ms", "total_ms", "reproj_rmse_px",
                    "triangulated_mp468", "triangulated_anchors", "safety"):
            if key in c_v:
                row[key] = c_v[key]
        rows.append(row)
    return rows


def _ssh_args(host: str, user: str, port: int, key: Path | None) -> list[str]:
    args = ["ssh", "-p", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8"]
    if key is not None:
        args.extend(["-i", str(key)])
    args.append(f"{user}@{host}")
    return args


def _scp_to(files: list[Path], host: str, user: str, port: int, key: Path | None, remote_dir: str) -> None:
    cmd = ["scp", "-P", str(port), "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=8"]
    if key is not None:
        cmd.extend(["-i", str(key)])
    cmd.extend(str(f) for f in files)
    cmd.append(f"{user}@{host}:{remote_dir}/")
    subprocess.run(cmd, check=True)


def run_ssh_cmd(host: str, user: str, port: int, key: Path | None, shell_cmd: str) -> str:
    res = subprocess.run(_ssh_args(host, user, port, key) + [shell_cmd], capture_output=True, text=True, check=True)
    return res.stdout


def _probe_remote_rknn(host: str, user: str, port: int, key: Path | None, remote_model: str, iters: int = 30) -> dict:
    res = subprocess.run(
        _ssh_args(host, user, port, key)
        + [f"LD_LIBRARY_PATH=/oem/usr/lib {_REMOTE_DIR}/rv1126b_rknn_probe {_REMOTE_DIR}/{remote_model} {iters}"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        data = json.loads(res.stdout)
        data["status"] = "OK"
        return data
    return {
        "status": "ERROR",
        "model": remote_model,
        "returncode": int(res.returncode),
        "stderr": res.stderr.strip(),
        "stdout": res.stdout.strip(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-npz", type=Path, default=_DEFAULT_PROFILE_NPZ)
    parser.add_argument("--profile-bin", type=Path, default=_DEFAULT_PROFILE_BIN)
    parser.add_argument("--basis-dvhb", type=Path, default=_DEFAULT_BASIS_DVHB)
    parser.add_argument("--ssh-host", help="Run live ARMv7 + RKNPU benchmark over Wi-Fi/LAN SSH")
    parser.add_argument("--ssh-user", default=DEFAULT_SSH_USER)
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--ssh-key", type=Path, default=DEFAULT_SSH_KEY)
    parser.add_argument(
        "--rknn-model",
        type=Path,
        action="append",
        default=[],
        help="Existing .rknn model(s) to benchmark with librknnrt.so (repeatable)",
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    ds = generate_synthetic_multiview_dataset()
    if args.profile_npz.is_file():
        profile = load_head_profile_npz(args.profile_npz)
    else:
        fit = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="head_demo")
        profile = fit.profile

    profile_bin = save_head_profile_bin(profile, args.profile_bin)
    basis_dvhb = args.basis_dvhb if args.basis_dvhb.is_file() else save_head_basis_bin(ds.basis, args.basis_dvhb)

    edge_dir = args.output.parent
    edge_dir.mkdir(parents=True, exist_ok=True)
    calib_dvsc = save_calibration_bin(ds.calibration, edge_dir / "scheme_a.dvsc")
    obs_bin = write_dvob_observations(ds.observations, ds.view_truths, edge_dir / "synthetic_observations.dvob")
    pix2d_bin = write_dv2d_observations(ds.observations, ds.calibration, edge_dir / "synthetic_pixels2d.dv2d")

    build_targets = ["host", "rv1126b"] if args.ssh_host else ["host"]
    if not args.skip_build:
        subprocess.run(["make", "-C", str(_ROOT / "edge"), *build_targets], check=True)

    host_dir = _ROOT / "artifacts/edge_build/host"
    host_cli = str(host_dir / "rv1126b_head_cli")
    host_flame = subprocess.run([str(host_dir / "rv1126b_flame_bench")], capture_output=True, text=True, check=True).stdout.strip()
    host_bench = json.loads(subprocess.run([host_cli, "--bench", str(profile_bin), str(args.iters)], capture_output=True, text=True, check=True).stdout)
    host_verify = json.loads(subprocess.run([host_cli, "--verify", str(profile_bin), str(obs_bin)], capture_output=True, text=True, check=True).stdout)
    py_tracker = FullHeadTracker(profile)
    host_parity = compare_python_vs_c(host_verify, ds, py_tracker, enforce_limits=True)

    host_enrolled_bin = edge_dir / "enrolled_host.bin"
    host_enroll = json.loads(subprocess.run([host_cli, "--enroll", str(basis_dvhb), str(obs_bin), str(host_enrolled_bin), "host_subj01"], capture_output=True, text=True, check=True).stdout)
    if host_enroll["surface_fit_rmse_mm"] >= 2.0:
        raise ValueError(f"Host C99 enrollment RMSE too high: {host_enroll['surface_fit_rmse_mm']:.3f} mm")
    host_enrolled_verify = json.loads(subprocess.run([host_cli, "--verify", str(host_enrolled_bin), str(obs_bin)], capture_output=True, text=True, check=True).stdout)
    host_enrolled_truth = verify_views_vs_truth(host_enrolled_verify, ds, "host_enrolled")
    host_track2d = json.loads(subprocess.run([host_cli, "--track2d", str(calib_dvsc), str(host_enrolled_bin), str(pix2d_bin)], capture_output=True, text=True, check=True).stdout)
    host_track2d_truth = verify_views_vs_truth(host_track2d, ds, "host_track2d", require_safety=True)

    report: dict = {
        "profile_bin_path": str(profile_bin),
        "profile_bin_bytes": int(profile_bin.stat().st_size),
        "basis_dvhb_path": str(basis_dvhb),
        "basis_dvhb_bytes": int(basis_dvhb.stat().st_size),
        "calib_dvsc_bytes": int(calib_dvsc.stat().st_size),
        "host": {
            "flame_bench_raw": host_flame,
            "head_bench": host_bench,
            "parity": host_parity,
            "enroll": host_enroll,
            "enrolled_truth": host_enrolled_truth,
            "track2d": host_track2d_truth,
        },
    }

    if args.ssh_host:
        ssh_key = args.ssh_key.expanduser() if args.ssh_key else None
        if ssh_key is not None and not ssh_key.is_file():
            ssh_key = None

        pre_health = run_ssh_cmd(
            args.ssh_host, args.ssh_user, args.ssh_port, ssh_key,
            "ps | awk '/[r]kipc/{print \"rkipc_pid=\" $1}'; "
            "cat /sys/devices/platform/21d20000.vpss/power/runtime_status 2>/dev/null || echo unknown; "
            "cat /sys/kernel/debug/rknpu/load 2>/dev/null || echo unknown",
        ).strip()

        rv_dir = _ROOT / "artifacts/edge_build/rv1126b"
        upload_files = [
            rv_dir / "rv1126b_flame_bench",
            rv_dir / "rv1126b_head_cli",
            rv_dir / "rv1126b_rknn_probe",
            profile_bin,
            basis_dvhb,
            calib_dvsc,
            obs_bin,
            pix2d_bin,
        ]
        rknn_names: list[str] = []
        for rm in args.rknn_model:
            if rm.is_file() and rm.name not in rknn_names:
                upload_files.append(rm)
                rknn_names.append(rm.name)

        try:
            run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"mkdir -p {_REMOTE_DIR}")
            _scp_to(upload_files, args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, _REMOTE_DIR)
            run_ssh_cmd(
                args.ssh_host, args.ssh_user, args.ssh_port, ssh_key,
                f"chmod +x {_REMOTE_DIR}/rv1126b_flame_bench {_REMOTE_DIR}/rv1126b_head_cli {_REMOTE_DIR}/rv1126b_rknn_probe",
            )

            rv_flame = run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"{_REMOTE_DIR}/rv1126b_flame_bench").strip()
            rv_bench = json.loads(
                run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"{_REMOTE_DIR}/rv1126b_head_cli --bench {_REMOTE_DIR}/{profile_bin.name} {args.iters}")
            )
            rv_verify = json.loads(
                run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"{_REMOTE_DIR}/rv1126b_head_cli --verify {_REMOTE_DIR}/{profile_bin.name} {_REMOTE_DIR}/{obs_bin.name}")
            )
            rv_parity = compare_python_vs_c(rv_verify, ds, py_tracker, enforce_limits=True)

            rv_enroll = json.loads(
                run_ssh_cmd(
                    args.ssh_host, args.ssh_user, args.ssh_port, ssh_key,
                    f"{_REMOTE_DIR}/rv1126b_head_cli --enroll {_REMOTE_DIR}/{basis_dvhb.name} {_REMOTE_DIR}/{obs_bin.name} {_REMOTE_DIR}/enrolled_rv.bin rv_subj01",
                )
            )
            if rv_enroll["surface_fit_rmse_mm"] >= 2.0:
                raise ValueError(f"RV1126B on-device enrollment RMSE too high: {rv_enroll['surface_fit_rmse_mm']:.3f} mm")
            rv_enrolled_verify = json.loads(
                run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"{_REMOTE_DIR}/rv1126b_head_cli --verify {_REMOTE_DIR}/enrolled_rv.bin {_REMOTE_DIR}/{obs_bin.name}")
            )
            rv_enrolled_truth = verify_views_vs_truth(rv_enrolled_verify, ds, "rv1126b_enrolled")
            rv_track2d = json.loads(
                run_ssh_cmd(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, f"{_REMOTE_DIR}/rv1126b_head_cli --track2d {_REMOTE_DIR}/{calib_dvsc.name} {_REMOTE_DIR}/enrolled_rv.bin {_REMOTE_DIR}/{pix2d_bin.name}")
            )
            rv_track2d_truth = verify_views_vs_truth(rv_track2d, ds, "rv1126b_track2d", require_safety=True)

            rknn_probes = [_probe_remote_rknn(args.ssh_host, args.ssh_user, args.ssh_port, ssh_key, name, 30) for name in rknn_names]
            npu_ms_sum = sum(float(p["mean_ms"]) for p in rknn_probes if p.get("status") == "OK")
            tri_mean_ms = float(np.mean([float(r["triangulate_ms"]) for r in rv_track2d_truth]))
            track_fast_ms = float(max(rv_bench["track_frontal_fast_ms"], rv_bench["track_profile80_fast_ms"]))
            total_budget_ms = round(npu_ms_sum + tri_mean_ms + track_fast_ms, 4)

            report["rv1126b"] = {
                "ssh_host": args.ssh_host,
                "pre_health": pre_health,
                "flame_bench_raw": rv_flame,
                "head_bench": rv_bench,
                "parity": rv_parity,
                "enroll": rv_enroll,
                "enrolled_truth": rv_enrolled_truth,
                "track2d": rv_track2d_truth,
                "rknn_probes": rknn_probes,
                "combined_30fps_budget_ms": {
                    "npu_models_ms": round(npu_ms_sum, 4),
                    "c99_triangulate_mean_ms": round(tri_mean_ms, 4),
                    "c99_track_fast_worst_ms": round(track_fast_ms, 4),
                    "total_ms": total_budget_ms,
                    "frame_budget_30fps_ms": 33.33,
                    "fits_30fps": bool(total_budget_ms < 33.33),
                },
            }
        finally:
            cleanup_out = run_ssh_cmd(
                args.ssh_host, args.ssh_user, args.ssh_port, ssh_key,
                f"rm -rf {_REMOTE_DIR}; test ! -e {_REMOTE_DIR} && echo CLEANED; "
                "ps | awk '/[r]kipc/{print \"rkipc_pid=\" $1}'; "
                "cat /sys/devices/platform/21d20000.vpss/power/runtime_status 2>/dev/null || echo unknown",
            ).strip()
            if "rv1126b" in report:
                report["rv1126b"]["post_health"] = cleanup_out

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
