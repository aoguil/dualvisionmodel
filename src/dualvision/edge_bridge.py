"""Persistent C99 edge-tracker IPC client, unified stereo tracking, and RV1126B bundle deployment."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import queue
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .calibration import (
    StereoCalibration,
    load_calibration,
    load_calibration_bin,
    save_calibration_bin,
)
from .capture import DEFAULT_SSH_KEY, DEFAULT_SSH_USER, StereoFramePair
from .flame_head import (
    EDGE_ANCHOR_NAMES,
    PersonalizedHeadProfile,
    load_head_profile_bin,
    load_head_profile_npz,
    save_head_profile_bin,
)
from .head_cues import ProfileAnchors2D, triangulate_named_anchors
from .head_tracker import FullHeadTracker, compute_aim_safety
from .landmarks import ViewLandmarks2D, landmarks_from_pixels
from .triangulation import triangulate_landmarks

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOST_EDGE_CLI = _ROOT / "artifacts/edge_build/host/rv1126b_head_cli"
DEFAULT_RV1126B_EDGE_CLI = _ROOT / "artifacts/edge_build/rv1126b/rv1126b_head_cli"
DEFAULT_BASIS_DVHB = _ROOT / "artifacts/edge_models/ict_head_neck_basis.dvhb"
DEFAULT_REMOTE_DIR = "/userdata/dualvision"
BUNDLE_SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_profile_any(path: str | Path) -> PersonalizedHeadProfile:
    """Load a PersonalizedHeadProfile from a model directory, ``.npz`` or a ``.bin`` with a sibling ``.npz``.

    The compact DVHP ``.bin`` omits mesh faces and the kinematic tree, so a full Python profile
    can only be rebuilt from the ``.npz`` that was exported next to it.
    """
    p = Path(path)
    if p.is_dir():
        for name in ("head_neck_profile.npz", "head_neck_profile.bin"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"No head_neck_profile.npz/.bin in {p}")
    if p.suffix == ".bin":
        sibling = p.with_suffix(".npz")
        if not sibling.is_file():
            raise ValueError(f"{p} is a DVHP binary; a sibling {sibling.name} is required for Python tracking")
        p = sibling
    if p.suffix != ".npz":
        raise ValueError(f"Unsupported profile file: {p}")
    return load_head_profile_npz(p)


def load_calibration_any(path: str | Path) -> StereoCalibration:
    """Load a stereo calibration from ``.json`` or DVSC ``.dvsc``/``.bin``."""
    p = Path(path)
    if p.suffix.lower() in (".dvsc", ".bin"):
        return load_calibration_bin(p)
    return load_calibration(p)


def _resolve_profile_bin_and_subject(profile_path: str | Path, dest: Path) -> str:
    """Materialise a DVHP binary at ``dest`` from a directory/.npz/.bin and return the subject id."""
    p = Path(profile_path)
    if p.is_dir():
        for name in ("head_neck_profile.bin", "head_neck_profile.npz"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"No head_neck_profile.bin/.npz in {p}")
    if p.suffix == ".bin":
        subject = load_head_profile_bin(p)["subject_id"]
        shutil.copyfile(p, dest)
        return str(subject)
    profile = load_head_profile_npz(p)
    save_head_profile_bin(profile, dest)
    return str(profile.subject_id)


def _resolve_calib_bin(calib_path: str | Path, dest: Path) -> None:
    p = Path(calib_path)
    if p.suffix.lower() in (".dvsc", ".bin"):
        load_calibration_bin(p)  # CRC validation
        shutil.copyfile(p, dest)
    else:
        save_calibration_bin(load_calibration(p), dest)


# ---------------------------------------------------------------------------
# Persistent edge tracker client
# ---------------------------------------------------------------------------
def _ssh_base(host: str, user: str | None, port: int, key: str | Path | None, ssh_bin: str) -> list[str]:
    cmd = [ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=accept-new"]
    if int(port) != 22:
        cmd += ["-p", str(int(port))]
    identity = Path(key).expanduser() if key is not None else Path(DEFAULT_SSH_KEY).expanduser()
    try:
        has_key = identity.is_file()
    except OSError:
        has_key = False
    if has_key:
        cmd += ["-i", str(identity), "-o", "IdentitiesOnly=yes"]
    cmd.append(host if (user is None or "@" in host) else f"{user}@{host}")
    return cmd


class EdgeTrackerClient:
    """Drive ``rv1126b_head_cli --serve-stdio`` (host binary or remote over SSH) as a persistent service."""

    def __init__(
        self,
        calib_bin: str | Path | None = None,
        profile_bin: str | Path | None = None,
        *,
        cli_path: str | Path | None = None,
        ssh_host: str | None = None,
        ssh_user: str | None = DEFAULT_SSH_USER,
        ssh_port: int = 22,
        ssh_key: str | Path | None = None,
        ssh_bin: str = "ssh",
        remote_dir: str = DEFAULT_REMOTE_DIR,
        timeout_s: float = 10.0,
    ) -> None:
        self.timeout_s = float(timeout_s)
        if ssh_host:
            remote_cli = f"{remote_dir}/rv1126b_head_cli"
            remote_cmd = (
                f"{shlex.quote(remote_cli)} --serve-stdio "
                f"{shlex.quote(remote_dir + '/stereo.dvsc')} {shlex.quote(remote_dir + '/head_neck_profile.bin')}"
            )
            cmd = [*_ssh_base(ssh_host, ssh_user, ssh_port, ssh_key, ssh_bin), remote_cmd]
            self.transport = f"ssh:{ssh_host}"
        else:
            if calib_bin is None or profile_bin is None:
                raise ValueError("calib_bin and profile_bin are required for a local edge tracker")
            cli = Path(cli_path) if cli_path is not None else DEFAULT_HOST_EDGE_CLI
            if not cli.is_file():
                raise FileNotFoundError(f"Edge CLI not built: {cli} (run `make -C edge host`)")
            cmd = [str(cli), "--serve-stdio", str(calib_bin), str(profile_bin)]
            self.transport = "host"
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._lock = threading.Lock()
        self._closed = False

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _request(self, line: str) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._proc.poll() is not None and self._lines.empty():
                raise RuntimeError("Edge tracker process is not running")
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(line.rstrip("\n") + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"Edge tracker pipe closed: {exc}") from exc
            try:
                reply = self._lines.get(timeout=self.timeout_s)
            except queue.Empty as exc:
                raise RuntimeError(f"Edge tracker timed out after {self.timeout_s}s") from exc
            if reply is None:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Edge tracker exited unexpectedly: {err.strip()}")
            return json.loads(reply)

    def ping(self) -> dict[str, Any]:
        res = self._request("PING")
        if not res.get("ok"):
            raise RuntimeError(f"Edge PING failed: {res}")
        return res

    def set_target(self, target_name: str) -> dict[str, Any]:
        res = self._request(f"TARGET {target_name}")
        if not res.get("ok"):
            raise ValueError(f"Edge rejected target {target_name!r}: {res.get('error')}")
        return res

    def track_2d(
        self,
        *,
        mp468_uv0: np.ndarray | None = None,
        mp468_uv1: np.ndarray | None = None,
        mp468_conf: np.ndarray | None = None,
        anchors_uv0: Mapping[str, Sequence[float]] | None = None,
        anchors_uv1: Mapping[str, Sequence[float]] | None = None,
        anchors_conf: Mapping[str, float] | None = None,
        target: str = "-",
    ) -> dict[str, Any]:
        """Send one 2D stereo observation set and return the 6DoF/aim/safety telemetry."""
        parts: list[str] = []
        n_mp = 0
        if mp468_uv0 is not None and mp468_uv1 is not None and mp468_conf is not None:
            uv0 = np.asarray(mp468_uv0, dtype=np.float64).reshape(-1, 2)
            uv1 = np.asarray(mp468_uv1, dtype=np.float64).reshape(-1, 2)
            conf = np.asarray(mp468_conf, dtype=np.float64).reshape(-1)
            ok = np.isfinite(uv0).all(axis=1) & np.isfinite(uv1).all(axis=1) & (conf > 0)
            for i in np.flatnonzero(ok)[:468]:
                parts.append(f"{int(i)} {uv0[i, 0]:.4f} {uv0[i, 1]:.4f} {uv1[i, 0]:.4f} {uv1[i, 1]:.4f} {conf[i]:.4f}")
                n_mp += 1
        n_anc = 0
        if anchors_uv0 and anchors_uv1 and anchors_conf:
            for name, c in anchors_conf.items():
                if name not in EDGE_ANCHOR_NAMES or name not in anchors_uv0 or name not in anchors_uv1 or c <= 0:
                    continue
                a, b = anchors_uv0[name], anchors_uv1[name]
                parts.append(
                    f"{EDGE_ANCHOR_NAMES.index(name)} {a[0]:.4f} {a[1]:.4f} {b[0]:.4f} {b[1]:.4f} {float(c):.4f}"
                )
                n_anc += 1
        # Order: all MP tuples first (they were appended first), then anchors.
        line = f"FRAME {target} {n_mp} {n_anc} " + " ".join(parts)
        res = self._request(line)
        if not res.get("ok"):
            raise RuntimeError(f"Edge FRAME failed: {res}")
        return res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait()
        finally:
            for stream in (self._proc.stdout, self._proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass

    def __enter__(self) -> EdgeTrackerClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def make_temp_edge_client(
    calib: StereoCalibration, profile: PersonalizedHeadProfile, *, cli_path: str | Path | None = None
) -> tuple[EdgeTrackerClient, tempfile.TemporaryDirectory]:
    """Export DVSC/DVHP into a temp dir and launch a host edge tracker on them."""
    tmp = tempfile.TemporaryDirectory(prefix="dualvision_edge_")
    calib_bin = save_calibration_bin(calib, Path(tmp.name) / "stereo.dvsc")
    profile_bin = save_head_profile_bin(profile, Path(tmp.name) / "head_neck_profile.bin")
    try:
        client = EdgeTrackerClient(calib_bin, profile_bin, cli_path=cli_path)
    except Exception:
        tmp.cleanup()
        raise
    return client, tmp


# ---------------------------------------------------------------------------
# Unified tracking
# ---------------------------------------------------------------------------
def _arr_list(x: Any) -> Any:
    return np.asarray(x, dtype=np.float64).tolist()


def track_from_2d(
    calib: StereoCalibration,
    profile: PersonalizedHeadProfile,
    *,
    view0: ViewLandmarks2D | None = None,
    view1: ViewLandmarks2D | None = None,
    anchors0: ProfileAnchors2D | None = None,
    anchors1: ProfileAnchors2D | None = None,
    target: str = "neck_front",
    backend: str = "auto",
    edge_client: EdgeTrackerClient | None = None,
    tracker: FullHeadTracker | None = None,
    cli_path: str | Path | None = None,
    sync_delta_ms: float = 0.0,
) -> dict[str, Any]:
    """Track one stereo observation set (already detected in 2D) with the Python or C99 backend."""
    if backend not in ("auto", "python", "edge-host", "edge-ssh"):
        raise ValueError(f"Unknown backend {backend!r}")
    if backend == "edge-ssh" and edge_client is None:
        raise ValueError("backend 'edge-ssh' requires an EdgeTrackerClient connected over SSH")
    use_edge = backend in ("edge-host", "edge-ssh") or (
        backend == "auto" and (edge_client is not None or Path(cli_path or DEFAULT_HOST_EDGE_CLI).is_file())
    )
    t0 = time.perf_counter()

    if use_edge:
        client, tmp = edge_client, None
        if client is None:
            client, tmp = make_temp_edge_client(calib, profile, cli_path=cli_path)
        try:
            mp_kw: dict[str, Any] = {}
            if view0 is not None and view1 is not None and view0.detected and view1.detected:
                mp_kw = {
                    "mp468_uv0": view0.points_px,
                    "mp468_uv1": view1.points_px,
                    "mp468_conf": np.sqrt(
                        np.clip(view0.confidence.astype(np.float64), 0, 1) * np.clip(view1.confidence.astype(np.float64), 0, 1)
                    ),
                }
            anc_kw: dict[str, Any] = {}
            if anchors0 is not None and anchors1 is not None and anchors0.detected and anchors1.detected:
                shared = [n for n in anchors0.points_px if n in anchors1.points_px]
                anc_kw = {
                    "anchors_uv0": {n: anchors0.points_px[n] for n in shared},
                    "anchors_uv1": {n: anchors1.points_px[n] for n in shared},
                    "anchors_conf": {n: float(np.sqrt(anchors0.confidence[n] * anchors1.confidence[n])) for n in shared},
                }
            res = client.track_2d(target=target, **mp_kw, **anc_kw)
        finally:
            if tmp is not None:
                client.close()
                tmp.cleanup()
        return {
            "ok": True,
            "backend": "edge-ssh" if client.transport.startswith("ssh") else "edge-host",
            "regime": res["regime"],
            "yaw_deg": res["yaw_deg"],
            "pitch_deg": res["pitch_deg"],
            "roll_deg": res["roll_deg"],
            "R": res["R"],
            "t_mm": res["t_mm"],
            "neck_rotvec": res["neck_rotvec"],
            "eye_keepout_cam_mm": res["eye_keepout_cam_mm"],
            "anchors_cam_mm": res["anchors_cam_mm"],
            "target": res["target"],
            "aim": res["aim"],
            "triangulated_mp468": res["triangulated_mp468"],
            "triangulated_anchors": res["triangulated_anchors"],
            "reproj_rmse_px": res.get("reproj_rmse_px"),
            "edge_total_ms": res["total_ms"],
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "sync_delta_ms": float(sync_delta_ms),
        }

    face_tri = None
    n_mp = 0
    if view0 is not None and view1 is not None and view0.detected and view1.detected:
        face_tri = triangulate_landmarks(view0, view1, calib)
        n_mp = int(face_tri.valid_mask.sum())
    anchors: dict[str, tuple[np.ndarray, float]] = {}
    if anchors0 is not None and anchors1 is not None:
        anchors = triangulate_named_anchors(anchors0, anchors1, calib)
    trk = tracker or FullHeadTracker(profile)
    state = trk.track_stereo(
        landmarks_468_cam0_mm=face_tri.points_cam0_mm if face_tri is not None and n_mp >= 4 else None,
        landmarks_468_mask=face_tri.valid_mask if face_tri is not None and n_mp >= 4 else None,
        anchor_points_cam0_mm=anchors or None,
    )
    aim = compute_aim_safety(state, target_name=target)
    return {
        "ok": True,
        "backend": "python",
        "regime": state.regime,
        "yaw_deg": float(state.yaw_deg),
        "pitch_deg": float(state.pitch_deg),
        "roll_deg": float(state.roll_deg),
        "R": _arr_list(state.R),
        "t_mm": _arr_list(state.t_mm),
        "neck_rotvec": _arr_list(state.neck_rotvec),
        "eye_keepout_cam_mm": _arr_list(state.eye_keepout_spheres_cam_mm),
        "anchors_cam_mm": {k: _arr_list(v) for k, v in state.anchors_cam_mm.items()},
        "target": target,
        "aim": aim.to_dict(),
        "triangulated_mp468": n_mp,
        "triangulated_anchors": len(anchors),
        "reproj_rmse_px": None,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "sync_delta_ms": float(sync_delta_ms),
    }


def track_stereo_pair(
    pair: StereoFramePair,
    calib: StereoCalibration,
    profile: PersonalizedHeadProfile,
    *,
    target: str = "neck_front",
    backend: str = "auto",
    landmark_detector: Any | None = None,
    pose_detector: Any | None = None,
    edge_client: EdgeTrackerClient | None = None,
    tracker: FullHeadTracker | None = None,
    cli_path: str | Path | None = None,
) -> dict[str, Any]:
    """Detect landmarks/profile anchors in both images of a stereo pair and track the head."""
    from .head_cues import ProfilePoseDetector
    from .landmarks import DualViewLandmarkDetector

    own_lm = landmark_detector is None
    own_pose = pose_detector is None
    lm_det = landmark_detector or DualViewLandmarkDetector()
    pose_det = pose_detector
    if pose_det is None:
        try:
            pose_det = ProfilePoseDetector()
        except (FileNotFoundError, ImportError):
            pose_det = None
    try:
        v0, v1 = lm_det.detect_pair(pair)
        a0 = a1 = None
        if pose_det is not None:
            a0, a1 = pose_det.detect_pair(pair)
        return track_from_2d(
            calib, profile, view0=v0, view1=v1, anchors0=a0, anchors1=a1, target=target, backend=backend,
            edge_client=edge_client, tracker=tracker, cli_path=cli_path, sync_delta_ms=float(pair.sync_delta_ms),
        )
    finally:
        if own_lm and hasattr(lm_det, "close"):
            lm_det.close()
        if own_pose and pose_det is not None and hasattr(pose_det, "close"):
            pose_det.close()


# ---------------------------------------------------------------------------
# Bundle staging and SSH deployment
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_edge_bundle(
    *,
    calib_path: str | Path,
    profile_path: str | Path,
    output_dir: str | Path,
    edge_cli_path: str | Path | None = None,
    basis_dvhb_path: str | Path | None = None,
    include_basis: bool = False,
) -> dict[str, Any]:
    """Stage a self-contained RV1126B tracking bundle (CLI + DVSC + DVHP + launcher + manifest)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cli_src = Path(edge_cli_path) if edge_cli_path is not None else DEFAULT_RV1126B_EDGE_CLI
    if not cli_src.is_file():
        raise FileNotFoundError(f"ARMv7 edge CLI not built: {cli_src} (run `make -C edge rv1126b`)")

    _resolve_calib_bin(calib_path, out / "stereo.dvsc")
    subject_id = _resolve_profile_bin_and_subject(profile_path, out / "head_neck_profile.bin")
    shutil.copyfile(cli_src, out / "rv1126b_head_cli")
    (out / "rv1126b_head_cli").chmod(0o755)
    rel_files = ["rv1126b_head_cli", "stereo.dvsc", "head_neck_profile.bin"]
    if include_basis:
        basis_src = Path(basis_dvhb_path) if basis_dvhb_path is not None else DEFAULT_BASIS_DVHB
        if not basis_src.is_file():
            raise FileNotFoundError(f"DVHB basis not found: {basis_src}")
        shutil.copyfile(basis_src, out / "ict_head_neck_basis.dvhb")
        rel_files.append("ict_head_neck_basis.dvhb")
    script = out / "run_tracker.sh"
    script.write_text(
        '#!/bin/sh\nDIR=$(dirname "$0")\n'
        'exec "$DIR/rv1126b_head_cli" --serve-stdio "$DIR/stereo.dvsc" "$DIR/head_neck_profile.bin"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    rel_files.append("run_tracker.sh")

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "subject_id": subject_id,
        "files": [
            {"path": rel, "size_bytes": (out / rel).stat().st_size, "sha256": _sha256(out / rel)} for rel in rel_files
        ],
        "commands": {
            "serve_stdio": "./run_tracker.sh",
            "bench": "./rv1126b_head_cli --bench head_neck_profile.bin 50",
        },
    }
    (out / "deploy_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["stage_dir"] = str(out)
    return manifest


def deploy_edge_bundle_ssh(
    stage_dir: str | Path,
    *,
    ssh_host: str,
    ssh_user: str = DEFAULT_SSH_USER,
    ssh_port: int = 22,
    ssh_key: str | Path | None = None,
    ssh_bin: str = "ssh",
    remote_dir: str = DEFAULT_REMOTE_DIR,
    verify_bench: bool = True,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Upload a staged bundle over SSH (``cat >``), verify sizes/SHA-256, and run PING + optional bench."""
    run = runner or subprocess.run
    stage = Path(stage_dir)
    manifest = json.loads((stage / "deploy_manifest.json").read_text(encoding="utf-8"))
    base = _ssh_base(ssh_host, ssh_user, ssh_port, ssh_key, ssh_bin)

    def _exec(cmd: str, data: bytes | None = None, timeout: float = 120.0) -> subprocess.CompletedProcess:
        return run([*base, cmd], input=data, capture_output=True, timeout=timeout, check=False)

    def _text(proc: subprocess.CompletedProcess) -> str:
        out = proc.stdout
        return out.decode("utf-8", errors="replace") if isinstance(out, (bytes, bytearray)) else str(out)

    qdir = shlex.quote(remote_dir)
    mk = _exec(f"mkdir -p {qdir}")
    if mk.returncode != 0:
        raise RuntimeError(f"Remote mkdir failed: {mk.stderr!r}")

    verified: list[dict[str, Any]] = []
    for entry in manifest["files"]:
        rel = entry["path"]
        remote_path = f"{remote_dir}/{rel}"
        q = shlex.quote(remote_path)
        up = _exec(f"cat > {q}", (stage / rel).read_bytes())
        if up.returncode != 0:
            raise RuntimeError(f"Upload of {rel} failed: {up.stderr!r}")
        if rel in ("rv1126b_head_cli", "run_tracker.sh"):
            ch = _exec(f"chmod +x {q}")
            if ch.returncode != 0:
                raise RuntimeError(f"chmod +x {rel} failed: {ch.stderr!r}")
        chk = _exec(f"wc -c < {q}; (sha256sum {q} 2>/dev/null || true) | cut -d' ' -f1")
        lines = [ln.strip() for ln in _text(chk).splitlines() if ln.strip()]
        remote_size = int(lines[0]) if lines else -1
        remote_sha = lines[1] if len(lines) > 1 else None
        size_ok = remote_size == int(entry["size_bytes"])
        sha_ok = (remote_sha == entry["sha256"]) if remote_sha else None
        if not size_ok or sha_ok is False:
            raise RuntimeError(
                f"Remote verification failed for {rel}: size {remote_size} vs {entry['size_bytes']}, sha {remote_sha}"
            )
        verified.append({"path": rel, "size_ok": size_ok, "sha256_ok": sha_ok, "remote_size": remote_size})

    cli = shlex.quote(f"{remote_dir}/rv1126b_head_cli")
    calib_r = shlex.quote(f"{remote_dir}/stereo.dvsc")
    prof_r = shlex.quote(f"{remote_dir}/head_neck_profile.bin")
    ping_proc = _exec(f"printf 'PING\\nQUIT\\n' | {cli} --serve-stdio {calib_r} {prof_r}")
    ping: dict[str, Any] | None = None
    for ln in _text(ping_proc).splitlines():
        try:
            cand = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if cand.get("cmd") == "ping":
            ping = cand
            break
    if ping is None or not ping.get("ok"):
        raise RuntimeError(f"Remote PING failed: {_text(ping_proc)!r} {ping_proc.stderr!r}")

    bench: Any = None
    if verify_bench:
        bp = _exec(f"{cli} --bench {prof_r} 10", timeout=180.0)
        try:
            bench = json.loads(_text(bp))
        except json.JSONDecodeError:
            bench = {"raw": _text(bp)}
    return {
        "ok": True,
        "ssh_host": ssh_host,
        "remote_dir": remote_dir,
        "subject_id": manifest.get("subject_id"),
        "files": verified,
        "ping": ping,
        "bench": bench,
    }


# ---------------------------------------------------------------------------
# Synthetic Scheme-A 5-view tracking (offline simulation + ground-truth comparison)
# ---------------------------------------------------------------------------
SYNTHETIC_VIEW_LABELS = ("0° frontal", "-58° right", "+58° left", "-80° deep profile", "+12°/-20° chin-up")


def synthetic_view_2d(
    ds: Any, view_index: int, *, noise_px: float = 0.18, seed: int = 0
) -> tuple[ViewLandmarks2D | None, ViewLandmarks2D | None, ProfileAnchors2D, ProfileAnchors2D]:
    """Project one synthetic view's landmarks/anchors into both cameras with Gaussian pixel noise."""
    from .triangulation import project_cam0_points

    obs = ds.observations[view_index]
    rng = np.random.default_rng(seed + 1000 * view_index)
    v0 = v1 = None
    if obs.views_2d is not None:
        v0, v1 = obs.views_2d
    names = list(obs.anchor_points_cam0_mm)
    pts = np.stack([np.asarray(obs.anchor_points_cam0_mm[n][0], dtype=np.float64) for n in names])
    p0, p1 = project_cam0_points(pts, ds.calibration)
    p0 = p0 + rng.normal(0.0, noise_px, p0.shape)
    p1 = p1 + rng.normal(0.0, noise_px, p1.shape)
    conf = {n: float(obs.anchor_points_cam0_mm[n][1]) for n in names}
    a0 = ProfileAnchors2D({n: (float(p0[i, 0]), float(p0[i, 1])) for i, n in enumerate(names)}, conf, True)
    a1 = ProfileAnchors2D({n: (float(p1[i, 0]), float(p1[i, 1])) for i, n in enumerate(names)}, conf, True)
    return v0, v1, a0, a1


def synthetic_truth_comparison(result: Mapping[str, Any], truth: Any, target: str) -> dict[str, float]:
    """Compare tracker output with synthetic ground truth (rotation, eye keepout, target error)."""
    d = np.asarray(result["R"], dtype=np.float64) @ truth.R.T
    rot_err = float(np.degrees(np.arccos(np.clip((np.trace(d) - 1.0) / 2.0, -1.0, 1.0))))
    eye = np.asarray(result["eye_keepout_cam_mm"], dtype=np.float64)[:, :3]
    eye_err = float(np.max(np.linalg.norm(eye - np.asarray(truth.eye_keepout_cam_mm)[:, :3], axis=1)))
    tgt_est = np.asarray(result["aim"]["target_cam_mm"], dtype=np.float64)
    tgt_err = float(np.linalg.norm(tgt_est - np.asarray(truth.anchors_cam_mm[target], dtype=np.float64)))
    return {"rot_err_deg": rot_err, "eye_keepout_err_mm": eye_err, "target_err_mm": tgt_err}


def render_synthetic_frames(ds: Any, view_index: int, result: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Render annotated synthetic camera frames (projected surface samples + tracking HUD)."""
    import cv2

    from .head_tracker import render_tracking_overlay
    from .triangulation import project_cam0_points

    truth = ds.view_truths[view_index]
    calib = ds.calibration
    cloud = np.vstack((truth.skull_surface_cam0_mm, truth.neck_surface_cam0_mm))
    p0, p1 = project_cam0_points(cloud, calib)
    frames = []
    for cam_index, (px, intr) in enumerate(((p0, calib.cam0), (p1, calib.cam1))):
        w, h = intr.resolution
        canvas = np.empty((h, w, 3), dtype=np.uint8)
        canvas[:] = np.linspace(28, 52, h, dtype=np.uint8)[:, None, None]
        for u, v in px:
            if 0 <= u < w and 0 <= v < h:
                cv2.circle(canvas, (int(u), int(v)), max(2, w // 700), (150, 175, 200), -1, cv2.LINE_AA)
        frames.append(
            render_tracking_overlay(
                canvas,
                eye_keepout_cam_mm=np.asarray(result["eye_keepout_cam_mm"]),
                anchors_cam_mm={k: np.asarray(v) for k, v in result["anchors_cam_mm"].items()},
                aim=result["aim"],
                calib=calib,
                cam_index=cam_index,
                yaw_deg=float(result["yaw_deg"]),
                pitch_deg=float(result["pitch_deg"]),
                roll_deg=float(result["roll_deg"]),
                regime=str(result["regime"]),
                latency_ms=float(result["latency_ms"]),
            )
        )
    return frames[0], frames[1]


def run_synthetic_tracking(
    *,
    profile: PersonalizedHeadProfile | None = None,
    backend: str = "auto",
    target: str = "neck_front",
    views: Sequence[int] | None = None,
    seed: int = 41,
    noise_px: float = 0.18,
    edge_client: EdgeTrackerClient | None = None,
    render: bool = False,
) -> dict[str, Any]:
    """Run the 5-view Scheme A synthetic scenario through the chosen tracking backend."""
    from .head_multiview import fit_multiview_head_neck
    from .head_synthetic import generate_synthetic_multiview_dataset

    ds = generate_synthetic_multiview_dataset(seed=seed)
    prof = profile
    if prof is None:
        prof = fit_multiview_head_neck(ds.observations, ds.basis, subject_id="synthetic", calibration=ds.calibration).profile
    indices = list(range(len(ds.observations))) if views is None else [int(v) for v in views]

    own_client: EdgeTrackerClient | None = None
    tmp = None
    tracker = FullHeadTracker(prof)
    use_edge = backend in ("edge-host", "edge-ssh") or (
        backend == "auto" and (edge_client is not None or DEFAULT_HOST_EDGE_CLI.is_file())
    )
    client = edge_client
    if use_edge and client is None:
        client, tmp = make_temp_edge_client(ds.calibration, prof)
        own_client = client
    results: list[dict[str, Any]] = []
    frames: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    try:
        for vi in indices:
            v0, v1, a0, a1 = synthetic_view_2d(ds, vi, noise_px=noise_px, seed=seed)
            res = track_from_2d(
                ds.calibration, prof, view0=v0, view1=v1, anchors0=a0, anchors1=a1, target=target,
                backend=("edge-host" if use_edge else "python"), edge_client=client if use_edge else None,
                tracker=tracker,
            )
            res["view_index"] = vi
            res["view_label"] = SYNTHETIC_VIEW_LABELS[vi] if vi < len(SYNTHETIC_VIEW_LABELS) else str(vi)
            res["truth"] = synthetic_truth_comparison(res, ds.view_truths[vi], target)
            truth_aim = compute_aim_from_truth(ds.view_truths[vi], target)
            res["truth"]["safety_truth"] = truth_aim["safety"]
            res["truth"]["eye_clearance_truth_mm"] = truth_aim["eye_clearance_mm"]
            results.append(res)
            if render:
                frames[vi] = render_synthetic_frames(ds, vi, res)
    finally:
        if own_client is not None:
            own_client.close()
        if tmp is not None:
            tmp.cleanup()
    return {"calibration": ds.calibration, "results": results, "frames": frames, "dataset": ds, "profile": prof}


def compute_aim_from_truth(truth: Any, target: str) -> dict[str, Any]:
    """Ground-truth eye clearance + safety verdict for a synthetic view and target anchor."""
    from .head_tracker import compute_eye_safety_clearance_mm, safety_level

    clr = compute_eye_safety_clearance_mm(truth.eye_keepout_cam_mm, truth.anchors_cam_mm[target])
    return {"eye_clearance_mm": float(clr), "safety": safety_level(clr)}
