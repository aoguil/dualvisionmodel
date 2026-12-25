"""Finite DVL3 capture for the GC8613 + GC2093 rig, with offline rate verification."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from check_stereo_rate import check_stream
from dualvision.capture import RV1126BSshFrameSource

BINARY = ROOT / "artifacts/edge_build/rv1126b/rv1126b_live_stream"
PAIR_SIZE = 60 + (960 * 540 + 480 * 270) * 3 // 2
MIB = 1 << 20


def record(source, output: Path, pairs: int, *, binary=BINARY, warmup: int = 10):
    """Keep partial files private. Never replace an existing recording."""
    if not 2 <= pairs <= 300:
        raise ValueError("Expected 2–300 pairs")
    if not 0 <= warmup <= 300:
        raise ValueError("Expected 0–300 warmup pairs")
    if output.exists():
        raise FileExistsError(output)
    exe = binary.read_bytes()
    if b"burst_pairs=" not in exe:
        raise ValueError("Rebuild rv1126b_live_stream with burst support")
    size = PAIR_SIZE * pairs
    budget = (size + MIB - 1) // MIB
    remote = "/tmp/dvl3-" + secrets.token_hex(10)
    ssh = source._ssh_base()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        partial = Path(work) / "capture"
        stats = Path(work) / "stats"
        try:
            subprocess.run([*ssh, f"umask 077; set -C; cat >{remote} && chmod 700 {remote}"],
                           input=exe, timeout=30, check=True)
            with source.hold_capture_session(max_duration_s=240):
                meminfo = source._run_adb_shell("cat /proc/meminfo").stdout
                available = next((int(line.split()[1]) for line in meminfo.splitlines()
                                  if line.startswith("MemAvailable:")), 0)
                # Leave headroom for kernel buffers, camera drivers and other processes.
                if available < (budget + 128) * 1024:
                    raise MemoryError(f"Need {budget + 128} MiB available; reduce --pairs")
                # No preview, image processing or pacing on the SSH receiver.
                cmd = f"exec {remote} 30 0 4 0 1 DVL3 {pairs} {budget} {warmup}"
                with partial.open("xb") as dst, stats.open("xb") as log:
                    proc = subprocess.run([*ssh, cmd], stdout=dst, stderr=log, timeout=220)
                if proc.returncode:
                    raise RuntimeError(f"Board capture failed ({proc.returncode}): {stats.read_text(errors='replace')[-1500:]}")
        finally:
            source._run_adb_shell(f"rm -f {remote}", check=False)
        if partial.stat().st_size != size:
            raise ValueError(f"Unexpected DVL3 size: {partial.stat().st_size}, expected {size}")
        report = check_stream(partial, stats=stats, min_pairs=pairs)
        if report["pairs"] != pairs:
            raise ValueError("Frame count mismatch")
        partial.chmod(0o600)
        os.link(partial, output)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--pairs", type=int, default=90)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = RV1126BSshFrameSource(args.host, cam0_exposure=1600, cam0_gain=512,
                                  cam1_exposure=480, cam1_gain=64)
    report = record(source, args.output, args.pairs, warmup=args.warmup)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
