"""Offline Node tests for edge/dualvisiond/motion/metrics.js."""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
METRICS_JS = ROOT / "edge/dualvisiond/motion/metrics.js"
BOARD_STATUS_FIXTURE = ROOT / "outputs/board_timing/pre_paired7_status.json"


def _run_node(script: str, payload: object | None = None) -> object:
    node = shutil.which("node")
    assert node is not None, "node is required for offline JS verification"
    runner = f"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync({json.dumps(str(METRICS_JS))}, "utf8");
const sandbox = {{ window: {{}}, console }};
vm.runInNewContext(code, sandbox, {{ filename: "metrics.js" }});
const MotionMetrics = sandbox.window.MotionMetrics;
const input = {json.dumps(payload)};
const out = (() => {{
{script}
}})();
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        [node, "-e", runner],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node execution failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


def _make_points_3d(
    overrides: dict[int, tuple[list[float], int]] | None = None,
    default_source: int = 0,
) -> list[dict[str, object]]:
    base = [
        ([-180.0, -150.0, 620.0], 1),  # P0 left inner canthus
        ([-160.0, -152.0, 624.0], 1),  # P1 left outer canthus
        ([-210.0, -150.0, 620.0], 1),  # P2 right inner canthus
        ([-230.0, -152.0, 624.0], 1),  # P3 right outer canthus
        ([-195.0, -156.0, 608.0], 1),  # P4 nasion
        ([-195.0, -149.0, 602.0], 1),  # P5 nasal bridge midpoint
        ([-195.0, -131.0, 588.0], 1),  # P6 nose tip
    ]
    pts: list[dict[str, object]] = []
    for i in range(25):
        if i < len(base):
            xyz, src = base[i]
            pts.append({"xyz_mm": list(xyz), "source": src if default_source == 1 else default_source})
        else:
            pts.append({"xyz_mm": [0.0, 0.0, 0.0], "source": 0})
    if overrides:
        for idx, (xyz, src) in overrides.items():
            pts[idx] = {"xyz_mm": list(xyz), "source": src}
    return pts


def _make_status(
    *,
    seq: int = 10,
    timestamp_us: int = 1_500_000,
    fps: float = 25.0,
    sync_delta_ms: float = 3.5,
    pose_valid: bool = True,
    yaw: float = 4.2,
    pitch: float = -1.8,
    roll: float = 0.5,
    reproj_valid: bool = True,
    reproj_rmse_px: float = 1.75,
    skull_common_count: int = 7,
    points_3d: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    if points_3d is None:
        points_3d = _make_points_3d(default_source=1)
    return {
        "seq": seq,
        "timestamp_us": timestamp_us,
        "fps": fps,
        "sync_delta_ms": sync_delta_ms,
        "track_state": "LOCKED",
        "head_pose": {
            "valid": pose_valid,
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "roll_deg": roll,
        },
        "points_3d": points_3d,
        "safety": {
            "cutoff_laser": True,
            "skull_common_count": skull_common_count,
            "reproj_valid": reproj_valid,
            "reproj_rmse_px": reproj_rmse_px,
        },
    }


def test_metrics_js_syntax_embed_safety_and_browser_global():
    assert METRICS_JS.is_file(), f"Missing {METRICS_JS}"
    text = METRICS_JS.read_text(encoding="utf-8")
    assert "</script>" not in text.lower()
    assert "http://" not in text and "https://" not in text

    node = shutil.which("node")
    assert node is not None
    check = subprocess.run([node, "--check", str(METRICS_JS)], capture_output=True, text=True)
    assert check.returncode == 0, f"node --check failed:\n{check.stderr}"

    res = _run_node(
        """
        return {
          keys: Object.keys(MotionMetrics).sort(),
          sampleType: typeof MotionMetrics.sample,
          summarizeType: typeof MotionMetrics.summarize
        };
        """
    )
    assert res == {
        "keys": ["sample", "summarize"],
        "sampleType": "function",
        "summarizeType": "function",
    }


def test_sample_happy_path_and_expression_subset_invariance():
    status = _make_status()
    out = _run_node("return MotionMetrics.sample(input);", status)
    assert sorted(out.keys()) == sorted(
        ["x", "y", "z", "yaw", "pitch", "roll", "count", "rms", "skew", "fps", "seq", "t"]
    )
    assert out["x"] == pytest.approx((-180.0 - 160.0 - 210.0 - 230.0) / 4.0)
    assert out["y"] == pytest.approx((-150.0 - 152.0 - 150.0 - 152.0) / 4.0)
    assert out["z"] == pytest.approx((620.0 + 624.0 + 620.0 + 624.0) / 4.0)
    assert out["yaw"] == pytest.approx(4.2)
    assert out["pitch"] == pytest.approx(-1.8)
    assert out["roll"] == pytest.approx(0.5)
    assert out["count"] == 7
    assert out["rms"] == pytest.approx(1.75)
    assert out["skew"] == pytest.approx(3.5)
    assert out["fps"] == pytest.approx(25.0)
    assert out["seq"] == 10
    assert out["t"] == pytest.approx(1500.0)

    # Dropping P4..P6 and shifting mouth/chin P9..P12 must NOT move the fixed P0..P3 proxy.
    mutated = _make_status(
        points_3d=_make_points_3d(
            default_source=1,
            overrides={
                4: ([0.0, 0.0, 0.0], 0),
                5: ([0.0, 0.0, 0.0], 0),
                6: ([0.0, 0.0, 0.0], 0),
                9: ([-170.0, -70.0, 590.0], 1),
                10: ([-220.0, -70.0, 590.0], 1),
                12: ([-195.0, -30.0, 610.0], 1),
            },
        )
    )
    out2 = _run_node("return MotionMetrics.sample(input);", mutated)
    assert (out2["x"], out2["y"], out2["z"]) == (out["x"], out["y"], out["z"])
    assert out2["count"] == 7  # P0..P3 + P9, P10, P12


def test_sample_missing_or_template_filled_reference_returns_null_xyz():
    # Missing P2 (source=0)
    missing_p2 = _make_status(
        points_3d=_make_points_3d(default_source=1, overrides={2: ([0.0, 0.0, 0.0], 0)})
    )
    out_missing = _run_node("return MotionMetrics.sample(input);", missing_p2)
    assert out_missing["x"] is None
    assert out_missing["y"] is None
    assert out_missing["z"] is None
    assert out_missing["count"] == 6

    # Template-filled P3 (source=2) must NOT be accepted as measured reference
    tpl_p3 = _make_status(
        points_3d=_make_points_3d(default_source=1, overrides={3: ([-230.0, -152.0, 624.0], 2)})
    )
    out_tpl = _run_node("return MotionMetrics.sample(input);", tpl_p3)
    assert out_tpl["x"] is None
    assert out_tpl["y"] is None
    assert out_tpl["z"] is None
    assert out_tpl["count"] == 6


def test_sample_invalid_flags_nonfinite_and_malformed_inputs():
    bad = _make_status(
        pose_valid=False,
        yaw=12.0,
        pitch=-5.0,
        roll=3.0,
        reproj_valid=False,
        reproj_rmse_px=0.0,
        sync_delta_ms=-1.0,
        fps=-2.0,
        seq=-1,
        timestamp_us=-100,
    )
    out = _run_node("return MotionMetrics.sample(input);", bad)
    assert out["yaw"] is None and out["pitch"] is None and out["roll"] is None
    assert out["rms"] is None
    assert out["skew"] is None
    assert out["fps"] is None
    assert out["seq"] is None
    assert out["t"] is None

    # Non-finite JS numbers (NaN/Infinity) and null/empty objects must produce all-null safely.
    res = _run_node(
        """
        const empty = MotionMetrics.sample({});
        const nul = MotionMetrics.sample(null);
        const nanCase = MotionMetrics.sample({
          seq: NaN,
          timestamp_us: Infinity,
          fps: NaN,
          sync_delta_ms: Infinity,
          head_pose: { valid: true, yaw_deg: NaN, pitch_deg: Infinity, roll_deg: -Infinity },
          safety: { reproj_valid: true, reproj_rmse_px: NaN, skull_common_count: 5 },
          points_3d: [
            { xyz_mm: [1, 2, NaN], source: 1 },
            { xyz_mm: [1, 2, 3], source: 1 },
            { xyz_mm: [1, 2, 3], source: 1 },
            { xyz_mm: [1, 2, 3], source: 1 }
          ]
        });
        const fallbackCount = MotionMetrics.sample({
          safety: { skull_common_count: 8 }
        });
        return { empty, nul, nanCase, fallbackCount };
        """
    )
    for k, v in res["empty"].items():
        assert v is None, f"empty.{k} should be null"
    for k, v in res["nul"].items():
        assert v is None, f"nul.{k} should be null"
    for k in ("x", "y", "z", "yaw", "pitch", "roll", "rms", "skew", "fps", "seq", "t"):
        assert res["nanCase"][k] is None, f"nanCase.{k} should be null"
    assert res["nanCase"]["count"] == 3
    assert res["fallbackCount"]["count"] == 8


def test_sample_on_recorded_board_status_fixture():
    if not BOARD_STATUS_FIXTURE.is_file():
        pytest.skip("Board status fixture not present")
    payload = json.loads(BOARD_STATUS_FIXTURE.read_text(encoding="utf-8"))
    out = _run_node("return MotionMetrics.sample(input);", payload)
    assert out["seq"] == 7905
    assert out["t"] == pytest.approx(32489652.922)
    assert out["count"] == 9
    assert out["rms"] == pytest.approx(34.45150948)
    assert out["skew"] == pytest.approx(4.864)
    assert out["fps"] == pytest.approx(21.43623768)
    # head_pose.valid is false on this JUMP_REJECT snapshot -> pose must be null
    assert out["yaw"] is None and out["pitch"] is None and out["roll"] is None
    # P0..P3 are all source=1 in this fixture -> valid upper-face proxy
    p03 = [payload["points_3d"][i]["xyz_mm"] for i in range(4)]
    assert out["x"] == pytest.approx(sum(p[0] for p in p03) / 4.0)
    assert out["y"] == pytest.approx(sum(p[1] for p in p03) / 4.0)
    assert out["z"] == pytest.approx(sum(p[2] for p in p03) / 4.0)


def test_summarize_metrics_median_gaps_and_duplicate_seq():
    # Empty & single-sample cases
    res_basic = _run_node(
        """
        return {
          empty: MotionMetrics.summarize([]),
          invalidInput: MotionMetrics.summarize(null),
          one: MotionMetrics.summarize([{ x: 0, y: 0, z: 500, seq: 1, t: 1000 }])
        };
        """
    )
    assert res_basic["empty"] == {"frames": 0, "durationMs": 0, "validPct": 0, "jitterMm": None}
    assert res_basic["invalidInput"] == {"frames": 0, "durationMs": 0, "validPct": 0, "jitterMm": None}
    assert res_basic["one"] == {"frames": 1, "durationMs": 0, "validPct": 100, "jitterMm": None}

    # Odd step count (steps: 3, 5, 1 -> median = 3)
    samples_odd = [
        {"x": 0.0, "y": 0.0, "z": 500.0, "seq": 1, "t": 1000.0},
        {"x": 3.0, "y": 0.0, "z": 500.0, "seq": 2, "t": 1040.0},  # step 3
        {"x": 3.0, "y": 3.0, "z": 504.0, "seq": 3, "t": 1080.0},  # step 5 (3-4-5)
        {"x": 4.0, "y": 3.0, "z": 504.0, "seq": 4, "t": 1120.0},  # step 1
    ]
    out_odd = _run_node("return MotionMetrics.summarize(input);", samples_odd)
    assert out_odd == {
        "frames": 4,
        "durationMs": pytest.approx(120.0),
        "validPct": pytest.approx(100.0),
        "jitterMm": pytest.approx(3.0),
    }

    # Even step count + gap across invalid frame + duplicate seq poll protection:
    # Valid adjacent pairs: (0->1: step 1.0), (1->2: duplicate seq=2 ignored!),
    # (2->3: frame 3 invalid), (3->4: frame 3 invalid), (4->5: step 3.0)
    # Steps = [1.0, 3.0] -> median = 2.0 (99 mm jump across invalid gap is NOT included).
    samples_gap = [
        {"x": 0.0, "y": 0.0, "z": 500.0, "seq": 1, "t": 100.0},
        {"x": 1.0, "y": 0.0, "z": 500.0, "seq": 2, "t": 133.0},
        {"x": 1.0, "y": 0.0, "z": 500.0, "seq": 2, "t": 133.0},  # duplicate poll
        {"x": None, "y": None, "z": None, "seq": 3, "t": 166.0},  # gap
        {"x": 100.0, "y": 0.0, "z": 500.0, "seq": 4, "t": 200.0},
        {"x": 100.0, "y": 3.0, "z": 500.0, "seq": 5, "t": 233.0},
    ]
    out_gap = _run_node("return MotionMetrics.summarize(input);", samples_gap)
    assert out_gap["frames"] == 6
    assert out_gap["durationMs"] == pytest.approx(133.0)
    assert out_gap["validPct"] == pytest.approx((5 / 6) * 100.0)
    assert out_gap["jitterMm"] == pytest.approx(2.0)

    # Valid frames separated by invalid frame -> no adjacent valid pair -> jitterMm = null
    samples_no_adj = [
        {"x": 0.0, "y": 0.0, "z": 500.0, "seq": 1, "t": 10.0},
        {"x": None, "y": None, "z": None, "seq": 2, "t": 40.0},
        {"x": 5.0, "y": 0.0, "z": 500.0, "seq": 3, "t": 70.0},
    ]
    out_no_adj = _run_node("return MotionMetrics.summarize(input);", samples_no_adj)
    assert out_no_adj["jitterMm"] is None
    assert out_no_adj["durationMs"] == pytest.approx(60.0)
    assert out_no_adj["validPct"] == pytest.approx((2 / 3) * 100.0)

    # Missing or non-monotonic timestamps -> durationMs = null; backward step skipped
    samples_bad_time = [
        {"x": 0.0, "y": 0.0, "z": 500.0, "seq": None, "t": 100.0},
        {"x": 2.0, "y": 0.0, "z": 500.0, "seq": None, "t": 200.0},
        {"x": 10.0, "y": 0.0, "z": 500.0, "seq": None, "t": 150.0},
    ]
    out_bad_time = _run_node("return MotionMetrics.summarize(input);", samples_bad_time)
    assert out_bad_time["durationMs"] is None
    assert out_bad_time["jitterMm"] == pytest.approx(2.0)

    samples_no_time = [
        {"x": 0.0, "y": 0.0, "z": 500.0, "seq": 1, "t": None},
        {"x": 3.0, "y": 4.0, "z": 500.0, "seq": 2, "t": None},
    ]
    out_no_time = _run_node("return MotionMetrics.summarize(input);", samples_no_time)
    assert out_no_time["durationMs"] is None
    assert out_no_time["jitterMm"] == pytest.approx(5.0)


def test_end_to_end_sample_to_summarize_pipeline():
    statuses = []
    shifts = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 2.0, 0.0),
        (1.0, 2.0, 4.0),
    ]
    for i, (dx, dy, dz) in enumerate(shifts):
        pts = _make_points_3d(default_source=1)
        for p in pts[:7]:
            xyz = p["xyz_mm"]
            assert isinstance(xyz, list)
            xyz[0] += dx
            xyz[1] += dy
            xyz[2] += dz
        statuses.append(
            _make_status(seq=100 + i, timestamp_us=(10_000 + i * 33) * 1000, points_3d=pts)
        )
    res = _run_node(
        """
        const samples = input.map(MotionMetrics.sample);
        return { samples, summary: MotionMetrics.summarize(samples) };
        """,
        statuses,
    )
    assert len(res["samples"]) == 4
    # Steps between frames: 1.0, 2.0, 4.0 -> median = 2.0 mm
    assert res["summary"]["frames"] == 4
    assert res["summary"]["durationMs"] == pytest.approx(99.0)
    assert res["summary"]["validPct"] == pytest.approx(100.0)
    assert res["summary"]["jitterMm"] == pytest.approx(2.0)
    assert math.isclose(res["samples"][3]["z"] - res["samples"][0]["z"], 4.0, abs_tol=1e-9)
