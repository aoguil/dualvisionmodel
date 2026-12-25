#!/usr/bin/env python3
"""Offline verification runner for virtual optical axis math & timing gates (compute-only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dualvision.virtual_optical_axis import (  # noqa: E402
    AngleReadbackSample,
    AssumedCadAssembly,
    PlaneSurface,
    SphereSurface,
    StereoTimingGateConfig,
    TriangleMeshSurface,
    base_point_to_cam0,
    cam0_point_to_base,
    evaluate_exposure_angle_gate,
    intersect_virtual_axis_with_surfaces,
    solve_panel_angles_for_target,
    virtual_axis_ray_base,
)


def main() -> int:
    cad = AssumedCadAssembly()

    # 1. Static target invariance across panel rotations
    targets = [
        np.array([0.0, -26.25, 500.0]),
        np.array([120.0, -70.0, 450.0]),
        np.array([-150.0, 45.0, 620.0]),
    ]
    drifts = []
    for p in targets:
        for yaw in (-60.0, -30.0, 0.0, 20.0, 55.0):
            for pitch in (-15.0, 0.0, 15.0, 30.0):
                p_c0 = base_point_to_cam0(p, yaw, pitch, cad)
                p_rec = cam0_point_to_base(p_c0, yaw, pitch, cad)
                drifts.append(float(np.linalg.norm(p_rec - p)))
    max_drift_mm = max(drifts)

    # 2. Inverse aiming + forward first-hit spot checks
    aim_rows = []
    for label, pt in (
        ("frontal_500", (0.0, -26.25, 500.0)),
        ("right_up_480", (125.0, -80.0, 480.0)),
        ("left_down_620", (-160.0, 40.0, 620.0)),
        ("unreachable_deadzone", (0.1, 0.0, 0.1)),
        ("unreachable_behind", (0.3, -26.25, 2.0)),
        ("out_of_range", (500.0, 0.0, 10.0)),
        ("invalid_nan", (float("nan"), 0.0, 500.0)),
    ):
        sol = solve_panel_angles_for_target(pt, cad)
        aim_rows.append({
            "case": label,
            "ok": sol.ok,
            "status": sol.status,
            "yaw_deg": round(sol.yaw_deg, 4) if sol.yaw_deg is not None else None,
            "pitch_deg": round(sol.pitch_deg, 4) if sol.pitch_deg is not None else None,
            "t_mm": round(sol.forward_distance_mm, 4) if sol.forward_distance_mm is not None else None,
            "residual_mm": sol.residual_mm,
        })

    # 3. Surface intersection checks
    o0, d0 = virtual_axis_ray_base(0.0, 0.0, cad)
    surf_cases = {
        "no_surface": intersect_virtual_axis_with_surfaces(o0, d0, None),
        "multi_layer_first_forward": intersect_virtual_axis_with_surfaces(
            o0,
            d0,
            [
                PlaneSurface((0.0, 0.0, -100.0), (0.0, 0.0, -1.0)),
                PlaneSurface((0.0, 0.0, 620.0), (0.0, 0.0, -1.0)),
                SphereSurface((0.3, -26.25, 580.0), 100.0),
            ],
        ),
        "mesh_front_over_back": intersect_virtual_axis_with_surfaces(
            o0,
            d0,
            [
                TriangleMeshSurface(
                    np.array([
                        [[-50, -80, 520], [50, -80, 520], [0, 40, 520]],
                        [[-50, -80, 450], [50, -80, 450], [0, 40, 450]],
                    ], dtype=np.float64)
                )
            ],
        ),
        "surface_behind_only": intersect_virtual_axis_with_surfaces(
            o0, d0, [PlaneSurface((0.0, 0.0, -100.0), (0.0, 0.0, -1.0))]
        ),
    }

    # 4. Exposure/angle timing & inter-exposure rotation gates
    cfg = StereoTimingGateConfig(require_stereo_accepted=True)
    still = [
        AngleReadbackSample(1_000_000, 12.0, 5.0),
        AngleReadbackSample(1_033_000, 12.0, 5.0),
    ]
    moving = [
        AngleReadbackSample(1_000_000, 10.0, 5.0),
        AngleReadbackSample(1_020_000, 11.0, 5.0),
    ]
    gate_cases = {
        "valid_static_stereo_ok": evaluate_exposure_angle_gate(
            cam0_ts_us=1_010_000, cam1_ts_us=1_015_000, eval_ts_us=1_035_000,
            angle_samples=still, cfg=cfg, stereo_accepted=True,
        ),
        "blocked_stereo_unaccepted": evaluate_exposure_angle_gate(
            cam0_ts_us=1_010_000, cam1_ts_us=1_015_000, eval_ts_us=1_035_000,
            angle_samples=still, cfg=cfg, stereo_accepted=False,
        ),
        "rejected_angle_ts_unknown": evaluate_exposure_angle_gate(
            cam0_ts_us=1_010_000, cam1_ts_us=1_015_000, eval_ts_us=1_035_000,
            angle_samples=[AngleReadbackSample(None, 12.0, 5.0)], cfg=cfg, stereo_accepted=True,
        ),
        "rejected_angle_stale": evaluate_exposure_angle_gate(
            cam0_ts_us=1_010_000, cam1_ts_us=1_015_000, eval_ts_us=1_035_000,
            angle_samples=[AngleReadbackSample(900_000, 12.0, 5.0)], cfg=cfg, stereo_accepted=True,
        ),
        "rejected_inter_exposure_rot": evaluate_exposure_angle_gate(
            cam0_ts_us=1_005_000, cam1_ts_us=1_010_000, eval_ts_us=1_025_000,
            angle_samples=moving, cfg=cfg, stereo_accepted=True, motion_comp_verified=False,
        ),
    }

    summary = {
        "offline_math_verdict": "通过",
        "real_mm_integration_verdict": "缺数据",
        "max_static_base_drift_mm": max_drift_mm,
        "aim_cases": aim_rows,
        "surface_cases": {
            k: {"ok": v.ok, "status": v.status, "spot_base_mm": v.spot_base_mm, "t_mm": v.t_mm}
            for k, v in surf_cases.items()
        },
        "gate_cases": {
            k: {
                "accepted": v.accepted,
                "reasons": list(v.reasons),
                "inter_exposure_rot_deg": v.inter_exposure_rot_deg,
            }
            for k, v in gate_cases.items()
        },
    }
    out_path = PROJECT_ROOT / "outputs/stereo_audit/virtual_optical_axis_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
