"""Offline unit tests for virtual optical axis kinematics, aiming, ray-surface spot, and timing gates."""
from __future__ import annotations

import math

import numpy as np
import pytest

from dualvision.virtual_optical_axis import (
    AngleReadbackSample,
    AssumedCadAssembly,
    PlaneSurface,
    SphereSurface,
    StereoTimingGateConfig,
    TriangleMeshSurface,
    base_point_to_cam0,
    cam0_point_to_base,
    estimate_face_surface_virtual_spot,
    evaluate_exposure_angle_gate,
    intersect_virtual_axis_with_surfaces,
    panel_rotation_base_from_panel,
    solve_panel_angles_for_target,
    v56_head_cad_assembly,
    virtual_axis_ray_base,
    virtual_axis_ray_cam0,
)


def _cad_with_tilted_cam0() -> AssumedCadAssembly:
    # Small realistic mounting roll/pitch/yaw between cam0 and panel frame H
    a, b, c = math.radians(1.2), math.radians(-0.8), math.radians(0.5)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    R = tuple(tuple(float(v) for v in row) for row in (Rz @ Ry @ Rx))
    return AssumedCadAssembly(
        pivot_in_base_mm=(0.0, 0.0, 0.0),
        cam0_in_panel_mm=(27.5, -12.0, 2.7),
        cam0_rot_panel_from_cam0=R,
        emitter_origin_panel_mm=(0.3, -26.25, 6.0),
        emitter_dir_panel=(0.0, 0.0, 1.0),
    )


def test_static_target_zero_drift_under_panel_rotation():
    cad = _cad_with_tilted_cam0()
    static_targets = [
        np.array([0.0, 0.0, 500.0]),
        np.array([120.0, -65.0, 420.0]),
        np.array([-180.0, 85.0, 680.0]),
    ]
    max_drift = 0.0
    for target_b in static_targets:
        for yaw in (-60.0, -25.0, 0.0, 18.5, 55.0):
            for pitch in (-15.0, 0.0, 12.0, 30.0):
                p_cam0 = base_point_to_cam0(target_b, yaw, pitch, cad)
                recovered_b = cam0_point_to_base(p_cam0, yaw, pitch, cad)
                drift = float(np.linalg.norm(recovered_b - target_b))
                max_drift = max(max_drift, drift)
    assert max_drift < 1e-9

    # Negative control: mismatched angle during rotation creates large base-frame drift
    target_b = np.array([0.0, 0.0, 550.0])
    p_cam0_at_10 = base_point_to_cam0(target_b, 10.0, 0.0, cad)
    wrong_b = cam0_point_to_base(p_cam0_at_10, 8.0, 0.0, cad)  # 2 deg stale angle
    assert float(np.linalg.norm(wrong_b - target_b)) > 15.0


@pytest.mark.parametrize(
    "target",
    [
        (0.0, -26.25, 500.0),
        (125.0, -80.0, 480.0),
        (-160.0, 40.0, 620.0),
        (280.0, -140.0, 450.0),
    ],
)
def test_inverse_aim_passes_through_known_3d_target(target):
    cad = _cad_with_tilted_cam0()
    sol = solve_panel_angles_for_target(target, cad)
    assert sol.ok and sol.status == "OK"
    assert sol.yaw_deg is not None and sol.pitch_deg is not None
    assert sol.forward_distance_mm is not None and sol.forward_distance_mm > 0.0
    assert sol.residual_mm is not None and sol.residual_mm < 1e-8

    origin_b, dir_b = virtual_axis_ray_base(sol.yaw_deg, sol.pitch_deg, cad)
    point_on_ray = origin_b + sol.forward_distance_mm * dir_b
    np.testing.assert_allclose(point_on_ray, target, atol=1e-8)


def test_inverse_aim_rejects_unreachable_out_of_range_and_invalid():
    cad = _cad_with_tilted_cam0()
    # Non-finite input
    assert solve_panel_angles_for_target((float("nan"), 0.0, 500.0), cad).status == "INVALID_DATA"
    # Inside emitter lever-arm deadzone near pivot
    assert solve_panel_angles_for_target((0.1, 0.0, 0.1), cad).status == "UNREACHABLE_DEADZONE"
    # Behind emitter aperture along forward axis (distance < oz=6mm)
    assert solve_panel_angles_for_target((0.3, -26.25, 2.0), cad).status == "UNREACHABLE_BEHIND"
    # Beyond travel limit (yaw ~ 90 deg > 80 deg)
    sol_oor = solve_panel_angles_for_target((500.0, 0.0, 10.0), cad)
    assert not sol_oor.ok and sol_oor.status == "OUT_OF_RANGE"


def test_surface_intersection_first_forward_hit_and_no_surface_rejection():
    cad = _cad_with_tilted_cam0()
    origin_b, dir_b = virtual_axis_ray_base(0.0, 0.0, cad)

    # 1. No surface provided -> MUST NOT report a spot
    r_none = intersect_virtual_axis_with_surfaces(origin_b, dir_b, None)
    assert not r_none.ok and r_none.status == "NO_SURFACE" and r_none.spot_base_mm is None
    r_empty = intersect_virtual_axis_with_surfaces(origin_b, dir_b, [])
    assert not r_empty.ok and r_empty.status == "NO_SURFACE" and r_empty.spot_base_mm is None

    # 2. Multi-layer surfaces: behind (-100), far (+620), near (+480) -> MUST pick +480
    behind = PlaneSurface(point_mm=(0.0, 0.0, -100.0), normal=(0.0, 0.0, -1.0))
    far_plane = PlaneSurface(point_mm=(0.0, 0.0, 620.0), normal=(0.0, 0.0, -1.0))
    near_sphere = SphereSurface(center_mm=(0.3, -26.25, 580.0), radius_mm=100.0)  # front at z=480
    r_hit = intersect_virtual_axis_with_surfaces(origin_b, dir_b, [behind, far_plane, near_sphere])
    assert r_hit.ok and r_hit.status == "OK" and r_hit.surface_index == 2
    assert r_hit.spot_base_mm is not None
    np.testing.assert_allclose(r_hit.spot_base_mm, (0.3, -26.25, 480.0), atol=1e-6)
    assert r_hit.t_mm == pytest.approx(474.0, abs=1e-6)  # 480 - oz(6)

    # 3. Triangle mesh with two overlapping faces (z=450 front, z=520 back)
    tri_back = np.array([[-50, -80, 520], [50, -80, 520], [0, 40, 520]], dtype=np.float64)
    tri_front = np.array([[-50, -80, 450], [50, -80, 450], [0, 40, 450]], dtype=np.float64)
    mesh = TriangleMeshSurface(triangles_mm=np.stack([tri_back, tri_front]))
    r_mesh = intersect_virtual_axis_with_surfaces(origin_b, dir_b, [mesh])
    assert r_mesh.ok and r_mesh.spot_base_mm is not None
    np.testing.assert_allclose(r_mesh.spot_base_mm, (0.3, -26.25, 450.0), atol=1e-6)

    # 4. Ray misses bounded surface or surface only behind emitter -> NO_INTERSECTION
    r_behind = intersect_virtual_axis_with_surfaces(origin_b, dir_b, [behind])
    assert not r_behind.ok and r_behind.status == "NO_INTERSECTION" and r_behind.spot_base_mm is None
    off_sphere = SphereSurface(center_mm=(400.0, 0.0, 500.0), radius_mm=30.0)
    r_miss = intersect_virtual_axis_with_surfaces(origin_b, dir_b, [off_sphere])
    assert not r_miss.ok and r_miss.status == "NO_INTERSECTION" and r_miss.spot_base_mm is None


def test_exposure_angle_gate_fail_closed_rules():
    cfg = StereoTimingGateConfig(
        max_pair_skew_us=20_000,
        max_frame_age_us=80_000,
        max_angle_mismatch_us=20_000,
        max_angle_age_us=70_000,
        max_inter_exposure_rot_deg=0.05,
        require_stereo_accepted=True,
    )
    still_samples = [
        AngleReadbackSample(timestamp_us=1_000_000, yaw_deg=12.0, pitch_deg=5.0),
        AngleReadbackSample(timestamp_us=1_033_000, yaw_deg=12.0, pitch_deg=5.0),
    ]

    # 1. Valid synchronized static frame with accepted stereo -> ACCEPTED
    ok = evaluate_exposure_angle_gate(
        cam0_ts_us=1_010_000,
        cam1_ts_us=1_015_000,
        eval_ts_us=1_035_000,
        angle_samples=still_samples,
        cfg=cfg,
        stereo_accepted=True,
    )
    assert ok.accepted and ok.reasons == ()
    assert ok.inter_exposure_rot_deg == pytest.approx(0.0)

    # 2. Stereo independent acceptance NOT passed -> REJECTED
    no_stereo = evaluate_exposure_angle_gate(
        cam0_ts_us=1_010_000,
        cam1_ts_us=1_015_000,
        eval_ts_us=1_035_000,
        angle_samples=still_samples,
        cfg=cfg,
        stereo_accepted=False,
    )
    assert not no_stereo.accepted and "STEREO_NOT_ACCEPTED" in no_stereo.reasons

    # 3. Unknown angle timestamp -> REJECTED
    no_ts = evaluate_exposure_angle_gate(
        cam0_ts_us=1_010_000,
        cam1_ts_us=1_015_000,
        eval_ts_us=1_035_000,
        angle_samples=[AngleReadbackSample(timestamp_us=None, yaw_deg=12.0, pitch_deg=5.0)],
        cfg=cfg,
        stereo_accepted=True,
    )
    assert not no_ts.accepted and "ANGLE_TIMESTAMP_UNKNOWN" in no_ts.reasons

    # 4. Stale / mismatched angle sample -> REJECTED
    stale = evaluate_exposure_angle_gate(
        cam0_ts_us=1_010_000,
        cam1_ts_us=1_015_000,
        eval_ts_us=1_035_000,
        angle_samples=[AngleReadbackSample(timestamp_us=900_000, yaw_deg=12.0, pitch_deg=5.0)],
        cfg=cfg,
        stereo_accepted=True,
    )
    assert not stale.accepted and "ANGLE_STALE" in stale.reasons and "ANGLE_TIME_MISMATCH" in stale.reasons

    # 5. Non-negligible panel rotation between cam0 and cam1 exposure without verified compensation -> REJECTED
    moving_samples = [
        AngleReadbackSample(timestamp_us=1_000_000, yaw_deg=10.0, pitch_deg=5.0),
        AngleReadbackSample(timestamp_us=1_020_000, yaw_deg=11.0, pitch_deg=5.0),  # 50 deg/s -> 0.25 deg in 5ms
    ]
    rot_rej = evaluate_exposure_angle_gate(
        cam0_ts_us=1_005_000,
        cam1_ts_us=1_010_000,
        eval_ts_us=1_025_000,
        angle_samples=moving_samples,
        cfg=cfg,
        stereo_accepted=True,
        motion_comp_verified=False,
    )
    assert not rot_rej.accepted and "INTER_EXPOSURE_ROTATION_UNCOMPENSATED" in rot_rej.reasons
    assert rot_rej.inter_exposure_rot_deg == pytest.approx(0.25, abs=1e-6)


def test_pitch_sign_convention_and_v56_cad_preset():
    # In (+X right, +Y down, +Z forward), positive yaw -> +X (right), positive pitch -> -Y (up)
    R_yaw = panel_rotation_base_from_panel(15.0, 0.0)
    z_yaw = R_yaw @ np.array([0.0, 0.0, 1.0])
    assert z_yaw[0] > 0.2 and abs(z_yaw[1]) < 1e-12

    R_pitch = panel_rotation_base_from_panel(0.0, 15.0)
    z_pitch = R_pitch @ np.array([0.0, 0.0, 1.0])
    assert z_pitch[1] < -0.2 and abs(z_pitch[0]) < 1e-12

    cad = v56_head_cad_assembly()
    cad.validate()
    assert cad.pivot_in_base_mm == (0.0, -124.0, 0.0)
    # Target 150 mm above pivot (y = -274) and 500 mm forward -> requires positive pitch (tilt up)
    sol = solve_panel_angles_for_target((0.3, -274.0, 500.0), cad)
    assert sol.ok and sol.pitch_deg is not None and sol.pitch_deg > 10.0
    assert sol.residual_mm is not None and sol.residual_mm < 1e-6


def test_face_surface_virtual_spot_hit_and_miss():
    cad = v56_head_cad_assembly()
    origin_c0, dir_c0 = virtual_axis_ray_cam0(cad)
    np.testing.assert_allclose(origin_c0, (27.5, 3.1, -2.4), atol=1e-6)
    np.testing.assert_allclose(dir_c0, (0.0, 0.0, 1.0), atol=1e-6)

    # Synthetic 25-point face centered right on the ray x=27.5, y=3.1 at z=520 mm
    pts = [[0.0, 0.0, 0.0] for _ in range(25)]
    pts[6] = [27.5, -12.0, 510.0]   # P6 nose tip
    pts[7] = [5.0, -5.0, 520.0]     # P7 left alar
    pts[8] = [50.0, -5.0, 520.0]    # P8 right alar
    pts[11] = [27.5, 10.0, 518.0]   # P11 upper lip
    pts[9] = [0.0, 18.0, 525.0]     # P9 left mouth corner
    pts[10] = [55.0, 18.0, 525.0]   # P10 right mouth corner
    pts[12] = [27.5, 55.0, 522.0]   # P12 chin tip

    hit = estimate_face_surface_virtual_spot(pts, cad, act_yaw_deg=10.0, act_pitch_deg=5.0)
    assert hit.ok and hit.status == "OK"
    assert hit.spot_cam0_mm is not None and hit.spot_base_mm is not None

    # Also accept dualvisiond /api/status dict schema: {"xyz_mm": [...], "source": 1}
    pts_dict = [{"xyz_mm": p, "source": 1 if p[2] > 0 else 0} for p in pts]
    hit_dict = estimate_face_surface_virtual_spot(pts_dict, cad)
    assert hit_dict.ok and hit_dict.spot_cam0_mm is not None
    np.testing.assert_allclose(hit_dict.spot_cam0_mm, hit.spot_cam0_mm, atol=1e-9)

    # Single-vertex dropout (drop P11 so canonical triangles covering y=3.1 disappear) -> Delaunay bridges cleanly
    pts_drop = [dict(p) for p in pts_dict]
    pts_drop[11] = {"xyz_mm": [0.0, 0.0, 0.0], "source": 0}
    hit_del = estimate_face_surface_virtual_spot(pts_drop, cad)
    assert hit_del.ok and hit_del.mesh_mode == "delaunay_fallback"
    assert hit_del.spot_cam0_mm is not None and 505.0 <= hit_del.spot_cam0_mm[2] <= 530.0
    assert abs(hit.spot_cam0_mm[0] - 27.5) < 1e-6
    assert abs(hit.spot_cam0_mm[1] - 3.1) < 1e-6
    assert 510.0 <= hit.spot_cam0_mm[2] <= 520.0
    assert hit.hit_triangle_indices in ((6, 7, 11), (6, 8, 11))
    assert hit.dist_to_p12_mm is not None and hit.dist_to_p6_mm is not None

    # Shift face far off-axis -> NO_INTERSECTION (never fabricate a spot)
    pts_off = [[p[0] + 300.0, p[1], p[2]] if p[2] > 0 else [0.0, 0.0, 0.0] for p in pts]
    miss = estimate_face_surface_virtual_spot(pts_off, cad)
    assert not miss.ok and miss.status == "NO_INTERSECTION" and miss.spot_cam0_mm is None

    # Empty points -> NO_SURFACE
    empty = estimate_face_surface_virtual_spot([[0.0, 0.0, 0.0]] * 25, cad)
    assert not empty.ok and empty.status == "NO_SURFACE" and empty.spot_cam0_mm is None
