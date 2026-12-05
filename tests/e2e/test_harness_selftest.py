"""E2E Test Harness Self-Tests (ALWAYS runs, even with DUALVISION_E2E_HARNESS_ONLY=1).

Validates fixture determinism, asymmetric sc530ai+gc2093 rendering, raw Bayer
BG10/RG10 buffers, negative fixture generation, and positive/negative oracle
discrimination. Runnable via both `pytest` and standalone `python3`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

# Support running directly via `/usr/bin/python3 tests/e2e/test_harness_selftest.py`
# even if site-packages contains an unrelated `tests` package shadowing namespace `tests`.
_THIS_FILE = Path(__file__).resolve()
_E2E_DIR = _THIS_FILE.parent
_PROJECT_ROOT = _E2E_DIR.parents[1]
if __package__ in (None, ""):
    if str(_E2E_DIR.parent) not in sys.path:
        sys.path.insert(0, str(_E2E_DIR.parent))
    from e2e.fixtures.canonical_assets_e2e import CANONICAL_MM, MODEL5, PNP_IDX, TESSELATION  # type: ignore
    from e2e.fixtures.negative_cases import (  # type: ignore
        create_reference_output_bundle,
        generate_blank_no_face_pair,
        generate_corrupt_bayer_buffer,
        generate_malformed_calib_json,
        generate_single_view_face_pair,
        generate_unsynced_pair,
        plant_bundle_defect,
    )
    from e2e.fixtures.stereo_rig import (  # type: ignore
        HeadScenarioSpec,
        RigSpec,
        encode_raw_bayer_pair,
        generate_calibration_sequence,
        generate_head_sequence,
    )
    from e2e.oracles.facetracking_oracle import (  # type: ignore
        evaluate_gimbal_eye_safety_oracle,
        snapshot_facetracking_state,
        verify_facetracking_unmodified,
    )
    from e2e.oracles.geometry_oracle import (  # type: ignore
        validate_canonical_signs_and_bounds,
        validate_metric_scale_recovery,
        validate_normals_areas_model5,
        validate_pose_and_angles,
    )
    from e2e.oracles.schema_oracle import (  # type: ignore
        validate_head_model_json,
        validate_landmarks_npz,
        validate_output_bundle,
        validate_ply_mesh,
    )
else:
    from .fixtures.canonical_assets_e2e import CANONICAL_MM, MODEL5, PNP_IDX, TESSELATION
    from .fixtures.negative_cases import (
        create_reference_output_bundle,
        generate_blank_no_face_pair,
        generate_corrupt_bayer_buffer,
        generate_malformed_calib_json,
        generate_single_view_face_pair,
        generate_unsynced_pair,
        plant_bundle_defect,
    )
    from .fixtures.stereo_rig import (
        HeadScenarioSpec,
        RigSpec,
        encode_raw_bayer_pair,
        generate_calibration_sequence,
        generate_head_sequence,
    )
    from .oracles.facetracking_oracle import (
        evaluate_gimbal_eye_safety_oracle,
        snapshot_facetracking_state,
        verify_facetracking_unmodified,
    )
    from .oracles.geometry_oracle import (
        validate_canonical_signs_and_bounds,
        validate_metric_scale_recovery,
        validate_normals_areas_model5,
        validate_pose_and_angles,
    )
    from .oracles.schema_oracle import (
        validate_head_model_json,
        validate_landmarks_npz,
        validate_output_bundle,
        validate_ply_mesh,
    )


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _work_tmp_dir() -> Path:
    base = Path("/Users/aog/.gemini/antigravity-cli/scratch/teamwork_tmp/e2e_selftest")
    try:
        base.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=str(base)))
    except OSError:
        return Path(tempfile.mkdtemp(dir=str(_E2E_DIR)))


class TestE2EHarnessSelfTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = _work_tmp_dir()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_canonical_assets_embedded_accurately(self) -> None:
        self.assertEqual(CANONICAL_MM.shape, (468, 3))
        self.assertEqual(CANONICAL_MM.dtype, np.float32)
        self.assertEqual(TESSELATION.shape, (2556, 2))
        self.assertEqual(TESSELATION.dtype, np.uint16)
        self.assertEqual(PNP_IDX.shape, (32,))
        self.assertEqual(MODEL5.shape, (5, 3))
        validate_canonical_signs_and_bounds(CANONICAL_MM)
        self.assertAlmostEqual(float(np.linalg.norm(CANONICAL_MM[33] - CANONICAL_MM[263])), 86.6, delta=0.05)

    def test_calib_and_head_fixture_determinism_and_asymmetric_dims(self) -> None:
        rig = RigSpec()
        cal_a = self.tmp / "cal_a"
        cal_b = self.tmp / "cal_b"
        generate_calibration_sequence(cal_a, self.tmp / "gt_cal_a.json", rig=rig, count=2, seed=7)
        generate_calibration_sequence(cal_b, self.tmp / "gt_cal_b.json", rig=rig, count=2, seed=7)

        self.assertEqual(_sha256(cal_a / "cam0_calib_0000.png"), _sha256(cal_b / "cam0_calib_0000.png"))
        self.assertEqual(_sha256(cal_a / "cam1_calib_0000.png"), _sha256(cal_b / "cam1_calib_0000.png"))
        self.assertEqual(_sha256(cal_a / "manifest.json"), _sha256(cal_b / "manifest.json"))

        with Image.open(cal_a / "cam0_calib_0000.png") as im0:
            self.assertEqual(im0.size, (2880, 1616))
        with Image.open(cal_a / "cam1_calib_0000.png") as im1:
            self.assertEqual(im1.size, (1920, 1080))

        # Private GT separated from public manifest directory
        self.assertFalse((cal_a / "ground_truth.json").exists())
        self.assertTrue((self.tmp / "gt_cal_a.json").is_file())

        # Head fixture determinism + raw BG10/RG10 encoding
        h_a = self.tmp / "head_a"
        h_b = self.tmp / "head_b"
        spec = HeadScenarioSpec(name="narrow_74mm", eye_span_mm=74.0, seed=55)
        generate_head_sequence(h_a, self.tmp / "gt_head_a.json", spec=spec, rig=rig, count=1)
        generate_head_sequence(h_b, self.tmp / "gt_head_b.json", spec=spec, rig=rig, count=1)
        self.assertEqual(_sha256(h_a / "cam0_head_0000.png"), _sha256(h_b / "cam0_head_0000.png"))

        bgr0 = np.asarray(Image.open(h_a / "cam0_head_0000.png"))[:, :, ::-1]
        bgr1 = np.asarray(Image.open(h_a / "cam1_head_0000.png"))[:, :, ::-1]
        raw = encode_raw_bayer_pair(bgr0, bgr1)
        self.assertEqual(len(raw["cam0_bg10_bytes"]), 2880 * 1616 * 10 // 8)
        self.assertEqual(len(raw["cam1_rg10_bytes"]), 1920 * 1080 * 10 // 8)
        self.assertEqual((raw["cam0_hflip"], raw["cam0_vflip"]), (1, 1))
        self.assertEqual((raw["cam1_hflip"], raw["cam1_vflip"]), (0, 0))

    def test_negative_fixtures_are_well_formed_adversarial_inputs(self) -> None:
        unsynced = generate_unsynced_pair(self.tmp / "unsynced", delta_ms=25.0)
        manifest = json.loads((unsynced / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreater(manifest["pairs"][0]["sync_delta_ms"], 17.0)

        bad_json = generate_malformed_calib_json(self.tmp / "bad.json")
        with self.assertRaises(json.JSONDecodeError):
            json.loads(bad_json.read_text(encoding="utf-8"))

        blank_dir = generate_blank_no_face_pair(self.tmp / "blank")
        self.assertEqual(np.asarray(Image.open(blank_dir / "cam0_blank_0000.png")).max(), 0)

        single_dir = generate_single_view_face_pair(self.tmp / "single")
        self.assertGreater(np.asarray(Image.open(single_dir / "cam0_head_0000.png")).max(), 100)
        self.assertEqual(np.asarray(Image.open(single_dir / "cam1_head_0000.png")).max(), 0)

        corrupt_bayer = generate_corrupt_bayer_buffer()
        self.assertNotEqual(len(corrupt_bayer), 2880 * 1616 * 10 // 8)

    def test_oracles_accept_valid_bundles_across_scales(self) -> None:
        rig = RigSpec()
        for span in (74.0, 86.6, 98.0):
            bdir = self.tmp / f"valid_{span:.0f}"
            spec = HeadScenarioSpec(name=f"s_{span:.0f}", eye_span_mm=span, t_cam0_mm=(-15.0, 0.0, 490.0))
            create_reference_output_bundle(bdir, spec=spec)
            res = validate_output_bundle(bdir)
            npz = res["npz"]
            doc = res["json"]
            validate_canonical_signs_and_bounds(npz["canonical_mm"])
            validate_metric_scale_recovery(npz["canonical_mm"], gt_eye_span_mm=span, tol_mm=0.2)
            validate_pose_and_angles(
                npz["canonical_mm"],
                npz["vertices_cam_mm"],
                doc["pose"]["R"],
                doc["pose"]["t_mm"],
                angles_deg=doc["pose"]["angles_deg"],
                euler_deg=doc["pose"]["euler_deg"],
            )
            validate_normals_areas_model5(
                npz["canonical_mm"], npz["normals"], npz["area_mm2"], npz["model5_mm"]
            )
            # gimbal_aim eye safety oracle: mouth poi=13 OK, eye 33 STOP
            safe_mouth = evaluate_gimbal_eye_safety_oracle(
                npz["canonical_mm"], doc["pose"]["R"], doc["pose"]["t_mm"], rig.K0, target_idx=13
            )
            self.assertIn(safe_mouth["level"], ("OK", "WARN"))
            self.assertGreater(safe_mouth["min_edge_cm"], 1.0)
            safe_eye = evaluate_gimbal_eye_safety_oracle(
                npz["canonical_mm"], doc["pose"]["R"], doc["pose"]["t_mm"], rig.K0, target_idx=33
            )
            self.assertEqual(safe_eye["level"], "STOP")

        # Oblique bundle (yaw=30, pitch=-10, bear=+10 deg)
        b_obl = self.tmp / "valid_obl30"
        spec_obl = HeadScenarioSpec(
            name="obl_30",
            eye_span_mm=86.6,
            yaw_deg=30.0,
            pitch_deg=-10.0,
            roll_deg=0.0,
            t_cam0_mm=(88.2, 0.0, 500.0),
        )
        create_reference_output_bundle(b_obl, spec=spec_obl)
        res_obl = validate_output_bundle(b_obl)
        npz_obl = res_obl["npz"]
        doc_obl = res_obl["json"]
        validate_canonical_signs_and_bounds(npz_obl["canonical_mm"])
        validate_pose_and_angles(
            npz_obl["canonical_mm"],
            npz_obl["vertices_cam_mm"],
            doc_obl["pose"]["R"],
            doc_obl["pose"]["t_mm"],
            angles_deg=doc_obl["pose"]["angles_deg"],
            euler_deg=doc_obl["pose"]["euler_deg"],
        )
        validate_normals_areas_model5(
            npz_obl["canonical_mm"], npz_obl["normals"], npz_obl["area_mm2"], npz_obl["model5_mm"]
        )
        self.assertGreater(float(doc_obl["pose"]["angles_deg"]["off"]), 25.0)
        self.assertGreater(float(doc_obl["pose"]["angles_deg"]["bear"]), 8.0)

    def test_oracles_reject_every_planted_contract_violation(self) -> None:
        # 1. JSON defects
        for defect in ("wrong_schema_version", "missing_pose_key", "malformed_json"):
            bdir = self.tmp / f"def_{defect}"
            create_reference_output_bundle(bdir)
            plant_bundle_defect(bdir, defect)
            with self.assertRaises((AssertionError, json.JSONDecodeError), msg=f"Failed to reject {defect}"):
                validate_head_model_json(bdir / "head_model.json")

        # 2. Geometry sign/origin/scale defects
        for defect in ("swapped_x_axis", "nonzero_nose_origin", "impossible_eyespan_250mm", "swapped_mouth_corners_61_291"):
            bdir = self.tmp / f"def_{defect}"
            create_reference_output_bundle(bdir)
            plant_bundle_defect(bdir, defect)
            npz = validate_landmarks_npz(bdir / "head_landmarks_468.npz")
            with self.assertRaises(AssertionError, msg=f"Failed to reject {defect}"):
                validate_canonical_signs_and_bounds(npz["canonical_mm"])

        # 3. Forced 86.6mm scale clamping on a 74mm GT subject must be rejected
        b74 = self.tmp / "def_forced_86mm"
        create_reference_output_bundle(b74, spec=HeadScenarioSpec(name="forced_86", eye_span_mm=86.6))
        npz74 = validate_landmarks_npz(b74 / "head_landmarks_468.npz")
        with self.assertRaises(AssertionError):
            validate_metric_scale_recovery(npz74["canonical_mm"], gt_eye_span_mm=74.0, tol_mm=3.0)

        # 4. Normals defects
        for defect in ("unnormalized_normals", "inward_normals"):
            bdir = self.tmp / f"def_{defect}"
            create_reference_output_bundle(bdir)
            plant_bundle_defect(bdir, defect)
            npz = validate_landmarks_npz(bdir / "head_landmarks_468.npz")
            with self.assertRaises(AssertionError, msg=f"Failed to reject {defect}"):
                validate_normals_areas_model5(
                    npz["canonical_mm"], npz["normals"], npz["area_mm2"], npz["model5_mm"]
                )

        # 5. NPZ dtype defect (int16 instead of float32)
        b_dtype = self.tmp / "def_bad_dtype"
        create_reference_output_bundle(b_dtype)
        plant_bundle_defect(b_dtype, "bad_normals_dtype_int16")
        with self.assertRaises(AssertionError):
            validate_landmarks_npz(b_dtype / "head_landmarks_468.npz")

        # 6. Cross-artifact JSON desync, reflection R, and half-corrupted PLY defects
        for defect in ("json_pose_depth_desync", "reflection_R_det_minus1"):
            bdir = self.tmp / f"def_{defect}"
            create_reference_output_bundle(bdir)
            plant_bundle_defect(bdir, defect)
            with self.assertRaises(AssertionError, msg=f"validate_head_model_json failed to reject {defect}"):
                validate_head_model_json(bdir / "head_model.json")
            with self.assertRaises(AssertionError, msg=f"validate_output_bundle failed to reject {defect}"):
                validate_output_bundle(bdir)

        for defect in ("json_anthro_desync", "json_poi_desync"):
            bdir = self.tmp / f"def_{defect}"
            create_reference_output_bundle(bdir)
            plant_bundle_defect(bdir, defect)
            with self.assertRaises(AssertionError, msg=f"validate_output_bundle failed to reject {defect}"):
                validate_output_bundle(bdir)

        b_ply = self.tmp / "def_ply_half"
        create_reference_output_bundle(b_ply)
        plant_bundle_defect(b_ply, "ply_half_corrupted")
        npz_ply = validate_landmarks_npz(b_ply / "head_landmarks_468.npz")
        with self.assertRaises(AssertionError, msg="validate_ply_mesh failed to reject ply_half_corrupted"):
            validate_ply_mesh(b_ply / "head_mesh.ply", canonical_mm=npz_ply["canonical_mm"])
        with self.assertRaises(AssertionError, msg="validate_output_bundle failed to reject ply_half_corrupted"):
            validate_output_bundle(b_ply)

    def test_facetracking_readonly_baseline_check(self) -> None:
        base = snapshot_facetracking_state()
        verify_facetracking_unmodified(base)


if __name__ == "__main__":
    unittest.main(verbosity=2)
