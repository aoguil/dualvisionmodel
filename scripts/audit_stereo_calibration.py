#!/usr/bin/env python3
"""Offline stereo calibration audit and independent whole-pair holdout evaluation.

Read-only with respect to all existing calibration files and capture sets.
Writes candidate DVSC exports and JSON/text reports only under --out-dir.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import struct
import sys
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dualvision.calibration import (  # noqa: E402
    StereoCalibration,
    _board_detector,
    epipolar_matrices,
    load_calibration_bin,
    sampson_errors_px,
    save_calibration_bin,
    undistort_pixels,
)


def crc32_of_dvsc(path: Path) -> str:
    raw = path.read_bytes()
    return f"{struct.unpack_from('<I', raw, 24)[0]:08x}"


def triangulate_cam0(cal: StereoCalibration, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    x0 = undistort_pixels(u0, cal.cam0, normalized=True)
    x1 = undistort_pixels(u1, cal.cam1, normalized=True)
    P0 = np.eye(3, 4, dtype=np.float64)
    P1 = np.hstack([np.asarray(cal.R, dtype=np.float64), np.asarray(cal.T_mm, dtype=np.float64).reshape(3, 1)])
    X4 = cv2.triangulatePoints(P0, P1, x0.T, x1.T)
    return (X4[:3] / X4[3]).T


def eval_pair_metrics(
    cal: StereoCalibration,
    obj_mm: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    square_mm: float,
) -> dict[str, Any]:
    """Compute independent metrics on one whole stereo board pair."""
    X = triangulate_cam0(cal, u0, u1)
    # Reprojection of triangulated 3D points into cam0 and cam1 (native distorted px)
    rvec0 = np.zeros((3, 1), dtype=np.float64)
    tvec0 = np.zeros((3, 1), dtype=np.float64)
    rvec1, _ = cv2.Rodrigues(np.asarray(cal.R, dtype=np.float64))
    tvec1 = np.asarray(cal.T_mm, dtype=np.float64).reshape(3, 1)

    proj0 = cv2.projectPoints(X, rvec0, tvec0, cal.cam0.K, cal.cam0.dist_coeffs)[0].reshape(-1, 2)
    proj1 = cv2.projectPoints(X, rvec1, tvec1, cal.cam1.K, cal.cam1.dist_coeffs)[0].reshape(-1, 2)
    err0 = np.linalg.norm(proj0 - u0, axis=1)
    err1 = np.linalg.norm(proj1 - u1, axis=1)
    reproj0_rms = float(np.sqrt(np.mean(err0 ** 2)))
    reproj1_rms = float(np.sqrt(np.mean(err1 ** 2)))

    # Also board-constrained rigid-pose reprojection via solvePnP in cam0 -> composeRT to cam1
    ok0, rb, tb = cv2.solvePnP(obj_mm, u0, cal.cam0.K, cal.cam0.dist_coeffs)
    ok1, rb_m1, tb_m1 = cv2.solvePnP(obj_mm, u1, cal.cam1.K, cal.cam1.dist_coeffs)
    rb1, tb1 = cv2.composeRT(rb, tb, rvec1, tvec1)[:2]
    pnp_proj0 = cv2.projectPoints(obj_mm, rb, tb, cal.cam0.K, cal.cam0.dist_coeffs)[0].reshape(-1, 2)
    pnp_proj1 = cv2.projectPoints(obj_mm, rb1, tb1, cal.cam1.K, cal.cam1.dist_coeffs)[0].reshape(-1, 2)
    board_reproj0_rms = float(np.sqrt(np.mean(np.sum((pnp_proj0 - u0) ** 2, axis=1))))
    board_reproj1_rms = float(np.sqrt(np.mean(np.sum((pnp_proj1 - u1) ** 2, axis=1))))

    # Sampson epipolar error
    samp = sampson_errors_px(cal.F, undistort_pixels(u0, cal.cam0), undistort_pixels(u1, cal.cam1))

    # Adjacent grid square edge lengths
    dmat = np.linalg.norm(obj_mm[:, None, :] - obj_mm[None, :, :], axis=-1)
    ii, jj = np.where(np.triu(np.isclose(dmat, square_mm, atol=0.15)))
    edges = np.linalg.norm(X[ii] - X[jj], axis=1) if len(ii) else np.empty(0, dtype=np.float64)
    edge_err = edges - square_mm

    # Depth comparison in cam0 optical-center frame: triangulated Z vs cam0 PnP Z
    R_b0, _ = cv2.Rodrigues(rb)
    X_pnp0 = (R_b0 @ obj_mm.T).T + tb.reshape(1, 3)
    z_tri_med = float(np.median(X[:, 2]))
    z_pnp0_med = float(np.median(X_pnp0[:, 2]))
    z_diff_med = float(np.median(X[:, 2] - X_pnp0[:, 2]))
    z_diff_rmse = float(np.sqrt(np.mean((X[:, 2] - X_pnp0[:, 2]) ** 2)))
    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(R_b0[2, 2]), 0.0, 1.0))))

    return {
        "n_corners": int(len(obj_mm)),
        "n_edges": int(len(edges)),
        "tilt_deg": tilt_deg,
        "z_tri_med_mm": z_tri_med,
        "z_pnp0_med_mm": z_pnp0_med,
        "z_pnp1_med_mm": float(tb_m1[2, 0]) if ok1 else None,
        "z_diff_vs_pnp0_med_mm": z_diff_med,
        "z_diff_vs_pnp0_rmse_mm": z_diff_rmse,
        "edge_med_mm": float(np.median(edges)) if len(edges) else None,
        "edge_err_med_mm": float(np.median(edge_err)) if len(edges) else None,
        "edge_err_rmse_mm": float(np.sqrt(np.mean(edge_err ** 2))) if len(edges) else None,
        "edge_err_pct": float(100.0 * np.median(edge_err) / square_mm) if len(edges) else None,
        "reproj0_tri_rms_px": reproj0_rms,
        "reproj1_tri_rms_px": reproj1_rms,
        "reproj0_board_rms_px": board_reproj0_rms,
        "reproj1_board_rms_px": board_reproj1_rms,
        "sampson_med_px": float(np.median(samp)),
        "sampson_p90_px": float(np.percentile(samp, 90)),
    }


def fit_extrinsics_fixed_intrinsics(
    base_cal: StereoCalibration,
    pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    square_mm: float,
) -> StereoCalibration:
    objs = [(o * (square_mm / 35.0)).astype(np.float32) for _, o, _, _ in pairs]
    u0s = [a.astype(np.float32) for _, _, a, _ in pairs]
    u1s = [b.astype(np.float32) for _, _, _, b in pairs]
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(
        objs,
        u0s,
        u1s,
        base_cal.cam0.K.copy(),
        base_cal.cam0.dist_coeffs.copy(),
        base_cal.cam1.K.copy(),
        base_cal.cam1.dist_coeffs.copy(),
        base_cal.cam0.resolution,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-8),
    )
    T = T.ravel()
    E, F = epipolar_matrices(base_cal.cam0.K, base_cal.cam1.K, R, T)
    samp_all = np.concatenate([
        sampson_errors_px(F, undistort_pixels(a, base_cal.cam0), undistort_pixels(b, base_cal.cam1))
        for _, _, a, b in pairs
    ])
    cal = replace(
        base_cal,
        R=R,
        T_mm=T,
        E=E,
        F=F,
        baseline_mm=float(np.linalg.norm(T)),
        stereo_rms_px=float(rms),
        epipolar_median_px=float(np.median(samp_all)),
        pairs_used=len(pairs),
        source_mode="offline_fixed_intrinsics_candidate",
    )
    cal.validate()
    return cal


def load_checkset_npz(cs_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for p in sorted(cs_dir.glob("*.npz")):
        d = np.load(p)
        out.append((p.stem, d["o"].astype(np.float64), d["a"].astype(np.float64), d["b"].astype(np.float64)))
    return out


def detect_board_dir(board_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    obj35, det = _board_detector(None)
    manifest = json.loads((board_dir / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for entry in manifest.get("pairs", []):
        i0 = cv2.imread(str(board_dir / entry["cam0_path"]))
        i1 = cv2.imread(str(board_dir / entry["cam1_path"]))
        if i0 is None or i1 is None:
            continue
        id0, pt0 = det(cv2.cvtColor(i0, cv2.COLOR_BGR2GRAY))
        id1, pt1 = det(cv2.cvtColor(i1, cv2.COLOR_BGR2GRAY))
        sh, a0, a1 = np.intersect1d(id0, id1, return_indices=True)
        if len(sh) >= 6:
            out.append((f"pair_{entry['pair_id']}", obj35[sh].astype(np.float64), pt0[a0].astype(np.float64), pt1[a1].astype(np.float64)))
    return out


def summarize_holdout(
    cal: StereoCalibration,
    holdout: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    square_mm: float,
) -> dict[str, Any]:
    per_pair = []
    for label, o35, a, b in holdout:
        obj = o35 * (square_mm / 35.0)
        m = eval_pair_metrics(cal, obj, a, b, square_mm)
        m["pair"] = label
        per_pair.append(m)
    # Group into distance buckets (50 mm buckets based on z_pnp0_med_mm)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for m in per_pair:
        b0 = int(m["z_pnp0_med_mm"] // 50) * 50
        key = f"{b0}-{b0+50}mm"
        buckets.setdefault(key, []).append(m)
    by_dist = {}
    for k, rows in sorted(buckets.items()):
        by_dist[k] = {
            "n_pairs": len(rows),
            "pairs": [r["pair"] for r in rows],
            "z_pnp0_med_mm": round(float(np.median([r["z_pnp0_med_mm"] for r in rows])), 2),
            "z_tri_med_mm": round(float(np.median([r["z_tri_med_mm"] for r in rows])), 2),
            "z_diff_med_mm": round(float(np.median([r["z_diff_vs_pnp0_med_mm"] for r in rows])), 2),
            "edge_med_mm": round(float(np.median([r["edge_med_mm"] for r in rows if r["edge_med_mm"] is not None])), 3),
            "edge_err_med_mm": round(float(np.median([r["edge_err_med_mm"] for r in rows if r["edge_err_med_mm"] is not None])), 3),
            "edge_err_pct": round(float(np.median([r["edge_err_pct"] for r in rows if r["edge_err_pct"] is not None])), 2),
            "reproj0_board_rms_px": round(float(np.median([r["reproj0_board_rms_px"] for r in rows])), 3),
            "reproj1_board_rms_px": round(float(np.median([r["reproj1_board_rms_px"] for r in rows])), 3),
            "sampson_med_px": round(float(np.median([r["sampson_med_px"] for r in rows])), 3),
        }
    return {"per_pair": per_pair, "by_distance": by_dist}


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline stereo calibration audit and independent validation")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs/stereo_audit")
    parser.add_argument("--square-mm", type=float, default=31.1, help="Assumed ChArUco square size (mm)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cal_orig = load_calibration_bin(PROJECT_ROOT / "captures/stereo.dvsc")
    cal_30p3 = load_calibration_bin(PROJECT_ROOT / "outputs/motion_diagnosis/checkset/candidate_30p3.dvsc")

    cs_pairs = load_checkset_npz(PROJECT_ROOT / "outputs/motion_diagnosis/checkset")
    board_pairs = detect_board_dir(PROJECT_ROOT / "captures/board")

    # 1. Checkset stride whole-pair split (21 fit / 7 holdout, whole pairs)
    cs_holdout_stride = cs_pairs[::4]
    cs_holdout_ids = {p[0] for p in cs_holdout_stride}
    cs_train_stride = [p for p in cs_pairs if p[0] not in cs_holdout_ids]

    cand_31p1 = fit_extrinsics_fixed_intrinsics(cal_orig, cs_train_stride, args.square_mm)
    cand_31p1_path = args.out_dir / "candidate_checkset_31p1.dvsc"
    save_calibration_bin(cand_31p1, cand_31p1_path)

    # 2. Checkset distance-disjoint split: train ONLY on far (>=580mm, 20 pairs), holdout ALL near (<560mm, 8 pairs)
    cs_near = [p for p in cs_pairs if int(p[0]) <= 58272]
    cs_far = [p for p in cs_pairs if int(p[0]) > 58272]
    cand_far_only = fit_extrinsics_fixed_intrinsics(cal_orig, cs_far, args.square_mm)
    cand_far_path = args.out_dir / "candidate_checkset_far_only_31p1.dvsc"
    save_calibration_bin(cand_far_only, cand_far_path)

    # 3. captures/board (pre-shift, 9 pairs): whole-pair 6 fit / 3 holdout (pairs 2, 6, 8 covering 550/597/624 mm)
    board_hold_ids = {"pair_2", "pair_6", "pair_8"}
    board_train = [p for p in board_pairs if p[0] not in board_hold_ids]
    board_hold = [p for p in board_pairs if p[0] in board_hold_ids]
    cand_board = fit_extrinsics_fixed_intrinsics(cal_orig, board_train, args.square_mm)
    cand_board_path = args.out_dir / "candidate_board_preshift_31p1.dvsc"
    save_calibration_bin(cand_board, cand_board_path)

    report = {
        "verdict": "缺数据",
        "assumed_square_mm": args.square_mm,
        "thresholds_reference": {
            "verify_stereo_50cm_mm": 3.0,
            "nir25_reproj_rmse_px": 4.0,
            "recommended_min_fit_pairs": 12,
        },
        "existing_calibrations": {
            "captures/stereo.dvsc": {
                "crc32": crc32_of_dvsc(PROJECT_ROOT / "captures/stereo.dvsc"),
                "baseline_mm": round(cal_orig.baseline_mm, 3),
                "T_mm": np.round(cal_orig.T_mm, 3).tolist(),
                "R_deg": np.round(np.degrees(cv2.Rodrigues(cal_orig.R)[0].ravel()), 3).tolist(),
            },
            "candidate_30p3.dvsc": {
                "crc32": crc32_of_dvsc(PROJECT_ROOT / "outputs/motion_diagnosis/checkset/candidate_30p3.dvsc"),
                "baseline_mm": round(cal_30p3.baseline_mm, 3),
                "T_mm": np.round(cal_30p3.T_mm, 3).tolist(),
                "R_deg": np.round(np.degrees(cv2.Rodrigues(cal_30p3.R)[0].ravel()), 3).tolist(),
            },
        },
        "candidates": {
            "candidate_checkset_31p1": {
                "path": str(cand_31p1_path.relative_to(PROJECT_ROOT)),
                "crc32": crc32_of_dvsc(cand_31p1_path),
                "fit_pairs": len(cs_train_stride),
                "holdout_pairs": len(cs_holdout_stride),
                "baseline_mm": round(cand_31p1.baseline_mm, 3),
                "T_mm": np.round(cand_31p1.T_mm, 3).tolist(),
                "R_deg": np.round(np.degrees(cv2.Rodrigues(cand_31p1.R)[0].ravel()), 3).tolist(),
                "holdout_eval_at_31p1": summarize_holdout(cand_31p1, cs_holdout_stride, args.square_mm),
                "old_calib_on_same_holdout": summarize_holdout(cal_orig, cs_holdout_stride, args.square_mm),
                "cand_30p3_on_same_holdout_at_31p1": summarize_holdout(cal_30p3, cs_holdout_stride, args.square_mm),
            },
            "candidate_checkset_far_only_31p1": {
                "path": str(cand_far_path.relative_to(PROJECT_ROOT)),
                "crc32": crc32_of_dvsc(cand_far_path),
                "fit_pairs": len(cs_far),
                "holdout_pairs": len(cs_near),
                "baseline_mm": round(cand_far_only.baseline_mm, 3),
                "T_mm": np.round(cand_far_only.T_mm, 3).tolist(),
                "R_deg": np.round(np.degrees(cv2.Rodrigues(cand_far_only.R)[0].ravel()), 3).tolist(),
                "holdout_near_eval_at_31p1": summarize_holdout(cand_far_only, cs_near, args.square_mm),
            },
            "candidate_board_preshift_31p1": {
                "path": str(cand_board_path.relative_to(PROJECT_ROOT)),
                "crc32": crc32_of_dvsc(cand_board_path),
                "fit_pairs": len(board_train),
                "holdout_pairs": len(board_hold),
                "baseline_mm": round(cand_board.baseline_mm, 3),
                "T_mm": np.round(cand_board.T_mm, 3).tolist(),
                "R_deg": np.round(np.degrees(cv2.Rodrigues(cand_board.R)[0].ravel()), 3).tolist(),
                "holdout_eval_at_31p1": summarize_holdout(cand_board, board_hold, args.square_mm),
                "orig_calib_on_same_holdout": summarize_holdout(cal_orig, board_hold, args.square_mm),
            },
        },
    }

    out_json = args.out_dir / "stereo_audit_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== STEREO CALIBRATION AUDIT SUMMARY ===")
    for name, c in report["candidates"].items():
        print(f"\n[{name}] crc={c['crc32']} fit={c['fit_pairs']} holdout={c['holdout_pairs']} B={c['baseline_mm']}mm T={c['T_mm']} R_deg={c['R_deg']}")
        for k, v in c.items():
            if isinstance(v, dict) and "by_distance" in v:
                print(f"  {k}:")
                for dk, dv in v["by_distance"].items():
                    print(f"    {dk:10s} (n={dv['n_pairs']}): edge={dv['edge_med_mm']}mm (err={dv['edge_err_med_mm']:+.3f}mm / {dv['edge_err_pct']:+.2f}%) reproj(c0/c1)={dv['reproj0_board_rms_px']}/{dv['reproj1_board_rms_px']}px samp={dv['sampson_med_px']}px Z_tri={dv['z_tri_med_mm']} vs Z_pnp0={dv['z_pnp0_med_mm']} (diff={dv['z_diff_med_mm']:+.2f}mm)")
    print(f"\nReport written to: {out_json.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
