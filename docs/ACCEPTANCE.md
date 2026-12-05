# RV1126B Stereo Head Model Acceptance

## Hardware evidence

The connected RV1126B was available over USB ADB. Before resuming work, the former Teamwork trace contained M2 exploration dispatches and no M2 implementation. Host process inspection, the ADB socket, and a read-only board probe showed no concurrent capture. The board probe found `rkipc`, VPSS `active`, and the two raw streams at `/dev/video1` and `/dev/video12`.

The independent `verify_e2e.py --mode live --hardware-dir artifacts/acceptance/rv1126b` run captured three pairs at `2880×1616` for SC530AI and `1920×1080` for GC2093. Timestamp differences were 5.235–5.253 ms with a 5.242 ms mean, under the 16.7 ms limit. `rkipc` restarted, VPSS returned to `active`, and the remote raw/log files were cleared. The board images produced zero face detections. [Full hardware record](../artifacts/acceptance/rv1126b/hw_check_report.json)

## Calibration, reconstruction, and compatibility

| Evidence | Result |
|---|---|
| Heterogeneous ChArUco calibration, 14 rendered target poses, seed 42 | Native `fx` 2200.314 and 1550.938 px, stereo RMS 0.0683 px, epipolar median 0.0348 px, rectified vertical median 0.0206 px |
| Deterministic `--source synthetic` export, 94 mm outer-eye span | 468 valid triangulations, median 3D error 0.170 mm, P95 0.501 mm, recovered eye span 94.067 mm |
| Synthetic template projected into both views | 0.090 and 0.112 px RMS, 0.085 px leave-one-out PnP RMS |
| Independently rendered target and noisy 96 mm fixture replay | 14 target pairs, 100.263 mm baseline, 0.0615 px stereo RMS, 95.942 mm recovered eye span, 0.137 and 0.168 px two-view RMS |
| Synthetic PLY (`synthetic/head_mesh.ply`) and both `fixture_96` PLY exports | 2,266 vertices, 4,528 faces each; Open3D verified `watertight=True`, `edge_manifold=True`, `vertex_manifold=True`; synthetic mesh has 57,282 consistent stereo samples and 1,264 vertices with nearby stereo support |
| Image-only `fixture_96` MediaPipe detector replay (`fixture_96/detector_model`) | 444 valid stereo landmarks (`mediapipe_tasks`), recovered eye span 94.423 mm, epipolar median 0.833 px, 47,193 consistent SGBM points, 936 stereo-supported vertices (`PASS`) |
| Installed NIR `FacePose` and `oblique_det` with their own camera intrinsics and a known virtual pose | Both consumers accepted the personalized table (for both `synthetic` and `fixture_96/model`). Their mouth coordinates differed by 0.00019 mm (synthetic) / 0.000084 mm (`fixture_96`), and obliquity differed by 0.00012° / 0.000052° |
| Full offline pytest suite (`pytest -m 'not live_adb'`) | **115 passed, 0 failed, 2 deselected** in 103.38 s ([`pytest-offline.log`](../artifacts/acceptance/pytest-offline.log)) |

[94 mm synthetic bundle](../artifacts/acceptance/synthetic/head_model.json) · [96 mm replay bundle](../artifacts/acceptance/fixture_96/model/head_model.json) · [96 mm detector bundle](../artifacts/acceptance/fixture_96/detector_model/head_model.json) · [96 mm fixture calibration](../artifacts/acceptance/fixture_96/stereo_calibration.json)

### Post-reboot RV1126B live re-check status (blocked)

- **Checked at `2026-11-29 01:31–01:34 +08:00` (read-only; no board reboot or config change attempted):**
  - `adb devices`: empty (no USB ADB device attached).
  - `/dev/cu.*`: no USB serial device (`/dev/cu.usbserial-*` absent).
  - Network: `192.168.10.103` unreachable (`100%` packet loss; host `en0` is `192.168.0.62`, ARP table does not contain RV1126B MACs `1a:da:63:18:5f:9f` or `fc:37:6d:34:72:d1`).
- **Skipped/blocked live tests (2 deselected from offline run):**
  - `tests/e2e/test_tier1_features.py::test_t1_f3_05_live_adb_capture_and_vpss_health`
  - `tests/e2e/test_tier4_scenarios.py::test_t4_05_live_rv1126b_adb_hardware_and_sync_e2e`
- **Historical live hardware evidence:** The prior pre-reboot live capture run (`2026-11-28T14:59Z`, `5.242 ms` mean sync delta, `rkipc`/VPSS cleanly restored) remains recorded in [`artifacts/acceptance/rv1126b/hw_check_report.json`](../artifacts/acceptance/rv1126b/hw_check_report.json). Once USB ADB (`3e3544311e0fa78f`) or network access to the board is restored, run `GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 uv run --locked pytest -m live_adb -q` and `uv run --locked python scripts/verify_e2e.py --mode live --hardware-dir artifacts/acceptance/rv1126b`.

The original image-only fixtures use a stylized rendered head. MediaPipe returned both views, with native pixel predictions differing from the renderer’s anatomical projections. The tests for 96/100 mm scale and independent PnP now supply explicit 2D observations with seeded 0.18 px noise. They keep the original numerical limits and held-out 3D/pose truth. Image-only tests continue to run the detector, including calibrated stereo triangulation and fixture repeatability. Bundle mode recomputes measurement consistency for image-only replay. Synthetic mode also enforces quantitative benchmark limits.

The output PLY includes a landmark-driven posterior head prior. Stereo measurements support only the regions visible and consistent in the two views. The pose and template use millimeters and the existing `CANONICAL_MM` axes. All test, code and export writes are scoped to this workspace. The external facetracking tree’s 278-entry snapshot and git status were compared before and after the checks.

## Data needed for a real subject

Collect 12–20 synchronized views of the [printable ChArUco target](../artifacts/acceptance/calibration_target/charuco_7x5_A4.pdf) with the cameras in their final mounting position. Include tilt and distance diversity and coverage across the common image area. Record the printed square and marker lengths in millimeters. Capture several upright native-resolution pairs of the same stationary, consenting subject with both cameras in the same mounting position and enough light to resolve both eyes, nose and chin. This supplies the data for a real-rig calibration, measured subject geometry, and an NIR pose replay on real observations. See the [capture commands](../README.md#capture-and-model-a-subject).
