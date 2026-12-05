# RV1126B Route-1 Full Head + Neck Stereo Modeling & All-Angle Tracking

This document describes the **Route 1 (100% on-device, privacy-preserving)** full 3D head, ears, jaw, and neck modeling & all-angle tracking pipeline for **Scheme A** of `/Users/aog/Desktop/LEDdesign/assembly_base_v3.f3z`.

## 1. Mechanical Layout (Scheme A) & Why Full-Head + Neck Modeling Is Needed

Inspection of `/Users/aog/Desktop/LEDdesign/assembly_base_v3.f3z` (`assembly_head`, `neck_v3.2`, `dome_v3.1`):
- **Scheme A mounting**: `cam0_sc530ai` (`2880×1616 BG10`) and `cam1_gc2093` (`1920×1080 RG10`) are mounted symmetrically on the left and right sides of the central `lens_holder` inside `assembly_head`.
- Because both cameras pitch (`pitch_bldc_1806`) and yaw (`GM402010`) together on the rigid head housing, stereo extrinsics `(R, T)` remain fixed after calibration.
- **Why frontal 468-landmark face modeling alone fails**: MediaPipe FaceMesh only covers the front facial mask (`~±45°`). At steep side-profile angles (`45°–90°`) or when targeting regions **above the neck / jawline / ears**, frontal FaceMesh drops out or drifts. A full head+ears+neck model with fixed anatomical vertex indices solves both.

## 2. Parametric Head+Neck Basis (MIT Default + Official FLAME Drop-In)

1. **Default MIT-licensed basis (`assets/models/ict_head_neck_basis.npz`, 3.12 MB)** built by [`scripts/build_head_basis.py`](../scripts/build_head_basis.py) from [`USC-ICT/ICT-FaceKit`](https://github.com/USC-ICT/ICT-FaceKit):
   - **11,248 outer skin vertices / 22,288 triangles** (`M_Face` + `M_BackHead` exterior only, excluding internal mouth/eye sockets).
   - **24 Light Stage identity PCA modes** (`shapedirs`), aligned to the `mediapipe_canonical_mm` coordinate system (`nose_tip = [0,0,0]`, `+X = subject left`, `+Y = up`, `+Z = toward camera`, units `mm`, neutral outer eye span `89.18 mm`, full height `338.13 mm`).
   - **5-joint FLAME-compatible LBS rig** (`0=root`, `1=neck`, `2=jaw`, `3=left_eye`, `4=right_eye`) where `neck_rotvec` bends the lower neck relative to the canonical skull so `(R, t_mm)` remains the exact 6DoF skull pose.
   - **Eyeball keepout spheres**: computed directly from `M_ScleraLeft` / `M_ScleraRight` (`[±31.93, +32.11, -46.38, r=23.72] mm` at neutral) for AI LED eye-safety exclusion even in side profile.
   - **Anatomical region labels (`0..10`)**, 21 named profile/neck anchors (`left/right_ear_tragus`, `left/right_ear_helix`, `left/right_gonion`, `neck_front/left/right/back`, `forehead_center`, `crown`, `occiput`), iBUG-68 indices, and MediaPipe-468 barycentric map (`canonical_mm_468`) for backwards compatibility with `/Users/aog/Desktop/facetracking/NIR_facetracking`.
2. **Official FLAME `.pkl` drop-in (`generic_model.pkl` / `flame2023.pkl`)**:
   - [`dualvision.flame_head.load_head_basis`](../src/dualvision/flame_head.py) parses official FLAME `.pkl` files in pure NumPy using a safe `chumpy` unpickler stub (zero PyTorch, zero `chumpy`), converts meters to millimeters, aligns axes to `mediapipe_canonical_mm`, and runs through the exact same pipeline (`--basis /path/to/generic_model.pkl`).

## 3. Route-1 Architecture & RV1126B Hardware Feasibility

Live measurements on the connected RV1126B board (`192.168.0.23`, `Linux Rockchip 6.1.157 armv7l`):
- **CPU**: 4-core ARMv7 Cortex-A53 (`max 1.608 GHz`, NEON/VFPv4).
- **RAM**: `1019 MB` total, **`~856 MB` free/available** while `rkipc` is active.
- **NPU**: RKNPU `v0.9.8` (`librknnrt.so`, 3 TOPS INT8). Per `/Users/aog/Desktop/facetracking/NIR_facetracking/handoff_2026-09-18_FPS.md`, single-cam RetinaFace + FaceMesh keeps NPU load at **~9%**, leaving ample headroom to run `pose_landmarker_lite.task` + `selfie_multiclass_256x256.tflite` quantized to RKNN INT8 on NPU alongside RGA/VPSS hardware scaling.
- **On-device storage & binary artifacts (`CRC-32` verified, zero external deps in C99)**:
  - `/userdata` has `4.7 GB` free.
  - Subject profile ([`head_neck_profile.bin`](../artifacts/acceptance/head_neck_demo/head_neck_profile.bin), `DVHP` v1): **`512,036 bytes`** (`~500 KB`; `.npz` is `311,383 bytes`).
  - Parametric head+neck basis (`ict_head_neck_basis.dvhb`, `DVHB` v1, emitted by `prepare_rknn_models.py`): **`3,886,004 bytes`** (`~3.71 MB`).
  - Stereo calibration (`DVSC` v1, emitted by `calibrate --bin-output`): **`420 bytes`**.

### Measured On-Device RV1126B C99 & RKNPU Benchmarks (`192.168.0.23`)

Cross-compiled with `zig cc -target arm-linux-gnueabihf.2.31 -mcpu=cortex_a53+neon+vfp4 -std=c99 -O3` (`edge/Makefile`) and measured live on `192.168.0.23` alongside running `rkipc` (`PID 2791`, VPSS `active`, [`artifacts/acceptance/rv1126b_edge/edge_bench_report.json`](../artifacts/acceptance/rv1126b_edge/edge_bench_report.json)):

1. **Synthetic Kernel Scaling (`edge/rv1126b_flame_bench.c`)**:

| Target | Variant | Vertices | Shape Eval | Full-Mesh 5-Joint LBS | Active-Target LBS (512) | 6× Gauss-Newton (24 modes, 6000 pts) | Enroll / Track RAM |
|---|---|---|---|---|---|---|---|
| Mac Host (`clang -O3`) | `FLAME-5023` | 5,023 | `0.044 ms` | `0.004 ms` | `0.0004 ms` | `2.67 ms` | `1.65 MB` / `157.0 KB` |
| Mac Host (`clang -O3`) | `ICT-11248` | 11,248 | `0.100 ms` | `0.008 ms` | `0.0004 ms` | `2.77 ms` | `3.69 MB` / `351.5 KB` |
| **RV1126B ARMv7 Cortex-A53** | `FLAME-5023` | 5,023 | **`1.257 ms`** | **`0.305 ms`** | **`0.0297 ms`** | **`158.98 ms`** | `1.65 MB` / `157.0 KB` |
| **RV1126B ARMv7 Cortex-A53** | `ICT-11248` | 11,248 | **`2.802 ms`** | **`0.673 ms`** | **`0.0300 ms`** | **`159.37 ms`** | `3.69 MB` / `351.5 KB` |

2. **Optimized C99 Tracking Runtime (`edge/rv1126b_head_runtime.c` + `edge/rv1126b_head_cli.c`, `DVHP` v1)**:
   - **RV1126B profile load**: `14.928 ms`; **process peak RSS**: `2,320 KB` (`2.27 MB`).
   - **RV1126B forward kinematics**: `active_lbs_512 = 0.0438 ms`, `full_lbs = 0.9128 ms`.
   - **RV1126B dense surface-cloud mode** (8×8×8 neck spatial grid + deduplicated sparse `≤ 204`-vertex neck LBS): `track_frontal_dense = 15.162 ms`, `track_profile80_dense = 14.695 ms` (5-view `DVOB` verification pass: `18.78–21.25 ms` per frame).
   - **RV1126B 30 FPS fast landmark+anchor mode** (`track_*_fast_ms`, zero surface cloud): `track_frontal_fast = 0.470 ms`, `track_profile80_fast = 0.034 ms`.
   - **ARMv7 C99 vs Python `FullHeadTracker` numerical parity across all 5 Scheme A views (`0°`, `±58°`, `-80°` w/o FaceMesh, `+12°/-20°` chin-up)**: rotation delta **`≤ 0.0164°`** (`0.0000°` at `-80°`), eye keepout sphere delta **`≤ 0.0001 mm`**, neck target delta **`≤ 0.0001 mm`**.

3. **100% On-Device RV1126B Multi-View Enrollment (`--enroll`, `edge/rv1126b_head_enroll.c`, `DVHB` v1)**:
   - **Runtime (`rv_subj01`, 5 views, 24 shape modes, 7 outer GN iterations)**: **`1,910.5 ms` (`1.91 s`)**, **peak RSS `10,692 KB` (`10.44 MB`)**, output `DVHP` v1 profile `512,036 bytes` (`CRC-32 = 0x7db2495b`).
   - **Fit quality**: `surface_fit_rmse = 0.8562 mm`, `anchor_fit_rmse = 1.8533 mm`; tracking accuracy across all 5 views (`0°`, `±58°`, `-80°`, `+12°/-20°`): `rot_err = 0.930–1.136°`, `eye_keepout_err = 0.761–1.074 mm`, `neck_target_err = 0.397–1.202 mm`.

4. **End-to-End 2D Pixels -> Stereo Triangulation -> 6DoF Tracking -> Eye Safety (`--track2d`, `edge/rv1126b_stereo_math.c`, `DVSC` v1)**:
   - Across all 5 Scheme A views: **`triangulate_ms = 0.115–4.144 ms`** (`mean = 2.779 ms`), **`track_ms = 0.057–0.488 ms`**, `reproj_rmse = 0.092–0.108 px`, `rot_err = 0.875–1.294°`.
   - `NIR_facetracking`-compatible aiming/safety gate (`[x, z, -y]`, `OK ≥ 30 mm`, `WARN 10–30 mm`, `STOP < 10 mm`): `neck_front = OK (96.08–115.39 mm)`, `left_eye_outer = STOP (-19.10 to -14.45 mm)`, `right_ear_tragus = WARN (28.67 mm)` at `-80°` -> `STOP (3.74 mm)` when behind the head at `+58°`.

5. **Dual-Model Live RKNPU Probe (`edge/rv1126b_rknn_probe.c`) & Combined 30 FPS Frame Budget**:
   - `RetinaFace_mobile320.rknn` (`1×320×320×3 NHWC INT8`, `589,312 B` weights): `init = 11.172 ms`, **`mean = 3.477 ms`**, `p50 = 3.497 ms`, `p95 = 3.548 ms`.
   - `facemesh.rknn` (`1×192×192×3 NHWC FP16`, `1,253,568 B` weights): `init = 8.141 ms`, **`mean = 11.600 ms`**, `p50 = 11.715 ms`, `p95 = 11.825 ms`.
   - **Combined 30 FPS Pipeline Budget on RV1126B**: `15.077 ms` (NPU) + `2.779 ms` (C99 stereo triangulation mean) + `0.470 ms` (C99 fast 6DoF head+neck tracking worst) = **`18.325 ms`** (`fits_30fps = true` vs `33.33 ms`, leaving `15.0 ms` margin without disturbing `rkipc`).

## 4. Measured Multi-View Reconstruction & All-Angle Tracking Results

Verified end-to-end via [`scripts/verify_e2e.py`](../scripts/verify_e2e.py) (`--mode head-neck`, Scheme A 5-view scan at `0°`, `-58°`, `+58°`, **`-80°` deep profile with FaceMesh disabled**, and `+12° / -20°` chin-up neck view):

- **Compact profile size**: `311,383 bytes` (`~304 KB`)
- **Multi-view surface fit RMSE**: **`0.978 mm`** (anchor RMSE **`1.318 mm`**)
- **Per-region surface RMSE**: `face_front = 1.047 mm`, `forehead = 0.754 mm`, `cheek_left = 0.771 mm`, `cheek_right = 0.728 mm`, `jaw_chin = 0.664 mm`, `ear_left = 0.853 mm`, `ear_right = 0.705 mm`, `cranium_back = 1.026 mm`, **`neck = 1.323 mm`**
- **All-angle `FullHeadTracker` accuracy (`~3.6–4.2 ms` pure-Python latency)**:
  - View 0 (`0°` frontal): rot error `0.911°`, eye keepout error `0.727 mm`, neck target error `0.276 mm`
  - View 1 (`-58°` right profile): rot error `0.860°`, eye keepout error `0.724 mm`, neck target error `0.851 mm`
  - View 2 (`+58°` left profile): rot error `0.873°`, eye keepout error `0.929 mm`, neck target error `0.708 mm`
  - View 3 (**`-80°` deep profile, FaceMesh off**): rot error **`1.035°`**, eye keepout error **`0.700 mm`**, neck target error **`1.245 mm`**
  - View 4 (`+12°` yaw, `-20°` chin-up neck): rot error `1.040°`, eye keepout error `0.660 mm`, neck target error `0.308 mm`
- **Backwards-compatible `NIR_facetracking` check (`FacePose` + `oblique_det`)**: `PASS` (`0.000010 mm` POI agreement, `0.000013°` obliquity agreement).

## 5. Multi-View Head+Neck Commands (Wi-Fi SSH / Offline)

```bash
# 1. Synthetic multi-view benchmark + verification
uv run --locked python scripts/run_dualvision.py head-model --source synthetic-multiview \
  --subject-id head_demo --output-dir artifacts/acceptance/head_neck_demo
uv run --locked python scripts/verify_e2e.py --mode head-neck \
  --output-dir artifacts/acceptance/head_neck_demo \
  --nir-dir /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2

# 2. Guided Wi-Fi SSH ChArUco calibration (binary DVSC) & 5-view head+neck scan
uv run --locked python scripts/run_dualvision.py capture --ssh-host 192.168.0.23 \
  --guided --pairs 15 --board-config artifacts/acceptance/calibration_target/board.json \
  --output-dir captures/board
uv run --locked python scripts/run_dualvision.py calibrate --input-dir captures/board \
  --board-config artifacts/acceptance/calibration_target/board.json \
  --output captures/stereo.json --bin-output captures/stereo.dvsc
uv run --locked python scripts/run_dualvision.py head-model --source live-ssh \
  --ssh-host 192.168.0.23 --calib captures/stereo.json --pairs 5 --guided \
  --save-scan-dir captures/subject01_scan --subject-id subject01 --output-dir outputs/subject01_head --open-viewer

# Standalone offline 3D WebGL viewer for any output folder or .ply/.npz/.bin file
uv run --locked python scripts/run_dualvision.py view --input-dir outputs/subject01_head

# 3. Drop-in official FLAME .pkl basis (optional)
uv run --locked python scripts/run_dualvision.py head-model --source fixture \
  --input-dir captures/subject01_scan --calib captures/stereo.json \
  --basis /path/to/generic_model.pkl --output-dir outputs/subject01_flame

# 4. Cross-compile Route-1 C99 runtime, verify parity/enroll/track2d, and benchmark live RV1126B CPU + RKNPU
make -C edge host rv1126b
uv run --locked python scripts/bench_rv1126b_edge.py --ssh-host 192.168.0.23 \
  --rknn-model /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2/models/RetinaFace_mobile320.rknn \
  --rknn-model /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh/facemesh.rknn \
  --output artifacts/acceptance/rv1126b_edge/edge_bench_report.json

# 5. Extract DVHB binary basis & TFLite sub-models for RV1126B RKNN-Toolkit2 INT8 conversion
uv run --locked python scripts/prepare_rknn_models.py
# (On RKNN-Toolkit2 host/container): python scripts/convert_head_rknn.py --model all --quant i8 --dataset calib.txt
```

## 6. Streaming Tracker Service (`--serve-stdio`), Eye-Safety Aiming & Deployment

`rv1126b_head_cli --serve-stdio <calib.dvsc> <profile.bin>` keeps the DVSC/DVHP data resident and answers one JSON line per request (stdout is line-buffered, lines up to 128 KB):

| Request | Reply |
|---|---|
| `PING` | `{"ok":true,"cmd":"ping","subject_id",...,"w0","h0","w1","h1","target","peak_rss_kb"}` |
| `TARGET <anchor>` | selects the default aim anchor (`neck_front` initially); unknown names return `{"ok":false,"error":"unknown_target"}` |
| `FRAME <anchor\|-> <n_mp> <n_anc> {idx u0 v0 u1 v1 conf}...` | `n_mp` MediaPipe-468 tuples then `n_anc` anchor tuples (native pixels in both cameras). Replies with 6DoF pose (`R`, `t_mm`, yaw/pitch/roll, regime), `neck_rotvec`, `eye_keepout_cam_mm`, all 21 anchors, `aim` (`target_cam_mm`, `world_mm = [x, z, -y]`, `aim_yaw_deg`, `aim_pitch_deg`, `eye_clearance_mm`, `safety`) and `triangulate_ms`/`track_ms`/`total_ms` |
| `QUIT` | `{"ok":true,"cmd":"quit"}` and exit 0 |

Host-side, `dualvision.edge_bridge.EdgeTrackerClient` drives this process locally or over SSH, `track_from_2d` / `track_stereo_pair` expose one telemetry schema for both the Python (`FullHeadTracker`) and C99 backends, `stage_edge_bundle` writes `stereo.dvsc` + `head_neck_profile.bin` + the ARMv7 CLI + `run_tracker.sh` + `deploy_manifest.json` (sizes and SHA-256), and `deploy_edge_bundle_ssh` uploads it with `cat >`, verifies sizes/hashes, pings the board service and runs `--bench`.

Measured on the synthetic Scheme A scenario (0.18 px noise): Python and C99 rotations agree within 0.0–0.14° (largest at the −80° anchors-only view), eye clearance within 0.6 mm, both against ground truth within 1.4°; the C99 `FRAME` handler takes 0.02–0.56 ms on the host. `FullHeadTracker.pitch_deg` now reports the pitch Euler angle (it previously repeated yaw).
