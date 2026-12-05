# Interface Specification & `NIR_facetracking` Contract

This specification defines all internal Python module contracts, output bundle schemas, coordinate conventions, and exact compatibility mappings against `/Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2/` (read-only reference).

---

## 1. Coordinate Frames & `NIR_facetracking` Contract

### 1.1 Camera Coordinate Frame (`cam0_sc530ai`)
Matches `NIR_facetracking/facemesh_v2/face_pose.py:16-18,280-281`:
- **Origin**: Optical center of reference camera `cam0_sc530ai` (`m00_f_sc530ai 3-0032`).
- **Axes (OpenCV convention)**: `+X` image right, `+Y` down, `+Z` forward (away from camera toward subject).
- **Units**: Millimeters (`mm`).

### 1.2 Head-Local Canonical Coordinate Frame (`mediapipe_canonical_mm`)
Matches `NIR_facetracking/facemesh_v2/canonical_face_mm.py:6-9`, `face_pose.py:18,280-283`, and `tools/gen_canonical_table.py:17-24,99-109`:
- **Origin**: Vertex `1` (`NOSE_TIP_IDX = 1`, `[0.0, 0.0, 0.0]`).
- **Axes (right-handed)**:
  - `+X`: Image right / subject's left (`x[263] > 0 > x[33]`, `x[291] > 0 > x[61]`, `x[454] > 0 > x[234]`).
  - `+Y`: Up (`y[10] > y[152]`).
  - `+Z`: Outward toward camera (`z[1] > z[152]` and `z[1] > z[234]`).
- **Units**: Millimeters (`mm`).
- **Scale Semantics**:
  - Generic template (`CANONICAL_MM_GENERIC`) uses `GENERIC_EYE_SPAN_MM = 86.6` (`||CANONICAL_MM[33] - CANONICAL_MM[263]|| = 86.6 mm`).
  - Personalized stereo output (`canonical_mm`) preserves the exact origin/axis conventions above while recording the **true measured metric scale** in millimeters (NOT forced to `86.6 mm`), directly resolving the monocular scale ambiguity documented in `facemesh_v2/tools/verify_template_shape.py:10-17`.

### 1.3 Rigid Pose & Angle Equations
Matches `facemesh_v2/face_pose.py:12-14,265-266,277-321,338` and `dose_ledger.py:111,500-504`:
- **Forward Transform**:
  `vertices_cam_mm[i] = R @ canonical_mm[i] + t_mm`
  where `R` is `(3, 3) float64` (for a frontal face facing the camera, `R ≈ diag(1.0, -1.0, -1.0)` because canonical `+Y` up maps to camera `-Y` down and canonical `+Z` toward-camera maps to camera `-Z`) and `t_mm` is `(3,) float64` (nose tip position in camera mm).
- **Face Angles** (`compute_face_angles(R, t_mm)`):
  - `sy = hypot(R[0, 0], R[1, 0])`
  - `euler_deg = (yaw, pitch, roll)` = `(atan2(-R[2,0], sy), atan2(R[2,1], R[2,2]), atan2(R[1,0], R[0,0]))` in degrees (`(0, atan2(R[2,1], R[2,2]), 0)` if `sy < 1e-6`).
  - `yaw = euler_deg[0]`
  - `off = degrees(acos(clip(-R[2, 2], -1, 1)))`
  - `obl = degrees(acos(clip(-(R[:, 2] · t_mm) / ||t_mm||, -1, 1)))` (`0.0` if `||t_mm|| < 1e-6`)
  - `bear = degrees(atan2(t_mm[0], t_mm[2]))`

### 1.4 Topology, Normals, `PNP_IDX`, and `MODEL5` Caveats
- **468 Vertices & 898 Triangle Faces vs. 2556 `TESSELATION` Edges**:
  - `canonical_face_model.obj` (`NIR_facetracking/facemesh_v2/tools/data/canonical_face_model.obj`) contains `468` `v` vertices and `898` `f` triangles (`CANONICAL_TRIANGLES`, shape `(898, 3) uint16`).
  - `NIR_facetracking/facemesh_v2/face_mesh_edges.py:39-182` defines `TESSELATION` of shape `(2556, 2) uint16`: **2,556 directed `(i, j)` wireframe edges** (`1,322` unique undirected edges in `TESSELATION_UNDIRECTED`), matching `mediapipe.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION`. It is NOT a triangle face list.
  - `FACE_OVAL_RING` (`face_mesh_edges.py:27-29`): `36` ordered indices; `EYE_R_IDX` (`lines 31-33`): `16` indices; `EYE_L_IDX` (`lines 35-37`): `16` indices.
- **`PNP_IDX`** (`face_pose.py:49-50`): `32` inner-face landmark indices (`int32`).
- **`MODEL5` (`oblique_det.py:62-74`) & Comment Sign Caveat**:
  - `kps[0]` (`right_eye`): `mean(canonical_mm[[33, 133, 159, 145]], axis=0)`
  - `kps[1]` (`left_eye`): `mean(canonical_mm[[362, 263, 386, 374]], axis=0)`
  - `kps[2]` (`nose`): `canonical_mm[4]`
  - `kps[3]` (`mouth_left`): `canonical_mm[61]` (`x ≈ -23.9 mm`)
  - `kps[4]` (`mouth_right`): `canonical_mm[291]` (`x ≈ +23.9 mm`)
  - **Caveat**: Comments at `NIR_facetracking/facemesh_v2/oblique_det.py:23-24,65-66` erroneously state `61` has `+x ≈ +23.9` and `291` has `-x ≈ -23.9`. In `CANONICAL_MM`, `[61] = (-23.9, -31.3, -31.1)` (`x < 0`) and `[291] = (+23.9, -31.3, -31.1)` (`x > 0`), and `oblique_det.py`'s executable `kps[3] <-> 61`, `kps[4] <-> 291` mapping is empirically verified (`0.8-1.2 px` residual). Do NOT swap `61` and `291`.
- **Normals, Mask & Dual Areas** (`dose_points.py:17,25-113`, `tools/gen_dose_points.py:72-228`):
  - `NORMALS (468, 3) float32` contains outward unit normals. `compute_normals_and_areas` estimates them with 1-ring PCA and two iterations of sign-preserving smoothing, then orients each axis against the matching generic NIR normal.
  - `AREA_MM2 (468,) float32`: tangent-plane 1-ring polygon area divided by `3` (barycentric dual area).
  - `D_MASK (468,) uint8` / `D_IDX (197,) uint16`: dose-ledger subset excluding eyes and crease points.
- **Downstream Eye Safety & Gimbal Consumers**:
  - `gimbal_aim.py:106-118,147-152,326-498,1666-1789` uses `EYE_L_IDX=263`, `EYE_R_IDX=33`, `EYE_L_IN_IDX=362`, `EYE_R_IN_IDX=133`, `EYE_RADIUS_CM=1.2`, `EYE_D1_MARGIN_CM=0.5`, `SAFE_STOP_CM=1.0`, `SAFE_BUFFER_CM=3.0`.
  - `dose_ledger.py:73-82,500-504` uses `DOSE_REF_MM=600.0`, `DOSE_CONE_TAN=0.05`, `DOSE_APEX_Z=-200.0`, `DOSE_OCC_TAU=6.0`, `DOSE_OCC_EPS=5.0`.

---

## 2. Internal Python Module Contracts

### 2.1 `FrameSource` & `StereoFramePair` (`src/dualvision/capture.py`)
- `CameraFrame`:
  - `sensor_id: str` (`"cam0_sc530ai"` or `"cam1_gc2093"`)
  - `image_bgr: np.ndarray` (`uint8 (H, W, 3)` normalized upright BGR; `sc530ai` `(1616, 2880, 3)` or `(1620, 2880, 3)`, `gc2093` `(1080, 1920, 3)`)
  - `timestamp_ms: float`
  - `frame_index: int`
  - `raw_metadata: dict[str, Any]`
- `StereoFramePair`:
  - `pair_id: int`
  - `cam0: CameraFrame`
  - `cam1: CameraFrame`
  - `sync_delta_ms: float` (`abs(cam0.timestamp_ms - cam1.timestamp_ms)`)
  - `source_mode: str` (`"adb_vicap_raw" | "adb_isp" | "fixture" | "synthetic"`)
- `FrameSource`:
  - `capture_pair(max_sync_delta_ms: float = 17.0) -> StereoFramePair`
  - `capture_sequence(count: int, max_sync_delta_ms: float = 17.0) -> list[StereoFramePair]`
- Implementations: `RV1126BAdbFrameSource` (live USB ADB capture) and `FixtureFrameSource` (offline images/raw files with optional `manifest.json`).

### 2.2 `StereoCalibration` (`src/dualvision/calibration.py`)
- `CameraIntrinsics`: `name: str`, `resolution: tuple[int, int]` `(W, H)`, `K: np.ndarray` `(3, 3) float64`, `dist_coeffs: np.ndarray` `(5,) float64`, `reproj_rms_px: float`.
- `StereoCalibration`: `cam0: CameraIntrinsics`, `cam1: CameraIntrinsics`, `R: np.ndarray` `(3, 3) float64` (cam0 -> cam1), `T_mm: np.ndarray` `(3,) float64` (cam0 -> cam1 in mm), `E: np.ndarray` `(3, 3) float64`, `F: np.ndarray` `(3, 3) float64`, `baseline_mm: float`, `stereo_rms_px: float`, `epipolar_median_px: float`.
- Calibration: `calibrate_stereo_from_pairs(pairs, board_config=None)` estimates each camera in native pixels and refines the shared stereo transform and board poses. ChArUco uses `cols`, `rows`, `square_mm`, `marker_mm`, `dictionary` and optional `legacy_pattern`. For `type: "chessboard"`, `cols` and `rows` count inner corners and the two images must agree on corner order.
- Persistence: `save_calibration(calib, path)` / `load_calibration(path)` (JSON including the native resolutions, millimeter baseline, paired target count and reprojection diagnostics).
- Virtual Rectification: `compute_virtual_rectification(calib, virtual_size=(1920, 1080)) -> dict` returning `R1, R2, P1, P2, Q, map0_x, map0_y, map1_x, map1_y, virtual_size`. The maps index the original heterogeneous images, `Q` returns mm in the rectified cam0 frame, and multiplying by `R1.T` maps a rectified column vector back to the native cam0 frame.

### 2.3 `ViewLandmarks2D` & `TriangulatedFace` (`src/dualvision/landmarks.py`, `src/dualvision/triangulation.py`)
- `ViewLandmarks2D`: `points_px: np.ndarray` `(468, 2) float32`, `confidence: np.ndarray` `(468,) float32`, `bbox_xyxy: tuple[float, float, float, float]`, `detected: bool`, `detector_backend: str`.
- `TriangulatedFace`: `points_cam0_mm: np.ndarray` `(468, 3) float64`, `valid_mask: np.ndarray` `(468,) bool`, `confidence: np.ndarray` `(468,) float32`, `reproj_err_px: np.ndarray` `(468, 2) float32`, `epipolar_err_px: np.ndarray` `(468,) float32`. Invalid points and unavailable residuals are zero-filled. Aggregate metrics use valid points.
- MediaPipe supplies the first 468 anatomical indices. The detector estimates confidence from crop consistency when the model supplies no visibility score. The triangulator applies epipolar, depth, ray-angle, and reprojection gates.
- Fixture replay supports an explicit `--observations` JSON with `schema: "dualvision_landmark_observations_v1"`, `resolutions: [[W0, H0], [W1, H1]]`, and `pairs`. Each entry has `pair_id`, `timestamps_ms: [cam0, cam1]`, and `cam0` and `cam1` objects containing 468 `points_px` and 468 `confidence` values in `[0, 1]`. Zero confidence marks an unavailable measurement. The file must match the captured pair timestamps and resolutions.

---

## 3. Output Bundle Schema (`--output-dir`, e.g. `outputs/<subject_id>/`)

Each end-to-end modeling run writes **4 artifacts**:

### 3.1 `head_model.json`
```json
{
  "schema_version": "1.0.0",
  "subject_id": "string",
  "created_utc": "ISO-8601 UTC timestamp",
  "source_mode": "adb_vicap_raw | adb_isp | fixture | synthetic",
  "coordinate_frame": {
    "name": "mediapipe_canonical_mm",
    "origin_vertex_idx": 1,
    "origin_vertex": 1,
    "origin_semantic": "nose_tip",
    "axes": {
      "x": "image_right_subject_left",
      "y": "up",
      "z": "toward_camera"
    },
    "handedness": "right_handed",
    "units": "mm"
  },
  "sensors": {
    "cam0": {
      "name": "cam0_sc530ai",
      "resolution": [2880, 1616],
      "K": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
      "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]
    },
    "cam1": {
      "name": "cam1_gc2093",
      "resolution": [1920, 1080],
      "K": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
      "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]
    },
    "stereo_extrinsics_cam0_to_cam1": {
      "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
      "T_mm": [0.0, 0.0, 0.0],
      "baseline_mm": 0.0,
      "calib_rms_px": 0.0
    }
  },
  "pose": {
    "R": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    "t_mm": [0.0, 0.0, 0.0],
    "depth_mm": 0.0,
    "euler_deg": [0.0, 0.0, 0.0],
    "angles_deg": {"yaw": 0.0, "off": 0.0, "obl": 0.0, "bear": 0.0},
    "ok": true
  },
  "head_model": {
    "num_vertices": 468,
    "topology": "mediapipe_468",
    "origin_vertex": 1,
    "eye_span_mm": 0.0,
    "canonical_mm": "[[468x3 float]]",
    "vertices_cam_mm": "[[468x3 float]]",
    "vertex_confidence": "[468 float]",
    "triangulated_mask": "[468 bool]"
  },
  "anthropometrics_mm": {
    "outer_eye_dist_33_263": 0.0,
    "inner_eye_dist_133_362": 0.0,
    "nose_to_chin_1_152": 0.0,
    "cheek_width_234_454": 0.0,
    "head_bbox_mm": {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}
  },
  "poi": {
    "idx": 13,
    "default_idx": 13,
    "name": "mouth",
    "xyz_cam_mm": [0.0, 0.0, 0.0],
    "cam0_mm": [0.0, 0.0, 0.0],
    "canonical_mm": [0.0, 0.0, 0.0],
    "rel_nose_mm": [0.0, 0.0, 0.0]
  },
  "artifacts": {
    "landmarks_468_npz": "head_landmarks_468.npz",
    "canonical_table_py": "canonical_face_mm_personalized.py",
    "head_mesh_ply": "head_mesh.ply"
  },
  "verification": {
    "n_stereo_pairs_used": 0,
    "max_sync_delta_ms": 0.0,
    "reproj_rmse_cam0_px": 0.0,
    "reproj_rmse_cam1_px": 0.0,
    "epipolar_err_median_px": 0.0,
    "fit_rmse_mm": 0.0,
    "pnp_loo_rmse_px": 0.0,
    "valid_stereo_landmarks": 0,
    "mesh_valid_vertex_ratio": 1.0
  }
}
```

`sensors` identifies the upright camera streams by their stable host IDs. The hardware sensor names and raw formats are listed in [Hardware Verification](HARDWARE_VERIFICATION.md). CLI exports also record the selected pair, detection backend, SGBM support counts, and SHA-256 for each of the other three files. `reproj_rmse_cam*_px` compares the fitted metric model projected through each camera to the observed pixels. `fit_rmse_mm` compares the fitted vertices with valid triangulations. `pnp_loo_rmse_px` leaves out each available PnP point in turn and is `null` when too few PnP points survive. `n_stereo_pairs_used` is one because the driver exports one selected pair per run. `mesh_valid_vertex_ratio` is the fraction of the 468 landmarks within 5 mm of a mesh vertex. `mesh_vertices_with_stereo_support` reports the number of additional vertices supported by nearby SGBM samples.

### 3.2 `head_landmarks_468.npz`
NumPy archive containing exact shapes and dtypes:
- `canonical_mm`: `(468, 3) float32` — personalized metric head-local coordinates (`mm`).
- `vertices_cam_mm`: `(468, 3) float32` — `R @ canonical_mm + t_mm` in `cam0` OpenCV frame (`mm`).
- `normals`: `(468, 3) float32` — outward unit surface normals (`||n_i|| = 1`).
- `area_mm2`: `(468,) float32` — barycentric dual vertex areas (`mm^2`).
- `vertex_conf`: `(468,) float32` — per-vertex confidence in `[0.0, 1.0]`.
- `reproj_err_px`: `(468, 2) float32` — per-vertex reprojection residual `[cam0_px, cam1_px]`.
- `model5_mm`: `(5, 3) float32` — personalized 5-point `MODEL5` matching `oblique_det.py`.
- `pnp_idx`: `(32,) int32` — `PNP_IDX` matching `face_pose.py:49-50`.
- `tesselation`: `(2556, 2) uint16` — `TESSELATION` directed wireframe edges matching `face_mesh_edges.py`.
- CLI exports include `observations_px`: `(2, 468, 2) float32` — native `cam0`, `cam1` pixel readings for replay verification. Pair these with `triangulated_mask` in JSON.

### 3.3 `canonical_face_mm_personalized.py`
Drop-in Python module compatible with `NIR_facetracking/facemesh_v2/canonical_face_mm.py`, exposing:
- `CANONICAL_MM`: `(468, 3) float32`
- `TESSELATION`: `(2556, 2) uint16`
- `MODEL5`: `(5, 3) float32`
- `PNP_IDX`: `(32,) int32`
- `offset_of(lm: int) -> np.ndarray`

### 3.4 `head_mesh.ply`
Closed PLY triangle mesh in `mediapipe_canonical_mm` coordinates, readable by `trimesh` and `open3d`. The original 468 vertices remain in MediaPipe order. A subdivided surface spans the face and the scaled posterior head prior. Left-right consistent SGBM samples can refine the face surface between its landmark anchors.

---

## 4. CLI Entrypoints
- `uv run python scripts/check_rv1126b_dualcam.py` — live RV1126B hardware & dual-cam capture/sync check.
- `uv run python scripts/run_dualvision.py capture --output-dir <dir>` — append an upright, timestamped stereo pair from RV1126B.
- `uv run python scripts/run_dualvision.py calibrate --input-dir <dir> --board-config <board.json> --output <calib.json>` — fit the heterogeneous rig in millimeters.
- `uv run python scripts/run_dualvision.py --source <synthetic|fixture|live-adb> [--input-dir <dir>] [--calib <calib.json>] --output-dir <out_dir> [--subject-id <id>]` — single reproducible end-to-end modeling command. Fixture and live runs need calibration from the same camera positions and orientation.
- `uv run python scripts/verify_e2e.py [--mode <synthetic|bundle|live|all>] [--output-dir <out_dir>]` — quantitative automated verification. `bundle` checks exported geometry and consistency for image captures. `synthetic` also applies benchmark limits. `live` runs the board capture and restore check. `all` combines benchmark and hardware checks.
- `--nir-dir <facemesh_v2>` verifies the pose readers from the trusted local reference source using the exported template and the NIR camera model.
