# Research, Hardware Background, and Stereo 3D Head Modeling Survey

This document records the traceable technical background, hardware bringup history, open-source/industry survey, and architectural selection rationale for the `dualvisionmodel` project on Rockchip **RV1126B** (`m00_f_sc530ai 3-0032` + `m01_f_gc2093 4-0037`), targeting drop-in 3D head-model compatibility with `/Users/aog/Desktop/facetracking/NIR_facetracking`.

---

## 1. Hardware & Codex Session Background

### 1.1 Workspace Bootstrapping & Device-Tree Artifacts (`/Users/aog/Desktop/dualvisionmodel`)
- **`ipc50-dual-camera/build.py`** (183 lines):
  - `build.py:2,10`: Builds a dual-camera FIT boot image (`boot-dual-camera-v2.fit`) from the verified stock backup `ipc50-dual-camera/boot-original.fit` (SHA-256 `19ec9124e3e814f16a61f76752d8eebae5958f843e46a283afa5d802ceb03f5a`).
  - `build.py:55-87`: Removes the stock CSI1 HDMI-to-CSI bridge (`/i2c@21130000/rk628-csi@50`) and removes two unused CSI0 evaluation alternatives (`sc450ai@30` endpoint 1 and `sc235hai@30` endpoint 6), then attaches `galaxycore,gc2093` (`reg = 0x37`, `data-lanes = <1 2>`, `rockchip,camera-module-index = <1>`, `reset-gpios = <0x9f 2 1>`, `pwdn-gpios = <0xa0 15 1>`, `cam_clk1` on `GPIO4_B0`) on `/i2c@21130000` wired to `/csi2-dphy3/ports/port@0/endpoint@1` (`0xab`).
  - `build.py:89-116`: Creates `/rkcif-mipi-lvds2-sditf` (`0x123`) -> `/rkisp-vir1` (`0x124`) -> `/rkisp-vir1-sditf` (`0x125`) -> `/rkvpss-vir1` (`0x126`), while keeping `/i2c@21120000/sc530ai@32` (`remote-endpoint = 0xa4` on `csi2-dphy0`).
- **`ipc50-dual-camera/dual-camera.dts`** (3,940 lines) and **`ipc50-dual-camera/dual-camera-v2.dts`** (3,876 lines):
  - `dual-camera.dts:1540-1687` & `build.py:62-66` explain the **4-camera evaluation background**: on CSI0 (`/i2c@21120000`), the stock firmware defined four `status = "okay"` evaluation sensor candidates (`sc450ai@30` at lines `1564-1587`, `sc530ai@32` at `1589-1612`, `gc2093@37` at `1614-1637`, and `sc235hai@30` at `1663-1686`) alongside `imx415@37` (`1540-1562`) and `gc8613@31` (`1639-1661`), while CSI1 (`/i2c@21130000`) originally held `rk628-csi@50`. To fit within the stock U-Boot FDT slot (`build.py:62-66,138-139`), `build.py` removed `sc450ai@30` and `sc235hai@30` while retaining `imx415@37`, `sc530ai@32`, `gc2093@37`, and `gc8613@31` on CSI0 (`dual-camera-v2.dts:1512-1623`) and placing `gc2093@37` on CSI1 (`dual-camera-v2.dts:1638-1661`).
  - `dual-camera-v2.dts:10-22` vs `836-848`: `rkvpss-vir1` appears in the DTS before `rkvpss-vir0`, causing the kernel alias inversion (`rkvpss-vir1` -> `model rkvpss0`, `rkvpss-vir0` -> `model rkvpss1`) observed on the live board.
- **`log/log2026-11-24.txt`** (33 lines): Windows flashing-tool errors (`Error: failed to stat config.ini, err=2`, `Error:RKU_Read failed,err=-9`, `Error: RKU_ReadLBA failed, err=-4`) before switching to macOS `rkdeveloptool` Maskrom flashing.

### 1.2 Reference Hardware Pack (`/Users/aog/Desktop/1126b/RV1126B-IPC50 市场发布包/`)
- **`02 硬件图纸/摄像头模组图纸/`**: Contains mechanical/pinout drawings for four camera modules evaluated with the IPC50 board: `IMX307`, `IMX415`, `SC450AI`, and `IMX335`.
- **`07 器件规格书/Sensor板/`**: Contains 14 sensor datasheets and bringup PDFs covering `GC2093`, `SC530AI`, `SC450AI`, `IMX415`, `GC2095+GC2053`, `IMX307`, `IMX335`, and `SC850SL`.
- **`05 固件与工具/烧录固件/32位系统/`**: Stock firmware `IPC IMX415-SC450AI+屏幕显示固件 -> update_32bit-260808.img` (referenced in Codex session `rollout-2026-11-22...jsonl` line `243`).
- **`01 产品手册/重要！！！软件WIKI地址.txt:1`**: `https://www.yuque.com/qotone/favsu8/wqn8r667s2vxm791`.

### 1.3 Prior Single-Camera `facetracking` (AI LED) History
- **Codex SQLite History** (`~/.codex/thread_history_1.sqlite`, `thread_id=01a00144-1018-7680-9481-a7e66a8ef054`, timestamps `1786863023451..1787700524249`, Aug 2026) and **`/Users/aog/Desktop/1126b/RV1126B-IPC50 市场发布包/工作进展与工作原理.md`** (`lines 4, 41, 125-126, 162-170`):
  - The earlier AI LED board (`192.168.10.101`, ADB `62fe3aa2952df8a0`) used a **single IMX415** (4K `3840x2160`, later calibrated with a 2mm lens `fx=1379.3` without an IR-cut filter, `NIR_facetracking/README.md`).
  - **`工作进展与工作原理.md:41`**: Stereo triangulation (`"方案 C：双目三角化"`) was explicitly evaluated and deferred in favor of monocular `solvePnP` + 3D template (`"方案 A"`) solely because only one camera was connected and RV1126B CPU/NPU compute was constrained.
  - **`工作进展与工作原理.md:125-126, 162-170`**: Early direct V4L2 capture attempts failed with severe under-exposure when `rkipc` 3A was stopped (mean luma `33` vs `124`) and hit `rkcif-mipi-lvds` `fifo overflow` crashes when repeatedly opening/closing V4L2 nodes; `NIR_facetracking` solved this for single-camera streaming via `LD_PRELOAD libnv12hook.so` inside `rkipc` (`facemesh_v2/nv12_capture/nv12_shm.py`).
  - **Core Monocular Limitation (`NIR_facetracking/facemesh_v2/tools/verify_template_shape.py:10-17` & `face_pose.py:20-22`)**: Monocular PnP has an unobservable scale direction (`s` and `1/s` yield identical 2D projections), relies on a fixed `86.6 mm` outer-eye anchor (`33 <-> 263`), suffers `10-20%` depth error when a subject's facial proportions differ from the generic template, and exhibits `2.14 px` (32-pt) to `2.53 px` (468-pt) median reprojection residuals.

### 1.4 November 2026 RV1126B Dual-Camera Bringup Sessions (`~/.codex/sessions/2026/11/`)
1. **`~/.codex/sessions/2026/11/21/rollout-2026-11-21T19-23-39-01a1fdd9-0184-79f3-963a-c5647086fead.jsonl`** (`lines 13, 24-36, 104`):
   - Confirmed `/Users/aog/Desktop/facetracking/NIR_facetracking` originated from `https://github.com/jiajiehe/NIR_facetracking` (`main`, commit `a5a16c7`).
2. **`~/.codex/sessions/2026/11/22/rollout-2026-11-22T22-41-27-01a203b4-7469-72b2-beb1-1e7deb86b253.jsonl`** (867 lines):
   - `L39 [2026-11-22T14:41:57.169Z]`: Enumerated USB ADB device `3e3544311e0fa78f` (`Rockchip RV1126B XIAOYU 50IPC V10 Board`).
   - `L243 [2026-11-22T14:50:44.706Z]`, `L289`: Built `rkdeveloptool` on Apple Silicon and verified Maskrom USB ID `2207:110f` for flashing `update_32bit-260808.img`.
   - `L494..L577 [2026-11-22T15:28..15:38Z]`: Configured Wi-Fi (`ZTE_132746`, `192.168.0.23`, static `192.168.10.103`, SSH `root`/`root`). (In the current environment `eth0`/`wlan0` have no assigned IP; USB ADB `3e3544311e0fa78f` is the active transport.)
   - `L653 [2026-11-22T16:03:59.796Z]`, `L746 [2026-11-23T15:20:18.920Z]`, `L775`: Initial dual-camera connection triggered rapid board overheating; hardware manual §5.1 (PDF p.31) warns FPC connectors have dual-sided contacts so reverse-inserted FPC cables short power rails.
   - `L818 [2026-11-23T16:10:07.334Z]`: First verified `GC2093` (`1920x1080@30fps`) stream via `rtsp://192.168.0.23/live/0` at `36.5 °C` CPU temperature.
3. **`~/.codex/sessions/2026/11/24/rollout-2026-11-24T00-22-01-01a203b4-7469-72b2-beb1-1e7deb86b253_01a20936-e1a9-7141-8c7e-f239d16a0bb9.jsonl`** (301 lines):
   - `L81..L124`, `L124..L298 [2026-11-23T16:26..16:41Z]`: Resolved gray-frame test (lens cap), configured `640x480@30` sub-stream, deployed `/userdata/webrtc/mediamtx` (`:8889/camera/`), and encountered `sc530ai`/`gc2093` `rkvpss` interactions.

---

## 2. Open-Source & Industry Survey (Stereo 3D Head Modeling)

### 2.1 Candidate Repositories & Libraries Evaluated

| Project / Library | URL | License | Stack | Capabilities & Relevance | Tradeoffs / Caveats |
|---|---|---|---|---|---|
| **Google AI Edge MediaPipe** | https://github.com/google-ai-edge/mediapipe | Apache-2.0 | Python/C++, TFLite | 468/478 face landmarks (`FaceLandmarker`), `canonical_face_model.obj` (468 verts, 898 faces) | `mediapipe>=1.0` (`1.2.3`) removed `mp.solutions`; `.task` weights are downloaded separately |
| **MediaPipe FaceMesh ONNX** | https://github.com/yakhyo/mediapipe-face-mesh-onnx | MIT-style | ONNX Runtime, OpenCV | Pure ONNX port of BlazeFace + 468 FaceMesh | Also compatible with `NIR_facetracking/facemesh/facemesh.onnx` |
| **Rockchip RKNN Model Zoo** | https://github.com/airockchip/rknn_model_zoo | Apache-2.0 | `rknn-toolkit2`, `librknnrt` | RV1126B NPU inference (`RetinaFace_mobile320`) | `.rknn` compilation requires x86_64 Linux (no macOS arm64 wheel; no Docker on host) |
| **OpenCV** | https://github.com/opencv/opencv | Apache-2.0 | C++ / Python (`cv2`) | `calibrateCamera`, `stereoCalibrate`, `triangulatePoints`, `StereoSGBM`, `solvePnP(SQPNP/RefineLM)` | Standard `stereoCalibrate` assumes common `imageSize`; asymmetric rigs need per-cam intrinsics + shared-3D BA or virtual rectification |
| **Multi-View MediaPipe 3D** | https://github.com/TemugeB/bodypose3d & https://github.com/Yuri-Vlasqz/3D_Human_Pose_MediaPipe | MIT | Python, OpenCV, MediaPipe | Dual-camera calibration + `cv2.triangulatePoints` | Built for body pose; geometry pipeline transfers directly to 468 facial landmarks |
| **Open3D** | https://github.com/isl-org/Open3D | MIT | C++ / Python (`open3d`) | Point cloud outlier filtering, normal estimation, Poisson reconstruction | Host-only (~100 MB+ native binary), runs natively on Apple M3 arm64 |
| **Optimal-Step NRICP** | https://github.com/golkir/optimal-step-nonrigid-icp | MIT | Python, Open3D, SciPy | Amberg et al. Non-Rigid ICP with landmark anchors | Deforms template head mesh to sparse 468 + dense stereo cloud |
| **LandmarkDiff / TPS** | https://github.com/dreamlessx/LandmarkDiff-public | MIT | Python, SciPy | Thin-plate spline warping driven by MediaPipe landmarks | Lightweight alternative via `scipy.interpolate.RBFInterpolator` |
| **HITNet ONNX Stereo** | https://github.com/ibaiGorordo/ONNX-HITNET-Stereo-Depth-Estimation | Apache-2.0 / MIT | ONNX Runtime, OpenCV | Learned dense stereo disparity | Requires equal-resolution rectified pairs |
| **RAFT-Stereo / CREStereo / FoundationStereo** | `princeton-vl/RAFT-Stereo`, `megvii-research/CREStereo`, `NVlabs/FoundationStereo` | BSD-3 / Apache-2.0 / NVIDIA | PyTorch / CUDA | High-accuracy dense stereo on smooth skin | Primarily NVIDIA CUDA; slow/unsupported without CUDA on macOS |
| **3DDFA_V2 / 3DDFA-V3** | `cleardusk/3DDFA_V2`, `wang-zidu/3DDFA-V3` | MIT (code) | PyTorch / `nvdiffrast` | 3DMM face alignment | BFM/3DMM base assets have non-commercial licenses; `nvdiffrast` requires CUDA |
| **FLAME / DECA / EMOCA / TEMPEH** | `TimoBolkart/FLAME-Universe`, `yfeng95/DECA`, `TimoBolkart/TEMPEH` | **Non-commercial** (FLAME) | PyTorch, `pytorch3d` | Expressive 5,023-vertex full-head + neck mesh | Commercial license required from Max Planck Society; `pytorch3d` painful on macOS arm64 |
| **COLMAP / OpenMVG** | `colmap/colmap`, `openMVG/openMVG` | New BSD / MPL-2.0 | C++ (`cmake`) | Multi-view SfM + MVS | Requires `cmake` (absent on host) and >10 textured views; poor on 2-view smooth skin |

---

## 3. Architecture Comparison & Selection Rationale

### 3.1 Four Architectural Candidates Evaluated

1. **Arch 1 — Dual-View 2D 468-Landmark Triangulation + Regularized Template Fitting (Selected Core)**:
   - Detects 2D facial landmarks independently in each camera's native pixel space (`2880x1616` for `sc530ai`, `1920x1080` for `gc2093`) with **zero resampling loss**, undistorts rays via independent `(K0, D0)` and `(K1, D1)`, solves metric 3D positions via DLT + Huber-robust 2-view bundle adjustment, and fits a personalized metric `CANONICAL_MM (468,3)` model with Laplacian regularization toward the MediaPipe prior for occluded vertices.
   - **Why selected**: Directly produces the exact `468`-vertex `CANONICAL_MM`, `NORMALS`, `AREA_MM2`, `MODEL5`, and `PNP_IDX` contract required by `NIR_facetracking`, eliminates monocular scale ambiguity using stereo baseline `||T_mm||`, runs in milliseconds–seconds on Apple M3 arm64 using permissive Apache-2.0/MIT/BSD dependencies (`opencv-python`, `mediapipe`, `scipy`, `numpy`, `onnxruntime`).

2. **Arch 2 — Virtual Rectification + Dense Stereo (`StereoSGBM`) + `Open3D` Surface Mesh (Selected Complement)**:
   - Resamples both heterogeneous streams into a common virtual rectified coordinate frame (`cv2.stereoRectify` + `initUndistortRectifyMap`), computes dense disparity (`StereoSGBM`), projects to a metric 3D point cloud inside the head ROI, and fuses with the 468-landmark face patch + `RBFInterpolator`/TPS template warping via `Open3D` / `Trimesh` to export a complete `head_mesh.ply`.
   - **Why complementary rather than standalone**: SGBM struggles on textureless skin regions and cannot label MediaPipe's 468 anatomical indices by itself, whereas pairing Arch 1 (468 metric anchors) with Arch 2 (dense surface + `.ply` mesh) provides both exact `facetracking` landmark tables and dense 3D geometry.

3. **Arch 3 — 3DMM / FLAME / 3DDFA Regression + Stereo Scale**:
   - Rejected as primary core due to **non-commercial license restrictions** on FLAME/BFM weights, CUDA/`pytorch3d`/`nvdiffrast` build barriers on macOS arm64, and loss of direct 1-to-1 MediaPipe 468 topology without extra NRICP registration.

4. **Arch 4 — Edge-Only RV1126B Deployment vs. Hybrid Edge-Capture + Host-Modeling (Selected Split)**:
   - On-board RV1126B has **no `python3`**, `1 GB` RAM, a single AIISP context (`rkaiisp-vir0`), and a `dual-camera-v2.dts` `rkvpss0`/`rkvpss1` alias inversion (`21d20000.vpss` PM `-22` lockup on `rkvpss` teardown hazards). Meanwhile, the macOS Apple M3 host lacks `cmake`/`docker`/`rknn-toolkit2` for `.rknn` compilation, while `NIR_facetracking` already deploys `facemesh.rknn` on RV1126B and consumes static calibrated `canonical_face_mm.py` / `.npz` tables.
   - **Selected Hybrid Split**: RV1126B handles safe dual-MIPI raw VICAP acquisition over USB ADB (`FrameSource`), while the host Python `.venv` performs calibration, dual-view landmarking, triangulation, personalized 3D head modeling, and `.ply`/`.npz`/`.json`/`.py` export.
