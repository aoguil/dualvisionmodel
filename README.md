# dualvisionmodel

Heterogeneous stereo 3D head modeling on Rockchip **RV1126B** (`m00_f_sc530ai 3-0032` + `m01_f_gc2093 4-0037`) producing metric 468-landmark personalized head models and dense `.ply` meshes drop-in compatible with `/Users/aog/Desktop/facetracking/NIR_facetracking`.

## 快速启动：日常一键全启动（RV1126B + Mac Web Studio）

### 1. 新 MacBook 首次安装环境
```bash
git clone https://github.com/aoguil/dualvisionmodel.git
cd dualvisionmodel
uv sync --locked --group dev
```
确认能免密 SSH 连上板子（默认 IP `192.168.10.103`，密钥 `~/.ssh/rv1126b_ed25519`）。

### 2. 日常一键全启动（板端 `dualvisiond` + Mac Web Studio 一起拉起）
RV1126B 上电后，在项目根目录执行：
```bash
./scripts/start_virtual_spot.sh --no-build --open
```
> 若改了 C 代码需要重新交叉编译板端程序，去掉 `--no-build` 即可。

脚本会自动完成：
- 安全停掉板端 `rkipc` 并下发/启动 `dualvisiond`（含实测光轴 `captures/optical_axis.json`、UART 电机/灯光、IR-CUT GPIO 控制）；
- 同时在本机拉起 Mac Web Studio（`http://127.0.0.1:8765/`）并自动弹出浏览器；
- 用完按 `Ctrl+C` 会自动清理并恢复板端状态。

### 3. 板子已经在跑，只想单独启动 Mac Web Studio
```bash
.venv/bin/python scripts/run_dualvision.py studio \
  --host 127.0.0.1 --port 8765 \
  --daemon-url http://192.168.10.103:8765 \
  --calib captures/stereo.json
```

### 4. 统一网页入口（总目录 + 顶部导航栏互通）
- **总目录**：`http://127.0.0.1:8765/` 或 `http://192.168.10.103:8765/`（两个入口打开页面完全一致）
  - **🎯 虚拟光点 & 人脸追随**：`/virtual-spot`（需 Mac Web Studio）
  - **🕹️ 手动控电机 / 灯 / IR-CUT**：`http://192.168.10.103:8765/manual`（板端直出，脱离 Mac 也能直接用）
  - **📐 双目相机标定**：`/formal-calib`（需 Mac Web Studio）
  - **🔦 近红外光轴标定**：`/optical-axis`（需 Mac Web Studio）
  - **🛠️ 开发者 / 进阶**：顶部导航栏下拉菜单收纳历史工程页（`/legacy-studio`、`/head-trial`、`/voa-preview`、`/motion`）

## Architecture Overview

- **Hybrid Edge-Capture + Host-Modeling Split**:
  - **RV1126B Edge Board** (`adb -s 3e3544311e0fa78f`): Captures simultaneous finite 10-bit raw VICAP streams (`sc530ai` `2880x1616 BG10` on `/dev/video1` + `gc2093` `1920x1080 RG10` on `/dev/video12`) while safely managing `rkipc` and `21d20000.vpss` runtime PM state (`RkLunch-stop.sh` + `sleep 2` settle + `start-stop-daemon` restore).
  - **Host Modeling Pipeline** (`uv` Python `3.11.15` on macOS Apple Silicon):
    1. `src/dualvision/canonical_assets.py` — Exact MediaPipe 468-vertex canonical coordinates, `TESSELATION (2556,2)`, `CANONICAL_TRIANGLES (898,3)`, `PNP_IDX (32,)`, `MODEL5`, normals, and barycentric dual areas matching `NIR_facetracking/facemesh_v2`.
    2. `src/dualvision/capture.py` — `FrameSource`, `RV1126BAdbFrameSource` (`LE40_10bit` unpacking, Bayer demosaic, gray-world WB/gamma, post-demosaic flip normalization, Hungarian timestamp pairing `<= 16.7 ms`), and `FixtureFrameSource`.
    3. `calibration.py`, `landmarks.py`, and `triangulation.py` — Native-resolution ChArUco/chessboard calibration, common virtual rectification, dual-view MediaPipe Face Landmarker, and robust metric triangulation.
    4. `head_model.py` and `exporter.py` — Personalized 468-point template, OpenCV pose, SGBM-supported face surface, posterior head prior, and JSON/NPZ/Python/PLY exports.

## Host Environment & Verified Wheel Versions

Managed via `uv` (`pyproject.toml`, `requires-python = ">=3.10,<3.12"`). Verified in `.venv`:
- `python`: `3.11.15` (`arm64` macOS)
- `numpy`: `2.4.6`
- `scipy`: `1.17.1`
- `opencv-python`: `5.1.0`
- `mediapipe`: `1.2.3` (`mp.tasks.vision.FaceLandmarker` / `FaceLandmarksConnections`)
- `open3d`: `0.20.0`
- `trimesh`: `5.2.2`
- `onnxruntime`: `1.32.0`
- `pytest`: `9.2.0`

## Quickstart & Commands

```bash
uv sync --locked --group dev
uv run --locked python scripts/run_dualvision.py --source synthetic \
  --subject-id example --output-dir outputs/example
uv run --locked python scripts/verify_e2e.py --mode synthetic --output-dir outputs/example
```

`--source synthetic` measures geometry against a known rig and noisy simulated stereo pixels. The four output files contain a 468×3 millimeter template, its OpenCV pose, and a triangle mesh. `--source fixture` and `--source live-adb` run the pinned [MediaPipe Face Landmarker](assets/models/README.md) on images by default. An explicit `--observations` file can replay 2D measurements with `--source fixture`.

### Capture and model a subject

1. Fix the two cameras in place. Print the [7×5 ChArUco target](artifacts/acceptance/calibration_target/charuco_7x5_A4.pdf) at 100% on A4 landscape paper, mount it flat, and measure the squares and markers. Update a copy of [board.json](artifacts/acceptance/calibration_target/board.json) if the printed dimensions differ.
2. Capture 12–20 stationary target poses. Include different distances and tilts, and place the board at the center and edges of the common field of view. Repeat the first command once per pose. Each run appends a timestamped native-resolution pair.
3. Calibrate, then capture a single subject with a neutral expression, good light, and both eyes, nose, and chin visible to both cameras. Hold still during each burst because the 30 fps sensors pair by timestamps.

```bash
# USB ADB (default)
uv run --locked python scripts/run_dualvision.py capture --output-dir captures/board
uv run --locked python scripts/run_dualvision.py calibrate --input-dir captures/board \
  --board-config artifacts/acceptance/calibration_target/board.json --output captures/stereo.json
uv run --locked python scripts/run_dualvision.py --source live-adb --calib captures/stereo.json \
  --subject-id subject01 --output-dir outputs/subject01
uv run --locked python scripts/verify_e2e.py --mode bundle --output-dir outputs/subject01

# Wi-Fi/LAN SSH (no USB cable needed; defaults to root & ~/.ssh/rv1126b_ed25519 if present)
# Interactive guided ChArUco board capture (checks corner visibility & pairs per pose) + binary DVSC export
uv run --locked python scripts/run_dualvision.py capture --ssh-host 192.168.0.23 \
  --guided --pairs 15 --board-config artifacts/acceptance/calibration_target/board.json \
  --output-dir captures/board
uv run --locked python scripts/run_dualvision.py calibrate --input-dir captures/board \
  --board-config artifacts/acceptance/calibration_target/board.json \
  --output captures/stereo.json --bin-output captures/stereo.dvsc
uv run --locked python scripts/run_dualvision.py --source live-ssh --ssh-host 192.168.0.23 \
  --calib captures/stereo.json --subject-id subject01 --output-dir outputs/subject01
```

To replay saved subject frames, use `--source fixture --input-dir captures/subject` with the same calibration. The live pipeline considers three candidate pairs by default and exports the pose and shape from the pair with the most valid matches. The PLY uses SGBM support where both rectified views agree and a scaled head prior for the posterior surface. The JSON reports support and errors.

### Full Head + Neck Modeling & Tracking (Route 1, Frontal + ±90° Profile + Neck)

```bash
# End-to-end synthetic multi-view head+neck modeling & all-angle verification
uv run --locked python scripts/run_dualvision.py head-model --source synthetic-multiview \
  --subject-id head_demo --output-dir artifacts/acceptance/head_neck_demo
uv run --locked python scripts/verify_e2e.py --mode head-neck \
  --output-dir artifacts/acceptance/head_neck_demo \
  --nir-dir /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2

# Guided 5-view live multi-view head+neck scan over Wi-Fi SSH (with --save-scan-dir + --open-viewer + optional --basis /path/to/generic_model.pkl)
uv run --locked python scripts/run_dualvision.py head-model --source live-ssh --ssh-host 192.168.0.23 \
  --calib captures/stereo.json --pairs 5 --guided --save-scan-dir captures/subject01_scan \
  --subject-id subject01 --output-dir outputs/subject01_head --open-viewer

# Open offline 3D WebGL viewer in browser for any existing scan bundle or .ply/.npz/.bin file
uv run --locked python scripts/run_dualvision.py view --input-dir artifacts/acceptance/head_neck_demo

# Launch interactive browser Web Studio to preview RV1126B cameras, calibrate, scan your face, and view 3D photo-textured mesh
uv run --locked python scripts/run_dualvision.py studio --ssh-host 192.168.0.23
```

### Real-time tracking, eye-safety aiming and RV1126B deployment

```bash
# 6DoF head+neck tracking + gimbal aim + eye-safety verdict (OK >= 30 mm, WARN 10-30 mm, STOP < 10 mm)
uv run --locked python scripts/run_dualvision.py track --source synthetic-multiview \
  --backend edge-host --target neck_front --output-dir artifacts/acceptance/track_demo
uv run --locked python scripts/run_dualvision.py track --source live-ssh --ssh-host 192.168.0.23 \
  --profile outputs/subject01_head --calib captures/stereo.json --backend python --target forehead_center

# Stage (and optionally upload over SSH + verify with PING/--bench) the on-board tracking bundle
make -C edge all
uv run --locked python scripts/run_dualvision.py deploy --model-dir outputs/subject01_head \
  --calib captures/stereo.json --ssh-host 192.168.0.23
# On the board: /userdata/dualvision/run_tracker.sh speaks the line protocol PING / TARGET / FRAME / QUIT on stdin/stdout
```

The Web Studio has a fourth tab (**4. 追踪 & 板端部署**) with live tracking, an offline 5-view simulator, bundle staging and one-click SSH deployment.

### Hardware and NIR checks

```bash
uv run --locked python scripts/check_rv1126b_dualcam.py --output-dir artifacts/hw_recheck
uv run --locked python scripts/check_rv1126b_dualcam.py --ssh-host 192.168.0.23 --output-dir artifacts/hw_check_ssh
uv run --locked python scripts/verify_e2e.py --mode live --ssh-host 192.168.0.23 --hardware-dir artifacts/acceptance/rv1126b_ssh
uv run --locked python scripts/verify_e2e.py --mode synthetic --output-dir outputs/example \
  --nir-dir /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2
# Extract DVHB binary basis + TFLite sub-models & run live Cortex-A53 + dual-RKNN 30 FPS benchmark
uv run --locked python scripts/prepare_rknn_models.py
uv run --locked python scripts/bench_rv1126b_edge.py --ssh-host 192.168.0.23 \
  --rknn-model /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2/models/RetinaFace_mobile320.rknn \
  --rknn-model /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh/facemesh.rknn
GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 uv run --locked pytest -q
```

The full suite includes two tests that use USB ADB and temporarily stop `rkipc`. For an offline run, use `pytest -q -m 'not live_adb'` with the same environment. See the [acceptance record](docs/ACCEPTANCE.md) for measured results and the data needed to validate a real subject.

## Documentation

- [`docs/RESEARCH_AND_BACKGROUND.md`](docs/RESEARCH_AND_BACKGROUND.md) — Codex/workspace 4-camera & RV1126B history, GitHub/industry survey, and 4-architecture selection rationale.
- [`docs/INTERFACE_SPEC.md`](docs/INTERFACE_SPEC.md) — `FrameSource`, `StereoCalibration`, `head_model.json`, `head_landmarks_468.npz`, `canonical_face_mm_personalized.py`, `head_mesh.ply`, and `NIR_facetracking` contract.
- [`docs/HARDWARE_VERIFICATION.md`](docs/HARDWARE_VERIFICATION.md) — Live RV1126B topology, `LE40_10bit` layout, `rkvpss` PM `-22` root cause & safe restore protocol, and measured sync/image diagnostics (`artifacts/hw_check/hw_check_report.json`).
- [`docs/RV1126B_FULL_HEAD_ROUTE1.md`](docs/RV1126B_FULL_HEAD_ROUTE1.md) — Route-1 on-device full head+ears+neck basis, multi-view ±80° profile & neck tracking, `DVHP`/`DVHB`/`DVSC` binary formats, on-device `--enroll`/`--track2d`, and measured `18.33 ms` combined dual-NPU + C99 30 FPS RV1126B benchmarks.
