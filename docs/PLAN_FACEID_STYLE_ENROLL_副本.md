# 执行计划：Face ID 式转头录入 → 个人 3D 头模 → 网页显示

> 执行方：Antigravity　|　编写日期：2026-11-30　|　仓库：`~/Desktop/dualvisionmodel`
> 执行前请完整阅读本文件，再阅读 `README.md`、`docs/HARDWARE_VERIFICATION.md`、`docs/RV1126B_FULL_HEAD_ROUTE1.md`。

## 0. 目标与结论

**用户诉求**：设备放在桌面上（约 60 cm），用户登录时像 Apple Face ID 一样向左、右、上、下转头，设备自动建立该用户的 3D 头模，并在网页上显示。先在用户本人身上演练一次。

**可行性结论：可行，而且仓库里约 80% 的链路已经存在。** 现有代码已具备：

| 能力 | 已有实现 |
|---|---|
| RV1126B 双目同步抓帧（SC530AI + GC2093，SSH/ADB） | `src/dualvision/capture.py` → `RV1126BSshFrameSource` |
| ChArUco 双目标定（异构分辨率） | `src/dualvision/calibration.py`，`run_dualvision.py capture/calibrate --guided` |
| 多视角头颈拟合（ICT 参数化头模 24 个形状模态 + 立体点云 + MediaPipe 468 点 + 侧脸锚点） | `src/dualvision/head_multiview.py` → `extract_multiview_observations` / `fit_multiview_head_neck` |
| 导出 + 真人贴图 WebGL 网页查看器 | `src/dualvision/web_viewer.py`、`exporter.py` |
| 浏览器 Web Studio（预览/标定/5 姿态拍摄/重建/查看） | `src/dualvision/web_studio.py`，`run_dualvision.py studio` |

**缺口**（本计划要补的）：

1. 现在的 Studio 是“5 个固定姿态、逐张按按钮拍”，每拍一张都要停/启一次 `rkipc`（数秒）。不是 Face ID 那种连续转头、自动判断覆盖率的体验。
2. **真机还没有用真人跑通过**：`artifacts/acceptance/rv1126b_ssh/cam0_sc530ai_latest.png` 几乎是一张灰图（像素标准差 1.5），见 Phase 0。
3. 仓库内还没有真实标定文件（`captures/stereo.json` 不存在），全部精度数据都来自合成数据。

**和 Face ID 的本质区别（需要让用户知道）**：Face ID 靠红外点阵投射器主动测深；我们是被动双目 + 参数化头模拟合。脸部、两颊、下巴由双目实测；头顶/后脑主要来自统计先验（不是实测）。这对“跟踪头部 + 锁定脸部关键点”足够，但它是**建模**而不是**身份认证/防伪**。

## 1. 范围

**本计划内**：Phase 0 硬件就绪 → Phase 1 用现有 5 姿态流程演练出第一个真人头模 → Phase 2 实现 Face ID 式连续转头录入 → Phase 3 验证与文档。

**不在本计划内**：身份认证/活体防伪、板端（C99）全流程录入的改造、NIR 补光方案、更换镜头或基线。

## 2. 约束与注意事项（执行全程遵守）

- 使用 `uv run --locked ...`；Python 3.11 `.venv` 已存在。不要改 `uv.lock` 之外的依赖版本，除非某任务明确需要并说明理由。
- **板端安全协议必须保留**：停 `rkipc` → 等 `21d20000.vpss` 变 `suspended` → 抓帧 → `finally` 中恢复 `rkipc` 并确认 VPSS `active`。详见 `docs/HARDWARE_VERIFICATION.md §3`。不要在流还在跑时 kill `v4l2-ctl`（会导致 VPSS PM `-22`，只能重启板子）。
- 不修改 `/Users/aog/Desktop/facetracking/NIR_facetracking` 下的任何文件（只读兼容性检查）。
- 人脸图像属于生物特征数据：只保存在本机 `captures/`、`outputs/`，不上传任何外部服务。
- 现有测试必须保持通过：`GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 uv run --locked pytest -q -m 'not live_adb'`（基线：115 passed）。
- 现有 API（`FrameSource.capture_pair/capture_sequence`、5 槽位 Studio）保持向后兼容；新功能以新增为主。

## 3. 待用户确认的决策（不阻塞，先按默认值执行）

| # | 问题 | 默认假设 |
|---|---|---|
| D1 | 两个摄像头实际基线是多少？ | 项目记录是 **40 mm**，但合成数据用 82 mm。以 Phase 0 标定得到的 `baseline_mm` 为准，并与尺子实测对比。 |
| D2 | 板子连接方式 | Wi‑Fi SSH `192.168.0.23`；若慢则改 USB ADB（`--use-adb`）。 |
| D3 | 录入时长目标 | ≤ 30 秒内完成覆盖。 |

---

## Phase 0 — 硬件就绪（演练前必须完成）

### T0.1 板子连通性与双目视场检查
- 执行：`uv run --locked python scripts/check_rv1126b_dualcam.py --ssh-host 192.168.0.23 --output-dir artifacts/hw_check_ssh`
- 让用户坐在设备前 60 cm，再抓一对图，**目视确认两个摄像头都能完整看到人脸**（`cam1_gc2093` 最近一次画面拍的是笔记本键盘，朝向可能和 cam0 不一致）。
- **验收**：`all_passed = true`；两张图里都能看到用户整张脸，脸在画面中宽度 ≥ 250 px。

### T0.2 修复图像质量（当前阻塞项）
现状证据：`artifacts/acceptance/rv1126b_ssh/hw_check_report.json` 中 cam0 `raw10_mean ≈ 66 / 1023`、`exposure = 50`（上限 1645）、`analogue_gain = 64`；处理后图像标准差只有 1.5，基本是 sensor 黑电平被拉伸成的灰雾。cam1 同样发灰。
- 文件：`src/dualvision/capture.py`、`src/dualvision/cli.py`
- 改动：
  1. `demosaic_and_normalize_raw10` 的调用处（约 `capture.py:893/901`）传入真实黑电平。黑电平用每帧最暗 0.1% 分位估计，或按 10‑bit 常见值 64 作为默认；做成 `CAM0_DEFAULTS/CAM1_DEFAULTS` 里的可配置项。
  2. 为 `studio`、`capture`、`head-model` 三个子命令新增 `--cam0-exposure --cam0-gain --cam1-exposure --cam1-gain` 参数，透传到 `RV1126BSshFrameSource/RV1126BAdbFrameSource`（构造函数已支持这些参数，只是 CLI 没暴露）。
  3. 写一个小工具 `scripts/tune_exposure.py`：扫几档 exposure/gain，各抓一对，打印每档的 raw 均值、饱和比例、脸部区域对比度和 MediaPipe 是否检出，推荐一组值写入 `captures/exposure.json`；Studio 启动时若有此文件则自动读取。
- **验收**：用户坐在 60 cm 处，两路处理后图像脸部区域标准差 > 25、饱和像素 < 1%，`DualViewLandmarkDetector.detect_pair` 两路都检出人脸；新增单测覆盖黑电平扣除（合成 raw 输入 → 预期输出）。

### T0.3 真实双目标定
- 按 README “Capture and model a subject” 执行：打印 `artifacts/acceptance/calibration_target/charuco_7x5_A4.pdf`（100% 比例），**用尺子测量实际方格/marker 边长**，如与 `board.json` 不同则复制一份改尺寸。
- `run_dualvision.py capture --ssh-host 192.168.0.23 --guided --pairs 15 ... --output-dir captures/board`，标定板覆盖 40–80 cm 距离、画面中心与四角、不同倾角。
- `run_dualvision.py calibrate ... --output captures/stereo.json --bin-output captures/stereo.dvsc`
- **验收**：`stereo_rms_px < 0.5`；`epipolar_median_px < 0.5`；`baseline_mm` 与尺子量的两镜头光心距离相差 ≤ 2 mm（把两个数字都记进 `docs/ACCEPTANCE.md`，回答 D1）。

---

## Phase 1 — 用现有流程先演练出第一个真人头模

目的：在写新功能之前，先证明“真人 → 3D 头模 → 网页”整条链路在真机上通，并暴露真实数据下的问题。

### T1.1 5 姿态演练
- 执行：`uv run --locked python scripts/run_dualvision.py studio --ssh-host 192.168.0.23 --calib captures/stereo.json`（加上 T0.2 的曝光参数）
- 在浏览器里依次拍 5 个槽位（正面 / 右转 50° / 左转 50° / 大侧脸 75° / 抬头 20°），点“重建”（mode = `head_neck`），自动打开 `/viewer/<subject_id>`。
- **验收**：
  - 网页查看器能旋转查看带真人贴图的 3D 头模；
  - `outputs/<sid>/` 下有 `head_model.json`、`head_mesh.ply`、`head_neck_profile.bin`、`head_landmarks_468.npz`；
  - 用尺子量用户外眼角距离（33↔263），模型值相差 ≤ 3 mm；
  - `surface_fit_rmse_mm < 2.0`；
  - `uv run --locked python scripts/verify_e2e.py --mode bundle --output-dir outputs/<sid>` 通过；
  - NIR 兼容：`--nir-dir /Users/aog/Desktop/facetracking/NIR_facetracking/facemesh_v2` 检查 PASS。

### T1.2 记录真实数据问题
- 将 5 组原始图像（`captures/scans/<sid>/`）作为后续回放夹具保留（不提交到公开仓库）。
- 在 `docs/ACCEPTANCE.md` 新增“真人演练”一节：每个视角两路是否检出人脸、`sync_delta_ms`、拟合误差、每次抓帧耗时、遇到的失败及处理。
- **如果某个视角失败**（例如 75° 侧脸 MediaPipe 丢失），记录下来，作为 Phase 2 覆盖区设计的输入，不要在这里硬修。

---

## Phase 2 — Face ID 式连续转头录入

### 设计概要

```
[浏览器] 开始录入 ─► POST /api/sweep/start
   │                         │
   │                  SweepSession（后台线程）
   │                    1. 持有板端抓帧会话：只停一次 rkipc
   │                    2. 循环：短突发抓 1 对 → 拉回主机
   │                    3. 快速分析：人脸检测、头部 yaw/pitch、清晰度、角速度
   │                    4. 覆盖网格：落入哪个角度区间、是否比已有关键帧更好
   │                    5. 覆盖完成或超时 → 停止、恢复 rkipc
   │                    6. 关键帧写入扫描目录 → 调用现有 start_reconstruct(head_neck)
   ◄── GET /api/sweep/status（环形进度 + 当前提示 + 缩略图）
   ◄── 完成后跳转 /viewer/<sid>
```

### T2.1 板端“保持会话”抓帧（capture.py 重构，最关键）
- 文件：`src/dualvision/capture.py`
- 现状：`_capture_sequence_locked` 每次调用都会 停 rkipc → 抓帧 → 恢复 rkipc，单对耗时数秒。
- 改动：把它拆成可复用的上下文管理器，例如：
  ```python
  with source.hold_capture_session() as sess:   # 拿锁 + 停 rkipc 一次 + 设置曝光
      pair = sess.burst()                        # 只做 v4l2-ctl 短突发 + 选帧拉取
      ...
  # 退出时：清理 /tmp/cam*、恢复 rkipc、确认 VPSS active、释放锁（异常也要执行）
  ```
  - `burst()` 用较小的 `capture_margin`（启动时间差约 110 ms ≈ 4 帧，默认取 5），只拉回 1 对配对成功的帧（SSH 版已有 `dd` 选帧拉取）。
  - 原有 `capture_sequence()` 改为基于此实现，行为不变。
  - 会话最长时间加保护（默认 60 s 自动结束并恢复）。
- **验收**：
  - 单测（mock `_run_adb_shell`）断言：一次会话内 N 次 `burst()` 只调用一次 `RkLunch-stop.sh`、一次 `start-stop-daemon`；`burst()` 中途抛异常时仍然恢复 rkipc；
  - 真机：连续 15 次 `burst()`，记录平均每对耗时（目标 ≤ 2.5 s/对，SSH；若达不到，记录实测值并试 ADB），会话结束后 VPSS `active`、`/tmp/cam*` 已清理。

### T2.2 每帧快速分析
- 新文件：`src/dualvision/enroll_sweep.py`
- `analyze_pair(pair, detector) -> FrameQuality`：
  - 在 cam0（及 cam1）缩小图上跑 MediaPipe，得到是否检出、bbox；
  - 头部姿态 yaw/pitch/roll：用 `solvePnP` + `canonical_assets.CANONICAL_MM` 的 `PNP_IDX` 32 点和 `stereo.json` 里 cam0 内参（或启用 FaceLandmarker 的 `output_facial_transformation_matrixes`）；
  - 清晰度：脸部 ROI 的拉普拉斯方差；
  - 角速度：与上一帧 yaw/pitch 之差 / 时间差；
  - 侧脸 MediaPipe 丢失时，用 `head_cues.ProfilePoseDetector` 的耳朵/鼻子锚点粗估 yaw。
- **验收**：单测用 `head_synthetic` 生成已知 yaw/pitch 的投影 468 点（不需要图像），姿态估计误差 ≤ 3°。

### T2.3 覆盖网格与关键帧选择
- 同文件 `enroll_sweep.py`：`CoverageGrid`
  - 默认区间（必需）：正面（|yaw|<10°, |pitch|<10°）、左 25–45°、左 45–70°、右 25–45°、右 45–70°、抬头 12–25°、低头 10–20°；
  - 每个区间保留质量分最高的 1–2 对；质量分 = 两路都检出 × 清晰度 × 角速度惩罚（角速度 > 20°/s 直接拒绝：两路相机约 10–12 ms 的时间差下，转得快会让双目看到的是“不同时刻的脸”）；
  - `next_prompt()` 返回中文提示（“请慢慢向左转”“请稍微抬头”…）。
- 关键帧落盘：沿用 `captures/scans/<sid>/slot_<k>_cam{0,1}.png` + 元数据格式，但槽位数从固定 5 个扩展为 N 个，并在元数据里写入估计的 yaw/pitch 和所属区间。
  - 需同步修改 `web_studio.py`：`get_image_bytes` 里的正则 `slot([0-4])`、`clear_scan` 中按 `STUDIO_POSE_PROMPTS` 遍历的逻辑，改为基于元数据的槽位列表。
- **验收**：单测喂入一段合成的 yaw/pitch 序列（含过快片段和未检出帧），断言最终选中的关键帧覆盖所有必需区间、过快帧被拒绝、每区间不超过 2 对。

### T2.4 SweepSession 与 Web API
- 文件：`src/dualvision/enroll_sweep.py`（`SweepSession`）、`src/dualvision/web_studio.py`
- 新接口：
  - `POST /api/sweep/start {subject_id}` → 启动后台线程（与现有 `_job`/`capture_lock` 互斥，已有任务运行时返回错误）；
  - `GET /api/sweep/status` → `{state, covered_bins, missing_bins, prompt, last_thumb_url, pairs_captured, elapsed_s}`；
  - `POST /api/sweep/stop` → 提前结束（安全恢复板端）。
- 覆盖完成后自动调用现有 `StudioSession.start_reconstruct(sid, mode="head_neck")`。
- **验收**：用 `FixtureFrameSource`（回放 T1.2 保存的图或合成图）跑完整个 sweep → reconstruct → viewer，单测断言状态机走完 `running → reconstructing → done`，`viewer_url` 可访问。

### T2.5 前端：Face ID 式录入页
- 文件：`src/dualvision/web_studio.py` 内嵌 HTML/JS（与现有 Studio 风格一致，不引入外部 CDN）
- 新增一个 Tab「Face ID 式录入」：
  - 中间一个圆环，按区间分段，已覆盖的段亮起；
  - 圆环中间显示最新 cam0 缩略图（带人脸框）；
  - 大字提示当前动作；进度、已用时间；“开始”“停止”按钮；
  - 完成后显示“正在建模…”，然后内嵌或跳转 3D 查看器。
- 保留原 5 槽位页，作为兜底。
- **验收**：截图确认页面布局正常；在 fixture 模式下点“开始”能看到圆环逐段点亮并最终出现 3D 头模。

### T2.6 CLI 入口
- `run_dualvision.py enroll --ssh-host ... --calib captures/stereo.json --subject-id <sid> --open-viewer`：终端版 sweep（打印提示），便于无浏览器时调试。
- **验收**：`--source fixture` 模式下命令可跑通并输出 bundle 路径。

---

## Phase 3 — 真机验证与收尾

### T3.1 真人 Face ID 式演练
- 用户坐 60 cm，打开 Studio 新 Tab，按提示转头。
- **验收**：
  - 录入时间 ≤ 30 s（若达不到，记录实际值和瓶颈：抓帧/传输/分析）；
  - 所有必需区间被覆盖；网页显示带贴图的 3D 头模；
  - 外眼角距离与尺子实测相差 ≤ 3 mm；`surface_fit_rmse_mm < 2.0`。

### T3.2 重复性
- 同一用户录入 2 次（中间离开再坐回）。
- 比较两次模型：对齐后 468 点 RMS 差 ≤ 1.5 mm、外眼角距离差 ≤ 1.5 mm。结果写入 `docs/ACCEPTANCE.md`。

### T3.3 和 Phase 1 对比
- 同一用户：5 姿态手动模式 vs Face ID 式模式，比较拟合误差、录入时间、操作步骤数。写一张小表。

### T3.4 回归与文档
- `pytest -q -m 'not live_adb'` 全部通过（≥ 原 115 个 + 新增测试）。
- 更新 `README.md`（新增 `enroll` 命令与 Studio 新 Tab 说明）、`docs/INTERFACE_SPEC.md`（扫描元数据新字段、`/api/sweep/*`）、`docs/ACCEPTANCE.md`（真人结果）。
- 最后自查 diff：没有误改 NIR_facetracking、没有提交人脸图像/个人数据、板端安全协议路径都有 `finally` 恢复。

---

## 4. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| cam0 画面全灰（黑电平未扣 + 曝光极低） | 根本无法检测人脸 | T0.2 先修；若调曝光后仍全灰，检查镜头盖/IR‑cut/IQ 文件（当前 cam0 使用 `sc450-0625-night-first.json`） |
| 两路相机视场不重叠 | 无法三角化 | T0.1 目视确认，必要时调整相机朝向后重新标定 |
| 无硬件同步（`Sync Mode: no sync`，两路时间差约 5–12 ms） | 转头时两路看到的不是同一时刻 | 角速度门限（≤ 20°/s）+ 提示“慢慢转”；只在头相对静止时采关键帧 |
| Wi‑Fi 传输慢（每对原始数据约 9 MB） | 录入超过 30 s | 先测；可改 USB ADB；后续可做板端 C 抓帧工具只回传 ROI（本计划外，记录为后续项） |
| 基线小（若真为 40 mm）、60 cm 距离 | 单帧深度误差约 2 mm 级 | 多视角融合 + 参数化先验约束形状；以 T3.1/T3.2 的实测数字为准 |
| 大角度侧脸 MediaPipe 丢失 | 侧脸区间难以覆盖 | 用 `ProfilePoseDetector` 耳/鼻锚点；侧脸区间上限设为 70° |
| 后脑/头顶不是实测 | 头模背面是统计先验 | 在查看器和文档中注明“实测区域 vs 先验区域” |

## 5. 交付物清单

- 代码：`capture.py`（保持会话抓帧、黑电平）、`enroll_sweep.py`（新）、`web_studio.py`（新 Tab + API + N 槽位）、`cli.py`（曝光参数、`enroll` 子命令）、`scripts/tune_exposure.py`（新）
- 测试：黑电平、会话抓帧（mock）、姿态估计、覆盖网格、sweep 状态机（fixture）
- 数据（仅本机）：`captures/stereo.json`、`captures/stereo.dvsc`、`captures/exposure.json`、`outputs/<sid>/`
- 文档：`README.md`、`docs/INTERFACE_SPEC.md`、`docs/ACCEPTANCE.md` 更新

## 6. 建议执行顺序

T0.1 → T0.2 → T0.3 → T1.1 → T1.2 → T2.1 → T2.2 → T2.3 → T2.4 → T2.5 → T2.6 → T3.1 → T3.2 → T3.3 → T3.4

其中 T2.2、T2.3 不依赖硬件，可在 Phase 0/1 等待硬件时并行开发。**Phase 1 通过之前，不要开始 T2.1 的真机部分。**
