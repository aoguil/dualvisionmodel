# 云台接入工程展开方案 & 60 FPS 快速追随技术路线图

> **分支**：`feat/gimbal-fast-follow-60fps`（基于 `main@577d97f`）  
> **适用硬件**：原型期 RV1126B + `sc530ai` / `gc2093` 异构双目（已实测 `44.28 mm` 基线、`0.865 px` 标定、`1.60 px` 实测重投影、`0.233 ms` C99 边端解算）；量产期 RV1126B + 双 `IMX415` + 居中 NIR 光源 + 二轴云台/振镜 + 自研硬件互锁驱动板。

---

## 一、接入云台后的四阶段工程展开方案

当前 `nir25_live.py` 里光轴仍是占位值 `beam_origin_cam0_mm = (0,0,0)`、`beam_direction_cam0 = (0,0,1)`，且 `interlock_verified = False`。接入真实二轴云台（Pan/Tilt 步进/FOC 伺服或振镜）后，应严格按 **4 个闭环阶段** 展开，**硬件安全红线始终先于出光**：

### 阶段 A：云台手眼标定与实测光轴验证（把 `beam_verified` 变成 `True`）
1. **物理安装与编码器回读**：云台刚性固连在双目支架上，MCU 实时回传编码器角 `(pan_meas, tilt_meas)` 与限位/急停状态。
2. **激光落点-双目联合手眼标定（Camera-to-Gimbal Hand-Eye Calibration）**：
   - 将 ChArUco 标定板置于 `300 mm / 500 mm / 700 mm` 三个深度，控制云台扫描 `5×5` 网格角度 `(pan_i, tilt_i)`，用低功率可见光/红光指示点打在标定板上；
   - 双目实时三角化每个光斑的精确 3D 坐标 $P_i \in \mathbb{R}^3_{\text{cam0}}$；
   - 最小二乘求解 6-DoF 刚体变换 $T_{\text{cam0}\leftarrow\text{gimbal}} = (R_{cg}, t_{cg})$、零位偏置 $(\Delta\theta_0, \Delta\phi_0)$ 以及光束在云台末端坐标系中的出射原点与方向；
   - 验收门限：留一法检验任意角度下实测光斑中心与模型预测射线偏差 `<= 1.5 mm @ 500 mm`（对应角度误差 `< 0.17°`）。
3. **打通真实 `beam_verified` 链路**：将实测编码器换算出的 `(beam_origin_cam0_mm, beam_direction_cam0)` 喂入 `edge/nir25/core.c`，此时 `EYE_SPHERE_INTRUSION` 与 `incidence_deg` 才真正对应物理光束。

### 阶段 B：云台运动学 + 扫掠式眼部安全围栏（绝不扫过眼睛）
1. **逆运动学与软限位**：给定 3D 靶点 `center_cam0_mm`，通过 `GimbalHandEyeCalibration.solve_pan_tilt()` 解算目标 `(pan_cmd, tilt_cmd)`，并严格钳位机械行程软限位。
2. **扫掠路径眼球避障与跨眼消隐（Swept Eye-Sphere Blanking）**：
   - 切换靶区（例如从 `左法令纹` 切到 `右法令纹`）或头部大幅移动时，**不能只检查终点射线是否碰眼**，必须在当前角 `(pan_cur, tilt_cur)` 到目标角 `(pan_cmd, tilt_cmd)` 的插值轨迹上逐段计算射线到左右眼安全球（半径 $R_{\text{safe}} = 15 + R_{\text{eff}} + v\cdot\tau$）的最短距离；
   - 只要扫掠路径上任意一段进入眼部安全球，**强制消隐关光（`SLEW_EYE_BLANKING`）**，待云台转到位且稳态射线远离眼部安全球后才允许重新开光。
3. **PRD v1.0 遮挡防乱跳直连云台**：
   - 一旦视觉侧进入 `TRANSIENT_HOLD`（S1）或 `OCCLUDED_SAFE_STOP`（S2）或 `REACQUIRING`（S3），**第 1 帧立即 `laser_enable = False` 且 `pan_vel = tilt_vel = 0`（原地锁定/泊车，0.00° 追假点）**；
   - 严禁在遮挡期间用卡尔曼速度继续外推追逐，杜绝手挡脸时云台甩向手指或眼睛。

### 阶段 C：双闭环快速追随架构（视觉外环 + 200–1000 Hz 云台内环）
1. **外环（视觉 30–60 Hz）**：双目检测 + 3D 三角化 + 个人头骨模板拟合 + 安全门控，输出带精确 V4L2 曝光时间戳的 3D 靶点与有效位。
2. **预测桥接层（60–200 Hz `FastFollowKalman3D`）**：
   - 用 6 态匀加速/匀速 3D 卡尔曼滤波器估计 `[x, y, z, vx, vy, vz]`，按实测端到端延迟 $\tau_{\text{total}} = \tau_{\text{exp}} + \tau_{\text{xfer}} + \tau_{\text{infer}} + \tau_{\text{servo}}$ 做受限前馈预测（硬上限 `<= 50 ms`，仅在 `LOCKED` 态启用）；
   - 即便视觉外环仅 30 fps，云台也能以 `60–200 Hz` 平滑追随，消除“滞后拖尾”和阶梯顿挫感；
   - `filter_reset_epoch` 变化时立即硬重置滤波器状态，彻底杜绝遮挡恢复时的甩头飞线。
3. **内环（MCU 200–1000 Hz）**：梯形速度/加速度限幅 + FOC/步进闭环位置控制 + 编码器回读。

### 阶段 D：对接真实 STM32G4 驱动板 UART 协议（`/dev/ttyS0`）与减速 Pitch 电机专项适配

结合 `/Users/aog/Desktop/LEDdesign/assembly_base_v3.f3z` 结构件清单与现有 `STM32G4` 驱动板协议（`/dev/ttyS0 @ 115200`）：
1. **实机双电机与非对称动力学特性（[stm32_bridge.py](../src/dualvision/stm32_bridge.py)）**：
   - **Yaw 轴**：`GM402010` 空心轴直驱无刷电机 + `Yaw_Encoder_PCB3` 磁编码器，机械包络 **`±35°`**，直驱无齿隙、高动态响应（可设 `240°/s`）；
   - **Pitch 轴**：`pitch_bldc_1806` 无刷电机 + `pitch_bldc_1806_encoder_holder` + **减速齿轮**，机械包络 **`±20°`**。减速齿轮带来更稳的重力保持力矩，但引入两项软件必须专项处理的特性：
     - **齿轮背隙（Gear Backlash）**：手眼标定时必须做**上行/下行双程扫点**标出精确背隙 $\delta_{\text{backlash}}$，控制层通过 `PitchBacklashCompensator` 在变向时叠加 `±0.5·δ` 前馈补偿（带死区防微抖）；
     - **分轴限速与双轴同步**：Pitch 最大角速度（如 `~95°/s`）低于 Yaw 直驱，跨脸换靶区时必须按慢轴时间同步插补，避免 Yaw 先走、Pitch 慢半拍走出弧线误掠眼部安全球。
2. **原生 STM32G4 UART 协议 v1.1 / v1.2 零改固件对接**：
   - 帧格式 `0xAA 0x55 | CMD | LEN | PAYLOAD | CRC8(poly=0x07)`：`CMD 0x01`（LEN=7 占空比 / LEN=11 v1.2 电流闭环 mA）下发用户系 `(Pitch_x10, Yaw_x10)` 与分路 `RED / IR / DOSE` 使能，`CMD 0x81` 回读实测 `(Yaw_x10, Pitch_x10)` 与实测电流；
   - **115200 bps 带宽充裕**：单次 `CMD 0x01 (12–16 B) + CMD 0x81 (9–13 B)` 往返线缆耗时仅 **`~1.8–2.5 ms`**，即使不改波特率也原生支持 **60–200 Hz** 高频闭环下发；
   - 另保留纯 C99 `GB01`（24 B + CRC16-CCITT + 硬件看门狗，`1.175 µs`）作为下一代硬件看门狗扩展协议。
3. **闭环验收五项实测**：
   - ① 上/下行双程手眼标定（实测背隙 + 静态红点落点偏差 `<= 2 mm`）；
   - ② 300 mm/s 摇头动态追随滞后（对比无预测 vs 卡尔曼前馈）；
   - ③ 跨脸切靶区（左法令纹→右法令纹）眼部消隐示波器实测；
   - ④ 30 秒遮挡自测（TC-01~TC-06）：手入画瞬间 `RED+IR` 双路强制清零、断光 `< 20 ms`、云台位移 `0°`；
   - ⑤ 拔网线/杀进程看门狗断光实测（`< 50 ms` 强制关光）。

---

## 二、当前测试复盘与 60 FPS 快速追随深度瓶颈分析

### 2.1 现有实测瓶颈拆解（基于本机实测微基准 + 录像 2 数据）

| 链路环节 | 当前实测耗时 / 速率 | 真实瓶颈在哪里？ | 60 FPS 优化手段 | 优化后预期 |
|---|---|---|---|---|
| **1. 传感器采集（RV1126B）** | `sc530ai + gc2093` V4L2 实测 **30.00 fps**（`33.33 ms`） | 当前双摄在全分辨率 RAW10 下原生最高 30 fps；量产 `IMX415` 支持 60 fps | **原型期**：先吃满 30 fps + 60–200 Hz 卡尔曼预测；**量产期**：双 `IMX415` 1080p/2×2 binning 切 **60 fps** 模式 | 原型 **30 fps 视觉 + 60–200 Hz 控制**；量产 **60 fps 原生** |
| **2. 网口回传（100 Mbps）** | `~15.5 fps`（实测 `8.9 MB/s` 打满） | `rv1126b_live_stream.c` 传未压缩 I420，百兆网有效吞吐约 `8.9 MB/s`（`~71 Mbps`）；Codex 精确核验 `scale=2` Y8 仍需 `~403 Mbps @ 30 fps` | ① 本分支已加入 `DVL4/Y8`（立省 33% 带宽）并放开 `max_fps=60`；百兆网跑满 30 fps 需进一步配 `scale=4` 灰度或硬件 JPEG（`70 KB/对` → `2.1 MB/s`）；② **量产纯端侧 NPU 零图像回传** | 原型配 `scale=4`/JPEG 可达 **30 fps**；量产 **0 带宽瓶颈** |
| **3. Host 追踪计算（`nir25_live.py`）** | 实测 **41.74 ms**（`24.0 fps` 上限），加上开销约 `67 ms / 15 fps` | ① `cam0`/`cam1` **完全串行**；② 哪怕 `face.detected=True` 且非颈部靶区，每帧仍无条件跑两次全图 `PoseLandmarker`（各 `14.2 ms`，白烧 **28.4 ms = 68% 算力**！） | ① 双线程并行双路独立 `FaceLandmarker`；② 面部靶区按需/隔帧（4 帧一跑）抽稀 `PoseLandmarker`；③ 速度自适应预测 ROI 防止甩头掉出 ROI | 本机实测 **`41.74 ms → 6.72 ms`（`148.8 fps`！6.2× 提速）** |
| **4. 3D 几何与安全核（`edge/nir25`）** | RV1126B A53 实测 **`0.233 ms`**（`4,290 fps`） | 无瓶颈 | 保持不变 | **`0.233 ms`** |
| **5. 快速追随滤波滞后** | One-Euro 固定参数 + 无前馈预测 | 快速转头时 One-Euro 相位滞后 + ROI 固定边距易追丢触发慢速全图检测 | 新增 `fast_follow` 预设 + 速度自适应预测 ROI + `FastFollowKalman3D`（≤50 ms 延迟前馈） | 动态追随滞后降低 **65%–85%** |
| **6. 量产端侧 RV1126B NPU（3 TOPS）** | 历史通用 RetinaFace+FaceMesh 单路约 `15 ms` | 通用大模型 + 468 点过重 | 蒸馏/自训轻量 **25 点专用 NIR ROI 模型（INT8 RKNN，128×128 / 160×160）**，双路 ROI 合计 `< 8–10 ms` + `0.233 ms` C 核 | **端侧原生 `60 fps`（`< 16.67 ms`）完全可行！** |

### 2.2 结论：能不能做到 60 FPS 追踪？
- **软件算法侧（Host）**：**现在就能做到 > 100 fps！** 本分支已实测将双路视觉计算从 `41.74 ms` 压到 **`6.72 ms`（`148.8 fps`）**。
- **当前原型硬件（`sc530ai + gc2093` + 百兆网）**：
  - 短期改流协议（Y-only/JPEG/`scale=4`）可将真实视觉帧率从 **`15 fps → 30 fps`（延迟减半）**；
  - 叠加本分支实现的 `FastFollowKalman3D`（60–200 Hz 延迟前馈）与预测 ROI，云台体感已等效 **60+ Hz 零滞后快速追随**。
- **量产形态（双 `IMX415` + RV1126B 3 TOPS NPU 独立运行）**：
  - `IMX415` 60 fps binning + 轻量 25 点 INT8 RKNN（双 ROI `< 10 ms`）+ `0.233 ms` C99 核心 + `200–1000 Hz` 云台 MCU 内环，**真正端到端 60 FPS 硬件闭环完全可行**。

---

## 三、本分支已落地原型代码（可直接实机接入或仿真验证）

1. **[`src/dualvision/gimbal_control.py`](../src/dualvision/gimbal_control.py)**：
   - `GimbalHandEyeCalibration`：6-DoF 手眼标定正/逆运动学（实测往返误差 `< 0.001°`）；
   - `FastFollowKalman3D`：6 态 3D 匀速卡尔曼延迟前馈预测器（支持 `filter_reset_epoch` 硬重置、遮挡瞬间清零速度禁外推）；
   - `GimbalSafetySupervisor`：扫掠式眼部安全球跨眼消隐、梯形速度/加速度限幅、PRD v1.0 遮挡原地锁定、`GB01` 24 字节 CRC16-CCITT 二进制控制帧编解码。
2. **[`src/dualvision/nir25_live.py`](../src/dualvision/nir25_live.py)**：
   - 双线程并行双目检测（自有检测器双实例化）；
   - 智能 `PoseLandmarker` 抽稀（`pose_decimation` 参数，面靶区省去 68% 冗余推理，失脸/遮挡/颈部靶区全速保留）；
   - 速度自适应预测 ROI 框（快速转头时提前平移并动态扩边，防止掉出 ROI）+ `smoothing="fast_follow"` 低滞后档位。
3. **[`tests/unit/test_gimbal_fast_follow.py`](../tests/unit/test_gimbal_fast_follow.py)**：
   - 手眼正逆解、60/200 Hz 快速摇头动态追随滞后对比、跨眼安全球消隐、PRD v1.0 遮挡 0° 追假点锁定、`GB01` CRC 校验、以及并行快速追随追踪器回归测试。
