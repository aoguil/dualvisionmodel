# 家用 NIR 美容仪双目 25 点建模与安全追踪 — Orca 多 Agent 执行计划（Neon 总指挥版）

> **用途**：本文件作为转交 **Orca（Neon 总指挥 + Codex / Claude 协作）** 的唯一权威执行蓝图。Neon 接手后，按本计划的阶段门禁、文件所有权与任务 DAG 调度 Codex 和 Claude 并行推进。

---

## 一、项目硬边界与不可违背约束（红线）

1. **硬件平台与光学边界**
   - **主控**：Rockchip RV1126B（3 TOPS INT8 NPU + 4 核 Cortex-A53，**无 3D GPU**），当前开发板 IP：`192.168.0.23`（SSH key：`/Users/aog/.ssh/rv1126b_ed25519`，用户 `root`）。
   - **传感器与光源**：量产形态为双固定 **IMX415** + 居中 **OSRAM SFH 4715** NIR LED（菲涅尔透镜）+ 云台 + 自研驱动板；当前板上已接好异构双摄（`sc530ai + gc2093`），在双 IMX415 到位前可直接用于异构标定与 50 cm 测距算法验证。
   - **光学参数**：工作距离 `50 cm`，当前光斑约 `5 cm × 5 cm`（建议光学缩至 `3 cm × 3 cm`），靶区为**法令纹、嘴角、耳朵、颈部**。
   - **精度与安全指标**：视觉 3D 精度 `<= 3 mm`；眼部安全不靠“1 mm 精度 + 云台躲避”，而是靠 **自研驱动板 `< 1 ms` 硬件断光 + 独立看门狗 + 实测光斑外包络 $R_{\text{eff}}$ + 法令纹偏置瞄准 + 入射角门控 $\phi \le 35^\circ$**。

2. **已排除路线（严禁任何 Agent 返工）**
   - ❌ 禁止在生产架构中使用 `RetinaFace + MediaPipe FaceMesh`（大侧脸 >60° 与红光过曝必坍缩，且无耳/颈）。
   - ❌ 禁止引入按台抽成的黑盒商业 SDK。
   - ❌ 禁止使用传统稠密双目匹配（SGBM）做皮肤深度重建（光滑皮肤深度空洞严重且无解剖语义）。

3. **25 点关键点标准索引（全局唯一，禁止擅自修改顺序）**
   - **眼鼻刚性核心（P0–P8）**：左内/外眼角 `(P0, P1)`、右内/外眼角 `(P2, P3)`、鼻根 `(P4)`、鼻梁中点 `(P5)`、鼻尖 `(P6)`、左/右鼻翼外缘 `(P7, P8)`。
   - **口周与面颊（P9–P14）**：左/右嘴角 `(P9, P10)`、上唇中点 `(P11)`、下巴尖 `(P12)`、左/右颧骨最突点 `(P13, P14)`。
   - **双耳锚点（P15–P18）**：左耳屏/耳轮上缘 `(P15, P16)`、右耳屏/耳轮上缘 `(P17, P18)`。
   - **颈部独立框架（P19–P24）**：胸骨切迹/锁骨窝 `(P19)`、前颈中点/喉结 `(P20)`、左/右颈侧上点 `(P21, P22)`、左/右颈肩交界 `(P23, P24)`。
   - **刚体解耦规则**：头骨 19 点（`P0–P18`）用共视高置信点（`>= 4` 点）与静态 3D 头骨模板做 Umeyama (`Sim3`) 对齐并回填遮挡点；颈部 6 点（`P19–P24`）**独立三角化，与头骨彻底解耦**。

4. **工程与硬件安全红线**
   - **RV1126B 板端操作必须串行（由 Neon 独占调度）**：同一时刻只允许 1 个 Agent 操作 `192.168.0.23`。
   - **VPSS / `rkipc` 安全协议**：板端采集或占用摄像头必须遵循 `RkLunch-stop.sh` → 等待 `21d20000.vpss` 状态为 `suspended` → 执行采集 → `finally` 中通过 `start-stop-daemon` 恢复 `rkipc` 并确认 `active`；**严禁在取流中途强杀 `v4l2-ctl`**。
   - **外部目录保护**：严禁修改 `/Users/aog/Desktop/facetracking/NIR_facetracking`（只读参考）；所有真人采集图像仅保留在本地 `captures/`、`outputs/`。

---

## 二、现有可复用资产（避免重复造轮子）

| 模块 | 现有文件路径 | 复用方式 |
| --- | --- | --- |
| 异构双目标定与三角化 | `src/dualvision/calibration.py`、`src/dualvision/triangulation.py` | 复用独立 `(K1,D1)/(K2,D2)` 去畸变与 DLT 逻辑，扩展 R 通道红光过曝抑权 |
| 板端采集与曝光管理 | `src/dualvision/capture.py`、`captures/exposure.json`、`scripts/check_rv1126b_dualcam.py` | 复用黑电平扣除、180° 翻转对齐与 `hold_capture_session()` 安全会话 |
| ARMv7 交叉编译工具链 | `edge/Makefile`（`zig cc`）、`edge/rv1126b_stereo_math.c` | 直接复用 `zig cc` 交叉编译配置与基础数学函数 |
| 3D 头骨静态模板源 | `assets/models/ict_head_neck_basis.npz` | 从中提取 19 点标准静态 3D 头骨模板（`P0–P18`）供 Umeyama 对齐 |
| RKNN 转换与板端压测 | `scripts/convert_head_rknn.py`、`scripts/bench_rv1126b_edge.py` | 复用转换与板端推理压测框架，适配 `YOLOv8n` + `RepVGG-A0+SimCC` |
| Python 测试基线 | `.venv/bin/python -m pytest`（当前 141 项离线测试全绿） | 每次合并前必跑，零回归 |

---

## 三、Orca 角色分工

| 角色 | 负责 Agent | 核心职责 |
| --- | --- | --- |
| **总指挥（Coordinator）** | **Neon** | 管控阶段门禁、拆解并派发任务 DAG、分配独立 worktree 与文件所有权、仲裁接口变更、串行调度板端硬件、把关最终合并与验收。 |
| **算法与端侧主力** | **Codex** | 高密度几何数学（异构标定、DLT 三角化、Umeyama Sim3）、RV1126B 端侧 C++/C99 高性能解算库（`< 2 ms`）、`zig cc` 交叉编译、RKNN 模型转换与性能压测、数值精度单测。 |
| **架构、训练与安全审计主力** | **Claude** | 固化 25 点架构与接口契约、搭建双教师（`DAD-3DHeads` + `MMPose RTMW`）伪标签清洗与 Clean-to-Glare 蒸馏训练管线、对 Codex 的安全熔断与眼球禁区代码做独立对抗式 Review、端到端集成与验收报告。 |

---

## 四、分阶段执行计划与任务 DAG

```text
Phase 0 (契约冻结与硬件核对)
  ├── T0.1 [Claude] 固化 SPEC_25PT_NIR.md 与 25 点代码契约 ──┐
  └── T0.2 [Neon + 人工] 硬件核对清单确认（双 IMX415 / 急停 GPIO）│
                                                              ▼
Phase 1 (三线并行开发，独立 worktree，文件所有权互不重叠)
  ├── Track A: T1.1 [Codex]  异构标定 + 50 cm DLT 测距验证 + 红光抑权
  ├── Track B: T1.2 [Codex]  RV1126B C++ 25 点解算与安全熔断核心 (< 2 ms)
  └── Track C: T1.3 [Claude] 20-30 人采集工具 + 双教师清洗 + SimCC 蒸馏 & RKNN 管线
                                                              │
                                                              ▼
Phase 2 (交叉 Review 与对抗式安全测试)
  ├── T2.1 [Claude → 审 Codex] 眼球安全球/熔断状态机/遮挡回填对抗测试
  └── T2.2 [Codex  → 审 Claude] 25 点映射一致性/SimCC 解码/RKNN 混合精度校验
                                                              │
                                                              ▼
Phase 3 (RV1126B 板端闭环联调与验收，Neon 串行控板)
  ├── T3.1 [Codex + Neon]  板端 50 cm 实测误差 (<= 3 mm) + 耗时 (< 2 ms) + 断光信号验证
  └── T3.2 [Claude]        验收报告 & 演示界面更新
```

### Phase 0：契约冻结与硬件核对（串行门禁，建议 0.5 天）

- **T0.1 [Claude] 固化架构规范与 25 点共享契约**
  - **产出文件**：`docs/SPEC_25PT_NIR.md`、`src/dualvision/spec_25pt.py`、`edge/nir25_contract.h`
  - **内容**：
    - 锁定 `P0–P24` 编号、头骨 19 点 / 颈部 6 点分组常量；
    - 定义四大靶区（法令纹偏置瞄准公式、嘴角、双耳、颈部）的几何定义与法向计算规则；
    - 定义眼球安全球（内外眼角中点向颅内回退 `13 mm`，$R_{\text{safe}} = 15\text{ mm} + R_{\text{eff}} + v_{\text{head}}\Delta t_{\text{sys}}$）、入射角门控（$\phi > 35^\circ$ 禁照）、熔断条件（越界 / 共视点 `< 4` / 重投影 RMSE `> 4 px`）；
    - 定义 Python ↔ C++ 端侧核心的输入/输出数据结构与 JSON/二进制协议。
  - **门禁**：Neon 确认 `spec_25pt.py` 与 `nir25_contract.h` 字段 1:1 对齐后，解锁 Phase 1。

- **T0.2 [Neon 协同人工] 硬件核对清单（可与 T0.1 并行，不阻塞 Phase 1 离线编码）**
  - 核对小宇底板双 IMX415 的 **XVS/XHS 硬件同步**、**50 cm 公共重叠视场（FOV）**、**基线（60–100 mm）**；
  - 核对自研驱动板的 **独立 GPIO 急停信号（`< 1 ms` 断光）**、独立看门狗与 **曝光期红光频闪消斑时序**；
  - 明确当前是否仍使用 `sc530ai + gc2093` 跑 Phase 1 验证，还是已切换双 `IMX415`。

---

### Phase 1：三大核心并行研发（建议 2–3 天）

> **防冲突原则**：Neon 为每条 Track 分配独立 worktree；`T1.1`、`T1.2`、`T1.3` 修改目录完全隔离。

#### Track A — `T1.1` [Codex]：异构双目标定与 50 cm 稀疏 3D 测距验证
- **独占文件范围**：`src/dualvision/glare_weight.py`、`scripts/verify_stereo_50cm.py`、`tests/unit/test_stereo_50cm.py`
- **核心任务**：
  1. 复用 `calibration.py` 独立内参 `(K1, D1), (K2, D2)` 与公共视场外参 `(R, t)` 标定流程，不做逐像素极线校正与稠密匹配；
  2. 实现单路 R 通道过饱和检测与权重抑制（`R >= threshold` 或局部高亮斑点权重置 `0`）；
  3. 编写 `scripts/verify_stereo_50cm.py`：支持离线合成标靶与实拍标定板/标靶在 `50 cm` 处的稀疏点 DLT 三角化，输出 X/Y/Z 误差、欧氏距离 RMSE、重投影误差 RMSE 报告；
  4. 补充单元测试覆盖异构焦距/分辨率相机、单路过曝、大视角畸变场景。
- **验收门禁**：合成与离线标定验证中 50 cm 处 3D 测距误差 `<= 3.0 mm`，pytest 全绿。

#### Track B — `T1.2` [Codex]：RV1126B 端侧 C++/C99 25 点解算与安全熔断核心
- **独占文件范围**：`edge/nir25/`（源码、头文件、静态 19 点头骨模板头文件）、`edge/Makefile`（增量添加构建目标）、`tests/unit/test_nir25_edge_core.py`
- **核心任务**：
  1. 从 `assets/models/ict_head_neck_basis.npz` 提取静态 19 点 3D 头骨标准模板（`P0–P18`），生成 C 头文件；
  2. 实现零重依赖 / Eigen 轻量版端侧核心库（可被 `zig cc` 直接交叉编译至 ARMv7 RV1126B）：
     - 独立去畸变归一化 + 带权稀疏 DLT 三角化（单路红光过曝点权重置 `0`）；
     - 头骨 19 点（`P0–P18`）共视高置信点（`>= 4` 点）Umeyama (`Sim3`) 刚体对齐与遮挡点自动回填（长发/大侧脸耳部与眼角）；
     - 颈部 6 点（`P19–P24`）独立三角化（严禁耦合进头骨刚体变换）；
     - 眼在手上光轴射线 $L_{\text{nir}}$ 与双眼球安全球（$R_{\text{safe}}$）碰撞检测；
     - 四大靶区（法令纹偏置中心、嘴角、双耳、颈部）3D 瞄准中心、表面法向与入射角 $\phi$ 计算（$\phi > 35^\circ$ 输出 `TURN_HEAD` 语音引导标志并禁止出光）；
     - 硬件断光熔断状态机：射线越界 / 共视点 `< 4` / 重投影 RMSE `> 4 px` / 输入含 NaN → 立即输出 `CUTOFF_LASER = true`。
  3. 提供 CLI / stdio 压测入口，在 Host 跑通全量单元测试，并交叉编译生成 ARMv7 二进制。
- **验收门禁**：Host 测试通过；交叉编译 0 warning；RV1126B Cortex-A53 单帧解算耗时 **`< 2.0 ms`**。

#### Track C — `T1.3` [Claude]：数据采集、双教师伪标签清洗与 RepVGG-A0 + SimCC 蒸馏管线
- **独占文件范围**：`training/`（全部训练/标注/清洗/导出脚本）、`tests/unit/test_training_pipeline.py`
- **核心任务**：
  1. **20–30 人双 IMX415 采集与切片工具**：规范多姿态（正脸、±75° 侧脸、抬头露颈、长发遮耳、红光开/关成对采集）录制与同步帧提取；
  2. **双教师联合打伪标签**：封装 `DAD-3DHeads` + `MMPose RTMW` 推理与 `P0–P24` 统一索引映射脚本；
  3. **双目重投影自清洗**：利用双目标定参数计算每个伪标签点的双目重投影误差，自动过滤高误差帧/点，输出高质量训练集；
  4. **两阶段轻量模型训练与蒸馏脚手架**：
     - Stage 1：`YOLOv8n` 头颈肩检测（确保裁剪框完整包含锁骨 `P19/P23/P24`）；
     - Stage 2：`RepVGG-A0 + SimCC` 1D 坐标头 25 点关键点模型，支持 **Clean-to-Glare（无红斑教师 → 带红斑图像学生）蒸馏**；
  5. **RKNN 混合精度导出脚本**：导出 ONNX 并提供 RKNN 转换配置（主干 INT8 量化，SimCC 尾层保留 FP16 混合精度防坐标抖动）。
- **验收门禁**：使用小样本合成/mock 数据跑通“伪标签映射 → 双目重投影清洗 → 模型前向/SimCC 解码 → ONNX 导出”全链路单测，确保 `P0–P24` 索引与 `SPEC_25PT_NIR.md` 100% 一致。

---

### Phase 2：交叉 Review 与对抗式安全测试（建议 1 天）

- **T2.1 [Claude 审查 Codex 的 T1.1 & T1.2]**
  - 编写独立对抗测试 `tests/unit/test_nir25_safety_adversarial.py`，强制覆盖以下高危边界：
    1. 大侧脸仅剩 3 个共视点（必须立即熔断断光）vs 恰好 4 个共视点（允许 Umeyama 回填但需检查 RMSE）；
    2. 单路图像 R 通道全饱和（255）或局部红斑覆盖鼻翼/嘴角，验证抑权生效且不产生深度飞点；
    3. 头部突发高速移动（高 $v_{\text{head}}$ 导致 $R_{\text{safe}}$ 扩张），验证光轴进入安全球前提前断光；
    4. 法令纹中心瞄准 vs 偏置瞄准对比，验证 5 cm 光斑外包络 $R_{\text{eff}}$ 绝不扫过下眼睑/角膜；
    5. 入射角 $\phi = 34.9^\circ$（允许）vs $\phi = 35.1^\circ$（禁照并提示转头）；
    6. 颈部大幅转动时头骨 19 点不受牵连、头骨转动时颈部 6 点独立准确。

- **T2.2 [Codex 审查 Claude 的 T1.3]**
  - 逐点核验双教师关键点到 `P0–P24` 的索引映射（防左右翻转、耳屏/耳轮错位、锁骨点裁切丢失）；
  - 核验 SimCC 1D argmax / sub-pixel 解码精度与 RKNN INT8/FP16 混合精度节点命名。

---

### Phase 3：RV1126B 板端闭环联调与实测验收（建议 1–2 天，Neon 串行调度）

- **T3.1 [Codex + Neon 独占板端]**
  1. 在 `192.168.0.23` 上运行 `T1.2` ARMv7 压测，记录 Cortex-A53 真实单帧延迟（目标 `< 2 ms`）；
  2. 使用实拍双摄（现阶段 `sc530ai + gc2093`，硬件就绪后无缝切换双 `IMX415`）执行 `50 cm` 处标定与稀疏 3D 测距实测（目标 `<= 3 mm`）；
  3. 验证端侧断光熔断输出与驱动板急停 GPIO 联调时序（目标 `< 1 ms`）。

- **T3.2 [Claude]**
  - 生成完整板端验收报告 `docs/ACCEPTANCE_25PT_NIR.md`（含实测精度表、A53 耗时分布、安全熔断日志）；
  - 如有需要，将 25 点叠加与安全球可视化同步接入现有 Web Studio 以便向老板演示。

---

## 五、直接发给 Orca Neon 的启动指令（复制即用）

```markdown
你是本项目的总指挥（Coordinator），请统筹 Codex 和 Claude 推进家用 NIR 美容仪双目 25 点建模与安全追踪系统（RV1126B）的下一阶段开发。

请先完整阅读仓库内的权威执行计划：
- `docs/PLAN_ORCA_HANDOFF_25PT_NIR.md`
- `AGENTS.md`

你的执行要求：
1. **严格按阶段门禁推进**：
   - 先派 **Claude** 完成 `T0.1`（固化 `docs/SPEC_25PT_NIR.md`、`src/dualvision/spec_25pt.py`、`edge/nir25_contract.h`），你审核确认 25 点索引（P0–P24）、头颈解耦规则与安全球公式 1:1 对齐后再解锁 Phase 1。
   - Phase 1 启用独立 worktree 三线并行：派 **Codex** 负责 `T1.1`（异构标定 + 50 cm DLT 测距 + 红光抑权）与 `T1.2`（RV1126B C++ 25 点解算与 `< 2 ms` 安全熔断核心）；派 **Claude** 负责 `T1.3`（20–30 人采集规范、DAD-3DHeads + MMPose RTMW 双教师清洗、RepVGG-A0 + SimCC Clean-to-Glare 蒸馏与 RKNN 混合精度导出管线）。
   - Phase 2 必须执行交叉对抗审查：`Claude` 审查 `Codex` 的眼部安全球与熔断逻辑并补齐对抗单测；`Codex` 审查 `Claude` 的 25 点映射与 RKNN 配置。
   - Phase 3 由你串行调度板端硬件（`192.168.0.23`）完成实测验收。
2. **硬红线**：
   - 严禁走 FaceMesh / 商业黑盒 SDK / SGBM 稠密匹配回头路。
   - 同一时间只允许 1 个 worker 操作 RV1126B 开发板，且必须严格遵守 `rkipc` / `21d20000.vpss` 启停安全协议。
   - 严禁修改 `/Users/aog/Desktop/facetracking/NIR_facetracking`。
   - 每次合并前必须跑通 `.venv/bin/python -m pytest` 保证零回归。

请先阅读 `docs/PLAN_ORCA_HANDOFF_25PT_NIR.md`，向我确认你理解的任务拆解与首批派发计划，然后直接启动 `T0.1` 并列出 `T0.2` 需要我配合核对的硬件项。
```
