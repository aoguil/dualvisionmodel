# RV1126B 板端虚拟光轴影子计算（只算不发）交付报告

- **工作树分支 / 基线提交**：`features_1223_track_virtual_spot` @ `62c5d3e`
- **执行边界**：纯离线本地开发与测试；**未 SSH、未部署 3 号板、未启停服务、未改控制接口/标定/Mac 网页、未发 UART、未动云台、未开光**。
- **影子路径默认状态**：`dv_voa_shadow_config_default()` 强制 `enabled = false`（关闭），不接入任何电机、光源或控制输出。

---

## 1. 接入点与现有链路核对

| 环节 | 位置 | 当前行为（本轮未改） |
|---|---|---|
| 板端真实双目 3D 输出 | `edge/dualvisiond/main.c` (`L1165-L1271`) · `edge/nir25_contract.h` (`L91-L95`) | `nir25_point_source`: `0=MISSING`, `1=TRIANGULATED`, `2=TEMPLATE_FILLED`；双目帧带 `cam0.timestamp_us` / `cam1.timestamp_us`（`CLOCK_MONOTONIC`） |
| 板端实际角度回读 | `edge/dualvisiond/aa55_follow.c` (`L145-L160`) · `edge/dualvisiond/dv_types.h` (`L126-L137`) | `aa55_get_telemetry()` 输出 `act_yaw_deg`, `act_pitch_deg`, `status_ts_us`, `link_ok` |
| Mac 基线跟随 | `src/dualvision/virtual_spot_follow.py` (`HEAD 62c5d3e`) | 当前参数：`kp=1.0`, `min_step_deg=0.50`, `deadband_enter=0.25°`, `deadband_exit=0.45°`, `max_step_deg=10.0°`, `yaw ∈ [-55°, 55°]`, `pitch ∈ [2°, 42°]`, `tick_hz=30`, `ray_origin=(27.5, 3.1, -2.4) mm`，经 `/api/aa55/manual` 下发 |
| Mac 实时预览页 | `src/dualvision/virtual_spot_html.py` · `src/dualvision/web_studio.py` | `/virtual-spot` + `/api/virtual-spot/state`，本轮保持原样未改动 |

---

## 2. 新增独立 C99 模块与坐标系约定

- **新增文件**：
  - `edge/dualvisiond/voa_shadow.h` / `edge/dualvisiond/voa_shadow.c`：独立零堆分配 C99 计算核心
  - `edge/dualvisiond/voa_shadow_cli.c`：离线 TSV→JSONL 诊断 CLI（`--mode mac-baseline` 与 `--mode shadow`）
  - `edge/Makefile`：新增 `host` 与 `rv1126b` 两个 `rv1126b_voa_shadow_cli` 编译目标
  - `tests/unit/test_voa_shadow_c99.py`：Track A + Track B 双轨离线自动化验收
  - `scripts/bench_voa_shadow_offline.py`：主机耗时基准与合成闭环仿真脚本

### 坐标系、轴顺序、符号与单位
- **单位**：坐标与残差 `mm`、角度 `deg`、时间戳 `us`（`CLOCK_MONOTONIC`）、计算耗时 `us`。
- **右手底座系 `B`**：`+X` 向右、`+Y` 向下、`+Z` 向前。
- **面板系 `H`（外轴 Yaw 绕 `B.+Y`，内轴 Pitch 绕 `H.+X`）**：
  - `yaw_mech_deg = yaw_sign_right * (act_yaw_deg - yaw_zero_deg)`
  - `pitch_mech_deg = pitch_sign_up * (act_pitch_deg - pitch_zero_deg)`
  - `R_BH = R_y(yaw_mech) · R_x(+pitch_mech)`（`+yaw_mech` 朝 `+X` 右转，`+pitch_mech` 朝 `-Y` 抬头）
- **相机系 `C0` → `H` → `B`**：`p_H = R_HC0 · p_C0 + t_HC0_mm`，`p_B = R_BH · p_H + pivot_in_base_mm`。
- **CAD 缺项零容忍**：`dv_voa_cad_t` 显式带 `explicit_cad_loaded` / `has_emitter_origin` / `has_emitter_dir` / `has_cam0_extrinsics` / `has_axis_geometry` 标志位；未加载明确 CAD 配置报 `CAD_NOT_EXPLICIT`（默认 `+Z` 与零位仅作测试 fixture `dv_voa_cad_v56_test_default`），缺少 `emitter_dir` 报 `CAD_MISSING_EMITTER_DIR`，**绝不偷偷用相机 `+Z` 替代**。
- **时间语义、64 位微秒与双路姿态覆盖门控**：
  - CLI 使用 `<inttypes.h>` `SCNu64` 按 `uint64_t` 解析微秒时间戳（32 位 ARMv7 下不截断，已加 `> UINT32_MAX` 回归）；
  - 区分 `DV_VOA_TS_UNKNOWN` / `DV_VOA_TS_RECEIVE_ONLY` / `DV_VOA_TS_EXPOSURE_MONOTONIC`，绝不把接收时间当曝光时间；
  - 当双目曝光非同时（`cam0_ts_us != cam1_ts_us`）时，**必须有至少 2 个不同时刻且包络 `[t_old, t_new]` 的有效角度回读**（且两端距曝光均不超过 `max_angle_mismatch_us`），否则报 `ANGLE_COVERAGE_INSUFFICIENT` 并置 `inter_exposure_rot_deg = null`，**绝不把同一次回读套给两路再假称曝光间云台没动**；
  - 拒绝重复帧、过期帧（`>120 ms`）、双目配对偏斜（`>20 ms`）、非真实双目观测（`source != 1`）、角度断链/过期（`>70 ms`）/错配（`>35 ms`）及未补偿的曝光间转动（`>0.05°`），**任何失效均输出 `candidate = null`**。

---

## 3. 编译与双轨验收结果

### 构建与交叉编译（`-std=c99 -O3 -Wall -Wextra -Werror`）
- **Host (`clang`)**：`artifacts/edge_build/host/rv1126b_voa_shadow_cli`（`Mach-O 64-bit arm64`）— **0 warning 通过**
- **RV1126B 交叉编译 (`zig cc -target arm-linux-gnueabihf.2.31 -mcpu=cortex_a53+neon+vfp4`)**：`artifacts/edge_build/rv1126b/rv1126b_voa_shadow_cli`（`ELF 32-bit LSB ARM EABI5 hf`）— **0 warning 通过**

### Track A：Mac 基线数值复现（`test_track_a_mac_baseline_exact_parity`）
- 对照源码：`src/dualvision/virtual_spot_follow.py` 当前工作树参数（`kp=1.0`, `min_step=0.50`, `deadband=0.25/0.45`, `max_step=10.0`）。
- 12 组用例（居中、迟滞死区进出、末端步进、左右上下、单步限幅、软限位、丢目标/超距保持）与 Python 基线逐项对齐：**容差 `≤ 1e-4 deg`（`0.01°` 圆整后完全一致），全部通过**。

### Track B：新版 CAD 光轴与新鲜度金标测试
- **联合离线单测汇总**：**`21 passed`**（注：该数字为三个测试文件合计——`tests/unit/test_voa_shadow_c99.py` 7 项 + `tests/unit/test_virtual_spot_follow.py` 4 项 + `tests/unit/test_virtual_optical_axis.py` 10 项）。
- 覆盖：默认关闭（`DISABLED`）、未加载明确 CAD 拒算（`CAD_NOT_EXPLICIT`）、缺失 CAD 出光方向拒算、64 位微秒时间戳（`> UINT32_MAX`）、双路曝光姿态可信包络覆盖（`ANGLE_COVERAGE_INSUFFICIENT`）、静止目标 6 组不同云台姿态下底座与候选角不变性（`< 1e-4 deg`、残差 `< 1e-6 mm`）、P6 与 P12 显式选点与错点拒绝、近远/左右/上下运动、遮挡→掉点/模板补点拒算→新双目帧即时恢复、重复帧/过期帧/双目偏斜/角度错配/仅接收时间/曝光间转动全拒绝、倾斜非 `+Z` 光轴与非零编码器零位求解。

### 新旧逻辑有意差异对照
| 项 | 现有 Mac 基线 (`virtual_spot_follow.py`) | 新版板端影子模块 (`voa_shadow.c`) | 差异原因 |
|---|---|---|---|
| 靶点丢失 / 单帧掉点 | 用 `cam0` 2D + 历史深度兜底，或保持上一帧指令（`HOLDING`） | 严格拒绝（`NOT_STEREO_OBS`），输出 `candidate = null` | 影子模块只接受真实双目新观测，不伪造候选角 |
| 角度基准 | `act_angle(now) + err_vision(t_old)` | `Base` 系刚体变换 + 曝光时刻对齐角度 `angle(t_capture)` | 根治运动中延迟重复叠加引起的过冲 |
| CAD 出光方向 | 默认按 `(0, 0, 1)` 近似 | 必须显式提供单位出光向量，缺项报 `CAD_MISSING_EMITTER_DIR`，支持任意倾斜光轴 | 消除隐式假设，适配后续实测光轴标定 |
| 死区与步进限幅 | 内含控制律（死区、限速） | 纯几何候选角与误差诊断，不内嵌执行控制律 | 本轮「只算不发」职责隔离 |

---

## 4. 离线素材排查、主机基准与闭环仿真

### 兼容录制素材排查（明确列出缺项）
排查 `outputs/board_timing/loop.jsonl`、`outputs/board_timing/diag_head.jsonl`、`outputs/motion_diagnosis/` 后确认：**工作树中尚无同时包含 `3ace55b1` 真实双目 3D 关键点（含 `point_source` 与双路单调曝光时间戳）+ 同域 `aa55.status_ts_us` 实际角度回读的兼容板端录制数据**。
下一轮上板影子录制需补录的字段：`frame_seq`、`cam0_ts_us`、`cam1_ts_us`、`eval_ts_us`、`points_3d[6,12].{xyz_mm,source}`、`aa55.{act_yaw_deg,act_pitch_deg,status_ts_us,link_ok}`。

### 主机离线吞吐/耗时基准（**性能数字来自主机合成数据，不当作 RV1126B 实机性能**）
- 测试平台：`Darwin arm64`（主机合成数据）· 样本数：`2000` 帧（80% 真实有效帧 + 20% 故障注入，时间戳 `> UINT32_MAX`）
- 有效帧率：`80.0%`（`1600/2000`）· 拒绝率：`20.0%`（`NOT_STEREO_OBS: 100`, `PAIR_SKEW: 100`, `ANGLE_COVERAGE_INSUFFICIENT: 100`, `DUPLICATE_FRAME: 100`）
- 单帧计算耗时：中位数 **`0.0 us`**（亚微秒级）、P95 **`1.0 us`**、最大 **`2.0 us`**

### 合成闭环仿真对照（**过冲改善只来自合成仿真，不是实机结论**）
- 仿真条件：一阶云台模型（`tau=45 ms`, 最大转速 `90 °/s`, `30 Hz`, 测量噪声 `0.12°`, `+15°` 阶跃）：
  - **Mac 基线（`100 ms` 延迟，`act(now) + err(old)`）**：过冲 **`8.95°`**、`0.5°` 稳定时间 **未收敛**、稳态抖动 **`5.76°`**
  - **板端曝光锁存（`33.3 ms` 延迟，`angle(t_cap) + err(t_cap)`）**：过冲 **`0.14°`**、`0.5°` 稳定时间 **`166.7 ms`**、稳态抖动 **`0.00°`**

---

## 5. 尚未验证项与下一轮迁移收益验证计划

### 尚未验证项（需上板实测，本轮已止步待确认）
1. **RV1126B 实机 ARMv7 运行耗时**（Cortex-A53 上实测 `compute_us` 中位/P95）。
2. **`aa55.status_ts_us` 语义精核**：当前为 RV1126B 收到 STM32 串口回包的单调时刻（含几毫秒串口传输延迟），尚未扣除 UART 字节传输延迟；若需严格曝光语义需在板端标定固定传输偏置。
3. **真实光学出射点/方向与 GC8613 入瞳外参**：当前 v56 CAD 仍为机械代理。

### 下轮如何验证迁移收益（待你授权上板后）
1. 在 `dualvisiond` 主循环中以 `enabled=false` 默认关闭方式挂入 `voa_shadow_eval()`（仅写诊断日志，不接任何控制输出），开启影子录制 30 秒（静止 + 左右/上下匀速运动 + 遮挡恢复），直接跑通**板端真实数据回放**，核对 RV1126B 实测有效帧率、拒绝原因分布与 Cortex-A53 计算耗时；
2. 用同一段实机录制对比 Mac 基线与板端影子候选角的延迟差与过冲趋势，确认收益达标且零异常后，再由你拍板是否进入实体闭环接管。
