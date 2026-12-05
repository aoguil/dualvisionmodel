# 双目 25 点 NIR 契约 v1

供训练标注、Host 参考解算、RV1126B 端侧解算和驱动接口共同使用。Python 与 C/C++ 的公开声明分别位于 [`spec_25pt.py`](../src/dualvision/spec_25pt.py) 和 [`nir25_contract.h`](../edge/nir25_contract.h)。`NIR25_CONTRACT_VERSION = 1`。修改索引语义、门控语义或协议布局时须升版，接收方只接受已实现的版本。

## 关键点与坐标

数组下标就是点号。左右始终按被摄者解剖学方向定义，镜像图像须先还原标定方向。

| 点 | 枚举成员 | 解剖位置 |
| --- | --- | --- |
| P0 | `P0_LEFT_INNER_CANTHUS` | 左内眼角 |
| P1 | `P1_LEFT_OUTER_CANTHUS` | 左外眼角 |
| P2 | `P2_RIGHT_INNER_CANTHUS` | 右内眼角 |
| P3 | `P3_RIGHT_OUTER_CANTHUS` | 右外眼角 |
| P4 | `P4_NASION` | 鼻根 |
| P5 | `P5_NASAL_BRIDGE_MIDPOINT` | 鼻梁中点 |
| P6 | `P6_NOSE_TIP` | 鼻尖 |
| P7 | `P7_LEFT_ALAR_OUTER_EDGE` | 左鼻翼外缘 |
| P8 | `P8_RIGHT_ALAR_OUTER_EDGE` | 右鼻翼外缘 |
| P9 | `P9_LEFT_MOUTH_CORNER` | 左嘴角 |
| P10 | `P10_RIGHT_MOUTH_CORNER` | 右嘴角 |
| P11 | `P11_UPPER_LIP_MIDPOINT` | 上唇中点 |
| P12 | `P12_CHIN_TIP` | 下巴尖 |
| P13 | `P13_LEFT_ZYGOMATIC_PROMINENCE` | 左颧骨最突点 |
| P14 | `P14_RIGHT_ZYGOMATIC_PROMINENCE` | 右颧骨最突点 |
| P15 | `P15_LEFT_TRAGUS` | 左耳屏 |
| P16 | `P16_LEFT_UPPER_HELIX` | 左耳轮上缘 |
| P17 | `P17_RIGHT_TRAGUS` | 右耳屏 |
| P18 | `P18_RIGHT_UPPER_HELIX` | 右耳轮上缘 |
| P19 | `P19_STERNAL_NOTCH` | 胸骨切迹（锁骨窝） |
| P20 | `P20_ANTERIOR_NECK_MIDPOINT` | 前颈中点（喉结处） |
| P21 | `P21_LEFT_UPPER_LATERAL_NECK` | 左颈侧上点 |
| P22 | `P22_RIGHT_UPPER_LATERAL_NECK` | 右颈侧上点 |
| P23 | `P23_LEFT_NECK_SHOULDER_JUNCTION` | 左颈肩交界 |
| P24 | `P24_RIGHT_NECK_SHOULDER_JUNCTION` | 右颈肩交界 |

`SKULL_INDICES = (0, …, 18)`，19 点。`NECK_INDICES = (19, …, 24)`，6 点。输入和输出均为 25 槽定长数组，保留缺失点的槽位。

- 2D 观测为各自原生分辨率、正立、带畸变的像素 `(u, v)`，像素原点在左上，`u` 向右、`v` 向下。生产者负责将模型裁剪坐标还原为原生像素。
- 3D 点、光轴原点和靶区中心均为 cam0 光心坐标系下的 `mm`。cam0 为右手系，`+X` 向图像右、`+Y` 向下、`+Z` 沿光轴向前。方向和法向为同一坐标系的无量纲单位向量。复用 [DVSC v1](../src/dualvision/calibration.py) 双目参数及 cam0 到 cam1 的约定 $X_1=R_{01}X_0+T_{01}$，平移以 `mm` 表示。
- 头骨模板 $S_i$ 使用鼻根 $S_4$ 为原点。局部右手轴 `+X_s` 指向被摄者左侧，`+Y_s` 指向头顶，`+Z_s` 指向面部前方。模板导出时用两眼眼角中点的右至左连线取 `+X_s`，将 $S_4-S_{12}$ 正交投影到垂直于 `+X_s` 的平面后归一化为 `+Y_s`，叉积 `X_s × Y_s` 为 `+Z_s`。核验 $(S_6-S_4)\cdot Z_s>0$。输出中的 $X_s,Y_s,Z_s$ 表示这些轴经头骨拟合旋转到 cam0 后的单位向量。

## 稀疏解算与拟合

1. 每路使用独立内参和 Brown–Conrady 畸变系数去畸变。点的有效权重 $w=\texttt{confidence}\cdot\texttt{glare_weight}$。缺失点以全零观测表示，过曝抑制将相应 `glare_weight` 置零。两路权重均达到 `min_confidence`、像素位于各自图像内时，才可尝试共视解算。
2. 复用[稀疏 DLT](../src/dualvision/triangulation.py) 的归一化投影矩阵 $[I\mid0]$、$[R_{01}\mid T_{01}]$。两路各自的两行观测方程乘以 $\sqrt{w}$。排除极线不一致、交会退化、非有限解与任一相机深度非正的点。部署时按标定验证确定 DLT 的极线与交会容限。
3. 头骨共视集 $H$ 为 `P0–P18` 中通过上述 DLT 检查的高置信实测点。`skull_common_count = |H|`。当 $|H|\ge4$ 时用无权 Umeyama 拟合 $\hat P_i=sR_sS_i+t$，$s>0$、$R_s\in SO(3)$。中心化互协方差的最大奇异值须为正，次大奇异值须大于 `GEOMETRY_EPS` 乘最大奇异值，以拒绝共线退化。使用 SVD 的行列式修正确保旋转仍为右手系。模板、拟合和拟合后投影均须有效。
4. 在用于拟合的全部实测头骨点上计算 $E_H=\sqrt{\sum_{i\in H}\sum_{j=0}^{1}\|\pi_j(\hat P_i)-p_{ji}\|_2^2/(2|H|)}$。$\pi_j$ 返回相机 $j$ 的带畸变原生像素。每个点在每幅图的二维欧氏残差贡献一项。须先计算拟合残差再做 `4.0 px` 门控，拟合后的大残差不能从分母中删除。`safety.reproj_rmse_px` 报告这个头骨 RMSE，`reproj_valid` 表示已算出有限值。成功且 RMSE 合格时，用 $\hat P_i$ 回填 19 个头骨槽中无可用实测解的点，保留已三角化点及其来源。
5. 颈部 `P19–P24` 逐点独立 DLT。可用颈点还须通过两路各自 `≤ 4.0 px` 的原生像素重投影检查。颈点不进入 $H$、$E_H$、头骨模板拟合或回填。缺失颈点保持 `MISSING`。颈部输出可在头骨解算失败时用于诊断，出光仍由全帧门控。

`PointSource` 固定为 `MISSING=0`、`TRIANGULATED=1`、`TEMPLATE_FILLED=2`。缺失位置为 `[0,0,0]`。只有头骨槽可使用来源 `2`。25 点解算接口使用语义点稀疏匹配，遵循交接计划对 FaceMesh、商业黑盒 SDK 和 SGBM 的排除约束。

## 靶区几何

一帧请求一个 `target_id`，结果返回该区的 `target.center_cam0_mm` 和外向 `target.normal_cam0`。写 $m(A,B)=(A+B)/2$。`tri(A,B,C; h)` 用 $(B-A)\times(C-A)$ 求单位法向，再选取与解剖外向参考 $h$ 点积为正的符号。`normal(a,b; h)` 用 $a\times b$，符号规则相同。必要锚点缺失、向量为零、归一化后叉积范数 `≤ GEOMETRY_EPS`、法向与参考的点积绝对值 `≤ GEOMETRY_EPS` 或结果非有限时，靶区无效。外向参考由解剖坐标确定，因此背向入射会保留大于 90° 的角度。

颈部参考轴只使用独立三角化的点。$X_n=\operatorname{unit}(P_{23}-P_{24})$。将 $m(P_{21},P_{22})-m(P_{23},P_{24})$ 对 $X_n$ 正交化并归一化得 $Y_n$。$Z_n=X_n\times Y_n$ 指向颈部前方。左右方向分别为 $+X_n$ 和 $-X_n$。正交化使用同一无量纲退化容限。

| `TargetId` | 中心 $C$ | 外向法向 $n$ |
| --- | --- | --- |
| `NONE=0` | 无照射目标 | 无 |
| `NASOLABIAL_LEFT=1` | $P_7+\lambda(P_9-P_7)$ | `tri(P7, P9, P13; +Z_s)` |
| `NASOLABIAL_RIGHT=2` | $P_8+\lambda(P_{10}-P_8)$ | `tri(P8, P10, P14; +Z_s)` |
| `MOUTH_CORNER_LEFT=3` | $P_9$ | `tri(P9, P11, P13; +Z_s)` |
| `MOUTH_CORNER_RIGHT=4` | $P_{10}$ | `tri(P10, P11, P14; +Z_s)` |
| `EAR_LEFT=5` | $m(P_{15},P_{16})$ | `tri(P15, P16, P13; +X_s)` |
| `EAR_RIGHT=6` | $m(P_{17},P_{18})$ | `tri(P17, P18, P14; -X_s)` |
| `NECK_FRONT=7` | $m(P_{19},P_{20})$ | `normal(P23-P24, P20-P19; +Z_n)` |
| `NECK_LEFT=8` | $m(P_{21},P_{23})$ | `tri(P21, P23, P20; +X_n)` |
| `NECK_RIGHT=9` | $m(P_{22},P_{24})$ | `tri(P22, P24, P20; -X_n)` |

### 法令纹偏置

取同侧鼻翼外缘 $A$ 与嘴角 $M$，初始中心为 $m(A,M)$。以下眼睑及角膜保护带的保守下界约束整个光斑。$E_L,E_R$ 为下一节的眼球中心，$U=Y_s$ 向头顶。允许角度内，垂直光轴的包络半径 $R_{\mathrm{eff}}$ 在局部靶平面的最大投影半径按 $R_{\mathrm{eff}}/\cos 35^\circ$ 取上界。使用经验证的正数 $m_{\rm lid}=\texttt{eyelid_clearance_mm}$ 覆盖解剖与定位余量。

$$
\begin{aligned}
 y_{\max} &= \min(U\cdot E_L,U\cdot E_R)-15.0\ \mathrm{mm}
              -v_{\mathrm{head}}\Delta t_{\mathrm{sys}}
              -R_{\mathrm{eff}}/\cos 35^\circ-m_{\rm lid},\\
 \lambda &= \max\left(0.5,\frac{U\cdot A-y_{\max}}{U\cdot(A-M)}\right),\\
 C&=A+\lambda(M-A).
\end{aligned}
$$

仅当 $U\cdot\operatorname{unit}(A-M)>\texttt{GEOMETRY_EPS}$ 且 $\lambda\le1$ 时使用该中心。此时 $U\cdot C\le y_{\max}$，整个投影光斑与保护带保留至少 $m_{\rm lid}$ 间隔。若线段内无解，置 `TARGET_UNAVAILABLE`。保护带覆盖真实眼睑及角膜的范围、局部平面近似和光斑上界须通过光学验证。该区仍须通过眼球安全球及入射角检查。

## 眼部保护与断光

$$
\begin{aligned}
 E_L&=m(P_0,P_1)-13.0\ \mathrm{mm}\ Z_s,\\
 E_R&=m(P_2,P_3)-13.0\ \mathrm{mm}\ Z_s,\\
 R_{\mathrm{safe}}&=15.0\ \mathrm{mm}+R_{\mathrm{eff}}+v_{\mathrm{head}}\Delta t_{\mathrm{sys}}.
\end{aligned}
$$

向颅内沿 `−Z_s`，偏移 `EYE_RECESS_DEPTH_MM = 13.0`，头骨拟合尺度只作用于模板点。`EYE_BASE_RADIUS_MM = 15.0`。$R_{\mathrm{eff}}$ 为需保护的光程中垂直光轴截面的实测外包络上界，单位 `mm`。`DEFAULT_SPOT_REFF_MM = 25.0` 对应圆形标称直径 `5 cm`，`NARROW_SPOT_REFF_MM = 15.0` 对应 `3 cm`。若实测包络为 `5 cm × 5 cm` 方形，圆形外包络至少 `35.36 mm`。部署使用经验证的包络，标称值可用于离线夹具。$v_{\mathrm{head}}$ 单位 `mm/s`，是保护时间窗口内任一眼球中心的运动上界，包含平移与转动贡献。$\Delta t_{\mathrm{sys}}$ 单位 `s`，包括旧帧年龄和评估后的断光延迟上界，见下节时间规则。运动与时延未知时禁照。

光轴由评估时刻标定到 cam0 的实际原点 $O$ 和出射方向 $d_{\rm actual}$ 给出。目标有效时另计算拟瞄准方向 $d_{\rm plan}=\operatorname{unit}(C-O)$。对每个可计算的方向 $d$ 和每只眼 $E$，射线 $O+kd$ 的最近点参数为 $k=\max(0,(E-O)\cdot d)$。若 $\|O+kd-E\|_2\le R_{\mathrm{safe}}$，包含擦边和原点位于球内，立即断光。

外法向 $n$ 与由表面指向光源的方向 $-d$ 之间的夹角为 $\phi_d=\arccos(\operatorname{clamp}(-n\cdot d,-1,1))\cdot180/\pi$。`incidence_deg` 是实际与拟瞄准方向两个角度中的较大值。`incidence_valid` 要求两者均可计算。使用夹紧后的点积与 $\cos(35^\circ)$ 比较，边界等号通过。$\phi\le35.0^\circ$ 通过角度门控，$\phi>35.0^\circ$ 禁照且将 `guidance_flags` 的 `TURN_HEAD`（位 `0`）置位。

| `CutoffReason` | 掩码 | 触发条件 |
| --- | ---: | --- |
| `NONE` | `0x000` | 所有门控均通过 |
| `EYE_SPHERE_INTRUSION` | `0x001` | 任一已评估射线触及任一安全球 |
| `TOO_FEW_SKULL_POINTS` | `0x002` | 已解算的头骨共视高置信点 `< 4` |
| `REPROJ_RMSE_TOO_HIGH` | `0x004` | 头骨重投影 RMSE `> 4.0 px` |
| `NONFINITE_INPUT` | `0x008` | 任意输入浮点值含 NaN 或 Inf，含权重为零的观测 |
| `INVALID_CALIBRATION` | `0x010` | 双目或光轴标定缺失、失败、失配或未通过验证 |
| `INVALID_TIMESTAMP` | `0x020` | 时间戳异常、过期、回放或同步超限 |
| `INVALID_INPUT` | `0x040` | 其他协议、字段范围、运动上界或配置无效 |
| `INVALID_SKULL_FIT` | `0x080` | 共视点数达标但头骨模板、拟合、投影或眼球推算无效 |
| `TARGET_UNAVAILABLE` | `0x100` | 无选定靶区，或该区锚点、法向、偏置、光轴方向无法确定 |
| `INCIDENCE_TOO_LARGE` | `0x200` | 有效入射角 `> 35.0°` |

`CUTOFF_LASER` 对应字段 `safety.cutoff_laser`，沿用驱动接口名，实物光源为交接计划指定的 NIR LED。任一原因成立时立即置 `true` 并请求硬件断光。`cutoff_reasons` 按位 OR 合并可确认的原因。前置数据缺失时跳过依赖该数据的检查，由前置失败原因断光。`target.valid` 可以在角度超限或其他独立条件失败时为 `true`，供诊断使用。

驱动从禁照状态启动。无法解码、未知版本或保留位、断流、过期结果均保持或触发禁照。无法提取可信帧 ID 时直接禁照，有可信 ID 时可返回故障结果。`cutoff_laser=false` 表示本帧软件门控通过。实际使能还需驱动确认光轴已对准并稳定、帧仍新鲜且独立硬件互锁已满足。急停及独立看门狗遵循交接计划的 `< 1 ms` 硬件断光目标，软件协议和本地测试只覆盖软件判定与互操作性。

## 帧字段和时间规则

结构体成员名就是 JSON `payload` 中同层键名。一个输入 `FrameInput` 对应一个 `FrameResult`，同一流内 `frame_id` 按帧严格递增，输出匹配输入的 ID 和 `target_id`。未知目标 ID 走 `INVALID_INPUT`，可返回的故障结果将其归一为 `NONE`。每个 `ViewObservation` 的 `width_px`、`height_px` 必须与该路已加载标定一致。`calibration_crc32` 引用已验证的 DVSC v1 文件的负载 CRC-32。光轴使用该流已验证的光源到 cam0 标定，标定和门控预算作为同一会话的配置管理。

`cam0.timestamp_us`、`cam1.timestamp_us` 为各路参与定位的最早曝光时间，`gate.eval_timestamp_us` 为评估和获取实际光轴状态的时刻。三者在同一单调时钟域，单位 `µs`，取整数 `[0, MAX_TIMESTAMP_US]`。已有 ms 数据经同步和单位转换后进入此接口。`t_old=min(t0,t1)`，`t_new=max(t0,t1)`。以下任一条件触发 `INVALID_TIMESTAMP`。

- 时间戳缺失或越界，时钟域不可比，或者相对本流最后接受的帧出现重复或倒退的 `frame_id`、任一路捕获时间或评估时间。
- `t_new > eval_timestamp_us`、两帧相差 `> max_pair_skew_us`，或 `eval_timestamp_us - t_old > max_frame_age_us`。先比较再减法，避免无符号下溢。实时接收端还以本地可信时钟复核新鲜度。

`max_pair_skew_us` 和 `max_frame_age_us` 是会话批准的非负和正数预算。令 $\Delta t_{\mathrm{sys}}=(\texttt{eval_timestamp_us}-t_{\rm old})/10^6+\texttt{post_eval_delay_s}$。`post_eval_delay_s` 为正数上界，覆盖评估、传输、调度和驱动完全断光的剩余时间。`head_speed_mm_s` 是经验证的非负上界。`spot_reff_mm`、`eyelid_clearance_mm` 为正数。`min_confidence` 为 `(0,1]`，`confidence`、`glare_weight` 为 `[0,1]`。`beam_direction_cam0` 的范数与 `1` 的偏差须 `≤ GEOMETRY_EPS`，通过后归一化再计算。配置不全或实际光轴无法可信地匹配评估时刻时禁照。

两个 `points` 输入数组和结果的 `points` 数组都按 P0 至 P24 顺序。3D 向量按 `[x,y,z]`。`target.valid`、`reproj_valid`、`eye_spheres_valid`、`incidence_valid` 各自控制对应数值字段的可用性。未计算或无效的数值置零，包含各无效向量的全部分量。该表示可将数值零与未计算状态区分开。

## 传输格式

### 二进制 NI25

记录为 20 字节头加定长负载。头按 Python `struct` 格式 `<4sIIII`，依次为 ASCII `NI25`、`contract_version`、`message_kind`、`payload_bytes`、`payload_crc32`。后四项均为小端 `u32`。`payload_crc32` 使用 DVSC v1 同款 CRC-32，即 `zlib.crc32(payload) & 0xffffffff`。

| `message_kind` | 负载结构 | 字节数 |
| --- | --- | ---: |
| `FRAME_INPUT=1` | `FrameInput` | 1753 |
| `FRAME_RESULT=2` | `FrameResult` | 764 |

负载按 C 结构体声明顺序逐成员编码，内嵌结构递归展开，数组正序展开。无对齐填充。`double` 编为 IEEE 754 binary64 小端，`uint8_t`/`uint32_t`/`uint64_t` 按固定宽度小端，`bool` 用单字节 `0` 或 `1`。C 枚举与标志由结构体中对应固定宽度成员承载。对端先校验完整长度、CRC、版本和类型，再逐字段解码并检查取值。原生结构体的 `sizeof` 和内存布局随 ABI 变化，编解码以逐字段格式为准。

### JSON Schema

UTF-8 对象 `{"contract_version":1,"message_kind":1,"payload":{…}}`。字段完整、唯一，数字必须有限。类型、字段和数组长度遵循以下 Draft 2020-12 schema。上一节的标定、时间、门控及诊断有效性规则在结构验证后执行。

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["contract_version", "message_kind", "payload"],
  "properties": {
    "contract_version": {"const": 1},
    "message_kind": {"type": "integer", "enum": [1, 2]},
    "payload": {"type": "object"}
  },
  "oneOf": [
    {"properties": {"message_kind": {"const": 1}, "payload": {"$ref": "#/$defs/frame_input"}}},
    {"properties": {"message_kind": {"const": 2}, "payload": {"$ref": "#/$defs/frame_result"}}}
  ],
  "$defs": {
    "u32": {"type": "integer", "minimum": 0, "maximum": 4294967295},
    "time_us": {"type": "integer", "minimum": 0, "maximum": 9007199254740991},
    "target_id": {"type": "integer", "minimum": 0, "maximum": 9},
    "vec3": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
    "observation_2d": {
      "type": "object", "additionalProperties": false,
      "required": ["u_px", "v_px", "confidence", "glare_weight"],
      "properties": {
        "u_px": {"type": "number"}, "v_px": {"type": "number"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "glare_weight": {"type": "number", "minimum": 0, "maximum": 1}
      }
    },
    "view_observation": {
      "type": "object", "additionalProperties": false,
      "required": ["timestamp_us", "width_px", "height_px", "points"],
      "properties": {
        "timestamp_us": {"$ref": "#/$defs/time_us"},
        "width_px": {"$ref": "#/$defs/u32", "minimum": 1},
        "height_px": {"$ref": "#/$defs/u32", "minimum": 1},
        "points": {"type": "array", "minItems": 25, "maxItems": 25, "items": {"$ref": "#/$defs/observation_2d"}}
      }
    },
    "gate_input": {
      "type": "object", "additionalProperties": false,
      "required": ["eval_timestamp_us", "max_pair_skew_us", "max_frame_age_us", "min_confidence", "spot_reff_mm", "head_speed_mm_s", "post_eval_delay_s", "eyelid_clearance_mm", "beam_origin_cam0_mm", "beam_direction_cam0"],
      "properties": {
        "eval_timestamp_us": {"$ref": "#/$defs/time_us"},
        "max_pair_skew_us": {"$ref": "#/$defs/time_us"},
        "max_frame_age_us": {"$ref": "#/$defs/time_us", "minimum": 1},
        "min_confidence": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "spot_reff_mm": {"type": "number", "exclusiveMinimum": 0},
        "head_speed_mm_s": {"type": "number", "minimum": 0},
        "post_eval_delay_s": {"type": "number", "exclusiveMinimum": 0},
        "eyelid_clearance_mm": {"type": "number", "exclusiveMinimum": 0},
        "beam_origin_cam0_mm": {"$ref": "#/$defs/vec3"},
        "beam_direction_cam0": {"$ref": "#/$defs/vec3"}
      }
    },
    "frame_input": {
      "type": "object", "additionalProperties": false,
      "required": ["frame_id", "calibration_crc32", "target_id", "cam0", "cam1", "gate"],
      "properties": {
        "frame_id": {"$ref": "#/$defs/u32"},
        "calibration_crc32": {"$ref": "#/$defs/u32"},
        "target_id": {"$ref": "#/$defs/target_id"},
        "cam0": {"$ref": "#/$defs/view_observation"},
        "cam1": {"$ref": "#/$defs/view_observation"},
        "gate": {"$ref": "#/$defs/gate_input"}
      }
    },
    "solved_point": {
      "type": "object", "additionalProperties": false,
      "required": ["xyz_cam0_mm", "source"],
      "properties": {
        "xyz_cam0_mm": {"$ref": "#/$defs/vec3"},
        "source": {"type": "integer", "enum": [0, 1, 2]}
      }
    },
    "target_geometry": {
      "type": "object", "additionalProperties": false,
      "required": ["valid", "center_cam0_mm", "normal_cam0"],
      "properties": {
        "valid": {"type": "boolean"},
        "center_cam0_mm": {"$ref": "#/$defs/vec3"},
        "normal_cam0": {"$ref": "#/$defs/vec3"}
      }
    },
    "safety_result": {
      "type": "object", "additionalProperties": false,
      "required": ["cutoff_laser", "cutoff_reasons", "guidance_flags", "skull_common_count", "reproj_valid", "reproj_rmse_px", "eye_spheres_valid", "left_eye_center_cam0_mm", "right_eye_center_cam0_mm", "eye_safe_radius_mm", "incidence_valid", "incidence_deg"],
      "properties": {
        "cutoff_laser": {"type": "boolean"},
        "cutoff_reasons": {"type": "integer", "minimum": 0, "maximum": 1023},
        "guidance_flags": {"type": "integer", "minimum": 0, "maximum": 1},
        "skull_common_count": {"type": "integer", "minimum": 0, "maximum": 19},
        "reproj_valid": {"type": "boolean"},
        "reproj_rmse_px": {"type": "number", "minimum": 0},
        "eye_spheres_valid": {"type": "boolean"},
        "left_eye_center_cam0_mm": {"$ref": "#/$defs/vec3"},
        "right_eye_center_cam0_mm": {"$ref": "#/$defs/vec3"},
        "eye_safe_radius_mm": {"type": "number", "minimum": 0},
        "incidence_valid": {"type": "boolean"},
        "incidence_deg": {"type": "number", "minimum": 0, "maximum": 180}
      }
    },
    "frame_result": {
      "type": "object", "additionalProperties": false,
      "required": ["frame_id", "target_id", "points", "target", "safety"],
      "properties": {
        "frame_id": {"$ref": "#/$defs/u32"},
        "target_id": {"$ref": "#/$defs/target_id"},
        "points": {"type": "array", "minItems": 25, "maxItems": 25, "items": {"$ref": "#/$defs/solved_point"}},
        "target": {"$ref": "#/$defs/target_geometry"},
        "safety": {"$ref": "#/$defs/safety_result"}
      }
    }
  }
}
```
