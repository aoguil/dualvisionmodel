# 3 号板跟随失能观察记录

以 /api/status 的 aa55.motor_on 从 true 到 false 标记事件。该字段反映 RV 发出的使能位，不能单凭它确认 STM32 实际扭矩。act_yaw_deg 为回读角。关闭期间 cmd_yaw_deg 会跟着反馈更新，不能据此认定主机主动命令反转。

## OFF-01 · 2026-12-16 · 侧脸低头、窄角鼻部接近下边缘

- 3 号板，自动跟随，Yaw ±80°。CAM0 广角能看到更多脸部，CAM1 窄角仍可见双眼，鼻部靠近下沿，手部遮挡部分鼻口。用户观察到鼻部重新进入画面后抖动消失。
- 从 seq 99935 附近开始约 9.83 秒，180 次采样、177 个不同帧号。173 次双路 face_ok。SEARCHING 152 次、SOFT_3D 15 次、JUMP_REJECT 13 次、LOCKED 0 次。
- 多次 OFF 时 Yaw 回退、ON 时追回。例如 OFF 48.5° → 38.9°，ON 39.0° → 49.3°。另一次 OFF 51.8° → 38.6°，ON 38.4° → 50.1°。
- 已观察到失能指令与回退反复相伴。尚未确定每次失能的触发分支、回退的机械或固件原因。P5 是鼻梁中点，P6 是鼻尖，不能把 P6 出画直接等同于 P5 无效。
- 候选方案为短时位置保持，尚未实施。排查期间保持原控制逻辑。

## 后续记录

按事件保存帧号、持续时间、双路 face_ok、P5 来源、追踪状态、同步差、串口错误计数变化、OFF 前后实测角和重新使能后的角度。分别标注失能后是否回退、是否反复追回。单次 OFF 不等同于抖动。

## OFF-02 · 2026-12-16 · 单路检出期间短暂失能（待复现）

seq 104009–104453，17.52 秒共 300 次采样，捕获 15 次 ON → OFF。其中 9 次首个 OFF 采样仅 CAM0 检出，8 次只采到一个 OFF 样本。另 6 次首个 OFF 采样双路检出。全程 link_ok 为真，tx_timeouts、rx_crc_errors 均为零。未确认单路检出为触发原因，短事件的实际时长需要控制周期日志验证。未复现 OFF-01 的约 10° 周期回退。

本机记录 outputs/aa55_cases/104009.txt（未纳入 Git），列依次为 seq、timestamp_us、motor_on、act_yaw_deg、cmd_yaw_deg、track_state、cam0_face_ok、cam1_face_ok、P5 source、link_ok、tx_timeouts、rx_crc_errors、sync_delta_ms。
