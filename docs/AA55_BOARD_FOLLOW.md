# RV1126B 无光相机跟随联调

板端程序为 dualvisiond。旧模型机 NIR_facetracking 的 stm32_uart.py（a5a16c7）提供线协议参考。新路径与 --uart 的 GB01 模式互斥，禁止与 --mock-mode 或 --record-head 合用。未指定串口时不访问驱动。没有更改开机服务。

## 串口

以下为默认 v1.1 无光模式。恒流扩展、联锁及网页只读状态见 [AA55 v1.1 / v1.2 协议](STM32_UART_PROTOCOL_V12.md)。

- --follow-uart PATH 使用 115200、8N1、无流控，约 30 Hz。单独指定时持续发停机帧并读反馈，属于主动通信，不能与其他串口进程共用。
- AA55 01 07 控制帧的两个占空比恒为零，Pitch 后接 Yaw，角度为 0.1° 有符号小端数。Ctl 只有 0 或 1。CRC8 多项式 0x07，初值 0，包含帧头。
- AA55 81 04 或 81 08 回传 Yaw 后接 Pitch。解析 82 电池遥测，跳过交织的文本。24 ms 回复窗口为本项目暂定值，异常停跟，退出尝试发送三帧停机。线缆断开时停机依赖驱动板自身机制。协议无序号，无法完全排除迟到回包。
- --follow-signs XY 额外启用运动。第一个符号为画面向右对应的 Yaw 电机方向，第二个为画面向上对应的 Pitch 电机方向。只接受两个加减号。新硬件未核定方向，禁止照搬模拟符号。只有确认固件、轴向、机械零位、停机语义及实际行程后才适合实机运动验收。

## 运动输入

当前 GC8613 + GC2093 的 AA55 模式默认将 cam1 的垂直消隐设为 45 行，STREAMON 推迟 16000 微秒，以减小两路曝光的相位差。可通过 --cam1-vblank 和 --cam1-delay-us 覆盖。相位随启动变化，需看实测同步差。四缓冲时直接借用 V4L2 最新帧直至下次轮询。仅用测得的裁剪框更新 FaceMesh，避免用预测框反复推算速度。

以下两点鼻部要求用于启动与重新获取。连续跟随时允许最长 100 ms 的辅助观测，至少四个相同身份的当前三角化点须对位移达成多数一致，并通过两路当前 P5 像素位移复核。无鼻部深度时另需双眼区域及鼻翼或面颊支持。辅助观测不能启动跟随、刷新参考帧或回写 3D。无光模式独立检查两路时间戳递增、20 ms 配对差和 120 ms 观测年龄。NI25 的 80 ms 出光门限保持不变。触限后阻止继续向外反复启动。

使用 DV_PROFILE_FRAMES=1 采样后运行 scripts/analyze_aa55.py 和 scripts/board_timing.py。DVOBS 最后两列为同帧旧入口是否接受和当前视觉来源（0 拒绝、1 直接、2 短时辅助）。视觉有效帧统计发生在串口重获、反馈和限位判断之前。固定相机加伪串口不能模拟实际转动带来的画面回中。

仅使用实时双摄原始检测和 NI25 三角化，禁止使用显示保留点。使用 cam1 光轴，P5 优先，P4 备用。P4–P6 至少两处实测，共同头骨点至少六个，同步差不超过 20 ms，最大对极门限 4 px。允许合格 SOFT_3D，独立于出光路径。接收三轮有效反馈并连续三次采到合格新视觉结果才进入跟随。按较早一路采集时间查找历史反馈，反馈的时间为板端收到状态帧的时间。帧龄上限 160 ms，反馈上限 70 ms。暂定软件角度窗口 Yaw ±35°、Pitch ±20°，限速分别为 12°/s、8°/s，限加速度 60°/s²、40°/s²。以上均非实测机械能力。

使用板端 /userdata/dualvision/stereo.dvsc（本次 CRC f8ce8ae7），不得用当前本地 938 mm 异常标定覆盖。启动时基线范围检查仅作粗筛。原始执行日志见 outputs/board_timing/aa55.log。AA55 日志中的 enabled 为使能指令数量，不代表实物移动。网页原有 GB01 状态不代表 AA55 回读。

## 板端自测

在包含 peer、fixture 的板端目录运行以下脚本，仅使用伪终端。peer 模拟回传角度，并在 faults 模式注入一次 CRC 错误和一次丢包。

```sh
set -e
for mode in monitor faults limit; do
  ./peer "$mode" > "test.$mode" &
  pid=$!
  sleep 1
  dev=$(head -1 "test.$mode")
  case "$dev" in /dev/pts/[0-9]*) ;; *) exit 1;; esac
  signs=monitor
  if [ "$mode" != monitor ]; then signs=-+; fi
  ./fixture "$dev" "$signs"
  wait "$pid"
  cat "test.$mode"
done
```

真实摄像头测试由 Carbon 独占。运行前检查无其他采集，执行 RkLunch-stop.sh，确认 21d20000.vpss suspended，退出后恢复 rkipc 并验证 active。板端临时目录 /tmp/aa55.IaPVr1 重启后可能消失。重新构建可用 make -C edge BUILD_DIR=/tmp/dv-aa55 /tmp/dv-aa55/rv1126b/dualvisiond。测试工程源码为 tests/aa55_fixture.c 和 tests/aa55_pty.c。
