#!/usr/bin/env bash
# One-command Dual-Cam (CSI0 /dev/video1 + CSI1 /dev/video12, auto-detected)
# live stream + MIPI drop-rate monitor.
#
# Built-in RV1126B 30fps Dual 4-lane recipe (verified 60s, 3660 frames, 0% drop, 0 CRC/ECC2):
#   When CSI0=GC8613 (4K) + CSI1=IMX415 run simultaneously, IMX415 automatically switches to
#   full-FOV 2x2 Binning 1080p@30fps (SGBRG12_1X12/1944x1097 -> 1920x1080 GB12) with:
#     - compact_test = "0 0 0 0" (avoids rkcif GB12 compact DMA hang)
#     - REGHOLD I2C VMAX=2250 (0x08CA), HMAX=1100 (0x044C) (30.000 fps, 65.6 MPix/s)
#   Combined active line rate = 259.2 + 65.6 = 324.8 MPix/s < 333.33 MHz (dclk_cif).
#
# Usage:
#   ./scripts/test_dualcam_drop.sh [host=192.168.10.103] [interval_sec=1] \
#       [--cam0-only | --cam1-only | --both] \
#       [--imx415-mode auto|binning|4k] \
#       [--dual4k-fps 15] [--key PATH]
set -euo pipefail

HOST="192.168.10.103"
INTERVAL="1"
SSH_KEY="$HOME/.ssh/rv1126b_ed25519"
MODE="both"
IMX415_MODE="auto"
DUAL4K_FPS="15"

pos=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cam0-only)    MODE="cam0" ;;
    --cam1-only)    MODE="cam1" ;;
    --both)         MODE="both" ;;
    --imx415-mode)  IMX415_MODE="${2:?missing --imx415-mode value}"; shift ;;
    --dual4k-fps)   DUAL4K_FPS="${2:?missing --dual4k-fps value}"; shift ;;
    --key)          SSH_KEY="${2:?missing --key value}"; shift ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      if [ "$pos" -eq 0 ]; then
        HOST="$1"
      elif [ "$pos" -eq 1 ]; then
        INTERVAL="$1"
      elif [ "$pos" -eq 2 ]; then
        SSH_KEY="$1"
      else
        echo "Unknown argument: $1" >&2
        exit 2
      fi
      pos=$((pos + 1))
      ;;
  esac
  shift
done

case "$IMX415_MODE" in
  auto|binning|4k) ;;
  *) echo "Invalid --imx415-mode: $IMX415_MODE (expected auto|binning|4k)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SSH_OPTS=(-i "$SSH_KEY" -o ConnectTimeout=5 -o BatchMode=yes)

WATCH_PID=""
CLEANED=0

cleanup() {
  [ "$CLEANED" -eq 1 ] && return 0
  CLEANED=1
  if [ -n "$WATCH_PID" ]; then
    kill -TERM "$WATCH_PID" 2>/dev/null || true
    wait "$WATCH_PID" 2>/dev/null || true
  fi
  echo ""
  echo "[cleanup] Stopping remote v4l2-ctl stream(s) on root@$HOST..."
  ssh "${SSH_OPTS[@]}" "root@$HOST" '
    for pf in /tmp/dualcam_drop_c0.pid /tmp/dualcam_drop_c1.pid /tmp/csi1_drop_test.pid; do
      if [ -f "$pf" ]; then
        pid=$(cat "$pf" 2>/dev/null || true)
        if [ -n "$pid" ]; then
          kill -TERM "$pid" 2>/dev/null || true
          sleep 0.25
          kill -KILL "$pid" 2>/dev/null || true
        fi
        rm -f "$pf"
      fi
    done
    rm -f /tmp/dualcam_drop_c0.log /tmp/dualcam_drop_c1.log /tmp/csi1_drop_test.log
    st=$(cat /sys/devices/platform/21d20000.vpss/power/runtime_status 2>/dev/null || echo unknown)
    echo "[cleanup] Done. VPSS=$st"
  ' 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[1/3] Checking detected sensors & VPSS on root@$HOST (mode=$MODE, imx415=$IMX415_MODE)..."
ssh "${SSH_OPTS[@]}" "root@$HOST" "MODE='$MODE' sh -s" <<'REMOTE_EOF'
set -eu
st=$(cat /sys/devices/platform/21d20000.vpss/power/runtime_status 2>/dev/null || echo unknown)
if [ "$st" = "error" ]; then
  echo "ERROR: VPSS runtime_status=error; reboot the board first." >&2
  exit 10
fi
up=$(awk '{print int($1)}' /proc/uptime)
sub0=$(grep -H "3-00" /sys/class/video4linux/v4l-subdev*/name 2>/dev/null | head -n 1 || true)
sub1=$(grep -H "4-00" /sys/class/video4linux/v4l-subdev*/name 2>/dev/null | head -n 1 || true)
echo "  Uptime: ${up}s | VPSS status: $st"
echo "  CSI0 (cam0 /dev/video1):  ${sub0:-(none detected)}"
echo "  CSI1 (cam1 /dev/video12): ${sub1:-(none detected)}"

if [ "$MODE" = "cam0" ] && [ -z "$sub0" ]; then
  echo "ERROR: --cam0-only requested but no sensor detected on CSI0 (i2c3)." >&2
  exit 11
fi
if [ "$MODE" = "cam1" ] && [ -z "$sub1" ]; then
  echo "ERROR: --cam1-only requested but no sensor detected on CSI1 (i2c4)." >&2
  exit 11
fi
if [ "$MODE" = "both" ] && [ -z "$sub0" ] && [ -z "$sub1" ]; then
  echo "ERROR: No camera sensors detected on either CSI0 (i2c3) or CSI1 (i2c4)." >&2
  exit 11
fi
REMOTE_EOF

echo "[2/3] Starting raw VICAP stream(s)..."
ssh "${SSH_OPTS[@]}" "root@$HOST" \
  "MODE='$MODE' IMX415_MODE='$IMX415_MODE' DUAL4K_FPS='$DUAL4K_FPS' sh -s" <<'REMOTE_EOF'
set -eu
for pf in /tmp/dualcam_drop_c0.pid /tmp/dualcam_drop_c1.pid /tmp/csi1_drop_test.pid; do
  if [ -f "$pf" ]; then
    old=$(cat "$pf" 2>/dev/null || true)
    [ -n "$old" ] && { kill -TERM "$old" 2>/dev/null || true; sleep 0.2; kill -KILL "$old" 2>/dev/null || true; }
    rm -f "$pf"
  fi
done

if ps w 2>/dev/null | grep -E "(^|[ /])rkipc([[:space:]]|$)" | grep -v grep >/dev/null 2>&1; then
  # Guard: stopping rkipc during early boot (<30s) while ISP/VPSS is initializing can lock the SoC.
  while true; do
    up=$(awk '{print int($1)}' /proc/uptime)
    [ "$up" -ge 30 ] && break
    echo "  Waiting for board uptime >= 30s before stopping rkipc (now ${up}s)..."
    sleep 3
  done
  echo "  Stopping rkipc safely..."
  sh /oem/usr/bin/RkLunch-stop.sh >/dev/null 2>&1 || true
  i=0
  while [ $i -lt 30 ]; do
    st=$(cat /sys/devices/platform/21d20000.vpss/power/runtime_status 2>/dev/null || echo unknown)
    [ "$st" = "suspended" ] && break
    [ "$st" = "error" ] && { echo "ERROR: VPSS entered error!" >&2; exit 12; }
    sleep 0.5
    i=$((i+1))
  done
fi

subdev_path_by_bus() {
  bus="$1"
  for s in /sys/class/video4linux/v4l-subdev*; do
    [ -r "$s/name" ] || continue
    if grep -q "${bus}-00" "$s/name" 2>/dev/null; then
      echo "/dev/$(basename "$s")"
      return 0
    fi
  done
  return 0
}

subdev_name_by_bus() {
  bus="$1"
  grep -h "${bus}-00" /sys/class/video4linux/v4l-subdev*/name 2>/dev/null | head -n 1 || true
}

sub0_name=$(subdev_name_by_bus 3)
sub1_name=$(subdev_name_by_bus 4)
sub0_dev=$(subdev_path_by_bus 3)
sub1_dev=$(subdev_path_by_bus 4)

run_c0=0; run_c1=0
[ "$MODE" != "cam1" ] && [ -n "$sub0_name" ] && run_c0=1
[ "$MODE" != "cam0" ] && [ -n "$sub1_name" ] && run_c1=1

is_dual_gc8613_imx415=0
if [ "$run_c0" -eq 1 ] && [ "$run_c1" -eq 1 ]; then
  case "${sub0_name}|${sub1_name}" in
    *gc8613*\|*imx415*|*imx415*\|*gc8613*) is_dual_gc8613_imx415=1 ;;
  esac
fi

eff_imx_mode="$IMX415_MODE"
if [ "$eff_imx_mode" = "auto" ]; then
  if [ "$is_dual_gc8613_imx415" -eq 1 ]; then
    eff_imx_mode="binning"
  else
    eff_imx_mode="4k"
  fi
fi

# Safety cap for explicit dual-4K mode: RV1126B dclk_cif=333MHz hard-locks above ~15fps when both are 4K.
if [ "$is_dual_gc8613_imx415" -eq 1 ] && [ "$eff_imx_mode" = "4k" ]; then
  if [ "$DUAL4K_FPS" -gt 15 ]; then
    echo "  WARNING: Dual-4K > 15fps exceeds RV1126B dclk_cif=333MHz and can hard-lock; capping to 15fps."
    DUAL4K_FPS=15
  fi
  vts=$((67500 / DUAL4K_FPS))
  gc_vb=$((vts - 2160))
  imx_vb=$((vts - 2192))
  echo "  Dual-4K safe pacing: ${DUAL4K_FPS}fps (VTS=${vts}, gc8613 vblank=${gc_vb}, imx415 vblank=${imx_vb})"
fi

set_imx415_i2c_timing() {
  bus="$1"
  # Sony IMX415 p55 2x2 Binning 30.000fps: VMAX=2250 (0x08CA), HMAX=1100 (0x044C) via REGHOLD (0x3001)
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x01 0x01
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x24 0xca
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x25 0x08
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x28 0x4c
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x29 0x04
  i2ctransfer -f -y "$bus" w3@0x37 0x30 0x01 0x00
  rb=$(i2ctransfer -f -y "$bus" w2@0x37 0x30 0x24 r2 w2@0x37 0x30 0x28 r2)
  echo "  IMX415 i2c-${bus} REGHOLD timing verified (VMAX_L VMAX_H HMAX_L HMAX_H): $rb"
}

start_cam() {
  idx="$1"      # 0 or 1
  label="$2"
  dev="$3"
  sub_name="$4"
  sub_dev="$5"
  pidfile="$6"
  logfile="$7"

  if [ "$idx" -eq 0 ]; then
    media="/dev/media0"; cif="rkcif-mipi-lvds"; dphy="rockchip-csi2-dphy0"; bus=3
  else
    media="/dev/media1"; cif="rkcif-mipi-lvds2"; dphy="rockchip-csi2-dphy3"; bus=4
  fi

  case "$sub_name" in
    *imx415*)
      if [ "$eff_imx_mode" = "binning" ]; then
        echo "0 0 0 0" > "/sys/devices/platform/${cif}/compact_test"
        media-ctl -d "$media" --set-v4l2 "\"${sub_name}\":0[fmt:SGBRG12_1X12/1944x1097]"
        media-ctl -d "$media" --set-v4l2 "\"${dphy}\":0[fmt:SGBRG12_1X12/1944x1097]"
        media-ctl -d "$media" --set-v4l2 "\"rockchip-mipi-csi2\":0[fmt:SGBRG12_1X12/1944x1097]"
        FMT="width=1920,height=1080,pixelformat=GB12"
        nohup v4l2-ctl -d "$dev" --set-fmt-video="$FMT" \
          --stream-mmap=3 --stream-to=/dev/null >"$logfile" 2>&1 </dev/null &
        echo $! > "$pidfile"
        sleep 0.8
        set_imx415_i2c_timing "$bus"
        echo "  Started $label ($dev, IMX415 full-FOV 2x2 Binning 1920x1080 GB12 @ 30fps) pid=$(cat "$pidfile")"
        return 0
      else
        echo "1 1 1 1" > "/sys/devices/platform/${cif}/compact_test"
        media-ctl -d "$media" --set-v4l2 "\"${sub_name}\":0[fmt:SGBRG10_1X10/3864x2192]"
        media-ctl -d "$media" --set-v4l2 "\"${dphy}\":0[fmt:SGBRG10_1X10/3864x2192]"
        media-ctl -d "$media" --set-v4l2 "\"rockchip-mipi-csi2\":0[fmt:SGBRG10_1X10/3864x2192]"
        if [ "$is_dual_gc8613_imx415" -eq 1 ]; then
          v4l2-ctl -d "$sub_dev" --set-ctrl "vertical_blanking=${imx_vb}" >/dev/null
        else
          v4l2-ctl -d "$sub_dev" --set-ctrl "vertical_blanking=58" >/dev/null
        fi
        FMT="width=3840,height=2160,pixelformat=GB10"
      fi
      ;;
    *gc8613*)
      if [ "$is_dual_gc8613_imx415" -eq 1 ] && [ "$eff_imx_mode" = "4k" ]; then
        v4l2-ctl -d "$sub_dev" --set-ctrl "vertical_blanking=${gc_vb}" >/dev/null
      else
        v4l2-ctl -d "$sub_dev" --set-ctrl "vertical_blanking=90" >/dev/null
      fi
      FMT="width=3840,height=2160,pixelformat=RG10"
      ;;
    *sc530ai*) FMT="width=2880,height=1616,pixelformat=BG10" ;;
    *gc2093*)  FMT="width=1920,height=1080,pixelformat=RG10" ;;
    *)         FMT="" ;;
  esac

  if [ -n "$FMT" ]; then
    nohup v4l2-ctl -d "$dev" --set-fmt-video="$FMT" \
      --stream-mmap=3 --stream-to=/dev/null >"$logfile" 2>&1 </dev/null &
  else
    nohup v4l2-ctl -d "$dev" \
      --stream-mmap=3 --stream-to=/dev/null >"$logfile" 2>&1 </dev/null &
  fi
  echo $! > "$pidfile"
  echo "  Started $label ($dev, ${FMT:-native}) pid=$(cat "$pidfile")"
}

# Start IMX415 FIRST when running dual GC8613+IMX415 in binning mode so HMAX=1100 is locked BEFORE GC8613 joins!
if [ "$is_dual_gc8613_imx415" -eq 1 ] && [ "$eff_imx_mode" = "binning" ]; then
  case "$sub1_name" in
    *imx415*)
      start_cam 1 "cam1/CSI1" "/dev/video12" "$sub1_name" "$sub1_dev" "/tmp/dualcam_drop_c1.pid" "/tmp/dualcam_drop_c1.log"
      sleep 0.4
      start_cam 0 "cam0/CSI0" "/dev/video1"  "$sub0_name" "$sub0_dev" "/tmp/dualcam_drop_c0.pid" "/tmp/dualcam_drop_c0.log"
      ;;
    *)
      start_cam 0 "cam0/CSI0" "/dev/video1"  "$sub0_name" "$sub0_dev" "/tmp/dualcam_drop_c0.pid" "/tmp/dualcam_drop_c0.log"
      sleep 0.4
      start_cam 1 "cam1/CSI1" "/dev/video12" "$sub1_name" "$sub1_dev" "/tmp/dualcam_drop_c1.pid" "/tmp/dualcam_drop_c1.log"
      ;;
  esac
else
  if [ "$run_c0" -eq 1 ]; then
    start_cam 0 "cam0/CSI0" "/dev/video1" "$sub0_name" "$sub0_dev" "/tmp/dualcam_drop_c0.pid" "/tmp/dualcam_drop_c0.log"
  fi
  if [ "$run_c1" -eq 1 ]; then
    [ "$run_c0" -eq 1 ] && sleep 0.5
    start_cam 1 "cam1/CSI1" "/dev/video12" "$sub1_name" "$sub1_dev" "/tmp/dualcam_drop_c1.pid" "/tmp/dualcam_drop_c1.log"
  fi
fi
sleep 0.5
REMOTE_EOF

echo "[3/3] Launching live drop monitor (Ctrl+C will stop both monitor and remote stream(s))..."
"$SCRIPT_DIR/watch_dualcam_drop.sh" "$INTERVAL" "$HOST" "$SSH_KEY" &
WATCH_PID=$!
wait "$WATCH_PID" || true
