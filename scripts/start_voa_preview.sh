#!/usr/bin/env bash
# DualVision Read-Only VOA Preview & Virtual-Spot Launcher
#
# Modes:
#   Default (Board #3): Build & push latest RV1126B dualvisiond to /tmp/dualvisiond_preview,
#                       safely pause rkipc (waiting for 21d20000.vpss == suspended), start
#                       read-only board VOA preview on :8765, and start Mac Web Studio on
#                       http://127.0.0.1:8765. On Ctrl+C/exit, cleanly stops dualvisiond
#                       via SIGTERM and restores rkipc (verifying VPSS == active).
#   --mock            : Local Mac zero-board synthetic demo (host dualvisiond + Web Studio).
#   --studio-only     : Only start Mac Web Studio pointing at an already-running dualvisiond.
#
# Strict read-only invariant:
#   Never passes UART, AA55, motor, or light flags to dualvisiond. Never touches boot services.
#
# Usage:
#   ./scripts/start_voa_preview.sh [options]
#
# Options:
#   --mock                 Run local synthetic demo on Mac (no SSH, no board contact)
#   --studio-only          Only launch Mac Web Studio against --daemon-url (no SSH)
#   --host IP              Board IP (default: 192.168.10.103)
#   --board-port PORT      Board dualvisiond HTTP port (default: 8765)
#   --port PORT            Local Mac Web Studio port (default: 8765)
#   --daemon-url URL       Explicit daemon URL (used with --studio-only)
#   --ssh-key PATH         SSH private key (default: ~/.ssh/rv1126b_ed25519 if present)
#   --calib-board PATH     Calibration DVSC path on board (default: /userdata/dualvision/stereo.dvsc)
#   --calib-local PATH     Calibration JSON/DVSC on Mac (default: captures/stereo.json / .dvsc)
#   --cam0-exp N           CAM0 GC8613 exposure (default: 1200)
#   --cam0-gain N          CAM0 GC8613 analogue_gain (default: 384)
#   --cam1-exp N           CAM1 exposure (default: 1500 for IMX415, 480 otherwise)
#   --cam1-gain N          CAM1 analogue_gain (default: 0 for IMX415, 64 otherwise)
#   --no-build             Skip `make -C edge` rebuild
#   --open                 Auto-open http://127.0.0.1:<port>/voa-preview in browser
#   -h, --help             Show this help

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

MODE="board"
BOARD_HOST="${BOARD_HOST:-192.168.10.103}"
BOARD_PORT="${BOARD_PORT:-8765}"
STUDIO_PORT="${STUDIO_PORT:-8765}"
MOCK_DAEMON_PORT="${MOCK_DAEMON_PORT:-8766}"
DAEMON_URL=""
SSH_KEY="${SSH_KEY:-$HOME/.ssh/rv1126b_ed25519}"
CALIB_BOARD="/userdata/dualvision/stereo.dvsc"
CALIB_LOCAL_JSON="$REPO_ROOT/captures/stereo.json"
CALIB_LOCAL_DVSC="$REPO_ROOT/captures/stereo.dvsc"
CAM0_EXP="1200"
CAM0_GAIN="384"
CAM1_EXP=""
CAM1_GAIN=""
NO_BUILD=0
OPEN_BROWSER=0

usage() {
  sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --mock)        MODE="mock"; shift ;;
    --studio-only) MODE="studio-only"; shift ;;
    --host)        BOARD_HOST="$2"; shift 2 ;;
    --board-port)  BOARD_PORT="$2"; shift 2 ;;
    --port)        STUDIO_PORT="$2"; shift 2 ;;
    --daemon-url)  DAEMON_URL="$2"; shift 2 ;;
    --ssh-key)     SSH_KEY="$2"; shift 2 ;;
    --calib-board) CALIB_BOARD="$2"; shift 2 ;;
    --calib-local) CALIB_LOCAL_JSON="$2"; shift 2 ;;
    --cam0-exp)    CAM0_EXP="$2"; shift 2 ;;
    --cam0-gain)   CAM0_GAIN="$2"; shift 2 ;;
    --cam1-exp)    CAM1_EXP="$2"; shift 2 ;;
    --cam1-gain)   CAM1_GAIN="$2"; shift 2 ;;
    --no-build)    NO_BUILD=1; shift ;;
    --open)        OPEN_BROWSER=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "ERROR: Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "ERROR: Missing venv python at $PYTHON_BIN" >&2
  exit 1
fi

SSH_OPTS=(-o ConnectTimeout=5 -o BatchMode=yes -o StrictHostKeyChecking=accept-new)
if [ -n "$SSH_KEY" ] && [ -f "$SSH_KEY" ]; then
  SSH_OPTS+=(-i "$SSH_KEY")
fi

STUDIO_PID=""
MOCK_PID=""
TAIL_PID=""
BOARD_TOUCHED=0
RKIPC_WAS_RUNNING=0
CLEANED_UP=0

check_local_port_free() {
  local p="$1"
  if command -v lsof >/dev/null 2>&1; then
    if lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "ERROR: Local port 127.0.0.1:${p} is already in use:" >&2
      lsof -nP -iTCP:"$p" -sTCP:LISTEN >&2 || true
      echo "Hint: stop the existing process or pass --port <other_port>." >&2
      exit 1
    fi
  fi
}

wait_http_ok() {
  local url="$1"
  local tries="${2:-60}"
  local watch_pid="${3:-}"
  local i=0
  while [ "$i" -lt "$tries" ]; do
    if [ -n "$watch_pid" ] && ! kill -0 "$watch_pid" 2>/dev/null; then
      return 1
    fi
    if curl -fsS --max-time 1 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.25
    i=$((i + 1))
  done
  return 1
}

cleanup() {
  if [ "$CLEANED_UP" -eq 1 ]; then
    return 0
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM

  echo ""
  echo "[cleanup] Shutting down..."

  if [ -n "$TAIL_PID" ] && kill -0 "$TAIL_PID" 2>/dev/null; then
    kill -TERM "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi

  if [ -n "$STUDIO_PID" ] && kill -0 "$STUDIO_PID" 2>/dev/null; then
    kill -TERM "$STUDIO_PID" 2>/dev/null || true
    wait "$STUDIO_PID" 2>/dev/null || true
  fi

  if [ -n "$MOCK_PID" ] && kill -0 "$MOCK_PID" 2>/dev/null; then
    kill -TERM "$MOCK_PID" 2>/dev/null || true
    wait "$MOCK_PID" 2>/dev/null || true
  fi

  if [ "$BOARD_TOUCHED" -eq 1 ]; then
    echo "[cleanup] Gracefully stopping board dualvisiond and restoring rkipc on root@${BOARD_HOST}..."
    ssh "${SSH_OPTS[@]}" "root@${BOARD_HOST}" \
      "RKIPC_WAS_RUNNING='${RKIPC_WAS_RUNNING}' sh -s" <<'REMOTE_CLEANUP' || true
set -u
VPSS="/sys/devices/platform/21d20000.vpss/power/runtime_status"
PIDFILE="/tmp/dualvisiond_preview.pid"

if [ -f "$PIDFILE" ]; then
  pid=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    i=0
    while [ "$i" -lt 25 ]; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
      i=$((i + 1))
    done
    if kill -0 "$pid" 2>/dev/null; then
      echo "[board-cleanup] WARN: dualvisiond pid=$pid did not exit after 5s SIGTERM" >&2
    fi
  fi
  rm -f "$PIDFILE"
fi

if [ "${RKIPC_WAS_RUNNING}" = "1" ] && ! ps | grep -q "[r]kipc"; then
  sleep 1
  [ -f /etc/profile.d/RkEnv.sh ] && . /etc/profile.d/RkEnv.sh
  export rt_vo_disable_vop=0
  /sbin/start-stop-daemon -S -b -x /oem/usr/bin/rkipc -- -a /oem/usr/share/iqfiles
  i=0
  while [ "$i" -lt 20 ]; do
    st=$(cat "$VPSS" 2>/dev/null || echo unknown)
    if ps | grep -q "[r]kipc" && [ "$st" = "active" ]; then
      echo "[board-cleanup] Restored: rkipc running, VPSS=$st"
      exit 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  echo "[board-cleanup] WARN: rkipc restore check timed out (VPSS=$(cat "$VPSS" 2>/dev/null || echo unknown))" >&2
else
  echo "[board-cleanup] Done. VPSS=$(cat "$VPSS" 2>/dev/null || echo unknown)"
fi
REMOTE_CLEANUP
  fi
  echo "[cleanup] Complete."
}
trap cleanup EXIT INT TERM

print_urls() {
  local durl="$1"
  local tag="$2"
  echo ""
  echo "=================================================================="
  echo " DualVision 只读预览已就绪 (${tag})"
  echo "------------------------------------------------------------------"
  echo "  纯板端运算预览 (推荐) : http://127.0.0.1:${STUDIO_PORT}/voa-preview"
  echo "  人脸网格 + 虚拟光点   : http://127.0.0.1:${STUDIO_PORT}/virtual-spot"
  echo "  Daemon 原生 25 点界面 : ${durl}/"
  echo "------------------------------------------------------------------"
  echo "  只读保障：未挂接串口/电机/光源。按 Ctrl+C 安全退出。"
  echo "=================================================================="
  echo ""
}

start_studio_bg() {
  local durl="$1"
  check_local_port_free "$STUDIO_PORT"
  "$PYTHON_BIN" "$REPO_ROOT/scripts/run_dualvision.py" studio \
    --host 127.0.0.1 \
    --port "$STUDIO_PORT" \
    --daemon-url "$durl" \
    --calib "$CALIB_LOCAL_JSON" \
    --no-open >/tmp/dualvision_web_studio.log 2>&1 &
  STUDIO_PID=$!

  if ! wait_http_ok "http://127.0.0.1:${STUDIO_PORT}/voa-preview" 60 "$STUDIO_PID"; then
    echo "ERROR: Mac Web Studio failed to start on 127.0.0.1:${STUDIO_PORT}. Log:" >&2
    tail -n 30 /tmp/dualvision_web_studio.log >&2 || true
    exit 1
  fi
}

maybe_open_browser() {
  if [ "$OPEN_BROWSER" -eq 1 ] && command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:${STUDIO_PORT}/voa-preview" >/dev/null 2>&1 || true
  fi
}

# ==============================================================================
# Mode 1: Local Mac synthetic demo (--mock)
# ==============================================================================
if [ "$MODE" = "mock" ]; then
  if [ "$MOCK_DAEMON_PORT" = "$STUDIO_PORT" ]; then
    MOCK_DAEMON_PORT=$((STUDIO_PORT + 1))
  fi
  HOST_BIN="$REPO_ROOT/artifacts/edge_build/host/dualvisiond"
  if [ "$NO_BUILD" -eq 0 ] || [ ! -x "$HOST_BIN" ]; then
    echo "[1/3] Building host dualvisiond..."
    make -C "$REPO_ROOT/edge" host
  fi
  check_local_port_free "$MOCK_DAEMON_PORT"

  echo "[2/3] Starting local synthetic dualvisiond on 127.0.0.1:${MOCK_DAEMON_PORT}..."
  "$HOST_BIN" \
    --mock-mode \
    --calib "$CALIB_LOCAL_DVSC" \
    --voa-preview \
    --voa-preview-cad-v56 \
    --bind 127.0.0.1 \
    --port "$MOCK_DAEMON_PORT" >/tmp/dualvision_mock_daemon.log 2>&1 &
  MOCK_PID=$!

  MOCK_URL="http://127.0.0.1:${MOCK_DAEMON_PORT}"
  if ! wait_http_ok "${MOCK_URL}/api/health" 40 "$MOCK_PID"; then
    echo "ERROR: Mock dualvisiond failed to start. Log:" >&2
    tail -n 30 /tmp/dualvision_mock_daemon.log >&2 || true
    exit 1
  fi

  echo "[3/3] Starting Mac Web Studio on 127.0.0.1:${STUDIO_PORT}..."
  start_studio_bg "$MOCK_URL"
  print_urls "$MOCK_URL" "本机合成演示 · 零连板"
  maybe_open_browser

  tail -f /tmp/dualvision_mock_daemon.log &
  TAIL_PID=$!
  wait "$MOCK_PID" || true
  kill "$TAIL_PID" 2>/dev/null || true
  exit 0
fi

# ==============================================================================
# Mode 2: Mac Web Studio only (--studio-only)
# ==============================================================================
if [ "$MODE" = "studio-only" ]; then
  TARGET_URL="${DAEMON_URL:-http://${BOARD_HOST}:${BOARD_PORT}}"
  echo "[1/1] Starting Mac Web Studio -> ${TARGET_URL}..."
  start_studio_bg "$TARGET_URL"
  print_urls "$TARGET_URL" "仅启动 Mac Web Studio"
  maybe_open_browser
  wait "$STUDIO_PID"
  exit 0
fi

# ==============================================================================
# Mode 3 (Default): Board #3 real-camera read-only preview
# ==============================================================================
RV_BIN="$REPO_ROOT/artifacts/edge_build/rv1126b/dualvisiond"
if [ "$NO_BUILD" -eq 0 ] || [ ! -x "$RV_BIN" ]; then
  echo "[1/4] Cross-compiling RV1126B dualvisiond..."
  make -C "$REPO_ROOT/edge" rv1126b
fi

echo "[2/4] Checking board pre-conditions on root@${BOARD_HOST}..."
PRECHECK_OUT="$(ssh "${SSH_OPTS[@]}" "root@${BOARD_HOST}" "CALIB_BOARD='${CALIB_BOARD}' sh -s" <<'REMOTE_PRECHECK'
set -eu
VPSS="/sys/devices/platform/21d20000.vpss/power/runtime_status"
st=$(cat "$VPSS" 2>/dev/null || echo unknown)
if [ "$st" = "error" ]; then
  echo "ERROR: VPSS runtime_status=error; reboot board first." >&2
  exit 10
fi
if [ ! -f "$CALIB_BOARD" ]; then
  echo "ERROR: Missing calibration file on board: $CALIB_BOARD" >&2
  exit 11
fi
if ps | grep -E "([ /]dualvisiond|[ /]v4l2-ctl)([[:space:]]|$)" | grep -v grep >/dev/null 2>&1; then
  echo "ERROR: Another dualvisiond or v4l2-ctl capture process is already running on board." >&2
  ps | grep -E "([ /]dualvisiond|[ /]v4l2-ctl)" | grep -v grep >&2 || true
  exit 12
fi
rkipc_running=0
if ps | grep -q "[r]kipc"; then
  rkipc_running=1
fi
echo "RKIPC_WAS_RUNNING=${rkipc_running} VPSS=${st}"
REMOTE_PRECHECK
)"
echo "  ${PRECHECK_OUT}"
case "$PRECHECK_OUT" in
  *RKIPC_WAS_RUNNING=1*) RKIPC_WAS_RUNNING=1 ;;
  *)                     RKIPC_WAS_RUNNING=0 ;;
esac

echo "[3/4] Uploading dualvisiond to root@${BOARD_HOST}:/tmp/dualvisiond_preview..."
scp "${SSH_OPTS[@]}" "$RV_BIN" "root@${BOARD_HOST}:/tmp/dualvisiond_preview"

BOARD_URL="http://${BOARD_HOST}:${BOARD_PORT}"
echo "[4/4] Starting Mac Web Studio + Board read-only dualvisiond..."
start_studio_bg "$BOARD_URL"

BOARD_TOUCHED=1
ssh "${SSH_OPTS[@]}" "root@${BOARD_HOST}" \
  "BOARD_PORT='${BOARD_PORT}' CALIB_BOARD='${CALIB_BOARD}' CAM0_EXP='${CAM0_EXP}' CAM0_GAIN='${CAM0_GAIN}' CAM1_EXP='${CAM1_EXP}' CAM1_GAIN='${CAM1_GAIN}' sh -s" <<'REMOTE_START'
set -eu
VPSS="/sys/devices/platform/21d20000.vpss/power/runtime_status"

if ps | grep -q "[r]kipc"; then
  while true; do
    up=$(awk '{print int($1)}' /proc/uptime)
    [ "$up" -ge 30 ] && break
    echo "[board] Waiting for uptime >= 30s before stopping rkipc (now ${up}s)..."
    sleep 3
  done
  echo "[board] Stopping rkipc safely via RkLunch-stop.sh..."
  sh /oem/usr/bin/RkLunch-stop.sh >/dev/null 2>&1 || true
  i=0
  while [ "$i" -lt 30 ]; do
    st=$(cat "$VPSS" 2>/dev/null || echo unknown)
    [ "$st" = "suspended" ] && break
    [ "$st" = "error" ] && { echo "[board] ERROR: VPSS entered error!" >&2; exit 12; }
    sleep 0.5
    i=$((i + 1))
  done
  st=$(cat "$VPSS" 2>/dev/null || echo unknown)
  if [ "$st" != "suspended" ]; then
    echo "[board] ERROR: VPSS did not reach suspended (got ${st})" >&2
    exit 13
  fi
  echo "[board] VPSS=${st} (safe to acquire V4L2)"
fi

sub0_dev=""; sub1_dev=""; sub1_name=""
for s in /sys/class/video4linux/v4l-subdev*; do
  [ -r "$s/name" ] || continue
  n=$(cat "$s/name")
  case "$n" in
    *3-00*) sub0_dev="/dev/$(basename "$s")" ;;
    *4-00*) sub1_dev="/dev/$(basename "$s")"; sub1_name="$n" ;;
  esac
done

IMX415_FLAG=""
EFF_CAM1_EXP="${CAM1_EXP:-480}"
EFF_CAM1_GAIN="${CAM1_GAIN:-64}"
case "$sub1_name" in
  *imx415*)
    echo "[board] Configuring IMX415 2x2 binning (1920x1080 GB12) on /dev/media1..."
    echo "0 0 0 0" > /sys/devices/platform/rkcif-mipi-lvds2/compact_test
    media-ctl -d /dev/media1 --set-v4l2 "\"${sub1_name}\":0[fmt:SGBRG12_1X12/1944x1097]"
    media-ctl -d /dev/media1 --set-v4l2 "\"rockchip-csi2-dphy3\":0[fmt:SGBRG12_1X12/1944x1097]"
    media-ctl -d /dev/media1 --set-v4l2 "\"rockchip-mipi-csi2\":0[fmt:SGBRG12_1X12/1944x1097]"
    IMX415_FLAG="--cam1-imx415-bin30"
    # IMX415 analogue_gain is in 0.3 dB steps (0 = 1x); old GC2093 default 64 is +19.2 dB (9x) and blows out the image!
    EFF_CAM1_EXP="${CAM1_EXP:-1500}"
    EFF_CAM1_GAIN="${CAM1_GAIN:-0}"
    ;;
esac

chmod +x /tmp/dualvisiond_preview
nohup /tmp/dualvisiond_preview \
  ${sub0_dev:+--cam0-subdev "$sub0_dev"} \
  ${sub1_dev:+--cam1-subdev "$sub1_dev"} \
  ${IMX415_FLAG} \
  --cam0-exp "$CAM0_EXP" \
  --cam0-gain "$CAM0_GAIN" \
  --cam1-exp "$EFF_CAM1_EXP" \
  --cam1-gain "$EFF_CAM1_GAIN" \
  --calib "$CALIB_BOARD" \
  --voa-preview \
  --voa-preview-cad-v56 \
  --port "$BOARD_PORT" \
  >/tmp/dualvisiond_preview.log 2>&1 </dev/null &
echo $! > /tmp/dualvisiond_preview.pid
echo "[board] dualvisiond started (pid=$(cat /tmp/dualvisiond_preview.pid))"
REMOTE_START

if ! wait_http_ok "${BOARD_URL}/api/health" 40; then
  echo "ERROR: Board dualvisiond did not become healthy on ${BOARD_URL}/api/health. Remote log:" >&2
  ssh "${SSH_OPTS[@]}" "root@${BOARD_HOST}" 'tail -n 40 /tmp/dualvisiond_preview.log 2>/dev/null || true' >&2 || true
  exit 1
fi

print_urls "$BOARD_URL" "三号板真机只读 · ${BOARD_HOST}"
maybe_open_browser

# Stream live 1Hz dualvisiond stats until Ctrl+C
ssh "${SSH_OPTS[@]}" "root@${BOARD_HOST}" 'tail -n 20 -f /tmp/dualvisiond_preview.log' || true
