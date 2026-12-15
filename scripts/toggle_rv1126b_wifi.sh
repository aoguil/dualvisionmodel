#!/usr/bin/env bash
# Toggle Wi-Fi & Bluetooth (AIC8800 / U14 A880S-D40L) on RV1126B over wired Ethernet SSH.
# Follows official FAQ §7 (/oem/usr/ko/insmod_ko.sh + /etc/init.d/S98_insmod_bt) with safety checks
# so wired eth0 (192.168.10.103) is never disrupted.
#
# Usage:
#   ./scripts/toggle_rv1126b_wifi.sh status [--host 192.168.10.103]
#   ./scripts/toggle_rv1126b_wifi.sh off [--persist] [--keep-bt] [--force] [--host 192.168.10.103]
#   ./scripts/toggle_rv1126b_wifi.sh on  [--persist] [--host 192.168.10.103]
set -euo pipefail

ACTION="${1:-status}"
shift || true

HOST="192.168.10.103"
SSH_KEY="$HOME/.ssh/rv1126b_ed25519"
PERSIST=0
KEEP_BT=0
FORCE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --persist) PERSIST=1 ;;
    --keep-bt) KEEP_BT=1 ;;
    --force)   FORCE=1 ;;
    --host)    HOST="${2:?missing --host value}"; shift ;;
    --key)     SSH_KEY="${2:?missing --key value}"; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

case "$ACTION" in
  status|off|on) ;;
  *)
    echo "Invalid action: $ACTION (expected: status | off | on)" >&2
    exit 2
    ;;
esac

ssh -T -i "$SSH_KEY" -o ConnectTimeout=5 -o BatchMode=yes "root@$HOST" \
  "ACTION='$ACTION' PERSIST='$PERSIST' KEEP_BT='$KEEP_BT' FORCE='$FORCE' TARGET_HOST='$HOST' sh -s" <<'REMOTE_EOF'
set -eu

INSMOD_KO="/oem/usr/ko/insmod_ko.sh"
BT_INIT="/etc/init.d/S98_insmod_bt"
BT_INIT_OFF="/etc/init.d/__S98_insmod_bt"

show_status() {
  echo "=== Network Interfaces ==="
  ifconfig -a 2>/dev/null | grep -E "^(eth0|wlan0)|inet addr" || true
  echo "=== Loaded Wi-Fi / BT Modules ==="
  lsmod 2>/dev/null | grep -iE "aic8800|cfg80211|hci_uart|bluetooth" || echo "(none loaded)"
  echo "=== Boot Autostart ==="
  if [ -r "$INSMOD_KO" ]; then
    grep -n "insmod_wifi.sh" "$INSMOD_KO" || echo "(insmod_wifi.sh line not found)"
  fi
  if [ -e "$BT_INIT" ]; then
    echo "BT init: ENABLED ($BT_INIT)"
  elif [ -e "$BT_INIT_OFF" ]; then
    echo "BT init: DISABLED ($BT_INIT_OFF)"
  else
    echo "BT init: (not present)"
  fi
}

if [ "$ACTION" = "status" ]; then
  show_status
  exit 0
fi

if [ "$ACTION" = "off" ]; then
  # Safety check: refuse to kill wlan0 if the SSH session is actually arriving on wlan0's IP.
  wlan_ip=$(ifconfig wlan0 2>/dev/null | awk '/inet addr:/ { sub(/^.*inet addr:/, ""); print $1; exit }' || true)
  eth_ip=$(ifconfig eth0 2>/dev/null | awk '/inet addr:/ { sub(/^.*inet addr:/, ""); print $1; exit }' || true)
  if [ -n "$wlan_ip" ] && [ "$TARGET_HOST" = "$wlan_ip" ] && [ "$FORCE" -ne 1 ]; then
    echo "ERROR: You are connected over wlan0 ($wlan_ip). Connect via eth0 (${eth_ip:-192.168.10.103}) or pass --force." >&2
    exit 3
  fi
  if [ -z "$eth_ip" ] && [ "$FORCE" -ne 1 ]; then
    echo "ERROR: eth0 has no IP assigned; refusing to disable Wi-Fi to avoid lockout. Pass --force to override." >&2
    exit 3
  fi

  echo "[1/3] Stopping Wi-Fi user daemons and bringing wlan0 down..."
  for pid in $(ps | awk '/wpa_supplicant/ && !/awk/ {print $1}'); do
    kill "$pid" 2>/dev/null || true
  done
  for pid in $(ps | awk '/udhcpc/ && /wlan0/ && !/awk/ {print $1}'); do
    kill "$pid" 2>/dev/null || true
  done
  ifconfig wlan0 down 2>/dev/null || true
  sleep 0.3

  echo "[2/3] Unloading AIC8800 Wi-Fi (and BT) kernel modules..."
  rmmod aic8800_fdrv 2>/dev/null || true
  if [ "$KEEP_BT" -ne 1 ]; then
    for pid in $(ps | awk '/brcm_patchram|hciattach|bluetoothd|rtk_hciattach/ && !/awk/ {print $1}'); do
      kill "$pid" 2>/dev/null || true
    done
    rmmod aic8800_btlpm 2>/dev/null || true
    rmmod hci_uart 2>/dev/null || true
    rmmod bluetooth 2>/dev/null || true
  fi
  rmmod aic8800_bsp 2>/dev/null || true
  rmmod cfg80211 2>/dev/null || true

  if [ "$PERSIST" -eq 1 ]; then
    echo "[3/3] Persisting disable across reboots (FAQ §7)..."
    if [ -w "$INSMOD_KO" ]; then
      [ -f "${INSMOD_KO}.bak" ] || cp -p "$INSMOD_KO" "${INSMOD_KO}.bak"
      sed -i 's|^[[:space:]]*\(\$(pwd)/insmod_wifi\.sh.*\)$|#\1|' "$INSMOD_KO"
    fi
    if [ "$KEEP_BT" -ne 1 ] && [ -e "$BT_INIT" ]; then
      mv "$BT_INIT" "$BT_INIT_OFF"
    fi
    sync
  else
    echo "[3/3] Runtime-only disable complete (reboot restores Wi-Fi; add --persist to make permanent)."
  fi

  echo ""
  show_status
  exit 0
fi

if [ "$ACTION" = "on" ]; then
  if [ "$PERSIST" -eq 1 ]; then
    echo "[1/2] Re-enabling Wi-Fi / BT boot autostart..."
    if [ -w "$INSMOD_KO" ]; then
      sed -i 's|^[[:space:]]*#[[:space:]]*\(\$(pwd)/insmod_wifi\.sh.*\)$|\1|' "$INSMOD_KO"
    fi
    if [ -e "$BT_INIT_OFF" ] && [ ! -e "$BT_INIT" ]; then
      mv "$BT_INIT_OFF" "$BT_INIT"
    fi
    sync
  fi

  echo "[2/2] Loading Wi-Fi driver now..."
  if [ -x /oem/usr/ko/insmod_wifi.sh ]; then
    (cd /oem/usr/ko && sh ./insmod_wifi.sh >/tmp/insmod_wifi.log 2>&1 &)
    sleep 2
  fi
  show_status
  exit 0
fi
REMOTE_EOF
