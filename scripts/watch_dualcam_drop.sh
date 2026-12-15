#!/usr/bin/env bash
# Real-time Dual-Camera (auto-detected CSI0/cam0 + CSI1/cam1, default cam0=GC8613, cam1=IMX415)
# MIPI frame-drop & error monitor over a single SSH session.
# Reads Rockchip CIF/MIPI hardware counters from /proc/rkcif-mipi-lvds (cam0) and /proc/rkcif-mipi-lvds2 (cam1).
# Usage:
#   ./scripts/watch_dualcam_drop.sh [interval_sec=1] [host=192.168.10.103] [ssh_key=~/.ssh/rv1126b_ed25519]
set -euo pipefail

INTERVAL="${1:-1}"
HOST="${2:-192.168.10.103}"
SSH_KEY="${3:-$HOME/.ssh/rv1126b_ed25519}"

if ! awk -v x="$INTERVAL" 'BEGIN { exit !(x + 0 >= 0.2) }'; then
  echo "Invalid interval: $INTERVAL (must be >= 0.2 seconds)" >&2
  exit 1
fi

echo "Monitoring Dual-Cam MIPI drop rate on root@$HOST every ${INTERVAL}s (Ctrl+C to stop)..."
echo "  cam0 (CSI0): /proc/rkcif-mipi-lvds   (default GC8613, auto-detected)"
echo "  cam1 (CSI1): /proc/rkcif-mipi-lvds2  (default IMX415, auto-detected)"
printf "%-8s | %-12s | %-6s | %-8s | %-7s | %-6s | %-6s | %-6s | %-6s | %s\n" \
  "TIME" "CAMERA" "STATE" "DROP%" "OK_FPS" "dTOT" "dOK" "dLOSS" "dCRC" "dECC2 / CUM_LOSS"
echo "---------+--------------+--------+----------+---------+--------+--------+--------+--------+--------------------"

exec ssh -T -i "$SSH_KEY" -o ConnectTimeout=5 -o ServerAliveInterval=5 -o BatchMode=yes "root@$HOST" \
  "INTERVAL='$INTERVAL' sh -s" <<'REMOTE_EOF'
PROC0="/proc/rkcif-mipi-lvds"
PROC1="/proc/rkcif-mipi-lvds2"

detect_subdev_name() {
  bus="$1"
  fallback="$2"
  raw=$(grep -h "${bus}-00" /sys/class/video4linux/v4l-subdev*/name 2>/dev/null | head -n 1 || true)
  if [ -n "$raw" ]; then
    echo "$raw" | awk '{ s=$1; sub(/^m[0-9]+_[a-zA-Z0-9]+_/, "", s); print (s != "" ? s : fb) }' fb="$fallback"
  else
    echo "$fallback"
  fi
}

DEF0=$(detect_subdev_name 3 "gc8613")
DEF1=$(detect_subdev_name 4 "imx415")

parse_proc() {
  proc="$1"
  fallback="$2"
  if [ ! -r "$proc" ]; then
    printf "0 0 0 0 0 0 0x0 0.00 %s 0\n" "$fallback"
    return
  fi
  awk -F: -v fb="$fallback" '
    function first_tok(s, a) {
      sub(/^[[:space:]]+/, "", s)
      split(s, a, /[[:space:]]+/)
      return a[1]
    }
    /^[[:space:]]*src subdev:/ {
      s = $2
      sub(/^[[:space:]]+/, "", s)
      split(s, a, /[[:space:]]+/)
      sub(/^m[0-9]+_[a-zA-Z0-9]+_/, "", a[1])
      if (a[1] != "") name = a[1]
    }
    /^[[:space:]]*frame amount:/  { tot = first_tok($2) + 0; active = 1 }
    /^[[:space:]]*frame dma end:/ { ok  = first_tok($2) + 0 }
    /^[[:space:]]*frame loss:/    { loss = first_tok($2) + 0 }
    /^[[:space:]]*csi size err:/  { sz  = first_tok($2) + 0 }
    /^[[:space:]]*err crc:/       { crc = first_tok($2) + 0 }
    /^[[:space:]]*err ecc2:/      { ecc = first_tok($2) + 0 }
    /^[[:space:]]*dma enable:/    { dma = first_tok($2) }
    /^[[:space:]]*fps:/           { fps = first_tok($2) + 0 }
    END {
      if (name == "") name = fb
      if (dma == "") dma = "0x0"
      printf "%d %d %d %d %d %d %s %.2f %s %d\n", tot, ok, loss, sz, crc, ecc, dma, fps, name, active + 0
    }
  ' "$proc"
}

print_row() {
  awk -v t="$1" -v label="$2" -v dt="$3" \
      -v tot="$4" -v ptot="$5" \
      -v ok="$6" -v pok="$7" \
      -v loss="$8" -v ploss="$9" \
      -v sz="${10}" -v psz="${11}" \
      -v crc="${12}" -v pcrc="${13}" \
      -v ecc="${14}" -v pecc="${15}" \
      -v dma="${16}" -v dfps="${17}" -v active="${18}" -v pactive="${19}" '
    BEGIN {
      if (dt <= 0) dt = 1
      if (active == 0 || (dma == "0x0" && tot == ptot)) {
        printf "%-8s | %-12s | \033[90m%-6s\033[0m | %8s | %7s | %6s | %6s | %6s | %6s | %s\n",
               t, label, "IDLE", "-", "-", "-", "-", "-", "-", "(未开流 / standby)"
        exit
      }

      cum_miss = (tot > ok) ? (tot - ok) : 0
      if (loss == 0 && crc == 0 && ecc == 0 && sz == 0 && cum_miss <= 2) {
        cum_drop = 0
      } else {
        cum_drop = (cum_miss > loss) ? cum_miss : loss
      }

      if (pactive == 0) {
        printf "%-8s | %-12s | \033[36m%-6s\033[0m | %8s | %7.1f | %6s | %6s | %6s | %6s | stream started (cum=%d/%d)\n",
               t, label, "START", "-", dfps, "-", "-", "-", "-", cum_drop, tot
        exit
      }

      dtot  = tot - ptot
      dok   = ok - pok
      dloss = loss - ploss
      dsz   = sz - psz
      dcrc  = crc - pcrc
      decc  = ecc - pecc

      if (dtot < 0 || dok < 0 || dloss < 0 || dsz < 0 || dcrc < 0 || decc < 0) {
        printf "%-8s | %-12s | \033[36m%-6s\033[0m | %8s | %7.1f | %6s | %6s | %6s | %6s | counter reset (cum=%d/%d)\n",
               t, label, "RESET", "-", dfps, "-", "-", "-", "-", cum_drop, tot
        exit
      }

      # Count frames that never reached DMA-end (e.g. destroyed by MIPI CRC/ECC2/size errors),
      # ignoring 1-frame FS/DMA sampling boundary jitter when all error counters are zero.
      missed = (dtot > dok) ? (dtot - dok) : 0
      if (dloss == 0 && dsz == 0 && dcrc == 0 && decc == 0 && missed <= 1) {
        eff_loss = 0
      } else {
        eff_loss = (missed > dloss) ? missed : dloss
      }

      denom = dtot
      if (dok + eff_loss > denom) denom = dok + eff_loss
      if (denom > 0) {
        drop_pct = (eff_loss * 100.0) / denom
      } else {
        drop_pct = (dma != "0x0") ? 100.0 : 0.0
      }
      ok_fps = dok / dt
      has_phy_err = (dsz > 0 || dcrc > 0 || decc > 0)

      if (drop_pct <= 0.01 && ok_fps >= 25.0 && !has_phy_err) {
        color = "\033[32m"; state = "OK"
      } else if (drop_pct < 10.0 && ok_fps >= 15.0) {
        color = "\033[33m"; state = "WARN"
      } else {
        color = "\033[31m"; state = "BAD"
      }

      sz_note = (dsz > 0) ? sprintf(" sz=%d", dsz) : ""
      printf "%-8s | %-12s | %s%-6s\033[0m | %s%7.1f%%\033[0m | %7.1f | %6d | %6d | %6d | %6d | ecc=%-5d cum=%d/%d%s\n",
             t, label, color, state, color, drop_pct, ok_fps, dtot, dok, eff_loss, dcrc, decc, cum_drop, tot, sz_note
    }'
}

prev_init=0
p0_tot=0; p0_ok=0; p0_loss=0; p0_sz=0; p0_crc=0; p0_ecc=0; p0_act=0
p1_tot=0; p1_ok=0; p1_loss=0; p1_sz=0; p1_crc=0; p1_ecc=0; p1_act=0
prev_ts=0

while true; do
  now_s=$(date +%H:%M:%S)
  up_s=$(awk '{print $1}' /proc/uptime)

  v0=$(parse_proc "$PROC0" "$DEF0")
  v1=$(parse_proc "$PROC1" "$DEF1")

  set -- $v0
  c0_tot=$1; c0_ok=$2; c0_loss=$3; c0_sz=$4; c0_crc=$5; c0_ecc=$6; c0_dma=$7; c0_fps=$8; c0_name=$9; c0_act=${10}

  set -- $v1
  c1_tot=$1; c1_ok=$2; c1_loss=$3; c1_sz=$4; c1_crc=$5; c1_ecc=$6; c1_dma=$7; c1_fps=$8; c1_name=$9; c1_act=${10}

  if [ "$prev_init" -eq 1 ]; then
    dt=$(awk -v a="$up_s" -v b="$prev_ts" 'BEGIN { d = a - b; printf "%.3f", (d > 0 ? d : 1) }')
    print_row "$now_s" "cam0:$c0_name" "$dt" \
      "$c0_tot" "$p0_tot" "$c0_ok" "$p0_ok" "$c0_loss" "$p0_loss" \
      "$c0_sz" "$p0_sz" "$c0_crc" "$p0_crc" "$c0_ecc" "$p0_ecc" \
      "$c0_dma" "$c0_fps" "$c0_act" "$p0_act" || exit 0
    print_row "" "cam1:$c1_name" "$dt" \
      "$c1_tot" "$p1_tot" "$c1_ok" "$p1_ok" "$c1_loss" "$p1_loss" \
      "$c1_sz" "$p1_sz" "$c1_crc" "$p1_crc" "$c1_ecc" "$p1_ecc" \
      "$c1_dma" "$c1_fps" "$c1_act" "$p1_act" || exit 0
    printf "---------+--------------+--------+----------+---------+--------+--------+--------+--------+--------------------\n" || exit 0
  fi

  prev_init=1
  p0_tot=$c0_tot; p0_ok=$c0_ok; p0_loss=$c0_loss; p0_sz=$c0_sz; p0_crc=$c0_crc; p0_ecc=$c0_ecc; p0_act=$c0_act
  p1_tot=$c1_tot; p1_ok=$c1_ok; p1_loss=$c1_loss; p1_sz=$c1_sz; p1_crc=$c1_crc; p1_ecc=$c1_ecc; p1_act=$c1_act
  prev_ts=$up_s

  sleep "$INTERVAL"
done
REMOTE_EOF
