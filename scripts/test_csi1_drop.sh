#!/usr/bin/env bash
# Wrapper kept for backwards compatibility; launches dual-cam (CSI0=GC2093 + CSI1=GC8613, auto-detected)
# live stream + drop monitor. Pass --cam1-only to stream only CSI1.
exec "$(dirname "$0")/test_dualcam_drop.sh" "$@"
