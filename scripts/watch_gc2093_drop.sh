#!/usr/bin/env bash
# Wrapper kept for backwards compatibility; monitors both CSI0/cam0 (GC2093) and CSI1/cam1 (GC8613) with auto-detection.
exec "$(dirname "$0")/watch_dualcam_drop.sh" "$@"
