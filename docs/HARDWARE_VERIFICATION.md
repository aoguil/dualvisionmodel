# RV1126B Dual-Camera Hardware Verification Report

This report documents the live hardware topology, raw VICAP buffer packing verification, `rkvpss` alias/PM hazard root-cause analysis, safe capture/restore protocol, and measured simultaneous dual-camera results on the connected **RV1126B** board (`adb -s 3e3544311e0fa78f`).

---

## 1. Live System & Dual-Sensor Topology

Verified via `uv run python scripts/check_rv1126b_dualcam.py` (`artifacts/hw_check/hw_check_report.json`):
- **Board / SoC**: `Rockchip RV1126B XIAOYU 50IPC V10 Board` (`dual-camera-v2.dtb`)
- **OS / Kernel**: `Linux Rockchip 6.1.157 #1 SMP Sun Jun 28 20:30:25 CST 2026 armv7l GNU/Linux` (32-bit ARMv7, 4x Cortex-A53, ~1 GB RAM, no `python3` installed on board)
- **Active Transport**: USB ADB `3e3544311e0fa78f` (`eth0`/`wlan0` currently unassigned IP)
- **I2C Sensor Probing**:
  - `i2cdetect -y 3`: `0x32 = UU` -> **`m00_f_sc530ai 3-0032`** (CSI0 / `rockchip-csi2-dphy0` / `mipi0-csi2`)
  - `i2cdetect -y 4`: `0x37 = UU` -> **`m01_f_gc2093 4-0037`** (CSI1 / `rockchip-csi2-dphy3` / `mipi2-csi2`)

### 1.1 Heterogeneous Sensor & V4L2 Pipeline Parameters

| Property | Camera 0 (`cam0_sc530ai`) | Camera 1 (`cam1_gc2093`) |
|---|---|---|
| Sensor Subdev | `m00_f_sc530ai 3-0032` (`/dev/v4l-subdev10`) | `m01_f_gc2093 4-0037` (`/dev/v4l-subdev5`) |
| MIPI Lanes & Format | 4 lanes, `SBGGR10_1X10` (`2880x1620@30`) | 2 lanes, `SRGGB10_1X10` (`1920x1080@30`) |
| Raw VICAP Node | `/dev/video1` (`rkcif-mipi-lvds`, crop `(0,2)/2880x1616`) | `/dev/video12` (`rkcif-mipi-lvds2`, `(0,0)/1920x1080`) |
| V4L2 Pixel Format | `'BG10'` (10-bit Bayer BGBG/GRGR), `compact:enable` | `'RG10'` (10-bit Bayer RGRG/GBGB), `compact:enable` |
| Resolution & Stride | `2880 x 1616`, `bytesperline = 3840`, `sizeimage = 6205440` | `1920 x 1080`, `bytesperline = 2560`, `sizeimage = 2764800` |
| Sensor Flip State | `horizontal_flip=1, vertical_flip=1` | `horizontal_flip=0, vertical_flip=0` |
| Software Flip Norm | `cam0_flip = "hv"` (`cv2.ROTATE_180`, empirically verified upright in `fov_verify` vs `hw_check_ssh`) | `cam1_flip = "hv"` (`cv2.ROTATE_180` post-demosaic) |
| IQ Profile | `sc530ai_default_default.json -> sc450-0625-night-first.json` | `gc2093_default_default.json -> RV1126B_GC2093_Ver1-0_260629.json` |
| ISP / VPSS Nodes | `rkisp-vir0` (`/dev/video24..31`) -> `rkvpss-vir0` (`model rkvpss1`, `/dev/video47..52`) | `rkisp-vir1` (`/dev/video32..39`) -> `rkvpss-vir1` (`model rkvpss0`, `/dev/video41..46`) |

---

## 2. Raw Buffer Packing (`LE40_10bit`) & OpenCV Bayer Convention

1. **Row Alignment & Padding**:
   - `cam0_sc530ai`: `active_bytes = 2880 * 5 // 4 = 3600`, padded with `0x00` to 256-byte DMA stride `3840` (`1616 * 3840 = 6205440 B`).
   - `cam1_gc2093`: `active_bytes = 1920 * 5 // 4 = 2400`, padded with `0x00` to 256-byte DMA stride `2560` (`1080 * 2560 = 2764800 B`).
2. **`LE40_10bit` Bit Packing (`rkcif compact:enable`)**:
   - Four consecutive 10-bit pixels `(p0, p1, p2, p3)` are packed contiguously into 5 bytes `(b0..b4)` in little-endian 40-bit order (verified empirically against 3-in-4 and MIPI CSI-2 RAW10 layouts by same-color neighbor difference `|dx2| ≈ |dy2| ≈ 3.25 / 6.49` vs `>230`):
     - `p0 = b0 | ((b1 & 0x03) << 8)`
     - `p1 = (b1 >> 2) | ((b2 & 0x0F) << 6)`
     - `p2 = (b2 >> 4) | ((b3 & 0x3F) << 4)`
     - `p3 = (b3 >> 6) | (b4 << 2)`
3. **OpenCV Bayer Demosaic Mapping**:
   - Verified in Python (`cv2 5.1.0`): OpenCV names `COLOR_BAYER_XY2BGR` using its 2nd-row-2nd-col convention, so V4L2 `'BG10'` maps to `cv2.COLOR_BAYER_BGGR2BGR` (`== cv2.COLOR_BAYER_RG2BGR == 48`) and V4L2 `'RG10'` maps to `cv2.COLOR_BAYER_RGGB2BGR` (`== cv2.COLOR_BAYER_BG2BGR == 46`). Verified on synthetic pure-B and pure-R Bayer frames.
4. **Post-Demosaic Flip Normalization**:
   - Both IQ JSON files specify `"CISFlip": 3` (`hflip | vflip`), but because `rkipc` only runs `rk_aiq` on `cam_id=0` (`sc530ai`), `sc530ai` has `hflip=1, vflip=1` while `gc2093` remains at `hflip=0, vflip=0`. Applying `cv2.rotate(img, cv2.ROTATE_180)` (`flip="hv"`) **after** demosaicing preserves the exact `'BG10'`/`'RG10'` Bayer readout phase.

---

## 3. Root Causes of `rkvpss` Alias Inversion & `PM -22` Lockup, and Safe Protocol

### 3.1 Root Causes Observed
1. **`rkvpss0` / `rkvpss1` Alias Inversion**: In `ipc50-dual-camera/dual-camera-v2.dts:10-22` vs `836-848`, `rkvpss-vir1` is declared before `rkvpss-vir0`, causing `rkvpss-vir1` (`gc2093`) to register as `model rkvpss0` (`/dev/video41..46`) while `rkvpss-vir0` (`sc530ai`) registers as `model rkvpss1` (`/dev/video47..52`). Stock single-camera `rkipc` binds `rk_aiq` to `cam_id=0` (`sc530ai`) yet reads `rkvpss0` (`gc2093`).
2. **`21d20000.vpss` Runtime PM `-22` & `rk_iommu` Timeout**:
   - `RkLunch-stop.sh` polls `ps` until `rkipc` disappears, returning ~1–1.5 s *before* kernel `rkvpss_stream_stop` + `vsys_release` + `pm_runtime` suspend complete. Starting `v4l2-ctl` immediately (or killing `v4l2-ctl` mid-stream on `rkvpss`) triggers `rk_iommu 21d23f00.iommu: Enable stall request timed out` and leaves `/sys/devices/platform/21d20000.vpss/power/runtime_status` stuck in `error` (`rkvpss_sd_s_power runtime get fail:-22`) until `adb reboot`.
3. **ADB Disconnect `SIGHUP` Hazard**: Launching `rkipc ... &` directly inside `adb shell` dies when the ADB shell session closes.
4. **ADB `exec-out` Binary Stream Drop (`rc=255`)**: Streaming multi-MB raw captures via `adb exec-out cat /tmp/cam0.raw` can fail mid-transfer with `stderr=error: closed`. Using `wc -c` size checks + `adb pull` into a temporary directory avoids this reliably.

### 3.2 Verified Safe Capture & Restore Protocol (`src/dualvision/capture.py`)
1. Pre-check `/sys/devices/platform/21d20000.vpss/power/runtime_status != "error"`.
2. Stop `rkipc` via `sh /oem/usr/bin/RkLunch-stop.sh` + `sleep 2` and poll until `runtime_status == "suspended"`.
3. Run simultaneous finite `v4l2-ctl` raw VICAP capture on `/dev/video1` and `/dev/video12` with `--stream-mmap=3 --stream-skip=<K> --stream-count=<N+margin> --verbose` (`margin=8` absorbs the ~100 ms CSI0/CSI1 stream-on skew).
4. Verify `/tmp/cam0.raw` and `/tmp/cam1.raw` sizes via `wc -c`, pull via `adb pull`, clean `/tmp/cam*.raw /tmp/cam*.log` in `finally`, and restore `rkipc` persistently via:
   ```sh
   [ -f /etc/profile.d/RkEnv.sh ] && . /etc/profile.d/RkEnv.sh
   export rt_vo_disable_vop=0
   /sbin/start-stop-daemon -S -b -x /oem/usr/bin/rkipc -- -a /oem/usr/share/iqfiles
   ```
5. Verify `ps | grep '[r]kipc'` is non-empty and `21d20000.vpss/power/runtime_status == "active"`.

---

## 4. Measured Live Verification Results (`2026-11-28T14:26:10Z`)

Command executed:
```bash
uv run python scripts/check_rv1126b_dualcam.py
```

### 4.1 Synchronization & Timing (`Sync Mode:no sync`)
- Both sensors stream at `30.00 fps` (`33.333 ms` period) with fixed per-run phase offset (`stream_skip=2`, `stream_count=11` for `count=3` matched pairs).
- Note on startup skew: `cam1_gc2093` delivered its first kept frame (`seq=2`) at `1473011.066 ms`, ~109.5 ms after `cam0_sc530ai` (`seq=2` at `1472901.548 ms`); `pair_frames_by_timestamp` (Hungarian one-to-one assignment) cleanly paired `cam0 seq={5,6,7}` with `cam1 seq={2,3,4}`:
  - Pair 0 (`cam0 seq=5`, `cam1 seq=2`): `sync_delta_ms = 9.519 ms`
  - Pair 1 (`cam0 seq=6`, `cam1 seq=3`): `sync_delta_ms = 9.544 ms`
  - Pair 2 (`cam0 seq=7`, `cam1 seq=4`): `sync_delta_ms = 9.547 ms`
  - Summary: `min = 9.519 ms`, `max = 9.547 ms`, `mean = 9.537 ms` (limit `<= 16.7 ms` passed).

### 4.2 Raw & Normalized Image Statistics
- **`cam0_sc530ai`** (`artifacts/hw_check/cam0_sc530ai_latest.png`, `2880x1616x3 uint8`):
  - Raw 10-bit: `min = 49..53`, `max = 83..93`, `mean = 67.61`
  - Normalized BGR: `min = 144..151`, `max = 183..193`, `mean = 167.27`, `std = 2.00`, `bgr_mean = [167.24, 167.28, 167.29]`
- **`cam1_gc2093`** (`artifacts/hw_check/cam1_gc2093_latest.png`, `1920x1080x3 uint8`):
  - Raw 10-bit: `min = 93..94`, `max = 475..482`, `mean = 250.52`
  - Normalized BGR: `min = 159..160`, `max = 242..243`, `mean = 203.14..203.24`, `std = 12.66`, `bgr_mean = [203.33, 203.00, 203.09]`

### 4.3 Post-Check Board Health
- `rkipc` restored persistently (`PID 1800 /oem/usr/bin/rkipc -a /oem/usr/share/iqfiles`)
- `21d20000.vpss/power/runtime_status = active`
- Remote `/tmp/cam*.raw` and `/tmp/cam*.log` removed; `all_passed = true` in `artifacts/hw_check/hw_check_report.json`.
