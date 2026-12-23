BUILD_DIR := ../artifacts/edge_build
HOST_DIR := $(BUILD_DIR)/host
RV_DIR := $(BUILD_DIR)/rv1126b

HOST_CC ?= clang
ZIG ?= zig
ARM_CC := $(ZIG) cc -target arm-linux-gnueabihf.2.31 -mcpu=cortex_a53+neon+vfp4

CFLAGS_COMMON := -std=c99 -O3 -Wall -Wextra -Werror -I.

.PHONY: all host rv1126b clean

all: host rv1126b

host: $(HOST_DIR)/rv1126b_flame_bench $(HOST_DIR)/rv1126b_head_cli $(HOST_DIR)/rv1126b_nir25_cli $(HOST_DIR)/rv1126b_gb01_cli $(HOST_DIR)/rv1126b_voa_shadow_cli $(HOST_DIR)/dualvisiond

rv1126b: $(RV_DIR)/rv1126b_flame_bench $(RV_DIR)/rv1126b_head_cli $(RV_DIR)/rv1126b_rknn_probe $(RV_DIR)/rv1126b_live_stream $(RV_DIR)/rv1126b_nir25_cli $(RV_DIR)/rv1126b_gb01_cli $(RV_DIR)/rv1126b_voa_shadow_cli $(RV_DIR)/dualvisiond

DV_LIB_SRCS := nir25/core.c nir25/stereo.c nir25/wire.c nir25/json.c gimbal/gb01.c
DV_DAEMON_SRCS := dv_jpeg.c dualvisiond/raw10_roi.c dualvisiond/rknn_detector.c dualvisiond/tracker_core.c dualvisiond/stm32_uart.c dualvisiond/aa55_follow.c dualvisiond/v4l2_stereo.c dualvisiond/voa_shadow.c dualvisiond/voa_preview.c dualvisiond/virtual_spot.c dualvisiond/http_server.c dualvisiond/main.c
DV_DAEMON_HDRS := nir25_contract.h $(wildcard nir25/*.h) gimbal/gb01.h $(wildcard dualvisiond/*.h)

MOTION_DIR := dualvisiond/motion
DV_DAEMON_HDRS += dualvisiond/motion_ui.h
dualvisiond/motion_ui.h: $(addprefix $(MOTION_DIR)/,embed.py index.html metrics.js recorder.js)
	python3 $<

$(HOST_DIR)/dualvisiond: $(DV_DAEMON_SRCS) $(DV_LIB_SRCS) $(DV_DAEMON_HDRS) | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) -pthread $(DV_DAEMON_SRCS) $(DV_LIB_SRCS) -ldl -lm -o $@

$(RV_DIR)/dualvisiond: $(DV_DAEMON_SRCS) $(DV_LIB_SRCS) $(DV_DAEMON_HDRS) | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) -pthread $(DV_DAEMON_SRCS) $(DV_LIB_SRCS) -ldl -lm -o $@

VOA_SHADOW_SRCS := dualvisiond/voa_shadow.c dualvisiond/voa_shadow_cli.c
VOA_SHADOW_HDRS := dualvisiond/voa_shadow.h nir25_contract.h

$(HOST_DIR)/rv1126b_voa_shadow_cli: $(VOA_SHADOW_SRCS) $(VOA_SHADOW_HDRS) | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) $(VOA_SHADOW_SRCS) -lm -o $@

$(RV_DIR)/rv1126b_voa_shadow_cli: $(VOA_SHADOW_SRCS) $(VOA_SHADOW_HDRS) | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $(VOA_SHADOW_SRCS) -lm -o $@

GB01_SRCS := gimbal/gb01.c gimbal/gb01_cli.c

$(HOST_DIR)/rv1126b_gb01_cli: $(GB01_SRCS) gimbal/gb01.h | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) $(GB01_SRCS) -lm -o $@

$(RV_DIR)/rv1126b_gb01_cli: $(GB01_SRCS) gimbal/gb01.h | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $(GB01_SRCS) -lm -o $@

NIR25_SRCS := nir25/core.c nir25/stereo.c nir25/wire.c nir25/json.c nir25/cli.c
NIR25_HDRS := nir25_contract.h $(wildcard nir25/*.h)

$(HOST_DIR)/rv1126b_nir25_cli: $(NIR25_SRCS) $(NIR25_HDRS) | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) $(NIR25_SRCS) -lm -o $@

$(RV_DIR)/rv1126b_nir25_cli: $(NIR25_SRCS) $(NIR25_HDRS) | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $(NIR25_SRCS) -lm -o $@

$(HOST_DIR)/rv1126b_flame_bench: rv1126b_flame_bench.c | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) $< -lm -o $@

CLI_SRCS := rv1126b_head_cli.c rv1126b_head_runtime.c rv1126b_stereo_math.c rv1126b_head_enroll.c
CLI_HDRS := rv1126b_head_runtime.h rv1126b_stereo_math.h rv1126b_head_enroll.h

$(HOST_DIR)/rv1126b_head_cli: $(CLI_SRCS) $(CLI_HDRS) | $(HOST_DIR)
	$(HOST_CC) $(CFLAGS_COMMON) $(CLI_SRCS) -lm -o $@

$(RV_DIR)/rv1126b_flame_bench: rv1126b_flame_bench.c | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $< -lm -o $@

$(RV_DIR)/rv1126b_head_cli: $(CLI_SRCS) $(CLI_HDRS) | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $(CLI_SRCS) -lm -o $@

$(RV_DIR)/rv1126b_rknn_probe: rv1126b_rknn_probe.c | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) $< -ldl -lm -o $@

$(RV_DIR)/rv1126b_live_stream: rv1126b_live_stream.c dv_jpeg.c dv_jpeg.h | $(RV_DIR)
	$(ARM_CC) $(CFLAGS_COMMON) rv1126b_live_stream.c dv_jpeg.c -lm -o $@

$(HOST_DIR) $(RV_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)
