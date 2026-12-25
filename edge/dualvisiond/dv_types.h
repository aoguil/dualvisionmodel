#ifndef DV_TYPES_H
#define DV_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../nir25_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DV_MAX_PATH_LEN 256u
#define DV_MAX_NAME_LEN 64u
#define DV_PREVIEW_MAX_W 640u
#define DV_PREVIEW_MAX_H 360u

/* Bayer RAW10 phase encoding matching edge/rv1126b_live_stream.c */
enum dv_bayer_phase {
    DV_BAYER_RG10 = 0,
    DV_BAYER_BG10 = 1,
    DV_BAYER_GB10 = 2,
    DV_BAYER_GR10 = 3
};

/* S0-S3 tracking state machine aligned with src/dualvision/nir25_live.py */
enum dv_track_state {
    DV_STATE_SEARCHING = 0,   /* S0: no face or lost lock */
    DV_STATE_ACQUIRING = 1,   /* S1: face seen, building REQUIRED_FRAMES lock */
    DV_STATE_LOCKED = 2,      /* S2: 3D stereo lock active */
    DV_STATE_SOFT_3D = 3,     /* S3: mild residual / reacquire / template fill */
    DV_STATE_JUMP_REJECT = 4  /* Fail-closed occlusion / jump rejection */
};

typedef struct dv_cam_cfg {
    char video_dev[DV_MAX_PATH_LEN];  /* e.g. /dev/video1 or /dev/video12 */
    char subdev[DV_MAX_PATH_LEN];     /* e.g. /dev/v4l-subdev10 or /dev/v4l-subdev5 */
    int width;                        /* 0 = auto-probe via VIDIOC_G_FMT */
    int height;                       /* 0 = auto-probe */
    int bayer_phase;                  /* dv_bayer_phase, -1 = auto-probe */
    int flip_180;                     /* 0 = upright (GC8613), 1 = 180 flip (GC2093) */
    int exposure;                     /* <= 0 = leave unchanged */
    int gain;                         /* <= 0 = leave unchanged */
    int vertical_blanking;            /* <= 0 = leave unchanged (e.g. 600 for GC2093) */
    int start_delay_us;               /* One-time phase adjustment before STREAMON */
    bool borrow_raw;
    int raw_bits; /* 0 auto, 10 packed LE40, 12 low-aligned LE16 */
    bool imx415_bin30;
    int imx415_i2c_bus;
} dv_cam_cfg_t;

typedef enum dv_v4l2_ts_source {
    DV_TS_SRC_UNKNOWN = 0,
    DV_TS_SRC_V4L2_MONOTONIC_SOE = 1,
    DV_TS_SRC_V4L2_MONOTONIC_EOF = 2,
    DV_TS_SRC_V4L2_MONOTONIC_UNSPECIFIED = 3,
    DV_TS_SRC_DQBUF_FALLBACK = 4,
    DV_TS_SRC_MOCK_SYNTHETIC = 5
} dv_v4l2_ts_source_t;

typedef enum dv_ts_replace_reason {
    DV_TS_REPL_NONE = 0,
    DV_TS_REPL_DQBUF_OUT_OF_DOMAIN = 1,
    DV_TS_REPL_NON_MONOTONIC_BUMP = 2,
    DV_TS_REPL_FUTURE_CLAMP = 3,
    DV_TS_REPL_MISSING_RAW_TS = 4
} dv_ts_replace_reason_t;

typedef struct dv_cam_ts_meta {
    uint64_t raw_v4l2_ts_us;          /* Raw v4l2_buffer.timestamp in us before normalization */
    uint64_t normalized_ts_us;        /* Normalized CLOCK_MONOTONIC us */
    uint32_t v4l2_flags;              /* Exact raw v4l2_buffer.flags */
    uint32_t v4l2_seq;                /* Exact v4l2_buffer.sequence */
    uint8_t ts_source;                /* dv_v4l2_ts_source_t */
    bool clock_domain_monotonic;      /* True iff normalized_ts_us is CLOCK_MONOTONIC */
    bool dqbuf_fallback;              /* True iff driver timestamp fell back to DQBUF now_us */
    bool ts_replaced;                 /* True iff normalized_ts_us differs from raw_v4l2_ts_us */
    uint8_t replace_reason;           /* dv_ts_replace_reason_t */
    int width;
    int height;
    int flip_180;
    int raw_bits;
    bool imx415_bin30;
} dv_cam_ts_meta_t;

typedef struct dv_raw10_view {
    const uint8_t *data;              /* LE40 RAW10 or unpacked LE16 RAW12 */
    size_t data_bytes;
    int width;
    int height;
    int stride;                       /* bytes per row, including padding */
    int bayer_phase;                  /* dv_bayer_phase */
    int flip_180;                     /* 0 or 1 */
    uint64_t timestamp_us;            /* CLOCK_MONOTONIC microseconds */
    uint32_t seq;
    int raw_bits; /* 0/10 packed LE40, 12 low-aligned LE16 */
    dv_cam_ts_meta_t ts_meta;         /* Raw V4L2 timestamp provenance (read-only telemetry) */
} dv_raw10_view_t;

typedef struct dv_rgb_view {
    const uint8_t *rgb;               /* packed RGB888, row stride = width * 3 */
    int width;
    int height;
    uint64_t timestamp_us;
    uint32_t seq;
} dv_rgb_view_t;

typedef struct dv_roi_box {
    bool valid;
    float cx;                         /* center x in native upright pixel coords */
    float cy;                         /* center y in native upright pixel coords */
    float size;                       /* square ROI side length in native pixels */
    float angle_rad;                  /* roll alignment angle (radians) */
} dv_roi_box_t;

typedef struct dv_face_box {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    float kps5[5][2];                 /* right_eye, left_eye, nose, mouth_l, mouth_r */
} dv_face_box_t;

enum dv_face_evidence {
    DV_FACE_LEGACY = 0, /* zero-initialized providers report face_ok only */
    DV_FACE_MESH,
    DV_FACE_NONE,
    DV_FACE_SINGLE,
    DV_FACE_MULTIPLE
};

typedef struct dv_view_landmarks {
    bool face_ok;
    bool used_full_detector;
    float face_score;
    dv_roi_box_t used_roi;
    dv_roi_box_t next_roi_hint;
    double pts25_uv[NIR25_POINT_COUNT][2]; /* native upright pixel coords */
    double pts25_conf[NIR25_POINT_COUNT];  /* [0.0, 1.0] */
    double pts25_glare[NIR25_POINT_COUNT]; /* [0.0, 1.0], 0 = red-glare suppressed */
    int image_w;
    int image_h;
    uint64_t timestamp_us;
    double preview_extra[10][2];
    unsigned preview_mask;
    uint8_t face_evidence; /* enum dv_face_evidence */
} dv_view_landmarks_t;

typedef struct dv_detect_timing {
    double raw_to_roi_ms;
    double det_ms;
    double mesh_ms;
    double total_ms;
} dv_detect_timing_t;

typedef struct dv_stage_timing {
    double capture_ms;
    double capture_age_ms;
    double cam0_infer_ms;
    double cam1_infer_ms;
    double inference_ms;
    double frame_age_ms;
    double nir25_ms;
    double gimbal_ms;
    double loop_total_ms;
} dv_stage_timing_t;

/* Dynamic retention ring capacity: covers >= 300 ms at up to 100 Hz (ceil(300/10)+2 = 32),
 * or > 1.0 s at nominal 30 Hz UART rate. Actual retained slice is governed by retention_window_us. */
#define DV_AA55_HIST_CAP 32u
#define DV_AA55_HIST_RETENTION_US UINT32_C(300000)
#define DV_AA55_HIST_MIN_INTERVAL_US UINT32_C(10000)

typedef struct dv_aa55_rx_sample {
    uint64_t rx_ts_us;                /* Board UART receive CLOCK_MONOTONIC us (NOT encoder sample time!) */
    bool has_encoder_sample_ts;       /* False when STM32 protocol omits encoder sample timestamp */
    uint64_t encoder_sample_ts_us;    /* 0/absent when has_encoder_sample_ts == false */
    uint32_t rx_seq;                  /* Monotonic rx_status_frames sequence */
    double act_yaw_deg;
    double act_pitch_deg;
    bool link_ok;
} dv_aa55_rx_sample_t;

typedef struct dv_aa55_telemetry {
    bool enabled, link_ok, armed, motor_on, v12_ima_mode;
    uint8_t last_ctl;
    double cmd_yaw_deg, cmd_pitch_deg, act_yaw_deg, act_pitch_deg;
    uint16_t cmd_red_ma, cmd_ir_ma, act_red_ma, act_ir_ma;
    bool cmd_red_on, cmd_ir_on, light_manual_active;
    bool current_valid, batt_valid;
    bool web_dark, dark_ready, dark_fault;
    uint32_t control_epoch;
    uint16_t vbatt_mv;
    uint8_t soc_pct;
    uint64_t status_ts_us;
    uint32_t tx_frames, rx_status_frames, rx_batt_frames, rx_crc_errors, tx_timeouts, safety_mask;
    bool v13_homing_valid;            /* True iff STM32 v1.3 CMD 0x81 LEN=16 received */
    uint8_t homing_state;             /* 0=NOT_HOMED, 1=HOMING, 2=DONE, 3=FAILED */
    uint8_t status_flags;             /* bit0=PITCH_LOCK, bit1=PITCH_SOFT, bit2=FRAME_REF */
    bool frame_ref_established;       /* (status_flags & 0x04) != 0 */
    uint8_t home_epoch;               /* Non-zero STM32 .noinit boot/home epoch */
    uint32_t encoder_sample_ts_ms;    /* STM32 HAL_GetTick() ms at encoder sample */
    dv_aa55_rx_sample_t rx_history[DV_AA55_HIST_CAP];
    uint8_t rx_history_count;
    uint32_t rx_history_window_us;
    uint32_t rx_history_min_interval_us;
} dv_aa55_telemetry_t;

/* Display-only provenance for the published 25-point overlay. It never
 * feeds NIR25 geometry, laser gating or actuator packets. */
enum dv_display_source {
    DV_DISPLAY_MISSING = 0,
    DV_DISPLAY_OBSERVED = 1,      /* current-frame observation, display-filtered */
    DV_DISPLAY_SKULL_BLEND = 2,   /* observation blended with rigid 3D skull projection */
    DV_DISPLAY_TEMPLATE = 3,      /* template/skull/preview projection, not observed */
    DV_DISPLAY_HELD = 4           /* previous display value carried through hold */
};

typedef struct dv_status_snapshot {
    uint64_t seq;
    uint64_t timestamp_us;
    double fps;
    double sync_delta_ms;
    int track_state;                  /* enum dv_track_state */
    uint8_t target_id;                /* enum nir25_target_id */
    bool cam0_face_ok;                /* current-frame mesh detection only */
    bool cam1_face_ok;
    bool cam0_hold;                   /* display kept previous value, no new detection */
    bool cam1_hold;
    bool cam0_used_det;
    bool cam1_used_det;
    int cam0_w;
    int cam0_h;
    int cam1_w;
    int cam1_h;
    double yaw_deg;
    double pitch_deg;
    double roll_deg;
    bool head_pose_valid;
    unsigned preview_mask[2];
    uint32_t cam0_obs_mask;           /* current-frame raw observations present */
    uint32_t cam1_obs_mask;
    double cam0_uv[NIR25_POINT_COUNT][2];
    double cam0_conf[NIR25_POINT_COUNT];
    double cam1_uv[NIR25_POINT_COUNT][2];
    double cam1_conf[NIR25_POINT_COUNT];
    double cam0_obs_uv[NIR25_POINT_COUNT][2]; /* current-frame raw observation, zero when absent */
    double cam0_obs_conf[NIR25_POINT_COUNT];
    double cam1_obs_uv[NIR25_POINT_COUNT][2];
    double cam1_obs_conf[NIR25_POINT_COUNT];
    uint8_t cam0_src[NIR25_POINT_COUNT]; /* enum dv_display_source */
    uint8_t cam1_src[NIR25_POINT_COUNT];
    nir25_frame_result_t nir25;
    int32_t gimbal_pan_mdeg;
    int32_t gimbal_tilt_mdeg;
    uint8_t gimbal_flags;
    bool personal_template_active;
    char active_profile[DV_MAX_NAME_LEN];
    char detector_name[DV_MAX_NAME_LEN];
    dv_stage_timing_t timing;
    dv_aa55_telemetry_t aa55;
    /* Versioned read-only VOA telemetry metadata (same-session, same-frame atomic copy) */
    char session_id[32];
    uint32_t session_epoch;
    uint64_t stereo_pair_id;          /* Real stereo pair counter (does NOT increment on held/grace) */
    bool pair_fresh;                  /* True ONLY when a genuine new stereo pair was captured */
    bool held;                        /* True on timeout/grace reuse of previous frame */
    uint64_t tracker_start_ts_us;     /* Tracking entry CLOCK_MONOTONIC us (NOT exposure/eval) */
    uint64_t eval_ts_us;              /* Evaluation CLOCK_MONOTONIC us for age checks (0 if absent) */
    bool eval_clock_monotonic;        /* True iff eval_ts_us is CLOCK_MONOTONIC */
    bool calib_loaded;
    uint32_t calib_crc32;
    dv_cam_ts_meta_t cam0_ts;
    dv_cam_ts_meta_t cam1_ts;
    double signed_sync_delta_ms;      /* cam0.normalized_ts_us - cam1.normalized_ts_us (signed ms) */
} dv_status_snapshot_t;

#ifdef __cplusplus
}
#endif

#endif /* DV_TYPES_H */
