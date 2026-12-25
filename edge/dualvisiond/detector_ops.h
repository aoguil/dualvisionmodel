#ifndef DV_DETECTOR_OPS_H
#define DV_DETECTOR_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "dv_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dv_detector_cfg {
    char det_model_path[DV_MAX_PATH_LEN];   /* e.g. RetinaFace_mobile320.rknn */
    char mesh_model_path[DV_MAX_PATH_LEN];  /* e.g. facemesh.rknn or Phase 3 25-pt rknn */
    char rknn_lib_path[DV_MAX_PATH_LEN];    /* default: /oem/usr/lib/librknnrt.so */
    float det_score_thresh;                 /* default: 0.45f */
    float det_nms_thresh;                   /* default: 0.40f */
    float mesh_flag_thresh;                 /* default: 0.10f */
    bool use_fp16_pass_through;             /* default: true (0-diff fast path for facemesh.rknn) */
    bool det_gray_input;                    /* default: true (--gray fast path for RetinaFace) */
} dv_detector_cfg_t;

/* Swappable NPU/CV detector vtable.
 * Phase 1 provides dv_rknn_detector_ops() (RetinaFace + FP16 pass_through FaceMesh).
 * Phase 3 drops in a custom 25-pt NIR RKNN backend implementing this exact vtable
 * without modifying v4l2_stereo, tracker_core, nir25, gb01, or http_server.
 */
typedef struct dv_detector_ops {
    const char *name;
    int (*init)(void **ctx, const dv_detector_cfg_t *cfg);
    void (*destroy)(void *ctx);
    int (*self_check)(void *ctx, char *err_buf, size_t err_cap);
    int (*detect_raw10)(void *ctx,
                        const dv_raw10_view_t *raw,
                        const dv_roi_box_t *hint_roi,
                        bool force_full_detect,
                        dv_view_landmarks_t *out,
                        dv_detect_timing_t *timing);
    int (*detect_rgb)(void *ctx,
                      const dv_rgb_view_t *rgb,
                      const dv_roi_box_t *hint_roi,
                      bool force_full_detect,
                      dv_view_landmarks_t *out,
                      dv_detect_timing_t *timing);
    /* Optional. Reports the backend selected after self-check and any runtime fallback. */
    bool (*uses_v2_fp16)(const void *ctx);
} dv_detector_ops_t;

/* Phase 1 RKNN backend (implemented in edge/dualvisiond/rknn_detector.c) */
const dv_detector_ops_t *dv_rknn_detector_ops(void);

/* Shared RAW10/Bayer ROI & glare utilities (implemented in edge/dualvisiond/raw10_roi.c) */
void dv_raw10_build_fp16_norm_lut(uint16_t lut[256]);
int dv_raw10_extract_gray_letterbox(const dv_raw10_view_t *raw,
                                    int dst_size,
                                    uint8_t pad_val,
                                    uint8_t *dst_rgb_hwc,
                                    float *out_scale,
                                    int *out_dx,
                                    int *out_dy);
int dv_raw10_extract_roi_rgb(const dv_raw10_view_t *raw,
                             const dv_roi_box_t *roi,
                             int dst_size,
                             uint8_t *dst_rgb_hwc);
int dv_raw10_extract_preview_rgb(const dv_raw10_view_t *raw,
                                 int dst_w,
                                 int dst_h,
                                 uint8_t *dst_rgb_hwc);
double dv_raw10_point_glare_weight(const dv_raw10_view_t *raw, double u_px, double v_px);
double dv_rgb_point_glare_weight(const dv_rgb_view_t *rgb, double u_px, double v_px);

/* Exposed pure helpers for offline host/ARMv7 parity unit tests */
int dv_retinaface_decode_and_nms(const float *loc_4200x4,
                                 const float *conf_4200x2,
                                 const float *landm_4200x10,
                                 int img_w,
                                 int img_h,
                                 float scale,
                                 int dx,
                                 int dy,
                                 float score_thresh,
                                 float nms_thresh,
                                 dv_face_box_t *out_faces,
                                 int max_faces);

#ifdef __cplusplus
}
#endif

#endif /* DV_DETECTOR_OPS_H */
