#ifndef DV_VOA_PREVIEW_H
#define DV_VOA_PREVIEW_H

#include <stdbool.h>
#include <stdint.h>

#include "dv_types.h"
#include "../nir25/nir25.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dv_voa_preview_invalid_reason {
    DV_VOA_PREV_OK = 0,
    DV_VOA_PREV_INVALID_DISABLED = 1,
    DV_VOA_PREV_INVALID_CAD_UNCONFIGURED = 2,
    DV_VOA_PREV_INVALID_CALIB_NOT_LOADED = 3,
    DV_VOA_PREV_INVALID_FRAME_HELD = 4,
    DV_VOA_PREV_INVALID_P6_NOT_STEREO = 5,
    DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED = 6,
    DV_VOA_PREV_INVALID_P6_COORD = 7,
    DV_VOA_PREV_INVALID_NO_VALID_SURFACE = 8,
    DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY = 9,
    DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION = 10
} dv_voa_preview_invalid_reason_t;

typedef struct dv_voa_preview_cad {
    bool explicit_cad_loaded;
    bool has_emitter_origin;
    bool has_emitter_dir;
    double emitter_origin_cam0_mm[3]; /* Optical axis origin in cam0 frame (mm) */
    double emitter_dir_cam0[3];       /* Unit optical axis direction in cam0 frame */
    char cad_label[32];
} dv_voa_preview_cad_t;

typedef struct dv_voa_preview_cfg {
    bool enabled;
    dv_voa_preview_cad_t cad;
    double min_valid_z_mm;            /* Default 200.0 */
    double max_valid_z_mm;            /* Default 1500.0 */
    double max_tri_dz_mm;             /* Depth discontinuity guard across triangle (default 45.0) */
    double max_tri_edge_mm;           /* Max triangle edge length (default 95.0) */
    double max_vertex_p6_dz_mm;       /* Max |z_v - z_p6| for surface vertex (default 80.0) */
} dv_voa_preview_cfg_t;

/* Pure read-only board-computed virtual optical spot preview snapshot.
 * Structurally contains NO motor target angles, NO UART commands, NO laser enables. */
typedef struct dv_voa_preview {
    char session_id[32];
    uint64_t status_seq;
    uint64_t stereo_pair_id;
    uint32_t cam0_v4l2_seq;
    uint32_t cam1_v4l2_seq;
    bool pair_fresh;
    bool held;
    bool is_synthetic;                /* True iff generated from --mock-mode synthetic data */
    bool calib_loaded;
    uint32_t calib_crc32;
    int cam0_w;
    int cam0_h;
    int cam1_w;
    int cam1_h;

    /* 1. P6 nose-tip observation (fixed target index 6) */
    uint8_t p6_source;                /* nir25_point_source: 0=MISSING, 1=TRIANGULATED, 2=TEMPLATE_FILLED */
    bool p6_valid;
    double p6_cam0_mm[3];
    double p6_uv0[2];
    double p6_uv1[2];

    /* 2. CAD optical axis reference point at P6 depth (reference ONLY, never a hit) */
    bool cad_ref_valid;
    double cad_ref_cam0_mm[3];
    double cad_ref_uv0[2];
    double cad_ref_uv1[2];

    /* 3. Fixed CAD optical axis forward ray-surface predicted intersection (cleared when invalid) */
    bool pred_spot_valid;
    double pred_spot_cam0_mm[3];
    double pred_spot_uv0[2];
    double pred_spot_uv1[2];
    double pred_spot_t_mm;

    /* 4. Software follow virtual optical axis (explicit CAD emitter origin -> current-frame stereo P6).
     * Software prediction ONLY — NOT real laser spot, NOT motor target angle. */
    bool follow_ray_valid;
    double follow_ray_origin_cam0_mm[3];
    double follow_ray_dir_cam0[3];
    bool follow_ray_start_uv_valid;
    double follow_ray_start_uv0[2];
    double follow_ray_start_uv1[2];
    double follow_p6_dist_mm;

    bool follow_hit_valid;            /* First forward surface intersection; NEVER substitutes P6 */
    double follow_hit_cam0_mm[3];
    double follow_hit_uv0[2];
    double follow_hit_uv1[2];
    double follow_hit_t_mm;
    double follow_hit_p6_offset_mm;   /* ||follow_hit - P6|| (non-zero if another triangle is hit first) */
    uint8_t follow_invalid_reason;    /* dv_voa_preview_invalid_reason_t */

    uint32_t valid_surface_tris;
    uint32_t depth_rejected_tris;
    uint8_t invalid_reason;           /* dv_voa_preview_invalid_reason_t (fixed CAD ray) */
    char cad_label[32];
} dv_voa_preview_t;

/* Default config: disabled, no implicit CAD. */
dv_voa_preview_cfg_t dv_voa_preview_cfg_default(void);

/* Explicit v56 fixed-panel mechanical proxy CAD in cam0 frame:
 * O_c0 = (27.5, 3.1, -2.4) mm, d_c0 = (0, 0, 1). */
dv_voa_preview_cad_t dv_voa_preview_cad_v56_panel(void);

static inline const char *dv_voa_preview_reason_str(uint8_t reason) {
    switch (reason) {
        case DV_VOA_PREV_OK:                              return "NONE";
        case DV_VOA_PREV_INVALID_DISABLED:                return "DISABLED";
        case DV_VOA_PREV_INVALID_CAD_UNCONFIGURED:        return "CAD_UNCONFIGURED";
        case DV_VOA_PREV_INVALID_CALIB_NOT_LOADED:        return "CALIB_NOT_LOADED";
        case DV_VOA_PREV_INVALID_FRAME_HELD:              return "FRAME_HELD";
        case DV_VOA_PREV_INVALID_P6_NOT_STEREO:           return "P6_NOT_STEREO";
        case DV_VOA_PREV_INVALID_P6_TEMPLATE_FILLED:      return "P6_TEMPLATE_FILLED";
        case DV_VOA_PREV_INVALID_P6_COORD:                return "P6_INVALID_COORD";
        case DV_VOA_PREV_INVALID_NO_VALID_SURFACE:        return "NO_VALID_SURFACE";
        case DV_VOA_PREV_INVALID_DEPTH_DISCONTINUITY:     return "DEPTH_DISCONTINUITY";
        case DV_VOA_PREV_INVALID_NO_FORWARD_INTERSECTION: return "NO_FORWARD_INTERSECTION";
        default:                                          return "UNKNOWN";
    }
}

/* Evaluates fixed-panel virtual optical spot preview for a single snapshot.
 * Zero state carry-over: always memset(out, 0, sizeof(*out)) first. */
void dv_voa_preview_eval(const dv_voa_preview_cfg_t *cfg,
                         const nir25_calibration_t *calib,
                         const dv_status_snapshot_t *snap,
                         dv_voa_preview_t *out);

#ifdef __cplusplus
}
#endif

#endif /* DV_VOA_PREVIEW_H */
