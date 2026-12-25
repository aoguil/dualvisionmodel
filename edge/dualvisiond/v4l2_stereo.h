#ifndef DV_V4L2_STEREO_H
#define DV_V4L2_STEREO_H

#include <stdbool.h>
#include <stdint.h>

#include "dv_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dv_stereo_cam dv_stereo_cam_t;

typedef struct dv_stereo_pair {
    dv_raw10_view_t cam0;
    dv_raw10_view_t cam1;
    double sync_delta_ms;
    uint64_t pair_seq;
} dv_stereo_pair_t;

typedef struct dv_stereo_stats {
    uint64_t cam0_frames;
    uint64_t cam1_frames;
    uint64_t pairs_emitted;
    uint64_t sync_drops;
    uint64_t poll_timeouts;
} dv_stereo_stats_t;

/* Opens and configures dual V4L2 MPLANE streams (e.g. /dev/video1 + /dev/video12).
 * Applies subdev controls (exposure, gain, vertical_blanking) if > 0.
 * Returns NULL on failure.
 */
dv_stereo_cam_t *dv_stereo_open(const dv_cam_cfg_t *cam0_cfg,
                                const dv_cam_cfg_t *cam1_cfg,
                                double max_sync_ms);

/* Polls until a synchronized latest pair is available or timeout_ms expires.
 * Returns 1 when a pair is populated in *out_pair, 0 on timeout, -1 on fatal error.
 * Buffer pointers inside out_pair remain valid until the next dv_stereo_poll_pair()
 * or dv_stereo_close() call.
 */
int dv_stereo_poll_pair(dv_stereo_cam_t *cam, int timeout_ms, dv_stereo_pair_t *out_pair);

void dv_stereo_get_stats(const dv_stereo_cam_t *cam, dv_stereo_stats_t *out_stats);
bool dv_stereo_set_exposure(dv_stereo_cam_t *cam, int cam_idx, int exposure, int gain,
                            int *out_exp, int *out_gain);
void dv_stereo_close(dv_stereo_cam_t *cam);

#ifdef __cplusplus
}
#endif

#endif /* DV_V4L2_STEREO_H */
