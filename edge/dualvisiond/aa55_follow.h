#ifndef DV_AA55_FOLLOW_H
#define DV_AA55_FOLLOW_H
#include "dv_types.h"
#include "../nir25/nir25.h"
typedef struct aa55_link aa55_link;
typedef struct {
    bool v12, red_ind, auto_dist_lut;
    int red_ma, ir_ma;
    bool yaw_only, web_dark;
    bool voa_telemetry_history; /* Opt-in read-only rx ring; default false (no writes when off) */
} aa55_options;

typedef struct {
    bool active;
    bool motor_on;
    bool red_on;
    bool ir_on;
    double yaw_deg;
    double pitch_deg;
    int red_ma;
    int ir_ma;
    uint64_t diag_seq; /* Optional correlation ID (0 = untracked) for pitch diagnostic log */
} aa55_manual_cmd_t;

typedef void (*aa55_manual_tx_diag_fn)(uint64_t diag_seq,
                                       bool sent,
                                       int16_t pitch_x10,
                                       uint64_t tx_ts_us,
                                       const char *not_sent_reason,
                                       void *user_ctx);

void aa55_set_manual_tx_diag(aa55_link *l, aa55_manual_tx_diag_fn cb, void *user_ctx);

/* STOP is unconditional. START and KEEP require the current lease generation. */
bool aa55_web_control(void *ctx, const char *action, uint32_t epoch);
int aa55_distance_to_ma(double dist_mm);
void aa55_get_telemetry(const aa55_link *l, dv_aa55_telemetry_t *out);
/* Look up gimbal attitude at query_ts_us (CLOCK_MONOTONIC us) from internal RX history.
 * Linearly interpolates when bracketed within max_interp_gap_us, clamps to edge within
 * max_stale_us, and returns false if no aligned sample is available. */
bool aa55_lookup_attitude_at(const aa55_link *l,
                             uint64_t query_ts_us,
                             uint64_t max_interp_gap_us,
                             uint64_t max_stale_us,
                             double *out_yaw_deg,
                             double *out_pitch_deg,
                             uint64_t *out_ref_ts_us);
typedef struct {
    bool active;
    bool red_on;
    bool ir_on;
    int ir_ma;
} aa55_light_cmd_t;

void aa55_set_manual(aa55_link *l, const aa55_manual_cmd_t *cmd);
void aa55_set_light_manual(aa55_link *l, const aa55_light_cmd_t *cmd);
/* Stage the safety result immediately before observing the same pair.
 * A cutoff takes effect even if no further observations arrive. */
void aa55_update_safety(aa55_link *l, bool cutoff_laser, uint32_t cutoff_reasons,
                        double target_dist_mm, bool dose_active);
aa55_link *aa55_start_configured(const char *path, const char *signs, aa55_options options);
/* Signs mean positive image right / up. NULL signs selects monitor only. */
aa55_link *aa55_start(const char *path, const char *signs);
void aa55_observe(aa55_link *, const dv_status_snapshot_t *,
                  const dv_view_landmarks_t *, const dv_view_landmarks_t *,
                  const nir25_calibration_t *);
void aa55_stop(aa55_link *);
#endif
