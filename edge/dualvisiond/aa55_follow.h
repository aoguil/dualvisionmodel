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
} aa55_manual_cmd_t;

/* STOP is unconditional. START and KEEP require the current lease generation. */
bool aa55_web_control(void *ctx, const char *action, uint32_t epoch);
int aa55_distance_to_ma(double dist_mm);
void aa55_get_telemetry(const aa55_link *l, dv_aa55_telemetry_t *out);
void aa55_set_manual(aa55_link *l, const aa55_manual_cmd_t *cmd);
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
