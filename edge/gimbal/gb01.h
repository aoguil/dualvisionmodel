#ifndef GB01_H
#define GB01_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    GB01_FRAME_BYTES = 24,
    GB01_FLAG_LASER_ENABLE = 1 << 0,
    GB01_FLAG_HOLD = 1 << 1,
    GB01_FLAG_PARK = 1 << 2
};

typedef struct {
    uint32_t seq;
    uint32_t timestamp_ms;
    int32_t pan_mdeg;
    int32_t tilt_mdeg;
    uint8_t flags;
    uint8_t watchdog_ms;
} gb01_frame_t;

uint16_t gb01_crc16_ccitt(const uint8_t *bytes, size_t len);
void gb01_encode(const gb01_frame_t *frame, uint8_t bytes[GB01_FRAME_BYTES]);
bool gb01_decode(const uint8_t *bytes, size_t len, gb01_frame_t *frame);

/* Zero initialize before first use. Local now_ms and the wire timestamp are independent. */
typedef struct {
    uint32_t last_valid_seq;
    uint32_t last_rx_ms;
    uint32_t last_checked_ms;
    uint8_t active_watchdog_ms;
    bool armed_laser_enable;
    bool hold;
    int32_t hold_pan_mdeg;
    int32_t hold_tilt_mdeg;
} gb01_watchdog_t;

/* Callers apply the returned laser permit and read wd->hold and the setpoints. */
bool gb01_watchdog_ingest(gb01_watchdog_t *wd,
                          const uint8_t bytes[GB01_FRAME_BYTES], uint32_t now_ms);
bool gb01_watchdog_tick(gb01_watchdog_t *wd, uint32_t now_ms);

typedef struct {
    double rotation_cam0_gimbal[3][3];
    double translation_cam0_mm[3];
    double beam_origin_gimbal_mm[3];
    double pan_offset_rad;
    double tilt_offset_rad;
} gb01_hand_eye_t;

typedef struct {
    double center_cam0_mm[3];
} gb01_eye_t;

/* Signed forward half-ray distance to the sphere surface. NAN on invalid geometry. */
double gb01_ray_sphere_clearance_mm(const double origin_mm[3], const double direction[3],
                                   const double center_mm[3], double radius_mm);

/* Python's sampled angular sweep, including both endpoints. NAN clearance on invalid input. */
bool gb01_swept_eye_safe(const gb01_hand_eye_t *calibration,
                        double pan0, double tilt0, double pan1, double tilt1,
                        const gb01_eye_t *eyes, size_t eye_count, double radius_mm,
                        unsigned samples, double *min_clearance_mm);

#endif
