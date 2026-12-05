#include "gb01.h"

#include <math.h>
#include <string.h>

uint16_t gb01_crc16_ccitt(const uint8_t *bytes, size_t len) {
    uint16_t crc = UINT16_C(0xffff);
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)bytes[i] << 8;
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (uint16_t)((crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0));
    }
    return crc;
}

static void put_u32(uint8_t *bytes, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        bytes[i] = (uint8_t)(value >> (8 * i));
}

static uint32_t get_u32(const uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
}

static int32_t get_i32(const uint8_t *bytes) {
    uint32_t value = get_u32(bytes);
    if (value <= INT32_MAX)
        return (int32_t)value;
    return -1 - (int32_t)(UINT32_MAX - value);
}

void gb01_encode(const gb01_frame_t *frame, uint8_t bytes[GB01_FRAME_BYTES]) {
    memcpy(bytes, "GB01", 4);
    put_u32(bytes + 4, frame->seq);
    put_u32(bytes + 8, frame->timestamp_ms);
    put_u32(bytes + 12, (uint32_t)frame->pan_mdeg);
    put_u32(bytes + 16, (uint32_t)frame->tilt_mdeg);
    bytes[20] = frame->flags;
    bytes[21] = frame->watchdog_ms;
    uint16_t crc = gb01_crc16_ccitt(bytes, 22);
    bytes[22] = (uint8_t)crc;
    bytes[23] = (uint8_t)(crc >> 8);
}

bool gb01_decode(const uint8_t *bytes, size_t len, gb01_frame_t *frame) {
    if (len != GB01_FRAME_BYTES || memcmp(bytes, "GB01", 4) != 0)
        return false;
    if (gb01_crc16_ccitt(bytes, 22) != (bytes[22] | ((uint16_t)bytes[23] << 8)))
        return false;
    *frame = (gb01_frame_t){
        get_u32(bytes + 4), get_u32(bytes + 8), get_i32(bytes + 12),
        get_i32(bytes + 16), bytes[20], bytes[21]
    };
    return true;
}

static bool watchdog_safe_off(gb01_watchdog_t *wd) {
    wd->hold = true;
    wd->armed_laser_enable = false;
    return false;
}

bool gb01_watchdog_ingest(gb01_watchdog_t *wd,
                          const uint8_t bytes[GB01_FRAME_BYTES], uint32_t now_ms) {
    gb01_frame_t frame;
    if (!gb01_decode(bytes, GB01_FRAME_BYTES, &frame) || frame.watchdog_ms == 0 ||
        (wd->active_watchdog_ms != 0 && frame.seq <= wd->last_valid_seq))
        return watchdog_safe_off(wd);

    wd->last_valid_seq = frame.seq;
    wd->last_rx_ms = now_ms;
    wd->last_checked_ms = now_ms;
    wd->active_watchdog_ms = frame.watchdog_ms;
    wd->hold_pan_mdeg = frame.pan_mdeg;
    wd->hold_tilt_mdeg = frame.tilt_mdeg;
    wd->hold = (frame.flags & (GB01_FLAG_HOLD | GB01_FLAG_PARK)) != 0;
    wd->armed_laser_enable = !wd->hold && (frame.flags & GB01_FLAG_LASER_ENABLE) != 0;
    return wd->armed_laser_enable;
}

bool gb01_watchdog_tick(gb01_watchdog_t *wd, uint32_t now_ms) {
    if (wd->active_watchdog_ms == 0 || now_ms < wd->last_checked_ms ||
        now_ms - wd->last_rx_ms > wd->active_watchdog_ms)
        return watchdog_safe_off(wd);
    wd->last_checked_ms = now_ms;
    return wd->armed_laser_enable;
}

static double dot3(const double a[3], const double b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double gb01_ray_sphere_clearance_mm(const double origin_mm[3], const double direction[3],
                                   const double center_mm[3], double radius_mm) {
    double norm = sqrt(dot3(direction, direction));
    if (!isfinite(norm) || norm <= 1e-12 || !isfinite(radius_mm) || radius_mm <= 0.0)
        return NAN;

    double unit[3], delta[3];
    for (unsigned i = 0; i < 3; ++i) {
        unit[i] = direction[i] / norm;
        delta[i] = center_mm[i] - origin_mm[i];
    }
    double k = fmax(0.0, dot3(delta, unit));
    for (unsigned i = 0; i < 3; ++i)
        delta[i] -= k * unit[i];
    double clearance = sqrt(dot3(delta, delta)) - radius_mm;
    return isfinite(clearance) ? clearance : NAN;
}

bool gb01_swept_eye_safe(const gb01_hand_eye_t *calibration,
                        double pan0, double tilt0, double pan1, double tilt1,
                        const gb01_eye_t *eyes, size_t eye_count, double radius_mm,
                        unsigned samples, double *min_clearance_mm) {
    if (min_clearance_mm)
        *min_clearance_mm = NAN;
    if (!calibration || !eyes || eye_count < 2 || !isfinite(radius_mm) || radius_mm <= 0.0)
        return false;
    if (samples < 2)
        samples = 2;
    double step_rad = hypot(pan1 - pan0, tilt1 - tilt0);
    if (!isfinite(step_rad))
        return false;
    const double max_step = 0.20 * (3.14159265358979323846 / 180.0);
    unsigned dense = (unsigned)ceil(step_rad / max_step) + 1u;
    if (dense > samples)
        samples = dense;
    double half_dtheta = 0.5 * (step_rad / (double)(samples - 1));
    double sin_half = sin(fmin(1.57079632679489661923, half_dtheta));

    double minimum = INFINITY;
    for (unsigned i = 0; i < samples; ++i) {
        double alpha = (double)i / (samples - 1);
        double pan = (pan0 + alpha * (pan1 - pan0)) + calibration->pan_offset_rad;
        double tilt = (tilt0 + alpha * (tilt1 - tilt0)) + calibration->tilt_offset_rad;
        double cp = cos(pan), sp = sin(pan), ct = cos(tilt), st = sin(tilt);
        /* R_y(pan) @ R_x(tilt), with its third column giving the forward ray. */
        const double pose[3][3] = {{cp, sp*st, sp*ct}, {0, ct, -st}, {-sp, cp*st, cp*ct}};
        const double beam_gimbal[3] = {pose[0][2], pose[1][2], pose[2][2]};
        double rotated_origin[3], origin[3], direction[3];
        for (unsigned axis = 0; axis < 3; ++axis)
            rotated_origin[axis] = dot3(pose[axis], calibration->beam_origin_gimbal_mm);
        for (unsigned axis = 0; axis < 3; ++axis) {
            const double *row = calibration->rotation_cam0_gimbal[axis];
            origin[axis] = dot3(row, rotated_origin) + calibration->translation_cam0_mm[axis];
            direction[axis] = dot3(row, beam_gimbal);
        }

        for (size_t j = 0; j < eye_count; ++j) {
            double clearance = gb01_ray_sphere_clearance_mm(origin, direction,
                                                           eyes[j].center_cam0_mm, radius_mm);
            double dx = eyes[j].center_cam0_mm[0] - origin[0];
            double dy = eyes[j].center_cam0_mm[1] - origin[1];
            double dz = eyes[j].center_cam0_mm[2] - origin[2];
            double eye_range = sqrt(dx * dx + dy * dy + dz * dz);
            clearance -= eye_range * sin_half;
            if (!isfinite(clearance))
                return false;
            minimum = fmin(minimum, clearance);
        }
    }
    if (min_clearance_mm)
        *min_clearance_mm = minimum;
    return minimum > 0.0;
}
