#define _POSIX_C_SOURCE 200809L
#include "gb01.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const gb01_hand_eye_t identity = {
    .rotation_cam0_gimbal = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
};
static const gb01_eye_t eyes[] = {{{0, 0, 500}}, {{70, 0, 500}}};

static int hex_digit(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static bool verify(const uint8_t *bytes, size_t len) {
    gb01_frame_t frame;
    if (!gb01_decode(bytes, len, &frame))
        return false;

    uint8_t roundtrip[GB01_FRAME_BYTES];
    gb01_encode(&frame, roundtrip);
    printf("{\"seq\":%" PRIu32 ",\"timestamp_ms\":%" PRIu32
           ",\"pan_mdeg\":%" PRId32 ",\"tilt_mdeg\":%" PRId32
           ",\"flags\":%u,\"watchdog_ms\":%u,\"encoded_hex\":\"",
           frame.seq, frame.timestamp_ms, frame.pan_mdeg, frame.tilt_mdeg,
           (unsigned)frame.flags, (unsigned)frame.watchdog_ms);
    for (size_t i = 0; i < sizeof(roundtrip); ++i)
        printf("%02x", (unsigned)roundtrip[i]);
    puts("\"}");
    return true;
}

static bool verify_hex(const char *hex) {
    uint8_t bytes[GB01_FRAME_BYTES];
    if (strlen(hex) != 2 * sizeof(bytes))
        return false;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        int hi = hex_digit(hex[2*i]), lo = hex_digit(hex[2*i + 1]);
        if (hi < 0 || lo < 0)
            return false;
        bytes[i] = (uint8_t)((hi << 4) | lo);
    }
    return verify(bytes, sizeof(bytes));
}

static bool verify_stdin(void) {
    uint8_t bytes[GB01_FRAME_BYTES];
    size_t len;
    while ((len = fread(bytes, 1, sizeof(bytes), stdin)) != 0) {
        if (!verify(bytes, len))
            return false;
    }
    return !ferror(stdin);
}

static bool bench(const char *count) {
    char *end;
    errno = 0;
    unsigned long iterations = strtoul(count, &end, 10);
    if (errno || count[0] < '0' || count[0] > '9' || *end ||
        iterations == 0 || iterations > UINT32_MAX)
        return false;

    gb01_frame_t frame = {.flags = GB01_FLAG_LASER_ENABLE, .watchdog_ms = 40};
    uint8_t bytes[GB01_FRAME_BYTES];
    struct timespec start, end_time;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0)
        return false;
    unsigned long safe_count = 0;
    for (unsigned long i = 0; i < iterations; ++i) {
        gb01_frame_t decoded;
        frame.seq = (uint32_t)i;
        frame.pan_mdeg = (int32_t)(i % 1000);
        frame.tilt_mdeg = -20000;
        gb01_encode(&frame, bytes);
        if (!gb01_decode(bytes, sizeof(bytes), &decoded))
            return false;
        const double rad_per_mdeg = 0.000017453292519943296;
        safe_count += gb01_swept_eye_safe(&identity, -0.3, -0.3,
                                          decoded.pan_mdeg * rad_per_mdeg,
                                          decoded.tilt_mdeg * rad_per_mdeg,
                                          eyes, 2, 15, 9, NULL);
    }
    if (clock_gettime(CLOCK_MONOTONIC, &end_time) != 0)
        return false;
    double elapsed_us = (end_time.tv_sec - start.tv_sec) * 1e6 +
                        (end_time.tv_nsec - start.tv_nsec) / 1e3;
    printf("{\"iterations\":%lu,\"mean_us\":%.6f,\"safe_count\":%lu}\n",
           iterations, elapsed_us / iterations, safe_count);
    return safe_count == iterations;
}

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "Selftest failed at line %d: %s\n", __LINE__, #condition); \
        return false; \
    } \
} while (0)

static bool selftest(void) {
    uint8_t bytes[GB01_FRAME_BYTES];
    gb01_watchdog_t wd = {0};
    gb01_frame_t frame = {10, 42, -1234, 5678, GB01_FLAG_LASER_ENABLE, 40};
    CHECK(gb01_crc16_ccitt((const uint8_t *)"123456789", 9) == 0x29b1);
    CHECK(!gb01_watchdog_tick(&wd, 99) && wd.hold);
    gb01_encode(&frame, bytes);
    CHECK(gb01_watchdog_ingest(&wd, bytes, 100) && !wd.hold);
    CHECK(gb01_watchdog_tick(&wd, 140));
    CHECK(!gb01_watchdog_tick(&wd, 141) && wd.hold);
    CHECK(!gb01_watchdog_tick(&wd, 100) && wd.hold);
    CHECK(wd.hold_pan_mdeg == -1234 && wd.hold_tilt_mdeg == 5678);

    frame.seq = 9;
    gb01_encode(&frame, bytes);
    CHECK(!gb01_watchdog_ingest(&wd, bytes, 142) && wd.last_valid_seq == 10);
    frame.seq = 11;
    gb01_encode(&frame, bytes);
    CHECK(gb01_watchdog_ingest(&wd, bytes, UINT32_MAX - 1));
    CHECK(!gb01_watchdog_tick(&wd, 0) && wd.hold);
    CHECK(!gb01_watchdog_ingest(&wd, bytes, 0) && wd.last_valid_seq == 11);
    frame.seq = 12;
    gb01_encode(&frame, bytes);
    CHECK(gb01_watchdog_ingest(&wd, bytes, 1));
    CHECK(gb01_watchdog_tick(&wd, 5));
    CHECK(!gb01_watchdog_tick(&wd, 4) && wd.hold);
    CHECK(!gb01_watchdog_tick(&wd, 6) && wd.hold);
    frame.seq = 13;
    gb01_encode(&frame, bytes);
    CHECK(gb01_watchdog_ingest(&wd, bytes, 7));
    bytes[22] ^= 1;
    CHECK(!gb01_watchdog_ingest(&wd, bytes, 8) && wd.hold && wd.last_rx_ms == 7);
    frame.seq = 14;
    frame.watchdog_ms = 0;
    gb01_encode(&frame, bytes);
    CHECK(!gb01_watchdog_ingest(&wd, bytes, 9) && wd.last_valid_seq == 13);
    frame.watchdog_ms = 40;
    const uint8_t inhibit[] = {GB01_FLAG_HOLD, GB01_FLAG_PARK};
    for (size_t i = 0; i < sizeof(inhibit); ++i) {
        frame.flags = GB01_FLAG_LASER_ENABLE | inhibit[i];
        gb01_encode(&frame, bytes);
        CHECK(!gb01_watchdog_ingest(&wd, bytes, 10) && wd.hold && wd.last_valid_seq == frame.seq);
        ++frame.seq;
    }

    double clearance;
    CHECK(gb01_swept_eye_safe(&identity, -0.3, 0, -0.3, 0, eyes, 2, 15, 9, NULL));
    CHECK(gb01_swept_eye_safe(&identity, 0.3, 0, 0.3, 0, eyes, 2, 15, 9, NULL));
    CHECK(!gb01_swept_eye_safe(&identity, -0.3, 0, 0.3, 0, eyes, 2, 15, 9, &clearance));
    CHECK(clearance <= -15.0 + 1e-6);
    CHECK(!gb01_swept_eye_safe(&identity, 0, 0, 0, 0, eyes, 1, 15, 9, &clearance));
    CHECK(isnan(clearance));

    const double origin[] = {0, 0, 0}, forward[] = {0, 0, 2};
    const double tangent[] = {15, 0, 500}, behind[] = {0, 0, -500};
    CHECK(gb01_ray_sphere_clearance_mm(origin, forward, tangent, 15) == 0);
    CHECK(gb01_ray_sphere_clearance_mm(origin, forward, behind, 15) == 485);
    puts("{\"selftest\":\"ok\"}");
    return true;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0)
        return selftest() ? 0 : 1;
    if (argc == 3 && strcmp(argv[1], "--bench") == 0)
        return bench(argv[2]) ? 0 : 1;
    if (argc == 3 && strcmp(argv[1], "--verify-hex") == 0) {
        if (verify_hex(argv[2])) return 0;
        fputs("Invalid GB01 hex frame\n", stderr);
        return 1;
    }
    if (argc == 2 && strcmp(argv[1], "--verify-stdin") == 0) {
        if (verify_stdin()) return 0;
        fputs("Invalid GB01 stdin frame\n", stderr);
        return 1;
    }
    fprintf(stderr, "Usage: %s --verify-hex HEX | --verify-stdin | --bench N | --selftest\n", argv[0]);
    return 1;
}
