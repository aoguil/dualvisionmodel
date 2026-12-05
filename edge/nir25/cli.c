#define _POSIX_C_SOURCE 200809L
#include "geometry.h"
#include "json.h"
#include "nir25_skull_template.h"

#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <time.h>

static int binary_stream(nir25_session_t *session)
{
    uint8_t input[NIR25_INPUT_RECORD_BYTES], result[NIR25_RESULT_RECORD_BYTES];
    for (;;) {
        size_t size = fread(input, 1, NIR25_WIRE_HEADER_BYTES, stdin);
        if (!size && !ferror(stdin)) {
            nir25_fault(session, NIR25_CUTOFF_INVALID_TIMESTAMP, 0);
            return 0;
        }
        if (!nir25_input_header_valid(input, size))
            return 1;
        size += fread(input + size, 1, NIR25_WIRE_INPUT_BYTES, stdin);
        if (!nir25_evaluate_record(session, input, size, result))
            return 1;
        if (fwrite(result, 1, sizeof(result), stdout) != sizeof(result) || fflush(stdout))
            return 1;
    }
}

static bool json_space(int byte)
{
    return byte == ' ' || byte == '\n' || byte == '\t' || byte == '\r';
}

static int json_stream(nir25_session_t *session)
{
    char buffer[32768];
    for (;;) {
        int byte;
        do {
            byte = fgetc(stdin);
        } while (json_space(byte));
        if (byte == EOF && !ferror(stdin)) {
            nir25_fault(session, NIR25_CUTOFF_INVALID_TIMESTAMP, 0);
            return 0;
        }
        if (byte != '{')
            return 1;

        size_t count = 0, braces = 0;
        bool quoted = false, escaped = false;
        do {
            if (byte == EOF || byte == 0 || count == sizeof(buffer) - 1)
                return 1;
            buffer[count++] = (char)byte;
            if (quoted) {
                if (escaped)
                    escaped = false;
                else if (byte == '\\')
                    escaped = true;
                else if (byte == '"')
                    quoted = false;
            } else if (byte == '"') {
                quoted = true;
            } else if (byte == '{') {
                ++braces;
            } else if (byte == '}') {
                --braces;
            }
            if (braces)
                byte = fgetc(stdin);
        } while (braces);
        buffer[count] = 0;

        nir25_frame_input_t input;
        nir25_frame_result_t result;
        if (!nir25_json_decode(buffer, &input))
            return 1;
        nir25_evaluate(session, &input, &result);
        if (!nir25_json_write(stdout, &result) || fflush(stdout))
            return 1;
    }
}

static bool clock_ns(uint64_t *ns)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        return false;
    *ns = (uint64_t)t.tv_sec*UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
    return true;
}

static bool benchmark_frame(nir25_session_t *session, nir25_frame_input_t *in)
{
    const nir25_calibration_t c = {
        1280, 720, 1920, 1080, 0,
        {800, 0, 640, 0, 800, 360, 0, 0, 1}, {0.02, -0.01, 0.001, 0, 0},
        {1200, 0, 960, 0, 1200, 540, 0, 0, 1}, {0.05, -0.02, 0, 0.001, 0},
        {1, 0, 0, 0, 1, 0, 0, 0, 1}, {-60, 0, 0},
        {0, 0, 0, 0, 0, 0.05, 0, -0.075, 0}
    };
    if (!nir25_configure(session, &c, true, 4, 0.25))
        return false;
    in->gate.min_confidence = 0.5;
    in->gate.spot_reff_mm = 5;
    in->gate.post_eval_delay_s = 0.002;
    in->gate.eyelid_clearance_mm = 2;
    in->gate.max_frame_age_us = 1000;
    in->gate.beam_direction_cam0[2] = 1;
    in->target_id = NIR25_TARGET_NECK_FRONT;
    const double neck[6][3] = {
        {0, 170, 580}, {0, 110, 560}, {35, 120, 565}, {-35, 120, 565},
        {55, 185, 585}, {-55, 185, 585}
    };
    in->gate.beam_origin_cam0_mm[1] = 140;
    in->cam0.width_px = c.w0;
    in->cam0.height_px = c.h0;
    in->cam1.width_px = c.w1;
    in->cam1.height_px = c.h1;
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        vec3 xyz;
        if (i < NIR25_SKULL_COUNT) {
            xyz = vec(nir25_skull_template[i]);
            xyz.y = -xyz.y;
            xyz.z = 500 - xyz.z;
        } else {
            xyz = vec(neck[i - NIR25_SKULL_COUNT]);
        }
        for (unsigned j = 0; j < 2; ++j) {
            double uv[2];
            if (!nir25_project(&c, j, xyz, uv))
                return false;
            nir25_observation_2d_t *o = j ? &in->cam1.points[i] : &in->cam0.points[i];
            o->u_px = uv[0];
            o->v_px = uv[1];
            o->confidence = 1;
            o->glare_weight = 1;
        }
    }
    return true;
}

static int benchmark(uint32_t iterations)
{
    nir25_session_t session;
    nir25_init(&session, NULL, NULL);
    nir25_frame_input_t in;
    memset(&in, 0, sizeof(in));
    if (!benchmark_frame(&session, &in))
        return 1;

    uint64_t total = 0, min = UINT64_MAX, max = 0;
    for (uint64_t i = 0; i < (uint64_t)iterations + 1; ++i) {
        in.frame_id = (uint32_t)i;
        in.cam0.timestamp_us = in.cam1.timestamp_us = i*1000;
        in.gate.eval_timestamp_us = i*1000 + 100;
        nir25_frame_result_t result;
        uint64_t start, end;
        if (!clock_ns(&start))
            return 1;
        nir25_evaluate(&session, &in, &result);
        if (!clock_ns(&end) || result.safety.cutoff_laser ||
            result.safety.skull_common_count != NIR25_SKULL_COUNT)
            return 1;
        for (unsigned j = NIR25_SKULL_COUNT; j < NIR25_POINT_COUNT; ++j)
            if (result.points[j].source != NIR25_SOURCE_TRIANGULATED)
                return 1;
        if (!i)
            continue;
        uint64_t elapsed = end - start;
        total += elapsed;
        if (elapsed < min)
            min = elapsed;
        if (elapsed > max)
            max = elapsed;
    }
    printf("{\"iterations\":%" PRIu32 ",\"mean_ns\":%.1f,\"min_ns\":%" PRIu64
           ",\"max_ns\":%" PRIu64 "}\n", iterations, (double)total/iterations, min, max);
    return 0;
}

static int usage(const char *program)
{
    fprintf(stderr, "Usage: %s [--calib file.dvsc] [--json | --binary]\n"
                    "       %s --bench iterations\n", program, program);
    return 2;
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    bool json = false, mode_set = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--calib") && i + 1 < argc && !path) {
            path = argv[++i];
        } else if ((!strcmp(argv[i], "--json") || !strcmp(argv[i], "--binary")) && !mode_set) {
            json = !strcmp(argv[i], "--json");
            mode_set = true;
        } else if (!strcmp(argv[i], "--bench") && argc == 3) {
            char *end;
            errno = 0;
            unsigned long count = strtoul(argv[2], &end, 10);
            if (errno || argv[2][0] < '0' || argv[2][0] > '9' ||
                *end || count == 0 || count > UINT32_MAX)
                return usage(argv[0]);
            return benchmark((uint32_t)count);
        } else {
            return usage(argv[0]);
        }
    }

    nir25_session_t session;
    nir25_calibration_t calibration;
    nir25_init(&session, NULL, NULL);
    /* Offline evaluator. Production drivers supply their own beam attestation
     * and enforce freshness against the local capture clock. */
    if (nir25_calibration_load(path, &calibration))
        (void)nir25_configure(&session, &calibration, true, 4, 0.25);
    else if (path)
        fputs("DVSC calibration failed validation\n", stderr);
    int status = json ? json_stream(&session) : binary_stream(&session);
    if (status) {
        nir25_fault(&session, NIR25_CUTOFF_INVALID_INPUT, 0);
        fputs("Stream failed; cutoff_laser=true\n", stderr);
    }
    return status;
}
