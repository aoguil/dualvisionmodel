#define _POSIX_C_SOURCE 200809L
#include "geometry.h"
#include "json.h"

#include <ctype.h>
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

static bool take_json(const char **p, char token)
{
    while (json_space(**p))
        ++*p;
    if (**p != token)
        return false;
    ++*p;
    return true;
}

static bool json_string(const char **p, bool *is_points_key)
{
    if (!take_json(p, '"'))
        return false;
    const char *start = *p;
    while (**p != '"') {
        unsigned char c = (unsigned char)**p;
        if (c < 32)
            return false;
        ++*p;
        if (c == '\\') {
            if (**p == 'u') {
                ++*p;
                for (unsigned i = 0; i < 4; ++i) {
                    if (!isxdigit((unsigned char)**p))
                        return false;
                    ++*p;
                }
            } else if (**p && strchr("\"\\/bfnrt", **p)) {
                ++*p;
            } else {
                return false;
            }
        }
    }
    if (is_points_key)
        *is_points_key = *p - start == 9 && !memcmp(start, "points_mm", 9);
    ++*p;
    return true;
}

static bool decimal_digit(char c)
{
    return c >= '0' && c <= '9';
}

static bool template_number(const char **p, double *value, bool json)
{
    const char *start = *p;
    while (json ? json_space(*start) : isspace((unsigned char)*start))
        ++start;
    const char *q = start;
    if (json) {
        if (*q == '-')
            ++q;
        if (!decimal_digit(*q))
            return false;
        if (*q++ != '0')
            while (decimal_digit(*q))
                ++q;
        if (*q == '.') {
            if (!decimal_digit(*++q))
                return false;
            while (decimal_digit(*q))
                ++q;
        }
        if (*q == 'e' || *q == 'E') {
            ++q;
            if (*q == '+' || *q == '-')
                ++q;
            if (!decimal_digit(*q))
                return false;
            while (decimal_digit(*q))
                ++q;
        }
        if (!value) {
            *p = q;
            return true;
        }
    }
    char *end;
    *value = strtod(start, &end);
    if (end == start || !isfinite(*value) || (json && end != q) ||
        (!json && *end && !isspace((unsigned char)*end)))
        return false;
    *p = end;
    return true;
}

/* Enrollment files can carry metadata alongside points_mm. */
static bool skip_json_value(const char **p, unsigned depth)
{
    if (!depth)
        return false;
    while (json_space(**p))
        ++*p;
    char token = **p;
    if (token == '"')
        return json_string(p, NULL);
    if (token == '{' || token == '[') {
        ++*p;
        char close = token == '{' ? '}' : ']';
        if (take_json(p, close))
            return true;
        do {
            if (token == '{' && (!json_string(p, NULL) || !take_json(p, ':')))
                return false;
            if (!skip_json_value(p, depth - 1))
                return false;
        } while (take_json(p, ','));
        return take_json(p, close);
    }
    const char *literal = token == 't' ? "true" : token == 'f' ? "false" :
                          token == 'n' ? "null" : NULL;
    if (!literal)
        return template_number(p, NULL, true);
    size_t size = strlen(literal);
    if (strncmp(*p, literal, size))
        return false;
    *p += size;
    return true;
}

static bool parse_template_points(const char **p, double points[NIR25_SKULL_COUNT][3], bool json)
{
    if (json && !take_json(p, '['))
        return false;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (json && ((i && !take_json(p, ',')) || !take_json(p, '[')))
            return false;
        for (unsigned j = 0; j < 3; ++j)
            if ((json && j && !take_json(p, ',')) || !template_number(p, &points[i][j], json))
                return false;
        if (json && !take_json(p, ']'))
            return false;
    }
    return !json || take_json(p, ']');
}

static bool parse_template(const char *p, double points[NIR25_SKULL_COUNT][3])
{
    if (!take_json(&p, '{')) {
        if (!parse_template_points(&p, points, false))
            return false;
        while (isspace((unsigned char)*p))
            ++p;
        return !*p;
    }
    bool found = false;
    do {
        bool is_points_key;
        if (!json_string(&p, &is_points_key) || !take_json(&p, ':'))
            return false;
        if (is_points_key) {
            if (found || !parse_template_points(&p, points, true))
                return false;
            found = true;
        } else if (!skip_json_value(&p, 16)) {
            return false;
        }
    } while (take_json(&p, ','));
    if (!found || !take_json(&p, '}'))
        return false;
    while (json_space(*p))
        ++p;
    return !*p;
}

static bool load_template(nir25_session_t *session, const char *path)
{
    char buffer[32768];
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    size_t size = fread(buffer, 1, sizeof(buffer), file);
    bool complete = size < sizeof(buffer) && feof(file) && !ferror(file);
    if (fclose(file) || !complete || memchr(buffer, '\0', size))
        return false;
    buffer[size] = '\0';
    double points[NIR25_SKULL_COUNT][3];
    return parse_template(buffer, points) && nir25_session_set_template(session, points);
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
            xyz = vec(session->skull_template_mm[i]);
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

static int benchmark(nir25_session_t *session, uint32_t iterations)
{
    nir25_frame_input_t in;
    memset(&in, 0, sizeof(in));
    if (!benchmark_frame(session, &in))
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
        nir25_evaluate(session, &in, &result);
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
    fprintf(stderr, "Usage: %s [--calib file.dvsc] [--template path] [--json | --binary | --stream-bin]\n"
                    "       %s --bench iterations [--template path]\n"
                    "Template format: JSON points_mm (19 triples) or 57 whitespace-separated floats.\n",
            program, program);
    return 2;
}

int main(int argc, char **argv)
{
    const char *path = NULL, *template_path = NULL;
    bool json = false, mode_set = false;
    uint32_t iterations = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--calib") && i + 1 < argc && !path) {
            path = argv[++i];
        } else if (!strcmp(argv[i], "--template") && i + 1 < argc && !template_path) {
            template_path = argv[++i];
        } else if ((!strcmp(argv[i], "--json") || !strcmp(argv[i], "--binary") ||
                    !strcmp(argv[i], "--stream-bin")) && !mode_set) {
            json = !strcmp(argv[i], "--json");
            mode_set = true;
        } else if (!strcmp(argv[i], "--bench") && i + 1 < argc && !iterations) {
            const char *argument = argv[++i];
            char *end;
            errno = 0;
            unsigned long count = strtoul(argument, &end, 10);
            if (errno || !decimal_digit(*argument) ||
                *end || count == 0 || count > UINT32_MAX)
                return usage(argv[0]);
            iterations = (uint32_t)count;
        } else {
            return usage(argv[0]);
        }
    }

    if (iterations && (path || mode_set))
        return usage(argv[0]);
    nir25_session_t session;
    nir25_calibration_t calibration;
    nir25_init(&session, NULL, NULL);
    if (template_path && !load_template(&session, template_path)) {
        fprintf(stderr, "Skull template failed validation: %s\n", template_path);
        return 1;
    }
    if (iterations)
        return benchmark(&session, iterations);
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
