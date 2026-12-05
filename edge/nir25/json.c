#include "json.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef enum { U8, U32, U64, F64, OBJECT } field_kind;
typedef struct field {
    const char *name;
    size_t offset, size;
    unsigned count;
    field_kind kind;
    const struct field *children;
} field;

#define FIELD(type, name, kind) {#name, offsetof(type, name), 0, 0, kind, NULL}
#define CHILD(type, name, schema) {#name, offsetof(type, name), 0, 0, OBJECT, schema}
#define ARRAY(type, name, item, count, kind, schema) \
    {#name, offsetof(type, name), sizeof(item), count, kind, schema}
#define END {NULL, 0, 0, 0, U8, NULL}

static const field observations[] = {
    FIELD(nir25_observation_2d_t, u_px, F64), FIELD(nir25_observation_2d_t, v_px, F64),
    FIELD(nir25_observation_2d_t, confidence, F64),
    FIELD(nir25_observation_2d_t, glare_weight, F64), END
};
static const field views[] = {
    FIELD(nir25_view_observation_t, timestamp_us, U64),
    FIELD(nir25_view_observation_t, width_px, U32),
    FIELD(nir25_view_observation_t, height_px, U32),
    ARRAY(nir25_view_observation_t, points, nir25_observation_2d_t,
          NIR25_POINT_COUNT, OBJECT, observations), END
};
static const field gates[] = {
    FIELD(nir25_gate_input_t, eval_timestamp_us, U64),
    FIELD(nir25_gate_input_t, max_pair_skew_us, U64),
    FIELD(nir25_gate_input_t, max_frame_age_us, U64),
    FIELD(nir25_gate_input_t, min_confidence, F64),
    FIELD(nir25_gate_input_t, spot_reff_mm, F64),
    FIELD(nir25_gate_input_t, head_speed_mm_s, F64),
    FIELD(nir25_gate_input_t, post_eval_delay_s, F64),
    FIELD(nir25_gate_input_t, eyelid_clearance_mm, F64),
    ARRAY(nir25_gate_input_t, beam_origin_cam0_mm, double, 3, F64, NULL),
    ARRAY(nir25_gate_input_t, beam_direction_cam0, double, 3, F64, NULL), END
};
static const field inputs[] = {
    FIELD(nir25_frame_input_t, frame_id, U32), FIELD(nir25_frame_input_t, calibration_crc32, U32),
    FIELD(nir25_frame_input_t, target_id, U8), CHILD(nir25_frame_input_t, cam0, views),
    CHILD(nir25_frame_input_t, cam1, views), CHILD(nir25_frame_input_t, gate, gates), END
};
typedef struct envelope {
    uint32_t contract_version, message_kind;
    nir25_frame_input_t payload;
} envelope;
static const field messages[] = {
    FIELD(envelope, contract_version, U32), FIELD(envelope, message_kind, U32),
    CHILD(envelope, payload, inputs), END
};

static void skip_space(const char **p)
{
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n')
        ++*p;
}

static bool take(const char **p, char c)
{
    skip_space(p);
    if (**p != c)
        return false;
    ++*p;
    return true;
}

static bool digit(char c)
{
    return c >= '0' && c <= '9';
}

static int hex(char c)
{
    if (digit(c))
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

/* Only schema field names are allowed. Each is ASCII and contains no
 * punctuation, so only ASCII Unicode escapes can match a known field. */
static bool name(const char **p, char out[32])
{
    if (!take(p, '"'))
        return false;
    unsigned n = 0;
    while (**p && **p != '"') {
        unsigned c = (unsigned char)*(*p)++;
        if (c == '\\') {
            if (**p != 'u')
                return false;
            ++*p;
            c = 0;
            for (unsigned i = 0; i < 4; ++i) {
                int h = hex(**p);
                if (h < 0)
                    return false;
                c = c*16 + (unsigned)h;
                ++*p;
            }
        }
        if (n == 31 || c < 32 || c > 126)
            return false;
        out[n++] = (char)c;
    }
    out[n] = 0;
    return take(p, '"');
}

static bool number(const char **p, long double *value)
{
    skip_space(p);
    const char *q = *p;
    if (*q == '-')
        ++q;
    if (*q == '0')
        ++q;
    else {
        if (!digit(*q))
            return false;
        while (digit(*q))
            ++q;
    }
    if (*q == '.') {
        ++q;
        if (!digit(*q))
            return false;
        while (digit(*q))
            ++q;
    }
    if (*q == 'e' || *q == 'E') {
        ++q;
        if (*q == '-' || *q == '+')
            ++q;
        if (!digit(*q))
            return false;
        while (digit(*q))
            ++q;
    }
    char *end;
    *value = strtold(*p, &end);
    if (end != q || !isfinite(*value))
        return false;
    *p = q;
    return true;
}

static bool object(const char **p, unsigned char *out, const field *schema);

static bool scalar(const char **p, unsigned char *out, const field *f)
{
    if (f->kind == OBJECT)
        return object(p, out, f->children);
    long double value;
    if (!number(p, &value))
        return false;
    if (f->kind == F64) {
        double converted = (double)value;
        if (!isfinite(converted))
            return false;
        memcpy(out, &converted, sizeof(converted));
        return true;
    }

    if (value < 0 || floorl(value) != value)
        return false;
    if (f->kind == U8) {
        /* Use an out-of-range sentinel to preserve unknown-target diagnostics. */
        uint8_t converted = value > UINT8_MAX ? UINT8_MAX : (uint8_t)value;
        memcpy(out, &converted, sizeof(converted));
    } else if (f->kind == U32) {
        if (value > UINT32_MAX)
            return false;
        uint32_t converted = (uint32_t)value;
        memcpy(out, &converted, sizeof(converted));
    } else {
        uint64_t converted = value > NIR25_MAX_TIMESTAMP_US ?
                             NIR25_MAX_TIMESTAMP_US + 1 : (uint64_t)value;
        memcpy(out, &converted, sizeof(converted));
    }
    return true;
}

static bool field_value(const char **p, unsigned char *out, const field *f)
{
    if (!f->count)
        return scalar(p, out, f);
    if (!take(p, '['))
        return false;
    for (unsigned i = 0; i < f->count; ++i)
        if ((i && !take(p, ',')) || !scalar(p, out + i*f->size, f))
            return false;
    return take(p, ']');
}

static bool object(const char **p, unsigned char *out, const field *schema)
{
    if (!take(p, '{'))
        return false;
    unsigned count = 0;
    while (schema[count].name)
        ++count;
    uint32_t seen = 0;
    for (unsigned i = 0; i < count; ++i) {
        char key[32];
        if ((i && !take(p, ',')) || !name(p, key) || !take(p, ':'))
            return false;
        unsigned j = 0;
        while (j < count && strcmp(schema[j].name, key))
            ++j;
        if (j == count || (seen & (UINT32_C(1) << j)) ||
            !field_value(p, out + schema[j].offset, &schema[j]))
            return false;
        seen |= UINT32_C(1) << j;
    }
    return take(p, '}');
}

bool nir25_json_decode(const char *json, nir25_frame_input_t *out)
{
    envelope msg;
    memset(&msg, 0, sizeof(msg));
    if (!object(&json, (unsigned char *)&msg, messages))
        return false;
    skip_space(&json);
    if (*json || msg.contract_version != NIR25_CONTRACT_VERSION ||
        msg.message_kind != NIR25_FRAME_INPUT)
        return false;
    *out = msg.payload;
    return true;
}

static const char *boolean(bool value)
{
    return value ? "true" : "false";
}

static void write_vec(FILE *file, const double v[3])
{
    fprintf(file, "[%.17g,%.17g,%.17g]", v[0], v[1], v[2]);
}

bool nir25_json_write(FILE *file, const nir25_frame_result_t *r)
{
    fprintf(file, "{\"contract_version\":%u,\"message_kind\":%u,\"payload\":"
                  "{\"frame_id\":%" PRIu32 ",\"target_id\":%u,\"points\":[",
            NIR25_CONTRACT_VERSION, (unsigned)NIR25_FRAME_RESULT, r->frame_id, (unsigned)r->target_id);
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        fprintf(file, "%s{\"xyz_cam0_mm\":", i ? "," : "");
        write_vec(file, r->points[i].xyz_cam0_mm);
        fprintf(file, ",\"source\":%u}", (unsigned)r->points[i].source);
    }

    fprintf(file, "],\"target\":{\"valid\":%s,\"center_cam0_mm\":", boolean(r->target.valid));
    write_vec(file, r->target.center_cam0_mm);
    fputs(",\"normal_cam0\":", file);
    write_vec(file, r->target.normal_cam0);
    const nir25_safety_result_t *s = &r->safety;
    fprintf(file, "},\"safety\":{\"cutoff_laser\":%s,\"cutoff_reasons\":%" PRIu32
                  ",\"guidance_flags\":%" PRIu32 ",\"skull_common_count\":%u,\"reproj_valid\":%s"
                  ",\"reproj_rmse_px\":%.17g,\"eye_spheres_valid\":%s,\"left_eye_center_cam0_mm\":",
            boolean(s->cutoff_laser), s->cutoff_reasons, s->guidance_flags,
            (unsigned)s->skull_common_count, boolean(s->reproj_valid), s->reproj_rmse_px,
            boolean(s->eye_spheres_valid));
    write_vec(file, s->left_eye_center_cam0_mm);
    fputs(",\"right_eye_center_cam0_mm\":", file);
    write_vec(file, s->right_eye_center_cam0_mm);
    return fprintf(file, ",\"eye_safe_radius_mm\":%.17g,\"incidence_valid\":%s,"
                         "\"incidence_deg\":%.17g}}}\n",
                   s->eye_safe_radius_mm, boolean(s->incidence_valid), s->incidence_deg) >= 0 &&
           !ferror(file);
}
