#include "nir25.h"

#include <float.h>
#include <stdio.h>
#include <string.h>

typedef char binary64_required[(sizeof(double) == 8 && DBL_MANT_DIG == 53 &&
                                 DBL_MAX_EXP == 1024) ? 1 : -1];

uint32_t nir25_crc32(const uint8_t *data, size_t size)
{
    static const uint32_t table[16] = {
        0, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4,
        0x4db26158, 0x5005713c, 0xedb88320, 0xf00f9344, 0xd6d6a3e8,
        0xcb61b38c, 0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c
    };
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        crc = (crc >> 4) ^ table[crc & 15];
        crc = (crc >> 4) ^ table[crc & 15];
    }
    return ~crc;
}

static uint64_t get_uint(const uint8_t **p, unsigned bytes)
{
    uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i)
        value |= (uint64_t)*(*p)++ << (8 * i);
    return value;
}

static double get_double(const uint8_t **p)
{
    uint64_t bits = get_uint(p, 8);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void put_uint(uint8_t **p, uint64_t value, unsigned bytes)
{
    for (unsigned i = 0; i < bytes; ++i) {
        *(*p)++ = (uint8_t)value;
        value >>= 8;
    }
}

static void put_double(uint8_t **p, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    put_uint(p, bits, 8);
}

static void put_vec(uint8_t **p, const double v[3])
{
    for (unsigned i = 0; i < 3; ++i)
        put_double(p, v[i]);
}

bool nir25_calibration_decode(const uint8_t *data, size_t size, nir25_calibration_t *out)
{
    if (!out)
        return false;
    memset(out, 0, sizeof(*out));
    if (!data || size != NIR25_DVSC_BYTES || memcmp(data, "DVSC", 4))
        return false;
    const uint8_t *p = data + 4;
    if (get_uint(&p, 4) != 1)
        return false;
    out->w0 = (uint32_t)get_uint(&p, 4);
    out->h0 = (uint32_t)get_uint(&p, 4);
    out->w1 = (uint32_t)get_uint(&p, 4);
    out->h1 = (uint32_t)get_uint(&p, 4);
    out->crc32 = (uint32_t)get_uint(&p, 4);
    if (nir25_crc32(p, size - 28) != out->crc32) {
        memset(out, 0, sizeof(*out));
        return false;
    }
    double *blocks[] = {out->K0, out->dist0, out->K1, out->dist1, out->R, out->T_mm, out->F};
    const unsigned counts[] = {9, 5, 9, 5, 9, 3, 9};
    for (unsigned b = 0; b < 7; ++b)
        for (unsigned i = 0; i < counts[b]; ++i)
            blocks[b][i] = get_double(&p);
    if (nir25_calibration_validate(out))
        return true;
    memset(out, 0, sizeof(*out));
    return false;
}

bool nir25_calibration_load(const char *path, nir25_calibration_t *out)
{
    if (!out)
        return false;
    memset(out, 0, sizeof(*out));
    FILE *file = path ? fopen(path, "rb") : NULL;
    if (!file)
        return false;
    uint8_t data[NIR25_DVSC_BYTES + 1];
    size_t size = fread(data, 1, sizeof(data), file);
    bool ok = !ferror(file);
    fclose(file);
    return ok && nir25_calibration_decode(data, size, out);
}

static void get_view(const uint8_t **p, nir25_view_observation_t *v)
{
    v->timestamp_us = get_uint(p, 8);
    v->width_px = (uint32_t)get_uint(p, 4);
    v->height_px = (uint32_t)get_uint(p, 4);
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        nir25_observation_2d_t *o = &v->points[i];
        o->u_px = get_double(p);
        o->v_px = get_double(p);
        o->confidence = get_double(p);
        o->glare_weight = get_double(p);
    }
}

bool nir25_input_header_valid(const uint8_t *record, size_t size)
{
    if (!record || size < NIR25_WIRE_HEADER_BYTES ||
        memcmp(record, NIR25_WIRE_MAGIC, 4))
        return false;
    const uint8_t *p = record + 4;
    return get_uint(&p, 4) == NIR25_CONTRACT_VERSION &&
           get_uint(&p, 4) == NIR25_FRAME_INPUT &&
           get_uint(&p, 4) == NIR25_WIRE_INPUT_BYTES;
}

bool nir25_decode_input(const uint8_t *record, size_t size, nir25_frame_input_t *out)
{
    if (!out || size != NIR25_INPUT_RECORD_BYTES || !nir25_input_header_valid(record, size))
        return false;
    const uint8_t *p = record + NIR25_WIRE_HEADER_BYTES - 4;
    uint32_t crc = (uint32_t)get_uint(&p, 4);
    if (crc != nir25_crc32(p, NIR25_WIRE_INPUT_BYTES))
        return false;
    out->frame_id = (uint32_t)get_uint(&p, 4);
    out->calibration_crc32 = (uint32_t)get_uint(&p, 4);
    out->target_id = *p++;
    get_view(&p, &out->cam0);
    get_view(&p, &out->cam1);
    nir25_gate_input_t *g = &out->gate;
    g->eval_timestamp_us = get_uint(&p, 8);
    g->max_pair_skew_us = get_uint(&p, 8);
    g->max_frame_age_us = get_uint(&p, 8);
    g->min_confidence = get_double(&p);
    g->spot_reff_mm = get_double(&p);
    g->head_speed_mm_s = get_double(&p);
    g->post_eval_delay_s = get_double(&p);
    g->eyelid_clearance_mm = get_double(&p);
    for (unsigned i = 0; i < 3; ++i)
        g->beam_origin_cam0_mm[i] = get_double(&p);
    for (unsigned i = 0; i < 3; ++i)
        g->beam_direction_cam0[i] = get_double(&p);
    return true;
}

void nir25_encode_result(const nir25_frame_result_t *result,
                         uint8_t record[NIR25_RESULT_RECORD_BYTES])
{
    uint8_t *p = record + NIR25_WIRE_HEADER_BYTES;
    put_uint(&p, result->frame_id, 4);
    put_uint(&p, result->target_id, 1);
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        put_vec(&p, result->points[i].xyz_cam0_mm);
        put_uint(&p, result->points[i].source, 1);
    }
    put_uint(&p, result->target.valid, 1);
    put_vec(&p, result->target.center_cam0_mm);
    put_vec(&p, result->target.normal_cam0);

    const nir25_safety_result_t *s = &result->safety;
    put_uint(&p, s->cutoff_laser, 1);
    put_uint(&p, s->cutoff_reasons, 4);
    put_uint(&p, s->guidance_flags, 4);
    put_uint(&p, s->skull_common_count, 1);
    put_uint(&p, s->reproj_valid, 1);
    put_double(&p, s->reproj_rmse_px);
    put_uint(&p, s->eye_spheres_valid, 1);
    put_vec(&p, s->left_eye_center_cam0_mm);
    put_vec(&p, s->right_eye_center_cam0_mm);
    put_double(&p, s->eye_safe_radius_mm);
    put_uint(&p, s->incidence_valid, 1);
    put_double(&p, s->incidence_deg);

    memcpy(record, NIR25_WIRE_MAGIC, 4);
    p = record + 4;
    put_uint(&p, NIR25_CONTRACT_VERSION, 4);
    put_uint(&p, NIR25_FRAME_RESULT, 4);
    put_uint(&p, NIR25_WIRE_RESULT_BYTES, 4);
    put_uint(&p, nir25_crc32(record + NIR25_WIRE_HEADER_BYTES, NIR25_WIRE_RESULT_BYTES), 4);
}

bool nir25_evaluate_record(nir25_session_t *session, const uint8_t *record, size_t size,
                           uint8_t encoded[NIR25_RESULT_RECORD_BYTES])
{
    nir25_frame_input_t input;
    if (!encoded || !nir25_decode_input(record, size, &input)) {
        nir25_fault(session, NIR25_CUTOFF_INVALID_INPUT, 0);
        return false;
    }
    nir25_frame_result_t result;
    nir25_evaluate(session, &input, &result);
    nir25_encode_result(&result, encoded);
    return true;
}
