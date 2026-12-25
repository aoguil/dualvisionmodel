#include "detector_ops.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

void dv_raw10_build_fp16_norm_lut(uint16_t lut[256]) {
    for (unsigned i = 0; i < 256; ++i) {
        float v = (float)i / 127.5f - 1.0f;
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        /* All 256 values are normal in binary16. Keep 10 fraction bits,
         * round discarded bits to nearest even, and allow exponent carry. */
        unsigned magnitude = ((bits & 0x7fffffffu) - (112u << 23));
        magnitude = (magnitude + 0xfffu + ((magnitude >> 13) & 1u)) >> 13;
        lut[i] = (uint16_t)(((bits >> 16) & 0x8000u) | magnitude);
    }
}

static bool valid_raw(const dv_raw10_view_t *raw) {
    if (!raw || !raw->data || raw->width <= 0 || raw->height <= 0 ||
        raw->stride <= 0 || (unsigned)raw->bayer_phase > DV_BAYER_GR10)
        return false;
    if (raw->raw_bits && raw->raw_bits != 10 && raw->raw_bits != 12) return false;
    size_t row_bytes = raw->raw_bits == 12 ? (size_t)raw->width * 2u :
                       ((size_t)raw->width + 3u) / 4u * 5u;
    return row_bytes <= (size_t)raw->stride && row_bytes <= raw->data_bytes &&
           (size_t)(raw->height - 1) <= (raw->data_bytes - row_bytes) / (size_t)raw->stride;
}

static bool valid_output(int w, int h, const uint8_t *dst) {
    return dst && w > 0 && h > 0 && SIZE_MAX / 3 / (size_t)w >= (size_t)h;
}

/* Rockchip RKCIF compact RAW10 packs 4 10-bit pixels into 5 bytes (LE40):
 * bits [0..9]=p0, [10..19]=p1, [20..29]=p2, [30..39]=p3. Match rv1126b_live_stream.c. */
static int raw_pixel(const dv_raw10_view_t *raw, const uint8_t *row, int x) {
    if (raw->raw_bits == 12) {
        const uint8_t *p = row + (size_t)x * 2u;
        return ((p[0] | (p[1] << 8)) >> 4) & 255;
    }
    const uint8_t *g = row + (size_t)(x >> 2) * 5u;
    unsigned v10;
    switch (x & 3) {
        case 0: v10 = (unsigned)g[0] | (((unsigned)g[1] & 0x03u) << 8); break;
        case 1: v10 = ((unsigned)g[1] >> 2) | (((unsigned)g[2] & 0x0fu) << 6); break;
        case 2: v10 = ((unsigned)g[2] >> 4) | (((unsigned)g[3] & 0x3fu) << 4); break;
        default: v10 = ((unsigned)g[3] >> 6) | ((unsigned)g[4] << 2); break;
    }
    return (int)(v10 >> 2);
}

/* Reflect the one-pixel Bayer stencil at sensor edges to preserve phase. */
static int neighbor(int x, int extent) {
    if (extent == 1)
        return 0;
    if (x < 0)
        return 1;
    return x < extent ? x : extent - 2;
}

static void bayer_rgb(const dv_raw10_view_t *raw, int x, int y, uint8_t dst[3]) {
    static const uint8_t red_parity[] = {0, 3, 2, 1};
    if (raw->flip_180) {
        x = raw->width - 1 - x;
        y = raw->height - 1 - y;
    }
    const uint8_t *row = raw->data + (size_t)y * raw->stride;
    int center = raw_pixel(raw, row, x);
    if (raw->width == 1 || raw->height == 1) {
        dst[0] = dst[1] = dst[2] = (uint8_t)center;
        return;
    }
    int xl = neighbor(x - 1, raw->width), xr = neighbor(x + 1, raw->width);
    int yt = neighbor(y - 1, raw->height), yb = neighbor(y + 1, raw->height);
    const uint8_t *top = raw->data + (size_t)yt * raw->stride;
    const uint8_t *bottom = raw->data + (size_t)yb * raw->stride;
    int horizontal = raw_pixel(raw, row, xl) + raw_pixel(raw, row, xr);
    int vertical = raw_pixel(raw, top, x) + raw_pixel(raw, bottom, x);
    int phase = (((y & 1) << 1) | (x & 1)) ^ red_parity[raw->bayer_phase];
    if (phase == 0 || phase == 3) {
        int diagonal = raw_pixel(raw, top, xl) + raw_pixel(raw, top, xr) +
                       raw_pixel(raw, bottom, xl) + raw_pixel(raw, bottom, xr);
        int channel = phase == 0 ? 0 : 2;
        dst[channel] = (uint8_t)center;
        dst[1] = (uint8_t)((horizontal + vertical + 2) / 4);
        dst[2 - channel] = (uint8_t)((diagonal + 2) / 4);
    } else {
        dst[0] = (uint8_t)(((phase == 1 ? horizontal : vertical) + 1) / 2);
        dst[1] = (uint8_t)center;
        dst[2] = (uint8_t)(((phase == 1 ? vertical : horizontal) + 1) / 2);
    }
}

static void sample(const dv_raw10_view_t *raw, double x, double y, bool gray, uint8_t dst[3]) {
    if (x <= -1 || y <= -1 || x >= raw->width || y >= raw->height) {
        dst[0] = dst[1] = dst[2] = 128;
        return;
    }
    int ix = (int)floor(x), iy = (int)floor(y);
    double fx = x - ix, fy = y - iy;
    uint8_t pixels[4][3] = {{128, 128, 128}, {128, 128, 128},
                            {128, 128, 128}, {128, 128, 128}};
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i)
            if ((unsigned)(ix + i) < (unsigned)raw->width &&
                (unsigned)(iy + j) < (unsigned)raw->height)
                bayer_rgb(raw, ix + i, iy + j, pixels[2*j + i]);
    if (gray) {
        for (int i = 0; i < 4; ++i) {
            const uint8_t *p = pixels[i];
            unsigned luma = (9798u * p[0] + 19235u * p[1] + 3735u * p[2] + 16384u) >> 15;
            memset(pixels[i], (int)luma, 3);
        }
    }
    for (int c = 0; c < (gray ? 1 : 3); ++c) {
        double a = pixels[0][c] * (1 - fx) + pixels[1][c] * fx;
        double b = pixels[2][c] * (1 - fx) + pixels[3][c] * fx;
        dst[c] = (uint8_t)(a * (1 - fy) + b * fy + 0.5);
    }
    if (gray)
        dst[1] = dst[2] = dst[0];
}

/* Fast LE40 2x2 Bayer superpixel + auto-gain/AWB/gamma-2.2 tone LUT for real
 * RV1126B camera frames (width >= 640, height >= 480). Matches rv1126b_live_stream.c.
 * Eliminates 36x Bayer stencil overhead in full-res RAW10 downsampling and rotated ROIs. */
#if defined(__GNUC__) || defined(__clang__)
#define DV_ALWAYS_INLINE static inline __attribute__((always_inline))
#define DV_NOINLINE __attribute__((noinline))
#else
#define DV_ALWAYS_INLINE static inline
#define DV_NOINLINE
#endif

static inline bool bayer_row_swap(int phase) {
    return phase == DV_BAYER_GB10 || phase == DV_BAYER_GR10;
}

static inline bool bayer_rb_swap(int phase) {
    return phase == DV_BAYER_BG10 || phase == DV_BAYER_GR10;
}

DV_ALWAYS_INLINE unsigned bayer_pair_u12_to10(const uint8_t *row, int sx_even) {
    const uint8_t *p = row + (size_t)sx_even * 2u;
    unsigned p0 = p[0] | (p[1] << 8), p1 = p[2] | (p[3] << 8);
    return ((p0 >> 2) & 1023u) | (((p1 >> 2) & 1023u) << 10);
}

/* Packed pairs start at bit 0 or 4. For LE16 pairs use the byte offset
 * and a distinct tag so all kernels can share the same interpolation. */
enum { PAIR_U12 = 8 };
DV_ALWAYS_INLINE unsigned bayer_pair_off(const uint8_t *row, size_t off, unsigned sh) {
    if (sh == PAIR_U12) return bayer_pair_u12_to10(row + off, 0);
    const uint8_t *p = row + off;
    unsigned v24 = (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16);
    return v24 >> sh;
}

DV_ALWAYS_INLINE unsigned bayer_pair(const dv_raw10_view_t *raw, const uint8_t *row, int sx_even) {
    if (raw->raw_bits == 12) return bayer_pair_u12_to10(row, sx_even);
    const unsigned half_pair = (unsigned)(sx_even & 2);
    const size_t off = (size_t)(sx_even >> 2) * 5u + (size_t)half_pair;
    return bayer_pair_off(row, off, half_pair << 1);
}

/* After row_swap (GB10/GR10 swap r0<->r1), all 4 Bayer phases reduce to two
 * canonical layouts: RG10-like (rb_swap=false: R=q00, B=q11) and BG10-like
 * (rb_swap=true: R=q11, B=q00), both with G=(q01 + q10) >> 1. */
DV_ALWAYS_INLINE void bayer_canon_rgb10(bool rb_swap, unsigned top, unsigned bot,
                                        unsigned *out_r, unsigned *out_g, unsigned *out_b) {
    unsigned q00 = top & 1023u, q01 = (top >> 10) & 1023u;
    unsigned q10 = bot & 1023u, q11 = (bot >> 10) & 1023u;
    *out_g = (q01 + q10) >> 1;
    if (rb_swap) {
        *out_r = q11;
        *out_b = q00;
    } else {
        *out_r = q00;
        *out_b = q11;
    }
}

typedef struct {
    int width, height;
    int stride, raw_bits;
    int phase;
    int flip_180;
    uint32_t seq;                  /* last frame served to any consumer */
    uint64_t timestamp;
    const uint8_t *data;
    double gain, balance[3];       /* smoothed tone parameters, updated per frame */
    uint8_t lut[3][1024];          /* cached tone table */
    bool lut_valid;                /* lut[] corresponds to lut_gain/lut_balance */
    unsigned frames_since_build;   /* new frames served since the last rebuild */
    double lut_gain, lut_balance[3];
} sensor_tone_t;

static pthread_mutex_t tone_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t gamma_once = PTHREAD_ONCE_INIT;
static uint8_t gamma_lut[1024];
static sensor_tone_t tone_slots[8];

/* One-time normalized linear -> gamma-1/2.2 table. Rebuilding the per-channel
 * tone LUT then needs zero pow() calls, which is what keeps the live ROI crop
 * path below 4 ms on the Cortex-A53. */
static void init_gamma_lut(void) {
    for (unsigned i = 0; i < 1024; ++i)
        gamma_lut[i] = (uint8_t)(pow((double)i / 1023.0, 1.0 / 2.2) * 255.0 + 0.5);
}

static bool tone_changed(double now, double built) {
    double scale = fabs(built) > 1e-9 ? fabs(built) : 1.0;
    return fabs(now - built) > 0.01 * scale;
}

static sensor_tone_t *sensor_tone_slot(const dv_raw10_view_t *raw) {
    const int flip = raw->flip_180 ? 1 : 0;
    sensor_tone_t *oldest = &tone_slots[0];
    for (unsigned i = 0; i < sizeof(tone_slots) / sizeof(tone_slots[0]); ++i) {
        sensor_tone_t *slot = &tone_slots[i];
        if (slot->width == raw->width && slot->height == raw->height &&
            slot->raw_bits == raw->raw_bits && slot->stride == raw->stride && slot->phase == raw->bayer_phase &&
            slot->flip_180 == flip)
            return slot;
        if (slot->width == 0 || (oldest->width && slot->timestamp < oldest->timestamp))
            oldest = slot;
    }
    *oldest = (sensor_tone_t){
        .width = raw->width,
        .height = raw->height,
        .stride = raw->stride, .raw_bits = raw->raw_bits,
        .phase = raw->bayer_phase,
        .flip_180 = flip,
    };
    return oldest;
}

static void build_sensor_tone_lut(const dv_raw10_view_t *raw, uint8_t lut[3][1024]) {
    pthread_mutex_lock(&tone_lock);
    sensor_tone_t *tone = sensor_tone_slot(raw);
    /* Detector input, mesh crop and preview can all consume the same frame. */
    if (raw->seq > 1 && tone->data == raw->data && tone->seq == raw->seq &&
        tone->timestamp == raw->timestamp_us && tone->lut_valid) {
        memcpy(lut, tone->lut, sizeof(tone->lut));
        pthread_mutex_unlock(&tone_lock);
        return;
    }
    const bool smooth = tone->data && raw->seq > 1;
    const int bl = raw->raw_bits == 12 ? 48 : 64;
    const int max_x = (raw->width - 2) & ~1;
    const int max_y = (raw->height - 2) & ~1;
    int step_x = (max_x / 32) & ~1;
    int step_y = (max_y / 24) & ~1;
    if (step_x < 2) step_x = 2;
    if (step_y < 2) step_y = 2;

    const bool row_swap = bayer_row_swap(raw->bayer_phase);
    const bool rb_swap = bayer_rb_swap(raw->bayer_phase);
    const size_t stride = (size_t)raw->stride;
    const uint8_t *data_a = row_swap ? raw->data + stride : raw->data;
    const ptrdiff_t row_delta = row_swap ? -(ptrdiff_t)stride : (ptrdiff_t)stride;

    unsigned sums[3] = {0, 0, 0}, samples = 0, histogram[64] = {0};
    for (int y = 0; y <= max_y; y += step_y) {
        const uint8_t *ra = data_a + (size_t)y * stride;
        const uint8_t *rb = ra + row_delta;
        for (int x = 0; x <= max_x; x += step_x) {
            unsigned top = bayer_pair(raw, ra, x);
            unsigned bot = bayer_pair(raw, rb, x);
            unsigned c0 = top & 1023u;
            unsigned c1 = (((top >> 10) & 1023u) + (bot & 1023u)) >> 1;
            unsigned c2 = (bot >> 10) & 1023u;
            unsigned bright = c0 > c1 ? c0 : c1;
            if (c2 > bright) bright = c2;
            ++histogram[bright >> 4];
            if (c0 > (unsigned)bl) sums[0] += c0 - (unsigned)bl;
            if (c1 > (unsigned)bl) sums[1] += c1 - (unsigned)bl;
            if (c2 > (unsigned)bl) sums[2] += c2 - (unsigned)bl;
            ++samples;
        }
    }
    if (rb_swap) {
        unsigned tmp = sums[0];
        sums[0] = sums[2];
        sums[2] = tmp;
    }
    unsigned rank = samples - samples / 50; /* ceil(0.98 * samples) */
    unsigned bin = 0;
    while (rank > histogram[bin])
        rank -= histogram[bin++];
    unsigned peak = bin * 16 + 8;
    double gain = fmin(5.5, fmax(1.0, 900.0 / (double)(peak > (unsigned)bl ? (peak - (unsigned)bl) : 1u)));
    tone->gain = smooth ? 0.85 * tone->gain + 0.15 * gain : gain;
    double mean = (double)(sums[0] + sums[1] + sums[2]) / 3.0;
    for (int ch = 0; ch < 3; ++ch) {
        double balance = fmin(2.0, fmax(0.5, (mean + (double)samples) / ((double)sums[ch] + (double)samples)));
        tone->balance[ch] = smooth ? 0.85 * tone->balance[ch] + 0.15 * balance : balance;
    }
    /* The 3 x 1024 pow() table was the ROI-crop hot spot: rebuild the cached
     * LUT only every 6th frame, on stream/format restarts, or as soon as the
     * smoothed gain/balance actually drifts by more than 1%. */
    ++tone->frames_since_build;
    bool rebuild = !tone->lut_valid || raw->seq <= 1 || tone->frames_since_build >= 6;
    for (int ch = 0; ch < 3 && !rebuild; ++ch)
        rebuild = tone_changed(tone->gain, tone->lut_gain) ||
                  tone_changed(tone->balance[ch], tone->lut_balance[ch]);
    if (rebuild) {
        pthread_once(&gamma_once, init_gamma_lut);
        for (int ch = 0; ch < 3; ++ch) {
            double scale = tone->gain * tone->balance[ch] / 959.0;
            for (int i = 0; i < 1024; ++i) {
                if (i <= bl) {
                    lut[ch][i] = 0;
                } else {
                    double v = (double)(i - bl) * scale;
                    if (v >= 1.0) {
                        lut[ch][i] = 255;
                    } else {
                        lut[ch][i] = gamma_lut[(unsigned)(v * 1023.0 + 0.5)];
                    }
                }
            }
        }
        memcpy(tone->lut, lut, sizeof(tone->lut));
        tone->lut_gain = tone->gain;
        for (int ch = 0; ch < 3; ++ch)
            tone->lut_balance[ch] = tone->balance[ch];
        tone->lut_valid = true;
        tone->frames_since_build = 0;
    } else {
        memcpy(lut, tone->lut, sizeof(tone->lut));
    }
    tone->seq = raw->seq;
    tone->timestamp = raw->timestamp_us;
    tone->data = raw->data;
    pthread_mutex_unlock(&tone_lock);
}

static bool use_fast_sensor_path(const dv_raw10_view_t *raw) {
    return raw->width >= 640 && raw->height >= 480;
}

DV_ALWAYS_INLINE void resize_row_color_canon(bool rb_swap, const uint8_t *ra,
                                             const uint8_t *rb, const uint32_t *col_spec,
                                             int tile_w, const uint8_t lut[3][1024],
                                             uint8_t *out_row) {
    const uint8_t *lut0 = lut[0], *lut1 = lut[1], *lut2 = lut[2];
    for (int i = 0; i < tile_w; ++i) {
        uint32_t spec = col_spec[i];
        size_t off = (size_t)(spec >> 2);
        unsigned sh = (spec & 3u) << 2;
        unsigned top = bayer_pair_off(ra, off, sh);
        unsigned bot = bayer_pair_off(rb, off, sh);
        unsigned r10, g10, b10;
        bayer_canon_rgb10(rb_swap, top, bot, &r10, &g10, &b10);
        out_row[0] = lut0[r10];
        out_row[1] = lut1[g10];
        out_row[2] = lut2[b10];
        out_row += 3;
    }
}

static DV_NOINLINE void resize_row_color_rg(const uint8_t *ra, const uint8_t *rb,
                                            const uint32_t *col_spec, int tile_w,
                                            const uint8_t lut[3][1024], uint8_t *out_row) {
    resize_row_color_canon(false, ra, rb, col_spec, tile_w, lut, out_row);
}

static DV_NOINLINE void resize_row_color_bg(const uint8_t *ra, const uint8_t *rb,
                                            const uint32_t *col_spec, int tile_w,
                                            const uint8_t lut[3][1024], uint8_t *out_row) {
    resize_row_color_canon(true, ra, rb, col_spec, tile_w, lut, out_row);
}

static DV_NOINLINE void resize_row_gray(const uint8_t *ra, const uint8_t *rb,
                                        const uint32_t *col_spec, int tile_w,
                                        const uint8_t *lut_q00, const uint8_t *lut1,
                                        const uint8_t *lut_q11, unsigned c00, unsigned c11,
                                        uint8_t *out_row) {
    for (int i = 0; i < tile_w; ++i) {
        uint32_t spec = col_spec[i];
        size_t off = (size_t)(spec >> 2);
        unsigned sh = (spec & 3u) << 2;
        unsigned top = bayer_pair_off(ra, off, sh);
        unsigned bot = bayer_pair_off(rb, off, sh);
        unsigned q00 = top & 1023u;
        unsigned g10 = (((top >> 10) & 1023u) + (bot & 1023u)) >> 1;
        unsigned q11 = (bot >> 10) & 1023u;
        uint8_t Y = (uint8_t)((c00 * lut_q00[q00] + 150u * lut1[g10] + c11 * lut_q11[q11]) >> 8);
        out_row[0] = Y;
        out_row[1] = Y;
        out_row[2] = Y;
        out_row += 3;
    }
}

static DV_NOINLINE void resize_raw_fast(const dv_raw10_view_t *raw, int w, int h, int stride_px,
                                        bool gray, uint8_t *dst) {
    enum { COL_TILE = 1024 };
    uint8_t lut[3][1024];
    uint32_t col_spec[COL_TILE];
    build_sensor_tone_lut(raw, lut);

    const int max_sx = (raw->width - 2) & ~1;
    const int max_sy = (raw->height - 2) & ~1;
    const uint64_t step_x = ((uint64_t)(unsigned)raw->width << 16) / (unsigned)w;
    const uint64_t step_y = ((uint64_t)(unsigned)raw->height << 16) / (unsigned)h;
    const bool flip = raw->flip_180 != 0;
    const bool row_swap = bayer_row_swap(raw->bayer_phase);
    const bool rb_swap = bayer_rb_swap(raw->bayer_phase);
    const size_t stride = (size_t)raw->stride;
    const uint8_t *data_a = row_swap ? raw->data + stride : raw->data;
    const ptrdiff_t row_delta = row_swap ? -(ptrdiff_t)stride : (ptrdiff_t)stride;
    const uint8_t *lut_q00 = rb_swap ? lut[2] : lut[0];
    const uint8_t *lut_q11 = rb_swap ? lut[0] : lut[2];
    const unsigned c00 = rb_swap ? 29u : 77u;
    const unsigned c11 = rb_swap ? 77u : 29u;

    for (int x0 = 0; x0 < w; x0 += COL_TILE) {
        int tile_w = w - x0;
        if (tile_w > COL_TILE)
            tile_w = COL_TILE;
        for (int i = 0; i < tile_w; ++i) {
            int sx = (int)(((uint64_t)(unsigned)(x0 + i) * step_x + (step_x >> 1)) >> 16);
            if (flip)
                sx = raw->width - 1 - sx;
            if (sx < 0)
                sx = 0;
            if (sx > max_sx)
                sx = max_sx;
            sx &= ~1;
            unsigned half_pair = (unsigned)(sx & 2);
            size_t off = (size_t)(sx >> 2) * 5u + (size_t)half_pair;
            col_spec[i] = raw->raw_bits == 12 ? ((uint32_t)sx << 3) | 2u :
                          (uint32_t)((off << 2) | (size_t)(half_pair >> 1));
        }

        for (int y = 0; y < h; ++y) {
            int sy = (int)(((uint64_t)(unsigned)y * step_y + (step_y >> 1)) >> 16);
            if (flip)
                sy = raw->height - 1 - sy;
            if (sy < 0)
                sy = 0;
            if (sy > max_sy)
                sy = max_sy;
            sy &= ~1;
            const uint8_t *ra = data_a + (size_t)sy * stride;
            const uint8_t *rb = ra + row_delta;
            uint8_t *out_row = dst + ((size_t)y * (size_t)stride_px + (size_t)x0) * 3u;
            if (gray) {
                resize_row_gray(ra, rb, col_spec, tile_w, lut_q00, lut[1], lut_q11,
                                c00, c11, out_row);
            } else if (rb_swap) {
                resize_row_color_bg(ra, rb, col_spec, tile_w, lut, out_row);
            } else {
                resize_row_color_rg(ra, rb, col_spec, tile_w, lut, out_row);
            }
        }
    }
}

static void resize_raw(const dv_raw10_view_t *raw, int w, int h, int stride,
                       bool gray, uint8_t *dst) {
    if (use_fast_sensor_path(raw)) {
        resize_raw_fast(raw, w, h, stride, gray, dst);
        return;
    }
    double sx = (double)raw->width / w, sy = (double)raw->height / h;
    for (int y = 0; y < h; ++y) {
        double v = fmin(raw->height - 1, fmax(0, (y + 0.5) * sy - 0.5));
        uint8_t *row = dst + (size_t)y * (size_t)stride * 3;
        for (int x = 0; x < w; ++x) {
            double u = fmin(raw->width - 1, fmax(0, (x + 0.5) * sx - 0.5));
            sample(raw, u, v, gray, row + (size_t)x * 3);
        }
    }
}

int dv_raw10_extract_gray_letterbox(const dv_raw10_view_t *raw, int dst_size,
                                    uint8_t pad_val, uint8_t *dst_rgb_hwc,
                                    float *out_scale, int *out_dx, int *out_dy) {
    if (!valid_raw(raw) || !valid_output(dst_size, dst_size, dst_rgb_hwc) ||
        !out_scale || !out_dx || !out_dy)
        return -1;
    double scale = fmin((double)dst_size / raw->width, (double)dst_size / raw->height);
    int w = (int)(raw->width * scale), h = (int)(raw->height * scale);
    if (!w || !h)
        return -1;
    int dx = (dst_size - w) / 2, dy = (dst_size - h) / 2;
    memset(dst_rgb_hwc, pad_val, (size_t)dst_size * (size_t)dst_size * 3);
    resize_raw(raw, w, h, dst_size, true, dst_rgb_hwc + ((size_t)dy * dst_size + dx) * 3);
    *out_scale = (float)scale;
    *out_dx = dx;
    *out_dy = dy;
    return 0;
}

DV_ALWAYS_INLINE void roi_bilinear_4tap_off(bool rb_swap,
                                            const uint8_t *top_a, const uint8_t *top_b,
                                            const uint8_t *bot_a, const uint8_t *bot_b,
                                            size_t off0, unsigned sh0, size_t off1, unsigned sh1,
                                            unsigned wx, unsigned wy,
                                            const uint8_t *lut0, const uint8_t *lut1,
                                            const uint8_t *lut2, uint8_t out_row[3]) {
    unsigned tlr, tlg, tlb, trr, trg, trb, blr, blg, blb, brr, brg, brb;
    bayer_canon_rgb10(rb_swap, bayer_pair_off(top_a, off0, sh0),
                      bayer_pair_off(top_b, off0, sh0), &tlr, &tlg, &tlb);
    bayer_canon_rgb10(rb_swap, bayer_pair_off(top_a, off1, sh1),
                      bayer_pair_off(top_b, off1, sh1), &trr, &trg, &trb);
    bayer_canon_rgb10(rb_swap, bayer_pair_off(bot_a, off0, sh0),
                      bayer_pair_off(bot_b, off0, sh0), &blr, &blg, &blb);
    bayer_canon_rgb10(rb_swap, bayer_pair_off(bot_a, off1, sh1),
                      bayer_pair_off(bot_b, off1, sh1), &brr, &brg, &brb);
    const unsigned iwx = 256u - wx;
    const unsigned iwy = 256u - wy;
    unsigned a0 = lut0[tlr] * iwx + lut0[trr] * wx;
    unsigned b0 = lut0[blr] * iwx + lut0[brr] * wx;
    out_row[0] = (uint8_t)((a0 * iwy + b0 * wy + 32768u) >> 16);
    unsigned a1 = lut1[tlg] * iwx + lut1[trg] * wx;
    unsigned b1 = lut1[blg] * iwx + lut1[brg] * wx;
    out_row[1] = (uint8_t)((a1 * iwy + b1 * wy + 32768u) >> 16);
    unsigned a2 = lut2[tlb] * iwx + lut2[trb] * wx;
    unsigned b2 = lut2[blb] * iwx + lut2[brb] * wx;
    out_row[2] = (uint8_t)((a2 * iwy + b2 * wy + 32768u) >> 16);
}

/* Large-ROI nearest-superpixel interior row kernel: 1 superpixel load/px,
 * zero phase switch, +1.0 px (+0.5 superpixel) rounding pre-added to fx/fy. */
DV_ALWAYS_INLINE void roi_row_nearest_canon(bool u12, bool rb_swap,
                                            const uint8_t *data_a, size_t stride,
                                            ptrdiff_t row_delta,
                                            int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                            int dst_size, const uint8_t lut[3][1024],
                                            uint8_t *out_row) {
    const uint8_t *lut0 = lut[0], *lut1 = lut[1], *lut2 = lut[2];
    fx += (1 << 16);
    fy += (1 << 16);
    int prev_sy0 = (fy >> 16) & ~1;
    const uint8_t *ra = data_a + (size_t)prev_sy0 * stride;
    const uint8_t *rb = ra + row_delta;
    for (int x = 0; x < dst_size; ++x, fx += dfx, fy += dfy) {
        int sy0 = (fy >> 16) & ~1;
        if (sy0 != prev_sy0) {
            ra = data_a + (size_t)sy0 * stride;
            rb = ra + row_delta;
            prev_sy0 = sy0;
        }
        unsigned half_pair = ((unsigned)fx >> 16) & 2u;
        size_t off = (size_t)((unsigned)fx >> 18) * 5u + (size_t)half_pair;
        unsigned sh = half_pair << 1;
        if (u12) {
            off = (size_t)((fx >> 16) & ~1) * 2u;
            sh = PAIR_U12;
        }
        unsigned r10, g10, b10;
        bayer_canon_rgb10(rb_swap, bayer_pair_off(ra, off, sh),
                          bayer_pair_off(rb, off, sh), &r10, &g10, &b10);
        out_row[0] = lut0[r10];
        out_row[1] = lut1[g10];
        out_row[2] = lut2[b10];
        out_row += 3;
    }
}

static DV_NOINLINE void roi_row_nearest_rg(bool u12, const uint8_t *data_a, size_t stride,
                                           ptrdiff_t row_delta,
                                           int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                           int dst_size, const uint8_t lut[3][1024],
                                           uint8_t *out_row) {
    roi_row_nearest_canon(u12, false, data_a, stride, row_delta, fx, fy, dfx, dfy,
                          dst_size, lut, out_row);
}

static DV_NOINLINE void roi_row_nearest_bg(bool u12, const uint8_t *data_a, size_t stride,
                                           ptrdiff_t row_delta,
                                           int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                           int dst_size, const uint8_t lut[3][1024],
                                           uint8_t *out_row) {
    roi_row_nearest_canon(u12, true, data_a, stride, row_delta, fx, fy, dfx, dfy,
                          dst_size, lut, out_row);
}

/* Small-ROI 4-tap bilinear superpixel interior row kernel: zero phase switch,
 * single LE40 column offset computation shared across all 4 rows. */
DV_ALWAYS_INLINE void roi_row_bilinear_canon(bool u12, bool rb_swap,
                                             const uint8_t *data_a, size_t stride,
                                             ptrdiff_t row_delta,
                                             int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                             int dst_size, const uint8_t lut[3][1024],
                                             uint8_t *out_row) {
    const uint8_t *lut0 = lut[0], *lut1 = lut[1], *lut2 = lut[2];
    int prev_sy0 = (fy >> 16) & ~1;
    const uint8_t *top_a = data_a + (size_t)prev_sy0 * stride;
    const uint8_t *top_b = top_a + row_delta;
    const uint8_t *bot_a = top_a + 2 * stride;
    const uint8_t *bot_b = top_b + 2 * stride;
    for (int x = 0; x < dst_size; ++x, fx += dfx, fy += dfy) {
        int sy0 = (fy >> 16) & ~1;
        if (sy0 != prev_sy0) {
            top_a = data_a + (size_t)sy0 * stride;
            top_b = top_a + row_delta;
            bot_a = top_a + 2 * stride;
            bot_b = top_b + 2 * stride;
            prev_sy0 = sy0;
        }
        unsigned half_pair = ((unsigned)fx >> 16) & 2u;
        size_t off0 = (size_t)((unsigned)fx >> 18) * 5u + (size_t)half_pair;
        unsigned sh0 = half_pair << 1;
        size_t off1 = off0 + 2u + (size_t)(half_pair >> 1);
        unsigned sh1 = 4u - sh0;
        if (u12) {
            off0 = (size_t)((fx >> 16) & ~1) * 2u;
            off1 = off0 + 4u;
            sh0 = sh1 = PAIR_U12;
        }
        unsigned wx = ((unsigned)fx >> 9) & 255u;
        unsigned wy = ((unsigned)fy >> 9) & 255u;
        roi_bilinear_4tap_off(rb_swap, top_a, top_b, bot_a, bot_b,
                              off0, sh0, off1, sh1, wx, wy,
                              lut0, lut1, lut2, out_row);
        out_row += 3;
    }
}

static DV_NOINLINE void roi_row_bilinear_rg(bool u12, const uint8_t *data_a, size_t stride,
                                            ptrdiff_t row_delta,
                                            int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                            int dst_size, const uint8_t lut[3][1024],
                                            uint8_t *out_row) {
    roi_row_bilinear_canon(u12, false, data_a, stride, row_delta, fx, fy, dfx, dfy,
                           dst_size, lut, out_row);
}

static DV_NOINLINE void roi_row_bilinear_bg(bool u12, const uint8_t *data_a, size_t stride,
                                            ptrdiff_t row_delta,
                                            int32_t fx, int32_t fy, int32_t dfx, int32_t dfy,
                                            int dst_size, const uint8_t lut[3][1024],
                                            uint8_t *out_row) {
    roi_row_bilinear_canon(u12, true, data_a, stride, row_delta, fx, fy, dfx, dfy,
                           dst_size, lut, out_row);
}

/* Cold clipped/boundary row path: OOB 128 fill, interior fast path, and
 * clamped 4-tap bilinear boundary guard. Kept out-of-line for L1 I-cache. */
static DV_NOINLINE void roi_row_clipped(const dv_raw10_view_t *raw,
                                        const uint8_t *data_a, size_t stride,
                                        ptrdiff_t row_delta, bool rb_swap, bool use_nearest,
                                        int32_t cur_x, int32_t cur_y, int32_t du_x, int32_t du_y,
                                        int dst_size, const uint8_t lut[3][1024],
                                        uint8_t *out_row) {
    const int max_sx = (raw->width - 2) & ~1;
    const int max_sy = (raw->height - 2) & ~1;
    const int32_t max_sx_fp = (int32_t)max_sx << 16;
    const int32_t max_sy_fp = (int32_t)max_sy << 16;
    const uint32_t lim_x = (uint32_t)raw->width << 16;
    const uint32_t lim_y = (uint32_t)raw->height << 16;
    const bool flip = raw->flip_180 != 0;
    const uint8_t *lut0 = lut[0], *lut1 = lut[1], *lut2 = lut[2];

    for (int x = 0; x < dst_size; ++x, cur_x += du_x, cur_y += du_y, out_row += 3) {
        if ((uint32_t)cur_x >= lim_x || (uint32_t)cur_y >= lim_y) {
            out_row[0] = 128;
            out_row[1] = 128;
            out_row[2] = 128;
            continue;
        }
        int32_t fx = flip ? ((raw->width - 2) << 16) - cur_x : cur_x;
        int32_t fy = flip ? ((raw->height - 2) << 16) - cur_y : cur_y;
        if (use_nearest && (uint32_t)fx < (uint32_t)max_sx_fp &&
            (uint32_t)fy < (uint32_t)max_sy_fp) {
            int sy0 = ((fy + (1 << 16)) >> 16) & ~1;
            int sx0 = ((fx + (1 << 16)) >> 16) & ~1;
            const uint8_t *ra = data_a + (size_t)sy0 * stride;
            const uint8_t *rb = ra + row_delta;
            unsigned r10, g10, b10;
            bayer_canon_rgb10(rb_swap, bayer_pair(raw, ra, sx0),
                              bayer_pair(raw, rb, sx0), &r10, &g10, &b10);
            out_row[0] = lut0[r10];
            out_row[1] = lut1[g10];
            out_row[2] = lut2[b10];
            continue;
        }
        if (fx < 0) fx = 0;
        if (fy < 0) fy = 0;
        if (fx > max_sx_fp) fx = max_sx_fp;
        if (fy > max_sy_fp) fy = max_sy_fp;
        int sx0 = (fx >> 16) & ~1, sy0 = (fy >> 16) & ~1;
        int sx1 = sx0 < max_sx ? sx0 + 2 : sx0;
        int sy1 = sy0 < max_sy ? sy0 + 2 : sy0;
        unsigned hp0 = (unsigned)(sx0 & 2), hp1 = (unsigned)(sx1 & 2);
        size_t off0 = (size_t)(sx0 >> 2) * 5u + (size_t)hp0;
        size_t off1 = (size_t)(sx1 >> 2) * 5u + (size_t)hp1;
        if (raw->raw_bits == 12) {
            off0 = (size_t)sx0 * 2u;
            off1 = (size_t)sx1 * 2u;
            hp0 = hp1 = PAIR_U12 >> 1;
        }
        unsigned wx = ((unsigned)fx >> 9) & 255u;
        unsigned wy = ((unsigned)fy >> 9) & 255u;
        const uint8_t *top_a = data_a + (size_t)sy0 * stride;
        const uint8_t *bot_a = data_a + (size_t)sy1 * stride;
        roi_bilinear_4tap_off(rb_swap, top_a, top_a + row_delta,
                              bot_a, bot_a + row_delta,
                              off0, hp0 << 1, off1, hp1 << 1, wx, wy,
                              lut0, lut1, lut2, out_row);
    }
}

int dv_raw10_extract_roi_rgb(const dv_raw10_view_t *raw, const dv_roi_box_t *roi,
                             int dst_size, uint8_t *dst_rgb_hwc) {
    if (!valid_raw(raw) || !valid_output(dst_size, dst_size, dst_rgb_hwc) ||
        !roi || !roi->valid || !isfinite(roi->cx) || !isfinite(roi->cy) ||
        !isfinite(roi->size) || roi->size <= 0 || !isfinite(roi->angle_rad))
        return -1;
    double cs = cos(roi->angle_rad), sn = sin(roi->angle_rad);
    double step = (double)roi->size / dst_size;
    double half = 0.5 * ((double)roi->size - step);

    /* Keep 16.16 coordinates representable, including off-image endpoints. */
    if (use_fast_sensor_path(raw) && raw->width <= 32760 && raw->height <= 32760 &&
        dst_size <= 32760 && fabs(roi->cx) + 2 * (double)roi->size <= 32760 &&
        fabs(roi->cy) + 2 * (double)roi->size <= 32760) {
        uint8_t lut[3][1024];
        build_sensor_tone_lut(raw, lut);
        const bool use_nearest = roi->size >= (float)(dst_size * 2);
        const bool flip = raw->flip_180 != 0;
        const bool row_swap = bayer_row_swap(raw->bayer_phase);
        const bool rb_swap = bayer_rb_swap(raw->bayer_phase);
        const int max_sx = (raw->width - 2) & ~1;
        const int max_sy = (raw->height - 2) & ~1;
        const int64_t max_sx_fp = (int64_t)max_sx << 16;
        const int64_t max_sy_fp = (int64_t)max_sy << 16;
        const size_t stride = (size_t)raw->stride;
        const uint8_t *data_a = row_swap ? raw->data + stride : raw->data;
        const ptrdiff_t row_delta = row_swap ? -(ptrdiff_t)stride : (ptrdiff_t)stride;
        const int32_t du_x = (int32_t)llround(step * cs * 65536.0);
        const int32_t du_y = (int32_t)llround(step * sn * 65536.0);
        const int64_t flip_base_x = (int64_t)(raw->width - 2) << 16;
        const int64_t flip_base_y = (int64_t)(raw->height - 2) << 16;
        const int64_t dfx64 = flip ? -(int64_t)du_x : (int64_t)du_x;
        const int64_t dfy64 = flip ? -(int64_t)du_y : (int64_t)du_y;
        const int32_t dfx = (int32_t)dfx64, dfy = (int32_t)dfy64;

        for (int y = 0; y < dst_size; ++y) {
            double v = ((y + 0.5) / dst_size - 0.5) * roi->size;
            int32_t cur_x = (int32_t)llround((roi->cx - half * cs - v * sn) * 65536.0);
            int32_t cur_y = (int32_t)llround((roi->cy - half * sn + v * cs) * 65536.0);
            uint8_t *out_row = dst_rgb_hwc + (size_t)y * (size_t)dst_size * 3u;

            /* Whole-row interior fast path: since fx(x) and fy(x) are affine,
             * checking both endpoints guarantees every pixel on this row lies
             * strictly inside [0, max_sx) x [0, max_sy) and in image bounds. */
            int64_t f0 = flip ? flip_base_x - (int64_t)cur_x : (int64_t)cur_x;
            int64_t g0 = flip ? flip_base_y - (int64_t)cur_y : (int64_t)cur_y;
            int64_t f1 = f0 + (int64_t)(dst_size - 1) * dfx64;
            int64_t g1 = g0 + (int64_t)(dst_size - 1) * dfy64;
            if (f0 >= 0 && f0 < max_sx_fp && f1 >= 0 && f1 < max_sx_fp &&
                g0 >= 0 && g0 < max_sy_fp && g1 >= 0 && g1 < max_sy_fp) {
                if (use_nearest) {
                    if (rb_swap)
                        roi_row_nearest_bg(raw->raw_bits == 12, data_a, stride, row_delta, (int32_t)f0, (int32_t)g0,
                                           dfx, dfy, dst_size, lut, out_row);
                    else
                        roi_row_nearest_rg(raw->raw_bits == 12, data_a, stride, row_delta, (int32_t)f0, (int32_t)g0,
                                           dfx, dfy, dst_size, lut, out_row);
                } else {
                    if (rb_swap)
                        roi_row_bilinear_bg(raw->raw_bits == 12, data_a, stride, row_delta, (int32_t)f0, (int32_t)g0,
                                            dfx, dfy, dst_size, lut, out_row);
                    else
                        roi_row_bilinear_rg(raw->raw_bits == 12, data_a, stride, row_delta, (int32_t)f0, (int32_t)g0,
                                            dfx, dfy, dst_size, lut, out_row);
                }
            } else {
                roi_row_clipped(raw, data_a, stride, row_delta, rb_swap, use_nearest,
                                cur_x, cur_y, du_x, du_y, dst_size, lut, out_row);
            }
        }
        return 0;
    }

    for (int y = 0; y < dst_size; ++y) {
        double v = ((y + 0.5) / dst_size - 0.5) * roi->size;
        for (int x = 0; x < dst_size; ++x) {
            double u = ((x + 0.5) / dst_size - 0.5) * roi->size;
            sample(raw, roi->cx + u * cs - v * sn, roi->cy + u * sn + v * cs, false,
                   dst_rgb_hwc + ((size_t)y * dst_size + x) * 3);
        }
    }
    return 0;
}

int dv_raw10_extract_preview_rgb(const dv_raw10_view_t *raw, int dst_w, int dst_h,
                                 uint8_t *dst_rgb_hwc) {
    if (!valid_raw(raw) || !valid_output(dst_w, dst_h, dst_rgb_hwc))
        return -1;
    resize_raw(raw, dst_w, dst_h, dst_w, false, dst_rgb_hwc);
    return 0;
}

static int round_even(double x) {
    int base = (int)x;
    double frac = x - base;
    return base + (frac > 0.5 || (frac == 0.5 && (base & 1)));
}

static double glare(const dv_raw10_view_t *raw, const dv_rgb_view_t *rgb,
                    int w, int h, double u, double v) {
    if (!isfinite(u) || !isfinite(v) || u < 0 || u >= w || v < 0 || v >= h)
        return 0;
    int r = w <= 960 && h <= 960 ? 1 : 3;
    int x = round_even(u), y = round_even(v);
    int count = 0, clipped = 0;
    for (int j = -r; j <= r; ++j) {
        if ((uint64_t)((int64_t)y + j) >= (unsigned)h)
            continue;
        for (int i = -r; i <= r; ++i) {
            if ((uint64_t)((int64_t)x + i) >= (unsigned)w)
                continue;
            uint8_t pixel[3];
            const uint8_t *p = pixel;
            if (raw)
                bayer_rgb(raw, x + i, y + j, pixel);
            else
                p = rgb->rgb + ((size_t)(y + j) * w + x + i) * 3;
            int delta = p[0] - (p[1] > p[2] ? p[1] : p[2]);
            if (p[0] >= 235 && delta >= 40)
                return 0;
            clipped += p[0] >= 253 && delta >= 15;
            ++count;
        }
    }
    return count && clipped * 2 < count ? 1.0 : 0.0;
}

double dv_raw10_point_glare_weight(const dv_raw10_view_t *raw, double u_px, double v_px) {
    return valid_raw(raw) ? glare(raw, NULL, raw->width, raw->height, u_px, v_px) : 0;
}

double dv_rgb_point_glare_weight(const dv_rgb_view_t *rgb, double u_px, double v_px) {
    return rgb && valid_output(rgb->width, rgb->height, rgb->rgb)
        ? glare(NULL, rgb, rgb->width, rgb->height, u_px, v_px) : 0;
}

static int by_score(const void *lhs, const void *rhs) {
    const dv_face_box_t *a = lhs, *b = rhs;
    return (b->score > a->score) - (b->score < a->score);
}

static float iou(const dv_face_box_t *a, const dv_face_box_t *b) {
    float w = fmaxf(0, fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1) + 1);
    float h = fmaxf(0, fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1) + 1);
    double area_a = (a->x2 - a->x1 + 1.0) * (a->y2 - a->y1 + 1.0);
    double area_b = (b->x2 - b->x1 + 1.0) * (b->y2 - b->y1 + 1.0);
    double intersection = (double)w * h;
    return (float)(intersection / (area_a + area_b - intersection));
}

static float inverse_letterbox(float px, float scale, int pad, int extent) {
    double v = ((double)px - pad) / scale;
    return (float)fmax(0, fmin(extent - 1, v));
}

int dv_retinaface_decode_and_nms(const float *loc, const float *conf, const float *landm,
                                int img_w, int img_h, float scale, int dx, int dy,
                                float score_thresh, float nms_thresh,
                                dv_face_box_t *out_faces, int max_faces) {
    if (!loc || !conf || !landm || !out_faces || max_faces < 0 ||
        img_w <= 0 || img_h <= 0 || !isfinite(scale) || scale <= 0 ||
        !isfinite(score_thresh) || !isfinite(nms_thresh))
        return -1;
    bool logits = false;
    for (int i = 0; i < 4200 * 2; ++i) {
        if (!isfinite(conf[i]))
            return -1;
        logits |= conf[i] < 0 || conf[i] > 1;
    }
    dv_face_box_t *faces = malloc(4200 * sizeof(*faces));
    if (!faces)
        return -1;
    static const int sizes[3][2] = {{16, 32}, {64, 128}, {256, 512}};
    int index = 0, count = 0, result = -1;
    for (int level = 0; level < 3; ++level) {
        int step = 8 << level, grid = 320 / step;
        for (int y = 0; y < grid; ++y) {
            for (int x = 0; x < grid; ++x) {
                for (int s = 0; s < 2; ++s, ++index) {
                    float bg = conf[index * 2], score = conf[index * 2 + 1];
                    /* The zoo model already applies softmax. Preserve quantized
                     * probabilities even if a row doesn't sum to exactly one. */
                    if (logits)
                        score = (float)(1.0 / (1.0 + exp((double)bg - score)));
                    if (score <= score_thresh)
                        continue;
                    float size = sizes[level][s] / 320.0f;
                    float ax = (x + 0.5f) / grid, ay = (y + 0.5f) / grid;
                    const float *l = loc + index * 4, *k = landm + index * 10;
                    float cx = ax + l[0] * 0.1f * size, cy = ay + l[1] * 0.1f * size;
                    float w = size * expf(l[2] * 0.2f), h = size * expf(l[3] * 0.2f);
                    float left = cx - w * 0.5f, top = cy - h * 0.5f;
                    float box[] = {left * 320, top * 320, (left + w) * 320, (top + h) * 320};
                    for (int j = 0; j < 4; ++j)
                        if (!isfinite(box[j]))
                            goto done;
                    dv_face_box_t *face = &faces[count++];
                    face->x1 = inverse_letterbox(box[0], scale, dx, img_w);
                    face->y1 = inverse_letterbox(box[1], scale, dy, img_h);
                    face->x2 = inverse_letterbox(box[2], scale, dx, img_w);
                    face->y2 = inverse_letterbox(box[3], scale, dy, img_h);
                    face->score = score;
                    for (int j = 0; j < 5; ++j) {
                        float px = (ax + k[2*j] * 0.1f * size) * 320;
                        float py = (ay + k[2*j + 1] * 0.1f * size) * 320;
                        if (!isfinite(px) || !isfinite(py))
                            goto done;
                        face->kps5[j][0] = inverse_letterbox(px, scale, dx, img_w);
                        face->kps5[j][1] = inverse_letterbox(py, scale, dy, img_h);
                    }
                }
            }
        }
    }
    qsort(faces, (size_t)count, sizeof(*faces), by_score);
    result = 0;
    for (int i = 0; i < count && result < max_faces; ++i) {
        int j = 0;
        while (j < result && iou(&faces[i], &out_faces[j]) <= nms_thresh)
            ++j;
        if (j == result)
            out_faces[result++] = faces[i];
    }

done:
    free(faces);
    return result;
}
