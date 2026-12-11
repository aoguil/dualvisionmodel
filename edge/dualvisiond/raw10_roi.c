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
    size_t row_bytes = ((size_t)raw->width + 3) / 4 * 5;
    return row_bytes <= (size_t)raw->stride && row_bytes <= raw->data_bytes &&
           (size_t)(raw->height - 1) <= (raw->data_bytes - row_bytes) / (size_t)raw->stride;
}

static bool valid_output(int w, int h, const uint8_t *dst) {
    return dst && w > 0 && h > 0 && SIZE_MAX / 3 / (size_t)w >= (size_t)h;
}

/* Rockchip RKCIF compact RAW10 packs 4 10-bit pixels into 5 bytes (LE40):
 * bits [0..9]=p0, [10..19]=p1, [20..29]=p2, [30..39]=p3. Match rv1126b_live_stream.c. */
static int raw_pixel(const uint8_t *row, int x) {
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
    int center = raw_pixel(row, x);
    if (raw->width == 1 || raw->height == 1) {
        dst[0] = dst[1] = dst[2] = (uint8_t)center;
        return;
    }
    int xl = neighbor(x - 1, raw->width), xr = neighbor(x + 1, raw->width);
    int yt = neighbor(y - 1, raw->height), yb = neighbor(y + 1, raw->height);
    const uint8_t *top = raw->data + (size_t)yt * raw->stride;
    const uint8_t *bottom = raw->data + (size_t)yb * raw->stride;
    int horizontal = raw_pixel(row, xl) + raw_pixel(row, xr);
    int vertical = raw_pixel(top, x) + raw_pixel(bottom, x);
    int phase = (((y & 1) << 1) | (x & 1)) ^ red_parity[raw->bayer_phase];
    if (phase == 0 || phase == 3) {
        int diagonal = raw_pixel(top, xl) + raw_pixel(top, xr) +
                       raw_pixel(bottom, xl) + raw_pixel(bottom, xr);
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
static inline unsigned bayer_pair_le40(const uint8_t *row, int sx) {
    const uint8_t *g = row + (size_t)(sx >> 2) * 5u;
    if (sx & 2)
        return ((unsigned)g[2] >> 4) | ((unsigned)g[3] << 4) | ((unsigned)g[4] << 12);
    return (unsigned)g[0] | ((unsigned)g[1] << 8) | (((unsigned)g[2] & 15u) << 16);
}

static inline void fast_bayer_rgb10(const dv_raw10_view_t *raw,
                                    const uint8_t *r0, const uint8_t *r1,
                                    int sx_even, unsigned rgb10[3]) {
    unsigned top = bayer_pair_le40(r0, sx_even);
    unsigned bot = bayer_pair_le40(r1, sx_even);
    unsigned p00 = top & 1023u, p01 = top >> 10;
    unsigned p10 = bot & 1023u, p11 = bot >> 10;
    switch (raw->bayer_phase) {
        case DV_BAYER_BG10:
            rgb10[0] = p11;
            rgb10[1] = (p01 + p10) >> 1;
            rgb10[2] = p00;
            break;
        case DV_BAYER_GB10:
            rgb10[0] = p10;
            rgb10[1] = (p00 + p11) >> 1;
            rgb10[2] = p01;
            break;
        case DV_BAYER_GR10:
            rgb10[0] = p01;
            rgb10[1] = (p00 + p11) >> 1;
            rgb10[2] = p10;
            break;
        default: /* DV_BAYER_RG10 */
            rgb10[0] = p00;
            rgb10[1] = (p01 + p10) >> 1;
            rgb10[2] = p11;
            break;
    }
}

typedef struct {
    int width, height;
    int phase;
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
static sensor_tone_t tone_slots[4];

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
    sensor_tone_t *oldest = &tone_slots[0];
    for (unsigned i = 0; i < sizeof(tone_slots) / sizeof(tone_slots[0]); ++i) {
        sensor_tone_t *slot = &tone_slots[i];
        if (slot->width == raw->width && slot->height == raw->height &&
            slot->phase == raw->bayer_phase)
            return slot;
        if (slot->width == 0 || (oldest->width && slot->timestamp < oldest->timestamp))
            oldest = slot;
    }
    *oldest = (sensor_tone_t){.width = raw->width, .height = raw->height,
                             .phase = raw->bayer_phase};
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
    const int bl = 64;
    const int max_x = (raw->width - 2) & ~1;
    const int max_y = (raw->height - 2) & ~1;
    int step_x = (max_x / 32) & ~1;
    int step_y = (max_y / 24) & ~1;
    if (step_x < 2) step_x = 2;
    if (step_y < 2) step_y = 2;

    unsigned sums[3] = {0, 0, 0}, samples = 0, histogram[64] = {0};
    for (int y = 0; y <= max_y; y += step_y) {
        const uint8_t *r0 = raw->data + (size_t)y * (size_t)raw->stride;
        const uint8_t *r1 = r0 + (size_t)raw->stride;
        for (int x = 0; x <= max_x; x += step_x) {
            unsigned rgb[3];
            fast_bayer_rgb10(raw, r0, r1, x, rgb);
            unsigned bright = rgb[0] > rgb[1] ? rgb[0] : rgb[1];
            if (rgb[2] > bright) bright = rgb[2];
            ++histogram[bright >> 4];
            for (int ch = 0; ch < 3; ++ch) {
                if (rgb[ch] > (unsigned)bl) sums[ch] += rgb[ch] - (unsigned)bl;
            }
            ++samples;
        }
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

static void resize_raw_fast(const dv_raw10_view_t *raw, int w, int h, int stride_px,
                            bool gray, uint8_t *dst) {
    uint8_t lut[3][1024];
    build_sensor_tone_lut(raw, lut);
    const int max_sx = (raw->width - 2) & ~1;
    const int max_sy = (raw->height - 2) & ~1;
    const uint32_t step_x = (uint32_t)(((uint64_t)(unsigned)raw->width << 16) / (unsigned)w);
    const uint32_t step_y = (uint32_t)(((uint64_t)(unsigned)raw->height << 16) / (unsigned)h);

    for (int y = 0; y < h; ++y) {
        int sy = (int)(((uint64_t)(unsigned)y * step_y + (step_y >> 1)) >> 16);
        if (raw->flip_180) sy = raw->height - 2 - sy;
        if (sy < 0) sy = 0;
        if (sy > max_sy) sy = max_sy;
        sy &= ~1;
        const uint8_t *r0 = raw->data + (size_t)sy * (size_t)raw->stride;
        const uint8_t *r1 = r0 + (size_t)raw->stride;
        uint8_t *out_row = dst + (size_t)y * (size_t)stride_px * 3u;
        uint32_t acc_x = step_x >> 1;
        for (int x = 0; x < w; ++x, acc_x += step_x) {
            int sx = (int)(acc_x >> 16);
            if (raw->flip_180) sx = raw->width - 2 - sx;
            if (sx < 0) sx = 0;
            if (sx > max_sx) sx = max_sx;
            sx &= ~1;
            unsigned rgb10[3];
            fast_bayer_rgb10(raw, r0, r1, sx, rgb10);
            uint8_t R = lut[0][rgb10[0]];
            uint8_t G = lut[1][rgb10[1]];
            uint8_t B = lut[2][rgb10[2]];
            if (gray) {
                uint8_t Y = (uint8_t)((77u * R + 150u * G + 29u * B) >> 8);
                out_row[0] = Y;
                out_row[1] = Y;
                out_row[2] = Y;
            } else {
                out_row[0] = R;
                out_row[1] = G;
                out_row[2] = B;
            }
            out_row += 3;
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

int dv_raw10_extract_roi_rgb(const dv_raw10_view_t *raw, const dv_roi_box_t *roi,
                             int dst_size, uint8_t *dst_rgb_hwc) {
    if (!valid_raw(raw) || !valid_output(dst_size, dst_size, dst_rgb_hwc) ||
        !roi || !roi->valid || !isfinite(roi->cx) || !isfinite(roi->cy) ||
        !isfinite(roi->size) || roi->size <= 0 || !isfinite(roi->angle_rad))
        return -1;
    double cs = cos(roi->angle_rad), sn = sin(roi->angle_rad);
    double step = dst_size > 1 ? (double)roi->size / (dst_size - 1) : 0;
    double half = dst_size > 1 ? roi->size * 0.5 : 0;

    /* Keep 16.16 coordinates representable, including off-image endpoints. */
    if (use_fast_sensor_path(raw) && raw->width <= 32760 && raw->height <= 32760 &&
        dst_size <= 32760 && fabs(roi->cx) + 2 * (double)roi->size <= 32760 &&
        fabs(roi->cy) + 2 * (double)roi->size <= 32760) {
        uint8_t lut[3][1024];
        build_sensor_tone_lut(raw, lut);
        const int max_sx = (raw->width - 2) & ~1;
        const int max_sy = (raw->height - 2) & ~1;
        /* Interior samples keep both 2x2 superpixels fully in bounds, so the
         * tight loop below needs no clamp/bounds work; [2, w-4] x [2, h-4]. */
        const int32_t interior_x = (int32_t)(max_sx - 2) << 16;
        const int32_t interior_y = (int32_t)(max_sy - 2) << 16;
        const size_t stride = (size_t)raw->stride;
        const int32_t du_x = (int32_t)llround(step * cs * 65536.0);
        const int32_t du_y = (int32_t)llround(step * sn * 65536.0);
        for (int y = 0; y < dst_size; ++y) {
            double v = y * step - half;
            int32_t cur_x = (int32_t)llround((roi->cx - half * cs - v * sn) * 65536.0);
            int32_t cur_y = (int32_t)llround((roi->cy - half * sn + v * cs) * 65536.0);
            uint8_t *out_row = dst_rgb_hwc + (size_t)y * (size_t)dst_size * 3u;
            int prev_sy0 = -1;
            const uint8_t *top = NULL, *top1 = NULL, *bot = NULL, *bot1 = NULL;
            for (int x = 0; x < dst_size; ++x, cur_x += du_x, cur_y += du_y) {
                int sx = cur_x >> 16;
                int sy = cur_y >> 16;
                if (sx < 0 || sy < 0 || sx >= raw->width || sy >= raw->height) {
                    out_row[0] = 128;
                    out_row[1] = 128;
                    out_row[2] = 128;
                } else {
                    int32_t fx = cur_x, fy = cur_y;
                    if (raw->flip_180) {
                        fx = ((raw->width - 2) << 16) - fx;
                        fy = ((raw->height - 2) << 16) - fy;
                    }
                    if (fx >= (2 << 16) && fy >= (2 << 16) &&
                        fx <= interior_x && fy <= interior_y) {
                        /* Interior fast path: integer-only, no clamping and no
                         * per-pixel row rebuild while sy0 is unchanged. */
                        int sx0 = (fx >> 16) & ~1;
                        int sy0 = (fy >> 16) & ~1;
                        if (sy0 != prev_sy0) {
                            top = raw->data + (size_t)sy0 * stride;
                            top1 = top + stride;
                            bot = top + 2 * stride;
                            bot1 = bot + stride;
                            prev_sy0 = sy0;
                        }
                        unsigned wx = ((unsigned)fx >> 9) & 255u;
                        unsigned wy = ((unsigned)fy >> 9) & 255u;
                        unsigned tl[3], tr[3], bl[3], br[3];
                        fast_bayer_rgb10(raw, top, top1, sx0, tl);
                        fast_bayer_rgb10(raw, top, top1, sx0 + 2, tr);
                        fast_bayer_rgb10(raw, bot, bot1, sx0, bl);
                        fast_bayer_rgb10(raw, bot, bot1, sx0 + 2, br);
                        for (int ch = 0; ch < 3; ++ch) {
                            unsigned a = lut[ch][tl[ch]] * (256u - wx) + lut[ch][tr[ch]] * wx;
                            unsigned b = lut[ch][bl[ch]] * (256u - wx) + lut[ch][br[ch]] * wx;
                            out_row[ch] = (uint8_t)((a * (256u - wy) + b * wy + 32768u) >> 16);
                        }
                    } else {
                        if (fx < 0) fx = 0;
                        if (fy < 0) fy = 0;
                        if (fx > (max_sx << 16)) fx = max_sx << 16;
                        if (fy > (max_sy << 16)) fy = max_sy << 16;
                        int sx0 = (fx >> 16) & ~1, sy0 = (fy >> 16) & ~1;
                        int sx1 = sx0 < max_sx ? sx0 + 2 : sx0;
                        int sy1 = sy0 < max_sy ? sy0 + 2 : sy0;
                        unsigned wx = ((unsigned)fx >> 9) & 255u;
                        unsigned wy = ((unsigned)fy >> 9) & 255u;
                        const uint8_t *top0 = raw->data + (size_t)sy0 * stride;
                        const uint8_t *bot0 = raw->data + (size_t)sy1 * stride;
                        unsigned tl[3], tr[3], bl[3], br[3];
                        fast_bayer_rgb10(raw, top0, top0 + stride, sx0, tl);
                        fast_bayer_rgb10(raw, top0, top0 + stride, sx1, tr);
                        fast_bayer_rgb10(raw, bot0, bot0 + stride, sx0, bl);
                        fast_bayer_rgb10(raw, bot0, bot0 + stride, sx1, br);
                        for (int ch = 0; ch < 3; ++ch) {
                            unsigned a = lut[ch][tl[ch]] * (256u - wx) + lut[ch][tr[ch]] * wx;
                            unsigned b = lut[ch][bl[ch]] * (256u - wx) + lut[ch][br[ch]] * wx;
                            out_row[ch] = (uint8_t)((a * (256u - wy) + b * wy + 32768u) >> 16);
                        }
                    }
                }
                out_row += 3;
            }
        }
        return 0;
    }

    for (int y = 0; y < dst_size; ++y) {
        double v = y * step - half;
        for (int x = 0; x < dst_size; ++x) {
            double u = x * step - half;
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
