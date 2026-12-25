/* Shared zero-dependency baseline JPEG encoder (JFIF, 4:2:0, Annex-K). */
#include "dv_jpeg.h"

#include <string.h>

/* ==================================================================== */
/* Zero-dependency baseline JPEG encoder                                */
/*   JFIF APP0, Annex-K quant tables scaled to q=75, SOF0 4:2:0 YCbCr,  */
/*   standard Annex-K Huffman tables, integer Loeffler/AAN 8x8 FDCT.    */
/* ==================================================================== */

static const uint8_t dv_jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

/* JPEG Annex-K base luminance quantization table (natural order). */
static const uint8_t dv_jpeg_qt_luma_base[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
};

/* JPEG Annex-K base chrominance quantization table (natural order). */
static const uint8_t dv_jpeg_qt_chroma_base[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

/* Standard Annex-K Huffman tables: bits[1..16] = code count per length. */
static const uint8_t dv_jpeg_dc_luma_bits[17] = {
    0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0
};
static const uint8_t dv_jpeg_dc_luma_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
static const uint8_t dv_jpeg_dc_chroma_bits[17] = {
    0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0
};
static const uint8_t dv_jpeg_dc_chroma_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
static const uint8_t dv_jpeg_ac_luma_bits[17] = {
    0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d
};
static const uint8_t dv_jpeg_ac_luma_vals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};
static const uint8_t dv_jpeg_ac_chroma_bits[17] = {
    0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77
};
static const uint8_t dv_jpeg_ac_chroma_vals[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

typedef struct dv_jpeg_huff {
    uint16_t code[256];
    uint8_t size[256];
} dv_jpeg_huff_t;

typedef struct dv_jpeg_bw {
    uint8_t *buf;
    size_t cap;
    size_t len;
    uint32_t acc;
    int nbits;
    bool overflow;
} dv_jpeg_bw_t;

static void dv_jpeg_raw_u8(dv_jpeg_bw_t *bw, uint8_t v) {
    if (bw->len >= bw->cap) {
        bw->overflow = true;
        return;
    }
    bw->buf[bw->len++] = v;
}

static void dv_jpeg_raw_u16(dv_jpeg_bw_t *bw, uint16_t v) {
    dv_jpeg_raw_u8(bw, (uint8_t)(v >> 8));
    dv_jpeg_raw_u8(bw, (uint8_t)(v & 0xFFu));
}

/* Entropy-coded bytes must be byte-stuffed after every 0xFF. */
static void dv_jpeg_entropy_u8(dv_jpeg_bw_t *bw, uint8_t v) {
    dv_jpeg_raw_u8(bw, v);
    if (v == 0xFFu) {
        dv_jpeg_raw_u8(bw, 0x00u);
    }
}

static void dv_jpeg_write_bits(dv_jpeg_bw_t *bw, uint32_t code, int nbits) {
    if (nbits <= 0) {
        return;
    }
    bw->acc = (bw->acc << nbits) | (code & ((UINT32_C(1) << nbits) - 1u));
    bw->nbits += nbits;
    while (bw->nbits >= 8) {
        dv_jpeg_entropy_u8(bw, (uint8_t)((bw->acc >> (bw->nbits - 8)) & 0xFFu));
        bw->nbits -= 8;
    }
}

static void dv_jpeg_flush_bits(dv_jpeg_bw_t *bw) {
    if (bw->nbits > 0) {
        int pad = 8 - bw->nbits;
        dv_jpeg_write_bits(bw, (UINT32_C(1) << pad) - 1u, pad);
    }
}

static void dv_jpeg_build_huff(dv_jpeg_huff_t *h,
                               const uint8_t bits[17],
                               const uint8_t *vals,
                               int nvals) {
    memset(h, 0, sizeof(*h));
    int code = 0;
    int k = 0;
    for (int len = 1; len <= 16; ++len) {
        for (int i = 0; i < (int)bits[len]; ++i) {
            if (k < nvals) {
                h->code[vals[k]] = (uint16_t)code;
                h->size[vals[k]] = (uint8_t)len;
                ++k;
            }
            ++code;
        }
        code <<= 1;
    }
}

/* Integer Loeffler-Ligtenberg-Moschytz (LL&M) forward DCT, 11 multiplies per
 * 1-D pass. Input: centered samples [-128,127]. Output: true DCT scaled by 8. */
#define DV_FDCT_CONST_BITS       13
#define DV_FDCT_PASS1_BITS       2
#define DV_FDCT_FIX_0_298631336  2446   /* FIX(0.298631336) */
#define DV_FDCT_FIX_0_390180644  3196   /* FIX(0.390180644) */
#define DV_FDCT_FIX_0_541196100  4433   /* FIX(0.541196100) */
#define DV_FDCT_FIX_0_899976223  7373   /* FIX(0.899976223) */
#define DV_FDCT_FIX_1_175875602  9633   /* FIX(1.175875602) */
#define DV_FDCT_FIX_1_306562965 10703   /* FIX(1.306562965) */
#define DV_FDCT_FIX_1_501321110 12299   /* FIX(1.501321110) */
#define DV_FDCT_FIX_1_961570560 16069   /* FIX(1.961570560) */
#define DV_FDCT_FIX_2_053119869 16819   /* FIX(2.053119869) */
#define DV_FDCT_FIX_2_562915447 20995   /* FIX(2.562915447) */
#define DV_FDCT_FIX_3_072711026 25172   /* FIX(3.072711026) */

static int32_t dv_fdct_descale(int32_t x, int n) {
    return (x + (INT32_C(1) << (n - 1))) >> n;
}

static void dv_fdct_8x8(int16_t blk[64]) {
    int32_t tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7;
    int32_t tmp10, tmp11, tmp12, tmp13;
    int32_t z1, z2, z3, z4, z5;

    /* Pass 1: rows. */
    for (int i = 0; i < 8; ++i) {
        int16_t *p = blk + i * 8;
        tmp0 = (int32_t)p[0] + p[7];
        tmp7 = (int32_t)p[0] - p[7];
        tmp1 = (int32_t)p[1] + p[6];
        tmp6 = (int32_t)p[1] - p[6];
        tmp2 = (int32_t)p[2] + p[5];
        tmp5 = (int32_t)p[2] - p[5];
        tmp3 = (int32_t)p[3] + p[4];
        tmp4 = (int32_t)p[3] - p[4];

        tmp10 = tmp0 + tmp3;
        tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2;
        tmp12 = tmp1 - tmp2;

        p[0] = (int16_t)((tmp10 + tmp11) << DV_FDCT_PASS1_BITS);
        p[4] = (int16_t)((tmp10 - tmp11) << DV_FDCT_PASS1_BITS);

        /* Even rotator: sqrt(2) * (c2*e2 +/- c6*e3). */
        z1 = tmp13 * DV_FDCT_FIX_1_306562965 + tmp12 * DV_FDCT_FIX_0_541196100;
        z2 = tmp13 * DV_FDCT_FIX_0_541196100 - tmp12 * DV_FDCT_FIX_1_306562965;
        p[2] = (int16_t)dv_fdct_descale(z1, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[6] = (int16_t)dv_fdct_descale(z2, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);

        /* Odd part per LL&M figure 8 (cK = cos(K*pi/16)). */
        z1 = tmp4 + tmp7;
        z2 = tmp5 + tmp6;
        z3 = tmp4 + tmp6;
        z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * DV_FDCT_FIX_1_175875602; /* sqrt(2) * c3 */

        tmp4 = tmp4 * DV_FDCT_FIX_0_298631336;
        tmp5 = tmp5 * DV_FDCT_FIX_2_053119869;
        tmp6 = tmp6 * DV_FDCT_FIX_3_072711026;
        tmp7 = tmp7 * DV_FDCT_FIX_1_501321110;
        z1 = z1 * -DV_FDCT_FIX_0_899976223;
        z2 = z2 * -DV_FDCT_FIX_2_562915447;
        z3 = z3 * -DV_FDCT_FIX_1_961570560;
        z4 = z4 * -DV_FDCT_FIX_0_390180644;

        z3 += z5;
        z4 += z5;

        p[7] = (int16_t)dv_fdct_descale(tmp4 + z1 + z3, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[5] = (int16_t)dv_fdct_descale(tmp5 + z2 + z4, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[3] = (int16_t)dv_fdct_descale(tmp6 + z2 + z3, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
        p[1] = (int16_t)dv_fdct_descale(tmp7 + z1 + z4, DV_FDCT_CONST_BITS - DV_FDCT_PASS1_BITS);
    }

    /* Pass 2: columns. */
    for (int i = 0; i < 8; ++i) {
        int16_t *p = blk + i;
        tmp0 = (int32_t)p[0] + p[56];
        tmp7 = (int32_t)p[0] - p[56];
        tmp1 = (int32_t)p[8] + p[48];
        tmp6 = (int32_t)p[8] - p[48];
        tmp2 = (int32_t)p[16] + p[40];
        tmp5 = (int32_t)p[16] - p[40];
        tmp3 = (int32_t)p[24] + p[32];
        tmp4 = (int32_t)p[24] - p[32];

        tmp10 = tmp0 + tmp3;
        tmp13 = tmp0 - tmp3;
        tmp11 = tmp1 + tmp2;
        tmp12 = tmp1 - tmp2;

        p[0] = (int16_t)dv_fdct_descale(tmp10 + tmp11, DV_FDCT_PASS1_BITS);
        p[32] = (int16_t)dv_fdct_descale(tmp10 - tmp11, DV_FDCT_PASS1_BITS);

        z1 = tmp13 * DV_FDCT_FIX_1_306562965 + tmp12 * DV_FDCT_FIX_0_541196100;
        z2 = tmp13 * DV_FDCT_FIX_0_541196100 - tmp12 * DV_FDCT_FIX_1_306562965;
        p[16] = (int16_t)dv_fdct_descale(z1, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[48] = (int16_t)dv_fdct_descale(z2, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);

        z1 = tmp4 + tmp7;
        z2 = tmp5 + tmp6;
        z3 = tmp4 + tmp6;
        z4 = tmp5 + tmp7;
        z5 = (z3 + z4) * DV_FDCT_FIX_1_175875602;

        tmp4 = tmp4 * DV_FDCT_FIX_0_298631336;
        tmp5 = tmp5 * DV_FDCT_FIX_2_053119869;
        tmp6 = tmp6 * DV_FDCT_FIX_3_072711026;
        tmp7 = tmp7 * DV_FDCT_FIX_1_501321110;
        z1 = z1 * -DV_FDCT_FIX_0_899976223;
        z2 = z2 * -DV_FDCT_FIX_2_562915447;
        z3 = z3 * -DV_FDCT_FIX_1_961570560;
        z4 = z4 * -DV_FDCT_FIX_0_390180644;

        z3 += z5;
        z4 += z5;

        p[56] = (int16_t)dv_fdct_descale(tmp4 + z1 + z3, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[40] = (int16_t)dv_fdct_descale(tmp5 + z2 + z4, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[24] = (int16_t)dv_fdct_descale(tmp6 + z2 + z3, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
        p[8] = (int16_t)dv_fdct_descale(tmp7 + z1 + z4, DV_FDCT_CONST_BITS + DV_FDCT_PASS1_BITS);
    }
}

static void dv_jpeg_build_qtables(int quality, int qt_luma[64], int qt_chroma[64]) {
    if (quality < 1) {
        quality = 1;
    } else if (quality > 100) {
        quality = 100;
    }
    int scale = (quality < 50) ? (5000 / quality) : (200 - quality * 2);
    for (int i = 0; i < 64; ++i) {
        int l = ((int)dv_jpeg_qt_luma_base[i] * scale + 50) / 100;
        int c = ((int)dv_jpeg_qt_chroma_base[i] * scale + 50) / 100;
        if (l < 1) l = 1;
        if (l > 255) l = 255;
        if (c < 1) c = 1;
        if (c > 255) c = 255;
        qt_luma[i] = l;
        qt_chroma[i] = c;
    }
}

static int dv_jpeg_bit_len(int v) {
    int n = 0;
    while (v) {
        ++n;
        v >>= 1;
    }
    return n;
}

static void dv_jpeg_emit_amp(dv_jpeg_bw_t *bw, int v, int nbits) {
    if (nbits <= 0) {
        return;
    }
    if (v < 0) {
        v += (1 << nbits) - 1;
    }
    dv_jpeg_write_bits(bw, (uint32_t)v, nbits);
}

static int dv_jpeg_quantize(int coef, int q) {
    int div = q * 8; /* integer FDCT output is scaled up by 8 */
    if (coef < 0) {
        return -((-coef + div / 2) / div);
    }
    return (coef + div / 2) / div;
}

static void dv_jpeg_encode_block(dv_jpeg_bw_t *bw,
                                 const dv_jpeg_huff_t *dc,
                                 const dv_jpeg_huff_t *ac,
                                 const int16_t blk[64],
                                 const int qt[64],
                                 int *prev_dc) {
    int q[64];
    for (int i = 0; i < 64; ++i) {
        q[i] = dv_jpeg_quantize(blk[i], qt[i]);
    }

    int diff = q[0] - *prev_dc;
    *prev_dc = q[0];
    int cat = dv_jpeg_bit_len(diff < 0 ? -diff : diff);
    dv_jpeg_write_bits(bw, dc->code[cat], dc->size[cat]);
    dv_jpeg_emit_amp(bw, diff, cat);

    int run = 0;
    for (int k = 1; k < 64; ++k) {
        int val = q[dv_jpeg_zigzag[k]];
        if (val == 0) {
            ++run;
            continue;
        }
        while (run > 15) {
            dv_jpeg_write_bits(bw, ac->code[0xF0], ac->size[0xF0]);
            run -= 16;
        }
        cat = dv_jpeg_bit_len(val < 0 ? -val : val);
        int sym = (run << 4) | cat;
        dv_jpeg_write_bits(bw, ac->code[sym], ac->size[sym]);
        dv_jpeg_emit_amp(bw, val, cat);
        run = 0;
    }
    if (run > 0) {
        dv_jpeg_write_bits(bw, ac->code[0x00], ac->size[0x00]);
    }
}

static void dv_jpeg_write_dht(dv_jpeg_bw_t *bw, uint8_t class_id,
                              const uint8_t bits[17], const uint8_t *vals, int nvals) {
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xC4);
    dv_jpeg_raw_u16(bw, (uint16_t)(2 + 1 + 16 + nvals));
    dv_jpeg_raw_u8(bw, class_id);
    for (int i = 1; i <= 16; ++i) {
        dv_jpeg_raw_u8(bw, bits[i]);
    }
    for (int i = 0; i < nvals; ++i) {
        dv_jpeg_raw_u8(bw, vals[i]);
    }
}

/* Builds the quant/huffman tables and emits every marker through SOS.
 * Returns false if the output buffer cannot hold the headers. */
static bool dv_jpeg_begin(dv_jpeg_bw_t *bw, uint8_t *dst, size_t dst_cap,
                          int w, int h, int quality,
                          int qt_luma[64], int qt_chroma[64],
                          dv_jpeg_huff_t *dc_luma, dv_jpeg_huff_t *ac_luma,
                          dv_jpeg_huff_t *dc_chroma, dv_jpeg_huff_t *ac_chroma) {
    dv_jpeg_build_qtables(quality, qt_luma, qt_chroma);
    dv_jpeg_build_huff(dc_luma, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_build_huff(ac_luma, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);
    dv_jpeg_build_huff(dc_chroma, dv_jpeg_dc_chroma_bits, dv_jpeg_dc_chroma_vals, 12);
    dv_jpeg_build_huff(ac_chroma, dv_jpeg_ac_chroma_bits, dv_jpeg_ac_chroma_vals, 162);

    memset(bw, 0, sizeof(*bw));
    bw->buf = dst;
    bw->cap = dst_cap;

    /* SOI + JFIF APP0. */
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xD8);
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xE0);
    dv_jpeg_raw_u16(bw, 16);
    dv_jpeg_raw_u8(bw, 'J');
    dv_jpeg_raw_u8(bw, 'F');
    dv_jpeg_raw_u8(bw, 'I');
    dv_jpeg_raw_u8(bw, 'F');
    dv_jpeg_raw_u8(bw, 0x00);
    dv_jpeg_raw_u8(bw, 1); /* major */
    dv_jpeg_raw_u8(bw, 1); /* minor */
    dv_jpeg_raw_u8(bw, 0); /* density units */
    dv_jpeg_raw_u16(bw, 1);
    dv_jpeg_raw_u16(bw, 1);
    dv_jpeg_raw_u8(bw, 0);
    dv_jpeg_raw_u8(bw, 0);

    /* DQT: luminance table 0, chrominance table 1. */
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xDB);
    dv_jpeg_raw_u16(bw, 2 + 65 + 65);
    dv_jpeg_raw_u8(bw, 0x00);
    for (int i = 0; i < 64; ++i) {
        dv_jpeg_raw_u8(bw, (uint8_t)qt_luma[dv_jpeg_zigzag[i]]);
    }
    dv_jpeg_raw_u8(bw, 0x01);
    for (int i = 0; i < 64; ++i) {
        dv_jpeg_raw_u8(bw, (uint8_t)qt_chroma[dv_jpeg_zigzag[i]]);
    }

    /* SOF0: 8-bit, 3 components, Y 2x2, Cb/Cr 1x1 (4:2:0). */
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xC0);
    dv_jpeg_raw_u16(bw, 17);
    dv_jpeg_raw_u8(bw, 8);
    dv_jpeg_raw_u16(bw, (uint16_t)h);
    dv_jpeg_raw_u16(bw, (uint16_t)w);
    dv_jpeg_raw_u8(bw, 3);
    dv_jpeg_raw_u8(bw, 1);
    dv_jpeg_raw_u8(bw, 0x22);
    dv_jpeg_raw_u8(bw, 0);
    dv_jpeg_raw_u8(bw, 2);
    dv_jpeg_raw_u8(bw, 0x11);
    dv_jpeg_raw_u8(bw, 1);
    dv_jpeg_raw_u8(bw, 3);
    dv_jpeg_raw_u8(bw, 0x11);
    dv_jpeg_raw_u8(bw, 1);

    /* DHT: standard Annex-K tables. */
    dv_jpeg_write_dht(bw, 0x00, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_write_dht(bw, 0x10, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);
    dv_jpeg_write_dht(bw, 0x01, dv_jpeg_dc_chroma_bits, dv_jpeg_dc_chroma_vals, 12);
    dv_jpeg_write_dht(bw, 0x11, dv_jpeg_ac_chroma_bits, dv_jpeg_ac_chroma_vals, 162);

    /* SOS. */
    dv_jpeg_raw_u8(bw, 0xFF);
    dv_jpeg_raw_u8(bw, 0xDA);
    dv_jpeg_raw_u16(bw, 12);
    dv_jpeg_raw_u8(bw, 3);
    dv_jpeg_raw_u8(bw, 1);
    dv_jpeg_raw_u8(bw, 0x00);
    dv_jpeg_raw_u8(bw, 2);
    dv_jpeg_raw_u8(bw, 0x11);
    dv_jpeg_raw_u8(bw, 3);
    dv_jpeg_raw_u8(bw, 0x11);
    dv_jpeg_raw_u8(bw, 0);
    dv_jpeg_raw_u8(bw, 63);
    dv_jpeg_raw_u8(bw, 0);
    return !bw->overflow;
}

/* Encodes packed RGB888 as a baseline 4:2:0 JFIF JPEG into dst.
 * Returns false on invalid input, buffer overflow, or cooperative abort. */
bool dv_jpeg_encode_rgb(const uint8_t *rgb, int w, int h, int quality,
                        uint8_t *dst, size_t dst_cap, size_t *out_len,
                        dv_jpeg_abort_fn abort_fn, void *abort_ctx) {
    if (!rgb || !dst || !out_len || w <= 0 || h <= 0) {
        return false;
    }
    *out_len = 0;

    int qt_luma[64];
    int qt_chroma[64];
    dv_jpeg_huff_t dc_luma, ac_luma, dc_chroma, ac_chroma;
    dv_jpeg_bw_t bw;
    if (!dv_jpeg_begin(&bw, dst, dst_cap, w, h, quality, qt_luma, qt_chroma,
                       &dc_luma, &ac_luma, &dc_chroma, &ac_chroma)) {
        return false;
    }

    int prev_dc[3] = {0, 0, 0};
    int mcu_w = (w + 15) / 16;
    int mcu_h = (h + 15) / 16;
    int16_t yblk[4][64];
    int16_t cbblk[64];
    int16_t crblk[64];

    for (int my = 0; my < mcu_h; ++my) {
        if (abort_fn && (my & 3) == 0 && abort_fn(abort_ctx)) {
            return false;
        }
        for (int mx = 0; mx < mcu_w; ++mx) {
            memset(cbblk, 0, sizeof(cbblk));
            memset(crblk, 0, sizeof(crblk));

            for (int yy = 0; yy < 16; ++yy) {
                int sy = my * 16 + yy;
                if (sy >= h) {
                    sy = h - 1;
                }
                const uint8_t *row = rgb + (size_t)sy * (size_t)w * 3u;
                for (int xx = 0; xx < 16; ++xx) {
                    int sx = mx * 16 + xx;
                    if (sx >= w) {
                        sx = w - 1;
                    }
                    const uint8_t *px = row + (size_t)sx * 3u;
                    int r = px[0];
                    int g = px[1];
                    int b = px[2];
                    int yv = (19595 * r + 38470 * g + 7471 * b + 32768) >> 16;
                    int cbv = (-11059 * r - 21709 * g + 32768 * b + 8421376) >> 16;
                    int crv = (32768 * r - 27439 * g - 5329 * b + 8421376) >> 16;
                    if (yv < 0) yv = 0; else if (yv > 255) yv = 255;
                    if (cbv < 0) cbv = 0; else if (cbv > 255) cbv = 255;
                    if (crv < 0) crv = 0; else if (crv > 255) crv = 255;

                    int bi = ((yy >> 3) << 1) | (xx >> 3);
                    int bo = (yy & 7) * 8 + (xx & 7);
                    yblk[bi][bo] = (int16_t)(yv - 128);
                    int ci = (yy >> 1) * 8 + (xx >> 1);
                    cbblk[ci] = (int16_t)(cbblk[ci] + cbv);
                    crblk[ci] = (int16_t)(crblk[ci] + crv);
                }
            }
            for (int i = 0; i < 64; ++i) {
                /* 2x2 chroma average, then level-shift to signed samples. */
                cbblk[i] = (int16_t)(((cbblk[i] + 2) >> 2) - 128);
                crblk[i] = (int16_t)(((crblk[i] + 2) >> 2) - 128);
            }

            for (int bi = 0; bi < 4; ++bi) {
                dv_fdct_8x8(yblk[bi]);
                dv_jpeg_encode_block(&bw, &dc_luma, &ac_luma, yblk[bi], qt_luma, &prev_dc[0]);
            }
            dv_fdct_8x8(cbblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, cbblk, qt_chroma, &prev_dc[1]);
            dv_fdct_8x8(crblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, crblk, qt_chroma, &prev_dc[2]);

            if (bw.overflow) {
                return false;
            }
        }
    }

    dv_jpeg_flush_bits(&bw);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD9); /* EOI */
    if (bw.overflow) {
        return false;
    }
    *out_len = bw.len;
    return true;
}

/* Encodes planar I420 as a baseline 4:2:0 JFIF JPEG into dst.  The planes
 * already match the JPEG sampling layout, so this skips the per-pixel
 * RGB->YCbCr conversion and the 2x2 chroma average used by the RGB path. */
bool dv_jpeg_encode_i420(const uint8_t *y, const uint8_t *u, const uint8_t *v,
                         int w, int h, int quality,
                         uint8_t *dst, size_t dst_cap, size_t *out_len,
                         dv_jpeg_abort_fn abort_fn, void *abort_ctx) {
    if (!y || !u || !v || !dst || !out_len || w <= 0 || h <= 0 ||
        (w & 1) || (h & 1)) {
        return false;
    }
    *out_len = 0;

    int qt_luma[64];
    int qt_chroma[64];
    dv_jpeg_huff_t dc_luma, ac_luma, dc_chroma, ac_chroma;
    dv_jpeg_bw_t bw;
    if (!dv_jpeg_begin(&bw, dst, dst_cap, w, h, quality, qt_luma, qt_chroma,
                       &dc_luma, &ac_luma, &dc_chroma, &ac_chroma)) {
        return false;
    }

    int prev_dc[3] = {0, 0, 0};
    const int mcu_w = (w + 15) / 16;
    const int mcu_h = (h + 15) / 16;
    const int cw = w / 2;
    const int ch = h / 2;
    int16_t yblk[4][64];
    int16_t cbblk[64];
    int16_t crblk[64];

    for (int my = 0; my < mcu_h; ++my) {
        if (abort_fn && (my & 3) == 0 && abort_fn(abort_ctx)) {
            return false;
        }
        for (int mx = 0; mx < mcu_w; ++mx) {
            for (int yy = 0; yy < 16; ++yy) {
                int sy = my * 16 + yy;
                if (sy >= h) {
                    sy = h - 1;
                }
                const uint8_t *row = y + (size_t)sy * (size_t)w;
                for (int xx = 0; xx < 16; ++xx) {
                    int sx = mx * 16 + xx;
                    if (sx >= w) {
                        sx = w - 1;
                    }
                    int bi = ((yy >> 3) << 1) | (xx >> 3);
                    yblk[bi][(yy & 7) * 8 + (xx & 7)] = (int16_t)((int)row[sx] - 128);
                }
            }
            for (int by = 0; by < 8; ++by) {
                int sy = my * 8 + by;
                if (sy >= ch) {
                    sy = ch - 1;
                }
                const uint8_t *urow = u + (size_t)sy * (size_t)cw;
                const uint8_t *vrow = v + (size_t)sy * (size_t)cw;
                for (int bx = 0; bx < 8; ++bx) {
                    int sx = mx * 8 + bx;
                    if (sx >= cw) {
                        sx = cw - 1;
                    }
                    cbblk[by * 8 + bx] = (int16_t)((int)urow[sx] - 128);
                    crblk[by * 8 + bx] = (int16_t)((int)vrow[sx] - 128);
                }
            }
            for (int bi = 0; bi < 4; ++bi) {
                dv_fdct_8x8(yblk[bi]);
                dv_jpeg_encode_block(&bw, &dc_luma, &ac_luma, yblk[bi], qt_luma, &prev_dc[0]);
            }
            dv_fdct_8x8(cbblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, cbblk, qt_chroma, &prev_dc[1]);
            dv_fdct_8x8(crblk);
            dv_jpeg_encode_block(&bw, &dc_chroma, &ac_chroma, crblk, qt_chroma, &prev_dc[2]);

            if (bw.overflow) {
                return false;
            }
        }
    }

    dv_jpeg_flush_bits(&bw);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD9); /* EOI */
    if (bw.overflow) {
        return false;
    }
    *out_len = bw.len;
    return true;
}

/* Encodes a single luma plane as a 1-component baseline JPEG. */
bool dv_jpeg_encode_gray(const uint8_t *y, int w, int h, int quality,
                         uint8_t *dst, size_t dst_cap, size_t *out_len,
                         dv_jpeg_abort_fn abort_fn, void *abort_ctx) {
    if (!y || !dst || !out_len || w <= 0 || h <= 0) {
        return false;
    }
    *out_len = 0;

    int qt_luma[64];
    int qt_chroma[64];
    dv_jpeg_build_qtables(quality, qt_luma, qt_chroma);
    dv_jpeg_huff_t dc_luma, ac_luma;
    dv_jpeg_build_huff(&dc_luma, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_build_huff(&ac_luma, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);

    dv_jpeg_bw_t bw;
    memset(&bw, 0, sizeof(bw));
    bw.buf = dst;
    bw.cap = dst_cap;

    /* SOI + JFIF APP0. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD8);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xE0);
    dv_jpeg_raw_u16(&bw, 16);
    dv_jpeg_raw_u8(&bw, 'J');
    dv_jpeg_raw_u8(&bw, 'F');
    dv_jpeg_raw_u8(&bw, 'I');
    dv_jpeg_raw_u8(&bw, 'F');
    dv_jpeg_raw_u8(&bw, 0x00);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u16(&bw, 1);
    dv_jpeg_raw_u16(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u8(&bw, 0);

    /* DQT: luminance table 0 only. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xDB);
    dv_jpeg_raw_u16(&bw, 2 + 65);
    dv_jpeg_raw_u8(&bw, 0x00);
    for (int i = 0; i < 64; ++i) {
        dv_jpeg_raw_u8(&bw, (uint8_t)qt_luma[dv_jpeg_zigzag[i]]);
    }

    /* SOF0: 8-bit, 1 component, no chroma subsampling. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xC0);
    dv_jpeg_raw_u16(&bw, 11);
    dv_jpeg_raw_u8(&bw, 8);
    dv_jpeg_raw_u16(&bw, (uint16_t)h);
    dv_jpeg_raw_u16(&bw, (uint16_t)w);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0x11);
    dv_jpeg_raw_u8(&bw, 0);

    /* DHT: standard Annex-K luminance tables. */
    dv_jpeg_write_dht(&bw, 0x00, dv_jpeg_dc_luma_bits, dv_jpeg_dc_luma_vals, 12);
    dv_jpeg_write_dht(&bw, 0x10, dv_jpeg_ac_luma_bits, dv_jpeg_ac_luma_vals, 162);

    /* SOS: one component. */
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xDA);
    dv_jpeg_raw_u16(&bw, 8);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 1);
    dv_jpeg_raw_u8(&bw, 0x00);
    dv_jpeg_raw_u8(&bw, 0);
    dv_jpeg_raw_u8(&bw, 63);
    dv_jpeg_raw_u8(&bw, 0);
    if (bw.overflow) {
        return false;
    }

    int prev_dc = 0;
    const int bw_count = (w + 7) / 8;
    const int bh_count = (h + 7) / 8;
    int16_t blk[64];
    for (int by = 0; by < bh_count; ++by) {
        if (abort_fn && (by & 7) == 0 && abort_fn(abort_ctx)) {
            return false;
        }
        for (int bx = 0; bx < bw_count; ++bx) {
            for (int yy = 0; yy < 8; ++yy) {
                int sy = by * 8 + yy;
                if (sy >= h) {
                    sy = h - 1;
                }
                const uint8_t *row = y + (size_t)sy * (size_t)w;
                for (int xx = 0; xx < 8; ++xx) {
                    int sx = bx * 8 + xx;
                    if (sx >= w) {
                        sx = w - 1;
                    }
                    blk[yy * 8 + xx] = (int16_t)((int)row[sx] - 128);
                }
            }
            dv_fdct_8x8(blk);
            dv_jpeg_encode_block(&bw, &dc_luma, &ac_luma, blk, qt_luma, &prev_dc);
            if (bw.overflow) {
                return false;
            }
        }
    }

    dv_jpeg_flush_bits(&bw);
    dv_jpeg_raw_u8(&bw, 0xFF);
    dv_jpeg_raw_u8(&bw, 0xD9); /* EOI */
    if (bw.overflow) {
        return false;
    }
    *out_len = bw.len;
    return true;
}
