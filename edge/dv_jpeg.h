/* Shared zero-dependency baseline JPEG encoder (JFIF, 4:2:0, Annex-K). */
#ifndef DV_JPEG_H
#define DV_JPEG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Called periodically during encoding; returning true aborts the encode. */
typedef bool (*dv_jpeg_abort_fn)(void *ctx);

/* Encode packed RGB888 (w*h*3) into a baseline 4:2:0 JPEG. */
bool dv_jpeg_encode_rgb(const uint8_t *rgb, int w, int h, int quality,
                        uint8_t *dst, size_t dst_cap, size_t *out_len,
                        dv_jpeg_abort_fn abort_fn, void *abort_ctx);

/* Encode planar I420 (Y w*h, U/V (w/2)*(h/2)) into a baseline 4:2:0 JPEG.
 * The planes are already in the JPEG sampling layout, so this avoids the
 * RGB->YCbCr round trip and the 2x2 chroma average. */
bool dv_jpeg_encode_i420(const uint8_t *y, const uint8_t *u, const uint8_t *v,
                         int w, int h, int quality,
                         uint8_t *dst, size_t dst_cap, size_t *out_len,
                         dv_jpeg_abort_fn abort_fn, void *abort_ctx);

/* Encode a single luma plane as a 1-component baseline JPEG.  NIR imagery is
 * effectively monochrome and this path skips all chroma work. */
bool dv_jpeg_encode_gray(const uint8_t *y, int w, int h, int quality,
                         uint8_t *dst, size_t dst_cap, size_t *out_len,
                         dv_jpeg_abort_fn abort_fn, void *abort_ctx);

#endif /* DV_JPEG_H */
