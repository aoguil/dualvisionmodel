#define _POSIX_C_SOURCE 200809L

#include "detector_ops.h"
#include "ear_neck_preview.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* RKNN Toolkit2 v2.3.2 ABI, as used by rv1126b_rknn_probe.c. */
#ifdef __arm__
typedef uint32_t rknn_context;
#else
typedef uint64_t rknn_context;
#endif

typedef enum {
    RKNN_QUERY_IN_OUT_NUM, RKNN_QUERY_INPUT_ATTR, RKNN_QUERY_OUTPUT_ATTR
} rknn_query_cmd;
typedef enum {
    RKNN_TENSOR_FLOAT32, RKNN_TENSOR_FLOAT16, RKNN_TENSOR_INT8, RKNN_TENSOR_UINT8
} rknn_tensor_type;
typedef enum {
    RKNN_TENSOR_NCHW, RKNN_TENSOR_NHWC
} rknn_tensor_format;
typedef enum {
    RKNN_TENSOR_QNT_NONE, RKNN_TENSOR_QNT_DFP, RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC
} rknn_tensor_qnt_type;

typedef struct {
    uint32_t n_input, n_output;
} rknn_input_output_num;

typedef struct {
    uint32_t index, n_dims, dims[16];
    char name[256];
    uint32_t n_elems, size;
    rknn_tensor_format fmt;
    rknn_tensor_type type;
    rknn_tensor_qnt_type qnt_type;
    int8_t fl;
    int32_t zp;
    float scale;
    uint32_t w_stride, size_with_stride;
    uint8_t pass_through;
    uint32_t h_stride;
} rknn_tensor_attr;

typedef struct {
    uint32_t index;
    void *buf;
    uint32_t size;
    uint8_t pass_through;
    rknn_tensor_type type;
    rknn_tensor_format fmt;
} rknn_input;

typedef struct {
    uint8_t want_float, is_prealloc;
    uint32_t index;
    void *buf;
    uint32_t size;
} rknn_output;

typedef struct _rknn_init_extend rknn_init_extend;
typedef struct _rknn_run_extend rknn_run_extend;
typedef struct _rknn_output_extend rknn_output_extend;

enum {
    DET_SIZE = 320,
    MESH_V1_SIZE = 192,
    MESH_V1_POINTS = 468,
    MESH_V2_SIZE = 256,
    MESH_V2_POINTS = 478,
    MESH_MAX_SIZE = MESH_V2_SIZE,
    MESH_MAX_POINTS = MESH_V2_POINTS,
    MESH_MAX_BYTES = MESH_MAX_SIZE * MESH_MAX_SIZE * 3
};

typedef struct {
    rknn_context handle;
    bool initialized;
    uint32_t count;
    uint32_t elements[3];
    unsigned index[3]; /* Logical output slot -> runtime output index. */
    bool supports_fp16;
    unsigned size;     /* Input side length (320 det; 192 V1 or 256 V2 mesh). */
    unsigned points;   /* Landmark count (468 V1, 478 V2, 0 det). */
    unsigned bytes;    /* Input RGB byte size (size * size * 3). */
    bool unit_norm;    /* false: [-1, 1] (V1); true: [0, 1] (V2). */
} model_t;

typedef struct {
    int (*init)(rknn_context *, void *, uint32_t, uint32_t, rknn_init_extend *);
    int (*destroy)(rknn_context);
    int (*query)(rknn_context, rknn_query_cmd, void *, uint32_t);
    int (*inputs_set)(rknn_context, uint32_t, rknn_input *);
    int (*run)(rknn_context, rknn_run_extend *);
    int (*outputs_get)(rknn_context, uint32_t, rknn_output *, rknn_output_extend *);
    int (*outputs_release)(rknn_context, uint32_t, rknn_output *);
} api_t;

typedef struct {
    void *library;
    api_t api;
    model_t det, mesh;
    dv_detector_cfg_t cfg;
    bool use_fp16;
    uint16_t lut[256];
    uint8_t det_rgb[DET_SIZE * DET_SIZE * 3];
    uint8_t mesh_rgb[MESH_MAX_BYTES];
    uint16_t mesh_fp16[MESH_MAX_BYTES];
} detector_t;

typedef struct {
    const dv_raw10_view_t *raw;
    const dv_rgb_view_t *rgb;
    int w, h;
    uint64_t timestamp;
} image_t;

typedef struct {
    float xyz[MESH_MAX_POINTS][3];
    float logit;
    float aux; /* V2 secondary scalar (Identity_2); ignored except blank self-check disambiguation. */
} mesh_result_t;

static double now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0;
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static bool load_api(detector_t *ctx, const char *path) {
    ctx->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!ctx->library) {
        fprintf(stderr, "RKNN: %s\n", dlerror());
        return false;
    }
#define LOAD(member) \
    do { \
        void *symbol = dlsym(ctx->library, "rknn_" #member); \
        if (!symbol) { \
            fprintf(stderr, "RKNN: missing rknn_%s in %s\n", #member, path); \
            return false; \
        } \
        memcpy(&ctx->api.member, &symbol, sizeof(ctx->api.member)); \
    } while (0)
    LOAD(init);
    LOAD(destroy);
    LOAD(query);
    LOAD(inputs_set);
    LOAD(run);
    LOAD(outputs_get);
    LOAD(outputs_release);
#undef LOAD
    return true;
}

static bool load_model(detector_t *ctx, model_t *model, const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    long bytes = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
    if (bytes <= 0 || (unsigned long)bytes > UINT32_MAX || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return false;
    }
    void *data = malloc((size_t)bytes);
    bool read_ok = data && fread(data, 1, (size_t)bytes, file) == (size_t)bytes;
    fclose(file);
    model->initialized = read_ok && ctx->api.init(&model->handle, data, (uint32_t)bytes, 0, NULL) == 0;
    free(data);
    return model->initialized;
}

static bool output_shape(const rknn_tensor_attr *a, unsigned rows, unsigned cols) {
    if (a->n_dims == 0 || a->n_dims > 16 || a->n_elems != rows * cols)
        return false;
    unsigned dims[16], count = 0;
    for (unsigned i = 0; i < a->n_dims; ++i)
        if (a->dims[i] != 1)
            dims[count++] = a->dims[i];
    return (count == 0 && rows * cols == 1) ||
           (count == 1 && dims[0] == rows * cols) ||
           (count == 2 && dims[0] == rows && dims[1] == cols);
}

/* IEEE-754 binary16 LUT for FaceMesh V2 [0, 1] normalization: (float)i / 255.0f.
 * Matches numpy.float16(np.arange(256, dtype=np.float32) / 255.0) bit-for-bit. */
static void build_fp16_unit_lut(uint16_t lut[256]) {
    lut[0] = 0x0000u;
    lut[255] = 0x3c00u;
    for (unsigned i = 1; i < 255; ++i) {
        float v = (float)i / 255.0f;
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        uint32_t exp = (bits >> 23) & 0xffu;
        uint32_t mant = bits & 0x7fffffu;
        int h_exp = (int)exp - 127 + 15;
        if (h_exp >= 31) {
            lut[i] = 0x7c00u;
        } else if (h_exp > 0) {
            uint32_t h = ((uint32_t)h_exp << 10) | (mant >> 13);
            uint32_t rem = mant & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
                ++h;
            lut[i] = (uint16_t)h;
        } else if (h_exp >= -10) {
            uint32_t full_mant = mant | 0x800000u;
            unsigned shift = (unsigned)(14 - h_exp);
            uint32_t h = full_mant >> shift;
            uint32_t half = 1u << (shift - 1u);
            uint32_t rem = full_mant & ((1u << shift) - 1u);
            if (rem > half || (rem == half && (h & 1u)))
                ++h;
            lut[i] = (uint16_t)h;
        } else {
            lut[i] = 0x0000u;
        }
    }
}

static void pick_v2_scalars(const rknn_tensor_attr scalars[2],
                            const unsigned indices[2],
                            unsigned *slot1_idx,
                            unsigned *slot2_idx) {
    bool id1_0 = strstr(scalars[0].name, "Identity_1") != NULL;
    bool id1_1 = strstr(scalars[1].name, "Identity_1") != NULL;
    bool id2_0 = strstr(scalars[0].name, "Identity_2") != NULL;
    bool id2_1 = strstr(scalars[1].name, "Identity_2") != NULL;

    if (id1_0 && !id1_1 && !id2_0) {
        *slot1_idx = indices[0];
        *slot2_idx = indices[1];
        return;
    }
    if (id1_1 && !id1_0 && !id2_1) {
        *slot1_idx = indices[1];
        *slot2_idx = indices[0];
        return;
    }
    if (id2_1 && !id2_0 && !id1_1) {
        *slot1_idx = indices[0];
        *slot2_idx = indices[1];
        return;
    }
    if (id2_0 && !id2_1 && !id1_0) {
        *slot1_idx = indices[1];
        *slot2_idx = indices[0];
        return;
    }
    if (scalars[0].n_dims == 4 && scalars[1].n_dims == 2) {
        *slot1_idx = indices[0];
        *slot2_idx = indices[1];
        return;
    }
    if (scalars[1].n_dims == 4 && scalars[0].n_dims == 2) {
        *slot1_idx = indices[1];
        *slot2_idx = indices[0];
        return;
    }
    /* Fallback when names and ranks are both ambiguous: preserve runtime order;
     * self_check() verifies on the blank 128-gray image and swaps if inverted. */
    *slot1_idx = indices[0];
    *slot2_idx = indices[1];
}

static bool query_model(detector_t *ctx, model_t *model, bool mesh) {
    rknn_input_output_num io = {0};
    rknn_tensor_attr input = {0};
    if (ctx->api.query(model->handle, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0 ||
        io.n_input != 1 ||
        ctx->api.query(model->handle, RKNN_QUERY_INPUT_ATTR, &input, sizeof(input)) != 0 ||
        input.n_dims != 4 || input.dims[0] != 1)
        return false;

    unsigned side = 0;
    unsigned points = 0;
    if (!mesh) {
        if (io.n_output != 3 || input.n_elems != DET_SIZE * DET_SIZE * 3u)
            return false;
        side = DET_SIZE;
        model->count = 3;
        model->unit_norm = false;
    } else if (io.n_output == 2 && input.n_elems == MESH_V1_SIZE * MESH_V1_SIZE * 3u) {
        side = MESH_V1_SIZE;
        points = MESH_V1_POINTS;
        model->count = 2;
        model->unit_norm = false;
    } else if (io.n_output == 3 && input.n_elems == MESH_V2_SIZE * MESH_V2_SIZE * 3u) {
        side = MESH_V2_SIZE;
        points = MESH_V2_POINTS;
        model->count = 3;
        model->unit_norm = true;
    } else {
        return false;
    }
    model->size = side;
    model->points = points;
    model->bytes = side * side * 3u;

    bool nhwc = input.fmt == RKNN_TENSOR_NHWC && input.dims[1] == side &&
                input.dims[2] == side && input.dims[3] == 3;
    bool nchw = input.fmt == RKNN_TENSOR_NCHW && input.dims[1] == 3 &&
                input.dims[2] == side && input.dims[3] == side;
    if (!nhwc && !nchw)
        return false;
    /* Pass-through has no layout or stride conversion. UINT8 can use the
     * runtime's conversion for models with a different native input layout. */
    model->supports_fp16 = mesh && nhwc && input.type == RKNN_TENSOR_FLOAT16 &&
                           input.size == model->bytes * 2u &&
                           (!input.size_with_stride || input.size_with_stride == input.size);

    if (!mesh) {
        static const unsigned columns[3] = {4u, 2u, 10u};
        for (unsigned i = 0; i < 3u; ++i) {
            rknn_tensor_attr output = {.index = i};
            if (ctx->api.query(model->handle, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)) != 0)
                return false;
            unsigned slot = 0;
            for (; slot < 3u; ++slot)
                if (output_shape(&output, 4200u, columns[slot]))
                    break;
            if (slot == 3u || model->elements[slot])
                return false;
            model->index[slot] = i;
            model->elements[slot] = output.n_elems;
        }
        return true;
    }

    if (model->count == 2u) {
        for (unsigned i = 0; i < 2u; ++i) {
            rknn_tensor_attr output = {.index = i};
            if (ctx->api.query(model->handle, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)) != 0)
                return false;
            unsigned slot = 2u;
            if (output_shape(&output, points, 3u))
                slot = 0u;
            else if (output_shape(&output, 1u, 1u))
                slot = 1u;
            if (slot == 2u || model->elements[slot])
                return false;
            model->index[slot] = i;
            model->elements[slot] = output.n_elems;
        }
        return true;
    }

    /* FaceMesh V2 (3 outputs): 1 landmarks tensor (478x3) + 2 scalar tensors
     * (Identity_1 face presence logit [1,1,1,1] and Identity_2 auxiliary [1,1]). */
    bool found_landmarks = false;
    unsigned scalar_count = 0;
    rknn_tensor_attr scalars[2];
    unsigned scalar_indices[2] = {0, 0};
    for (unsigned i = 0; i < 3u; ++i) {
        rknn_tensor_attr output = {.index = i};
        if (ctx->api.query(model->handle, RKNN_QUERY_OUTPUT_ATTR, &output, sizeof(output)) != 0)
            return false;
        output.name[sizeof(output.name) - 1] = '\0';
        if (output_shape(&output, points, 3u)) {
            if (found_landmarks)
                return false;
            found_landmarks = true;
            model->index[0] = i;
            model->elements[0] = output.n_elems;
        } else if (output_shape(&output, 1u, 1u)) {
            if (scalar_count >= 2u)
                return false;
            scalars[scalar_count] = output;
            scalar_indices[scalar_count] = i;
            ++scalar_count;
        } else {
            return false;
        }
    }
    if (!found_landmarks || scalar_count != 2u)
        return false;
    pick_v2_scalars(scalars, scalar_indices, &model->index[1], &model->index[2]);
    model->elements[1] = 1u;
    model->elements[2] = 1u;
    return true;
}

static void detector_destroy(void *opaque) {
    detector_t *ctx = opaque;
    if (!ctx)
        return;
    if (ctx->mesh.initialized)
        ctx->api.destroy(ctx->mesh.handle);
    if (ctx->det.initialized)
        ctx->api.destroy(ctx->det.handle);
    if (ctx->library)
        dlclose(ctx->library);
    free(ctx);
}

static int detector_init(void **opaque, const dv_detector_cfg_t *cfg) {
    if (!opaque)
        return -1;
    *opaque = NULL;
    if (!cfg || !memchr(cfg->rknn_lib_path, 0, sizeof(cfg->rknn_lib_path)) ||
        !memchr(cfg->det_model_path, 0, sizeof(cfg->det_model_path)) ||
        !memchr(cfg->mesh_model_path, 0, sizeof(cfg->mesh_model_path)) ||
        !isfinite(cfg->det_score_thresh) || !isfinite(cfg->det_nms_thresh) ||
        !isfinite(cfg->mesh_flag_thresh))
        return -1;
    detector_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx)
        return -1;
    ctx->cfg = *cfg;
    const char *lib = cfg->rknn_lib_path[0] ? cfg->rknn_lib_path : "/oem/usr/lib/librknnrt.so";
    if (!load_api(ctx, lib) ||
        !load_model(ctx, &ctx->det, cfg->det_model_path) || !query_model(ctx, &ctx->det, false) ||
        !load_model(ctx, &ctx->mesh, cfg->mesh_model_path) || !query_model(ctx, &ctx->mesh, true)) {
        fprintf(stderr, "RKNN: unable to load or validate detector and mesh models\n");
        detector_destroy(ctx);
        return -1;
    }
    if (ctx->mesh.unit_norm)
        build_fp16_unit_lut(ctx->lut);
    else
        dv_raw10_build_fp16_norm_lut(ctx->lut);
    fprintf(stderr, "RKNN: loaded FaceMesh %s (%ux%u, %u pts, %u outputs, fp16=%s)\n",
            ctx->mesh.unit_norm ? "V2" : "V1", ctx->mesh.size, ctx->mesh.size,
            ctx->mesh.points, (unsigned)ctx->mesh.count,
            ctx->mesh.supports_fp16 ? "supported" : "no");
    *opaque = ctx;
    return 0;
}

/* 0: outputs acquired, 1: invalid result, -1: runtime failure. */
static int inference(detector_t *ctx, const model_t *model, void *data, unsigned bytes,
                     bool fp16, rknn_output outputs[3]) {
    rknn_input input = {0, data, bytes, fp16,
                        fp16 ? RKNN_TENSOR_FLOAT16 : RKNN_TENSOR_UINT8, RKNN_TENSOR_NHWC};
    for (unsigned i = 0; i < model->count; ++i)
        outputs[i] = (rknn_output){.index = i, .want_float = 1};
    if (ctx->api.inputs_set(model->handle, 1, &input) != 0 ||
        ctx->api.run(model->handle, NULL) != 0 ||
        ctx->api.outputs_get(model->handle, model->count, outputs, NULL) != 0)
        return -1;
    for (unsigned i = 0; i < model->count; ++i) {
        const rknn_output *out = &outputs[model->index[i]];
        const float *values = out->buf;
        if (!values || out->size != model->elements[i] * sizeof(float))
            goto invalid;
        for (unsigned j = 0; j < model->elements[i]; ++j)
            if (!isfinite(values[j]))
                goto invalid;
    }
    return 0;

invalid:
    return ctx->api.outputs_release(model->handle, model->count, outputs) == 0 ? 1 : -1;
}

static int run_mesh(detector_t *ctx, bool fp16, mesh_result_t *result) {
    void *data = ctx->mesh_rgb;
    unsigned bytes = ctx->mesh.bytes;
    if (fp16) {
        for (unsigned i = 0; i < ctx->mesh.bytes; ++i)
            ctx->mesh_fp16[i] = ctx->lut[ctx->mesh_rgb[i]];
        data = ctx->mesh_fp16;
        bytes = ctx->mesh.bytes * 2u;
    }
    rknn_output out[3];
    int rc = inference(ctx, &ctx->mesh, data, bytes, fp16, out);
    if (rc)
        return rc;
    memcpy(result->xyz, out[ctx->mesh.index[0]].buf,
           (size_t)ctx->mesh.points * 3u * sizeof(float));
    memcpy(&result->logit, out[ctx->mesh.index[1]].buf, sizeof(result->logit));
    if (ctx->mesh.count >= 3u)
        memcpy(&result->aux, out[ctx->mesh.index[2]].buf, sizeof(result->aux));
    else
        result->aux = 0.0f;
    return ctx->api.outputs_release(ctx->mesh.handle, ctx->mesh.count, out) == 0 ? 0 : -1;
}

static int self_check(void *opaque, char *err, size_t cap) {
    detector_t *ctx = opaque;
    const char *message = "";
    int rc = -1;
    if (!ctx) {
        message = "RKNN detector context is null";
        goto done;
    }
    ctx->use_fp16 = false;
    memset(ctx->det_rgb, 0, sizeof(ctx->det_rgb));
    rknn_output out[3];
    if (inference(ctx, &ctx->det, ctx->det_rgb, sizeof(ctx->det_rgb), false, out) != 0 ||
        ctx->api.outputs_release(ctx->det.handle, ctx->det.count, out) != 0) {
        message = "RetinaFace self-check failed";
        goto done;
    }
    memset(ctx->mesh_rgb, 128, ctx->mesh.bytes);
    mesh_result_t baseline, candidate;
    if (run_mesh(ctx, false, &baseline) != 0) {
        message = "FaceMesh UINT8 self-check failed";
        goto done;
    }
    /* V2 blank-gray sanity disambiguation: on a blank 128-gray image, Identity_1
     * (face presence logit) is strongly negative (~-14.5) while Identity_2 is ~1.0.
     * If an ambiguous model mapped them in reverse order, swap slots 1 and 2. */
    if (ctx->mesh.count == 3u && baseline.logit > 0.0f && baseline.aux < -2.0f) {
        unsigned tmp_idx = ctx->mesh.index[1];
        ctx->mesh.index[1] = ctx->mesh.index[2];
        ctx->mesh.index[2] = tmp_idx;
        uint32_t tmp_elems = ctx->mesh.elements[1];
        ctx->mesh.elements[1] = ctx->mesh.elements[2];
        ctx->mesh.elements[2] = tmp_elems;
        float tmp_val = baseline.logit;
        baseline.logit = baseline.aux;
        baseline.aux = tmp_val;
        fprintf(stderr,
                "RKNN: swapped FaceMesh V2 scalar outputs on blank self-check "
                "(slot1=output[%u] logit=%.3f, slot2=output[%u] aux=%.3f)\n",
                ctx->mesh.index[1], (double)baseline.logit,
                ctx->mesh.index[2], (double)baseline.aux);
    }
    rc = 0;
    if (ctx->cfg.use_fp16_pass_through) {
        if (!ctx->mesh.supports_fp16) {
            message = "FaceMesh FP16 pass-through disabled: incompatible input tensor";
        } else if (run_mesh(ctx, true, &candidate) != 0) {
            message = "FaceMesh FP16 pass-through disabled: self-check inference failed";
        } else {
            float diff = fabsf(candidate.logit - baseline.logit);
            for (unsigned i = 0; i < ctx->mesh.points; ++i)
                for (int j = 0; j < 3; ++j)
                    diff = fmaxf(diff, fabsf(candidate.xyz[i][j] - baseline.xyz[i][j]));
            /* V1 uses [-1, 1] norm with strict 1e-3f parity; V2 outputs 0..256px
             * coords with [0, 1] norm where 0.25f px is < 0.001 normalized. */
            float max_diff = ctx->mesh.unit_norm ? 0.25f : 1e-3f;
            ctx->use_fp16 = diff < max_diff;
            if (!ctx->use_fp16)
                message = "FaceMesh FP16 pass-through disabled: UINT8 comparison failed";
        }
    }

done:
    if (err && cap)
        snprintf(err, cap, "%s", message);
    if (*message)
        fprintf(stderr, "RKNN: %s\n", message);
    return rc;
}

static uint8_t luma(const uint8_t *rgb) {
    return (uint8_t)((9798u * rgb[0] + 19235u * rgb[1] + 3735u * rgb[2] + 16384u) >> 15);
}

static void sample_rgb(const dv_rgb_view_t *rgb, double x, double y, bool gray, uint8_t dst[3]) {
    if (x <= -1 || x >= rgb->width || y <= -1 || y >= rgb->height) {
        dst[0] = dst[1] = dst[2] = 128;
        return;
    }
    int ix = (int)floor(x), iy = (int)floor(y);
    double fx = x - ix, fy = y - iy;
    uint8_t pixels[4][3] = {{128, 128, 128}, {128, 128, 128},
                            {128, 128, 128}, {128, 128, 128}};
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            if ((unsigned)(ix+i) < (unsigned)rgb->width &&
                (unsigned)(iy+j) < (unsigned)rgb->height) {
                const uint8_t *p = rgb->rgb + ((size_t)(iy+j) * rgb->width + ix+i) * 3;
                if (gray)
                    memset(pixels[2*j+i], luma(p), 3);
                else
                    memcpy(pixels[2*j+i], p, 3);
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        double a = pixels[0][c] * (1 - fx) + pixels[1][c] * fx;
        double b = pixels[2][c] * (1 - fx) + pixels[3][c] * fx;
        dst[c] = (uint8_t)(a * (1 - fy) + b * fy + 0.5);
    }
}

static int prep_detector(detector_t *ctx, const image_t *im, float *scale, int *dx, int *dy) {
    if (im->raw && ctx->cfg.det_gray_input)
        return dv_raw10_extract_gray_letterbox(im->raw, DET_SIZE, 114, ctx->det_rgb, scale, dx, dy);
    double s = fmin((double)DET_SIZE / im->w, (double)DET_SIZE / im->h);
    int w = (int)(im->w * s), h = (int)(im->h * s);
    if (!w || !h)
        return -1;
    *scale = (float)s;
    *dx = (DET_SIZE - w) / 2;
    *dy = (DET_SIZE - h) / 2;
    memset(ctx->det_rgb, 114, sizeof(ctx->det_rgb));
    if (im->raw) {
        /* Write the scaled tile tightly, then move rows backwards into the letterbox. */
        if (dv_raw10_extract_preview_rgb(im->raw, w, h, ctx->det_rgb) != 0)
            return -1;
        for (int y = h - 1; y >= 0; --y) {
            uint8_t *row = ctx->det_rgb + ((y + *dy) * DET_SIZE) * 3;
            memmove(row + *dx * 3, ctx->det_rgb + y * w * 3, (size_t)w * 3);
            memset(row, 114, (size_t)*dx * 3);
            memset(row + (*dx + w) * 3, 114, (size_t)(DET_SIZE - *dx - w) * 3);
        }
        memset(ctx->det_rgb, 114, (size_t)*dy * DET_SIZE * 3);
        return 0;
    }
    double sx = (double)im->w / w, sy = (double)im->h / h;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            sample_rgb(im->rgb, fmin(im->w - 1, fmax(0, (x + 0.5) * sx - 0.5)),
                       fmin(im->h - 1, fmax(0, (y + 0.5) * sy - 0.5)), ctx->cfg.det_gray_input,
                       ctx->det_rgb + ((*dy + y) * DET_SIZE + *dx + x) * 3);
    return 0;
}

static bool valid_roi(const dv_roi_box_t *roi) {
    return roi && roi->valid && isfinite(roi->cx) && isfinite(roi->cy) &&
           isfinite(roi->size) && roi->size > 0 && isfinite(roi->angle_rad);
}

/* Canonical MediaPipe crop box, identical to NIR_facetracking
 * facemesh_engine.py::align_roi(): bbox center and side = 1.5 * max(w, h).
 * The previous eye-span override switched size between 1.5 * extent and
 * 3.5 * eye_span around 0.22 * extent, so a turning head made the crop (and
 * every mesh landmark) jump while the subject stood still. */
static dv_roi_box_t face_roi(double x0, double y0, double x1, double y1,
                             double right_x, double right_y, double left_x, double left_y) {
    double extent = fmax(x1 - x0, y1 - y0);
    double dx = left_x - right_x, dy = left_y - right_y;
    double eye_span = hypot(dx, dy);
    double angle = 0;
    if (dx > 0) {
        double raw = atan2(dy, dx);
        if (raw > 0.75)
            raw = 0.75;
        else if (raw < -0.75)
            raw = -0.75;
        /* On a steep profile the foreshortened eye line becomes noisy; fade
         * its angle out smoothly instead of snapping to zero at a threshold. */
        double gate = 0.18 * extent;
        double fade = gate > 0 ? fmin(1.0, eye_span / gate) : 0;
        fade = fade * fade * (3.0 - 2.0 * fade);
        angle = raw * fade;
    }

    dv_roi_box_t roi = {true, (float)((x0 + x1) * 0.5), (float)((y0 + y1) * 0.5),
                       (float)(1.5 * extent), (float)angle};
    roi.valid = valid_roi(&roi);
    return roi;
}

static dv_roi_box_t blend_roi(const dv_roi_box_t *base, dv_roi_box_t next, bool detector) {
    double dx = (double)next.cx - base->cx, dy = (double)next.cy - base->cy;
    double ds = (double)next.size - base->size;
    const double turn = 6.283185307179586;
    double da = remainder((double)next.angle_rad - base->angle_rad, turn);
    double size = base->size;
    /* Let full detection reacquire a distant or differently sized face. */
    if (detector && (hypot(dx, dy) > 0.25 * size || fabs(ds) > 0.45 * size || fabs(da) > 0.45))
        return next;
    /* Inside the deadband the crop would not move, so freeze it bit-exactly:
     * a still 192x192 input makes facemesh.rknn output perfectly still
     * landmarks instead of amplifying sub-pixel input jitter. */
    if (fabs(dx) < 0.025 * size && fabs(dy) < 0.025 * size &&
        fabs(ds) < 0.04 * size && fabs(da) < 0.04)
        return *base;
    double alpha = detector ? 0.35 : 0.50;
    next.cx = (float)(base->cx + alpha * dx);
    next.cy = (float)(base->cy + alpha * dy);
    next.size = (float)(base->size + alpha * ds);
    next.angle_rad = (float)remainder(base->angle_rad + alpha * da, turn);
    return next;
}

static void inverse_roi(const dv_roi_box_t *roi, int mesh_size, double cs, double sn,
                        double x, double y, double *u, double *v) {
    x = ((x + 0.5) / (double)mesh_size - 0.5) * roi->size;
    y = ((y + 0.5) / (double)mesh_size - 0.5) * roi->size;
    *u = roi->cx + x * cs - y * sn;
    *v = roi->cy + x * sn + y * cs;
}

enum { MESH_OK, MESH_LOST, MESH_INVALID };

static int detect_mesh(detector_t *ctx, const image_t *im, const dv_roi_box_t *roi,
                       float score, bool stabilize, dv_view_landmarks_t *out, dv_detect_timing_t *timing) {
    int mesh_size = (int)ctx->mesh.size;
    double start = now_ms(), cs = cos(roi->angle_rad), sn = sin(roi->angle_rad);
    if (im->raw) {
        if (dv_raw10_extract_roi_rgb(im->raw, roi, mesh_size, ctx->mesh_rgb) != 0)
            return -1;
    } else {
        for (int y = 0; y < mesh_size; ++y) {
            for (int x = 0; x < mesh_size; ++x) {
                double u, v;
                inverse_roi(roi, mesh_size, cs, sn, x, y, &u, &v);
                sample_rgb(im->rgb, u, v, false,
                           ctx->mesh_rgb + ((size_t)y * (size_t)mesh_size + (size_t)x) * 3u);
            }
        }
    }
    double ready = now_ms();
    timing->raw_to_roi_ms += ready - start;
    mesh_result_t mesh;
    int rc = run_mesh(ctx, ctx->use_fp16, &mesh);
    timing->mesh_ms += now_ms() - ready;
    if (rc) {
        if (ctx->use_fp16) {
            ctx->use_fp16 = false;
            fprintf(stderr, "RKNN: FaceMesh FP16 pass-through disabled after inference failure\n");
        }
        return rc < 0 ? -1 : MESH_INVALID;
    }
    float flag = (float)(1.0 / (1.0 + exp(-(double)mesh.logit)));
    if (flag < ctx->cfg.mesh_flag_thresh)
        return MESH_LOST;

    /* Both V1 (192x192, 468 pts) and V2 (256x256, 478 pts; verified on RV1126B
     * simulator) output landmark coordinates directly in ROI pixel space (0..size),
     * not normalized [0, 1]. Unproject the 468 canonical face-mesh points (0..467);
     * V2's extra 10 iris points (468..477) lie inside the eyes and are not needed
     * for FACE_INDICES or the outer face bounding box. */
    double uv[MESH_V1_POINTS][2];
    double x0 = INFINITY, y0 = INFINITY, x1 = -INFINITY, y1 = -INFINITY;
    for (int i = 0; i < MESH_V1_POINTS; ++i) {
        inverse_roi(roi, mesh_size, cs, sn, mesh.xyz[i][0], mesh.xyz[i][1], &uv[i][0], &uv[i][1]);
        x0 = fmin(x0, uv[i][0]);
        x1 = fmax(x1, uv[i][0]);
        y0 = fmin(y0, uv[i][1]);
        y1 = fmax(y1, uv[i][1]);
    }

    /* Image-left is the subject right eye in both RetinaFace and FaceMesh. */
    dv_roi_box_t next = face_roi(x0, y0, x1, y1,
                                (uv[133][0] + uv[33][0]) * 0.5,
                                (uv[133][1] + uv[33][1]) * 0.5,
                                (uv[362][0] + uv[263][0]) * 0.5,
                                (uv[362][1] + uv[263][1]) * 0.5);
    if (!next.valid)
        return MESH_INVALID;

    static const unsigned indices[] = {362, 263, 133, 33, 6, 197, 4, 358, 129, 291, 61, 11, 175, 280, 50};
    for (unsigned i = 0; i < sizeof(indices) / sizeof(indices[0]); ++i) {
        double u = uv[indices[i]][0], v = uv[indices[i]][1];
        out->pts25_uv[i][0] = u;
        out->pts25_uv[i][1] = v;
        out->pts25_conf[i] = flag;
        out->pts25_glare[i] = im->raw ? dv_raw10_point_glare_weight(im->raw, u, v)
                                     : dv_rgb_point_glare_weight(im->rgb, u, v);
    }
    out->face_ok = true;
    dv_ear_neck_preview(out, uv);
    out->face_score = score >= 0 ? score : flag;
    out->used_roi = *roi;
    out->next_roi_hint = stabilize ? blend_roi(roi, next, false) : next;
    return MESH_OK;
}

static int detect_full(detector_t *ctx, const image_t *im, const dv_roi_box_t *hint,
                       dv_view_landmarks_t *out,
                       dv_detect_timing_t *timing) {
    out->used_full_detector = true;
    float scale;
    int dx, dy;
    double start = now_ms();
    if (prep_detector(ctx, im, &scale, &dx, &dy) != 0)
        return -1;
    double ready = now_ms();
    timing->raw_to_roi_ms += ready - start;
    rknn_output outputs[3];
    int rc = inference(ctx, &ctx->det, ctx->det_rgb, sizeof(ctx->det_rgb), false, outputs);
    if (rc) {
        timing->det_ms += now_ms() - ready;
        return rc < 0 ? -1 : 0;
    }
    bool stabilize = valid_roi(hint);
    /* While tracking, accept weaker detections so a side profile is not lost
     * between full refreshes; the hint match below rejects background faces. */
    float score_thresh = stabilize ? fminf(ctx->cfg.det_score_thresh, 0.35f)
                                   : ctx->cfg.det_score_thresh;
    dv_face_box_t faces[8];
    int count = dv_retinaface_decode_and_nms(outputs[ctx->det.index[0]].buf,
                                             outputs[ctx->det.index[1]].buf,
                                             outputs[ctx->det.index[2]].buf, im->w, im->h,
                                             scale, dx, dy, score_thresh,
                                             ctx->cfg.det_nms_thresh, faces, 8);
    rc = ctx->api.outputs_release(ctx->det.handle, ctx->det.count, outputs);
    timing->det_ms += now_ms() - ready;
    if (rc != 0 || count < 0)
        return -1;
    if (count == 0) {
        out->face_evidence = DV_FACE_NONE;
        return 0;
    }
    int chosen = -1;
    bool ambiguous = false;
    if (stabilize) {
        /* Stick with the face nearest the tracker hint. A uniquely matched face
         * inside the hint gate is unambiguous even if a distant background object
         * or person appears elsewhere in the wide 4K view; >=2 faces inside the
         * hint gate is genuinely ambiguous. */
        double limit = 1.2 * (double)hint->size;
        double best = INFINITY;
        int hint_matches = 0;
        for (int i = 0; i < count; ++i) {
            double cx = ((double)faces[i].x1 + faces[i].x2) * 0.5;
            double cy = ((double)faces[i].y1 + faces[i].y2) * 0.5;
            double distance = hypot(cx - hint->cx, cy - hint->cy);
            if (distance <= limit) {
                ++hint_matches;
                if (distance < best) {
                    best = distance;
                    chosen = i;
                }
            }
        }
        ambiguous = (hint_matches >= 2) || (hint_matches == 0 && count > 1);
    } else {
        /* Unguided acquisition/recovery: find the largest foreground candidate,
         * and flag DV_FACE_MULTIPLE only when >=2 competing foreground faces
         * (high confidence and comparable area) are present so weak/tiny 4K
         * background false positives do not freeze single-person tracking. */
        double best = -1.0;
        double best_area = 0.0;
        for (int i = 0; i < count; ++i) {
            double w = (double)faces[i].x2 - faces[i].x1;
            double h = (double)faces[i].y2 - faces[i].y1;
            double area = (w > 0.0 && h > 0.0) ? (w * h) : 0.0;
            double weight = area * (double)faces[i].score;
            if (area > best_area)
                best_area = area;
            if (weight > best) {
                best = weight;
                chosen = i;
            }
        }
        float compete_thresh = fmaxf(ctx->cfg.det_score_thresh, 0.55f);
        int competing = 0;
        for (int i = 0; i < count; ++i) {
            double w = (double)faces[i].x2 - faces[i].x1;
            double h = (double)faces[i].y2 - faces[i].y1;
            double area = (w > 0.0 && h > 0.0) ? (w * h) : 0.0;
            if (faces[i].score >= compete_thresh && best_area > 0.0 &&
                area >= 0.20 * best_area) {
                ++competing;
            }
        }
        ambiguous = (competing >= 2);
    }
    out->face_evidence = ambiguous ? DV_FACE_MULTIPLE : DV_FACE_SINGLE;
    if (chosen < 0)
        return 0;
    const dv_face_box_t *face = &faces[chosen];
    dv_roi_box_t roi = face_roi(face->x1, face->y1, face->x2, face->y2,
                                face->kps5[0][0], face->kps5[0][1],
                                face->kps5[1][0], face->kps5[1][1]);
    if (roi.valid && stabilize)
        roi = blend_roi(hint, roi, true);
    return roi.valid && detect_mesh(ctx, im, &roi, face->score, stabilize, out, timing) < 0 ? -1 : 0;
}

static int detect(detector_t *ctx, const image_t *im, const dv_roi_box_t *hint, bool force,
                  dv_view_landmarks_t *out, dv_detect_timing_t *timing) {
    /* A caller may reuse out->next_roi_hint as this frame's input. */
    dv_roi_box_t roi = {0};
    if (hint)
        roi = *hint;
    dv_detect_timing_t elapsed = {0};
    if (timing)
        *timing = elapsed;
    if (!out)
        return -1;
    *out = (dv_view_landmarks_t){.image_w = im->w, .image_h = im->h, .timestamp_us = im->timestamp};
    if (!ctx || im->w <= 0 || im->h <= 0 ||
        (im->rgb && (!im->rgb->rgb || SIZE_MAX / 3 / (size_t)im->w < (size_t)im->h)))
        return -1;
    double start = now_ms();
    int rc = MESH_LOST;
    if (!force && valid_roi(&roi))
        rc = detect_mesh(ctx, im, &roi, -1, true, out, &elapsed);
    if (rc == 0 && out->face_ok)
        out->face_evidence = DV_FACE_MESH;
    if (rc == MESH_LOST)
        rc = detect_full(ctx, im, &roi, out, &elapsed);
    elapsed.total_ms = now_ms() - start;
    if (timing)
        *timing = elapsed;
    return rc < 0 ? -1 : 0;
}

static int detect_raw10(void *ctx, const dv_raw10_view_t *raw, const dv_roi_box_t *hint,
                        bool force, dv_view_landmarks_t *out, dv_detect_timing_t *timing) {
    image_t im = {.raw = raw};
    if (raw) {
        im.w = raw->width;
        im.h = raw->height;
        im.timestamp = raw->timestamp_us;
    }
    return detect(ctx, &im, hint, force, out, timing);
}

static int detect_rgb(void *ctx, const dv_rgb_view_t *rgb, const dv_roi_box_t *hint,
                      bool force, dv_view_landmarks_t *out, dv_detect_timing_t *timing) {
    image_t im = {.rgb = rgb};
    if (rgb) {
        im.w = rgb->width;
        im.h = rgb->height;
        im.timestamp = rgb->timestamp_us;
    }
    return detect(ctx, &im, hint, force, out, timing);
}

static bool uses_v2_fp16(const void *opaque) {
    const detector_t *ctx = (const detector_t *)opaque;
    return ctx && ctx->mesh.size == MESH_V2_SIZE && ctx->mesh.points == MESH_V2_POINTS &&
           ctx->use_fp16;
}

const dv_detector_ops_t *dv_rknn_detector_ops(void) {
    static const dv_detector_ops_t ops = {
        .name = "rknn",
        .init = detector_init,
        .destroy = detector_destroy,
        .self_check = self_check,
        .detect_raw10 = detect_raw10,
        .detect_rgb = detect_rgb,
        .uses_v2_fp16 = uses_v2_fp16,
    };
    return &ops;
}
