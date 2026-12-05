#ifdef __linux__
#define _POSIX_C_SOURCE 200809L
#endif
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Matches Rockchip rknn-toolkit2 v2.3.2 rknn_api.h exactly */
#define RKNN_SUCC 0
#define RKNN_MAX_DIMS 16
#define RKNN_MAX_NAME_LEN 256

#ifdef __arm__
typedef uint32_t rknn_context;
#else
typedef uint64_t rknn_context;
#endif

typedef enum _rknn_query_cmd {
    RKNN_QUERY_IN_OUT_NUM = 0,
    RKNN_QUERY_INPUT_ATTR = 1,
    RKNN_QUERY_OUTPUT_ATTR = 2,
    RKNN_QUERY_PERF_DETAIL = 3,
    RKNN_QUERY_PERF_RUN = 4,
    RKNN_QUERY_SDK_VERSION = 5,
    RKNN_QUERY_MEM_SIZE = 6
} rknn_query_cmd;

typedef enum _rknn_tensor_type {
    RKNN_TENSOR_FLOAT32 = 0,
    RKNN_TENSOR_FLOAT16 = 1,
    RKNN_TENSOR_INT8 = 2,
    RKNN_TENSOR_UINT8 = 3,
    RKNN_TENSOR_INT16 = 4,
    RKNN_TENSOR_UINT16 = 5,
    RKNN_TENSOR_INT32 = 6,
    RKNN_TENSOR_UINT32 = 7,
    RKNN_TENSOR_INT64 = 8,
    RKNN_TENSOR_BOOL = 9
} rknn_tensor_type;

typedef enum _rknn_tensor_qnt_type {
    RKNN_TENSOR_QNT_NONE = 0,
    RKNN_TENSOR_QNT_DFP = 1,
    RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC = 2
} rknn_tensor_qnt_type;

typedef enum _rknn_tensor_format {
    RKNN_TENSOR_NCHW = 0,
    RKNN_TENSOR_NHWC = 1,
    RKNN_TENSOR_NC1HWC2 = 2,
    RKNN_TENSOR_UNDEFINED = 3
} rknn_tensor_format;

typedef struct _rknn_input_output_num {
    uint32_t n_input;
    uint32_t n_output;
} rknn_input_output_num;

typedef struct _rknn_tensor_attr {
    uint32_t index;
    uint32_t n_dims;
    uint32_t dims[RKNN_MAX_DIMS];
    char name[RKNN_MAX_NAME_LEN];
    uint32_t n_elems;
    uint32_t size;
    rknn_tensor_format fmt;
    rknn_tensor_type type;
    rknn_tensor_qnt_type qnt_type;
    int8_t fl;
    int32_t zp;
    float scale;
    uint32_t w_stride;
    uint32_t size_with_stride;
    uint8_t pass_through;
    uint32_t h_stride;
} rknn_tensor_attr;

typedef struct _rknn_sdk_version {
    char api_version[256];
    char drv_version[256];
} rknn_sdk_version;

typedef struct _rknn_mem_size {
    uint32_t total_weight_size;
    uint32_t total_internal_size;
    uint64_t total_dma_allocated_size;
    uint32_t total_sram_size;
    uint32_t free_sram_size;
    uint32_t reserved[10];
} rknn_mem_size;

typedef struct _rknn_input {
    uint32_t index;
    void *buf;
    uint32_t size;
    uint8_t pass_through;
    rknn_tensor_type type;
    rknn_tensor_format fmt;
} rknn_input;

typedef struct _rknn_output {
    uint8_t want_float;
    uint8_t is_prealloc;
    uint32_t index;
    void *buf;
    uint32_t size;
} rknn_output;

typedef struct _rknn_init_extend rknn_init_extend;
typedef struct _rknn_run_extend rknn_run_extend;
typedef struct _rknn_output_extend rknn_output_extend;

typedef int (*fn_rknn_init)(rknn_context *, void *, uint32_t, uint32_t, rknn_init_extend *);
typedef int (*fn_rknn_destroy)(rknn_context);
typedef int (*fn_rknn_query)(rknn_context, rknn_query_cmd, void *, uint32_t);
typedef int (*fn_rknn_inputs_set)(rknn_context, uint32_t, rknn_input *);
typedef int (*fn_rknn_run)(rknn_context, rknn_run_extend *);
typedef int (*fn_rknn_outputs_get)(rknn_context, uint32_t, rknn_output *, rknn_output_extend *);
typedef int (*fn_rknn_outputs_release)(rknn_context, uint32_t, rknn_output *);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static const char *fmt_name(rknn_tensor_format f) {
    switch (f) {
        case RKNN_TENSOR_NCHW: return "NCHW";
        case RKNN_TENSOR_NHWC: return "NHWC";
        case RKNN_TENSOR_NC1HWC2: return "NC1HWC2";
        default: return "UNDEFINED";
    }
}

static const char *type_name(rknn_tensor_type t) {
    switch (t) {
        case RKNN_TENSOR_FLOAT32: return "FP32";
        case RKNN_TENSOR_FLOAT16: return "FP16";
        case RKNN_TENSOR_INT8: return "INT8";
        case RKNN_TENSOR_UINT8: return "UINT8";
        case RKNN_TENSOR_INT16: return "INT16";
        case RKNN_TENSOR_UINT16: return "UINT16";
        case RKNN_TENSOR_INT32: return "INT32";
        default: return "OTHER";
    }
}

static uint32_t dtype_elem_bytes(rknn_tensor_type t) {
    switch (t) {
        case RKNN_TENSOR_FLOAT32:
        case RKNN_TENSOR_INT32:
        case RKNN_TENSOR_UINT32:
            return 4;
        case RKNN_TENSOR_FLOAT16:
        case RKNN_TENSOR_INT16:
        case RKNN_TENSOR_UINT16:
            return 2;
        default:
            return 1;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.rknn> [iters] [librknnrt.so path]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    int iters = (argc >= 3) ? atoi(argv[2]) : 30;
    if (iters < 1) iters = 1;
    const char *lib_path = (argc >= 4) ? argv[3] : "/oem/usr/lib/librknnrt.so";

    void *dl = dlopen(lib_path, RTLD_LAZY);
    if (!dl) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", lib_path, dlerror());
        return 2;
    }

    fn_rknn_init p_init = (fn_rknn_init)dlsym(dl, "rknn_init");
    fn_rknn_destroy p_destroy = (fn_rknn_destroy)dlsym(dl, "rknn_destroy");
    fn_rknn_query p_query = (fn_rknn_query)dlsym(dl, "rknn_query");
    fn_rknn_inputs_set p_inputs_set = (fn_rknn_inputs_set)dlsym(dl, "rknn_inputs_set");
    fn_rknn_run p_run = (fn_rknn_run)dlsym(dl, "rknn_run");
    fn_rknn_outputs_get p_outputs_get = (fn_rknn_outputs_get)dlsym(dl, "rknn_outputs_get");
    fn_rknn_outputs_release p_outputs_release = (fn_rknn_outputs_release)dlsym(dl, "rknn_outputs_release");
    if (!p_init || !p_destroy || !p_query || !p_inputs_set || !p_run || !p_outputs_get || !p_outputs_release) {
        fprintf(stderr, "Missing RKNN symbol(s) in %s\n", lib_path);
        dlclose(dl);
        return 3;
    }

    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open model %s\n", model_path);
        dlclose(dl);
        return 4;
    }
    fseek(fp, 0, SEEK_END);
    long msize_l = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (msize_l <= 0) {
        fclose(fp);
        dlclose(dl);
        return 4;
    }
    uint8_t *mbuf = (uint8_t *)malloc((size_t)msize_l);
    if (!mbuf || fread(mbuf, 1, (size_t)msize_l, fp) != (size_t)msize_l) {
        free(mbuf);
        fclose(fp);
        dlclose(dl);
        return 4;
    }
    fclose(fp);

    rknn_context ctx = 0;
    double t_init0 = now_ms();
    int rc = p_init(&ctx, mbuf, (uint32_t)msize_l, 0, NULL);
    double init_ms = now_ms() - t_init0;
    free(mbuf);
    if (rc != RKNN_SUCC) {
        fprintf(stderr, "rknn_init failed: %d\n", rc);
        dlclose(dl);
        return 5;
    }

    rknn_sdk_version sdk_ver;
    memset(&sdk_ver, 0, sizeof(sdk_ver));
    rc = p_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver));
    if (rc != RKNN_SUCC) {
        fprintf(stderr, "rknn_query(SDK_VERSION) failed: %d\n", rc);
        p_destroy(ctx);
        dlclose(dl);
        return 6;
    }

    rknn_input_output_num io_num;
    memset(&io_num, 0, sizeof(io_num));
    rc = p_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (rc != RKNN_SUCC || io_num.n_input == 0 || io_num.n_output == 0 || io_num.n_output > 32) {
        fprintf(stderr, "rknn_query(IN_OUT_NUM) failed: rc=%d in=%u out=%u\n", rc, io_num.n_input, io_num.n_output);
        p_destroy(ctx);
        dlclose(dl);
        return 7;
    }

    rknn_tensor_attr in_attr;
    memset(&in_attr, 0, sizeof(in_attr));
    in_attr.index = 0;
    rc = p_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (rc != RKNN_SUCC) {
        fprintf(stderr, "rknn_query(INPUT_ATTR) failed: %d\n", rc);
        p_destroy(ctx);
        dlclose(dl);
        return 8;
    }

    rknn_mem_size mem_sz;
    memset(&mem_sz, 0, sizeof(mem_sz));
    int mem_rc = p_query(ctx, RKNN_QUERY_MEM_SIZE, &mem_sz, sizeof(mem_sz));

    /* Feed dummy UINT8 NHWC/NCHW buffer unless model expects float/int32 explicitly */
    rknn_tensor_type feed_type = RKNN_TENSOR_UINT8;
    if (in_attr.type == RKNN_TENSOR_INT32) feed_type = RKNN_TENSOR_INT32;
    else if (in_attr.type == RKNN_TENSOR_FLOAT32) feed_type = RKNN_TENSOR_UINT8;
    uint32_t feed_bytes = in_attr.n_elems * dtype_elem_bytes(feed_type);
    if (feed_bytes == 0 && in_attr.size > 0) feed_bytes = in_attr.size;
    void *in_buf = calloc(1, feed_bytes ? feed_bytes : 1);
    if (!in_buf) {
        p_destroy(ctx);
        dlclose(dl);
        return 9;
    }

    rknn_input inp;
    memset(&inp, 0, sizeof(inp));
    inp.index = 0;
    inp.buf = in_buf;
    inp.size = feed_bytes;
    inp.pass_through = 0;
    inp.type = feed_type;
    inp.fmt = (in_attr.fmt == RKNN_TENSOR_NCHW) ? RKNN_TENSOR_NCHW : RKNN_TENSOR_NHWC;

    rknn_output *outs = (rknn_output *)calloc(io_num.n_output, sizeof(rknn_output));
    double *latencies = (double *)malloc((size_t)iters * sizeof(double));
    if (!outs || !latencies) {
        free(outs); free(latencies); free(in_buf);
        p_destroy(ctx); dlclose(dl);
        return 10;
    }

    /* 5 warmups */
    for (int w = 0; w < 5; ++w) {
        for (uint32_t o = 0; o < io_num.n_output; ++o) {
            outs[o].want_float = 1;
            outs[o].is_prealloc = 0;
            outs[o].index = o;
        }
        rc = p_inputs_set(ctx, 1, &inp);
        if (rc != RKNN_SUCC) break;
        rc = p_run(ctx, NULL);
        if (rc != RKNN_SUCC) break;
        rc = p_outputs_get(ctx, io_num.n_output, outs, NULL);
        if (rc != RKNN_SUCC) break;
        p_outputs_release(ctx, io_num.n_output, outs);
    }
    if (rc != RKNN_SUCC) {
        fprintf(stderr, "Warmup inference failed: rc=%d\n", rc);
        free(outs); free(latencies); free(in_buf);
        p_destroy(ctx); dlclose(dl);
        return 11;
    }

    double sum_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        for (uint32_t o = 0; o < io_num.n_output; ++o) {
            outs[o].want_float = 1;
            outs[o].is_prealloc = 0;
            outs[o].index = o;
        }
        double t0 = now_ms();
        rc = p_inputs_set(ctx, 1, &inp);
        if (rc == RKNN_SUCC) rc = p_run(ctx, NULL);
        if (rc == RKNN_SUCC) rc = p_outputs_get(ctx, io_num.n_output, outs, NULL);
        double dt = now_ms() - t0;
        if (rc == RKNN_SUCC) p_outputs_release(ctx, io_num.n_output, outs);
        if (rc != RKNN_SUCC) {
            fprintf(stderr, "Timed inference failed at iter %d: rc=%d\n", i, rc);
            free(outs); free(latencies); free(in_buf);
            p_destroy(ctx); dlclose(dl);
            return 12;
        }
        latencies[i] = dt;
        sum_ms += dt;
    }

    qsort(latencies, (size_t)iters, sizeof(double), cmp_d);
    double p50 = latencies[iters / 2];
    int idx95 = (int)((iters - 1) * 0.95);
    double p95 = latencies[idx95];

    printf("{\n");
    printf("  \"model_path\": \"%s\",\n", model_path);
    printf("  \"model_bytes\": %ld,\n", msize_l);
    printf("  \"init_ms\": %.3f,\n", init_ms);
    printf("  \"sdk_api_version\": \"%s\",\n", sdk_ver.api_version);
    printf("  \"drv_version\": \"%s\",\n", sdk_ver.drv_version);
    printf("  \"n_input\": %u,\n", io_num.n_input);
    printf("  \"n_output\": %u,\n", io_num.n_output);
    printf("  \"input0_name\": \"%s\",\n", in_attr.name);
    printf("  \"input0_fmt\": \"%s\",\n", fmt_name(in_attr.fmt));
    printf("  \"input0_type\": \"%s\",\n", type_name(in_attr.type));
    printf("  \"input0_dims\": [");
    for (uint32_t d = 0; d < in_attr.n_dims; ++d) {
        printf("%u%s", in_attr.dims[d], (d + 1 < in_attr.n_dims) ? ", " : "");
    }
    printf("],\n");
    if (mem_rc == RKNN_SUCC) {
        printf("  \"weight_bytes\": %u,\n", mem_sz.total_weight_size);
        printf("  \"internal_bytes\": %u,\n", mem_sz.total_internal_size);
    }
    printf("  \"iters\": %d,\n", iters);
    printf("  \"mean_ms\": %.4f,\n", sum_ms / (double)iters);
    printf("  \"p50_ms\": %.4f,\n", p50);
    printf("  \"p95_ms\": %.4f\n", p95);
    printf("}\n");

    free(outs);
    free(latencies);
    free(in_buf);
    p_destroy(ctx);
    dlclose(dl);
    return 0;
}
