"""Offline RAW10 geometry and RKNN ABI tests. No models or board access required."""

import ctypes as C
from itertools import product
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest

from dualvision.nir25_live import FACE_INDICES, _glare


ROOT = Path(__file__).resolve().parents[2]
EDGE = ROOT / "edge" / "dualvisiond"
FLAGS = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-pthread"]
SOURCES = [EDGE / "raw10_roi.c", EDGE / "rknn_detector.c"]
U8 = C.POINTER(C.c_uint8)
FLOAT = C.POINTER(C.c_float)
PHASES = ("RG", "BG", "GB", "GR")
PATTERNS = np.array([[[0, 1], [1, 2]], [[2, 1], [1, 0]],
                     [[1, 2], [0, 1]], [[1, 0], [2, 1]]])


class Raw(C.Structure):
    _fields_ = [
        ("data", U8), ("data_bytes", C.c_size_t),
        ("width", C.c_int), ("height", C.c_int), ("stride", C.c_int),
        ("phase", C.c_int), ("flip", C.c_int),
        ("timestamp", C.c_uint64), ("seq", C.c_uint32),
    ]


class RGB(C.Structure):
    _fields_ = [
        ("data", U8), ("width", C.c_int), ("height", C.c_int),
        ("timestamp", C.c_uint64), ("seq", C.c_uint32),
    ]


class ROI(C.Structure):
    _fields_ = [("valid", C.c_bool), ("cx", C.c_float), ("cy", C.c_float),
                ("size", C.c_float), ("angle", C.c_float)]


class Face(C.Structure):
    _fields_ = [(name, C.c_float) for name in ("x1", "y1", "x2", "y2", "score")] + [
        ("kps", (C.c_float * 2) * 5)
    ]


class Landmarks(C.Structure):
    _fields_ = [
        ("face_ok", C.c_bool), ("full", C.c_bool), ("score", C.c_float),
        ("used_roi", ROI), ("next_roi", ROI), ("points", (C.c_double * 2) * 25),
        ("confidence", C.c_double * 25), ("glare", C.c_double * 25),
        ("width", C.c_int), ("height", C.c_int), ("timestamp", C.c_uint64),
    ]


class Config(C.Structure):
    _fields_ = [
        ("det_model", C.c_char * 256), ("mesh_model", C.c_char * 256),
        ("library", C.c_char * 256), ("score", C.c_float), ("nms", C.c_float),
        ("flag", C.c_float), ("fp16", C.c_bool), ("gray", C.c_bool),
    ]


class Ops(C.Structure):
    _fields_ = [
        ("name", C.c_char_p),
        ("init", C.CFUNCTYPE(C.c_int, C.POINTER(C.c_void_p), C.POINTER(Config))),
        ("destroy", C.CFUNCTYPE(None, C.c_void_p)),
        ("self_check", C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_char_p, C.c_size_t)),
        *[(name, C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(view), C.POINTER(ROI),
                            C.c_bool, C.POINTER(Landmarks), C.c_void_p))
          for name, view in (("raw", Raw), ("rgb", RGB))],
    ]


def compile_clean(command):
    result = subprocess.run([str(arg) for arg in command], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not result.stderr, result.stderr


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    lib = tmp_path_factory.mktemp("npu") / "pipeline.so"
    compile_clean(["clang", *FLAGS, *SOURCES, "-lm", "-o", lib])
    api = C.CDLL(str(lib))
    signatures = {
        "dv_raw10_build_fp16_norm_lut": (None, C.POINTER(C.c_uint16)),
        "dv_raw10_extract_roi_rgb": (C.c_int, C.POINTER(Raw), C.POINTER(ROI), C.c_int, U8),
        "dv_raw10_extract_preview_rgb": (C.c_int, C.POINTER(Raw), C.c_int, C.c_int, U8),
        "dv_raw10_extract_gray_letterbox": (
            C.c_int, C.POINTER(Raw), C.c_int, C.c_uint8, U8, FLOAT,
            C.POINTER(C.c_int), C.POINTER(C.c_int),
        ),
        "dv_raw10_point_glare_weight": (C.c_double, C.POINTER(Raw), C.c_double, C.c_double),
        "dv_rgb_point_glare_weight": (C.c_double, C.POINTER(RGB), C.c_double, C.c_double),
        "dv_retinaface_decode_and_nms": (
            C.c_int, FLOAT, FLOAT, FLOAT, C.c_int, C.c_int, C.c_float,
            C.c_int, C.c_int, C.c_float, C.c_float, C.POINTER(Face), C.c_int,
        ),
        "dv_rknn_detector_ops": (C.POINTER(Ops),),
    }
    for name, (result, *args) in signatures.items():
        fn = getattr(api, name)
        fn.restype = result
        fn.argtypes = args
    return api


def test_armv7_compiles_without_warnings(tmp_path):
    lib = tmp_path / "pipeline-arm.so"
    compile_clean(["zig", "cc", "-target", "arm-linux-gnueabihf.2.31",
                   "-mcpu=cortex_a53+neon+vfp4", *FLAGS, *SOURCES, "-lm", "-ldl", "-o", lib])
    elf = lib.read_bytes()
    assert elf[:6] == b"\x7fELF\x01\x01"
    assert int.from_bytes(elf[18:20], "little") == 40  # EM_ARM


def test_fp16_lut_is_bit_exact(pipeline):
    result = (C.c_uint16 * 256)()
    pipeline.dv_raw10_build_fp16_norm_lut(result)
    reference = np.float16(np.arange(256, dtype=np.float32) / 127.5 - 1.0).view(np.uint16)
    assert np.max(np.abs(np.array(result, dtype=np.int32) - reference)) == 0


def pack(mosaic, phase, flip=0):
    h, w = mosaic.shape
    y, x = np.indices((h, w))
    # Include nonzero low bits and row padding to detect wrong unpacking.
    samples = (mosaic.astype(np.uint16) << 2) + (x + 2*y) % 4
    groups = np.pad(samples, ((0, 0), (0, -w % 4))).reshape(h, -1, 4)
    packed = np.full((h, groups.shape[1] * 5 + 7), 0xdf, dtype=np.uint8)
    blocks = packed[:, :-7].reshape(h, -1, 5)
    # Rockchip RKCIF compact RAW10 LE40 layout: p0[0..9], p1[10..19], p2[20..29], p3[30..39].
    p0 = groups[:, :, 0]
    p1 = groups[:, :, 1]
    p2 = groups[:, :, 2]
    p3 = groups[:, :, 3]
    blocks[:, :, 0] = p0 & 0xff
    blocks[:, :, 1] = ((p0 >> 8) & 0x03) | ((p1 & 0x3f) << 2)
    blocks[:, :, 2] = ((p1 >> 6) & 0x0f) | ((p2 & 0x0f) << 4)
    blocks[:, :, 3] = ((p2 >> 4) & 0x3f) | ((p3 & 0x03) << 6)
    blocks[:, :, 4] = (p3 >> 2) & 0xff
    raw = Raw(packed.ctypes.data_as(U8), packed.nbytes, w, h, packed.shape[1],
              phase, flip, 867, 4)
    raw.owner = packed
    return raw


def demosaic_reference(mosaic, phase):
    """Channel masks convolved with the bilinear Bayer kernels."""
    h, w = mosaic.shape
    y, x = np.indices((h, w))
    channels = PATTERNS[phase, y % 2, x % 2]
    kernels = [
        np.outer([1, 2, 1], [1, 2, 1]),
        np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]),
    ]
    rgb = []
    for channel in range(3):
        mask = (channels == channel).astype(np.float32)
        kernel = kernels[channel == 1].astype(np.float32)
        num = cv2.filter2D(mask * mosaic, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        den = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        rgb.append(np.floor(num / den + 0.5).astype(np.uint8))
    return np.stack(rgb, axis=-1)


def bilinear_reference(image, x, y, border=128):
    h, w = image.shape[:2]
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    result = np.zeros((*x.shape, image.shape[-1]))
    for dx, dy in product(range(2), repeat=2):
        ix, iy = xi + dx, yi + dy
        pixels = image[iy.clip(0, h - 1), ix.clip(0, w - 1)]
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        weights = (fx if dx else 1-fx) * (fy if dy else 1-fy)
        result += np.where(valid[..., None], pixels, border) * weights[..., None]
    return np.floor(result + 0.5).astype(np.uint8)


def inverse_roi(roi, x, y, size):
    cos, sin = np.cos(float(roi.angle)), np.sin(float(roi.angle))
    u, v = (x / (size - 1) - 0.5) * roi.size, (y / (size - 1) - 0.5) * roi.size
    return roi.cx + u*cos - v*sin, roi.cy + u*sin + v*cos


@pytest.mark.parametrize("phase", range(4), ids=PHASES)
@pytest.mark.parametrize("flip", [0, 1])
def test_raw10_bayer_crop_letterbox_and_preview(pipeline, phase, flip):
    mosaic = np.random.default_rng(57).integers(0, 256, (23, 38), dtype=np.uint8)
    raw = pack(mosaic, phase, flip)
    rgb = demosaic_reference(mosaic, phase)
    if flip:
        rgb = rgb[::-1, ::-1]

    crop = np.empty((19, 19, 3), dtype=np.uint8)
    y, x = np.indices(crop.shape[:2])
    for angle in (0, 0.33, -0.71):
        roi = ROI(True, 8.7, 11.2, 22.35, angle)
        assert pipeline.dv_raw10_extract_roi_rgb(raw, roi, 19, crop.ctypes.data_as(U8)) == 0
        u, v = inverse_roi(roi, x, y, 19)
        np.testing.assert_array_equal(crop, bilinear_reference(rgb, u, v))

    n = 17
    scale, dx, dy = C.c_float(), C.c_int(), C.c_int()
    canvas = np.empty((n, n, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_gray_letterbox(
        raw, n, 114, canvas.ctypes.data_as(U8), C.byref(scale), C.byref(dx), C.byref(dy)
    ) == 0
    h, w = mosaic.shape
    s = min(n / w, n / h)
    nw, nh = int(w*s), int(h*s)
    px, py = (n-nw)//2, (n-nh)//2
    assert (scale.value, dx.value, dy.value) == (np.float32(s), px, py)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    expected = np.full_like(canvas, 114)
    expected[py:py+nh, px:px+nw] = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR_EXACT)[..., None]
    np.testing.assert_allclose(canvas.astype(int), expected, atol=1, rtol=0)

    preview = np.empty((nh, nw, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_preview_rgb(raw, nw, nh, preview.ctypes.data_as(U8)) == 0
    expected_preview = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR_EXACT)
    np.testing.assert_allclose(preview.astype(int), expected_preview, atol=1, rtol=0)


@pytest.mark.parametrize("width", [960, 961])
@pytest.mark.parametrize("color", [(155, 150, 110), (255, 255, 255), (245, 185, 150), (254, 233, 220)])
def test_glare_parity(pipeline, width, color):
    phase = 3
    y, x = np.indices((13, width))
    channels = PATTERNS[phase, y % 2, x % 2]
    mosaic = np.array(color, dtype=np.uint8)[channels]
    raw = pack(mosaic, phase, 1)
    image = np.ascontiguousarray(demosaic_reference(mosaic, phase)[::-1, ::-1])
    rgb = RGB(image.ctypes.data_as(U8), width, 13, 0, 0)
    points = np.array([[1.5, 2.5], [width-0.125, 12.8], [1, 4], [-.1, 0], [np.nan, 2]])
    weights = _glare(image[:, :, ::-1], points, np.ones(len(points)))
    for (u, v), expected in zip(points, weights):
        assert pipeline.dv_raw10_point_glare_weight(raw, u, v) == expected
        assert pipeline.dv_rgb_point_glare_weight(rgb, u, v) == expected


def test_glare_patch_radius_and_fraction(pipeline):
    for width in (960, 961):
        pixels = np.full((13, width, 3), 225, dtype=np.uint8)
        rgb = RGB(pixels.ctypes.data_as(U8), width, 13, 0, 0)
        points = np.array([[8.5, 6]])
        pixels[6, 11] = (250, 180, 180)
        assert pipeline.dv_rgb_point_glare_weight(rgb, *points[0]) == (1 if width == 960 else 0)
        pixels[6, 11] = 225
        pixels[5:8, 7:9, 0] = 255
        expected = _glare(pixels[:, :, ::-1], points, np.ones(1))[0]
        assert pipeline.dv_rgb_point_glare_weight(rgb, *points[0]) == expected


def retinaface_reference(loc, conf, landm, width, height, scale, dx, dy):
    # Zoo RetinaFace prior order, box_decode, landm_decode, and inclusive NMS.
    priors = np.array([
        ((x + .5)*step/320, (y + .5)*step/320, size/320, size/320)
        for step, sizes in zip((8, 16, 32), ((16, 32), (64, 128), (256, 512)))
        for y, x in product(range(320//step), repeat=2)
        for size in sizes
    ], dtype=np.float32)
    center = priors[:, :2] + loc[:, :2] * .1 * priors[:, 2:]
    box_size = priors[:, 2:] * np.exp(loc[:, 2:] * .2)
    boxes = np.column_stack((center - box_size/2, center + box_size/2)) * 320
    kps = (priors[:, None, :2] + landm.reshape(-1, 5, 2) * .1 * priors[:, None, 2:]) * 320
    boxes = np.clip((boxes - [dx, dy, dx, dy]) / scale, 0, [width-1, height-1]*2)
    kps = np.clip((kps - [dx, dy]) / scale, 0, [width-1, height-1])
    scores = conf[:, 1].copy()
    if np.any((conf < 0) | (conf > 1)):
        scores = 1 / (1 + np.exp(conf[:, 0] - conf[:, 1]))
    order = np.flatnonzero(scores > .45)
    order = order[np.argsort(scores[order])[::-1]]
    keep = []
    area = np.prod(boxes[:, 2:] - boxes[:, :2] + 1, axis=1)
    while order.size:
        idx, others = order[0], order[1:]
        keep.append(idx)
        tl = np.maximum(boxes[idx, :2], boxes[others, :2])
        br = np.minimum(boxes[idx, 2:], boxes[others, 2:])
        inter = np.prod(np.maximum(0, br-tl+1), axis=1)
        order = others[inter / (area[idx] + area[others] - inter) <= .4]
    return [(boxes[i], kps[i], scores[i]) for i in keep]


@pytest.mark.parametrize("logits", [False, True], ids=["probabilities", "logits"])
def test_decode_and_nms_anchor_levels(pipeline, logits):
    loc = np.zeros((4200, 4), dtype=np.float32)
    conf = np.zeros((4200, 2), dtype=np.float32)
    landm = np.zeros((4200, 10), dtype=np.float32)
    # Overlapping anchors at one cell (32px vs inflated 16px), a partially
    # clipped candidate, and one face at each coarser pyramid level.
    high = [2*(19*40+17), 2*(19*40+17)+1, 2*(36*40+4), 3200+2*(8*20+10), 4080]
    conf[high] = [(0, .98), (.09, .91), (.2, .8), (.3, .7), (.4, .6)]
    if logits:
        conf[:, 0] = 2
        conf[:, 1] = np.log(np.maximum(conf[:, 1], 1e-4) / (1 - conf[:, 1])) + 2
    loc[high[0], 2:] = np.log(2)/.2
    loc[high[2:]] = [0.2, -0.1, -0.4, 0.3]
    landm[high] = np.linspace(-2, 2, 10, dtype=np.float32)
    ptr = [array.ctypes.data_as(FLOAT) for array in (loc, conf, landm)]
    faces = (Face * 8)()
    args = (3840, 2160, np.float32(320/3840), 0, 70)
    expected = retinaface_reference(loc, conf, landm, *args)
    count = pipeline.dv_retinaface_decode_and_nms(*ptr, *args, .45, .4, faces, len(faces))
    assert count == len(expected) == 4
    for face, (box, kps, score) in zip(faces, expected):
        np.testing.assert_allclose([face.x1, face.y1, face.x2, face.y2], box, atol=9e-4, rtol=0)
        np.testing.assert_allclose(np.array(face.kps), kps, atol=9e-4, rtol=0)
        assert face.score == pytest.approx(score)
    assert pipeline.dv_retinaface_decode_and_nms(*ptr, *args, .45, .4, faces, 2) == 2



MOCK = r"""
static float loc[4200][4], conf[4200][2], kps[4200][10];
static float points[468][3], flag;
static unsigned det_calls, mesh_calls, fp16_calls, lose_next, bad_next;
static unsigned fp16_mismatch, uint8_mesh, pass_through;
static unsigned active[3], acquired[3];
static float eye_centers[4];
static unsigned custom_eyes, crop_pixel;
static unsigned background_kind;
static float det_span = -1;
static float det_score = 0.97f;
unsigned mock_crop_pixel(void) { return crop_pixel; }
void mock_eyes(float rx, float ry, float lx, float ly) {
    eye_centers[0] = rx;
    eye_centers[1] = ry;
    eye_centers[2] = lx;
    eye_centers[3] = ly;
    custom_eyes = 1;
}
void mock_default_eyes(void) { custom_eyes = 0; }
void mock_background(unsigned kind) { background_kind = kind; }
void mock_det_span(float span) { det_span = span; }
void mock_det_score(float score) { det_score = score; }

void mock_mode(unsigned mode) {
    fp16_mismatch = mode == 1;
    uint8_mesh = mode == 2;
}
void mock_reset(void) { det_calls = mesh_calls = fp16_calls = 0; }
void mock_drop(void) { lose_next = 1; }
void mock_nan(void) { bad_next = 1; }
unsigned mock_det_calls(void) { return det_calls; }
unsigned mock_mesh_calls(void) { return mesh_calls; }
unsigned mock_fp16_calls(void) { return fp16_calls; }

int rknn_init(rknn_context *ctx, void *data, uint32_t size, uint32_t flags,
              rknn_init_extend *ext) {
    if (size != 1 || flags || ext)
        return -1;
    char id = *(const char *)data;
    if (id != 'D' && id != 'M')
        return -1;
    *ctx = id == 'D' ? 1 : 2;
    active[*ctx] = 1;
    return 0;
}

int rknn_destroy(rknn_context ctx) {
    if (!active[ctx] || acquired[ctx])
        abort();
    active[ctx] = 0;
    return 0;
}

int rknn_query(rknn_context ctx, rknn_query_cmd cmd, void *data, uint32_t size) {
    unsigned side = ctx == 1 ? 320 : 192;
    if (!active[ctx])
        return -1;
    if (cmd == RKNN_QUERY_IN_OUT_NUM && size == sizeof(rknn_input_output_num)) {
        *(rknn_input_output_num *)data = (rknn_input_output_num){1, ctx == 1 ? 3u : 2u};
        return 0;
    }
    if (size != sizeof(rknn_tensor_attr))
        return -1;
    rknn_tensor_attr *a = data;
    if (cmd == RKNN_QUERY_INPUT_ATTR && a->index == 0) {
        a->n_dims = 4;
        a->dims[0] = 1;
        a->dims[1] = a->dims[2] = side;
        a->dims[3] = 3;
        a->fmt = RKNN_TENSOR_NHWC;
        a->type = ctx == 1 || uint8_mesh ? RKNN_TENSOR_UINT8 : RKNN_TENSOR_FLOAT16;
        a->n_elems = side * side * 3;
        a->size_with_stride = a->size = a->n_elems * (a->type == RKNN_TENSOR_UINT8 ? 1 : 2);
        return 0;
    }
    if (cmd != RKNN_QUERY_OUTPUT_ATTR || a->index >= (ctx == 1 ? 3u : 2u))
        return -1;
    /* Use reordered outputs to exercise mapping by queried attributes. */
    static const unsigned det_cols[] = {10, 2, 4};
    a->n_dims = 3;
    a->dims[0] = 1;
    a->dims[1] = ctx == 1 ? 4200 : (a->index ? 468 : 1);
    a->dims[2] = ctx == 1 ? det_cols[a->index] : (a->index ? 3 : 1);
    a->n_elems = a->dims[1] * a->dims[2];
    a->size = a->n_elems * sizeof(float);
    a->type = RKNN_TENSOR_FLOAT32;
    return 0;
}

int rknn_inputs_set(rknn_context ctx, uint32_t count, rknn_input *input) {
    unsigned side = ctx == 1 ? 320 : 192;
    if (!active[ctx] || count != 1 || input->index || !input->buf ||
        input->fmt != RKNN_TENSOR_NHWC || acquired[ctx])
        return -1;
    pass_through = input->pass_through;
    if (pass_through) {
        uint16_t first = *(const uint16_t *)input->buf;
        if (ctx != 2 || uint8_mesh || input->type != RKNN_TENSOR_FLOAT16 ||
            input->size != side * side * 6 || first != 0x1c04)
            return -1;
        ++fp16_calls;
    } else if (input->type != RKNN_TENSOR_UINT8 || input->size != side * side * 3) {
        return -1;
    }
    if (ctx == 2 && !pass_through)
        crop_pixel = ((const uint8_t *)input->buf)[(66 * 192 + 54) * 3];
    return 0;
}

int rknn_run(rknn_context ctx, rknn_run_extend *ext) {
    if (ext)
        return -1;
    if (ctx == 1)
        ++det_calls;
    else
        ++mesh_calls;
    return 0;
}

int rknn_outputs_get(rknn_context ctx, uint32_t count, rknn_output *out, rknn_output_extend *ext) {
    if (ext || count != (ctx == 1 ? 3u : 2u) || acquired[ctx])
        return -1;
    for (unsigned i = 0; i < count; ++i)
        if (!out[i].want_float || out[i].index != i || out[i].is_prealloc)
            return -1;
    if (ctx == 1) {
        const unsigned anchor = 2 * (19 * 40 + 18) + 1;
        for (unsigned i = 0; i < 4200; ++i) {
            conf[i][0] = 1;
            conf[i][1] = 0;
        }
        conf[anchor][0] = 1 - det_score;
        conf[anchor][1] = det_score;
        float kx = 2, ky = 1.5f;
        if (det_span >= 0) {
            kx = det_span / 6.4f;
            ky = 0.75f * kx;
        }
        kps[anchor][0] = -kx;
        kps[anchor][1] = 0;
        kps[anchor][2] = kx;
        kps[anchor][3] = ky;
        if (background_kind) {
            /* Far-away higher-score decoy: kind 1 = 64px box, kind 2 = 16px box. */
            unsigned bg = background_kind == 1 ? 3200 + 2 * (4 * 20 + 4)
                                               : 2 * (6 * 40 + 6);
            conf[bg][0] = 0.01f;
            conf[bg][1] = 0.99f;
        }
        out[0].buf = kps;
        out[0].size = sizeof(kps);
        out[1].buf = conf;
        out[1].size = sizeof(conf);
        out[2].buf = loc;
        out[2].size = sizeof(loc);
    } else {
        for (unsigned i = 0; i < 468; ++i) {
            points[i][0] = 48 + i % 47;
            points[i][1] = 60 + i % 73;
        }
        if (custom_eyes) {
            const unsigned eyes[] = {33, 133, 263, 362};
            for (unsigned i = 0; i < 4; ++i) {
                points[eyes[i]][0] = eye_centers[i & 2] + (i & 1 ? 3 : -3);
                points[eyes[i]][1] = eye_centers[(i & 2) + 1];
            }
        }
        flag = lose_next ? -10 : 4;
        lose_next = 0;
        if (bad_next) {
            points[0][2] = NAN;
            bad_next = 0;
        } else {
            points[0][2] = pass_through && fp16_mismatch ? 0.002f : 0;
        }
        out[0].buf = &flag;
        out[0].size = sizeof(flag);
        out[1].buf = points;
        out[1].size = sizeof(points);
    }
    acquired[ctx] = 1;
    return 0;
}

int rknn_outputs_release(rknn_context ctx, uint32_t count, rknn_output *out) {
    if (!acquired[ctx] || !out || count != (ctx == 1 ? 3u : 2u))
        return -1;
    acquired[ctx] = 0;
    return 0;
}
"""


@pytest.fixture(scope="module")
def mock_runtime(tmp_path_factory):
    path = tmp_path_factory.mktemp("rknn")
    src, lib = path / "mock.c", path / "mock.so"
    probe = (ROOT / "edge" / "rv1126b_rknn_probe.c").read_text()
    # The mock uses the ABI from the independent probe, including platform
    # context width and tensor attribute alignment.
    src.write_text(probe.split("static double now_ms", 1)[0] + MOCK)
    compile_clean(["clang", *FLAGS, src, "-o", lib])
    lib_api = C.CDLL(str(lib))
    lib_api.mock_eyes.argtypes = [C.c_float] * 4
    lib_api.mock_eyes.restype = None
    lib_api.mock_background.argtypes = [C.c_uint]
    lib_api.mock_background.restype = None
    lib_api.mock_det_span.argtypes = [C.c_float]
    lib_api.mock_det_span.restype = None
    lib_api.mock_det_score.argtypes = [C.c_float]
    lib_api.mock_det_score.restype = None
    det, mesh = path / "det.rknn", path / "mesh.rknn"
    det.write_bytes(b"D")
    mesh.write_bytes(b"M")
    return lib_api, Config(bytes(det), bytes(mesh), bytes(lib), .45, .4, .1, True, True)


def check_mesh_landmarks(result, roi, score):
    assert result.face_ok
    assert result.score == pytest.approx(score)
    indices = np.asarray(FACE_INDICES)
    x, y = inverse_roi(roi, 48 + indices % 47, 60 + indices % 73, 192)
    np.testing.assert_allclose(np.array(result.points)[:15], np.column_stack((x, y)), atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.confidence[:15], 1/(1+np.exp(-4)), atol=1e-7, rtol=0)
    assert result.confidence[15:] == [0]*10
    assert result.glare[:15] == [1]*15
    assert result.next_roi.valid
    base = roi_values(roi)
    expected = blend_roi_model(base, mesh_target_roi(base), False)
    np.testing.assert_allclose(roi_values(result.next_roi), expected, atol=2e-5)


def roi_values(roi):
    return np.array([roi.cx, roi.cy, roi.size, roi.angle])


def inverse_roi4(values, x, y, size=192):
    cx, cy, side, angle = values
    cos, sin = np.cos(angle), np.sin(angle)
    u, v = (x / (size - 1) - 0.5) * side, (y / (size - 1) - 0.5) * side
    return cx + u*cos - v*sin, cy + u*sin + v*cos


def forward_roi4(values, native):
    cs, sn = np.cos(values[3]), np.sin(values[3])
    return ((np.asarray(native) - values[:2]) @ [[cs, -sn], [sn, cs]]
            / values[2] + .5) * 191


def face_roi_model(x0, y0, x1, y1, right, left):
    """Python mirror of rknn_detector.c::face_roi() (canonical align_roi box)."""
    extent = max(x1 - x0, y1 - y0)
    dx, dy = left[0] - right[0], left[1] - right[1]
    span = np.hypot(dx, dy)
    angle = 0.0
    if dx > 0:
        raw = min(max(np.arctan2(dy, dx), -0.75), 0.75)
        gate = 0.18 * extent
        fade = min(1.0, span / gate) if gate > 0 else 0.0
        fade = fade * fade * (3.0 - 2.0 * fade)
        angle = raw * fade
    return np.array([(x0 + x1) * .5, (y0 + y1) * .5, 1.5 * extent, angle])


def blend_roi_model(base, nxt, detector):
    """Python mirror of rknn_detector.c::blend_roi()."""
    dx, dy = nxt[0] - base[0], nxt[1] - base[1]
    ds = nxt[2] - base[2]
    da = math.remainder(nxt[3] - base[3], 2 * math.pi)
    size = base[2]
    if detector and (np.hypot(dx, dy) > .25 * size or abs(ds) > .45 * size or abs(da) > .45):
        return np.array(nxt, dtype=float)
    if abs(dx) < .025 * size and abs(dy) < .025 * size and \
            abs(ds) < .04 * size and abs(da) < .04:
        return np.array(base, dtype=float)
    alpha = .35 if detector else .50
    return np.array([base[0] + alpha * dx, base[1] + alpha * dy,
                     base[2] + alpha * ds,
                     math.remainder(base[3] + alpha * da, 2 * math.pi)])


def mesh_target_roi(values, eyes=None):
    """Mesh-derived canonical ROI for the mock's synthetic 468-point cloud."""
    pts = np.column_stack((48 + np.arange(468) % 47, 60 + np.arange(468) % 73)).astype(float)
    if eyes is not None:
        fwd = forward_roi4(values, eyes).ravel()
        for i, idx in enumerate((33, 133, 263, 362)):
            pts[idx, 0] = fwd[i & 2] + (3 if i & 1 else -3)
            pts[idx, 1] = fwd[(i & 2) + 1]
    u, v = inverse_roi4(values, pts[:, 0], pts[:, 1])
    right = ((u[133] + u[33]) * .5, (v[133] + v[33]) * .5)
    left = ((u[362] + u[263]) * .5, (v[362] + v[263]) * .5)
    return face_roi_model(u.min(), v.min(), u.max(), v.max(), right, left)


def mock_detector_roi():
    # Decoded mock anchor: native bbox [132, 100]-[164, 132], eyes 12.8x4.8 apart.
    return ROI(True, 148.0, 116.0, 48.0, np.arctan2(4.8, 12.8))



@pytest.mark.parametrize("input_mode", ["rgb", "raw10-gray", "raw10-color"])
@pytest.mark.parametrize("mock_mode", [0, 1, 2], ids=["fp16", "fp16-diff", "uint8"])
def test_mock_rknn_pipeline(pipeline, mock_runtime, input_mode, mock_mode):
    mock, cfg = mock_runtime
    raw_mode = input_mode != "rgb"
    cfg.gray = input_mode != "raw10-color"
    mock.mock_mode(mock_mode)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        err = C.create_string_buffer(128)
        mock.mock_reset()
        assert ops.self_check(ctx, err, len(err)) == 0
        assert mock.mock_det_calls() == 1
        assert mock.mock_mesh_calls() == (1 if mock_mode == 2 else 2)
        assert mock.mock_fp16_calls() == (mock_mode != 2)
        if mock_mode:
            assert b"FP16 pass-through disabled" in err.value
        else:
            assert err.value == b""
        mock.mock_reset()

        pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
        view = pack(pixels[:, :, 0], 2, 1) if raw_mode else RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
        detect = ops.raw if raw_mode else ops.rgb
        result = Landmarks()
        hint = ROI(True, 145.3, 127.8, 83.1, -0.58)
        assert detect(ctx, view, hint, True, result, None) == 0
        assert result.full and result.width == 320 and result.height == 240 and result.timestamp == 867
        expected_roi = mock_detector_roi()
        np.testing.assert_allclose(
            [result.used_roi.cx, result.used_roi.cy, result.used_roi.size, result.used_roi.angle],
            [expected_roi.cx, expected_roi.cy, expected_roi.size, expected_roi.angle], atol=2e-5, rtol=0,
        )
        check_mesh_landmarks(result, result.used_roi, .97)
        assert (mock.mock_det_calls(), mock.mock_mesh_calls()) == (1, 1)

        assert detect(ctx, view, hint, False, result, None) == 0
        assert not result.full
        check_mesh_landmarks(result, hint, 1/(1+np.exp(-4)))
        assert (mock.mock_det_calls(), mock.mock_mesh_calls()) == (1, 2)

        mock.mock_drop()
        assert detect(ctx, view, hint, False, result, None) == 0
        assert result.full
        check_mesh_landmarks(result, result.used_roi, .97)
        assert (mock.mock_det_calls(), mock.mock_mesh_calls()) == (2, 4)
        assert mock.mock_fp16_calls() == (0 if mock_mode else 4)

        mock.mock_nan()
        assert detect(ctx, view, hint, False, result, None) == 0
        assert not result.face_ok
        assert not result.next_roi.valid
        assert result.confidence[:] == [0]*25
    finally:
        ops.destroy(ctx)


@pytest.mark.parametrize("phase", range(4), ids=PHASES)
@pytest.mark.parametrize("flip", [0, 1])
def test_fast_sensor_le40_tone_path(pipeline, phase, flip):
    h, w = 480, 640
    # Simulate indoor linear RAW10 frame (black level 64, signal ~180..320 in 10-bit).
    mosaic = np.full((h, w), 60, dtype=np.uint8)
    mosaic[120:360, 160:480] = 90
    raw = pack(mosaic, phase, flip)

    scale, dx, dy = C.c_float(), C.c_int(), C.c_int()
    canvas = np.empty((320, 320, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_gray_letterbox(
        raw, 320, 114, canvas.ctypes.data_as(U8), C.byref(scale), C.byref(dx), C.byref(dy)
    ) == 0
    assert (dx.value, dy.value) == (0, 40)
    assert np.all(canvas[:40] == 114)
    # Center bright box should be lifted above border by auto-gain + gamma 1/2.2.
    assert int(canvas[160, 160, 0]) > int(canvas[60, 20, 0]) + 15
    np.testing.assert_array_equal(canvas[:, :, 0], canvas[:, :, 1])
    np.testing.assert_array_equal(canvas[:, :, 0], canvas[:, :, 2])

    roi = ROI(True, 320.0, 240.0, 200.0, 0.25)
    crop = np.empty((192, 192, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_roi_rgb(raw, roi, 192, crop.ctypes.data_as(U8)) == 0
    assert int(crop[96, 96].mean()) > 100

    oob_roi = ROI(True, -100.0, -100.0, 40.0, 0.0)
    oob_crop = np.empty((32, 32, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_roi_rgb(raw, oob_roi, 32, oob_crop.ctypes.data_as(U8)) == 0
    assert np.all(oob_crop == 128)

    preview = np.empty((180, 320, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_preview_rgb(raw, 320, 180, preview.ctypes.data_as(U8)) == 0
    assert int(preview[90, 160].mean()) > int(preview[10, 10].mean()) + 15


def preview_rgb(pipeline, raw, width=320, height=240):
    preview = np.empty((height, width, 3), np.uint8)
    assert pipeline.dv_raw10_extract_preview_rgb(raw, width, height, preview.ctypes.data_as(U8)) == 0
    return preview


def test_tone_lut_rejects_hot_pixels_and_updates_once_per_frame(pipeline):
    scene = np.full((480, 640), 85, dtype=np.uint8)
    baseline = pack(scene, 0)
    baseline.seq = 1
    clean = preview_rgb(pipeline, baseline)
    # Deliberately hit two of the histogram's sparse sample locations.
    scene[0, 0] = 255
    scene[18, 18] = 255
    hot = pack(scene, 0)
    hot.seq = 2
    output = preview_rgb(pipeline, hot)
    assert abs(output.mean() - clean.mean()) < 2.0

    scene[:, 320:] = 170
    brighter = pack(scene, 0)
    brighter.seq = 3
    smooth = preview_rgb(pipeline, brighter)
    np.testing.assert_array_equal(preview_rgb(pipeline, brighter), smooth)
    other_camera = pack(np.pad(scene, ((0, 2), (0, 0)), mode="edge"), 0)
    other_camera.seq = 3
    independent = preview_rgb(pipeline, other_camera)
    brighter.seq = 1
    reset = preview_rgb(pipeline, brighter)
    assert int(reset[100, 100, 0]) < int(smooth[100, 100, 0]) < int(clean[100, 100, 0])
    np.testing.assert_allclose(independent[100, 100], reset[100, 100], atol=1)


def test_tone_lut_caching_stays_stable_across_rebuild_window(pipeline):
    # Hot pixels must not move the 98th-percentile gain, and the cached LUT
    # (rebuilt only every 6th frame) must keep the mapping bit-stable across
    # that window instead of drifting with per-frame pow() rounding.
    scene = np.full((480, 640), 60, dtype=np.uint8)
    scene[0, 0] = 255
    scene[18, 18] = 255
    means = []
    for seq in range(1, 9):
        raw = pack(scene, 0)
        raw.seq = seq
        raw.timestamp = 1000 + seq * 33333
        means.append(float(preview_rgb(pipeline, raw).mean()))
    assert max(abs(m - means[0]) for m in means) < 2.0

    # A >1% gain step must bypass the 6-frame cache immediately.
    brighter = np.full_like(scene, 200)
    raw = pack(brighter, 0)
    raw.seq = 9
    raw.timestamp = 1000 + 9 * 33333
    stepped = float(preview_rgb(pipeline, raw).mean())
    assert abs(stepped - means[-1]) > 5.0


def forward_roi(roi, native):
    return forward_roi4(roi_values(roi), native)


@pytest.mark.parametrize("angle", [-.35, .35])
@pytest.mark.parametrize("raw_mode", [False, True], ids=["rgb", "raw10"])
def test_rotated_roi_crop_and_landmark_roundtrip(pipeline, mock_runtime, angle, raw_mode):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        roi = ROI(True, 328.5, 241.5, 165.0, angle)
        y, x = np.indices((480, 640))
        # High contrast between superpixels makes a nearest-neighbor crop fail.
        mosaic = (70 + ((x // 2 + y // 2) % 2) * 75).astype(np.uint8)
        pixels = np.repeat(mosaic[..., None], 3, axis=2)
        view = pack(mosaic, 0) if raw_mode else RGB(pixels.ctypes.data_as(U8), 640, 480, 867, 4)
        if raw_mode:
            view.seq = 1
        detect = ops.raw if raw_mode else ops.rgb
        result = Landmarks()
        assert detect(ctx, view, roi, False, result, None) == 0
        native = np.array(result.points)[FACE_INDICES.index(6)]
        assert result.face_ok and not result.full
        np.testing.assert_allclose(forward_roi(roi, native), [54, 66], atol=1e-10)
        # Verify the actual byte sent to RKNN at the same crop coordinate.
        # The half-scale preview exposes the tone-mapped superpixel lattice.
        image = preview_rgb(pipeline, view) if raw_mode else pixels
        px, py = native / (2 if raw_mode else 1)
        expected = bilinear_reference(image, np.asarray(px), np.asarray(py))[0]
        assert abs(mock.mock_crop_pixel() - int(expected)) <= 1
    finally:
        ops.destroy(ctx)


def test_detector_and_roi_skip_track_the_same_native_face(pipeline, mock_runtime):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 1)
    face = mock_detector_roi()
    eyes = [[141.6, 116], [154.4, 120.8]]
    # Well outside the 2.5% deadband so every forced refresh really blends.
    hint = ROI(True, face.cx + 2.2, face.cy - 1.8, face.size + 2.4, face.angle + .02)
    try:
        mock.mock_eyes(*forward_roi(face, eyes).ravel())
        initial = Landmarks()
        assert ops.rgb(ctx, view, None, True, initial, None) == 0
        assert initial.face_ok and initial.full
        np.testing.assert_allclose(roi_values(initial.used_roi), roi_values(face),
                                   atol=2e-5, rtol=0)
        # No hint means no stabilization: the mesh target is used verbatim.
        np.testing.assert_allclose(
            roi_values(initial.next_roi), mesh_target_roi(roi_values(face), eyes),
            atol=3e-5, rtol=0)

        for force in (False, True, False, True):
            previous = roi_values(hint)
            expected_used = (blend_roi_model(previous, roi_values(face), True) if force
                             else previous)
            crop = ROI(True, *expected_used)
            mock.mock_eyes(*forward_roi(crop, eyes).ravel())
            result = Landmarks()
            assert ops.rgb(ctx, view, hint, force, result, None) == 0
            assert result.face_ok and result.full == force
            np.testing.assert_allclose(roi_values(result.used_roi), expected_used, atol=3e-5, rtol=0)
            expected_next = blend_roi_model(
                expected_used, mesh_target_roi(expected_used, eyes), False)
            np.testing.assert_allclose(roi_values(result.next_roi), expected_next,
                                       atol=3e-5, rtol=0)
            hint = result.next_roi
            view.seq += 1
            view.timestamp += 33333
    finally:
        mock.mock_default_eyes()
        ops.destroy(ctx)


def test_face_roi_side_profile_has_no_scale_jump(pipeline, mock_runtime):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 1)
    extent = 32.0  # decoded mock box is 32x32 native pixels
    previous_angle = None
    try:
        for ratio in (0.40, 0.36, 0.32, 0.28, 0.25, 0.22, 0.21, 0.20, 0.18, 0.17, 0.16, 0.15):
            mock.mock_det_span(ratio * extent)
            result = Landmarks()
            assert ops.rgb(ctx, view, None, True, result, None) == 0
            assert result.face_ok and result.full
            # The canonical align_roi crop must not depend on eye span at all.
            assert result.used_roi.size == pytest.approx(1.5 * extent, abs=1e-3)
            assert result.used_roi.cx == pytest.approx(148.0, abs=1e-3)
            assert result.used_roi.cy == pytest.approx(116.0, abs=1e-3)
            if previous_angle is not None:
                assert abs(result.used_roi.angle - previous_angle) < 0.05
            previous_angle = result.used_roi.angle
    finally:
        mock.mock_det_span(-1)
        ops.destroy(ctx)


def test_blend_roi_freezes_stationary_micro_jitter(pipeline, mock_runtime):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
    try:
        # Build a mesh whose canonical target coincides with the crop: a still
        # face then sits inside the deadband and must not move at all.
        mesh_eyes = np.array([[34.83, 95.5], [156.17, 95.5]])
        for dx, dy in ((0.0, 0.0), (0.012 * 70, -0.009 * 70), (-0.018 * 70, 0.02 * 70)):
            hint = ROI(True, 160.0 + dx, 120.0 + dy, 70.0, 0.0)
            eyes = np.column_stack(inverse_roi4(roi_values(hint), mesh_eyes[:, 0],
                                                mesh_eyes[:, 1]))
            mock.mock_eyes(*forward_roi4(roi_values(hint), eyes).ravel())
            result = Landmarks()
            assert ops.rgb(ctx, view, hint, False, result, None) == 0
            assert result.face_ok and not result.full
            target = mesh_target_roi(roi_values(hint), eyes)
            delta = np.abs(target - roi_values(hint))
            assert delta[0] < .025 * hint.size and delta[1] < .025 * hint.size
            assert delta[2] < .04 * hint.size and delta[3] < .04
            assert (result.next_roi.cx, result.next_roi.cy,
                    result.next_roi.size, result.next_roi.angle) == \
                   (hint.cx, hint.cy, hint.size, hint.angle)

        # Outside the deadband the very same crop does move (control).
        mock.mock_default_eyes()
        moving = ROI(True, 160.0, 120.0, 70.0, 0.0)
        result = Landmarks()
        assert ops.rgb(ctx, view, moving, False, result, None) == 0
        expected = blend_roi_model(roi_values(moving),
                                   mesh_target_roi(roi_values(moving)), False)
        assert not np.allclose(roi_values(result.next_roi), roi_values(moving))
        np.testing.assert_allclose(roi_values(result.next_roi), expected, atol=3e-5, rtol=0)
    finally:
        mock.mock_default_eyes()
        ops.destroy(ctx)


def test_detect_full_rejects_background_face(pipeline, mock_runtime):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
    face = mock_detector_roi()
    try:
        # A larger, higher-scoring background face sits far from the hint:
        # the hint match must keep the lock on the foreground face.
        mock.mock_background(1)
        result = Landmarks()
        assert ops.rgb(ctx, view, face, True, result, None) == 0
        assert result.full and result.face_ok
        np.testing.assert_allclose(roi_values(result.used_roi), roi_values(face),
                                   atol=2e-5, rtol=0)
        mock.mock_background(0)

        # Without a hint, acquisition picks the largest foreground face even
        # though the small background face scores higher.
        mock.mock_background(2)
        result = Landmarks()
        assert ops.rgb(ctx, view, None, True, result, None) == 0
        assert result.full and result.face_ok
        np.testing.assert_allclose(roi_values(result.used_roi), roi_values(face),
                                   atol=2e-5, rtol=0)
    finally:
        mock.mock_background(0)
        ops.destroy(ctx)


def test_detect_full_fails_closed_when_hint_has_no_match(pipeline, mock_runtime):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
    face = mock_detector_roi()
    try:
        # Only a distant background face is detectable (the foreground drops
        # below the 0.35 tracking threshold). A locked hint with no face inside
        # 1.2 * hint.size must fail closed instead of jumping to the decoy.
        mock.mock_background(1)
        mock.mock_det_score(0.30)
        result = Landmarks()
        assert ops.rgb(ctx, view, face, True, result, None) == 0
        assert result.full
        assert not result.face_ok
        assert not result.used_roi.valid
        assert not result.next_roi.valid

        # The same frame without a hint still acquires the background face:
        # fail-closed only guards a live lock, not initial acquisition.
        result = Landmarks()
        assert ops.rgb(ctx, view, None, True, result, None) == 0
        assert result.full and result.face_ok
        assert result.used_roi.size == pytest.approx(1.5 * 64, abs=1e-3)
    finally:
        mock.mock_det_score(0.97)
        mock.mock_background(0)
        ops.destroy(ctx)
