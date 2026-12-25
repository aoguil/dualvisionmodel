"""Offline RAW10 geometry and RKNN ABI tests. No models or board access required."""

import ctypes as C
from itertools import product
import math
from pathlib import Path
import subprocess
import time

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
        ("timestamp", C.c_uint64), ("seq", C.c_uint32), ("raw_bits", C.c_int),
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


def pack(mosaic, phase, flip=0, extra_pad=7):
    h, w = mosaic.shape
    y, x = np.indices((h, w))
    # Include nonzero low bits and row padding to detect wrong unpacking.
    samples = (mosaic.astype(np.uint16) << 2) + (x + 2*y) % 4
    groups = np.pad(samples, ((0, 0), (0, -w % 4))).reshape(h, -1, 4)
    packed = np.full((h, groups.shape[1] * 5 + extra_pad), 0xdf, dtype=np.uint8)
    blocks = packed[:, :groups.shape[1] * 5].reshape(h, -1, 5)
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
    u, v = ((x + 0.5) / size - 0.5) * roi.size, ((y + 0.5) / size - 0.5) * roi.size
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
static float points[468][3], points_v2[478][3], flag, aux_flag;
static unsigned det_calls, mesh_calls, fp16_calls, lose_next, bad_next;
static unsigned fp16_mismatch, fp16_small_diff, uint8_mesh, pass_through;
static unsigned active[3], acquired[3];
static unsigned mesh_kind; /* 0=V1, 1=V2 std, 2=V2 rev, 3=V2 anon dims, 4=V2 anon ambig, 10..15=invalid */
static unsigned last_mesh_blank;
static uint16_t captured_fp16_row[256];
static float eye_centers[4];
static unsigned custom_eyes, crop_pixel;
static float custom_corners[5][2];
static unsigned use_custom_corners;
static unsigned background_kind;
static float det_span = -1;
static float det_score = 0.97f;
unsigned mock_crop_pixel(void) { return crop_pixel; }
unsigned mock_active_count(void) { return active[1] + active[2]; }
void mock_get_fp16_row(uint16_t out[256]) { memcpy(out, captured_fp16_row, sizeof(captured_fp16_row)); }
void mock_eyes(float rx, float ry, float lx, float ly) {
    eye_centers[0] = rx;
    eye_centers[1] = ry;
    eye_centers[2] = lx;
    eye_centers[3] = ly;
    custom_eyes = 1;
}
void mock_default_eyes(void) { custom_eyes = 0; }
void mock_set_corners(float x0, float y0, float x1, float y1,
                      float x2, float y2, float x3, float y3,
                      float x4, float y4) {
    custom_corners[0][0] = x0; custom_corners[0][1] = y0;
    custom_corners[1][0] = x1; custom_corners[1][1] = y1;
    custom_corners[2][0] = x2; custom_corners[2][1] = y2;
    custom_corners[3][0] = x3; custom_corners[3][1] = y3;
    custom_corners[4][0] = x4; custom_corners[4][1] = y4;
    use_custom_corners = 1;
}
void mock_clear_corners(void) { use_custom_corners = 0; }
void mock_background(unsigned kind) { background_kind = kind; }
void mock_det_span(float span) { det_span = span; }
void mock_det_score(float score) { det_score = score; }

void mock_mode(unsigned mode) {
    fp16_mismatch = mode == 1;
    uint8_mesh = mode == 2;
    fp16_small_diff = mode == 3;
}
void mock_reset(void) { det_calls = mesh_calls = fp16_calls = 0; }
void mock_drop(void) { lose_next = 1; }
void mock_nan(void) { bad_next = 1; }
unsigned mock_det_calls(void) { return det_calls; }
unsigned mock_mesh_calls(void) { return mesh_calls; }
unsigned mock_fp16_calls(void) { return fp16_calls; }

static int is_v2_valid(void) { return mesh_kind >= 1 && mesh_kind <= 4; }
static unsigned mesh_side(void) {
    if (mesh_kind == 14)
        return 128;
    if (is_v2_valid() || mesh_kind == 10 || mesh_kind == 12 || mesh_kind == 15)
        return 256;
    return 192;
}
static unsigned mesh_n_output(void) {
    if (is_v2_valid() || mesh_kind == 11 || mesh_kind == 12 || mesh_kind == 15)
        return 3;
    return 2;
}

int rknn_init(rknn_context *ctx, void *data, uint32_t size, uint32_t flags,
              rknn_init_extend *ext) {
    if (size != 1 || flags || ext)
        return -1;
    char id = *(const char *)data;
    if (id == 'D') {
        *ctx = 1;
        active[1] = 1;
        return 0;
    }
    switch (id) {
        case 'M': mesh_kind = 0; break;
        case '2': mesh_kind = 1; break;
        case 'R': mesh_kind = 2; break;
        case 'N': mesh_kind = 3; break;
        case 'A': mesh_kind = 4; break;
        case 'X': mesh_kind = 10; break; /* 256x256 with 2 outputs */
        case 'Y': mesh_kind = 11; break; /* 192x192 with 3 outputs */
        case 'Z': mesh_kind = 12; break; /* 256x256 with 3 outputs, 468x3 landmarks */
        case 'W': mesh_kind = 13; break; /* 192x192 with 2 outputs, 478x3 landmarks */
        case 'Q': mesh_kind = 14; break; /* 128x128 with 2 outputs */
        case 'V': mesh_kind = 15; break; /* 256x256 with 3 outputs, 2 landmarks + 1 scalar */
        default: return -1;
    }
    *ctx = 2;
    active[2] = 1;
    return 0;
}

int rknn_destroy(rknn_context ctx) {
    if (!active[ctx] || acquired[ctx])
        abort();
    active[ctx] = 0;
    return 0;
}

static void set_v2_attr(rknn_tensor_attr *a, const char *name, unsigned n_dims, unsigned elems) {
    memset(a->name, 0, sizeof(a->name));
    if (name && *name)
        snprintf(a->name, sizeof(a->name), "%s", name);
    a->n_dims = n_dims;
    for (unsigned d = 0; d < n_dims; ++d)
        a->dims[d] = 1;
    a->dims[n_dims - 1] = elems;
    a->n_elems = elems;
    a->size = elems * (uint32_t)sizeof(float);
    a->type = RKNN_TENSOR_FLOAT32;
}

int rknn_query(rknn_context ctx, rknn_query_cmd cmd, void *data, uint32_t size) {
    unsigned side = ctx == 1 ? 320 : mesh_side();
    unsigned n_out = ctx == 1 ? 3u : mesh_n_output();
    if (!active[ctx])
        return -1;
    if (cmd == RKNN_QUERY_IN_OUT_NUM && size == sizeof(rknn_input_output_num)) {
        *(rknn_input_output_num *)data = (rknn_input_output_num){1, n_out};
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
    if (cmd != RKNN_QUERY_OUTPUT_ATTR || a->index >= n_out)
        return -1;
    if (ctx == 1) {
        /* Use reordered outputs to exercise mapping by queried attributes. */
        static const unsigned det_cols[] = {10, 2, 4};
        a->n_dims = 3;
        a->dims[0] = 1;
        a->dims[1] = 4200;
        a->dims[2] = det_cols[a->index];
        a->n_elems = a->dims[1] * a->dims[2];
        a->size = a->n_elems * (uint32_t)sizeof(float);
        a->type = RKNN_TENSOR_FLOAT32;
        return 0;
    }
    if (mesh_kind == 0 || mesh_kind == 10 || mesh_kind == 13 || mesh_kind == 14) {
        unsigned pts = (mesh_kind == 10 || mesh_kind == 13) ? 478u : 468u;
        a->n_dims = 3;
        a->dims[0] = 1;
        a->dims[1] = a->index ? pts : 1;
        a->dims[2] = a->index ? 3 : 1;
        a->n_elems = a->dims[1] * a->dims[2];
        a->size = a->n_elems * (uint32_t)sizeof(float);
        a->type = RKNN_TENSOR_FLOAT32;
        return 0;
    }
    if (mesh_kind == 1) {
        if (a->index == 0) set_v2_attr(a, "Identity", 4, 1434);
        else if (a->index == 1) set_v2_attr(a, "Identity_1", 4, 1);
        else set_v2_attr(a, "Identity_2", 2, 1);
    } else if (mesh_kind == 2) {
        /* Reversed/permuted order: Identity_2 at 0, Identity at 1, Identity_1 at 2. */
        if (a->index == 0) set_v2_attr(a, "Identity_2", 2, 1);
        else if (a->index == 1) set_v2_attr(a, "Identity", 4, 1434);
        else set_v2_attr(a, "Identity_1", 4, 1);
    } else if (mesh_kind == 3) {
        /* Stripped names, reversed scalars: disambiguate by n_dims (4 vs 2). */
        if (a->index == 0) set_v2_attr(a, "", 2, 1);
        else if (a->index == 1) set_v2_attr(a, "", 4, 1);
        else set_v2_attr(a, "", 4, 1434);
    } else if (mesh_kind == 4) {
        /* Stripped names AND identical n_dims=4, reversed scalars: self_check swaps. */
        if (a->index == 0) set_v2_attr(a, "", 4, 1);
        else if (a->index == 1) set_v2_attr(a, "", 4, 1);
        else set_v2_attr(a, "", 4, 1434);
    } else if (mesh_kind == 11 || mesh_kind == 12) {
        if (a->index == 0) set_v2_attr(a, "Identity", 4, 1404);
        else if (a->index == 1) set_v2_attr(a, "Identity_1", 4, 1);
        else set_v2_attr(a, "Identity_2", 2, 1);
    } else if (mesh_kind == 15) {
        /* Two landmarks + 1 scalar (malformed). */
        if (a->index < 2) set_v2_attr(a, "Identity", 4, 1434);
        else set_v2_attr(a, "Identity_1", 4, 1);
    }
    return 0;
}

int rknn_inputs_set(rknn_context ctx, uint32_t count, rknn_input *input) {
    unsigned side = ctx == 1 ? 320 : mesh_side();
    if (!active[ctx] || count != 1 || input->index || !input->buf ||
        input->fmt != RKNN_TENSOR_NHWC || acquired[ctx])
        return -1;
    pass_through = input->pass_through;
    if (pass_through) {
        const uint16_t *fp = (const uint16_t *)input->buf;
        if (ctx != 2 || uint8_mesh || input->type != RKNN_TENSOR_FLOAT16 ||
            input->size != side * side * 6)
            return -1;
        if (!is_v2_valid()) {
            if (fp[0] != 0x1c04)
                return -1;
        } else {
            for (unsigned x = 0; x < 256; ++x)
                captured_fp16_row[x] = fp[x * 3];
            unsigned total = side * side * 3;
            unsigned blank = 1;
            for (unsigned i = 0; i < total; ++i) {
                if (fp[i] != 0x3804u) { /* 128 / 255.0 in binary16 */
                    blank = 0;
                    break;
                }
            }
            last_mesh_blank = blank;
        }
        ++fp16_calls;
    } else if (input->type != RKNN_TENSOR_UINT8 || input->size != side * side * 3) {
        return -1;
    } else if (ctx == 2 && is_v2_valid()) {
        const uint8_t *u8 = (const uint8_t *)input->buf;
        unsigned total = side * side * 3;
        unsigned blank = 1;
        for (unsigned i = 0; i < total; ++i) {
            if (u8[i] != 128u) {
                blank = 0;
                break;
            }
        }
        last_mesh_blank = blank;
    }
    if (ctx == 2 && !pass_through) {
        if (is_v2_valid())
            crop_pixel = ((const uint8_t *)input->buf)[(86 * 256 + 70) * 3];
        else
            crop_pixel = ((const uint8_t *)input->buf)[(66 * 192 + 54) * 3];
    }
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
    unsigned n_out = ctx == 1 ? 3u : mesh_n_output();
    if (ext || count != n_out || acquired[ctx])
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
    } else if (!is_v2_valid()) {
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
        if (use_custom_corners) {
            const unsigned corner_ids[] = {362, 263, 133, 33, 6};
            for (unsigned i = 0; i < 5; ++i) {
                points[corner_ids[i]][0] = custom_corners[i][0];
                points[corner_ids[i]][1] = custom_corners[i][1];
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
    } else {
        for (unsigned i = 0; i < 468; ++i) {
            points_v2[i][0] = (float)(64 + i % 61);
            points_v2[i][1] = (float)(80 + i % 97);
            points_v2[i][2] = 0;
        }
        /* 10 extra iris landmarks (468..477) inside eye region. */
        for (unsigned i = 468; i < 478; ++i) {
            points_v2[i][0] = (float)(90 + (i - 468));
            points_v2[i][1] = 110.0f;
            points_v2[i][2] = 0;
        }
        if (custom_eyes) {
            const unsigned eyes[] = {33, 133, 263, 362};
            for (unsigned i = 0; i < 4; ++i) {
                points_v2[eyes[i]][0] = eye_centers[i & 2] + (i & 1 ? 3 : -3);
                points_v2[eyes[i]][1] = eye_centers[(i & 2) + 1];
            }
        }
        if (use_custom_corners) {
            const unsigned corner_ids[] = {362, 263, 133, 33, 6};
            for (unsigned i = 0; i < 5; ++i) {
                points_v2[corner_ids[i]][0] = custom_corners[i][0];
                points_v2[corner_ids[i]][1] = custom_corners[i][1];
            }
        }
        /* Identity_1 = -14.5 on blank 128-gray (or forced drop), +4.0 on face;
         * Identity_2 = +1.0 trap scalar always. */
        flag = (lose_next || last_mesh_blank) ? -14.5f : 4.0f;
        aux_flag = 1.0f;
        lose_next = 0;
        if (bad_next) {
            points_v2[477][2] = NAN;
            bad_next = 0;
        } else if (pass_through && fp16_mismatch) {
            points_v2[477][0] += 0.5f;
        } else if (pass_through && fp16_small_diff) {
            points_v2[0][0] += 0.1f;
        }
        if (mesh_kind == 1) {
            out[0].buf = points_v2; out[0].size = sizeof(points_v2);
            out[1].buf = &flag;     out[1].size = sizeof(flag);
            out[2].buf = &aux_flag; out[2].size = sizeof(aux_flag);
        } else if (mesh_kind == 2) {
            out[0].buf = &aux_flag; out[0].size = sizeof(aux_flag);
            out[1].buf = points_v2; out[1].size = sizeof(points_v2);
            out[2].buf = &flag;     out[2].size = sizeof(flag);
        } else {
            /* mesh_kind 3 & 4: aux at 0, flag at 1, landmarks at 2. */
            out[0].buf = &aux_flag; out[0].size = sizeof(aux_flag);
            out[1].buf = &flag;     out[1].size = sizeof(flag);
            out[2].buf = points_v2; out[2].size = sizeof(points_v2);
        }
    }
    acquired[ctx] = 1;
    return 0;
}

int rknn_outputs_release(rknn_context ctx, uint32_t count, rknn_output *out) {
    unsigned n_out = ctx == 1 ? 3u : mesh_n_output();
    if (!acquired[ctx] || !out || count != n_out)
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
    lib_api.mock_set_corners.argtypes = [C.c_float] * 10
    lib_api.mock_set_corners.restype = None
    lib_api.mock_clear_corners.argtypes = []
    lib_api.mock_clear_corners.restype = None
    lib_api.mock_background.argtypes = [C.c_uint]
    lib_api.mock_background.restype = None
    lib_api.mock_det_span.argtypes = [C.c_float]
    lib_api.mock_det_span.restype = None
    lib_api.mock_det_score.argtypes = [C.c_float]
    lib_api.mock_det_score.restype = None
    lib_api.mock_active_count.argtypes = []
    lib_api.mock_active_count.restype = C.c_uint
    lib_api.mock_get_fp16_row.argtypes = [C.POINTER(C.c_uint16)]
    lib_api.mock_get_fp16_row.restype = None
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
    u, v = ((x + 0.5) / size - 0.5) * side, ((y + 0.5) / size - 0.5) * side
    return cx + u*cos - v*sin, cy + u*sin + v*cos


def forward_roi4(values, native, size=192):
    cs, sn = np.cos(values[3]), np.sin(values[3])
    return ((np.asarray(native) - values[:2]) @ [[cs, -sn], [sn, cs]]
            / values[2] + .5) * size - 0.5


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


@pytest.mark.parametrize("angle", [0.0, 0.42, -0.31])
def test_inverse_roi_pixel_center_symmetry(pipeline, mock_runtime, angle):
    mock, cfg = mock_runtime
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    pixels = np.full((240, 320, 3), 128, dtype=np.uint8)
    view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
    roi = ROI(True, 162.75, 118.25, 96.0, angle)
    try:
        # Place FACE_INDICES[0..4] (362, 263, 133, 33, 6) at the 4 corners and center.
        mock.mock_set_corners(0.0, 0.0, 191.0, 191.0, 0.0, 191.0, 191.0, 0.0, 95.5, 95.5)
        result = Landmarks()
        assert ops.rgb(ctx, view, roi, False, result, None) == 0
        assert result.face_ok and not result.full
        pts = np.array(result.points)[:5]
        # Exact center (x=95.5, y=95.5) maps to (roi.cx, roi.cy).
        np.testing.assert_allclose(pts[4], [roi.cx, roi.cy], atol=1e-9, rtol=0)
        # Opposite corners (0,0)/(191,191) and (0,191)/(191,0) are symmetric around (cx, cy).
        np.testing.assert_allclose((pts[0] + pts[1]) * 0.5, [roi.cx, roi.cy], atol=1e-9, rtol=0)
        np.testing.assert_allclose((pts[2] + pts[3]) * 0.5, [roi.cx, roi.cy], atol=1e-9, rtol=0)
        if angle == 0.0:
            # Verify pixel-center (x + 0.5) / 192 - 0.5 (not old x / 191 - 0.5).
            half_extent = (95.5 / 192.0) * roi.size
            np.testing.assert_allclose(pts[0], [roi.cx - half_extent, roi.cy - half_extent], atol=1e-9)
            np.testing.assert_allclose(pts[1], [roi.cx + half_extent, roi.cy + half_extent], atol=1e-9)
    finally:
        mock.mock_clear_corners()
        ops.destroy(ctx)


@pytest.mark.parametrize("phase", range(4), ids=PHASES)
@pytest.mark.parametrize("flip", [0, 1])
def test_large_roi_nearest_superpixel_accuracy_and_parity(pipeline, phase, flip):
    h, w = 720, 1280
    y, x = np.indices((h, w))
    # Smooth color gradient across R/G/B Bayer sites above black level 64 (10-bit).
    r_plane = (70 + (x * 110) // w + (y * 30) // h).astype(np.uint8)
    g_plane = (80 + (y * 100) // h + (x * 20) // w).astype(np.uint8)
    b_plane = (65 + ((w - 1 - x) * 95) // w + (y * 35) // h).astype(np.uint8)
    rgb_planes = np.stack([r_plane, g_plane, b_plane], axis=-1)
    channels = PATTERNS[phase, y % 2, x % 2]
    mosaic = np.take_along_axis(rgb_planes, channels[..., None], axis=-1)[..., 0]
    raw = pack(mosaic, phase, flip)
    raw.seq = 1

    dst_size = 192
    for angle in (0.0, 0.31, -0.45):
        # Just below threshold (bilinear) vs at threshold (nearest-superpixel).
        roi_bilin = ROI(True, 640.3, 360.7, float(dst_size * 2) - 0.05, angle)
        roi_near = ROI(True, 640.3, 360.7, float(dst_size * 2), angle)
        crop_bilin = np.empty((dst_size, dst_size, 3), dtype=np.uint8)
        crop_near = np.empty((dst_size, dst_size, 3), dtype=np.uint8)
        assert pipeline.dv_raw10_extract_roi_rgb(raw, roi_bilin, dst_size, crop_bilin.ctypes.data_as(U8)) == 0
        assert pipeline.dv_raw10_extract_roi_rgb(raw, roi_near, dst_size, crop_near.ctypes.data_as(U8)) == 0
        diff = crop_near.astype(np.int32) - crop_bilin.astype(np.int32)
        # Zero systematic shift (+1.0 px rounding aligns nearest with bilinear lattice).
        assert abs(float(diff.mean())) < 0.5
        assert int(np.max(np.abs(diff))) <= 4

    # Partially out-of-bounds large ROI exercises clipped row + boundary guard + 128 OOB fill.
    clipped_roi = ROI(True, 40.0, 35.0, 440.0, 0.2)
    clipped_crop = np.empty((dst_size, dst_size, 3), dtype=np.uint8)
    assert pipeline.dv_raw10_extract_roi_rgb(raw, clipped_roi, dst_size, clipped_crop.ctypes.data_as(U8)) == 0
    assert np.all(clipped_crop[0, 0] == 128)
    assert not np.all(clipped_crop[-1, -1] == 128)

    # 180-degree flip parity: rotating raw mosaic 180° (swapping diagonal Bayer
    # phase RG<->BG, GB<->GR) + flip=1 must match flip=0 on preview and large ROI.
    if flip == 0:
        flipped_phase = {0: 1, 1: 0, 2: 3, 3: 2}[phase]
        raw_flip = pack(np.ascontiguousarray(mosaic[::-1, ::-1]), flipped_phase, 1)
        raw_flip.seq = 1
        prev0 = preview_rgb(pipeline, raw, 320, 180)
        prev1 = preview_rgb(pipeline, raw_flip, 320, 180)
        prev_diff = prev0.astype(int) - prev1.astype(int)
        # Global AWB may differ by <=3 gray levels on asymmetric ramps because the
        # sparse histogram grid skips the trailing 24 px of w=1280; spatial spread
        # across the entire image stays <=2 (proving exact 180-deg superpixel alignment).
        assert int(np.max(np.abs(prev_diff))) <= 4
        assert int(np.max(prev_diff.max(axis=(0, 1)) - prev_diff.min(axis=(0, 1)))) <= 2
        roi_large = ROI(True, 640.0, 360.0, 420.0, 0.17)
        c0 = np.empty((dst_size, dst_size, 3), dtype=np.uint8)
        c1 = np.empty((dst_size, dst_size, 3), dtype=np.uint8)
        assert pipeline.dv_raw10_extract_roi_rgb(raw, roi_large, dst_size, c0.ctypes.data_as(U8)) == 0
        assert pipeline.dv_raw10_extract_roi_rgb(raw_flip, roi_large, dst_size, c1.ctypes.data_as(U8)) == 0
        roi_diff = c0.astype(int) - c1.astype(int)
        assert abs(float(roi_diff.mean())) < 1.0
        assert int(np.max(np.abs(roi_diff))) <= 4

        # Synthetic checkerboard RAW10 (balanced global tone, sharp 64px color tiles)
        # verifies large-ROI nearest vs small-ROI bilinear accuracy and exact flip parity.
        tile = (((x // 64) + (y // 64)) % 2).astype(np.uint8)
        cb_rgb = np.stack([
            np.where(tile, 175, 85),
            np.where(tile, 110, 165),
            np.where(tile, 95, 150),
        ], axis=-1).astype(np.uint8)
        cb_mosaic = np.take_along_axis(cb_rgb, channels[..., None], axis=-1)[..., 0]
        cb_raw = pack(cb_mosaic, phase, 0)
        cb_raw.seq = 1
        cb_raw_flip = pack(np.ascontiguousarray(cb_mosaic[::-1, ::-1]), flipped_phase, 1)
        cb_raw_flip.seq = 1
        cb_prev0 = preview_rgb(pipeline, cb_raw, 320, 180)
        cb_prev1 = preview_rgb(pipeline, cb_raw_flip, 320, 180)
        assert int(np.max(np.abs(cb_prev0.astype(int) - cb_prev1.astype(int)))) <= 2
        # Unrotated large ROI centered on a 64px grid vertex (640, 384) agrees with
        # bilinear on tile interiors (strictly away from 64px tile edges).
        for out_sz, box_sz in ((192, 448.0), (256, 512.0)):
            r_cb_b = ROI(True, 640.0, 384.0, float(out_sz * 2) - 0.1, 0.0)
            r_cb_n = ROI(True, 640.0, 384.0, float(out_sz * 2), 0.0)
            cb_b = np.empty((out_sz, out_sz, 3), dtype=np.uint8)
            cb_n = np.empty((out_sz, out_sz, 3), dtype=np.uint8)
            assert pipeline.dv_raw10_extract_roi_rgb(cb_raw, r_cb_b, out_sz, cb_b.ctypes.data_as(U8)) == 0
            assert pipeline.dv_raw10_extract_roi_rgb(cb_raw, r_cb_n, out_sz, cb_n.ctypes.data_as(U8)) == 0
            # Check tile interior [400..432) x [656..688) (16px away from 64px tile edges).
            cy0, cx0 = out_sz // 2, out_sz // 2
            assert int(np.max(np.abs(cb_b[cy0 + 8:cy0 + 24, cx0 + 8:cx0 + 24].astype(int) -
                                     cb_n[cy0 + 8:cy0 + 24, cx0 + 8:cx0 + 24].astype(int)))) <= 2
            # Large ROI flip=0 vs flip=1 exact match on balanced checkerboard.
            r_cb_f = ROI(True, 640.0, 384.0, box_sz, 0.0)
            f0 = np.empty((out_sz, out_sz, 3), dtype=np.uint8)
            f1 = np.empty((out_sz, out_sz, 3), dtype=np.uint8)
            assert pipeline.dv_raw10_extract_roi_rgb(cb_raw, r_cb_f, out_sz, f0.ctypes.data_as(U8)) == 0
            assert pipeline.dv_raw10_extract_roi_rgb(cb_raw_flip, r_cb_f, out_sz, f1.ctypes.data_as(U8)) == 0
            assert int(np.max(np.abs(f0[cy0 + 8:cy0 + 24, cx0 + 8:cx0 + 24].astype(int) -
                                     f1[cy0 + 8:cy0 + 24, cx0 + 8:cx0 + 24].astype(int)))) <= 2


def test_large_roi_nearest_superpixel_host_benchmark(pipeline):
    h, w = 2160, 3840
    # Synthetic 4K RAW10 pattern (fast vectorized fill).
    row = (80 + (np.arange(w, dtype=np.uint16) * 90 // w)).astype(np.uint8)
    mosaic = np.broadcast_to(row, (h, w)).copy()
    raw = pack(mosaic, 0, 0)
    raw.seq = 2
    raw.timestamp = 999999

    dst_size = 192
    roi_bilin = ROI(True, 1920.0, 1080.0, 380.0, 0.18)
    roi_near = ROI(True, 1920.0, 1080.0, 768.0, 0.18)
    crop = np.empty((dst_size, dst_size, 3), dtype=np.uint8)

    # Warm up tone LUT cache so timing measures pure ROI extraction.
    assert pipeline.dv_raw10_extract_roi_rgb(raw, roi_bilin, dst_size, crop.ctypes.data_as(U8)) == 0
    assert pipeline.dv_raw10_extract_roi_rgb(raw, roi_near, dst_size, crop.ctypes.data_as(U8)) == 0

    iters = 80
    t0 = time.perf_counter()
    for _ in range(iters):
        pipeline.dv_raw10_extract_roi_rgb(raw, roi_bilin, dst_size, crop.ctypes.data_as(U8))
    bilin_ms = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        pipeline.dv_raw10_extract_roi_rgb(raw, roi_near, dst_size, crop.ctypes.data_as(U8))
    near_ms = (time.perf_counter() - t0) * 1000.0 / iters

    speedup = bilin_ms / near_ms
    assert speedup >= 1.8, (
        f"Expected large-ROI nearest-superpixel >=1.8x faster than bilinear on 4K RAW10, "
        f"got {speedup:.2f}x (bilinear={bilin_ms:.3f} ms, nearest={near_ms:.3f} ms)"
    )


def test_sensor_tone_slot_isolates_flip_and_stride(pipeline):
    dark = np.full((480, 640), 72, dtype=np.uint8)
    bright = np.full((480, 640), 220, dtype=np.uint8)

    # Stream A: (640x480, phase=0, flip=0, pad=7), dark scene -> high gain.
    for seq in range(1, 5):
        a = pack(dark, 0, flip=0, extra_pad=7)
        a.seq = seq
        a.timestamp = 200000 + seq * 33333
        out_a = preview_rgb(pipeline, a)
    dark_baseline = float(out_a.mean())

    # Stream B: identical (width, height, stride, phase) but flip=1, bright scene -> low gain.
    for seq in range(1, 5):
        b = pack(bright, 0, flip=1, extra_pad=7)
        b.seq = seq
        b.timestamp = 200000 + seq * 33333
        out_b = preview_rgb(pipeline, b)
    bright_baseline = float(out_b.mean())

    # Re-run Stream A and Stream B: neither should have contaminated the other's EMA.
    a5 = pack(dark, 0, flip=0, extra_pad=7)
    a5.seq = 5
    a5.timestamp = 200000 + 5 * 33333
    assert abs(float(preview_rgb(pipeline, a5).mean()) - dark_baseline) < 1.0

    b5 = pack(bright, 0, flip=1, extra_pad=7)
    b5.seq = 5
    b5.timestamp = 200000 + 5 * 33333
    assert abs(float(preview_rgb(pipeline, b5).mean()) - bright_baseline) < 1.0

    # Stream C: identical (width, height, phase, flip=0) but different stride -> also isolated.
    for seq in range(1, 5):
        c = pack(bright, 0, flip=0, extra_pad=23)
        c.seq = seq
        c.timestamp = 200000 + seq * 33333
        preview_rgb(pipeline, c)

    a6 = pack(dark, 0, flip=0, extra_pad=7)
    a6.seq = 6
    a6.timestamp = 200000 + 6 * 33333
    assert abs(float(preview_rgb(pipeline, a6).mean()) - dark_baseline) < 1.0


def make_mesh_cfg(base_cfg, tmp_path, model_bytes, name="mesh_alt.rknn"):
    mesh_path = tmp_path / name
    mesh_path.write_bytes(model_bytes)
    return Config(
        base_cfg.det_model,
        bytes(mesh_path),
        base_cfg.library,
        base_cfg.score,
        base_cfg.nms,
        base_cfg.flag,
        True,
        True,
    )


def mesh_target_roi_v2(values, eyes=None):
    """Mesh-derived canonical ROI for the V2 mock's 468 face points on a 256x256 crop."""
    idx = np.arange(468)
    pts = np.column_stack((64 + idx % 61, 80 + idx % 97)).astype(float)
    if eyes is not None:
        fwd = forward_roi4(values, eyes, size=256).ravel()
        for i, j in enumerate((33, 133, 263, 362)):
            pts[j, 0] = fwd[i & 2] + (3 if i & 1 else -3)
            pts[j, 1] = fwd[(i & 2) + 1]
    u, v = inverse_roi4(values, pts[:, 0], pts[:, 1], size=256)
    right = ((u[133] + u[33]) * .5, (v[133] + v[33]) * .5)
    left = ((u[362] + u[263]) * .5, (v[362] + v[263]) * .5)
    return face_roi_model(u.min(), v.min(), u.max(), v.max(), right, left)


def check_mesh_landmarks_v2(result, roi, score):
    assert result.face_ok
    assert result.score == pytest.approx(score)
    indices = np.asarray(FACE_INDICES)
    x, y = inverse_roi(roi, 64 + indices % 61, 80 + indices % 97, 256)
    np.testing.assert_allclose(np.array(result.points)[:15], np.column_stack((x, y)), atol=1e-6, rtol=0)
    # Must reflect Identity_1 (+4.0 -> 0.9820), never Identity_2 (+1.0 -> 0.7311).
    np.testing.assert_allclose(result.confidence[:15], 1 / (1 + np.exp(-4)), atol=1e-7, rtol=0)
    assert result.confidence[15:] == [0] * 10
    assert result.glare[:15] == [1] * 15
    assert result.next_roi.valid
    base = roi_values(roi)
    expected = blend_roi_model(base, mesh_target_roi_v2(base), False)
    np.testing.assert_allclose(roi_values(result.next_roi), expected, atol=2e-5)


def test_v2_fp16_unit_lut_is_bit_exact_all_256(pipeline, mock_runtime, tmp_path):
    mock, base_cfg = mock_runtime
    cfg = make_mesh_cfg(base_cfg, tmp_path, b"2", "facemesh_v2.rknn")
    mock.mock_mode(0)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        err = C.create_string_buffer(128)
        mock.mock_reset()
        assert ops.self_check(ctx, err, len(err)) == 0
        assert err.value == b""
        assert (mock.mock_det_calls(), mock.mock_mesh_calls(), mock.mock_fp16_calls()) == (1, 2, 1)

        # Craft a 256x256 RGB image whose row 0 holds byte values 0..255 exactly.
        # Unrotated ROI centered at (127.5, 127.5) with size 256 samples integer coords (x, y).
        pixels = np.full((256, 256, 3), 160, dtype=np.uint8)
        pixels[0, :, :] = np.arange(256, dtype=np.uint8)[:, None]
        view = RGB(pixels.ctypes.data_as(U8), 256, 256, 867, 1)
        roi = ROI(True, 127.5, 127.5, 256.0, 0.0)
        result = Landmarks()
        assert ops.rgb(ctx, view, roi, False, result, None) == 0
        assert result.face_ok and not result.full
        assert mock.mock_fp16_calls() == 2

        captured = (C.c_uint16 * 256)()
        mock.mock_get_fp16_row(captured)
        actual = np.array(captured, dtype=np.uint16)
        reference = np.float16(np.arange(256, dtype=np.float32) / 255.0).view(np.uint16)
        assert int(actual[0]) == 0x0000
        assert int(actual[255]) == 0x3C00
        assert int(actual[128]) == 0x3804
        np.testing.assert_array_equal(actual, reference)
    finally:
        ops.destroy(ctx)


@pytest.mark.parametrize(
    "variant,model_id",
    [
        ("std-names", b"2"),
        ("reversed-names", b"R"),
        ("anon-ndims", b"N"),
        ("anon-ambig-swap", b"A"),
    ],
)
@pytest.mark.parametrize("input_mode", ["rgb", "raw10-gray", "raw10-color"])
def test_v2_auto_detect_disambiguation_and_pipeline(pipeline, mock_runtime, tmp_path, variant, model_id, input_mode):
    mock, base_cfg = mock_runtime
    cfg = make_mesh_cfg(base_cfg, tmp_path, model_id, f"facemesh_v2_{variant}.rknn")
    raw_mode = input_mode != "rgb"
    cfg.gray = input_mode != "raw10-color"
    mock.mock_mode(0)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        err = C.create_string_buffer(128)
        mock.mock_reset()
        assert ops.self_check(ctx, err, len(err)) == 0
        assert err.value == b""
        assert (mock.mock_det_calls(), mock.mock_mesh_calls(), mock.mock_fp16_calls()) == (1, 2, 1)
        mock.mock_reset()

        # Non-blank scene (160 != 128) yields Identity_1 = +4.0 (face) while Identity_2 = +1.0.
        pixels = np.full((240, 320, 3), 160, dtype=np.uint8)
        view = pack(pixels[:, :, 0], 2, 1) if raw_mode else RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 4)
        detect = ops.raw if raw_mode else ops.rgb
        result = Landmarks()
        hint = ROI(True, 145.3, 127.8, 83.1, -0.58)

        # Full detection -> 256x256 V2 mesh.
        assert detect(ctx, view, hint, True, result, None) == 0
        assert result.full and result.width == 320 and result.height == 240 and result.timestamp == 867
        expected_roi = mock_detector_roi()
        np.testing.assert_allclose(
            roi_values(result.used_roi), roi_values(expected_roi), atol=2e-5, rtol=0,
        )
        check_mesh_landmarks_v2(result, result.used_roi, 0.97)
        assert (mock.mock_det_calls(), mock.mock_mesh_calls(), mock.mock_fp16_calls()) == (1, 1, 1)

        # ROI-skip tracking -> 256x256 V2 mesh without RetinaFace.
        assert detect(ctx, view, hint, False, result, None) == 0
        assert not result.full
        check_mesh_landmarks_v2(result, hint, 1 / (1 + np.exp(-4)))
        assert (mock.mock_det_calls(), mock.mock_mesh_calls(), mock.mock_fp16_calls()) == (1, 2, 2)

        # Identity_1 drops to -14.5 while Identity_2 stays +1.0: MUST lose face and fall back to RetinaFace.
        mock.mock_drop()
        assert detect(ctx, view, hint, False, result, None) == 0
        assert result.full
        check_mesh_landmarks_v2(result, result.used_roi, 0.97)
        assert (mock.mock_det_calls(), mock.mock_mesh_calls(), mock.mock_fp16_calls()) == (2, 4, 4)

        # Blank 128-gray RGB image also triggers Identity_1 = -14.5 (never fooled by Identity_2 = +1.0).
        if not raw_mode:
            blank = np.full((240, 320, 3), 128, dtype=np.uint8)
            blank_view = RGB(blank.ctypes.data_as(U8), 320, 240, 868, 5)
            assert ops.rgb(ctx, blank_view, hint, False, result, None) == 0
            assert result.full and not result.face_ok

        # NaN in the 478th iris landmark (index 477) must be caught and rejected fail-closed.
        mock.mock_nan()
        assert detect(ctx, view, hint, False, result, None) == 0
        assert not result.face_ok
        assert not result.next_roi.valid
        assert result.confidence[:] == [0] * 25
    finally:
        ops.destroy(ctx)


@pytest.mark.parametrize("mock_mode,expect_fp16", [(0, True), (3, True), (1, False), (2, False)],
                         ids=["v2-fp16-exact", "v2-fp16-within-tol", "v2-fp16-diff-fail", "v2-uint8-only"])
def test_v2_fp16_self_check_modes(pipeline, mock_runtime, tmp_path, mock_mode, expect_fp16):
    mock, base_cfg = mock_runtime
    cfg = make_mesh_cfg(base_cfg, tmp_path, b"R", "facemesh_v2_modes.rknn")
    mock.mock_mode(mock_mode)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        err = C.create_string_buffer(128)
        mock.mock_reset()
        assert ops.self_check(ctx, err, len(err)) == 0
        if expect_fp16:
            assert err.value == b""
        else:
            assert b"FP16 pass-through disabled" in err.value
        mock.mock_reset()
        pixels = np.full((240, 320, 3), 160, dtype=np.uint8)
        view = RGB(pixels.ctypes.data_as(U8), 320, 240, 867, 1)
        roi = ROI(True, 150.0, 120.0, 80.0, 0.1)
        result = Landmarks()
        assert ops.rgb(ctx, view, roi, False, result, None) == 0
        assert result.face_ok and not result.full
        assert mock.mock_fp16_calls() == (1 if expect_fp16 else 0)
    finally:
        mock.mock_mode(0)
        ops.destroy(ctx)


@pytest.mark.parametrize("angle", [-0.35, 0.0, 0.35])
@pytest.mark.parametrize("raw_mode", [False, True], ids=["rgb", "raw10"])
def test_v2_rotated_roi_crop_and_pixel_center_symmetry(pipeline, mock_runtime, tmp_path, angle, raw_mode):
    mock, base_cfg = mock_runtime
    cfg = make_mesh_cfg(base_cfg, tmp_path, b"2", "facemesh_v2_geom.rknn")
    mock.mock_mode(2)
    mock.mock_default_eyes()
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p()
    assert ops.init(C.byref(ctx), C.byref(cfg)) == 0
    try:
        roi = ROI(True, 328.5, 241.5, 165.0, angle)
        y, x = np.indices((480, 640))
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
        np.testing.assert_allclose(forward_roi4(roi_values(roi), native, size=256), [70, 86], atol=1e-10)
        image = preview_rgb(pipeline, view) if raw_mode else pixels
        px, py = native / (2 if raw_mode else 1)
        expected = bilinear_reference(image, np.asarray(px), np.asarray(py))[0]
        assert abs(mock.mock_crop_pixel() - int(expected)) <= 1

        # Verify pixel-center symmetry on 256x256 grid: (0,0)/(255,255) & center (127.5,127.5).
        mock.mock_set_corners(0.0, 0.0, 255.0, 255.0, 0.0, 255.0, 255.0, 0.0, 127.5, 127.5)
        sym = Landmarks()
        assert detect(ctx, view, roi, False, sym, None) == 0
        assert sym.face_ok and not sym.full
        pts = np.array(sym.points)[:5]
        np.testing.assert_allclose(pts[4], [roi.cx, roi.cy], atol=1e-9, rtol=0)
        np.testing.assert_allclose((pts[0] + pts[1]) * 0.5, [roi.cx, roi.cy], atol=1e-9, rtol=0)
        np.testing.assert_allclose((pts[2] + pts[3]) * 0.5, [roi.cx, roi.cy], atol=1e-9, rtol=0)
        if angle == 0.0:
            half_extent = (127.5 / 256.0) * roi.size
            np.testing.assert_allclose(pts[0], [roi.cx - half_extent, roi.cy - half_extent], atol=1e-9)
            np.testing.assert_allclose(pts[1], [roi.cx + half_extent, roi.cy + half_extent], atol=1e-9)
    finally:
        mock.mock_clear_corners()
        mock.mock_mode(0)
        ops.destroy(ctx)


@pytest.mark.parametrize(
    "label,bad_id",
    [
        ("256-with-2-outputs", b"X"),
        ("192-with-3-outputs", b"Y"),
        ("256-3out-468pts", b"Z"),
        ("192-2out-478pts", b"W"),
        ("128-unsupported-size", b"Q"),
        ("256-3out-dup-landmarks", b"V"),
    ],
)
def test_malformed_mesh_models_cleanly_rejected(pipeline, mock_runtime, tmp_path, label, bad_id):
    mock, base_cfg = mock_runtime
    cfg = make_mesh_cfg(base_cfg, tmp_path, bad_id, f"bad_{label}.rknn")
    mock.mock_mode(0)
    ops = pipeline.dv_rknn_detector_ops().contents
    ctx = C.c_void_p(0xdeadbeef)
    assert ops.init(C.byref(ctx), C.byref(cfg)) != 0
    assert ctx.value is None
    assert mock.mock_active_count() == 0
