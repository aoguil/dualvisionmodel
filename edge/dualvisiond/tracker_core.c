#define _POSIX_C_SOURCE 200809L
#include "tracker_core.h"
#include "../nir25/geometry.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DV_PI 3.14159265358979323846
#define DV_MAX_GAP_S 0.4
#define DV_MAX_GAP_US UINT64_C(400000)
#define DV_MDEG_PER_RAD (180000.0 / DV_PI)

/* Mac-parity display cascade. Both stages run in width-normalized [0..1]
 * space. The observation stage feeds the overlay stage so micro-jitter is
 * attenuated twice before it reaches the canvas. */
#define DV_DISPLAY_MIN_CUTOFF 0.55
#define DV_DISPLAY_BETA 36.0
#define DV_DISPLAY_DERIVATIVE_CUTOFF 1.5
/* Stationary hysteresis: a sub-1.8e-3 normalized delta on a slow filter
 * (velocity in normalized units/s) is fed at 20% strength so a still face
 * freezes. Anything above the band (real motion is > 5e-3) passes untouched
 * and beta opens normally. */
#define DV_DISPLAY_DEADBAND 0.0018
#define DV_DISPLAY_DEADBAND_SCALE 0.20
#define DV_DISPLAY_DEADBAND_VELOCITY 0.15
#define DV_DISPLAY_JUMP 0.15
/* Display-only hold across 1..3 missing frames (<= 150 ms at 20 fps).
 * Laser safety always sees the raw missing observation on frame 0. */
#define DV_DISPLAY_HOLD_FRAMES 3u
#define DV_DET_REFRESH_LOCKED_US 2000000.0
/* Rigid personal-skull stabilization for the display only. */
#define DV_SKULL_3D_MIN_CUTOFF 1.2
#define DV_SKULL_3D_BETA 0.03
#define DV_SKULL_3D_DERIVATIVE_CUTOFF 1.5
#define DV_SKULL_3D_RMSE_LIMIT_PX 12.0
#define DV_SKULL_3D_MIN_COMMON 6u
#define DV_SKULL_3D_BLEND_GATE_PX 18.0
#define DV_SKULL_3D_BLEND_WEIGHT 0.45
#define DV_SKULL_3D_PROFILE_WEIGHT 0.65
#define DV_SKULL_3D_PROFILE_YAW_DEG 22.0

typedef struct {
    dv_roi_box_t box;
    double vx, vy, vs, va;
    uint64_t ts, interval_us, last_detect;
} view_hint_t;

#define DV_SEARCH_TTL_US UINT64_C(150000)
#define DV_ATTITUDE_SKEW_US UINT64_C(25000)

typedef struct {
    uint64_t ts;
    dv_roi_box_t roi[2];
    vec3 eye_cam0;
} search_seed_t;

typedef struct {
    enum dv_home_phase phase;
    enum dv_hint_reject_reason reason, sample_error;
    uint64_t epoch, start, ready, complete, sample_ts, last_wide, patrol_start;
    double yaw, pitch;
    dv_roi_box_t previous;
    bool stereo_single, stopped, patrol_found;
    dv_homing_hint_t hint;
} homing_t;

struct dv_tracker {
    dv_tracker_cfg_t cfg;
    nir25_session_t session;
    uint8_t target_id;
    uint8_t previous_target;
    enum dv_track_state track_state;
    unsigned good_frames;
    uint64_t seq, previous_ts;
    double fps;
    view_hint_t hints[2];
    int wide;
    bool recovering;
    uint64_t capture_us[2];
    search_seed_t seed;
    uint64_t search_ts;
    dv_roi_box_t search[2];
    homing_t home;
    dv_one_euro_t display_obs_uv[2][NIR25_POINT_COUNT];
    dv_one_euro_t display_out_uv[2][NIR25_POINT_COUNT];
    uint8_t miss_streak[2];
    bool last_disp_valid[2];
    double last_disp_uv[2][NIR25_POINT_COUNT][2];
    double last_disp_conf[2][NIR25_POINT_COUNT];
    dv_one_euro_t points[NIR25_SKULL_COUNT], centroid_filter;
    dv_kalman3d_t lead;
    double previous_xyz[NIR25_SKULL_COUNT][3];
    uint32_t observed;
    double head_speed;
    int32_t pan_mdeg, tilt_mdeg;
};

static bool finite3(const double v[3])
{
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

static double dot3(const double a[3], const double b[3])
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static double norm3(const double v[3])
{
    return sqrt(dot3(v, v));
}

static double alpha(double cutoff, double dt)
{
    double r = 2 * DV_PI * cutoff * dt;
    return r / (r + 1);
}

void dv_one_euro_init(dv_one_euro_t *f, double min_cutoff, double beta, double derivative_cutoff)
{
    *f = (dv_one_euro_t){.min_cutoff = min_cutoff, .beta = beta,
                         .derivative_cutoff = derivative_cutoff};
}

void dv_one_euro_reset(dv_one_euro_t *f)
{
    dv_one_euro_init(f, f->min_cutoff, f->beta, f->derivative_cutoff);
}

bool dv_one_euro_update(dv_one_euro_t *f, const double in[3], double ts, double out[3])
{
    if (!in || !finite3(in) || !isfinite(ts)) {
        dv_one_euro_reset(f);
        return false;
    }
    double dt = ts - f->last_ts_s;
    if (!f->initialized || dt <= 0 || dt > DV_MAX_GAP_S) {
        memcpy(f->value, in, sizeof(f->value));
        memset(f->velocity, 0, sizeof(f->velocity));
    } else {
        double a = alpha(f->derivative_cutoff, dt);
        for (unsigned i = 0; i < 3; ++i)
            f->velocity[i] += a * ((in[i] - f->prev[i]) / dt - f->velocity[i]);
        a = alpha(f->min_cutoff + f->beta * norm3(f->velocity), dt);
        for (unsigned i = 0; i < 3; ++i)
            f->value[i] += a * (in[i] - f->value[i]);
    }
    memcpy(f->prev, in, sizeof(f->prev));
    f->last_ts_s = ts;
    f->initialized = true;
    if (!finite3(f->value)) {
        dv_one_euro_reset(f);
        return false;
    }
    memcpy(out, f->value, sizeof(f->value));
    return true;
}

void dv_kalman3d_init(dv_kalman3d_t *k, double process_var, double meas_var)
{
    *k = (dv_kalman3d_t){.process_var = process_var, .meas_var = meas_var};
}

void dv_kalman3d_reset(dv_kalman3d_t *k)
{
    dv_kalman3d_init(k, k->process_var, k->meas_var);
}

void dv_kalman3d_update(dv_kalman3d_t *k, const double z[3], double ts,
                        double out[3], double velocity[3])
{
    if (!z || !finite3(z) || !isfinite(ts) ||
        !isfinite(k->process_var) || k->process_var < 0 ||
        !isfinite(k->meas_var) || k->meas_var <= 0) {
        dv_kalman3d_reset(k);
    } else {
        double dt = ts - k->last_ts_s;
        if (!k->initialized || dt <= 1e-6 || dt > DV_MAX_GAP_S) {
            dv_kalman3d_reset(k);
            for (unsigned i = 0; i < 3; ++i) {
                k->x[i] = z[i];
                k->P[i][i] = 4;
                k->P[i+3][i+3] = 2500;
            }
            k->initialized = true;
        } else {
            /* The covariance stays block diagonal by spatial axis. Apply
             * the 2x2 prediction and Joseph update to each independent block. */
            dt = fmin(dt, 0.25);
            double qvv = k->process_var * dt * dt;
            double qpv = 0.5 * dt * qvv;
            double qpp = 0.5 * dt * qpv;
            for (unsigned p = 0; p < 3; ++p) {
                unsigned v = p + 3;
                double vv = k->P[v][v] + qvv;
                double pv = k->P[p][v] + dt*k->P[v][v] + qpv;
                double pp = k->P[p][p] + 2*dt*k->P[p][v] + dt*dt*k->P[v][v] + qpp;
                double kp = pp / (pp + k->meas_var), kv = pv / (pp + k->meas_var);
                double pred = k->x[p] + dt*k->x[v];
                double residual = z[p] - pred;
                k->x[p] = pred + kp*residual;
                k->x[v] += kv*residual;
                double a = 1 - kp;
                k->P[p][p] = a*a*pp + kp*kp*k->meas_var;
                k->P[p][v] = k->P[v][p] = a*(pv - kv*pp) + kp*kv*k->meas_var;
                k->P[v][v] = vv - 2*kv*pv + kv*kv*(pp + k->meas_var);
            }
            double speed = norm3(k->x + 3);
            if (speed > 600)
                for (unsigned i = 3; i < 6; ++i)
                    k->x[i] *= 600 / speed;
        }
        k->last_ts_s = ts;
        if (!finite3(k->x) || !finite3(k->x + 3))
            dv_kalman3d_reset(k);
    }
    memcpy(out, k->x, 3*sizeof(double));
    memcpy(velocity, k->x + 3, 3*sizeof(double));
}

bool dv_kalman3d_predict(const dv_kalman3d_t *k, double horizon, double out[3])
{
    if (!k->initialized || !isfinite(horizon))
        return false;
    horizon = fmax(0, fmin(horizon, 0.050));
    for (unsigned i = 0; i < 3; ++i)
        out[i] = k->x[i] + k->x[i+3]*horizon;
    return finite3(out);
}

/* The profile has a versioned top-level object with arbitrary enrollment
 * metadata. Parse the entire document before changing the live session. */
static void json_space(const char **p)
{
    while (**p && strchr(" \r\n\t", **p))
        ++*p;
}

static bool json_take(const char **p, char token)
{
    json_space(p);
    if (**p != token)
        return false;
    ++*p;
    return true;
}

static bool json_string(const char **p, char key[16])
{
    if (!json_take(p, '"'))
        return false;
    unsigned len = 0;
    while (**p != '"') {
        unsigned ch = (unsigned char)**p;
        if (ch < 32)
            return false;
        ++*p;
        if (ch == '\\') {
            ch = (unsigned char)**p;
            if (!ch || !strchr("\"\\/bfnrtu", (int)ch))
                return false;
            ++*p;
            if (ch == 'u') {
                ch = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    const char *digits = "0123456789abcdefABCDEF";
                    const char *hex = **p ? strchr(digits, **p) : NULL;
                    if (!hex)
                        return false;
                    unsigned n = (unsigned)(hex - digits);
                    ch = 16*ch + (n < 16 ? n : n - 6);
                    ++*p;
                }
            }
        }
        if (key && len < 15)
            key[len++] = ch > 0 && ch < 128 ? (char)ch : '?';
    }
    ++*p;
    if (key)
        key[len] = 0;
    return true;
}

static bool digit(char ch)
{
    return ch >= '0' && ch <= '9';
}

static bool json_number(const char **p, double *out)
{
    json_space(p);
    const char *end = *p;
    if (*end == '-')
        ++end;
    if (!digit(*end))
        return false;
    if (*end++ != '0')
        while (digit(*end))
            ++end;
    if (*end == '.') {
        if (!digit(*++end))
            return false;
        while (digit(*end))
            ++end;
    }
    if (*end == 'e' || *end == 'E') {
        ++end;
        if (*end == '+' || *end == '-')
            ++end;
        if (!digit(*end))
            return false;
        while (digit(*end))
            ++end;
    }
    if (out) {
        char *parsed;
        *out = strtod(*p, &parsed);
        if (parsed != end || !isfinite(*out))
            return false;
    }
    *p = end;
    return true;
}

static bool json_skip(const char **p, unsigned depth)
{
    json_space(p);
    if (depth == 0)
        return false;
    switch (**p) {
    case '{':
    case '[': {
        bool object = *(*p)++ == '{';
        char close = object ? '}' : ']';
        if (json_take(p, close))
            return true;
        do {
            if (object && (!json_string(p, NULL) || !json_take(p, ':')))
                return false;
            if (!json_skip(p, depth - 1))
                return false;
        } while (json_take(p, ','));
        return json_take(p, close);
    }
    case '"':
        return json_string(p, NULL);
    case 't':
    case 'f':
    case 'n': {
        const char *literal = **p == 't' ? "true" : **p == 'f' ? "false" : "null";
        size_t len = strlen(literal);
        if (strncmp(*p, literal, len))
            return false;
        *p += len;
        return true;
    }
    default:
        return json_number(p, NULL);
    }
}

static bool json_skull(const char *p, double pts[NIR25_SKULL_COUNT][3])
{
    bool have_version = false, have_points = false;
    if (!json_take(&p, '{'))
        return false;
    do {
        char key[16];
        if (!json_string(&p, key) || !json_take(&p, ':'))
            return false;
        if (strcmp(key, "schema_version") == 0) {
            double version;
            if (have_version || !json_number(&p, &version) || version != 1)
                return false;
            have_version = true;
        } else if (strcmp(key, "points_mm") == 0) {
            if (have_points || !json_take(&p, '['))
                return false;
            for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
                if ((i && !json_take(&p, ',')) || !json_take(&p, '['))
                    return false;
                for (unsigned j = 0; j < 3; ++j)
                    if ((j && !json_take(&p, ',')) || !json_number(&p, &pts[i][j]))
                        return false;
                if (!json_take(&p, ']'))
                    return false;
            }
            if (!json_take(&p, ']'))
                return false;
            have_points = true;
        } else if (!json_skip(&p, 32)) {
            return false;
        }
    } while (json_take(&p, ','));
    if (!json_take(&p, '}'))
        return false;
    json_space(&p);
    return have_version && have_points && !*p;
}

static void reset_pose(dv_tracker_t *t)
{
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
        dv_one_euro_reset(&t->points[i]);
}

static void reset_motion(dv_tracker_t *t)
{
    dv_one_euro_reset(&t->centroid_filter);
    dv_kalman3d_reset(&t->lead);
    t->head_speed = 0;
}

static void reset_display_cam(dv_tracker_t *t, unsigned cam)
{
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        dv_one_euro_reset(&t->display_obs_uv[cam][i]);
        dv_one_euro_reset(&t->display_out_uv[cam][i]);
        t->last_disp_uv[cam][i][0] = 0;
        t->last_disp_uv[cam][i][1] = 0;
        t->last_disp_conf[cam][i] = 0;
    }
    t->last_disp_valid[cam] = false;
}

static void reset_display(dv_tracker_t *t)
{
    for (unsigned cam = 0; cam < 2; ++cam) {
        reset_display_cam(t, cam);
        t->miss_streak[cam] = 0;
    }
}

static void reset_tracking(dv_tracker_t *t)
{
    t->track_state = DV_STATE_SEARCHING;
    t->good_frames = 0;
    t->observed = 0;
    memset(t->hints, 0, sizeof(t->hints));
    memset(t->search, 0, sizeof(t->search));
    t->search_ts = 0;
    t->seed = (search_seed_t){0};
    t->recovering = true;
    reset_pose(t);
    reset_motion(t);
    /* The display cascade intentionally survives a jump/loss here: a
     * transient 1..3 frame dropout must not blink or snap. It is reset by
     * the per-camera hold logic, stale sessions, and profile reloads. */
}

static void set_profile_name(dv_tracker_t *t, const char *path, const char *name)
{
    char *out = t->cfg.profile_name;
    size_t capacity = sizeof(t->cfg.profile_name);
    /* The CLI supplies "default" when no profile name is selected. */
    if (name && *name && strcmp(name, "default") != 0) {
        snprintf(out, capacity, "%s", name);
        return;
    }
    const char *end = strrchr(path, '/');
    const char *start = end;
    while (start && start > path && start[-1] != '/')
        --start;
    if (start && end > start && !(end - start == 1 && start[0] == '.') &&
        !(end - start == 2 && start[0] == '.' && start[1] == '.')) {
        size_t length = (size_t)(end - start);
        snprintf(out, capacity, "%.*s", (int)(length < capacity ? length : capacity - 1), start);
    } else {
        snprintf(out, capacity, "personal");
    }
}

bool dv_tracker_load_skull_json(dv_tracker_t *t, const char *path, const char *profile_name)
{
    if (!t || !path)
        return false;
    FILE *file = fopen(path, "rb");
    if (!file)
        return false;
    enum { PROFILE_CAP = 256*1024 };
    char *content = malloc(PROFILE_CAP + 1);
    bool loaded = false;
    if (content) {
        size_t size = fread(content, 1, PROFILE_CAP + 1, file);
        double pts[NIR25_SKULL_COUNT][3];
        if (size <= PROFILE_CAP && feof(file) && !ferror(file) && !memchr(content, 0, size)) {
            content[size] = 0;
            loaded = json_skull(content, pts) && nir25_session_set_template(&t->session, pts);
        }
        free(content);
    }
    fclose(file);
    if (loaded) {
        set_profile_name(t, path, profile_name);
        reset_tracking(t);
        reset_display(t);
    }
    return loaded;
}

static double positive_or(double value, double fallback)
{
    return isfinite(value) && value > 0 ? value : fallback;
}

static bool camera_ray(const nir25_calibration_t *c, unsigned cam, double u, double v,
                       vec3 *ray)
{
    const nir25_observation_2d_t obs = {.u_px = u, .v_px = v};
    return nir25_undistort(cam ? c->K1 : c->K0, cam ? c->dist1 : c->dist0, &obs, ray);
}

static int wide_camera(const nir25_calibration_t *c)
{
    double fov[2][2];
    for (unsigned j = 0; j < 2; ++j) {
        const double *k = j ? c->K1 : c->K0;
        double w = j ? c->w1 : c->w0, h = j ? c->h1 : c->h0;
        vec3 left, right, top, bottom;
        if (!(k[2] > 0 && k[2] < w && k[5] > 0 && k[5] < h) ||
            !camera_ray(c, j, 0, k[5], &left) || !camera_ray(c, j, w, k[5], &right) ||
            !camera_ray(c, j, k[2], 0, &top) || !camera_ray(c, j, k[2], h, &bottom))
            return -1;
        fov[j][0] = atan2(length(cross(left, right)), dot(left, right));
        fov[j][1] = atan2(length(cross(top, bottom)), dot(top, bottom));
    }
    for (int j = 0; j < 2; ++j)
        if (fov[j][0] - fov[1-j][0] > 2*DV_PI/180 &&
            fov[j][1] - fov[1-j][1] > 2*DV_PI/180)
            return j;
    return -1;
}

int dv_tracker_wide_camera(const dv_tracker_t *t)
{
    return t ? t->wide : -1;
}

uint64_t dv_tracker_homing_start(dv_tracker_t *t, uint64_t start)
{
    if (!t || t->home.epoch == UINT64_MAX || start < t->home.start || start < t->home.complete)
        return 0;
    reset_tracking(t);
    reset_display(t);
    t->home = (homing_t){.phase = DV_HOME_PHASE_OBSERVING, .start = start,
        .epoch = t->home.epoch + 1, .reason = DV_HINT_NO_CAMERA,
        .sample_error = DV_HINT_UNSYNCED};
    return t->home.epoch;
}

void dv_tracker_homing_camera_ready(dv_tracker_t *t, uint64_t epoch, uint64_t ts)
{
    if (t && t->home.epoch == epoch && t->home.phase != DV_HOME_PHASE_NONE &&
        !t->home.ready && ts && ts >= t->home.start && t->wide >= 0) {
        t->home.ready = ts;
        t->home.reason = DV_HINT_NO_FACE;
    }
}

static void reject_hint(homing_t *h, enum dv_hint_reject_reason reason)
{
    h->hint = (dv_homing_hint_t){0};
    h->reason = reason;
    h->previous.valid = false;
}

void dv_tracker_homing_observe_attitude_ex(dv_tracker_t *t, uint64_t epoch, uint64_t ts,
    enum dv_attitude_ts_source source, bool reference, double yaw, double pitch, bool valid)
{
    if (!t || t->home.phase == DV_HOME_PHASE_NONE)
        return;
    homing_t *h = &t->home;
    h->sample_error = epoch != h->epoch ? DV_HINT_WRONG_EPOCH :
        source != DV_ATT_TS_ENCODER_SYNCED ? DV_HINT_UNSYNCED :
        !reference ? DV_HINT_NO_REFERENCE :
        !valid || !ts || ts < h->start || ts <= h->sample_ts ||
        !isfinite(yaw) || !isfinite(pitch) ? DV_HINT_BAD_ATTITUDE : DV_HINT_OK;
    if (h->sample_error) {
        if (h->phase == DV_HOME_PHASE_OBSERVING)
            reject_hint(h, h->sample_error);
        return;
    }
    h->sample_ts = ts;
    h->yaw = yaw;
    h->pitch = pitch;
}

void dv_tracker_homing_observe_attitude(dv_tracker_t *t, uint64_t ts,
                                        double yaw, double pitch, bool valid)
{
    if (t)
        dv_tracker_homing_observe_attitude_ex(t, t->home.epoch, ts,
            DV_ATT_TS_UART_RX_ONLY, false, yaw, pitch, valid);
}

static enum dv_hint_reject_reason hint_status(const homing_t *h, uint64_t now)
{
    const dv_homing_hint_t *v = &h->hint;
    if (h->reason)
        return h->reason;
    if (!h->epoch || v->home_epoch != h->epoch)
        return DV_HINT_WRONG_EPOCH;
    if (now < v->camera_ts_us || now < v->attitude_ts_us ||
        now - v->camera_ts_us > v->hint_ttl_us)
        return DV_HINT_EXPIRED;
    return DV_HINT_OK;
}

bool dv_tracker_get_homing_hint(const dv_tracker_t *t, dv_homing_hint_t *hint)
{
    if (hint)
        *hint = (dv_homing_hint_t){0};
    if (!t || hint_status(&t->home, t->previous_ts > t->home.complete ?
                          t->previous_ts : t->home.complete))
        return false;
    if (hint)
        *hint = t->home.hint;
    return true;
}

void dv_tracker_homing_complete_epoch(dv_tracker_t *t, uint64_t epoch, uint64_t ts)
{
    if (!t || t->home.phase != DV_HOME_PHASE_OBSERVING || epoch != t->home.epoch ||
        ts < t->home.start || ts < t->home.last_wide || ts < t->home.sample_ts)
        return;
    t->home.phase = DV_HOME_PHASE_COMPLETE;
    t->home.complete = ts;
    reset_tracking(t);
    reset_display(t);
}

void dv_tracker_homing_complete(dv_tracker_t *t, uint64_t ts)
{
    if (t)
        dv_tracker_homing_complete_epoch(t, t->home.epoch, ts);
}

void dv_tracker_patrol_begin(dv_tracker_t *t, uint64_t epoch, uint64_t ts)
{
    if (t && t->home.phase == DV_HOME_PHASE_COMPLETE && epoch == t->home.epoch &&
        ts && ts >= t->home.complete && !t->home.patrol_start) {
        t->home.patrol_start = ts;
        if (!t->home.reason)
            reject_hint(&t->home, DV_HINT_CONSUMED);
    }
}

void dv_tracker_patrol_finished(dv_tracker_t *t, uint64_t epoch)
{
    if (t && epoch == t->home.epoch && t->home.patrol_start)
        t->home.stopped = true;
}

static bool patrol_stopped(const homing_t *h, uint64_t now)
{
    return h->stopped || (h->patrol_start && now >= h->patrol_start &&
                          now - h->patrol_start >= DV_PATROL_TIMEOUT_US);
}

static bool matched_sample(uint64_t a, uint64_t b)
{
    return (a > b ? a-b : b-a) <= DV_ATTITUDE_SKEW_US;
}

void dv_tracker_boot_recovery_plan(const dv_tracker_t *t, uint64_t now, bool current,
                                   dv_boot_recovery_plan_t *out)
{
    if (!out)
        return;
    *out = (dv_boot_recovery_plan_t){.plan = DV_BOOT_PLAN_WAIT_HOME_COMPLETE,
        .yaw_min_deg = -140, .yaw_max_deg = 140, .pitch_min_deg = 1, .pitch_max_deg = 60};
    if (!t)
        return;
    const homing_t *h = &t->home;
    out->phase = h->phase;
    out->home_epoch = h->epoch;
    out->home_start_ts_us = h->start;
    out->cam_ready_ts_us = h->ready;
    out->home_complete_ts_us = h->complete;
    out->hint_reject_reason = hint_status(h, now);
    out->hint_valid = out->hint_reject_reason == DV_HINT_OK;
    if (out->hint_valid)
        out->hint = h->hint;
    if (h->phase != DV_HOME_PHASE_COMPLETE || now < h->complete)
        return;
    uint64_t elapsed = h->patrol_start && now >= h->patrol_start ? now-h->patrol_start : 0;
    if (!h->patrol_found && patrol_stopped(h, now)) {
        out->plan = DV_BOOT_PLAN_STOP;
        return;
    }
    bool ready = current && h->stereo_single && !h->sample_error &&
                 h->sample_ts >= h->complete && h->sample_ts <= now;
    for (unsigned j = 0; j < 2; ++j) {
        uint64_t ts = t->capture_us[j];
        ready &= now >= ts && now-ts <= t->cfg.max_frame_age_ms*1000 &&
                 matched_sample(ts, h->sample_ts);
    }
    if (ready) {
        out->plan = DV_BOOT_PLAN_RELOCK_CURRENT;
    } else if (h->patrol_found) {
        out->plan = DV_BOOT_PLAN_STOP;
    } else if (out->hint_valid) {
        out->plan = DV_BOOT_PLAN_LOOK_AT_HINT;
        out->saved_sweep = true;
    } else {
        out->plan = DV_BOOT_PLAN_BOUNDED_PATROL;
        out->patrol_round_trips = 1;
        out->patrol_timeout_us = DV_PATROL_TIMEOUT_US - elapsed;
    }
}

dv_tracker_t *dv_tracker_create(const dv_tracker_cfg_t *cfg)
{
    nir25_calibration_t calibration;
    if (!cfg || !nir25_calibration_load(cfg->calib_dvsc_path, &calibration))
        return NULL;
    dv_tracker_t *t = calloc(1, sizeof(*t));
    if (!t)
        return NULL;
    t->wide = wide_camera(&calibration);
    t->cfg = *cfg;
    t->cfg.min_confidence = positive_or(cfg->min_confidence, 0.35);
    t->cfg.max_pair_skew_ms = fmin(positive_or(cfg->max_pair_skew_ms, 25), DV_MAX_GAP_US / 1000.0);
    t->cfg.max_frame_age_ms = fmin(positive_or(cfg->max_frame_age_ms, 80), DV_MAX_GAP_US / 1000.0);
    t->cfg.spot_reff_mm = positive_or(cfg->spot_reff_mm, NIR25_DEFAULT_SPOT_REFF_MM);
    t->cfg.post_eval_delay_s = positive_or(cfg->post_eval_delay_s, 0.035);
    t->cfg.live_rmse_limit_px = positive_or(cfg->live_rmse_limit_px, 60);
    t->cfg.det_refresh_hz = positive_or(cfg->det_refresh_hz, 2);
    t->target_id = cfg->initial_target_id;
    nir25_init(&t->session, NULL, NULL);
    nir25_configure(&t->session, &calibration, cfg->beam_verified && cfg->hand_eye_valid,
                    positive_or(cfg->max_epipolar_px, 5), positive_or(cfg->min_ray_angle_deg, 1.5));
    if (!t->session.calibrated || (cfg->skull_json_path[0] &&
        !dv_tracker_load_skull_json(t, cfg->skull_json_path, cfg->profile_name))) {
        dv_tracker_destroy(t);
        return NULL;
    }
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
        dv_one_euro_init(&t->points[i], DV_SKULL_3D_MIN_CUTOFF, DV_SKULL_3D_BETA,
                         DV_SKULL_3D_DERIVATIVE_CUTOFF);
    for (unsigned cam = 0; cam < 2; ++cam)
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
            dv_one_euro_init(&t->display_obs_uv[cam][i], DV_DISPLAY_MIN_CUTOFF,
                             DV_DISPLAY_BETA, DV_DISPLAY_DERIVATIVE_CUTOFF);
            dv_one_euro_init(&t->display_out_uv[cam][i], DV_DISPLAY_MIN_CUTOFF,
                             DV_DISPLAY_BETA, DV_DISPLAY_DERIVATIVE_CUTOFF);
        }
    dv_one_euro_init(&t->centroid_filter, 0.8, 8, 1.5);
    dv_kalman3d_init(&t->lead, 4500.0*4500.0, 1.5*1.5);
    return t;
}

void dv_tracker_destroy(dv_tracker_t *t)
{
    free(t);
}

void dv_tracker_set_target(dv_tracker_t *t, uint8_t target_id)
{
    if (t && target_id <= NIR25_TARGET_NECK_RIGHT)
        __atomic_store_n(&t->target_id, target_id, __ATOMIC_RELAXED);
}

void dv_tracker_clear_personal_skull(dv_tracker_t *t)
{
    if (!t)
        return;
    nir25_session_t defaults;
    nir25_init(&defaults, NULL, NULL);
    memcpy(t->session.skull_template_mm, defaults.skull_template_mm,
           sizeof(t->session.skull_template_mm));
    t->session.personal_template_loaded = false;
    t->cfg.profile_name[0] = '\0';
    reset_tracking(t);
    reset_display(t);
}

static bool roi_valid(dv_roi_box_t box)
{
    return box.valid && isfinite(box.cx) && isfinite(box.cy) &&
           isfinite(box.size) && box.size > 0 && isfinite(box.angle_rad);
}

static bool continuous_roi(dv_roi_box_t a, dv_roi_box_t b)
{
    return roi_valid(a) && roi_valid(b) && fmax(a.size, b.size) <= 1.5*fmin(a.size, b.size) &&
           hypot(a.cx-b.cx, a.cy-b.cy) <= 0.5*fmin(a.size, b.size);
}

static void observe_wide(dv_tracker_t *t, const dv_view_landmarks_t *v,
                         uint64_t now, bool ambiguous, bool reversed)
{
    homing_t *h = &t->home;
    uint64_t ts = v->timestamp_us, previous = h->last_wide;
    if (ts > previous && ts <= now)
        h->last_wide = ts;
    if (!h->ready || ts < h->ready)
        return reject_hint(h, DV_HINT_NO_CAMERA);
    if (reversed || ts <= previous || ts > now || now-ts > t->cfg.max_frame_age_ms*1000)
        return reject_hint(h, DV_HINT_STALE_FRAME);
    if (ambiguous || v->face_evidence == DV_FACE_MESH)
        return reject_hint(h, DV_HINT_AMBIGUOUS);
    if (!v->face_ok && v->face_evidence == DV_FACE_NONE) {
        /* Empty sweep frames break continuity but do not erase an earlier sighting. */
        h->previous.valid = false;
        if (!h->hint.home_epoch)
            h->reason = DV_HINT_NO_FACE;
        return;
    }
    if (!v->face_ok || v->face_evidence != DV_FACE_SINGLE)
        return reject_hint(h, DV_HINT_NO_FACE);
    if (h->sample_error)
        return reject_hint(h, h->sample_error);
    if (!matched_sample(ts, h->sample_ts) || h->sample_ts > now)
        return reject_hint(h, DV_HINT_SKEW);
    const nir25_calibration_t *c = &t->session.calibration;
    dv_roi_box_t box = v->next_roi_hint;
    vec3 ray;
    if (!roi_valid(box) || (uint32_t)v->image_w != (t->wide ? c->w1 : c->w0) ||
        (uint32_t)v->image_h != (t->wide ? c->h1 : c->h0) ||
        box.cx < 0 || box.cy < 0 || box.cx >= v->image_w || box.cy >= v->image_h ||
        !camera_ray(c, t->wide, box.cx, box.cy, &ray))
        return reject_hint(h, DV_HINT_DISCONTINUOUS);
    /* Camera axes right/down/forward. Rotate about local right before base yaw. */
    double p = h->pitch * DV_PI/180;
    double forward = cos(p)*ray.z + sin(p)*ray.y;
    double up = sin(p)*ray.z - cos(p)*ray.y;
    double yaw = h->yaw + atan2(ray.x, forward)*180/DV_PI;
    double pitch = atan2(up, hypot(ray.x, forward))*180/DV_PI;
    if (!(yaw >= -140 && yaw <= 140 && pitch >= 1 && pitch <= 60))
        return reject_hint(h, DV_HINT_LIMIT);
    if (ts-previous > t->cfg.max_frame_age_ms*1000 || !continuous_roi(h->previous, box)) {
        reject_hint(h, DV_HINT_DISCONTINUOUS);
    } else {
        h->reason = DV_HINT_OK;
        h->hint = (dv_homing_hint_t){ts, h->sample_ts, yaw, pitch, h->epoch,
                                     DV_HOME_HINT_TTL_US, yaw, pitch};
    }
    h->previous = box;
}

static bool recent_search(uint64_t ts, uint64_t now)
{
    return ts && now >= ts && now - ts < DV_SEARCH_TTL_US;
}

/* Search-only optical depth. No inferred point enters the stereo observations. */
static void loss_hints(dv_tracker_t *t, const dv_view_landmarks_t *views[2])
{
    const search_seed_t *s = &t->seed;
    t->search_ts = s->ts;
    if (!views[0]->face_ok && !views[1]->face_ok) {
        memcpy(t->search, s->roi, sizeof(t->search));
        return;
    }
    if (t->wide < 0 || !views[t->wide]->face_ok)
        return;
    unsigned w = (unsigned)t->wide, tele = 1-w;
    const dv_view_landmarks_t *v = views[w];
    const nir25_calibration_t *c = &t->session.calibration;
    double u = v->pts25_uv[0][0], y = v->pts25_uv[0][1], before[2], after[2];
    vec3 ray, translation = vec(c->T_mm);
    double z = w ? add(transform(c->R, s->eye_cam0), translation).z : s->eye_cam0.z;
    if (!(z > 0 && u >= 0 && u < v->image_w && y >= 0 && y < v->image_h &&
          v->pts25_conf[0] >= t->cfg.min_confidence && v->pts25_glare[0] > 0) ||
        !camera_ray(c, w, u, y, &ray))
        return;
    vec3 p = mul(ray, z);
    if (w)
        p = transform_transpose(c->R, sub(p, translation));
    if (!nir25_project(c, tele, s->eye_cam0, before) || !nir25_project(c, tele, p, after))
        return;
    dv_roi_box_t box = s->roi[tele];
    box.cx += (float)(after[0] - before[0]);
    box.cy += (float)(after[1] - before[1]);
    int width = views[tele]->image_w, height = views[tele]->image_h;
    if (roi_valid(box) && after[0] >= 0 && after[0] < width && after[1] >= 0 &&
        after[1] < height && box.cx >= 0 && box.cx < width && box.cy >= 0 && box.cy < height)
        t->search[tele] = box;
}

static void update_hint(view_hint_t *h, const dv_view_landmarks_t *view, uint64_t now)
{
    const dv_roi_box_t box = view->next_roi_hint;
    uint64_t ts = view->timestamp_us;
    /* Each ROI follows its own capture clock, including when the stereo
     * safety gate rejects a delayed evaluation or an unsynchronized pair. */
    if (ts <= h->ts || ts > now || now - ts > DV_MAX_GAP_US)
        return;
    bool velocity = roi_valid(h->box) && ts - h->ts <= DV_MAX_GAP_US;
    h->interval_us = velocity ? ts - h->ts : 0;
    double dt = velocity ? h->interval_us*1e-6 : 1;
    h->vx = velocity ? ((double)box.cx - h->box.cx)/dt : 0;
    h->vy = velocity ? ((double)box.cy - h->box.cy)/dt : 0;
    h->vs = velocity ? ((double)box.size - h->box.size)/dt : 0;
    h->va = velocity ? remainder((double)box.angle_rad - h->box.angle_rad, 2*DV_PI)/dt : 0;
    h->box = view->face_ok && roi_valid(box) ? box : (dv_roi_box_t){0};
    h->ts = ts;
    if (view->used_full_detector)
        h->last_detect = ts;
}

static void next_hint(const dv_tracker_t *t, const view_hint_t *h, uint64_t now,
                      dv_roi_box_t *box, bool *force)
{
    dv_roi_box_t predicted = {0};
    bool stable = t->track_state == DV_STATE_LOCKED || t->track_state == DV_STATE_SOFT_3D;
    bool recent=t->cfg.measured_roi_only && now>=h->ts && now-h->ts<=120000;
    if ((stable || recent) && h->box.valid && now >= h->ts && now - h->ts <= DV_MAX_GAP_US) {
        double dt = fmin(now - h->ts, h->interval_us)*1e-6;
        /* FaceMesh freezes the input crop within its deadband. Feeding an
           extrapolated crop back as a measurement perpetuates false velocity. */
        if(t->cfg.measured_roi_only) dt=0;
        predicted = h->box;
        predicted.cx += (float)(h->vx*dt);
        predicted.cy += (float)(h->vy*dt);
        predicted.size += (float)(h->vs*dt);
        predicted.angle_rad = (float)remainder(predicted.angle_rad + h->va*dt, 2*DV_PI);
        if (!roi_valid(predicted))
            predicted = (dv_roi_box_t){0};
    }
    if (box)
        *box = predicted;
    if (force) {
        /* While a locked/soft lock has a valid ROI hint, the mesh is tracking
         * solidly and a full RetinaFace pass only needs to be a background
         * sanity check. Two seconds keeps it from injecting DET <-> ROI-SKIP
         * hiccups twice a second; the configured rate still applies when the
         * lock is not stable or the hint is stale. */
        double period_us = 1e6/t->cfg.det_refresh_hz;
        if (stable && h->box.valid)
            period_us = fmax(period_us, DV_DET_REFRESH_LOCKED_US);
        *force = !predicted.valid || !h->last_detect || now < h->last_detect ||
                 (double)(now - h->last_detect) >= period_us;
    }
}

void dv_tracker_next_hints(const dv_tracker_t *t, uint64_t now,
                           dv_roi_box_t *cam0_hint, bool *cam0_force_det,
                           dv_roi_box_t *cam1_hint, bool *cam1_force_det)
{
    if (t->recovering) {
        bool recent = recent_search(t->search_ts, now);
        dv_roi_box_t h0 = recent ? t->search[0] : (dv_roi_box_t){0};
        dv_roi_box_t h1 = recent ? t->search[1] : (dv_roi_box_t){0};
        bool fast_confirm = (t->good_frames >= 1u) && roi_valid(h0) && roi_valid(h1);
        if (cam0_hint)
            *cam0_hint = h0;
        if (cam1_hint)
            *cam1_hint = h1;
        if (cam0_force_det)
            *cam0_force_det = !fast_confirm;
        if (cam1_force_det)
            *cam1_force_det = !fast_confirm;
        return;
    }
    next_hint(t, &t->hints[0], now, cam0_hint, cam0_force_det);
    next_hint(t, &t->hints[1], now, cam1_hint, cam1_force_det);
}

static void copy_view(const dv_view_landmarks_t *view, nir25_view_observation_t *obs,
                      double uv[NIR25_POINT_COUNT][2], double conf[NIR25_POINT_COUNT])
{
    obs->width_px = view->image_w > 0 ? (uint32_t)view->image_w : 0;
    obs->height_px = view->image_h > 0 ? (uint32_t)view->image_h : 0;
    obs->timestamp_us = view->timestamp_us;
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        if (view->face_ok) {
            obs->points[i] = (nir25_observation_2d_t){view->pts25_uv[i][0],
                                                     view->pts25_uv[i][1],
                                                     view->pts25_conf[i],
                                                     view->pts25_glare[i]};
        }
        uv[i][0] = obs->points[i].u_px;
        uv[i][1] = obs->points[i].v_px;
        conf[i] = obs->points[i].confidence;
    }
}

static bool project_skull_point(const dv_tracker_t *t, unsigned cam, unsigned i, double uv[2])
{
    double jac[2][3];
    return t->points[i].initialized &&
           nir25_project_jac(&t->session.calibration, cam, vec(t->points[i].value), uv, jac);
}

/* Snapshot confidence marks display visibility for projected points only.
 * NIR25 has already consumed the unmodified observations: every value that
 * leaves this function is display-only and never feeds a safety decision.
 *
 * The display chain mirrors the Mac studio: an optional rigid 3D skull blend
 * first, then two cascaded width-normalized One-Euro stages with a stationary
 * deadband between the observation and the filters. */
static void display_view(dv_tracker_t *t, const dv_view_landmarks_t *view, unsigned cam,
                         const nir25_frame_result_t *r, bool geometry_ok, double yaw_deg,
                         double uv[NIR25_POINT_COUNT][2], double conf[NIR25_POINT_COUNT],
                         uint8_t src[NIR25_POINT_COUNT])
{
    double width = view->image_w;
    double ts = view->timestamp_us*1e-6;
    bool skull3d = geometry_ok && r->safety.reproj_valid &&
                   r->safety.reproj_rmse_px <= DV_SKULL_3D_RMSE_LIMIT_PX &&
                   r->safety.skull_common_count >= DV_SKULL_3D_MIN_COMMON;
    double weight3d = fabs(yaw_deg) > DV_SKULL_3D_PROFILE_YAW_DEG ?
                      DV_SKULL_3D_PROFILE_WEIGHT : DV_SKULL_3D_BLEND_WEIGHT;
    for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
        dv_one_euro_t *first = &t->display_obs_uv[cam][i];
        dv_one_euro_t *second = &t->display_out_uv[cam][i];
        src[i] = DV_DISPLAY_MISSING;
        if (!view->face_ok || width <= 0) {
            dv_one_euro_reset(first);
            dv_one_euro_reset(second);
            continue;
        }
        const nir25_solved_point_t *point = &r->points[i];
        bool observed = conf[i] > 0;
        double obs[2] = {uv[i][0], uv[i][1]};
        bool displayable = observed && isfinite(obs[0]) && isfinite(obs[1]);
        bool templated = false, blended = false;
        double projection[2];
        bool have3d = i < NIR25_SKULL_COUNT && skull3d &&
                      point->source != NIR25_SOURCE_MISSING &&
                      project_skull_point(t, cam, i, projection);
        if (i >= 15 && i < NIR25_SKULL_COUNT && !observed && have3d) {
            /* Template-filled ears follow the rigid skull on both views. */
            obs[0] = projection[0];
            obs[1] = projection[1];
            displayable = true;
            templated = true;
            conf[i] = 0.1;
        } else if (i < 15 && observed && have3d &&
                   hypot(projection[0] - obs[0], projection[1] - obs[1]) <=
                       DV_SKULL_3D_BLEND_GATE_PX) {
            /* Bind both cameras to the personal 3D skull. Side profiles
             * trust the rigid solve more because the mesh nose/mouth float. */
            obs[0] = (1 - weight3d)*obs[0] + weight3d*projection[0];
            obs[1] = (1 - weight3d)*obs[1] + weight3d*projection[1];
            blended = true;
        }
        if (!displayable && i >= 15 && i < NIR25_SKULL_COUNT && !observed &&
            geometry_ok && point->source != NIR25_SOURCE_MISSING &&
            nir25_project(&t->session.calibration, cam, vec(point->xyz_cam0_mm), projection)) {
            /* Soft fits that miss the 12 px gate still project their solved
             * template-filled ears exactly like the previous display path. */
            obs[0] = projection[0];
            obs[1] = projection[1];
            displayable = true;
            templated = true;
            conf[i] = 0.1;
        }
        if (!displayable) {
            dv_one_euro_reset(first);
            dv_one_euro_reset(second);
        } else {
            if (first->initialized) {
                double dx = obs[0]/width - first->prev[0];
                double dy = obs[1]/width - first->prev[1];
                if (hypot(dx, dy) > DV_DISPLAY_JUMP) {
                    /* A genuine reacquire must snap, not glide across the
                     * frame. Reset both stages so this frame is exact. */
                    dv_one_euro_reset(first);
                    dv_one_euro_reset(second);
                } else if (hypot(dx, dy) < DV_DISPLAY_DEADBAND &&
                           hypot(first->velocity[0], first->velocity[1]) <
                               DV_DISPLAY_DEADBAND_VELOCITY) {
                    obs[0] = (first->prev[0] + DV_DISPLAY_DEADBAND_SCALE*dx)*width;
                    obs[1] = (first->prev[1] + DV_DISPLAY_DEADBAND_SCALE*dy)*width;
                }
            }
            double in[3] = {obs[0]/width, obs[1]/width, 0}, stage[3], filtered[3];
            if (dv_one_euro_update(first, in, ts, stage) &&
                dv_one_euro_update(second, stage, ts, filtered)) {
                uv[i][0] = filtered[0]*width;
                uv[i][1] = filtered[1]*width;
            }
            src[i] = templated ? DV_DISPLAY_TEMPLATE :
                     blended ? DV_DISPLAY_SKULL_BLEND : DV_DISPLAY_OBSERVED;
        }
        t->last_disp_uv[cam][i][0] = displayable ? uv[i][0] : 0;
        t->last_disp_uv[cam][i][1] = displayable ? uv[i][1] : 0;
        t->last_disp_conf[cam][i] = displayable ? conf[i] : 0;
    }
}

static void rotated_beam_origin(const gb01_hand_eye_t *h, double p, double t, double out[3])
{
    const double *offset = h->beam_origin_gimbal_mm;
    double y = cos(t)*offset[1] - sin(t)*offset[2];
    double z = sin(t)*offset[1] + cos(t)*offset[2];
    out[0] = cos(p)*offset[0] + sin(p)*z;
    out[1] = y;
    out[2] = -sin(p)*offset[0] + cos(p)*z;
}

static void beam_ray(const gb01_hand_eye_t *h, double pan, double tilt,
                     double origin[3], double direction[3])
{
    double p = pan + h->pan_offset_rad, t = tilt + h->tilt_offset_rad;
    double axis[3] = {sin(p)*cos(t), -sin(t), cos(p)*cos(t)}, offset[3];
    rotated_beam_origin(h, p, t, offset);
    for (unsigned i = 0; i < 3; ++i) {
        origin[i] = dot3(h->rotation_cam0_gimbal[i], offset) + h->translation_cam0_mm[i];
        direction[i] = dot3(h->rotation_cam0_gimbal[i], axis);
    }
    /* Pass the actual calibrated ray through the core's unit-vector check. */
}

static bool solve_pan_tilt(const gb01_hand_eye_t *h, const double target[3],
                           double *pan, double *tilt)
{
    double local[3] = {0};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            local[i] += h->rotation_cam0_gimbal[j][i]*(target[j] - h->translation_cam0_mm[j]);
    if (!finite3(local) || norm3(local) < 1e-3)
        return false;
    double p = atan2(local[0], local[2]), t = atan2(-local[1], hypot(local[0], local[2]));
    if (norm3(h->beam_origin_gimbal_mm) > 1e-6) {
        for (unsigned i = 0; i < 3; ++i) {
            double offset[3], d[3];
            rotated_beam_origin(h, p, t, offset);
            for (unsigned j = 0; j < 3; ++j)
                d[j] = local[j] - offset[j];
            if (!finite3(d) || norm3(d) < 1e-3)
                return false;
            p = atan2(d[0], d[2]);
            t = atan2(-d[1], hypot(d[0], d[2]));
        }
    }
    *pan = p - h->pan_offset_rad;
    *tilt = t - h->tilt_offset_rad;
    return fabs(*pan) <= 45*DV_PI/180 && fabs(*tilt) <= 35*DV_PI/180;
}

static void head_pose(dv_tracker_t *t, dv_status_snapshot_t *out, double ts)
{
    double samples[NIR25_SKULL_COUNT][3], model_mean[3] = {0}, obs_mean[3] = {0};
    const double (*model)[3] = t->session.skull_template_mm;
    bool valid[NIR25_SKULL_COUNT];
    unsigned count = 0;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        const nir25_solved_point_t *p = &out->nir25.points[i];
        /* The smoothed 3D chain also feeds the display-only rigid skull
         * blend, so template-filled anchors are filtered too. Only
         * triangulated correspondences drive the rotation fit. */
        bool solved = p->source != NIR25_SOURCE_MISSING && finite3(p->xyz_cam0_mm);
        bool updated = dv_one_euro_update(&t->points[i], solved ? p->xyz_cam0_mm : NULL,
                                          ts, samples[i]);
        valid[i] = updated && p->source == NIR25_SOURCE_TRIANGULATED;
        if (!valid[i])
            continue;
        ++count;
        for (unsigned j = 0; j < 3; ++j) {
            model_mean[j] += model[i][j];
            obs_mean[j] += samples[i][j];
        }
    }
    if (count < NIR25_MIN_SKULL_COMMON_POINTS || !out->nir25.safety.reproj_valid)
        return;

    /* Fit a proper rotation to all observed correspondences. High-RMSE
     * solves can omit template-filled anchors, even with a usable fit. */
    double cov[4][4] = {{0}}, v[4][4], sigma[4];
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
        if (valid[i])
            for (unsigned row = 0; row < 3; ++row)
                for (unsigned col = 0; col < 3; ++col)
                    cov[row][col] += (samples[i][row] - obs_mean[row]/count) *
                                     (model[i][col] - model_mean[col]/count);
    if (!nir25_jacobi(cov, v, 3, sigma))
        return;
    unsigned order[] = {0, 1, 2};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = i + 1; j < 3; ++j)
            if (sigma[order[j]] > sigma[order[i]]) {
                unsigned temp = order[i];
                order[i] = order[j];
                order[j] = temp;
            }
    unsigned a = order[0], b = order[1];
    if (!(sigma[a] > 0 && sigma[b] > NIR25_GEOMETRY_EPS*sigma[a]))
        return;
    vec3 u0 = {cov[0][a]/sigma[a], cov[1][a]/sigma[a], cov[2][a]/sigma[a]};
    vec3 u1 = {cov[0][b]/sigma[b], cov[1][b]/sigma[b], cov[2][b]/sigma[b]};
    vec3 u2 = cross(u0, u1);
    vec3 v0 = {v[0][a], v[1][a], v[2][a]}, v1 = {v[0][b], v[1][b], v[2][b]};
    vec3 v2 = cross(v0, v1);
    vec3 up = add(add(mul(u0, v0.y), mul(u1, v1.y)), mul(u2, v2.y));
    vec3 forward = add(add(mul(u0, v0.z), mul(u1, v1.z)), mul(u2, v2.z));
    out->yaw_deg = atan2(forward.x, -forward.z)*180/DV_PI;
    out->pitch_deg = atan2(-forward.y, hypot(forward.x, forward.z))*180/DV_PI;
    out->roll_deg = atan2(up.x, -up.y)*180/DV_PI;
    out->head_pose_valid = true;
}

static void tracking_state(dv_tracker_t *t, nir25_frame_result_t *r,
                           bool faces, bool bad_geometry, bool bad_time, double ts)
{
    uint32_t seen = 0;
    unsigned common = 0;
    double delta[3] = {0}, centroid[3] = {0};
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        const nir25_solved_point_t *p = &r->points[i];
        if (p->source != NIR25_SOURCE_TRIANGULATED)
            continue;
        uint32_t bit = UINT32_C(1) << i;
        seen |= bit;
        if (t->observed & bit) {
            ++common;
            for (unsigned j = 0; j < 3; ++j)
                delta[j] += p->xyz_cam0_mm[j] - t->previous_xyz[i][j];
        }
        for (unsigned j = 0; j < 3; ++j)
            centroid[j] += p->xyz_cam0_mm[j];
        memcpy(t->previous_xyz[i], p->xyz_cam0_mm, sizeof(t->previous_xyz[i]));
    }
    nir25_safety_result_t *s = &r->safety;
    const uint32_t eye_mask = 0x0f;
    bool active = t->track_state == DV_STATE_LOCKED || t->track_state == DV_STATE_SOFT_3D ||
                  t->track_state == DV_STATE_ACQUIRING;
    bool eye_loss = ((t->observed & eye_mask) & ~seen) != 0;
    unsigned previous_count = (unsigned)__builtin_popcount(t->observed);
    bool abrupt_loss = common*2 < previous_count || eye_loss;
    /* A high-residual fit can still guide the next crop. Its triangulated
     * depth and changing point mask are too noisy for jump classification. */
    bool soft_fit = s->reproj_valid && s->reproj_rmse_px > NIR25_MAX_REPROJ_RMSE_PX;
    /* Allow moderate display residuals even with the CLI's 8 px default. */
    bool visual_outlier = s->reproj_valid &&
                          s->reproj_rmse_px > fmax(12, t->cfg.live_rmse_limit_px);
    bool jump = (active && !faces) ||
                (!soft_fit && ((common && norm3(delta) > 120*common) ||
                               (active && abrupt_loss)));
    t->observed = seen;
    if (jump || (active && (bad_geometry || visual_outlier))) {
        reset_tracking(t);
        t->track_state = DV_STATE_JUMP_REJECT;
        s->cutoff_laser = true;
        s->cutoff_reasons |= NIR25_CUTOFF_INVALID_INPUT;
        return;
    }

    bool clean = faces && !bad_geometry && !bad_time && s->reproj_valid &&
                 s->reproj_rmse_px <= fmin(t->cfg.live_rmse_limit_px, NIR25_MAX_REPROJ_RMSE_PX) &&
                 (seen & eye_mask) == eye_mask;
    if (clean) {
        if (t->good_frames < DV_REQUIRED_LOCK_FRAMES)
            ++t->good_frames;
        t->track_state = t->good_frames == DV_REQUIRED_LOCK_FRAMES ?
                         DV_STATE_LOCKED : DV_STATE_ACQUIRING;
        for (unsigned j = 0; j < 3; ++j)
            centroid[j] /= s->skull_common_count;
        double filtered[3];
        if (common && t->centroid_filter.initialized) {
            /* Integrate only matching observations so a changed landmark mask
             * cannot turn into an apparent translation. */
            for (unsigned j = 0; j < 3; ++j)
                centroid[j] = t->centroid_filter.prev[j] + delta[j]/common;
        }
        if (dv_one_euro_update(&t->centroid_filter, centroid, ts, filtered))
            t->head_speed = norm3(t->centroid_filter.velocity);
    } else {
        t->good_frames = 0;
        t->track_state = faces && !bad_geometry && !visual_outlier && seen ?
                         DV_STATE_SOFT_3D : DV_STATE_SEARCHING;
        reset_motion(t);
        if (t->track_state == DV_STATE_SEARCHING)
            reset_pose(t);
    }
}

static bool gimbal_update(dv_tracker_t *t, nir25_frame_result_t *r, double ts,
                          double age, double evaluated_speed)
{
    const gb01_hand_eye_t *h = &t->cfg.hand_eye;
    nir25_safety_result_t *s = &r->safety;
    if (!t->cfg.hand_eye_valid || !t->cfg.beam_verified || s->cutoff_laser ||
        !s->eye_spheres_valid || !s->incidence_valid || !r->target.valid ||
        t->track_state != DV_STATE_LOCKED) {
        dv_kalman3d_reset(&t->lead);
        return false;
    }

    double pos[3], velocity[3], aim[3], pan, tilt;
    dv_kalman3d_update(&t->lead, r->target.center_cam0_mm, ts, pos, velocity);
    if (!dv_kalman3d_predict(&t->lead, t->cfg.post_eval_delay_s + age, aim) ||
        !solve_pan_tilt(h, aim, &pan, &tilt))
        return false;

    int32_t pan_mdeg = (int32_t)lround(pan*DV_MDEG_PER_RAD);
    int32_t tilt_mdeg = (int32_t)lround(tilt*DV_MDEG_PER_RAD);
    pan = pan_mdeg/DV_MDEG_PER_RAD;
    tilt = tilt_mdeg/DV_MDEG_PER_RAD;
    double origin[3], direction[3];
    beam_ray(h, pan, tilt, origin, direction);
    if (!finite3(origin) || !finite3(direction) ||
        fabs(norm3(direction) - 1) > NIR25_GEOMETRY_EPS ||
        -dot3(direction, r->target.normal_cam0) < cos(NIR25_MAX_INCIDENCE_DEG*DV_PI/180))
        return false;

    gb01_eye_t eyes[2];
    memcpy(eyes[0].center_cam0_mm, s->left_eye_center_cam0_mm, sizeof(eyes[0].center_cam0_mm));
    memcpy(eyes[1].center_cam0_mm, s->right_eye_center_cam0_mm, sizeof(eyes[1].center_cam0_mm));
    /* NI25 used the previous velocity. Include any increase measured by
     * this frame in the swept volume without reducing NI25's radius. */
    double radius = s->eye_safe_radius_mm +
                    fmax(0, t->head_speed - evaluated_speed)*(age + t->cfg.post_eval_delay_s);
    if (!gb01_swept_eye_safe(h, t->pan_mdeg/DV_MDEG_PER_RAD, t->tilt_mdeg/DV_MDEG_PER_RAD,
                            pan, tilt, eyes, 2, radius, 12, NULL)) {
        s->cutoff_laser = true;
        s->cutoff_reasons |= NIR25_CUTOFF_EYE_SPHERE_INTRUSION;
        dv_kalman3d_reset(&t->lead);
        return false;
    }
    t->pan_mdeg = pan_mdeg;
    t->tilt_mdeg = tilt_mdeg;
    return true;
}

static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec)*1e3 + (end.tv_nsec - start.tv_nsec)*1e-6;
}

void dv_tracker_step(dv_tracker_t *t, const dv_view_landmarks_t *cam0,
                     const dv_view_landmarks_t *cam1, uint64_t now, double sync_delta_ms,
                     const char *name, const dv_stage_timing_t *timing,
                     dv_status_snapshot_t *out, uint8_t packet[GB01_FRAME_BYTES])
{
    memset(out, 0, sizeof(*out));
    if (timing)
        out->timing = *timing;
    out->seq = ++t->seq;
    out->timestamp_us = now;
    out->sync_delta_ms = sync_delta_ms;
    bool reversed = t->previous_ts && now <= t->previous_ts;
    bool stale = reversed || (t->previous_ts && now - t->previous_ts > DV_MAX_GAP_US);
    if (stale) {
        reset_tracking(t);
        reset_display(t);
        t->fps = 0;
    } else if (t->previous_ts) {
        double fps = 1e6/(now - t->previous_ts);
        t->fps = t->fps > 0 ? t->fps + 0.1*(fps - t->fps) : fps;
    }
    t->previous_ts = now;
    out->fps = t->fps;

    out->target_id = __atomic_load_n(&t->target_id, __ATOMIC_RELAXED);
    if (out->target_id != t->previous_target) {
        dv_kalman3d_reset(&t->lead);
        t->previous_target = out->target_id;
    }
    /* Display hold-grace: a 1..3 frame dropout keeps the last smoothed
     * overlay (and the cascaded filters) alive so the canvas does not blink
     * or snap. The laser path below still consumes the raw missing view and
     * fails closed on the very first frame. */
    bool live[2] = {cam0->face_ok, cam1->face_ok};
    bool hold[2];
    for (unsigned cam = 0; cam < 2; ++cam) {
        if (live[cam])
            t->miss_streak[cam] = 0;
        else if (t->miss_streak[cam] < UINT8_MAX)
            ++t->miss_streak[cam];
        hold[cam] = !live[cam] && t->miss_streak[cam] <= DV_DISPLAY_HOLD_FRAMES &&
                    t->last_disp_valid[cam];
    }
    out->cam0_face_ok = live[0];
    out->cam1_face_ok = live[1];
    out->cam0_hold = hold[0];
    out->cam1_hold = hold[1];
    for (unsigned cam = 0; cam < 2; ++cam) {
        const dv_view_landmarks_t *view = cam ? cam1 : cam0;
        uint32_t mask = 0;
        if (live[cam]) {
            for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
                double u = view->pts25_uv[i][0], v = view->pts25_uv[i][1];
                if (view->pts25_conf[i] > 0 && isfinite(u) && isfinite(v) &&
                    u >= 0 && u < view->image_w && v >= 0 && v < view->image_h)
                    mask |= UINT32_C(1) << i;
            }
        }
        if (cam == 0)
            out->cam0_obs_mask = mask;
        else
            out->cam1_obs_mask = mask;
    }
    out->cam0_used_det = cam0->used_full_detector;
    out->cam1_used_det = cam1->used_full_detector;
    out->cam0_w = cam0->image_w;
    out->cam0_h = cam0->image_h;
    out->cam1_w = cam1->image_w;
    out->cam1_h = cam1->image_h;
    out->personal_template_active = t->session.personal_template_loaded;
    if (out->personal_template_active)
        memcpy(out->active_profile, t->cfg.profile_name, sizeof(out->active_profile));
    if (name)
        snprintf(out->detector_name, sizeof(out->detector_name), "%s", name);

    nir25_frame_input_t in = {.frame_id = (uint32_t)t->seq,
                              .calibration_crc32 = t->session.calibration.crc32,
                              .target_id = out->target_id};
    copy_view(cam0, &in.cam0, out->cam0_uv, out->cam0_conf);
    copy_view(cam1, &in.cam1, out->cam1_uv, out->cam1_conf);
    memcpy(out->cam0_obs_uv, out->cam0_uv, sizeof(out->cam0_obs_uv));
    memcpy(out->cam0_obs_conf, out->cam0_conf, sizeof(out->cam0_obs_conf));
    memcpy(out->cam1_obs_uv, out->cam1_uv, sizeof(out->cam1_obs_uv));
    memcpy(out->cam1_obs_conf, out->cam1_conf, sizeof(out->cam1_obs_conf));
    const dv_view_landmarks_t *views[2] = {cam0, cam1};
    bool faces = live[0] && live[1];
    bool blocked = (t->home.phase == DV_HOME_PHASE_OBSERVING) ||
                   (t->home.phase == DV_HOME_PHASE_COMPLETE &&
                    !t->home.patrol_found && patrol_stopped(&t->home, now));
    bool advancing = !reversed;
    bool ambiguous = false;
    uint64_t oldest = cam0->timestamp_us < cam1->timestamp_us ? cam0->timestamp_us : cam1->timestamp_us;
    for (unsigned j = 0; j < 2; ++j) {
        const dv_view_landmarks_t *v = views[j];
        uint64_t capture = v->timestamp_us;
        if (capture <= t->capture_us[j])
            advancing = false;
        else if (capture <= now)
            t->capture_us[j] = capture;
        ambiguous |= v->face_evidence == DV_FACE_MULTIPLE;
        blocked |= capture < t->home.complete ||
                   (v->face_ok && v->face_evidence == DV_FACE_NONE) ||
                   (t->recovering && t->good_frames == 0u && v->face_evidence == DV_FACE_MESH);
        if (t->recovering && faces)
            blocked |= !roi_valid(v->next_roi_hint) ||
                       (t->good_frames && !continuous_roi(t->search[j], v->next_roi_hint));
    }
    blocked |= ambiguous;
    if (blocked) {
        memset(in.cam0.points, 0, sizeof(in.cam0.points));
        memset(in.cam1.points, 0, sizeof(in.cam1.points));
    }
    nir25_gate_input_t *g = &in.gate;
    g->eval_timestamp_us = now;
    g->max_pair_skew_us = (uint64_t)(t->cfg.max_pair_skew_ms*1000);
    g->max_frame_age_us = (uint64_t)(t->cfg.max_frame_age_ms*1000);
    g->min_confidence = t->cfg.min_confidence;
    g->spot_reff_mm = t->cfg.spot_reff_mm;
    g->head_speed_mm_s = t->head_speed;
    g->post_eval_delay_s = t->cfg.post_eval_delay_s;
    g->eyelid_clearance_mm = 2;
    g->beam_direction_cam0[2] = 1;
    if (t->cfg.hand_eye_valid)
        beam_ray(&t->cfg.hand_eye, t->pan_mdeg/DV_MDEG_PER_RAD, t->tilt_mdeg/DV_MDEG_PER_RAD,
                 g->beam_origin_cam0_mm, g->beam_direction_cam0);

    struct timespec start = {0}, evaluated = {0}, commanded = {0};
    clock_gettime(CLOCK_MONOTONIC, &start);
    nir25_frame_result_t *r = &out->nir25;
    nir25_evaluate(&t->session, &in, r);
    clock_gettime(CLOCK_MONOTONIC, &evaluated);
    out->timing.nir25_ms = elapsed_ms(start, evaluated);
    const uint32_t invalid = NIR25_CUTOFF_NONFINITE_INPUT | NIR25_CUTOFF_INVALID_INPUT;
    bool bad_geometry = (r->safety.cutoff_reasons & invalid) ||
                     in.cam0.width_px != t->session.calibration.w0 ||
                     in.cam0.height_px != t->session.calibration.h0 ||
                     in.cam1.width_px != t->session.calibration.w1 ||
                     in.cam1.height_px != t->session.calibration.h1;
    double ts = now*1e-6;
    bool bad_time = (r->safety.cutoff_reasons & NIR25_CUTOFF_INVALID_TIMESTAMP) != 0;
    if (!advancing) {
        bad_time = true;
        r->safety.cutoff_laser = true;
        r->safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_TIMESTAMP;
    }
    if (t->home.phase == DV_HOME_PHASE_OBSERVING && t->wide >= 0) {
        observe_wide(t, views[t->wide], now, ambiguous, reversed);
        /* Never reuse one encoder sample to establish a two-frame streak. */
        t->home.sample_error = DV_HINT_UNSYNCED;
    }
    t->home.stereo_single = !blocked && !bad_time && !bad_geometry && faces &&
        cam0->face_evidence == DV_FACE_SINGLE && cam1->face_evidence == DV_FACE_SINGLE &&
        now >= oldest && now-oldest <= g->max_frame_age_us &&
        cam0->timestamp_us <= now && cam1->timestamp_us <= now &&
        cam0->timestamp_us-oldest <= g->max_pair_skew_us &&
        cam1->timestamp_us-oldest <= g->max_pair_skew_us;
    if (blocked) {
        reset_tracking(t);
        r->safety.cutoff_laser = true;
        r->safety.cutoff_reasons |= NIR25_CUTOFF_INVALID_INPUT;
    } else {
        search_seed_t previous = t->seed;
        tracking_state(t, r, faces, bad_geometry, bad_time, ts);
        memset(t->search, 0, sizeof(t->search));
        if (!faces) {
            t->recovering = true;
            if (!bad_geometry && !bad_time && recent_search(previous.ts, now)) {
                t->seed = previous; /* first loss resets the ordinary tracking filters */
                loss_hints(t, views);
            } else {
                t->seed = (search_seed_t){0};
            }
        } else if (t->good_frames) {
            if (t->track_state == DV_STATE_ACQUIRING && t->recovering) {
                /* Fresh bilateral candidates guide the next full scan. Keeping
                 * cam1 valid also avoids the optional follow crop override. */
                t->search_ts = oldest;
                for (unsigned j = 0; j < 2; ++j)
                    t->search[j] = views[j]->next_roi_hint;
            } else if (t->track_state == DV_STATE_LOCKED) {
                t->recovering = false;
                /* A successful patrol hands off to ordinary tracking permanently. */
                if (t->home.patrol_start)
                    t->home.patrol_found = true;
                t->seed = (search_seed_t){.ts = oldest,
                    .roi = {cam0->next_roi_hint, cam1->next_roi_hint},
                    .eye_cam0 = vec(r->points[0].xyz_cam0_mm)};
            }
        } else if (t->track_state == DV_STATE_SOFT_3D) {
            /* Real human faces using the generic skull template legitimately track
             * in SOFT_3D (reproj_rmse > 4 px, laser stays cut off). Clear recovering
             * so ROI-skip (30 fps / ~48 ms age) resumes instead of stalling at 23 fps. */
            t->recovering = false;
        }
    }
    faces = faces && !blocked;
    bool geometry_ok = faces && !bad_geometry && t->track_state != DV_STATE_JUMP_REJECT;
    if (!blocked && !bad_geometry && t->track_state != DV_STATE_JUMP_REJECT) {
        update_hint(&t->hints[0], cam0, now);
        update_hint(&t->hints[1], cam1, now);
        if (geometry_ok)
            head_pose(t, out, ts);
    }
    double yaw = out->head_pose_valid ? out->yaw_deg : 0;
    if (live[0]) {
        display_view(t, cam0, 0, r, geometry_ok, yaw, out->cam0_uv, out->cam0_conf,
                     out->cam0_src);
        t->last_disp_valid[0] = cam0->image_w > 0;
    } else if (!hold[0]) {
        reset_display_cam(t, 0);
        memset(out->cam0_uv, 0, sizeof(out->cam0_uv));
        memset(out->cam0_conf, 0, sizeof(out->cam0_conf));
    }
    if (live[1]) {
        display_view(t, cam1, 1, r, geometry_ok, yaw, out->cam1_uv, out->cam1_conf,
                     out->cam1_src);
        t->last_disp_valid[1] = cam1->image_w > 0;
    } else if (!hold[1]) {
        reset_display_cam(t, 1);
        memset(out->cam1_uv, 0, sizeof(out->cam1_uv));
        memset(out->cam1_conf, 0, sizeof(out->cam1_conf));
    }
    if (hold[0]) {
        memcpy(out->cam0_uv, t->last_disp_uv[0], sizeof(out->cam0_uv));
        memcpy(out->cam0_conf, t->last_disp_conf[0], sizeof(out->cam0_conf));
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i)
            out->cam0_src[i] = t->last_disp_conf[0][i] > 0 ?
                               DV_DISPLAY_HELD : DV_DISPLAY_MISSING;
    }
    if (hold[1]) {
        memcpy(out->cam1_uv, t->last_disp_uv[1], sizeof(out->cam1_uv));
        memcpy(out->cam1_conf, t->last_disp_conf[1], sizeof(out->cam1_conf));
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i)
            out->cam1_src[i] = t->last_disp_conf[1][i] > 0 ?
                               DV_DISPLAY_HELD : DV_DISPLAY_MISSING;
    }
    double age = now >= oldest ? (now - oldest)*1e-6 : 0;
    out->gimbal_flags = gimbal_update(t, r, ts, age, g->head_speed_mm_s) ?
                        GB01_FLAG_LASER_ENABLE : GB01_FLAG_HOLD;
    out->gimbal_pan_mdeg = t->pan_mdeg;
    out->gimbal_tilt_mdeg = t->tilt_mdeg;
    out->track_state = t->track_state;
    if (packet) {
        gb01_frame_t frame = {.seq = (uint32_t)t->seq, .timestamp_ms = (uint32_t)(now/1000),
                              .pan_mdeg = t->pan_mdeg, .tilt_mdeg = t->tilt_mdeg,
                              .flags = out->gimbal_flags, .watchdog_ms = 120};
        gb01_encode(&frame, packet);
    }
    clock_gettime(CLOCK_MONOTONIC, &commanded);
    out->timing.gimbal_ms = elapsed_ms(evaluated, commanded);
    out->timing.loop_total_ms += elapsed_ms(start, commanded);
}
