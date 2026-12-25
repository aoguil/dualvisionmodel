#include "geometry.h"
#include "nir25_skull_template.h"

static const vec3 zero_vec = {0, 0, 0};

typedef struct skull_fit {
    vec3 axes[3];
    vec3 points[NIR25_SKULL_COUNT];
} skull_fit;

void nir25_fault(nir25_session_t *s, uint32_t reasons, uint32_t frame_id)
{
    if (s && s->cutoff)
        s->cutoff(true, reasons ? reasons : (uint32_t)NIR25_CUTOFF_INVALID_INPUT,
                  frame_id, s->user_ctx);
}

void nir25_init(nir25_session_t *s, nir25_cutoff_fn cutoff, void *user_ctx)
{
    memset(s, 0, sizeof(*s));
    memcpy(s->skull_template_mm, nir25_skull_template, sizeof(s->skull_template_mm));
    s->personal_template_loaded = false;
    s->cutoff = cutoff;
    s->user_ctx = user_ctx;
    nir25_fault(s, NIR25_CUTOFF_INVALID_CALIBRATION, 0);
}

bool nir25_session_set_template(nir25_session_t *s,
                                 const double points_mm[NIR25_SKULL_COUNT][3])
{
    if (!s || !points_mm)
        return false;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
        if (!finite_vec(vec(points_mm[i])))
            return false;

    /* The outer eye corners define a baseline. Require a second dimension
     * relative to the overall span so the fit can recover orientation. */
    vec3 origin = vec(points_mm[3]);
    vec3 baseline = sub(vec(points_mm[1]), origin);
    double eye_distance = length(baseline);
    if (!(eye_distance >= 50 && eye_distance <= 130))
        return false;
    vec3 eye_axis = mul(baseline, 1/eye_distance);
    double span = eye_distance, off_axis = 0;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        vec3 delta = sub(vec(points_mm[i]), origin);
        double distance = length(delta);
        if (!isfinite(distance))
            return false;
        span = fmax(span, distance);
        off_axis = fmax(off_axis, length(cross(eye_axis, delta)));
    }
    if (!(isfinite(off_axis) && off_axis > NIR25_GEOMETRY_EPS*span))
        return false;
    memmove(s->skull_template_mm, points_mm, sizeof(s->skull_template_mm));
    s->personal_template_loaded = true;
    return true;
}

void nir25_reset(nir25_session_t *s)
{
    s->have_timestamp = false;
    nir25_fault(s, NIR25_CUTOFF_INVALID_TIMESTAMP, 0);
}

bool nir25_configure(nir25_session_t *s, const nir25_calibration_t *c, bool beam_verified,
                     double max_epipolar_px, double min_ray_angle_deg)
{
    s->calibrated = nir25_calibration_validate(c) && isfinite(max_epipolar_px) &&
                    max_epipolar_px > 0 && min_ray_angle_deg > 0 && min_ray_angle_deg < 90;
    s->beam_verified = s->calibrated && beam_verified;
    s->have_timestamp = false;
    nir25_fault(s, NIR25_CUTOFF_INVALID_CALIBRATION, 0);
    if (s->calibrated) {
        s->calibration = *c;
        double scale = 0;
        for (unsigned i = 0; i < 9; ++i)
            scale = fmax(scale, fabs(c->F[i]));
        for (unsigned i = 0; i < 9; ++i)
            s->calibration.F[i] /= scale;
        s->max_epipolar_px = max_epipolar_px;
        s->min_ray_sine = sin(min_ray_angle_deg * (NIR25_PI/180));
    }
    return s->calibrated && s->beam_verified;
}

static bool time_valid(const nir25_session_t *s, const nir25_frame_input_t *in,
                       const uint64_t times[3], double *age)
{
    const nir25_gate_input_t *g = &in->gate;
    for (unsigned i = 0; i < 3; ++i)
        if (times[i] > NIR25_MAX_TIMESTAMP_US ||
            (s->have_timestamp && times[i] <= s->times[i]))
            return false;
    if ((s->have_timestamp && in->frame_id <= s->frame_id) ||
        !g->max_frame_age_us || g->max_frame_age_us > NIR25_MAX_TIMESTAMP_US ||
        g->max_pair_skew_us > NIR25_MAX_TIMESTAMP_US)
        return false;
    uint64_t old = times[0] < times[1] ? times[0] : times[1];
    uint64_t newer = times[0] > times[1] ? times[0] : times[1];
    if (newer > times[2] || newer - old > g->max_pair_skew_us ||
        times[2] - old > g->max_frame_age_us)
        return false;
    *age = (double)(times[2] - old)*1e-6;
    return true;
}

static uint32_t check_views(const nir25_frame_input_t *in)
{
    const nir25_view_observation_t *views[] = {&in->cam0, &in->cam1};
    uint32_t reasons = 0;
    for (unsigned j = 0; j < 2; ++j) {
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
            const nir25_observation_2d_t *o = &views[j]->points[i];
            if (!isfinite(o->u_px) || !isfinite(o->v_px) ||
                !isfinite(o->confidence) || !isfinite(o->glare_weight))
                reasons |= NIR25_CUTOFF_NONFINITE_INPUT;
            if ((isfinite(o->confidence) && (o->confidence < 0 || o->confidence > 1)) ||
                (isfinite(o->glare_weight) && (o->glare_weight < 0 || o->glare_weight > 1)))
                reasons |= NIR25_CUTOFF_INVALID_INPUT;
        }
    }
    return reasons;
}

static uint32_t check_gate(const nir25_gate_input_t *g, vec3 *actual, bool *direction_valid)
{
    const double scalars[] = {g->min_confidence, g->spot_reff_mm, g->head_speed_mm_s,
                              g->post_eval_delay_s, g->eyelid_clearance_mm};
    uint32_t reasons = 0;
    for (unsigned i = 0; i < 5; ++i)
        if (!isfinite(scalars[i]))
            reasons |= NIR25_CUTOFF_NONFINITE_INPUT;
    vec3 direction = vec(g->beam_direction_cam0);
    bool direction_finite = finite_vec(direction);
    if (!finite_vec(vec(g->beam_origin_cam0_mm)) || !direction_finite)
        reasons |= NIR25_CUTOFF_NONFINITE_INPUT;
    *direction_valid = direction_finite && fabs(length(direction) - 1) <= NIR25_GEOMETRY_EPS &&
                       unit(direction, 0, actual);
    if ((isfinite(scalars[0]) && (scalars[0] <= 0 || scalars[0] > 1)) ||
        (isfinite(scalars[1]) && scalars[1] <= 0) ||
        (isfinite(scalars[2]) && scalars[2] < 0) ||
        (isfinite(scalars[3]) && scalars[3] <= 0) ||
        (isfinite(scalars[4]) && scalars[4] <= 0) ||
        (direction_finite && !*direction_valid))
        reasons |= NIR25_CUTOFF_INVALID_INPUT;
    return reasons;
}

static vec3 col(double m[4][4], unsigned i)
{
    const vec3 v = {m[0][i], m[1][i], m[2][i]};
    return v;
}

static vec3 rotate(const vec3 axes[3], vec3 p)
{
    return add(add(mul(axes[0], p.x), mul(axes[1], p.y)), mul(axes[2], p.z));
}

static bool fit_skull(const nir25_session_t *session, const nir25_frame_result_t *r,
                      skull_fit *fit)
{
    vec3 mean_s = zero_vec, mean_p = zero_vec;
    const double inv_count = 1.0/r->safety.skull_common_count;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (r->points[i].source == NIR25_SOURCE_TRIANGULATED) {
            mean_s = add(mean_s, mul(vec(session->skull_template_mm[i]), inv_count));
            mean_p = add(mean_p, mul(vec(r->points[i].xyz_cam0_mm), inv_count));
        }
    }

    double variance = 0, cov[4][4];
    memset(cov, 0, sizeof(cov));
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (r->points[i].source != NIR25_SOURCE_TRIANGULATED)
            continue;
        vec3 s = sub(vec(session->skull_template_mm[i]), mean_s);
        vec3 p = mul(sub(vec(r->points[i].xyz_cam0_mm), mean_p), inv_count);
        const double a[] = {s.x, s.y, s.z}, b[] = {p.x, p.y, p.z};
        variance += dot(s, s)*inv_count;
        for (unsigned row = 0; row < 3; ++row)
            for (unsigned j = 0; j < 3; ++j)
                cov[row][j] += b[row]*a[j];
    }

    double magnitude = 0;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j) {
            if (!isfinite(cov[i][j]))
                return false;
            magnitude = fmax(magnitude, fabs(cov[i][j]));
        }
    if (!(magnitude > 0 && variance > 0))
        return false;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            cov[i][j] /= magnitude;

    double v[4][4], sigma[4];
    if (!nir25_jacobi(cov, v, 3, sigma))
        return false;
    unsigned order[] = {0, 1, 2};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = i + 1; j < 3; ++j)
            if (sigma[order[j]] > sigma[order[i]]) {
                unsigned temp = order[i];
                order[i] = order[j];
                order[j] = temp;
            }
    unsigned a = order[0], b = order[1], c = order[2];
    if (!(sigma[a] > 0 && sigma[b] > NIR25_GEOMETRY_EPS*sigma[a]))
        return false;

    /* Complete both bases with a cross product. This applies Umeyama's
     * determinant correction and also handles a rank-two covariance. */
    vec3 u0 = mul(col(cov, a), 1/sigma[a]), u1 = mul(col(cov, b), 1/sigma[b]);
    vec3 u2 = cross(u0, u1), v2 = cross(col(v, a), col(v, b));
    double signed_sigma = dot(u2, col(cov, c)) * dot(v2, col(v, c));
    double scale = ((sigma[a] + sigma[b] + signed_sigma)/variance)*magnitude;
    if (!(isfinite(scale) && scale > 0))
        return false;

    double last[3];
    save_vec(last, v2);
    for (unsigned j = 0; j < 3; ++j)
        fit->axes[j] = add(add(mul(u0, v[j][a]), mul(u1, v[j][b])), mul(u2, last[j]));
    vec3 translation = sub(mean_p, mul(rotate(fit->axes, mean_s), scale));
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        fit->points[i] = add(translation, mul(rotate(fit->axes, vec(session->skull_template_mm[i])), scale));
        if (!finite_vec(fit->points[i]))
            return false;
    }
    return true;
}

static bool skull_rmse(const nir25_calibration_t *c, const nir25_frame_input_t *in,
                       const nir25_frame_result_t *r, const skull_fit *fit, double *rmse)
{
    double sum = 0;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (r->points[i].source != NIR25_SOURCE_TRIANGULATED)
            continue;
        for (unsigned j = 0; j < 2; ++j) {
            const nir25_view_observation_t *view = j ? &in->cam1 : &in->cam0;
            double uv[2];
            if (!nir25_project(c, j, fit->points[i], uv))
                return false;
            double du = uv[0] - view->points[i].u_px, dv = uv[1] - view->points[i].v_px;
            sum += du*du + dv*dv;
        }
    }
    double value = sqrt(sum/(2*r->safety.skull_common_count));
    if (!isfinite(value))
        return false;
    *rmse = value;
    return true;
}

typedef struct metric_pose {
    vec3 axes[3];
    vec3 center;
} metric_pose;

typedef struct metric_problem {
    vec3 centered[NIR25_SKULL_COUNT];
    unsigned observed[NIR25_SKULL_COUNT];
    unsigned count;
    double radius;
} metric_problem;

typedef struct normal_equations {
    double h[6][6]; /* Lower triangle of J^T J. */
    double g[6];
} normal_equations;

/* The mouth corner/lip/chin landmarks (P9-P12) articulate independently of
 * the rigid skull; down-weight them so expression cannot tilt the metric fit
 * while they still contribute when the upper face is poorly observed. */
#define METRIC_ARTICULATED_WEIGHT 0.25
/* Huber knee for the 2D reprojection residual, in pixels. Inside the knee the
 * objective is the exact quadratic L2 cost (scaled by 0.5); beyond it the
 * linear tail keeps expressions and outliers from dominating the pose. */
#define METRIC_HUBER_DELTA_PX 4.0

static double metric_anatomical_weight(unsigned i)
{
    return (i >= 9 && i <= 12) ? METRIC_ARTICULATED_WEIGHT : 1.0;
}

/* Huber IRLS cost and normal equations for the rigid metric pose. The
 * quadratic branch is exactly 0.5*w_anat*r^2, so with every residual inside
 * the knee the objective is a static weighted L2 problem and the
 * Gauss-Newton step is the exact weighted-L2 step (plain unweighted L2 when
 * the anatomical weights are uniform). */
static bool metric_sse(const nir25_calibration_t *c, const nir25_frame_input_t *in,
                       const metric_problem *problem, const metric_pose *pose,
                       double *sse, normal_equations *eq)
{
    const nir25_view_observation_t *views[] = {&in->cam0, &in->cam1};
    double sum = 0;
    for (unsigned k = 0; k < problem->count; ++k) {
        unsigned i = problem->observed[k];
        vec3 v = rotate(pose->axes, problem->centered[i]);
        vec3 point = add(pose->center, v);
        const double w_anat = metric_anatomical_weight(i);
        for (unsigned cam = 0; cam < 2; ++cam) {
            double uv[2], jac[2][3];
            if (!(eq ? nir25_project_jac(c, cam, point, uv, jac)
                     : nir25_project(c, cam, point, uv)))
                return false;
            double du = uv[0] - views[cam]->points[i].u_px;
            double dv = uv[1] - views[cam]->points[i].v_px;
            double r = hypot(du, dv);
            double w = w_anat;
            if (r > METRIC_HUBER_DELTA_PX) {
                sum += w_anat*METRIC_HUBER_DELTA_PX*(r - 0.5*METRIC_HUBER_DELTA_PX);
                w *= METRIC_HUBER_DELTA_PX/r;
            } else {
                sum += 0.5*w_anat*r*r;
            }
            if (!eq)
                continue;
            const double residual[] = {du, dv};
            for (unsigned row = 0; row < 2; ++row) {
                vec3 grad = vec(jac[row]);
                double j[6];
                save_vec(j, cross(v, grad));
                save_vec(j + 3, mul(grad, problem->radius));
                for (unsigned a = 0; a < 6; ++a) {
                    eq->g[a] += w*j[a]*residual[row];
                    for (unsigned b = 0; b <= a; ++b)
                        eq->h[a][b] += w*j[a]*j[b];
                }
            }
        }
    }
    *sse = sum;
    return isfinite(sum);
}

/* Huber objective of an arbitrary set of skull points, using the same
 * anatomical weights and knee as metric_sse(). refine_metric_skull() uses it
 * to compare the refined pose against the legacy similarity pose it would
 * replace, so acceptance is decided on the objective actually optimized. */
static bool metric_huber_cost(const nir25_calibration_t *c, const nir25_frame_input_t *in,
                              const nir25_frame_result_t *r, const vec3 *points,
                              double *cost)
{
    const nir25_view_observation_t *views[] = {&in->cam0, &in->cam1};
    double sum = 0;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (r->points[i].source != NIR25_SOURCE_TRIANGULATED)
            continue;
        const double w_anat = metric_anatomical_weight(i);
        for (unsigned cam = 0; cam < 2; ++cam) {
            double uv[2];
            if (!nir25_project(c, cam, points[i], uv))
                return false;
            double du = uv[0] - views[cam]->points[i].u_px;
            double dv = uv[1] - views[cam]->points[i].v_px;
            double resid = hypot(du, dv);
            sum += (resid > METRIC_HUBER_DELTA_PX)
                 ? w_anat*METRIC_HUBER_DELTA_PX*(resid - 0.5*METRIC_HUBER_DELTA_PX)
                 : 0.5*w_anat*resid*resid;
        }
    }
    if (!isfinite(sum))
        return false;
    *cost = sum;
    return true;
}

static bool equilibrate(normal_equations *eq, double diag[6], double *max_gradient)
{
    *max_gradient = 0;
    for (unsigned i = 0; i < 6; ++i) {
        diag[i] = sqrt(eq->h[i][i]);
        if (!isfinite(diag[i]) || diag[i] <= 1e-12)
            return false;
    }
    for (unsigned i = 0; i < 6; ++i) {
        eq->g[i] /= diag[i];
        if (!isfinite(eq->g[i]))
            return false;
        *max_gradient = fmax(*max_gradient, fabs(eq->g[i]));
        for (unsigned j = 0; j <= i; ++j)
            eq->h[i][j] = eq->h[i][j]/diag[i]/diag[j];
    }
    return true;
}

static bool metric_step(const normal_equations *eq, const double diag[6],
                        double lambda, double delta[6])
{
    double lower[6][6], y[6];
    for (unsigned i = 0; i < 6; ++i) {
        for (unsigned j = 0; j <= i; ++j) {
            double value = eq->h[i][j];
            for (unsigned k = 0; k < j; ++k)
                value -= lower[i][k]*lower[j][k];
            if (i == j) {
                value += lambda;
                if (!isfinite(value) || value <= 0)
                    return false;
                lower[i][j] = sqrt(value);
            } else {
                lower[i][j] = value/lower[j][j];
            }
        }
        double rhs = -eq->g[i];
        for (unsigned j = 0; j < i; ++j)
            rhs -= lower[i][j]*y[j];
        y[i] = rhs/lower[i][i];
    }
    for (int i = 5; i >= 0; --i) {
        for (unsigned j = (unsigned)i + 1; j < 6; ++j)
            y[i] -= lower[j][i]*y[j];
        y[i] /= lower[i][i];
        delta[i] = y[i]/diag[i];
        if (!isfinite(delta[i]))
            return false;
    }
    return true;
}

static metric_pose update_pose(const metric_pose *pose, double radius, const double delta[6])
{
    vec3 w = vec(delta);
    double theta = length(w), theta2 = theta*theta;
    double a = 1 - theta2/6, b = 0.5 - theta2/24;
    if (theta >= 1e-6) {
        a = sin(theta)/theta;
        double half_sinc = sin(0.5*theta)/(0.5*theta);
        b = 0.5*half_sinc*half_sinc;
    }
    metric_pose trial;
    for (unsigned i = 0; i < 3; ++i) {
        vec3 tangent = cross(w, pose->axes[i]);
        trial.axes[i] = add(pose->axes[i], add(mul(tangent, a), mul(cross(w, tangent), b)));
    }
    trial.center = add(pose->center, mul(vec(delta + 3), radius));
    return trial;
}

static void refine_metric_skull(const nir25_session_t *s, const nir25_frame_input_t *in,
                                const nir25_frame_result_t *r, skull_fit *fit, double *rmse)
{
    if (*rmse <= 1e-6)
        return;
    metric_pose pose = {{fit->axes[0], fit->axes[1], fit->axes[2]}, zero_vec};
    metric_problem problem;
    problem.count = 0;
    vec3 mean_s = zero_vec;
    double inv_count = 1.0/r->safety.skull_common_count;
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        if (r->points[i].source == NIR25_SOURCE_TRIANGULATED) {
            problem.observed[problem.count++] = i;
            mean_s = add(mean_s, mul(vec(s->skull_template_mm[i]), inv_count));
            pose.center = add(pose.center, mul(vec(r->points[i].xyz_cam0_mm), inv_count));
        }
    }
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
        problem.centered[i] = sub(vec(s->skull_template_mm[i]), mean_s);
    double variance = 0;
    for (unsigned k = 0; k < problem.count; ++k) {
        vec3 point = problem.centered[problem.observed[k]];
        variance += dot(point, point)*inv_count;
    }
    problem.radius = sqrt(variance);
    if (!isfinite(problem.radius) || problem.radius <= 1e-3)
        return;

    const nir25_calibration_t *c = &s->calibration;
    double legacy_cost;
    if (!metric_huber_cost(c, in, r, fit->points, &legacy_cost))
        return;
    double cur_sse, lambda = 1e-3;
    unsigned trials = 0;
    if (!metric_sse(c, in, &problem, &pose, &cur_sse, NULL))
        return;
    const double base_cost = cur_sse;
    for (unsigned iter = 0; iter < 10 && trials < 20; ++iter) {
        normal_equations eq = {{{0}}, {0}};
        double diag[6], max_gradient;
        /* Inside the Huber knee the objective is half the raw SSE, so this
         * is the same RMS convergence threshold as the legacy L2 loop. */
        if (sqrt(cur_sse/problem.count) <= 1e-6)
            break;
        if (!metric_sse(c, in, &problem, &pose, &cur_sse, &eq) ||
            !equilibrate(&eq, diag, &max_gradient))
            return;
        if (max_gradient <= 1e-6)
            break;

        while (trials < 20) {
            ++trials;
            double delta[6];
            if (metric_step(&eq, diag, lambda, delta)) {
                metric_pose trial = update_pose(&pose, problem.radius, delta);
                double trial_sse;
                if (metric_sse(c, in, &problem, &trial, &trial_sse, NULL) && trial_sse < cur_sse) {
                    pose = trial;
                    cur_sse = trial_sse;
                    lambda = fmax(lambda/3, 1e-12);
                    break;
                }
            }
            if (lambda >= 1e12)
                break;
            lambda = fmin(10*lambda, 1e12);
        }
        if (lambda >= 1e12)
            break;
    }

    /* Keep the complete legacy result until the metric pose passes all gates. */
    skull_fit candidate;
    if (!unit(pose.axes[0], NIR25_GEOMETRY_EPS, &candidate.axes[0]) ||
        !unit(cross(candidate.axes[0], pose.axes[1]), NIR25_GEOMETRY_EPS, &candidate.axes[2]))
        return;
    candidate.axes[1] = cross(candidate.axes[2], candidate.axes[0]);
    for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i) {
        candidate.points[i] = add(pose.center, rotate(candidate.axes, problem.centered[i]));
        if (!finite_vec(candidate.points[i]))
            return;
    }
    /* Accept the refined pose only when the IRLS improved its own objective
     * and the candidate beats the legacy similarity pose on that same robust
     * objective (Huber + anatomical weights) -- never on raw L2 SSE, which
     * the weighted fit does not minimize. Otherwise the legacy fit and its
     * error are preserved untouched. The reported error is always the strict
     * unweighted skull_rmse() over every triangulated point: articulated
     * outliers still raise it and trip NIR25_CUTOFF_REPROJ_RMSE_TOO_HIGH,
     * keeping the laser gate fail-closed. */
    double candidate_cost, candidate_rmse;
    if (cur_sse < base_cost &&
        metric_huber_cost(c, in, r, candidate.points, &candidate_cost) &&
        candidate_cost < legacy_cost &&
        skull_rmse(c, in, r, &candidate, &candidate_rmse)) {
        *fit = candidate;
        *rmse = candidate_rmse;
    }
}

static bool orient_normal(vec3 a, vec3 b, vec3 reference, vec3 *normal)
{
    if (!unit(a, 0, &a) || !unit(b, 0, &b) ||
        !unit(cross(a, b), NIR25_GEOMETRY_EPS, normal))
        return false;
    double sign = dot(*normal, reference);
    if (!(fabs(sign) > NIR25_GEOMETRY_EPS))
        return false;
    if (sign < 0)
        *normal = mul(*normal, -1);
    return true;
}

static bool have(const nir25_frame_result_t *r, unsigned i)
{
    return r->points[i].source != NIR25_SOURCE_MISSING;
}

static vec3 point_at(const nir25_frame_result_t *r, unsigned i)
{
    return vec(r->points[i].xyz_cam0_mm);
}

static bool neck_axes(const nir25_frame_result_t *r, vec3 *x, vec3 *z)
{
    if (!have(r, 21) || !have(r, 22) || !have(r, 23) || !have(r, 24))
        return false;
    vec3 upper = mid(point_at(r, 21), point_at(r, 22));
    vec3 lower = mid(point_at(r, 23), point_at(r, 24));
    vec3 y;
    if (!unit(sub(point_at(r, 23), point_at(r, 24)), 0, x) ||
        !unit(sub(upper, lower), 0, &y) ||
        !unit(sub(y, mul(*x, dot(y, *x))), NIR25_GEOMETRY_EPS, &y))
        return false;
    *z = cross(*x, y);
    return true;
}

static bool target_geometry(nir25_frame_result_t *r, bool fitted, const skull_fit *fit,
                            bool eye_centers, const vec3 eyes[2], const nir25_gate_input_t *g,
                            bool motion_valid, double movement, double radius,
                            const double eye_radius[2])
{
    const unsigned id = r->target_id;
    /* Ordered triangle anchors from the v1 target table. */
    static const unsigned anchors[10][3] = {
        {0, 0, 0}, {7, 9, 13}, {8, 10, 14}, {9, 11, 13}, {10, 11, 14},
        {15, 16, 13}, {17, 18, 14}, {19, 20, 19}, {21, 23, 20}, {22, 24, 20}
    };
    if (!id || (id < NIR25_TARGET_NECK_FRONT && !fitted))
        return false;
    const unsigned *idx = anchors[id];
    if (!have(r, idx[0]) || !have(r, idx[1]) || !have(r, idx[2]))
        return false;
    vec3 a = point_at(r, idx[0]), b = point_at(r, idx[1]), c = point_at(r, idx[2]);
    vec3 first = sub(b, a), second = sub(c, a), center = mid(a, b);
    vec3 ref, normal;

    if (id >= NIR25_TARGET_NECK_FRONT) {
        vec3 x, z;
        if (!neck_axes(r, &x, &z))
            return false;
        if (id == NIR25_TARGET_NECK_FRONT) {
            first = sub(point_at(r, 23), point_at(r, 24));
            second = sub(b, a);
            ref = z;
        } else {
            ref = mul(x, id == NIR25_TARGET_NECK_LEFT ? 1 : -1);
        }
    } else if (id >= NIR25_TARGET_EAR_LEFT) {
        ref = mul(fit->axes[0], id == NIR25_TARGET_EAR_LEFT ? 1 : -1);
    } else {
        ref = fit->axes[2];
        if (id >= NIR25_TARGET_MOUTH_CORNER_LEFT) {
            center = a;
        } else {
            if (!eye_centers || !motion_valid ||
                !(isfinite(g->eyelid_clearance_mm) && g->eyelid_clearance_mm > 0))
                return false;
            vec3 up = fit->axes[1], reverse = sub(a, b), toward_nose;
            if (!unit(reverse, 0, &toward_nose) ||
                !(dot(up, toward_nose) > NIR25_GEOMETRY_EPS))
                return false;
            /* The legacy clearance already accounts for the base radius,
             * movement and the oblique spot footprint. Apply the margin per eye. */
            double y_max = fmin(dot(up, eyes[0]) - (eye_radius[0] - radius),
                                dot(up, eyes[1]) - (eye_radius[1] - radius)) -
                           NIR25_EYE_BASE_RADIUS_MM - movement -
                           g->spot_reff_mm/NIR25_COS_LIMIT - g->eyelid_clearance_mm;
            double offset = (dot(up, a) - y_max)/dot(up, reverse);
            if (!isfinite(offset) || offset > 1)
                return false;
            center = add(a, mul(first, fmax(0.5, offset)));
        }
    }

    if (!finite_vec(center) || !orient_normal(first, second, ref, &normal))
        return false;
    save_vec(r->target.center_cam0_mm, center);
    save_vec(r->target.normal_cam0, normal);
    r->target.valid = true;
    return true;
}

static bool ray_intrudes(vec3 origin, vec3 direction, vec3 eye, double radius)
{
    vec3 delta = sub(eye, origin);
    double k = dot(delta, direction);
    if (!isfinite(k))
        return true;
    double distance = length(sub(delta, mul(direction, fmax(0, k))));
    return !isfinite(distance) || distance <= radius;
}

static bool calibration_matches(const nir25_session_t *s, const nir25_frame_input_t *in)
{
    const nir25_calibration_t *c = &s->calibration;
    return s->calibrated && c->crc32 == in->calibration_crc32 &&
           c->w0 == in->cam0.width_px && c->h0 == in->cam0.height_px &&
           c->w1 == in->cam1.width_px && c->h1 == in->cam1.height_px;
}

void nir25_evaluate(nir25_session_t *s, const nir25_frame_input_t *in, nir25_frame_result_t *r)
{
    if (!r) {
        nir25_fault(s, NIR25_CUTOFF_INVALID_INPUT, 0);
        return;
    }
    memset(r, 0, sizeof(*r));
    nir25_safety_result_t *safe = &r->safety;
    safe->cutoff_laser = true;
    if (!s || !in) {
        safe->cutoff_reasons = NIR25_CUTOFF_INVALID_INPUT;
        nir25_fault(s, safe->cutoff_reasons, 0);
        return;
    }

    r->frame_id = in->frame_id;
    const nir25_gate_input_t *g = &in->gate;
    vec3 actual = zero_vec;
    bool direction_valid;
    uint32_t views_error = check_views(in);
    uint32_t gate_error = check_gate(g, &actual, &direction_valid);
    uint32_t reasons = views_error | gate_error;
    if (in->target_id <= NIR25_TARGET_NECK_RIGHT)
        r->target_id = in->target_id;
    else
        reasons |= NIR25_CUTOFF_INVALID_INPUT;
    bool stereo_valid = calibration_matches(s, in);
    if (!stereo_valid || !s->beam_verified)
        reasons |= NIR25_CUTOFF_INVALID_CALIBRATION;

    const uint64_t times[] = {in->cam0.timestamp_us, in->cam1.timestamp_us, g->eval_timestamp_us};
    double age = 0;
    bool timestamp_valid = time_valid(s, in, times, &age);
    if (!timestamp_valid)
        reasons |= NIR25_CUTOFF_INVALID_TIMESTAMP;
    if (!reasons) {
        s->have_timestamp = true;
        s->frame_id = in->frame_id;
        memcpy(s->times, times, sizeof(times));
    }
    bool motion_valid = timestamp_valid &&
                        isfinite(g->head_speed_mm_s) && g->head_speed_mm_s >= 0 &&
                        isfinite(g->post_eval_delay_s) && g->post_eval_delay_s > 0 &&
                        isfinite(g->spot_reff_mm) && g->spot_reff_mm > 0;
    double movement = 0, radius = 0;
    if (motion_valid) {
        movement = g->head_speed_mm_s * (age + g->post_eval_delay_s);
        radius = NIR25_EYE_BASE_RADIUS_MM + g->spot_reff_mm + movement;
        if (!isfinite(radius)) {
            reasons |= NIR25_CUTOFF_INVALID_INPUT;
            motion_valid = false;
        }
    }

    skull_fit fit;
    bool fitted = false;
    if (stereo_valid && !views_error && isfinite(g->min_confidence) &&
        g->min_confidence > 0 && g->min_confidence <= 1) {
        for (unsigned i = 0; i < NIR25_POINT_COUNT; ++i) {
            vec3 p;
            if (nir25_triangulate(s, in, i, &p)) {
                save_vec(r->points[i].xyz_cam0_mm, p);
                r->points[i].source = NIR25_SOURCE_TRIANGULATED;
                if (i < NIR25_SKULL_COUNT)
                    ++safe->skull_common_count;
            }
        }

        if (safe->skull_common_count < NIR25_MIN_SKULL_COMMON_POINTS)
            reasons |= NIR25_CUTOFF_TOO_FEW_SKULL_POINTS;
        else if (!fit_skull(s, r, &fit) ||
                 !skull_rmse(&s->calibration, in, r, &fit, &safe->reproj_rmse_px))
            reasons |= NIR25_CUTOFF_INVALID_SKULL_FIT;
        else {
            if (s->personal_template_loaded)
                refine_metric_skull(s, in, r, &fit, &safe->reproj_rmse_px);
            fitted = true;
            safe->reproj_valid = true;
            if (safe->reproj_rmse_px > NIR25_MAX_REPROJ_RMSE_PX)
                reasons |= NIR25_CUTOFF_REPROJ_RMSE_TOO_HIGH;
            else
                for (unsigned i = 0; i < NIR25_SKULL_COUNT; ++i)
                    if (!have(r, i)) {
                        save_vec(r->points[i].xyz_cam0_mm, fit.points[i]);
                        r->points[i].source = NIR25_SOURCE_TEMPLATE_FILLED;
                    }
        }
    }

    vec3 eyes[2] = {zero_vec, zero_vec};
    bool eye_valid[2] = {false, false};
    bool eye_triangulated[2] = {false, false};
    bool eye_model_filled[2] = {false, false};
    double eye_radius[2] = {radius, radius};
    if (fitted) {
        vec3 recess = mul(fit.axes[2], NIR25_EYE_RECESS_DEPTH_MM);
        for (unsigned i = 0; i < 2; ++i) {
            unsigned j = 2*i;
            eye_triangulated[i] = r->points[j].source == NIR25_SOURCE_TRIANGULATED &&
                                  r->points[j + 1].source == NIR25_SOURCE_TRIANGULATED;
            if (have(r, j) && have(r, j + 1)) {
                eyes[i] = sub(mid(point_at(r, j), point_at(r, j + 1)), recess);
                eye_valid[i] = finite_vec(eyes[i]);
                if (!eye_valid[i])
                    reasons |= NIR25_CUTOFF_INVALID_SKULL_FIT;
            }
            eye_model_filled[i] = eye_valid[i] && !eye_triangulated[i];
            if (s->personal_template_loaded && eye_model_filled[i]) {
                eye_radius[i] = radius + fmax(8.0, 2.5 * safe->reproj_rmse_px);
                safe->guidance_flags |= NIR25_GUIDANCE_PROFILE_MODEL_EYE;
            }
        }
    }
    bool eye_centers = eye_valid[0] && eye_valid[1];
    if (eye_centers && motion_valid) {
        safe->eye_spheres_valid = true;
        save_vec(safe->left_eye_center_cam0_mm, eyes[0]);
        save_vec(safe->right_eye_center_cam0_mm, eyes[1]);
        safe->eye_safe_radius_mm = fmax(eye_radius[0], eye_radius[1]);
    }

    bool target_valid = target_geometry(r, fitted, &fit, eye_centers, eyes, g,
                                        motion_valid, movement, radius, eye_radius);
    vec3 origin = vec(g->beam_origin_cam0_mm), planned = zero_vec;
    bool origin_valid = s->beam_verified && timestamp_valid && finite_vec(origin);
    bool actual_valid = origin_valid && direction_valid;
    bool planned_valid = origin_valid && target_valid &&
                         unit(sub(vec(r->target.center_cam0_mm), origin), 0, &planned);
    if (!target_valid || (origin_valid && !planned_valid))
        reasons |= NIR25_CUTOFF_TARGET_UNAVAILABLE;

    if (motion_valid && origin_valid)
        for (unsigned i = 0; i < 2; ++i)
            if (eye_valid[i] && ((actual_valid && ray_intrudes(origin, actual, eyes[i], eye_radius[i])) ||
                (planned_valid && ray_intrudes(origin, planned, eyes[i], eye_radius[i]))))
                reasons |= NIR25_CUTOFF_EYE_SPHERE_INTRUSION;

    if (planned_valid && actual_valid) {
        vec3 n = vec(r->target.normal_cam0);
        double cosine = fmin(-dot(n, actual), -dot(n, planned));
        cosine = fmax(-1, fmin(1, cosine));
        safe->incidence_valid = true;
        safe->incidence_deg = acos(cosine)*(180/NIR25_PI);
        if (cosine < NIR25_COS_LIMIT) {
            reasons |= NIR25_CUTOFF_INCIDENCE_TOO_LARGE;
            safe->guidance_flags |= NIR25_GUIDANCE_TURN_HEAD;
        }
    }

    safe->cutoff_reasons = reasons;
    safe->cutoff_laser = reasons != 0;
    if (s->cutoff)
        s->cutoff(safe->cutoff_laser, reasons, r->frame_id, s->user_ctx);
}
