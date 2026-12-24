#include "geometry.h"

#include <float.h>

static bool finite_array(const double *values, unsigned n)
{
    for (unsigned i = 0; i < n; ++i)
        if (!isfinite(values[i]))
            return false;
    return true;
}

static bool valid_k(const double k[9])
{
    return finite_array(k, 9) && k[0] > 0 && k[4] > 0 &&
           k[3] == 0 && k[6] == 0 && k[7] == 0 && k[8] == 1;
}

static void inverse_k(const double k[9], double inv[9])
{
    inv[0] = 1.0/k[0];
    inv[3] = inv[6] = inv[7] = 0;
    inv[4] = 1.0/k[4];
    inv[8] = 1;
    inv[1] = -k[1]*inv[0]*inv[4];
    inv[2] = -k[2]*inv[0] - k[5]*inv[1];
    inv[5] = -k[5]*inv[4];
}

static double max_abs(const double *values, unsigned n)
{
    double scale = 0;
    for (unsigned i = 0; i < n; ++i)
        scale = fmax(scale, fabs(values[i]));
    return scale;
}

bool nir25_calibration_validate(const nir25_calibration_t *c)
{
    if (!c || !c->w0 || !c->h0 || !c->w1 || !c->h1 ||
        !valid_k(c->K0) || !valid_k(c->K1) ||
        !finite_array(c->dist0, 5) || !finite_array(c->dist1, 5) ||
        !finite_array(c->R, 9) || !finite_array(c->T_mm, 3) || !finite_array(c->F, 9))
        return false;

    const double eps = NIR25_GEOMETRY_EPS;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j <= i; ++j)
            if (!(fabs(dot(vec(c->R + 3*i), vec(c->R + 3*j)) - (i == j)) <= eps))
                return false;
    if (fabs(dot(cross(vec(c->R), vec(c->R + 3)), vec(c->R + 6)) - 1) > eps)
        return false;

    vec3 t;
    if (!unit(vec(c->T_mm), eps, &t))
        return false;
    double inv0[9], inv1[9], expected[9];
    inverse_k(c->K0, inv0);
    inverse_k(c->K1, inv1);
    for (unsigned j = 0; j < 3; ++j) {
        const vec3 column = {inv0[j], inv0[3+j], inv0[6+j]};
        vec3 f = transform_transpose(inv1, cross(t, transform(c->R, column)));
        expected[j] = f.x;
        expected[3+j] = f.y;
        expected[6+j] = f.z;
    }
    if (!finite_array(expected, 9))
        return false;
    double sf = max_abs(c->F, 9), se = max_abs(expected, 9);
    if (sf == 0 || se == 0)
        return false;
    double same = 0, opposite = 0;
    for (unsigned i = 0; i < 9; ++i) {
        same = fmax(same, fabs(c->F[i]/sf - expected[i]/se));
        opposite = fmax(opposite, fabs(c->F[i]/sf + expected[i]/se));
    }
    return fmin(same, opposite) <= eps;
}

static void distortion(const double d[5], double x, double y, double *rad,
                       double *dx, double *dy)
{
    double r2 = x*x + y*y;
    *rad = 1 + ((d[4]*r2 + d[1])*r2 + d[0])*r2;
    *dx = 2*d[2]*x*y + d[3]*(r2 + 2*x*x);
    *dy = d[2]*(r2 + 2*y*y) + 2*d[3]*x*y;
}

bool nir25_undistort(const double k[9], const double d[5],
                      const nir25_observation_2d_t *o, vec3 *ray)
{
    double yd = (o->v_px - k[5])/k[4];
    double xd = (o->u_px - k[2] - k[1]*yd)/k[0];
    double x = xd, y = yd;
    for (unsigned i = 0; i < 20; ++i) {
        double rad, dx, dy;
        distortion(d, x, y, &rad, &dx, &dy);
        if (!isfinite(rad) || rad <= 0)
            return false;
        double nx = (xd - dx)/rad, ny = (yd - dy)/rad;
        double step = fmax(fabs(nx - x), fabs(ny - y));
        x = nx;
        y = ny;
        if (step < 1e-11)
            break;
    }
    double rad, dx, dy;
    distortion(d, x, y, &rad, &dx, &dy);
    double ex = x*rad + dx - xd, ey = y*rad + dy - yd;
    if (!(hypot(k[0]*ex + k[1]*ey, k[4]*ey) <= 1e-3))
        return false;
    const vec3 v = {x, y, 1};
    *ray = v;
    return true;
}

static bool project(const nir25_calibration_t *c, unsigned cam, vec3 p, double uv[2],
                    double jac[2][3])
{
    if (cam)
        p = add(transform(c->R, p), vec(c->T_mm));
    if (!finite_vec(p) || p.z <= NIR25_GEOMETRY_EPS)
        return false;
    const double *k = cam ? c->K1 : c->K0;
    const double *d = cam ? c->dist1 : c->dist0;
    double x = p.x/p.z, y = p.y/p.z, rad, dx, dy;
    distortion(d, x, y, &rad, &dx, &dy);
    double xd = x*rad + dx, yd = y*rad + dy;
    uv[0] = k[0]*xd + k[1]*yd + k[2];
    uv[1] = k[4]*yd + k[5];
    if (!isfinite(uv[0]) || !isfinite(uv[1]))
        return false;
    if (!jac)
        return true;

    double r2 = x*x + y*y;
    double b = d[0] + r2*(2*d[1] + 3*r2*d[4]);
    double xx = rad + 2*x*x*b + 2*d[2]*y + 6*d[3]*x;
    double xy = 2*x*y*b + 2*d[2]*x + 2*d[3]*y;
    double yy = rad + 2*y*y*b + 6*d[2]*y + 2*d[3]*x;
    const double du_dx[2] = {k[0]*xx + k[1]*xy, k[4]*xy};
    const double du_dy[2] = {k[0]*xy + k[1]*yy, k[4]*yy};
    for (unsigned row = 0; row < 2; ++row) {
        vec3 gradient = {du_dx[row]/p.z, du_dy[row]/p.z,
                         -(du_dx[row]*x + du_dy[row]*y)/p.z};
        if (cam)
            gradient = transform_transpose(c->R, gradient);
        if (!finite_vec(gradient))
            return false;
        save_vec(jac[row], gradient);
    }
    return true;
}

bool nir25_project(const nir25_calibration_t *c, unsigned cam, vec3 p, double uv[2])
{
    return project(c, cam, p, uv, NULL);
}

bool nir25_project_jac(const nir25_calibration_t *c, unsigned view, vec3 p,
                       double uv[2], double jac[2][3])
{
    return project(c, view, p, uv, jac);
}

bool nir25_jacobi(double a[4][4], double v[4][4], unsigned n, double sigma[4])
{
    memset(v, 0, 16*sizeof(double));
    for (unsigned i = 0; i < n; ++i)
        v[i][i] = 1;

    for (unsigned sweep = 0; sweep < 32; ++sweep) {
        bool changed = false;
        for (unsigned p = 0; p < n; ++p) {
            for (unsigned q = p + 1; q < n; ++q) {
                double pp = 0, qq = 0, pq = 0;
                for (unsigned k = 0; k < n; ++k) {
                    pp += a[k][p]*a[k][p];
                    qq += a[k][q]*a[k][q];
                    pq += a[k][p]*a[k][q];
                }
                if (fabs(pq) <= 8*DBL_EPSILON*sqrt(pp)*sqrt(qq))
                    continue;
                changed = true;
                double b = (qq - pp)*0.5;
                double t = pq/(b + copysign(hypot(b, pq), b));
                double c = 1/sqrt(1 + t*t), s = c*t;
                for (unsigned k = 0; k < n; ++k) {
                    double x = a[k][p], y = a[k][q];
                    a[k][p] = c*x - s*y;
                    a[k][q] = s*x + c*y;
                    x = v[k][p];
                    y = v[k][q];
                    v[k][p] = c*x - s*y;
                    v[k][q] = s*x + c*y;
                }
            }
        }
        if (!changed) {
            for (unsigned i = 0; i < n; ++i) {
                double sum = 0;
                for (unsigned j = 0; j < n; ++j)
                    sum += a[j][i]*a[j][i];
                sigma[i] = sqrt(sum);
            }
            return true;
        }
    }
    return false;
}

static vec3 ideal_pixel(const double k[9], vec3 ray)
{
    const vec3 p = {k[0]*ray.x + k[1]*ray.y + k[2], k[4]*ray.y + k[5], 1};
    return p;
}

bool nir25_triangulate(const nir25_session_t *s, const nir25_frame_input_t *in,
                       unsigned i, vec3 *out)
{
    const nir25_calibration_t *c = &s->calibration;
    const nir25_view_observation_t *views[] = {&in->cam0, &in->cam1};
    const double *k[] = {c->K0, c->K1}, *d[] = {c->dist0, c->dist1};
    double weights[2];
    vec3 rays[2];
    for (unsigned j = 0; j < 2; ++j) {
        const nir25_observation_2d_t *o = &views[j]->points[i];
        double w = o->confidence * o->glare_weight;
        if (w < in->gate.min_confidence ||
            o->u_px < 0 || o->u_px >= views[j]->width_px ||
            o->v_px < 0 || o->v_px >= views[j]->height_px ||
            !nir25_undistort(k[j], d[j], o, &rays[j]))
            return false;
        weights[j] = sqrt(w);
    }

    vec3 p0 = ideal_pixel(k[0], rays[0]), p1 = ideal_pixel(k[1], rays[1]);
    vec3 l1 = transform(c->F, p0), l0 = transform_transpose(c->F, p1);
    double den = hypot(hypot(l1.x, l1.y), hypot(l0.x, l0.y));
    if (!(den > 0 && fabs(dot(p1, l1))/den <= s->max_epipolar_px))
        return false;

    vec3 r0, r1;
    if (!unit(rays[0], 0, &r0) || !unit(transform_transpose(c->R, rays[1]), 0, &r1) ||
        !(length(cross(r0, r1)) >= s->min_ray_sine))
        return false;

    double x = rays[1].x, y = rays[1].y;
    const double *r = c->R, *t = c->T_mm;
    double a[4][4] = {
        {-1, 0, rays[0].x, 0}, {0, -1, rays[0].y, 0},
        {x*r[6]-r[0], x*r[7]-r[1], x*r[8]-r[2], x*t[2]-t[0]},
        {y*r[6]-r[3], y*r[7]-r[4], y*r[8]-r[5], y*t[2]-t[1]},
    };
    double scale = 0;
    for (unsigned row = 0; row < 4; ++row) {
        if (!finite_array(a[row], 4))
            return false;
        scale = fmax(scale, max_abs(a[row], 4));
    }
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned col = 0; col < 4; ++col)
            a[row][col] = a[row][col]/scale * weights[row/2];

    double v[4][4], sigma[4];
    if (!nir25_jacobi(a, v, 4, sigma))
        return false;
    unsigned j = 0;
    for (unsigned kcol = 1; kcol < 4; ++kcol)
        if (sigma[kcol] < sigma[j])
            j = kcol;
    double w = v[3][j];
    if (w == 0)
        return false;
    const vec3 point = {v[0][j]/w, v[1][j]/w, v[2][j]/w};
    vec3 point1 = add(transform(c->R, point), vec(c->T_mm));
    if (!finite_vec(point) || !finite_vec(point1) ||
        point.z <= NIR25_GEOMETRY_EPS || point1.z <= NIR25_GEOMETRY_EPS)
        return false;

    if (i >= NIR25_SKULL_COUNT) {
        for (unsigned cam = 0; cam < 2; ++cam) {
            double uv[2];
            const nir25_observation_2d_t *o = &views[cam]->points[i];
            if (!nir25_project(c, cam, point, uv) ||
                hypot(uv[0] - o->u_px, uv[1] - o->v_px) > NIR25_MAX_REPROJ_RMSE_PX)
                return false;
        }
    }
    *out = point;
    return true;
}
