#ifndef NIR25_GEOMETRY_H
#define NIR25_GEOMETRY_H

#include "nir25.h"
#include <math.h>
#include <string.h>

#define NIR25_PI 3.14159265358979323846
#define NIR25_COS_LIMIT 0.81915204428899178968

typedef struct vec3 { double x, y, z; } vec3;

static inline vec3 vec(const double p[3])
{
    const vec3 v = {p[0], p[1], p[2]};
    return v;
}

static inline void save_vec(double p[3], vec3 v)
{
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
}

static inline vec3 add(vec3 a, vec3 b)
{
    const vec3 v = {a.x + b.x, a.y + b.y, a.z + b.z};
    return v;
}

static inline vec3 sub(vec3 a, vec3 b)
{
    const vec3 v = {a.x - b.x, a.y - b.y, a.z - b.z};
    return v;
}

static inline vec3 mul(vec3 a, double s)
{
    const vec3 v = {a.x * s, a.y * s, a.z * s};
    return v;
}

static inline vec3 mid(vec3 a, vec3 b)
{
    return add(mul(a, 0.5), mul(b, 0.5));
}

static inline double dot(vec3 a, vec3 b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

static inline vec3 cross(vec3 a, vec3 b)
{
    const vec3 v = {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
    return v;
}

static inline bool finite_vec(vec3 v)
{
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
}

static inline double length(vec3 v)
{
    return hypot(hypot(v.x, v.y), v.z);
}

static inline bool unit(vec3 a, double min_length, vec3 *out)
{
    double n = length(a);
    if (!isfinite(n) || n <= min_length)
        return false;
    const vec3 v = {a.x/n, a.y/n, a.z/n};
    *out = v;
    return true;
}

static inline vec3 transform(const double r[9], vec3 p)
{
    const vec3 v = {dot(vec(r), p), dot(vec(r + 3), p), dot(vec(r + 6), p)};
    return v;
}

static inline vec3 transform_transpose(const double r[9], vec3 p)
{
    return add(add(mul(vec(r), p.x), mul(vec(r + 3), p.y)), mul(vec(r + 6), p.z));
}

/* Undistorted optical ray, normalized to z = 1. */
bool nir25_undistort(const double k[9], const double d[5],
                     const nir25_observation_2d_t *o, vec3 *ray);
bool nir25_project(const nir25_calibration_t *c, unsigned cam, vec3 p, double uv[2]);
bool nir25_triangulate(const nir25_session_t *s, const nir25_frame_input_t *in,
                       unsigned i, vec3 *out);
/* One-sided Jacobi SVD. Replaces A with A V. Columns remain unsorted. */
bool nir25_jacobi(double a[4][4], double v[4][4], unsigned n, double sigma[4]);

#endif
