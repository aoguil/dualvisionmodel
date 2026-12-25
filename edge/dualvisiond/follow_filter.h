#pragma once
#include "dv_types.h"
#include "../nir25/nir25.h"
#include <math.h>

/* Paired measurement denoising for camera follow only. Never fill missing
 * detections. Use the faster view's gain on both sides to avoid phase skew. */
typedef struct {
    dv_view_landmarks_t prev[2];
} follow_filter;

static inline void follow_filter_step(follow_filter *f, dv_view_landmarks_t v[2],
                                      double fx0, double fx1, bool valid)
{
    const double fx[2]={fx0,fx1};
    if (!valid || !v[0].face_ok || !v[1].face_ok || !(fx0>0 && fx1>0)) {
        *f=(follow_filter){0};
        return;
    }
    bool continuous=true;
    for (int j=0;j<2;j++) {
        uint64_t t=f->prev[j].timestamp_us;
        if (!t || v[j].timestamp_us<=t || v[j].timestamp_us-t>50000)
            continuous=false;
    }
    for (int i=0;continuous && i<15;i++) {
        double shift=0;
        for (int j=0;j<2;j++) {
            const dv_view_landmarks_t *p=&f->prev[j];
            const double *a=v[j].pts25_uv[i], *b=p->pts25_uv[i];
            double d=hypot(a[0]-b[0],a[1]-b[1])/fx[j];
            if (!(v[j].pts25_conf[i]>=.6 && p->pts25_conf[i]>=.6 &&
                  v[j].pts25_glare[i]>0 && p->pts25_glare[i]>0 && isfinite(d))) {
                shift=1;
                break;
            }
            shift=fmax(shift,d);
        }
        if (shift>=.008) continue;
        double gain=.24+.76*shift*shift/(.008*.008);
        for (int j=0;j<2;j++)
            for (int k=0;k<2;k++) {
                double old=f->prev[j].pts25_uv[i][k];
                v[j].pts25_uv[i][k]=old+gain*(v[j].pts25_uv[i][k]-old);
            }
    }
    f->prev[0]=v[0];
    f->prev[1]=v[1];
}

/* Approximate pinhole projection is only a crop proposal. No projected
 * coordinate is accepted as a detection or passed to the triangulator. */
static inline bool follow_crop(const nir25_calibration_t *c, dv_roi_box_t r,
                               dv_roi_box_t *dst)
{
    if (!r.valid || !(r.size>0 && c->K0[0]>0 && c->K0[4]>0)) return false;
    double z=fmax(250,fmin(1000,270*c->K0[0]/r.size));
    double x=z*(r.cx-c->K0[2])/c->K0[0], y=z*(r.cy-c->K0[5])/c->K0[4];
    double q[3];
    for(int j=0;j<3;j++)
        q[j]=c->R[3*j]*x+c->R[3*j+1]*y+c->R[3*j+2]*z+c->T_mm[j];
    if (!(q[2]>0)) return false;
    r.cx=c->K1[0]*q[0]/q[2]+c->K1[2];
    r.cy=c->K1[4]*q[1]/q[2]+c->K1[5];
    r.size*=c->K1[0]*z/(c->K0[0]*q[2]);
    if (!(r.cx>0 && r.cx<c->w1 && r.cy>0 && r.cy<c->h1 &&
          r.size>32 && r.size<2*c->w1 && isfinite(r.angle_rad))) return false;
    *dst=r;
    return true;
}
