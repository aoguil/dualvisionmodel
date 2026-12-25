#ifndef DV_EAR_NECK_PREVIEW_H
#define DV_EAR_NECK_PREVIEW_H
#include "dv_types.h"
#include <math.h>

/* Independent of pts25 observations: never submit these priors to DLT. */
static inline void dv_preview_put(dv_view_landmarks_t *v, unsigned id, double x, double y)
{
    if (x>0 && x<v->image_w && y>0 && y<v->image_h) {
        v->preview_extra[id-15][0]=x;
        v->preview_extra[id-15][1]=y;
        v->preview_mask |= 1u<<id;
    }
}

static inline void dv_ear_neck_preview(dv_view_landmarks_t *v, double mesh[][2])
{
    v->preview_mask=0;
    if (!v->face_ok || !(v->pts25_conf[4]>=.48 && v->pts25_conf[12]>=.48)) return;
    const double *chin=mesh[175], *root=mesh[6], *nose=mesh[4];
    double dx=chin[0]-root[0], dy=chin[1]-root[1], h=hypot(dx,dy);
    if (!(h>4 && dy>0 && h<v->image_h)) return;
    const int side[]={454,234}, rim[]={356,127}, jaw[]={397,172};
    for (unsigned j=0;j<2;j++) {
        const double *a=mesh[side[j]], *b=mesh[side[1-j]], *r=mesh[rim[j]];
        double near=hypot(a[0]-nose[0],a[1]-nose[1]);
        double far=hypot(b[0]-nose[0],b[1]-nose[1]);
        if (!(near>1 && far>1 && near>=.55*far)) continue;
        dv_preview_put(v,15+2*j,a[0],a[1]);
        dv_preview_put(v,16+2*j,.75*(a[0]-.18*dx)+.25*r[0],.75*(a[1]-.18*dy)+.25*r[1]);
    }
    if (!(chin[0]>0 && chin[0]<v->image_w && chin[1]>0 && chin[1]<v->image_h)) return;
    /* Lower neck prior follows the jaw midpoint, not the nose on turns.
       No shoulder detector: projected lengths are approximate, in face heights. */
    double cx=.5*(mesh[397][0]+mesh[172][0]);
    double notch_y=chin[1]+.85*h;
    dv_preview_put(v,19,cx,notch_y);
    dv_preview_put(v,20,.5*(cx+chin[0]),.5*(chin[1]+notch_y));
    for (unsigned j=0;j<2;j++) {
        const double *q=mesh[jaw[j]];
        dv_preview_put(v,21+j,.78*q[0]+.22*chin[0]+.22*dx,.78*q[1]+.22*chin[1]+.22*dy);
        dv_preview_put(v,23+j,cx+(j?-.55:.55)*h,notch_y-.08*h);
    }
}

/* Called after both trackers have consumed the unmodified observations. */
static inline void dv_add_preview(const dv_view_landmarks_t *v, double uv[][2], double conf[], unsigned *mask)
{
    *mask=0;
    if (!v->face_ok) return;
    for (unsigned i=15;i<25;i++) if ((v->preview_mask & (1u<<i)) && !(conf[i]>0)) {
        uv[i][0]=v->preview_extra[i-15][0];
        uv[i][1]=v->preview_extra[i-15][1];
        conf[i]=.35;
        *mask |= 1u<<i;
    }
}
#endif
