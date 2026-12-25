/* Exercise the producer directly, without opening a tty. */
#include "dualvisiond/aa55_follow.c"
#include <assert.h>
#include "dualvisiond/follow_filter.h"

static void paired_filter(void) {
    follow_filter f={0};
    dv_view_landmarks_t v[2]={{.face_ok=true},{.face_ok=true}};
    for (int j=0;j<2;j++) {
        v[j].timestamp_us=100000;
        v[j].pts25_conf[5]=v[j].pts25_glare[5]=1;
    }
    follow_filter_step(&f,v,1000,2000,true);
    v[0].timestamp_us=v[1].timestamp_us=133333;
    v[0].pts25_uv[5][0]=2;
    v[1].pts25_uv[5][0]=6;
    follow_filter_step(&f,v,1000,2000,true);
    assert(v[0].pts25_uv[5][0]>0 && v[0].pts25_uv[5][0]<2);
    assert(fabs(v[1].pts25_uv[5][0]-3*v[0].pts25_uv[5][0])<1e-9);
    v[0].timestamp_us=v[1].timestamp_us=166666;
    v[1].pts25_glare[5]=0;
    v[0].pts25_uv[5][0]=3;
    follow_filter_step(&f,v,1000,2000,true);
    assert(v[0].pts25_uv[5][0]==3);
    v[1].face_ok=false;
    follow_filter_step(&f,v,1000,2000,true);
    assert(!f.prev[0].timestamp_us && !f.prev[1].timestamp_us);
}

int main(void) {
    for (int sign=-1; sign<=1; sign+=2) {
        assert(follow_yaw(sign*79.9)==sign*79.9);
        assert(follow_yaw(sign*80.1)==sign*80.0);
        assert(follow_yaw(sign*90.0)==sign*80.0);
    }
    paired_filter();
    {
        nir25_calibration_t c={.R={1,0,0,0,1,0,0,0,1},.w1=960,.h1=540};
        c.K0[0]=c.K0[4]=c.K1[0]=c.K1[4]=1000;
        dv_roi_box_t crop={0};
        assert(follow_crop(&c,(dv_roi_box_t){true,480,270,400,0},&crop));
        assert(crop.cx==480 && crop.cy==270 && crop.size==400);
        c.T_mm[0]=2000;
        assert(!follow_crop(&c,(dv_roi_box_t){true,480,270,400,0},&crop));
        dv_view_landmarks_t d={.image_w=960,.image_h=540};
        d.pts25_uv[1][0]=560; d.pts25_uv[3][0]=400; d.pts25_uv[5][0]=480;
        d.pts25_uv[1][1]=d.pts25_uv[3][1]=250; d.pts25_uv[5][1]=270;
        d.pts25_glare[5]=d.pts25_conf[5]=1;
        dv_status_snapshot_t snap={0};
        snap.nir25.points[1].xyz_cam0_mm[0]=90;
        sample pts[15]={0}, aim={0};
        for(int i=0;i<4;i++) pts[i].ts=1;
        pts[7].ts=pts[14].ts=1;
        assert(face_frame(pts,&snap,&d,&d,&aim));
        pts[14].ts=0;
        assert(!face_frame(pts,&snap,&d,&d,&aim));
    }
    aa55_link link={.mu=PTHREAD_MUTEX_INITIALIZER};
    nir25_calibration_t cal={.R={1,0,0,0,1,0,0,0,1}};
    dv_status_snapshot_t s={.track_state=DV_STATE_SOFT_3D};
    cal.K0[0]=cal.K1[0]=cal.K0[4]=cal.K1[4]=1000;
    dv_view_landmarks_t a={.face_ok=true,.image_w=960,.image_h=540},b;
    a.pts25_uv[5][0]=480;a.pts25_uv[5][1]=270;
    s.nir25.safety.skull_common_count=9;
    s.nir25.safety.cutoff_reasons=NIR25_CUTOFF_INVALID_TIMESTAMP;
    s.nir25.safety.cutoff_laser=true;
    for(int i=0;i<9;i++) {
        a.pts25_conf[i]=a.pts25_glare[i]=1;
        s.nir25.points[i].source=NIR25_SOURCE_TRIANGULATED;
        s.nir25.points[i].xyz_cam0_mm[0]=i;
        s.nir25.points[i].xyz_cam0_mm[2]=500;
    }
    uint64_t now=mono();
    a.timestamp_us=now-110000;
    b=a;
    s.timestamp_us=now-20000;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(link.vision.ts && !link.assisted && s.nir25.safety.cutoff_laser);
    for(int i=4;i<=5;i++) s.nir25.points[i].source=NIR25_SOURCE_MISSING;
    a.timestamp_us+=10000; b=a; s.timestamp_us+=10000;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(link.assisted && link.vision.ts==a.timestamp_us);
    s.nir25.points[6].source=NIR25_SOURCE_MISSING;
    a.timestamp_us+=1000; b=a; s.timestamp_us+=1000;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(link.assisted && link.vision.ts==a.timestamp_us);
    a.timestamp_us+=1000; b=a; s.timestamp_us+=1000;
    b.pts25_uv[5][0]+=50;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(!link.vision.ts);
    for(int i=4;i<=6;i++) s.nir25.points[i].source=NIR25_SOURCE_TRIANGULATED;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(!link.vision.ts);
    a.timestamp_us+=1000; b=a; s.timestamp_us+=1000;
    b.face_ok=false;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(link.vision.ts==a.timestamp_us && link.assisted && !link.safe_ts);
    a.timestamp_us+=1000; b=a; s.timestamp_us+=1000;
    b.timestamp_us+=22000;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(!link.vision.ts);
    link.camera_ts[0]=link.camera_ts[1]=link.eval_ts=0;
    a.timestamp_us=now-190000; b=a;
    aa55_observe(&link,&s,&a,&b,&cal);
    assert(!link.vision.ts);
    pthread_mutex_destroy(&link.mu);
    return 0;
}
