#define _POSIX_C_SOURCE 200809L
#include "dualvisiond/aa55_follow.h"
#include <time.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>

int main(int argc,char **argv) {
    if(argc!=3 || strncmp(argv[1],"/dev/pts/",9)) return 2;
    aa55_link *l=aa55_start(argv[1],strcmp(argv[2],"monitor")?argv[2]:NULL);
    if(!l) {perror("open AA55");return 1;}
    nir25_calibration_t cal={.R={1,0,0,0,1,0,0,0,1}};
    dv_view_landmarks_t a={.face_ok=true};
    dv_status_snapshot_t s={.track_state=DV_STATE_SOFT_3D};
    s.nir25.safety.skull_common_count=8;
    for(int i=4;i<=6;i++) {
        a.pts25_conf[i]=a.pts25_glare[i]=1.;
        s.nir25.points[i].source=NIR25_SOURCE_TRIANGULATED;
        s.nir25.points[i].xyz_cam0_mm[0]=20;
        s.nir25.points[i].xyz_cam0_mm[1]=-20;
        s.nir25.points[i].xyz_cam0_mm[2]=500;
    }
    for(int i=0;i<95;i++) {
        struct timespec t;
        clock_gettime(CLOCK_MONOTONIC,&t);
        a.timestamp_us=(uint64_t)t.tv_sec*1000000+t.tv_nsec/1000-90000;
        s.timestamp_us=a.timestamp_us+90000;
        s.nir25.safety.cutoff_reasons=NIR25_CUTOFF_INVALID_TIMESTAMP;
        a.face_ok=i<32 || i>=45;
        s.sync_delta_ms=i>=65 && i<76?25:10;
        if(i<85) aa55_observe(l,&s,&a,&a,&cal);
        nanosleep(&(struct timespec){0,33333333},NULL);
    }
    aa55_stop(l);
    return 0;
}
