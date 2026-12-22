#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#include <util.h>
#else
#define _DEFAULT_SOURCE
#include <pty.h>
#endif
#include "dualvisiond/aa55_follow.h"
#include <assert.h>
#include <math.h>
#include <poll.h>
#include <time.h>
#include <unistd.h>

static uint8_t crc8(const uint8_t *p,int n) {
    unsigned c=0;
    while(n--) {
        c^=*p++;
        for(int b=0;b<8;b++) c=(c*2 ^ ((c&128)?7:0))&255;
    }
    return (uint8_t)c;
}

static int frame(int fd,uint8_t *p,int ext) {
    int len=ext?16:12;
    for(int i=0;i<len;) {
        struct pollfd in={fd,POLLIN,0};
        assert(poll(&in,1,500)>0);
        ssize_t n=read(fd,p+i,len-i);
        assert(n>0);
        i+=(int)n;
    }
    assert(p[0]==170 && p[1]==85 && p[2]==1 && p[3]==len-5);
    assert(p[4]==(ext?100:0) && p[5]==p[4]);
    assert(p[len-1]==crc8(p,len-1));
    if(ext && !(p[10]&6)) assert(!(p[11]|p[12]|p[13]|p[14]));
    return p[10];
}

static void run(int ext, int fixed, int yaw_only) {
    int fd,slave;
    char name[128];
    assert(!openpty(&fd,&slave,name,NULL,NULL));
    aa55_options opts={.v12=ext,.red_ind=ext,.auto_dist_lut=ext};
    if(fixed) opts=(aa55_options){.v12=true,.red_ma=2000,.ir_ma=3000};
    if(yaw_only) opts=(aa55_options){.v12=true,.yaw_only=true};
    aa55_link *l=aa55_start_configured(name,ext?"++":NULL,opts);
    assert(l);
    uint8_t p[16],reply[13]={170,85,129,8,10,0,251,255,0x23,1,0x56,4};
    uint8_t batt[9]={170,85,130,4,0x34,0x12,90,0};
    batt[8]=crc8(batt,8);
    dv_aa55_telemetry_t t;
    dv_status_snapshot_t s={.track_state=DV_STATE_LOCKED};
    dv_view_landmarks_t a={.face_ok=true};
    nir25_calibration_t cal={.R={1,0,0,0,1,0,0,0,1}};
    s.nir25.safety.skull_common_count=8;
    for(int j=4;j<=6;j++) {
        a.pts25_conf[j]=a.pts25_glare[j]=1;
        s.nir25.points[j].source=NIR25_SOURCE_TRIANGULATED;
        s.nir25.points[j].xyz_cam0_mm[2]=500;
    }
    int lit=0,recovered=0;
    for(int i=0;i<(fixed?20:ext?78:6);i++) {
        int ctl=frame(fd,p,ext);
        if(yaw_only) {
            assert(!(ctl&6) && !p[11] && !p[12] && !p[13] && !p[14]);
            if(i>=8) assert(ctl&1);
            s.nir25.points[5].xyz_cam0_mm[1]=(i%2 ? 180 : -180);
        }
        if(!ext || !i) assert(!ctl);
        if(i>1) assert(p[6]==251 && p[7]==255 && p[8]==10 && !p[9]);
        if(i<12 || (i>20 && i<=31) || (i>38 && i<=49) || (i>55 && i<=65))
            assert(!(ctl&6));
        if(ctl&6) {
            assert(ctl==(fixed?55:63) && p[11]+256*p[12]==1000);
            assert(p[13]+256*p[14]==(fixed?1500:1200));
            lit++;
            if(i>65) recovered++;
        }
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC,&now);
        s.timestamp_us=(uint64_t)now.tv_sec*1000000+now.tv_nsec/1000;
        a.timestamp_us=s.timestamp_us-10000;
        aa55_update_safety(l,i==20,i==20?1:0,i==21?601:600,true);
        aa55_observe(l,&s,&a,&a,&cal);
        reply[3]=ext?8:4;
        int len=reply[3]+5;
        reply[len-1]=crc8(reply,len-1)^(i==38);
        if(i!=55) {
            assert(write(fd,"text\n\xaa",6)==6);
            assert(write(fd,reply,3)==3);
            usleep(500);
            assert(write(fd,reply+3,len-3)==len-3);
            if(i==1) assert(write(fd,batt,9)==9);
        }
        if(i==38 || i==55) assert(frame(fd,p,ext)==0);
        usleep(4000);
        aa55_get_telemetry(l,&t);
        if(i==22) assert(t.safety_mask && !t.cmd_red_ma && !t.cmd_ir_ma);
    }
    assert(t.enabled && t.link_ok && t.armed==ext && t.v12_ima_mode==ext);
    assert(t.act_yaw_deg==1 && t.act_pitch_deg==-.5);
    assert(t.batt_valid && t.vbatt_mv==0x1234 && t.soc_pct==90 && t.rx_batt_frames==1);
    if(ext) {
        assert(t.current_valid && t.act_red_ma==0x123 && t.act_ir_ma==0x456);
        if(yaw_only) assert(!lit && t.motor_on);
        else if(fixed) assert(lit && t.cmd_red_ma==1000 && t.cmd_ir_ma==1500);
        else assert(t.rx_crc_errors==1 && t.tx_timeouts>=1 && lit && recovered);
    }
    aa55_stop(l);
    for(int i=0;i<3;i++) assert(!frame(fd,p,ext));
    close(slave);
    close(fd);
}

int main(void) {
    const int expected[]={500,600,700,850,1000,1100,1200};
    for(int i=0;i<7;i++) assert(aa55_distance_to_ma(300+50*i)==expected[i]);
    assert(!aa55_distance_to_ma(NAN) && !aa55_distance_to_ma(299.9) && !aa55_distance_to_ma(600.1));
    run(0,0,0);
    run(1,0,0);
    run(1,1,0);
    run(1,1,1);
    return 0;
}
