/* RV1126B bench only. stdin is a synthetic target, stdout is telemetry.
 * No motor or emitter device is opened. 30 Hz, 3-frame observation delay. */
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

static uint8_t crc(const uint8_t *p,int n) {
    uint8_t c=0;
    while(n--) {
        c^=*p++;
        for(int i=0;i<8;i++) c=(uint8_t)((c<<1)^((c&128)?7:0));
    }
    return c;
}
static void put(uint8_t *p,double v) {
    uint16_t k=(uint16_t)(int16_t)lround(v*10);
    p[0]=(uint8_t)k; p[1]=(uint8_t)(k>>8);
}
static double get(const uint8_t *p) { return .1*(int16_t)(p[0]+256*p[1]); }
static double clamp(double x,double a) { return fmin(a,fmax(-a,x)); }
static void hex(const uint8_t *p,int n) {
    for(int j=0;j<n;j++) printf("%s%02x",j?" ":"",p[j]);
}
int main(void) {
    double measured[2]={0},actual[2]={0},cmd[2]={0},vel[2]={0},goal[2]={0};
    double samples[3][2]={{0}},enc[3][2]={{0}},last[2]={0},x,y;
    int valid[3]={0},mode,seq=0,clean=0,errors=0,active=0,miss=0;
    uint8_t tx[12]={170,85,1,7},rx[9]={170,85,129,4};
    while(scanf("%lf%lf%d",&x,&y,&mode)==3) {
        if(!isfinite(x)||!isfinite(y)||fabs(x)>24||fabs(y)>12||mode<0||mode>3) return 2;
        const int k=seq%3;
        double obs[2]={samples[k][0],samples[k][1]};
        double old[2]={enc[k][0],enc[k][1]};
        const double to_rad=acos(-1)/180;
        /* Synthetic calibrated pinhole, positive yaw motor command looks left. */
        double right=(x+actual[0])*to_rad,up=(y-actual[1])*to_rad;
        double u=480+800*tan(right),v=270-800*tan(up)/cos(right);
        samples[k][0]=-atan((u-480)/800)/to_rad;
        samples[k][1]=atan2(270-v,hypot(800,u-480))/to_rad;
        memcpy(enc[k],measured,sizeof(measured));
        int ok=valid[k] && !mode;
        valid[k]=!mode && u>=0 && u<960 && v>=0 && v<540;
        if(clean && hypot(obs[0]-last[0],obs[1]-last[1])>8) ok=0;
        memcpy(last,obs,sizeof(last));
        clean=ok?(clean<4?clean+1:4):0;
        for(int i=0;i<2;i++) {
            if(clean<=3) {cmd[i]=measured[i];vel[i]=0;continue;}
            /* Reconstruct target from delayed observation and matching feedback. */
            double e=old[i]+obs[i]-measured[i];
            double delta=measured[i]+.65*copysign(fmax(0,fabs(e)-.35),e)-cmd[i];
            double speed=clamp(delta*30,fmin(20,sqrt(160*fabs(delta))));
            vel[i]+=clamp(speed-vel[i],80./30);
            cmd[i]+=vel[i]/30;
            if(fabs(cmd[i])>(i?20:35)) clean=0;
        }
        if(!clean) memcpy(cmd,measured,sizeof(cmd));
        put(tx+6,cmd[1]); put(tx+8,cmd[0]); tx[10]=clean>=3; tx[11]=crc(tx,11);
        if(mode==3) {
            if(++miss>=3) active=0;
        } else {
            miss=0;
            active=tx[11]==crc(tx,11)&&tx[10]==1&&!tx[4]&&!tx[5];
            goal[0]=get(tx+8);goal[1]=get(tx+6);
        }
        if(active) for(int i=0;i<2;i++)
            actual[i]+=clamp((goal[i]-actual[i])*(1-exp(-1./1.35)),(i?42.:65.)/30);
        put(rx+4,actual[0]);put(rx+6,actual[1]);rx[8]=crc(rx,8)^(mode==2);
        if(mode==3 || rx[8]!=crc(rx,8)) errors++;
        else {measured[0]=get(rx+4);measured[1]=get(rx+6);}
        printf("{\"seq\":%d,\"active\":%s,\"errors\":%d,\"actual\":[%.5f,%.5f],"
               "\"goal\":[%.5f,%.5f],\"error\":[%.5f,%.5f],\"feedback\":[%.1f,%.1f],\"tx\":\"",
               ++seq,active?"true":"false",errors,actual[0],actual[1],x,y,
               x+actual[0],y-actual[1],measured[0],measured[1]);
        if(mode!=3) hex(tx,12);
        printf("\",\"rx\":\"");
        if(mode!=3) hex(rx,9);
        puts("\"}");fflush(stdout);
    }
    return 0;
}
