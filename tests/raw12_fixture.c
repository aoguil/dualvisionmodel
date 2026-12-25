#include "dualvisiond/detector_ops.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

enum { N=64, STRIDE=1287 };
static uint8_t packed[480][STRIDE], unpacked[480][STRIDE];
static uint8_t result[2][N*N*3];

static void compare(int width, int height, int phase, int flip) {
    dv_raw10_view_t v[2]={{.data=packed[0],.width=width,.height=height,
        .stride=STRIDE,.data_bytes=sizeof(packed),.bayer_phase=phase,.flip_180=flip,
        .raw_bits=flip ? 10 : 0}};
    v[1]=v[0];
    v[1].data=unpacked[0];
    v[1].raw_bits=12;
    for(int y=0;y<height;y++) {
        for(int x=0;x<width;x+=4) {
            uint64_t block=0;
            for(int k=0;k<4;k++) {
                unsigned p=64+((x+k)*13+y*31+((y&1)*2+(k&1))*71)%960;
                block|=(uint64_t)p<<(k*10);
                /* Match scene signal above the two sensors' black levels.
                 * The tiny fallback converts directly to 8-bit instead. */
                unsigned u=((p-(width>=640?16:0))<<2) | ((y+k)&3);
                unpacked[y][(x+k)*2]=(uint8_t)u;
                unpacked[y][(x+k)*2+1]=(uint8_t)(u>>8);
            }
            for(int k=0;k<5;k++) packed[y][x/4*5+k]=(uint8_t)(block>>(8*k));
        }
    }
    for(int op=0;op<6;op++) {
        for(int j=0;j<2;j++) {
            float scale;
            int dx,dy;
            dv_roi_box_t roi={true,op>=4?4:width/2,op>=4?7:height/2,op%2?180:71,.31f};
            if(op==0) assert(!dv_raw10_extract_preview_rgb(v+j,N,N,result[j]));
            else if(op==1) assert(!dv_raw10_extract_gray_letterbox(v+j,N,79,result[j],&scale,&dx,&dy));
            else assert(!dv_raw10_extract_roi_rgb(v+j,&roi,N,result[j]));
        }
        for(size_t i=0;i<sizeof(result[0]);i++) assert(abs(result[0][i]-result[1][i])<=1);
    }
    v[1].stride=width*2-1;
    assert(dv_raw10_extract_preview_rgb(v+1,N,N,result[1])<0);
    v[1].stride=STRIDE;
    v[1].data_bytes=(height-1)*STRIDE+width*2-1;
    assert(dv_raw10_extract_preview_rgb(v+1,N,N,result[1])<0);
}

int main(void) {
    for(int phase=0;phase<4;phase++) for(int flip=0;flip<2;flip++) {
        compare(640,480,phase,flip);
        compare(40,23,phase,flip);
    }
    return 0;
}
