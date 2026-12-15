/* Standalone Linux PTY peer. Never opens a hardware UART. */
#define _XOPEN_SOURCE 600
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>

static uint8_t check(const uint8_t *p,int n) {
    unsigned s=0;
    while(n--) {
        s^=*p++;
        for(int b=0;b<8;b++) s=(s*2 ^ ((s&128)?7:0))&255;
    }
    return (uint8_t)s;
}
int main(int argc,char **argv) {
    int inject=argc==2 && !strcmp(argv[1],"faults");
    int limit=argc==2 && !strcmp(argv[1],"limit");
    int m=posix_openpt(O_NOCTTY|O_RDWR);
    if(m<0 || grantpt(m) || unlockpt(m) || !ptsname(m)) return 1;
    printf("%s\n",ptsname(m)); fflush(stdout);
    unsigned n=0,on=0,moved=0,recovered=0;
    int last=-1;
    uint8_t tx[12],rx[9]={170,85,129,4,10,0,251,255,0};
    if(limit) {rx[4]=0xa3;rx[5]=0xfe;} /* -34.9 deg, fixture asks for negative yaw */
    size_t used=0;
    for(int t=0;t<3000;t++) {
        struct pollfd fd={m,POLLIN,0};
        int rc=poll(&fd,1,n?1500:10000);
        if(rc<=0) break;
        ssize_t r=read(m,tx+used,sizeof(tx)-used);
        if(r<=0) break;
        used+=(size_t)r;
        if(used<12) continue;
        used=0;
        if(memcmp(tx,"\xaa\x55\x01\x07\0\0",6) || tx[10]>1 || check(tx,11)!=tx[11]) return 2;
        n++;last=tx[10];on+=last;
        if(n<=3 && last) return 3;
        if(limit && last) return 7;
        if(inject && ((n>18 && n<=21) || (n>52 && n<=55)) && last) return 5;
        if(inject && n>56 && last) recovered++;
        if(last) {
            if(memcmp(rx+4,tx+8,2) || memcmp(rx+6,tx+6,2)) moved++;
            memcpy(rx+4,tx+8,2); memcpy(rx+6,tx+6,2);
        }
        if(n%20==0) {
            uint8_t batt[9]={170,85,130,4,0,16,90,0,0};
            batt[8]=check(batt,8);
            if(write(m,"log\n",4)!=4 || write(m,batt,9)!=9) break;
        }
        rx[8]=check(rx,8);
        if(inject && n==18) rx[8]^=1;
        if(inject && n==52) continue;
        if(write(m,rx,3)!=3) break;
        usleep(500);
        if(write(m,rx+3,6)!=6) break;
    }
    printf("frames=%u enabled=%u moved=%u last=%d\n",n,on,moved,last);
    if(inject && (!recovered || n<80 || !moved)) return 6;
    return n && last==0 ? 0 : 4;
}
