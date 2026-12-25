/* In-memory UART peer. No device paths or real hardware. */
#include "dualvisiond/aa55_follow.c"
#include <assert.h>
#include <sys/socket.h>

static void feedback(aa55_link *l, int peer, int red) {
    uint8_t buf[13]={170,85,129,8,0,0,100,0};
    put16(buf+8,red);
    buf[12]=crc(buf,12);
    assert(write(peer,buf,13)==13);
    sample out;
    assert(receive(l,&out)==1);
    l->vision.ts=mono();
}

int main(void) {
    int fd[2];
    assert(!socketpair(AF_UNIX,SOCK_STREAM,0,fd));
    aa55_link l={.fd=fd[0],.options={.web_dark=true,.v12=true},
                 .mu=PTHREAD_MUTEX_INITIALIZER,.tele={.web_dark=true}};
    assert(!aa55_web_control(&l,"start",0));
    for(int i=0;i<9;i++) feedback(&l,fd[1],0);
    assert(!aa55_web_control(&l,"start",0));
    feedback(&l,fd[1],0);
    assert(aa55_web_control(&l,"start",0));
    assert(l.armed && aa55_web_control(&l,"keep",1));
    aa55_manual_cmd_t manual={.active=true,.red_on=true,.red_ma=512};
    aa55_set_manual(&l,&manual);
    assert(!l.manual.active);
    double angles[]={0,10};
    assert(send_locked(&l,angles,l.armed,l.vision.ts));
    uint8_t frame[16];
    assert(read(fd[1],frame,16)==16);
    assert(frame[4]==100 && frame[5]==100 && frame[10]==(START|IMA));
    assert(!get16(frame+11) && !get16(frame+13) && crc(frame,15)==frame[15]);
    assert(aa55_web_control(&l,"stop",0) && !l.armed);
    assert(!aa55_web_control(&l,"keep",1) && !aa55_web_control(&l,"start",0));
    assert(send_locked(&l,angles,l.armed,0) && read(fd[1],frame,16)==16 && frame[10]==0);
    assert(aa55_web_control(&l,"start",2));
    check_lease(&l,l.lease_until);
    assert(!l.armed && !aa55_web_control(&l,"keep",3));
    feedback(&l,fd[1],0);
    assert(aa55_web_control(&l,"start",4));
    feedback(&l,fd[1],512);
    check_lease(&l,mono());
    assert(!l.armed && l.tele.dark_fault);
    for(int i=0;i<12;i++) feedback(&l,fd[1],0);
    assert(!aa55_web_control(&l,"start",6));
    close(fd[0]);close(fd[1]);
    return 0;
}
