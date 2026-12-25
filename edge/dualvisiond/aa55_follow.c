#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "aa55_follow.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <sys/ioctl.h>

typedef struct { uint64_t ts; double angle[2]; } sample;
struct aa55_link {
    int fd, sign[2];
    pthread_mutex_t mu;
    pthread_t thread;
    bool quit, armed;
    uint64_t lease_until;
    unsigned dark_samples;
    sample vision;
    sample reference[15], bridge;
    double bridge_uv[2][2];
    bool assisted;
    uint64_t camera_ts[2], eval_ts;
    unsigned invalidations;
    aa55_options options;
    dv_aa55_telemetry_t tele;
    uint64_t status_ts, batt_ts, safe_ts;
    uint32_t inhibit;
    bool pending, dose;
    double dist;
    double last_z_mm;
    unsigned settled;
    uint8_t buf[256];
    size_t used, queued;
    aa55_manual_cmd_t manual;
    uint64_t manual_expire_us;
    aa55_light_cmd_t light_manual;
    uint64_t light_expire_us;
    bool manual_diag_sent;
    aa55_manual_tx_diag_fn manual_tx_diag_cb;
    void *manual_tx_diag_ctx;
    dv_aa55_rx_sample_t rx_ring[DV_AA55_HIST_CAP];
    size_t rx_ring_head;
    size_t rx_ring_count;
    sample att_hist[64];
    size_t att_hist_head;
    size_t att_hist_count;
};

static uint64_t mono(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000+t.tv_nsec/1000;
}

static uint8_t crc(const uint8_t *p, int n) {
    uint8_t c=0;
    while(n--) {
        c ^= *p++;
        for(int i=0;i<8;i++) c=(uint8_t)((c<<1)^((c&128)?7:0));
    }
    return c;
}

static double angle(const uint8_t *p) {
    return (int16_t)(p[0]+256*p[1])/10.;
}

enum {
    START=1, RED=2, IR=4, RED_IND=8, DOSE=16, IMA=32,
    RED_MAX_MA=1000, IR_MAX_MA=1500,
    LOCK_CUTOFF=1<<16, LOCK_DISTANCE=1<<17, LOCK_TARGET=1<<18,
    LOCK_LINK=1<<19, LOCK_SETTLE=1<<20, LOCK_DISABLED=1<<21
};

int aa55_distance_to_ma(double d) {
    if (!(d>=300 && d<=600)) return 0;
    if (d<=400) return (int)lround(500+2*(d-300));
    if (d<=500) return (int)lround(700+3*(d-400));
    return (int)lround(1000+2*(d-500));
}

void aa55_update_safety(aa55_link *l, bool cutoff, uint32_t reasons, double dist, bool dose) {
    if (!l) return;
    pthread_mutex_lock(&l->mu);
    l->inhibit=reasons | (cutoff ? LOCK_CUTOFF : 0);
    if (!aa55_distance_to_ma(dist)) l->inhibit|=LOCK_DISTANCE;
    if (l->inhibit) {
        l->settled=0;
        l->tele.safety_mask|=l->inhibit | LOCK_SETTLE;
    }
    l->pending=true;
    l->safe_ts=0;
    l->dist=dist;
    l->dose=dose;
    pthread_mutex_unlock(&l->mu);
}

/* Caller holds mu. Never let an expired browser lease re-arm on reconnection. */
static bool dark_ready(const aa55_link *l, uint64_t now) {
    const dv_aa55_telemetry_t *t=&l->tele;
    return l->options.web_dark && !l->quit && !t->dark_fault && l->dark_samples>=10 &&
           t->link_ok && now-l->status_ts<=70000 && t->current_valid &&
           !t->act_red_ma && !t->act_ir_ma && fabs(t->act_yaw_deg)<=140 &&
           t->act_pitch_deg>=1 && t->act_pitch_deg<=60 &&
           l->vision.ts && now-l->vision.ts<=180000 && !l->assisted;
}

static void disarm_locked(aa55_link *l) {
    l->tele.armed=l->armed=false;
    l->lease_until=0;
    l->invalidations++;
    l->tele.control_epoch++;
    l->manual=(aa55_manual_cmd_t){0};
    l->manual_expire_us=0;
}

static void check_lease(aa55_link *l, uint64_t now) {
    if(l->options.web_dark && l->armed && (now>=l->lease_until || !dark_ready(l,now)))
        disarm_locked(l);
}

bool aa55_web_control(void *ctx, const char *action, uint32_t epoch) {
    aa55_link *l=ctx;
    if(!l || !action) return false;
    pthread_mutex_lock(&l->mu);
    uint64_t now=mono();
    check_lease(l,now);
    bool ok=false;
    if(!strcmp(action,"stop")) {
        disarm_locked(l);
        ok=true;
    } else if(epoch==l->tele.control_epoch && dark_ready(l,now)) {
        if(!strcmp(action,"start") && !l->armed) {
            l->tele.armed=l->armed=true;
            l->invalidations++;
            l->tele.control_epoch++;
            ok=true;
        } else if(!strcmp(action,"keep") && l->armed) ok=true;
        if(ok) l->lease_until=now+750000;
    }
    pthread_mutex_unlock(&l->mu);
    return ok;
}

void aa55_get_telemetry(const aa55_link *l, dv_aa55_telemetry_t *out) {
    if (!out) return;
    if (!l) { *out=(dv_aa55_telemetry_t){0}; return; }
    pthread_mutex_t *mu=(pthread_mutex_t *)&l->mu;
    pthread_mutex_lock(mu);
    *out=l->tele;
    out->status_ts_us=l->status_ts;
    uint64_t now=mono();
    out->rx_history_window_us = DV_AA55_HIST_RETENTION_US;
    out->rx_history_min_interval_us = DV_AA55_HIST_MIN_INTERVAL_US;
    out->rx_history_count = 0;
    if (l->options.voa_telemetry_history && l->rx_ring_count > 0) {
        size_t total = l->rx_ring_count < DV_AA55_HIST_CAP ? l->rx_ring_count : DV_AA55_HIST_CAP;
        size_t start = (l->rx_ring_head + DV_AA55_HIST_CAP - total) % DV_AA55_HIST_CAP;
        for (size_t i = 0; i < total; ++i) {
            const dv_aa55_rx_sample_t *s = &l->rx_ring[(start + i) % DV_AA55_HIST_CAP];
            if (s->rx_ts_us > 0 && now >= s->rx_ts_us && (now - s->rx_ts_us) <= DV_AA55_HIST_RETENTION_US) {
                out->rx_history[out->rx_history_count++] = *s;
            }
        }
    }
    out->dark_ready=dark_ready(l,now);
    if (now-l->status_ts>70000) out->link_ok=false;
    if (!out->link_ok) {
        out->safety_mask|=LOCK_LINK;
        out->current_valid=false;
    }
    if (now-l->batt_ts>3000000) out->batt_valid=false;
    pthread_mutex_unlock(mu);
}

bool aa55_lookup_attitude_at(const aa55_link *l,
                             uint64_t query_ts_us,
                             uint64_t max_interp_gap_us,
                             uint64_t max_stale_us,
                             double *out_yaw_deg,
                             double *out_pitch_deg,
                             uint64_t *out_ref_ts_us) {
    if (!l || query_ts_us == 0u) return false;
    pthread_mutex_t *mu = (pthread_mutex_t *)&l->mu;
    pthread_mutex_lock(mu);
    const size_t cap = sizeof(l->att_hist) / sizeof(l->att_hist[0]);
    const size_t n = l->att_hist_count < cap ? l->att_hist_count : cap;
    if (n == 0u) {
        pthread_mutex_unlock(mu);
        return false;
    }
    const size_t start = (l->att_hist_head + cap - n) % cap;
    const sample *oldest = &l->att_hist[start];
    const sample *newest = &l->att_hist[(start + n - 1u) % cap];
    bool ok = false;
    double y = 0.0, p = 0.0;
    uint64_t ref_ts = 0u;

    if (query_ts_us < oldest->ts) {
        if ((oldest->ts - query_ts_us) <= max_stale_us) {
            y = oldest->angle[0];
            p = oldest->angle[1];
            ref_ts = oldest->ts;
            ok = true;
        }
    } else if (query_ts_us >= newest->ts) {
        if ((query_ts_us - newest->ts) <= max_stale_us) {
            y = newest->angle[0];
            p = newest->angle[1];
            ref_ts = newest->ts;
            ok = true;
        }
    } else {
        for (size_t i = 0u; i + 1u < n; ++i) {
            const sample *s0 = &l->att_hist[(start + i) % cap];
            const sample *s1 = &l->att_hist[(start + i + 1u) % cap];
            if (s0->ts <= query_ts_us && query_ts_us <= s1->ts) {
                uint64_t dt = s1->ts - s0->ts;
                if (dt <= max_interp_gap_us) {
                    double alpha = (dt > 0u) ? ((double)(query_ts_us - s0->ts) / (double)dt) : 0.0;
                    y = s0->angle[0] + alpha * (s1->angle[0] - s0->angle[0]);
                    p = s0->angle[1] + alpha * (s1->angle[1] - s0->angle[1]);
                    ref_ts = query_ts_us;
                    ok = true;
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(mu);
    if (ok) {
        if (out_yaw_deg) *out_yaw_deg = y;
        if (out_pitch_deg) *out_pitch_deg = p;
        if (out_ref_ts_us) *out_ref_ts_us = ref_ts;
    }
    return ok;
}

static void put16(uint8_t *p, uint16_t n) {
    p[0]=(uint8_t)n;
    p[1]=(uint8_t)(n>>8);
}

static uint16_t get16(const uint8_t *p) {
    return (uint16_t)(p[0] | (p[1]<<8));
}

static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Automatic follow on the updated STM32. Feedback includes travel beyond command limits. */
#define FOLLOW_YAW_DEG 140.0
#define FEEDBACK_YAW_DEG 150.0
static double follow_yaw(double y) {
    return y > FOLLOW_YAW_DEG ? FOLLOW_YAW_DEG :
           y < -FOLLOW_YAW_DEG ? -FOLLOW_YAW_DEG : y;
}

static void apply_light_override_locked(aa55_link *l, uint64_t now,
                                        bool *io_red_on, bool *io_ir_on, int *io_ir_ma) {
    if (l->light_manual.active) {
        if (now < l->light_expire_us) {
            *io_red_on = l->light_manual.red_on;
            bool ir_active = l->light_manual.ir_on && (l->light_manual.ir_ma > 0);
            *io_ir_on = ir_active;
            *io_ir_ma = ir_active ? l->light_manual.ir_ma : 0;
            l->tele.light_manual_active = true;
            return;
        }
        memset(&l->light_manual, 0, sizeof(l->light_manual));
        l->light_expire_us = 0;
    }
    l->tele.light_manual_active = false;
}

/* Called under mu. Never reuse a safety approval with another camera pair.
 * Keep the original, independent dark-motion gate for v1.1 and v1.2. */
static bool send_locked(aa55_link *l, const double a[2], bool motor, uint64_t vision_ts) {
    const aa55_options o=l->options;
    dv_aa55_telemetry_t *t=&l->tele;
    uint64_t now=mono();
    uint32_t mask=l->inhibit;
    if (!t->link_ok || now-l->status_ts>70000 || (o.v12 && !t->current_valid))
        mask|=LOCK_LINK;
    if (!motor || !vision_ts || vision_ts!=l->safe_ts || now-vision_ts>80000)
        mask|=LOCK_TARGET;
    if (!o.v12 || (!o.red_ma && !o.ir_ma && !o.auto_dist_lut)) mask|=LOCK_DISABLED;
    int16_t yaw=(int16_t)lround(follow_yaw(a[0])*10), pitch=(int16_t)lround(a[1]*10);
    if (mask || fabs(yaw/10.-t->act_yaw_deg)>=.5 || fabs(pitch/10.-t->act_pitch_deg)>=.5)
        l->settled=0;
    else if (l->settled<10) ++l->settled;
    if (l->settled<10) mask|=LOCK_SETTLE;
    t->safety_mask=mask;
    int red=0, ir=0;
    uint8_t ctl=motor ? START : 0;
    if (motor && o.v12) ctl|=IMA;
    if (!mask && !o.web_dark) {
        int lut=aa55_distance_to_ma(l->dist);
        red=o.auto_dist_lut ? lut : o.red_ma;
        ir=o.auto_dist_lut ? lut : o.ir_ma;
        if (red>RED_MAX_MA) red=RED_MAX_MA;
        if (ir>IR_MAX_MA) ir=IR_MAX_MA;
        if (red) ctl|=RED | (o.red_ind ? RED_IND : 0);
        if (ir) ctl|=IR;
        if (l->dose) ctl|=DOSE;
    }
    bool red_on = (ctl & RED) != 0;
    bool ir_on = (ctl & IR) != 0;
    apply_light_override_locked(l, now, &red_on, &ir_on, &ir);
    if (l->light_manual.active) {
        ctl &= (uint8_t)~(RED | RED_IND | IR);
        if (red_on) ctl |= RED;
        if (ir_on && ir > 0) ctl |= IR | IMA;
        else ir = 0;
        red = 0;
    }
    bool use_v12_frame = o.v12 || l->light_manual.active;
    uint8_t p[16]={170,85,1,7,0,0};
    if (use_v12_frame) {
        p[3]=11;
        p[4]=p[5]=100;
        put16(p+11,(uint16_t)red);
        put16(p+13,(uint16_t)ir);
    }
    put16(p+6,(uint16_t)pitch);
    put16(p+8,(uint16_t)yaw);
    p[10]=ctl;
    size_t len=5u+p[3];
    p[len-1]=crc(p,(int)len-1);
    size_t sent=0;
    uint64_t deadline=mono()+4000;
    while(sent<len && mono()<deadline) {
        ssize_t n=write(l->fd,p+sent,len-sent);
        if(n>0) sent+=(size_t)n;
        else if(n<0 && errno==EINTR) continue;
        else if(n<0 && errno==EAGAIN) {
            struct pollfd out={l->fd,POLLOUT,0};
            if(poll(&out,1,2)<=0) break;
        } else break;
    }
    if (sent!=len) {
        t->tx_timeouts++;
        t->link_ok=false;
        l->settled=0;
        return false;
    }
    t->tx_frames++;
    t->last_ctl=ctl;
    t->motor_on=motor;
    t->cmd_yaw_deg=yaw/10.;
    t->cmd_pitch_deg=pitch/10.;
    t->cmd_red_ma=(uint16_t)red;
    t->cmd_ir_ma=(uint16_t)ir;
    t->cmd_red_on=(ctl & RED) != 0;
    t->cmd_ir_on=(ctl & IR) != 0;
    return true;
}

void aa55_set_manual_tx_diag(aa55_link *l, aa55_manual_tx_diag_fn cb, void *user_ctx) {
    if (!l) return;
    pthread_mutex_lock(&l->mu);
    l->manual_tx_diag_cb = cb;
    l->manual_tx_diag_ctx = user_ctx;
    pthread_mutex_unlock(&l->mu);
}

void aa55_set_manual(aa55_link *l, const aa55_manual_cmd_t *cmd) {
    if (!l) return;
    pthread_mutex_lock(&l->mu);
    if (l->options.web_dark) { pthread_mutex_unlock(&l->mu); return; }
    if (l->manual_tx_diag_cb && l->manual.active && l->manual.diag_seq > 0u && !l->manual_diag_sent) {
        const char *why = (!cmd || !cmd->active) ? "disarmed_before_tx" : "overwritten_before_tx";
        l->manual_tx_diag_cb(l->manual.diag_seq, false, 0, mono(), why, l->manual_tx_diag_ctx);
    }
    if (!cmd || !cmd->active) {
        memset(&l->manual, 0, sizeof(l->manual));
        l->manual_expire_us = 0;
        l->manual_diag_sent = false;
    } else {
        aa55_manual_cmd_t m = *cmd;
        if (!isfinite(m.yaw_deg)) m.yaw_deg = 0.0;
        if (!isfinite(m.pitch_deg)) m.pitch_deg = 0.0;
        if (m.yaw_deg < -140.0) m.yaw_deg = -140.0;
        if (m.yaw_deg > 140.0) m.yaw_deg = 140.0;
        if (m.pitch_deg < 1.0) m.pitch_deg = 1.0;
        if (m.pitch_deg > 60.0) m.pitch_deg = 60.0;
        if (m.red_ma < 0) m.red_ma = 0;
        if (m.red_ma > RED_MAX_MA) m.red_ma = RED_MAX_MA;
        if (m.ir_ma < 0) m.ir_ma = 0;
        if (m.ir_ma > IR_MAX_MA) m.ir_ma = IR_MAX_MA;
        if(l->options.yaw_only) {
            /* Manual override can only stop in the dark debug mode. */
            m=(aa55_manual_cmd_t){.active=true};
        }
        l->manual = m;
        l->manual_diag_sent = false;
        /* 2.5s browser heartbeat watchdog: auto-disarms & cuts light if UI disconnects. */
        l->manual_expire_us = mono() + UINT64_C(2500000);
    }
    pthread_mutex_unlock(&l->mu);
}

void aa55_set_light_manual(aa55_link *l, const aa55_light_cmd_t *cmd) {
    if (!l) return;
    pthread_mutex_lock(&l->mu);
    if (l->options.web_dark || l->options.yaw_only) {
        memset(&l->light_manual, 0, sizeof(l->light_manual));
        l->light_expire_us = 0;
        l->tele.light_manual_active = false;
        pthread_mutex_unlock(&l->mu);
        return;
    }
    if (!cmd || !cmd->active) {
        memset(&l->light_manual, 0, sizeof(l->light_manual));
        l->light_expire_us = 0;
        l->tele.light_manual_active = false;
    } else {
        aa55_light_cmd_t m = *cmd;
        if (m.ir_ma < 0) m.ir_ma = 0;
        if (m.ir_ma > IR_MAX_MA) m.ir_ma = IR_MAX_MA;
        if (m.ir_ma == 0) m.ir_on = false; /* Avoid STM32 0mA dim glow when closed-loop enabled */
        l->light_manual = m;
        l->light_expire_us = mono() + UINT64_C(2500000);
        l->tele.light_manual_active = true;
    }
    pthread_mutex_unlock(&l->mu);
}

static bool send_manual_locked(aa55_link *l) {
    dv_aa55_telemetry_t *t = &l->tele;
    const aa55_manual_cmd_t *m = &l->manual;
    int16_t yaw = (int16_t)lround(m->yaw_deg * 10.0);
    int16_t pitch = (int16_t)lround(m->pitch_deg * 10.0);
    bool red_on = m->red_on; /* STM32 88a3923: RED is pure PB1 on/off (no current/duty) */
    bool ir_on = (m->ir_on && m->ir_ma > 0);
    int ir = ir_on ? m->ir_ma : 0;
    if (ir > IR_MAX_MA) ir = IR_MAX_MA;
    apply_light_override_locked(l, mono(), &red_on, &ir_on, &ir);
    if (ir > IR_MAX_MA) ir = IR_MAX_MA;
    if (!ir_on || ir <= 0) { ir_on = false; ir = 0; }
    uint8_t ctl = 0;
    if (m->motor_on) ctl |= START | IMA;
    if (ir_on) ctl |= IR | IMA;
    if (red_on) ctl |= RED;

    uint8_t p[16] = {170, 85, 1, 11, 100, 100};
    put16(p + 6, (uint16_t)pitch);
    put16(p + 8, (uint16_t)yaw);
    p[10] = ctl;
    put16(p + 11, 0u);
    put16(p + 13, (uint16_t)ir);
    size_t len = 16u;
    p[len - 1] = crc(p, (int)len - 1);

    size_t sent = 0;
    uint64_t deadline = mono() + 4000;
    while (sent < len && mono() < deadline) {
        ssize_t n = write(l->fd, p + sent, len - sent);
        if (n > 0) sent += (size_t)n;
        else if (n < 0 && errno == EINTR) continue;
        else if (n < 0 && errno == EAGAIN) {
            struct pollfd out = {l->fd, POLLOUT, 0};
            if (poll(&out, 1, 2) <= 0) break;
        } else break;
    }
    if (sent != len) {
        uint64_t tx_ts = mono();
        if (l->manual_tx_diag_cb && m->diag_seq > 0u) {
            l->manual_tx_diag_cb(m->diag_seq, false, pitch, tx_ts, "uart_tx_timeout", l->manual_tx_diag_ctx);
            l->manual_diag_sent = true;
        }
        t->tx_timeouts++;
        t->link_ok = false;
        return false;
    }
    {
        uint64_t tx_ts = mono();
        if (l->manual_tx_diag_cb && m->diag_seq > 0u) {
            l->manual_tx_diag_cb(m->diag_seq, true, pitch, tx_ts, NULL, l->manual_tx_diag_ctx);
            l->manual_diag_sent = true;
        }
    }
    t->tx_frames++;
    t->last_ctl = ctl;
    t->motor_on = m->motor_on;
    t->v12_ima_mode = true;
    t->cmd_yaw_deg = yaw / 10.0;
    t->cmd_pitch_deg = pitch / 10.0;
    t->cmd_red_ma = 0u;
    t->cmd_ir_ma = (uint16_t)ir;
    t->cmd_red_on = red_on;
    t->cmd_ir_on = ir_on;
    return true;
}

static bool stop_frame(aa55_link *l,const double a[2]) {
    pthread_mutex_lock(&l->mu);
    l->tele.link_ok=false;
    if(l->options.web_dark) {
        l->dark_samples=0;
        if(l->armed) disarm_locked(l);
    }
    bool ok=send_locked(l,a,false,0);
    pthread_mutex_unlock(&l->mu);
    return ok;
}

/* Keep incomplete packets between reads, including unsolicited batteries
 * arriving after a reply. Never use a queued old status to arm a new tick. */
static int receive(aa55_link *l,sample *out) {
    uint8_t *buf=l->buf;
    ssize_t got=read(l->fd,buf+l->used,sizeof(l->buf)-l->used);
    if (got<0 && (errno==EINTR || errno==EAGAIN)) return 0;
    if (got<=0) return -1;
    l->used+=(size_t)got;
    int result=0;
    pthread_mutex_lock(&l->mu);
    dv_aa55_telemetry_t *t=&l->tele;
    while(l->used>=4) {
        bool status=buf[2]==129 && (buf[3]==4 || buf[3]==8 || buf[3]==16);
        bool battery=buf[2]==130 && buf[3]==4;
        size_t len=5u+buf[3],skip=1;
        if(buf[0]==170 && buf[1]==85 && (status||battery)) {
            if(l->used<len) break;
            if(crc(buf,(int)len-1)!=buf[len-1]) {
                t->rx_crc_errors++;
                result=-1;
            } else {
                skip=len;
                if (battery) {
                    t->rx_batt_frames++;
                    t->vbatt_mv=get16(buf+4);
                    t->soc_pct=buf[6];
                    t->batt_valid=buf[6]<=100;
                    l->batt_ts=mono();
                } else if (out && !l->queued && !result) {
                    const uint8_t plen = buf[3];
                    double y=angle(buf+4),p=angle(buf+6);
                    t->rx_status_frames++;
                    t->act_yaw_deg=y;
                    t->act_pitch_deg=p;
                    t->current_valid=(plen==8 || plen==16);
                    /* v1.3 (LEN=16) deleted RED channel and uses payload[5] (buf[9]) for legacy flags. */
                    t->act_red_ma=(plen==8) ? get16(buf+8) : 0;
                    t->act_ir_ma=t->current_valid ? get16(buf+10) : 0;
                    if (plen == 16) {
                        t->v13_homing_valid = true;
                        t->homing_state = buf[12];
                        t->status_flags = buf[13];
                        t->frame_ref_established = (buf[13] & 0x04u) != 0u;
                        t->home_epoch = buf[14];
                        t->encoder_sample_ts_ms = get32(buf + 16);
                    } else {
                        t->v13_homing_valid = false;
                        t->homing_state = 0u;
                        t->status_flags = (plen == 8) ? buf[9] : 0u;
                        t->frame_ref_established = false;
                        t->home_epoch = 0u;
                        t->encoder_sample_ts_ms = 0u;
                    }
                    if(l->options.web_dark) {
                        if(t->act_red_ma || t->act_ir_ma) t->dark_fault=true;
                        if(!t->current_valid || t->dark_fault || fabs(y)>80 || p<1 || p>42)
                            l->dark_samples=0;
                        else if(l->dark_samples<10) l->dark_samples++;
                    }
                    bool manual_ok = l->manual.active && mono() < l->manual_expire_us;
                    double y_lim = FEEDBACK_YAW_DEG;
                    double p_lim = 70.0;
                    (void)manual_ok;
                    if (fabs(y) > y_lim || fabs(p) > p_lim) result = -1;
                    else {
                        *out=(sample){mono(),{y,p}};
                        l->status_ts=out->ts;
                        {
                            const size_t cap = sizeof(l->att_hist) / sizeof(l->att_hist[0]);
                            l->att_hist[l->att_hist_head] = *out;
                            l->att_hist_head = (l->att_hist_head + 1u) % cap;
                            if (l->att_hist_count < cap) l->att_hist_count++;
                        }
                        if (l->options.voa_telemetry_history) {
                            l->rx_ring[l->rx_ring_head] = (dv_aa55_rx_sample_t){
                                .rx_ts_us = out->ts,
                                .has_encoder_sample_ts = (plen == 16),
                                .encoder_sample_ts_us = (plen == 16) ? ((uint64_t)t->encoder_sample_ts_ms * 1000u) : 0u,
                                .rx_seq = t->rx_status_frames,
                                .act_yaw_deg = y,
                                .act_pitch_deg = p,
                                .link_ok = true
                            };
                            l->rx_ring_head = (l->rx_ring_head + 1u) % DV_AA55_HIST_CAP;
                            if (l->rx_ring_count < DV_AA55_HIST_CAP) l->rx_ring_count++;
                        }
                        result=1;
                    }
                }
            }
        }
        l->queued=l->queued>skip ? l->queued-skip : 0;
        l->used-=skip;
        memmove(buf,buf+skip,l->used);
    }
    if (result) t->link_ok=result>0;
    pthread_mutex_unlock(&l->mu);
    return result;
}

static bool drain_unsolicited(aa55_link *l) {
    /* Bound the drain even if text floods the port. Partial batteries can
       cross a TX boundary, partial old replies must never qualify. */
    struct pollfd in={l->fd,POLLIN,0};
    for (int i=0;i<4;i++) {
        int rc=poll(&in,1,0);
        if (!rc) return true;
        if (rc<0 || receive(l,NULL)<0) return false;
    }
    return false;
}

static bool reply(aa55_link *l,sample *out,uint64_t deadline) {
    while(mono()<deadline) {
        struct pollfd in={l->fd,POLLIN,0};
        int ready=poll(&in,1,2);
        if(ready<0 && errno==EINTR) continue;
        if(ready<0 || (in.revents&(POLLERR|POLLHUP|POLLNVAL))) return false;
        if(!ready) continue;
        int rc=receive(l,out);
        if (rc) return rc>0;
    }
    pthread_mutex_lock(&l->mu);
    l->tele.tx_timeouts++;
    pthread_mutex_unlock(&l->mu);
    return false;
}

static double clip(double v,double limit) { return fmin(limit,fmax(-limit,v)); }

static void *pump(void *arg) {
    aa55_link *l=arg;
    sample history[12]={0},last={0},prev={0};
    unsigned count=0,clean=0,epoch=0,tx=0,rx=0,on=0;
    unsigned run=0,longest=0;
    int blocked[2]={0};
    const double lim_min[2]={-FOLLOW_YAW_DEG, 1.0};
    const double lim_max[2]={ FOLLOW_YAW_DEG, 60.0};
    const double limits[2]={FOLLOW_YAW_DEG, 60.0};
    double cmd[2]={0},speed[2]={0},locked_tgt[2]={0};
    bool moving[2]={false,false};
    uint64_t settle_until[2]={0,0};
    unsigned wake_cnt[2]={0,0};
    uint64_t tick=0;
    const int axes=l->options.yaw_only ? 1 : 2;
    bool active=false;
    for(;;) {
        pthread_mutex_lock(&l->mu);
        check_lease(l,mono());
        bool armed=l->armed;
        sample v=l->vision;
        /* Only project the motor input. Preserve both axes in vision telemetry. */
        if(l->options.yaw_only) v.angle[1]=0;
        bool assisted=l->assisted;
        bool quit=l->quit;
        unsigned reset=l->invalidations;
        pthread_mutex_unlock(&l->mu);
        if(quit) break;
        uint64_t now=mono();
        double dt=(now-tick)*1e-6;
        tick=now;
        bool ok=armed && count>=3 && now-last.ts<=100000 && dt<.07 &&
                v.ts && now>=v.ts && now-v.ts<=240000 && epoch==reset;
        epoch=reset;
        sample capture={0};
        for(unsigned j=0;j<12;j++)
            if(history[j].ts<=v.ts && history[j].ts>capture.ts) capture=history[j];
        ok=ok && capture.ts && v.ts-capture.ts<=80000;
        (void)assisted;
        /* Re-arming from measured position while the requested direction is
           still outward creates repeated start/stop pulses at a hard limit. */
        if(ok) for(int i=0;i<axes;i++) {
            double error=capture.angle[i]+l->sign[i]*v.angle[i]-last.angle[i];
            if(blocked[i] && (fabs(last.angle[i])<limits[i]-1. ||
                              error*blocked[i]<-.35)) blocked[i]=0;
            if(fabs(last.angle[i])>=limits[i]-.1 && last.angle[i]*error>0)
                blocked[i]=last.angle[i]>0?1:-1;
            if(blocked[i]) ok=false;
        }
        if(ok && v.ts!=prev.ts) {
            if(prev.ts && (v.ts<prev.ts || v.ts-prev.ts>200000 ||
               hypot(v.angle[0]-prev.angle[0],v.angle[1]-prev.angle[1])>12)) ok=false;
            if(ok) {prev=v; if(clean<3) clean++;}
        }
        if(!ok) {clean=0;prev=(sample){0};}
        bool enable=ok && clean>=(l->options.web_dark ? 3u : 1u);
        if(enable && active) {
            for(int i=0;i<axes;i++) {
                if(!moving[i]) {
                    /* Settled / Holding: freeze cmd. Only evaluate fresh stationary vision after settle_until. */
                    speed[i]=0;
                    if(now>=settle_until[i]) {
                        double err=capture.angle[i]+l->sign[i]*v.angle[i]-last.angle[i];
                        if(fabs(err)>2.0) {
                            /* Instant wake + latch absolute target inside mechanical travel. */
                            double tgt=last.angle[i]+0.95*err;
                            if(tgt<lim_min[i]) tgt=lim_min[i];
                            if(tgt>lim_max[i]) tgt=lim_max[i];
                            if(fabs(tgt-last.angle[i])>0.5) {
                                locked_tgt[i]=tgt;
                                moving[i]=true;
                            }
                            wake_cnt[i]=0;
                        } else {
                            wake_cnt[i]=0;
                        }
                    }
                } else {
                    /* Monotonic target extension: if user keeps moving in the same direction,
                     * smoothly extend locked_tgt on the fly without stopping (no 2-step lag),
                     * while ignoring opposite-direction blur bounce (no self-oscillation). */
                    double err=capture.angle[i]+l->sign[i]*v.angle[i]-last.angle[i];
                    double cand=last.angle[i]+0.95*err;
                    if(cand<lim_min[i]) cand=lim_min[i];
                    if(cand>lim_max[i]) cand=lim_max[i];
                    double dir=locked_tgt[i]-cmd[i];
                    if((dir>0 && cand>locked_tgt[i]+0.4) || (dir<0 && cand<locked_tgt[i]-0.4)) {
                        locked_tgt[i]+=0.5*(cand-locked_tgt[i]);
                    }
                    double rem=locked_tgt[i]-cmd[i];
                    if(fabs(rem)<0.25 && fabs(speed[i])<2.5) {
                        cmd[i]=locked_tgt[i];
                        speed[i]=0;
                        moving[i]=false;
                        settle_until[i]=now+UINT64_C(60000); /* 60ms settle for fresh frame */
                    } else {
                        double acc=i?180:250, limit=i?45:60;
                        double desired=clip(rem/dt, fmin(limit, sqrt(2*acc*fabs(rem))));
                        speed[i]+=clip(desired-speed[i], dt*acc);
                        cmd[i]+=speed[i]*dt;
                        if(i==0 && isfinite(cmd[i]) && fabs(cmd[i])>FOLLOW_YAW_DEG) {
                            cmd[i]=follow_yaw(cmd[i]);
                            speed[i]=0;
                        }
                        if(fabs(cmd[i])>limits[i]) blocked[i]=cmd[i]>0?1:-1;
                        if(!isfinite(cmd[i]) || blocked[i] ||
                           fabs(cmd[i]-last.angle[i])>12) enable=false;
                    }
                }
            }
        } else if(!enable && active && armed && !l->options.web_dark && count>=3 && (moving[0]||moving[1]) &&
                  !blocked[0] && !blocked[1]) {
            /* Keep finishing the latched move smoothly even if moving camera drops 1-2 frames. */
            enable=true;
            for(int i=0;i<axes;i++) {
                if(moving[i]) {
                    double rem=locked_tgt[i]-cmd[i];
                    if(fabs(rem)<0.25 && fabs(speed[i])<2.5) {
                        cmd[i]=locked_tgt[i];
                        speed[i]=0;
                        moving[i]=false;
                        settle_until[i]=now+UINT64_C(60000);
                    } else {
                        double acc=i?180:250, limit=i?45:60;
                        double desired=clip(rem/dt, fmin(limit, sqrt(2*acc*fabs(rem))));
                        speed[i]+=clip(desired-speed[i], dt*acc);
                        cmd[i]+=speed[i]*dt;
                        if(i==0 && isfinite(cmd[i]) && fabs(cmd[i])>FOLLOW_YAW_DEG) {
                            cmd[i]=follow_yaw(cmd[i]);
                            speed[i]=0;
                        }
                        if(fabs(cmd[i])>limits[i] || fabs(cmd[i]-last.angle[i])>12) enable=false;
                    }
                } else {
                    speed[i]=0;
                }
            }
        }
        if(!enable || !active) {
            memcpy(cmd,last.angle,sizeof(cmd));
            speed[0]=speed[1]=0;
            moving[0]=moving[1]=false;
            wake_cnt[0]=wake_cnt[1]=0;
            settle_until[0]=settle_until[1]=0;
        }
        if(!enable && active) {clean=0;prev=(sample){0};}
        if (!drain_unsolicited(l)) {
            enable=false;
            count=clean=0;
            prev=(sample){0};
            memset(history,0,sizeof(history));
        }
        pthread_mutex_lock(&l->mu);
        check_lease(l,mono());
        l->queued=l->used;
        bool manual_live = !l->quit && l->manual.active && mono() < l->manual_expire_us;
        if (l->manual.active && !manual_live) {
            if (l->manual_tx_diag_cb && l->manual.diag_seq > 0u && !l->manual_diag_sent) {
                const char *why = l->quit ? "shutdown_before_tx" : "watchdog_expired";
                l->manual_tx_diag_cb(l->manual.diag_seq, false, 0, mono(), why, l->manual_tx_diag_ctx);
            }
            memset(&l->manual, 0, sizeof(l->manual));
            l->manual_expire_us = 0;
            l->manual_diag_sent = false;
        }
        bool sent;
        if (manual_live) {
            active = false;
            enable = l->manual.motor_on;
            sent = send_manual_locked(l);
        } else {
            if(l->options.web_dark && enable && (cmd[1]<1 || cmd[1]>42 || fabs(cmd[0])>80))
                disarm_locked(l);
            if (!l->armed || l->quit || reset!=l->invalidations || mono()-l->status_ts>70000) enable=false;
            active=enable;
            /* AA55 has one shared START bit. Pitch must be disabled on STM32. */
            if(l->options.yaw_only) cmd[1]=last.angle[1];
            sent=send_locked(l,cmd,enable,v.ts);
        }
        pthread_mutex_unlock(&l->mu);
        if (!sent) break;
        tx++; on+=enable;
        run=enable?run+1:0;
        if(run>longest) longest=run;
        if(reply(l,&last,now+(l->options.web_dark ? 24000 : 60000))) {
            history[rx++%12]=last;
            if(count<3) count++;
        } else {
            count=clean=0; active=false; prev=(sample){0};
            memset(history,0,sizeof(history));
            /* In manual override mode, do not inject a spurious Motor-stop (Ctl=0)
             * frame on a transient 24 ms reply miss; the 2.5 s browser heartbeat
             * watchdog and explicit E-STOP govern manual stop. */
            if(!manual_live && !stop_frame(l,last.angle)) break;
        }
        if(tx%30==0)
            fprintf(stderr,"AA55 tx=%u replies=%u enabled=%u yaw=%.1f pitch=%.1f ok=%d clean=%u blk=%d,%d vage=%llu cap=%d\n",
                    tx,rx,on,last.angle[0],last.angle[1],ok?1:0,clean,blocked[0],blocked[1],
                    v.ts && now>=v.ts ? (unsigned long long)((now-v.ts)/1000) : 9999ULL,
                    capture.ts!=0);
        uint64_t end=mono();
        if(end<now+33333) {
            struct timespec delay={0,(long)((now+33333-end)*1000)};
            nanosleep(&delay,NULL);
        }
    }
    for(int i=0;i<3;i++) {
        (void)stop_frame(l,last.angle);
        struct timespec delay={0,4000000};
        nanosleep(&delay,NULL);
    }
    fprintf(stderr,"AA55 stopped tx=%u replies=%u enabled=%u longest=%u limits=%d,%d\n",
            tx,rx,on,longest,blocked[0],blocked[1]);
    return NULL;
}

aa55_link *aa55_start(const char *path,const char *signs) {
    return aa55_start_configured(path,signs,(aa55_options){0});
}

aa55_link *aa55_start_configured(const char *path,const char *signs,aa55_options options) {
    if (options.web_dark && (!signs || !options.v12 || options.yaw_only || options.red_ma ||
        options.ir_ma || options.red_ind || options.auto_dist_lut)) return NULL;
    if (options.yaw_only && (!options.v12 || !signs || options.red_ma || options.ir_ma ||
                             options.red_ind || options.auto_dist_lut)) return NULL;
    if (!path || options.red_ma<0 || options.ir_ma<0 ||
        ((options.red_ma || options.ir_ma || options.red_ind || options.auto_dist_lut) &&
         (!options.v12 || !signs)) ||
        (options.auto_dist_lut && (options.red_ma || options.ir_ma))) return NULL;
    if(signs && (strlen(signs)!=2 || strspn(signs,"+-")!=2)) return NULL;
    int fd=open(path,O_RDWR|O_NOCTTY|O_NONBLOCK|O_CLOEXEC);
    if(fd<0) return NULL;
    struct termios t;
    if(tcgetattr(fd,&t)<0) {perror("tcgetattr"); goto fail;}
#ifdef TIOCEXCL
    if(ioctl(fd,TIOCEXCL)<0) {perror("TIOCEXCL");goto fail;}
#endif
    t.c_iflag=IGNBRK|IGNPAR;
    t.c_oflag=t.c_lflag=0;
    t.c_cflag=CS8|CLOCAL|CREAD;
    t.c_cc[VMIN]=t.c_cc[VTIME]=0;
#ifdef __linux__
    /* Target libc rejects cfsetospeed(B115200). Use Linux baud bits and
       verify the actual kernel settings before sending a single byte. */
    const speed_t baud115200=0010002; /* Linux ARM UAPI, not literal 115200. */
    t.c_cflag |= baud115200;
#else
    if(cfsetospeed(&t,B115200) || cfsetispeed(&t,B115200)) goto fail;
#endif
    if(tcsetattr(fd,TCSANOW,&t)) {perror("tcsetattr");goto fail;}
    if(tcgetattr(fd,&t)) goto fail;
#ifdef __linux__
    if((t.c_cflag&CBAUD)!=baud115200) {errno=EINVAL;goto fail;}
#endif
    aa55_link *l=calloc(1,sizeof(*l));
    if(!l) goto fail;
    l->fd=fd;
    l->options=options;
    l->tele.enabled=true;
    l->tele.web_dark=options.web_dark;
    l->tele.control_epoch=(uint32_t)mono();
    l->tele.armed=signs!=NULL && !options.web_dark;
    l->tele.v12_ima_mode=options.v12;
    l->inhibit=LOCK_CUTOFF;
    if(signs) {
        l->armed=l->tele.armed;
        for(int i=0;i<2;i++) l->sign[i]=signs[i]=='+'?1:-1;
    }
    if(pthread_mutex_init(&l->mu,NULL)) {free(l);goto fail;}
    int rc=pthread_create(&l->thread,NULL,pump,l);
    if(rc) { errno=rc;perror("aa55 thread");
        pthread_mutex_destroy(&l->mu);free(l);goto fail;
    }
    return l;
fail:
    close(fd);return NULL;
}

/* A current stereo point can vote for P5 only if it was also measured in
   the same recent reference frame. Never feed estimates into NI25. */
static bool consensus(const aa55_link *l,const sample cur[15],sample *out,
                      const dv_view_landmarks_t *a,const dv_view_landmarks_t *b,
                      const nir25_calibration_t *cal) {
    if(!l->bridge.ts || out->ts<=l->bridge.ts || out->ts-l->bridge.ts>100000)
        return false;
    double vote[15][2];
    unsigned mask=0;
    for(int i=0;i<15;i++) {
        if(i>=9 && i<=12) continue; /* expression-dependent mouth and chin */
        if(!cur[i].ts || !l->reference[i].ts) continue;
        for(int j=0;j<2;j++)
            vote[i][j]=l->bridge.angle[j]+cur[i].angle[j]-l->reference[i].angle[j];
        mask|=1u<<i;
    }
    /* A brief loss of nasal depth is only bridged when the current 2D
       ridge motion in BOTH images agrees with independent stereo anchors. */
    for(int i=0;i<15;i++) if(mask&(1u<<i)) {
        unsigned agree=0;
        double x=0,y=0;
        for(int k=0;k<15;k++) if((mask&(1u<<k)) &&
            hypot(vote[k][0]-vote[i][0],vote[k][1]-vote[i][1])<.45) {
            agree|=1u<<k;
            x+=vote[k][0];y+=vote[k][1];
        }
        int n=__builtin_popcount(agree);
        if(n>=4 && (agree&15) && n*2>__builtin_popcount(mask) &&
           hypot(x/n-l->bridge.angle[0],y/n-l->bridge.angle[1])<2.) {
            if(!(agree&0x70) && (!(agree&0x6180) || !(agree&3) || !(agree&12)))
                continue;
            bool match=true;
            for(int j=0;j<2;j++) {
                const dv_view_landmarks_t *view=j?b:a;
                const double *K=j?cal->K1:cal->K0;
                double u=view->pts25_uv[5][0],v=view->pts25_uv[5][1];
                double dx=(u-l->bridge_uv[j][0])/K[0]*57.295779513;
                double dy=(l->bridge_uv[j][1]-v)/K[4]*57.295779513;
                if(!(u>0 && v>0 && u<view->image_w && v<view->image_h &&
                     view->pts25_conf[5]>=.6 && view->pts25_glare[5]>0 &&
                     hypot(dx-(x/n-l->bridge.angle[0]),dy-(y/n-l->bridge.angle[1]))<.35))
                    match=false;
            }
            if(!match) continue;
            out->angle[0]=x/n;out->angle[1]=y/n;
            return true;
        }
    }
    return false;
}

/* Camera framing only. Require both eyes and independent lower-face support
 * in the current pair. This never supplies a 3D nose or rearms the link. */
static bool face_frame(const sample cur[15], const dv_status_snapshot_t *s,
                       const dv_view_landmarks_t *a, const dv_view_landmarks_t *b,
                       sample *v) {
    for(int i=0;i<4;i++) if(!cur[i].ts) return false;
    if(!(cur[7].ts || cur[13].ts) || !(cur[8].ts || cur[14].ts)) return false;
    const double *l=s->nir25.points[1].xyz_cam0_mm, *r=s->nir25.points[3].xyz_cam0_mm;
    double span=hypot(hypot(l[0]-r[0],l[1]-r[1]),l[2]-r[2]);
    if(!(span>=60 && span<=125)) return false;
    for(int j=0;j<2;j++) {
        const dv_view_landmarks_t *d=j?b:a;
        const double *u=d->pts25_uv[1], *w=d->pts25_uv[3], *p=d->pts25_uv[5];
        double width=hypot(u[0]-w[0],u[1]-w[1]);
        if(!(width>20 && d->pts25_conf[5]>=.6 && d->pts25_glare[5]>0 &&
             p[0]>0 && p[0]<d->image_w && p[1]>0 && p[1]<d->image_h &&
             hypot(p[0]-(u[0]+w[0])*.5,p[1]-(u[1]+w[1])*.5)<.4*width)) return false;
    }
    *v=(sample){.ts=cur[0].ts};
    for(int j=0;j<2;j++) {
        double eyes=0;
        for(int i=0;i<4;i++) eyes+=cur[i].angle[j]*.25;
        double low=(cur[7].ts?cur[7]:cur[13]).angle[j]*.5+
                   (cur[8].ts?cur[8]:cur[14]).angle[j]*.5;
        v->angle[j]=.7*eyes+.3*low;
    }
    return true;
}

void aa55_observe(aa55_link *l,const dv_status_snapshot_t *s,
                  const dv_view_landmarks_t *a,const dv_view_landmarks_t *b,
                  const nir25_calibration_t *cal) {
    if(!l) return;
    sample v={0};
    bool assisted=false,prior_gate=false,framing=false;
    /* Single producer. Check both sensor clocks even if NI25 rejected this
       pair solely because its 80 ms illumination deadline expired. */
    bool timely=false;
    if(s && a && b) {
        uint64_t t0=a->timestamp_us,t1=b->timestamp_us;
        uint64_t first=t0<t1?t0:t1, last=t0<t1?t1:t0;
        uint64_t now=mono();
        timely=t0>l->camera_ts[0] && t1>l->camera_ts[1] && s->timestamp_us>l->eval_ts &&
               last<=s->timestamp_us && s->timestamp_us<=now && now-first<=180000 &&
               last-first<=20000 && (!(s->nir25.safety.cutoff_reasons &
               NIR25_CUTOFF_INVALID_TIMESTAMP) || s->timestamp_us-first>80000);
        if(t0<=now && t0>l->camera_ts[0]) l->camera_ts[0]=t0;
        if(t1<=now && t1>l->camera_ts[1]) l->camera_ts[1]=t1;
        if(s->timestamp_us<=now && s->timestamp_us>l->eval_ts) l->eval_ts=s->timestamp_us;
    }
    if(s && a && b && cal && a->face_ok && b->face_ok &&
       (s->track_state==DV_STATE_LOCKED || s->track_state==DV_STATE_SOFT_3D ||
        s->track_state==DV_STATE_ACQUIRING) &&
       s->nir25.safety.skull_common_count>=6 && s->sync_delta_ms>=0 && s->sync_delta_ms<=20 &&
       !(s->nir25.safety.cutoff_reasons & (NIR25_CUTOFF_INVALID_INPUT|NIR25_CUTOFF_NONFINITE_INPUT))) {
        int n=0;
        sample cur[15]={0};
        uint64_t ts=a->timestamp_us<b->timestamp_us?a->timestamp_us:b->timestamp_us;
        for(int i=0;i<15;i++) {
            if(s->nir25.points[i].source==NIR25_SOURCE_TRIANGULATED &&
               a->pts25_conf[i]>=.6 && b->pts25_conf[i]>=.6 &&
               a->pts25_glare[i]>0 && b->pts25_glare[i]>0) {
                const double *p=s->nir25.points[i].xyz_cam0_mm;
                /* Center-emitter normal frame: midpoint on the cam0-cam1 baseline. */
                double q[3];
                for(int j=0;j<3;j++)
                    q[j]=p[j]+0.5*(cal->R[j]*cal->T_mm[0]+cal->R[3+j]*cal->T_mm[1]+cal->R[6+j]*cal->T_mm[2]);
                if(isfinite(q[0]) && isfinite(q[1]) && q[2]>=250 && q[2]<=1000) {
                    cur[i]=(sample){ts,{atan2(q[0],q[2])*57.295779513,
                        atan2(-q[1],hypot(q[0],q[2]))*57.295779513}};
                    if(i==5) l->last_z_mm=q[2];
                    if(i>=4 && i<=6) n++;
                }
            }
        }
        prior_gate=n>=2 && s->track_state!=DV_STATE_ACQUIRING &&
                   !(s->nir25.safety.cutoff_reasons & NIR25_CUTOFF_INVALID_TIMESTAMP);
        if(!timely) {
            v.ts=0;
        } else if(n>=2 && cur[5].ts) {
            v=cur[5];
            l->bridge=v;
            memcpy(l->reference,cur,sizeof(cur));
            memcpy(l->bridge_uv[0],a->pts25_uv[5],sizeof(l->bridge_uv[0]));
            memcpy(l->bridge_uv[1],b->pts25_uv[5],sizeof(l->bridge_uv[1]));
        } else {
            v.ts=ts;
            if(!consensus(l,cur,&v,a,b,cal)) v=n>=2?cur[4]:(sample){0};
            else assisted=n<2;
            if(!v.ts && face_frame(cur,s,a,b,&v)) assisted=framing=true;
        }
    }
    /* MONO_GUIDE: if strictly one camera sees the face (wide vs narrow FOV edge),
     * back-project anchor to last stereo depth (or 500mm) into center-emitter frame.
     * Strictly motion-only (assisted=true forces laser inhibit). */
    if(!v.ts && s && a && b && cal && (a->face_ok != b->face_ok) &&
       !(s->nir25.safety.cutoff_reasons & (NIR25_CUTOFF_INVALID_INPUT|NIR25_CUTOFF_NONFINITE_INPUT))) {
        bool use0 = a->face_ok;
        const dv_view_landmarks_t *vw = use0 ? a : b;
        uint64_t now = mono();
        if (vw->timestamp_us > 0 && vw->timestamp_us <= now && now - vw->timestamp_us <= 180000) {
            int idx = (vw->pts25_conf[5] >= 0.5) ? 5 : (vw->pts25_conf[4] >= 0.5 ? 4 : -1);
            if (idx >= 0) {
                double z = (l->last_z_mm >= 300.0 && l->last_z_mm <= 900.0) ? l->last_z_mm : 500.0;
                const double *K = use0 ? cal->K0 : cal->K1;
                double fx = K[0], fy = K[4], cx = K[2], cy = K[5];
                if (fx > 10.0 && fy > 10.0) {
                    double pc[3] = {(vw->pts25_uv[idx][0] - cx) * z / fx,
                                    (vw->pts25_uv[idx][1] - cy) * z / fy, z};
                    double p0[3];
                    if (use0) {
                        p0[0] = pc[0]; p0[1] = pc[1]; p0[2] = pc[2];
                    } else {
                        double d[3] = {pc[0] - cal->T_mm[0], pc[1] - cal->T_mm[1], pc[2] - cal->T_mm[2]};
                        for (int j = 0; j < 3; j++)
                            p0[j] = cal->R[j]*d[0] + cal->R[3+j]*d[1] + cal->R[6+j]*d[2];
                    }
                    double q[3];
                    for (int j = 0; j < 3; j++)
                        q[j] = p0[j] + 0.5*(cal->R[j]*cal->T_mm[0] + cal->R[3+j]*cal->T_mm[1] + cal->R[6+j]*cal->T_mm[2]);
                    if (isfinite(q[0]) && isfinite(q[1]) && q[2] >= 250.0 && q[2] <= 1000.0) {
                        v = (sample){vw->timestamp_us, {atan2(q[0], q[2]) * 57.295779513,
                                                        atan2(-q[1], hypot(q[0], q[2])) * 57.295779513}};
                        assisted = true;
                    }
                }
            }
        }
    }
    if(l->options.web_dark && (!timely || !prior_gate || assisted)) v.ts=0;
    if(!v.ts) l->bridge.ts=0;
    pthread_mutex_lock(&l->mu);
    if(!v.ts) l->invalidations++;
    l->safe_ts=l->pending && !assisted && !l->inhibit ? v.ts : 0;
    l->pending=false;
    if (!l->safe_ts) l->settled=0;
    l->vision=v;
    l->assisted=assisted;
    if(l->options.web_dark && l->armed && !v.ts) disarm_locked(l);
    pthread_mutex_unlock(&l->mu);
    if(s && getenv("DV_PROFILE_FRAMES")) {
        unsigned mask=0;
        for(int i=0;i<19;i++)
            if(s->nir25.points[i].source==NIR25_SOURCE_TRIANGULATED) mask|=1u<<i;
        printf("DVOBS %d %d %u %.3f %u %u %.2f %.2f %.2f %.2f %.2f %d %d\n",
               a->face_ok && b->face_ok,s->track_state,s->nir25.safety.skull_common_count,
               s->sync_delta_ms,mask,s->nir25.safety.cutoff_reasons,
               s->nir25.points[4].xyz_cam0_mm[2],s->nir25.points[5].xyz_cam0_mm[2],
               s->nir25.points[6].xyz_cam0_mm[2],v.angle[0],v.angle[1],prior_gate,framing?3:assisted?2:v.ts!=0);
    }
}

void aa55_stop(aa55_link *l) {
    if(!l) return;
    pthread_mutex_lock(&l->mu);
    l->quit=true;
    memset(&l->light_manual, 0, sizeof(l->light_manual));
    l->light_expire_us = 0;
    l->tele.light_manual_active = false;
    pthread_mutex_unlock(&l->mu);
    pthread_join(l->thread,NULL);
    pthread_mutex_destroy(&l->mu);
    /* Discard any unread RX noise while preserving queued safety stop frames. */
    (void)tcflush(l->fd, TCIFLUSH);
    close(l->fd);free(l);
}
