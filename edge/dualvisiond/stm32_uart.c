#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include "tracker_core.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <termios.h>
#include <unistd.h>
#ifdef __linux__
#include <signal.h>
#include <sys/stat.h>
#endif
#ifdef __APPLE__
#include <IOKit/serial/ioss.h>
#include <sys/ioctl.h>
#endif

struct dv_stm32_uart {
    int fd;
#ifdef __linux__
    bool fifo;
#endif
};

static int configure_tty(int fd, int baud)
{
    struct termios tty;
    speed_t speed = B115200;
    bool custom = false;
    switch (baud) {
    case 115200:
        break;
    case 460800:
#ifdef B460800
        speed = B460800;
#else
        custom = true;
#endif
        break;
    case 921600:
#ifdef B921600
        speed = B921600;
#else
        custom = true;
#endif
        break;
    default:
        errno = EINVAL;
        return -1;
    }
#ifndef __APPLE__
    if (custom) {
        errno = EINVAL;
        return -1;
    }
#endif
    if (tcgetattr(fd, &tty) < 0)
        return -1;
    tty.c_iflag = 0;
    tty.c_oflag = 0;
    tty.c_lflag = 0;
    tty.c_cflag = CS8 | CLOCAL | CREAD;
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;
    if (cfsetispeed(&tty, speed) < 0 || cfsetospeed(&tty, speed) < 0 ||
        tcsetattr(fd, TCSANOW, &tty) < 0)
        return -1;
#ifdef __APPLE__
    if (custom) {
        speed_t requested = (speed_t)baud;
        return ioctl(fd, IOSSIOSPEED, &requested);
    }
#endif
    return 0;
}

dv_stm32_uart_t *dv_stm32_open(const char *path, int baud)
{
    if (!path || (baud != 115200 && baud != 460800 && baud != 921600)) {
        errno = EINVAL;
        return NULL;
    }
    int fd = open(path, O_WRONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0)
        return NULL;
#ifdef F_SETNOSIGPIPE
    if (fcntl(fd, F_SETNOSIGPIPE, 1) < 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }
#endif
    if (isatty(fd) && configure_tty(fd, baud) < 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }
    dv_stm32_uart_t *u = malloc(sizeof(*u));
    if (!u) {
        int saved = errno;
        close(fd);
        errno = saved;
        return NULL;
    }
    u->fd = fd;
#ifdef __linux__
    struct stat st;
    u->fifo = fstat(fd, &st) == 0 && S_ISFIFO(st.st_mode);
#endif
    return u;
}

static ssize_t write_bytes(dv_stm32_uart_t *u, const uint8_t *bytes, size_t size)
{
#ifdef __linux__
    if (u->fifo) {
        /* Linux signal masks are thread-local. Consume only a new SIGPIPE
         * from this write, leaving an already pending signal untouched. */
        sigset_t pipe_set, previous, pending;
        sigemptyset(&pipe_set);
        sigaddset(&pipe_set, SIGPIPE);
        if (sigprocmask(SIG_BLOCK, &pipe_set, &previous) < 0)
            return -1;
        bool was_pending = sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1;
        ssize_t n = write(u->fd, bytes, size);
        int saved = errno;
        if (n < 0 && saved == EPIPE && !was_pending) {
            const struct timespec immediate = {0, 0};
            while (sigtimedwait(&pipe_set, NULL, &immediate) < 0 && errno == EINTR)
                ;
        }
        sigprocmask(SIG_SETMASK, &previous, NULL);
        errno = saved;
        return n;
    }
#endif
    return write(u->fd, bytes, size);
}

int dv_stm32_send_gb01(dv_stm32_uart_t *u, const uint8_t frame[GB01_FRAME_BYTES])
{
    if (!u || !frame) {
        errno = EINVAL;
        return -1;
    }
    size_t sent = 0;
    while (sent < GB01_FRAME_BYTES) {
        ssize_t n = write_bytes(u, frame + sent, GB01_FRAME_BYTES - sent);
        if (n < 0 && errno == EINTR)
            continue;
        /* Never queue a partial command for a later frame after backpressure. */
        if (n <= 0) {
            if (!n)
                errno = EIO;
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

void dv_stm32_close(dv_stm32_uart_t *u)
{
    if (u) {
        close(u->fd);
        free(u);
    }
}
