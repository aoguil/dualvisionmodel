#ifndef DV_HTTP_SERVER_H
#define DV_HTTP_SERVER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "dv_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dv_http_server dv_http_server_t;

typedef void (*dv_target_change_fn)(uint8_t target_id, void *user_ctx);

typedef struct dv_http_cfg {
    char bind_host[64];               /* e.g. "0.0.0.0" or "127.0.0.1" */
    int port;                         /* e.g. 8765 (0 = ephemeral port for unit tests) */
    dv_target_change_fn on_target_change;
    void *user_ctx;
} dv_http_cfg_t;

/* Starts lightweight background POSIX socket HTTP server.
 * Endpoints:
 *   GET  /                  -> standalone thin HTML/JS UI (no 4K skin microscope)
 *   GET  /api/status        -> latest JSON snapshot (25-pt, safety, eye spheres, timing)
 *   POST /api/target        -> {"target_id": 1..9}
 *   GET  /api/preview/cam0  -> on-demand BMP/PPM/JPEG preview frame
 *   GET  /api/preview/cam1  -> on-demand BMP/PPM/JPEG preview frame
 */
dv_http_server_t *dv_http_start(const dv_http_cfg_t *cfg);
int dv_http_bound_port(const dv_http_server_t *srv);

/* Returns true if any browser requested preview within the last ~2 seconds.
 * When false, main loop skips preview demosaic completely (0 ms idle cost).
 */
bool dv_http_preview_requested(const dv_http_server_t *srv, uint64_t now_us);

void dv_http_publish_status(dv_http_server_t *srv, const dv_status_snapshot_t *snap);
void dv_http_publish_preview_rgb(dv_http_server_t *srv,
                                 int cam_idx,
                                 const uint8_t *rgb,
                                 int width,
                                 int height,
                                 uint64_t seq);

void dv_http_stop(dv_http_server_t *srv);

#ifdef __cplusplus
}
#endif

#endif /* DV_HTTP_SERVER_H */
