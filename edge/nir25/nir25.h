#ifndef NIR25_H
#define NIR25_H

#include <stddef.h>
#include "nir25_contract.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NIR25_DVSC_BYTES 420u
#define NIR25_INPUT_RECORD_BYTES (NIR25_WIRE_HEADER_BYTES + NIR25_WIRE_INPUT_BYTES)
#define NIR25_RESULT_RECORD_BYTES (NIR25_WIRE_HEADER_BYTES + NIR25_WIRE_RESULT_BYTES)

typedef struct nir25_calibration {
    uint32_t w0, h0, w1, h1, crc32;
    double K0[9], dist0[5], K1[9], dist1[5], R[9], T_mm[3], F[9];
} nir25_calibration_t;

typedef void (*nir25_cutoff_fn)(bool cutoff_laser, uint32_t cutoff_reasons,
                                uint32_t frame_id, void *user_ctx);

/* Use the API to mutate state. One state per serial session. */
typedef struct nir25_session {
    nir25_calibration_t calibration;
    bool calibrated, beam_verified, have_timestamp;
    double max_epipolar_px, min_ray_sine;
    uint32_t frame_id;
    uint64_t times[3];
    nir25_cutoff_fn cutoff;
    void *user_ctx;
    double skull_template_mm[NIR25_SKULL_COUNT][3];
    bool personal_template_loaded;
} nir25_session_t;

struct vec3;
/* Internal stereo projection derivative with respect to camera-0 coordinates. */
bool nir25_project_jac(const nir25_calibration_t *c, unsigned view, struct vec3 p_cam0,
                       double uv[2], double d_uv_d_pcam0[2][3]);

uint32_t nir25_crc32(const uint8_t *data, size_t size);
bool nir25_calibration_validate(const nir25_calibration_t *calibration);
bool nir25_calibration_decode(const uint8_t *data, size_t size, nir25_calibration_t *out);
bool nir25_calibration_load(const char *path, nir25_calibration_t *out);

void nir25_init(nir25_session_t *session, nir25_cutoff_fn cutoff, void *user_ctx);
/* Copy a personal skull in local millimeters between evaluations. The outer
 * eye-corner span must be 50–130 mm. Rejection leaves the session intact. */
bool nir25_session_set_template(nir25_session_t *session,
                                 const double points_mm[NIR25_SKULL_COUNT][3]);
void nir25_reset(nir25_session_t *session);
/* Reconfiguration resets timestamps and requests cutoff. For in-memory
 * calibrations the caller supplies the verified DVSC payload CRC and attests
 * with beam_verified that the beam pose is calibrated to this session. Set
 * the DLT tolerances using calibration validation data. */
bool nir25_configure(nir25_session_t *session, const nir25_calibration_t *calibration,
                     bool beam_verified, double max_epipolar_px, double min_ray_angle_deg);
/* Call on disconnect, loss of freshness, or transport failure. Use 0 when
 * the frame ID is unavailable. The stream watermark is preserved. */
void nir25_fault(nir25_session_t *session, uint32_t reasons, uint32_t frame_id);
/* The callback observes each completed decision. An enable still requires
 * the caller's live freshness check, alignment, and hardware interlocks. */
void nir25_evaluate(nir25_session_t *session, const nir25_frame_input_t *input,
                    nir25_frame_result_t *result);

/* Stream readers can reject incompatible headers before reading the payload. */
bool nir25_input_header_valid(const uint8_t *header, size_t size);
bool nir25_decode_input(const uint8_t *record, size_t size, nir25_frame_input_t *out);
void nir25_encode_result(const nir25_frame_result_t *result,
                         uint8_t record[NIR25_RESULT_RECORD_BYTES]);
/* Invalid records immediately request cutoff. No output record is emitted
 * when the input header/CRC cannot authenticate its frame ID. */
bool nir25_evaluate_record(nir25_session_t *session, const uint8_t *record, size_t size,
                           uint8_t result[NIR25_RESULT_RECORD_BYTES]);

#ifdef __cplusplus
}
#endif

#endif
