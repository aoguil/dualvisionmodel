#ifndef NIR25_CONTRACT_H
#define NIR25_CONTRACT_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NIR25_CONTRACT_VERSION 1u
#define NIR25_POINT_COUNT 25u
#define NIR25_SKULL_COUNT 19u
#define NIR25_NECK_COUNT 6u

#define NIR25_MIN_SKULL_COMMON_POINTS 4u
#define NIR25_MAX_REPROJ_RMSE_PX 4.0
#define NIR25_MAX_INCIDENCE_DEG 35.0
#define NIR25_EYE_BASE_RADIUS_MM 15.0
#define NIR25_EYE_RECESS_DEPTH_MM 13.0
#define NIR25_DEFAULT_SPOT_REFF_MM 25.0
#define NIR25_NARROW_SPOT_REFF_MM 15.0
#define NIR25_GEOMETRY_EPS 1.0e-6
#define NIR25_MAX_TIMESTAMP_US UINT64_C(9007199254740991)

#define NIR25_WIRE_MAGIC "NI25"
#define NIR25_WIRE_HEADER_BYTES 20u
#define NIR25_WIRE_INPUT_BYTES 1753u
#define NIR25_WIRE_RESULT_BYTES 764u

/* Anatomical sides refer to the subject. Array positions use these indices. */
enum nir25_landmark_index {
    NIR25_P0_LEFT_INNER_CANTHUS = 0,
    NIR25_P1_LEFT_OUTER_CANTHUS = 1,
    NIR25_P2_RIGHT_INNER_CANTHUS = 2,
    NIR25_P3_RIGHT_OUTER_CANTHUS = 3,
    NIR25_P4_NASION = 4,
    NIR25_P5_NASAL_BRIDGE_MIDPOINT = 5,
    NIR25_P6_NOSE_TIP = 6,
    NIR25_P7_LEFT_ALAR_OUTER_EDGE = 7,
    NIR25_P8_RIGHT_ALAR_OUTER_EDGE = 8,
    NIR25_P9_LEFT_MOUTH_CORNER = 9,
    NIR25_P10_RIGHT_MOUTH_CORNER = 10,
    NIR25_P11_UPPER_LIP_MIDPOINT = 11,
    NIR25_P12_CHIN_TIP = 12,
    NIR25_P13_LEFT_ZYGOMATIC_PROMINENCE = 13,
    NIR25_P14_RIGHT_ZYGOMATIC_PROMINENCE = 14,
    NIR25_P15_LEFT_TRAGUS = 15,
    NIR25_P16_LEFT_UPPER_HELIX = 16,
    NIR25_P17_RIGHT_TRAGUS = 17,
    NIR25_P18_RIGHT_UPPER_HELIX = 18,
    NIR25_P19_STERNAL_NOTCH = 19,
    NIR25_P20_ANTERIOR_NECK_MIDPOINT = 20,
    NIR25_P21_LEFT_UPPER_LATERAL_NECK = 21,
    NIR25_P22_RIGHT_UPPER_LATERAL_NECK = 22,
    NIR25_P23_LEFT_NECK_SHOULDER_JUNCTION = 23,
    NIR25_P24_RIGHT_NECK_SHOULDER_JUNCTION = 24
};

/* Initializers for uint8_t arrays in either C99 or C++17. */
#define NIR25_SKULL_INDICES { \
    NIR25_P0_LEFT_INNER_CANTHUS, NIR25_P1_LEFT_OUTER_CANTHUS, \
    NIR25_P2_RIGHT_INNER_CANTHUS, NIR25_P3_RIGHT_OUTER_CANTHUS, \
    NIR25_P4_NASION, NIR25_P5_NASAL_BRIDGE_MIDPOINT, NIR25_P6_NOSE_TIP, \
    NIR25_P7_LEFT_ALAR_OUTER_EDGE, NIR25_P8_RIGHT_ALAR_OUTER_EDGE, \
    NIR25_P9_LEFT_MOUTH_CORNER, NIR25_P10_RIGHT_MOUTH_CORNER, \
    NIR25_P11_UPPER_LIP_MIDPOINT, NIR25_P12_CHIN_TIP, \
    NIR25_P13_LEFT_ZYGOMATIC_PROMINENCE, NIR25_P14_RIGHT_ZYGOMATIC_PROMINENCE, \
    NIR25_P15_LEFT_TRAGUS, NIR25_P16_LEFT_UPPER_HELIX, \
    NIR25_P17_RIGHT_TRAGUS, NIR25_P18_RIGHT_UPPER_HELIX \
}
#define NIR25_NECK_INDICES { \
    NIR25_P19_STERNAL_NOTCH, NIR25_P20_ANTERIOR_NECK_MIDPOINT, \
    NIR25_P21_LEFT_UPPER_LATERAL_NECK, NIR25_P22_RIGHT_UPPER_LATERAL_NECK, \
    NIR25_P23_LEFT_NECK_SHOULDER_JUNCTION, NIR25_P24_RIGHT_NECK_SHOULDER_JUNCTION \
}

enum nir25_target_id {
    NIR25_TARGET_NONE = 0,
    NIR25_TARGET_NASOLABIAL_LEFT = 1,
    NIR25_TARGET_NASOLABIAL_RIGHT = 2,
    NIR25_TARGET_MOUTH_CORNER_LEFT = 3,
    NIR25_TARGET_MOUTH_CORNER_RIGHT = 4,
    NIR25_TARGET_EAR_LEFT = 5,
    NIR25_TARGET_EAR_RIGHT = 6,
    NIR25_TARGET_NECK_FRONT = 7,
    NIR25_TARGET_NECK_LEFT = 8,
    NIR25_TARGET_NECK_RIGHT = 9
};

enum nir25_point_source {
    NIR25_SOURCE_MISSING = 0,
    NIR25_SOURCE_TRIANGULATED = 1,
    NIR25_SOURCE_TEMPLATE_FILLED = 2
};

enum nir25_cutoff_reason {
    NIR25_CUTOFF_NONE = 0,
    NIR25_CUTOFF_EYE_SPHERE_INTRUSION = 1u << 0,
    NIR25_CUTOFF_TOO_FEW_SKULL_POINTS = 1u << 1,
    NIR25_CUTOFF_REPROJ_RMSE_TOO_HIGH = 1u << 2,
    NIR25_CUTOFF_NONFINITE_INPUT = 1u << 3,
    NIR25_CUTOFF_INVALID_CALIBRATION = 1u << 4,
    NIR25_CUTOFF_INVALID_TIMESTAMP = 1u << 5,
    NIR25_CUTOFF_INVALID_INPUT = 1u << 6,
    NIR25_CUTOFF_INVALID_SKULL_FIT = 1u << 7,
    NIR25_CUTOFF_TARGET_UNAVAILABLE = 1u << 8,
    NIR25_CUTOFF_INCIDENCE_TOO_LARGE = 1u << 9
};

enum nir25_guidance_flag {
    NIR25_GUIDANCE_NONE = 0,
    NIR25_GUIDANCE_TURN_HEAD = 1u << 0,
    NIR25_GUIDANCE_PROFILE_MODEL_EYE = 1u << 1
};

enum nir25_message_kind {
    NIR25_FRAME_INPUT = 1,
    NIR25_FRAME_RESULT = 2
};

/* Native types. Encode each member explicitly for NI25 v1 wire records. */
typedef struct nir25_observation_2d {
    double u_px;
    double v_px;
    double confidence;
    double glare_weight;
} nir25_observation_2d_t;

typedef struct nir25_view_observation {
    uint64_t timestamp_us;
    uint32_t width_px;
    uint32_t height_px;
    nir25_observation_2d_t points[NIR25_POINT_COUNT];
} nir25_view_observation_t;

typedef struct nir25_gate_input {
    uint64_t eval_timestamp_us;
    uint64_t max_pair_skew_us;
    uint64_t max_frame_age_us;
    double min_confidence;
    double spot_reff_mm;
    double head_speed_mm_s;
    double post_eval_delay_s;
    double eyelid_clearance_mm;
    double beam_origin_cam0_mm[3];
    double beam_direction_cam0[3];
} nir25_gate_input_t;

typedef struct nir25_frame_input {
    uint32_t frame_id;
    uint32_t calibration_crc32; /* DVSC v1 payload CRC-32 */
    uint8_t target_id; /* nir25_target_id */
    nir25_view_observation_t cam0;
    nir25_view_observation_t cam1;
    nir25_gate_input_t gate;
} nir25_frame_input_t;

typedef struct nir25_solved_point {
    double xyz_cam0_mm[3];
    uint8_t source; /* nir25_point_source */
} nir25_solved_point_t;

typedef struct nir25_target_geometry {
    bool valid;
    double center_cam0_mm[3];
    double normal_cam0[3];
} nir25_target_geometry_t;

typedef struct nir25_safety_result {
    bool cutoff_laser;
    uint32_t cutoff_reasons; /* nir25_cutoff_reason mask */
    uint32_t guidance_flags; /* nir25_guidance_flag mask */
    uint8_t skull_common_count;
    bool reproj_valid;
    double reproj_rmse_px;
    bool eye_spheres_valid;
    double left_eye_center_cam0_mm[3];
    double right_eye_center_cam0_mm[3];
    double eye_safe_radius_mm;
    bool incidence_valid;
    double incidence_deg;
} nir25_safety_result_t;

typedef struct nir25_frame_result {
    uint32_t frame_id;
    uint8_t target_id; /* nir25_target_id */
    nir25_solved_point_t points[NIR25_POINT_COUNT];
    nir25_target_geometry_t target;
    nir25_safety_result_t safety;
} nir25_frame_result_t;

#ifdef __cplusplus
}
#endif

#endif /* NIR25_CONTRACT_H */
