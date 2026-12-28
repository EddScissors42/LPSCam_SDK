/*
 * LPSCam SDK — Public Native C API (LPSCam.dll)
 *
 * Official native runtime interface for the PlayStation 4 Camera on Windows
 * (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713). Zero Kinect20.dll emulation.
 *
 * API v1: Stereo YUY2 / BGR24 video capture, LED & mode control
 * API v2: On-demand ONNX Runtime Body Tracking (33 landmarks + 320x240 silhouette)
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef LPSCAM_H
#define LPSCAM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(LPSCAM_BUILDING_DLL)
    #define LPSCAM_API __declspec(dllexport)
  #else
    #define LPSCAM_API __declspec(dllimport)
  #endif
  #define LPSCAM_CALL __cdecl
#else
  #define LPSCAM_API
  #define LPSCAM_CALL
#endif

#define LPSCAM_API_VERSION 2u

#define LPSCAM_MAX_WIDTH          1280u
#define LPSCAM_MAX_HEIGHT         800u
#define LPSCAM_MAX_EYE_YUY2_BYTES (LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 2u)

#define LPSCAM_MAX_BODIES         4u
#define LPSCAM_LANDMARK_COUNT     33u
#define LPSCAM_MASK_WIDTH         320u
#define LPSCAM_MASK_HEIGHT        240u
#define LPSCAM_MASK_BYTES         (LPSCAM_MASK_WIDTH * LPSCAM_MASK_HEIGHT)

typedef struct LPSCamClientOpaque* LPSCamHandle;

typedef enum LPSCamStatus {
    LPSCAM_OK              =  0,
    LPSCAM_ERR_INVALID_ARG = -1,
    LPSCAM_ERR_NO_SERVICE  = -2,
    LPSCAM_ERR_NO_DEVICE   = -3,
    LPSCAM_ERR_NO_FRAME    = -4,
    LPSCAM_ERR_BUSY        = -5,
    LPSCAM_ERR_UNSUPPORTED = -6,
    LPSCAM_ERR_INTERNAL    = -7
} LPSCamStatus;

typedef enum LPSCamDeviceState {
    LPSCAM_STATE_DISCONNECTED   = 0,
    LPSCAM_STATE_DRIVER_MISSING = 1,
    LPSCAM_STATE_BOOTLOADER     = 2,
    LPSCAM_STATE_READY          = 3,
    LPSCAM_STATE_STREAMING      = 4
} LPSCamDeviceState;

/*
 * Eye names follow the PS4 Camera labels, not stereo-geometry convention. For stereo the
 * RIGHT plane is the geometric LEFT camera of the pair (the scene appears ~d px further right
 * in it). Disparity d = u_right - u_left >= 0; depth Z = f * B / d.
 */
typedef enum LPSCamEye {
    LPSCAM_EYE_RIGHT    = 0,
    LPSCAM_EYE_LEFT     = 1,
    LPSCAM_EYE_BOTH_SBS = 2
} LPSCamEye;

typedef enum LPSCamBodyProvider {
    LPSCAM_PROVIDER_NONE      = 0,
    LPSCAM_PROVIDER_CPU       = 1,
    LPSCAM_PROVIDER_DIRECTML  = 2,
    LPSCAM_PROVIDER_SYNTHETIC = 3
} LPSCamBodyProvider;

typedef enum LPSCamDepthSource {
    LPSCAM_DEPTH_NONE      = 0,
    LPSCAM_DEPTH_MONOCULAR = 1,
    LPSCAM_DEPTH_STEREO    = 2
} LPSCamDepthSource;

typedef struct LPSCamOpenConfig {
    uint32_t struct_size; /* Must be sizeof(LPSCamOpenConfig) */
    uint32_t width;       /* 1280, 640, or 320 (0 = default 1280) */
    uint32_t height;      /* 800, 400, or 192  (0 = default 800)  */
    uint32_t fps;         /* 60, 30, 120, etc. (0 = default 60)   */
    uint32_t flags;       /* Reserved (must be 0)                 */
} LPSCamOpenConfig;

typedef struct LPSCamDeviceStatus {
    uint32_t struct_size;      /* Must be sizeof(LPSCamDeviceStatus) */
    uint32_t service_running;  /* 1 if LPSCamService is reachable    */
    uint32_t device_connected; /* 1 if PS4 Camera hardware present   */
    uint32_t device_state;     /* LPSCamDeviceState                  */
    uint32_t active_clients;   /* Connected streaming clients        */
    uint32_t width;            /* Active eye width                   */
    uint32_t height;           /* Active eye height                  */
    uint32_t fps;              /* Active target FPS                  */
    uint32_t led_on;           /* 1 if front camera LED is lit       */
    uint64_t frame_seq;        /* Latest published video sequence    */
} LPSCamDeviceStatus;

typedef struct LPSCamFrameMeta {
    uint32_t struct_size;  /* Must be sizeof(LPSCamFrameMeta) */
    uint32_t width;        /* Width of the returned image     */
    uint32_t height;       /* Height of the returned image    */
    uint32_t stride_bytes; /* Row stride in bytes             */
    uint32_t fps;          /* Stream FPS                      */
    uint32_t uvc_pts;      /* OV580 hardware UVC PTS          */
    uint32_t flags;        /* Frame flags                     */
    uint64_t seq;          /* Monotonic frame sequence number */
    uint64_t timestamp_us; /* Monotonic timestamp (us)        */
} LPSCamFrameMeta;

#pragma pack(push, 1)

typedef struct LPSCamLandmark {
    float x;          /* Normalized image X [0.0..1.0] in source camera eye */
    float y;          /* Normalized image Y [0.0..1.0] in source camera eye */
    float z;          /* Relative depth (negative = closer to camera)       */
    float visibility; /* [0.0..1.0]                                         */
    float presence;   /* [0.0..1.0]                                         */
} LPSCamLandmark;     /* 20 bytes */

typedef struct LPSCamWorldPoint {
    float x; /* Metric world X (meters, hip-centered) */
    float y; /* Metric world Y (meters, +Y up)        */
    float z; /* Metric world Z (meters, +Z away)      */
} LPSCamWorldPoint; /* 12 bytes */

typedef struct LPSCamBodySlot {
    uint32_t         tracked;         /* 1 if slot holds a tracked body   */
    uint32_t         body_id;         /* Tracking ID, +1 per acquisition  */
    uint32_t         depth_source;    /* LPSCamDepthSource                */
    uint32_t         reserved0;
    float            presence_score;  /* Overall pose confidence [0..1]   */
    float            center_x_m;      /* Estimated horizontal pos (m)     */
    float            center_y_m;      /* Estimated vertical pos (m)       */
    float            depth_m;         /* Estimated distance to camera (m) */
    float            bbox[4];         /* [x_min, y_min, x_max, y_max]     */
    float            energy_raw;      /* Raw per-frame body motion energy */
    float            energy_norm;     /* Normalized motion energy [0..1]  */
    LPSCamLandmark   landmarks[LPSCAM_LANDMARK_COUNT];
    LPSCamWorldPoint world_landmarks[LPSCAM_LANDMARK_COUNT];
} LPSCamBodySlot; /* 1112 bytes */

#pragma pack(pop)

/*
 * Multi-body semantics (LPSCamService, no layout change, API v2):
 *   - bodies[i] is slot i. LPSCamService tracks up to LPSCAM_MAX_BODIES bodies (internal phase limit: 2 at
 *     once for now; without the person detector model it tracks one body in slot 0).
 *   - Slots are stable: a body keeps its slot until it is lost (coasting expired) or released as a duplicate.
 *     A body that returns within 15 s and matches its torso signature gets its old slot back, otherwise it
 *     takes the lowest free slot. Untracked slots are all zeroes.
 *   - body_id is a tracking id, not a slot index: it increases by 1 on every acquisition (also when one
 *     body is lost and re-acquired), so it can exceed 4.
 *   - tracked_mask bit i == bodies[i].tracked.
 *   - inference_ms is the sum of every ONNX run of that frame (one landmark run per tracked body, the runs
 *     that check new candidates, and the person detector when it ran); it is not a per-body time.
 *   - The silhouette mask uses value i + 1 for slot i (0 = background); where bodies overlap the nearer one
 *     (smaller depth_m) wins.
 *   - LPSCam_ReadBodyFrame and LPSCam_ReadSilhouetteMask keep separate "already read" cursors per handle,
 *     so reading one does not consume the other. Both carry the same seq for the same published frame.
 */
typedef struct LPSCamBodyFrame {
    uint32_t       struct_size;         /* Must be sizeof(LPSCamBodyFrame)  */
    uint32_t       flags;               /* Body frame flags                 */
    uint64_t       seq;                 /* Monotonic body sequence number   */
    uint64_t       timestamp_us;        /* Monotonic timestamp (us)         */
    uint64_t       source_video_seq;    /* Source video frame seq           */
    uint32_t       tracked_mask;        /* Bitmask (bits 0..3 for slots)    */
    uint32_t       active_body_clients; /* Active body tracking clients     */
    uint32_t       provider_id;         /* LPSCamBodyProvider               */
    float          inference_ms;        /* Sum of this frame's ONNX runs    */
    LPSCamBodySlot bodies[LPSCAM_MAX_BODIES];
} LPSCamBodyFrame;

typedef struct LPSCamMaskMeta {
    uint32_t struct_size;      /* Must be sizeof(LPSCamMaskMeta)     */
    uint32_t width;            /* 320                                */
    uint32_t height;           /* 240                                */
    uint32_t tracked_mask;     /* Bitmask of players in mask         */
    uint32_t provider_id;      /* LPSCamBodyProvider                 */
    uint32_t flags;            /* Body frame flags                   */
    uint64_t seq;              /* Monotonic body sequence number     */
    uint64_t timestamp_us;     /* Monotonic timestamp (us)           */
    uint64_t source_video_seq; /* Source video frame seq             */
} LPSCamMaskMeta;

/* Returns LPSCAM_API_VERSION (2). */
LPSCAM_API uint32_t LPSCAM_CALL LPSCam_GetApiVersion(void);

/* Queries LPSCamService & camera status without starting a USB stream. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_GetStatus(LPSCamDeviceStatus* out_status);

/* Opens a shared client session to LPSCamService (starts USB capture if first client). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_Open(
    LPSCamHandle* out_handle,
    const LPSCamOpenConfig* cfg /* May be NULL for defaults (1280x800 @ 60 FPS) */
);

/* Closes a client session (releases USB stream & ONNX body tracking when last client closes). */
LPSCAM_API void LPSCAM_CALL LPSCam_Close(LPSCamHandle handle);

/*
 * Copies the latest stereo YUY2 planes (left and/or right) from shared memory.
 * Either left_yuy2 or right_yuy2 may be NULL if that eye is not needed.
 * Waits up to timeout_ms for a new frame (0 = non-blocking check for new frame).
 * Eye names follow the PS4 Camera labels: for stereo the RIGHT plane is the geometric LEFT
 * camera of the pair (scene appears ~d px further right in it); disparity
 * d = u_right - u_left >= 0; Z = f * B / d.
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadStereoYuy2(
    LPSCamHandle handle,
    uint8_t* left_yuy2,
    uint32_t left_bytes,
    uint8_t* right_yuy2,
    uint32_t right_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
);

/*
 * Reads the latest frame and converts the selected eye (Right, Left, or Side-by-Side)
 * into BGR24 in dst_bgr. For LPSCAM_EYE_BOTH_SBS, output width is 2 * eye_width.
 */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadColorBgr(
    LPSCamHandle handle,
    LPSCamEye eye,
    uint8_t* dst_bgr,
    uint32_t dst_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
);

/* Turns the front PlayStation 4 Camera LED on (1) or off (0). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetLed(LPSCamHandle handle, uint32_t enabled);

/* Requests a new ISP resolution/FPS mode (e.g. 1280x800@60, 640x400@60). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetVideoMode(
    LPSCamHandle handle,
    uint32_t width,
    uint32_t height,
    uint32_t fps
);

/* Enables (1) or disables (0) on-demand ONNX Runtime body tracking for this client session. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_EnableBodyTracking(
    LPSCamHandle handle,
    uint32_t enabled
);

/* Copies the latest body tracking snapshot (up to 4 bodies x 33 landmarks) from Global\LPSCamBody. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadBodyFrame(
    LPSCamHandle handle,
    LPSCamBodyFrame* out_body,
    uint32_t timeout_ms
);

/* Copies the latest 320x240 indexed silhouette mask (0=bg, 1..4=player slot) from Global\LPSCamBody. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadSilhouetteMask(
    LPSCamHandle handle,
    uint8_t* dst_mask,
    uint32_t dst_bytes,
    LPSCamMaskMeta* out_meta,
    uint32_t timeout_ms
);

#ifdef __cplusplus
}
#endif

#endif /* LPSCAM_H */
