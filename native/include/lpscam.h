/*
 * LPSCam SDK — Public Native C API (LPSCam.dll)
 *
 * Official native runtime interface for the PlayStation 4 Camera on Windows
 * (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713). Zero Kinect20.dll emulation.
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

#define LPSCAM_API_VERSION 1u

#define LPSCAM_MAX_WIDTH   1280u
#define LPSCAM_MAX_HEIGHT  800u
#define LPSCAM_MAX_EYE_YUY2_BYTES (LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 2u)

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

typedef enum LPSCamEye {
    LPSCAM_EYE_RIGHT    = 0,
    LPSCAM_EYE_LEFT     = 1,
    LPSCAM_EYE_BOTH_SBS = 2
} LPSCamEye;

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

/* Returns LPSCAM_API_VERSION (1). */
LPSCAM_API uint32_t LPSCAM_CALL LPSCam_GetApiVersion(void);

/* Queries LPSCamService & camera status without starting a USB stream. */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_GetStatus(LPSCamDeviceStatus* out_status);

/* Opens a shared client session to LPSCamService (starts USB capture if first client). */
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_Open(
    LPSCamHandle* out_handle,
    const LPSCamOpenConfig* cfg /* May be NULL for defaults (1280x800 @ 60 FPS) */
);

/* Closes a client session (releases USB stream automatically when last client closes). */
LPSCAM_API void LPSCAM_CALL LPSCam_Close(LPSCamHandle handle);

/*
 * Copies the latest stereo YUY2 planes (left and/or right) from shared memory.
 * Either left_yuy2 or right_yuy2 may be NULL if that eye is not needed.
 * Waits up to timeout_ms for a new frame (0 = non-blocking check for new frame).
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

#ifdef __cplusplus
}
#endif

#endif /* LPSCAM_H */
