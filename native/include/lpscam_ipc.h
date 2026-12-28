/*
 * LPSCam SDK — Internal Binary IPC Contracts (LPSCamService <-> LPSCam.dll)
 *
 * Defines:
 *   - Global\LPSCamVideo ('LPV1') seqlock shared memory layout
 *   - Global\LPSCamBody  ('LPB1') seqlock shared memory layout (Milestone 2)
 *   - \\.\pipe\LPSCamControl request/response wire structures
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef LPSCAM_IPC_H
#define LPSCAM_IPC_H

#include <stdint.h>
#include "lpscam.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Video Shared Memory ('LPV1')
 * ============================================================================ */
#define LPSCAM_VIDEO_MAGIC       0x3156504Cu /* 'LPV1' */
#define LPSCAM_VIDEO_VERSION     1u
#define LPSCAM_VIDEO_HEADER_SIZE 64u

#define LPSCAM_VIDEO_FLAG_SYNTHETIC 0x00000001u
#define LPSCAM_VIDEO_FLAG_LED_ON    0x00000002u

/*
 * Eye-plane naming: "left"/"right" follow the PS4 Camera's own labels (the OV580 packs the
 * eyes in this order), not the stereo-geometry convention. For stereo work the RIGHT plane is
 * the geometric LEFT camera of the pair: the scene appears ~d px further right in it than in
 * the LEFT plane. Disparity d = u_right - u_left >= 0 and depth Z = f * B / d.
 */
#define LPSCAM_VIDEO_LEFT_OFFSET  LPSCAM_VIDEO_HEADER_SIZE
#define LPSCAM_VIDEO_RIGHT_OFFSET (LPSCAM_VIDEO_HEADER_SIZE + LPSCAM_MAX_EYE_YUY2_BYTES)
#define LPSCAM_VIDEO_SHM_BYTES    (LPSCAM_VIDEO_HEADER_SIZE + (2u * LPSCAM_MAX_EYE_YUY2_BYTES))

/* ============================================================================
 * Body Tracking Shared Memory ('LPB1')
 * ============================================================================ */
#define LPSCAM_BODY_MAGIC        0x3142504Cu /* 'LPB1' */
#define LPSCAM_BODY_VERSION      1u
#define LPSCAM_BODY_HEADER_SIZE  64u

#define LPSCAM_BODY_FLAG_SYNTHETIC      0x00000001u
#define LPSCAM_BODY_FLAG_MASK_VALID     0x00000002u
#define LPSCAM_BODY_FLAG_SKALITZ_ACTIVE 0x00000004u

#define LPSCAM_BODY_SLOTS_OFFSET LPSCAM_BODY_HEADER_SIZE
#define LPSCAM_BODY_SLOTS_BYTES  (LPSCAM_MAX_BODIES * sizeof(LPSCamBodySlot))
#define LPSCAM_BODY_MASK_OFFSET  (LPSCAM_BODY_SLOTS_OFFSET + LPSCAM_BODY_SLOTS_BYTES)
#define LPSCAM_BODY_SHM_BYTES    (LPSCAM_BODY_MASK_OFFSET + LPSCAM_MASK_BYTES)

/* ============================================================================
 * Named Pipe Control Channel ('LPC1')
 * ============================================================================ */
#define LPSCAM_PIPE_MAGIC   0x3143504Cu /* 'LPC1' */
#define LPSCAM_PIPE_VERSION 1u

typedef enum LPSCamPipeCommand {
    LPSCAM_CMD_HELLO_VIDEO = 1,
    LPSCAM_CMD_GET_STATUS  = 2,
    LPSCAM_CMD_SET_LED     = 3,
    LPSCAM_CMD_SET_MODE    = 4,
    LPSCAM_CMD_ENABLE_BODY = 5
} LPSCamPipeCommand;

#pragma pack(push, 1)

typedef struct LPSCamVideoHeader {
    uint32_t magic;          /* LPSCAM_VIDEO_MAGIC ('LPV1')               */
    uint32_t version;        /* LPSCAM_VIDEO_VERSION (1)                  */
    uint32_t header_size;    /* 64                                        */
    uint32_t flags;          /* LPSCAM_VIDEO_FLAG_*                       */
    uint64_t seq;            /* Seqlock: odd=writing, even=stable         */
    uint64_t timestamp_us;   /* Monotonic microseconds (QPC)              */
    uint32_t uvc_pts;        /* Hardware OV580 UVC PTS                    */
    uint32_t device_state;   /* LPSCamDeviceState                         */
    uint32_t width;          /* Single-eye width                          */
    uint32_t height;         /* Single-eye height                         */
    uint32_t fps;            /* Active FPS                                */
    uint32_t active_clients; /* Active streaming clients                  */
    uint32_t left_offset;    /* LPSCAM_VIDEO_LEFT_OFFSET (64)             */
    uint32_t right_offset;   /* LPSCAM_VIDEO_RIGHT_OFFSET (64 + 2048000)  */
} LPSCamVideoHeader;

typedef struct LPSCamBodyHeader {
    uint32_t magic;               /* LPSCAM_BODY_MAGIC ('LPB1')           */
    uint32_t version;             /* LPSCAM_BODY_VERSION (1)              */
    uint32_t header_size;         /* 64                                   */
    uint32_t flags;               /* LPSCAM_BODY_FLAG_*                   */
    uint64_t seq;                 /* Seqlock: odd=writing, even=stable    */
    uint64_t timestamp_us;        /* Monotonic microseconds (QPC)         */
    uint64_t source_video_seq;    /* Source LPSCamVideoHeader.seq         */
    uint32_t tracked_mask;        /* Bitmask (bits 0..3 for slots 0..3)   */
    uint32_t active_body_clients; /* Clients with body tracking enabled   */
    uint32_t provider_id;         /* LPSCamBodyProvider                   */
    float    inference_ms;        /* Last inference latency in ms         */
    uint32_t mask_width;          /* 320                                  */
    uint32_t mask_height;         /* 240                                  */
} LPSCamBodyHeader;

typedef struct LPSCamPipeRequest {
    uint32_t magic;   /* LPSCAM_PIPE_MAGIC */
    uint32_t version; /* LPSCAM_PIPE_VERSION */
    uint32_t command; /* LPSCamPipeCommand */
    uint32_t arg0;    /* width / led_on / body_enable */
    uint32_t arg1;    /* height */
    uint32_t arg2;    /* fps */
    uint32_t arg3;    /* flags / reserved */
    uint32_t pid;     /* client process id */
} LPSCamPipeRequest;

typedef struct LPSCamPipeResponse {
    uint32_t magic;          /* LPSCAM_PIPE_MAGIC */
    uint32_t version;        /* LPSCAM_PIPE_VERSION */
    int32_t  status;         /* LPSCamStatus */
    uint32_t device_state;   /* LPSCamDeviceState */
    uint32_t active_clients; /* Active streaming clients */
    uint32_t width;          /* Active eye width */
    uint32_t height;         /* Active eye height */
    uint32_t fps;            /* Active FPS */
    uint32_t led_on;         /* 1 if LED lit */
    uint32_t shm_uses_global;/* 1 if Global\*, 0 if Local\* */
    uint64_t frame_seq;      /* Latest video sequence */
} LPSCamPipeResponse;

#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(LPSCamLandmark)     == 20,  "LPSCamLandmark must be 20 bytes");
static_assert(sizeof(LPSCamWorldPoint)   == 12,  "LPSCamWorldPoint must be 12 bytes");
static_assert(sizeof(LPSCamBodySlot)     == 1112,"LPSCamBodySlot must be 1112 bytes");
static_assert(sizeof(LPSCamVideoHeader)  == LPSCAM_VIDEO_HEADER_SIZE, "LPSCamVideoHeader must be 64 bytes");
static_assert(sizeof(LPSCamBodyHeader)   == LPSCAM_BODY_HEADER_SIZE,  "LPSCamBodyHeader must be 64 bytes");
static_assert(LPSCAM_BODY_SHM_BYTES      == 81312, "LPSCamBody SHM must be 81312 bytes");
static_assert(sizeof(LPSCamPipeRequest)  == 32,  "LPSCamPipeRequest must be 32 bytes");
static_assert(sizeof(LPSCamPipeResponse) == 48,  "LPSCamPipeResponse must be 48 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LPSCAM_IPC_H */
