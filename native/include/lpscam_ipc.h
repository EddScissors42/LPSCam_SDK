/*
 * LPSCam SDK — Internal Binary IPC Contracts (LPSCamService <-> LPSCam.dll)
 *
 * Defines:
 *   - Global\LPSCamVideo ('LPV1') seqlock shared memory layout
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

#define LPSCAM_VIDEO_MAGIC       0x3156504Cu /* 'LPV1' */
#define LPSCAM_VIDEO_VERSION     1u
#define LPSCAM_VIDEO_HEADER_SIZE 64u

#define LPSCAM_VIDEO_FLAG_SYNTHETIC 0x00000001u
#define LPSCAM_VIDEO_FLAG_LED_ON    0x00000002u

#define LPSCAM_VIDEO_LEFT_OFFSET  LPSCAM_VIDEO_HEADER_SIZE
#define LPSCAM_VIDEO_RIGHT_OFFSET (LPSCAM_VIDEO_HEADER_SIZE + LPSCAM_MAX_EYE_YUY2_BYTES)
#define LPSCAM_VIDEO_SHM_BYTES    (LPSCAM_VIDEO_HEADER_SIZE + (2u * LPSCAM_MAX_EYE_YUY2_BYTES))

#define LPSCAM_PIPE_MAGIC   0x3143504Cu /* 'LPC1' */
#define LPSCAM_PIPE_VERSION 1u

typedef enum LPSCamPipeCommand {
    LPSCAM_CMD_HELLO_VIDEO = 1,
    LPSCAM_CMD_GET_STATUS  = 2,
    LPSCAM_CMD_SET_LED     = 3,
    LPSCAM_CMD_SET_MODE    = 4,
    LPSCAM_CMD_ENABLE_BODY = 5 /* Reserved for Milestone 2 */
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
static_assert(sizeof(LPSCamVideoHeader) == LPSCAM_VIDEO_HEADER_SIZE, "LPSCamVideoHeader must be 64 bytes");
static_assert(sizeof(LPSCamPipeRequest) == 32, "LPSCamPipeRequest must be 32 bytes");
static_assert(sizeof(LPSCamPipeResponse) == 48, "LPSCamPipeResponse must be 48 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LPSCAM_IPC_H */
