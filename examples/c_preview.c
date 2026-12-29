/*
 * LPSCam SDK — Minimal C Example using PSCamera10.dll (its own sensor DLL, no Kinect emulation)
 *
 * Compile with zig / clang / MSVC against %LPSCAM_SDK_DIR%\SDK\include\lpscam.h
 * and %LPSCAM_SDK_DIR%\SDK\lib\PSCamera10.lib (or load System32\PSCamera10.dll dynamically).
 */
#include <stdio.h>
#include <stdlib.h>
#include "lpscam.h"

int main(void) {
    printf("LPSCam API version: %u\n", LPSCam_GetApiVersion());

    LPSCamDeviceStatus st = {0};
    st.struct_size = sizeof(st);
    LPSCamStatus rc = LPSCam_GetStatus(&st);
    if (rc != LPSCAM_OK) {
        printf("LPSCamService not reachable (status=%d).\n", (int)rc);
        return 1;
    }
    printf("Service OK | state=%u | clients=%u | %ux%u @ %u FPS\n",
           st.device_state, st.active_clients, st.width, st.height, st.fps);

    LPSCamOpenConfig cfg = {0};
    cfg.struct_size = sizeof(cfg);
    cfg.width = 1280;
    cfg.height = 800;
    cfg.fps = 60;

    LPSCamHandle cam = NULL;
    rc = LPSCam_Open(&cam, &cfg);
    if (rc != LPSCAM_OK) {
        printf("LPSCam_Open failed (status=%d).\n", (int)rc);
        return 2;
    }

    uint32_t buf_bytes = LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 3u;
    uint8_t* bgr = (uint8_t*)malloc(buf_bytes);
    if (bgr) {
        for (int i = 0; i < 5; ++i) {
            LPSCamFrameMeta meta = {0};
            meta.struct_size = sizeof(meta);
            rc = LPSCam_ReadColorBgr(cam, LPSCAM_EYE_RIGHT, bgr, buf_bytes, &meta, 500);
            if (rc == LPSCAM_OK) {
                printf("Frame #%llu: %ux%u @ %u FPS (pts=%u, pixel0 BGR=%u,%u,%u)\n",
                       (unsigned long long)meta.seq, meta.width, meta.height, meta.fps,
                       meta.uvc_pts, bgr[0], bgr[1], bgr[2]);
            }
        }
        free(bgr);
    }

    LPSCam_Close(cam);
    return 0;
}
