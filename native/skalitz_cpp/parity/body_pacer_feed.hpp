/*
 * body_pacer_feed.hpp — BodyPacer driven from stdin: "<hz>", then one "<ts_us> <x> <body_id>" per pose (slot 0,
 * body_id 0 = nobody). Every coordinate of the body is x. Prints one line per pose: "-" when it is not published,
 * else "<timestamp_us> <x> <image x> <depth> <body_id> <visibility>".
 */
#pragma once

#include <cinttypes>
#include <cstdio>

#include "../../common/body_pacer.hpp"

static int feed_body_pacer() {
    double hz = 30.0;
    if (std::scanf("%lf", &hz) != 1) return 1;
    lpscam::BodyPacer pacer(hz);
    uint64_t ts = 0;
    double x = 0.0;
    uint32_t id = 0;
    float vis = 0.0f;
    while (std::scanf("%" SCNu64 " %lf %" SCNu32, &ts, &x, &id) == 3) {
        LPSCamBodySlot slots[LPSCAM_MAX_BODIES]{};
        vis = vis > 0.5f ? 0.25f : 0.75f;
        if (id) {
            slots[0].tracked = 1u;
            slots[0].body_id = id;
            slots[0].depth_m = static_cast<float>(x);
            for (int j = 0; j < LPSCAM_LANDMARK_COUNT; ++j) {
                slots[0].world_landmarks[j].x = static_cast<float>(x);
                slots[0].landmarks[j].x = static_cast<float>(x);
                slots[0].landmarks[j].visibility = vis;
            }
        }
        if (pacer.push(slots, ts)) {
            std::printf("%" PRIu64 " %.6f %.6f %.6f %u %.2f\n", ts, slots[0].world_landmarks[15].x,
                        slots[0].landmarks[15].x, slots[0].depth_m, slots[0].body_id, slots[0].landmarks[15].visibility);
        } else {
            std::printf("-\n");
        }
    }
    return 0;
}
