/*
 * sensor_clock_feed.hpp — SensorClock driven from stdin: one "<pts> <host_us>" pair per frame.
 * Prints "<timestamp_us> <locked> <ticks_per_us>" per frame.
 */
#pragma once

#include <cinttypes>
#include <cstdio>

#include "../../common/sensor_clock.hpp"

static int feed_sensor_clock() {
    lpscam::SensorClock clock;
    uint32_t pts = 0;
    uint64_t host = 0;
    while (std::scanf("%" SCNu32 " %" SCNu64, &pts, &host) == 2) {
        const uint64_t t = clock.stamp(pts, host);
        std::printf("%" PRIu64 " %d %.9f\n", t, clock.locked() ? 1 : 0, clock.ticks_per_us());
    }
    return 0;
}
