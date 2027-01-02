/*
 * Feed of QualityGovernor (native/tracking/quality_governor.hpp) for tests/test_quality_governor.py
 *
 * Input: one "now_s work_ms" pair per frame. Output: the level after each frame, one per line.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdio>

#include "../../tracking/quality_governor.hpp"

static int feed_quality_governor() {
    lpscam::QualityGovernor g;
    double now = 0.0, ms = 0.0;
    while (std::scanf("%lf %lf", &now, &ms) == 2) {
        g.frame(now, ms);
        std::printf("%d\n", g.level());
    }
    return 0;
}
