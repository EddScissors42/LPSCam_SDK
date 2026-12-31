/*
 * Skalitz C++20 Engine — parity feed of the whole per-body pipeline without images (tests/test_port_pipeline.py)
 *
 * Input: n, latency_ms (< 0: no prediction), then per frame: tracked, dt, 33 x (wx, wy, wz, nx, ny, conf).
 * Output: per frame tracked, 33 published world landmarks, scale, camera pitch.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include "../skalitz_pipeline.hpp"

inline int feed_pipeline() {
    std::vector<double> v;
    for (double x; std::cin >> x;) v.push_back(x);
    size_t at = 0;
    auto next = [&]() { return at < v.size() ? v[at++] : 0.0; };
    const int n = static_cast<int>(next());
    const double latency = next();
    auto pipe = std::make_unique<skalitz::SkalitzPipelineCpp>();
    skalitz::PipelineFeaturesCpp on;
    on.cross_trajectory = true;   // the Python default
    on.leg_depth = std::getenv("LPSCAM_FEED_LEG_DEPTH") != nullptr;   // not in Python
    on.arm_hold_limit = std::getenv("LPSCAM_FEED_ARM_HOLD_LIMIT") != nullptr;   // not in Python
    pipe->set_features(on);
    pipe->set_identity_lock_enabled(false);
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    double t = 10.0;
    std::printf("{\"frames\":[");
    for (int f = 0; f < n; ++f) {
        LPSCamBodySlot s{};
        s.tracked = next() > 0.5 ? 1u : 0u;
        t += next();
        for (int j = 0; j < skalitz::lm::COUNT; ++j) {
            s.world_landmarks[j].x = static_cast<float>(next());
            s.world_landmarks[j].y = static_cast<float>(next());
            s.world_landmarks[j].z = static_cast<float>(next());
            s.landmarks[j].x = static_cast<float>(next());
            s.landmarks[j].y = static_cast<float>(next());
            s.landmarks[j].visibility = s.landmarks[j].presence = static_cast<float>(next());
        }
        s.depth_m = 2.2f;
        if (latency >= 0.0) pipe->set_pipeline_latency_ms(latency);
        pipe->process(nullptr, nullptr, 1280u, 800u, t, s, mask.data(), true);   // synthetic: the root stays fixed
        std::printf("%s{\"tracked\":%u,\"scale\":%.12g,\"pitch\":%.12g,\"w\":[", f ? "," : "", s.tracked,
                    pipe->calibration().scale(), pipe->calibration().camera_pitch_rad());
        for (int j = 0; j < skalitz::lm::COUNT; ++j) {
            std::printf(j ? ",[%.9g,%.9g,%.9g]" : "[%.9g,%.9g,%.9g]", s.world_landmarks[j].x, s.world_landmarks[j].y,
                        s.world_landmarks[j].z);
        }
        std::printf("]}");
    }
    std::printf("]}\n");
    return 0;
}
