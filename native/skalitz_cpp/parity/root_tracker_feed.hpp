/*
 * Parity feed of root_tracker.hpp (test harness only): skalitz_parity_cli.exe --feed-root_tracker
 *
 * stdin: fixed_hip_level metric_x width height focal_baseline n, then n records:
 *   op                      0 = frame, 1 = reset_transient, 2 = reset
 *   now_s dt has_stereo_pair
 *   8 x (valid z conf offset_z)             samples, RoomDepthTrackerCpp::Slot order
 *   6 x (x y visibility presence)           landmarks 11 12 23 24 27 28 (NaN allowed)
 *   5 x (x y z)                             world landmarks 0 11 12 23 24 (C++ frame)
 * stdout: {"frames":[[hip x y z, raw x y z, offset_y, airborne, stereo_used, floor (-1: none), depth_vel,
 *                     recentred anchor x y z]]}
 * The recentred anchor feeds StereoMatcherCpp::recenter_torso with every torso joint seen exactly where the world
 * landmarks put it around the point (0.3, -0.2, 2.0), keeping only the joints whose sample is valid.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdio>
#include <cstdlib>

#include "../root_tracker.hpp"

namespace skalitz {

inline int feed_root_tracker() {
    auto num = []() -> double {
        char tok[64];
        return std::scanf("%63s", tok) == 1 ? std::strtod(tok, nullptr) : 0.0;
    };
    RootTrackerCpp rt;
    rt.config().fixed_hip_level = num() > 0.5;
    rt.config().metric_x = num() > 0.5;
    const auto w = static_cast<uint32_t>(num());
    const auto h = static_cast<uint32_t>(num());
    const double fb = num();
    const int n = static_cast<int>(num());

    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const int op = static_cast<int>(num());
        const double now = num();
        const double dt = num();
        const bool pair = num() > 0.5;
        RoomDepthTrackerCpp::Samples s{};
        for (auto& p : s) {
            p.valid = num() > 0.5;
            p.z_m = num();
            p.conf = num();
            p.offset_z_m = num();
        }
        RootNormPose norm{};
        for (int j : { 11, 12, 23, 24, 27, 28 }) {
            auto& p = norm[static_cast<size_t>(j)];
            p.x = num();
            p.y = num();
            p.visibility = num();
            p.presence = num();
        }
        std::array<Vec3, lm::COUNT> world{};
        for (int j : { 0, 11, 12, 23, 24 }) {
            auto& p = world[static_cast<size_t>(j)];
            p.x = num();
            p.y = num();
            p.z = num();
        }
        if (op == 1) rt.reset_transient(now);
        else if (op == 2) rt.reset();
        else rt.update_with_samples(norm, world, s, pair, fb, w, h, now, dt);

        const Vec3 anchor = (world[11] + world[12] + world[23] + world[24]) * 0.25;
        StereoFrameResult st{};
        const std::array<std::pair<int, int>, 5> map{ { { 0, 0 }, { 4, 11 }, { 5, 12 }, { 6, 23 }, { 7, 24 } } };
        for (const auto& [slot, j] : map) {
            auto& o = st.joints[static_cast<size_t>(j)];
            const Vec3 p = Vec3{ 0.3, -0.2, 2.0 } + world[static_cast<size_t>(j)] - anchor;
            o.valid = s[static_cast<size_t>(slot)].valid;
            o.x_m = p.x;
            o.y_m = p.y;
            o.z_m = p.z;
        }
        if (!StereoMatcherCpp::recenter_torso(st, world)) { st.center_x_m = 0.3; st.center_y_m = -0.2; st.torso_depth_m = 2.0; }

        const auto& o = rt.output();
        std::printf("%s[%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%.15g,%d,%d,%.15g,%.15g,%.15g,%.15g,%.15g]", t ? "," : "",
                    o.hip_m.x, o.hip_m.y, o.hip_m.z, o.raw_hip_m.x, o.raw_hip_m.y, o.raw_hip_m.z, o.offset_y_m,
                    o.airborne ? 1 : 0, o.stereo_used ? 1 : 0,
                    rt.floor_level().valid() ? rt.floor_level().y_norm() : -1.0, rt.room_depth().velocity_mps(),
                    st.center_x_m, st.center_y_m, st.torso_depth_m);
    }
    std::printf("]}\n");
    return 0;
}

} // namespace skalitz
