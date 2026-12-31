/*
 * Parity feed of ArmGuardsCpp (`--feed-arm_guards`), test harness only. See tests/test_port_arm_guards.py.
 *
 * Input: n, then n records. Each record starts with an op code:
 *   0  reset
 *   1  start    25 x (x y z conf)
 *   2  process  dt, 25 x (x y z conf) raw, 25 x (x y z conf) previous filtered pose
 *   3  start on BlazePose-33     33 x (x y z conf)
 *   4  process on BlazePose-33   dt, 33 x raw, 33 x previous filtered pose
 *   5  cross-trajectory guard switch: 0 or 1
 *   6  hold limit switch: 0 or 1
 * A number >= 1e307 stands for NaN (scanf support for "nan" varies). Output: {"frames":[...]}, one entry per record.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include "../arm_guards.hpp"

inline int feed_arm_guards() {
    using namespace skalitz;
    std::vector<double> v;
    for (double d = 0.0; std::scanf("%lf", &d) == 1;) v.push_back(d >= 1e307 ? NAN : d);
    size_t i = 0;
    auto next = [&]() { return i < v.size() ? v[i++] : 0.0; };
    auto read25 = [&]() {
        ArmGuardsCpp::Skeleton s{};
        for (auto& j : s) for (auto& c : j) c = next();
        return s;
    };
    auto read33 = [&]() {
        ArmGuardsCpp::Pose33 p{};
        for (auto& j : p) {
            j.pos.x = next(); j.pos.y = next(); j.pos.z = next();
            j.conf = static_cast<float>(next());
        }
        return p;
    };
    // JSON has no NaN/Infinity: print null
    auto num = [](double d, const char* sep) {
        if (std::isfinite(d)) std::printf("%s%.17g", sep, d);
        else std::printf("%snull", sep);
    };

    const int n = static_cast<int>(next());
    ArmGuardsCpp g;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const int op = static_cast<int>(next());
        std::vector<double> joints;
        if (op == 0) {
            g.reset();
        } else if (op == 5) {
            g.set_cross_trajectory_enabled(next() > 0.5);
        } else if (op == 6) {
            g.set_hold_limit_enabled(next() > 0.5);
        } else if (op == 1) {
            const auto s = read25();
            g.start(s);
            for (const auto& j : s) for (double c : j) joints.push_back(c);
        } else if (op == 2) {
            const double dt = next();
            auto s = read25();
            g.set_prev(read25());
            g.process(s, dt);
            for (const auto& j : s) for (double c : j) joints.push_back(c);
        } else {
            const double dt = op == 4 ? next() : 0.0;
            auto p = read33();
            if (op == 3) {
                g.start_blazepose_33(p);
            } else {
                g.set_prev_blazepose_33(read33());
                g.process_blazepose_33(p, dt);
            }
            for (const auto& j : p) {
                joints.push_back(j.pos.x); joints.push_back(j.pos.y); joints.push_back(j.pos.z);
                joints.push_back(j.conf);
            }
        }
        const auto& r = g.last();
        std::printf("%s{\"joints\":[", t ? "," : "");
        for (size_t k = 0; k < joints.size(); ++k) num(joints[k], k ? "," : "");
        std::printf("],\"flags\":[%d,%d,%d,%d,%d,%d,%d,%d,%d]", r.shoulders_swapped, r.arms_swapped, r.wrists_swapped,
                    r.elbows_swapped, static_cast<int>(r.replaced), static_cast<int>(r.layer_back),
                    static_cast<int>(r.just_unlocked), r.spin_active, r.side_profile);
        std::printf(",\"source\":[");
        for (int k = 0; k < ArmGuardsCpp::kJoints; ++k) std::printf(k ? ",%d" : "%d", r.source[static_cast<size_t>(k)]);
        std::printf("],\"state\":[%d,%d,%d,%d", static_cast<int>(g.entangled()), g.unlock_streak(), g.flip_streak(),
                    static_cast<int>(g.layer_side()));
        num(g.yaw(), ",");
        num(g.yaw_vel_rps(), ",");
        num(g.spin_hold_s(), ",");
        num(g.cross_window_s(), ",");
        num(g.layer_age_s(), ",");
        for (const Vec3* u : { &g.torso_right(), &g.torso_up(), &g.torso_back() }) {
            num(u->x, ","); num(u->y, ","); num(u->z, ",");
        }
        num(r.replace_blend, "],\"extra\":[");
        num(r.layer_nudge_z, ",");
        std::printf("]}");
    }
    std::printf("]}\n");
    return 0;
}
