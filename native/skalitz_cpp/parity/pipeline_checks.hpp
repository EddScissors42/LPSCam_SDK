/*
 * Skalitz C++20 Engine — live-path checks of SkalitzPipelineCpp on a synthetic dancer in front of a pinhole camera
 * (`--test-pipeline-live`, tests/test_port_pipeline.py). They cover what the image-free Python parity cannot see:
 * stereo loss and return, 2D / 3D agreement, completed joints, dancer change, stale blends and NaN.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "../skalitz_pipeline.hpp"

namespace pipeline_checks {

using namespace skalitz;
constexpr uint32_t W = 1280u, H = 800u;
constexpr double DT = 1.0 / 30.0;

struct Man {
    double cx = 0.0, cy = 0.0, z = 2.2, size = 1.0, arms_up = 0.0;
    bool waist_up = false;
};

inline LPSCamBodySlot slot_of(const Man& m) {
    static constexpr double J[lm::COUNT][3] = {
        { 0, .66, -.1 }, { 0, .68, -.05 }, { .01, .68, -.05 }, { -.01, .68, -.05 }, { 0, .68, -.05 }, { .01, .68, -.05 },
        { -.01, .68, -.05 }, { .07, .68, 0 }, { -.07, .68, 0 }, { -.01, .68, -.05 }, { 0, .68, -.05 },
        { .19, .5, 0 }, { -.19, .5, 0 }, { .30, .25, -.02 }, { -.30, .25, -.02 }, { .36, .02, -.05 }, { -.36, .02, -.05 },
        { .38, -.06, -.05 }, { -.38, -.06, -.05 }, { .37, -.07, -.05 }, { -.37, -.07, -.05 }, { .34, -.04, -.06 },
        { -.34, -.04, -.06 }, { .11, 0, 0 }, { -.11, 0, 0 }, { .12, -.42, 0 }, { -.12, -.42, 0 }, { .12, -.82, .02 },
        { -.12, -.82, .02 }, { .12, -.86, .05 }, { -.12, -.86, .05 }, { .13, -.87, -.1 }, { -.13, -.87, -.1 }
    };
    LPSCamBodySlot s{};
    s.tracked = 1u;
    s.presence_score = 0.95f;
    for (int i = 0; i < lm::COUNT; ++i) {
        const bool arm = i >= lm::LEFT_ELBOW && i <= lm::RIGHT_THUMB;
        const double x = J[i][0] * m.size, y = J[i][1] * m.size + (arm ? m.arms_up : 0.0), z = J[i][2] * m.size;
        s.world_landmarks[i] = { static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) };
        auto& l = s.landmarks[i];
        l.x = static_cast<float>(0.5 + (m.cx + x) * 815.0 / (m.z + z) / W);
        l.y = static_cast<float>(0.5 - (m.cy + y) * 815.0 / (m.z + z) / H);
        l.visibility = l.presence = (m.waist_up && i >= lm::LEFT_HIP) ? 0.05f : 0.95f;
    }
    s.depth_m = static_cast<float>(m.z * 1.08);   // the backend's rough estimate
    return s;
}

struct Run {
    std::unique_ptr<SkalitzPipelineCpp> p = std::make_unique<SkalitzPipelineCpp>();
    std::vector<uint8_t> mask = std::vector<uint8_t>(LPSCAM_MASK_BYTES, 0u);
    double t = 1.0;
    LPSCamBodySlot out{};

    const LPSCamBodySlot& step(LPSCamBodySlot s, const uint8_t* left = nullptr, const uint8_t* right = nullptr) {
        t += DT;
        out = s;
        p->process(left, right, W, H, t, out, mask.data());
        return out;
    }
};

inline bool finite_slot(const LPSCamBodySlot& s) {
    double sum = static_cast<double>(s.center_x_m) + s.center_y_m + s.depth_m + s.energy_raw + s.energy_norm;
    for (int i = 0; i < lm::COUNT; ++i) {
        sum += static_cast<double>(s.world_landmarks[i].x) + s.world_landmarks[i].y + s.world_landmarks[i].z +
               s.landmarks[i].x + s.landmarks[i].y + s.landmarks[i].z + s.landmarks[i].visibility;
    }
    return std::isfinite(sum);
}

inline int run() {
    std::vector<uint8_t> L(W * H * 2u, 128u), R(W * H * 2u, 128u);
    const auto flat = [&]() { std::fill(L.begin(), L.end(), uint8_t{ 128 }); std::fill(R.begin(), R.end(), uint8_t{ 128 }); };
    std::printf("{");

    {   // A stereo pair in which nothing matches: the depth follows the size of the body
        Run r;
        double worst_end = 0.0;
        for (int i = 0; i <= 210; ++i) {
            Man m;
            m.cx = 0.5;
            m.z = 2.2 + 1.2 * (std::min)(1.0, i / 150.0);
            r.step(slot_of(m), L.data(), R.data());
            if (i > 200) worst_end = (std::max)(worst_end, std::fabs(r.out.depth_m / m.z - 1.0));
        }
        std::printf("\"flat_depth_rel_err\":%.6f", worst_end);
    }
    {   // Stereo at 1.6 m, lost while walking to 2.6 m, then back
        std::mt19937 rng(1);
        std::vector<uint8_t> tex((W + 128u) * H);
        const auto textured = [&](double z) {
            const int d = static_cast<int>(std::lround(815.0 * 0.0804 / z));
            for (auto& v : tex) v = static_cast<uint8_t>(rng() & 255u);
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = 0; x < W; ++x) {
                    R[(y * W + x) * 2u] = tex[y * (W + 128u) + x];
                    L[(y * W + x) * 2u] = tex[y * (W + 128u) + x + static_cast<uint32_t>(d)];
                }
            }
        };
        Run r;
        double seen = 0.0, seen_x = 0.0, lost = 0.0, lost_x = 0.0, step = 0.0, back = 0.0;
        for (int i = 0; i < 190; ++i) {
            Man m;
            m.cx = 0.5;
            m.z = i <= 20 ? 1.6 : 1.6 + (std::min)(1.0, (i - 20) / 40.0);
            if (i <= 20 || i >= 170) textured(m.z);
            else if (i == 21) flat();
            const float before = r.out.depth_m;
            r.step(slot_of(m), L.data(), R.data());
            if (i > 21) step = (std::max)(step, std::fabs(static_cast<double>(r.out.depth_m) - before));
            if (i == 20) { seen = r.out.depth_m; seen_x = r.out.center_x_m; }
            if (i == 169) { lost = r.out.depth_m; lost_x = r.out.center_x_m; }
        }
        back = r.out.depth_m;
        std::printf(",\"stereo\":[%.6f,%.6f],\"lost\":[%.6f,%.6f],\"back\":%.6f,\"back_source\":%u,\"max_step\":%.6f",
                    seen, seen_x, lost, lost_x, back, r.out.depth_source, step);
    }
    {   // Energy: a wrist that blurs for 100 ms once per second stays Tracked for a game, so it costs no energy
        double sum[2] = {};
        for (const int dips : { 0, 1 }) {
            Run r;
            for (int i = 0; i < 240; ++i) {
                Man m;
                m.arms_up = 0.22 * std::sin(2.0 * 3.14159265358979 * 1.2 * i * DT);
                LPSCamBodySlot s = slot_of(m);
                if (dips && i % 30 < 3) s.landmarks[lm::LEFT_WRIST].visibility = s.landmarks[lm::RIGHT_WRIST].visibility = 0.22f;
                r.step(s);
                if (i >= 90) sum[dips] += r.out.energy_raw / 150.0;
            }
        }
        std::printf(",\"energy_clean\":%.6f,\"energy_dips\":%.6f", sum[0], sum[1]);
    }
    {   // Energy: legs completed by the body model add nothing, whatever the body does
        Run r;
        double legs = 0.0, arms = 0.0;
        for (int i = 0; i < 150; ++i) {
            Man m;
            m.waist_up = true;
            m.arms_up = 0.22 * std::sin(2.0 * 3.14159265358979 * 1.2 * i * DT);
            m.cx = 0.1 * std::sin(2.0 * 3.14159265358979 * 0.7 * i * DT);
            r.step(slot_of(m));
            const auto& w = r.p->energy_meter().snapshot().per_joint_rad_s;
            for (int k = 0; k < 4; ++k) { arms = (std::max)(arms, w[static_cast<size_t>(k)]); legs = (std::max)(legs, w[static_cast<size_t>(4 + k)]); }
        }
        std::printf(",\"energy_hidden_legs\":%.6f,\"energy_their_arms\":%.6f", legs, arms);
    }
    {   // Waist-up framing
        Run r;
        Man m;
        m.waist_up = true;
        for (int i = 0; i < 30; ++i) r.step(slot_of(m));
        std::printf(",\"waist_tier\":%d,\"waist_conf\":[%.4f,%.4f,%.4f],\"waist_raw\":[%.4f,%.4f,%.4f]",
                    static_cast<int>(r.p->calibration().tier()),
                    r.out.landmarks[lm::LEFT_HIP].visibility, r.out.landmarks[lm::LEFT_KNEE].visibility,
                    r.out.landmarks[lm::LEFT_ANKLE].visibility, r.p->confidence_hold().raw(lm::LEFT_HIP),
                    r.p->confidence_hold().raw(lm::LEFT_KNEE), r.p->confidence_hold().raw(lm::LEFT_ANKLE));
        for (int i = 0; i < 3; ++i) r.step(LPSCamBodySlot{});   // a short dropout, coasted
        std::printf(",\"waist_coast\":[%.4f,%.4f,%.4f]", r.out.landmarks[lm::LEFT_HIP].visibility,
                    r.out.landmarks[lm::LEFT_KNEE].visibility, r.out.landmarks[lm::LEFT_ANKLE].visibility);
    }
    {   // Four frames with left and right flipped by the network: 3D and picture stay together
        Run r;
        double worst = 0.0;
        int swaps = 0;
        float ref[2] = {};
        for (int i = 0; i < 46; ++i) {
            LPSCamBodySlot s = slot_of(Man{});
            if (i >= 40 && i < 44) {
                for (int j = lm::LEFT_SHOULDER; j <= lm::LEFT_THUMB; j += 2) {
                    std::swap(s.landmarks[j], s.landmarks[j + 1]);
                    std::swap(s.world_landmarks[j], s.world_landmarks[j + 1]);
                }
            }
            r.step(s);
            if (i == 39) { ref[0] = r.out.landmarks[lm::LEFT_SHOULDER].x; ref[1] = r.out.landmarks[lm::LEFT_WRIST].x; }
            if (i >= 40) {
                swaps += r.p->estimator().arm_guards().last().any_swap() ? 1 : 0;
                worst = (std::max)({ worst, std::fabs(static_cast<double>(r.out.landmarks[lm::LEFT_SHOULDER].x) - ref[0]),
                                     std::fabs(static_cast<double>(r.out.landmarks[lm::LEFT_WRIST].x) - ref[1]) });
            }
        }
        std::printf(",\"flip_swaps\":%d,\"flip_2d_dev\":%.6f", swaps, worst);
    }
    {   // Another dancer in the same slot learns their own height
        const auto child = [](bool adult_first) {
            Run r;
            Man m;
            if (adult_first) {
                m.size = 1.15;
                for (int i = 0; i < 150; ++i) r.step(slot_of(m));
                for (int i = 0; i < 60; ++i) r.step(LPSCamBodySlot{});
            }
            m.size = 0.80;
            for (int i = 0; i < 300; ++i) r.step(slot_of(m));
            return r.p->calibration().scale();
        };
        const double alone = child(false), after = child(true);
        std::printf(",\"child_scale\":[%.6f,%.6f]", alone, after);
    }
    {   // A blend towards a pose of ten minutes ago must not happen
        Run r;
        Man m;
        m.arms_up = 0.6;
        for (int i = 0; i < 60; ++i) r.step(slot_of(m));
        for (int i = 0; i < 20; ++i) r.step(LPSCamBodySlot{});
        r.t += 600.0;
        r.step(slot_of(Man{}));
        Run fresh;
        fresh.step(slot_of(Man{}));
        std::printf(",\"stale_blend_m\":%.6f", std::fabs(static_cast<double>(r.out.world_landmarks[lm::LEFT_WRIST].y) -
                                                         fresh.out.world_landmarks[lm::LEFT_WRIST].y));
    }
    {   // One NaN in any landmark component
        flat();
        int bad = 0;
        for (int c = 0; c < 6; ++c) {
            for (int j = 0; j < lm::COUNT; ++j) {
                Run r;
                bool ok = true;
                for (int i = 0; i < 12; ++i) {
                    LPSCamBodySlot s = slot_of(Man{});
                    if (i == 0 || i == 6) {
                        auto& w = s.world_landmarks[j];
                        auto& l = s.landmarks[j];
                        float* v[6] = { &w.x, &w.y, &w.z, &l.x, &l.y, &l.z };
                        *v[c] = std::nanf("");
                    }
                    r.step(s, L.data(), R.data());
                    if (i > 0) ok = ok && finite_slot(r.out);
                }
                bad += ok ? 0 : 1;
            }
        }
        std::printf(",\"nan_bad\":%d", bad);
    }
    std::printf("}\n");
    return 0;
}

} // namespace pipeline_checks
