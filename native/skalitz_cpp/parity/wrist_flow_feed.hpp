/*
 * Skalitz C++20 Engine — parity feed of wrist_flow.hpp and arm_stereo_rescue.hpp (test harness only)
 *
 * stdin: mode, then the numbers of that mode. Images are too large for text, so they are read, in order, from the
 * raw file named by the environment variable LPSCAM_WRIST_FLOW_IMAGES (tests/test_port_wrist_flow.py writes it).
 *   1 lk        n, then n x (w h k, k x (x y)); images: from, to (gray)          -> forward and backward tracks
 *   2 luma      n, then n x (w h); images: YUY2                                  -> CRC-32 of luma and snapshot
 *   3 refine    n, then n x (w h use_appearance use_blazepose use_shared just_locked,
 *               33 x (x y conf), 25 x (x y z conf)); images: YUY2                -> joints and flags per frame
 *   4 rescue    n, then n x (w h primary_is_left torso_z v_off ts, 33 x (x y conf), 4 x (valid ncc),
 *               4 x existing_conf); images: left, right (gray)                   -> rescued joints per frame
 *   5 bench     w h repeats, 33 x (x y conf); images: YUY2 a, b      -> ms per call, best batch of 20 and mean
 *   6 pair      w h, 33 x (x y conf) clean, 33 x (x y conf) hidden; images: YUY2 left, right, right with the arms
 *               covered                    -> StereoMatcherCpp + rescue_yuy2 on the hidden frame, per arm joint
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "../wrist_flow.hpp"
#include "../arm_stereo_rescue.hpp"

namespace wrist_flow_feed {

using namespace skalitz;

struct Input {
    std::vector<double> v;
    size_t i = 0;
    std::FILE* images = nullptr;

    Input() {
        double d = 0.0;
        while (std::scanf("%lf", &d) == 1) v.push_back(d >= 1e307 ? NAN : d);
        if (const char* path = std::getenv("LPSCAM_WRIST_FLOW_IMAGES")) images = std::fopen(path, "rb");
    }
    ~Input() { if (images) std::fclose(images); }
    Input(const Input&) = delete;
    Input& operator=(const Input&) = delete;

    double next() { return i < v.size() ? v[i++] : 0.0; }   // values >= 1e307 are NaN
    int next_int() { return static_cast<int>(std::lround(next())); }
    std::vector<uint8_t> image(size_t bytes) {
        std::vector<uint8_t> b(bytes);
        if (!images || std::fread(b.data(), 1, bytes, images) != bytes) std::fprintf(stderr, "image data missing\n");
        return b;
    }
    void landmarks(WristFlowTrackerCpp::Landmarks& p) {
        for (auto& q : p) for (float& c : q) c = static_cast<float>(next());
    }
};

inline uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t k = 0; k < n; ++k) {
        c ^= p[k];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

inline void lk(Input& in) {
    const int n = in.next_int();
    for (int t = 0; t < n; ++t) {
        const int w = in.next_int(), h = in.next_int(), k = in.next_int();
        LumaPyramidCpp a, b;
        for (LumaPyramidCpp* p : { &a, &b }) {
            const auto img = in.image(static_cast<size_t>(w) * static_cast<size_t>(h));
            std::copy(img.begin(), img.end(), p->prepare(w, h));
            p->build();
        }
        std::printf(t ? ",[" : "[");
        for (int i = 0; i < k; ++i) {
            const float x = static_cast<float>(in.next()), y = static_cast<float>(in.next());
            float fx = 0.0f, fy = 0.0f, bx = 0.0f, by = 0.0f;
            const bool f = PyrLkCpp::track(a, b, x, y, fx, fy);
            const bool r = PyrLkCpp::track(b, a, fx, fy, bx, by);
            std::printf("%s[%d,%.9g,%.9g,%d,%.9g,%.9g]", i ? "," : "", f, fx, fy, r, bx, by);
        }
        std::printf("]");
    }
}

inline void luma(Input& in) {
    const int n = in.next_int();
    for (int t = 0; t < n; ++t) {
        const int w = in.next_int(), h = in.next_int();
        const auto img = in.image(static_cast<size_t>(w) * static_cast<size_t>(h) * 2u);
        const YuyViewCpp view(img.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h));
        std::vector<uint8_t> a(static_cast<size_t>(320 * view.flow_h())), b(a.size());
        view.extract_luma(a.data());
        view.extract_snapshot(b.data());
        std::printf("%s[%u,%u]", t ? "," : "", crc32(a.data(), a.size()), crc32(b.data(), b.size()));
    }
}

inline void refine(Input& in) {
    const int n = in.next_int();
    auto trk = std::make_unique<WristFlowTrackerCpp>();
    auto other = std::make_unique<WristFlowTrackerCpp>();   // second body, runs first when the cache is shared
    auto cache = std::make_unique<WristLumaCacheCpp>();
    BodyAppearanceSignatureCpp app;
    for (int t = 0; t < n; ++t) {
        const int w = in.next_int(), h = in.next_int();
        const bool use_app = in.next() > 0.5, blaze = in.next() > 0.5, share = in.next() > 0.5, locked = in.next() > 0.5;
        WristFlowTrackerCpp::Landmarks p{};
        in.landmarks(p);
        WristFlowTrackerCpp::Joints25 j{};
        for (auto& q : j) for (double& c : q) c = in.next();
        const auto img = in.image(static_cast<size_t>(w) * static_cast<size_t>(h) * 2u);
        const YuyViewCpp view(img.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h));
        app.observe(view, p, j, locked);
        const BodyAppearanceSignatureCpp* a = use_app ? &app : nullptr;
        cache->invalidate();
        if (share) {
            auto unused = j;
            other->refine(view, p, unused, a, cache.get());
        }
        if (blaze) {
            // Same arms as C++ world landmarks; pinky / thumb start at a fixed offset of the index
            std::array<Joint3D, lm::COUNT> world{};
            static constexpr int kMap[10][2] = { { 4, 11 }, { 5, 13 }, { 6, 15 }, { 7, 19 }, { 8, 12 }, { 9, 14 },
                                                 { 10, 16 }, { 11, 20 }, { 12, 23 }, { 16, 24 } };
            for (const auto& m : kMap) {
                const auto& q = j[static_cast<size_t>(m[0])];
                world[static_cast<size_t>(m[1])] = { { -q[0], q[1], q[2] }, static_cast<float>(q[3]) };
            }
            for (int s = 0; s < 2; ++s) {
                const auto idx = world[static_cast<size_t>(19 + s)];
                world[static_cast<size_t>(17 + s)] = { idx.pos + Vec3{ 0.01, 0.02, 0.03 }, idx.conf };
                world[static_cast<size_t>(21 + s)] = { idx.pos + Vec3{ -0.01, 0.01, -0.02 }, idx.conf };
            }
            trk->refine_blazepose_33(view, p, world, a, share ? cache.get() : nullptr);
            for (const auto& m : kMap) {
                const auto& q = world[static_cast<size_t>(m[1])];
                j[static_cast<size_t>(m[0])] = { -q.pos.x, q.pos.y, q.pos.z, static_cast<double>(q.conf) };
            }
            double worst = 0.0;
            for (int s = 0; s < 2; ++s) {
                const auto& idx = world[static_cast<size_t>(19 + s)];
                worst = (std::max)(worst, (world[static_cast<size_t>(17 + s)].pos - idx.pos - Vec3{ 0.01, 0.02, 0.03 }).norm());
                worst = (std::max)(worst, (world[static_cast<size_t>(21 + s)].pos - idx.pos - Vec3{ -0.01, 0.01, -0.02 }).norm());
            }
            if (worst > 1e-9) std::fprintf(stderr, "fingers left the hand: %g\n", worst);
        } else {
            trk->refine(view, p, j, a, share ? cache.get() : nullptr);
        }
        std::printf("%s{\"skipped\":%d,\"swapped\":%d,\"assist\":[%d,%d],\"slip\":[%d,%d],"
                    "\"app\":[%d,%d,%d,%.12g,%.12g],\"joints\":[", t ? "," : "",
                    trk->last_flow_skipped(), trk->last_unswapped(), static_cast<int>(trk->last_assist(0)),
                    static_cast<int>(trk->last_assist(1)), trk->last_slipped(0), trk->last_slipped(1),
                    app.samples(), app.revalidations(), app.locked(), app.skin_vs_shirt_dist(), app.left_vs_right_dist());
        for (size_t k = 0; k < 25; ++k) {
            for (size_t c = 0; c < 4; ++c) {   // JSON has no NaN / infinity
                std::printf(c ? "," : (k ? ",[" : "["));
                if (std::isfinite(j[k][c])) std::printf("%.12g", j[k][c]); else std::printf("null");
            }
            std::printf("]");
        }
        std::printf("]}");
    }
}

inline void rescue(Input& in) {
    const int n = in.next_int();
    ArmStereoRescueCpp r;
    for (int t = 0; t < n; ++t) {
        const uint32_t w = static_cast<uint32_t>(in.next_int()), h = static_cast<uint32_t>(in.next_int());
        r.set_primary_is_geometric_left(in.next() > 0.5);
        const double z = in.next(), v_off = in.next(), ts = in.next();
        WristFlowTrackerCpp::Landmarks p{};
        in.landmarks(p);
        StereoFrameResult st{};
        std::array<double, 4> existing{};
        for (size_t i = 0; i < 4; ++i) {
            auto& o = st.joints[static_cast<size_t>(ArmStereoRescueCpp::kArmJoint[i])];
            o.valid = in.next() > 0.5;
            o.ncc = in.next();
        }
        for (double& e : existing) e = in.next();
        const auto left = in.image(static_cast<size_t>(w) * h);
        const auto right = in.image(static_cast<size_t>(w) * h);
        const auto res = r.rescue_planes(left.data(), right.data(), 1u, w, h, p, existing, z, v_off, ts);
        std::printf(t ? ",[" : "[");
        for (size_t i = 0; i < 4; ++i) {
            std::printf("%s[%d,%.12g,%.12g,%.12g,%.12g,%d]", i ? "," : "", res[i].valid, res[i].x_m, res[i].y_m,
                        res[i].z_m, res[i].conf, res[i].from_cache);
        }
        std::printf("]");
        r.remember_impl(right.data(), 1u, w, h, p, st, ts);
    }
}

/* Calls f(i) n times; best mean of a batch of 20 (the cost without other programs' load) and overall mean, in ms. */
template <typename F>
inline std::array<double, 2> time_calls(int n, F&& f) {
    double best = 1e9, total = 0.0;
    int done = 0;
    while (done < n) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 20; ++k) f(done++);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best = (std::min)(best, ms / 20.0);
        total += ms;
    }
    return { best, total / done };
}

inline void pair(Input& in) {
    const uint32_t w = static_cast<uint32_t>(in.next_int()), h = static_cast<uint32_t>(in.next_int());
    WristFlowTrackerCpp::Landmarks clean{}, hidden{};
    in.landmarks(clean);
    in.landmarks(hidden);
    const size_t bytes = static_cast<size_t>(w) * h * 2u;
    const auto left = in.image(bytes), right = in.image(bytes), covered = in.image(bytes);
    StereoMatcherCpp m;
    ArmStereoRescueCpp r;
    auto st = m.triangulate_yuy2(left.data(), right.data(), w, h, clean, 1.0);
    r.remember_clean_patches(right.data(), w, h, clean, st, 1.0);
    const double z = ArmStereoRescueCpp::player_depth(st, clean, 0.0);
    st = m.triangulate_yuy2(left.data(), covered.data(), w, h, hidden, 1.02);
    r.remember_clean_patches(covered.data(), w, h, hidden, st, 1.02);
    const int n = r.rescue_yuy2(left.data(), covered.data(), w, h, hidden, z, m.vertical_offset_px(), 1.02, st);
    std::printf("[%d,%.12g]", n, z);
    for (int j : ArmStereoRescueCpp::kArmJoint) {
        const auto& o = st.joints[static_cast<size_t>(j)];
        std::printf(",[%d,%.12g,%.12g]", o.valid, o.z_m, static_cast<double>(hidden[static_cast<size_t>(j)][2]) * o.ncc);
    }
}

inline void bench(Input& in) {
    const uint32_t w = static_cast<uint32_t>(in.next_int()), h = static_cast<uint32_t>(in.next_int());
    const int n = (std::max)(1, in.next_int());
    WristFlowTrackerCpp::Landmarks p{};
    in.landmarks(p);
    const auto a = in.image(static_cast<size_t>(w) * h * 2u);
    const auto b = in.image(static_cast<size_t>(w) * h * 2u);
    const YuyViewCpp va(a.data(), w, h), vb(b.data(), w, h);
    std::array<double, 2> ms[3]{};
    double sink = 0.0;
    int flows = 0;
    for (int mode = 0; mode < 2; ++mode) {   // 0 calm (snapshot only), 1 risky every frame (full flow)
        auto trk = std::make_unique<WristFlowTrackerCpp>();
        auto q = p;
        for (int i : { 15, 16 }) q[static_cast<size_t>(i)][2] = mode ? 0.30f : 0.95f;
        ms[mode] = time_calls(n, [&](int i) {
            WristFlowTrackerCpp::Joints25 j{};
            for (auto& c : j) c[3] = 0.9;
            trk->refine((i & 1) ? vb : va, q, j);
            flows += trk->last_flow_skipped() ? 0 : 1;
            sink += j[6][0];
        });
    }
    ArmStereoRescueCpp r;
    auto q = p;
    for (int i : { 13, 14, 15, 16 }) q[static_cast<size_t>(i)][2] = 0.40f;
    ms[2] = time_calls(n, [&](int i) {
        StereoFrameResult st{};
        sink += r.rescue_yuy2(b.data(), a.data(), w, h, q, 2.0, 0.0, i / 60.0, st);
    });
    std::printf("{\"calm_ms\":[%.6f,%.6f],\"flow_ms\":[%.6f,%.6f],\"rescue_ms\":[%.6f,%.6f],\"flows\":%d,\"sink\":%.6g}",
                ms[0][0], ms[0][1], ms[1][0], ms[1][1], ms[2][0], ms[2][1], flows, sink);
}

} // namespace wrist_flow_feed

inline int feed_wrist_flow() {
    using namespace wrist_flow_feed;
    Input in;
    std::printf("{\"out\":[");
    switch (in.next_int()) {
        case 1: lk(in); break;
        case 2: luma(in); break;
        case 3: refine(in); break;
        case 4: rescue(in); break;
        case 5: bench(in); break;
        case 6: pair(in); break;
        default: break;
    }
    std::printf("]}\n");
    return 0;
}
