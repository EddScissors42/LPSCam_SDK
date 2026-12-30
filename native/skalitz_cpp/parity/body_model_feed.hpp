/*
 * Skalitz C++20 Engine — parity feed of body_model.hpp (skalitz_parity_cli.exe --feed-body_model)
 *
 * stdin is a list of operations on one BodyModelCpp, each a code followed by its numbers; stdout is
 * {"r": [[...], ...]} with one result array per operation. See tests/test_port_body_model.py for the writer.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include "../body_model.hpp"

namespace body_model_feed {

using Model = skalitz::BodyModelCpp;

struct Input {
    std::vector<double> v;
    size_t i = 0;
    Input() {
        double d = 0.0;
        while (std::scanf("%lf", &d) == 1) v.push_back(d);
    }
    bool more() const { return i < v.size(); }
    double next() { return i < v.size() ? v[i++] : 0.0; }
    bool flag() { return next() > 0.5; }
    template <class Rows> void rows(Rows& out) { for (auto& r : out) for (double& c : r) c = next(); }
};

inline void print(const std::vector<double>& v, bool first) {
    std::printf(first ? "[" : ",[");
    for (size_t k = 0; k < v.size(); ++k) {
        if (std::isfinite(v[k])) std::printf(k ? ",%.17g" : "%.17g", v[k]);
        else std::printf(k ? ",null" : "null");
    }
    std::printf("]");
}

template <class Rows> void append(std::vector<double>& out, const Rows& rows) {
    for (const auto& r : rows) for (double c : r) out.push_back(c);
}

} // namespace body_model_feed

inline int feed_body_model() {
    using namespace body_model_feed;
    Input in;
    Model m;
    std::printf("{\"r\":[");
    bool first = true;
    while (in.more()) {
        const int op = static_cast<int>(in.next());
        std::vector<double> out;
        if (op == 1) {            // observe: dt has_norm joints[25x4] norm[33x2]
            const double dt = in.next();
            const bool has_norm = in.flag();
            Model::Skeleton j{};
            Model::Norm33 n{};
            in.rows(j);
            in.rows(n);
            m.observe(j, has_norm ? &n : nullptr, dt);
            for (int b = 0; b < Model::BONE_COUNT; ++b) {
                out.push_back(m.bone_length(static_cast<Model::Bone>(b)));
                out.push_back(m.bone_samples(static_cast<Model::Bone>(b)));
            }
            out.push_back(m.has_room_baseline_z() ? m.room_baseline_z() : -1.0);
            out.push_back(m.has_floor_y() ? m.floor_y_norm() : -1.0);
            out.push_back(m.a_pose_locked());
            out.push_back(m.just_locked_a_pose());
            out.push_back(m.dancer_switched());
        } else if (op == 2) {     // fit: p[25x3] pp[25x3] sigma[25] hidden[25] 2x(valid z conf) has_ref ref
            Model::Points p{}, pp{};
            Model::Scalars sigma{}, hidden{};
            in.rows(p);
            in.rows(pp);
            for (double& s : sigma) s = in.next();
            for (double& h : hidden) h = in.next();
            Model::StereoWrist w[2];
            for (auto& s : w) {
                s.valid = in.flag();
                s.z_m = in.next();
                s.conf = in.next();
            }
            const bool has_ref = in.flag();
            const double ref = in.next();
            const auto sign = Model::stereo_arm_z_sign(w[0], w[1], has_ref, ref);
            const auto spread = Model::make_spread(pp, &sigma);
            m.fit(p, spread, hidden, &sign);
            append(out, p);
            append(out, spread);
        } else if (op == 3) {     // complete_legs: calibrated full_body scale dt joints[25x4]
            Model::LegContext c;
            c.calibrated = in.flag();
            c.full_body_tier = in.flag();
            c.scale = in.next();
            c.dt = in.next();
            Model::Skeleton j{};
            in.rows(j);
            const auto r = m.complete_legs(j, c);
            append(out, j);
            out.push_back(r.hips_visible);
            out.push_back(r.left_visible);
            out.push_back(r.right_visible);
        } else if (op == 4) {
            m.reset();
        } else if (op == 5) {
            m.reset_transient();
        } else if (op == 6) {     // seed_floor_y: y
            out.push_back(m.seed_floor_y(in.next()));
        } else if (op == 7) {     // queries: scale fallback_torso
            const double scale = in.next();
            const double torso = in.next();
            double thigh = 0.0, calf = 0.0;
            m.leg_lengths(torso, scale, thigh, calf);
            out = { m.hand_length(Model::LEFT, scale), m.hand_length(Model::RIGHT, scale), thigh, calf,
                    m.composite_height_m() };
        } else if (op == 8) {     // rescale_bones: ratio
            m.rescale_bones(in.next());
        } else {
            std::fprintf(stderr, "body_model feed: unknown operation %d\n", op);
            return 2;
        }
        print(out, first);
        first = false;
    }
    std::printf("]}\n");
    return 0;
}
