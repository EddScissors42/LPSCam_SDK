/*
 * Parity feed for skeleton_calibration.hpp (`skalitz_parity_cli.exe --feed-calibration`).
 *
 * stdin: mode height_on depth_on pitch_on has_seed seed_deg n, then n frames:
 *   mode 0 (Kinect-25 core):  reset ankles_in_frame hips_visible composite root_depth dt,
 *                             25 x (x y z conf), 25 x (valid y_m z_m conf)
 *     The limb fusion runs between scale_and_gain() and level_and_damp_head() exactly as in the pipeline, with
 *     gain 1.0 on the already scaled skeleton and Python's raw torso depth as the reference.
 *   mode 1 (BlazePose-33):    composite root_depth, 33 x (x y z conf), 33 x (image x, image y),
 *                             33 x (valid y_m z_m ncc)
 * A number written as `nan` / `inf` is read as such. SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>
#include <cstdio>
#include <vector>

#include "../limb_depth_fusion.hpp"
#include "../skeleton_calibration.hpp"

namespace calibration_feed_detail {

struct Reader {
    std::vector<double> v;
    size_t i = 0;
    Reader() {
        double d = 0.0;
        while (std::scanf("%lf", &d) == 1) v.push_back(d);
    }
    double next() { return i < v.size() ? v[i++] : 0.0; }
    bool flag() { return next() > 0.5; }
};

inline void num(double d) {
    if (std::isfinite(d)) std::printf("%.17g", d);
    else std::printf("null");
}

inline void state(const skalitz::SkeletonCalibrationCpp& c) {
    double torso = 0.0;
    const bool has_torso = c.raw_torso_z(torso);
    std::printf(",\"scale\":%.17g,\"tier\":%d,\"cal\":%d,\"samples\":%d,\"pitch\":%.17g,\"lean\":%.17g,\"seeded\":%d,"
                "\"gain\":%.17g,\"torso_z\":%.17g}",
                c.scale(), static_cast<int>(c.tier()), c.is_calibrated() ? 1 : 0, c.scale_samples(),
                c.camera_pitch_rad(), c.torso_lean_m(), c.pitch_seeded() ? 1 : 0, c.limb_gain(),
                has_torso ? torso : -1.0);
}

} // namespace calibration_feed_detail

inline int feed_calibration() {
    using namespace skalitz;
    using Cal = SkeletonCalibrationCpp;
    calibration_feed_detail::Reader r;
    const auto num = calibration_feed_detail::num;
    const bool blaze = r.flag();
    Cal cal;
    cal.set_height_scale_enabled(r.flag());
    cal.set_depth_gain_enabled(r.flag());
    cal.set_pitch_leveling_enabled(r.flag());
    const bool has_seed = r.flag();
    const double seed = r.next();
    if (has_seed) cal.seed_camera_pitch_deg(seed);
    const int n = static_cast<int>(r.next());
    LimbDepthFusionCpp fusion;

    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        std::printf(t ? ",{\"j\":[" : "{\"j\":[");
        if (!blaze) {
            if (r.flag()) {
                cal.reset();
                fusion.reset();
            }
            const bool ankles = r.flag();
            const bool hips = r.flag();
            const double composite = r.next();
            const double root = r.next();
            const double dt = r.next();
            Cal::Joints25 j{};
            for (auto& p : j) {
                p.x = r.next(); p.y = r.next(); p.z = r.next(); p.conf = r.next();
            }
            Cal::Stereo25 st{};
            for (auto& s : st) {
                s.valid = r.flag(); s.y_m = r.next(); s.z_m = r.next(); s.conf = r.next();
            }
            cal.calibrate_frame(j, ankles, hips, composite);
            cal.begin_transform(j, st);
            cal.scale_and_gain(j);

            static constexpr std::array<size_t, 4> kLimb = { 5, 6, 9, 10 };
            std::array<double, 4> net{};
            std::array<LimbDepthFusionCpp::Reading, 4> rd{};
            for (size_t i = 0; i < 4; ++i) {
                const auto& s = st[kLimb[i]];
                net[i] = j[kLimb[i]].z;
                rd[i] = { s.valid, s.z_m, s.conf };
            }
            double ref = 0.0;
            const bool has_ref = cal.raw_torso_z(ref);
            fusion.fuse(net, rd, has_ref, ref, 0.0, 1.0, dt);
            for (size_t i = 0; i < 4; ++i) j[kLimb[i]].z += fusion.bias(static_cast<int>(i));
            j[7].z += fusion.bias(1);
            j[11].z += fusion.bias(3);

            cal.level_and_damp_head(j, root);
            for (size_t i = 0; i < j.size(); ++i) {
                std::printf(i ? ",[" : "[");
                num(j[i].x); std::printf(","); num(j[i].y); std::printf(","); num(j[i].z);
                std::printf("]");
            }
        } else {
            const double composite = r.next();
            const double root = r.next();
            std::array<Joint3D, lm::COUNT> w{};
            std::array<std::array<float, 3>, lm::COUNT> xyc{};
            StereoFrameResult st{};
            for (auto& p : w) {
                p.pos.x = r.next(); p.pos.y = r.next(); p.pos.z = r.next();
                p.conf = static_cast<float>(r.next());
            }
            for (size_t i = 0; i < w.size(); ++i) {
                const float x = static_cast<float>(r.next());
                const float y = static_cast<float>(r.next());
                xyc[i] = { x, y, w[i].conf };
            }
            for (auto& o : st.joints) {
                o.valid = r.flag(); o.y_m = r.next(); o.z_m = r.next(); o.ncc = r.next();
            }
            cal.observe_blazepose_33(w, xyc, st, composite);
            cal.scale_and_gain_33(w);
            cal.level_and_damp_head_33(w, root);
            for (size_t i = 0; i < w.size(); ++i) {
                std::printf(i ? ",[" : "[");
                num(w[i].pos.x); std::printf(","); num(w[i].pos.y); std::printf(","); num(w[i].pos.z);
                std::printf("]");
            }
        }
        std::printf("]");
        calibration_feed_detail::state(cal);
    }
    std::printf("]}\n");
    return 0;
}
