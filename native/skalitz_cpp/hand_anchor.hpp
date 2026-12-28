/*
 * Skalitz C++20 Engine — Anatomical Hand Anchor & Arm Flexion Guard
 *
 * Direct C++20 port of `skalitz.kinematics.pose_filters.HandAnchorFilter` and
 * `UnifiedSkeletonEstimator._limit_arm` elbow/hand anatomical guards.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "vec3.hpp"

namespace skalitz {

class HandAnchorFilterCpp {
public:
    static constexpr double kDefaultHandLengthM = 0.12;
    static constexpr double kMinElbowCos        = -0.87; // ~150 deg max elbow flexion

    explicit HandAnchorFilterCpp(double hand_length_m = kDefaultHandLengthM)
        : hand_length_(hand_length_m) {}

    /*
     * Applies exact HandAnchorFilter math to a single (elbow, wrist, hand) triplet.
     * Matches `skalitz.kinematics.pose_filters.HandAnchorFilter.apply` identically.
     */
    Joint3D guard_hand_triplet(
        const Joint3D& el,
        const Joint3D& wr,
        const Joint3D& hd,
        double learned_hand_length = -1.0
    ) const {
        double eff_len = hand_length_;
        double min_len = (std::max)(0.04, eff_len * 0.40);
        double max_len = (std::max)(0.16, eff_len * 1.35);
        if (learned_hand_length >= 0.045 && learned_hand_length <= 0.16) {
            eff_len = learned_hand_length;
            min_len = (std::max)(0.04, eff_len * 0.68);
            max_len = (std::max)(0.09, eff_len * 1.28);
        }

        const Vec3 forearm = wr.pos - el.pos;
        const double dist = forearm.norm();
        if (dist <= 0.001) return hd;

        const Vec3 u = forearm / dist;
        const Joint3D extrapolated{
            wr.pos + u * eff_len,
            (std::max)(hd.conf, wr.conf)
        };

        const double hand_conf = static_cast<double>(hd.conf);
        if (hand_conf < 0.30) {
            return extrapolated;
        }

        const Vec3 hvec = hd.pos - wr.pos;
        const double h_dist = hvec.norm();
        Joint3D clamped = hd;
        if (h_dist < 1e-4) {
            clamped = extrapolated;
        } else {
            const Vec3 hu = hvec / h_dist;
            const double align = dot(u, hu);
            if (h_dist < min_len || h_dist > max_len) {
                const double target_len = std::clamp(h_dist, min_len, max_len);
                clamped.pos = wr.pos + hu * target_len;
                clamped.conf = static_cast<float>((std::max)(hand_conf, static_cast<double>(wr.conf) * 0.90));
            }
            // Pull back anatomically impossible backward wrist folds (> ~98 deg)
            if (align < -0.15) {
                const double pull = (std::min)(1.0, (-0.15 - align) / 0.70);
                clamped.pos = lerp(clamped.pos, extrapolated.pos, pull);
                clamped.conf = static_cast<float>(
                    clamped.conf + (extrapolated.conf - clamped.conf) * pull
                );
            } else if (align < 0.20 && hand_conf < 0.60) {
                const double soft_pull = std::clamp(
                    ((0.20 - align) / 0.35) * ((0.60 - hand_conf) / 0.30) * 0.28,
                    0.0,
                    0.28
                );
                clamped.pos = lerp(clamped.pos, extrapolated.pos, soft_pull);
                clamped.conf = static_cast<float>(
                    clamped.conf + (extrapolated.conf - clamped.conf) * soft_pull
                );
            }
        }

        const double blend = std::clamp((hand_conf - 0.30) / 0.35, 0.0, 1.0);
        Joint3D out;
        out.pos = lerp(extrapolated.pos, clamped.pos, blend);
        const double b_conf = extrapolated.conf + (clamped.conf - extrapolated.conf) * blend;
        out.conf = static_cast<float>((std::max)(b_conf, static_cast<double>(wr.conf) * 0.90));
        return out;
    }

    /*
     * Applies anatomical hand anchor extrapolation & elbow-flexion guard across all
     * 33 BlazePose metric world landmarks (index, pinky, thumb anchored to forearm).
     */
    void apply_blazepose_33(std::array<Joint3D, lm::COUNT>& joints) const {
        struct ArmSpec { int sh; int el; int wr; int idx; int pinky; int thumb; };
        static constexpr ArmSpec kArms[2] = {
            { lm::LEFT_SHOULDER,  lm::LEFT_ELBOW,  lm::LEFT_WRIST,  lm::LEFT_INDEX,  lm::LEFT_PINKY,  lm::LEFT_THUMB  },
            { lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_INDEX, lm::RIGHT_PINKY, lm::RIGHT_THUMB }
        };

        for (const auto& a : kArms) {
            // Guard physically impossible >150 deg elbow hyper-flexion collapse
            Vec3 upper = joints[a.el].pos - joints[a.sh].pos;
            Vec3 lower = joints[a.wr].pos - joints[a.el].pos;
            Vec3 u_up, u_lo;
            if (try_unit(upper, u_up, 0.05) && try_unit(lower, u_lo, 0.05)) {
                const double c = dot(u_up, u_lo);
                if (c < kMinElbowCos) {
                    // Gently open forearm back toward the ~150 deg anatomical limit
                    const double lo_len = lower.norm();
                    Vec3 perp = u_lo - u_up * c;
                    Vec3 u_perp;
                    if (try_unit(perp, u_perp, 1e-4)) {
                        const double sin_lim = std::sqrt((std::max)(0.0, 1.0 - kMinElbowCos * kMinElbowCos));
                        const Vec3 fixed_dir = u_up * kMinElbowCos + u_perp * sin_lim;
                        joints[a.wr].pos = joints[a.el].pos + fixed_dir * lo_len;
                    }
                }
            }

            // Guard primary hand tip (index) + auxiliary fingers (pinky, thumb)
            joints[a.idx]   = guard_hand_triplet(joints[a.el], joints[a.wr], joints[a.idx]);
            joints[a.pinky] = guard_hand_triplet(joints[a.el], joints[a.wr], joints[a.pinky], 0.11);
            joints[a.thumb] = guard_hand_triplet(joints[a.el], joints[a.wr], joints[a.thumb], 0.075);
        }
    }

private:
    double hand_length_ = kDefaultHandLengthM;
};

} // namespace skalitz
