/*
 * Skalitz C++20 Engine — Stereo Limb-Depth Fusion (gated per-joint stereo bias filter)
 *
 * Port of `skalitz.kinematics.calibration.SkeletonCalibrator._fuse_limb_depth` (+ `_learn_limb_scatter`,
 * `stereo_sigma`), the uncertainty-fusion path the Python PlayerSlot uses.
 *
 * The network (BlazePose) depth stays the measurement. Stereo only teaches a slowly varying per-joint bias
 * (the error of the monocular arm depth) for the elbows and wrists; the hand (index / pinky / thumb) carries the
 * wrist's bias. Each reading is weighed by its own triangulation variance times a learned scatter factor (third
 * difference of the readings), and readings that neither source allows (background bleed-through) fade out
 * through the "oddity" down-weighting. sqrt(bias variance) is what is handed to the IMM as depth sigma: it says
 * how well the offset is known, not the per-frame tremor.
 *
 * Kinect v2 (Python) -> BlazePose 33 (C++) mapping of the fused joints:
 *   ElbowLeft 5 -> LEFT_ELBOW 13, WristLeft 6 -> LEFT_WRIST 15, ElbowRight 9 -> RIGHT_ELBOW 14,
 *   WristRight 10 -> RIGHT_WRIST 16, HandLeft 7 -> LEFT_INDEX 19 (+ LEFT_PINKY 17, LEFT_THUMB 21),
 *   HandRight 11 -> RIGHT_INDEX 20 (+ RIGHT_PINKY 18, RIGHT_THUMB 22).
 *
 * Reference depth: Python uses the median stereo Z of the torso joints as `ref_torso_z` and compares it with the
 * network depth relative to the hip origin. The C++ helper uses the same joints (nose ~ Head, shoulders, hips,
 * same conf >= 0.55 and 0.8..4.5 m gates) but subtracts each joint's own network depth first, so the reference is
 * the stereo depth of the network origin (hip midpoint) and a forward lean does not shift every arm's bias.
 * The core `fuse()` takes the reference explicitly and is numerically identical to the Python method.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "vec3.hpp"
#include "stereo_matcher.hpp"

namespace skalitz {

class LimbDepthFusionCpp {
public:
    static constexpr int kLimbs = 4;

    // Exact constants from skalitz/kinematics/calibration.py (SkeletonCalibrator)
    static constexpr double kDisparitySigmaPx = 0.30;
    static constexpr double kStereoFloorM     = 0.015;
    static constexpr double kLimbBiasSigmaM   = 0.12;
    static constexpr double kLimbBiasTauS     = 0.25;
    static constexpr double kLimbScatterTauS  = 1.5;
    static constexpr double kLimbScatterMax   = 100.0;
    static constexpr double kThirdDiffToSigma = 3.57;
    static constexpr double kStereoFb1280     = 65.53;  // Python `stereo_fb`: 815 px * 0.0804 m at 1280 px

    // Python gates
    static constexpr double kMinReadingZ   = 0.6;
    static constexpr double kMaxReadingZ   = 4.5;
    static constexpr double kMinRelZ       = -0.95;
    static constexpr double kMaxRelZ       = 0.80;
    static constexpr double kRefMinConf    = 0.55;
    static constexpr double kRefMinZ       = 0.8;
    static constexpr double kRefMaxZ       = 4.5;
    static constexpr double kHandSigmaAddM = 0.01;

    // Fused joints in Python dict order (5, 6, 9, 10)
    static constexpr std::array<int, kLimbs> kLimbJoint = {
        lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::RIGHT_ELBOW, lm::RIGHT_WRIST
    };

    struct Reading {
        bool   valid = false;
        double z_m   = 0.0;
        double conf  = 0.0;   // Python reading[3]: landmark confidence * ZNCC score
    };

    LimbDepthFusionCpp() { reset(); }

    void reset() {
        bias_.fill(0.0);
        bias_var_.fill(kLimbBiasSigmaM * kLimbBiasSigmaM);
        scatter_.fill(1.0);
        has_sigma_.fill(false);
        sigma_.fill(0.0);
        reads_n_.fill(0);
        reads_.fill({ 0.0, 0.0, 0.0, 0.0 });
        has_rough_.fill(false);
        rough_.fill(0.0);
        has_last_ref_ = false;
        last_ref_ = 0.0;
    }

    void set_stereo_fb(double fb) { if (std::isfinite(fb) && fb > 1.0) stereo_fb_ = fb; }
    double stereo_fb() const { return stereo_fb_; }

    double bias(int i) const { return bias_[static_cast<size_t>(i)]; }
    double bias_var(int i) const { return bias_var_[static_cast<size_t>(i)]; }
    double scatter(int i) const { return scatter_[static_cast<size_t>(i)]; }
    bool   has_sigma(int i) const { return has_sigma_[static_cast<size_t>(i)]; }
    double sigma(int i) const { return sigma_[static_cast<size_t>(i)]; }

    /* Standard deviation (m) of a triangulated depth: grows with Z^2 and with a poor match (Python stereo_sigma). */
    double stereo_sigma(double z_m, double conf) const {
        const double quality = (std::min)(1.0, (std::max)(0.2, conf));
        return std::hypot(kStereoFloorM, z_m * z_m / stereo_fb_ * kDisparitySigmaPx / (quality * quality));
    }

    /*
     * Exact port of `_fuse_limb_depth(joints, stereo_depths, ref_torso_z, origin_z, gain, dt)`.
     * `net_z[i]` is the network depth of kLimbJoint[i] (Python joints[j][2]); `dt` is the clamped frame time.
     */
    void fuse(
        const std::array<double, kLimbs>& net_z,
        const std::array<Reading, kLimbs>& readings,
        bool has_ref,
        double ref_torso_z,
        double origin_z,
        double gain,
        double dt
    ) {
        const double keep = std::exp(-dt / kLimbBiasTauS);
        const double prior = kLimbBiasSigmaM * kLimbBiasSigmaM;
        has_sigma_.fill(false);
        for (int i = 0; i < kLimbs; ++i) {
            double b = bias_[i] * keep;
            double var = keep * keep * bias_var_[i] + (1.0 - keep * keep) * prior;
            const Reading& rd = readings[i];
            if (has_ref && rd.valid && std::isfinite(rd.z_m) && std::isfinite(rd.conf) && std::isfinite(net_z[i]) &&
                rd.z_m >= kMinReadingZ && rd.z_m <= kMaxReadingZ &&
                (rd.z_m - ref_torso_z) >= kMinRelZ && (rd.z_m - ref_torso_z) <= kMaxRelZ) {
                const double surprise = (rd.z_m - ref_torso_z) - (net_z[i] - origin_z) * gain - b;
                const double model_sigma = stereo_sigma(rd.z_m, rd.conf);
                learn_scatter(i, rd.z_m - ref_torso_z, model_sigma, dt);
                double noise = model_sigma * model_sigma * scatter_[i];
                // A reading far from what both sources allow is probably the background: let it fade out
                const double oddity = surprise * surprise / (4.0 * (var + noise));
                if (oddity > 1.0) noise *= oddity * oddity;
                const double k = var / (var + noise);
                b += k * surprise;
                var *= 1.0 - k;
                has_sigma_[i] = true;
                sigma_[i] = std::sqrt(var);
            }
            bias_[i] = b;
            bias_var_[i] = var;
        }
    }

    /*
     * Reference depth for this frame (stereo depth of the network hip origin): median over the torso joints of
     * (stereo z - (network z - origin z) * gain). Keeps the last value when this frame has no torso joint, like
     * Python's `_last_raw_torso_z`. Returns false when no reference was ever seen.
     */
    bool reference_depth(
        const StereoFrameResult& st,
        const std::array<Joint3D, lm::COUNT>& world,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_xyc,
        double origin_z,
        double gain,
        double& out_ref
    ) {
        static constexpr int kTorso[5] = {
            lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_HIP, lm::RIGHT_HIP
        };
        std::array<double, 5> vals{};
        int n = 0;
        if (st.has_stereo_depth) {
            for (int j : kTorso) {
                const auto& o = st.joints[j];
                if (!o.valid || !std::isfinite(o.z_m) || !std::isfinite(world[j].pos.z)) continue;
                const double conf = static_cast<double>(lm_xyc[j][2]) * o.ncc;
                if (!(conf >= kRefMinConf) || o.z_m < kRefMinZ || o.z_m > kRefMaxZ) continue;
                vals[static_cast<size_t>(n++)] = o.z_m - (world[j].pos.z - origin_z) * gain;
            }
        }
        if (n > 0) {
            std::sort(vals.begin(), vals.begin() + n);
            last_ref_ = (n % 2) ? vals[static_cast<size_t>(n / 2)]
                                : 0.5 * (vals[static_cast<size_t>(n / 2 - 1)] + vals[static_cast<size_t>(n / 2)]);
            has_last_ref_ = true;
        }
        out_ref = last_ref_;
        return has_last_ref_;
    }

    /*
     * Pipeline step: fuses this frame's stereo into the arm biases and applies them to the network depth of the
     * elbows, wrists and hands only (every other joint keeps its network Z). Fills depth_sigma for the joints that
     * had a stereo reading this frame (hands: wrist sigma + 1 cm). Returns true when any sigma was set.
     */
    bool apply_blazepose_33(
        std::array<Joint3D, lm::COUNT>& world,
        const StereoFrameResult& st,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_xyc,
        uint32_t width,
        double dt,
        std::array<double, lm::COUNT>& depth_sigma
    ) {
        constexpr double kGain = 1.0;   // world landmarks are already metric; Python's scale*depth_gain is 1 here
        dt = std::clamp(dt, 0.004, 0.25);
        if (width > 0u) {
            set_stereo_fb(kPs4NominalFocal1280 * (static_cast<double>(width) / kPs4NominalRefW) * kPs4StereoBaselineM);
        }
        const double origin_z = 0.5 * (world[lm::LEFT_HIP].pos.z + world[lm::RIGHT_HIP].pos.z);
        double ref = 0.0;
        const bool has_ref = std::isfinite(origin_z) && reference_depth(st, world, lm_xyc, origin_z, kGain, ref);

        std::array<double, kLimbs> net_z{};
        std::array<Reading, kLimbs> rd{};
        for (int i = 0; i < kLimbs; ++i) {
            const int j = kLimbJoint[i];
            net_z[i] = world[j].pos.z;
            const auto& o = st.joints[j];
            if (st.has_stereo_depth || o.valid) {
                rd[i].valid = o.valid;
                rd[i].z_m = o.z_m;
                rd[i].conf = static_cast<double>(lm_xyc[j][2]) * o.ncc;
            }
        }
        fuse(net_z, rd, has_ref, ref, std::isfinite(origin_z) ? origin_z : 0.0, kGain, dt);

        // Elbows / wrists get their own bias; the hand joints carry their wrist's bias
        static constexpr int kLeftHand[3]  = { lm::LEFT_INDEX,  lm::LEFT_PINKY,  lm::LEFT_THUMB  };
        static constexpr int kRightHand[3] = { lm::RIGHT_INDEX, lm::RIGHT_PINKY, lm::RIGHT_THUMB };
        bool any = false;
        for (int i = 0; i < kLimbs; ++i) {
            const int j = kLimbJoint[i];
            world[j].pos.z += bias_[i];
            if (has_sigma_[i]) {
                depth_sigma[j] = sigma_[i];
                any = true;
            }
        }
        for (int side = 0; side < 2; ++side) {
            const int wi = side == 0 ? 1 : 3;   // LEFT_WRIST / RIGHT_WRIST slot
            const int* hand = side == 0 ? kLeftHand : kRightHand;
            for (int k = 0; k < 3; ++k) {
                world[hand[k]].pos.z += bias_[wi];
                if (has_sigma_[wi]) depth_sigma[hand[k]] = sigma_[wi] + kHandSigmaAddM;
            }
        }
        return any;
    }

private:
    void learn_scatter(int i, double rel_z, double model_sigma, double dt) {
        auto& r = reads_[i];
        if (reads_n_[i] < 4) {
            r[static_cast<size_t>(reads_n_[i]++)] = rel_z;
        } else {
            r = { r[1], r[2], r[3], rel_z };
        }
        if (reads_n_[i] < 4) return;
        const double rough = (std::min)(0.8, std::fabs(r[3] - 3.0 * r[2] + 3.0 * r[1] - r[0]));
        if (!has_rough_[i]) {
            rough_[i] = rough;
            has_rough_[i] = true;
        } else {
            rough_[i] += (1.0 - std::exp(-dt / kLimbScatterTauS)) * (rough - rough_[i]);
        }
        const double seen_sigma = rough_[i] / kThirdDiffToSigma;
        const double ratio = seen_sigma / (std::max)(model_sigma, 1e-3);
        scatter_[i] = (std::min)(kLimbScatterMax, (std::max)(1.0, ratio * ratio));
    }

    double stereo_fb_ = kStereoFb1280;
    std::array<double, kLimbs> bias_{};
    std::array<double, kLimbs> bias_var_{};
    std::array<double, kLimbs> scatter_{};
    std::array<bool, kLimbs>   has_sigma_{};
    std::array<double, kLimbs> sigma_{};
    std::array<int, kLimbs>    reads_n_{};
    std::array<std::array<double, 4>, kLimbs> reads_{};
    std::array<bool, kLimbs>   has_rough_{};
    std::array<double, kLimbs> rough_{};
    bool   has_last_ref_ = false;
    double last_ref_ = 0.0;
};

} // namespace skalitz
