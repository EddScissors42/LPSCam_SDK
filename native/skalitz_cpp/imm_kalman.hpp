/*
 * Skalitz C++20 Engine — Unified 3-Model IMM Kalman Skeleton Estimator
 *
 * Direct C++20 port of `skalitz.kinematics.skeleton_estimator.UnifiedSkeletonEstimator`:
 *   - 3 simultaneous motion models (still: 0.0043, dancing: 6.7, explosive: 77.0 m^2/s^3)
 *   - Third-difference adaptive camera & per-joint depth roughness estimation
 *   - Arm & leg visibility evidence + torso-carried hidden-limb decay
 *   - Stereo depth_sigma fusion (per-joint)
 *   - 2-frame outlier confirmation gate (rejects 1-frame glitches, passes real hits)
 *   - Jolt absorber, Rest Arm/Leg Depth hold, and adaptive Kinect-style Jitter Radius
 *   - Dedicated lightweight One-Euro 2D landmark smoother for rock-solid visual skeleton
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

#include "vec3.hpp"

namespace skalitz {

class UnifiedSkeletonEstimatorCpp {
public:
    static constexpr int kModels = 3;
    static constexpr int kJoints = lm::COUNT; // 33 BlazePose joints

    // Exact calibrated constants from skalitz/kinematics/skeleton_estimator.py
    static constexpr std::array<double, kModels> kAccelPsd = { 0.0043, 6.7, 77.0 };
    static constexpr double kAccelPsdZScale      = 0.57;
    static constexpr double kModelSwitchHz       = 1.6;

    static constexpr double kSigmaXY             = 0.013;
    static constexpr double kSigmaZ              = 0.021;
    static constexpr double kExtremitySigmaScale = 1.30;
    static constexpr double kFullConf            = 0.75;
    static constexpr double kHiddenSigmaGain     = 40.0;

    static constexpr double kNoiseReference      = 0.011;
    static constexpr double kNoiseTau            = 1.0;
    static constexpr double kMaxNoiseScale       = 3.0;
    static constexpr double kZNoiseTau           = 2.0;
    static constexpr double kZNoiseMax           = 5.0;
    static constexpr double kZRoughClip          = 0.6;
    static constexpr double kZTrustSpeed         = 0.5;

    static constexpr double kJitterK             = 2.5;
    static constexpr double kJitterMinM          = 0.006;
    static constexpr double kJitterMaxM          = 0.05;
    static constexpr double kJitterLearnSpeed    = 0.6;
    static constexpr double kJitterTau           = 3.0;

    static constexpr double kArmZFc              = 0.6;
    static constexpr double kArmZBeta            = 3.0;
    static constexpr double kArmZRestM           = 0.05;
    static constexpr double kArmZRestTau         = 0.8;
    static constexpr double kArmZMoveSpeed       = 0.35;

    static constexpr double kLegZFc              = 0.5;
    static constexpr double kLegZBeta            = 2.5;
    static constexpr double kLegZRestM           = 0.055;
    static constexpr double kLegZRestTau         = 0.9;
    static constexpr double kLegZMoveSpeed       = 0.30;

    static constexpr double kOutlierD2           = 4.0;
    static constexpr double kHiddenMotionTau     = 0.14;
    static constexpr double kMaxJolt             = 4.1;
    static constexpr double kJoltTau             = 0.030;
    static constexpr double kJoltSpeedGain       = 1.8;

    explicit UnifiedSkeletonEstimatorCpp(double base_alpha = 0.75)
        : base_alpha_(base_alpha) {
        reset();
    }

    void reset() {
        initialized_ = false;
        noise_scale_ = 1.0;
        has_noise_rough_ = false;
        noise_rough_ = 0.0;
        has_z_rough_ = false;
        z_noise_scale_.fill(1.0);
        z_rough_.fill(0.0);
        xy_rough_.fill(0.0);
        was_outlier_.fill(false);
        recent_.clear();
        jolt_.fill({ 0.0, 0.0, 0.0 });
        has_jit_ = false;
        has_jit_rough_ = false;
        jitter_radius_.fill(kJitterMinM);
        has_az_ = false;
        has_lz_ = false;
        has_2d_ = false;
    }

    double noise_scale() const { return noise_scale_; }

    /*
     * Runs one full 3-model IMM Kalman fusion step on the 33 metric 3D joints.
     * `depth_sigma_m[j] > 0` provides real stereo depth uncertainty for joint j.
     */
    std::array<Joint3D, kJoints> apply_3d(
        const std::array<Joint3D, kJoints>& joints,
        double dt_sec,
        const std::array<double, kJoints>* depth_sigma_m = nullptr
    ) {
        dt_sec = std::clamp(dt_sec, 0.004, 0.25);

        if (!initialized_) {
            init_state(joints);
            return joints;
        }

        std::array<Vec3, kJoints> z{};
        std::array<double, kJoints> conf{};
        for (int j = 0; j < kJoints; ++j) {
            z[j] = joints[j].pos;
            conf[j] = std::clamp(static_cast<double>(joints[j].conf), 0.0, 1.0);
        }

        // Arm & leg visibility evidence
        std::array<double, kJoints> trust = conf;
        apply_limb_evidence(trust, conf);

        observe_noise(z, dt_sec);

        std::array<Vec3, kJoints> sigma{};
        compute_measurement_sigma(trust, depth_sigma_m, sigma);

        std::array<double, kJoints> hidden{};
        for (int j = 0; j < kJoints; ++j) {
            hidden[j] = std::clamp((0.50 - trust[j]) / 0.25, 0.0, 1.0);
        }

        mix_models(dt_sec);
        predict(dt_sec, hidden);
        update(z, sigma, dt_sec);

        std::array<Vec3, kJoints> x_comb{}, v_comb{}, pp_comb{}, vv_comb{};
        combined(x_comb, v_comb, pp_comb, vv_comb);

        std::array<Vec3, kJoints> out = absorb_jolts(x_comb, v_comb, dt_sec);
        rest_arm_depth(out, dt_sec);
        rest_leg_depth(out, dt_sec);
        jitter_radius(out, v_comb, dt_sec);

        std::array<Joint3D, kJoints> res{};
        for (int j = 0; j < kJoints; ++j) {
            res[j].pos = out[j];
            const bool is_arm_hidden = (hidden[j] > 0.0 && j >= lm::LEFT_ELBOW && j <= lm::RIGHT_THUMB);
            res[j].conf = is_arm_hidden ? (std::max)(joints[j].conf, 0.32f) : joints[j].conf;
        }
        return res;
    }

    /*
     * Smooths normalized 2D+Z display landmarks (One-Euro + soft jitter floor) so
     * visual skeleton joints stay silky-smooth at rest and snap instantly on fast moves.
     */
    void smooth_normalized_2d(
        std::array<std::array<float, 5>, kJoints>& lm_xycvp,
        double dt_sec
    ) {
        dt_sec = std::clamp(dt_sec, 0.004, 0.20);
        if (!has_2d_) {
            for (int j = 0; j < kJoints; ++j) {
                prev_2d_[j] = { lm_xycvp[j][0], lm_xycvp[j][1], lm_xycvp[j][2] };
                vel_2d_[j]  = { 0.0, 0.0, 0.0 };
            }
            has_2d_ = true;
            return;
        }

        const double alpha_d = cutoff_alpha(1.2, dt_sec);
        for (int j = 0; j < kJoints; ++j) {
            const float vis = lm_xycvp[j][3];
            const Vec3 raw{ lm_xycvp[j][0], lm_xycvp[j][1], lm_xycvp[j][2] };
            if (vis < 0.20f) {
                // Coast gently toward last position when hidden
                prev_2d_[j] = lerp(prev_2d_[j], raw, 0.15);
                lm_xycvp[j][0] = static_cast<float>(prev_2d_[j].x);
                lm_xycvp[j][1] = static_cast<float>(prev_2d_[j].y);
                lm_xycvp[j][2] = static_cast<float>(prev_2d_[j].z);
                continue;
            }
            const Vec3 inst_v = (raw - prev_2d_[j]) / dt_sec;
            vel_2d_[j] = vel_2d_[j] + (inst_v - vel_2d_[j]) * alpha_d;
            const double spd_xy = std::hypot(vel_2d_[j].x, vel_2d_[j].y);
            const double fc_xy = 1.6 + 6.5 * spd_xy;
            const double fc_z  = 1.1 + 3.0 * std::fabs(vel_2d_[j].z);
            const double axy = cutoff_alpha(fc_xy, dt_sec);
            const double az  = cutoff_alpha(fc_z, dt_sec);

            // Micro-jitter deadzone in normalized image space (~2.5 px at 1280w)
            const double dx = raw.x - prev_2d_[j].x;
            const double dy = raw.y - prev_2d_[j].y;
            const double step_xy = std::hypot(dx, dy);
            const double jit_keep = (std::min)(1.0, step_xy / 0.0028);

            prev_2d_[j].x += dx * axy * (0.25 + 0.75 * jit_keep);
            prev_2d_[j].y += dy * axy * (0.25 + 0.75 * jit_keep);
            prev_2d_[j].z += (raw.z - prev_2d_[j].z) * az;

            lm_xycvp[j][0] = static_cast<float>(prev_2d_[j].x);
            lm_xycvp[j][1] = static_cast<float>(prev_2d_[j].y);
            lm_xycvp[j][2] = static_cast<float>(prev_2d_[j].z);
        }
    }

private:
    static inline double cutoff_alpha(double fc_hz, double dt) {
        const double tau = 1.0 / (2.0 * kPi * (std::max)(0.05, fc_hz));
        return 1.0 / (1.0 + tau / dt);
    }

    static inline bool is_extremity(int j) {
        return (j >= lm::LEFT_WRIST && j <= lm::RIGHT_THUMB) ||
               (j >= lm::LEFT_ANKLE && j <= lm::RIGHT_FOOT_INDEX);
    }

    static void apply_limb_evidence(std::array<double, kJoints>& trust, const std::array<double, kJoints>& conf) {
        constexpr std::pair<int, int> kArmPairs[2] = {
            { lm::LEFT_ELBOW, lm::LEFT_WRIST },
            { lm::RIGHT_ELBOW, lm::RIGHT_WRIST }
        };
        for (auto [el, wr] : kArmPairs) {
            const double doubt = std::clamp((0.65 - conf[el]) / 0.15, 0.0, 1.0);
            trust[el] -= doubt * (std::max)(0.0, conf[el] - (conf[wr] + 0.05));
        }
        constexpr std::pair<int, int> kLegPairs[2] = {
            { lm::LEFT_KNEE, lm::LEFT_ANKLE },
            { lm::RIGHT_KNEE, lm::RIGHT_ANKLE }
        };
        for (auto [kn, ak] : kLegPairs) {
            const double doubt = std::clamp((0.65 - conf[kn]) / 0.15, 0.0, 1.0);
            trust[kn] -= doubt * (std::max)(0.0, conf[kn] - (conf[ak] + 0.05));
        }
    }

    void init_state(const std::array<Joint3D, kJoints>& joints) {
        for (int j = 0; j < kJoints; ++j) {
            prev_meas_[j] = joints[j].pos;
            out_[j] = joints[j].pos;
            for (int m = 0; m < kModels; ++m) {
                x_[m][j]  = joints[j].pos;
                v_[m][j]  = { 0.0, 0.0, 0.0 };
                pp_[m][j] = { kSigmaZ * kSigmaZ, kSigmaZ * kSigmaZ, kSigmaZ * kSigmaZ };
                pv_[m][j] = { 0.0, 0.0, 0.0 };
                vv_[m][j] = { 1.0, 1.0, 1.0 };
                mu_[m][j] = 1.0 / static_cast<double>(kModels);
            }
        }
        was_outlier_.fill(false);
        jolt_.fill({ 0.0, 0.0, 0.0 });
        recent_.clear();
        recent_.push_back(prev_meas_);
        initialized_ = true;
    }

    void observe_noise(const std::array<Vec3, kJoints>& z, double dt) {
        recent_.push_back(z);
        if (recent_.size() < 4u) return;
        const auto a = recent_[0];
        const auto b = recent_[1];
        const auto c = recent_[2];
        const auto d = recent_[3];
        recent_.pop_front();

        std::vector<double> xy_mags;
        xy_mags.reserve(kJoints * 2u);
        std::array<double, kJoints> rz{}, rxy{};
        for (int j = 0; j < kJoints; ++j) {
            const Vec3 t = d[j] - c[j] * 3.0 + b[j] * 3.0 - a[j];
            const double ax = std::fabs(t.x);
            const double ay = std::fabs(t.y);
            const double az = std::fabs(t.z);
            xy_mags.push_back(ax);
            xy_mags.push_back(ay);
            rxy[j] = 0.5 * ((std::min)(ax, kZRoughClip) + (std::min)(ay, kZRoughClip));
            rz[j]  = (std::min)(az, kZRoughClip);
        }
        std::sort(xy_mags.begin(), xy_mags.end());
        const double med = xy_mags[xy_mags.size() / 2u];
        const double rough = med * 1.4826;
        const double alpha = 1.0 - std::exp(-dt / kNoiseTau);
        if (!has_noise_rough_) {
            noise_rough_ = rough;
            has_noise_rough_ = true;
        } else {
            noise_rough_ += alpha * (rough - noise_rough_);
        }
        noise_scale_ = std::clamp(noise_rough_ / kNoiseReference, 1.0, kMaxNoiseScale);

        const double beta = 1.0 - std::exp(-dt / kZNoiseTau);
        for (int j = 0; j < kJoints; ++j) {
            if (!has_z_rough_) {
                z_rough_[j] = rz[j];
                xy_rough_[j] = rxy[j];
            } else {
                z_rough_[j]  += beta * (rz[j] - z_rough_[j]);
                xy_rough_[j] += beta * (rxy[j] - xy_rough_[j]);
            }
            const double ratio = z_rough_[j] / (std::max)(xy_rough_[j], 0.5 * kNoiseReference);
            z_noise_scale_[j] = std::clamp(ratio * (kSigmaXY / kSigmaZ), 1.0, kZNoiseMax);
        }
        has_z_rough_ = true;
    }

    void compute_measurement_sigma(
        const std::array<double, kJoints>& conf,
        const std::array<double, kJoints>* depth_sigma_m,
        std::array<Vec3, kJoints>& out_sigma
    ) const {
        const double calm = 1.0 + 1.2 * (0.75 - std::clamp(base_alpha_, 0.15, 0.95));
        for (int j = 0; j < kJoints; ++j) {
            const double lack = std::clamp((kFullConf - conf[j]) / (kFullConf - 0.20), 0.0, 1.0);
            const double gain = 1.0 + kHiddenSigmaGain * lack * lack * lack;
            const double ext = is_extremity(j) ? kExtremitySigmaScale : 1.0;

            double vx = 0.0, vy = 0.0;
            for (int m = 0; m < kModels; ++m) {
                vx += mu_[m][j] * v_[m][j].x;
                vy += mu_[m][j] * v_[m][j].y;
            }
            const double spd = std::hypot(vx, vy);
            const double doubt = 1.0 + (z_noise_scale_[j] - 1.0) / (1.0 + (spd / kZTrustSpeed) * (spd / kZTrustSpeed));

            const double s_xy = kSigmaXY * calm * ext * gain * noise_scale_;
            const double base_z = kSigmaZ * calm * ext;
            const double frame_z = base_z * noise_scale_ * doubt;
            double s_z = base_z * gain * noise_scale_ * doubt;

            if (depth_sigma_m && (*depth_sigma_m)[j] > 0.0) {
                const double ds = (*depth_sigma_m)[j];
                s_z = (std::min)(s_z, (std::max)(kSigmaZ * 0.6, std::hypot(ds, frame_z)));
            }
            out_sigma[j] = { s_xy, s_xy, s_z };
        }
    }

    void mix_models(double dt) {
        const double stay = std::exp(-kModelSwitchHz * dt);
        const double jump = (1.0 - stay) / static_cast<double>(kModels - 1);
        double trans[kModels][kModels];
        for (int a = 0; a < kModels; ++a) {
            for (int b = 0; b < kModels; ++b) {
                trans[a][b] = (a == b) ? stay : jump;
            }
        }

        std::array<std::array<Vec3, kJoints>, kModels> x0{}, v0{}, pp0{}, pv0{}, vv0{};
        std::array<std::array<double, kJoints>, kModels> prior{};

        for (int j = 0; j < kJoints; ++j) {
            for (int b = 0; b < kModels; ++b) {
                double pr = 0.0;
                for (int a = 0; a < kModels; ++a) pr += trans[a][b] * mu_[a][j];
                prior[b][j] = pr;
                const double denom = (std::max)(pr, 1e-12);

                Vec3 xm{ 0.0, 0.0, 0.0 }, vm{ 0.0, 0.0, 0.0 };
                double w[kModels];
                for (int a = 0; a < kModels; ++a) {
                    w[a] = (trans[a][b] * mu_[a][j]) / denom;
                    xm += x_[a][j] * w[a];
                    vm += v_[a][j] * w[a];
                }
                x0[b][j] = xm;
                v0[b][j] = vm;

                Vec3 ppm{}, pvm{}, vvm{};
                for (int a = 0; a < kModels; ++a) {
                    const Vec3 dx = x_[a][j] - xm;
                    const Vec3 dv = v_[a][j] - vm;
                    for (int k = 0; k < 3; ++k) {
                        ppm[k] += w[a] * (pp_[a][j][k] + dx[k] * dx[k]);
                        pvm[k] += w[a] * (pv_[a][j][k] + dx[k] * dv[k]);
                        vvm[k] += w[a] * (vv_[a][j][k] + dv[k] * dv[k]);
                    }
                }
                pp0[b][j] = ppm;
                pv0[b][j] = pvm;
                vv0[b][j] = vvm;
            }
        }
        x_ = x0; v_ = v0; pp_ = pp0; pv_ = pv0; vv_ = vv0; mu_ = prior;
    }

    void predict(double dt, const std::array<double, kJoints>& hidden) {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;

        // Carry hidden limb joints with parent shoulder/hip velocity
        std::array<Vec3, kJoints> carried{};
        std::array<Vec3, kJoints> v_now{};
        for (int j = 0; j < kJoints; ++j) {
            for (int m = 0; m < kModels; ++m) v_now[j] += v_[m][j] * mu_[m][j];
        }
        auto carry_chain = [&](int root, std::initializer_list<int> kids) {
            for (int k : kids) {
                if (hidden[k] > 0.0) carried[k] = v_now[root];
            }
        };
        carry_chain(lm::LEFT_SHOULDER,  { lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_PINKY, lm::LEFT_INDEX, lm::LEFT_THUMB });
        carry_chain(lm::RIGHT_SHOULDER, { lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_PINKY, lm::RIGHT_INDEX, lm::RIGHT_THUMB });
        carry_chain(lm::LEFT_HIP,       { lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_HEEL, lm::LEFT_FOOT_INDEX });
        carry_chain(lm::RIGHT_HIP,      { lm::RIGHT_KNEE, lm::RIGHT_ANKLE, lm::RIGHT_HEEL, lm::RIGHT_FOOT_INDEX });

        const double axis_scale[3] = { 1.0, 1.0, kAccelPsdZScale };
        for (int j = 0; j < kJoints; ++j) {
            const double rate = hidden[j] / kHiddenMotionTau;
            const double keep = std::exp(-rate * dt);
            const double span = (rate > 1e-6) ? ((1.0 - keep) / rate) : dt;
            const double vis_q = 1.0 - 0.97 * hidden[j];

            for (int m = 0; m < kModels; ++m) {
                const Vec3 own = v_[m][j] - carried[j];
                x_[m][j] = x_[m][j] + carried[j] * dt + own * span;
                v_[m][j] = carried[j] + own * keep;

                for (int k = 0; k < 3; ++k) {
                    const double psd = kAccelPsd[m] * axis_scale[k] * vis_q;
                    const double pp = pp_[m][j][k];
                    const double pv = pv_[m][j][k];
                    const double vv = vv_[m][j][k];
                    pp_[m][j][k] = pp + 2.0 * span * pv + span * span * vv + psd * dt3 / 3.0;
                    pv_[m][j][k] = keep * (pv + span * vv) + psd * dt2 / 2.0;
                    vv_[m][j][k] = keep * keep * vv + psd * dt;
                }
            }
        }
    }

    void update(const std::array<Vec3, kJoints>& z, const std::array<Vec3, kJoints>& sigma, double dt) {
        std::array<Vec3, kJoints> x_mix{}, v_mix{}, pp_mix{}, vv_mix{};
        combined(x_mix, v_mix, pp_mix, vv_mix);

        for (int j = 0; j < kJoints; ++j) {
            Vec3 r{ sigma[j].x * sigma[j].x, sigma[j].y * sigma[j].y, sigma[j].z * sigma[j].z };
            const Vec3 surprise = z[j] - x_mix[j];
            double d2 = 0.0;
            for (int k = 0; k < 3; ++k) {
                d2 = (std::max)(d2, (surprise[k] * surprise[k]) / (pp_mix[j][k] + r[k]));
            }
            const bool outlier = (d2 > kOutlierD2);
            const double step = (std::max)({
                std::fabs(z[j].x - prev_meas_[j].x),
                std::fabs(z[j].y - prev_meas_[j].y),
                std::fabs(z[j].z - prev_meas_[j].z)
            });
            const bool confirmed = outlier && was_outlier_[j] && (step < 0.10 + 4.0 * dt);
            const double loss = (outlier && !confirmed) ? (d2 / kOutlierD2) : 1.0;
            r *= (loss * loss);
            was_outlier_[j] = outlier && !confirmed;
            prev_meas_[j] = z[j];

            double log_l[kModels];
            double max_ll = -1e30;
            for (int m = 0; m < kModels; ++m) {
                const Vec3 innov = z[j] - x_[m][j];
                double ll = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double s = pp_[m][j][k] + r[k];
                    ll += -0.5 * ((innov[k] * innov[k]) / s + std::log((std::max)(s, 1e-12)));
                }
                log_l[m] = ll;
                if (ll > max_ll) max_ll = ll;
            }

            double mu_sum = 0.0;
            for (int m = 0; m < kModels; ++m) {
                mu_[m][j] *= std::exp((std::max)(log_l[m] - max_ll, -30.0));
                mu_sum += mu_[m][j];
            }
            const double inv_sum = 1.0 / (std::max)(mu_sum, 1e-12);
            for (int m = 0; m < kModels; ++m) {
                mu_[m][j] *= inv_sum;
            }

            for (int m = 0; m < kModels; ++m) {
                const Vec3 innov = z[j] - x_[m][j];
                for (int k = 0; k < 3; ++k) {
                    const double s  = pp_[m][j][k] + r[k];
                    const double kp = pp_[m][j][k] / s;
                    const double kv = pv_[m][j][k] / s;
                    x_[m][j][k]  += kp * innov[k];
                    v_[m][j][k]  += kv * innov[k];
                    vv_[m][j][k] -= kv * pv_[m][j][k];
                    pv_[m][j][k] *= (1.0 - kp);
                    pp_[m][j][k] *= (1.0 - kp);
                }
            }
        }
    }

    void combined(
        std::array<Vec3, kJoints>& x_out,
        std::array<Vec3, kJoints>& v_out,
        std::array<Vec3, kJoints>& pp_out,
        std::array<Vec3, kJoints>& vv_out
    ) const {
        for (int j = 0; j < kJoints; ++j) {
            Vec3 xm{}, vm{};
            for (int m = 0; m < kModels; ++m) {
                xm += x_[m][j] * mu_[m][j];
                vm += v_[m][j] * mu_[m][j];
            }
            Vec3 ppm{}, vvm{};
            for (int m = 0; m < kModels; ++m) {
                const Vec3 dx = x_[m][j] - xm;
                const Vec3 dv = v_[m][j] - vm;
                for (int k = 0; k < 3; ++k) {
                    ppm[k] += mu_[m][j] * (pp_[m][j][k] + dx[k] * dx[k]);
                    vvm[k] += mu_[m][j] * (vv_[m][j][k] + dv[k] * dv[k]);
                }
            }
            x_out[j]  = xm;
            v_out[j]  = vm;
            pp_out[j] = ppm;
            vv_out[j] = vvm;
        }
    }

    std::array<Vec3, kJoints> absorb_jolts(
        const std::array<Vec3, kJoints>& target,
        const std::array<Vec3, kJoints>& v,
        double dt
    ) {
        const double decay = std::exp(-dt / kJoltTau);
        for (int j = 0; j < kJoints; ++j) {
            jolt_[j] *= decay;
            const Vec3 gap = (target[j] + jolt_[j]) - (out_[j] + v[j] * dt);
            const double size = gap.norm();
            const double limit = (kMaxJolt + kJoltSpeedGain * v[j].norm()) * dt;
            if (size > limit && size > 1e-9) {
                const double excess = (size - limit) / size;
                jolt_[j] -= gap * excess;
            }
            out_[j] = target[j] + jolt_[j];
        }
        return out_;
    }

    void rest_arm_depth(std::array<Vec3, kJoints>& p, double dt) {
        static constexpr int kJ[6]  = { lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_INDEX, lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_INDEX };
        static constexpr int kSh[6] = { lm::LEFT_SHOULDER, lm::LEFT_SHOULDER, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::RIGHT_SHOULDER, lm::RIGHT_SHOULDER };
        if (!has_az_) {
            for (int i = 0; i < 6; ++i) {
                const double rel = p[kJ[i]].z - p[kSh[i]].z;
                az_[i] = { rel, 0.0, rel, p[kJ[i]].x - p[kSh[i]].x, p[kJ[i]].y - p[kSh[i]].y, 0.0 };
            }
            has_az_ = true;
            return;
        }
        const double a_spd = 1.0 - std::exp(-2.0 * kPi * dt);
        const double a_xy  = 1.0 - std::exp(-dt / 0.15);
        const double a_rst = 1.0 - std::exp(-dt / kArmZRestTau);
        for (int i = 0; i < 6; ++i) {
            auto& st = az_[i];
            const double rel = p[kJ[i]].z - p[kSh[i]].z;
            const double rx  = p[kJ[i]].x - p[kSh[i]].x;
            const double ry  = p[kJ[i]].y - p[kSh[i]].y;
            const double spd = (rel - st[0]) / dt;
            st[1] += a_spd * (spd - st[1]);
            const double fc = kArmZFc + kArmZBeta * std::fabs(st[1]);
            st[0] += (1.0 - std::exp(-2.0 * kPi * fc * dt)) * (rel - st[0]);
            const double xy_spd = std::hypot(rx - st[3], ry - st[4]) / dt;
            st[3] = rx; st[4] = ry;
            st[5] += a_xy * (xy_spd - st[5]);
            const double gap = st[0] - st[2];
            if (std::fabs(gap) > kArmZRestM) {
                st[2] += gap - (gap > 0.0 ? kArmZRestM : -kArmZRestM);
            } else {
                st[2] += a_rst * gap;
            }
            const double moving = std::clamp((st[5] - 0.6 * kArmZMoveSpeed) / (0.8 * kArmZMoveSpeed), 0.0, 1.0);
            st[2] += moving * (st[0] - st[2]);
            p[kJ[i]].z = p[kSh[i]].z + st[2];
        }
    }

    void rest_leg_depth(std::array<Vec3, kJoints>& p, double dt) {
        static constexpr int kJ[6]  = { lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_FOOT_INDEX, lm::RIGHT_KNEE, lm::RIGHT_ANKLE, lm::RIGHT_FOOT_INDEX };
        static constexpr int kHp[6] = { lm::LEFT_HIP, lm::LEFT_HIP, lm::LEFT_HIP, lm::RIGHT_HIP, lm::RIGHT_HIP, lm::RIGHT_HIP };
        if (!has_lz_) {
            for (int i = 0; i < 6; ++i) {
                const double rel = p[kJ[i]].z - p[kHp[i]].z;
                lz_[i] = { rel, 0.0, rel, p[kJ[i]].x - p[kHp[i]].x, p[kJ[i]].y - p[kHp[i]].y, 0.0 };
            }
            has_lz_ = true;
            return;
        }
        const double a_spd = 1.0 - std::exp(-2.0 * kPi * dt);
        const double a_xy  = 1.0 - std::exp(-dt / 0.15);
        const double a_rst = 1.0 - std::exp(-dt / kLegZRestTau);
        for (int i = 0; i < 6; ++i) {
            auto& st = lz_[i];
            const double rel = p[kJ[i]].z - p[kHp[i]].z;
            const double rx  = p[kJ[i]].x - p[kHp[i]].x;
            const double ry  = p[kJ[i]].y - p[kHp[i]].y;
            const double spd = (rel - st[0]) / dt;
            st[1] += a_spd * (spd - st[1]);
            const double fc = kLegZFc + kLegZBeta * std::fabs(st[1]);
            st[0] += (1.0 - std::exp(-2.0 * kPi * fc * dt)) * (rel - st[0]);
            const double xy_spd = std::hypot(rx - st[3], ry - st[4]) / dt;
            st[3] = rx; st[4] = ry;
            st[5] += a_xy * (xy_spd - st[5]);
            const double gap = st[0] - st[2];
            if (std::fabs(gap) > kLegZRestM) {
                st[2] += gap - (gap > 0.0 ? kLegZRestM : -kLegZRestM);
            } else {
                st[2] += a_rst * gap;
            }
            const double moving = std::clamp((st[5] - 0.6 * kLegZMoveSpeed) / (0.8 * kLegZMoveSpeed), 0.0, 1.0);
            st[2] += moving * (st[0] - st[2]);
            p[kJ[i]].z = p[kHp[i]].z + st[2];
        }
    }

    void jitter_radius(std::array<Vec3, kJoints>& p, const std::array<Vec3, kJoints>& v, double dt) {
        if (!has_jit_) {
            jit_out_ = p;
            jit_prev_ = p;
            has_jit_ = true;
            return;
        }
        const double beta = 1.0 - std::exp(-dt / kJitterTau);
        for (int j = 0; j < kJoints; ++j) {
            const double fstep = (std::min)((p[j] - jit_prev_[j]).norm(), 0.10);
            jit_prev_[j] = p[j];
            if (!has_jit_rough_) {
                jit_rough_[j] = fstep;
            } else if (v[j].norm() < kJitterLearnSpeed) {
                jit_rough_[j] += beta * (fstep - jit_rough_[j]);
            }
            jitter_radius_[j] = std::clamp(kJitterK * jit_rough_[j], kJitterMinM, kJitterMaxM);
            const Vec3 step = p[j] - jit_out_[j];
            const double keep = (std::min)(1.0, step.norm() / jitter_radius_[j]);
            jit_out_[j] += step * keep;
            p[j] = jit_out_[j];
        }
        has_jit_rough_ = true;
    }

    double base_alpha_ = 0.75;
    bool initialized_ = false;

    std::array<std::array<Vec3, kJoints>, kModels>   x_{};
    std::array<std::array<Vec3, kJoints>, kModels>   v_{};
    std::array<std::array<Vec3, kJoints>, kModels>   pp_{};
    std::array<std::array<Vec3, kJoints>, kModels>   pv_{};
    std::array<std::array<Vec3, kJoints>, kModels>   vv_{};
    std::array<std::array<double, kJoints>, kModels> mu_{};

    std::array<Vec3, kJoints>   prev_meas_{};
    std::array<bool, kJoints>   was_outlier_{};
    std::deque<std::array<Vec3, kJoints>> recent_;
    bool                        has_noise_rough_ = false;
    double                      noise_rough_ = 0.0;
    double                      noise_scale_ = 1.0;
    bool                        has_z_rough_ = false;
    std::array<double, kJoints> z_rough_{};
    std::array<double, kJoints> xy_rough_{};
    std::array<double, kJoints> z_noise_scale_{};

    std::array<Vec3, kJoints>   out_{};
    std::array<Vec3, kJoints>   jolt_{};
    bool                        has_jit_ = false;
    bool                        has_jit_rough_ = false;
    std::array<Vec3, kJoints>   jit_out_{};
    std::array<Vec3, kJoints>   jit_prev_{};
    std::array<double, kJoints> jit_rough_{};
    std::array<double, kJoints> jitter_radius_{};

    bool has_az_ = false;
    std::array<std::array<double, 6>, 6> az_{};
    bool has_lz_ = false;
    std::array<std::array<double, 6>, 6> lz_{};

    bool has_2d_ = false;
    std::array<Vec3, kJoints> prev_2d_{};
    std::array<Vec3, kJoints> vel_2d_{};
};

} // namespace skalitz
