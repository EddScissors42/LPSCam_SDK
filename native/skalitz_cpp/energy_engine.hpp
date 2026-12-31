/*
 * Skalitz C++20 Engine — 8-Articulation Energy Meter, Limb Energy Scaler & Root Sway Filter
 *
 * Direct C++20 port of:
 *   - `skalitz.kinematics.energy_meter.ArticulationEnergyMeter`
 *   - `skalitz.kinematics.energy_scale.LimbEnergyScaler` + `adaptive_energy_scale`
 *   - `skalitz.kinematics.energy_scale.RootSwayFilter`
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "vec3.hpp"

namespace skalitz {

struct EnergyMeterSnapshotCpp {
    double energy_factor = 0.0;
    double arms_energy   = 0.0;
    double legs_energy   = 0.0;
    double mean_rad_s    = 0.0;
    std::array<double, 8> per_joint{};
    std::array<double, 8> per_joint_rad_s{};
};

/*
 * 8-articulation angular-speed energy meter (SL, EL, SR, ER, HL, KL, HR, KR).
 * Ball joints (shoulders, hips) are measured in the torso orthonormal frame so
 * whole-body translation or yaw never leaks into limb energy.
 */
class ArticulationEnergyMeterCpp {
public:
    static constexpr double kRefOmegaRadS = 6.0;     // 100 % = every articulation at 6 rad/s
    static constexpr double kSmoothTauS   = 0.22;
    static constexpr double kDecayTauS    = 0.25;
    static constexpr double kMaxOmegaRadS = 18.0;
    static constexpr double kMinConf      = LPSCAM_KINECT_TRACKED_MIN_CONF;   // Tracked for a game (Python: 0.38, its DLL's limit)
    static constexpr double kMinDtS       = 0.008;  // Python MIN_DT_S: shorter frames are skipped
    static constexpr double kMaxDtS       = 0.20;   // Python MAX_DT_S: longer gaps decay instead of measuring

    ArticulationEnergyMeterCpp() { reset(); }

    void reset() {
        has_prev_ = false;
        prev_ball_valid_.fill(false);
        prev_hinge_valid_.fill(false);
        omega_ema_.fill(0.0);
        snap_ = {};
    }

    const EnergyMeterSnapshotCpp& snapshot() const { return snap_; }

    EnergyMeterSnapshotCpp update_blazepose_33(
        const std::array<Joint3D, lm::COUNT>& j,
        double dt_sec
    ) {
        const Vec3 spine_base     = (j[lm::LEFT_HIP].pos + j[lm::RIGHT_HIP].pos) * 0.5;
        const Vec3 spine_shoulder = (j[lm::LEFT_SHOULDER].pos + j[lm::RIGHT_SHOULDER].pos) * 0.5;
        const TorsoBasis tb = build_torso_basis(
            spine_base, spine_shoulder, j[lm::LEFT_SHOULDER].pos, j[lm::RIGHT_SHOULDER].pos
        );

        struct BallSpec  { int slot; int a; int b; };
        struct HingeSpec { int slot; int a; int v; int b; };

        static constexpr BallSpec kBalls[4] = {
            { 0, lm::LEFT_SHOULDER,  lm::LEFT_ELBOW  },
            { 2, lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW },
            { 4, lm::LEFT_HIP,       lm::LEFT_KNEE   },
            { 6, lm::RIGHT_HIP,      lm::RIGHT_KNEE  }
        };
        static constexpr HingeSpec kHinges[4] = {
            { 1, lm::LEFT_SHOULDER,  lm::LEFT_ELBOW,  lm::LEFT_WRIST  },
            { 3, lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, lm::RIGHT_WRIST },
            { 5, lm::LEFT_HIP,       lm::LEFT_KNEE,   lm::LEFT_ANKLE  },
            { 7, lm::RIGHT_HIP,      lm::RIGHT_KNEE,  lm::RIGHT_ANKLE }
        };

        std::array<bool, 8>   cur_ball_ok{};
        std::array<Vec3, 8>   cur_ball{};
        std::array<bool, 8>   cur_hinge_ok{};
        std::array<double, 8> cur_hinge{};

        for (const auto& sp : kBalls) {
            if (j[sp.a].conf >= kMinConf && j[sp.b].conf >= kMinConf) {
                Vec3 u;
                if (try_unit(j[sp.b].pos - j[sp.a].pos, u)) {
                    cur_ball[sp.slot] = tb.to_local(u);
                    cur_ball_ok[sp.slot] = true;
                }
            }
        }
        for (const auto& sp : kHinges) {
            if (j[sp.a].conf >= kMinConf && j[sp.v].conf >= kMinConf && j[sp.b].conf >= kMinConf) {
                Vec3 u1, u2;
                if (try_unit(j[sp.a].pos - j[sp.v].pos, u1) && try_unit(j[sp.b].pos - j[sp.v].pos, u2)) {
                    cur_hinge[sp.slot] = std::acos(std::clamp(dot(u1, u2), -1.0, 1.0));
                    cur_hinge_ok[sp.slot] = true;
                }
            }
        }

        if (!has_prev_) {
            prev_ball_valid_ = cur_ball_ok;
            prev_ball_ = cur_ball;
            prev_hinge_valid_ = cur_hinge_ok;
            prev_hinge_ = cur_hinge;
            has_prev_ = true;
            return build_snapshot();
        }

        // Python ArticulationEnergyMeter.update: a frame outside [MIN_DT, MAX_DT] is not measured (no omega from a
        // clamped dt): a bunched frame keeps the snapshot, a stall decays like a missing body.
        if (!std::isfinite(dt_sec) || dt_sec < kMinDtS || dt_sec > kMaxDtS) {
            prev_ball_valid_  = cur_ball_ok;
            prev_ball_        = cur_ball;
            prev_hinge_valid_ = cur_hinge_ok;
            prev_hinge_       = cur_hinge;
            if (std::isfinite(dt_sec) && dt_sec > kMaxDtS) return decay((std::min)(0.5, dt_sec));
            return snap_;
        }
        const double alpha = 1.0 - std::exp(-dt_sec / kSmoothTauS);

        for (int s = 0; s < 8; ++s) {
            // A missing articulation reads 0 rad/s through the smoothing EMA (Python omega = 0)
            double inst = 0.0;
            if ((s % 2) == 0) {
                if (cur_ball_ok[s] && prev_ball_valid_[s]) {
                    const double ang = std::acos(std::clamp(dot(prev_ball_[s], cur_ball[s]), -1.0, 1.0));
                    inst = (std::min)(kMaxOmegaRadS, ang / dt_sec);
                }
            } else {
                if (cur_hinge_ok[s] && prev_hinge_valid_[s]) {
                    inst = (std::min)(kMaxOmegaRadS, std::fabs(cur_hinge[s] - prev_hinge_[s]) / dt_sec);
                }
            }
            omega_ema_[s] += alpha * (inst - omega_ema_[s]);
        }

        prev_ball_valid_  = cur_ball_ok;
        prev_ball_        = cur_ball;
        prev_hinge_valid_ = cur_hinge_ok;
        prev_hinge_       = cur_hinge;
        return build_snapshot();
    }

    EnergyMeterSnapshotCpp decay_no_body(double dt_sec) {
        has_prev_ = false;
        return decay(dt_sec);
    }

private:
    EnergyMeterSnapshotCpp decay(double dt_sec) {
        if (dt_sec > 0.0) {
            const double d = std::exp(-dt_sec / kDecayTauS);
            for (double& w : omega_ema_) {
                w *= d;
                if (w < 1e-4) w = 0.0;
            }
        }
        return build_snapshot();
    }

    EnergyMeterSnapshotCpp build_snapshot() {
        double sum_norm = 0.0, sum_arms = 0.0, sum_legs = 0.0, sum_w = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double w = omega_ema_[i];
            const double n = std::clamp(w / kRefOmegaRadS, 0.0, 1.5);
            snap_.per_joint_rad_s[i] = w;
            snap_.per_joint[i] = n;
            sum_w += w;
            sum_norm += n;
            if (i < 4) sum_arms += n; else sum_legs += n;
        }
        snap_.energy_factor = sum_norm * 0.125;
        snap_.arms_energy   = sum_arms * 0.25;
        snap_.legs_energy   = sum_legs * 0.25;
        snap_.mean_rad_s    = sum_w * 0.125;
        return snap_;
    }

    bool has_prev_ = false;
    std::array<bool, 8>   prev_ball_valid_{};
    std::array<Vec3, 8>   prev_ball_{};
    std::array<bool, 8>   prev_hinge_valid_{};
    std::array<double, 8> prev_hinge_{};
    std::array<double, 8> omega_ema_{};
    EnergyMeterSnapshotCpp snap_{};
};

/* Exact adaptive_energy_scale curve from skalitz.kinematics.energy_scale */
inline double adaptive_energy_scale(double speed_mps, double slow_scale) {
    constexpr double kVSlow    = 0.6;
    constexpr double kVFast    = 2.0;
    constexpr double kFastKeep = 0.4;
    const double s = std::clamp(slow_scale, 0.0, 1.0);
    const double s_fast = 1.0 - (1.0 - s) * kFastKeep;
    const double t = std::clamp((speed_mps - kVSlow) / (kVFast - kVSlow), 0.0, 1.0);
    return s + (s_fast - s) * t * t * (3.0 - 2.0 * t);
}

/*
 * Same curve with an explicit fast_keep (the 2-argument form above is fast_keep 0.4, the Python FAST_KEEP):
 * s_fast = 1 - (1 - s) * fast_keep, same smoothstep between 0.6 and 2.0 m/s. fast_keep 0 => a fast limb
 * (>= 2.0 m/s chain speed) gets scale 1.0 (untouched) and only slow swing is cut.
 */
inline double adaptive_energy_scale(double speed_mps, double slow_scale, double fast_keep) {
    constexpr double kVSlow = 0.6;
    constexpr double kVFast = 2.0;
    const double s = std::clamp(slow_scale, 0.0, 1.0);
    const double keep = std::isfinite(fast_keep) ? std::clamp(fast_keep, 0.0, 1.0) : 0.4;
    const double s_fast = 1.0 - (1.0 - s) * keep;
    const double t = std::clamp((speed_mps - kVSlow) / (kVFast - kVSlow), 0.0, 1.0);
    return s + (s_fast - s) * t * t * (3.0 - 2.0 * t);
}

/*
 * LimbEnergyScalerCpp: scales limb swings around their 0.8s average direction while
 * preserving exact bone lengths & torso placement.
 */
class LimbEnergyScalerCpp {
public:
    static constexpr double kAverageTauS = 0.8;
    static constexpr double kSpeedTauS   = 0.3;

    void reset() {
        has_state_ = false;
        has_prev_rel_ = false;
        chain_speed_.fill(0.0);
    }

    void apply_blazepose_33(
        std::array<Joint3D, lm::COUNT>& joints,
        double dt_sec,
        double scale,
        double z_scale = 1.0,
        double deadzone_rad = 0.0,
        double fast_keep = 0.4
    ) {
        const double s_xy = (std::max)(0.0, scale);
        const double s_z_rel = (std::max)(0.0, z_scale);
        const double dz = (std::max)(0.0, deadzone_rad);
        if (s_xy >= 0.999 && s_z_rel >= 0.999 && dz <= 1e-6) {
            reset();
            return;
        }

        // 4 limb chains: L-arm, R-arm, L-leg, R-leg
        static constexpr std::pair<int, int> kChainSpeed[4] = {
            { lm::LEFT_SHOULDER,  lm::LEFT_INDEX },
            { lm::RIGHT_SHOULDER, lm::RIGHT_INDEX },
            { lm::LEFT_HIP,       lm::LEFT_ANKLE },
            { lm::RIGHT_HIP,      lm::RIGHT_ANKLE }
        };
        // Python _CHAINS (Kinect 25 -> BlazePose 33): hand 7/11 = INDEX, HandTip 21/23 = PINKY, Thumb 22/24 = THUMB,
        // foot 15/19 = FOOT_INDEX. Heels (no Kinect joint) ride with the ankle.
        struct BoneSpec { int chain; int a; int b; int carried[4]; int n_carried; };
        static constexpr int kBoneCount = 12;
        static constexpr BoneSpec kBones[kBoneCount] = {
            { 0, lm::LEFT_SHOULDER,  lm::LEFT_ELBOW, { lm::LEFT_WRIST, lm::LEFT_INDEX, lm::LEFT_PINKY, lm::LEFT_THUMB }, 4 },
            { 0, lm::LEFT_ELBOW,     lm::LEFT_WRIST, { lm::LEFT_INDEX, lm::LEFT_PINKY, lm::LEFT_THUMB, -1 }, 3 },
            { 0, lm::LEFT_WRIST,     lm::LEFT_INDEX, { lm::LEFT_PINKY, lm::LEFT_THUMB, -1, -1 }, 2 },
            { 1, lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW,{ lm::RIGHT_WRIST, lm::RIGHT_INDEX, lm::RIGHT_PINKY, lm::RIGHT_THUMB }, 4 },
            { 1, lm::RIGHT_ELBOW,    lm::RIGHT_WRIST,{ lm::RIGHT_INDEX, lm::RIGHT_PINKY, lm::RIGHT_THUMB, -1 }, 3 },
            { 1, lm::RIGHT_WRIST,    lm::RIGHT_INDEX,{ lm::RIGHT_PINKY, lm::RIGHT_THUMB, -1, -1 }, 2 },
            { 2, lm::LEFT_HIP,       lm::LEFT_KNEE,  { lm::LEFT_ANKLE, lm::LEFT_HEEL, lm::LEFT_FOOT_INDEX, -1 }, 3 },
            { 2, lm::LEFT_KNEE,      lm::LEFT_ANKLE, { lm::LEFT_HEEL, lm::LEFT_FOOT_INDEX, -1, -1 }, 2 },
            { 2, lm::LEFT_ANKLE,     lm::LEFT_FOOT_INDEX, { -1, -1, -1, -1 }, 0 },
            { 3, lm::RIGHT_HIP,      lm::RIGHT_KNEE, { lm::RIGHT_ANKLE, lm::RIGHT_HEEL, lm::RIGHT_FOOT_INDEX, -1 }, 3 },
            { 3, lm::RIGHT_KNEE,     lm::RIGHT_ANKLE,{ lm::RIGHT_HEEL, lm::RIGHT_FOOT_INDEX, -1, -1 }, 2 },
            { 3, lm::RIGHT_ANKLE,    lm::RIGHT_FOOT_INDEX, { -1, -1, -1, -1 }, 0 }
        };

        std::array<Vec3, 4> rel{};
        for (int c = 0; c < 4; ++c) {
            rel[c] = joints[kChainSpeed[c].second].pos - joints[kChainSpeed[c].first].pos;
        }
        if (has_prev_rel_ && dt_sec > 1e-4) {
            const double k = 1.0 - std::exp(-dt_sec / kSpeedTauS);
            for (int c = 0; c < 4; ++c) {
                const double raw = (std::min)((rel[c] - prev_rel_[c]).norm() / dt_sec, 8.0);
                chain_speed_[c] += k * (raw - chain_speed_[c]);
            }
        }
        prev_rel_ = rel;
        has_prev_rel_ = true;

        std::array<Vec3, kBoneCount> dirs{};
        std::array<double, kBoneCount> lens{};
        for (int b = 0; b < kBoneCount; ++b) {
            const Vec3 d = joints[kBones[b].b].pos - joints[kBones[b].a].pos;
            lens[b] = d.norm();
            dirs[b] = (lens[b] > 1e-6) ? (d / lens[b]) : Vec3{};
        }

        if (!has_state_) {
            mean_dir_ = dirs;
            prev_dir_ = dirs;
            has_state_ = true;
            return;
        }

        const double alpha = 1.0 - std::exp(-(std::max)(0.0, dt_sec) / kAverageTauS);
        for (int b = 0; b < kBoneCount; ++b) {
            mean_dir_[b] += (dirs[b] - mean_dir_[b]) * alpha;
            Vec3 unit_m;
            mean_dir_[b] = try_unit(mean_dir_[b], unit_m, 1e-6) ? unit_m : dirs[b];
        }

        double chain_scale[4];
        for (int c = 0; c < 4; ++c) chain_scale[c] = adaptive_energy_scale(chain_speed_[c], s_xy, fast_keep);

        for (int b = 0; b < kBoneCount; ++b) {
            if (lens[b] <= 1e-6) continue;
            const double sc = chain_scale[kBones[b].chain];
            const Vec3 diff = dirs[b] - mean_dir_[b];
            const Vec3 want{
                mean_dir_[b].x + sc * diff.x,
                mean_dir_[b].y + sc * diff.y,
                mean_dir_[b].z + (sc * s_z_rel) * diff.z
            };
            Vec3 u_want;
            if (!try_unit(want, u_want, 1e-6)) continue;

            if (dz > 1e-6) {
                Vec3 u_prev;
                if (try_unit(prev_dir_[b], u_prev, 1e-6)) {
                    const double step_ang = std::acos(std::clamp(dot(u_prev, u_want), -1.0, 1.0));
                    if (step_ang < dz) {
                        u_want = slerp_unit(u_prev, u_want, step_ang / dz);
                    }
                }
            }
            prev_dir_[b] = u_want;

            const Vec3 target = joints[kBones[b].a].pos + u_want * lens[b];
            const Vec3 shift  = target - joints[kBones[b].b].pos;
            joints[kBones[b].b].pos = target;
            for (int k = 0; k < kBones[b].n_carried; ++k) {
                joints[kBones[b].carried[k]].pos += shift;
            }
        }
    }

private:
    bool has_state_ = false;
    bool has_prev_rel_ = false;
    std::array<Vec3, 12> mean_dir_{};
    std::array<Vec3, 12> prev_dir_{};
    std::array<Vec3, 4> prev_rel_{};
    std::array<double, 4> chain_speed_{};
};

/*
 * Speed-adaptive One-Euro RootSwayFilter (exact match to skalitz.kinematics.energy_scale.RootSwayFilter), with a
 * second, slower stage on the distance to the camera: slow depth sway made about half of the energy of light moves.
 */
class RootSwayFilterCpp {
public:
    static constexpr double kMinCutoffHz   = 1.0;
    static constexpr double kBetaHzPerMps  = 2.0;
    static constexpr double kSpeedCutoffHz = 1.0;
    static constexpr double kMaxGapS       = 0.25;
    static constexpr double kZMinCutoffHz  = 0.20;
    static constexpr double kZBetaHzPerMps = 3.0;
    static constexpr double kZFreeMps      = 0.20;   // depth speed that still counts as sway

    void reset() {
        has_state_ = false;
        vel_ = { 0.0, 0.0, 0.0 };
        z_ = z_vel_ = 0.0;
    }

    Vec3 filter_root(const Vec3& raw_root, double dt_sec) {
        if (!has_state_ || dt_sec <= 0.0 || dt_sec > kMaxGapS) {
            root_ = raw_root;
            raw_  = raw_root;
            vel_  = { 0.0, 0.0, 0.0 };
            z_ = raw_root.z;
            z_vel_ = 0.0;
            has_state_ = true;
            return root_;
        }
        const double a_spd = alpha(kSpeedCutoffHz, dt_sec);
        vel_ += ((raw_root - raw_) / dt_sec - vel_) * a_spd;
        raw_ = raw_root;
        const double fc = kMinCutoffHz + kBetaHzPerMps * vel_.norm();
        const double z_before = root_.z;
        root_ += (raw_root - root_) * alpha(fc, dt_sec);
        z_vel_ += ((root_.z - z_before) / dt_sec - z_vel_) * a_spd;
        const double fz = kZMinCutoffHz + kZBetaHzPerMps * (std::max)(0.0, std::fabs(z_vel_) - kZFreeMps);
        z_ += (root_.z - z_) * alpha(fz, dt_sec);
        return { root_.x, root_.y, z_ };
    }

    // Note: the root is the ABSOLUTE body position (Python joint 0 = SpineBase in camera space). The pipeline
    // filters (center_x_m, center_y_m, depth_m) with filter_root(); the BlazePose world landmarks are hip-centred,
    // so a rigid shift on them would only re-inject lagged hip noise.

private:
    static inline double alpha(double cutoff_hz, double dt) {
        return 1.0 / (1.0 + 1.0 / (2.0 * kPi * cutoff_hz * dt));
    }

    bool has_state_ = false;
    Vec3 root_{};
    Vec3 raw_{};
    Vec3 vel_{};
    double z_ = 0.0;
    double z_vel_ = 0.0;
};

} // namespace skalitz
