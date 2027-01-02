/*
 * Skalitz C++20 Engine — Body Root Tracker (room placement)
 *
 * Port of what Python runs for the PS4 Camera between the skeleton filter and the published frame:
 *   - RoomDepthTrackerCpp:   SkeletonCalibrator._track_room_depth (head weight 1.5, inverse-variance weights, soft
 *                            rejection around the median, 5-sample median, constant-velocity Kalman with outlier
 *                            inflation). The last stereo depth is held for as long as stereo is missing.
 *   - MonoRoomDepthCpp:      SessionBodyCache.estimate_monocular_room_z (only until the first stereo depth)
 *   - FloorLevelCpp:         the floor_y_norm part of SessionBodyCache.observe
 *   - CameraSpaceXTrackerCpp / CameraSpaceYTrackerCpp: calibration.py trackers (deadzones, speed-adaptive cutoffs,
 *                            standing reference, floor lock, airborne detection, ballistic lead)
 *   - RootTrackerCpp:        PlayerSlotState._place_in_room order: depth -> X -> Y -> RootSwayFilterCpp (last)
 *
 * Body point: the tracked root is always the HIP CENTRE (Kinect SpineBase). X and Y come from the 2D hips
 * (shoulders when the hips are hidden) and never from which stereo patches matched. Every stereo depth is moved to
 * the hip centre with that joint's own offset in the hip-centred world landmarks before it is averaged, so a joint
 * that drops out does not move the root. anchor_from_hip() then converts the hip centre into the slot anchor (mean
 * of 2 shoulders + 2 hips) that tracking/kinect_body_mapping.hpp subtracts.
 *
 * Frame: x image-right, +Y up, +Z away (metres). Python's X is mirrored: dx_python = -x here.
 * No heap allocation, no exceptions; non-finite inputs count as "not seen".
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "energy_engine.hpp"
#include "stereo_matcher.hpp"
#include "vec3.hpp"

namespace skalitz {

/* Normalized image landmark ([0..1], y down) as the network gave it (before the 2D display smoother). */
struct RootNormLandmark {
    double x = 0.0;
    double y = 0.0;
    double visibility = 0.0;
    double presence = 0.0;
};
using RootNormPose = std::array<RootNormLandmark, lm::COUNT>;

namespace root_detail {

constexpr double kRefDt = 1.0 / 30.0;

inline double cutoff_alpha(double cutoff_hz, double dt) {
    return 1.0 - std::exp(-2.0 * kPi * (std::max)(0.05, cutoff_hz) * dt);
}

/* 30 Hz EMA factor converted to a step of `dt` (Python dt_adjusted_alpha). */
inline double dt_adjusted_alpha(double alpha_ref, double dt) {
    const double a = std::clamp(alpha_ref, 0.0, 0.99);
    if (std::fabs(dt - kRefDt) < 1e-6) return a;
    return 1.0 - std::pow(1.0 - a, dt / kRefDt);
}

/* dt of the 2D trackers: 4..100 ms, one 30 Hz tick when it is unknown. */
inline double tracker_dt(double dt) {
    return (dt > 0.0005 && std::isfinite(dt)) ? std::clamp(dt, 0.004, 0.10) : kRefDt;
}

/* Visibility of a landmark; 0 when anything in it is not finite. */
inline double vis(const RootNormLandmark& p) {
    return (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.visibility)) ? p.visibility : 0.0;
}

template <size_t N>
inline double median_n(std::array<double, N> v, int n) {
    std::sort(v.begin(), v.begin() + n);
    const size_t h = static_cast<size_t>(n / 2);
    return (n % 2) ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

} // namespace root_detail

/* One stereo depth of a torso / head point. conf = landmark visibility x ZNCC (Python convention). */
struct RoomDepthSample {
    bool   valid = false;
    double z_m = 0.0;            // depth of the point as measured
    double conf = 0.0;
    double offset_z_m = 0.0;     // (point - hip centre) in Z, removed after the range checks
};

class RoomDepthTrackerCpp {
public:
    /* Slot order of the samples and Python's weights for them. */
    enum Slot { HEAD = 0, SPINE_BASE, SPINE_MID, SPINE_SHOULDER, SHOULDER_LEFT, SHOULDER_RIGHT, HIP_LEFT, HIP_RIGHT, SLOTS };
    static constexpr std::array<double, SLOTS> kWeights{ 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.8 };
    using Samples = std::array<RoomDepthSample, SLOTS>;

    static constexpr double kDisparitySigmaPx = 0.30;
    static constexpr double kStereoFloorM     = 0.015;
    static constexpr double kMinZ = 1.05;
    static constexpr double kMaxZ = 3.40;

    void reset() {
        const double lo = lo_, hi = hi_;
        *this = RoomDepthTrackerCpp{};
        lo_ = lo;
        hi_ = hi;
    }
    /* Published depth range; default kMinZ..kMaxZ (Python). Kept across reset(). */
    void set_limits(double lo, double hi) { if (lo > 0.0 && hi > lo) { lo_ = lo; hi_ = hi; } }

    /* Moves the held depth from outside (no stereo for a while); the next stereo frames take over quickly. */
    void follow(double z) {
        if (!has_z_ || !std::isfinite(z)) return;
        z_ = std::clamp(z, lo_, hi_);
        vel_ = 0.0;
        hist_n_ = 0;
        p_ = (std::max)(p_, 0.05);
        c_ = 0.0;
    }

    bool   has_depth() const { return has_z_; }
    double depth_m() const { return z_; }
    double velocity_mps() const { return vel_; }

    static double stereo_sigma(double z_m, double conf, double focal_baseline) {
        const double q = std::clamp(conf, 0.2, 1.0);
        return std::hypot(kStereoFloorM, z_m * z_m / focal_baseline * kDisparitySigmaPx / (q * q));
    }

    /*
     * One frame. `focal_baseline` = fx(px) * B(m) at the matched resolution. Returns true when the frame's stereo
     * was used; otherwise the depth is held (the elapsed time is given to the next usable frame).
     */
    bool update(const Samples& s, double focal_baseline, double dt) {
        const double dt_sec = (dt > 0.0 && std::isfinite(dt)) ? std::clamp(dt, 0.004, 0.25) : root_detail::kRefDt;
        pending_dt_ = (std::min)(0.25, pending_dt_ + dt_sec);
        if (!(focal_baseline > 1.0) || !std::isfinite(focal_baseline)) return false;

        // At least one clearly matched torso point, else the frame says nothing about the room depth
        bool usable = false;
        for (const auto& p : s) usable = usable || (in_range(p) && p.conf >= 0.55);
        if (!usable) return false;
        const double dt_eff = std::clamp(pending_dt_, 0.004, 0.10);
        pending_dt_ = 0.0;

        std::array<double, SLOTS> z{}, w{};
        int n = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (!in_range(s[i]) || !(s[i].conf >= 0.30)) continue;
            const double sg = stereo_sigma(s[i].z_m, s[i].conf, focal_baseline);
            z[static_cast<size_t>(n)] = s[i].z_m - s[i].offset_z_m;
            w[static_cast<size_t>(n)] = kWeights[i] / (sg * sg);
            ++n;
        }
        const double center = root_detail::median_n(z, n);
        double total = 0.0, acc = 0.0;
        for (int i = 0; i < n; ++i) {
            // Points away from the bulk of the body (arm or wall behind) lose weight smoothly
            const double d = (z[static_cast<size_t>(i)] - center) / 0.12;
            const double q = 1.0 + d * d;
            const double wi = w[static_cast<size_t>(i)] / (q * q);
            total += wi;
            acc += z[static_cast<size_t>(i)] * wi;
        }
        if (!(total > 1e-9)) return false;

        push_hist(std::clamp(acc / total, lo_, hi_));
        const double z_med = root_detail::median_n(hist_, hist_n_);
        double noise = 1.0 / total + kStereoFloorM * kStereoFloorM;

        if (!has_z_) {
            z_ = z_med;
            has_z_ = true;
            vel_ = 0.0;
            return true;
        }

        // Constant-velocity Kalman over the 5-frame median
        const double err = z_med - (z_ + vel_ * dt_eff);
        const double e_n = err / 0.14;
        const double psd = 0.002 + 2.5 * (std::min)(1.0, e_n * e_n);
        const double p = p_ + 2.0 * dt_eff * c_ + dt_eff * dt_eff * v_ + psd * dt_eff * dt_eff * dt_eff / 3.0;
        const double c = c_ + dt_eff * v_ + psd * dt_eff * dt_eff / 2.0;
        const double v = v_ + psd * dt_eff;
        const double oddity = err * err / (6.0 * (p + noise));
        if (oddity > 1.0) noise *= (std::min)(120.0, oddity * oddity);
        const double kp = p / (p + noise), kv = c / (p + noise);
        z_   = std::clamp(z_ + vel_ * dt_eff + kp * err, lo_, hi_);
        vel_ = std::clamp(vel_ + kv * err, -3.0, 3.0);
        p_ = (1.0 - kp) * p;
        c_ = (1.0 - kp) * c;
        v_ = v - kv * c;
        return true;
    }

private:
    double lo_ = kMinZ, hi_ = kMaxZ;

    static bool in_range(const RoomDepthSample& p) {
        return p.valid && std::isfinite(p.conf) && std::isfinite(p.offset_z_m) && p.z_m >= 0.8 && p.z_m <= 4.5;
    }

    void push_hist(double z) {
        if (hist_n_ == static_cast<int>(hist_.size())) {
            for (size_t i = 1; i < hist_.size(); ++i) hist_[i - 1] = hist_[i];
            --hist_n_;
        }
        hist_[static_cast<size_t>(hist_n_++)] = z;
    }

    bool   has_z_ = false;
    double z_ = 0.0;
    double vel_ = 0.0;
    double pending_dt_ = 0.0;
    double p_ = 0.04, c_ = 0.0, v_ = 0.25;   // position, cross and velocity variance
    std::array<double, 5> hist_{};
    int    hist_n_ = 0;
};

/* Room depth from the apparent torso / shoulder size, relative to where the dancer started (base_z). */
class MonoRoomDepthCpp {
public:
    void reset() {
        const double lo = lo_, hi = hi_;
        *this = MonoRoomDepthCpp{};
        lo_ = lo;
        hi_ = hi;
    }
    /* Range of the estimate; default 1.75..3.40 (Python). Kept across reset(). */
    void set_limits(double lo, double hi) { if (lo > 0.0 && hi > lo) { lo_ = lo; hi_ = hi; } }
    bool   has_depth() const { return has_z_; }
    double depth_m() const { return z_; }

    void update(const RootNormPose& n, double base_z, double dt, double aspect) {
        using namespace root_detail;
        const auto& sl = n[lm::LEFT_SHOULDER];
        const auto& sr = n[lm::RIGHT_SHOULDER];
        const auto& hl = n[lm::LEFT_HIP];
        const auto& hr = n[lm::RIGHT_HIP];
        if (!((std::min)(vis(sl), vis(sr)) >= 0.55)) return;

        const double sh_w = std::hypot(sr.x - sl.x, sr.y - sl.y);
        double live = sh_w * 1.35;
        if ((std::min)(vis(hl), vis(hr)) >= 0.45) {
            const double torso_h = (std::max)(0.0, 0.5 * (hl.y + hr.y) - 0.5 * (sl.y + sr.y));
            live = (std::max)(torso_h, live);
            if (aspect > 0.0) {
                // Bowing shortens the torso but not the shoulders: the learned proportion keeps the depth
                const double sh_w_h = std::hypot((sr.x - sl.x) * aspect, sr.y - sl.y);
                if (samples_ < 25 && sh_w_h > 0.03) {
                    const double ratio = torso_h / sh_w_h;
                    if (ratio >= 1.0 && ratio <= 1.65) {
                        torso_ratio_ = has_ratio_ ? (std::min)(ratio, torso_ratio_) : ratio;
                        has_ratio_ = true;
                    }
                }
                if (has_ratio_) live = (std::max)(live, 0.92 * torso_ratio_ * sh_w_h);
            }
        }
        if (!(live >= 0.08 && live <= 0.85)) return;

        if (!has_z_) {
            scale_ref_ = live;
            samples_ = 1;
            z_ = prev_target_ = base_z;
            vel_ = 0.0;
            has_z_ = true;
            return;
        }
        if (samples_ < 25 && std::fabs(live - scale_ref_) <= scale_ref_ * 0.15) {
            scale_ref_ = 0.90 * scale_ref_ + 0.10 * live;
            ++samples_;
        }
        const double raw_z = base_z * (scale_ref_ / live);
        const double target = (std::fabs(raw_z - base_z) < 0.04) ? base_z : std::clamp(raw_z, lo_, hi_);

        const double dts = tracker_dt(dt);
        vel_ += cutoff_alpha(1.1, dts) * ((target - prev_target_) / dts - vel_);
        prev_target_ = target;
        const double fc = 1.1 + 3.5 * (std::max)(0.0, std::fabs(vel_) - 0.06);
        const double alpha = (std::min)(0.75, cutoff_alpha(fc, dts));
        const double max_step = (std::max)(0.025, 0.045 * (dts * 30.0));
        z_ += std::clamp(target - z_, -max_step, max_step) * alpha;
    }

private:
    double lo_ = 1.75, hi_ = 3.40;
    bool   has_z_ = false;
    bool   has_ratio_ = false;
    double scale_ref_ = 0.0;
    double torso_ratio_ = 0.0;
    int    samples_ = 0;
    double z_ = 0.0;
    double prev_target_ = 0.0;
    double vel_ = 0.0;
};

/* Floor level: normalized image Y of the ankles while both are clearly seen side by side. */
class FloorLevelCpp {
public:
    void reset() { *this = FloorLevelCpp{}; }
    bool   valid() const { return valid_; }
    double y_norm() const { return y_; }

    void observe(const RootNormPose& n) {
        const auto& al = n[lm::LEFT_ANKLE];
        const auto& ar = n[lm::RIGHT_ANKLE];
        if (!(joint_conf(al) >= 0.72) || !(joint_conf(ar) >= 0.72)) return;
        if (!(al.y >= 0.55 && al.y <= 0.98 && ar.y >= 0.55 && ar.y <= 0.98) || std::fabs(al.y - ar.y) > 0.06) return;
        const double mid = 0.5 * (al.y + ar.y);
        if (!valid_) {
            y_ = mid;
            valid_ = true;
        } else {
            const double a = samples_ < 150 ? 0.04 : 0.005;
            y_ = (1.0 - a) * y_ + a * mid;
        }
        if (samples_ < 150) ++samples_;
    }

private:
    static double joint_conf(const RootNormLandmark& p) {
        if (!std::isfinite(p.presence)) return 0.0;
        return (std::min)(root_detail::vis(p), p.presence);
    }
    bool   valid_ = false;
    double y_ = 0.0;
    int    samples_ = 0;
};

struct RootTrackerConfig {
    /*
     * Vertical origin of the published root.
     *   false (default): camera space, as documented in lpscam.h (0 = the camera's optical axis). The level is the
     *          standing reference of the Y tracker projected at the room depth; Python's offset moves it.
     *   true:  Python's fixed level, room_hip_y_m + offset. Python uses 1.0 (0 = floor).
     */
    bool   fixed_hip_level = false;
    double room_hip_y_m = 1.0;

    /*
     * false (default): Python's lateral offset. It is not the real distance from the optical axis: it is short by the
     * deadzone (~7 cm), its span is capped at 2.75 m per image width and it ends at camera_x_max_m.
     * true: real metres (no deadzone, no cap), same filter.
     */
    bool   metric_x = false;

    /* Published stereo depth range. Python stops at 1.05..3.40 m; the service opens it to what stereo can measure. */
    double min_room_z_m = RoomDepthTrackerCpp::kMinZ;
    double max_room_z_m = RoomDepthTrackerCpp::kMaxZ;

    /*
     * false (default): Python. A measured stereo depth is held for ever, and a stereo pair in which nothing ever
     * matched reads baseline_z_m.
     * true: the apparent size of the body is tracked all the time. It gives the depth until stereo does, and after
     * kStereoStaleS without usable stereo it moves the last stereo depth (dark room, plain clothes, covered eye).
     */
    bool   mono_follow = false;

    double baseline_z_m = 2.2;          // room depth before any measurement
    double camera_x_deadzone = 0.025;   // image widths
    double camera_x_max_m = 1.20;
    double camera_y_deadzone_m = 0.025;
    double camera_y_min_m = -0.82;
    double hfov_deg = 73.0;             // Python's default for the PS4 Camera
    bool   root_sway_enabled = true;
};

/* Lateral offset from the 2D hips (shoulders when hidden). Value in the C++ frame: + = image right. */
class CameraSpaceXTrackerCpp {
public:
    void reset() { *this = CameraSpaceXTrackerCpp{}; }
    double offset_m() const { return offset_; }

    double update(const RootNormPose& n, double room_z, double dt, const RootTrackerConfig& cfg) {
        using namespace root_detail;
        const bool hips = vis(n[lm::LEFT_HIP]) >= 0.25 && vis(n[lm::RIGHT_HIP]) >= 0.25;
        const auto& a = hips ? n[lm::LEFT_HIP] : n[lm::LEFT_SHOULDER];
        const auto& b = hips ? n[lm::RIGHT_HIP] : n[lm::RIGHT_SHOULDER];
        if (!std::isfinite(a.x) || !std::isfinite(b.x)) return offset_;

        double centered = (a.x + b.x) * 0.5 - 0.5;
        double target;
        if (cfg.metric_x) {
            target = centered * room_z * kPs4NominalRefW / kPs4NominalFocal1280;
        } else {
            centered = (std::fabs(centered) < cfg.camera_x_deadzone)
                ? 0.0 : std::copysign(std::fabs(centered) - cfg.camera_x_deadzone, centered);
            const double z = std::clamp(room_z, 1.40, 3.80);
            const double hfov = std::clamp(cfg.hfov_deg, 45.0, 90.0);
            const double span = std::clamp(2.0 * z * std::tan(hfov * 0.5 * kPi / 180.0), 1.80, 2.75);
            target = std::clamp(centered * span, -cfg.camera_x_max_m, cfg.camera_x_max_m);
        }

        const double dts = tracker_dt(dt);
        if (!valid_) {
            offset_ = prev_target_ = target;
            vel_ = 0.0;
            valid_ = true;
            return offset_;
        }
        vel_ += cutoff_alpha(1.2, dts) * ((target - prev_target_) / dts - vel_);
        prev_target_ = target;
        const double fc = 1.2 + 4.0 * (std::max)(0.0, std::fabs(vel_) - 0.08);
        const double alpha = (std::min)(0.85, cutoff_alpha(fc, dts));
        const double max_step = (std::max)(0.05, 0.12 * (dts / kRefDt));
        offset_ += std::clamp(target - offset_, -max_step, max_step) * alpha;
        return offset_;
    }

private:
    bool   valid_ = false;
    double offset_ = 0.0;
    double prev_target_ = 0.0;
    double vel_ = 0.0;
};

/* Vertical offset (squat < 0 < jump) of the body from its learned standing reference. */
class CameraSpaceYTrackerCpp {
public:
    static constexpr double kNominalTorsoM  = 0.50;
    static constexpr double kGravity        = 9.81;
    static constexpr double kBaselineKeepS  = 3.0;   // a dropout shorter than this keeps the standing reference
    static constexpr double kStillStandS    = 1.5;   // standing still this long re-learns it
    static constexpr double kMaxAirS        = 1.0;   // off the floor line for longer is not a jump

    double offset_m() const { return offset_; }
    bool   airborne() const { return was_airborne_; }
    bool   has_baseline() const { return has_base_ && valid_; }
    double base_hip_y_norm() const { return base_hip_y_; }

    void reset() { *this = CameraSpaceYTrackerCpp{}; }

    /* Dropout expired: keep the standing reference, so re-acquiring mid-squat is not read as standing. */
    void reset_preserving_baseline(double now_s) {
        CameraSpaceYTrackerCpp next{};
        if (has_base_) {
            next.has_base_ = true;
            next.base_hip_y_ = base_hip_y_;
            next.base_sh_y_ = base_sh_y_;
            next.base_torso_h_ = base_torso_h_;
            next.has_lost_ts_ = true;
            next.lost_ts_s_ = has_lost_ts_ ? lost_ts_s_ : now_s;
        }
        *this = next;
    }

    double update(const RootNormPose& n, double room_z, double dt, double now_s, double aspect,
                  bool has_floor, double floor_y, const RootTrackerConfig& cfg) {
        using namespace root_detail;
        const auto& sl = n[lm::LEFT_SHOULDER];
        const auto& sr = n[lm::RIGHT_SHOULDER];
        const auto& hl = n[lm::LEFT_HIP];
        const auto& hr = n[lm::RIGHT_HIP];
        const auto& al = n[lm::LEFT_ANKLE];
        const auto& ar = n[lm::RIGHT_ANKLE];

        if (!((std::min)(vis(sl), vis(sr)) >= 0.30)) {
            offset_ *= 0.85;
            return offset_;
        }
        const double sh_y = 0.5 * (sl.y + sr.y);
        double hip_vis = (std::min)(vis(hl), vis(hr));
        double hip_y = 0.5 * (hl.y + hr.y);
        if (!std::isfinite(hip_y)) { hip_y = sh_y; hip_vis = 0.0; }
        const double torso_h = hip_y - sh_y;
        const double dts = tracker_dt(dt);

        if (!valid_ && has_lost_ts_) {
            valid_ = (now_s - lost_ts_s_) <= kBaselineKeepS;   // false for a non-finite clock
            has_lost_ts_ = false;
        }
        if (!valid_ || !has_base_) {
            if (hip_vis < 0.30 || torso_h < 0.07) return 0.0;
            base_hip_y_ = hip_y;
            base_sh_y_ = sh_y;
            base_torso_h_ = torso_h;
            has_base_ = true;
            offset_ = prev_target_ = vel_ = 0.0;
            valid_ = true;
            return 0.0;
        }

        // Half torso-size scale, half pinhole scale
        const double z = std::clamp(room_z, 1.40, 3.80);
        const double hfov = std::clamp(cfg.hfov_deg, 45.0, 110.0);
        const double pinhole_span = (2.0 * z * std::tan(hfov * 0.5 * kPi / 180.0)) / std::clamp(aspect, 1.0, 2.2);
        const double m_per_norm = 0.50 * (kNominalTorsoM / (std::max)(0.08, base_torso_h_)) + 0.50 * pinhole_span;

        // Upright with extended legs and motionless: this IS the standing pose, whatever the old reference says
        const double ank_vis = (std::min)(vis(al), vis(ar));
        bool standing = false;
        if (hip_vis >= 0.30 && ank_vis >= 0.45) {
            const double leg_h = 0.5 * (al.y + ar.y) - hip_y;
            standing = std::fabs(al.y - ar.y) <= 0.05 && torso_h >= 0.07 &&
                       torso_h >= 1.1 * std::fabs(sl.x - sr.x) * aspect && leg_h >= 1.4 * torso_h;
        }
        if (standing && has_still_ && std::fabs(hip_y - still_hip_y_) <= 0.012) {
            still_s_ += dts;
        } else {
            still_s_ = 0.0;
            still_hip_y_ = hip_y;
            has_still_ = true;
        }
        const bool standing_still = still_s_ >= kStillStandS;

        double ankle_lift_m = 0.0;
        bool airborne = false, planted = false;
        if (has_floor && ank_vis >= 0.45) {
            const double lift = floor_y - (std::max)(al.y, ar.y);
            if (lift > 0.0) {
                ankle_lift_m = lift * m_per_norm;
                airborne = ankle_lift_m > 0.045;
            }
            planted = std::fabs(0.5 * (al.y + ar.y) - floor_y) <= 0.035 && std::fabs(al.y - ar.y) <= 0.05;
        }

        // A jump lasts well under a second: longer means the dancer moved and the floor line is not theirs any more
        air_s_ = airborne ? air_s_ + dts : 0.0;
        if (air_s_ > kMaxAirS) airborne = false;

        if (standing_still) {
            airborne = false;
            adapt_base(dt_adjusted_alpha(0.05, dts), hip_y, sh_y, torso_h);
        }

        double raw_dy;
        if (hip_vis >= 0.30 && torso_h >= 0.07) {
            raw_dy = (base_hip_y_ - hip_y) * m_per_norm;
            if (airborne) {
                raw_dy = (std::max)(raw_dy, 0.65 * raw_dy + 0.35 * ankle_lift_m);
            } else if (std::fabs(raw_dy) < (planted ? 0.07 : 0.11)) {
                adapt_base(dt_adjusted_alpha(0.015, dts), hip_y, sh_y, torso_h);
            }
        } else {
            raw_dy = (base_sh_y_ - sh_y) * m_per_norm;
        }

        const double dead = cfg.camera_y_deadzone_m;
        const double max_dy = airborne ? 0.48 : 0.32;
        const double min_dy = cfg.camera_y_min_m;
        double target = (std::fabs(raw_dy) <= dead) ? 0.0 : std::copysign(std::fabs(raw_dy) - dead, raw_dy);
        target = (std::max)(min_dy, (std::min)(max_dy, target));

        const double raw_vy = (target - prev_target_) / dts;
        vel_ += cutoff_alpha(1.2, dts) * (raw_vy - vel_);
        prev_target_ = target;

        // Ballistic lead while airborne: removes the filter lag at the apex and on landing
        double eff_target = target;
        if (airborne) {
            if (!was_airborne_) {
                air_vy_ = (std::max)({ 0.0, raw_vy, vel_ });
            } else {
                air_vy_ = 0.55 * (air_vy_ - kGravity * dts) + 0.45 * raw_vy;
            }
            const double lead = (std::min)(0.028, 1.15 * dts);
            eff_target = (std::max)(min_dy, (std::min)(max_dy, target + air_vy_ * lead - 0.5 * kGravity * (lead * lead)));
        } else {
            air_vy_ = 0.0;
        }
        was_airborne_ = airborne;

        const bool rising = offset_ < -0.22 && raw_vy > 0.65;   // coming up from a squat
        double fc = 1.2 + 5.5 * (std::max)(0.0, std::fabs(vel_) - 0.08) + (std::max)(0.0, std::fabs(raw_vy) - 0.8) * 3.0;
        if (airborne) fc = (std::max)(fc, 7.5);
        else if (rising) fc = (std::max)(fc, 7.0);
        const bool fast = airborne || rising;
        const double alpha = (std::min)(fast ? 0.92 : 0.85, cutoff_alpha(fc, dts));
        const double max_step = (std::max)(0.05, (fast ? 0.22 : 0.14) * (dts / kRefDt));
        offset_ += std::clamp(eff_target - offset_, -max_step, max_step) * alpha;
        return offset_;
    }

private:
    void adapt_base(double a, double hip_y, double sh_y, double torso_h) {
        base_hip_y_ += a * (hip_y - base_hip_y_);
        base_sh_y_ += a * (sh_y - base_sh_y_);
        base_torso_h_ += a * (torso_h - base_torso_h_);
    }

    bool   valid_ = false;
    bool   has_base_ = false;
    double base_hip_y_ = 0.0, base_sh_y_ = 0.0, base_torso_h_ = 0.0;
    double offset_ = 0.0;
    double prev_target_ = 0.0;
    double vel_ = 0.0;
    bool   was_airborne_ = false;
    double air_s_ = 0.0;
    double air_vy_ = 0.0;
    bool   has_lost_ts_ = false;
    double lost_ts_s_ = 0.0;
    double still_s_ = 0.0;
    bool   has_still_ = false;
    double still_hip_y_ = 0.0;
};

struct RootTrackerOutput {
    Vec3   hip_m{};               // hip centre after the root sway filter (camera frame, see RootTrackerConfig)
    Vec3   raw_hip_m{};           // the same before it
    double room_z_m = 0.0;        // room depth used for the projection
    double offset_y_m = 0.0;      // squat / jump offset from the standing reference
    bool   airborne = false;
    bool   stereo_used = false;   // this frame's stereo moved the depth (-> LPSCAM_DEPTH_STEREO)
};

class RootTrackerCpp {
public:
    RootTrackerConfig&       config() { return cfg_; }
    const RootTrackerConfig& config() const { return cfg_; }

    /* New body or new session. The configuration is kept. */
    void reset() {
        depth_.reset();
        mono_.reset();
        anchor_mono_ = anchor_z_ = stale_s_ = 0.0;
        floor_.reset();
        x_.reset();
        y_.reset();
        sway_.reset();
        has_level_ = false;
        level_ = 0.0;
        out_ = RootTrackerOutput{};
    }

    /*
     * The body was lost (coasting expired) but may be the same dancer when it returns (Python reset_transient):
     * room depth, floor level and the standing reference (3 s) survive.
     */
    void reset_transient(double now_s) {
        x_.reset();
        y_.reset_preserving_baseline(now_s);
        sway_.reset();
    }

    /* Another dancer took this slot (Python SessionBodyCache reset): the learned size and floor level are dropped. */
    void on_dancer_switch() {
        mono_.reset();
        anchor_mono_ = 0.0;
        floor_.reset();
    }

    /*
     * One detected frame (not called on coasted frames).
     *   norm    raw 2D landmarks of this frame          world   raw hip-centred world landmarks (C++ frame)
     *   stereo  result of this frame's triangulation, nullptr when there is no stereo pair at all
     *   width / height  size of the matched image       now_s   monotonic clock
     *   dt      seconds since this body's last DETECTED frame, not clamped (<= 0: unknown)
     */
    const RootTrackerOutput& update(const RootNormPose& norm, const std::array<Vec3, lm::COUNT>& world,
                                    const StereoFrameResult* stereo, uint32_t width, uint32_t height,
                                    double baseline_m, double now_s, double dt) {
        RoomDepthTrackerCpp::Samples s{};
        if (stereo) {
            static constexpr std::array<std::pair<int, int>, 5> kMap{ {
                { RoomDepthTrackerCpp::HEAD, lm::NOSE },
                { RoomDepthTrackerCpp::SHOULDER_LEFT, lm::LEFT_SHOULDER },
                { RoomDepthTrackerCpp::SHOULDER_RIGHT, lm::RIGHT_SHOULDER },
                { RoomDepthTrackerCpp::HIP_LEFT, lm::LEFT_HIP },
                { RoomDepthTrackerCpp::HIP_RIGHT, lm::RIGHT_HIP },
            } };
            const double hip_z = 0.5 * (world[lm::LEFT_HIP].z + world[lm::RIGHT_HIP].z);
            for (const auto& [slot, j] : kMap) {
                const auto& o = stereo->joints[static_cast<size_t>(j)];
                auto& d = s[static_cast<size_t>(slot)];
                d.valid = o.valid;
                d.z_m = o.z_m;
                d.conf = norm[static_cast<size_t>(j)].visibility * o.ncc;
                d.offset_z_m = world[static_cast<size_t>(j)].z - hip_z;
            }
        }
        const double fb = kPs4NominalFocal1280 * (static_cast<double>(width) / kPs4NominalRefW) * baseline_m;
        return update_with_samples(norm, world, s, stereo != nullptr, fb, width, height, now_s, dt);
    }

    /* The same with the depth samples given directly (all 8 Python torso points can be used). */
    const RootTrackerOutput& update_with_samples(const RootNormPose& norm, const std::array<Vec3, lm::COUNT>& world,
                                                 const RoomDepthTrackerCpp::Samples& samples, bool has_stereo_pair,
                                                 double focal_baseline, uint32_t width, uint32_t height,
                                                 double now_s, double dt) {
        const double aspect = (width > 0u && height > 0u) ? static_cast<double>(width) / height : 4.0 / 3.0;

        // Room depth: stereo (held for ever once measured), else apparent size, else the configured distance
        const bool follow = cfg_.mono_follow;
        // Followed as a ratio, so it may leave the published range; the result is clamped below
        if (follow) mono_.set_limits(0.40, 9.0);
        if (follow || (!has_stereo_pair && !depth_.has_depth())) mono_.update(norm, cfg_.baseline_z_m, dt, aspect);
        depth_.set_limits(cfg_.min_room_z_m, cfg_.max_room_z_m);
        out_.stereo_used = depth_.update(has_stereo_pair ? samples : RoomDepthTrackerCpp::Samples{}, focal_baseline, dt);
        if (follow) follow_apparent_size(dt);
        double z = cfg_.baseline_z_m;
        if (depth_.has_depth()) z = depth_.depth_m();
        else if (follow && mono_.has_depth()) z = std::clamp(mono_.depth_m(), cfg_.min_room_z_m, cfg_.max_room_z_m);
        else if (!has_stereo_pair && mono_.has_depth()) z = std::clamp(mono_.depth_m(), 1.75, 3.40);

        floor_.observe(norm);

        // Python does not apply shifts below 0.01 mm
        auto shift = [](double d) { return std::fabs(d) < 1e-5 ? 0.0 : d; };
        const double x = shift(x_.update(norm, z, dt, cfg_));
        const double dy = y_.update(norm, z, dt, now_s, aspect, floor_.valid(), floor_.y_norm(), cfg_);
        const double y = cfg_.fixed_hip_level ? cfg_.room_hip_y_m + shift(dy) : camera_level(norm, world, z) + shift(dy);

        out_.raw_hip_m = { x, y, z };
        out_.room_z_m = z;
        out_.offset_y_m = dy;
        out_.airborne = y_.airborne();
        // Last, so the camera-space shifts above are steadied too
        if (cfg_.root_sway_enabled) {
            out_.hip_m = sway_.filter_root(out_.raw_hip_m, (dt > 0.0 && std::isfinite(dt)) ? dt : root_detail::kRefDt);
        } else {
            sway_.reset();
            out_.hip_m = out_.raw_hip_m;
        }
        return out_;
    }

    /*
     * Slot anchor (mean of 2 shoulders + 2 hips) for the FILTERED world landmarks that will be published, so the
     * hip centre rebuilt by the DLL (anchor + hip - anchor in world) is exactly out.hip_m.
     */
    Vec3 anchor_from_hip(const std::array<Joint3D, lm::COUNT>& published_world) const {
        const Vec3 sh = (published_world[lm::LEFT_SHOULDER].pos + published_world[lm::RIGHT_SHOULDER].pos) * 0.5;
        const Vec3 hip = (published_world[lm::LEFT_HIP].pos + published_world[lm::RIGHT_HIP].pos) * 0.5;
        const Vec3 off = (sh - hip) * 0.5;
        const Vec3 a = std::isfinite(off.norm_sq()) ? out_.hip_m + off : out_.hip_m;
        return { a.x, a.y, std::clamp(a.z, 0.60, 5.0) };
    }

    const RootTrackerOutput&      output() const { return out_; }
    const RoomDepthTrackerCpp&    room_depth() const { return depth_; }
    const MonoRoomDepthCpp&       mono_depth() const { return mono_; }
    const FloorLevelCpp&          floor_level() const { return floor_; }
    const CameraSpaceXTrackerCpp& x_tracker() const { return x_; }
    const CameraSpaceYTrackerCpp& y_tracker() const { return y_; }

    bool has_apparent_size() const { return mono_.has_depth(); }

private:
    static constexpr double kStereoStaleS = 0.5;

    void follow_apparent_size(double dt) {
        if (!mono_.has_depth() || !depth_.has_depth()) return;
        if (out_.stereo_used || !(anchor_mono_ > 0.0)) {
            anchor_mono_ = mono_.depth_m();
            anchor_z_ = depth_.depth_m();
            stale_s_ = 0.0;
            return;
        }
        const double dts = (dt > 0.0 && std::isfinite(dt)) ? dt : root_detail::kRefDt;
        stale_s_ += dts;
        if (stale_s_ < kStereoStaleS) return;
        const double target = anchor_z_ * mono_.depth_m() / anchor_mono_;
        depth_.follow(depth_.depth_m() + (target - depth_.depth_m()) * (1.0 - std::exp(-dts / 0.25)));
    }

    double anchor_mono_ = 0.0;   // apparent-size depth and stereo depth at the last usable stereo frame
    double anchor_z_ = 0.0;
    double stale_s_ = 0.0;

    /*
     * Camera-space height of the standing reference. As the reference adapts, this level and the offset move by
     * opposite amounts, so relearning it does not move the body.
     */
    double camera_level(const RootNormPose& n, const std::array<Vec3, lm::COUNT>& world, double z) {
        using root_detail::vis;
        const double m_per_norm = z * kPs4NominalRefH / kPs4NominalFocal1280;
        double level = std::numeric_limits<double>::quiet_NaN();
        if (y_.has_baseline()) {
            level = (0.5 - y_.base_hip_y_norm()) * m_per_norm;
        } else if ((std::min)(vis(n[lm::LEFT_HIP]), vis(n[lm::RIGHT_HIP])) >= 0.30) {
            level = (0.5 - 0.5 * (n[lm::LEFT_HIP].y + n[lm::RIGHT_HIP].y)) * m_per_norm;
        } else if ((std::min)(vis(n[lm::LEFT_SHOULDER]), vis(n[lm::RIGHT_SHOULDER])) >= 0.30) {
            // Hips never seen yet: from the shoulders, brought down by the torso of the world landmarks
            const double torso = 0.5 * (world[lm::LEFT_SHOULDER].y + world[lm::RIGHT_SHOULDER].y) -
                                 0.5 * (world[lm::LEFT_HIP].y + world[lm::RIGHT_HIP].y);
            level = (0.5 - 0.5 * (n[lm::LEFT_SHOULDER].y + n[lm::RIGHT_SHOULDER].y)) * m_per_norm - torso;
        }
        if (std::isfinite(level)) {
            level_ = level;
            has_level_ = true;
        }
        return has_level_ ? level_ : 0.0;
    }

    RootTrackerConfig      cfg_{};
    RoomDepthTrackerCpp    depth_;
    MonoRoomDepthCpp       mono_;
    FloorLevelCpp          floor_;
    CameraSpaceXTrackerCpp x_;
    CameraSpaceYTrackerCpp y_;
    RootSwayFilterCpp      sway_;
    bool                   has_level_ = false;
    double                 level_ = 0.0;
    RootTrackerOutput      out_{};
};

} // namespace skalitz
