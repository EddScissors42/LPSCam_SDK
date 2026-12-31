/*
 * Skalitz C++20 Engine — Arm identity, entanglement and crossover guards
 *
 * Port of the `kinematics/arm_guards.py` calls made by `UnifiedSkeletonEstimator.apply` (skeleton_estimator.py),
 * in the same order and with the same constants. They run on the raw measurement, before anything is fused:
 *   1. _enforce_3d_spin_continuity:  a ~180 deg shoulder yaw jump is a left/right flip: shoulders + arms swapped back
 *   2. _update_spin_state:           shoulder yaw velocity, side profile, 0.28 s spin hold
 *   3. _update_torso_frame:          smoothed (right, up, back) torso basis the arm anchors live in
 *   4. _guard_arm_entanglement:      un-swaps the arms; an occluded arm glued onto the visible one is held at its last
 *                                    clean pose (torso frame) until both arms are separated for 2 frames. Not in Python:
 *                                    set_hold_limit_enabled() ends the hold early (arms seen, or held too long)
 *   5. _guard_cross_arm_trajectory:  wrists that bounce back at the apex of an X-cross are swapped (pass-through)
 *   6. _guard_arm_crossover_layers:  keeps the back wrist >= 6 cm behind the front one while they overlap in the image
 *
 * FRAME: Kinect-25 joints in the PYTHON frame (metres; +X = -image right, i.e. x_py = -x_cpp, +Y up, +Z away from the
 * camera), each {x, y, z, conf}. The *_blazepose_33 adapters take the C++ hip-centred landmarks and convert.
 *
 * CALL ORDER, once per detected frame:
 *   first frame after reset():  start(raw)                        (no guard runs, as in Python `_start`)
 *   every other frame:          process(raw, dt), fuse the result, then set_prev(filtered)
 * where `filtered` is the filter state x of this frame (before prediction, jolts, body fit and rest filters).
 *
 * `_guard_rear_arm_occlusion` is not ported: UnifiedSkeletonEstimator never calls it, so Python's `_rear_occ_anchor`
 * is always empty there.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include "vec3.hpp"

namespace skalitz {

class ArmGuardsCpp {
public:
    static constexpr int kJoints = 25;
    using Joint    = std::array<double, 4>;           // x, y, z, conf
    using Skeleton = std::array<Joint, kJoints>;      // Kinect v2 JointType order, Python frame

    enum class Side { None = 0, Left = 1, Right = 2 };

    /* What process() did to the arms this frame (all clear when the input went through untouched). */
    struct Result {
        bool shoulders_swapped = false;   // spin flip: joints 4..7 <-> 8..11
        bool legs_swapped      = false;   // ... and 12..15 <-> 16..19 when the hip line turned too
        bool arms_swapped      = false;   // entanglement un-swap: 5..7 <-> 9..11
        bool wrists_swapped    = false;   // X-cross bounce: 6, 7 <-> 10, 11
        bool elbows_swapped    = false;   // ... and 5 <-> 9 with them (only together with wrists_swapped)
        Side replaced          = Side::None;   // arm whose elbow/wrist/hand were overwritten by the anchor
        double replace_blend   = 0.0;     // 1 = fully anchored (conf 0.28), 0.5 = halfway release frame
        Side layer_back        = Side::None;   // arm whose wrist/hand depth and conf the crossover layer adjusted
        double layer_nudge_z   = 0.0;     // depth added to that wrist and hand (m)
        Side just_unlocked     = Side::None;   // the anchored arm was released this frame
        bool spin_active       = false;
        bool side_profile      = false;
        // Net effect of every swap: source[j] is the INPUT joint whose data now sits in j (identity elsewhere).
        // Anything stored per joint next to the skeleton (sigma, pinky, thumb) is carried with it.
        std::array<int, kJoints> source{};

        Result() { for (int j = 0; j < kJoints; ++j) source[static_cast<size_t>(j)] = j; }
        bool any_swap() const { return shoulders_swapped || arms_swapped || wrists_swapped; }
        bool changed() const { return any_swap() || replaced != Side::None || layer_back != Side::None; }
    };

    static constexpr double kRefDt          = 1.0 / 30.0;
    static constexpr double kSpinYawVelRps  = 2.2;     // rad/s that trigger the spin state
    static constexpr double kSpinHoldMaxS   = 0.28;    // held across the back-facing phase
    static constexpr double kMaxCoordM      = 1000.0;  // a coordinate beyond this is garbage, not a joint

    ArmGuardsCpp() { reset(); }

    /* Call wherever the skeleton estimator is reset (Python's plain and transient resets both clear this). */
    void reset() {
        has_prev_ = false;
        prev_ = {};
        entangled_ = Side::None;
        anchor_ = {};
        unlock_streak_ = 0;
        hold_s_ = 0.0;
        hold_spent_ = false;
        has_clean_ = {};
        clean_ = {};
        has_yaw_ = false;
        prev_yaw_ = 0.0;
        yaw_vel_ = 0.0;
        spin_hold_s_ = 0.0;
        // flip_streak_ is kept: Python's reset() does not clear `_spin_flip_streak` either
        torso_ready_ = false;
        u_right_ = { 1.0, 0.0, 0.0 };
        u_up_    = { 0.0, 1.0, 0.0 };
        u_back_  = { 0.0, 0.0, 1.0 };
        layer_back_ = Side::None;
        layer_age_ = 0.0;
        cross_vel_l_ = cross_vel_r_ = {};
        cross_entry_l_ = cross_entry_r_ = {};
        cross_window_s_ = 0.0;
        last_ = Result{};
    }

    /* First frame of a track: seeds yaw, torso frame and previous pose; the joints are not touched. */
    void start(const Skeleton& joints) {
        last_ = Result{};
        if (!usable(joints)) return;
        update_spin_state(joints, kRefDt);
        update_torso_frame(joints, kRefDt);
        set_prev(joints);
    }

    /* Filter state of the frame just fused (positions used: joints 4..11). Non-finite input keeps the old one. */
    void set_prev(const Skeleton& filtered) {
        if (!usable(filtered)) return;
        prev_ = filtered;
        has_prev_ = true;
    }

    /*
     * Runs all the guards on `joints` in place. `dt_sec` is the frame time in seconds (clamped to 0.004..0.10 as in
     * Python). A frame with a non-finite joint the guards need is left as it came and changes no state.
     */
    const Result& process(Skeleton& joints, double dt_sec) {
        last_ = Result{};
        if (!usable(joints)) return last_;
        const double dt = std::isfinite(dt_sec) ? std::clamp(dt_sec, 0.004, 0.10) : kRefDt;
        enforce_spin_continuity(joints, dt);
        update_spin_state(joints, dt);
        update_torso_frame(joints, dt);
        if (!has_prev_) return last_;
        guard_entanglement(joints, std::isfinite(dt_sec) ? (std::max)(0.0, dt_sec) : kRefDt);
        if (cross_trajectory_on_) guard_cross_trajectory(joints, dt);
        guard_crossover_layers(joints, dt);
        return last_;
    }

    const Result& last() const { return last_; }

    /*
     * Switch for guard 5 (not in Python, on by default = Python behaviour, kept across reset()). The reference reads
     * a brisk clap (wrists closing to about 10 cm or less, then rebounding) as an X-cross bounce and swaps the wrists.
     */
    void set_cross_trajectory_enabled(bool on) { cross_trajectory_on_ = on; if (!on) cross_window_s_ = 0.0; }

    /*
     * Limit of the hold in guard 4 (not in Python, off by default = Python behaviour, kept across reset()). Two arms
     * swung to the same side overlap in the image without either being lost: the reference then held one of them for
     * seconds, up to half a metre from where it was seen. With the limit an arm is let go when both elbows and both
     * wrists are seen for two frames, or after kHoldLimitS of holding, and is not held again until both the elbows and
     * the wrists come apart in the image. The time counts per overlap: holds of the same overlap share it.
     */
    void set_hold_limit_enabled(bool on) { hold_limit_on_ = on; if (!on) { hold_s_ = 0.0; hold_spent_ = false; } }
    bool   has_prev() const { return has_prev_; }
    Side   entangled() const { return entangled_; }
    int    unlock_streak() const { return unlock_streak_; }
    double yaw() const { return prev_yaw_; }
    double yaw_vel_rps() const { return yaw_vel_; }
    double spin_hold_s() const { return spin_hold_s_; }
    int    flip_streak() const { return flip_streak_; }
    double cross_window_s() const { return cross_window_s_; }
    Side   layer_side() const { return layer_back_; }
    double layer_age_s() const { return layer_age_; }
    const Vec3& torso_right() const { return u_right_; }
    const Vec3& torso_up() const { return u_up_; }
    const Vec3& torso_back() const { return u_back_; }

    // ------------------------------------------------------------------------------------- BlazePose-33 adapters

    using Pose33 = std::array<Joint3D, lm::COUNT>;

    /* Hip-centred C++ landmarks -> the joints the guards read (0, 4..20); the other joints stay zero. */
    static Skeleton from_blazepose_33(const Pose33& w) {
        Skeleton k{};
        for (int j = 4; j < 12; ++j) k[static_cast<size_t>(j)] = to_python(w[static_cast<size_t>(kArmLm[static_cast<size_t>(j - 4)])]);
        for (int i = 0; i < 4; ++i) {
            k[static_cast<size_t>(12 + i)] = to_python(w[static_cast<size_t>(kLegLm[static_cast<size_t>(i)])]);
            k[static_cast<size_t>(16 + i)] = to_python(w[static_cast<size_t>(kLegLm[static_cast<size_t>(i)] + 1)]);
        }
        k[0]  = midpoint(w[lm::LEFT_HIP], w[lm::RIGHT_HIP]);
        k[20] = midpoint(w[lm::LEFT_SHOULDER], w[lm::RIGHT_SHOULDER]);
        return k;
    }

    void start_blazepose_33(const Pose33& world) { start(from_blazepose_33(world)); }
    void set_prev_blazepose_33(const Pose33& filtered) { set_prev(from_blazepose_33(filtered)); }

    /*
     * process() on C++ landmarks in place. Shoulders, elbows, wrists and index landmarks take the guarded joints;
     * pinky and thumb follow the wrist they belong to (same offset from it), with the confidence change of the hand.
     */
    const Result& process_blazepose_33(Pose33& world, double dt_sec) {
        Skeleton k = from_blazepose_33(world);
        process(k, dt_sec);
        if (!last_.changed()) return last_;
        const Pose33 in = world;
        if (last_.legs_swapped) {
            for (int l = lm::LEFT_HIP; l < lm::RIGHT_FOOT_INDEX; l += 2) std::swap(world[static_cast<size_t>(l)], world[static_cast<size_t>(l + 1)]);
        }
        for (int j = 4; j < 12; ++j) {
            const Joint& p = k[static_cast<size_t>(j)];
            world[static_cast<size_t>(kArmLm[static_cast<size_t>(j - 4)])] = { { -p[0], p[1], p[2] }, static_cast<float>(p[3]) };
        }
        constexpr int kExtra[2][2] = { { lm::LEFT_PINKY, lm::LEFT_THUMB }, { lm::RIGHT_PINKY, lm::RIGHT_THUMB } };
        for (int s = 0; s < 2; ++s) {
            const int wr_out = s == 0 ? 6 : 10;
            const int from = last_.source[static_cast<size_t>(wr_out)] == 6 ? 0 : 1;
            const Vec3 wrist_in  = in[from == 0 ? lm::LEFT_WRIST : lm::RIGHT_WRIST].pos;
            const Vec3 wrist_out = world[s == 0 ? lm::LEFT_WRIST : lm::RIGHT_WRIST].pos;
            const Side side = s == 0 ? Side::Left : Side::Right;
            for (int e = 0; e < 2; ++e) {
                Joint3D x = in[static_cast<size_t>(kExtra[from][e])];
                x.pos = x.pos + (wrist_out - wrist_in);
                double c = x.conf;
                if (last_.replaced == side) c = last_.replace_blend >= 0.99 ? kAnchorConf : (std::max)(c, kAnchorConf);
                if (last_.layer_back == side) c = layer_conf(c);
                x.conf = static_cast<float>(c);
                world[static_cast<size_t>(kExtra[s][e])] = x;
            }
        }
        return last_;
    }

private:
    static constexpr double kAnchorConf = 0.28;
    static constexpr double kHoldLimitS = 0.70;       // longest hold per overlap with set_hold_limit_enabled()
    static constexpr std::array<int, 8> kArmLm = {   // Kinect joints 4..11
        lm::LEFT_SHOULDER, lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_INDEX,
        lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_INDEX
    };
    static constexpr std::array<int, 4> kLegLm = {   // Kinect joints 12..15; the right ones follow each
        lm::LEFT_HIP, lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_FOOT_INDEX
    };
    using Offsets = std::array<Vec3, 3>;              // elbow, wrist, hand from the shoulder, in the torso frame
    struct Vec2 { double x = 0.0, y = 0.0; };

    static Joint to_python(const Joint3D& j) { return { -j.pos.x, j.pos.y, j.pos.z, static_cast<double>(j.conf) }; }
    static Joint midpoint(const Joint3D& a, const Joint3D& b) {
        const Vec3 m = (a.pos + b.pos) * 0.5;
        // NaN-propagating minimum, so a bad confidence on either side is seen by usable()
        const double ca = a.conf, cb = b.conf;
        return { -m.x, m.y, m.z, (ca < cb || std::isnan(ca)) ? ca : cb };
    }

    static bool usable(const Skeleton& s) {
        auto ok = [&](size_t j) {
            for (size_t k = 0; k < 4; ++k) if (!(std::fabs(s[j][k]) <= kMaxCoordM)) return false;
            return true;
        };
        if (!ok(0) || !ok(20)) return false;
        for (size_t j = 4; j < 12; ++j) if (!ok(j)) return false;
        return true;
    }

    static Vec3 sub(const Joint& a, const Joint& b) { return { a[0] - b[0], a[1] - b[1], a[2] - b[2] }; }
    static double d3(const Joint& a, const Joint& b) { return sub(a, b).norm(); }
    static double dxy(const Joint& a, const Joint& b) { return std::hypot(a[0] - b[0], a[1] - b[1]); }
    static double layer_conf(double c) { return (std::max)(0.42, (std::min)(c, 0.65)); }
    static double cutoff_alpha(double fc, double dt) { return 1.0 - std::exp(-2.0 * kPi * fc * dt); }
    static double wrap_pi(double a) {
        while (a > kPi) a -= 2.0 * kPi;
        while (a < -kPi) a += 2.0 * kPi;
        return a;
    }
    static bool unit(const Vec3& v, Vec3& out) {
        const double n = v.norm();
        if (!(n >= 1e-6)) return false;
        out = v * (1.0 / n);
        return true;
    }

    void swap_joints(Skeleton& s, size_t a, size_t b) {
        std::swap(s[a], s[b]);
        std::swap(last_.source[a], last_.source[b]);
    }

    Vec3 to_torso(const Vec3& v) const { return { dot(v, u_right_), dot(v, u_up_), dot(v, u_back_) }; }
    Vec3 to_world(const Vec3& l) const { return u_right_ * l.x + u_up_ * l.y + u_back_ * l.z; }

    // ------------------------------------------------------------------------------------------ spin continuity

    void enforce_spin_continuity(Skeleton& j, double dt) {
        const Vec3 sh = sub(j[8], j[4]);
        if (sh.norm() < 0.14 || (std::min)(j[4][3], j[8][3]) < 0.30) return;
        if (!has_yaw_) return;

        const double yaw_obs = std::atan2(sh.z, sh.x);
        const double pred = prev_yaw_ + yaw_vel_ * (std::min)(0.08, (std::max)(0.004, dt));
        const double err_direct  = std::fabs(wrap_pi(yaw_obs - pred));
        const double err_flipped = std::fabs(wrap_pi((yaw_obs + kPi) - pred));

        // A sudden ~180 deg jump whose flipped yaw fits the predicted phase much better is a left/right flip,
        // unless it has already lasted 8 frames (then the new orientation is accepted).
        if (err_direct > 1.85 && err_flipped + 0.55 < err_direct && flip_streak_ < 8) {
            ++flip_streak_;
            for (size_t k = 4; k < 8; ++k) swap_joints(j, k, k + 4);
            last_.shoulders_swapped = true;
            // The network may flip the whole body or the shoulders alone: the legs follow only if the hip line turned too
            if (has_prev_) {
                const Vec3 now = sub(j[16], j[12]), was = sub(prev_[16], prev_[12]);
                if ((std::min)(now.norm(), was.norm()) >= 0.08 && dot(now, was) < 0.0) {
                    for (size_t k = 12; k < 16; ++k) swap_joints(j, k, k + 4);
                    last_.legs_swapped = true;
                }
            }
            return;
        }
        flip_streak_ = 0;
    }

    void update_spin_state(const Skeleton& j, double dt) {
        const Vec3 sh = sub(j[8], j[4]);
        const double sh_3d = sh.norm();
        const bool side_profile = sh_3d >= 0.18 && std::fabs(sh.x) < 0.15;
        if (sh_3d >= 0.16 && (std::min)(j[4][3], j[8][3]) >= 0.35) {
            const double yaw = std::atan2(sh.z, sh.x);
            if (has_yaw_) {
                const double dyaw = wrap_pi(yaw - prev_yaw_);
                // A one-frame 180 deg shoulder flip must not poison the angular velocity
                if (std::fabs(dyaw) < 1.85) {
                    yaw_vel_ = yaw_vel_ + cutoff_alpha(3.0, dt) * (dyaw / (std::max)(1e-4, dt) - yaw_vel_);
                }
            }
            prev_yaw_ = yaw;
            has_yaw_ = true;
        } else {
            yaw_vel_ *= 0.85;
        }

        if (std::fabs(yaw_vel_) >= kSpinYawVelRps || (side_profile && std::fabs(yaw_vel_) >= 1.2)) {
            spin_hold_s_ = kSpinHoldMaxS;
        } else {
            spin_hold_s_ = (std::max)(0.0, spin_hold_s_ - dt);
        }
        last_.side_profile = side_profile;
        last_.spin_active = spin_hold_s_ > 0.0 || side_profile;
    }

    void update_torso_frame(const Skeleton& j, double dt) {
        const Vec3 spine = sub(j[20], j[0]);
        Vec3 raw_up;
        if (!unit(spine, raw_up) || spine.norm() < 0.15) raw_up = { 0.0, 1.0, 0.0 };

        const Vec3 sh = sub(j[8], j[4]);
        Vec3 raw_right;
        bool has_right = false;
        if (sh.norm() >= 0.16 && (std::min)(j[4][3], j[8][3]) >= 0.45) {
            const Vec3 proj = sh - raw_up * dot(sh, raw_up);
            if (proj.norm() >= 0.10) has_right = unit(proj, raw_right);
        }
        if (!has_right) {
            if (torso_ready_) return;
            raw_right = { 1.0, 0.0, 0.0 };
        }

        if (!torso_ready_) {
            u_up_ = raw_up;
            if (!unit(raw_right - u_up_ * dot(raw_right, u_up_), u_right_)) u_right_ = { 1.0, 0.0, 0.0 };
            if (!unit(cross(u_right_, u_up_), u_back_)) u_back_ = { 0.0, 0.0, 1.0 };
            torso_ready_ = true;
            return;
        }

        // 0.5 at 30 Hz, as an equivalent continuous-time factor
        const double a = std::fabs(dt - kRefDt) < 1e-6 ? 0.50 : 1.0 - std::pow(0.50, dt / kRefDt);
        Vec3 v;
        if (unit(u_up_ + (raw_up - u_up_) * a, v)) u_up_ = v;
        const Vec3 right = u_right_ + (raw_right - u_right_) * a;
        if (unit(right - u_up_ * dot(right, u_up_), v)) u_right_ = v;
        if (unit(cross(u_right_, u_up_), v)) u_back_ = v;
    }

    // --------------------------------------------------------------------------------------------- entanglement

    static size_t shoulder_of(Side s) { return s == Side::Left ? 4u : 8u; }
    static size_t slot_of(Side s) { return s == Side::Left ? 0u : 1u; }

    Offsets arm_offsets(const Skeleton& j, Side side) const {
        const size_t sh = shoulder_of(side);
        return { to_torso(sub(j[sh + 1], j[sh])), to_torso(sub(j[sh + 2], j[sh])), to_torso(sub(j[sh + 3], j[sh])) };
    }

    void apply_anchor(Skeleton& out, Side side, double blend) {
        const size_t sh_i = shoulder_of(side);
        const Joint sh = out[sh_i];
        for (size_t k = 0; k < 3; ++k) {
            Joint& o = out[sh_i + 1 + k];
            const Vec3 d = to_world(anchor_[k]);
            const Vec3 anc{ sh[0] + d.x, sh[1] + d.y, sh[2] + d.z };
            if (blend >= 0.99) {
                o = { anc.x, anc.y, anc.z, kAnchorConf };
            } else {
                for (size_t c = 0; c < 3; ++c) o[c] = o[c] + (anc[c] - o[c]) * blend;
                o[3] = (std::max)(o[3], kAnchorConf);
            }
        }
        last_.replaced = side;
        last_.replace_blend = blend;
    }

    Offsets make_anchor(Side side) const {
        // The previous pose only when its arms were separated both in 3D and in the camera plane
        if (d3(prev_[5], prev_[9]) >= 0.22 && d3(prev_[6], prev_[10]) >= 0.18 &&
            dxy(prev_[5], prev_[9]) >= 0.22 && dxy(prev_[6], prev_[10]) >= 0.20) {
            return arm_offsets(prev_, side);
        }
        // ... else the last clean pose of this arm (slow drift), else behind the lower back
        if (has_clean_[slot_of(side)]) return clean_[slot_of(side)];
        const double sx = side == Side::Left ? -1.0 : 1.0;
        return { Vec3{ sx * 0.08, -0.26, 0.10 }, Vec3{ sx * 0.02, -0.40, 0.16 }, Vec3{ -sx * 0.03, -0.44, 0.18 } };
    }

    /* Which arm is the occluded impostor glued onto the visible one. */
    Side pick_impostor(const Skeleton& o, double conf_l, double conf_r) const {
        const double own_l = (d3(o[5], o[4]) - d3(o[5], o[8])) + 0.6 * (dxy(o[5], o[4]) - dxy(o[5], o[8]));
        const double own_r = (d3(o[9], o[8]) - d3(o[9], o[4])) + 0.6 * (dxy(o[9], o[8]) - dxy(o[9], o[4]));
        const double jump_l = d3(o[6], prev_[6]);
        const double jump_r = d3(o[10], prev_[10]);
        const double back_l = (std::max)(0.0, o[5][2] - o[9][2]);
        const double back_r = (std::max)(0.0, o[9][2] - o[5][2]);
        const double imp_l = own_l + 0.35 * (conf_r - conf_l) + 0.25 * (jump_l - jump_r) + 0.20 * back_l;
        const double imp_r = own_r + 0.35 * (conf_l - conf_r) + 0.25 * (jump_r - jump_l) + 0.20 * back_r;
        return imp_l >= imp_r ? Side::Left : Side::Right;
    }

    void guard_entanglement(Skeleton& out, double dt_s) {   // dt_s not clamped: only the hold limit uses it
        // 1) Sudden left/right arm cross-assignment
        const double straight = d3(out[5], prev_[5]) + d3(out[6], prev_[6]) + d3(out[9], prev_[9]) + d3(out[10], prev_[10]);
        const double swapped  = d3(out[5], prev_[9]) + d3(out[6], prev_[10]) + d3(out[9], prev_[5]) + d3(out[10], prev_[6]);
        const double min_straight = last_.spin_active ? 0.30 : 0.38;
        const double ratio        = last_.spin_active ? 0.60 : 0.48;
        // Raw arms that already fit their own shoulders clearly better mean the previous pose had the labels wrong
        const bool raw_fits = d3(out[9], out[4]) + d3(out[5], out[8]) > d3(out[5], out[4]) + d3(out[9], out[8]) + 0.10;
        if (straight > min_straight && swapped < straight * ratio && !raw_fits) {
            for (size_t k = 5; k < 8; ++k) swap_joints(out, k, k + 4);
            last_.arms_swapped = true;
        }

        // 2) Separations, forearm parallelism (image plane) and confidences
        const double wr_sep    = d3(out[6], out[10]);
        const double el_sep    = d3(out[5], out[9]);
        const double wr_sep_xy = dxy(out[6], out[10]);
        const double el_sep_xy = dxy(out[5], out[9]);
        const double f_dot     = forearm_dot(out);
        const double conf_l    = (std::min)(out[5][3], out[6][3]);
        const double conf_r    = (std::min)(out[9][3], out[10][3]);

        if (entangled_ == Side::None && el_sep_xy >= 0.24 && wr_sep_xy >= 0.20) {
            if (conf_l >= 0.70) { clean_[0] = arm_offsets(out, Side::Left);  has_clean_[0] = true; }
            if (conf_r >= 0.70) { clean_[1] = arm_offsets(out, Side::Right); has_clean_[1] = true; }
        }

        // Both arms clearly in front of the torso: nothing is hidden behind the back, never freeze an arm
        const double torso_z = out[0][2];
        const bool frontal = out[5][2] < torso_z - 0.06 && out[9][2] < torso_z - 0.06 &&
                             out[6][2] < torso_z - 0.08 && out[10][2] < torso_z - 0.08 &&
                             (std::min)(conf_l, conf_r) >= 0.55;
        // An elbow closer to the opposite shoulder than to its own
        bool stolen = false;
        if (!frontal) {
            const Joint& sl = out[4];
            const Joint& sr = out[8];
            stolen = d3(out[5], sr) < d3(out[5], sl) - 0.04 || dxy(out[5], sr) < dxy(out[5], sl) - 0.04 ||
                     d3(out[9], sl) < d3(out[9], sr) - 0.04 || dxy(out[9], sl) < dxy(out[9], sr) - 0.04;
        }
        const bool low_conf = (std::min)(conf_l, conf_r) < 0.70;

        // Hold limit: both arms seen, or this overlap was let go already or has used up its time
        if (el_sep_xy >= 0.24 && wr_sep_xy >= 0.20) {
            hold_s_ = 0.0;
            hold_spent_ = false;
        }
        if (hold_limit_on_ && entangled_ != Side::None) hold_s_ += dt_s;
        const bool let_go = hold_limit_on_ && (!low_conf || hold_spent_ || hold_s_ > kHoldLimitS);

        if (entangled_ != Side::None) {
            const double weak = entangled_ == Side::Left ? conf_l : conf_r;
            const bool collapsed = (el_sep < 0.16 && wr_sep < 0.16) || (el_sep_xy < 0.14 && wr_sep_xy < 0.14);
            const bool fused = wr_sep_xy < 0.14 && el_sep_xy < 0.18 && f_dot > 0.70 && (weak < 0.72 || stolen);
            const bool glued = (wr_sep < 0.16 || el_sep < 0.16 || wr_sep_xy < 0.14 || el_sep_xy < 0.14) && weak < 0.70;
            if ((collapsed || fused || glued) && !frontal && !let_go) {
                unlock_streak_ = 0;
                apply_anchor(out, entangled_, 1.0);
                return;
            }
            if (++unlock_streak_ < 2) {
                apply_anchor(out, entangled_, 0.50);   // halfway release on the first clean frame
                return;
            }
            if (let_go) hold_spent_ = true;
            last_.just_unlocked = entangled_;
            entangled_ = Side::None;
            unlock_streak_ = 0;
        }

        // Trigger A: both elbows and both wrists overlap
        bool hit = false;
        if (frontal) {
            hit = el_sep < 0.09 && wr_sep < 0.09;
        } else if (low_conf) {
            hit = (el_sep < 0.20 && wr_sep < 0.18) || (el_sep_xy < 0.16 && wr_sep_xy < 0.16);
        } else {
            hit = ((el_sep < 0.14 && wr_sep < 0.14) || (el_sep_xy < 0.12 && wr_sep_xy < 0.12)) &&
                  (stolen || (el_sep < 0.09 && wr_sep < 0.09));
        }
        // Trigger B: parallel forearms fused, with at least one occlusion cue
        if (!hit && !frontal) {
            const bool z_split = std::fabs(out[5][2] - out[9][2]) >= 0.14 &&
                                 (std::max)(out[5][2], out[9][2]) > torso_z + 0.04;
            hit = wr_sep_xy < 0.15 && el_sep_xy < 0.25 && f_dot > 0.65 && (low_conf || stolen || z_split);
        }
        Side weak_side = hit ? pick_impostor(out, conf_l, conf_r) : Side::None;

        // Trigger C: a low-confidence wrist/elbow captured by the other arm (one-frame snap or slow drift)
        if (weak_side == Side::None && !frontal) {
            const bool not_clap = el_sep_xy < 0.28 || f_dot > 0.35;
            const bool close = wr_sep < 0.14 || el_sep < 0.14 || wr_sep_xy < 0.14 || el_sep_xy < 0.14;
            if (close && not_clap) {
                const double disp_l = d3(out[6], prev_[6]);
                const double disp_r = d3(out[10], prev_[10]);
                const bool left  = (conf_l < 0.58 && conf_r - conf_l >= 0.14) || (conf_l < 0.65 && disp_l > 0.20 && disp_r < 0.14);
                const bool right = (conf_r < 0.58 && conf_l - conf_r >= 0.14) || (conf_r < 0.65 && disp_r > 0.20 && disp_l < 0.14);
                if (left && !right) weak_side = Side::Left;
                else if (right && !left) weak_side = Side::Right;
            }
        }

        if (weak_side != Side::None && !let_go) {
            entangled_ = weak_side;
            anchor_ = make_anchor(weak_side);
            unlock_streak_ = 0;
            apply_anchor(out, weak_side, 1.0);
        }
    }

    static double forearm_dot(const Skeleton& o) {
        const double lx = o[6][0] - o[5][0], ly = o[6][1] - o[5][1];
        const double rx = o[10][0] - o[9][0], ry = o[10][1] - o[9][1];
        const double ll = std::hypot(lx, ly), rl = std::hypot(rx, ry);
        if (ll < 0.04 || rl < 0.04) return 0.0;
        return (lx * rx + ly * ry) / (ll * rl);
    }

    // ------------------------------------------------------------------------------------- crossing trajectory

    void guard_cross_trajectory(Skeleton& out, double dt) {
        if (entangled_ != Side::None) {
            cross_window_s_ = 0.0;
            return;
        }
        const double inv_dt = 1.0 / dt;
        const Vec2 pl{ prev_[6][0], prev_[6][1] }, pr{ prev_[10][0], prev_[10][1] };
        const Vec2 cl{ out[6][0], out[6][1] },     cr{ out[10][0], out[10][1] };
        const double wr_sep_xy = std::hypot(cl.x - cr.x, cl.y - cr.y);
        const double el_sep_xy = dxy(out[5], out[9]);

        // 1. Wrist velocities while the wrists are clearly apart
        if (cross_window_s_ <= 0.0 && wr_sep_xy >= 0.18) {
            const double a = cutoff_alpha(5.0, dt);
            cross_vel_l_.x += a * ((cl.x - pl.x) * inv_dt - cross_vel_l_.x);
            cross_vel_l_.y += a * ((cl.y - pl.y) * inv_dt - cross_vel_l_.y);
            cross_vel_r_.x += a * ((cr.x - pr.x) * inv_dt - cross_vel_r_.x);
            cross_vel_r_.y += a * ((cr.y - pr.y) * inv_dt - cross_vel_r_.y);
            return;
        }

        // 2. The crossing window opens when the wrists converge fast with the elbows still apart
        if (cross_window_s_ <= 0.0 && wr_sep_xy < 0.16 && el_sep_xy >= 0.20) {
            const double dvx = cross_vel_l_.x - cross_vel_r_.x;
            const double dvy = cross_vel_l_.y - cross_vel_r_.y;
            const bool converging = (dvx * (pr.x - pl.x) + dvy * (pr.y - pl.y)) > 0.01;
            if (std::hypot(dvx, dvy) >= 0.35 && converging) {
                cross_window_s_ = 0.22;
                cross_entry_l_ = cross_vel_l_;
                cross_entry_r_ = cross_vel_r_;
            }
        }
        if (cross_window_s_ <= 0.0) return;

        // 3. Ballistic pass-through against the observed wrists
        cross_window_s_ = (std::max)(0.0, cross_window_s_ - dt);
        const Vec2 el = cross_entry_l_, er = cross_entry_r_;
        const Vec2 ql{ pl.x + el.x * dt, pl.y + el.y * dt };
        const Vec2 qr{ pr.x + er.x * dt, pr.y + er.y * dt };
        const double err_straight = std::hypot(cl.x - ql.x, cl.y - ql.y) + std::hypot(cr.x - qr.x, cr.y - qr.y);
        const double err_swapped  = std::hypot(cl.x - qr.x, cl.y - qr.y) + std::hypot(cr.x - ql.x, cr.y - ql.y);
        const bool bounced = ((cl.x - pl.x) * el.x + (cl.y - pl.y) * el.y) < -0.004 &&
                             ((cr.x - pr.x) * er.x + (cr.y - pr.y) * er.y) < -0.004;

        if (err_swapped < err_straight * 0.68 && (err_straight - err_swapped) >= 0.035 &&
            (bounced || err_swapped < err_straight * 0.55)) {
            swap_joints(out, 6, 10);
            swap_joints(out, 7, 11);
            last_.wrists_swapped = true;
            const double el_straight = dxy(out[5], prev_[5]) + dxy(out[9], prev_[9]);
            const double el_swapped  = dxy(out[5], prev_[9]) + dxy(out[9], prev_[5]);
            if (el_swapped < el_straight * 0.75) {
                swap_joints(out, 5, 9);
                last_.elbows_swapped = true;
            }
        }
        if (wr_sep_xy >= 0.22) cross_window_s_ = 0.0;
    }

    // ---------------------------------------------------------------------------------------- crossover layers

    void guard_crossover_layers(Skeleton& out, double dt) {
        if (entangled_ != Side::None) {
            layer_back_ = Side::None;
            return;
        }
        const double torso_z = out[0][2];
        if (dxy(out[6], out[10]) >= 0.12) {
            layer_back_ = Side::None;
            layer_age_ = 0.0;
            return;
        }
        // Only with both wrists clearly in front of the torso
        if (out[6][2] >= torso_z - 0.04 || out[10][2] >= torso_z - 0.04) {
            layer_back_ = Side::None;
            return;
        }
        // The arms must have had distinct depths before the overlap, so claps stay untouched
        if (layer_back_ == Side::None) {
            const double prev_dz = prev_[6][2] - prev_[10][2];
            if (std::fabs(prev_dz) < 0.05) return;
            layer_back_ = prev_dz > 0.0 ? Side::Left : Side::Right;
            layer_age_ = 0.0;
        }
        layer_age_ += dt;
        if (layer_age_ > 0.25) {
            layer_back_ = Side::None;
            return;
        }

        const size_t b_wr = layer_back_ == Side::Left ? 6u : 10u;
        const size_t f_wr = layer_back_ == Side::Left ? 10u : 6u;
        const double min_back_z = (std::min)(torso_z + 0.02, out[f_wr][2] + 0.06);
        const double cur = out[b_wr][2];
        const double nudge = cur < min_back_z ? (std::min)(0.05, (min_back_z - cur) * 0.65) : 0.0;
        for (size_t k = b_wr; k <= b_wr + 1; ++k) {
            out[k][2] += nudge;
            out[k][3] = layer_conf(out[k][3]);   // stays Tracked for the game during a live cross
        }
        last_.layer_back = layer_back_;
        last_.layer_nudge_z = nudge;
    }

    bool     has_prev_ = false;
    Skeleton prev_{};

    Side     entangled_ = Side::None;
    Offsets  anchor_{};
    int      unlock_streak_ = 0;
    bool     hold_limit_on_ = false;
    bool     hold_spent_ = false;          // let go in this overlap: not held again before the arms come apart
    double   hold_s_ = 0.0;                // time held in this overlap
    std::array<bool, 2>    has_clean_{};   // left, right
    std::array<Offsets, 2> clean_{};

    bool     has_yaw_ = false;
    double   prev_yaw_ = 0.0;
    double   yaw_vel_ = 0.0;
    double   spin_hold_s_ = 0.0;
    int      flip_streak_ = 0;

    bool     torso_ready_ = false;
    Vec3     u_right_{ 1.0, 0.0, 0.0 };
    Vec3     u_up_{ 0.0, 1.0, 0.0 };
    Vec3     u_back_{ 0.0, 0.0, 1.0 };

    Side     layer_back_ = Side::None;
    double   layer_age_ = 0.0;

    Vec2     cross_vel_l_{}, cross_vel_r_{};
    Vec2     cross_entry_l_{}, cross_entry_r_{};
    double   cross_window_s_ = 0.0;
    bool     cross_trajectory_on_ = true;

    Result   last_{};
};

} // namespace skalitz
