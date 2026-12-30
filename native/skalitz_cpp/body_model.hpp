/*
 * Skalitz C++20 Engine — Learned body model: bone lengths, bone-length fit, frontal punch depth, leg completion
 *
 * Port of what the Python engine runs on every frame of one player slot:
 *   observe()        SessionBodyCache.observe + observe_a_pose (player_slot.py _observe_body_cache): learns ten bone
 *                    lengths from clean frames, locks them after a 0.85 s A-pose, resets them on a dancer switch.
 *   fit()            The body-cache half of UnifiedSkeletonEstimator._fit_body: _reconstruct_z_thrust, then _fit_bone
 *                    over _BONES. Runs between the arm limits and the knee limits.
 *   make_spread()    The per-axis position variance _fit_bone weighs its correction with.
 *   complete_legs()  Hip synthesis and leg completion of _build_raw_skeleton (_synthesize_hips, _resolve_leg).
 *   hand_length()    Learned wrist -> hand length for the hand anchor.
 *
 * Every joint array is the 25-joint Kinect v2 skeleton in the PYTHON frame: metres, X mirrored against the C++ world
 * landmarks (x = -x_cpp), +Y up, +Z away from the camera, {x, y, z, conf}. Only differences between joints are used,
 * except the SpineBase Z of room_baseline_z().
 *
 * In memory only (no session snapshot on disk). The shirt / hand colour signature that Python also keeps in
 * SessionBodyCache does not influence any length and is not here; arms_open() tells its owner when to sample.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace skalitz {

class BodyModelCpp {
public:
    static constexpr int kJointCount = 25;
    using JointK   = std::array<double, 4>;                     // x, y, z, conf
    using Skeleton = std::array<JointK, kJointCount>;
    using Points   = std::array<std::array<double, 3>, kJointCount>;
    using Scalars  = std::array<double, kJointCount>;
    using Norm33   = std::array<std::array<double, 2>, 33>;     // BlazePose image landmarks, x and y in [0, 1]

    enum Bone : int {
        UPPER_ARM = 0, FOREARM, HAND, THIGH, CALF, FOOT, TORSO, SHOULDER_WIDTH, HIP_WIDTH, HEAD_NECK, BONE_COUNT
    };
    enum Side : int { LEFT = 0, RIGHT = 1 };

    // SessionBodyCache
    static constexpr double kMinConfObserve       = 0.72;
    static constexpr double kFrameMargin          = 0.04;
    static constexpr int    kMinSamplesActive     = 8;
    static constexpr double kForeshortenMaxZRatio = 0.55;
    static constexpr double kSwitchDivergence     = 0.22;
    static constexpr int    kSwitchConfirmFrames  = 30;
    static constexpr double kSwitchMaxOversize    = 1.45;
    static constexpr double kStandingSpineCos     = 0.94;
    static constexpr double kStandingKneeDropM    = 0.25;
    static constexpr double kAPoseHoldS           = 0.85;
    // UnifiedSkeletonEstimator
    static constexpr double kBiasXY    = 0.004;
    static constexpr double kBiasZ     = 0.040;
    static constexpr double kBoneSigma = 0.008;
    // PlayerSlotState
    static constexpr double kSynLegConf = 0.35;

    /// Stereo wrist depth relative to the torso (m, negative = towards the camera) for confident wrists only.
    struct StereoArmSign {
        std::array<bool, 2>   has{ { false, false } };          // [LEFT, RIGHT]
        std::array<double, 2> rel_z{ { 0.0, 0.0 } };
    };
    struct StereoWrist {
        bool   valid = false;
        double z_m = 0.0;                                       // absolute stereo depth
        double conf = 0.0;
    };

    struct LegContext {
        bool   calibrated = false;                              // calibrator.is_calibrated
        bool   full_body_tier = false;                          // calibrator.calibration_tier == "full_body"
        double scale = 1.0;                                     // calibrator.scale (raw world m -> calibrated m)
        double dt = 1.0 / 30.0;                                 // time since this slot's last detection
    };
    struct LegResult {
        bool hips_visible = false;
        bool left_visible = false;
        bool right_visible = false;
        bool legs_visible() const { return left_visible && right_visible; }
    };

    BodyModelCpp() { reset(); }

    /// New session, recalibration or slot release: forgets the dancer (Python PlayerSlotState.reset).
    void reset() {
        reset_body();
        legs_.fill(LegOffsets{});
    }

    /// Dropout expired: only the leg offsets go, the learned body stays (Python reset_transient).
    void reset_transient() {
        legs_.fill(LegOffsets{});
        note_absence();
    }

    /// The dancer was lost, or the identity lock gave up on them: the next one may be somebody else.
    void note_absence() {
        if (bones_[TORSO].count == 0) return;    // nobody was learned yet (empty room)
        maybe_new_dancer_ = true;
        switch_streak_ = same_streak_ = 0;
    }

    /// The height scale changed: the bones were measured on a skeleton of the old size, so they follow it.
    void rescale_bones(double ratio) {
        for (Estimator& e : bones_) {
            for (int i = 0; i < e.n; ++i) e.buf[static_cast<size_t>(i)] *= ratio;
            if (e.has_value) e.value *= ratio;
        }
    }

    // ------------------------------------------------------------------------------------------------ learning

    /*
     * Learns from one calibrated frame (the same joints that then enter the estimator, before it). `norm` may be null
     * (no image-border check, no floor learning). A `dt` that is not finite counts as 1/30 s.
     */
    void observe(const Skeleton& joints_in, const Norm33* norm, double dt) {
        const Skeleton j = sanitized(joints_in);
        observe_lengths(j, norm);
        observe_a_pose(j, dt);
    }

    /// Learned length (calibrated m), or -1 until the bone has 8 clean samples.
    double bone_length(Bone b) const {
        const Estimator& e = bones_[static_cast<size_t>(b)];
        return (e.has_value && e.count >= kMinSamplesActive) ? e.value : -1.0;
    }
    int bone_samples(Bone b) const { return bones_[static_cast<size_t>(b)].count; }

    /*
     * Learned wrist -> hand length in raw world metres (calibrated length / scale), or -1. Both hands share one
     * estimate, as in Python; `side` is there so callers read per arm. Pass scale = 1 when not calibrated.
     */
    double hand_length(Side side, double scale = 1.0) const {
        (void)side;
        const double hl = bone_length(HAND);
        return hl > 0.0 ? hl / safe_scale(scale) : -1.0;
    }

    /// Thigh and calf in raw world metres, from the learned body or from the torso length.
    void leg_lengths(double fallback_torso, double scale, double& thigh, double& calf) const {
        const double s = safe_scale(scale);
        const double th = bone_length(THIGH);
        const double cf = bone_length(CALF);
        thigh = th > 0.0 ? th / s : fallback_torso * 1.05;
        calf  = cf > 0.0 ? cf / s : fallback_torso * 1.00;
    }

    /// Posture-independent standing height (m) from the learned bones, or -1.
    double composite_height_m() const {
        const double torso = bone_length(TORSO);
        const double thigh = bone_length(THIGH);
        const double calf = bone_length(CALF);
        if (torso < 0.0 || thigh < 0.0 || calf < 0.0) return -1.0;
        const double hn = bone_length(HEAD_NECK);
        return (hn > 0.0 ? hn : 0.24) + torso + thigh + calf + 0.17;
    }

    /// Floor line in the image (normalized y) kept from the room calibration; false when out of range.
    bool seed_floor_y(double y) {
        if (!std::isfinite(y) || !(y >= 0.55 && y <= 0.99)) return false;
        floor_y_ = y;
        has_floor_ = true;
        floor_seeded_ = true;
        floor_drift_streak_ = 0;
        return true;
    }

    bool   has_floor_y() const { return has_floor_; }
    double floor_y_norm() const { return floor_y_; }
    bool   has_room_baseline_z() const { return has_room_; }
    double room_baseline_z() const { return room_z_; }
    bool   a_pose_locked() const { return a_pose_locked_; }
    bool   just_locked_a_pose() const { return just_locked_; }
    bool   dancer_switched() const { return switch_detected_; }     // set for the frame that reset the body
    bool   arms_open() const { return arms_open_; }                 // frontal, arms away from the torso
    double arms_min_conf() const { return arms_min_conf_; }         // lowest shoulder/elbow/wrist/hip confidence

    // ------------------------------------------------------------------------------------------------ body fit

    /// player_slot._stereo_arm_z_sign: `ref_torso_z` is the last stereo torso depth (kept across frames).
    static StereoArmSign stereo_arm_z_sign(const StereoWrist& left, const StereoWrist& right,
                                           bool has_ref, double ref_torso_z) {
        StereoArmSign s;
        if (!has_ref || !std::isfinite(ref_torso_z)) return s;
        const StereoWrist* w[2] = { &left, &right };
        for (size_t i = 0; i < 2; ++i) {
            if (w[i]->valid && std::isfinite(w[i]->z_m) && w[i]->conf >= 0.55) {
                s.has[i] = true;
                s.rel_z[i] = w[i]->z_m - ref_torso_z;
            }
        }
        return s;
    }

    /*
     * Per-axis variance (m^2) for fit(): the filter's mixed position variance plus the systematic image and depth
     * error. A joint with a stereo depth deviation (`depth_sigma` > 0) uses that instead of the depth bias.
     */
    static Points make_spread(const Points& pp, const Scalars* depth_sigma) {
        Points v = pp;
        for (size_t j = 0; j < v.size(); ++j) {
            v[j][0] += kBiasXY * kBiasXY;
            v[j][1] += kBiasXY * kBiasXY;
            const double s = depth_sigma ? (*depth_sigma)[j] : 0.0;
            v[j][2] = pp[j][2] + ((std::isfinite(s) && s > 0.0) ? s * s : kBiasZ * kBiasZ);
        }
        return v;
    }

    /*
     * Applies the learned lengths to `p` in place (joints 5-7, 9-11, 13-15, 17-19 move). `hidden` is the estimator's
     * 0..1 hidden weight per joint; `stereo` may be null.
     */
    void fit(Points& p, const Points& spread, const Scalars& hidden, const StereoArmSign* stereo) const {
        reconstruct_z_thrust(p, hidden, stereo);
        for (const Link& l : kLinks) {
            const double length = bone_length(l.bone);
            if (length > 0.0) fit_bone(p, spread[static_cast<size_t>(l.child)], l, length);
        }
    }

    // ------------------------------------------------------------------------------------------------ legs

    /*
     * Completes hips and legs of a RAW (uncalibrated scale, before hand anchor and calibration) skeleton in place:
     * joints 0, 1 and 20 are rebuilt from hips and shoulders, 12 / 16 when the hips are not seen, 13-15 and 17-19
     * when the ankle is not seen. A hidden leg keeps its last offsets and eases to a straight standing leg.
     */
    LegResult complete_legs(Skeleton& j, const LegContext& ctx) {
        j = sanitized(j);
        LegResult r;
        const JointK sh_l = j[4];
        const JointK sh_r = j[8];
        const JointK sh_c = avg(sh_l, sh_r);
        const double sh_w = std::clamp(dist(sh_l, sh_r), 0.28, 0.65);
        const double torso_len = (std::max)(0.38, sh_w * 1.35);

        r.hips_visible = j[12][3] >= 0.25 && j[16][3] >= 0.25;
        if (r.hips_visible) {
            j[0] = avg(j[12], j[16]);
        } else {
            synthesize_hips(j, sh_c, sh_w, torso_len, ctx);
        }
        for (size_t k = 0; k < 4; ++k) j[1][k] = j[0][k] + (sh_c[k] - j[0][k]) * 0.52;
        j[20] = sh_c;

        // A calibrated full body accepts fast kicking ankles down to 0.16 before falling back to coasting
        const double ank_thresh = (ctx.calibrated && ctx.full_body_tier) ? 0.16 : 0.25;
        r.left_visible = j[14][3] >= ank_thresh;
        r.right_visible = j[18][3] >= ank_thresh;

        double thigh = 0.0, calf = 0.0;
        leg_lengths(torso_len, ctx.calibrated ? ctx.scale : 1.0, thigh, calf);
        const double dt = (std::isfinite(ctx.dt) && ctx.dt > 0.0) ? ctx.dt : 1.0 / 30.0;
        const double alpha = 1.0 - std::exp(-std::clamp(dt, 0.004, 0.15) / 0.25);
        resolve_leg(j, 12, legs_[LEFT], r.left_visible, thigh, calf, alpha);
        resolve_leg(j, 16, legs_[RIGHT], r.right_visible, thigh, calf, alpha);
        return r;
    }

private:
    using V3 = std::array<double, 3>;

    struct Bounds { double lo; double hi; };
    static constexpr std::array<Bounds, BONE_COUNT> kBounds{ {
        { 0.20, 0.42 }, { 0.18, 0.38 }, { 0.055, 0.145 }, { 0.30, 0.56 }, { 0.28, 0.54 },
        { 0.07, 0.24 }, { 0.36, 0.65 }, { 0.26, 0.56 }, { 0.14, 0.38 }, { 0.16, 0.36 }
    } };

    struct Segment { Bone bone; int parent; int child; };
    static constexpr std::array<Segment, 16> kSegments{ {
        { UPPER_ARM, 4, 5 },  { UPPER_ARM, 8, 9 },   { FOREARM, 5, 6 }, { FOREARM, 9, 10 },
        { HAND, 6, 7 },       { HAND, 10, 11 },      { THIGH, 12, 13 }, { THIGH, 16, 17 },
        { CALF, 13, 14 },     { CALF, 17, 18 },      { FOOT, 14, 15 },  { FOOT, 18, 19 },
        { TORSO, 0, 20 },     { SHOULDER_WIDTH, 4, 8 }, { HIP_WIDTH, 12, 16 }, { HEAD_NECK, 20, 3 }
    } };
    static constexpr bool is_limb(Bone b) { return b <= FOOT; }

    // Bones of the fit: `rest` joints (-1: none) hang from the child and move with it
    struct Link { Bone bone; int parent; int child; int rest0; int rest1; };
    static constexpr std::array<Link, 12> kLinks{ {
        { UPPER_ARM, 4, 5, 6, 7 },    { FOREARM, 5, 6, 7, -1 },   { HAND, 6, 7, -1, -1 },
        { UPPER_ARM, 8, 9, 10, 11 },  { FOREARM, 9, 10, 11, -1 }, { HAND, 10, 11, -1, -1 },
        { THIGH, 12, 13, 14, 15 },    { CALF, 13, 14, 15, -1 },   { FOOT, 14, 15, -1, -1 },
        { THIGH, 16, 17, 18, 19 },    { CALF, 17, 18, 19, -1 },   { FOOT, 18, 19, -1, -1 }
    } };

    /* _RunningBoneEstimator: median of the first 24 samples, then a trimmed EMA that gets calmer after 200. */
    struct Estimator {
        static constexpr int kMedianWindow = 24;
        static constexpr int kMaxSamples = 200;
        std::array<double, kMedianWindow> buf{};
        int    n = 0;                                           // samples in buf
        double value = 0.0;
        bool   has_value = false;
        int    count = 0;

        double median() const {
            std::array<double, kMedianWindow> v = buf;
            const auto mid = v.begin() + n / 2;                 // Python takes ordered[len // 2]
            std::nth_element(v.begin(), mid, v.begin() + n);
            return *mid;
        }

        bool lock_median() {
            if (count < 4 || !has_value) return false;
            if (n > 0) {
                value = median();
                n = 0;
            }
            count = (std::max)(count, kMedianWindow);
            return true;
        }

        void observe(double length, const Bounds& b) {
            if (!std::isfinite(length) || length < b.lo || length > b.hi) return;
            if (count < kMedianWindow) {
                buf[static_cast<size_t>(n++)] = length;
                ++count;
                if (count >= 4) {
                    value = median();
                } else {
                    double s = 0.0;
                    for (int i = 0; i < n; ++i) s += buf[static_cast<size_t>(i)];
                    value = s / n;
                }
                has_value = true;
                if (count >= kMedianWindow) n = 0;
                return;
            }
            const bool learning = count < kMaxSamples;
            if (std::fabs(length - value) > value * (learning ? 0.22 : 0.16)) return;
            value = learning ? 0.98 * value + 0.02 * length : 0.996 * value + 0.004 * length;
            if (count < 1000000000) ++count;
        }
    };

    struct LegOffsets { bool has = false; V3 knee{}; V3 ankle{}; V3 foot{}; };

    // ---- helpers

    /* A joint with a non-finite component counts as not seen (Python _LandmarkReader.joint). */
    static Skeleton sanitized(const Skeleton& in) {
        Skeleton out = in;
        for (JointK& q : out) {
            if (!(std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && std::isfinite(q[3]))) q.fill(0.0);
        }
        return out;
    }

    static double safe_scale(double s) { return std::isfinite(s) ? std::clamp(s, 0.75, 1.50) : 1.0; }

    static double dist(const JointK& a, const JointK& b) {
        const double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    static JointK avg(const JointK& a, const JointK& b) {
        JointK o{};
        for (size_t k = 0; k < 4; ++k) o[k] = (a[k] + b[k]) * 0.5;
        return o;
    }

    static V3 ease(const V3& cur, const V3& target, double alpha) {
        V3 o{};
        for (size_t k = 0; k < 3; ++k) o[k] = cur[k] + alpha * (target[k] - cur[k]);
        return o;
    }
    static V3 offset(const JointK& a, const JointK& from) { return { a[0] - from[0], a[1] - from[1], a[2] - from[2] }; }
    static JointK placed(const JointK& from, const V3& off) {
        return { from[0] + off[0], from[1] + off[1], from[2] + off[2], kSynLegConf };
    }
    static double norm3(const V3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

    // ---- learning

    void reset_body() {
        bones_.fill(Estimator{});
        has_room_ = false;
        room_z_ = 0.0;
        room_samples_ = 0;
        has_floor_ = false;
        floor_y_ = 0.0;
        floor_samples_ = 0;
        floor_seeded_ = false;
        floor_drift_streak_ = 0;
        switch_streak_ = same_streak_ = 0;
        maybe_new_dancer_ = false;
        switch_detected_ = false;
        a_pose_locked_ = false;
        just_locked_ = false;
        a_pose_streak_s_ = 0.0;
        has_prev_wrists_ = false;
        arms_open_ = false;
        arms_min_conf_ = 0.0;
    }

    /* Image position of a Kinect joint inside the frame margin; joints without a landmark always pass. */
    static bool in_frame(const Norm33& n, int k) {
        static constexpr std::array<int, kJointCount> kLm{ {
            -1, -1, -1, 0, 11, 13, 15, 19, 12, 14, 16, 20, 23, 25, 27, 31, 24, 26, 28, 32, -1, -1, -1, -1, -1
        } };
        const int i = kLm[static_cast<size_t>(k)];
        if (i < 0) return true;
        const double x = n[static_cast<size_t>(i)][0];
        const double y = n[static_cast<size_t>(i)][1];
        return x >= kFrameMargin && x <= 1.0 - kFrameMargin && y >= kFrameMargin && y <= 1.0 - kFrameMargin;
    }

    /* Near-vertical spine and every visible knee well below the hips. */
    static bool is_standing(const Skeleton& j, double torso_len) {
        if (torso_len <= 1e-4 || (j[20][1] - j[0][1]) / torso_len < kStandingSpineCos) return false;
        bool any = false;
        for (size_t k : { size_t{ 13 }, size_t{ 17 } }) {
            if (j[k][3] < 0.5) continue;
            any = true;
            if (!(j[0][1] - j[k][1] >= kStandingKneeDropM)) return false;
        }
        return any;
    }

    /*
     * A different dancer (torso or shoulders > 22% off for 30 frontal standing frames) starts a new body. Only after
     * the body was lost: one that never left the picture is the same person; 30 matching frames settle it.
     */
    void check_dancer_switch(const Skeleton& j, bool frontal) {
        switch_detected_ = false;
        if (!maybe_new_dancer_) return;
        const auto cool = [this] { switch_streak_ = (std::max)(0, switch_streak_ - 1); };
        if (!frontal) return cool();
        const Estimator& et = bones_[TORSO];
        const Estimator& es = bones_[SHOULDER_WIDTH];
        if (!et.has_value || et.count < 24 || !es.has_value || es.count < 24) {
            switch_streak_ = 0;
            return;
        }
        if ((std::min)({ j[0][3], j[20][3], j[4][3], j[8][3] }) < 0.78) return cool();

        const double torso = dist(j[0], j[20]);
        const double sh = dist(j[4], j[8]);
        // An adult after a child reads too large at the child's scale, hence the wider upper limit
        if (!(torso >= kBounds[TORSO].lo && torso <= kBounds[TORSO].hi * kSwitchMaxOversize &&
              sh >= kBounds[SHOULDER_WIDTH].lo && sh <= kBounds[SHOULDER_WIDTH].hi * kSwitchMaxOversize)) {
            switch_streak_ = 0;
            return;
        }
        if (!is_standing(j, torso)) return cool();   // crouched: same dancer, shorter picture

        const double torso_div = std::fabs(torso - et.value) / (std::max)(1e-4, et.value);
        const double sh_div = std::fabs(sh - es.value) / (std::max)(1e-4, es.value);
        if (torso_div > kSwitchDivergence || sh_div > kSwitchDivergence) {
            same_streak_ = 0;
            if (++switch_streak_ >= kSwitchConfirmFrames) {
                reset_body();
                switch_detected_ = true;
            }
        } else {
            switch_streak_ = 0;
            if (++same_streak_ >= kSwitchConfirmFrames) maybe_new_dancer_ = false;
        }
    }

    void observe_lengths(const Skeleton& j, const Norm33* norm) {
        const double sh_dx = std::fabs(j[8][0] - j[4][0]);
        const double sh_dz = std::fabs(j[8][2] - j[4][2]);
        const bool frontal = j[4][3] >= 0.55 && j[8][3] >= 0.55 && sh_dx >= 0.20 && sh_dz <= 0.14;
        check_dancer_switch(j, frontal);

        for (const Segment& s : kSegments) {
            const JointK& a = j[static_cast<size_t>(s.parent)];
            const JointK& b = j[static_cast<size_t>(s.child)];
            if (a[3] < kMinConfObserve || b[3] < kMinConfObserve) continue;
            if (!is_limb(s.bone) && !frontal) continue;
            if (norm && (!in_frame(*norm, s.parent) || !in_frame(*norm, s.child))) continue;
            const double len = dist(a, b);
            if (len < 1e-4) continue;
            // Limbs pointing at or away from the camera are foreshortened: not a length measurement
            if (is_limb(s.bone) && std::fabs(b[2] - a[2]) > kForeshortenMaxZRatio * len) continue;
            bones_[s.bone].observe(len, kBounds[s.bone]);
        }

        const JointK& hip = j[0];
        if (hip[3] >= kMinConfObserve && hip[2] >= 1.20 && hip[2] <= 4.20) {
            if (!has_room_) {
                room_z_ = hip[2];
                has_room_ = true;
            } else {
                const double a = room_samples_ < 200 ? 0.04 : 0.005;
                room_z_ = (1.0 - a) * room_z_ + a * hip[2];
            }
            if (room_samples_ < 200) ++room_samples_;
        }
        if (norm && j[14][3] >= kMinConfObserve && j[18][3] >= kMinConfObserve) {
            observe_floor((*norm)[27][1], (*norm)[28][1]);
        }
    }

    void observe_floor(double yl, double yr) {
        if (!(yl >= 0.55 && yl <= 0.98 && yr >= 0.55 && yr <= 0.98 && std::fabs(yl - yr) <= 0.06)) return;
        const double mid = 0.5 * (yl + yr);
        if (!has_floor_) {
            floor_y_ = mid;
            has_floor_ = true;
        } else if (floor_seeded_ && std::fabs(mid - floor_y_) > 0.08) {
            if (++floor_drift_streak_ >= 10) {   // the camera moved: drop the stored floor
                floor_seeded_ = false;
                floor_drift_streak_ = 0;
                floor_samples_ = 0;
                floor_y_ = mid;
            }
        } else {
            if (floor_seeded_) floor_drift_streak_ = 0;
            const double a = floor_samples_ < 150 ? 0.04 : 0.005;
            floor_y_ = (1.0 - a) * floor_y_ + a * mid;
        }
        if (floor_samples_ < 150) ++floor_samples_;
    }

    void observe_a_pose(const Skeleton& j, double dt) {
        just_locked_ = false;
        const double dt_s = std::isfinite(dt) ? std::clamp(dt, 0.004, 0.10) : 1.0 / 30.0;
        const JointK &sh_l = j[4], &sh_r = j[8], &wr_l = j[6], &wr_r = j[10], &hip_l = j[12], &hip_r = j[16];
        arms_min_conf_ = (std::min)({ sh_l[3], sh_r[3], j[5][3], j[9][3], wr_l[3], wr_r[3], hip_l[3], hip_r[3] });
        arms_open_ = arms_min_conf_ >= 0.65 && std::fabs(sh_r[0] - sh_l[0]) >= 0.22 &&
                     std::fabs(sh_r[2] - sh_l[2]) <= 0.12 &&
                     wr_l[0] < sh_l[0] - 0.08 && wr_r[0] > sh_r[0] + 0.08 &&
                     wr_l[1] < sh_l[1] + 0.05 && wr_r[1] < sh_r[1] + 0.05 &&
                     wr_l[1] > hip_l[1] - 0.35 && wr_r[1] > hip_r[1] - 0.35;
        if (a_pose_locked_) return;
        if (!arms_open_) {
            a_pose_streak_s_ = (std::max)(0.0, a_pose_streak_s_ - dt_s * 1.5);
            has_prev_wrists_ = false;
            return;
        }
        const bool still = !has_prev_wrists_ ||
                           (std::max)(dist(wr_l, prev_wrists_[0]), dist(wr_r, prev_wrists_[1])) <= 0.032;
        prev_wrists_ = { wr_l, wr_r };
        has_prev_wrists_ = true;
        a_pose_streak_s_ = still ? a_pose_streak_s_ + dt_s : (std::max)(0.0, a_pose_streak_s_ - dt_s * 2.0);
        if (a_pose_streak_s_ < kAPoseHoldS) return;

        int core = 0;
        for (int b = 0; b < BONE_COUNT; ++b) {
            const bool locked = bones_[static_cast<size_t>(b)].lock_median();
            if (locked && (b == UPPER_ARM || b == FOREARM || b == TORSO || b == SHOULDER_WIDTH)) ++core;
        }
        if (core >= 4) {
            a_pose_locked_ = true;
            just_locked_ = true;
        }
    }

    // ---- body fit

    /*
     * Frontal punch: a visible forearm that looks much shorter than it is points at the camera. Restores its forward
     * depth, mostly when stereo confirms the wrist is in front of the torso, half when only the network says so.
     */
    void reconstruct_z_thrust(Points& p, const Scalars& hidden, const StereoArmSign* stereo) const {
        const double len = bone_length(FOREARM);
        if (!(len >= 0.16 && len <= 0.42)) return;
        for (size_t side = 0; side < 2; ++side) {
            const size_t el = side == 0 ? 5 : 9, wr = el + 1, hd = el + 2;
            if (!(hidden[wr] < 0.50)) continue;
            const double dz = p[wr][2] - p[el][2];
            const double flat = std::hypot(p[wr][0] - p[el][0], p[wr][1] - p[el][1]);
            if (!(flat < 0.78 * len)) continue;
            double weight = 0.0;
            if (stereo && stereo->has[side] && stereo->rel_z[side] <= -0.05) {
                weight = 0.85;
            } else if (dz <= -0.025) {
                weight = 0.55;
            } else {
                continue;
            }
            const double want = -std::sqrt((std::max)(0.0, len * len - flat * flat));
            if (want < dz) {
                const double boost = (std::max)(-0.18, (want - dz) * weight);
                p[wr][2] += boost;
                p[hd][2] += boost;
            }
        }
    }

    /* Moves the child, and what hangs from it, to the learned length along its least certain directions. */
    static void fit_bone(Points& p, const V3& vb, const Link& l, double length) {
        const V3& pa = p[static_cast<size_t>(l.parent)];
        const V3& pb = p[static_cast<size_t>(l.child)];
        V3 d{ pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2] };
        double cur = norm3(d);
        if (!(cur >= 1e-4)) return;
        V3 move{};
        if (cur < length) {
            // Foreshortened: the missing length is in depth, on the side the depth already points to
            const double flat2 = d[0] * d[0] + d[1] * d[1];
            const double want = std::sqrt((std::max)(0.0, length * length - flat2));
            if (want > std::fabs(d[2])) {
                const double sign_sure = d[2] * d[2] / (d[2] * d[2] + 0.15 * vb[2] + 1e-9);
                const double bone_err = length * kBoneSigma;
                const double want_var = (flat2 * (vb[0] + vb[1]) * 0.5 + bone_err * bone_err) /
                                        (std::max)(want * want, 1e-4);
                const double gain = sign_sure * vb[2] / (vb[2] + want_var);
                move[2] = (std::copysign(want, d[2]) - d[2]) * gain;
                d[2] += move[2];
                cur = std::sqrt(flat2 + d[2] * d[2]);
            }
        }
        if (std::fabs(cur - length) > 1e-4) {
            // One-dimensional Kalman update with the length as the measurement
            double denom = 0.0;
            for (size_t k = 0; k < 3; ++k) denom += (d[k] / cur) * (d[k] / cur) * vb[k];
            double err = length - cur;
            if (err > 0.0) err *= 0.5;   // still short: likely unseen depth, do not stretch the image position
            const double gain = err / (denom + kBoneSigma * kBoneSigma);
            for (size_t k = 0; k < 3; ++k) move[k] += vb[k] * (d[k] / cur) * gain;
        }
        if (!(std::isfinite(move[0]) && std::isfinite(move[1]) && std::isfinite(move[2]))) return;
        for (int j : { l.child, l.rest0, l.rest1 }) {
            if (j < 0) continue;
            for (size_t k = 0; k < 3; ++k) p[static_cast<size_t>(j)][k] += move[k];
        }
    }

    // ---- legs

    /* Hips under the shoulders when the image does not show them. */
    void synthesize_hips(Skeleton& j, const JointK& sh_c, double sh_w, double torso_len, const LegContext& ctx) const {
        const double conf = (std::max)(0.48, (std::min)(j[4][3], j[8][3]) * 0.85);
        const double y = sh_c[1] - torso_len;
        const double learned = bone_length(HIP_WIDTH);
        const double half = (learned > 0.0 && ctx.calibrated) ? (learned / safe_scale(ctx.scale)) * 0.5 : sh_w * 0.38;
        const double lat = (j[4][0] - j[8][0]) <= 0.0 ? -1.0 : 1.0;   // the left hip goes to the left shoulder's side
        j[0]  = { sh_c[0], y, sh_c[2], conf };
        j[12] = { sh_c[0] + lat * half, y, sh_c[2], conf };
        j[16] = { sh_c[0] - lat * half, y, sh_c[2], conf };
    }

    static void resolve_leg(Skeleton& j, size_t hip, LegOffsets& c, bool visible, double thigh, double calf, double alpha) {
        const JointK& hp = j[hip];
        JointK& kn = j[hip + 1];
        JointK& ak = j[hip + 2];
        JointK& ft = j[hip + 3];
        if (visible) {
            const V3 k_off = offset(kn, hp);
            const V3 a_off = offset(ak, kn);
            if (norm3(k_off) <= 0.75 && norm3(a_off) <= 0.70) c = { true, k_off, a_off, offset(ft, ak) };
            return;
        }
        const V3 neutral_k{ 0.0, -thigh, 0.0 };
        const V3 neutral_a{ 0.0, -calf, 0.0 };
        const V3 neutral_f{ 0.0, -0.05, -0.12 };
        const V3 na = c.has ? ease(c.ankle, neutral_a, alpha) : neutral_a;
        const V3 nf = c.has ? ease(c.foot, neutral_f, alpha) : neutral_f;
        if (kn[3] >= 0.20) {
            c = { true, offset(kn, hp), na, nf };
        } else {
            const V3 nk = c.has ? ease(c.knee, neutral_k, alpha) : neutral_k;
            if (c.has) c = { true, nk, na, nf };   // Python does not start a cache from a leg it never saw
            kn = placed(hp, nk);
        }
        ak = placed(kn, na);
        ft = placed(ak, nf);
    }

    std::array<Estimator, BONE_COUNT> bones_{};
    std::array<LegOffsets, 2>         legs_{};

    bool   has_room_ = false;
    double room_z_ = 0.0;
    int    room_samples_ = 0;
    bool   has_floor_ = false;
    double floor_y_ = 0.0;
    int    floor_samples_ = 0;
    bool   floor_seeded_ = false;
    int    floor_drift_streak_ = 0;

    int    switch_streak_ = 0;
    int    same_streak_ = 0;
    bool   maybe_new_dancer_ = false;
    bool   switch_detected_ = false;

    bool   a_pose_locked_ = false;
    bool   just_locked_ = false;
    double a_pose_streak_s_ = 0.0;
    bool   has_prev_wrists_ = false;
    std::array<JointK, 2> prev_wrists_{};
    bool   arms_open_ = false;
    double arms_min_conf_ = 0.0;
};

} // namespace skalitz
