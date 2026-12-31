/*
 * Skalitz C++20 Engine — Skeleton Calibration (height scale, depth gains, torso lean, head depth, camera pitch)
 *
 * Port of `skalitz.kinematics.calibration.SkeletonCalibrator` as PlayerSlot runs it (`_anchor_and_calibrate` then
 * `transform`), without the disk room profile. The stereo limb fusion that Python runs inside `transform` stays in
 * limb_depth_fusion.hpp and the room distance tracker is not here: everything, head depth included, is relative to the hips.
 *
 * Frame: metres, hip-relative, +Y up, +Z away from the camera. The sign of X does not matter (every use of X is a
 * distance or an absolute difference, and X is only scaled), so both the Kinect-25 Python frame (X mirrored) and
 * the BlazePose-33 frame (X image-right) work. Python's constants hip_height_m / baseline_z_m are offsets it adds
 * to every joint; the output here is relative to them (= hip-centred).
 *
 * Per-frame order (one detection = one call of each, in this order):
 *   1. calibrate_frame()        learns the height scale on the raw network skeleton
 *   2. begin_transform()        freezes this frame's scale / origin / gains, updates torso lean and camera pitch
 *   3. scale_and_gain()         raw network metres -> output metres
 *   (stereo limb fusion here, gain 1.0, on the output-metre skeleton: its bias is in real stereo metres and must
 *    not be multiplied by the height scale or the depth gain)
 *   4. level_and_damp_head()    gravity levelling, then the damped head depth
 *
 * Three independent switches: height scale, depth (gains + lean + head), pitch levelling. A disabled group does not
 * touch the skeleton. Learning while off: the height scale and the lean go on, the head restarts, the pitch
 * is frozen (as in Python with camera_pitch_compensation off).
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

class SkeletonCalibrationCpp {
public:
    static constexpr int kJoints = 25;
    static constexpr int kPitchSamples = 40;
    static constexpr double kTorsoPitchStep = 1.0e-4;   // rad per frame while only the torso is seen (about 10 deg/min)
    static constexpr int kPartialScaleFrames = 60;
    static constexpr int kPitchWrongFrames = 90;

    // Exact constants from skalitz/kinematics/calibration.py (SkeletonCalibrator) and config_manager.py defaults
    static constexpr double kTargetHeightM      = 1.75;
    static constexpr double kDefaultScale       = 1.15;
    static constexpr double kScaleMin           = 0.82;
    static constexpr double kScaleMax           = 1.42;
    static constexpr double kPartialScaleMin    = 0.85;
    static constexpr double kPartialScaleMax    = 1.30;
    static constexpr double kUncalibratedRefM   = 1.55;
    static constexpr double kDepthGain          = 0.78;
    static constexpr double kTorsoDepthFactor   = 0.72;
    // Not in Python. kDepthGain flattens the legs: in a squat the thigh came out with 17 cm of depth where its own
    // length asks for 26, the shin with 14 for 23: x 1.5 too little. The filters after this take part of it back, so 2.0 here
    // is about x 1.2-1.5 at the output. Arms stay as they are: more depth there helped one dancer and hurt the other.
    static constexpr double kLegDepthFactor     = 2.0;
    static constexpr double kHeadDepthFactor    = 0.15;
    static constexpr double kLeanMix            = 0.30;
    static constexpr double kMaxPitchRad        = 0.384;   // applied tilt limit (~22 deg)
    static constexpr double kRejectPitchRad     = 0.454;   // a larger reading is a bend, not a tilt (~26 deg)
    static constexpr double kPitchDeadbandRad   = 0.0436;  // ~2.5 deg reads as level

    // Kinect v2 JointType ids used here
    enum K25 : int {
        kSpineBase = 0, kSpineMid = 1, kHead = 3, kShoulderLeft = 4, kElbowLeft = 5, kWristLeft = 6, kHandLeft = 7,
        kShoulderRight = 8, kElbowRight = 9, kWristRight = 10, kHandRight = 11, kHipLeft = 12, kAnkleLeft = 14,
        kHipRight = 16, kAnkleRight = 18, kSpineShoulder = 20
    };

    enum class Tier : int { None = 0, FullBody = 1, FlexibleTorso = 2, UpperBody = 3 };

    struct Joint {
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double conf = 0.0;
    };
    using Joints25 = std::array<Joint, kJoints>;

    /* One Python stereo_depths entry (camera space, +Y up); conf = landmark confidence * ZNCC. */
    struct StereoReading {
        bool   valid = false;
        double y_m = 0.0;
        double z_m = 0.0;
        double conf = 0.0;
    };
    using Stereo25 = std::array<StereoReading, kJoints>;

    SkeletonCalibrationCpp() { reset(); }

    /* Full reset = Python calibrator.reset(): new dancer / slot released. Switches, target and seed are kept. */
    void reset() {
        calibrated_ = false;
        tier_ = Tier::None;
        scale_ = kDefaultScale;
        origin_ = {};
        scale_samples_ = 0;
        has_head_dz_ = false;
        head_dz_ = 0.0;
        lean_ = 0.0;
        has_raw_torso_z_ = false;
        raw_torso_z_ = 0.0;
        pitch_rad_ = 0.0;
        pitch_n_ = 0;
        pitch_from_torso_ = false;
        pitch_wrong_n_ = 0;
        partial_n_ = 0;
        pitch_samples_.fill(0.0);
        pitch_seeded_ = false;
        pitch_drift_streak_ = 0;
        frame_ = {};
        apply_seed();
    }

    /* Another dancer: the height scale is learned again. The camera (pitch) is the same one. */
    void restart_height() {
        calibrated_ = false;
        tier_ = Tier::None;
        scale_ = kDefaultScale;
        scale_samples_ = 0;
        partial_n_ = 0;
    }

    // --------------------------------------------------------------------------------------------- switches

    void set_height_scale_enabled(bool on) { height_enabled_ = on; }
    /* Depth gains, stereo torso lean and head depth damping together. */
    void set_depth_gain_enabled(bool on) {
        depth_enabled_ = on;
        if (!on) has_head_dz_ = false;  // re-enabling starts from the live head, not from an old one
    }
    void set_pitch_leveling_enabled(bool on) { pitch_enabled_ = on; }
    /* Leg depth given back after the depth gain (deepen_legs_33). Does nothing while the depth group is off. */
    void set_leg_depth_enabled(bool on) { legs_enabled_ = on; }
    bool leg_depth_enabled() const { return legs_enabled_; }
    bool height_scale_enabled() const { return height_enabled_; }
    bool depth_gain_enabled() const { return depth_enabled_; }
    bool pitch_leveling_enabled() const { return pitch_enabled_; }

    /* Python update_config(target_height_m=...): also resets the calibration. */
    void set_target_height_m(double m) {
        if (!std::isfinite(m) || m <= 0.0) return;
        target_height_m_ = m;
        reset();
    }

    /*
     * Known camera tilt to start from (Python `_seed_room_pitch`, room profile pitch_deg): dropped again when 10
     * clean frames in a row disagree by more than 4 degrees. In memory only; survives reset() like Python's cfg.
     */
    void seed_camera_pitch_deg(double deg) {
        if (!std::isfinite(deg) || deg < -25.0 || deg > 25.0) return;
        has_seed_ = true;
        seed_rad_ = std::clamp(deg * kPi / 180.0, -kMaxPitchRad, kMaxPitchRad);
        apply_seed();
    }
    void clear_camera_pitch_seed() { has_seed_ = false; }

    // ---------------------------------------------------------------------------------------------- state

    bool   is_calibrated() const { return calibrated_; }
    Tier   tier() const { return tier_; }
    double scale() const { return scale_; }                    // learned scale (whether or not it is applied)
    int    scale_samples() const { return scale_samples_; }
    double camera_pitch_rad() const { return pitch_rad_; }     // learned tilt (whether or not it is applied)
    double camera_pitch_deg() const { return pitch_rad_ * 180.0 / kPi; }
    bool   pitch_seeded() const { return pitch_seeded_; }
    double torso_lean_m() const { return lean_; }
    /* Python `scale if is_calibrated else 1.0` (hand / leg lengths, body25), 1.0 while the group is off. */
    double published_scale() const { return (height_enabled_ && calibrated_) ? scale_ : 1.0; }

    // Valid after begin_transform(), for this frame
    double applied_scale() const { return frame_.scale; }
    /* Python `scale * depth_gain`: raw limb depth -> output metres. */
    double limb_gain() const { return frame_.scale * frame_.depth_gain; }
    /* Python `_last_raw_torso_z`: last stereo torso depth (m); false when none was ever seen. */
    bool raw_torso_z(double& out) const {
        out = raw_torso_z_;
        return has_raw_torso_z_;
    }

    // -------------------------------------------------------------------------------------- Kinect-25 core

    /*
     * Height calibration step of `_anchor_and_calibrate`, on the raw (unscaled, hand-anchored) skeleton.
     *   ankles_in_frame    both raw ankles conf >= 0.50 and image y <= 0.96
     *   hips_visible       both raw hips conf >= 0.25
     */
    void calibrate_frame(const Joints25& joints, bool ankles_in_frame, bool hips_visible) {
        const Joints25 j = sanitized(joints);
        if (!calibrated_ || (tier_ != Tier::FullBody && (ankles_in_frame || partial_n_ < kPartialScaleFrames))) {
            calibrate(j, ankles_in_frame, hips_visible);
        } else if (ankles_in_frame) {
            refine_full_body(j);
        }
        // Without the ankles the full-body scale is kept: the learned bones are measured on the skeleton this scale
        // already sized, and correcting it from them shrank the body by ~20% in 30 s.
    }

    /* First half of `transform`: everything read from the raw skeleton and from this frame's stereo. */
    void begin_transform(const Joints25& joints, const Stereo25& stereo) {
        const Joints25 j = sanitized(joints);
        const Joint& hip = j[kSpineBase];
        double scale = std::clamp(target_height_m_ / kUncalibratedRefM, kScaleMin, kScaleMax);
        frame_.origin = { hip.x, hip.y, hip.z };
        if (calibrated_) {
            scale = std::clamp(scale_, kScaleMin, kScaleMax);
            if (hip.conf < 0.25) frame_.origin = origin_;
        }
        frame_.scale = height_enabled_ ? scale : 1.0;
        frame_.depth_gain = depth_enabled_ ? kDepthGain : 1.0;
        frame_.torso_gain = depth_enabled_ ? kDepthGain * kTorsoDepthFactor : 1.0;
        frame_.head_dz = std::clamp(
            (j[kHead].z - frame_.origin.z) * frame_.scale * (kDepthGain * kHeadDepthFactor), -0.08, 0.08);

        update_lean(stereo);
        frame_.lean = depth_enabled_ ? lean_ * kLeanMix : 0.0;
        if (pitch_enabled_) observe_camera_pitch(j, stereo);
        frame_.pitch = pitch_enabled_ ? pitch_rad_ : 0.0;
        frame_.cos_p = std::cos(frame_.pitch);
        frame_.sin_p = std::sin(frame_.pitch);
    }

    /* Raw network metres -> hip-centred output metres: height scale, depth gains and torso lean. */
    void scale_and_gain(Joints25& joints) const {
        joints = sanitized(joints);
        for (int i = 0; i < kJoints; ++i) {
            Joint& p = joints[static_cast<size_t>(i)];
            double lean = 0.0;
            if (i == kSpineMid) lean = frame_.lean * 0.50;
            else if (i == kSpineShoulder || i == kShoulderLeft || i == kShoulderRight) lean = frame_.lean;
            scale_point(p.x, p.y, p.z, is_torso(i), lean);
        }
    }

    /* Last step, after the limb fusion. */
    void level_and_damp_head(Joints25& joints) {
        for (Joint& p : joints) level_point(p.y, p.z);
        if (depth_enabled_) joints[kHead].z = damp_head();
    }

    // --------------------------------------------------------------------------------- BlazePose-33 adapters

    /*
     * Steps 1 + 2 on the pipeline's raw 33 world landmarks (after HandAnchorFilterCpp, before any scaling).
     * `lm_xyc` holds this frame's raw normalised x, y, confidence. A person without visible hips stays
     * hip-centred (Python synthesises hips under the shoulders there) and teaches no camera pitch: pass
     * hips_seen = false when `world` already carries completed hips.
     */
    void observe_blazepose_33(
        const std::array<Joint3D, lm::COUNT>& world,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_xyc,
        const StereoFrameResult& st,
        bool hips_seen = true
    ) {
        Joints25 j = joints_from_33(world);
        const auto ankle_ok = [&](int l) {
            const Joint a = joint_33(world, l);
            return a.conf >= 0.50 && lm_xyc[static_cast<size_t>(l)][1] <= 0.96f;   // NaN y fails
        };
        const bool ankles = ankle_ok(lm::LEFT_ANKLE) && ankle_ok(lm::RIGHT_ANKLE);
        const bool hips = hips_seen && j[kHipLeft].conf >= 0.25 && j[kHipRight].conf >= 0.25;
        if (!hips) j[kSpineBase].conf = 0.48;   // Python's synthetic hip confidence floor
        calibrate_frame(j, ankles, hips);
        begin_transform(j, stereo_from_33(st, lm_xyc));
    }

    /* Step 3 on all 33 landmarks. A non-finite landmark is left for the estimator to reject. */
    void scale_and_gain_33(std::array<Joint3D, lm::COUNT>& world) const {
        for (int i = 0; i < lm::COUNT; ++i) {
            Vec3& p = world[static_cast<size_t>(i)].pos;
            if (!finite(p)) continue;
            const bool shoulder = i == lm::LEFT_SHOULDER || i == lm::RIGHT_SHOULDER;
            const bool torso = shoulder || i == lm::LEFT_HIP || i == lm::RIGHT_HIP;
            scale_point(p.x, p.y, p.z, torso, shoulder ? frame_.lean : 0.0);
        }
    }

    /* After scale_and_gain_33(): knee, ankle and foot depth measured from the hip of their own side, x kLegDepthFactor. */
    void deepen_legs_33(std::array<Joint3D, lm::COUNT>& world) const {
        if (!depth_enabled_ || !legs_enabled_) return;
        for (int side = 0; side < 2; ++side) {
            const Vec3& hip = world[static_cast<size_t>(lm::LEFT_HIP + side)].pos;
            if (!finite(hip)) continue;
            for (int i : { lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_HEEL, lm::LEFT_FOOT_INDEX }) {
                Vec3& p = world[static_cast<size_t>(i + side)].pos;
                if (finite(p)) p.z = hip.z + (p.z - hip.z) * kLegDepthFactor;
            }
        }
    }

    /*
     * Step 4 on all 33 landmarks. The face (0..10) moves rigidly in depth so that the Kinect Head built from it
     * (mean of the ear centre and the nose) sits exactly at Python's damped head depth.
     */
    void level_and_damp_head_33(std::array<Joint3D, lm::COUNT>& world) {
        for (int i = 0; i < lm::COUNT; ++i) {
            Vec3& p = world[static_cast<size_t>(i)].pos;
            if (finite(p)) level_point(p.y, p.z);
        }
        if (!depth_enabled_) return;
        const double target = damp_head();
        const Vec3& nose = world[lm::NOSE].pos;
        const Vec3& el = world[lm::LEFT_EAR].pos;
        const Vec3& er = world[lm::RIGHT_EAR].pos;
        if (!finite(nose) || !finite(el) || !finite(er)) return;
        const double shift = target - ((el.z + er.z) * 0.5 + nose.z) * 0.5;
        for (int i = 0; i <= lm::MOUTH_RIGHT; ++i) world[static_cast<size_t>(i)].pos.z += shift;
    }

    /* The Kinect-25 joints the calibration reads (the others stay zero with confidence 0). */
    static Joints25 joints_from_33(const std::array<Joint3D, lm::COUNT>& world) {
        Joints25 k{};
        k[kShoulderLeft]  = joint_33(world, lm::LEFT_SHOULDER);
        k[kShoulderRight] = joint_33(world, lm::RIGHT_SHOULDER);
        k[kHipLeft]       = joint_33(world, lm::LEFT_HIP);
        k[kHipRight]      = joint_33(world, lm::RIGHT_HIP);
        k[kAnkleLeft]     = joint_33(world, lm::LEFT_ANKLE);
        k[kAnkleRight]    = joint_33(world, lm::RIGHT_ANKLE);
        k[kSpineShoulder] = avg(k[kShoulderLeft], k[kShoulderRight]);
        k[kSpineBase]     = avg(k[kHipLeft], k[kHipRight]);
        k[kHead] = avg(avg(joint_33(world, lm::LEFT_EAR), joint_33(world, lm::RIGHT_EAR)), joint_33(world, lm::NOSE));
        return k;
    }

    static Stereo25 stereo_from_33(
        const StereoFrameResult& st, const std::array<std::array<float, 3>, lm::COUNT>& lm_xyc
    ) {
        static constexpr int kMap[7][2] = {
            { kHead, lm::NOSE },
            { kShoulderLeft, lm::LEFT_SHOULDER }, { kShoulderRight, lm::RIGHT_SHOULDER },
            { kHipLeft, lm::LEFT_HIP },           { kHipRight, lm::RIGHT_HIP },
            { kAnkleLeft, lm::LEFT_ANKLE },       { kAnkleRight, lm::RIGHT_ANKLE }
        };
        Stereo25 s{};
        for (const auto& m : kMap) {
            const auto& o = st.joints[static_cast<size_t>(m[1])];
            s[static_cast<size_t>(m[0])] = {
                o.valid, o.y_m, o.z_m, static_cast<double>(lm_xyc[static_cast<size_t>(m[1])][2]) * o.ncc
            };
        }
        return s;
    }

private:
    struct Frame {
        double scale = 1.0;
        double depth_gain = 1.0;
        double torso_gain = 1.0;
        double lean = 0.0;
        double head_dz = 0.0;
        double pitch = 0.0;
        double cos_p = 1.0;
        double sin_p = 0.0;
        Vec3   origin{};
    };

    static bool finite(const Vec3& p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }

    /* Python _LandmarkReader.joint: a non-finite landmark reads as the origin with confidence 0. */
    static Joints25 sanitized(const Joints25& in) {
        Joints25 out = in;
        for (Joint& p : out) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(p.conf)) p = {};
        }
        return out;
    }

    static Joint joint_33(const std::array<Joint3D, lm::COUNT>& world, int i) {
        const Joint3D& w = world[static_cast<size_t>(i)];
        if (!finite(w.pos) || !std::isfinite(w.conf)) return {};
        return { w.pos.x, w.pos.y, w.pos.z, std::clamp(static_cast<double>(w.conf), 0.0, 1.0) };
    }

    static Joint avg(const Joint& a, const Joint& b) {
        return { (a.x + b.x) * 0.5, (a.y + b.y) * 0.5, (a.z + b.z) * 0.5, (a.conf + b.conf) * 0.5 };
    }

    static double dist(const Joint& a, const Joint& b) {
        const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    static bool is_torso(int i) {
        return i == kSpineMid || i == kSpineShoulder || i == kShoulderLeft || i == kShoulderRight ||
               i == kHipLeft || i == kHipRight;
    }

    /* np.median of the first n values (n > 0). */
    template <size_t N>
    static double median(std::array<double, N> v, int n) {
        std::sort(v.begin(), v.begin() + n);
        const size_t m = static_cast<size_t>(n / 2);
        return (n % 2) ? v[m] : (v[m - 1] + v[m]) * 0.5;
    }

    static bool usable(const StereoReading& r, double min_conf) {
        return r.valid && std::isfinite(r.y_m) && std::isfinite(r.z_m) && std::isfinite(r.conf) &&
               r.conf >= min_conf && r.z_m >= 0.8 && r.z_m <= 4.5;
    }

    void apply_seed() {
        if (!has_seed_) return;
        pitch_rad_ = seed_rad_;
        pitch_seeded_ = true;
        pitch_drift_streak_ = 0;
    }

    // ------------------------------------------------------------------------------------------ height scale

    double clamp_scale(double raw_h, bool partial) const {
        return std::clamp(target_height_m_ / (std::max)(0.1, raw_h),
                          partial ? kPartialScaleMin : kScaleMin, partial ? kPartialScaleMax : kScaleMax);
    }

    void accept(double scale, Tier tier, const Joint& origin) {
        scale_ = scale;
        tier_ = tier;
        origin_ = { origin.x, origin.y, origin.z };
        calibrated_ = true;
    }

    /* A body seen without extended legs: the first frame counts at once, the next ones are averaged in, then it stays. */
    double partial_scale(double scale) {
        if (partial_n_ >= kPartialScaleFrames) return scale_;
        ++partial_n_;
        return partial_n_ == 1 ? scale : scale_ + (scale - scale_) / partial_n_;
    }

    void calibrate(const Joints25& j, bool legs_visible, bool hips_visible) {
        const Joint& head = j[kHead];
        const Joint& hip = j[kSpineBase];
        const Joint& sh_l = j[kShoulderLeft];
        const Joint& sh_r = j[kShoulderRight];
        const Joint& ank_l = j[kAnkleLeft];
        const Joint& ank_r = j[kAnkleRight];
        Joint sh_c = j[kSpineShoulder];
        if ((sh_c.conf < 0.25 || sh_c.z > 10.0) && sh_l.conf >= 0.25 && sh_r.conf >= 0.25) {
            sh_c = avg(sh_l, sh_r);
            sh_c.conf = (std::min)(sh_l.conf, sh_r.conf);
        }

        // Tier 1: full body
        if (legs_visible && head.conf >= 0.25 && ank_l.conf >= 0.25 && ank_r.conf >= 0.25 && legs_extended(j)) {
            const double raw = dist(head, avg(ank_l, ank_r));
            if (raw >= 1.05 && raw <= 2.8) {
                accept(clamp_scale(raw, false), Tier::FullBody, hip);
                return;
            }
        }
        // Tier 2: head + hips
        if (hips_visible && head.conf >= 0.25 && hip.conf >= 0.25) {
            const double raw = (std::max)(dist(sh_c, hip) * 3.05, dist(head, hip) * 1.95);
            if (raw >= 0.5 && raw <= 3.0) {
                accept(partial_scale(clamp_scale(raw, true)), Tier::FlexibleTorso, hip);
                return;
            }
        }
        // Tier 3: head + shoulders
        if (head.conf >= 0.25 && sh_l.conf >= 0.25 && sh_r.conf >= 0.25) {
            const double raw = (std::max)(dist(sh_r, sh_l) * 4.6, dist(head, sh_c) * 4.0);
            if (raw >= 0.4 && raw <= 3.2) {
                const double s = partial_scale(clamp_scale(raw, true));
                Joint o = hip;
                if (!(hips_visible && hip.conf >= 0.25)) {
                    o = sh_c;
                    o.y -= 0.45 / s;
                }
                accept(s, Tier::UpperBody, o);
            }
        }
    }

    void refine_full_body(const Joints25& j) {
        if (tier_ != Tier::FullBody || scale_samples_ >= 30) return;
        const Joint& head = j[kHead];
        const Joint& hip = j[kSpineBase];
        const Joint& sh_l = j[kShoulderLeft];
        const Joint& sh_r = j[kShoulderRight];
        const Joint& ank_l = j[kAnkleLeft];
        const Joint& ank_r = j[kAnkleRight];
        if ((std::min)({ head.conf, hip.conf, sh_l.conf, sh_r.conf, ank_l.conf, ank_r.conf }) < 0.50) return;
        if (std::fabs(sh_l.y - sh_r.y) > 0.12 || (head.y - hip.y) < 0.45 || !legs_extended(j)) return;
        const double raw = dist(head, avg(ank_l, ank_r));
        if (raw >= 1.25 && raw <= 2.35) {
            scale_ = 0.90 * scale_ + 0.10 * std::clamp(target_height_m_ / raw, kScaleMin, kScaleMax);
            ++scale_samples_;
        }
    }

    // ------------------------------------------------------------------------------------------- torso lean

    void update_lean(const Stereo25& stereo) {
        static constexpr int kTorsoRefs[8] = {
            kSpineBase, kSpineMid, kSpineShoulder, kHead, kShoulderLeft, kShoulderRight, kHipLeft, kHipRight
        };
        bool any = false;
        for (const auto& r : stereo) any = any || r.valid;
        if (!any) {
            lean_ *= 0.90;
            return;
        }
        std::array<double, 8> torso{};
        std::array<double, 3> upper{}, lower{};
        int nt = 0, nu = 0, nl = 0;
        for (int i : kTorsoRefs) {
            const StereoReading& r = stereo[static_cast<size_t>(i)];
            if (!usable(r, 0.55)) continue;
            torso[static_cast<size_t>(nt++)] = r.z_m;
            if (r.conf < 0.65) continue;
            if (i == kSpineShoulder || i == kShoulderLeft || i == kShoulderRight) upper[static_cast<size_t>(nu++)] = r.z_m;
            else if (i == kSpineBase || i == kHipLeft || i == kHipRight) lower[static_cast<size_t>(nl++)] = r.z_m;
        }
        if (nt == 0) return;   // stereo ran but missed the torso: the lean holds
        raw_torso_z_ = median(torso, nt);
        has_raw_torso_z_ = true;
        if (nu > 0 && nl > 0) {
            const double raw = std::clamp(median(upper, nu) - median(lower, nl), -0.22, 0.22);
            lean_ += 0.18 * std::clamp(raw - lean_, -0.025, 0.025);
        } else {
            lean_ *= 0.90;
        }
    }

    // ------------------------------------------------------------------------------------------ camera pitch

    void observe_camera_pitch(const Joints25& j, const Stereo25& stereo) {
        const Joint& hip = j[kSpineBase];
        const Joint& sh_c = j[kSpineShoulder];
        const Joint& sh_l = j[kShoulderLeft];
        const Joint& sh_r = j[kShoulderRight];
        const Joint& ank_l = j[kAnkleLeft];
        const Joint& ank_r = j[kAnkleRight];
        if ((std::min)({ hip.conf, sh_c.conf, j[kHead].conf, sh_l.conf, sh_r.conf }) < 0.55) return;
        // Level shoulders and a frontal stance only
        if (std::fabs(sh_l.y - sh_r.y) > 0.10 || std::fabs(sh_r.x - sh_l.x) < 0.18) return;

        const bool ankles = ank_l.conf >= 0.55 && ank_r.conf >= 0.55;
        // Seated, squatting or knees up: shoulders over ankles says nothing about the camera
        if (ankles && !legs_extended(j)) return;
        const bool full = ankles && std::fabs(ank_l.y - ank_r.y) <= 0.12;
        double dy = 0.0, dz = 0.0;
        if (!(full && stereo_tilt(stereo, dy, dz))) {
            // The network depth is weighed by depth_gain here even while the depth switch is off
            if (full) {
                dy = sh_c.y - (ank_l.y + ank_r.y) * 0.5;
                if (dy < 0.85) return;
                dz = (sh_c.z - (ank_l.z + ank_r.z) * 0.5) * kDepthGain;
            } else {
                if (pitch_n_ >= kPitchSamples && !pitch_from_torso_) return;
                dy = sh_c.y - hip.y;
                if (dy < 0.35) return;
                dz = (sh_c.z - hip.z) * kDepthGain;
            }
        }
        const double raw = std::atan2(dz, dy);
        if (std::fabs(raw) > kRejectPitchRad) return;
        const double pitch = std::clamp(raw, -kMaxPitchRad, kMaxPitchRad);

        // The torso alone leans with the dancer (chair, sofa, bending to the PC): only until the legs are seen once
        if (full && pitch_from_torso_) {
            pitch_from_torso_ = false;
            pitch_n_ = 0;
        } else if (!full && pitch_n_ == 0) {
            pitch_from_torso_ = true;
        }

        // A seeded tilt is dropped when the camera was moved (> 4 deg for 10 clean frames in a row)
        if (pitch_seeded_) {
            if (std::fabs(pitch - pitch_rad_) > 4.0 * kPi / 180.0) {
                if (!full || whole_body_leans_alike(j)) ++pitch_drift_streak_;   // else a bow, not the camera
                if (pitch_drift_streak_ >= 10) {
                    pitch_seeded_ = false;
                    pitch_drift_streak_ = 0;
                    pitch_samples_[0] = pitch;
                    pitch_n_ = 1;
                    pitch_rad_ = pitch;
                    return;
                }
            } else {
                pitch_drift_streak_ = 0;
            }
        }

        if (pitch_n_ < kPitchSamples) {
            pitch_samples_[static_cast<size_t>(pitch_n_++)] = pitch;
            if (pitch_n_ >= 8) {
                std::array<double, kPitchSamples> v = pitch_samples_;
                std::sort(v.begin(), v.begin() + pitch_n_);
                const double med = v[static_cast<size_t>(pitch_n_ / 2)];   // Python takes the upper middle
                pitch_rad_ = 0.82 * pitch_rad_ + 0.18 * (std::fabs(med) < kPitchDeadbandRad ? 0.0 : med);
            }
            return;
        }
        const double target = std::fabs(pitch) < kPitchDeadbandRad ? 0.0 : pitch;
        if (pitch_from_torso_) {
            // Legs never seen: a constant crawl settles on the usual posture (a median), whatever the size of a bow
            pitch_rad_ += std::clamp(target - pitch_rad_, -kTorsoPitchStep, kTorsoPitchStep);
            return;
        }
        if (!whole_body_leans_alike(j)) {
            pitch_wrong_n_ = 0;                       // a bow or a lunge, not the camera
        } else if (std::fabs(target - pitch_rad_) <= 0.18) {
            pitch_rad_ = 0.99 * pitch_rad_ + 0.01 * target;
            pitch_wrong_n_ = 0;
        } else if (pitch_wrong_n_ > 0 && std::fabs(pitch - pitch_wrong_mean_) <= 3.0 * kPi / 180.0) {
            pitch_wrong_mean_ += (pitch - pitch_wrong_mean_) / ++pitch_wrong_n_;
            if (pitch_wrong_n_ >= kPitchWrongFrames) {   // far off and steady for about 3 s: learned wrong, or the camera moved
                pitch_samples_[0] = pitch_rad_ = pitch_wrong_mean_;
                pitch_n_ = 1;
                pitch_wrong_n_ = 0;
            }
        } else {
            pitch_wrong_mean_ = pitch;
            pitch_wrong_n_ = 1;
        }
    }

    /* Hips-to-ankles at least 1.4 x shoulders-to-hips (about 1.7 standing): not seated, not in a squat. */
    static bool legs_extended(const Joints25& j) {
        const double torso = j[kSpineShoulder].y - j[kSpineBase].y;
        return torso > 0.0 && j[kSpineBase].y - (j[kAnkleLeft].y + j[kAnkleRight].y) * 0.5 >= 1.4 * torso;
    }

    /* A tilted camera leans the torso and the legs by the same angle; a bow leans only one of them. */
    static bool whole_body_leans_alike(const Joints25& j) {
        const Joint& hip = j[kSpineBase];
        const double torso = std::atan2((j[kSpineShoulder].z - hip.z) * kDepthGain, j[kSpineShoulder].y - hip.y);
        const double legs = std::atan2((hip.z - (j[kAnkleLeft].z + j[kAnkleRight].z) * 0.5) * kDepthGain,
                                       hip.y - (j[kAnkleLeft].y + j[kAnkleRight].y) * 0.5);
        return std::fabs(torso - legs) <= 0.17;
    }

    /* Shoulders-minus-ankles tilt measured by stereo; needs both ankles and at least one shoulder point. */
    static bool stereo_tilt(const Stereo25& s, double& dy, double& dz) {
        std::array<double, 3> uy{}, uz{};
        int n = 0;
        for (int i : { static_cast<int>(kSpineShoulder), static_cast<int>(kShoulderLeft), static_cast<int>(kShoulderRight) }) {
            const StereoReading& r = s[static_cast<size_t>(i)];
            if (!usable(r, 0.55)) continue;
            uy[static_cast<size_t>(n)] = r.y_m;
            uz[static_cast<size_t>(n++)] = r.z_m;
        }
        const StereoReading& al = s[kAnkleLeft];
        const StereoReading& ar = s[kAnkleRight];
        if (n == 0 || !usable(al, 0.55) || !usable(ar, 0.55)) return false;
        const double h = median(uy, n) - (al.y_m + ar.y_m) * 0.5;
        if (h < 0.85) return false;
        dy = h;
        dz = median(uz, n) - (al.z_m + ar.z_m) * 0.5;
        return true;
    }

    // --------------------------------------------------------------------------------------------- per point

    void scale_point(double& x, double& y, double& z, bool torso, double lean) const {
        x = (x - frame_.origin.x) * frame_.scale;
        y = (y - frame_.origin.y) * frame_.scale;
        z = (z - frame_.origin.z) * frame_.scale * (torso ? frame_.torso_gain : frame_.depth_gain) + lean;
    }

    void level_point(double& y, double& z) const {
        if (!(std::fabs(frame_.pitch) > 1e-4)) return;
        const double ry = y, rz = z;
        y = ry * frame_.cos_p + rz * frame_.sin_p;
        z = -ry * frame_.sin_p + rz * frame_.cos_p;
    }

    /*
     * Damped head depth relative to the hips. Held at an absolute depth, the head took the body's sway backwards once
     * the root sway filter steadied the body (18 cm over the hips and back with only the arms moving).
     */
    double damp_head() {
        if (!has_head_dz_) {
            head_dz_ = frame_.head_dz;
            has_head_dz_ = true;
        } else {
            const double diff = frame_.head_dz - head_dz_;
            if (std::fabs(diff) > 0.025) head_dz_ += 0.08 * std::clamp(diff, -0.015, 0.015);
        }
        return head_dz_;
    }

    bool   height_enabled_ = true;
    bool   depth_enabled_ = true;
    bool   pitch_enabled_ = true;
    bool legs_enabled_ = true;
    double target_height_m_ = kTargetHeightM;
    bool   has_seed_ = false;
    double seed_rad_ = 0.0;

    bool   calibrated_ = false;
    Tier   tier_ = Tier::None;
    double scale_ = kDefaultScale;
    Vec3   origin_{};
    int    scale_samples_ = 0;

    bool   has_head_dz_ = false;
    double head_dz_ = 0.0;
    double lean_ = 0.0;
    bool   has_raw_torso_z_ = false;
    double raw_torso_z_ = 0.0;

    double pitch_rad_ = 0.0;
    std::array<double, kPitchSamples> pitch_samples_{};
    int    pitch_n_ = 0;
    int    partial_n_ = 0;              // frames the size of a body without extended legs was averaged over
    bool   pitch_from_torso_ = false;   // samples of a body whose legs were not seen
    int    pitch_wrong_n_ = 0;          // frames in a row that agree with each other and not with pitch_rad_
    double pitch_wrong_mean_ = 0.0;
    bool   pitch_seeded_ = false;
    int    pitch_drift_streak_ = 0;

    Frame  frame_{};
};

} // namespace skalitz
