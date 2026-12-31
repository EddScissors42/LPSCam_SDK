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
 *   - Smoothed torso frame (`_update_torso_frame`): hidden limbs are carried with the torso's linear velocity
 *     AND its rotation (`_predict`), and the post-filter body fit (`_fit_body`: `_limit_arm` on hidden arms,
 *     `_limit_knee`, eased by `_ease_fit`)
 *   - Latency prediction (`_prediction_horizon` / `_prediction`) and eased return after a short loss (`_start`)
 *   - Non-finite landmark guard (a NaN/Inf landmark is treated as hidden; a poisoned state resets)
 *
 * Coordinates: the BlazePose world landmarks here are (x image-right, +Y up, +Z away from the camera), i.e. the
 * Python Kinect frame mirrored on X. Torso-local axes are therefore built as u_back = up x right (Python:
 * right x up in its frame), so local (right, up, back) components mean the same physical thing on both sides.
 *
 * Kinect v2 (Python, 20 measured joints) -> BlazePose 33 (C++) map used by the noise statistic:
 *   SpineBase = hip midpoint, SpineMid = 52 % of the way from hip mid to shoulder mid, SpineShoulder = shoulder midpoint,
 *   Head = NOSE, Shoulder/Elbow/Wrist/Hand(=INDEX) L+R, Hip/Knee/Ankle/Foot(=FOOT_INDEX) L+R.
 *   Pinky / thumb (HandTip / Thumb, DERIVED in Python) and heels are rebuilt from the filtered wrist / ankle.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <vector>

#include "vec3.hpp"
#include "arm_guards.hpp"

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

    static constexpr double kMinElbowCos         = -0.87;  // flexion stops near 150 deg (_limit_arm)
    static constexpr double kFitEaseTau          = 0.15;
    static constexpr double kFitEaseSpeed        = 0.6;
    static constexpr double kTorsoRefDt          = 1.0 / 30.0;
    static constexpr double kHidden2DCoastTau    = 0.1026;  // 0.15 per frame at 60 FPS, dt-invariant
    static constexpr double kJitter2DDeadzone    = 0.0028;  // fraction of the image WIDTH (3.6 px at 1280)
    static constexpr double kDerivedOffsetTau    = 0.04;    // pinky/thumb/heel offset smoothing

    // Latency prediction (_prediction_horizon / _prediction) and re-acquisition blend (_start)
    static constexpr double kPredictionCaution   = 4.0;
    static constexpr double kMaxPredictionS      = 0.060;
    static constexpr double kMaxPredictionM      = 0.14;
    static constexpr double kReacquireTau        = 0.05;
    static constexpr double kReacquireKeep       = 0.65;
    static constexpr double kReacquireMaxAgeS    = 2.0;
    static constexpr double kBiasXY              = 0.004;   // learned-body fit: position bias added to the variance
    static constexpr double kBiasZ               = 0.040;

    /*
     * Learned-body step of Python's `_fit_body` (z-thrust + bone lengths). Runs after the hidden-arm limit and before
     * the knee limit, on the fused (and predicted) joints; `var` is the per-axis position variance.
     */
    using BodyFitFn = std::function<void(std::array<Vec3, kJoints>& p, const std::array<Vec3, kJoints>& var,
                                         const std::array<double, kJoints>& hidden)>;

    /*
     * Smoothed orthonormal torso frame, port of `_update_torso_frame`: u_up = hip mid -> shoulder mid,
     * u_right = left -> right shoulder orthogonalised against u_up, u_back = up x right (+Z = behind the dancer).
     */
    struct TorsoFrameCpp {
        Vec3 r{ -1.0, 0.0, 0.0 };
        Vec3 u{ 0.0, 1.0, 0.0 };
        Vec3 b{ 0.0, 0.0, 1.0 };
        Vec3 to_local(const Vec3& v) const { return { dot(v, r), dot(v, u), dot(v, b) }; }
        Vec3 to_world(const Vec3& l) const { return r * l.x + u * l.y + b * l.z; }
    };

    class TorsoFrameTrackerCpp {
    public:
        void reset() { ready_ = false; f_ = TorsoFrameCpp{}; }
        bool ready() const { return ready_; }
        const TorsoFrameCpp& frame() const { return f_; }

        void update(const Vec3& hip_c, const Vec3& sh_c, const Vec3& sh_l, const Vec3& sh_r,
                    double conf_l, double conf_r, double dt_sec) {
            Vec3 raw_up;
            if (!unit6(sh_c - hip_c, raw_up) || (sh_c - hip_c).norm() < 0.15) raw_up = { 0.0, 1.0, 0.0 };
            const Vec3 sh = sh_r - sh_l;
            bool has_right = false;
            Vec3 raw_right;
            if (sh.norm() >= 0.16 && (std::min)(conf_l, conf_r) >= 0.45) {
                const Vec3 proj = sh - raw_up * dot(sh, raw_up);
                if (proj.norm() >= 0.10) has_right = unit6(proj, raw_right);
            }
            if (!has_right) {
                if (ready_) return;
                raw_right = { -1.0, 0.0, 0.0 };
            }
            if (!ready_) {
                f_.u = raw_up;
                if (!unit6(raw_right - f_.u * dot(raw_right, f_.u), f_.r)) f_.r = { -1.0, 0.0, 0.0 };
                if (!unit6(cross(f_.u, f_.r), f_.b)) f_.b = { 0.0, 0.0, 1.0 };
                ready_ = true;
                return;
            }
            const double a = dt_alpha(0.50, dt_sec);
            Vec3 u_up;
            if (!unit6(f_.u + (raw_up - f_.u) * a, u_up)) u_up = f_.u;
            const Vec3 blended_right = f_.r + (raw_right - f_.r) * a;
            Vec3 u_right;
            if (!unit6(blended_right - u_up * dot(blended_right, u_up), u_right)) u_right = f_.r;
            Vec3 u_back;
            if (!unit6(cross(u_up, u_right), u_back)) u_back = f_.b;
            f_.r = u_right; f_.u = u_up; f_.b = u_back;
        }

    private:
        static bool unit6(const Vec3& v, Vec3& out) {
            const double n = v.norm();
            if (!(n >= 1e-6)) return false;
            out = v / n;
            return true;
        }
        static double dt_alpha(double a_ref, double dt) {
            const double a = (std::min)(0.99, (std::max)(0.0, a_ref));
            if (std::fabs(dt - kTorsoRefDt) < 1e-6) return a;
            return 1.0 - std::pow(1.0 - a, dt / kTorsoRefDt);
        }
        bool ready_ = false;
        TorsoFrameCpp f_{};
    };

    /*
     * Port of `_limit_arm`: shoulder back-extension, elbow flexion (<= ~150 deg) and torso volume, in torso
     * coordinates, blended by h = max(hidden[el], hidden[wr]) (h <= 0: a clearly seen arm is left alone). `s` is the
     * shoulder, `c` the shoulder midpoint (SpineShoulder); the hand joints move with the wrist.
     */
    static void limit_arm_joints(const Vec3& s, const Vec3& c, Vec3& el, Vec3& wr, Vec3* const* hand, int n_hand,
                                 double h, const TorsoFrameCpp& tf) {
        if (!(h > 0.0)) return;
        Vec3 e = tf.to_local(el - s);
        Vec3 w = tf.to_local(wr - s);
        const double l_up = e.norm();
        const double l_fo = (w - e).norm();
        if (l_up < 0.05 || l_fo < 0.05) return;
        const Vec3 e0 = e, w0 = w;
        // Extension: about 60 deg behind the body with the arm low, almost none with the arm raised
        const double max_back = l_up * (e.y < -0.3 * l_up ? 0.87 : 0.45);
        if (e.z > max_back) {
            e.z = max_back;
            double flat = std::hypot(e.x, e.y);
            if (flat == 0.0) flat = 1e-6;
            const double k = std::sqrt((std::max)(0.0, l_up * l_up - max_back * max_back)) / flat;
            e.x *= k;
            e.y *= k;
        }
        Vec3 f = w - e;
        double n = f.norm();
        if (n == 0.0) n = 1e-6;
        f = f / n;
        const Vec3 u = e / l_up;
        const double cosang = dot(f, u);
        if (cosang < kMinElbowCos) {
            const Vec3 side_v = f - u * cosang;
            const double sn = side_v.norm();
            if (sn > 1e-4) {
                const double need = std::sqrt(1.0 - kMinElbowCos * kMinElbowCos);
                f = u * kMinElbowCos + side_v * (need / sn);
            }
        }
        w = e + f * l_fo;
        // Torso volume: an elliptic cylinder the wrist cannot be inside of; leave by the side it is already on
        const Vec3 sh_c = tf.to_local(s - c);
        const double wx = w.x + sh_c.x, wy = w.y + sh_c.y, wz = w.z + sh_c.z;
        if (-0.55 < wy && wy < 0.02) {
            const double inside = (wx / 0.17) * (wx / 0.17) + (wz / 0.11) * (wz / 0.11);
            if (inside < 1.0) {
                const double edge = 0.11 * std::sqrt((std::max)(0.0, 1.0 - (wx / 0.17) * (wx / 0.17)));
                w.z += (wz >= 0.0 ? edge : -edge) - wz;
            }
        }
        const Vec3 de = tf.to_world((e - e0) * h);
        const Vec3 dw = tf.to_world((w - w0) * h);
        el += de;
        wr += dw;
        for (int k = 0; k < n_hand; ++k) *hand[k] += dw;
    }

    /* Port of `_limit_knee`: a knee may not sit more than 4 cm behind the hip-ankle line. */
    static void limit_knee_joint(const Vec3& hip, Vec3& knee, const Vec3& ankle, const Vec3& u_back) {
        const Vec3 mid = (hip + ankle) * 0.5;
        const double behind = dot(knee - mid, u_back);
        if (behind > 0.04) knee -= u_back * ((behind - 0.04) * 0.8);
    }

    explicit UnifiedSkeletonEstimatorCpp(double base_alpha = 0.75)
        : base_alpha_(base_alpha) {
        reset();
    }

    /* Python `reset(preserve_reacquire=True)`: a transient loss keeps the last fused pose to ease the return. */
    void reset_transient() {
        const bool had = initialized_;
        std::array<Vec3, kJoints> saved = reacq_from_;
        const bool keep_old = has_reacq_;
        const double age = reacq_age_s_;
        if (had) saved = filtered_;
        reset();
        reacq_from_ = saved;
        has_reacq_ = had || keep_old;
        reacq_age_s_ = had ? 0.0 : age;
    }
    /* Time spent without a body since reset_transient(). */
    void age_reacquire(double dt_sec) { if (has_reacq_ && dt_sec > 0.0) reacq_age_s_ += dt_sec; }

    /* Left/right arm guards (arm_guards.hpp), run on every measurement. Settings are kept across reset(). */
    void set_arm_guards_enabled(bool on) { arm_guards_on_ = on; }
    void set_cross_trajectory_enabled(bool on) { arm_guards_.set_cross_trajectory_enabled(on); }
    void set_arm_hold_limit_enabled(bool on) { arm_guards_.set_hold_limit_enabled(on); }
    const ArmGuardsCpp& arm_guards() const { return arm_guards_; }

    bool ready() const { return initialized_; }
    /* Fused positions of the last frame (Python `prev_joints`): no prediction, no body fit. Valid when ready(). */
    const std::array<Vec3, kJoints>& filtered() const { return filtered_; }
    double last_prediction_s() const { return last_prediction_s_; }

    void reset() {
        has_reacq_ = false;
        reacq_age_s_ = 0.0;
        reacq_offset_.fill({ 0.0, 0.0, 0.0 });
        filtered_.fill({ 0.0, 0.0, 0.0 });
        last_prediction_s_ = 0.0;
        arm_guards_.reset();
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
        hidden_.fill(0.0);
        torso_.reset();
        has_torso_prev_ = false;
        has_fit_shift_ = false;
        has_derived_off_ = false;
    }

    double noise_scale() const { return noise_scale_; }
    double z_noise_scale(int j) const { return z_noise_scale_[static_cast<size_t>(j)]; }
    /* Per-joint hidden weight [0..1] of the last apply_3d (0 = clearly seen). */
    const std::array<double, kJoints>& hidden() const { return hidden_; }
    const TorsoFrameCpp& torso_frame() const { return torso_.frame(); }
    /* Test hook: turn off the torso-rotation term of the hidden-limb carry (linear carry only, old behaviour). */
    void set_torso_turn_carry(bool on) { torso_turn_carry_ = on; }

    /*
     * Runs one full 3-model IMM Kalman fusion step on the 33 metric 3D joints.
     * `depth_sigma_m[j] > 0` provides real stereo depth uncertainty for joint j.
     * `horizon_s` > 0 publishes the pose that far ahead of the capture (Python latency compensation, <= 60 ms).
     * `body_fit` is the optional learned-body step (see BodyFitFn).
     */
    std::array<Joint3D, kJoints> apply_3d(
        const std::array<Joint3D, kJoints>& joints,
        double dt_sec,
        const std::array<double, kJoints>* depth_sigma_m = nullptr,
        double horizon_s = 0.0,
        const BodyFitFn* body_fit = nullptr
    ) {
        dt_sec = std::isfinite(dt_sec) ? std::clamp(dt_sec, 0.004, 0.25) : (1.0 / 60.0);

        // Non-finite guard: a NaN/Inf landmark (raw ONNX tensors are not clamped) is replaced by the current
        // state and treated as hidden, so it can never poison x_/pp_/mu_.
        std::array<Joint3D, kJoints> in = joints;
        bool any_bad = false;
        for (int j = 0; j < kJoints; ++j) {
            if (!finite3(in[j].pos) || !std::isfinite(in[j].conf)) { any_bad = true; break; }
        }
        if (any_bad) {
            std::array<Vec3, kJoints> x_now{}, v_now{}, pp_now{}, vv_now{};
            if (initialized_) combined(x_now, v_now, pp_now, vv_now);
            for (int j = 0; j < kJoints; ++j) {
                if (!finite3(in[j].pos) || !std::isfinite(in[j].conf)) {
                    in[j].pos = (initialized_ && finite3(x_now[j])) ? x_now[j] : Vec3{};
                    in[j].conf = 0.0f;
                }
            }
        }

        if (!initialized_) {
            init_state(in);
            arm_guards_.start_blazepose_33(in);
            // Python `_start`: ease from the pose held before a short loss instead of jumping to the new one
            if (has_reacq_ && reacq_age_s_ <= kReacquireMaxAgeS) {
                for (int j = 0; j < kJoints; ++j) {
                    reacq_offset_[j] = (reacq_from_[j] - in[j].pos) * kReacquireKeep;
                    in[j].pos += reacq_offset_[j];
                    out_[j] = in[j].pos;
                }
            }
            has_reacq_ = false;
            return in;
        }

        // Left/right identity is a discrete decision, taken before any measurement is fused
        if (arm_guards_on_) arm_guards_.process_blazepose_33(in, dt_sec);

        std::array<Vec3, kJoints> z{};
        std::array<double, kJoints> conf{};
        for (int j = 0; j < kJoints; ++j) {
            z[j] = in[j].pos;
            conf[j] = std::clamp(static_cast<double>(in[j].conf), 0.0, 1.0);
        }

        // Torso frame from this frame's measurement (Python: _update_torso_frame before fusing)
        update_torso(z, conf, (std::min)(0.10, dt_sec));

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
        hidden_ = hidden;

        mix_models(dt_sec);
        predict(dt_sec, hidden);
        update(z, sigma, dt_sec);

        std::array<Vec3, kJoints> x_comb{}, v_comb{}, pp_comb{}, vv_comb{};
        combined(x_comb, v_comb, pp_comb, vv_comb);

        // A state that still went non-finite (e.g. a non-finite sigma) restarts from this measurement
        for (int j = 0; j < kJoints; ++j) {
            if (!finite3(x_comb[j]) || !finite3(v_comb[j])) {
                reset();
                init_state(in);
                arm_guards_.start_blazepose_33(in);
                return in;
            }
        }

        filtered_ = x_comb;
        {
            std::array<Joint3D, kJoints> prev{};
            for (int j = 0; j < kJoints; ++j) { prev[j].pos = x_comb[j]; prev[j].conf = in[j].conf; }
            arm_guards_.set_prev_blazepose_33(prev);
        }

        std::array<Vec3, kJoints> lead = x_comb;
        predict_ahead(lead, v_comb, vv_comb, horizon_s);
        const double off_keep = std::exp(-dt_sec / kReacquireTau);
        for (int j = 0; j < kJoints; ++j) {
            reacq_offset_[j] *= off_keep;
            for (int k = 0; k < 3; ++k) if (std::fabs(reacq_offset_[j][k]) < 1e-4) reacq_offset_[j][k] = 0.0;
            lead[j] += reacq_offset_[j];
        }

        std::array<Vec3, kJoints> out = absorb_jolts(lead, v_comb, dt_sec);
        std::array<Vec3, kJoints> spread = pp_comb;
        if (body_fit && *body_fit) {
            for (int j = 0; j < kJoints; ++j) {
                spread[j].x += kBiasXY * kBiasXY;
                spread[j].y += kBiasXY * kBiasXY;
                const double ds = depth_sigma_m ? (*depth_sigma_m)[j] : 0.0;
                spread[j].z = pp_comb[j].z + (ds > 0.0 ? ds * ds : kBiasZ * kBiasZ);
            }
        }
        fit_body(out, v_comb, hidden, dt_sec, spread, body_fit);
        rest_arm_depth(out, dt_sec);
        rest_leg_depth(out, dt_sec);
        jitter_radius(out, v_comb, dt_sec);
        rebuild_derived(out, z, conf, dt_sec);

        std::array<Joint3D, kJoints> res{};
        for (int j = 0; j < kJoints; ++j) {
            res[j].pos = out[j];
            const bool is_arm_hidden = (hidden[j] > 0.0 && j >= lm::LEFT_ELBOW && j <= lm::RIGHT_THUMB);
            // Python floors this at 0.32; the SDK calls 0.30 and more Tracked, and a hidden arm is a guess: Inferred
            res[j].conf = is_arm_hidden ? (std::max)(in[j].conf, 0.28f) : in[j].conf;
        }
        return res;
    }

    /*
     * Smooths normalized 2D+Z display landmarks (One-Euro + soft jitter floor) so
     * visual skeleton joints stay silky-smooth at rest and snap instantly on fast moves.
     */
    void smooth_normalized_2d(
        std::array<std::array<float, 5>, kJoints>& lm_xycvp,
        double dt_sec,
        uint32_t image_w = 1280u,
        uint32_t image_h = 800u
    ) {
        dt_sec = std::clamp(dt_sec, 0.004, 0.20);
        // Deadzone measured isotropically in pixels, expressed as a fraction of the image width
        const double y_to_x = (image_w > 0u && image_h > 0u)
            ? static_cast<double>(image_h) / static_cast<double>(image_w) : 1.0;
        const double coast_a = 1.0 - std::exp(-dt_sec / kHidden2DCoastTau);
        for (int j = 0; j < kJoints; ++j) {   // a non-finite point keeps the last position (one would stick for ever)
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(lm_xycvp[j][k])) lm_xycvp[j][k] = has_2d_ ? static_cast<float>(prev_2d_[j][k]) : 0.0f;
            }
        }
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
                // Coast gently toward the raw position when hidden (dt-invariant: 0.15 per frame at 60 FPS)
                prev_2d_[j] = lerp(prev_2d_[j], raw, coast_a);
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

            // Micro-jitter deadzone: step in pixels / image width, so x and y are treated alike (3.6 px at 1280w)
            const double dx = raw.x - prev_2d_[j].x;
            const double dy = raw.y - prev_2d_[j].y;
            const double step_xy = std::hypot(dx, dy * y_to_x);
            const double jit_keep = (std::min)(1.0, step_xy / kJitter2DDeadzone);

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
            filtered_[j] = joints[j].pos;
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
        // Python `_start` does not feed the noise window: the first third difference uses frames 2..5
        recent_.clear();
        has_fit_shift_ = false;
        has_derived_off_ = false;
        std::array<Vec3, kJoints> z{};
        std::array<double, kJoints> conf{};
        for (int j = 0; j < kJoints; ++j) {
            z[j] = joints[j].pos;
            conf[j] = std::clamp(static_cast<double>(joints[j].conf), 0.0, 1.0);
        }
        update_torso(z, conf, kTorsoRefDt);
        torso_prev_ = torso_.frame();
        has_torso_prev_ = true;
        initialized_ = true;
    }

    static bool finite3(const Vec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    void update_torso(const std::array<Vec3, kJoints>& z, const std::array<double, kJoints>& conf, double dt) {
        const Vec3 hip_c = (z[lm::LEFT_HIP] + z[lm::RIGHT_HIP]) * 0.5;
        const Vec3 sh_c  = (z[lm::LEFT_SHOULDER] + z[lm::RIGHT_SHOULDER]) * 0.5;
        torso_.update(hip_c, sh_c, z[lm::LEFT_SHOULDER], z[lm::RIGHT_SHOULDER],
                      conf[lm::LEFT_SHOULDER], conf[lm::RIGHT_SHOULDER], dt);
    }

    /*
     * The 20 Kinect-equivalent measured joints (Python `_MEASURED`) as BlazePose positions, for the camera
     * noise statistic. Midpoints are linear, so their third difference is the midpoint of the third differences.
     */
    static void kinect_equivalent_20(const std::array<Vec3, kJoints>& t, std::array<Vec3, 20>& out) {
        const Vec3 hip_c = (t[lm::LEFT_HIP] + t[lm::RIGHT_HIP]) * 0.5;
        const Vec3 sh_c  = (t[lm::LEFT_SHOULDER] + t[lm::RIGHT_SHOULDER]) * 0.5;
        out = {
            hip_c, lerp(hip_c, sh_c, 0.52), sh_c, t[lm::NOSE],
            t[lm::LEFT_SHOULDER],  t[lm::LEFT_ELBOW],  t[lm::LEFT_WRIST],  t[lm::LEFT_INDEX],
            t[lm::RIGHT_SHOULDER], t[lm::RIGHT_ELBOW], t[lm::RIGHT_WRIST], t[lm::RIGHT_INDEX],
            t[lm::LEFT_HIP],  t[lm::LEFT_KNEE],  t[lm::LEFT_ANKLE],  t[lm::LEFT_FOOT_INDEX],
            t[lm::RIGHT_HIP], t[lm::RIGHT_KNEE], t[lm::RIGHT_ANKLE], t[lm::RIGHT_FOOT_INDEX]
        };
    }

    void observe_noise(const std::array<Vec3, kJoints>& z, double dt) {
        recent_.push_back(z);
        if (recent_.size() < 4u) return;
        const auto a = recent_[0];
        const auto b = recent_[1];
        const auto c = recent_[2];
        const auto d = recent_[3];
        recent_.pop_front();

        std::array<Vec3, kJoints> third{};
        std::array<double, kJoints> rz{}, rxy{};
        for (int j = 0; j < kJoints; ++j) {
            const Vec3 t = d[j] - c[j] * 3.0 + b[j] * 3.0 - a[j];
            third[j] = t;
            const double ax = std::fabs(t.x);
            const double ay = std::fabs(t.y);
            const double az = std::fabs(t.z);
            rxy[j] = 0.5 * ((std::min)(ax, kZRoughClip) + (std::min)(ay, kZRoughClip));
            rz[j]  = (std::min)(az, kZRoughClip);
        }
        // Camera noise: true median (np.median) of |third difference| x/y over the 20 measured Kinect-equivalent
        // joints only; face landmarks and fingers would otherwise dominate the lower half.
        std::array<Vec3, 20> t20{};
        kinect_equivalent_20(third, t20);
        std::array<double, 40> xy_mags{};
        for (size_t k = 0; k < 20u; ++k) {
            xy_mags[2u * k]      = std::fabs(t20[k].x);
            xy_mags[2u * k + 1u] = std::fabs(t20[k].y);
        }
        auto mid = xy_mags.begin() + 20;
        std::nth_element(xy_mags.begin(), mid, xy_mags.end());
        const double upper = *mid;
        const double lower = *std::max_element(xy_mags.begin(), mid);
        const double med = 0.5 * (lower + upper);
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
        // Python `_predict`: v_parent + (turn @ rel - rel) / dt with turn = R_now R_prev^T (torso rotation)
        const TorsoFrameCpp& now_f = torso_.frame();
        const bool use_turn = torso_turn_carry_ && has_torso_prev_;
        std::array<Vec3, kJoints> x_now{};
        if (use_turn) {
            for (int j = 0; j < kJoints; ++j) {
                for (int m = 0; m < kModels; ++m) x_now[j] += x_[m][j] * mu_[m][j];
            }
        }
        auto carry_chain = [&](int root, std::initializer_list<int> kids) {
            for (int k : kids) {
                if (!(hidden[k] > 0.0)) continue;
                carried[k] = v_now[root];
                if (use_turn) {
                    const Vec3 rel = x_now[k] - x_now[root];
                    const Vec3 turned = now_f.to_world(torso_prev_.to_local(rel));
                    carried[k] += (turned - rel) / dt;
                }
            }
        };
        carry_chain(lm::LEFT_SHOULDER,  { lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_PINKY, lm::LEFT_INDEX, lm::LEFT_THUMB });
        carry_chain(lm::RIGHT_SHOULDER, { lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_PINKY, lm::RIGHT_INDEX, lm::RIGHT_THUMB });
        carry_chain(lm::LEFT_HIP,       { lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_HEEL, lm::LEFT_FOOT_INDEX });
        carry_chain(lm::RIGHT_HIP,      { lm::RIGHT_KNEE, lm::RIGHT_ANKLE, lm::RIGHT_HEEL, lm::RIGHT_FOOT_INDEX });
        torso_prev_ = now_f;
        has_torso_prev_ = true;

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

    /*
     * Port of `_prediction_horizon` + `_prediction`: moves every joint along its velocity by the pose's age, shrunk
     * by the share of the speed that the velocity variance cannot explain, at most 14 cm.
     */
    void predict_ahead(std::array<Vec3, kJoints>& x, const std::array<Vec3, kJoints>& v,
                       const std::array<Vec3, kJoints>& vv, double horizon_s) {
        const double h = std::isfinite(horizon_s) ? std::clamp(horizon_s, 0.0, kMaxPredictionS) : 0.0;
        last_prediction_s_ = h;
        if (h <= 1e-4) return;
        for (int j = 0; j < kJoints; ++j) {
            const double s_xy = v[j].x * v[j].x + v[j].y * v[j].y;
            const double n_xy = vv[j].x + vv[j].y;
            const double s_z = v[j].z * v[j].z;
            const double w_xy = s_xy / (s_xy + kPredictionCaution * n_xy + 1e-9);
            const double w_z = s_z / (s_z + kPredictionCaution * vv[j].z + 1e-9);
            Vec3 d{ v[j].x * h * w_xy, v[j].y * h * w_xy, v[j].z * h * w_z };
            const double n = d.norm();
            if (n > kMaxPredictionM) d *= kMaxPredictionM / n;
            if (finite3(d)) x[j] += d;
        }
    }

    /* Python `_fit_body` (the learned-body step comes from the pipeline) followed by `_ease_fit`. */
    void fit_body(std::array<Vec3, kJoints>& p, const std::array<Vec3, kJoints>& v,
                  const std::array<double, kJoints>& hidden, double dt,
                  const std::array<Vec3, kJoints>& var, const BodyFitFn* body_fit) {
        std::array<Vec3, kJoints> fitted = p;
        const TorsoFrameCpp& tf = torso_.frame();
        const Vec3 c = (fitted[lm::LEFT_SHOULDER] + fitted[lm::RIGHT_SHOULDER]) * 0.5;
        {
            Vec3* hand[3] = { &fitted[lm::LEFT_INDEX], &fitted[lm::LEFT_PINKY], &fitted[lm::LEFT_THUMB] };
            limit_arm_joints(fitted[lm::LEFT_SHOULDER], c, fitted[lm::LEFT_ELBOW], fitted[lm::LEFT_WRIST], hand, 3,
                             (std::max)(hidden[lm::LEFT_ELBOW], hidden[lm::LEFT_WRIST]), tf);
        }
        {
            Vec3* hand[3] = { &fitted[lm::RIGHT_INDEX], &fitted[lm::RIGHT_PINKY], &fitted[lm::RIGHT_THUMB] };
            limit_arm_joints(fitted[lm::RIGHT_SHOULDER], c, fitted[lm::RIGHT_ELBOW], fitted[lm::RIGHT_WRIST], hand, 3,
                             (std::max)(hidden[lm::RIGHT_ELBOW], hidden[lm::RIGHT_WRIST]), tf);
        }
        if (body_fit && *body_fit) (*body_fit)(fitted, var, hidden);
        limit_knee_joint(fitted[lm::LEFT_HIP],  fitted[lm::LEFT_KNEE],  fitted[lm::LEFT_ANKLE],  tf.b);
        limit_knee_joint(fitted[lm::RIGHT_HIP], fitted[lm::RIGHT_KNEE], fitted[lm::RIGHT_ANKLE], tf.b);

        // Ease the fit's correction in time for still joints (fades out as the joint speeds up)
        if (!has_fit_shift_) {
            for (int j = 0; j < kJoints; ++j) fit_shift_[j] = fitted[j] - p[j];
            has_fit_shift_ = true;
            p = fitted;
            return;
        }
        for (int j = 0; j < kJoints; ++j) {
            const Vec3 shift = fitted[j] - p[j];
            const double sp = v[j].norm() / kFitEaseSpeed;
            const double tau = kFitEaseTau / (1.0 + sp * sp);
            fit_shift_[j] += (shift - fit_shift_[j]) * (1.0 - std::exp(-dt / tau));
            p[j] += fit_shift_[j];
        }
    }

    /*
     * Pinky / thumb (Python's derived HandTip / Thumb) and heels are rebuilt from the filtered wrist / ankle plus
     * their measured offset, so their depth follows the held wrist / ankle instead of drifting on its own.
     */
    void rebuild_derived(std::array<Vec3, kJoints>& p, const std::array<Vec3, kJoints>& z,
                         const std::array<double, kJoints>& conf, double dt) {
        static constexpr int kChild[6]  = { lm::LEFT_PINKY, lm::LEFT_THUMB, lm::RIGHT_PINKY, lm::RIGHT_THUMB,
                                            lm::LEFT_HEEL, lm::RIGHT_HEEL };
        static constexpr int kParent[6] = { lm::LEFT_WRIST, lm::LEFT_WRIST, lm::RIGHT_WRIST, lm::RIGHT_WRIST,
                                            lm::LEFT_ANKLE, lm::RIGHT_ANKLE };
        const double a = 1.0 - std::exp(-dt / kDerivedOffsetTau);
        for (int i = 0; i < 6; ++i) {
            const Vec3 meas = z[kChild[i]] - z[kParent[i]];
            if (!has_derived_off_) {
                derived_off_[i] = meas;
            } else if (conf[kChild[i]] >= 0.30 && conf[kParent[i]] >= 0.30) {
                derived_off_[i] += (meas - derived_off_[i]) * a;
            }
            p[kChild[i]] = p[kParent[i]] + derived_off_[i];
        }
        has_derived_off_ = true;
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

    ArmGuardsCpp arm_guards_{};
    bool arm_guards_on_ = true;
    std::array<Vec3, kJoints> filtered_{};
    std::array<Vec3, kJoints> reacq_from_{};
    std::array<Vec3, kJoints> reacq_offset_{};
    bool   has_reacq_ = false;
    double reacq_age_s_ = 0.0;
    double last_prediction_s_ = 0.0;

    std::array<double, kJoints> hidden_{};
    TorsoFrameTrackerCpp torso_{};
    TorsoFrameCpp torso_prev_{};
    bool has_torso_prev_ = false;
    bool torso_turn_carry_ = true;
    bool has_fit_shift_ = false;
    std::array<Vec3, kJoints> fit_shift_{};
    bool has_derived_off_ = false;
    std::array<Vec3, 6> derived_off_{};
};

} // namespace skalitz
