/*
 * Skalitz C++20 Engine — Unified Real-Time Tracking Pipeline Facade
 *
 * Runs inside LPSCamService.exe immediately after BlazePose ONNX inference (< 0.5 ms):
 *   0. DancerIdentityGateCpp: spatial-jump + torso-appearance gate (an impostor frame is coasted over)
 *   1. StereoMatcherCpp: Dual-OV9713 sparse ZNCC triangulation directly from L+R YUY2
 *   2. Root position: stereo torso depth/centre (5-sample median on depth) with a stereo-minus-mono offset that
 *      is held 0.5 s across stereo dropouts, EMA + RootSwayFilter (One-Euro) on (center_x, center_y, depth)
 *   3. LimbDepthFusionCpp: gated per-joint stereo bias on elbows/wrists/hands (network Z stays the measurement)
 *   4. HandAnchorFilterCpp: hand extrapolation / length guards (index, pinky, thumb)
 *   5. UnifiedSkeletonEstimatorCpp: 3-model IMM Kalman + torso-carried hidden limbs + hidden-arm limits + 2D smoother
 *   6. LimbEnergyScalerCpp (identity at energy_scale 1.0, the pipeline default; LPSCamService sets x0.5 slow -> x1.0 fast) + ArticulationEnergyMeterCpp (8 articulations)
 *   7. InertialCoastingFilterCpp: Velocity-damped dropout bridging + YUY2 torso ID signature
 *   8. SilhouetteMaskRefinerCpp: 3x3 morph close/open + anatomical fallback + temporal hysteresis
 *   9. ConfidenceHoldCpp: published per-joint confidence held across short dips (fast attack, 0.25 s hold,
 *      then decay; lost joints drop at once), also on coasted frames. Every stage above runs on the raw value.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "../include/lpscam.h"
#include "vec3.hpp"
#include "stereo_matcher.hpp"
#include "hand_anchor.hpp"
#include "imm_kalman.hpp"
#include "energy_engine.hpp"
#include "limb_depth_fusion.hpp"
#include "person_lock.hpp"
#include "silhouette_mask.hpp"
#include "confidence_hold.hpp"

namespace skalitz {

class SkalitzPipelineCpp {
public:
    SkalitzPipelineCpp() { reset(); }

    void reset() {
        stereo_.reset();
        estimator_.reset();
        root_sway_.reset();
        energy_meter_.reset();
        limb_scaler_.reset();
        person_lock_.reset();
        identity_.reset();
        mask_refiner_.reset();
        limb_depth_.reset();
        conf_hold_.reset();
        has_last_ts_ = false;
        last_ts_s_ = 0.0;
        reset_root();
    }

    const StereoMatcherCpp& stereo() const { return stereo_; }
    const ArticulationEnergyMeterCpp& energy_meter() const { return energy_meter_; }
    const UnifiedSkeletonEstimatorCpp& estimator() const { return estimator_; }
    const LimbDepthFusionCpp& limb_depth() const { return limb_depth_; }
    const DancerIdentityGateCpp& identity() const { return identity_; }
    const InertialCoastingFilterCpp& person_lock() const { return person_lock_; }
    const ConfidenceHoldCpp& confidence_hold() const { return conf_hold_; }

    /* Body id stamped on every slot this pipeline outputs (owned by the orchestrator, kept across resets). */
    void set_body_id(uint32_t id) { person_lock_.set_body_id(id); }
    uint32_t body_id() const { return person_lock_.body_id(); }

    /* Camera-wide vertical epipolar offset, shared across the per-body pipelines by the service. */
    double stereo_vertical_offset_px() const { return stereo_.vertical_offset_px(); }
    void set_stereo_vertical_offset_px(double v) { stereo_.set_vertical_offset_px(v); }

    /*
     * Energy shaping (Python energy_scale / energy_z_scale / energy_deadzone_rad, plus the adaptive curve's
     * fast_keep: 0.4 = Python FAST_KEEP, 0 = fast limbs untouched). 1, 1, 0 = untouched (the pipeline default).
     * Kept across reset(): the owner sets it once.
     */
    void set_energy_shaping(double scale, double z_scale = 1.0, double deadzone_rad = 0.0, double fast_keep = 0.4) {
        energy_scale_ = std::isfinite(scale) ? std::clamp(scale, 0.0, 1.0) : 1.0;
        energy_z_scale_ = std::isfinite(z_scale) ? std::clamp(z_scale, 0.0, 1.0) : 1.0;
        energy_deadzone_rad_ = std::isfinite(deadzone_rad) ? (std::max)(0.0, deadzone_rad) : 0.0;
        energy_fast_keep_ = std::isfinite(fast_keep) ? std::clamp(fast_keep, 0.0, 1.0) : 0.4;
    }
    double energy_scale() const { return energy_scale_; }
    double energy_z_scale() const { return energy_z_scale_; }
    double energy_deadzone_rad() const { return energy_deadzone_rad_; }
    double energy_fast_keep() const { return energy_fast_keep_; }
    void set_root_sway_enabled(bool on) { root_sway_enabled_ = on; if (!on) root_sway_.reset(); }
    void set_identity_lock_enabled(bool on) { identity_enabled_ = on; if (!on) identity_.reset(); }

    // Root position: stereo-minus-mono offset hold across stereo dropouts (s), then decay time constant (s)
    static constexpr double kRootOffsetTauS  = 0.5;
    static constexpr double kRootHoldS       = 0.5;
    static constexpr double kRootDecayTauS   = 1.0;

    /*
     * Processes one BlazePose detection frame + stereo YUY2 pair in place.
     * Updates `slot` (smoothed 3D world landmarks, smoothed 2D landmarks, real stereo
     * depth & center, 8-articulation energy, inertial coasting) and refines `mask_320x240`.
     * `mask_pid` is the value written into the refined mask (the service passes slot + 1; 1 = single body).
     */
    void process(
        const uint8_t* left_yuy2,
        const uint8_t* right_yuy2,
        uint32_t width,
        uint32_t height,
        double timestamp_s,
        LPSCamBodySlot& slot,
        uint8_t* mask_320x240,
        bool is_synthetic_video = false,
        uint8_t mask_pid = 1u
    ) {
        if (mask_pid == 0u) mask_pid = 1u;
        double dt = 1.0 / 60.0;
        if (has_last_ts_ && std::isfinite(timestamp_s) && timestamp_s > last_ts_s_) {
            dt = std::clamp(timestamp_s - last_ts_s_, 0.004, 0.25);
        }
        has_last_ts_ = true;
        last_ts_s_ = std::isfinite(timestamp_s) ? timestamp_s : last_ts_s_;

        // 0. Dancer identity gate (Python DancerIdentityLock.validate_candidate): an impostor / background jump is
        //    treated as "no person this frame", so the locked dancer is coasted instead of blended into it.
        if (slot.tracked && identity_enabled_ && !is_synthetic_video) {
            TorsoSignatureYuv cand_sig{};
            if (right_yuy2 && width >= 16u && height >= 16u) {
                cand_sig = TorsoSignatureYuv::extract_from_yuy2(right_yuy2, width, height, slot);
            }
            if (!identity_.validate(slot, cand_sig, dt)) {
                slot.tracked = 0u;
            }
        }

        if (!slot.tracked) {
            // Attempt inertial coasting across micro-dropouts (250ms edge / 650ms in-frame / 900ms floor)
            if (person_lock_.coast(dt, slot, mask_320x240)) {
                auto snap = energy_meter_.decay_no_body(dt);
                slot.energy_raw  = static_cast<float>(snap.mean_rad_s);
                slot.energy_norm = static_cast<float>(std::clamp(snap.energy_factor, 0.0, 1.0));
                mask_refiner_.refine(slot, mask_320x240, mask_pid);
                conf_hold_.apply(slot, dt);
            } else {
                estimator_.reset();
                root_sway_.reset();
                limb_scaler_.reset();
                limb_depth_.reset();
                reset_root();
                conf_hold_.reset();
                energy_meter_.decay_no_body(dt);
                mask_refiner_.refine(slot, mask_320x240, mask_pid);
            }
            return;
        }

        // Network confidence of this frame, before any floor: what the confidence hold judges a loss on
        std::array<float, ConfidenceHoldCpp::kJoints> observed_conf{};
        for (int i = 0; i < lm::COUNT; ++i) observed_conf[static_cast<size_t>(i)] = slot.landmarks[i].visibility;

        // 1. Real Dual-OV9713 Stereo Triangulation directly from L+R YUY2 luma
        std::array<std::array<float, 3>, lm::COUNT> lm_xyc{};
        for (int i = 0; i < lm::COUNT; ++i) {
            lm_xyc[i] = { slot.landmarks[i].x, slot.landmarks[i].y, slot.landmarks[i].visibility };
        }

        StereoFrameResult st_res{};
        if (!is_synthetic_video && left_yuy2 && right_yuy2 && width >= 64u && height >= 48u) {
            st_res = stereo_.triangulate_yuy2(left_yuy2, right_yuy2, width, height, lm_xyc, timestamp_s);
        }
        const bool stereo_ok = st_res.has_stereo_depth && std::isfinite(st_res.torso_depth_m) &&
                               std::isfinite(st_res.center_x_m) && std::isfinite(st_res.center_y_m);

        // 2. Root position (center_x, center_y, depth): stereo when available, else the monocular estimate plus
        //    the held stereo-minus-mono offset, then EMA + speed-adaptive RootSwayFilter on the absolute root.
        update_root(slot, st_res, stereo_ok, dt);

        // 3. Pack 33 world landmarks (hip-centred BlazePose metric space). Stereo only corrects the arm depth
        //    through the per-joint bias filter; torso, head and legs keep the network Z.
        std::array<Joint3D, lm::COUNT> world{};
        std::array<double, lm::COUNT> depth_sigma{};
        depth_sigma.fill(0.0);
        for (int i = 0; i < lm::COUNT; ++i) {
            world[i].pos = {
                static_cast<double>(slot.world_landmarks[i].x),
                static_cast<double>(slot.world_landmarks[i].y),
                static_cast<double>(slot.world_landmarks[i].z)
            };
            world[i].conf = slot.landmarks[i].visibility;
        }
        const bool has_depth_sigma = limb_depth_.apply_blazepose_33(world, st_res, lm_xyc, width, dt, depth_sigma);

        // 4. Hand Anchor (index / pinky / thumb length and fold guards)
        hand_anchor_.apply_blazepose_33(world);

        // 5. Unified 3-Model IMM Kalman Estimator (+ torso-carried hidden limbs, hidden-arm limits, rest Z, jitter)
        world = estimator_.apply_3d(world, dt, has_depth_sigma ? &depth_sigma : nullptr);

        // 6. Energy shaping (identity at 1.0) + 8-Articulation Just Sweat / Camera Scoring Energy Meter
        limb_scaler_.apply_blazepose_33(world, dt, energy_scale_, energy_z_scale_, energy_deadzone_rad_,
                                        energy_fast_keep_);
        const auto energy = energy_meter_.update_blazepose_33(world, dt);
        slot.energy_raw  = static_cast<float>(energy.mean_rad_s);
        slot.energy_norm = static_cast<float>(std::clamp(energy.energy_factor, 0.0, 1.0));

        // 7. Smooth 2D+Z display landmarks (One-Euro + soft jitter deadzone)
        std::array<std::array<float, 5>, lm::COUNT> lm5{};
        for (int i = 0; i < lm::COUNT; ++i) {
            lm5[i] = {
                slot.landmarks[i].x,
                slot.landmarks[i].y,
                slot.landmarks[i].z,
                slot.landmarks[i].visibility,
                slot.landmarks[i].presence
            };
        }
        estimator_.smooth_normalized_2d(lm5, dt, width, height);

        // Write filtered 3D + 2D landmarks back to slot
        for (int i = 0; i < lm::COUNT; ++i) {
            slot.world_landmarks[i].x = static_cast<float>(world[i].pos.x);
            slot.world_landmarks[i].y = static_cast<float>(world[i].pos.y);
            slot.world_landmarks[i].z = static_cast<float>(world[i].pos.z);
            slot.landmarks[i].x = lm5[i][0];
            slot.landmarks[i].y = lm5[i][1];
            slot.landmarks[i].z = lm5[i][2];
            slot.landmarks[i].visibility = world[i].conf;
        }

        // 8. Refine 320x240 silhouette mask (morphological close/open + fallback + temporal hysteresis)
        mask_refiner_.refine(slot, mask_320x240, mask_pid);

        // 9. Update PersonLock (inertial velocity history, re-entry LERP, YUY2 torso appearance signature)
        person_lock_.record_valid(slot, mask_320x240, right_yuy2, width, height, dt);

        // 10. Published confidence hold (after every consumer of the raw value, coasting history included)
        conf_hold_.apply(slot, dt, &observed_conf);
    }

private:
    void reset_root() {
        has_smooth_root_ = false;
        smooth_root_ = { 0.0, 0.0, 2.0 };
        has_root_offset_ = false;
        root_offset_ = { 0.0, 0.0, 0.0 };
        stereo_age_s_ = 0.0;
        depth_hist_n_ = 0;
        depth_hist_pos_ = 0;
        depth_hist_.fill(0.0);
    }

    double median_stereo_depth(double z) {
        depth_hist_[static_cast<size_t>(depth_hist_pos_)] = z;
        depth_hist_pos_ = (depth_hist_pos_ + 1) % static_cast<int>(depth_hist_.size());
        depth_hist_n_ = (std::min)(depth_hist_n_ + 1, static_cast<int>(depth_hist_.size()));
        std::array<double, 5> v = depth_hist_;
        std::sort(v.begin(), v.begin() + depth_hist_n_);
        const int n = depth_hist_n_;
        return (n % 2) ? v[static_cast<size_t>(n / 2)] : 0.5 * (v[static_cast<size_t>(n / 2 - 1)] + v[static_cast<size_t>(n / 2)]);
    }

    void update_root(LPSCamBodySlot& slot, const StereoFrameResult& st, bool stereo_ok, double dt) {
        Vec3 mono{
            static_cast<double>(slot.center_x_m),
            static_cast<double>(slot.center_y_m),
            static_cast<double>(slot.depth_m)
        };
        if (!std::isfinite(mono.x)) mono.x = 0.0;
        if (!std::isfinite(mono.y)) mono.y = 0.0;
        if (!std::isfinite(mono.z)) mono.z = 2.0;

        Vec3 target = mono;
        if (stereo_ok) {
            target = { st.center_x_m, st.center_y_m, median_stereo_depth(st.torso_depth_m) };
            const Vec3 off = target - mono;
            if (!has_root_offset_) {
                root_offset_ = off;
                has_root_offset_ = true;
            } else {
                root_offset_ += (off - root_offset_) * (1.0 - std::exp(-dt / kRootOffsetTauS));
            }
            stereo_age_s_ = 0.0;
            slot.depth_source = LPSCAM_DEPTH_STEREO;
        } else {
            stereo_age_s_ += dt;
            if (stereo_age_s_ > kRootHoldS) {
                // Stale depths must not outvote the first fresh stereo samples after a dropout.
                depth_hist_n_ = 0;
                depth_hist_pos_ = 0;
            }
            if (has_root_offset_) {
                const double w = (stereo_age_s_ <= kRootHoldS)
                    ? 1.0 : std::exp(-(stereo_age_s_ - kRootHoldS) / kRootDecayTauS);
                target += root_offset_ * w;
            }
            slot.depth_source = LPSCAM_DEPTH_MONOCULAR;
        }
        target.z = std::clamp(target.z, 0.60, 5.0);

        if (!has_smooth_root_) {
            smooth_root_ = target;
            has_smooth_root_ = true;
        } else {
            const double a = 1.0 - std::exp(-dt / (stereo_ok ? 0.12 : 0.25));
            smooth_root_ += (target - smooth_root_) * a;
        }
        const Vec3 root = root_sway_enabled_ ? root_sway_.filter_root(smooth_root_, dt) : smooth_root_;
        slot.center_x_m = static_cast<float>(root.x);
        slot.center_y_m = static_cast<float>(root.y);
        slot.depth_m    = static_cast<float>(std::clamp(root.z, 0.60, 5.0));
    }

    StereoMatcherCpp            stereo_;
    HandAnchorFilterCpp         hand_anchor_;
    UnifiedSkeletonEstimatorCpp estimator_;
    RootSwayFilterCpp           root_sway_;
    ArticulationEnergyMeterCpp  energy_meter_;
    LimbEnergyScalerCpp         limb_scaler_;
    InertialCoastingFilterCpp   person_lock_;
    DancerIdentityGateCpp       identity_;
    SilhouetteMaskRefinerCpp    mask_refiner_;
    LimbDepthFusionCpp          limb_depth_;
    ConfidenceHoldCpp           conf_hold_;

    bool   has_last_ts_ = false;
    double last_ts_s_ = 0.0;

    bool   identity_enabled_ = true;
    bool   root_sway_enabled_ = true;
    double energy_scale_ = 1.0;
    double energy_z_scale_ = 1.0;
    double energy_deadzone_rad_ = 0.0;
    double energy_fast_keep_ = 0.4;

    bool   has_smooth_root_ = false;
    Vec3   smooth_root_{ 0.0, 0.0, 2.0 };
    bool   has_root_offset_ = false;
    Vec3   root_offset_{};
    double stereo_age_s_ = 0.0;
    std::array<double, 5> depth_hist_{};
    int    depth_hist_n_ = 0;
    int    depth_hist_pos_ = 0;
};

} // namespace skalitz
