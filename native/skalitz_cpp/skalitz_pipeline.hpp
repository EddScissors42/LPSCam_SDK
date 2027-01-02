/*
 * Skalitz C++20 Engine — Unified Real-Time Tracking Pipeline Facade
 *
 * Runs inside LPSCamService.exe immediately after BlazePose ONNX inference (< 0.5 ms):
 *   0. DancerIdentityGateCpp: spatial-jump + torso-appearance gate (an impostor frame is coasted over)
 *   1. StereoMatcherCpp: Dual-OV9713 sparse ZNCC triangulation directly from L+R YUY2, + ArmStereoRescueCpp for
 *      half-hidden elbows / wrists
 *   2. RootTrackerCpp: room position of one fixed body point (depth Kalman, lateral / height trackers, root sway)
 *   3. BodyModelCpp::complete_legs, then HandAnchorFilterCpp (learned hand length)
 *   4. SkeletonCalibrationCpp: height scale, depth gain, torso lean, camera pitch, head depth;
 *      LimbDepthFusionCpp (stereo bias on elbows / wrists) runs between its scale and pitch steps
 *   5. BodyModelCpp::observe, then WristFlowTrackerCpp (image-based wrist un-swap and assist)
 *   6. UnifiedSkeletonEstimatorCpp: ArmGuardsCpp (left/right identity), 3-model IMM Kalman, latency prediction,
 *      body fit (hidden-arm limits, z-thrust, learned bone lengths, knees), rest depth, jitter radius
 *   7. LimbEnergyScalerCpp (identity at energy_scale 1.0, the pipeline default; LPSCamService sets x0.5 slow -> x1.0 fast)
 *   8. InertialCoastingFilterCpp: Velocity-damped dropout bridging + YUY2 torso ID signature
 *   9. SilhouetteMaskRefinerCpp: 3x3 morph close/open + anatomical fallback
 *  10. ConfidenceHoldCpp: published per-joint confidence held across short dips (fast attack, 0.25 s hold,
 *      then decay; lost joints drop at once), also on coasted frames. Every stage above runs on the raw value.
 *  11. ArticulationEnergyMeterCpp (8 articulations): counts the joints published as Tracked.
 *
 * Steps 2..6 follow PlayerSlotState.run_detection of the Python engine; each ported group can be turned off
 * (PipelineFeaturesCpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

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
#include "root_tracker.hpp"
#include "body_model.hpp"
#include "skeleton_calibration.hpp"
#include "wrist_flow.hpp"
#include "arm_stereo_rescue.hpp"

namespace skalitz {

/*
 * On/off switches of the behaviour ported from the Python engine. Defaults = what Python runs, except
 * cross_trajectory: that guard also swaps the wrists during a fast clap (tests/test_port_arm_guards.py), and
 * the image evidence of wrist_flow already covers a wrist-only swap.
 */
struct PipelineFeaturesCpp {
    bool arm_guards       = true;
    bool cross_trajectory = false;
    bool body_model       = true;   // leg completion, learned bone lengths, frontal punch depth
    bool height_scale     = true;   // skeleton scaled to a 1.75 m dancer
    bool depth_gain       = true;   // network depth gain, torso lean, head depth
    bool pitch_leveling   = true;   // camera tilt
    bool leg_depth        = true;   // new here: legs get back the depth depth_gain takes (off with depth_gain)
    bool arm_hold_limit   = true;   // new here: arm_guards lets go of an arm that is seen or was held too long
    bool latency_lead     = true;   // needs set_pipeline_latency_ms()
    bool wrist_flow       = true;
    bool stereo_rescue    = true;
};

/// The switches by name: LPSCAM_SKALITZ_OFF / LPSCAM_SKALITZ_ON of the service, and tools that compare a stage on and off.
struct PipelineStageCpp {
    const char* name;
    bool PipelineFeaturesCpp::* flag;
};
inline constexpr PipelineStageCpp kPipelineStages[] = {
    { "arm_guards", &PipelineFeaturesCpp::arm_guards },
    { "cross_trajectory", &PipelineFeaturesCpp::cross_trajectory },
    { "body_model", &PipelineFeaturesCpp::body_model },
    { "height_scale", &PipelineFeaturesCpp::height_scale },
    { "depth_gain", &PipelineFeaturesCpp::depth_gain },
    { "pitch_leveling", &PipelineFeaturesCpp::pitch_leveling },
    { "latency_lead", &PipelineFeaturesCpp::latency_lead },
    { "wrist_flow", &PipelineFeaturesCpp::wrist_flow },
    { "stereo_rescue", &PipelineFeaturesCpp::stereo_rescue },
    { "leg_depth", &PipelineFeaturesCpp::leg_depth },
    { "arm_hold_limit", &PipelineFeaturesCpp::arm_hold_limit },
};

/// Switches the stages of a comma-separated list on or off. Returns the names that do not exist.
inline std::vector<std::string> set_pipeline_stages(PipelineFeaturesCpp& features, std::string_view list, bool on) {
    std::vector<std::string> unknown;
    while (!list.empty()) {
        const size_t end = (std::min)(list.find(','), list.size());
        std::string_view name = list.substr(0, end);
        list.remove_prefix((std::min)(end + 1, list.size()));
        const size_t first = name.find_first_not_of(" \t");
        if (first == std::string_view::npos) continue;
        name = name.substr(first, name.find_last_not_of(" \t") - first + 1);
        bool known = false;
        for (const PipelineStageCpp& stage : kPipelineStages) {
            if (name == stage.name) { features.*(stage.flag) = on; known = true; }
        }
        if (!known) unknown.emplace_back(name);
    }
    return unknown;
}

class SkalitzPipelineCpp {
public:
    SkalitzPipelineCpp() {
        // lpscam.h promises camera-space metres: real lateral distance and the whole range stereo can measure
        root_.config().metric_x = true;
        root_.config().min_room_z_m = 0.80;
        root_.config().max_room_z_m = 4.50;
        root_.config().mono_follow = true;
        set_features(PipelineFeaturesCpp{});
        reset();
    }

    void reset() {
        stereo_.reset();
        estimator_.reset();
        root_.reset();
        body_.reset();
        calib_.reset();
        rescue_.reset();
        appearance_.reset();
        wrist_flow_.reset();
        energy_meter_.reset();
        limb_scaler_.reset();
        person_lock_.reset();
        identity_.reset();
        mask_refiner_.reset();
        limb_depth_.reset();
        conf_hold_.reset();
        completed_.fill(false);
        has_last_ts_ = false;
        last_ts_s_ = 0.0;
        pending_dt_s_ = 0.0;
        waited_s_ = 0.0;
        energy_raw_ = energy_norm_ = 0.0f;
        latency_ms_ = -1.0;
        own_ms_ = 0.0;
        pose_interval_ms_ = 0.0;
    }

    /// The known dancer is back after a while: what was learned about the body stays, the motion before the gap does not.
    void welcome_back() {
        forget_motion(0.0);
        body_.note_absence();
        person_lock_.reset();
        identity_.reset();
        appearance_.reset();
        energy_meter_.reset();
        mask_refiner_.reset();
        has_last_ts_ = false;
        waited_s_ = 0.0;
        latency_ms_ = -1.0;
        pose_interval_ms_ = 0.0;
    }

    const StereoMatcherCpp& stereo() const { return stereo_; }
    const ArticulationEnergyMeterCpp& energy_meter() const { return energy_meter_; }
    const UnifiedSkeletonEstimatorCpp& estimator() const { return estimator_; }
    const LimbDepthFusionCpp& limb_depth() const { return limb_depth_; }
    const DancerIdentityGateCpp& identity() const { return identity_; }
    const InertialCoastingFilterCpp& person_lock() const { return person_lock_; }
    /* True when the last process() took the detection for another person (the locked dancer was coasted). */
    bool identity_rejected() const { return identity_rejected_; }
    const ConfidenceHoldCpp& confidence_hold() const { return conf_hold_; }

    const RootTrackerCpp& root_tracker() const { return root_; }
    const BodyModelCpp& body_model() const { return body_; }
    const SkeletonCalibrationCpp& calibration() const { return calib_; }
    const WristFlowTrackerCpp& wrist_flow() const { return wrist_flow_; }

    /* Kept across reset(). */
    void set_features(const PipelineFeaturesCpp& on) {
        features_ = on;
        estimator_.set_arm_guards_enabled(on.arm_guards);
        estimator_.set_cross_trajectory_enabled(on.cross_trajectory);
        estimator_.set_arm_hold_limit_enabled(on.arm_hold_limit);
        calib_.set_height_scale_enabled(on.height_scale);
        calib_.set_depth_gain_enabled(on.depth_gain);
        calib_.set_pitch_leveling_enabled(on.pitch_leveling);
        calib_.set_leg_depth_enabled(on.leg_depth);
    }
    const PipelineFeaturesCpp& features() const { return features_; }

    /*
     * Age of the camera frame when process() is called (ms), for the latency prediction. Smoothed here like
     * Python's `_update_pipeline_latency`. Never called = no prediction.
     */
    void set_pipeline_latency_ms(double ms) {
        if (!std::isfinite(ms)) return;
        ms = std::clamp(ms, 0.0, 60.0);
        latency_ms_ = latency_ms_ < 0.0 ? ms : 0.85 * latency_ms_ + 0.15 * ms;
    }

    /* This body overlaps another dancer: longer coasting (InertialCoastingFilterCpp). */
    void set_coast_crowded(bool on) { person_lock_.set_crowded(on); }

    /* Body id stamped on every slot this pipeline outputs (owned by the orchestrator, kept across resets). */
    void set_body_id(uint32_t id) { person_lock_.set_body_id(id); }
    /// Images the bodies of one frame share; the owner calls invalidate() on every frame. nullptr = its own.
    void set_wrist_luma_cache(WristLumaCacheCpp* cache) { wrist_luma_ = cache; }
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
    void set_root_sway_enabled(bool on) { root_.config().root_sway_enabled = on; }
    /// Milliseconds spent refining the mask in the last process() (part of its total).
    double mask_ms() const { return mask_ms_; }
    void set_identity_lock_enabled(bool on) { identity_enabled_ = on; if (!on) identity_.reset(); }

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
        mask_ms_ = 0.0;
        const auto t_start = std::chrono::steady_clock::now();
        double dt = 1.0 / 60.0;
        double dt_raw = dt;
        if (has_last_ts_ && std::isfinite(timestamp_s) && timestamp_s > last_ts_s_) {
            dt_raw = timestamp_s - last_ts_s_;
            dt = std::clamp(dt_raw, 0.004, 0.25);
        }
        has_last_ts_ = true;
        last_ts_s_ = std::isfinite(timestamp_s) ? timestamp_s : last_ts_s_;
        if (dt_raw > kVideoHoleS) {   // no video for a while: the body was lost even if no frame said so
            person_lock_.reset();
            forget_motion(dt_raw);
        }
        // Seconds since the last pose this body got a run for: `dt`, plus the frames on which it waited for its turn
        const double dt_seen = waited_s_ > 0.0 ? std::clamp(dt + waited_s_, 0.004, 0.25) : dt;
        waited_s_ = 0.0;

        // 0. Dancer identity gate (Python DancerIdentityLock.validate_candidate): an impostor / background jump is
        //    treated as "no person this frame", so the locked dancer is coasted instead of blended into it.
        identity_rejected_ = false;
        if (slot.tracked && identity_enabled_ && !is_synthetic_video) {
            TorsoSignatureYuv cand_sig{};
            if (right_yuy2 && width >= 16u && height >= 16u) {
                cand_sig = TorsoSignatureYuv::extract_from_yuy2(right_yuy2, width, height, slot);
            }
            const int rejected = identity_.rejected_streak();
            if (!identity_.validate(slot, cand_sig, dt_seen)) {
                slot.tracked = 0u;
                identity_rejected_ = true;
            } else if (rejected > 0 && identity_.rejected_streak() == 0 && identity_.stable_frames() == 1) {
                body_.note_absence();    // the lock gave up on the known dancer: this may be another one
            }
        }

        if (!slot.tracked) {
            // The filters do not advance without a detection: the next one gets the whole elapsed time
            pending_dt_s_ += dt_raw;
            // Attempt inertial coasting across micro-dropouts (450 ms, 650 ms while overlapping another dancer)
            if (person_lock_.coast(dt_seen, slot, mask_320x240)) {
                auto snap = energy_meter_.decay_no_body(dt);
                slot.energy_raw  = static_cast<float>(snap.mean_rad_s);
                slot.energy_norm = static_cast<float>(std::clamp(snap.energy_factor, 0.0, 1.0));
                energy_raw_ = slot.energy_raw;
                energy_norm_ = slot.energy_norm;
                refine_mask(slot, mask_320x240, mask_pid);
                conf_hold_.apply(slot, dt_seen, nullptr, /*coasting=*/true);
                keep_completed_inferred(slot);
            } else {
                forget_motion(dt_raw);
                energy_meter_.decay_no_body(dt);
                refine_mask(slot, mask_320x240, mask_pid);
            }
            return;
        }

        // Seconds since this body's last detection (the published-state stages use dt_seen: they ran while it coasted)
        const double dt_det_raw = dt_raw + pending_dt_s_;
        const double dt_det = std::clamp(dt_det_raw, 0.004, 0.25);
        pending_dt_s_ = 0.0;

        // Network confidence of this frame, before any floor: what the confidence hold judges a loss on
        std::array<float, ConfidenceHoldCpp::kJoints> observed_conf{};
        for (int i = 0; i < lm::COUNT; ++i) observed_conf[static_cast<size_t>(i)] = slot.landmarks[i].visibility;

        // 1. Real Dual-OV9713 Stereo Triangulation directly from L+R YUY2 luma
        std::array<std::array<float, 3>, lm::COUNT> lm_xyc{};
        for (int i = 0; i < lm::COUNT; ++i) {
            lm_xyc[i] = { slot.landmarks[i].x, slot.landmarks[i].y, slot.landmarks[i].visibility };
        }

        StereoFrameResult st_res{};
        const bool has_pair = !is_synthetic_video && left_yuy2 && right_yuy2 && width >= 64u && height >= 48u;
        if (has_pair) {
            st_res = stereo_.triangulate_yuy2(left_yuy2, right_yuy2, width, height, lm_xyc, timestamp_s);
            if (features_.stereo_rescue) {
                rescue_.remember_clean_patches(right_yuy2, width, height, lm_xyc, st_res, timestamp_s);
                const double body_z = ArmStereoRescueCpp::player_depth(
                    st_res, lm_xyc, root_.room_depth().has_depth() ? root_.room_depth().depth_m() : 0.0);
                rescue_.rescue_yuy2(left_yuy2, right_yuy2, width, height, lm_xyc, body_z,
                                    stereo_.vertical_offset_px(), timestamp_s, st_res);
            }
        }

        // 2. Room position of the hips, from the raw 2D landmarks and the stereo depth of the torso. Synthetic video
        //    has no camera geometry: its slots keep the position they came with.
        RootNormPose norm{};
        BodyModelCpp::Norm33 norm2{};
        std::array<Vec3, lm::COUNT> raw_world{};
        for (int i = 0; i < lm::COUNT; ++i) {
            const auto& l = slot.landmarks[i];
            norm[static_cast<size_t>(i)] = { l.x, l.y, l.visibility, l.presence };
            norm2[static_cast<size_t>(i)] = { l.x, l.y };
            raw_world[static_cast<size_t>(i)] = { slot.world_landmarks[i].x, slot.world_landmarks[i].y,
                                                  slot.world_landmarks[i].z };
        }
        if (!is_synthetic_video) {
            const double depth_m = std::isfinite(slot.depth_m) ? static_cast<double>(slot.depth_m) : 2.0;
            // The size-based depth starts from the backend's estimate instead of an assumed distance
            if (!root_.has_apparent_size()) root_.config().baseline_z_m = std::clamp(depth_m, 1.20, 4.50);
            root_.update(norm, raw_world, has_pair ? &st_res : nullptr, width, height, stereo_.baseline_m(),
                         last_ts_s_, dt_det_raw);
        }

        // 3. Pack 33 world landmarks (hip-centred BlazePose metric space), complete hidden legs, anchor the hands
        std::array<Joint3D, lm::COUNT> world{};
        for (int i = 0; i < lm::COUNT; ++i) {
            world[i].pos = raw_world[static_cast<size_t>(i)];
            world[i].conf = slot.landmarks[i].visibility;
        }
        const double learned_scale = calib_.published_scale();
        std::array<bool, lm::COUNT> completed{};
        bool hips_seen = true;
        if (features_.body_model) hips_seen = complete_legs(world, learned_scale, dt_det_raw, completed);
        hand_anchor_.apply_blazepose_33(
            world, features_.body_model ? body_.hand_length(BodyModelCpp::LEFT, learned_scale) : -1.0);

        // 4. Body scale and depth, then the stereo arm bias in real metres, then camera pitch and head depth
        const double old_scale = calib_.is_calibrated() ? calib_.published_scale() : -1.0;
        calib_.observe_blazepose_33(world, lm_xyc, st_res, hips_seen);
        if (old_scale > 0.0 && calib_.published_scale() != old_scale) {
            body_.rescale_bones(calib_.published_scale() / old_scale);
        }
        calib_.scale_and_gain_33(world);
        calib_.deepen_legs_33(world);
        std::array<double, lm::COUNT> depth_sigma{};
        depth_sigma.fill(0.0);
        const bool has_depth_sigma = limb_depth_.apply_blazepose_33(world, st_res, lm_xyc, width, dt_det, depth_sigma);
        calib_.level_and_damp_head_33(world);

        // 5. Learn the body from the measured joints, then correct the wrists with image evidence
        if (features_.body_model) {
            body_.observe(kinect_from_33(world), &norm2, dt_det);
            if (body_.dancer_switched()) {
                root_.on_dancer_switch();
                calib_.restart_height();
                appearance_.reset();
            }
        }
        bool flow_ran = false;
        if (features_.wrist_flow && !is_synthetic_video && right_yuy2) {
            const YuyViewCpp view(right_yuy2, width, height);
            if (view.valid()) {
                appearance_.observe(view, lm_xyc, WristFlowTrackerCpp::arm_joints_from_blazepose(world),
                                    features_.body_model && body_.just_locked_a_pose());
                wrist_flow_.refine_blazepose_33(view, lm_xyc, world, &appearance_, wrist_luma_);
                flow_ran = true;
            }
        }

        // 6. Left/right guards + 3-model IMM Kalman + latency prediction + body fit + rest depth + jitter radius
        if (features_.body_model) {
            double ref_z = 0.0;
            const bool has_ref = calib_.raw_torso_z(ref_z);
            auto wrist = [&](int j) {
                const auto& o = st_res.joints[static_cast<size_t>(j)];
                return BodyModelCpp::StereoWrist{ o.valid, o.z_m, static_cast<double>(lm_xyc[j][2]) * o.ncc };
            };
            stereo_sign_ = BodyModelCpp::stereo_arm_z_sign(wrist(lm::LEFT_WRIST), wrist(lm::RIGHT_WRIST), has_ref, ref_z);
        }
        const UnifiedSkeletonEstimatorCpp::BodyFitFn fit_fn =
            [this](std::array<Vec3, lm::COUNT>& p, const std::array<Vec3, lm::COUNT>& var,
                   const std::array<double, lm::COUNT>& hidden) { fit_learned_body(p, var, hidden); };
        if (!estimator_.ready()) estimator_.age_reacquire(dt_det_raw);   // nobody called process() meanwhile
        world = estimator_.apply_3d(world, dt_det, has_depth_sigma ? &depth_sigma : nullptr,
                                    prediction_horizon_s(dt_det_raw), features_.body_model ? &fit_fn : nullptr);

        // 7. Energy shaping (identity at 1.0)
        limb_scaler_.apply_blazepose_33(world, dt_det, energy_scale_, energy_z_scale_, energy_deadzone_rad_,
                                        energy_fast_keep_);

        // Smooth 2D+Z display landmarks (One-Euro + soft jitter deadzone)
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
        // A joint that changed side in 3D changes side in the picture and in the network confidence too
        std::array<std::array<float, 5>, lm::COUNT> seen{};
        for (int i = 0; i < lm::COUNT; ++i) {
            const bool finite2d = std::isfinite(lm5[i][0]) && std::isfinite(lm5[i][1]);
            seen[i][3] = finite2d ? observed_conf[static_cast<size_t>(i)] : 0.0f;
        }
        if (flow_ran) { wrist_flow_.mirror_unswap_2d(lm5); wrist_flow_.mirror_unswap_2d(seen); }
        if (features_.arm_guards && estimator_.arm_guards().last().any_swap()) {
            const auto& source = estimator_.arm_guards().last().source;
            carry_sides(lm5, source);
            carry_sides(seen, source);
        }
        for (int i = 0; i < lm::COUNT; ++i) observed_conf[static_cast<size_t>(i)] = seen[i][3];
        estimator_.smooth_normalized_2d(lm5, dt_det, width, height);

        // Slot position: the anchor (2 shoulders + 2 hips) of the pose that is published
        if (!is_synthetic_video) {
            const Vec3 anchor = root_.anchor_from_hip(world);
            slot.center_x_m = static_cast<float>(anchor.x);
            slot.center_y_m = static_cast<float>(anchor.y);
            slot.depth_m    = static_cast<float>(anchor.z);
            slot.depth_source = root_.output().stereo_used ? LPSCAM_DEPTH_STEREO : LPSCAM_DEPTH_MONOCULAR;
        }

        // Write filtered 3D + 2D landmarks back to slot
        for (int i = 0; i < lm::COUNT; ++i) {
            slot.world_landmarks[i].x = static_cast<float>(world[i].pos.x);
            slot.world_landmarks[i].y = static_cast<float>(world[i].pos.y);
            slot.world_landmarks[i].z = static_cast<float>(world[i].pos.z);
            slot.landmarks[i].x = lm5[i][0];
            slot.landmarks[i].y = lm5[i][1];
            slot.landmarks[i].z = lm5[i][2];
            // Completed hips / legs keep the network's confidence for the mask, the coasting and the tracker
            slot.landmarks[i].visibility = completed[i] ? observed_conf[static_cast<size_t>(i)] : world[i].conf;
        }

        // 9. Refine 320x240 silhouette mask (morphological close/open + fallback)
        refine_mask(slot, mask_320x240, mask_pid);

        // 8. Update PersonLock (inertial velocity history, re-entry LERP, YUY2 torso appearance signature)
        person_lock_.record_valid(slot, mask_320x240, right_yuy2, width, height, dt_seen);

        // 10. Published confidence hold (after every consumer of the raw value, coasting history included)
        conf_hold_.apply(slot, dt_seen, &observed_conf);
        for (int i = 0; i < lm::COUNT; ++i) completed_[static_cast<size_t>(i)] = completed[i];
        keep_completed_inferred(slot);

        // 11. Energy meter, on the confidences a game gets: it counts Tracked joints, so a dip that the hold covers
        // costs nothing and a completed leg adds nothing
        for (int i = 0; i < lm::COUNT; ++i) world[i].conf = slot.landmarks[i].visibility;
        const auto energy = energy_meter_.update_blazepose_33(world, dt_det);
        slot.energy_raw  = static_cast<float>(energy.mean_rad_s);
        slot.energy_norm = static_cast<float>(std::clamp(energy.energy_factor, 0.0, 1.0));
        energy_raw_ = slot.energy_raw;
        energy_norm_ = slot.energy_norm;

        const double own = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        own_ms_ = 0.9 * own_ms_ + 0.1 * (std::min)(20.0, own);
    }

    /*
     * A frame on which this body gets no landmark run on purpose: 3 or 4 dancers share the runs that fit into a frame
     * (Python handle_missing(is_staggered_hold=True)). `slot` and the mask get the pose projected to now, published like
     * a real one; the filters stand still and the next detection gets the whole elapsed time. False when there is
     * nothing to project (no pose yet, or the body is coasting): call process() with an untracked slot, as after a miss.
     */
    bool hold(double timestamp_s, LPSCamBodySlot& slot, uint8_t* mask_320x240) {
        if (!has_last_ts_ || !std::isfinite(timestamp_s) || !(timestamp_s > last_ts_s_)) return false;
        const double dt = timestamp_s - last_ts_s_;
        if (dt > kVideoHoleS || !person_lock_.peek(waited_s_ + dt, slot, mask_320x240)) return false;
        last_ts_s_ = timestamp_s;
        pending_dt_s_ += dt;
        waited_s_ += dt;
        identity_rejected_ = false;
        mask_ms_ = 0.0;
        slot.energy_raw = energy_raw_;
        slot.energy_norm = energy_norm_;
        for (int i = 0; i < lm::COUNT; ++i) slot.landmarks[i].visibility = conf_hold_.held(i);
        keep_completed_inferred(slot);
        return true;
    }

private:
    // Kinect v2 joint -> BlazePose landmark; -1 = midpoint / not a landmark (SpineBase, SpineMid, Neck, SpineShoulder)
    static constexpr std::array<int, 25> kLmOfKinect = {
        -1, -1, -1, lm::NOSE,
        lm::LEFT_SHOULDER, lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_INDEX,
        lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_INDEX,
        lm::LEFT_HIP, lm::LEFT_KNEE, lm::LEFT_ANKLE, lm::LEFT_FOOT_INDEX,
        lm::RIGHT_HIP, lm::RIGHT_KNEE, lm::RIGHT_ANKLE, lm::RIGHT_FOOT_INDEX,
        -1, lm::LEFT_PINKY, lm::LEFT_THUMB, lm::RIGHT_PINKY, lm::RIGHT_THUMB
    };

    static constexpr float kCompletedConf = 0.25f;   // between LPSCAM_KINECT_INFERRED_MIN_CONF and _TRACKED_MIN_CONF
    static constexpr double kVideoHoleS = 1.0;       // no frame for this long = a loss
    bool identity_rejected_ = false;                 // the last detection was somebody else

    /// Python reset_transient: what was learned about this dancer (body, scale, pitch, arm depth bias, colours, room
    /// depth) survives, only the motion state goes.
    void forget_motion(double dt_raw) {
        estimator_.age_reacquire(dt_raw);
        estimator_.reset_transient();
        root_.reset_transient(last_ts_s_);
        body_.reset_transient();
        wrist_flow_.reset();
        limb_scaler_.reset();
        pending_dt_s_ = 0.0;
        conf_hold_.reset();
        completed_.fill(false);
    }

    /// A completed joint has a position but nobody saw it: Inferred, never Tracked because of the completion. Also on
    /// the coasted frames after it, or the legs would blink between Inferred and NotTracked.
    void keep_completed_inferred(LPSCamBodySlot& slot) const {
        for (int i = 0; i < lm::COUNT; ++i) {
            if (completed_[static_cast<size_t>(i)]) slot.landmarks[i].visibility = (std::max)(slot.landmarks[i].visibility, kCompletedConf);
        }
    }

    WristLumaCacheCpp* wrist_luma_ = nullptr;
    std::array<bool, lm::COUNT> completed_{};   // hips / legs the body model filled in on the last detected frame

    /* Moves per-landmark data along with the guards' left/right swaps (source = Kinect joint each one came from). */
    static void carry_sides(std::array<std::array<float, 5>, lm::COUNT>& v, const std::array<int, 25>& source) {
        const auto in = v;
        for (int j = 4; j < 20; ++j) {
            const int from = source[static_cast<size_t>(j)];
            if (from == j || from < 4 || from >= 20) continue;
            const int a = kLmOfKinect[static_cast<size_t>(j)], b = kLmOfKinect[static_cast<size_t>(from)];
            v[a] = in[b];
            if (j == 7 || j == 11) {   // the hand carries pinky and thumb
                v[a - 2] = in[b - 2];
                v[a + 2] = in[b + 2];
            } else if (j == 15 || j == 19) {   // the foot carries the heel
                v[a - 2] = in[b - 2];
            }
        }
    }

    static Vec3 mid33(const std::array<Joint3D, lm::COUNT>& w, int a, int b) { return (w[a].pos + w[b].pos) * 0.5; }

    /* 33 landmarks -> Kinect-25 in the Python frame (X mirrored). */
    static BodyModelCpp::Skeleton kinect_from_33(const std::array<Joint3D, lm::COUNT>& w) {
        BodyModelCpp::Skeleton k{};
        for (size_t j = 0; j < k.size(); ++j) {
            const int l = kLmOfKinect[j];
            if (l >= 0) k[j] = { -w[l].pos.x, w[l].pos.y, w[l].pos.z, static_cast<double>(w[l].conf) };
        }
        const Vec3 hip = mid33(w, lm::LEFT_HIP, lm::RIGHT_HIP);
        const Vec3 sh = mid33(w, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER);
        const Vec3 mid = lerp(hip, sh, 0.52);
        // Python `_build_raw_skeleton`: head = mean of the ear centre and the nose, confidences averaged alike
        const Vec3 head = mid33(w, lm::LEFT_EAR, lm::RIGHT_EAR) * 0.5 + w[lm::NOSE].pos * 0.5;
        const double c_head = 0.25 * (static_cast<double>(w[lm::LEFT_EAR].conf) + w[lm::RIGHT_EAR].conf) + 0.5 * w[lm::NOSE].conf;
        const double c_hip = 0.5 * (static_cast<double>(w[lm::LEFT_HIP].conf) + w[lm::RIGHT_HIP].conf);
        const double c_sh = 0.5 * (static_cast<double>(w[lm::LEFT_SHOULDER].conf) + w[lm::RIGHT_SHOULDER].conf);
        k[0]  = { -hip.x, hip.y, hip.z, c_hip };
        k[1]  = { -mid.x, mid.y, mid.z, c_hip + (c_sh - c_hip) * 0.52 };
        k[2]  = { -sh.x, sh.y, sh.z, c_sh };   // Neck: not read by BodyModelCpp
        k[3]  = { -head.x, head.y, head.z, c_head };
        k[20] = { -sh.x, sh.y, sh.z, c_sh };
        return k;
    }

    /*
     * Hidden hips / legs are completed from the learned body; the skeleton stays hip-centred. Marks the landmarks it
     * wrote and returns whether the hips were seen.
     */
    bool complete_legs(std::array<Joint3D, lm::COUNT>& world, double scale, double dt,
                       std::array<bool, lm::COUNT>& completed) {
        BodyModelCpp::Skeleton k = kinect_from_33(world);
        const BodyModelCpp::Skeleton before = k;
        BodyModelCpp::LegContext ctx;
        ctx.calibrated = calib_.is_calibrated();
        ctx.full_body_tier = calib_.tier() == SkeletonCalibrationCpp::Tier::FullBody;
        ctx.scale = scale;
        ctx.dt = dt;
        const auto res = body_.complete_legs(k, ctx);
        if (res.hips_visible && res.legs_visible()) return true;
        const Vec3 ank_before[2] = { world[lm::LEFT_ANKLE].pos, world[lm::RIGHT_ANKLE].pos };
        for (size_t j = 12; j <= 19; ++j) {
            if (k[j] == before[j]) continue;
            world[kLmOfKinect[j]].pos = { -k[j][0], k[j][1], k[j][2] };
            world[kLmOfKinect[j]].conf = static_cast<float>(k[j][3]);
            completed[kLmOfKinect[j]] = true;
        }
        const int heels[2] = { lm::LEFT_HEEL, lm::RIGHT_HEEL };
        const int ankles[2] = { lm::LEFT_ANKLE, lm::RIGHT_ANKLE };
        const bool seen[2] = { res.left_visible, res.right_visible };
        for (int s = 0; s < 2; ++s) {
            if (seen[s]) continue;
            world[heels[s]].pos += world[ankles[s]].pos - ank_before[s];
            world[heels[s]].conf = world[ankles[s]].conf;
            completed[heels[s]] = true;
        }
        if (!res.hips_visible) {
            const Vec3 hip = mid33(world, lm::LEFT_HIP, lm::RIGHT_HIP);
            for (auto& j : world) j.pos -= hip;
        }
        return res.hips_visible;
    }

    /* Learned-body step of the estimator's body fit: frontal punch depth, then the learned bone lengths. */
    void fit_learned_body(std::array<Vec3, lm::COUNT>& p, const std::array<Vec3, lm::COUNT>& var,
                          const std::array<double, lm::COUNT>& hidden) const {
        BodyModelCpp::Points pts{}, spread{};
        BodyModelCpp::Scalars hid{};
        for (size_t j = 0; j < pts.size(); ++j) {
            const int l = kLmOfKinect[j];
            if (l < 0) continue;
            pts[j] = { -p[l].x, p[l].y, p[l].z };
            spread[j] = { var[l].x, var[l].y, var[l].z };
            hid[j] = hidden[l];
        }
        const BodyModelCpp::Points before = pts;
        body_.fit(pts, spread, hid, &stereo_sign_);
        for (size_t j = 5; j <= 19; ++j) {
            if (kLmOfKinect[j] < 0 || pts[j] == before[j]) continue;
            const Vec3 v{ -pts[j][0], pts[j][1], pts[j][2] };
            if (std::isfinite(v.norm_sq())) p[kLmOfKinect[j]] = v;
        }
    }

    /*
     * How far ahead of the capture the pose is published (Python `_estimated_end_to_end_latency_ms`): frame age +
     * this pipeline's own work + half a pose interval until the game reads + half a frame of exposure.
     */
    double prediction_horizon_s(double dt) {
        if (dt >= 0.004 && dt <= 0.10) {
            const double ms = dt * 1000.0;
            pose_interval_ms_ = pose_interval_ms_ > 0.0 ? 0.9 * pose_interval_ms_ + 0.1 * ms : ms;
        }
        if (!features_.latency_lead || latency_ms_ < 0.0) return 0.0;
        return (latency_ms_ + own_ms_ + (std::min)(33.4, pose_interval_ms_)) / 1000.0;
    }

    StereoMatcherCpp            stereo_;
    HandAnchorFilterCpp         hand_anchor_;
    UnifiedSkeletonEstimatorCpp estimator_;
    RootTrackerCpp              root_;
    BodyModelCpp                body_;
    SkeletonCalibrationCpp      calib_;
    ArmStereoRescueCpp          rescue_;
    BodyAppearanceSignatureCpp  appearance_;
    WristFlowTrackerCpp         wrist_flow_;
    PipelineFeaturesCpp         features_;
    BodyModelCpp::StereoArmSign stereo_sign_{};
    ArticulationEnergyMeterCpp  energy_meter_;
    LimbEnergyScalerCpp         limb_scaler_;
    InertialCoastingFilterCpp   person_lock_;
    DancerIdentityGateCpp       identity_;
    void refine_mask(const LPSCamBodySlot& slot, uint8_t* mask, uint8_t pid) {
        const auto t0 = std::chrono::steady_clock::now();
        mask_refiner_.refine(slot, mask, pid);
        mask_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    double                      mask_ms_ = 0.0;
    double                      waited_s_ = 0.0;      // hold(): frames without a run since the last process()
    float                       energy_raw_ = 0.0f;   // last published energy, repeated while the body waits
    float                       energy_norm_ = 0.0f;
    SilhouetteMaskRefinerCpp    mask_refiner_;
    LimbDepthFusionCpp          limb_depth_;
    ConfidenceHoldCpp           conf_hold_;

    bool   has_last_ts_ = false;
    double last_ts_s_ = 0.0;
    double pending_dt_s_ = 0.0;      // time without a detection, given to the next one
    double latency_ms_ = -1.0;       // smoothed frame age (< 0: unknown, no prediction)
    double own_ms_ = 0.0;
    double pose_interval_ms_ = 0.0;

    bool   identity_enabled_ = true;
    double energy_scale_ = 1.0;
    double energy_z_scale_ = 1.0;
    double energy_deadzone_rad_ = 0.0;
    double energy_fast_keep_ = 0.4;
};

} // namespace skalitz
