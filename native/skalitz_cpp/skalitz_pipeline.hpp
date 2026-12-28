/*
 * Skalitz C++20 Engine — Unified Real-Time Tracking Pipeline Facade
 *
 * Runs inside LPSCamService.exe immediately after BlazePose ONNX inference (< 0.5 ms):
 *   1. StereoMatcherCpp: Dual-OV9713 sparse ZNCC triangulation directly from L+R YUY2
 *   2. HandAnchorFilterCpp: Forearm extrapolation + elbow flexion anatomical guards
 *   3. UnifiedSkeletonEstimatorCpp: 3-model IMM Kalman (still/dancing/explosive) + 2D smoother
 *   4. RootSwayFilterCpp + ArticulationEnergyMeterCpp: 8-articulation Just Sweat / scoring energy
 *   5. InertialCoastingFilterCpp: Velocity-damped dropout bridging + YUY2 torso ID signature
 *   6. SilhouetteMaskRefinerCpp: 3x3 morph close/open + anatomical fallback + temporal hysteresis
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
#include "person_lock.hpp"
#include "silhouette_mask.hpp"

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
        mask_refiner_.reset();
        has_last_ts_ = false;
        last_ts_s_ = 0.0;
        smooth_depth_m_ = 2.0;
        has_smooth_depth_ = false;
    }

    const StereoMatcherCpp& stereo() const { return stereo_; }
    const ArticulationEnergyMeterCpp& energy_meter() const { return energy_meter_; }

    /*
     * Processes one BlazePose detection frame + stereo YUY2 pair in place.
     * Updates `slot` (smoothed 3D world landmarks, smoothed 2D landmarks, real stereo
     * depth & center, 8-articulation energy, inertial coasting) and refines `mask_320x240`.
     */
    void process(
        const uint8_t* left_yuy2,
        const uint8_t* right_yuy2,
        uint32_t width,
        uint32_t height,
        double timestamp_s,
        LPSCamBodySlot& slot,
        uint8_t* mask_320x240,
        bool is_synthetic_video = false
    ) {
        double dt = 1.0 / 60.0;
        if (has_last_ts_ && timestamp_s > last_ts_s_) {
            dt = std::clamp(timestamp_s - last_ts_s_, 0.004, 0.25);
        }
        has_last_ts_ = true;
        last_ts_s_ = timestamp_s;

        if (!slot.tracked) {
            // Attempt inertial coasting across micro-dropouts (250ms edge / 650ms in-frame / 900ms floor)
            if (person_lock_.coast(dt, slot, mask_320x240)) {
                auto snap = energy_meter_.decay_no_body(dt);
                slot.energy_raw  = static_cast<float>(snap.mean_rad_s);
                slot.energy_norm = static_cast<float>(std::clamp(snap.energy_factor, 0.0, 1.0));
                mask_refiner_.refine(slot, mask_320x240, static_cast<uint8_t>(slot.body_id ? slot.body_id : 1u));
            } else {
                estimator_.reset();
                root_sway_.reset();
                has_smooth_depth_ = false;
                energy_meter_.decay_no_body(dt);
                mask_refiner_.refine(slot, mask_320x240, 1u);
            }
            return;
        }

        // 1. Real Dual-OV9713 Stereo Triangulation directly from L+R YUY2 luma
        std::array<std::array<float, 3>, lm::COUNT> lm_xyc{};
        for (int i = 0; i < lm::COUNT; ++i) {
            lm_xyc[i] = { slot.landmarks[i].x, slot.landmarks[i].y, slot.landmarks[i].visibility };
        }

        StereoFrameResult st_res{};
        if (!is_synthetic_video && left_yuy2 && right_yuy2 && width >= 64u && height >= 48u) {
            st_res = stereo_.triangulate_yuy2(left_yuy2, right_yuy2, width, height, lm_xyc, timestamp_s);
        }

        // Fuse stereo torso depth or smooth monocular fallback
        double target_depth = static_cast<double>(slot.depth_m);
        if (st_res.has_stereo_depth) {
            target_depth = st_res.torso_depth_m;
            slot.depth_source = LPSCAM_DEPTH_STEREO;
            slot.center_x_m   = static_cast<float>(st_res.center_x_m);
            slot.center_y_m   = static_cast<float>(st_res.center_y_m);
        } else {
            slot.depth_source = LPSCAM_DEPTH_MONOCULAR;
        }
        if (!has_smooth_depth_) {
            smooth_depth_m_ = std::clamp(target_depth, 0.60, 5.0);
            has_smooth_depth_ = true;
        } else {
            const double alpha_d = 1.0 - std::exp(-dt / (st_res.has_stereo_depth ? 0.12 : 0.25));
            smooth_depth_m_ += alpha_d * (std::clamp(target_depth, 0.60, 5.0) - smooth_depth_m_);
        }
        slot.depth_m = static_cast<float>(smooth_depth_m_);

        // 2. Pack 33 world landmarks (in camera-metric space anchored at stereo/mono torso center)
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
            if (st_res.has_stereo_depth && st_res.joints[i].valid) {
                // Convert stereo absolute Z to hip-centered relative Z and feed stereo sigma into IMM
                const double rel_z = st_res.joints[i].z_m - st_res.torso_depth_m;
                if (std::fabs(rel_z) <= 1.2) {
                    world[i].pos.z = rel_z;
                    depth_sigma[i] = st_res.joints[i].sigma_z_m;
                }
            }
        }

        // 3. Hand Anchor & Forearm / Elbow Anatomical Guards
        hand_anchor_.apply_blazepose_33(world);

        // 4. Unified 3-Model IMM Kalman Estimator (still/dancing/explosive + noise + rest Z + jitter radius)
        world = estimator_.apply_3d(world, dt, st_res.has_stereo_depth ? &depth_sigma : nullptr);

        // 5. Speed-adaptive Root Sway Filter
        root_sway_.apply_rigid_shift(world, dt);

        // 6. 8-Articulation Just Sweat / Camera Scoring Energy Meter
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
        estimator_.smooth_normalized_2d(lm5, dt);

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
        const uint8_t pid = static_cast<uint8_t>(person_lock_.body_id() ? person_lock_.body_id() : 1u);
        mask_refiner_.refine(slot, mask_320x240, pid);

        // 9. Update PersonLock (inertial velocity history, re-entry LERP, YUY2 torso appearance signature)
        person_lock_.record_valid(slot, mask_320x240, right_yuy2, width, height, dt);
    }

private:
    StereoMatcherCpp            stereo_;
    HandAnchorFilterCpp         hand_anchor_;
    UnifiedSkeletonEstimatorCpp estimator_;
    RootSwayFilterCpp           root_sway_;
    ArticulationEnergyMeterCpp  energy_meter_;
    LimbEnergyScalerCpp         limb_scaler_;
    InertialCoastingFilterCpp   person_lock_;
    SilhouetteMaskRefinerCpp    mask_refiner_;

    bool   has_last_ts_ = false;
    double last_ts_s_ = 0.0;
    bool   has_smooth_depth_ = false;
    double smooth_depth_m_ = 2.0;
};

} // namespace skalitz
