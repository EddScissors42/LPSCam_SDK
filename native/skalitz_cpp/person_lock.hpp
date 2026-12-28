/*
 * Skalitz C++20 Engine — Inertial Coasting & Multi-Player Identity Lock (1P-4P)
 *
 * Direct C++20 port of `skalitz.vision.person_lock.InertialCoastingFilter` plus
 * YUY2 torso luma/chroma signature matching for anti-swap player slot assignment.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../include/lpscam.h"
#include "vec3.hpp"

namespace skalitz {

/* Translates a 320x240 indexed silhouette mask by (dx_px, dy_px) without heap allocations. */
inline void shift_mask_320x240(
    const uint8_t* src,
    uint8_t* dst,
    int dx_px,
    int dy_px
) {
    if (!src || !dst) return;
    if (dx_px == 0 && dy_px == 0) {
        if (src != dst) std::memcpy(dst, src, LPSCAM_MASK_BYTES);
        return;
    }
    constexpr int W = static_cast<int>(LPSCAM_MASK_WIDTH);
    constexpr int H = static_cast<int>(LPSCAM_MASK_HEIGHT);
    std::memset(dst, 0, LPSCAM_MASK_BYTES);
    if (std::abs(dx_px) >= W || std::abs(dy_px) >= H) return;

    const int src_x0 = (std::max)(0, -dx_px);
    const int src_x1 = (std::min)(W, W - dx_px);
    const int dst_x0 = (std::max)(0, dx_px);
    const int copy_w = src_x1 - src_x0;

    const int src_y0 = (std::max)(0, -dy_px);
    const int src_y1 = (std::min)(H, H - dy_px);
    const int dst_y0 = (std::max)(0, dy_px);

    for (int row = 0; row < (src_y1 - src_y0); ++row) {
        std::memcpy(
            dst + static_cast<size_t>(dst_y0 + row) * W + dst_x0,
            src + static_cast<size_t>(src_y0 + row) * W + src_x0,
            static_cast<size_t>(copy_w)
        );
    }
}

struct TorsoSignatureYuv {
    bool valid = false;
    std::array<float, 16> hist_y{};
    std::array<float, 8>  hist_u{};
    std::array<float, 8>  hist_v{};

    static TorsoSignatureYuv extract_from_yuy2(
        const uint8_t* yuy2,
        uint32_t w,
        uint32_t h,
        const LPSCamBodySlot& slot
    ) {
        TorsoSignatureYuv sig{};
        if (!yuy2 || !slot.tracked || w < 16u || h < 16u) return sig;

        // Sample inner torso box between shoulders (11,12) and hips (23,24)
        const float x0_n = (std::min)(slot.landmarks[lm::LEFT_SHOULDER].x, slot.landmarks[lm::RIGHT_SHOULDER].x);
        const float x1_n = (std::max)(slot.landmarks[lm::LEFT_SHOULDER].x, slot.landmarks[lm::RIGHT_SHOULDER].x);
        const float y0_n = 0.5f * (slot.landmarks[lm::LEFT_SHOULDER].y + slot.landmarks[lm::RIGHT_SHOULDER].y);
        const float y1_n = 0.5f * (slot.landmarks[lm::LEFT_HIP].y + slot.landmarks[lm::RIGHT_HIP].y);

        int x0 = std::clamp(static_cast<int>(x0_n * static_cast<float>(w)), 0, static_cast<int>(w) - 2);
        int x1 = std::clamp(static_cast<int>(x1_n * static_cast<float>(w)), x0 + 2, static_cast<int>(w));
        int y0 = std::clamp(static_cast<int>(y0_n * static_cast<float>(h)), 0, static_cast<int>(h) - 2);
        int y1 = std::clamp(static_cast<int>(y1_n * static_cast<float>(h)), y0 + 2, static_cast<int>(h));

        int count = 0;
        const int step_x = (std::max)(2, (x1 - x0) / 16) & ~1;
        const int step_y = (std::max)(1, (y1 - y0) / 16);
        for (int y = y0; y < y1; y += step_y) {
            const uint8_t* row = yuy2 + static_cast<size_t>(y) * w * 2u;
            for (int x = (x0 & ~1); x + 1 < x1; x += (std::max)(2, step_x)) {
                const uint8_t yv = row[static_cast<size_t>(x) * 2u + 0u];
                const uint8_t uv = row[static_cast<size_t>(x) * 2u + 1u];
                const uint8_t vv = row[static_cast<size_t>(x) * 2u + 3u];
                sig.hist_y[yv >> 4] += 1.0f;
                sig.hist_u[uv >> 5] += 1.0f;
                sig.hist_v[vv >> 5] += 1.0f;
                ++count;
            }
        }
        if (count < 8) return sig;
        const float inv = 1.0f / static_cast<float>(count);
        for (float& v : sig.hist_y) v *= inv;
        for (float& v : sig.hist_u) v *= inv;
        for (float& v : sig.hist_v) v *= inv;
        sig.valid = true;
        return sig;
    }

    /* Bhattacharyya similarity [0..1] combining luma (35%) and chroma U/V (65%). */
    float similarity(const TorsoSignatureYuv& o) const {
        if (!valid || !o.valid) return 0.5f;
        float by = 0.0f, bu = 0.0f, bv = 0.0f;
        for (size_t i = 0; i < 16u; ++i) by += std::sqrt(hist_y[i] * o.hist_y[i]);
        for (size_t i = 0; i < 8u; ++i) {
            bu += std::sqrt(hist_u[i] * o.hist_u[i]);
            bv += std::sqrt(hist_v[i] * o.hist_v[i]);
        }
        return std::clamp(0.35f * by + 0.325f * bu + 0.325f * bv, 0.0f, 1.0f);
    }

    void ema_update(const TorsoSignatureYuv& obs, float alpha = 0.08f) {
        if (!obs.valid) return;
        if (!valid) { *this = obs; return; }
        for (size_t i = 0; i < 16u; ++i) hist_y[i] += alpha * (obs.hist_y[i] - hist_y[i]);
        for (size_t i = 0; i < 8u; ++i) {
            hist_u[i] += alpha * (obs.hist_u[i] - hist_u[i]);
            hist_v[i] += alpha * (obs.hist_v[i] - hist_v[i]);
        }
    }
};

/*
 * InertialCoastingFilterCpp: exact port of skalitz.vision.person_lock.InertialCoastingFilter.
 * Bridges brief dropouts (250 ms edge / 650 ms in-frame / 900 ms floor crouch) using
 * velocity-damped dead-reckoning + 3-frame LERP re-entry recovery.
 */
class InertialCoastingFilterCpp {
public:
    static constexpr double kRefDt          = 1.0 / 60.0;
    static constexpr double kEdgeCoastMs    = 250.0;
    static constexpr double kInframeCoastMs = 650.0;
    static constexpr double kFloorCoastMs   = 900.0;
    static constexpr double kInframeMargin  = 0.12;
    static constexpr double kBaseDamping    = 0.80;
    static constexpr double kMaxSpeed3DMps  = 3.5;
    static constexpr double kMaxSpeed2DNorm = 2.4; // normalized screen units / sec
    static constexpr int    kReentryFrames  = 3;

    InertialCoastingFilterCpp() { reset(); }

    void reset() {
        has_last_ = false;
        coasting_active_ = false;
        coasting_frames_ = 0;
        coasting_elapsed_s_ = 0.0;
        reentry_remaining_ = 0;
        dropout_inframe_ = false;
        dropout_on_floor_ = false;
        vel_world_.fill({ 0.0, 0.0, 0.0 });
        vel_norm_.fill({ 0.0, 0.0, 0.0 });
        vel_center_ = { 0.0, 0.0, 0.0 };
        last_mask_valid_ = false;
        torso_sig_.valid = false;
        stable_body_id_ = 1u;
    }

    bool is_coasting() const { return coasting_active_; }
    uint32_t body_id() const { return stable_body_id_; }
    void set_body_id(uint32_t id) { stable_body_id_ = id; }
    const TorsoSignatureYuv& signature() const { return torso_sig_; }

    void record_valid(
        LPSCamBodySlot& slot,
        const uint8_t* mask_320x240,
        const uint8_t* yuy2_opt,
        uint32_t src_w,
        uint32_t src_h,
        double dt_sec
    ) {
        dt_sec = std::clamp(dt_sec, 0.004, 0.10);
        slot.body_id = stable_body_id_;

        if (coasting_active_) {
            coasting_active_ = false;
            coasting_frames_ = 0;
            coasting_elapsed_s_ = 0.0;
            reentry_remaining_ = kReentryFrames;
        }

        // Smooth LERP re-entry blend when recovering from coasting
        if (reentry_remaining_ > 0 && has_last_) {
            const float alpha = 1.0f - (static_cast<float>(reentry_remaining_) / static_cast<float>(kReentryFrames + 1));
            for (int i = 0; i < lm::COUNT; ++i) {
                slot.landmarks[i].x = last_slot_.landmarks[i].x + alpha * (slot.landmarks[i].x - last_slot_.landmarks[i].x);
                slot.landmarks[i].y = last_slot_.landmarks[i].y + alpha * (slot.landmarks[i].y - last_slot_.landmarks[i].y);
                slot.landmarks[i].z = last_slot_.landmarks[i].z + alpha * (slot.landmarks[i].z - last_slot_.landmarks[i].z);
                slot.world_landmarks[i].x = last_slot_.world_landmarks[i].x + alpha * (slot.world_landmarks[i].x - last_slot_.world_landmarks[i].x);
                slot.world_landmarks[i].y = last_slot_.world_landmarks[i].y + alpha * (slot.world_landmarks[i].y - last_slot_.world_landmarks[i].y);
                slot.world_landmarks[i].z = last_slot_.world_landmarks[i].z + alpha * (slot.world_landmarks[i].z - last_slot_.world_landmarks[i].z);
            }
            slot.center_x_m = last_slot_.center_x_m + alpha * (slot.center_x_m - last_slot_.center_x_m);
            slot.center_y_m = last_slot_.center_y_m + alpha * (slot.center_y_m - last_slot_.center_y_m);
            slot.depth_m    = last_slot_.depth_m    + alpha * (slot.depth_m    - last_slot_.depth_m);
            --reentry_remaining_;
        }

        // Update EMA-damped 3D & normalized 2D velocities
        if (has_last_) {
            for (int i = 0; i < lm::COUNT; ++i) {
                Vec3 iv3{
                    (slot.world_landmarks[i].x - last_slot_.world_landmarks[i].x) / dt_sec,
                    (slot.world_landmarks[i].y - last_slot_.world_landmarks[i].y) / dt_sec,
                    (slot.world_landmarks[i].z - last_slot_.world_landmarks[i].z) / dt_sec
                };
                const double sp3 = iv3.norm();
                if (sp3 > kMaxSpeed3DMps && sp3 > 1e-6) iv3 *= (kMaxSpeed3DMps / sp3);
                vel_world_[i] = vel_world_[i] * 0.5 + iv3 * 0.5;

                Vec3 iv2{
                    (slot.landmarks[i].x - last_slot_.landmarks[i].x) / dt_sec,
                    (slot.landmarks[i].y - last_slot_.landmarks[i].y) / dt_sec,
                    (slot.landmarks[i].z - last_slot_.landmarks[i].z) / dt_sec
                };
                const double sp2 = std::hypot(iv2.x, iv2.y);
                if (sp2 > kMaxSpeed2DNorm && sp2 > 1e-6) {
                    const double s = kMaxSpeed2DNorm / sp2;
                    iv2.x *= s; iv2.y *= s;
                }
                vel_norm_[i] = vel_norm_[i] * 0.5 + iv2 * 0.5;
            }
            Vec3 ic{
                (slot.center_x_m - last_slot_.center_x_m) / dt_sec,
                (slot.center_y_m - last_slot_.center_y_m) / dt_sec,
                (slot.depth_m    - last_slot_.depth_m)    / dt_sec
            };
            const double spc = ic.norm();
            if (spc > kMaxSpeed3DMps && spc > 1e-6) ic *= (kMaxSpeed3DMps / spc);
            vel_center_ = vel_center_ * 0.5 + ic * 0.5;
        } else {
            vel_world_.fill({ 0.0, 0.0, 0.0 });
            vel_norm_.fill({ 0.0, 0.0, 0.0 });
            vel_center_ = { 0.0, 0.0, 0.0 };
        }

        if (yuy2_opt && src_w > 0 && src_h > 0) {
            auto sig = TorsoSignatureYuv::extract_from_yuy2(yuy2_opt, src_w, src_h, slot);
            torso_sig_.ema_update(sig, 0.08f);
        }

        last_slot_ = slot;
        if (mask_320x240) {
            std::memcpy(last_mask_.data(), mask_320x240, LPSCAM_MASK_BYTES);
            last_mask_valid_ = true;
        }
        has_last_ = true;
    }

    bool coast(
        double dt_sec,
        LPSCamBodySlot& out_slot,
        uint8_t* out_mask_320x240
    ) {
        if (!has_last_) return false;
        dt_sec = std::clamp(dt_sec, 0.004, 0.10);

        if (coasting_frames_ == 0) {
            const float sx = 0.25f * (
                last_slot_.landmarks[lm::LEFT_SHOULDER].x + last_slot_.landmarks[lm::RIGHT_SHOULDER].x +
                last_slot_.landmarks[lm::LEFT_HIP].x + last_slot_.landmarks[lm::RIGHT_HIP].x
            );
            const float sy = 0.25f * (
                last_slot_.landmarks[lm::LEFT_SHOULDER].y + last_slot_.landmarks[lm::RIGHT_SHOULDER].y +
                last_slot_.landmarks[lm::LEFT_HIP].y + last_slot_.landmarks[lm::RIGHT_HIP].y
            );
            dropout_inframe_  = (sx >= kInframeMargin && sx <= (1.0f - kInframeMargin) && sy > 0.0f && sy < 1.0f);
            dropout_on_floor_ = dropout_inframe_ && (sy >= 0.58f);
        }

        double max_ms = kEdgeCoastMs;
        if (dt_sec >= 0.035) max_ms = (std::max)(max_ms, 380.0);
        if (dropout_inframe_) max_ms = (std::max)(max_ms, kInframeCoastMs);
        if (dropout_on_floor_) max_ms = (std::max)(max_ms, kFloorCoastMs);

        coasting_elapsed_s_ += dt_sec;
        if (coasting_elapsed_s_ * 1000.0 > max_ms) {
            reset();
            return false;
        }

        coasting_active_ = true;
        ++coasting_frames_;
        const double damping = std::pow(kBaseDamping, (std::max)(0.5, dt_sec / kRefDt));
        const float conf_decay = (max_ms > 350.0) ? 0.96f : 0.94f;
        const float conf_floor = (max_ms > 350.0) ? 0.38f : 0.35f;

        out_slot = last_slot_;
        out_slot.tracked = 1u;
        out_slot.body_id = stable_body_id_;
        out_slot.presence_score = (std::max)(conf_floor, out_slot.presence_score * conf_decay);

        for (int i = 0; i < lm::COUNT; ++i) {
            const double eff_vy = (dropout_on_floor_ && vel_world_[i].y < 0.0) ? (vel_world_[i].y * 0.55) : vel_world_[i].y;
            out_slot.world_landmarks[i].x += static_cast<float>(vel_world_[i].x * dt_sec);
            out_slot.world_landmarks[i].y += static_cast<float>(eff_vy * dt_sec);
            out_slot.world_landmarks[i].z += static_cast<float>(vel_world_[i].z * dt_sec);
            vel_world_[i].x *= damping;
            vel_world_[i].y  = eff_vy * damping;
            vel_world_[i].z *= damping;

            out_slot.landmarks[i].x = std::clamp(out_slot.landmarks[i].x + static_cast<float>(vel_norm_[i].x * dt_sec), 0.0f, 1.0f);
            out_slot.landmarks[i].y = std::clamp(out_slot.landmarks[i].y + static_cast<float>(vel_norm_[i].y * dt_sec), 0.0f, 1.0f);
            out_slot.landmarks[i].z += static_cast<float>(vel_norm_[i].z * dt_sec);
            out_slot.landmarks[i].visibility = (std::max)(conf_floor, out_slot.landmarks[i].visibility * conf_decay);
            vel_norm_[i] *= damping;
        }

        out_slot.center_x_m += static_cast<float>(vel_center_.x * dt_sec);
        out_slot.center_y_m += static_cast<float>(vel_center_.y * dt_sec);
        out_slot.depth_m = std::clamp(out_slot.depth_m + static_cast<float>(vel_center_.z * dt_sec), 0.65f, 4.5f);
        vel_center_ *= damping;

        // Translate cached silhouette mask according to torso 2D velocity
        if (out_mask_320x240 && last_mask_valid_) {
            const double torso_vx = 0.5 * (vel_norm_[lm::LEFT_HIP].x + vel_norm_[lm::RIGHT_HIP].x);
            const double torso_vy = 0.5 * (vel_norm_[lm::LEFT_HIP].y + vel_norm_[lm::RIGHT_HIP].y);
            const int dx_px = static_cast<int>(std::lround(torso_vx * dt_sec * static_cast<double>(LPSCAM_MASK_WIDTH)));
            const int dy_px = static_cast<int>(std::lround(torso_vy * dt_sec * static_cast<double>(LPSCAM_MASK_HEIGHT)));
            std::array<uint8_t, LPSCAM_MASK_BYTES> shifted{};
            shift_mask_320x240(last_mask_.data(), shifted.data(), dx_px, dy_px);
            last_mask_ = shifted;
            std::memcpy(out_mask_320x240, last_mask_.data(), LPSCAM_MASK_BYTES);
        }

        last_slot_ = out_slot;
        return true;
    }

private:
    bool has_last_ = false;
    bool coasting_active_ = false;
    int  coasting_frames_ = 0;
    double coasting_elapsed_s_ = 0.0;
    int  reentry_remaining_ = 0;
    bool dropout_inframe_ = false;
    bool dropout_on_floor_ = false;
    uint32_t stable_body_id_ = 1u;

    LPSCamBodySlot last_slot_{};
    std::array<Vec3, lm::COUNT> vel_world_{};
    std::array<Vec3, lm::COUNT> vel_norm_{};
    Vec3 vel_center_{};
    bool last_mask_valid_ = false;
    std::array<uint8_t, LPSCAM_MASK_BYTES> last_mask_{};
    TorsoSignatureYuv torso_sig_{};
};

} // namespace skalitz
