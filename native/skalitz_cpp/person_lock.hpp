/*
 * Skalitz C++20 Engine — Inertial Coasting & Multi-Player Identity Lock (1P-4P)
 *
 * Direct C++20 port of `skalitz.vision.person_lock.InertialCoastingFilter` and of the
 * `DancerIdentityLock.validate_candidate` gate (spatial continuity + torso appearance), using a YUY2 torso
 * luma/chroma signature in place of the Python HSV histogram.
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
 * DancerIdentityGateCpp: port of `skalitz.vision.person_lock.DancerIdentityLock.validate_candidate`.
 *
 * Rejects a detection that jumps across the frame AND does not look like the locked dancer (or changes scale
 * drastically), or that jumps implausibly far in one tick. Rejected detections must be treated as "no person"
 * (the pipeline coasts the locked dancer instead). After more than 18 consecutive rejections the lock releases
 * and re-locks on the new candidate, as in Python.
 *
 * Appearance: the Python gate compares 12x8 HSV histograms with HISTCMP_CORREL against 0.35. Here the signature
 * is the YUY2 luma/chroma histogram and the score the Bhattacharyya coefficient (TorsoSignatureYuv::similarity),
 * whose scale differs, so the threshold is kColorThresh = 0.50 (unrelated shirts score ~0-0.3, the same shirt
 * ~0.8-1.0). With no signature on either side the colour term is 1.0 (no evidence), exactly like Python with
 * no frame.
 */
class DancerIdentityGateCpp {
public:
    static constexpr double kMaxJumpNorm      = 0.28;  // dancer_lock_max_jump_norm
    static constexpr double kColorThresh      = 0.50;  // Bhattacharyya analogue of dancer_lock_color_thresh 0.35
    static constexpr int    kReleaseStreak    = 18;
    static constexpr float  kSignatureAlpha   = 0.05f; // cv2.addWeighted(ref, 0.95, cand, 0.05)

    struct Features {
        bool ok = false;
        double cx = 0.5, cy = 0.5, sh_w = 0.22;
        double bbox[4] = { 0.0, 0.0, 1.0, 1.0 };
        bool floor = false;
    };

    DancerIdentityGateCpp() { reset(); }

    void reset() {
        locked_ = false;
        locked_cx_ = 0.5;
        locked_cy_ = 0.5;
        locked_sh_w_ = 0.22;
        ref_sig_ = TorsoSignatureYuv{};
        rejected_streak_ = 0;
        stable_frames_ = 0;
        locked_in_floor_ = false;
    }

    bool locked() const { return locked_; }
    int rejected_streak() const { return rejected_streak_; }
    double locked_cx() const { return locked_cx_; }
    const TorsoSignatureYuv& reference_signature() const { return ref_sig_; }

    /* Port of `_extract_torso_features` (without the histogram) + `_is_floor_posture_from_lms`. */
    static Features extract(const LPSCamBodySlot& slot) {
        Features f{};
        const auto& sl = slot.landmarks[lm::LEFT_SHOULDER];
        const auto& sr = slot.landmarks[lm::RIGHT_SHOULDER];
        const auto& hl = slot.landmarks[lm::LEFT_HIP];
        const auto& hr = slot.landmarks[lm::RIGHT_HIP];
        // NaN never passes a `<` rejection test, so require finite inputs explicitly: a NaN that got
        // into the lock state would make every later distance NaN and disable the gate.
        auto finite_lm = [](const auto& l) {
            return std::isfinite(l.x) && std::isfinite(l.y) && std::isfinite(l.visibility);
        };
        if (!finite_lm(sl) || !finite_lm(sr)) return f;
        if ((std::max)(sl.visibility, sr.visibility) < 0.18f) return f;
        const double sh_cx = 0.5 * (static_cast<double>(sl.x) + sr.x);
        const double sh_cy = 0.5 * (static_cast<double>(sl.y) + sr.y);
        const double sh_w = (std::max)(0.05, std::hypot(static_cast<double>(sr.x) - sl.x, static_cast<double>(sr.y) - sl.y));
        const bool hips_ok = finite_lm(hl) && finite_lm(hr) && (std::min)(hl.visibility, hr.visibility) >= 0.20f;
        double hip_cx = sh_cx, hip_cy = (std::min)(0.95, sh_cy + sh_w * 1.35);
        if (hips_ok) {
            hip_cx = 0.5 * (static_cast<double>(hl.x) + hr.x);
            hip_cy = 0.5 * (static_cast<double>(hl.y) + hr.y);
        }
        f.cx = 0.5 * (sh_cx + hip_cx);
        f.cy = 0.5 * (sh_cy + hip_cy);
        f.sh_w = sh_w;

        double x0 = (std::min)(sh_cx, hip_cx), x1 = (std::max)(sh_cx, hip_cx);
        double y0 = (std::min)(sh_cy, hip_cy), y1 = (std::max)(sh_cy, hip_cy);
        static constexpr int kBoxJoints[11] = {
            lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_ELBOW, lm::RIGHT_ELBOW, lm::LEFT_WRIST,
            lm::RIGHT_WRIST, lm::LEFT_HIP, lm::RIGHT_HIP, lm::LEFT_ANKLE, lm::RIGHT_ANKLE
        };
        for (int j : kBoxJoints) {
            const auto& l = slot.landmarks[j];
            if (l.visibility >= 0.20f && std::isfinite(l.x) && std::isfinite(l.y)) {
                x0 = (std::min)(x0, static_cast<double>(l.x)); x1 = (std::max)(x1, static_cast<double>(l.x));
                y0 = (std::min)(y0, static_cast<double>(l.y)); y1 = (std::max)(y1, static_cast<double>(l.y));
            }
        }
        f.bbox[0] = std::clamp(x0, 0.0, 1.0);
        f.bbox[1] = std::clamp(y0, 0.0, 1.0);
        f.bbox[2] = std::clamp(x1, 0.0, 1.0);
        f.bbox[3] = std::clamp(y1, 0.0, 1.0);

        const double bw = f.bbox[2] - f.bbox[0];
        const double bh = f.bbox[3] - f.bbox[1];
        f.floor = (f.cy >= 0.58 || bw > bh * 1.15);
        if (!f.floor && hips_ok && f.cy >= 0.45 && std::fabs(hip_cx - sh_cx) > std::fabs(hip_cy - sh_cy) * 1.15) {
            f.floor = true;
        }
        f.ok = std::isfinite(f.cx) && std::isfinite(f.cy) && std::isfinite(f.sh_w);
        return f;
    }

    /*
     * Returns true when the candidate belongs to the locked dancer (and updates the lock), false for an impostor /
     * background jump. `sig` may be invalid (no image): the colour term is then neutral.
     */
    bool validate(const LPSCamBodySlot& slot, const TorsoSignatureYuv& sig, double dt) {
        // Backstop: a non-finite lock state can never reject anyone again, so start over.
        if (locked_ && !(std::isfinite(locked_cx_) && std::isfinite(locked_cy_) && std::isfinite(locked_sh_w_))) {
            reset();
        }
        const Features f = extract(slot);
        if (!f.ok) return true;

        if (!locked_) {
            locked_cx_ = f.cx;
            locked_cy_ = f.cy;
            locked_sh_w_ = f.sh_w;
            ref_sig_ = sig;
            locked_ = true;
            rejected_streak_ = 0;
            stable_frames_ = 1;
            locked_in_floor_ = f.floor;
            return true;
        }

        const double dx = std::fabs(f.cx - locked_cx_);
        const double dy = std::fabs(f.cy - locked_cy_);
        const double dist = std::hypot(dx, dy * 0.38);
        double dt_scale = 1.0;
        if (std::isfinite(dt) && dt > 0.036) dt_scale = (std::min)(1.55, dt / 0.036);
        const double max_jump = kMaxJumpNorm * dt_scale * (1.0 + 0.06 * (std::min)(8, rejected_streak_));
        const double scale_ratio = (std::max)(f.sh_w, 1e-3) / (std::max)(locked_sh_w_, 1e-3);
        const double color_corr = (ref_sig_.valid && sig.valid) ? static_cast<double>(ref_sig_.similarity(sig)) : 1.0;

        const bool in_floor = f.floor || locked_in_floor_;
        bool impostor = false;
        if (in_floor) {
            const double floor_jump = max_jump * 1.45;
            if (dist > floor_jump && color_corr < kColorThresh * 0.70) impostor = true;
            else if (dist > floor_jump * 1.85) impostor = true;
        } else if (dist > max_jump) {
            if (color_corr < kColorThresh || scale_ratio > 2.2 || scale_ratio < 0.38) impostor = true;
            else if (dist > max_jump * 1.85) impostor = true;
        }

        if (impostor) {
            ++rejected_streak_;
            if (rejected_streak_ > kReleaseStreak) {
                reset();
                return validate(slot, sig, dt);
            }
            return false;
        }

        rejected_streak_ = 0;
        ++stable_frames_;
        constexpr double kAlphaPos = 0.65;
        locked_cx_ = (1.0 - kAlphaPos) * locked_cx_ + kAlphaPos * f.cx;
        locked_cy_ = (1.0 - kAlphaPos) * locked_cy_ + kAlphaPos * f.cy;
        if (!f.floor) locked_sh_w_ = 0.80 * locked_sh_w_ + 0.20 * f.sh_w;
        locked_in_floor_ = f.floor;
        if (sig.valid && !f.floor) {
            if (!ref_sig_.valid) {
                ref_sig_ = sig;
            } else if (dist < kMaxJumpNorm * 0.65) {
                // Only learn the signature when upright and steady (never from floor pixels or jumps)
                ref_sig_.ema_update(sig, kSignatureAlpha);
            }
        }
        return true;
    }

private:
    bool   locked_ = false;
    double locked_cx_ = 0.5;
    double locked_cy_ = 0.5;
    double locked_sh_w_ = 0.22;
    TorsoSignatureYuv ref_sig_{};
    int    rejected_streak_ = 0;
    int    stable_frames_ = 0;
    bool   locked_in_floor_ = false;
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
        // The body id belongs to the orchestrator (MultiBodyTracker assigns one per acquisition through
        // set_body_id): an expired coast or a pipeline reset must not hand the slot back id 1.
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
