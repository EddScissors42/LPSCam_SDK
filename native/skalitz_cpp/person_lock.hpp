/*
 * Skalitz C++20 Engine — Inertial Coasting & Multi-Player Identity Lock (1P-4P)
 *
 * Direct C++20 port of `skalitz.vision.person_lock.InertialCoastingFilter` and of the
 * `DancerIdentityLock.validate_candidate` gate (spatial continuity + torso appearance), using a YUY2 torso
 * luma/chroma signature in place of the Python HSV histogram. Also the multi-dancer identity memory and association
 * of `skalitz.vision.player_reid` (AppearanceSignatureCpp, IdentityProfileCpp, MultiPlayerAssociatorCpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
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
 * whose scale differs, so the threshold is kColorThresh = 0.70 (the same shirt scores ~0.8-1.0; two
 * different plain ones, black and white for example, up to 0.65, because 65 % of the score is colour). With no signature on either side the colour term is 1.0 (no evidence), exactly like Python with
 * no frame.
 */
class DancerIdentityGateCpp {
public:
    static constexpr double kMaxJumpNorm      = 0.28;  // dancer_lock_max_jump_norm
    static constexpr double kColorThresh      = 0.70;  // Bhattacharyya analogue of dancer_lock_color_thresh 0.35
    static constexpr double kFloorColorThresh = 0.35;  // on the floor the torso patch is a poor one: only a clear mismatch
    static constexpr int    kReleaseStreak    = 18;    // rejected frames...
    static constexpr double kReleaseS         = 0.60;  // ...and at least this long, so 60 fps does not halve the wait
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
        rejected_s_ = 0.0;
        stable_frames_ = 0;
        locked_in_floor_ = false;
    }

    bool locked() const { return locked_; }
    int rejected_streak() const { return rejected_streak_; }
    int stable_frames() const { return stable_frames_; }   // 1 = it has just locked on this dancer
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
            rejected_s_ = 0.0;
            stable_frames_ = 1;
            locked_in_floor_ = f.floor;
            return true;
        }

        const double dx = std::fabs(f.cx - locked_cx_);
        const double dy = std::fabs(f.cy - locked_cy_);
        const double dist = std::hypot(dx, dy * 0.38);
        double dt_scale = 1.0;
        if (std::isfinite(dt) && dt > 0.036) dt_scale = (std::min)(1.55, dt / 0.036);
        const double first_jump = kMaxJumpNorm * dt_scale;
        const double max_jump = first_jump * (1.0 + 0.06 * (std::min)(8, rejected_streak_));
        const double scale_ratio = (std::max)(f.sh_w, 1e-3) / (std::max)(locked_sh_w_, 1e-3);
        const double color_corr = (ref_sig_.valid && sig.valid) ? static_cast<double>(ref_sig_.similarity(sig)) : 1.0;

        const bool in_floor = f.floor || locked_in_floor_;
        bool impostor = false;
        if (in_floor) {
            const double floor_jump = max_jump * 1.45;
            if (dist > floor_jump && color_corr < kFloorColorThresh) impostor = true;
            else if (dist > floor_jump * 1.85) impostor = true;
        } else if (dist > max_jump) {
            if (color_corr < kColorThresh || scale_ratio > 2.2 || scale_ratio < 0.38) impostor = true;
            else if (dist > max_jump * 1.85) impostor = true;
        } else if (dist > first_jump && color_corr < kColorThresh) {
            impostor = true;  // the wider radius is for the dancer who leapt, not for somebody in another shirt
        }

        if (impostor) {
            ++rejected_streak_;
            rejected_s_ += (std::isfinite(dt) && dt > 0.0) ? dt : 1.0 / 30.0;
            if (rejected_streak_ > kReleaseStreak && rejected_s_ >= kReleaseS) {
                reset();
                return validate(slot, sig, dt);
            }
            return false;
        }

        rejected_streak_ = 0;
        rejected_s_ = 0.0;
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
    double rejected_s_ = 0.0;
    int    stable_frames_ = 0;
    bool   locked_in_floor_ = false;
};

/*
 * InertialCoastingFilterCpp: port of skalitz.vision.person_lock.InertialCoastingFilter as the PS4 Camera session
 * runs it. Python keeps max_players = 4 there, so PlayerSlotState.handle_missing always passes the multi-player
 * overrides, even with one dancer: 450 ms with damping 0.70, or 650 ms with 0.65 while the dancer overlaps another
 * one (set_crowded). The 250 / 650 / 900 ms single-player defaults are never used by that camera.
 *
 * Python coasts absolute room-space joints. The slot carries hip-centred world landmarks plus a body centre, so the
 * filter works on world + centre (33 landmarks and the centre itself as a 34th point) and splits them again on
 * output: speed cap, floor damping and the 0.8-4.5 m depth clamp then act on what Python applies them to, root
 * included. The 2D points work in pixels of the source image (33 landmarks + the Spine, which decides "inside the
 * picture", "on the floor" and the mask shift), without Python's rounding to whole pixels (its display list is
 * integer; here the published landmarks would jitter by it).
 */
class InertialCoastingFilterCpp {
public:
    static constexpr double kRefDt          = 1.0 / 60.0;
    static constexpr double kCoastMs        = 450.0;   // handle_missing(is_two_player=True)
    static constexpr double kDamping        = 0.70;
    static constexpr double kCrowdedCoastMs = 650.0;   // handle_missing(is_crowded=True)
    static constexpr double kCrowdedDamping = 0.65;
    static constexpr double kHoldMs         = 650.0;   // handle_missing(is_staggered_hold=True), see peek()
    static constexpr double kInframeMargin  = 0.12;
    static constexpr double kFloorY         = 0.58;    // last real Spine at or below this: dropout on the floor
    static constexpr double kFloorPointY    = 0.60;    // 2D points below this fall with 0.55 of their speed
    static constexpr double kFloorDamping   = 0.55;
    static constexpr double kMaxSpeed3DMps  = 3.5;
    static constexpr double kMaxSpeed2DPx   = 1800.0;  // source pixels / sec
    static constexpr double kMinZ           = 0.8;
    static constexpr double kMaxZ           = 4.5;
    static constexpr float  kConfDecay      = 0.96f;   // both budgets are above 350 ms
    static constexpr float  kConfFloor      = 0.38f;
    static constexpr int    kReentryFrames  = 3;
    static constexpr int    kCentre         = lm::COUNT;   // extra 3D point: the body centre
    static constexpr int    kSpine          = lm::COUNT;   // extra 2D point: Kinect joint 1
    static constexpr int    kPoints         = lm::COUNT + 1;

    InertialCoastingFilterCpp() { reset(); }

    void reset() {
        has_last_ = false;
        coasting_active_ = false;
        coasting_frames_ = 0;
        coasting_elapsed_s_ = 0.0;
        reentry_remaining_ = 0;
        dropout_on_floor_ = false;
        pos3_.fill({ 0.0, 0.0, 0.0 });
        vel3_.fill({ 0.0, 0.0, 0.0 });
        pos2_.fill({ 0.0, 0.0, 0.0 });
        vel2_.fill({ 0.0, 0.0, 0.0 });
        last_mask_valid_ = false;
        torso_sig_.valid = false;
        // The body id belongs to the orchestrator (MultiBodyTracker assigns one per acquisition through
        // set_body_id): an expired coast or a pipeline reset must not hand the slot back id 1.
    }

    bool is_coasting() const { return coasting_active_; }
    uint32_t body_id() const { return stable_body_id_; }
    void set_body_id(uint32_t id) { stable_body_id_ = id; }
    const TorsoSignatureYuv& signature() const { return torso_sig_; }

    /* Overlap with another dancer, set by the orchestrator before every frame (kept across reset()). */
    void set_crowded(bool on) { crowded_ = on; }
    bool crowded() const { return crowded_; }

    void record_valid(
        LPSCamBodySlot& slot,
        const uint8_t* mask_320x240,
        const uint8_t* yuy2_opt,
        uint32_t src_w,
        uint32_t src_h,
        double dt_sec
    ) {
        dt_sec = clamp_dt(dt_sec);
        slot.body_id = stable_body_id_;
        if (src_w > 0u && src_h > 0u) {
            if (has_last_ && (src_w != frame_w_ || src_h != frame_h_)) {   // stream mode change: rescale the pixels
                for (int i = 0; i < kPoints; ++i) {
                    pos2_[i].x *= static_cast<double>(src_w) / frame_w_;
                    vel2_[i].x *= static_cast<double>(src_w) / frame_w_;
                    pos2_[i].y *= static_cast<double>(src_h) / frame_h_;
                    vel2_[i].y *= static_cast<double>(src_h) / frame_h_;
                }
            }
            frame_w_ = src_w;
            frame_h_ = src_h;
        }

        if (coasting_active_) {
            coasting_active_ = false;
            coasting_frames_ = 0;
            coasting_elapsed_s_ = 0.0;
            reentry_remaining_ = kReentryFrames;
        }

        Points p3, p2;
        load(slot, p3, p2);

        // Smooth LERP re-entry blend when recovering from coasting
        if (reentry_remaining_ > 0 && has_last_) {
            const double alpha = 1.0 - reentry_remaining_ / static_cast<double>(kReentryFrames + 1);
            for (int i = 0; i < kPoints; ++i) {
                p3[i] = pos3_[i] + (p3[i] - pos3_[i]) * alpha;
                p2[i] = pos2_[i] + (p2[i] - pos2_[i]) * alpha;
            }
            store(slot, p3, p2);
            --reentry_remaining_;
        }

        // EMA-damped 3D and 2D velocities
        if (has_last_) {
            for (int i = 0; i < kPoints; ++i) {
                Vec3 iv3 = (p3[i] - pos3_[i]) / dt_sec;
                const double sp3 = iv3.norm();
                if (sp3 > kMaxSpeed3DMps && sp3 > 1e-6) iv3 *= (kMaxSpeed3DMps / sp3);
                vel3_[i] = vel3_[i] * 0.5 + iv3 * 0.5;

                Vec3 iv2 = (p2[i] - pos2_[i]) / dt_sec;
                const double sp2 = std::hypot(iv2.x, iv2.y);
                if (sp2 > kMaxSpeed2DPx && sp2 > 1e-6) {
                    iv2.x *= kMaxSpeed2DPx / sp2;
                    iv2.y *= kMaxSpeed2DPx / sp2;
                }
                vel2_[i] = vel2_[i] * 0.5 + iv2 * 0.5;
            }
        } else {
            vel3_.fill({ 0.0, 0.0, 0.0 });
            vel2_.fill({ 0.0, 0.0, 0.0 });
        }

        if (yuy2_opt && src_w > 0 && src_h > 0) {
            auto sig = TorsoSignatureYuv::extract_from_yuy2(yuy2_opt, src_w, src_h, slot);
            torso_sig_.ema_update(sig, 0.08f);
        }

        pos3_ = p3;
        pos2_ = p2;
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
        dt_sec = clamp_dt(dt_sec);
        const double fh = frame_h_;

        if (coasting_frames_ == 0) dropout_on_floor_ = on_floor();   // judged once, from the last real detection

        coasting_elapsed_s_ += dt_sec;
        if (coasting_elapsed_s_ * 1000.0 > (crowded_ ? kCrowdedCoastMs : kCoastMs)) {
            reset();
            return false;
        }

        coasting_active_ = true;
        ++coasting_frames_;
        const double damping = std::pow(crowded_ ? kCrowdedDamping : kDamping, (std::max)(0.5, dt_sec / kRefDt));

        for (int i = 0; i < kPoints; ++i) {
            Vec3& p = pos3_[i];
            Vec3& v = vel3_[i];
            // Dropping onto the floor: extra damping downwards (-Y) so coasting never pushes the body through it
            if (dropout_on_floor_ && v.y < 0.0) v.y *= kFloorDamping;
            p.x += v.x * dt_sec;
            p.y += v.y * dt_sec;
            p.z = std::clamp(p.z + v.z * dt_sec, kMinZ, kMaxZ);
            v *= damping;
        }
        const Vec3 spine0 = pos2_[kSpine];
        const double x_cap = max_x_px(), y_cap = max_y_px();
        for (int i = 0; i < kPoints; ++i) {
            Vec3& p = pos2_[i];
            Vec3& v = vel2_[i];
            if (p.y >= kFloorPointY * fh && v.y > 0.0) v.y *= kFloorDamping;
            p.x = std::clamp(p.x + v.x * dt_sec, 0.0, x_cap);
            p.y = std::clamp(p.y + v.y * dt_sec, 0.0, y_cap);
            p.z += v.z * dt_sec;
            v *= damping;
        }

        out_slot = last_slot_;
        out_slot.tracked = 1u;
        out_slot.body_id = stable_body_id_;
        out_slot.presence_score = (std::max)(kConfFloor, out_slot.presence_score * kConfDecay);
        for (int i = 0; i < lm::COUNT; ++i) {
            out_slot.landmarks[i].visibility = (std::max)(kConfFloor, out_slot.landmarks[i].visibility * kConfDecay);
        }
        store(out_slot, pos3_, pos2_);

        // The cached silhouette follows the Spine
        if (out_mask_320x240 && last_mask_valid_) {
            shift_mask(pos2_[kSpine] - spine0, out_mask_320x240);
            std::memcpy(last_mask_.data(), out_mask_320x240, LPSCAM_MASK_BYTES);
        }

        last_slot_ = out_slot;
        return true;
    }

    /*
     * Where the body is `since_s` after its last real pose, for a frame on which it was not looked at on purpose: 3 or 4
     * dancers share the landmark runs (Python peek(), the 3P/4P checkerboard). It is no dropout, so nothing changes in
     * here: no confidence is lost and the next real pose is not blended in. False without a real pose to start from,
     * while coasting and after kHoldMs.
     */
    bool peek(double since_s, LPSCamBodySlot& out_slot, uint8_t* out_mask_320x240) const {
        if (!has_last_ || coasting_active_ || !(since_s >= 0.0) || since_s * 1000.0 > kHoldMs) return false;
        since_s = (std::min)(since_s, 0.10);   // a late frame must not throw the arms away (Python _resolve_dt)
        const double x_cap = max_x_px(), y_cap = max_y_px();
        const bool floor = on_floor();
        Points p3 = pos3_, p2 = pos2_;
        for (int i = 0; i < kPoints; ++i) {
            const Vec3& v3 = vel3_[i];
            p3[i].x += v3.x * since_s;
            p3[i].y += v3.y * (floor && v3.y < 0.0 ? kFloorDamping : 1.0) * since_s;
            p3[i].z = std::clamp(p3[i].z + v3.z * since_s, kMinZ, kMaxZ);
            const Vec3& v2 = vel2_[i];
            const double down = p2[i].y >= kFloorPointY * frame_h_ && v2.y > 0.0 ? kFloorDamping : 1.0;
            p2[i].x = std::clamp(p2[i].x + v2.x * since_s, 0.0, x_cap);
            p2[i].y = std::clamp(p2[i].y + v2.y * down * since_s, 0.0, y_cap);
            p2[i].z += v2.z * since_s;
        }
        out_slot = last_slot_;
        out_slot.tracked = 1u;
        out_slot.body_id = stable_body_id_;
        store(out_slot, p3, p2);
        if (out_mask_320x240 && last_mask_valid_) shift_mask(p2[kSpine] - pos2_[kSpine], out_mask_320x240);
        return true;
    }

private:
    using Points = std::array<Vec3, kPoints>;

    static double clamp_dt(double dt) { return std::isfinite(dt) ? std::clamp(dt, 0.004, 0.10) : kRefDt; }

    static double finite_or(double v, double fallback) { return std::isfinite(v) ? v : fallback; }

    double max_x_px() const { return (std::max)(0.0, static_cast<double>(frame_w_) - 1.0); }
    double max_y_px() const { return (std::max)(0.0, static_cast<double>(frame_h_) - (frame_h_ >= 8u ? 4.0 : 1.0)); }

    /// The last real Spine is inside the picture and low: the dancer is on the floor.
    bool on_floor() const {
        const Vec3& sp = pos2_[kSpine];
        const double fw = frame_w_, fh = frame_h_;
        return sp.x >= kInframeMargin * fw && sp.x <= (1.0 - kInframeMargin) * fw && sp.y > 0.0 && sp.y < fh &&
               sp.y >= kFloorY * fh;
    }

    /// The last silhouette moved by `d` source pixels.
    void shift_mask(const Vec3& d, uint8_t* out) const {
        shift_mask_320x240(last_mask_.data(), out,
                           static_cast<int>(std::nearbyint(d.x * (LPSCAM_MASK_WIDTH / static_cast<double>(frame_w_)))),
                           static_cast<int>(std::nearbyint(d.y * (LPSCAM_MASK_HEIGHT / static_cast<double>(frame_h_)))));
    }

    /* Slot -> absolute 3D points and source-pixel 2D points. A non-finite value keeps the last good one. */
    void load(const LPSCamBodySlot& s, Points& p3, Points& p2) const {
        const Vec3& c0 = pos3_[kCentre];
        const Vec3 c{ finite_or(s.center_x_m, c0.x), finite_or(s.center_y_m, c0.y), finite_or(s.depth_m, has_last_ ? c0.z : 2.0) };
        const double fw = frame_w_, fh = frame_h_;
        for (int i = 0; i < lm::COUNT; ++i) {
            const auto& w = s.world_landmarks[i];
            const auto& l = s.landmarks[i];
            p3[i] = { finite_or(c.x + w.x, pos3_[i].x), finite_or(c.y + w.y, pos3_[i].y),
                      finite_or(c.z + w.z, has_last_ ? pos3_[i].z : c.z) };
            p2[i] = { finite_or(l.x * fw, pos2_[i].x), finite_or(l.y * fh, pos2_[i].y), finite_or(l.z, pos2_[i].z) };
        }
        p3[kCentre] = c;
        // extract_joints_2d: Spine = 0.48 hip centre + 0.52 shoulder centre
        p2[kSpine] = (p2[lm::LEFT_HIP] + p2[lm::RIGHT_HIP]) * (0.5 * 0.48) +
                     (p2[lm::LEFT_SHOULDER] + p2[lm::RIGHT_SHOULDER]) * (0.5 * 0.52);
    }

    void store(LPSCamBodySlot& s, const Points& p3, const Points& p2) const {
        const Vec3& c = p3[kCentre];
        for (int i = 0; i < lm::COUNT; ++i) {
            s.world_landmarks[i].x = static_cast<float>(p3[i].x - c.x);
            s.world_landmarks[i].y = static_cast<float>(p3[i].y - c.y);
            s.world_landmarks[i].z = static_cast<float>(p3[i].z - c.z);
            s.landmarks[i].x = static_cast<float>(p2[i].x / frame_w_);
            s.landmarks[i].y = static_cast<float>(p2[i].y / frame_h_);
            s.landmarks[i].z = static_cast<float>(p2[i].z);
        }
        s.center_x_m = static_cast<float>(c.x);
        s.center_y_m = static_cast<float>(c.y);
        s.depth_m = static_cast<float>(c.z);
    }

    bool     has_last_ = false;
    bool     coasting_active_ = false;
    bool     crowded_ = false;
    int      coasting_frames_ = 0;
    double   coasting_elapsed_s_ = 0.0;
    int      reentry_remaining_ = 0;
    bool     dropout_on_floor_ = false;
    uint32_t stable_body_id_ = 1u;
    uint32_t frame_w_ = 1280u;   // PS4 Camera frame until record_valid() learns the source size
    uint32_t frame_h_ = 800u;

    LPSCamBodySlot last_slot_{};
    Points pos3_{}, vel3_{};     // absolute metres (x right, y up, z away), kCentre = body centre
    Points pos2_{}, vel2_{};     // source pixels (z: landmark z, normalized), kSpine = Kinect Spine
    bool last_mask_valid_ = false;
    std::array<uint8_t, LPSCAM_MASK_BYTES> last_mask_{};
    TorsoSignatureYuv torso_sig_{};
};

// ============================================================================
// Long-term identity (skalitz/vision/player_reid.py): appearance signature, per-slot memory, association
// ============================================================================

/*
 * AppearanceSignature: shirt Hue-Sat 16x8 + Value 8, trousers Hue-Sat 12x6 + Value 8, all L1-normalized, plus body
 * proportions. Built straight from YUY2 with the integer arithmetic of cv2.cvtColor (YUV2BGR_YUY2, then BGR2HSV), so
 * the similarity has Python's scale and its thresholds (audit margin 0.10, look-alike limit 0.85) mean the same.
 */
struct AppearanceSignatureCpp {
    bool has_torso = false;
    bool has_lower = false;
    std::array<float, 128> torso_hs{};
    std::array<float, 8>   torso_v{};
    std::array<float, 72>  lower_hs{};
    std::array<float, 8>   lower_v{};
    double torso_aspect = 1.35;
    double sh_w = 0.20;
    double body_height = 0.60;
    double contrast_ratio = 1.0;
};

namespace reid_detail {

/* cv2.compareHist(HISTCMP_CORREL) mapped to [0, 1] (_compare_hist_01). */
template <size_t N>
inline double hist_similarity(const std::array<float, N>& a, const std::array<float, N>& b) {
    double s1 = 0.0, s2 = 0.0, s11 = 0.0, s12 = 0.0, s22 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double x = a[i], y = b[i];
        s1 += x; s2 += y; s11 += x * x; s12 += x * y; s22 += y * y;
    }
    const double scale = 1.0 / static_cast<double>(N);
    const double num = s12 - s1 * s2 * scale;
    const double den2 = (s11 - s1 * s1 * scale) * (s22 - s2 * s2 * scale);
    const double corr = std::fabs(den2) > 2.220446049250313e-16 ? num / std::sqrt(den2) : 1.0;
    return std::clamp((corr + 1.0) * 0.5, 0.0, 1.0);
}

/* Hue-Sat / Value histograms of a pixel box; returns the mean Value. */
template <size_t NHS>
inline double hsv_histograms(const uint8_t* yuy2, uint32_t w, int x0, int y0, int x1, int y1, int h_bins, int s_bins,
                             std::array<float, NHS>& hs, std::array<float, 8>& vh) {
    static const auto kTables = [] {
        std::array<std::array<int, 256>, 2> t{};   // cv2 sdiv_table / hdiv_table180
        for (int i = 1; i < 256; ++i) {
            t[0][static_cast<size_t>(i)] = static_cast<int>(std::nearbyint((255 << 12) / static_cast<double>(i)));
            t[1][static_cast<size_t>(i)] = static_cast<int>(std::nearbyint((180 << 12) / (6.0 * i)));
        }
        return t;
    }();
    std::array<uint32_t, NHS> n_hs{};
    std::array<uint32_t, 8> n_v{};
    uint64_t sum_v = 0;
    const auto sat = [](int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); };
    for (int y = y0; y < y1; ++y) {
        const uint8_t* row = yuy2 + static_cast<size_t>(y) * w * 2u;
        for (int x = x0; x < x1; ++x) {
            const uint8_t* q = row + static_cast<size_t>(x & ~1) * 2u;
            const int yy = (std::max)(0, static_cast<int>(row[static_cast<size_t>(x) * 2u]) - 16) * 1220542 + (1 << 19);
            const int u = static_cast<int>(q[1]) - 128, v = static_cast<int>(q[3]) - 128;
            const int b = sat((yy + 2116026 * u) >> 20);
            const int g = sat((yy - 852492 * v - 409993 * u) >> 20);
            const int r = sat((yy + 1673527 * v) >> 20);
            const int mx = (std::max)({ b, g, r }), d = mx - (std::min)({ b, g, r });
            const int s = (d * kTables[0][static_cast<size_t>(mx)] + 2048) >> 12;
            int h = mx == r ? g - b : (mx == g ? b - r + 2 * d : r - g + 4 * d);
            h = (h * kTables[1][static_cast<size_t>(d)] + 2048) >> 12;
            if (h < 0) h += 180;
            sum_v += static_cast<uint64_t>(mx);
            ++n_v[static_cast<size_t>(mx >> 5)];
            if (h < 180) ++n_hs[static_cast<size_t>((h * h_bins / 180) * s_bins + ((s * s_bins) >> 8))];
        }
    }
    const double total = static_cast<double>(x1 - x0) * (y1 - y0);
    for (size_t i = 0; i < NHS; ++i) hs[i] = static_cast<float>(n_hs[i] / total);
    for (size_t i = 0; i < 8u; ++i) vh[i] = static_cast<float>(n_v[i] / total);
    return static_cast<double>(sum_v) / total;
}

template <size_t N>
inline void blend(std::array<float, N>& dst, const std::array<float, N>& src, double alpha) {
    for (size_t i = 0; i < N; ++i) dst[i] = static_cast<float>(dst[i] * (1.0 - alpha) + src[i] * alpha);
}

} // namespace reid_detail

/* compute_signature_similarity: weighted similarity in [0, 1]. */
inline double signature_similarity(const AppearanceSignatureCpp& a, const AppearanceSignatureCpp& b) {
    double total = 0.0, score = 0.0;
    if (a.has_torso && b.has_torso) {
        score += 0.35 * reid_detail::hist_similarity(a.torso_hs, b.torso_hs) +
                 0.20 * reid_detail::hist_similarity(a.torso_v, b.torso_v);
        total += 0.55;
    }
    if (a.has_lower && b.has_lower) {
        score += 0.15 * reid_detail::hist_similarity(a.lower_hs, b.lower_hs) +
                 0.10 * reid_detail::hist_similarity(a.lower_v, b.lower_v);
        total += 0.25;
    }
    if (a.contrast_ratio > 0.05 && b.contrast_ratio > 0.05) {
        const double r = a.contrast_ratio / b.contrast_ratio;
        score += 0.10 * std::exp(-std::fabs(std::log(std::clamp(r, 0.2, 5.0))) * 1.8);
        total += 0.10;
    }
    if (a.body_height > 0.10 && b.body_height > 0.10) {
        const double r = a.body_height / b.body_height;
        score += 0.10 * std::exp(-std::fabs(std::log(std::clamp(r, 0.3, 3.0))) * 2.2);
        total += 0.10;
    }
    return total <= 1e-5 ? 0.5 : std::clamp(score / total, 0.0, 1.0);
}

/* compute_bbox_iou on normalized boxes (x0, y0, x1, y1). */
inline double identity_bbox_iou(const std::array<double, 4>& a, const std::array<double, 4>& b) {
    const double iw = (std::max)(0.0, (std::min)(a[2], b[2]) - (std::max)(a[0], b[0]));
    const double ih = (std::max)(0.0, (std::min)(a[3], b[3]) - (std::max)(a[1], b[1]));
    const double inter = iw * ih;
    if (!(inter > 0.0)) return 0.0;
    const double a1 = (std::max)(1e-5, (a[2] - a[0]) * (a[3] - a[1]));
    const double a2 = (std::max)(1e-5, (b[2] - b[0]) * (b[3] - b[1]));
    return inter / (a1 + a2 - inter);
}

/* extract_detection_features: torso centre, shoulder width, body box and appearance of one raw detection. */
struct DetectionFeaturesCpp {
    bool   ok = false;
    double cx = 0.5, cy = 0.5, sh_w = 0.20;
    std::array<double, 4> bbox{ 0.0, 0.0, 1.0, 1.0 };
    AppearanceSignatureCpp sig{};

    /* `slot` = the backend's landmarks (raw visibility); `yuy2` may be null (proportions only). */
    static DetectionFeaturesCpp extract(const LPSCamBodySlot& slot, const uint8_t* yuy2, uint32_t w, uint32_t h) {
        DetectionFeaturesCpp f{};
        const auto& L = slot.landmarks;
        const auto& sl = L[lm::LEFT_SHOULDER];
        const auto& sr = L[lm::RIGHT_SHOULDER];
        const auto& hl = L[lm::LEFT_HIP];
        const auto& hr = L[lm::RIGHT_HIP];
        const auto fin = [](const auto& l) { return std::isfinite(l.x) && std::isfinite(l.y); };
        if (!fin(sl) || !fin(sr) || !((std::max)(sl.visibility, sr.visibility) >= 0.18)) return f;

        const double scx = (static_cast<double>(sl.x) + sr.x) * 0.5, scy = (static_cast<double>(sl.y) + sr.y) * 0.5;
        const double shw = (std::max)(0.05, std::hypot(static_cast<double>(sr.x) - sl.x, static_cast<double>(sr.y) - sl.y));
        const double hip_vis = (fin(hl) && fin(hr)) ? static_cast<double>((std::min)(hl.visibility, hr.visibility)) : 0.0;
        double hcx = scx, hcy = (std::min)(0.95, scy + shw * 1.35);
        if (hip_vis >= 0.20) {
            hcx = (static_cast<double>(hl.x) + hr.x) * 0.5;
            hcy = (static_cast<double>(hl.y) + hr.y) * 0.5;
        }
        f.cx = 0.5 * (scx + hcx);
        f.cy = 0.5 * (scy + hcy);
        f.sh_w = shw;
        const double torso_h = (std::max)(0.05, std::fabs(hcy - scy));

        double x0 = (std::min)(scx, hcx), x1 = (std::max)(scx, hcx), y0 = (std::min)(scy, hcy), y1 = (std::max)(scy, hcy);
        static constexpr int kBox[11] = {
            lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_ELBOW, lm::RIGHT_ELBOW, lm::LEFT_WRIST,
            lm::RIGHT_WRIST, lm::LEFT_HIP, lm::RIGHT_HIP, lm::LEFT_ANKLE, lm::RIGHT_ANKLE
        };
        for (int j : kBox) {
            if (!(L[j].visibility >= 0.20) || !fin(L[j])) continue;
            x0 = (std::min)(x0, static_cast<double>(L[j].x)); x1 = (std::max)(x1, static_cast<double>(L[j].x));
            y0 = (std::min)(y0, static_cast<double>(L[j].y)); y1 = (std::max)(y1, static_cast<double>(L[j].y));
        }
        f.bbox = { std::clamp(x0, 0.0, 1.0), std::clamp(y0, 0.0, 1.0), std::clamp(x1, 0.0, 1.0), std::clamp(y1, 0.0, 1.0) };

        f.sig.sh_w = shw;
        f.sig.torso_aspect = std::clamp(torso_h / (std::max)(0.04, shw), 0.5, 3.0);
        f.sig.body_height = (std::max)(0.20, f.bbox[3] - f.bbox[1]);
        if (yuy2 && w >= 16u && h >= 16u) {
            const auto px = [](double v, uint32_t n) {
                return static_cast<int>(std::nearbyint(std::clamp(v, 0.0, 1.0) * (static_cast<double>(n) - 1.0)));
            };
            double torso_v = 128.0, lower_v = 128.0;
            const double pad_x = (std::max)(0.03, shw * 0.32), pad_y = (std::max)(0.04, torso_h * 0.35);
            const int tx0 = px(f.cx - pad_x, w), tx1 = px(f.cx + pad_x, w), ty0 = px(f.cy - pad_y, h), ty1 = px(f.cy + pad_y, h);
            if (tx1 - tx0 >= 6 && ty1 - ty0 >= 6) {
                torso_v = reid_detail::hsv_histograms(yuy2, w, tx0, ty0, tx1, ty1, 16, 8, f.sig.torso_hs, f.sig.torso_v);
                f.sig.has_torso = true;
            }
            const auto& kl = L[lm::LEFT_KNEE];
            const auto& kr = L[lm::RIGHT_KNEE];
            if (hip_vis >= 0.25 && fin(kl) && fin(kr) && (std::min)(kl.visibility, kr.visibility) >= 0.20) {
                const double kcx = (static_cast<double>(kl.x) + kr.x) * 0.5, kcy = (static_cast<double>(kl.y) + kr.y) * 0.5;
                const double lcx = 0.5 * (hcx + kcx), lcy = 0.5 * (hcy + kcy);
                const double lpx = (std::max)(0.03, shw * 0.28), lpy = (std::max)(0.03, std::fabs(kcy - hcy) * 0.30);
                const int lx0 = px(lcx - lpx, w), lx1 = px(lcx + lpx, w), ly0 = px(lcy - lpy, h), ly1 = px(lcy + lpy, h);
                if (lx1 - lx0 >= 6 && ly1 - ly0 >= 6) {
                    lower_v = reid_detail::hsv_histograms(yuy2, w, lx0, ly0, lx1, ly1, 12, 6, f.sig.lower_hs, f.sig.lower_v);
                    f.sig.has_lower = true;
                }
            }
            f.sig.contrast_ratio = std::clamp(torso_v / (std::max)(10.0, lower_v), 0.1, 10.0);
        }
        f.ok = true;
        return f;
    }
};

/*
 * LongTermIdentityProfile: one slot's memory of its dancer. anchor = learned in the first 25 clean frames and then
 * frozen; live = slow average; both frozen while the dancer overlaps another one.
 */
struct IdentityProfileCpp {
    static constexpr int    kConsolidationFrames = 25;
    static constexpr double kMemoryTtlS          = 15.0;

    bool   enrolled = false;
    bool   active = false;
    double cx = 0.5, cy = 0.5, vx = 0.0, vy = 0.0, sh_w = 0.20;
    std::array<double, 4> bbox{ 0.1, 0.1, 0.9, 0.9 };
    AppearanceSignatureCpp anchor{}, live{};
    int    clean_frames = 0;
    double last_seen_s = 0.0;

    void reset() { *this = IdentityProfileCpp{}; }

    bool has_valid_memory(double now) const { return enrolled && (active || now - last_seen_s <= kMemoryTtlS); }

    void predict(double dt, double& px, double& py) const {
        px = cx; py = cy;
        if (!active) return;
        const double d = std::isfinite(dt) ? std::clamp(dt, 0.0, 0.10) : 1.0 / 30.0;
        px = std::clamp(cx + vx * d, 0.0, 1.0);
        py = std::clamp(cy + vy * d, 0.0, 1.0);
    }

    /* dt <= 0.5 ms or non-finite = unknown (1/30 s). */
    void update(const DetectionFeaturesCpp& f, bool crowded, double dt, double now) {
        if (!f.ok) return;
        const double d = (std::isfinite(dt) && dt > 0.0005) ? std::clamp(dt, 0.004, 0.10) : 1.0 / 30.0;
        if (active) {
            double ivx = (f.cx - cx) / d, ivy = (f.cy - cy) / d;
            const double spd = std::hypot(ivx, ivy);
            if (spd > 2.8) { ivx *= 2.8 / spd; ivy *= 2.8 / spd; }
            const double k_vel = std::pow(0.55, d * 30.0), k_pos = std::pow(0.30, d * 30.0), k_shw = std::pow(0.80, d * 30.0);
            vx = k_vel * vx + (1.0 - k_vel) * ivx;
            vy = k_vel * vy + (1.0 - k_vel) * ivy;
            cx = k_pos * cx + (1.0 - k_pos) * f.cx;
            cy = k_pos * cy + (1.0 - k_pos) * f.cy;
            sh_w = k_shw * sh_w + (1.0 - k_shw) * f.sh_w;
        } else {
            cx = f.cx; cy = f.cy; vx = vy = 0.0; sh_w = f.sh_w;
        }
        bbox = f.bbox;
        active = true;
        last_seen_s = now;
        if (!enrolled) {
            anchor = live = f.sig;
            enrolled = true;
            clean_frames = crowded ? 0 : 1;
            return;
        }
        if (crowded) return;
        ++clean_frames;
        if (clean_frames <= kConsolidationFrames) blend(anchor, f.sig, 0.15);
        blend(live, f.sig, 0.04);
    }

    void mark_missing() { active = false; vx *= 0.7; vy *= 0.7; }

    double similarity_to(const AppearanceSignatureCpp& s) const {
        return enrolled ? 0.70 * signature_similarity(anchor, s) + 0.30 * signature_similarity(live, s) : 0.5;
    }

private:
    static void blend(AppearanceSignatureCpp& t, const AppearanceSignatureCpp& s, double a) {
        if (s.has_torso) {
            if (!t.has_torso) { t.torso_hs = s.torso_hs; t.torso_v = s.torso_v; t.has_torso = true; }
            else { reid_detail::blend(t.torso_hs, s.torso_hs, a); reid_detail::blend(t.torso_v, s.torso_v, a); }
        }
        if (s.has_lower) {
            if (!t.has_lower) { t.lower_hs = s.lower_hs; t.lower_v = s.lower_v; t.has_lower = true; }
            else { reid_detail::blend(t.lower_hs, s.lower_hs, a); reid_detail::blend(t.lower_v, s.lower_v, a); }
        }
        t.torso_aspect = (1.0 - a) * t.torso_aspect + a * s.torso_aspect;
        t.sh_w = (1.0 - a) * t.sh_w + a * s.sh_w;
        t.body_height = (1.0 - a) * t.body_height + a * s.body_height;
        t.contrast_ratio = (1.0 - a) * t.contrast_ratio + a * s.contrast_ratio;
    }
};

/*
 * MultiPlayerAssociatorCpp: port of MultiPlayerAssociator's N-slot path (_match_n_players), the one the PS4 Camera
 * session runs (4 slots, however many people dance). Minimum-cost assignment of detections to slots by predicted
 * position + appearance, per-slot crowding flags, and the post-crossover audit: when the detections match the frozen
 * anchors better the other way round for 0.6 s, `swaps` lists the slot pairs whose filters the owner must exchange
 * (in order); the profiles and the returned assignment are already exchanged.
 */
class MultiPlayerAssociatorCpp {
public:
    static constexpr int    kSlots              = static_cast<int>(LPSCAM_MAX_BODIES);
    static constexpr int    kMaxDets            = 6;     // cand_limit
    static constexpr double kCrowdDist          = 0.22;
    static constexpr double kCrowdIou           = 0.08;
    static constexpr double kAuditMargin        = 0.10;
    static constexpr int    kAuditConfirmFrames = 2;
    static constexpr double kAuditConfirmS      = 0.6;
    static constexpr double kAuditMaxAnchorSim  = 0.85;
    static constexpr double kAuditRevertHoldS   = 5.0;
    static constexpr int    kAuditMinClean      = 10;
    static constexpr double kInertiaBonus       = 0.22;
    static constexpr double kStealPenalty       = 2.0;
    static constexpr double kNeutralCost        = 0.65;
    static constexpr double kTouchWidths        = 1.6;   // 3 and 4 dancers: nearer than this many shoulder widths = touching
    static constexpr double kLookMaxAgeS        = 0.25;  // a waiting dancer is audited with a look at most this old

    struct Result {
        std::array<int, kSlots> det{ -1, -1, -1, -1 };   // slot -> detection index, -1 = none
        std::array<std::pair<int, int>, kSlots> swaps{};
        int n_swaps = 0;
    };

    void reset() {
        const bool rows = learn_in_rows_;
        *this = MultiPlayerAssociatorCpp{};
        learn_in_rows_ = rows;
    }
    /// What else speaks against giving detection [d] to slot [s], in units of pair_cost; kNever = not at all.
    using ExtraCost = std::array<std::array<double, kSlots>, kMaxDets>;
    static constexpr double kNever = 100.0;

    /// Learn and compare looks in a row of 3 or 4 too (see touching); off = exactly as in Python.
    void set_learn_in_rows(bool on) { learn_in_rows_ = on; }

    bool was_crowded() const { return was_crowded_; }
    bool crowded(int s) const { return crowded_[static_cast<size_t>(s)]; }

    static bool boxes_crowded(double ax, double ay, const std::array<double, 4>& a, double bx, double by,
                              const std::array<double, 4>& b) {
        return std::hypot(bx - ax, by - ay) < kCrowdDist || identity_bbox_iou(a, b) > kCrowdIou;
    }

    static double pair_cost(const IdentityProfileCpp& p, const DetectionFeaturesCpp& f, bool crowded, double dt, double now) {
        if (!p.has_valid_memory(now)) return kNeutralCost;
        double px, py;
        p.predict(dt, px, py);
        const double dist = std::hypot(f.cx - px, (f.cy - py) * 0.45);
        const double app = 1.0 - p.similarity_to(f.sig);
        const double scale = std::fabs(std::log(std::clamp((std::max)(f.sh_w, 1e-3) / (std::max)(p.sh_w, 1e-3), 0.25, 4.0)));
        if (!p.active) return 0.25 * dist + 1.35 * app + 0.30 * scale;
        const double vel = std::hypot(p.vx, p.vy), dx = f.cx - p.cx, dy = f.cy - p.cy, disp = std::hypot(dx, dy);
        const double align = (vel > 0.08 && disp > 0.02) ? -0.25 * (p.vx * dx + p.vy * dy) / (vel * disp) : 0.0;
        return (std::max)(0.0, (crowded ? 1.25 * dist + 0.60 * app : 1.05 * dist + 0.85 * app) + 0.20 * scale + align);
    }

    /*
     * `profiles` = the 4 slots' memories, `dets` = this frame's plausible detections sorted by plausibility score.
     * `dt` = seconds since the last frame (<= 0 = unknown). `usable` = slots a detection may be given to: a
     * detection won by another slot is left unassigned (Python fills empty slots here; the C++ tracker acquires new
     * bodies through its detector). `pinned` >= 0 forces dets[0] to that slot (a lone body never changes slot).
     * `waiting` = tracked slots that got no landmark run on this frame (3 or 4 dancers share the runs), `since_s` =
     * seconds since each slot's last pose, `found_by[d]` = slot whose crop found detection d. A waiting slot claims a
     * detection only when a neighbour's crop slid onto its person (closer to them than to the neighbour), keeps its
     * crowding flag, and is audited with the look it had a moment ago.
     */
    Result match(std::array<IdentityProfileCpp, kSlots>& profiles, const DetectionFeaturesCpp* dets, int n_dets,
                 double dt, double now, uint32_t usable = 0xFu, int pinned = -1, uint32_t waiting = 0u,
                 const std::array<double, kSlots>* since_s = nullptr, const std::array<int, kSlots>* found_by = nullptr,
                 const ExtraCost* extra = nullptr) {
        Result out{};
        std::array<int, kMaxDets> idx{};
        int n = 0;
        for (int d = 0; d < (std::min)(n_dets, kMaxDets); ++d) {
            if (dets[d].ok) idx[static_cast<size_t>(n++)] = d;
        }
        if (n == 0) return out;   // nothing to learn: crowding and audit state stay
        if (!(std::isfinite(dt) && dt > 0.0)) dt = std::numeric_limits<double>::quiet_NaN();
        std::array<double, kSlots> gap;
        gap.fill(dt);
        if (since_s) gap = *since_s;
        const auto det = [&](int j) -> const DetectionFeaturesCpp& { return dets[idx[static_cast<size_t>(j)]]; };

        std::array<int, kSlots> a;   // slot -> position in idx
        a.fill(-1);
        bool any_mem = false;
        for (const auto& p : profiles) any_mem = any_mem || p.has_valid_memory(now);
        if (pinned >= 0) {
            a[static_cast<size_t>(pinned)] = 0;
        } else if (!any_mem) {
            std::array<int, kMaxDets> order{};
            const int m = (std::min)(n, kSlots);
            for (int j = 0; j < m; ++j) order[static_cast<size_t>(j)] = j;
            std::stable_sort(order.begin(), order.begin() + m, [&](int x, int y) { return det(x).cx < det(y).cx; });
            for (int j = 0; j < m; ++j) a[static_cast<size_t>(j)] = order[static_cast<size_t>(j)];
        } else {
            std::array<int, kMaxDets> finder{};   // position in idx -> slot whose crop found it, -1 = unknown
            for (int j = 0; j < n; ++j) {
                const int d = idx[static_cast<size_t>(j)];
                finder[static_cast<size_t>(j)] = found_by && d < kSlots ? (*found_by)[static_cast<size_t>(d)] : -1;
            }
            assign(profiles, det, n, gap, now, usable, waiting, finder, extra, idx, a);
        }
        for (int s = 0; s < kSlots; ++s) if (!((usable >> s) & 1u)) a[static_cast<size_t>(s)] = -1;

        // Per-slot crowding (a crossover on the left never freezes the dancers on the right)
        std::array<bool, kSlots> crowd{};
        for (int s = 0; s < kSlots; ++s) {
            if (a[static_cast<size_t>(s)] < 0) continue;
            const auto& f = det(a[static_cast<size_t>(s)]);
            for (int o = 0; o < kSlots; ++o) {
                if (o == s) continue;
                bool c = false;
                if (a[static_cast<size_t>(o)] >= 0) {
                    const auto& g = det(a[static_cast<size_t>(o)]);
                    c = o > s && boxes_crowded(f.cx, f.cy, f.bbox, g.cx, g.cy, g.bbox);
                } else if ((waiting >> o) & 1u) {
                    const auto& p = profiles[static_cast<size_t>(o)];
                    c = p.active && boxes_crowded(f.cx, f.cy, f.bbox, p.cx, p.cy, p.bbox);
                } else {
                    const auto& p = profiles[static_cast<size_t>(o)];   // hidden behind this one a moment ago?
                    c = p.enrolled && (p.active || now - p.last_seen_s <= 0.85) &&
                        (std::hypot(f.cx - p.cx, f.cy - p.cy) < kCrowdDist * 1.25 || identity_bbox_iou(f.bbox, p.bbox) > 0.03);
                }
                if (c) crowd[static_cast<size_t>(s)] = crowd[static_cast<size_t>(o)] = true;
            }
        }

        for (int s = 0; s < kSlots; ++s) {   // nobody looked at a waiting dancer: the flag stays until somebody does
            const size_t k = static_cast<size_t>(s);
            if (((waiting >> s) & 1u) && a[k] < 0) crowd[k] = crowd[k] || crowded_[k];
        }

        const std::array<bool, kSlots> touch = touching(profiles, det, crowd, now, waiting, a);
        audit(profiles, det, touch, now, waiting, a, out);

        was_crowded_ = false;
        for (int s = 0; s < kSlots; ++s) {
            const size_t k = static_cast<size_t>(s);
            if (a[k] >= 0) {
                profiles[k].update(det(a[k]), touch[k], gap[k], now);
                out.det[k] = idx[static_cast<size_t>(a[k])];
                look_[k] = det(a[k]).sig;
                look_s_[k] = now;
            }
            was_crowded_ = was_crowded_ || crowd[k];
        }
        crowded_ = crowd;
        return out;
    }

    static constexpr int kMaxN = 6;
    static constexpr double kEmptySlotCost = 10.0;   // above any pair_cost + kStealPenalty
    using CostMatrix = std::array<std::array<double, kMaxN>, kMaxN>;

    /* _solve_linear_assignment (Hungarian), rows x cols <= 6: `col_of_row[r]` = column or -1. */
    static void solve_assignment(const CostMatrix& cost, int rows, int cols, std::array<int, kMaxN>& col_of_row) {
        col_of_row.fill(-1);
        if (rows <= 0 || cols <= 0) return;
        const bool t = rows > cols;
        const int n = t ? cols : rows, m = t ? rows : cols;
        const auto at = [&](int r, int c) { return t ? cost[static_cast<size_t>(c)][static_cast<size_t>(r)] : cost[static_cast<size_t>(r)][static_cast<size_t>(c)]; };
        std::array<double, kMaxN + 1> u{}, v{};
        std::array<int, kMaxN + 1> p{}, way{};
        constexpr double kInf = std::numeric_limits<double>::infinity();
        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            int j0 = 0;
            std::array<double, kMaxN + 1> minv;
            minv.fill(kInf);
            std::array<bool, kMaxN + 1> used{};
            do {
                used[static_cast<size_t>(j0)] = true;
                const int i0 = p[static_cast<size_t>(j0)];
                double delta = kInf;
                int j1 = 0;
                for (int j = 1; j <= m; ++j) {
                    const size_t k = static_cast<size_t>(j);
                    if (used[k]) continue;
                    const double cur = at(i0 - 1, j - 1) - u[static_cast<size_t>(i0)] - v[k];
                    if (cur < minv[k]) { minv[k] = cur; way[k] = j0; }
                    if (minv[k] < delta) { delta = minv[k]; j1 = j; }
                }
                if (j1 == 0) return;   // non-finite costs: give up instead of looping
                for (int j = 0; j <= m; ++j) {
                    const size_t k = static_cast<size_t>(j);
                    if (used[k]) { u[static_cast<size_t>(p[k])] += delta; v[k] -= delta; }
                    else minv[k] -= delta;
                }
                j0 = j1;
            } while (p[static_cast<size_t>(j0)] != 0);
            do {
                const int j1 = way[static_cast<size_t>(j0)];
                p[static_cast<size_t>(j0)] = p[static_cast<size_t>(j1)];
                j0 = j1;
            } while (j0 != 0);
        }
        for (int j = 1; j <= m; ++j) {
            const int r = p[static_cast<size_t>(j)];
            if (r == 0) continue;
            if (t) col_of_row[static_cast<size_t>(j - 1)] = r - 1; else col_of_row[static_cast<size_t>(r - 1)] = j - 1;
        }
    }

private:
    template <class Det>
    void assign(const std::array<IdentityProfileCpp, kSlots>& prof, const Det& det, int n,
                const std::array<double, kSlots>& gap, double now, uint32_t usable, uint32_t waiting,
                const std::array<int, kMaxDets>& finder, const ExtraCost* extra, const std::array<int, kMaxDets>& idx,
                std::array<int, kSlots>& a) const {
        const auto more = [&](int j, size_t k) { return extra ? (*extra)[static_cast<size_t>(idx[static_cast<size_t>(j)])][k] : 0.0; };
        std::array<double, kSlots> px{}, py{};
        for (int s = 0; s < kSlots; ++s) {
            const size_t k = static_cast<size_t>(s);
            prof[k].predict(gap[k], px[k], py[k]);
        }
        CostMatrix cost{};
        for (int j = 0; j < n; ++j) {
            const auto& f = det(j);
            int closest = -1;                       // closest active slot, within 0.25
            double closest_d = std::numeric_limits<double>::infinity();
            double claim_d = -1.0, claim_sim = 0.0; // closest active slot's distance and similarity
            bool owned = false;                     // some slot with memory plausibly owns this detection
            std::array<double, kSlots> sim{};
            for (int s = 0; s < kSlots; ++s) {
                const size_t k = static_cast<size_t>(s);
                if (!prof[k].has_valid_memory(now)) continue;
                const double d = std::hypot(f.cx - px[k], f.cy - py[k]);
                sim[k] = prof[k].similarity_to(f.sig);
                owned = owned || d <= 0.38 || sim[k] >= 0.42;
                if (!prof[k].active) continue;
                if (d < closest_d) { closest_d = d; closest = s; }
                if (claim_d < 0.0 || d < claim_d) { claim_d = d; claim_sim = sim[k]; }
            }
            if (!(closest_d < 0.25)) closest = -1;
            for (int s = 0; s < kSlots; ++s) {
                const size_t k = static_cast<size_t>(s);
                double c = pair_cost(prof[k], f, crowded_[k], gap[k], now);
                if (closest == s) c = (std::max)(0.0, c - kInertiaBonus * (crowded_[k] ? 1.0 : 0.55));
                bool steals = false;
                if (!prof[k].has_valid_memory(now)) {
                    steals = owned;
                } else if (!prof[k].active && claim_d >= 0.0) {
                    steals = claim_d < 0.22 && std::hypot(f.cx - prof[k].cx, f.cy - prof[k].cy) > claim_d + 0.12 &&
                             (sim[k] - claim_sim) < 0.18;
                } else if (waiting != 0u && finder[static_cast<size_t>(j)] >= 0) {
                    // A dancer on the way to their neighbour costs as little as the neighbour does (`align` in pair_cost).
                    // With one of them waiting, the place decides: the pose of a crop is its own dancer's, unless it
                    // lies on the one who waits
                    const auto away = [&](int q) { return std::hypot(f.cx - px[static_cast<size_t>(q)], f.cy - py[static_cast<size_t>(q)]); };
                    const auto lies_on = [&](int q) { return away(q) < (std::max)(0.06, 0.6 * prof[static_cast<size_t>(q)].sh_w); };
                    const int own = finder[static_cast<size_t>(j)];
                    if (own == s) {
                        for (int q = 0; q < kSlots; ++q) {
                            steals = steals || (q != s && ((waiting >> q) & 1u) && prof[static_cast<size_t>(q)].active && lies_on(q) && away(q) < 0.5 * away(s));
                        }
                    } else if ((waiting >> s) & 1u) {
                        steals = prof[static_cast<size_t>(own)].active && !(lies_on(s) && away(s) < away(own));
                    }
                }
                // The memory of an empty slot must not win the pose of somebody who is followed: it would be lost for nothing
                cost[k][static_cast<size_t>(j)] = c + (steals ? kStealPenalty : 0.0) + (((usable >> s) & 1u) ? 0.0 : kEmptySlotCost) + more(j, k);
            }
        }
        std::array<int, kMaxN> col;
        solve_assignment(cost, kSlots, n, col);
        for (int s = 0; s < kSlots; ++s) {
            const size_t k = static_cast<size_t>(s);
            a[k] = col[k] >= 0 && more(col[k], k) >= kNever ? -1 : col[k];
        }
    }

    /*
     * Whose look is not their own on this frame (not learnt, not compared). One or two dancers: whoever is crowded, as in
     * Python. In a row of 3 or 4 everybody is within kCrowdDist of somebody all the time, and nobody's look would ever be
     * known: there only who touches a neighbour counts.
     */
    template <class Det>
    std::array<bool, kSlots> touching(const std::array<IdentityProfileCpp, kSlots>& prof, const Det& det, const std::array<bool, kSlots>& crowd,
                                      double now, uint32_t waiting, const std::array<int, kSlots>& a) const {
        struct Body { double x, y, w; bool here; };
        std::array<Body, kSlots> who{};
        int here = 0;
        for (int s = 0; s < kSlots; ++s) {
            const size_t k = static_cast<size_t>(s);
            const auto& p = prof[k];
            const bool seen = a[k] >= 0, in_view = seen || (((waiting >> s) & 1u) && p.active);
            here += in_view ? 1 : 0;
            if (seen) who[k] = Body{ det(a[k]).cx, det(a[k]).cy, det(a[k]).sh_w, true };
            else who[k] = Body{ p.cx, p.cy, p.sh_w, in_view || (p.enrolled && now - p.last_seen_s <= 0.85) };   // or hidden behind somebody
        }
        if (!learn_in_rows_ || here < 3) return crowd;
        std::array<bool, kSlots> out{};
        for (size_t s = 0; s < who.size(); ++s) {
            for (size_t o = s + 1; o < who.size(); ++o) {
                if (!who[s].here || !who[o].here) continue;
                if (std::hypot(who[s].x - who[o].x, who[s].y - who[o].y) < kTouchWidths * (std::max)(who[s].w, who[o].w)) out[s] = out[o] = true;
            }
        }
        return out;
    }

    void reset_audit() { audit_streak_ = 0; audit_since_ = -1.0; }

    bool audit_vote(double gain, double anchor_sim, double now) {
        const double margin = kAuditMargin * (now - last_swap_s_ < kAuditRevertHoldS ? 2.0 : 1.0);
        if (anchor_sim > kAuditMaxAnchorSim || !(gain >= margin)) { reset_audit(); return false; }
        ++audit_streak_;
        if (audit_streak_ == 1) audit_since_ = now;
        if (audit_streak_ >= kAuditConfirmFrames && now - audit_since_ >= kAuditConfirmS) {
            reset_audit();
            last_swap_s_ = now;
            return true;
        }
        return false;
    }

    template <class Det>
    void audit(std::array<IdentityProfileCpp, kSlots>& prof, const Det& det, const std::array<bool, kSlots>& crowd,
               double now, uint32_t waiting, std::array<int, kSlots>& a, Result& out) {
        std::array<int, kSlots> clean{};
        std::array<const AppearanceSignatureCpp*, kSlots> look{};
        int m = 0;
        for (int s = 0; s < kSlots; ++s) {
            const size_t k = static_cast<size_t>(s);
            if (a[k] >= 0) look[k] = &det(a[k]).sig;
            else if (((waiting >> s) & 1u) && now - look_s_[k] <= kLookMaxAgeS) look[k] = &look_[k];
            if (look[k] && !crowd[k] && prof[k].enrolled && prof[k].clean_frames >= kAuditMinClean) clean[static_cast<size_t>(m++)] = s;
        }
        if (m < 2) { reset_audit(); return; }
        CostMatrix cost{};
        double direct = 0.0;
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < m; ++c) {
                const double sim = signature_similarity(prof[static_cast<size_t>(clean[static_cast<size_t>(r)])].anchor,
                                                        *look[static_cast<size_t>(clean[static_cast<size_t>(c)])]);
                if (r == c) direct += sim;
                cost[static_cast<size_t>(r)][static_cast<size_t>(c)] = 1.0 - sim;
            }
        }
        std::array<int, kMaxN> perm;
        solve_assignment(cost, m, m, perm);
        double best = 0.0, anchor_sim = 0.0;
        bool changed = false;
        for (int r = 0; r < m; ++r) {
            const int c = perm[static_cast<size_t>(r)];
            if (c < 0) { reset_audit(); return; }
            best += 1.0 - cost[static_cast<size_t>(r)][static_cast<size_t>(c)];
            if (c == r) continue;
            changed = true;
            for (int q = r + 1; q < m; ++q) {
                if (perm[static_cast<size_t>(q)] == q) continue;
                anchor_sim = (std::max)(anchor_sim, signature_similarity(prof[static_cast<size_t>(clean[static_cast<size_t>(r)])].anchor,
                                                                         prof[static_cast<size_t>(clean[static_cast<size_t>(q)])].anchor));
            }
        }
        if (!changed) { reset_audit(); return; }
        if (!audit_vote(best - direct, anchor_sim, now)) return;
        std::array<bool, kSlots> visited{};
        for (int start = 0; start < m; ++start) {
            if (visited[static_cast<size_t>(start)] || perm[static_cast<size_t>(start)] == start) continue;
            visited[static_cast<size_t>(start)] = true;
            for (int cur = start, nxt = perm[static_cast<size_t>(cur)]; nxt != start; cur = nxt, nxt = perm[static_cast<size_t>(cur)]) {
                visited[static_cast<size_t>(nxt)] = true;
                const int sa = clean[static_cast<size_t>(cur)], sb = clean[static_cast<size_t>(nxt)];
                swap_followed_body(prof[static_cast<size_t>(sa)], prof[static_cast<size_t>(sb)]);
                std::swap(a[static_cast<size_t>(sa)], a[static_cast<size_t>(sb)]);
                std::swap(look_[static_cast<size_t>(sa)], look_[static_cast<size_t>(sb)]);
                std::swap(look_s_[static_cast<size_t>(sa)], look_s_[static_cast<size_t>(sb)]);
                out.swaps[static_cast<size_t>(out.n_swaps++)] = { sa, sb };
            }
        }
    }

    /* Everything about the body being followed moves; the anchor (who the slot belongs to) stays. */
    static void swap_followed_body(IdentityProfileCpp& x, IdentityProfileCpp& y) {
        std::swap(x.cx, y.cx);
        std::swap(x.cy, y.cy);
        std::swap(x.vx, y.vx);
        std::swap(x.vy, y.vy);
        std::swap(x.sh_w, y.sh_w);
        std::swap(x.bbox, y.bbox);
        std::swap(x.live, y.live);
    }

    bool   learn_in_rows_ = false;
    bool   was_crowded_ = false;
    std::array<bool, kSlots> crowded_{};
    int    audit_streak_ = 0;
    double audit_since_ = -1.0;
    double last_swap_s_ = -1e9;
    std::array<AppearanceSignatureCpp, kSlots> look_{};              // each slot's last detection
    std::array<double, kSlots>                 look_s_{ -1e9, -1e9, -1e9, -1e9 };
};

} // namespace skalitz
