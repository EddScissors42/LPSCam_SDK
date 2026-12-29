/*
 * LPSCamService — Multi-Body Tracker (1P..4P, elastic) on the body thread (pure C++20, no ONNX Runtime, no Win32)
 *
 * Owns up to LPSCAM_MAX_BODIES body tracks. Each track has its own landmark crop state (TrackRoiState), its own
 * Skalitz pipeline (smoothing, stereo depth, coasting, identity gate, mask refiner), a private 320x240 mask and a
 * body id. One landmark ONNX session and one person detector serve all of them through BodyInferenceBackend.
 *
 * Ported from the Python 1P-4P engine (LegacyPSCam_Sensor/skalitz):
 *   - second_player_probe.py   probe every 0.30 s, two hits in a row confirm a newcomer, |dx shoulders| >= 0.20
 *   - player_reid.py           _evaluate_plausibility (acquisition gate), 15 s re-entry memory + re-entry cost
 *   - game_slots.py            _release_duplicate_slots (one person followed by two slots for 0.3 s)
 *   - crop_scheduler.py        fair-share crop credits (the crossover full-picture pass is not ported yet)
 *   - body_mask.py             accurate mask: keep components anchored to the body's own landmarks
 *   - player_slot.py           compose_player_index_mask (paint far -> near, value slot + 1)
 * Game policy (motion admission, ghost rejection, OUT_STILL_S) stays out of the SDK: every plausible body is
 * published and the client decides.
 *
 * Rules:
 *   - Slots are stable: a body keeps its slot until it is lost (coasting expired) or released as a duplicate.
 *     A body returning within 15 s with a matching torso signature gets its old slot back, otherwise the lowest
 *     free slot. body_id is monotonic (++counter per acquisition, like the Kinect TrackingId).
 *   - Elastic: the landmark model runs only for occupied slots; the detector runs only while a slot can still be
 *     taken (tracks < phase limit) every 0.30 s and on the frame after a loss, and while one of 2+ tracks is lost
 *     (to re-anchor it on a nearby detection).
 *   - 1P regression guard: while nobody is tracked the pre-tracker search runs every frame (full-frame landmark
 *     crop into slot 0, no gate, no confirmation, the slot-0 pipeline fed every frame), and a lone track that is
 *     lost is searched on the full frame again, as before. The detector only adds the 2nd and later bodies.
 *   - No detector model (or phase limit 1): exactly the single-body behaviour that predates this tracker
 *     (slot 0, full-frame search while nobody is tracked, no gate, no ownership, mask value 1).
 *   - With one body the published mask is not touched by the ownership step.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "../include/lpscam.h"
#include "../skalitz_cpp/skalitz_pipeline.hpp"
#include "pose_detector_math.hpp"
#include "track_roi_state.hpp"

namespace lpscam {
namespace mbt {

namespace lm = skalitz::lm;

/// ABI ceiling (LPSCamBodyFrame::bodies[4]). Never changes without an ABI bump.
inline constexpr int kMaxBodies = static_cast<int>(LPSCAM_MAX_BODIES);
/// Bodies tracked at once in this phase. Raising it to 4 (after live 3P/4P validation) is the only change needed:
/// the tracker, scheduler, mask compositor and publisher already handle 4.
inline constexpr int kPhaseLimit = 2;

inline constexpr double kDetectorIntervalS  = 0.30;   // SOLO_2P_PROBE_INTERVAL_S
inline constexpr int    kConfirmHits        = 2;      // SOLO_2P_PROBE_CONFIRM
inline constexpr int    kMaxDetections      = 6;
inline constexpr float  kPendingMatchIou    = 0.30f;
inline constexpr float  kPendingMatchDist   = 0.10f;  // normalized hip-centre distance
inline constexpr float  kSuppressIou        = 0.30f;
inline constexpr float  kSuppressShoulderDx = 0.20f;  // _probe_newcomers: abs(c - x) >= 0.20
inline constexpr double kReentryTtlS        = 15.0;   // LongTermIdentityProfile.REENTRY_MEMORY_TTL_S
inline constexpr double kReentryNeutralCost = 0.65;   // pair_cost of a slot without memory
inline constexpr double kDupReach           = 0.6;    // DUP_REACH (shoulder widths)
inline constexpr double kDupMinReach        = 0.06;
inline constexpr double kDupReleaseS        = 0.3;    // DUP_RELEASE_S
inline constexpr double kDupPartialMaxDzM   = 0.5;    // DUP_PARTIAL_MAX_DZ_M
inline constexpr double kPartialPoseInside  = 0.80;   // PARTIAL_POSE_INSIDE
inline constexpr double kPartialPoseHeight  = 0.80;   // PARTIAL_POSE_HEIGHT
inline constexpr double kReseedMinRadius    = 0.15;   // lost track re-anchor: detection hip centre within
inline constexpr double kReseedReach        = 1.5;    //   max(0.15, 1.5 * shoulder width)
inline constexpr double kReseedGrowthPerS   = 0.50;   //   + 0.50 per second of coasting
inline constexpr double kReseedMaxRadius    = 0.40;   //   (capped) of the last live hip centre
inline constexpr double kCreditCap          = 2.0;
inline constexpr double kCreditCost         = 1.0;
inline constexpr float  kOwnerMinVis        = 0.25f;  // body_mask.py anchor landmarks: min(vis, pres) >= 0.25
inline constexpr int    kOwnerPatchHalf     = 4;      // 9x9 patch
inline constexpr int    kOwnerMinArea       = 12;
inline constexpr int    kOwnerFallbackArea  = 60;
inline constexpr double kOwnerBboxPad       = 0.10;

// ============================================================================
// Inference backend seam (ONNX in the service, synthetic in tests / --test-synthetic-bodies)
// ============================================================================
struct FrameView {
    const uint8_t* left = nullptr;    // stereo partner plane (YUY2), may be null
    const uint8_t* right = nullptr;   // BlazePose plane (YUY2)
    uint32_t       width = 0;
    uint32_t       height = 0;
    double         timestamp_s = 0.0;
    bool           synthetic = false; // synthetic video: no stereo, no identity gate (SkalitzPipelineCpp)
};

class BodyInferenceBackend {
public:
    virtual ~BodyInferenceBackend() = default;
    virtual bool detector_available() const = 0;
    /// People on the frame (sorted by score). Returns the count, or -1 on error. `ms` = detector run time.
    virtual int detect(const FrameView& f, PersonDetection* out, int max_out, float& ms) = 0;
    /// One body's landmarks (see OnnxPoseBackend::infer_roi). False only on a backend failure.
    virtual bool infer_roi(const FrameView& f, TrackRoiState& roi, const float* seed_roi, LPSCamBodySlot& slot,
                           uint8_t* private_mask, float& ms) = 0;
};

// ============================================================================
// Pure helpers (unit-tested against the Python reference through parity_cli)
// ============================================================================
inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

struct Plausibility {
    bool   ok = false;
    double score = 0.0;
};

/*
 * Port of player_reid._evaluate_plausibility (without the optional segmentation cross-check). `acquiring` = the
 * strict empty-slot gate (shoulders >= 0.50 / both >= 0.36, >= 8 points with vis >= 0.15, bbox height >= 0.22,
 * head above the shoulders or a tall upright back, aspect >= 0.35, score >= 4.6). w/h = source pixels.
 */
inline Plausibility evaluate_plausibility(const LPSCamBodySlot& s, int w, int h, bool acquiring) {
    Plausibility r{};
    const auto& L = s.landmarks;
    const auto vis = [&](int i) { return static_cast<double>(L[i].visibility); };
    const double sh_l_vis = vis(lm::LEFT_SHOULDER), sh_r_vis = vis(lm::RIGHT_SHOULDER);
    const double sh_min = (std::min)(sh_l_vis, sh_r_vis);
    const double sh_max = (std::max)(sh_l_vis, sh_r_vis);
    if (!(sh_max >= (acquiring ? 0.50 : 0.25))) return r;

    const double hip_vis = (std::max)(vis(lm::LEFT_HIP), vis(lm::RIGHT_HIP));
    const double nose_vis = vis(lm::NOSE);
    if (acquiring) {
        if (sh_min < 0.36) return r;
    } else if (sh_min < 0.18) {
        if (!(sh_min >= 0.04 && (hip_vis >= 0.25 || nose_vis >= 0.25))) return r;
    }

    const double slx = L[lm::LEFT_SHOULDER].x, sly = L[lm::LEFT_SHOULDER].y;
    const double srx = L[lm::RIGHT_SHOULDER].x, sry = L[lm::RIGHT_SHOULDER].y;
    const double sh_y = (sly + sry) * 0.5;
    const double sh_w = std::hypot(srx - slx, sry - sly);
    if (sh_w > 0.80) return r;
    if (acquiring && sh_w < 0.045) return r;

    int n_pts = 0;
    double x_min = 0.0, x_max = 0.0, y_min = 0.0, y_max = 0.0;
    for (int i = 0; i < lm::COUNT; ++i) {
        if (static_cast<double>(L[i].visibility) >= 0.15) {
            const double x = L[i].x, y = L[i].y;
            if (n_pts == 0) { x_min = x_max = x; y_min = y_max = y; }
            x_min = (std::min)(x_min, x); x_max = (std::max)(x_max, x);
            y_min = (std::min)(y_min, y); y_max = (std::max)(y_max, y);
            ++n_pts;
        }
    }
    if (n_pts < (acquiring ? 8 : 6)) return r;

    const double hip_y_est = hip_vis >= 0.30
        ? (static_cast<double>(L[lm::LEFT_HIP].y) + static_cast<double>(L[lm::RIGHT_HIP].y)) * 0.5 : sh_y;
    const bool floor_human = !acquiring && (std::max)(sh_y, hip_y_est) >= 0.50 && sh_max >= 0.45 &&
                             (hip_vis >= 0.45 || nose_vis >= 0.45) && n_pts >= 8;
    if (hip_vis >= 0.30) {
        const double hip_y = hip_y_est;
        const double nose_y = L[lm::NOSE].y;
        if (acquiring && hip_y < sh_y - 0.05) return r;
        const bool is_floor_bend = floor_human || (sh_y >= 0.42 && sh_max >= 0.35 && sh_w >= 0.04);
        if (!is_floor_bend && hip_y < sh_y - 0.14 && hip_y < nose_y - 0.10) return r;
    }

    const double bbox_w = x_max - x_min;
    const double bbox_h = y_max - y_min;
    const double min_bbox_h = acquiring ? 0.22 : (floor_human ? 0.08 : 0.12);
    const double min_bbox_w = acquiring ? 0.06 : (bbox_h >= 0.24 ? 0.008 : 0.05);
    if (bbox_h < min_bbox_h || bbox_w < min_bbox_w) return r;
    if (sh_w < 0.028 && bbox_h < 0.24 && !floor_human) return r;
    if (acquiring && (sh_w / (std::max)(0.22, bbox_h)) < 0.11) return r;

    if (acquiring) {
        static constexpr int kFace[5] = { 0, 2, 5, 7, 8 };   // _HEAD_FACE_INDICES
        double sum_y = 0.0;
        int n_face = 0;
        for (int fi : kFace) {
            if (static_cast<double>(L[fi].visibility) >= 0.45) { sum_y += L[fi].y; ++n_face; }
        }
        const bool has_head = n_face >= 2 && (sum_y / n_face) <= (sh_y + 0.06);
        const bool tall_upright_back = bbox_h >= 0.42 && sh_w >= 0.08 && hip_vis >= 0.50;
        if (!(has_head || tall_upright_back)) return r;
    }

    const bool strong_upper_body = nose_vis >= 0.45 && sh_min >= 0.45 && sh_w >= 0.08;
    const double px_w = (w > 0 && h > 0) ? bbox_w * static_cast<double>(w) : bbox_w;
    const double px_h = (w > 0 && h > 0) ? bbox_h * static_cast<double>(h) : bbox_h;
    const double aspect = px_h / (std::max)(1e-3, px_w);
    const double min_aspect = acquiring ? 0.35 : (floor_human ? 0.08 : (strong_upper_body ? 0.22 : 0.28));
    if (aspect < min_aspect) return r;

    static constexpr int kCore[13] = {
        lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_ELBOW, lm::RIGHT_ELBOW, lm::LEFT_WRIST,
        lm::RIGHT_WRIST, lm::LEFT_HIP, lm::RIGHT_HIP, lm::LEFT_KNEE, lm::RIGHT_KNEE, lm::LEFT_ANKLE, lm::RIGHT_ANKLE
    };
    double score = 0.0;
    for (int j : kCore) {
        score += 0.5 * (clamp01(L[j].visibility) + clamp01(L[j].presence));
    }
    const bool tall_profile_spin = bbox_h >= 0.35 && sh_w >= 0.045;
    const double min_score = acquiring ? 4.6
        : (strong_upper_body ? 1.75 : (floor_human ? 2.0 : (tall_profile_spin ? 2.6 : 3.2)));
    r.score = score;
    if (score < min_score) return r;
    r.ok = true;
    return r;
}

struct ShoulderCentre {
    bool   ok = false;
    double x = 0.0, y = 0.0, w = 0.0;
};

/// TrackerGameSlotsMixin._shoulder_centre (+ the `c[2] > 1e-3` filter of _release_duplicate_slots).
inline ShoulderCentre shoulder_centre(const LPSCamBodySlot& s) {
    ShoulderCentre c;
    const auto& a = s.landmarks[lm::LEFT_SHOULDER];
    const auto& b = s.landmarks[lm::RIGHT_SHOULDER];
    c.w = std::hypot(static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y);
    c.x = 0.5 * (static_cast<double>(a.x) + b.x);
    c.y = 0.5 * (static_cast<double>(a.y) + b.y);
    c.ok = std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.w) && c.w > 1e-3;
    return c;
}

/// game_slots._landmark_box: box of the landmarks with visibility >= min_vis (all of them if fewer than 6).
inline void landmark_box(const LPSCamBodySlot& s, double out[4], double min_vis = 0.3) {
    int n = 0;
    for (int i = 0; i < lm::COUNT; ++i) n += (static_cast<double>(s.landmarks[i].visibility) >= min_vis) ? 1 : 0;
    const bool all = n < 6;
    bool first = true;
    for (int i = 0; i < lm::COUNT; ++i) {
        if (!all && !(static_cast<double>(s.landmarks[i].visibility) >= min_vis)) continue;
        const double x = s.landmarks[i].x, y = s.landmarks[i].y;
        if (first) { out[0] = out[2] = x; out[1] = out[3] = y; first = false; }
        out[0] = (std::min)(out[0], x); out[1] = (std::min)(out[1], y);
        out[2] = (std::max)(out[2], x); out[3] = (std::max)(out[3], y);
    }
}

/// game_slots._partial_pose_inside: `small` lies 80% inside `big`'s box and is at most 80% of its height.
inline bool partial_pose_inside(const LPSCamBodySlot& small, const LPSCamBodySlot& big) {
    double a[4], b[4];
    landmark_box(small, a);
    landmark_box(big, b);
    const double ah = a[3] - a[1], bh = b[3] - b[1];
    const double area = (std::max)(1e-6, (a[2] - a[0]) * ah);
    if (bh <= 1e-3 || ah > kPartialPoseHeight * bh) return false;
    const double ix = (std::max)(0.0, (std::min)(a[2], b[2]) - (std::max)(a[0], b[0]));
    const double iy = (std::max)(0.0, (std::min)(a[3], b[3]) - (std::max)(a[1], b[1]));
    return ix * iy / area >= kPartialPoseInside;
}

inline float bbox_iou(const float a[4], const float b[4]) {
    const float aw = a[2] - a[0], ah = a[3] - a[1], bw = b[2] - b[0], bh = b[3] - b[1];
    if (!(aw > 0.0f && ah > 0.0f && bw > 0.0f && bh > 0.0f)) return 0.0f;
    const float ix = (std::min)(a[2], b[2]) - (std::max)(a[0], b[0]);
    const float iy = (std::min)(a[3], b[3]) - (std::max)(a[1], b[1]);
    if (ix <= 0.0f || iy <= 0.0f) return 0.0f;
    const float inter = ix * iy;
    return inter / (aw * ah + bw * bh - inter);
}

/// Torso centre (shoulders + hips midpoint) and shoulder width, the re-entry features (extract_detection_features).
inline void torso_features(const LPSCamBodySlot& s, double& cx, double& cy, double& sh_w) {
    const auto& a = s.landmarks[lm::LEFT_SHOULDER];
    const auto& b = s.landmarks[lm::RIGHT_SHOULDER];
    const auto& c = s.landmarks[lm::LEFT_HIP];
    const auto& d = s.landmarks[lm::RIGHT_HIP];
    cx = 0.25 * (static_cast<double>(a.x) + b.x + c.x + d.x);
    cy = 0.25 * (static_cast<double>(a.y) + b.y + c.y + d.y);
    sh_w = (std::max)(0.05, std::hypot(static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y));
}

/*
 * player_reid.match() pair_cost for a slot whose dancer left (inactive memory): re-entry relies on appearance.
 * `sim` = torso signature similarity in [0, 1] (Bhattacharyya on the YUY2 signature here, HSV correlation in
 * Python). A slot without memory costs kReentryNeutralCost.
 */
inline double reentry_cost(double cx, double cy, double sh_w, double mem_cx, double mem_cy, double mem_sh_w,
                           double sim) {
    const double dist = std::hypot(cx - mem_cx, (cy - mem_cy) * 0.45);
    const double ratio = std::clamp((std::max)(sh_w, 1e-3) / (std::max)(mem_sh_w, 1e-3), 0.25, 4.0);
    return 0.25 * dist + 1.35 * (1.0 - sim) + 0.30 * std::fabs(std::log(ratio));
}

// ============================================================================
// Duplicate release (game_slots._release_duplicate_slots without the game admission)
// ============================================================================
struct DupEntry {
    bool                  present = false;   // slot tracked (live or coasting)
    bool                  coasting = false;
    bool                  stereo = false;    // depth_m is a stereo depth (enables the partial-pose dz check)
    double                acquired_s = 0.0;  // admission "since" analogue: the newer acquisition loses a tie
    const LPSCamBodySlot* slot = nullptr;
};

class DuplicateReleaser {
public:
    void reset() { for (auto& r : since_) r.fill(-1.0); }
    DuplicateReleaser() { reset(); }
    void forget_slot(int s) {
        for (int k = 0; k < kMaxBodies; ++k) { since_[s][k] = -1.0; since_[k][s] = -1.0; }
    }

    /// Returns a bitmask of the slots to release this frame.
    uint32_t update(const std::array<DupEntry, kMaxBodies>& e, double now) {
        std::array<ShoulderCentre, kMaxBodies> c{};
        for (int i = 0; i < kMaxBodies; ++i) {
            if (e[i].present && e[i].slot) c[i] = shoulder_centre(*e[i].slot);
        }
        std::array<std::array<bool, kMaxBodies>, kMaxBodies> close{};
        std::array<std::array<int, kMaxBodies>, kMaxBodies> partial{};
        for (auto& r : partial) r.fill(-1);
        for (int i = 0; i < kMaxBodies; ++i) {
            if (!c[i].ok) continue;
            for (int j = i + 1; j < kMaxBodies; ++j) {
                if (!c[j].ok) continue;
                const double reach = (std::max)(kDupMinReach, kDupReach * (std::max)(c[i].w, c[j].w));
                bool same = std::hypot(c[i].x - c[j].x, c[i].y - c[j].y) < reach;
                if (!same) {
                    int inner = partial_pose_inside(*e[i].slot, *e[j].slot) ? i
                              : (partial_pose_inside(*e[j].slot, *e[i].slot) ? j : -1);
                    if (inner >= 0 && e[i].stereo && e[j].stereo &&
                        std::fabs(static_cast<double>(e[i].slot->depth_m) - e[j].slot->depth_m) > kDupPartialMaxDzM) {
                        inner = -1;   // a second person standing behind (or in front of) this one
                    }
                    if (inner >= 0) {
                        partial[i][j] = inner;
                        same = true;
                    }
                }
                if (same) {
                    close[i][j] = true;
                    if (since_[i][j] < 0.0) since_[i][j] = now;
                }
            }
        }
        for (int i = 0; i < kMaxBodies; ++i)
            for (int j = i + 1; j < kMaxBodies; ++j)
                if (!close[i][j]) since_[i][j] = -1.0;

        uint32_t released = 0u;
        for (int i = 0; i < kMaxBodies; ++i) {
            for (int j = i + 1; j < kMaxBodies; ++j) {
                if (!close[i][j]) continue;
                if ((released >> i & 1u) || (released >> j & 1u) || now - since_[i][j] < kDupReleaseS) continue;
                const bool live_i = !e[i].coasting, live_j = !e[j].coasting;
                if (!live_i && !live_j) continue;
                int loser;
                if (partial[i][j] >= 0 && live_i && live_j) {
                    loser = partial[i][j];
                } else if (live_i != live_j) {
                    loser = live_i ? j : i;
                } else {
                    loser = (e[i].acquired_s <= e[j].acquired_s) ? j : i;
                }
                released |= 1u << loser;
                since_[i][j] = -1.0;
            }
        }
        return released;
    }

private:
    std::array<std::array<double, kMaxBodies>, kMaxBodies> since_{};
};

// ============================================================================
// Mask ownership (body_mask.py accurate mask) and composition (compose_player_index_mask)
// ============================================================================
class MaskOwnership {
public:
    static constexpr int kW = static_cast<int>(LPSCAM_MASK_WIDTH);
    static constexpr int kH = static_cast<int>(LPSCAM_MASK_HEIGHT);

    /*
     * Keeps only the 8-connected components of `mask` (non-zero = body) that touch a 9x9 patch around one of the
     * body's landmarks with min(visibility, presence) >= 0.25 (components of >= 12 px). With no anchored component
     * the largest one is kept when it has >= 60 px (else the mask is left alone). Then everything outside the
     * body's landmark box +- 0.10 is cleared. Values are preserved.
     */
    void apply(const LPSCamBodySlot& s, uint8_t* mask, bool clip_to_box = true) {
        const int n_labels = label(mask);
        if (n_labels > 0) {
            anchor_.assign(static_cast<size_t>(n_labels) + 1u, 0u);
            bool any = false;
            for (int i = 0; i < lm::COUNT; ++i) {
                const auto& l = s.landmarks[i];
                if (!((std::min)(l.visibility, l.presence) >= kOwnerMinVis)) continue;
                if (!std::isfinite(l.x) || !std::isfinite(l.y)) continue;
                // Python round() is round-half-to-even: nearbyint in the default rounding mode matches it.
                const int lx = static_cast<int>(std::nearbyint(static_cast<double>(l.x) * (kW - 1)));
                const int ly = static_cast<int>(std::nearbyint(static_cast<double>(l.y) * (kH - 1)));
                if (lx < 0 || lx >= kW || ly < 0 || ly >= kH) continue;
                for (int dy = -kOwnerPatchHalf; dy <= kOwnerPatchHalf; ++dy) {
                    const int yy = std::clamp(ly + dy, 0, kH - 1);
                    for (int dx = -kOwnerPatchHalf; dx <= kOwnerPatchHalf; ++dx) {
                        const int xx = std::clamp(lx + dx, 0, kW - 1);
                        const int lab = labels_[static_cast<size_t>(yy) * kW + xx];
                        if (lab > 0) anchor_[static_cast<size_t>(lab)] = 1u;
                    }
                }
            }
            for (int k = 1; k <= n_labels; ++k) {
                if (anchor_[static_cast<size_t>(k)] && area_[static_cast<size_t>(k)] < kOwnerMinArea) anchor_[static_cast<size_t>(k)] = 0u;
                any = any || anchor_[static_cast<size_t>(k)];
            }
            if (!any) {
                int best = 1;
                for (int k = 2; k <= n_labels; ++k) {
                    if (area_[static_cast<size_t>(k)] > area_[static_cast<size_t>(best)]) best = k;
                }
                if (area_[static_cast<size_t>(best)] >= kOwnerFallbackArea) {
                    anchor_[static_cast<size_t>(best)] = 1u;
                    any = true;
                }
            }
            if (any) {
                for (size_t p = 0; p < LPSCAM_MASK_BYTES; ++p) {
                    const int lab = labels_[p];
                    if (lab > 0 && !anchor_[static_cast<size_t>(lab)]) mask[p] = 0u;
                }
            }
        }
        if (clip_to_box) {
            double b[4];
            landmark_box(s, b, kOwnerMinVis);
            const int x0 = static_cast<int>(std::floor((b[0] - kOwnerBboxPad) * kW));
            const int x1 = static_cast<int>(std::ceil((b[2] + kOwnerBboxPad) * kW));
            const int y0 = static_cast<int>(std::floor((b[1] - kOwnerBboxPad) * kH));
            const int y1 = static_cast<int>(std::ceil((b[3] + kOwnerBboxPad) * kH));
            for (int y = 0; y < kH; ++y) {
                uint8_t* row = mask + static_cast<size_t>(y) * kW;
                if (y < y0 || y >= y1) { std::memset(row, 0, kW); continue; }
                for (int x = 0; x < kW; ++x) {
                    if (x < x0 || x >= x1) row[x] = 0u;
                }
            }
        }
    }

    /// 8-connected labelling of non-zero pixels; labels numbered in raster order of their first pixel.
    int label(const uint8_t* mask) {
        labels_.assign(LPSCAM_MASK_BYTES, 0);
        parent_.clear();
        parent_.push_back(0);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t p = static_cast<size_t>(y) * kW + x;
                if (!mask[p]) continue;
                int best = 0;
                const int nb[4][2] = { { -1, -1 }, { 0, -1 }, { 1, -1 }, { -1, 0 } };
                for (const auto& d : nb) {
                    const int xx = x + d[0], yy = y + d[1];
                    if (xx < 0 || yy < 0 || xx >= kW) continue;
                    const int l = labels_[static_cast<size_t>(yy) * kW + xx];
                    if (l <= 0) continue;
                    if (best == 0) {
                        best = find(l);
                    } else {
                        unite(best, l);
                        best = find(best);
                    }
                }
                if (best == 0) {
                    best = static_cast<int>(parent_.size());
                    parent_.push_back(best);
                }
                labels_[p] = best;
            }
        }
        // Compact: final label = order of the first pixel of each component (raster scan).
        remap_.assign(parent_.size(), 0);
        int n = 0;
        area_.assign(1, 0);
        for (size_t p = 0; p < LPSCAM_MASK_BYTES; ++p) {
            if (labels_[p] <= 0) continue;
            const int root = find(labels_[p]);
            if (remap_[static_cast<size_t>(root)] == 0) {
                remap_[static_cast<size_t>(root)] = ++n;
                area_.push_back(0);
            }
            labels_[p] = remap_[static_cast<size_t>(root)];
            ++area_[static_cast<size_t>(labels_[p])];
        }
        return n;
    }

private:
    int find(int a) {
        while (parent_[static_cast<size_t>(a)] != a) {
            parent_[static_cast<size_t>(a)] = parent_[static_cast<size_t>(parent_[static_cast<size_t>(a)])];
            a = parent_[static_cast<size_t>(a)];
        }
        return a;
    }
    void unite(int a, int b) {
        a = find(a); b = find(b);
        if (a == b) return;
        if (a < b) parent_[static_cast<size_t>(b)] = a; else parent_[static_cast<size_t>(a)] = b;
    }

    std::vector<int>     labels_;
    std::vector<int>     parent_;
    std::vector<int>     remap_;
    std::vector<int>     area_;
    std::vector<uint8_t> anchor_;
};

/*
 * compose_player_index_mask: paints the tracked bodies' private masks from the farthest (largest depth_m) to the
 * nearest, so the body closer to the camera owns overlapping pixels. Value = slot + 1. Stable on equal depth
 * (the lower slot is painted first). `masks[i]` may be null for an empty slot.
 */
inline uint32_t compose_masks(const std::array<const LPSCamBodySlot*, kMaxBodies>& slots,
                              const std::array<const uint8_t*, kMaxBodies>& masks, uint8_t* out) {
    std::memset(out, 0, LPSCAM_MASK_BYTES);
    std::array<int, kMaxBodies> order{};
    int n = 0;
    for (int i = 0; i < kMaxBodies; ++i) {
        if (slots[i] && slots[i]->tracked && masks[i]) order[static_cast<size_t>(n++)] = i;
    }
    std::stable_sort(order.begin(), order.begin() + n, [&](int a, int b) {
        return slots[a]->depth_m > slots[b]->depth_m;
    });
    uint32_t painted = 0u;
    for (int k = 0; k < n; ++k) {
        const int i = order[static_cast<size_t>(k)];
        const uint8_t v = static_cast<uint8_t>(i + 1);
        const uint8_t* m = masks[i];
        for (size_t p = 0; p < LPSCAM_MASK_BYTES; ++p) {
            if (m[p]) out[p] = v;
        }
        painted |= 1u << i;
    }
    return painted;
}

// ============================================================================
// Fair-share crop scheduler (crop_scheduler.py credits): K runs per frame shared by n tracks
// ============================================================================
class FairShareScheduler {
public:
    void reset() { credit_.fill(0.0); }
    void on_acquire(int s) { credit_[static_cast<size_t>(s)] = kCreditCost; }
    void on_release(int s) { credit_[static_cast<size_t>(s)] = 0.0; }
    double credit(int s) const { return credit_[static_cast<size_t>(s)]; }

    /// Each occupied track earns K/n (capped at kCreditCap); the K richest with >= 1 credit run and pay 1.
    uint32_t select(uint32_t occupied, int runs_k) {
        int n = 0;
        for (int i = 0; i < kMaxBodies; ++i) n += (occupied >> i) & 1u;
        if (n == 0 || runs_k <= 0) return 0u;
        const double add = static_cast<double>(runs_k) / static_cast<double>(n);
        std::array<int, kMaxBodies> order{};
        int m = 0;
        for (int i = 0; i < kMaxBodies; ++i) {
            if (!((occupied >> i) & 1u)) continue;
            credit_[static_cast<size_t>(i)] = (std::min)(kCreditCap, credit_[static_cast<size_t>(i)] + add);
            order[static_cast<size_t>(m++)] = i;
        }
        std::stable_sort(order.begin(), order.begin() + m, [&](int a, int b) {
            return credit_[static_cast<size_t>(a)] > credit_[static_cast<size_t>(b)];
        });
        uint32_t run = 0u;
        int taken = 0;
        for (int k = 0; k < m && taken < runs_k; ++k) {
            const int i = order[static_cast<size_t>(k)];
            if (credit_[static_cast<size_t>(i)] + 1e-9 < kCreditCost) continue;
            credit_[static_cast<size_t>(i)] -= kCreditCost;
            run |= 1u << i;
            ++taken;
        }
        return run;
    }

private:
    std::array<double, kMaxBodies> credit_{};
};

// ============================================================================
// MultiBodyTracker
// ============================================================================
struct TrackerStats {
    uint32_t frames = 0;
    uint32_t roi_runs = 0;
    double   roi_ms = 0.0;
    uint32_t det_runs = 0;
    double   det_ms = 0.0;
    double   skalitz_ms = 0.0;   // SkalitzPipelineCpp::process (stereo + filters), wall time
    uint32_t body_frames = 0;    // sum over frames of the tracked bodies
    void clear() { *this = TrackerStats{}; }
};

struct TrackerOutput {
    std::array<LPSCamBodySlot, kMaxBodies> slots{};
    uint32_t tracked_mask = 0u;
    float    inference_ms = 0.0f;   // sum of this frame's backend runs (landmark ROIs + detector)
    float    detector_ms = 0.0f;
    int      roi_runs = 0;
    bool     detector_ran = false;
};

class MultiBodyTracker {
public:
    struct Track {
        bool                                         occupied = false;
        uint32_t                                     body_id = 0u;
        TrackRoiState                                roi{};
        std::unique_ptr<skalitz::SkalitzPipelineCpp> pipeline;
        std::vector<uint8_t>                         mask;
        LPSCamBodySlot                               slot{};          // this frame's output (raw visibility)
        std::array<float, lm::COUNT>                 pub_vis{};       // published (held) visibility of `slot`
        LPSCamBodySlot                               last_live{};     // last frame with a real landmark result
        bool                                         has_live = false;
        bool                                         live = false;    // real landmark result this frame
        double                                       acquired_s = 0.0;
        double                                       last_seen_s = 0.0;
        skalitz::TorsoSignatureYuv                   sig{};
    };

    struct ReentryMemory {
        bool                       valid = false;
        double                     last_seen_s = 0.0;
        double                     cx = 0.5, cy = 0.5, sh_w = 0.2;
        skalitz::TorsoSignatureYuv sig{};
    };

    struct Pending {
        PersonDetection det{};
        int             hits = 0;
    };

    explicit MultiBodyTracker(int phase_limit = kPhaseLimit)
        : phase_limit_(std::clamp(phase_limit, 1, kMaxBodies)) {
        for (auto& t : tracks_) {
            t.pipeline = std::make_unique<skalitz::SkalitzPipelineCpp>();
            apply_energy_shaping(t);
            t.mask.assign(LPSCAM_MASK_BYTES, 0u);
        }
        reset();
    }

    /*
     * Limb energy shaping for every slot's pipeline (SkalitzPipelineCpp::set_energy_shaping). The tracker
     * default is identity (1, 1, 0): parity runs and other users are unchanged; LPSCamService sets its profile.
     * Stored here and applied to every pipeline the tracker owns, and kept across reset() / slot release.
     */
    void set_energy_shaping(double scale, double z_scale, double deadzone_rad, double fast_keep) {
        energy_scale_ = scale;
        energy_z_scale_ = z_scale;
        energy_deadzone_rad_ = deadzone_rad;
        energy_fast_keep_ = fast_keep;
        for (auto& t : tracks_) apply_energy_shaping(t);
    }

    int phase_limit() const { return phase_limit_; }
    const Track& track(int s) const { return tracks_[static_cast<size_t>(s)]; }
    const ReentryMemory& memory(int s) const { return memory_[static_cast<size_t>(s)]; }
    const uint8_t* private_mask(int s) const { return tracks_[static_cast<size_t>(s)].mask.data(); }
    const TrackerStats& stats() const { return stats_; }
    void clear_stats() { stats_.clear(); }
    uint32_t last_released() const { return last_released_; }
    bool fallback_mode() const { return fallback_; }

    void reset() {
        for (auto& t : tracks_) free_track(t);
        for (auto& m : memory_) m = ReentryMemory{};
        pending_.clear();
        dup_.reset();
        sched_.reset();
        id_counter_ = 0u;
        last_det_s_ = -1e9;
        loss_flag_ = false;
        has_v_off_ = false;
        v_off_ = 0.0;
        last_released_ = 0u;
        fallback_init_ = false;
        stats_.clear();
    }

    int occupied_count() const {
        int n = 0;
        for (const auto& t : tracks_) n += t.occupied ? 1 : 0;
        return n;
    }

    /*
     * Processes one frame. Returns false only when the single-body fallback path hit a backend failure (nothing
     * to publish this frame, as before the tracker). `out` gets all 4 slots (zeroed when free); `out_mask` the
     * composited 320x240 index mask (value slot + 1).
     */
    bool process(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out, uint8_t* out_mask) {
        out = TrackerOutput{};
        fallback_ = !be.detector_available() || phase_limit_ <= 1;
        const bool ok = fallback_ ? process_fallback(be, f, out) : process_multi(be, f, out);
        if (!ok) return false;

        std::array<const LPSCamBodySlot*, kMaxBodies> sp{};
        std::array<const uint8_t*, kMaxBodies> mp{};
        for (int i = 0; i < kMaxBodies; ++i) {
            auto& t = tracks_[static_cast<size_t>(i)];
            if (t.occupied && t.slot.tracked) {
                auto& o = out.slots[static_cast<size_t>(i)];
                o = t.slot;
                // Only the published output carries the held confidence; the tracker (and the mask split
                // below) works on the raw value, like the pipeline stages and the Python reference.
                for (int j = 0; j < lm::COUNT; ++j) o.landmarks[j].visibility = t.pub_vis[static_cast<size_t>(j)];
                out.tracked_mask |= 1u << i;
                sp[static_cast<size_t>(i)] = &t.slot;
                mp[static_cast<size_t>(i)] = t.mask.data();
            }
        }
        if (out_mask) compose_masks(sp, mp, out_mask);
        ++stats_.frames;
        for (int i = 0; i < kMaxBodies; ++i) stats_.body_frames += (out.tracked_mask >> i) & 1u;
        return true;
    }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    void apply_energy_shaping(Track& t) {
        if (t.pipeline) t.pipeline->set_energy_shaping(energy_scale_, energy_z_scale_, energy_deadzone_rad_, energy_fast_keep_);
    }

    void free_track(Track& t) {
        t.occupied = false;
        t.body_id = 0u;
        t.roi.reset();
        std::memset(&t.slot, 0, sizeof(t.slot));
        std::memset(&t.last_live, 0, sizeof(t.last_live));
        t.has_live = false;
        t.live = false;
        t.acquired_s = 0.0;
        t.last_seen_s = 0.0;
        t.sig = skalitz::TorsoSignatureYuv{};
        std::fill(t.mask.begin(), t.mask.end(), 0u);
    }

    /// Runs the track's Skalitz pipeline on `t.slot` (fresh backend output, or untracked to coast).
    void run_pipeline(Track& t, int s, const FrameView& f) {
        if (has_v_off_) t.pipeline->set_stereo_vertical_offset_px(v_off_);
        const auto t0 = Clock::now();
        t.pipeline->process(f.left, f.right, f.width, f.height, f.timestamp_s, t.slot, t.mask.data(), f.synthetic,
                            static_cast<uint8_t>(s + 1));
        stats_.skalitz_ms += ms_since(t0);
        v_off_ = t.pipeline->stereo_vertical_offset_px();
        has_v_off_ = true;
        if (t.slot.tracked) {
            t.slot.body_id = t.body_id;
            // A tracked (or coasted) slot always went through the confidence hold: keep the published value
            // aside and give the tracker's own consumers the raw one back.
            const auto& hold = t.pipeline->confidence_hold();
            for (int j = 0; j < lm::COUNT; ++j) {
                t.pub_vis[static_cast<size_t>(j)] = t.slot.landmarks[j].visibility;
                t.slot.landmarks[j].visibility = hold.raw(j);
            }
        }
    }

    void note_live(Track& t, const FrameView& f) {
        t.live = t.slot.tracked && !t.pipeline->person_lock().is_coasting();
        if (t.live) {
            t.last_live = t.slot;
            t.has_live = true;
            t.last_seen_s = f.timestamp_s;
            if (t.pipeline->person_lock().signature().valid) t.sig = t.pipeline->person_lock().signature();
        }
    }

    // ---- single-body fallback: the pre-tracker 1P service, bit for bit (except the monotonic body id) ----
    bool process_fallback(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        if (!fallback_init_) {
            // Entering the fallback (or first frame): slot 0 is the one permanent body slot.
            for (int i = 1; i < kMaxBodies; ++i) free_track(tracks_[static_cast<size_t>(i)]);
            fallback_init_ = true;
        }
        Track& t = tracks_[0];
        LPSCamBodySlot slot{};
        float ms = 0.0f;
        if (!be.infer_roi(f, t.roi, nullptr, slot, t.mask.data(), ms)) return false;
        ++stats_.roi_runs;
        stats_.roi_ms += ms;
        out.inference_ms = ms;
        out.roi_runs = 1;
        const bool was_occupied = t.occupied;
        t.slot = slot;
        run_pipeline(t, 0, f);
        t.occupied = t.slot.tracked != 0u;
        if (t.occupied && !was_occupied) {
            // A (re)acquisition: new Kinect-style tracking id (the body was 1 forever before the tracker).
            t.body_id = ++id_counter_;
            t.pipeline->set_body_id(t.body_id);
            t.slot.body_id = t.body_id;
            t.acquired_s = f.timestamp_s;
        }
        note_live(t, f);
        return true;
    }

    // ---- multi-body path ----
    bool process_multi(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        if (fallback_init_) {
            // Leaving the fallback: track 0 continues as an ordinary track.
            fallback_init_ = false;
        }
        const double now = f.timestamp_s;
        last_released_ = 0u;

        // Expire re-entry memories
        for (auto& m : memory_) {
            if (m.valid && now - m.last_seen_s > kReentryTtlS) m = ReentryMemory{};
        }

        int n_tracks = occupied_count();
        bool any_lost = false;
        for (const auto& t : tracks_) any_lost = any_lost || (t.occupied && !t.roi.prev_tracked);

        // 1. Person detector (gated)
        std::array<PersonDetection, kMaxDetections> dets{};
        int n_dets = 0;
        // While nobody is tracked the full-frame search (step 3b) finds the first body; the detector only adds
        // the others, so it keeps its 0.30 s cadence. A lost track among 2+ needs it to re-anchor (step 2).
        const bool can_take = n_tracks < phase_limit_;
        const bool det_due = (can_take && (now - last_det_s_ >= kDetectorIntervalS || loss_flag_)) ||
                             (any_lost && n_tracks >= 2);
        if (det_due) {
            float dms = 0.0f;
            n_dets = be.detect(f, dets.data(), kMaxDetections, dms);
            if (n_dets < 0) n_dets = 0;
            last_det_s_ = now;
            loss_flag_ = false;
            out.detector_ran = true;
            out.detector_ms = dms;
            out.inference_ms += dms;
            ++stats_.det_runs;
            stats_.det_ms += dms;
        }
        std::array<bool, kMaxDetections> used{};

        // 2. Re-anchor lost tracks (2+ tracks only) on a detection that no live track owns, near where they were
        //    lost: the detection's hip centre within reseed_radius() of the last live hip centre. Anything farther
        //    is another person (or a false hit) and goes through pending + the gate + choose_slot instead.
        std::array<int, kMaxBodies> reseed{};
        reseed.fill(-1);
        for (int s = 0; s < kMaxBodies && n_dets > 0 && n_tracks >= 2; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || t.roi.prev_tracked || !t.has_live) continue;
            const auto& lh = t.last_live.landmarks[lm::LEFT_HIP];
            const auto& rh = t.last_live.landmarks[lm::RIGHT_HIP];
            const double hx = 0.5 * (static_cast<double>(lh.x) + rh.x);
            const double hy = 0.5 * (static_cast<double>(lh.y) + rh.y);
            const double radius = reseed_radius(t.last_live, now - t.last_seen_s);
            int best = -1;
            double best_d = radius;
            for (int d = 0; d < n_dets; ++d) {
                if (used[static_cast<size_t>(d)] || suppressed_by_tracks(dets[static_cast<size_t>(d)], f, true)) continue;
                const double dd = std::hypot(dets[static_cast<size_t>(d)].kp[0][0] - hx, dets[static_cast<size_t>(d)].kp[0][1] - hy);
                if (std::isfinite(dd) && dd < best_d) { best_d = dd; best = d; }
            }
            if (best >= 0) {
                reseed[static_cast<size_t>(s)] = best;
                used[static_cast<size_t>(best)] = true;
            }
        }

        // 3. Landmarks for every occupied track (fair-share scheduled; K = number of tracks for now)
        uint32_t occupied = 0u;
        for (int s = 0; s < kMaxBodies; ++s) occupied |= (tracks_[static_cast<size_t>(s)].occupied ? 1u : 0u) << s;
        const uint32_t run = sched_.select(occupied, n_tracks);
        for (int s = 0; s < kMaxBodies; ++s) {
            Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied) continue;
            LPSCamBodySlot slot{};
            if ((run >> s) & 1u) {
                float seed[3];
                const float* seed_ptr = nullptr;
                if (reseed[static_cast<size_t>(s)] >= 0) {
                    const auto& d = dets[static_cast<size_t>(reseed[static_cast<size_t>(s)])];
                    seed[0] = d.roi_cx; seed[1] = d.roi_cy; seed[2] = d.roi_side;
                    seed_ptr = seed;
                } else if (!t.roi.prev_tracked && t.has_live && n_tracks >= 2) {
                    // Lost among 2+: keep looking where the body was (the whole frame would find the partner).
                    // A lone lost track gets the full-frame search (nullptr seed), as the single-body service did.
                    const RoiSquare r = roi_from_bbox(t.last_live.bbox, static_cast<float>(f.width), static_cast<float>(f.height));
                    seed[0] = r.cx; seed[1] = r.cy; seed[2] = r.side;
                    seed_ptr = seed;
                }
                float ms = 0.0f;
                if (!be.infer_roi(f, t.roi, seed_ptr, slot, t.mask.data(), ms)) {
                    std::memset(&slot, 0, sizeof(slot));
                    t.roi.prev_tracked = false;
                }
                ++out.roi_runs;
                out.inference_ms += ms;
                ++stats_.roi_runs;
                stats_.roi_ms += ms;
            }
            // Held (not scheduled) tracks get an untracked slot: the pipeline coasts them.
            t.slot = slot;
            run_pipeline(t, s, f);
            if (!t.slot.tracked) {
                lose_track(s);
                continue;
            }
            note_live(t, f);
        }

        // 3b. Nobody tracked at the start of the frame: the pre-tracker full-frame search into slot 0
        if (n_tracks == 0) acquire_full_frame(be, f, out);

        // 4. New bodies: detections nobody owns -> pending (2 detector hits in a row) -> gate -> slot
        if (out.detector_ran) {
            update_pending(dets, n_dets, used, f);
            acquire_confirmed(be, f, out);
        }

        // 5. Duplicate release (one person followed by two slots for 0.3 s)
        std::array<DupEntry, kMaxBodies> de{};
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || !t.slot.tracked) continue;
            de[static_cast<size_t>(s)].present = true;
            de[static_cast<size_t>(s)].coasting = !t.live;
            de[static_cast<size_t>(s)].stereo = t.slot.depth_source == LPSCAM_DEPTH_STEREO;
            de[static_cast<size_t>(s)].acquired_s = t.acquired_s;
            de[static_cast<size_t>(s)].slot = &t.slot;
        }
        const uint32_t rel = dup_.update(de, now);
        for (int s = 0; s < kMaxBodies; ++s) {
            if ((rel >> s) & 1u) {
                release_track(s, /*remember=*/false);
            }
        }
        last_released_ = rel;

        // 6. Mask ownership (2+ bodies only). A crossover (bbox IoU > 0.45) does not force a detector run: its
        //    output only re-anchors lost tracks and feeds pending acquisitions, neither of which helps two live
        //    tracks at the limit. Re-seeding live tracks from it is future work (crop_scheduler crossover).
        n_tracks = occupied_count();
        if (n_tracks >= 2) {
            for (int s = 0; s < kMaxBodies; ++s) {
                Track& t = tracks_[static_cast<size_t>(s)];
                if (t.occupied && t.slot.tracked) owner_.apply(t.slot, t.mask.data());
            }
        }
        return true;
    }

    /// Search radius (normalized) around a lost track's last live hip centre for re-anchoring on a detection.
    static double reseed_radius(const LPSCamBodySlot& last_live, double coast_s) {
        const ShoulderCentre c = shoulder_centre(last_live);
        const double base = (std::max)(kReseedMinRadius, kReseedReach * (c.ok ? c.w : 0.0));
        const double grow = kReseedGrowthPerS * std::clamp(std::isfinite(coast_s) ? coast_s : 0.0, 0.0, 2.0);
        return (std::min)(kReseedMaxRadius, base + grow);
    }

    /*
     * Nobody is tracked: the single-body service's step, unchanged, on slot 0 (full-frame landmark crop, the
     * slot-0 pipeline fed every frame, no gate, no detector confirmation). A tracked result takes slot 0 with a
     * new body id. A backend failure is "nobody this frame" (the multi path always publishes).
     */
    void acquire_full_frame(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        Track& t = tracks_[0];
        LPSCamBodySlot slot{};
        float ms = 0.0f;
        if (!be.infer_roi(f, t.roi, nullptr, slot, t.mask.data(), ms)) {
            std::memset(&slot, 0, sizeof(slot));
            t.roi.prev_tracked = false;
        }
        ++out.roi_runs;
        out.inference_ms += ms;
        ++stats_.roi_runs;
        stats_.roi_ms += ms;
        t.slot = slot;
        run_pipeline(t, 0, f);
        if (!t.slot.tracked) {
            std::memset(&t.slot, 0, sizeof(t.slot));
            return;
        }
        t.occupied = true;
        t.body_id = ++id_counter_;
        t.pipeline->set_body_id(t.body_id);
        t.slot.body_id = t.body_id;
        t.acquired_s = f.timestamp_s;
        memory_[0] = ReentryMemory{};
        dup_.forget_slot(0);
        sched_.on_acquire(0);
        note_live(t, f);
    }

    /// Body-sized box of a detection: square on the hip centre with the full-body radius |kp1 - kp0|.
    static void detection_body_box(const PersonDetection& d, const FrameView& f, float out[4]) {
        const float w = static_cast<float>(f.width), h = static_cast<float>(f.height);
        const float r = 0.5f * d.roi_side / detector::kRoiScale;
        out[0] = (d.roi_cx - r) / w; out[2] = (d.roi_cx + r) / w;
        out[1] = (d.roi_cy - r) / h; out[3] = (d.roi_cy + r) / h;
    }

    /// A detection on an already tracked body: IoU > 0.3 with its bbox, or its hip centre inside that bbox.
    bool suppressed_by_tracks(const PersonDetection& d, const FrameView& f, bool live_only) const {
        float db[4];
        detection_body_box(d, f, db);
        for (const auto& t : tracks_) {
            if (!t.occupied) continue;
            if (live_only && !t.roi.prev_tracked) continue;
            const float* b = t.slot.tracked ? t.slot.bbox : t.last_live.bbox;
            if (bbox_iou(db, b) > kSuppressIou) return true;
            if (d.kp[0][0] >= b[0] && d.kp[0][0] <= b[2] && d.kp[0][1] >= b[1] && d.kp[0][1] <= b[3]) return true;
        }
        return false;
    }

    void update_pending(const std::array<PersonDetection, kMaxDetections>& dets, int n_dets,
                        const std::array<bool, kMaxDetections>& used, const FrameView& f) {
        std::vector<Pending> next;
        for (int d = 0; d < n_dets; ++d) {
            if (used[static_cast<size_t>(d)]) continue;
            const PersonDetection& det = dets[static_cast<size_t>(d)];
            if (suppressed_by_tracks(det, f, false)) continue;
            float db[4];
            detection_body_box(det, f, db);
            int hits = 1;
            for (auto& p : pending_) {
                if (p.hits <= 0) continue;
                float pb[4];
                detection_body_box(p.det, f, pb);
                const float dist = std::hypot(det.kp[0][0] - p.det.kp[0][0], det.kp[0][1] - p.det.kp[0][1]);
                if (bbox_iou(db, pb) > kPendingMatchIou || dist < kPendingMatchDist) {
                    hits = p.hits + 1;
                    p.hits = 0;   // consumed: one detection continues one pending candidate
                    break;
                }
            }
            next.push_back(Pending{ det, hits });
        }
        pending_ = std::move(next);   // candidates not seen on this detector run restart (hits in a row)
    }

    void acquire_confirmed(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        std::stable_sort(pending_.begin(), pending_.end(),
                         [](const Pending& a, const Pending& b) { return a.det.score > b.det.score; });
        std::vector<Pending> keep;
        for (auto& p : pending_) {
            if (p.hits < kConfirmHits) { keep.push_back(p); continue; }
            if (occupied_count() >= phase_limit_) { keep.push_back(p); continue; }
            if (suppressed_by_tracks(p.det, f, false)) continue;   // an earlier acquisition this frame took it

            TrackRoiState roi{};
            LPSCamBodySlot slot{};
            float ms = 0.0f;
            const float seed[3] = { p.det.roi_cx, p.det.roi_cy, p.det.roi_side };
            uint8_t* scratch = scratch_mask();
            const bool ok = be.infer_roi(f, roi, seed, slot, scratch, ms);
            ++out.roi_runs;
            out.inference_ms += ms;
            ++stats_.roi_runs;
            stats_.roi_ms += ms;
            if (!ok || !slot.tracked) continue;
            if (!candidate_acceptable(slot, f)) continue;

            const int s = choose_slot(slot, f);
            if (s < 0) { keep.push_back(p); continue; }
            Track& t = tracks_[static_cast<size_t>(s)];
            free_track(t);
            t.occupied = true;
            t.body_id = ++id_counter_;
            t.roi = roi;
            t.acquired_s = f.timestamp_s;
            std::memcpy(t.mask.data(), scratch, LPSCAM_MASK_BYTES);
            t.pipeline->reset();
            t.pipeline->set_body_id(t.body_id);
            memory_[static_cast<size_t>(s)] = ReentryMemory{};
            dup_.forget_slot(s);
            sched_.on_acquire(s);
            t.slot = slot;
            run_pipeline(t, s, f);
            if (!t.slot.tracked) {
                free_track(t);
                sched_.on_release(s);
                continue;
            }
            note_live(t, f);
        }
        pending_ = std::move(keep);
    }

    /// Plausibility gate (strict when another body is already tracked) + not a second pose on a tracked body.
    bool candidate_acceptable(const LPSCamBodySlot& slot, const FrameView& f) const {
        const bool others = occupied_count() > 0;
        // The first body uses the tracking gate: the pre-tracker 1P service accepted any pose (regression guard);
        // a newcomer next to a tracked dancer must pass the strict empty-slot gate of player_reid.py.
        if (!evaluate_plausibility(slot, static_cast<int>(f.width), static_cast<int>(f.height), others).ok) return false;
        const ShoulderCentre c = shoulder_centre(slot);
        for (const auto& t : tracks_) {
            if (!t.occupied || !t.slot.tracked) continue;
            const ShoulderCentre k = shoulder_centre(t.slot);
            if (c.ok && k.ok && std::fabs(c.x - k.x) < kSuppressShoulderDx) return false;
            if (partial_pose_inside(slot, t.slot)) return false;
        }
        return true;
    }

    /// Old slot when the re-entry signature matches (cost < neutral), else the lowest free slot under the limit.
    int choose_slot(const LPSCamBodySlot& slot, const FrameView& f) const {
        double cx, cy, shw;
        torso_features(slot, cx, cy, shw);
        skalitz::TorsoSignatureYuv sig{};
        if (f.right && f.width >= 16u && f.height >= 16u) {
            sig = skalitz::TorsoSignatureYuv::extract_from_yuy2(f.right, f.width, f.height, slot);
        }
        int best = -1;
        double best_cost = kReentryNeutralCost;
        int lowest = -1;
        for (int s = 0; s < kMaxBodies; ++s) {
            if (tracks_[static_cast<size_t>(s)].occupied) continue;
            if (lowest < 0) lowest = s;
            const ReentryMemory& m = memory_[static_cast<size_t>(s)];
            if (!m.valid || !m.sig.valid || !sig.valid) continue;
            const double cost = reentry_cost(cx, cy, shw, m.cx, m.cy, m.sh_w, m.sig.similarity(sig));
            if (cost < best_cost) { best_cost = cost; best = s; }
        }
        return best >= 0 ? best : lowest;
    }

    uint8_t* scratch_mask() {
        if (scratch_.size() != LPSCAM_MASK_BYTES) scratch_.assign(LPSCAM_MASK_BYTES, 0u);
        return scratch_.data();
    }

    void lose_track(int s) {
        release_track(s, /*remember=*/true);
        loss_flag_ = true;
    }

    void release_track(int s, bool remember) {
        Track& t = tracks_[static_cast<size_t>(s)];
        if (remember && t.has_live) {
            ReentryMemory& m = memory_[static_cast<size_t>(s)];
            m.valid = true;
            m.last_seen_s = t.last_seen_s;
            torso_features(t.last_live, m.cx, m.cy, m.sh_w);
            m.sig = t.sig;
        } else if (!remember) {
            memory_[static_cast<size_t>(s)] = ReentryMemory{};
        }
        free_track(t);
        // A lost body keeps its pipeline state (the identity lock, as the single-body service did when nobody was
        // tracked): slot 0 continues it in the full-frame search, a detector acquisition resets it. A duplicate
        // release drops it.
        if (!remember) t.pipeline->reset();
        dup_.forget_slot(s);
        sched_.on_release(s);
    }

    std::array<Track, kMaxBodies>         tracks_;
    std::array<ReentryMemory, kMaxBodies> memory_{};
    std::vector<Pending>                  pending_;
    DuplicateReleaser                     dup_;
    FairShareScheduler                    sched_;
    MaskOwnership                         owner_;
    std::vector<uint8_t>                  scratch_;
    TrackerStats                          stats_{};

    int      phase_limit_ = kPhaseLimit;
    uint32_t id_counter_ = 0u;
    double   last_det_s_ = -1e9;
    bool     loss_flag_ = false;
    bool     has_v_off_ = false;
    double   v_off_ = 0.0;
    bool     fallback_ = false;
    bool     fallback_init_ = false;
    uint32_t last_released_ = 0u;
    // Limb energy shaping applied to every pipeline (identity by default; see set_energy_shaping)
    double   energy_scale_ = 1.0;
    double   energy_z_scale_ = 1.0;
    double   energy_deadzone_rad_ = 0.0;
    double   energy_fast_keep_ = 0.4;
};

} // namespace mbt
} // namespace lpscam
