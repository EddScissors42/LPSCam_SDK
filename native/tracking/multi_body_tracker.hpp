/*
 * LPSCamService — Multi-Body Tracker (1P..4P, elastic) on the body thread (pure C++20, no ONNX Runtime, no Win32)
 *
 * Owns up to LPSCAM_MAX_BODIES body tracks. Each track has its own landmark crop state (TrackRoiState), its own
 * Skalitz pipeline (smoothing, stereo depth, coasting, identity gate, mask refiner), a private 320x240 mask and a
 * body id. One landmark ONNX session and one person detector serve all of them through BodyInferenceBackend.
 *
 * Ported from the Python 1P-4P engine (LegacyPSCam_Sensor/skalitz):
 *   - second_player_probe.py   probe every 0.30 s in a picture without the known dancers, two hits in a row confirm a
 *                              newcomer
 *   - player_reid.py           _evaluate_plausibility on every pose (strict in an empty room and for newcomers, looser
 *                              for tracked bodies), pose NMS, 15 s re-entry memory + re-entry cost, detection-to-dancer
 *                              association and the post-crossover swap audit (skalitz_cpp/person_lock.hpp)
 *   - game_slots.py            _release_duplicate_slots (one person followed by two slots for 0.3 s)
 *   - crop_scheduler.py        fair-share crop credits: 3 and 4 dancers share the landmark runs that fit into a frame.
 *                              A crossover gives everybody in it a run instead of Python's full-picture pass
 *   - body_mask.py             fast mask: temporal probability EMA, split between overlapping dancers
 *   - body_mask.py (accurate)  mask ownership: keep components anchored to the body's own landmarks
 *   - player_slot.py           compose_player_index_mask (paint far -> near, value slot + 1)
 * Every plausible body is tracked here. Which of them are players, and which player, is decided after this
 * (player_gate.hpp). It says back who only watches: they get a landmark run on every 4th frame.
 *
 * Per frame, for the tracked bodies: landmarks on the crops -> plausibility gate -> pose NMS -> association (detections
 * may change track, or two tracks exchange what follows a body) -> silhouette -> that body's pipeline.
 * A body whose crop gave nothing usable is coasted (450 ms, 650 ms while it overlaps another one). A body that got no
 * run because others were due is held: its pose is projected to this frame (SkalitzPipelineCpp::hold).
 *
 * Rules:
 *   - Slots are stable: a body keeps its slot until it is lost (coasting expired) or released as a duplicate.
 *     A body returning within 15 s with a matching torso signature gets its old slot back, otherwise the lowest
 *     free slot. body_id is monotonic (++counter per acquisition, like the Kinect TrackingId).
 *   - Elastic: the landmark model runs only for occupied slots, once per frame for one or two bodies; three and four
 *     share as many runs as fit into 1/30 s (2 at least). The detector runs only while a slot can still be
 *     taken (tracks < limit) every 0.30 s (0.60 s in a calm scene with 2+ bodies) and on the frame after a loss, and
 *     while one of 2+ tracks is lost (to re-anchor it on a nearby detection).
 *   - A body nobody recognises does not get a new slot while a dancer is out of view or was lost less than 3 s ago:
 *     where that dancer was lost they get the slot back whatever they look like, elsewhere they wait. Players would
 *     change place in the game otherwise (player 2 turns round, is lost and comes back as player 3).
 *   - 1P regression guard: while nobody is tracked the pre-tracker search runs every frame (full-frame landmark
 *     crop into slot 0, no confirmation, the slot-0 pipeline fed every frame), and a lone track that is lost is
 *     searched on the full frame again, as before. The detector only adds the 2nd and later bodies. The first body
 *     passes Python's empty-room gate; near where a dancer was lost in the last 6 s the tracking gate is enough.
 *   - A lone body never changes slot, whatever its appearance memory says.
 *   - No detector model (or limit 1): the single-body behaviour that predates this tracker (slot 0, full-frame
 *     search while nobody is tracked, no ownership, mask value 1) plus the same gate and silhouette.
 *   - With one body the published mask is not touched by the ownership step.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "../include/lpscam.h"
#include "../skalitz_cpp/skalitz_pipeline.hpp"
#include "body_plausibility.hpp"
#include "hide_bodies.hpp"
#include "pose_detector_math.hpp"
#include "track_roi_state.hpp"

namespace lpscam {
namespace mbt {

namespace lm = skalitz::lm;

/// ABI ceiling (LPSCamBodyFrame::bodies[4]). Never changes without an ABI bump.
inline constexpr int kMaxBodies = static_cast<int>(LPSCAM_MAX_BODIES);
/// Bodies tracked at once unless the owner asks for less (LPSCamService: LPSCAM_MAX_PLAYERS).
inline constexpr int kPhaseLimit = kMaxBodies;

inline constexpr double kDetectorIntervalS  = 0.30;   // SOLO_2P_PROBE_INTERVAL_S
inline constexpr double kDetectorCalmS      = 0.60;   // 2+ dancers, nobody lost lately, nobody waiting: a third is rare
inline constexpr double kDetectorSlowFactor = 2.0;    // quality level 1: search for a new body, in a calm scene
inline constexpr double kLostSearchSlowS    = 0.10;   // quality level 1: search for a lost one (level 0: every frame)
inline constexpr int    kConfirmHits        = 2;      // SOLO_2P_PROBE_CONFIRM,
inline constexpr double kPendingS           = 1.05;   //   not in a row: with several people in view the network shows now one, now another
inline constexpr int    kMaxDetections      = 6;
inline constexpr float  kPendingMatchIou    = 0.30f;
inline constexpr float  kPendingMatchDist   = 0.10f;  // normalized hip-centre distance
inline constexpr float  kSuppressIou        = 0.30f;
inline constexpr float  kSuppressShoulderDx = 0.20f;  // _probe_newcomers: abs(c - x) >= 0.20
// Four people in a row stand 0.16-0.20 apart. Whoever is found in a picture from which the tracked bodies were wiped is
// somebody else, and it is enough that their hips and shoulders are not in the same place (in shoulder widths).
inline constexpr double kApartHipMin        = 0.08;
inline constexpr double kApartHip           = 0.8;
inline constexpr double kApartShouldersMin  = 0.10;
inline constexpr double kApartShoulders     = 1.0;
// 3 and 4 dancers: landmark runs per frame (crop_scheduler.py runs 2 of them)
inline constexpr double kStallS             = 0.50;   // no frame for this long: nobody waits for a turn on the next one
inline constexpr double kRunBudgetMs        = 26.0;   // of the 33.3 ms of a frame; stereo, filters and masks need the rest
inline constexpr int    kMinSharedRuns      = 2;
inline constexpr double kCrossMin           = 0.13;   // two dancers this close (or 1.5 shoulder widths) get a run on
inline constexpr double kCrossShoulders     = 1.5;    //   every frame, or their poses could be given to the wrong one
inline constexpr double kWatcherShare       = 0.25;   // somebody who only watches: a run on every 4th frame
inline constexpr double kDetectorFullS      = 1.0;    // every slot taken, but one of them by somebody who never moves
// A detection that was refused again at the same place is not worth a landmark run every 0.6 s
inline constexpr int    kRefusedFree        = 2;      // refusals without a wait
inline constexpr int    kRefusedPlainFree   = 8;      // the same for a body in plain view that only is too narrow (sideways, arms up)
inline constexpr double kPlainViewScore     = 10.0;   // of 13: every limb in view
inline constexpr double kRefusedWaitS       = 1.0;    // then 1 s, 2 s, 2 s...
inline constexpr double kRefusedMaxWaitS    = 2.0;
inline constexpr double kRefusedForgetS     = 5.0;
inline constexpr double kReentryTtlS        = 15.0;   // LongTermIdentityProfile.REENTRY_MEMORY_TTL_S
inline constexpr double kOwnDancerS        = 2.0;    // a track this old followed somebody of its own
inline constexpr double kSamePerson        = 0.70;   // a black and a white shirt are 0.65 alike on this scale, the same one
                                                     //   0.8 to 1 (IdentityGateCpp::kColorThresh)
inline constexpr double kReserveS          = 3.0;    // the place of a dancer just lost waits this long for them
inline constexpr double kHandoverMin       = 0.12;   // ADMIT_HANDOVER_REACH: whoever shows up this close to where they were
inline constexpr double kHandover          = 1.5;    //   lost (or 1.5 shoulder widths) is them, however different they look
// The crop of a dancer who left shows whoever is behind them, on the sofa for example, and the crop of a dancer somebody
// walks past of shows that person. A pose whose place (torso lengths) or scale changes like no body does is somebody else.
// At the limits below the clothes have to be other ones too (kOtherLook); twice as far, or a scale half as far again, is
// enough whatever they wear. The same dancer, frame to frame: 0.42 and 1.10 times on 99.9 % of 4000 looks, and 1.18 times
// after being hidden for a moment; clothes 0.95 alike on 95 %. Other people are often 0.8 to 0.9 alike, and somebody half a
// metre in front of a dancer is 1.25 to 2 times as large.
inline constexpr double kKnownLookS        = 1.0;    // it takes this long to learn a look
inline constexpr double kOtherJump         = 0.45;   // torso lengths from one frame to the next,
inline constexpr double kMovesOn           = 2.0;    //   and this much more for every second without a look
inline constexpr double kOtherScale        = 1.15;   // times as large or as small as on the last look,
inline constexpr double kOtherMeanScale    = 1.25;   //   or as lately: 1.27 at most on 99.9 %
inline constexpr double kNearsOn           = 0.1;    //   and this much more for every second
inline constexpr double kOtherLook         = 0.85;
// Or it is a dancer who is missing and comes out from behind this one: a smaller step, and more like them than like this one
inline constexpr double kOtherStep         = 0.20;
inline constexpr double kOtherStepScale    = 1.08;
inline constexpr double kChangeS           = 0.5;    //   (or no step at all, but other clothes since a moment ago)
inline constexpr double kMoreLike          = 0.15;
inline constexpr double kInLine            = 1.2;    // shoulder widths: nearer than this one dancer can hide the other
inline constexpr double kLessLike          = 0.05;   // whoever has a dancer's number gives it back to one this much more like them
inline constexpr double kOtherSize         = 1.30;   // who was lost and who shows up: one person up to this scale apart,
inline constexpr double kOtherSizeLater    = 0.25;   //   and this much more for every second after the first three,
inline constexpr double kOtherSizeMost     = 2.0;    //   up to this
inline constexpr int    kScaleLooks        = 4;      // the first look at a body found in the whole picture can be 1.7 times off
inline constexpr double kScaleS            = 0.3;    // a scale is the mean over about this long
inline constexpr double kKnowAgainS        = 3.0;    // somebody new is compared with the missing dancers for this long
inline constexpr double kLookAgainS        = 0.10;   // a lone dancer just missed is looked for in the same place first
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
inline constexpr double kFreshS             = 0.30;   // SOLO_2P_FRESH_S: a dancer seen this recently is "in view"
inline constexpr double kWarmReacquireS     = 6.0;    // WARM_REACQUIRE_S
inline constexpr double kWarmRadiusBase     = 0.20;
inline constexpr double kWarmRadiusPerS     = 0.20;
inline constexpr double kWarmRadiusMax      = 0.45;
inline constexpr double kCreditCap          = 2.0;
inline constexpr double kCreditCost         = 1.0;
inline constexpr float  kOwnerMinVis        = 0.25f;  // body_mask.py anchor landmarks: min(vis, pres) >= 0.25
inline constexpr int    kOwnerPatchHalf     = 4;      // 9x9 patch
inline constexpr int    kOwnerMinArea       = 12;
inline constexpr int    kOwnerFallbackArea  = 60;
inline constexpr double kOwnerBboxPad       = 0.10;
inline constexpr double kEmptyRoomAfterS    = 5.0;    // nobody for this long: search less often
inline constexpr double kEmptyRoomSearchS   = 0.1;

// ============================================================================
// Inference backend seam (ONNX in the service, synthetic in tests / --test-synthetic-bodies)
// ============================================================================
struct FrameView {
    const uint8_t* left = nullptr;    // stereo partner plane (YUY2), may be null
    const uint8_t* right = nullptr;   // BlazePose plane (YUY2)
    uint32_t       width = 0;
    uint32_t       height = 0;
    double         timestamp_s = 0.0;
    double       (*now_s)() = nullptr; // clock of timestamp_s: the frame age for the latency prediction (null = off)
    bool           synthetic = false; // synthetic video: no stereo, no identity gate (SkalitzPipelineCpp)
    // Set by the tracker: bodies it already follows and this run must not see, and the one it is for (if any)
    std::array<const LPSCamBodySlot*, kMaxBodies> known{};
    int                   n_known = 0;
    const LPSCamBodySlot* self = nullptr;
    HiddenBodies hidden() const { return { known.data(), n_known, self }; }
};

class BodyInferenceBackend {
public:
    virtual ~BodyInferenceBackend() = default;
    virtual bool detector_available() const = 0;
    /// People on the frame (sorted by score). Returns the count, or -1 on error. `ms` = detector run time.
    virtual int detect(const FrameView& f, PersonDetection* out, int max_out, float& ms) = 0;
    /*
     * Optional: a detector that runs next to the body loop (background_detector.hpp). The tracker then never calls
     * detect(). start_detection() returns at once (false = the last run is not over); poll_detection() gives what
     * detect() would have, once and one or two frames later, or kDetectionPending.
     */
    static constexpr int kDetectionPending = -2;
    virtual bool detects_in_background() const { return false; }
    virtual bool start_detection(const FrameView&) { return false; }
    virtual int poll_detection(const FrameView&, PersonDetection*, int, float&) { return kDetectionPending; }
    /// One body's landmarks (see OnnxPoseBackend::infer_roi). False only on a backend failure.
    virtual bool infer_roi(const FrameView& f, TrackRoiState& roi, const float* seed_roi, LPSCamBodySlot& slot,
                           uint8_t* private_mask, float& ms) = 0;
    /// Person probability of the last infer_roi (80x60 row-major, full frame: skalitz::SilhouetteGrid), or null when
    /// the backend has none (the binary `private_mask` is then used as it is, without temporal smoothing or split).
    virtual const float* mask_probability() const { return nullptr; }
};

// ============================================================================
// Pure helpers (unit-tested against the Python reference through parity_cli)
// ============================================================================
/*
 * Joint confidence as Python reads it (_LandmarkReader.joint, extract_joints_2d): min(visibility, presence) in
 * [0, 1]. Applied to a detection right before the filters; the plausibility gate and the identity features read the
 * raw visibility, as Python does.
 */
inline void fold_presence(LPSCamBodySlot& s) {
    for (auto& l : s.landmarks) {
        const float c = (std::min)(l.visibility, l.presence);
        l.visibility = (std::isfinite(l.visibility) && std::isfinite(l.presence)) ? std::clamp(c, 0.0f, 1.0f) : 0.0f;
    }
}

// ============================================================================
// Pose NMS (player_reid.suppress_duplicate_poses): two crops that settled on one person give one detection
// ============================================================================
struct TorsoGeometry {
    bool   ok = false;
    double cx = 0.0, cy = 0.0, sh_cx = 0.0, sh_cy = 0.0, sh_w = 0.0;
    std::array<double, 4> box{};

    static constexpr int kCore[5] = { lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_HIP, lm::RIGHT_HIP };
    static constexpr int kLimb[4] = { lm::LEFT_ELBOW, lm::RIGHT_ELBOW, lm::LEFT_WRIST, lm::RIGHT_WRIST };

    static TorsoGeometry of(const LPSCamBodySlot& s) {
        TorsoGeometry g;
        const auto& a = s.landmarks[lm::LEFT_SHOULDER];
        const auto& b = s.landmarks[lm::RIGHT_SHOULDER];
        const auto& c = s.landmarks[lm::LEFT_HIP];
        const auto& d = s.landmarks[lm::RIGHT_HIP];
        g.sh_cx = 0.5 * (static_cast<double>(a.x) + b.x);
        g.sh_cy = 0.5 * (static_cast<double>(a.y) + b.y);
        g.sh_w = (std::max)(0.04, std::hypot(static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y));
        double x0 = (std::min)(a.x, b.x), x1 = (std::max)(a.x, b.x), y0 = (std::min)(a.y, b.y), y1 = (std::max)(a.y, b.y);
        double hcx = g.sh_cx, hcy = (std::min)(0.95, g.sh_cy + g.sh_w * 1.35);
        if ((std::max)(c.visibility, d.visibility) >= 0.20) {
            hcx = 0.5 * (static_cast<double>(c.x) + d.x);
            hcy = 0.5 * (static_cast<double>(c.y) + d.y);
            x0 = (std::min)({ x0, static_cast<double>(c.x), static_cast<double>(d.x) });
            x1 = (std::max)({ x1, static_cast<double>(c.x), static_cast<double>(d.x) });
            y0 = (std::min)({ y0, static_cast<double>(c.y), static_cast<double>(d.y) });
            y1 = (std::max)({ y1, static_cast<double>(c.y), static_cast<double>(d.y) });
        } else {
            y0 = (std::min)(y0, hcy);
            y1 = (std::max)(y1, hcy);
        }
        g.cx = 0.5 * (g.sh_cx + hcx);
        g.cy = 0.5 * (g.sh_cy + hcy);
        const double pad = (std::max)(0.02, g.sh_w * 0.15);
        g.box = { (std::max)(0.0, x0 - pad), (std::max)(0.0, y0 - 0.02), (std::min)(1.0, x1 + pad), (std::min)(1.0, y1 + 0.02) };
        g.ok = std::isfinite(g.cx) && std::isfinite(g.cy) && std::isfinite(g.sh_w);
        return g;
    }
};

/// True when `cur` is a second pose on the person of `ref`. `extra` = more poses than dancers seen just now.
inline bool is_duplicate_pose(const LPSCamBodySlot& cur, const LPSCamBodySlot& ref, bool extra) {
    const TorsoGeometry g = TorsoGeometry::of(cur), r = TorsoGeometry::of(ref);
    if (!g.ok || !r.ok) return false;
    std::array<double, 9> d{};
    int n = 0;
    const auto collect = [&](int j, float min_vis) {
        const auto& p = cur.landmarks[j];
        const auto& q = ref.landmarks[j];
        if (!(p.visibility >= min_vis) || !(q.visibility >= min_vis)) return;
        const double v = std::hypot(static_cast<double>(p.x) - q.x, static_cast<double>(p.y) - q.y);
        if (std::isfinite(v)) d[static_cast<size_t>(n++)] = v;
    };
    const auto median = [&](double fallback) {
        if (n == 0) return fallback;
        std::array<double, 9> s = d;
        std::sort(s.begin(), s.begin() + n);
        const size_t h = static_cast<size_t>(n / 2);
        return (n % 2) ? s[h] : 0.5 * (s[h - 1] + s[h]);
    };
    const double torso_dist = std::hypot(g.cx - r.cx, g.cy - r.cy);
    const double sh_dist = std::hypot(g.sh_cx - r.sh_cx, g.sh_cy - r.sh_cy);
    const double iou = skalitz::identity_bbox_iou(g.box, r.box);
    for (int j : TorsoGeometry::kCore) collect(j, 0.15f);
    const double core = median(torso_dist);
    if (extra) {
        const double w = (std::max)(0.06, 0.5 * (g.sh_w + r.sh_w));
        return (torso_dist < (std::max)(0.042, 0.45 * w) && sh_dist < (std::max)(0.046, 0.50 * w)) ||
               (iou > 0.55 && core < (std::max)(0.046, 0.48 * w));
    }
    for (int j : TorsoGeometry::kLimb) collect(j, 0.20f);
    return torso_dist < 0.032 && sh_dist < 0.032 && iou > 0.72 && median(core) < 0.042;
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

/// Middle and length of the torso, in picture heights. `aspect` = width / height of the picture.
struct Torso { double x = 0.0, y = 0.0, len = 0.0; };
inline Torso torso_of(const LPSCamBodySlot& b, double aspect) {
    const auto middle = [&](int i, int j) {
        const auto &p = b.landmarks[i], &q = b.landmarks[j];
        return std::pair(0.5 * (static_cast<double>(p.x) + q.x) * aspect, 0.5 * (static_cast<double>(p.y) + q.y));
    };
    const auto [sx, sy] = middle(lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER);
    const auto [hx, hy] = middle(lm::LEFT_HIP, lm::RIGHT_HIP);
    return { 0.5 * (sx + hx), 0.5 * (sy + hy), std::hypot(sx - hx, sy - hy) };
}
/// Picture heights per metre where this body is, from all its landmarks: the network's metres against the places in the
/// picture. Goes up when they come nearer; turning, bending and raised arms hardly change it. 0 = unknown.
inline double body_scale(const LPSCamBodySlot& b, double aspect) {
    const auto &l = b.landmarks[lm::LEFT_HIP], &r = b.landmarks[lm::RIGHT_HIP];
    const auto &wl = b.world_landmarks[lm::LEFT_HIP], &wr = b.world_landmarks[lm::RIGHT_HIP];
    const double x = 0.5 * (static_cast<double>(l.x) + r.x) * aspect, y = 0.5 * (static_cast<double>(l.y) + r.y);
    const double u = 0.5 * (static_cast<double>(wl.x) + wr.x), v = 0.5 * (static_cast<double>(wl.y) + wr.y);
    double both = 0.0, metres = 0.0;
    for (int i = 0; i < lm::COUNT; ++i) {
        if (i > 0 && i < lm::LEFT_SHOULDER) continue;   // one point for the head
        const double m = std::hypot(b.world_landmarks[i].x - u, b.world_landmarks[i].y - v);
        both += std::hypot(b.landmarks[i].x * aspect - x, b.landmarks[i].y - y) * m;
        metres += m * m;
    }
    return metres > 1e-6 && std::isfinite(both / metres) ? both / metres : 0.0;
}
/// Scales one body can have a moment apart (an unknown one fits everybody).
inline bool same_size(double a, double b, double limit = kOtherSize) {
    return !(a > 0.0 && b > 0.0) || (std::max)(a, b) < limit * (std::min)(a, b);
}
/// kOtherSize for somebody who was last seen `away` seconds ago.
inline double size_limit(double away) { return std::clamp(kOtherSize + kOtherSizeLater * (away - 3.0), kOtherSize, kOtherSizeMost); }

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
    void next(int s) { credit_[static_cast<size_t>(s)] = kCreditCap; }   // first in the queue
    double credit(int s) const { return credit_[static_cast<size_t>(s)]; }

    /// Each occupied track earns K/n (capped at kCreditCap); the K richest with >= 1 credit run and pay 1.
    /// `always` = tracks that must run on this frame: the others share what is left, one run at least.
    /// `watchers` want kWatcherShare of a run per frame, everybody else one: nobody earns more than they want.
    uint32_t select(uint32_t occupied, int runs_k, uint32_t always = 0u, uint32_t watchers = 0u) {
        always &= occupied;
        if (always != 0u) {
            for (int i = 0; i < kMaxBodies; ++i) {
                if ((always >> i) & 1u) { credit_[static_cast<size_t>(i)] = kCreditCost; --runs_k; }
            }
            return always | select(occupied & ~always, (std::max)(1, runs_k), 0u, watchers);
        }
        watchers &= occupied;
        int n = 0;
        double wanted = 0.0;
        for (int i = 0; i < kMaxBodies; ++i) {
            n += (occupied >> i) & 1u;
            wanted += ((watchers >> i) & 1u) ? kWatcherShare : static_cast<double>((occupied >> i) & 1u);
        }
        if (n == 0 || runs_k <= 0) return 0u;
        const double add = watchers ? (std::min)(1.0, runs_k / wanted) : static_cast<double>(runs_k) / static_cast<double>(n);
        std::array<int, kMaxBodies> order{};
        int m = 0;
        for (int i = 0; i < kMaxBodies; ++i) {
            if (!((occupied >> i) & 1u)) continue;
            const double earned = ((watchers >> i) & 1u) ? add * kWatcherShare : add;
            credit_[static_cast<size_t>(i)] = (std::min)(kCreditCap, credit_[static_cast<size_t>(i)] + earned);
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
    double   mask_ms = 0.0;      // silhouettes: build + refine + ownership + composition (refine is in skalitz_ms too)
    uint32_t body_frames = 0;    // sum over frames of the tracked bodies
    uint32_t implausible = 0;    // poses rejected by the plausibility gate
    uint32_t duplicate_poses = 0;  // second poses on one person (pose NMS)
    uint32_t identity_swaps = 0;   // post-crossover audits that gave two dancers their slots back
    void clear() { *this = TrackerStats{}; }
};

struct TrackerOutput {
    std::array<LPSCamBodySlot, kMaxBodies> slots{};
    uint32_t tracked_mask = 0u;
    float    inference_ms = 0.0f;   // sum of this frame's backend runs (landmark ROIs + detector)
    float    detector_ms = 0.0f;
    int      roi_runs = 0;
    bool     detector_ran = false;
    // For player_gate.hpp, by slot:
    uint32_t seen_mask = 0u;        // a real pose on this frame
    uint32_t waiting_mask = 0u;     // no landmark run on this frame because others were due
    uint32_t returned_mask = 0u;    // on this frame found to hold somebody who had left, most often this same slot
    uint32_t other_mask = 0u;       // taken on this frame by somebody else than the dancer who was lost in the same place
    std::array<uint32_t, kMaxBodies> less_like{};   // by slot in returned_mask: the others in view who look less like that person
    std::array<int, kMaxBodies>      was_in{};      // by slot in returned_mask: the slot that person had left
    std::array<double, kMaxBodies>   scale{};       // body_scale lately, 0 = not known yet
    std::array<const LPSCamBodySlot*, kMaxBodies> raw{};   // poses with the raw confidences, until the next process()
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
        bool                                         held = false;    // no run on this frame on purpose, pose projected
        double                                       acquired_s = 0.0;
        double                                       last_seen_s = 0.0;
        skalitz::TorsoSignatureYuv                   sig{};
        double                                       own_look_s = -1e9;   // last time they looked like `sig`
        bool                                         returned = false;   // came back to this slot: somebody of its own
        bool                                         stranger = false;   // found beside others, and nobody recognised them yet
        bool                                         other = false;   // out of view, and their crop showed somebody else
        Torso                                        torso{};            // of `last_live`
        LPSCamBodySlot                               raw{};              // this frame's pose, before the pipeline: where the body is now
        double                                       raw_scale = 0.0;    //   and its body_scale
        double                                       scale = 0.0;        //   and of `last_live`
        double                                       mean_scale = 0.0;   // lately
        int                                          scale_looks = 0;    // looks it was learnt from, up to kScaleLooks
        skalitz::SilhouetteMaskBuilderCpp            silhouette{};
    };

    /// One landmark-model result of this frame, not yet given to a track.
    struct Candidate {
        bool                                           valid = false;
        bool                                           failed = false;     // backend failure
        bool                                           has_prob = false;
        LPSCamBodySlot                                 slot{};             // raw visibility and presence
        double                                         scale = 0.0;        // body_scale of `slot`
        TrackRoiState                                  roi{};
        std::vector<uint8_t>                           mask;
        std::array<float, skalitz::SilhouetteGrid::kN> prob{};
    };

    struct ReentryMemory {
        bool                       valid = false;
        double                     last_seen_s = 0.0;
        double                     cx = 0.5, cy = 0.5, sh_w = 0.2, scale = 0.0;   // scale: 0 = unknown
        double                     x = 0.0, y = 0.0;   // middle of the torso, as in Torso
        bool                       other = false;   // Track::other
        skalitz::TorsoSignatureYuv sig{};
    };

    struct Pending {
        PersonDetection det{};
        int             hits = 0;
        double          seen_s = 0.0;
    };

    /// Where detections were refused lately (too close to somebody, or not a person).
    struct Refusal {
        double x = 0.0, y = 0.0;
        int    times = 0;
        double wait_until_s = 0.0, last_s = 0.0;
    };

    explicit MultiBodyTracker(int phase_limit = kPhaseLimit)
        : phase_limit_(std::clamp(phase_limit, 1, kMaxBodies)) {
        for (auto& t : tracks_) {
            t.pipeline = std::make_unique<skalitz::SkalitzPipelineCpp>();
            t.pipeline->set_wrist_luma_cache(&wrist_luma_);
            apply_energy_shaping(t);
            t.mask.assign(LPSCAM_MASK_BYTES, 0u);
        }
        for (auto& c : cand_) c.mask.assign(LPSCAM_MASK_BYTES, 0u);
        assoc_.set_learn_in_rows(true);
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

    /* Switches of the ported Python stages for every slot's pipeline; kept across reset(). */
    void set_features(const skalitz::PipelineFeaturesCpp& on) {
        for (auto& t : tracks_) t.pipeline->set_features(on);
    }

    /*
     * Work to shed when the PC cannot keep up (quality_governor.hpp): 0 = none, 1 = the person detector runs less often
     * (half as often while nobody was lost lately and no newcomer waits for confirmation). Landmarks, filters, stereo
     * and silhouettes are the same at every level.
     */
    void set_quality_level(int level) { quality_ = level; }
    int  quality_level() const { return quality_; }

    /// Landmark runs per frame for 3 and 4 bodies: 0 = as many as fit (the default), else this many. Kept across reset().
    void set_shared_runs(int runs) { shared_runs_ = (std::max)(0, runs); }

    /*
     * Somebody else hands out the player numbers (player_gate.hpp), so a slot is only a name for a person: whoever is not
     * recognised gets a slot at once, one that nobody is remembered in when there is one. Without this, slot = player and
     * an unknown body waits while a dancer is missing (someone_missing). Kept across reset().
     */
    void set_places_elsewhere(bool on) { places_elsewhere_ = on; }
    /// Slots whose body only watches: fewer landmark runs, not searched for when lost, not remembered. `idle` ones have
    /// not moved for a while: they give their slot to a newcomer when there is no other.
    void set_watchers(uint32_t watchers, uint32_t idle) { watchers_ = watchers; idle_ = idle & watchers; }

    int phase_limit() const { return phase_limit_; }
    const Track& track(int s) const { return tracks_[static_cast<size_t>(s)]; }
    const ReentryMemory& memory(int s) const { return memory_[static_cast<size_t>(s)]; }
    const skalitz::IdentityProfileCpp& identity_profile(int s) const { return profiles_[static_cast<size_t>(s)]; }
    const uint8_t* private_mask(int s) const { return tracks_[static_cast<size_t>(s)].mask.data(); }
    const TrackerStats& stats() const { return stats_; }
    void clear_stats() { stats_.clear(); }
    uint32_t last_released() const { return last_released_; }
    bool fallback_mode() const { return fallback_; }

    void reset() {
        for (auto& t : tracks_) free_track(t);
        for (auto& m : memory_) m = ReentryMemory{};
        for (auto& p : profiles_) p.reset();
        for (auto& w : warm_) w = WarmAnchor{};
        assoc_.reset();
        last_frame_s_ = -1e9;
        last_seen_s_ = last_search_s_ = -1e9;
        pending_.clear();
        refusals_.clear();
        wiped_ = wiped_now_ = 0u;
        watchers_ = idle_ = returned_ = other_ = 0u;
        less_like_.fill(0u);
        run_ms_ = 0.0;
        dup_.reset();
        sched_.reset();
        id_counter_ = 0u;
        last_det_s_ = -1e9;
        last_loss_s_ = -1e9;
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
        returned_ = other_ = 0u;
        less_like_.fill(0u);
        wrist_luma_.invalidate();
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
        const auto t0 = Clock::now();
        if (out_mask) compose_masks(sp, mp, out_mask);
        stats_.mask_ms += ms_since(t0);
        for (int i = 0; i < kMaxBodies; ++i) {
            const Track& t = tracks_[static_cast<size_t>(i)];
            if (!((out.tracked_mask >> i) & 1u)) continue;
            out.raw[static_cast<size_t>(i)] = &t.slot;
            out.seen_mask |= (t.live ? 1u : 0u) << i;
            out.waiting_mask |= (t.held ? 1u : 0u) << i;
            out.scale[static_cast<size_t>(i)] = known_scale(t);
        }
        out.returned_mask = returned_ & out.tracked_mask;
        out.other_mask = other_ & out.tracked_mask;
        out.less_like = less_like_;
        out.was_in = was_in_;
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
        t.live = t.held = false;
        t.acquired_s = 0.0;
        t.last_seen_s = 0.0;
        t.sig = skalitz::TorsoSignatureYuv{};
        t.other = t.returned = t.stranger = false;
        t.scale = t.mean_scale = 0.0;
        t.scale_looks = 0;
        t.own_look_s = -1e9;
        t.silhouette.reset();
        std::fill(t.mask.begin(), t.mask.end(), 0u);
    }

    /// Runs the track's Skalitz pipeline on `t.slot` (fresh backend output, or untracked to coast).
    void run_pipeline(Track& t, int s, const FrameView& f) {
        if (t.slot.tracked) fold_presence(t.slot);
        if (has_v_off_) t.pipeline->set_stereo_vertical_offset_px(v_off_);
        if (f.now_s) t.pipeline->set_pipeline_latency_ms((f.now_s() - f.timestamp_s) * 1000.0);
        const auto t0 = Clock::now();
        t.pipeline->process(f.left, f.right, f.width, f.height, f.timestamp_s, t.slot, t.mask.data(), f.synthetic,
                            static_cast<uint8_t>(s + 1));
        stats_.skalitz_ms += ms_since(t0);
        if (t.pipeline->identity_rejected()) t.roi.prev_tracked = false;   // the crop is on a bystander: search the dancer again
        stats_.mask_ms += t.pipeline->mask_ms();
        v_off_ = t.pipeline->stereo_vertical_offset_px();
        has_v_off_ = true;
        if (t.slot.tracked) keep_published_confidence(t);
    }

    /// A slot out of a pipeline always went through the confidence hold: keep the published value aside and give the
    /// tracker's own consumers the raw one back.
    static void keep_published_confidence(Track& t) {
        t.slot.body_id = t.body_id;
        const auto& hold = t.pipeline->confidence_hold();
        for (int j = 0; j < lm::COUNT; ++j) {
            t.pub_vis[static_cast<size_t>(j)] = t.slot.landmarks[j].visibility;
            t.slot.landmarks[j].visibility = hold.raw(j);
        }
    }

    /// A tracked body without a landmark run on this frame because others were due: projected, not coasted.
    bool hold_track(Track& t, const FrameView& f) {
        const auto t0 = Clock::now();
        const bool ok = t.pipeline->hold(f.timestamp_s, t.slot, t.mask.data());
        stats_.skalitz_ms += ms_since(t0);
        if (ok) keep_published_confidence(t);
        return ok;
    }

    void note_live(Track& t, int s, const FrameView& f) {
        t.live = t.slot.tracked && !t.pipeline->person_lock().is_coasting();
        if (t.live) {
            t.other = false;
            t.last_live = t.slot;
            t.torso = torso(t.slot, f);
            learn_scale(t, t.raw_scale, t.has_live ? f.timestamp_s - t.last_seen_s : 0.0);
            t.has_live = true;
            t.last_seen_s = f.timestamp_s;
            if (t.pipeline->person_lock().signature().valid) t.sig = t.pipeline->person_lock().signature();
            double x, y;
            if (body_anchor(t.slot, x, y)) warm_[static_cast<size_t>(s)] = WarmAnchor{ true, x, y, f.timestamp_s };
        }
    }

    static void learn_scale(Track& t, double scale, double dt) {
        if (!(scale > 0.0)) return;
        // The first looks count for less and less: they may be far off
        const double k = t.scale_looks < kScaleLooks ? 2.0 / (t.scale_looks + 2.0) : 1.0 - std::exp(-dt / kScaleS);
        t.scale_looks = (std::min)(kScaleLooks, t.scale_looks + 1);
        t.mean_scale += k * (scale - t.mean_scale);
        t.scale = scale;
    }
    /// How large the body of `t` is lately, 0 = not known yet.
    static double known_scale(const Track& t) { return t.scale_looks >= kScaleLooks ? t.mean_scale : 0.0; }
    static double aspect_of(const FrameView& f) { return f.height ? static_cast<double>(f.width) / f.height : 1.0; }
    static Torso torso(const LPSCamBodySlot& b, const FrameView& f) { return torso_of(b, aspect_of(f)); }
    static skalitz::TorsoSignatureYuv look(const LPSCamBodySlot& b, const FrameView& f) {
        if (!f.right || f.width < 16u || f.height < 16u) return {};
        return skalitz::TorsoSignatureYuv::extract_from_yuy2(f.right, f.width, f.height, b);
    }
    static bool other_clothes(const skalitz::TorsoSignatureYuv& sig, const skalitz::TorsoSignatureYuv& now) {
        return sig.valid && now.valid && sig.similarity(now) < kOtherLook;
    }
    /// The track has followed somebody of its own, worth remembering.
    static bool own_dancer(const Track& t, double now) { return t.returned || now - t.acquired_s >= kOwnDancerS; }
    /// How far a body has grown or shrunk since `before`: 1 = as far as `limit`, seen `late` seconds later than the next frame.
    static double grown(double scale, double before, double limit, double late) {
        return scale > 0.0 && before > 0.0 ? std::fabs(std::log(scale / before)) / std::log(limit + kNearsOn * late) : 0.0;
    }
    /// The same against the last look at `t`, or the looks before: the last one before they were hidden can be off.
    static double resized(const Track& t, double scale, double late) {
        return (std::min)(grown(scale, t.scale, kOtherScale, late), grown(scale, t.mean_scale, kOtherScale, late));
    }
    /// The size of `t`? > 1 = hardly, from 1.5 on never. Never far from the looks before, or a crop could slide away step by step.
    static double another_size(const Track& t, double scale, double late) {
        return known_scale(t) > 0.0 ? (std::max)(resized(t, scale, late), grown(scale, t.mean_scale, kOtherMeanScale, late)) : 0.0;
    }
    /// The crop of dancer `s` shows somebody nobody follows now (see kOtherJump), not the dancer.
    bool somebody_else(int s, const LPSCamBodySlot& b, const FrameView& f) {
        Track& t = tracks_[static_cast<size_t>(s)];
        if (!t.has_live || !t.sig.valid) return false;
        const Torso was = torso(t.last_live, f), is = torso(b, f);
        const double jump = std::hypot(is.x - was.x, is.y - was.y) / (std::max)(was.len, 1e-3), gap = f.timestamp_s - t.last_seen_s;
        const auto now = look(b, f);
        if (!now.valid) return false;
        const double own = t.sig.similarity(now), late = (std::max)(0.0, gap - 0.034);   // since the next frame
        const double scale = known_scale(t) > 0.0 ? body_scale(b, aspect_of(f)) : 0.0;
        const auto moved = [&](double limit) { return jump / (limit + kMovesOn * late); };
        const double large = another_size(t, scale, late);
        const double off = (std::max)(std::hypot(moved(kOtherJump), resized(t, scale, late)), large);
        const double sure = std::clamp((std::max)(off - 1.0, 2.0 * (large - 1.0)), 0.0, 1.0);   // 1: whatever they wear
        // The first looks at a new body can lie between two people: only the scale tells something yet
        const bool young = !t.returned && f.timestamp_s - t.acquired_s < kKnownLookS && large < 1.5;
        const bool leap = off > 1.0, lost = !t.roi.prev_tracked;
        const bool step = std::hypot(moved(kOtherStep), grown(scale, t.scale, kOtherStepScale, late)) > 1.0;
        const bool like_before = own >= kOtherLook, changed = !like_before && f.timestamp_s - t.own_look_s < kChangeS;
        if (!lost && !leap && !step && !changed) {
            if (like_before) t.own_look_s = f.timestamp_s;
            return false;
        }
        const ShoulderCentre p = shoulder_centre(b);
        for (int o = 0; o < kMaxBodies; ++o) {   // on another dancer: associate() knows whose pose it is
            const Track& q = tracks_[static_cast<size_t>(o)];
            if (o == s || !q.occupied || !q.has_live) continue;
            const ShoulderCentre c = shoulder_centre(where(q));
            if (p.ok && c.ok && std::hypot(p.x - c.x, p.y - c.y) < (std::max)(kDupMinReach, kDupReach * (std::max)(p.w, c.w))) return false;
        }
        if (!young && (leap || (lost && t.other)) && own < kOtherLook + (1.01 - kOtherLook) * sure) { t.other = true; return true; }
        if (!young && lost && own < kSamePerson) return true;
        for (int m = 0; m < kMaxBodies; ++m) {
            const ReentryMemory& q = memory_[static_cast<size_t>(m)];
            if (tracks_[static_cast<size_t>(m)].occupied || !q.valid || !q.sig.valid || f.timestamp_s - q.last_seen_s > kReentryTtlS) continue;
            if (young && t.acquired_s >= q.last_seen_s) continue;   // may be that one: look_again() tells
            const double theirs = q.sig.similarity(now);
            if (theirs >= (std::max)(kSamePerson, own + kMoreLike)) return true;
            // Or they stand where that one was lost, and this one was somewhere else
            const double there = std::hypot(is.x - q.x, is.y - q.y) / (std::max)(was.len, 1e-3);
            if ((leap || lost) && there + kOtherJump < jump && theirs + kLessLike >= own && same_size(scale, q.scale)) return true;
        }
        if (like_before) t.own_look_s = f.timestamp_s;
        return false;
    }

    // ---- one frame's detections: inference, gate, association ----

    /// The frame for a run that looks for body `self` (-1 = nobody we follow): the bodies in view except `self` are to be
    /// taken out of the network's picture. `hidden` = their slots.
    FrameView without_others(const FrameView& f, int self, uint32_t& hidden) const {
        FrameView g = f;
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || !t.has_live) continue;
            if (s == self) g.self = &where(t);
            else if (t.roi.prev_tracked) { g.known[static_cast<size_t>(g.n_known++)] = &where(t); hidden |= 1u << s; }
        }
        return g;
    }

    /// Runs the landmark model on one crop into `c` (own crop state, mask and probabilities; the track is untouched).
    /// `self` = the slot it is for: the others are taken out of its picture.
    void infer_candidate(BodyInferenceBackend& be, const FrameView& f, const TrackRoiState& roi, const float* seed,
                         Candidate& c, TrackerOutput& out, int self = -1) {
        c.roi = roi;
        std::memset(&c.slot, 0, sizeof(c.slot));
        c.has_prob = false;
        float ms = 0.0f;
        uint32_t hidden = 0u;
        const bool ok = be.infer_roi(without_others(f, self, hidden), c.roi, seed, c.slot, c.mask.data(), ms);
        c.failed = !ok;
        c.valid = ok && c.slot.tracked;
        c.scale = c.valid ? body_scale(c.slot, aspect_of(f)) : 0.0;
        if (c.valid) {
            if (const float* p = be.mask_probability()) {
                std::copy(p, p + c.prob.size(), c.prob.begin());
                c.has_prob = true;
            }
        }
        ++out.roi_runs;
        out.inference_ms += ms;
        ++stats_.roi_runs;
        stats_.roi_ms += ms;
        if (ms > 0.0f) run_ms_ = run_ms_ > 0.0 ? 0.95 * run_ms_ + 0.05 * ms : ms;
    }

    // ---- 3 and 4 dancers share the landmark runs ----

    /// Dancers so close to another one that both need a pose on every frame.
    uint32_t crossing_dancers() const {
        uint32_t out = 0u;
        for (int i = 0; i < kMaxBodies; ++i) {
            for (int j = i + 1; j < kMaxBodies; ++j) {
                const Track& a = tracks_[static_cast<size_t>(i)];
                const Track& b = tracks_[static_cast<size_t>(j)];
                if (!a.occupied || !b.occupied || !a.has_live || !b.has_live) continue;
                const ShoulderCentre p = shoulder_centre(where(a)), q = shoulder_centre(where(b));
                if (p.ok && q.ok && std::hypot(p.x - q.x, p.y - q.y) < (std::max)(kCrossMin, kCrossShoulders * (std::max)(p.w, q.w))) {
                    out |= (1u << i) | (1u << j);
                }
            }
        }
        return out;
    }

    /// Which bodies get a landmark run on this frame: one or two dancers always do.
    uint32_t choose_runs(uint32_t occupied, int n_tracks) {
        const uint32_t watchers = watchers_ & occupied;
        if (n_tracks <= 2 && !watchers) return sched_.select(occupied, n_tracks);
        const int fit = run_ms_ > 0.0 ? static_cast<int>((std::min)(kRunBudgetMs / run_ms_, 4.0)) : n_tracks;
        const int runs = std::clamp(shared_runs_ > 0 ? shared_runs_ : fit, (std::min)(kMinSharedRuns, n_tracks), n_tracks);
        return sched_.select(occupied, runs, runs < n_tracks || watchers ? crossing_dancers() : 0u, watchers);
    }

    /// Where a track is: this (or the last) frame's pose, else the last one that was really seen.
    static const LPSCamBodySlot& where(const Track& t) { return t.slot.tracked ? t.slot : t.last_live; }

    static bool plausible(const Candidate& c, const FrameView& f, bool acquiring) {
        if (!evaluate_plausibility(c.slot, static_cast<int>(f.width), static_cast<int>(f.height), acquiring).ok) return false;
        return !acquiring || !c.has_prob ||
               torso_segmentation_human(c.slot, c.prob.data(), skalitz::SilhouetteGrid::kW, skalitz::SilhouetteGrid::kH);
    }

    /*
     * tracker._extract_valid_candidates + associator.match: drops a second pose on the same person, then gives every
     * detection to the dancer it belongs to and, when the audit finds two dancers exchanged, swaps what follows them.
     * det_of_slot[s] = index into cand_ or -1. A lone body keeps its own detection (it never changes slot).
     * `looked_at` = slots whose body got a landmark run on this frame; it follows the bodies when two are exchanged.
     */
    void associate(const FrameView& f, uint32_t occupied, int n_tracks, uint32_t& looked_at,
                   std::array<int, kMaxBodies>& det_of_slot, std::array<bool, kMaxBodies>& crowded) {
        det_of_slot.fill(-1);
        const double now = f.timestamp_s;
        const double dt = last_frame_s_ > -1e8 ? now - last_frame_s_ : 0.0;   // 0 = unknown
        last_frame_s_ = now;

        std::array<int, kMaxBodies> order{};   // valid candidates, best plausibility first
        std::array<double, kMaxBodies> score{};
        int n = 0, n_fresh = 0;
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (t.occupied && t.has_live && now - t.last_seen_s < kFreshS) ++n_fresh;
            if (!cand_[static_cast<size_t>(s)].valid) continue;
            score[static_cast<size_t>(s)] = evaluate_plausibility(cand_[static_cast<size_t>(s)].slot, static_cast<int>(f.width),
                                                                  static_cast<int>(f.height), false).score;
            order[static_cast<size_t>(n++)] = s;
        }
        std::stable_sort(order.begin(), order.begin() + n, [&](int a, int b) {
            return score[static_cast<size_t>(a)] > score[static_cast<size_t>(b)];
        });
        const bool extra = n > (std::max)(1, n_fresh);
        int kept = 0;
        for (int k = 0; k < n; ++k) {
            const int c = order[static_cast<size_t>(k)];
            bool dup = false;
            for (int j = 0; j < kept && !dup; ++j) {
                dup = is_duplicate_pose(cand_[static_cast<size_t>(c)].slot,
                                        cand_[static_cast<size_t>(order[static_cast<size_t>(j)])].slot, extra);
            }
            if (dup) { cand_[static_cast<size_t>(c)].valid = false; ++stats_.duplicate_poses; continue; }
            order[static_cast<size_t>(kept++)] = c;
        }

        std::array<skalitz::DetectionFeaturesCpp, kMaxBodies>& feats = feats_;
        for (int k = 0; k < kept; ++k) {
            const int c = order[static_cast<size_t>(k)];
            feats[static_cast<size_t>(k)] = skalitz::DetectionFeaturesCpp::extract(cand_[static_cast<size_t>(c)].slot, f.right, f.width, f.height);
            auto& p = profiles_[static_cast<size_t>(c)];
            if (!p.enrolled) p.update(feats[static_cast<size_t>(k)], false, dt, now);   // was acquired without shoulders in view
        }
        const int pinned = n_tracks == 1 && kept == 1 ? order[0] : -1;
        std::array<double, kMaxBodies> since;   // seconds since each body was looked at
        since.fill(dt);
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (t.occupied && t.held) since[static_cast<size_t>(s)] = now - t.last_seen_s;
        }
        // Somebody who passes in front of a dancer stands where the dancer stands: then size and clothes tell whose pose it is
        skalitz::MultiPlayerAssociatorCpp::ExtraCost other{};
        for (int k = 0; places_elsewhere_ && k < kept; ++k) {
            const auto& pose = feats[static_cast<size_t>(k)];
            std::array<double, kMaxBodies> like;   // of those who stand in line with it
            like.fill(-1.0);
            double most = 0.0;
            for (int s = 0; s < kMaxBodies; ++s) {
                const size_t i = static_cast<size_t>(s);
                const Track& t = tracks_[i];
                if (!t.occupied || !t.has_live) continue;
                const double late = (std::max)(0.0, now - t.last_seen_s - 0.034);
                const double sure = 2.0 * (another_size(t, cand_[static_cast<size_t>(order[static_cast<size_t>(k)])].scale, late) - 1.0);
                other[static_cast<size_t>(k)][i] = sure >= 1.0 ? skalitz::MultiPlayerAssociatorCpp::kNever : (std::max)(0.0, sure);
                const auto& p = profiles_[i];
                double x, y;
                p.predict(since[i], x, y);
                if (!pose.ok || !p.active || std::fabs(pose.cx - x) >= kInLine * (std::max)(pose.sh_w, p.sh_w)) continue;
                like[i] = p.similarity_to(pose.sig);
                most = (std::max)(most, like[i]);
            }
            for (size_t i = 0; i < like.size(); ++i) {
                if (like[i] >= 0.0) other[static_cast<size_t>(k)][i] += std::clamp(4.0 * (most - like[i] - kLessLike), 0.0, 0.5);
            }
        }
        const auto m = assoc_.match(profiles_, feats.data(), kept, dt, now, occupied, pinned, occupied & ~looked_at, &since, &order, &other);
        for (int k = 0; k < m.n_swaps; ++k) {
            const auto [a, b] = m.swaps[static_cast<size_t>(k)];
            swap_followed_body(tracks_[static_cast<size_t>(a)], tracks_[static_cast<size_t>(b)]);
            const uint32_t other = ((looked_at >> a) ^ (looked_at >> b)) & 1u;
            looked_at ^= (other << a) | (other << b);
        }
        if (m.n_swaps > 0) ++stats_.identity_swaps;
        uint32_t used = 0u;
        for (int s = 0; s < kMaxBodies; ++s) {
            if (m.det[static_cast<size_t>(s)] < 0) continue;
            det_of_slot[static_cast<size_t>(s)] = order[static_cast<size_t>(m.det[static_cast<size_t>(s)])];
            used |= 1u << det_of_slot[static_cast<size_t>(s)];
        }
        // No shoulders in view (no features): Python's matcher ignores the pose and coasts; a lone body, or one
        // whose slot got nothing else, keeps following its own crop here.
        for (int k = 0; k < kept; ++k) {
            const int c = order[static_cast<size_t>(k)];
            if (!feats[static_cast<size_t>(k)].ok && !((used >> c) & 1u) && det_of_slot[static_cast<size_t>(c)] < 0) det_of_slot[static_cast<size_t>(c)] = c;
        }
        for (int s = 0; s < kMaxBodies; ++s) crowded[static_cast<size_t>(s)] = kept > 0 ? assoc_.crowded(s) : assoc_.was_crowded();
    }

    bool identity_crowded(int a, int b) const {
        const auto& p = profiles_[static_cast<size_t>(a)];
        const auto& q = profiles_[static_cast<size_t>(b)];
        return p.active && q.active && skalitz::MultiPlayerAssociatorCpp::boxes_crowded(p.cx, p.cy, p.bbox, q.cx, q.cy, q.bbox);
    }

    static double shoulder_mid_x(const LPSCamBodySlot& s) {
        return 0.5 * (static_cast<double>(s.landmarks[lm::LEFT_SHOULDER].x) + s.landmarks[lm::RIGHT_SHOULDER].x);
    }

    /// Moves a detection (slot data, crop state, mask) into a track and builds its silhouette.
    void take_candidate(Track& t, Candidate& c, int s, const std::array<double, kMaxBodies>& shoulders_x, bool crowded) {
        t.slot = c.slot;
        t.raw = c.slot;
        t.raw_scale = c.scale;
        t.roi = c.roi;
        std::swap(t.mask, c.mask);
        if (!c.has_prob) return;   // no probabilities: the backend's binary mask stands
        std::array<double, kMaxBodies> others{};
        int n = 0;
        for (int o = 0; o < kMaxBodies; ++o) {
            if (o != s && std::isfinite(shoulders_x[static_cast<size_t>(o)])) others[static_cast<size_t>(n++)] = shoulders_x[static_cast<size_t>(o)];
        }
        const auto t0 = Clock::now();
        t.silhouette.build(c.prob.data(), shoulder_mid_x(c.slot), others.data(), n, crowded, t.mask.data());
        stats_.mask_ms += ms_since(t0);
    }

    /*
     * _swap_slot_kinematics: exchanges everything that follows a body (filters, crop, coasting, silhouette EMA, last
     * detection) between two slots. The slot number, its body id and its identity anchor stay, so each dancer is
     * back in the slot and under the id they had before the crossover.
     */
    static void swap_followed_body(Track& a, Track& b) {
        std::swap(a.pipeline, b.pipeline);
        a.pipeline->set_body_id(a.body_id);
        b.pipeline->set_body_id(b.body_id);
        std::swap(a.roi, b.roi);
        std::swap(a.silhouette, b.silhouette);
        std::swap(a.last_live, b.last_live);
        std::swap(a.has_live, b.has_live);
        std::swap(a.last_seen_s, b.last_seen_s);
        std::swap(a.held, b.held);
        std::swap(a.sig, b.sig);
        std::swap(a.other, b.other);
        std::swap(a.own_look_s, b.own_look_s);
        std::swap(a.torso, b.torso);
        std::swap(a.scale, b.scale);
        std::swap(a.mean_scale, b.mean_scale);
        std::swap(a.scale_looks, b.scale_looks);
        a.last_live.body_id = a.body_id;
        b.last_live.body_id = b.body_id;
    }

    static void set_coast_crowded(Track& t, bool on) {
        t.pipeline->set_coast_crowded(on);
    }

    // ---- warm re-acquisition (tracker._warm_reacquire_anchors_mp) ----
    struct WarmAnchor {
        bool   valid = false;
        double x = 0.0, y = 0.0, t = 0.0;
    };

    /// Midpoint of the shoulders, else of the hips, when both are visible (>= 0.30).
    static bool body_anchor(const LPSCamBodySlot& s, double& x, double& y) {
        static constexpr int kPairs[2][2] = { { lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER }, { lm::LEFT_HIP, lm::RIGHT_HIP } };
        for (const auto& p : kPairs) {
            const auto& a = s.landmarks[p[0]];
            const auto& b = s.landmarks[p[1]];
            if (!((std::min)(a.visibility, b.visibility) >= 0.30f)) continue;
            x = 0.5 * (static_cast<double>(a.x) + b.x);
            y = 0.5 * (static_cast<double>(a.y) + b.y);
            return std::isfinite(x) && std::isfinite(y);
        }
        return false;
    }

    bool near_warm_anchor(const LPSCamBodySlot& s, double now) const {
        double x, y;
        if (!body_anchor(s, x, y)) return false;
        for (const auto& a : warm_) {
            const double gap = now - a.t;
            if (!a.valid || gap < 0.0 || gap > kWarmReacquireS) continue;
            const double radius = (std::min)(kWarmRadiusMax, kWarmRadiusBase + kWarmRadiusPerS * gap);
            if (std::hypot(x - a.x, (y - a.y) * 0.35) <= radius) return true;
        }
        return false;
    }

    /*
     * Empty room: the strict acquisition gate, or the tracking gate for a pose near where a dancer was lost in the
     * last 6 s (tracker._extract_valid_candidates). A rejected pose is "nobody" and the full-frame search goes on.
     */
    void gate_first_body(Candidate& c, const FrameView& f) {
        if (!c.valid || plausible(c, f, !near_warm_anchor(c.slot, f.timestamp_s))) return;
        c.valid = false;
        ++stats_.implausible;
    }

    /// Hands `c` to slot `s`'s track (or an untracked slot to coast / stay empty) before its pipeline runs.
    void take_or_miss(Track& t, Candidate& c, int s = 0) {
        std::array<double, kMaxBodies> none;
        none.fill(std::numeric_limits<double>::quiet_NaN());
        if (c.valid) {
            take_candidate(t, c, s, none, false);
            return;
        }
        t.roi = c.roi;
        t.roi.prev_tracked = false;
        std::memset(&t.slot, 0, sizeof(t.slot));
        std::fill(t.mask.begin(), t.mask.end(), 0u);
    }

    /*
     * Identity memory of a slot that has just been given to a body. The memory is kept when it still recognises
     * them (re-entry cost below the neutral cost of an unknown slot), otherwise a new one starts. Python would keep
     * the previous dancer's anchor here even after its 15 s memory ran out.
     */
    void enroll(int s, const LPSCamBodySlot& raw, const FrameView& f) {
        auto& p = profiles_[static_cast<size_t>(s)];
        const auto feat = skalitz::DetectionFeaturesCpp::extract(raw, f.right, f.width, f.height);
        const double now = f.timestamp_s;
        if (!feat.ok || !p.has_valid_memory(now) ||
            skalitz::MultiPlayerAssociatorCpp::pair_cost(p, feat, false, 0.0, now) >= kReentryNeutralCost) {
            p.reset();
        }
        bool crowded = false;
        for (int o = 0; o < kMaxBodies; ++o) {
            const auto& q = profiles_[static_cast<size_t>(o)];
            crowded = crowded || (feat.ok && o != s && tracks_[static_cast<size_t>(o)].occupied && q.active &&
                                  skalitz::MultiPlayerAssociatorCpp::boxes_crowded(feat.cx, feat.cy, feat.bbox, q.cx, q.cy, q.bbox));
        }
        p.update(feat, crowded, 0.0, now);
    }

    // ---- single-body fallback: the pre-tracker 1P service (+ monotonic body id, plausibility gate, silhouette) ----
    bool process_fallback(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        if (!fallback_init_) {
            // Entering the fallback (or first frame): slot 0 is the one permanent body slot.
            for (int i = 1; i < kMaxBodies; ++i) free_track(tracks_[static_cast<size_t>(i)]);
            fallback_init_ = true;
        }
        Track& t = tracks_[0];
        Candidate& c = cand_[0];
        infer_candidate(be, f, t.roi, nullptr, c, out, 0);
        if (c.failed) {
            t.roi = c.roi;
            return false;
        }
        const bool was_occupied = t.occupied;
        if (!was_occupied) {
            gate_first_body(c, f);
        } else if (c.valid && !plausible(c, f, false)) {
            c.valid = false;
            ++stats_.implausible;
        }
        take_or_miss(t, c);
        set_coast_crowded(t, false);
        run_pipeline(t, 0, f);
        if (!t.slot.tracked) t.silhouette.reset();
        t.occupied = t.slot.tracked != 0u;
        if (t.occupied && !was_occupied) {
            // A (re)acquisition: new Kinect-style tracking id (the body was 1 forever before the tracker).
            t.body_id = ++id_counter_;
            t.pipeline->set_body_id(t.body_id);
            t.slot.body_id = t.body_id;
            t.acquired_s = f.timestamp_s;
        }
        note_live(t, 0, f);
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
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            any_lost = any_lost || (t.occupied && !t.roi.prev_tracked && !((watchers_ >> s) & 1u));
        }

        // 1. Person detector (gated)
        std::array<PersonDetection, kMaxDetections> dets{};
        int n_dets = 0;
        // While nobody is tracked the full-frame search (step 3b) finds the first body; the detector only adds
        // the others, so it keeps its 0.30 s cadence. A lost track among 2+ needs it to re-anchor (step 2).
        const bool full = n_tracks >= phase_limit_;
        const bool can_take = !full || idle_ != 0u;
        const bool slow = quality_ >= 1;
        const double since_det = now - last_det_s_;
        const bool calm = pending_.empty() && now - last_loss_s_ > kWarmReacquireS;
        const double search_s = (full ? kDetectorFullS : calm && n_tracks >= 2 ? kDetectorCalmS : kDetectorIntervalS) *
                                (slow && calm ? kDetectorSlowFactor : 1.0);
        const bool det_due = (can_take && (since_det >= search_s || (loss_flag_ && !full))) ||
                             (any_lost && n_tracks >= 2 && (!slow || since_det >= kLostSearchSlowS));
        if (any_lost) last_loss_s_ = now;
        float dms = 0.0f;
        int got = BodyInferenceBackend::kDetectionPending;
        bool searched = false;
        // Dancers in view are wiped out of the detector's picture: it is there to find the others
        uint32_t wiped = 0u;
        const FrameView search = det_due ? without_others(f, -1, wiped) : f;
        if (be.detects_in_background()) {
            got = be.poll_detection(f, dets.data(), kMaxDetections, dms);
            wiped_now_ = wiped_;
            searched = det_due && be.start_detection(search);
            if (searched) wiped_ = wiped;
        } else if (det_due) {
            got = be.detect(search, dets.data(), kMaxDetections, dms);
            wiped_now_ = wiped;
            out.inference_ms += dms;   // this frame waited for it
            searched = true;
        }
        if (searched) {
            last_det_s_ = now;
            loss_flag_ = false;
        }
        if (got != BodyInferenceBackend::kDetectionPending) {
            n_dets = (std::max)(got, 0);
            out.detector_ran = true;
            out.detector_ms = dms;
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

        // 3. Landmarks: every track, or as many as fit into a frame when there are 3 or 4
        uint32_t occupied = 0u;
        for (int s = 0; s < kMaxBodies; ++s) {
            occupied |= (tracks_[static_cast<size_t>(s)].occupied ? 1u : 0u) << s;
            if (reseed[static_cast<size_t>(s)] >= 0) sched_.next(s);   // just found again: do not keep them waiting
        }
        // After a stall of the video nobody can be projected to now: everybody gets a look
        const bool stalled = last_frame_s_ > -1e8 && now - last_frame_s_ > kStallS;
        const uint32_t run = stalled ? occupied : choose_runs(occupied, n_tracks);
        for (int s = 0; s < kMaxBodies; ++s) {
            Track& t = tracks_[static_cast<size_t>(s)];
            Candidate& c = cand_[static_cast<size_t>(s)];
            c.valid = false;
            if (!t.occupied || !((run >> s) & 1u)) continue;
            float seed[4];
            const float* seed_ptr = nullptr;
            if (reseed[static_cast<size_t>(s)] >= 0) {
                const auto& d = dets[static_cast<size_t>(reseed[static_cast<size_t>(s)])];
                seed[0] = d.roi_cx; seed[1] = d.roi_cy; seed[2] = d.roi_side; seed[3] = d.roi_rot;
                seed_ptr = seed;
            } else if (!t.roi.prev_tracked && t.has_live && (n_tracks >= 2 || now - t.last_seen_s < kLookAgainS)) {
                // Lost among 2+: keep looking where the body was (the whole frame would find the partner).
                // A lone lost track does so for a moment: after one missed frame the whole frame could hand the
                // slot to somebody else in view. Then it gets the full-frame search (nullptr seed).
                const float fw = static_cast<float>(f.width), fh = static_cast<float>(f.height);
                RoiSquare r;
                if (!t.roi.has_axis || !roi_from_axis(t.roi.axis, fw, fh, r)) r = roi_from_bbox(t.last_live.bbox, fw, fh);
                seed[0] = r.cx; seed[1] = r.cy; seed[2] = r.side; seed[3] = r.rot;
                seed_ptr = seed;
            }
            infer_candidate(be, f, t.roi, seed_ptr, c, out, s);
            // Python's per-frame gate on every pose, tracked dancers included: a collapsed pose is "nobody"
            // and the dancer is coasted over it.
            if (c.valid && !plausible(c, f, /*acquiring=*/false)) {
                c.valid = false;
                ++stats_.implausible;
            }
            if (c.valid && somebody_else(s, c.slot, f)) c.valid = false;
        }

        // 3a. Which detection belongs to which dancer; the pipelines then run on their own dancer
        std::array<int, kMaxBodies> det_of_slot;
        std::array<bool, kMaxBodies> crowded{};
        uint32_t looked_at = run;
        associate(f, occupied, n_tracks, looked_at, det_of_slot, crowded);
        std::array<double, kMaxBodies> shoulders_x;
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            const int d = det_of_slot[static_cast<size_t>(s)];
            shoulders_x[static_cast<size_t>(s)] = d >= 0 ? shoulder_mid_x(cand_[static_cast<size_t>(d)].slot)
                : (t.occupied && t.has_live ? shoulder_mid_x(t.last_live) : std::numeric_limits<double>::quiet_NaN());
        }
        for (int s = 0; s < kMaxBodies; ++s) {
            Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied) continue;
            const int d = det_of_slot[static_cast<size_t>(s)];
            const bool looked = ((looked_at >> s) & 1u) != 0u;
            if (d >= 0) {
                take_candidate(t, cand_[static_cast<size_t>(d)], s, shoulders_x, crowded[static_cast<size_t>(s)]);
            } else {
                // Missed or rejected: an untracked slot makes the pipeline coast the body
                std::memset(&t.slot, 0, sizeof(t.slot));
                std::fill(t.mask.begin(), t.mask.end(), 0u);
                if (looked) t.roi.prev_tracked = false;
            }
            set_coast_crowded(t, crowded[static_cast<size_t>(s)]);
            t.held = d < 0 && !looked && hold_track(t, f);   // others were due on this frame
            if (t.held) {
                t.live = false;
                continue;
            }
            run_pipeline(t, s, f);
            if (!t.slot.tracked) {
                lose_track(s);
                continue;
            }
            note_live(t, s, f);
        }

        // 3b. Nobody tracked at the start of the frame: the pre-tracker full-frame search into slot 0
        //     (10 times a second once the room has been empty for a while: the full AI on every frame finds nobody sooner)
        if (n_tracks > 0) last_seen_s_ = now;
        if (last_seen_s_ < -1e8) last_seen_s_ = now;
        if (n_tracks == 0 && (now - last_seen_s_ < kEmptyRoomAfterS || now - last_search_s_ >= kEmptyRoomSearchS || now < last_search_s_)) {
            last_search_s_ = now;
            acquire_full_frame(be, f, out);
        }

        // 4. New bodies: detections nobody owns -> pending (2 detector hits in a row) -> gate -> slot
        if (out.detector_ran) {
            update_pending(dets, n_dets, used, f);
            acquire_confirmed(be, f, out);
        }

        if (places_elsewhere_) look_again(f);

        // 5. Duplicate release (one person followed by two slots for 0.3 s)
        std::array<DupEntry, kMaxBodies> de{};
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || !t.slot.tracked) continue;
            de[static_cast<size_t>(s)].present = true;
            de[static_cast<size_t>(s)].coasting = !t.live && !t.held;
            de[static_cast<size_t>(s)].stereo = t.slot.depth_source == LPSCAM_DEPTH_STEREO;
            de[static_cast<size_t>(s)].acquired_s = t.acquired_s;
            de[static_cast<size_t>(s)].slot = &t.slot;
        }
        const uint32_t rel = dup_.update(de, now);
        for (int s = 0; s < kMaxBodies; ++s) {
            // A second track on somebody is new. One that had its own dancer for a while lost them behind the other one:
            // they are still in the room.
            if ((rel >> s) & 1u) release_track(s, /*remember=*/own_dancer(tracks_[static_cast<size_t>(s)], now));
        }
        last_released_ = rel;

        // 6. Mask ownership (2+ bodies only). A crossover (bbox IoU > 0.45) does not force a detector run: its
        //    output only re-anchors lost tracks and feeds pending acquisitions, neither of which helps live tracks.
        //    Re-seeding live tracks from it is future work (crop_scheduler crossover).
        n_tracks = occupied_count();
        if (n_tracks >= 2) {
            const auto t0 = Clock::now();
            for (int s = 0; s < kMaxBodies; ++s) {
                Track& t = tracks_[static_cast<size_t>(s)];
                if (t.occupied && t.slot.tracked) owner_.apply(t.slot, t.mask.data());
            }
            stats_.mask_ms += ms_since(t0);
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
     * Nobody is tracked: the single-body service's step on slot 0 (full-frame landmark crop, the slot-0 pipeline
     * fed every frame, no detector confirmation) behind Python's empty-room gate. A tracked result takes the slot
     * whose memory recognises them, else slot 0, with a new body id. A backend failure is "nobody this frame" (the multi path always publishes).
     */
    void acquire_full_frame(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        Track& search = tracks_[0];   // its crop state drives the search
        Candidate& c = cand_[0];
        infer_candidate(be, f, search.roi, nullptr, c, out);
        if (c.valid) last_seen_s_ = f.timestamp_s;   // somebody may be there: every frame from here on
        gate_first_body(c, f);
        const LPSCamBodySlot raw = c.slot;
        // A dancer who was in another slot goes back there (player 2 must not come back as player 1)
        bool known = false, other = false;
        const int s = c.valid ? (std::max)(0, whose_slot(raw, f, known, other)) : 0;
        Track& t = tracks_[static_cast<size_t>(s)];
        if (s != 0) search.roi.reset();
        take_or_miss(t, c, s);
        set_coast_crowded(t, false);
        run_pipeline(t, s, f);
        if (!t.slot.tracked) {
            std::memset(&t.slot, 0, sizeof(t.slot));
            t.silhouette.reset();
            return;
        }
        t.occupied = true;
        t.body_id = ++id_counter_;
        t.pipeline->set_body_id(t.body_id);
        t.slot.body_id = t.body_id;
        t.acquired_s = f.timestamp_s;
        if (known) recall_scale(t, note_return(s, s, raw, f));
        if (other) other_ |= 1u << s;
        t.returned = known;
        memory_[static_cast<size_t>(s)] = ReentryMemory{};
        dup_.forget_slot(s);
        sched_.on_acquire(s);
        enroll(s, raw, f);
        note_live(t, s, f);
    }

    /// Body-sized box of a detection: square on the hip centre with the full-body radius |kp1 - kp0|.
    static void detection_body_box(const PersonDetection& d, const FrameView& f, float out[4]) {
        const float w = static_cast<float>(f.width), h = static_cast<float>(f.height);
        const float r = 0.5f * d.roi_side / detector::kRoiScale;
        out[0] = (d.roi_cx - r) / w; out[2] = (d.roi_cx + r) / w;
        out[1] = (d.roi_cy - r) / h; out[3] = (d.roi_cy + r) / h;
    }

    static double hip_distance(const PersonDetection& d, const LPSCamBodySlot& s) {
        const auto& a = s.landmarks[lm::LEFT_HIP];
        const auto& b = s.landmarks[lm::RIGHT_HIP];
        return std::hypot(d.kp[0][0] - 0.5 * (static_cast<double>(a.x) + b.x), d.kp[0][1] - 0.5 * (static_cast<double>(a.y) + b.y));
    }

    /*
     * A detection on an already tracked body. When that body was wiped out of the detector's picture this is somebody
     * else, unless the hips are in the same place. Otherwise: IoU > 0.3 with its bbox, or the hip centre inside that
     * bbox, arms included.
     */
    bool suppressed_by_tracks(const PersonDetection& d, const FrameView& f, bool live_only) const {
        float db[4];
        detection_body_box(d, f, db);
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied) continue;
            if (live_only && !t.roi.prev_tracked) continue;
            if ((wiped_now_ >> s) & 1u) {
                const ShoulderCentre c = shoulder_centre(where(t));
                if (hip_distance(d, where(t)) < (std::max)(kApartHipMin, c.ok ? kApartHip * c.w : 0.0)) return true;
                continue;
            }
            const float* b = where(t).bbox;
            if (bbox_iou(db, b) > kSuppressIou) return true;
            if (d.kp[0][0] >= b[0] && d.kp[0][0] <= b[2] && d.kp[0][1] >= b[1] && d.kp[0][1] <= b[3]) return true;
        }
        return false;
    }

    /// Refused here again and again: not worth another landmark run yet.
    bool refused_lately(const PersonDetection& d, double now) const {
        for (const auto& r : refusals_) {
            if (now < r.wait_until_s && std::hypot(d.kp[0][0] - r.x, d.kp[0][1] - r.y) < kPendingMatchDist) return true;
        }
        return false;
    }

    /// Every limb is in view: refused only for being too narrow (sideways, or with the arms up) this may well be a dancer.
    static bool in_plain_view(const Candidate& c, const FrameView& f) {
        if (!c.valid) return false;
        const auto p = evaluate_plausibility(c.slot, static_cast<int>(f.width), static_cast<int>(f.height), false);
        return p.ok && p.score >= kPlainViewScore;
    }

    /// True = worth another look at the next detection.
    bool note_refusal(const PersonDetection& d, double now, bool plain) {
        std::erase_if(refusals_, [now](const Refusal& r) { return now - r.last_s > kRefusedForgetS || now < r.last_s; });
        for (auto& r : refusals_) {
            if (std::hypot(d.kp[0][0] - r.x, d.kp[0][1] - r.y) >= kPendingMatchDist) continue;
            ++r.times;
            r.x = d.kp[0][0]; r.y = d.kp[0][1];
            r.last_s = now;
            const int free = plain ? kRefusedPlainFree : kRefusedFree;
            if (r.times > free) r.wait_until_s = now + (std::min)(kRefusedMaxWaitS, kRefusedWaitS * (r.times - free));
            return plain && r.times <= free;
        }
        refusals_.push_back(Refusal{ d.kp[0][0], d.kp[0][1], 1, now, now });
        return plain;
    }

    void update_pending(const std::array<PersonDetection, kMaxDetections>& dets, int n_dets,
                        const std::array<bool, kMaxDetections>& used, const FrameView& f) {
        std::vector<Pending> next;
        for (int d = 0; d < n_dets; ++d) {
            if (used[static_cast<size_t>(d)]) continue;
            const PersonDetection& det = dets[static_cast<size_t>(d)];
            if (suppressed_by_tracks(det, f, false) || refused_lately(det, f.timestamp_s)) continue;
            float db[4];
            detection_body_box(det, f, db);
            Pending* same = nullptr;
            float nearest = 1e9f;
            for (auto& p : pending_) {
                if (p.hits <= 0) continue;
                float pb[4];
                detection_body_box(p.det, f, pb);
                const float dist = std::hypot(det.kp[0][0] - p.det.kp[0][0], det.kp[0][1] - p.det.kp[0][1]);
                if ((bbox_iou(db, pb) > kPendingMatchIou || dist < kPendingMatchDist) && dist < nearest) { nearest = dist; same = &p; }
            }
            next.push_back(Pending{ det, same ? same->hits + 1 : 1, f.timestamp_s });
            if (same) same->hits = 0;   // one detection continues one candidate
        }
        for (const auto& p : pending_) {   // not shown this time
            if (p.hits > 0 && f.timestamp_s - p.seen_s < kPendingS) next.push_back(p);
        }
        pending_ = std::move(next);
    }

    void acquire_confirmed(BodyInferenceBackend& be, const FrameView& f, TrackerOutput& out) {
        std::stable_sort(pending_.begin(), pending_.end(),
                         [](const Pending& a, const Pending& b) { return a.det.score > b.det.score; });
        std::vector<Pending> keep;
        for (auto& p : pending_) {
            if (p.hits < kConfirmHits || p.seen_s < f.timestamp_s) { keep.push_back(p); continue; }
            if (occupied_count() >= phase_limit_ && idle_ == 0u) { keep.push_back(p); continue; }
            if (suppressed_by_tracks(p.det, f, false)) continue;   // an earlier acquisition this frame took it

            const float seed[4] = { p.det.roi_cx, p.det.roi_cy, p.det.roi_side, p.det.roi_rot };
            Candidate& c = cand_[0];   // this frame's track results were already handed out
            infer_candidate(be, f, TrackRoiState{}, seed, c, out);
            if (!c.valid || !candidate_acceptable(c, f)) {
                if (note_refusal(p.det, f.timestamp_s, in_plain_view(c, f))) keep.push_back(p);
                continue;
            }

            const LPSCamBodySlot slot = c.slot;
            if (occupied_count() >= phase_limit_) {   // somebody who never moves makes room
                const int out_of_way = std::countr_zero(idle_);
                release_track(out_of_way, /*remember=*/false);
                idle_ &= ~(1u << out_of_way);
            }
            bool known = false, other = false;
            const int s = whose_slot(slot, f, known, other);
            // The place of a dancer who was here a moment ago is not for whoever passes by, and neither is a new one:
            // this may be that dancer, not recognised. With the places elsewhere, only the slots they need are kept
            const bool kept = places_elsewhere_ ? occupied_count() + reserved_count(f.timestamp_s) >= phase_limit_ : someone_missing(f.timestamp_s);
            if (s < 0 || (!known && kept)) { keep.push_back(p); continue; }
            const double was_scale = known ? note_return(s, s, slot, f) : 0.0;
            if (other) other_ |= 1u << s;
            watchers_ &= ~(1u << s);
            idle_ &= ~(1u << s);
            Track& t = tracks_[static_cast<size_t>(s)];
            free_track(t);
            recall_scale(t, was_scale);
            t.occupied = true;
            t.returned = known;
            t.stranger = !known;
            t.body_id = ++id_counter_;
            t.acquired_s = f.timestamp_s;
            if (known) t.pipeline->welcome_back(); else t.pipeline->reset();
            t.pipeline->set_body_id(t.body_id);
            memory_[static_cast<size_t>(s)] = ReentryMemory{};
            wiped_now_ &= ~(1u << s);
            dup_.forget_slot(s);
            sched_.on_acquire(s);
            enroll(s, slot, f);
            std::array<double, kMaxBodies> shoulders_x;
            bool crowded = false;
            for (int o = 0; o < kMaxBodies; ++o) {
                const Track& q = tracks_[static_cast<size_t>(o)];
                const bool other = o != s && q.occupied && q.has_live;
                shoulders_x[static_cast<size_t>(o)] = other ? shoulder_mid_x(q.last_live) : std::numeric_limits<double>::quiet_NaN();
                crowded = crowded || (other && identity_crowded(s, o));
            }
            take_candidate(t, c, s, shoulders_x, crowded);
            set_coast_crowded(t, crowded);
            run_pipeline(t, s, f);
            if (!t.slot.tracked) {
                free_track(t);
                profiles_[static_cast<size_t>(s)].mark_missing();
                sched_.on_release(s);
                continue;
            }
            note_live(t, s, f);
        }
        pending_ = std::move(keep);
    }

    /// Strict plausibility gate (tracking gate for a dancer who is back) + not a second pose on a tracked body.
    bool candidate_acceptable(const Candidate& cand, const FrameView& f) const {
        const LPSCamBodySlot& slot = cand.slot;
        const bool stranger = (occupied_count() > 0 || !near_warm_anchor(slot, f.timestamp_s)) && !missing_dancer(slot, f);
        if (!plausible(cand, f, stranger)) return false;
        const ShoulderCentre c = shoulder_centre(slot);
        for (int s = 0; s < kMaxBodies; ++s) {
            const Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || !t.slot.tracked) continue;
            const ShoulderCentre k = shoulder_centre(t.slot);
            if (c.ok && k.ok) {
                const bool two_people = ((wiped_now_ >> s) & 1u) != 0u;   // found in a picture without that body
                if (two_people ? std::hypot(c.x - k.x, c.y - k.y) < (std::max)(kApartShouldersMin, kApartShoulders * (std::max)(c.w, k.w))
                               : std::fabs(c.x - k.x) < kSuppressShoulderDx) return false;
            }
            if (partial_pose_inside(slot, t.slot)) return false;
        }
        return true;
    }

    /// Looks like a dancer who is out of view. They may come back sideways, which the gate for strangers refuses.
    bool missing_dancer(const LPSCamBodySlot& slot, const FrameView& f) const {
        const auto now_look = look(slot, f);
        for (int s = 0; s < kMaxBodies && now_look.valid; ++s) {
            const ReentryMemory& m = memory_[static_cast<size_t>(s)];
            if (!tracks_[static_cast<size_t>(s)].occupied && m.valid && m.sig.valid && m.sig.similarity(now_look) >= kOtherLook &&
                same_size(body_scale(slot, aspect_of(f)), m.scale, size_limit(f.timestamp_s - m.last_seen_s))) return true;
        }
        return false;
    }

    /// Free slots whose dancer left less than kReserveS ago.
    int reserved_count(double now) const {
        int n = 0;
        for (int s = 0; s < kMaxBodies; ++s) n += reserved(s, now) ? 1 : 0;
        return n;
    }
    bool reserved(int s, double now) const {
        const ReentryMemory& m = memory_[static_cast<size_t>(s)];
        return !tracks_[static_cast<size_t>(s)].occupied && m.valid && now - m.last_seen_s < kReserveS;
    }

    /// A dancer is out of view while others dance, or left a moment ago: whoever shows up unrecognised may be them.
    bool someone_missing(double now) const {
        const int here = occupied_count(), left = reserved_count(now);
        if (left > 0 && here + left >= 2) return true;
        for (const auto& t : tracks_) {
            if (t.occupied && !t.roi.prev_tracked) return true;
        }
        return false;
    }

    /// The slot for a new body. `known`: it was theirs. `other`: they are not the dancer who was lost right there.
    int whose_slot(const LPSCamBodySlot& slot, const FrameView& f, bool& known, bool& other) const {
        const int s = choose_slot(slot, f, &known);
        if (known) return s;
        const int back = place_left_here(slot, f, other);
        known = back >= 0;
        return known ? back : other ? longest_empty() : s;
    }

    /// Slot `s` holds the person who had left slot `left`. Who of the others looks less like them (one may have their number
    /// by now)? Returns the scale they left with if they are still about as large, else 0.
    double note_return(int s, int left, const LPSCamBodySlot& b, const FrameView& f) {
        returned_ |= 1u << s;
        was_in_[static_cast<size_t>(s)] = left;
        const ReentryMemory& m = memory_[static_cast<size_t>(left)];
        const auto now = look(b, f);
        const bool fits = same_size(body_scale(b, aspect_of(f)), m.scale);
        for (int o = 0; o < kMaxBodies; ++o) {
            const Track& t = tracks_[static_cast<size_t>(o)];
            if (o == s || !t.occupied) continue;
            const bool clothes = m.sig.valid && now.valid && t.sig.valid && m.sig.similarity(t.sig) + kLessLike <= m.sig.similarity(now);
            if (clothes || (fits && !same_size(known_scale(t), m.scale))) less_like_[static_cast<size_t>(s)] |= 1u << o;
        }
        return fits ? m.scale : 0.0;
    }
    /// Somebody who is back: the scale they left with tells from the first look who their crop shows.
    static void recall_scale(Track& t, double scale) {
        if (!(scale > 0.0)) return;
        t.scale = t.mean_scale = scale;
        t.scale_looks = kScaleLooks;
    }

    /// The first look at a new body did not recognise anybody: coming out from behind somebody they are half that person, and
    /// the scale can be wrong. Is it a missing dancer after all?
    void look_again(const FrameView& f) {
        for (int s = 0; s < kMaxBodies; ++s) {
            Track& t = tracks_[static_cast<size_t>(s)];
            if (!t.occupied || !t.stranger || !t.live || !(known_scale(t) > 0.0) || f.timestamp_s - t.acquired_s > kKnowAgainS) continue;
            const auto now = look(t.raw, f);   // the filtered pose comes after: there the clothes may be those of whoever is behind
            double cx, cy, w, best_cost = kReentryNeutralCost;
            torso_features(t.raw, cx, cy, w);
            int best = -1;
            for (int o = 0; o < kMaxBodies && now.valid; ++o) {
                const ReentryMemory& m = memory_[static_cast<size_t>(o)];
                if (tracks_[static_cast<size_t>(o)].occupied || !m.valid || !m.sig.valid || t.acquired_s < m.last_seen_s) continue;   // seen together
                const double alike = m.sig.similarity(now), cost = reentry_cost(cx, cy, w, m.cx, m.cy, m.sh_w, alike);
                if (alike >= kOtherLook && cost < best_cost && same_size(known_scale(t), m.scale, size_limit(t.acquired_s - m.last_seen_s))) { best_cost = cost; best = o; }
            }
            if (best < 0) continue;
            note_return(s, best, t.raw, f);
            t.returned = true;
            t.stranger = false;
            memory_[static_cast<size_t>(best)] = ReentryMemory{};
            profiles_[static_cast<size_t>(best)].reset();
        }
    }

    /// The free slot whose last dancer left longest ago: the memory of the others is still worth something.
    int longest_empty() const {
        int pick = -1;
        double left_s = std::numeric_limits<double>::infinity();
        for (int s = 0; s < phase_limit_; ++s) {
            const ReentryMemory& m = memory_[static_cast<size_t>(s)];
            const double at = m.valid ? m.last_seen_s : -std::numeric_limits<double>::infinity();
            if (!tracks_[static_cast<size_t>(s)].occupied && at < left_s) { left_s = at; pick = s; }
        }
        return pick;
    }

    /*
     * The place of a dancer lost a moment ago right where this body stands (game_slots: admission handover), or -1.
     * `other`: somebody else, whoever the dancer's crop showed after the loss. Much nearer or farther is not them either,
     * but the first look can be wrong: PlayerGate has the next ones.
     */
    int place_left_here(const LPSCamBodySlot& slot, const FrameView& f, bool& other) const {
        const double now = f.timestamp_s, scale = body_scale(slot, aspect_of(f));
        const auto now_look = look(slot, f);
        double cx, cy, w;
        torso_features(slot, cx, cy, w);
        int best = -1;
        double nearest = std::numeric_limits<double>::infinity();
        for (int s = 0; s < kMaxBodies; ++s) {
            const ReentryMemory& m = memory_[static_cast<size_t>(s)];
            if (!reserved(s, now)) continue;
            const double d = std::hypot(cx - m.cx, cy - m.cy);
            const bool here = d <= (std::max)(kHandoverMin, kHandover * (std::max)(w, m.sh_w));
            if (places_elsewhere_ && m.other && other_clothes(m.sig, now_look)) other = true;
            else if (here && d < nearest && (!places_elsewhere_ || same_size(scale, m.scale))) { nearest = d; best = s; }
        }
        other = other && best < 0;
        return best;
    }

    /*
     * Old slot when the re-entry signature matches (cost < neutral, `known`), else the lowest free slot under the
     * limit. While somebody is still dancing, an unknown body does not take the place of a dancer who left a moment
     * ago if another one is free, or player 1 would come back as player 2.
     * With nobody left in view, whoever appears is that dancer coming back, however different they look (closer,
     * turned, other light): they get the most similar of the places left a moment ago. A lone dancer moved to slot 1
     * would stay there, and the game, which ties player 1 to slot 0, would score nothing more.
     */
    int choose_slot(const LPSCamBodySlot& slot, const FrameView& f, bool* known = nullptr) const {
        double cx, cy, shw;
        torso_features(slot, cx, cy, shw);
        skalitz::TorsoSignatureYuv sig{};
        if (f.right && f.width >= 16u && f.height >= 16u) {
            sig = skalitz::TorsoSignatureYuv::extract_from_yuy2(f.right, f.width, f.height, slot);
        }
        const double scale = body_scale(slot, aspect_of(f));
        int best = -1;
        double best_cost = kReentryNeutralCost;
        int lowest = -1, open = -1, just_left = -1;
        double just_left_cost = std::numeric_limits<double>::infinity();
        for (int s = 0; s < kMaxBodies; ++s) {
            if (tracks_[static_cast<size_t>(s)].occupied) continue;
            if (lowest < 0) lowest = s;
            if (open < 0 && !reserved(s, f.timestamp_s)) open = s;
            const ReentryMemory& m = memory_[static_cast<size_t>(s)];
            if (!m.valid) continue;
            const bool comparable = m.sig.valid && sig.valid;
            const double alike = comparable ? m.sig.similarity(sig) : 0.0;
            const double cost = reentry_cost(cx, cy, shw, m.cx, m.cy, m.sh_w, alike);
            if (reserved(s, f.timestamp_s) && cost < just_left_cost) { just_left_cost = cost; just_left = s; }
            if (places_elsewhere_ && !same_size(scale, m.scale, size_limit(f.timestamp_s - m.last_seen_s))) continue;
            if (alike >= (m.other ? kOtherLook : kSamePerson) && cost < best_cost) { best_cost = cost; best = s; }
        }
        if (known) *known = best >= 0;
        if (best >= 0) return best;
        if (occupied_count() == 0) return just_left >= 0 ? just_left : lowest;
        if (places_elsewhere_) return longest_empty();
        return phase_limit_ > 1 && open >= 0 && open < phase_limit_ ? open : lowest;
    }

    void lose_track(int s) {
        const bool watcher = ((watchers_ >> s) & 1u) != 0u;
        release_track(s, /*remember=*/!watcher);
        loss_flag_ = loss_flag_ || !watcher;
    }

    void release_track(int s, bool remember) {
        Track& t = tracks_[static_cast<size_t>(s)];
        if (remember && t.has_live) {
            ReentryMemory& m = memory_[static_cast<size_t>(s)];
            m.valid = true;
            m.last_seen_s = t.last_seen_s;
            torso_features(t.last_live, m.cx, m.cy, m.sh_w);
            m.scale = known_scale(t);
            m.x = t.torso.x; m.y = t.torso.y;
            m.other = t.other;
            m.sig = t.sig;
        } else if (!remember) {
            memory_[static_cast<size_t>(s)] = ReentryMemory{};
        }
        if (remember) profiles_[static_cast<size_t>(s)].mark_missing(); else profiles_[static_cast<size_t>(s)].reset();
        free_track(t);
        watchers_ &= ~(1u << s);
        idle_ &= ~(1u << s);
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
    std::vector<Refusal>                  refusals_;
    uint32_t                              wiped_ = 0u, wiped_now_ = 0u;   // slots wiped out of the detector's picture: of the run in progress, of the last result
    DuplicateReleaser                     dup_;
    FairShareScheduler                    sched_;
    MaskOwnership                         owner_;
    std::array<Candidate, kMaxBodies>     cand_;
    std::array<skalitz::DetectionFeaturesCpp, kMaxBodies> feats_{};
    std::array<skalitz::IdentityProfileCpp, kMaxBodies>   profiles_{};
    skalitz::MultiPlayerAssociatorCpp     assoc_;
    std::array<WarmAnchor, kMaxBodies>    warm_{};
    TrackerStats                          stats_{};

    int      phase_limit_ = kPhaseLimit;
    double   last_loss_s_ = -1e9;   // last frame with a track out of view
    int      quality_ = 0;          // set_quality_level, kept across reset()
    int      shared_runs_ = 0;      // set_shared_runs, kept across reset()
    bool     places_elsewhere_ = false;      // set_places_elsewhere, kept across reset()
    uint32_t watchers_ = 0u, idle_ = 0u;     // set_watchers
    uint32_t returned_ = 0u, other_ = 0u;    // see TrackerOutput::returned_mask, other_mask
    std::array<uint32_t, kMaxBodies> less_like_{};
    std::array<int, kMaxBodies> was_in_{};
    double   run_ms_ = 0.0;         // average landmark run
    uint32_t id_counter_ = 0u;
    double   last_det_s_ = -1e9;
    double   last_frame_s_ = -1e9;
    double   last_seen_s_ = -1e9;    // last frame with somebody, or something that looked like it
    double   last_search_s_ = -1e9;  // last full-frame search in an empty room
    skalitz::WristLumaCacheCpp wrist_luma_;   // reduced images of this frame, shared by the bodies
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
