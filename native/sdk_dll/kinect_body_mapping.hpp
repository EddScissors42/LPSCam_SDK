/*
 * PSCamera10.dll — BlazePose 33 landmarks -> Kinect v2 25 joints (LPSCam_ReadKinectBodies, API v3)
 *
 * Port of convert_slot_to_kinect25 from the integration kit example (lpscam_backend_example.cpp), which
 * itself follows the Python Legacy PSCam Sensor rules:
 *   - SpineBase = hip centre, SpineShoulder = shoulder centre, SpineMid = lerp(hips, shoulders, kSpineMid),
 *     Head = mean(mean(ears), nose) pushed away from SpineShoulder by kHeadReach, Neck = lerp(SpineShoulder, Head,
 *     kNeck), HipLeft / HipRight pulled towards SpineBase by kHipWidth: the proportions of a real Kinect v2 (below);
 *   - Hand = palm: weighted mean of index / pinky / thumb (weights 0.42 / 0.36 / 0.22 x confidence, points
 *     below 0.25 / 0.25 / 0.28 dropped);
 *   - HandTip = Hand + 7.5 cm towards the fingers (0.55 index + 0.45 pinky from the wrist), or along
 *     wrist -> hand when the fingers are not seen (confidence < 0.30);
 *   - Thumb = wrist + wrist->thumb clamped to 5.2..10.5 cm (thumb confidence >= 0.25), else 65 % of
 *     wrist -> hand (the Python app's extra lateral offset is omitted);
 *   - camera space: the skeleton (BlazePose world landmarks, hip-centred, +X image right) is moved onto the
 *     slot's torso centre (center_x_m, center_y_m, depth_m) through the shoulder + hip mean, and X is negated
 *     (Kinect +X = sensor's left).
 * Confidence of a joint = the published (held) BlazePose visibility; a derived joint takes the minimum of
 * the points it is built from (the palm: the best weighted point). TrackingState comes from that value with
 * LPSCAM_KINECT_TRACKED_MIN_CONF / LPSCAM_KINECT_INFERRED_MIN_CONF (lpscam.h).
 * Joint orientations are computed from these joints in kinect_orientation.hpp.
 *
 * Pure functions, no Win32.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "lpscam.h"
#include "kinect_orientation.hpp"

namespace pscamera10 {

inline uint32_t kinect_tracking_state(float confidence) {
    if (!(confidence >= LPSCAM_KINECT_INFERRED_MIN_CONF)) return LPSCAM_TRACKING_STATE_NOT_TRACKED; // NaN too
    if (confidence >= LPSCAM_KINECT_TRACKED_MIN_CONF) return LPSCAM_TRACKING_STATE_TRACKED;
    return LPSCAM_TRACKING_STATE_INFERRED;
}

// BlazePose -> Kinect v2 proportions, same values as to_kinect_v2_proportions in the Python Legacy PSCam Sensor.
// Medians of 117 upright frontal instants of one dancer, with the Python engine and a real Kinect v2 on the same pictures
// (torso = SpineBase -> SpineShoulder): hip width 0.29 torso against 0.45, Head 0.432 above the shoulders against 0.369.
// The image points (u, v) have their own factors: the 2D landmarks have narrower hips than the world ones.
constexpr float kSpineMid    = 0.573f;
constexpr float kNeck        = 0.315f;
constexpr float kHipWidth    = 0.65f;
constexpr float kHipWidthUv  = 0.79f;
constexpr float kHeadReach   = 1.17f;
constexpr float kHeadReachUv = 1.12f;

// Converts one tracked LPSCam slot of the frame stamped `timestamp_us`. `out` is fully overwritten; `hands` is
// the slot's orientation filter state (one per handle and slot, guarded by the caller).
inline void convert_slot_to_kinect(const LPSCamBodySlot& s, uint32_t slot_index, uint64_t timestamp_us,
                                   HandOrientationState& hands, LPSCamKinectBody& out) {
    std::memset(&out, 0, sizeof(out));

    struct P { float x, y, z, c, u, v; };
    auto finite_or0 = [](float f) { return std::isfinite(f) ? f : 0.0f; };
    auto lm = [&](int i) -> P {
        const LPSCamWorldPoint& w = s.world_landmarks[i];
        const LPSCamLandmark& l = s.landmarks[i];
        const float c = std::isfinite(l.visibility) ? std::clamp(l.visibility, 0.0f, 1.0f) : 0.0f;
        return P{ w.x, w.y, w.z, c, l.x, l.y };
    };
    auto avg2 = [](const P& a, const P& b) -> P {
        return P{ (a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f, (a.z + b.z) * 0.5f, (std::min)(a.c, b.c),
                  (a.u + b.u) * 0.5f, (a.v + b.v) * 0.5f };
    };
    auto lerp = [](const P& a, const P& b, float t) -> P {
        return P{ a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, (std::min)(a.c, b.c),
                  a.u + (b.u - a.u) * t, a.v + (b.v - a.v) * t };
    };
    auto palm = [&](int idx, int pinky, int thumb) -> P {
        const P a = lm(idx), b = lm(pinky), c = lm(thumb);
        const float wa = (a.c >= 0.25f) ? 0.42f * a.c : 0.0f;
        const float wb = (b.c >= 0.25f) ? 0.36f * b.c : 0.0f;
        const float wc = (c.c >= 0.28f) ? 0.22f * c.c : 0.0f;
        const float ws = wa + wb + wc;
        if (ws < 1e-6f) return (b.c > a.c) ? b : a;
        float pc = 0.0f;
        if (wa > 0.0f) pc = (std::max)(pc, a.c);
        if (wb > 0.0f) pc = (std::max)(pc, b.c);
        if (wc > 0.0f) pc = (std::max)(pc, c.c);
        return P{ (a.x * wa + b.x * wb + c.x * wc) / ws, (a.y * wa + b.y * wb + c.y * wc) / ws,
                  (a.z * wa + b.z * wb + c.z * wc) / ws, pc,
                  (a.u * wa + b.u * wb + c.u * wc) / ws, (a.v * wa + b.v * wb + c.v * wc) / ws };
    };
    auto hand_tip = [&](const P& wrist, const P& hand, int idx, int pinky) -> P {
        float dx = hand.x - wrist.x, dy = hand.y - wrist.y, dz = hand.z - wrist.z;
        const float n = std::sqrt(dx * dx + dy * dy + dz * dz);
        float ux = 0.0f, uy = -1.0f, uz = 0.0f;
        if (n > 1e-4f) { ux = dx / n; uy = dy / n; uz = dz / n; }
        const P a = lm(idx), b = lm(pinky);
        if (a.c >= 0.30f || b.c >= 0.30f) {
            const float tx = 0.55f * (a.x - wrist.x) + 0.45f * (b.x - wrist.x);
            const float ty = 0.55f * (a.y - wrist.y) + 0.45f * (b.y - wrist.y);
            const float tz = 0.55f * (a.z - wrist.z) + 0.45f * (b.z - wrist.z);
            const float tn = std::sqrt(tx * tx + ty * ty + tz * tz);
            if (tn > 0.02f) { ux = tx / tn; uy = ty / tn; uz = tz / tn; }
        }
        P o = hand;
        o.x += ux * 0.075f; o.y += uy * 0.075f; o.z += uz * 0.075f;
        o.u = hand.u + (hand.u - wrist.u) * 0.6f; // image position: approximation along wrist -> hand
        o.v = hand.v + (hand.v - wrist.v) * 0.6f;
        return o;
    };
    auto thumb_pt = [&](const P& wrist, const P& hand, int thumb) -> P {
        const P t = lm(thumb);
        if (t.c >= 0.25f) {
            const float dx = t.x - wrist.x, dy = t.y - wrist.y, dz = t.z - wrist.z;
            const float n = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (n > 1e-4f) {
                const float sc = (std::max)(0.052f, (std::min)(0.105f, n)) / n;
                return P{ wrist.x + dx * sc, wrist.y + dy * sc, wrist.z + dz * sc,
                          (std::min)(hand.c, (std::max)(0.42f, t.c)), t.u, t.v };
            }
        }
        const float dx = hand.x - wrist.x, dy = hand.y - wrist.y, dz = hand.z - wrist.z;
        return P{ wrist.x + dx * 0.65f, wrist.y + dy * 0.65f, wrist.z + dz * 0.65f, hand.c,
                  wrist.u + (hand.u - wrist.u) * 0.65f, wrist.v + (hand.v - wrist.v) * 0.65f };
    };

    const P sh_l = lm(11), sh_r = lm(12), hip_l = lm(23), hip_r = lm(24);
    const P sh_c = avg2(sh_l, sh_r);
    const P hip_c = avg2(hip_l, hip_r);
    // a + (b - a) * t (world) / * tuv (image), with the confidence of b
    auto reach = [](const P& a, const P& b, float t, float tuv) -> P {
        return P{ a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, b.c,
                  a.u + (b.u - a.u) * tuv, a.v + (b.v - a.v) * tuv };
    };
    const P head = reach(sh_c, avg2(avg2(lm(7), lm(8)), lm(0)), kHeadReach, kHeadReachUv);
    const P hand_l = palm(19, 17, 21), hand_r = palm(20, 18, 22);
    const P wrist_l = lm(15), wrist_r = lm(16);

    std::array<P, LPSCAM_KINECT_JOINT_COUNT> k{};
    k[LPSCAM_KJ_SPINE_BASE]     = hip_c;
    k[LPSCAM_KJ_SPINE_MID]      = lerp(hip_c, sh_c, kSpineMid);
    k[LPSCAM_KJ_SPINE_SHOULDER] = sh_c;
    k[LPSCAM_KJ_HEAD]           = head;
    k[LPSCAM_KJ_NECK]           = lerp(sh_c, head, kNeck);
    k[LPSCAM_KJ_SHOULDER_LEFT]  = sh_l;     k[LPSCAM_KJ_SHOULDER_RIGHT] = sh_r;
    k[LPSCAM_KJ_ELBOW_LEFT]     = lm(13);   k[LPSCAM_KJ_ELBOW_RIGHT]    = lm(14);
    k[LPSCAM_KJ_WRIST_LEFT]     = wrist_l;  k[LPSCAM_KJ_WRIST_RIGHT]    = wrist_r;
    k[LPSCAM_KJ_HAND_LEFT]      = hand_l;   k[LPSCAM_KJ_HAND_RIGHT]     = hand_r;
    k[LPSCAM_KJ_HAND_TIP_LEFT]  = hand_tip(wrist_l, hand_l, 19, 17);
    k[LPSCAM_KJ_HAND_TIP_RIGHT] = hand_tip(wrist_r, hand_r, 20, 18);
    k[LPSCAM_KJ_THUMB_LEFT]     = thumb_pt(wrist_l, hand_l, 21);
    k[LPSCAM_KJ_THUMB_RIGHT]    = thumb_pt(wrist_r, hand_r, 22);
    k[LPSCAM_KJ_HIP_LEFT]       = reach(hip_c, hip_l, kHipWidth, kHipWidthUv);
    k[LPSCAM_KJ_HIP_RIGHT]      = reach(hip_c, hip_r, kHipWidth, kHipWidthUv);
    k[LPSCAM_KJ_KNEE_LEFT]      = lm(25);   k[LPSCAM_KJ_KNEE_RIGHT]     = lm(26);
    k[LPSCAM_KJ_ANKLE_LEFT]     = lm(27);   k[LPSCAM_KJ_ANKLE_RIGHT]    = lm(28);
    k[LPSCAM_KJ_FOOT_LEFT]      = lm(31);   k[LPSCAM_KJ_FOOT_RIGHT]     = lm(32);

    // Anchor: the slot's torso centre is approximated in world landmarks by the shoulder + hip mean.
    const float ref_x = (sh_l.x + sh_r.x + hip_l.x + hip_r.x) * 0.25f;
    const float ref_y = (sh_l.y + sh_r.y + hip_l.y + hip_r.y) * 0.25f;
    const float ref_z = (sh_l.z + sh_r.z + hip_l.z + hip_r.z) * 0.25f;

    uint32_t finite_joints = 0u;
    for (uint32_t j = 0; j < LPSCAM_KINECT_JOINT_COUNT; ++j) {
        const P& p = k[j];
        LPSCamKinectJoint& o = out.joints[j];
        const float cam_x = s.center_x_m + (p.x - ref_x); // +X = image right
        o.x = -cam_x;                                     // Kinect: +X = sensor's left
        o.y = s.center_y_m + (p.y - ref_y);
        o.z = s.depth_m + (p.z - ref_z);
        o.confidence = std::isfinite(p.c) ? p.c : 0.0f;
        o.u = finite_or0(p.u);
        o.v = finite_or0(p.v);
        if (!std::isfinite(o.x) || !std::isfinite(o.y) || !std::isfinite(o.z)) {
            o.x = o.y = o.z = 0.0f;
            o.confidence = 0.0f;
        } else {
            finite_joints |= 1u << j;
        }
        o.tracking_state = kinect_tracking_state(o.confidence);
    }

    out.is_tracked     = 1u;
    out.slot           = slot_index;
    out.tracking_id    = s.body_id;
    out.depth_source   = s.depth_source;
    out.presence_score = finite_or0(s.presence_score);
    out.energy_raw     = finite_or0(s.energy_raw);
    out.energy_norm    = finite_or0(s.energy_norm);
    // No hand classification yet (lpscam.h, LPSCamHandState): Unknown while the hand joint is seen.
    const bool hl = out.joints[LPSCAM_KJ_HAND_LEFT].tracking_state != LPSCAM_TRACKING_STATE_NOT_TRACKED;
    const bool hr = out.joints[LPSCAM_KJ_HAND_RIGHT].tracking_state != LPSCAM_TRACKING_STATE_NOT_TRACKED;
    out.hand_left_state       = hl ? LPSCAM_HAND_STATE_UNKNOWN : LPSCAM_HAND_STATE_NOT_TRACKED;
    out.hand_right_state      = hr ? LPSCAM_HAND_STATE_UNKNOWN : LPSCAM_HAND_STATE_NOT_TRACKED;
    out.hand_left_confidence  = LPSCAM_TRACKING_CONFIDENCE_LOW;
    out.hand_right_confidence = LPSCAM_TRACKING_CONFIDENCE_LOW;

    compute_kinect_orientations(s, finite_joints, timestamp_us, hands, out);
}

} // namespace pscamera10
