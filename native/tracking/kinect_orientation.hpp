/*
 * PSCamera10.dll — Kinect v2 joint orientations (LPSCam_ReadKinectBodies, API v3)
 *
 * C++ port of LegacyPSCam_Sensor/skalitz/kinematics/durango_body25.py (build_durango_body25 orientations,
 * _quat_from_basis, _bone_orientation_quat, _quat_slerp, _clamp_forearm_twist, HandQuaternionSmoother),
 * computed from the 25 joints the export returns:
 *   - orientation[j] is the bone parent -> j: +Y along the bone, +Z as close as possible to a reference
 *     forward vector, +X = Y x Z. SpineBase has no parent and uses SpineBase -> SpineMid. Leaf joints (Head,
 *     HandTips, Thumbs, Feet) get the orientation of the bone that ends in them.
 *   - reference forward = torso forward, (ShoulderRight - ShoulderLeft) x (SpineShoulder - SpineBase), or
 *     (0, 0, -1) when that is degenerate. Hand and HandTip use the palm normal (wrist -> index x wrist ->
 *     pinky, limited to +/-85 degrees of forearm twist from the torso forward); the wrist uses the halfway
 *     vector of both. Without both finger points (confidence < 0.35) the palm falls back to the torso forward.
 *   - the six wrist / hand / hand-tip quaternions pass a dt-aware SLERP low-pass (HandOrientationState). The
 *     other 19 have no memory, so their sign may flip between frames (q and -q are the same rotation).
 *
 * Axes: the reference works in the same space as the export (right-handed, metres, +X = image left = sensor's
 * left, +Y up, +Z away from the camera), so nothing is converted. The finger vectors come from the LPSCam world
 * landmarks (+X = image right), hence the negated X below. The reference's scale * depth_gain is 1 here: LPSCam
 * world landmarks are already metric. A person who faces the camera reads close to identity.
 *
 * Confidence does not gate the bones (as in the reference): a NotTracked joint keeps the orientation of its
 * published position. A zero-length bone, or one that ends in a non-finite joint, is identity (0, 0, 0, 1).
 *
 * Differences from the reference: its coasting frames skip the finger points and the smoother, but LPB1 has no
 * coasting flag, so here they are processed like any other frame.
 *
 * Pure functions, no Win32. The caller guards HandOrientationState (one per handle and slot).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "lpscam.h"

namespace pscamera10 {

struct Vec3d { double x, y, z; };
struct Quatd { double x, y, z, w; };

inline Vec3d operator-(const Vec3d& a, const Vec3d& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline Vec3d operator+(const Vec3d& a, const Vec3d& b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline Vec3d operator*(const Vec3d& a, double s) { return { a.x * s, a.y * s, a.z * s }; }
inline double dot3(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm3(const Vec3d& a) { return std::sqrt(dot3(a, a)); }
inline Vec3d cross3(const Vec3d& a, const Vec3d& b) {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

constexpr Quatd kIdentityQuat{ 0.0, 0.0, 0.0, 1.0 };

inline Quatd quat_normalized(const Quatd& q) {
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (!(n > 1e-8) || !std::isfinite(n)) return kIdentityQuat;
    return { q.x / n, q.y / n, q.z / n, q.w / n };
}

// _quat_from_basis: orthonormal right (+X) / up (+Y) / forward (+Z) columns -> unit quaternion.
inline Quatd quat_from_basis(const Vec3d& r, const Vec3d& u, const Vec3d& f) {
    const double tr = r.x + u.y + f.z;
    Quatd q{};
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        q = { (u.z - f.y) / s, (f.x - r.z) / s, (r.y - u.x) / s, 0.25 * s };
    } else if (r.x > u.y && r.x > f.z) {
        const double s = std::sqrt((std::max)(1e-8, 1.0 + r.x - u.y - f.z)) * 2.0;
        q = { 0.25 * s, (u.x + r.y) / s, (f.x + r.z) / s, (u.z - f.y) / s };
    } else if (u.y > f.z) {
        const double s = std::sqrt((std::max)(1e-8, 1.0 + u.y - r.x - f.z)) * 2.0;
        q = { (u.x + r.y) / s, 0.25 * s, (f.y + u.z) / s, (f.x - r.z) / s };
    } else {
        const double s = std::sqrt((std::max)(1e-8, 1.0 + f.z - r.x - u.y)) * 2.0;
        q = { (f.x + r.z) / s, (f.y + u.z) / s, 0.25 * s, (r.y - u.x) / s };
    }
    return quat_normalized(q);
}

// _bone_orientation_quat: +Y from parent to child, +Z near ref_fwd.
inline Quatd bone_orientation(const Vec3d& parent, const Vec3d& child, const Vec3d& ref_fwd) {
    Vec3d u = child - parent;
    const double un = norm3(u);
    if (!(un >= 1e-5)) return kIdentityQuat;
    u = u * (1.0 / un);
    Vec3d r = cross3(u, ref_fwd);
    double rn = norm3(r);
    if (rn < 1e-4) { // bone parallel to the forward vector
        r = cross3(u, std::fabs(u.x) < 0.85 ? Vec3d{ 1.0, 0.0, 0.0 } : Vec3d{ 0.0, 1.0, 0.0 });
        rn = (std::max)(1e-6, norm3(r));
    }
    r = r * (1.0 / rn);
    return quat_from_basis(r, u, cross3(r, u));
}

// _quat_slerp: shortest arc.
inline Quatd quat_slerp(const Quatd& a, Quatd b, double t) {
    t = std::clamp(t, 0.0, 1.0);
    double d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (d < 0.0) {
        b = { -b.x, -b.y, -b.z, -b.w };
        d = -d;
    }
    double s0 = 1.0 - t, s1 = t;
    if (d <= 0.9995) {
        const double theta = std::acos(d);
        const double sin_t = std::sin(theta);
        s0 = std::sin((1.0 - t) * theta) / sin_t;
        s1 = std::sin(t * theta) / sin_t;
    }
    return quat_normalized({ s0 * a.x + s1 * b.x, s0 * a.y + s1 * b.y, s0 * a.z + s1 * b.z, s0 * a.w + s1 * b.w });
}

// _clamp_forearm_twist: limits the palm's rotation around the forearm to +/-85 degrees from neutral_fwd.
inline Vec3d clamp_forearm_twist(const Vec3d& palm_fwd, const Vec3d& forearm, const Vec3d& neutral_fwd) {
    constexpr double kMaxTwist = 85.0 * 3.14159265358979323846 / 180.0;
    const double fn = norm3(forearm);
    if (!(fn >= 1e-4)) return palm_fwd;
    const Vec3d u = forearm * (1.0 / fn);
    const double p_ax = dot3(palm_fwd, u);
    const Vec3d p = palm_fwd - u * p_ax;
    const Vec3d n = neutral_fwd - u * dot3(neutral_fwd, u);
    const double pn = norm3(p), nn = norm3(n);
    if (pn < 1e-4 || nn < 1e-4) return palm_fwd;
    const Vec3d pu = p * (1.0 / pn), nu = n * (1.0 / nn);
    const double angle = std::atan2(dot3(cross3(nu, pu), u), std::clamp(dot3(nu, pu), -1.0, 1.0));
    if (std::fabs(angle) <= kMaxTwist) return palm_fwd;
    const double a = std::copysign(kMaxTwist, angle);
    const Vec3d o = (nu * std::cos(a) + cross3(u, nu) * std::sin(a)) * pn + u * p_ax;
    const double on = norm3(o);
    return on < 1e-5 ? neutral_fwd : o * (1.0 / on);
}

// Parent of each joint's bone (_DURANGO_BONE_PARENTS); SpineBase is handled apart.
constexpr std::array<uint8_t, LPSCAM_KINECT_JOINT_COUNT> kKinectBoneParent = {
    0, 0, 20, 2,        // SpineBase (unused), SpineMid, Neck, Head
    20, 4, 5, 6,        // left arm
    20, 8, 9, 10,       // right arm
    0, 12, 13, 14,      // left leg
    0, 16, 17, 18,      // right leg
    1,                  // SpineShoulder
    7, 6, 11, 10        // HandTipLeft, ThumbLeft, HandTipRight, ThumbRight
};

// HandQuaternionSmoother state of one body slot.
struct HandOrientationState {
    static constexpr std::array<uint8_t, 6> kJoints = { 6, 7, 21, 10, 11, 23 };
    // A longer gap between two delivered frames starts over (the reference resets when it loses the body, and
    // tracking ids restart from 1 with the service, so the id alone does not tell).
    static constexpr uint64_t kMaxGapUs = 1000000u;

    bool                 active       = false;
    uint64_t             tracking_id  = 0;
    uint64_t             timestamp_us = 0;
    std::array<bool, 6>  has{};
    std::array<Quatd, 6> prev{};

    void reset() { *this = HandOrientationState{}; }

    // Prepares the state for a frame of body `id` and returns its dt in seconds, clamped as in the reference.
    double begin(uint64_t id, uint64_t ts_us) {
        const uint64_t gap = (active && ts_us > timestamp_us) ? ts_us - timestamp_us : 0u;
        if (!active || tracking_id != id || gap > kMaxGapUs) reset();
        active       = true;
        tracking_id  = id;
        timestamp_us = ts_us;
        return gap > 0u ? std::clamp(static_cast<double>(gap) * 1e-6, 0.004, 0.15) : 1.0 / 30.0;
    }

    Quatd smooth(size_t k, const Quatd& cur, double dt) {
        if (!has[k]) {
            has[k]  = true;
            prev[k] = cur;
            return cur;
        }
        const Quatd& p = prev[k];
        const double d = std::fabs(p.x * cur.x + p.y * cur.y + p.z * cur.z + p.w * cur.w);
        const double omega = 2.0 * std::acos((std::min)(1.0, d)) / dt;               // rad/s
        const double frac  = std::clamp((omega - 1.2) / (6.0 - 1.2), 0.0, 1.0);      // calm .. fast
        const double tau   = 0.055 + frac * (0.018 - 0.055);                         // s
        prev[k] = quat_slerp(p, cur, 1.0 - std::exp(-dt / tau));
        return prev[k];
    }
};

// Fills body.orientations from body.joints (already converted). Bit j of finite_joints is set when joint j had a
// finite position; `s` is the source slot (finger points), `ts_us` the frame timestamp.
inline void compute_kinect_orientations(const LPSCamBodySlot& s, uint32_t finite_joints, uint64_t ts_us,
                                        HandOrientationState& state, LPSCamKinectBody& body) {
    auto pos = [&](uint32_t j) -> Vec3d { return { body.joints[j].x, body.joints[j].y, body.joints[j].z }; };
    auto finite = [&](uint32_t j) { return ((finite_joints >> j) & 1u) != 0u; };

    Vec3d torso_fwd{ 0.0, 0.0, -1.0 };
    if (finite(LPSCAM_KJ_SHOULDER_LEFT) && finite(LPSCAM_KJ_SHOULDER_RIGHT) &&
        finite(LPSCAM_KJ_SPINE_SHOULDER) && finite(LPSCAM_KJ_SPINE_BASE)) {
        const Vec3d f = cross3(pos(LPSCAM_KJ_SHOULDER_RIGHT) - pos(LPSCAM_KJ_SHOULDER_LEFT),
                               pos(LPSCAM_KJ_SPINE_SHOULDER) - pos(LPSCAM_KJ_SPINE_BASE));
        const double n = norm3(f);
        if (n > 1e-4) torso_fwd = f * (1.0 / n);
    }

    // Palm normal of one hand (BlazePose wrist / index / pinky), side = +1 left, -1 right.
    auto palm_forward = [&](int wrist, int index, int pinky, uint32_t elbow_j, uint32_t wrist_j, double side) -> Vec3d {
        auto conf = [&](int i) -> double {
            const double c = (std::min)(s.landmarks[i].visibility, s.landmarks[i].presence);
            return std::isfinite(s.landmarks[i].visibility) && std::isfinite(s.landmarks[i].presence) ? c : 0.0;
        };
        auto from_wrist = [&](int i) -> Vec3d {
            const LPSCamWorldPoint& p = s.world_landmarks[i];
            const LPSCamWorldPoint& w = s.world_landmarks[wrist];
            return { -(static_cast<double>(p.x) - w.x), static_cast<double>(p.y) - w.y, static_cast<double>(p.z) - w.z };
        };
        Vec3d palm = torso_fwd;
        if (conf(index) >= 0.35 && conf(pinky) >= 0.35) {
            const Vec3d c = cross3(from_wrist(index), from_wrist(pinky)) * side;
            const double n = norm3(c);
            if (n > 1e-4 && std::isfinite(n)) palm = c * (1.0 / n);
        }
        if (!finite(elbow_j) || !finite(wrist_j)) return palm;
        return clamp_forearm_twist(palm, pos(wrist_j) - pos(elbow_j), torso_fwd);
    };
    auto halfway = [](const Vec3d& a, const Vec3d& b) -> Vec3d {
        const Vec3d m = (a + b) * 0.5;
        const double n = norm3(m);
        return n < 1e-4 ? a : m * (1.0 / n);
    };
    const Vec3d palm_l  = palm_forward(15, 19, 17, LPSCAM_KJ_ELBOW_LEFT, LPSCAM_KJ_WRIST_LEFT, 1.0);
    const Vec3d palm_r  = palm_forward(16, 20, 18, LPSCAM_KJ_ELBOW_RIGHT, LPSCAM_KJ_WRIST_RIGHT, -1.0);
    const Vec3d wrist_l = halfway(torso_fwd, palm_l);
    const Vec3d wrist_r = halfway(torso_fwd, palm_r);

    std::array<Quatd, LPSCAM_KINECT_JOINT_COUNT> q;
    std::array<bool, LPSCAM_KINECT_JOINT_COUNT> usable;
    for (uint32_t j = 0; j < LPSCAM_KINECT_JOINT_COUNT; ++j) {
        const uint32_t from = kKinectBoneParent[j];
        const uint32_t to   = j == LPSCAM_KJ_SPINE_BASE ? static_cast<uint32_t>(LPSCAM_KJ_SPINE_MID) : j;
        const Vec3d* ref = &torso_fwd;
        switch (j) {
            case LPSCAM_KJ_WRIST_LEFT:                                 ref = &wrist_l; break;
            case LPSCAM_KJ_WRIST_RIGHT:                                ref = &wrist_r; break;
            case LPSCAM_KJ_HAND_LEFT:  case LPSCAM_KJ_HAND_TIP_LEFT:   ref = &palm_l;  break;
            case LPSCAM_KJ_HAND_RIGHT: case LPSCAM_KJ_HAND_TIP_RIGHT:  ref = &palm_r;  break;
            default: break;
        }
        usable[j] = finite(from) && finite(to);
        q[j] = usable[j] ? bone_orientation(pos(from), pos(to), *ref) : kIdentityQuat;
    }

    const double dt = state.begin(body.tracking_id, ts_us);
    for (size_t k = 0; k < HandOrientationState::kJoints.size(); ++k) {
        const uint32_t j = HandOrientationState::kJoints[k];
        if (usable[j]) q[j] = state.smooth(k, q[j], dt);
        else           state.has[k] = false; // identity now, starts over when the joint is back
    }

    for (uint32_t j = 0; j < LPSCAM_KINECT_JOINT_COUNT; ++j) {
        body.orientations[j] = LPSCamKinectOrientation{ static_cast<float>(q[j].x), static_cast<float>(q[j].y),
                                                        static_cast<float>(q[j].z), static_cast<float>(q[j].w) };
    }
}

} // namespace pscamera10
