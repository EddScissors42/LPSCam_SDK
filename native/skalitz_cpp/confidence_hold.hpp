/*
 * Skalitz C++20 Engine — Published joint confidence hold (fast attack, held release)
 *
 * The game turns each joint's published confidence into a Kinect TrackingState. Legacy Lab zeroes a joint's
 * velocity/acceleration (its energy) and restarts that joint's filter when it is Inferred now or was not Tracked
 * on the previous frame. Raw BlazePose visibility dips for a few frames during a fast swing (a blurred wrist
 * reads ~0.4), so publishing it raw kills arm energy on exactly the strongest moves.
 *
 * Per joint, per body slot:
 *   - attack:  a raw value at or above the held value is published at once and restarts the hold timer;
 *   - hold:    below the held value, the held value is kept for kHoldS (0.25 s);
 *   - release: after the hold, the published value decays towards the raw value with time constant
 *              kReleaseTauS (0.12 s), never below the raw value;
 *   - lost:    a joint that is not being estimated sensibly (non-finite, its 2D landmark more than
 *              kFrameMargin outside the image, or a network confidence below kLostConf, judged on the
 *              `observed` value the backend gave before any filter floor) publishes the raw value at once, so a
 *              real loss still drops immediately.
 *   - coasting: no detection in this frame. Time passes, but the coasting's confidence floor (person_lock.hpp,
 *              0.38) never raises a joint: one nobody was seeing must not turn Tracked because the body was lost.
 * With a detection, the published value is never below the raw value; it is never above 1. Only the published
 * confidence is changed; every filter stage of the pipeline runs on the raw value. reset() on slot release / pipeline reset.
 * raw(j) keeps the value each apply() replaced, so a consumer outside the pipeline (the service's
 * MultiBodyTracker: mask ownership, duplicate release, re-entry) can go on working on the raw value too.
 *
 * The Python reference is LegacyPSCam_Sensor/skalitz/kinematics/confidence_hold.py (same rules and constants, on the
 * 25 Kinect joints).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "../include/lpscam.h"

namespace skalitz {

class ConfidenceHoldCpp {
public:
    static constexpr int    kJoints      = 33;
    static constexpr double kHoldS       = 0.25;  // held release: keep the held level this long
    static constexpr double kReleaseTauS = 0.12;  // then decay towards the raw value
    static constexpr float  kLostConf    = 0.10f; // raw below this: the joint is lost, publish raw at once
    static constexpr float  kFrameMargin = 0.05f; // 2D landmark this far outside [0, 1]: lost

    ConfidenceHoldCpp() { reset(); }

    void reset() {
        held_.fill(0.0f);
        hold_left_s_.fill(0.0);
        raw_.fill(0.0f);
    }

    float held(int j) const { return held_[static_cast<size_t>(j)]; }
    /// The unmodified slot visibility the last apply() replaced (as given, NaN included).
    float raw(int j) const { return raw_[static_cast<size_t>(j)]; }

    /*
     * Applies the hold to slot.landmarks[*].visibility in place (raw in, published out). `observed` is the network
     * confidence of this frame before the pipeline's floors (the hidden-arm floor would otherwise make a joint the
     * network no longer sees look "estimated"); null = judge loss on the slot's own value. `coasting`: see above.
     */
    void apply(LPSCamBodySlot& slot, double dt_sec, const std::array<float, kJoints>* observed = nullptr,
               bool coasting = false) {
        const double dt = std::isfinite(dt_sec) ? std::clamp(dt_sec, 0.0, 0.25) : (1.0 / 60.0);
        const double keep = std::exp(-dt / kReleaseTauS);
        for (int j = 0; j < kJoints; ++j) {
            auto& l = slot.landmarks[j];
            const size_t k = static_cast<size_t>(j);
            float raw = l.visibility;
            raw_[k] = raw;
            const bool finite = std::isfinite(raw) && std::isfinite(l.x) && std::isfinite(l.y);
            if (!std::isfinite(raw)) raw = 0.0f;
            raw = std::clamp(raw, 0.0f, 1.0f);
            if (coasting) raw = (std::min)(raw, held_[k]);
            const bool in_frame = finite && l.x >= -kFrameMargin && l.x <= 1.0f + kFrameMargin &&
                                  l.y >= -kFrameMargin && l.y <= 1.0f + kFrameMargin;
            const float seen = observed ? (*observed)[k] : raw;
            if (!finite || !in_frame || !(seen >= kLostConf)) {
                held_[k] = raw;              // truly lost: no hold
                hold_left_s_[k] = 0.0;
            } else if (raw >= held_[k]) {
                held_[k] = raw;              // fast attack
                hold_left_s_[k] = kHoldS;
            } else if (hold_left_s_[k] > 0.0) {
                hold_left_s_[k] -= dt;       // held release (keeps held_[k])
            } else {
                held_[k] = (std::max)(raw, static_cast<float>(raw + (held_[k] - raw) * keep));
            }
            l.visibility = held_[k];
        }
    }

private:
    std::array<float, kJoints>  held_{};
    std::array<double, kJoints> hold_left_s_{};
    std::array<float, kJoints>  raw_{};
};

} // namespace skalitz
