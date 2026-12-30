/*
 * Steady body rate: turns bodies tracked at the camera rate (up to 60 Hz) into the 30 Hz of a Kinect v2.
 *
 * Legacy Lab skips its gesture / energy update when two bodies are less than 20 ms apart and has already moved its
 * clock by then, so the skipped time is lost: a steady 60 Hz stream would lose nearly every update. The moves are
 * also recorded and calibrated on a Kinect v2, at 30 Hz.
 *
 * push() takes every tracked pose with the time of its video frame and says when to publish, at most once per pose:
 *   - a pose within kSnapUs of the next 1/30 s step is published untouched and the grid restarts from it (every
 *     second frame of a 60 fps stream, every frame of a 30 fps one: no blending, no added delay);
 *   - a source that is not faster than 30 Hz is published untouched at its own rate;
 *   - otherwise the first pose past the step is blended back to it with the previous one (inference at 35-55 Hz).
 * Published times are at least a step less kSnapUs (29.3 ms) apart. A body that is not the same in both poses is not
 * blended.
 * Every filter still runs at the full rate; only what is published changes.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdint>

#include "../include/lpscam.h"

namespace lpscam {

class BodyPacer {
public:
    static constexpr uint64_t kSnapUs  = 4000;
    static constexpr uint64_t kGapUs   = 250000;  // longer hole (or a clock that went back): start over

    /// hz = 0 publishes every pose.
    explicit BodyPacer(double hz = 30.0) : step_us_(hz > 0.0 ? static_cast<uint64_t>(1e6 / hz + 0.5) : 0u) {}

    /// Returns true when `slots` / `ts_us` must be published; both are moved back to the grid step when blended.
    bool push(LPSCamBodySlot* slots, uint64_t& ts_us) {
        if (step_us_ == 0u) return true;
        const uint64_t now = ts_us;
        if (!have_ || now <= prev_us_ || now - prev_us_ > kGapUs) {
            return publish_as_is(slots, now, false);
        }
        const bool slow = now - prev_us_ + kSnapUs >= step_us_;
        if (slow && (prev_as_is_ || prev_slow_)) return publish_as_is(slots, now, true);
        if (now + kSnapUs < next_us_) {
            remember(slots, now, false, slow);
            return false;
        }
        while (next_us_ + step_us_ <= now + kSnapUs) next_us_ += step_us_;   // a hole longer than one step
        if (now <= next_us_ + kSnapUs) return publish_as_is(slots, now, slow);

        // prev_us_ < next_us_ < now: the pose at the step
        const float a = static_cast<float>(static_cast<double>(next_us_ - prev_us_) /
                                           static_cast<double>(now - prev_us_));
        for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) {
            const LPSCamBodySlot newest = slots[i];
            blend(prev_[i], slots[i], a);
            prev_[i] = newest;
        }
        ts_us       = next_us_;
        next_us_   += step_us_;
        prev_us_    = now;
        prev_as_is_ = false;
        prev_slow_  = slow;
        return true;
    }

private:
    bool publish_as_is(const LPSCamBodySlot* slots, uint64_t now, bool slow) {
        next_us_ = now + step_us_;
        remember(slots, now, true, slow);
        return true;
    }

    void remember(const LPSCamBodySlot* slots, uint64_t now, bool as_is, bool slow) {
        for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) prev_[i] = slots[i];
        prev_us_    = now;
        prev_as_is_ = as_is;
        prev_slow_  = slow;
        have_       = true;
    }

    static void mix(float from, float& to, float a) { to = from + (to - from) * a; }

    static void blend(const LPSCamBodySlot& from, LPSCamBodySlot& to, float a) {
        if (!from.tracked || !to.tracked || from.body_id != to.body_id) return;
        mix(from.center_x_m, to.center_x_m, a);
        mix(from.center_y_m, to.center_y_m, a);
        mix(from.depth_m, to.depth_m, a);
        for (int k = 0; k < 4; ++k) mix(from.bbox[k], to.bbox[k], a);
        for (int j = 0; j < LPSCAM_LANDMARK_COUNT; ++j) {   // confidences stay the newest ones
            mix(from.landmarks[j].x, to.landmarks[j].x, a);
            mix(from.landmarks[j].y, to.landmarks[j].y, a);
            mix(from.landmarks[j].z, to.landmarks[j].z, a);
            mix(from.world_landmarks[j].x, to.world_landmarks[j].x, a);
            mix(from.world_landmarks[j].y, to.world_landmarks[j].y, a);
            mix(from.world_landmarks[j].z, to.world_landmarks[j].z, a);
        }
    }

    uint64_t       step_us_;
    uint64_t       prev_us_ = 0;
    uint64_t       next_us_ = 0;
    bool           have_       = false;
    bool           prev_as_is_ = false;   // the previous pose was published at its own time
    bool           prev_slow_  = false;   // it came a full step after the one before
    LPSCamBodySlot prev_[LPSCAM_MAX_BODIES]{};
};

} // namespace lpscam
