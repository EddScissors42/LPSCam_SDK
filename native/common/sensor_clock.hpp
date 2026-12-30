/*
 * sensor_clock.hpp — camera clock for the frame timestamps
 *
 * A frame reaches the service late by a varying amount: isochronous transfers complete every 32 packets (4 ms) and
 * the thread may wake late. The OV580 stamps each frame with its own counter (UVC PTS), which has no such jitter.
 * SensorClock spaces the frames by that counter and keeps the result tied to the host clock (QPC).
 *
 * Same goal as `LatestFrameCamera._apply_hw_pts_cadence_lock` in Legacy PSCam Sensor (the counter's rate is not
 * documented, so it is learned from the stream there too), with another host tie: a delay only ever makes a frame
 * late, so the earliest arrivals of the last second are the reference, approached at most 1.5 ms per second.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace lpscam {

class SensorClock {
public:
    static constexpr double kWarmupUs     = 2.0e6;      // baseline before the learned rate is trusted
    static constexpr double kSlew         = 1.5e-3;     // largest correction, as a share of the elapsed time
    static constexpr double kResyncUs     = 25000.0;    // the two clocks disagree by more than this: start again
    static constexpr double kMinFrameUs   = 2000.0;
    static constexpr double kMaxFrameUs   = 250000.0;
    static constexpr double kMinRate      = 0.001;      // ticks per us (1 kHz .. 120 MHz)
    static constexpr double kMaxRate      = 120.0;
    static constexpr size_t kWindow       = 60;

    void reset() { *this = SensorClock{}; }

    bool   locked() const { return locked_; }
    double ticks_per_us() const { return rate_; }

    /// Timestamp (us, host clock) of the frame with counter `pts` that arrived at `host_us`. Strictly increasing,
    /// never later than the arrival. Returns the arrival time until the rate is known or if the counter is unusable.
    uint64_t stamp(uint32_t pts, uint64_t host_us) {
        const double host = has_ ? static_cast<double>(static_cast<int64_t>(host_us - origin_us_)) : 0.0;
        if (!has_) {
            has_ = true;
            origin_us_ = host_us;
            last_out_us_ = host_us;
            restart(pts, 0.0);
            return host_us;
        }
        const uint32_t delta = pts - prev_pts_;         // wraps with the 32-bit counter
        prev_pts_ = pts;
        if (delta == 0u || delta > 0x7FFFFFFFu) {
            restart(pts, host);
            return emit(host_us, host_us);
        }
        ticks_ += delta;
        recent_[head_] = { ticks_, host };
        head_ = (head_ + 1u) % kWindow;
        count_ = (std::min)(count_ + 1u, kWindow);
        const double baseline = host - anchor_host_;
        if (baseline < kWarmupUs) return emit(host_us, host_us);

        const double rate = static_cast<double>(ticks_) / baseline;
        const double step = static_cast<double>(delta) / rate;
        if (rate < kMinRate || rate > kMaxRate || step < kMinFrameUs || step > kMaxFrameUs) {
            restart(pts, host);
            return emit(host_us, host_us);
        }
        rate_ = rate;
        time_ = locked_ ? time_ + step : host;
        double earliest = host - time_;                 // smallest lateness of the last second
        for (size_t i = 0; i < count_; ++i) {
            const double t = time_ - static_cast<double>(ticks_ - recent_[i].ticks) / rate;
            earliest = (std::min)(earliest, recent_[i].host - t);
        }
        if (!locked_) {                                 // start right at the earliest arrival
            locked_ = true;
            time_ += earliest;
            earliest = 0.0;
        }
        if (earliest > kResyncUs || earliest < -kResyncUs) {
            restart(pts, host);
            return emit(host_us, host_us);
        }
        time_ += std::clamp(earliest, -kSlew * step, kSlew * step);
        return emit(origin_us_ + static_cast<uint64_t>((std::max)(0.0, time_)), host_us);
    }

private:
    struct Arrival { uint64_t ticks; double host; };

    void restart(uint32_t pts, double host) {
        prev_pts_ = pts;
        ticks_ = 0;
        anchor_host_ = host;
        locked_ = false;
        count_ = head_ = 0;
    }

    uint64_t emit(uint64_t t, uint64_t host_us) {
        last_out_us_ = (std::max)((std::min)(t, host_us), last_out_us_ + 1u);
        return last_out_us_;
    }

    bool     has_ = false;
    bool     locked_ = false;
    uint32_t prev_pts_ = 0;
    uint64_t origin_us_ = 0;
    uint64_t last_out_us_ = 0;
    uint64_t ticks_ = 0;         // counter ticks since the anchor
    double   anchor_host_ = 0.0; // us since origin
    double   rate_ = 0.0;
    double   time_ = 0.0;        // current frame on the camera clock, us since origin
    std::array<Arrival, kWindow> recent_{};
    size_t   count_ = 0, head_ = 0;
};

} // namespace lpscam
