/*
 * Automatic quality control of the body loop: sheds secondary work when a frame costs more than the PC can give.
 *
 * Bodies are published at 30 Hz (BodyPacer), so a frame may take 33.3 ms. The average cost of a frame is compared
 * with that budget: over 90 % of it for 1 s goes one level up, under 60 % for 3 s goes one level down. A level that
 * is needed again within 10 s of being left doubles the wait before the next try (up to 60 s), so a load at the
 * border does not make it swing.
 *
 * The levels are applied by MultiBodyTracker::set_quality_level:
 *   0  everything
 *   1  the person detector runs less often
 * Landmarks, filters, stereo depth and the 30 Hz of the bodies are never touched. Silhouettes are not a level: they
 * cost about 3 % of a frame with two bodies (measured 2026-12-30).
 *
 * Pure: no Win32, no ONNX Runtime.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>

namespace lpscam {

class QualityGovernor {
public:
    static constexpr int    kMaxLevel   = 1;
    static constexpr double kBudgetMs   = 1000.0 / 30.0;
    static constexpr double kUpShare    = 0.90;
    static constexpr double kDownShare  = 0.60;
    static constexpr double kUpAfterS   = 1.0;
    static constexpr double kDownAfterS = 3.0;
    static constexpr double kRelapseS   = 10.0;
    static constexpr double kMaxWaitS   = 60.0;
    static constexpr double kTauS       = 0.5;
    static constexpr double kGapS       = 0.25;

    void reset() { *this = QualityGovernor{}; }

    int    level() const { return level_; }
    double average_ms() const { return avg_ms_; }

    /// One processed frame: `now_s` = when it ended, `work_ms` = what it cost. Returns true when the level changed.
    bool frame(double now_s, double work_ms) {
        if (!std::isfinite(now_s) || !std::isfinite(work_ms) || work_ms < 0.0) return false;
        const double dt = now_s - last_s_;
        // A hole (video stopped, not a slow frame) or a clock that went back: nothing measured before it counts
        if (!has_ || dt <= 0.0 || dt > kGapS + work_ms * 1e-3) {
            const bool changed = level_ != 0;
            reset();
            has_ = true;
            last_s_ = now_s;
            avg_ms_ = work_ms;
            return changed;
        }
        last_s_ = now_s;
        avg_ms_ += (work_ms - avg_ms_) * (1.0 - std::exp(-dt / kTauS));

        over_s_  = avg_ms_ > kUpShare * kBudgetMs ? over_s_ + dt : 0.0;
        under_s_ = avg_ms_ < kDownShare * kBudgetMs ? under_s_ + dt : 0.0;
        since_down_s_ += dt;
        if (over_s_ >= kUpAfterS && level_ < kMaxLevel) {
            if (since_down_s_ < kRelapseS) wait_s_ = (std::min)(2.0 * wait_s_, kMaxWaitS);
            else if (level_ == 0) wait_s_ = kDownAfterS;
            since_down_s_ = kRelapseS;
            ++level_;
            over_s_ = under_s_ = 0.0;
            return true;
        }
        if (under_s_ >= wait_s_ && level_ > 0) {
            --level_;
            since_down_s_ = 0.0;
            over_s_ = under_s_ = 0.0;
            return true;
        }
        return false;
    }

private:
    bool   has_ = false;
    int    level_ = 0;
    double last_s_ = 0.0;
    double avg_ms_ = 0.0;
    double over_s_ = 0.0;
    double under_s_ = 0.0;
    double wait_s_ = kDownAfterS;
    double since_down_s_ = kRelapseS;   // time since the last step down
};

} // namespace lpscam
