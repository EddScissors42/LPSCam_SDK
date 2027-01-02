/*
 * Runs the person detector next to the body loop.
 *
 * One run takes 12 to 30 ms, up to three times per second. Called from the body loop it held that body back and cost
 * one or two of the 30 bodies per second (measured on the camera, 2026-12-30). The Python engine keeps it on its own
 * thread too (second_player_probe.py).
 *
 * start() prepares the network input on the caller's thread, so the frame can be reused right after it, and returns at
 * once. poll() hands the result over, once. One run at a time: start() is refused until the last result was taken.
 * A result that no longer fits the picture is dropped: another frame size, or older than kMaxAgeS (the video stopped).
 *
 * Pure: no Win32, no ONNX Runtime.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

#include "multi_body_tracker.hpp"

namespace lpscam {

class BackgroundDetector {
public:
    using Prepare = std::function<bool(const mbt::FrameView&)>;
    using Run     = std::function<int(PersonDetection*, int, float&)>;
    static constexpr double kMaxAgeS = 0.5;

    BackgroundDetector(Prepare prepare, Run run) : prepare_(std::move(prepare)), run_(std::move(run)) {
        try {
            worker_ = std::thread([this] { work(); });
        } catch (const std::system_error&) {
            // No thread to be had: available() says so and the tracker calls detect() instead
        }
    }
    ~BackgroundDetector() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }
    BackgroundDetector(const BackgroundDetector&) = delete;
    BackgroundDetector& operator=(const BackgroundDetector&) = delete;

    bool available() const { return worker_.joinable(); }

    bool start(const mbt::FrameView& f) {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (state_ != State::Idle) return false;
        }
        if (!prepare_(f)) return false;   // idle: the worker does not touch the input
        width_ = f.width;
        height_ = f.height;
        started_s_ = f.timestamp_s;
        {
            std::lock_guard<std::mutex> lk(m_);
            state_ = State::Running;
        }
        cv_.notify_one();
        return true;
    }

    int poll(const mbt::FrameView& f, PersonDetection* out, int max_out, float& ms) {
        std::lock_guard<std::mutex> lk(m_);
        if (state_ != State::Done) return mbt::BodyInferenceBackend::kDetectionPending;
        state_ = State::Idle;
        const double age = f.timestamp_s - started_s_;
        if (f.width != width_ || f.height != height_ || !(age >= 0.0 && age <= kMaxAgeS)) {
            return mbt::BodyInferenceBackend::kDetectionPending;
        }
        ms = ms_;
        const int n = (std::min)(count_, max_out);
        for (int i = 0; i < n; ++i) out[i] = found_[static_cast<size_t>(i)];
        return n;
    }

private:
    enum class State { Idle, Running, Done };

    void work() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            cv_.wait(lk, [this] { return stop_ || state_ == State::Running; });
            if (stop_) return;
            lk.unlock();
            float ms = 0.0f;
            const int n = run_(found_.data(), static_cast<int>(found_.size()), ms);
            lk.lock();
            count_ = n;
            ms_ = ms;
            state_ = State::Done;
        }
    }

    Prepare prepare_;
    Run     run_;

    std::mutex              m_;
    std::condition_variable cv_;
    State                   state_ = State::Idle;
    bool                    stop_ = false;
    int                     count_ = 0;
    float                   ms_ = 0.0f;
    std::array<PersonDetection, mbt::kMaxDetections> found_{};   // the worker's while Running, the caller's otherwise

    uint32_t width_ = 0;        // frame of the run in progress (caller's thread only)
    uint32_t height_ = 0;
    double   started_s_ = 0.0;

    std::thread worker_;
};

} // namespace lpscam
