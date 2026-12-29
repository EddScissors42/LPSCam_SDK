/*
 * LPSCamMonitor supervisor policy (pure logic, no Win32 calls: unit-tested via --self-test).
 *
 *   - AbsenceGrace: the camera must be absent for a continuous span of time (not a number of
 *     loop wakeups: PnP bursts wake the loop many times per second) before LPSCamService may be
 *     stopped, and never while the service reports attached clients, or while that count is
 *     unknown. A connected game then rides out an unplug / replug: the service keeps retrying
 *     the capture open and resumes on the same shared-memory channels.
 *   - RestartBackoff: an unexpected exit of LPSCamService is restarted after a delay that
 *     doubles for each exit that came soon after its launch, capped, and reset once a launch
 *     has run long enough to count as healthy. A launch that fails outright (missing or
 *     quarantined exe, CreateProcess error) counts as a quick exit too, so it is retried with
 *     the same backoff instead of on every loop pass.
 *   - LivenessWatch: a running LPSCamService is asked GET_STATUS every kProbeIntervalMs (after a
 *     start-up grace). When it has not answered for kHungMs and for at least kHungProbes probes
 *     in a row, it is considered hung (deadlocked, alive but not serving) and is terminated and
 *     restarted through the backoff, camera present or not.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdint>

namespace lpscam::monitor_policy {

using Tick = unsigned long long; // GetTickCount64() milliseconds

constexpr Tick kAbsentGraceMs     = 6000u;
constexpr Tick kBackoffInitialMs  = 1000u;
constexpr Tick kBackoffMaxMs      = 30000u;
constexpr Tick kHealthyRunMs      = 30000u;
constexpr Tick kProbeIntervalMs   = 5000u;
constexpr Tick kStartupGraceMs    = 15000u;
constexpr Tick kHungMs            = 30000u;
constexpr uint32_t kHungProbes    = 3u;

class AbsenceGrace {
public:
    explicit AbsenceGrace(Tick grace_ms = kAbsentGraceMs) : grace_ms_(grace_ms) {}

    // Call on every loop pass with whether any PS4 Camera (bootloader or streaming) is present.
    void observe(bool device_present, Tick now) {
        if (device_present) {
            absent_since_ = 0;
            absent_ = false;
        } else if (!absent_) {
            absent_ = true;
            absent_since_ = now;
        }
    }

    bool absent() const { return absent_; }

    Tick absent_for(Tick now) const {
        return (absent_ && now >= absent_since_) ? now - absent_since_ : 0u;
    }

    // clients_known = the service answered GET_STATUS (or its header could be read).
    bool should_stop(Tick now, bool clients_known, uint32_t clients) const {
        if (!absent_ || absent_for(now) < grace_ms_) return false;
        if (!clients_known) return false; // never stop a service we could not ask
        return clients == 0u;
    }

private:
    Tick grace_ms_;
    Tick absent_since_ = 0;
    bool absent_ = false;
};

class RestartBackoff {
public:
    RestartBackoff(Tick initial_ms = kBackoffInitialMs, Tick max_ms = kBackoffMaxMs, Tick healthy_ms = kHealthyRunMs)
        : initial_ms_(initial_ms), max_ms_(max_ms), healthy_ms_(healthy_ms) {}

    void on_launch(Tick now) { launched_at_ = now; }

    // Unexpected exit (crash, or any exit the monitor did not ask for).
    void on_unexpected_exit(Tick now) {
        const Tick ran = now >= launched_at_ ? now - launched_at_ : 0u;
        if (ran >= healthy_ms_) {
            failures_ = 0;
        }
        ++failures_;
        Tick delay = initial_ms_;
        for (uint32_t i = 1; i < failures_ && delay < max_ms_; ++i) delay *= 2u;
        if (delay > max_ms_) delay = max_ms_;
        next_allowed_ = now + delay;
    }

    // The launch itself failed (no process): same penalty as an exit right after a launch.
    void on_launch_failed(Tick now) {
        on_launch(now);
        on_unexpected_exit(now);
    }

    // Intentional stop by the monitor: no penalty for the next start.
    void on_intentional_stop() {
        failures_ = 0;
        next_allowed_ = 0;
    }

    Tick wait_remaining(Tick now) const { return next_allowed_ > now ? next_allowed_ - now : 0u; }
    uint32_t failures() const { return failures_; }

private:
    Tick     initial_ms_;
    Tick     max_ms_;
    Tick     healthy_ms_;
    Tick     launched_at_  = 0;
    Tick     next_allowed_ = 0;
    uint32_t failures_     = 0;
};

class LivenessWatch {
public:
    LivenessWatch(Tick interval_ms = kProbeIntervalMs, Tick startup_ms = kStartupGraceMs, Tick hung_ms = kHungMs,
                  uint32_t hung_probes = kHungProbes)
        : interval_ms_(interval_ms), startup_ms_(startup_ms), hung_ms_(hung_ms), hung_probes_(hung_probes) {}

    void on_launch(Tick now) {
        launched_at_ = now;
        last_ok_ = now;
        last_probe_ = 0;
        probed_ = false;
        failed_ = 0;
    }

    // A probe is due (the service is past its start-up grace and the last probe is old enough).
    bool probe_due(Tick now) const {
        if (now < launched_at_ || now - launched_at_ < startup_ms_) return false;
        return !probed_ || now - last_probe_ >= interval_ms_;
    }

    // Result of any GET_STATUS sent to the running service (the stop path's query counts too).
    void on_probe(Tick now, bool answered) {
        probed_ = true;
        last_probe_ = now;
        if (answered) {
            last_ok_ = now;
            failed_ = 0;
        } else {
            ++failed_;
        }
    }

    bool hung(Tick now) const {
        if (now < launched_at_ || now - launched_at_ < startup_ms_) return false;
        return failed_ >= hung_probes_ && now >= last_ok_ && now - last_ok_ >= hung_ms_;
    }

    uint32_t failed_probes() const { return failed_; }

private:
    Tick     interval_ms_;
    Tick     startup_ms_;
    Tick     hung_ms_;
    uint32_t hung_probes_;
    Tick     launched_at_ = 0;
    Tick     last_ok_     = 0;
    Tick     last_probe_  = 0;
    bool     probed_      = false;
    uint32_t failed_      = 0;
};

// Returns the number of failed checks (0 = all passed). `fail(msg)` is called per failure.
template <typename FailFn>
inline int run_self_test(FailFn fail) {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            ++bad;
            fail(what);
        }
    };

    {
        // Many wakeups in a few ms (a PnP burst) must not count as the grace period
        AbsenceGrace g(6000u);
        for (Tick t = 1000u; t < 1050u; t += 5u) g.observe(false, t);
        check(!g.should_stop(1050u, true, 0u), "burst of absent wakeups stopped the service");
        check(g.should_stop(7000u, true, 0u), "service not stopped after 6 s absent with no clients");
        check(!g.should_stop(7000u, true, 1u), "service stopped while a client was attached");
        check(!g.should_stop(60000u, true, 2u), "service stopped while clients were attached (long outage)");
        check(!g.should_stop(7000u, false, 0u), "service stopped although its client count was unknown");
        g.observe(true, 7100u);
        check(!g.should_stop(20000u, true, 0u), "present camera still counted as absent");
        g.observe(false, 20000u);
        check(!g.should_stop(25000u, true, 0u), "absence timer did not restart after the camera returned");
        check(g.should_stop(26000u, true, 0u), "second absence not honored");
    }
    {
        RestartBackoff b(1000u, 30000u, 30000u);
        b.on_launch(0u);
        b.on_unexpected_exit(500u);
        check(b.wait_remaining(500u) == 1000u, "first crash backoff != 1 s");
        b.on_launch(1500u);
        b.on_unexpected_exit(2000u);
        check(b.wait_remaining(2000u) == 2000u, "second quick crash backoff != 2 s");
        b.on_launch(4000u);
        b.on_unexpected_exit(4100u);
        check(b.wait_remaining(4100u) == 4000u, "third quick crash backoff != 4 s");
        for (int i = 0; i < 10; ++i) {
            b.on_launch(10000u);
            b.on_unexpected_exit(10001u);
        }
        check(b.wait_remaining(10001u) == 30000u, "backoff not capped at 30 s");
        b.on_launch(100000u);
        b.on_unexpected_exit(140000u); // ran 40 s: healthy
        check(b.wait_remaining(140000u) == 1000u, "backoff not reset after a healthy run");
        b.on_intentional_stop();
        check(b.wait_remaining(140000u) == 0u, "intentional stop left a restart delay");
        // A launch that fails outright backs off like a quick exit (not retried every loop pass)
        b.on_launch_failed(200000u);
        check(b.wait_remaining(200000u) == 1000u, "failed launch not delayed");
        b.on_launch_failed(201000u);
        check(b.wait_remaining(201000u) == 2000u, "repeated failed launch backoff did not grow");
        for (int i = 0; i < 10; ++i) b.on_launch_failed(210000u);
        check(b.wait_remaining(210000u) == 30000u, "failed launch backoff not capped at 30 s");
    }
    {
        LivenessWatch w(5000u, 15000u, 30000u, 3u);
        w.on_launch(0u);
        check(!w.probe_due(10000u), "probe during the start-up grace");
        check(w.probe_due(15000u), "no probe after the start-up grace");
        w.on_probe(15000u, true);
        check(!w.probe_due(17000u), "probe before the interval");
        check(w.probe_due(20000u), "no probe after the interval");
        // A busy moment (two missed answers) is not a hang
        w.on_probe(20000u, false);
        w.on_probe(25000u, false);
        check(!w.hung(25000u), "two missed probes counted as a hang");
        w.on_probe(30000u, true);
        check(!w.hung(60000u), "answering service counted as hung");
        // Many missed probes but within kHungMs (e.g. a probe burst): not hung yet
        w.on_probe(31000u, false);
        w.on_probe(32000u, false);
        w.on_probe(33000u, false);
        check(!w.hung(33000u), "hung before kHungMs without an answer");
        w.on_probe(60000u, false);
        check(w.hung(60000u), "service silent for 30 s / 4 probes not detected as hung");
        w.on_launch(70000u);
        check(!w.hung(70000u) && w.failed_probes() == 0u, "relaunch did not reset the liveness state");
        check(!w.hung(200000u), "hung without any failed probe");
    }
    return bad;
}

} // namespace lpscam::monitor_policy
