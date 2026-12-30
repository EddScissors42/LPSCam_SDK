/*
 * What the ONNX Runtime CPU threads do while they wait (LPSCAM_ORT_SPIN).
 *
 * ORT's pool threads busy-wait for more work by default, also between two video frames, which takes CPU from the game.
 *   on   ORT default: keep spinning for a while after a Run
 *   run  spin inside a Run, stop when it ends (session.force_spinning_stop)
 *   off  never spin: the threads sleep, also between the operators of one Run (session.intra_op.allow_spinning = 0)
 *
 * CPU sessions only. Used by the landmark model (onnx_backend.hpp) and the person detector (pose_detector.hpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <string>

#include "../common/ipc_win32.hpp"
#include <onnxruntime_c_api.h>

namespace lpscam {

enum class OrtSpin { On, Run, Off };

inline const char* ort_spin_name(OrtSpin s) {
    return s == OrtSpin::On ? "on" : s == OrtSpin::Run ? "run" : "off";
}

/// LPSCAM_ORT_SPIN = on | run | off, else `fallback`.
inline OrtSpin ort_spin_from_env(OrtSpin fallback) {
    wchar_t buf[16] = {};
    const DWORD n = GetEnvironmentVariableW(L"LPSCAM_ORT_SPIN", buf, 16);
    if (n == 0) return fallback;
    const std::wstring v = n < 16 ? std::wstring(buf, n) : std::wstring();
    if (v == L"on")  return OrtSpin::On;
    if (v == L"run") return OrtSpin::Run;
    if (v == L"off") return OrtSpin::Off;
    service_log("[LPSCamBody] ignoring LPSCAM_ORT_SPIN (expected on, run or off)");
    return fallback;
}

/// Applies the mode to a CPU session's options. A refused entry is logged and leaves ORT's default.
inline void apply_ort_spin(const OrtApi* ort, OrtSessionOptions* opts, OrtSpin mode, const char* who) {
    if (mode != OrtSpin::On) {
        OrtStatus* st = mode == OrtSpin::Run
            ? ort->AddSessionConfigEntry(opts, "session.force_spinning_stop", "1")
            : ort->AddSessionConfigEntry(opts, "session.intra_op.allow_spinning", "0");
        if (st) {
            service_log("%s thread spin '%s' refused: %s", who, ort_spin_name(mode), ort->GetErrorMessage(st));
            ort->ReleaseStatus(st);
            return;
        }
    }
    service_log("%s CPU thread spin: %s", who, ort_spin_name(mode));
}

} // namespace lpscam
