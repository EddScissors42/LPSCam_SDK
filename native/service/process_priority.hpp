/*
 * CPU priority of the service while a program uses the camera.
 *
 * A game keeps every core busy, and at normal priority the service then waits for its turn: with 12 busy threads the
 * bodies fell from 30 to between 15 and 26 per second, some of them 150 ms old (measured on the camera, 2026-12-30).
 * Above normal keeps the 30 per second and costs less CPU, because the threads run on the fast cores.
 *
 * Same policy as the Python sensor (sensor/cpu_scheduler.py): normal while nobody uses the camera, and always on PCs
 * with 4 threads or fewer, where the game needs them more. LPSCAM_PRIORITY=normal keeps it normal everywhere.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <string>
#include <thread>

#include "../common/ipc_win32.hpp"

namespace lpscam {

/// Whether this PC gets the raised priority. Read once.
inline bool raised_priority_allowed() {
    static const bool allowed = [] {
        wchar_t buf[16] = {};
        const DWORD n = GetEnvironmentVariableW(L"LPSCAM_PRIORITY", buf, 16);
        if (n > 0u && n < 16u && std::wstring(buf, n) == L"normal") return false;
        if (n > 0u) service_log("[LPSCamService] ignoring LPSCAM_PRIORITY (only normal is accepted)");
        return std::thread::hardware_concurrency() > 4u;
    }();
    return allowed;
}

/// Raises the process while the camera is in use and gives the priority back afterwards.
inline void set_service_in_use(bool in_use) {
    const bool raise = in_use && raised_priority_allowed();
    SetPriorityClass(GetCurrentProcess(), raise ? ABOVE_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS);

    // Windows 11 moves background programs to the efficient cores (EcoQoS). In use: never. Idle: Windows decides.
    struct PowerThrottling { ULONG version, control_mask, state_mask; } state{ 1u, in_use ? 1u : 0u, 0u };
    using FnSetProcessInformation = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
    static const auto set_information = reinterpret_cast<FnSetProcessInformation>(reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetProcessInformation")));   // Windows 8 and later
    constexpr int kProcessPowerThrottling = 4;
    if (set_information) set_information(GetCurrentProcess(), kProcessPowerThrottling, &state, sizeof(state));
}

/// USB capture: little work every 4 ms, but a late one loses a whole video frame.
inline void raise_capture_thread() { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST); }

/// Body loop: ahead of the inference threads it waits for.
inline void raise_body_thread() {
    if (raised_priority_allowed()) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
}

} // namespace lpscam
