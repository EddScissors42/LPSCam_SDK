/*
 * What the service's environment says about ONNX Runtime: where the DLL and the models are, which device they run on and what
 * the processor threads do while they wait. Used for the landmark model (onnx_backend.hpp) and the person detector
 * (pose_detector.hpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <string>

#include "../common/ipc_win32.hpp"
#include "ort_network.hpp"

namespace lpscam {

inline bool is_file(const std::wstring& path) {
    const DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

/// An environment variable, empty when it is not set.
inline std::wstring env_text(const wchar_t* name) {
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
    return n > 0 && n < MAX_PATH ? std::wstring(buf, n) : std::wstring();
}

/// The same for one of a few words: in small letters.
inline std::wstring env_word(const wchar_t* name) {
    std::wstring word = env_text(name);
    for (wchar_t& c : word) {
        if (c >= L'A' && c <= L'Z') c = static_cast<wchar_t>(c - L'A' + L'a');
    }
    return word;
}

/// The file that `variable` names, or `file` beside the program, in a build folder or in the installed SDK. Empty = nowhere.
inline std::wstring find_ort_file(const wchar_t* variable, const std::wstring& file) {
    if (const std::wstring named = env_text(variable); !named.empty() && is_file(named)) return named;
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const std::wstring exe(buf, n), folder = exe.substr(0, exe.find_last_of(L"\\/"));
        for (const wchar_t* beside : { L"\\", L"\\..\\onnx_runtime\\" }) {
            if (const std::wstring path = folder + beside + file; is_file(path)) return path;
        }
    }
    if (const std::wstring sdk = env_text(L"LPSCAM_SDK_DIR"); !sdk.empty()) {
        if (const std::wstring path = sdk + L"\\Runtime\\" + file; is_file(path)) return path;
    }
    return {};
}

/// The processor: half of it, 2 to 4 threads, which wait as LPSCAM_ORT_SPIN says (on, run or off), else as `usual`.
inline OrtNetwork::Device ort_processor(OrtSpin usual) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    OrtNetwork::Device device{ .threads = std::clamp(static_cast<int>(si.dwNumberOfProcessors / 2u), 2, 4), .spin = usual };
    const std::wstring word = env_word(L"LPSCAM_ORT_SPIN");
    if (word == L"on")       device.spin = OrtSpin::On;
    else if (word == L"run") device.spin = OrtSpin::Run;
    else if (word == L"off") device.spin = OrtSpin::Off;
    else if (!word.empty())  service_log("[LPSCamBody] ignoring LPSCAM_ORT_SPIN (expected on, run or off)");
    return device;
}

} // namespace lpscam
