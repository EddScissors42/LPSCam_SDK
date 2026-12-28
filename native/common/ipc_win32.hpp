/*
 * LPSCam SDK — Shared Win32 IPC & Security Descriptor Utilities
 *
 * Handles:
 *   - Namespace isolation via LPSCAM_IPC_NAMESPACE (for non-admin tests / parallel runs)
 *   - SDDL security descriptors for LocalSystem Service <-> Standard User IPC
 *   - Monotonic microsecond timestamps via QueryPerformanceCounter
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <sddl.h>

#include <cstdint>
#include <string>

namespace lpscam {

struct IpcNames {
    std::wstring pipe_name;
    std::wstring shm_video_global;
    std::wstring shm_video_local;
    std::wstring ev_video_global;
    std::wstring ev_video_local;
    std::wstring shm_body_global;
    std::wstring shm_body_local;
    std::wstring ev_body_global;
    std::wstring ev_body_local;
    std::wstring ev_stop_global;
    std::wstring ev_stop_local;
    bool custom_namespace = false;
};

inline std::wstring get_ipc_namespace_suffix() {
    wchar_t buf[128] = {};
    DWORD n = GetEnvironmentVariableW(L"LPSCAM_IPC_NAMESPACE", buf, 128);
    if (n == 0 || n >= 128) {
        return L"";
    }
    std::wstring out;
    out.reserve(n + 1);
    out.push_back(L'_');
    for (DWORD i = 0; i < n; ++i) {
        wchar_t c = buf[i];
        if ((c >= L'a' && c <= L'z') || (c >= L'A' && c <= L'Z') ||
            (c >= L'0' && c <= L'9') || c == L'_' || c == L'-') {
            out.push_back(c);
        }
    }
    return out.size() > 1 ? out : L"";
}

inline IpcNames resolve_ipc_names() {
    IpcNames names;
    std::wstring suf = get_ipc_namespace_suffix();
    names.custom_namespace = !suf.empty();
    names.pipe_name        = L"\\\\.\\pipe\\LPSCamControl" + suf;
    names.shm_video_global = L"Global\\LPSCamVideo" + suf;
    names.shm_video_local  = L"Local\\LPSCamVideo" + suf;
    names.ev_video_global  = L"Global\\LPSCamVideoReady" + suf;
    names.ev_video_local   = L"Local\\LPSCamVideoReady" + suf;
    names.shm_body_global  = L"Global\\LPSCamBody" + suf;
    names.shm_body_local   = L"Local\\LPSCamBody" + suf;
    names.ev_body_global   = L"Global\\LPSCamBodyReady" + suf;
    names.ev_body_local    = L"Local\\LPSCamBodyReady" + suf;
    names.ev_stop_global   = L"Global\\LPSCamServiceStop" + suf;
    names.ev_stop_local    = L"Local\\LPSCamServiceStop" + suf;
    return names;
}

class SecurityAttributesGuard {
public:
    explicit SecurityAttributesGuard(const wchar_t* sddl) {
        sa_.nLength = sizeof(SECURITY_ATTRIBUTES);
        sa_.bInheritHandle = FALSE;
        sa_.lpSecurityDescriptor = nullptr;
        if (sddl && ConvertStringSecurityDescriptorToSecurityDescriptorW(
                        sddl, SDDL_REVISION_1, &sd_, nullptr)) {
            sa_.lpSecurityDescriptor = sd_;
            valid_ = true;
        }
    }

    ~SecurityAttributesGuard() {
        if (sd_) {
            LocalFree(sd_);
            sd_ = nullptr;
        }
    }

    SecurityAttributesGuard(const SecurityAttributesGuard&) = delete;
    SecurityAttributesGuard& operator=(const SecurityAttributesGuard&) = delete;

    LPSECURITY_ATTRIBUTES get() { return valid_ ? &sa_ : nullptr; }

private:
    PSECURITY_DESCRIPTOR sd_ = nullptr;
    SECURITY_ATTRIBUTES sa_{};
    bool valid_ = false;
};

/*
 * Least-privilege SDDL strings for Session 0 (LocalSystem) -> Session N (Authenticated Users):
 *   - Pipe:  SYSTEM + Admins = Full, Authenticated Users = Generic Read/Write
 *   - SHM:   SYSTEM + Admins = Full, Authenticated Users = READ_CONTROL | FILE_MAP_READ (0x00020004)
 *   - Event: SYSTEM + Admins = Full, Authenticated Users = SYNCHRONIZE | EVENT_QUERY_STATE (0x00100001)
 */
inline constexpr const wchar_t* SDDL_PIPE_RW        = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AU)";
inline constexpr const wchar_t* SDDL_SHM_READONLY   = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00020004;;;AU)";
inline constexpr const wchar_t* SDDL_EVENT_WAITONLY = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00100001;;;AU)";

inline uint64_t monotonic_us() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (freq.QuadPart <= 0) {
        return 0;
    }
    return static_cast<uint64_t>((now.QuadPart * 1000000LL) / freq.QuadPart);
}

} // namespace lpscam
