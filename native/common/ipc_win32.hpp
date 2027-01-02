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

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <mutex>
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
    // Frame tick events (PSCam.dll waits on these; see LPSCAM_TICK_* in lpscam_ipc.h)
    std::wstring ev_video_tick_global[2];
    std::wstring ev_video_tick_local[2];
    std::wstring ev_body_tick_global[2];
    std::wstring ev_body_tick_local[2];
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
    for (int i = 0; i < 2; ++i) {
        const std::wstring idx = (i == 0) ? L"0" : L"1";
        names.ev_video_tick_global[i] = L"Global\\LPSCamVideoTick" + idx + suf;
        names.ev_video_tick_local[i]  = L"Local\\LPSCamVideoTick" + idx + suf;
        names.ev_body_tick_global[i]  = L"Global\\LPSCamBodyTick" + idx + suf;
        names.ev_body_tick_local[i]   = L"Local\\LPSCamBodyTick" + idx + suf;
    }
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
 *   - Pipe:  SYSTEM + Admins = Full, Authenticated Users = Generic Read/Write. GRGW is kept on
 *            purpose: every client DLL shipped so far (LPSCam.dll, PSCamera10.dll, PSCam.dll) opens the pipe with GENERIC_READ |
 *            GENERIC_WRITE (which includes FILE_APPEND_DATA / FILE_WRITE_EA), and a narrower ACE
 *            would deny those clients with ERROR_ACCESS_DENIED. Name squatting is blocked instead
 *            by the service itself: it claims the name with FILE_FLAG_FIRST_PIPE_INSTANCE and never
 *            leaves the name without a live instance (see the listening loop in service/main.cpp).
 *   - SHM:   SYSTEM + Admins = Full, Authenticated Users = READ_CONTROL | FILE_MAP_READ (0x00020004)
 *   - Event: SYSTEM + Admins = Full, Authenticated Users = SYNCHRONIZE | EVENT_QUERY_STATE (0x00100001)
 */
inline constexpr const wchar_t* SDDL_PIPE_RW        = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AU)";
inline constexpr const wchar_t* SDDL_SHM_READONLY   = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00020004;;;AU)";
inline constexpr const wchar_t* SDDL_EVENT_WAITONLY = L"D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00100001;;;AU)";

// Least-privilege access mask PSCam.dll uses to open the control pipe: read + write
// data + write attributes (needed by SetNamedPipeHandleState(PIPE_READMODE_MESSAGE)). It does not
// request FILE_APPEND_DATA (FILE_CREATE_PIPE_INSTANCE). Older DLLs still open with GENERIC_WRITE,
// which SDDL_PIPE_RW keeps granting for compatibility.
inline constexpr DWORD LPSCAM_PIPE_CLIENT_ACCESS = GENERIC_READ | FILE_WRITE_DATA | FILE_WRITE_ATTRIBUTES;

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
    // Split into whole seconds + remainder so the multiply never overflows int64
    // (the naive QuadPart * 1e6 overflows after ~10.7 days of uptime at the 10 MHz QPC).
    const uint64_t f = static_cast<uint64_t>(freq.QuadPart);
    const uint64_t t = static_cast<uint64_t>(now.QuadPart < 0 ? 0 : now.QuadPart);
    const uint64_t q = t / f;
    const uint64_t r = t % f;
    return q * 1000000ull + (r * 1000000ull) / f;
}

inline DWORD current_windows_session_id() {
    DWORD sid = 0;
    if (!ProcessIdToSessionId(GetCurrentProcessId(), &sid)) {
        return 0;
    }
    return sid;
}

inline void service_log(const char* fmt, ...) {
    static std::mutex log_mtx;
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    SYSTEMTIME st{};
    GetLocalTime(&st);
    char line[1200];
    std::snprintf(
        line,
        sizeof(line),
        "%04u-%02u-%02u %02u:%02u:%02u.%03u [pid=%lu sid=%lu] %s\n",
        st.wYear, st.wMonth, st.wDay,
        st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
        static_cast<unsigned long>(GetCurrentProcessId()),
        static_cast<unsigned long>(current_windows_session_id()),
        msg
    );

    std::lock_guard<std::mutex> lk(log_mtx);
    std::fputs(line, stderr);
    std::fflush(stderr);

    // Avoid polluting ProgramData during isolated namespace tests
    if (!get_ipc_namespace_suffix().empty()) {
        return;
    }
    wchar_t pd[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"ProgramData", pd, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return;

    std::wstring dir1 = std::wstring(pd, n) + L"\\LegacySensor";
    std::wstring dir2 = dir1 + L"\\Logs";
    CreateDirectoryW(dir1.c_str(), nullptr);
    CreateDirectoryW(dir2.c_str(), nullptr);
    std::wstring log_path = dir2 + L"\\lpscam_service.log";

    // A normal account may own these folders (the Sensor app creates them too): never follow a link out of them,
    // this also runs as SYSTEM
    for (const std::wstring& p : { dir1, dir2, log_path }) {
        const DWORD attrs = GetFileAttributesW(p.c_str());
        if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT)) return;
    }

    // Cap log file size at 512 KB; the previous one stays as lpscam_service.log.1
    WIN32_FILE_ATTRIBUTE_DATA fad{};
    if (GetFileAttributesExW(log_path.c_str(), GetFileExInfoStandard, &fad) &&
        (fad.nFileSizeHigh > 0 || fad.nFileSizeLow > 512u * 1024u)) {
        MoveFileExW(log_path.c_str(), (log_path + L".1").c_str(), MOVEFILE_REPLACE_EXISTING);
    }
    FILE* f = _wfopen(log_path.c_str(), L"ab");
    if (f) {
        std::fputs(line, f);
        std::fclose(f);
    }
}

} // namespace lpscam
