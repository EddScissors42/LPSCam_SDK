/*
 * LPSCamMonitor.exe — Native PlayStation 4 Camera Windows Service & Warm Supervisor (C++20)
 *
 * Mirrors Microsoft's KinectMonitor architecture for the PlayStation 4 Camera:
 *   - Runs as Windows Service "LPSCamMonitor" (LocalSystem, SERVICE_AUTO_START, 0% CPU idle)
 *   - Watches USB PnP arrival/removal via CM_Register_Notification (zero busy polling)
 *   - Uploads SHA-256 verified OV580 firmware.bin automatically on 05A9:0580 plug-in
 *   - Warms up and supervises LPSCamService.exe in a Job Object while PS4 Camera is connected,
 *     restarts it with backoff if it exits unexpectedly (or fails to launch, or stops answering
 *     GET_STATUS while alive: a hung service is terminated), and stops it only after the camera has
 *     been absent for a continuous grace period AND the service reports no attached clients
 *     (a connected game rides out an unplug / replug; see supervisor_policy.hpp)
 *   - Installs itself with SCM failure actions (restart on failure)
 *   - Supports --console, --install-service, --uninstall-service, --version, --self-test
 *
 * SPDX-License-Identifier: MIT
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"
#include "../common/winusb_ov580.hpp"
#include "supervisor_policy.hpp"

using namespace lpscam;

namespace {

constexpr const wchar_t* kServiceName    = L"LPSCamMonitor";
constexpr const wchar_t* kServiceDisplay = L"LPSCam PlayStation 4 Camera Monitor";
constexpr const wchar_t* kServiceDesc    = L"Monitors PlayStation 4 Camera USB connections, uploads verified OV580 firmware automatically, and supervises LPSCamService.";
constexpr const char*    kMonitorVersion = "LPSCamMonitor v0.1.0";

std::atomic<bool>     g_stop{ false };
HANDLE                g_stop_event = nullptr;
HANDLE                g_pnp_event  = nullptr;
SERVICE_STATUS_HANDLE g_svc_handle = nullptr;
SERVICE_STATUS        g_svc_status{};

// Dynamic CM_Register_Notification bindings (Windows 8+ cfgmgr32.dll)
#pragma pack(push, 1)
struct CmNotifyFilterDeviceInterface {
    DWORD cbSize;
    DWORD Flags;
    DWORD FilterType; // 0 = CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE
    DWORD Reserved;
    GUID  ClassGuid;
    // The real CM_NOTIFY_FILTER union is sized by WCHAR InstanceId[MAX_DEVICE_ID_LEN=200]
    // (400 bytes), so the whole struct is 16 + 400 = 416 bytes. cfgmgr32 rejects any other
    // cbSize with CR_INVALID_DATA, so the mirror must match exactly.
    BYTE  Padding[400 - sizeof(GUID)];
};
#pragma pack(pop)
static_assert(sizeof(CmNotifyFilterDeviceInterface) == 416,
              "CmNotifyFilterDeviceInterface must match sizeof(CM_NOTIFY_FILTER) (416 bytes)");
constexpr DWORD kCrSuccess = 0u; // CR_SUCCESS

using FnCmNotifyCb  = DWORD(CALLBACK*)(PVOID, PVOID, DWORD, PVOID, DWORD);
using FnCmRegNotify = DWORD(WINAPI*)(const CmNotifyFilterDeviceInterface*, PVOID, FnCmNotifyCb, PVOID*);
using FnCmUnreg     = DWORD(WINAPI*)(PVOID);

static DWORD CALLBACK pnp_notify_callback(PVOID, PVOID, DWORD, PVOID, DWORD) {
    if (g_pnp_event) SetEvent(g_pnp_event);
    return ERROR_SUCCESS;
}

static std::wstring get_self_exe_path() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : L"";
}

static std::wstring get_sibling_service_exe() {
    std::wstring self = get_self_exe_path();
    size_t slash = self.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return L"LPSCamService.exe";
    return self.substr(0, slash + 1) + L"LPSCamService.exe";
}

// Asks LPSCamService how many clients are attached (GET_STATUS over the control pipe).
// Returns false when the service cannot be asked (not listening, busy, hung, wrong reply).
static bool query_service_clients(const IpcNames& names, uint32_t& out_clients) {
    out_clients = 0;
    // This runs as SYSTEM: whoever answers may learn who we are, never act as us
    constexpr DWORD kFlags = FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION;
    HANDLE h = CreateFileW(names.pipe_name.c_str(), LPSCAM_PIPE_CLIENT_ACCESS, 0, nullptr, OPEN_EXISTING,
                           kFlags, nullptr);
    if (h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PIPE_BUSY &&
        WaitNamedPipeW(names.pipe_name.c_str(), 500)) {
        h = CreateFileW(names.pipe_name.c_str(), LPSCAM_PIPE_CLIENT_ACCESS, 0, nullptr, OPEN_EXISTING,
                        kFlags, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD mode = PIPE_READMODE_MESSAGE;
    SetNamedPipeHandleState(h, &mode, nullptr, nullptr);

    auto io = [&](bool is_write, void* buf, DWORD len) -> bool {
        OVERLAPPED ovl{};
        ovl.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ovl.hEvent) return false;
        DWORD xfer = 0;
        BOOL ok = is_write ? WriteFile(h, buf, len, &xfer, &ovl) : ReadFile(h, buf, len, &xfer, &ovl);
        if (!ok) {
            if (GetLastError() != ERROR_IO_PENDING) {
                CloseHandle(ovl.hEvent);
                return false;
            }
            if (WaitForSingleObject(ovl.hEvent, 2000) != WAIT_OBJECT_0) {
                CancelIoEx(h, &ovl);
                DWORD dummy = 0;
                GetOverlappedResult(h, &ovl, &dummy, TRUE);
                CloseHandle(ovl.hEvent);
                return false;
            }
            if (!GetOverlappedResult(h, &ovl, &xfer, FALSE)) {
                CloseHandle(ovl.hEvent);
                return false;
            }
        }
        CloseHandle(ovl.hEvent);
        return xfer == len;
    };

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_GET_STATUS;
    req.pid     = GetCurrentProcessId();
    LPSCamPipeResponse resp{};
    const bool ok = io(true, &req, sizeof(req)) && io(false, &resp, sizeof(resp)) &&
                    resp.magic == LPSCAM_PIPE_MAGIC && resp.version == LPSCAM_PIPE_VERSION;
    CloseHandle(h);
    if (ok) out_clients = resp.active_clients;
    return ok;
}

class ServiceSupervisor {
public:
    ServiceSupervisor() {
        job_ = CreateJobObjectW(nullptr, nullptr);
        if (job_) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
            jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
        }
        names_ = resolve_ipc_names();
        SecurityAttributesGuard sa_ev(SDDL_EVENT_WAITONLY);
        if (!names_.custom_namespace) {
            child_stop_ev_ = CreateEventW(sa_ev.get(), TRUE, FALSE, names_.ev_stop_global.c_str());
        }
        if (!child_stop_ev_) {
            child_stop_ev_ = CreateEventW(nullptr, TRUE, FALSE, names_.ev_stop_local.c_str());
        }
    }

    ~ServiceSupervisor() {
        stop_service();
        if (child_stop_ev_) CloseHandle(child_stop_ev_);
        if (job_) CloseHandle(job_);
    }

    const IpcNames& names() const { return names_; }

    // Live child process handle (for WaitForMultipleObjects), or nullptr.
    HANDLE process_handle() const { return proc_; }

    // Reaps an exited child. Returns true if it exited on its own (crash / unexpected exit).
    bool reap_if_exited() {
        if (!proc_) return false;
        DWORD ec = 0;
        if (GetExitCodeProcess(proc_, &ec) && ec == STILL_ACTIVE) return false;
        service_log("[LPSCamMonitor] LPSCamService exited unexpectedly (exit=0x%08lX, ran %llu ms).",
                    static_cast<unsigned long>(ec),
                    static_cast<unsigned long long>(GetTickCount64() - launched_at_));
        CloseHandle(proc_);
        proc_ = nullptr;
        return true;
    }

    bool launch() {
        if (proc_) return true;

        std::wstring exe = get_sibling_service_exe();
        if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
            service_log("[LPSCamMonitor] LPSCamService.exe not found next to the monitor (err=%lu).", GetLastError());
            return false;
        }

        if (child_stop_ev_) ResetEvent(child_stop_ev_);

        std::wstring cmd = L"\"" + exe + L"\" --managed";
        std::vector<wchar_t> cmd_mut(cmd.begin(), cmd.end());
        cmd_mut.push_back(L'\0');

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};

        BOOL ok = CreateProcessW(
            exe.c_str(),
            cmd_mut.data(),
            nullptr,
            nullptr,
            FALSE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED,
            nullptr,
            nullptr,
            &si,
            &pi
        );
        if (!ok) {
            service_log("[LPSCamMonitor] CreateProcess(LPSCamService) failed (err=%lu).", GetLastError());
            return false;
        }

        if (job_ && !AssignProcessToJobObject(job_, pi.hProcess)) {
            service_log("[LPSCamMonitor] AssignProcessToJobObject failed (err=%lu).", GetLastError());
        }
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        proc_ = pi.hProcess;
        launched_at_ = GetTickCount64();
        service_log("[LPSCamMonitor] LPSCamService started (pid=%lu).", static_cast<unsigned long>(pi.dwProcessId));
        return true;
    }

    void stop_service() {
        if (!proc_) return;
        if (child_stop_ev_) SetEvent(child_stop_ev_);
        if (WaitForSingleObject(proc_, 2500) != WAIT_OBJECT_0) {
            TerminateProcess(proc_, 0);
            WaitForSingleObject(proc_, 1000);
        }
        CloseHandle(proc_);
        proc_ = nullptr;
    }

private:
    HANDLE    job_           = nullptr;
    HANDLE    proc_          = nullptr;
    HANDLE    child_stop_ev_ = nullptr;
    ULONGLONG launched_at_   = 0;
    IpcNames  names_;
};

static void run_monitor_loop() {
    using namespace lpscam::monitor_policy;
    g_pnp_event = CreateEventW(nullptr, FALSE, TRUE, nullptr); // Signaled initially for cold-boot scan
    ServiceSupervisor supervisor;

    // Register kernel PnP notification callbacks (zero polling when idle)
    HMODULE h_cm = LoadLibraryW(L"cfgmgr32.dll");
    PVOID reg_usb = nullptr;
    PVOID reg_ps4 = nullptr;
    FnCmUnreg pUnreg = nullptr;
    if (h_cm) {
        auto pReg = reinterpret_cast<FnCmRegNotify>(GetProcAddress(h_cm, "CM_Register_Notification"));
        pUnreg    = reinterpret_cast<FnCmUnreg>(GetProcAddress(h_cm, "CM_Unregister_Notification"));
        if (pReg && pUnreg) {
            CmNotifyFilterDeviceInterface f1{};
            f1.cbSize     = sizeof(f1);
            f1.FilterType = 0u; // CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE
            f1.ClassGuid  = GUID_DEVINTERFACE_USB_DEV;
            DWORD cr_usb = pReg(&f1, nullptr, pnp_notify_callback, &reg_usb);
            if (cr_usb != kCrSuccess) {
                reg_usb = nullptr;
                service_log("[LPSCamMonitor] CM_Register_Notification(USB) failed (cr=0x%lX); falling back to 3 s polling.",
                            static_cast<unsigned long>(cr_usb));
            }

            CmNotifyFilterDeviceInterface f2{};
            f2.cbSize     = sizeof(f2);
            f2.FilterType = 0u;
            f2.ClassGuid  = GUID_PS4_WINUSB;
            DWORD cr_ps4 = pReg(&f2, nullptr, pnp_notify_callback, &reg_ps4);
            if (cr_ps4 != kCrSuccess) {
                reg_ps4 = nullptr;
                service_log("[LPSCamMonitor] CM_Register_Notification(PS4 WinUSB) failed (cr=0x%lX); falling back to 3 s polling.",
                            static_cast<unsigned long>(cr_ps4));
            }
        }
    }

    AbsenceGrace   absence;
    RestartBackoff backoff;
    LivenessWatch  liveness;
    // True from the first streaming-mode sighting until the monitor itself decides to stop the
    // service. While true, an exited service is restarted (with backoff) whether or not the
    // camera is currently present, so readers left attached to the shared memory get a writer
    // back (LPSCamService resumes capture for them, see its restart recovery).
    bool want_service = false;
    std::string last_fw_failure;      // logged once, not on every retry
    Tick fw_retry_at = 0;
    uint32_t fw_failures = 0;

    while (!g_stop.load()) {
        DWORD timeout_ms = 3000u;
        const Tick now0 = GetTickCount64();
        const Tick wait_left = backoff.wait_remaining(now0);
        if (want_service && !supervisor.process_handle() && wait_left > 0u) {
            timeout_ms = static_cast<DWORD>((std::min)(wait_left, static_cast<Tick>(3000u)));
        }
        HANDLE waits[3] = { g_stop_event, g_pnp_event, supervisor.process_handle() };
        const DWORD n_waits = waits[2] ? 3u : 2u;
        DWORD wr = WaitForMultipleObjects(n_waits, waits, FALSE, timeout_ms);
        if (wr == WAIT_OBJECT_0 || g_stop.load()) break;

        const Tick now = GetTickCount64();
        if (supervisor.reap_if_exited()) {
            backoff.on_unexpected_exit(now);
            service_log("[LPSCamMonitor] Restarting LPSCamService in %llu ms (consecutive quick exits: %u).",
                        static_cast<unsigned long long>(backoff.wait_remaining(now)), backoff.failures());
        }

        // 1. If PS4 Camera is connected in bootloader (0580), upload verified firmware immediately
        auto boot_devs = find_ps4_winusb_paths(true, false);
        if (wr == WAIT_OBJECT_0 + 1u || boot_devs.empty()) fw_retry_at = 0;   // something was plugged in: try at once
        if (boot_devs.empty()) {
            fw_failures = 0;
            last_fw_failure.clear();
        } else if (now >= fw_retry_at) {
            const char* why = "";
            if (upload_firmware_to_bootloader_once(5500u, &why)) {
                service_log("[LPSCamMonitor] Bootloader camera found; firmware upload done.");
                fw_failures = 0;
                last_fw_failure.clear();
            } else {
                if (last_fw_failure != why) service_log("[LPSCamMonitor] Camera firmware not loaded: %s. Retrying.", why);
                last_fw_failure = why;
                fw_failures = (std::min)(fw_failures + 1u, 4u);
                fw_retry_at = GetTickCount64() + (std::min)(static_cast<Tick>(30000u), static_cast<Tick>(3000u) << (fw_failures - 1u));
            }
        }

        // 2. Streaming mode (058B/058A) present: keep LPSCamService warm
        auto stream_devs = find_ps4_winusb_paths(false, true);
        absence.observe(!boot_devs.empty() || !stream_devs.empty(), now);
        if (!stream_devs.empty()) want_service = true;

        if (want_service && !supervisor.process_handle() && backoff.wait_remaining(now) == 0u) {
            if (supervisor.launch()) {
                backoff.on_launch(now);
                liveness.on_launch(now);
            } else {
                backoff.on_launch_failed(now);
                service_log("[LPSCamMonitor] LPSCamService launch failed; retrying in %llu ms (consecutive failures: %u).",
                            static_cast<unsigned long long>(backoff.wait_remaining(now)), backoff.failures());
            }
        }

        // Liveness: a service that is alive but no longer answers GET_STATUS (deadlock) is
        // terminated and restarted through the backoff, whether or not the camera is present.
        if (supervisor.process_handle() && liveness.probe_due(now)) {
            uint32_t ignored = 0;
            liveness.on_probe(now, query_service_clients(supervisor.names(), ignored));
            if (liveness.hung(now)) {
                service_log("[LPSCamMonitor] LPSCamService has not answered GET_STATUS for %u probes; restarting it.",
                            liveness.failed_probes());
                supervisor.stop_service();
                backoff.on_unexpected_exit(now);
            }
        }

        // 3. Camera gone: stop only after a continuous, time-based grace AND with no client
        //    attached. While a game holds a session the service keeps retrying the capture open,
        //    so a replug resumes on the same shared-memory channels.
        if (absence.absent() && supervisor.process_handle() && absence.absent_for(now) >= kAbsentGraceMs) {
            uint32_t clients = 0;
            const bool known = query_service_clients(supervisor.names(), clients);
            liveness.on_probe(now, known);
            if (absence.should_stop(now, known, clients)) {
                service_log("[LPSCamMonitor] Camera absent for %llu ms and no clients; stopping LPSCamService.",
                            static_cast<unsigned long long>(absence.absent_for(now)));
                supervisor.stop_service();
                backoff.on_intentional_stop();
                want_service = false;
            }
        }
    }

    supervisor.stop_service();

    if (pUnreg) {
        if (reg_usb) pUnreg(reg_usb);
        if (reg_ps4) pUnreg(reg_ps4);
    }
    if (h_cm) FreeLibrary(h_cm);
    if (g_pnp_event) {
        CloseHandle(g_pnp_event);
        g_pnp_event = nullptr;
    }
}

static void report_scm_status(DWORD state, DWORD win32_exit = NO_ERROR, DWORD wait_hint = 0) {
    if (!g_svc_handle) return;
    static DWORD checkpoint = 1;
    g_svc_status.dwServiceType      = SERVICE_WIN32_OWN_PROCESS;
    g_svc_status.dwCurrentState     = state;
    g_svc_status.dwWin32ExitCode    = win32_exit;
    g_svc_status.dwWaitHint         = wait_hint;
    g_svc_status.dwControlsAccepted = (state == SERVICE_RUNNING)
        ? (SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN)
        : 0u;
    g_svc_status.dwCheckPoint = (state == SERVICE_RUNNING || state == SERVICE_STOPPED) ? 0u : checkpoint++;
    SetServiceStatus(g_svc_handle, &g_svc_status);
}

static DWORD WINAPI service_ctrl_handler(DWORD ctrl, DWORD, LPVOID, LPVOID) {
    switch (ctrl) {
        case SERVICE_CONTROL_STOP:
        case SERVICE_CONTROL_SHUTDOWN:
            report_scm_status(SERVICE_STOP_PENDING, NO_ERROR, 3000);
            g_stop.store(true);
            if (g_stop_event) SetEvent(g_stop_event);
            return NO_ERROR;
        case SERVICE_CONTROL_INTERROGATE:
            return NO_ERROR;
        default:
            return ERROR_CALL_NOT_IMPLEMENTED;
    }
}

static void WINAPI service_main(DWORD, LPWSTR*) {
    g_svc_handle = RegisterServiceCtrlHandlerExW(kServiceName, service_ctrl_handler, nullptr);
    if (!g_svc_handle) return;

    report_scm_status(SERVICE_START_PENDING, NO_ERROR, 3000);
    g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!g_stop_event) {
        report_scm_status(SERVICE_STOPPED, GetLastError());
        return;
    }

    report_scm_status(SERVICE_RUNNING);
    run_monitor_loop();

    CloseHandle(g_stop_event);
    g_stop_event = nullptr;
    report_scm_status(SERVICE_STOPPED);
}

/// Stops the service and waits until its process is gone (its files can be replaced then).
static bool stop_service_and_wait(SC_HANDLE h_svc, DWORD timeout_ms = 20000u) {
    SERVICE_STATUS_PROCESS sp{};
    DWORD need = 0;
    HANDLE h_proc = nullptr;
    if (QueryServiceStatusEx(h_svc, SC_STATUS_PROCESS_INFO, reinterpret_cast<LPBYTE>(&sp), sizeof(sp), &need) && sp.dwProcessId) {
        h_proc = OpenProcess(SYNCHRONIZE, FALSE, sp.dwProcessId);
    }
    SERVICE_STATUS st{};
    ControlService(h_svc, SERVICE_CONTROL_STOP, &st);
    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    bool stopped = false;
    do {
        stopped = QueryServiceStatus(h_svc, &st) && st.dwCurrentState == SERVICE_STOPPED;
        if (!stopped) Sleep(100);
    } while (!stopped && GetTickCount64() < deadline);
    if (h_proc) {
        WaitForSingleObject(h_proc, 3000u);
        CloseHandle(h_proc);
    }
    return stopped;
}

/// Setup, before it replaces the files: 0 = stopped, 3 = not installed, 1 = it did not stop.
static int stop_windows_service() {
    SC_HANDLE h_scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!h_scm) return 1;
    SC_HANDLE h_svc = OpenServiceW(h_scm, kServiceName, SERVICE_STOP | SERVICE_QUERY_STATUS);
    int rc = 1;
    if (!h_svc) {
        rc = GetLastError() == ERROR_SERVICE_DOES_NOT_EXIST ? 3 : 1;
    } else {
        rc = stop_service_and_wait(h_svc) ? 0 : 1;
        CloseServiceHandle(h_svc);
    }
    CloseServiceHandle(h_scm);
    std::printf(rc == 0 ? "[OK] Service LPSCamMonitor stopped.\n" : rc == 3 ? "Service LPSCamMonitor is not installed.\n"
                                                                          : "Service LPSCamMonitor could not be stopped.\n");
    return rc;
}

static int install_windows_service() {
    SC_HANDLE h_scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CREATE_SERVICE);
    if (!h_scm) {
        std::fprintf(stderr, "[LPSCamMonitor] OpenSCManager failed (err=%lu). Run as Administrator.\n", GetLastError());
        return 1;
    }

    std::wstring exe = L"\"" + get_self_exe_path() + L"\"";
    SC_HANDLE h_svc = nullptr;
    // A service deleted while another program holds a handle to it (Services window, Task Manager) goes away only when
    // that program lets go: wait for it instead of reporting an install that is about to disappear.
    for (int attempt = 0; attempt < 20; ++attempt) {
        if (attempt > 0) Sleep(500);
        h_svc = OpenServiceW(h_scm, kServiceName, SERVICE_ALL_ACCESS);
        if (h_svc) {
            if (ChangeServiceConfigW(h_svc, SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START, SERVICE_ERROR_NORMAL,
                                     exe.c_str(), nullptr, nullptr, nullptr, nullptr, nullptr, kServiceDisplay)) break;
            const DWORD err = GetLastError();
            CloseServiceHandle(h_svc);
            h_svc = nullptr;
            SetLastError(err);
            if (err == ERROR_SERVICE_MARKED_FOR_DELETE) continue;
            break;
        }
        h_svc = CreateServiceW(
            h_scm,
            kServiceName,
            kServiceDisplay,
            SERVICE_ALL_ACCESS,
            SERVICE_WIN32_OWN_PROCESS,
            SERVICE_AUTO_START,
            SERVICE_ERROR_NORMAL,
            exe.c_str(),
            nullptr, nullptr, nullptr, nullptr, nullptr
        );
        if (h_svc || GetLastError() != ERROR_SERVICE_MARKED_FOR_DELETE) break;
    }

    if (!h_svc) {
        std::fprintf(stderr, "[LPSCamMonitor] The service could not be registered (err=%lu).\n", GetLastError());
        CloseServiceHandle(h_scm);
        return 2;
    }

    SERVICE_DESCRIPTIONW desc{};
    desc.lpDescription = const_cast<LPWSTR>(kServiceDesc);
    ChangeServiceConfig2W(h_svc, SERVICE_CONFIG_DESCRIPTION, &desc);

    // Recovery: restart the monitor 5 s after every failure, without limit (the SCM repeats the
    // last action for each failure after the third, so the one-day reset changes nothing). Its job
    // object kills LPSCamService when the monitor dies, so without this a single monitor crash
    // would leave every game with NO_SERVICE until a reboot.
    SC_ACTION actions[3] = {
        { SC_ACTION_RESTART, 5000u },
        { SC_ACTION_RESTART, 5000u },
        { SC_ACTION_RESTART, 5000u },
    };
    SERVICE_FAILURE_ACTIONSW fa{};
    fa.dwResetPeriod = 86400u;
    fa.cActions      = 3u;
    fa.lpsaActions   = actions;
    if (!ChangeServiceConfig2W(h_svc, SERVICE_CONFIG_FAILURE_ACTIONS, &fa)) {
        std::fprintf(stderr, "[LPSCamMonitor] Setting failure actions failed (err=%lu).\n", GetLastError());
    }
    // Also apply them when the service stops with a non-zero exit code (not only on a crash)
    SERVICE_FAILURE_ACTIONS_FLAG fa_flag{};
    fa_flag.fFailureActionsOnNonCrashFailures = TRUE;
    ChangeServiceConfig2W(h_svc, SERVICE_CONFIG_FAILURE_ACTIONS_FLAG, &fa_flag);

    const bool started = StartServiceW(h_svc, 0, nullptr) || GetLastError() == ERROR_SERVICE_ALREADY_RUNNING;
    const DWORD start_err = started ? 0u : GetLastError();
    CloseServiceHandle(h_svc);
    CloseServiceHandle(h_scm);
    if (!started) {
        std::fprintf(stderr, "[LPSCamMonitor] The service is installed but did not start (err=%lu).\n", start_err);
        return 3;
    }
    std::printf("[OK] Service LPSCamMonitor installed and started.\n");
    return 0;
}

static int uninstall_windows_service() {
    SC_HANDLE h_scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
    if (!h_scm) return 1;

    SC_HANDLE h_svc = OpenServiceW(h_scm, kServiceName, SERVICE_STOP | SERVICE_QUERY_STATUS | DELETE);
    if (!h_svc) {
        CloseServiceHandle(h_scm);
        return 0; // Already removed
    }

    stop_service_and_wait(h_svc);
    DeleteService(h_svc);
    CloseServiceHandle(h_svc);
    CloseServiceHandle(h_scm);
    std::printf("[OK] Service LPSCamMonitor stopped and removed.\n");
    return 0;
}

static BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop.store(true);
        if (g_stop_event) SetEvent(g_stop_event);
        return TRUE;
    }
    return FALSE;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    bool console_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::wstring arg(argv[i]);
        if (arg == L"--version") {
            std::printf("%s\n", kMonitorVersion);
            return 0;
        } else if (arg == L"--install-service") {
            return install_windows_service();
        } else if (arg == L"--uninstall-service") {
            return uninstall_windows_service();
        } else if (arg == L"--stop-service") {
            return stop_windows_service();
        } else if (arg == L"--self-test") {
            const int bad = lpscam::monitor_policy::run_self_test(
                [](const char* what) { std::printf("[FAIL] %s\n", what); });
            if (bad == 0) {
                std::printf("[OK] supervisor policy self-test passed\n");
            } else {
                std::printf("%d check(s) failed\n", bad);
            }
            return bad == 0 ? 0 : 1;
        } else if (arg == L"--console") {
            console_mode = true;
        }
    }

    if (console_mode) {
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
        std::printf("[LPSCamMonitor] Running in console mode (Ctrl+C to stop)...\n");
        run_monitor_loop();
        CloseHandle(g_stop_event);
        return 0;
    }

    SERVICE_TABLE_ENTRYW table[] = {
        { const_cast<LPWSTR>(kServiceName), service_main },
        { nullptr, nullptr }
    };
    if (!StartServiceCtrlDispatcherW(table)) {
        if (GetLastError() == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT) {
            std::printf("%s — run with --console, --install-service, or --uninstall-service.\n", kMonitorVersion);
        }
        return 1;
    }
    return 0;
}
