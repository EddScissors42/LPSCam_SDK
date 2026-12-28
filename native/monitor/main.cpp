/*
 * LPSCamMonitor.exe — Native PlayStation 4 Camera Windows Service & Warm Supervisor (C++20)
 *
 * Mirrors Microsoft's KinectMonitor architecture for the PlayStation 4 Camera:
 *   - Runs as Windows Service "LPSCamMonitor" (LocalSystem, SERVICE_AUTO_START, 0% CPU idle)
 *   - Watches USB PnP arrival/removal via CM_Register_Notification (zero busy polling)
 *   - Uploads SHA-256 verified OV580 firmware.bin automatically on 05A9:0580 plug-in
 *   - Warms up and supervises LPSCamService.exe in a Job Object while PS4 Camera is connected,
 *     and gracefully stops LPSCamService.exe when the camera is unplugged
 *   - Supports --console, --install-service, --uninstall-service, --version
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

#include "../common/ipc_win32.hpp"
#include "../common/winusb_ov580.hpp"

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

    bool is_running() {
        if (!proc_) return false;
        DWORD ec = 0;
        if (!GetExitCodeProcess(proc_, &ec) || ec != STILL_ACTIVE) {
            CloseHandle(proc_);
            proc_ = nullptr;
            return false;
        }
        return true;
    }

    void ensure_running() {
        if (is_running()) return;

        std::wstring exe = get_sibling_service_exe();
        if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) return;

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
        if (!ok) return;

        if (job_) {
            AssignProcessToJobObject(job_, pi.hProcess);
        }
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        proc_ = pi.hProcess;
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
    HANDLE   job_           = nullptr;
    HANDLE   proc_          = nullptr;
    HANDLE   child_stop_ev_ = nullptr;
    IpcNames names_;
};

static void run_monitor_loop() {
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

    int absent_ticks = 0;

    while (!g_stop.load()) {
        HANDLE waits[2] = { g_stop_event, g_pnp_event };
        DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 3000);
        if (wr == WAIT_OBJECT_0 || g_stop.load()) break;

        // 1. If PS4 Camera is connected in bootloader (0580), upload verified firmware immediately
        auto boot_devs = find_ps4_winusb_paths(true, false);
        if (!boot_devs.empty()) {
            absent_ticks = 0;
            upload_firmware_to_bootloader_once(5500u);
        }

        // 2. If PS4 Camera is present in streaming mode (058B/058A), keep LPSCamService warm
        auto stream_devs = find_ps4_winusb_paths(false, true);
        if (!stream_devs.empty()) {
            absent_ticks = 0;
            supervisor.ensure_running();
        } else if (boot_devs.empty()) {
            // Debounce disconnect (2 checks ~3-6s) so 0580->058B re-enumeration doesn't flap service
            if (++absent_ticks >= 2 && supervisor.is_running()) {
                supervisor.stop_service();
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

static int install_windows_service() {
    SC_HANDLE h_scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CREATE_SERVICE);
    if (!h_scm) {
        std::fprintf(stderr, "[LPSCamMonitor] OpenSCManager failed (err=%lu). Run as Administrator.\n", GetLastError());
        return 1;
    }

    std::wstring exe = L"\"" + get_self_exe_path() + L"\"";
    SC_HANDLE h_svc = OpenServiceW(h_scm, kServiceName, SERVICE_ALL_ACCESS);
    if (h_svc) {
        ChangeServiceConfigW(
            h_svc, SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START, SERVICE_ERROR_NORMAL,
            exe.c_str(), nullptr, nullptr, nullptr, nullptr, nullptr, kServiceDisplay
        );
    } else {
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
    }

    if (!h_svc) {
        std::fprintf(stderr, "[LPSCamMonitor] CreateService failed (err=%lu).\n", GetLastError());
        CloseServiceHandle(h_scm);
        return 2;
    }

    SERVICE_DESCRIPTIONW desc{};
    desc.lpDescription = const_cast<LPWSTR>(kServiceDesc);
    ChangeServiceConfig2W(h_svc, SERVICE_CONFIG_DESCRIPTION, &desc);

    StartServiceW(h_svc, 0, nullptr);
    CloseServiceHandle(h_svc);
    CloseServiceHandle(h_scm);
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

    SERVICE_STATUS st{};
    ControlService(h_svc, SERVICE_CONTROL_STOP, &st);
    for (int i = 0; i < 20; ++i) {
        if (QueryServiceStatus(h_svc, &st) && st.dwCurrentState == SERVICE_STOPPED) break;
        Sleep(150);
    }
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
