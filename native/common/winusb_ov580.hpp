/*
 * LPSCam SDK — Native OV580 WinUSB Bindings, PnP Discovery & SHA-256 Firmware Loader
 *
 * Dynamically loads winusb.dll, setupapi.dll, cfgmgr32.dll, and bcrypt.dll so it
 * compiles cleanly with zero MSVC SDK coupling under ziglang (x86_64-windows-gnu).
 * Shared by both LPSCamMonitor.exe (PnP + auto-firmware) and LPSCamService.exe (capture).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace lpscam {

inline constexpr uint16_t VID_OMNIVISION    = 0x05A9;
inline constexpr uint16_t PID_BOOTLOADER    = 0x0580;
inline constexpr uint16_t PID_STREAM_LEGACY = 0x058A;
inline constexpr uint16_t PID_STREAM_FINAL  = 0x058B;

inline constexpr uint32_t FIRMWARE_SIZE = 68032u;
inline constexpr const char* FIRMWARE_SHA256_HEX =
    "09513d1068b9b5e23b09e03bca5640ed4d01830b034b9802395006b14a927b01";

inline constexpr uint32_t FW_CHUNK_SIZE        = 512u;
inline constexpr uint8_t  FW_REQ_TYPE_OUT      = 0x40u;
inline constexpr uint8_t  FW_REQ_UPLOAD        = 0x00u;
inline constexpr uint16_t FW_BASE_INDEX        = 0x0014u;
inline constexpr uint16_t FW_REBOOT_VALUE      = 0x2200u;
inline constexpr uint16_t FW_REBOOT_INDEX      = 0x8018u;
inline constexpr uint8_t  FW_REBOOT_BYTE       = 0x5Bu;

inline constexpr uint8_t  ISO_ENDPOINT_IN            = 0x81u;
inline constexpr uint32_t ISO_MAX_PAYLOAD_SIZE       = 49152u;
inline constexpr uint32_t ISO_PACKETS_PER_TRANSFER   = 32u;
inline constexpr uint32_t ISO_NUM_TRANSFERS          = 8u;

inline constexpr uint8_t  OV580_REQ_SET_REGISTER = 0xA4u;
inline constexpr uint8_t  OV580_SUBADDR          = 0xFFu;
inline constexpr uint8_t  OV580_WRITE_MODE       = 0x03u;
inline constexpr uint16_t OV580_LED_REG          = 0x2706u;

inline constexpr uint8_t  UVC_SET_CUR      = 0x01u;
inline constexpr uint8_t  UVC_GET_CUR      = 0x81u;
inline constexpr uint16_t VS_PROBE_CONTROL = 0x0100u;
inline constexpr uint16_t VS_COMMIT_CONTROL= 0x0200u;

inline constexpr uint8_t  CT_AE_MODE_CONTROL                  = 0x02u;
inline constexpr uint8_t  CT_AE_PRIORITY_CONTROL              = 0x03u;
inline constexpr uint8_t  AE_MODE_AUTO                        = 0x02u;
inline constexpr uint8_t  AE_PRIORITY_CONSTANT_FPS            = 0x00u;
inline constexpr uint8_t  PU_POWER_LINE_FREQUENCY_CONTROL     = 0x05u;
inline constexpr uint8_t  PU_WHITE_BALANCE_TEMP_AUTO_CONTROL  = 0x0Bu;

inline constexpr uint32_t ROW_LEFT_EYE_OFFSET = 96u;
inline constexpr uint32_t PIPE_TRANSFER_TIMEOUT_POLICY = 0x03u;

struct IspGeometry {
    uint8_t  frame_index;
    uint32_t interval_100ns;
    uint32_t row_px;
    uint32_t rows;
    uint32_t eye_w;
    uint32_t eye_h;
    uint32_t fps;

    constexpr uint32_t row_bytes()   const { return row_px * 2u; }
    constexpr uint32_t band_bytes()  const { return eye_w * 2u; }
    constexpr uint32_t left_off()    const { return ROW_LEFT_EYE_OFFSET; }
    constexpr uint32_t right_off()   const { return ROW_LEFT_EYE_OFFSET + band_bytes(); }
    constexpr uint32_t frame_bytes() const { return row_bytes() * rows; }
};

inline constexpr IspGeometry ISP_GEOMETRIES[] = {
    { 1, 166666, 3448, 808, 1280, 800,  60 },
    { 1, 333333, 3448, 808, 1280, 800,  30 },
    { 1, 666666, 3448, 808, 1280, 800,  15 },
    { 2,  83333, 1748, 408,  640, 400, 120 },
    { 2, 166666, 1748, 408,  640, 400,  60 },
    { 2, 333333, 1748, 408,  640, 400,  30 },
    { 3,  41666,  898, 200,  320, 192, 240 },
    { 3,  83333,  898, 200,  320, 192, 120 },
    { 3, 166666,  898, 200,  320, 192,  60 },
};

inline IspGeometry find_isp_geometry(uint32_t w, uint32_t h, uint32_t fps) {
    if (w == 0) w = 1280;
    if (h == 0) h = 800;
    if (fps == 0) fps = 60;
    if (w == 640 && h == 480) h = 400;

    for (const auto& g : ISP_GEOMETRIES) {
        if (g.eye_w == w && g.eye_h == h && g.fps == fps) return g;
    }
    const IspGeometry* best = nullptr;
    uint32_t best_diff = 0xFFFFFFFFu;
    for (const auto& g : ISP_GEOMETRIES) {
        if (g.eye_w == w && g.eye_h == h) {
            uint32_t d = (g.fps > fps) ? (g.fps - fps) : (fps - g.fps);
            if (d < best_diff) {
                best_diff = d;
                best = &g;
            }
        }
    }
    return best ? *best : ISP_GEOMETRIES[0];
}

// ============================================================================
// Exact WinUSB & SetupAPI Binary Structs
// ============================================================================
#pragma pack(push, 1)
struct WinUsbSetupPacket {
    uint8_t  RequestType;
    uint8_t  Request;
    uint16_t Value;
    uint16_t Index;
    uint16_t Length;
};
#pragma pack(pop)

struct WinUsbPipeInfoEx {
    uint32_t PipeType;
    uint8_t  PipeId;
    uint16_t MaximumPacketSize;
    uint8_t  Interval;
    uint32_t MaximumBytesPerInterval;
};

struct UsbdIsoPacketDescriptor {
    ULONG Offset;
    ULONG Length;
    ULONG Status;
};

struct SpDeviceInterfaceData {
    DWORD     cbSize;
    GUID      InterfaceClassGuid;
    DWORD     Flags;
    ULONG_PTR Reserved;
};

// GUIDs: {B8F4A2C0-5D31-4E76-9A1B-6C0E3F8D2A47} (Legacy PS4 WinUSB) & USB Device Interface
inline constexpr GUID GUID_PS4_WINUSB = {
    0xB8F4A2C0u, 0x5D31u, 0x4E76u, { 0x9Au, 0x1Bu, 0x6Cu, 0x0Eu, 0x3Fu, 0x8Du, 0x2Au, 0x47u }
};
inline constexpr GUID GUID_DEVINTERFACE_USB_DEV = {
    0xA5DCBF10u, 0x6530u, 0x11D2u, { 0x90u, 0x1Fu, 0x00u, 0xC0u, 0x4Fu, 0xB9u, 0x51u, 0xEDu }
};

struct WinUsbApi {
    using FnWinUsbInit       = BOOL(WINAPI*)(HANDLE, PVOID*);
    using FnWinUsbFree       = BOOL(WINAPI*)(PVOID);
    using FnWinUsbAssoc      = BOOL(WINAPI*)(PVOID, UCHAR, PVOID*);
    using FnWinUsbSetAlt     = BOOL(WINAPI*)(PVOID, UCHAR);
    using FnWinUsbCtrl       = BOOL(WINAPI*)(PVOID, WinUsbSetupPacket, PUCHAR, ULONG, PULONG, LPOVERLAPPED);
    using FnWinUsbSetPolicy  = BOOL(WINAPI*)(PVOID, UCHAR, ULONG, ULONG, PVOID);
    using FnWinUsbAbort      = BOOL(WINAPI*)(PVOID, UCHAR);
    using FnWinUsbReset      = BOOL(WINAPI*)(PVOID, UCHAR);
    using FnWinUsbQueryEx    = BOOL(WINAPI*)(PVOID, UCHAR, UCHAR, WinUsbPipeInfoEx*);
    using FnWinUsbRegIsoch   = BOOL(WINAPI*)(PVOID, UCHAR, PUCHAR, ULONG, PVOID*);
    using FnWinUsbUnregIsoch = BOOL(WINAPI*)(PVOID);
    using FnWinUsbReadIsoch  = BOOL(WINAPI*)(PVOID, ULONG, ULONG, BOOL, ULONG, UsbdIsoPacketDescriptor*, LPOVERLAPPED);
    using FnWinUsbGetOvl     = BOOL(WINAPI*)(PVOID, LPOVERLAPPED, LPDWORD, BOOL);

    using FnSetupDiGetClass  = HANDLE(WINAPI*)(const GUID*, LPCWSTR, HWND, DWORD);
    using FnSetupDiEnumIf    = BOOL(WINAPI*)(HANDLE, PVOID, const GUID*, DWORD, SpDeviceInterfaceData*);
    using FnSetupDiDetail    = BOOL(WINAPI*)(HANDLE, SpDeviceInterfaceData*, PVOID, DWORD, PDWORD, PVOID);
    using FnSetupDiDestroy   = BOOL(WINAPI*)(HANDLE);

    using FnCmGetIdListSize  = ULONG(WINAPI*)(PULONG, LPCWSTR, ULONG);
    using FnCmGetIdList      = ULONG(WINAPI*)(LPCWSTR, PWSTR, ULONG, ULONG);

    HMODULE h_winusb   = nullptr;
    HMODULE h_setupapi = nullptr;
    HMODULE h_cfgmgr   = nullptr;

    FnWinUsbInit       Initialize               = nullptr;
    FnWinUsbFree       Free                     = nullptr;
    FnWinUsbAssoc      GetAssociatedInterface   = nullptr;
    FnWinUsbSetAlt     SetCurrentAlternateSetting = nullptr;
    FnWinUsbCtrl       ControlTransfer          = nullptr;
    FnWinUsbSetPolicy  SetPipePolicy            = nullptr;
    FnWinUsbAbort      AbortPipe                = nullptr;
    FnWinUsbReset      ResetPipe                = nullptr;
    FnWinUsbQueryEx    QueryPipeEx              = nullptr;
    FnWinUsbRegIsoch   RegisterIsochBuffer      = nullptr;
    FnWinUsbUnregIsoch UnregisterIsochBuffer    = nullptr;
    FnWinUsbReadIsoch  ReadIsochPipeAsap        = nullptr;
    FnWinUsbGetOvl     GetOverlappedResult      = nullptr;

    FnSetupDiGetClass  SetupDiGetClassDevsW          = nullptr;
    FnSetupDiEnumIf    SetupDiEnumDeviceInterfaces   = nullptr;
    FnSetupDiDetail    SetupDiGetDeviceInterfaceDetailW = nullptr;
    FnSetupDiDestroy   SetupDiDestroyDeviceInfoList  = nullptr;

    FnCmGetIdListSize  CM_Get_Device_ID_List_SizeW   = nullptr;
    FnCmGetIdList      CM_Get_Device_ID_ListW        = nullptr;

    bool available = false;

    static WinUsbApi& instance() {
        static WinUsbApi api;
        return api;
    }

private:
    WinUsbApi() {
        h_winusb   = LoadLibraryW(L"winusb.dll");
        h_setupapi = LoadLibraryW(L"setupapi.dll");
        h_cfgmgr   = LoadLibraryW(L"cfgmgr32.dll");

        if (h_winusb) {
            Initialize                 = reinterpret_cast<FnWinUsbInit>(GetProcAddress(h_winusb, "WinUsb_Initialize"));
            Free                       = reinterpret_cast<FnWinUsbFree>(GetProcAddress(h_winusb, "WinUsb_Free"));
            GetAssociatedInterface     = reinterpret_cast<FnWinUsbAssoc>(GetProcAddress(h_winusb, "WinUsb_GetAssociatedInterface"));
            SetCurrentAlternateSetting = reinterpret_cast<FnWinUsbSetAlt>(GetProcAddress(h_winusb, "WinUsb_SetCurrentAlternateSetting"));
            ControlTransfer            = reinterpret_cast<FnWinUsbCtrl>(GetProcAddress(h_winusb, "WinUsb_ControlTransfer"));
            SetPipePolicy              = reinterpret_cast<FnWinUsbSetPolicy>(GetProcAddress(h_winusb, "WinUsb_SetPipePolicy"));
            AbortPipe                  = reinterpret_cast<FnWinUsbAbort>(GetProcAddress(h_winusb, "WinUsb_AbortPipe"));
            ResetPipe                  = reinterpret_cast<FnWinUsbReset>(GetProcAddress(h_winusb, "WinUsb_ResetPipe"));
            QueryPipeEx                = reinterpret_cast<FnWinUsbQueryEx>(GetProcAddress(h_winusb, "WinUsb_QueryPipeEx"));
            RegisterIsochBuffer        = reinterpret_cast<FnWinUsbRegIsoch>(GetProcAddress(h_winusb, "WinUsb_RegisterIsochBuffer"));
            UnregisterIsochBuffer      = reinterpret_cast<FnWinUsbUnregIsoch>(GetProcAddress(h_winusb, "WinUsb_UnregisterIsochBuffer"));
            ReadIsochPipeAsap          = reinterpret_cast<FnWinUsbReadIsoch>(GetProcAddress(h_winusb, "WinUsb_ReadIsochPipeAsap"));
            GetOverlappedResult        = reinterpret_cast<FnWinUsbGetOvl>(GetProcAddress(h_winusb, "WinUsb_GetOverlappedResult"));
        }
        if (h_setupapi) {
            SetupDiGetClassDevsW             = reinterpret_cast<FnSetupDiGetClass>(GetProcAddress(h_setupapi, "SetupDiGetClassDevsW"));
            SetupDiEnumDeviceInterfaces      = reinterpret_cast<FnSetupDiEnumIf>(GetProcAddress(h_setupapi, "SetupDiEnumDeviceInterfaces"));
            SetupDiGetDeviceInterfaceDetailW = reinterpret_cast<FnSetupDiDetail>(GetProcAddress(h_setupapi, "SetupDiGetDeviceInterfaceDetailW"));
            SetupDiDestroyDeviceInfoList     = reinterpret_cast<FnSetupDiDestroy>(GetProcAddress(h_setupapi, "SetupDiDestroyDeviceInfoList"));
        }
        if (h_cfgmgr) {
            CM_Get_Device_ID_List_SizeW = reinterpret_cast<FnCmGetIdListSize>(GetProcAddress(h_cfgmgr, "CM_Get_Device_ID_List_SizeW"));
            CM_Get_Device_ID_ListW      = reinterpret_cast<FnCmGetIdList>(GetProcAddress(h_cfgmgr, "CM_Get_Device_ID_ListW"));
        }

        available = (Initialize && Free && ControlTransfer && SetupDiGetClassDevsW &&
                     SetupDiEnumDeviceInterfaces && SetupDiGetDeviceInterfaceDetailW &&
                     SetupDiDestroyDeviceInfoList);
    }
};

struct FoundDevicePath {
    uint16_t     pid = 0;
    std::wstring path;
};

inline std::wstring to_upper_ascii(std::wstring s) {
    for (auto& ch : s) {
        if (ch >= L'a' && ch <= L'z') ch = static_cast<wchar_t>(ch - L'a' + L'A');
    }
    return s;
}

inline std::vector<std::wstring> enumerate_present_usb_device_ids() {
    std::vector<std::wstring> result;
    auto& api = WinUsbApi::instance();
    if (!api.CM_Get_Device_ID_List_SizeW || !api.CM_Get_Device_ID_ListW) return result;

    constexpr ULONG CM_GETIDLIST_FILTER_ENUMERATOR = 0x00000001u;
    constexpr ULONG CM_GETIDLIST_FILTER_PRESENT    = 0x00000100u;
    ULONG flags = CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT;
    ULONG len = 0;
    if (api.CM_Get_Device_ID_List_SizeW(&len, L"USB", flags) != 0 || len < 2) return result;

    std::vector<wchar_t> buf(len, L'\0');
    if (api.CM_Get_Device_ID_ListW(L"USB", buf.data(), len, flags) != 0) return result;

    const wchar_t* p = buf.data();
    while (*p) {
        std::wstring entry(p);
        p += entry.size() + 1;
        result.push_back(to_upper_ascii(std::move(entry)));
    }
    return result;
}

inline std::vector<FoundDevicePath> find_ps4_winusb_paths(bool want_boot, bool want_stream) {
    std::vector<FoundDevicePath> out;
    auto& api = WinUsbApi::instance();
    if (!api.available) return out;

    const GUID guids[] = { GUID_PS4_WINUSB, GUID_DEVINTERFACE_USB_DEV };
    constexpr DWORD DIGCF_PRESENT         = 0x00000002u;
    constexpr DWORD DIGCF_DEVICEINTERFACE = 0x00000010u;

    for (const GUID& guid : guids) {
        HANDLE hdev = api.SetupDiGetClassDevsW(&guid, nullptr, nullptr, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
        if (!hdev || hdev == INVALID_HANDLE_VALUE) continue;

        for (DWORD idx = 0; ; ++idx) {
            SpDeviceInterfaceData if_data{};
            if_data.cbSize = sizeof(SpDeviceInterfaceData);
            if (!api.SetupDiEnumDeviceInterfaces(hdev, nullptr, &guid, idx, &if_data)) break;

            DWORD req_size = 0;
            api.SetupDiGetDeviceInterfaceDetailW(hdev, &if_data, nullptr, 0, &req_size, nullptr);
            if (req_size <= sizeof(DWORD)) continue;

            std::vector<uint8_t> detail_buf(req_size, 0);
            // cbSize on 64-bit Windows SP_DEVICE_INTERFACE_DETAIL_DATA_W is 8
            DWORD cb = sizeof(void*) == 8 ? 8u : 6u;
            std::memcpy(detail_buf.data(), &cb, sizeof(DWORD));
            if (!api.SetupDiGetDeviceInterfaceDetailW(hdev, &if_data, detail_buf.data(), req_size, nullptr, nullptr)) {
                continue;
            }

            std::wstring path(reinterpret_cast<const wchar_t*>(detail_buf.data() + sizeof(DWORD)));
            std::wstring up = to_upper_ascii(path);
            if (up.find(L"VID_05A9") == std::wstring::npos) continue;

            uint16_t pid = 0;
            if (want_stream && up.find(L"PID_058B") != std::wstring::npos) {
                pid = PID_STREAM_FINAL;
            } else if (want_stream && up.find(L"PID_058A") != std::wstring::npos) {
                pid = PID_STREAM_LEGACY;
            } else if (want_boot && up.find(L"PID_0580") != std::wstring::npos) {
                pid = PID_BOOTLOADER;
            }
            if (pid == 0) continue;

            bool dup = false;
            for (const auto& existing : out) {
                if (to_upper_ascii(existing.path) == up) {
                    dup = true;
                    break;
                }
            }
            if (!dup) out.push_back({ pid, std::move(path) });
        }
        api.SetupDiDestroyDeviceInfoList(hdev);
    }

    // Prefer MI_00 streaming interface first
    std::stable_sort(out.begin(), out.end(), [](const FoundDevicePath& a, const FoundDevicePath& b) {
        bool a_mi00 = to_upper_ascii(a.path).find(L"MI_00") != std::wstring::npos;
        bool b_mi00 = to_upper_ascii(b.path).find(L"MI_00") != std::wstring::npos;
        return a_mi00 && !b_mi00;
    });
    return out;
}

inline bool compute_sha256_hex_win32(const uint8_t* data, size_t len, std::string& out_hex) {
    HMODULE h_bcrypt = LoadLibraryW(L"bcrypt.dll");
    if (!h_bcrypt) return false;

    using NTSTATUS = LONG;
    using FnOpenAlg   = NTSTATUS(WINAPI*)(PVOID*, LPCWSTR, LPCWSTR, ULONG);
    using FnCloseAlg  = NTSTATUS(WINAPI*)(PVOID, ULONG);
    using FnCreateH   = NTSTATUS(WINAPI*)(PVOID, PVOID*, PUCHAR, ULONG, PUCHAR, ULONG, ULONG);
    using FnHashData  = NTSTATUS(WINAPI*)(PVOID, PUCHAR, ULONG, ULONG);
    using FnFinishH   = NTSTATUS(WINAPI*)(PVOID, PUCHAR, ULONG, ULONG);
    using FnDestroyH  = NTSTATUS(WINAPI*)(PVOID);

    auto pOpen   = reinterpret_cast<FnOpenAlg>(GetProcAddress(h_bcrypt, "BCryptOpenAlgorithmProvider"));
    auto pClose  = reinterpret_cast<FnCloseAlg>(GetProcAddress(h_bcrypt, "BCryptCloseAlgorithmProvider"));
    auto pCreate = reinterpret_cast<FnCreateH>(GetProcAddress(h_bcrypt, "BCryptCreateHash"));
    auto pData   = reinterpret_cast<FnHashData>(GetProcAddress(h_bcrypt, "BCryptHashData"));
    auto pFinish = reinterpret_cast<FnFinishH>(GetProcAddress(h_bcrypt, "BCryptFinishHash"));
    auto pDest   = reinterpret_cast<FnDestroyH>(GetProcAddress(h_bcrypt, "BCryptDestroyHash"));
    if (!pOpen || !pClose || !pCreate || !pData || !pFinish || !pDest) {
        FreeLibrary(h_bcrypt);
        return false;
    }

    PVOID h_alg = nullptr;
    PVOID h_hash = nullptr;
    uint8_t digest[32] = {};
    bool ok = false;

    if (pOpen(&h_alg, L"SHA256", nullptr, 0) == 0) {
        if (pCreate(h_alg, &h_hash, nullptr, 0, nullptr, 0, 0) == 0) {
            if (pData(h_hash, const_cast<PUCHAR>(data), static_cast<ULONG>(len), 0) == 0 &&
                pFinish(h_hash, digest, sizeof(digest), 0) == 0) {
                ok = true;
            }
            pDest(h_hash);
        }
        pClose(h_alg, 0);
    }
    FreeLibrary(h_bcrypt);

    if (!ok) return false;
    static const char* kHex = "0123456789abcdef";
    out_hex.resize(64);
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = kHex[(digest[i] >> 4) & 0xF];
        out_hex[i * 2 + 1] = kHex[digest[i] & 0xF];
    }
    return true;
}

inline bool load_verified_firmware(std::vector<uint8_t>& out_fw) {
    std::vector<std::wstring> candidates;
    wchar_t prog_data[MAX_PATH] = {};
    if (GetEnvironmentVariableW(L"ProgramData", prog_data, MAX_PATH) > 0) {
        std::wstring pd(prog_data);
        candidates.push_back(pd + L"\\LegacySensor\\Firmware\\firmware.bin");
        candidates.push_back(pd + L"\\PSCam4Win\\firmware.bin");
    }
    candidates.push_back(L"C:\\ProgramData\\LegacySensor\\Firmware\\firmware.bin");

    for (const auto& path : candidates) {
        HANDLE hf = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) continue;
        LARGE_INTEGER fsz{};
        bool read_ok = false;
        std::vector<uint8_t> buf;
        if (GetFileSizeEx(hf, &fsz) && fsz.QuadPart == static_cast<LONGLONG>(FIRMWARE_SIZE)) {
            buf.resize(FIRMWARE_SIZE);
            DWORD got = 0;
            if (ReadFile(hf, buf.data(), FIRMWARE_SIZE, &got, nullptr) && got == FIRMWARE_SIZE) {
                read_ok = true;
            }
        }
        CloseHandle(hf);
        if (!read_ok) continue;

        std::string hex;
        if (compute_sha256_hex_win32(buf.data(), buf.size(), hex) && hex == FIRMWARE_SHA256_HEX) {
            out_fw = std::move(buf);
            return true;
        }
    }
    return false;
}

/*
 * Serializes firmware uploads across LPSCamMonitor and LPSCamService. Both react to the same
 * replug / resume (the monitor on PnP, the service when its capture reopen finds 0580), and
 * WinUSB allows one handle, so without the lock one of them fails and the service can answer
 * a reconnecting client with NO_DEVICE. Global\ when the caller may create it (SYSTEM), else
 * Local\ (a console run). An abandoned mutex (holder crashed) is taken over normally.
 */
class FirmwareUploadLock {
public:
    explicit FirmwareUploadLock(DWORD wait_ms) {
        h_ = CreateMutexW(nullptr, FALSE, L"Global\\LPSCamFirmwareUpload");
        if (!h_) h_ = CreateMutexW(nullptr, FALSE, L"Local\\LPSCamFirmwareUpload");
        if (!h_) {
            owned_ = true; // no lock object: behave as before rather than never uploading
            return;
        }
        const DWORD wr = WaitForSingleObject(h_, wait_ms);
        owned_ = (wr == WAIT_OBJECT_0 || wr == WAIT_ABANDONED);
    }
    ~FirmwareUploadLock() {
        if (h_) {
            if (owned_) ReleaseMutex(h_);
            CloseHandle(h_);
        }
    }
    FirmwareUploadLock(const FirmwareUploadLock&) = delete;
    FirmwareUploadLock& operator=(const FirmwareUploadLock&) = delete;
    bool owned() const { return owned_; }

private:
    HANDLE h_     = nullptr;
    bool   owned_ = false;
};

inline bool upload_firmware_to_bootloader_once(uint32_t wait_reenum_ms = 5500u, const char** why = nullptr) {
    const auto failed = [&](const char* reason) { if (why) *why = reason; return false; };
    if (why) *why = "";
    auto& api = WinUsbApi::instance();
    if (!api.available) return failed("winusb.dll could not be loaded");

    // An upload in the other process takes up to ~8 s (chunks + re-enumeration wait)
    FirmwareUploadLock upload_lock(12000u);
    if (!upload_lock.owned()) {
        return !find_ps4_winusb_paths(false, true).empty();
    }

    // Re-enumerate under the lock: the other process may have just finished the upload
    auto boot_devs = find_ps4_winusb_paths(true, false);
    if (boot_devs.empty()) {
        return !find_ps4_winusb_paths(false, true).empty();
    }

    std::vector<uint8_t> fw;
    if (!load_verified_firmware(fw)) {
        return failed("firmware.bin is missing or wrong: open LPSCam Preview once with internet, or run Setup again");
    }

    HANDLE h_file = CreateFileW(
        boot_devs[0].path.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_OVERLAPPED,
        nullptr
    );
    if (h_file == INVALID_HANDLE_VALUE) return failed("the camera could not be opened (in use by another program?)");

    PVOID h_usb = nullptr;
    if (!api.Initialize(h_file, &h_usb)) {
        CloseHandle(h_file);
        return failed("WinUSB did not start on the camera");
    }

    ULONG timeout_ms = 2500u;
    if (api.SetPipePolicy) {
        api.SetPipePolicy(h_usb, 0x00u, PIPE_TRANSFER_TIMEOUT_POLICY, sizeof(timeout_ms), &timeout_ms);
    }

    uint16_t index = FW_BASE_INDEX;
    uint16_t value = 0;
    bool ok = true;

    for (size_t pos = 0; pos < fw.size(); pos += FW_CHUNK_SIZE) {
        uint16_t chunk = static_cast<uint16_t>((std::min)(static_cast<size_t>(FW_CHUNK_SIZE), fw.size() - pos));
        WinUsbSetupPacket pkt{ FW_REQ_TYPE_OUT, FW_REQ_UPLOAD, value, index, chunk };
        ULONG xfer = 0;
        if (!api.ControlTransfer(h_usb, pkt, fw.data() + pos, chunk, &xfer, nullptr) || xfer != chunk) {
            ok = false;
            break;
        }
        if (static_cast<uint32_t>(value) + chunk > 0xFFFFu) {
            ++index;
        }
        value = static_cast<uint16_t>((static_cast<uint32_t>(value) + chunk) & 0xFFFFu);
    }

    if (ok) {
        uint8_t go = FW_REBOOT_BYTE;
        WinUsbSetupPacket reboot_pkt{ FW_REQ_TYPE_OUT, FW_REQ_UPLOAD, FW_REBOOT_VALUE, FW_REBOOT_INDEX, 1u };
        ULONG xfer = 0;
        // Device disconnects immediately to re-enumerate as 058B; error here is expected
        api.ControlTransfer(h_usb, reboot_pkt, &go, 1u, &xfer, nullptr);
    }

    api.Free(h_usb);
    CloseHandle(h_file);
    if (!ok) return failed("the camera refused the firmware");

    ULONGLONG deadline = GetTickCount64() + wait_reenum_ms;
    while (GetTickCount64() < deadline) {
        if (!find_ps4_winusb_paths(false, true).empty()) return true;
        Sleep(150);
    }
    return failed("the camera did not come back after the firmware");
}

} // namespace lpscam
