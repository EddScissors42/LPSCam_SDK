/*
 * LPSCamService: the landmark model (BlazePose Full) as the service uses it.
 *
 *   - Finds onnxruntime.dll and the model only in the SDK's own folders (ort_settings.hpp); no program links to the DLL.
 *   - Checks the Visual C++ runtime the DLL needs before loading it.
 *   - Picks the device: DirectML first, then the processor; in Session 0, where the installed service lives, the processor.
 *   - Exists only while somebody asks for bodies; shutdown() gives the DLL back.
 *
 * The network itself is in pose_network.hpp, which the webcam uses too.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../include/lpscam_ipc.h"
#include "ort_settings.hpp"
#include "pose_network.hpp"

namespace lpscam {

class OnnxPoseBackend {
public:
    OnnxPoseBackend() = default;
    ~OnnxPoseBackend() { shutdown(); }

    OnnxPoseBackend(const OnnxPoseBackend&) = delete;
    OnnxPoseBackend& operator=(const OnnxPoseBackend&) = delete;

    uint32_t provider_id() const { return provider_id_; }
    bool is_ready() const { return net_.ready(); }

    /* Person probability of the last infer_roi (80x60, row-major, full frame), null without one. */
    const float* mask_probability() const { return look_.mask_valid ? look_.mask_grid.data() : nullptr; }

    /* The loaded onnxruntime.dll, also for the person detector (one DLL load, one OrtEnv). */
    const OrtLibrary& library() const { return library_; }

    bool initialize() {
        shutdown();

        const uint64_t t0 = monotonic_us();
        const DWORD session_id = current_windows_session_id();
        const std::wstring ort_path = find_ort_file(L"LPSCAM_ORT_DLL", L"onnxruntime.dll");
        const std::wstring model_path = find_ort_file(L"LPSCAM_POSE_MODEL", L"models\\pose_landmark_full.onnx");
        if (ort_path.empty() || model_path.empty()) {
            service_log("[LPSCamBody] Missing ORT DLL or pose model (ort_found=%d model_found=%d).",
                        ort_path.empty() ? 0 : 1, model_path.empty() ? 0 : 1);
            return false;
        }

        std::string error;
        const HMODULE dll = load_ort_library(ort_path, error);
        if (!dll || !library_.open(dll, error)) {
            service_log("[LPSCamBody] ERROR: %s", error.c_str());
            return false;
        }

        /*
         * Windows Session 0 (LocalSystem service) cannot reliably initialize WDDM/D3D12 DirectML: GPU drivers frequently
         * deadlock there. So it goes straight to the processor, unless LPSCAM_ORT_PROVIDER=directml. In a user's session
         * DirectML comes first, then the processor.
         */
        const std::wstring wanted = env_word(L"LPSCAM_ORT_PROVIDER");
        const bool force_dml = wanted == L"directml" || wanted == L"dml";
        const bool allow_dml = force_dml || (wanted != L"cpu" && session_id != 0u);
        service_log("[LPSCamBody] Initializing ONNX Runtime (session=%lu allow_dml=%d).",
                    static_cast<unsigned long>(session_id), allow_dml ? 1 : 0);

        if (allow_dml && net_.open(library_, model_path, { .card = true })) {
            provider_id_ = LPSCAM_PROVIDER_DIRECTML;
        } else if (!force_dml) {
            const OrtNetwork::Device processor = ort_processor(OrtSpin::Run);
            if (net_.open(library_, model_path, processor)) {
                provider_id_ = LPSCAM_PROVIDER_CPU;
                service_log("[LPSCamBody] CPU thread spin: %s", ort_spin_name(processor.spin));
            }
        }
        if (!net_.ready()) {
            service_log("[LPSCamBody] Session creation failed (allow_dml=%d force_dml=%d).",
                        allow_dml ? 1 : 0, force_dml ? 1 : 0);
            shutdown();
            return false;
        }

        service_log("[LPSCamBody] Ready: provider=%s input=%ux%u mask=%d init=%.1f ms.",
                    provider_id_ == LPSCAM_PROVIDER_DIRECTML ? "DirectML" : "CPU", net_.network().width(),
                    net_.network().height(), net_.has_mask() ? 1 : 0, static_cast<double>(monotonic_us() - t0) / 1000.0);
        return true;
    }

    void shutdown() {
        net_.close();
        library_.close();
        provider_id_ = LPSCAM_PROVIDER_NONE;
        look_.mask_valid = false;
    }

    /*
     * Runs BlazePose Full inference for ONE body on a single-eye YUY2 frame (w x h) and fills `out_slot` + the
     * body's private 320x240 mask (value 1). The crop comes from, in order:
     *   - `seed_roi` (cx, cy, side in source pixels and the turn in radians, e.g. from the person detector), when given;
     *   - the body's crop points in `roi` when it was tracked last frame (roi_from_axis; its smoothed bbox without them);
     *   - the full frame.
     * `roi` is updated in place. Returns false only on an ORT failure (`out_slot` is then untouched);
     * `out_inference_ms` is the ORT Run time. No per-body state apart from `roi`: one backend serves every body (calls
     * must not overlap: the input tensor buffer is shared, and the tracker runs every body on the body thread).
     */
    bool infer_roi(
        const uint8_t* yuy2,
        uint32_t src_w,
        uint32_t src_h,
        TrackRoiState& roi,
        const float* seed_roi,
        LPSCamBodySlot& out_slot,
        uint8_t* out_mask_320x240,
        float& out_inference_ms,
        const HiddenBodies& hide = {}   // the other dancers: taken out of the crop
    ) {
        look_.mask_valid = false;
        if (!is_ready() || !yuy2 || src_w < 16u || src_h < 16u) return false;

        const float fw = static_cast<float>(src_w), fh = static_cast<float>(src_h), larger = (std::max)(fw, fh);
        RoiSquare crop{ fw * 0.5f, fh * 0.5f, larger, 0.0f };   // the whole picture
        if (seed_roi && std::isfinite(seed_roi[0]) && std::isfinite(seed_roi[1]) && std::isfinite(seed_roi[2]) && seed_roi[2] > 1.0f) {
            crop = { seed_roi[0], seed_roi[1], std::clamp(seed_roi[2], (std::max)(32.0f, fh * 0.20f), larger * 1.5f),
                     std::isfinite(seed_roi[3]) ? seed_roi[3] : 0.0f };
            roi.prev_tracked = false;   // a new / re-anchored crop: no motion energy against the old landmarks
        } else if (roi.prev_tracked) {
            if (!roi.has_axis || !roi_from_axis(roi.axis, fw, fh, crop)) crop = roi_from_bbox(roi.prev_bbox, fw, fh);
        }

        const bool ran = net_.look(yuy2, src_w, src_h, crop, look_, hide);
        out_inference_ms = look_.infer_ms;
        if (!ran) return false;
        out_slot = look_.slot;   // body_id 0: stamped by the Skalitz pipeline (tracker-owned id)
        if (out_mask_320x240) std::memset(out_mask_320x240, 0, LPSCAM_MASK_BYTES);
        if (!look_.detected) {
            roi.prev_tracked = false;
            return true;
        }
        net_.add_mask(look_, out_mask_320x240);

        // Monocular distance from the shoulder-to-hip span, until the two lenses give a better one
        const float sh_y = 0.5f * (out_slot.landmarks[11].y + out_slot.landmarks[12].y);
        const float hp_y = 0.5f * (out_slot.landmarks[23].y + out_slot.landmarks[24].y);
        const float depth_m = std::clamp(0.55f / (std::max)(std::fabs(hp_y - sh_y), 0.08f), 0.7f, 4.5f);
        const float cx_n = 0.5f * (out_slot.bbox[0] + out_slot.bbox[2]);
        const float cy_n = 0.5f * (out_slot.bbox[1] + out_slot.bbox[3]);
        out_slot.depth_m = depth_m;
        out_slot.center_x_m = (cx_n - 0.5f) * depth_m * 1.15f;
        out_slot.center_y_m = (0.5f - cy_n) * depth_m * 0.72f;

        float moved = 0.0f;
        for (uint32_t i = 0; i < LPSCAM_LANDMARK_COUNT; ++i) {
            float* before = &roi.prev_lm_xy[i * 2u];
            const float dx = out_slot.landmarks[i].x - before[0], dy = out_slot.landmarks[i].y - before[1];
            if (roi.prev_tracked) moved += std::sqrt(dx * dx + dy * dy);
            before[0] = out_slot.landmarks[i].x;
            before[1] = out_slot.landmarks[i].y;
        }
        out_slot.energy_raw = moved;
        out_slot.energy_norm = std::clamp(moved * 1.8f, 0.0f, 1.0f);

        follow_axis(roi, look_.axis, /*fresh=*/!roi.prev_tracked);
        for (int k = 0; k < 4; ++k) {
            roi.prev_bbox[k] = roi.prev_tracked ? roi.prev_bbox[k] * 0.65f + out_slot.bbox[k] * 0.35f : out_slot.bbox[k];
        }
        roi.prev_tracked = true;
        return true;
    }

    /*
     * Microsoft Visual C++ v14 x64 runtime needed by onnxruntime.dll (it imports MSVCP140.dll,
     * MSVCP140_1.dll, VCRUNTIME140.dll and VCRUNTIME140_1.dll; LPSCamService itself only needs the
     * in-box UCRT). ORT 1.24.4 was linked with MSVC 14.44, which the installer requires; a runtime
     * older than 14.40 is refused because it crashes inside std::mutex (VS 17.10 ABI change). The
     * refusal is judged on the file version of System32\\msvcp140.dll (the file that loads), with the
     * registered version only as a fallback.
     */
    static constexpr DWORD kVcRuntimeRecommendedMinor = 44;
    static constexpr DWORD kVcRuntimeRefuseBelowMinor = 40;

    struct VcRuntimeVersion {
        bool  found = false;
        DWORD major = 0, minor = 0, bld = 0;
    };

    /* Version registered by VC_redist.x64.exe (64-bit registry view first, then WOW6432Node). */
    static VcRuntimeVersion query_vc_runtime_version() {
        static const wchar_t* kKey = L"SOFTWARE\\Microsoft\\VisualStudio\\14.0\\VC\\Runtimes\\x64";
        const DWORD views[2] = { RRF_SUBKEY_WOW6464KEY, RRF_SUBKEY_WOW6432KEY };
        VcRuntimeVersion v;
        for (DWORD view : views) {
            DWORD installed = 0, major = 0, minor = 0, bld = 0;
            auto get = [&](const wchar_t* name, DWORD& out) {
                DWORD size = sizeof(out);
                return RegGetValueW(HKEY_LOCAL_MACHINE, kKey, name, RRF_RT_REG_DWORD | view,
                                    nullptr, &out, &size) == ERROR_SUCCESS;
            };
            if (get(L"Installed", installed) && installed == 1u && get(L"Major", major) &&
                get(L"Minor", minor) && get(L"Bld", bld)) {
                v.found = true;
                v.major = major;
                v.minor = minor;
                v.bld = bld;
                return v;
            }
        }
        return v;
    }

    /*
     * File version of a DLL (VS_FIXEDFILEINFO, major.minor.build), e.g. System32\msvcp140.dll. The
     * registry value above is written by VC_redist.x64.exe even when it exits 3010 with the old DLL
     * still in use: until the reboot the registry says 14.4x while the file that loads is the old
     * one. version.dll is loaded on demand from System32 (no import, no new link dependency).
     */
    static VcRuntimeVersion query_dll_file_version(const std::wstring& path) {
        VcRuntimeVersion v;
        using FnSize  = DWORD(WINAPI*)(LPCWSTR, LPDWORD);
        using FnInfo  = BOOL(WINAPI*)(LPCWSTR, DWORD, DWORD, LPVOID);
        using FnQuery = BOOL(WINAPI*)(LPCVOID, LPCWSTR, LPVOID*, PUINT);
        HMODULE hv = LoadLibraryExW(L"version.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!hv) return v;
        auto f_size  = reinterpret_cast<FnSize>(GetProcAddress(hv, "GetFileVersionInfoSizeW"));
        auto f_info  = reinterpret_cast<FnInfo>(GetProcAddress(hv, "GetFileVersionInfoW"));
        auto f_query = reinterpret_cast<FnQuery>(GetProcAddress(hv, "VerQueryValueW"));
        if (f_size && f_info && f_query) {
            DWORD ignored = 0;
            const DWORD size = f_size(path.c_str(), &ignored);
            if (size > 0u) {
                std::vector<uint8_t> data(size);
                VS_FIXEDFILEINFO* ffi = nullptr;
                UINT len = 0;
                if (f_info(path.c_str(), 0, size, data.data()) &&
                    f_query(data.data(), L"\\", reinterpret_cast<LPVOID*>(&ffi), &len) && ffi &&
                    len >= sizeof(VS_FIXEDFILEINFO) && ffi->dwSignature == 0xFEEF04BDu) {
                    v.found = true;
                    v.major = HIWORD(ffi->dwFileVersionMS);
                    v.minor = LOWORD(ffi->dwFileVersionMS);
                    v.bld   = HIWORD(ffi->dwFileVersionLS);
                }
            }
        }
        FreeLibrary(hv);
        return v;
    }

    /* The msvcp140.dll that onnxruntime.dll will bind to when no app-local copy exists (System32). */
    static std::wstring system_msvcp140_path() {
        wchar_t sys[MAX_PATH] = {};
        const UINT n = GetSystemDirectoryW(sys, MAX_PATH);
        if (n == 0u || n >= MAX_PATH) return L"";
        return std::wstring(sys, n) + L"\\msvcp140.dll";
    }

    /*
     * Version that decides the "refuse below 14.40" guard: the file version of the msvcp140.dll that
     * will actually load (it is what crashes in std::mutex), or the registered version when that file
     * cannot be read. `from_file` says which one it is.
     */
    static VcRuntimeVersion effective_vc_runtime_version(bool& from_file) {
        const std::wstring path = system_msvcp140_path();
        if (!path.empty() && is_file(path)) {
            const VcRuntimeVersion fv = query_dll_file_version(path);
            if (fv.found) {
                from_file = true;
                return fv;
            }
        }
        from_file = false;
        return query_vc_runtime_version();
    }

    /*
     * Loads onnxruntime.dll from `ort_path` after checking the Visual C++ runtime. On failure returns
     * nullptr and a one-line, user-facing reason in `error` (logged by initialize(), printed by
     * `LPSCamService.exe --check-runtime`).
     */
    static HMODULE load_ort_library(const std::wstring& ort_path, std::string& error) {
        error.clear();
        const size_t slash = ort_path.find_last_of(L"\\/");
        const std::wstring ort_dir = (slash == std::wstring::npos) ? L"." : ort_path.substr(0, slash);
        const bool app_local_crt = is_file(ort_dir + L"\\msvcp140.dll");
        const VcRuntimeVersion reg = query_vc_runtime_version();
        bool from_file = false;
        const VcRuntimeVersion vc = effective_vc_runtime_version(from_file);
        char buf[512];
        if (!app_local_crt && vc.found && vc.major == 14u && vc.minor < kVcRuntimeRefuseBelowMinor) {
            const bool pending = from_file && reg.found && reg.major == 14u && reg.minor >= kVcRuntimeRefuseBelowMinor;
            std::snprintf(buf, sizeof(buf),
                          "Microsoft Visual C++ x64 runtime %lu.%lu.%lu (%s) is too old for onnxruntime.dll "
                          "(needs 14.%lu or newer). Body tracking is disabled. %s",
                          static_cast<unsigned long>(vc.major), static_cast<unsigned long>(vc.minor),
                          static_cast<unsigned long>(vc.bld),
                          from_file ? "System32\\msvcp140.dll" : "registered",
                          static_cast<unsigned long>(kVcRuntimeRecommendedMinor),
                          pending ? "A newer runtime is registered but its files are replaced only at the next "
                                    "restart: restart Windows."
                                  : "Run LPSCam SDK Setup again, or install https://aka.ms/vc14/vc_redist.x64.exe.");
            error = buf;
            return nullptr;
        }

        HMODULE h = LoadLibraryExW(ort_path.c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!h) h = LoadLibraryW(ort_path.c_str());
        if (h) {
            if (!app_local_crt && vc.found && vc.major == 14u && vc.minor < kVcRuntimeRecommendedMinor) {
                service_log("[LPSCamBody] WARNING: Visual C++ x64 runtime %lu.%lu.%lu is older than the 14.%lu "
                            "onnxruntime.dll was built with; update it if body tracking crashes.",
                            static_cast<unsigned long>(vc.major), static_cast<unsigned long>(vc.minor),
                            static_cast<unsigned long>(vc.bld),
                            static_cast<unsigned long>(kVcRuntimeRecommendedMinor));
            }
            return h;
        }

        const DWORD err = GetLastError();
        if (err == ERROR_MOD_NOT_FOUND) {
            std::snprintf(buf, sizeof(buf),
                          "onnxruntime.dll could not be loaded (err=126, a dependency is missing): the Microsoft "
                          "Visual C++ x64 runtime (MSVCP140, MSVCP140_1, VCRUNTIME140, VCRUNTIME140_1) is %s. Body tracking is "
                          "disabled. Run LPSCam SDK Setup again, or install https://aka.ms/vc14/vc_redist.x64.exe.",
                          vc.found ? "registered but one of its DLLs could not be loaded" : "not installed");
        } else {
            std::snprintf(buf, sizeof(buf),
                          "onnxruntime.dll could not be loaded (err=%lu). Body tracking is disabled. "
                          "Visual C++ x64 runtime: %s%lu.%lu.%lu.",
                          static_cast<unsigned long>(err), vc.found ? "" : "not registered, ",
                          static_cast<unsigned long>(vc.major), static_cast<unsigned long>(vc.minor),
                          static_cast<unsigned long>(vc.bld));
        }
        error = buf;
        return nullptr;
    }

    /*
     * `LPSCamService.exe --check-runtime`: resolves and loads onnxruntime.dll exactly as body tracking
     * does, checks OrtGetApiBase/GetApi(17), unloads it and reports one line. Returns 0 when usable.
     */
    static int check_runtime(std::string& report) {
        const std::wstring ort_path = find_ort_file(L"LPSCAM_ORT_DLL", L"onnxruntime.dll");
        if (ort_path.empty()) {
            report = "ERROR: onnxruntime.dll not found (LPSCAM_ORT_DLL, <exe>, %LPSCAM_SDK_DIR%\\Runtime).";
            return 2;
        }
        std::string error;
        HMODULE h = load_ort_library(ort_path, error);
        if (!h) {
            report = "ERROR: " + error;
            return 3;
        }
        using FnGetApiBase = const OrtApiBase*(ORT_API_CALL*)(void);
        auto get_base = reinterpret_cast<FnGetApiBase>(GetProcAddress(h, "OrtGetApiBase"));
        const OrtApiBase* base = get_base ? get_base() : nullptr;
        const bool api_ok = base && base->GetApi && base->GetApi(17) != nullptr;
        const char* ort_ver = (base && base->GetVersionString) ? base->GetVersionString() : "?";
        const VcRuntimeVersion vc = query_vc_runtime_version();
        const std::wstring msvcp = system_msvcp140_path();
        const VcRuntimeVersion fv = msvcp.empty() ? VcRuntimeVersion{} : query_dll_file_version(msvcp);
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s: onnxruntime %s, OrtApi v17 %s, Visual C++ x64 runtime %s%lu.%lu.%lu, "
                      "System32 msvcp140.dll %lu.%lu.%lu.",
                      api_ok ? "OK" : "ERROR", ort_ver, api_ok ? "available" : "missing",
                      vc.found ? "" : "not registered ", static_cast<unsigned long>(vc.major),
                      static_cast<unsigned long>(vc.minor), static_cast<unsigned long>(vc.bld),
                      static_cast<unsigned long>(fv.major), static_cast<unsigned long>(fv.minor),
                      static_cast<unsigned long>(fv.bld));
        FreeLibrary(h);
        report = buf;
        return api_ok ? 0 : 4;
    }

private:
    static void log(const char* line) { service_log("[LPSCamBody] %s", line); }

    OrtLibrary  library_{};
    PoseNetwork net_{ log };                         // after library_: closed first
    uint32_t    provider_id_ = LPSCAM_PROVIDER_NONE;
    PoseLook    look_{};                             // of the last infer_roi
};

} // namespace lpscam
