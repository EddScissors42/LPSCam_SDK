/*
 * LPSCamService — Dynamic On-Demand ONNX Runtime BlazePose Full Backend (C++20)
 *
 * Isolation Guarantees:
 *   - Zero static link dependency on onnxruntime.dll (uses LoadLibraryExW + OrtGetApiBase(17))
 *   - Instantiated ONLY while body_clients > 0; RAII destructor releases OrtSession & unloads DLL
 *   - Never touches external game directories (searches only LPSCam SDK own Runtime/Models paths)
 *   - Attempts DirectML GPU acceleration first, with automatic fallback to CPU (2-4 threads)
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define ORT_API_MANUAL_INIT
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"
#include "hide_bodies.hpp"
#include "ort_threading.hpp"
#include "track_roi_state.hpp"
#include "../skalitz_cpp/silhouette_mask.hpp"

namespace lpscam {

class OnnxPoseBackend {
public:
    OnnxPoseBackend() = default;
    ~OnnxPoseBackend() { shutdown(); }

    OnnxPoseBackend(const OnnxPoseBackend&) = delete;
    OnnxPoseBackend& operator=(const OnnxPoseBackend&) = delete;

    uint32_t provider_id() const { return provider_id_; }
    bool is_ready() const { return ready_; }

    /* Person probability of the last infer_roi / infer_yuy2 (80x60, row-major, full frame), null without one. */
    const float* mask_probability() const { return mask_grid_valid_ ? mask_grid_.data() : nullptr; }

    /* The loaded ORT API and environment, borrowed by PoseDetectorOnnx (one DLL load, one OrtEnv). */
    const OrtApi* ort_api() const { return ort_; }
    OrtEnv* ort_env() const { return env_; }

    bool initialize() {
        shutdown();

        const uint64_t t_init0 = monotonic_us();
        const DWORD session_id = current_windows_session_id();
        std::wstring ort_path = find_ort_dll_path();
        std::wstring model_path = find_model_path();
        if (ort_path.empty() || model_path.empty()) {
            service_log("[LPSCamBody] Missing ORT DLL or pose model (ort_found=%d model_found=%d).",
                        ort_path.empty() ? 0 : 1, model_path.empty() ? 0 : 1);
            return false;
        }

        std::string load_error;
        h_ort_ = load_ort_library(ort_path, load_error);
        if (!h_ort_) {
            service_log("[LPSCamBody] ERROR: %s", load_error.c_str());
            return false;
        }

        using FnGetApiBase = const OrtApiBase*(ORT_API_CALL*)(void);
        auto get_base = reinterpret_cast<FnGetApiBase>(GetProcAddress(h_ort_, "OrtGetApiBase"));
        if (!get_base) {
            service_log("[LPSCamBody] OrtGetApiBase export missing.");
            shutdown();
            return false;
        }

        const OrtApiBase* base = get_base();
        if (!base || !base->GetApi) {
            shutdown();
            return false;
        }

        ort_ = base->GetApi(17);
        if (!ort_) {
            service_log("[LPSCamBody] OrtGetApi(17) returned null.");
            shutdown();
            return false;
        }

        if (!check_ok(ort_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "LPSCamBody", &env_), "CreateEnv")) {
            shutdown();
            return false;
        }

        /*
         * Execution Provider selection:
         *   - Windows Session 0 (LocalSystem Windows Service) cannot reliably initialize
         *     WDDM/D3D12 DirectML — GPU drivers frequently deadlock in Session 0 Isolation.
         *     In Session 0, go straight to multi-threaded CPU EP (AVX2/MLAS) unless explicitly
         *     overridden via LPSCAM_ORT_PROVIDER=directml.
         *   - In interactive User Sessions (Session >= 1), try DirectML GPU first and fall
         *     back automatically to CPU EP.
         */
        std::wstring pref = get_env_w(L"LPSCAM_ORT_PROVIDER");
        for (auto& ch : pref) {
            if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
        }
        const bool force_cpu = (pref == L"cpu");
        const bool force_dml = (pref == L"directml" || pref == L"dml");
        const bool allow_dml = force_dml || (!force_cpu && session_id != 0u);

        service_log("[LPSCamBody] Initializing ONNX Runtime (session=%lu allow_dml=%d).",
                    static_cast<unsigned long>(session_id), allow_dml ? 1 : 0);

        if (allow_dml && try_create_session(model_path, true)) {
            provider_id_ = LPSCAM_PROVIDER_DIRECTML;
        } else if (!force_dml && try_create_session(model_path, false)) {
            provider_id_ = LPSCAM_PROVIDER_CPU;
        } else {
            service_log("[LPSCamBody] Session creation failed (allow_dml=%d force_dml=%d).",
                        allow_dml ? 1 : 0, force_dml ? 1 : 0);
            shutdown();
            return false;
        }

        if (!check_ok(ort_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_), "CreateCpuMemoryInfo")) {
            shutdown();
            return false;
        }

        if (!introspect_model()) {
            service_log("[LPSCamBody] Model introspection failed (idx_landmarks=%d).", idx_landmarks_);
            shutdown();
            return false;
        }
        // Sized once: every element is rewritten by preprocess_yuy2_crop on each run.
        input_tensor_buf_.resize(static_cast<size_t>(input_h_) * input_w_ * 3u);

        ready_ = true;
        const float init_ms = static_cast<float>(monotonic_us() - t_init0) / 1000.0f;
        service_log("[LPSCamBody] Ready: provider=%s input=%ux%u (%s) mask_idx=%d init=%.1f ms.",
                    provider_id_ == LPSCAM_PROVIDER_DIRECTML ? "DirectML" : "CPU",
                    input_w_, input_h_, input_nchw_ ? "NCHW" : "NHWC", idx_mask_, init_ms);
        return true;
    }

    void shutdown() {
        ready_ = false;
        provider_id_ = LPSCAM_PROVIDER_NONE;
        if (ort_) {
            if (mem_info_) { ort_->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
            if (session_)  { ort_->ReleaseSession(session_);     session_ = nullptr; }
            if (env_)      { ort_->ReleaseEnv(env_);             env_ = nullptr; }
            ort_ = nullptr;
        }
        if (h_ort_) {
            FreeLibrary(h_ort_);
            h_ort_ = nullptr;
        }
        input_name_.clear();
        output_names_.clear();
        output_name_ptrs_.clear();
        legacy_roi_.reset();
    }

    /*
     * Single-body entry point (the pre-multi-body API): follows one person with an internal TrackRoiState.
     * Same crop, outputs and timing as before; body_id is left 0 (the Skalitz pipeline / tracker stamps it).
     */
    bool infer_yuy2(
        const uint8_t* yuy2,
        uint32_t src_w,
        uint32_t src_h,
        LPSCamBodySlot& out_slot,
        uint8_t* out_mask_320x240,
        float& out_inference_ms
    ) {
        return infer_roi(yuy2, src_w, src_h, legacy_roi_, nullptr, out_slot, out_mask_320x240, out_inference_ms);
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
        mask_grid_valid_ = false;
        if (!ready_ || !yuy2 || src_w < 16u || src_h < 16u) return false;

        // Compute square crop ROI in pixel space of source image
        float roi_cx = static_cast<float>(src_w) * 0.5f;
        float roi_cy = static_cast<float>(src_h) * 0.5f;
        float roi_side = static_cast<float>((std::max)(src_w, src_h));
        float roi_rot = 0.0f;

        if (seed_roi && std::isfinite(seed_roi[0]) && std::isfinite(seed_roi[1]) && std::isfinite(seed_roi[2]) &&
            seed_roi[2] > 1.0f) {
            const float max_dim = static_cast<float>((std::max)(src_w, src_h));
            roi_cx = seed_roi[0];
            roi_cy = seed_roi[1];
            roi_side = std::clamp(seed_roi[2], (std::max)(32.0f, static_cast<float>(src_h) * 0.20f), max_dim * 1.5f);
            roi_rot = std::isfinite(seed_roi[3]) ? seed_roi[3] : 0.0f;
            roi.prev_tracked = false;   // a new / re-anchored crop: no motion energy against the old landmarks
        } else if (roi.prev_tracked) {
            const float fw = static_cast<float>(src_w), fh = static_cast<float>(src_h);
            RoiSquare r;
            if (!roi.has_axis || !roi_from_axis(roi.axis, fw, fh, r)) r = roi_from_bbox(roi.prev_bbox, fw, fh);
            roi_rot = r.rot;
            roi_side = r.side;
            roi_cx = r.cx;
            roi_cy = r.cy;
        }

        const float roi_x0 = roi_cx - roi_side * 0.5f;
        const float roi_y0 = roi_cy - roi_side * 0.5f;

        // Reused input tensor (sized in initialize): every track runs on the single body thread, one at a time.
        const bool turned = roi_rot != 0.0f;
        const float rot_c = std::cos(roi_rot), rot_s = std::sin(roi_rot);
        if (turned) preprocess_turned_crop(yuy2, src_w, src_h, roi_cx, roi_cy, roi_side, rot_c, rot_s, input_tensor_buf_);
        else preprocess_yuy2_crop(yuy2, src_w, src_h, roi_x0, roi_y0, roi_side, input_tensor_buf_);
        if (hide.count > 0 && input_w_ == input_h_) {
            const size_t n = input_w_;
            const float scale = static_cast<float>(n) / roi_side, half = 0.5f * static_cast<float>(n);
            const float fw = static_cast<float>(src_w), fh = static_cast<float>(src_h);
            hide_bodies(hide, static_cast<int>(n),
                        [&](float x, float y, float& X, float& Y) {
                            const float dx = (x * fw - roi_cx) * scale, dy = (y * fh - roi_cy) * scale;
                            X = rot_c * dx + rot_s * dy + half;
                            Y = rot_c * dy - rot_s * dx + half;
                        },
                        [&](int x, int y, int c) -> float& {
                            const size_t p = static_cast<size_t>(y) * n + static_cast<size_t>(x), k = static_cast<size_t>(c);
                            return input_tensor_buf_[input_nchw_ ? k * n * n + p : p * 3u + k];
                        });
        }

        int64_t dims[4];
        if (input_nchw_) {
            dims[0] = 1; dims[1] = 3; dims[2] = input_h_; dims[3] = input_w_;
        } else {
            dims[0] = 1; dims[1] = input_h_; dims[2] = input_w_; dims[3] = 3;
        }

        OrtValue* in_tensor = nullptr;
        if (!check_ok(ort_->CreateTensorWithDataAsOrtValue(
                mem_info_,
                input_tensor_buf_.data(),
                input_tensor_buf_.size() * sizeof(float),
                dims,
                4,
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &in_tensor), "CreateTensor")) {
            return false;
        }

        const char* in_names[1] = { input_name_.c_str() };
        std::vector<OrtValue*> outs(output_name_ptrs_.size(), nullptr);

        uint64_t t0 = monotonic_us();
        bool run_ok = check_ok(ort_->Run(
            session_,
            nullptr,
            in_names,
            &in_tensor,
            1,
            output_name_ptrs_.data(),
            output_name_ptrs_.size(),
            outs.data()
        ), "Run");
        uint64_t t1 = monotonic_us();
        ort_->ReleaseValue(in_tensor);
        out_inference_ms = static_cast<float>(t1 - t0) / 1000.0f;

        if (!run_ok) {
            for (auto* v : outs) { if (v) ort_->ReleaseValue(v); }
            return false;
        }

        std::memset(&out_slot, 0, sizeof(out_slot));
        if (out_mask_320x240) {
            std::memset(out_mask_320x240, 0, LPSCAM_MASK_BYTES);
        }

        // Read pose presence score
        float score = 0.0f;
        if (idx_score_ >= 0 && outs[idx_score_]) {
            float* ptr = nullptr;
            if (check_ok(ort_->GetTensorMutableData(outs[idx_score_], reinterpret_cast<void**>(&ptr))) && ptr) {
                // The shipped pose_landmark_full.onnx already ends the 1-element score output
                // (Identity_1) with Sigmoid -> Reshape, so ptr[0] is a probability in [0,1].
                // Never apply sigmoid again: sigmoid(p) for p in [0,1] is always 0.50..0.73,
                // which would pass the 0.45 presence gate even for an empty room.
                score = std::isfinite(ptr[0]) ? std::clamp(ptr[0], 0.0f, 1.0f) : 0.0f;
            }
        }

        if (score >= 0.45f && idx_landmarks_ >= 0 && outs[idx_landmarks_]) {
            float* lm_ptr = nullptr;
            if (check_ok(ort_->GetTensorMutableData(outs[idx_landmarks_], reinterpret_cast<void**>(&lm_ptr))) && lm_ptr) {
                out_slot.tracked = 1u;
                out_slot.body_id = 0u;   // stamped by the Skalitz pipeline (tracker-owned id)
                out_slot.depth_source = LPSCAM_DEPTH_MONOCULAR;
                out_slot.presence_score = std::clamp(score, 0.0f, 1.0f);

                float x_min = 1.0f, y_min = 1.0f, x_max = 0.0f, y_max = 0.0f;
                float energy_sum = 0.0f;

                const float inv_in_w = 1.0f / static_cast<float>(input_w_);
                const float inv_in_h = 1.0f / static_cast<float>(input_h_);
                const float inv_src_w = 1.0f / static_cast<float>(src_w);
                const float inv_src_h = 1.0f / static_cast<float>(src_h);

                // Crop pixels -> source pixels
                const auto to_source = [&](float px, float py, float& sx, float& sy) {
                    if (!turned) {
                        sx = roi_x0 + (px * inv_in_w) * roi_side;
                        sy = roi_y0 + (py * inv_in_h) * roi_side;
                        return;
                    }
                    const float u = (px * inv_in_w - 0.5f) * roi_side, v = (py * inv_in_h - 0.5f) * roi_side;
                    sx = roi_cx + rot_c * u - rot_s * v;
                    sy = roi_cy + rot_s * u + rot_c * v;
                };

                for (uint32_t i = 0; i < LPSCAM_LANDMARK_COUNT; ++i) {
                    const float lx = lm_ptr[i * 5u + 0u];
                    const float ly = lm_ptr[i * 5u + 1u];
                    const float lz = lm_ptr[i * 5u + 2u];
                    const float vis = sigmoid(lm_ptr[i * 5u + 3u]);
                    const float pres = sigmoid(lm_ptr[i * 5u + 4u]);

                    // Project [0..256] crop px -> source normalized [0..1]
                    float nx = 0.0f, ny = 0.0f;
                    to_source(lx, ly, nx, ny);
                    nx *= inv_src_w;
                    ny *= inv_src_h;
                    const float nz = (lz * inv_in_w) * (roi_side * inv_src_w);

                    out_slot.landmarks[i].x = nx;
                    out_slot.landmarks[i].y = ny;
                    out_slot.landmarks[i].z = nz;
                    out_slot.landmarks[i].visibility = vis;
                    out_slot.landmarks[i].presence = pres;

                    if (vis > 0.25f) {
                        x_min = (std::min)(x_min, std::clamp(nx, 0.0f, 1.0f));
                        y_min = (std::min)(y_min, std::clamp(ny, 0.0f, 1.0f));
                        x_max = (std::max)(x_max, std::clamp(nx, 0.0f, 1.0f));
                        y_max = (std::max)(y_max, std::clamp(ny, 0.0f, 1.0f));
                    }

                    if (roi.prev_tracked) {
                        float dx = nx - roi.prev_lm_xy[i * 2u + 0u];
                        float dy = ny - roi.prev_lm_xy[i * 2u + 1u];
                        energy_sum += std::sqrt(dx * dx + dy * dy);
                    }
                    roi.prev_lm_xy[i * 2u + 0u] = nx;
                    roi.prev_lm_xy[i * 2u + 1u] = ny;
                }

                if (x_max <= x_min || y_max <= y_min) {
                    x_min = 0.2f; y_min = 0.1f; x_max = 0.8f; y_max = 0.9f;
                }
                out_slot.bbox[0] = x_min;
                out_slot.bbox[1] = y_min;
                out_slot.bbox[2] = x_max;
                out_slot.bbox[3] = y_max;

                // World landmarks (metric 3D meters, hip-centered)
                if (idx_world_ >= 0 && outs[idx_world_]) {
                    float* w_ptr = nullptr;
                    if (check_ok(ort_->GetTensorMutableData(outs[idx_world_], reinterpret_cast<void**>(&w_ptr))) && w_ptr) {
                        for (uint32_t i = 0; i < LPSCAM_LANDMARK_COUNT; ++i) {
                            const float wx = w_ptr[i * 3u + 0u], wy = w_ptr[i * 3u + 1u];   // upright in the crop
                            out_slot.world_landmarks[i].x = turned ? rot_c * wx - rot_s * wy : wx;
                            out_slot.world_landmarks[i].y = -(turned ? rot_s * wx + rot_c * wy : wy); // +Y up
                            out_slot.world_landmarks[i].z = w_ptr[i * 3u + 2u];
                        }
                    }
                }

                // Monocular distance estimate from shoulder-to-hip vertical span (upgraded to stereo in Milestone 3)
                const float sh_y = 0.5f * (out_slot.landmarks[11].y + out_slot.landmarks[12].y);
                const float hp_y = 0.5f * (out_slot.landmarks[23].y + out_slot.landmarks[24].y);
                const float torso_h = std::fabs(hp_y - sh_y);
                const float depth_m = std::clamp(0.55f / (std::max)(torso_h, 0.08f), 0.7f, 4.5f);
                const float cx_n = 0.5f * (x_min + x_max);
                const float cy_n = 0.5f * (y_min + y_max);
                out_slot.depth_m = depth_m;
                out_slot.center_x_m = (cx_n - 0.5f) * depth_m * 1.15f;
                out_slot.center_y_m = (0.5f - cy_n) * depth_m * 0.72f;
                out_slot.energy_raw = energy_sum;
                out_slot.energy_norm = std::clamp(energy_sum * 1.8f, 0.0f, 1.0f);

                // Project the 256x256 segmentation back to the full frame: 80x60 probabilities + 320x240 binary mask
                if (idx_mask_ >= 0 && outs[idx_mask_]) {
                    float* m_ptr = nullptr;
                    if (check_ok(ort_->GetTensorMutableData(outs[idx_mask_], reinterpret_cast<void**>(&m_ptr))) && m_ptr) {
                        if (mask_is_logits(m_ptr)) {   // the activation MediaPipe applies before resizing
                            mask_sigmoid(m_ptr, 65536u);
                        }
                        skalitz::crop_probability_to_grid(m_ptr, 256, src_w, src_h, roi_x0, roi_y0,
                                                          roi_side, mask_grid_.data(), out_mask_320x240, roi_rot);
                        mask_grid_valid_ = true;
                    }
                }

                // Points 33 and 34: where the next crop goes and how it turns
                float hx = 0.0f, hy = 0.0f, tx = 0.0f, ty = 0.0f;
                to_source(lm_ptr[33 * 5], lm_ptr[33 * 5 + 1], hx, hy);
                to_source(lm_ptr[34 * 5], lm_ptr[34 * 5 + 1], tx, ty);
                const float axis[4] = { hx, hy, tx - hx, ty - hy };
                follow_axis(roi, axis, /*fresh=*/!roi.prev_tracked);

                if (roi.prev_tracked) {
                    for (int k = 0; k < 4; ++k) {
                        roi.prev_bbox[k] = roi.prev_bbox[k] * 0.65f + out_slot.bbox[k] * 0.35f;
                    }
                } else {
                    for (int k = 0; k < 4; ++k) roi.prev_bbox[k] = out_slot.bbox[k];
                }
                roi.prev_tracked = true;
            }
        } else {
            roi.prev_tracked = false;
        }

        for (auto* v : outs) { if (v) ort_->ReleaseValue(v); }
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
        if (!path.empty() && file_exists(path)) {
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
        const bool app_local_crt = file_exists(ort_dir + L"\\msvcp140.dll");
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
        const std::wstring ort_path = find_ort_dll_path();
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
    static float sigmoid(float x) {
        if (x >= 0.0f) {
            float e = std::exp(-x);
            return 1.0f / (1.0f + e);
        }
        float e = std::exp(x);
        return e / (1.0f + e);
    }

    static bool file_exists(const std::wstring& p) {
        DWORD attr = GetFileAttributesW(p.c_str());
        return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
    }

    static std::wstring get_exe_dir() {
        wchar_t buf[MAX_PATH] = {};
        DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return L"";
        std::wstring s(buf, n);
        size_t pos = s.find_last_of(L"\\/");
        return (pos == std::wstring::npos) ? L"" : s.substr(0, pos);
    }

    static std::wstring get_env_w(const wchar_t* name) {
        wchar_t buf[MAX_PATH] = {};
        DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
        return (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : L"";
    }

    static std::wstring find_ort_dll_path() {
        std::vector<std::wstring> cands;
        if (auto e = get_env_w(L"LPSCAM_ORT_DLL"); !e.empty()) cands.push_back(e);
        std::wstring exe_dir = get_exe_dir();
        if (!exe_dir.empty()) {
            cands.push_back(exe_dir + L"\\onnxruntime.dll");
            cands.push_back(exe_dir + L"\\..\\onnx_runtime\\onnxruntime.dll");
        }
        if (auto sdk = get_env_w(L"LPSCAM_SDK_DIR"); !sdk.empty()) {
            cands.push_back(sdk + L"\\Runtime\\onnxruntime.dll");
        }
        for (const auto& c : cands) {
            if (file_exists(c)) return c;
        }
        return L"";
    }

    static std::wstring find_model_path() {
        std::vector<std::wstring> cands;
        if (auto e = get_env_w(L"LPSCAM_POSE_MODEL"); !e.empty()) cands.push_back(e);
        std::wstring exe_dir = get_exe_dir();
        if (!exe_dir.empty()) {
            cands.push_back(exe_dir + L"\\models\\pose_landmark_full.onnx");
            cands.push_back(exe_dir + L"\\..\\onnx_runtime\\models\\pose_landmark_full.onnx");
        }
        if (auto sdk = get_env_w(L"LPSCAM_SDK_DIR"); !sdk.empty()) {
            cands.push_back(sdk + L"\\Runtime\\models\\pose_landmark_full.onnx");
        }
        for (const auto& c : cands) {
            if (file_exists(c)) return c;
        }
        return L"";
    }

    bool check_ok(OrtStatus* st, const char* ctx = nullptr) {
        if (!st) return true;
        if (ctx && ort_ && ort_->GetErrorMessage) {
            service_log("[LPSCamBody] %s failed: %s", ctx, ort_->GetErrorMessage(st));
        }
        ort_->ReleaseStatus(st);
        return false;
    }

    bool try_create_session(const std::wstring& model_path, bool use_dml) {
        OrtSessionOptions* opts = nullptr;
        if (!check_ok(ort_->CreateSessionOptions(&opts))) return false;

        ort_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);

        bool ep_ok = true;
        if (use_dml) {
            // DirectML requires sequential execution & disabled mem pattern
            ort_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            ort_->DisableMemPattern(opts);
            ort_->SetIntraOpNumThreads(opts, 1);

            using FnAppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
            auto fn_dml = reinterpret_cast<FnAppendDml>(
                GetProcAddress(h_ort_, "OrtSessionOptionsAppendExecutionProvider_DML")
            );
            if (!fn_dml) {
                ep_ok = false;
            } else {
                ep_ok = check_ok(fn_dml(opts, 0), "AppendExecutionProvider_DML");
            }
        } else {
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            int threads = static_cast<int>(si.dwNumberOfProcessors / 2u);
            threads = std::clamp(threads, 2, 4);
            ort_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            ort_->EnableMemPattern(opts);
            ort_->EnableCpuMemArena(opts);
            ort_->SetIntraOpNumThreads(opts, threads);
            ort_->SetInterOpNumThreads(opts, 1);
            apply_ort_spin(ort_, opts, ort_spin_from_env(OrtSpin::Run), "[LPSCamBody]");
        }

        OrtSession* sess = nullptr;
        if (ep_ok) {
            ep_ok = check_ok(
                ort_->CreateSession(env_, model_path.c_str(), opts, &sess),
                use_dml ? "CreateSession(DirectML)" : "CreateSession(CPU)"
            );
        }
        ort_->ReleaseSessionOptions(opts);

        if (ep_ok && sess) {
            session_ = sess;
            return true;
        }
        return false;
    }

    bool introspect_model() {
        OrtAllocator* alloc = nullptr;
        if (!check_ok(ort_->GetAllocatorWithDefaultOptions(&alloc))) return false;

        size_t n_in = 0, n_out = 0;
        if (!check_ok(ort_->SessionGetInputCount(session_, &n_in)) || n_in == 0) return false;
        if (!check_ok(ort_->SessionGetOutputCount(session_, &n_out)) || n_out == 0) return false;

        char* in_name_raw = nullptr;
        if (!check_ok(ort_->SessionGetInputName(session_, 0, alloc, &in_name_raw))) return false;
        input_name_ = in_name_raw;
        (void)ort_->AllocatorFree(alloc, in_name_raw);

        OrtTypeInfo* in_ti = nullptr;
        if (check_ok(ort_->SessionGetInputTypeInfo(session_, 0, &in_ti)) && in_ti) {
            const OrtTensorTypeAndShapeInfo* si = nullptr;
            if (check_ok(ort_->CastTypeInfoToTensorInfo(in_ti, &si)) && si) {
                size_t ndims = 0;
                if (check_ok(ort_->GetDimensionsCount(si, &ndims)) && ndims == 4) {
                    int64_t dims[4] = {};
                    if (check_ok(ort_->GetDimensions(si, dims, 4))) {
                        if (dims[1] == 3) {
                            input_nchw_ = true;
                            if (dims[2] > 0) input_h_ = static_cast<uint32_t>(dims[2]);
                            if (dims[3] > 0) input_w_ = static_cast<uint32_t>(dims[3]);
                        } else {
                            input_nchw_ = false;
                            if (dims[1] > 0) input_h_ = static_cast<uint32_t>(dims[1]);
                            if (dims[2] > 0) input_w_ = static_cast<uint32_t>(dims[2]);
                        }
                    }
                }
            }
            ort_->ReleaseTypeInfo(in_ti);
        }

        idx_landmarks_ = -1;
        idx_score_     = -1;
        idx_mask_      = -1;
        idx_world_     = -1;
        output_names_.clear();
        output_name_ptrs_.clear();

        for (size_t i = 0; i < n_out; ++i) {
            char* name_raw = nullptr;
            if (!check_ok(ort_->SessionGetOutputName(session_, i, alloc, &name_raw))) return false;
            output_names_.emplace_back(name_raw);
            (void)ort_->AllocatorFree(alloc, name_raw);

            OrtTypeInfo* ti = nullptr;
            if (check_ok(ort_->SessionGetOutputTypeInfo(session_, i, &ti)) && ti) {
                const OrtTensorTypeAndShapeInfo* si = nullptr;
                if (check_ok(ort_->CastTypeInfoToTensorInfo(ti, &si)) && si) {
                    size_t ndims = 0;
                    if (check_ok(ort_->GetDimensionsCount(si, &ndims)) && ndims > 0 && ndims <= 6) {
                        int64_t dims[6] = {};
                        if (check_ok(ort_->GetDimensions(si, dims, ndims))) {
                            int64_t elem_count = 1;
                            for (size_t d = 0; d < ndims; ++d) {
                                elem_count *= (dims[d] > 0 ? dims[d] : 1);
                            }
                            if (elem_count == 195 && idx_landmarks_ < 0) {
                                idx_landmarks_ = static_cast<int>(i);
                            } else if (elem_count == 1 && idx_score_ < 0) {
                                idx_score_ = static_cast<int>(i);
                            } else if (elem_count == 65536 && idx_mask_ < 0) {
                                idx_mask_ = static_cast<int>(i);
                            } else if (elem_count == 117 && idx_world_ < 0) {
                                idx_world_ = static_cast<int>(i);
                            }
                        }
                    }
                }
                ort_->ReleaseTypeInfo(ti);
            }
        }

        output_name_ptrs_.reserve(output_names_.size());
        for (const auto& s : output_names_) output_name_ptrs_.push_back(s.c_str());

        return idx_landmarks_ >= 0;
    }

    void preprocess_yuy2_crop(
        const uint8_t* yuy2,
        uint32_t src_w,
        uint32_t src_h,
        float roi_x0,
        float roi_y0,
        float roi_side,
        std::vector<float>& input_tensor_buf
    ) const {
        const float step_x = roi_side / static_cast<float>(input_w_);
        const float step_y = roi_side / static_cast<float>(input_h_);
        const size_t plane_sz = static_cast<size_t>(input_w_) * input_h_;
        const auto source = [](float origin, uint32_t d, float step) {
            return static_cast<int>(std::floor(origin + (static_cast<float>(d) + 0.5f) * step));
        };
        // Source columns of the crop, the same in every row; the ones outside the picture stay black
        columns_.resize(input_w_);
        for (uint32_t dx = 0; dx < input_w_; ++dx) {
            const int sx = source(roi_x0, dx, step_x);
            columns_[dx] = sx >= 0 && sx < static_cast<int>(src_w) ? sx : -1;
        }
        const size_t step = input_nchw_ ? 1u : 3u, g_off = input_nchw_ ? plane_sz : 1u, b_off = 2u * g_off;
        for (uint32_t dy = 0; dy < input_h_; ++dy) {
            const int sy = source(roi_y0, dy, step_y);
            const uint8_t* row = sy >= 0 && sy < static_cast<int>(src_h) ? yuy2 + static_cast<size_t>(sy) * src_w * 2u : nullptr;
            float* out = input_tensor_buf.data() + static_cast<size_t>(dy) * input_w_ * step;
            for (uint32_t dx = 0; dx < input_w_; ++dx, out += step) {
                const int sx = columns_[dx];
                if (!row || sx < 0) {
                    out[0] = out[g_off] = out[b_off] = 0.0f;
                    continue;
                }
                yuy2_to_rgb(row, sx, out, g_off, b_off);
            }
        }
    }

    /// The same crop, turned: (rot_c, rot_s) is the direction of its x axis in the picture.
    void preprocess_turned_crop(const uint8_t* yuy2, uint32_t src_w, uint32_t src_h, float cx, float cy, float side,
                                float rot_c, float rot_s, std::vector<float>& input_tensor_buf) const {
        const size_t plane_sz = static_cast<size_t>(input_w_) * input_h_;
        const size_t step = input_nchw_ ? 1u : 3u, g_off = input_nchw_ ? plane_sz : 1u, b_off = 2u * g_off;
        const float du = side / static_cast<float>(input_w_), dv = side / static_cast<float>(input_h_);
        for (uint32_t dy = 0; dy < input_h_; ++dy) {
            const float v = (static_cast<float>(dy) + 0.5f) * dv - 0.5f * side, u0 = 0.5f * du - 0.5f * side;
            const float x0 = cx + rot_c * u0 - rot_s * v, y0 = cy + rot_s * u0 + rot_c * v;
            float* out = input_tensor_buf.data() + static_cast<size_t>(dy) * input_w_ * step;
            for (uint32_t dx = 0; dx < input_w_; ++dx, out += step) {
                const float k = static_cast<float>(static_cast<int>(dx)), sx = x0 + k * (rot_c * du), sy = y0 + k * (rot_s * du);
                if (!(sx >= 0.0f && sy >= 0.0f && sx < static_cast<float>(src_w) && sy < static_cast<float>(src_h))) {
                    out[0] = out[g_off] = out[b_off] = 0.0f;
                    continue;
                }
                yuy2_to_rgb(yuy2 + static_cast<size_t>(sy) * src_w * 2u, static_cast<int>(sx), out, g_off, b_off);
            }
        }
    }

    /// Pixel `sx` of a YUY2 row as RGB in 0..1.
    static void yuy2_to_rgb(const uint8_t* row, int sx, float* out, size_t g_off, size_t b_off) {
        // value + 384 -> clamped to 0..255, divided by 255 (the colour terms stay within -361..616)
        static const auto kUnit = [] {
            std::array<float, 1024> t{};
            for (int i = 0; i < 1024; ++i) t[static_cast<size_t>(i)] = static_cast<float>(std::clamp(i - 384, 0, 255)) * (1.0f / 255.0f);
            return t;
        }();
        const uint8_t* p = row + static_cast<size_t>(sx & ~1) * 2u;
        const int y = p[(sx & 1) * 2] + 384, u = static_cast<int>(p[1]) - 128, v = static_cast<int>(p[3]) - 128;
        out[0]     = kUnit[static_cast<size_t>(y + ((359 * v) >> 8))];
        out[g_off] = kUnit[static_cast<size_t>(y + ((-88 * u - 183 * v) >> 8))];
        out[b_off] = kUnit[static_cast<size_t>(y + ((454 * u) >> 8))];
    }

    /* In-place sigmoid by table (step 1/128, linear interpolation, error < 1e-6): 65536 calls to exp() cost ~8 ms. */
    static void mask_sigmoid(float* v, size_t n) {
        static constexpr int   kHalf = 12 * 128;
        static const auto kTable = [] {
            std::array<float, 2 * kHalf + 2> t{};
            for (size_t i = 0; i < t.size(); ++i) {
                t[i] = static_cast<float>(1.0 / (1.0 + std::exp(-(static_cast<double>(i) - kHalf) / 128.0)));
            }
            return t;
        }();
        for (size_t i = 0; i < n; ++i) {
            const float x = std::isfinite(v[i]) ? std::clamp(v[i], -12.0f, 12.0f) : -12.0f;
            const float p = (x + 12.0f) * 128.0f;
            const int   k = static_cast<int>(p);
            const float a = kTable[static_cast<size_t>(k)], b = kTable[static_cast<size_t>(k) + 1u];
            v[i] = a + (b - a) * (p - static_cast<float>(k));
        }
    }

    /* The 256x256 mask holds raw logits (any value outside [0, 1]) or sigmoid probabilities, depending on the export. */
    static bool mask_is_logits(const float* mask256) {
        for (size_t i = 0; i < 65536u; i += 31u) {
            if (mask256[i] < -0.05f || mask256[i] > 1.05f) return true;
        }
        return false;
    }

    HMODULE       h_ort_       = nullptr;
    const OrtApi* ort_         = nullptr;
    OrtEnv*       env_         = nullptr;
    OrtSession*   session_     = nullptr;
    OrtMemoryInfo* mem_info_   = nullptr;
    uint32_t      provider_id_ = LPSCAM_PROVIDER_NONE;
    bool          ready_       = false;

    std::string               input_name_;
    bool                      input_nchw_ = false;
    uint32_t                  input_w_ = 256u;
    uint32_t                  input_h_ = 256u;
    std::vector<std::string>  output_names_;
    std::vector<const char*>  output_name_ptrs_;
    int                       idx_landmarks_ = -1;
    int                       idx_score_     = -1;
    int                       idx_mask_      = -1;
    int                       idx_world_     = -1;

    mutable std::vector<int>  columns_;             // scratch of preprocess_yuy2_crop (body thread)
    std::vector<float>        input_tensor_buf_;   // landmark input, reused by every infer_roi call (body thread)
    std::array<float, skalitz::SilhouetteGrid::kN> mask_grid_{};   // person probability of the last infer_roi
    bool                      mask_grid_valid_ = false;
    TrackRoiState             legacy_roi_{};       // infer_yuy2 (single-body) crop state
};

} // namespace lpscam
