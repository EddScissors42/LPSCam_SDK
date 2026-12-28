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

namespace lpscam {

class OnnxPoseBackend {
public:
    OnnxPoseBackend() = default;
    ~OnnxPoseBackend() { shutdown(); }

    OnnxPoseBackend(const OnnxPoseBackend&) = delete;
    OnnxPoseBackend& operator=(const OnnxPoseBackend&) = delete;

    uint32_t provider_id() const { return provider_id_; }
    bool is_ready() const { return ready_; }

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

        h_ort_ = LoadLibraryExW(
            ort_path.c_str(),
            nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
        );
        if (!h_ort_) {
            h_ort_ = LoadLibraryW(ort_path.c_str());
        }
        if (!h_ort_) {
            service_log("[LPSCamBody] LoadLibrary(onnxruntime.dll) failed (err=%lu).", GetLastError());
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

        input_tensor_buf_.assign(static_cast<size_t>(input_h_) * input_w_ * 3u, 0.0f);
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
        prev_tracked_ = false;
    }

    /*
     * Runs BlazePose Full inference on a single-eye YUY2 frame (w x h) and fills
     * slot 0 + the 320x240 indexed silhouette mask. Returns inference time in ms.
     */
    bool infer_yuy2(
        const uint8_t* yuy2,
        uint32_t src_w,
        uint32_t src_h,
        LPSCamBodySlot& out_slot,
        uint8_t* out_mask_320x240,
        float& out_inference_ms
    ) {
        if (!ready_ || !yuy2 || src_w < 16u || src_h < 16u) return false;

        // Compute square crop ROI in pixel space of source image
        float roi_cx = static_cast<float>(src_w) * 0.5f;
        float roi_cy = static_cast<float>(src_h) * 0.5f;
        float roi_side = static_cast<float>((std::max)(src_w, src_h));

        if (prev_tracked_) {
            float bw = (prev_bbox_[2] - prev_bbox_[0]) * static_cast<float>(src_w);
            float bh = (prev_bbox_[3] - prev_bbox_[1]) * static_cast<float>(src_h);
            float span = (std::max)(bw, bh) * 1.45f;
            float min_side = static_cast<float>(src_h) * 0.45f;
            float max_side = static_cast<float>((std::max)(src_w, src_h));
            roi_side = std::clamp(span, min_side, max_side);
            roi_cx = ((prev_bbox_[0] + prev_bbox_[2]) * 0.5f) * static_cast<float>(src_w);
            roi_cy = ((prev_bbox_[1] + prev_bbox_[3]) * 0.5f) * static_cast<float>(src_h);
        }

        const float roi_x0 = roi_cx - roi_side * 0.5f;
        const float roi_y0 = roi_cy - roi_side * 0.5f;

        preprocess_yuy2_crop(yuy2, src_w, src_h, roi_x0, roi_y0, roi_side);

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
                out_slot.body_id = 1u;
                out_slot.depth_source = LPSCAM_DEPTH_MONOCULAR;
                out_slot.presence_score = std::clamp(score, 0.0f, 1.0f);

                float x_min = 1.0f, y_min = 1.0f, x_max = 0.0f, y_max = 0.0f;
                float energy_sum = 0.0f;

                const float inv_in_w = 1.0f / static_cast<float>(input_w_);
                const float inv_in_h = 1.0f / static_cast<float>(input_h_);
                const float inv_src_w = 1.0f / static_cast<float>(src_w);
                const float inv_src_h = 1.0f / static_cast<float>(src_h);

                for (uint32_t i = 0; i < LPSCAM_LANDMARK_COUNT; ++i) {
                    const float lx = lm_ptr[i * 5u + 0u];
                    const float ly = lm_ptr[i * 5u + 1u];
                    const float lz = lm_ptr[i * 5u + 2u];
                    const float vis = sigmoid(lm_ptr[i * 5u + 3u]);
                    const float pres = sigmoid(lm_ptr[i * 5u + 4u]);

                    // Project [0..256] crop px -> source normalized [0..1]
                    const float nx = (roi_x0 + (lx * inv_in_w) * roi_side) * inv_src_w;
                    const float ny = (roi_y0 + (ly * inv_in_h) * roi_side) * inv_src_h;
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

                    if (prev_tracked_) {
                        float dx = nx - prev_lm_xy_[i * 2u + 0u];
                        float dy = ny - prev_lm_xy_[i * 2u + 1u];
                        energy_sum += std::sqrt(dx * dx + dy * dy);
                    }
                    prev_lm_xy_[i * 2u + 0u] = nx;
                    prev_lm_xy_[i * 2u + 1u] = ny;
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
                            out_slot.world_landmarks[i].x = w_ptr[i * 3u + 0u];
                            out_slot.world_landmarks[i].y = -w_ptr[i * 3u + 1u]; // +Y up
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

                // Project 256x256 segmentation mask back to full-frame 320x240
                if (out_mask_320x240 && idx_mask_ >= 0 && outs[idx_mask_]) {
                    float* m_ptr = nullptr;
                    if (check_ok(ort_->GetTensorMutableData(outs[idx_mask_], reinterpret_cast<void**>(&m_ptr))) && m_ptr) {
                        project_mask_to_320x240(m_ptr, src_w, src_h, roi_x0, roi_y0, roi_side, out_mask_320x240);
                    }
                }

                if (prev_tracked_) {
                    for (int k = 0; k < 4; ++k) {
                        prev_bbox_[k] = prev_bbox_[k] * 0.65f + out_slot.bbox[k] * 0.35f;
                    }
                } else {
                    for (int k = 0; k < 4; ++k) prev_bbox_[k] = out_slot.bbox[k];
                }
                prev_tracked_ = true;
            }
        } else {
            prev_tracked_ = false;
        }

        for (auto* v : outs) { if (v) ort_->ReleaseValue(v); }
        return true;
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
        if (auto pd = get_env_w(L"ProgramData"); !pd.empty()) {
            cands.push_back(pd + L"\\LPSCamSDK\\Runtime\\onnxruntime.dll");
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
        if (auto pd = get_env_w(L"ProgramData"); !pd.empty()) {
            cands.push_back(pd + L"\\LPSCamSDK\\Models\\pose_landmark_full.onnx");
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

    static inline void sample_yuy2_rgb01(const uint8_t* yuy2, uint32_t w, uint32_t h, int sx, int sy, float& r, float& g, float& b) {
        if (sx < 0 || sy < 0 || sx >= static_cast<int>(w) || sy >= static_cast<int>(h)) {
            r = g = b = 0.0f;
            return;
        }
        const uint32_t pair_x = static_cast<uint32_t>(sx) & ~1u;
        const uint8_t* p = yuy2 + (static_cast<size_t>(sy) * w + pair_x) * 2u;
        const int yv = static_cast<int>((sx & 1) ? p[2] : p[0]);
        const int uv = static_cast<int>(p[1]) - 128;
        const int vv = static_cast<int>(p[3]) - 128;

        const int ri = std::clamp(yv + ((359 * vv) >> 8), 0, 255);
        const int gi = std::clamp(yv + ((-88 * uv - 183 * vv) >> 8), 0, 255);
        const int bi = std::clamp(yv + ((454 * uv) >> 8), 0, 255);

        constexpr float kInv255 = 1.0f / 255.0f;
        r = static_cast<float>(ri) * kInv255;
        g = static_cast<float>(gi) * kInv255;
        b = static_cast<float>(bi) * kInv255;
    }

    void preprocess_yuy2_crop(
        const uint8_t* yuy2,
        uint32_t src_w,
        uint32_t src_h,
        float roi_x0,
        float roi_y0,
        float roi_side
    ) {
        const float step_x = roi_side / static_cast<float>(input_w_);
        const float step_y = roi_side / static_cast<float>(input_h_);
        const size_t plane_sz = static_cast<size_t>(input_w_) * input_h_;

        for (uint32_t dy = 0; dy < input_h_; ++dy) {
            const int sy = static_cast<int>(std::floor(roi_y0 + (static_cast<float>(dy) + 0.5f) * step_y));
            for (uint32_t dx = 0; dx < input_w_; ++dx) {
                const int sx = static_cast<int>(std::floor(roi_x0 + (static_cast<float>(dx) + 0.5f) * step_x));
                float r, g, b;
                sample_yuy2_rgb01(yuy2, src_w, src_h, sx, sy, r, g, b);
                if (input_nchw_) {
                    const size_t idx = static_cast<size_t>(dy) * input_w_ + dx;
                    input_tensor_buf_[0 * plane_sz + idx] = r;
                    input_tensor_buf_[1 * plane_sz + idx] = g;
                    input_tensor_buf_[2 * plane_sz + idx] = b;
                } else {
                    const size_t idx = (static_cast<size_t>(dy) * input_w_ + dx) * 3u;
                    input_tensor_buf_[idx + 0u] = r;
                    input_tensor_buf_[idx + 1u] = g;
                    input_tensor_buf_[idx + 2u] = b;
                }
            }
        }
    }

    void project_mask_to_320x240(
        const float* mask256,
        uint32_t src_w,
        uint32_t src_h,
        float roi_x0,
        float roi_y0,
        float roi_side,
        uint8_t* dst_320x240
    ) const {
        // Auto-detect whether mask256 emits raw logits (threshold > 0.0) or sigmoid probabilities (threshold > 0.5)
        bool is_logits = false;
        for (size_t i = 0; i < 65536u; i += 31u) {
            if (mask256[i] < -0.05f || mask256[i] > 1.05f) {
                is_logits = true;
                break;
            }
        }
        const float thresh = is_logits ? 0.0f : 0.5f;

        const float inv_side = 256.0f / (std::max)(roi_side, 1.0f);
        for (uint32_t my = 0; my < LPSCAM_MASK_HEIGHT; ++my) {
            const float sy = (static_cast<float>(my) + 0.5f) * (static_cast<float>(src_h) / static_cast<float>(LPSCAM_MASK_HEIGHT));
            const int cy = static_cast<int>((sy - roi_y0) * inv_side);
            if (cy < 0 || cy >= 256) continue;
            const float* mrow = mask256 + static_cast<size_t>(cy) * 256u;
            uint8_t* drow = dst_320x240 + static_cast<size_t>(my) * LPSCAM_MASK_WIDTH;
            for (uint32_t mx = 0; mx < LPSCAM_MASK_WIDTH; ++mx) {
                const float sx = (static_cast<float>(mx) + 0.5f) * (static_cast<float>(src_w) / static_cast<float>(LPSCAM_MASK_WIDTH));
                const int cx = static_cast<int>((sx - roi_x0) * inv_side);
                if (cx >= 0 && cx < 256 && mrow[cx] > thresh) {
                    drow[mx] = 1u;
                }
            }
        }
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
    std::vector<float>        input_tensor_buf_;

    bool                      prev_tracked_ = false;
    float                     prev_bbox_[4] = { 0.2f, 0.1f, 0.8f, 0.9f };
    std::array<float, 66>     prev_lm_xy_{};
};

} // namespace lpscam
