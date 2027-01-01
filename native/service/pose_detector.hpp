/*
 * LPSCamService — BlazePose person detector on ONNX Runtime (C++20)
 *
 * Model: models/pose_detection.onnx (HF unity/inference-engine-blaze-pose, Apache-2.0, Google MediaPipe BlazePose
 * person detector converted by Unity; 15,058,101 B, sha256 72081da8481170bc6d8fafa716455ee210b61a8cefed84c67fcbbf889a4c38cf).
 *
 * Verified ONNX I/O (parsed from the model protobuf, and re-read through the ORT C API by
 * native/tools/pose_detector_probe.cpp --io):
 *   - producer tf2onnx, opset 11, 148 nodes.
 *   - input  "input_1"    float32 [1, 224, 224, 3]  NHWC, RGB.
 *   - output "Identity"   float32 [1, 2254, 12]     regressors: box cx, cy, w, h, then 4 keypoints (x, y), all in
 *                                                    224-px input units relative to the anchor centre.
 *   - output "Identity_1" float32 [1, 2254, 1]      raw score logits (the graph ends Conv -> Transpose -> Reshape ->
 *                                                    Concat; there is NO Sigmoid, so sigmoid is applied here).
 *   - Normalization is NOT baked in: the first ops are Pad -> Transpose(NHWC->NCHW) -> Conv, with no Sub/Mul/Div on
 *     the input. The caller feeds RGB in [-1, 1] (MediaPipe pose_detection convention).
 *   - Output Concat order is stride 8 (28x28x2 = 1568), stride 16 (14x14x2 = 392), stride 32 (7x7x6 = 294) = 2254,
 *     the same order generate_ssd_anchors() produces.
 *
 * ORT ownership: the detector does not load onnxruntime.dll nor create an OrtEnv. It borrows the OrtApi/OrtEnv the
 * landmark backend (onnx_backend.hpp) already loaded, which must outlive it. Execution provider policy mirrors the
 * landmark backend: CPU EP in Session 0 (DirectML only if prefer_dml and the DLL exports the DML entry point).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../common/ipc_win32.hpp"
#include "hide_bodies.hpp"
#include "ort_threading.hpp"
#include "pose_detector_math.hpp"

namespace lpscam {

class PoseDetectorOnnx {
public:
    PoseDetectorOnnx() = default;
    ~PoseDetectorOnnx() { shutdown(); }

    PoseDetectorOnnx(const PoseDetectorOnnx&) = delete;
    PoseDetectorOnnx& operator=(const PoseDetectorOnnx&) = delete;

    bool available() const { return ready_; }
    bool uses_directml() const { return uses_dml_; }
    const std::string& input_name() const { return input_name_; }
    const std::vector<int64_t>& input_dims() const { return input_dims_; }
    const std::vector<std::string>& output_names() const { return output_names_; }
    const std::vector<std::vector<int64_t>>& output_dims() const { return output_dims_; }

    /// Borrows an already-loaded ORT (api + env). Returns false (detector unavailable) when the model is missing,
    /// the session cannot be created, or the model I/O does not match the expected detector contract.
    bool initialize(const OrtApi* ort, OrtEnv* env, bool prefer_dml) {
        shutdown();
        if (!ort || !env) return false;
        ort_ = ort;
        env_ = env;

        const std::wstring model_path = find_model_path();
        if (model_path.empty()) {
            service_log("[LPSCamDetector] pose_detection.onnx not found; person detector disabled.");
            shutdown();
            return false;
        }

        const uint64_t t0 = monotonic_us();
        uses_dml_ = false;
        if (prefer_dml && try_create_session(model_path, true)) {
            uses_dml_ = true;
        } else if (!try_create_session(model_path, false)) {
            service_log("[LPSCamDetector] Session creation failed; person detector disabled.");
            shutdown();
            return false;
        }

        if (!check_ok(ort_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_), "CreateCpuMemoryInfo") ||
            !introspect_model()) {
            service_log("[LPSCamDetector] Unexpected model I/O; person detector disabled.");
            shutdown();
            return false;
        }

        anchors_ = detector::generate_ssd_anchors();
        if (static_cast<int>(anchors_.size()) != detector::kNumAnchors) {
            shutdown();
            return false;
        }
        input_buf_.assign(static_cast<size_t>(detector::kInputSize) * detector::kInputSize * 3u, 0.0f);
        ready_ = true;
        service_log("[LPSCamDetector] Ready: provider=%s input=%s %s init=%.1f ms.",
                    uses_dml_ ? "DirectML" : "CPU", input_name_.c_str(), input_nchw_ ? "NCHW" : "NHWC",
                    static_cast<double>(monotonic_us() - t0) / 1000.0);
        return true;
    }

    void shutdown() {
        ready_ = false;
        uses_dml_ = false;
        if (ort_) {
            if (mem_info_) { ort_->ReleaseMemoryInfo(mem_info_); mem_info_ = nullptr; }
            if (session_)  { ort_->ReleaseSession(session_);     session_ = nullptr; }
        }
        ort_ = nullptr;
        env_ = nullptr;   // borrowed: never released here
        input_name_.clear();
        input_dims_.clear();
        output_names_.clear();
        output_dims_.clear();
        output_name_ptrs_.clear();
        idx_boxes_ = idx_scores_ = -1;
    }

    /*
     * Detects people on a single-eye YUY2 frame (w x h). Writes up to max_out (>= 1) detections sorted by score
     * (full-frame normalized boxes/keypoints + pixel ROI) and returns their count, or -1 on error.
     * out_ms = ORT Run time only (same convention as the landmark backend).
     */
    int detect_yuy2(const uint8_t* yuy2, int w, int h, float min_score, PersonDetection* out, int max_out,
                    float& out_ms, const HiddenBodies& hide = {}) {
        out_ms = 0.0f;
        return prepare(yuy2, w, h, hide) ? run_prepared(min_score, out, max_out, out_ms) : -1;
    }

    /// First half of detect_yuy2: the network input. The frame is not needed after it. `hide` = bodies that are already
    /// tracked: they are taken out of the picture.
    bool prepare(const uint8_t* yuy2, int w, int h, const HiddenBodies& hide = {}) {
        if (!ready_ || !yuy2 || w < 16 || h < 16) return false;
        preprocess_letterbox(yuy2, w, h);
        if (hide.count > 0) {
            constexpr size_t n = detector::kInputSize;
            const detector::Letterbox lb = detector::make_letterbox(w, h);
            const float scale = static_cast<float>(n) / lb.side, fw = static_cast<float>(w), fh = static_cast<float>(h);
            hide_bodies(hide, detector::kInputSize,
                        [&](float x, float y, float& X, float& Y) { X = (x * fw - lb.x0) * scale; Y = (y * fh - lb.y0) * scale; },
                        [&](int x, int y, int c) -> float& {
                            const size_t p = static_cast<size_t>(y) * n + static_cast<size_t>(x), k = static_cast<size_t>(c);
                            return input_buf_[input_nchw_ ? k * n * n + p : p * 3u + k];
                        });
        }
        frame_w_ = w;
        frame_h_ = h;
        return true;
    }

    /// Second half: the network on the prepared input. May run on another thread, never while prepare() does.
    int run_prepared(float min_score, PersonDetection* out, int max_out, float& out_ms) {
        out_ms = 0.0f;
        if (!ready_ || max_out <= 0 || !out) return -1;

        int64_t dims[4];
        if (input_nchw_) {
            dims[0] = 1; dims[1] = 3; dims[2] = detector::kInputSize; dims[3] = detector::kInputSize;
        } else {
            dims[0] = 1; dims[1] = detector::kInputSize; dims[2] = detector::kInputSize; dims[3] = 3;
        }
        OrtValue* in_tensor = nullptr;
        if (!check_ok(ort_->CreateTensorWithDataAsOrtValue(mem_info_, input_buf_.data(),
                                                           input_buf_.size() * sizeof(float), dims, 4,
                                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_tensor),
                      "CreateTensor")) {
            return -1;
        }
        const char* in_names[1] = { input_name_.c_str() };
        std::vector<OrtValue*> outs(output_name_ptrs_.size(), nullptr);
        const uint64_t t0 = monotonic_us();
        const bool run_ok = check_ok(ort_->Run(session_, nullptr, in_names, &in_tensor, 1, output_name_ptrs_.data(),
                                               output_name_ptrs_.size(), outs.data()), "Run");
        out_ms = static_cast<float>(monotonic_us() - t0) / 1000.0f;
        ort_->ReleaseValue(in_tensor);

        int count = -1;
        float* boxes = nullptr;
        float* scores = nullptr;
        if (run_ok && outs[idx_boxes_] && outs[idx_scores_] &&
            check_ok(ort_->GetTensorMutableData(outs[idx_boxes_], reinterpret_cast<void**>(&boxes))) &&
            check_ok(ort_->GetTensorMutableData(outs[idx_scores_], reinterpret_cast<void**>(&scores))) &&
            boxes && scores) {
            const auto dets = detector::postprocess(boxes, scores, anchors_, frame_w_, frame_h_, min_score, max_out);
            count = static_cast<int>(dets.size());
            for (int i = 0; i < count; ++i) out[i] = dets[static_cast<size_t>(i)];
        }
        for (auto* v : outs) { if (v) ort_->ReleaseValue(v); }
        return count;
    }

private:
    static bool file_exists(const std::wstring& p) {
        const DWORD attr = GetFileAttributesW(p.c_str());
        return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
    }

    static std::wstring get_exe_dir() {
        wchar_t buf[MAX_PATH] = {};
        const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return L"";
        std::wstring s(buf, n);
        const size_t pos = s.find_last_of(L"\\/");
        return (pos == std::wstring::npos) ? L"" : s.substr(0, pos);
    }

    static std::wstring get_env_w(const wchar_t* name) {
        wchar_t buf[MAX_PATH] = {};
        const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
        return (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : L"";
    }

    /// Same search order as the landmark model (onnx_backend.hpp find_model_path).
    static std::wstring find_model_path() {
        std::vector<std::wstring> cands;
        if (auto e = get_env_w(L"LPSCAM_DETECTOR_MODEL"); !e.empty()) cands.push_back(e);
        const std::wstring exe_dir = get_exe_dir();
        if (!exe_dir.empty()) {
            cands.push_back(exe_dir + L"\\models\\pose_detection.onnx");
            cands.push_back(exe_dir + L"\\..\\onnx_runtime\\models\\pose_detection.onnx");
        }
        if (auto sdk = get_env_w(L"LPSCAM_SDK_DIR"); !sdk.empty()) {
            cands.push_back(sdk + L"\\Runtime\\models\\pose_detection.onnx");
        }
        for (const auto& c : cands) {
            if (file_exists(c)) return c;
        }
        return L"";
    }

    bool check_ok(OrtStatus* st, const char* ctx = nullptr) {
        if (!st) return true;
        if (ctx && ort_ && ort_->GetErrorMessage) {
            service_log("[LPSCamDetector] %s failed: %s", ctx, ort_->GetErrorMessage(st));
        }
        ort_->ReleaseStatus(st);
        return false;
    }

    /// The DLL that owns the borrowed OrtApi table (needed only for the DirectML entry point).
    HMODULE ort_module() const {
        HMODULE mod = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(ort_), &mod)) {
            return nullptr;
        }
        return mod;
    }

    bool try_create_session(const std::wstring& model_path, bool use_dml) {
        OrtSessionOptions* opts = nullptr;
        if (!check_ok(ort_->CreateSessionOptions(&opts))) return false;
        ort_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);

        bool ep_ok = true;
        if (use_dml) {
            ort_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            ort_->DisableMemPattern(opts);
            ort_->SetIntraOpNumThreads(opts, 1);
            using FnAppendDml = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int);
            const HMODULE mod = ort_module();
            auto fn_dml = mod ? reinterpret_cast<FnAppendDml>(
                                    GetProcAddress(mod, "OrtSessionOptionsAppendExecutionProvider_DML"))
                              : nullptr;
            ep_ok = fn_dml && check_ok(fn_dml(opts, 0), "AppendExecutionProvider_DML");
        } else {
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            const int threads = std::clamp(static_cast<int>(si.dwNumberOfProcessors / 2u), 2, 4);
            ort_->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            ort_->EnableMemPattern(opts);
            ort_->EnableCpuMemArena(opts);
            ort_->SetIntraOpNumThreads(opts, threads);
            ort_->SetInterOpNumThreads(opts, 1);
            apply_ort_spin(ort_, opts, ort_spin_from_env(OrtSpin::Off), "[LPSCamDetector]");
        }

        OrtSession* sess = nullptr;
        if (ep_ok) {
            ep_ok = check_ok(ort_->CreateSession(env_, model_path.c_str(), opts, &sess),
                             use_dml ? "CreateSession(DirectML)" : "CreateSession(CPU)");
        }
        ort_->ReleaseSessionOptions(opts);
        if (ep_ok && sess) {
            session_ = sess;
            return true;
        }
        return false;
    }

    bool read_dims(OrtTypeInfo* ti, std::vector<int64_t>& dims) {
        dims.clear();
        const OrtTensorTypeAndShapeInfo* si = nullptr;
        size_t n = 0;
        if (!check_ok(ort_->CastTypeInfoToTensorInfo(ti, &si)) || !si) return false;
        if (!check_ok(ort_->GetDimensionsCount(si, &n)) || n == 0 || n > 8) return false;
        dims.assign(n, 0);
        return check_ok(ort_->GetDimensions(si, dims.data(), n));
    }

    bool introspect_model() {
        OrtAllocator* alloc = nullptr;
        if (!check_ok(ort_->GetAllocatorWithDefaultOptions(&alloc))) return false;
        size_t n_in = 0, n_out = 0;
        if (!check_ok(ort_->SessionGetInputCount(session_, &n_in)) || n_in != 1) return false;
        if (!check_ok(ort_->SessionGetOutputCount(session_, &n_out)) || n_out < 2) return false;

        char* raw = nullptr;
        if (!check_ok(ort_->SessionGetInputName(session_, 0, alloc, &raw))) return false;
        input_name_ = raw;
        (void)ort_->AllocatorFree(alloc, raw);

        OrtTypeInfo* in_ti = nullptr;
        bool in_ok = false;
        if (check_ok(ort_->SessionGetInputTypeInfo(session_, 0, &in_ti)) && in_ti) {
            if (read_dims(in_ti, input_dims_) && input_dims_.size() == 4) {
                const int64_t s = detector::kInputSize;
                if (input_dims_[1] == s && input_dims_[2] == s && input_dims_[3] == 3) {
                    input_nchw_ = false;
                    in_ok = true;
                } else if (input_dims_[1] == 3 && input_dims_[2] == s && input_dims_[3] == s) {
                    input_nchw_ = true;
                    in_ok = true;
                }
            }
            ort_->ReleaseTypeInfo(in_ti);
        }
        if (!in_ok) return false;

        for (size_t i = 0; i < n_out; ++i) {
            if (!check_ok(ort_->SessionGetOutputName(session_, i, alloc, &raw))) return false;
            output_names_.emplace_back(raw);
            (void)ort_->AllocatorFree(alloc, raw);
            std::vector<int64_t> dims;
            OrtTypeInfo* ti = nullptr;
            if (check_ok(ort_->SessionGetOutputTypeInfo(session_, i, &ti)) && ti) {
                read_dims(ti, dims);
                ort_->ReleaseTypeInfo(ti);
            }
            output_dims_.push_back(dims);
            if (dims.size() == 3 && dims[1] == detector::kNumAnchors) {
                if (dims[2] == detector::kNumCoords && idx_boxes_ < 0) idx_boxes_ = static_cast<int>(i);
                else if (dims[2] == 1 && idx_scores_ < 0) idx_scores_ = static_cast<int>(i);
            }
        }
        output_name_ptrs_.reserve(output_names_.size());
        for (const auto& s : output_names_) output_name_ptrs_.push_back(s.c_str());
        return idx_boxes_ >= 0 && idx_scores_ >= 0;
    }

    /// Letterbox (square side max(w, h) centred on the frame) -> 224x224 RGB in [-1, 1]; padding = -1.0, i.e. black
    /// pixels, as MediaPipe's ImageToTensorCalculator (BORDER_ZERO pads with 0 before mapping [0, 255] to [-1, 1]).
    /// Nearest-pixel sampling and the integer YUY2->RGB of onnx_backend.hpp (preprocess_yuy2_crop).
    void preprocess_letterbox(const uint8_t* yuy2, int w, int h) {
        const detector::Letterbox lb = detector::make_letterbox(w, h);
        const int n = detector::kInputSize;
        const float step = lb.side / static_cast<float>(n);
        const size_t plane = static_cast<size_t>(n) * n;
        constexpr float kInv255 = 1.0f / 255.0f;
        for (int dy = 0; dy < n; ++dy) {
            const int sy = static_cast<int>(std::floor(lb.y0 + (static_cast<float>(dy) + 0.5f) * step));
            for (int dx = 0; dx < n; ++dx) {
                const int sx = static_cast<int>(std::floor(lb.x0 + (static_cast<float>(dx) + 0.5f) * step));
                float r = -1.0f, g = -1.0f, b = -1.0f;   // letterbox band = black
                if (sx >= 0 && sy >= 0 && sx < w && sy < h) {
                    const uint32_t pair_x = static_cast<uint32_t>(sx) & ~1u;
                    const uint8_t* p = yuy2 + (static_cast<size_t>(sy) * static_cast<size_t>(w) + pair_x) * 2u;
                    const int yv = static_cast<int>((sx & 1) ? p[2] : p[0]);
                    const int uv = static_cast<int>(p[1]) - 128;
                    const int vv = static_cast<int>(p[3]) - 128;
                    const int ri = std::clamp(yv + ((359 * vv) >> 8), 0, 255);
                    const int gi = std::clamp(yv + ((-88 * uv - 183 * vv) >> 8), 0, 255);
                    const int bi = std::clamp(yv + ((454 * uv) >> 8), 0, 255);
                    r = static_cast<float>(ri) * kInv255 * 2.0f - 1.0f;
                    g = static_cast<float>(gi) * kInv255 * 2.0f - 1.0f;
                    b = static_cast<float>(bi) * kInv255 * 2.0f - 1.0f;
                }
                if (input_nchw_) {
                    const size_t idx = static_cast<size_t>(dy) * n + dx;
                    input_buf_[idx] = r;
                    input_buf_[plane + idx] = g;
                    input_buf_[2 * plane + idx] = b;
                } else {
                    const size_t idx = (static_cast<size_t>(dy) * n + dx) * 3u;
                    input_buf_[idx + 0u] = r;
                    input_buf_[idx + 1u] = g;
                    input_buf_[idx + 2u] = b;
                }
            }
        }
    }

    const OrtApi*   ort_      = nullptr;
    OrtEnv*         env_      = nullptr;   // borrowed
    OrtSession*     session_  = nullptr;
    OrtMemoryInfo*  mem_info_ = nullptr;
    bool            ready_    = false;
    bool            uses_dml_ = false;
    bool            input_nchw_ = false;
    int             frame_w_  = 0;         // frame that input_buf_ was made from
    int             frame_h_  = 0;

    std::string                        input_name_;
    std::vector<int64_t>               input_dims_;
    std::vector<std::string>           output_names_;
    std::vector<std::vector<int64_t>>  output_dims_;
    std::vector<const char*>           output_name_ptrs_;
    int                                idx_boxes_  = -1;
    int                                idx_scores_ = -1;
    std::vector<float>                 input_buf_;
    std::vector<detector::SsdAnchor>   anchors_;
};

} // namespace lpscam
