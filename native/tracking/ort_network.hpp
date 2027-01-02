/*
 * One network in ONNX Runtime that takes one picture: on the graphics card (DirectML) or on the processor.
 *
 * Under the landmark model (pose_network.hpp) and the person detector (pose_detector.hpp). Where the files are, which device
 * is tried first and what goes into a log is for the caller to decide: nothing in here searches, falls back or writes.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#ifndef ORT_API_MANUAL_INIT
#define ORT_API_MANUAL_INIT
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmacro-redefined"   // it has its own _In_reads_ and the like
#include <onnxruntime_c_api.h>
#pragma GCC diagnostic pop

#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lpscam {

/// What the processor threads of ONNX Runtime do while they wait. They busy-wait by default, also between two pictures,
/// which takes the processor from the game.
enum class OrtSpin {
    On,    // ONNX Runtime's default: busy for a while after a run as well
    Run,   // busy inside a run, asleep after it
    Off    // asleep also between the steps of one run
};

inline const char* ort_spin_name(OrtSpin s) { return s == OrtSpin::On ? "on" : s == OrtSpin::Run ? "run" : "off"; }

/// A loaded onnxruntime.dll and its environment. Networks made with it are closed first.
class OrtLibrary {
public:
    OrtLibrary() = default;
    ~OrtLibrary() { close(); }
    OrtLibrary(const OrtLibrary&) = delete;
    OrtLibrary& operator=(const OrtLibrary&) = delete;

    /// Takes the DLL over: close() frees it. So does a failure, with the reason in `error`.
    bool open(HMODULE dll, std::string& error) {
        close();
        dll_ = dll;
        const auto get_base = reinterpret_cast<const OrtApiBase* (ORT_API_CALL*)()>(symbol("OrtGetApiBase"));
        const OrtApiBase* base = get_base ? get_base() : nullptr;
        api_ = base && base->GetApi ? base->GetApi(17) : nullptr;
        if (!api_) {
            error = "onnxruntime.dll without version 17 of its API";
            close();
            return false;
        }
        if (OrtStatus* st = api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "LPSCam", &env_)) {
            error = std::string("CreateEnv failed: ") + api_->GetErrorMessage(st);
            api_->ReleaseStatus(st);
            close();
            return false;
        }
        return true;
    }

    void close() {
        if (env_) api_->ReleaseEnv(env_);
        if (dll_) FreeLibrary(dll_);
        env_ = nullptr;
        api_ = nullptr;
        dll_ = nullptr;
    }

    const OrtApi* api() const { return api_; }
    OrtEnv* env() const { return env_; }
    FARPROC symbol(const char* name) const { return dll_ ? GetProcAddress(dll_, name) : nullptr; }

private:
    HMODULE       dll_ = nullptr;
    const OrtApi* api_ = nullptr;
    OrtEnv*       env_ = nullptr;
};

/// Not for two threads at once. Different networks are independent, also on the same OrtLibrary.
class OrtNetwork {
public:
    struct Device {
        bool    card    = false;          // DirectML, otherwise the processor
        int     threads = 2;              // of the processor
        OrtSpin spin    = OrtSpin::Run;   // of those threads
    };
    struct Tensor {
        std::string          name{};
        std::vector<int64_t> dims{};
        /// How many numbers it holds; a size the model leaves open counts as 1.
        int64_t count() const {
            int64_t n = 1;
            for (const int64_t d : dims) n *= d > 0 ? d : 1;
            return n;
        }
    };
    using Log = void (*)(const char* line);

    explicit OrtNetwork(Log log = nullptr) : log_(log) {}   // `log` gets every failure, one line each
    ~OrtNetwork() { close(); }
    OrtNetwork(const OrtNetwork&) = delete;
    OrtNetwork& operator=(const OrtNetwork&) = delete;

    bool open(const OrtLibrary& library, const std::wstring& model, const Device& device) {
        close();
        ort_ = library.api();
        if (!ort_) return refuse("no onnxruntime.dll");
        // Some graphics cards take a network and then fail to run it: refused here, so that the caller can go on with the
        // processor
        if (create_session(library, model, device) && read_tensors() && make_input() && (!device.card || run())) return true;
        close();
        return false;
    }

    void close() {
        drop_outputs();
        if (in_)      ort_->ReleaseValue(in_);
        if (session_) ort_->ReleaseSession(session_);
        in_      = nullptr;
        session_ = nullptr;
        ort_     = nullptr;
        input_   = {};
        outputs_.clear();
        names_.clear();
        values_.clear();
        pixels_.clear();
    }

    bool ready() const { return session_ != nullptr; }
    const std::string& error() const { return error_; }   // the last one; stays after close()
    float run_ms() const { return run_ms_; }              // of the last run

    const Tensor& input() const { return input_; }
    const std::vector<Tensor>& outputs() const { return outputs_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }

    /// Channel `c` of pixel `p` (row after row) is pixels()[p * pixel_step() + c * channel_step()].
    float* pixels() { return pixels_.data(); }
    size_t pixel_step() const { return channels_first_ ? 1u : 3u; }
    size_t channel_step() const { return channels_first_ ? static_cast<size_t>(width_) * height_ : 1u; }

    /// pixels() through the network. False = it failed: error() says how.
    bool run() {
        drop_outputs();
        const char* const name = input_.name.c_str();
        const auto from = std::chrono::steady_clock::now();
        const bool good = ok(ort_->Run(session_, nullptr, &name, &in_, 1, names_.data(), names_.size(), values_.data()), "Run");
        run_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - from).count();
        return good;
    }

    /// Output `i` of the last run, the caller's until the next one. nullptr = there is none.
    float* output(int i) {
        void* data = nullptr;
        if (i < 0 || static_cast<size_t>(i) >= values_.size() || !values_[static_cast<size_t>(i)]) return nullptr;
        return ok(ort_->GetTensorMutableData(values_[static_cast<size_t>(i)], &data), "GetTensorMutableData") ? static_cast<float*>(data) : nullptr;
    }

    /// Closes it, because it is not the network that was expected. Always false.
    bool refuse(const char* why) {
        close();
        return failed(why);
    }

private:
    bool failed(std::string why) {
        error_ = std::move(why);
        if (log_) log_(error_.c_str());
        return false;
    }

    bool ok(OrtStatus* st, const char* what) {
        if (!st) return true;
        std::string why = std::string(what) + " failed: " + ort_->GetErrorMessage(st);
        ort_->ReleaseStatus(st);
        return failed(std::move(why));
    }

    bool create_session(const OrtLibrary& library, const std::wstring& model, const Device& device) {
        OrtSessionOptions* options = nullptr;
        if (!ok(ort_->CreateSessionOptions(&options), "CreateSessionOptions")) return false;
        // One that is refused leaves ONNX Runtime's default
        ok(ort_->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel");
        ok(ort_->SetSessionExecutionMode(options, ORT_SEQUENTIAL), "SetSessionExecutionMode");
        bool good = true;
        if (device.card) {
            ok(ort_->DisableMemPattern(options), "DisableMemPattern");   // DirectML asks for it
            ok(ort_->SetIntraOpNumThreads(options, 1), "SetIntraOpNumThreads");
            const auto append = reinterpret_cast<OrtStatus* (ORT_API_CALL*)(OrtSessionOptions*, int)>(library.symbol("OrtSessionOptionsAppendExecutionProvider_DML"));
            good = append ? ok(append(options, 0), "AppendExecutionProvider_DML") : failed("onnxruntime.dll without DirectML");
        } else {
            ok(ort_->EnableMemPattern(options), "EnableMemPattern");
            ok(ort_->EnableCpuMemArena(options), "EnableCpuMemArena");
            ok(ort_->SetIntraOpNumThreads(options, device.threads), "SetIntraOpNumThreads");
            ok(ort_->SetInterOpNumThreads(options, 1), "SetInterOpNumThreads");
            if (device.spin == OrtSpin::Run) ok(ort_->AddSessionConfigEntry(options, "session.force_spinning_stop", "1"), "session.force_spinning_stop");
            if (device.spin == OrtSpin::Off) ok(ort_->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"), "session.intra_op.allow_spinning");
        }
        good = good && ok(ort_->CreateSession(library.env(), model.c_str(), options, &session_), device.card ? "CreateSession(DirectML)" : "CreateSession(CPU)");
        ort_->ReleaseSessionOptions(options);
        return good && session_;
    }

    bool read_tensors() {
        OrtAllocator* memory = nullptr;
        size_t ins = 0, outs = 0;
        if (!ok(ort_->GetAllocatorWithDefaultOptions(&memory), "GetAllocatorWithDefaultOptions") ||
            !ok(ort_->SessionGetInputCount(session_, &ins), "SessionGetInputCount") || !ok(ort_->SessionGetOutputCount(session_, &outs), "SessionGetOutputCount")) return false;
        if (ins != 1 || outs == 0) return failed("not a network with one input");
        const auto read = [&](auto get_name, auto get_type, size_t i, Tensor& t) {
            char* name = nullptr;
            if (!ok((ort_->*get_name)(session_, i, memory, &name), "name of a tensor") || !name) return false;
            t.name = name;
            ok(ort_->AllocatorFree(memory, name), "AllocatorFree");
            OrtTypeInfo* type = nullptr;
            if (!ok((ort_->*get_type)(session_, i, &type), "type of a tensor") || !type) return false;
            const OrtTensorTypeAndShapeInfo* shape = nullptr;
            size_t n = 0;
            if (ok(ort_->CastTypeInfoToTensorInfo(type, &shape), "CastTypeInfoToTensorInfo") && shape && ok(ort_->GetDimensionsCount(shape, &n), "GetDimensionsCount")) {
                t.dims.resize(n);
                if (!ok(ort_->GetDimensions(shape, t.dims.data(), n), "GetDimensions")) t.dims.clear();
            }
            ort_->ReleaseTypeInfo(type);
            return true;
        };
        if (!read(&OrtApi::SessionGetInputName, &OrtApi::SessionGetInputTypeInfo, 0, input_)) return false;
        outputs_.resize(outs);
        for (size_t i = 0; i < outs; ++i) {
            if (!read(&OrtApi::SessionGetOutputName, &OrtApi::SessionGetOutputTypeInfo, i, outputs_[i])) return false;
        }
        for (const Tensor& t : outputs_) names_.push_back(t.name.c_str());
        values_.assign(outs, nullptr);
        return true;
    }

    // One tensor over pixels_, for every run
    bool make_input() {
        const auto& d = input_.dims;
        channels_first_ = d.size() == 4 && d[1] == 3;
        if (d.size() != 4 || (!channels_first_ && d[3] != 3)) return failed("not a network that takes a picture");
        const int64_t h = channels_first_ ? d[2] : d[1], w = channels_first_ ? d[3] : d[2];
        if (h < 1 || w < 1 || h > 4096 || w > 4096) return failed("a network that does not say how large its picture is");
        height_ = static_cast<uint32_t>(h);
        width_  = static_cast<uint32_t>(w);
        pixels_.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0.0f);
        const int64_t shape[4] = { 1, channels_first_ ? 3 : h, channels_first_ ? h : w, channels_first_ ? w : 3 };
        OrtMemoryInfo* where = nullptr;
        if (!ok(ort_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &where), "CreateCpuMemoryInfo")) return false;
        const bool good = ok(ort_->CreateTensorWithDataAsOrtValue(where, pixels_.data(), pixels_.size() * sizeof(float), shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_), "CreateTensor");
        ort_->ReleaseMemoryInfo(where);
        return good && in_;
    }

    void drop_outputs() {
        for (OrtValue*& v : values_) {
            if (v) ort_->ReleaseValue(v);
            v = nullptr;
        }
    }

    const Log                log_;
    const OrtApi*            ort_     = nullptr;   // OrtLibrary's
    OrtSession*              session_ = nullptr;
    OrtValue*                in_      = nullptr;   // over pixels_
    Tensor                   input_{};
    std::vector<Tensor>      outputs_{};
    std::vector<const char*> names_{};             // of outputs_
    std::vector<OrtValue*>   values_{};            // of the last run
    std::vector<float>       pixels_{};
    uint32_t                 width_ = 0u, height_ = 0u;
    bool                     channels_first_ = false;
    float                    run_ms_ = 0.0f;
    std::string              error_{};
};

} // namespace lpscam
