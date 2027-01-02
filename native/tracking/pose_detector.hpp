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
 * The detector uses the onnxruntime.dll that the landmark model (onnx_backend.hpp) has loaded, which must outlive it, and
 * runs on the processor, or on DirectML with prefer_dml when the DLL has it.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "hide_bodies.hpp"
#include "ort_settings.hpp"
#include "pose_detector_math.hpp"

namespace lpscam {

class PoseDetectorOnnx {
public:
    PoseDetectorOnnx() = default;
    ~PoseDetectorOnnx() { shutdown(); }

    PoseDetectorOnnx(const PoseDetectorOnnx&) = delete;
    PoseDetectorOnnx& operator=(const PoseDetectorOnnx&) = delete;

    bool available() const { return net_.ready(); }
    bool uses_directml() const { return uses_dml_; }
    const OrtNetwork& network() const { return net_; }

    /// Returns false (detector unavailable) when the model is missing, the session cannot be created, or the model is not
    /// the detector described above.
    bool initialize(const OrtLibrary& library, bool prefer_dml) {
        shutdown();
        const std::wstring model_path = find_ort_file(L"LPSCAM_DETECTOR_MODEL", L"models\\pose_detection.onnx");
        if (model_path.empty()) {
            service_log("[LPSCamDetector] pose_detection.onnx not found; person detector disabled.");
            return false;
        }

        const uint64_t t0 = monotonic_us();
        uses_dml_ = prefer_dml && net_.open(library, model_path, { .card = true });
        if (!uses_dml_) {
            const OrtNetwork::Device processor = ort_processor(OrtSpin::Off);
            if (!net_.open(library, model_path, processor)) {
                service_log("[LPSCamDetector] Session creation failed; person detector disabled.");
                return false;
            }
            service_log("[LPSCamDetector] CPU thread spin: %s", ort_spin_name(processor.spin));
        }

        boxes_  = find_output(detector::kNumCoords);
        scores_ = find_output(1);
        anchors_ = detector::generate_ssd_anchors();
        constexpr uint32_t n = detector::kInputSize;
        if (boxes_ < 0 || scores_ < 0 || net_.width() != n || net_.height() != n || anchors_.size() != static_cast<size_t>(detector::kNumAnchors)) {
            uses_dml_ = false;
            return net_.refuse("unexpected model I/O; person detector disabled");
        }
        service_log("[LPSCamDetector] Ready: provider=%s input=%s init=%.1f ms.", uses_dml_ ? "DirectML" : "CPU",
                    net_.input().name.c_str(), static_cast<double>(monotonic_us() - t0) / 1000.0);
        return true;
    }

    void shutdown() {
        net_.close();
        uses_dml_ = false;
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
        if (!available() || !yuy2 || w < 16 || h < 16) return false;
        preprocess_letterbox(yuy2, w, h);
        if (hide.count > 0) {
            constexpr size_t n = detector::kInputSize;
            const detector::Letterbox lb = detector::make_letterbox(w, h);
            const float scale = static_cast<float>(n) / lb.side, fw = static_cast<float>(w), fh = static_cast<float>(h);
            hide_bodies(hide, detector::kInputSize,
                        [&](float x, float y, float& X, float& Y) { X = (x * fw - lb.x0) * scale; Y = (y * fh - lb.y0) * scale; },
                        [&](int x, int y, int c) -> float& {
                            const size_t p = static_cast<size_t>(y) * n + static_cast<size_t>(x), k = static_cast<size_t>(c);
                            return net_.pixels()[p * net_.pixel_step() + k * net_.channel_step()];
                        });
        }
        frame_w_ = w;
        frame_h_ = h;
        return true;
    }

    /// Second half: the network on the prepared input. May run on another thread, never while prepare() does.
    int run_prepared(float min_score, PersonDetection* out, int max_out, float& out_ms) {
        out_ms = 0.0f;
        if (!available() || max_out <= 0 || !out) return -1;
        const bool good = net_.run();
        out_ms = net_.run_ms();
        const float* boxes = good ? net_.output(boxes_) : nullptr;
        const float* scores = good ? net_.output(scores_) : nullptr;
        if (!boxes || !scores) return -1;
        const auto dets = detector::postprocess(boxes, scores, anchors_, frame_w_, frame_h_, min_score, max_out);
        std::copy(dets.begin(), dets.end(), out);
        return static_cast<int>(dets.size());
    }

private:
    static void log(const char* line) { service_log("[LPSCamDetector] %s", line); }

    /// The output with `values` numbers for every anchor.
    int find_output(int64_t values) const {
        const auto& all = net_.outputs();
        const auto at = std::find_if(all.begin(), all.end(), [values](const OrtNetwork::Tensor& t) {
            return t.dims.size() == 3 && t.dims[1] == detector::kNumAnchors && t.dims[2] == values;
        });
        return at == all.end() ? -1 : static_cast<int>(at - all.begin());
    }

    /// Letterbox (square side max(w, h) centred on the frame) -> 224x224 RGB in [-1, 1]; padding = -1.0, i.e. black
    /// pixels, as MediaPipe's ImageToTensorCalculator (BORDER_ZERO pads with 0 before mapping [0, 255] to [-1, 1]).
    /// Nearest-pixel sampling and the integer YUY2->RGB of pose_network.hpp.
    void preprocess_letterbox(const uint8_t* yuy2, int w, int h) {
        const detector::Letterbox lb = detector::make_letterbox(w, h);
        const int n = detector::kInputSize;
        const float step = lb.side / static_cast<float>(n);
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
                float* px = net_.pixels() + static_cast<size_t>(dy * n + dx) * net_.pixel_step();
                px[0] = r;
                px[net_.channel_step()] = g;
                px[2u * net_.channel_step()] = b;
            }
        }
    }

    OrtNetwork                       net_{ log };
    bool                             uses_dml_ = false;
    int                              boxes_ = -1, scores_ = -1;    // outputs
    int                              frame_w_ = 0, frame_h_ = 0;   // the frame that the input was made from
    std::vector<detector::SsdAnchor> anchors_{};
};

} // namespace lpscam
