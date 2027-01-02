/*
 * BlazePose Full (pose_landmark_full.onnx): one square of a YUY2 picture in, the person in it out.
 *
 * Shared by the service (onnx_backend.hpp) and the webcam. Which square, and what to make of the answer, is up to them.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

#include "../include/lpscam.h"
#include "../skalitz_cpp/silhouette_mask.hpp"
#include "hide_bodies.hpp"
#include "ort_network.hpp"
#include "track_roi_state.hpp"

namespace lpscam {

struct PoseLook {
    bool           detected   = false;   // there is somebody; without, only score and infer_ms are filled
    float          score      = 0.0f;    // 0..1, how sure the network is of that
    float          infer_ms   = 0.0f;
    LPSCamBodySlot slot{};               // the points, in the picture (0..1) and in metres (+Y up), and the box around them
    float          axis[4]    = {};      // the model's own crop points (see TrackRoiState::axis)
    bool           mask_valid = false;   // add_mask() did its part
    std::array<float, skalitz::SilhouetteGrid::kN> mask_grid{};   // how sure it is of a person in every part of the picture
};

class PoseNetwork {
public:
    explicit PoseNetwork(OrtNetwork::Log log = nullptr) : net_(log) {}

    bool open(const OrtLibrary& library, const std::wstring& model, const OrtNetwork::Device& device) {
        if (!net_.open(library, model, device)) return false;
        const auto find = [this](int64_t count) {
            const auto& all = net_.outputs();
            const auto at = std::find_if(all.begin(), all.end(), [count](const OrtNetwork::Tensor& t) { return t.count() == count; });
            return at == all.end() ? -1 : static_cast<int>(at - all.begin());
        };
        points_ = find(39 * 5);
        score_  = find(1);
        mask_   = find(kMaskSide * kMaskSide);
        metres_ = find(39 * 3);
        return points_ >= 0 || net_.refuse("not the BlazePose landmark model");
    }
    void close() { net_.close(); }

    bool ready() const { return net_.ready(); }
    bool has_mask() const { return mask_ >= 0; }
    const OrtNetwork& network() const { return net_; }

    /// Looks for a person in the square `roi`, with `hide` (other people) taken out of it. False = the network failed.
    bool look(const uint8_t* yuy2, uint32_t w, uint32_t h, const RoiSquare& roi, PoseLook& out, const HiddenBodies& hide = {}) {
        out      = {};
        roi_     = roi;
        cos_     = std::cos(roi.rot);
        sin_     = std::sin(roi.rot);
        width_   = w;
        height_  = h;
        sample(yuy2);
        if (hide.count > 0 && net_.width() == net_.height()) take_out(hide);
        const bool good = net_.run();
        out.infer_ms = net_.run_ms();
        if (!good) return false;

        // The model ends in a sigmoid: a second one would find somebody in an empty room
        const float* score = net_.output(score_);
        out.score = score && std::isfinite(*score) ? std::clamp(*score, 0.0f, 1.0f) : 0.0f;
        const float* points = net_.output(points_);
        if (out.score < kSomebody || !points) return true;
        out.detected            = true;
        out.slot.tracked        = 1u;
        out.slot.depth_source   = LPSCAM_DEPTH_MONOCULAR;
        out.slot.presence_score = out.score;
        read_points(points, out.slot);
        if (const float* metres = net_.output(metres_)) read_metres(metres, out.slot);
        // Points 33 and 34: where the next crop goes and how it turns
        to_picture(points + 33 * 5, out.axis[0], out.axis[1]);
        to_picture(points + 34 * 5, out.axis[2], out.axis[3]);
        out.axis[2] -= out.axis[0];
        out.axis[3] -= out.axis[1];
        return true;
    }

    /// The silhouette of the last look(): in out.mask_grid, and as a 320x240 mask of ones when asked for.
    void add_mask(PoseLook& out, uint8_t* mask_320x240 = nullptr) {
        float* mask = net_.output(mask_);
        if (!mask) return;
        if (is_logits(mask)) sigmoid(mask);   // the activation MediaPipe applies before resizing
        skalitz::crop_probability_to_grid(mask, kMaskSide, width_, height_, roi_.cx - roi_.side * 0.5f, roi_.cy - roi_.side * 0.5f,
                                          roi_.side, out.mask_grid.data(), mask_320x240, roi_.rot);
        out.mask_valid = true;
    }

private:
    static constexpr float  kSomebody = 0.45f;
    static constexpr int    kMaskSide = 256;
    static constexpr size_t kMaskSize = static_cast<size_t>(kMaskSide) * kMaskSide;

    static float sigmoid(float x) {
        if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
        const float e = std::exp(x);
        return e / (1.0f + e);
    }

    // A point of the crop, in its pixels -> pixels of the picture
    void to_picture(const float* p, float& x, float& y) const {
        const float u = (p[0] * (1.0f / static_cast<float>(net_.width())) - 0.5f) * roi_.side;
        const float v = (p[1] * (1.0f / static_cast<float>(net_.height())) - 0.5f) * roi_.side;
        x = roi_.cx + cos_ * u - sin_ * v;
        y = roi_.cy + sin_ * u + cos_ * v;
    }

    void read_points(const float* p, LPSCamBodySlot& slot) const {
        const float per_w = 1.0f / static_cast<float>(width_), per_h = 1.0f / static_cast<float>(height_);
        float x0 = 1.0f, y0 = 1.0f, x1 = 0.0f, y1 = 0.0f;
        for (LPSCamLandmark& l : slot.landmarks) {
            float x = 0.0f, y = 0.0f;
            to_picture(p, x, y);
            l.x          = x * per_w;
            l.y          = y * per_h;
            l.z          = (p[2] * (1.0f / static_cast<float>(net_.width()))) * (roi_.side * per_w);
            l.visibility = sigmoid(p[3]);
            l.presence   = sigmoid(p[4]);
            p += 5;
            if (l.visibility <= 0.25f) continue;
            x0 = (std::min)(x0, std::clamp(l.x, 0.0f, 1.0f));
            y0 = (std::min)(y0, std::clamp(l.y, 0.0f, 1.0f));
            x1 = (std::max)(x1, std::clamp(l.x, 0.0f, 1.0f));
            y1 = (std::max)(y1, std::clamp(l.y, 0.0f, 1.0f));
        }
        const bool empty = x1 <= x0 || y1 <= y0;
        slot.bbox[0] = empty ? 0.2f : x0;
        slot.bbox[1] = empty ? 0.1f : y0;
        slot.bbox[2] = empty ? 0.8f : x1;
        slot.bbox[3] = empty ? 0.9f : y1;
    }

    void read_metres(const float* p, LPSCamBodySlot& slot) const {
        for (auto& l : slot.world_landmarks) {
            l.x = cos_ * p[0] - sin_ * p[1];   // upright in the crop
            l.y = -(sin_ * p[0] + cos_ * p[1]);
            l.z = p[2];
            p += 3;
        }
    }

    // The square of the picture as the network's input: RGB in 0..1, nearest pixel, black outside the picture
    void sample(const uint8_t* yuy2) {
        // value + 384 -> held to 0..255, divided by 255 (the colour terms stay within -361..616)
        static const auto kUnit = [] {
            std::array<float, 1024> t{};
            for (int i = 0; i < 1024; ++i) t[static_cast<size_t>(i)] = static_cast<float>(std::clamp(i - 384, 0, 255)) * (1.0f / 255.0f);
            return t;
        }();
        const uint32_t w = net_.width(), h = net_.height();
        const size_t step = net_.pixel_step(), green = net_.channel_step(), blue = 2u * green;
        const float du = roi_.side / static_cast<float>(w), dv = roi_.side / static_cast<float>(h);
        const float right = static_cast<float>(width_), bottom = static_cast<float>(height_);
        for (uint32_t dy = 0; dy < h; ++dy) {
            const float v = (static_cast<float>(dy) + 0.5f) * dv - 0.5f * roi_.side, u0 = 0.5f * du - 0.5f * roi_.side;
            const float x0 = roi_.cx + cos_ * u0 - sin_ * v, y0 = roi_.cy + sin_ * u0 + cos_ * v;
            float* out = net_.pixels() + static_cast<size_t>(dy) * w * step;
            for (uint32_t dx = 0; dx < w; ++dx, out += step) {
                const float k = static_cast<float>(static_cast<int>(dx)), sx = x0 + k * (cos_ * du), sy = y0 + k * (sin_ * du);
                if (!(sx >= 0.0f && sy >= 0.0f && sx < right && sy < bottom)) {
                    out[0] = out[green] = out[blue] = 0.0f;
                    continue;
                }
                const uint32_t x = static_cast<uint32_t>(static_cast<int>(sx));
                const uint8_t* p = yuy2 + (static_cast<size_t>(static_cast<int>(sy)) * width_ + (x & ~1u)) * 2u;
                const int y = p[(x & 1u) * 2u] + 384, cb = static_cast<int>(p[1]) - 128, cr = static_cast<int>(p[3]) - 128;
                out[0]     = kUnit[static_cast<size_t>(y + ((359 * cr) >> 8))];
                out[green] = kUnit[static_cast<size_t>(y + ((-88 * cb - 183 * cr) >> 8))];
                out[blue]  = kUnit[static_cast<size_t>(y + ((454 * cb) >> 8))];
            }
        }
    }

    void take_out(const HiddenBodies& hide) {
        const float side = static_cast<float>(net_.width()), scale = side / roi_.side;
        const float fw = static_cast<float>(width_), fh = static_cast<float>(height_);
        hide_bodies(hide, static_cast<int>(net_.width()),
                    [&](float x, float y, float& X, float& Y) {
                        const float dx = (x * fw - roi_.cx) * scale, dy = (y * fh - roi_.cy) * scale;
                        X = cos_ * dx + sin_ * dy + 0.5f * side;
                        Y = cos_ * dy - sin_ * dx + 0.5f * side;
                    },
                    [&](int x, int y, int c) -> float& {
                        const size_t p = static_cast<size_t>(y) * net_.width() + static_cast<size_t>(x);
                        return net_.pixels()[p * net_.pixel_step() + static_cast<size_t>(c) * net_.channel_step()];
                    });
    }

    // The mask comes as raw numbers or as probabilities, depending on how the model was exported
    static bool is_logits(const float* mask) {
        for (size_t i = 0; i < kMaskSize; i += 31u) {
            if (mask[i] < -0.05f || mask[i] > 1.05f) return true;
        }
        return false;
    }

    // By table, in steps of 1/128 with a straight line between them (off by 1e-6 at most): 65536 calls of exp() take ~8 ms
    static void sigmoid(float* mask) {
        static constexpr int kHalf = 12 * 128;
        static const auto kTable = [] {
            std::array<float, 2 * kHalf + 2> t{};
            for (size_t i = 0; i < t.size(); ++i) t[i] = static_cast<float>(1.0 / (1.0 + std::exp(-(static_cast<double>(i) - kHalf) / 128.0)));
            return t;
        }();
        for (size_t i = 0; i < kMaskSize; ++i) {
            const float x = std::isfinite(mask[i]) ? std::clamp(mask[i], -12.0f, 12.0f) : -12.0f;
            const float p = (x + 12.0f) * 128.0f;
            const int   k = static_cast<int>(p);
            const float a = kTable[static_cast<size_t>(k)], b = kTable[static_cast<size_t>(k) + 1u];
            mask[i] = a + (b - a) * (p - static_cast<float>(k));
        }
    }

    OrtNetwork net_;
    int        points_ = -1, score_ = -1, mask_ = -1, metres_ = -1;   // outputs: 39 points x (x, y, z, visibility, presence), 1, 256 x 256, 39 x 3

    // Of the last look()
    RoiSquare  roi_{};
    float      cos_ = 1.0f, sin_ = 0.0f;
    uint32_t   width_ = 0u, height_ = 0u;
};

} // namespace lpscam
