/*
 * Skalitz C++20 Engine — 320x240 Silhouette: Temporal Builder, Mask Refiner & Anatomical Fallback
 *
 *   - SilhouetteMaskBuilderCpp: the silhouette from the network's person probabilities, smoothed over time and split
 *     between touching dancers (skalitz.vision.body_mask.SilhouetteMaskBuilder.build_fast)
 *   - SilhouetteMaskRefinerCpp: per-frame cleanup of a binary mask, no temporal state: anatomical capsules when the
 *     mask is nearly empty, then 3x3 closing (pinholes) + opening (speckles). The builder's 4x4 blocks pass through
 *     it unchanged.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "../include/lpscam.h"
#include "vec3.hpp"

namespace skalitz {

/*
 * Person probability on the silhouette grid (80x60, row-major) from the landmark model's square crop: bilinear
 * samples at 320x240 (cv2.INTER_LINEAR geometry, 0 outside the crop), then 4x4 means (cv2.INTER_AREA), i.e. what
 * Python's fast mode reads from MediaPipe's full-picture mask. `crop` holds side x side probabilities.
 * `binary_320x240` (optional) gets 1 where the 320x240 sample is >= 0.38. `rot`: clockwise turn of the crop (radians).
 */
struct SilhouetteGrid {
    static constexpr int kW = 80;
    static constexpr int kH = 60;
    static constexpr int kN = kW * kH;
    static constexpr float kThreshold = 0.38f;
};

inline void crop_probability_to_grid(const float* crop, int side, uint32_t src_w, uint32_t src_h,
                                     float roi_x0, float roi_y0, float roi_side, float* grid_80x60,
                                     uint8_t* binary_320x240 = nullptr, float rot = 0.0f) {
    constexpr int W = static_cast<int>(LPSCAM_MASK_WIDTH), H = static_cast<int>(LPSCAM_MASK_HEIGHT);
    std::fill(grid_80x60, grid_80x60 + SilhouetteGrid::kN, 0.0f);
    if (binary_320x240) std::memset(binary_320x240, 0, LPSCAM_MASK_BYTES);
    if (!crop || side < 2 || !std::isfinite(roi_x0) || !std::isfinite(roi_y0) || !(roi_side >= 1.0f)) return;
    const double inv = side / static_cast<double>(roi_side);
    struct Tap { int i = -1; float f = 0.0f; };          // i = -1: outside the crop
    const auto tap = [&](double c) {
        Tap t;
        if (!(c >= 0.0 && c < side)) return t;
        const double s = c - 0.5;
        t.i = static_cast<int>(std::floor(s));
        t.f = static_cast<float>(s - t.i);
        if (t.i < 0) { t.i = 0; t.f = 0.0f; }
        if (t.i >= side - 1) { t.i = side - 2; t.f = 1.0f; }
        return t;
    };
    if (rot != 0.0f && std::isfinite(rot)) {
        const double c = std::cos(rot), s = std::sin(rot), half = 0.5 * side;
        const double px = static_cast<double>(src_w) / W, dx0 = 0.5 * px - (roi_x0 + 0.5 * roi_side);
        const double step_u = c * px * inv, step_v = -s * px * inv;   // crop position per mask column
        const float last = static_cast<float>(side - 1);
        for (int y = 0; y < H; ++y) {
            const double dy = (y + 0.5) * src_h / H - (roi_y0 + 0.5 * roi_side);
            const double u0 = (c * dx0 + s * dy) * inv + half, v0 = (c * dy - s * dx0) * inv + half;
            // Columns of this row that fall inside the crop
            double lo = 0.0, hi = W;
            const auto within = [&](double start, double step) {
                if (std::fabs(step) < 1e-9) { if (start < 0.0 || start >= side) hi = -1.0; return; }
                const double a = -start / step, b = (side - start) / step;
                lo = (std::max)(lo, (std::min)(a, b));
                hi = (std::min)(hi, (std::max)(a, b));
            };
            within(u0, step_u);
            within(v0, step_v);
            float* g = grid_80x60 + static_cast<size_t>(y / 4) * SilhouetteGrid::kW;
            uint8_t* b = binary_320x240 ? binary_320x240 + static_cast<size_t>(y) * W : nullptr;
            for (int x = static_cast<int>(std::ceil(lo)); x < hi; ++x) {
                const float u = std::clamp(static_cast<float>(u0 + step_u * x) - 0.5f, 0.0f, last);
                const float v = std::clamp(static_cast<float>(v0 + step_v * x) - 0.5f, 0.0f, last);
                const int ui = (std::min)(static_cast<int>(u), side - 2), vi = (std::min)(static_cast<int>(v), side - 2);
                const float uf = u - static_cast<float>(ui), vf = v - static_cast<float>(vi);
                const float* r0 = crop + static_cast<size_t>(vi) * side + ui;
                const float* r1 = r0 + side;
                const float p = (r0[0] * (1.0f - uf) + r0[1] * uf) * (1.0f - vf) + (r1[0] * (1.0f - uf) + r1[1] * uf) * vf;
                g[x / 4] += p * 0.0625f;
                if (b && p >= SilhouetteGrid::kThreshold) b[x] = 1u;
            }
        }
        return;
    }
    std::array<Tap, LPSCAM_MASK_WIDTH> tx;
    for (int x = 0; x < W; ++x) tx[static_cast<size_t>(x)] = tap(((x + 0.5) * src_w / W - roi_x0) * inv);
    for (int y = 0; y < H; ++y) {
        const Tap ty = tap(((y + 0.5) * src_h / H - roi_y0) * inv);
        if (ty.i < 0) continue;
        const float* r0 = crop + static_cast<size_t>(ty.i) * side;
        const float* r1 = r0 + side;
        float* g = grid_80x60 + static_cast<size_t>(y / 4) * SilhouetteGrid::kW;
        uint8_t* b = binary_320x240 ? binary_320x240 + static_cast<size_t>(y) * W : nullptr;
        for (int x = 0; x < W; ++x) {
            const Tap& t = tx[static_cast<size_t>(x)];
            if (t.i < 0) continue;
            const float top = r0[t.i] * (1.0f - t.f) + r0[t.i + 1] * t.f;
            const float bot = r1[t.i] * (1.0f - t.f) + r1[t.i + 1] * t.f;
            const float p = top * (1.0f - ty.f) + bot * ty.f;
            g[x / 4] += p * 0.0625f;
            if (b && p >= SilhouetteGrid::kThreshold) b[x] = 1u;
        }
    }
}

/*
 * SilhouetteMaskBuilderCpp: port of SilhouetteMaskBuilder.build_fast (segmentation_mode "fast", Python's default).
 * Temporal EMA of the 80x60 probabilities (0.82 new / 0.18 previous), threshold 0.38, a cut half-way between the
 * shoulder centres of overlapping dancers, 4x4 pixel blocks at 320x240. Owns one dancer's EMA: it moves with the
 * dancer in a slot swap and is reset when the slot is released.
 */
class SilhouetteMaskBuilderCpp {
public:
    static constexpr float kNew      = 0.82f;
    static constexpr float kPrev     = 0.18f;
    static constexpr int   kMinCells = 12;

    void reset() { has_ = false; }
    const std::array<float, SilhouetteGrid::kN>& ema() const { return ema_; }

    /*
     * Writes the silhouette (value `pid`, else 0) into `mask_320x240`. `my_cx` = this dancer's normalized shoulder
     * centre x, `others_cx` = the other dancers'; they are used only while `crowded`. Returns false, with a cleared
     * mask, when fewer than 12 cells are set: SilhouetteMaskRefinerCpp then draws the anatomical fallback.
     */
    bool build(const float* grid_80x60, double my_cx, const double* others_cx, int n_others, bool crowded,
               uint8_t* mask_320x240, uint8_t pid = 1u) {
        constexpr int gw = SilhouetteGrid::kW, gh = SilhouetteGrid::kH;
        for (size_t i = 0; i < ema_.size(); ++i) {
            const float p = std::isfinite(grid_80x60[i]) ? grid_80x60[i] : 0.0f;
            ema_[i] = has_ ? p * kNew + ema_[i] * kPrev : p;
        }
        has_ = true;

        int x_lo = 0, x_hi = gw;   // columns this dancer keeps
        for (int k = 0; crowded && k < n_others; ++k) {
            const double mid = 0.5 * (my_cx + others_cx[k]) * gw;
            if (!std::isfinite(mid) || std::fabs(mid) > 1e6) continue;
            const int split = static_cast<int>(std::nearbyint(mid));
            if (my_cx < others_cx[k] && split >= 0 && split < gw) x_hi = (std::min)(x_hi, split);
            else if (my_cx > others_cx[k] && split > 0 && split <= gw) x_lo = (std::max)(x_lo, split);
        }

        std::memset(mask_320x240, 0, LPSCAM_MASK_BYTES);
        int cells = 0;
        for (int y = 0; y < gh; ++y) {
            const float* row = ema_.data() + static_cast<size_t>(y) * gw;
            uint8_t* out = mask_320x240 + static_cast<size_t>(y) * 4u * LPSCAM_MASK_WIDTH;
            for (int x = x_lo; x < x_hi; ++x) {
                if (!(row[x] >= SilhouetteGrid::kThreshold)) continue;
                std::memset(out + static_cast<size_t>(x) * 4u, pid, 4u);
                ++cells;
            }
            for (int r = 1; r < 4; ++r) std::memcpy(out + static_cast<size_t>(r) * LPSCAM_MASK_WIDTH, out, LPSCAM_MASK_WIDTH);
        }
        if (cells >= kMinCells) return true;
        std::memset(mask_320x240, 0, LPSCAM_MASK_BYTES);
        return false;
    }

private:
    bool has_ = false;
    std::array<float, SilhouetteGrid::kN> ema_{};
};

class SilhouetteMaskRefinerCpp {
public:
    static constexpr int kW = static_cast<int>(LPSCAM_MASK_WIDTH);
    static constexpr int kH = static_cast<int>(LPSCAM_MASK_HEIGHT);
    static constexpr size_t kN = LPSCAM_MASK_BYTES;

    /// Fewer lit pixels than the builder's 12 cells of 4x4: no usable segmentation.
    static constexpr int kMinPixels = SilhouetteMaskBuilderCpp::kMinCells * 16;

    void reset() {}   // stateless between frames

    void refine(
        const LPSCamBodySlot& slot,
        uint8_t* mask_320x240,
        uint8_t player_id = 1u
    ) {
        if (!mask_320x240) return;

        if (!slot.tracked) {
            std::memset(mask_320x240, 0, kN);
            return;
        }

        // 1. Copy binary foreground for player_id
        for (size_t i = 0; i < kN; ++i) {
            work_a_[i] = (mask_320x240[i] > 0u) ? 1u : 0u;
        }

        // 2. If raw ONNX mask is very sparse (< 192 px) despite tracked skeleton, synthesize anatomical capsules
        int fg_count = 0;
        for (size_t i = 0; i < kN; ++i) fg_count += work_a_[i];
        if (fg_count < kMinPixels) {
            draw_anatomical_fallback(slot, work_a_.data());
        }

        // 3. Morphological close (dilate 3x3 -> erode 3x3) to heal pinholes
        morph_3x3(work_a_.data(), work_b_.data(), /*dilate=*/true);
        morph_3x3(work_b_.data(), work_a_.data(), /*dilate=*/false);

        // 4. Morphological open (erode 3x3 -> dilate 3x3) to drop isolated speckles
        morph_3x3(work_a_.data(), work_b_.data(), /*dilate=*/false);
        morph_3x3(work_b_.data(), work_a_.data(), /*dilate=*/true);

        for (size_t i = 0; i < kN; ++i) mask_320x240[i] = work_a_[i] ? player_id : 0u;
    }

private:
    /* 3x3 dilate / erode; pixels outside the image are ignored, as cv2.morphologyEx does by default. */
    static void morph_3x3(const uint8_t* src, uint8_t* dst, bool dilate) {
        for (int y = 0; y < kH; ++y) {
            const uint8_t* r1 = src + static_cast<size_t>(y) * kW;
            const uint8_t* r0 = y > 0 ? r1 - kW : r1;
            const uint8_t* r2 = y < kH - 1 ? r1 + kW : r1;
            uint8_t* out = dst + static_cast<size_t>(y) * kW;
            uint8_t col[kW];
            if (dilate) {
                for (int x = 0; x < kW; ++x) col[x] = r0[x] | r1[x] | r2[x];
                out[0] = col[0] | col[1];
                for (int x = 1; x < kW - 1; ++x) out[x] = col[x - 1] | col[x] | col[x + 1];
                out[kW - 1] = col[kW - 2] | col[kW - 1];
            } else {
                for (int x = 0; x < kW; ++x) col[x] = r0[x] & r1[x] & r2[x];
                out[0] = col[0] & col[1];
                for (int x = 1; x < kW - 1; ++x) out[x] = col[x - 1] & col[x] & col[x + 1];
                out[kW - 1] = col[kW - 2] & col[kW - 1];
            }
        }
    }

    static void draw_capsule(uint8_t* buf, float x0, float y0, float x1, float y1, float radius) {
        const float dx = x1 - x0;
        const float dy = y1 - y0;
        const float len2 = dx * dx + dy * dy;
        const float r2 = radius * radius;
        const int min_x = std::clamp(static_cast<int>(std::floor((std::min)(x0, x1) - radius)), 0, kW - 1);
        const int max_x = std::clamp(static_cast<int>(std::ceil((std::max)(x0, x1) + radius)), 0, kW - 1);
        const int min_y = std::clamp(static_cast<int>(std::floor((std::min)(y0, y1) - radius)), 0, kH - 1);
        const int max_y = std::clamp(static_cast<int>(std::ceil((std::max)(y0, y1) + radius)), 0, kH - 1);
        for (int y = min_y; y <= max_y; ++y) {
            uint8_t* row = buf + static_cast<size_t>(y) * kW;
            for (int x = min_x; x <= max_x; ++x) {
                const float px = static_cast<float>(x) - x0;
                const float py = static_cast<float>(y) - y0;
                float t = (len2 > 1e-4f) ? std::clamp((px * dx + py * dy) / len2, 0.0f, 1.0f) : 0.0f;
                const float cx = px - t * dx;
                const float cy = py - t * dy;
                if (cx * cx + cy * cy <= r2) row[x] = 1u;
            }
        }
    }

    static void draw_anatomical_fallback(const LPSCamBodySlot& slot, uint8_t* buf) {
        auto pt = [&](int i, float& x, float& y) -> bool {
            if (slot.landmarks[i].visibility < 0.30f) return false;
            x = slot.landmarks[i].x * static_cast<float>(kW);
            y = slot.landmarks[i].y * static_cast<float>(kH);
            return true;
        };

        float lsx, lsy, rsx, rsy;
        float sh_w = 34.0f;
        if (pt(lm::LEFT_SHOULDER, lsx, lsy) && pt(lm::RIGHT_SHOULDER, rsx, rsy)) {
            sh_w = (std::max)(12.0f, std::hypot(rsx - lsx, rsy - lsy));
            // Torso spine capsule
            float lhx, lhy, rhx, rhy;
            if (pt(lm::LEFT_HIP, lhx, lhy) && pt(lm::RIGHT_HIP, rhx, rhy)) {
                draw_capsule(buf, 0.5f * (lsx + rsx), 0.5f * (lsy + rsy), 0.5f * (lhx + rhx), 0.5f * (lhy + rhy), sh_w * 0.44f);
            }
        }

        float nx, ny;
        if (pt(lm::NOSE, nx, ny)) {
            draw_capsule(buf, nx, ny, nx, ny, (std::max)(6.0f, sh_w * 0.24f));
        }

        struct Limb { int a; int b; float frac; };
        static constexpr Limb kLimbs[] = {
            { lm::LEFT_SHOULDER,  lm::LEFT_ELBOW,  0.14f },
            { lm::LEFT_ELBOW,     lm::LEFT_WRIST,  0.11f },
            { lm::RIGHT_SHOULDER, lm::RIGHT_ELBOW, 0.14f },
            { lm::RIGHT_ELBOW,    lm::RIGHT_WRIST, 0.11f },
            { lm::LEFT_HIP,       lm::LEFT_KNEE,   0.17f },
            { lm::LEFT_KNEE,      lm::LEFT_ANKLE,  0.13f },
            { lm::RIGHT_HIP,      lm::RIGHT_KNEE,  0.17f },
            { lm::RIGHT_KNEE,     lm::RIGHT_ANKLE, 0.13f }
        };
        for (const auto& l : kLimbs) {
            float ax, ay, bx, by;
            if (pt(l.a, ax, ay) && pt(l.b, bx, by)) {
                draw_capsule(buf, ax, ay, bx, by, (std::max)(3.5f, sh_w * l.frac));
            }
        }
    }

    std::array<uint8_t, kN> work_a_{};
    std::array<uint8_t, kN> work_b_{};
};

} // namespace skalitz
