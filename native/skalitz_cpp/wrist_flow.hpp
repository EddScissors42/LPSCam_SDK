/*
 * Skalitz C++20 Engine — Wrist Optical Flow (L/R un-swap + blurred-wrist XY assist) directly on YUY2
 *
 * Port of `skalitz.kinematics.arm_surgery.WristOpticalFlowTracker.refine` and of the colour evidence it reads,
 * `skalitz.kinematics.body_cache.BodyAppearanceSignature` (+ the arms-open capture gate of `observe_a_pose`).
 *
 * Per detection:
 *   gate  calm frame (both wrists conf >= 0.65, apart >= 0.18, jump <= 0.10): only a 320 px luma snapshot is kept
 *   1A    both wrists tracked from the previous image (PyrLK, forward-backward error <= 3 px) say the network
 *         exchanged left and right -> elbow, wrist and hand are exchanged back
 *   1B    a weak or fast wrist (conf < 0.50, < 0.58 when it moved >= 4 px) is pulled toward its tracked pixel
 *   slip  a weak wrist inside the torso box whose colour is shirt, not hand, counts as conf 0.32 and, without a
 *         valid track, is nudged toward the nearest hand-coloured blob
 *
 * Images: Python works on the green channel of the BGR frame. The same bytes are rebuilt here from YUY2 (OpenCV
 * BT.601 integer formula), only for the pixels needed: 1280x800 -> 640x400 (2x2 mean, Python `sample_bgr`) ->
 * 320x200 (2x2 mean; every second pixel for the calm-frame snapshot). Supported widths: 1280, 640, 320 (the
 * camera's modes). `PyrLkCpp` is cv2.calcOpticalFlowPyrLK for winSize 15x15, maxLevel 2, 10 iterations / 0.03,
 * minEigThreshold 1e-4, BORDER_REFLECT_101 (same fixed-point weights).
 *
 * Frame: `refine` works on Kinect-25 joints in the PYTHON frame (x_py = -x_cpp, metres), `refine_blazepose_33`
 * wraps it for the C++ world landmarks. 2D landmarks are normalised [0..1] of the raw, un-mirrored image.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define SKALITZ_WRIST_FLOW_SSE2 1
#endif

#include "vec3.hpp"

namespace skalitz {

/* Round half to even, like Python round() and OpenCV cvRound(). */
inline int round_half_even(double v) { return static_cast<int>(std::nearbyint(v)); }

/* One native YUY2 plane (width * 2 bytes per row), read as the images the Python engine derives from it. */
class YuyViewCpp {
public:
    static constexpr int kFlowW    = 320;
    static constexpr int kMaxFlowH = 240;

    YuyViewCpp() = default;
    YuyViewCpp(const uint8_t* yuy2, uint32_t width, uint32_t height) {
        if (!yuy2) return;
        if (width != 1280u && width != 640u && width != 320u) return;
        const uint32_t s = width / 320u;
        if (height < 32u * s || height > static_cast<uint32_t>(kMaxFlowH) * s || height % (2u * s) != 0u) return;
        data_ = yuy2;
        w_ = static_cast<int>(width);
        h_ = static_cast<int>(height);
        flow_div_ = static_cast<int>(s);
        sample_div_ = (width == 1280u) ? 2 : 1;
    }

    bool valid() const { return data_ != nullptr; }
    int flow_h() const { return h_ / flow_div_; }
    int sample_w() const { return w_ / sample_div_; }   // Python sample_bgr size (infer_max_w = 640)
    int sample_h() const { return h_ / sample_div_; }

    /* BGR of one pixel of the 640-wide sample image. */
    void sample_bgr(int sx, int sy, int& b, int& g, int& r) const {
        if (sample_div_ == 1) {
            pixel_bgr(sx, sy, b, g, r);
            return;
        }
        int sb = 2, sg = 2, sr = 2;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                int pb = 0, pg = 0, pr = 0;
                pixel_bgr(2 * sx + dx, 2 * sy + dy, pb, pg, pr);
                sb += pb; sg += pg; sr += pr;
            }
        }
        b = sb >> 2; g = sg >> 2; r = sr >> 2;
    }

    /* 320-wide area-averaged green plane (Python `_extract_luma_320` of the sample image). */
    void extract_luma(uint8_t* out) const {
        alignas(16) uint8_t full[4][1280];
        alignas(16) uint8_t half[2][640];
        const int fh = flow_h();
        const size_t stride = static_cast<size_t>(w_) * 2u;
        for (int y = 0; y < fh; ++y) {
            const uint8_t* src = data_ + static_cast<size_t>(y) * static_cast<size_t>(flow_div_) * stride;
            uint8_t* dst = out + static_cast<size_t>(y) * kFlowW;
            if (flow_div_ == 1) {
                green_row(src, kFlowW, dst);
            } else if (flow_div_ == 2) {
                green_row(src, 640, full[0]);
                green_row(src + stride, 640, full[1]);
                halve(full[0], full[1], kFlowW, dst);
            } else {
                for (int k = 0; k < 4; ++k) green_row(src + static_cast<size_t>(k) * stride, 1280, full[k]);
                halve(full[0], full[1], 640, half[0]);
                halve(full[2], full[3], 640, half[1]);
                halve(half[0], half[1], kFlowW, dst);
            }
        }
    }

    /* 320-wide decimated green plane (Python `_snapshot_luma_fast`: every second pixel of the sample image). */
    void extract_snapshot(uint8_t* out) const {
        alignas(16) uint8_t packed[1280];
        alignas(16) uint8_t g[2][640];
        const int fh = flow_h();
        const size_t stride = static_cast<size_t>(w_) * 2u;
        for (int y = 0; y < fh; ++y) {
            const uint8_t* src = data_ + static_cast<size_t>(y) * static_cast<size_t>(flow_div_) * stride;
            uint8_t* dst = out + static_cast<size_t>(y) * kFlowW;
            if (flow_div_ == 1) {
                green_row(src, kFlowW, dst);
            } else if (flow_div_ == 2) {
                green_row(src, 640, g[0]);
                for (int x = 0; x < kFlowW; ++x) dst[x] = g[0][2 * x];
            } else {
                // Sample pixel (2x, 2y) is the 2x2 mean over one YUY2 macropixel on two rows
                for (int k = 0; k < 2; ++k) {
                    even_macropixels(src + static_cast<size_t>(k) * stride, packed);
                    green_row(packed, 640, g[k]);
                }
                halve(g[0], g[1], kFlowW, dst);
            }
        }
    }

private:
    // OpenCV YUV2BGR (BT.601, 20-bit fixed point)
    static constexpr int kCy = 1220542, kCub = 2116026, kCug = -409993, kCvg = -852492, kCvr = 1673527;
    static constexpr int kRound = 1 << 19;

    static int sat8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

    void pixel_bgr(int x, int y, int& b, int& g, int& r) const {
        const uint8_t* m = data_ + static_cast<size_t>(y) * static_cast<size_t>(w_) * 2u + static_cast<size_t>(x / 2) * 4u;
        const int yy = (std::max)(0, static_cast<int>(m[(x & 1) * 2]) - 16) * kCy;
        const int u = static_cast<int>(m[1]) - 128;
        const int v = static_cast<int>(m[3]) - 128;
        b = sat8((yy + kRound + kCub * u) >> 20);
        g = sat8((yy + kRound + kCug * u + kCvg * v) >> 20);
        r = sat8((yy + kRound + kCvr * v) >> 20);
    }

    /* Green of a row of n pixels (n a multiple of 16). */
    static void green_row(const uint8_t* yuy2, int n, uint8_t* out) {
        int x = 0;
#if defined(SKALITZ_WRIST_FLOW_SSE2)
        // 20-bit coefficients split as 128 * hi + lo so that pmaddwd gives the exact 32-bit products
        const __m128i lo8 = _mm_set1_epi16(0x00FF), y16 = _mm_set1_epi16(16), c128 = _mm_set1_epi16(128);
        const __m128i ky = _mm_set_epi16(62, 9535, 62, 9535, 62, 9535, 62, 9535);
        const __m128i kuv_hi = _mm_set_epi16(-6660, -3203, -6660, -3203, -6660, -3203, -6660, -3203);
        const __m128i kuv_lo = _mm_set_epi16(-12, -9, -12, -9, -12, -9, -12, -9);
        const __m128i rnd = _mm_set1_epi32(kRound);
        auto eight = [&](const uint8_t* p) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const __m128i yy = _mm_subs_epu16(_mm_and_si128(v, lo8), y16);
            const __m128i yh = _mm_slli_epi16(yy, 7);
            const __m128i uv = _mm_sub_epi16(_mm_srli_epi16(v, 8), c128);
            const __m128i c = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_slli_epi16(uv, 7), kuv_hi),
                                                          _mm_madd_epi16(uv, kuv_lo)), rnd);
            const __m128i a = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(yh, yy), ky), _mm_unpacklo_epi32(c, c));
            const __m128i b = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(yh, yy), ky), _mm_unpackhi_epi32(c, c));
            return _mm_packs_epi32(_mm_srai_epi32(a, 20), _mm_srai_epi32(b, 20));
        };
        for (; x + 16 <= n; x += 16) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x),
                             _mm_packus_epi16(eight(yuy2 + 2 * x), eight(yuy2 + 2 * x + 16)));
        }
#endif
        for (; x < n; ++x) {
            const uint8_t* m = yuy2 + static_cast<size_t>(x / 2) * 4u;
            const int yy = (std::max)(0, static_cast<int>(m[(x & 1) * 2]) - 16) * kCy;
            out[x] = static_cast<uint8_t>(sat8(
                (yy + kRound + kCug * (static_cast<int>(m[1]) - 128) + kCvg * (static_cast<int>(m[3]) - 128)) >> 20));
        }
    }

    /* 2x2 mean of two rows into n pixels (OpenCV INTER_AREA at an exact 2x reduction). */
    static void halve(const uint8_t* a, const uint8_t* b, int n, uint8_t* out) {
        int x = 0;
#if defined(SKALITZ_WRIST_FLOW_SSE2)
        const __m128i lo8 = _mm_set1_epi16(0x00FF), two = _mm_set1_epi16(2);
        auto eight = [&](int k) {
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + k));
            const __m128i s = _mm_add_epi16(_mm_add_epi16(_mm_and_si128(p, lo8), _mm_srli_epi16(p, 8)),
                                            _mm_add_epi16(_mm_and_si128(q, lo8), _mm_srli_epi16(q, 8)));
            return _mm_srli_epi16(_mm_add_epi16(s, two), 2);
        };
        for (; x + 16 <= n; x += 16) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(eight(2 * x), eight(2 * x + 16)));
        }
#endif
        for (; x < n; ++x) out[x] = static_cast<uint8_t>((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
    }

    /* Packs every second 4-byte macropixel of a 1280 px row (320 of them). */
    static void even_macropixels(const uint8_t* src, uint8_t* out) {
        int i = 0;
#if defined(SKALITZ_WRIST_FLOW_SSE2)
        for (; i + 4 <= 320; i += 4) {
            const __m128 a = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8 * i)));
            const __m128 b = _mm_castsi128_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8 * i + 16)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 4 * i),
                             _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0))));
        }
#endif
        for (; i < 320; ++i) std::memcpy(out + 4 * i, src + 8 * i, 4u);
    }

    const uint8_t* data_ = nullptr;
    int w_ = 0;
    int h_ = 0;
    int flow_div_ = 1;
    int sample_div_ = 1;
};

/* 8-bit image pyramid (level 0 + two pyrDown levels). Storage is allocated once. */
struct LumaPyramidCpp {
    static constexpr int kLevels = 3;
    static constexpr int kWin = 15;

    std::array<std::vector<uint8_t>, kLevels> px;
    std::array<int, kLevels> w{};
    std::array<int, kLevels> h{};
    int  levels = 0;      // built levels; 0 = only (or not even) level 0
    bool has_base = false;

    void clear() { levels = 0; has_base = false; }

    uint8_t* prepare(int bw, int bh) {
        clear();
        w[0] = bw;
        h[0] = bh;
        const size_t need = static_cast<size_t>(bw) * static_cast<size_t>(bh);
        if (px[0].size() < need) px[0].resize(need);
        has_base = true;
        return px[0].data();
    }

    /* Builds the missing levels (cv2.buildOpticalFlowPyramid stops once a level is not larger than the window). */
    void build() {
        if (!has_base || levels > 0) return;
        levels = 1;
        while (levels < kLevels) {
            const int nw = (w[levels - 1] + 1) / 2, nh = (h[levels - 1] + 1) / 2;
            if (nw <= kWin || nh <= kWin) break;
            const size_t need = static_cast<size_t>(nw) * static_cast<size_t>(nh);
            if (px[levels].size() < need) px[levels].resize(need);
            w[levels] = nw;
            h[levels] = nh;
            pyr_down(px[levels - 1].data(), w[levels - 1], h[levels - 1], px[levels].data(), nw, nh);
            ++levels;
        }
    }

    static int reflect101(int i, int n) {
        if (n <= 1) return 0;
        while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
        return i;
    }

private:
    /* cv2.pyrDown: separable [1 4 6 4 1], (sum + 128) >> 8, BORDER_REFLECT_101. Source at most 320 px wide. */
    static void pyr_down(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
        std::array<uint16_t, 320 + 4> col{};
        for (int y = 0; y < dh; ++y) {
            const uint8_t* r[5];
            for (int k = 0; k < 5; ++k) {
                r[k] = src + static_cast<size_t>(reflect101(2 * y + k - 2, sh)) * static_cast<size_t>(sw);
            }
            uint16_t* c = col.data() + 2;
            for (int x = 0; x < sw; ++x) {
                c[x] = static_cast<uint16_t>(r[0][x] + r[4][x] + 4 * (r[1][x] + r[3][x]) + 6 * r[2][x]);
            }
            c[-1] = c[reflect101(-1, sw)];
            c[-2] = c[reflect101(-2, sw)];
            c[sw] = c[reflect101(sw, sw)];
            c[sw + 1] = c[reflect101(sw + 1, sw)];
            uint8_t* d = dst + static_cast<size_t>(y) * static_cast<size_t>(dw);
            for (int x = 0; x < dw; ++x) {
                const int i = 2 * x;
                d[x] = static_cast<uint8_t>((c[i - 2] + c[i + 2] + 4 * (c[i - 1] + c[i + 1]) + 6 * c[i] + 128) >> 8);
            }
        }
    }
};

/* Sparse pyramidal Lucas-Kanade, one point at a time (cv2.calcOpticalFlowPyrLK, see the header comment). */
class PyrLkCpp {
public:
    static constexpr int   kWin       = LumaPyramidCpp::kWin;
    static constexpr int   kMaxIter   = 10;
    static constexpr float kMinEigen  = 1e-4f;

    /* Tracks (px, py) of `from` into `to`. Both pyramids must be built. Returns cv2's status flag. */
    static bool track(const LumaPyramidCpp& from, const LumaPyramidCpp& to, float px, float py, float& out_x, float& out_y) {
        const int levels = (std::min)(from.levels, to.levels);
        out_x = px;
        out_y = py;
        if (levels <= 0 || !std::isfinite(px) || !std::isfinite(py)) return false;
        if (std::fabs(px) > 1e6f || std::fabs(py) > 1e6f) return false;
        bool ok = true;
        float nx = 0.0f, ny = 0.0f;
        for (int level = levels - 1; level >= 0; --level) {
            const float scale = 1.0f / static_cast<float>(1 << level);
            const float qx = px * scale, qy = py * scale;
            if (level == levels - 1) {
                nx = qx;
                ny = qy;
            } else {
                nx *= 2.0f;
                ny *= 2.0f;
            }
            ok = track_level(from, to, level, qx, qy, nx, ny);
        }
        out_x = nx;
        out_y = ny;
        return ok;   // only level 0 decides, as in cv2
    }

private:
    static constexpr float kHalf = static_cast<float>(kWin - 1) * 0.5f;

    /*
     * float32 sum in the order cv2 adds a 15-pixel row: four lanes for x 0..7, one scalar for x 8..14. The rounding
     * matters: on a badly conditioned window it decides whether the iteration stops one step earlier.
     */
    struct FloatSum {
        float lane[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float tail = 0.0f;
        void add_gradient_row(const int32_t (&v)[kWin]) {
            for (int k = 0; k < 4; ++k) lane[k] += static_cast<float>(v[k]);
            for (int k = 0; k < 4; ++k) lane[k] += static_cast<float>(v[k + 4]);
            for (int x = 8; x < kWin; ++x) tail += static_cast<float>(v[x]);
        }
        void add_mismatch_row(const int32_t (&v)[kWin]) {
            for (int k = 0; k < 4; ++k) lane[k] += static_cast<float>(v[k] + v[k + 4]);
            for (int x = 8; x < kWin; ++x) tail += static_cast<float>(v[x]);
        }
        float gradient_total() const { return tail + ((lane[0] + lane[2]) + (lane[1] + lane[3])); }
        float mismatch_total() const { return tail + ((lane[0] + lane[2]) + (lane[1] + lane[3])); }
    };

    struct Weights { int w00, w01, w10, w11; };
    static Weights weights(float a, float b) {
        constexpr float k = 16384.0f;
        Weights w{};
        w.w00 = round_half_even((1.0f - a) * (1.0f - b) * k);
        w.w01 = round_half_even(a * (1.0f - b) * k);
        w.w10 = round_half_even((1.0f - a) * b * k);
        w.w11 = 16384 - w.w00 - w.w01 - w.w10;
        return w;
    }

    /* Copies an n x n block whose top-left is (x0, y0), reflecting outside the image. */
    template <int N>
    static void block(const LumaPyramidCpp& p, int level, int x0, int y0, int16_t (&out)[N][N]) {
        const int w = p.w[static_cast<size_t>(level)], h = p.h[static_cast<size_t>(level)];
        const uint8_t* src = p.px[static_cast<size_t>(level)].data();
        const bool inside = x0 >= 0 && y0 >= 0 && x0 + N <= w && y0 + N <= h;
        for (int y = 0; y < N; ++y) {
            const uint8_t* row = src + static_cast<size_t>(inside ? y0 + y : LumaPyramidCpp::reflect101(y0 + y, h)) *
                                       static_cast<size_t>(w);
            if (inside) {
                for (int x = 0; x < N; ++x) out[y][x] = row[x0 + x];
            } else {
                for (int x = 0; x < N; ++x) out[y][x] = row[LumaPyramidCpp::reflect101(x0 + x, w)];
            }
        }
    }

    static bool out_of_reach(int ix, int iy, int w, int h) { return ix < -kWin || ix >= w || iy < -kWin || iy >= h; }

    static bool track_level(const LumaPyramidCpp& from, const LumaPyramidCpp& to, int level, float qx, float qy,
                            float& nx, float& ny) {
        const int w = from.w[static_cast<size_t>(level)], h = from.h[static_cast<size_t>(level)];
        qx -= kHalf;
        qy -= kHalf;
        const int ix = static_cast<int>(std::floor(qx)), iy = static_cast<int>(std::floor(qy));
        if (out_of_reach(ix, iy, w, h)) return false;

        // Template window (5 extra bits) and its Scharr gradient; the gradient is 0 outside the image
        int16_t raw[kWin + 3][kWin + 3];
        block(from, level, ix - 1, iy - 1, raw);
        int16_t gx[kWin + 1][kWin + 1], gy[kWin + 1][kWin + 1];
        for (int y = 0; y <= kWin; ++y) {
            for (int x = 0; x <= kWin; ++x) {
                gx[y][x] = static_cast<int16_t>(3 * (raw[y][x + 2] + raw[y + 2][x + 2] - raw[y][x] - raw[y + 2][x]) +
                                                10 * (raw[y + 1][x + 2] - raw[y + 1][x]));
                gy[y][x] = static_cast<int16_t>(3 * (raw[y + 2][x] + raw[y + 2][x + 2] - raw[y][x] - raw[y][x + 2]) +
                                                10 * (raw[y + 2][x + 1] - raw[y][x + 1]));
            }
        }
        if (ix < 0 || iy < 0 || ix + kWin >= w || iy + kWin >= h) {
            for (int y = 0; y <= kWin; ++y) {
                for (int x = 0; x <= kWin; ++x) {
                    if (ix + x < 0 || ix + x >= w || iy + y < 0 || iy + y >= h) gx[y][x] = gy[y][x] = 0;
                }
            }
        }
        Weights k = weights(qx - static_cast<float>(ix), qy - static_cast<float>(iy));
        int16_t t[kWin][kWin], dx[kWin][kWin], dy[kWin][kWin];
        FloatSum s11, s12, s22;
        for (int y = 0; y < kWin; ++y) {
            int32_t r11[kWin], r12[kWin], r22[kWin];
            for (int x = 0; x < kWin; ++x) {
                const int v = (raw[y + 1][x + 1] * k.w00 + raw[y + 1][x + 2] * k.w01 +
                               raw[y + 2][x + 1] * k.w10 + raw[y + 2][x + 2] * k.w11 + (1 << 8)) >> 9;
                const int vx = (gx[y][x] * k.w00 + gx[y][x + 1] * k.w01 + gx[y + 1][x] * k.w10 +
                                gx[y + 1][x + 1] * k.w11 + (1 << 13)) >> 14;
                const int vy = (gy[y][x] * k.w00 + gy[y][x + 1] * k.w01 + gy[y + 1][x] * k.w10 +
                                gy[y + 1][x + 1] * k.w11 + (1 << 13)) >> 14;
                t[y][x] = static_cast<int16_t>(v);
                dx[y][x] = static_cast<int16_t>(vx);
                dy[y][x] = static_cast<int16_t>(vy);
                r11[x] = vx * vx;
                r12[x] = vx * vy;
                r22[x] = vy * vy;
            }
            s11.add_gradient_row(r11);
            s12.add_gradient_row(r12);
            s22.add_gradient_row(r22);
        }
        constexpr float kFlt = 1.0f / static_cast<float>(1 << 20);
        const float a11 = s11.gradient_total() * kFlt;
        const float a12 = s12.gradient_total() * kFlt;
        const float a22 = s22.gradient_total() * kFlt;
        float d = a11 * a22 - a12 * a12;
        const float min_eig = (a22 + a11 - std::sqrt((a11 - a22) * (a11 - a22) + 4.0f * a12 * a12)) /
                              static_cast<float>(2 * kWin * kWin);
        if (min_eig < kMinEigen || d < 1.1920929e-07f) return false;
        d = 1.0f / d;

        float cx = nx - kHalf, cy = ny - kHalf;
        float pdx = 0.0f, pdy = 0.0f;
        int bx = 0, by = 0;
        bool have_block = false;
        int16_t j[kWin + 1][kWin + 1];
        for (int it = 0; it < kMaxIter; ++it) {
            const int jx = static_cast<int>(std::floor(cx)), jy = static_cast<int>(std::floor(cy));
            if (out_of_reach(jx, jy, w, h)) return false;
            if (!have_block || jx != bx || jy != by) {
                block(to, level, jx, jy, j);
                bx = jx;
                by = jy;
                have_block = true;
            }
            k = weights(cx - static_cast<float>(jx), cy - static_cast<float>(jy));
            FloatSum s1, s2;
            for (int y = 0; y < kWin; ++y) {
                int32_t r1[kWin], r2[kWin];
                for (int x = 0; x < kWin; ++x) {
                    const int diff = ((j[y][x] * k.w00 + j[y][x + 1] * k.w01 + j[y + 1][x] * k.w10 +
                                       j[y + 1][x + 1] * k.w11 + (1 << 8)) >> 9) - t[y][x];
                    r1[x] = diff * dx[y][x];
                    r2[x] = diff * dy[y][x];
                }
                s1.add_mismatch_row(r1);
                s2.add_mismatch_row(r2);
            }
            const float b1 = s1.mismatch_total() * kFlt, b2 = s2.mismatch_total() * kFlt;
            const float sx = (a12 * b2 - a22 * b1) * d;
            const float sy = (a12 * b1 - a11 * b2) * d;
            cx += sx;
            cy += sy;
            nx = cx + kHalf;
            ny = cy + kHalf;
            if (static_cast<double>(sx) * sx + static_cast<double>(sy) * sy <= kEpsSq) break;
            if (it > 0 && std::fabs(sx + pdx) < 0.01f && std::fabs(sy + pdy) < 0.01f) {
                nx -= sx * 0.5f;
                ny -= sy * 0.5f;
                break;
            }
            pdx = sx;
            pdy = sy;
        }
        // cv2 also drops a point whose final window left the image (checked with its error measure)
        return !out_of_reach(static_cast<int>(std::floor(nx - kHalf)), static_cast<int>(std::floor(ny - kHalf)), w, h);
    }

    static constexpr double kEpsSq = 0.03 * 0.03;
};

/*
 * HSV colour signature of shirt vs hands (Python BodyAppearanceSignature), learned on clean arms-open frames.
 * Pixels come from the 640-wide sample image, like Python.
 */
class BodyAppearanceSignatureCpp {
public:
    static constexpr double kMinSkinShirtDist = 0.35;
    static constexpr double kMinLrDist        = 0.35;
    static constexpr int    kBins             = 16;
    using Hist = std::array<float, kBins * kBins>;   // [hue bin][saturation bin]
    using Landmarks = std::array<std::array<float, 3>, lm::COUNT>;
    using Joints25 = std::array<std::array<double, 4>, 25>;

    void reset() { *this = BodyAppearanceSignatureCpp{}; }

    bool   locked() const { return locked_; }
    int    samples() const { return samples_; }
    int    revalidations() const { return revalidations_; }
    double skin_vs_shirt_dist() const { return skin_vs_shirt_; }
    double left_vs_right_dist() const { return left_vs_right_; }
    bool skin_shirt_ready() const { return has_hist_ && samples_ >= 3 && skin_vs_shirt_ >= kMinSkinShirtDist; }
    bool lr_distinct_ready() const { return has_hist_ && samples_ >= 3 && left_vs_right_ >= kMinLrDist; }

    /*
     * The appearance part of Python SessionBodyCache.observe_a_pose, once per detection, before `refine`.
     * `joints` are Kinect-25 in the Python frame (x mirrored). `just_locked_a_pose` is true only on the frame the
     * body cache locks its A-pose bone lengths (false forever is valid: the palette then keeps learning at the
     * unlocked rate).
     */
    void observe(const YuyViewCpp& img, const Landmarks& lm2d, const Joints25& joints, bool just_locked_a_pose = false) {
        const auto& sl = joints[4];  const auto& sr = joints[8];
        const auto& wl = joints[6];  const auto& wr = joints[10];
        const auto& hl = joints[12]; const auto& hr = joints[16];
        double c = 1e9;
        for (int i : { 4, 8, 5, 9, 6, 10, 12, 16 }) {
            const double v = joints[static_cast<size_t>(i)][3];
            c = (std::min)(c, std::isfinite(v) ? v : 0.0);
        }
        const bool open = c >= 0.65 && std::fabs(sr[0] - sl[0]) >= 0.22 && std::fabs(sr[2] - sl[2]) <= 0.12 &&
            wl[0] < sl[0] - 0.08 && wr[0] > sr[0] + 0.08 && wl[1] < sl[1] + 0.05 && wr[1] < sr[1] + 0.05 &&
            wl[1] > hl[1] - 0.35 && wr[1] > hr[1] - 0.35;
        if (open) {
            if (!locked_) {
                capture(img, lm2d, false);
            } else if (c >= 0.78) {
                reval_tick_ = (reval_tick_ + 1) % 6;
                if (reval_tick_ == 0) capture(img, lm2d, false);
            }
        }
        if (just_locked_a_pose) capture(img, lm2d, true);
    }

    /* Python capture_from_frame. */
    bool capture(const YuyViewCpp& img, const Landmarks& p, bool lock_after) {
        if (!img.valid()) return false;
        auto X = [&](int i) { return static_cast<double>(p[static_cast<size_t>(i)][0]); };
        auto Y = [&](int i) { return static_cast<double>(p[static_cast<size_t>(i)][1]); };
        const double tx = 0.25 * (X(11) + X(12) + X(23) + X(24)), ty = 0.25 * (Y(11) + Y(12) + Y(23) + Y(24));
        const double lx = 0.5 * (X(15) + X(19)), ly = 0.5 * (Y(15) + Y(19));
        const double rx = 0.5 * (X(16) + X(20)), ry = 0.5 * (Y(16) + Y(20));
        const double lo = (std::min)(X(11), X(12)) - 0.02, hi = (std::max)(X(11), X(12)) + 0.02;
        if ((lo <= lx && lx <= hi) || (lo <= rx && rx <= hi)) return false;

        Hist hs{}, hl{}, hr{};
        if (!patch_hist(img, tx, ty, 10, hs) || !patch_hist(img, lx, ly, 7, hl) || !patch_hist(img, rx, ry, 7, hr)) {
            return false;
        }
        double alpha = samples_ < 8 ? 0.35 : 0.15;
        if (locked_ && !lock_after) {
            if (has_hist_ && (distance(hs, shirt_) > 0.65 || distance(hl, hand_) > 0.68 || distance(hr, hand_) > 0.68)) {
                return false;
            }
            alpha = 0.03;
            ++revalidations_;
        }
        if (!has_hist_) {
            shirt_ = hs;
            hand_l_ = hl;
            hand_r_ = hr;
        } else {
            blend(shirt_, hs, alpha);
            blend(hand_l_, hl, alpha);
            blend(hand_r_, hr, alpha);
        }
        for (size_t i = 0; i < hand_.size(); ++i) hand_[i] = 0.5f * (hand_l_[i] + hand_r_[i]);
        if (!normalize(hand_)) hand_ = hand_l_;
        has_hist_ = true;
        left_vs_right_ = distance(hand_l_, hand_r_);
        skin_vs_shirt_ = distance(hand_, shirt_);
        ++samples_;
        if (lock_after) locked_ = true;
        return true;
    }

    /* Distances of the patch at (nx, ny) to the hand and shirt palettes (0 = same, 1 = disjoint). */
    bool score_wrist_patch(const YuyViewCpp& img, double nx, double ny, double& d_hand, double& d_shirt) const {
        Hist h{};
        if (!skin_shirt_ready() || !patch_hist(img, nx, ny, 7, h)) return false;
        d_hand = distance(h, hand_);
        d_shirt = distance(h, shirt_);
        return true;
    }

    bool score_lr_match(const YuyViewCpp& img, double lx, double ly, double rx, double ry,
                        double& straight, double& swapped) const {
        Hist l{}, r{};
        if (!lr_distinct_ready() || !patch_hist(img, lx, ly, 7, l) || !patch_hist(img, rx, ry, 7, r)) return false;
        straight = distance(l, hand_l_) + distance(r, hand_r_);
        swapped = distance(l, hand_r_) + distance(r, hand_l_);
        return true;
    }

    /* Centroid of the hand-coloured, not shirt-coloured pixels near (nx, ny), normalised. */
    bool find_local_hand_centroid(const YuyViewCpp& img, double nx, double ny, int radius_px, double& out_x, double& out_y) const {
        if (!skin_shirt_ready() || !img.valid() || !(std::fabs(nx) < 4.0) || !(std::fabs(ny) < 4.0)) return false;
        const int w = img.sample_w(), h = img.sample_h();
        const int cx = round_half_even(nx * w), cy = round_half_even(ny * h);
        const int r = (std::max)(8, radius_px);
        const int x0 = (std::max)(0, cx - r), y0 = (std::max)(0, cy - r);
        const int x1 = (std::min)(w, cx + r + 1), y1 = (std::min)(h, cy + r + 1);
        if (x1 - x0 < 12 || y1 - y0 < 12) return false;

        Hist ratio{};
        float mval = 0.0f;
        for (size_t i = 0; i < ratio.size(); ++i) {
            ratio[i] = (std::max)(0.0f, hand_[i] - 0.65f * shirt_[i]);
            mval = (std::max)(mval, ratio[i]);
        }
        if (static_cast<double>(mval) <= 1e-6) return false;
        for (float& v : ratio) v = v / mval * 255.0f;
        int64_t n = 0, sum_x = 0, sum_y = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const int bin = hs_bin(img, x, y);
                if (bin >= 0 && round_half_even(static_cast<double>(ratio[static_cast<size_t>(bin)])) >= 85) {
                    ++n;
                    sum_x += x - x0;
                    sum_y += y - y0;
                }
            }
        }
        const double area = static_cast<double>(n) / static_cast<double>((x1 - x0) * (y1 - y0));
        if (area < 0.06 || area > 0.85 || n < 8) return false;
        out_x = (x0 + static_cast<double>(sum_x) / static_cast<double>(n)) / static_cast<double>(w);
        out_y = (y0 + static_cast<double>(sum_y) / static_cast<double>(n)) / static_cast<double>(h);
        return true;
    }

private:
    /* Hue/saturation bin of a sample pixel (OpenCV 8-bit BGR2HSV, hue 0..179). */
    static int hs_bin(const YuyViewCpp& img, int x, int y) {
        int b = 0, g = 0, r = 0;
        img.sample_bgr(x, y, b, g, r);
        const int v = (std::max)({ b, g, r });
        const int diff = v - (std::min)({ b, g, r });
        const int sdiv = v ? round_half_even((255 << 12) / static_cast<double>(v)) : 0;
        const int hdiv = diff ? round_half_even((180 << 12) / (6.0 * diff)) : 0;
        const int s = (diff * sdiv + (1 << 11)) >> 12;
        int hue = (v == r) ? (g - b) : ((v == g) ? (b - r + 2 * diff) : (r - g + 4 * diff));
        hue = (hue * hdiv + (1 << 11)) >> 12;
        if (hue < 0) hue += 180;
        if (hue >= 180) return -1;
        const int hb = static_cast<int>(hue * (kBins / 180.0));
        return hb * kBins + (std::min)(255, s) / (256 / kBins);
    }

    static bool patch_hist(const YuyViewCpp& img, double nx, double ny, int half_px, Hist& out) {
        if (!img.valid() || !(nx >= 0.02 && nx <= 0.98 && ny >= 0.02 && ny <= 0.98)) return false;
        const int w = img.sample_w(), h = img.sample_h();
        const int cx = round_half_even(nx * w), cy = round_half_even(ny * h);
        const int x0 = (std::max)(0, cx - half_px), y0 = (std::max)(0, cy - half_px);
        const int x1 = (std::min)(w, cx + half_px + 1), y1 = (std::min)(h, cy + half_px + 1);
        if (x1 - x0 < 6 || y1 - y0 < 6) return false;
        Hist raw{};
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const int bin = hs_bin(img, x, y);
                if (bin >= 0) raw[static_cast<size_t>(bin)] += 1.0f;
            }
        }
        // 3x3 Gaussian, sigma 1, reflect-101 border
        constexpr float k0 = 0.45186276f, k1 = 0.27406862f;
        Hist tmp{};
        auto at = [](int a, int b) { return static_cast<size_t>(a * kBins + b); };
        for (int a = 0; a < kBins; ++a) {
            for (int b = 0; b < kBins; ++b) {
                const int l = b == 0 ? 1 : b - 1, r = b == kBins - 1 ? kBins - 2 : b + 1;
                tmp[at(a, b)] = k0 * raw[at(a, b)] + k1 * (raw[at(a, l)] + raw[at(a, r)]);
            }
        }
        for (int a = 0; a < kBins; ++a) {
            const int u = a == 0 ? 1 : a - 1, d = a == kBins - 1 ? kBins - 2 : a + 1;
            for (int b = 0; b < kBins; ++b) out[at(a, b)] = k0 * tmp[at(a, b)] + k1 * (tmp[at(u, b)] + tmp[at(d, b)]);
        }
        return normalize(out);
    }

    static bool normalize(Hist& h) {
        double s = 0.0;
        for (float v : h) s += v;
        if (!(s > 1e-6)) return false;
        for (float& v : h) v = static_cast<float>(v / s);
        return true;
    }

    static void blend(Hist& prev, const Hist& cur, double alpha) {
        Hist out{};
        const float keep = static_cast<float>(1.0 - alpha), take = static_cast<float>(alpha);
        for (size_t i = 0; i < out.size(); ++i) out[i] = prev[i] * keep + cur[i] * take;
        if (normalize(out)) prev = out;
    }

    /* cv2.compareHist(HISTCMP_BHATTACHARYYA) */
    static double distance(const Hist& a, const Hist& b) {
        double s1 = 0.0, s2 = 0.0, r = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            s1 += a[i];
            s2 += b[i];
            r += std::sqrt(static_cast<double>(a[i]) * static_cast<double>(b[i]));
        }
        s1 *= s2;
        s1 = std::fabs(s1) > 1.1920929e-07 ? 1.0 / std::sqrt(s1) : 1.0;
        return std::sqrt((std::max)(1.0 - r * s1, 0.0));
    }

    Hist   shirt_{}, hand_l_{}, hand_r_{}, hand_{};
    bool   has_hist_ = false;
    double skin_vs_shirt_ = 0.0;
    double left_vs_right_ = 0.0;
    int    samples_ = 0;
    int    revalidations_ = 0;
    int    reval_tick_ = 0;
    bool   locked_ = false;
};

/*
 * Luma images of one camera frame, shared by the trackers of several bodies (Python `shared_luma_cache`).
 * The owner calls invalidate() once per camera frame. Only for trackers that run on the same thread.
 */
struct WristLumaCacheCpp {
    LumaPyramidCpp snap;
    LumaPyramidCpp gray;
    void invalidate() { snap.clear(); gray.clear(); }
};

class WristFlowTrackerCpp {
public:
    // Exact constants from skalitz/kinematics/arm_surgery.py (WristOpticalFlowTracker)
    static constexpr double kMaxFbErrSwapPx      = 3.0;
    static constexpr double kMaxFbErrAssistPx    = 2.2;
    static constexpr double kMaxAssistStepM      = 0.14;
    static constexpr double kLowConfAssist       = 0.50;
    static constexpr double kFastBlurAssist      = 0.58;
    static constexpr double kFastBlurMinStepPx   = 4.0;

    using Landmarks = BodyAppearanceSignatureCpp::Landmarks;   // x, y normalised (raw image), min(visibility, presence)
    using Joints25  = BodyAppearanceSignatureCpp::Joints25;    // x, y, z (m, Python frame), confidence

    enum class Assist : uint8_t { None = 0, Flow = 1, HandColour = 2 };

    void reset() {
        for (auto& b : buf_) b.clear();
        prev_[0] = prev_[1] = Pt{};
        has_prev_pts_ = false;
        clear_last();
    }

    /* What the last refine() did. Side 0 = left, 1 = right. */
    bool   last_unswapped() const { return last_unswapped_; }
    bool   last_flow_skipped() const { return last_skipped_; }
    Assist last_assist(int side) const { return assist_[static_cast<size_t>(side)]; }
    bool   last_slipped(int side) const { return slipped_[static_cast<size_t>(side)]; }

    /*
     * Python refine(): corrects joints 5..7 / 9..11 in place. Call once per accepted detection, never on coasted
     * frames. `appearance` may be null (no colour evidence); `shared` may be null (single body).
     */
    void refine(const YuyViewCpp& img, const Landmarks& lm2d, Joints25& joints,
                const BodyAppearanceSignatureCpp* appearance = nullptr, WristLumaCacheCpp* shared = nullptr) {
        clear_last();
        if (!img.valid()) return;

        std::array<Wrist, 2> cur{ extract(lm2d[lm::LEFT_WRIST]), extract(lm2d[lm::RIGHT_WRIST]) };
        static constexpr size_t kWristJ[2] = { 6, 10 };
        static constexpr size_t kHandJ[2]  = { 7, 11 };
        auto joint_conf = [&](size_t j) { return std::isfinite(joints[j][3]) ? joints[j][3] : 0.0; };

        // Calm frame: the flow could change nothing, keep only a reference image
        bool needs_flow = !cur[0].ok || !cur[1].ok;
        if (!needs_flow) {
            double sep_prev = 1.0, jump[2] = { 0.0, 0.0 };
            if (has_prev_pts_) {
                if (prev_[0].ok && prev_[1].ok) sep_prev = std::hypot(prev_[0].x - prev_[1].x, prev_[0].y - prev_[1].y);
                for (size_t s = 0; s < 2; ++s) {
                    if (prev_[s].ok) jump[s] = std::hypot(cur[s].x - prev_[s].x, cur[s].y - prev_[s].y);
                }
            }
            needs_flow = (std::min)(cur[0].conf, joint_conf(6)) < 0.65 || (std::min)(cur[1].conf, joint_conf(10)) < 0.65 ||
                std::hypot(cur[0].x - cur[1].x, cur[0].y - cur[1].y) < 0.18 || sep_prev < 0.18 ||
                jump[0] > 0.10 || jump[1] > 0.10;
        }

        // Shirt-slip check: a weak wrist inside the torso box that looks like shirt, not like hand
        if (appearance && appearance->skin_shirt_ready()) {
            auto X = [&](int i) { return static_cast<double>(lm2d[static_cast<size_t>(i)][0]); };
            auto Y = [&](int i) { return static_cast<double>(lm2d[static_cast<size_t>(i)][1]); };
            const double x0 = (std::min)({ X(11), X(12), X(23), X(24) }), x1 = (std::max)({ X(11), X(12), X(23), X(24) });
            const double y0 = (std::min)(Y(11), Y(12)), y1 = (std::max)(Y(23), Y(24));
            for (size_t s = 0; s < 2; ++s) {
                if (!cur[s].ok) continue;
                const double wc = (std::min)(cur[s].conf, joint_conf(kWristJ[s]));
                if (!(wc < 0.62 && x0 <= cur[s].x && cur[s].x <= x1 && y0 <= cur[s].y && cur[s].y <= y1)) continue;
                double d_hand = 0.0, d_shirt = 0.0;
                if (appearance->score_wrist_patch(img, cur[s].x, cur[s].y, d_hand, d_shirt) && d_shirt < 0.35 && d_hand > 0.58) {
                    slipped_[s] = true;
                    needs_flow = true;
                }
            }
        }

        const int fw = YuyViewCpp::kFlowW, fh = img.flow_h();
        if (!needs_flow) {
            last_skipped_ = true;
            load_image(img, shared ? &shared->snap : nullptr, true, buf_[prev_idx_]);
            store_points(cur);
            return;
        }

        LumaPyramidCpp& prev = buf_[prev_idx_];
        LumaPyramidCpp& gray = buf_[1u - prev_idx_];
        load_image(img, shared ? &shared->gray : nullptr, false, gray);

        std::array<Pred, 2> pred{};
        if (has_prev_pts_ && (prev_[0].ok || prev_[1].ok) && prev.has_base && prev.w[0] == fw && prev.h[0] == fh) {
            prev.build();
            gray.build();
            if (shared && shared->gray.levels == 0) shared->gray = gray;   // the next body reuses the pyramid
            for (size_t s = 0; s < 2; ++s) {
                if (prev_[s].ok) pred[s] = track(prev, gray, prev_[s], fw, fh);
            }
        }

        // 1A) Left / right un-swap by image evidence
        if (pred[0].ok && pred[1].ok && cur[0].ok && cur[1].ok &&
            pred[0].fb_err <= kMaxFbErrSwapPx && pred[1].fb_err <= kMaxFbErrSwapPx) {
            const double sep_pred = std::hypot(pred[0].x - pred[1].x, pred[0].y - pred[1].y);
            const double sep_cur = std::hypot(cur[0].x - cur[1].x, cur[0].y - cur[1].y);
            if (sep_pred >= 0.08 && sep_cur >= 0.08) {
                const double straight = std::hypot(cur[0].x - pred[0].x, cur[0].y - pred[0].y) +
                                        std::hypot(cur[1].x - pred[1].x, cur[1].y - pred[1].y);
                const double swapped = std::hypot(cur[0].x - pred[1].x, cur[0].y - pred[1].y) +
                                       std::hypot(cur[1].x - pred[0].x, cur[1].y - pred[0].y);
                double lim = 0.55;
                double c_straight = 0.0, c_swapped = 0.0;
                if (appearance && appearance->score_lr_match(img, cur[0].x, cur[0].y, cur[1].x, cur[1].y, c_straight, c_swapped) &&
                    c_swapped < c_straight - 0.18) {
                    lim = 0.72;   // different sleeves / accessories back the exchange
                }
                // Arms that already fit their own shoulders clearly better than exchanged ones: the tracked points are
                // on the wrong side (labels corrected after a crossing), and un-swapping would hold the error for good
                auto d = [&](size_t a, size_t b) {
                    const double x = joints[a][0] - joints[b][0], y = joints[a][1] - joints[b][1], z = joints[a][2] - joints[b][2];
                    return std::sqrt(x * x + y * y + z * z);
                };
                const bool fits_shoulders = d(9, 4) + d(5, 8) > d(5, 4) + d(9, 8) + 0.10;
                if (straight >= 0.10 && swapped < straight * lim && !fits_shoulders) {
                    std::swap(joints[5], joints[9]);
                    std::swap(joints[6], joints[10]);
                    std::swap(joints[7], joints[11]);
                    std::swap(cur[0], cur[1]);
                    last_unswapped_ = true;
                }
            }
        }

        // 1B) XY assist. Metres per normalised unit come from the shoulder width in both spaces
        double mx = 1.80, my = 1.35;
        const double dn = std::fabs(static_cast<double>(lm2d[12][0]) - static_cast<double>(lm2d[11][0]));
        const double dk = std::fabs(joints[8][0] - joints[4][0]);
        if (dn >= 0.08 && std::isfinite(dn) && dk >= 0.18 && dk <= 0.65) {
            mx = (std::max)(0.8, (std::min)(3.8, dk / dn));
            my = mx * (static_cast<double>(fh) / static_cast<double>(fw));
        }
        for (size_t s = 0; s < 2; ++s) {
            if (!cur[s].ok) continue;
            auto& wj = joints[kWristJ[s]];
            auto& hj = joints[kHandJ[s]];
            double conf = (std::min)(cur[s].conf, joint_conf(kWristJ[s]));
            if (slipped_[s]) conf = (std::min)(conf, 0.32);
            const double limit = (pred[s].ok && pred[s].step_px >= kFastBlurMinStepPx) ? kFastBlurAssist : kLowConfAssist;
            if (pred[s].ok && pred[s].fb_err <= kMaxFbErrAssistPx && conf < limit) {
                const double dnx = pred[s].x - cur[s].x, dny = pred[s].y - cur[s].y;
                double dx = -dnx * mx, dy = -dny * my;   // Python X is mirrored, image Y points down
                const double mag = std::hypot(dx, dy);
                if (mag >= 0.008) {
                    if (mag > kMaxAssistStepM) {
                        dx *= kMaxAssistStepM / mag;
                        dy *= kMaxAssistStepM / mag;
                    }
                    const double blend = (std::min)(0.75, (std::max)(0.15, (limit - conf) / limit));
                    const double hand_scale = hj[3] < kFastBlurAssist ? 1.12 : 1.0;
                    nudge(wj, dx * blend, dy * blend, 0.42);
                    nudge(hj, dx * blend * hand_scale, dy * blend * hand_scale, 0.40);
                    assist_[s] = Assist::Flow;
                    cur[s].x += dnx * blend;
                    cur[s].y += dny * blend;
                }
            }
            if (assist_[s] == Assist::None && slipped_[s] && appearance) {
                double hx = 0.0, hy = 0.0;
                if (appearance->find_local_hand_centroid(img, cur[s].x, cur[s].y, 18, hx, hy)) {
                    double dx = -(hx - cur[s].x) * mx, dy = -(hy - cur[s].y) * my;
                    const double mag = std::hypot(dx, dy);
                    if (mag >= 0.010 && mag <= 0.22) {
                        if (mag > 0.08) {
                            dx *= 0.08 / mag;
                            dy *= 0.08 / mag;
                        }
                        nudge(wj, dx * 0.42, dy * 0.42, 0.40);
                        nudge(hj, dx * 0.42, dy * 0.42, 0.38);
                        assist_[s] = Assist::HandColour;
                    }
                }
            }
        }

        prev_idx_ = 1u - prev_idx_;
        store_points(cur);
    }

    /* Python-frame joints refine() reads, from the C++ world landmarks (x mirrored). Other entries stay 0. */
    static Joints25 arm_joints_from_blazepose(const std::array<Joint3D, lm::COUNT>& world) {
        Joints25 j{};
        for (const auto& m : kMap) {
            const Joint3D& p = world[static_cast<size_t>(m[1])];
            j[static_cast<size_t>(m[0])] = { -p.pos.x, p.pos.y, p.pos.z, static_cast<double>(p.conf) };
        }
        return j;
    }

    /*
     * refine() on the C++ world landmarks (hip-centred BlazePose-33, x image-right, +Y up). Pinky and thumb follow
     * the index (Python derives HandTip / Thumb from the hand afterwards): exchanged with the arm, moved by the
     * same offset, same confidence floor.
     */
    void refine_blazepose_33(const YuyViewCpp& img, const Landmarks& lm2d, std::array<Joint3D, lm::COUNT>& world,
                             const BodyAppearanceSignatureCpp* appearance = nullptr, WristLumaCacheCpp* shared = nullptr) {
        Joints25 j = arm_joints_from_blazepose(world);
        refine(img, lm2d, j, appearance, shared);
        if (last_unswapped_) {
            for (int i = lm::LEFT_ELBOW; i <= lm::LEFT_THUMB; i += 2) {
                std::swap(world[static_cast<size_t>(i)], world[static_cast<size_t>(i + 1)]);
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (assist_[static_cast<size_t>(s)] == Assist::None) continue;
            const auto& wj = j[s == 0 ? 6u : 10u];
            const auto& hj = j[s == 0 ? 7u : 11u];
            Joint3D& wrist = world[static_cast<size_t>(lm::LEFT_WRIST + s)];
            wrist.pos.x = -wj[0];
            wrist.pos.y = wj[1];
            wrist.conf = static_cast<float>(wj[3]);
            const Vec3 index = world[static_cast<size_t>(lm::LEFT_INDEX + s)].pos;
            const double hx = -hj[0] - index.x, hy = hj[1] - index.y;
            const float floor = assist_[static_cast<size_t>(s)] == Assist::Flow ? 0.40f : 0.38f;
            for (int i : { lm::LEFT_INDEX, lm::LEFT_PINKY, lm::LEFT_THUMB }) {
                Joint3D& p = world[static_cast<size_t>(i + s)];
                p.pos.x += hx;
                p.pos.y += hy;
                p.conf = (std::max)(p.conf, floor);
            }
        }
    }

    /*
     * After an un-swap Python exchanges the 2D wrists and hands of the preview too (not the elbows), before the 2D
     * smoother. Any per-landmark array works. No-op when the last refine() did not un-swap.
     */
    template <typename Array33>
    void mirror_unswap_2d(Array33& lm2d) const {
        if (!last_unswapped_) return;
        for (int i = lm::LEFT_WRIST; i <= lm::LEFT_THUMB; i += 2) {
            std::swap(lm2d[static_cast<size_t>(i)], lm2d[static_cast<size_t>(i + 1)]);
        }
    }

private:
    struct Pt    { bool ok = false; double x = 0.0, y = 0.0; };
    struct Wrist { bool ok = false; double x = 0.0, y = 0.0, conf = 0.0; };
    struct Pred  { bool ok = false; double x = 0.0, y = 0.0, fb_err = 0.0, step_px = 0.0; };

    // Kinect joint -> BlazePose landmark, for the joints the refinement and the colour capture read
    static constexpr int kMap[10][2] = {
        { 4, lm::LEFT_SHOULDER },  { 5, lm::LEFT_ELBOW },  { 6, lm::LEFT_WRIST },   { 7, lm::LEFT_INDEX },
        { 8, lm::RIGHT_SHOULDER }, { 9, lm::RIGHT_ELBOW }, { 10, lm::RIGHT_WRIST }, { 11, lm::RIGHT_INDEX },
        { 12, lm::LEFT_HIP },      { 16, lm::RIGHT_HIP }
    };

    void clear_last() {
        last_unswapped_ = false;
        last_skipped_ = false;
        assist_ = { Assist::None, Assist::None };
        slipped_ = { false, false };
    }

    static Wrist extract(const std::array<float, 3>& p) {
        Wrist o{};
        const double x = p[0], y = p[1];
        if (!(x >= 0.01 && x <= 0.99 && y >= 0.01 && y <= 0.99)) return o;   // also rejects NaN
        o.ok = true;
        o.x = x;
        o.y = y;
        o.conf = std::isfinite(p[2]) ? std::clamp(static_cast<double>(p[2]), 0.0, 1.0) : 0.0;
        return o;
    }

    static void nudge(std::array<double, 4>& j, double dx, double dy, double conf_floor) {
        j[0] += dx;
        j[1] += dy;
        j[3] = j[3] > conf_floor ? j[3] : conf_floor;
    }

    static Pred track(const LumaPyramidCpp& prev, const LumaPyramidCpp& cur, const Pt& p, int fw, int fh) {
        Pred o{};
        const float x0 = static_cast<float>(p.x * fw), y0 = static_cast<float>(p.y * fh);
        float x1 = 0.0f, y1 = 0.0f, xb = 0.0f, yb = 0.0f;
        if (!PyrLkCpp::track(prev, cur, x0, y0, x1, y1)) return o;
        const double nx = x1, ny = y1;
        if (!(nx >= 2.0 && nx <= fw - 3.0 && ny >= 2.0 && ny <= fh - 3.0)) return o;
        const double step = std::hypot(nx - x0, ny - y0);
        if (!(step <= fw * 0.22)) return o;
        if (!PyrLkCpp::track(cur, prev, x1, y1, xb, yb)) return o;
        o.ok = true;
        o.x = nx / fw;
        o.y = ny / fh;
        o.fb_err = std::hypot(static_cast<double>(xb) - x0, static_cast<double>(yb) - y0);
        o.step_px = step;
        return o;
    }

    static void load_image(const YuyViewCpp& img, LumaPyramidCpp* shared, bool snapshot, LumaPyramidCpp& out) {
        if (shared && shared->has_base) {
            out = *shared;   // same sizes every frame: copies bytes, no allocation once warm
            return;
        }
        uint8_t* dst = out.prepare(YuyViewCpp::kFlowW, img.flow_h());
        if (snapshot) img.extract_snapshot(dst); else img.extract_luma(dst);
        if (shared) *shared = out;
    }

    void store_points(const std::array<Wrist, 2>& cur) {
        for (size_t s = 0; s < 2; ++s) prev_[s] = { cur[s].ok, cur[s].x, cur[s].y };
        has_prev_pts_ = true;
    }

    std::array<LumaPyramidCpp, 2> buf_{};
    size_t prev_idx_ = 0;
    std::array<Pt, 2> prev_{};
    bool   has_prev_pts_ = false;

    bool   last_unswapped_ = false;
    bool   last_skipped_ = false;
    std::array<Assist, 2> assist_{};
    std::array<bool, 2>   slipped_{};
};

} // namespace skalitz
