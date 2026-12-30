/*
 * Skalitz C++20 Engine — Dual-Eye Rescue of Half-Hidden Elbows and Wrists
 *
 * Port of `skalitz.vision.stereo_matcher.StereoDepthEngine.rescue_occluded_arm_depth`, of the clean arm patch
 * cache that `triangulate_sparse_joints` fills for it, and of its caller `PlayerSlotState._rescue_occluded_arms`.
 *
 * When an elbow or wrist is half hidden in the primary eye (confidence 0.12..0.52), the last clean 13x13 patch of
 * that joint (at most 0.65 s old) is searched in the other eye, only at disparities whose depth is within 0.45 m of
 * the torso, so the arm cannot lock onto the wall behind or be matched with torso pixels. Without a cached patch the
 * current one is used if its match has one clear peak. The confidence is the match quality (0.92 * ZNCC, at most
 * 0.85), not the weak landmark confidence.
 *
 * Same planes and eye order as StereoMatcherCpp: the template eye is the PS4 "right" band, geometrically the left
 * camera, so the match in the "left" band is at u_left = u_right - disparity, v_left = v_right + vertical offset.
 * Reads the Y bytes of YUY2 (Python: green of the primary eye, Y of the other one).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "vec3.hpp"
#include "stereo_matcher.hpp"

namespace skalitz {

class ArmStereoRescueCpp {
public:
    static constexpr int kArms = 4;
    // Python joint order (5, 6, 9, 10)
    static constexpr std::array<int, kArms> kArmJoint = {
        lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::RIGHT_ELBOW, lm::RIGHT_WRIST
    };

    // Exact constants from skalitz/vision/stereo_matcher.py and engine/player_slot.py
    static constexpr int    kHalf            = 6;       // 13x13 patch
    static constexpr int    kSide            = 2 * kHalf + 1;
    static constexpr int    kVertTol         = 5;
    static constexpr double kZWindowM        = 0.45;
    static constexpr double kPatchMaxAgeS    = 0.65;
    static constexpr double kCacheMinConf    = 0.72;
    static constexpr double kCacheMinNcc     = 0.62;
    static constexpr double kCacheMinStd     = 10.0;
    static constexpr double kLivePatchMinStd = 8.5;
    static constexpr double kNeedMinConf     = 0.20;
    static constexpr double kMinConf         = 0.12;
    static constexpr double kMaxConf         = 0.52;
    static constexpr double kStrongStereo    = 0.72;
    static constexpr double kMinNcc          = 0.56;
    static constexpr double kMinPeakGap      = 0.05;

    using Landmarks = std::array<std::array<float, 3>, lm::COUNT>;   // x, y normalised (primary eye), confidence

    struct Rescued {
        bool   valid = false;
        double x_m = 0.0, y_m = 0.0, z_m = 0.0;   // camera frame of StereoMatcherCpp: x image-right, +Y up
        double conf = 0.0;                        // Python reading[3]
        double disparity_px = 0.0;
        double ncc = 0.0;
        bool   from_cache = false;
    };
    using Result = std::array<Rescued, kArms>;    // kArmJoint order

    void reset() { for (auto& c : cache_) c.valid = false; }

    void set_primary_is_geometric_left(bool value) { primary_is_geometric_left_ = value; }
    bool has_patch(int i) const { return cache_[static_cast<size_t>(i)].valid; }

    /*
     * Remembers the patch of every arm joint this frame's ordinary triangulation matched well. Call right after
     * StereoMatcherCpp::triangulate_yuy2, before rescue_yuy2. A result this class rescued must not be passed.
     */
    void remember_clean_patches(const uint8_t* right_yuy2, uint32_t width, uint32_t height, const Landmarks& lm2d,
                                const StereoFrameResult& st, double timestamp_s) {
        remember_impl(right_yuy2, 2u, width, height, lm2d, st, timestamp_s);
    }

    /*
     * Python _rescue_occluded_arms after the torso triangulation. `torso_z_m` = estimated player depth (see
     * player_depth), `vertical_offset_px` = StereoMatcherCpp::vertical_offset_px() after this frame's triangulation.
     * Rescued joints are written into st.joints with ncc = conf / landmark confidence, so that every consumer that
     * weighs a reading with (landmark confidence * ncc) sees exactly the Python confidence. Torso fields and
     * matched_count are left alone. Returns the number of rescued joints.
     */
    int rescue_yuy2(const uint8_t* left_yuy2, const uint8_t* right_yuy2, uint32_t width, uint32_t height,
                    const Landmarks& lm2d, double torso_z_m, double vertical_offset_px, double timestamp_s,
                    StereoFrameResult& st) {
        bool need = false;
        for (int j : kArmJoint) {
            const double c = lm2d[static_cast<size_t>(j)][2];
            need = need || (c >= kNeedMinConf && c < kMaxConf);
        }
        last_ = Result{};
        if (!need) return 0;
        std::array<double, kArms> existing{};
        for (size_t i = 0; i < kArms; ++i) {
            const auto& o = st.joints[static_cast<size_t>(kArmJoint[i])];
            existing[i] = o.valid ? static_cast<double>(lm2d[static_cast<size_t>(kArmJoint[i])][2]) * o.ncc : 0.0;
        }
        last_ = rescue_planes(left_yuy2, right_yuy2, 2u, width, height, lm2d, existing, torso_z_m,
                              vertical_offset_px, timestamp_s);
        int n = 0;
        const double fb = focal_x(width) * kPs4StereoBaselineM;
        for (size_t i = 0; i < kArms; ++i) {
            const Rescued& r = last_[i];
            if (!r.valid) continue;
            const size_t j = static_cast<size_t>(kArmJoint[i]);
            auto& o = st.joints[j];
            o.valid = true;
            o.x_m = r.x_m;
            o.y_m = r.y_m;
            o.z_m = r.z_m;
            o.disparity_px = r.disparity_px;
            o.ncc = r.conf / static_cast<double>(lm2d[j][2]);
            o.sigma_z_m = std::clamp(r.z_m * r.z_m * (r.ncc >= 0.75 ? 0.35 : 0.70) / fb, 0.015, 0.20);
            ++n;
        }
        return n;
    }

    const Result& last() const { return last_; }

    /*
     * Python `est_player_z`: median stereo depth of the torso joints with confidence >= 0.55 and 0.8..4.5 m, else
     * `fallback_z_m` (Python calibrator.stereo_baseline_z; pass 0 when unknown). Python also uses the spine base,
     * spine and spine-shoulder midpoints; the C++ matcher triangulates shoulders and hips only.
     */
    static double player_depth(const StereoFrameResult& st, const Landmarks& lm2d, double fallback_z_m) {
        std::array<double, 4> z{};
        int n = 0;
        for (int j : { lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_HIP, lm::RIGHT_HIP }) {
            const auto& o = st.joints[static_cast<size_t>(j)];
            if (o.valid && static_cast<double>(lm2d[static_cast<size_t>(j)][2]) * o.ncc >= 0.55 &&
                o.z_m >= 0.8 && o.z_m <= 4.5) {
                z[static_cast<size_t>(n++)] = o.z_m;
            }
        }
        if (n == 0) return fallback_z_m;
        std::sort(z.begin(), z.begin() + n);
        return (n % 2) ? z[static_cast<size_t>(n / 2)]
                       : 0.5 * (z[static_cast<size_t>(n / 2 - 1)] + z[static_cast<size_t>(n / 2)]);
    }

    /* Exact port of rescue_occluded_arm_depth on two 8-bit planes (stride 1 = gray, 2 = the Y of YUY2). */
    Result rescue_planes(const uint8_t* left, const uint8_t* right, uint32_t stride, uint32_t width, uint32_t height,
                         const Landmarks& lm2d, const std::array<double, kArms>& existing_conf, double parent_z_m,
                         double vertical_offset_px, double timestamp_s) const {
        Result out{};
        if (!left || !right || width < 64u || height < 48u || width > 4096u || height > 4096u) return out;
        if (!(parent_z_m >= 0.65 && parent_z_m <= 4.2) || !std::isfinite(vertical_offset_px)) return out;
        const int w = static_cast<int>(width), h = static_cast<int>(height);
        const double fx = focal_x(width);
        const double fy = kPs4NominalFocal1280 * (static_cast<double>(height) / kPs4NominalRefH);
        const double fb = fx * kPs4StereoBaselineM;
        const double z_min = (std::max)(0.60, parent_z_m - kZWindowM);
        const double z_max = (std::min)(4.50, parent_z_m + kZWindowM);
        const int d_min = (std::max)(2, static_cast<int>(std::floor(fb / z_max)));
        const int d_max = (std::min)(w / 3, static_cast<int>(std::ceil(fb / z_min)));
        if (d_max <= d_min + 2 || d_max - d_min + 1 > kMaxCols) return out;
        const int v_off = static_cast<int>(std::nearbyint(std::clamp(vertical_offset_px, -64.0, 64.0)));
        const int sign = primary_is_geometric_left_ ? -1 : 1;

        for (size_t i = 0; i < kArms; ++i) {
            const auto& p = lm2d[static_cast<size_t>(kArmJoint[i])];
            const double conf = p[2];
            if (!(conf >= kMinConf && conf < kMaxConf) || existing_conf[i] >= kStrongStereo) continue;
            const double uf = static_cast<double>(p[0]) * w, vf = static_cast<double>(p[1]) * h;
            if (!(uf > -1.0 && uf < w + 1.0 && vf > -1.0 && vf < h + 1.0)) continue;
            const int u = static_cast<int>(std::nearbyint(uf)), v = static_cast<int>(std::nearbyint(vf));
            if (u < kHalf || u >= w - kHalf || v < kHalf || v >= h - kHalf) continue;

            const CachedPatch& c = cache_[i];
            const bool cached = c.valid && timestamp_s >= c.ts_s && timestamp_s - c.ts_s <= kPatchMaxAgeS;
            Patch live{};
            if (!cached) {
                copy_patch(right, stride, width, u, v, live);
                if (patch_std(live) < kLivePatchMinStd) continue;
            }
            const Patch& patch = cached ? c.px : live;

            // Candidate centres in the other eye; the window must fit in the image
            const int ua = u + sign * (sign > 0 ? d_min : d_max), ub = u + sign * (sign > 0 ? d_max : d_min);
            const int vc = v + v_off;   // offset = other plane minus template plane
            const int x0 = (std::max)(kHalf, ua), x1 = (std::min)(w - 1 - kHalf, ub);
            const int y0 = (std::max)(kHalf, vc - kVertTol), y1 = (std::min)(h - 1 - kHalf, vc + kVertTol);
            if (x0 > x1 || y0 > y1) continue;

            const int cols = x1 - x0 + 1, rows = y1 - y0 + 1;
            float corr[kRows][kMaxCols];
            correlate(left, stride, width, x0, y0, cols, rows, patch, corr);
            float best = -2.0f;
            int bx = 0, by = 0;
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    if (corr[y][x] > best) { best = corr[y][x]; bx = x; by = y; }
                }
            }
            if (!(static_cast<double>(best) >= kMinNcc)) continue;
            if (!cached && cols >= 9) {
                // The live patch may show the occluder: require one distinct peak
                float second = -1.0f;
                for (int y = 0; y < rows; ++y) {
                    for (int x = 0; x < cols; ++x) {
                        if (x >= bx - 3 && x <= bx + 3 && y >= by - 3 && y <= by + 3) continue;
                        second = (std::max)(second, corr[y][x]);
                    }
                }
                if (static_cast<double>(best) - static_cast<double>(second) < kMinPeakGap) continue;
            }
            double sub = 0.0;
            if (bx > 0 && bx < cols - 1) {
                const double l = corr[by][bx - 1], m = corr[by][bx], r = corr[by][bx + 1];
                const double denom = 2.0 * (l - 2.0 * m + r);
                if (std::fabs(denom) > 1e-5) sub = std::clamp((l - r) / denom, -0.5, 0.5);
            }
            const double disp = static_cast<double>(sign) * (static_cast<double>(x0 + bx) + sub - static_cast<double>(u));
            if (disp < 2.0) continue;
            const double z = fb / disp;
            if (!(z >= z_min && z <= z_max)) continue;
            Rescued& r = out[i];
            r.valid = true;
            r.x_m = (uf - w * 0.5) * z / fx;
            r.y_m = -((vf - h * 0.5) * z) / fy;
            r.z_m = z;
            r.conf = (std::min)(0.85, static_cast<double>(best) * 0.92);
            r.disparity_px = disp;
            r.ncc = best;
            r.from_cache = cached;
        }
        return out;
    }

    void remember_impl(const uint8_t* right, uint32_t stride, uint32_t width, uint32_t height, const Landmarks& lm2d,
                       const StereoFrameResult& st, double timestamp_s) {
        if (!right || !std::isfinite(timestamp_s)) return;
        const int w = static_cast<int>(width), h = static_cast<int>(height);
        for (size_t i = 0; i < kArms; ++i) {
            const size_t j = static_cast<size_t>(kArmJoint[i]);
            const auto& o = st.joints[j];
            const double conf = lm2d[j][2];
            if (!o.valid || !(conf >= kCacheMinConf) || !(o.ncc >= kCacheMinNcc)) continue;
            const double uf = static_cast<double>(lm2d[j][0]) * w, vf = static_cast<double>(lm2d[j][1]) * h;
            if (!(uf >= 0.0 && uf <= w && vf >= 0.0 && vf <= h)) continue;
            const int u = static_cast<int>(std::nearbyint(uf)), v = static_cast<int>(std::nearbyint(vf));
            if (u < kHalf || u >= w - kHalf || v < kHalf || v >= h - kHalf) continue;
            Patch p{};
            copy_patch(right, stride, width, u, v, p);
            if (patch_std(p) < kCacheMinStd) continue;
            cache_[i].px = p;
            cache_[i].ts_s = timestamp_s;
            cache_[i].valid = true;
        }
    }

private:
    static constexpr int kRows    = 2 * kVertTol + 1;
    static constexpr int kMaxCols = 192;   // 1280 px wide at the closest allowed depth needs 110
    using Patch = std::array<uint8_t, kSide * kSide>;

    struct CachedPatch {
        bool   valid = false;
        double ts_s = 0.0;
        Patch  px{};
    };

    static double focal_x(uint32_t width) {
        return kPs4NominalFocal1280 * (static_cast<double>(width) / kPs4NominalRefW);
    }

    static void copy_patch(const uint8_t* plane, uint32_t stride, uint32_t width, int u, int v, Patch& out) {
        size_t k = 0;
        for (int y = v - kHalf; y <= v + kHalf; ++y) {
            const uint8_t* row = plane + static_cast<size_t>(y) * width * stride;
            for (int x = u - kHalf; x <= u + kHalf; ++x) out[k++] = row[static_cast<size_t>(x) * stride];
        }
    }

    static double patch_std(const Patch& p) {
        int64_t s = 0, ss = 0;
        for (uint8_t v : p) { s += v; ss += static_cast<int64_t>(v) * v; }
        const double n = static_cast<double>(p.size());
        const double mean = static_cast<double>(s) / n;
        return std::sqrt((std::max)(static_cast<double>(ss) / n - mean * mean, 0.0));
    }

    /* cv2.matchTemplate(TM_CCOEFF_NORMED) with the window centred on (x0 + x, y0 + y). Flat windows give 0. */
    static void correlate(const uint8_t* plane, uint32_t stride, uint32_t width, int x0, int y0, int cols, int rows,
                          const Patch& t, float (&out)[kRows][kMaxCols]) {
        constexpr int n = kSide * kSide;
        int64_t ts = 0, tss = 0;
        for (uint8_t v : t) { ts += v; tss += static_cast<int64_t>(v) * v; }
        const double t_var = static_cast<double>(n * tss - ts * ts);
        std::array<int32_t, kMaxCols + kSide> line{};
        for (int y = 0; y < rows; ++y) {
            std::array<int32_t, kMaxCols> s{}, ss{}, st{};
            for (int dy = 0; dy < kSide; ++dy) {
                const uint8_t* row = plane + (static_cast<size_t>(y0 + y + dy - kHalf) * width +
                                              static_cast<size_t>(x0 - kHalf)) * stride;
                for (int x = 0; x < cols + kSide - 1; ++x) {
                    line[static_cast<size_t>(x)] = row[static_cast<size_t>(x) * stride];
                }
                for (int dx = 0; dx < kSide; ++dx) {
                    const int32_t tv = t[static_cast<size_t>(dy * kSide + dx)];
                    const int32_t* q = line.data() + dx;
                    for (int x = 0; x < cols; ++x) {
                        s[static_cast<size_t>(x)] += q[x];
                        ss[static_cast<size_t>(x)] += q[x] * q[x];
                        st[static_cast<size_t>(x)] += q[x] * tv;
                    }
                }
            }
            for (int x = 0; x < cols; ++x) {
                const size_t k = static_cast<size_t>(x);
                const double num = static_cast<double>(static_cast<int64_t>(st[k]) * n - ts * s[k]);
                const double var = static_cast<double>(static_cast<int64_t>(ss[k]) * n - static_cast<int64_t>(s[k]) * s[k]);
                out[y][x] = (var > 0.5 * n && t_var > 0.0) ? static_cast<float>(num / std::sqrt(var * t_var)) : 0.0f;
            }
        }
    }

    bool primary_is_geometric_left_ = true;
    std::array<CachedPatch, kArms> cache_{};
    Result last_{};
};

} // namespace skalitz
