/*
 * Skalitz C++20 Engine — PS4 Camera Dual-OV9713 Sparse Stereo Triangulator
 *
 * Nominal (unverified) optical geometry for CUH-ZEY1 / CUH-ZEY2 (OV580 + Dual OV9713):
 *   - Baseline B = 0.0804 m (80.4 mm), nominal, not yet measured on hardware
 *   - Focal length f = 815.0 px at 1280x800 (f * B = 65.526 px*m), nominal, not yet measured
 *   These match the Python app (skalitz/vision/stereo_matcher.py). Both still need a static-target
 *   calibration (fit d = f*B/Z + d0 at known distances) and must be updated together.
 *
 * Eye order: the PS4 Camera names its eyes from the point of view of the person facing it, so its
 * "right" band (the BlazePose eye) is the geometric LEFT camera of the stereo pair. Measured on
 * 2026-12-20: scene content in the "right" band sits ~26 px further right than in the "left" band.
 * The match for a "right"-band pixel is therefore at u_left = u_right - disp, disp >= 0.
 *
 * Operates directly on native YUY2 luma bytes (zero BGR/Grayscale copy overhead):
 *   - Texture contrast gate (13x13 patch std >= 8.0, 19x19 fallback >= 6.5 on arms)
 *   - Velocity-guided narrow-band ZNCC prior (+-16 px) with full-band epipolar fallback
 *   - 2D parabolic sub-pixel disparity refinement (~0.1 px precision), measured against the
 *     integer template centre (no +-0.5 px rounding bias)
 *   - Left<->Right bidirectional consistency verification on arm joints
 *   - Dynamic vertical epipolar offset auto-calibration (vL - vR)
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <emmintrin.h>
#include <optional>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "vec3.hpp"

namespace skalitz {

constexpr double kPs4StereoBaselineM  = 0.0804;
constexpr double kPs4NominalFocal1280 = 815.0;
constexpr double kPs4NominalRefW      = 1280.0;
constexpr double kPs4NominalRefH      = 800.0;

struct StereoJointObservation {
    bool   valid = false;
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double disparity_px = 0.0;
    double ncc = 0.0;
    double sigma_z_m = 0.04;
};

/*
 * torso_depth_m / center_x_m / center_y_m as triangulate_* leaves them are per-axis medians over whichever of
 * nose, shoulders and hips matched: the body point they describe changes with the set of matched joints. Use
 * StereoMatcherCpp::recenter_torso() (or RootTrackerCpp, which needs only joints[]) for a fixed body point.
 */
struct StereoFrameResult {
    bool   has_stereo_depth = false;
    double torso_depth_m = 0.0;
    double center_x_m = 0.0;
    double center_y_m = 0.0;
    int    matched_count = 0;
    std::array<StereoJointObservation, lm::COUNT> joints{};
};

class StereoMatcherCpp {
public:
    static constexpr double kNarrowPriorMaxAgeS = 0.12;
    static constexpr int    kNarrowSearchHalfPx = 16;
    static constexpr double kNarrowAcceptNcc    = 0.60;
    static constexpr int    kPeakWidthPx        = 4;      // the peak itself reaches this far
    static constexpr double kMinPeakGap         = 0.03;   // the best match must beat every other place by this much

    explicit StereoMatcherCpp(double baseline_m = kPs4StereoBaselineM)
        : baseline_m_(baseline_m) {}

    /*
     * Where the primary (template) eye sits in the stereo pair. The template always comes from the
     * `right` plane passed to triangulate_* (the BlazePose eye, PS4 "right" band).
     *   true  (default, PS4 Camera upright): the primary is the geometric LEFT camera, so the match in
     *         the `left` plane is at u_left = u_right - disp (C++ mirror of Python
     *         geometric_stereo_eye("right") == "left").
     *   false: the primary is the geometric right camera, match at u_left = u_right + disp.
     * Changing it clears the disparity priors (they would point the wrong way).
     */
    void set_primary_is_geometric_left(bool value) {
        if (value != primary_is_geometric_left_) {
            primary_is_geometric_left_ = value;
            for (auto& p : priors_) p.valid = false;
        }
    }
    bool primary_is_geometric_left() const { return primary_is_geometric_left_; }

    void reset() {
        vertical_offset_px_ = 0.0;
        for (auto& p : priors_) p.valid = false;
        narrow_hits_ = 0;
        narrow_misses_ = 0;
    }

    /*
     * Prior-guided narrow-band diagnostics: hits = joints matched inside the narrow band, misses =
     * joints that had a fresh prior but fell back to the full band. A wrong-side narrow band would
     * still give correct disparities through the fallback, so these are the only way to see it.
     */
    uint64_t narrow_hits() const { return narrow_hits_; }
    uint64_t narrow_misses() const { return narrow_misses_; }

    double baseline_m() const { return baseline_m_; }
    /* Learned vertical epipolar offset: v in the `left` plane minus v in the `right` (primary) plane. */
    double vertical_offset_px() const { return vertical_offset_px_; }
    /*
     * Seeds the vertical epipolar offset. It is a property of the camera, not of the body, so the multi-body
     * service shares one learned value across the per-body matchers (each keeps its own disparity priors).
     */
    void set_vertical_offset_px(double v) {
        if (std::isfinite(v)) vertical_offset_px_ = std::clamp(v, -12.0, 12.0);
    }

    /*
     * Pure geometric triangulation equation (matches skalitz.vision.stereo_matcher):
     *   Z = (fx * B) / disp
     *   X = (u - cx) * Z / fx
     *   Y = (cy - v) * Z / fy   (+Y up)
     */
    static bool triangulate_point(
        double u_px,
        double v_px,
        double disparity_px,
        uint32_t width,
        uint32_t height,
        double baseline_m,
        double& out_x_m,
        double& out_y_m,
        double& out_z_m
    ) {
        if (disparity_px <= 1.0 || width == 0 || height == 0 || baseline_m <= 0.0) {
            return false;
        }
        const double fx = kPs4NominalFocal1280 * (static_cast<double>(width) / kPs4NominalRefW);
        const double fy = kPs4NominalFocal1280 * (static_cast<double>(height) / kPs4NominalRefH);
        const double cx = static_cast<double>(width) * 0.5;
        const double cy = static_cast<double>(height) * 0.5;

        const double z = (fx * baseline_m) / disparity_px;
        if (z < 0.45 || z > 6.0) return false;
        out_z_m = z;
        out_x_m = ((u_px - cx) * z) / fx;
        out_y_m = ((cy - v_px) * z) / fy;
        return true;
    }

    /*
     * Triangulates key BlazePose landmarks directly from native stereo YUY2 frames.
     * Primary = PS4 "right" band (BlazePose input eye) = geometric LEFT camera of the pair; the match in
     * the "left" band (geometric right camera) is at u_left = u_right - disp (disp >= 0),
     * v_left = v_right + vertical_offset_px(). See primary_is_geometric_left().
     */
    StereoFrameResult triangulate_yuy2(
        const uint8_t* left_yuy2,
        const uint8_t* right_yuy2,
        uint32_t width,
        uint32_t height,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_norm_xyc,
        double timestamp_s
    ) {
        return triangulate_impl(
            left_yuy2, right_yuy2, /*yuy2_stride=*/2u,
            width, height, lm_norm_xyc, timestamp_s
        );
    }

    /*
     * Rewrites torso_depth_m / center_x_m / center_y_m as the slot anchor (mean of 2 shoulders + 2 hips, the point
     * kinect_body_mapping.hpp subtracts), whichever torso joints matched: each matched joint votes with its measured
     * position minus its own offset from the anchor in the hip-centred world landmarks (x image-right, +Y up,
     * +Z away). Per-axis median of the votes. Returns false and changes nothing without a usable joint.
     */
    static bool recenter_torso(StereoFrameResult& res, const std::array<Vec3, lm::COUNT>& world) {
        static constexpr int kTorso[] = {
            lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_HIP, lm::RIGHT_HIP
        };
        const Vec3 anchor = (world[lm::LEFT_SHOULDER] + world[lm::RIGHT_SHOULDER] +
                             world[lm::LEFT_HIP] + world[lm::RIGHT_HIP]) * 0.25;
        std::array<std::array<double, 5>, 3> votes{};
        size_t n = 0;
        for (int j : kTorso) {
            const auto& o = res.joints[static_cast<size_t>(j)];
            const Vec3 v = Vec3{ o.x_m, o.y_m, o.z_m } - (world[static_cast<size_t>(j)] - anchor);
            if (!o.valid || !std::isfinite(v.norm_sq())) continue;
            votes[0][n] = v.x;
            votes[1][n] = v.y;
            votes[2][n] = v.z;
            ++n;
        }
        if (n == 0) return false;
        auto median = [n](std::array<double, 5>& v) {
            std::sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n));
            return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        };
        res.center_x_m = median(votes[0]);
        res.center_y_m = median(votes[1]);
        res.torso_depth_m = median(votes[2]);
        return true;
    }

    /* Grayscale 1-byte-per-pixel entry point (ideal for synthetic & parity unit tests). */
    StereoFrameResult triangulate_gray(
        const uint8_t* left_gray,
        const uint8_t* right_gray,
        uint32_t width,
        uint32_t height,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_norm_xyc,
        double timestamp_s
    ) {
        return triangulate_impl(
            left_gray, right_gray, /*stride=*/1u,
            width, height, lm_norm_xyc, timestamp_s
        );
    }

private:
    struct DispPrior {
        bool   valid = false;
        double disp_px = 0.0;
        double vel_px_s = 0.0;
        double ts_s = 0.0;
    };

    static inline uint8_t read_luma(const uint8_t* plane, uint32_t stride, uint32_t width, int x, int y) {
        return plane[(static_cast<size_t>(y) * width + static_cast<size_t>(x)) * stride];
    }

    static bool extract_patch(
        const uint8_t* plane,
        uint32_t stride,
        uint32_t width,
        uint32_t height,
        int cx,
        int cy,
        int half_sz,
        std::vector<float>& out_zero_mean,
        double& out_std,
        double& out_norm
    ) {
        const int side = half_sz * 2 + 1;
        if (cx < half_sz || cx >= static_cast<int>(width) - half_sz ||
            cy < half_sz || cy >= static_cast<int>(height) - half_sz) {
            return false;
        }
        const size_t n = static_cast<size_t>(side) * side;
        out_zero_mean.resize(n);

        double sum = 0.0;
        size_t idx = 0;
        for (int dy = -half_sz; dy <= half_sz; ++dy) {
            const size_t row_off = static_cast<size_t>(cy + dy) * width;
            for (int dx = -half_sz; dx <= half_sz; ++dx) {
                const float v = static_cast<float>(plane[(row_off + static_cast<size_t>(cx + dx)) * stride]);
                out_zero_mean[idx++] = v;
                sum += v;
            }
        }
        const float mean = static_cast<float>(sum / static_cast<double>(n));
        double sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float d = out_zero_mean[i] - mean;
            out_zero_mean[i] = d;
            sq += static_cast<double>(d) * static_cast<double>(d);
        }
        out_std = std::sqrt(sq / static_cast<double>(n));
        out_norm = std::sqrt(sq);
        return out_norm > 1e-4;
    }

    static double patch_zncc(
        const uint8_t* sec_plane,
        uint32_t stride,
        uint32_t width,
        int sx,
        int sy,
        int half_sz,
        const std::vector<float>& tpl_zm,
        double tpl_norm
    ) {
        const int side = half_sz * 2 + 1;
        const size_t n = static_cast<size_t>(side) * side;
        double sum_s = 0.0;
        double sum_ss = 0.0;
        double sum_ts = 0.0;
        size_t idx = 0;
        for (int dy = -half_sz; dy <= half_sz; ++dy) {
            const size_t row_off = static_cast<size_t>(sy + dy) * width;
            for (int dx = -half_sz; dx <= half_sz; ++dx) {
                const double sv = static_cast<double>(sec_plane[(row_off + static_cast<size_t>(sx + dx)) * stride]);
                sum_s  += sv;
                sum_ss += sv * sv;
                sum_ts += static_cast<double>(tpl_zm[idx++]) * sv;
            }
        }
        // Since sum(tpl_zm) == 0, sum(tpl_zm * (s - mean_s)) == sum(tpl_zm * s)
        const double var_s = sum_ss - (sum_s * sum_s) / static_cast<double>(n);
        if (var_s <= 1e-4) return -1.0;
        return sum_ts / (tpl_norm * std::sqrt(var_s));
    }

    /*
     * patch_zncc() of one template over many positions of a YUY2 plane, in exact integer sums (SSE2): the search spends
     * nearly all its time here. For 9 to 19 pixel patches; reads nothing outside the patch.
     */
    class YuyPatchMatcher {
    public:
        static bool supports(uint32_t stride, int side) { return stride == 2u && side >= 9 && side <= 19; }

        YuyPatchMatcher(const uint8_t* plane, uint32_t width, int half_sz, const std::vector<float>& tpl_zm, double tpl_norm)
            : plane_(plane), row_bytes_(static_cast<size_t>(width) * 2u), half_(half_sz), side_(half_sz * 2 + 1),
              last_(side_ - 8), n_(static_cast<double>(side_) * side_), tpl_norm_(tpl_norm) {
            const int covered = side_ > 16 ? 16 : 8;      // columns the full vectors already counted
            alignas(16) int16_t mask[8];
            for (int i = 0; i < 8; ++i) mask[i] = last_ + i >= covered ? 0x00FF : 0;
            tail_mask_ = _mm_load_si128(reinterpret_cast<const __m128i*>(mask));
            for (int r = 0; r < side_; ++r) {
                const float* q = tpl_zm.data() + static_cast<size_t>(r) * static_cast<size_t>(side_);
                int16_t v[kMaxSide];
                // The template minus its first pixel: whole numbers again (the mean goes with sum_t_)
                for (int c = 0; c < side_; ++c) { v[c] = static_cast<int16_t>(std::lrint(q[c] - tpl_zm[0])); sum_t_ += v[c]; }
                for (int i = 0; i < 8; ++i) {
                    tpl_[r][i] = v[i];
                    tpl_[r][8 + i] = side_ > 16 ? v[8 + i] : int16_t{ 0 };
                    tpl_[r][16 + i] = last_ + i >= covered ? v[last_ + i] : int16_t{ 0 };
                }
            }
        }

        double operator()(int cx, int cy) const {
            const uint8_t* p = plane_ + static_cast<size_t>(cy - half_) * row_bytes_ + static_cast<size_t>(cx - half_) * 2u;
            const __m128i luma = _mm_set1_epi16(0x00FF), zero = _mm_setzero_si128();
            __m128i s1 = zero, s2 = zero, s3 = zero;      // sum s, sum s*s, sum t*s
            const auto add = [&](__m128i px, const int16_t* t) {
                s1 = _mm_add_epi32(s1, _mm_sad_epu8(px, zero));
                s2 = _mm_add_epi32(s2, _mm_madd_epi16(px, px));
                s3 = _mm_add_epi32(s3, _mm_madd_epi16(px, _mm_load_si128(reinterpret_cast<const __m128i*>(t))));
            };
            for (int r = 0; r < side_; ++r, p += row_bytes_) {
                add(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), luma), tpl_[r]);
                if (side_ > 16) add(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), luma), tpl_[r] + 8);
                add(_mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * last_)), tail_mask_), tpl_[r] + 16);
            }
            const double s = hsum(s1), ss = hsum(s2), ts = hsum(s3);
            const double var_s = ss - s * s / n_;
            if (var_s <= 1e-4) return -1.0;
            return (ts - static_cast<double>(sum_t_) * s / n_) / (tpl_norm_ * std::sqrt(var_s));
        }

    private:
        static constexpr int kMaxSide = 19;
        static double hsum(__m128i v) {
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
            return static_cast<double>(_mm_cvtsi128_si32(v));
        }

        const uint8_t* plane_;
        size_t  row_bytes_;
        int     half_, side_, last_;      // last_: first column of the overlapping last vector
        double  n_, tpl_norm_;
        int64_t sum_t_ = 0;
        __m128i tail_mask_;
        alignas(16) int16_t tpl_[kMaxSide][24]{};
    };

    static bool search_band_zncc(
        const uint8_t* sec_plane,
        uint32_t stride,
        uint32_t width,
        uint32_t height,
        int u_start,
        int u_end,
        int v_start,
        int v_end,
        int half_sz,
        const std::vector<float>& tpl_zm,
        double tpl_norm,
        double& out_best_ncc,
        double& out_best_u,
        double& out_best_v,
        bool& out_on_x_edge,
        double& out_second_ncc
    ) {
        const int min_x = half_sz;
        const int max_x = static_cast<int>(width) - 1 - half_sz;
        const int min_y = half_sz;
        const int max_y = static_cast<int>(height) - 1 - half_sz;
        const int xs0 = (std::max)(min_x, u_start);
        const int xs1 = (std::min)(max_x, u_end);
        const int ys0 = (std::max)(min_y, v_start);
        const int ys1 = (std::min)(max_y, v_end);
        if (xs0 > xs1 || ys0 > ys1) return false;

        const int nx = xs1 - xs0 + 1;
        const int ny = ys1 - ys0 + 1;
        std::vector<double> grid(static_cast<size_t>(nx) * ny, -2.0);

        std::optional<YuyPatchMatcher> fast;
        if (YuyPatchMatcher::supports(stride, half_sz * 2 + 1)) fast.emplace(sec_plane, width, half_sz, tpl_zm, tpl_norm);
        const auto zncc = [&](int sx, int sy) {
            return fast ? (*fast)(sx, sy) : patch_zncc(sec_plane, stride, width, sx, sy, half_sz, tpl_zm, tpl_norm);
        };

        double best = -2.0;
        int bx = 0, by = 0;

        // Dense scan of every candidate (same as Python cv2.matchTemplate). A step-2 coarse scan skipped
        // odd offsets: on fine texture the ZNCC peak is ~1 px wide, so a true match at an odd offset was
        // missed and a false peak won.
        for (int iy = 0; iy < ny; ++iy) {
            const int sy = ys0 + iy;
            for (int ix = 0; ix < nx; ++ix) {
                const double c = zncc(xs0 + ix, sy);
                grid[static_cast<size_t>(iy) * nx + ix] = c;
                if (c > best) {
                    best = c;
                    bx = ix;
                    by = iy;
                }
            }
        }

        // Best score away from the peak: as good as the peak itself on stripes, checks or a shirt hem
        out_second_ncc = -2.0;
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (std::abs(ix - bx) > kPeakWidthPx) out_second_ncc = (std::max)(out_second_ncc, grid[static_cast<size_t>(iy) * nx + ix]);
            }
        }

        // Ensure neighbors around best peak are computed for 2D parabolic sub-pixel fit
        auto get_cell = [&](int ix, int iy) -> double {
            double& cell = grid[static_cast<size_t>(iy) * nx + ix];
            if (cell < -1.5) {
                cell = zncc(xs0 + ix, ys0 + iy);
            }
            return cell;
        };

        double sub_dx = 0.0;
        if (bx > 0 && bx < nx - 1) {
            const double cl = get_cell(bx - 1, by);
            const double cm = best;
            const double cr = get_cell(bx + 1, by);
            const double denom = 2.0 * (cl - 2.0 * cm + cr);
            if (std::fabs(denom) > 1e-5) {
                sub_dx = std::clamp((cl - cr) / denom, -0.5, 0.5);
            }
        }

        double sub_dy = 0.0;
        if (by > 0 && by < ny - 1) {
            const double cu = get_cell(bx, by - 1);
            const double cm = best;
            const double cd = get_cell(bx, by + 1);
            const double denom = 2.0 * (cu - 2.0 * cm + cd);
            if (std::fabs(denom) > 1e-5) {
                sub_dy = std::clamp((cu - cd) / denom, -0.5, 0.5);
            }
        }

        out_best_ncc  = best;
        out_best_u    = static_cast<double>(xs0 + bx) + sub_dx;
        out_best_v    = static_cast<double>(ys0 + by) + sub_dy;
        out_on_x_edge = (bx == 0 || bx == nx - 1);
        return true;
    }

    StereoFrameResult triangulate_impl(
        const uint8_t* left_plane,
        const uint8_t* right_plane,
        uint32_t stride,
        uint32_t width,
        uint32_t height,
        const std::array<std::array<float, 3>, lm::COUNT>& lm_norm_xyc,
        double timestamp_s
    ) {
        StereoFrameResult res{};
        if (!left_plane || !right_plane || width < 64u || height < 48u) {
            return res;
        }

        const double fx = kPs4NominalFocal1280 * (static_cast<double>(width) / kPs4NominalRefW);
        const int min_z_disp = static_cast<int>(std::ceil((fx * baseline_m_) / 0.65));
        const int max_d = (std::max)(48, (std::min)(static_cast<int>(width) / 3, min_z_disp));
        const int v_off_int = static_cast<int>(std::lround(vertical_offset_px_));
        constexpr int kVertTol = 3;

        // Core landmarks to triangulate (torso + arms + legs)
        static constexpr int kTargetJoints[] = {
            lm::NOSE,
            lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER,
            lm::LEFT_ELBOW,    lm::RIGHT_ELBOW,
            lm::LEFT_WRIST,    lm::RIGHT_WRIST,
            lm::LEFT_HIP,      lm::RIGHT_HIP,
            lm::LEFT_KNEE,     lm::RIGHT_KNEE,
            lm::LEFT_ANKLE,    lm::RIGHT_ANKLE     // camera pitch (skeleton_calibration.hpp)
        };

        std::vector<float> tpl_zm;
        std::vector<float> rev_zm;
        std::vector<double> vert_residuals;
        std::vector<double> torso_zs;
        std::vector<double> torso_xs;
        std::vector<double> torso_ys;

        for (int j : kTargetJoints) {
            const float conf = lm_norm_xyc[j][2];
            // Written so NaN confidence / coordinates are skipped (NaN fails every comparison).
            if (!(conf >= 0.30f) || !std::isfinite(lm_norm_xyc[j][0]) || !std::isfinite(lm_norm_xyc[j][1])) continue;

            const double u_p_f = static_cast<double>(lm_norm_xyc[j][0]) * static_cast<double>(width);
            const double v_p_f = static_cast<double>(lm_norm_xyc[j][1]) * static_cast<double>(height);
            const int u_p = static_cast<int>(std::lround(u_p_f));
            const int v_p = static_cast<int>(std::lround(v_p_f));
            const bool is_arm = (j == lm::LEFT_ELBOW || j == lm::RIGHT_ELBOW ||
                                 j == lm::LEFT_WRIST || j == lm::RIGHT_WRIST);

            int half_sz = 6;
            double p_std = 0.0, p_norm = 0.0;
            if (!extract_patch(right_plane, stride, width, height, u_p, v_p, half_sz, tpl_zm, p_std, p_norm)) {
                continue;
            }
            if (p_std < 8.0) {
                if (is_arm) {
                    half_sz = 9;
                    if (!extract_patch(right_plane, stride, width, height, u_p, v_p, half_sz, tpl_zm, p_std, p_norm) ||
                        p_std < 6.5) {
                        continue;
                    }
                } else {
                    continue;
                }
            }

            // "right" band is primary. Geometric-left primary (default) -> match in the "left" band at
            // u_left = u_right - disp (disp >= 0); otherwise at u_left = u_right + disp. v_left = v_right + v_off.
            const int v_center = v_p + v_off_int;
            double best_ncc = -2.0, best_u = 0.0, best_v = 0.0, second_ncc = -2.0;
            bool on_edge = false;
            bool found = false;

            const DispPrior& pr = priors_[j];
            const bool prior_fresh =
                pr.valid && timestamp_s >= pr.ts_s && (timestamp_s - pr.ts_s) <= kNarrowPriorMaxAgeS;
            if (prior_fresh) {
                const double dt_p = timestamp_s - pr.ts_s;
                const double pred_d = pr.disp_px + std::clamp(pr.vel_px_s * dt_p, -40.0, 40.0);
                const int d_lo = (std::max)(0, static_cast<int>(pred_d) - kNarrowSearchHalfPx);
                const int d_hi = (std::min)(max_d, static_cast<int>(pred_d) + kNarrowSearchHalfPx + 1);
                if (d_hi - d_lo >= 4 && d_hi - d_lo < max_d) {
                    const int nu0 = primary_is_geometric_left_ ? (u_p - d_hi) : (u_p + d_lo);
                    const int nu1 = primary_is_geometric_left_ ? (u_p - d_lo) : (u_p + d_hi);
                    if (search_band_zncc(
                            left_plane, stride, width, height,
                            nu0, nu1, v_center - kVertTol, v_center + kVertTol,
                            half_sz, tpl_zm, p_norm, best_ncc, best_u, best_v, on_edge, second_ncc) &&
                        best_ncc >= kNarrowAcceptNcc && !on_edge && best_ncc - second_ncc >= kMinPeakGap) {
                        found = true;
                    }
                }
                if (found) ++narrow_hits_;
                else ++narrow_misses_;
            }

            if (!found) {
                const int fu0 = primary_is_geometric_left_ ? (u_p - max_d) : u_p;
                const int fu1 = primary_is_geometric_left_ ? u_p : (u_p + max_d);
                if (!search_band_zncc(
                        left_plane, stride, width, height,
                        fu0, fu1, v_center - kVertTol, v_center + kVertTol,
                        half_sz, tpl_zm, p_norm, best_ncc, best_u, best_v, on_edge, second_ncc)) {
                    continue;
                }
                if (best_ncc - second_ncc < kMinPeakGap) continue;   // many places look the same: no depth is better than a wrong one
                // Band cut by the frame edge: a peak on the cut is a false lock (the true match is outside
                // the image), so this joint gets no stereo. The disp ~ 0 end is rejected by triangulate_point.
                const bool band_clamped = (fu0 < half_sz) || (fu1 > static_cast<int>(width) - 1 - half_sz);
                if (on_edge && band_clamped) {
                    continue;
                }
            }

            // Template, reverse check and vertical residual are all centred on the integer pixel (u_p, v_p):
            // measure against it, not against the float landmark, to avoid a +-0.5 px sawtooth bias.
            const double u_p_d = static_cast<double>(u_p);
            const double v_p_d = static_cast<double>(v_p);
            const double disp = primary_is_geometric_left_ ? (u_p_d - best_u) : (best_u - u_p_d);
            if (best_ncc < 0.50) {
                bool prior_ok = false;
                if (is_arm && best_ncc >= 0.38 && pr.valid &&
                    timestamp_s > pr.ts_s && (timestamp_s - pr.ts_s) <= kNarrowPriorMaxAgeS) {
                    const double pred_d = pr.disp_px + std::clamp(pr.vel_px_s * (timestamp_s - pr.ts_s), -40.0, 40.0);
                    if (std::fabs(disp - pred_d) <= 6.5) {
                        prior_ok = true;
                    }
                }
                if (!prior_ok) continue;
            }

            // Bidirectional consistency check on arm joints
            if (is_arm) {
                const int u_s_chk = static_cast<int>(std::lround(best_u));
                const int v_s_chk = static_cast<int>(std::lround(best_v));
                double r_std = 0.0, r_norm = 0.0;
                if (extract_patch(left_plane, stride, width, height, u_s_chk, v_s_chk, half_sz, rev_zm, r_std, r_norm)) {
                    double rev_ncc = -2.0, rev_u = 0.0, rev_v = 0.0;
                    bool rev_edge = false;
                    const int rev_half = (std::max)(24, (std::min)(max_d / 2, 48));
                    if (search_band_zncc(
                            right_plane, stride, width, height,
                            u_p - rev_half, u_p + rev_half, v_p - 2, v_p + 2,
                            half_sz, rev_zm, r_norm, rev_ncc, rev_u, rev_v, rev_edge, second_ncc)) {
                        if (rev_ncc < 0.45 || std::fabs(rev_u - u_p_d) > 2.0) {
                            continue;
                        }
                    }
                }
            }

            double xm = 0.0, ym = 0.0, zm = 0.0;
            if (!triangulate_point(u_p_f, v_p_f, disp, width, height, baseline_m_, xm, ym, zm)) {
                continue;
            }

            // Update velocity-guided disparity prior
            if (pr.valid && timestamp_s > pr.ts_s && (timestamp_s - pr.ts_s) <= 0.25) {
                const double dt_p = (std::max)(0.004, timestamp_s - pr.ts_s);
                const double inst_v = std::clamp((disp - pr.disp_px) / dt_p, -200.0, 200.0);
                priors_[j].vel_px_s = 0.60 * pr.vel_px_s + 0.40 * inst_v;
            } else {
                priors_[j].vel_px_s = 0.0;
            }
            priors_[j].disp_px = disp;
            priors_[j].ts_s = timestamp_s;
            priors_[j].valid = true;

            // Depth uncertainty grows quadratically with Z: sigma_z ~= (Z^2 / (fx * B)) * sigma_d
            const double sigma_d = (best_ncc >= 0.75) ? 0.35 : 0.70;
            const double sigma_z = std::clamp((zm * zm * sigma_d) / (fx * baseline_m_), 0.015, 0.20);

            auto& obs = res.joints[j];
            obs.valid = true;
            obs.x_m = xm;
            obs.y_m = ym;
            obs.z_m = zm;
            obs.disparity_px = disp;
            obs.ncc = best_ncc;
            obs.sigma_z_m = sigma_z;
            ++res.matched_count;

            if (best_ncc >= 0.65) {
                vert_residuals.push_back(best_v - v_p_d);
            }
            if (j == lm::LEFT_SHOULDER || j == lm::RIGHT_SHOULDER ||
                j == lm::LEFT_HIP || j == lm::RIGHT_HIP || j == lm::NOSE) {
                torso_zs.push_back(zm);
                torso_xs.push_back(xm);
                torso_ys.push_back(ym);
            }
        }

        // Update dynamic vertical epipolar offset (vL - vR) via robust median
        if (vert_residuals.size() >= 2u) {
            std::sort(vert_residuals.begin(), vert_residuals.end());
            const double med_v = vert_residuals[vert_residuals.size() / 2u];
            vertical_offset_px_ = std::clamp(vertical_offset_px_ * 0.90 + med_v * 0.10, -12.0, 12.0);
        }

        if (!torso_zs.empty()) {
            std::sort(torso_zs.begin(), torso_zs.end());
            std::sort(torso_xs.begin(), torso_xs.end());
            std::sort(torso_ys.begin(), torso_ys.end());
            res.has_stereo_depth = true;
            res.torso_depth_m = torso_zs[torso_zs.size() / 2u];
            res.center_x_m    = torso_xs[torso_xs.size() / 2u];
            res.center_y_m    = torso_ys[torso_ys.size() / 2u];
        }
        return res;
    }

    double baseline_m_ = kPs4StereoBaselineM;
    bool   primary_is_geometric_left_ = true;
    double vertical_offset_px_ = 0.0;
    std::array<DispPrior, lm::COUNT> priors_{};
    uint64_t narrow_hits_ = 0;
    uint64_t narrow_misses_ = 0;
};

} // namespace skalitz
