/*
 * body_plausibility.hpp — is this landmark result a person at all? (pure C++20, no ONNX Runtime, no Win32)
 *
 * Shared by LPSCamService (multi_body_tracker.hpp) and the webcam module of Legacy Lab (WCam), so that both refuse the
 * same coats, chairs and curtains.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>

#include "../include/lpscam.h"
#include "../skalitz_cpp/vec3.hpp"

namespace lpscam {
namespace mbt {

namespace lm = skalitz::lm;

inline double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }

struct Plausibility {
    bool   ok = false;
    double score = 0.0;
};

/*
 * Port of player_reid._evaluate_plausibility (without the optional segmentation cross-check). `acquiring` = the
 * strict empty-slot gate (shoulders >= 0.50 / both >= 0.36, >= 8 points with vis >= 0.15, bbox height >= 0.22,
 * head above the shoulders or a tall upright back, aspect >= 0.35, score >= 4.6). w/h = source pixels.
 */
inline Plausibility evaluate_plausibility(const LPSCamBodySlot& s, int w, int h, bool acquiring) {
    Plausibility r{};
    const auto& L = s.landmarks;
    const auto vis = [&](int i) { return static_cast<double>(L[i].visibility); };
    const double sh_l_vis = vis(lm::LEFT_SHOULDER), sh_r_vis = vis(lm::RIGHT_SHOULDER);
    const double sh_min = (std::min)(sh_l_vis, sh_r_vis);
    const double sh_max = (std::max)(sh_l_vis, sh_r_vis);
    if (!(sh_max >= (acquiring ? 0.50 : 0.25))) return r;

    const double hip_vis = (std::max)(vis(lm::LEFT_HIP), vis(lm::RIGHT_HIP));
    const double nose_vis = vis(lm::NOSE);
    if (acquiring) {
        if (sh_min < 0.36) return r;
    } else if (sh_min < 0.18) {
        if (!(sh_min >= 0.04 && (hip_vis >= 0.25 || nose_vis >= 0.25))) return r;
    }

    const double slx = L[lm::LEFT_SHOULDER].x, sly = L[lm::LEFT_SHOULDER].y;
    const double srx = L[lm::RIGHT_SHOULDER].x, sry = L[lm::RIGHT_SHOULDER].y;
    const double sh_y = (sly + sry) * 0.5;
    const double sh_w = std::hypot(srx - slx, sry - sly);
    if (sh_w > 0.80) return r;
    if (acquiring && sh_w < 0.045) return r;

    int n_pts = 0;
    double x_min = 0.0, x_max = 0.0, y_min = 0.0, y_max = 0.0;
    for (int i = 0; i < lm::COUNT; ++i) {
        if (static_cast<double>(L[i].visibility) >= 0.15) {
            const double x = L[i].x, y = L[i].y;
            if (n_pts == 0) { x_min = x_max = x; y_min = y_max = y; }
            x_min = (std::min)(x_min, x); x_max = (std::max)(x_max, x);
            y_min = (std::min)(y_min, y); y_max = (std::max)(y_max, y);
            ++n_pts;
        }
    }
    if (n_pts < (acquiring ? 8 : 6)) return r;

    const double hip_y_est = hip_vis >= 0.30
        ? (static_cast<double>(L[lm::LEFT_HIP].y) + static_cast<double>(L[lm::RIGHT_HIP].y)) * 0.5 : sh_y;
    const bool floor_human = !acquiring && (std::max)(sh_y, hip_y_est) >= 0.50 && sh_max >= 0.45 &&
                             (hip_vis >= 0.45 || nose_vis >= 0.45) && n_pts >= 8;
    if (hip_vis >= 0.30) {
        const double hip_y = hip_y_est;
        const double nose_y = L[lm::NOSE].y;
        if (acquiring && hip_y < sh_y - 0.05) return r;
        const bool is_floor_bend = floor_human || (sh_y >= 0.42 && sh_max >= 0.35 && sh_w >= 0.04);
        if (!is_floor_bend && hip_y < sh_y - 0.14 && hip_y < nose_y - 0.10) return r;
    }

    const double bbox_w = x_max - x_min;
    const double bbox_h = y_max - y_min;
    const double min_bbox_h = acquiring ? 0.22 : (floor_human ? 0.08 : 0.12);
    const double min_bbox_w = acquiring ? 0.06 : (bbox_h >= 0.24 ? 0.008 : 0.05);
    if (bbox_h < min_bbox_h || bbox_w < min_bbox_w) return r;
    if (sh_w < 0.028 && bbox_h < 0.24 && !floor_human) return r;
    if (acquiring && (sh_w / (std::max)(0.22, bbox_h)) < 0.11) return r;

    if (acquiring) {
        static constexpr int kFace[5] = { 0, 2, 5, 7, 8 };   // _HEAD_FACE_INDICES
        double sum_y = 0.0;
        int n_face = 0;
        for (int fi : kFace) {
            if (static_cast<double>(L[fi].visibility) >= 0.45) { sum_y += L[fi].y; ++n_face; }
        }
        const bool has_head = n_face >= 2 && (sum_y / n_face) <= (sh_y + 0.06);
        const bool tall_upright_back = bbox_h >= 0.42 && sh_w >= 0.08 && hip_vis >= 0.50;
        if (!(has_head || tall_upright_back)) return r;
    }

    const bool strong_upper_body = nose_vis >= 0.45 && sh_min >= 0.45 && sh_w >= 0.08;
    const double px_w = (w > 0 && h > 0) ? bbox_w * static_cast<double>(w) : bbox_w;
    const double px_h = (w > 0 && h > 0) ? bbox_h * static_cast<double>(h) : bbox_h;
    const double aspect = px_h / (std::max)(1e-3, px_w);
    const double min_aspect = acquiring ? 0.35 : (floor_human ? 0.08 : (strong_upper_body ? 0.22 : 0.28));
    if (aspect < min_aspect) return r;

    static constexpr int kCore[13] = {
        lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_ELBOW, lm::RIGHT_ELBOW, lm::LEFT_WRIST,
        lm::RIGHT_WRIST, lm::LEFT_HIP, lm::RIGHT_HIP, lm::LEFT_KNEE, lm::RIGHT_KNEE, lm::LEFT_ANKLE, lm::RIGHT_ANKLE
    };
    double score = 0.0;
    for (int j : kCore) {
        score += 0.5 * (clamp01(L[j].visibility) + clamp01(L[j].presence));
    }
    const bool tall_profile_spin = bbox_h >= 0.35 && sh_w >= 0.045;
    const double min_score = acquiring ? 4.6
        : (strong_upper_body ? 1.75 : (floor_human ? 2.0 : (tall_profile_spin ? 2.6 : 3.2)));
    r.score = score;
    if (score < min_score) return r;
    r.ok = true;
    return r;
}

/*
 * _torso_segmentation_human_ratio + its acquisition rule: false when the network sees almost no person inside the
 * torso box (curtains, bedsheets, a fan). `prob` = mw x mh person probabilities of the full frame. Mean probability
 * and share >= 0.35 are returned when asked for.
 */
inline bool torso_segmentation_human(const LPSCamBodySlot& s, const float* prob, int mw, int mh,
                                     double* out_mean = nullptr, double* out_cov = nullptr) {
    const auto& a = s.landmarks[lm::LEFT_SHOULDER];
    const auto& b = s.landmarks[lm::RIGHT_SHOULDER];
    const auto& c = s.landmarks[lm::LEFT_HIP];
    const auto& d = s.landmarks[lm::RIGHT_HIP];
    const double sum = static_cast<double>(a.x) + a.y + b.x + b.y + c.x + c.y + d.x + d.y;
    if (!prob || !std::isfinite(sum) || std::fabs(sum) > 1e4) return true;   // no evidence
    const double scx = 0.5 * (static_cast<double>(a.x) + b.x), scy = 0.5 * (static_cast<double>(a.y) + b.y);
    const double shw = (std::max)(0.05, std::hypot(static_cast<double>(b.x) - a.x, static_cast<double>(b.y) - a.y));
    double hcx = scx, hcy = (std::min)(0.96, scy + shw * 1.15);
    if ((std::max)(c.visibility, d.visibility) >= 0.30) {
        hcx = 0.5 * (static_cast<double>(c.x) + d.x);
        hcy = 0.5 * (static_cast<double>(c.y) + d.y);
    }
    const double cx = 0.5 * (scx + hcx);
    const double y_top = (std::max)(0.0, (std::min)(scy, hcy));
    double y_bot = (std::min)(1.0, (std::max)(scy, hcy));
    if (y_bot - y_top < 0.04) y_bot = (std::min)(1.0, y_top + (std::max)(0.08, shw * 0.9));
    const double half_w = (std::max)(0.03, shw * 0.38);
    const auto px = [](double v) { return static_cast<int>(std::nearbyint(v)); };
    const int x0 = (std::max)(0, (std::min)(mw - 1, px((cx - half_w) * mw)));
    const int x1 = (std::max)(x0 + 1, (std::min)(mw, px((cx + half_w) * mw)));
    const int y0 = (std::max)(0, (std::min)(mh - 1, px(y_top * mh)));
    const int y1 = (std::max)(y0 + 1, (std::min)(mh, px(y_bot * mh)));
    double total = 0.0;
    int hits = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const float p = prob[static_cast<size_t>(y) * static_cast<size_t>(mw) + static_cast<size_t>(x)];
            total += p;
            hits += p >= 0.35f ? 1 : 0;
        }
    }
    const double n = static_cast<double>(x1 - x0) * (y1 - y0);
    const double mean = total / n, cov = hits / n;
    if (out_mean) *out_mean = mean;
    if (out_cov) *out_cov = cov;
    return !(mean < 0.28 && cov < 0.25);
}

} // namespace mbt
} // namespace lpscam
