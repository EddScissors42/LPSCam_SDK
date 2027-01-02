/*
 * LPSCamService — BlazePose person detector math (pure C++20, no ONNX Runtime, no Win32)
 *
 * Port of the MediaPipe pose_detection graph post-processing:
 *   - SsdAnchorsCalculator            -> generate_ssd_anchors()
 *   - TensorsToDetectionsCalculator   -> decode_detections()
 *   - NonMaxSuppressionCalculator     -> weighted_nms()   (WEIGHTED algorithm, IoU overlap)
 *   - DetectionLetterboxRemoval       -> remove_letterbox()
 *   - AlignmentPointsRects + RectTransformation (scale 1.25, square) -> detection_roi()
 *
 * Kept free of ORT so `native/skalitz_cpp/parity_cli.cpp` (--test-ssd-anchors, --feed-detector-decode) can test
 * it against an independent Python implementation (tests/test_pose_detector.py).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "track_roi_state.hpp"

namespace lpscam {

/// One person found by the detector. Box and keypoints are normalized to the FULL source frame [0..1].
struct PersonDetection {
    float score = 0.0f;
    float xmin = 0.0f, ymin = 0.0f, xmax = 0.0f, ymax = 0.0f;
    /// 0 = hip centre, 1 = full-body scale point, 2 = shoulder centre, 3 = upper-body scale point.
    float kp[4][2] = {};
    /// Landmark ROI in source pixels: centre = kp0, side = 2 * |kp1 - kp0|px * 1.25, turned with a leaning body.
    float roi_cx = 0.0f, roi_cy = 0.0f, roi_side = 0.0f, roi_rot = 0.0f;
};

namespace detector {

inline constexpr int kInputSize = 224;
inline constexpr int kNumAnchors = 2254;
inline constexpr int kNumCoords = 12;     // box cx, cy, w, h + 4 keypoints * (x, y)
inline constexpr int kNumKeypoints = 4;
inline constexpr float kDefaultMinScore = 0.5f;
inline constexpr float kScoreClip = 100.0f;
inline constexpr float kNmsIou = 0.3f;
inline constexpr float kRoiScale = 1.25f;

struct SsdAnchor {
    float x_center = 0.0f, y_center = 0.0f, w = 1.0f, h = 1.0f;
};

/// MediaPipe pose_detection SsdAnchorsCalculatorOptions (pose_detection_cpu.pbtxt).
struct SsdAnchorOptions {
    int num_layers = 5;
    int strides[5] = { 8, 16, 32, 32, 32 };
    int input_size_w = kInputSize;
    int input_size_h = kInputSize;
    float min_scale = 0.1484375f;
    float max_scale = 0.75f;
    float anchor_offset_x = 0.5f;
    float anchor_offset_y = 0.5f;
    float aspect_ratio = 1.0f;                     // aspect_ratios: [1.0]
    float interpolated_scale_aspect_ratio = 1.0f;
    bool fixed_anchor_size = true;
};

inline float ssd_scale(float min_scale, float max_scale, int stride_index, int num_strides) {
    if (num_strides == 1) return (min_scale + max_scale) * 0.5f;
    return min_scale + (max_scale - min_scale) * static_cast<float>(stride_index) / static_cast<float>(num_strides - 1);
}

/// Anchor order = per merged same-stride layer group: y, x, anchor (matches the model's Concat order 8, 16, 32).
inline std::vector<SsdAnchor> generate_ssd_anchors(const SsdAnchorOptions& o = {}) {
    std::vector<SsdAnchor> anchors;
    anchors.reserve(kNumAnchors);
    int layer_id = 0;
    while (layer_id < o.num_layers) {
        std::vector<float> anchor_w;
        std::vector<float> anchor_h;
        int last = layer_id;
        while (last < o.num_layers && o.strides[last] == o.strides[layer_id]) {
            const float scale = ssd_scale(o.min_scale, o.max_scale, last, o.num_layers);
            // aspect_ratios = [aspect_ratio]
            {
                const float rs = std::sqrt(o.aspect_ratio);
                anchor_h.push_back(scale / rs);
                anchor_w.push_back(scale * rs);
            }
            if (o.interpolated_scale_aspect_ratio > 0.0f) {
                const float scale_next = (last == o.num_layers - 1)
                    ? 1.0f : ssd_scale(o.min_scale, o.max_scale, last + 1, o.num_layers);
                const float s = std::sqrt(scale * scale_next);
                const float rs = std::sqrt(o.interpolated_scale_aspect_ratio);
                anchor_h.push_back(s / rs);
                anchor_w.push_back(s * rs);
            }
            ++last;
        }
        const int stride = o.strides[layer_id];
        const int fm_h = (o.input_size_h + stride - 1) / stride;
        const int fm_w = (o.input_size_w + stride - 1) / stride;
        for (int y = 0; y < fm_h; ++y) {
            for (int x = 0; x < fm_w; ++x) {
                for (size_t a = 0; a < anchor_w.size(); ++a) {
                    SsdAnchor an;
                    an.x_center = (static_cast<float>(x) + o.anchor_offset_x) / static_cast<float>(fm_w);
                    an.y_center = (static_cast<float>(y) + o.anchor_offset_y) / static_cast<float>(fm_h);
                    if (o.fixed_anchor_size) {
                        an.w = 1.0f;
                        an.h = 1.0f;
                    } else {
                        an.w = anchor_w[a];
                        an.h = anchor_h[a];
                    }
                    anchors.push_back(an);
                }
            }
        }
        layer_id = last;
    }
    return anchors;
}

inline float sigmoid_clipped(float logit) {
    if (!std::isfinite(logit)) return 0.0f;
    const float x = std::clamp(logit, -kScoreClip, kScoreClip);
    return 1.0f / (1.0f + std::exp(-x));
}

/// Decodes raw model outputs (regressors [n, 12], score logits [n]) in letterboxed-input normalized space.
/// ROI fields are left 0 (filled after letterbox removal).
inline std::vector<PersonDetection> decode_detections(
    const float* raw_boxes,
    const float* raw_scores,
    const std::vector<SsdAnchor>& anchors,
    float min_score = kDefaultMinScore
) {
    std::vector<PersonDetection> out;
    if (!raw_boxes || !raw_scores) return out;
    const float inv = 1.0f / static_cast<float>(kInputSize);
    for (size_t i = 0; i < anchors.size(); ++i) {
        const float score = sigmoid_clipped(raw_scores[i]);
        if (!(score >= min_score)) continue;
        const float* r = raw_boxes + i * kNumCoords;
        bool finite = true;
        for (int k = 0; k < kNumCoords; ++k) finite = finite && std::isfinite(r[k]);
        if (!finite) continue;
        const SsdAnchor& a = anchors[i];
        const float cx = r[0] * inv * a.w + a.x_center;
        const float cy = r[1] * inv * a.h + a.y_center;
        const float w = r[2] * inv * a.w;
        const float h = r[3] * inv * a.h;
        PersonDetection d;
        d.score = score;
        d.xmin = cx - w * 0.5f;
        d.ymin = cy - h * 0.5f;
        d.xmax = cx + w * 0.5f;
        d.ymax = cy + h * 0.5f;
        for (int k = 0; k < kNumKeypoints; ++k) {
            d.kp[k][0] = r[4 + 2 * k] * inv * a.w + a.x_center;
            d.kp[k][1] = r[4 + 2 * k + 1] * inv * a.h + a.y_center;
        }
        out.push_back(d);
    }
    return out;
}

inline float box_iou(const PersonDetection& a, const PersonDetection& b) {
    const float aw = a.xmax - a.xmin, ah = a.ymax - a.ymin;
    const float bw = b.xmax - b.xmin, bh = b.ymax - b.ymin;
    if (aw <= 0.0f || ah <= 0.0f || bw <= 0.0f || bh <= 0.0f) return 0.0f;
    const float ix = (std::min)(a.xmax, b.xmax) - (std::max)(a.xmin, b.xmin);
    const float iy = (std::min)(a.ymax, b.ymax) - (std::max)(a.ymin, b.ymin);
    if (ix <= 0.0f || iy <= 0.0f) return 0.0f;
    const float inter = ix * iy;
    const float uni = aw * ah + bw * bh - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

/// MediaPipe WEIGHTED NMS: clusters (IoU > threshold with the top remaining detection) are replaced by the
/// score-weighted average of their boxes and keypoints; the cluster keeps the top score. Ties keep input order.
inline std::vector<PersonDetection> weighted_nms(std::vector<PersonDetection> dets, float iou_threshold = kNmsIou,
                                                 int max_out = -1) {
    std::stable_sort(dets.begin(), dets.end(),
                     [](const PersonDetection& a, const PersonDetection& b) { return a.score > b.score; });
    std::vector<PersonDetection> out;
    std::vector<PersonDetection> remaining = std::move(dets);
    while (!remaining.empty() && (max_out < 0 || static_cast<int>(out.size()) < max_out)) {
        const PersonDetection top = remaining.front();
        std::vector<PersonDetection> rest;
        double wsum = 0.0, bx[4] = {}, kp[kNumKeypoints][2] = {};
        for (const auto& d : remaining) {
            if (box_iou(top, d) > iou_threshold || &d == &remaining.front()) {
                const double w = d.score;
                wsum += w;
                bx[0] += w * d.xmin; bx[1] += w * d.ymin; bx[2] += w * d.xmax; bx[3] += w * d.ymax;
                for (int k = 0; k < kNumKeypoints; ++k) {
                    kp[k][0] += w * d.kp[k][0];
                    kp[k][1] += w * d.kp[k][1];
                }
            } else {
                rest.push_back(d);
            }
        }
        PersonDetection m = top;
        if (wsum > 0.0) {
            m.xmin = static_cast<float>(bx[0] / wsum); m.ymin = static_cast<float>(bx[1] / wsum);
            m.xmax = static_cast<float>(bx[2] / wsum); m.ymax = static_cast<float>(bx[3] / wsum);
            for (int k = 0; k < kNumKeypoints; ++k) {
                m.kp[k][0] = static_cast<float>(kp[k][0] / wsum);
                m.kp[k][1] = static_cast<float>(kp[k][1] / wsum);
            }
        }
        out.push_back(m);
        remaining = std::move(rest);
    }
    return out;
}

/// Square letterbox of a src_w x src_h frame into the detector input: the input covers a square of side
/// max(w, h) px centred on the frame; everything outside the frame is padding.
struct Letterbox {
    float x0 = 0.0f, y0 = 0.0f, side = 1.0f;   // source pixels
};

inline Letterbox make_letterbox(int src_w, int src_h) {
    Letterbox lb;
    lb.side = static_cast<float>((std::max)(src_w, src_h));
    lb.x0 = (static_cast<float>(src_w) - lb.side) * 0.5f;
    lb.y0 = (static_cast<float>(src_h) - lb.side) * 0.5f;
    return lb;
}

inline void detection_roi(PersonDetection& d, int src_w, int src_h) {
    const float x0 = d.kp[0][0] * static_cast<float>(src_w);
    const float y0 = d.kp[0][1] * static_cast<float>(src_h);
    const float x1 = d.kp[1][0] * static_cast<float>(src_w);
    const float y1 = d.kp[1][1] * static_cast<float>(src_h);
    d.roi_cx = x0;
    d.roi_cy = y0;
    d.roi_side = 2.0f * std::sqrt((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0)) * kRoiScale;
    d.roi_rot = axis_lean(x1 - x0, y1 - y0);
}

/// Maps detections from letterboxed-input normalized space to full-frame normalized space and fills the ROI.
inline void remove_letterbox(std::vector<PersonDetection>& dets, int src_w, int src_h) {
    if (src_w <= 0 || src_h <= 0) return;
    const Letterbox lb = make_letterbox(src_w, src_h);
    const float sx = lb.side / static_cast<float>(src_w), ox = lb.x0 / static_cast<float>(src_w);
    const float sy = lb.side / static_cast<float>(src_h), oy = lb.y0 / static_cast<float>(src_h);
    for (auto& d : dets) {
        d.xmin = ox + d.xmin * sx; d.xmax = ox + d.xmax * sx;
        d.ymin = oy + d.ymin * sy; d.ymax = oy + d.ymax * sy;
        for (int k = 0; k < kNumKeypoints; ++k) {
            d.kp[k][0] = ox + d.kp[k][0] * sx;
            d.kp[k][1] = oy + d.kp[k][1] * sy;
        }
        detection_roi(d, src_w, src_h);
    }
}

/// Full post-processing: decode -> weighted NMS -> letterbox removal + ROI.
inline std::vector<PersonDetection> postprocess(const float* raw_boxes, const float* raw_scores,
                                                const std::vector<SsdAnchor>& anchors, int src_w, int src_h,
                                                float min_score = kDefaultMinScore, int max_out = -1) {
    auto dets = weighted_nms(decode_detections(raw_boxes, raw_scores, anchors, min_score), kNmsIou, max_out);
    remove_letterbox(dets, src_w, src_h);
    return dets;
}

} // namespace detector
} // namespace lpscam
