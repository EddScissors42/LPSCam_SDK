/*
 * LPSCamService — per-body landmark ROI state (pure C++20, no ONNX Runtime, no Win32)
 *
 * The BlazePose landmark model follows a person by cropping around last frame's landmarks. That state used to
 * live inside OnnxPoseBackend (one body). It is now owned by each body track, so one ORT session serves up to
 * LPSCAM_MAX_BODIES bodies (native/tracking/multi_body_tracker.hpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace lpscam {

struct TrackRoiState {
    bool                  prev_tracked = false;
    float                 prev_bbox[4] = { 0.2f, 0.1f, 0.8f, 0.9f };   // normalized x0, y0, x1, y1 (EMA)
    std::array<float, 66> prev_lm_xy{};                                 // 33 x (x, y), normalized
    bool                  has_axis = false;
    float                 axis[4] = {};   // the model's own crop points, source px, smoothed: mid-hip x, y and the vector to the full-body scale point

    void reset() { *this = TrackRoiState{}; }
};

/// Square landmark crop in source pixels (centre + side), turned clockwise in the picture by `rot` radians.
struct RoiSquare {
    float cx = 0.0f, cy = 0.0f, side = 0.0f, rot = 0.0f;
};

/// Lean of a body axis (hip -> scale point, source px, y down): 0 upright, positive to the right of the picture.
inline float axis_lean(float dx, float dy) {
    return std::isfinite(dx) && std::isfinite(dy) && std::hypot(dx, dy) >= 16.0f ? std::atan2(dx, -dy) : 0.0f;
}

/*
 * MediaPipe's crop: centred on the hips, 2.5 x the distance to the scale point, turned so that the body stands upright
 * in it. The landmark model only knows upright people: in a crop that is not turned it read a lean of 30 degrees as 14
 * and lost the body over 60. False: this axis gives no crop.
 */
inline bool roi_from_axis(const float axis[4], float src_w, float src_h, RoiSquare& r) {
    const float len = std::hypot(axis[2], axis[3]);
    if (!std::isfinite(axis[0]) || !std::isfinite(axis[1]) || !std::isfinite(len) || len < 16.0f) return false;
    r.cx = axis[0];
    r.cy = axis[1];
    r.side = std::clamp(2.5f * len, src_h * 0.20f, (std::max)(src_w, src_h) * 1.5f);
    r.rot = axis_lean(axis[2], axis[3]);
    return true;
}

/*
 * Follows the model's crop points: still for a body at rest (their noise would shake the crop and the pose with it),
 * quick for one that moves. The gain grows with the distance to the new points, as in MediaPipe's one-euro filter.
 */
inline void follow_axis(TrackRoiState& roi, const float axis[4], bool fresh) {
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(axis[k])) { roi.has_axis = false; return; }
    }
    float gain = 1.0f;
    if (!fresh && roi.has_axis) {
        float off = 0.0f;
        for (int k = 0; k < 4; ++k) off = (std::max)(off, std::fabs(axis[k] - roi.axis[k]));
        const float x = 40.0f * off / (std::max)(std::hypot(roi.axis[2], roi.axis[3]), 16.0f);
        gain = x / (1.0f + x);
    }
    for (int k = 0; k < 4; ++k) roi.axis[k] += gain * (axis[k] - roi.axis[k]);
    roi.has_axis = true;
}

/*
 * The crop from a smoothed bbox, for a body without crop points: 1.45 x the larger bbox side, at least 45% of the frame height, at most the full frame.
 */
inline RoiSquare roi_from_bbox(const float bbox[4], float src_w, float src_h) {
    RoiSquare r;
    const float bw = (bbox[2] - bbox[0]) * src_w;
    const float bh = (bbox[3] - bbox[1]) * src_h;
    const float span = (bw > bh ? bw : bh) * 1.45f;
    const float min_side = src_h * 0.45f;
    const float max_side = src_w > src_h ? src_w : src_h;
    r.side = span < min_side ? min_side : (span > max_side ? max_side : span);
    r.cx = ((bbox[0] + bbox[2]) * 0.5f) * src_w;
    r.cy = ((bbox[1] + bbox[3]) * 0.5f) * src_h;
    return r;
}

} // namespace lpscam
