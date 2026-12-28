/*
 * LPSCamService — per-body landmark ROI state (pure C++20, no ONNX Runtime, no Win32)
 *
 * The BlazePose landmark model follows a person by cropping around last frame's landmarks. That state used to
 * live inside OnnxPoseBackend (one body). It is now owned by each body track, so one ORT session serves up to
 * LPSCAM_MAX_BODIES bodies (native/service/multi_body_tracker.hpp).
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>

namespace lpscam {

struct TrackRoiState {
    bool                  prev_tracked = false;
    float                 prev_bbox[4] = { 0.2f, 0.1f, 0.8f, 0.9f };   // normalized x0, y0, x1, y1 (EMA)
    std::array<float, 66> prev_lm_xy{};                                 // 33 x (x, y), normalized

    void reset() { *this = TrackRoiState{}; }
};

/// Square landmark crop in source pixels (centre + side).
struct RoiSquare {
    float cx = 0.0f, cy = 0.0f, side = 0.0f;
};

/*
 * The crop the landmark backend uses when following a body from its smoothed bbox (the 1P rule that predates the
 * multi-body tracker): 1.45 x the larger bbox side, at least 45% of the frame height, at most the full frame.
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
