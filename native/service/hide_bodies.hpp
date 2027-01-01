/*
 * Takes people out of a network's input picture, so that it looks at somebody else:
 *   - Person detector: with a tracked dancer in the picture it nearly always returns the strongest person alone. Python
 *     paints the dancer's whole column grey (second_player_probe._maybe_probe_second_player); in a tight row that hides
 *     the neighbours too.
 *   - Landmark crop: side by side, the crop of one dancer shows their neighbours and the pose jumps onto them.
 * Only the body goes: head, torso, arms and legs as thick lines between its landmarks. Every row of the hole is filled from
 * the pixels beside it, so that no grey person is left standing there.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../include/lpscam.h"

namespace lpscam {

struct HiddenBodies {
    const LPSCamBodySlot* const* bodies = nullptr;   // landmarks in normalized picture coordinates
    int                          count = 0;
    const LPSCamBodySlot*        keep = nullptr;     // whatever this one covers stays
};

/// `px(x, y, X, Y)`: normalized picture -> input pixel. `at(x, y, c)`: one channel of the input (size x size, RGB).
template <class ToPixel, class Channel>
inline void hide_bodies(const HiddenBodies& who, int size, ToPixel&& px, Channel&& at) {
    struct Limb { int a, b; float r; };   // landmarks, half width in body units (shoulder widths)
    static constexpr Limb kLimbs[] = {
        { 11, 12, 0.55f }, { 11, 23, 0.55f }, { 12, 24, 0.55f }, { 23, 24, 0.55f }, { 11, 24, 0.55f }, { 12, 23, 0.55f },
        { 11, 13, 0.32f }, { 13, 15, 0.32f }, { 15, 19, 0.36f }, { 12, 14, 0.32f }, { 14, 16, 0.32f }, { 16, 20, 0.36f },
        { 23, 25, 0.40f }, { 25, 27, 0.36f }, { 27, 31, 0.36f }, { 24, 26, 0.40f }, { 26, 28, 0.36f }, { 28, 32, 0.36f },
        { 0, 0, 0.62f }, { 7, 8, 0.55f },
    };
    constexpr uint8_t kHole = 1u, kKeep = 2u;
    std::vector<uint8_t> map(static_cast<size_t>(size) * static_cast<size_t>(size), 0u);
    bool any = false;
    const auto draw = [&](const LPSCamBodySlot& body, uint8_t value, float wider) {
        const LPSCamLandmark* L = body.landmarks;
        float X[LPSCAM_LANDMARK_COUNT], Y[LPSCAM_LANDMARK_COUNT], top = 1e9f, bottom = -1e9f;
        for (uint32_t i = 0; i < LPSCAM_LANDMARK_COUNT; ++i) {
            px(L[i].x, L[i].y, X[i], Y[i]);
            if (L[i].visibility >= 0.3f && std::isfinite(Y[i])) { top = (std::min)(top, Y[i]); bottom = (std::max)(bottom, Y[i]); }
        }
        // A dancer who stands sideways has narrow shoulders: then the height gives the unit
        const float unit = (std::max)({ 3.0f, std::hypot(X[11] - X[12], Y[11] - Y[12]), bottom > top ? 0.22f * (bottom - top) : 0.0f });
        if (!std::isfinite(unit)) return;
        for (const Limb& q : kLimbs) {
            if (!(L[q.a].visibility >= 0.15f && L[q.b].visibility >= 0.15f)) continue;
            const float ax = X[q.a], ay = Y[q.a], dx = X[q.b] - ax, dy = Y[q.b] - ay, r = q.r * unit * wider;
            if (!std::isfinite(ax + ay + dx + dy)) continue;
            const float edge = static_cast<float>(size - 1), len2 = (std::max)(1e-6f, dx * dx + dy * dy);
            const float lx = (std::min)(ax, ax + dx) - r, hx = (std::max)(ax, ax + dx) + r;
            const float ly = (std::min)(ay, ay + dy) - r, hy = (std::max)(ay, ay + dy) + r;
            if (hx < 0.0f || hy < 0.0f || lx > edge || ly > edge) continue;
            const int x0 = static_cast<int>((std::max)(0.0f, lx)), x1 = static_cast<int>((std::min)(edge, hx));
            const int y0 = static_cast<int>((std::max)(0.0f, ly)), y1 = static_cast<int>((std::min)(edge, hy));
            for (int y = y0; y <= y1; ++y) {
                uint8_t* row = map.data() + static_cast<size_t>(y) * static_cast<size_t>(size);
                for (int x = x0; x <= x1; ++x) {
                    const float fx = static_cast<float>(x) + 0.5f - ax, fy = static_cast<float>(y) + 0.5f - ay;
                    const float t = std::clamp((fx * dx + fy * dy) / len2, 0.0f, 1.0f);
                    if ((fx - t * dx) * (fx - t * dx) + (fy - t * dy) * (fy - t * dy) <= r * r) row[x] = value;
                }
            }
            any = any || value == kHole;
        }
    };
    for (int k = 0; k < who.count; ++k) {
        if (who.bodies[k]) draw(*who.bodies[k], kHole, 1.0f);
    }
    if (!any) return;
    if (who.keep) draw(*who.keep, kKeep, 1.2f);
    for (int y = 0; y < size; ++y) {
        const uint8_t* row = map.data() + static_cast<size_t>(y) * static_cast<size_t>(size);
        for (int x = 0; x < size; ++x) {
            if (row[x] != kHole) continue;
            int end = x;
            while (end < size && row[end] == kHole) ++end;   // the hole is [x, end)
            // The room beside it, not the one who stays (unless there is nothing else)
            bool left = x > 0 && row[x - 1] != kKeep, right = end < size && row[end] != kKeep;
            if (!left && !right) { left = x > 0; right = end < size; }
            for (int c = 0; c < 3; ++c) {
                const float l = left ? at(x - 1, y, c) : (right ? at(end, y, c) : 0.0f), r = right ? at(end, y, c) : l;
                for (int i = x; i < end; ++i) at(i, y, c) = l + (r - l) * static_cast<float>(i - x + 1) / static_cast<float>(end - x + 1);
            }
            x = end;
        }
    }
}

} // namespace lpscam
