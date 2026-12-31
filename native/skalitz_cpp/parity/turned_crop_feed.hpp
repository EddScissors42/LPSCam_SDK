/*
 * --test-turned-crop: the landmark crop that turns with the body (track_roi_state.hpp) and its silhouette
 * (crop_probability_to_grid with `rot`), checked by tests/test_turned_crop.py.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

static int run_turned_crop() {
    using skalitz::SilhouetteGrid;
    constexpr int kSide = 256;
    constexpr uint32_t kW = 1280, kH = 800;
    std::printf("{\"roi\":[");
    bool first = true;
    for (int deg = -180; deg <= 180; deg += 15) {
        const float a = static_cast<float>(deg) * 0.017453293f, axis[4] = { 600.0f, 420.0f, 300.0f * std::sin(a), -300.0f * std::cos(a) };
        lpscam::RoiSquare r;
        const bool ok = lpscam::roi_from_axis(axis, kW, kH, r);
        std::printf("%s[%d,%d,%.6g,%.6g,%.6g,%.6g]", first ? "" : ",", deg, ok ? 1 : 0, r.cx, r.cy, r.side, r.rot);
        first = false;
    }
    // A blob at (0.40, 0.25) of a turned crop: where its silhouette lands in the picture
    std::vector<float> crop(static_cast<size_t>(kSide) * kSide);
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            const float dx = (x + 0.5f) / kSide - 0.40f, dy = (y + 0.5f) / kSide - 0.25f;
            crop[static_cast<size_t>(y) * kSide + x] = std::exp(-(dx * dx + dy * dy) / (2.0f * 0.05f * 0.05f));
        }
    }
    std::array<float, SilhouetteGrid::kN> grid{}, plain{};
    std::vector<uint8_t> bin(LPSCAM_MASK_BYTES);
    std::printf("],\"blob\":[");
    first = true;
    for (int deg = -180; deg <= 180; deg += 30) {
        const float a = static_cast<float>(deg) * 0.017453293f, side = 640.0f, cx = 640.0f, cy = 400.0f;
        skalitz::crop_probability_to_grid(crop.data(), kSide, kW, kH, cx - side / 2, cy - side / 2, side, grid.data(), bin.data(), a);
        double sum = 0.0, sx = 0.0, sy = 0.0, set = 0.0, bx = 0.0, by = 0.0;
        for (int i = 0; i < SilhouetteGrid::kN; ++i) {
            sum += grid[static_cast<size_t>(i)];
            sx += grid[static_cast<size_t>(i)] * (i % SilhouetteGrid::kW + 0.5);
            sy += grid[static_cast<size_t>(i)] * (i / SilhouetteGrid::kW + 0.5);
        }
        for (size_t i = 0; i < bin.size(); ++i) {
            if (bin[i]) { set += 1.0; bx += static_cast<double>(i % LPSCAM_MASK_WIDTH) + 0.5; by += static_cast<double>(i / LPSCAM_MASK_WIDTH) + 0.5; }
        }
        std::printf("%s[%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g]", first ? "" : ",", deg, sum, sx / sum * 16.0, sy / sum * 800.0 / 60.0,
                    set, bx / set * 4.0, by / set * 800.0 / 240.0);
        first = false;
    }
    // A hair of a turn gives the plain crop's silhouette
    skalitz::crop_probability_to_grid(crop.data(), kSide, kW, kH, 210.0f, 90.0f, 700.0f, plain.data());
    skalitz::crop_probability_to_grid(crop.data(), kSide, kW, kH, 210.0f, 90.0f, 700.0f, grid.data(), nullptr, 1e-6f);
    float worst = 0.0f;
    for (size_t i = 0; i < grid.size(); ++i) worst = (std::max)(worst, std::fabs(grid[i] - plain[i]));
    // Crop points: noise at rest, then a lean of 60 degrees per second at 30 fps
    lpscam::TrackRoiState roi;
    unsigned seed = 3u;
    const auto noise = [&] { seed = seed * 1664525u + 1013904223u; return static_cast<float>((seed >> 16) % 1000u) / 1000.0f - 0.5f; };
    double in = 0.0, out = 0.0, late = 0.0;
    float last_in = 0.0f, last_out = 0.0f;
    for (int k = 0; k < 200; ++k) {
        const float axis[4] = { 600.0f + 3.0f * noise(), 420.0f + 3.0f * noise(), 3.0f * noise(), -300.0f + 3.0f * noise() };
        lpscam::follow_axis(roi, axis, k == 0);
        if (k > 0) { in += std::fabs(axis[0] - last_in); out += std::fabs(roi.axis[0] - last_out); }
        last_in = axis[0];
        last_out = roi.axis[0];
    }
    for (int k = 0; k <= 45; ++k) {
        const float a = 0.034906585f * static_cast<float>(k), axis[4] = { 600.0f, 420.0f, 300.0f * std::sin(a), -300.0f * std::cos(a) };
        lpscam::follow_axis(roi, axis, false);
        late = (std::max)(late, static_cast<double>(a - lpscam::axis_lean(roi.axis[2], roi.axis[3])));
    }
    const float bad[4] = { std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, -300.0f };
    lpscam::follow_axis(roi, bad, false);
    std::printf("],\"plain_diff\":%.6g,\"shake\":%.6g,\"late_deg\":%.6g,\"nan_drops_axis\":%d}\n", worst, out / in, late * 57.29578,
                roi.has_axis ? 0 : 1);
    return 0;
}
