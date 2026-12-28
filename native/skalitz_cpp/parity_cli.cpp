/*
 * Skalitz C++20 Engine — Deterministic Numerical Parity CLI (Test Harness Only)
 *
 * Exercises StereoMatcherCpp, HandAnchorFilterCpp, UnifiedSkeletonEstimatorCpp,
 * ArticulationEnergyMeterCpp, LimbEnergyScalerCpp, RootSwayFilterCpp,
 * InertialCoastingFilterCpp, and SilhouetteMaskRefinerCpp and emits JSON to stdout
 * for Python-vs-C++ parity verification (`tests/test_skalitz_parity.py`).
 *
 * SPDX-License-Identifier: MIT
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "skalitz_pipeline.hpp"

using namespace skalitz;

static int run_hand_anchor_parity() {
    HandAnchorFilterCpp f(0.12);

    // Case 1: weak hand confidence (0.10) -> pure forearm extrapolation along +X
    Joint3D el1{ { 0.0, 0.0, 0.0 }, 0.95f };
    Joint3D wr1{ { 0.30, 0.0, 0.0 }, 0.95f };
    Joint3D hd1{ { 0.10, 0.50, 0.20 }, 0.10f };
    auto r1 = f.guard_hand_triplet(el1, wr1, hd1);

    // Case 2: high conf (0.95) over-stretched hand (0.35m along +X) -> clamped to max_len (0.162m)
    Joint3D hd2{ { 0.65, 0.0, 0.0 }, 0.95f };
    auto r2 = f.guard_hand_triplet(el1, wr1, hd2);

    // Case 3: high conf (0.90) backward folded hand (-X direction, align = -1.0) -> pulled back to extrapolated
    Joint3D hd3{ { 0.18, 0.0, 0.0 }, 0.90f };
    auto r3 = f.guard_hand_triplet(el1, wr1, hd3);

    // Case 4: clean high-conf hand slightly angled (0.12m at 30 deg) -> preserved
    const double ang = 30.0 * kPi / 180.0;
    Joint3D hd4{ { 0.30 + 0.12 * std::cos(ang), 0.12 * std::sin(ang), 0.0 }, 0.92f };
    auto r4 = f.guard_hand_triplet(el1, wr1, hd4);

    std::printf(
        "{"
        "\"weak\":[%.6f,%.6f,%.6f,%.6f],"
        "\"stretch\":[%.6f,%.6f,%.6f,%.6f],"
        "\"fold\":[%.6f,%.6f,%.6f,%.6f],"
        "\"clean\":[%.6f,%.6f,%.6f,%.6f]"
        "}\n",
        r1.pos.x, r1.pos.y, r1.pos.z, r1.conf,
        r2.pos.x, r2.pos.y, r2.pos.z, r2.conf,
        r3.pos.x, r3.pos.y, r3.pos.z, r3.conf,
        r4.pos.x, r4.pos.y, r4.pos.z, r4.conf
    );
    return 0;
}

static int run_energy_parity() {
    // 1. adaptive_energy_scale curve samples
    const double s0 = adaptive_energy_scale(0.3, 0.5);
    const double s1 = adaptive_energy_scale(1.3, 0.5);
    const double s2 = adaptive_energy_scale(2.5, 0.5);

    // 2. RootSwayFilterCpp deterministic trajectory
    RootSwayFilterCpp rsf;
    Vec3 root_out{};
    for (int i = 0; i < 20; ++i) {
        const double x = (i % 2 == 0) ? 0.01 : -0.01;
        root_out = rsf.filter_root({ x, 0.0, 2.0 }, 1.0 / 30.0);
    }

    // 3. ArticulationEnergyMeterCpp with right arm swinging smoothly
    ArticulationEnergyMeterCpp meter;
    EnergyMeterSnapshotCpp snap{};
    for (int i = 0; i < 15; ++i) {
        std::array<Joint3D, lm::COUNT> j{};
        for (auto& pt : j) pt.conf = 0.95f;
        j[lm::LEFT_HIP].pos       = { -0.12, 0.0, 0.0 };
        j[lm::RIGHT_HIP].pos      = {  0.12, 0.0, 0.0 };
        j[lm::LEFT_SHOULDER].pos  = { -0.18, 0.50, 0.0 };
        j[lm::RIGHT_SHOULDER].pos = {  0.18, 0.50, 0.0 };
        j[lm::LEFT_ELBOW].pos     = { -0.22, 0.25, 0.0 };
        j[lm::LEFT_WRIST].pos     = { -0.24, 0.02, 0.0 };
        j[lm::LEFT_KNEE].pos      = { -0.12, -0.42, 0.0 };
        j[lm::RIGHT_KNEE].pos     = {  0.12, -0.42, 0.0 };
        j[lm::LEFT_ANKLE].pos     = { -0.12, -0.82, 0.0 };
        j[lm::RIGHT_ANKLE].pos    = {  0.12, -0.82, 0.0 };

        // Swing right arm by 0.12 rad/frame at 30 FPS (3.6 rad/s)
        const double theta = static_cast<double>(i) * 0.12;
        j[lm::RIGHT_ELBOW].pos = {
            0.18 + 0.28 * std::sin(theta),
            0.50 - 0.28 * std::cos(theta),
            0.0
        };
        j[lm::RIGHT_WRIST].pos = {
            j[lm::RIGHT_ELBOW].pos.x + 0.25 * std::sin(theta + 0.35),
            j[lm::RIGHT_ELBOW].pos.y - 0.25 * std::cos(theta + 0.35),
            0.0
        };
        snap = meter.update_blazepose_33(j, 1.0 / 30.0);
    }

    std::printf(
        "{"
        "\"scale\":[%.6f,%.6f,%.6f],"
        "\"root_sway_x\":%.6f,"
        "\"energy_factor\":%.6f,"
        "\"arms_energy\":%.6f,"
        "\"legs_energy\":%.6f,"
        "\"sr_rad_s\":%.6f"
        "}\n",
        s0, s1, s2, root_out.x, snap.energy_factor, snap.arms_energy, snap.legs_energy, snap.per_joint_rad_s[2]
    );
    return 0;
}

static int run_stereo_parity() {
    constexpr uint32_t W = 640u;
    constexpr uint32_t H = 400u;
    constexpr int kTrueDisp = 20;   // At 640x400: fx = 407.5, B = 0.0804 => Z = 407.5*0.0804/20 = 1.63815 m
    constexpr int kTrueVOff = 2;    // vL = vR + 2

    std::vector<uint8_t> right_gray(W * H, 0);
    std::vector<uint8_t> left_gray(W * H, 0);

    // Deterministic rich pseudo-random texture (high local contrast everywhere)
    auto tex = [](int x, int y) -> uint8_t {
        uint32_t h = static_cast<uint32_t>(x * 374761393 + y * 668265263);
        h = (h ^ (h >> 13)) * 1274126177u;
        const int wave = static_cast<int>(90.0 * std::sin(x * 0.23) * std::cos(y * 0.19));
        const int noise = static_cast<int>((h >> 24) & 0x7Fu);
        return static_cast<uint8_t>(std::clamp(110 + wave + (noise - 64), 10, 245));
    };

    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            right_gray[y * W + x] = tex(static_cast<int>(x), static_cast<int>(y));
            // Left eye sees the scene shifted right by +kTrueDisp and down by +kTrueVOff
            const int sx = static_cast<int>(x) - kTrueDisp;
            const int sy = static_cast<int>(y) - kTrueVOff;
            left_gray[y * W + x] = (sx >= 0 && sy >= 0 && sx < static_cast<int>(W) && sy < static_cast<int>(H))
                ? tex(sx, sy)
                : 32u;
        }
    }

    std::array<std::array<float, 3>, lm::COUNT> lm_xyc{};
    lm_xyc[lm::NOSE]           = { 0.45f, 0.25f, 0.95f };
    lm_xyc[lm::LEFT_SHOULDER]  = { 0.40f, 0.40f, 0.95f };
    lm_xyc[lm::RIGHT_SHOULDER] = { 0.50f, 0.40f, 0.95f };
    lm_xyc[lm::LEFT_ELBOW]     = { 0.35f, 0.52f, 0.95f };
    lm_xyc[lm::RIGHT_ELBOW]    = { 0.55f, 0.52f, 0.95f };
    lm_xyc[lm::LEFT_WRIST]     = { 0.32f, 0.62f, 0.95f };
    lm_xyc[lm::RIGHT_WRIST]    = { 0.58f, 0.62f, 0.95f };
    lm_xyc[lm::LEFT_HIP]       = { 0.42f, 0.65f, 0.95f };
    lm_xyc[lm::RIGHT_HIP]      = { 0.48f, 0.65f, 0.95f };

    StereoMatcherCpp matcher;
    StereoFrameResult res{};
    for (int t = 0; t < 4; ++t) {
        res = matcher.triangulate_gray(left_gray.data(), right_gray.data(), W, H, lm_xyc, 1.0 + t * (1.0 / 60.0));
    }

    const double expected_z = (407.5 * kPs4StereoBaselineM) / static_cast<double>(kTrueDisp);
    std::printf(
        "{"
        "\"has_stereo\":%s,"
        "\"matched_count\":%d,"
        "\"torso_depth_m\":%.6f,"
        "\"expected_depth_m\":%.6f,"
        "\"wrist_disp_px\":%.6f,"
        "\"vert_offset_px\":%.6f"
        "}\n",
        res.has_stereo_depth ? "true" : "false",
        res.matched_count,
        res.torso_depth_m,
        expected_z,
        res.joints[lm::RIGHT_WRIST].disparity_px,
        matcher.vertical_offset_px()
    );
    return 0;
}

static int run_imm_parity() {
    UnifiedSkeletonEstimatorCpp est(0.75);
    const double dt = 1.0 / 60.0;

    auto make_pose = [](double wrist_x, double wrist_y, double wrist_z) {
        std::array<Joint3D, lm::COUNT> j{};
        for (auto& pt : j) pt.conf = 0.95f;
        j[lm::LEFT_SHOULDER].pos  = { -0.18, 0.50, 0.0 };
        j[lm::RIGHT_SHOULDER].pos = {  0.18, 0.50, 0.0 };
        j[lm::RIGHT_ELBOW].pos    = {  0.30, 0.35, 0.0 };
        j[lm::RIGHT_WRIST].pos    = { wrist_x, wrist_y, wrist_z };
        return j;
    };

    // 1. 24 stationary frames with +-0.015 m alternating jitter on right wrist
    double raw_jitter_sum = 0.0;
    double out_jitter_sum = 0.0;
    double prev_out_x = 0.40;
    std::array<Joint3D, lm::COUNT> out{};
    for (int i = 0; i < 24; ++i) {
        const double raw_x = 0.40 + ((i % 2 == 0) ? 0.015 : -0.015);
        out = est.apply_3d(make_pose(raw_x, 0.35, 0.0), dt);
        if (i >= 6) {
            raw_jitter_sum += 0.030;
            out_jitter_sum += std::fabs(out[lm::RIGHT_WRIST].pos.x - prev_out_x);
        }
        prev_out_x = out[lm::RIGHT_WRIST].pos.x;
    }

    // 2. Single-frame 0.70 m glitch spike -> IMM outlier gate must strongly suppress it
    auto spike_out = est.apply_3d(make_pose(1.10, 0.35, 0.0), dt);
    const double spike_jump = std::fabs(spike_out[lm::RIGHT_WRIST].pos.x - prev_out_x);

    // 3. Sustained fast move (+1.8 m/s for 12 frames) -> IMM explosive model tracks cleanly
    double x_fast = 0.40;
    for (int i = 0; i < 12; ++i) {
        x_fast += 1.8 * dt;
        out = est.apply_3d(make_pose(x_fast, 0.35, 0.0), dt);
    }
    const double fast_err = std::fabs(out[lm::RIGHT_WRIST].pos.x - x_fast);

    std::printf(
        "{"
        "\"raw_jitter_sum\":%.6f,"
        "\"out_jitter_sum\":%.6f,"
        "\"spike_jump\":%.6f,"
        "\"fast_final_err\":%.6f"
        "}\n",
        raw_jitter_sum, out_jitter_sum, spike_jump, fast_err
    );
    return 0;
}

static int run_coasting_and_mask_parity() {
    InertialCoastingFilterCpp lock;
    SilhouetteMaskRefinerCpp refiner;

    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0);
    // Solid 60x100 torso block with a 1-pixel pinhole inside and an isolated 1-pixel speckle outside
    for (int y = 60; y < 160; ++y) {
        for (int x = 130; x < 190; ++x) {
            mask[static_cast<size_t>(y) * LPSCAM_MASK_WIDTH + x] = 1u;
        }
    }
    mask[100u * LPSCAM_MASK_WIDTH + 160u] = 0u; // Pinhole
    mask[10u  * LPSCAM_MASK_WIDTH + 10u]  = 1u; // Isolated speckle

    LPSCamBodySlot slot{};
    slot.tracked = 1u;
    slot.presence_score = 0.95f;
    slot.depth_m = 2.0f;
    for (int i = 0; i < lm::COUNT; ++i) {
        slot.landmarks[i] = { 0.50f, 0.45f, 0.0f, 0.95f, 0.95f };
        slot.world_landmarks[i] = { 0.0f, 0.0f, 0.0f };
    }

    // Refine mask & verify pinhole healed + speckle removed
    refiner.refine(slot, mask.data(), 1u);
    const bool pinhole_healed  = (mask[100u * LPSCAM_MASK_WIDTH + 160u] == 1u);
    const bool speckle_removed = (mask[10u  * LPSCAM_MASK_WIDTH + 10u]  == 0u);

    // Record 5 moving frames (moving right in frame)
    for (int i = 0; i < 5; ++i) {
        slot.center_x_m = static_cast<float>(i) * 0.02f;
        for (int j = 0; j < lm::COUNT; ++j) {
            slot.landmarks[j].x = 0.48f + static_cast<float>(i) * 0.005f;
        }
        lock.record_valid(slot, mask.data(), nullptr, 0, 0, 1.0 / 60.0);
    }

    // Simulate 10 dropout frames (~167ms < 650ms in-frame grace)
    int coast_ok_frames = 0;
    LPSCamBodySlot coast_slot{};
    std::vector<uint8_t> coast_mask(LPSCAM_MASK_BYTES, 0);
    for (int i = 0; i < 10; ++i) {
        if (lock.coast(1.0 / 60.0, coast_slot, coast_mask.data())) {
            ++coast_ok_frames;
        }
    }

    // Simulate long dropout (45 more frames -> exceeds 650ms in-frame timeout -> cleanly resets!)
    bool expired_after_timeout = false;
    for (int i = 0; i < 45; ++i) {
        if (!lock.coast(1.0 / 60.0, coast_slot, coast_mask.data())) {
            expired_after_timeout = true;
            break;
        }
    }

    std::printf(
        "{"
        "\"pinhole_healed\":%s,"
        "\"speckle_removed\":%s,"
        "\"coast_ok_frames\":%d,"
        "\"expired_after_timeout\":%s,"
        "\"coasted_center_x_m\":%.6f"
        "}\n",
        pinhole_healed ? "true" : "false",
        speckle_removed ? "true" : "false",
        coast_ok_frames,
        expired_after_timeout ? "true" : "false",
        coast_slot.center_x_m
    );
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: skalitz_parity_cli --test-hand-anchor|--test-energy|--test-stereo|--test-imm|--test-coasting\n");
        return 1;
    }
    std::string mode(argv[1]);
    if (mode == "--test-hand-anchor") return run_hand_anchor_parity();
    if (mode == "--test-energy")      return run_energy_parity();
    if (mode == "--test-stereo")      return run_stereo_parity();
    if (mode == "--test-imm")         return run_imm_parity();
    if (mode == "--test-coasting")    return run_coasting_and_mask_parity();
    return 2;
}
