/*
 * Skalitz C++20 Engine — Deterministic Numerical Parity CLI (Test Harness Only)
 *
 * Exercises StereoMatcherCpp, LimbDepthFusionCpp, HandAnchorFilterCpp, UnifiedSkeletonEstimatorCpp,
 * ArticulationEnergyMeterCpp, LimbEnergyScalerCpp, RootSwayFilterCpp, DancerIdentityGateCpp,
 * InertialCoastingFilterCpp, SilhouetteMaskRefinerCpp, ConfidenceHoldCpp, SkalitzPipelineCpp, the BlazePose person detector
 * post-processing (native/tracking/pose_detector_math.hpp) and the multi-body tracker
 * (native/tracking/multi_body_tracker.hpp) and emits JSON to stdout
 * for Python-vs-C++ parity verification (`tests/test_skalitz_parity.py`).
 *
 * `--feed-*` modes read their input sequence (whitespace-separated numbers) from stdin, so the test can feed the
 * exact same numbers to the Python reference (`LegacyPSCam_Sensor/skalitz/`) and compare.
 *
 * SPDX-License-Identifier: MIT
 */
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "skalitz_pipeline.hpp"
#include "../tracking/pose_detector_math.hpp"
#include "../tracking/multi_body_tracker.hpp"
#include "../tracking/background_detector.hpp"
#include "../common/sensor_clock.hpp"
#include "../common/body_pacer.hpp"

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

namespace stereo_fixture {

constexpr uint32_t W = 640u;
constexpr uint32_t H = 400u;
constexpr int kTrueDisp = 20;   // At 640x400: fx = 407.5, B = 0.0804 => Z = 407.5*0.0804/20 = 1.63815 m
constexpr int kTrueVOff = 2;    // vL = vR + 2

// Deterministic rich pseudo-random texture (high local contrast everywhere).
// Unsigned arithmetic: the hash wraps mod 2^32 by definition (no signed-overflow UB).
static uint8_t tex(int x, int y) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    const int wave = static_cast<int>(90.0 * std::sin(x * 0.23) * std::cos(y * 0.19));
    const int noise = static_cast<int>((h >> 24) & 0x7Fu);
    return static_cast<uint8_t>(std::clamp(110 + wave + (noise - 64), 10, 245));
}

/*
 * Builds the ("left" band, "right" band) pair. camera_order=true is the real PS4 Camera geometry: the
 * "right" band is the geometric LEFT camera, so the "left" band (geometric right camera) sees the scene
 * shifted LEFT by kTrueDisp (u_left = u_right - d) and down by kTrueVOff. camera_order=false is the old,
 * swapped fixture (scene shifted RIGHT in the "left" band), kept as a regression case.
 */
static void build_pair(bool camera_order, std::vector<uint8_t>& left_gray, std::vector<uint8_t>& right_gray) {
    right_gray.assign(static_cast<size_t>(W) * H, 0u);
    left_gray.assign(static_cast<size_t>(W) * H, 0u);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            right_gray[y * W + x] = tex(static_cast<int>(x), static_cast<int>(y));
            const int sx = camera_order ? (static_cast<int>(x) + kTrueDisp) : (static_cast<int>(x) - kTrueDisp);
            const int sy = static_cast<int>(y) - kTrueVOff;
            left_gray[y * W + x] = (sx >= 0 && sy >= 0 && sx < static_cast<int>(W) && sy < static_cast<int>(H))
                ? tex(sx, sy)
                : 32u;
        }
    }
}

// Landmarks offset by (du_px, dv_px) pixels from the base pose, so a case can put them between pixels.
static std::array<std::array<float, 3>, lm::COUNT> landmarks(double du_px, double dv_px) {
    std::array<std::array<float, 3>, lm::COUNT> lm_xyc{};
    auto set = [&](int j, double nx, double ny) {
        lm_xyc[j] = {
            static_cast<float>(nx + du_px / static_cast<double>(W)),
            static_cast<float>(ny + dv_px / static_cast<double>(H)),
            0.95f
        };
    };
    set(lm::NOSE,           0.45, 0.25);
    set(lm::LEFT_SHOULDER,  0.40, 0.40);
    set(lm::RIGHT_SHOULDER, 0.50, 0.40);
    set(lm::LEFT_ELBOW,     0.35, 0.52);
    set(lm::RIGHT_ELBOW,    0.55, 0.52);
    set(lm::LEFT_WRIST,     0.32, 0.62);
    set(lm::RIGHT_WRIST,    0.58, 0.62);
    set(lm::LEFT_HIP,       0.42, 0.65);
    set(lm::RIGHT_HIP,      0.48, 0.65);
    return lm_xyc;
}

static StereoFrameResult run(
    StereoMatcherCpp& matcher,
    const std::vector<uint8_t>& left_gray,
    const std::vector<uint8_t>& right_gray,
    const std::array<std::array<float, 3>, lm::COUNT>& lm_xyc
) {
    StereoFrameResult res{};
    for (int t = 0; t < 4; ++t) {
        res = matcher.triangulate_gray(left_gray.data(), right_gray.data(), W, H, lm_xyc, 1.0 + t * (1.0 / 60.0));
    }
    return res;
}

static double max_disp_err(const StereoFrameResult& res) {
    double worst = 0.0;
    for (const auto& obs : res.joints) {
        if (obs.valid) worst = (std::max)(worst, std::fabs(obs.disparity_px - static_cast<double>(kTrueDisp)));
    }
    return worst;
}

static double expected_depth() {
    return (407.5 * kPs4StereoBaselineM) / static_cast<double>(kTrueDisp);
}

} // namespace stereo_fixture

static int run_stereo_parity() {
    using namespace stereo_fixture;
    std::vector<uint8_t> left_gray, right_gray;
    build_pair(/*camera_order=*/true, left_gray, right_gray);

    StereoMatcherCpp matcher;
    const StereoFrameResult res = run(matcher, left_gray, right_gray, landmarks(0.0, 0.0));

    // Fractional-landmark case: every landmark sits between pixels (+0.37, +0.29 px). The template is
    // centred on the rounded pixel, so the disparity must still come out at kTrueDisp (no +-0.5 px bias).
    StereoMatcherCpp frac_matcher;
    const StereoFrameResult frac = run(frac_matcher, left_gray, right_gray, landmarks(0.37, 0.29));

    std::printf(
        "{"
        "\"has_stereo\":%s,"
        "\"matched_count\":%d,"
        "\"torso_depth_m\":%.6f,"
        "\"expected_depth_m\":%.6f,"
        "\"wrist_disp_px\":%.6f,"
        "\"vert_offset_px\":%.6f,"
        "\"narrow_hits\":%llu,"
        "\"narrow_misses\":%llu,"
        "\"frac_has_stereo\":%s,"
        "\"frac_matched_count\":%d,"
        "\"frac_wrist_valid\":%s,"
        "\"frac_wrist_disp_px\":%.6f,"
        "\"frac_max_disp_err_px\":%.6f,"
        "\"frac_torso_depth_m\":%.6f"
        "}\n",
        res.has_stereo_depth ? "true" : "false",
        res.matched_count,
        res.torso_depth_m,
        expected_depth(),
        res.joints[lm::RIGHT_WRIST].disparity_px,
        matcher.vertical_offset_px(),
        static_cast<unsigned long long>(matcher.narrow_hits()),
        static_cast<unsigned long long>(matcher.narrow_misses()),
        frac.has_stereo_depth ? "true" : "false",
        frac.matched_count,
        frac.joints[lm::RIGHT_WRIST].valid ? "true" : "false",
        frac.joints[lm::RIGHT_WRIST].disparity_px,
        max_disp_err(frac),
        frac.torso_depth_m
    );
    return 0;
}

/*
 * Eye-order regression: feeds the old, swapped pair (scene shifted RIGHT in the "left" band). The default
 * matcher (primary = geometric left camera) must not report the true depth for it; with
 * set_primary_is_geometric_left(false) the same pair must triangulate correctly.
 */
static int run_stereo_swapped_parity() {
    using namespace stereo_fixture;
    std::vector<uint8_t> left_gray, right_gray;
    build_pair(/*camera_order=*/false, left_gray, right_gray);
    const auto lm_xyc = landmarks(0.0, 0.0);

    StereoMatcherCpp matcher;
    const StereoFrameResult res = run(matcher, left_gray, right_gray, lm_xyc);

    StereoMatcherCpp flipped;
    flipped.set_primary_is_geometric_left(false);
    const StereoFrameResult res_flipped = run(flipped, left_gray, right_gray, lm_xyc);

    std::printf(
        "{"
        "\"has_stereo\":%s,"
        "\"matched_count\":%d,"
        "\"torso_depth_m\":%.6f,"
        "\"expected_depth_m\":%.6f,"
        "\"flipped_has_stereo\":%s,"
        "\"flipped_matched_count\":%d,"
        "\"flipped_torso_depth_m\":%.6f"
        "}\n",
        res.has_stereo_depth ? "true" : "false",
        res.matched_count,
        res.torso_depth_m,
        expected_depth(),
        res_flipped.has_stereo_depth ? "true" : "false",
        res_flipped.matched_count,
        res_flipped.torso_depth_m
    );
    return 0;
}

/*
 * Cloth: the same pair as YUY2 (integer SSE2 search) and as gray (scalar search) must give the same joints; with
 * vertical stripes every 12 px many places match equally well, so no joint may get a depth.
 */
static int run_stereo_cloth() {
    using namespace stereo_fixture;
    std::vector<uint8_t> gray[2];
    build_pair(/*camera_order=*/true, gray[0], gray[1]);
    const auto yuy2 = [](const std::vector<uint8_t>& g) {
        std::vector<uint8_t> y(g.size() * 2u, 128u);
        for (size_t i = 0; i < g.size(); ++i) y[i * 2u] = g[i];
        return y;
    };
    const std::vector<uint8_t> yl = yuy2(gray[0]), yr = yuy2(gray[1]);
    StereoMatcherCpp scalar, fast;
    double worst = 0.0;
    bool same_joints = true;
    int matched = 0;
    for (int t = 0; t < 4; ++t) {
        const double ts = 1.0 + t / 60.0;
        const auto lm_xyc = landmarks(0.37 * t, 0.29 * t);
        const StereoFrameResult a = scalar.triangulate_gray(gray[0].data(), gray[1].data(), W, H, lm_xyc, ts);
        const StereoFrameResult b = fast.triangulate_yuy2(yl.data(), yr.data(), W, H, lm_xyc, ts);
        matched += b.matched_count;
        for (size_t j = 0; j < a.joints.size(); ++j) {
            same_joints = same_joints && a.joints[j].valid == b.joints[j].valid;
            if (a.joints[j].valid) worst = (std::max)(worst, std::fabs(a.joints[j].disparity_px - b.joints[j].disparity_px));
        }
    }

    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const auto stripe = [](int u) { return static_cast<uint8_t>((u % 12) < 6 ? 70 : 170); };
            gray[1][y * W + x] = stripe(static_cast<int>(x));
            gray[0][y * W + x] = stripe(static_cast<int>(x) + kTrueDisp);
        }
    }
    StereoMatcherCpp striped;
    const StereoFrameResult s = run(striped, gray[0], gray[1], landmarks(0.0, 0.0));
    std::printf("{\"same_joints\":%s,\"worst_px\":%.9f,\"matched\":%d,\"striped_matched\":%d}\n",
                same_joints ? "true" : "false", worst, matched, s.matched_count);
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

// ---------------------------------------------------------------------------------------------------------------
// stdin-fed cross-check modes: tests/test_skalitz_parity.py builds the input sequence, feeds the exact same numbers
// to the Python reference and to these modes, and compares the outputs.
// ---------------------------------------------------------------------------------------------------------------
namespace feed {

static std::vector<double> read_numbers() {
    std::vector<double> v;
    double d = 0.0;
    while (std::scanf("%lf", &d) == 1) v.push_back(d);
    return v;
}

struct Reader {
    std::vector<double> v;
    size_t i = 0;
    double next() { return i < v.size() ? v[i++] : 0.0; }
    int next_int() { return static_cast<int>(std::lround(next())); }
    Vec3 next_vec() { const double x = next(); const double y = next(); const double z = next(); return { x, y, z }; }
};

static void print_vec(const Vec3& p) { std::printf("[%.12g,%.12g,%.12g]", p.x, p.y, p.z); }

static void print_doubles(const double* v, int n) {
    std::printf("[");
    for (int k = 0; k < n; ++k) std::printf(k ? ",%.12g" : "%.12g", v[k]);
    std::printf("]");
}

// Input: n, then per frame: dt ref has_ref origin gain, then 4 x (net_z valid z conf)
static int limb_fusion() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    LimbDepthFusionCpp f;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        const double ref = r.next();
        const bool has_ref = r.next() > 0.5;
        const double origin = r.next();
        const double gain = r.next();
        std::array<double, 4> net{};
        std::array<LimbDepthFusionCpp::Reading, 4> rd{};
        for (int i = 0; i < 4; ++i) {
            net[i] = r.next();
            rd[i].valid = r.next() > 0.5;
            rd[i].z_m = r.next();
            rd[i].conf = r.next();
        }
        f.fuse(net, rd, has_ref, ref, origin, gain, dt);
        double b[4], v[4], s[4];
        for (int i = 0; i < 4; ++i) {
            b[i] = f.bias(i);
            v[i] = f.bias_var(i);
            s[i] = f.has_sigma(i) ? f.sigma(i) : -1.0;
        }
        std::printf(t ? ",{\"bias\":" : "{\"bias\":");
        print_doubles(b, 4);
        std::printf(",\"var\":");
        print_doubles(v, 4);
        std::printf(",\"sigma\":");
        print_doubles(s, 4);
        std::printf("}");
    }
    std::printf("]}\n");
    return 0;
}

static void read_pose33(Reader& r, std::array<Joint3D, lm::COUNT>& j) {
    for (auto& p : j) {
        p.pos = r.next_vec();
        p.conf = static_cast<float>(r.next());
    }
}

// Input: n, then per frame: dt, 33 x (x y z conf)
static int energy() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    ArticulationEnergyMeterCpp meter;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        std::array<Joint3D, lm::COUNT> j{};
        read_pose33(r, j);
        const auto snap = meter.update_blazepose_33(j, dt);
        std::printf(t ? ",{\"energy_factor\":%.12g,\"rad_s\":" : "{\"energy_factor\":%.12g,\"rad_s\":", snap.energy_factor);
        print_doubles(snap.per_joint_rad_s.data(), 8);
        std::printf("}");
    }
    std::printf("]}\n");
    return 0;
}

// Input: n, then per sample: speed slow_scale fast_keep (fast_keep < 0 => the 2-argument Python-parity form)
static int adaptive_scale() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    std::printf("{\"scale\":[");
    for (int i = 0; i < n; ++i) {
        const double speed = r.next();
        const double slow = r.next();
        const double keep = r.next();
        const double v = keep < 0.0 ? adaptive_energy_scale(speed, slow) : adaptive_energy_scale(speed, slow, keep);
        std::printf(i ? ",%.17g" : "%.17g", v);
    }
    std::printf("]}\n");
    return 0;
}

// Input: n scale z_scale deadzone, then per frame: dt, 33 x (x y z conf). `with_fast_keep`: fast_keep after deadzone.
static int limb_scaler(bool with_fast_keep = false) {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    const double scale = r.next();
    const double z_scale = r.next();
    const double dz = r.next();
    const double fast_keep = with_fast_keep ? r.next() : 0.4;
    LimbEnergyScalerCpp sc;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        std::array<Joint3D, lm::COUNT> j{};
        read_pose33(r, j);
        sc.apply_blazepose_33(j, dt, scale, z_scale, dz, fast_keep);
        std::printf(t ? ",[" : "[");
        for (int k = 0; k < lm::COUNT; ++k) {
            if (k) std::printf(",");
            print_vec(j[k].pos);
        }
        std::printf("]");
    }
    std::printf("]}\n");
    return 0;
}

// Input: n, then per frame: dt, 33 x (x y z conf). Runs the IMM estimator, reports its noise statistics.
static int noise() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    UnifiedSkeletonEstimatorCpp est(0.75);
    est.set_arm_guards_enabled(false);   // the statistic alone, on the measurement as given
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        std::array<Joint3D, lm::COUNT> j{};
        read_pose33(r, j);
        est.apply_3d(j, dt);
        std::printf(t ? ",[%.12g,%.12g]" : "[%.12g,%.12g]", est.noise_scale(), est.z_noise_scale(lm::RIGHT_WRIST));
    }
    std::printf("]}\n");
    return 0;
}

// Input: m, then per case: r u b (basis), s c el wr hd, h. Output el wr hd after limit_arm_joints.
static int arm_limit() {
    Reader r{ read_numbers() };
    const int m = r.next_int();
    std::printf("{\"cases\":[");
    for (int k = 0; k < m; ++k) {
        UnifiedSkeletonEstimatorCpp::TorsoFrameCpp tf;
        tf.r = r.next_vec();
        tf.u = r.next_vec();
        tf.b = r.next_vec();
        const Vec3 s = r.next_vec();
        const Vec3 c = r.next_vec();
        Vec3 el = r.next_vec();
        Vec3 wr = r.next_vec();
        Vec3 hd = r.next_vec();
        const double h = r.next();
        Vec3* hand[1] = { &hd };
        UnifiedSkeletonEstimatorCpp::limit_arm_joints(s, c, el, wr, hand, 1, h, tf);
        std::printf(k ? ",[" : "[");
        print_vec(el); std::printf(","); print_vec(wr); std::printf(","); print_vec(hd);
        std::printf("]");
    }
    std::printf("]}\n");
    return 0;
}

// Input: n, then per frame: dt hip_c sh_c sh_l sh_r conf_l conf_r. Output the torso frame after each update.
static int torso_frame() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    UnifiedSkeletonEstimatorCpp::TorsoFrameTrackerCpp tr;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        const Vec3 hip_c = r.next_vec();
        const Vec3 sh_c = r.next_vec();
        const Vec3 sh_l = r.next_vec();
        const Vec3 sh_r = r.next_vec();
        const double cl = r.next();
        const double cr = r.next();
        tr.update(hip_c, sh_c, sh_l, sh_r, cl, cr, dt);
        std::printf(t ? ",[" : "[");
        print_vec(tr.frame().r); std::printf(","); print_vec(tr.frame().u); std::printf(","); print_vec(tr.frame().b);
        std::printf("]");
    }
    std::printf("]}\n");
    return 0;
}

// Input: n, then per frame: dt, then (x y vis) for L-shoulder, R-shoulder, L-hip, R-hip. No image signature.
static int identity() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    DancerIdentityGateCpp gate;
    std::printf("{\"accept\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        LPSCamBodySlot slot{};
        slot.tracked = 1u;
        for (int k = 0; k < lm::COUNT; ++k) slot.landmarks[k] = { 0.5f, 0.5f, 0.0f, 0.0f, 0.0f };
        for (int idx : { lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER, lm::LEFT_HIP, lm::RIGHT_HIP }) {
            slot.landmarks[idx].x = static_cast<float>(r.next());
            slot.landmarks[idx].y = static_cast<float>(r.next());
            slot.landmarks[idx].visibility = static_cast<float>(r.next());
        }
        const bool ok = gate.validate(slot, TorsoSignatureYuv{}, dt);
        std::printf(t ? ",%s" : "%s", ok ? "true" : "false");
    }
    std::printf("]}\n");
    return 0;
}

// --- BlazePose person detector post-processing (native/tracking/pose_detector_math.hpp) ---

static void print_detection(const lpscam::PersonDetection& d, bool with_roi) {
    std::printf("{\"score\":%.9g,\"box\":[%.9g,%.9g,%.9g,%.9g],\"kp\":[", d.score, d.xmin, d.ymin, d.xmax, d.ymax);
    for (int k = 0; k < lpscam::detector::kNumKeypoints; ++k) {
        std::printf(k ? ",[%.9g,%.9g]" : "[%.9g,%.9g]", d.kp[k][0], d.kp[k][1]);
    }
    std::printf("]");
    if (with_roi) std::printf(",\"roi\":[%.9g,%.9g,%.9g]", d.roi_cx, d.roi_cy, d.roi_side);
    std::printf("}");
}

// Input: src_w src_h min_score n, then n x (anchor_index score_logit r0..r11). Unlisted anchors get logit -100.
// Output: decoded (pre-NMS, letterboxed space, anchor order) and detections (weighted NMS + letterbox removal + ROI).
static int detector_decode() {
    namespace det = lpscam::detector;
    Reader r{ read_numbers() };
    const int src_w = r.next_int();
    const int src_h = r.next_int();
    const float min_score = static_cast<float>(r.next());
    const int n = r.next_int();
    std::vector<float> boxes(static_cast<size_t>(det::kNumAnchors) * det::kNumCoords, 0.0f);
    std::vector<float> scores(det::kNumAnchors, -100.0f);
    for (int i = 0; i < n; ++i) {
        const int idx = r.next_int();
        const float logit = static_cast<float>(r.next());
        float reg[det::kNumCoords];
        for (int k = 0; k < det::kNumCoords; ++k) reg[k] = static_cast<float>(r.next());
        if (idx < 0 || idx >= det::kNumAnchors) continue;
        scores[static_cast<size_t>(idx)] = logit;
        for (int k = 0; k < det::kNumCoords; ++k) boxes[static_cast<size_t>(idx) * det::kNumCoords + k] = reg[k];
    }
    const auto anchors = det::generate_ssd_anchors();
    const auto decoded = det::decode_detections(boxes.data(), scores.data(), anchors, min_score);
    const auto final_dets = det::postprocess(boxes.data(), scores.data(), anchors, src_w, src_h, min_score);
    std::printf("{\"decoded\":[");
    for (size_t i = 0; i < decoded.size(); ++i) {
        if (i) std::printf(",");
        print_detection(decoded[i], false);
    }
    std::printf("],\"detections\":[");
    for (size_t i = 0; i < final_dets.size(); ++i) {
        if (i) std::printf(",");
        print_detection(final_dets[i], true);
    }
    std::printf("]}\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Multi-body tracker (native/tracking/multi_body_tracker.hpp)
// ---------------------------------------------------------------------------------------------------------
static void read_pose(Reader& r, LPSCamBodySlot& s) {
    for (int i = 0; i < lm::COUNT; ++i) {
        s.landmarks[i].x = static_cast<float>(r.next());
        s.landmarks[i].y = static_cast<float>(r.next());
        s.landmarks[i].visibility = static_cast<float>(r.next());
        s.landmarks[i].presence = static_cast<float>(r.next());
    }
}

// Input: n w h, then per case: acquiring, 33 x (x y vis pres)
static int plausibility() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    const int w = r.next_int();
    const int h = r.next_int();
    std::printf("{\"results\":[");
    for (int k = 0; k < n; ++k) {
        const bool acq = r.next() > 0.5;
        LPSCamBodySlot s{};
        s.tracked = 1u;
        read_pose(r, s);
        const auto p = lpscam::mbt::evaluate_plausibility(s, w, h, acq);
        std::printf("%s{\"ok\":%s,\"score\":%.12g}", k ? "," : "", p.ok ? "true" : "false", p.score);
    }
    std::printf("]}\n");
    return 0;
}

// Input: n_frames, then per frame: now n_entries, per entry: slot present coasting depth stereo acquired_s + pose
static int dup_release() {
    namespace mbt = lpscam::mbt;
    Reader r{ read_numbers() };
    const int n = r.next_int();
    mbt::DuplicateReleaser rel;
    std::printf("{\"released\":[");
    for (int f = 0; f < n; ++f) {
        const double now = r.next();
        const int ne = r.next_int();
        std::array<LPSCamBodySlot, mbt::kMaxBodies> slots{};
        std::array<mbt::DupEntry, mbt::kMaxBodies> e{};
        for (int k = 0; k < ne; ++k) {
            const int s = std::clamp(r.next_int(), 0, mbt::kMaxBodies - 1);
            e[s].present = r.next() > 0.5;
            e[s].coasting = r.next() > 0.5;
            slots[s].depth_m = static_cast<float>(r.next());
            e[s].stereo = r.next() > 0.5;
            e[s].acquired_s = r.next();
            slots[s].tracked = 1u;
            read_pose(r, slots[s]);
            e[s].slot = &slots[s];
        }
        const uint32_t out = rel.update(e, now);
        std::printf("%s[", f ? "," : "");
        bool first = true;
        for (int s = 0; s < mbt::kMaxBodies; ++s) {
            if ((out >> s) & 1u) { std::printf(first ? "%d" : ",%d", s); first = false; }
        }
        std::printf("]");
    }
    std::printf("]}\n");
    return 0;
}

// Input: n_bodies, then per body: slot depth + pose + n_idx + idx... (non-zero pixels of its private mask)
static int mask_compose() {
    namespace mbt = lpscam::mbt;
    Reader r{ read_numbers() };
    const int n = r.next_int();
    std::array<LPSCamBodySlot, mbt::kMaxBodies> slots{};
    std::vector<std::vector<uint8_t>> masks(mbt::kMaxBodies, std::vector<uint8_t>(LPSCAM_MASK_BYTES, 0u));
    std::array<const LPSCamBodySlot*, mbt::kMaxBodies> sp{};
    std::array<const uint8_t*, mbt::kMaxBodies> mp{};
    mbt::MaskOwnership owner;
    for (int k = 0; k < n; ++k) {
        const int s = std::clamp(r.next_int(), 0, mbt::kMaxBodies - 1);
        slots[s].tracked = 1u;
        slots[s].depth_m = static_cast<float>(r.next());
        read_pose(r, slots[s]);
        const int ni = r.next_int();
        for (int i = 0; i < ni; ++i) {
            const int idx = r.next_int();
            if (idx >= 0 && idx < static_cast<int>(LPSCAM_MASK_BYTES)) masks[s][static_cast<size_t>(idx)] = static_cast<uint8_t>(s + 1);
        }
        owner.apply(slots[s], masks[s].data());
        sp[s] = &slots[s];
        mp[s] = masks[s].data();
    }
    std::vector<uint8_t> out(LPSCAM_MASK_BYTES, 0u);
    mbt::compose_masks(sp, mp, out.data());
    std::printf("{\"painted\":[");
    bool first = true;
    for (size_t p = 0; p < LPSCAM_MASK_BYTES; ++p) {
        if (!out[p]) continue;
        std::printf(first ? "[%d,%zu]" : ",[%d,%zu]", out[p], p);
        first = false;
    }
    std::printf("]}\n");
    return 0;
}

/*
 * Scripted scene for the tracker (fake detector + fake landmark model): persons with distinct shirts walk in and
 * out; prints every frame's slots/ids, releases, and acquisitions. See tests/test_multi_body.py for the script.
 */
class ScriptedBackend final : public lpscam::mbt::BodyInferenceBackend {
public:
    struct Person { bool visible = false; float cx = 0.5f; float score = 0.9f; uint8_t u = 128, v = 128; float size = 1.0f; uint8_t luma = 120; float wide = 1.0f; };   // wide < 1: sideways
    std::array<Person, 5> people{};
    float scale = 0.6f;
    int background_frames = 0;   // > 0: a background detector that answers this many frames later
    int waits = 0;               // detect() calls: the body loop waited for the detector

    bool detector_available() const override { return true; }
    bool detects_in_background() const override { return background_frames > 0; }
    bool start_detection(const lpscam::mbt::FrameView& f) override {
        if (frames_left_ > 0) return false;
        found_n_ = find(f, found_.data(), static_cast<int>(found_.size()));
        frames_left_ = background_frames;
        return true;
    }
    int poll_detection(const lpscam::mbt::FrameView&, lpscam::PersonDetection* out, int max_out, float& ms) override {
        if (frames_left_ == 0 || --frames_left_ > 0) return kDetectionPending;
        ms = 0.5f;
        const int n = (std::min)(found_n_, max_out);
        std::copy_n(found_.begin(), n, out);
        return n;
    }
    int detect(const lpscam::mbt::FrameView& f, lpscam::PersonDetection* out, int max_out, float& ms) override {
        ms = 0.5f;
        ++waits;
        return find(f, out, max_out);
    }
    /// The tracker takes the bodies it knows out of a run's picture (hide_bodies.hpp), except where `self` stands.
    static bool hidden(const lpscam::mbt::FrameView& f, const Person& p) {
        const auto here = [&p](const LPSCamBodySlot* b) {
            return b && std::fabs(0.5f * (b->landmarks[lm::LEFT_SHOULDER].x + b->landmarks[lm::RIGHT_SHOULDER].x) - p.cx) < 0.05f;
        };
        for (int i = 0; i < f.n_known; ++i) if (here(f.known[static_cast<size_t>(i)])) return !here(f.self);
        return false;
    }
    int find(const lpscam::mbt::FrameView& f, lpscam::PersonDetection* out, int max_out) const {
        int k = 0;
        for (const auto& p : people) {
            if (!p.visible || k >= max_out || hidden(f, p)) continue;
            lpscam::PersonDetection d{};
            d.score = p.score;
            d.xmin = p.cx - 0.03f * p.size; d.xmax = p.cx + 0.03f * p.size; d.ymin = y(0.15f, p); d.ymax = y(0.25f, p);
            d.kp[0][0] = p.cx; d.kp[0][1] = y(0.56f, p);
            d.kp[1][0] = p.cx; d.kp[1][1] = y(0.18f, p);
            lpscam::detector::detection_roi(d, static_cast<int>(f.width), static_cast<int>(f.height));
            out[k++] = d;
        }
        return k;
    }
    bool infer_roi(const lpscam::mbt::FrameView& f, lpscam::TrackRoiState& roi, const float* seed,
                   LPSCamBodySlot& slot, uint8_t* mask, float& ms) override {
        ms = 1.5f;
        const float fw = static_cast<float>(f.width), fh = static_cast<float>(f.height);
        lpscam::RoiSquare r{ fw * 0.5f, fh * 0.5f, (std::max)(fw, fh) };
        if (seed) { r = { seed[0], seed[1], seed[2] }; roi.prev_tracked = false; }
        else if (roi.prev_tracked) r = lpscam::roi_from_bbox(roi.prev_bbox, fw, fh);
        int best = -1;
        float best_d = 1e9f;
        for (int i = 0; i < static_cast<int>(people.size()); ++i) {
            if (!people[static_cast<size_t>(i)].visible || hidden(f, people[static_cast<size_t>(i)])) continue;
            const float dx = std::fabs(people[static_cast<size_t>(i)].cx * fw - r.cx);
            const float dy = std::fabs(y(0.53f, people[static_cast<size_t>(i)]) * fh - r.cy);
            if (dx > r.side * 0.5f || dy > r.side * 0.5f) continue;
            if (dx + dy < best_d) { best_d = dx + dy; best = i; }
        }
        std::memset(&slot, 0, sizeof(slot));
        if (mask) std::memset(mask, 0, LPSCAM_MASK_BYTES);
        if (best < 0) { roi.prev_tracked = false; return true; }
        fill(people[static_cast<size_t>(best)], slot, mask);
        for (int k = 0; k < 4; ++k) roi.prev_bbox[k] = roi.prev_tracked ? roi.prev_bbox[k] * 0.65f + slot.bbox[k] * 0.35f : slot.bbox[k];
        roi.prev_tracked = true;
        return true;
    }

    float y(float v, const Person& p) const { return 0.5f + (v - 0.5f) * scale * p.size; }

    void fill(const Person& p, LPSCamBodySlot& s, uint8_t* mask) const {
        const auto X = [&](float x) { return p.cx + (x - 0.5f) * scale * p.size * p.wide; };
        s.tracked = 1u;
        s.presence_score = 0.95f;
        s.depth_m = 2.2f;
        s.depth_source = LPSCAM_DEPTH_MONOCULAR;
        auto set = [&](int i, float x, float yy) {
            s.landmarks[i] = { X(x), y(yy, p), 0.0f, 0.95f, 0.95f };
            s.world_landmarks[i] = { (x - 0.5f) * 1.6f, (0.55f - yy) * 1.6f, 0.0f };
        };
        for (int i = 0; i <= 10; ++i) set(i, 0.50f, 0.20f);
        set(11, 0.42f, 0.34f); set(12, 0.58f, 0.34f); set(13, 0.35f, 0.46f); set(14, 0.65f, 0.46f);
        set(15, 0.31f, 0.56f); set(16, 0.69f, 0.56f);
        for (int i = 17; i <= 22; i += 2) set(i, 0.30f, 0.58f);
        for (int i = 18; i <= 22; i += 2) set(i, 0.70f, 0.58f);
        set(23, 0.45f, 0.56f); set(24, 0.55f, 0.56f); set(25, 0.44f, 0.74f); set(26, 0.56f, 0.74f);
        set(27, 0.44f, 0.90f); set(28, 0.56f, 0.90f); set(29, 0.43f, 0.92f); set(30, 0.57f, 0.92f);
        set(31, 0.42f, 0.92f); set(32, 0.58f, 0.92f);
        s.bbox[0] = X(0.30f); s.bbox[1] = y(0.20f, p); s.bbox[2] = X(0.70f); s.bbox[3] = y(0.92f, p);
        if (!mask) return;
        for (uint32_t yy = 0; yy < LPSCAM_MASK_HEIGHT; ++yy) {
            const float ny = (static_cast<float>(yy) + 0.5f) / LPSCAM_MASK_HEIGHT;
            for (uint32_t xx = 0; xx < LPSCAM_MASK_WIDTH; ++xx) {
                const float nx = (static_cast<float>(xx) + 0.5f) / LPSCAM_MASK_WIDTH;
                if (nx >= s.bbox[0] && nx <= s.bbox[2] && ny >= s.bbox[1] && ny <= s.bbox[3]) {
                    mask[static_cast<size_t>(yy) * LPSCAM_MASK_WIDTH + xx] = 1u;
                }
            }
        }
    }

    /// YUY2 frame: grey background, each visible person's torso painted in its shirt colour.
    void render(std::vector<uint8_t>& yuy2, uint32_t w, uint32_t h) const {
        for (size_t i = 0; i + 3 < yuy2.size(); i += 4) { yuy2[i] = 120; yuy2[i + 1] = 128; yuy2[i + 2] = 120; yuy2[i + 3] = 128; }
        for (const auto& p : people) {
            if (!p.visible) continue;
            const int x0 = static_cast<int>((p.cx - 0.10f * scale * p.size * p.wide) * w), x1 = static_cast<int>((p.cx + 0.10f * scale * p.size * p.wide) * w);
            const int y0 = static_cast<int>(y(0.30f, p) * h), y1 = static_cast<int>(y(0.60f, p) * h);
            for (int yy = (std::max)(0, y0); yy < (std::min)(static_cast<int>(h), y1); ++yy) {
                for (int xx = (std::max)(0, x0) & ~1; xx + 1 < (std::min)(static_cast<int>(w), x1); xx += 2) {
                    uint8_t* q = yuy2.data() + (static_cast<size_t>(yy) * w + xx) * 2u;
                    q[0] = q[2] = p.luma; q[1] = p.u; q[3] = p.v;
                }
            }
        }
    }

private:
    std::array<lpscam::PersonDetection, lpscam::mbt::kMaxDetections> found_{};
    int found_n_ = 0;
    int frames_left_ = 0;
};

/// Input: [frames the detector takes in the background, 0 = the loop waits for it].
static int assign_scenario() {
    namespace mbt = lpscam::mbt;
    const auto in = read_numbers();
    ScriptedBackend be;
    be.background_frames = in.empty() ? 0 : static_cast<int>(in[0]);
    // 0 = A, 1 = B, 2 = C, 3 = E (stranger at C's place)
    be.people[0] = { true, 0.18f, 0.95f, 60, 200 };
    be.people[1] = { false, 0.50f, 0.90f, 200, 60 };
    be.people[2] = { false, 0.82f, 0.85f, 60, 60 };
    be.people[3] = { false, 0.82f, 0.85f, 200, 200 };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>(3);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u);
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    struct Phase { const char* name; int end; };
    static const Phase phases[] = {
        { "solo", 30 }, { "trio", 120 }, { "dup", 180 }, { "apart", 240 }, { "away", 300 },
        { "stranger", 360 }, { "e_leaves", 420 }, { "reentry", 480 },
    };
    std::printf("{\"frames\":[");
    int ph = 0;
    std::array<uint32_t, mbt::kMaxBodies> prev_ids{};
    std::string acq;
    for (int k = 0; k < 480; ++k) {
        while (k >= phases[ph].end) ++ph;
        const std::string name = phases[ph].name;
        auto& P = be.people;
        P[1].visible = (name == "trio" || name == "dup" || name == "apart");
        P[2].visible = (name == "trio" || name == "dup" || name == "apart" || name == "reentry");
        P[3].visible = (name == "stranger");
        if (name == "dup") P[1].cx = 0.50f + (0.19f - 0.50f) * (std::min)(1.0f, static_cast<float>(k - 120) / 30.0f);
        if (name == "apart") P[1].cx = 0.50f;
        be.render(frame, W, H);
        mbt::FrameView fv;
        fv.left = frame.data();
        fv.right = frame.data();
        fv.width = W;
        fv.height = H;
        fv.timestamp_s = 100.0 + k / 30.0;
        fv.synthetic = true;
        mbt::TrackerOutput out;
        tracker->process(be, fv, out, mask.data());
        std::printf("%s{\"k\":%d,\"t\":%.6f,\"phase\":\"%s\",\"tracked_mask\":%u,\"released\":[", k ? "," : "", k,
                    fv.timestamp_s, name.c_str(), out.tracked_mask);
        bool first = true;
        for (int s = 0; s < mbt::kMaxBodies; ++s) {
            if ((tracker->last_released() >> s) & 1u) { std::printf(first ? "%d" : ",%d", s); first = false; }
        }
        std::printf("],\"bodies\":[");
        first = true;
        for (int s = 0; s < mbt::kMaxBodies; ++s) {
            const auto& b = out.slots[static_cast<size_t>(s)];
            if (!b.tracked) continue;
            std::printf(first ? "{\"slot\":%d,\"body_id\":%u,\"cx\":%.4f}" : ",{\"slot\":%d,\"body_id\":%u,\"cx\":%.4f}",
                        s, b.body_id, 0.5f * (b.bbox[0] + b.bbox[2]));
            first = false;
            if (b.body_id != prev_ids[static_cast<size_t>(s)]) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%s{\"k\":%d,\"slot\":%d,\"body_id\":%u}", acq.empty() ? "" : ",", k, s, b.body_id);
                acq += buf;
            }
        }
        for (int s = 0; s < mbt::kMaxBodies; ++s) prev_ids[static_cast<size_t>(s)] = out.slots[static_cast<size_t>(s)].tracked ? out.slots[static_cast<size_t>(s)].body_id : 0u;
        std::printf("]}");
    }
    std::printf("],\"acquisitions\":[%s],\"waits\":%d}\n", acq.c_str(), be.waits);
    return 0;
}

/*
 * BackgroundDetector (background_detector.hpp) with a detector that sleeps: the caller's cost of start() and poll(),
 * refusal while a run is in progress or not collected, one delivery per run, stale results dropped, and a clean end in
 * the middle of a run. Prints what the test asserts.
 */
static int background_detector() {
    namespace mbt = lpscam::mbt;
    (void)read_numbers();
    using Clock = std::chrono::steady_clock;
    constexpr int kPending = mbt::BodyInferenceBackend::kDetectionPending;
    constexpr auto kRun = std::chrono::milliseconds(60);
    const auto ms_since = [](Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); };
    std::atomic<int> runs{ 0 }, prepared{ 0 };
    const auto make = [&] {
        return std::make_unique<lpscam::BackgroundDetector>(
            [&](const mbt::FrameView& f) { ++prepared; return f.right != nullptr; },
            [&](lpscam::PersonDetection* out, int max_out, float& ms) {
                std::this_thread::sleep_for(kRun);
                ms = 60.0f;
                out[0].score = static_cast<float>(++runs);
                return (std::min)(1, max_out);
            });
    };
    uint8_t pixel = 0;
    mbt::FrameView f;
    f.right = &pixel;
    f.width = 1280u;
    f.height = 800u;
    f.timestamp_s = 10.0;
    std::array<lpscam::PersonDetection, mbt::kMaxDetections> out{};
    float ms = 0.0f;
    auto det = make();
    const auto wait_done = [&](const mbt::FrameView& now) {   // polls until the run is over (or 2 s)
        int got = kPending;
        for (const auto t0 = Clock::now(); got == kPending && ms_since(t0) < 2000.0;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            got = det->poll(now, out.data(), mbt::kMaxDetections, ms);
        }
        return got;
    };
    const auto settle = [&](int n) {   // the n-th run is over, its result not collected
        for (const auto t0 = Clock::now(); runs.load() < n && ms_since(t0) < 2000.0;) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    };

    const int idle = det->poll(f, out.data(), mbt::kMaxDetections, ms);
    auto t0 = Clock::now();
    const bool started = det->start(f);
    const bool again = det->start(f);
    const int early = det->poll(f, out.data(), mbt::kMaxDetections, ms);
    const double caller_ms = ms_since(t0);
    const int first = wait_done(f);
    const float first_score = out[0].score, first_ms = ms;
    const int twice = det->poll(f, out.data(), mbt::kMaxDetections, ms);

    det->start(f);
    settle(2);
    const bool uncollected = det->start(f);
    mbt::FrameView other = f;
    other.width = 640u;
    other.height = 400u;
    const int resized = det->poll(other, out.data(), mbt::kMaxDetections, ms);

    det->start(f);
    settle(3);
    mbt::FrameView late = f;
    late.timestamp_s = f.timestamp_s + 0.6;
    const int stale = det->poll(late, out.data(), mbt::kMaxDetections, ms);
    const bool after_drop = det->start(late);
    const int fresh = wait_done(late);

    mbt::FrameView empty = f;
    empty.right = nullptr;
    const bool bad_frame = det->start(empty);
    const bool after_bad = det->start(f);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    t0 = Clock::now();
    det.reset();   // in the middle of a run
    const double end_ms = ms_since(t0);
    std::printf("{\"idle\":%d,\"started\":%d,\"again\":%d,\"early\":%d,\"caller_ms\":%.3f,\"first\":%d,\"first_score\":%g,"
                "\"first_ms\":%g,\"twice\":%d,\"uncollected\":%d,\"resized\":%d,\"stale\":%d,\"after_drop\":%d,\"fresh\":%d,"
                "\"bad_frame\":%d,\"after_bad\":%d,\"end_ms\":%.1f,\"runs\":%d,\"prepared\":%d,\"pending\":%d}\n",
                idle, started, again, early, caller_ms, first, static_cast<double>(first_score), static_cast<double>(first_ms),
                twice, uncollected, resized, stale, after_drop, fresh, bad_frame, after_bad, end_ms, runs.load(),
                prepared.load(), kPending);
    return 0;
}

/*
 * Regression guard: with one person in front of the camera the tracker must equal the pre-tracker single-body
 * loop (backend.infer_yuy2 -> SkalitzPipelineCpp::process -> publish slot 0 + mask) byte for byte, except body_id,
 * which is now a new id per (re)acquisition. Prints per-frame equality.
 *   --feed-fallback        no detector model: the tracker's single-body fallback path;
 *   --feed-solo-detector   detector present, shipping phase limit (kPhaseLimit): the multi-body path.
 * The "legacy" reference is the old loop rebuilt from the same backend crop rule (TrackRoiState/roi_from_bbox) and
 * SkalitzPipelineCpp, so this proves the tracker adds nothing for one body; it is not a comparison with the
 * binaries that predate the tracker.
 */
class NoDetectorBackend final : public lpscam::mbt::BodyInferenceBackend {
public:
    ScriptedBackend inner;
    bool with_detector = false;
    int seeds_seen = 0;
    int detector_runs = 0;
    bool detector_available() const override { return with_detector; }
    int detect(const lpscam::mbt::FrameView& f, lpscam::PersonDetection* out, int max_out, float& ms) override {
        if (!with_detector) { ms = 0.0f; return -1; }
        ++detector_runs;
        return inner.detect(f, out, max_out, ms);
    }
    bool infer_roi(const lpscam::mbt::FrameView& f, lpscam::TrackRoiState& roi, const float* seed, LPSCamBodySlot& slot,
                   uint8_t* mask, float& ms) override {
        if (seed) ++seeds_seen;
        return inner.infer_roi(f, roi, seed, slot, mask, ms);
    }
};

/* AI runs per second at 30 fps: person in view, just left, and gone for long; then the time to find them again. */
static int empty_room() {
    namespace mbt = lpscam::mbt;
    (void)read_numbers();
    NoDetectorBackend be;
    be.with_detector = true;
    be.inner.people[0] = { true, 0.40f, 0.95f, 60, 200 };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    int runs[4] = {}, found_after = -1;
    for (int k = 0; k < 510; ++k) {                       // 0-2 s in view, 2-15 s empty, then back
        be.inner.people[0].visible = k < 60 || k >= 450;
        be.inner.render(frame, W, H);
        mbt::FrameView fv;
        fv.left = frame.data(); fv.right = frame.data(); fv.width = W; fv.height = H;
        fv.timestamp_s = 50.0 + k / 30.0;
        mbt::TrackerOutput out;
        tracker->process(be, fv, out, mask.data());
        const int part = k < 60 ? 0 : k < 180 ? 1 : (k >= 270 && k < 450) ? 2 : 3;
        runs[part] += out.roi_runs;
        if (k >= 450 && found_after < 0 && out.tracked_mask) found_after = k - 450;
    }
    std::printf("{\"in_view\":%.1f,\"just_left\":%.1f,\"empty\":%.1f,\"found_after\":%d}\n",
                runs[0] / 2.0, runs[1] / 4.0, runs[2] / 6.0, found_after);
    return 0;
}

static int fallback_regression(bool with_detector) {
    namespace mbt = lpscam::mbt;
    (void)read_numbers();
    NoDetectorBackend be;
    be.with_detector = with_detector;
    be.inner.people[0] = { true, 0.40f, 0.95f, 60, 200 };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    auto legacy_pipe = std::make_unique<SkalitzPipelineCpp>();
    lpscam::TrackRoiState legacy_roi{};
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u);
    std::vector<uint8_t> mask_t(LPSCAM_MASK_BYTES, 0u), mask_l(LPSCAM_MASK_BYTES, 0u);
    int equal_frames = 0, frames = 0;
    std::string ids;
    for (int k = 0; k < 180; ++k) {
        be.inner.people[0].visible = !(k >= 60 && k < 120);
        be.inner.people[0].cx = 0.40f + 0.1f * std::sin(k * 0.05f);
        be.inner.render(frame, W, H);
        mbt::FrameView fv;
        fv.left = frame.data(); fv.right = frame.data(); fv.width = W; fv.height = H;
        fv.timestamp_s = 50.0 + k / 30.0;
        fv.synthetic = false;
        mbt::TrackerOutput out;
        const bool ok_t = tracker->process(be, fv, out, mask_t.data());

        LPSCamBodySlot ls{};
        float ms = 0.0f;
        const bool ok_l = be.inner.infer_roi(fv, legacy_roi, nullptr, ls, mask_l.data(), ms);
        legacy_pipe->process(fv.left, fv.right, W, H, fv.timestamp_s, ls, mask_l.data(), false);
        LPSCamBodySlot pub[LPSCAM_MAX_BODIES]{};
        if (ls.tracked) pub[0] = ls;

        bool same = ok_t == ok_l && out.tracked_mask == (ls.tracked ? 1u : 0u) &&
                    std::memcmp(mask_t.data(), mask_l.data(), LPSCAM_MASK_BYTES) == 0;
        for (int s = 0; s < mbt::kMaxBodies && same; ++s) {
            LPSCamBodySlot a = out.slots[static_cast<size_t>(s)], b = pub[s];
            a.body_id = 0u; b.body_id = 0u;
            same = std::memcmp(&a, &b, sizeof(a)) == 0;
        }
        equal_frames += same ? 1 : 0;
        ++frames;
        if (out.slots[0].tracked) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%u", ids.empty() ? "" : ",", out.slots[0].body_id);
            ids += buf;
        }
    }
    std::printf("{\"frames\":%d,\"equal_frames\":%d,\"seeds\":%d,\"detector_runs\":%d,\"phase_limit\":%d,"
                "\"fallback\":%s,\"ids\":[%s]}\n", frames, equal_frames, be.seeds_seen, be.detector_runs,
                tracker->phase_limit(), tracker->fallback_mode() ? "true" : "false", ids.c_str());
    return 0;
}

/*
 * MultiBodyTracker::set_quality_level: the same scripted scenes at level 0 and 1 (the level is set at frame 60, once
 * everybody is tracked). Prints per scene and level: frames whose bodies equal level 0 byte for byte, frames whose mask
 * differs, frames where a body's own chest carries another value than its slot's, and detector runs after frame 60.
 * Input: the limit.
 *   solo   one person walks slowly          duo    two people apart
 *   cross  two people walk past each other  lost   the second of two is hidden for 0.4 s (still coasting)
 */
static int quality_levels() {
    namespace mbt = lpscam::mbt;
    const auto in = read_numbers();
    const int limit = in.empty() ? mbt::kPhaseLimit : static_cast<int>(in[0]);
    static const char* const scenes[] = { "solo", "duo", "cross", "lost" };
    const uint32_t W = 320, H = 200;
    constexpr int kFrames = 240;
    std::printf("{");
    for (int sc = 0; sc < 4; ++sc) {
        std::vector<std::array<LPSCamBodySlot, mbt::kMaxBodies>> ref;
        std::vector<std::vector<uint8_t>> ref_mask;
        std::printf("%s\"%s\":[", sc ? "," : "", scenes[sc]);
        for (int level = 0; level <= 1; ++level) {
            NoDetectorBackend be;
            be.with_detector = true;
            be.inner.people[0] = { true, 0.30f, 0.95f, 60, 200 };
            be.inner.people[1] = { sc != 0, 0.70f, 0.90f, 200, 60 };
            auto tracker = std::make_unique<mbt::MultiBodyTracker>(limit);
            std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
            int equal = 0, mask_diff = 0, wrong = 0, runs0 = 0, both = 0;
            for (int k = 0; k < kFrames; ++k) {
                if (k == 60) { tracker->set_quality_level(level); runs0 = be.detector_runs; }
                auto& P = be.inner.people;
                const float walk = k < 60 ? 0.0f : (std::min)(1.0f, static_cast<float>(k - 60) / 150.0f);
                if (scenes[sc][0] == 's') P[0].cx = 0.30f + 0.4f * walk;
                if (scenes[sc][0] == 'c') { P[0].cx = 0.30f + 0.4f * walk; P[1].cx = 0.70f - 0.4f * walk; }
                if (scenes[sc][0] == 'l') P[1].visible = !(k >= 120 && k < 132);
                be.inner.render(frame, W, H);
                mbt::FrameView fv;
                fv.left = frame.data(); fv.right = frame.data(); fv.width = W; fv.height = H;
                fv.timestamp_s = 30.0 + k / 30.0;
                fv.synthetic = true;
                mbt::TrackerOutput out;
                tracker->process(be, fv, out, mask.data());
                if (level == 0) { ref.push_back(out.slots); ref_mask.push_back(mask); }
                const auto& r = ref[static_cast<size_t>(k)];
                equal += std::memcmp(r.data(), out.slots.data(), sizeof(LPSCamBodySlot) * r.size()) == 0 ? 1 : 0;
                mask_diff += mask != ref_mask[static_cast<size_t>(k)] ? 1 : 0;
                both += out.tracked_mask == (sc ? 3u : 1u) ? 1 : 0;
                const bool apart = std::fabs(P[0].cx - P[1].cx) > 0.30f || sc == 0;
                for (int s = 0; s < mbt::kMaxBodies && k >= 60 && apart; ++s) {
                    const auto& b = out.slots[static_cast<size_t>(s)];
                    if (!b.tracked) continue;
                    const float cx = 0.5f * (b.landmarks[11].x + b.landmarks[12].x), cy = b.landmarks[11].y + 0.03f;
                    const size_t at = static_cast<size_t>(cy * LPSCAM_MASK_HEIGHT) * LPSCAM_MASK_WIDTH +
                                      static_cast<size_t>(cx * LPSCAM_MASK_WIDTH);
                    wrong += mask[at] != static_cast<uint8_t>(s + 1) ? 1 : 0;
                }
            }
            std::printf("%s{\"frames\":%d,\"equal\":%d,\"mask_diff\":%d,\"wrong_chest\":%d,\"all_tracked\":%d,"
                        "\"detector_runs\":%d}", level ? "," : "", kFrames, equal, mask_diff, wrong, both,
                        be.detector_runs - runs0);
        }
        std::printf("]");
    }
    std::printf("}\n");
    return 0;
}

/*
 * Which place a dancer gets when they come back (the game ties player 1 to slot 0). Per scene: the slots tracked before
 * they leave and one second after they are back. "other" = the camera sees another shirt colour than before.
 *   same / other / moved   one dancer, away for `gap` s; back with the same look, another look, another look and place
 *   duo_*                  two dancers; both leave, then only player 2 comes back (same look, another look)
 *   left_2nd               player 1 leaves for good, then player 2 leaves too and is back with another look
 *   guest / guest_far      player 2 stays, player 1 leaves and somebody else comes in, where they were or elsewhere
 * Input: the limit. Also printed: the slots 5 s after they are back.
 */
static int return_places() {
    namespace mbt = lpscam::mbt;
    const auto in = read_numbers();
    const int limit = in.empty() ? mbt::kPhaseLimit : static_cast<int>(in[0]);
    struct Scene { const char* name; bool two; double gap; bool other; bool moved; int kind; };
    const Scene scenes[] = {
        { "same", false, 1.0, false, false, 0 },      { "other", false, 1.0, true, false, 0 },
        { "other_long", false, 5.0, true, false, 0 }, { "moved", false, 1.0, true, true, 0 },
        { "duo_same", true, 1.0, false, false, 0 },   { "duo_other", true, 1.0, true, false, 0 },
        { "left_2nd", true, 1.0, true, false, 1 },    { "guest", true, 1.0, true, false, 2 },
        { "guest_far", true, 1.0, true, true, 2 },
    };
    const uint32_t W = 320, H = 200;
    std::printf("{");
    for (size_t sc = 0; sc < std::size(scenes); ++sc) {
        const Scene& c = scenes[sc];
        ScriptedBackend be;
        be.people[0] = { true, 0.30f, 0.95f, 60, 200 };
        be.people[1] = { c.two, 0.70f, 0.90f, 200, 60 };
        auto tracker = std::make_unique<mbt::MultiBodyTracker>(limit);
        std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
        const int leave = 90, back = leave + static_cast<int>(c.gap * 30.0);
        uint32_t before = 0u, after = 0u, later = 0u, end = 0u;
        for (int k = 0; k < back + 150; ++k) {
            auto& P = be.people;
            const size_t who = c.two && c.kind != 2 ? 1u : 0u;   // the one who comes back
            const bool away = k >= leave && k < back;
            P[who].visible = !away;
            if (c.kind == 0 && c.two) P[0].visible = k < leave;
            if (c.kind == 1) P[0].visible = k < 30;   // away for 2 s when player 2 leaves
            if (k == back && c.other) { P[who].u = 128; P[who].v = 30; }
            if (k == back && c.moved) P[who].cx = c.two ? 0.45f : 0.62f;
            be.render(frame, W, H);
            mbt::FrameView fv;
            fv.left = frame.data(); fv.right = frame.data(); fv.width = W; fv.height = H;
            fv.timestamp_s = 30.0 + k / 30.0;
            fv.synthetic = true;
            mbt::TrackerOutput out;
            tracker->process(be, fv, out, mask.data());
            if (k == 25) before = out.tracked_mask;
            if (k == back + 30) after = out.tracked_mask;
            if (k == back + 59) later = out.tracked_mask;
            if (k == back + 149) end = out.tracked_mask;
        }
        std::printf("%s\"%s\":[%u,%u,%u,%u]", sc ? "," : "", c.name, before, after, later, end);
    }
    std::printf("}\n");
    return 0;
}

/*
 * The tracker keeps the raw visibility for its own consumers (mask ownership, duplicate release, re-entry) and
 * publishes the held one: one person, left wrist raw 0.2 on frames 40-45 (a 200 ms dip at 30 FPS).
 * Prints per dip frame the published and the tracker-internal (t.slot / last_live) left-wrist visibility.
 */
class WristDipBackend final : public lpscam::mbt::BodyInferenceBackend {
public:
    ScriptedBackend inner;
    float wrist_vis = -1.0f;
    bool detector_available() const override { return false; }
    int detect(const lpscam::mbt::FrameView&, lpscam::PersonDetection*, int, float& ms) override { ms = 0.0f; return -1; }
    bool infer_roi(const lpscam::mbt::FrameView& f, lpscam::TrackRoiState& roi, const float* seed, LPSCamBodySlot& slot,
                   uint8_t* mask, float& ms) override {
        const bool ok = inner.infer_roi(f, roi, seed, slot, mask, ms);
        if (ok && slot.tracked && wrist_vis >= 0.0f) slot.landmarks[lm::LEFT_WRIST].visibility = wrist_vis;
        return ok;
    }
};

static int tracker_raw_confidence() {
    namespace mbt = lpscam::mbt;
    (void)read_numbers();
    WristDipBackend be;
    be.inner.people[0] = { true, 0.45f, 0.95f, 60, 200 };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u);
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    std::printf("{\"frames\":[");
    bool first = true;
    for (int k = 0; k < 60; ++k) {
        be.wrist_vis = (k >= 40 && k < 46) ? 0.2f : -1.0f;
        be.inner.render(frame, W, H);
        mbt::FrameView fv;
        fv.left = frame.data(); fv.right = frame.data(); fv.width = W; fv.height = H;
        fv.timestamp_s = 20.0 + k / 30.0;
        fv.synthetic = true;
        mbt::TrackerOutput out;
        tracker->process(be, fv, out, mask.data());
        if (k < 40 || k >= 46) continue;
        const auto& t = tracker->track(0);
        std::printf("%s{\"k\":%d,\"tracked\":%u,\"published\":%.6f,\"internal\":%.6f,\"last_live\":%.6f}",
                    first ? "" : ",", k, out.slots[0].tracked,
                    static_cast<double>(out.slots[0].landmarks[lm::LEFT_WRIST].visibility),
                    static_cast<double>(t.slot.landmarks[lm::LEFT_WRIST].visibility),
                    static_cast<double>(t.last_live.landmarks[lm::LEFT_WRIST].visibility));
        first = false;
    }
    std::printf("]}\n");
    return 0;
}

// Published confidence hold on one joint (LEFT_WRIST; every other joint is lost at raw 0).
// Input: n, then per frame: dt x y raw. Output: the published value per frame.
static int confidence_hold() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    ConfidenceHoldCpp hold;
    std::printf("{\"published\":[");
    for (int t = 0; t < n; ++t) {
        LPSCamBodySlot slot{};
        const double dt = r.next();
        slot.landmarks[lm::LEFT_WRIST].x = static_cast<float>(r.next());
        slot.landmarks[lm::LEFT_WRIST].y = static_cast<float>(r.next());
        slot.landmarks[lm::LEFT_WRIST].visibility = static_cast<float>(r.next());
        hold.apply(slot, dt);
        std::printf(t ? ",%.9g" : "%.9g", static_cast<double>(slot.landmarks[lm::LEFT_WRIST].visibility));
    }
    std::printf("]}\n");
    return 0;
}

} // namespace feed

// ---------------------------------------------------------------------------------------------------------------
// Self-contained C++ invariant modes
// ---------------------------------------------------------------------------------------------------------------
namespace fixture_pose {

// Hip-centred BlazePose world pose (x image-right, +Y up, +Z away from camera). The dancer faces the camera,
// so the LEFT joints are on image right (+x).
static void world_pose(LPSCamBodySlot& slot) {
    auto set = [&](int j, double x, double y, double z) {
        slot.world_landmarks[j] = { static_cast<float>(x), static_cast<float>(y), static_cast<float>(z) };
    };
    for (int j = 0; j < lm::COUNT; ++j) set(j, 0.0, 0.62, -0.04);   // face points around the nose
    set(lm::NOSE, 0.0, 0.65, -0.03);
    set(lm::LEFT_SHOULDER, 0.18, 0.50, 0.02);   set(lm::RIGHT_SHOULDER, -0.18, 0.50, 0.02);
    set(lm::LEFT_ELBOW, 0.25, 0.28, -0.15);     set(lm::RIGHT_ELBOW, -0.25, 0.28, -0.15);
    set(lm::LEFT_WRIST, 0.28, 0.05, -0.25);     set(lm::RIGHT_WRIST, -0.28, 0.05, -0.25);
    set(lm::LEFT_INDEX, 0.29, -0.04, -0.28);    set(lm::RIGHT_INDEX, -0.29, -0.04, -0.28);
    set(lm::LEFT_PINKY, 0.31, -0.02, -0.27);    set(lm::RIGHT_PINKY, -0.31, -0.02, -0.27);
    set(lm::LEFT_THUMB, 0.26, -0.01, -0.29);    set(lm::RIGHT_THUMB, -0.26, -0.01, -0.29);
    set(lm::LEFT_HIP, 0.10, 0.0, 0.0);          set(lm::RIGHT_HIP, -0.10, 0.0, 0.0);
    set(lm::LEFT_KNEE, 0.10, -0.45, -0.06);     set(lm::RIGHT_KNEE, -0.10, -0.45, -0.06);
    set(lm::LEFT_ANKLE, 0.10, -0.88, 0.05);     set(lm::RIGHT_ANKLE, -0.10, -0.88, 0.05);
    set(lm::LEFT_HEEL, 0.10, -0.92, 0.09);      set(lm::RIGHT_HEEL, -0.10, -0.92, 0.09);
    set(lm::LEFT_FOOT_INDEX, 0.10, -0.93, -0.06); set(lm::RIGHT_FOOT_INDEX, -0.10, -0.93, -0.06);
}

static std::array<Joint3D, lm::COUNT> to_joints(const LPSCamBodySlot& slot) {
    std::array<Joint3D, lm::COUNT> j{};
    for (int i = 0; i < lm::COUNT; ++i) {
        j[i].pos = { slot.world_landmarks[i].x, slot.world_landmarks[i].y, slot.world_landmarks[i].z };
        j[i].conf = 0.95f;
    }
    return j;
}

static void gray_to_yuy2(const std::vector<uint8_t>& gray, std::vector<uint8_t>& yuy2) {
    yuy2.assign(gray.size() * 2u, 128u);
    for (size_t i = 0; i < gray.size(); ++i) yuy2[2u * i] = gray[i];
}

} // namespace fixture_pose

/*
 * Pipeline (F3 + F5): real stereo on the textured fixture, arm-only stereo bias (left elbow invisible -> no stereo,
 * left wrist stereo-valid), then a 0.2 s stereo dropout with monocular values far from the stereo ones.
 */
static int run_pipeline_stereo_arm() {
    using namespace stereo_fixture;
    std::vector<uint8_t> left_gray, right_gray, left_yuy2, right_yuy2;
    build_pair(/*camera_order=*/true, left_gray, right_gray);
    fixture_pose::gray_to_yuy2(left_gray, left_yuy2);
    fixture_pose::gray_to_yuy2(right_gray, right_yuy2);
    const auto lm_xyc = landmarks(0.0, 0.0);

    SkalitzPipelineCpp pipe;
    {
        // Only the stereo limb fusion and the root are under test: everything that rescales, levels, completes or
        // rescues joints has its own tests.
        PipelineFeaturesCpp only;
        only.arm_guards = only.body_model = only.height_scale = only.depth_gain = only.pitch_leveling = false;
        only.wrist_flow = only.stereo_rescue = only.leg_depth = false;
        pipe.set_features(only);
    }
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    auto make_slot = [&](LPSCamBodySlot& slot) {
        slot = LPSCamBodySlot{};
        slot.tracked = 1u;
        slot.presence_score = 0.95f;
        for (int i = 0; i < lm::COUNT; ++i) {
            // Joints the fixture does not place sit on the torso centre (textured) with high visibility
            const bool placed = lm_xyc[i][2] > 0.0f;
            slot.landmarks[i] = { placed ? lm_xyc[i][0] : 0.45f, placed ? lm_xyc[i][1] : 0.55f, 0.0f, 0.95f, 0.95f };
        }
        slot.landmarks[lm::LEFT_ELBOW].visibility = 0.25f;   // no stereo, hidden for the filter
        fixture_pose::world_pose(slot);
        slot.depth_m = 3.0f;       // monocular estimates, deliberately far from the stereo answer
        slot.center_x_m = 0.40f;
        slot.center_y_m = 0.30f;
    };

    const double dt = 1.0 / 60.0;
    double t_s = 10.0;
    LPSCamBodySlot slot{};
    double max_rw_step = 0.0, prev_rw = 0.0;
    bool have_prev = false;
    for (int f = 0; f < 90; ++f) {
        make_slot(slot);
        pipe.process(left_yuy2.data(), right_yuy2.data(), W, H, t_s, slot, mask.data(), false);
        t_s += dt;
        const double rw = slot.world_landmarks[lm::RIGHT_WRIST].z;
        if (have_prev && f >= 1) max_rw_step = (std::max)(max_rw_step, std::fabs(rw - prev_rw));
        prev_rw = rw;
        have_prev = true;
    }
    const LPSCamBodySlot stereo_slot = slot;

    // 0.2 s without stereo (left band missing): the monocular values (3.0 m, 0.40, 0.30) must not leak in
    double max_depth_dev = 0.0, max_cx_dev = 0.0, max_cy_dev = 0.0;
    for (int f = 0; f < 12; ++f) {
        make_slot(slot);
        pipe.process(nullptr, right_yuy2.data(), W, H, t_s, slot, mask.data(), false);
        t_s += dt;
        max_depth_dev = (std::max)(max_depth_dev, std::fabs(static_cast<double>(slot.depth_m - stereo_slot.depth_m)));
        max_cx_dev = (std::max)(max_cx_dev, std::fabs(static_cast<double>(slot.center_x_m - stereo_slot.center_x_m)));
        max_cy_dev = (std::max)(max_cy_dev, std::fabs(static_cast<double>(slot.center_y_m - stereo_slot.center_y_m)));
    }
    const int dropout_source = static_cast<int>(slot.depth_source);

    std::printf(
        "{"
        "\"stereo_source\":%d,\"dropout_source\":%d,\"stereo_const\":%d,\"mono_const\":%d,"
        "\"depth_m\":%.6f,\"expected_depth_m\":%.6f,"
        "\"rw_z\":%.6f,\"lw_z\":%.6f,\"le_z\":%.6f,\"ri_z\":%.6f,\"max_rw_step\":%.6f,"
        "\"r_bias\":%.6f,\"l_elbow_bias\":%.6f,"
        "\"nose_z\":%.6f,\"lh_z\":%.6f,\"lk_z\":%.6f,\"rk_z\":%.6f,\"la_z\":%.6f,"
        "\"max_depth_dev\":%.6f,\"max_cx_dev\":%.6f,\"max_cy_dev\":%.6f,"
        "\"finite\":%s"
        "}\n",
        static_cast<int>(stereo_slot.depth_source), dropout_source,
        static_cast<int>(LPSCAM_DEPTH_STEREO), static_cast<int>(LPSCAM_DEPTH_MONOCULAR),
        static_cast<double>(stereo_slot.depth_m), expected_depth(),
        static_cast<double>(stereo_slot.world_landmarks[lm::RIGHT_WRIST].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::LEFT_WRIST].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::LEFT_ELBOW].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::RIGHT_INDEX].z),
        max_rw_step,
        pipe.limb_depth().bias(3), pipe.limb_depth().bias(0),
        static_cast<double>(stereo_slot.world_landmarks[lm::NOSE].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::LEFT_HIP].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::LEFT_KNEE].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::RIGHT_KNEE].z),
        static_cast<double>(stereo_slot.world_landmarks[lm::LEFT_ANKLE].z),
        max_depth_dev, max_cx_dev, max_cy_dev,
        (std::isfinite(slot.depth_m) && std::isfinite(slot.world_landmarks[lm::RIGHT_WRIST].z)) ? "true" : "false"
    );
    return 0;
}

/* Identity gate (F7): two torso textures, and an impostor frame through the full pipeline. */
static int run_identity_texture() {
    constexpr uint32_t W = 640u, H = 400u;
    auto uniform = [&](uint8_t y, uint8_t u, uint8_t v) {
        std::vector<uint8_t> img(static_cast<size_t>(W) * H * 2u);
        for (size_t px = 0; px + 1 < static_cast<size_t>(W) * H; px += 2) {
            img[px * 2u + 0u] = y; img[px * 2u + 1u] = u; img[px * 2u + 2u] = y; img[px * 2u + 3u] = v;
        }
        return img;
    };
    const auto shirt_a = uniform(60u, 90u, 170u);
    const auto shirt_b = uniform(200u, 160u, 90u);

    auto body_at = [&](double cx, LPSCamBodySlot& slot) {
        slot = LPSCamBodySlot{};
        slot.tracked = 1u;
        slot.presence_score = 0.95f;
        for (int i = 0; i < lm::COUNT; ++i) slot.landmarks[i] = { static_cast<float>(cx), 0.45f, 0.0f, 0.0f, 0.0f };
        auto put = [&](int j, double x, double y) { slot.landmarks[j] = { static_cast<float>(x), static_cast<float>(y), 0.0f, 0.95f, 0.95f }; };
        put(lm::LEFT_SHOULDER, cx + 0.06, 0.35); put(lm::RIGHT_SHOULDER, cx - 0.06, 0.35);
        put(lm::LEFT_HIP, cx + 0.04, 0.60);      put(lm::RIGHT_HIP, cx - 0.04, 0.60);
        put(lm::NOSE, cx, 0.22);
        fixture_pose::world_pose(slot);
        slot.depth_m = 2.2f;
        slot.center_x_m = static_cast<float>((cx - 0.5) * 2.5);
    };
    auto sig_of = [&](const std::vector<uint8_t>& img, const LPSCamBodySlot& s) {
        return TorsoSignatureYuv::extract_from_yuy2(img.data(), W, H, s);
    };

    LPSCamBodySlot s{};
    const double dt = 1.0 / 60.0;
    // Three gates locked on shirt A at cx = 0.30
    const auto black = uniform(35u, 128u, 128u), white = uniform(200u, 128u, 128u);
    DancerIdentityGateCpp g_jump_b, g_jump_a, g_near_b, g_plain_other, g_plain_same;
    for (int k = 0; k < 5; ++k) {
        body_at(0.30, s);
        g_plain_other.validate(s, sig_of(black, s), dt); g_plain_same.validate(s, sig_of(black, s), dt);
    }
    body_at(0.75, s);
    const bool plain_other = g_plain_other.validate(s, sig_of(white, s), dt);
    const bool plain_same = g_plain_same.validate(s, sig_of(black, s), dt);
    for (int k = 0; k < 5; ++k) {
        body_at(0.30, s);
        const auto sa = sig_of(shirt_a, s);
        g_jump_b.validate(s, sa, dt); g_jump_a.validate(s, sa, dt); g_near_b.validate(s, sa, dt);
    }
    body_at(0.75, s);
    const bool jump_b = g_jump_b.validate(s, sig_of(shirt_b, s), dt);
    const bool jump_a = g_jump_a.validate(s, sig_of(shirt_a, s), dt);
    body_at(0.32, s);
    const bool near_b = g_near_b.validate(s, sig_of(shirt_b, s), dt);
    body_at(0.30, s);
    const double sim_ab = sig_of(shirt_a, s).similarity(sig_of(shirt_b, s));
    const double sim_aa = sig_of(shirt_a, s).similarity(sig_of(shirt_a, s));

    // Full pipeline: dancer in shirt A at 0.30, then one impostor frame in shirt B at 0.75
    SkalitzPipelineCpp pipe;
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    double ts = 5.0;
    for (int k = 0; k < 10; ++k) {
        body_at(0.30, s);
        pipe.process(shirt_a.data(), shirt_a.data(), W, H, ts, s, mask.data(), false);
        ts += dt;
    }
    body_at(0.75, s);
    pipe.process(shirt_b.data(), shirt_b.data(), W, H, ts, s, mask.data(), false);
    const bool impostor_tracked = s.tracked != 0u;
    const double impostor_out_x = 0.5 * (s.landmarks[lm::LEFT_HIP].x + s.landmarks[lm::RIGHT_HIP].x);
    const int streak = pipe.identity().rejected_streak();

    std::printf(
        "{\"jump_b\":%s,\"jump_a\":%s,\"near_b\":%s,\"sim_ab\":%.6f,\"sim_aa\":%.6f,"
        "\"impostor_tracked\":%s,\"impostor_out_x\":%.6f,\"rejected_streak\":%d,\"identity_rejected\":%s,"
        "\"plain_other\":%s,\"plain_same\":%s}\n",
        jump_b ? "true" : "false", jump_a ? "true" : "false", near_b ? "true" : "false", sim_ab, sim_aa,
        impostor_tracked ? "true" : "false", impostor_out_x, streak, pipe.identity_rejected() ? "true" : "false",
        plain_other ? "true" : "false", plain_same ? "true" : "false"
    );
    return 0;
}

/* F8: hidden right arm during a 0.4 s, 3 rad/s body turn, with and without the torso-rotation carry term. */
static int run_turn_carry() {
    auto rotate_y = [](const Vec3& p, double a) {
        return Vec3{ p.x * std::cos(a) + p.z * std::sin(a), p.y, -p.x * std::sin(a) + p.z * std::cos(a) };
    };
    LPSCamBodySlot base{};
    fixture_pose::world_pose(base);
    auto pose = fixture_pose::to_joints(base);
    // Right arm straight out to the side
    pose[lm::RIGHT_ELBOW].pos = { -0.45, 0.50, 0.02 };
    pose[lm::RIGHT_WRIST].pos = { -0.72, 0.50, 0.02 };
    pose[lm::RIGHT_INDEX].pos = { -0.80, 0.50, 0.02 };
    pose[lm::RIGHT_PINKY].pos = { -0.79, 0.49, 0.03 };
    pose[lm::RIGHT_THUMB].pos = { -0.78, 0.52, 0.01 };

    auto run = [&](bool turn) {
        UnifiedSkeletonEstimatorCpp est(0.75);
        est.set_torso_turn_carry(turn);
        const double dt = 1.0 / 60.0;
        std::array<Joint3D, lm::COUNT> out{};
        for (int f = 0; f < 40; ++f) out = est.apply_3d(pose, dt);
        const double omega = 3.0;
        double ang = 0.0;
        for (int f = 0; f < 24; ++f) {
            ang += omega * dt;
            auto m = pose;
            for (int j = 0; j < lm::COUNT; ++j) m[j].pos = rotate_y(pose[j].pos, ang);
            for (int j : { lm::RIGHT_ELBOW, lm::RIGHT_WRIST, lm::RIGHT_INDEX, lm::RIGHT_PINKY, lm::RIGHT_THUMB }) {
                m[j].conf = 0.05f;   // hidden: the network still reports the arm, with almost no confidence
            }
            out = est.apply_3d(m, dt);
        }
        return (out[lm::RIGHT_WRIST].pos - rotate_y(pose[lm::RIGHT_WRIST].pos, ang)).norm();
    };
    const double err_turn = run(true);
    const double err_linear = run(false);
    std::printf("{\"err_turn\":%.6f,\"err_linear\":%.6f}\n", err_turn, err_linear);
    return 0;
}

/* F12: one NaN landmark must not poison the estimator. */
static int run_nan_guard() {
    LPSCamBodySlot base{};
    fixture_pose::world_pose(base);
    const auto pose = fixture_pose::to_joints(base);
    UnifiedSkeletonEstimatorCpp est(0.75);
    const double dt = 1.0 / 60.0;
    bool all_finite = true;
    std::array<Joint3D, lm::COUNT> out{};
    for (int f = 0; f < 40; ++f) {
        auto m = pose;
        if (f == 20) {
            m[lm::RIGHT_WRIST].pos.x = std::numeric_limits<double>::quiet_NaN();
            m[lm::LEFT_KNEE].pos.z = std::numeric_limits<double>::infinity();
        }
        out = est.apply_3d(m, dt);
        for (const auto& j : out) {
            if (!std::isfinite(j.pos.x) || !std::isfinite(j.pos.y) || !std::isfinite(j.pos.z)) all_finite = false;
        }
    }
    const double wrist_err = (out[lm::RIGHT_WRIST].pos - pose[lm::RIGHT_WRIST].pos).norm();
    const double knee_err = (out[lm::LEFT_KNEE].pos - pose[lm::LEFT_KNEE].pos).norm();
    // A NaN as the very first frame must not poison the initial state either
    UnifiedSkeletonEstimatorCpp est2(0.75);
    auto first = pose;
    first[lm::NOSE].pos.y = std::numeric_limits<double>::quiet_NaN();
    auto o2 = est2.apply_3d(first, dt);
    for (int f = 0; f < 5; ++f) o2 = est2.apply_3d(pose, dt);
    bool first_finite = true;
    for (const auto& j : o2) {
        if (!std::isfinite(j.pos.x) || !std::isfinite(j.pos.y) || !std::isfinite(j.pos.z)) first_finite = false;
    }
    std::printf("{\"all_finite\":%s,\"wrist_err\":%.6f,\"knee_err\":%.6f,\"first_frame_nan_finite\":%s}\n",
                all_finite ? "true" : "false", wrist_err, knee_err, first_finite ? "true" : "false");
    return 0;
}

/* F13: dt-invariant hidden 2D coast and an isotropic (pixel) jitter deadzone. */
static int run_2d_smoother() {
    auto coast_left = [](int fps) {
        UnifiedSkeletonEstimatorCpp est(0.75);
        std::array<std::array<float, 5>, lm::COUNT> l{};
        for (auto& p : l) p = { 0.0f, 0.0f, 0.0f, 0.95f, 0.95f };
        const double dt = 1.0 / fps;
        est.smooth_normalized_2d(l, dt, 1280u, 800u);
        for (int f = 0; f < fps / 2; ++f) {
            for (auto& p : l) p = { 1.0f, 0.0f, 0.0f, 0.05f, 0.95f };
            est.smooth_normalized_2d(l, dt, 1280u, 800u);
        }
        return 1.0 - static_cast<double>(l[0][0]);
    };
    const double left60 = coast_left(60);
    const double left30 = coast_left(30);

    // 2 px step right on joint 0 and 2 px step down on joint 1, at 1280x800
    UnifiedSkeletonEstimatorCpp est(0.75);
    std::array<std::array<float, 5>, lm::COUNT> l{};
    for (auto& p : l) p = { 0.5f, 0.5f, 0.0f, 0.95f, 0.95f };
    const double dt = 1.0 / 60.0;
    est.smooth_normalized_2d(l, dt, 1280u, 800u);
    for (auto& p : l) p = { 0.5f, 0.5f, 0.0f, 0.95f, 0.95f };
    l[0][0] = static_cast<float>(0.5 + 2.0 / 1280.0);
    l[1][1] = static_cast<float>(0.5 + 2.0 / 800.0);
    est.smooth_normalized_2d(l, dt, 1280u, 800u);
    const double moved_x_px = (static_cast<double>(l[0][0]) - 0.5) * 1280.0;
    const double moved_y_px = (static_cast<double>(l[1][1]) - 0.5) * 800.0;
    std::printf("{\"coast_left_60\":%.6f,\"coast_left_30\":%.6f,\"moved_x_px\":%.6f,\"moved_y_px\":%.6f}\n",
                left60, left30, moved_x_px, moved_y_px);
    return 0;
}

/* F10: pinky/thumb/heel follow the held wrist/ankle; per-finger nominal length keeps the default limits. */
static int run_derived_joints() {
    LPSCamBodySlot base{};
    fixture_pose::world_pose(base);
    const auto pose = fixture_pose::to_joints(base);
    UnifiedSkeletonEstimatorCpp est(0.75);
    const double dt = 1.0 / 60.0;
    std::array<Joint3D, lm::COUNT> out{};
    double max_pinky_err = 0.0, max_heel_err = 0.0;
    for (int f = 0; f < 60; ++f) {
        auto m = pose;
        const double jit = (f % 2 == 0) ? 0.012 : -0.012;   // depth tremor on the hand and on the heel only
        m[lm::LEFT_PINKY].pos.z += jit;
        m[lm::LEFT_THUMB].pos.z -= jit;
        m[lm::LEFT_HEEL].pos.z += jit;
        out = est.apply_3d(m, dt);
        if (f >= 30) {
            const Vec3 want_p = pose[lm::LEFT_PINKY].pos - pose[lm::LEFT_WRIST].pos;
            const Vec3 got_p = out[lm::LEFT_PINKY].pos - out[lm::LEFT_WRIST].pos;
            max_pinky_err = (std::max)(max_pinky_err, (got_p - want_p).norm());
            const Vec3 want_h = pose[lm::LEFT_HEEL].pos - pose[lm::LEFT_ANKLE].pos;
            const Vec3 got_h = out[lm::LEFT_HEEL].pos - out[lm::LEFT_ANKLE].pos;
            max_heel_err = (std::max)(max_heel_err, (got_h - want_h).norm());
        }
    }
    HandAnchorFilterCpp ha(0.12);
    const Joint3D el{ { 0.0, 0.0, 0.0 }, 0.95f };
    const Joint3D wr{ { 0.30, 0.0, 0.0 }, 0.95f };
    const Joint3D pinky{ { 0.35, 0.0, 0.0 }, 0.95f };    // 5 cm: inside the default pinky limits, not the learned
    const Joint3D r = ha.guard_hand_triplet(el, wr, pinky, -1.0, HandAnchorFilterCpp::kPinkyLengthM);
    std::printf("{\"max_pinky_offset_err\":%.6f,\"max_heel_offset_err\":%.6f,\"pinky_short\":[%.6f,%.6f,%.6f,%.6f]}\n",
                max_pinky_err, max_heel_err, r.pos.x, r.pos.y, r.pos.z, r.conf);
    return 0;
}

// MultiBodyTracker energy shaping: identity by default, applied to every slot's pipeline, kept across reset().
static int run_tracker_energy_shaping() {
    namespace mbt = lpscam::mbt;
    mbt::MultiBodyTracker tr(4);
    bool default_identity = true;
    for (int s = 0; s < mbt::kMaxBodies; ++s) {
        const auto& p = *tr.track(s).pipeline;
        default_identity = default_identity && p.energy_scale() == 1.0 && p.energy_z_scale() == 1.0 &&
                           p.energy_deadzone_rad() == 0.0 && p.energy_fast_keep() == 0.4;
    }
    tr.set_energy_shaping(0.5, 1.0, 0.0, 0.0);
    tr.reset();
    bool all_shaped = true;
    for (int s = 0; s < mbt::kMaxBodies; ++s) {
        auto& p = *tr.track(s).pipeline;
        p.reset();
        all_shaped = all_shaped && p.energy_scale() == 0.5 && p.energy_z_scale() == 1.0 &&
                     p.energy_deadzone_rad() == 0.0 && p.energy_fast_keep() == 0.0;
    }
    std::printf("{\"default_identity\":%s,\"all_shaped_after_reset\":%s}\n", default_identity ? "true" : "false",
                all_shaped ? "true" : "false");
    return 0;
}

/* F4: a clearly seen hyper-flexed arm is left alone; the same arm hidden is opened to ~150 deg. */
static int run_arm_limit_visibility() {
    LPSCamBodySlot base{};
    fixture_pose::world_pose(base);
    auto pose = fixture_pose::to_joints(base);
    // Left arm folded to ~170 deg: wrist back up next to the shoulder
    pose[lm::LEFT_ELBOW].pos = { 0.20, 0.22, -0.05 };
    pose[lm::LEFT_WRIST].pos = { 0.215, 0.47, -0.08 };
    pose[lm::LEFT_INDEX].pos = { 0.22, 0.55, -0.09 };
    pose[lm::LEFT_PINKY].pos = { 0.24, 0.54, -0.09 };
    pose[lm::LEFT_THUMB].pos = { 0.20, 0.54, -0.10 };
    auto elbow_cos = [](const std::array<Joint3D, lm::COUNT>& j) {
        Vec3 a, b;
        if (!try_unit(j[lm::LEFT_ELBOW].pos - j[lm::LEFT_SHOULDER].pos, a) ||
            !try_unit(j[lm::LEFT_WRIST].pos - j[lm::LEFT_ELBOW].pos, b)) return 0.0;
        return dot(a, b);
    };
    auto run = [&](float conf) {
        UnifiedSkeletonEstimatorCpp est(0.75);
        auto m = pose;
        for (int j : { lm::LEFT_ELBOW, lm::LEFT_WRIST, lm::LEFT_INDEX, lm::LEFT_PINKY, lm::LEFT_THUMB }) m[j].conf = conf;
        std::array<Joint3D, lm::COUNT> out{};
        for (int f = 0; f < 60; ++f) out = est.apply_3d(m, 1.0 / 60.0);
        const double hand_err = ((out[lm::LEFT_INDEX].pos - out[lm::LEFT_WRIST].pos) -
                                 (pose[lm::LEFT_INDEX].pos - pose[lm::LEFT_WRIST].pos)).norm();
        return std::array<double, 2>{ elbow_cos(out), hand_err };
    };
    const auto vis = run(0.95f);
    const auto hid = run(0.05f);
    std::printf("{\"input_cos\":%.6f,\"visible_cos\":%.6f,\"hidden_cos\":%.6f,\"hidden_hand_offset_err\":%.6f}\n",
                elbow_cos(pose), vis[0], hid[0], hid[1]);
    return 0;
}

/*
 * Published confidence hold through the whole SkalitzPipelineCpp (synthetic video: no stereo, no identity gate).
 * Phases (60 FPS): 0-59 all joints 0.95 with the left arm swinging; 60-65 left wrist raw 0.35 (100 ms dip);
 * 66-89 back to 0.95; 90-99 left wrist raw 0.02 (lost); 100-129 back to 0.95; 130-189 left wrist raw 0.25
 * (sustained low, 1 s); 190-219 back to 0.95; 220-279 no detection at all (coast, then loss).
 * Output per frame: published left wrist and left shoulder confidence and the slot's tracked flag.
 */
static int run_confidence_hold_pipeline() {
    SkalitzPipelineCpp pipe;
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    const double dt = 1.0 / 60.0;
    double t_s = 5.0;
    std::vector<double> wrist, shoulder, ankle;
    std::vector<int> tracked;
    for (int f = 0; f < 280; ++f) {
        LPSCamBodySlot slot{};
        fixture_pose::world_pose(slot);
        const double swing = 0.20 * std::sin(f * 0.35);   // fast left-arm swing (~3.3 Hz)
        slot.world_landmarks[lm::LEFT_WRIST].x += static_cast<float>(swing);
        slot.world_landmarks[lm::LEFT_WRIST].y += static_cast<float>(0.5 * swing);
        for (int i = 0; i < lm::COUNT; ++i) {
            const auto& w = slot.world_landmarks[i];
            slot.landmarks[i] = { 0.5f + 0.5f * w.x, 0.5f - 0.45f * w.y, 0.0f, 0.95f, 0.95f };
        }
        float wv = 0.95f;
        if (f >= 60 && f < 66) wv = 0.35f;
        else if (f >= 90 && f < 100) wv = 0.02f;
        else if (f >= 130 && f < 190) wv = 0.25f;
        slot.landmarks[lm::LEFT_WRIST].visibility = wv;
        if (f >= 150) slot.landmarks[lm::LEFT_ANKLE].visibility = 0.2f;   // barely seen until the body is lost
        slot.tracked = (f < 220) ? 1u : 0u;
        slot.presence_score = 0.95f;
        slot.depth_m = 2.2f;
        pipe.process(nullptr, nullptr, 640u, 480u, t_s, slot, mask.data(), true);
        t_s += dt;
        wrist.push_back(slot.tracked ? slot.landmarks[lm::LEFT_WRIST].visibility : 0.0);
        shoulder.push_back(slot.tracked ? slot.landmarks[lm::LEFT_SHOULDER].visibility : 0.0);
        ankle.push_back(slot.tracked ? slot.landmarks[lm::LEFT_ANKLE].visibility : 0.0);
        tracked.push_back(static_cast<int>(slot.tracked));
    }
    std::printf("{\"ankle\":");
    feed::print_doubles(ankle.data(), static_cast<int>(ankle.size()));
    std::printf(",\"wrist\":");
    feed::print_doubles(wrist.data(), static_cast<int>(wrist.size()));
    std::printf(",\"shoulder\":");
    feed::print_doubles(shoulder.data(), static_cast<int>(shoulder.size()));
    std::printf(",\"tracked\":[");
    for (size_t i = 0; i < tracked.size(); ++i) std::printf(i ? ",%d" : "%d", tracked[i]);
    std::printf("]}\n");
    return 0;
}

static int run_ssd_anchors() {
    const auto anchors = lpscam::detector::generate_ssd_anchors();
    std::printf("{\"count\":%zu,\"anchors\":[", anchors.size());
    for (size_t i = 0; i < anchors.size(); ++i) {
        const auto& a = anchors[i];
        std::printf(i ? ",[%.9g,%.9g,%.9g,%.9g]" : "[%.9g,%.9g,%.9g,%.9g]", a.x_center, a.y_center, a.w, a.h);
    }
    std::printf("]}\n");
    return 0;
}

#include "parity/arm_guards_feed.hpp"
#include "parity/body_model_feed.hpp"
#include "parity/calibration_feed.hpp"
#include "parity/root_tracker_feed.hpp"
#include "parity/turned_crop_feed.hpp"
#include "parity/wrist_flow_feed.hpp"
#include "parity/persistence_feed.hpp"
#include "parity/pipeline_feed.hpp"
#include "parity/pipeline_checks.hpp"
#include "parity/sensor_clock_feed.hpp"
#include "parity/body_pacer_feed.hpp"
#include "parity/quality_governor_feed.hpp"
#include "parity/players_feed.hpp"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: skalitz_parity_cli --test-hand-anchor|--test-energy|--test-stereo|--test-stereo-swapped|"
            "--test-imm|--test-coasting|--test-pipeline-stereo-arm|--test-identity-texture|--test-turn-carry|"
            "--test-nan|--test-2d-smoother|--test-derived|--test-arm-limit-visibility|--test-confidence-hold|--feed-confidence-hold|--test-tracker-energy-shaping|"
            "--feed-limb-fusion|--feed-energy|--feed-limb-scaler|--feed-limb-scaler-fk|--feed-adaptive-scale|"
            "--feed-noise|--feed-arm-limit|"
            "--feed-torso-frame|--feed-identity|--test-ssd-anchors|--feed-detector-decode|"
            "--feed-plausibility|--feed-dup-release|--feed-mask-compose|--feed-assign|--feed-fallback|--feed-solo-detector|--feed-tracker-raw-confidence|"
            "--feed-arm_guards|--feed-body_model|--feed-calibration|--feed-root_tracker|--feed-wrist_flow|--feed-persistence|--feed-pipeline|--test-pipeline-live|--feed-sensor-clock\n");
        return 1;
    }
    std::string mode(argv[1]);
    if (mode == "--test-hand-anchor") return run_hand_anchor_parity();
    if (mode == "--test-energy")      return run_energy_parity();
    if (mode == "--test-stereo")      return run_stereo_parity();
    if (mode == "--test-stereo-swapped") return run_stereo_swapped_parity();
    if (mode == "--test-stereo-cloth") return run_stereo_cloth();
    if (mode == "--test-imm")         return run_imm_parity();
    if (mode == "--test-coasting")    return run_coasting_and_mask_parity();
    if (mode == "--test-pipeline-stereo-arm") return run_pipeline_stereo_arm();
    if (mode == "--test-identity-texture")    return run_identity_texture();
    if (mode == "--test-turn-carry")          return run_turn_carry();
    if (mode == "--test-nan")                 return run_nan_guard();
    if (mode == "--test-2d-smoother")         return run_2d_smoother();
    if (mode == "--test-derived")             return run_derived_joints();
    if (mode == "--test-arm-limit-visibility") return run_arm_limit_visibility();
    if (mode == "--test-confidence-hold") return run_confidence_hold_pipeline();
    if (mode == "--feed-confidence-hold") return feed::confidence_hold();
    if (mode == "--feed-limb-fusion")  return feed::limb_fusion();
    if (mode == "--feed-energy")       return feed::energy();
    if (mode == "--feed-limb-scaler")  return feed::limb_scaler();
    if (mode == "--feed-limb-scaler-fk") return feed::limb_scaler(true);
    if (mode == "--feed-adaptive-scale") return feed::adaptive_scale();
    if (mode == "--test-tracker-energy-shaping") return run_tracker_energy_shaping();
    if (mode == "--feed-noise")        return feed::noise();
    if (mode == "--feed-arm-limit")    return feed::arm_limit();
    if (mode == "--feed-torso-frame")  return feed::torso_frame();
    if (mode == "--feed-identity")     return feed::identity();
    if (mode == "--test-ssd-anchors")  return run_ssd_anchors();
    if (mode == "--feed-detector-decode") return feed::detector_decode();
    if (mode == "--feed-plausibility") return feed::plausibility();
    if (mode == "--feed-dup-release")  return feed::dup_release();
    if (mode == "--feed-mask-compose") return feed::mask_compose();
    if (mode == "--feed-assign")       return feed::assign_scenario();
    if (mode == "--feed-fallback")     return feed::fallback_regression(false);
    if (mode == "--feed-solo-detector") return feed::fallback_regression(true);
    if (mode == "--feed-empty-room")   return feed::empty_room();
    if (mode == "--feed-tracker-raw-confidence") return feed::tracker_raw_confidence();
    if (mode == "--feed-arm_guards") return feed_arm_guards();
    if (mode == "--feed-body_model") return feed_body_model();
    if (mode == "--feed-calibration") return feed_calibration();
    if (mode == "--feed-root_tracker") return feed_root_tracker();
    if (mode == "--feed-wrist_flow") return feed_wrist_flow();
    if (mode == "--feed-persistence") return feed_persistence();
    if (mode == "--feed-pipeline") return feed_pipeline();
    if (mode == "--feed-sensor-clock") return feed_sensor_clock();
    if (mode == "--feed-body-pacer") return feed_body_pacer();
    if (mode == "--feed-quality-governor") return feed_quality_governor();
    if (mode == "--test-quality-levels") return feed::quality_levels();
    if (mode == "--test-return-places") return feed::return_places();
    if (mode == "--test-background-detector") return feed::background_detector();
    if (mode == "--test-player-gate") return players_feed::run_player_gate();
    if (mode == "--test-shared-runs") return players_feed::run_shared_runs();
    if (mode == "--test-hide-bodies") return players_feed::run_hide_bodies();
    if (mode == "--test-waiting-match") return players_feed::run_waiting_match();
    if (mode == "--test-turned-crop") return run_turned_crop();
    if (mode == "--test-pipeline-live") return pipeline_checks::run();
    return 2;
}
