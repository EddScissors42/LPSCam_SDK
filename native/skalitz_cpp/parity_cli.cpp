/*
 * Skalitz C++20 Engine — Deterministic Numerical Parity CLI (Test Harness Only)
 *
 * Exercises StereoMatcherCpp, LimbDepthFusionCpp, HandAnchorFilterCpp, UnifiedSkeletonEstimatorCpp,
 * ArticulationEnergyMeterCpp, LimbEnergyScalerCpp, RootSwayFilterCpp, DancerIdentityGateCpp,
 * InertialCoastingFilterCpp, SilhouetteMaskRefinerCpp and SkalitzPipelineCpp and emits JSON to stdout
 * for Python-vs-C++ parity verification (`tests/test_skalitz_parity.py`).
 *
 * `--feed-*` modes read their input sequence (whitespace-separated numbers) from stdin, so the test can feed the
 * exact same numbers to the Python reference (`LegacyPSCam_Sensor/skalitz/`) and compare.
 *
 * SPDX-License-Identifier: MIT
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

// Input: n scale z_scale deadzone, then per frame: dt, 33 x (x y z conf)
static int limb_scaler() {
    Reader r{ read_numbers() };
    const int n = r.next_int();
    const double scale = r.next();
    const double z_scale = r.next();
    const double dz = r.next();
    LimbEnergyScalerCpp sc;
    std::printf("{\"frames\":[");
    for (int t = 0; t < n; ++t) {
        const double dt = r.next();
        std::array<Joint3D, lm::COUNT> j{};
        read_pose33(r, j);
        sc.apply_blazepose_33(j, dt, scale, z_scale, dz);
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
    DancerIdentityGateCpp g_jump_b, g_jump_a, g_near_b;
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
        "\"impostor_tracked\":%s,\"impostor_out_x\":%.6f,\"rejected_streak\":%d}\n",
        jump_b ? "true" : "false", jump_a ? "true" : "false", near_b ? "true" : "false", sim_ab, sim_aa,
        impostor_tracked ? "true" : "false", impostor_out_x, streak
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

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
            "Usage: skalitz_parity_cli --test-hand-anchor|--test-energy|--test-stereo|--test-stereo-swapped|"
            "--test-imm|--test-coasting|--test-pipeline-stereo-arm|--test-identity-texture|--test-turn-carry|"
            "--test-nan|--test-2d-smoother|--test-derived|--test-arm-limit-visibility|"
            "--feed-limb-fusion|--feed-energy|--feed-limb-scaler|--feed-noise|--feed-arm-limit|"
            "--feed-torso-frame|--feed-identity\n");
        return 1;
    }
    std::string mode(argv[1]);
    if (mode == "--test-hand-anchor") return run_hand_anchor_parity();
    if (mode == "--test-energy")      return run_energy_parity();
    if (mode == "--test-stereo")      return run_stereo_parity();
    if (mode == "--test-stereo-swapped") return run_stereo_swapped_parity();
    if (mode == "--test-imm")         return run_imm_parity();
    if (mode == "--test-coasting")    return run_coasting_and_mask_parity();
    if (mode == "--test-pipeline-stereo-arm") return run_pipeline_stereo_arm();
    if (mode == "--test-identity-texture")    return run_identity_texture();
    if (mode == "--test-turn-carry")          return run_turn_carry();
    if (mode == "--test-nan")                 return run_nan_guard();
    if (mode == "--test-2d-smoother")         return run_2d_smoother();
    if (mode == "--test-derived")             return run_derived_joints();
    if (mode == "--test-arm-limit-visibility") return run_arm_limit_visibility();
    if (mode == "--feed-limb-fusion")  return feed::limb_fusion();
    if (mode == "--feed-energy")       return feed::energy();
    if (mode == "--feed-limb-scaler")  return feed::limb_scaler();
    if (mode == "--feed-noise")        return feed::noise();
    if (mode == "--feed-arm-limit")    return feed::arm_limit();
    if (mode == "--feed-torso-frame")  return feed::torso_frame();
    if (mode == "--feed-identity")     return feed::identity();
    return 2;
}
