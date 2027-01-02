/*
 * Parity feed of the persistence layer (`--feed-persistence`), test harness only: coasting (person_lock.hpp), identity
 * memory and association (person_lock.hpp), silhouette builder (silhouette_mask.hpp), pose NMS / segmentation
 * check and the tracker that ties them together (tracking/multi_body_tracker.hpp). See tests/test_port_persistence.py.
 *
 * Input: a mode number, then that mode's numbers (documented on each function). A number >= 1e307 stands for NaN.
 * Output: one JSON object.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "../../tracking/multi_body_tracker.hpp"

namespace persistence_feed {

using namespace skalitz;
namespace mbt = lpscam::mbt;

struct Input {
    std::vector<double> v;
    size_t i = 0;
    double next() { return i < v.size() ? v[i++] : 0.0; }
    float f() { return static_cast<float>(next()); }
    int n() { return static_cast<int>(std::lround(next())); }
    bool b() { return next() > 0.5; }
};

inline void num(double d, bool first) {
    if (std::isfinite(d)) std::printf(first ? "%.12g" : ",%.12g", d);
    else std::printf(first ? "null" : ",null");
}

/*
 * 1: w h n, then per frame: valid dt crowded; if valid: centre xyz, 33 x (wx wy wz x y vis), box x0 y0 x1 y1 of the mask.
 * Out per frame: ok, p3 = 34 x xyz absolute (33 landmarks + centre), p2 = 33 x (x y), conf, mask = [min index, count].
 */
inline int coasting(Input& in) {
    const uint32_t w = static_cast<uint32_t>(in.n()), h = static_cast<uint32_t>(in.n());
    const int n = in.n();
    auto lock = std::make_unique<InertialCoastingFilterCpp>();
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES);
    std::printf("{\"frames\":[");
    for (int k = 0; k < n; ++k) {
        const bool valid = in.b();
        const double dt = in.next();
        lock->set_crowded(in.b());
        LPSCamBodySlot s{};
        bool ok = true;
        std::fill(mask.begin(), mask.end(), static_cast<uint8_t>(0));
        if (valid) {
            s.tracked = 1u;
            s.center_x_m = in.f(); s.center_y_m = in.f(); s.depth_m = in.f();
            for (int j = 0; j < lm::COUNT; ++j) {
                s.world_landmarks[j].x = in.f(); s.world_landmarks[j].y = in.f(); s.world_landmarks[j].z = in.f();
                s.landmarks[j].x = in.f(); s.landmarks[j].y = in.f(); s.landmarks[j].visibility = in.f();
            }
            const int x0 = in.n(), y0 = in.n(), x1 = in.n(), y1 = in.n();
            for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) mask[static_cast<size_t>(y) * LPSCAM_MASK_WIDTH + x] = 1u;
            lock->record_valid(s, mask.data(), nullptr, w, h, dt);
        } else {
            ok = lock->coast(dt, s, mask.data());
        }
        std::printf("%s{\"ok\":%s,\"p3\":[", k ? "," : "", ok ? "true" : "false");
        for (int j = 0; j <= lm::COUNT; ++j) {
            const bool c = j == lm::COUNT;
            num(static_cast<double>(s.center_x_m) + (c ? 0.0 : s.world_landmarks[j].x), j == 0);
            num(static_cast<double>(s.center_y_m) + (c ? 0.0 : s.world_landmarks[j].y), false);
            num(static_cast<double>(s.depth_m) + (c ? 0.0 : s.world_landmarks[j].z), false);
        }
        std::printf("],\"p2\":[");
        for (int j = 0; j < lm::COUNT; ++j) { num(s.landmarks[j].x, j == 0); num(s.landmarks[j].y, false); }
        std::printf("],\"conf\":[");
        for (int j = 0; j < lm::COUNT; ++j) num(s.landmarks[j].visibility, j == 0);
        int first = -1, count = 0;
        for (size_t p = 0; p < mask.size(); ++p) {
            if (!mask[p]) continue;
            if (first < 0) first = static_cast<int>(p);
            ++count;
        }
        std::printf("],\"mask\":[%d,%d]}", first, count);
    }
    std::printf("]}\n");
    return 0;
}

/*
 * 2: n_sigs, then per signature: has_torso has_lower 128 8 72 8 values, height contrast; then n frames of:
 * reset_mask missing_mask dt now n_dets, per det: ok cx cy sh_w x0 y0 x1 y1 sig_index. Out per frame: det per slot,
 * crowded flags, was_crowded, swaps, and 4 x [enrolled active cx cy vx vy sh_w clean anchor~sig0 live~sig0].
 */
inline int association(Input& in) {
    std::vector<AppearanceSignatureCpp> sigs(static_cast<size_t>(in.n()));
    for (auto& s : sigs) {
        s.has_torso = in.b(); s.has_lower = in.b();
        for (auto& v : s.torso_hs) v = in.f();
        for (auto& v : s.torso_v) v = in.f();
        for (auto& v : s.lower_hs) v = in.f();
        for (auto& v : s.lower_v) v = in.f();
        s.body_height = in.next(); s.contrast_ratio = in.next();
    }
    MultiPlayerAssociatorCpp assoc;
    std::array<IdentityProfileCpp, 4> prof{};
    const int n = in.n();
    std::printf("{\"frames\":[");
    for (int k = 0; k < n; ++k) {
        const int reset = in.n(), missing = in.n();
        for (int s = 0; s < 4; ++s) {
            if ((reset >> s) & 1) prof[static_cast<size_t>(s)].reset();
            if ((missing >> s) & 1) prof[static_cast<size_t>(s)].mark_missing();
        }
        const double dt = in.next(), now = in.next();
        const int nd = in.n();
        std::array<DetectionFeaturesCpp, 6> d{};
        for (int j = 0; j < nd; ++j) {
            auto& f = d[static_cast<size_t>(j)];
            f.ok = in.b();
            f.cx = in.next(); f.cy = in.next(); f.sh_w = in.next();
            for (double& b : f.bbox) b = in.next();
            f.sig = sigs[static_cast<size_t>(in.n())];
            f.sig.sh_w = f.sh_w;
        }
        const auto r = assoc.match(prof, d.data(), nd, dt, now);
        std::printf("%s{\"det\":[%d,%d,%d,%d],\"crowded\":[%d,%d,%d,%d],\"was\":%d,\"swaps\":[", k ? "," : "", r.det[0], r.det[1],
                    r.det[2], r.det[3], assoc.crowded(0), assoc.crowded(1), assoc.crowded(2), assoc.crowded(3), assoc.was_crowded());
        for (int q = 0; q < r.n_swaps; ++q) std::printf(q ? ",[%d,%d]" : "[%d,%d]", r.swaps[static_cast<size_t>(q)].first, r.swaps[static_cast<size_t>(q)].second);
        std::printf("],\"prof\":[");
        for (int s = 0; s < 4; ++s) {
            const auto& p = prof[static_cast<size_t>(s)];
            std::printf("%s[%d,%d", s ? "," : "", p.enrolled, p.active);
            for (double v : { p.cx, p.cy, p.vx, p.vy, p.sh_w }) num(v, false);
            std::printf(",%d", p.clean_frames);
            num(signature_similarity(p.anchor, sigs[0]), false);
            num(signature_similarity(p.live, sigs[0]), false);
            std::printf("]");
        }
        std::printf("]}");
    }
    std::printf("]}\n");
    return 0;
}

/*
 * 3: n frames of: reset crowded my_cx n_others others.. n_lit, then n_lit x (cell probability) (other cells 0). The mask goes
 * through SilhouetteMaskRefinerCpp with a slot without visible landmarks (no fallback drawing), as in the pipeline.
 * Out per frame: built, blocky (mask is made of 4x4 blocks), cells = lit cells; ema of the last frame.
 */
inline int silhouette(Input& in) {
    auto builder = std::make_unique<SilhouetteMaskBuilderCpp>();
    auto refiner = std::make_unique<SilhouetteMaskRefinerCpp>();
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES);
    LPSCamBodySlot slot{};
    slot.tracked = 1u;
    const int n = in.n();
    std::printf("{\"frames\":[");
    for (int k = 0; k < n; ++k) {
        if (in.b()) builder->reset();
        const bool crowded = in.b();
        const double my = in.next();
        std::vector<double> others(static_cast<size_t>(in.n()));
        for (double& o : others) o = in.next();
        std::vector<float> grid(SilhouetteGrid::kN, 0.0f);
        const int lit = in.n();
        for (int q = 0; q < lit; ++q) { const int c = in.n(); grid[static_cast<size_t>(c)] = in.f(); }
        const bool ok = builder->build(grid.data(), my, others.data(), static_cast<int>(others.size()), crowded, mask.data());
        refiner->refine(slot, mask.data(), 2u);
        bool blocky = true;
        std::string cells;
        for (int c = 0; c < SilhouetteGrid::kN; ++c) {
            const int cx = c % SilhouetteGrid::kW, cy = c / SilhouetteGrid::kW;
            int count = 0;
            for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) count += mask[static_cast<size_t>(cy * 4 + y) * LPSCAM_MASK_WIDTH + static_cast<size_t>(cx * 4 + x)] == 2u;
            blocky = blocky && (count == 0 || count == 16);
            if (count) cells += (cells.empty() ? "" : ",") + std::to_string(c);
        }
        std::printf("%s{\"built\":%s,\"blocky\":%s,\"cells\":[%s]}", k ? "," : "", ok ? "true" : "false", blocky ? "true" : "false", cells.c_str());
    }
    std::printf("],\"ema\":[");
    for (size_t i = 0; i < builder->ema().size(); ++i) num(builder->ema()[i], i == 0);
    std::printf("]}\n");
    return 0;
}

/* 4: side src_w src_h roi_x0 roi_y0 roi_side, side x side probabilities. Out: grid (80x60), binary lit count. */
inline int crop_grid(Input& in) {
    const int side = in.n();
    const uint32_t w = static_cast<uint32_t>(in.n()), h = static_cast<uint32_t>(in.n());
    const float x0 = in.f(), y0 = in.f(), rs = in.f();
    std::vector<float> crop(static_cast<size_t>(side) * side), grid(SilhouetteGrid::kN);
    for (float& v : crop) v = in.f();
    std::vector<uint8_t> bin(LPSCAM_MASK_BYTES);
    crop_probability_to_grid(crop.data(), side, w, h, x0, y0, rs, grid.data(), bin.data());
    int lit = 0;
    for (uint8_t b : bin) lit += b;
    std::printf("{\"lit\":%d,\"grid\":[", lit);
    for (size_t i = 0; i < grid.size(); ++i) num(grid[i], i == 0);
    std::printf("]}\n");
    return 0;
}

inline void read_pose(Input& in, LPSCamBodySlot& s) {
    s.tracked = 1u;
    for (auto& l : s.landmarks) { l.x = in.f(); l.y = in.f(); l.visibility = in.f(); l.presence = in.f(); }
}

/* 5: w h, h x w x 2 YUY2 bytes, n, then n poses (33 x x y vis pres). Out per pose: the features and histograms. */
inline int signature(Input& in) {
    const uint32_t w = static_cast<uint32_t>(in.n()), h = static_cast<uint32_t>(in.n());
    std::vector<uint8_t> yuy2(static_cast<size_t>(w) * h * 2u);
    for (auto& b : yuy2) b = static_cast<uint8_t>(in.n());
    const int n = in.n();
    std::printf("{\"poses\":[");
    for (int k = 0; k < n; ++k) {
        LPSCamBodySlot s{};
        read_pose(in, s);
        const auto f = DetectionFeaturesCpp::extract(s, yuy2.data(), w, h);
        std::printf("%s{\"ok\":%s,\"has\":[%d,%d],\"v\":[", k ? "," : "", f.ok ? "true" : "false", f.sig.has_torso, f.sig.has_lower);
        bool first = true;
        for (double v : { f.cx, f.cy, f.sh_w, f.bbox[0], f.bbox[1], f.bbox[2], f.bbox[3], f.sig.torso_aspect, f.sig.body_height, f.sig.contrast_ratio }) { num(v, first); first = false; }
        for (float v : f.sig.torso_hs) num(v, false);
        for (float v : f.sig.torso_v) num(v, false);
        for (float v : f.sig.lower_hs) num(v, false);
        for (float v : f.sig.lower_v) num(v, false);
        std::printf("]}");
    }
    std::printf("]}\n");
    return 0;
}

/* 6: n, then n x (extra, pose a, pose b). Out: b is a duplicate of a. */
inline int pose_nms(Input& in) {
    const int n = in.n();
    std::printf("{\"dup\":[");
    for (int k = 0; k < n; ++k) {
        const bool extra = in.b();
        LPSCamBodySlot a{}, b{};
        read_pose(in, a);
        read_pose(in, b);
        std::printf("%s%s", k ? "," : "", mbt::is_duplicate_pose(b, a, extra) ? "true" : "false");
    }
    std::printf("]}\n");
    return 0;
}

/* 7: 80x60 probabilities, n, then n poses. Out: [mean, coverage, human] and the folded confidences of each pose. */
inline int segmentation(Input& in) {
    std::vector<float> prob(SilhouetteGrid::kN);
    for (float& p : prob) p = in.f();
    const int n = in.n();
    std::printf("{\"poses\":[");
    for (int k = 0; k < n; ++k) {
        LPSCamBodySlot s{};
        read_pose(in, s);
        double mean = 0.0, cov = 0.0;
        const bool ok = mbt::torso_segmentation_human(s, prob.data(), SilhouetteGrid::kW, SilhouetteGrid::kH, &mean, &cov);
        mbt::fold_presence(s);
        std::printf("%s{\"seg\":[%.12g,%.12g,%d],\"conf\":[", k ? "," : "", mean, cov, ok);
        for (int j = 0; j < lm::COUNT; ++j) num(s.landmarks[j].visibility, j == 0);
        std::printf("]}");
    }
    std::printf("]}\n");
    return 0;
}

/*
 * Scripted people for the tracker: the detector sees everyone visible, the landmark model returns the person nearest
 * the crop centre. Every person has a shirt / trousers colour, a pose quality and a 80x60 probability blob.
 */
class PeopleBackend final : public mbt::BodyInferenceBackend {
public:
    struct Person {
        bool visible = false;
        float cx = 0.5f;
        uint8_t shirt_u = 128, shirt_v = 128, pants_y = 60;
        float shoulder_vis = 0.95f;    // 0.30: fails the empty-room gate, passes the tracking gate; 0.10: fails both
        float wrist_presence = 0.95f;
    };
    std::array<Person, 2> people{};
    static constexpr float kScale = 0.6f;

    bool detector_available() const override { return true; }
    const float* mask_probability() const override { return grid_.data(); }

    int detect(const mbt::FrameView& f, lpscam::PersonDetection* out, int max_out, float& ms) override {
        ms = 0.5f;
        int k = 0;
        for (const auto& p : people) {
            if (!p.visible || k >= max_out) continue;
            lpscam::PersonDetection d{};
            d.score = 0.9f;
            d.xmin = p.cx - 0.03f; d.xmax = p.cx + 0.03f; d.ymin = y(0.15f); d.ymax = y(0.25f);
            d.kp[0][0] = p.cx; d.kp[0][1] = y(0.56f);
            d.kp[1][0] = p.cx; d.kp[1][1] = y(0.18f);
            lpscam::detector::detection_roi(d, static_cast<int>(f.width), static_cast<int>(f.height));
            out[k++] = d;
        }
        return k;
    }

    bool infer_roi(const mbt::FrameView& f, lpscam::TrackRoiState& roi, const float* seed, LPSCamBodySlot& s, uint8_t* mask,
                   float& ms) override {
        ms = 1.0f;
        const float fw = static_cast<float>(f.width), fh = static_cast<float>(f.height);
        lpscam::RoiSquare r{ fw * 0.5f, fh * 0.5f, (std::max)(fw, fh) };
        if (seed) { r = { seed[0], seed[1], seed[2] }; roi.prev_tracked = false; }
        else if (roi.prev_tracked) r = lpscam::roi_from_bbox(roi.prev_bbox, fw, fh);
        const Person* best = nullptr;
        for (const auto& p : people) {
            const float d = std::fabs(p.cx * fw - r.cx);
            if (p.visible && d <= r.side * 0.5f && (!best || d < std::fabs(best->cx * fw - r.cx))) best = &p;
        }
        std::memset(&s, 0, sizeof(s));
        std::memset(mask, 0, LPSCAM_MASK_BYTES);
        grid_.fill(0.0f);
        if (!best) { roi.prev_tracked = false; return true; }
        fill(*best, s);
        for (int k = 0; k < 4; ++k) roi.prev_bbox[k] = roi.prev_tracked ? roi.prev_bbox[k] * 0.65f + s.bbox[k] * 0.35f : s.bbox[k];
        roi.prev_tracked = true;
        return true;
    }

    /* Flat-coloured people on grey. */
    void render(std::vector<uint8_t>& yuy2, uint32_t w, uint32_t h) const {
        for (size_t i = 0; i + 1 < yuy2.size(); i += 2) { yuy2[i] = 120; yuy2[i + 1] = 128; }
        const auto box = [&](float cx, float half, float y0, float y1, uint8_t Y, uint8_t U, uint8_t V) {
            const int xa = (std::max)(0, static_cast<int>((cx - half) * w)) & ~1, xb = (std::min)(static_cast<int>(w), static_cast<int>((cx + half) * w));
            for (int yy = static_cast<int>(y0 * h); yy < static_cast<int>(y1 * h); ++yy) {
                for (int xx = xa; xx + 1 < xb; xx += 2) {
                    uint8_t* q = yuy2.data() + (static_cast<size_t>(yy) * w + static_cast<size_t>(xx)) * 2u;
                    q[0] = q[2] = Y; q[1] = U; q[3] = V;
                }
            }
        };
        for (const auto& p : people) {
            if (!p.visible) continue;
            box(p.cx, 0.10f * kScale, y(0.28f), y(0.58f), 120, p.shirt_u, p.shirt_v);
            box(p.cx, 0.10f * kScale, y(0.58f), y(0.92f), p.pants_y, 128, 128);
        }
    }

private:
    static float y(float v) { return 0.5f + (v - 0.5f) * kScale; }

    void fill(const Person& p, LPSCamBodySlot& s) {
        s.tracked = 1u;
        s.presence_score = 0.95f;
        s.depth_m = 2.2f;
        const auto set = [&](int i, float x, float yy, float vis = 0.95f, float pres = 0.95f) {
            s.landmarks[i] = { p.cx + (x - 0.5f) * kScale, y(yy), 0.0f, vis, pres };
            s.world_landmarks[i] = { (x - 0.5f) * 1.6f, (0.55f - yy) * 1.6f, 0.0f };
        };
        for (int i = 0; i <= 10; ++i) set(i, 0.50f, 0.20f);
        set(11, 0.42f, 0.34f, p.shoulder_vis); set(12, 0.58f, 0.34f, p.shoulder_vis >= 0.25f ? 0.95f : p.shoulder_vis);
        set(13, 0.35f, 0.46f); set(14, 0.65f, 0.46f);
        set(15, 0.31f, 0.56f, 0.95f, p.wrist_presence); set(16, 0.69f, 0.56f);
        for (int i = 17; i <= 22; i += 2) set(i, 0.30f, 0.58f);
        for (int i = 18; i <= 22; i += 2) set(i, 0.70f, 0.58f);
        set(23, 0.45f, 0.56f); set(24, 0.55f, 0.56f); set(25, 0.44f, 0.74f); set(26, 0.56f, 0.74f);
        set(27, 0.44f, 0.90f); set(28, 0.56f, 0.90f); set(29, 0.43f, 0.92f); set(30, 0.57f, 0.92f);
        set(31, 0.42f, 0.92f); set(32, 0.58f, 0.92f);
        s.bbox[0] = p.cx - 0.20f * kScale; s.bbox[1] = y(0.20f); s.bbox[2] = p.cx + 0.20f * kScale; s.bbox[3] = y(0.92f);
        for (int gy = 0; gy < SilhouetteGrid::kH; ++gy) {
            for (int gx = 0; gx < SilhouetteGrid::kW; ++gx) {
                const float nx = (static_cast<float>(gx) + 0.5f) / SilhouetteGrid::kW, ny = (static_cast<float>(gy) + 0.5f) / SilhouetteGrid::kH;
                if (nx >= s.bbox[0] && nx <= s.bbox[2] && ny >= s.bbox[1] && ny <= s.bbox[3]) grid_[static_cast<size_t>(gy * SilhouetteGrid::kW + gx)] = 0.9f;
            }
        }
    }

    std::array<float, SilhouetteGrid::kN> grid_{};
};

/*
 * 8: phase_limit fps n, then per frame 2 x (visible cx shoulder_vis wrist_presence). Person 0: orange shirt, dark
 * trousers; person 1: blue shirt, light trousers. Out per frame: per tracked slot [slot, body_id, shoulder x, live,
 * left wrist raw confidence, mask pixels], and the running counters [implausible, duplicate_poses, identity_swaps].
 */
inline int tracker(Input& in) {
    PeopleBackend be;
    be.people[0].shirt_u = 60;  be.people[0].shirt_v = 200; be.people[0].pants_y = 40;
    be.people[1].shirt_u = 200; be.people[1].shirt_v = 90;  be.people[1].pants_y = 210;
    auto tr = std::make_unique<mbt::MultiBodyTracker>(in.n());
    const double fps = in.next();
    const int n = in.n();
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u), mask(LPSCAM_MASK_BYTES);
    std::printf("{\"frames\":[");
    for (int k = 0; k < n; ++k) {
        for (auto& p : be.people) { p.visible = in.b(); p.cx = in.f(); p.shoulder_vis = in.f(); p.wrist_presence = in.f(); }
        be.render(frame, W, H);
        mbt::FrameView fv;
        fv.left = fv.right = frame.data();
        fv.width = W; fv.height = H;
        fv.timestamp_s = 10.0 + k / fps;
        fv.synthetic = true;
        mbt::TrackerOutput out;
        tr->process(be, fv, out, mask.data());
        std::printf("%s{\"bodies\":[", k ? "," : "");
        bool first = true;
        for (int s = 0; s < mbt::kMaxBodies; ++s) {
            const auto& b = out.slots[static_cast<size_t>(s)];
            if (!b.tracked) continue;
            int px = 0, right = -1;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] != s + 1) continue;
                ++px;
                right = (std::max)(right, static_cast<int>(i % LPSCAM_MASK_WIDTH));
            }
            const auto& t = tr->track(s);
            std::printf("%s[%d,%u,%.6f,%d,%.6f,%d,%d]", first ? "" : ",", s, b.body_id,
                        0.5 * (static_cast<double>(b.landmarks[lm::LEFT_SHOULDER].x) + b.landmarks[lm::RIGHT_SHOULDER].x), t.live,
                        static_cast<double>(t.slot.landmarks[lm::LEFT_WRIST].visibility), px, right);
            first = false;
        }
        std::printf("],\"n\":[%u,%u,%u]}", tr->stats().implausible, tr->stats().duplicate_poses, tr->stats().identity_swaps);
    }
    std::printf("]}\n");
    return 0;
}

} // namespace persistence_feed

inline int feed_persistence() {
    persistence_feed::Input in;
    for (double d = 0.0; std::scanf("%lf", &d) == 1;) in.v.push_back(d >= 1e307 ? NAN : d);
    switch (in.n()) {
        case 1: return persistence_feed::coasting(in);
        case 2: return persistence_feed::association(in);
        case 3: return persistence_feed::silhouette(in);
        case 4: return persistence_feed::crop_grid(in);
        case 5: return persistence_feed::signature(in);
        case 6: return persistence_feed::pose_nms(in);
        case 7: return persistence_feed::segmentation(in);
        case 8: return persistence_feed::tracker(in);
        default: std::fprintf(stderr, "feed_persistence: unknown mode\n"); return 2;
    }
}
