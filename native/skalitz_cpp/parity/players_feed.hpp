/*
 * Checks for 3 and 4 dancers and for the rule that decides who plays, for tests/test_players.py:
 *   --test-player-gate    gate::PlayerGate (service/player_gate.hpp) on scripted people
 *   --test-shared-runs    MultiBodyTracker with four people and fewer landmark runs than people
 *   --test-hide-bodies    hide_bodies (service/hide_bodies.hpp) on a painted picture
 *   --test-waiting-match  MultiPlayerAssociatorCpp::match with a dancer nobody looked at on this frame
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../../service/hide_bodies.hpp"
#include "../../service/player_gate.hpp"

namespace players_feed {

namespace mbt = lpscam::mbt;
namespace lm = skalitz::lm;

/// Somebody in front of the camera: where, when, and when they dance.
struct Actor {
    double from = 0.0, to = 1e9;              // in view (s)
    double x = 0.5;                           // picture widths
    double depth_m = 2.5;
    double dance_from = 1e9, dance_to = 1e9;
    double walk = 0.0;                        // picture widths per second
    double from2 = 1e9;                       // back in view ...
    int    slot2 = -1;                        // ... in this tracker slot (-1 = the same one)
    double x2 = -1.0;                         // ... and here
    bool   known = false;                     // ... recognised by the tracker
    bool   other = false;                     // not the one who was lost there (TrackerOutput::other_mask)
    bool   legs_only = false;
    double dance_from2 = 1e9;
};

static constexpr double kAspect = 1.6;

static LPSCamBodySlot body(const Actor& a, double x, double t, uint32_t id) {
    LPSCamBodySlot s{};
    s.tracked = 1u;
    s.body_id = id;
    s.depth_m = static_cast<float>(a.depth_m);
    s.depth_source = LPSCAM_DEPTH_STEREO;
    const double unit = 0.16;   // shoulder width in picture heights
    const auto set = [&](int i, double dx, double y) {
        s.landmarks[i] = { static_cast<float>(x + dx * unit / kAspect), static_cast<float>(y), 0.0f, 0.95f, 0.95f };
    };
    for (int i = 0; i < static_cast<int>(LPSCAM_LANDMARK_COUNT); ++i) set(i, 0.0, 0.5);
    for (int i = 0; i <= 10; ++i) set(i, 0.0, 0.22);
    const bool dances = (t >= a.dance_from && t < a.dance_to) || t >= a.dance_from2;
    const double swing = dances ? std::sin(2.0 * 3.14159265 * 0.9 * t) : 0.0;
    const double arms = a.legs_only ? 0.0 : swing, legs = a.legs_only ? swing : 0.3 * swing;
    set(lm::LEFT_SHOULDER, -0.5, 0.35);
    set(lm::RIGHT_SHOULDER, 0.5, 0.35);
    set(lm::LEFT_HIP, -0.3, 0.58);
    set(lm::RIGHT_HIP, 0.3, 0.58);
    set(lm::LEFT_WRIST, -0.9 - 0.3 * arms, 0.52 - 0.9 * unit * arms);
    set(lm::RIGHT_WRIST, 0.9 + 0.3 * arms, 0.52 + 0.9 * unit * arms);
    set(lm::LEFT_ANKLE, -0.3 - 0.9 * legs, 0.90);
    set(lm::RIGHT_ANKLE, 0.3 + 0.9 * legs, 0.90);
    return s;
}

struct Scene {
    const char*        name;
    double             seconds;
    std::vector<Actor> who;      // actor i is in tracker slot i
    double             hole_at = 1e9, hole = 0.0;   // no video for `hole` s; only actor 0 is elsewhere in the dance afterwards
};

/// Prints every change of a scene as [time, actor, player number] (0 = only watches) and who watches at the end.
static void play(const Scene& sc) {
    lpscam::gate::PlayerGate gate;
    std::array<LPSCamBodySlot, mbt::kMaxBodies> raw{};
    std::vector<int> was(sc.who.size(), -1);
    std::array<uint32_t, mbt::kMaxBodies> ids{};
    std::array<int, mbt::kMaxBodies> holder;
    holder.fill(-1);
    uint32_t id = 0u;
    std::string changes;
    uint32_t idle = 0u;
    for (int k = 0; k < static_cast<int>(sc.seconds * 30.0); ++k) {
        const double t = k / 30.0, gone = t >= sc.hole_at ? sc.hole : 0.0;
        mbt::TrackerOutput out;
        std::array<int, mbt::kMaxBodies> here;
        here.fill(-1);
        for (size_t i = 0; i < sc.who.size(); ++i) {
            const Actor& a = sc.who[i];
            const bool again = t >= a.from2;
            if (!(t >= a.from && t < a.to) && !again) continue;
            const size_t s = again && a.slot2 >= 0 ? static_cast<size_t>(a.slot2) : i;
            here[s] = static_cast<int>(i);
            if (holder[s] != here[s]) {
                ids[s] = ++id;
                if (again && a.known) out.returned_mask |= 1u << s;
                if (a.other) out.other_mask |= 1u << s;
            }
            const double x = (again && a.x2 >= 0.0 ? a.x2 : a.x) + a.walk * (t - a.from);
            raw[s] = body(a, x, t + (i == 0 ? gone : 0.0), ids[s]);
            out.raw[s] = &raw[s];
            out.slots[s] = raw[s];
            out.tracked_mask |= 1u << s;
            out.seen_mask |= 1u << s;
        }
        holder = here;
        gate.frame(out, 100.0 + t + gone, kAspect);
        idle |= gate.idle_watchers();
        for (size_t i = 0; i < sc.who.size(); ++i) {
            int place = -1;
            for (int s = 0; s < mbt::kMaxBodies; ++s) {
                if (here[static_cast<size_t>(s)] == static_cast<int>(i)) place = gate.place(s) + 1;
            }
            if (place == was[i]) continue;
            was[i] = place;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%s[%.2f,%d,%d]", changes.empty() ? "" : ",", t, static_cast<int>(i), place);
            changes += buf;
        }
    }
    std::printf("\"%s\":{\"changes\":[%s],\"watchers\":%u,\"idle\":%u}", sc.name, changes.c_str(), gate.watchers(), idle);
}

static Actor actor(double x, double dance_from, double from = 0.0) {
    Actor a;
    a.x = x;
    a.from = from;
    a.dance_from = dance_from;
    return a;
}

static int run_player_gate() {
    std::vector<Scene> scenes;
    scenes.push_back({ "alone", 3.0, { actor(0.5, 1e9) } });
    scenes.push_back({ "sofa", 20.0, { actor(0.4, 0.0), actor(0.8, 1e9) } });
    scenes.push_back({ "joins", 8.0, { actor(0.4, 0.0), actor(0.7, 3.0, 3.0) } });
    scenes.push_back({ "legs", 8.0, { actor(0.4, 0.0), actor(0.7, 3.0, 3.0) } });
    scenes.back().who[1].legs_only = true;
    scenes.push_back({ "sofa_first", 10.0, { actor(0.8, 1e9), actor(0.4, 3.0, 2.0) } });
    scenes.push_back({ "rests", 40.0, { actor(0.3, 0.0), actor(0.6, 0.0) } });
    scenes.back().who[1].dance_to = 10.0;
    scenes.push_back({ "returns", 14.0, { actor(0.3, 0.0), actor(0.6, 0.0) } });
    scenes.back().who[1].to = 10.0; scenes.back().who[1].from2 = 11.5; scenes.back().who[1].slot2 = 2; scenes.back().who[1].x2 = 0.63;
    scenes.push_back({ "stranger", 18.0, { actor(0.3, 0.0), actor(0.6, 0.0), actor(0.9, 0.0, 10.5) } });
    scenes.back().who[0].to = 10.0;
    scenes.push_back({ "recognised", 18.0, { actor(0.3, 0.0), actor(0.6, 0.0) } });
    scenes.back().who[0].to = 10.0; scenes.back().who[0].from2 = 15.0; scenes.back().who[0].x2 = 0.9; scenes.back().who[0].known = true;
    scenes.push_back({ "mirror", 10.0, { actor(0.4, 0.0), actor(0.7, 0.0) } });
    scenes.back().who[1].depth_m = 4.0;
    scenes.push_back({ "walks_by", 6.0, { actor(0.4, 0.0), actor(0.05, 1.0, 1.0) } });
    scenes.back().who[1].walk = 0.22;
    // Both rest in a menu, and one goes on 6 s before the other
    scenes.push_back({ "after_a_break", 45.0, { actor(0.3, 0.0), actor(0.6, 0.0) } });
    for (size_t i = 0; i < 2; ++i) { scenes.back().who[i].dance_to = 10.0; scenes.back().who[i].dance_from2 = i ? 36.0 : 30.0; }
    // 18.5 beats without video: actor 0's arms are up instead of down afterwards, actor 1's are where they were
    scenes.push_back({ "video_hole", 16.0, { actor(0.3, 0.0), actor(0.6, 0.0) }, 10.28, 18.5 / 0.9 });
    // Two rest until they are out, and the second one starts again first
    scenes.push_back({ "both_rest", 42.0, { actor(0.2, 0.0), actor(0.5, 0.0), actor(0.8, 0.0) } });
    for (size_t i = 0; i < 2; ++i) { scenes.back().who[i].dance_to = 10.0; scenes.back().who[i].dance_from2 = i ? 32.0 : 36.0; }
    // The player goes, somebody comes in and only stands there, the player is back
    scenes.push_back({ "given_back", 20.0, { actor(0.4, 0.0), actor(0.8, 1e9, 12.0) } });
    scenes.back().who[0].to = 10.0; scenes.back().who[0].from2 = 14.0; scenes.back().who[0].known = true;
    // Stood beside the player for 5 s before the player was lost
    scenes.push_back({ "beside", 16.0, { actor(0.5, 0.0), actor(0.6, 1e9, 5.0) } });
    scenes.back().who[0].to = 10.0;
    // Walks past in front of the player, who is out of view meanwhile
    scenes.push_back({ "in_front", 16.0, { actor(0.5, 0.0), actor(0.2, 1e9, 8.0) } });
    scenes.back().who[0].to = 10.0; scenes.back().who[0].from2 = 11.2; scenes.back().who[0].known = true;
    scenes.back().who[1].walk = 0.15; scenes.back().who[1].to = 13.0;
    scenes.push_back({ "somebody_else", 16.0, { actor(0.3, 0.0), actor(0.6, 0.0), actor(0.62, 1e9, 10.5) } });
    scenes.back().who[1].to = 10.0; scenes.back().who[2].other = true;
    scenes.push_back({ "starts_late", 8.0, { actor(0.3, 2.0), actor(0.7, 0.0) } });
    scenes.push_back({ "four", 8.0, { actor(0.14, 0.0), actor(0.38, 0.0), actor(0.62, 0.0), actor(0.86, 0.0) } });
    std::printf("{");
    for (size_t i = 0; i < scenes.size(); ++i) {
        if (i) std::printf(",");
        play(scenes[i]);
    }

    // Bodies and silhouette values go to the places: slot 0 watches, slot 2 is player 1, slot 1 is player 2
    lpscam::gate::PlayerGate gate;
    std::array<LPSCamBodySlot, mbt::kMaxBodies> raw{};
    std::vector<uint8_t> mask(LPSCAM_MASK_BYTES, 0u);
    uint32_t players = 0u;
    std::array<LPSCamBodySlot, mbt::kMaxBodies> slots{};
    for (int k = 0; k < 240; ++k) {
        const double t = k / 30.0;
        mbt::TrackerOutput out;
        const Actor who[3] = { actor(0.8, 1e9, 1.0), actor(0.5, 1.0, 1.0), actor(0.2, 0.0) };
        for (size_t s = 0; s < 3; ++s) {
            if (t < who[s].from) continue;
            raw[s] = body(who[s], who[s].x, t, static_cast<uint32_t>(s) + 7u);
            out.raw[s] = &raw[s];
            out.slots[s] = raw[s];
            out.tracked_mask |= 1u << s;
            out.seen_mask |= 1u << s;
            mask[s] = static_cast<uint8_t>(s + 1);
        }
        gate.frame(out, 50.0 + t, kAspect);
        slots = out.slots;
        if (k == 239) players = gate.renumber(slots, mask.data());
    }
    std::printf(",\"renumber\":{\"players\":%u,\"ids\":[%u,%u,%u,%u],\"mask\":[%u,%u,%u,%u]}}\n", players, slots[0].body_id,
                slots[1].body_id, slots[2].body_id, slots[3].body_id, mask[0], mask[1], mask[2], mask[3]);
    return 0;
}

/// The scripted people of parity_cli.cpp; counts who a landmark run found.
class CountingBackend final : public mbt::BodyInferenceBackend {
public:
    feed::ScriptedBackend inner;
    bool detector_available() const override { return true; }
    int detect(const mbt::FrameView& f, lpscam::PersonDetection* out, int max_out, float& ms) override { return inner.detect(f, out, max_out, ms); }
    bool infer_roi(const mbt::FrameView& f, lpscam::TrackRoiState& roi, const float* seed, LPSCamBodySlot& slot, uint8_t* mask, float& ms) override {
        return inner.infer_roi(f, roi, seed, slot, mask, ms);
    }
};

/*
 * Four people who sway, `runs` landmark runs per frame. From frame 150 on: frames with all four, the most and the fewest
 * runs on a frame, runs per body, whether ids stayed in their slots, and the largest distance (picture widths) between a
 * published body and the person. `stalls`: the video stops for 0.45 s and later for 1.5 s.
 */
static void shared_runs_scene(const char* name, const std::array<float, 4>& x, int runs, uint32_t watchers, bool first,
                              bool stalls = false) {
    CountingBackend be;
    for (size_t i = 0; i < 4; ++i) {
        be.inner.people[i] = { true, x[i], 0.95f - 0.02f * static_cast<float>(i), static_cast<uint8_t>(60 + 45 * i), static_cast<uint8_t>(200 - 45 * i) };
    }
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    tracker->set_shared_runs(runs);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    std::array<uint32_t, mbt::kMaxBodies> ids{};
    std::array<int, mbt::kMaxBodies> seen{};
    int all = 0, most = 0, fewest = 99, moved_ids = 0, full_at = -1;
    double off = 0.0;
    constexpr int kFrom = 150, kFrames = 390;
    for (int k = 0; k < kFrames; ++k) {
        std::array<float, 4> at = x;
        for (size_t i = 0; i < 4; ++i) {
            at[i] += 0.02f * std::sin(static_cast<float>(k) * 0.10f + static_cast<float>(i));
            be.inner.people[i].cx = at[i];
        }
        be.inner.render(frame, W, H);
        mbt::FrameView f;
        f.left = frame.data(); f.right = frame.data(); f.width = W; f.height = H;
        f.timestamp_s = 20.0 + k / 30.0;
        if (stalls) f.timestamp_s += (k >= 200 ? 0.45 : 0.0) + (k >= 300 ? 1.5 : 0.0);   // no video, and nobody moved
        f.synthetic = true;
        if (k == kFrom - 30) tracker->set_watchers(watchers, 0u);
        mbt::TrackerOutput out;
        tracker->process(be, f, out, mask.data());
        if (full_at < 0 && out.tracked_mask == 15u) full_at = k;
        if (k < kFrom) {
            for (size_t s = 0; s < ids.size(); ++s) ids[s] = out.slots[s].body_id;
            continue;
        }
        all += out.tracked_mask == 15u ? 1 : 0;
        most = (std::max)(most, out.roi_runs);
        fewest = (std::min)(fewest, out.roi_runs);
        for (size_t s = 0; s < ids.size(); ++s) {
            seen[s] += static_cast<int>((out.seen_mask >> s) & 1u);
            moved_ids += ids[s] != out.slots[s].body_id ? 1 : 0;
            if (!out.slots[s].tracked) continue;
            const double c = 0.5 * (static_cast<double>(out.slots[s].landmarks[11].x) + out.slots[s].landmarks[12].x);
            double d = 1.0;
            for (const float p : at) d = (std::min)(d, std::fabs(c - p));
            off = (std::max)(off, d);
        }
    }
    std::printf("%s\"%s\":{\"frames\":%d,\"all\":%d,\"full_at\":%d,\"most\":%d,\"fewest\":%d,\"seen\":[%d,%d,%d,%d],\"moved_ids\":%d,\"off\":%.4f}",
                first ? "" : ",", name, kFrames - kFrom, all, full_at, most, fewest, seen[0], seen[1], seen[2], seen[3], moved_ids, off);
}

/// Four people tracked, slot 3 watches without moving, and a fifth person comes in: [slot 3's id before, after].
static void idle_makes_room(bool idle) {
    CountingBackend be;
    const float x[5] = { 0.10f, 0.30f, 0.50f, 0.70f, 0.90f };
    for (size_t i = 0; i < 5; ++i) be.inner.people[i] = { i < 4, x[i], 0.9f, static_cast<uint8_t>(60 + 35 * i), static_cast<uint8_t>(200 - 35 * i) };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    tracker->set_places_elsewhere(true);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    std::array<uint32_t, mbt::kMaxBodies> before{}, after{};
    for (int k = 0; k < 360; ++k) {
        if (k == 180) be.inner.people[4].visible = true;
        be.inner.render(frame, W, H);
        mbt::FrameView f;
        f.left = frame.data(); f.right = frame.data(); f.width = W; f.height = H;
        f.timestamp_s = 20.0 + k / 30.0;
        f.synthetic = true;
        if (k >= 170) tracker->set_watchers(k < 240 ? 8u : 0u, idle && k < 240 ? 8u : 0u);
        mbt::TrackerOutput out;
        tracker->process(be, f, out, mask.data());
        for (size_t s = 0; s < before.size(); ++s) (k < 180 ? before : after)[s] = out.slots[s].body_id;
    }
    std::printf(",\"%s\":[[%u,%u,%u,%u],[%u,%u,%u,%u]]", idle ? "idle_watcher" : "busy_watcher", before[0], before[1], before[2], before[3],
                after[0], after[1], after[2], after[3]);
}

/*
 * Three people in different shirts. The second walks behind the first, both crops follow the first, and after 0.5 s the
 * second comes out on the other side: [slot before, slot after, recognised].
 */
static void lost_behind() {
    CountingBackend be;
    const float x[3] = { 0.35f, 0.55f, 0.85f };
    const uint8_t u[3] = { 60, 200, 60 }, v[3] = { 200, 60, 60 };
    for (size_t i = 0; i < 3; ++i) be.inner.people[i] = { true, x[i], 0.95f - 0.02f * static_cast<float>(i), u[i], v[i] };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    tracker->set_places_elsewhere(true);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    int before = -1, after = -1;
    uint32_t returned = 0u;
    for (int k = 0; k < 260; ++k) {
        auto& b = be.inner.people[1];
        if (k >= 120 && k < 150) b.cx = 0.55f - 0.17f * static_cast<float>(k - 119) / 30.0f;
        b.visible = !(k >= 150 && k < 165);
        if (k == 165) b.cx = 0.15f;
        be.inner.render(frame, W, H);
        mbt::FrameView f;
        f.left = frame.data(); f.right = frame.data(); f.width = W; f.height = H;
        f.timestamp_s = 20.0 + k / 30.0;
        f.synthetic = true;
        mbt::TrackerOutput out;
        tracker->process(be, f, out, mask.data());
        if (k >= 150) returned |= out.returned_mask;
        for (int s = 0; s < mbt::kMaxBodies && (k == 110 || k == 259); ++s) {
            const auto& q = out.slots[static_cast<size_t>(s)];
            if (q.tracked && std::fabs(0.5f * (q.landmarks[11].x + q.landmarks[12].x) - b.cx) < 0.05f) (k == 110 ? before : after) = s;
        }
    }
    std::printf(",\"lost_behind\":[%d,%d,%u]", before, after, returned);
}

/*
 * What a dancer's crop shows while that dancer is out of view. Three shirts; B (0.80) never leaves.
 *   behind    A (0.40) is away from 5 to 6.5 s and comes back at 0.20, sideways. Somebody sat down behind A, smaller, at
 *             0.43. Then a stranger stands there sideways (0.60), too narrow to be taken for a person
 *   hidden    C walks behind A and is lost. A gives no pose for 0.5 s just when C comes out there; then both are seen
 *   in_front  C walks past in front of A. When A is seen again a hand away, the crop that follows C shows A for 0.5 s
 * Prints [slot of A before, after], [slot of the other before, after] (-1 = none), the slots taken by somebody
 * recognised and by somebody else (bits), and the bodies at the end.
 */
static void who_is_who(const char* name) {
    const bool behind = !std::strcmp(name, "behind"), in_front = !std::strcmp(name, "in_front");
    CountingBackend be;
    auto& c = be.inner.people[0];   // painted first: A stands before them
    auto& a = be.inner.people[2];
    c = { true, behind ? 0.43f : 0.60f, 0.80f, 60, 60, behind ? 0.6f : 1.0f, 40 };
    if (in_front) c = { false, 0.10f, 0.90f, 90, 200 };
    be.inner.people[1] = { true, 0.80f, 0.90f, 200, 60 };
    a = { true, 0.40f, 0.95f, 60, 200 };
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    tracker->set_places_elsewhere(true);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    std::array<std::array<int, 2>, 2> slot{ { { -1, -1 }, { -1, -1 } } };
    uint32_t returned = 0u, other = 0u;
    int bodies = 0;
    constexpr int kFrames = 330;
    for (int k = 0; k < kFrames; ++k) {
        if (behind) {
            c.visible = k >= 30;
            a.visible = k < 150 || k >= 195;
            if (k == 195) { a.cx = 0.20f; a.wide = 0.4f; }
            be.inner.people[3] = { k >= 225, 0.60f, 0.9f, 128, 200, 1.0f, 200, 0.4f };
        } else if (in_front) {
            c.cx = 0.10f + 0.003f * static_cast<float>(std::clamp(k - 30, 0, 170));
            c.visible = k >= 30 && (k < 134 || k >= 150) && k < 230;
            a.visible = k < 114 || k >= 134;
        } else {
            if (k >= 120 && k < 150) c.cx = 0.60f - 0.17f * static_cast<float>(k - 119) / 30.0f;
            c.visible = k < 150 || k >= 180;
            a.visible = k < 180 || k >= 195;
            if (k >= 180) c.cx = 0.43f + 0.12f * std::clamp(static_cast<float>(k - 190) / 20.0f, 0.0f, 1.0f);
        }
        be.inner.render(frame, W, H);
        mbt::FrameView f;
        f.left = frame.data(); f.right = frame.data(); f.width = W; f.height = H;
        f.timestamp_s = 20.0 + k / 30.0;
        f.synthetic = true;
        mbt::TrackerOutput out;
        tracker->process(be, f, out, mask.data());
        if (k >= 150) { returned |= out.returned_mask; other |= out.other_mask; }
        bodies = std::popcount(out.tracked_mask);
        if (k != 110 && k != kFrames - 1) continue;
        for (int s = 0; s < mbt::kMaxBodies; ++s) {
            const auto& q = out.slots[static_cast<size_t>(s)];
            if (!q.tracked) continue;
            const float x = 0.5f * (q.landmarks[11].x + q.landmarks[12].x);
            if (std::fabs(x - a.cx) < 0.02f) slot[0][k == 110 ? 0 : 1] = s;
            if (std::fabs(x - c.cx) < 0.02f) slot[1][k == 110 ? 0 : 1] = s;
        }
    }
    std::printf(",\"%s\":[[%d,%d],[%d,%d],%u,%u,%d]", name, slot[0][0], slot[0][1], slot[1][0], slot[1][1], returned, other, bodies);
}

/// One person whose first 3 poses are wrong (smaller, on the wall between two people): frames of the next second not seen.
static void first_look() {
    CountingBackend be;
    auto tracker = std::make_unique<mbt::MultiBodyTracker>();
    tracker->set_places_elsewhere(true);
    const uint32_t W = 320, H = 200;
    std::vector<uint8_t> frame(static_cast<size_t>(W) * H * 2u, 0u), mask(LPSCAM_MASK_BYTES, 0u);
    int missed = 0;
    for (int k = 0; k < 33; ++k) {
        be.inner.people[0] = k < 3 ? feed::ScriptedBackend::Person{ true, 0.47f, 0.9f, 128, 128, 0.6f, 20 } : feed::ScriptedBackend::Person{ true, 0.50f, 0.9f, 60, 200 };
        be.inner.render(frame, W, H);
        mbt::FrameView f;
        f.left = frame.data(); f.right = frame.data(); f.width = W; f.height = H;
        f.timestamp_s = 20.0 + k / 30.0;
        f.synthetic = true;
        mbt::TrackerOutput out;
        tracker->process(be, f, out, mask.data());
        missed += k >= 3 && !(out.seen_mask & 1u) ? 1 : 0;
    }
    std::printf(",\"first_look\":%d", missed);
}

static int run_shared_runs() {
    const std::array<float, 4> apart{ 0.14f, 0.38f, 0.62f, 0.86f }, close{ 0.24f, 0.41f, 0.58f, 0.75f };
    std::printf("{");
    shared_runs_scene("everybody", apart, 4, 0u, true);
    shared_runs_scene("two_runs", apart, 2, 0u, false);
    shared_runs_scene("close", close, 2, 0u, false);
    shared_runs_scene("two_watch", apart, 3, 12u, false);
    shared_runs_scene("stalls", apart, 2, 0u, false, true);
    idle_makes_room(true);
    idle_makes_room(false);
    lost_behind();
    who_is_who("behind");
    who_is_who("hidden");
    who_is_who("in_front");
    first_look();
    std::printf("}\n");
    return 0;
}

/*
 * A plain wall that gets brighter to the right, a red person, a blue one. Prints the mean error against the wall inside the
 * red person's torso and arm after hiding them, and the pixels of the blue person that changed.
 */
static int run_hide_bodies() {
    constexpr int N = 256;
    feed::ScriptedBackend script;
    const auto wall = [](int x, int c) { return 0.20f + 0.5f * static_cast<float>(x) / N + 0.05f * static_cast<float>(c); };
    const auto paint = [&](std::vector<float>& img, const LPSCamBodySlot& b, int channel) {   // torso and left forearm
        const auto& L = b.landmarks;
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) / N, fy = (static_cast<float>(y) + 0.5f) / N;
                const bool torso = fx > L[11].x && fx < L[12].x && fy > L[11].y && fy < L[23].y;
                const bool arm = std::fabs(fx - 0.5f * (L[13].x + L[15].x)) < 0.012f && fy > L[13].y && fy < L[15].y;
                if (!torso && !arm) continue;
                for (int c = 0; c < 3; ++c) img[static_cast<size_t>((y * N + x) * 3 + c)] = c == channel ? 1.0f : 0.0f;
            }
        }
    };
    const auto check = [&](const char* name, float red_x, float blue_x, bool hide, bool first) {
        LPSCamBodySlot red{}, blue{};
        feed::ScriptedBackend::Person p;
        p.cx = red_x; script.fill(p, red, nullptr);
        p.cx = blue_x; script.fill(p, blue, nullptr);
        std::vector<float> img(static_cast<size_t>(N) * N * 3);
        for (int i = 0; i < N * N; ++i) for (int c = 0; c < 3; ++c) img[static_cast<size_t>(i * 3 + c)] = wall(i % N, c);
        paint(img, red, 0);
        paint(img, blue, 2);
        const std::vector<float> before = img;
        const LPSCamBodySlot* known[1] = { &red };
        if (hide) {
            lpscam::hide_bodies(lpscam::HiddenBodies{ known, 1, &blue }, N, [](float x, float y, float& X, float& Y) { X = x * N; Y = y * N; },
                                [&](int x, int y, int c) -> float& { return img[static_cast<size_t>((y * N + x) * 3 + c)]; });
        }
        double err = 0.0;
        int n = 0, blue_changed = 0;
        for (int i = 0; i < N * N; ++i) {
            const size_t k = static_cast<size_t>(i) * 3;
            if (before[k] == 1.0f && before[k + 2] == 0.0f) { err += std::fabs(img[k] - wall(i % N, 0)) + std::fabs(img[k + 2] - wall(i % N, 2)); ++n; }
            if (before[k + 2] == 1.0f && before[k] == 0.0f) blue_changed += std::memcmp(&img[k], &before[k], 3 * sizeof(float)) != 0 ? 1 : 0;
        }
        std::printf("%s\"%s\":{\"red_pixels\":%d,\"left_of_red\":%.4f,\"blue_changed\":%d}", first ? "{" : ",", name, n, n ? err / n : 0.0, blue_changed);
    };
    check("untouched", 0.30f, 0.70f, false, true);
    check("apart", 0.30f, 0.70f, true, false);
    check("side_by_side", 0.42f, 0.58f, true, false);
    check("same_person", 0.50f, 0.50f, true, false);
    std::printf("}\n");
    return 0;
}

/*
 * Two dancers, 1 (at 0.50) stands and 0 walks towards them from 0.20 to 0.38. Then only one crop is looked at:
 *   own    1's crop finds 1: it is theirs, although 0 is on the way there
 *   slid   0's crop slid onto 1, whom nobody looked at: the pose is 1's
 *   empty  0 is lost, their slot is empty, and 1 stands where they stood: the pose is 1's
 * Prints the slot each pose goes to (without and with the knowledge whose crop it was), and how many frames of the first
 * dancer's look were learnt in a row with 0.18 between neighbours (30 frames): three dancers, two dancers, three touching.
 */
static int run_waiting_match() {
    using A = skalitz::MultiPlayerAssociatorCpp;
    const auto feat = [](double x) {
        skalitz::DetectionFeaturesCpp f{};
        f.ok = true;
        f.cx = x; f.cy = 0.45; f.sh_w = 0.08;
        f.bbox = { x - 0.07, 0.2, x + 0.07, 0.9 };
        return f;
    };
    const auto slot_of = [](const A::Result& r) {
        for (int s = 0; s < A::kSlots; ++s) if (r.det[static_cast<size_t>(s)] == 0) return s;
        return -1;
    };
    const auto run = [&](double x, int crop, bool tell) {
        A assoc;
        std::array<skalitz::IdentityProfileCpp, A::kSlots> who{};
        double now = 10.0;
        for (int k = 0; k <= 9; ++k, now += 1.0 / 30.0) {
            const skalitz::DetectionFeaturesCpp d[2] = { feat(0.20 + 0.02 * k), feat(0.50) };
            assoc.match(who, d, 2, 1.0 / 30.0, now, 3u);
        }
        const skalitz::DetectionFeaturesCpp d = feat(x);
        const std::array<int, A::kSlots> by{ crop, -1, -1, -1 };
        return slot_of(assoc.match(who, &d, 1, 1.0 / 30.0, now, 3u, -1, 3u & ~(1u << crop), nullptr, tell ? &by : nullptr));
    };
    const auto empty = [&] {
        A assoc;
        std::array<skalitz::IdentityProfileCpp, A::kSlots> who{};
        double now = 10.0;
        for (int k = 0; k < 10; ++k, now += 1.0 / 30.0) {
            const skalitz::DetectionFeaturesCpp d[2] = { feat(0.40), feat(0.55) };
            assoc.match(who, d, 2, 1.0 / 30.0, now, 3u);
        }
        const skalitz::DetectionFeaturesCpp d = feat(0.42);
        return slot_of(assoc.match(who, &d, 1, 1.0 / 30.0, now, 2u));
    };
    const auto learnt = [&](int dancers, double apart) {
        A assoc;
        assoc.set_learn_in_rows(true);
        std::array<skalitz::IdentityProfileCpp, A::kSlots> who{};
        for (int k = 0; k < 30; ++k) {
            const skalitz::DetectionFeaturesCpp d[3] = { feat(0.30), feat(0.30 + apart), feat(0.30 + 2.0 * apart) };
            assoc.match(who, d, dancers, 1.0 / 30.0, 10.0 + k / 30.0, (1u << dancers) - 1u);
        }
        return who[0].clean_frames;
    };
    std::printf("{\"own\":[%d,%d],\"slid\":[%d,%d],\"empty\":%d,\"learnt\":[%d,%d,%d]}\n", run(0.50, 1, false), run(0.50, 1, true),
                run(0.495, 0, false), run(0.495, 0, true), empty(), learnt(3, 0.18), learnt(2, 0.18), learnt(3, 0.10));
    return 0;
}

} // namespace players_feed
