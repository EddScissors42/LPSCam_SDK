/*
 * Who plays, and as which player. Port of the Sensor's game admission and game slots (skalitz/engine/game_slots.py:
 * _admit_for_game, _to_game_slots) to run behind MultiBodyTracker.
 *
 * The tracker follows everybody it finds; a game scores whoever it is given. Here somebody on the sofa stays out:
 *   - The first person in an empty game plays at once, as player 1.
 *   - Whoever comes later joins by dancing: 1.5 s in view, wrists and ankles moving 4 body units (about 1.6 m) within
 *     3 s, in one place, and with stereo depth within 1.2 m of a player. They get the lowest free place.
 *   - A player who stands still for 15 s while somebody else dances is out until they dance again, and then has the same
 *     number if it is free. Only the time in which somebody danced counts: after a break in a menu nobody is out because
 *     the others start a moment earlier.
 *   - A player who was lost and shows up within 3 s where they were lost goes on in the same place.
 * Not in Python:
 *   - Ankles count for joining, and a sideways move counts as much as one up or down (Python measures in picture widths and
 *     heights, so sideways counts 0.6). A move counts from one side to the other (Swing): Python compares where the wrists
 *     are every 0.4 s, and an arm that goes up and down in that time moved nothing. Dancers waited 4 to 8 s, one of them
 *     more than 10; now 2 to 5, and up to 7 as one of four side by side (videos of the game's coaches).
 *   - A player the tracker recognises (TrackerOutput::returned_mask) goes on at once, in their place while it is free, and
 *     takes it back from somebody who was only taken for them and looks less like them.
 *   - While a place waits for the player who just left it (3 s), a newcomer who danced waits too, unless both were in
 *     view together: most likely they are that player, not recognised, and would come back with another number.
 *   - Whoever has not moved since they were first seen, 3 s ago or more, gives their place to the first one who dances, and
 *     at once to the player whose place it was: the person on the sofa was there first and would stay player 1.
 *   - Somebody who was in view before the player was lost, or who only stands where they stood, is not that player. Nor is
 *     somebody seen beside them who then walks past in front, nor somebody much larger or smaller than they were. While the
 *     only player is hidden (up to 6 s), whoever hides them has to dance for a place.
 *   - Walking is not dancing, although arms and legs swing.
 *
 * Players keep their place whatever happens to the others: a game ties the score to it.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

#include "multi_body_tracker.hpp"

namespace lpscam {
namespace gate {

namespace lm = skalitz::lm;
using mbt::kMaxBodies;

inline constexpr double kAdmitMinS      = 1.5;    // ADMIT_MIN_S
inline constexpr double kWindowS        = 3.0;    // ADMIT_WINDOW_S
inline constexpr double kAdmitActivity  = 4.0;    // ADMIT_ACTIVITY (3.2) for Swing, which misses nothing between two samples
inline constexpr double kSmoothS        = 0.1;    // ACTIVITY_SMOOTH_S
inline constexpr double kSampleS        = 0.4;    // ACTIVITY_SAMPLE_S
inline constexpr double kHalfPictureS   = 0.017;  // three looks of 0.1333 s are 0.3999 s: a fourth would make it 0.53 s, the beat of many songs
inline constexpr double kDeadband       = 0.3;    // ACTIVITY_DEADBAND
inline constexpr double kStepCap        = 1.5;    // _step_sum
inline constexpr double kAdmitMaxDrift  = 1.5;    // ADMIT_MAX_DRIFT (about 0.6 m): this far per second, they walk
inline constexpr double kWalkS          = 2.0;    // nobody joins that far from where they were this long ago (steps to
                                                  //   both sides of one place are dancing)
inline constexpr double kWalkNearer     = 1.5;    // times as large or as small within that time: towards the camera or away
                                                  //   (1.4 for a dancer who bends down)
inline constexpr double kInFrontS       = 6.0;    // who is not the only player, lost a moment ago, may stand in front of them
inline constexpr double kAdmitMaxDzM    = 1.2;    // ADMIT_MAX_DZ_M
inline constexpr double kActiveLevel    = 3.0;    // ACTIVE_LEVEL
inline constexpr double kStayLevel      = 1.5;    // STAY_LEVEL
inline constexpr double kOutStillS      = 15.0;   // OUT_STILL_S
inline constexpr double kDancingS       = 2.0;    // _decide_admission: "while another one dances"
inline constexpr double kHandoverS      = 3.0;    // ADMIT_HANDOVER_S
inline constexpr double kHandoverReach  = 0.12;   // ADMIT_HANDOVER_REACH
inline constexpr double kHandoverWidths = 1.5;
inline constexpr double kShadowS        = 1.0;    // ADMIT_SHADOW_S
inline constexpr double kTogetherS      = 0.1;    // in view this long together: two people
inline constexpr double kIdleS          = 4.0;    // a watcher this long without moving gives their tracker slot away
inline constexpr float  kMinConfidence  = 0.5f;   // _rel_points

enum class Change { Joined, Returned, LeftStill, GaveWay };

class PlayerGate {
public:
    struct Event { Change what; int place; };

    explicit PlayerGate(bool on = true) : on_(on) { place_.fill(-1); }

    bool on() const { return on_; }
    int  place(int slot) const { return place_[static_cast<size_t>(slot)]; }   // 0..3, -1 = watches or nobody there
    uint32_t watchers() const { return watchers_; }                            // tracker slots
    uint32_t idle_watchers() const { return idle_; }
    const std::vector<Event>& events() const { return events_; }               // of the last frame
    double activity(int slot) const { return sum(rec_[static_cast<size_t>(slot)].arms); }

    /// Decides for one tracker frame. `now` = time of the video frame (s), `aspect` = its width / height.
    void frame(const mbt::TrackerOutput& t, double now, double aspect) {
        events_.clear();
        aspect_ = aspect;
        watchers_ = idle_ = 0u;
        if (!on_) {
            for (int s = 0; s < kMaxBodies; ++s) place_[static_cast<size_t>(s)] = has(t.tracked_mask, s) ? s : -1;
            return;
        }
        for (int s = 0; s < kMaxBodies; ++s) update(s, t, now);
        mark_shadows(now);
        for (int s = 0; s < kMaxBodies; ++s) {
            if (rec_[static_cast<size_t>(s)].tracked) decide(s, has(t.returned_mask, s) ? t.was_in[static_cast<size_t>(s)] : -1, t.less_like[static_cast<size_t>(s)], now);
        }
        for (int s = 0; s < kMaxBodies; ++s) {
            const Record& r = rec_[static_cast<size_t>(s)];
            if (!r.tracked || r.in_game) continue;
            watchers_ |= 1u << s;
            if (now - r.since >= kIdleS && sum(r.arms) + sum(r.legs) < kStayLevel) idle_ |= 1u << s;
        }
    }

    /// Moves bodies and silhouette values from tracker slots to places; watchers go. Returns the tracked mask.
    uint32_t renumber(std::array<LPSCamBodySlot, kMaxBodies>& slots, uint8_t* mask) const {
        uint32_t players = 0u;
        bool same = true;
        std::array<uint8_t, 256> value{};
        for (int s = 0; s < kMaxBodies; ++s) {
            const int p = place(s);
            same = same && (p == s || !slots[static_cast<size_t>(s)].tracked);
            if (p < 0 || !slots[static_cast<size_t>(s)].tracked) continue;
            players |= 1u << p;
            value[static_cast<size_t>(s) + 1u] = static_cast<uint8_t>(p + 1);
        }
        if (same) return players;
        std::array<LPSCamBodySlot, kMaxBodies> out{};
        for (int s = 0; s < kMaxBodies; ++s) {
            const LPSCamBodySlot& b = slots[static_cast<size_t>(s)];
            if (place(s) >= 0 && b.tracked) out[static_cast<size_t>(place(s))] = b;
        }
        slots = out;
        for (size_t i = 0; mask && i < LPSCAM_MASK_BYTES; ++i) mask[i] = value[mask[i]];
        return players;
    }

private:
    using Samples = std::deque<std::pair<double, double>>;   // (time, value)
    struct Point { bool ok = false; double x = 0.0, y = 0.0; };
    using Pair = std::array<Point, 2>;
    struct Swing { Pair low{}, high{}; };   // how far two points went to each side (picture heights)

    struct Record {             // one person in one tracker slot
        bool     tracked = false;
        uint32_t body_id = 0u;
        bool     in_game = false;
        bool     held = false;       // kept out once: joins only by dancing, even into an empty game
        bool     moved = false;      // has moved since they were first seen
        bool     other = false;      // TrackerOutput::other_mask
        int      old_place = -1;     // the place they were put out of
        uint32_t heir_of = 0u;       // body_id of the lost player whose place they have, taken to be that player
        double   first_seen = 0.0;
        double   since = 0.0;        // in view since then, or out of the game
        double   last_active = 0.0;
        double   last_seen = 0.0;
        double   last_tick = -1.0;
        double   seen_dt = 0.0;      // length of this frame, 0 while they are not seen
        double   still_s = 0.0;      // stood still while somebody else danced
        double   shadow_t = -1e9;    // last time they stood on player `shadow_of` (one person followed twice)
        int      shadow_of = -1;     // tracker slot
        std::array<uint32_t, kMaxBodies> beside{};    // body_id of the player in each tracker slot seen apart from this person
        std::array<double, kMaxBodies>   beside_s{};  //   and for how long
        bool     has_pos = false;
        double   x = 0.0, y = 0.0, w = 0.0;
        double   scale = 0.0;        // TrackerOutput::scale
        double   walked_s = -1e9;    // last time they were walking
        bool     away = false;       // kAdmitMaxDrift or more from where they were kWalkS ago
        double   depth_m = 0.0;      // stereo, else 0
        bool     has_smooth = false, has_sample = false;
        double   smooth_t = 0.0, sample_t = 0.0;
        Pair     wrists{}, ankles{};
        Swing    arm_swing{}, leg_swing{};   // since the last sample
        Samples  arms, legs, drift, size;
    };
    struct Left {               // the player who was in a tracker slot
        bool   valid = false;
        double t = 0.0, seen = 0.0;  // given up, and last seen
        double x = 0.0, y = 0.0, w = 0.0, scale = 0.0;
        int    place = -1;
        bool   moved = false;
        uint32_t body_id = 0u;
    };

    static bool has(uint32_t mask, int s) { return ((mask >> s) & 1u) != 0u; }
    static double sum(const Samples& v, double since = -1e9) {
        double n = 0.0;
        for (const auto& q : v) n += q.first > since ? q.second : 0.0;
        return n;
    }
    /// How far the value is from the oldest one in the window.
    static double changed(const Samples& v) { return v.empty() ? 0.0 : std::fabs(v.back().second - v.front().second); }
    /// How much they moved on the spot. Arms and legs swing while somebody walks too: that is not dancing.
    static double danced(const Record& r) { return sum(r.arms, r.walked_s) + sum(r.legs, r.walked_s); }
    static void push(Samples& v, double now, double value, double window_s) {
        v.emplace_back(now, value);
        while (now - v.front().first > window_s) v.pop_front();
    }

    /// Two landmarks from the point (x, y), in picture heights.
    Pair points(const LPSCamBodySlot& b, int left, int right, double x, double y) const {
        Pair out;
        const int idx[2] = { left, right };
        for (size_t k = 0; k < 2; ++k) {
            const LPSCamLandmark& p = b.landmarks[idx[k]];
            if (!((std::min)(p.visibility, p.presence) >= kMinConfidence)) continue;
            out[k] = Point{ true, (p.x - x) * aspect_, p.y - y };
        }
        return out;
    }

    /*
     * Motion between two samples: from one side to the other, at any look on the way, less the jitter of a person standing
     * still. Python compares the two ends only, but an arm that goes up and down within one beat ends where it began.
     */
    static void widen(Swing& v, const Pair& now) {
        for (size_t k = 0; k < 2; ++k) {
            if (!v.low[k].ok || !now[k].ok) continue;   // in view at the last sample too
            v.low[k] = Point{ true, (std::min)(v.low[k].x, now[k].x), (std::min)(v.low[k].y, now[k].y) };
            v.high[k] = Point{ true, (std::max)(v.high[k].x, now[k].x), (std::max)(v.high[k].y, now[k].y) };
        }
    }
    /// In body units. One unit for the whole swing: it grows with a raised arm, and still hands measured with it look by look would move.
    static double step(const Swing& v, double unit) {
        double n = 0.0;
        for (size_t k = 0; k < 2; ++k) n += (std::max)(0.0, (std::min)(kStepCap, std::hypot(v.high[k].x - v.low[k].x, v.high[k].y - v.low[k].y) / unit) - kDeadband);
        return n;
    }
    /// A short smoothing (by time, so the same at any frame rate): `k` = how much of `raw` is taken.
    static void smooth(Pair& v, const Pair& raw, double k) {
        for (size_t i = 0; i < 2; ++i) {
            const Point e = v[i];
            v[i] = raw[i];
            if (raw[i].ok && e.ok) v[i] = Point{ true, e.x + k * (raw[i].x - e.x), e.y + k * (raw[i].y - e.y) };
        }
    }

    /// The person is gone from the tracker slot.
    void end(int s, double now) {
        Record& r = rec_[static_cast<size_t>(s)];
        if (r.in_game) left_[static_cast<size_t>(s)] = Left{ true, now, r.last_seen, r.x, r.y, r.w, r.scale, place_[static_cast<size_t>(s)], r.moved, r.body_id };
        else if (r.tracked) left_[static_cast<size_t>(s)] = Left{};
        place_[static_cast<size_t>(s)] = -1;
        r = Record{};
    }

    void update(int s, const mbt::TrackerOutput& t, double now) {
        Record& r = rec_[static_cast<size_t>(s)];
        const LPSCamBodySlot* b = has(t.tracked_mask, s) ? t.raw[static_cast<size_t>(s)] : nullptr;
        if (r.tracked && (!b || b->body_id != r.body_id)) end(s, now);
        if (!b) return;
        if (!r.tracked) {
            r.tracked = true;
            r.body_id = b->body_id;
            r.since = r.first_seen = now;
            r.other = has(t.other_mask, s);
        }
        r.seen_dt = r.last_tick >= 0.0 ? (std::min)(now - r.last_tick, mbt::kStallS) : 0.0;   // a hole in the video is not standing still
        r.last_tick = now;
        if (has(t.waiting_mask, s)) return;
        const mbt::ShoulderCentre c = mbt::shoulder_centre(*b);
        if (!has(t.seen_mask, s) || !c.ok || c.w < 1e-3) {
            r.seen_dt = 0.0;
            return;
        }
        r.has_pos = true;
        r.last_seen = now;
        r.x = c.x; r.y = c.y; r.w = c.w;
        r.scale = t.scale[static_cast<size_t>(s)];
        r.depth_m = b->depth_source == LPSCAM_DEPTH_STEREO ? b->depth_m : 0.0;
        float top = b->landmarks[0].y, bottom = top;
        for (const auto& p : b->landmarks) { top = (std::min)(top, p.y); bottom = (std::max)(bottom, p.y); }
        const auto& ls = b->landmarks[lm::LEFT_SHOULDER];
        const auto& rs = b->landmarks[lm::RIGHT_SHOULDER];
        const double unit = (std::max)({ std::hypot((static_cast<double>(rs.x) - ls.x) * aspect_, static_cast<double>(rs.y) - ls.y),
                                         0.25 * (static_cast<double>(bottom) - top), 1e-3 });

        // Wrists from the shoulders, ankles on the floor (a squat moves the shoulders), then a sample every 0.4 s
        const double k = r.has_smooth ? 1.0 - std::exp(-(std::max)(0.0, now - r.smooth_t) / kSmoothS) : 1.0;
        smooth(r.wrists, points(*b, lm::LEFT_WRIST, lm::RIGHT_WRIST, c.x, c.y), k);
        smooth(r.ankles, points(*b, lm::LEFT_ANKLE, lm::RIGHT_ANKLE, 0.0, 0.0), k);
        r.has_smooth = true;
        r.smooth_t = now;
        widen(r.arm_swing, r.wrists);
        widen(r.leg_swing, r.ankles);
        // In the units of now: somebody who turns gets narrower, and where they stand in units of that would jump
        const double far_x = kAdmitMaxDrift * unit;
        r.away = !r.drift.empty() && std::fabs(c.x * aspect_ - r.drift.front().second) > far_x;
        if (r.has_sample && now - r.sample_t < kSampleS - kHalfPictureS) return;
        push(r.arms, now, step(r.arm_swing, unit), kWindowS);
        push(r.legs, now, step(r.leg_swing, unit), kWindowS);
        r.arm_swing = { r.wrists, r.wrists };
        r.leg_swing = { r.ankles, r.ankles };
        push(r.drift, now, c.x * aspect_, kWalkS);
        if (r.scale > 0.0) push(r.size, now, std::log(r.scale), kWalkS);
        r.has_sample = true;
        r.sample_t = now;
        if (changed(r.drift) > far_x * (std::max)(1.0, now - r.drift.front().first) || changed(r.size) > std::log(kWalkNearer)) r.walked_s = now;
        const double arms = sum(r.arms), all = arms + sum(r.legs);
        r.moved = r.moved || danced(r) >= kStayLevel;
        if (arms >= kActiveLevel || (r.in_game && all >= kStayLevel)) {
            r.last_active = now;
            r.still_s = 0.0;
        }
    }

    static double reach(double w, double other) { return (std::max)(kHandoverReach, kHandoverWidths * (std::max)(w, other)); }

    /// Somebody kept out who stands on a player is most likely that player, followed twice, unless they were seen side by side.
    void mark_shadows(double now) {
        for (auto& a : rec_) {
            if (!a.tracked || a.in_game || !a.has_pos) continue;
            for (int i = 0; i < kMaxBodies; ++i) {
                const Record& b = rec_[static_cast<size_t>(i)];
                if (!b.in_game || !b.has_pos) continue;
                const size_t n = static_cast<size_t>(i);
                if (std::hypot(a.x - b.x, a.y - b.y) > (std::max)(mbt::kDupMinReach, mbt::kDupReach * (std::max)(a.w, b.w))) {
                    if (a.beside[n] != b.body_id) { a.beside[n] = b.body_id; a.beside_s[n] = 0.0; }
                    if (b.seen_dt > 0.0) a.beside_s[n] += a.seen_dt;
                    continue;
                }
                a.shadow_t = now;
                a.shadow_of = i;
            }
        }
    }

    static bool together(const Record& r, const Left& q) { return r.first_seen < q.seen - kTogetherS; }

    /// As large in the picture as the player was: somebody in front of them is larger. Who comes back later may stand elsewhere.
    static bool fits(const Record& r, const Left& q) {
        return !(q.scale > 0.0) || (r.scale > 0.0 && mbt::same_size(r.scale, q.scale, mbt::size_limit(r.first_seen - q.seen)));
    }

    bool waits_for_its_player(const Left& q, double now) const { return q.valid && now - q.t <= kHandoverS && !taken(q.place); }

    /// Slot `s` holds the player who was lost from tracker slot `i`: they stand where that player stood, or stood on them.
    bool same_person(int s, int i, double now) const {
        const Record& r = rec_[static_cast<size_t>(s)];
        const Left& q = left_[static_cast<size_t>(i)];
        if (!r.has_pos || r.other || !fits(r, q)) return false;
        const size_t n = static_cast<size_t>(i);
        if (r.beside[n] == q.body_id && r.beside_s[n] > kTogetherS) return false;
        if (r.shadow_of == i && now - r.shadow_t <= kShadowS) return true;
        return !together(r, q) && std::hypot(r.x - q.x, r.y - q.y) <= reach(r.w, q.w);
    }

    /// The player lost a moment ago that slot `s` now holds: tracker slot they were in, or -1.
    int handover(int s, bool empty_game, double now) const {
        const Record& r = rec_[static_cast<size_t>(s)];
        if (!r.has_pos) return -1;
        int best = -1;
        double nearest = std::numeric_limits<double>::infinity();
        for (int i = 0; i < kMaxBodies; ++i) {
            const Left& q = left_[static_cast<size_t>(i)];
            if (!waits_for_its_player(q, now)) continue;
            const double d = std::hypot(r.x - q.x, r.y - q.y);
            if (d < nearest && (empty_game ? !r.other && fits(r, q) : same_person(s, i, now))) { nearest = d; best = i; }
        }
        return best;
    }

    bool taken(int place) const { return std::find(place_.begin(), place_.end(), place) != place_.end(); }

    /// The lowest free place, one that waits for nobody if there is one.
    int free_place(double now) const {
        int any = -1;
        for (int p = 0; p < kMaxBodies; ++p) {
            if (taken(p)) continue;
            if (std::none_of(left_.begin(), left_.end(), [&](const Left& q) { return q.place == p && waits_for_its_player(q, now); })) return p;
            if (any < 0) any = p;
        }
        return any;
    }

    void join(int s, int place, Change what, double now) {
        Record& r = rec_[static_cast<size_t>(s)];
        if (place < 0 || taken(place)) place = free_place(now);
        left_[static_cast<size_t>(s)] = Left{};
        r.in_game = true;
        r.held = false;
        r.last_active = now;
        r.still_s = 0.0;
        place_[static_cast<size_t>(s)] = place;
        events_.push_back({ what, place });
    }

    void leave(int s, Change what, double now) {
        Record& r = rec_[static_cast<size_t>(s)];
        events_.push_back({ what, place_[static_cast<size_t>(s)] });
        r.old_place = place_[static_cast<size_t>(s)];
        place_[static_cast<size_t>(s)] = -1;
        r.in_game = false;
        r.held = true;
        r.heir_of = 0u;
        r.since = now;
        r.arms.clear();
        r.legs.clear();
    }

    /// `was_in` = the tracker slot this person had left, if the tracker has just recognised them, else -1. `less_like` = the
    /// others in view who look less like that person.
    void decide(int s, int was_in, uint32_t less_like, double now) {
        Record& r = rec_[static_cast<size_t>(s)];
        bool others = false, dancing = false;
        double dz = std::numeric_limits<double>::infinity();
        for (int i = 0; i < kMaxBodies; ++i) {
            const Record& o = rec_[static_cast<size_t>(i)];
            if (i == s || !o.in_game) continue;
            others = true;
            dancing = dancing || now - o.last_active < kDancingS;
            if (o.depth_m > 0.0) dz = (std::min)(dz, std::fabs(o.depth_m - r.depth_m));
        }
        if (r.in_game) {
            if (dancing) r.still_s += r.seen_dt;
            if (r.still_s > kOutStillS) leave(s, Change::LeftStill, now);
            return;
        }
        const bool known = was_in >= 0 && left_[static_cast<size_t>(was_in)].valid, alone = !others && !r.held;
        const int from = known ? was_in : handover(s, alone, now);
        if (from >= 0) {
            const Left was = left_[static_cast<size_t>(from)];
            if (known || same_person(s, from, now)) {
                for (int i = 0; i < kMaxBodies; ++i) {
                    const Record& o = rec_[static_cast<size_t>(i)];
                    const bool heir = known && o.heir_of == was.body_id && has(less_like, i);
                    if (o.in_game && place(i) == was.place && (!o.moved || heir)) leave(i, Change::GaveWay, now);
                }
                r.moved = r.moved || was.moved;
            }
            r.since = now;
            r.heir_of = known ? 0u : was.body_id;
            join(s, was.place, Change::Returned, now);
            return;
        }
        // Nobody else in view, maybe because this one stands in front of the player: then they have to dance too
        const bool in_front = alone && std::any_of(left_.begin(), left_.end(), [&](const Left& q) {
            return q.valid && now - q.t <= kInFrontS && !taken(q.place) && (r.other || !fits(r, q));
        });
        if (alone && !in_front) {
            join(s, 0, Change::Joined, now);
            return;
        }
        r.held = r.held || !alone;
        if (now - r.since < kAdmitMinS || r.away || danced(r) < kAdmitActivity) return;
        if (r.depth_m > 0.0 && std::isfinite(dz) && dz > kAdmitMaxDzM) return;
        for (const auto& q : left_) { if (waits_for_its_player(q, now) && !together(r, q)) return; }
        for (const auto& o : rec_) { if (o.in_game && !o.moved && now - o.since < kWindowS) return; }   // they may be about to dance
        for (int i = 0; i < kMaxBodies; ++i) {
            const Record& o = rec_[static_cast<size_t>(i)];
            if (o.in_game && !o.moved) leave(i, Change::GaveWay, now);
        }
        join(s, r.old_place, Change::Joined, now);
    }

    bool                            on_;
    double                          aspect_ = 1.0;
    std::array<Record, kMaxBodies>  rec_{};
    std::array<Left, kMaxBodies>    left_{};
    std::array<int, kMaxBodies>     place_{};
    uint32_t                        watchers_ = 0u, idle_ = 0u;
    std::vector<Event>              events_;
};

} // namespace gate
} // namespace lpscam
