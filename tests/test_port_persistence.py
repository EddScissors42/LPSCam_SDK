"""
Python-vs-C++ parity of the persistence layer: coasting, identity memory and association (person_lock.hpp),
silhouette builder (silhouette_mask.hpp), pose NMS, segmentation check and presence folding
(tracking/multi_body_tracker.hpp).

The reference is the live LegacyPSCam_Sensor code, driven as the PS4 Camera session drives it (4 slots). Both sides
get the same multi-frame sequences and every output is compared on every frame; each test also asserts that the
branches it is there for really ran. The last class drives the C++ tracker with scripted people.

Set LPSCAM_PORT_EXE to test another build of the parity CLI.
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
import random
import sys
import types
import unittest
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_skalitz_parity import _legacy_module, _run_cli_feed, parity_exe  # noqa: E402

FLAG = "--feed-persistence"
TOL = 1e-6      # float32 landmarks / histograms on both sides
NAN = 1e308     # read back as NaN by the feed

_lock = _legacy_module("skalitz.vision.person_lock")
_reid = _legacy_module("skalitz.vision.player_reid")
_mask = _legacy_module("skalitz.vision.body_mask")
_slot = _legacy_module("skalitz.engine.player_slot")
try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

HAVE_REF = all(m is not None for m in (_lock, _reid, _mask, _slot, cv2, np))
needs_reference = unittest.skipUnless(HAVE_REF, "LegacyPSCam_Sensor (Python reference) not available")


def _f32(v: float) -> float:
    return float(np.float32(v))


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = parity_exe()

    def feed(self, numbers):
        return _run_cli_feed(self.exe, FLAG, numbers)

    def close(self, got, want, msg, tol=TOL):
        self.assertEqual(len(got), len(want), msg)
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            self.assertIsNotNone(g, f"{msg} [{i}]")
            self.assertAlmostEqual(g, w, delta=tol, msg=f"{msg} [{i}]")


# ------------------------------------------------------------------------------------------------- coasting


@needs_reference
class TestCoastingParity(_Case):
    W, H = 1280, 800
    MASK = (140, 60, 180, 200)   # x0 y0 x1 y1

    def _sequence(self, rng, frames, floor):
        """[(valid, dt, crowded, centre, landmarks)] with drops of every length."""
        out = []
        t, drop, speed = 0.0, 0, rng.uniform(0.3, 6.0)
        base = [(rng.uniform(-0.6, 0.6), rng.uniform(-0.9, 0.7), rng.uniform(-0.3, 0.3)) for _ in range(33)]
        phase = [rng.uniform(0, 6.28) for _ in range(33)]
        crowded = False
        for k in range(frames):
            dt = rng.choice((1 / 60, 1 / 60, 1 / 30, 0.002, 0.15, rng.uniform(0.005, 0.09)))
            t += dt
            if drop == 0 and k > 6 and rng.random() < 0.08:
                drop = rng.choice((1, 2, 5, 12, 70))
                crowded = rng.random() < 0.4
            valid = drop == 0
            drop = max(0, drop - 1)
            sink = 0.5 * math.sin(1.3 * t)
            c = (_f32(0.5 * math.sin(t)), _f32((-0.5 if floor else 0.2) + sink), _f32(2.2 + 1.9 * math.sin(0.9 * t)))
            lms = []
            for j, (x, y, z) in enumerate(base):
                w = 0.15 * math.sin(speed * t + phase[j])
                wx, wy, wz = _f32(x + w), _f32(y - w), _f32(z + 0.5 * w)
                lms.append((wx, wy, wz, _f32(0.5 + 0.35 * (c[0] + wx)), _f32((0.72 if floor else 0.45) - 0.3 * (sink + wy)),
                            _f32(rng.uniform(0.2, 1.0))))
            out.append((valid, dt, crowded, c, lms))
        return out

    def _python(self, seq):
        """The reference without its whole-pixel rounding (int / round shadowed; the mask shift still rounds)."""
        shift = _lock._shift_mask_fast
        hits = set()
        res = []
        mask0 = np.zeros((240, 320), np.uint8)
        mask0[self.MASK[1]:self.MASK[3], self.MASK[0]:self.MASK[2]] = 1
        with mock.patch.object(_lock, "int", lambda v: v, create=True), \
                mock.patch.object(_lock, "round", lambda v: v, create=True), \
                mock.patch.object(_lock, "_shift_mask_fast", lambda m, dx, dy: shift(m, round(dx), round(dy))):
            flt = _lock.InertialCoastingFilter()
            for valid, dt, crowded, c, lms in seq:
                if valid:
                    j3 = [(c[0] + p[0], c[1] + p[1], c[2] + p[2], p[5]) for p in lms] + [(*c, 1.0)]
                    px = [(p[3] * self.W, p[4] * self.H, p[5]) for p in lms]
                    sp = [0.48 * 0.5 * (px[23][i] + px[24][i]) + 0.52 * 0.5 * (px[11][i] + px[12][i]) for i in (0, 1)]
                    if flt.coasting_active:
                        hits.add("reentry")
                    j3, j2, m = flt.record_valid_frame(j3, [(*sp, 1.0), (*sp, 1.0), *px], mask0, dt=dt)
                    ok = True
                    if any(v[0] ** 2 + v[1] ** 2 + v[2] ** 2 > 1.7 ** 2 for v in flt.vel_3d):
                        hits.add("cap3d")
                else:
                    was = flt.last_joints_3d is not None
                    # PlayerSlotState.handle_missing(is_two_player=True, is_crowded=...)
                    ms, damp = (650.0, 0.65) if crowded else (450.0, 0.70)
                    ok, j3, j2, m = flt.coast(dt=dt, frame_w=self.W, frame_h=self.H, max_ms_override=ms, damping_override=damp)
                    if ok:
                        hits.add("crowded" if crowded else "single")
                        if flt._dropout_on_floor:
                            hits.add("floor")
                        if any(z in (0.8, 4.5) for _, _, z, _ in j3):
                            hits.add("zclip")
                        if m[self.MASK[1], self.MASK[0]] == 0 or m[self.MASK[3], self.MASK[0]] != 0:
                            hits.add("maskshift")
                    elif was:
                        hits.add("expired")
                res.append((ok, j3, j2, m))
        return res, hits

    def test_random_sequences_match_the_reference(self):
        seen = set()
        for seed in range(8):
            rng = random.Random(seed)
            seq = self._sequence(rng, 260, floor=seed % 2 == 1)
            want, hits = self._python(seq)
            seen |= hits
            nums = [1, self.W, self.H, len(seq)]
            for valid, dt, crowded, c, lms in seq:
                nums += [valid, dt, crowded]
                if valid:
                    nums += [*c, *(v for p in lms for v in p), *self.MASK]
            got = self.feed(nums)["frames"]
            for k, (g, (ok, j3, j2, m)) in enumerate(zip(got, want, strict=True)):
                where = f"seed {seed} frame {k}"
                self.assertEqual(g["ok"], ok, where)
                if not ok:
                    continue
                self.close(g["p3"], [v for p in j3 for v in p[:3]], where + " 3D")
                self.close(g["p2"], [v for p in j2[2:] for v in (p[0] / self.W, p[1] / self.H)], where + " 2D")
                self.close(g["conf"], [p[2] for p in j2[2:]], where + " confidence")
                lit = np.flatnonzero(m)
                self.assertEqual(g["mask"], [int(lit[0]) if lit.size else -1, int(lit.size)], where + " mask")
        self.assertEqual(seen, {"reentry", "cap3d", "crowded", "single", "floor", "zclip", "maskshift", "expired"})

    def test_budgets_are_the_ones_player_slot_passes(self):
        """The constants above really are what PlayerSlotState.handle_missing hands to the filter."""
        import inspect
        src = inspect.getsource(_slot.PlayerSlotState.handle_missing)
        for number in ("650.0", "0.65", "450.0", "0.70"):
            self.assertIn(number, src)

    def test_non_finite_input_never_poisons_the_coast(self):
        rng = random.Random(3)
        seq = [(True, 1 / 60, False, *f[3:]) for f in self._sequence(rng, 20, False)]
        nums = [1, self.W, self.H, 40]
        for k, (valid, dt, crowded, c, lms) in enumerate(seq):
            bad = k % 3 == 1
            nums += [valid, dt, crowded, *(NAN if bad else v for v in c)]
            for j, p in enumerate(lms):
                nums += [*(NAN if bad and j % 2 else v for v in p[:5]), p[5]]
            nums += self.MASK
        nums += [0, 1 / 60, 0] * 20
        for g in self.feed(nums)["frames"][20:]:
            self.assertTrue(g["ok"])
            self.assertNotIn(None, g["p3"] + g["p2"] + g["conf"])
            self.assertLess(max(map(abs, g["p3"])), 5.0)


# ------------------------------------------------------------------------------------------------- association


class _RefSlot:
    """The attributes MultiPlayerAssociator touches on a PlayerSlotState."""

    def __init__(self, i):
        self.slot_index = i
        self.identity_profile = _reid.LongTermIdentityProfile(i)
        self._mask_lock = contextlib.nullcontext()

    def __getattr__(self, name):   # filters the swap exchanges: irrelevant here
        if name.startswith("__"):
            raise AttributeError(name)
        return None


@needs_reference
class TestAssociationParity(_Case):
    def _signature(self, rng, kind, common=0.0):
        """`common` = weight of a colour everybody wears (0: clothes entirely different)."""
        def hist(shape, peak):
            h = np.array([rng.random() * 0.1 for _ in range(int(np.prod(shape)))], np.float32)
            h[2] += common
            h[peak % h.size] += 4.0
            h[(peak + 1) % h.size] += 2.0
            return (h / h.sum()).reshape(shape)
        s = _reid.AppearanceSignature(torso_hs_hist=hist((16, 8), 31 * kind), torso_v_hist=hist((8, 1), 3 * kind),
                                      body_height=rng.uniform(0.45, 0.8), contrast_ratio=rng.uniform(0.5, 2.0))
        if kind != 3:
            s.lower_hs_hist, s.lower_v_hist = hist((12, 6), 17 * kind), hist((8, 1), 5 * kind + 1)
        return s

    @staticmethod
    def _sig_numbers(s):
        def arr(h, n):
            return [0.0] * n if h is None else [float(v) for v in h.ravel()]
        return [s.torso_hs_hist is not None, s.lower_hs_hist is not None, *arr(s.torso_hs_hist, 128), *arr(s.torso_v_hist, 8),
                *arr(s.lower_hs_hist, 72), *arr(s.lower_v_hist, 8), s.body_height, s.contrast_ratio]

    def _run(self, sigs, frames):
        """Runs both sides; returns {branch: count}. frames = [(reset, missing, dt, now, [det])], det = feature tuple | None."""
        numbers = [2, len(sigs)]
        for s in sigs:
            numbers += self._sig_numbers(s)
        numbers.append(len(frames))
        assoc = _reid.MultiPlayerAssociator(max_players=4)
        assoc.LEAP_PENALTY = 0.0  # the app only: the service judges jumps before match() (MultiBodyTracker::somebody_else)
        slots = [_RefSlot(i) for i in range(4)]
        swaps = []
        real_swap = assoc._swap_slot_kinematics
        assoc._swap_slot_kinematics = lambda a, b: (swaps.append([a.slot_index, b.slot_index]), real_swap(a, b))
        want = []
        for reset, missing, dt, now, dets in frames:
            numbers += [sum(1 << s for s in reset), sum(1 << s for s in missing), dt, now, len(dets)]
            for s in reset:
                slots[s].identity_profile.reset()
            for s in missing:
                slots[s].identity_profile.mark_missing()
            feats = []
            for d in dets:
                numbers += [d is not None, *((0.5,) * 3 if d is None else d[:3]), *((0.0,) * 4 if d is None else d[3]), 0 if d is None else d[4]]
                if d is not None:
                    s = sigs[d[4]].copy()
                    s.sh_w = d[2]
                    d = (*d[:4], s)
                feats.append(d)
            swaps.clear()
            with mock.patch.object(_reid, "extract_detection_features", lambda _img, f: f):
                a, _ = assoc.match(slots, feats, None, dt=dt, now=now)
            want.append(([a.get(s, -1) for s in range(4)], [int(c) for c in assoc.last_crowded_slots], int(assoc.was_crowded), list(swaps),
                         [(p.is_enrolled, p.active, p.cx, p.cy, p.vx, p.vy, p.sh_w, p.clean_frames,
                           *(_reid.compute_signature_similarity(g, sigs[0]) for g in (p.anchor_sig, p.live_sig)))
                          for p in (s.identity_profile for s in slots)]))
        hits = {"swap": 0, "crowded": 0, "reentry": 0, "partial": 0}
        prev = None
        for k, (g, (det, crowd, was, sw, prof)) in enumerate(zip(self.feed(numbers)["frames"], want, strict=True)):
            where = f"frame {k}"
            self.assertEqual(g["det"], det, where)
            self.assertEqual(g["crowded"], crowd, where)
            self.assertEqual(g["was"], was, where)
            self.assertEqual(g["swaps"], sw, where)
            for s, (gp, wp) in enumerate(zip(g["prof"], prof, strict=True)):
                self.assertEqual(gp[:2], [int(wp[0]), int(wp[1])], f"{where} slot {s}")
                self.assertEqual(gp[7], wp[7], f"{where} slot {s} clean frames")
                if wp[0]:
                    self.close(gp[2:7] + gp[8:], list(wp[2:7]) + list(wp[8:]), f"{where} slot {s}")
            hits["swap"] += len(sw)
            hits["crowded"] += any(crowd) and not all(crowd)
            hits["partial"] += 0 < sum(d >= 0 for d in det) < 4
            if prev is not None:
                hits["reentry"] += any(q[0] and not q[1] and p[1] for q, p in zip(prev, prof, strict=True))
            prev = prof
        return hits, want

    @staticmethod
    def _det(x, y, sig, rng, w=0.16):
        x, y, w = x + rng.gauss(0, 0.004), y + rng.gauss(0, 0.004), w * rng.uniform(0.9, 1.1)
        return (x, y, w, (max(0.0, x - w), max(0.0, y - 0.3), min(1.0, x + w), min(1.0, y + 0.35)), sig)

    def test_random_crowds(self):
        total = {"swap": 0, "crowded": 0, "reentry": 0, "partial": 0}
        for seed in range(10):
            rng = random.Random(100 + seed)
            sigs = [self._signature(rng, k) for k in range(5)]
            people = [{"x": 0.15 + 0.24 * i, "y": 0.5, "sig": i, "f": rng.uniform(0.3, 1.5), "gone": 0} for i in range(2 + seed % 3)]
            frames, now = [], 50.0
            for _ in range(320):
                dt = rng.choice((1 / 60, 1 / 30, 1 / 30, 0.0003, 0.2))
                now += dt if rng.random() > 0.01 else 17.0        # now and then the memory runs out
                dets = []
                for i, p in enumerate(people):
                    p["gone"] = max(0, p["gone"] - 1)
                    if p["gone"] == 0 and rng.random() < 0.02:
                        p["gone"] = rng.choice((1, 4, 25))
                    if p["gone"]:
                        continue
                    x = 0.5 + (0.15 + 0.24 * i - 0.4) * math.cos(p["f"] * (now - 50.0))
                    dets.append(self._det(x, p["y"], p["sig"], rng))
                if rng.random() < 0.05 and len(people) > 1:       # two dancers exchanged by the network
                    a, b = rng.sample(people, 2)
                    a["sig"], b["sig"] = b["sig"], a["sig"]
                if rng.random() < 0.08:
                    dets.append(self._det(rng.random(), rng.random(), 4, rng))   # background person
                if rng.random() < 0.05:
                    dets.append(None)
                rng.shuffle(dets)
                missing = [s for s in range(4) if rng.random() < 0.02]
                reset = [s for s in range(4) if rng.random() < 0.003]
                frames.append((reset, missing, dt, now, dets))
            hits, _ = self._run(sigs, frames)
            for k, v in hits.items():
                total[k] += v
        for k in ("crowded", "reentry", "partial"):
            self.assertGreater(total[k], 20, total)

    def test_audit_restores_exchanged_dancers(self):
        for n in (2, 3, 4):
            rng = random.Random(n)
            sigs = [self._signature(rng, k + 1, common=5.0) for k in range(n)]
            step = {2: 0.70, 3: 0.40, 4: 0.26}[n]
            order = list(range(n))
            frames = []
            for k in range(200):
                if k == 60:
                    order = order[1:] + order[:1]      # pair exchange (n = 2) or a full rotation
                frames.append(([], [], 1 / 30, 10.0 + k / 30, [self._det(0.11 + step * i, 0.5, order[i], rng, 0.09) for i in range(n)]))
            hits, want = self._run(sigs, frames)
            self.assertEqual([order[d] for d in want[70][0][:n]], [*order], "at first every slot stays where it was")
            swapped = [k for k, w in enumerate(want) if w[3]]
            self.assertTrue(swapped, f"{n} dancers: no audit swap")
            self.assertGreaterEqual(swapped[0], 60 + 18, "an audit needs 0.6 s")
            if n == 2:
                self.assertEqual(hits["swap"], 1)
            final = want[-1][0]
            self.assertEqual([order[d] for d in final[:n]], list(range(n)), "every dancer back in their slot")
            self.assertGreaterEqual(hits["swap"], n - 1)

    def test_lookalikes_are_never_swapped(self):
        rng = random.Random(9)
        a = self._signature(rng, 1)
        b = a.copy()
        b.contrast_ratio *= 1.3
        frames = [([], [], 1 / 30, 10.0 + k / 30, [self._det(x, 0.5, s, rng, 0.09) for x, s in ((0.2, int(k >= 60)), (0.8, int(k < 60)))]) for k in range(150)]
        hits, _ = self._run([a, b], frames)
        self.assertEqual(hits["swap"], 0)


# ------------------------------------------------------------------------------------------- appearance signature


def _pose(rng, spread=0.12):
    """33 x (x, y, visibility, presence), float32, loosely human."""
    cx, cy, s = rng.uniform(0.05, 0.95), rng.uniform(0.2, 0.7), rng.uniform(0.3, 1.3)
    rows = {0: (0, -0.2), 11: (0.08, -0.1), 12: (-0.08, -0.1), 13: (0.13, 0.02), 14: (-0.13, 0.02), 15: (0.16, 0.12), 16: (-0.16, 0.12),
            23: (0.05, 0.1), 24: (-0.05, 0.1), 25: (0.05, 0.25), 26: (-0.05, 0.25), 27: (0.05, 0.4), 28: (-0.05, 0.4)}
    out = []
    for j in range(33):
        dx, dy = rows.get(j, (0.0, 0.0))
        vis = rng.choice((0.95, 0.95, 0.95, 0.9, 0.28, 0.21, 0.1))
        out.append(tuple(_f32(v) for v in (cx + s * dx + rng.gauss(0, spread * 0.05), cy + s * dy + rng.gauss(0, spread * 0.05), vis, rng.uniform(0.0, 1.0))))
    return out


def _lms(pose):
    return [types.SimpleNamespace(x=p[0], y=p[1], z=0.0, visibility=p[2], presence=p[3]) for p in pose]


@needs_reference
class TestDetectionFeaturesParity(_Case):
    def test_features_and_histograms(self):
        rng = random.Random(5)
        w, h = 128, 80
        data = np.frombuffer(rng.randbytes(w * h * 2), np.uint8).reshape(h, w, 2).copy()
        data[:30, :, 1] = 128                         # a grey area: hue 0, saturation ~0
        bgr = cv2.cvtColor(data, cv2.COLOR_YUV2BGR_YUY2)
        poses = [_pose(rng) for _ in range(120)]
        got = self.feed([5, w, h, *data.ravel().tolist(), len(poses), *(v for p in poses for q in p for v in q)])["poses"]
        hits = {"none": 0, "torso": 0, "lower": 0, "no_lower": 0}
        for k, (g, p) in enumerate(zip(got, poses, strict=True)):
            f = _reid.extract_detection_features(bgr, _lms(p))
            self.assertEqual(g["ok"], f is not None, k)
            if f is None:
                hits["none"] += 1
                continue
            cx, cy, sh_w, box, s = f
            self.assertEqual(g["has"], [int(s.torso_hs_hist is not None), int(s.lower_hs_hist is not None)], k)
            hits["torso"] += g["has"][0]
            hits["lower" if g["has"][1] else "no_lower"] += 1
            want = [cx, cy, sh_w, *box, s.torso_aspect, s.body_height, s.contrast_ratio]
            for a, n in ((s.torso_hs_hist, 128), (s.torso_v_hist, 8), (s.lower_hs_hist, 72), (s.lower_v_hist, 8)):
                want += [0.0] * n if a is None else [float(v) for v in a.ravel()]
            self.close(g["v"], want, f"pose {k}")
        self.assertTrue(all(hits.values()), hits)


# ------------------------------------------------------------------------------------ pose NMS, segmentation, presence


@needs_reference
class TestDetectionGatesParity(_Case):
    def test_duplicate_poses(self):
        rng = random.Random(6)
        cases, want = [], []
        for _ in range(1500):
            a = _pose(rng)
            off = rng.choice((0.0, 0.01, 0.03, 0.05, 0.08, 0.2))
            dx, dy = rng.uniform(-off, off), rng.uniform(-off, off)
            b = [tuple(_f32(v) for v in (p[0] + dx + rng.gauss(0, 0.004), p[1] + dy + rng.gauss(0, 0.004), p[2], p[3])) for p in a]
            extra = rng.random() < 0.5
            kept, _ = _reid.suppress_duplicate_poses([(2.0, (None, _lms(a), None)), (1.0, (None, _lms(b), None))], max_players=4,
                                                     expected_players=1 if extra else 2)
            want.append(len(kept) == 1)
            cases += [extra, *(v for p in (*a, *b) for v in p)]
        self.assertEqual(self.feed([6, len(want), *cases])["dup"], want)
        extras = [w for i, w in enumerate(want) if cases[i * 265]]
        plain = [w for i, w in enumerate(want) if not cases[i * 265]]
        for group in (extras, plain):
            self.assertIn(True, group)
            self.assertIn(False, group)

    def test_segmentation_ratio_and_confidence(self):
        rng = random.Random(7)
        seg = np.zeros((60, 80), np.float32)
        for y in range(60):
            for x in range(80):
                seg[y, x] = max(0.0, min(1.0, 0.5 + 0.6 * math.sin(x * 0.21) * math.cos(y * 0.17)))
        poses = [_pose(rng) for _ in range(300)]
        got = self.feed([7, *seg.ravel().tolist(), len(poses), *(v for p in poses for q in p for v in q)])["poses"]
        verdicts = set()
        for k, (g, p) in enumerate(zip(got, poses, strict=True)):
            mean, cov = _reid._torso_segmentation_human_ratio(_lms(p), seg)
            human = not (mean < 0.28 and cov < 0.25)       # tracker._extract_valid_candidates, acquiring
            verdicts.add(human)
            self.close(g["seg"], [mean, cov, human], f"pose {k}")
            j2 = _mask.extract_joints_2d(_lms(p), 1280, 800)
            self.close([g["conf"][j] for j in (0, 11, 13, 15, 12, 14, 16, 23, 25, 27, 24, 26, 28)],
                       [j2[j][2] for j in (3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18)], f"pose {k} confidence")
        self.assertEqual(verdicts, {True, False})


# --------------------------------------------------------------------------------------------------- silhouette


class _Seg:
    def __init__(self, a):
        self.a = a

    def numpy_view(self):
        return self.a


@needs_reference
class TestSilhouetteParity(_Case):
    def test_builder_sequences(self):
        rng = random.Random(8)
        for seed in range(4):
            builder = _mask.SilhouetteMaskBuilder()
            frames, want, hits = [], [], {"split": 0, "sparse": 0, "border": 0}
            cx = 0.4
            for k in range(40):
                reset = k == 20
                if reset:
                    builder.reset()
                cx += rng.gauss(0, 0.03)
                prob = np.zeros((60, 80), np.float32)
                if k not in (7, 8, 9, 10, 11):       # nobody: the EMA runs dry
                    for _ in range(6):
                        x, y, r = rng.uniform(cx - 0.15, cx + 0.15) * 80, rng.uniform(0, 60), rng.uniform(3, 9)
                        for gy in range(max(0, int(y - r)), min(60, int(y + r))):
                            for gx in range(max(0, int(x - r)), min(80, int(x + r))):
                                prob[gy, gx] = np.float32(rng.random())
                others = [cx + rng.choice((-1, 1)) * rng.uniform(0.02, 0.3) for _ in range(rng.choice((0, 1, 2, 3)))]
                crowded = rng.random() < 0.6

                def lm(x):
                    p = [types.SimpleNamespace(x=0.5, y=0.5, visibility=1.0)] * 33
                    p[11] = p[12] = types.SimpleNamespace(x=x, y=0.4, visibility=1.0)
                    return p

                fallback = []
                m = builder.build(_Seg(prob), lm(cx), 320, 240, lambda *_a, _f=fallback: _f.append(1) or np.zeros((240, 320), np.uint8),
                                  other_norm_lm=[lm(o) for o in others] or None, is_crowded=crowded, segmentation_mode="fast")
                want.append((not fallback, np.flatnonzero(m[::4, ::4]).tolist()))
                hits["split"] += bool(crowded and others)
                hits["sparse"] += bool(fallback)
                hits["border"] += bool(m[0].any() or m[-1].any() or m[:, 0].any())
                lit = np.flatnonzero(prob)
                frames += [reset, crowded, cx, len(others), *others, lit.size]
                for c in lit:
                    frames += [int(c), float(prob.flat[c])]
            got = self.feed([3, 40, *frames])
            for k, (g, (built, cells)) in enumerate(zip(got["frames"], want, strict=True)):
                self.assertEqual(g["built"], built, f"seed {seed} frame {k}")
                self.assertTrue(g["blocky"], "the refiner must keep the 4x4 blocks")
                self.assertEqual(g["cells"], cells, f"seed {seed} frame {k}")
            self.close(got["ema"], builder._seg_prob_ema.ravel().tolist(), "ema")
            self.assertTrue(all(hits.values()), hits)

    def test_crop_resampling_matches_cv2(self):
        """A 256-pixel crop of a 640x480 picture: cv2 resizes it to the 320x240 grid, then area-averages to 80x60."""
        rng = random.Random(10)
        crop = cv2.GaussianBlur(np.array([[rng.random() for _ in range(256)] for _ in range(256)], np.float32), (0, 0), 3)
        crop = np.clip((crop - 0.5) * 12 + 0.45, 0, 1).astype(np.float32)
        for x0, y0, side in ((64, 32, 256), (320, 200, 256), (-64, -32, 256), (64, 0, 512)):
            small = cv2.resize(crop, (side // 2, side // 2), interpolation=cv2.INTER_LINEAR)
            full = np.zeros((240 + 1024, 320 + 1024), np.float32)
            full[512 + y0 // 2:512 + (y0 + side) // 2, 512 + x0 // 2:512 + (x0 + side) // 2] = small
            full = full[512:752, 512:832]
            grid = cv2.resize(full, (80, 60), interpolation=cv2.INTER_AREA)
            got = self.feed([4, 256, 640, 480, x0, y0, side, *crop.ravel().tolist()])
            self.close(got["grid"], grid.ravel().tolist(), f"crop {x0},{y0},{side}", tol=2e-6)
            self.assertAlmostEqual(got["lit"], int((full >= 0.38).sum()), delta=2)


# ------------------------------------------------------------------------------------------ the tracker as a whole


class TestTrackerScenarios(_Case):
    """No reference needed: people with flat-coloured clothes walk through the real MultiBodyTracker."""
    FPS = 30.0
    OUT = (0, 0.5, 0.95, 0.95)       # person not in the room

    def _track(self, frames, limit=2):
        out = self.feed([8, limit, self.FPS, len(frames), *(v for f in frames for p in f for v in p)])["frames"]
        return [({b[0]: b[1:] for b in f["bodies"]}, f["n"]) for f in out]   # slot -> [id, x, live, wrist conf, px, right]

    @staticmethod
    def _p(x, shoulders=0.95, wrist=0.95):
        return (1, x, shoulders, wrist)

    def _duo(self, n, a=0.3, b=0.7):
        return [(self._p(a), self._p(b))] * n

    def test_exchanged_dancers_get_their_slots_back(self):
        frames = self._duo(60)
        meet = [(self._p(0.3 + 0.2 * k / 20), self._p(0.7 - 0.2 * k / 20)) for k in range(18)]
        frames += meet
        # the network's boxes come out of the hug on the other person: A leaves to the right, B to the left
        frames += [(self._p(b[1]), self._p(a[1])) for a, b in reversed(meet)]
        frames += [(self._p(0.7), self._p(0.3))] * 90
        out = self._track(frames)
        start, end = out[59][0], out[-1][0]
        self.assertEqual(set(start), {0, 1})
        self.assertEqual(set(end), {0, 1})
        for s in (0, 1):
            self.assertEqual(end[s][0], start[s][0], "same body id for the same person")
            self.assertAlmostEqual(end[s][1], 1.0 - start[s][1], delta=0.02, msg="the slot followed its person")
        self.assertTrue(all(set(b) == {0, 1} for b, _ in out[59:]), "nobody is lost on the way")

    def test_second_player_who_comes_back_first_is_still_the_second(self):
        a, b = self._p(0.36), self._p(0.62)
        out = self._track([(a, self.OUT)] * 30 + [(a, b)] * 90 + [(self.OUT, self.OUT)] * 24 + [(self.OUT, b)] * 15 + [(a, b)] * 120)
        first = next(bodies for bodies, _ in out[144:] if bodies)
        self.assertEqual(set(first), {1})
        end = out[-1][0]
        self.assertAlmostEqual(end[0][1], 0.36, delta=0.03)
        self.assertAlmostEqual(end[1][1], 0.62, delta=0.03)
        self.assertEqual(out[-1][1][2], 0, "nobody had to be exchanged")

    def test_audit_swaps_slot_state_when_the_association_followed_the_wrong_person(self):
        frames = self._duo(60)
        frames += [(self._p(0.7), self._p(0.3))] * 60   # A and B trade places between two frames
        out = self._track(frames)
        ids = {s: v[0] for s, v in out[59][0].items()}
        swaps = [k for k, (_, n) in enumerate(out) if n[2]]
        self.assertTrue(swaps, "the audit must fire")
        self.assertGreaterEqual(swaps[0], 60 + 18)
        self.assertEqual(out[-1][1][2], 1)
        self.assertAlmostEqual(out[70][0][0][1], 0.3, delta=0.02)
        for s, x in ((0, 0.7), (1, 0.3)):
            self.assertAlmostEqual(out[-1][0][s][1], x, delta=0.02)
            self.assertEqual(out[-1][0][s][0], ids[s])
        after = [b[0][1] for b, _ in out[swaps[0]:swaps[0] + 3]]
        self.assertTrue(all(abs(x - 0.7) < 0.02 for x in after), f"filters moved with the person, no glide: {after}")

    def test_implausible_pose_is_coasted_not_tracked(self):
        ok, bad = self._p(0.5), self._p(0.5, shoulders=0.10)
        out = self._track([(ok, self.OUT)] * 30 + [(bad, self.OUT)] * 8 + [(ok, self.OUT)] * 10 + [(bad, self.OUT)] * 30, limit=1)
        self.assertEqual(out[29][1][0], 0)
        for b, _ in out[30:38]:
            self.assertEqual(b[0][2], 0, "coasting, not live")
        self.assertEqual(out[45][0][0][2], 1)
        self.assertEqual(out[45][0][0][0], out[29][0][0][0], "same body after a coasted glitch")
        gone = next(k for k in range(48, 78) if not out[k][0])
        self.assertAlmostEqual((gone - 48) / self.FPS, 0.45, delta=0.05)

    def test_empty_room_needs_a_good_pose_unless_a_dancer_was_just_there(self):
        weak, ok = self._p(0.5, shoulders=0.30), self._p(0.5)
        for limit in (1, 2):
            out = self._track([(weak, self.OUT)] * 30 + [(ok, self.OUT)] * 10 + [(self.OUT, self.OUT)] * 30 + [(weak, self.OUT)] * 5, limit)
            self.assertTrue(all(not b for b, _ in out[:30]), "a weak pose does not start a track in an empty room")
            self.assertTrue(out[39][0])
            self.assertFalse(out[69][0])
            self.assertTrue(out[-1][0], "near where the dancer was lost it does")

    def test_presence_lowers_the_joint_confidence(self):
        out = self._track([(self._p(0.5), self.OUT)] * 20 + [(self._p(0.5, wrist=0.02), self.OUT)] * 40, limit=1)
        self.assertGreater(out[19][0][0][3], 0.9)
        self.assertLess(out[-1][0][0][3], 0.4)

    def test_touching_dancers_are_split_half_way(self):
        out = self._track(self._duo(40) + [(self._p(0.42), self._p(0.58))] * 20)
        left = out[-1][0][0]
        self.assertLess(left[5], 160 + 4)
        self.assertGreater(left[4], 1000)


if __name__ == "__main__":
    unittest.main()
