r"""
Multi-body tracking in LPSCamService (native/tracking/multi_body_tracker.hpp), end to end and piece by piece.

- The built LPSCamService.exe in synthetic mode (`--test-synthetic --test-synthetic-bodies=N`), on an ISOLATED IPC
  namespace (LPSCAM_IPC_NAMESPACE), read through PSCamera10.dll (API v2 calls, unchanged ABI) with the Python
  client: N=2 -> tracked_mask 0b11, mask values {0, 1, 2}, stable slots and body ids; N=4 path; N=1 under
  limit 1 (fallback) and under the shipping limit 4 (multi path); 3 people under limit 2 (at most 2 tracked, the
  detector stops at the limit); `--test-synthetic` (no tracker) unchanged; a body that leaves frees its slot.
- parity_cli goldens: `--feed-assign` (association, duplicate release, re-entry), `--feed-dup-release` and
  `--feed-plausibility` (checked against LegacyPSCam_Sensor/skalitz game_slots / player_reid when importable),
  `--feed-mask-compose` (ownership: compared with a numpy re-implementation of the body_mask.py anchor step + the
  C++ no-anchor rule; paint order: compared with player_slot.compose_player_index_mask when importable),
  `--feed-fallback` / `--feed-solo-detector` (1 person: tracker == the single-body loop rebuilt from the same
  components, with and without the detector; not a comparison with the pre-tracker binaries).

Never touches the PS4 Camera or the installed service: only build/ executables with a private namespace, and every
service run passes `--test-synthetic` (an older exe that ignores the newer flags still stays synthetic).
"""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import random
import secrets
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_native_service import _ensure_native_built  # noqa: E402
from tests.test_skalitz_parity import _build_parity_cli, _legacy_module  # noqa: E402


def _run_feed(exe: Path, flag: str, numbers) -> dict:
    text = " ".join(repr(float(v)) for v in numbers)
    proc = subprocess.run([str(exe), flag], input=text, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"{flag} failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())


# ----------------------------------------------------------------------------------------------------------------
# Synthetic service runs
# ----------------------------------------------------------------------------------------------------------------
class _SyntheticService:
    """Starts LPSCamService.exe with a private IPC namespace and opens one body-tracking client."""

    def __init__(self, native_dir: Path, args: list[str], extra_env: dict[str, str] | None = None):
        self.native_dir = native_dir
        self.args = args
        self.ns = f"mb_{secrets.token_hex(4)}"
        self.env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LPSCAM_ENERGY_")}
        self.env.update(extra_env or {})
        self.env["LPSCAM_IPC_NAMESPACE"] = self.ns
        self.env["LPSCAM_DLL_PATH"] = str(native_dir / "PSCamera10.dll")
        self.proc = None
        self.patch = None
        self.cam = None
        self.stderr = ""
        self._err_file = None

    def __enter__(self):
        from lpscam_sdk import LPSCamServiceBackend, query_service_status

        # --test-synthetic always: never let the service fall back to the real capture path (the PS4 Camera)
        args = self.args if "--test-synthetic" in self.args else ["--test-synthetic", *self.args]
        self._err_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", *args],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=self._err_file,
        )
        try:
            self.patch = mock.patch.dict(
                os.environ, {"LPSCAM_IPC_NAMESPACE": self.ns, "LPSCAM_DLL_PATH": self.env["LPSCAM_DLL_PATH"]}
            )
            self.patch.start()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and query_service_status() is None:
                time.sleep(0.05)
            self.cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
            if not self.cam.start():
                raise RuntimeError("synthetic LPSCamService did not accept the client")
            if not self.cam.enable_body_tracking(True):
                raise RuntimeError("body tracking did not start")
        except BaseException:
            self.__exit__(None, None, None)   # __exit__ does not run when __enter__ raises: stop the service
            raise
        return self

    def frames(self, seconds: float, until=None):
        """Collects (body_frame, mask) pairs for `seconds` (or until `until(frame)` is true)."""
        out = []
        dl = time.monotonic() + seconds
        while time.monotonic() < dl:
            bf = self.cam.read_body_frame(only_new=True)
            if bf is not None:
                m = self.cam.read_silhouette_mask(only_new=False)
                out.append((bf, None if m is None else m.copy()))
                if until is not None and until(bf):
                    break
            else:
                time.sleep(0.005)
        return out

    def __exit__(self, *exc):
        try:
            if self.cam is not None:
                self.cam.stop()
        finally:
            if self.patch is not None:
                self.patch.stop()
            if self.proc is not None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            if self._err_file is not None:
                self._err_file.seek(0)
                self.stderr = self._err_file.read()
                self._err_file.close()
        return False


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestSyntheticMultiBodyService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()

    def _steady(self, frames, mask_bits: int, n_min: int = 20):
        steady = [(bf, m) for bf, m in frames if bf["tracked_mask"] == mask_bits]
        self.assertGreaterEqual(len(steady), n_min, f"too few frames with tracked_mask={mask_bits:#b}")
        return steady

    def test_two_bodies_stable_slots_ids_and_mask(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2", "--log-body-timing"]) as svc:
            first = svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b11)
            self.assertTrue(first and first[-1][0]["tracked_mask"] == 0b11, "two bodies never acquired")
            frames = svc.frames(1.6)
        steady = self._steady(frames, 0b11)
        ids = {(b["slot"], b["body_id"]) for bf, _ in steady for b in bf["bodies"]}
        self.assertEqual(ids, {(0, 1), (1, 2)}, "slots / body ids changed across frames")
        for bf, _m in steady:
            self.assertEqual(bf["provider"], "Synthetic")
            self.assertEqual(len(bf["bodies"]), 2)
            b0, b1 = bf["bodies"]
            # slot 0 = the left person (acquired first on the same detector run), slot 1 = the right one
            self.assertLess(0.5 * (b0["bbox"][0] + b0["bbox"][2]), 0.5)
            self.assertGreater(0.5 * (b1["bbox"][0] + b1["bbox"][2]), 0.5)
            self.assertGreater(b1["depth_m"], b0["depth_m"])
            # inference_ms = sum of runs (2 ROIs x 1.5 ms, + 0.5 ms on detector frames)
            self.assertGreaterEqual(bf["inference_ms"], 3.0 - 1e-3)
        masks = [m for _, m in steady if m is not None]
        self.assertTrue(masks)
        for m in masks[-5:]:
            vals = set(int(v) for v in set(m.ravel().tolist()))
            self.assertEqual(vals, {0, 1, 2})
            self.assertGreater(int((m[:, :160] == 1).sum()), 1000)   # P1 on the left half
            self.assertGreater(int((m[:, 160:] == 2).sum()), 1000)   # P2 on the right half
            self.assertEqual(int((m[:, 160:] == 1).sum()), 0)
            self.assertEqual(int((m[:, :160] == 2).sum()), 0)
        self.assertIn("timing:", svc.stderr)
        self.assertIn("mode=multi-body", svc.stderr)

    def test_four_bodies_path(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=4"]) as svc:
            first = svc.frames(6.0, until=lambda bf: bf["tracked_mask"] == 0b1111)
            self.assertTrue(first and first[-1][0]["tracked_mask"] == 0b1111, "four bodies never acquired")
            frames = svc.frames(1.0)
        steady = self._steady(frames, 0b1111, n_min=10)
        ids = {(b["slot"], b["body_id"]) for bf, _ in steady for b in bf["bodies"]}
        self.assertEqual(len(ids), 4, f"unstable ids: {ids}")
        self.assertEqual(sorted(s for s, _ in ids), [0, 1, 2, 3])
        # Slot 0 = the person the full-frame search found first (nearest the centre: person 1 at x 0.375), the
        # detector adds the others in detection order -> persons 1, 0, 2, 3 in slots 0..3, one person per slot.
        centres = [0.5 * (b["bbox"][0] + b["bbox"][2]) for b in steady[-1][0]["bodies"]]
        self.assertEqual([round(c * 8) for c in centres], [3, 1, 5, 7])
        m = next(m for _, m in reversed(steady) if m is not None)
        self.assertEqual(set(int(v) for v in set(m.ravel().tolist())), {0, 1, 2, 3, 4})

    def test_one_body_through_tracker(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=1"]) as svc:
            svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b1)
            frames = svc.frames(1.0)
        steady = self._steady(frames, 0b1)
        for bf, _m in steady:
            self.assertEqual(len(bf["bodies"]), 1)
            self.assertEqual(bf["bodies"][0]["slot"], 0)
            self.assertEqual(bf["bodies"][0]["body_id"], 1)
        m = next(m for _, m in reversed(steady) if m is not None)
        self.assertEqual(set(int(v) for v in set(m.ravel().tolist())), {0, 1})

    def test_one_body_under_shipping_limit(self):
        """1 person, limit 4 (detector present): the shipping 1P configuration, i.e. the multi path."""
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=1", "--test-synthetic-phase-limit=4",
                                                 "--log-body-timing"]) as svc:
            t0 = time.monotonic()
            first = svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b1)
            acquired_after = time.monotonic() - t0
            frames = svc.frames(1.5)
        self.assertTrue(first and first[-1][0]["tracked_mask"] == 0b1, "the lone dancer was never acquired")
        # Full-frame search while nobody is tracked: the first published frames already carry the body
        self.assertLessEqual(sum(1 for bf, _ in first if bf["tracked_mask"] == 0), 3)
        self.assertLess(acquired_after, 2.0)
        self.assertTrue(all(bf["tracked_mask"] == 0b1 for bf, _ in frames), "lone dancer dropped")
        steady = self._steady(frames, 0b1)
        for bf, _m in steady:
            self.assertEqual([(b["slot"], b["body_id"]) for b in bf["bodies"]], [(0, 1)])
        m = next(m for _, m in reversed(steady) if m is not None)
        self.assertEqual(set(int(v) for v in set(m.ravel().tolist())), {0, 1})
        self.assertIn("limit 4", svc.stderr)
        self.assertIn("mode=multi-body", svc.stderr)

    def test_three_people_limit_two(self):
        """3 people under LPSCAM_MAX_PLAYERS=2 (a slow PC): never more than 2 tracked; the detector stops at the limit."""
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=3", "--test-synthetic-phase-limit=2",
                                                 "--log-body-timing"]) as svc:
            first = svc.frames(5.0, until=lambda bf: bin(bf["tracked_mask"]).count("1") == 2)
            frames = svc.frames(2.5)
        self.assertTrue(first and bin(first[-1][0]["tracked_mask"]).count("1") == 2, "two bodies never acquired")
        for bf, m in first + frames:
            self.assertLessEqual(bin(bf["tracked_mask"]).count("1"), 2)
            self.assertEqual(bf["tracked_mask"] & ~0b11, 0)
            if m is not None:
                self.assertLessEqual(int(m.max()), 2)
        steady = self._steady(frames, 0b11)
        ids = {(b["slot"], b["body_id"]) for bf, _ in steady for b in bf["bodies"]}
        self.assertEqual(ids, {(0, 1), (1, 2)})
        # --log-body-timing: once 2 are tracked, whole seconds go by without a detector run ("det=... x0")
        timing = [ln for ln in svc.stderr.splitlines() if "timing:" in ln]
        self.assertTrue(timing)
        self.assertTrue(any(" x0 " in ln for ln in timing), "detector kept running at the phase limit")

    def test_body_follows_its_video_frame_at_once(self):
        """The tracker wakes on the frame event. With Sleep(4) the median was a 15.6 ms timer tick, not ~2 ms."""
        best = float("inf")
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=1"], extra_env={"LPSCAM_BODY_HZ": "0"}) as svc:
            svc.frames(3.0, until=lambda bf: bf["tracked_mask"] == 1)
            for _ in range(4):   # the best second: a busy PC delays everything
                delays, end = [], time.monotonic() + 1.0
                while time.monotonic() < end:
                    bf = svc.cam.read_body_frame(only_new=False)
                    if bf is not None:
                        delays.append(time.perf_counter_ns() / 1e6 - bf["timestamp_us"] / 1e3)
                self.assertGreater(len(delays), 10)
                best = min(best, sorted(delays)[len(delays) // 2])
                if best < 9.0:
                    break
        self.assertLess(best, 9.0)

    def test_legacy_synthetic_unchanged(self):
        """`--test-synthetic` keeps the pre-tracker output: slot 0, body_id 1, mask {0,1}, 1.5 ms."""
        with _SyntheticService(self.native_dir, ["--test-synthetic"]) as svc:
            frames = svc.frames(1.5)
        steady = self._steady(frames, 0b1, n_min=10)
        for bf, _ in steady:
            self.assertEqual(len(bf["bodies"]), 1)
            b = bf["bodies"][0]
            self.assertEqual((b["slot"], b["body_id"]), (0, 1))
            self.assertAlmostEqual(bf["inference_ms"], 1.5, places=4)
        m = next(m for _, m in reversed(steady) if m is not None)
        self.assertEqual(set(int(v) for v in set(m.ravel().tolist())), {0, 1})
        self.assertGreater(int((m == 1).sum()), 1000)

    def _published_gaps_ms(self, extra_env=None):
        """Spacing of the published bodies, read through the real DLL."""
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2"], extra_env=extra_env) as svc:
            svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b11)
            frames = svc.frames(3.0)
        rows = [(bf["seq"], bf["timestamp_us"]) for bf, _ in frames]
        # Only neighbours in the service's own numbering: a poll this test missed is not a gap of the service
        gaps = [(b[1] - a[1]) / 1000.0 for a, b in zip(rows, rows[1:], strict=False) if b[0] - a[0] == 2]
        self.assertGreater(len(gaps), 30)
        return gaps, svc.stderr

    def test_bodies_are_published_at_the_rate_of_a_kinect(self):
        """Legacy Lab skips its update when two bodies are < 20 ms apart, so a faster source goes out at 30 Hz."""
        gaps, log = self._published_gaps_ms()
        self.assertGreater(min(gaps), 29.0)
        self.assertAlmostEqual(sorted(gaps)[len(gaps) // 2], 33.3, delta=3.0)
        self.assertIn("published body rate: 30 Hz", log)

    def test_body_rate_can_be_switched_off(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2"], extra_env={"LPSCAM_BODY_HZ": "0"}) as svc:
            svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b11)
            times, same = {}, 0
            with mmap.mmap(-1, 64, tagname=f"Local\\LPSCamVideo_{svc.ns}") as video:
                deadline = time.monotonic() + 8.0
                while same < 20 and time.monotonic() < deadline:
                    seq, ts = struct.unpack_from("<QQ", video, 16)
                    if not seq & 1 and struct.unpack_from("<Q", video, 16)[0] == seq:
                        times[seq] = ts
                    bf = svc.cam.read_body_frame(only_new=True)
                    if bf is not None and bf["source_video_seq"] in times:
                        self.assertEqual(bf["timestamp_us"], times[bf["source_video_seq"]])   # never blended
                        same += 1
                    time.sleep(0.001)
        self.assertGreaterEqual(same, 20)
        self.assertIn("LPSCAM_BODY_HZ=0", svc.stderr)

    def test_quality_drops_under_load_and_comes_back(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2", "--test-synthetic-load=45:4"]) as svc:
            got = svc.frames(8.5)
        log = [ln.split("quality level ")[1] for ln in svc.stderr.splitlines() if "quality level" in ln]
        self.assertEqual([ln[:6] for ln in log], ["0 -> 1", "1 -> 0"], svc.stderr[-1500:])
        self.assertTrue(all(bf["tracked_mask"] == 0b11 for bf, _ in got[-60:]))

    def test_quality_control_can_be_switched_off(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2", "--test-synthetic-load=45"],
                               {"LPSCAM_QUALITY_GOVERNOR": "0"}) as svc:
            svc.frames(3.5)
        self.assertNotIn("quality level", svc.stderr)
        self.assertIn("automatic quality: off", svc.stderr)

    def test_energy_shaping_default_profile_logged(self):
        """Limbs reach the game as measured: shaping made slow moves small and late, so it is off unless env asks."""
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2"]) as svc:
            self._steady(svc.frames(3.0, until=lambda bf: bf["tracked_mask"] == 0b11), 0b11, n_min=1)
        lines = [ln for ln in svc.stderr.splitlines() if "energy shaping:" in ln]
        self.assertEqual(len(lines), 1, svc.stderr)
        self.assertIn("[LPSCamBody] energy shaping: scale=1 fast_keep=0 z=1 deadzone=0deg (default)", lines[0])

    def test_energy_shaping_env_override_logged(self):
        env = {"LPSCAM_ENERGY_SCALE": "0.5", "LPSCAM_ENERGY_Z_SCALE": "7", "LPSCAM_ENERGY_DEADZONE_DEG": "abc"}
        with _SyntheticService(self.native_dir, ["--test-synthetic"], extra_env=env) as svc:
            self._steady(svc.frames(3.0, until=lambda bf: bf["tracked_mask"] == 0b1), 0b1, n_min=1)
        self.assertIn("[LPSCamBody] energy shaping: scale=0.5 fast_keep=0 z=1 deadzone=0deg (env)", svc.stderr)
        self.assertIn("ignoring LPSCAM_ENERGY_Z_SCALE='7'", svc.stderr)
        self.assertIn("ignoring LPSCAM_ENERGY_DEADZONE_DEG='abc'", svc.stderr)

    def test_skalitz_stage_switches_logged(self):
        """LPSCAM_SKALITZ_OFF / _ON switch single ported stages; an unknown name is reported, not fatal."""
        env = {"LPSCAM_SKALITZ_OFF": "wrist_flow, height_scale,bogus", "LPSCAM_SKALITZ_ON": "cross_trajectory"}
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2"], extra_env=env) as svc:
            self._steady(svc.frames(3.0, until=lambda bf: bf["tracked_mask"] == 0b11), 0b11, n_min=1)
        self.assertIn("skalitz stages: arm_guards=1 cross_trajectory=1 body_model=1 height_scale=0 depth_gain=1 "
                      "pitch_leveling=1 latency_lead=1 wrist_flow=0 stereo_rescue=1 leg_depth=1 arm_hold_limit=1",
                      svc.stderr)
        self.assertIn("unknown name 'bogus' in LPSCAM_SKALITZ_OFF", svc.stderr)

    def test_body_leaving_frees_and_zeroes_its_slot(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=2", "--test-synthetic-drop-after=1.5"]) as svc:
            first = svc.frames(5.0, until=lambda bf: bf["tracked_mask"] == 0b11)
            self.assertEqual(first[-1][0]["tracked_mask"], 0b11)
            after = svc.frames(4.0, until=lambda bf: bf["tracked_mask"] == 0b01)
            self.assertEqual(after[-1][0]["tracked_mask"], 0b01, "the slot of the body that left was not freed")
            tail = svc.frames(0.6)
        for bf, m in tail:
            self.assertEqual(bf["tracked_mask"], 0b01)
            self.assertEqual([b["slot"] for b in bf["bodies"]], [0])
            self.assertEqual(bf["bodies"][0]["body_id"], 1)
            if m is not None:
                self.assertEqual(int((m == 2).sum()), 0)


# ----------------------------------------------------------------------------------------------------------------
# parity_cli goldens
# ----------------------------------------------------------------------------------------------------------------
def _f32(v: float) -> float:
    """Quantized to 1/4096 so the value is exact in float32 (both sides see the same number)."""
    return round(v * 4096.0) / 4096.0


class _Lm:
    __slots__ = ("x", "y", "z", "visibility", "presence")

    def __init__(self, x, y, vis, pres):
        self.x, self.y, self.z, self.visibility, self.presence = x, y, 0.0, vis, pres


def _pose(cx: float, scale: float = 1.0, vis: float = 0.95, y0: float = 0.0, rng=None, jitter: float = 0.0):
    """33 landmarks (x, y, vis, pres) of an upright person centred at `cx` (the synthetic service pose)."""
    base = {i: (0.50, 0.20) for i in range(11)}
    base.update({
        11: (0.42, 0.34), 12: (0.58, 0.34), 13: (0.35, 0.46), 14: (0.65, 0.46), 15: (0.31, 0.56), 16: (0.69, 0.56),
        23: (0.45, 0.56), 24: (0.55, 0.56), 25: (0.44, 0.74), 26: (0.56, 0.74), 27: (0.44, 0.90), 28: (0.56, 0.90),
        29: (0.43, 0.92), 30: (0.57, 0.92), 31: (0.42, 0.92), 32: (0.58, 0.92),
    })
    for k in (17, 19, 21):
        base[k] = (0.30, 0.58)
    for k in (18, 20, 22):
        base[k] = (0.70, 0.58)
    out = []
    for i in range(33):
        x, y = base[i]
        jx = rng.uniform(-jitter, jitter) if rng else 0.0
        jy = rng.uniform(-jitter, jitter) if rng else 0.0
        out.append((_f32(cx + (x - 0.5) * scale + jx), _f32(y0 + 0.5 + (y - 0.5) * scale + jy), _f32(vis), _f32(vis)))
    return out


def _lms(pose):
    return [_Lm(*p) for p in pose]


@unittest.skipUnless(os.name == "nt", "Native Windows parity tests run on Windows")
class TestMultiBodyParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _build_parity_cli()

    # ---- plausibility gate vs player_reid._evaluate_plausibility ----
    def test_plausibility_gate_matches_python(self):
        reid = _legacy_module("skalitz.vision.player_reid")
        rng = random.Random(7)
        cases = []
        for k in range(160):
            pose = _pose(rng.uniform(0.2, 0.8), rng.uniform(0.15, 1.2), rng.uniform(0.3, 1.0),
                         rng.uniform(-0.2, 0.2), rng, rng.uniform(0.0, 0.12))
            pose = [(x, y, _f32(min(1.0, max(0.0, v * rng.uniform(0.2, 1.3)))) if rng.random() < 0.3 else v, p)
                    for x, y, v, p in pose]
            cases.append((pose, k % 2 == 0))
        nums = [len(cases), 640, 400]
        for pose, acq in cases:
            nums.append(1.0 if acq else 0.0)
            for p in pose:
                nums.extend(p)
        cpp = _run_feed(self.cli, "--feed-plausibility", nums)["results"]
        self.assertEqual(len(cpp), len(cases))
        n_ok = sum(1 for r in cpp if r["ok"])
        self.assertTrue(10 < n_ok < len(cases) - 10, f"degenerate case mix ({n_ok} ok)")
        # Golden: the synthetic service pose passes the strict acquiring gate
        golden = _run_feed(self.cli, "--feed-plausibility",
                           [1, 640, 400, 1.0] + [v for p in _pose(0.5) for v in p])["results"][0]
        self.assertTrue(golden["ok"])
        if reid is None or not hasattr(reid, "_evaluate_plausibility"):
            self.skipTest("LegacyPSCam_Sensor skalitz.vision.player_reid not importable")
        for (pose, acq), r in zip(cases, cpp, strict=True):
            ok, score, reason = reid._evaluate_plausibility(_lms(pose), 640, 400, acquiring=acq)
            self.assertEqual(r["ok"], bool(ok), f"acq={acq} python={reason}")
            if ok:
                self.assertAlmostEqual(r["score"], score, places=5)

    # ---- duplicate release vs game_slots._release_duplicate_slots ----
    def _dup_script(self):
        """Frames of (now, [(slot, present, coasting, depth, stereo, pose)])."""
        rng = random.Random(3)
        frames = []
        t = 0.0
        for k in range(60):
            t += 1.0 / 30.0
            entries = []
            # slot 0: a dancer; slot 1: a second pose on the same dancer from k = 10 on (jittered)
            entries.append((0, True, False, 2.0, True, _pose(0.40, 1.0, 0.95, 0.0, rng, 0.004)))
            if k >= 10:
                entries.append((1, True, k % 7 == 0, 2.05, True, _pose(0.41, 0.98, 0.9, 0.0, rng, 0.004)))
            # slot 2: separate dancer far right; slot 3: small partial pose inside slot 2 (k >= 30)
            entries.append((2, True, False, 2.6, True, _pose(0.78, 0.7, 0.95, 0.0, rng, 0.003)))
            if k >= 30:
                entries.append((3, True, False, 2.62 if k < 45 else 3.4, True,
                                _pose(0.78, 0.35, 0.95, 0.15, rng, 0.003)))
            frames.append((t, entries))
        return frames

    def test_duplicate_release_matches_python(self):
        frames = self._dup_script()
        nums = [len(frames)]
        for now, entries in frames:
            nums.extend([now, len(entries)])
            for slot, present, coasting, depth, stereo, pose in entries:
                nums.extend([slot, 1.0 if present else 0.0, 1.0 if coasting else 0.0, depth, 1.0 if stereo else 0.0, 0.0])
                for p in pose:
                    nums.extend(p)
        cpp = _run_feed(self.cli, "--feed-dup-release", nums)["released"]
        self.assertEqual(len(cpp), len(frames))
        flat = [(k, s) for k, rel in enumerate(cpp) for s in rel]
        # Golden: slot 1 (the second pose on slot 0) goes 0.3 s after it appeared; slot 3 (partial inside 2) too
        self.assertTrue(any(s == 1 for _, s in flat))
        self.assertTrue(any(s == 3 for _, s in flat))
        self.assertFalse(any(s in (0, 2) for _, s in flat))
        first_1 = min(k for k, s in flat if s == 1)
        self.assertGreaterEqual(frames[first_1][0] - frames[10][0], 0.3 - 1e-9)

        gs = _legacy_module("skalitz.engine.game_slots")
        if gs is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.engine.game_slots not importable")
        mixin = gs.TrackerGameSlotsMixin
        host = types.SimpleNamespace(
            DUP_REACH=mixin.DUP_REACH, DUP_RELEASE_S=mixin.DUP_RELEASE_S,
            DUP_PARTIAL_MAX_DZ_M=mixin.DUP_PARTIAL_MAX_DZ_M, _shoulder_centre=mixin._shoulder_centre,
        )
        py = []
        for now, entries in frames:
            slots = [types.SimpleNamespace(is_currently_tracked=False, last_norm_landmarks=None,
                                           reset=lambda **_k: None) for _ in range(4)]
            outs = [None] * 4
            stereo = all(e[4] for e in entries)
            for slot, present, coasting, depth, _st, pose in entries:
                slots[slot].is_currently_tracked = present
                slots[slot].last_norm_landmarks = _lms(pose)
                outs[slot] = types.SimpleNamespace(coasting=coasting, center_z=depth)
            res = mixin._release_duplicate_slots(host, slots, outs, now, stereo=stereo)
            py.append(sorted(i for i in range(4) if outs[i] is not None and res[i] is None))
        self.assertEqual(cpp, py)

    # ---- ownership + composition vs body_mask.py / player_slot.compose_player_index_mask ----
    def test_mask_ownership_and_compose(self):
        try:
            import numpy as np
            import cv2
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"numpy/cv2 unavailable: {exc}")
        h, w = 240, 320
        rng = np.random.default_rng(5)
        pose_a = _pose(0.35, 0.8)
        pose_b = _pose(0.62, 0.8)
        masks = []
        for cx in (0.35, 0.62):
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, (int(cx * w), 128), (48, 92), 0, 0, 360, 1, -1)
            m[10:20, 300:315] = 1          # stray blob, far from the landmarks
            m[200:203, 5:7] = 1            # tiny speck
            masks.append(m)
        masks[1][rng.random((h, w)) > 0.995] = 1   # sparse noise on B
        depth = (2.4, 1.9)   # B is nearer: it is painted last and owns the overlap
        nums = [2]
        for k, (pose, m) in enumerate(((pose_a, masks[0]), (pose_b, masks[1]))):
            nums.extend([k, depth[k]])
            for p in pose:
                nums.extend(p)
            nz = np.flatnonzero(m)
            nums.append(len(nz))
            nums.extend(nz.tolist())
        cpp = _run_feed(self.cli, "--feed-mask-compose", nums)
        out = np.zeros(h * w, np.uint8)
        for v, idx in cpp["painted"]:
            out[idx] = v
        out = out.reshape(h, w)

        def owned(pose, m):
            # body_mask.py build_exact anchor step + bbox +- 0.10 clip
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            anchor = np.zeros(n, bool)
            for x, y, vis, pres in pose:
                if min(vis, pres) < 0.25:
                    continue
                lx, ly = int(round(x * (w - 1))), int(round(y * (h - 1)))
                if 0 <= lx < w and 0 <= ly < h:
                    ys = np.clip(np.arange(ly - 4, ly + 5), 0, h - 1)
                    xs = np.clip(np.arange(lx - 4, lx + 5), 0, w - 1)
                    anchor[np.unique(labels[np.ix_(ys, xs)])] = True
            anchor[0] = False
            anchor &= stats[:, cv2.CC_STAT_AREA] >= 12
            keep = anchor[labels] if anchor.any() else m.astype(bool)
            xs = [p[0] for p in pose if p[2] >= 0.25]
            ys = [p[1] for p in pose if p[2] >= 0.25]
            import math
            x0, x1 = math.floor((min(xs) - 0.1) * w), math.ceil((max(xs) + 0.1) * w)
            y0, y1 = math.floor((min(ys) - 0.1) * h), math.ceil((max(ys) + 0.1) * h)
            box = np.zeros((h, w), bool)
            box[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
            return (keep & box).astype(np.uint8) * 255

        own = [owned(pose_a, masks[0]), owned(pose_b, masks[1])]
        ref = np.zeros((h, w), np.uint8)
        for k in sorted(range(2), key=lambda i: depth[i], reverse=True):
            ref[own[k] >= 64] = k + 1
        ps = _legacy_module("skalitz.engine.player_slot")
        if ps is not None and hasattr(ps, "compose_player_index_mask"):
            players = [types.SimpleNamespace(tracked=True, body_mask=own[k], center_z=depth[k], slot_index=k)
                       for k in range(2)]
            ref_py = ps.compose_player_index_mask(players, w, h)
            np.testing.assert_array_equal(ref, ref_py)
        np.testing.assert_array_equal(out, ref)
        self.assertEqual(int(out[10:20, 300:315].sum()), 0)   # stray blob dropped
        overlap = (own[0] > 0) & (own[1] > 0)
        self.assertTrue(overlap.any())
        self.assertTrue((out[overlap] == 2).all())            # nearer body owns the overlap

    def test_mask_ownership_without_anchor(self):
        """No component touches a landmark: the largest is kept when it has >= 60 px, else the mask is left alone."""
        try:
            import numpy as np
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"numpy unavailable: {exc}")
        h, w = 240, 320
        pose = _pose(0.5, 0.8)
        anchors = [(round(x * (w - 1)), round(y * (h - 1))) for x, y, v, p in pose if min(v, p) >= 0.25]

        def run(m):
            nz = np.flatnonzero(m)
            nums = [1, 0, 2.0] + [v for p in pose for v in p] + [len(nz)] + nz.tolist()
            out = np.zeros(h * w, np.uint8)
            for v, idx in _run_feed(self.cli, "--feed-mask-compose", nums)["painted"]:
                out[idx] = v
            return out.reshape(h, w)

        big = (slice(100, 113), slice(155, 166))     # 13 x 11 = 143 px, torso centre, inside the landmark box
        small = (slice(140, 145), slice(158, 163))   # 5 x 5 = 25 px
        for ys, xs in (big, small):
            for ax, ay in anchors:   # the blobs must not touch any 9x9 landmark patch
                self.assertFalse(ys.start - 4 <= ay < ys.stop + 4 and xs.start - 4 <= ax < xs.stop + 4)
        m = np.zeros((h, w), np.uint8)
        m[big] = 1
        m[small] = 1
        out = run(m)
        self.assertTrue((out[big] == 1).all())       # largest unanchored component (>= 60 px) kept
        self.assertEqual(int(out[small].sum()), 0)   # the others dropped
        m = np.zeros((h, w), np.uint8)
        m[small] = 1
        out = run(m)
        self.assertTrue((out[small] == 1).all())     # < 60 px: the mask is left alone

    # ---- 1P regression guard: one person -> the single-body loop (rebuilt from the same components) ----
    def _check_solo(self, res, seeds=0):
        self.assertEqual(res["seeds"], seeds)                 # otherwise full-frame / bbox crops only
        self.assertEqual(res["equal_frames"], res["frames"])  # slots + mask byte-equal (body_id aside)
        ids = res["ids"]
        self.assertEqual(ids[0], 1)
        self.assertEqual(sorted(set(ids)), [1, 2])            # lost (coast expired) and re-acquired -> new id
        self.assertEqual(ids, sorted(ids))

    def test_no_detector_equals_single_body_loop(self):
        res = _run_feed(self.cli, "--feed-fallback", [0])
        self.assertTrue(res["fallback"])
        self.assertEqual(res["detector_runs"], 0)
        self._check_solo(res)

    def test_empty_room_is_searched_less_often(self):
        res = _run_feed(self.cli, "--feed-empty-room", [0])
        self.assertGreaterEqual(res["in_view"], 29.0)
        self.assertGreaterEqual(res["just_left"], 25.0)
        self.assertLessEqual(res["empty"], 11.0)
        self.assertGreaterEqual(res["empty"], 6.0)
        self.assertTrue(0 <= res["found_after"] <= 12, res)

    def test_detector_present_one_person_equals_single_body_loop(self):
        """The shipping configuration (detector model installed, up to 4 people) with one dancer."""
        res = _run_feed(self.cli, "--feed-solo-detector", [0])
        self.assertFalse(res["fallback"])
        self.assertEqual(res["phase_limit"], 4)
        self.assertGreater(res["detector_runs"], 0)
        self._check_solo(res, seeds=1)   # the frame after the loss looks where the dancer was (kLookAgainS)

    def test_quality_level_never_touches_skeleton_or_silhouette(self):
        """parity_cli --test-quality-levels: the same scenes at level 0 and 1 (see quality_levels in parity_cli.cpp)."""
        for limit in (4, 2):
            res = _run_feed(self.cli, "--test-quality-levels", [limit])
            self.assertEqual(set(res), {"solo", "duo", "cross", "lost"})
            for scene, (zero, one) in res.items():
                with self.subTest(limit=limit, scene=scene):
                    self.assertGreater(zero["all_tracked"], 170)
                    self.assertEqual(one["equal"], one["frames"], "the bodies are those of level 0, byte for byte")
                    self.assertEqual((one["mask_diff"], one["wrong_chest"]), (0, 0))
                    self.assertLessEqual(one["detector_runs"], zero["detector_runs"])
        solo, lost = res["solo"], res["lost"]   # limit 2: the detector has nothing else to look for
        self.assertAlmostEqual(solo[1]["detector_runs"], solo[0]["detector_runs"] / 2, delta=2)
        self.assertLess(lost[1]["detector_runs"], lost[0]["detector_runs"] / 2)
        self.assertGreater(lost[1]["detector_runs"], 0, "a lost body is still searched for")

    def test_returning_dancer_gets_their_place_back(self):
        """
        parity_cli --test-return-places: [slots before leaving, 1 s after the return, 2 s after, 5 s after] per scene. The
        game ties player 1 to slot 0: a lone dancer who came back looking different used to land in slot 1 and scored
        nothing. With free slots left (limit 4) nobody may end up as player 3 either.
        """
        for limit in (4, 2):
            res = _run_feed(self.cli, "--test-return-places", [limit])
            with self.subTest(limit=limit):
                for scene in ("same", "other", "other_long", "moved"):
                    self.assertEqual(res[scene], [1] * 4, scene)
                for scene in ("duo_same", "duo_other", "left_2nd"):   # player 2 comes back as player 2, never 1 or 3
                    self.assertEqual(res[scene], [3, 2, 2, 2], scene)
                # Player 1 left while player 2 dances on. Whoever shows up where they were is them; elsewhere, somebody
                # unknown waits kReserveS for their place
                self.assertEqual(res["guest"], [3] * 4)
                self.assertEqual(res["guest_far"], [3, 2, 2, 3])

    def test_tracker_consumers_see_raw_confidence(self):
        """
        The published confidence hold must not leak into the tracker: during a 200 ms wrist dip (raw 0.2) the
        output keeps the held value while t.slot / last_live (mask ownership, duplicate release, re-entry) carry
        the raw one, as in the Python reference.
        """
        frames = _run_feed(self.cli, "--feed-tracker-raw-confidence", [0])["frames"]
        self.assertEqual(len(frames), 6)
        for f in frames:
            self.assertEqual(f["tracked"], 1)
            self.assertGreater(f["published"], 0.9)        # held across the dip
            self.assertLess(f["internal"], 0.5)            # tracker consumers: raw
            self.assertLess(f["last_live"], 0.5)

    # ---- tracker scenario: association, duplicate release, re-entry ----
    def test_assign_scenario_golden(self):
        """
        parity_cli --feed-assign: scripted scene, phase limit 3, A / B / C / E with distinct shirts (A at x 0.18,
        B 0.50, C 0.82, E = a stranger at C's place). The golden is the slot/id rule set of the plan. It holds with the
        detector called by the loop (0) and with the service's background detector, 1 and 3 frames late.
        """
        for late in (0, 1, 3):
            with self.subTest(detector_frames_late=late):
                res = _run_feed(self.cli, "--feed-assign", [late])
                self.assertEqual(res["waits"] == 0, late > 0, "a background detector never holds the body loop")
                self._check_assign_scenario(res)

    def _check_assign_scenario(self, res):
        frames = res["frames"]
        by_phase: dict[str, list] = {}
        for f in frames:
            by_phase.setdefault(f["phase"], []).append(f)

        def slots(f):
            return {b["slot"]: b["body_id"] for b in f["bodies"]}

        # solo: A acquired on the second detector hit, slot 0 / id 1
        self.assertEqual(slots(by_phase["solo"][-1]), {0: 1})
        self.assertLessEqual(next(f["k"] for f in frames if f["tracked_mask"]), 2)
        # trio: B (higher score) then C confirmed on the same detector run -> lowest free slots 1 and 2
        self.assertEqual(slots(by_phase["trio"][-1]), {0: 1, 1: 2, 2: 3})
        # dup: B walks onto A -> one person followed by two slots -> the newer slot (1) is released after 0.3 s
        dup = by_phase["dup"]
        rel = [f for f in dup if f["released"]]
        self.assertEqual([f["released"] for f in rel], [[1]])
        # B's script: x = 0.50 -> 0.19 over frames 120..150; one person once shoulder centres are < 0.06 apart
        # (max(0.06, 0.6 * shoulder width 0.096)), i.e. |x_B - 0.18| < 0.06
        def x_b(k):
            return 0.50 + (0.19 - 0.50) * min(1.0, (k - 120) / 30.0)
        same_since = next(f for f in dup if abs(x_b(f["k"]) - 0.18) < 0.06)
        self.assertGreaterEqual(rel[0]["t"] - same_since["t"], 0.3 - 1e-6)
        self.assertLess(rel[0]["t"] - same_since["t"], 0.3 + 0.2)
        self.assertEqual(slots(dup[-1]), {0: 1, 2: 3})
        # apart: B back at x 0.5 -> re-acquired in the lowest free slot with a new id (monotonic)
        self.assertEqual(slots(by_phase["apart"][-1]), {0: 1, 1: 4, 2: 3})
        # away: B and C leave -> coasting expires, both slots freed and zeroed (memories kept)
        self.assertEqual(slots(by_phase["away"][-1]), {0: 1})
        self.assertEqual(by_phase["away"][-1]["tracked_mask"], 0b001)
        # stranger: E (other shirt) shows up 2 s later exactly where C was lost -> C's slot, with a new id
        self.assertEqual(slots(by_phase["stranger"][-1]), {0: 1, 2: 5})
        self.assertEqual(slots(by_phase["e_leaves"][-1]), {0: 1})
        # reentry: C returns where E was lost -> slot 2 again, not the lowest free slot 1
        self.assertEqual(slots(by_phase["reentry"][-1]), {0: 1, 2: 6})
        # A keeps slot 0 / id 1 the whole run; ids only ever grow
        self.assertTrue(all(slots(f).get(0) == 1 for f in frames[2:]))
        ids = [a["body_id"] for a in res["acquisitions"]]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6])

    def test_background_detector_hands_over_each_result_once(self):
        """parity_cli --test-background-detector: BackgroundDetector with a detector that takes 60 ms."""
        r = _run_feed(self.cli, "--test-background-detector", [0])
        pending = r["pending"]
        self.assertEqual((r["idle"], r["early"], r["twice"]), (pending,) * 3)
        self.assertEqual((r["started"], r["again"]), (1, 0), "one run at a time")
        self.assertLess(r["caller_ms"], 30.0, "the body loop never waits for the 60 ms run")
        self.assertEqual((r["first"], r["first_score"], r["first_ms"]), (1, 1, 60))
        self.assertEqual(r["uncollected"], 0, "a finished run is collected before the next one")
        self.assertEqual((r["resized"], r["stale"]), (pending, pending), "another mode or an old picture: dropped")
        self.assertEqual((r["after_drop"], r["fresh"]), (1, 1))
        self.assertEqual((r["bad_frame"], r["after_bad"]), (0, 1), "a frame it cannot use leaves it free")
        self.assertLess(r["end_ms"], 500.0)
        self.assertEqual((r["runs"], r["prepared"]), (5, 6))

if __name__ == "__main__":
    unittest.main()
