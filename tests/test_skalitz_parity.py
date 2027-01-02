"""
Python-vs-C++20 Numerical Parity Tests for the Skalitz Tracking Engine (`native/skalitz_cpp/`).

Compiles the standalone C++20 parity harness (`skalitz_parity_cli.exe` via `ziglang`)
and verifies exact agreement against:
  1. Analytical / golden physical invariants (always runs standalone in CI)
  2. Live Python `LegacyPSCam_Sensor/skalitz/` reference modules when present side-by-side
"""
from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
SKALITZ_CPP_DIR = ROOT_DIR / "native" / "skalitz_cpp"
LEGACY_SENSOR_DIR = ROOT_DIR.parent / "LegacyPSCam_Sensor"
# Optional override of where skalitz_parity_cli.exe is built (keeps parallel runs out of build/native)
PARITY_OUT_DIR_ENV = "LPSCAM_PARITY_OUT_DIR"


def _parity_out_dir() -> Path:
    override = os.environ.get(PARITY_OUT_DIR_ENV, "").strip()
    return Path(override) if override else ROOT_DIR / "build" / "native"


def _legacy_stereo_has_eye_order() -> bool:
    """True when the Python reference stereo matcher maps PS4 eye labels (geometric_stereo_eye)."""
    src = LEGACY_SENSOR_DIR / "skalitz" / "vision" / "stereo_matcher.py"
    try:
        return "def geometric_stereo_eye" in src.read_text(encoding="utf-8")
    except OSError:
        return False


def _stereo_fixture_pair(width: int = 640, height: int = 400, true_disp: int = 20, v_off: int = 2):
    """
    numpy copy of parity_cli.cpp stereo_fixture (camera order): returns ("left" band, "right" band) mono
    images where the "right" band is the geometric left camera (u_left = u_right - d, v_left = v_right + v_off).
    """
    import numpy as np

    def tex(x: "np.ndarray", y: "np.ndarray") -> "np.ndarray":
        mask = np.uint64(0xFFFFFFFF)
        xu = x.astype(np.int64).astype(np.uint64) & mask
        yu = y.astype(np.int64).astype(np.uint64) & mask
        h = (xu * np.uint64(374761393) + yu * np.uint64(668265263)) & mask
        h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & mask
        wave = np.trunc(90.0 * np.sin(x * 0.23) * np.cos(y * 0.19)).astype(np.int64)
        noise = ((h >> np.uint64(24)) & np.uint64(0x7F)).astype(np.int64)
        return np.clip(110 + wave + (noise - 64), 10, 245).astype(np.uint8)

    ys, xs = np.mgrid[0:height, 0:width]
    right = tex(xs, ys)
    sx = xs + true_disp
    sy = ys - v_off
    inside = (sx >= 0) & (sy >= 0) & (sx < width) & (sy < height)
    left = np.full((height, width), 32, dtype=np.uint8)
    left[inside] = tex(sx[inside], sy[inside])
    return left, right


def _run_cli_feed(exe: Path, flag: str, numbers) -> dict:
    """Runs a `--feed-*` mode with the given numbers on stdin (repr() keeps every double exact)."""
    text = " ".join(repr(float(v)) for v in numbers)
    proc = subprocess.run([str(exe), flag], input=text, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"{flag} failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())


# Top-level module names that exist in both repos: LegacyPSCam_Sensor's skalitz package imports its own
# `version` at import time, while the SDK tests import the SDK's `ui` and `version`.
_SHARED_TOP_LEVEL = ("ui", "version")


def _is_shared(module_name: str) -> bool:
    return module_name.split(".", 1)[0] in _SHARED_TOP_LEVEL


@contextlib.contextmanager
def _legacy_import_scope():
    """Puts LegacyPSCam_Sensor first on sys.path only while importing a reference module.

    The SDK's own `ui` / `version` entries in sys.modules are set aside during the import and restored after,
    so a later SDK test in the same process (e.g. test_sdk_ui under `unittest discover`) does not get
    LegacyPSCam_Sensor's packages of the same name.
    """
    saved_path = list(sys.path)
    saved_modules = {k: v for k, v in sys.modules.items() if _is_shared(k)}
    for k in saved_modules:
        del sys.modules[k]
    sys.path.insert(0, str(LEGACY_SENSOR_DIR))
    try:
        yield
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if _is_shared(k)]:
            del sys.modules[k]
        sys.modules.update(saved_modules)


def _legacy_module(name: str):
    """Imports a Python reference module from LegacyPSCam_Sensor, or returns None when it is not available."""
    if not (LEGACY_SENSOR_DIR / "skalitz").is_dir():
        return None
    try:
        with _legacy_import_scope():
            return importlib.import_module(name)
    except Exception:  # noqa: BLE001 - any import failure means "reference not available"
        return None


# Kinect v2 joint -> BlazePose landmark used by the C++ engine (None: derived midpoint / not a landmark)
K2LM = {
    3: 0, 4: 11, 5: 13, 6: 15, 7: 19, 8: 12, 9: 14, 10: 16, 11: 20,
    12: 23, 13: 25, 14: 27, 15: 31, 16: 24, 17: 26, 18: 28, 19: 32,
    21: 17, 22: 21, 23: 18, 24: 22,
}


def _mirror(v):
    """C++ world landmarks (x image-right, +Y up) <-> Python Kinect frame: the same point mirrored on X."""
    return (-v[0], v[1], v[2])


def _kinect_from_lm33(pose33):
    """Builds the 25-joint Kinect skeleton (Python reference input) from a 33-landmark C++ world pose."""
    def mid(a, b):
        return tuple(0.5 * (pose33[a][k] + pose33[b][k]) for k in range(3))

    hip_c = mid(23, 24)
    sh_c = mid(11, 12)
    out = [None] * 25
    for k, j in K2LM.items():
        x, y, z = _mirror(pose33[j][:3])
        out[k] = (x, y, z, pose33[j][3])
    out[0] = (*_mirror(hip_c), min(pose33[23][3], pose33[24][3]))
    out[20] = (*_mirror(sh_c), min(pose33[11][3], pose33[12][3]))
    sm = tuple(hip_c[k] + 0.52 * (sh_c[k] - hip_c[k]) for k in range(3))
    out[1] = (*_mirror(sm), out[0][3])
    out[2] = (*_mirror(tuple(0.7 * sh_c[k] + 0.3 * pose33[0][k] for k in range(3))), out[20][3])
    return out


def _base_pose33():
    """Hip-centred C++ world pose (same as parity_cli.cpp fixture_pose::world_pose), conf 0.95."""
    p = [[0.0, 0.62, -0.04, 0.95] for _ in range(33)]

    def put(j, x, y, z):
        p[j] = [x, y, z, 0.95]

    put(0, 0.0, 0.65, -0.03)
    put(11, 0.18, 0.50, 0.02); put(12, -0.18, 0.50, 0.02)
    put(13, 0.25, 0.28, -0.15); put(14, -0.25, 0.28, -0.15)
    put(15, 0.28, 0.05, -0.25); put(16, -0.28, 0.05, -0.25)
    put(19, 0.29, -0.04, -0.28); put(20, -0.29, -0.04, -0.28)
    put(17, 0.31, -0.02, -0.27); put(18, -0.31, -0.02, -0.27)
    put(21, 0.26, -0.01, -0.29); put(22, -0.26, -0.01, -0.29)
    put(23, 0.10, 0.0, 0.0); put(24, -0.10, 0.0, 0.0)
    put(25, 0.10, -0.45, -0.06); put(26, -0.10, -0.45, -0.06)
    put(27, 0.10, -0.88, 0.05); put(28, -0.10, -0.88, 0.05)
    put(29, 0.10, -0.92, 0.09); put(30, -0.10, -0.92, 0.09)
    put(31, 0.10, -0.93, -0.06); put(32, -0.10, -0.93, -0.06)
    return p


def _dancing_sequence(n: int, seed: int, jitter: float = 0.0):
    """Deterministic 33-landmark dance: arms and legs swing, plus optional per-joint jitter."""
    rng = random.Random(seed)
    base = _base_pose33()
    frames = []
    for t in range(n):
        pose = [list(j) for j in base]
        a = 0.9 * math.sin(0.21 * t)
        b = 0.7 * math.sin(0.17 * t + 1.0)
        for side, sh, el, wr, hand in ((1.0, 11, 13, 15, (17, 19, 21)), (-1.0, 12, 14, 16, (18, 20, 22))):
            ang = a if side > 0 else b
            sx, sy, sz = pose[sh][:3]
            ex, ey, ez = sx + side * 0.27 * math.sin(ang), sy - 0.27 * math.cos(ang), sz - 0.05 * math.sin(0.3 * t)
            fore = ang + 0.6 * math.sin(0.13 * t + side)
            wx, wy, wz = ex + side * 0.25 * math.sin(fore), ey - 0.25 * math.cos(fore), ez - 0.08 * math.cos(0.2 * t)
            d = (wx - base[wr][0], wy - base[wr][1], wz - base[wr][2])
            pose[el][:3] = [ex, ey, ez]
            pose[wr][:3] = [wx, wy, wz]
            for h in hand:
                pose[h][:3] = [base[h][0] + d[0], base[h][1] + d[1], base[h][2] + d[2]]
        for kn, ak, ft, hip, ph in ((25, 27, 31, 23, 0.0), (26, 28, 32, 24, 2.0)):
            lift = 0.35 * max(0.0, math.sin(0.15 * t + ph))
            hx, hy, hz = pose[hip][:3]
            kx, ky, kz = hx, hy - 0.45 * math.cos(lift), hz - 0.45 * math.sin(lift)
            pose[kn][:3] = [kx, ky, kz]
            pose[ak][:3] = [kx, ky - 0.43, kz + 0.02]
            pose[ft][:3] = [kx, ky - 0.48, kz - 0.09]
        if jitter > 0.0:
            for j in range(33):
                for k in range(3):
                    pose[j][k] += rng.uniform(-jitter, jitter) * (1.0 + 0.5 * (j % 3))
        frames.append(pose)
    return frames


def _pose_numbers(pose33):
    out = []
    for j in pose33:
        out.extend((j[0], j[1], j[2], j[3]))
    return out


def _build_parity_cli() -> Path:
    out_dir = _parity_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / "skalitz_parity_cli.exe"
    src = SKALITZ_CPP_DIR / "parity_cli.cpp"
    native = ROOT_DIR / "native"
    headers = [p for d in ("skalitz_cpp", "skalitz_cpp/parity", "tracking", "common", "include")
               for p in (native / d).glob("*.h*")]
    newest = max(p.stat().st_mtime for p in [src, *headers])
    if exe.is_file() and exe.stat().st_mtime >= newest:
        return exe

    cmd = [
        sys.executable,
        "-m",
        "ziglang",
        "c++",
        "-target",
        "x86_64-windows-gnu",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-static-libgcc",
        "-static-libstdc++",
        f"-I{ROOT_DIR / 'native' / 'include'}",
        f"-I{SKALITZ_CPP_DIR}",
        str(src),
        "-o",
        str(exe),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to compile skalitz_parity_cli.exe:\n{proc.stderr}")
    return exe


def parity_exe() -> Path:
    """The CLI for the tests/test_port_*.py modules: LPSCAM_PORT_EXE, else built here when it is out of date."""
    override = os.environ.get("LPSCAM_PORT_EXE", "").strip()
    return Path(override) if override else _build_parity_cli()


def _run_cli(exe: Path, flag: str) -> dict:
    proc = subprocess.run([str(exe), flag], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError(f"{flag} failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout.strip())


@unittest.skipUnless(os.name == "nt", "Native Windows Skalitz C++20 parity tests run on Windows")
class TestSkalitzCppParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _build_parity_cli()

    def test_hand_anchor_exact_parity(self):
        cpp = _run_cli(self.cli, "--test-hand-anchor")
        # Weak conf (<0.30) -> pure forearm extrapolation (0.30 + 0.12 = 0.42)
        self.assertAlmostEqual(cpp["weak"][0], 0.42, places=4)
        self.assertAlmostEqual(cpp["weak"][1], 0.0, places=4)
        self.assertAlmostEqual(cpp["weak"][3], 0.95, places=4)
        # Over-stretched hand -> clamped to max_len (0.12 * 1.35 = 0.162 -> 0.462)
        self.assertAlmostEqual(cpp["stretch"][0], 0.462, places=4)
        # Backward fold (align = -1.0) -> pulled back to extrapolated (0.42)
        self.assertAlmostEqual(cpp["fold"][0], 0.42, places=4)
        # Clean high-conf hand -> preserved near (0.30 + 0.12*cos(30), 0.12*sin(30))
        self.assertAlmostEqual(cpp["clean"][0], 0.30 + 0.12 * math.cos(math.radians(30.0)), places=4)
        self.assertAlmostEqual(cpp["clean"][1], 0.12 * math.sin(math.radians(30.0)), places=4)

        # Cross-check live against Python LegacyPSCam_Sensor/skalitz when present
        if (LEGACY_SENSOR_DIR / "skalitz" / "kinematics" / "pose_filters.py").is_file():
            with _legacy_import_scope():
                from skalitz.kinematics.pose_filters import HandAnchorFilter

            py_filter = HandAnchorFilter(hand_length=0.12)
            base = [(0.0, 0.0, 0.0, 0.95)] * 25
            base[5] = (0.0, 0.0, 0.0, 0.95)
            base[6] = (0.30, 0.0, 0.0, 0.95)

            for key, hd in (
                ("weak", (0.10, 0.50, 0.20, 0.10)),
                ("stretch", (0.65, 0.0, 0.0, 0.95)),
                ("fold", (0.18, 0.0, 0.0, 0.90)),
                ("clean", (0.30 + 0.12 * math.cos(math.radians(30.0)), 0.12 * math.sin(math.radians(30.0)), 0.0, 0.92)),
            ):
                j = list(base)
                j[7] = hd
                py_res = py_filter.apply(j)[7]
                for axis in range(4):
                    self.assertAlmostEqual(cpp[key][axis], py_res[axis], places=4, msg=f"HandAnchor mismatch on {key}[{axis}]")

    def test_energy_meter_scaler_and_root_sway_parity(self):
        cpp = _run_cli(self.cli, "--test-energy")
        # adaptive_energy_scale curve: 0.5 at 0.3 m/s, 0.65 at 1.3 m/s, 0.80 at 2.5 m/s
        self.assertAlmostEqual(cpp["scale"][0], 0.50, places=5)
        self.assertAlmostEqual(cpp["scale"][1], 0.65, places=5)
        self.assertAlmostEqual(cpp["scale"][2], 0.80, places=5)
        # RootSwayFilter damps +-10mm alternating wobble strongly
        self.assertLess(abs(cpp["root_sway_x"]), 0.005)
        # Right shoulder swinging at 3.6 rad/s produces real arms energy & ~0 legs energy
        self.assertGreater(cpp["sr_rad_s"], 2.8)
        self.assertGreater(cpp["arms_energy"], 0.11)
        self.assertLess(cpp["legs_energy"], 0.01)

        if (LEGACY_SENSOR_DIR / "skalitz" / "kinematics" / "energy_scale.py").is_file():
            with _legacy_import_scope():
                from skalitz.kinematics.energy_scale import RootSwayFilter, adaptive_energy_scale

            self.assertAlmostEqual(cpp["scale"][0], adaptive_energy_scale(0.3, 0.5), places=5)
            self.assertAlmostEqual(cpp["scale"][1], adaptive_energy_scale(1.3, 0.5), places=5)
            self.assertAlmostEqual(cpp["scale"][2], adaptive_energy_scale(2.5, 0.5), places=5)

            py_rsf = RootSwayFilter()
            py_j = None
            for i in range(20):
                x = 0.01 if (i % 2 == 0) else -0.01
                joints = [(x, 0.0, 2.0, 0.95)] * 25
                py_j = py_rsf.apply(joints, 1.0 / 30.0)
            self.assertAlmostEqual(cpp["root_sway_x"], py_j[0][0], places=5)

    def test_stereo_triangulation_accuracy_and_vertical_autocalib(self):
        cpp = _run_cli(self.cli, "--test-stereo")
        self.assertTrue(cpp["has_stereo"])
        self.assertGreaterEqual(cpp["matched_count"], 7)
        # True disparity = 20.0 px -> Z = 1.63815 m; C++ ZNCC + parabolic fit must be within < 1 cm!
        self.assertAlmostEqual(cpp["torso_depth_m"], cpp["expected_depth_m"], delta=0.015)
        self.assertAlmostEqual(cpp["wrist_disp_px"], 20.0, delta=0.25)
        # Camera eye order: the "right" band is the geometric left camera, so disparity is positive
        self.assertGreater(cpp["wrist_disp_px"], 0.0)
        # Dynamic epipolar offset must move toward true +2.0 px offset
        self.assertGreater(cpp["vert_offset_px"], 0.3)
        # Frames 2..4 have fresh disparity priors: every such joint must match inside the narrow band.
        # A wrong-side band would silently fall back to the full band (same disparity), so check it here.
        self.assertGreater(cpp["narrow_hits"], 0)
        self.assertEqual(cpp["narrow_misses"], 0, msg=f"narrow band fell back to the full band: {cpp}")

    def test_stereo_fractional_landmarks_have_no_rounding_bias(self):
        cpp = _run_cli(self.cli, "--test-stereo")
        # Landmarks between pixels (+0.37, +0.29 px): disparity is measured against the integer template
        # centre, so it must stay at the true 20 px (the old float-landmark reference gave a 0.37 px bias).
        self.assertTrue(cpp["frac_has_stereo"])
        self.assertGreaterEqual(cpp["frac_matched_count"], 7)
        self.assertTrue(cpp["frac_wrist_valid"])
        self.assertLess(abs(cpp["frac_wrist_disp_px"] - 20.0), 0.1)
        self.assertLess(cpp["frac_max_disp_err_px"], 0.1)
        self.assertAlmostEqual(cpp["frac_torso_depth_m"], cpp["expected_depth_m"], delta=0.015)

    def test_stereo_fast_search_and_repeating_cloth(self):
        cpp = _run_cli(self.cli, "--test-stereo-cloth")
        self.assertTrue(cpp["same_joints"])
        self.assertGreaterEqual(cpp["matched"], 24)
        self.assertLess(cpp["worst_px"], 1e-6)
        self.assertEqual(cpp["striped_matched"], 0)   # no depth is better than a wrong one

    def test_stereo_swapped_eye_order_is_not_triangulated(self):
        cpp = _run_cli(self.cli, "--test-stereo-swapped")
        # Old (swapped) geometry must not produce the true depth with the default eye order. The texture has
        # a periodic term that can give false ZNCC peaks, so has_stereo alone is not required to be false.
        self.assertTrue(
            (not cpp["has_stereo"]) or abs(cpp["torso_depth_m"] - cpp["expected_depth_m"]) > 0.15,
            msg=f"swapped pair triangulated to the true depth: {cpp}",
        )
        # With primary_is_geometric_left = false the same pair is the right geometry again
        self.assertTrue(cpp["flipped_has_stereo"])
        self.assertAlmostEqual(cpp["flipped_torso_depth_m"], cpp["expected_depth_m"], delta=0.015)

    def test_stereo_cross_check_against_python_eye_order(self):
        if not _legacy_stereo_has_eye_order():
            self.skipTest("LegacyPSCam_Sensor stereo_matcher.py has no geometric_stereo_eye (eye-order fix not present)")
        try:
            import numpy as np  # noqa: F401
            import cv2  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"numpy/cv2 unavailable for the Python stereo reference: {exc}")
        with _legacy_import_scope():
            from skalitz.vision.stereo_matcher import StereoDepthEngine, geometric_stereo_eye

        cpp = _run_cli(self.cli, "--test-stereo")
        left_band, right_band = _stereo_fixture_pair()
        h, w = right_band.shape
        # Torso joints in Kinect v2 ids (Head, ShoulderLeft, ShoulderRight, HipLeft, HipRight), same pixels as the CLI
        joints = {
            3: (0.45 * w, 0.25 * h, 0.95),
            4: (0.40 * w, 0.40 * h, 0.95),
            8: (0.50 * w, 0.40 * h, 0.95),
            12: (0.42 * w, 0.65 * h, 0.95),
            16: (0.48 * w, 0.65 * h, 0.95),
        }
        eye = geometric_stereo_eye("right")
        self.assertEqual(eye, "left")
        # BlazePose ("right" band) is the geometric left camera -> it is rect_left for the Python engine
        engine = StereoDepthEngine()
        res = {}
        for _ in range(4):
            res = engine.triangulate_sparse_joints(right_band, left_band, joints, primary_eye=eye)
        self.assertGreaterEqual(len(res), 3)
        py_z = sorted(v[2] for v in res.values())[len(res) // 2]
        self.assertAlmostEqual(py_z, cpp["torso_depth_m"], delta=0.02)

    def test_imm_kalman_jitter_outlier_and_fast_move(self):
        cpp = _run_cli(self.cli, "--test-imm")
        # IMM + jitter radius must cut alternating stationary jitter by > 65%
        self.assertLess(cpp["out_jitter_sum"], cpp["raw_jitter_sum"] * 0.35)
        # 1-frame 0.70 m glitch spike must be strongly rejected (< 0.15 m deflection)
        self.assertLess(cpp["spike_jump"], 0.15)
        # Sustained 1.8 m/s punch must track accurately (< 0.07 m lag)
        self.assertLess(cpp["fast_final_err"], 0.07)

    # ------------------------------------------------------------------------------------------------ F3: limb depth

    def test_limb_depth_fusion_core_matches_python(self):
        calibration = _legacy_module("skalitz.kinematics.calibration")
        rng = random.Random(7)
        frames = []
        for t in range(60):
            dt = (1.0 / 30.0, 1.0 / 60.0, 0.05)[t % 3]
            ref = 2.0 + 0.05 * math.sin(0.2 * t)
            has_ref = t not in (12, 13)
            origin = 0.01 * math.sin(0.3 * t)
            limbs = []
            for i in range(4):
                net = origin - 0.10 - 0.04 * i + 0.03 * math.sin(0.4 * t + i)
                valid = (t + i) % 5 != 0
                z = ref - 0.18 + 0.03 * i + 0.02 * math.sin(1.1 * t + 2 * i) + rng.uniform(-0.01, 0.01)
                if t == 30 and i == 1:
                    z = ref + 0.70          # inside the gates but far from both sources: down-weighted
                if t == 35 and i == 2:
                    z = ref - 1.20          # outside the relative gate: ignored
                if t == 40 and i == 3:
                    z = 5.0                 # beyond 4.5 m: ignored
                conf = 0.55 + 0.4 * abs(math.cos(0.7 * t + i))
                limbs.append((net, valid, z, conf))
            frames.append((dt, ref, has_ref, origin, 0.9, limbs))
        nums = [len(frames)]
        for dt, ref, has_ref, origin, gain, limbs in frames:
            nums += [dt, ref, 1.0 if has_ref else 0.0, origin, gain]
            for net, valid, z, conf in limbs:
                nums += [net, 1.0 if valid else 0.0, z, conf]
        cpp = _run_cli_feed(self.cli, "--feed-limb-fusion", nums)["frames"]
        self.assertEqual(len(cpp), len(frames))
        # Standalone invariants: the variance never exceeds the prior, sigma only on frames with a reading
        for t, fr in enumerate(cpp):
            for i in range(4):
                self.assertLessEqual(fr["var"][i], 0.12 ** 2 + 1e-12)
                if not frames[t][2]:
                    self.assertEqual(fr["sigma"][i], -1.0)
        if calibration is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.calibration not importable")
        calib = calibration.SkeletonCalibrator()
        joint_ids = (5, 6, 9, 10)
        for t, (dt, ref, has_ref, origin, gain, limbs) in enumerate(frames):
            joints = [[0.0, 0.0, 0.0, 0.9] for _ in range(25)]
            depths = {}
            for i, (net, valid, z, conf) in enumerate(limbs):
                joints[joint_ids[i]][2] = net
                if valid:
                    depths[joint_ids[i]] = (0.0, 0.0, z, conf)
            calib._fuse_limb_depth(joints, depths, ref if has_ref else None, origin, gain, dt)
            for i, j in enumerate(joint_ids):
                self.assertAlmostEqual(cpp[t]["bias"][i], calib._stereo_limb_corr[j], places=9, msg=f"bias t={t} j={j}")
                self.assertAlmostEqual(cpp[t]["var"][i], calib._limb_bias_var[j], places=11, msg=f"var t={t} j={j}")
                self.assertAlmostEqual(cpp[t]["sigma"][i], calib.limb_depth_sigma.get(j, -1.0), places=9, msg=f"sigma t={t} j={j}")

    def test_pipeline_stereo_is_arm_only_and_root_holds_across_dropout(self):
        cpp = _run_cli(self.cli, "--test-pipeline-stereo-arm")
        self.assertTrue(cpp["finite"])
        self.assertEqual(cpp["stereo_source"], cpp["stereo_const"])
        self.assertAlmostEqual(cpp["depth_m"], cpp["expected_depth_m"], delta=0.015)
        # The fixture is a flat textured plane: stereo puts both wrists at the torso depth (network said -0.25 m)
        self.assertLess(abs(cpp["rw_z"]), 0.03)
        self.assertLess(abs(cpp["lw_z"]), 0.03)
        # The hand carries its wrist's bias (network -0.28 m + ~0.24 m)
        self.assertLess(abs(cpp["ri_z"] - (-0.28 + 0.24)), 0.03)
        # Left elbow had no stereo reading: it keeps the network depth (no mixed-origin forearm substitution)
        self.assertAlmostEqual(cpp["le_z"], -0.15, delta=0.01)
        # Head, hips and legs keep the network Z (old code replaced them with stereo z - torso median)
        self.assertAlmostEqual(cpp["nose_z"], -0.03, delta=0.01)
        self.assertAlmostEqual(cpp["lh_z"], 0.0, delta=0.01)
        self.assertAlmostEqual(cpp["lk_z"], -0.06, delta=0.01)
        self.assertAlmostEqual(cpp["rk_z"], -0.06, delta=0.01)
        self.assertAlmostEqual(cpp["la_z"], 0.05, delta=0.01)
        # The bias filter moves the wrist smoothly (no per-frame stereo jumps into the IMM)
        self.assertLess(cpp["max_rw_step"], 0.05)
        # F5: 0.2 s without stereo (monocular says 3.0 m / 0.40 / 0.30): the last stereo depth is held and the
        # lateral / height position comes from the 2D hips, so the published root stays where stereo had it
        self.assertEqual(cpp["dropout_source"], cpp["mono_const"])
        self.assertLess(cpp["max_depth_dev"], 0.03)
        self.assertLess(cpp["max_cx_dev"], 0.03)
        self.assertLess(cpp["max_cy_dev"], 0.03)

    # ------------------------------------------------------------------------------------------------ F9: energy dt

    def test_energy_meter_dt_gating_matches_python(self):
        energy_meter = _legacy_module("skalitz.kinematics.energy_meter")
        seq = _dancing_sequence(48, seed=3)
        dts = []
        for t in range(len(seq)):
            dt = 1.0 / 30.0
            if t == 10:
                dt = 0.005          # bunched frame: not measured
            elif t == 20:
                dt = 0.25           # stall: decays instead of a clamped-dt omega spike
            elif t == 21:
                dt = 0.21
            dts.append(dt)
        seq[30][15][3] = 0.10       # left wrist missing for one frame -> EL articulation reads 0
        for t in range(36, 42):     # Inferred in both engines (completed legs are published at 0.25)
            for j in (25, 26, 27, 28):
                seq[t][j][3] = 0.29
        for t in range(43, 48):     # Tracked in both
            seq[t][16][3] = 0.39
        nums = [len(seq)]
        for dt, pose in zip(dts, seq, strict=True):
            nums += [dt] + _pose_numbers(pose)
        cpp = _run_cli_feed(self.cli, "--feed-energy", nums)["frames"]
        # Standalone invariants
        self.assertEqual(cpp[10]["energy_factor"], cpp[9]["energy_factor"])
        self.assertLess(cpp[20]["energy_factor"], cpp[19]["energy_factor"])
        self.assertLess(cpp[21]["energy_factor"], cpp[20]["energy_factor"])
        self.assertLess(cpp[30]["rad_s"][1], cpp[29]["rad_s"][1])
        for k in range(4, 8):       # six frames without that leg: only the smoothing is left (tau 0.22 s)
            self.assertLess(cpp[41]["rad_s"][k], 0.45 * cpp[35]["rad_s"][k])
        if energy_meter is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.energy_meter not importable")
        meter = energy_meter.ArticulationEnergyMeter()
        now = 100.0
        for t, (dt, pose) in enumerate(zip(dts, seq, strict=True)):
            now += dt
            snap = meter.update(_kinect_from_lm33(pose), now=now, dt=dt)
            self.assertAlmostEqual(cpp[t]["energy_factor"], snap.energy_factor, places=8, msg=f"t={t}")
            for k in range(8):
                self.assertAlmostEqual(cpp[t]["rad_s"][k], snap.per_joint_rad_s[k], places=7, msg=f"t={t} k={k}")

    # ------------------------------------------------------------------------------------------------ F6: scaler

    def test_limb_energy_scaler_matches_python(self):
        energy_scale = _legacy_module("skalitz.kinematics.energy_scale")
        seq = _dancing_sequence(36, seed=5)
        dt = 1.0 / 30.0
        nums = [len(seq), 0.5, 0.8, 0.02]
        for pose in seq:
            nums += [dt] + _pose_numbers(pose)
        cpp = _run_cli_feed(self.cli, "--feed-limb-scaler", nums)["frames"]
        # Bone lengths are preserved, including the new wrist -> index bone
        last_in, last_out = seq[-1], cpp[-1]
        for a, b in ((11, 13), (13, 15), (15, 19), (23, 25), (25, 27), (27, 31)):
            l_in = math.dist(last_in[a][:3], last_in[b][:3])
            l_out = math.dist(last_out[a], last_out[b])
            self.assertAlmostEqual(l_in, l_out, places=9)
        # Identity at scale 1.0
        ident = _run_cli_feed(self.cli, "--feed-limb-scaler", [2, 1.0, 1.0, 0.0, dt] + _pose_numbers(seq[0]) +
                              [dt] + _pose_numbers(seq[1]))["frames"]
        for j in range(33):
            for k in range(3):
                self.assertAlmostEqual(ident[1][j][k], seq[1][j][k], places=12)
        if energy_scale is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.energy_scale not importable")
        scaler = energy_scale.LimbEnergyScaler()
        for t, pose in enumerate(seq):
            py = scaler.apply(_kinect_from_lm33(pose), dt, 0.5, z_scale=0.8, deadzone_rad=0.02)
            for k_id, lm_id in K2LM.items():
                want = _mirror(py[k_id][:3])
                for k in range(3):
                    self.assertAlmostEqual(cpp[t][lm_id][k], want[k], places=9, msg=f"t={t} kinect {k_id} -> lm {lm_id}")

    # ---------------------------------------------------------------------------- optional energy shaping (open range)

    def test_adaptive_scale_two_arg_matches_python_and_fast_keep_variant(self):
        speeds = [0.0, 0.3, 0.6, 0.9, 1.3, 1.7, 2.0, 2.5, 3.0]
        nums = [len(speeds) * 3]
        for v in speeds:
            nums += [v, 0.5, -1.0]                  # 2-argument form (FAST_KEEP 0.4)
        for v in speeds:
            nums += [v, 0.5, 0.4]                   # explicit 0.4 == the 2-argument form, bit for bit
        for v in speeds:
            nums += [v, 0.5, 0.0]                   # service profile: fast limbs untouched
        out = _run_cli_feed(self.cli, "--feed-adaptive-scale", nums)["scale"]
        n = len(speeds)
        two_arg, keep04, keep0 = out[:n], out[n:2 * n], out[2 * n:]
        self.assertEqual(two_arg, keep04)
        self.assertAlmostEqual(keep0[speeds.index(0.3)], 0.5, places=12)
        self.assertAlmostEqual(keep0[speeds.index(2.0)], 1.0, places=12)
        self.assertAlmostEqual(keep0[speeds.index(3.0)], 1.0, places=12)
        for a, b in zip(keep0, keep0[1:], strict=False):
            self.assertLessEqual(a, b + 1e-15)
        self.assertGreater(keep0[speeds.index(1.3)], 0.5)
        self.assertLess(keep0[speeds.index(1.3)], 1.0)
        energy_scale = _legacy_module("skalitz.kinematics.energy_scale")
        if energy_scale is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.energy_scale not importable")
        for v, c in zip(speeds, two_arg, strict=True):
            self.assertAlmostEqual(c, energy_scale.adaptive_energy_scale(v, 0.5), places=12, msg=f"speed={v}")

    @staticmethod
    def _right_arm_oscillation(mean_speed: float, seconds: float = 4.0, fps: float = 60.0, freq: float = 2.0):
        """Right arm (12, 14, 16, 18, 20, 22) swung rigidly about the right shoulder, in the image plane.

        Amplitude chosen so the shoulder -> index chain moves at `mean_speed` m/s on average (4 r A f).
        """
        base = _base_pose33()
        sh = base[12]
        r_xy = math.hypot(base[20][0] - sh[0], base[20][1] - sh[1])
        amp = mean_speed / (4.0 * r_xy * freq)
        frames = []
        for t in range(int(seconds * fps)):
            ang = amp * math.sin(2.0 * math.pi * freq * t / fps)
            c, s = math.cos(ang), math.sin(ang)
            pose = [list(j) for j in base]
            for j in (14, 16, 18, 20, 22):
                dx, dy = base[j][0] - sh[0], base[j][1] - sh[1]
                pose[j][0] = sh[0] + c * dx - s * dy
                pose[j][1] = sh[1] + s * dx + c * dy
            frames.append(pose)
        return frames, 1.0 / fps

    def _open_range_swing_ratio(self, mean_speed: float) -> float:
        seq, dt = self._right_arm_oscillation(mean_speed)
        nums = [len(seq), 0.5, 1.0, 0.0, 0.0]       # LPSCAM_ENERGY_SCALE=0.5, the default until 2026-12-31
        for pose in seq:
            nums += [dt] + _pose_numbers(pose)
        out = _run_cli_feed(self.cli, "--feed-limb-scaler-fk", nums)["frames"]
        self.assertEqual(len(out), len(seq))
        for t in range(len(seq)):
            # The scaler's bones (pinky / thumb ride with the index by translation, as in Python)
            for a, b in ((12, 14), (14, 16), (16, 20), (11, 13), (13, 15), (24, 26), (26, 28), (28, 32)):
                self.assertAlmostEqual(math.dist(seq[t][a][:3], seq[t][b][:3]), math.dist(out[t][a], out[t][b]),
                                       delta=1e-6, msg=f"bone {a}-{b} t={t}")

        def angle(p):
            return math.atan2(p[20][1] - p[12][1], p[20][0] - p[12][0])

        tail = range(len(seq) // 2, len(seq))       # after the speed EMA / mean direction settle
        a_in = [angle(seq[t]) for t in tail]
        a_out = [angle(out[t]) for t in tail]

        def swing(v):
            m = sum(v) / len(v)
            return math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

        return swing(a_out) / swing(a_in)

    def test_tracker_energy_shaping_reaches_every_pipeline(self):
        cpp = _run_cli(self.cli, "--test-tracker-energy-shaping")
        self.assertTrue(cpp["default_identity"])           # tracker default: parity runs unchanged
        self.assertTrue(cpp["all_shaped_after_reset"])     # the service profile survives tracker / pipeline resets

    def test_open_range_profile_halves_slow_swing_keeps_fast(self):
        slow = self._open_range_swing_ratio(0.4)
        self.assertGreater(slow, 0.45)
        self.assertLess(slow, 0.58)
        fast = self._open_range_swing_ratio(3.0)
        self.assertGreaterEqual(fast, 0.97)
        self.assertLessEqual(fast, 1.03)

    # ------------------------------------------------------------------------------------------------ F11: noise

    def test_estimator_noise_statistic_matches_python(self):
        skeleton_estimator = _legacy_module("skalitz.kinematics.skeleton_estimator")
        seq = _dancing_sequence(40, seed=11, jitter=0.006)
        dt = 1.0 / 60.0
        nums = [len(seq)]
        for pose in seq:
            nums += [dt] + _pose_numbers(pose)
        cpp = _run_cli_feed(self.cli, "--feed-noise", nums)["frames"]
        self.assertGreater(cpp[-1][0], 1.0)   # the 6-15 mm jitter is above NOISE_REFERENCE
        if skeleton_estimator is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.skeleton_estimator not importable")
        import numpy as np

        est = skeleton_estimator.UnifiedSkeletonEstimator()
        measured = skeleton_estimator._MEASURED
        # Python `_start` (frame 0) does not feed the noise window; neither does the C++ init frame
        for t, pose in enumerate(seq):
            if t > 0:
                k25 = _kinect_from_lm33(pose)
                z = np.array([k25[i][:3] for i in measured], dtype=np.float64)
                est._observe_noise(z, dt)
            self.assertAlmostEqual(cpp[t][0], est.noise_scale, places=9, msg=f"noise_scale t={t}")
            self.assertAlmostEqual(cpp[t][1], float(est.z_noise_scale[measured.index(10)]), places=9, msg=f"z_noise t={t}")

    # ------------------------------------------------------------------------------------------------ F4: arm limit

    def test_hidden_arm_limit_and_torso_frame_match_python(self):
        skeleton_estimator = _legacy_module("skalitz.kinematics.skeleton_estimator")
        if skeleton_estimator is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.skeleton_estimator not importable")
        rng = random.Random(19)

        def unit(v):
            n = math.sqrt(sum(c * c for c in v))
            return tuple(c / n for c in v)

        def cross(a, b):
            return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

        cases = []
        for k in range(40):
            yaw = rng.uniform(-0.8, 0.8)
            up = unit((rng.uniform(-0.1, 0.1), 1.0, rng.uniform(-0.1, 0.1)))
            right = unit((math.cos(yaw), 0.0, math.sin(yaw)))
            right = unit(tuple(right[i] - sum(right[j] * up[j] for j in range(3)) * up[i] for i in range(3)))
            back = cross(right, up)
            s = (0.18, 1.4, 2.0)
            c = (0.0, 1.42, 2.0)
            el = tuple(s[i] + rng.uniform(-0.3, 0.3) for i in range(3))
            if k % 4 == 0:     # hyper-flexed: wrist back near the shoulder
                wr = tuple(s[i] + 0.15 * (el[i] - s[i]) + rng.uniform(-0.03, 0.03) for i in range(3))
            elif k % 4 == 1:   # wrist inside the torso volume
                wr = (c[0] + rng.uniform(-0.1, 0.1), c[1] - rng.uniform(0.1, 0.4), c[2] + rng.uniform(-0.05, 0.05))
            else:
                wr = tuple(el[i] + rng.uniform(-0.3, 0.3) for i in range(3))
            hd = tuple(wr[i] + rng.uniform(-0.1, 0.1) for i in range(3))
            h = (0.0, 1.0, 0.5, 0.25)[k % 4] if k % 5 else 1.0
            cases.append((right, up, back, s, c, el, wr, hd, h))
        nums = [len(cases)]
        for case in cases:
            for v in case[:8]:
                nums += list(v)
            nums.append(case[8])
        cpp = _run_cli_feed(self.cli, "--feed-arm-limit", nums)["cases"]
        est = skeleton_estimator.UnifiedSkeletonEstimator()
        for k, (right, up, back, s, c, el, wr, hd, h) in enumerate(cases):
            est._torso_u_right, est._torso_u_up, est._torso_u_back = right, up, back
            p = [[0.0, 0.0, 0.0] for _ in range(25)]
            p[2], p[4], p[5], p[6], p[7] = list(c), list(s), list(el), list(wr), list(hd)
            hidden = [0.0] * 25
            hidden[5] = h
            est._limit_arm(p, 4, 5, 6, 7, "left", hidden)
            for n, j in enumerate((5, 6, 7)):
                for i in range(3):
                    self.assertAlmostEqual(cpp[k][n][i], p[j][i], places=9, msg=f"case {k} joint {j}")

        # Torso frame tracker: C++ (mirrored world) vs Python `_update_torso_frame` (Kinect frame)
        seq = _dancing_sequence(30, seed=23, jitter=0.01)
        dts = [(1.0 / 30.0, 1.0 / 60.0, 0.08)[t % 3] for t in range(len(seq))]
        seq[12][11][3] = 0.2   # shoulder confidence too low for the right axis: the frame is kept
        for j in (11, 12, 23, 24):
            seq[0][j][3] = 0.95
        nums = [len(seq)]
        for dt, pose in zip(dts, seq, strict=True):
            hip_c = [0.5 * (pose[23][i] + pose[24][i]) for i in range(3)]
            sh_c = [0.5 * (pose[11][i] + pose[12][i]) for i in range(3)]
            nums += [dt] + hip_c + sh_c + pose[11][:3] + pose[12][:3] + [pose[11][3], pose[12][3]]
        cpp_tf = _run_cli_feed(self.cli, "--feed-torso-frame", nums)["frames"]
        est = skeleton_estimator.UnifiedSkeletonEstimator()
        for t, (dt, pose) in enumerate(zip(dts, seq, strict=True)):
            est._update_torso_frame(_kinect_from_lm33(pose), dt)
            for n, axis in enumerate((est._torso_u_right, est._torso_u_up, est._torso_u_back)):
                want = _mirror(axis)
                for i in range(3):
                    self.assertAlmostEqual(cpp_tf[t][n][i], want[i], places=9, msg=f"torso frame t={t} axis {n}")

    def test_arm_limit_runs_after_filter_on_hidden_arms_only(self):
        cpp = _run_cli(self.cli, "--test-arm-limit-visibility")
        self.assertLess(cpp["input_cos"], -0.87)
        # A clearly seen arm is left alone (old code pushed every hyper-flexed wrist, visible or not)
        self.assertAlmostEqual(cpp["visible_cos"], cpp["input_cos"], delta=1e-3)
        # A hidden arm is opened to the ~150 deg limit and the hand moves with the wrist
        self.assertGreaterEqual(cpp["hidden_cos"], -0.8705)
        self.assertLess(cpp["hidden_hand_offset_err"], 1e-3)

    # ------------------------------------------------------------------------------- published confidence hold
    # Invariant tests of the C++ side; the Python side (skalitz/kinematics/confidence_hold.py, same rules) has its own
    # in LegacyPSCam_Sensor/tests/test_confidence_hold.py. The game maps
    # confidence to a Kinect TrackingState (Tracked at >= 0.3 natively and in PSCamera10.dll's
    # LPSCam_ReadKinectBodies) and zeroes a joint's energy when it drops out of Tracked, so a short dip must stay
    # well above that (these tests keep it above 0.5).

    def _hold(self, frames):
        """frames: (dt, x, y, raw) tuples -> published LEFT_WRIST confidence per frame."""
        nums = [len(frames)]
        for f in frames:
            nums.extend(f)
        return _run_cli_feed(self.cli, "--feed-confidence-hold", nums)["published"]

    def test_confidence_hold_short_dip_never_leaves_tracked(self):
        for fps in (60.0, 30.0):
            dt = 1.0 / fps
            n_dip = int(round(0.20 * fps))   # 200 ms dip at 0.35 (blurred wrist in a fast swing)
            seq = [(dt, 0.5, 0.5, 0.9)] * int(fps) + [(dt, 0.5, 0.5, 0.35)] * n_dip + [(dt, 0.5, 0.5, 0.9)] * 5
            out = self._hold(seq)
            dip = out[int(fps):int(fps) + n_dip]
            self.assertTrue(all(v >= 0.899 for v in dip), f"{fps} FPS dip published {dip}")
            self.assertAlmostEqual(out[-1], 0.9, places=6)

    def test_confidence_hold_attack_is_immediate(self):
        out = self._hold([(1 / 60, 0.5, 0.5, 0.2)] * 30 + [(1 / 60, 0.5, 0.5, 0.95)])
        self.assertAlmostEqual(out[0], 0.2, places=6)
        self.assertAlmostEqual(out[-1], 0.95, places=6)

    def test_confidence_hold_sustained_drop_releases_after_hold(self):
        dt = 1.0 / 60.0
        out = self._hold([(dt, 0.5, 0.5, 0.9)] * 30 + [(dt, 0.5, 0.5, 0.2)] * 90)
        low = out[30:]
        # Held for the 0.25 s hold (15 frames), then decays (tau 0.12 s), never below the raw value
        self.assertTrue(all(v >= 0.899 for v in low[:14]), low[:16])
        self.assertLess(low[16], 0.9)
        t_below_05 = next(i for i, v in enumerate(low) if v < 0.5) * dt
        self.assertGreater(t_below_05, 0.25)
        self.assertLess(t_below_05, 0.45)
        self.assertLess(low[int(0.6 / dt)], 0.3)
        self.assertAlmostEqual(low[-1], 0.2, delta=0.01)
        self.assertTrue(all(v >= 0.2 - 1e-6 for v in low))
        self.assertTrue(all(a >= b - 1e-7 for a, b in zip(low, low[1:], strict=False)), "release is monotonic")

    def test_confidence_hold_lost_joint_drops_at_once(self):
        dt = 1.0 / 60.0
        base = [(dt, 0.5, 0.5, 0.9)] * 30
        # Network says "not seen": no hold
        out = self._hold(base + [(dt, 0.5, 0.5, 0.05)] * 3)
        self.assertAlmostEqual(out[30], 0.05, places=6)
        # Landmark leaves the image: no hold even at a middling raw value
        out = self._hold(base + [(dt, 1.3, 0.5, 0.6)] * 3)
        self.assertAlmostEqual(out[30], 0.6, places=6)
        # Non-finite landmark: published raw (here 0)
        out = self._hold(base + [(dt, float("nan"), 0.5, 0.6)])
        self.assertLessEqual(out[30], 0.6 + 1e-6)

    def test_confidence_hold_through_pipeline(self):
        cpp = _run_cli(self.cli, "--test-confidence-hold")
        w, sh, tr = cpp["wrist"], cpp["shoulder"], cpp["tracked"]
        # 100 ms dip to 0.35 during the swing: still at the held 0.95
        self.assertTrue(all(v >= 0.949 for v in w[60:66]), w[58:70])
        # Network loses the wrist (raw 0.02): no hold, drops at once (to the estimator's hidden-arm floor 0.28: Inferred, not Tracked)
        self.assertTrue(all(v < 0.30 for v in w[90:100]), w[88:102])
        self.assertGreaterEqual(w[100], 0.949)   # immediate re-attack
        # Sustained low (raw 0.25 for 1 s): held 0.25 s, below 0.5 within 0.45 s, settles at the raw/floor level
        self.assertTrue(all(v >= 0.949 for v in w[130:144]), w[128:150])
        self.assertLess(w[130 + 27], 0.5)
        self.assertLess(w[189], 0.30)
        # Untouched joints are never modified
        self.assertTrue(all(abs(v - 0.95) < 1e-6 for v in sh[:220]))
        # Whole-body dropout: coasting keeps the held level through the 0.25 s hold, then decays; the slot is
        # finally released (tracked 0) and the next detection starts from a reset hold
        self.assertTrue(all(tr[220:235]))
        self.assertTrue(all(v >= 0.9 for v in sh[220:235]), sh[218:240])
        self.assertEqual(tr[-1], 0)
        coast_end = tr.index(0, 220)
        # Coasting lasts 450 ms (Python on the PS4 Camera): 0.25 s of hold, then 0.2 s of decay
        self.assertLess(sh[coast_end - 1], 0.55)
        # The coasting's 0.38 floor must not turn a barely seen ankle into Tracked (>= 0.30)
        self.assertGreaterEqual(cpp["ankle"][140], 0.949)
        self.assertTrue(all(v < 0.30 for v in cpp["ankle"][200:coast_end]), cpp["ankle"][195:coast_end])

    # ------------------------------------------------------------------------------------------------ F7: identity

    def test_identity_gate_rejects_other_shirt_and_pipeline_coasts(self):
        cpp = _run_cli(self.cli, "--test-identity-texture")
        self.assertLess(cpp["sim_ab"], 0.5)
        self.assertGreater(cpp["sim_aa"], 0.95)
        self.assertFalse(cpp["jump_b"], msg="a far jump in a different shirt must be rejected")
        self.assertTrue(cpp["jump_a"], msg="a far jump in the same shirt is still the dancer")
        self.assertTrue(cpp["near_b"], msg="a different shirt without a jump is accepted (Python behaviour)")
        # Through the pipeline the impostor frame is coasted over: still tracked, still where the dancer was
        self.assertTrue(cpp["impostor_tracked"])
        self.assertAlmostEqual(cpp["impostor_out_x"], 0.30, delta=0.03)
        self.assertEqual(cpp["rejected_streak"], 1)
        self.assertTrue(cpp["identity_rejected"])       # the tracker looks for the dancer again
        self.assertFalse(cpp["plain_other"], msg="a white shirt is not the black one, although neither has a colour")
        self.assertTrue(cpp["plain_same"])

    def test_identity_gate_spatial_logic_matches_python(self):
        person_lock = _legacy_module("skalitz.vision.person_lock")
        frames = []

        def body(cx, cy=0.4375, half_w=0.0625, dt=1.0 / 60.0, vis=0.9375):
            frames.append((dt, [(cx + half_w, cy - 0.125, vis), (cx - half_w, cy - 0.125, vis),
                                (cx + half_w * 0.5, cy + 0.125, vis), (cx - half_w * 0.5, cy + 0.125, vis)]))

        for _ in range(5):
            body(0.296875)
        body(0.3125)
        body(0.75)                      # far jump, no colour evidence -> accepted (< 1.85 x max_jump)
        body(0.296875)
        for _ in range(20):
            body(0.921875)              # implausible jump: rejected until the lock releases after 18
        body(0.296875)
        body(0.640625, half_w=0.1875)   # jump with 3x shoulder width -> scale impostor
        body(0.640625, half_w=0.1875, dt=0.0625)
        body(0.296875, cy=0.6875)       # crouch onto the floor: floor armour
        body(0.703125, cy=0.6875)
        body(0.296875, vis=0.125)       # no visible shoulders: accepted without features
        nums = [len(frames)]
        for dt, pts in frames:
            nums.append(dt)
            for x, y, v in pts:
                nums += [x, y, v]
        cpp = _run_cli_feed(self.cli, "--feed-identity", nums)["accept"]
        self.assertEqual(len(cpp), len(frames))
        self.assertTrue(cpp[0])
        self.assertFalse(cpp[8])
        if person_lock is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.vision.person_lock not importable")
        lock = person_lock.DancerIdentityLock(cfg={})
        for t, (dt, pts) in enumerate(frames):
            lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)]
            for idx, (x, y, v) in zip((11, 12, 23, 24), pts, strict=True):
                lms[idx] = SimpleNamespace(x=x, y=y, visibility=v)
            self.assertEqual(cpp[t], lock.validate_candidate(None, lms, dt=dt), msg=f"frame {t}")

    # ------------------------------------------------------------------------------------------------ F8, F12, F13, F10

    def test_hidden_limbs_are_carried_with_torso_rotation(self):
        cpp = _run_cli(self.cli, "--test-turn-carry")
        # 0.4 s turn at 3 rad/s with the right arm hidden: the rotation term keeps the arm much closer
        self.assertLess(cpp["err_turn"], 0.8 * cpp["err_linear"])

    def test_estimator_survives_non_finite_landmarks(self):
        cpp = _run_cli(self.cli, "--test-nan")
        self.assertTrue(cpp["all_finite"])
        self.assertTrue(cpp["first_frame_nan_finite"])
        self.assertLess(cpp["wrist_err"], 0.05)
        self.assertLess(cpp["knee_err"], 0.05)

    def test_2d_smoother_is_dt_invariant_and_isotropic(self):
        cpp = _run_cli(self.cli, "--test-2d-smoother")
        # Hidden coast: the same remaining gap after 0.5 s at 30 and at 60 FPS
        self.assertAlmostEqual(cpp["coast_left_30"], cpp["coast_left_60"], delta=1e-4)
        # Deadzone in pixels: a 2 px step right and a 2 px step down are treated alike at 1280x800
        self.assertGreater(cpp["moved_x_px"], 0.0)
        self.assertAlmostEqual(cpp["moved_y_px"] / cpp["moved_x_px"], 1.0, delta=0.05)

    def test_derived_hand_and_heel_follow_their_parent(self):
        cpp = _run_cli(self.cli, "--test-derived")
        self.assertLess(cpp["max_pinky_offset_err"], 0.006)
        self.assertLess(cpp["max_heel_offset_err"], 0.006)
        # 5 cm pinky with its own nominal length (0.11 m) keeps the default 0.40x limit (learned branch: 7.5 cm)
        self.assertAlmostEqual(cpp["pinky_short"][0], 0.35, places=4)
        pose_filters = _legacy_module("skalitz.kinematics.pose_filters")
        if pose_filters is None:
            self.skipTest("LegacyPSCam_Sensor skalitz.kinematics.pose_filters not importable")
        py = pose_filters.HandAnchorFilter(hand_length=0.11)
        base = [(0.0, 0.0, 0.0, 0.95)] * 25
        base[6] = (0.30, 0.0, 0.0, 0.95)
        base[7] = (0.35, 0.0, 0.0, 0.95)
        res = py.apply(base)[7]
        for axis in range(4):
            self.assertAlmostEqual(cpp["pinky_short"][axis], res[axis], places=4)

    def test_inertial_coasting_and_silhouette_mask_refinement(self):
        cpp = _run_cli(self.cli, "--test-coasting")
        self.assertTrue(cpp["pinhole_healed"])
        self.assertTrue(cpp["speckle_removed"])
        self.assertEqual(cpp["coast_ok_frames"], 10)
        self.assertTrue(cpp["expired_after_timeout"])
        self.assertGreater(cpp["coasted_center_x_m"], 0.08)


if __name__ == "__main__":
    unittest.main()
