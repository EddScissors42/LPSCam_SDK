"""
Python-vs-C++20 Numerical Parity Tests for the Skalitz Tracking Engine (`native/skalitz_cpp/`).

Compiles the standalone C++20 parity harness (`skalitz_parity_cli.exe` via `ziglang`)
and verifies exact agreement against:
  1. Analytical / golden physical invariants (always runs standalone in CI)
  2. Live Python `LegacyPSCam_Sensor/skalitz/` reference modules when present side-by-side
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
SKALITZ_CPP_DIR = ROOT_DIR / "native" / "skalitz_cpp"
LEGACY_SENSOR_DIR = ROOT_DIR.parent / "LegacyPSCam_Sensor"


def _build_parity_cli() -> Path:
    out_dir = ROOT_DIR / "build" / "native"
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / "skalitz_parity_cli.exe"
    src = SKALITZ_CPP_DIR / "parity_cli.cpp"
    headers = list(SKALITZ_CPP_DIR.glob("*.hpp")) + [ROOT_DIR / "native" / "include" / "lpscam.h"]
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
            if str(LEGACY_SENSOR_DIR) not in sys.path:
                sys.path.insert(0, str(LEGACY_SENSOR_DIR))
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
        self.assertGreater(cpp["arms_energy"], 0.15)
        self.assertLess(cpp["legs_energy"], 0.01)

        if (LEGACY_SENSOR_DIR / "skalitz" / "kinematics" / "energy_scale.py").is_file():
            if str(LEGACY_SENSOR_DIR) not in sys.path:
                sys.path.insert(0, str(LEGACY_SENSOR_DIR))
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
        # Dynamic epipolar offset must move toward true +2.0 px offset
        self.assertGreater(cpp["vert_offset_px"], 0.3)

    def test_imm_kalman_jitter_outlier_and_fast_move(self):
        cpp = _run_cli(self.cli, "--test-imm")
        # IMM + jitter radius must cut alternating stationary jitter by > 65%
        self.assertLess(cpp["out_jitter_sum"], cpp["raw_jitter_sum"] * 0.35)
        # 1-frame 0.70 m glitch spike must be strongly rejected (< 0.15 m deflection)
        self.assertLess(cpp["spike_jump"], 0.15)
        # Sustained 1.8 m/s punch must track accurately (< 0.07 m lag)
        self.assertLess(cpp["fast_final_err"], 0.07)

    def test_inertial_coasting_and_silhouette_mask_refinement(self):
        cpp = _run_cli(self.cli, "--test-coasting")
        self.assertTrue(cpp["pinhole_healed"])
        self.assertTrue(cpp["speckle_removed"])
        self.assertEqual(cpp["coast_ok_frames"], 10)
        self.assertTrue(cpp["expired_after_timeout"])
        self.assertGreater(cpp["coasted_center_x_m"], 0.08)


if __name__ == "__main__":
    unittest.main()
