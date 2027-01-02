"""
The AI's two layers that the service and the webcam share (`native/tracking/ort_network.hpp`, `pose_network.hpp`), with a
stand-in for onnxruntime.dll: graphics cards that are missing, broken or get lost, the crop, and where the points land.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOLS = ROOT_DIR / "native" / "tools"


class PoseNetworkTest(unittest.TestCase):
    def test_with_a_stand_in(self):
        zig = [sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-windows-gnu", "-std=c++20", "-O1", "-Wall", "-Wextra",
               f"-I{ROOT_DIR / 'native' / 'third_party' / 'onnxruntime'}"]
        with tempfile.TemporaryDirectory() as tmp:
            dll, exe = Path(tmp) / "standin_ort.dll", Path(tmp) / "pose_network_test.exe"
            builds = [subprocess.Popen([*zig, *more, "-o", str(out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                      for out, more in ((dll, ["-shared", str(TOOLS / "standin_onnxruntime.cpp")]), (exe, [str(TOOLS / "pose_network_test.cpp")]))]
            said = [build.communicate()[0] for build in builds]
            self.assertEqual([build.returncode for build in builds], [0, 0], "\n".join(said))
            self.assertNotIn("warning", "\n".join(said))
            for card in ("nocard", "badcard", "lostcard"):
                shutil.copy2(dll, dll.with_stem(f"standin_ort_{card}"))
            done = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
