r"""
End-to-end native C++20 runtime tests for LPSCamMonitor.exe, LPSCamService.exe, and LPSCam.dll:
- PE32+ verification and exported C ABI symbol table check
- Multi-client simultaneous streaming over \\.\pipe\LPSCamControl + Local\LPSCamVideo ('LPV1')
- Distinct stereo Left / Right / Side-by-Side frames via LPSCam.dll
- Remote LED control via LPSCam_SetLed
- Automatic refcount cleanup when a client process terminates abruptly (crash recovery)
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _ensure_native_built() -> Path:
    native_dir = ROOT_DIR / "build" / "native"
    needed = ("LPSCamMonitor.exe", "LPSCamService.exe", "LPSCam.dll", "LPSCam.lib")
    if all((native_dir / n).is_file() for n in needed):
        return native_dir

    spec = importlib.util.spec_from_file_location("_lpscam_build_native", ROOT_DIR / "native" / "build_native.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.build_all(native_dir)
    return native_dir


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestNativeServiceAndDll(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()

    def test_native_binaries_pe_and_version_cli(self):
        spec = importlib.util.spec_from_file_location("_lpscam_pe_check", ROOT_DIR / "native" / "build_native.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        magic, exports = mod.inspect_pe_exports(self.native_dir / "LPSCam.dll")
        self.assertEqual(magic, 0x020B)
        for req in mod.REQUIRED_DLL_EXPORTS:
            self.assertIn(req, exports)

        p_mon = subprocess.run([str(self.native_dir / "LPSCamMonitor.exe"), "--version"], capture_output=True, text=True)
        self.assertEqual(p_mon.returncode, 0)
        self.assertIn("LPSCamMonitor", p_mon.stdout)

        p_svc = subprocess.run([str(self.native_dir / "LPSCamService.exe"), "--version"], capture_output=True, text=True)
        self.assertEqual(p_svc.returncode, 0)
        self.assertIn("LPSCamService", p_svc.stdout)

    def test_multi_client_streaming_and_crash_auto_release(self):
        from lpscam_sdk import EYE_BOTH_SBS, EYE_LEFT, EYE_RIGHT, LPSCamServiceBackend, query_service_status

        ns = f"ut_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "LPSCam.dll")

        svc_proc = subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", "--test-synthetic"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                # Wait until service pipe is accepting connections
                st0 = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st0 = query_service_status()
                    if st0 is not None:
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(st0, "LPSCamService did not become reachable via LPSCam.dll")
                self.assertEqual(st0["api_version"], 1)
                self.assertTrue(st0["service_running"])
                self.assertEqual(st0["active_clients"], 0)
                self.assertEqual(st0["device_state"], "READY")

                # Open TWO simultaneous clients (Right Eye + Left Eye)
                c1 = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60, eye=EYE_RIGHT)
                c2 = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60, eye=EYE_LEFT)
                self.assertTrue(c1.start(), "Client 1 failed to open LPSCamService")
                self.assertTrue(c2.start(), "Client 2 failed to open LPSCamService simultaneously")

                try:
                    st2 = query_service_status()
                    self.assertIsNotNone(st2)
                    self.assertEqual(st2["active_clients"], 2)
                    self.assertEqual(st2["device_state"], "STREAMING")

                    # Read distinct stereo frames from both clients simultaneously
                    f_right = None
                    f_left = None
                    for _ in range(25):
                        if f_right is None:
                            f_right = c1.read_frame(only_new=False)
                        if f_left is None:
                            f_left = c2.read_frame(only_new=False)
                        if f_right is not None and f_left is not None:
                            break
                        time.sleep(0.02)

                    self.assertIsNotNone(f_right)
                    self.assertIsNotNone(f_left)
                    self.assertEqual(f_right.shape, (400, 640, 3))
                    self.assertEqual(f_left.shape, (400, 640, 3))
                    # Left and Right synthetic streams carry distinct chroma -> frames must differ
                    self.assertGreater(float(np.abs(f_right.astype(np.int16) - f_left.astype(np.int16)).mean()), 15.0)

                    # Side-by-side mode doubles output width
                    c1.set_eye(EYE_BOTH_SBS)
                    f_sbs = None
                    for _ in range(25):
                        f_sbs = c1.read_frame(only_new=True)
                        if f_sbs is not None:
                            break
                        time.sleep(0.02)
                    self.assertIsNotNone(f_sbs)
                    self.assertEqual(f_sbs.shape, (400, 1280, 3))

                    # Stereo YUY2 reader returns both BGR planes
                    stereo = None
                    for _ in range(25):
                        stereo = c2.read_stereo_frames(only_new=False)
                        if stereo is not None:
                            break
                        time.sleep(0.02)
                    self.assertIsNotNone(stereo)
                    self.assertEqual(stereo[0].shape, (400, 640, 3))
                    self.assertEqual(stereo[1].shape, (400, 640, 3))

                    # Remote LED toggle updates service status
                    self.assertTrue(c1.usb_dev.set_led(False))
                    self.assertFalse(query_service_status()["led_on"])
                    self.assertTrue(c1.usb_dev.set_led(True))
                    self.assertTrue(query_service_status()["led_on"])

                    # Crash recovery: spawn 3rd client in subprocess and kill abruptly
                    crash_code = (
                        "import time\n"
                        "from lpscam_sdk import LPSCamServiceBackend\n"
                        "b = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)\n"
                        "assert b.start()\n"
                        "print('CONNECTED', flush=True)\n"
                        "time.sleep(30)\n"
                    )
                    c3_proc = subprocess.Popen(
                        [sys.executable, "-c", crash_code],
                        cwd=str(ROOT_DIR),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    try:
                        seen_connected = False
                        for _ in range(5):
                            line = c3_proc.stdout.readline().strip()
                            if line == "CONNECTED":
                                seen_connected = True
                                break
                        self.assertTrue(seen_connected, "3rd client subprocess did not report CONNECTED")
                        self.assertEqual(query_service_status()["active_clients"], 3)
                    finally:
                        c3_proc.kill()
                        c3_proc.wait(timeout=5)
                        if c3_proc.stdout:
                            c3_proc.stdout.close()
                        if c3_proc.stderr:
                            c3_proc.stderr.close()

                    # Kernel pipe close must drop active_clients back from 3 -> 2 automatically
                    recovered = False
                    dl = time.monotonic() + 3.0
                    while time.monotonic() < dl:
                        if query_service_status()["active_clients"] == 2:
                            recovered = True
                            break
                        time.sleep(0.05)
                    self.assertTrue(recovered, "LPSCamService did not auto-release crashed client refcount")
                finally:
                    c1.stop()
                    c2.stop()

                # Closing all clients stops capture cleanly and returns to READY (0 clients)
                idle_ok = False
                dl = time.monotonic() + 3.0
                while time.monotonic() < dl:
                    st_end = query_service_status()
                    if st_end and st_end["active_clients"] == 0 and st_end["device_state"] == "READY":
                        idle_ok = True
                        break
                    time.sleep(0.05)
                self.assertTrue(idle_ok, "LPSCamService did not return to READY idle state after all clients closed")
        finally:
            svc_proc.terminate()
            try:
                svc_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                svc_proc.kill()


if __name__ == "__main__":
    unittest.main()
