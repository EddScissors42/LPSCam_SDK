r"""
End-to-end native C++20 runtime tests for LPSCamMonitor.exe, LPSCamService.exe, and LPSCam.dll (API v2):
- PE32+ verification and all 11 exported C ABI symbols
- Multi-client simultaneous video streaming + on-demand Global\LPSCamBody ('LPB1') body & silhouette masks
- Automatic refcount cleanup for both video & body tracking on abrupt client crash
- Real Microsoft ONNX Runtime (DirectML / CPU) BlazePose Full C++ inference verification when runtime is staged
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

    def test_multi_client_video_body_and_crash_auto_release(self):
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
                st0 = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st0 = query_service_status()
                    if st0 is not None:
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(st0, "LPSCamService did not become reachable via LPSCam.dll")
                self.assertEqual(st0["api_version"], 2)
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

                    # Before enabling body tracking, LPB1 must stay idle (0% AI work)
                    self.assertIsNone(c1.read_body_frame(only_new=True))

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

                    # Enable on-demand Body Tracking on BOTH clients simultaneously
                    self.assertTrue(c1.enable_body_tracking(True))
                    self.assertTrue(c2.enable_body_tracking(True))

                    b1 = b2 = None
                    m1 = None
                    for _ in range(50):
                        cur_b1 = c1.read_body_frame(only_new=True)
                        if cur_b1 is not None:
                            b1 = cur_b1
                        cur_b2 = c2.read_body_frame(only_new=True)
                        if cur_b2 is not None:
                            b2 = cur_b2
                        if m1 is None:
                            m1 = c1.read_silhouette_mask(only_new=False)
                        if b1 is not None and b2 is not None and m1 is not None and b1["active_body_clients"] == 2:
                            break
                        time.sleep(0.02)

                    self.assertIsNotNone(b1)
                    self.assertIsNotNone(b2)
                    self.assertIsNotNone(m1)
                    self.assertEqual(b1["provider"], "Synthetic")
                    self.assertTrue(b1["skalitz_active"])
                    self.assertGreater(b1["source_video_seq"], 0)
                    self.assertEqual(b1["active_body_clients"], 2)
                    self.assertEqual(len(b1["bodies"]), 1)
                    self.assertEqual(b1["bodies"][0]["landmarks"].shape, (33, 5))
                    self.assertEqual(b1["bodies"][0]["world_landmarks"].shape, (33, 3))
                    self.assertEqual(m1.shape, (240, 320))
                    self.assertGreater(int((m1 == 1).sum()), 1000)

                    # Remote LED toggle
                    self.assertTrue(c1.usb_dev.set_led(False))
                    self.assertFalse(query_service_status()["led_on"])
                    self.assertTrue(c1.usb_dev.set_led(True))
                    self.assertTrue(query_service_status()["led_on"])

                    # Crash recovery: spawn 3rd client with BOTH video + body enabled and kill abruptly
                    crash_code = (
                        "import time\n"
                        "from lpscam_sdk import LPSCamServiceBackend\n"
                        "b = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)\n"
                        "assert b.start()\n"
                        "assert b.enable_body_tracking(True)\n"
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

                    recovered = False
                    dl = time.monotonic() + 3.0
                    while time.monotonic() < dl:
                        if query_service_status()["active_clients"] == 2:
                            recovered = True
                            break
                        time.sleep(0.05)
                    self.assertTrue(recovered, "LPSCamService did not auto-release crashed client refcount")

                    # Disabling body tracking on both clients returns body_clients to 0
                    self.assertTrue(c1.enable_body_tracking(False))
                    self.assertTrue(c2.enable_body_tracking(False))
                finally:
                    c1.stop()
                    c2.stop()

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

    def test_real_onnx_runtime_directml_or_cpu_inference(self):
        ort_dll = ROOT_DIR / "build" / "onnx_runtime" / "onnxruntime.dll"
        model = ROOT_DIR / "build" / "onnx_runtime" / "models" / "pose_landmark_full.onnx"
        if not ort_dll.is_file() or not model.is_file():
            self.skipTest("Staged ONNX Runtime / BlazePose model not present in build/onnx_runtime/")

        from lpscam_sdk import LPSCamServiceBackend, query_service_status

        ns = f"ort_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "LPSCam.dll")
        env["LPSCAM_ORT_DLL"] = str(ort_dll)
        env["LPSCAM_POSE_MODEL"] = str(model)

        svc_proc = subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", "--test-synthetic", "--test-real-onnx"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and query_service_status() is None:
                    time.sleep(0.05)

                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                try:
                    self.assertTrue(cam.enable_body_tracking(True), "Real ONNX Runtime session failed to initialize")
                    bf = None
                    dl = time.monotonic() + 8.0
                    while time.monotonic() < dl:
                        bf = cam.read_body_frame(only_new=False)
                        if bf is not None:
                            break
                        time.sleep(0.05)
                    self.assertIsNotNone(bf, "No body frame received from real ONNX Runtime C++ inference")
                    self.assertIn(bf["provider"], ("DirectML", "CPU"))
                    self.assertGreater(bf["inference_ms"], 0.0)
                    print(f"[OK] Real ONNX inference verified: provider={bf['provider']} ({bf['inference_ms']:.1f} ms)")
                    self.assertTrue(cam.enable_body_tracking(False))
                finally:
                    cam.stop()
        finally:
            svc_proc.terminate()
            try:
                svc_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                svc_proc.kill()

    def test_real_onnx_cpu_ep_and_concurrent_close_safety(self):
        """Verifies Session-0-safe CPU EP inference latency and concurrent LPSCam_Close safety."""
        ort_dll = ROOT_DIR / "build" / "onnx_runtime" / "onnxruntime.dll"
        model = ROOT_DIR / "build" / "onnx_runtime" / "models" / "pose_landmark_full.onnx"
        if not ort_dll.is_file() or not model.is_file():
            self.skipTest("Staged ONNX Runtime / BlazePose model not present in build/onnx_runtime/")

        import threading
        from lpscam_sdk import LPSCamServiceBackend, query_service_status

        ns = f"cpu_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "LPSCam.dll")
        env["LPSCAM_ORT_DLL"] = str(ort_dll)
        env["LPSCAM_POSE_MODEL"] = str(model)
        env["LPSCAM_ORT_PROVIDER"] = "cpu"

        svc_proc = subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", "--test-synthetic", "--test-real-onnx"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and query_service_status() is None:
                    time.sleep(0.05)

                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                try:
                    t0 = time.monotonic()
                    self.assertTrue(cam.enable_body_tracking(True), "CPU EP ONNX session failed to initialize")
                    init_ms = (time.monotonic() - t0) * 1000.0
                    bf = None
                    dl = time.monotonic() + 8.0
                    while time.monotonic() < dl:
                        bf = cam.read_body_frame(only_new=False)
                        if bf is not None:
                            break
                        time.sleep(0.05)
                    self.assertIsNotNone(bf, "No body frame received from CPU EP ONNX inference")
                    self.assertEqual(bf["provider"], "CPU")
                    self.assertGreater(bf["inference_ms"], 0.0)
                    print(
                        f"[OK] Real ONNX CPU EP verified: init={init_ms:.0f} ms, "
                        f"inference={bf['inference_ms']:.1f} ms"
                    )
                finally:
                    # Exercise concurrent stop() while another thread is calling read_body_frame()
                    stop_err: list[Exception] = []

                    def _reader():
                        try:
                            for _ in range(15):
                                cam.read_body_frame(only_new=False)
                        except Exception as exc:
                            stop_err.append(exc)

                    t_rd = threading.Thread(target=_reader, daemon=True)
                    t_rd.start()
                    time.sleep(0.02)
                    cam.stop()
                    t_rd.join(timeout=3.0)
                    self.assertFalse(t_rd.is_alive(), "Concurrent reader hung after LPSCam_Close")
                    self.assertEqual(stop_err, [])
        finally:
            svc_proc.terminate()
            try:
                svc_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                svc_proc.kill()


if __name__ == "__main__":
    unittest.main()
