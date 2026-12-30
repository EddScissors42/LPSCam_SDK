r"""
Restart / reconnect recovery of the native runtime (synthetic mode only, isolated IPC namespace):

- A reader that opened PSCamera10.dll against a service that then dies keeps its mapped LPV1 / LPB1
  views. A new LPSCamService in the same namespace reopens the same sections and resumes capture
  (and body tracking) for it, without a new LPSCam_Open; seq stays monotonic.
- A seqlock left odd by a writer that died mid-write is repaired by the new writer's first publish.
- Close + Open after a restart works (the documented client policy).
- The monitor's supervisor policy (time-based absence grace, client-aware stop, restart backoff)
  passes its built-in self-test.

Never touches the real PS4 Camera or the installed services.
"""
from __future__ import annotations

import ctypes
import os
import secrets
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_native_service import _ensure_native_built  # noqa: E402

LPSCAM_OK = 0
LPSCAM_ERR_NO_SERVICE = -2
LPSCAM_ERR_NO_FRAME = -4
SEQ_OFFSET = 16  # LPSCamVideoHeader.seq / LPSCamBodyHeader.seq (lpscam_ipc.h, pack 1)
FILE_MAP_WRITE = 0x0002
FILE_MAP_READ = 0x0004


def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
    k32.OpenFileMappingW.restype = ctypes.c_void_p
    k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
    k32.MapViewOfFile.restype = ctypes.c_void_p
    k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    return k32


def _poke_seq_odd(name: str) -> int:
    """Simulates a writer that died between its two seqlock stores: leaves seq odd. Returns it."""
    k32 = _kernel32()
    h = k32.OpenFileMappingW(FILE_MAP_WRITE | FILE_MAP_READ, 0, name)
    if not h:
        raise OSError(ctypes.get_last_error(), f"OpenFileMappingW({name}) failed")
    try:
        view = k32.MapViewOfFile(h, FILE_MAP_WRITE | FILE_MAP_READ, 0, 0, 64)
        if not view:
            raise OSError(ctypes.get_last_error(), "MapViewOfFile failed")
        try:
            seq = ctypes.c_uint64.from_address(view + SEQ_OFFSET)
            seq.value = seq.value | 1
            return int(seq.value)
        finally:
            k32.UnmapViewOfFile(view)
    finally:
        k32.CloseHandle(h)  # must not linger: an extra handle would count as an orphan reader


def _peek_body_header(name: str) -> dict:
    """Reads LPSCamBodyHeader.seq / active_body_clients through a short-lived read-only mapping."""
    k32 = _kernel32()
    h = k32.OpenFileMappingW(FILE_MAP_READ, 0, name)
    if not h:
        raise OSError(ctypes.get_last_error(), f"OpenFileMappingW({name}) failed")
    try:
        view = k32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 64)
        if not view:
            raise OSError(ctypes.get_last_error(), "MapViewOfFile failed")
        try:
            return {
                "seq": int(ctypes.c_uint64.from_address(view + SEQ_OFFSET).value),
                "active_body_clients": int(ctypes.c_uint32.from_address(view + 44).value),
            }
        finally:
            k32.UnmapViewOfFile(view)
    finally:
        k32.CloseHandle(h)


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestRestartRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()

    def _spawn_service(self, env: dict, *extra: str) -> subprocess.Popen:
        return subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", "--test-synthetic", *extra],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    @staticmethod
    def _stop_proc(proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    @staticmethod
    def _wait_status(pred, timeout_s: float):
        from lpscam_sdk import query_service_status

        st = None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = query_service_status()
            if st is not None and pred(st):
                return st
            time.sleep(0.05)
        return st

    @staticmethod
    def _read_seq(cam, timeout_ms: int) -> tuple[int, int]:
        """LPSCam_ReadStereoYuy2 on the backend's raw handle: (status, meta.seq)."""
        from lpscam_sdk.service_client import _LPSCamFrameMeta

        meta = _LPSCamFrameMeta()
        meta.struct_size = ctypes.sizeof(_LPSCamFrameMeta)
        rc = int(
            cam._dll.LPSCam_ReadStereoYuy2(
                ctypes.c_void_p(cam._handle),
                cam._left_yuy2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(cam._left_yuy2.nbytes),
                None,
                0,
                ctypes.byref(meta),
                timeout_ms,
            )
        )
        return rc, int(meta.seq)

    def _wait_new_frame(self, cam, after_seq: int, timeout_s: float) -> int:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            rc, seq = self._read_seq(cam, 100)
            if rc == LPSCAM_OK and seq > after_seq:
                return seq
        return -1

    def test_existing_handle_resumes_after_service_restart_and_seqlock_repair(self):
        from lpscam_sdk import LPSCamServiceBackend

        ns = f"rr_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "PSCamera10.dll")

        svc1 = self._spawn_service(env)
        svc2 = None
        cam = None
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                self.assertIsNotNone(self._wait_status(lambda s: True, 5.0), "first service not reachable")

                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                self.assertTrue(cam.enable_body_tracking(True))
                seq_before = self._wait_new_frame(cam, 0, 3.0)
                self.assertGreater(seq_before, 0, "no frame from the first service")
                body = None
                dl = time.monotonic() + 3.0
                while body is None and time.monotonic() < dl:
                    body = cam.read_body_frame(only_new=True)
                    time.sleep(0.02)
                self.assertIsNotNone(body, "no body frame from the first service")

                # 1. The service dies (crash). The handle stays open, reads just time out.
                svc1.kill()
                svc1.wait(timeout=5)
                time.sleep(0.1)
                last_seq_seen = max(seq_before, self._read_seq(cam, 0)[1])
                rc, _ = self._read_seq(cam, 150)
                self.assertEqual(rc, LPSCAM_ERR_NO_FRAME)
                # The pipe died with the service: control calls on the old handle say NO_SERVICE
                self.assertEqual(int(cam._dll.LPSCam_SetLed(ctypes.c_void_p(cam._handle), 1)), LPSCAM_ERR_NO_SERVICE)

                # 2. Simulate the dead writer leaving both seqlocks odd (mid-write)
                odd_video = _poke_seq_odd(f"Local\\LPSCamVideo_{ns}")
                _poke_seq_odd(f"Local\\LPSCamBody_{ns}")
                self.assertEqual(odd_video & 1, 1)
                self.assertGreater(odd_video, last_seq_seen)
                rc, _ = self._read_seq(cam, 100)
                self.assertEqual(rc, LPSCAM_ERR_NO_FRAME, "an odd seqlock must never be read as a frame")

                # 3. A new service in the same namespace: the SAME handle sees fresh frames again
                svc2 = self._spawn_service(env)
                st = self._wait_status(lambda s: s["active_clients"] >= 1, 5.0)
                self.assertIsNotNone(st, "second service not reachable")
                self.assertEqual(st["active_clients"], 1, "orphan reader not counted as a client")
                new_seq = self._wait_new_frame(cam, odd_video, 5.0)
                self.assertGreater(new_seq, odd_video, "existing handle did not resume (seq must stay monotonic)")
                self.assertEqual(new_seq & 1, 0)

                # Body tracking resumes for it too (it was enabled before the crash)
                body2 = None
                dl = time.monotonic() + 5.0
                while body2 is None and time.monotonic() < dl:
                    body2 = cam.read_body_frame(only_new=True)
                    time.sleep(0.02)
                self.assertIsNotNone(body2, "body frames did not resume on the existing handle")
                self.assertEqual(body2["provider"], "Synthetic")
                self.assertEqual(body2["active_body_clients"], 1)

                # 4. A new client joins and leaves; the orphan's capture must survive it
                other = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(other.start())
                self.assertEqual(self._wait_status(lambda s: s["active_clients"] == 2, 3.0)["active_clients"], 2)
                other.stop()
                time.sleep(2.5)  # longer than the service's orphan shrink debounce
                st = self._wait_status(lambda s: True, 1.0)
                self.assertEqual(st["active_clients"], 1)
                self.assertEqual(st["device_state"], "STREAMING")
                seq_mid = self._read_seq(cam, 0)[1]
                self.assertGreater(self._wait_new_frame(cam, seq_mid, 2.0), seq_mid, "orphan lost frames")

                # 5. Close + Open (the documented client policy) also works after a restart
                cam.stop()
                st = self._wait_status(lambda s: s["active_clients"] == 0 and s["device_state"] == "READY", 5.0)
                self.assertEqual(st["active_clients"], 0, "orphan hold not released after the reader closed")
                self.assertEqual(st["device_state"], "READY")
                self.assertTrue(cam.start(), "reopen after restart failed")
                self.assertGreater(self._wait_new_frame(cam, 0, 3.0), 0)
                self.assertEqual(int(cam._dll.LPSCam_SetLed(ctypes.c_void_p(cam._handle), 1)), LPSCAM_OK)
        finally:
            if cam is not None:
                cam.stop()
            self._stop_proc(svc1)
            if svc2 is not None:
                self._stop_proc(svc2)

    def test_existing_handle_resumes_after_a_clean_restart(self):
        """Service restart (services.msc, sc stop / start, monitor recovery): the old service closes in order, and the
        programs that were reading go on with the new one, as after a crash."""
        from lpscam_sdk import LPSCamServiceBackend

        ns = f"rc_{secrets.token_hex(4)}"
        env = dict(os.environ, LPSCAM_IPC_NAMESPACE=ns, LPSCAM_DLL_PATH=str(self.native_dir / "PSCamera10.dll"))
        svc1, svc2, cam = self._spawn_service(env, "--managed"), None, None
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                self.assertIsNotNone(self._wait_status(lambda s: True, 5.0), "first service not reachable")
                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                self.assertTrue(cam.enable_body_tracking(True))
                seq = self._wait_new_frame(cam, 0, 3.0)
                self.assertGreater(seq, 0)

                k32 = _kernel32()
                k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
                k32.OpenEventW.restype = ctypes.c_void_p
                k32.SetEvent.argtypes = [ctypes.c_void_p]
                stop = k32.OpenEventW(0x0002, 0, f"Local\\LPSCamServiceStop_{ns}")
                self.assertTrue(stop, "stop event of the managed service not found")
                k32.SetEvent(stop)
                k32.CloseHandle(stop)
                self.assertEqual(svc1.wait(timeout=10), 0)
                seq = max(seq, self._read_seq(cam, 0)[1])

                svc2 = self._spawn_service(env, "--managed")
                st = self._wait_status(lambda s: s["active_clients"] >= 1, 5.0)
                self.assertEqual((st or {}).get("active_clients"), 1, "open program not counted after the restart")
                self.assertGreater(self._wait_new_frame(cam, seq, 5.0), seq, "no frames after a clean restart")
                body, dl = None, time.monotonic() + 5.0
                while body is None and time.monotonic() < dl:
                    body = cam.read_body_frame(only_new=True)
                    time.sleep(0.02)
                self.assertIsNotNone(body, "no bodies after a clean restart")

                # The old control pipe is gone: the next control call opens the session again, body tracking included
                self.assertTrue(cam.usb_dev.set_led(False), cam.last_error)
                body, dl = None, time.monotonic() + 3.0
                while body is None and time.monotonic() < dl:
                    body = cam.read_body_frame(only_new=True)
                    time.sleep(0.02)
                self.assertIsNotNone(body, "body tracking lost when the session was opened again")
                # A second start() replaces the session, it does not leave the first one holding the camera
                self.assertTrue(cam.start())
                st = self._wait_status(lambda s: s["active_clients"] == 1, 3.0)
                self.assertEqual(st["active_clients"], 1)
                cam.stop()
                self.assertFalse(cam.usb_dev.set_led(True), "a stopped session must stay closed")
                self.assertEqual(self._wait_status(lambda s: s["active_clients"] == 0, 3.0)["active_clients"], 0)
        finally:
            if cam is not None:
                cam.stop()
            for svc in (svc1, svc2):
                if svc is not None:
                    self._stop_proc(svc)

    def test_last_picture_does_not_outlive_its_session(self):
        """Once nobody uses the camera, no picture stays in the shared memory, and the next program never starts with it."""
        from lpscam_sdk import LPSCamServiceBackend

        ns = f"rp_{secrets.token_hex(4)}"
        env = dict(os.environ, LPSCAM_IPC_NAMESPACE=ns, LPSCAM_DLL_PATH=str(self.native_dir / "PSCamera10.dll"))
        svc = self._spawn_service(env)
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                self.assertIsNotNone(self._wait_status(lambda s: True, 5.0), "service not reachable")
                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                self.assertGreater(self._wait_new_frame(cam, 0, 3.0), 0)
                cam.stop()
                self._wait_status(lambda s: s["active_clients"] == 0 and s["device_state"] == "READY", 5.0)
                k32 = _kernel32()
                h = k32.OpenFileMappingW(FILE_MAP_READ, 0, f"Local\\LPSCamVideo_{ns}")
                view = k32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 8192)
                try:
                    self.assertEqual(ctypes.c_uint64.from_address(view + SEQ_OFFSET).value & 1, 1, "old frame still readable")
                    self.assertEqual(ctypes.string_at(view + 4096, 4096), bytes(4096), "old picture still in memory")
                finally:
                    k32.UnmapViewOfFile(view)
                    k32.CloseHandle(h)
                self.assertTrue(cam.start())
                self.assertGreater(self._wait_new_frame(cam, 0, 3.0), 0)
                cam.stop()
        finally:
            self._stop_proc(svc)

    def test_restart_without_readers_starts_idle(self):
        """No handle survives the crash: the new instance must not start capture on its own."""
        ns = f"ri_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "PSCamera10.dll")
        from lpscam_sdk import LPSCamServiceBackend

        svc1 = self._spawn_service(env)
        svc2 = None
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                self.assertIsNotNone(self._wait_status(lambda s: True, 5.0))
                cam = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam.start())
                cam.stop()
                svc1.kill()
                svc1.wait(timeout=5)
                svc2 = self._spawn_service(env)
                st = self._wait_status(lambda s: True, 5.0)
                self.assertIsNotNone(st)
                time.sleep(0.5)
                st = self._wait_status(lambda s: True, 1.0)
                self.assertEqual(st["active_clients"], 0)
                self.assertEqual(st["device_state"], "READY")
        finally:
            self._stop_proc(svc1)
            if svc2 is not None:
                self._stop_proc(svc2)

    def test_body_hold_released_when_body_orphan_leaves_but_video_orphan_stays(self):
        """
        Two leftover readers: A (video + body) and B (video only). When A closes, body tracking must stop even
        though B keeps the video orphan count above 0.
        """
        from lpscam_sdk import LPSCamServiceBackend

        ns = f"rb_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = ns
        env["LPSCAM_DLL_PATH"] = str(self.native_dir / "PSCamera10.dll")
        body_name = f"Local\\LPSCamBody_{ns}"
        svc1 = self._spawn_service(env)
        svc2 = None
        cam_a = cam_b = None
        try:
            with mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": ns, "LPSCAM_DLL_PATH": env["LPSCAM_DLL_PATH"]}):
                self.assertIsNotNone(self._wait_status(lambda s: True, 5.0), "first service not reachable")
                cam_a = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                cam_b = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
                self.assertTrue(cam_a.start())
                self.assertTrue(cam_b.start())
                self.assertTrue(cam_a.enable_body_tracking(True))
                self.assertGreater(self._wait_new_frame(cam_a, 0, 3.0), 0)

                svc1.kill()
                svc1.wait(timeout=5)
                svc2 = self._spawn_service(env)
                st = self._wait_status(lambda s: s["active_clients"] >= 2, 5.0)
                self.assertIsNotNone(st, "second service not reachable")
                self.assertEqual(st["active_clients"], 2)
                body = None
                dl = time.monotonic() + 5.0
                while body is None and time.monotonic() < dl:
                    body = cam_a.read_body_frame(only_new=True)
                    time.sleep(0.02)
                self.assertIsNotNone(body, "body frames did not resume for the body orphan")

                cam_a.stop()
                cam_a = None
                time.sleep(3.0)  # longer than the orphan shrink debounce
                hdr1 = _peek_body_header(body_name)
                time.sleep(0.6)
                hdr2 = _peek_body_header(body_name)
                self.assertEqual(hdr2["active_body_clients"], 0, "body hold kept for a video-only orphan")
                self.assertEqual(hdr1["seq"], hdr2["seq"], "body inference still running with no body consumer")
                st = self._wait_status(lambda s: True, 1.0)
                self.assertEqual(st["active_clients"], 1)
                self.assertEqual(st["device_state"], "STREAMING")
                seq_mid = self._read_seq(cam_b, 0)[1]
                self.assertGreater(self._wait_new_frame(cam_b, seq_mid, 2.0), seq_mid, "video orphan lost frames")
        finally:
            for c in (cam_a, cam_b):
                if c is not None:
                    c.stop()
            self._stop_proc(svc1)
            if svc2 is not None:
                self._stop_proc(svc2)

    def test_monitor_supervisor_policy_self_test(self):
        p = subprocess.run(
            [str(self.native_dir / "LPSCamMonitor.exe"), "--self-test"], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("[OK] supervisor policy self-test passed", p.stdout)


if __name__ == "__main__":
    unittest.main()
