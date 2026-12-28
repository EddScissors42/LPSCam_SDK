"""
Unit tests for the standalone `lpscam_sdk` PlayStation 4 Camera WinUSB SDK:
- Strict package isolation (zero PySide6 / ui / sensor / mediapipe imports)
- Bundled WinUSB INF validation (PIDs 0580, 058A, 058B&MI_00, DeviceInterfaceGUIDs, WinusbIsochUsed)
- UVC depacketizer (12B UVC header + 4B continuation header)
- Stereo YUY2 demux (default + zero-copy preallocated buffers)
- OV580 firmware validation & local candidate lookup
- ISP geometry lookup & CLI entry points
"""
from __future__ import annotations

import ast
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestSdkIsolation(unittest.TestCase):
    def test_lpscam_sdk_has_zero_ui_or_legacy_sensor_imports(self):
        forbidden = {"PySide6", "ui", "sensor", "mediapipe", "skalitz", "pose_backends"}
        sdk_dir = ROOT_DIR / "lpscam_sdk"
        py_files = sorted(sdk_dir.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"{path.name} imported forbidden module {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"{path.name} imported forbidden module {node.module}")


class TestDriverInfAndFirmware(unittest.TestCase):
    def test_bundled_winusb_inf_covers_legacy_lab_and_lpscam_ids(self):
        from lpscam_sdk import PS4DriverInstaller, PS4_DEVICE_INTERFACE_GUID

        inf_path = PS4DriverInstaller.get_inf_path()
        self.assertTrue(inf_path.is_file(), f"INF missing: {inf_path}")
        text = inf_path.read_text(encoding="utf-8")
        self.assertIn("VID_05A9&PID_0580", text)
        self.assertIn("VID_05A9&PID_058A", text)
        self.assertIn("VID_05A9&PID_058B&MI_00", text)
        self.assertIn("AddService = WinUSB", text)
        self.assertIn("DeviceInterfaceGUIDs", text)
        self.assertIn(PS4_DEVICE_INTERFACE_GUID, text)
        self.assertIn("WinusbIsochUsed,0x00010001,1", text)

    def test_firmware_validation_and_local_discovery(self):
        from lpscam_sdk import FIRMWARE_FILENAME, FIRMWARE_SIZE, PS4FirmwareManager

        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b""))
        self.assertFalse(PS4FirmwareManager.validate_firmware_bytes(b"\x00" * FIRMWARE_SIZE))

        with tempfile.TemporaryDirectory() as td:
            fw_file = Path(td) / FIRMWARE_FILENAME
            fw_file.write_bytes(b"not-valid-fw")
            with mock.patch.object(PS4FirmwareManager, "get_candidate_directories", return_value=[Path(td)]):
                self.assertIsNone(PS4FirmwareManager.find_local_firmware())

            with mock.patch.object(PS4FirmwareManager, "get_candidate_directories", return_value=[Path(td)]), \
                    mock.patch.object(PS4FirmwareManager, "validate_firmware_bytes", return_value=True):
                found = PS4FirmwareManager.find_local_firmware()
                self.assertEqual(found, fw_file)


class TestUvcAndStereoDemux(unittest.TestCase):
    def test_depacketize_uvc_12b_and_4b_packets(self):
        from lpscam_sdk import depacketize_uvc_packet

        pts_expected = 0x12345678
        pkt12 = struct.pack("<BBI", 0x0C, 0x0D, pts_expected) + b"\x00" * 6 + b"VIDEO12"
        fid, pts, payload = depacketize_uvc_packet(pkt12)
        self.assertEqual(fid, 1)
        self.assertEqual(pts, pts_expected)
        self.assertEqual(payload, b"VIDEO12")

        pkt4 = b"\x04\x00\x00\x00CONT4"
        fid2, pts2, payload2 = depacketize_uvc_packet(pkt4)
        self.assertIsNone(fid2)
        self.assertIsNone(pts2)
        self.assertEqual(payload2, b"CONT4")

        self.assertEqual(depacketize_uvc_packet(b"\x01\x02"), (None, None, b""))

    def test_demux_stereo_frame_yuy2_and_zero_copy(self):
        from lpscam_sdk import DEFAULT_ISP_GEOMETRY, demux_stereo_frame_yuy2, find_isp_geometry

        geom = find_isp_geometry(640, 400, 60)
        self.assertIsNotNone(geom)
        assert geom is not None
        self.assertEqual(DEFAULT_ISP_GEOMETRY.eye_w, 1280)
        self.assertEqual(DEFAULT_ISP_GEOMETRY.eye_h, 800)

        raw = np.zeros((geom.eye_h, geom.row_bytes), dtype=np.uint8)
        raw[:, geom.left_offset : geom.left_offset + geom.band_bytes] = 0x33
        raw[:, geom.right_offset : geom.right_offset + geom.band_bytes] = 0xCC

        left, right = demux_stereo_frame_yuy2(raw.reshape(-1), geom)
        self.assertEqual(left.shape, (geom.eye_h, geom.eye_w, 2))
        self.assertEqual(right.shape, (geom.eye_h, geom.eye_w, 2))
        self.assertTrue(np.all(left == 0x33))
        self.assertTrue(np.all(right == 0xCC))

        dst_l = np.empty_like(left)
        dst_r = np.empty_like(right)
        left2, right2 = demux_stereo_frame_yuy2(raw.reshape(-1), geom, dst_left=dst_l, dst_right=dst_r)
        self.assertIs(left2, dst_l)
        self.assertIs(right2, dst_r)
        self.assertTrue(np.all(dst_l == 0x33))
        self.assertTrue(np.all(dst_r == 0xCC))


class TestDiagSink(unittest.TestCase):
    def test_ps4_log_throttling_and_sink(self):
        from lpscam_sdk import ps4_log, set_log_sink

        received = []
        set_log_sink(lambda lvl, msg: received.append((lvl, msg)))
        try:
            ps4_log("INFO", "msg-1", key="unit_test_key_a", interval_s=60.0)
            ps4_log("INFO", "msg-2-suppressed", key="unit_test_key_a", interval_s=60.0)
            ps4_log("WARN", "msg-3")
        finally:
            set_log_sink(None)

        self.assertEqual(received, [("INFO", "msg-1"), ("WARN", "msg-3")])


class TestServiceBackendCloseOrdering(unittest.TestCase):
    def test_stop_waits_for_in_flight_dll_call_before_close(self):
        """LPSCam_Close must not run while another thread is inside a DLL call on the handle."""
        import threading
        import time

        from lpscam_sdk import LPSCamServiceBackend

        events: list[str] = []
        entered = threading.Event()
        release = threading.Event()

        class _FakeDll:
            def LPSCam_SetLed(self, _h, _on):
                events.append("call_begin")
                entered.set()
                release.wait(2.0)
                events.append("call_end")
                return 0

            def LPSCam_Close(self, _h):
                events.append("close")

        backend = LPSCamServiceBackend(target_w=640, target_h=400, target_fps=60)
        backend._dll = _FakeDll()
        backend._handle = 0x1234

        caller = threading.Thread(target=lambda: backend.usb_dev.set_led(False), daemon=True)
        caller.start()
        self.assertTrue(entered.wait(2.0))
        stopper = threading.Thread(target=backend.stop, daemon=True)
        stopper.start()
        time.sleep(0.1)
        self.assertNotIn("close", events)  # stop() is draining, not closing
        release.set()
        caller.join(2.0)
        stopper.join(2.0)
        self.assertEqual(events, ["call_begin", "call_end", "close"])
        # After stop(), no new call reaches the DLL
        self.assertFalse(backend.usb_dev.set_led(True))
        self.assertEqual(events, ["call_begin", "call_end", "close"])


if __name__ == "__main__":
    unittest.main()
