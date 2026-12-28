"""
ctypes client for native `LPSCam.dll` (connects to `LPSCamService` multi-client broker).
Pure UI-free SDK module — falls back cleanly to direct WinUSB `PS4CameraBackend` when
the background `LPSCamService` is not running.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np

from .constants import DEFAULT_EYE, EYE_BOTH_SBS, EYE_LEFT, EYE_RIGHT
from .diag import ps4_log
from .frame_streamer import PS4CameraBackend

LPSCAM_OK = 0
LPSCAM_ERR_NO_SERVICE = -2
LPSCAM_ERR_NO_FRAME = -4

LPSCAM_MAX_WIDTH = 1280
LPSCAM_MAX_HEIGHT = 800
LPSCAM_MAX_EYE_YUY2_BYTES = LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 2

_EYE_TO_ENUM = {
    EYE_RIGHT: 0,
    EYE_LEFT: 1,
    EYE_BOTH_SBS: 2,
}

_STATE_NAMES = {
    0: "DISCONNECTED",
    1: "DRIVER_MISSING",
    2: "BOOTLOADER_UPLOADING",
    3: "READY",
    4: "STREAMING",
}


class _LPSCamOpenConfig(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("fps", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class _LPSCamDeviceStatus(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("service_running", ctypes.c_uint32),
        ("device_connected", ctypes.c_uint32),
        ("device_state", ctypes.c_uint32),
        ("active_clients", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("fps", ctypes.c_uint32),
        ("led_on", ctypes.c_uint32),
        ("frame_seq", ctypes.c_uint64),
    ]


class _LPSCamFrameMeta(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("stride_bytes", ctypes.c_uint32),
        ("fps", ctypes.c_uint32),
        ("uvc_pts", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("timestamp_us", ctypes.c_uint64),
    ]


_DLL_CACHE: Optional[ctypes.CDLL] = None
_DLL_PATH_CACHE: Optional[str] = None


def find_lpscam_dll() -> Optional[Path]:
    """Locates `LPSCam.dll` across env override, installed SDK, repo build, or System32."""
    candidates: list[Path] = []

    env_dll = os.environ.get("LPSCAM_DLL_PATH", "").strip()
    if env_dll:
        candidates.append(Path(env_dll))

    sdk_dir = os.environ.get("LPSCAM_SDK_DIR", "").strip()
    if sdk_dir:
        candidates.append(Path(sdk_dir) / "Runtime" / "LPSCam.dll")

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "LPSCam.dll")
        candidates.append(exe_dir.parent / "Runtime" / "LPSCam.dll")
        if hasattr(sys, "_MEIPASS"):
            candidates.append(Path(sys._MEIPASS) / "LPSCam.dll")

    pkg_root = Path(__file__).resolve().parent.parent
    candidates.append(pkg_root / "build" / "native" / "LPSCam.dll")
    candidates.append(pkg_root / "Runtime" / "LPSCam.dll")

    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates.append(Path(sys_root) / "System32" / "LPSCam.dll")

    for c in candidates:
        if c.is_file():
            return c
    return None


def _load_lpscam_dll() -> Optional[ctypes.CDLL]:
    global _DLL_CACHE, _DLL_PATH_CACHE
    if os.name != "nt":
        return None
    dll_path = find_lpscam_dll()
    key = str(dll_path) if dll_path else "LPSCam.dll"
    if _DLL_CACHE is not None and _DLL_PATH_CACHE == key:
        return _DLL_CACHE

    try:
        dll = ctypes.CDLL(key)
    except OSError:
        return None

    dll.LPSCam_GetApiVersion.argtypes = []
    dll.LPSCam_GetApiVersion.restype = ctypes.c_uint32

    dll.LPSCam_GetStatus.argtypes = [ctypes.POINTER(_LPSCamDeviceStatus)]
    dll.LPSCam_GetStatus.restype = ctypes.c_int32

    dll.LPSCam_Open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(_LPSCamOpenConfig)]
    dll.LPSCam_Open.restype = ctypes.c_int32

    dll.LPSCam_Close.argtypes = [ctypes.c_void_p]
    dll.LPSCam_Close.restype = None

    dll.LPSCam_ReadStereoYuy2.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(_LPSCamFrameMeta),
        ctypes.c_uint32,
    ]
    dll.LPSCam_ReadStereoYuy2.restype = ctypes.c_int32

    dll.LPSCam_ReadColorBgr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(_LPSCamFrameMeta),
        ctypes.c_uint32,
    ]
    dll.LPSCam_ReadColorBgr.restype = ctypes.c_int32

    dll.LPSCam_SetLed.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    dll.LPSCam_SetLed.restype = ctypes.c_int32

    dll.LPSCam_SetVideoMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    dll.LPSCam_SetVideoMode.restype = ctypes.c_int32

    _DLL_CACHE = dll
    _DLL_PATH_CACHE = key
    return dll


def query_service_status() -> Optional[dict]:
    """Queries the native `LPSCamService` via `LPSCam.dll` without starting USB capture."""
    dll = _load_lpscam_dll()
    if dll is None:
        return None
    st = _LPSCamDeviceStatus()
    st.struct_size = ctypes.sizeof(_LPSCamDeviceStatus)
    rc = int(dll.LPSCam_GetStatus(ctypes.byref(st)))
    if rc != LPSCAM_OK:
        return None
    return {
        "api_version": int(dll.LPSCam_GetApiVersion()),
        "service_running": bool(st.service_running),
        "device_connected": bool(st.device_connected),
        "device_state": _STATE_NAMES.get(int(st.device_state), "DISCONNECTED"),
        "active_clients": int(st.active_clients),
        "width": int(st.width),
        "height": int(st.height),
        "fps": int(st.fps),
        "led_on": bool(st.led_on),
        "frame_seq": int(st.frame_seq),
    }


class _ServiceUsbDevProxy:
    """Minimal `.usb_dev` adapter exposing `.led_on` and `.set_led(on)` over `LPSCam.dll`."""

    def __init__(self, owner: "LPSCamServiceBackend"):
        self._owner = owner
        self.led_on = True

    def set_led(self, on: bool) -> bool:
        ok = self._owner._set_led_remote(bool(on))
        if ok:
            self.led_on = bool(on)
        return ok


class LPSCamServiceBackend:
    """
    Multi-client PlayStation 4 Camera backend reading zero-copy frames from
    `LPSCamService` via `LPSCam.dll`. Matches the public API of `PS4CameraBackend`.
    """

    via_service = True

    def __init__(
        self,
        target_w: int = 1280,
        target_h: int = 800,
        target_fps: int = 60,
        eye: str = DEFAULT_EYE,
        **_kwargs,
    ):
        self.target_w = int(target_w)
        self.target_h = int(target_h)
        self.target_fps = int(target_fps)
        self.eye = eye if eye in _EYE_TO_ENUM else DEFAULT_EYE
        self.actual_width = self.target_w
        self.actual_height = self.target_h
        self.actual_fps = self.target_fps

        self._dll: Optional[ctypes.CDLL] = None
        self._handle: Optional[int] = None
        self._bgr_buf = np.empty((LPSCAM_MAX_HEIGHT, LPSCAM_MAX_WIDTH * 2, 3), dtype=np.uint8)
        self._left_yuy2 = np.empty(LPSCAM_MAX_EYE_YUY2_BYTES, dtype=np.uint8)
        self._right_yuy2 = np.empty(LPSCAM_MAX_EYE_YUY2_BYTES, dtype=np.uint8)
        self._last_frame: Optional[np.ndarray] = None
        self.usb_dev = _ServiceUsbDevProxy(self)

    def start(self) -> bool:
        dll = _load_lpscam_dll()
        if dll is None:
            return False

        cfg = _LPSCamOpenConfig()
        cfg.struct_size = ctypes.sizeof(_LPSCamOpenConfig)
        cfg.width = self.target_w
        cfg.height = self.target_h
        cfg.fps = self.target_fps
        cfg.flags = 0

        handle = ctypes.c_void_p(0)
        rc = int(dll.LPSCam_Open(ctypes.byref(handle), ctypes.byref(cfg)))
        if rc != LPSCAM_OK or not handle.value:
            return False

        self._dll = dll
        self._handle = int(handle.value)
        st = query_service_status()
        if st:
            if st["width"]:
                self.actual_width = st["width"]
            if st["height"]:
                self.actual_height = st["height"]
            if st["fps"]:
                self.actual_fps = st["fps"]
            self.usb_dev.led_on = bool(st["led_on"])
        ps4_log("INFO", "[PS4-SVC] Connected to LPSCamService via LPSCam.dll (multi-client mode).")
        return True

    def stop(self) -> None:
        if self._dll is not None and self._handle:
            try:
                self._dll.LPSCam_Close(ctypes.c_void_p(self._handle))
            except Exception:
                pass
        self._handle = None
        self._last_frame = None

    def set_eye(self, eye: str) -> None:
        if eye in _EYE_TO_ENUM:
            self.eye = eye

    def _set_led_remote(self, on: bool) -> bool:
        if self._dll is None or not self._handle:
            return False
        rc = int(self._dll.LPSCam_SetLed(ctypes.c_void_p(self._handle), 1 if on else 0))
        return rc == LPSCAM_OK

    def read_frame(self, only_new: bool = False) -> Optional[np.ndarray]:
        if self._dll is None or not self._handle:
            return None
        eye_enum = _EYE_TO_ENUM.get(self.eye, 0)
        meta = _LPSCamFrameMeta()
        meta.struct_size = ctypes.sizeof(_LPSCamFrameMeta)
        flat_ptr = self._bgr_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        timeout_ms = 0 if only_new else 50
        rc = int(
            self._dll.LPSCam_ReadColorBgr(
                ctypes.c_void_p(self._handle),
                eye_enum,
                flat_ptr,
                int(self._bgr_buf.nbytes),
                ctypes.byref(meta),
                timeout_ms,
            )
        )
        if rc == LPSCAM_ERR_NO_FRAME:
            return None if only_new else self._last_frame
        if rc != LPSCAM_OK or meta.width == 0 or meta.height == 0:
            return None

        self.actual_width = int(meta.width // 2) if self.eye == EYE_BOTH_SBS else int(meta.width)
        self.actual_height = int(meta.height)
        self.actual_fps = int(meta.fps) or self.actual_fps

        nbytes = int(meta.height) * int(meta.width) * 3
        view = np.frombuffer(self._bgr_buf.data, dtype=np.uint8, count=nbytes).reshape(
            (int(meta.height), int(meta.width), 3)
        )
        frame = view.copy()
        self._last_frame = frame
        return frame

    def read_stereo_frames(self, only_new: bool = False) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self._dll is None or not self._handle:
            return None
        meta = _LPSCamFrameMeta()
        meta.struct_size = ctypes.sizeof(_LPSCamFrameMeta)
        timeout_ms = 0 if only_new else 50
        rc = int(
            self._dll.LPSCam_ReadStereoYuy2(
                ctypes.c_void_p(self._handle),
                self._left_yuy2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(self._left_yuy2.nbytes),
                self._right_yuy2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(self._right_yuy2.nbytes),
                ctypes.byref(meta),
                timeout_ms,
            )
        )
        if rc != LPSCAM_OK or meta.width == 0 or meta.height == 0:
            return None

        h, w = int(meta.height), int(meta.width)
        n = h * w * 2
        ly = self._left_yuy2[:n].reshape((h, w, 2))
        ry = self._right_yuy2[:n].reshape((h, w, 2))
        return cv2.cvtColor(ly, cv2.COLOR_YUV2BGR_YUY2), cv2.cvtColor(ry, cv2.COLOR_YUV2BGR_YUY2)


class AutoPS4CameraBackend:
    """
    Transparent camera backend that prefers `LPSCamService` via `LPSCam.dll` (enabling
    simultaneous multi-app access) and falls back cleanly to direct WinUSB `PS4CameraBackend`
    if the background service is not installed or running.
    """

    def __init__(
        self,
        target_w: int = 1280,
        target_h: int = 800,
        target_fps: int = 60,
        eye: str = DEFAULT_EYE,
        auto_reconnect: bool = True,
        anti_motion_blur: bool = True,
        prefer_service: bool = True,
    ):
        self._kwargs = dict(
            target_w=target_w,
            target_h=target_h,
            target_fps=target_fps,
            eye=eye,
            auto_reconnect=auto_reconnect,
            anti_motion_blur=anti_motion_blur,
        )
        self._prefer_service = bool(prefer_service)
        self._active: Optional[object] = None
        self.via_service: bool = False

    def start(self) -> bool:
        if self._prefer_service:
            svc = LPSCamServiceBackend(**self._kwargs)
            if svc.start():
                self._active = svc
                self.via_service = True
                return True
        direct = PS4CameraBackend(**self._kwargs)
        if direct.start():
            self._active = direct
            self.via_service = False
            return True
        return False

    def stop(self) -> None:
        if self._active is not None:
            self._active.stop()  # type: ignore[attr-defined]
            self._active = None
        self.via_service = False

    def set_eye(self, eye: str) -> None:
        self._kwargs["eye"] = eye
        if self._active is not None:
            self._active.set_eye(eye)  # type: ignore[attr-defined]

    def read_frame(self, only_new: bool = False) -> Optional[np.ndarray]:
        if self._active is None:
            return None
        return self._active.read_frame(only_new=only_new)  # type: ignore[attr-defined]

    def read_stereo_frames(self, only_new: bool = False) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self._active is None:
            return None
        return self._active.read_stereo_frames(only_new=only_new)  # type: ignore[attr-defined]

    @property
    def usb_dev(self):
        return getattr(self._active, "usb_dev", None)

    @property
    def actual_width(self) -> int:
        return int(getattr(self._active, "actual_width", self._kwargs["target_w"]))

    @property
    def actual_height(self) -> int:
        return int(getattr(self._active, "actual_height", self._kwargs["target_h"]))

    @property
    def actual_fps(self) -> int:
        return int(getattr(self._active, "actual_fps", self._kwargs["target_fps"]))


def create_camera_backend(**kwargs) -> AutoPS4CameraBackend:
    """Factory returning an `AutoPS4CameraBackend` (service-first with direct WinUSB fallback)."""
    return AutoPS4CameraBackend(**kwargs)


__all__ = [
    "AutoPS4CameraBackend",
    "LPSCamServiceBackend",
    "create_camera_backend",
    "find_lpscam_dll",
    "query_service_status",
]
