"""
ctypes client for the native `PSCamera10.dll` (LPSCam C API v2/v3, connects to the `LPSCamService` multi-client broker).
Supports zero-copy stereo video (`Global\\LPSCamVideo`) and on-demand ONNX Runtime body tracking
& 320x240 silhouette masks (`Global\\LPSCamBody`), with automatic direct WinUSB fallback for video.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from .constants import DEFAULT_EYE, EYE_BOTH_SBS, EYE_LEFT, EYE_RIGHT
from .diag import ps4_log
from .firmware_manager import PS4FirmwareManager
from .frame_streamer import PS4CameraBackend

LPSCAM_OK = 0
LPSCAM_ERR_INVALID_ARG = -1
LPSCAM_ERR_NO_SERVICE = -2
LPSCAM_ERR_NO_DEVICE = -3
LPSCAM_ERR_NO_FRAME = -4
LPSCAM_ERR_UNSUPPORTED = -6

_STOP_DRAIN_TIMEOUT_S = 1.0
# With only_new=False a read may repeat the last result for this long, never for ever (camera unplugged, service gone)
_REPEAT_BODY_S = 0.3
_REPEAT_FRAME_S = 1.0
# LPSCamMonitor starts LPSCamService this long after the camera is plugged in, at most (firmware upload included)
_SERVICE_START_WAIT_S = 12.0

_STATUS_TEXT = {
    LPSCAM_ERR_INVALID_ARG: "invalid request",
    LPSCAM_ERR_NO_SERVICE: "LPSCamService is not running (it starts when the camera is plugged in)",
    LPSCAM_ERR_NO_DEVICE: "LPSCamService could not open the camera",
    LPSCAM_ERR_UNSUPPORTED: "not supported by this version of LPSCamService",
    -7: "internal error in LPSCamService (see lpscam_service.log)",
}

LPSCAM_MAX_WIDTH = 1280
LPSCAM_MAX_HEIGHT = 800
LPSCAM_MAX_EYE_YUY2_BYTES = LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 2

LPSCAM_MAX_BODIES = 4
LPSCAM_LANDMARK_COUNT = 33
LPSCAM_MASK_WIDTH = 320
LPSCAM_MASK_HEIGHT = 240
LPSCAM_MASK_BYTES = LPSCAM_MASK_WIDTH * LPSCAM_MASK_HEIGHT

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

_PROVIDER_NAMES = {
    0: "None",
    1: "CPU",
    2: "DirectML",
    3: "Synthetic",
}

_DEPTH_SOURCE_NAMES = {
    0: "None",
    1: "Monocular",
    2: "Stereo",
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


class _LPSCamLandmark(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("visibility", ctypes.c_float),
        ("presence", ctypes.c_float),
    ]


class _LPSCamWorldPoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
    ]


class _LPSCamBodySlot(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("tracked", ctypes.c_uint32),
        ("body_id", ctypes.c_uint32),
        ("depth_source", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("presence_score", ctypes.c_float),
        ("center_x_m", ctypes.c_float),
        ("center_y_m", ctypes.c_float),
        ("depth_m", ctypes.c_float),
        ("bbox", ctypes.c_float * 4),
        ("energy_raw", ctypes.c_float),
        ("energy_norm", ctypes.c_float),
        ("landmarks", _LPSCamLandmark * LPSCAM_LANDMARK_COUNT),
        ("world_landmarks", _LPSCamWorldPoint * LPSCAM_LANDMARK_COUNT),
    ]


class _LPSCamBodyFrame(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("timestamp_us", ctypes.c_uint64),
        ("source_video_seq", ctypes.c_uint64),
        ("tracked_mask", ctypes.c_uint32),
        ("active_body_clients", ctypes.c_uint32),
        ("provider_id", ctypes.c_uint32),
        ("inference_ms", ctypes.c_float),
        ("bodies", _LPSCamBodySlot * LPSCAM_MAX_BODIES),
    ]


class _LPSCamMaskMeta(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("tracked_mask", ctypes.c_uint32),
        ("provider_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("timestamp_us", ctypes.c_uint64),
        ("source_video_seq", ctypes.c_uint64),
    ]


LPSCAM_KINECT_JOINT_COUNT = 25
LPSCAM_KINECT_BODY_COUNT = 6


class _LPSCamKinectJoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("tracking_state", ctypes.c_uint32),
        ("confidence", ctypes.c_float),
        ("u", ctypes.c_float),
        ("v", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
    ]


class _LPSCamKinectBody(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("is_tracked", ctypes.c_uint32),
        ("slot", ctypes.c_uint32),
        ("tracking_id", ctypes.c_uint64),
        ("hand_left_state", ctypes.c_uint32),
        ("hand_left_confidence", ctypes.c_uint32),
        ("hand_right_state", ctypes.c_uint32),
        ("hand_right_confidence", ctypes.c_uint32),
        ("depth_source", ctypes.c_uint32),
        ("presence_score", ctypes.c_float),
        ("energy_raw", ctypes.c_float),
        ("energy_norm", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 4),
        ("joints", _LPSCamKinectJoint * LPSCAM_KINECT_JOINT_COUNT),
        ("orientations", (ctypes.c_float * 4) * LPSCAM_KINECT_JOINT_COUNT),
    ]


class _LPSCamKinectFrame(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq", ctypes.c_uint64),
        ("timestamp_us", ctypes.c_uint64),
        ("source_video_seq", ctypes.c_uint64),
        ("tracked_mask", ctypes.c_uint32),
        ("body_count", ctypes.c_uint32),
        ("provider_id", ctypes.c_uint32),
        ("inference_ms", ctypes.c_float),
        ("floor_clip_plane", ctypes.c_float * 4),
        ("body_frame_flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 3),
        ("bodies", _LPSCamKinectBody * LPSCAM_KINECT_BODY_COUNT),
    ]


# The LPSCam SDK client DLL (sits alongside Kinect10.dll / Kinect20.dll; the C API keeps the LPSCam_ prefix)
DLL_NAME = "PSCamera10.dll"

_DLL_CACHE: Optional[ctypes.CDLL] = None
_DLL_PATH_CACHE: Optional[str] = None


def find_lpscam_dll() -> Optional[Path]:
    """Locates `PSCamera10.dll` across env override, installed SDK, repo build, or System32."""
    candidates: list[Path] = []

    env_dll = os.environ.get("LPSCAM_DLL_PATH", "").strip()
    if env_dll:
        candidates.append(Path(env_dll))

    sdk_dir = os.environ.get("LPSCAM_SDK_DIR", "").strip()
    if sdk_dir:
        candidates.append(Path(sdk_dir) / "Runtime" / DLL_NAME)

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / DLL_NAME)
        candidates.append(exe_dir.parent / "Runtime" / DLL_NAME)
        if hasattr(sys, "_MEIPASS"):
            candidates.append(Path(sys._MEIPASS) / DLL_NAME)

    pkg_root = Path(__file__).resolve().parent.parent
    candidates.append(pkg_root / "build" / "native" / DLL_NAME)
    candidates.append(pkg_root / "Runtime" / DLL_NAME)

    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates.append(Path(sys_root) / "System32" / DLL_NAME)

    for c in candidates:
        if c.is_file():
            return c
    return None


def _load_lpscam_dll() -> Optional[ctypes.CDLL]:
    global _DLL_CACHE, _DLL_PATH_CACHE
    if os.name != "nt":
        return None
    dll_path = find_lpscam_dll()
    key = str(dll_path) if dll_path else DLL_NAME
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

    # API v2 body tracking functions (optional on v1 DLLs)
    if hasattr(dll, "LPSCam_EnableBodyTracking"):
        dll.LPSCam_EnableBodyTracking.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        dll.LPSCam_EnableBodyTracking.restype = ctypes.c_int32

        dll.LPSCam_ReadBodyFrame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_LPSCamBodyFrame),
            ctypes.c_uint32,
        ]
        dll.LPSCam_ReadBodyFrame.restype = ctypes.c_int32

        dll.LPSCam_ReadSilhouetteMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(_LPSCamMaskMeta),
            ctypes.c_uint32,
        ]
        dll.LPSCam_ReadSilhouetteMask.restype = ctypes.c_int32

    # API v3 (optional on older DLLs)
    if hasattr(dll, "LPSCam_ReadKinectBodies"):
        dll.LPSCam_ReadKinectBodies.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_LPSCamKinectFrame),
            ctypes.c_uint32,
        ]
        dll.LPSCam_ReadKinectBodies.restype = ctypes.c_int32

    _DLL_CACHE = dll
    _DLL_PATH_CACHE = key
    return dll


def client_api_version() -> Optional[int]:
    """API version of the `PSCamera10.dll` in use, or None when it cannot be loaded (no service needed)."""
    dll = _load_lpscam_dll()
    return None if dll is None else int(dll.LPSCam_GetApiVersion())


def _frame_meta_dict(meta: _LPSCamFrameMeta) -> dict:
    return {
        "seq": int(meta.seq),
        "timestamp_us": int(meta.timestamp_us),
        "uvc_pts": int(meta.uvc_pts),
        "width": int(meta.width),
        "height": int(meta.height),
        "fps": int(meta.fps),
    }


def query_service_status() -> Optional[dict]:
    """Queries the native `LPSCamService` via `PSCamera10.dll` without starting USB capture."""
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
    """Minimal `.usb_dev` adapter exposing `.led_on` and `.set_led(on)` over `PSCamera10.dll`."""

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
    Multi-client PlayStation 4 Camera backend reading zero-copy video and optional
    ONNX Runtime body frames from `LPSCamService` via `PSCamera10.dll`.
    """

    via_service = True

    def __init__(
        self,
        target_w: int = 1280,
        target_h: int = 800,
        target_fps: int = 60,
        eye: str = DEFAULT_EYE,
        auto_reconnect: bool = True,
        **_kwargs,
    ):
        self.target_w = int(target_w)
        self.target_h = int(target_h)
        self.target_fps = int(target_fps)
        self.eye = PS4CameraBackend._normalize_eye(eye)
        self.auto_reconnect = bool(auto_reconnect)   # a control call after a service restart opens the session again
        self.last_error = ""                         # why the last start() or control call failed
        self.actual_width = self.target_w
        self.actual_height = self.target_h
        self.actual_fps = self.target_fps

        self._dll: Optional[ctypes.CDLL] = None
        self._handle: Optional[int] = None
        self._handle_lock = threading.RLock()
        self._idle_cv = threading.Condition(self._handle_lock)
        self._in_flight = 0
        self._closing = False
        self._session_lock = threading.RLock()   # start / stop / reopen, one at a time
        self._stereo_lock = threading.Lock()
        self._wanted = False                     # between start() and stop()
        self._bgr_size = 0                       # bytes of the last picture
        self._bgr_spare: Optional[np.ndarray] = None
        self._left_yuy2 = np.empty(LPSCAM_MAX_EYE_YUY2_BYTES, dtype=np.uint8)
        self._right_yuy2 = np.empty(LPSCAM_MAX_EYE_YUY2_BYTES, dtype=np.uint8)
        self._mask_buf = np.empty((LPSCAM_MASK_HEIGHT, LPSCAM_MASK_WIDTH), dtype=np.uint8)
        self._last_frame: Optional[np.ndarray] = None
        self._last_body: Optional[dict] = None
        self._last_mask: Optional[np.ndarray] = None
        self._last_t = {"frame": 0.0, "body": 0.0, "mask": 0.0}
        self.last_frame_meta: Optional[dict] = None  # seq, clocks and size of the last frame read
        self._body_enabled = False
        self.usb_dev = _ServiceUsbDevProxy(self)

    @contextlib.contextmanager
    def _call_slot(self) -> Iterator[tuple[Optional[ctypes.CDLL], Optional[int]]]:
        """Yields (dll, handle) for one DLL call and counts it as in flight.

        stop() waits for in-flight calls to drain before LPSCam_Close, so a handle is never
        closed under a concurrent call (yields (None, None) once closing has started).
        """
        with self._handle_lock:
            if self._closing or self._dll is None or not self._handle:
                dll, handle = None, None
            else:
                dll, handle = self._dll, self._handle
                self._in_flight += 1
        try:
            yield dll, handle
        finally:
            if handle:
                with self._handle_lock:
                    self._in_flight -= 1
                    if self._in_flight <= 0:
                        self._in_flight = 0
                        self._idle_cv.notify_all()

    def _fail(self, what: str, rc: int) -> None:
        self.last_error = f"{what}: {_STATUS_TEXT.get(rc, f'error {rc}')}"

    def start(self) -> bool:
        """Opens a session with LPSCamService. `last_error` says why when it returns False."""
        with self._session_lock:
            if self._handle:
                self.stop()   # the old session would keep the camera and its light on for ever
            self._wanted = True
            ok = self._open_session()
            self._wanted = ok
            return ok

    def _open_session(self) -> bool:
        dll = _load_lpscam_dll()
        if dll is None:
            self.last_error = "PSCamera10.dll was not found or could not be loaded"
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
            self._fail("Camera not opened", rc)
            return False
        self.last_error = ""

        with self._handle_lock:
            self._closing = False
            self._dll = dll
            self._handle = int(handle.value)
        st = query_service_status()
        if st:
            if st["width"]:
                self.actual_width = st["width"] * (2 if self.eye == EYE_BOTH_SBS else 1)
            if st["height"]:
                self.actual_height = st["height"]
            if st["fps"]:
                self.actual_fps = st["fps"]
            self.usb_dev.led_on = bool(st["led_on"])
        ps4_log("INFO", "[PS4-SVC] Connected to LPSCamService via PSCamera10.dll (multi-client mode).")
        return True

    def stop(self) -> None:
        self._wanted = False   # before the lock: a control call that is reconnecting sees it, gives up and closes
        if self._session_lock.acquire(timeout=_STOP_DRAIN_TIMEOUT_S):
            try:
                self._close_session()
            finally:
                self._session_lock.release()

    def _close_session(self) -> None:
        with self._handle_lock:
            self._closing = True
            dll = self._dll
            handle = self._handle
            self._handle = None
            self._body_enabled = False
            # Let calls already inside the DLL finish before the handle is closed. Reads are
            # bounded at 50 ms; the wait is capped so a long ENABLE_BODY cannot hang stop():
            # past the cap, LPSCam_Close cancels it (PSCamera10.dll keeps the handle alive until
            # that call returns, so a late close is still safe).
            self._idle_cv.wait_for(lambda: self._in_flight == 0, timeout=_STOP_DRAIN_TIMEOUT_S)
        # Closing the pipe handle via LPSCam_Close immediately cancels any in-flight
        # pipe call (<1ms) and causes LPSCamService to release both video & body refcounts.
        if dll is not None and handle:
            try:
                dll.LPSCam_Close(ctypes.c_void_p(handle))
            except Exception:
                pass
        self._last_frame = None
        self._last_body = None
        self._last_mask = None

    def set_eye(self, eye: str) -> None:
        self.eye = PS4CameraBackend._normalize_eye(eye)

    def _control(self, what: str, call: Callable[[ctypes.CDLL, ctypes.c_void_p], int]) -> int:
        """
        One control call. LPSCamService restarted: frames go on by themselves, but this session can no longer ask for
        anything, so it is opened again once (body tracking included) and the call repeated.
        """
        rc = LPSCAM_ERR_NO_SERVICE
        for attempt in range(2):
            with self._call_slot() as (dll, handle):
                if dll is None or not handle:
                    break
                rc = int(call(dll, ctypes.c_void_p(handle)))
            if rc != LPSCAM_ERR_NO_SERVICE or attempt or not self.auto_reconnect:
                break
            with self._session_lock:
                if not self._wanted:
                    break
                body = self._body_enabled
                self._close_session()
                if not self._open_session():
                    break
                if not self._wanted:      # stop() came meanwhile
                    self._close_session()
                    break
            if body:
                with self._call_slot() as (dll, handle):
                    if dll is not None and handle and int(dll.LPSCam_EnableBodyTracking(ctypes.c_void_p(handle), 1)) == LPSCAM_OK:
                        self._body_enabled = True
        if rc != LPSCAM_OK:
            self._fail(what, rc)
        return rc

    def _set_led_remote(self, on: bool) -> bool:
        return self._control("Light not changed", lambda dll, h: dll.LPSCam_SetLed(h, 1 if on else 0)) == LPSCAM_OK

    def _repeat(self, kind: str, last, max_age_s: float):
        """The last result, for a read that found nothing new, while it still says something about now."""
        return last if last is not None and time.monotonic() - self._last_t[kind] <= max_age_s else None

    def read_frame(self, only_new: bool = False) -> Optional[np.ndarray]:
        """
        The selected eye as BGR (a new array every time). only_new=True: None at once without a new picture; otherwise
        waits up to 50 ms and then repeats the last picture, for one second at most.
        """
        with self._call_slot() as (dll, handle):
            if dll is None or not handle:
                return None
            eye_enum = _EYE_TO_ENUM.get(self.eye, 0)
            meta = _LPSCamFrameMeta()
            meta.struct_size = ctypes.sizeof(_LPSCamFrameMeta)
            timeout_ms = 0 if only_new else 50
            # The DLL writes into the array this returns (3 MB: no second copy); too small = the video mode changed
            rc = LPSCAM_ERR_INVALID_ARG
            for size in (self._bgr_size * (2 if self.eye == EYE_BOTH_SBS else 1), LPSCAM_MAX_WIDTH * 2 * LPSCAM_MAX_HEIGHT * 3):
                buf, self._bgr_spare = self._bgr_spare, None
                if buf is None or buf.nbytes != size:
                    buf = np.empty(size, dtype=np.uint8)
                if size:
                    rc = int(
                        dll.LPSCam_ReadColorBgr(
                            ctypes.c_void_p(handle),
                            eye_enum,
                            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            size,
                            ctypes.byref(meta),
                            timeout_ms,
                        )
                    )
                if rc != LPSCAM_ERR_INVALID_ARG:
                    break
            if rc == LPSCAM_ERR_NO_FRAME:
                self._bgr_spare = buf
                return None if only_new else self._repeat("frame", self._last_frame, _REPEAT_FRAME_S)
            if rc != LPSCAM_OK or meta.width == 0 or meta.height == 0:
                return None

            self.actual_width = int(meta.width)   # of this picture: both eyes side by side with "sbs"
            self.actual_height = int(meta.height)
            self.actual_fps = int(meta.fps) or self.actual_fps
            self.last_frame_meta = _frame_meta_dict(meta)

            nbytes = int(meta.height) * int(meta.width) * 3
            self._bgr_size = nbytes // (2 if eye_enum == _EYE_TO_ENUM[EYE_BOTH_SBS] else 1)
            frame = (buf if buf.nbytes == nbytes else buf[:nbytes].copy()).reshape((int(meta.height), int(meta.width), 3))
            self._last_frame, self._last_t["frame"] = frame, time.monotonic()
            return frame

    def read_stereo_frames(self, only_new: bool = False) -> Optional[tuple[np.ndarray, np.ndarray]]:
        with self._call_slot() as (dll, handle):
            if dll is None or not handle:
                return None
            return self._read_stereo(dll, handle, 0 if only_new else 50)

    def _read_stereo(self, dll: ctypes.CDLL, handle: int, timeout_ms: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
        with self._stereo_lock:   # one pair of buffers for every reader thread
            meta = _LPSCamFrameMeta()
            meta.struct_size = ctypes.sizeof(_LPSCamFrameMeta)
            rc = int(
                dll.LPSCam_ReadStereoYuy2(
                    ctypes.c_void_p(handle),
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

            self.last_frame_meta = _frame_meta_dict(meta)
            h, w = int(meta.height), int(meta.width)
            n = h * w * 2
            ly = self._left_yuy2[:n].reshape((h, w, 2))
            ry = self._right_yuy2[:n].reshape((h, w, 2))
            return cv2.cvtColor(ly, cv2.COLOR_YUV2BGR_YUY2), cv2.cvtColor(ry, cv2.COLOR_YUV2BGR_YUY2)

    # =========================================================================
    # API v2 — On-Demand ONNX Runtime Body Tracking & Silhouette Mask
    # =========================================================================
    def enable_body_tracking(self, enabled: bool) -> bool:
        """
        Turns body tracking on or off for this session. The first call loads the AI model (usually under 1 s, up to
        about 11 s): keep it off the UI thread. `last_error` says why when it returns False.
        """
        if self._dll is not None and not hasattr(self._dll, "LPSCam_EnableBodyTracking"):
            self._fail("Body tracking not changed", LPSCAM_ERR_UNSUPPORTED)
            return False
        rc = self._control("Body tracking not changed", lambda dll, h: dll.LPSCam_EnableBodyTracking(h, 1 if enabled else 0))
        if rc != LPSCAM_OK:
            return False
        with self._handle_lock:
            self._body_enabled = bool(enabled)
        if not enabled:
            self._last_body = None
            self._last_mask = None
        return True

    def read_body_frame(self, only_new: bool = False) -> Optional[dict]:
        """only_new=True: None at once without a new frame; otherwise waits up to 50 ms and then repeats the last (0.3 s)."""
        with self._call_slot() as (dll, handle):
            if dll is None or not handle or not hasattr(dll, "LPSCam_ReadBodyFrame"):
                return None
            raw = _LPSCamBodyFrame()
            raw.struct_size = ctypes.sizeof(_LPSCamBodyFrame)
            timeout_ms = 0 if only_new else 50
            rc = int(dll.LPSCam_ReadBodyFrame(ctypes.c_void_p(handle), ctypes.byref(raw), timeout_ms))
            if rc == LPSCAM_ERR_NO_FRAME:
                return None if only_new else self._repeat("body", self._last_body, _REPEAT_BODY_S)
            if rc != LPSCAM_OK:
                return None

            bodies: list[dict] = []
            for idx in range(LPSCAM_MAX_BODIES):
                slot = raw.bodies[idx]
                if not slot.tracked:
                    continue
                lm = np.ctypeslib.as_array(slot.landmarks).view(np.float32).reshape((LPSCAM_LANDMARK_COUNT, 5)).copy()
                wl = np.ctypeslib.as_array(slot.world_landmarks).view(np.float32).reshape((LPSCAM_LANDMARK_COUNT, 3)).copy()
                bodies.append(
                    {
                        "slot": idx,
                        "body_id": int(slot.body_id),
                        "presence_score": float(slot.presence_score),
                        "depth_source": _DEPTH_SOURCE_NAMES.get(int(slot.depth_source), "None"),
                        "center_x_m": float(slot.center_x_m),
                        "center_y_m": float(slot.center_y_m),
                        "depth_m": float(slot.depth_m),
                        "bbox": tuple(float(slot.bbox[k]) for k in range(4)),
                        "energy_raw": float(slot.energy_raw),
                        "energy_norm": float(slot.energy_norm),
                        "landmarks": lm,
                        "world_landmarks": wl,
                    }
                )

            out = {
                "seq": int(raw.seq),
                "flags": int(raw.flags),
                "skalitz_active": bool(raw.flags & 0x04),
                "watching": (int(raw.flags) >> 8) & 7,  # people in view who do not play (they join by dancing)
                "timestamp_us": int(raw.timestamp_us),
                "source_video_seq": int(raw.source_video_seq),
                "tracked_mask": int(raw.tracked_mask),
                "active_body_clients": int(raw.active_body_clients),
                "provider_id": int(raw.provider_id),
                "provider": _PROVIDER_NAMES.get(int(raw.provider_id), "None"),
                "inference_ms": float(raw.inference_ms),
                "bodies": bodies,
            }
            self._last_body, self._last_t["body"] = out, time.monotonic()
            return out

    @property
    def supports_kinect_bodies(self) -> bool:
        """True when `PSCamera10.dll` has `LPSCam_ReadKinectBodies` (API v3)."""
        return self._dll is not None and hasattr(self._dll, "LPSCam_ReadKinectBodies")

    def read_kinect_frame(self, only_new: bool = False) -> Optional[dict]:
        """
        Bodies in Kinect v2 format, exactly as a game reads them (`LPSCam_ReadKinectBodies`, API v3).

        Every tracked body has `joints` (25 x 3, camera space metres), `tracking_state` (0 NotTracked, 1 Inferred,
        2 Tracked), `confidence`, `uv` (right eye picture) and `orientations` (25 x 4 quaternions x, y, z, w). It has
        a read cursor of its own: reading it does not consume `read_body_frame`. None without a new frame or API v3.
        """
        with self._call_slot() as (dll, handle):
            if dll is None or not handle or not hasattr(dll, "LPSCam_ReadKinectBodies"):
                return None
            raw = _LPSCamKinectFrame()
            raw.struct_size = ctypes.sizeof(_LPSCamKinectFrame)
            rc = int(dll.LPSCam_ReadKinectBodies(ctypes.c_void_p(handle), ctypes.byref(raw), 0 if only_new else 50))
            if rc != LPSCAM_OK:
                return None
            bodies: list[dict] = []
            for body in raw.bodies:
                if not body.is_tracked:
                    continue
                table = np.frombuffer(body.joints, dtype=np.float32).reshape(LPSCAM_KINECT_JOINT_COUNT, 8)
                state = np.frombuffer(body.joints, dtype=np.uint32).reshape(LPSCAM_KINECT_JOINT_COUNT, 8)[:, 3]
                bodies.append(
                    {
                        "slot": int(body.slot),
                        "tracking_id": int(body.tracking_id),
                        "depth_source": _DEPTH_SOURCE_NAMES.get(int(body.depth_source), "None"),
                        "presence_score": float(body.presence_score),
                        "energy_raw": float(body.energy_raw),
                        "energy_norm": float(body.energy_norm),
                        "joints": table[:, 0:3].copy(),
                        "tracking_state": state.astype(np.int32),
                        "confidence": table[:, 4].copy(),
                        "uv": table[:, 5:7].copy(),
                        "orientations": np.frombuffer(body.orientations, dtype=np.float32)
                        .reshape(LPSCAM_KINECT_JOINT_COUNT, 4)
                        .copy(),
                    }
                )
            return {
                "seq": int(raw.seq),
                "timestamp_us": int(raw.timestamp_us),
                "source_video_seq": int(raw.source_video_seq),
                "flags": int(raw.flags),
                "tracked_mask": int(raw.tracked_mask),
                "provider": _PROVIDER_NAMES.get(int(raw.provider_id), "None"),
                "inference_ms": float(raw.inference_ms),
                "floor_clip_plane": tuple(float(v) for v in raw.floor_clip_plane),
                "bodies": bodies,
            }

    def read_silhouette_mask(self, only_new: bool = False) -> Optional[np.ndarray]:
        with self._call_slot() as (dll, handle):
            if dll is None or not handle or not hasattr(dll, "LPSCam_ReadSilhouetteMask"):
                return None
            meta = _LPSCamMaskMeta()
            meta.struct_size = ctypes.sizeof(_LPSCamMaskMeta)
            timeout_ms = 0 if only_new else 50
            rc = int(
                dll.LPSCam_ReadSilhouetteMask(
                    ctypes.c_void_p(handle),
                    self._mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    int(self._mask_buf.nbytes),
                    ctypes.byref(meta),
                    timeout_ms,
                )
            )
            if rc == LPSCAM_ERR_NO_FRAME:
                return None if only_new else self._repeat("mask", self._last_mask, _REPEAT_BODY_S)
            if rc != LPSCAM_OK:
                return None
            mask = self._mask_buf.copy()
            self._last_mask, self._last_t["mask"] = mask, time.monotonic()
            return mask


class AutoPS4CameraBackend:
    """
    Transparent camera backend that prefers `LPSCamService` via `PSCamera10.dll` (enabling
    simultaneous multi-app access & on-demand body tracking) and falls back cleanly to
    direct WinUSB `PS4CameraBackend` for video if the service is not running.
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
        self._cancel_wait = threading.Event()
        self.via_service: bool = False
        self.last_error = ""   # why the last start() failed

    @staticmethod
    def _service_is_coming() -> Optional[bool]:
        """
        True: the camera is plugged in and LPSCamMonitor is running, so LPSCamService answers in some seconds. Taking
        the camera directly meanwhile would lock every game out of it. None: the monitor runs without a camera.
        """
        if os.environ.get("LPSCAM_IPC_NAMESPACE", "").strip():
            return False
        from .diagnostics import query_windows_service_state
        from .winusb_bindings import enumerate_present_device_ids

        try:
            plugged = any("VID_05A9&PID_05" in dev.upper() for dev in enumerate_present_device_ids())
            return (plugged or None) if query_windows_service_state() in ("running", "pending") else False
        except Exception:
            return False

    def start(self) -> bool:
        if self._active is not None:
            self.stop()
        self._cancel_wait.clear()
        if self._prefer_service:
            svc = LPSCamServiceBackend(**self._kwargs)
            deadline = time.monotonic() + _SERVICE_START_WAIT_S
            firmware_checked = False
            plugged_t = time.monotonic()
            while True:
                if svc.start():
                    self._active = svc
                    self.via_service = True
                    self.last_error = ""
                    return True
                self.last_error = svc.last_error
                now = time.monotonic()
                coming = self._service_is_coming()
                if coming:
                    plugged_t = now
                # None: the monitor runs and the camera is away, as it is for about 1 s after its firmware was loaded
                if now >= deadline or coming is False or now - plugged_t > 2.5:
                    break
                if not firmware_checked:   # the monitor cannot load a file that Setup, without internet, did not get
                    firmware_checked = True
                    if not PS4FirmwareManager.has_valid_firmware() and PS4FirmwareManager.ensure_firmware():
                        plugged_t = time.monotonic()
                        deadline = plugged_t + 30.0   # the monitor tries again within 24 s
                if self._cancel_wait.wait(0.25):
                    return False
        direct = PS4CameraBackend(**self._kwargs)
        if direct.start():
            self._active = direct
            self.via_service = False
            self.last_error = ""
            return True
        self.last_error = "; ".join(t for t in (self.last_error, "the camera could not be opened directly either") if t)
        return False

    def cancel_start(self) -> None:
        """Ends a start() that is waiting for the service in another thread."""
        self._cancel_wait.set()

    def stop(self) -> None:
        self._cancel_wait.set()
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
        frame = self._active.read_frame(only_new=only_new)  # type: ignore[attr-defined]
        # The direct backend reuses its buffers after two frames; here every picture belongs to the caller
        return frame if frame is None or self.via_service else frame.copy()

    def read_stereo_frames(self, only_new: bool = False) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if self._active is None:
            return None
        out = self._active.read_stereo_frames(only_new=only_new)  # type: ignore[attr-defined]
        return (out["left_bgr"], out["right_bgr"]) if isinstance(out, dict) else out

    def enable_body_tracking(self, enabled: bool) -> bool:
        if isinstance(self._active, LPSCamServiceBackend):
            return self._active.enable_body_tracking(enabled)
        return False

    def read_body_frame(self, only_new: bool = False) -> Optional[dict]:
        if isinstance(self._active, LPSCamServiceBackend):
            return self._active.read_body_frame(only_new=only_new)
        return None

    @property
    def supports_kinect_bodies(self) -> bool:
        return bool(getattr(self._active, "supports_kinect_bodies", False))

    def read_kinect_frame(self, only_new: bool = False) -> Optional[dict]:
        if isinstance(self._active, LPSCamServiceBackend):
            return self._active.read_kinect_frame(only_new=only_new)
        return None

    def read_silhouette_mask(self, only_new: bool = False) -> Optional[np.ndarray]:
        if isinstance(self._active, LPSCamServiceBackend):
            return self._active.read_silhouette_mask(only_new=only_new)
        return None

    @property
    def usb_dev(self):
        return getattr(self._active, "usb_dev", None)

    @property
    def last_frame_meta(self) -> Optional[dict]:
        """Metadata of the last frame read through LPSCamService (None over direct WinUSB)."""
        return getattr(self._active, "last_frame_meta", None)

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
    "LPSCAM_LANDMARK_COUNT",
    "LPSCAM_MASK_HEIGHT",
    "LPSCAM_MASK_WIDTH",
    "LPSCAM_MAX_BODIES",
    "LPSCamServiceBackend",
    "client_api_version",
    "create_camera_backend",
    "find_lpscam_dll",
    "query_service_status",
]
